//! Constrained nonlinear minimization in machine numbers: a sequential
//! quadratic programming (SQP) local search and a multi-start search for
//! the global optimum built on it.
//!
//! Every step minimizes a quadratic model of the Lagrangian (a damped BFGS
//! approximation of its Hessian) under the linearized constraints. Active
//! constraints are picked anew in every step, so the search can leave a
//! bound again and follow the curve of an equation, and the objective and
//! the constraints are scaled by their gradients, so their units do not
//! matter.

use super::solve::{NumNode, compile_numeric};
use crate::syntax::{ComparisonOp, Expr};

/// Objectives this far below the start (in units of the start's gradient and
/// value) fall without bound.
const UNBOUNDED: f64 = 1e13;

/// Relative violation up to which a constraint counts as satisfied.
const FEASIBLE: f64 = 1e-8;

struct Constraint {
  /// `g >= 0`, or `g == 0` for an equation.
  g: NumNode,
  /// The two sides compared, whose size the violation is relative to.
  sides: (NumNode, NumNode),
  equation: bool,
}

impl Constraint {
  /// How far `x` is from satisfying it, relative to the sides.
  fn violation(&self, x: &[f64]) -> f64 {
    let (big, small) = (self.sides.0.eval(x), self.sides.1.eval(x));
    let d = if self.equation {
      (big - small).abs()
    } else {
      (small - big).max(0.0)
    };
    if d.is_nan() {
      f64::INFINITY
    } else if d == 0.0 {
      0.0
    } else {
      d / big.abs().max(small.abs()).max(1.0)
    }
  }
}

/// Minimize `sign * objective` over a box and further constraints.
pub(super) struct NonlinearProgram {
  objective: NumNode,
  sign: f64,
  constraints: Vec<Constraint>,
  pub(super) lower: Vec<f64>,
  pub(super) upper: Vec<f64>,
  /// Whether the objective or a constraint beside the box mentions the
  /// variable.
  relevant: Vec<bool>,
  /// An objective or constraint evaluated by the interpreter, or with
  /// kinks, which a smooth model cannot see.
  pub(super) slow: bool,
  pub(super) smooth: bool,
}

/// The end of a search.
#[derive(Clone, Debug)]
pub(super) struct Optimum {
  pub x: Vec<f64>,
  /// `sign * objective` at `x`.
  pub value: f64,
  /// The largest relative constraint violation at `x`.
  pub violation: f64,
  /// The objective kept falling without bound at feasible points.
  pub unbounded: bool,
}

impl Optimum {
  pub(super) fn feasible(&self) -> bool {
    self.violation <= FEASIBLE
  }

  /// Whether `self` is the better end of a search than `other`: feasible
  /// before infeasible, then the lower value (the smaller violation).
  pub(super) fn better_than(&self, other: &Self) -> bool {
    match (self.feasible(), other.feasible()) {
      (true, false) => true,
      (false, true) => false,
      (true, true) => {
        self.value < other.value - 1e-9 * other.value.abs().max(1e-3)
      }
      (false, false) => self.violation < other.violation,
    }
  }
}

/// Whether an expression has kinks or jumps.
pub(super) fn has_kinks(e: &Expr) -> bool {
  let here = match e {
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "Abs"
        | "Max"
        | "Min"
        | "Sign"
        | "UnitStep"
        | "HeavisideTheta"
        | "Floor"
        | "Ceiling"
        | "Round"
        | "IntegerPart"
        | "FractionalPart"
        | "Mod"
        | "Piecewise"
        | "If"
        | "Which"
        | "Switch"
        | "Boole"
        | "Clip"
        | "Ramp"
        | "RealAbs"
        | "RealSign"
        | "Norm"
        | "SquareWave"
        | "TriangleWave"
        | "SawtoothWave"
    ),
    _ => false,
  };
  here || crate::syntax::expr_children(e).into_iter().any(has_kinks)
}

impl NonlinearProgram {
  /// The program for `objective` under the comparisons `(left, op, right)`.
  /// `None` when a part is no numeric function of `vars`.
  pub(super) fn new(
    objective: &Expr,
    maximize: bool,
    comparisons: &[(&Expr, ComparisonOp, &Expr)],
    vars: &[String],
  ) -> Option<Self> {
    let n = vars.len();
    let mut lower = vec![f64::NEG_INFINITY; n];
    let mut upper = vec![f64::INFINITY; n];
    let mut constraints = Vec::new();
    let mut smooth = !has_kinks(objective);
    let mentions = |e: &Expr| -> Vec<bool> {
      vars
        .iter()
        .map(|v| super::coefficient::expr_contains_identifier(e, v))
        .collect()
    };
    let mut relevant = mentions(objective);
    let objective = compile_numeric(objective, vars)?;
    let mut slow = objective.has_fallback();
    for (left, op, right) in comparisons {
      let equation = matches!(op, ComparisonOp::Equal);
      let (big, small) = match op {
        ComparisonOp::Less | ComparisonOp::LessEqual => (right, left),
        ComparisonOp::Greater
        | ComparisonOp::GreaterEqual
        | ComparisonOp::Equal => (left, right),
        _ => continue,
      };
      smooth &= !has_kinks(big) && !has_kinks(small);
      let side =
        || Some((compile_numeric(big, vars)?, compile_numeric(small, vars)?));
      let (b, s) = side()?;
      slow |= b.has_fallback() || s.has_fallback();
      let constant = |node: &NumNode, e: &Expr| {
        (!mentions(e).contains(&true)).then(|| node.eval(&vec![0.0; n]))
      };
      if !equation {
        if let (Some(v), Some(c)) = (variable(&b), constant(&s, small)) {
          lower[v] = lower[v].max(c);
          continue;
        }
        if let (Some(v), Some(c)) = (variable(&s), constant(&b, big)) {
          upper[v] = upper[v].min(c);
          continue;
        }
      }
      let (b2, s2) = side()?;
      for side in [big, small] {
        for (r, m) in relevant.iter_mut().zip(mentions(side)) {
          *r |= m;
        }
      }
      constraints.push(Constraint {
        g: NumNode::Sub(Box::new(b2), Box::new(s2)),
        sides: (b, s),
        equation,
      });
    }
    if lower.iter().chain(&upper).any(|b| b.is_nan()) {
      return None;
    }
    Some(Self {
      objective,
      sign: if maximize { -1.0 } else { 1.0 },
      constraints,
      lower,
      upper,
      relevant,
      slow,
      smooth,
    })
  }

  pub(super) fn value(&self, x: &[f64]) -> f64 {
    let v = self.sign * self.objective.eval(x);
    if v.is_nan() { f64::INFINITY } else { v }
  }

  /// The largest violation of a constraint, relative to its sides.
  pub(super) fn violation(&self, x: &[f64]) -> f64 {
    let mut worst = self
      .constraints
      .iter()
      .map(|c| c.violation(x))
      .fold(0.0, f64::max);
    for (x, (l, u)) in x.iter().zip(self.lower.iter().zip(&self.upper)) {
      let d = (l - x).max(x - u);
      if d > 0.0 {
        worst = worst.max(d / x.abs().max(1.0));
      }
    }
    worst
  }

  fn optimum(&self, x: Vec<f64>) -> Optimum {
    Optimum {
      value: self.value(&x),
      violation: self.violation(&x),
      unbounded: false,
      x,
    }
  }

  fn clamp(&self, x: &mut [f64]) {
    for (x, (l, u)) in x.iter_mut().zip(self.lower.iter().zip(&self.upper)) {
      *x = x.max(*l).min(*u);
    }
  }

  fn gradient(node: &NumNode, x: &[f64]) -> Option<(f64, Vec<f64>)> {
    let (v, d) = node.eval_dual(x);
    let mut g = vec![0.0; x.len()];
    for (i, d) in d {
      g[i] = d;
    }
    (v.is_finite() && g.iter().all(|d| d.is_finite())).then_some((v, g))
  }

  /// The local search from `start`. `None` when the functions are not
  /// defined there.
  pub(super) fn minimize_from(&self, start: &[f64]) -> Option<Optimum> {
    let mut x = start.to_vec();
    self.clamp(&mut x);
    let mut best: Option<Optimum> = None;
    // A restart with the scales of the point reached picks up a search
    // that stalled because of the scales at its start.
    for _ in 0..4 {
      let end = self.sqp(&x)?;
      if end.unbounded {
        return Some(end);
      }
      let end = self.polish(end);
      x.clone_from(&end.x);
      let improved = best.as_ref().is_none_or(|b| end.better_than(b));
      if improved {
        best = Some(end);
      } else {
        break;
      }
    }
    best
  }

  fn sqp(&self, start: &[f64]) -> Option<Optimum> {
    const MAX_ITERATIONS: usize = 150;
    let n = start.len();
    let m = self.constraints.len();
    // x = scale * u
    let scale: Vec<f64> = start
      .iter()
      .zip(self.lower.iter().zip(&self.upper))
      .map(|(x, (l, u))| {
        let s = x.abs().max(1.0);
        if u - l > 0.0 { s.min(u - l) } else { s }
      })
      .collect();
    let scaled = |g: Vec<f64>, by: f64| -> Vec<f64> {
      g.iter().zip(&scale).map(|(g, s)| g * s * by).collect()
    };
    let norm = |g: &[f64]| g.iter().fold(0.0f64, |m, g| m.max(g.abs()));
    let mut x = start.to_vec();
    let (f0, g0) = Self::gradient(&self.objective, &x)?;
    let g0 = scaled(g0, 1.0);
    let f_scale = self.sign
      / match norm(&g0) {
        g if g > 0.0 => g,
        _ => f0.abs().max(1.0),
      };
    let mut c_scale = Vec::with_capacity(m);
    for c in &self.constraints {
      let (v, g) = Self::gradient(&c.g, &x)?;
      c_scale.push(
        1.0
          / match norm(&scaled(g, 1.0)) {
            g if g > 0.0 => g,
            _ => v.abs().max(1.0),
          },
      );
    }
    let values = |x: &[f64]| -> Option<(f64, Vec<f64>)> {
      let f = f_scale * self.objective.eval(x);
      let c: Vec<f64> = self
        .constraints
        .iter()
        .zip(&c_scale)
        .map(|(c, s)| s * c.g.eval(x))
        .collect();
      (f.is_finite() && c.iter().all(|c| c.is_finite())).then_some((f, c))
    };
    type Derivatives = (Vec<f64>, Vec<Vec<f64>>);
    let derivatives = |x: &[f64]| -> Option<Derivatives> {
      let (_, g) = Self::gradient(&self.objective, x)?;
      let mut a = Vec::with_capacity(m);
      for (c, s) in self.constraints.iter().zip(&c_scale) {
        a.push(scaled(Self::gradient(&c.g, x)?.1, *s));
      }
      Some((scaled(g, f_scale), a))
    };
    let penalty_terms = |c: &[f64], mu: &[f64]| -> f64 {
      self
        .constraints
        .iter()
        .zip(c)
        .zip(mu)
        .map(|((k, c), mu)| {
          mu * if k.equation { c.abs() } else { (-c).max(0.0) }
        })
        .sum()
    };
    let equations: Vec<bool> = self
      .constraints
      .iter()
      .map(|c| c.equation)
      .chain(std::iter::repeat_n(false, 2 * n))
      .collect();
    let (mut f, mut c) = values(&x)?;
    let (mut g, mut a) = derivatives(&x)?;
    let mut b = identity(n, 1.0);
    let mut mu = vec![0.0; m];
    let mut just_reset = true;
    for _ in 0..MAX_ITERATIONS {
      // Rows of the linearized constraints, the box last.
      let box_rows = |c: &[f64]| {
        let mut rows = a.clone();
        let mut rhs: Vec<f64> = c.iter().map(|c| -c).collect();
        for i in 0..n {
          for (bound, dir) in [(self.lower[i], 1.0), (self.upper[i], -1.0)] {
            let mut row = vec![0.0; n];
            row[i] = dir;
            rows.push(row);
            rhs.push(dir * (bound - x[i]) / scale[i]);
          }
        }
        (rows, rhs)
      };
      let (rows, rhs) = box_rows(&c);
      let Some((p, lambda)) = solve_qp(&b, &g, &rows, &rhs, &equations) else {
        if just_reset {
          break;
        }
        b = identity(n, 1.0);
        just_reset = true;
        continue;
      };
      for (mu, l) in mu.iter_mut().zip(&lambda) {
        *mu = l.abs().max(f64::midpoint(*mu, l.abs()));
      }
      let infeasibility = penalty_terms(&c, &vec![1.0; m]);
      let model_drop = dot(&g, &p)
        - penalty_terms(
          &c,
          &mu.iter().map(|m| 1.5 * m + 1e-3).collect::<Vec<_>>(),
        );
      let step_size = p
        .iter()
        .zip(x.iter().zip(&scale))
        .fold(0.0f64, |m, (p, (x, s))| {
          m.max(p.abs() / (x.abs() / s).max(1.0))
        });
      if step_size <= 1e-13
        || (infeasibility <= 1e-13
          && model_drop.abs() <= 1e-16 * f.abs().max(1e-10))
      {
        break;
      }
      let weights: Vec<f64> = mu.iter().map(|m| 1.5 * m + 1e-3).collect();
      let merit = f + penalty_terms(&c, &weights);
      let slope = model_drop.min(0.0);
      let step_to = |p: &[f64], t: f64| -> Vec<f64> {
        let mut y: Vec<f64> = x
          .iter()
          .zip(p.iter().zip(&scale))
          .map(|(x, (p, s))| x + t * p * s)
          .collect();
        self.clamp(&mut y);
        y
      };
      let noise = 1e-15 * merit.abs();
      let accept = |y: &[f64], t: f64| -> Option<(f64, Vec<f64>)> {
        let (fy, cy) = values(y)?;
        (fy + penalty_terms(&cy, &weights) <= merit + 1e-4 * t * slope + noise)
          .then_some((fy, cy))
      };
      let mut next = None;
      let mut t = 1.0;
      for trial in 0..50 {
        let y = step_to(&p, t);
        if let Some((fy, cy)) = accept(&y, t) {
          next = Some((y, fy, cy));
          break;
        }
        // The full step along a curved constraint raises the merit by the
        // curvature alone (the Maratos effect): step back onto it first.
        if trial == 0
          && m > 0
          && let Some((_, cy)) = values(&y)
        {
          let shifted: Vec<f64> =
            cy.iter().zip(&a).map(|(c, row)| c - dot(row, &p)).collect();
          let (rows, rhs) = box_rows(&shifted);
          if let Some((q, _)) = solve_qp(&b, &g, &rows, &rhs, &equations) {
            let y = step_to(&q, 1.0);
            if let Some((fy, cy)) = accept(&y, 1.0) {
              next = Some((y, fy, cy));
              break;
            }
          }
        }
        t *= if trial < 4 { 0.5 } else { 0.2 };
      }
      let moved = next.filter(|(y, ..)| *y != x);
      let Some((y, fy, cy)) = moved else {
        if just_reset {
          break;
        }
        b = identity(n, 1.0);
        just_reset = true;
        continue;
      };
      let Some((gy, ay)) = derivatives(&y) else {
        x = y;
        break;
      };
      // Damped BFGS on the gradient of the Lagrangian.
      let s: Vec<f64> = y
        .iter()
        .zip(x.iter().zip(&scale))
        .map(|(y, (x, s))| (y - x) / s)
        .collect();
      let mut d: Vec<f64> = gy.iter().zip(&g).map(|(a, b)| a - b).collect();
      for (j, l) in lambda.iter().take(m).enumerate() {
        for i in 0..n {
          d[i] -= l * (ay[j][i] - a[j][i]);
        }
      }
      if just_reset {
        let (sd, dd) = (dot(&s, &d), dot(&d, &d));
        if sd > 1e-12 * dd.sqrt() * dot(&s, &s).sqrt() && sd > 0.0 {
          b = identity(n, (dd / sd).clamp(1e-8, 1e8));
        }
      }
      just_reset = false;
      let bs: Vec<f64> = b.iter().map(|row| dot(row, &s)).collect();
      let sbs = dot(&s, &bs);
      let sd = dot(&s, &d);
      if sbs > 0.0 {
        let theta = if sd >= 0.2 * sbs {
          1.0
        } else {
          0.8 * sbs / (sbs - sd)
        };
        let r: Vec<f64> = d
          .iter()
          .zip(&bs)
          .map(|(d, bs)| theta * d + (1.0 - theta) * bs)
          .collect();
        let sr = dot(&s, &r);
        for i in 0..n {
          for j in 0..n {
            b[i][j] += r[i] * r[j] / sr - bs[i] * bs[j] / sbs;
          }
        }
      }
      (x, f, c, g, a) = (y, fy, cy, gy, ay);
      if f < -UNBOUNDED
        && self.value(&x) < -UNBOUNDED * f0.abs().max(1.0)
        && self.violation(&x) <= FEASIBLE
      {
        let mut end = self.optimum(x);
        end.unbounded = true;
        return Some(end);
      }
    }
    Some(self.optimum(x))
  }

  /// Newton steps on the conditions for an optimum with the constraints
  /// that hold with equality at `end`: they bring the point to the last
  /// digits, where the values of the objective no longer tell points apart.
  fn polish(&self, end: Optimum) -> Optimum {
    if self.slow || !self.smooth || end.violation > 1e-5 {
      return end;
    }
    let n = end.x.len();
    let mut x = end.x.clone();
    let near = |v: f64, size: f64| v.abs() <= 1e-6 * size.max(1.0);
    let free: Vec<usize> = (0..n)
      .filter(|&i| {
        !near(x[i] - self.lower[i], x[i].abs())
          && !near(x[i] - self.upper[i], x[i].abs())
      })
      .collect();
    for i in 0..n {
      for bound in [self.lower[i], self.upper[i]] {
        if near(x[i] - bound, x[i].abs()) {
          x[i] = bound;
        }
      }
    }
    let active: Vec<&Constraint> = self
      .constraints
      .iter()
      .filter(|c| {
        let (b, s) = (c.sides.0.eval(&x), c.sides.1.eval(&x));
        c.equation || near(b - s, b.abs().max(s.abs()))
      })
      .collect();
    let k = active.len();
    if free.is_empty() || k > free.len() {
      let snapped = self.optimum(x);
      return if snapped.violation <= end.violation.max(1e-12)
        && snapped.value <= end.value
      {
        snapped
      } else {
        end
      };
    }
    // Gradients in the free variables: the objective, then the constraints.
    let gradients = |x: &[f64]| -> Option<(Vec<Vec<f64>>, Vec<f64>)> {
      let mut rows = Vec::with_capacity(k + 1);
      let mut values = Vec::with_capacity(k);
      let pick = |g: Vec<f64>| free.iter().map(|&i| g[i]).collect::<Vec<_>>();
      let (_, g) = Self::gradient(&self.objective, x)?;
      rows.push(pick(g).iter().map(|g| self.sign * g).collect());
      for c in &active {
        let (v, g) = Self::gradient(&c.g, x)?;
        values.push(v);
        rows.push(pick(g));
      }
      Some((rows, values))
    };
    let multipliers = |rows: &[Vec<f64>]| -> Option<Vec<f64>> {
      let columns: Vec<&Vec<f64>> = rows[1..].iter().collect();
      least_squares(&columns, &rows[0])
    };
    let residual = |rows: &[Vec<f64>], lambda: &[f64], values: &[f64]| {
      let mut r = rows[0].clone();
      for (row, l) in rows[1..].iter().zip(lambda) {
        for (r, a) in r.iter_mut().zip(row) {
          *r -= l * a;
        }
      }
      let size = rows[0]
        .iter()
        .fold(0.0f64, |m, g| m.max(g.abs()))
        .max(1e-300);
      let stationary = r.iter().fold(0.0f64, |m, r| m.max(r.abs()));
      let off = values
        .iter()
        .zip(&rows[1..])
        .map(|(v, row)| {
          v.abs() / row.iter().fold(1e-300, |m, g| g.abs().max(m))
        })
        .fold(0.0, f64::max);
      (
        r,
        if k == 0 {
          stationary
        } else {
          stationary / size
        } + off,
      )
    };
    let Some((mut rows, mut values)) = gradients(&x) else {
      return end;
    };
    let Some(mut lambda) = multipliers(&rows) else {
      return end;
    };
    let (mut r, mut error) = residual(&rows, &lambda, &values);
    let f = free.len();
    for _ in 0..6 {
      if error == 0.0 {
        break;
      }
      // The Hessian of the Lagrangian by central differences.
      let mut kkt = vec![vec![0.0; f + k]; f + k];
      let lagrangian = |x: &[f64]| -> Option<Vec<f64>> {
        let (rows, _) = gradients(x)?;
        Some(residual(&rows, &lambda, &[]).0)
      };
      let mut ok = true;
      for (col, &i) in free.iter().enumerate() {
        let h = 6e-6 * x[i].abs().max(1.0);
        let (mut hi, mut lo) = (x.clone(), x.clone());
        hi[i] += h;
        lo[i] -= h;
        let (Some(up), Some(down)) = (lagrangian(&hi), lagrangian(&lo)) else {
          ok = false;
          break;
        };
        for row in 0..f {
          kkt[row][col] = (up[row] - down[row]) / (hi[i] - lo[i]);
        }
      }
      if !ok {
        break;
      }
      let mut rhs = Vec::with_capacity(f + k);
      for i in 0..f {
        rhs.push(-r[i]);
        for j in 0..k {
          kkt[i][f + j] = -rows[j + 1][i];
          kkt[f + j][i] = rows[j + 1][i];
        }
      }
      rhs.extend(values.iter().map(|v| -v));
      let Some(step) = super::solve::solve_dense_linear_system(&kkt, &rhs)
      else {
        break;
      };
      let mut y = x.clone();
      for (&i, s) in free.iter().zip(&step) {
        y[i] += s;
      }
      let far = free
        .iter()
        .zip(&step)
        .any(|(&i, s)| s.is_nan() || s.abs() > 1e-2 * x[i].abs().max(1.0));
      if far {
        break;
      }
      let Some((rows_y, values_y)) = gradients(&y) else {
        break;
      };
      let Some(lambda_y) = multipliers(&rows_y) else {
        break;
      };
      let (ry, error_y) = residual(&rows_y, &lambda_y, &values_y);
      if error_y.is_nan() || error_y >= error {
        break;
      }
      (x, rows, values, lambda, r, error) =
        (y, rows_y, values_y, lambda_y, ry, error_y);
    }
    let polished = self.optimum(x);
    let slack = 1e-9 * end.value.abs().max(1.0);
    let tied = polished.violation <= end.violation.max(1e-13)
      && polished.value <= end.value + 1e-14 * end.value.abs().max(1.0);
    // An infeasible end looks better than it is.
    let repaired = polished.violation < end.violation
      && polished.value
        <= end.value
          + slack.max(10.0 * end.violation * end.value.abs().max(1.0));
    if tied || repaired { polished } else { end }
  }

  /// The global search: the local search from the best points of a grid (or
  /// a low-discrepancy sequence, in many variables) over the box, whose
  /// missing sides are put near the origin. The distinct ends, best first.
  pub(super) fn minimize_global(&self) -> Vec<Optimum> {
    let n = self.lower.len();
    if self.lower.iter().zip(&self.upper).any(|(l, u)| l > u) {
      return Vec::new();
    }
    let mut ends: Vec<Optimum> = Vec::new();
    // Feasible points can be far out (`x y >= 10^8`): widen the region
    // until a search ends in one.
    for reach in [10.0, 1e3, 1e5] {
      let region: Vec<(f64, f64)> = self
        .lower
        .iter()
        .zip(&self.upper)
        .map(|(&l, &u)| match (l.is_finite(), u.is_finite()) {
          (true, true) => (l, u),
          (true, false) => (l, l + 2.0 * reach),
          (false, true) => (u - 2.0 * reach, u),
          (false, false) => (-reach, reach),
        })
        .zip(&self.relevant)
        .map(|((l, u), relevant)| {
          if *relevant {
            (l, u)
          } else {
            let x = 0f64.max(l).min(u);
            (x, x)
          }
        })
        .collect();
      let starts = self.starts(&region);
      let mut keep = |end: Optimum| {
        let known = ends.iter().any(|e| {
          e.x
            .iter()
            .zip(&end.x)
            .all(|(a, b)| (a - b).abs() <= 1e-7 * a.abs().max(b.abs()).max(1.0))
        });
        if !known {
          ends.push(end);
        }
      };
      let mut feasible = false;
      for start in &starts {
        let Some(end) = self.minimize_from(start) else {
          continue;
        };
        if end.unbounded {
          return vec![end];
        }
        feasible |= end.feasible();
        keep(end);
      }
      // Kinks stop the smooth search, and so do functions defined only on
      // a thin set.
      if !self.smooth || !feasible {
        for start in starts.iter().take(8) {
          let mut end = self.simplex_from(start);
          if let Some(refined) = self.minimize_from(&end.x)
            && refined.better_than(&end)
          {
            end = refined;
          }
          keep(end);
        }
      }
      let bounded =
        (0..n).all(|i| self.lower[i].is_finite() && self.upper[i].is_finite());
      if bounded || ends.iter().any(Optimum::feasible) {
        break;
      }
    }
    ends.sort_by(|a, b| {
      (!a.feasible()).cmp(&!b.feasible()).then(
        if a.feasible() && b.feasible() {
          a.value.total_cmp(&b.value)
        } else {
          a.violation.total_cmp(&b.violation)
        },
      )
    });
    // Of several optima, the lexicographically least point comes first.
    if let Some(best) = ends.first()
      && best.feasible()
    {
      let limit = best.value + 1e-10 * best.value.abs().max(1e-6);
      let tied = ends
        .iter()
        .take_while(|e| e.feasible() && e.value <= limit)
        .count();
      ends[..tied].sort_by(|a, b| {
        a.x
          .iter()
          .zip(&b.x)
          .find(|(a, b)| (*a - *b).abs() > 1e-6 * a.abs().max(1.0))
          .map_or(std::cmp::Ordering::Equal, |(a, b)| a.total_cmp(b))
      });
    }
    ends
  }

  /// A simplex search of the objective plus a growing multiple of the
  /// violation, which needs no derivatives.
  fn simplex_from(&self, start: &[f64]) -> Optimum {
    let n = start.len();
    let scale: Vec<f64> = start
      .iter()
      .zip(self.lower.iter().zip(&self.upper))
      .map(|(x, (l, u))| {
        let s = x.abs().max(1.0);
        if u - l > 0.0 { s.min(u - l) } else { s }
      })
      .collect();
    let point = |u: &[f64]| -> Vec<f64> {
      let mut x: Vec<f64> = u.iter().zip(&scale).map(|(u, s)| u * s).collect();
      self.clamp(&mut x);
      x
    };
    let mut u: Vec<f64> =
      start.iter().zip(&scale).map(|(x, s)| x / s).collect();
    // The change of the objective over the first simplex is its unit.
    let f0 = self.value(start);
    let size = (0..n)
      .map(|i| {
        let mut v = u.clone();
        v[i] += 0.5;
        (self.value(&point(&v)) - f0).abs()
      })
      .filter(|d| d.is_finite())
      .fold(0.0, f64::max);
    let size = if size > 0.0 { size } else { f0.abs().max(1.0) };
    for (k, mu) in [1e1, 1e3, 1e5, 1e7, 1e9].into_iter().enumerate() {
      let penalized = |u: &[f64]| -> f64 {
        let x = point(u);
        // Leaving the box must not look flat.
        let outside: f64 = u
          .iter()
          .zip(x.iter().zip(&scale))
          .map(|(u, (x, s))| (u - x / s).abs())
          .sum();
        let f =
          self.value(&x) / size + mu * (self.total_violation(&x) + outside);
        if f.is_finite() { f } else { f64::INFINITY }
      };
      // A collapsed simplex cannot follow an active constraint: restart it
      // where it stopped.
      let mut previous = f64::INFINITY;
      for _ in 0..12 {
        u = super::solve::nelder_mead_min(
          &penalized,
          &u,
          0.5 / (k as f64 + 1.0),
          n,
        );
        let f = penalized(&u);
        if (previous - f).abs() <= 1e-12 * (1.0 + f.abs()) {
          break;
        }
        previous = f;
      }
    }
    self.optimum(point(&u))
  }

  /// The sum of the relative violations of the constraints.
  fn total_violation(&self, x: &[f64]) -> f64 {
    self.constraints.iter().map(|c| c.violation(x)).sum()
  }

  /// Starting points in a region: those of a sample that beat their
  /// neighbors, judged by the objective plus a multiple of the violation.
  fn starts(&self, region: &[(f64, f64)]) -> Vec<Vec<f64>> {
    let n = region.len();
    let max_starts = if self.slow { 4 } else { 24 };
    let varying = region.iter().filter(|(l, u)| u > l).count();
    let per_dim = match (varying, self.slow) {
      (0, _) => 1,
      (1, _) => 41,
      (2, false) => 15,
      (3, false) => 9,
      (4, false) => 5,
      (2, true) => 7,
      (3, true) => 4,
      _ => 0,
    };
    let at = |fractions: &[f64]| -> Vec<f64> {
      fractions
        .iter()
        .zip(region)
        .map(|(t, (l, u))| l + t * (u - l))
        .collect()
    };
    let mut points: Vec<Vec<f64>> = Vec::new();
    // Position and stride of each grid digit; a fixed variable has none.
    let per_dim: usize = per_dim;
    let strides: Vec<usize> = region
      .iter()
      .scan(1, |stride, (l, u)| {
        let own = *stride;
        Some(if u > l {
          *stride *= per_dim.max(1);
          own
        } else {
          0
        })
      })
      .collect();
    if per_dim > 0 {
      for k in 0..per_dim.pow(varying as u32) {
        let fractions: Vec<f64> = strides
          .iter()
          .map(|&stride| {
            if stride == 0 {
              return 0.5;
            }
            (k / stride % per_dim) as f64 / (per_dim - 1) as f64
          })
          .collect();
        points.push(at(&fractions));
      }
    } else {
      let primes = super::solve::first_primes(n);
      points.push(at(&vec![0.5; n]));
      let count = if self.slow { 30 } else { 1000 };
      for k in 1..=count {
        let fractions: Vec<f64> = primes
          .iter()
          .map(|&p| super::solve::radical_inverse(k, p))
          .collect();
        points.push(at(&fractions));
      }
    }
    let judged: Vec<(f64, f64)> = points
      .iter()
      .map(|x| (self.value(x), self.violation(x)))
      .collect();
    let mut sizes: Vec<f64> = judged
      .iter()
      .map(|j| j.0.abs())
      .filter(|v| v.is_finite())
      .collect();
    sizes.sort_by(f64::total_cmp);
    let typical = sizes.get(sizes.len() / 2).map_or(1.0, |v| v.max(1e-300));
    let rank: Vec<f64> =
      judged.iter().map(|(f, v)| f / typical + 10.0 * v).collect();
    let mut order: Vec<usize> =
      (0..points.len()).filter(|&i| rank[i].is_finite()).collect();
    order.sort_by(|&a, &b| rank[a].total_cmp(&rank[b]));
    let is_valley = |i: usize| -> bool {
      if per_dim == 0 {
        return true;
      }
      for &stride in strides.iter().filter(|s| **s > 0) {
        let digit = i / stride % per_dim;
        if (digit > 0 && rank[i - stride] < rank[i])
          || (digit + 1 < per_dim && rank[i + stride] < rank[i])
        {
          return false;
        }
      }
      true
    };
    let mut chosen: Vec<usize> = order
      .iter()
      .copied()
      .filter(|&i| is_valley(i))
      .take(max_starts)
      .collect();
    // Fill up with the best of the others, then a few spread over the
    // whole sample.
    let others: Vec<usize> = order
      .iter()
      .copied()
      .filter(|i| !chosen.contains(i))
      .collect();
    let best = others.iter().copied().take(max_starts / 4);
    let spread = others.iter().copied().step_by((others.len() / 4).max(1));
    let extra: Vec<usize> = best.chain(spread).collect();
    chosen.extend(extra);
    chosen.dedup();
    chosen.truncate(max_starts + max_starts / 2);
    chosen.into_iter().map(|i| points[i].clone()).collect()
  }
}

/// The index of a bare variable.
fn variable(node: &NumNode) -> Option<usize> {
  match node {
    NumNode::Var(i) => Some(*i),
    _ => None,
  }
}

fn identity(n: usize, diagonal: f64) -> Vec<Vec<f64>> {
  (0..n)
    .map(|i| {
      (0..n)
        .map(|j| if i == j { diagonal } else { 0.0 })
        .collect()
    })
    .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
  a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The step `p` minimizing `p.b.p/2 + g.p` with `rows.p >= rhs` (equality
/// where `equations` says so), and the multipliers. Inconsistent rows are
/// relaxed together by the least common factor.
fn solve_qp(
  b: &[Vec<f64>],
  g: &[f64],
  rows: &[Vec<f64>],
  rhs: &[f64],
  equations: &[bool],
) -> Option<(Vec<f64>, Vec<f64>)> {
  if let Some(solution) = strict_qp(b, g, rows, rhs, equations) {
    return Some(solution);
  }
  // One more variable `d` in 0..1 that scales the violated constants:
  // d = 1, p = 0 satisfies every row.
  let n = g.len();
  let mut b2: Vec<Vec<f64>> = b
    .iter()
    .map(|row| row.iter().copied().chain([0.0]).collect())
    .collect();
  b2.push(vec![0.0; n + 1]);
  let mut g2 = g.to_vec();
  g2.push(0.0);
  let mut rows2: Vec<Vec<f64>> = rows
    .iter()
    .zip(rhs.iter().zip(equations))
    .map(|(row, (r, eq))| {
      let slack = if *eq || *r > 0.0 { *r } else { 0.0 };
      row.iter().copied().chain([slack]).collect()
    })
    .collect();
  let mut rhs2 = rhs.to_vec();
  let mut equations2 = equations.to_vec();
  for (dir, r) in [(1.0, 0.0), (-1.0, -1.0)] {
    let mut row = vec![0.0; n + 1];
    row[n] = dir;
    rows2.push(row);
    rhs2.push(r);
    equations2.push(false);
  }
  for weight in [1e2, 1e4, 1e6] {
    b2[n][n] = weight;
    if let Some((mut p, mut lambda)) =
      strict_qp(&b2, &g2, &rows2, &rhs2, &equations2)
    {
      p.truncate(n);
      lambda.truncate(rows.len());
      return Some((p, lambda));
    }
  }
  None
}

/// [`solve_qp`] without relaxation: the problem turned into a least-distance
/// problem and that into nonnegative least squares (Lawson and Hanson).
fn strict_qp(
  b: &[Vec<f64>],
  g: &[f64],
  rows: &[Vec<f64>],
  rhs: &[f64],
  equations: &[bool],
) -> Option<(Vec<f64>, Vec<f64>)> {
  let n = g.len();
  // b = l.l^T
  let mut l = vec![vec![0.0; n]; n];
  for i in 0..n {
    for j in 0..=i {
      let s = b[i][j] - dot(&l[i][..j], &l[j][..j]);
      if i == j {
        if s.is_nan() || s <= 1e-14 * b[i][i].abs().max(1e-300) {
          return None;
        }
        l[i][i] = s.sqrt();
      } else {
        l[i][j] = s / l[j][j];
      }
    }
  }
  let forward = |v: &[f64]| -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
      y[i] = (v[i] - dot(&l[i][..i], &y[..i])) / l[i][i];
    }
    y
  };
  // z = l^T.p + l^-1.g turns the objective into |z|^2/2.
  let w = forward(g);
  let mut columns: Vec<Vec<f64>> = Vec::new();
  let mut origin: Vec<(usize, f64)> = Vec::new();
  let mut bounds: Vec<f64> = Vec::new();
  for (i, (row, r)) in rows.iter().zip(rhs).enumerate() {
    if *r == f64::NEG_INFINITY {
      continue;
    }
    let column = forward(row);
    let size = dot(&column, &column).sqrt();
    let h = r + dot(&column, &w);
    if size <= 1e-300 {
      // A row without variables holds or it doesn't.
      if h > 1e-10 || (equations[i] && h < -1e-10) {
        return None;
      }
      continue;
    }
    for dir in [1.0, -1.0] {
      if dir < 0.0 && !equations[i] {
        continue;
      }
      columns.push(column.iter().map(|c| dir * c / size).collect());
      bounds.push(dir * h / size);
      origin.push((i, dir / size));
    }
  }
  let mut lambda = vec![0.0; rows.len()];
  let mut z = vec![0.0; n];
  let far = bounds.iter().fold(0.0f64, |m, h| m.max(*h));
  if far > 0.0 {
    for (column, h) in columns.iter_mut().zip(&bounds) {
      column.push(h / far);
    }
    let mut target = vec![0.0; n + 1];
    target[n] = 1.0;
    let u = nonnegative_least_squares(&columns, &target)?;
    let mut r = vec![0.0; n + 1];
    r[n] = -1.0;
    for (column, u) in columns.iter().zip(&u) {
      for (r, c) in r.iter_mut().zip(column) {
        *r += u * c;
      }
    }
    // |r|^2 = -r[n], which vanishes when the rows contradict each other.
    if -r[n] <= 1e-11 {
      return None;
    }
    for i in 0..n {
      z[i] = -r[i] / r[n] * far;
    }
    for (u, (i, factor)) in u.iter().zip(&origin) {
      lambda[*i] += -u / r[n] * far * factor;
    }
  }
  let mut p: Vec<f64> = z.iter().zip(&w).map(|(z, w)| z - w).collect();
  for i in (0..n).rev() {
    let s: f64 = (i + 1..n).map(|j| l[j][i] * p[j]).sum();
    p[i] = (p[i] - s) / l[i][i];
  }
  p.iter().all(|p| p.is_finite()).then_some((p, lambda))
}

/// The `u >= 0` minimizing `|sum u_j column_j - target|`.
fn nonnegative_least_squares(
  columns: &[Vec<f64>],
  target: &[f64],
) -> Option<Vec<f64>> {
  let m = columns.len();
  let mut u = vec![0.0; m];
  let mut passive: Vec<usize> = Vec::new();
  let mut rejected: Vec<usize> = Vec::new();
  for _ in 0..(10 * m + 30) {
    let mut r = target.to_vec();
    for &j in &passive {
      for (r, c) in r.iter_mut().zip(&columns[j]) {
        *r -= u[j] * c;
      }
    }
    let next = (0..m)
      .filter(|j| !passive.contains(j) && !rejected.contains(j))
      .map(|j| (j, dot(&columns[j], &r)))
      .filter(|(_, w)| *w > 1e-13)
      .max_by(|a, b| a.1.total_cmp(&b.1));
    let Some((enter, _)) = next else {
      return Some(u);
    };
    passive.push(enter);
    let mut first = true;
    loop {
      let chosen: Vec<&Vec<f64>> =
        passive.iter().map(|&j| &columns[j]).collect();
      let solution = least_squares(&chosen, target);
      // A column that depends on the others, or that rounding alone made
      // attractive, must not enter.
      let Some(s) =
        solution.filter(|s| !first || *s.last().unwrap_or(&0.0) > 0.0)
      else {
        if !first {
          return None;
        }
        passive.pop();
        rejected.push(enter);
        break;
      };
      if first {
        rejected.clear();
      }
      first = false;
      if s.iter().all(|s| *s > 0.0) {
        for (&j, s) in passive.iter().zip(&s) {
          u[j] = *s;
        }
        break;
      }
      let t = passive
        .iter()
        .zip(&s)
        .filter(|(_, s)| **s <= 0.0)
        .map(|(&j, s)| u[j] / (u[j] - s))
        .fold(1.0, f64::min);
      for (&j, s) in passive.iter().zip(&s) {
        u[j] += t * (s - u[j]);
      }
      let gone = passive
        .iter()
        .zip(&s)
        .filter(|(_, s)| **s <= 0.0)
        .min_by(|a, b| u[*a.0].total_cmp(&u[*b.0]))
        .map(|(&j, _)| j)?;
      passive.retain(|&j| {
        let stays = j != gone && u[j] > 1e-300;
        if !stays {
          u[j] = 0.0;
        }
        stays
      });
    }
  }
  None
}

/// The least-squares solution for the given columns by Householder
/// reflections; `None` when they are linearly dependent.
fn least_squares(columns: &[&Vec<f64>], target: &[f64]) -> Option<Vec<f64>> {
  let k = columns.len();
  let rows = target.len();
  if k > rows {
    return None;
  }
  let mut a: Vec<Vec<f64>> = columns.iter().map(|c| (*c).clone()).collect();
  let mut y = target.to_vec();
  for j in 0..k {
    let full = dot(columns[j], columns[j]).sqrt();
    let size = dot(&a[j][j..], &a[j][j..]).sqrt();
    if size <= 1e-10 * full || size == 0.0 {
      return None;
    }
    let alpha = if a[j][j] > 0.0 { -size } else { size };
    let mut v = a[j][j..].to_vec();
    v[0] -= alpha;
    let vv = dot(&v, &v);
    let reflect = |x: &mut [f64]| {
      let t = 2.0 * dot(&v, &x[j..]) / vv;
      for (x, v) in x[j..].iter_mut().zip(&v) {
        *x -= t * v;
      }
    };
    for column in a.iter_mut().skip(j) {
      reflect(column);
    }
    reflect(&mut y);
  }
  let mut s = vec![0.0; k];
  for i in (0..k).rev() {
    let tail: f64 = (i + 1..k).map(|j| a[j][i] * s[j]).sum();
    s[i] = (y[i] - tail) / a[i][i];
  }
  Some(s)
}
