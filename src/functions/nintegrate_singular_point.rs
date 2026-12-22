//! `NIntegrate` over a box where the integrand is singular at single points,
//! like `(x^2 + y^2)^(-7/8)` at the origin. An iterated quadrature needs its
//! inner integrals at scales no machine rule reaches there; instead the box
//! is cut into cells with the singular points at their corners, and each cell
//! into pyramids with that corner as the apex (the Duffy transformation). In
//! `x = c + a u, y = d + b u v` the singularity is a power of `u` alone, an
//! endpoint singularity the double exponential rule integrates.

use crate::functions::calculus_ast::{
  genz_malik_cubature, tanh_sinh, tanh_sinh_thorough,
};
use crate::functions::ode_ast::CompiledReal;
use crate::functions::polynomial_ast::contains_var;
use crate::syntax::{
  BinaryOperator, Expr, UnaryOperator, expr_children, substitute_variable,
};

/// Relative accuracy of the integral over one cell.
const GOAL: f64 = 1e-9;
/// Singular points a box may hold.
const MAX_POINTS: usize = 4;

fn evaluate(e: &Expr) -> Option<Expr> {
  crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(e)).ok()
}

/// The integral of `integrand` over the box from `lo` to `hi` in two or three
/// dimensions, when it has isolated singular points in the box and is
/// integrable there; `None` otherwise.
pub fn integral_with_singular_points(
  integrand: &Expr,
  vars: &[String],
  lo: &[f64],
  hi: &[f64],
) -> Option<f64> {
  if !matches!(vars.len(), 2 | 3) {
    return None;
  }
  let evaluated = evaluate(integrand)?;
  let mut bases = Vec::new();
  collect_singular_bases(&evaluated, &mut bases);
  bases.retain(|b| vars.iter().all(|v| contains_var(b, v)));
  let mut points: Vec<Vec<f64>> = Vec::new();
  for base in &bases {
    for p in isolated_zeros(base, vars, lo, hi) {
      if !points.contains(&p) {
        points.push(p);
      }
    }
  }
  if points.is_empty() || points.len() > MAX_POINTS {
    return None;
  }
  let mut total = 0.0;
  for (cell_lo, cell_hi) in cells(&points, lo, hi) {
    total += cell_integral(&evaluated, vars, &points, &cell_lo, &cell_hi, 0)?;
  }
  total.is_finite().then_some(total)
}

/// The expressions in `e` whose zeros make it infinite: bases of negative
/// powers, denominators and arguments of `Log`.
fn collect_singular_bases(e: &Expr, out: &mut Vec<Expr>) {
  let mut push = |b: &Expr| {
    let b = positive_power_base(b);
    if !out
      .iter()
      .any(|o| crate::evaluator::pattern_matching::expr_equal(o, b))
    {
      out.push(b.clone());
    }
  };
  match e {
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      ("Power", [b, exponent]) if is_negative(exponent) => push(b),
      ("Divide", [_, b]) | ("Log", [b]) => push(b),
      _ => {}
    },
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if is_negative(right) => push(left),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      right,
      ..
    } => push(right),
    _ => {}
  }
  for child in expr_children(e) {
    collect_singular_bases(child, out);
  }
}

fn is_negative(exponent: &Expr) -> bool {
  match exponent {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => crate::functions::math_ast::try_eval_to_f64(operand)
      .is_some_and(|v| v > 0.0),
    _ => crate::functions::math_ast::try_eval_to_f64(exponent)
      .is_some_and(|v| v < 0.0),
  }
}

/// `b` of `b^q` with a positive number `q`, whose zeros are the same and
/// whose derivatives do not blow up at them; `e` itself otherwise.
fn positive_power_base(e: &Expr) -> &Expr {
  let (base, exponent) = match e {
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      ("Sqrt", [b]) => return positive_power_base(b),
      ("Power", [b, q]) => (b, q),
      _ => return e,
    },
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return e,
  };
  if crate::functions::math_ast::try_eval_to_f64(exponent)
    .is_some_and(|q| q > 0.0)
  {
    positive_power_base(base)
  } else {
    e
  }
}

/// The points of the box where `base`, which is nowhere negative on it,
/// vanishes alone in its neighborhood.
fn isolated_zeros(
  base: &Expr,
  vars: &[String],
  lo: &[f64],
  hi: &[f64],
) -> Vec<Vec<f64>> {
  let n = vars.len();
  let derivative = |e: &Expr, v: &String| {
    evaluate(&Expr::FunctionCall {
      name: "D".to_string(),
      args: vec![e.clone(), Expr::Identifier(v.clone())].into(),
    })
  };
  let compiled =
    || -> Option<(CompiledReal, Vec<CompiledReal>, Vec<CompiledReal>)> {
      let value = CompiledReal::new(base, vars)?;
      let gradient: Vec<Expr> = vars
        .iter()
        .map(|v| derivative(base, v))
        .collect::<Option<_>>()?;
      let mut hessian = Vec::with_capacity(n * n);
      for g in &gradient {
        for v in vars {
          hessian.push(CompiledReal::new(&derivative(g, v)?, vars)?);
        }
      }
      let gradient = gradient
        .iter()
        .map(|g| CompiledReal::new(g, vars))
        .collect::<Option<_>>()?;
      Some((value, gradient, hessian))
    };
  let Some((value, gradient, hessian)) = compiled() else {
    return Vec::new();
  };

  // A grid shows the sign of the base and where to start from.
  let steps: usize = if n == 2 { 12 } else { 6 };
  let mut grid: Vec<(f64, Vec<f64>)> = Vec::new();
  for index in 0..(steps + 1).pow(n as u32) {
    let mut rest = index;
    let x: Vec<f64> = (0..n)
      .map(|k| {
        let i = rest % (steps + 1);
        rest /= steps + 1;
        lo[k] + (hi[k] - lo[k]) * i as f64 / steps as f64
      })
      .collect();
    let v = value.eval(&x);
    if v.is_nan() || v < 0.0 {
      return Vec::new();
    }
    grid.push((v, x));
  }
  grid.sort_by(|a, b| a.0.total_cmp(&b.0));
  let scale = grid.last().map_or(0.0, |g| g.0);
  if scale == 0.0 {
    return Vec::new();
  }

  let mut zeros: Vec<Vec<f64>> = Vec::new();
  for (_, start) in grid.iter().take(4 * MAX_POINTS) {
    let mut x = start.clone();
    for _ in 0..60 {
      let g: Vec<f64> = gradient.iter().map(|g| g.eval(&x)).collect();
      if g.iter().all(|v| *v == 0.0) {
        break;
      }
      let h: Vec<f64> = hessian.iter().map(|h| h.eval(&x)).collect();
      let Some(step) = solve_small(h, g) else {
        break;
      };
      let mut moved = false;
      for k in 0..n {
        let next = (x[k] - step[k]).clamp(lo[k], hi[k]);
        moved |= next != x[k];
        x[k] = next;
      }
      if !moved {
        break;
      }
    }
    // Coordinates such as 0.3 come out a rounding error off.
    for k in 0..n {
      let mut rounded = x.clone();
      let unit = 10f64.powi(10 - (hi[k] - lo[k]).log10().ceil() as i32);
      rounded[k] = (x[k] * unit).round() / unit + 0.0;
      if value.eval(&rounded) <= value.eval(&x) {
        x = rounded;
      }
    }
    if !value.eval(&x).abs().le(&(1e-28 * scale)) || zeros.contains(&x) {
      continue;
    }
    // Positive all around at a small distance: not a curve of zeros.
    let alone = (0..64).all(|i| {
      let angle = 0.1 + std::f64::consts::TAU * f64::from(i) / 64.0;
      let height = if n == 3 {
        2.0 * (f64::from(i) * 0.618_034).fract() - 1.0
      } else {
        0.0
      };
      let across = (1.0 - height * height).sqrt();
      let direction = [across * angle.cos(), across * angle.sin(), height];
      let y: Vec<f64> = (0..n)
        .map(|k| x[k] + 1e-3 * (hi[k] - lo[k]) * direction[k])
        .collect();
      value.eval(&y) > 1e-14 * scale
    });
    if alone {
      zeros.push(x);
    }
  }
  zeros
}

/// The solution of `m x == b` for a small dense matrix in row order.
fn solve_small(mut m: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
  let n = b.len();
  for c in 0..n {
    let p = (c..n)
      .max_by(|&i, &j| m[i * n + c].abs().total_cmp(&m[j * n + c].abs()))?;
    if m[p * n + c] == 0.0 || !m[p * n + c].is_finite() {
      return None;
    }
    if p != c {
      for k in 0..n {
        m.swap(p * n + k, c * n + k);
      }
      b.swap(p, c);
    }
    for r in (0..n).filter(|&r| r != c) {
      let factor = m[r * n + c] / m[c * n + c];
      for k in c..n {
        m[r * n + k] -= factor * m[c * n + k];
      }
      b[r] -= factor * b[c];
    }
  }
  Some((0..n).map(|k| b[k] / m[k * n + k]).collect())
}

type Cell = (Vec<f64>, Vec<f64>);

/// The box cut along every coordinate of the `points`.
fn cells(points: &[Vec<f64>], lo: &[f64], hi: &[f64]) -> Vec<Cell> {
  let mut out = vec![(Vec::new(), Vec::new())];
  for k in 0..lo.len() {
    let mut cuts: Vec<f64> = vec![lo[k], hi[k]];
    cuts.extend(points.iter().map(|p| p[k]));
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    out = out
      .into_iter()
      .flat_map(|(a, b): Cell| {
        cuts
          .windows(2)
          .map(|w| {
            let (mut a, mut b) = (a.clone(), b.clone());
            a.push(w[0]);
            b.push(w[1]);
            (a, b)
          })
          .collect::<Vec<_>>()
      })
      .collect();
  }
  out
}

fn cell_integral(
  integrand: &Expr,
  vars: &[String],
  points: &[Vec<f64>],
  lo: &[f64],
  hi: &[f64],
  depth: u32,
) -> Option<f64> {
  let n = lo.len();
  let is_corner =
    |p: &&Vec<f64>| (0..n).all(|k| p[k] == lo[k] || p[k] == hi[k]);
  let corners: Vec<&Vec<f64>> = points.iter().filter(is_corner).collect();
  match corners[..] {
    [] => {
      let compiled = CompiledReal::new(integrand, vars)?;
      let f = |x: &[f64]| compiled.eval(x);
      let (value, _, converged) =
        genz_malik_cubature(&f, lo, hi, 1, 100.0 * GOAL, 1e-300, 1_000_000)?;
      converged.then_some(value)
    }
    [corner] => corner_integral(integrand, vars, corner, lo, hi),
    _ if depth > 6 => None,
    // Halved until every piece has one singular corner.
    _ => {
      let axis =
        (0..n).find(|&k| corners.iter().any(|c| c[k] != corners[0][k]))?;
      let middle = f64::midpoint(lo[axis], hi[axis]);
      let (mut below, mut above) = (hi.to_vec(), lo.to_vec());
      below[axis] = middle;
      above[axis] = middle;
      Some(
        cell_integral(integrand, vars, points, lo, &below, depth + 1)?
          + cell_integral(integrand, vars, points, &above, hi, depth + 1)?,
      )
    }
  }
}

/// The integral over a cell singular at its `corner` only.
fn corner_integral(
  integrand: &Expr,
  vars: &[String],
  corner: &[f64],
  lo: &[f64],
  hi: &[f64],
) -> Option<f64> {
  let n = vars.len();
  // The integrand in coordinates relative to the corner, where the distance
  // to it keeps all its digits.
  let mut shifted = integrand.clone();
  for (v, c) in vars.iter().zip(corner) {
    if *c != 0.0 {
      let moved = Expr::FunctionCall {
        name: "Plus".to_string(),
        args: vec![Expr::Real(*c), Expr::Identifier(v.clone())].into(),
      };
      shifted = substitute_variable(&shifted, v, &moved);
    }
  }
  let compiled = CompiledReal::new(&evaluate(&shifted)?, vars)?;
  let sides: Vec<f64> = (0..n)
    .map(|k| {
      if corner[k] == lo[k] {
        hi[k] - lo[k]
      } else {
        lo[k] - hi[k]
      }
    })
    .collect();
  let volume: f64 = sides.iter().map(|s| s.abs()).product();
  // The integral over the slice at `u` through all the pyramids.
  let slice = |u: f64| -> Option<f64> {
    let mut total = 0.0;
    for apex in 0..n {
      let at = |v: &[f64]| -> f64 {
        let mut x = [0.0; 3];
        let mut others = v.iter();
        for k in 0..n {
          x[k] = sides[k]
            * u
            * if k == apex {
              1.0
            } else {
              *others.next().unwrap_or(&0.0)
            };
        }
        compiled.eval(&x[..n])
      };
      total += if n == 2 {
        tanh_sinh(&|v| Some(at(&[v])), 0.0, 1.0, 1e-2 * GOAL, None)?
      } else {
        let (value, _, converged) = genz_malik_cubature(
          &at,
          &[0.0, 0.0],
          &[1.0, 1.0],
          1,
          100.0 * GOAL,
          1e-300,
          200_000,
        )?;
        if !converged {
          return None;
        }
        value
      };
    }
    Some(volume * u.powi(n as i32 - 1) * total).filter(|v: &f64| v.is_finite())
  };
  // Not integrable where a slice grows like 1/u or faster.
  let (near, nearer) = (slice(1e-20)?, slice(1e-30)?);
  if near != 0.0 && (nearer / near).abs().log10() >= 9.99 {
    return None;
  }
  tanh_sinh_thorough(&slice, 0.0, 1.0, GOAL, None)
}
