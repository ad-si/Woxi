//! The optimum of a nonlinear function some of whose variables are integers.
//!
//! When all of them are, the integer points that can beat the best one found
//! so far are listed: the region they lie in is bounded by optimizing each
//! variable in it. A region too large for that, and one with real variables,
//! is searched by branch and bound over the problem for real variables.

use super::exact_optimize::Comparison;
use super::nonlinear_program::{NonlinearProgram, Optimum};
use crate::functions::math_ast::try_eval_to_f64;
use crate::syntax::{ComparisonOp, Expr};

/// The most integer points listed.
const MOST_POINTS: f64 = 3e6;

/// The most problems solved by branch and bound, and the most before there is
/// any solution.
const MOST_NODES: usize = 3000;
const MOST_FRUITLESS_NODES: usize = 300;

/// How far from an integer a value may be to count as one.
const INTEGRAL: f64 = 1e-6;

/// Relative violation up to which an integer point satisfies a constraint.
const EXACT: f64 = 1e-11;

pub(super) enum IntegerOptimum {
  /// The point, and whether the search shows that no other is better.
  Attained(Vec<f64>, bool),
  Unbounded,
  /// No point satisfies the constraints.
  Empty,
  Unknown,
}

/// Minimize (maximize) `objective` over the union of the `branches`, where
/// the variables marked in `integer` are integers.
pub(super) fn integer_optimum(
  objective: &Expr,
  maximize: bool,
  branches: &[Vec<Comparison>],
  vars: &[String],
  integer: &[bool],
) -> IntegerOptimum {
  let mut best: Option<(f64, Vec<f64>)> = None;
  let mut proven = true;
  for comparisons in branches {
    let comparisons = tightened(comparisons, vars, integer);
    let Some(mut search) =
      Search::new(objective, maximize, &comparisons, vars, integer)
    else {
      return IntegerOptimum::Unknown;
    };
    match search.run() {
      IntegerOptimum::Unbounded => return IntegerOptimum::Unbounded,
      IntegerOptimum::Unknown => return IntegerOptimum::Unknown,
      IntegerOptimum::Empty => {}
      IntegerOptimum::Attained(x, sure) => {
        proven &= sure;
        let value = search.program.value(&x);
        let better = best.as_ref().is_none_or(|(v, y)| {
          value < v - margin(*v)
            || value <= v + margin(*v)
              && x.partial_cmp(y) == Some(std::cmp::Ordering::Less)
        });
        if better {
          best = Some((value, x));
        }
      }
    }
  }
  match best {
    Some((_, x)) => IntegerOptimum::Attained(x, proven),
    None => IntegerOptimum::Empty,
  }
}

/// The size of a difference between objective values that rounding errors can
/// make.
fn margin(value: f64) -> f64 {
  1e-12 * value.abs().max(1e-3)
}

fn gcd(a: i128, b: i128) -> i128 {
  if b == 0 { a.abs() } else { gcd(b, a % b) }
}

/// Whether the left side of some equation is a multiple of a number for all
/// integers and its right side is not.
pub(super) fn indivisible(
  comparisons: &[Comparison],
  vars: &[String],
  integer: &[bool],
) -> bool {
  comparisons.iter().any(|(a, op, b)| {
    *op == ComparisonOp::Equal
      && integer_terms(a, b, vars, integer).is_some_and(
        |(terms, constant, _)| {
          let divisor = terms.into_iter().fold(0, gcd);
          divisor != 0 && constant % divisor != 0
        },
      )
  })
}

/// `a - b` times the least number `d` that makes it a polynomial with integer
/// coefficients: its coefficients, its constant term and `d`. `None` when it
/// is no polynomial with rational coefficients in the integer variables.
fn integer_terms(
  a: &Expr,
  b: &Expr,
  vars: &[String],
  integer: &[bool],
) -> Option<(Vec<i128>, i128, i128)> {
  let eval = crate::evaluator::evaluate_function_call_ast;
  let mentions = |v: &String| {
    [a, b]
      .iter()
      .any(|e| super::coefficient::expr_contains_identifier(e, v))
  };
  if vars.iter().zip(integer).any(|(v, i)| !i && mentions(v)) {
    return None;
  }
  let difference = eval("Subtract", &[a.clone(), b.clone()]).ok()?;
  let difference = eval("Rationalize", &[difference]).ok()?;
  let fraction = eval("Together", &[difference]).ok()?;
  let denominator =
    eval("Denominator", std::slice::from_ref(&fraction)).ok()?;
  let numerator = eval("Numerator", &[fraction]).ok()?;
  let names = vars.iter().map(|v| Expr::Identifier(v.clone())).collect();
  let rules = eval("CoefficientRules", &[numerator, Expr::List(names)]).ok()?;
  let (Expr::List(rules), Expr::Integer(denominator @ 1..)) =
    (&rules, &denominator)
  else {
    return None;
  };
  let mut terms = Vec::new();
  let mut constant = 0;
  for rule in rules {
    let Expr::Rule {
      pattern,
      replacement,
    } = rule
    else {
      return None;
    };
    let (Expr::List(powers), Expr::Integer(c)) =
      (pattern.as_ref(), replacement.as_ref())
    else {
      return None;
    };
    if powers.iter().all(|p| matches!(p, Expr::Integer(0))) {
      constant = *c;
    } else {
      terms.push(*c);
    }
  }
  Some((terms, constant, *denominator))
}

/// The comparisons and the objective with their rational coefficients scaled
/// up to integers; `None` when there are other coefficients.
pub(super) fn with_whole_coefficients(
  objective: &Expr,
  comparisons: &[Comparison],
) -> Option<(Expr, Vec<Expr>)> {
  let eval = crate::evaluator::evaluate_function_call_ast;
  let whole = |e: Expr| -> Option<Expr> {
    let fraction = eval("Together", &[eval("Rationalize", &[e]).ok()?]).ok()?;
    let denominator =
      eval("Denominator", std::slice::from_ref(&fraction)).ok()?;
    if !matches!(denominator, Expr::Integer(1..)) {
      return None;
    }
    eval("Numerator", &[fraction]).ok()
  };
  let comparisons = comparisons
    .iter()
    .map(|(a, op, b)| {
      let difference = eval("Subtract", &[a.clone(), b.clone()]).ok()?;
      Some(Expr::Comparison {
        operands: vec![whole(difference)?, Expr::Integer(0)],
        operators: vec![*op],
      })
    })
    .collect::<Option<_>>()?;
  Some((whole(objective.clone())?, comparisons))
}

/// A strict inequality between polynomials with rational coefficients in
/// integer variables says that the sides differ by at least one over the
/// common denominator.
fn tightened(
  comparisons: &[Comparison],
  vars: &[String],
  integer: &[bool],
) -> Vec<Comparison> {
  let shifted = |side: &Expr, by: i128, denominator: i128| {
    crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[
        side.clone(),
        crate::functions::math_ast::make_rational(by, denominator),
      ],
    )
    .ok()
  };
  comparisons
    .iter()
    .map(|(a, op, b)| {
      let (closed, sign) = match op {
        ComparisonOp::Less => (ComparisonOp::LessEqual, -1),
        ComparisonOp::Greater => (ComparisonOp::GreaterEqual, 1),
        _ => return (a.clone(), *op, b.clone()),
      };
      let (mut left, mut right) = (a.clone(), b.clone());
      if let Some((_, _, d)) = integer_terms(a, b, vars, integer) {
        // Bounds on a variable are recognized by the number beside it.
        if try_eval_to_f64(a).is_some() {
          left = shifted(a, -sign, d).unwrap_or(left);
        } else {
          right = shifted(b, sign, d).unwrap_or(right);
        }
      }
      (left, closed, right)
    })
    .collect()
}

/// A part of the region in branch and bound: its box and the optimum there
/// when the variables may be real.
struct Node {
  lower: Vec<f64>,
  upper: Vec<f64>,
  relaxed: Optimum,
}

struct Search<'a> {
  objective: &'a Expr,
  maximize: bool,
  comparisons: &'a [Comparison],
  vars: &'a [String],
  integer: &'a [bool],
  program: NonlinearProgram,
  best: Option<Optimum>,
}

fn program_for(
  objective: &Expr,
  maximize: bool,
  comparisons: &[Comparison],
  vars: &[String],
  integer: &[bool],
) -> Option<NonlinearProgram> {
  let borrowed: Vec<(&Expr, ComparisonOp, &Expr)> =
    comparisons.iter().map(|(a, op, b)| (a, *op, b)).collect();
  let mut program =
    NonlinearProgram::new(objective, maximize, &borrowed, vars)?;
  for (i, _) in integer.iter().enumerate().filter(|(_, whole)| **whole) {
    program.lower[i] = (program.lower[i] - 1e-9).ceil();
    program.upper[i] = (program.upper[i] + 1e-9).floor();
  }
  Some(program)
}

impl<'a> Search<'a> {
  fn new(
    objective: &'a Expr,
    maximize: bool,
    comparisons: &'a [Comparison],
    vars: &'a [String],
    integer: &'a [bool],
  ) -> Option<Self> {
    Some(Self {
      program: program_for(objective, maximize, comparisons, vars, integer)?,
      objective,
      maximize,
      comparisons,
      vars,
      integer,
      best: None,
    })
  }

  fn run(&mut self) -> IntegerOptimum {
    let n = self.vars.len();
    if (0..n).any(|i| self.program.lower[i] > self.program.upper[i])
      || indivisible(self.comparisons, self.vars, self.integer)
    {
      return IntegerOptimum::Empty;
    }
    let ends = self.program.minimize_global();
    if let Some(end) = ends.first()
      && end.unbounded
    {
      // A point far out that is an integer one shows that these are no
      // better bounded.
      return match self.rounded(&end.x) {
        Some(near) if near.value < 0.5 * end.value => IntegerOptimum::Unbounded,
        _ => IntegerOptimum::Unknown,
      };
    }
    for end in ends.iter().take(8) {
      if let Some(near) = self.rounded(&end.x) {
        self.offer(near);
      }
    }
    // Better values may be approached without end.
    let mut endless = false;
    if self.integer.iter().all(|i| *i) {
      if self.best.is_none() {
        self.look_around();
      }
      self.descend();
      let region = self.region();
      endless = points(&region) > 1e15;
      if points(&region) <= MOST_POINTS {
        self.list(&region);
        return match &self.best {
          Some(best) => IntegerOptimum::Attained(best.x.clone(), true),
          None => IntegerOptimum::Empty,
        };
      }
    }
    let Some(relaxed) = ends.into_iter().next() else {
      return IntegerOptimum::Unknown;
    };
    let complete = self.branch_and_bound(relaxed) && !endless;
    match self.best.take() {
      Some(best) => IntegerOptimum::Attained(best.x, complete),
      None if complete => IntegerOptimum::Empty,
      None => IntegerOptimum::Unknown,
    }
  }

  fn offer(&mut self, end: Optimum) {
    if self
      .best
      .as_ref()
      .is_none_or(|b| end.value < b.value - margin(b.value))
    {
      self.best = Some(end);
    }
  }

  /// The best point whose integer variables are those of `x` rounded up or
  /// down.
  fn rounded(&mut self, x: &[f64]) -> Option<Optimum> {
    let open: Vec<usize> = (0..x.len())
      .filter(|&i| self.integer[i] && (x[i] - x[i].round()).abs() > INTEGRAL)
      .collect();
    let mut start: Vec<f64> = x.to_vec();
    for (x, whole) in start.iter_mut().zip(self.integer) {
      if *whole {
        *x = x.round();
      }
    }
    let mut best: Option<Optimum> = None;
    let combinations = 1usize << open.len().min(8);
    for choice in 0..combinations {
      for (bit, &i) in open.iter().take(8).enumerate() {
        start[i] = if choice >> bit & 1 == 0 {
          x[i].floor()
        } else {
          x[i].ceil()
        };
      }
      if let Some(end) = self.completed(&start)
        && best.as_ref().is_none_or(|b| end.value < b.value)
      {
        best = Some(end);
      }
    }
    best
  }

  /// The optimum for the integer variables as in `start`, if there is a
  /// feasible point.
  fn completed(&mut self, start: &[f64]) -> Option<Optimum> {
    if self.integer.iter().all(|i| *i) {
      let violation = self.program.violation(start);
      let value = self.program.value(start);
      return (violation <= EXACT && value.is_finite()).then(|| Optimum {
        x: start.to_vec(),
        value,
        violation,
        unbounded: false,
      });
    }
    let sides = (self.program.lower.clone(), self.program.upper.clone());
    let allowed = (0..start.len()).all(|i| {
      !self.integer[i] || (sides.0[i] <= start[i] && start[i] <= sides.1[i])
    });
    if !allowed {
      return None;
    }
    for (i, &x) in start.iter().enumerate() {
      if self.integer[i] {
        self.program.lower[i] = x;
        self.program.upper[i] = x;
      }
    }
    let end = self.program.minimize_global().into_iter().next();
    (self.program.lower, self.program.upper) = sides;
    end.filter(|e| e.feasible() && e.value.is_finite())
  }

  /// A first feasible integer point, from those around the origin or the
  /// given bounds.
  fn look_around(&mut self) {
    let n = self.vars.len();
    let side = (1e5f64.powf(1.0 / n as f64) as i64 - 1).clamp(2, 1000) as f64;
    let region: Vec<(f64, f64)> = (0..n)
      .map(|i| {
        let (l, u) = (self.program.lower[i], self.program.upper[i]);
        match (l.is_finite(), u.is_finite()) {
          (true, _) => (l, u.min(l + side)),
          (_, true) => (u - side, u),
          _ => (-(side / 2.0).floor(), (side / 2.0).floor()),
        }
      })
      .collect();
    if points(&region) <= MOST_POINTS {
      self.list(&region);
    }
  }

  /// Steps by one in one or two variables for as long as they lead to better
  /// points.
  fn descend(&mut self) {
    let n = self.vars.len();
    if n > 12 {
      return;
    }
    'steps: for _ in 0..1000 {
      let Some(best) = &self.best else {
        return;
      };
      let (x, value) = (best.x.clone(), best.value);
      for i in 0..n {
        for j in i..n {
          for (a, b) in [(1.0, 0.0), (-1.0, 0.0), (1.0, 1.0), (1.0, -1.0)]
            .into_iter()
            .chain([(-1.0, 1.0), (-1.0, -1.0)])
          {
            if (j == i) != (b == 0.0) {
              continue;
            }
            let mut y = x.clone();
            y[i] += a;
            y[j] += b;
            if let Some(end) = self.completed(&y)
              && end.value < value - margin(value)
            {
              self.best = Some(end);
              continue 'steps;
            }
          }
        }
      }
      return;
    }
  }

  /// A box around the points that are no worse than the best one.
  fn region(&self) -> Vec<(f64, f64)> {
    let mut comparisons = self.comparisons.to_vec();
    if let Some(best) = &self.best {
      let slack = 1e-6 * best.value.abs().max(1.0);
      let (level, op) = if self.maximize {
        (-best.value - slack, ComparisonOp::GreaterEqual)
      } else {
        (best.value + slack, ComparisonOp::LessEqual)
      };
      comparisons.push((self.objective.clone(), op, Expr::Real(level)));
    }
    (0..self.vars.len())
      .map(|i| {
        let given = (self.program.lower[i], self.program.upper[i]);
        if given.1 - given.0 <= 4.0 {
          return given;
        }
        let end = |maximize: bool| -> Option<f64> {
          let program = program_for(
            &Expr::Identifier(self.vars[i].clone()),
            maximize,
            &comparisons,
            self.vars,
            self.integer,
          )?;
          let end = program.minimize_global().into_iter().next()?;
          (!end.unbounded && end.feasible()).then(|| end.x[i])
        };
        // One step more than the search says, which can miss a little.
        let low = end(false).map_or(given.0, |x| (x - 1.0).floor());
        let high = end(true).map_or(given.1, |x| (x + 1.0).ceil());
        let own = self.best.as_ref().map(|b| b.x[i]);
        (
          low.min(own.unwrap_or(low)).max(given.0),
          high.max(own.unwrap_or(high)).min(given.1),
        )
      })
      .collect()
  }

  /// Goes through the integer points of a box in lexicographic order, so
  /// that the least of several optima is the one kept.
  fn list(&mut self, region: &[(f64, f64)]) {
    if region.iter().any(|(l, u)| l > u) {
      return;
    }
    let mut x: Vec<f64> = region.iter().map(|r| r.0).collect();
    let limit = self.best.take();
    let mut best: Option<(f64, Vec<f64>)> = None;
    loop {
      let value = self.program.value(&x);
      let bound = match &best {
        Some((v, _)) => v - margin(*v),
        None => limit
          .as_ref()
          .map_or(f64::INFINITY, |b| b.value + margin(b.value)),
      };
      if value.is_finite()
        && (value < bound || best.is_none() && value <= bound)
        && self.program.violation(&x) <= EXACT
      {
        best = Some((value, x.clone()));
      }
      let Some(i) = (0..x.len()).rev().find(|&i| x[i] < region[i].1) else {
        break;
      };
      x[i] += 1.0;
      for j in i + 1..x.len() {
        x[j] = region[j].0;
      }
    }
    self.best = match best {
      Some((value, x)) => Some(Optimum {
        x,
        value,
        violation: 0.0,
        unbounded: false,
      }),
      None => limit,
    };
  }

  /// Whether the search was complete.
  fn branch_and_bound(&mut self, relaxed: Optimum) -> bool {
    let whole = (self.program.lower.clone(), self.program.upper.clone());
    let mut open = Vec::new();
    if relaxed.feasible() {
      open.push(Node {
        lower: whole.0.clone(),
        upper: whole.1.clone(),
        relaxed,
      });
    }
    let mut solved = 0;
    let mut complete = true;
    while !open.is_empty() {
      // The part that promises the most comes first.
      let next = (0..open.len())
        .min_by(|&a, &b| {
          open[a].relaxed.value.total_cmp(&open[b].relaxed.value)
        })
        .unwrap_or(0);
      let node = open.swap_remove(next);
      if self.best.as_ref().is_some_and(|b| {
        node.relaxed.value >= b.value - 1e-7 * b.value.abs().max(1e-3)
      }) {
        break;
      }
      let most = if self.best.is_some() {
        MOST_NODES
      } else {
        MOST_FRUITLESS_NODES
      };
      if solved >= most {
        complete = false;
        break;
      }
      let x = &node.relaxed.x;
      let fraction = |i: usize| (x[i] - x[i].round()).abs();
      let split = (0..x.len())
        .filter(|&i| self.integer[i] && fraction(i) > INTEGRAL)
        .max_by(|&a, &b| fraction(a).total_cmp(&fraction(b)));
      let parts: Vec<(usize, f64, f64)> = if let Some(i) = split {
        if let Some(near) = self.rounded(x) {
          self.offer(near);
        }
        vec![
          (i, node.lower[i], x[i].floor()),
          (i, x[i].ceil(), node.upper[i]),
        ]
      } else {
        if let Some(end) = self.rounded(x) {
          let found = end.value;
          self.offer(end);
          if found <= node.relaxed.value + 1e-6 * found.abs().max(1e-3) {
            continue;
          }
        }
        // The point meant is no solution after all: leave it out.
        let Some(i) = (0..x.len())
          .find(|&i| self.integer[i] && node.lower[i] < node.upper[i])
        else {
          continue;
        };
        let at = x[i].round();
        vec![
          (i, node.lower[i], at - 1.0),
          (i, at, at),
          (i, at + 1.0, node.upper[i]),
        ]
      };
      for (i, low, high) in parts {
        if low > high {
          continue;
        }
        self.program.lower.clone_from(&node.lower);
        self.program.upper.clone_from(&node.upper);
        self.program.lower[i] = low;
        self.program.upper[i] = high;
        solved += 1;
        let end = self.program.minimize_global().into_iter().next();
        if let Some(relaxed) = end
          && relaxed.feasible()
        {
          open.push(Node {
            lower: self.program.lower.clone(),
            upper: self.program.upper.clone(),
            relaxed,
          });
        }
        (self.program.lower, self.program.upper) = whole.clone();
      }
    }
    complete
  }
}

/// How many integer points a box has.
fn points(region: &[(f64, f64)]) -> f64 {
  region
    .iter()
    .map(|(l, u)| (u - l + 1.0).max(0.0))
    .product::<f64>()
}
