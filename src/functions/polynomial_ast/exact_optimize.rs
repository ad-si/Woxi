//! Exact global minimizers of polynomial and rational problems.
//!
//! The numeric global search of [`super::nonlinear_program`] finds where the
//! minimum is and which constraints hold with equality there. Those and the
//! condition that the gradient of the objective depends on theirs (all minors
//! of the matrix of gradients vanish) are polynomial equations for the point,
//! which a Gröbner basis separates into one equation for each coordinate; the
//! numeric point picks the root. The exact point is checked against the
//! numeric minimum, so a search that went astray gives no answer rather than
//! a wrong one.

use super::coefficient::expr_contains_identifier;
use super::nonlinear_program::{NonlinearProgram, Optimum};
use super::solve::{NumNode, compile_numeric, substitute_expr};
use crate::evaluator::evaluate_function_call_ast;
use crate::functions::math_ast::{contains_inexact_real, try_eval_to_f64};
use crate::syntax::{BinaryOperator, ComparisonOp, Expr, UnaryOperator};

/// A comparison `left op right`.
pub(super) type Comparison = (Expr, ComparisonOp, Expr);

pub(super) enum ExactMinimum {
  /// The point of the minimum, one value for each variable.
  Attained(Vec<Expr>),
  /// The infimum, which the objective only tends to far out.
  Infimum(Expr),
  Unbounded,
  /// The search found no point that satisfies the constraints.
  Empty,
  Unknown,
}

/// Largest product of the degrees of the equations to solve exactly.
const MAX_DEGREE_PRODUCT: usize = 64;

/// Most pieces to split a problem with `Abs`, `Max` and `Min` into.
const MAX_PIECES: usize = 64;

fn eval(name: &str, args: &[Expr]) -> Option<Expr> {
  evaluate_function_call_ast(name, args).ok()
}

fn symbol(name: &str) -> Expr {
  Expr::Identifier(name.to_string())
}

/// The polynomial whose zeros are those of the rational function `e`.
fn numerator(e: Expr) -> Option<Expr> {
  eval("Expand", &[eval("Numerator", &[eval("Together", &[e])?])?])
}

fn derivative(e: &Expr, var: &str) -> Option<Expr> {
  eval("D", &[e.clone(), symbol(var)])
}

fn difference(a: &Expr, b: &Expr) -> Option<Expr> {
  eval("Subtract", &[a.clone(), b.clone()])
}

/// `e` with a variable replaced by a number.
fn at_value(e: &Expr, var: &str, value: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(&crate::syntax::substitute_variable(
    e, var, value,
  ))
  .ok()
}

/// The global minimum of `f` where all the comparisons of one of `branches`
/// hold, strict ones taken as their closure. The problem has to be exact, and
/// the objective and the constraints rational functions of `vars`, except for
/// `Abs`, `Max` and `Min`.
pub(super) fn exact_minimum(
  f: &Expr,
  branches: &[Vec<Comparison>],
  vars: &[String],
) -> ExactMinimum {
  crate::quietly(|| {
    let mut pieces = Vec::new();
    for branch in branches {
      if split_at_kinks(f.clone(), branch.clone(), vars, &mut pieces).is_none()
      {
        return ExactMinimum::Unknown;
      }
    }
    let mut best: Option<(f64, Vec<f64>, ExactMinimum)> = None;
    // The least value of a piece without an exact answer.
    let mut doubtful = f64::INFINITY;
    for (f, comparisons) in &pieces {
      let Some(problem) = Problem::new(f, comparisons, vars) else {
        return ExactMinimum::Unknown;
      };
      let ends = problem.program.minimize_global();
      let end = problem.minimum(&ends);
      let (value, place) = match &end {
        ExactMinimum::Unbounded => return end,
        ExactMinimum::Empty => continue,
        ExactMinimum::Unknown => {
          let least = ends.first().map_or(f64::NEG_INFINITY, |e| e.value);
          doubtful = doubtful.min(least);
          continue;
        }
        ExactMinimum::Infimum(value) => (try_eval_to_f64(value), None),
        ExactMinimum::Attained(point) => {
          let place: Option<Vec<f64>> =
            point.iter().map(try_eval_to_f64).collect();
          (place.as_ref().map(|x| problem.program.value(x)), place)
        }
      };
      let Some(value) = value else {
        return ExactMinimum::Unknown;
      };
      // An infimum counts only below all the values that are attained.
      let place = place.unwrap_or_else(|| vec![f64::INFINITY; vars.len()]);
      let slack = 1e-10 * value.abs().max(1.0);
      if best.as_ref().is_none_or(|(least, at, _)| {
        value < least - slack || (value <= least + slack && place < *at)
      }) {
        best = Some((value, place, end));
      }
    }
    match best {
      None if doubtful.is_finite() => ExactMinimum::Unknown,
      None => ExactMinimum::Empty,
      // The doubtful value is off by the tolerance of the search.
      Some((value, _, _))
        if doubtful <= value + 1e-4 * value.abs().max(1.0) =>
      {
        ExactMinimum::Unknown
      }
      Some((_, _, end)) => end,
    }
  })
}

/// Whether the constraints contradict each other: one of them fails all over
/// the region the others leave.
pub(super) fn is_contradiction(
  comparisons: &[Comparison],
  vars: &[String],
) -> bool {
  (0..comparisons.len()).any(|i| {
    let (left, op, right) = &comparisons[i];
    let mut others = comparisons.to_vec();
    others.remove(i);
    let sides = match op {
      ComparisonOp::Less | ComparisonOp::LessEqual => vec![(left, right)],
      ComparisonOp::Greater | ComparisonOp::GreaterEqual => {
        vec![(right, left)]
      }
      _ => vec![(left, right), (right, left)],
    };
    sides.into_iter().any(|(small, big)| {
      let Some(excess) = difference(small, big) else {
        return false;
      };
      let ExactMinimum::Attained(point) =
        exact_minimum(&excess, std::slice::from_ref(&others), vars)
      else {
        return false;
      };
      let mut least = excess;
      for (v, x) in vars.iter().zip(&point) {
        least = match at_value(&least, v, x) {
          Some(least) => least,
          None => return false,
        };
      }
      try_eval_to_f64(&least).is_some_and(|v| v > 1e-9)
    })
  })
}

/// The problem with each `Abs`, `Max` and `Min` of the variables replaced by
/// what it is on the region the added comparisons describe.
pub(super) fn split_at_kinks(
  f: Expr,
  comparisons: Vec<Comparison>,
  vars: &[String],
  pieces: &mut Vec<(Expr, Vec<Comparison>)>,
) -> Option<()> {
  let kink = std::iter::once(&f)
    .chain(comparisons.iter().flat_map(|(l, _, r)| [l, r]))
    .find_map(|e| innermost_kink(e, vars))
    .cloned();
  let Some(kink) = kink else {
    pieces.push((f, comparisons));
    return (pieces.len() <= MAX_PIECES).then_some(());
  };
  let Expr::FunctionCall { name, args } = &kink else {
    return None;
  };
  let zero = Expr::Integer(0);
  let branches: Vec<(Expr, Vec<Comparison>)> = if name == "Abs" {
    let g = &args[0];
    vec![
      (
        g.clone(),
        vec![(g.clone(), ComparisonOp::GreaterEqual, zero.clone())],
      ),
      (
        eval("Minus", std::slice::from_ref(g))?,
        vec![(g.clone(), ComparisonOp::LessEqual, zero)],
      ),
    ]
  } else {
    let op = if name == "Max" {
      ComparisonOp::GreaterEqual
    } else {
      ComparisonOp::LessEqual
    };
    (0..args.len())
      .map(|i| {
        let beats = (0..args.len())
          .filter(|&j| j != i)
          .map(|j| (args[i].clone(), op, args[j].clone()))
          .collect();
        (args[i].clone(), beats)
      })
      .collect()
  };
  for (value, conditions) in branches {
    let replace = |e: &Expr| {
      crate::evaluator::evaluate_expr_to_expr(&substitute_expr(
        e, &kink, &value,
      ))
      .ok()
    };
    let mut reduced = Vec::with_capacity(comparisons.len() + conditions.len());
    for (l, op, r) in &comparisons {
      reduced.push((replace(l)?, *op, replace(r)?));
    }
    reduced.extend(conditions);
    split_at_kinks(replace(&f)?, reduced, vars, pieces)?;
  }
  Some(())
}

/// An `Abs`, `Max` or `Min` of the variables with no other inside.
fn innermost_kink<'e>(e: &'e Expr, vars: &[String]) -> Option<&'e Expr> {
  match e {
    Expr::FunctionCall { name, args } => args
      .iter()
      .find_map(|a| innermost_kink(a, vars))
      .or_else(|| {
        let kinked = match name.as_str() {
          "Abs" => args.len() == 1,
          "Max" | "Min" => args.len() > 1,
          _ => false,
        };
        (kinked && vars.iter().any(|v| expr_contains_identifier(e, v)))
          .then_some(e)
      }),
    Expr::BinaryOp { left, right, .. } => {
      innermost_kink(left, vars).or_else(|| innermost_kink(right, vars))
    }
    Expr::UnaryOp { operand, .. } => innermost_kink(operand, vars),
    _ => None,
  }
}

struct Problem<'a> {
  f: &'a Expr,
  comparisons: &'a [Comparison],
  vars: &'a [String],
  program: NonlinearProgram,
}

impl<'a> Problem<'a> {
  fn new(
    f: &'a Expr,
    comparisons: &'a [Comparison],
    vars: &'a [String],
  ) -> Option<Self> {
    if contains_inexact_real(f)
      || comparisons
        .iter()
        .any(|(l, _, r)| contains_inexact_real(l) || contains_inexact_real(r))
    {
      return None;
    }
    if !is_rational_in(f, vars)
      || comparisons
        .iter()
        .any(|(l, _, r)| !is_rational_in(l, vars) || !is_rational_in(r, vars))
    {
      return None;
    }
    let borrowed: Vec<(&Expr, ComparisonOp, &Expr)> =
      comparisons.iter().map(|(l, op, r)| (l, *op, r)).collect();
    let program = NonlinearProgram::new(f, false, &borrowed, vars)?;
    (!program.slow && program.smooth).then_some(Self {
      f,
      comparisons,
      vars,
      program,
    })
  }

  fn mentions(&self, var: &str) -> bool {
    expr_contains_identifier(self.f, var)
      || self.comparisons.iter().any(|(l, _, r)| {
        expr_contains_identifier(l, var) || expr_contains_identifier(r, var)
      })
  }

  /// The minimum out of the `ends` of the numeric search.
  fn minimum(&self, ends: &[Optimum]) -> ExactMinimum {
    // A variable nothing depends on is 0.
    if let Some(i) = self.vars.iter().position(|v| !self.mentions(v)) {
      return self.with_fixed(i, &Expr::Integer(0));
    }
    let Some(best) = ends.first() else {
      return ExactMinimum::Empty;
    };
    if best.unbounded {
      return ExactMinimum::Unbounded;
    }
    if !best.feasible() {
      return ExactMinimum::Empty;
    }
    if !best.value.is_finite() {
      return ExactMinimum::Unknown;
    }
    let slack = 1e-8 * best.value.abs().max(1.0);
    let tied: Vec<&Optimum> = ends
      .iter()
      .filter(|e| e.feasible() && e.value <= best.value + slack)
      .collect();
    // Many ends with one value hint at a whole set of minimizers.
    if tied.len() > 2
      && let Some(point) = self.sample(best.value)
    {
      return ExactMinimum::Attained(point);
    }
    if let Some(point) = tied.iter().find_map(|e| self.point_near(e)) {
      return ExactMinimum::Attained(point);
    }
    if tied.len() <= 2
      && let Some(point) = self.sample(best.value)
    {
      return ExactMinimum::Attained(point);
    }
    // The search ran off towards a value the objective does not reach.
    let nearest = best.value.round();
    if best.x.iter().any(|x| x.abs() > 1e3)
      && (best.value - nearest).abs() <= 1e-6
      && nearest.abs() < 1e15
    {
      return ExactMinimum::Infimum(Expr::Integer(nearest as i128));
    }
    ExactMinimum::Unknown
  }

  /// The problem left when variable `i` is `value`, solved.
  fn with_fixed(&self, i: usize, value: &Expr) -> ExactMinimum {
    let Some((f, comparisons, rest)) = self.fix(i, value) else {
      return ExactMinimum::Unknown;
    };
    if rest.is_empty() {
      return ExactMinimum::Attained(vec![value.clone()]);
    }
    let Some(problem) = Problem::new(&f, &comparisons, &rest) else {
      return ExactMinimum::Unknown;
    };
    match problem.minimum(&problem.program.minimize_global()) {
      ExactMinimum::Attained(mut point) => {
        point.insert(i, value.clone());
        ExactMinimum::Attained(point)
      }
      other => other,
    }
  }

  /// Objective, comparisons and variables with variable `i` at `value`.
  /// `None` when a comparison is violated.
  fn fix(
    &self,
    i: usize,
    value: &Expr,
  ) -> Option<(Expr, Vec<Comparison>, Vec<String>)> {
    let var = &self.vars[i];
    let mut rest = self.vars.to_vec();
    rest.remove(i);
    let f = at_value(self.f, var, value)?;
    let mut comparisons = Vec::new();
    for (l, op, r) in self.comparisons {
      let (l, r) = (at_value(l, var, value)?, at_value(r, var, value)?);
      if let (Some(a), Some(b)) = (try_eval_to_f64(&l), try_eval_to_f64(&r)) {
        let slack = 1e-12 * a.abs().max(b.abs()).max(1.0);
        let holds = match op {
          ComparisonOp::Less | ComparisonOp::LessEqual => a <= b + slack,
          ComparisonOp::Greater | ComparisonOp::GreaterEqual => a >= b - slack,
          ComparisonOp::Equal => (a - b).abs() <= slack,
          _ => true,
        };
        if !holds {
          return None;
        }
        continue;
      }
      comparisons.push((l, *op, r));
    }
    Some((f, comparisons, rest))
  }

  /// The least value with variable `i` at `value`.
  fn least_at(&self, i: usize, value: &Expr) -> Option<f64> {
    let (f, comparisons, rest) = self.fix(i, value)?;
    if rest.is_empty() {
      return try_eval_to_f64(&f);
    }
    let problem = Problem::new(&f, &comparisons, &rest)?;
    let ends = problem.program.minimize_global();
    let best = ends.first()?;
    (best.feasible() && !best.unbounded).then_some(best.value)
  }

  /// A minimizer out of infinitely many: the first variable that takes all
  /// the values around a simple number there is set to it, as in a sample
  /// point of a cylindrical decomposition, then the others in turn.
  fn sample(&self, least: f64) -> Option<Vec<Expr>> {
    let rational = |a: i128, b: i128| {
      if b == 1 {
        Expr::Integer(a)
      } else {
        crate::functions::math_ast::make_rational(a, b)
      }
    };
    let slack = 1e-8 * least.abs().max(1.0);
    for i in 0..self.vars.len() {
      for (a, b) in [
        (0, 1),
        (-1, 1),
        (1, 1),
        (-2, 1),
        (2, 1),
        (-3, 1),
        (3, 1),
        (-1, 2),
        (1, 2),
      ] {
        let reaches = |a: i128, b: i128| {
          self
            .least_at(i, &rational(a, b))
            .is_some_and(|v| v <= least + slack)
        };
        if reaches(a, b)
          && reaches(64 * a - b, 64 * b)
          && reaches(64 * a + b, 64 * b)
          && let ExactMinimum::Attained(point) =
            self.with_fixed(i, &rational(a, b))
        {
          return Some(point);
        }
      }
    }
    None
  }

  /// The exact minimizer next to the numeric one `end`.
  fn point_near(&self, end: &Optimum) -> Option<Vec<Expr>> {
    let n = self.vars.len();
    let x = &end.x;
    let gradient = |e: &Expr| -> Option<(f64, Vec<f64>)> {
      let (v, sparse) = compile_numeric(e, self.vars)?.eval_dual(x);
      let mut g = vec![0.0; n];
      for (i, d) in sparse {
        g[i] = d;
      }
      (v.is_finite() && g.iter().all(|d| d.is_finite())).then_some((v, g))
    };
    // The constraints that hold with equality, equations first, as long as
    // their gradients are independent.
    let mut order: Vec<&Comparison> = self.comparisons.iter().collect();
    order.sort_by_key(|(_, op, _)| *op != ComparisonOp::Equal);
    let mut active: Vec<Expr> = Vec::new();
    let mut dependent: Vec<Expr> = Vec::new();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    // Where curves merely touch, the tolerance of the numeric search lets it
    // slip further from the point they share.
    let mut slack = 1e-6;
    for (l, op, r) in order {
      let value = |e: &Expr| compile_numeric(e, self.vars).map(|c| c.eval(x));
      let (a, b) = (value(l)?, value(r)?);
      if *op != ComparisonOp::Equal
        && (a - b).abs() > 1e-6 * a.abs().max(b.abs()).max(1.0)
      {
        continue;
      }
      let p = numerator(difference(l, r)?)?;
      let (_, mut g) = gradient(&p)?;
      let size = norm(&g);
      for q in &basis {
        let along: f64 = g.iter().zip(q).map(|(a, b)| a * b).sum();
        for (g, q) in g.iter_mut().zip(q) {
          *g -= along * q;
        }
      }
      let left = norm(&g);
      if size == 0.0 {
        continue;
      }
      if left <= 1e-3 * size {
        slack = 1e-3;
      }
      if left <= 1e-6 * size {
        dependent.push(p);
        continue;
      }
      for g in &mut g {
        *g /= left;
      }
      basis.push(g);
      active.push(p);
      if active.len() == n {
        break;
      }
    }
    let solve = |gradients: &[&Expr], mut equations: Vec<Expr>| {
      equations.extend(self.dependence(gradients)?);
      let point = self.common_zero(&equations, x)?;
      self.confirmed(&point, end, slack).then_some(point)
    };
    let with_objective: Vec<&Expr> =
      std::iter::once(self.f).chain(&active).collect();
    solve(&with_objective, active.clone()).or_else(|| {
      dependent.iter().find_map(|d| {
        let all: Vec<&Expr> = active.iter().chain([d]).collect();
        solve(&all, all.iter().map(|&e| e.clone()).collect())
      })
    })
  }

  /// The equations for the gradients of `functions` to be linearly
  /// dependent: the minors of the matrix they form.
  fn dependence(&self, functions: &[&Expr]) -> Option<Vec<Expr>> {
    let rows: Vec<Vec<Expr>> = functions
      .iter()
      .map(|e| {
        self
          .vars
          .iter()
          .map(|v| derivative(e, v))
          .collect::<Option<_>>()
      })
      .collect::<Option<_>>()?;
    subsets(self.vars.len(), rows.len())
      .into_iter()
      .map(|columns| {
        if rows.len() == 1 {
          return numerator(rows[0][columns[0]].clone());
        }
        let matrix: Vec<Expr> = rows
          .iter()
          .map(|row| {
            Expr::List(columns.iter().map(|&c| row[c].clone()).collect())
          })
          .collect();
        numerator(eval("Det", &[Expr::List(matrix.into())])?)
      })
      .collect()
  }

  /// The common zero of `equations` next to `x`.
  fn common_zero(&self, equations: &[Expr], x: &[f64]) -> Option<Vec<Expr>> {
    let mut system = Vec::new();
    for e in equations {
      if !matches!(e, Expr::Integer(0)) {
        system.push(vanishing_factor(e, self.vars, x)?);
      }
    }
    let mut degrees: Vec<usize> = system
      .iter()
      .map(|e| total_degree(e, self.vars))
      .collect::<Option<_>>()?;
    degrees.sort_unstable();
    if degrees.iter().take(self.vars.len()).product::<usize>()
      > MAX_DEGREE_PRODUCT
    {
      return None;
    }
    self.separate(&system, x)
  }

  /// The coordinates of the common zero of `system` next to `x`.
  fn separate(&self, system: &[Expr], x: &[f64]) -> Option<Vec<Expr>> {
    let n = self.vars.len();
    let mut point: Vec<Expr> = Vec::with_capacity(n);
    // The basis that ends in the first variable and that variable's own
    // polynomial, for the others in terms of a first one that is a `Root`
    // object.
    let mut first_basis: Vec<Expr> = Vec::new();
    let mut first_polynomial = Expr::Integer(0);
    for i in 0..n {
      if matches!(point.first(), Some(root) if is_root_object(root))
        && let Some(value) = self.in_terms_of_first(
          i,
          &first_basis,
          &first_polynomial,
          &point[0],
          x[i],
        )
      {
        point.push(value);
        continue;
      }
      let order: Vec<Expr> = (0..n)
        .rev()
        .filter(|&j| j != i)
        .chain([i])
        .map(|j| symbol(&self.vars[j]))
        .collect();
      let Expr::List(ref basis) =
        crate::functions::groebner_ast::zero_dimensional_lex_basis(
          system, &order,
        )
        .ok()??
      else {
        return None;
      };
      let own = basis.iter().find(|p| {
        self
          .vars
          .iter()
          .enumerate()
          .all(|(j, v)| expr_contains_identifier(p, v) == (j == i))
      })?;
      let own =
        vanishing_factor(own, &self.vars[i..=i], std::slice::from_ref(&x[i]))?;
      point.push(real_root_near(&own, &self.vars[i], x[i])?);
      if i == 0 {
        first_basis = basis.to_vec();
        first_polynomial = own;
      }
    }
    Some(point)
  }

  /// Variable `i` from a basis element linear in it that has no other
  /// variable beside the first, whose value is `first`.
  fn in_terms_of_first(
    &self,
    i: usize,
    basis: &[Expr],
    first_polynomial: &Expr,
    first: &Expr,
    near: f64,
  ) -> Option<Expr> {
    let var = &self.vars[i];
    basis.iter().find_map(|p| {
      let others = self
        .vars
        .iter()
        .enumerate()
        .any(|(j, v)| j != 0 && j != i && expr_contains_identifier(p, v));
      if others || !expr_contains_identifier(p, var) {
        return None;
      }
      let slope = derivative(p, var)?;
      try_eval_to_f64(&slope)?;
      let rest = at_value(p, var, &Expr::Integer(0))?;
      let value = eval(
        "Expand",
        &[eval("Divide", &[eval("Minus", &[rest])?, slope])?],
      )?;
      let value = eval(
        "PolynomialRemainder",
        &[value, first_polynomial.clone(), symbol(&self.vars[0])],
      )?;
      let value = at_value(&value, &self.vars[0], first)?;
      close(try_eval_to_f64(&value)?, near).then_some(value)
    })
  }

  /// Whether the exact point satisfies the constraints and has the value of
  /// the numeric minimum, up to `slack`.
  fn confirmed(&self, point: &[Expr], end: &Optimum, slack: f64) -> bool {
    let Some(x) = point
      .iter()
      .map(try_eval_to_f64)
      .collect::<Option<Vec<f64>>>()
    else {
      return false;
    };
    let scale = end.value.abs().max(1.0);
    self.program.violation(&x) <= 1e-9
      && (self.program.value(&x) - end.value).abs() <= slack * scale
  }
}

/// Whether `e` is put together from `vars` and constants by arithmetic alone.
/// True when the sides of every comparison in `e` are rational in `var`
/// (and in `Abs` of such).
pub(super) fn is_rational_condition(e: &Expr, var: &str) -> bool {
  let vars = [var.to_string()];
  match e {
    Expr::Comparison { operands, .. } => {
      operands.iter().all(|o| is_rational_in(o, &vars))
    }
    _ => true,
  }
}

pub(super) fn is_rational_in(e: &Expr, vars: &[String]) -> bool {
  let constant =
    |e: &Expr| !vars.iter().any(|v| expr_contains_identifier(e, v));
  let integer = |e: &Expr| {
    matches!(e, Expr::Integer(_))
      || matches!(e, Expr::UnaryOp { operand, .. }
        if matches!(operand.as_ref(), Expr::Integer(_)))
  };
  constant(e)
    || match e {
      Expr::Identifier(_) => true,
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Plus" | "Times" | "Subtract" | "Minus" | "Divide" => {
          args.iter().all(|a| is_rational_in(a, vars))
        }
        "Power" => {
          args.len() == 2 && is_rational_in(&args[0], vars) && integer(&args[1])
        }
        _ => false,
      },
      Expr::BinaryOp { op, left, right } => match op {
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide => {
          is_rational_in(left, vars) && is_rational_in(right, vars)
        }
        BinaryOperator::Power => is_rational_in(left, vars) && integer(right),
        _ => false,
      },
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => is_rational_in(operand, vars),
      _ => false,
    }
}

fn norm(v: &[f64]) -> f64 {
  v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn close(a: f64, b: f64) -> bool {
  (a - b).abs() <= 1e-4 * b.abs().max(1.0)
}

fn is_root_object(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == "Root")
}

/// The index sets of size `k` out of `0..n`.
fn subsets(n: usize, k: usize) -> Vec<Vec<usize>> {
  (0u32..1 << n)
    .filter(|bits| bits.count_ones() as usize == k)
    .map(|bits| (0..n).filter(|i| bits & (1 << i) != 0).collect())
    .collect()
}

fn total_degree(p: &Expr, vars: &[String]) -> Option<usize> {
  let list = Expr::List(vars.iter().map(|v| symbol(v)).collect());
  let Expr::List(ref rules) = eval("CoefficientRules", &[p.clone(), list])?
  else {
    return None;
  };
  rules
    .iter()
    .map(|r| match r {
      Expr::Rule { pattern, .. } => match pattern.as_ref() {
        Expr::List(exponents) => exponents
          .iter()
          .map(|e| match e {
            Expr::Integer(k) => usize::try_from(*k).ok(),
            _ => None,
          })
          .sum(),
        _ => None,
      },
      _ => None,
    })
    .collect::<Option<Vec<usize>>>()?
    .into_iter()
    .max()
}

/// The factors of `p` that vanish at `x`: the others describe components of
/// the zero set the point is not on.
fn vanishing_factor(p: &Expr, vars: &[String], x: &[f64]) -> Option<Expr> {
  let Expr::List(ref factors) = eval("FactorList", std::slice::from_ref(p))?
  else {
    return None;
  };
  let mut kept = Vec::new();
  for factor in factors {
    let Expr::List(pair) = factor else {
      return None;
    };
    let base = pair.first()?;
    if try_eval_to_f64(base).is_some() {
      continue;
    }
    let node: NumNode = compile_numeric(base, vars)?;
    let (value, gradient) = node.eval_dual(x);
    // The distance to the zero set, to first order.
    let slope: f64 = gradient
      .iter()
      .map(|&(i, d)| d.abs() * x[i].abs().max(1.0))
      .sum();
    if value.abs() <= 1e-4 * slope || value.abs() <= 1e-9 {
      kept.push(base.clone());
    }
  }
  match kept.len() {
    0 => None,
    1 => kept.pop(),
    _ => eval("Expand", &[eval("Times", &kept)?]),
  }
}

/// The real root of the polynomial `p` next to `near`.
fn real_root_near(p: &Expr, var: &str, near: f64) -> Option<Expr> {
  let equation = eval("Equal", &[p.clone(), Expr::Integer(0)])?;
  let Expr::List(ref solutions) =
    eval("SolveValues", &[equation, symbol(var), symbol("Reals")])?
  else {
    return None;
  };
  solutions
    .iter()
    .filter_map(|s| Some((try_eval_to_f64(s)?, s)))
    .filter(|(v, _)| close(*v, near))
    .min_by(|a, b| (a.0 - near).abs().total_cmp(&(b.0 - near).abs()))
    .map(|(_, s)| s.clone())
}
