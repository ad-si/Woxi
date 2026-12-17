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
use super::solve::{NumNode, compile_numeric};
use crate::evaluator::evaluate_function_call_ast;
use crate::functions::math_ast::{contains_inexact_real, try_eval_to_f64};
use crate::syntax::{ComparisonOp, Expr};

/// A comparison `left op right`.
pub(super) type Comparison = (Expr, ComparisonOp, Expr);

pub(super) enum ExactMinimum {
  /// The point of the minimum, one value for each variable.
  Attained(Vec<Expr>),
  /// The infimum, which the objective only tends to far out.
  Infimum(Expr),
  Unbounded,
  Unknown,
}

/// Largest product of the degrees of the equations to solve exactly.
const MAX_DEGREE_PRODUCT: usize = 64;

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

/// The global minimum of `f` under `comparisons`, strict ones taken as their
/// closure. The problem has to be exact, and the objective and the
/// constraints rational functions of `vars`.
pub(super) fn exact_minimum(
  f: &Expr,
  comparisons: &[Comparison],
  vars: &[String],
) -> ExactMinimum {
  crate::quietly(|| Problem::new(f, comparisons, vars).map(|p| p.minimum()))
    .unwrap_or(ExactMinimum::Unknown)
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

  fn minimum(&self) -> ExactMinimum {
    // A variable nothing depends on is 0.
    if let Some(i) = self.vars.iter().position(|v| !self.mentions(v)) {
      return self.with_fixed(i, &Expr::Integer(0));
    }
    let ends = self.program.minimize_global();
    let Some(best) = ends.first() else {
      return ExactMinimum::Unknown;
    };
    if best.unbounded {
      return ExactMinimum::Unbounded;
    }
    if !best.feasible() || !best.value.is_finite() {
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
    match problem.minimum() {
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
    let mut basis: Vec<Vec<f64>> = Vec::new();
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
      if size == 0.0 || left <= 1e-6 * size {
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
    let mut equations = active.clone();
    if active.len() < n {
      let rows: Vec<Vec<Expr>> = std::iter::once(self.f)
        .chain(&active)
        .map(|e| {
          self
            .vars
            .iter()
            .map(|v| derivative(e, v))
            .collect::<Option<_>>()
        })
        .collect::<Option<_>>()?;
      for columns in subsets(n, rows.len()) {
        let minor = if rows.len() == 1 {
          rows[0][columns[0]].clone()
        } else {
          let matrix: Vec<Expr> = rows
            .iter()
            .map(|row| {
              Expr::List(columns.iter().map(|&c| row[c].clone()).collect())
            })
            .collect();
          eval("Det", &[Expr::List(matrix.into())])?
        };
        equations.push(numerator(minor)?);
      }
    }
    let mut system = Vec::new();
    for e in equations {
      if matches!(e, Expr::Integer(0)) {
        continue;
      }
      system.push(vanishing_factor(&e, self.vars, x)?);
    }
    let mut degrees: Vec<usize> = system
      .iter()
      .map(|e| total_degree(e, self.vars))
      .collect::<Option<_>>()?;
    degrees.sort_unstable();
    if degrees.iter().take(n).product::<usize>() > MAX_DEGREE_PRODUCT {
      return None;
    }
    let point = self.separate(&system, x)?;
    self.confirmed(&point, end).then_some(point)
  }

  /// The coordinates of the common zero of `system` next to `x`.
  fn separate(&self, system: &[Expr], x: &[f64]) -> Option<Vec<Expr>> {
    let n = self.vars.len();
    let mut point: Vec<Expr> = Vec::with_capacity(n);
    // The basis that ends in the first variable, for the others in terms of
    // a first one that is a `Root` object.
    let mut first_basis: Vec<Expr> = Vec::new();
    for i in 0..n {
      if matches!(point.first(), Some(root) if is_root_object(root))
        && let Some(value) =
          self.in_terms_of_first(i, &first_basis, &point[0], x[i])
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
      point.push(real_root_near(own, &self.vars[i], x[i])?);
      if i == 0 {
        first_basis = basis.to_vec();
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
      let value = at_value(&value, &self.vars[0], first)?;
      close(try_eval_to_f64(&value)?, near).then_some(value)
    })
  }

  /// Whether the exact point satisfies the constraints and has the value of
  /// the numeric minimum.
  fn confirmed(&self, point: &[Expr], end: &Optimum) -> bool {
    let Some(x) = point
      .iter()
      .map(try_eval_to_f64)
      .collect::<Option<Vec<f64>>>()
    else {
      return false;
    };
    let scale = end.value.abs().max(1.0);
    self.program.violation(&x) <= 1e-9
      && (self.program.value(&x) - end.value).abs() <= 1e-6 * scale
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
    if value.abs() <= 1e-5 * slope || value.abs() <= 1e-9 {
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
  let own = [var.to_string()];
  let p = vanishing_factor(p, &own, &[near])?;
  let equation = eval("Equal", &[p, Expr::Integer(0)])?;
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
