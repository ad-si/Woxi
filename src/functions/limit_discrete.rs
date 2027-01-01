//! `DiscreteLimit`: limits over the integers.

use crate::InterpreterError;
use crate::functions::calculus_ast::{conditional_limit_ast, limit_ast};
use crate::functions::dsolve_tools::ev;
use crate::functions::math_ast::{expr_contains_head, expr_to_rational};
use crate::functions::polynomial_ast::contains_var;
use crate::helpers::*;
use crate::syntax::{BinaryOperator, Expr, expr_children, substitute_variable};

/// Longest period looked at class by class.
const MAX_PERIOD: i128 = 24;

/// `DiscreteLimit[f, n -> a]`, or the iterated limit for a list of rules.
pub fn discrete_limit_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let rules: Vec<Expr> = match &args[1] {
    Expr::List(items) => items.to_vec(),
    single => vec![single.clone()],
  };
  let iterated = rules.len() > 1;
  let mut current = args[0].clone();
  for rule in rules.iter().rev() {
    let Some(found) = one_discrete_limit(&current, rule, !iterated)? else {
      return Ok(unevaluated("DiscreteLimit", args));
    };
    current = found;
  }
  Ok(current)
}

/// The limit at infinity of a quotient of two polynomials with machine
/// numbers in the denominator, when it is an exact number: 0, or 1 for equal
/// coefficients of the highest powers.
pub(crate) fn leading_quotient(args: &[Expr]) -> Option<Expr> {
  let [
    f,
    Expr::Rule {
      pattern,
      replacement,
    },
  ] = args
  else {
    return None;
  };
  let Expr::Identifier(n) = pattern.as_ref() else {
    return None;
  };
  if !crate::functions::calculus_ast::is_infinity(replacement)
    || !crate::syntax::contains_inexact(f)
  {
    return None;
  }
  let (above, below) =
    crate::functions::polynomial_ast::together::extract_num_den(f);
  if !contains_var(&below, n) || crate::syntax::contains_inexact(&above) {
    return None;
  }
  let above = crate::functions::symbolic_sums::polynomial(&above, n)?;
  let below = crate::functions::symbolic_sums::polynomial(&below, n)?;
  match above.len().cmp(&below.len()) {
    std::cmp::Ordering::Less => Some(Expr::Integer(0)),
    std::cmp::Ordering::Equal => {
      let limit =
        ev("Divide", vec![above.last()?.clone(), below.last()?.clone()]);
      matches!(limit, Expr::Integer(1)).then_some(limit)
    }
    std::cmp::Ordering::Greater => None,
  }
}

fn one_discrete_limit(
  f: &Expr,
  rule: &Expr,
  conditional: bool,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::Rule {
    pattern,
    replacement,
  } = rule
  else {
    return Ok(None);
  };
  let Expr::Identifier(n) = pattern.as_ref() else {
    return Ok(None);
  };
  let over_integers = |e: Expr| {
    ev(
      "Simplify",
      vec![e, call("Element", vec![id_expr(n), id_expr("Integers")])],
    )
  };
  let limit = |e: Expr| -> Result<Option<Expr>, InterpreterError> {
    let step = [e, rule.clone()];
    let value = if conditional {
      conditional_limit_ast(&step)?
    } else {
      limit_ast(&step)?
    };
    Ok((!expr_contains_head(&value, "Limit")).then_some(value))
  };
  // The classes modulo the period of what repeats: `Mod[n, 2]`, `(-1)^n`.
  let mut period = 1;
  collect_period(f, n, &mut period);
  if (2..=MAX_PERIOD).contains(&period)
    && crate::functions::calculus_ast::is_infinity(replacement)
  {
    let mut common: Option<Expr> = None;
    for r in 0..period {
      let class =
        plus2(times2(Expr::Integer(period), id_expr(n)), Expr::Integer(r));
      let Some(value) =
        limit(over_integers(substitute_variable(f, n, &class)))?
      else {
        return Ok(None);
      };
      match &common {
        Some(first)
          if !crate::functions::dsolve_tools::is_zero(&ev(
            "Simplify",
            vec![minus2(first.clone(), value.clone())],
          )) && !crate::evaluator::expr_equal(first, &value) =>
        {
          return Ok(Some(id_expr("Indeterminate")));
        }
        Some(_) => {}
        None => common = Some(value),
      }
    }
    return Ok(common);
  }
  let value = limit(over_integers(f.clone()))?;
  // Values between the integers say nothing about `Sin[Pi*Sqrt[1 + n^2]]`.
  let undefined = value
    .as_ref()
    .is_some_and(|v| matches!(v, Expr::Identifier(s) if s == "Indeterminate"));
  Ok(value.filter(|_| !(undefined && nonlinear_phase(f, n))))
}

fn is_circular(name: &str) -> bool {
  matches!(name, "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc")
}

/// The slope of `e` in `n`, when it is linear with a rational one.
fn rational_slope(e: &Expr, n: &str) -> Option<(i128, i128)> {
  let slope = ev("D", vec![ev("Expand", vec![e.clone()]), id_expr(n)]);
  expr_to_rational(&slope)
}

/// Raises `period` to a common period of the parts of `e` that repeat in `n`.
fn collect_period(e: &Expr, n: &str, period: &mut i128) {
  if !contains_var(e, n) {
    return;
  }
  let mut join = |p: i128| {
    let g =
      crate::functions::math_ast::numeric_utils::gcd_i128(*period, p.max(1));
    *period = *period / g * p.max(1);
  };
  match e {
    Expr::FunctionCall { name, args } if name == "Mod" && args.len() >= 2 => {
      if let Expr::Integer(m) = &args[1]
        && matches!(rational_slope(&args[0], n), Some((_, 1)))
      {
        join(m.abs());
      }
    }
    Expr::FunctionCall { name, args }
      if is_circular(name) && args.len() == 1 =>
    {
      let turns = ev("Expand", vec![div2(args[0].clone(), id_expr("Pi"))]);
      if let Some((_, q)) = rational_slope(&turns, n) {
        join(2 * q);
      }
    }
    _ => {
      let parts = match e {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => Some((left.as_ref(), right.as_ref())),
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          Some((&args[0], &args[1]))
        }
        _ => None,
      };
      if let Some((base, exponent)) = parts
        && let Some((_, q)) = rational_slope(exponent, n)
      {
        if matches!(base, Expr::Integer(k) if *k < 0) {
          join(2 * q);
        } else if crate::functions::predicate_ast::is_complex_number(base) {
          join(4 * q);
        }
      }
    }
  }
  for child in expr_children(e) {
    collect_period(child, n, period);
  }
}

/// Whether a circular function in `e` has an argument that is not linear in
/// `n`.
fn nonlinear_phase(e: &Expr, n: &str) -> bool {
  if let Expr::FunctionCall { name, args } = e
    && is_circular(name)
    && args.len() == 1
    && contains_var(&ev("D", vec![args[0].clone(), id_expr(n)]), n)
  {
    return true;
  }
  expr_children(e).into_iter().any(|c| nonlinear_phase(c, n))
}
