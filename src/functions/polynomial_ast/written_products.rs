//! `Factor` of a product as it is written: every factor is taken apart on
//! its own, and its sign follows from the factors before it.

use super::{
  collect_additive_terms, collect_multiplicative_factors, max_power_int,
};
use crate::InterpreterError;
use crate::functions::list_helpers_ast::{canonical_cmp, stable_sort_by};
use crate::functions::math_ast::{expr_to_rational, try_eval_to_f64};
use crate::functions::predicate_ast::is_numeric_q;
use crate::functions::symbolic_sums::as_power;
use crate::helpers::*;
use crate::syntax::Expr;

fn eval(e: &Expr) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(e)
}

fn is_sum(e: &Expr) -> bool {
  collect_additive_terms(e).len() > 1
}

/// `base^n` taken apart, `n` being 1 for anything but an integer power.
fn integer_power(e: &Expr) -> (Expr, i128) {
  match as_power(e) {
    Some((base, Expr::Integer(n))) => (base.clone(), n),
    _ => (e.clone(), 1),
  }
}

/// Whether `e` is built from symbols and real numbers, roots of integers and
/// named constants among them, by sums, products and powers.
fn is_plain(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Constant(_) => true,
    Expr::Identifier(s) => s != "I" && !s.contains("Infinity"),
    _ if expr_to_rational(e).is_some() => true,
    _ => {
      if let Some((base, exponent)) = as_power(e) {
        return match &exponent {
          Expr::Integer(_) => is_plain(&base),
          _ => {
            expr_to_rational(&exponent).is_some()
              && matches!(base, Expr::Integer(n) if n > 0)
          }
        };
      }
      let terms = collect_additive_terms(e);
      if terms.len() > 1 {
        return terms.iter().all(is_plain);
      }
      let factors = collect_multiplicative_factors(e);
      factors.len() > 1 && factors.iter().all(is_plain)
    }
  }
}

/// Whether a root or a named constant occurs in `e`.
fn has_constants(e: &Expr) -> bool {
  match e {
    Expr::Constant(_) => true,
    _ if matches!(as_power(e), Some((_, x)) if !matches!(x, Expr::Integer(_))) => {
      true
    }
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .any(has_constants),
  }
}

fn variables(e: &Expr) -> Vec<String> {
  let mut found = std::collections::HashSet::new();
  super::collect_variables(e, &mut found);
  let mut found: Vec<String> = found
    .into_iter()
    .filter(|v| !is_numeric_q(&id_expr(v)))
    .collect();
  stable_sort_by(&mut found, |a, b| canonical_cmp(&id_expr(a), &id_expr(b)));
  found
}

fn is_negative_term(term: &Expr) -> bool {
  let number: Vec<Expr> = collect_multiplicative_factors(term)
    .into_iter()
    .filter(is_numeric_q)
    .collect();
  try_eval_to_f64(&times(number)).is_some_and(|v| v < 0.0)
}

/// The term of the sum `e` that is highest in `order`, the first variable
/// before the second.
fn leading_term(e: &Expr, order: &[String]) -> Option<Expr> {
  collect_additive_terms(e)
    .into_iter()
    .map(|t| {
      let degrees: Vec<i128> = order
        .iter()
        .map(|v| max_power_int(&t, v).unwrap_or(0))
        .collect();
      (degrees, t)
    })
    .reduce(|a, b| if b.0 > a.0 { b } else { a })
    .map(|(_, t)| t)
}

/// Whether the sum `e` has the sign opposite to the one it is given next to
/// factors with the variables `before`.
fn has_wrong_sign(e: &Expr, before: &[String]) -> bool {
  let own = variables(e);
  let lead = match own.iter().find(|v| before.contains(v)) {
    Some(shared) => {
      let mut order = vec![shared.clone()];
      order.extend(own.iter().filter(|v| *v != shared).cloned());
      leading_term(e, &order)
    }
    None if has_constants(e) => collect_additive_terms(e)
      .into_iter()
      .find(|t| expr_to_rational(t).is_none()),
    None => leading_term(e, &own),
  };
  lead.is_some_and(|t| is_negative_term(&t))
}

/// `Factor` of the product or power `e`. `None` if it is none, or has other
/// functions or complex numbers in it.
pub(super) fn factor_written_product(
  e: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let written: Vec<(Expr, i128)> = collect_multiplicative_factors(e)
    .iter()
    .map(integer_power)
    .collect();
  let sums = written.iter().filter(|(b, _)| is_sum(b)).count();
  let parts = written
    .iter()
    .filter(|(b, _)| expr_to_rational(b).is_none())
    .count();
  let root_power = matches!(&written[..], [.., (base, n)]
    if *n > 1 && parts == 1 && has_constants(base));
  if variables(e).is_empty() {
    return Ok(None);
  }
  if sums == 0 || (parts < 2 && !root_power) || !is_plain(e) {
    return Ok(None);
  }
  let mut number: Vec<Expr> = Vec::new();
  let mut factors: Vec<(Expr, i128)> = Vec::new();
  let mut before: Vec<String> = Vec::new();
  for (base, n) in &written {
    if !is_sum(base) {
      factors.push((base.clone(), *n));
      before.extend(variables(base));
      continue;
    }
    let base = eval(&super::factor_ast(std::slice::from_ref(base))?)?;
    for factor in collect_multiplicative_factors(&base) {
      let (mut factor, m) = integer_power(&factor);
      let Some(n) = m.checked_mul(*n) else {
        return Ok(None);
      };
      if is_sum(&factor) && has_wrong_sign(&factor, &before) {
        factor = super::expand_and_combine(&neg(factor));
        if n % 2 != 0 {
          number.push(Expr::Integer(-1));
        }
      }
      match factors
        .iter_mut()
        .find(|(f, _)| crate::evaluator::expr_equal(f, &factor))
      {
        Some((_, k)) => *k += n,
        None => factors.push((factor, n)),
      }
    }
    before.extend(variables(&base));
  }
  // (The same factor with the other sign.)
  let mut merged: Vec<(Expr, i128)> = Vec::new();
  for (factor, n) in factors {
    let opposite =
      is_sum(&factor).then(|| super::expand_and_combine(&neg(factor.clone())));
    match merged.iter_mut().find(|(f, _)| {
      opposite
        .as_ref()
        .is_some_and(|o| crate::evaluator::expr_equal(f, o))
    }) {
      Some((_, k)) => {
        *k += n;
        if n % 2 != 0 {
          number.push(Expr::Integer(-1));
        }
      }
      None => merged.push((factor, n)),
    }
  }
  number.extend(
    merged
      .into_iter()
      .filter(|(_, n)| *n != 0)
      .map(|(f, n)| pow2(f, Expr::Integer(n))),
  );
  eval(&times(number)).map(Some)
}
