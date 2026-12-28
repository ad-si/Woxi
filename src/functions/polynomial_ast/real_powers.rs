//! Negative machine-number exponents in rational functions: `s^(-1.5)` is
//! the denominator `s^1.5`, a variable of its own.

use super::*;

/// Whether `e` has a power of a negative machine number, and `powers` with
/// the bases and exponents of all its powers of machine numbers.
fn collect(e: &Expr, powers: &mut Vec<(Expr, f64)>) {
  if let Some((base, Expr::Real(exponent))) =
    crate::functions::symbolic_sums::as_power(e)
    && exponent != 0.0
    && exponent.is_finite()
  {
    let size = exponent.abs();
    if !powers
      .iter()
      .any(|(b, x)| x.abs() == size && crate::evaluator::expr_equal(b, &base))
    {
      powers.push((base.clone(), exponent));
    } else if exponent < 0.0 {
      for (b, x) in powers.iter_mut() {
        if x.abs() == size && crate::evaluator::expr_equal(b, &base) {
          *x = exponent;
        }
      }
    }
    return;
  }
  for child in crate::syntax::expr_children(e) {
    collect(child, powers);
  }
}

fn replace(e: &Expr, powers: &[(Expr, f64)]) -> Expr {
  if let Some((base, Expr::Real(exponent))) =
    crate::functions::symbolic_sums::as_power(e)
    && let Some(i) = powers.iter().position(|(b, x)| {
      x.abs() == exponent.abs() && crate::evaluator::expr_equal(b, &base)
    })
  {
    let symbol = Expr::Identifier(stand_in(i));
    return if exponent < 0.0 {
      pow2(symbol, Expr::Integer(-1))
    } else {
      symbol
    };
  }
  crate::syntax::map_children(e, &|c| replace(c, powers))
}

fn stand_in(i: usize) -> String {
  format!("$realPower{i}")
}

/// `f(e)` with symbols in place of the powers of machine numbers, where one
/// of these is negative.
pub(super) fn with_real_powers_as_symbols(
  e: &Expr,
  f: impl FnOnce(&Expr) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  let mut powers = Vec::new();
  collect(e, &mut powers);
  if !powers.iter().any(|(_, x)| *x < 0.0) {
    return None;
  }
  evaluate_with_symbols(e, &powers, f)
}

/// Whether `e` has powers of machine numbers.
pub(super) fn has_real_powers(e: &Expr) -> bool {
  let mut powers = Vec::new();
  collect(e, &mut powers);
  !powers.is_empty()
}

fn evaluate_with_symbols(
  e: &Expr,
  powers: &[(Expr, f64)],
  f: impl FnOnce(&Expr) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  let replaced =
    crate::evaluator::evaluate_expr_to_expr(&replace(e, powers)).ok()?;
  Some(f(&replaced).and_then(|result| {
    let restored =
      powers
        .iter()
        .enumerate()
        .fold(result, |result, (i, (base, x))| {
          crate::syntax::substitute_variable(
            &result,
            &stand_in(i),
            &pow2(base.clone(), Expr::Real(x.abs())),
          )
        });
    crate::evaluator::evaluate_expr_to_expr(&restored)
  }))
}
