//! Circular and hyperbolic functions next to their reciprocals: `Cos[x]` and
//! `Sec[x]` are powers of one variable when fractions are combined.

use super::*;
use crate::syntax::map_children;

/// A function (the variable) and its reciprocal.
const PAIRS: [(&str, &str); 6] = [
  ("Cos", "Sec"),
  ("Cot", "Tan"),
  ("Csc", "Sin"),
  ("Cosh", "Sech"),
  ("Coth", "Tanh"),
  ("Csch", "Sinh"),
];

/// Whether `e` is a sum, a product or a power: `Log[Cos[x]]` is a variable of
/// its own.
fn is_algebraic(e: &Expr) -> bool {
  match e {
    Expr::BinaryOp { op, .. } => matches!(
      op,
      BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide
        | BinaryOperator::Power
    ),
    Expr::UnaryOp { op, .. } => matches!(op, UnaryOperator::Minus),
    Expr::FunctionCall { name, .. } => {
      matches!(name.as_str(), "Plus" | "Times" | "Power")
    }
    _ => false,
  }
}

fn collect(e: &Expr, calls: &mut Vec<Expr>) {
  if let Expr::FunctionCall { name, args } = e
    && args.len() == 1
    && PAIRS.iter().any(|(f, r)| name == f || name == r)
    && !calls.iter().any(|c| crate::evaluator::expr_equal(c, e))
  {
    calls.push(e.clone());
  }
  if is_algebraic(e) {
    for child in crate::syntax::expr_children(e) {
      collect(child, calls);
    }
  }
}

fn replace(e: &Expr, rules: &[(Expr, Expr)]) -> Expr {
  match rules
    .iter()
    .find(|(from, _)| crate::evaluator::expr_equal(from, e))
  {
    Some((_, to)) => to.clone(),
    None if is_algebraic(e) => map_children(e, &|c| replace(c, rules)),
    None => e.clone(),
  }
}

/// `f(e)` with a symbol `v` for each function whose reciprocal is in `e` too,
/// and `1/v` for that; powers of `v` in denominators are powers of the
/// reciprocal afterwards. `None` without such a pair.
pub(super) fn with_reciprocals_as_powers(
  e: &Expr,
  f: impl FnOnce(&Expr) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  let mut calls = Vec::new();
  collect(e, &mut calls);
  let mut pairs = Vec::new();
  for call in &calls {
    let Expr::FunctionCall { name, args } = call else {
      continue;
    };
    let Some((_, reciprocal)) = PAIRS.iter().find(|(f, _)| name == f) else {
      continue;
    };
    let other = call1(reciprocal, args[0].clone());
    if calls
      .iter()
      .any(|c| crate::evaluator::expr_equal(c, &other))
    {
      let symbol = format!("$reciprocal{}", pairs.len());
      pairs.push((call.clone(), other, symbol));
    }
  }
  if pairs.is_empty() {
    return None;
  }
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let rules: Vec<(Expr, Expr)> = pairs
    .iter()
    .flat_map(|(function, other, symbol)| {
      let v = Expr::Identifier(symbol.clone());
      [
        (function.clone(), v.clone()),
        (other.clone(), pow2(v, Expr::Integer(-1))),
      ]
    })
    .collect();
  let replaced = eval(&replace(e, &rules)).ok()?;
  let restore = |result: Expr| {
    let (num, den) = super::together::extract_num_den(&result);
    let mut above = vec![num];
    let mut below = Vec::new();
    for factor in collect_multiplicative_factors(&den) {
      let (base, exponent) = crate::functions::symbolic_sums::as_power(&factor)
        .unwrap_or_else(|| (factor.clone(), Expr::Integer(1)));
      match pairs.iter().find(
        |(_, _, symbol)| matches!(&base, Expr::Identifier(v) if v == symbol),
      ) {
        Some((_, other, _)) => above.push(pow2(other.clone(), exponent)),
        None => below.push(factor),
      }
    }
    let restored = if above.len() == 1 {
      result
    } else if below.iter().all(|b| matches!(b, Expr::Integer(1))) {
      times(above)
    } else {
      div2(times(above), times(below))
    };
    let back: Vec<(Expr, Expr)> = pairs
      .iter()
      .map(|(function, _, symbol)| {
        (Expr::Identifier(symbol.clone()), function.clone())
      })
      .collect();
    eval(&replace(&restored, &back))
  };
  Some(f(&replaced).and_then(restore))
}
