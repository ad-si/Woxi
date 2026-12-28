//! Variables that are no symbols: `Resultant[f[x]^2 - 1, f[x] - 2, f[x]]`.
//!
//! The polynomial functions take any expression that is not arithmetic for a
//! variable. Their implementations know symbols only, so each such variable
//! becomes a symbol spelled like it for the time of the call.

use crate::InterpreterError;
use crate::functions::polynomial_ast::solve::substitute_expr;
use crate::helpers::*;
use crate::syntax::{Expr, map_children};

/// The position of the variables among the arguments, for the functions that
/// need them to be symbols.
fn variable_position(name: &str) -> Option<usize> {
  Some(match name {
    "CoefficientList" | "CoefficientRules" | "CountRoots" | "Decompose"
    | "Discriminant" | "Eliminate" | "Limit" | "Maximize" | "Minimize"
    | "MonomialList" | "Roots" | "SquareFreeQ" | "SymmetricReduction" => 1,
    "PolynomialExtendedGCD"
    | "PolynomialReduce"
    | "Resultant"
    | "SubresultantPolynomials"
    | "Subresultants" => 2,
    _ => return None,
  })
}

/// Whether the function works out the variables itself when none are given.
fn finds_variables(name: &str) -> bool {
  matches!(name, "CoefficientRules" | "MonomialList" | "SquareFreeQ")
}

/// Whether `e` can stand for a variable without being a symbol: a call that
/// is no arithmetic or, for `CoefficientList`, a power (`x^2`, `E^x`), a
/// string, a constant or a comparison.
fn is_composite_variable(name: &str, e: &Expr) -> bool {
  if name == "CoefficientList"
    && (is_arithmetic(e)
      || matches!(
        e,
        Expr::String(_) | Expr::Constant(_) | Expr::Comparison { .. }
      ))
  {
    return true;
  }
  match e {
    Expr::CurriedCall { .. } => true,
    Expr::FunctionCall { name: head, .. } => {
      !matches!(
        head.as_str(),
        "Plus"
          | "Times"
          | "Rational"
          | "Complex"
          | "Element"
          | "Equal"
          | "Unequal"
          | "Less"
          | "LessEqual"
          | "Greater"
          | "GreaterEqual"
          | "Inequality"
          | "And"
          | "Or"
          | "Not"
          | "Rule"
          | "RuleDelayed"
      ) && (head != "Power" || name == "CoefficientList")
        && !crate::functions::predicate_ast::is_numeric_q(e)
    }
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Power,
      ..
    } => {
      name == "CoefficientList"
        && !crate::functions::predicate_ast::is_numeric_q(e)
    }
    _ => false,
  }
}

/// Whether `e` is a sum or a product, which an expanded polynomial does not
/// contain as such: `CoefficientList[x + 1, x + 1]` is `{1 + x}`.
fn is_arithmetic(e: &Expr) -> bool {
  use crate::syntax::BinaryOperator::{Divide, Minus, Plus, Times};
  match e {
    Expr::FunctionCall { name, .. } => name == "Plus" || name == "Times",
    Expr::BinaryOp { op, .. } => matches!(op, Plus | Minus | Times | Divide),
    Expr::UnaryOp { op, .. } => {
      matches!(op, crate::syntax::UnaryOperator::Minus)
    }
    _ => false,
  }
}

/// Replace a variable by its symbol; the powers of a power `b^e` with a
/// multiple of its exponent are powers of it.
fn replace_variable(e: &Expr, variable: &Expr, symbol: &Expr) -> Expr {
  let Some((base, exponent)) =
    crate::functions::integrate_kernels::as_power(variable)
  else {
    return substitute_expr(e, variable, symbol);
  };
  fn power(symbol: &Expr, exponent: i128) -> Expr {
    if exponent == 1 {
      symbol.clone()
    } else {
      pow2(symbol.clone(), Expr::Integer(exponent))
    }
  }
  fn walk(e: &Expr, base: &Expr, exponent: &Expr, symbol: &Expr) -> Expr {
    // `4^x` is the square of `2^x`.
    if let Some((Expr::Integer(b), k)) =
      crate::functions::integrate_kernels::as_power(e)
      && let Expr::Integer(root) = base
      && *root > 1
      && *b > *root
      && crate::evaluator::expr_equal(&k, exponent)
    {
      let mut times = 1;
      let mut value = *root;
      while value < *b && value <= i128::MAX / root {
        value *= root;
        times += 1;
      }
      if value == *b {
        return power(symbol, times);
      }
    }
    if let Some((b, k)) = crate::functions::integrate_kernels::as_power(e)
      && crate::evaluator::expr_equal(b, base)
      && let Ok(Expr::Integer(times)) =
        crate::evaluator::evaluate_expr_to_expr(&div2(k, exponent.clone()))
      && times > 0
    {
      return power(symbol, times);
    }
    // The base itself is a power of its root: `x` is `Sqrt[x]^2`.
    if crate::evaluator::expr_equal(e, base)
      && let Ok(Expr::Integer(times)) = crate::evaluator::evaluate_expr_to_expr(
        &div2(Expr::Integer(1), exponent.clone()),
      )
      && times > 0
    {
      return power(symbol, times);
    }
    map_children(e, &|child| walk(child, base, exponent, symbol))
  }
  walk(e, base, &exponent, symbol)
}

/// The calls of undefined functions a list of equations is written in.
fn unknown_calls(e: &Expr, found: &mut Vec<Expr>) {
  if let Expr::FunctionCall { name, .. } = e
    && is_composite_variable("Eliminate", e)
    && !crate::evaluator::functions::is_builtin_symbol(name)
  {
    if !found
      .iter()
      .any(|known| crate::evaluator::expr_equal(known, e))
    {
      found.push(e.clone());
    }
    return;
  }
  for child in crate::syntax::expr_children(e) {
    unknown_calls(child, found);
  }
}

/// The call `name[args]` with symbols in place of the variables that are
/// none, or `None` when all are symbols already.
pub(super) fn call_with_symbols(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let position = variable_position(name)?;
  let mut args = args.to_vec();
  if args.len() == position && finds_variables(name) {
    let variables =
      crate::functions::math_ast::variables_ast(&args[..1]).ok()?;
    if !matches!(&variables, Expr::List(vars)
      if vars.iter().any(|v| is_composite_variable(name, v)))
    {
      return None;
    }
    if name != "SquareFreeQ" {
      args.push(variables);
    } else if let Expr::List(vars) = &variables {
      let mut plain = args[0].clone();
      for v in vars {
        if is_composite_variable(name, v) {
          plain = replace_variable(&plain, v, &symbol_for(v));
        }
      }
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &[plain],
      ));
    }
  }
  let mut composite: Vec<Expr> = match args.get(position)? {
    Expr::List(vars) => vars.to_vec(),
    Expr::Rule { pattern, .. } if name == "Limit" => vec![(**pattern).clone()],
    v => vec![v.clone()],
  };
  composite.retain(|v| is_composite_variable(name, v));
  if name == "Eliminate" {
    unknown_calls(&args[0], &mut composite);
    composite.dedup_by(|a, b| crate::evaluator::expr_equal(a, b));
  }
  if composite.is_empty() {
    return None;
  }
  if composite.iter().any(is_arithmetic) {
    args[0] = match crate::evaluator::evaluate_function_call_ast(
      "Expand",
      &args[..1],
    ) {
      Ok(expanded) => expanded,
      Err(e) => return Some(Err(e)),
    };
  }
  let pairs: Vec<(Expr, Expr)> = composite
    .into_iter()
    .enumerate()
    .map(|(i, v)| {
      // (`Eliminate` reads its equations back from their text.)
      let symbol = if name == "Eliminate" {
        id_expr(&format!("variable${i}"))
      } else {
        symbol_for(&v)
      };
      (v, symbol)
    })
    .collect();
  let plain: Vec<Expr> = args
    .iter()
    .enumerate()
    .map(|(i, a)| {
      pairs
        .iter()
        .filter(|(v, _)| i == position || !is_arithmetic(v))
        .fold(a.clone(), |e, (v, symbol)| replace_variable(&e, v, symbol))
    })
    .collect();
  let result = match crate::evaluator::evaluate_function_call_ast(name, &plain)
  {
    Ok(result) => result,
    Err(e) => return Some(Err(e)),
  };
  if matches!(&result, Expr::FunctionCall { name: head, .. } if head == name) {
    return Some(Ok(unevaluated(name, &args)));
  }
  let restored = pairs
    .iter()
    .fold(result, |e, (v, symbol)| substitute_expr(&e, symbol, v));
  Some(crate::evaluator::evaluate_expr_to_expr(&restored))
}

/// The symbol for a variable, spelled like it: messages quote it.
fn symbol_for(variable: &Expr) -> Expr {
  Expr::Identifier(crate::syntax::expr_to_string(variable))
}
