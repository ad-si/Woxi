use super::*;
use crate::evaluator::pattern_matching::expr_equal;
use crate::functions::calculus_ast::is_constant_wrt;

// ─── PolynomialQ ────────────────────────────────────────────────────

/// PolynomialQ[expr, var] - Tests if expr is a polynomial in var
pub fn polynomial_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "PolynomialQ expects 1 or 2 arguments".into(),
    ));
  }

  if args.len() == 1 {
    return Ok(bool_expr(is_polynomial_in_its_variables(&args[0])));
  }

  // A number is no unknown, and a sum or a product cannot be one.
  let variables = match &args[1] {
    Expr::List(vars) => &vars[..],
    one => std::slice::from_ref(one),
  };
  let number = crate::functions::predicate_ast::is_numeric_q;
  if let Some(bad) = variables.iter().find(|v| {
    !number(v)
      && (matches!(v, Expr::FunctionCall { name, .. }
        if name == "Plus" || name == "Times")
        || matches!(v, Expr::BinaryOp { op, .. }
          if *op != crate::syntax::BinaryOperator::Power))
  }) {
    crate::functions::calculus_ast::emit_invalid_variable("General", bad);
    return Ok(crate::helpers::unevaluated("PolynomialQ", args));
  }

  match &args[1] {
    Expr::Identifier(name) => Ok(bool_expr(is_polynomial(&args[0], name))),
    one if number(one) => Ok(bool_expr(true)),
    Expr::List(vars) => {
      // PolynomialQ[expr, {v1, v2, ...}] — polynomial in all listed vars.
      // Each vi may be a symbol or a sub-expression treated as an atomic variable.
      for v in vars {
        if !is_polynomial_in_var(&args[0], v) {
          return Ok(bool_expr(false));
        }
      }
      Ok(bool_expr(true))
    }
    other => {
      // Non-symbol expression like f[a] — treat as atomic variable.
      Ok(bool_expr(is_polynomial_in_var(&args[0], other)))
    }
  }
}

/// RationalExpressionQ[expr, x] - whether expr is built from x and
/// expressions free of x by sums, products and integer powers, so that it
/// is a ratio of polynomials in x: `(x^2 + 1)/(x - Sin[y])` and
/// `1/(1 + 1/x)` are, `Sqrt[x]/(1 + x)` and `Sin[x]` are not. The variable
/// may be a symbol, an expression such as `f[a]` taken as a variable, or a
/// list of them.
pub fn rational_expression_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let vars: Vec<Expr> = match &args[1] {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  // Every variable becomes a fresh symbol, so a compound one (`f[a]`) is
  // recognized wherever it occurs.
  let mut expr = args[0].clone();
  let mut names = Vec::new();
  for (i, v) in vars.iter().enumerate() {
    if let Expr::Identifier(name) = v {
      names.push(name.clone());
    } else {
      let fresh = format!("$__RationalVar{i}__");
      expr = replace_subexpr(&expr, v, &id_expr(&fresh));
      names.push(fresh);
    }
  }
  Ok(bool_expr(is_rational_in(&expr, &names)))
}

fn is_rational_in(expr: &Expr, vars: &[String]) -> bool {
  if vars.iter().all(|v| is_constant_wrt(expr, v)) {
    return true;
  }
  let power = |base: &Expr, exponent: &Expr| {
    matches!(exponent, Expr::Integer(_) | Expr::BigInteger(_))
      && is_rational_in(base, vars)
  };
  match expr {
    Expr::Identifier(_) => true,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => power(left, right),
    Expr::BinaryOp {
      op:
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide,
      left,
      right,
    } => is_rational_in(left, vars) && is_rational_in(right, vars),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_rational_in(operand, vars),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" | "Times" => args.iter().all(|a| is_rational_in(a, vars)),
      "Power" if args.len() == 2 => power(&args[0], &args[1]),
      _ => false,
    },
    _ => false,
  }
}

/// Check if `expr` is a polynomial in `var_expr`, which may be a symbol or a
/// sub-expression (e.g. f[a]) treated as an atomic variable. Implemented by
/// substituting every occurrence of `var_expr` in `expr` with a fresh
/// identifier, then delegating to the symbol-based `is_polynomial`.
fn is_polynomial_in_var(expr: &Expr, var_expr: &Expr) -> bool {
  if let Expr::Identifier(name) = var_expr {
    return is_polynomial(expr, name);
  }
  const FRESH: &str = "$__PolyVar__";
  let fresh = id_expr(FRESH);
  let substituted = replace_subexpr(expr, var_expr, &fresh);
  if has_negative_powers(&substituted) {
    return false;
  }
  is_polynomial(&substituted, FRESH)
}

/// Structurally replace every occurrence of `target` in `expr` with `replacement`.
fn replace_subexpr(expr: &Expr, target: &Expr, replacement: &Expr) -> Expr {
  if expr_equal(expr, target) {
    return replacement.clone();
  }
  match expr {
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      replace_subexpr(left, target, replacement),
      replace_subexpr(right, target, replacement),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(replace_subexpr(operand, target, replacement)),
    },
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| replace_subexpr(a, target, replacement))
        .collect(),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| replace_subexpr(a, target, replacement))
        .collect(),
    ),
    _ => expr.clone(),
  }
}

/// Check if an expression contains any negative powers (indicating non-polynomial structure)
fn has_negative_powers(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::Constant(_)
    | Expr::Identifier(_) => false,
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Power => {
        if let Expr::Integer(n) = right.as_ref()
          && *n < 0
        {
          return true;
        }
        has_negative_powers(left) || has_negative_powers(right)
      }
      BinaryOperator::Divide => {
        // a / b — check if b contains variables (non-constant denominator)
        if !matches!(right.as_ref(), Expr::Integer(_) | Expr::Real(_)) {
          return true;
        }
        has_negative_powers(left)
      }
      _ => has_negative_powers(left) || has_negative_powers(right),
    },
    Expr::UnaryOp { operand, .. } => has_negative_powers(operand),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Power" if args.len() == 2 => {
        if let Expr::Integer(n) = &args[1]
          && *n < 0
        {
          return true;
        }
        args.iter().any(has_negative_powers)
      }
      "Times" | "Plus" => args.iter().any(has_negative_powers),
      "Rational" => false,
      _ => false, // Function calls (Sin, Cos, x[1]) don't count
    },
    _ => false,
  }
}

/// Whether `e` is written with numbers, sums, products and rational powers.
fn is_algebraic(e: &Expr) -> bool {
  if crate::evaluator::pattern_matching::is_number(e)
    || crate::functions::predicate_ast::is_complex_number(e)
  {
    return true;
  }
  if let Some((base, exponent)) =
    crate::functions::integrate_kernels::as_power(e)
  {
    return is_algebraic(base)
      && crate::functions::math_ast::expr_to_rational(&exponent).is_some();
  }
  match e {
    Expr::BinaryOp { left, right, .. } => {
      is_algebraic(left) && is_algebraic(right)
    }
    Expr::UnaryOp { operand, .. } => is_algebraic(operand),
    Expr::FunctionCall { name, args } if name == "Plus" || name == "Times" => {
      args.iter().all(is_algebraic)
    }
    _ => false,
  }
}

/// Whether a product has a negative number among its factors (`-1`, `-2 x`).
fn has_negative_factor(e: &Expr) -> bool {
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => true,
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => has_negative_factor(left) || has_negative_factor(right),
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(has_negative_factor)
    }
    _ => {
      crate::functions::math_ast::try_eval_to_f64(e).is_some_and(|v| v < 0.0)
    }
  }
}

/// `PolynomialQ[expr]`: anything that is no sum, product or power is a
/// variable (`Sin[x]`, `Sqrt[x]`, `x^a`), so only a negative power of one
/// rules a polynomial out, or a list or an indeterminate term.
fn is_polynomial_in_its_variables(expr: &Expr) -> bool {
  if matches!(expr, Expr::List(_))
    || matches!(expr, Expr::Identifier(s) if s == "Indeterminate")
  {
    return false;
  }
  if is_algebraic(expr) {
    return true;
  }
  if let Some((base, exponent)) =
    crate::functions::integrate_kernels::as_power(expr)
  {
    return !has_negative_factor(&exponent)
      && is_polynomial_in_its_variables(base);
  }
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
      left,
      right,
    } => {
      is_polynomial_in_its_variables(left)
        && is_polynomial_in_its_variables(right)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => is_polynomial_in_its_variables(left) && is_algebraic(right),
    Expr::UnaryOp { operand, .. } => is_polynomial_in_its_variables(operand),
    Expr::FunctionCall { name, args } if name == "Plus" || name == "Times" => {
      args.iter().all(is_polynomial_in_its_variables)
    }
    _ => true,
  }
}

/// Whether `base^exponent` is a polynomial in `var`. Any exponent other than a
/// non-negative integer (`y^-1`, `x^y`) needs a base without the variable.
fn is_polynomial_power(base: &Expr, exponent: &Expr, var: &str) -> bool {
  match exponent {
    Expr::Integer(n) if *n >= 0 => is_polynomial(base, var),
    _ => is_constant_wrt(exponent, var) && is_constant_wrt(base, var),
  }
}

/// Recursively check whether an expression is a polynomial in `var`.
pub(crate) fn is_polynomial(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Integer(_) | Expr::Real(_) | Expr::Constant(_) => true,
    Expr::Identifier(_) => true, // either it IS the variable or a constant symbol – both ok
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times => {
        is_polynomial(left, var) && is_polynomial(right, var)
      }
      BinaryOperator::Power => is_polynomial_power(left, right, var),
      BinaryOperator::Divide => {
        // polynomial / constant-in-var is still polynomial
        is_polynomial(left, var) && is_constant_wrt(right, var)
      }
      _ => is_constant_wrt(expr, var),
    },
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_polynomial(operand, var),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" | "Times" => args.iter().all(|a| is_polynomial(a, var)),
      "Power" if args.len() == 2 => {
        is_polynomial_power(&args[0], &args[1], var)
      }
      _ => is_constant_wrt(expr, var),
    },
    Expr::List(_) => false,
    _ => is_constant_wrt(expr, var),
  }
}
