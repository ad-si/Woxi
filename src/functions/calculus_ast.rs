//! AST-native calculus functions (D, Integrate).
//!
//! These functions work directly with `Expr` AST nodes for symbolic differentiation
//! and integration.

use super::*;
use crate::functions::math_ast::{gcd_i128, is_sqrt, make_sqrt, rat_reduce};

thread_local! {
  /// Active `NonConstants` context for `D`. Holds the symbol names that must be
  /// treated as depending on the differentiation variable, together with the
  /// original `NonConstants -> {…}` option rule used to render the carried
  /// `D[a, x, NonConstants -> {…}]` derivative terms.
  static NON_CONSTANTS: std::cell::RefCell<Option<(Vec<String>, Expr)>> =
    const { std::cell::RefCell::new(None) };
}

/// Run `f` with the given `NonConstants` context installed, restoring the
/// previous context afterwards.
fn with_non_constants<F, R>(names: Vec<String>, rule: Expr, f: F) -> R
where
  F: FnOnce() -> R,
{
  let prev = NON_CONSTANTS.with(|nc| nc.borrow_mut().replace((names, rule)));
  let result = f();
  NON_CONSTANTS.with(|nc| *nc.borrow_mut() = prev);
  result
}

thread_local! {
  /// Shared leaf-evaluation budget for the *entire* call tree of one
  /// top-level `NIntegrate` — `None` when no `NIntegrate` is currently
  /// running. An iterated integral (`NIntegrate[…, {y,…}, {z,…}]`) reduces
  /// to an outer 1D quadrature whose integrand, at every sampled outer
  /// point, runs a whole new inner `NIntegrate`. Without a shared bound,
  /// each dimension gets its own independent evaluation cap and a
  /// non-converging integrand (e.g. `Boole[…]`, discontinuous at the
  /// region boundary) exhausts its cap at *every* one of the potentially
  /// thousands of outer samples, multiplying instead of sharing the bound
  /// — turning a call meant to return in bounded time into one that
  /// effectively hangs. Pooling one budget across the whole tree keeps the
  /// same "always bounded" guarantee regardless of nesting depth.
  static NINTEGRATE_BUDGET: std::cell::Cell<Option<u64>> =
    const { std::cell::Cell::new(None) };
}

/// Total shared leaf-evaluation budget for one top-level `NIntegrate` call
/// tree — matches the combined ceiling a single (non-iterated) dimension
/// already used (tanh-sinh's 20,000 plus adaptive Simpson's 10,000
/// fallback), so an ordinary 1D integral's behavior is unchanged; an
/// iterated integral now shares this same total across every dimension
/// instead of multiplying it.
const NINTEGRATE_TOTAL_BUDGET: u64 = 2_000_000;

/// Run `f` with a shared `NIntegrate` evaluation budget installed, unless
/// one is already active — a nested/iterated call reuses its parent's
/// budget rather than getting a fresh one of its own, so the whole call
/// tree draws from one pool.
fn with_nintegrate_budget<F, R>(f: F) -> R
where
  F: FnOnce() -> R,
{
  let is_top_level = NINTEGRATE_BUDGET.with(|b| b.get().is_none());
  if is_top_level {
    NINTEGRATE_BUDGET.with(|b| b.set(Some(NINTEGRATE_TOTAL_BUDGET)));
  }
  let result = f();
  if is_top_level {
    NINTEGRATE_BUDGET.with(|b| b.set(None));
  }
  result
}

/// Take up to `want` units from the shared `NIntegrate` budget, returning
/// how many are actually available. Callers should return whatever they
/// don't end up spending via [`nintegrate_budget_return`].
fn nintegrate_budget_take(want: u64) -> u64 {
  NINTEGRATE_BUDGET.with(|b| match b.get() {
    Some(remaining) => {
      let take = remaining.min(want);
      b.set(Some(remaining - take));
      take
    }
    // No budget installed (shouldn't happen: `nintegrate_ast` always
    // installs one) — don't artificially constrain the caller.
    None => want,
  })
}

/// Return `n` unspent units to the shared `NIntegrate` budget.
fn nintegrate_budget_return(n: u64) {
  NINTEGRATE_BUDGET.with(|b| {
    if let Some(remaining) = b.get() {
      b.set(Some(remaining + n));
    }
  });
}

/// D[expr, var] or D[expr, {var, n}] or D[expr, x, y, ...] - Symbolic differentiation
pub fn d_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "D expects at least 2 arguments".into(),
    ));
  }

  // Trailing option rules (e.g. `NonConstants -> {a}`) must not be treated as
  // extra differentiation variables. wolframscript: `D[x^2, x,
  // NonConstants -> {a}]` is `2 x`, not `0`.
  fn option_name(e: &Expr) -> Option<String> {
    if let Expr::Rule { pattern, .. } = e
      && let Expr::Identifier(s) = pattern.as_ref()
    {
      Some(s.clone())
    } else {
      None
    }
  }
  if args[1..].iter().any(|a| option_name(a).is_some()) {
    let expr = &args[0];
    let unevaluated = || unevaluated("D", args);
    let mut diff_vars: Vec<Expr> = Vec::new();
    let mut non_constants: Vec<Expr> = Vec::new();
    for a in &args[1..] {
      match option_name(a).as_deref() {
        Some("NonConstants") => {
          if let Expr::Rule { replacement, .. } = a {
            match replacement.as_ref() {
              Expr::List(vs) => non_constants.extend(vs.iter().cloned()),
              other => non_constants.push(other.clone()),
            }
          }
        }
        // NonConstants is D's only option. Any other option is unknown, so
        // wolframscript emits `D::optx` and leaves the call unevaluated.
        Some(opt) => {
          crate::emit_message(&format!(
            "D::optx: Unknown option {} in {}.",
            opt,
            expr_to_output(&unevaluated())
          ));
          return Ok(unevaluated());
        }
        None => diff_vars.push(a.clone()),
      }
    }
    // No variables left once the options are set aside: like D[f], the
    // derivative of order zero (D[f, NonConstants -> {x}] is f).
    if diff_vars.is_empty() {
      return Ok(expr.clone());
    }
    // Differentiate against the real variables, treating every NonConstants
    // symbol as dependent on the differentiation variable. Its derivative is
    // carried symbolically as `D[a, x, NonConstants -> {…}]`, e.g.
    // `D[a x^2, x, NonConstants -> {a}]` = `2 a x + x^2 D[a, x, NonConstants -> {a}]`.
    let names: Vec<String> = non_constants
      .iter()
      .filter_map(|nc| match nc {
        Expr::Identifier(n) => Some(n.clone()),
        _ => None,
      })
      .collect();
    let rule =
      rule_expr(id_expr("NonConstants"), Expr::List(non_constants.into()));
    let mut new_args = vec![expr.clone()];
    new_args.extend(diff_vars);
    return with_non_constants(names, rule, || d_ast(&new_args));
  }

  // D[expr, x, y, ...] — mixed partial derivatives: differentiate sequentially
  if args.len() > 2 {
    // First differentiate with respect to the last variable
    let inner = d_ast(&[args[0].clone(), args[1].clone()])?;
    // A variable D rejected (`D[x^2, 2, x]`, D::ivar) stops the chain: the
    // whole call stays unevaluated rather than differentiating its own
    // unevaluated form against the remaining variables.
    if matches!(&inner, Expr::FunctionCall { name, .. } if name == "D") {
      return Ok(unevaluated("D", args));
    }
    // Then differentiate the result with respect to remaining variables
    let mut remaining = vec![inner];
    remaining.extend_from_slice(&args[2..]);
    return d_ast(&remaining);
  }

  // Thread over lists in the first argument: D[{f1, f2, ...}, var] -> {D[f1, var], D[f2, var], ...}
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, _> = items
      .iter()
      .map(|item| d_ast(&[item.clone(), args[1].clone()]))
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  // Thread over equations: D[lhs == rhs, var] -> D[lhs, var] == D[rhs, var]
  if let Expr::Comparison {
    operands,
    operators,
  } = &args[0]
    && operators.iter().all(|op| matches!(op, ComparisonOp::Equal))
  {
    let mut derived = Vec::with_capacity(operands.len());
    for operand in operands {
      let mut a = vec![operand.clone()];
      a.extend_from_slice(&args[1..]);
      derived.push(d_ast(&a)?);
    }
    return crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
      operands: derived,
      operators: operators.clone(),
    });
  }

  // Handle D[expr, {{x, y, ...}}] — gradient/Jacobian
  if let Expr::List(outer_items) = &args[1]
    && outer_items.len() == 1
    && let Expr::List(vars) = &outer_items[0]
  {
    if let Expr::List(_) = &args[0] {
      // D[{f1, f2, ...}, {{x, y, ...}}] → Jacobian matrix
      let expr_list = match &args[0] {
        Expr::List(items) => items.clone(),
        _ => unreachable!(),
      };
      let mut rows = Vec::new();
      for f in &expr_list {
        let mut row = Vec::new();
        for v in vars {
          row.push(d_ast(&[f.clone(), v.clone()])?);
        }
        rows.push(Expr::List(row.into()));
      }
      return Ok(Expr::List(rows.into()));
    }
    // D[f, {{x, y, ...}}] → gradient vector
    let mut result = Vec::new();
    for v in vars {
      result.push(d_ast(&[args[0].clone(), v.clone()])?);
    }
    return Ok(Expr::List(result.into()));
  }

  // Handle D[expr, {{x, y, ...}, n}] — n-th order derivative tensor.
  // Recursively: result[i_1][i_2]…[i_n] = D[expr, v_{i_1}, …, v_{i_n}].
  // Base case n == 0 returns `expr` itself; n == 1 yields the gradient.
  if let Expr::List(outer_items) = &args[1]
    && outer_items.len() == 2
    && let Expr::List(vars) = &outer_items[0]
    && let Expr::Integer(n_val) = &outer_items[1]
    && *n_val >= 0
  {
    let n = *n_val as usize;
    if n == 0 {
      return Ok(args[0].clone());
    }
    let mut rows = Vec::with_capacity(vars.len());
    let inner_spec = Expr::List(
      vec![Expr::List(vars.clone()), Expr::Integer((n - 1) as i128)].into(),
    );
    for v in vars {
      let first = d_ast(&[args[0].clone(), v.clone()])?;
      let nested = d_ast(&[first, inner_spec.clone()])?;
      rows.push(nested);
    }
    return Ok(Expr::List(rows.into()));
  }

  // If args[1] is a 2-element List that isn't a valid {var, n} (n must
  // be a non-negative integer), return unevaluated — matching
  // wolframscript for forms like D[expr, {x, y}] with symbolic y.
  if let Expr::List(items) = &args[1]
    && items.len() == 2
    && !matches!(&items[1], Expr::Integer(n) if *n >= 0)
  {
    return Ok(unevaluated("D", args));
  }

  // Handle D[expr, {var, n}] for higher-order derivatives.
  if let Expr::List(items) = &args[1]
    && items.len() == 2
    && let Expr::Integer(n_val) = &items[1]
    && *n_val >= 0
  {
    let n = *n_val as usize;
    // Identifier variable — symbolic differentiation.
    if let Expr::Identifier(var_name) = &items[0] {
      let mut result = args[0].clone();
      for _ in 0..n {
        result = differentiate(&result, var_name)?;
        result = simplify(result);
      }
      return Ok(result);
    }
    // Slot variable: replace `Slot[k]` with a fresh symbol, run the
    // standard chain-rule differentiation, then put the slot back.
    if let Expr::Slot(_) = &items[0] {
      let fresh = "$__DSlotVar__";
      let body = replace_subexpr_simple(&args[0], &items[0], &id_expr(fresh));
      let mut result = body;
      for _ in 0..n {
        result = differentiate(&result, fresh)?;
        result = simplify(result);
      }
      // Putting the slot back changes where the factor sorts, so the
      // result is re-evaluated into canonical order.
      result = replace_subexpr_simple(&result, &id_expr(fresh), &items[0]);
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    // Non-symbol variable specifier (e.g. x[k]) — apply
    // differentiate_wrt_expr n times.
    let mut result = args[0].clone();
    for _ in 0..n {
      result = differentiate_wrt_expr(&result, &items[0])?;
      result = simplify(result);
    }
    return Ok(result);
  }

  // Slot variable: same fresh-symbol trick as the {Slot, n} branch.
  if let Expr::Slot(_) = &args[1] {
    let fresh = "$__DSlotVar__";
    let body = replace_subexpr_simple(&args[0], &args[1], &id_expr(fresh));
    let result = differentiate(&body, fresh)?;
    let result = simplify(result);
    return crate::evaluator::evaluate_expr_to_expr(&replace_subexpr_simple(
      &result,
      &id_expr(fresh),
      &args[1],
    ));
  }

  // Get the variable name
  let var_name = match &args[1] {
    Expr::Identifier(name) => name.clone(),
    // For indexed variables like x[k], differentiate with respect to the full expression
    // This treats x[k] as an atomic unit — D[x[i], x[k]] = 0 for symbolic i, k
    other => {
      return differentiate_wrt_expr(&args[0], other);
    }
  };

  // Differentiate the expression and cancel common factors in fractions
  let result = differentiate(&args[0], &var_name)?;
  // Only apply Cancel when the result is a fraction to avoid expanding
  // products. Keep the raw quotient sign: wolframscript's D does not
  // canonicalize (D[ArcCoth[x^2], x] stays (2*x)/(1 - x^4)).
  let (_, den) =
    crate::functions::polynomial_ast::together::extract_num_den(&result);
  // Powers with symbolic exponents (`((x - c)/b)^(a - 1)`, exponentials
  // aside) are not polynomial; canceling over them only makes the GCD
  // search blow up.
  fn has_symbolic_exponent(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, args } => {
        (name == "Power"
          && args.len() == 2
          && !matches!(&args[0], Expr::Constant(c) if c == "E")
          && crate::functions::math_ast::try_eval_to_f64(&args[1]).is_none())
          || args.iter().any(has_symbolic_exponent)
      }
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Power,
        right,
        left,
      } => {
        (!matches!(left.as_ref(), Expr::Constant(c) if c == "E")
          && crate::functions::math_ast::try_eval_to_f64(right).is_none())
          || has_symbolic_exponent(left)
          || has_symbolic_exponent(right)
      }
      Expr::BinaryOp { left, right, .. } => {
        has_symbolic_exponent(left) || has_symbolic_exponent(right)
      }
      Expr::UnaryOp { operand, .. } => has_symbolic_exponent(operand),
      Expr::List(items) => items.iter().any(has_symbolic_exponent),
      _ => false,
    }
  }
  // A purely numeric denominator (`(-3 (1 - z)^2)/2`) has nothing to cancel
  // against; canceling would only rewrite the factors' signs
  // (`(-1 + z)^2`), which D does not do.
  if matches!(&den, Expr::Integer(1)) || has_symbolic_exponent(&result) {
    return Ok(result);
  }
  if matches!(&den, Expr::Integer(_) | Expr::BigInteger(_)) {
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  let canceled =
    crate::functions::polynomial_ast::cancel_expr_keep_quotient_sign(&result);
  // A cancellation that leaves the denominator as it was up to a number
  // has canceled nothing; it would only have moved a sign into a factor
  // (`-1/(6 (1 - z))` as `1/(6 (-1 + z))`).
  let (_, canceled_den) =
    crate::functions::polynomial_ast::together::extract_num_den(&canceled);
  if expr_to_string(&canceled_den) != expr_to_string(&den)
    && let Ok(ratio) = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Together",
      call(
        "Times",
        vec![
          den.clone(),
          call("Power", vec![canceled_den, Expr::Integer(-1)]),
        ],
      ),
    ))
    && crate::functions::predicate_ast::is_numeric_q(&ratio)
  {
    return Ok(result);
  }
  Ok(canceled)
}

/// Recursively replace every occurrence of `target` in `expr` with `replacement`.
/// Used by D[expr, {Slot[k], n}] to swap a slot for a fresh symbolic variable.
pub(crate) fn replace_subexpr_simple(
  expr: &Expr,
  target: &Expr,
  replacement: &Expr,
) -> Expr {
  use crate::evaluator::pattern_matching::expr_equal;
  if expr_equal(expr, target) {
    return replacement.clone();
  }
  match expr {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| replace_subexpr_simple(a, target, replacement))
        .collect(),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| replace_subexpr_simple(a, target, replacement))
        .collect(),
    ),
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      replace_subexpr_simple(left, target, replacement),
      replace_subexpr_simple(right, target, replacement),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(replace_subexpr_simple(operand, target, replacement)),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(replace_subexpr_simple(func, target, replacement)),
      args: args
        .iter()
        .map(|a| replace_subexpr_simple(a, target, replacement))
        .collect(),
    },
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands
        .iter()
        .map(|a| replace_subexpr_simple(a, target, replacement))
        .collect(),
      operators: operators.clone(),
    },
    Expr::Rule {
      pattern,
      replacement: value,
    } => Expr::Rule {
      pattern: Box::new(replace_subexpr_simple(pattern, target, replacement)),
      replacement: Box::new(replace_subexpr_simple(value, target, replacement)),
    },
    _ => expr.clone(),
  }
}

/// Whether `e` is an applied derivative such as `f'[t]`. The parser and `D`
/// build it in two shapes (flattened `Derivative[1, f, t]` vs curried
/// `Derivative[1][f][t]`) that print identically but compare unequal
/// structurally.
fn is_derivative_form(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, .. } => name == "Derivative",
    Expr::CurriedCall { func, .. } => {
      matches!(func.as_ref(), Expr::FunctionCall { name, .. } if name == "Derivative")
        || is_derivative_form(func)
    }
    _ => false,
  }
}

/// Like `replace_subexpr_simple`, but matches applied derivatives by their
/// printed form so both internal shapes of `f'[t]` are recognized.
fn replace_derivative_form(
  expr: &Expr,
  target: &Expr,
  replacement: &Expr,
) -> Expr {
  if is_derivative_form(expr) && expr_to_string(expr) == expr_to_string(target)
  {
    return replacement.clone();
  }
  match expr {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| replace_derivative_form(a, target, replacement))
        .collect(),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| replace_derivative_form(a, target, replacement))
        .collect(),
    ),
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      replace_derivative_form(left, target, replacement),
      replace_derivative_form(right, target, replacement),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(replace_derivative_form(operand, target, replacement)),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(replace_derivative_form(func, target, replacement)),
      args: args
        .iter()
        .map(|a| replace_derivative_form(a, target, replacement))
        .collect(),
    },
    _ => expr.clone(),
  }
}

/// A bare number (3) or an arithmetic-compound expression (2 x, x + 1, x^2,
/// x/2, a b) is not a valid variable to differentiate or expand in —
/// wolframscript reports `D::ivar` / `Series::ivar` and leaves the call
/// unevaluated. Symbol-headed forms such as x[k] or Sin[x] stay valid.
pub(crate) fn is_invalid_calculus_variable(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::BigInteger(_)
    | Expr::BigFloat(_, _) => true,
    Expr::BinaryOp { op, .. } => matches!(
      op,
      BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide
        | BinaryOperator::Power
    ),
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "Plus" | "Minus" | "Times" | "Divide" | "Power" | "Rational"
    ),
    _ => false,
  }
}

/// An expression that no function takes as a variable: a number, numeric
/// constant (`Pi`, `I`), infinity, string or arithmetic compound (`x^2`).
pub(crate) fn is_invalid_variable(e: &Expr) -> bool {
  is_invalid_calculus_variable(e)
    || matches!(e, Expr::String(_))
    || matches!(e, Expr::Identifier(s)
      if matches!(s.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate"))
    || crate::functions::predicate_ast::is_numeric_q(e)
}

/// `{head}::ivar` (as `General::ivar` when `head` is `General`) for a
/// variable that is none.
pub(crate) fn emit_invalid_variable(head: &str, var: &Expr) {
  use crate::syntax::MessagePiece;
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!("{head}::ivar: ")),
    MessagePiece::Expr(var),
    MessagePiece::Text(" is not a valid variable.".to_string()),
  ]));
}

/// Differentiate an expression with respect to a non-symbol expression (e.g., x[k]).
/// For symbolic indexed variables, D[f[x[i]], x[k]] = 0 when we can't determine equality.
fn differentiate_wrt_expr(
  expr: &Expr,
  var_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  if is_invalid_calculus_variable(var_expr) {
    crate::emit_message(&format!(
      "D::ivar: {} is not a valid variable.",
      crate::syntax::expr_to_message_form(var_expr)
    ));
    return Ok(call("D", vec![expr.clone(), var_expr.clone()]));
  }
  // Replace every occurrence of `var_expr` (matched structurally, so a
  // differently-indexed occurrence like `x[i]` inside `D[x[i], x[k]]` is left
  // alone — it is not the same atomic unit as `x[k]` and stays constant with
  // respect to it) with a fresh plain symbol, run it through the ordinary
  // `differentiate`, then substitute the fresh symbol back. `differentiate`
  // already implements every rule (power, quotient, chain rule through
  // Sin/Log/Exp/..., etc.) — this is the same trick the `Slot[k]` case above
  // uses, and it retires a second, partial rule set (previously just
  // Plus/Times) that silently fell to "treat as constant → 0" for anything
  // else, e.g. `D[(a x[k])^2, x[k]]` or `D[Log[x[k]], x[k]]`.
  let fresh = "$__DIndexedVar__";
  let body = if is_derivative_form(var_expr) {
    replace_derivative_form(expr, var_expr, &id_expr(fresh))
  } else {
    replace_subexpr_simple(expr, var_expr, &id_expr(fresh))
  };
  let result = differentiate(&body, fresh)?;
  let result = simplify(result);
  // `x[k]` sorts differently from the fresh symbol it stood in for, so the
  // result is re-evaluated into canonical order.
  crate::evaluator::evaluate_expr_to_expr(&replace_subexpr_simple(
    &result,
    &id_expr(fresh),
    var_expr,
  ))
}

/// Integrate[expr, var] or Integrate[expr, {var, lo, hi}] - Symbolic integration
/// Whether `expr` applies an `InterpolatingFunction` object anywhere.
fn contains_interpolating_function(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      name == "InterpolatingFunction"
        || args.iter().any(contains_interpolating_function)
    }
    Expr::CurriedCall { func, args } => {
      contains_interpolating_function(func)
        || args.iter().any(contains_interpolating_function)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_interpolating_function(left)
        || contains_interpolating_function(right)
    }
    Expr::UnaryOp { operand, .. } => contains_interpolating_function(operand),
    Expr::List(items) => items.iter().any(contains_interpolating_function),
    _ => false,
  }
}

/// `Integrate[f[x], {x, lo, hi}]` for an interpolation `f` of exact data
/// between exact limits inside its domain: the interpolant is a polynomial
/// of the interpolation order between consecutive nodes, so each piece is
/// integrated exactly through the polynomial it agrees with at order + 1
/// equally spaced points — wolframscript gives the exact `3`, not `3.`, for
/// the linear interpolant of `{{0, 0}, {1, 2}, {2, 2}}` over `{x, 0, 2}`.
fn exact_interpolation_integral(
  integrand: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::math_ast::try_eval_to_f64;
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let Expr::CurriedCall { func, args } = integrand else {
    return Ok(None);
  };
  let (Expr::FunctionCall { name, args: fargs }, [Expr::Identifier(v)]) =
    (func.as_ref(), args.as_slice())
  else {
    return Ok(None);
  };
  if name != "InterpolatingFunction" || v != var || fargs.len() != 3 {
    return Ok(None);
  }
  let (Expr::List(rows), Expr::Integer(order)) = (&fargs[1], &fargs[2]) else {
    return Ok(None);
  };
  let exact = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let mut nodes = Vec::with_capacity(rows.len());
  for row in rows {
    let Expr::List(pair) = row else {
      return Ok(None);
    };
    let [x, y] = pair.as_slice() else {
      return Ok(None);
    };
    if !exact(x) || !exact(y) {
      return Ok(None);
    }
    nodes.push(x.clone());
  }
  if !exact(lo) || !exact(hi) || nodes.len() < 2 || *order < 1 {
    return Ok(None);
  }
  // The pieces' polynomial degree, as the interpolant reduces it.
  let degree = (*order).min(nodes.len() as i128 - 1);
  let (Some(lo_f), Some(hi_f)) = (try_eval_to_f64(lo), try_eval_to_f64(hi))
  else {
    return Ok(None);
  };
  let node_f: Vec<f64> = nodes.iter().filter_map(try_eval_to_f64).collect();
  let (first, last) = (node_f[0], node_f[node_f.len() - 1]);
  let (a_f, b_f) = (lo_f.min(hi_f), lo_f.max(hi_f));
  if a_f < first || b_f > last {
    return Ok(None);
  }
  let (a, b) = if lo_f <= hi_f { (lo, hi) } else { (hi, lo) };
  // Breakpoints: a, the nodes strictly inside (a, b), b.
  let mut breaks = vec![a.clone()];
  for (x, xf) in nodes.iter().zip(&node_f) {
    if *xf > a_f && *xf < b_f {
      breaks.push(x.clone());
    }
  }
  breaks.push(b.clone());
  let t = Expr::Identifier("$woxiInterpolationT".to_string());
  let mut pieces = Vec::new();
  for w in breaks.windows(2) {
    let (p, q) = (&w[0], &w[1]);
    let mut points = Vec::new();
    for k in 0..=degree {
      let x = eval(&plus(vec![
        p.clone(),
        times(vec![
          make_rational(k, degree),
          plus(vec![q.clone(), times(vec![Expr::Integer(-1), p.clone()])]),
        ]),
      ]))?;
      let y = eval(&Expr::CurriedCall {
        func: func.clone(),
        args: vec![x.clone()],
      })?;
      if !exact(&y) {
        return Ok(None);
      }
      points.push(Expr::List(vec![x, y].into()));
    }
    let poly = eval(&call(
      "InterpolatingPolynomial",
      vec![Expr::List(points.into()), t.clone()],
    ))?;
    pieces.push(call(
      "Integrate",
      vec![
        poly,
        Expr::List(vec![t.clone(), p.clone(), q.clone()].into()),
      ],
    ));
  }
  let mut total = eval(&plus(pieces))?;
  if lo_f > hi_f {
    total = eval(&times(vec![Expr::Integer(-1), total]))?;
  }
  Ok(exact(&total).then_some(total))
}

/// The antiderivative `f` at the finite bound `bound` of a definite
/// integral whose other bound is `other`. Where substitution gives no finite
/// value (`x Log[x]` at 0 is `0 (-Infinity)`), the one-sided limit from
/// inside the range is used instead.
fn finite_bound_value(
  f: &Expr,
  var: &str,
  bound: &Expr,
  other: &Expr,
) -> Result<Expr, InterpreterError> {
  let sub = crate::syntax::substitute_variable(f, var, bound);
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let quiet = crate::evaluator::evaluate_expr_to_expr(&sub);
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  if let Ok(value) = &quiet
    && is_nonfinite_result(value)
  {
    let order = bound_to_f64(bound)
      .zip(bound_to_f64(other))
      .filter(|(b, o)| b != o);
    let mut limit_args = vec![
      f.clone(),
      call(
        "Rule",
        vec![Expr::Identifier(var.to_string()), bound.clone()],
      ),
    ];
    if let Some((b, o)) = order {
      let direction = if o < b { "FromBelow" } else { "FromAbove" };
      limit_args.push(call(
        "Rule",
        vec![
          Expr::Identifier("Direction".to_string()),
          Expr::String(direction.to_string()),
        ],
      ));
    }
    let snapshot = crate::snapshot_warnings();
    crate::push_quiet();
    let limit =
      crate::evaluator::evaluate_expr_to_expr(&call("Limit", limit_args));
    crate::pop_quiet();
    crate::restore_warnings(snapshot);
    if let Ok(limit) = limit
      && !is_nonfinite_result(&limit)
      && !matches!(&limit, Expr::FunctionCall { name, .. } if name == "Limit")
    {
      return Ok(limit);
    }
  }
  crate::evaluator::evaluate_expr_to_expr(&sub)
}

pub fn integrate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "Integrate expects at least 2 arguments".into(),
    ));
  }

  // A list integrand integrates element-wise (`Integrate[{f, g}, x]` is
  // `{Integrate[f, x], Integrate[g, x]}`), at every nesting depth.
  if let Expr::List(items) = &args[0] {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
      let mut sub = args.to_vec();
      sub[0] = item.clone();
      out.push(crate::evaluator::evaluate_expr_to_expr(
        &Expr::FunctionCall {
          name: "Integrate".to_string(),
          args: sub.into(),
        },
      )?);
    }
    return Ok(Expr::List(out.into()));
  }

  // Separate trailing option rules (`Assumptions -> …`, `GenerateConditions ->
  // …`, etc.) from the integration specs so they are not mistaken for extra
  // integration variables by the multivariate path below. An `Assumptions`
  // option is honored by evaluating the integral under the Assuming mechanism
  // (which sets `$Assumptions`, consulted by the definite-integral and limit
  // paths); any other option is accepted and ignored.
  {
    let mut assumption: Option<Expr> = None;
    let mut had_option = false;
    let mut effective: Vec<Expr> = vec![args[0].clone()];
    for arg in &args[1..] {
      if let Expr::Rule {
        pattern,
        replacement,
      } = arg
      {
        had_option = true;
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Assumptions")
        {
          assumption = Some(replacement.as_ref().clone());
        }
        continue;
      }
      effective.push(arg.clone());
    }
    if had_option {
      let inner = call("Integrate", effective);
      return match assumption {
        Some(cond) => crate::evaluator::assuming_ast(&[cond, inner]),
        None => crate::evaluator::evaluate_expr_to_expr(&inner),
      };
    }
  }

  // Multi-variable integration: Integrate[f, spec1, spec2, ..., specN]
  // = Integrate[Integrate[f, spec2, ..., specN], spec1]
  // i.e., innermost integration variable is listed last
  if args.len() > 2 {
    let mut inner_args = vec![args[0].clone()];
    inner_args.extend_from_slice(&args[2..]);
    let inner = call("Integrate", inner_args);
    let inner_result = crate::evaluator::evaluate_expr_to_expr(&inner)?;
    return integrate_ast(&[inner_result, args[1].clone()]);
  }

  // Check if the second argument is {var, lo, hi} (definite integral)
  if let Expr::List(items) = &args[1]
    && items.len() == 3
  {
    let var_name = match &items[0] {
      Expr::Identifier(name) => name.clone(),
      _ => {
        return Ok(unevaluated("Integrate", args));
      }
    };
    let lo = &items[1];
    let hi = &items[2];

    // An `InterpolatingFunction` has no closed-form antiderivative, so over
    // numeric limits it integrates numerically (as `NIntegrate` would).
    if contains_interpolating_function(&args[0])
      && crate::functions::math_ast::try_eval_to_f64(lo).is_some()
      && crate::functions::math_ast::try_eval_to_f64(hi).is_some()
    {
      if let Some(exact) =
        exact_interpolation_integral(&args[0], &var_name, lo, hi)?
      {
        return Ok(exact);
      }
      return nintegrate_ast(args);
    }

    // Constant integrand with an infinite value: the general result is
    // sign(c)·Infinity whenever the integration interval is non-empty. The
    // antiderivative-then-substitute path fails here because `c·0` on an
    // infinite `c` evaluates to Indeterminate. Handle the signed-Infinity
    // case directly. A non-empty range is any range where lo and hi aren't
    // structurally identical (compared via their printed form).
    if is_constant_wrt(&args[0], &var_name) {
      let lo_ne_hi = expr_to_string(lo) != expr_to_string(hi);
      // -Infinity must be returned through the evaluator so it gets
      // canonicalized to the same form `DirectedInfinity[-1]` / unary-minus
      // that the REPL displays as `-Infinity`.
      let return_neg_infinity = || -> Result<Expr, InterpreterError> {
        crate::evaluator::evaluate_expr_to_expr(&neg1(Expr::Identifier(
          "Infinity".to_string(),
        )))
      };
      match &args[0] {
        Expr::Identifier(s) if s == "Infinity" && lo_ne_hi => {
          return Ok(id_expr("Infinity"));
        }
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "Infinity")
          && lo_ne_hi =>
        {
          return return_neg_infinity();
        }
        Expr::FunctionCall { name, args: da }
          if name == "DirectedInfinity"
            && da.len() == 1
            && matches!(&da[0], Expr::Integer(-1))
            && lo_ne_hi =>
        {
          return return_neg_infinity();
        }
        _ => {}
      }
      // For a finite constant integrand with finite bounds, return
      // (hi - lo) * integrand in factored form rather than expanding through
      // the antiderivative path (which yields `hi*c - lo*c`). Wolfram keeps
      // the (-lo + hi) factor. Skip when either bound is infinite — those
      // are divergent improper integrals and need the antiderivative path's
      // divergence detection.
      let bounds_finite = !is_infinity(lo)
        && !is_negative_infinity(lo)
        && !is_infinity(hi)
        && !is_negative_infinity(hi);
      if bounds_finite {
        let width = minus2(hi.clone(), lo.clone());
        let product = times2(width, args[0].clone());
        return crate::evaluator::evaluate_expr_to_expr(&product);
      }
    }

    // Try known definite integrals first
    if let Some(result) = try_definite_integral(&args[0], &var_name, lo, hi) {
      return Ok(result);
    }

    // ∫_lo^hi Sqrt[a + b*x^2] dx for a monic quadratic radicand (b = ±1,
    // positive constant a): use the continuous ArcSin/ArcSinh antiderivative
    // so the closed form is exact (e.g. the semicircle area Pi/2).
    if let Some(result) =
      try_definite_sqrt_quadratic(&args[0], &var_name, lo, hi)
    {
      return Ok(result);
    }

    // Fall back: compute indefinite integral and evaluate at bounds
    // An enclosing integral keeps the radicands noted so far, plus these.
    let outer = BRANCH_RADICANDS.with(|r| std::mem::take(&mut *r.borrow_mut()));
    let antideriv = integrate(&args[0], &var_name);
    let radicands = BRANCH_RADICANDS.with(|r| {
      let mut r = r.borrow_mut();
      let inner = std::mem::replace(&mut *r, outer);
      r.extend(inner.iter().cloned());
      inner
    });
    if antideriv.is_some()
      && radicands
        .iter()
        .any(|q| radicand_vanishes_inside(q, &var_name, lo, hi))
    {
      if let Some(result) =
        integrate_across_branch_points(&args[0], &var_name, lo, hi, &radicands)?
      {
        return Ok(result);
      }
      return Ok(unevaluated("Integrate", args));
    }
    if let Some(antideriv) = antideriv {
      let antideriv = simplify(antideriv);
      let antideriv = crate::evaluator::evaluate_expr_to_expr(&antideriv)
        .unwrap_or(antideriv);
      if antiderivative_is_contradicted(&args[0], &antideriv, &var_name) {
        return Ok(unevaluated("Integrate", args));
      }
      // A pole or a jump of the antiderivative inside the range: the
      // integral diverges, or F(hi) - F(lo) misses the jumps.
      use crate::functions::integrate_singular::{
        SingularCheck, check_singular_points, emit_idiv,
      };
      let jumps =
        match check_singular_points(&args[0], &antideriv, &var_name, lo, hi) {
          SingularCheck::Continuous => None,
          SingularCheck::Jumps(j) => Some(j),
          SingularCheck::Divergent => {
            emit_idiv(&args[0], lo, hi);
            return Ok(unevaluated("Integrate", args));
          }
          SingularCheck::Unknown => {
            return Ok(unevaluated("Integrate", args));
          }
        };
      // F(hi) - F(lo)
      // When a boundary is ±Infinity, use Limit instead of direct substitution
      // to correctly handle indeterminate forms like 0 * Infinity.
      let at_hi = if is_infinity(hi) || is_negative_infinity(hi) {
        let limit_expr = call(
          "Limit",
          vec![
            antideriv.clone(),
            call("Rule", vec![Expr::Identifier(var_name.clone()), hi.clone()]),
          ],
        );
        crate::evaluator::evaluate_expr_to_expr(&limit_expr)?
      } else if let Some(v) =
        branch_point_value(&antideriv, &var_name, hi, lo, &radicands)
      {
        v
      } else {
        finite_bound_value(&antideriv, &var_name, hi, lo)?
      };
      let at_lo = if is_infinity(lo) || is_negative_infinity(lo) {
        let limit_expr = call(
          "Limit",
          vec![
            antideriv.clone(),
            call("Rule", vec![Expr::Identifier(var_name.clone()), lo.clone()]),
          ],
        );
        crate::evaluator::evaluate_expr_to_expr(&limit_expr)?
      } else if let Some(v) =
        branch_point_value(&antideriv, &var_name, lo, hi, &radicands)
      {
        v
      } else {
        finite_bound_value(&antideriv, &var_name, lo, hi)?
      };
      // Apply Horner form to polynomial factors in products,
      // matching Wolfram's canonical output for definite integrals.
      let at_hi = hornerize_product_polys(at_hi);
      let at_lo = hornerize_product_polys(at_lo);
      let mut result = simplify(minus2(at_hi, at_lo));
      if let Some(jumps) = jumps {
        result = crate::evaluator::evaluate_function_call_ast(
          "Simplify",
          &[call("Plus", vec![result, jumps])],
        )?;
      }
      // Resolve boundary terms like `0^(1 + n)` using any active assumptions
      // (e.g. from an enclosing `Assuming[n > 0, …]` / the `Assumptions` option):
      // `0^k -> 0` when `k` is provably positive. A no-op when no assumptions
      // are active. Matches wolframscript's Integrate[x^n, {x, 0, 1}] under
      // `n > 0` giving `1/(1 + n)` rather than leaving the `0^(1+n)` term.
      let result =
        crate::functions::polynomial_ast::apply_active_assumptions(&result);
      let result =
        crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result);
      // Divergent improper integral: if at least one bound is infinite and
      // the evaluated difference is non-finite (±Infinity, ComplexInfinity,
      // Indeterminate), treat the integral as divergent and return it
      // unevaluated — matching wolframscript's Integrate::idiv behavior.
      let has_infinite_bound = is_infinity(lo)
        || is_negative_infinity(lo)
        || is_infinity(hi)
        || is_negative_infinity(hi);
      if has_infinite_bound && is_nonfinite_result(&result) {
        emit_idiv(&args[0], lo, hi);
        return Ok(unevaluated("Integrate", args));
      }
      return Ok(result);
    }

    // Return unevaluated
    return Ok(unevaluated("Integrate", args));
  }

  // Indefinite integral: Integrate[expr, var]
  let var_name = match &args[1] {
    Expr::Identifier(name) => name.clone(),
    _ => {
      return Ok(unevaluated("Integrate", args));
    }
  };

  // SeriesData integrand: integrate the truncated power series term-by-term
  // when the integration variable is the series variable. For a term
  //   c_k (x - x0)^((nmin+k)/den),
  // the antiderivative is
  //   c_k den/(nmin+k+den) (x - x0)^((nmin+k+den)/den),
  // so nmin and nmax each rise by `den` and each coefficient is scaled by
  // `den/(nmin+k+den)`. (The constant of integration is dropped, matching
  // wolframscript.) A term with exponent -1 would integrate to a logarithm,
  // which has no power-series form, so that case is left unevaluated.
  if let Expr::FunctionCall { name, args: sd } = &args[0]
    && name == "SeriesData"
    && sd.len() == 6
    && matches!(&sd[0], Expr::Identifier(v) if *v == var_name)
    && let (
      Expr::List(coeffs),
      Expr::Integer(nmin),
      Expr::Integer(nmax),
      Expr::Integer(den),
    ) = (&sd[2], &sd[3], &sd[4], &sd[5])
  {
    let (nmin, nmax, den) = (*nmin, *nmax, *den);
    // A term with exponent -1 integrates to a logarithm — but only if its
    // coefficient is actually non-zero (a zero coefficient there is harmless).
    let has_log = coeffs.iter().enumerate().any(|(k, c)| {
      nmin + k as i128 + den == 0 && !matches!(c, Expr::Integer(0))
    });
    // A malformed series (e.g. from `Series[Sqrt[x], …]`, which Woxi cannot
    // yet expand) carries non-finite coefficients; don't integrate those.
    let finite_coeffs = coeffs.iter().all(|c| {
      !matches!(c,
        Expr::Identifier(s)
          if s == "ComplexInfinity" || s == "Infinity" || s == "Indeterminate")
        && !matches!(c, Expr::FunctionCall { name, .. } if name == "DirectedInfinity")
    });
    if den > 0 && !has_log && finite_coeffs {
      let mut new_coeffs: Vec<Expr> = Vec::with_capacity(coeffs.len());
      for (k, c) in coeffs.iter().enumerate() {
        let exp_denom = nmin + k as i128 + den;
        // exp_denom == 0 is the -1-power slot; `has_log` already guaranteed
        // its coefficient is zero, so the integrated coefficient is just 0
        // (and `Rational[den, 0]` must be avoided).
        if exp_denom == 0 {
          new_coeffs.push(Expr::Integer(0));
          continue;
        }
        let factor = call(
          "Rational",
          vec![Expr::Integer(den), Expr::Integer(exp_denom)],
        );
        let term = crate::functions::math_ast::times_ast(&[factor, c.clone()])
          .unwrap_or(Expr::Integer(0));
        new_coeffs.push(simplify(term));
      }
      let data = vec![
        sd[0].clone(),
        sd[1].clone(),
        Expr::List(new_coeffs.into()),
        Expr::Integer(nmin + den),
        Expr::Integer(nmax + den),
        Expr::Integer(den),
      ];
      let result = call("SeriesData", data);
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
  }

  // A constant multiple of a sum is integrated term by term with the
  // constant distributed, as wolframscript does: `∫ 2 (x + Sin[x]) dx` is
  // `x^2 - 2*Cos[x]`, `∫ (3 Sin[x] - Cos[x])/10 dx` is
  // `(-3*Cos[x])/10 - Sin[x]/10` (also inside a sum of terms).
  let integrand = match &args[0] {
    Expr::FunctionCall { name, args: terms } if name == "Plus" => {
      let mut changed = false;
      let terms: Vec<Expr> = terms
        .iter()
        .map(|t| match distribute_constant_over_sum(t, &var_name) {
          Some(d) => {
            changed = true;
            d
          }
          None => t.clone(),
        })
        .collect();
      if changed {
        crate::evaluator::evaluate_expr_to_expr(&plus(terms))
          .unwrap_or_else(|_| args[0].clone())
      } else {
        args[0].clone()
      }
    }
    other => distribute_constant_over_sum(other, &var_name)
      .unwrap_or_else(|| other.clone()),
  };
  // Integrate the expression; a product of a sum (`Sin[x] (Cos[x] + Sin[x])`)
  // that no rule matches directly is retried with the integrand distributed
  // into a sum of terms.
  let integral = integrate(&integrand, &var_name).or_else(|| {
    let expanded = crate::evaluator::evaluate_function_call_ast(
      "Expand",
      std::slice::from_ref(&args[0]),
    )
    .ok()?;
    if crate::syntax::expr_to_string(&expanded)
      == crate::syntax::expr_to_string(&args[0])
    {
      return None;
    }
    integrate(&expanded, &var_name)
  });
  // Last resorts that re-enter `Integrate` on a rewritten integrand, so
  // their result is already in its final, evaluated form.
  if integral.is_none()
    && let Some(result) = try_integrate_by_apart(&args[0], &var_name)
      .or_else(|| try_integrate_exp_substitution(&args[0], &var_name))
      .or_else(|| try_integrate_multiple_angle_trig(&args[0], &var_name))
  {
    return Ok(result);
  }
  match integral {
    Some(result) => {
      let simplified = simplify(result);
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&simplified)
        .unwrap_or(simplified);
      let evaluated = factor_exponential_antiderivative(&evaluated, &var_name)
        .unwrap_or(evaluated);
      let primitive = factor_logarithmic_antiderivative(&evaluated, &var_name)
        .unwrap_or(evaluated);
      if antiderivative_is_contradicted(&args[0], &primitive, &var_name) {
        return Ok(unevaluated("Integrate", args));
      }
      Ok(primitive)
    }
    None => Ok(unevaluated("Integrate", args)),
  }
}

/// Whether a numeric spot check proves `primitive` is not an antiderivative
/// of `integrand`: `D[primitive, var] - integrand` is clearly non-zero at
/// every sample point where both sides evaluate to finite numbers, with
/// `var` and every other free (lower-case) symbol set to fixed non-special
/// values. A point where either side is not a finite number (a pole, an
/// unknown function, a held `Integrate`) proves nothing, so an inconclusive
/// check keeps the result. It guards against a rule that silently returns a
/// wrong closed form — a `0`, or a partial-fraction sum missing a term —
/// which `Integrate` must leave unevaluated instead.
fn antiderivative_is_contradicted(
  integrand: &Expr,
  primitive: &Expr,
  var: &str,
) -> bool {
  let mut symbols: Vec<String> = Vec::new();
  for e in [integrand, primitive] {
    rewrite_subexprs(e, &mut |sub| {
      if let Expr::Identifier(name) = sub
        && name != var
        && name.chars().next().is_some_and(char::is_lowercase)
        && !symbols.contains(name)
      {
        symbols.push(name.clone());
      }
      Some(None)
    });
  }
  let Ok(derivative) = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call(
      "D",
      vec![primitive.clone(), id_expr(var)],
    ))
  }) else {
    return false;
  };
  let residual = minus2(derivative, integrand.clone());
  // Non-special sample values, distinct per symbol and per point.
  let points: [&[f64]; 2] = [
    &[0.3719, 0.6143, 1.2387, 0.8521, 1.4733],
    &[0.8263, 1.3177, 0.5491, 1.1069, 0.7357],
  ];
  let mut decided = 0;
  for values in points {
    let bindings: Vec<(&str, f64)> = std::iter::once(var)
      .chain(symbols.iter().map(String::as_str))
      .enumerate()
      .map(|(i, name)| (name, values[i % values.len()] + i as f64 / 7.0))
      .collect();
    let bind = |e: &Expr| {
      rewrite_subexprs(e, &mut |sub| match sub {
        Expr::Identifier(name) => Some(
          bindings
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| Expr::Real(*v)),
        ),
        _ => Some(None),
      })
    };
    let magnitude = |e: Expr| -> Option<f64> {
      let value = crate::quietly(|| {
        crate::evaluator::evaluate_expr_to_expr(&call1("Abs", call1("N", e)))
      })
      .ok()?;
      crate::functions::math_ast::try_eval_to_f64(&value)
        .filter(|v| v.is_finite())
    };
    let (Some(r), Some(f)) = (
      bind(&residual).and_then(magnitude),
      bind(integrand).and_then(magnitude),
    ) else {
      continue;
    };
    if r <= 1e-6 * (1.0 + f) {
      return false;
    }
    decided += 1;
  }
  decided > 0
}

/// `c*(t1 + t2 + …)` with every factor but the sum free of `var` and the
/// sum not a polynomial in `var`, as the evaluated sum `c*t1 + c*t2 + …`.
/// `None` for any other shape.
fn distribute_constant_over_sum(expr: &Expr, var: &str) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Times" {
    return None;
  }
  let is_sum =
    |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Plus");
  let (sums, consts): (Vec<&Expr>, Vec<&Expr>) =
    args.iter().partition(|f| is_sum(f));
  let [sum] = sums.as_slice() else {
    return None;
  };
  if consts.is_empty() || consts.iter().any(|c| expr_depends_on_var(c, var)) {
    return None;
  }
  let Expr::FunctionCall { args: terms, .. } = sum else {
    return None;
  };
  // A polynomial keeps the constant outside: `∫ (x + x^2)/2 dx` is
  // `(x^2/2 + x^3/3)/2`.
  if matches!(
    crate::evaluator::evaluate_function_call_ast(
      "PolynomialQ",
      &[(*sum).clone(), Expr::Identifier(var.to_string())],
    ),
    Ok(Expr::Identifier(ref s)) if s == "True"
  ) {
    return None;
  }
  let distributed = Expr::FunctionCall {
    name: "Plus".to_string(),
    args: terms
      .iter()
      .map(|t| {
        let mut fs: Vec<Expr> = consts.iter().map(|c| (*c).clone()).collect();
        fs.push(t.clone());
        times(fs)
      })
      .collect::<Vec<_>>()
      .into(),
  };
  crate::evaluator::evaluate_expr_to_expr(&distributed).ok()
}

/// A sum of antiderivative terms that all carry the same exponential of the
/// variable is factored, as wolframscript writes it:
/// `∫ E^x (Cos[x] + Sin[x]) dx` is `E^x*Sin[x]`, `∫ E^x (Cos[x] + 2 Sin[x])
/// dx` is `-1/2*(E^x*(Cos[x] - 3*Sin[x]))`. `None` when the terms do not
/// share one.
fn factor_exponential_antiderivative(expr: &Expr, var: &str) -> Option<Expr> {
  let Expr::FunctionCall { name, args: terms } = expr else {
    return None;
  };
  if name != "Plus" || terms.len() < 2 {
    return None;
  }
  let exponentials = |t: &Expr| -> Vec<String> {
    let factors = match t {
      Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
      other => vec![other.clone()],
    };
    factors
      .iter()
      .filter(|f| {
        let (base, exp) = match f {
          Expr::FunctionCall { name, args }
            if name == "Power" && args.len() == 2 =>
          {
            (&args[0], &args[1])
          }
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } => (left.as_ref(), right.as_ref()),
          _ => return false,
        };
        (matches!(base, Expr::Constant(c) if c == "E")
          || matches!(base, Expr::Identifier(c) if c == "E"))
          && !is_constant_wrt(exp, var)
      })
      .map(expr_to_string)
      .collect()
  };
  let first = exponentials(&terms[0]);
  let shared: Vec<String> = first
    .into_iter()
    .filter(|e| terms.iter().all(|t| exponentials(t).contains(e)))
    .collect();
  if shared.is_empty() {
    return None;
  }
  let factored =
    crate::functions::polynomial_ast::factor_ast(std::slice::from_ref(expr))
      .ok()?;
  let shown = expr_to_string(&factored);
  (shown != expr_to_string(expr) && shared.iter().all(|e| shown.contains(e)))
    .then_some(factored)
}

/// An antiderivative of `x^n Log[x]^m` comes out of integration by parts as a
/// sum sharing a power of the variable, and wolframscript writes that power
/// (and the common denominator) out front: `∫ x Log[x] dx` is
/// `(x^2 (-1 + 2 Log[x]))/4`, not `-x^2/4 + x^2 Log[x]/2`. Returns None when
/// the terms share nothing to pull out or none of them carries a logarithm.
fn factor_logarithmic_antiderivative(expr: &Expr, var: &str) -> Option<Expr> {
  fn flatten_plus(expr: &Expr, out: &mut Vec<Expr>) {
    match expr {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        for a in args {
          flatten_plus(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        flatten_plus(left, out);
        flatten_plus(right, out);
      }
      other => out.push(other.clone()),
    }
  }
  fn contains_log(expr: &Expr) -> bool {
    match expr {
      Expr::FunctionCall { name, .. } if name == "Log" => true,
      Expr::FunctionCall { args, .. } => args.iter().any(contains_log),
      Expr::BinaryOp { left, right, .. } => {
        contains_log(left) || contains_log(right)
      }
      Expr::UnaryOp { operand, .. } => contains_log(operand),
      _ => false,
    }
  }
  /// The factors of a product, however it is written.
  fn factors(expr: &Expr, out: &mut Vec<Expr>) {
    match expr {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          factors(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        factors(left, out);
        factors(right, out);
      }
      other => out.push(other.clone()),
    }
  }

  let mut terms = Vec::new();
  flatten_plus(expr, &mut terms);
  if terms.len() < 2 || !terms.iter().any(contains_log) {
    return None;
  }
  // Each term as (numerator, denominator, power of var, remaining factors).
  let mut split: Vec<(i128, i128, i128, Vec<Expr>)> =
    Vec::with_capacity(terms.len());
  for term in &terms {
    let mut parts = Vec::new();
    factors(term, &mut parts);
    let (mut num, mut den, mut power) = (1i128, 1i128, 0i128);
    let mut rest: Vec<Expr> = Vec::new();
    for part in parts {
      if let Some((n, d)) = crate::functions::math_ast::expr_to_rational(&part)
      {
        num *= n;
        den *= d;
        continue;
      }
      match &part {
        Expr::Identifier(name) if name == var => power += 1,
        Expr::FunctionCall { name, args }
          if name == "Power"
            && args.len() == 2
            && matches!(&args[0], Expr::Identifier(v) if v == var) =>
        {
          match &args[1] {
            Expr::Integer(k) => power += k,
            _ => return None,
          }
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } if matches!(left.as_ref(), Expr::Identifier(v) if v == var) => {
          match right.as_ref() {
            Expr::Integer(k) => power += k,
            _ => return None,
          }
        }
        _ => rest.push(part),
      }
    }
    if power < 1 || den == 0 {
      return None;
    }
    split.push((num, den, power, rest));
  }
  let common_power = split.iter().map(|(_, _, p, _)| *p).min()?;
  // Every term has to carry the same power for the factored form to be the
  // one wolframscript writes.
  if split.iter().any(|(_, _, p, _)| *p != common_power) {
    return None;
  }
  let denominator = split
    .iter()
    .fold(1i128, |acc, (_, d, _, _)| acc / gcd_i128(acc, *d) * d);
  if denominator == 1 {
    return None;
  }
  let mut inner: Vec<Expr> = Vec::with_capacity(split.len());
  for (num, den, _, rest) in &split {
    let scaled = num * (denominator / den);
    let mut term_factors: Vec<Expr> = Vec::new();
    if scaled != 1 || rest.is_empty() {
      term_factors.push(Expr::Integer(scaled));
    }
    term_factors.extend(rest.iter().cloned());
    inner.push(if term_factors.len() == 1 {
      term_factors.remove(0)
    } else {
      times(term_factors)
    });
  }
  let power_expr = if common_power == 1 {
    id_expr(var)
  } else {
    pow(id_expr(var), Expr::Integer(common_power))
  };
  let frac = call(
    "Rational",
    vec![Expr::Integer(1), Expr::Integer(denominator)],
  );
  let product = times(vec![frac, power_expr, plus(inner)]);
  crate::evaluator::evaluate_expr_to_expr(&product).ok()
}

/// Apply Horner form to polynomial factors within product expressions.
/// E.g., Times[E^a, 2 - 2a + a^2] → Times[E^a, 2 + (-2+a)*a]
/// This matches Wolfram's canonical output for definite integral results.
fn hornerize_product_polys(expr: Expr) -> Expr {
  match &expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let new_args: Vec<Expr> = args.iter().map(try_horner_if_poly).collect();
      times(new_args)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => times2(try_horner_if_poly(left), try_horner_if_poly(right)),
    _ => expr,
  }
}

/// If the expression is a polynomial of degree >= 2 in a single variable,
/// convert it to Horner form.
fn try_horner_if_poly(expr: &Expr) -> Expr {
  // Check if the expression is an additive (Plus) expression — only
  // those can be polynomials of degree >= 2 that benefit from Horner form.
  let is_plus = matches!(expr,
    Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        ..
      }
    );
  if !is_plus {
    return expr.clone();
  }
  // Try to apply HornerForm; it will auto-detect variables and
  // return the expression unchanged if it's not a polynomial of degree >= 2.
  match crate::functions::polynomial_ast::horner::horner_form_ast(
    std::slice::from_ref(expr),
  ) {
    Ok(ref h) if expr_to_string(h) != expr_to_string(expr) => h.clone(),
    _ => expr.clone(),
  }
}

/// Check if an expression represents Infinity
pub(crate) fn is_infinity(expr: &Expr) -> bool {
  matches!(expr, Expr::Identifier(name) if name == "Infinity")
}

/// Check if an expression represents a non-finite value — ±Infinity,
/// ComplexInfinity, DirectedInfinity[...], or Indeterminate.
pub(crate) fn is_nonfinite_result(expr: &Expr) -> bool {
  if is_infinity(expr) || is_negative_infinity(expr) {
    return true;
  }
  matches!(expr, Expr::Identifier(name)
    if name == "ComplexInfinity" || name == "Indeterminate")
    || matches!(expr, Expr::FunctionCall { name, .. }
      if name == "DirectedInfinity")
}

/// Check if an expression represents -Infinity (via UnaryOp::Minus or Times[-1, Infinity])
pub(crate) fn is_negative_infinity(expr: &Expr) -> bool {
  match expr {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_infinity(operand),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      (matches!(left.as_ref(), Expr::Integer(-1)) && is_infinity(right))
        || (matches!(right.as_ref(), Expr::Integer(-1)) && is_infinity(left))
    }
    Expr::Integer(n) if *n < 0 => false, // negative number, not -Infinity
    _ => false,
  }
}

/// Numeric value of an integration bound, mapping ±Infinity to ±f64::INFINITY.
fn bound_to_f64(e: &Expr) -> Option<f64> {
  if is_infinity(e) {
    return Some(f64::INFINITY);
  }
  if is_negative_infinity(e) {
    return Some(f64::NEG_INFINITY);
  }
  crate::functions::math_ast::try_eval_to_f64(e)
}

/// Evaluate `∫ g(x) DiracDelta[c x + d] dx` over `(lo, hi)` via the sifting
/// property. Requires the delta argument to be linear in `var` with a constant
/// nonzero coefficient. Handles a root strictly inside (→ `g(x0)/|c|`), outside
/// (→ `0`), on a boundary (→ `g(x0)/|c| * HeavisideTheta[0]`), and a symbolic
/// root over the whole real line (→ `ConditionalExpression[g(x0)/|c|, x0 ∈
/// Reals]`). Symbolic roots with finite bounds are left unevaluated.
fn try_dirac_delta_integral(
  integrand: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let at = |e: &Expr, v: Expr| crate::syntax::substitute_variable(e, var, &v);

  // Split the integrand into the (single) DiracDelta factor and the rest.
  let factors = flatten_times_factors(integrand);
  let mut delta_arg: Option<Expr> = None;
  let mut others: Vec<Expr> = Vec::new();
  for f in &factors {
    if let Expr::FunctionCall { name, args } = f
      && name == "DiracDelta"
      && args.len() == 1
    {
      if delta_arg.is_some() {
        return None; // more than one DiracDelta — not handled
      }
      delta_arg = Some(args[0].clone());
      continue;
    }
    others.push(f.clone());
  }
  let arg = delta_arg?;

  // The argument must be linear in var: d = arg(0), c = arg(1) - arg(0).
  let d = eval(at(&arg, Expr::Integer(0)))?;
  let c_plus_d = eval(at(&arg, Expr::Integer(1)))?;
  let c = eval(call("Subtract", vec![c_plus_d, d.clone()]))?;
  // c must be a constant, nonzero number.
  let c_f = crate::functions::math_ast::try_eval_to_f64(&c)?;
  if c_f == 0.0 {
    return None;
  }
  // Confirm linearity: arg(2) - (2 c + d) must vanish.
  let arg_at_2 = eval(at(&arg, Expr::Integer(2)))?;
  let linearity_residual = eval(call(
    "Subtract",
    vec![
      arg_at_2,
      plus(vec![times(vec![Expr::Integer(2), c.clone()]), d.clone()]),
    ],
  ))?;
  if !matches!(linearity_residual, Expr::Integer(0)) {
    return None; // nonlinear delta argument
  }

  // Root x0 = -d / c.
  let root = eval(div(neg(d), c.clone()))?;
  // g(x): the product of the non-delta factors.
  let g = if others.is_empty() {
    Expr::Integer(1)
  } else {
    times(others)
  };
  // Sifted value g(x0)/|c|. Defined symbolically so it also works when the
  // root is symbolic.
  let g_at_root = eval(at(&g, root.clone()))?;
  let sifted = eval(div(g_at_root, call1("Abs", c)))?;

  match crate::functions::math_ast::try_eval_to_f64(&root) {
    // Numeric root: position it relative to the (numeric) bounds.
    Some(root_f) => {
      let lo_f = bound_to_f64(lo)?;
      let hi_f = bound_to_f64(hi)?;
      if root_f > lo_f && root_f < hi_f {
        // Strictly inside the interval.
        Some(sifted)
      } else if root_f < lo_f || root_f > hi_f {
        // Strictly outside: the delta never fires.
        Some(Expr::Integer(0))
      } else {
        // Root exactly on a boundary: g(x0)/|c| * HeavisideTheta[0].
        eval(times(vec![
          sifted,
          call1("HeavisideTheta", Expr::Integer(0)),
        ]))
      }
    }
    // Symbolic root over the whole real line: the delta always fires for a
    // real root → ConditionalExpression[g(x0)/|c|, x0 ∈ Reals].
    None if is_negative_infinity(lo) && is_infinity(hi) => Some(call(
      "ConditionalExpression",
      vec![sifted, call("Element", vec![root, id_expr("Reals")])],
    )),
    // Symbolic root with finite bounds: position is undetermined — leave it
    // unevaluated (Wolfram returns a Piecewise/HeavisideTheta form).
    None => None,
  }
}

/// Try to evaluate a definite integral using known closed-form results
fn try_definite_integral(
  integrand: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  // A `Piecewise`/`If` switching in `var` (any default, overlapping cases,
  // `If`, products and nests of them) over numeric bounds: split at the
  // switching points and integrate the branch active on each sub-interval.
  // The antiderivative path would subtract a discontinuous piecewise
  // antiderivative and get the wrong value.
  if let Some(result) =
    try_split_piecewise_definite_integral(integrand, var, lo, hi)
  {
    return Some(result);
  }
  // Otherwise (symbolic bounds, conditions like `Abs[x] < 1`) integrate each
  // zero-default piece over the sub-interval where its condition holds.
  if let Some(result) = try_piecewise_definite_integral(integrand, var, lo, hi)
  {
    return Some(result);
  }

  // Definite integral of Abs of a linear argument. The continuous antiderivative
  // of |u| for u = a*var + b (a a non-zero constant) is u*Abs[u]/(2 a), so
  //   ∫_lo^hi |u| dvar = F(hi) - F(lo).
  // Restricted to finite numeric bounds; symbolic bounds return a conditional in
  // wolframscript, which is out of scope here.
  if let Expr::FunctionCall { name, args } = integrand
    && name == "Abs"
    && args.len() == 1
    && is_finite_real_number(lo)
    && is_finite_real_number(hi)
    && let Ok(slope) = differentiate(&args[0], var)
  {
    let slope = crate::evaluator::evaluate_expr_to_expr(&simplify(slope))
      .unwrap_or(Expr::Integer(0));
    let slope_is_zero = matches!(&slope, Expr::Integer(0))
      || matches!(&slope, Expr::Real(f) if *f == 0.0);
    if !contains_var(&slope, var) && !slope_is_zero {
      let u = args[0].clone();
      let abs_u = call1("Abs", u.clone());
      // u * Abs[u] / (2 a)
      let antideriv = div2(times2(u, abs_u), times2(Expr::Integer(2), slope));
      let at_hi = crate::syntax::substitute_variable(&antideriv, var, hi);
      let at_lo = crate::syntax::substitute_variable(&antideriv, var, lo);
      let at_hi = crate::evaluator::evaluate_expr_to_expr(&at_hi).ok()?;
      let at_lo = crate::evaluator::evaluate_expr_to_expr(&at_lo).ok()?;
      let result = minus2(at_hi, at_lo);
      return Some(
        crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result),
      );
    }
  }

  // DiracDelta sifting property:
  //   ∫_lo^hi g(x) DiracDelta[c x + d] dx = g(x0)/|c|  when lo < x0 < hi,
  // 0 when x0 is strictly outside [lo, hi], g(x0)/|c| * HeavisideTheta[0] when
  // x0 lands on a boundary, and ConditionalExpression[g(x0)/|c|, x0 ∈ Reals]
  // for a symbolic root over (-∞, ∞), where x0 = -d/c is the root of the
  // (linear) delta argument.
  if let Some(result) = try_dirac_delta_integral(integrand, var, lo, hi) {
    return Some(result);
  }

  // Bose integral: ∫_0^∞ c x^(s-1)/(a E^x - 1) dx = c Gamma[s] PolyLog[s, 1/a]
  if matches!(lo, Expr::Integer(0))
    && is_infinity(hi)
    && let Some(result) = try_bose_integral(integrand, var)
  {
    return Some(result);
  }

  // Gaussian integral: ∫_{-∞}^{∞} E^(-a*x^2) dx = Sqrt[Pi/a]
  if is_negative_infinity(lo)
    && is_infinity(hi)
    && let Some(coeff) = match_gaussian(integrand, var)
  {
    let result = match coeff {
      Expr::Integer(1) => make_sqrt(const_expr("Pi")),
      _ => make_sqrt(div2(const_expr("Pi"), coeff)),
    };
    // Re-evaluate so e.g. `Sqrt[Pi/(1/4)]` collapses to `2*Sqrt[Pi]`.
    return Some(
      crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result),
    );
  }

  // Gaussian moment: ∫ c * x^n * E^(-a*x^2) dx over (-∞,∞) or (0,∞).
  {
    let full_range = is_negative_infinity(lo) && is_infinity(hi);
    let half_range = matches!(lo, Expr::Integer(0)) && is_infinity(hi);
    if (full_range || half_range)
      && let Some((n, coeff, consts)) = match_gaussian_moment(integrand, var)
    {
      let result = gaussian_moment_result(n, &coeff, &consts, full_range);
      return Some(
        crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result),
      );
    }
  }

  // Half-Gaussian: ∫_0^{∞} E^(-a*x^2) dx = Sqrt[Pi/a]/2
  if matches!(lo, Expr::Integer(0))
    && is_infinity(hi)
    && let Some(coeff) = match_gaussian(integrand, var)
  {
    let sqrt_part = match coeff {
      Expr::Integer(1) => make_sqrt(const_expr("Pi")),
      _ => make_sqrt(div2(const_expr("Pi"), coeff)),
    };
    let result = div2(sqrt_part, Expr::Integer(2));
    return Some(
      crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result),
    );
  }

  // Fresnel C/S: ∫_0^z Cos[Pi var^2 / 2] d var = FresnelC[z]
  //              ∫_0^z Sin[Pi var^2 / 2] d var = FresnelS[z]
  if matches!(lo, Expr::Integer(0))
    && let Expr::FunctionCall { name, args } = integrand
    && (name == "Cos" || name == "Sin")
    && args.len() == 1
    && is_pi_x_squared_over_two(&args[0], var)
  {
    let head = if name == "Cos" {
      "FresnelC"
    } else {
      "FresnelS"
    };
    return Some(call1(head, hi.clone()));
  }

  // Bessel integral representation:
  //   ∫_0^Pi Cos[n · Sin[var]] d var = Pi · BesselJ[0, n]
  // for any `n` independent of `var`.
  if matches!(lo, Expr::Integer(0))
    && is_pi(hi)
    && let Expr::FunctionCall {
      name: cos_name,
      args: cos_args,
    } = integrand
    && cos_name == "Cos"
    && cos_args.len() == 1
    && let Some(n) = extract_coefficient_of_sin_var(&cos_args[0], var)
    && !expr_depends_on_var(&n, var)
  {
    let bessel = call("BesselJ", vec![Expr::Integer(0), n]);
    return Some(times2(const_expr("Pi"), bessel));
  }

  // Euler's log-trig integrals:
  //   ∫_0^{Pi/2} Log[Sin[x]] dx = ∫_0^{Pi/2} Log[Cos[x]] dx = -(Pi·Log[2])/2
  //   ∫_0^{Pi/2} Log[Tan[x]] dx = ∫_0^{Pi/2} Log[Cot[x]] dx = 0
  //   ∫_0^{Pi}   Log[Sin[x]] dx = -Pi·Log[2]
  if matches!(lo, Expr::Integer(0))
    && let Expr::FunctionCall {
      name: log_name,
      args: log_args,
    } = integrand
    && log_name == "Log"
    && log_args.len() == 1
    && let Expr::FunctionCall {
      name: trig_name,
      args: trig_args,
    } = &log_args[0]
    && trig_args.len() == 1
    && matches!(&trig_args[0], Expr::Identifier(n) if n == var)
  {
    let pi_log2 = times(vec![const_expr("Pi"), call1("Log", Expr::Integer(2))]);
    if is_pi_over_two(hi) {
      match trig_name.as_str() {
        "Sin" | "Cos" => {
          let result = times(vec![
            call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
            pi_log2,
          ]);
          return Some(
            crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result),
          );
        }
        // The Tan/Cot integrands are antisymmetric about Pi/4 (Tan and Cot
        // swap under x -> Pi/2 - x), so the two halves cancel exactly.
        "Tan" | "Cot" => return Some(Expr::Integer(0)),
        _ => {}
      }
    } else if is_pi(hi) && trig_name == "Sin" {
      let result = neg(pi_log2);
      return Some(
        crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result),
      );
    }
  }

  // Linearity in constant factors: ∫ c·f(x) dx = c·∫ f(x) dx for any factor
  // c independent of the integration variable. Recursing on the var-dependent
  // part lets every known-integral rule above compose with constant
  // multiples. Runs last so rules with their own coefficient handling (e.g.
  // DiracDelta sifting, Gaussian moments) keep their specialized results.
  {
    let (negated, base) = match integrand {
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => (true, operand.as_ref()),
      _ => (false, integrand),
    };
    let factors = flatten_times_factors(base);
    if negated || factors.len() > 1 {
      let (mut consts, dependent): (Vec<Expr>, Vec<Expr>) = factors
        .into_iter()
        .partition(|f| !expr_depends_on_var(f, var));
      if negated {
        consts.push(Expr::Integer(-1));
      }
      if !consts.is_empty() && !dependent.is_empty() {
        let rest = if dependent.len() == 1 {
          dependent.into_iter().next().unwrap()
        } else {
          times(dependent)
        };
        if let Some(inner) = try_definite_integral(&rest, var, lo, hi) {
          consts.push(inner);
          let product = times(consts);
          return Some(
            crate::evaluator::evaluate_expr_to_expr(&product)
              .unwrap_or(product),
          );
        }
      }
    }
  }

  None
}

/// Match the constant `Pi/2` in either its parsed (`Pi/2` division) or
/// evaluated (`Times[Rational[1, 2], Pi]`) form.
fn is_pi_over_two(e: &Expr) -> bool {
  let is_half = |e: &Expr| {
    matches!(
      e,
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2
           && matches!(&args[0], Expr::Integer(1))
           && matches!(&args[1], Expr::Integer(2))
    )
  };
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => is_pi(left) && matches!(right.as_ref(), Expr::Integer(2)),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      (is_half(&args[0]) && is_pi(&args[1]))
        || (is_pi(&args[0]) && is_half(&args[1]))
    }
    _ => false,
  }
}

fn is_pi(e: &Expr) -> bool {
  matches!(e, Expr::Constant(c) if c == "Pi")
}

/// Match `Sin[var]` (coefficient 1) or `n * Sin[var]` for some `n`. Returns
/// the `n` coefficient on success.
fn extract_coefficient_of_sin_var(expr: &Expr, var: &str) -> Option<Expr> {
  let is_sin_var = |e: &Expr| match e {
    Expr::FunctionCall { name, args } => {
      name == "Sin"
        && args.len() == 1
        && matches!(&args[0], Expr::Identifier(n) if n == var)
    }
    _ => false,
  };
  if is_sin_var(expr) {
    return Some(Expr::Integer(1));
  }
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut found = false;
      let mut other: Vec<Expr> = Vec::new();
      for a in args {
        if is_sin_var(a) {
          found = true;
        } else {
          other.push(a.clone());
        }
      }
      if !found {
        return None;
      }
      match other.len() {
        0 => Some(Expr::Integer(1)),
        1 => Some(other.pop().unwrap()),
        _ => Some(times(other)),
      }
    }
    _ => None,
  }
}

fn expr_depends_on_var(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Identifier(n) => n == var,
    Expr::BinaryOp { left, right, .. } => {
      expr_depends_on_var(left, var) || expr_depends_on_var(right, var)
    }
    Expr::UnaryOp { operand, .. } => expr_depends_on_var(operand, var),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| expr_depends_on_var(a, var))
    }
    Expr::List(items) => items.iter().any(|a| expr_depends_on_var(a, var)),
    _ => false,
  }
}

/// Match `Pi * var^2 / 2` in any canonical-times ordering.
fn is_pi_x_squared_over_two(expr: &Expr, var: &str) -> bool {
  // Normalize: we're looking for Times[Pi, Power[var, 2], Rational[1, 2]]
  // or equivalent Divide forms.
  fn is_half(e: &Expr) -> bool {
    matches!(
      e,
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2
           && matches!(&args[0], Expr::Integer(1))
           && matches!(&args[1], Expr::Integer(2))
    )
  }
  fn is_var_squared(e: &Expr, var: &str) -> bool {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        matches!(left.as_ref(), Expr::Identifier(n) if n == var)
          && matches!(right.as_ref(), Expr::Integer(2))
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        matches!(&args[0], Expr::Identifier(n) if n == var)
          && matches!(&args[1], Expr::Integer(2))
      }
      _ => false,
    }
  }
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      // Expect exactly three factors: Pi, var^2, 1/2 in any order.
      if args.len() != 3 {
        return false;
      }
      let mut have_pi = false;
      let mut have_sq = false;
      let mut have_half = false;
      for a in args {
        if is_pi(a) {
          have_pi = true;
        } else if is_var_squared(a, var) {
          have_sq = true;
        } else if is_half(a) {
          have_half = true;
        } else {
          return false;
        }
      }
      have_pi && have_sq && have_half
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      // (Pi * var^2) / 2
      matches!(right.as_ref(), Expr::Integer(2))
        && matches!(
          left.as_ref(),
          Expr::FunctionCall { name, args }
            if name == "Times" && args.len() == 2
               && ((is_pi(&args[0]) && is_var_squared(&args[1], var))
                   || (is_pi(&args[1]) && is_var_squared(&args[0], var)))
        )
    }
    _ => false,
  }
}

/// Try to match an expression as E^(-a*x^2) where a is a positive constant.
/// Returns Some(a) if it matches, None otherwise.
fn match_gaussian(expr: &Expr, var: &str) -> Option<Expr> {
  // Match E^(exponent) where E is the constant. Both `BinaryOp::Power` (from
  // direct `^` parsing) and `FunctionCall["Power", [E, exponent]]` (from
  // canonical-form simplification of e.g. `Exp[-(x/2)^2]`) are accepted.
  let exponent = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if matches!(left.as_ref(), Expr::Constant(c) if c == "E") {
        Some(right.as_ref())
      } else {
        None
      }
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if matches!(&args[0], Expr::Constant(c) if c == "E") {
        Some(&args[1])
      } else {
        None
      }
    }
    _ => None,
  }?;

  // Match -a*x^2 or -(x^2) forms in the exponent
  match_neg_a_x_squared(exponent, var)
}

/// Flatten a (possibly nested) product into its individual factors. A
/// non-product expression yields a single-element list.
fn flatten_times_factors(expr: &Expr) -> Vec<Expr> {
  fn rec(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        rec(left, out);
        rec(right, out);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          rec(a, out);
        }
      }
      _ => out.push(e.clone()),
    }
  }
  let mut out = Vec::new();
  rec(expr, &mut out);
  out
}

/// An exact `Integer` or `Rational` as a `(numerator, denominator)` pair.
fn exact_rational(e: &Expr) -> Option<(i128, i128)> {
  match e {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => Some((*n, *d)),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Split `base^exp` (also `Sqrt[base]`) into base and exponent.
fn base_and_exponent(e: &Expr) -> Option<(Expr, Expr)> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref().clone(), right.as_ref().clone())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some((
        args[0].clone(),
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      ))
    }
    _ => None,
  }
}

/// Match `E^var` / `Exp[var]`.
fn is_exp_of_var(e: &Expr, var: &str) -> bool {
  let is_var = |x: &Expr| matches!(x, Expr::Identifier(n) if n == var);
  if let Expr::FunctionCall { name, args } = e
    && name == "Exp"
    && args.len() == 1
  {
    return is_var(&args[0]);
  }
  base_and_exponent(e).is_some_and(|(b, x)| {
    (matches!(&b, Expr::Constant(c) if c == "E")
      || matches!(&b, Expr::Identifier(c) if c == "E"))
      && is_var(&x)
  })
}

fn add_frac(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
  let num = a.0.checked_mul(b.1)?.checked_add(b.0.checked_mul(a.1)?)?;
  let den = a.1.checked_mul(b.1)?;
  let g = gcd_i128(num.abs(), den.abs()).max(1);
  Some((num / g, den / g))
}

/// Match `a E^var - 1` (terms in any order, `a` a numeric constant) and
/// return `a`.
fn match_bose_denominator(den: &Expr, var: &str) -> Option<Expr> {
  let terms: Vec<Expr> = match den {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![left.as_ref().clone(), right.as_ref().clone()],
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(1)) => {
      vec![left.as_ref().clone(), Expr::Integer(-1)]
    }
    _ => return None,
  };
  if terms.len() != 2 || !terms.iter().any(|t| matches!(t, Expr::Integer(-1))) {
    return None;
  }
  let exp_term = terms.iter().find(|t| !matches!(t, Expr::Integer(-1)))?;
  let mut a_factors = Vec::new();
  let mut seen_exp = false;
  for f in flatten_times_factors(exp_term) {
    if is_exp_of_var(&f, var) && !seen_exp {
      seen_exp = true;
    } else if !contains_var(&f, var) && try_eval_to_f64(&f).is_some() {
      a_factors.push(f);
    } else {
      return None;
    }
  }
  if !seen_exp {
    return None;
  }
  Some(if a_factors.is_empty() {
    Expr::Integer(1)
  } else {
    let t = times(a_factors);
    crate::evaluator::evaluate_expr_to_expr(&t).unwrap_or(t)
  })
}

/// Add `x^e` (or bare `x`) to the running exponent when `f` is a power of
/// `var`; `None` when it is something else.
fn var_power_of(f: &Expr, var: &str) -> Option<(i128, i128)> {
  if matches!(f, Expr::Identifier(n) if n == var) {
    return Some((1, 1));
  }
  let (b, x) = base_and_exponent(f)?;
  if matches!(&b, Expr::Identifier(v) if v == var) {
    exact_rational(&x)
  } else {
    None
  }
}

/// `∫_0^∞ c x^(s-1) / (a E^x - 1) dx = c Gamma[s] PolyLog[s, 1/a]` for a
/// numeric `a >= 1` (the Bose–Einstein integral), valid where it converges:
/// `s > 0` for `a > 1`, `s > 1` for `a = 1`.
fn try_bose_integral(integrand: &Expr, var: &str) -> Option<Expr> {
  let mut power = (0i128, 1i128);
  let mut a: Option<Expr> = None;
  let mut consts: Vec<Expr> = Vec::new();
  let mut take = |f: &Expr, power: &mut (i128, i128)| -> Option<()> {
    if !contains_var(f, var) {
      consts.push(f.clone());
    } else if let Some(p) = var_power_of(f, var) {
      *power = add_frac(*power, p)?;
    } else if let Some((b, x)) = base_and_exponent(f)
      && exact_rational(&x) == Some((-1, 1))
      && a.is_none()
    {
      a = Some(match_bose_denominator(&b, var)?);
    } else if let Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } = f
      && a.is_none()
    {
      a = Some(match_bose_denominator(right, var)?);
      if contains_var(left, var) {
        *power = add_frac(*power, var_power_of(left, var)?)?;
      } else {
        consts.push(left.as_ref().clone());
      }
    } else {
      return None;
    }
    Some(())
  };
  for f in flatten_times_factors(integrand) {
    take(&f, &mut power)?;
  }
  let a = a?;
  let a_val = try_eval_to_f64(&a)?;
  let s = add_frac(power, (1, 1))?;
  let s_val = s.0 as f64 / s.1 as f64;
  if !(a_val > 1.0 && s_val > 0.0 || a_val == 1.0 && s_val > 1.0) {
    return None;
  }
  let s_expr = if s.1 == 1 {
    Expr::Integer(s.0)
  } else {
    call("Rational", vec![Expr::Integer(s.0), Expr::Integer(s.1)])
  };
  let mut factors = consts;
  factors.push(call1("Gamma", s_expr.clone()));
  factors.push(call(
    "PolyLog",
    vec![s_expr, call("Power", vec![a, Expr::Integer(-1)])],
  ));
  let result = times(factors);
  Some(crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result))
}

/// Match `var` or `var^k` (k a non-negative integer) and return the exponent.
fn match_var_power(expr: &Expr, var: &str) -> Option<i128> {
  if matches!(expr, Expr::Identifier(n) if n == var) {
    return Some(1);
  }
  let (base, exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  if matches!(base, Expr::Identifier(n) if n == var)
    && let Expr::Integer(k) = exp
    && *k >= 0
  {
    return Some(*k);
  }
  None
}

/// Match an integrand of the form `c * var^n * E^(-a*var^2)` (factors in any
/// order). Returns `(n, a, consts)` where `n >= 0` is the total power of
/// `var`, `a` the positive Gaussian coefficient, and `consts` the var-free
/// factors. Requires at least two factors so a bare Gaussian is left to the
/// dedicated handler.
fn match_gaussian_moment(
  expr: &Expr,
  var: &str,
) -> Option<(i128, Expr, Vec<Expr>)> {
  let factors = flatten_times_factors(expr);
  if factors.len() < 2 {
    return None;
  }
  let mut coeff_a: Option<Expr> = None;
  let mut power: i128 = 0;
  let mut consts: Vec<Expr> = Vec::new();
  for f in &factors {
    if let Some(a) = match_gaussian(f, var) {
      if coeff_a.is_some() {
        return None; // more than one Gaussian factor
      }
      coeff_a = Some(a);
    } else if let Some(n) = match_var_power(f, var) {
      power = power.checked_add(n)?;
    } else if !contains_var(f, var) {
      consts.push(f.clone());
    } else {
      return None; // unrecognized var-dependent factor
    }
  }
  coeff_a.map(|a| (power, a, consts))
}

/// Build the closed form of `∫ c * x^n * E^(-a*x^2) dx` over `(-∞,∞)` (when
/// `full_range`) or `(0,∞)`.
///
/// * Even `n = 2m`: `(2m-1)!! / (2a)^m * Sqrt[Pi/a]`, halved over `(0,∞)`.
/// * Odd `n = 2k+1`: `0` over `(-∞,∞)`, and `k! / (2 a^(k+1))` over `(0,∞)`.
///
/// `consts` are the var-free factors multiplied back in.
fn gaussian_moment_result(
  n: i128,
  coeff: &Expr,
  consts: &[Expr],
  full_range: bool,
) -> Expr {
  let pow = |base: Expr, exp: i128| pow(base, Expr::Integer(exp));
  let half = || call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
  let sqrt_pi_over_a = || match coeff {
    Expr::Integer(1) => make_sqrt(const_expr("Pi")),
    _ => make_sqrt(div2(const_expr("Pi"), coeff.clone())),
  };

  let mut factors: Vec<Expr> = Vec::new();
  if n % 2 == 0 {
    let m = n / 2;
    factors.push(call1("Factorial2", Expr::Integer(2 * m - 1)));
    // (2 a)^(-m)
    factors.push(pow(times(vec![Expr::Integer(2), coeff.clone()]), -m));
    factors.push(sqrt_pi_over_a());
    if !full_range {
      factors.push(half());
    }
  } else if full_range {
    return Expr::Integer(0);
  } else {
    let k = (n - 1) / 2;
    factors.push(call1("Factorial", Expr::Integer(k)));
    factors.push(pow(coeff.clone(), -(k + 1)));
    factors.push(half());
  }
  factors.extend(consts.iter().cloned());
  times(factors)
}

/// Match an exponent expression as -a*x^2 and return 'a'.
/// Handles forms: -x^2, -(x^2), -a*x^2, Times[-1, x, x], etc.
fn match_neg_a_x_squared(expr: &Expr, var: &str) -> Option<Expr> {
  match expr {
    // UnaryOp::Minus wrapping something
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      // -x^2 => a=1
      if is_var_squared(operand, var) {
        return Some(Expr::Integer(1));
      }
      // -(a*x^2) => a
      if let Some(coeff) = match_a_x_squared(operand, var) {
        return Some(coeff);
      }
      None
    }
    // Times[-1, x^2] or Times[x^2, -1]
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      // -1 * x^2
      if matches!(left.as_ref(), Expr::Integer(-1))
        && is_var_squared(right, var)
      {
        return Some(Expr::Integer(1));
      }
      if matches!(right.as_ref(), Expr::Integer(-1))
        && is_var_squared(left, var)
      {
        return Some(Expr::Integer(1));
      }
      // -1 * (a * x^2)
      if matches!(left.as_ref(), Expr::Integer(-1))
        && let Some(coeff) = match_a_x_squared(right, var)
      {
        return Some(coeff);
      }
      if matches!(right.as_ref(), Expr::Integer(-1))
        && let Some(coeff) = match_a_x_squared(left, var)
      {
        return Some(coeff);
      }
      // (-a) * x^2 where a is a negative integer
      if let Expr::Integer(n) = left.as_ref()
        && *n < 0
        && is_var_squared(right, var)
      {
        return Some(Expr::Integer(-*n));
      }
      if let Expr::Integer(n) = right.as_ref()
        && *n < 0
        && is_var_squared(left, var)
      {
        return Some(Expr::Integer(-*n));
      }
      None
    }
    // FunctionCall("Times", [...]) form
    Expr::FunctionCall { name, args } if name == "Times" => {
      // Find a negative numeric factor (Integer or Rational) and check that
      // the remainder is x^2 or a*x^2, returning the positive coefficient.
      // Handles e.g. `Times[Rational[-1, 4], Power[x, 2]]` from the
      // simplified form of `Exp[-(x/2)^2]`.
      fn neg_numeric_to_positive(e: &Expr) -> Option<Expr> {
        match e {
          Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-n)),
          Expr::Real(f) if *f < 0.0 => Some(Expr::Real(-f)),
          Expr::FunctionCall { name, args }
            if name == "Rational" && args.len() == 2 =>
          {
            if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
              let (n, d) = if *d < 0 { (-*n, -*d) } else { (*n, *d) };
              if n < 0 {
                return Some(call(
                  "Rational",
                  vec![Expr::Integer(-n), Expr::Integer(d)],
                ));
              }
            }
            None
          }
          _ => None,
        }
      }
      for (i, arg) in args.iter().enumerate() {
        if let Some(positive_coeff) = neg_numeric_to_positive(arg) {
          let mut rest: Vec<Expr> = args
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, e)| e.clone())
            .collect();
          let rest_expr = if rest.len() == 1 {
            rest.remove(0)
          } else {
            times(rest)
          };
          if matches!(arg, Expr::Integer(-1)) {
            // Times[-1, x^2] => a=1; Times[-1, b*x^2] => b
            if is_var_squared(&rest_expr, var) {
              return Some(Expr::Integer(1));
            }
            if let Some(coeff) = match_a_x_squared(&rest_expr, var) {
              return Some(coeff);
            }
          } else {
            // Times[-coeff, x^2] => coeff (positive form)
            if is_var_squared(&rest_expr, var) {
              return Some(positive_coeff);
            }
          }
        }
      }
      None
    }
    // BinaryOp::Minus: 0 - x^2 or similar (unlikely but handle)
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      if matches!(left.as_ref(), Expr::Integer(0)) {
        if is_var_squared(right, var) {
          return Some(Expr::Integer(1));
        }
        if let Some(coeff) = match_a_x_squared(right, var) {
          return Some(coeff);
        }
      }
      None
    }
    _ => None,
  }
}

/// Check if expr is x^(-2) (where x is the variable). Accepts both the
/// parsed `BinaryOp::Power` form and the `Power[x, -2]` FunctionCall form.
/// Used to recognize `Exp[-1/x^2]` for the special antiderivative
/// `x*Exp[-1/x^2] + Sqrt[Pi]*Erf[1/x]`.
fn is_var_to_minus_two(expr: &Expr, var: &str) -> bool {
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    right,
  } = expr
  {
    return matches!(left.as_ref(), Expr::Identifier(name) if name == var)
      && matches!(right.as_ref(), Expr::Integer(-2));
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "Power"
    && args.len() == 2
  {
    return matches!(&args[0], Expr::Identifier(n) if n == var)
      && matches!(&args[1], Expr::Integer(-2));
  }
  false
}

/// Match `-1/x^2` (i.e. `-x^(-2)`) and return `Some(())`. Currently only
/// the specific `a == 1` case is recognized since that's the only Erf-
/// closed-form antiderivative we surface.
fn match_neg_inverse_x_squared(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_var_to_minus_two(operand, var),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      (matches!(left.as_ref(), Expr::Integer(-1))
        && is_var_to_minus_two(right, var))
        || (matches!(right.as_ref(), Expr::Integer(-1))
          && is_var_to_minus_two(left, var))
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      (matches!(&args[0], Expr::Integer(-1))
        && is_var_to_minus_two(&args[1], var))
        || (matches!(&args[1], Expr::Integer(-1))
          && is_var_to_minus_two(&args[0], var))
    }
    _ => false,
  }
}

/// Check if expr is x^2 (where x is the variable). Accepts both the parsed
/// `BinaryOp::Power` form and the canonicalized `Power[x, 2]` FunctionCall
/// form (which is what falls out of simplifying `(x/2)^2` etc.).
fn is_var_squared(expr: &Expr, var: &str) -> bool {
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    right,
  } = expr
  {
    return matches!(left.as_ref(), Expr::Identifier(name) if name == var)
      && matches!(right.as_ref(), Expr::Integer(2));
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "Power"
    && args.len() == 2
  {
    return matches!(&args[0], Expr::Identifier(n) if n == var)
      && matches!(&args[1], Expr::Integer(2));
  }
  false
}

/// Match a*x^2 and return 'a'
fn match_a_x_squared(expr: &Expr, var: &str) -> Option<Expr> {
  if let Expr::BinaryOp {
    op: BinaryOperator::Times,
    left,
    right,
  } = expr
  {
    // a * x^2
    if is_constant_wrt(left, var) && is_var_squared(right, var) {
      return Some(*left.clone());
    }
    // x^2 * a
    if is_var_squared(left, var) && is_constant_wrt(right, var) {
      return Some(*right.clone());
    }
  }
  // FunctionCall("Times", [...]) form
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
  {
    // Find x^2 factor, rest is 'a'
    for (i, arg) in args.iter().enumerate() {
      if is_var_squared(arg, var) {
        let rest: Vec<Expr> = args
          .iter()
          .enumerate()
          .filter(|(j, _)| *j != i)
          .map(|(_, e)| e.clone())
          .collect();
        if rest.iter().all(|a| is_constant_wrt(a, var)) {
          return if rest.len() == 1 {
            Some(rest[0].clone())
          } else {
            Some(times(rest))
          };
        }
      }
    }
  }
  None
}

/// Check if expression is constant with respect to a variable
pub fn is_constant_wrt(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::String(_)
    | Expr::Constant(_) => true,
    Expr::Identifier(name) => name != var,
    Expr::List(items) => items.iter().all(|e| is_constant_wrt(e, var)),
    Expr::BinaryOp { left, right, .. } => {
      is_constant_wrt(left, var) && is_constant_wrt(right, var)
    }
    Expr::UnaryOp { operand, .. } => is_constant_wrt(operand, var),
    Expr::FunctionCall { args, .. } => {
      args.iter().all(|e| is_constant_wrt(e, var))
    }
    Expr::CurriedCall { func, args } => {
      is_constant_wrt(func, var) && args.iter().all(|e| is_constant_wrt(e, var))
    }
    // A comparison/inequality is constant w.r.t. `var` iff all of its operands
    // are (e.g. `x >= 5` is constant w.r.t. `y`). Without this it fell to the
    // catch-all below and was reported as always depending on every variable.
    Expr::Comparison { operands, .. } => {
      operands.iter().all(|e| is_constant_wrt(e, var))
    }
    // A part extraction is a value like any other: `q[[1]]` is constant
    // w.r.t. `x`. Left to the catch-all, an unevaluated `Part` (e.g. the
    // `{}[[1]]` a Part-on-empty-list leaves behind) counted as depending on
    // *every* variable, so `Solve`/`Reduce` refused a system that merely
    // carried one as an opaque coefficient.
    Expr::Part { expr, index } => {
      is_constant_wrt(expr, var) && is_constant_wrt(index, var)
    }
    // A slot is no variable, and a pure function (the polynomial of a
    // `Root[f, k]`) is a constant unless its body names `var` freely.
    Expr::Slot(_) | Expr::SlotSequence(_) => true,
    Expr::Function { body } => is_constant_wrt(body, var),
    Expr::NamedFunction { params, body, .. } => {
      params.iter().any(|p| p == var) || is_constant_wrt(body, var)
    }
    _ => false,
  }
}

/// Differentiate an expression with respect to a variable
/// Public wrapper for differentiate - used by Derivative[n][f][x] evaluation
pub fn differentiate_expr(
  expr: &Expr,
  var: &str,
) -> Result<Expr, InterpreterError> {
  differentiate(expr, var)
}

/// Parse a stringified curried-derivative head of the form
/// `"Derivative[i1, i2, ...][fname]"` (the result of stringifying a
/// `CurriedCall { func: FunctionCall("Derivative", [...]), args: [Identifier(f)] }`
/// in `apply_curried_call`'s fallback path) into `(indices, fname)`. Returns
/// `None` if the name doesn't parse as that exact shape.
fn parse_stringified_derivative_head(
  name: &str,
) -> Option<(Vec<Expr>, String)> {
  // Match prefix "Derivative["
  let rest = name.strip_prefix("Derivative[")?;
  // Find the closing "]" of the indices list (no nested brackets in indices)
  let close = rest.find(']')?;
  let indices_str = &rest[..close];
  // Then "[fname]" follows immediately
  let after = &rest[close + 1..];
  let fname = after.strip_prefix('[').and_then(|s| s.strip_suffix(']'))?;
  if fname.is_empty() {
    return None;
  }
  let indices: Result<Vec<Expr>, _> = indices_str
    .split(',')
    .map(|s| s.trim().parse::<i128>().map(Expr::Integer))
    .collect();
  Some((indices.ok()?, fname.to_string()))
}

/// `D[Piecewise[{{v_i, c_i}, …}, default], var]`, as wolframscript does it.
///
/// When every condition is a polynomial inequality in `var` alone, the line
/// is cut at the conditions' real roots: each open interval between them
/// takes the derivative of the piece active there (adjacent intervals of
/// one piece join), and the boundary points fall to the `Indeterminate`
/// default — `D[Piecewise[{{x, 0 <= x <= 1}}, x^2], x]` is `{{2 x, x < 0},
/// {1, 0 < x < 1}, {2 x, x > 1}}`. Otherwise (other symbols, transcendental
/// conditions, equalities) the conditions stay, in their `d op 0` form,
/// and the default is differentiated too.
fn differentiate_piecewise(
  expr: &Expr,
  args: &[Expr],
  var: &str,
) -> Result<Expr, InterpreterError> {
  let unevaluated_d = || call("D", vec![expr.clone(), id_expr(var)]);
  let Expr::List(pieces) = &args[0] else {
    return Ok(unevaluated_d());
  };
  let mut pairs: Vec<(Expr, Expr)> = Vec::with_capacity(pieces.len());
  for piece in pieces {
    match piece {
      Expr::List(pair) if pair.len() == 2 => {
        pairs.push((pair[0].clone(), pair[1].clone()));
      }
      _ => return Ok(unevaluated_d()),
    }
  }
  let default = args.get(1).cloned().unwrap_or(Expr::Integer(0));
  if let Some(result) =
    differentiate_piecewise_on_intervals(&pairs, &default, var)?
  {
    return Ok(result);
  }
  let mut diffed: Vec<Expr> = Vec::with_capacity(pairs.len());
  for (value, cond) in &pairs {
    diffed.push(Expr::List(
      vec![
        differentiate(value, var)?,
        normalize_piecewise_condition(cond),
      ]
      .into(),
    ));
  }
  let d_default = differentiate(&default, var)?;
  let d_pairs: Option<Vec<(Expr, Expr)>> = diffed
    .iter()
    .map(|p| match p {
      Expr::List(pv) if pv.len() == 2 => Some((
        crate::evaluator::evaluate_expr_to_expr(&pv[0]).ok()?,
        pv[1].clone(),
      )),
      _ => None,
    })
    .collect();
  // Conditions in the variable keep their pieces (`D[Max[a, x], x]` is
  // `Piecewise[{{0, a - x >= 0}}, 1]`); otherwise the derivative takes the
  // canonical form.
  if let Some(d_pairs) = d_pairs
    && pairs.iter().all(|(_, c)| is_constant_wrt(c, var))
    && let Ok(d_default) = crate::evaluator::evaluate_expr_to_expr(&d_default)
    && let Some(canonical) = canonical_piecewise(&d_pairs, &d_default)?
  {
    return Ok(canonical);
  }
  crate::evaluator::evaluate_expr_to_expr(&call(
    "Piecewise",
    vec![Expr::List(diffed.into()), d_default],
  ))
}

/// The canonical form `PiecewiseExpand` gives a `Piecewise`: the conditions
/// made disjoint (each piece holds where the earlier ones do not), the value
/// `0` — or else the canonically greatest value — taken as the default, and
/// the other pieces in canonical order of their values. wolframscript:
/// `PiecewiseExpand[Piecewise[{{2 x, y < 1}}, 3]]` is
/// `Piecewise[{{3, y >= 1}}, 2*x]`, and `D` of a `Piecewise` comes out in
/// this form. `None` for shapes this does not cover (an `Or` condition, a
/// value repeated).
pub(crate) fn canonical_piecewise(
  pairs: &[(Expr, Expr)],
  default: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as eval;
  if pairs.is_empty() {
    return Ok(None);
  }
  let has_or = |e: &Expr| {
    let s = crate::syntax::expr_to_string(e);
    s.contains("||") || s.contains("Or[")
  };
  let nested =
    |e: &Expr| crate::syntax::expr_to_string(e).contains("Piecewise[");
  if pairs.iter().any(|(v, c)| has_or(c) || nested(v)) || nested(default) {
    return Ok(None);
  }
  // The single variable all conditions are inequalities in, if any.
  let mut vars: Vec<String> = Vec::new();
  for (_, c) in pairs {
    let Some(sides) = piecewise_condition_sides(c) else {
      return Ok(None);
    };
    let Ok(Expr::List(ref vs)) = crate::evaluator::evaluate_function_call_ast(
      "Variables",
      &[Expr::List(sides.into())],
    ) else {
      return Ok(None);
    };
    for v in vs {
      let Expr::Identifier(name) = v else {
        return Ok(None);
      };
      if !vars.contains(name) {
        vars.push(name.clone());
      }
    }
  }
  let region = |parts: Vec<Expr>| -> Result<Expr, InterpreterError> {
    let conj = if parts.len() == 1 {
      parts[0].clone()
    } else {
      call("And", parts)
    };
    if let [v] = vars.as_slice() {
      eval(&call(
        "Reduce",
        vec![conj, Expr::Identifier(v.clone()), id_expr("Reals")],
      ))
    } else {
      eval(&conj)
    }
  };
  let negations = |upto: usize| -> Vec<Expr> {
    pairs[..upto]
      .iter()
      .map(|(_, c)| call1("Not", c.clone()))
      .collect()
  };
  let mut pieces: Vec<(Expr, Expr)> = Vec::new();
  for (i, (value, cond)) in pairs.iter().enumerate() {
    let r = if i == 0 {
      cond.clone()
    } else {
      let mut parts = negations(i);
      parts.push(cond.clone());
      region(parts)?
    };
    if matches!(&r, Expr::Identifier(f) if f == "False") {
      continue;
    }
    pieces.push((value.clone(), r));
  }
  let default_region = region(negations(pairs.len()))?;
  if !matches!(&default_region, Expr::Identifier(f) if f == "False") {
    pieces.push((default.clone(), default_region));
  }
  if pieces.is_empty() {
    return Ok(None);
  }
  for (i, (a, _)) in pieces.iter().enumerate() {
    for (b, _) in &pieces[i + 1..] {
      if crate::evaluator::pattern_matching::expr_equal(a, b) {
        return Ok(None);
      }
    }
  }
  use crate::functions::list_helpers_ast::sorting::canonical_cmp;
  let new_default = pieces
    .iter()
    .position(|(v, _)| matches!(v, Expr::Integer(0)))
    .unwrap_or_else(|| {
      (0..pieces.len())
        .max_by(|&i, &j| canonical_cmp(&pieces[i].0, &pieces[j].0))
        .unwrap()
    });
  let (default_value, _) = pieces.remove(new_default);
  crate::functions::list_helpers_ast::stable_sort_by(&mut pieces, |a, b| {
    canonical_cmp(&a.0, &b.0)
  });
  let list: Vec<Expr> = pieces
    .into_iter()
    .map(|(v, r)| Expr::List(vec![v, r].into()))
    .collect();
  Ok(Some(eval(&call(
    "Piecewise",
    vec![Expr::List(list.into()), default_value],
  ))?))
}

/// The operands of the comparisons in a piecewise condition, for reading
/// off its variables.
fn piecewise_condition_sides(cond: &Expr) -> Option<Vec<Expr>> {
  let mut sides = Vec::new();
  if !piecewise_condition_comparisons(cond, &mut sides) {
    return None;
  }
  Some(sides.into_iter().flat_map(|(a, b)| [a, b]).collect())
}

/// The atomic comparisons of a condition built with `And`/`Or`/`Not`, or
/// `None` when it holds anything else (an equation, `Element`, …).
fn piecewise_condition_comparisons(
  cond: &Expr,
  out: &mut Vec<(Expr, Expr)>,
) -> bool {
  match cond {
    Expr::Comparison {
      operands,
      operators,
    } => {
      if !operators.iter().all(|op| {
        matches!(
          op,
          ComparisonOp::Less
            | ComparisonOp::LessEqual
            | ComparisonOp::Greater
            | ComparisonOp::GreaterEqual
        )
      }) {
        return false;
      }
      for w in operands.windows(2) {
        out.push((w[0].clone(), w[1].clone()));
      }
      true
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      "And" | "Or" | "Not" => {
        args.iter().all(|a| piecewise_condition_comparisons(a, out))
      }
      "Less" | "LessEqual" | "Greater" | "GreaterEqual" if args.len() >= 2 => {
        for w in args.windows(2) {
          out.push((w[0].clone(), w[1].clone()));
        }
        true
      }
      "Inequality" if args.len() % 2 == 1 && args.len() >= 3 => {
        let ok = args.iter().skip(1).step_by(2).all(|op| {
          matches!(op, Expr::Identifier(o)
            if matches!(o.as_str(), "Less" | "LessEqual" | "Greater" | "GreaterEqual"))
        });
        if !ok {
          return false;
        }
        let operands: Vec<&Expr> = args.iter().step_by(2).collect();
        for w in operands.windows(2) {
          out.push((w[0].clone(), w[1].clone()));
        }
        true
      }
      _ => false,
    },
    _ => false,
  }
}

/// The interval form of [`differentiate_piecewise`]; `None` when the
/// conditions are not polynomial inequalities in `var` alone.
fn differentiate_piecewise_on_intervals(
  pairs: &[(Expr, Expr)],
  default: &Expr,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let mut comparisons = Vec::new();
  for (_, cond) in pairs {
    if !piecewise_condition_comparisons(cond, &mut comparisons) {
      return Ok(None);
    }
  }
  if !pairs.iter().any(|(_, c)| contains_var(c, var)) {
    return Ok(None);
  }
  // The real roots of every compared difference, sorted.
  let mut roots: Vec<(f64, Expr)> = Vec::new();
  for (lhs, rhs) in &comparisons {
    let diff = eval(call(
      "Plus",
      vec![
        lhs.clone(),
        call("Times", vec![Expr::Integer(-1), rhs.clone()]),
      ],
    ))?;
    let only_var = match &eval(call("Variables", vec![diff.clone()]))? {
      Expr::List(vs) => vs
        .iter()
        .all(|v| matches!(v, Expr::Identifier(n) if n == var)),
      _ => false,
    };
    if !only_var
      || !matches!(
        eval(call("PolynomialQ", vec![diff.clone(), id_expr(var)]))?,
        Expr::Identifier(ref t) if t == "True"
      )
    {
      return Ok(None);
    }
    if !contains_var(&diff, var) {
      continue;
    }
    let solved = eval(call(
      "Solve",
      vec![
        Expr::Comparison {
          operands: vec![diff, Expr::Integer(0)],
          operators: vec![ComparisonOp::Equal],
        },
        id_expr(var),
        id_expr("Reals"),
      ],
    ))?;
    let Expr::List(sols) = &solved else {
      return Ok(None);
    };
    for sol in sols {
      let Expr::List(rules) = sol else {
        return Ok(None);
      };
      let Some(Expr::Rule { replacement, .. }) = rules.first() else {
        return Ok(None);
      };
      let Some(v) = crate::functions::math_ast::try_eval_to_f64(replacement)
      else {
        return Ok(None);
      };
      if !roots
        .iter()
        .any(|(r, _)| (r - v).abs() <= 1e-12 * v.abs().max(1.0))
      {
        roots.push((v, (**replacement).clone()));
      }
    }
  }
  roots.sort_by(|a, b| a.0.total_cmp(&b.0));
  // A sample point inside each open interval, and the piece active there.
  let mut samples: Vec<f64> = Vec::with_capacity(roots.len() + 1);
  if roots.is_empty() {
    samples.push(0.0);
  } else {
    samples.push(roots[0].0 - 1.0);
    for w in roots.windows(2) {
      samples.push(f64::midpoint(w[0].0, w[1].0));
    }
    samples.push(roots[roots.len() - 1].0 + 1.0);
  }
  let mut active: Vec<Option<usize>> = Vec::with_capacity(samples.len());
  for &x in &samples {
    let mut found = None;
    for (i, (_, cond)) in pairs.iter().enumerate() {
      let at = crate::syntax::substitute_variable(cond, var, &Expr::Real(x));
      match &eval(at)? {
        Expr::Identifier(t) if t == "True" => {
          found = Some(i);
          break;
        }
        Expr::Identifier(t) if t == "False" => {}
        _ => return Ok(None),
      }
    }
    active.push(found);
  }
  let derivative_of = |piece: Option<usize>| -> Result<Expr, InterpreterError> {
    differentiate(piece.map_or(default, |i| &pairs[i].0), var)
  };
  // Adjacent intervals of the same piece join.
  let mut spans: Vec<(Option<usize>, Option<usize>, Option<usize>)> =
    Vec::new();
  for (k, piece) in active.iter().enumerate() {
    let lo = k.checked_sub(1);
    let hi = (k < roots.len()).then_some(k);
    match spans.last_mut() {
      Some((p, _, end)) if p == piece => *end = hi,
      _ => spans.push((*piece, lo, hi)),
    }
  }
  if spans.len() == 1 {
    return Ok(Some(derivative_of(spans[0].0)?));
  }
  let x = id_expr(var);
  let mut out: Vec<Expr> = Vec::with_capacity(spans.len());
  let mut values: Vec<Expr> = Vec::with_capacity(spans.len());
  for (piece, lo, hi) in &spans {
    let cond = match (lo, hi) {
      (None, Some(h)) => Expr::Comparison {
        operands: vec![x.clone(), roots[*h].1.clone()],
        operators: vec![ComparisonOp::Less],
      },
      (Some(l), None) => Expr::Comparison {
        operands: vec![x.clone(), roots[*l].1.clone()],
        operators: vec![ComparisonOp::Greater],
      },
      (Some(l), Some(h)) => call(
        "Inequality",
        vec![
          roots[*l].1.clone(),
          id_expr("Less"),
          x.clone(),
          id_expr("Less"),
          roots[*h].1.clone(),
        ],
      ),
      (None, None) => return Ok(Some(derivative_of(*piece)?)),
    };
    let value = derivative_of(*piece)?;
    values.push(value.clone());
    out.push(Expr::List(vec![value, cond].into()));
  }
  // The same derivative everywhere is just that derivative.
  if values
    .windows(2)
    .all(|w| crate::evaluator::pattern_matching::expr_equal(&w[0], &w[1]))
  {
    return Ok(Some(values.swap_remove(0)));
  }
  Ok(Some(eval(call(
    "Piecewise",
    vec![Expr::List(out.into()), id_expr("Indeterminate")],
  ))?))
}

/// A kept `Piecewise` condition in the form wolframscript gives it after
/// differentiation: a comparison of two non-numeric sides becomes their
/// difference against 0, negated so that it leads with a positive term
/// (`y > a` → `a - y < 0`, `x > y^2` → `x - y^2 > 0`). A comparison with a
/// number (`E^x <= 2`, `Sin[x] > 0`) and other conditions stay as they are.
fn normalize_piecewise_condition(cond: &Expr) -> Expr {
  match cond {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 => {
      let numeric = |e: &Expr| crate::functions::predicate_ast::is_numeric_q(e);
      if numeric(&operands[1]) || numeric(&operands[0]) {
        return cond.clone();
      }
      let Ok(diff) = crate::evaluator::evaluate_expr_to_expr(&call(
        "Plus",
        vec![
          operands[0].clone(),
          call("Times", vec![Expr::Integer(-1), operands[1].clone()]),
        ],
      )) else {
        return cond.clone();
      };
      let leads_negative = {
        let first = match &diff {
          Expr::FunctionCall { name, args }
            if name == "Plus" && !args.is_empty() =>
          {
            &args[0]
          }
          other => other,
        };
        match first {
          Expr::Integer(n) => *n < 0,
          Expr::Real(f) => *f < 0.0,
          Expr::FunctionCall { name, args } if name == "Times" => {
            matches!(args.first(), Some(Expr::Integer(n)) if *n < 0)
              || matches!(args.first(), Some(Expr::Real(f)) if *f < 0.0)
          }
          Expr::FunctionCall { name, args } if name == "Rational" => {
            matches!(args.first(), Some(Expr::Integer(n)) if *n < 0)
          }
          _ => false,
        }
      };
      let flip = |op: ComparisonOp| match op {
        ComparisonOp::Less => ComparisonOp::Greater,
        ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
        ComparisonOp::Greater => ComparisonOp::Less,
        ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
        other => other,
      };
      let (diff, op) = if leads_negative {
        (
          crate::evaluator::evaluate_expr_to_expr(&call(
            "Times",
            vec![Expr::Integer(-1), diff.clone()],
          ))
          .unwrap_or(diff),
          flip(operators[0]),
        )
      } else {
        (diff, operators[0])
      };
      Expr::Comparison {
        operands: vec![diff, Expr::Integer(0)],
        operators: vec![op],
      }
    }
    Expr::FunctionCall { name, args } if name == "And" || name == "Or" => call(
      name,
      args.iter().map(normalize_piecewise_condition).collect(),
    ),
    _ => cond.clone(),
  }
}

/// The derivative index for an argument that is itself a list is a
/// (structurally matching) list of zeros, mirroring Wolfram:
/// D[f[x, {1, 2, 3}], x] = Derivative[1, {0, 0, 0}][f][x, {1, 2, 3}].
fn structured_zero(arg: &Expr) -> Expr {
  match arg {
    Expr::List(items) => {
      Expr::List(items.iter().map(structured_zero).collect())
    }
    _ => Expr::Integer(0),
  }
}

/// An argument that does not depend on `var` has an all-zero derivative (a
/// scalar 0 or a list of zeros) and contributes nothing to the chain rule.
fn is_all_zero(e: &Expr) -> bool {
  match e {
    Expr::Integer(0) => true,
    Expr::Real(f) => *f == 0.0,
    Expr::List(items) => items.iter().all(is_all_zero),
    _ => false,
  }
}

/// The general chain rule for an opaque (unknown) function applied to N
/// arguments — shared by a plain-symbol head like `f[g1,...,gn]`
/// (`Expr::FunctionCall`) and a compound head like `Subscript[c, A][g1,...]`
/// (`Expr::CurriedCall`):
/// `D[h[g1(x),...,gn(x)], x] = Sum_i Derivative[0,...,1,...,0][h][g1,...,gn] * D[gi, x]`.
fn chain_rule_unknown_function(
  head: &Expr,
  args: &[Expr],
  var: &str,
) -> Result<Expr, InterpreterError> {
  let n = args.len();
  let mut dargs: Vec<Expr> = Vec::with_capacity(n);
  for arg in args {
    dargs.push(differentiate(arg, var)?);
  }

  // If `head` is itself the stringified head of an outer Derivative (e.g.
  // `"Derivative[1, 0][F]"` — produced when curried-derivative application
  // falls through to `expr_to_string` in `apply_curried_call`), parse those
  // indices and combine them with the new indices so we end up with a flat
  // `Derivative[a+1, b][F][...]` rather than a nested
  // `Derivative[0, 1][Derivative[a, b][F]][...]`. Only a plain identifier
  // head can carry that stringified shape.
  let outer = match head {
    Expr::Identifier(name) => parse_stringified_derivative_head(name)
      .filter(|(indices, _)| indices.len() == n),
    _ => None,
  };

  let mut terms: Vec<Expr> = Vec::new();
  for i in 0..n {
    if is_all_zero(&dargs[i]) {
      continue;
    }

    // Build Derivative[0,...,1,...,0][h][g1,...,gn]
    let deriv_indices: Vec<Expr> = (0..n)
      .map(|j| {
        if j == i {
          Expr::Integer(1)
        } else {
          structured_zero(&args[j])
        }
      })
      .collect();

    let deriv_expr = if let Some((outer_indices, inner_fn_name)) = &outer {
      let combined: Vec<Expr> = outer_indices
        .iter()
        .zip(deriv_indices.iter())
        .map(|(a, b)| match (a, b) {
          (Expr::Integer(x), Expr::Integer(y)) => Expr::Integer(x + y),
          // A structured-zero (list) index adds nothing: keep `a`.
          _ if is_all_zero(b) => a.clone(),
          _ => plus2(a.clone(), b.clone()),
        })
        .collect();
      Expr::CurriedCall {
        func: Box::new(Expr::CurriedCall {
          func: Box::new(call("Derivative", combined)),
          args: vec![Expr::Identifier(inner_fn_name.clone())],
        }),
        args: args.to_vec(),
      }
    } else {
      let derivative = Expr::CurriedCall {
        func: Box::new(call("Derivative", deriv_indices)),
        args: vec![head.clone()],
      };
      // The derivative of an interpolating function is another one, as
      // wolframscript gives it: `InterpolatingFunction[…][t]`, not
      // `Derivative[1][InterpolatingFunction[…]][t]`.
      let derivative = if matches!(head, Expr::FunctionCall { name, .. } if name == "InterpolatingFunction")
      {
        crate::evaluator::evaluate_expr_to_expr(&derivative)?
      } else {
        derivative
      };
      Expr::CurriedCall {
        func: Box::new(derivative),
        args: args.to_vec(),
      }
    };

    if matches!(&dargs[i], Expr::Integer(1)) {
      terms.push(deriv_expr);
    } else {
      terms.push(times2(dargs[i].clone(), deriv_expr));
    }
  }

  if terms.is_empty() {
    Ok(Expr::Integer(0))
  } else if terms.len() == 1 {
    Ok(simplify(terms.remove(0)))
  } else {
    let mut result = terms[0].clone();
    for term in &terms[1..] {
      result = plus2(result, term.clone());
    }
    Ok(simplify(result))
  }
}

fn call_expr(name: &str, args: &crate::ExprList) -> Expr {
  Expr::FunctionCall {
    name: name.to_string(),
    args: args.clone(),
  }
}

/// When any factor of a product is a list, evaluate the product so that it
/// threads over the list; returns the resulting `List`, or `None` otherwise.
fn thread_list_product(factors: &[&Expr]) -> Option<Expr> {
  let is_list = |e: &Expr| {
    matches!(e, Expr::List(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "List")
  };
  if !factors.iter().any(|f| is_list(f)) {
    return None;
  }
  let product = call("Times", factors.iter().map(|f| (*f).clone()).collect());
  match crate::evaluator::evaluate_expr_to_expr(&product) {
    Ok(list @ Expr::List(_)) => Some(list),
    _ => None,
  }
}

/// `dm` times the derivative of an elliptic integral w.r.t. its parameter,
/// given as a `template` in the placeholder parameter `m$Ell` (and the
/// amplitude or characteristic `p$Ell`), instantiated with the actual
/// arguments and evaluated.
fn elliptic_parameter_derivative(
  template: &str,
  p: Option<&Expr>,
  m: &Expr,
  dm: Expr,
) -> Result<Expr, InterpreterError> {
  let template = crate::syntax::string_to_expr(template)?;
  let mut bindings: Vec<(&str, &Expr)> = vec![("m$Ell", m)];
  if let Some(p) = p {
    bindings.push(("p$Ell", p));
  }
  let deriv = crate::syntax::substitute_variables(&template, &bindings);
  let full = if matches!(dm, Expr::Integer(1)) {
    deriv
  } else {
    call("Times", vec![dm, deriv])
  };
  crate::evaluator::evaluate_expr_to_expr(&full)
}

fn differentiate(expr: &Expr, var: &str) -> Result<Expr, InterpreterError> {
  crate::evaluator::check_limits()?;
  match expr {
    // Constants
    Expr::Integer(_) | Expr::Real(_) | Expr::Constant(_) => {
      Ok(Expr::Integer(0))
    }

    // Slots are independent variables of a pure function. When the
    // differentiation variable is itself one slot (substituted through
    // a fresh symbol), other Slot[k] nodes contribute zero rather than
    // an unresolved D[#k, x] term.
    Expr::Slot(_) | Expr::SlotSequence(_) => Ok(Expr::Integer(0)),

    // Variable
    Expr::Identifier(name) => {
      if name == var {
        Ok(Expr::Integer(1))
      } else {
        // A symbol listed in the active `NonConstants` context depends on the
        // differentiation variable, so its derivative is the unevaluated
        // `D[name, var, NonConstants -> {…}]` rather than zero.
        let carried = NON_CONSTANTS.with(|nc| {
          nc.borrow().as_ref().and_then(|(names, rule)| {
            names.iter().any(|n| n == name).then(|| {
              call(
                "D",
                vec![
                  Expr::Identifier(name.clone()),
                  id_expr(var),
                  rule.clone(),
                ],
              )
            })
          })
        });
        Ok(carried.unwrap_or(Expr::Integer(0)))
      }
    }

    // Binary operations
    Expr::BinaryOp { op, left, right } => {
      use BinaryOperator as B;
      match op {
        B::Plus => {
          // d/dx[a + b] = d/dx[a] + d/dx[b]
          let da = differentiate(left, var)?;
          let db = differentiate(right, var)?;
          Ok(simplify(plus2(da, db)))
        }
        B::Minus => {
          // d/dx[a - b] = d/dx[a] - d/dx[b]
          let da = differentiate(left, var)?;
          let db = differentiate(right, var)?;
          Ok(simplify(minus2(da, db)))
        }
        B::Times => {
          // A list factor threads over the product (`x/2 {x, y}` is
          // `{x^2/2, x y/2}`); differentiate the threaded list element-wise
          // instead of applying the scalar product rule to the list.
          if let Some(list) = thread_list_product(&[left, right]) {
            return differentiate(&list, var);
          }
          // Product rule: d/dx[a * b] = a' * b + a * b'
          let da = differentiate(left, var)?;
          let db = differentiate(right, var)?;
          Ok(simplify(plus2(
            times2(da, *right.clone()),
            times2(*left.clone(), db),
          )))
        }
        B::Divide => {
          // Rewrite a/b as a * b^(-1) to use power+product rule
          // instead of quotient rule (avoids exponential expression growth)
          if is_constant_wrt(right, var) {
            // d/dx[a / c] = (d/dx a) / c
            // Use times_ast with b^(-1) so integer coefficients cancel
            let da = differentiate(left, var)?;
            let result = crate::functions::math_ast::times_ast(&[
              da,
              pow2(*right.clone(), Expr::Integer(-1)),
            ])
            .unwrap_or_else(|_| {
              div2(
                differentiate(left, var).unwrap_or(Expr::Integer(0)),
                *right.clone(),
              )
            });
            Ok(simplify(result))
          } else if is_constant_wrt(left, var) {
            // d/dx[c / b] = c * d/dx[b^(-1)] = -c * b' / b^2
            let rewritten =
              times2(*left.clone(), pow2(*right.clone(), Expr::Integer(-1)));
            differentiate(&rewritten, var)
          } else {
            // d/dx[a / b] = d/dx[a * b^(-1)] (product rule + power rule)
            let rewritten =
              times2(*left.clone(), pow2(*right.clone(), Expr::Integer(-1)));
            differentiate(&rewritten, var)
          }
        }
        B::Power => {
          // Power rule for x^n: n * x^(n-1) * x'
          // Use Plus[-1, n] to match Wolfram's canonical form (-1 + n)
          if is_constant_wrt(right, var) {
            let df = differentiate(left, var)?;
            Ok(simplify(times2(
              times2(
                *right.clone(),
                pow2(*left.clone(), plus2(Expr::Integer(-1), *right.clone())),
              ),
              df,
            )))
          } else if matches!(left.as_ref(), Expr::Constant(c) if c == "E") {
            // d/dx[E^g(x)] = E^g(x) * g'(x)  (since Log[E] = 1)
            let dg = differentiate(right, var)?;
            Ok(simplify(times2(expr.clone(), dg)))
          } else if is_constant_wrt(left, var) {
            // d/dx[a^g(x)] = a^g(x) * ln(a) * g'(x)
            let dg = differentiate(right, var)?;
            Ok(simplify(times2(
              times2(expr.clone(), call1("Log", *left.clone())),
              dg,
            )))
          } else {
            // General case: d/dx[f(x)^g(x)] = f(x)^g(x) * (g'(x)*Log[f(x)] + g(x)*f'(x)/f(x))
            // This is logarithmic differentiation
            let df = differentiate(left, var)?;
            let dg = differentiate(right, var)?;
            Ok(simplify(times2(
              expr.clone(),
              plus2(
                times2(dg, call1("Log", *left.clone())),
                times2(
                  *right.clone(),
                  times2(df, pow2(*left.clone(), Expr::Integer(-1))),
                ),
              ),
            )))
          }
        }
        _ => Ok(call("D", vec![expr.clone(), id_expr(var)])),
      }
    }

    // Unary minus
    Expr::UnaryOp { op, operand } => {
      if matches!(op, UnaryOperator::Minus) {
        let d = differentiate(operand, var)?;
        Ok(neg1(d))
      } else {
        Ok(call("D", vec![expr.clone(), id_expr(var)]))
      }
    }

    // Function calls
    Expr::FunctionCall { name, args } => {
      match name.as_str() {
        // `List[a, b, ...]` differentiates element-wise. Without this
        // special case, the generic chain rule below produces the
        // unresolved `Derivative[1, ...][List][...]` form, which
        // `Derivative[n][List]` then refuses to fold into a pure
        // function. Apply the same rule the `Expr::List` arm does
        // further down so `Derivative[1][List]` returns `{1}&` and
        // `Derivative[0, 0, 1][List]` returns `{0, 0, 1}&`.
        "List" => {
          let mut diffed: Vec<Expr> = Vec::with_capacity(args.len());
          for a in args {
            diffed.push(differentiate(a, var)?);
          }
          Ok(Expr::List(diffed.into()))
        }
        // `If[cond, a, b]` differentiates branch-by-branch and leaves the
        // condition alone: `D[If[c, a, b], x] = If[c, D[a, x], D[b, x]]`.
        // An `If` that never mentions `x` is a constant: its derivative is
        // plain `0`, not `If[c, 0, 0]`.
        "If" if args.len() >= 2 && is_constant_wrt(expr, var) => {
          Ok(Expr::Integer(0))
        }
        "If" if args.len() >= 2 => {
          let mut out = Vec::with_capacity(args.len());
          out.push(args[0].clone());
          for a in &args[1..] {
            out.push(differentiate(a, var)?);
          }
          Ok(call("If", out))
        }
        // `Piecewise[{{v_i, c_i}, …}, default]`: see `differentiate_piecewise`.
        "Piecewise" if !args.is_empty() => {
          differentiate_piecewise(expr, args, var)
        }
        // `Max`/`Min` of real arguments: the derivative of their piecewise
        // form, as wolframscript gives it (`D[Max[x, 1 - x], x]` is
        // `Piecewise[{{-1, x < 1/2}, {1, x > 1/2}}, Indeterminate]`).
        "Max" | "Min"
          if args.len() >= 2
            && args.iter().any(|a| !is_constant_wrt(a, var))
            && let Ok(expanded @ Expr::FunctionCall { .. }) =
              crate::evaluator::evaluate_function_call_ast(
                "PiecewiseExpand",
                std::slice::from_ref(expr),
              )
            && matches!(&expanded, Expr::FunctionCall { name: pn, .. } if pn == "Piecewise") =>
        {
          differentiate(&expanded, var)
        }
        // SeriesData[var, x0, {coeffs}, nmin, nmax, denom]: differentiate
        // element-wise through the coefficient list and, when the center
        // x0 itself depends on `var`, apply the chain rule on the
        // `(var - x0)^p` factors. The chain-rule contribution at slot
        // `i` is `-((nmin + i + den)/den) * coeffs[i+den] * D[x0, var]`,
        // which both shrinks the coefficient list by `den` slots and
        // drops `nmax` by `den`. Strips leading zero coefficients (and
        // bumps nmin) so e.g. d/da of `1 - a x + a²/2 x²` collapses to
        // `SeriesData[x, 0, {-1, a}, 1, 3, 1]`, and so the F-series
        // identity `D[Series[F[x],{x, g[y], n}], y]` collapses to the
        // empty series `SeriesData[x, g[y], {}, n, n, 1]`.
        "SeriesData" if args.len() == 6 => {
          let coeffs = match &args[2] {
            Expr::List(items) => items.clone(),
            _ => {
              return Ok(call("D", vec![expr.clone(), id_expr(var)]));
            }
          };
          let nmin_val = match &args[3] {
            Expr::Integer(n) => *n,
            _ => 0,
          };
          let nmax_val = match &args[4] {
            Expr::Integer(n) => *n,
            _ => 0,
          };
          let den_val = match &args[5] {
            Expr::Integer(n) => *n,
            _ => 1,
          };
          let center = &args[1];

          // If `var` is the series variable itself, apply the term-by-term
          // power rule for the truncated series:
          //   d/dv [ c_i (v - x0)^((nmin+i)/den) ]
          //     = c_i (nmin+i)/den (v - x0)^((nmin+i-den)/den).
          // The exponents shift down by one integer power, so nmin and nmax
          // each drop by `den` and every coefficient is scaled by its
          // exponent. (Coefficients of a valid SeriesData never depend on the
          // expansion variable, so there is no coefficient-wise term here.)
          if matches!(&args[0], Expr::Identifier(v) if v == var) {
            let mut dcoeffs: Vec<Expr> = Vec::with_capacity(coeffs.len());
            for (i, c) in coeffs.iter().enumerate() {
              let exp_num = nmin_val + i as i128;
              let factor = if den_val == 1 {
                Expr::Integer(exp_num)
              } else {
                call(
                  "Rational",
                  vec![Expr::Integer(exp_num), Expr::Integer(den_val)],
                )
              };
              let term =
                crate::functions::math_ast::times_ast(&[factor, c.clone()])
                  .unwrap_or(Expr::Integer(0));
              dcoeffs.push(simplify(term));
            }
            let mut new_nmin = nmin_val - den_val;
            let new_nmax = nmax_val - den_val;
            // Trim leading zero coefficients (bumping nmin) — e.g. the
            // constant term differentiates to a zero at the lowest power.
            while !dcoeffs.is_empty() && matches!(&dcoeffs[0], Expr::Integer(0))
            {
              dcoeffs.remove(0);
              new_nmin += 1;
            }
            // Trim trailing zero coefficients while keeping nmax.
            while dcoeffs.len() > 1
              && matches!(dcoeffs.last(), Some(Expr::Integer(0)))
            {
              dcoeffs.pop();
            }
            let (out_nmin, out_coeffs) = if dcoeffs.is_empty() {
              (new_nmax, Vec::new())
            } else {
              (new_nmin, dcoeffs)
            };
            let data = vec![
              args[0].clone(),
              args[1].clone(),
              Expr::List(out_coeffs.into()),
              Expr::Integer(out_nmin),
              Expr::Integer(new_nmax),
              Expr::Integer(den_val),
            ];
            return Ok(call("SeriesData", data));
          }

          // First, the element-wise contribution from differentiating
          // each coefficient.
          let mut diffed: Vec<Expr> = Vec::with_capacity(coeffs.len());
          for c in &coeffs {
            diffed.push(simplify(differentiate(c, var)?));
          }

          let center_depends = !is_constant_wrt(center, var);
          let den_step = den_val.max(1) as usize;

          let (mut new_coeffs, new_nmax) =
            if center_depends && coeffs.len() > den_step {
              // Chain-rule shift on (var - x0)^p factors. Shrinks both the
              // coefficient list and `nmax` by `den` slots.
              let dx0 = simplify(differentiate(center, var)?);
              let new_len = coeffs.len() - den_step;
              let mut shifted: Vec<Expr> = Vec::with_capacity(new_len);
              for i in 0..new_len {
                let pow_num = nmin_val + (i as i128) + den_val;
                let power_factor = if den_val == 1 {
                  Expr::Integer(pow_num)
                } else {
                  call(
                    "Rational",
                    vec![Expr::Integer(pow_num), Expr::Integer(den_val)],
                  )
                };
                let next_coeff = coeffs[i + den_step].clone();
                // shift_term = power_factor * next_coeff * dx0
                let shift_term = crate::functions::math_ast::times_ast(&[
                  power_factor,
                  next_coeff,
                  dx0.clone(),
                ])
                .unwrap_or(Expr::Integer(0));
                // new_coeff_i = diffed[i] - shift_term
                let neg_shift = crate::functions::math_ast::times_ast(&[
                  Expr::Integer(-1),
                  shift_term,
                ])
                .unwrap_or(Expr::Integer(0));
                let combined = crate::functions::math_ast::plus_ast(&[
                  diffed[i].clone(),
                  neg_shift,
                ])
                .unwrap_or_else(|_| diffed[i].clone());
                // Run a full evaluation so subterms like `g'[y]*F''[g[y]]
                // - F''[g[y]]*g'[y]` collapse to `0` via Times's canonical
                // ordering (the local `simplify` doesn't always sort
                // commutative factors the same way).
                let canon = crate::evaluator::evaluate_expr_to_expr(&combined)
                  .unwrap_or_else(|_| simplify(combined));
                shifted.push(canon);
              }
              (shifted, nmax_val - den_val)
            } else if center_depends {
              // Center depends on var but coefficient list is too short to
              // shift; the result is just the all-zero series with one
              // less integer power of accuracy.
              (Vec::new(), nmax_val - den_val)
            } else {
              (diffed, nmax_val)
            };

          let mut new_nmin = nmin_val;

          // Treat empty inner SeriesData as structurally zero so leading
          // zero trimming collapses series-of-series correctly.
          let is_zero_expr = |e: &Expr| -> bool {
            matches!(e, Expr::Integer(0))
              || matches!(e, Expr::FunctionCall { name, args }
                          if name == "SeriesData"
                          && args.len() == 6
                          && matches!(&args[2], Expr::List(items)
                                      if items.is_empty()))
          };

          while !new_coeffs.is_empty() && is_zero_expr(&new_coeffs[0]) {
            new_coeffs.remove(0);
            new_nmin += 1;
          }
          while new_coeffs.len() > 1
            && new_coeffs.last().is_some_and(is_zero_expr)
          {
            new_coeffs.pop();
          }
          if new_coeffs.is_empty() {
            if center_depends {
              let data = vec![
                args[0].clone(),
                args[1].clone(),
                Expr::List(vec![].into()),
                Expr::Integer(new_nmax),
                Expr::Integer(new_nmax),
                Expr::Integer(den_val),
              ];
              return Ok(call("SeriesData", data));
            }
            return Ok(Expr::Integer(0));
          }
          let data = vec![
            args[0].clone(),
            args[1].clone(),
            Expr::List(new_coeffs.into()),
            Expr::Integer(new_nmin),
            Expr::Integer(new_nmax),
            Expr::Integer(den_val),
          ];
          Ok(call("SeriesData", data))
        }
        "Sin" if args.len() == 1 => {
          // d/dx[sin(f(x))] = cos(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(call_expr("Cos", args), df)))
        }
        "Cos" if args.len() == 1 => {
          // d/dx[cos(f(x))] = -sin(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(neg1(call_expr("Sin", args)), df)))
        }
        // fDegrees[u] = f[u Degree]: differentiate the radian form.
        "SinDegrees" | "CosDegrees" | "TanDegrees" | "CotDegrees"
        | "SecDegrees" | "CscDegrees"
          if args.len() == 1 =>
        {
          let radians = call1(
            name.trim_end_matches("Degrees"),
            times2(args[0].clone(), Expr::Constant("Degree".to_string())),
          );
          let d = differentiate(&radians, var)?;
          crate::functions::math_ast::from_radian_form(&d)
        }
        "Gudermannian" if args.len() == 1 => {
          // d/dx[gd(f(x))] = Sech[f(x)] * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(call_expr("Sech", args), df)))
        }
        "InverseGudermannian" if args.len() == 1 => {
          // d/dx[gd^-1(f(x))] = Sec[f(x)] * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(call_expr("Sec", args), df)))
        }
        "Haversine" if args.len() == 1 => {
          // d/dx[haversine(f(x))] = Sin[f(x)]/2 * f'(x)
          let df = differentiate(&args[0], var)?;
          let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
          Ok(simplify(times(vec![half, call_expr("Sin", args), df])))
        }
        "Tan" if args.len() == 1 => {
          // d/dx[tan(f(x))] = sec^2(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(
            pow2(call_expr("Sec", args), Expr::Integer(2)),
            df,
          )))
        }
        "Sec" if args.len() == 1 => {
          // d/dx[sec(f(x))] = sec(f(x)) * tan(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(
            times2(call_expr("Sec", args), call_expr("Tan", args)),
            df,
          )))
        }
        "Csc" if args.len() == 1 => {
          // d/dx[csc(f(x))] = -csc(f(x)) * cot(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(
            neg1(times2(call_expr("Csc", args), call_expr("Cot", args))),
            df,
          )))
        }
        "Cot" if args.len() == 1 => {
          // d/dx[cot(f(x))] = -csc^2(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(
            neg1(pow2(call_expr("Csc", args), Expr::Integer(2))),
            df,
          )))
        }
        "Sinh" if args.len() == 1 => {
          // d/dx[sinh(f(x))] = cosh(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(call_expr("Cosh", args), df)))
        }
        "Cosh" if args.len() == 1 => {
          // d/dx[cosh(f(x))] = sinh(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(call_expr("Sinh", args), df)))
        }
        "Tanh" if args.len() == 1 => {
          // d/dx[tanh(f(x))] = sech^2(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(
            pow2(call_expr("Sech", args), Expr::Integer(2)),
            df,
          )))
        }
        "Sech" if args.len() == 1 => {
          // d/dx[sech(f(x))] = -sech(f(x)) * tanh(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(
            neg1(times2(call_expr("Sech", args), call_expr("Tanh", args))),
            df,
          )))
        }
        "Csch" if args.len() == 1 => {
          // d/dx[csch(f(x))] = -coth(f(x)) * csch(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(
            neg1(times2(call_expr("Coth", args), call_expr("Csch", args))),
            df,
          )))
        }
        "Coth" if args.len() == 1 => {
          // d/dx[coth(f(x))] = -csch^2(f(x)) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(
            neg1(pow2(call_expr("Csch", args), Expr::Integer(2))),
            df,
          )))
        }
        "ArcSin" if args.len() == 1 => {
          // d/dx[arcsin(f(x))] = f'(x) / sqrt(1 - f(x)^2)
          let df = differentiate(&args[0], var)?;
          let one_minus_f_sq = plus2(
            Expr::Integer(1),
            neg1(pow2(args[0].clone(), Expr::Integer(2))),
          );
          let sqrt_expr = make_sqrt(one_minus_f_sq);
          Ok(simplify(times2(df, pow(sqrt_expr, Expr::Integer(-1)))))
        }
        "ArcCos" if args.len() == 1 => {
          // d/dx[arccos(f(x))] = -f'(x) / sqrt(1 - f(x)^2)
          let df = differentiate(&args[0], var)?;
          let one_minus_f_sq = plus2(
            Expr::Integer(1),
            neg1(pow2(args[0].clone(), Expr::Integer(2))),
          );
          let sqrt_expr = make_sqrt(one_minus_f_sq);
          Ok(simplify(times2(
            neg1(df),
            pow(sqrt_expr, Expr::Integer(-1)),
          )))
        }
        "ArcTan" if args.len() == 2 => {
          // Two-argument arctangent (angle of the point (u, v)). Apply the
          // chain rule term by term to match Wolfram's form, which keeps the
          // sum of partials rather than a single combined fraction:
          //   d/dx ArcTan[u, v] = (-v/(u^2+v^2)) u' + (u/(u^2+v^2)) v'
          let u = args[0].clone();
          let v = args[1].clone();
          let du = differentiate(&u, var)?;
          let dv = differentiate(&v, var)?;
          let denom = plus2(
            pow2(u.clone(), Expr::Integer(2)),
            pow2(v.clone(), Expr::Integer(2)),
          );
          let inv_denom = pow(denom, Expr::Integer(-1));
          // partial wrt first arg: -v / (u^2 + v^2)
          let d_first = times2(neg1(v), inv_denom.clone());
          // partial wrt second arg: u / (u^2 + v^2)
          let d_second = times2(u, inv_denom);
          let term1 = times2(d_first, du);
          let term2 = times2(d_second, dv);
          // Order the second-argument term first to match Wolfram's output,
          // e.g. ArcTan[u, v]' = u v'/(u^2+v^2) - v u'/(u^2+v^2).
          Ok(simplify(plus2(term2, term1)))
        }
        "ArcTan" if args.len() == 1 => {
          // d/dx[arctan(f(x))] = f'(x) / (1 + f(x)^2)
          let df = differentiate(&args[0], var)?;
          let one_plus_f_sq =
            plus2(Expr::Integer(1), pow2(args[0].clone(), Expr::Integer(2)));
          Ok(simplify(times2(df, pow(one_plus_f_sq, Expr::Integer(-1)))))
        }
        "ArcCot" if args.len() == 1 => {
          // d/dx[arccot(f(x))] = -f'(x) / (1 + f(x)^2)
          let df = differentiate(&args[0], var)?;
          let one_plus_f_sq =
            plus2(Expr::Integer(1), pow2(args[0].clone(), Expr::Integer(2)));
          Ok(simplify(times2(
            neg1(df),
            pow(one_plus_f_sq, Expr::Integer(-1)),
          )))
        }
        "ArcSinh" if args.len() == 1 => {
          // d/dx[arcsinh(f(x))] = f'(x) / sqrt(1 + f(x)^2)
          let df = differentiate(&args[0], var)?;
          let one_plus_f_sq =
            plus2(Expr::Integer(1), pow2(args[0].clone(), Expr::Integer(2)));
          let sqrt_expr = make_sqrt(one_plus_f_sq);
          Ok(simplify(times2(df, pow(sqrt_expr, Expr::Integer(-1)))))
        }
        "ArcCosh" if args.len() == 1 => {
          // d/dx[arccosh(f(x))] = f'(x) / (sqrt(f(x) - 1) * sqrt(f(x) + 1))
          // Using factored form to match Wolfram's branch-cut-aware convention
          let df = differentiate(&args[0], var)?;
          let f_minus_one = plus2(Expr::Integer(-1), args[0].clone());
          let f_plus_one = plus2(Expr::Integer(1), args[0].clone());
          let sqrt_minus = make_sqrt(f_minus_one);
          let sqrt_plus = make_sqrt(f_plus_one);
          // f'(x) / (Sqrt[f-1] * Sqrt[f+1])
          let denom = times2(sqrt_minus, sqrt_plus);
          Ok(simplify(times2(df, pow(denom, Expr::Integer(-1)))))
        }
        "ArcTanh" if args.len() == 1 => {
          // d/dx[arctanh(f(x))] = f'(x) / (1 - f(x)^2)
          let df = differentiate(&args[0], var)?;
          let one_minus_f_sq = plus2(
            Expr::Integer(1),
            neg1(pow2(args[0].clone(), Expr::Integer(2))),
          );
          Ok(simplify(times2(df, pow(one_minus_f_sq, Expr::Integer(-1)))))
        }
        "ArcCoth" if args.len() == 1 => {
          // d/dx[arccoth(f(x))] = f'(x) / (1 - f(x)^2) (same as ArcTanh)
          let df = differentiate(&args[0], var)?;
          let one_minus_f_sq = plus2(
            Expr::Integer(1),
            neg1(pow2(args[0].clone(), Expr::Integer(2))),
          );
          Ok(simplify(times2(df, pow(one_minus_f_sq, Expr::Integer(-1)))))
        }
        "Exp" if args.len() == 1 => {
          // d/dx[e^f(x)] = e^f(x) * f'(x)
          let df = differentiate(&args[0], var)?;
          Ok(simplify(times2(call_expr("Exp", args), df)))
        }
        "Log" if args.len() == 1 => {
          // d/dx[ln(f(x))] = f'(x) * f(x)^(-1)
          let df = differentiate(&args[0], var)?;
          let power_neg_one = pow(args[0].clone(), Expr::Integer(-1));
          if matches!(df, Expr::Integer(1)) {
            Ok(power_neg_one)
          } else {
            crate::functions::math_ast::times_ast(&[df, power_neg_one])
          }
        }
        // Handle evaluated Plus[a, b, ...] (FunctionCall form of +)
        "Plus" if args.len() >= 2 => {
          // Sum all term derivatives at once: folding them pairwise re-walks
          // and re-collects the growing partial sum, quadratic in the terms.
          let terms = args
            .iter()
            .map(|arg| differentiate(arg, var).map(simplify))
            .collect::<Result<Vec<_>, _>>()?;
          crate::functions::math_ast::plus_ast(&terms)
            .or_else(|_| Ok(simplify(plus(terms))))
        }
        // Handle evaluated Times[a, b, ...] (FunctionCall form of *)
        "Times" if args.len() >= 2 => {
          if let Some(list) =
            thread_list_product(&args.iter().collect::<Vec<_>>())
          {
            return differentiate(&list, var);
          }
          // Generalized product rule:
          // D[f1*f2*...*fn, x] = sum_i(f1*...*D[fi]*...*fn)
          // Each term replaces one factor with its derivative.
          let mut sum_terms: Vec<Expr> = Vec::new();
          for i in 0..args.len() {
            let di = differentiate(&args[i], var)?;
            // Skip if derivative is zero (constant factor)
            if matches!(&di, Expr::Integer(0)) {
              continue;
            }
            if let Expr::Real(f) = &di
              && *f == 0.0
            {
              continue;
            }
            // Build the product: all factors with the i-th replaced by its derivative
            let mut product_args: Vec<Expr> = Vec::new();
            for (j, arg) in args.iter().enumerate() {
              if j == i {
                product_args.push(di.clone());
              } else {
                product_args.push(arg.clone());
              }
            }
            // Simplify this individual product term using times_ast
            let term = if product_args.len() == 1 {
              simplify(product_args.remove(0))
            } else {
              crate::functions::math_ast::times_ast(&product_args)?
            };
            if !matches!(&term, Expr::Integer(0)) {
              sum_terms.push(term);
            }
          }

          if sum_terms.is_empty() {
            Ok(Expr::Integer(0))
          } else if sum_terms.len() == 1 {
            Ok(sum_terms.remove(0))
          } else {
            // Combine terms using plus_ast for proper like-term collection
            // without expanding product sub-expressions
            crate::functions::math_ast::plus_ast(&sum_terms)
              .or_else(|_| Ok(plus(sum_terms)))
          }
        }
        // Handle evaluated Power[base, exp] (FunctionCall form of ^)
        "Power" if args.len() == 2 => {
          differentiate(&pow2(args[0].clone(), args[1].clone()), var)
        }
        "Sqrt" if args.len() == 1 => {
          // d/dx[sqrt(f(x))] = f'(x) / (2 * sqrt(f(x)))
          let df = differentiate(&args[0], var)?;
          if matches!(df, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          Ok(simplify(div2(
            df,
            times2(Expr::Integer(2), make_sqrt(args[0].clone())),
          )))
        }
        // Abs[f(x)]: Abs is non-analytic, so wolframscript keeps the derivative
        // as the unevaluated Abs' (Derivative[1][Abs][f]) times the chain-rule
        // factor f', rather than rewriting it to Sign[f]. (Limits over the
        // reals rewrite Abs' back to Sign internally — see abs_deriv_to_sign.)
        "Abs" if args.len() == 1 => {
          let df = differentiate(&args[0], var)?;
          if matches!(df, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let deriv_expr = Expr::CurriedCall {
            func: Box::new(Expr::CurriedCall {
              func: Box::new(call1("Derivative", Expr::Integer(1))),
              args: vec![id_expr("Abs")],
            }),
            args: args.to_vec(),
          };
          if matches!(df, Expr::Integer(1)) {
            Ok(deriv_expr)
          } else {
            Ok(simplify(times2(df, deriv_expr)))
          }
        }
        // RealAbs[f(x)]: d/dx[RealAbs[f]] = f'(x) * f / RealAbs[f]
        // (matching wolframscript's preferred form, which avoids Sign).
        "RealAbs" if args.len() == 1 => {
          let df = differentiate(&args[0], var)?;
          if matches!(df, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          // Build: df * f / RealAbs[f]
          let f = args[0].clone();
          let real_abs = call1("RealAbs", f.clone());
          let f_over_abs = div2(f, real_abs);
          Ok(simplify(times2(df, f_over_abs)))
        }
        // Sign derivative: D[Sign[f(x)], x] = Derivative[1][Sign][f(x)] * f'(x)
        // (Wolfram keeps the unevaluated Sign' instead of 2*DiracDelta[x])
        "Sign" if args.len() == 1 => {
          let df = differentiate(&args[0], var)?;
          if matches!(df, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          // wolframscript keeps the unevaluated Sign' rather than rewriting
          // Sign = Abs' and reporting Abs'' (Derivative[2][Abs]).
          let deriv_expr = Expr::CurriedCall {
            func: Box::new(Expr::CurriedCall {
              func: Box::new(call1("Derivative", Expr::Integer(1))),
              args: vec![id_expr("Sign")],
            }),
            args: args.to_vec(),
          };
          if matches!(df, Expr::Integer(1)) {
            Ok(deriv_expr)
          } else {
            Ok(simplify(times2(df, deriv_expr)))
          }
        }
        // Weierstrass functions of u with fixed invariants g = {g2, g3}:
        //   ℘' is WeierstrassPPrime, ℘'' = 6℘² - g2/2, ζ' = -℘, σ' = σζ.
        "WeierstrassP" | "WeierstrassPPrime" | "WeierstrassZeta"
        | "WeierstrassSigma"
          if args.len() == 2
            && matches!(&args[1], Expr::List(g) if g.len() == 2)
            && is_constant_wrt(&args[1], var) =>
        {
          let du = differentiate(&args[0], var)?;
          if matches!(du, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let wp = || call("WeierstrassP", args.to_vec());
          let derivative = match name.as_str() {
            "WeierstrassP" => call("WeierstrassPPrime", args.to_vec()),
            "WeierstrassPPrime" => {
              let Expr::List(g) = &args[1] else {
                unreachable!()
              };
              plus(vec![
                times2(Expr::Integer(6), pow2(wp(), Expr::Integer(2))),
                times2(make_rational(-1, 2), g[0].clone()),
              ])
            }
            "WeierstrassZeta" => times2(Expr::Integer(-1), wp()),
            _ => times2(
              call("WeierstrassSigma", args.to_vec()),
              call("WeierstrassZeta", args.to_vec()),
            ),
          };
          crate::evaluator::evaluate_expr_to_expr(&times2(du, derivative))
        }
        // Cylinder-function derivatives w.r.t. the argument z:
        //   D[BesselJ/Y/HankelH1/HankelH2[n,z], z] = (F[n-1,z] - F[n+1,z]) / 2
        //   D[BesselI[n,z], z]                    = (I[n-1,z] + I[n+1,z]) / 2
        //   D[BesselK[n,z], z]                    = -(K[n-1,z] + K[n+1,z]) / 2
        "BesselJ" | "BesselY" | "BesselI" | "BesselK" | "HankelH1"
        | "HankelH2"
          if args.len() == 2 =>
        {
          let dn = differentiate(&args[0], var)?;
          let dz = differentiate(&args[1], var)?;
          if matches!(dn, Expr::Integer(0)) && matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          if !matches!(dn, Expr::Integer(0)) {
            // Derivative w.r.t. order: leave unevaluated
            return Ok(call("D", vec![expr.clone(), id_expr(var)]));
          }
          // Use plus_ast for canonical ordering: n-1 → Plus[-1, n], n+1 → Plus[1, n]
          let n_minus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(-1),
            args[0].clone(),
          ])
          .unwrap_or_else(|_| {
            simplify(minus2(args[0].clone(), Expr::Integer(1)))
          });
          let n_plus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(1),
            args[0].clone(),
          ])
          .unwrap_or_else(|_| {
            simplify(plus2(args[0].clone(), Expr::Integer(1)))
          });
          // Evaluate the neighbor orders so a concrete n resolves its
          // negative-order symmetry (e.g. BesselK[-1, z] -> BesselK[1, z]).
          let f_nm1 =
            crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
              name: name.clone(),
              args: vec![n_minus_1, args[1].clone()].into(),
            })?;
          let f_np1 =
            crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
              name: name.clone(),
              args: vec![n_plus_1, args[1].clone()].into(),
            })?;
          // BesselI adds the neighbors; BesselK adds and negates; the rest
          // (J, Y, HankelH1, HankelH2) subtract.
          let numer = match name.as_str() {
            "BesselI" => simplify(plus2(f_nm1, f_np1)),
            "BesselK" => {
              simplify(times2(Expr::Integer(-1), plus2(f_nm1, f_np1)))
            }
            _ => simplify(minus2(f_nm1, f_np1)),
          };
          let half_diff = div2(numer, Expr::Integer(2));
          // Chain rule: multiply by dz
          if matches!(dz, Expr::Integer(1)) {
            Ok(half_diff)
          } else {
            Ok(simplify(times2(dz, half_diff)))
          }
        }
        // ExpIntegralEi[z]: D[ExpIntegralEi[z], z] = E^z / z
        "ExpIntegralEi" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let exp_z = pow2(const_expr("E"), args[0].clone());
          let result = simplify(div2(exp_z, args[0].clone()));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // Sinc[z]: D[Sinc[z], z] = Cos[z]/z - Sin[z]/z^2, written out as
        // wolframscript does.
        "Sinc" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let z = args[0].clone();
          let derivative = crate::evaluator::evaluate_expr_to_expr(&plus2(
            div2(call1("Cos", z.clone()), z.clone()),
            times2(
              Expr::Integer(-1),
              div2(call1("Sin", z.clone()), pow2(z, Expr::Integer(2))),
            ),
          ))?;
          if matches!(dz, Expr::Integer(1)) {
            Ok(derivative)
          } else {
            Ok(simplify(times2(dz, derivative)))
          }
        }
        // SinIntegral[z]: D[SinIntegral[z], z] = Sinc[z] * z'. Wolfram prints
        // the derivative with the named Sinc rather than Sin[z]/z.
        "SinIntegral" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let sinc = call1("Sinc", args[0].clone());
          if matches!(dz, Expr::Integer(1)) {
            Ok(sinc)
          } else {
            Ok(simplify(times2(dz, sinc)))
          }
        }
        // PolyLog[n, z]: D[_, z] = PolyLog[n-1, z] / z.
        "PolyLog" if args.len() == 2 => {
          let dn = differentiate(&args[0], var)?;
          let dz = differentiate(&args[1], var)?;
          if matches!(dn, Expr::Integer(0)) && matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          if !matches!(dn, Expr::Integer(0)) {
            return Ok(call("D", vec![expr.clone(), id_expr(var)]));
          }
          let n_minus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(-1),
            args[0].clone(),
          ])?;
          let pl = crate::evaluator::evaluate_expr_to_expr(&call(
            "PolyLog",
            vec![n_minus_1, args[1].clone()],
          ))?;
          let result = simplify(div2(pl, args[1].clone()));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // PolyLog[n, p, z]: D[_, z] = PolyLog[n-1, p, z] / z.
        "PolyLog" if args.len() == 3 => {
          let dn = differentiate(&args[0], var)?;
          let dp = differentiate(&args[1], var)?;
          let dz = differentiate(&args[2], var)?;
          let zero = |e: &Expr| matches!(e, Expr::Integer(0));
          if zero(&dn) && zero(&dp) && zero(&dz) {
            return Ok(Expr::Integer(0));
          }
          if !zero(&dn) || !zero(&dp) {
            return Ok(call("D", vec![expr.clone(), id_expr(var)]));
          }
          let n_minus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(-1),
            args[0].clone(),
          ])?;
          let pl = crate::evaluator::evaluate_expr_to_expr(&call(
            "PolyLog",
            vec![n_minus_1, args[1].clone(), args[2].clone()],
          ))?;
          let result = simplify(div2(pl, args[2].clone()));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // ExpIntegralE[n, z]: D[_, z] = -ExpIntegralE[n-1, z].
        "ExpIntegralE" if args.len() == 2 => {
          let dn = differentiate(&args[0], var)?;
          let dz = differentiate(&args[1], var)?;
          if matches!(dn, Expr::Integer(0)) && matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          if !matches!(dn, Expr::Integer(0)) {
            return Ok(call("D", vec![expr.clone(), id_expr(var)]));
          }
          let n_minus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(-1),
            args[0].clone(),
          ])?;
          let neg_e = crate::evaluator::evaluate_expr_to_expr(&times(vec![
            Expr::Integer(-1),
            call("ExpIntegralE", vec![n_minus_1, args[1].clone()]),
          ]))?;
          if matches!(dz, Expr::Integer(1)) {
            Ok(neg_e)
          } else {
            Ok(simplify(times2(dz, neg_e)))
          }
        }
        // AiryAiPrime[z] -> z AiryAi[z], AiryBiPrime[z] -> z AiryBi[z] (the
        // Airy ODE y'' = z y), each times z'.
        "AiryAiPrime" | "AiryBiPrime" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let base = if name == "AiryAiPrime" {
            "AiryAi"
          } else {
            "AiryBi"
          };
          let result =
            simplify(times2(args[0].clone(), call1(base, args[0].clone())));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // MathieuC[a, q, z] -> MathieuCPrime[a, q, z] z' (likewise for
        // MathieuS); the primes follow from Mathieu's equation
        // y'' = (2 q Cos[2 z] - a) y. Only for characteristic values and
        // parameters free of the variable.
        "MathieuC" | "MathieuS" | "MathieuCPrime" | "MathieuSPrime"
          if args.len() == 3
            && is_constant_wrt(&args[0], var)
            && is_constant_wrt(&args[1], var) =>
        {
          let dz = differentiate(&args[2], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let result = match name.as_str() {
            "MathieuC" => call_expr("MathieuCPrime", args),
            "MathieuS" => call_expr("MathieuSPrime", args),
            prime => {
              let base = if prime == "MathieuCPrime" {
                "MathieuC"
              } else {
                "MathieuS"
              };
              let factor =
                crate::evaluator::evaluate_expr_to_expr(&plus(vec![
                  times(vec![Expr::Integer(-1), args[0].clone()]),
                  times(vec![
                    Expr::Integer(2),
                    args[1].clone(),
                    call1(
                      "Cos",
                      times(vec![Expr::Integer(2), args[2].clone()]),
                    ),
                  ]),
                ]))?;
              times2(factor, call_expr(base, args))
            }
          };
          Ok(if matches!(dz, Expr::Integer(1)) {
            simplify(result)
          } else {
            simplify(times2(dz, result))
          })
        }
        // CosIntegral[z] -> Cos[z]/z, SinhIntegral[z] -> Sinh[z]/z,
        // CoshIntegral[z] -> Cosh[z]/z, each times z'.
        "CosIntegral" | "SinhIntegral" | "CoshIntegral" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let head = match name.as_str() {
            "CosIntegral" => "Cos",
            "SinhIntegral" => "Sinh",
            _ => "Cosh",
          };
          let f = call1(head, args[0].clone());
          let result = simplify(div2(f, args[0].clone()));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // Complete elliptic integrals and EllipticPi[n, m] w.r.t. the
        // parameter m (the closed forms WL returns), times m':
        //   EllipticK'[m] = (EllipticE[m] - (1 - m) EllipticK[m])/(2 (1 - m) m)
        //   EllipticE'[m] = (EllipticE[m] - EllipticK[m])/(2 m)
        // A derivative of EllipticPi w.r.t. its characteristic n is left
        // unevaluated.
        "EllipticK" | "EllipticE" if args.len() == 1 => {
          let dm = differentiate(&args[0], var)?;
          if matches!(dm, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let template = if name == "EllipticK" {
            "(EllipticE[m$Ell] - (1 - m$Ell)*EllipticK[m$Ell])/(2*(1 - m$Ell)*m$Ell)"
          } else {
            "(EllipticE[m$Ell] - EllipticK[m$Ell])/(2*m$Ell)"
          };
          elliptic_parameter_derivative(template, None, &args[0], dm)
        }
        "EllipticPi" if args.len() == 2 => {
          let dn = differentiate(&args[0], var)?;
          let dm = differentiate(&args[1], var)?;
          if matches!(dn, Expr::Integer(0)) && matches!(dm, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          if !matches!(dn, Expr::Integer(0)) {
            return Ok(call("D", vec![expr.clone(), id_expr(var)]));
          }
          elliptic_parameter_derivative(
            "(EllipticE[m$Ell]/(-1 + m$Ell) + EllipticPi[p$Ell, m$Ell])/(2*(-m$Ell + p$Ell))",
            Some(&args[0]),
            &args[1],
            dm,
          )
        }
        // Incomplete elliptic integrals w.r.t. the amplitude phi:
        //   D[EllipticF[phi, m], phi] = 1 / Sqrt[1 - m Sin[phi]^2]
        //   D[EllipticE[phi, m], phi] = Sqrt[1 - m Sin[phi]^2]
        // and w.r.t. the parameter m:
        //   D[EllipticE[phi, m], m] = (EllipticE[phi, m] - EllipticF[phi, m])/(2 m)
        //   D[EllipticF[phi, m], m] = -EllipticE[phi, m]/(2 (-1 + m) m)
        //     - EllipticF[phi, m]/(2 m)
        //     + Sin[2 phi]/(4 (-1 + m) Sqrt[1 - m Sin[phi]^2])
        "EllipticF" | "EllipticE" if args.len() == 2 => {
          let dphi = differentiate(&args[0], var)?;
          let dm = differentiate(&args[1], var)?;
          if matches!(dphi, Expr::Integer(0)) && matches!(dm, Expr::Integer(0))
          {
            return Ok(Expr::Integer(0));
          }
          if !matches!(dm, Expr::Integer(0)) {
            let template = if name == "EllipticE" {
              "(EllipticE[p$Ell, m$Ell] - EllipticF[p$Ell, m$Ell])/(2*m$Ell)"
            } else {
              "-1/2*EllipticE[p$Ell, m$Ell]/((-1 + m$Ell)*m$Ell) - EllipticF[p$Ell, m$Ell]/(2*m$Ell) + Sin[2*p$Ell]/(4*(-1 + m$Ell)*Sqrt[1 - m$Ell*Sin[p$Ell]^2])"
            };
            let m_part = elliptic_parameter_derivative(
              template,
              Some(&args[0]),
              &args[1],
              dm,
            )?;
            if matches!(dphi, Expr::Integer(0)) {
              return Ok(m_part);
            }
            // Both arguments depend on var: add the amplitude part.
            let phi_only = call(
              name,
              vec![args[0].clone(), Expr::Identifier("m$EllFixed".to_string())],
            );
            let phi_part = crate::syntax::substitute_variable(
              &differentiate(&phi_only, var)?,
              "m$EllFixed",
              &args[1],
            );
            return crate::evaluator::evaluate_expr_to_expr(&call(
              "Plus",
              vec![phi_part, m_part],
            ));
          }
          // 1 - m Sin[phi]^2
          let inner = crate::evaluator::evaluate_expr_to_expr(&minus2(
            Expr::Integer(1),
            times2(
              args[1].clone(),
              pow2(call1("Sin", args[0].clone()), Expr::Integer(2)),
            ),
          ))
          .unwrap_or_else(|_| args[0].clone());
          let sqrt = call1("Sqrt", inner);
          let deriv = if name == "EllipticF" {
            div2(Expr::Integer(1), sqrt)
          } else {
            sqrt
          };
          if matches!(dphi, Expr::Integer(1)) {
            Ok(deriv)
          } else {
            Ok(simplify(times2(dphi, deriv)))
          }
        }
        // FresnelS[z]: D = Sin[(Pi z^2)/2] * z'
        // FresnelC[z]: D = Cos[(Pi z^2)/2] * z'
        "FresnelS" | "FresnelC" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          // (Pi * z^2) / 2, evaluated so a compound argument's square expands.
          let inner = crate::evaluator::evaluate_expr_to_expr(&div2(
            times2(const_expr("Pi"), pow2(args[0].clone(), Expr::Integer(2))),
            Expr::Integer(2),
          ))
          .unwrap_or_else(|_| args[0].clone());
          let outer_head = if name == "FresnelS" { "Sin" } else { "Cos" };
          let g = call1(outer_head, inner);
          Ok(if matches!(dz, Expr::Integer(1)) {
            simplify(g)
          } else {
            simplify(times2(g, dz))
          })
        }
        // LogGamma[z]: D = PolyGamma[0, z] * z'
        // LogIntegral[z]: D = z' / Log[z]
        // AiryAi[z]: D = AiryAiPrime[z] * z'; AiryBi[z]: D = AiryBiPrime[z] * z'
        "LogGamma" | "LogIntegral" | "AiryAi" | "AiryBi" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let g = match name.as_str() {
            "LogGamma" => {
              call("PolyGamma", vec![Expr::Integer(0), args[0].clone()])
            }
            "LogIntegral" => {
              pow(call1("Log", args[0].clone()), Expr::Integer(-1))
            }
            "AiryAi" => call_expr("AiryAiPrime", args),
            _ => call_expr("AiryBiPrime", args),
          };
          Ok(if matches!(dz, Expr::Integer(1)) {
            simplify(g)
          } else {
            simplify(times2(dz, g))
          })
        }
        // PolyGamma[z] = PolyGamma[0, z] (digamma): D = PolyGamma[1, z] z'
        "PolyGamma" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let g = call("PolyGamma", vec![Expr::Integer(1), args[0].clone()]);
          Ok(if matches!(dz, Expr::Integer(1)) {
            simplify(g)
          } else {
            simplify(times2(dz, g))
          })
        }
        // PolyGamma[n, z], n free of var: D[PolyGamma[n, z], z] =
        //   PolyGamma[n + 1, z] z'. When n depends on var there is no
        //   elementary form, so this arm only matches for constant n.
        "PolyGamma" if args.len() == 2 && is_constant_wrt(&args[0], var) => {
          let dz = differentiate(&args[1], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          // n + 1, canonically ordered (1 + n for symbolic n, k+1 for integer k)
          let n_plus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(1),
            args[0].clone(),
          ])
          .unwrap_or_else(|_| {
            simplify(plus2(args[0].clone(), Expr::Integer(1)))
          });
          let g = call("PolyGamma", vec![n_plus_1, args[1].clone()]);
          Ok(if matches!(dz, Expr::Integer(1)) {
            simplify(g)
          } else {
            simplify(times2(dz, g))
          })
        }
        // Beta[z, a, b] (incomplete Beta), a and b free of var:
        //   D[Beta[z, a, b], z] = z^(a-1) (1-z)^(b-1) z'
        "Beta"
          if args.len() == 3
            && is_constant_wrt(&args[1], var)
            && is_constant_wrt(&args[2], var) =>
        {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let z = &args[0];
          // z^(a-1)
          let a_minus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(-1),
            args[1].clone(),
          ])
          .unwrap_or_else(|_| args[1].clone());
          let z_pow = pow2(z.clone(), a_minus_1);
          // (1-z)^(b-1)
          let b_minus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(-1),
            args[2].clone(),
          ])
          .unwrap_or_else(|_| args[2].clone());
          let one_minus_z = simplify(minus2(Expr::Integer(1), z.clone()));
          let omz_pow = pow2(one_minus_z, b_minus_1);
          // Wolfram orders the (1-z) factor before the z factor; build the
          // product directly in that order rather than through the canonical
          // Times sorter (which would put the bare-symbol power first).
          let g = times2(omz_pow, z_pow);
          Ok(if matches!(dz, Expr::Integer(1)) {
            g
          } else {
            simplify(times2(dz, g))
          })
        }
        // Hypergeometric1F1[a, b, z], a and b free of var:
        //   D = (a/b) Hypergeometric1F1[a+1, b+1, z] z'
        "Hypergeometric1F1"
          if args.len() == 3
            && is_constant_wrt(&args[0], var)
            && is_constant_wrt(&args[1], var) =>
        {
          let dz = differentiate(&args[2], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let a_plus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(1),
            args[0].clone(),
          ])
          .unwrap_or_else(|_| args[0].clone());
          let b_plus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(1),
            args[1].clone(),
          ])
          .unwrap_or_else(|_| args[1].clone());
          let f = call(
            "Hypergeometric1F1",
            vec![a_plus_1, b_plus_1, args[2].clone()],
          );
          // (a * F) / b
          let g =
            simplify(div2(times(vec![args[0].clone(), f]), args[1].clone()));
          Ok(if matches!(dz, Expr::Integer(1)) {
            g
          } else {
            simplify(times2(dz, g))
          })
        }
        // Hypergeometric2F1[a, b, c, z], a, b, c free of var:
        //   D = (a b / c) Hypergeometric2F1[a+1, b+1, c+1, z] z'
        "Hypergeometric2F1"
          if args.len() == 4
            && is_constant_wrt(&args[0], var)
            && is_constant_wrt(&args[1], var)
            && is_constant_wrt(&args[2], var) =>
        {
          let dz = differentiate(&args[3], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let a_plus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(1),
            args[0].clone(),
          ])
          .unwrap_or_else(|_| args[0].clone());
          let b_plus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(1),
            args[1].clone(),
          ])
          .unwrap_or_else(|_| args[1].clone());
          let c_plus_1 = crate::functions::math_ast::plus_ast(&[
            Expr::Integer(1),
            args[2].clone(),
          ])
          .unwrap_or_else(|_| args[2].clone());
          let f = call(
            "Hypergeometric2F1",
            vec![a_plus_1, b_plus_1, c_plus_1, args[3].clone()],
          );
          // (a * b * F) / c
          let g = simplify(div2(
            times(vec![args[0].clone(), args[1].clone(), f]),
            args[2].clone(),
          ));
          Ok(if matches!(dz, Expr::Integer(1)) {
            g
          } else {
            simplify(times2(dz, g))
          })
        }
        // InverseErf[z]:  D = (Sqrt[Pi]/2) E^(InverseErf[z]^2) z'
        // InverseErfc[z]: D = -(Sqrt[Pi]/2) E^(InverseErfc[z]^2) z'
        "InverseErf" | "InverseErfc" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          // E^(F[z]^2) * Sqrt[Pi] / 2.
          let f_sq = pow2(
            Expr::FunctionCall {
              name: name.clone(),
              args: args.clone(),
            },
            Expr::Integer(2),
          );
          let core = div2(
            times(vec![
              pow2(const_expr("E"), f_sq),
              call1("Sqrt", const_expr("Pi")),
            ]),
            Expr::Integer(2),
          );
          // InverseErfc carries an overall minus sign.
          let g = if name == "InverseErf" {
            core
          } else {
            neg1(core)
          };
          Ok(if matches!(dz, Expr::Integer(1)) {
            simplify(g)
          } else {
            simplify(times2(dz, g))
          })
        }
        // Gamma[z]: D[Gamma[z], z] = Gamma[z] * PolyGamma[0, z]
        "Gamma" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let result = simplify(times2(
            call_expr("Gamma", args),
            call("PolyGamma", vec![Expr::Integer(0), args[0].clone()]),
          ));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // Factorial[z] = Gamma[1 + z], so
        //   D[z!, z] = Gamma[1 + z] PolyGamma[0, 1 + z] z'.
        // (wolframscript keeps the Gamma[1 + z] form rather than z! here.)
        "Factorial" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let one_plus_z = simplify(plus2(Expr::Integer(1), args[0].clone()));
          let result = simplify(times2(
            call1("Gamma", one_plus_z.clone()),
            call("PolyGamma", vec![Expr::Integer(0), one_plus_z]),
          ));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // Gamma[a, z] (upper incomplete), a free of var:
        //   d/dvar Gamma[a, z] = -z^(a-1) E^(-z) z'
        // When a depends on var the derivative needs the ∂/∂a term (a
        // MeijerG expression), so this arm only matches for constant a and
        // otherwise falls through to the generic handler.
        "Gamma" if args.len() == 2 && is_constant_wrt(&args[0], var) => {
          let dz = differentiate(&args[1], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let a = &args[0];
          let z = &args[1];
          // z^(a-1)
          let z_pow = pow2(z.clone(), minus2(a.clone(), Expr::Integer(1)));
          // E^(-z)
          let exp_neg_z = pow2(const_expr("E"), neg1(z.clone()));
          // -z^(a-1) E^(-z), times z' (chain rule).
          let core = neg1(times2(z_pow, exp_neg_z));
          let full = if matches!(dz, Expr::Integer(1)) {
            core
          } else {
            times2(dz, core)
          };
          crate::evaluator::evaluate_expr_to_expr(&full)
        }
        // Gamma[a, z0, z1] = Gamma[a, z0] - Gamma[a, z1], a free of var:
        // differentiate the difference so the two-argument rule applies.
        "Gamma" if args.len() == 3 && is_constant_wrt(&args[0], var) => {
          let diff = minus2(
            call("Gamma", vec![args[0].clone(), args[1].clone()]),
            call("Gamma", vec![args[0].clone(), args[2].clone()]),
          );
          let d = differentiate(&diff, var)?;
          crate::evaluator::evaluate_expr_to_expr(&d)
        }
        // GammaRegularized[a, z] = Gamma[a, z]/Gamma[a] and
        // GammaRegularized[a, z0, z1] = (Gamma[a, z0] - Gamma[a, z1])/Gamma[a],
        // a free of var: differentiate those through the Gamma rules above.
        "GammaRegularized"
          if (args.len() == 2 || args.len() == 3)
            && is_constant_wrt(&args[0], var) =>
        {
          let upper =
            |z: &Expr| call("Gamma", vec![args[0].clone(), z.clone()]);
          let numerator = if args.len() == 2 {
            upper(&args[1])
          } else {
            minus2(upper(&args[1]), upper(&args[2]))
          };
          let d = differentiate(&numerator, var)?;
          crate::evaluator::evaluate_expr_to_expr(&div2(
            d,
            call("Gamma", vec![args[0].clone()]),
          ))
        }
        // BetaRegularized[z, a, b] (a, b free of var):
        //   d/dvar = (1 - z)^(b-1) z^(a-1) / Beta[a, b] z';
        // BetaRegularized[z0, z1, a, b] is the difference of two of those.
        "BetaRegularized"
          if (args.len() == 3 || args.len() == 4)
            && args[args.len() - 2..]
              .iter()
              .all(|p| is_constant_wrt(p, var)) =>
        {
          let (a, b) = (&args[args.len() - 2], &args[args.len() - 1]);
          let density = |z: &Expr| -> Result<Expr, InterpreterError> {
            let dz = differentiate(z, var)?;
            Ok(times2(
              dz,
              div2(
                times2(
                  pow2(
                    minus2(Expr::Integer(1), z.clone()),
                    minus2(b.clone(), Expr::Integer(1)),
                  ),
                  pow2(z.clone(), minus2(a.clone(), Expr::Integer(1))),
                ),
                call("Beta", vec![a.clone(), b.clone()]),
              ),
            ))
          };
          let d = if args.len() == 3 {
            density(&args[0])?
          } else {
            minus2(density(&args[1])?, density(&args[0])?)
          };
          crate::evaluator::evaluate_expr_to_expr(&d)
        }
        // RealSign[u]: D[RealSign[u], u] = Piecewise[{{0, u != 0}}, Indeterminate]
        "RealSign" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let result = call(
            "Piecewise",
            vec![
              Expr::List(
                vec![Expr::List(
                  vec![
                    Expr::Integer(0),
                    Expr::Comparison {
                      operands: vec![args[0].clone(), Expr::Integer(0)],
                      operators: vec![ComparisonOp::NotEqual],
                    },
                  ]
                  .into(),
                )]
                .into(),
              ),
              id_expr("Indeterminate"),
            ],
          );
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // KroneckerDelta is 0 away from the discrete coincidence locus and has
        // zero derivative everywhere it is defined, so D[KroneckerDelta[…], x] = 0.
        "KroneckerDelta" => Ok(Expr::Integer(0)),
        // Floor/Ceiling are locally constant with a jump at the integers:
        //   D[Floor[u], x]   = D[u, x] Piecewise[{{0, u > Floor[u]}},   Indeterminate]
        //   D[Ceiling[u], x] = D[u, x] Piecewise[{{0, u < Ceiling[u]}}, Indeterminate]
        // (0 off the jumps, Indeterminate on them).
        "Floor" | "Ceiling" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let step_call = Expr::FunctionCall {
            name: name.clone(),
            args: vec![args[0].clone()].into(),
          };
          let cmp_op = if name == "Floor" {
            ComparisonOp::Greater
          } else {
            ComparisonOp::Less
          };
          let cond = Expr::Comparison {
            operands: vec![args[0].clone(), step_call],
            operators: vec![cmp_op],
          };
          let pw = call(
            "Piecewise",
            vec![
              Expr::List(
                vec![Expr::List(vec![Expr::Integer(0), cond].into())].into(),
              ),
              id_expr("Indeterminate"),
            ],
          );
          Ok(simplify(times2(dz, pw)))
        }
        // UnitStep[x]: D[UnitStep[x], x] = Piecewise[{{Indeterminate, x == 0}}, 0]
        // HeavisideTheta[z]: D[HeavisideTheta[z], z] = DiracDelta[z], with the
        // chain rule for a composite argument: D[HeavisideTheta[u], x] =
        // DiracDelta[u] D[u, x]. (Distinct from UnitStep, whose derivative is
        // the Piecewise below.)
        "HeavisideTheta" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          // Evaluate DiracDelta[u] so the scaling law folds a constant factor
          // (e.g. DiracDelta[2 x] -> DiracDelta[x]/2, giving the WL-canonical
          // D[HeavisideTheta[2 x], x] = DiracDelta[x]).
          let raw_dirac = call1("DiracDelta", args[0].clone());
          let dirac = crate::evaluator::evaluate_expr_to_expr(&raw_dirac)
            .unwrap_or(raw_dirac);
          Ok(simplify(times2(dz, dirac)))
        }
        "UnitStep" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let result = call(
            "Piecewise",
            vec![
              Expr::List(
                vec![Expr::List(
                  vec![
                    id_expr("Indeterminate"),
                    Expr::Comparison {
                      operands: vec![args[0].clone(), Expr::Integer(0)],
                      operators: vec![ComparisonOp::Equal],
                    },
                  ]
                  .into(),
                )]
                .into(),
              ),
              Expr::Integer(0),
            ],
          );
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // Ramp[z]: D[Ramp[z], z] = Piecewise[{{0, z<0}, {1, z>0}}, Indeterminate]
        // (Ramp is flat below 0, the identity above, with a corner at 0).
        "Ramp" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let clause = |val: Expr, op: ComparisonOp| {
            Expr::List(
              vec![
                val,
                Expr::Comparison {
                  operands: vec![args[0].clone(), Expr::Integer(0)],
                  operators: vec![op],
                },
              ]
              .into(),
            )
          };
          let result = call(
            "Piecewise",
            vec![
              Expr::List(
                vec![
                  clause(Expr::Integer(0), ComparisonOp::Less),
                  clause(Expr::Integer(1), ComparisonOp::Greater),
                ]
                .into(),
              ),
              id_expr("Indeterminate"),
            ],
          );
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // Erf[z0, z1] = Erf[z1] - Erf[z0]: differentiate the difference so
        // the one-argument rule supplies each term's derivative.
        "Erf" if args.len() == 2 => {
          let diff = minus2(
            call1("Erf", args[1].clone()),
            call1("Erf", args[0].clone()),
          );
          differentiate(&diff, var)
        }
        // Erf[z]: D[Erf[z], z] = 2*E^(-z^2)/Sqrt[Pi]
        "Erf" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let z_sq = pow2(args[0].clone(), Expr::Integer(2));
          let exp_neg_z2 = pow2(const_expr("E"), neg1(z_sq));
          let two_over_sqrt_pi =
            div2(Expr::Integer(2), make_sqrt(const_expr("Pi")));
          let result = simplify(times2(two_over_sqrt_pi, exp_neg_z2));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // Erfc[z]: D[Erfc[z], z] = -2*E^(-z^2)/Sqrt[Pi]
        "Erfc" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let z_sq = pow2(args[0].clone(), Expr::Integer(2));
          let neg_exp_neg_z2 = neg1(pow2(const_expr("E"), neg1(z_sq)));
          let two_over_sqrt_pi =
            div2(Expr::Integer(2), make_sqrt(const_expr("Pi")));
          let result = simplify(times2(two_over_sqrt_pi, neg_exp_neg_z2));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // Erfi[z]: D[Erfi[z], z] = 2*E^(z^2)/Sqrt[Pi]
        "Erfi" if args.len() == 1 => {
          let dz = differentiate(&args[0], var)?;
          if matches!(dz, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          let z_sq = pow2(args[0].clone(), Expr::Integer(2));
          let exp_z2 = pow2(const_expr("E"), z_sq);
          let two_over_sqrt_pi =
            div2(Expr::Integer(2), make_sqrt(const_expr("Pi")));
          let result = simplify(times2(two_over_sqrt_pi, exp_z2));
          if matches!(dz, Expr::Integer(1)) {
            Ok(result)
          } else {
            Ok(simplify(times2(dz, result)))
          }
        }
        // Handle Rational[n, d] as constant
        "Rational" if args.len() == 2 => Ok(Expr::Integer(0)),
        // Handle Integrate[f, {t, a, b}] via Leibniz integral rule
        "Integrate" if args.len() == 2 => {
          if let Expr::List(spec) = &args[1]
            && spec.len() == 3
          {
            // D[Integrate[f[t, x], {t, a(x), b(x)}], x]
            //   = Integrate[∂f/∂x, {t, a(x), b(x)}]
            //     + f[b(x), x] * b'(x)
            //     - f[a(x), x] * a'(x)
            let integrand = &args[0];
            let int_var = &spec[0];
            let lo = &spec[1];
            let hi = &spec[2];

            let int_var_name = match int_var {
              Expr::Identifier(n) => n.as_str(),
              _ => "",
            };

            let da = differentiate(lo, var)?;
            let db = differentiate(hi, var)?;

            // Substitute integration variable with upper/lower bound in integrand
            let f_at_hi = if int_var_name.is_empty() {
              integrand.clone()
            } else {
              crate::syntax::substitute_variable(integrand, int_var_name, hi)
            };
            let f_at_lo = if int_var_name.is_empty() {
              integrand.clone()
            } else {
              crate::syntax::substitute_variable(integrand, int_var_name, lo)
            };

            let mut terms: Vec<Expr> = Vec::new();

            // Inside-integral term: Integrate[∂f/∂x, {t, a(x), b(x)}].
            // Only include when the integrand actually depends on `var`,
            // since otherwise the partial is identically 0.
            if !is_constant_wrt(integrand, var) {
              let inner_deriv = differentiate(integrand, var)?;
              if !matches!(inner_deriv, Expr::Integer(0)) {
                terms.push(call(
                  "Integrate",
                  vec![
                    inner_deriv,
                    Expr::List(
                      vec![int_var.clone(), lo.clone(), hi.clone()].into(),
                    ),
                  ],
                ));
              }
            }

            // f[b(x)] * b'(x) term
            if !matches!(db, Expr::Integer(0)) {
              let term = if matches!(db, Expr::Integer(1)) {
                simplify(f_at_hi)
              } else {
                simplify(times2(simplify(f_at_hi), db))
              };
              terms.push(term);
            }
            // -f[a(x)] * a'(x) term
            if !matches!(da, Expr::Integer(0)) {
              let term = if matches!(da, Expr::Integer(1)) {
                simplify(f_at_lo)
              } else {
                simplify(times2(simplify(f_at_lo), da))
              };
              terms.push(neg1(term));
            }

            if terms.is_empty() {
              Ok(Expr::Integer(0))
            } else if terms.len() == 1 {
              Ok(simplify(terms.remove(0)))
            } else {
              let mut result = terms[0].clone();
              for t in terms.iter().skip(1) {
                result = plus2(result, t.clone());
              }
              Ok(simplify(result))
            }
          } else {
            // Indefinite integral Integrate[g, t]. With the integration
            // variable t:
            //   D[Integrate[g, t], t] = g          (fundamental theorem), and
            //   D[Integrate[g, t], x] = Integrate[D[g, x], t]
            //                                       (differentiation under the
            //                                        integral sign).
            let int_var = match &args[1] {
              Expr::Identifier(n) => Some(n.clone()),
              Expr::List(s) if s.len() == 1 => match &s[0] {
                Expr::Identifier(n) => Some(n.clone()),
                _ => None,
              },
              _ => None,
            };
            match int_var {
              Some(iv) if iv == var => Ok(args[0].clone()),
              Some(iv) => {
                let dg = differentiate(&args[0], var)?;
                crate::evaluator::evaluate_expr_to_expr(&call(
                  "Integrate",
                  vec![dg, Expr::Identifier(iv)],
                ))
              }
              None => Ok(call("D", vec![expr.clone(), id_expr(var)])),
            }
          }
        }
        // Flattened Derivative[n, f, x]: this is the evaluated form of
        // Derivative[n][f][x] (n-th derivative of f at x).
        // D[Derivative[n, f, x], x] = Derivative[n+1][f][x] * D[x, x]
        // via chain rule, where D[x,x] = 1 for simple variable.
        "Derivative" if args.len() == 3 => {
          if is_constant_wrt(expr, var) {
            return Ok(Expr::Integer(0));
          }
          let order = &args[0];
          let func = &args[1];
          let inner = &args[2];
          let d_inner = differentiate(inner, var)?;
          if matches!(d_inner, Expr::Integer(0)) {
            return Ok(Expr::Integer(0));
          }
          // Build Derivative[n+1][f][x]
          let new_order = if let Expr::Integer(k) = order {
            Expr::Integer(k + 1)
          } else {
            plus2(Expr::Integer(1), order.clone())
          };
          let deriv_expr = Expr::CurriedCall {
            func: Box::new(Expr::CurriedCall {
              func: Box::new(call1("Derivative", new_order)),
              args: vec![func.clone()],
            }),
            args: vec![inner.clone()],
          };
          if matches!(&d_inner, Expr::Integer(1)) {
            Ok(simplify(deriv_expr))
          } else {
            Ok(simplify(times2(d_inner, deriv_expr)))
          }
        }
        // General chain rule for unknown functions: D[f[g1(x),...,gn(x)], x]
        // = Sum_i Derivative[0,...,1,...,0][f][g1,...,gn] * D[gi, x]
        _ => {
          // If the function is entirely constant w.r.t. var, return 0
          if is_constant_wrt(expr, var) {
            return Ok(Expr::Integer(0));
          }
          chain_rule_unknown_function(
            &Expr::Identifier(name.clone()),
            args,
            var,
          )
        }
      }
    }

    // CurriedCall: handles Derivative[n1,...,nk][f][g1,...,gk] expressions
    // and InverseFunction[f][x]
    Expr::CurriedCall { func, args } => {
      // Handle InverseFunction[f][x]:
      // D[InverseFunction[f][x], x] = 1 / Derivative[1][f][InverseFunction[f][x]]
      if let Expr::FunctionCall {
        name: inv_name,
        args: inv_args,
      } = func.as_ref()
        && inv_name == "InverseFunction"
        && inv_args.len() == 1
        && args.len() == 1
      {
        let dx = differentiate(&args[0], var)?;
        if matches!(dx, Expr::Integer(0)) {
          return Ok(Expr::Integer(0));
        }
        // 1 / f'(InverseFunction[f][x])
        let deriv_f_at_inv = Expr::CurriedCall {
          func: Box::new(Expr::CurriedCall {
            func: Box::new(call1("Derivative", Expr::Integer(1))),
            args: inv_args.to_vec(),
          }),
          args: vec![expr.clone()],
        };
        let result = pow2(deriv_f_at_inv, Expr::Integer(-1));
        if matches!(dx, Expr::Integer(1)) {
          return Ok(result);
        }
        return Ok(simplify(times2(dx, result)));
      }

      // Check if this is Derivative[...][f][args]
      if let Expr::CurriedCall {
        func: inner_func,
        args: func_names,
      } = func.as_ref()
        && let Expr::FunctionCall {
          name: deriv_name,
          args: indices,
        } = inner_func.as_ref()
        && deriv_name == "Derivative"
        && func_names.len() == 1
        && indices.len() == args.len()
      {
        // D[Derivative[n1,...,nk][f][g1,...,gk], x]
        // = Sum_i Derivative[n1,...,ni+1,...,nk][f][g1,...,gk] * D[gi, x]
        let n = args.len();
        let mut dargs: Vec<Expr> = Vec::with_capacity(n);
        for arg in args {
          dargs.push(differentiate(arg, var)?);
        }

        let mut terms: Vec<Expr> = Vec::new();
        for i in 0..n {
          if matches!(&dargs[i], Expr::Integer(0)) {
            continue;
          }

          // Increment the i-th derivative index
          let new_indices: Vec<Expr> = indices
            .iter()
            .enumerate()
            .map(|(j, idx)| {
              if j == i {
                if let Expr::Integer(k) = idx {
                  Expr::Integer(k + 1)
                } else {
                  plus2(Expr::Integer(1), idx.clone())
                }
              } else {
                idx.clone()
              }
            })
            .collect();

          let deriv_expr = Expr::CurriedCall {
            func: Box::new(Expr::CurriedCall {
              func: Box::new(call("Derivative", new_indices)),
              args: func_names.clone(),
            }),
            args: args.clone(),
          };

          if matches!(&dargs[i], Expr::Integer(1)) {
            terms.push(deriv_expr);
          } else {
            terms.push(times2(dargs[i].clone(), deriv_expr));
          }
        }

        return if terms.is_empty() {
          Ok(Expr::Integer(0))
        } else if terms.len() == 1 {
          Ok(simplify(terms.remove(0)))
        } else {
          let mut result = terms[0].clone();
          for term in &terms[1..] {
            result = plus2(result, term.clone());
          }
          Ok(simplify(result))
        };
      }
      // Fallback for other CurriedCall forms
      if is_constant_wrt(expr, var) {
        return Ok(Expr::Integer(0));
      }
      // A compound head applied to N arguments follows the same chain rule
      // as a plain symbol head: D[h[g1,...,gn], x] =
      // Sum_i Derivative[0,...,1,...,0][h][g1,...,gn] * D[gi, x]. This is
      // what makes D[InterpolatingFunction[…][x], x], D[g[1][x], x], and
      // D[Subscript[c, A][x, y], x] differentiate.
      if !args.is_empty() && is_constant_wrt(func.as_ref(), var) {
        return chain_rule_unknown_function(func.as_ref(), args, var);
      }
      // A head that depends on the variable adds the derivative of the
      // head applied to the same arguments: D[f[a][x], a] is
      // Derivative[1][f][a][x], D[f[a][a], a] is
      // Derivative[1][f[a]][a] + Derivative[1][f][a][a].
      let head_term = Expr::CurriedCall {
        func: Box::new(differentiate(func.as_ref(), var)?),
        args: args.clone(),
      };
      if args.is_empty() || args.iter().all(|a| is_constant_wrt(a, var)) {
        return Ok(head_term);
      }
      let arg_terms = chain_rule_unknown_function(func.as_ref(), args, var)?;
      Ok(simplify(plus2(arg_terms, head_term)))
    }

    // Lists differentiate element-wise. The fallback below would fold a
    // constant-w.r.t.-`var` list to a single `0` via `is_constant_wrt`,
    // which trips the `Derivative[n][List]` chain (after the first
    // derivative the list contains only constants like `{1}`, and the
    // second pass needs to yield `{0}` rather than `0`).
    Expr::List(items) => {
      let mut diffed: Vec<Expr> = Vec::with_capacity(items.len());
      for item in items {
        diffed.push(differentiate(item, var)?);
      }
      Ok(Expr::List(diffed.into()))
    }

    _ => {
      if is_constant_wrt(expr, var) {
        Ok(Expr::Integer(0))
      } else {
        Ok(call("D", vec![expr.clone(), id_expr(var)]))
      }
    }
  }
}

/// Build `expr / divisor`, simplifying to just `expr` when `divisor == 1`.
/// For integer divisors, produces `Rational[1, n] * expr` to match Wolfram output.
fn make_divided(expr: Expr, divisor: Expr) -> Expr {
  match &divisor {
    Expr::Integer(1) => expr,
    // expr / (a/b) → expr * b/a = (b * expr) / a
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left: num,
      right: den,
    } => {
      let result = div2(times2(*den.clone(), expr), *num.clone());
      simplify(result)
    }
    // expr / Rational[a, b] → (b * expr) / a
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      let num = &args[0]; // a
      let den = &args[1]; // b
      let result = div2(times2(den.clone(), expr), num.clone());
      simplify(result)
    }
    _ => div2(expr, divisor),
  }
}

/// Build `-expr / divisor`, simplifying to `-expr` when `divisor == 1`.
/// For integer divisors, produces `Rational[-1, n] * expr` to match Wolfram output.
fn make_neg_divided(expr: Expr, divisor: Expr) -> Expr {
  match &divisor {
    Expr::Integer(1) => neg1(expr),
    Expr::Integer(n) => {
      times2(crate::functions::math_ast::make_rational(-1, *n), expr)
    }
    _ => div2(neg1(expr), divisor),
  }
}

/// Extract a trig function with its power from an expression.
/// Returns (function_name, argument, power) for Sin[f]^n or Cos[f]^n patterns.
/// Power defaults to 1 if not explicitly raised.
fn extract_trig_factor(expr: &Expr) -> Option<(&str, &Expr, i64)> {
  // Sin[f] or Cos[f] (power = 1)
  if let Expr::FunctionCall { name, args } = expr
    && args.len() == 1
    && (name == "Sin" || name == "Cos")
  {
    return Some((name.as_str(), &args[0], 1));
  }
  // Sin[f]^n or Cos[f]^n as BinaryOp
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    right,
  } = expr
    && let Expr::Integer(n) = right.as_ref()
    && *n >= 1
    && let Expr::FunctionCall { name, args } = left.as_ref()
    && args.len() == 1
    && (name == "Sin" || name == "Cos")
  {
    return Some((name.as_str(), &args[0], *n as i64));
  }
  // Power[Sin[f], n] or Power[Cos[f], n] as FunctionCall
  if let Expr::FunctionCall { name, args } = expr
    && name == "Power"
    && args.len() == 2
    && let Expr::Integer(n) = &args[1]
    && *n >= 1
    && let Expr::FunctionCall {
      name: trig_name,
      args: trig_args,
    } = &args[0]
    && trig_args.len() == 1
    && (trig_name == "Sin" || trig_name == "Cos")
  {
    return Some((trig_name.as_str(), &trig_args[0], *n as i64));
  }
  None
}

/// The reciprocal of a (hyperbolic) trig function, used to rewrite
/// `Cos[x]^-n` as `Sec[x]^n` etc. so the named-reciprocal integrators apply.
fn reciprocal_trig_name(name: &str) -> Option<&'static str> {
  Some(match name {
    "Cos" => "Sec",
    "Sin" => "Csc",
    "Tan" => "Cot",
    "Sec" => "Cos",
    "Csc" => "Sin",
    "Cot" => "Tan",
    "Cosh" => "Sech",
    "Sinh" => "Csch",
    "Tanh" => "Coth",
    "Sech" => "Cosh",
    "Csch" => "Sinh",
    "Coth" => "Tanh",
    _ => return None,
  })
}

/// Try to integrate `E^(a x) Sin[b x]` or `E^(a x) Cos[b x]` (with `a`, `b`
/// constant w.r.t. `var` and the exponent / trig argument linear in `var`):
///   ∫ E^(a x) Sin[b x] dx = E^(a x) (a Sin[b x] - b Cos[b x]) / (a^2 + b^2)
///   ∫ E^(a x) Cos[b x] dx = E^(a x) (a Cos[b x] + b Sin[b x]) / (a^2 + b^2)
/// A constant phase/offset in either argument is preserved automatically by
/// carrying the original exponent and trig argument through unchanged.
fn try_integrate_exp_trig_product(
  factors: &[&Expr],
  var: &str,
) -> Option<Expr> {
  if factors.len() != 2 {
    return None;
  }

  // The exponent of an `E^expo` / `Exp[expo]` factor, else None.
  let exp_exponent = |f: &Expr| -> Option<Expr> {
    match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(left.as_ref(), Expr::Constant(c) | Expr::Identifier(c) if c == "E") => {
        Some((**right).clone())
      }
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[0], Expr::Constant(c) | Expr::Identifier(c) if c == "E") =>
      {
        Some(args[1].clone())
      }
      Expr::FunctionCall { name, args } if name == "Exp" && args.len() == 1 => {
        Some(args[0].clone())
      }
      _ => None,
    }
  };
  // `(head, arg)` if `f` is `Sin[arg]` or `Cos[arg]`, else None.
  let trig_parts = |f: &Expr| -> Option<(String, Expr)> {
    if let Expr::FunctionCall { name, args } = f
      && (name == "Sin" || name == "Cos")
      && args.len() == 1
    {
      Some((name.clone(), args[0].clone()))
    } else {
      None
    }
  };

  // Try both orderings of the two factors.
  for (ef, tf) in [(factors[0], factors[1]), (factors[1], factors[0])] {
    let Some(exponent) = exp_exponent(ef) else {
      continue;
    };
    let Some((trig, arg)) = trig_parts(tf) else {
      continue;
    };
    // a = d/dx(exponent), b = d/dx(arg); both must be constant (linear args).
    let a = differentiate(&exponent, var).ok()?;
    let b = differentiate(&arg, var).ok()?;
    if !is_constant_wrt(&a, var) || !is_constant_wrt(&b, var) {
      continue;
    }

    let times = |x: Expr, y: Expr| times(vec![x, y]);
    let cos = call1("Cos", arg.clone());
    let sin = call1("Sin", arg.clone());
    // Numerator combination (Cos term first, matching wolframscript):
    //   Sin → -b Cos + a Sin ; Cos → a Cos + b Sin
    let combo = if trig == "Sin" {
      plus(vec![
        times(times(Expr::Integer(-1), b.clone()), cos),
        times(a.clone(), sin),
      ])
    } else {
      plus(vec![times(a.clone(), cos), times(b.clone(), sin)])
    };
    // Denominator a^2 + b^2.
    let denom = plus(vec![
      pow2(a.clone(), Expr::Integer(2)),
      pow2(b.clone(), Expr::Integer(2)),
    ]);
    let result = div2(times(ef.clone(), combo), denom);
    return crate::evaluator::evaluate_expr_to_expr(&result).ok();
  }
  None
}

/// Try to integrate a product of exactly two trig factors (`Sin`/`Cos`,
/// each to the first power) whose arguments are different functions of
/// `var`, via the product-to-sum identities:
///   Sin[A] Sin[B] = (Cos[A-B] - Cos[A+B]) / 2
///   Cos[A] Cos[B] = (Cos[A-B] + Cos[A+B]) / 2
///   Sin[A] Cos[B] = (Sin[A+B] + Sin[A-B]) / 2
/// e.g. `Sin[m x] Sin[n x]` for `m ≠ n` — the orthogonality integrals a
/// Fourier series relies on. `try_integrate_sin_cos_product` already
/// covers the same-argument case (`Sin[f]^m * Cos[f]^n`), so this only
/// needs to fire when the two arguments genuinely differ.
fn try_integrate_trig_product_to_sum(
  factors: &[&Expr],
  var: &str,
) -> Option<Expr> {
  let parts = factors
    .iter()
    .map(|factor| extract_trig_factor(factor))
    .collect::<Option<Vec<_>>>()?;
  if parts.iter().any(|(_, _, power)| *power != 1) || factors.len() > 2 {
    if !parts.iter().all(|(name, arg, power)| {
      matches!(*name, "Sin" | "Cos")
        && *power > 0
        && extract_linear_coefficient(arg, var).is_some()
    }) {
      return None;
    }
    let product =
      times(factors.iter().map(|factor| (*factor).clone()).collect());
    let reduced = crate::functions::math_ast::trig_reduce_ast(
      std::slice::from_ref(&product),
    )
    .ok()?;
    let reduced = crate::evaluator::evaluate_expr_to_expr(&reduced).ok()?;
    if expr_str_eq(&product, &reduced) {
      return None;
    }
    let expanded =
      crate::evaluator::evaluate_function_call_ast("Expand", &[reduced])
        .ok()?;
    return integrate(&expanded, var);
  }
  let [f0, f1] = factors else {
    return None;
  };
  let trig_parts = |f: &Expr| -> Option<(&'static str, Expr)> {
    if let Expr::FunctionCall { name, args } = f
      && args.len() == 1
    {
      return match name.as_str() {
        "Sin" => Some(("Sin", args[0].clone())),
        "Cos" => Some(("Cos", args[0].clone())),
        _ => None,
      };
    }
    None
  };
  let (name0, arg0) = trig_parts(f0)?;
  let (name1, arg1) = trig_parts(f1)?;
  if expr_str_eq(&arg0, &arg1) {
    // Same argument: `try_integrate_sin_cos_product` already handles this.
    return None;
  }

  // Combine like terms (`Pi*t - 2*Pi*t` → `-Pi*t`) so the resulting
  // Cos/Sin argument is a single linear term the recursive `integrate`
  // call below can recognize — `simplify` alone leaves the bare
  // subtraction/addition uncollected.
  let sum_arg =
    crate::evaluator::evaluate_expr_to_expr(&plus2(arg0.clone(), arg1.clone()))
      .unwrap_or_else(|_| simplify(plus2(arg0.clone(), arg1.clone())));
  let diff_arg = crate::evaluator::evaluate_expr_to_expr(&minus2(
    arg0.clone(),
    arg1.clone(),
  ))
  .unwrap_or_else(|_| simplify(minus2(arg0.clone(), arg1.clone())));
  let half_of = |e: Expr| div2(e, Expr::Integer(2));
  let rewritten = match (name0, name1) {
    ("Sin", "Sin") => minus2(
      half_of(call1("Cos", diff_arg)),
      half_of(call1("Cos", sum_arg)),
    ),
    ("Cos", "Cos") => plus2(
      half_of(call1("Cos", diff_arg)),
      half_of(call1("Cos", sum_arg)),
    ),
    ("Sin", "Cos") => plus2(
      half_of(call1("Sin", sum_arg)),
      half_of(call1("Sin", diff_arg)),
    ),
    ("Cos", "Sin") => minus2(
      half_of(call1("Sin", sum_arg)),
      half_of(call1("Sin", diff_arg)),
    ),
    _ => return None,
  };

  integrate(&rewritten, var)
}

/// Try to integrate a product of Sin[f]^m * Cos[f]^n where f is linear in var.
/// Handles:
///   - Sin[f] * Cos[f]^n → -Cos[f]^(n+1) / ((n+1)*a)
///   - Sin[f]^m * Cos[f] → Sin[f]^(m+1) / ((m+1)*a)
///   - General odd power cases via reduction
fn try_integrate_sin_cos_product(factors: &[&Expr], var: &str) -> Option<Expr> {
  let mut sin_arg: Option<&Expr> = None;
  let mut sin_power: i64 = 0;
  let mut cos_arg: Option<&Expr> = None;
  let mut cos_power: i64 = 0;

  for factor in factors {
    if let Some((name, arg, power)) = extract_trig_factor(factor) {
      match name {
        "Sin" => {
          if sin_power > 0 && !expr_str_eq(sin_arg.unwrap(), arg) {
            return None;
          }
          sin_arg = Some(arg);
          sin_power += power;
        }
        "Cos" => {
          if cos_power > 0 && !expr_str_eq(cos_arg.unwrap(), arg) {
            return None;
          }
          cos_arg = Some(arg);
          cos_power += power;
        }
        _ => return None,
      }
    } else {
      // Non-trig factor that depends on var: can't handle
      if !is_constant_wrt(factor, var) {
        return None;
      }
    }
  }

  // Need both Sin and Cos present
  if sin_power == 0 || cos_power == 0 {
    return None;
  }

  let sin_a = sin_arg?;
  let cos_a = cos_arg?;
  // Arguments must be the same
  if !expr_str_eq(sin_a, cos_a) {
    return None;
  }

  let arg = sin_a;
  let coeff = try_match_linear_arg(arg, var)?;

  // Special case: Sin[a*x] * Cos[a*x] with |a| > 1 — use the double-angle
  // identity so the result matches wolframscript's preferred form:
  //   Sin[f] * Cos[f] = Sin[2f] / 2
  //   ∫ Sin[f] * Cos[f] dx = -Cos[2f] / (4*a)
  // (wolframscript keeps -Cos[x]^2/2 for the plain a=1 case, but switches
  // to -Cos[2a*x]/(4a) for larger coefficients such as a=2, 3, …)
  if sin_power == 1 && cos_power == 1 {
    let coeff_is_nontrivial = match &coeff {
      Expr::Integer(n) => n.abs() != 1,
      Expr::Real(r) => (r.abs() - 1.0).abs() > f64::EPSILON,
      _ => false,
    };
    if coeff_is_nontrivial {
      let double_arg = simplify(times2(Expr::Integer(2), arg.clone()));
      let cos_double = call1("Cos", double_arg);
      let divisor = simplify(times2(Expr::Integer(4), coeff.clone()));
      return Some(make_neg_divided(cos_double, divisor));
    }
  }

  // When sin_power is odd (priority) or == 1: use u = Cos[f] substitution
  // ∫ Sin[f]^m * Cos[f]^n dx where m is odd:
  //   Factor out Sin[f], convert Sin[f]^(m-1) = (1-Cos[f]^2)^((m-1)/2)
  //   u = Cos[f], du = -a*Sin[f]dx
  //   = -1/a * ∫ (1-u^2)^((m-1)/2) * u^n du
  //
  // When sin_power == 1: ∫ Sin[f] * Cos[f]^n dx = -Cos[f]^(n+1) / ((n+1)*a)
  if sin_power == 1 {
    let new_power = cos_power + 1;
    let cos_expr = call1("Cos", arg.clone());
    let power_expr = pow2(cos_expr, Expr::Integer(new_power as i128));
    // divisor = (n+1) * a
    let total_divisor =
      simplify(times2(Expr::Integer(new_power as i128), coeff));
    return Some(make_neg_divided(power_expr, total_divisor));
  }

  // When cos_power == 1: ∫ Sin[f]^m * Cos[f] dx = Sin[f]^(m+1) / ((m+1)*a)
  if cos_power == 1 {
    let new_power = sin_power + 1;
    let sin_expr = call1("Sin", arg.clone());
    let power_expr = pow2(sin_expr, Expr::Integer(new_power as i128));
    // divisor = (m+1) * a
    let total_divisor =
      simplify(times2(Expr::Integer(new_power as i128), coeff));
    return Some(make_divided(power_expr, total_divisor));
  }

  // General case: both powers > 1
  // If sin_power is odd: reduce using Sin^2 = 1 - Cos^2
  if sin_power % 2 == 1 {
    // Sin[f]^m * Cos[f]^n = Sin[f] * (1-Cos[f]^2)^((m-1)/2) * Cos[f]^n
    // Expand (1-Cos[f]^2)^k and integrate each term with the sin_power=1 rule
    let k = (sin_power - 1) / 2;
    let cos_f = call1("Cos", arg.clone());
    // Expand (1-u^2)^k using binomial theorem
    // = sum_{j=0}^{k} C(k,j) * (-1)^j * u^(2j)
    // So integral = sum_{j=0}^{k} C(k,j) * (-1)^j * ∫ Sin[f] * Cos[f]^(n+2j) dx
    //            = sum_{j=0}^{k} C(k,j) * (-1)^j * (-Cos[f]^(n+2j+1) / ((n+2j+1)*a))
    let mut terms: Vec<Expr> = Vec::new();
    for j in 0..=k {
      let binom = crate::functions::binomial_coeff(k as i128, j as i128);
      let new_cos_power = cos_power + 2 * j;
      let new_power = new_cos_power + 1;
      let cos_power_expr =
        pow2(cos_f.clone(), Expr::Integer(new_power as i128));
      // coefficient = binom * (-1)^j * (-1) / ((new_power) * a)
      // = (-1)^{j+1} binom / (new_power * a)
      let numer = if j % 2 == 0 { -binom } else { binom };
      let total_divisor =
        simplify(times2(Expr::Integer(new_power as i128), coeff.clone()));
      let term = if numer == 1 {
        make_divided(cos_power_expr, total_divisor)
      } else if numer == -1 {
        make_neg_divided(cos_power_expr, total_divisor)
      } else {
        times2(
          make_divided(Expr::Integer(numer), total_divisor),
          cos_power_expr,
        )
      };
      terms.push(term);
    }
    return Some(if terms.len() == 1 {
      terms.remove(0)
    } else {
      plus(terms)
    });
  }

  // If cos_power is odd: reduce using Cos^2 = 1 - Sin^2
  if cos_power % 2 == 1 {
    let k = (cos_power - 1) / 2;
    let sin_f = call1("Sin", arg.clone());
    let mut terms: Vec<Expr> = Vec::new();
    for j in 0..=k {
      let binom = crate::functions::binomial_coeff(k as i128, j as i128);
      let new_sin_power = sin_power + 2 * j;
      let new_power = new_sin_power + 1;
      let sin_power_expr =
        pow2(sin_f.clone(), Expr::Integer(new_power as i128));
      let numer = if j % 2 != 0 { -binom } else { binom };
      let total_divisor =
        simplify(times2(Expr::Integer(new_power as i128), coeff.clone()));
      let term = if numer == 1 {
        make_divided(sin_power_expr, total_divisor)
      } else if numer == -1 {
        make_neg_divided(sin_power_expr, total_divisor)
      } else {
        times2(
          make_divided(Expr::Integer(numer), total_divisor),
          sin_power_expr,
        )
      };
      terms.push(term);
    }
    return Some(if terms.len() == 1 {
      terms.remove(0)
    } else {
      plus(terms)
    });
  }

  // Both even: use double-angle reduction (not yet implemented)
  None
}

/// Extract any trig function with an integer power (possibly negative) from a
/// factor: `Tan[f]`, `Sec[f]^3`, `Cos[f]^-2`, … Returns (name, argument, power).
fn extract_any_trig_factor(expr: &Expr) -> Option<(&str, &Expr, i64)> {
  const TRIGS: [&str; 6] = ["Sin", "Cos", "Tan", "Cot", "Sec", "Csc"];
  if let Expr::FunctionCall { name, args } = expr
    && args.len() == 1
    && TRIGS.contains(&name.as_str())
  {
    return Some((name.as_str(), &args[0], 1));
  }
  let (base, n) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => match right.as_ref() {
      Expr::Integer(n) => (left.as_ref(), *n),
      _ => return None,
    },
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      match &args[1] {
        Expr::Integer(n) => (&args[0], *n),
        _ => return None,
      }
    }
    _ => return None,
  };
  if let Expr::FunctionCall { name, args } = base
    && args.len() == 1
    && TRIGS.contains(&name.as_str())
  {
    return Some((name.as_str(), &args[0], n as i64));
  }
  None
}

/// Reduce tangent products with commensurate linear frequencies to a
/// rational integral in t = Tan[u], using the shared trig and Apart paths.
fn try_integrate_tangent_product(factors: &[&Expr], var: &str) -> Option<Expr> {
  if factors.len() != 2 {
    return None;
  }
  let (name_a, arg_a, power_a) = extract_any_trig_factor(factors[0])?;
  let (name_b, arg_b, power_b) = extract_any_trig_factor(factors[1])?;
  if name_a != "Tan" || name_b != "Tan" || power_a != 1 || power_b != 1 {
    return None;
  }
  let a = try_match_linear_arg(arg_a, var)?;
  let b = try_match_linear_arg(arg_b, var)?;
  let eval = |expr: Expr| crate::evaluator::evaluate_expr_to_expr(&expr).ok();
  let ratio = eval(div2(b, a.clone()))?;
  let (p, q) = crate::functions::math_ast::expr_to_rational(&ratio)?;
  if p == 0 || q == 0 || p == q {
    return None;
  }
  let scale = eval(div2(a, Expr::Integer(q)))?;
  let u = eval(times2(scale.clone(), id_expr(var)))?;
  let t = id_expr(var);
  let trig_rules = Expr::List(
    vec![
      call("Rule", vec![call1("Tan", t.clone()), t.clone()]),
      call("Rule", vec![call1("Sin", t.clone()), t.clone()]),
      call("Rule", vec![call1("Cos", t.clone()), Expr::Integer(1)]),
    ]
    .into(),
  );
  let mut rational_factors = Vec::new();
  for multiple in [q, p] {
    let angle = eval(times2(Expr::Integer(multiple), t.clone()))?;
    let expanded =
      crate::functions::math_ast::trig_expand_ast(&[call1("Tan", angle)])
        .ok()?;
    rational_factors.push(eval(call(
      "ReplaceAll",
      vec![expanded, trig_rules.clone()],
    ))?);
  }
  let rational = crate::functions::polynomial_ast::together_ast(&[div2(
    times(rational_factors),
    plus2(Expr::Integer(1), pow2(t.clone(), Expr::Integer(2))),
  )])
  .ok()?;
  // Expansion must have eliminated the tangent calls completely.
  let (numerator, denominator) =
    crate::functions::polynomial_ast::together::extract_num_den(&rational);
  if !crate::functions::polynomial_ast::is_polynomial(&numerator, var)
    || !crate::functions::polynomial_ast::is_polynomial(&denominator, var)
  {
    return None;
  }
  let apart =
    crate::functions::polynomial_ast::apart_ast(&[rational, t.clone()]).ok()?;
  let mut primitives = Vec::new();
  for term in crate::functions::polynomial_ast::collect_additive_terms(&apart) {
    // The transformed product is even. Pair each partial fraction with
    // its reflection to retain quadratic denominators instead of logs.
    let reflected =
      crate::syntax::substitute_variable(&term, var, &neg1(t.clone()));
    let even = crate::functions::polynomial_ast::together_ast(&[eval(div2(
      plus2(term, reflected),
      Expr::Integer(2),
    ))?])
    .ok()?;
    let even = eval(even)?;
    let quadratic_primitive = (|| {
      let (num, den) =
        crate::functions::polynomial_ast::together::extract_num_den(&even);
      let num = crate::functions::polynomial_ast::extract_poly_coeffs(
        &crate::functions::polynomial_ast::expand_and_combine(&num),
        var,
      )?;
      let den = crate::functions::polynomial_ast::extract_poly_coeffs(
        &crate::functions::polynomial_ast::expand_and_combine(&den),
        var,
      )?;
      integrate_linear_over_quadratic_impl(&num, &den, var, false)
    })();
    primitives.push(quadratic_primitive.or_else(|| integrate(&even, var))?);
  }
  let primitive = eval(plus(primitives))?;
  let tangent = call1("Tan", u.clone());
  let primitive = crate::syntax::substitute_variable(&primitive, var, &tangent);
  let primitive = eval(call(
    "ReplaceAll",
    vec![primitive, call("Rule", vec![call1("ArcTan", tangent), u])],
  ))?;
  let terms =
    crate::functions::polynomial_ast::collect_additive_terms(&primitive);
  eval(plus(
    terms
      .into_iter()
      .map(|term| div2(term, scale.clone()))
      .collect(),
  ))
}

/// Integrate products of trig functions of a common linear argument that
/// reduce to `Sin[u]^p / Cos[u]` or `Cos[u]^p / Sin[u]` (e.g. `Sin[x]*Tan[x]`,
/// `Sin[x]^2/Cos[x]`, `Cos[x]*Cot[x]`), matching wolframscript's closed forms:
///
///   ∫ Sin[u]^p/Cos[u] dx, p even:
///     ArcTanh[Sin[u]]/a - Σ_{j odd < p} Sin[u]^j/(j a)
///   ∫ Sin[u]^p/Cos[u] dx, p odd (k=(p-1)/2):
///     -Log[Cos[u]]/a + Σ_{j=1..k} (-1)^(j+1) C(k,j) Cos[u]^(2j)/(2j a)
///   ∫ Cos[u]^p/Sin[u] dx, p odd (k=(p-1)/2):
///     Log[Sin[u]]/a + Σ_{j=1..k} (-1)^j C(k,j) Sin[u]^(2j)/(2j a)
///   ∫ Cos[u]^2/Sin[u] dx:
///     Cos[u]/a + Log[Tan[u/2]]/a
///
/// (`u = a x`.) Even p ≥ 4 in the Cos family needs wolframscript's
/// multiple-angle presentation and is left unevaluated.
fn try_integrate_trig_quotient(
  num_factors: &[&Expr],
  den_factors: &[&Expr],
  var: &str,
) -> Option<Expr> {
  let mut factors: Vec<(&str, &Expr, i64)> = Vec::new();
  for factor in num_factors {
    factors.push(extract_any_trig_factor(factor)?);
  }
  for factor in den_factors {
    let (name, a, power) = extract_any_trig_factor(factor)?;
    factors.push((name, a, -power));
  }
  let mut sin_pow: i64 = 0;
  let mut cos_pow: i64 = 0;
  let mut arg: Option<&Expr> = None;
  for &(name, a, power) in &factors {
    match arg {
      None => arg = Some(a),
      Some(existing) => {
        if !expr_str_eq(existing, a) {
          return None;
        }
      }
    }
    let (ds, dc) = match name {
      "Sin" => (1, 0),
      "Cos" => (0, 1),
      "Tan" => (1, -1),
      "Cot" => (-1, 1),
      "Sec" => (0, -1),
      "Csc" => (-1, 0),
      _ => return None,
    };
    sin_pow += ds * power;
    cos_pow += dc * power;
  }
  let arg = arg?;
  let coeff = try_match_linear_arg(arg, var)?;

  // Build `Func[u]^n` (n == 1 gives the bare call).
  let trig_pow = |name: &str, n: i64| -> Expr {
    let call = call1(name, arg.clone());
    if n == 1 {
      call
    } else {
      pow2(call, Expr::Integer(n as i128))
    }
  };
  // Build `n/d * expr / a` with the rational coefficient reduced.
  let coeff_term = |n: i128, d: i128, expr: Expr, a: &Expr| -> Expr {
    let divisor = simplify(times2(Expr::Integer(d), a.clone()));
    if n == 1 {
      make_divided(expr, divisor)
    } else if n == -1 {
      make_neg_divided(expr, divisor)
    } else {
      times2(make_divided(Expr::Integer(n), divisor), expr)
    }
  };

  if cos_pow == -1 && sin_pow == 1 {
    // ∫ Sin[u]/Cos[u] dx = -Log[Cos[u]]/a
    return Some(coeff_term(-1, 1, call1("Log", trig_pow("Cos", 1)), &coeff));
  }
  if sin_pow == -1 && cos_pow == 1 {
    // ∫ Cos[u]/Sin[u] dx = Log[Sin[u]]/a
    return Some(coeff_term(1, 1, call1("Log", trig_pow("Sin", 1)), &coeff));
  }

  if cos_pow == -1 && sin_pow >= 2 {
    let p = sin_pow;
    let mut terms: Vec<Expr> = Vec::new();
    if p % 2 == 0 {
      // ArcTanh[Sin[u]]/a - Sin[u]/a - Sin[u]^3/(3a) - … - Sin[u]^(p-1)/((p-1)a)
      terms.push(coeff_term(
        1,
        1,
        call1("ArcTanh", trig_pow("Sin", 1)),
        &coeff,
      ));
      let mut j = 1;
      while j < p {
        terms.push(coeff_term(-1, j as i128, trig_pow("Sin", j), &coeff));
        j += 2;
      }
    } else {
      // -Log[Cos[u]]/a + Σ (-1)^(j+1) C(k,j) Cos[u]^(2j)/(2j a)
      let k = (p - 1) / 2;
      terms.push(coeff_term(-1, 1, call1("Log", trig_pow("Cos", 1)), &coeff));
      for j in 1..=k {
        let binom = crate::functions::binomial_coeff(k as i128, j as i128);
        let numer = if j % 2 == 0 { -binom } else { binom };
        let denom = 2 * j as i128;
        let (numer, denom) = rat_reduce(numer, denom);
        terms.push(coeff_term(numer, denom, trig_pow("Cos", 2 * j), &coeff));
      }
    }
    return Some(plus(terms));
  }

  if sin_pow == -1 && cos_pow >= 2 {
    let p = cos_pow;
    let mut terms: Vec<Expr> = Vec::new();
    if p == 2 {
      // Cos[u]/a + Log[Tan[u/2]]/a
      terms.push(coeff_term(1, 1, trig_pow("Cos", 1), &coeff));
      let half_arg = simplify(div2(arg.clone(), Expr::Integer(2)));
      let tan_half = call1("Tan", half_arg);
      terms.push(coeff_term(1, 1, call1("Log", tan_half), &coeff));
    } else if p % 2 == 1 {
      // Log[Sin[u]]/a + Σ (-1)^j C(k,j) Sin[u]^(2j)/(2j a)
      let k = (p - 1) / 2;
      terms.push(coeff_term(1, 1, call1("Log", trig_pow("Sin", 1)), &coeff));
      for j in 1..=k {
        let binom = crate::functions::binomial_coeff(k as i128, j as i128);
        let numer = if j % 2 != 0 { -binom } else { binom };
        let denom = 2 * j as i128;
        let (numer, denom) = rat_reduce(numer, denom);
        terms.push(coeff_term(numer, denom, trig_pow("Sin", 2 * j), &coeff));
      }
    } else {
      // Even p ≥ 4 needs wolframscript's multiple-angle presentation.
      return None;
    }
    return Some(plus(terms));
  }

  None
}

/// Split an expression into multiplicative numerator/denominator factor
/// references, flattening nested Times and Divide.
fn collect_times_factor_refs<'a>(
  expr: &'a Expr,
  num: &mut Vec<&'a Expr>,
  den: &mut Vec<&'a Expr>,
) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      collect_times_factor_refs(left, num, den);
      collect_times_factor_refs(right, num, den);
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      collect_times_factor_refs(left, num, den);
      // Denominator factors flip roles below it: a/(b/c) = a*c/b
      collect_times_factor_refs(right, den, num);
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      for a in args {
        collect_times_factor_refs(a, num, den);
      }
    }
    _ => num.push(expr),
  }
}

/// Build the antiderivative of Exp[-a*x^2] (`erf_name` = "Erf") or of
/// Exp[a*x^2] (`erf_name` = "Erfi", for the positive-coefficient branch):
///   Sqrt[Pi/a]/2 * Erf[Sqrt[a]*x]  (general a)
///   (Sqrt[Pi]*Erf[x])/2            (when a=1)
/// The Erfi form is identical with Erf replaced by Erfi.
fn make_gaussian_antiderivative(
  var: &str,
  coeff: &Expr,
  erf_name: &str,
) -> Expr {
  let var_expr = id_expr(var);
  let (erf_arg, prefix) = match coeff {
    Expr::Integer(1) => {
      // a=1: Erf[x], prefix = Sqrt[Pi]
      (var_expr, make_sqrt(const_expr("Pi")))
    }
    Expr::Integer(n) if *n != 1 => {
      // concrete integer a: (Sqrt[Pi/a]*Erf[Sqrt[a]*x])/2 — matches Wolfram output
      let sqrt_a = make_sqrt(coeff.clone());
      let erf_arg = times2(sqrt_a, var_expr);
      let prefix = make_sqrt(div2(const_expr("Pi"), coeff.clone()));
      (erf_arg, prefix)
    }
    _ => {
      // symbolic a: (Sqrt[Pi]*Erf[Sqrt[a]*x])/(2*Sqrt[a]) — matches Wolfram output
      let sqrt_a = make_sqrt(coeff.clone());
      let erf_arg = times2(sqrt_a.clone(), var_expr);
      let prefix = make_sqrt(const_expr("Pi"));
      let erf_expr = call1(erf_name, erf_arg);
      // (Sqrt[Pi] * Erf[Sqrt[a]*x]) / (2 * Sqrt[a])
      return div2(times2(prefix, erf_expr), times2(Expr::Integer(2), sqrt_a));
    }
  };
  let erf_expr = call1(erf_name, erf_arg);
  // a=1 case: (Sqrt[Pi] * Erf[x]) / 2
  div2(times2(prefix, erf_expr), Expr::Integer(2))
}

/// Match `E^(a*x^2)` with a positive (or symbolic) `a`, returning `a`. Explicit
/// negative-coefficient forms are left to `match_neg_a_x_squared` (the Erf
/// branch), so this recognizes the Erfi branch `Exp[a*x^2]` with a > 0.
fn match_pos_a_x_squared(expr: &Expr, var: &str) -> Option<Expr> {
  if is_var_squared(expr, var) {
    return Some(Expr::Integer(1));
  }
  let coeff = match_a_x_squared(expr, var)?;
  if matches!(&coeff, Expr::Integer(n) if *n < 0) {
    return None;
  }
  Some(coeff)
}

/// Build the Fresnel antiderivative of Sin[a*x^2] (`fresnel_name` = "FresnelS")
/// or Cos[a*x^2] (`fresnel_name` = "FresnelC"):
///   ∫ Sin[a x^2] dx = Sqrt[Pi/2]/Sqrt[a] * FresnelS[Sqrt[a]*Sqrt[2/Pi]*x].
/// The factored radicals are left for the evaluator to canonicalize, matching
/// wolframscript's printed form.
fn make_fresnel_antiderivative(
  var: &str,
  coeff: &Expr,
  fresnel_name: &str,
) -> Expr {
  let x = id_expr(var);
  let pi = const_expr("Pi");
  let sqrt_pi_2 = make_sqrt(div2(pi.clone(), Expr::Integer(2)));
  let sqrt_2_pi = make_sqrt(div2(Expr::Integer(2), pi));
  let sqrt_a = make_sqrt(coeff.clone());
  let simplify = |e: Expr| -> Expr {
    let cloned = e.clone();
    crate::evaluator::evaluate_function_call_ast("Simplify", &[e])
      .unwrap_or_else(|_| {
        crate::evaluator::evaluate_expr_to_expr(&cloned).unwrap_or(cloned)
      })
  };
  // Simplify the Fresnel argument first — Sqrt[a] Sqrt[2/Pi] x collapses to x
  // for a = Pi/2 and to (2 x)/Sqrt[Pi] for a = 2, while a symbolic coefficient
  // stays split, matching wolframscript.
  let fresnel_arg = simplify(times(vec![sqrt_a.clone(), sqrt_2_pi, x]));
  let fresnel = call1(fresnel_name, fresnel_arg);
  let result = times(vec![sqrt_pi_2, pow2(sqrt_a, Expr::Integer(-1)), fresnel]);
  // Simplify the prefix Sqrt[Pi/2]/Sqrt[a] (e.g. to Sqrt[Pi/6] or Sqrt[Pi]/2).
  simplify(result)
}

/// Try to match an expression as `a*var` where `a` is constant w.r.t. `var`,
/// or just `var` (returning `Integer(1)`).
/// Returns Some(a) if it matches, None otherwise.
fn try_match_linear_arg(expr: &Expr, var: &str) -> Option<Expr> {
  match expr {
    Expr::Identifier(name) if name == var => Some(Expr::Integer(1)),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if is_constant_wrt(left, var)
        && matches!(right.as_ref(), Expr::Identifier(name) if name == var)
      {
        Some(*left.clone())
      } else if is_constant_wrt(right, var)
        && matches!(left.as_ref(), Expr::Identifier(name) if name == var)
      {
        Some(*right.clone())
      } else {
        None
      }
    }
    // x/c form: var/const → coefficient is 1/const (i.e., Rational[1,c] for integer c)
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      if matches!(left.as_ref(), Expr::Identifier(name) if name == var)
        && is_constant_wrt(right, var)
      {
        // coefficient = 1/right — use division_ast for proper Rational creation
        if let Ok(result) = crate::functions::math_ast::divide_ast(&[
          Expr::Integer(1),
          *right.clone(),
        ]) {
          Some(result)
        } else {
          Some(div2(Expr::Integer(1), *right.clone()))
        }
      } else if is_constant_wrt(right, var) {
        // (expr)/const where expr might be a*x → coefficient is a/const
        if let Some(inner_coeff) = try_match_linear_arg(left, var) {
          if let Ok(result) = crate::functions::math_ast::divide_ast(&[
            inner_coeff.clone(),
            *right.clone(),
          ]) {
            Some(result)
          } else {
            Some(div2(inner_coeff, *right.clone()))
          }
        } else {
          None
        }
      } else {
        None
      }
    }
    // FunctionCall("Times", [coeff, var]) form
    Expr::FunctionCall { name, args } if name == "Times" => {
      // Find the variable factor and collect the rest as coefficient
      let mut var_idx = None;
      for (i, arg) in args.iter().enumerate() {
        if matches!(arg, Expr::Identifier(n) if n == var) {
          var_idx = Some(i);
          break;
        }
      }
      if let Some(vi) = var_idx {
        let rest: Vec<Expr> = args
          .iter()
          .enumerate()
          .filter(|(i, _)| *i != vi)
          .map(|(_, e)| e.clone())
          .collect();
        if rest.iter().all(|a| is_constant_wrt(a, var)) {
          if rest.len() == 1 {
            Some(rest[0].clone())
          } else {
            Some(times(rest))
          }
        } else {
          None
        }
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Decompose a rational-valued constant expression into `(p, q)` with `q > 0`
/// in lowest terms. Returns `None` for anything that isn't `Integer(n)` or
/// `Rational[p, q]` (already reduced by construction).
fn decompose_rational_coeff(coeff: &Expr) -> Option<(i128, i128)> {
  match coeff {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1])
        && *q > 0
      {
        return Some((*p, *q));
      }
      None
    }
    _ => None,
  }
}

/// Build the antiderivative of `ArcSin[a*var]` (or `ArcCos[a*var]`) where
/// `a = p/q` is rational, expressed in the form used by Mathematica's
/// `Integrate`:
///
/// ```text
/// ∫ ArcSin[a x] dx  =  x*ArcSin[a x] + Sqrt[q^2 - p^2 x^2] / p
/// ∫ ArcCos[a x] dx  =  x*ArcCos[a x] - Sqrt[q^2 - p^2 x^2] / p
/// ```
///
/// Requires `p != 0`. For `a = 1/q`, this collapses nicely to
/// `Sqrt[q^2 - x^2]`. For `a = p` (integer), it yields
/// `Sqrt[1 - p^2 x^2] / p`.
fn arcsin_arccos_linear_antideriv(
  fname: &str,
  args: &[Expr],
  var: &str,
  p: i128,
  q: i128,
) -> Option<Expr> {
  if p == 0 {
    return None;
  }
  let x = id_expr(var);
  let x_sq = pow2(x.clone(), Expr::Integer(2));
  // Sqrt argument: q^2 - p^2 * x^2 (with p^2 elided when p^2 == 1).
  let p_sq = p.checked_mul(p)?;
  let q_sq = q.checked_mul(q)?;
  let scaled_x_sq = if p_sq == 1 {
    x_sq
  } else {
    times2(Expr::Integer(p_sq), x_sq)
  };
  let sqrt_arg = minus2(Expr::Integer(q_sq), scaled_x_sq);
  let sqrt_expr = crate::functions::math_ast::make_sqrt(sqrt_arg);
  let sqrt_over_p = if p == 1 {
    sqrt_expr
  } else if p == -1 {
    neg1(sqrt_expr)
  } else {
    div2(sqrt_expr, Expr::Integer(p))
  };
  let inverse_trig = unevaluated(fname, args);
  let x_times_atrig = times2(id_expr(var), inverse_trig);
  let join_op = if fname == "ArcCos" {
    BinaryOperator::Minus
  } else {
    BinaryOperator::Plus
  };
  Some(binop(join_op, x_times_atrig, sqrt_over_p))
}

/// Extract the coefficient of `var` from a linear expression `a*var + b`.
/// Returns `Some(a)` if the expression is linear in `var`, `None` otherwise.
/// Works by differentiating the expression: if d/dx(expr) is constant w.r.t. var,
/// then expr is linear and the derivative is the coefficient.
fn extract_linear_coefficient(expr: &Expr, var: &str) -> Option<Expr> {
  // Check that expr actually depends on var
  if is_constant_wrt(expr, var) {
    return None;
  }
  // Differentiate: if expr = a*x + b, then d/dx(expr) = a (constant)
  let deriv = differentiate(expr, var).ok()?;
  let deriv = simplify(deriv);
  if is_constant_wrt(&deriv, var) {
    Some(deriv)
  } else {
    None
  }
}

/// Try to integrate Sin[f(x)]^2 or Cos[f(x)]^2 using power-reduction identities.
/// sin²(a*x) = x/2 - sin(2*a*x)/(4*a)
/// cos²(a*x) = x/2 + sin(2*a*x)/(4*a)
/// ∫ of a two-factor product that is exactly the derivative of an elementary
/// reciprocal-trig / hyperbolic function:
///   Sec[u] Tan[u]   ->  Sec[u]
///   Csc[u] Cot[u]   -> -Csc[u]
///   Sech[u] Tanh[u] -> -Sech[u]
///   Csch[u] Coth[u] -> -Csch[u]
/// where u = a*var is linear in var; the result carries the 1/a factor.
fn try_integrate_derivative_product(
  factors: &[&Expr],
  var: &str,
) -> Option<Expr> {
  if factors.len() != 2 {
    return None;
  }
  let head_arg = |e: &Expr| -> Option<(String, Expr)> {
    if let Expr::FunctionCall { name, args } = e
      && args.len() == 1
    {
      Some((name.clone(), args[0].clone()))
    } else {
      None
    }
  };
  let (n0, a0) = head_arg(factors[0])?;
  let (n1, a1) = head_arg(factors[1])?;
  // Both factors must share the same (linear) argument.
  if expr_to_string(&a0) != expr_to_string(&a1) {
    return None;
  }
  let coeff = try_match_linear_arg(&a0, var)?;
  let mut names = [n0.as_str(), n1.as_str()];
  names.sort_unstable();
  let (head, negate) = match (names[0], names[1]) {
    ("Sec", "Tan") => ("Sec", false),
    ("Cot", "Csc") => ("Csc", true),
    ("Sech", "Tanh") => ("Sech", true),
    ("Coth", "Csch") => ("Csch", true),
    _ => return None,
  };
  let f = call1(head, a0);
  Some(if negate {
    make_neg_divided(f, coeff)
  } else {
    make_divided(f, coeff)
  })
}

fn try_integrate_trig_squared(base: &Expr, var: &str) -> Option<Expr> {
  if let Expr::FunctionCall { name, args } = base
    && args.len() == 1
  {
    let is_sin = name == "Sin";
    let is_cos = name == "Cos";
    let is_sec = name == "Sec";
    let is_csc = name == "Csc";
    // ∫ Sec[a*x]^2 dx = Tan[a*x]/a
    if is_sec {
      let coeff = try_match_linear_arg(&args[0], var)?;
      let tan_expr = call_expr("Tan", args);
      return Some(make_divided(tan_expr, coeff));
    }
    // ∫ Csc[a*x]^2 dx = -Cot[a*x]/a
    if is_csc {
      let coeff = try_match_linear_arg(&args[0], var)?;
      let cot_expr = call_expr("Cot", args);
      return Some(make_neg_divided(cot_expr, coeff));
    }
    // ∫ Sech[a*x]^2 dx = Tanh[a*x]/a
    if name == "Sech" {
      let coeff = try_match_linear_arg(&args[0], var)?;
      let tanh_expr = call_expr("Tanh", args);
      return Some(make_divided(tanh_expr, coeff));
    }
    // ∫ Csch[a*x]^2 dx = -Coth[a*x]/a
    if name == "Csch" {
      let coeff = try_match_linear_arg(&args[0], var)?;
      let coth_expr = call_expr("Coth", args);
      return Some(make_neg_divided(coth_expr, coeff));
    }
    // ∫ Tan[a*x]^2 dx  = -ArcTan[Tan[a*x]]/a  + Tan[a*x]/a
    // ∫ Cot[a*x]^2 dx  = -ArcTan[Tan[a*x]]/a  - Cot[a*x]/a
    // ∫ Tanh[a*x]^2 dx =  ArcTanh[Tanh[a*x]]/a - Tanh[a*x]/a
    // ∫ Coth[a*x]^2 dx =  ArcTanh[Tanh[a*x]]/a - Coth[a*x]/a
    // wolframscript keeps the linear ("x") term as ArcTan[Tan[u]] /
    // ArcTanh[Tanh[u]] for these (it does not simplify them back to `x`).
    if matches!(name.as_str(), "Tan" | "Cot" | "Tanh" | "Coth") {
      let coeff = try_match_linear_arg(&args[0], var)?;
      let u = args[0].clone();
      let hyperbolic = matches!(name.as_str(), "Tanh" | "Coth");
      let (inv, inner) = if hyperbolic {
        ("ArcTanh", "Tanh")
      } else {
        ("ArcTan", "Tan")
      };
      let x_inner = call1(inv, call1(inner, u.clone()));
      // x-term: hyperbolic +, circular -.
      let x_term = if hyperbolic {
        make_divided(x_inner, coeff.clone())
      } else {
        make_neg_divided(x_inner, coeff.clone())
      };
      let direct = call1(name.as_str(), u);
      // direct term: Tan +, Cot/Tanh/Coth -.
      let direct_term = if name == "Tan" {
        make_divided(direct, coeff)
      } else {
        make_neg_divided(direct, coeff)
      };
      return Some(plus2(x_term, direct_term));
    }

    // ∫ Sinh[a*x]^2 dx = Sinh[2*a*x]/(4*a) - x/2
    // ∫ Cosh[a*x]^2 dx = Sinh[2*a*x]/(4*a) + x/2
    if name == "Sinh" || name == "Cosh" {
      let coeff = try_match_linear_arg(&args[0], var)?;
      let double_arg = simplify(times2(Expr::Integer(2), args[0].clone()));
      let sinh_double = call1("Sinh", double_arg);
      let four_a = simplify(times2(Expr::Integer(4), coeff));
      let sinh_term = div2(sinh_double, four_a);
      let x_half = div2(id_expr(var), Expr::Integer(2));
      let join_op = if name == "Cosh" {
        BinaryOperator::Plus
      } else {
        BinaryOperator::Minus
      };
      return Some(binop(join_op, sinh_term, x_half));
    }

    if !is_sin && !is_cos {
      return None;
    }
    let coeff = try_match_linear_arg(&args[0], var)?;
    // Build: 2*a*x
    let double_arg = simplify(times2(Expr::Integer(2), args[0].clone()));
    // sin(2*a*x)
    let sin_double = call1("Sin", double_arg);
    // 4*a
    let four_a = simplify(times2(Expr::Integer(4), coeff));
    // x/2
    let x_half = div2(id_expr(var), Expr::Integer(2));
    // sin(2*a*x)/(4*a)
    let sin_term = div2(sin_double, four_a);
    if is_sin {
      // x/2 - sin(2*a*x)/(4*a)
      Some(minus2(x_half, sin_term))
    } else {
      // x/2 + sin(2*a*x)/(4*a)
      Some(plus2(x_half, sin_term))
    }
  } else {
    None
  }
}

/// Try to integrate Sin[a*x]^n or Cos[a*x]^n for positive integer n ≥ 3
/// using Chebyshev expansion (multiple angle formula).
///
/// For odd n = 2m+1, m = (n-1)/2:
///   sin^n(x) = (1/2^n) * 2 * Sum_{k=0}^{m} (-1)^(m-k) * C(n,k) * sin((n-2k)*x)
///   cos^n(x) = (1/2^n) * 2 * Sum_{k=0}^{m} C(n,k) * cos((n-2k)*x)
/// For even n = 2m, m = n/2:
///   sin^n(x) = (1/2^n) * [C(n,m) + 2 * Sum_{k=0}^{m-1} (-1)^(m-k) * C(n,k) * cos((n-2k)*x)]
///   cos^n(x) = (1/2^n) * [C(n,m) + 2 * Sum_{k=0}^{m-1} C(n,k) * cos((n-2k)*x)]
/// ∫ Tan[u]^n dx and ∫ Cot[u]^n dx for `n >= 3` and `u = a*x`, in the two
/// bases wolframscript uses. With `m = n/2`:
///
///   even n:  Σ_{j=1..m} (-1)^(m-j) Tan[u]^(2j-1)/(2j-1)  +  (-1)^m ArcTan[Tan[u]]
///   odd  n:  Σ_{j=1..m} C(m,j)(-1)^(m-j) Sec[u]^(2j)/(2j) + (-1)^(m+1) Log[Cos[u]]
///
/// The odd form comes out of the substitution `s = Sec[u]`, which is why it
/// is in `Sec` powers rather than `Tan` powers. `Cot` mirrors both with
/// `Csc`/`Log[Sin]` and the opposite sign on the summation.
///
/// Only `n == 2` was covered before; `Integrate[Tan[x]^3, x]` did not
/// evaluate. Found by the differential fuzzer.
fn try_integrate_tan_cot_power(
  base: &Expr,
  n: i128,
  var: &str,
) -> Option<Expr> {
  if !(3..=40).contains(&n) {
    return None;
  }
  let Expr::FunctionCall { name, args } = base else {
    return None;
  };
  if args.len() != 1 || !matches!(name.as_str(), "Tan" | "Cot") {
    return None;
  }
  let is_tan = name == "Tan";
  let u = &args[0];
  let coeff = try_match_linear_arg(u, var)?;
  let m = n / 2;

  // `c * f[u]^p / d`, with the 1/a from the linear argument folded in.
  let term = |c: i128, head: &str, power: i128, d: i128| -> Expr {
    let base_call = call1(head, u.clone());
    let raised = if power == 1 {
      base_call
    } else {
      pow2(base_call, Expr::Integer(power))
    };
    let scaled = if c == 1 {
      raised
    } else {
      times2(Expr::Integer(c), raised)
    };
    make_divided(
      if d == 1 {
        scaled
      } else {
        div2(scaled, Expr::Integer(d))
      },
      coeff.clone(),
    )
  };

  let mut terms: Vec<Expr> = Vec::new();
  if n % 2 == 0 {
    for j in 1..=m {
      let sign = if (m - j) % 2 == 0 { 1 } else { -1 };
      let head = if is_tan { "Tan" } else { "Cot" };
      // Cot's summation carries the opposite sign.
      let sign = if is_tan { sign } else { -sign };
      terms.push(term(sign, head, 2 * j - 1, 2 * j - 1));
    }
    // wolframscript keeps the linear term as ArcTan[Tan[u]] rather than u.
    let linear = call1("ArcTan", call1("Tan", u.clone()));
    let sign = if m % 2 == 0 { 1 } else { -1 };
    terms.push(make_divided(
      if sign == 1 {
        linear
      } else {
        times2(Expr::Integer(-1), linear)
      },
      coeff.clone(),
    ));
  } else {
    let head = if is_tan { "Sec" } else { "Csc" };
    for j in 1..=m {
      let binom = crate::functions::binomial_coeff(m, j);
      let sign = if (m - j) % 2 == 0 { 1 } else { -1 };
      let sign = if is_tan { sign } else { -sign };
      terms.push(term(sign * binom, head, 2 * j, 2 * j));
    }
    let log_head = if is_tan { "Cos" } else { "Sin" };
    let log_term = call1("Log", call1(log_head, u.clone()));
    // Tan: (-1)^(m+1); Cot: (-1)^m.
    let positive = if is_tan { m % 2 == 1 } else { m % 2 == 0 };
    terms.push(make_divided(
      if positive {
        log_term
      } else {
        times2(Expr::Integer(-1), log_term)
      },
      coeff.clone(),
    ));
  }

  let mut acc = terms.pop()?;
  while let Some(t) = terms.pop() {
    acc = plus2(t, acc);
  }
  Some(acc)
}

fn try_integrate_trig_power(base: &Expr, n: i128, var: &str) -> Option<Expr> {
  use crate::functions::math_ast::binomial_coeff_big;
  use num_bigint::BigInt;
  if n < 3 {
    return None;
  }
  // The expansion has about n/2 terms; past this the result is too big to
  // be of use (and the exponent would not fit the shifts below).
  if n > 100_000 {
    return None;
  }
  let (name, arg) = match base {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      let is_sin = name == "Sin";
      let is_cos = name == "Cos";
      if !is_sin && !is_cos {
        return None;
      }
      (name.as_str(), &args[0])
    }
    _ => return None,
  };

  // Match linear argument a*x
  let coeff = try_match_linear_arg(arg, var)?;
  let is_sin = name == "Sin";

  // An odd power of a cosine is a polynomial in the sine (u = Sin[a x]),
  // as wolframscript writes it: `∫ Cos[x]^5 dx` is
  // `Sin[x] - (2*Sin[x]^3)/3 + Sin[x]^5/5`. (Odd powers of a sine keep the
  // multiple-angle form below, as they do there.)
  if !is_sin && n % 2 != 0 {
    let m = n / 2;
    let sine = Expr::FunctionCall {
      name: "Sin".to_string(),
      args: vec![arg.clone()].into(),
    };
    let terms: Vec<Expr> = (0..=m)
      .map(|k| {
        let c = binomial_coeff_big(m, k) * if k % 2 == 0 { 1 } else { -1 };
        times(vec![
          crate::functions::math_ast::make_rational_expr(
            &c,
            &BigInt::from(2 * k + 1),
          ),
          pow2(sine.clone(), Expr::Integer(2 * k + 1)),
        ])
      })
      .collect();
    let sum = times(vec![
      pow2(coeff.clone(), Expr::Integer(-1)),
      Expr::FunctionCall {
        name: "Plus".to_string(),
        args: terms.into(),
      },
    ]);
    let distributed = crate::evaluator::evaluate_function_call_ast(
      "Expand",
      std::slice::from_ref(&sum),
    )
    .ok()?;
    return Some(distributed);
  }

  // Build the Chebyshev expansion terms and integrate each
  let mut terms: Vec<Expr> = Vec::new();
  let m = n / 2;
  let is_odd = n % 2 != 0;

  if !is_odd {
    // Constant term: C(n,m) / 2^n * x
    let binom_mid = binomial_coeff_big(n, m);
    let denom = BigInt::from(1) << n; // 2^n
    let (const_num, const_den) =
      crate::functions::math_ast::rat_reduce_bigint(&binom_mid, &denom);
    let numer_term = if const_num == BigInt::from(1) {
      id_expr(var)
    } else {
      times2(bigint_to_expr(const_num), id_expr(var))
    };
    let const_term = if const_den == BigInt::from(1) {
      numer_term
    } else {
      div2(numer_term, bigint_to_expr(const_den))
    };
    terms.push(const_term);
  }

  // Odd power: n = 2m+1
  // For sin: integral of (-1)^(m-k)*C(n,k)*sin((n-2k)*x) → absorb -1/k into coefficient
  //   coeff = (-1)^(m-k+1) * C(n,k), trig = Cos[(n-2k)*x]
  // For cos: integral of C(n,k)*cos((n-2k)*x) → coeff = C(n,k)/k, trig = Sin[(n-2k)*x]
  for k in 0..n - m {
    // n-m=m+1 for n odd, m for n even
    let freq = n - 2 * k; // always positive since k ≤ m and n=2m+1
    let binom = binomial_coeff_big(n, k);

    // Build the trig argument: freq * a * x
    let freq_arg = if matches!(&coeff, Expr::Integer(1)) {
      if freq == 1 {
        id_expr(var)
      } else {
        times2(Expr::Integer(freq), id_expr(var))
      }
    } else {
      simplify(times2(Expr::Integer(freq), arg.clone()))
    };

    // For sin^n: integral coefficient includes the -1 from integrating sin
    // sign = (-1)^(m-k) for the Chebyshev expansion, then *(-1) for integral of sin
    // = (-1)^(m-k+1)
    // For cos^n: sign = +1 (Chebyshev) and integral of cos gives sin (no sign change)
    let coeff_num = if is_sin && (m - k + is_odd as i128) % 2 != 0 {
      -2 * binom
    } else {
      2 * binom
    };

    // Integrated: sin(freq*x)/(freq) for both sin^n and cos^n even powers
    // cos(freq*x)/(freq) for sin^n odd powers.
    let integrated_trig =
      call1(if is_sin && is_odd { "Cos" } else { "Sin" }, freq_arg);

    // Total coefficient: coeff_num / (freq * 4^m)
    let denom = BigInt::from(freq) << n; // freq * 2^n
    let (num, den) =
      crate::functions::math_ast::rat_reduce_bigint(&coeff_num, &denom);

    let term = if matches!(&coeff, Expr::Integer(1)) {
      make_fraction_term(num, den, integrated_trig)
    } else {
      let den_expr = simplify(times2(bigint_to_expr(den), coeff.clone()));
      make_fraction_term_expr(num, den_expr, integrated_trig)
    };
    terms.push(term);
  }

  if terms.is_empty() {
    return None;
  }

  // Combine terms using plus_ast for canonical ordering
  let result = crate::functions::math_ast::plus_ast(&terms).ok()?;
  Some(result)
}

/// Build a term: (num/den) * expr, simplified
fn make_fraction_term(
  num: num_bigint::BigInt,
  den: num_bigint::BigInt,
  expr: Expr,
) -> Expr {
  use num_traits::{One, Signed};
  let int = |n: num_bigint::BigInt| bigint_to_expr(n);
  if den.is_one() {
    if num.is_one() {
      expr
    } else if (-&num).is_one() {
      neg1(expr)
    } else {
      times2(int(num), expr)
    }
  } else if num.is_one() {
    div2(expr, int(den))
  } else if (-&num).is_one() {
    // -(expr/den) so plus_ast displays as "- expr/den"
    neg1(div2(expr, int(den)))
  } else if num.is_negative() {
    // -(|num|*expr/den) so plus_ast displays as "- num*expr/den"
    neg1(div2(times2(int(-num), expr), int(den)))
  } else {
    div2(times2(int(num), expr), int(den))
  }
}

/// Build a term: (num/den_expr) * expr, simplified
fn make_fraction_term_expr(
  num: num_bigint::BigInt,
  den_expr: Expr,
  expr: Expr,
) -> Expr {
  use num_traits::One;
  let num_expr = if num.is_one() {
    expr
  } else if (-&num).is_one() {
    neg1(expr)
  } else {
    times2(bigint_to_expr(num), expr)
  };
  div2(num_expr, den_expr)
}

/// Try to match ∫ E^(a*x) / (c*x) dx = ExpIntegralEi[a*x] / c
/// Handles: E^(a*x) / x, E^(a*x) / (c*x), E^x / x, E^x / (c*x)
/// Also handles Exp[a*x] function form.
fn try_match_exp_over_linear(
  numerator: &Expr,
  denominator: &Expr,
  var: &str,
) -> Option<Expr> {
  // Check if numerator is E^(a*x) (Power form or Exp function form)
  let exp_linear_arg = match numerator {
    // E^(a*x) as BinaryOp::Power
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } if matches!(base.as_ref(), Expr::Constant(c) if c == "E") => {
      try_match_linear_arg(exp, var)
    }
    // Exp[a*x] as FunctionCall
    Expr::FunctionCall { name, args } if name == "Exp" && args.len() == 1 => {
      try_match_linear_arg(&args[0], var)
    }
    _ => None,
  };

  let linear_coeff = exp_linear_arg?; // a in E^(a*x)

  // Check if denominator is c*x or just x
  let denom_const = match denominator {
    // Just x
    Expr::Identifier(name) if name == var => Some(Expr::Integer(1)),
    // c*x (BinaryOp form)
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if is_constant_wrt(left, var)
        && matches!(right.as_ref(), Expr::Identifier(name) if name == var)
      {
        Some(*left.clone())
      } else if is_constant_wrt(right, var)
        && matches!(left.as_ref(), Expr::Identifier(name) if name == var)
      {
        Some(*right.clone())
      } else {
        None
      }
    }
    // Times[c, x] (FunctionCall form)
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      if is_constant_wrt(&args[0], var)
        && matches!(&args[1], Expr::Identifier(name) if name == var)
      {
        Some(args[0].clone())
      } else if is_constant_wrt(&args[1], var)
        && matches!(&args[0], Expr::Identifier(name) if name == var)
      {
        Some(args[1].clone())
      } else {
        None
      }
    }
    _ => None,
  };

  let denom_const = denom_const?; // c in c*x

  // Build ExpIntegralEi[a*x]
  let ei_arg = if matches!(&linear_coeff, Expr::Integer(1)) {
    id_expr(var)
  } else {
    times2(linear_coeff, id_expr(var))
  };
  let ei_expr = call1("ExpIntegralEi", ei_arg);

  // Return ExpIntegralEi[a*x] / c
  if matches!(&denom_const, Expr::Integer(1)) {
    Some(ei_expr)
  } else {
    Some(div2(ei_expr, denom_const))
  }
}

/// Try to match ∫ f(a*x) / (c*x) dx for a trigonometric or hyperbolic `f`,
/// giving the corresponding exponential-integral special function:
///   Sin  → SinIntegral,   Cos  → CosIntegral,
///   Sinh → SinhIntegral,  Cosh → CoshIntegral.
/// e.g. ∫ Sin[x]/x dx = SinIntegral[x] and ∫ Cos[a x]/x dx = CosIntegral[a x].
fn try_match_si_ci_over_linear(
  numerator: &Expr,
  denominator: &Expr,
  var: &str,
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = numerator else {
    return None;
  };
  if args.len() != 1 {
    return None;
  }
  let integral_name = match name.as_str() {
    "Sin" => "SinIntegral",
    "Cos" => "CosIntegral",
    "Sinh" => "SinhIntegral",
    "Cosh" => "CoshIntegral",
    _ => return None,
  };

  // ∫ f[x^n] / (c*x) dx = FIntegral[x^n] / (n*c) via the substitution u = x^n
  // (du = n x^(n-1) dx), which turns f[x^n]/x dx into f[u]/(n u) du.
  // Only pure integer powers n ≥ 2 of the variable are handled here; the
  // linear case (n = 1) falls through to the a*x branch below.
  if let Some(n) = match_pure_power_of_var(&args[0], var)
    && n >= 2
    && let Some(denom_const) = try_match_linear_arg(denominator, var)
  {
    let si_expr = call1(integral_name, args[0].clone());
    // divisor = n * c
    let divisor = simplify(times2(Expr::Integer(n), denom_const));
    return Some(if matches!(&divisor, Expr::Integer(1)) {
      si_expr
    } else {
      div2(si_expr, divisor)
    });
  }

  let linear_coeff = try_match_linear_arg(&args[0], var)?; // a in f(a*x)
  let denom_const = try_match_linear_arg(denominator, var)?; // c in c*x

  let si_arg = if matches!(&linear_coeff, Expr::Integer(1)) {
    id_expr(var)
  } else {
    times2(linear_coeff, id_expr(var))
  };
  let si_expr = call1(integral_name, si_arg);

  if matches!(&denom_const, Expr::Integer(1)) {
    Some(si_expr)
  } else {
    Some(div2(si_expr, denom_const))
  }
}

/// If `expr` is a pure integer power `var^n` of the integration variable,
/// return `n`. Matches both the parsed `BinaryOp{Power}` and the normalized
/// `FunctionCall "Power"` shapes.
fn match_pure_power_of_var(expr: &Expr, var: &str) -> Option<i128> {
  let (base, exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  if !matches!(base, Expr::Identifier(nm) if nm == var) {
    return None;
  }
  match exp {
    Expr::Integer(n) => Some(*n),
    _ => None,
  }
}

/// Check if an expression is Rational[-1, 2] (i.e., exponent -1/2)
fn is_rational_neg_half(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(-1))
        && matches!(&args[1], Expr::Integer(2))
  )
}

/// ∫ p(x)/Sqrt[a + b*x^2] dx for a polynomial `p` with constant coefficients
/// and a numeric quadratic radicand (no linear term). Each monomial is reduced
/// with the standard recurrence, with `S = Sqrt[a + b*x^2]`:
///   I_0 = ∫ 1/S dx (ArcSin / ArcSinh),  I_1 = S/b,
///   I_n = x^(n-1)*S/(n*b) - (n-1)*a/(n*b) * I_(n-2).
fn try_integrate_poly_over_sqrt_quadratic(
  expr: &Expr,
  var: &str,
) -> Option<Expr> {
  let mut num_factors: Vec<&Expr> = Vec::new();
  let mut den_factors: Vec<&Expr> = Vec::new();
  collect_times_factor_refs(expr, &mut num_factors, &mut den_factors);

  // Locate the radicand: either `Sqrt[q]` in the denominator or `q^(-1/2)`
  // in the numerator.
  let mut radicand: Option<Expr> = None;
  let mut rest_num: Vec<Expr> = Vec::new();
  let mut rest_den: Vec<Expr> = Vec::new();
  for f in &num_factors {
    let neg_half_base = match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if is_rational_neg_half(right) => Some(left.as_ref()),
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && is_rational_neg_half(&args[1]) =>
      {
        Some(&args[0])
      }
      _ => None,
    };
    // `Sqrt[q]` times a Laurent polynomial is that Laurent polynomial
    // times `q`, over `Sqrt[q]`: `Sqrt[1 - x^2]/x^2` is
    // `(1/x^2 - 1)/Sqrt[1 - x^2]`.
    let half_base = crate::functions::math_ast::is_sqrt(f);
    match (neg_half_base, half_base) {
      (Some(b), _) if radicand.is_none() && !is_constant_wrt(b, var) => {
        radicand = Some(b.clone());
      }
      (_, Some(b))
        if radicand.is_none()
          && !is_constant_wrt(b, var)
          && num_factors.iter().any(
            |g| matches!(match_pure_power_of_var(g, var), Some(k) if k < 0),
          ) =>
      {
        radicand = Some(b.clone());
        rest_num.push(b.clone());
      }
      _ => rest_num.push((*f).clone()),
    }
  }
  for f in &den_factors {
    match crate::functions::math_ast::is_sqrt(f) {
      Some(b) if radicand.is_none() && !is_constant_wrt(b, var) => {
        radicand = Some(b.clone());
      }
      _ => rest_den.push((*f).clone()),
    }
  }
  let radicand = radicand?;
  if rest_den.iter().any(|d| !is_constant_wrt(d, var)) {
    return None;
  }

  // Radicand coefficients a + 0*x + b*x^2 with numeric a > 0 and b != 0.
  let rad_eval = crate::evaluator::evaluate_expr_to_expr(&radicand)
    .unwrap_or_else(|_| radicand.clone());
  let x = id_expr(var);
  let rc_expr = crate::functions::polynomial_ast::coefficient_list_ast(&[
    rad_eval,
    x.clone(),
  ])
  .ok()?;
  let Expr::List(rc) = &rc_expr else {
    return None;
  };
  if rc.len() != 3
    || crate::functions::math_ast::try_eval_to_f64(&rc[1])?.abs() > 1e-15
    || crate::functions::math_ast::try_eval_to_f64(&rc[0])? <= 0.0
    || crate::functions::math_ast::try_eval_to_f64(&rc[2])?.abs() < 1e-15
  {
    return None;
  }
  let (a, b) = (rc[0].clone(), rc[2].clone());

  // Numerator polynomial with coefficients independent of the variable.
  let mut numer = if rest_num.is_empty() {
    Expr::Integer(1)
  } else {
    times(rest_num)
  };
  if !rest_den.is_empty() {
    numer = div2(numer, times(rest_den));
  }
  let numer =
    crate::evaluator::evaluate_expr_to_expr(&call("Expand", vec![numer]))
      .ok()?;
  // Only a polynomial numerator reduces through the recurrence below: a
  // negative power such as the `1/x` of `1/(x Sqrt[3 + x^2])` has no
  // coefficient list, and treating it as the empty polynomial would
  // integrate to 0. A Laurent polynomial splits into its negative powers,
  // reduced by their own recurrence, and a polynomial part.
  if !crate::functions::polynomial_ast::is_polynomial(&numer, var) {
    return laurent_over_sqrt_quadratic(&numer, &radicand, &a, &b, var);
  }
  let pc_expr =
    crate::functions::polynomial_ast::coefficient_list_ast(&[numer, x.clone()])
      .ok()?;
  let Expr::List(pc) = &pc_expr else {
    return None;
  };
  if pc.iter().any(|c| !is_constant_wrt(c, var)) {
    return None;
  }

  let sqrt_rad = make_sqrt(radicand.clone());
  let mut ints: Vec<Expr> = Vec::with_capacity(pc.len());
  for n in 0..pc.len() {
    let i_n = match n {
      0 => try_integrate_inverse_sqrt(&radicand, var)?,
      1 => div2(sqrt_rad.clone(), b.clone()),
      _ => {
        let nn = Expr::Integer(n as i128);
        let nb = times2(nn.clone(), b.clone());
        let first = div2(
          times2(
            pow2(x.clone(), Expr::Integer(n as i128 - 1)),
            sqrt_rad.clone(),
          ),
          nb.clone(),
        );
        let coef = div2(times2(Expr::Integer(n as i128 - 1), a.clone()), nb);
        minus2(first, times2(coef, ints[n - 2].clone()))
      }
    };
    ints.push(i_n);
  }
  let terms: Vec<Expr> = pc
    .iter()
    .zip(ints)
    .map(|(c, i)| times2(c.clone(), i))
    .collect();
  let total = crate::evaluator::evaluate_expr_to_expr(&plus(terms)).ok()?;
  Some(total)
}

/// ∫ L(x)/Sqrt[a + b x^2] dx for a Laurent polynomial `L` with negative
/// powers, `a > 0`. With `S = Sqrt[a + b x^2]` and `J_k = ∫ dx/(x^k S)`:
///   J_1 = -ArcTanh[S/Sqrt[a]]/Sqrt[a],  J_2 = -S/(a x),
///   J_k = -S/((k-1) a x^(k-1)) - (k-2) b/((k-1) a) J_(k-2).
/// The algebraic terms are collected over one denominator, as wolframscript
/// writes them: `(Sqrt[2 + x^2]*(-3 + 2*x^2 - 2*x^4))/(30*x^5)`. The
/// polynomial part goes through [`try_integrate_poly_over_sqrt_quadratic`].
fn laurent_over_sqrt_quadratic(
  numer: &Expr,
  radicand: &Expr,
  a: &Expr,
  b: &Expr,
  var: &str,
) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let x = id_expr(var);
  let Expr::Integer(min) = eval(call(
    "Exponent",
    vec![numer.clone(), x.clone(), id_expr("Min")],
  ))?
  else {
    return None;
  };
  let m = -min;
  if !(1..=64).contains(&m) {
    return None;
  }
  let shifted = eval(call1(
    "Expand",
    times2(numer.clone(), pow2(x.clone(), Expr::Integer(m))),
  ))?;
  if !crate::functions::polynomial_ast::is_polynomial(&shifted, var) {
    return None;
  }
  let pc_expr = crate::functions::polynomial_ast::coefficient_list_ast(&[
    shifted,
    x.clone(),
  ])
  .ok()?;
  let Expr::List(pc) = &pc_expr else {
    return None;
  };
  if pc.iter().any(|c| !is_constant_wrt(c, var)) {
    return None;
  }
  let m = m as usize;
  note_branch_radicand(radicand);
  let sqrt_rad = make_sqrt(radicand.clone());

  // J_k as (algebraic coefficient of S, coefficient of J_1).
  let mut js: Vec<(Expr, Expr)> = vec![
    (Expr::Integer(0), Expr::Integer(1)),
    (
      neg1(div2(Expr::Integer(1), times2(a.clone(), x.clone()))),
      Expr::Integer(0),
    ),
  ];
  for k in 3..=m as i128 {
    let (alg, t) = js[(k - 3) as usize].clone();
    let c = div2(
      times2(Expr::Integer(k - 2), b.clone()),
      times2(Expr::Integer(k - 1), a.clone()),
    );
    let lead = neg1(div2(
      Expr::Integer(1),
      times(vec![
        Expr::Integer(k - 1),
        a.clone(),
        pow2(x.clone(), Expr::Integer(k - 1)),
      ]),
    ));
    js.push((minus2(lead, times2(c.clone(), alg)), neg1(times2(c, t))));
  }
  let mut alg_terms = Vec::new();
  let mut j1_terms = Vec::new();
  for (i, coefficient) in pc.iter().enumerate().take(m) {
    let (alg, t) = &js[m - i - 1];
    alg_terms.push(times2(coefficient.clone(), alg.clone()));
    j1_terms.push(times2(coefficient.clone(), t.clone()));
  }
  let alg = eval(call1("Together", plus(alg_terms)))?;
  let j1_coefficient = eval(plus(j1_terms))?;
  let mut result = vec![times2(sqrt_rad.clone(), alg)];
  if !matches!(j1_coefficient, Expr::Integer(0)) {
    let sqrt_a = make_sqrt(a.clone());
    result.push(times2(
      j1_coefficient,
      neg1(div2(
        call1("ArcTanh", div2(sqrt_rad.clone(), sqrt_a.clone())),
        sqrt_a,
      )),
    ));
  }
  // The polynomial part (non-negative powers).
  let poly: Vec<Expr> = pc
    .iter()
    .enumerate()
    .skip(m)
    .map(|(i, c)| {
      times2(c.clone(), pow2(x.clone(), Expr::Integer((i - m) as i128)))
    })
    .collect();
  if !poly.is_empty() {
    let poly = eval(plus(poly))?;
    if !matches!(poly, Expr::Integer(0)) {
      result.push(try_integrate_poly_over_sqrt_quadratic(
        &div2(poly, sqrt_rad),
        var,
      )?);
    }
  }
  eval(plus(result))
}

/// Try to integrate (base)^(-1/2) for special forms:
/// ∫ (1 - x^2)^(-1/2) dx = ArcSin[x]
/// ∫ (1 + x^2)^(-1/2) dx = ArcSinh[x]
fn try_integrate_inverse_sqrt(base: &Expr, var: &str) -> Option<Expr> {
  // Try to match the base as a + b*x^2 by extracting polynomial coefficients
  let base_eval =
    crate::evaluator::evaluate_expr_to_expr(base).unwrap_or(base.clone());
  let var_expr = id_expr(var);

  // Use CoefficientList to extract coefficients
  let coeff_result = crate::functions::polynomial_ast::coefficient_list_ast(&[
    base_eval, var_expr,
  ])
  .ok()?;
  let Expr::List(coeffs) = &coeff_result else {
    return None;
  };

  // We need exactly a polynomial of degree 2 with no linear term: a + 0*x + b*x^2
  if coeffs.len() != 3 {
    return None;
  }
  // Linear coefficient must be zero
  let c1_val = crate::functions::math_ast::try_eval_to_f64(&coeffs[1])?;
  if c1_val.abs() > 1e-15 {
    return None;
  }

  let a = &coeffs[0]; // constant term
  let b = &coeffs[2]; // x^2 coefficient

  let a_val = crate::functions::math_ast::try_eval_to_f64(a)?;
  let b_val = crate::functions::math_ast::try_eval_to_f64(b)?;

  if a_val <= 0.0 {
    return None;
  }

  if b_val < 0.0 {
    // ∫ (a - |b|*x^2)^(-1/2) dx = (1/sqrt(|b|)) * ArcSin[x * sqrt(|b|/a)]
    let abs_b = simplify(neg1(b.clone()));
    let ratio = simplify(div2(abs_b.clone(), a.clone()));
    let sqrt_ratio = simplify(call1("Sqrt", ratio));
    let sqrt_abs_b = simplify(call1("Sqrt", abs_b));
    let arg = simplify(times2(id_expr(var), sqrt_ratio));
    let arcsin = call1("ArcSin", arg);
    Some(make_divided(arcsin, sqrt_abs_b))
  } else {
    // ∫ (a + b*x^2)^(-1/2) dx = (1/sqrt(b)) * ArcSinh[x * sqrt(b/a)]
    let ratio = simplify(div2(b.clone(), a.clone()));
    let sqrt_ratio = simplify(call1("Sqrt", ratio));
    let sqrt_b = simplify(call1("Sqrt", b.clone()));
    let arg = simplify(times2(id_expr(var), sqrt_ratio));
    let arcsinh = call1("ArcSinh", arg);
    Some(make_divided(arcsinh, sqrt_b))
  }
}

/// Build a *continuous* antiderivative of `Sqrt[a + b*x^2]` for a positive
/// numeric constant term `a` and any non-zero numeric quadratic coefficient
/// `b`; a linear term is removed by completing the square (u = x + c1/(2b)):
///   b < 0:  (x*Sqrt[a + b*x^2])/2 + (a*ArcSin[x*Sqrt[-b/a]])/(2*Sqrt[-b])
///   b > 0:  (x*Sqrt[a + b*x^2])/2 + (a*ArcSinh[x*Sqrt[b/a]])/(2*Sqrt[b])
/// Unlike wolframscript's displayed indefinite forms (which use ArcTan/ArcTanh
/// and have a removable singularity at the radical's zeros), the ArcSin/ArcSinh
/// forms are continuous, so substituting the integration bounds yields exact
/// closed forms. Returns the antiderivative expression `F(var)`.
fn sqrt_quadratic_antiderivative(base: &Expr, var: &str) -> Option<Expr> {
  let base_eval = crate::evaluator::evaluate_expr_to_expr(base)
    .unwrap_or_else(|_| base.clone());
  let var_expr = id_expr(var);
  let coeff_result = crate::functions::polynomial_ast::coefficient_list_ast(&[
    base_eval, var_expr,
  ])
  .ok()?;
  let Expr::List(coeffs) = &coeff_result else {
    return None;
  };
  // Need exactly a degree-2 polynomial: c0 + c1*x + b*x^2.
  if coeffs.len() != 3 {
    return None;
  }
  // The x^2 coefficient `b` must be a non-zero numeric constant.
  let b = &coeffs[2];
  let b_val = crate::functions::math_ast::try_eval_to_f64(b)?;
  if b_val.abs() < 1e-15 {
    return None;
  }
  let b_neg = b_val < 0.0;
  let c1_val = crate::functions::math_ast::try_eval_to_f64(&coeffs[1])?;
  let x = id_expr(var);
  // Complete the square: c0 + c1*x + b*x^2 = a + b*u^2 with
  // u = x + c1/(2b) and a = c0 - c1^2/(4b).
  let (u, a) = if c1_val.abs() > 1e-15 {
    let shift =
      simplify(div2(coeffs[1].clone(), times2(Expr::Integer(2), b.clone())));
    let a = crate::evaluator::evaluate_expr_to_expr(&minus2(
      coeffs[0].clone(),
      div2(
        pow2(coeffs[1].clone(), Expr::Integer(2)),
        times2(Expr::Integer(4), b.clone()),
      ),
    ))
    .ok()?;
    (plus2(x, shift), a)
  } else {
    (x, coeffs[0].clone())
  };
  // The reduced constant term must be a positive numeric constant so the
  // ArcSin/ArcSinh form is real-valued and the square roots are well defined.
  let a_val = crate::functions::math_ast::try_eval_to_f64(&a)?;
  if a_val <= 0.0 {
    return None;
  }

  let sqrt_base = make_sqrt(base.clone());
  // First term: (u*Sqrt[base])/2.
  let first = div2(times2(u.clone(), sqrt_base), Expr::Integer(2));
  // |b| for the b < 0 branch (ArcSin needs the positive coefficient).
  let abs_b = if b_neg {
    simplify(neg1(b.clone()))
  } else {
    b.clone()
  };
  // arc_arg = u * Sqrt[|b|/a]
  let ratio = simplify(div2(abs_b.clone(), a.clone()));
  let arc_arg = simplify(times2(u, make_sqrt(ratio)));
  let arc = call1(if b_neg { "ArcSin" } else { "ArcSinh" }, arc_arg);
  // Second term: (a*arc) / (2*Sqrt[|b|]).
  let denom = simplify(times2(Expr::Integer(2), make_sqrt(abs_b)));
  let second = make_divided(times2(a, arc), denom);
  Some(plus2(first, second))
}

/// Definite integral of `Sqrt[a + b*x^2]` over `[lo, hi]` for a monic quadratic
/// radicand with positive numeric constant `a`. Uses the continuous ArcSin /
/// ArcSinh antiderivative so the result is an exact closed form (e.g.
/// `Integrate[Sqrt[1 - x^2], {x, -1, 1}]` → `Pi/2`,
/// `Integrate[Sqrt[4 - x^2], {x, -2, 2}]` → `2*Pi`).
fn try_definite_sqrt_quadratic(
  integrand: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  let base = crate::functions::math_ast::is_sqrt(integrand)?.clone();
  let antideriv = sqrt_quadratic_antiderivative(&base, var)?;
  let antideriv =
    crate::evaluator::evaluate_expr_to_expr(&antideriv).unwrap_or(antideriv);
  let sub_hi = crate::syntax::substitute_variable(&antideriv, var, hi);
  let at_hi = crate::evaluator::evaluate_expr_to_expr(&sub_hi).ok()?;
  let sub_lo = crate::syntax::substitute_variable(&antideriv, var, lo);
  let at_lo = crate::evaluator::evaluate_expr_to_expr(&sub_lo).ok()?;
  if is_nonfinite_result(&at_hi) || is_nonfinite_result(&at_lo) {
    return None;
  }
  let diff = simplify(minus2(at_hi, at_lo));
  let result = crate::evaluator::evaluate_expr_to_expr(&diff).unwrap_or(diff);
  // A complex result means the radicand goes negative somewhere on [lo, hi]
  // (the integrand isn't real over the whole interval). Bail so the general
  // machinery (or an unevaluated result) handles that case rather than
  // emitting an analytic-continuation form that diverges from wolframscript.
  if expr_contains_imaginary(&result) {
    return None;
  }
  Some(result)
}

/// True if `expr` structurally contains the imaginary unit `I` or a `Complex`
/// head (used to reject out-of-domain Sqrt-quadratic definite integrals).
fn expr_contains_imaginary(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(s) | Expr::Constant(s) => s == "I",
    Expr::FunctionCall { name, args } => {
      name == "Complex" || args.iter().any(expr_contains_imaginary)
    }
    Expr::BinaryOp { left, right, .. } => {
      expr_contains_imaginary(left) || expr_contains_imaginary(right)
    }
    Expr::UnaryOp { operand, .. } => expr_contains_imaginary(operand),
    Expr::List(items) => items.iter().any(expr_contains_imaginary),
    _ => false,
  }
}

/// ∫ f(a·x + b) dx = F(a·x + b)/a, for a non-zero constant `a` and a `b`
/// that is constant with respect to `x`.
///
/// Only a single-argument call, or `E^u`, whose argument is that linear form
/// qualifies. A zero offset is left alone — `Sin[2x]` and friends have their
/// own rules, with their own output shapes — so this only adds the shifted
/// cases, which did not integrate at all before: `Tan[x + y]`, `Cot[x + y]`,
/// `Exp[x + y]`, `Sec[2x + y]`, …
fn try_integrate_linear_shift(expr: &Expr, var: &str) -> Option<Expr> {
  // `f[u]` and `f[u]^n` both qualify; the substitution below rewrites the
  // whole expression, so a power needs no separate handling beyond finding
  // the argument.
  fn single_argument_call(e: &Expr) -> Option<&Expr> {
    match e {
      Expr::FunctionCall { name, args }
        if args.len() == 1 && name != "Power" =>
      {
        Some(&args[0])
      }
      _ => None,
    }
  }
  let arg = match expr {
    Expr::FunctionCall { args, .. } if args.len() == 1 => &args[0],
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(_))
      && single_argument_call(left).is_some() =>
    {
      single_argument_call(left)?
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(_))
        && single_argument_call(&args[0]).is_some() =>
    {
      single_argument_call(&args[0])?
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Identifier(e) | Expr::Constant(e) if e == "E") => {
      right.as_ref()
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[0], Expr::Identifier(e) | Expr::Constant(e) if e == "E") =>
    {
      &args[1]
    }
    _ => return None,
  };
  let a = extract_linear_coefficient(arg, var)?;
  if matches!(a, Expr::Integer(0)) {
    return None;
  }
  let var_expr = id_expr(var);
  // A zero offset means `f[a*x]`, which the per-function rules below own —
  // taking it over here would change their output shape.
  let offset = crate::evaluator::evaluate_expr_to_expr(&minus2(
    arg.clone(),
    times2(a.clone(), var_expr.clone()),
  ))
  .ok()?;
  if matches!(offset, Expr::Integer(0) | Expr::Real(0.0)) {
    return None;
  }

  use crate::functions::polynomial_ast::substitute_expr;
  // `f[a*x + b]` → `f[x]`, integrate that, then put the argument back. The
  // inner integrand has a zero offset, so the recursion cannot come back
  // here.
  let plain = substitute_expr(expr, arg, &var_expr);
  if expr_to_string(&plain) == expr_to_string(expr) {
    return None;
  }
  let antiderivative = integrate(&plain, var)?;
  Some(div2(substitute_expr(&antiderivative, &var_expr, arg), a))
}

/// ∫ (a·x + b)^p dx = (a·x + b)^(p+1)/(a (p+1)) for p ≠ -1, and
/// Log[a·x + b]/a for p == -1, where `a` and `b` are constant in `var`, `b`
/// is nonzero and `p` is a constant exponent that is not a non-negative
/// integer (those are polynomials and handled by the polynomial rules). A
/// symbolic `p` gets the generic antiderivative without a `p ≠ -1`
/// condition, as for `x^p` and as in wolframscript; so does
/// ∫ (a·x)^p dx = x (a·x)^p/(p+1).
fn try_integrate_linear_power(expr: &Expr, var: &str) -> Option<Expr> {
  let (base, exponent) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  let numeric_exponent = matches!(exponent, Expr::Integer(_) | Expr::Real(_))
    || matches!(exponent, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2);
  if contains_var(exponent, var)
    || matches!(exponent, Expr::Integer(n) if *n >= 0)
    || matches!(base, Expr::Identifier(_) | Expr::Constant(_))
  {
    return None;
  }
  let a = extract_linear_coefficient(base, var)?;
  if matches!(a, Expr::Integer(0) | Expr::Real(0.0)) {
    return None;
  }
  let var_expr = id_expr(var);
  let offset = crate::evaluator::evaluate_expr_to_expr(&minus2(
    base.clone(),
    times2(a.clone(), var_expr.clone()),
  ))
  .ok()?;
  let exponent_plus_one = crate::evaluator::evaluate_expr_to_expr(&plus2(
    exponent.clone(),
    Expr::Integer(1),
  ))
  .ok()?;
  if matches!(offset, Expr::Integer(0) | Expr::Real(0.0)) {
    // (a·x)^p with a symbolic p, or a negative a (the power keeps the sign
    // with the variable, `(-x)^(3/2)`): x (a·x)^p/(p+1), as wolframscript
    // gives `((-p)^(3/2)*p)/(5/2)`. A numeric p with a positive a is left to
    // the power rules, which split the constant factor out.
    let negative_coefficient = match &a {
      Expr::Integer(n) => *n < 0,
      Expr::Real(f) => *f < 0.0,
      Expr::FunctionCall { name, args } if name == "Rational" => {
        matches!(args.first(), Some(Expr::Integer(n)) if *n < 0)
      }
      _ => false,
    };
    if numeric_exponent && !negative_coefficient {
      return None;
    }
    if !matches!(exponent_plus_one, Expr::Integer(0)) {
      return crate::evaluator::evaluate_expr_to_expr(&div2(
        times2(var_expr, expr.clone()),
        exponent_plus_one,
      ))
      .ok();
    }
  }
  let result = if matches!(exponent_plus_one, Expr::Integer(0)) {
    div2(call1("Log", base.clone()), a)
  } else {
    div2(
      pow2(base.clone(), exponent_plus_one.clone()),
      times2(a, exponent_plus_one),
    )
  };
  crate::evaluator::evaluate_expr_to_expr(&result).ok()
}

/// ∫ c · x^k · (a·x)^q dx for a negative constant `a`, an integer k >= 0 and
/// a numeric q. A negative constant cannot be split out of a fractional
/// power, so `x^k` is rewritten as `(a·x)^k/a^k` and the factors merge into
/// the single power `(a·x)^(k+q)`.
fn try_integrate_monomial_times_negative_power(
  expr: &Expr,
  var: &str,
) -> Option<Expr> {
  let factors = flatten_times_factors(expr);
  if factors.len() < 2 {
    return None;
  }
  let mut constants: Vec<Expr> = Vec::new();
  let mut k_total: i128 = 0;
  let mut scaled: Option<(Expr, Expr, Expr)> = None; // (base, a, q)
  let mut symbolic_q = false;
  for f in &factors {
    if is_constant_wrt(f, var) {
      constants.push(f.clone());
    } else if matches!(f, Expr::Identifier(n) if n == var) {
      k_total += 1;
    } else if let Some(k) = match_pure_power_of_var(f, var) {
      if k < 0 {
        return None;
      }
      k_total += k;
    } else {
      let (base, q) = match f {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => (left.as_ref(), right.as_ref()),
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          (&args[0], &args[1])
        }
        _ => return None,
      };
      let numeric_q = matches!(q, Expr::Integer(_) | Expr::Real(_))
        || matches!(q, Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2);
      if scaled.is_some() || contains_var(q, var) {
        return None;
      }
      symbolic_q = !numeric_q;
      let a = extract_linear_coefficient(base, var)?;
      let offset = crate::evaluator::evaluate_expr_to_expr(&minus2(
        base.clone(),
        times2(a.clone(), id_expr(var)),
      ))
      .ok()?;
      let negative = match &a {
        Expr::Integer(n) => *n < 0,
        Expr::Real(x) => *x < 0.0,
        Expr::FunctionCall { name, args } if name == "Rational" => {
          matches!(args.first(), Some(Expr::Integer(n)) if *n < 0)
        }
        _ => false,
      };
      if !matches!(offset, Expr::Integer(0)) || !negative {
        return None;
      }
      scaled = Some((base.clone(), a, q.clone()));
    }
  }
  let (base, a, q) = scaled?;
  if k_total == 0 {
    return None;
  }
  // A symbolic exponent: an odd k gives x^(k+1) (a x)^q/(q + k + 1), as
  // wolframscript gives `((-p)^n*p^2)/(2 + n)` for `p (-p)^n`; an even k
  // merges into the power like a numeric one (`((-p)^(2 + n)*p)/(3 + n)`).
  if symbolic_q && k_total % 2 == 1 {
    let result = div2(
      times(vec![
        times(constants),
        pow2(id_expr(var), Expr::Integer(k_total + 1)),
        pow2(base, q.clone()),
      ]),
      plus2(q, Expr::Integer(k_total + 1)),
    );
    return crate::evaluator::evaluate_expr_to_expr(&result).ok();
  }
  // c · (a·x)^(k+q) / a^k, then integrate the single power. wolframscript
  // writes an even k like the bare power, `x (a x)^r/(r + 1)`
  // (`((-p)^(7/2)*p)/(9/2)`), and an odd one as `(a x)^(r + 1)/(a (r + 1))`
  // (`(-p)^(7/2)/(7/2)` for `p (-p)^(3/2)`).
  let r =
    crate::evaluator::evaluate_expr_to_expr(&plus2(q, Expr::Integer(k_total)))
      .ok()?;
  let merged = pow2(base.clone(), r.clone());
  let scale = div2(times(constants), pow2(a.clone(), Expr::Integer(k_total)));
  let inner = if k_total % 2 == 1 {
    let r_plus_1 =
      crate::evaluator::evaluate_expr_to_expr(&plus2(r, Expr::Integer(1)))
        .ok()?;
    if matches!(r_plus_1, Expr::Integer(0)) {
      return None;
    }
    crate::evaluator::evaluate_expr_to_expr(&div2(
      pow2(base, r_plus_1.clone()),
      times2(a, r_plus_1),
    ))
    .ok()?
  } else {
    try_integrate_linear_power(&merged, var)?
  };
  crate::evaluator::evaluate_expr_to_expr(&times2(scale, inner)).ok()
}

/// Split `n > 0` into `(k, m)` with `n == k*k*m` and `m` square-free, so
/// that `Sqrt[n]` is `k*Sqrt[m]`.
fn square_free_split(n: i128) -> (i128, i128) {
  let mut outside = 1i128;
  let mut inside = n;
  let mut factor = 2i128;
  while factor * factor <= inside {
    while inside % (factor * factor) == 0 {
      outside *= factor;
      inside /= factor * factor;
    }
    factor += 1;
  }
  (outside, inside)
}

/// ∫ (B x + C)/(a x² + b x + c) dx for integer coefficients, in the shape
/// wolframscript returns, for every discriminant sign:
///
///   (B/(2a))·Log[a x² + b x + c] + K·∫dx/(a x² + b x + c),  K = C - B·b/(2a)
///
/// with, for `disc = b² - 4ac`,
///
///   disc < 0:  (2/Sqrt[-disc])·ArcTan[(2a x + b)/Sqrt[-disc]]
///   disc > 0:  (-2/Sqrt[disc])·ArcTanh[(2a x + b)/Sqrt[disc]]
///   disc = 0:  -2/(2a x + b)
///
/// A perfect-square discriminant is the one case left out: the roots are
/// rational there, and wolframscript answers with partial-fraction `Log`s,
/// which the caller's root-extraction path already produces.
///
/// `num` and `den` are coefficient vectors, lowest power first.
fn integrate_linear_over_quadratic(
  num: &[i128],
  den: &[i128],
  var: &str,
) -> Option<Expr> {
  integrate_linear_over_quadratic_impl(num, den, var, true)
}

fn integrate_linear_over_quadratic_impl(
  num: &[i128],
  den: &[i128],
  var: &str,
  split_rational_roots: bool,
) -> Option<Expr> {
  if den.len() != 3 || num.len() > 2 {
    return None;
  }
  let (mut c, mut b, mut a) = (den[0], den[1], den[2]);
  if a == 0 {
    return None;
  }
  let mut big_b = if num.len() == 2 { num[1] } else { 0 };
  let mut big_c = num[0];

  // Multiplying numerator and denominator by -1 leaves the quotient alone
  // and gives the `Log` argument the positive leading coefficient
  // wolframscript prints. The discriminant is unchanged by it.
  if a < 0 {
    a = -a;
    b = -b;
    c = -c;
    big_b = -big_b;
    big_c = -big_c;
  }
  let disc = b
    .checked_mul(b)?
    .checked_sub(4i128.checked_mul(a)?.checked_mul(c)?)?;
  let two_a = a.checked_mul(2)?;
  let var_expr = id_expr(var);

  // A perfect-square discriminant means rational roots, and wolframscript
  // splits into partial fractions there rather than using ArcTanh.
  if disc > 0 && split_rational_roots {
    let k = (disc as f64).sqrt().round() as i128;
    if k.checked_mul(k) == Some(disc) {
      return rational_root_partial_fractions(
        big_b, big_c, a, b, k, two_a, &var_expr,
      );
    }
  }

  // `p + q*x`, or just `q*x` when p is zero.
  let linear_expr = |p: i128, q: i128| -> Expr {
    let q_term = if q == 1 {
      var_expr.clone()
    } else {
      times2(Expr::Integer(q), var_expr.clone())
    };
    if p == 0 {
      q_term
    } else {
      plus2(Expr::Integer(p), q_term)
    }
  };

  // K = C - B*b/(2a), kept as the fraction (2a*C - B*b)/(2a).
  let k_num = two_a
    .checked_mul(big_c)?
    .checked_sub(big_b.checked_mul(b)?)?;
  let inverse = if disc == 0 {
    // Repeated root: ∫dx/(a x² + b x + c) = -2/(2a x + b). Pulling the
    // content out of the linear factor is what turns `-2/(4 + 4x)` into
    // wolframscript's `-1/2*1/(1 + x)`.
    let content = gcd_i128(b, two_a);
    div2(
      div2(Expr::Integer(-2), Expr::Integer(content)),
      linear_expr(b / content, two_a / content),
    )
  } else {
    let s = disc.abs();
    // s = k^2 * m with m square-free, so Sqrt[s] is k*Sqrt[m]. Dividing the
    // argument's numerator and that k by their common factor is what
    // wolframscript prints: `(-2 + x)/Sqrt[3]`, not `(-4 + 2x)/(2*Sqrt[3])`.
    let (k, m) = square_free_split(s);
    let g = gcd_i128(gcd_i128(b, two_a), k);
    let (b_g, two_a_g, k_g) = (b / g, two_a / g, k / g);
    let inner_denom = if k_g == 1 {
      make_sqrt(Expr::Integer(m))
    } else {
      times2(Expr::Integer(k_g), make_sqrt(Expr::Integer(m)))
    };
    // With no linear term the argument is a pure coefficient times x, and
    // wolframscript folds that coefficient into one radical
    // (`Sqrt[5/3]*x`, not `(5*x)/Sqrt[15]`), which evaluating it on its own
    // reproduces.
    let argument = if b_g == 0 {
      let coeff = crate::evaluator::evaluate_expr_to_expr(&div2(
        Expr::Integer(two_a_g),
        inner_denom,
      ))
      .ok()?;
      times2(coeff, var_expr.clone())
    } else {
      let content = gcd_i128(b_g, two_a_g);
      if content > 1 {
        let coeff = crate::evaluator::evaluate_expr_to_expr(&div2(
          Expr::Integer(content),
          inner_denom,
        ))
        .ok()?;
        times2(coeff, linear_expr(b_g / content, two_a_g / content))
      } else {
        div2(linear_expr(b_g, two_a_g), inner_denom)
      }
    };
    let sqrt_s = make_sqrt(Expr::Integer(s));
    let (head, sign) = if disc < 0 {
      ("ArcTan", 2)
    } else {
      ("ArcTanh", -2)
    };
    times2(Expr::Integer(sign), div2(call1(head, argument), sqrt_s))
  };
  let inverse_term = if k_num == 0 {
    None
  } else {
    Some(times2(
      div2(Expr::Integer(k_num), Expr::Integer(two_a)),
      inverse,
    ))
  };

  let log_term = if big_b == 0 {
    None
  } else {
    let content = gcd_i128(gcd_i128(a, b), c);
    let sign = if k_num != 0 && c < 0 { -1 } else { 1 };
    let quad = crate::functions::polynomial_ast::coeffs_to_expr(
      &[
        sign * (c / content),
        sign * (b / content),
        sign * (a / content),
      ],
      var,
    );
    Some(times2(
      div2(Expr::Integer(big_b), Expr::Integer(two_a)),
      call1("Log", quad),
    ))
  };

  Some(match (log_term, inverse_term) {
    (Some(l), Some(i)) => plus2(l, i),
    (Some(l), None) => l,
    (None, Some(i)) => i,
    (None, None) => Expr::Integer(0),
  })
}

/// ∫ (B x + C)/(a x² + b x + c) dx when the discriminant is a perfect square
/// `k²`, so the roots `(-b ± k)/(2a)` are rational and the answer is a sum of
/// two `Log`s.
///
/// Writing each root as `n/d` in lowest terms, the factorization is
/// `content·(d₁x - n₁)(d₂x - n₂)`, and
///
///   ∫ = Σ (B·nᵢ + C·dᵢ) / (content·dᵢ·(d_j·nᵢ - n_j·dᵢ)) · Log[…]
///
/// wolframscript writes each `Log` argument with a positive constant term —
/// `Log[2 - x]`, not `Log[x - 2]` — which only shifts the answer by a
/// constant.
fn rational_root_partial_fractions(
  big_b: i128,
  big_c: i128,
  a: i128,
  b: i128,
  k: i128,
  two_a: i128,
  var_expr: &Expr,
) -> Option<Expr> {
  let root = |sign: i128| -> Option<(i128, i128)> {
    let numer = (-b).checked_add(sign.checked_mul(k)?)?;
    let g = gcd_i128(numer, two_a);
    if g == 0 {
      return None;
    }
    let (mut n, mut d) = (numer / g, two_a / g);
    if d < 0 {
      n = -n;
      d = -d;
    }
    Some((n, d))
  };
  let (n1, d1) = root(1)?;
  let (n2, d2) = root(-1)?;
  // a = content * d1 * d2; a non-integer content means the quadratic was not
  // primitive in a way this factorization covers.
  let d_product = d1.checked_mul(d2)?;
  if d_product == 0 || a % d_product != 0 {
    return None;
  }
  let content = a / d_product;

  let mut terms: Vec<Expr> = Vec::new();
  for (n, d, other_n, other_d) in [(n1, d1, n2, d2), (n2, d2, n1, d1)] {
    // coefficient = (B*n + C*d) / (content * d * (other_d*n - other_n*d))
    let numer = big_b.checked_mul(n)?.checked_add(big_c.checked_mul(d)?)?;
    if numer == 0 {
      continue;
    }
    let cross = other_d
      .checked_mul(n)?
      .checked_sub(other_n.checked_mul(d)?)?;
    let denom = content.checked_mul(d)?.checked_mul(cross)?;
    if denom == 0 {
      return None;
    }
    // Log argument, written with a positive constant term.
    let (q, p) = if n > 0 { (n, -d) } else { (-n, d) };
    let p_term = if p == 1 {
      var_expr.clone()
    } else {
      times2(Expr::Integer(p), var_expr.clone())
    };
    let argument = if q == 0 {
      p_term
    } else {
      plus2(Expr::Integer(q), p_term)
    };
    terms.push(times2(
      div2(Expr::Integer(numer), Expr::Integer(denom)),
      call1("Log", argument),
    ));
  }
  match terms.len() {
    0 => Some(Expr::Integer(0)),
    1 => terms.pop(),
    _ => {
      let second = terms.pop()?;
      let first = terms.pop()?;
      Some(plus2(first, second))
    }
  }
}

/// `c/(a x + b)` in the form Wolfram integrates: divided through by the
/// integer content of `c`, `a` and `b`, and with a negative `c` moved into a
/// non-monic denominator. `None` when neither applies.
fn cancel_constant_over_linear(
  c: i128,
  factor: &Expr,
  var: &str,
) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    coeffs_to_expr, expand_and_combine, extract_poly_coeffs,
  };
  let base = match factor {
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(args[1], Expr::Integer(-1)) =>
    {
      &args[0]
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(-1)) => left.as_ref(),
    _ => return None,
  };
  let coeffs = extract_poly_coeffs(&expand_and_combine(base), var)?;
  if coeffs.len() != 2 || coeffs[1] == 0 {
    return None;
  }
  let g = coeffs.iter().copied().fold(c, gcd_i128).max(1);
  let (mut c, mut reduced) =
    (c / g, coeffs.iter().map(|k| k / g).collect::<Vec<i128>>());
  // A negative numerator over a non-monic linear term with an offset moves
  // its sign into the denominator: `-1/(3 + 2 x)` integrates to
  // `-Log[-3 - 2 x]/2`, not `-Log[3 + 2 x]/2`.
  let flip = c < 0 && reduced[0] != 0 && reduced[1].abs() != 1;
  if flip {
    c = -c;
    reduced = reduced.iter().map(|k| -k).collect();
  }
  if g == 1 && !flip {
    return None;
  }
  crate::evaluator::evaluate_expr_to_expr(&div2(
    Expr::Integer(c),
    coeffs_to_expr(&reduced, var),
  ))
  .ok()
}

/// Try to integrate a rational function (numerator/denominator where both are polynomials).
/// Uses polynomial long division + partial fraction decomposition.
///
/// Integer long division needs a leading divisor coefficient of ±1, so an
/// improper fraction over a non-monic denominator is pseudo-divided first:
/// scaling the numerator by `a^(degree difference + 1)` makes every step
/// exact, and the factor comes straight back out because the antiderivative
/// is linear in the numerator. Without it `(1 + x^3)/(1 + 2*x^2)` did not
/// integrate at all.
fn try_integrate_rational(
  num_expr: &Expr,
  den_expr: &Expr,
  var: &str,
) -> Option<Expr> {
  try_integrate_rational_by_factors(num_expr, den_expr, var)
    .or_else(|| integrate_rational_hermite(num_expr, den_expr, var))
}

/// ∫ P/Q dx for a denominator with repeated factors the factor-based rules
/// do not cover (`1/(1 + x^2)^2`), by Hermite–Ostrogradsky reduction:
/// with `Q1 = gcd(Q, Q')` and `Q2 = Q/Q1`,
///   ∫ P/Q dx = P1/Q1 + ∫ P2/Q2 dx,   deg P1 < deg Q1, deg P2 < deg Q2,
/// where `P = P1' Q2 - P1 H + P2 Q1` with `H = Q1' Q2/Q1` fixes `P1` and
/// `P2` as a linear system. `Q2` is square-free, so the remaining integral
/// is left to the factor-based rules.
fn integrate_rational_hermite(
  num_expr: &Expr,
  den_expr: &Expr,
  var: &str,
) -> Option<Expr> {
  use crate::functions::polynomial_ast::is_polynomial;
  let eval = |name: &str, args: Vec<Expr>| {
    crate::evaluator::evaluate_function_call_ast(name, &args).ok()
  };
  let x = id_expr(var);
  if !is_polynomial(num_expr, var) || !is_polynomial(den_expr, var) {
    return None;
  }
  // Rational-number coefficients only.
  let numeric_coefficients = |e: &Expr| {
    matches!(
      &eval("CoefficientList", vec![e.clone(), x.clone()]),
      Some(Expr::List(c)) if c.iter().all(|c| matches!(c, Expr::Integer(_))
        || matches!(c, Expr::FunctionCall { name, .. } if name == "Rational"))
    )
  };
  if !numeric_coefficients(num_expr) || !numeric_coefficients(den_expr) {
    return None;
  }
  let degree = |e: &Expr| match eval("Exponent", vec![e.clone(), x.clone()]) {
    Some(Expr::Integer(n)) if n >= 0 => Some(n as usize),
    _ => None,
  };
  let d = |e: &Expr| eval("D", vec![e.clone(), x.clone()]);
  let den = eval("Expand", vec![den_expr.clone()])?;
  let q1 = eval("PolynomialGCD", vec![den.clone(), d(&den)?])?;
  let m = degree(&q1)?;
  if m == 0 {
    return None;
  }
  let quotient = eval(
    "PolynomialQuotient",
    vec![num_expr.clone(), den.clone(), x.clone()],
  )?;
  let rem = eval(
    "PolynomialRemainder",
    vec![num_expr.clone(), den.clone(), x.clone()],
  )?;
  let q2 = eval(
    "PolynomialQuotient",
    vec![den.clone(), q1.clone(), x.clone()],
  )?;
  let h = eval(
    "PolynomialQuotient",
    vec![times2(d(&q1)?, q2.clone()), q1.clone(), x.clone()],
  )?;
  let n = degree(&q2)?;
  let unknown = |prefix: &str, i: usize| {
    Expr::Identifier(format!("{var}$hermite{prefix}{i}"))
  };
  let poly = |prefix: &str, len: usize| {
    plus(
      (0..len)
        .map(|i| {
          times2(
            unknown(prefix, i),
            pow2(x.clone(), Expr::Integer(i as i128)),
          )
        })
        .collect(),
    )
  };
  let p1 = poly("c", m);
  let p2 = poly("d", n);
  let residual = minus2(
    rem,
    plus(vec![
      times2(d(&p1)?, q2.clone()),
      neg1(times2(p1.clone(), h)),
      times2(p2.clone(), q1.clone()),
    ]),
  );
  let coefficient_list = eval(
    "CoefficientList",
    vec![eval("Expand", vec![residual])?, x.clone()],
  )?;
  let Expr::List(coefficients) = &coefficient_list else {
    return None;
  };
  let equations: Vec<Expr> = coefficients
    .iter()
    .map(|c| call("Equal", vec![c.clone(), Expr::Integer(0)]))
    .collect();
  let unknowns: Vec<Expr> = (0..m)
    .map(|i| unknown("c", i))
    .chain((0..n).map(|j| unknown("d", j)))
    .collect();
  let solved = eval(
    "Solve",
    vec![Expr::List(equations.into()), Expr::List(unknowns.into())],
  )?;
  let Expr::List(solutions) = &solved else {
    return None;
  };
  let [solution] = solutions.as_slice() else {
    return None;
  };
  let apply = |e: Expr| eval("ReplaceAll", vec![e, solution.clone()]);
  // Factored, as wolframscript writes it: `(t*(5 + 3*t^2))/(8*(1 + t^2)^2)`.
  let rational = eval("Factor", vec![apply(div2(p1, q1))?])?;
  let rest = eval("Together", vec![apply(div2(p2, q2))?])?;
  let prefix = format!("{var}$hermite");
  let unresolved = |e: &Expr| {
    let mut found = false;
    rewrite_subexprs(e, &mut |sub| {
      if matches!(sub, Expr::Identifier(name) if name.starts_with(&prefix)) {
        found = true;
      }
      Some(None)
    });
    found
  };
  if unresolved(&rational) || unresolved(&rest) {
    return None;
  }
  let mut parts = vec![rational];
  if !matches!(quotient, Expr::Integer(0)) {
    parts.push(integrate(&quotient, var)?);
  }
  if !matches!(rest, Expr::Integer(0)) {
    parts.push(integrate(&rest, var)?);
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(parts)).ok()
}

fn try_integrate_rational_by_factors(
  num_expr: &Expr,
  den_expr: &Expr,
  var: &str,
) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    coeffs_to_expr, expand_and_combine, extract_poly_coeffs,
  };
  let num_coeffs = extract_poly_coeffs(&expand_and_combine(num_expr), var)?;
  let den_coeffs = extract_poly_coeffs(&expand_and_combine(den_expr), var)?;
  if let Some(common) =
    crate::functions::polynomial_ast::poly_gcd(&num_coeffs, &den_coeffs)
    && common.len() > 1
  {
    let (num, nr) =
      crate::functions::polynomial_ast::poly_long_divide(&num_coeffs, &common);
    let (den, dr) =
      crate::functions::polynomial_ast::poly_long_divide(&den_coeffs, &common);
    if nr.iter().chain(dr.iter()).all(|c| *c == 0)
      && den.len() < den_coeffs.len()
    {
      // The reduced quotient goes back through the general integrator:
      // the rational one alone misses forms the others handle, such as a
      // linear denominator with a non-integer root (`1/(1 - 2 x)` left from
      // `x/(x - 2 x^2)`), and integration by parts then took over.
      // The integer content cancels too, so that `2/(2 - 4 x)` does not
      // integrate to `Log[2 - 4 x]` where Wolfram, cancelling first, writes
      // `Log[1 - 2 x]`.
      let content = num.iter().chain(den.iter()).copied().fold(0, gcd_i128);
      let (num, den) = if content > 1 {
        (
          num.iter().map(|c| c / content).collect::<Vec<_>>(),
          den.iter().map(|c| c / content).collect::<Vec<_>>(),
        )
      } else {
        (num, den)
      };
      let quotient = crate::evaluator::evaluate_expr_to_expr(&div2(
        coeffs_to_expr(&num, var),
        coeffs_to_expr(&den, var),
      ))
      .ok()?;
      return integrate(&quotient, var);
    }
  }
  // An integer content shared by numerator and denominator cancels as
  // well: Wolfram integrates `2 x/(-2 + 2 x)` as `x/(-1 + x)`.
  let content = num_coeffs
    .iter()
    .chain(den_coeffs.iter())
    .copied()
    .fold(0, gcd_i128);
  if content > 1 && den_coeffs.len() > 1 {
    let reduce = |coeffs: &[i128]| -> Vec<i128> {
      coeffs.iter().map(|c| c / content).collect()
    };
    // Evaluated, so that a remaining numerator content is pulled out as a
    // constant factor the way it is for the quotient typed in directly.
    let quotient = crate::evaluator::evaluate_expr_to_expr(&div2(
      coeffs_to_expr(&reduce(&num_coeffs), var),
      coeffs_to_expr(&reduce(&den_coeffs), var),
    ))
    .ok()?;
    return integrate(&quotient, var);
  }
  // A linear denominator with entirely negative coefficients is first
  // made positive, keeping the logarithm on the same branch as Wolfram.
  if den_coeffs.len() == 2 && den_coeffs.iter().all(|c| *c < 0) {
    let numerator = num_coeffs
      .iter()
      .map(|c| c.checked_neg())
      .collect::<Option<Vec<_>>>()?;
    let denominator = den_coeffs
      .iter()
      .map(|c| c.checked_neg())
      .collect::<Option<Vec<_>>>()?;
    return try_integrate_rational(
      &coeffs_to_expr(&numerator, var),
      &coeffs_to_expr(&denominator, var),
      var,
    );
  }
  let den_lead = *den_coeffs.last()?;
  // A monomial denominator gives a Laurent polynomial. Integrate its
  // terms through the canonical power rules, so the simple pole yields
  // Log[x] instead of a logarithmic derivative such as Log[x^2]/2.
  if den_coeffs.len() > 1
    && den_coeffs[..den_coeffs.len() - 1].iter().all(|c| *c == 0)
  {
    let degree = (den_coeffs.len() - 1) as i128;
    let mut primitives = Vec::new();
    for (power, coefficient) in num_coeffs.iter().enumerate() {
      if *coefficient == 0 {
        continue;
      }
      let term = times2(
        Expr::Integer(*coefficient),
        pow(id_expr(var), Expr::Integer(power as i128 - degree)),
      );
      let term = crate::evaluator::evaluate_expr_to_expr(&term).ok()?;
      primitives.push(integrate(&term, var)?);
    }
    let primitive =
      crate::evaluator::evaluate_expr_to_expr(&plus(primitives)).ok()?;
    return Some(div2(primitive, Expr::Integer(den_lead)));
  }
  if den_coeffs.len() == 2
    && den_coeffs[0] != 0
    && num_coeffs.len() >= 2
    && !(num_coeffs.len() == 2 && den_lead.abs() == 1)
  {
    // Substitute t = a*x+b before integrating. This also fixes the
    // integration constant selected by Wolfram's linear substitution.
    let content = num_coeffs.iter().copied().fold(0, gcd_i128);
    let content = if *num_coeffs.last()? < 0 {
      content.checked_neg()?
    } else {
      content
    };
    if content == 0 {
      return Some(Expr::Integer(0));
    }
    let primitive = num_coeffs
      .iter()
      .map(|n| n.checked_div(content))
      .collect::<Option<Vec<_>>>()?;
    let inverse = div2(
      minus2(id_expr(var), Expr::Integer(den_coeffs[0])),
      Expr::Integer(den_lead),
    );
    let transformed = crate::syntax::substitute_variable(
      &coeffs_to_expr(&primitive, var),
      var,
      &inverse,
    );
    let transformed =
      div2(transformed, times2(Expr::Integer(den_lead), id_expr(var)));
    let transformed =
      crate::evaluator::evaluate_expr_to_expr(&call1("Expand", transformed))
        .ok()?;
    let mut primitive = integrate(&transformed, var)?;
    if content < 0 && (den_coeffs[0] < 0 || den_lead < 0) {
      let logarithm = call1("Log", id_expr(var));
      let coefficient = crate::functions::polynomial_ast::coefficient_ast(&[
        primitive.clone(),
        logarithm.clone(),
      ])
      .ok()?;
      if crate::functions::math_ast::expr_to_rational(&coefficient).is_some_and(
        |(n, _)| (n > 0 && den_coeffs[0] < 0) || (n < 0 && den_lead < 0),
      ) {
        primitive = crate::functions::polynomial_ast::substitute_expr(
          &primitive,
          &logarithm,
          &call1("Log", neg1(id_expr(var))),
        );
      }
    }
    let mut substituted =
      crate::syntax::substitute_variable(&primitive, var, den_expr);
    if let Expr::FunctionCall { name, args } = &primitive
      && name == "Plus"
      && (num_coeffs.len() == 2
        || args
          .iter()
          .filter(|term| !expr_contains_head(term, "Log"))
          .count()
          > 1)
    {
      substituted = crate::evaluator::evaluate_expr_to_expr(&call1(
        "Together",
        call1("Expand", substituted),
      ))
      .ok()?;
    }
    if num_coeffs.len() == 2 && den_lead < 0 {
      substituted =
        crate::evaluator::evaluate_expr_to_expr(&neg1(substituted)).ok()?;
      return Some(times2(Expr::Integer(content.checked_neg()?), substituted));
    }
    return Some(times2(Expr::Integer(content), substituted));
  }
  if num_coeffs.len() >= den_coeffs.len() && den_lead.abs() != 1 {
    let power = (num_coeffs.len() - den_coeffs.len() + 1) as u32;
    let scale = den_lead.checked_pow(power)?;
    let scaled = num_coeffs
      .iter()
      .map(|c| c.checked_mul(scale))
      .collect::<Option<Vec<i128>>>()?;
    let inner = try_integrate_rational_impl(
      &coeffs_to_expr(&scaled, var),
      den_expr,
      var,
    )?;
    // The factor stays as an outer denominator. wolframscript divides over
    // rationals from the start, so it prints `x/2 - ArcTan[Sqrt[2]*x]/(2*
    // Sqrt[2])` where this gives `(x - ArcTan[Sqrt[2]*x]/Sqrt[2])/2` — the
    // same value under a different common-denominator convention, which
    // `integrate_ast`'s simplify pass re-collects anyway.
    return Some(div2(inner, Expr::Integer(scale)));
  }
  try_integrate_rational_impl(num_expr, den_expr, var)
}

/// `∫ num/den` through `Apart`, when the denominator factors over the
/// rationals into pieces each of degree at most two; `None` otherwise.
fn integrate_via_partial_fractions(
  num: &[i128],
  den: &[i128],
  var: &str,
) -> Option<Expr> {
  use crate::functions::polynomial_ast::coeffs_to_expr;
  let quotient = div2(coeffs_to_expr(num, var), coeffs_to_expr(den, var));
  let parts = crate::evaluator::evaluate_function_call_ast(
    "Apart",
    &[quotient, id_expr(var)],
  )
  .ok()?;
  let terms = crate::functions::collect_additive_terms(&parts);
  if terms.len() < 2 {
    return None;
  }
  // Every piece must have a denominator of degree at most two, or the
  // term-by-term integration would recurse back here.
  let small = |t: &Expr| {
    let den = crate::evaluator::evaluate_function_call_ast(
      "Denominator",
      std::slice::from_ref(t),
    )
    .ok();
    den
      .and_then(|d| {
        crate::functions::polynomial_ast::extract_poly_coeffs(
          &crate::functions::polynomial_ast::expand_and_combine(&d),
          var,
        )
      })
      .is_some_and(|c| c.len() <= 3)
  };
  if !terms.iter().all(small) {
    return None;
  }
  // Each piece's constant is distributed over its antiderivative, as
  // wolframscript writes it: `-1/5*ArcTan[x] + Log[1 + x^2]/5`.
  let integrals = terms
    .iter()
    .map(|t| {
      let primitive = integrate(t, var)?;
      crate::evaluator::evaluate_function_call_ast("Expand", &[primitive]).ok()
    })
    .collect::<Option<Vec<_>>>()?;
  crate::evaluator::evaluate_expr_to_expr(&plus(integrals)).ok()
}

fn try_integrate_rational_impl(
  num_expr: &Expr,
  den_expr: &Expr,
  var: &str,
) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    build_sum, coeffs_to_expr, divide_by_root, evaluate_poly,
    expand_and_combine, extract_poly_coeffs, find_integer_root,
    poly_long_divide,
  };

  // Step 1: Extract polynomial coefficients
  let num_expanded = expand_and_combine(num_expr);
  let den_expanded = expand_and_combine(den_expr);
  let num_coeffs = extract_poly_coeffs(&num_expanded, var)?;
  let den_coeffs = extract_poly_coeffs(&den_expanded, var)?;

  // Need at least degree 1 denominator
  if den_coeffs.len() <= 1 {
    return None;
  }

  // Step 2: Polynomial long division (if needed)
  let (quotient_integral, proper_num) = if num_coeffs.len() >= den_coeffs.len()
  {
    let (quotient, remainder) = poly_long_divide(&num_coeffs, &den_coeffs);
    // Check that division actually worked (poly_long_divide returns (vec![0], original) on failure)
    if quotient == vec![0] && remainder == num_coeffs {
      return None;
    }
    let quot_expr = coeffs_to_expr(&quotient, var);
    let quot_integral = integrate(&quot_expr, var)?;
    // If remainder is all zeros, just return the quotient integral
    if remainder.iter().all(|&c| c == 0) {
      return Some(quot_integral);
    }
    (Some(quot_integral), remainder)
  } else {
    (None, num_coeffs)
  };

  // If proper numerator is all zeros, return just quotient integral
  if proper_num.iter().all(|&c| c == 0) {
    return quotient_integral;
  }

  // A degree-2 denominator has one closed form covering every discriminant
  // sign and any leading coefficient, also used for the quadratic remainder
  // after extracting linear factors below.
  // Long division leaves trailing zero coefficients on the remainder, which
  // would make a degree-0 numerator look like a degree-2 one.
  let mut trimmed_num = proper_num.clone();
  while trimmed_num.len() > 1 && trimmed_num.last() == Some(&0) {
    trimmed_num.pop();
  }
  if den_coeffs.len() == 3
    && let Some(result) =
      integrate_linear_over_quadratic(&trimmed_num, &den_coeffs, var)
  {
    return Some(match quotient_integral {
      Some(qi) => plus2(qi, result),
      None => result,
    });
  }

  // Step 3: Factor denominator
  let gcd_coeff = den_coeffs
    .iter()
    .copied()
    .filter(|&c| c != 0)
    .fold(0i128, gcd_i128);
  if gcd_coeff == 0 {
    return None;
  }
  let reduced: Vec<i128> = den_coeffs.iter().map(|c| c / gcd_coeff).collect();
  let (sign, reduced) = if reduced.last().is_some_and(|&c| c < 0) {
    (-1i128, reduced.iter().map(|c| -c).collect::<Vec<_>>())
  } else {
    (1, reduced)
  };
  let overall_factor = gcd_coeff * sign;

  // Find integer roots
  let mut remaining = reduced.clone();
  let mut roots: Vec<i128> = Vec::new();

  loop {
    if remaining.len() <= 1 {
      break;
    }
    match find_integer_root(&remaining) {
      Some(root) => {
        roots.push(root);
        remaining = divide_by_root(&remaining, root);
      }
      None => break,
    }
  }

  // Remaining factor: if degree > 2, bail out
  // Trim trailing zeros from remaining
  while remaining.len() > 1 && remaining.last() == Some(&0) {
    remaining.pop();
  }
  // A single coefficient (zero or not) is a constant, i.e. degree 0.
  let remaining_deg = remaining.len().saturating_sub(1);
  if remaining_deg > 2 {
    // A cubic or higher factor without an integer root may still split
    // over the rationals (`-1 - 2 x - x^2 - 2 x^3` is `-(1 + 2 x)(1 + x^2)`):
    // integrate Apart's partial fractions term by term, and keep RootSum
    // for a denominator that is irreducible.
    if let Some(result) =
      integrate_via_partial_fractions(&proper_num, &den_coeffs, var)
    {
      return Some(match quotient_integral {
        Some(qi) => plus2(qi, result),
        None => result,
      });
    }
    let result = integrate_polynomial_residues(&proper_num, &den_coeffs, var)?;
    return Some(match quotient_integral {
      Some(qi) => plus2(qi, result),
      None => result,
    });
  }

  // Must have at least one root or a quadratic remaining to do something useful
  if roots.is_empty() && remaining_deg < 2 {
    return None;
  }

  // A leftover linear factor has a non-integer rational root (`3 + 2 x` in
  // `x (1 + x) (3 + 2 x)`), which the integer-root residues below do not
  // cover: its logarithm would be dropped. Integrate Apart's partial
  // fractions term by term instead.
  if remaining_deg == 1 {
    let result =
      integrate_via_partial_fractions(&proper_num, &den_coeffs, var)?;
    // Each linear logarithm is written positive at x = 0, the convention
    // of the integer-root residues below: Wolfram gives `Log[1 - 2 x]/10`
    // for the `1/(5 (-1 + 2 x))` piece of a larger partial fraction.
    let result = rewrite_subexprs(&result, &mut |e| {
      if let Expr::FunctionCall { name, args } = e
        && name == "Log"
        && let [arg] = args.as_slice()
        && let Some(c) = extract_poly_coeffs(&expand_and_combine(arg), var)
        && let [c0, c1] = c.as_slice()
        && *c0 < 0
      {
        let flipped =
          coeffs_to_expr(&[c0.checked_neg()?, c1.checked_neg()?], var);
        return Some(Some(call1("Log", flipped)));
      }
      Some(None)
    })?;
    let result = crate::evaluator::evaluate_expr_to_expr(&result).ok()?;
    return Some(match quotient_integral {
      Some(qi) => plus2(qi, result),
      None => result,
    });
  }

  // Sort roots for consistent output (descending, so linear factors appear in ascending order)
  roots.sort_by(|a, b| b.cmp(a));

  // Step 4: Compute residues for linear roots
  let mut log_terms: Vec<Expr> = Vec::new();

  for (i, &root) in roots.iter().enumerate() {
    let num_at_root = evaluate_poly(&proper_num, root);
    let mut den_product = 1i128;
    for (j, &other_root) in roots.iter().enumerate() {
      if i != j {
        den_product = den_product.checked_mul(root - other_root)?;
      }
    }
    // Include remaining factor evaluation
    if remaining_deg > 0 {
      let rem_at_root = evaluate_poly(&remaining, root);
      den_product = den_product.checked_mul(rem_at_root)?;
    } else if remaining.len() == 1 && remaining[0] != 0 && remaining[0] != 1 {
      den_product = den_product.checked_mul(remaining[0])?;
    }
    den_product = den_product.checked_mul(overall_factor)?;

    if den_product == 0 {
      return None;
    }

    // A_i = num_at_root / den_product as reduced fraction
    let (an, ad) = rat_reduce(num_at_root, den_product);
    if an == 0 {
      continue;
    }

    // Step 5: Build Log terms
    // Convention: argument is positive at x=0
    // root > 0: Log[root - x], root < 0: Log[-root + x], root = 0: Log[x]
    let log_arg = if den_coeffs.len() == 2 && quotient_integral.is_some() {
      coeffs_to_expr(&den_coeffs, var)
    } else if root == 0 {
      id_expr(var)
    } else if root > 0 {
      // Log[root - x]
      minus2(Expr::Integer(root), id_expr(var))
    } else {
      // root < 0: Log[-root + x]
      plus2(Expr::Integer(-root), id_expr(var))
    };

    let log_expr = call1("Log", log_arg);

    // Build coefficient * Log[...]
    let term = if ad == 1 {
      if an == 1 {
        log_expr
      } else if an == -1 {
        neg1(log_expr)
      } else {
        times2(Expr::Integer(an), log_expr)
      }
    } else {
      // Use Rational form: Rational[an, ad] * Log[...]
      // But for positive fractions, Wolfram outputs Log[...]/ad
      // and for negative, -Log[...]/ad, etc.
      let abs_an = an.abs();
      let frac_expr = if abs_an == 1 {
        div2(log_expr.clone(), Expr::Integer(ad))
      } else {
        times2(
          crate::functions::math_ast::make_rational(abs_an, ad),
          log_expr.clone(),
        )
      };
      if an < 0 { neg1(frac_expr) } else { frac_expr }
    };

    log_terms.push(term);
  }

  // Step 6 & 7: Handle quadratic part
  let mut quad_terms: Vec<Expr> = Vec::new();

  if remaining_deg == 2 {
    // Compute (Bx + C) numerator of partial fraction for quadratic factor.
    // Use polynomial identity:
    // proper_num(x) = sum(A_j * overall_factor * cofactor_j(x) * quad(x))
    //                 + (Bx + C) * overall_factor * linear_product(x)
    // where cofactor_j(x) = prod_{k!=j}(x - r_k), linear_product(x) = prod(x - r_j)
    //
    // Strategy: compute the sum as a rational polynomial, subtract from proper_num,
    // then divide by overall_factor * linear_product to get (Bx + C).

    // Build linear_product polynomial = prod(x - r_j)
    let mut lin_prod_poly = vec![1i128]; // start with constant 1
    for &root in &roots {
      // Multiply by (x - root): new[i] = old[i-1] - root * old[i]
      let mut new_poly = vec![0i128; lin_prod_poly.len() + 1];
      for (i, &coeff) in lin_prod_poly.iter().enumerate() {
        new_poly[i] -= root * coeff;
        new_poly[i + 1] += coeff;
      }
      lin_prod_poly = new_poly;
    }

    // Compute the sum of residue contributions as a rational polynomial.
    // Use a common denominator: multiply proper_num by LCM of all ad_j,
    // subtract the integer contributions, then divide.
    // First, collect residues as (an_j, ad_j) pairs.
    let mut residues: Vec<(i128, i128)> = Vec::new();
    for (i, &root) in roots.iter().enumerate() {
      let num_at_root = evaluate_poly(&proper_num, root);
      let mut den_prod = 1i128;
      for (j, &other_root) in roots.iter().enumerate() {
        if i != j {
          den_prod *= root - other_root;
        }
      }
      let rem_at_root = evaluate_poly(&remaining, root);
      den_prod *= rem_at_root;
      den_prod *= overall_factor;
      if den_prod == 0 {
        return None;
      }
      let (an, ad) = rat_reduce(num_at_root, den_prod);
      residues.push((an, ad));
    }

    // Compute LCM of all denominators
    let mut lcm = 1i128;
    for &(_, ad) in &residues {
      let g = gcd_i128(lcm, ad);
      lcm = (lcm / g).checked_mul(ad)?;
    }

    // Build: lcm * proper_num - sum(lcm/ad_j * an_j * overall_factor * cofactor_j * quad)
    // = lcm * (Bx + C) * overall_factor * linear_product
    let mut residual: Vec<i128> = proper_num.iter().map(|&c| c * lcm).collect();
    // Pad to degree of den
    let target_deg = den_coeffs.len() - 1;
    while residual.len() <= target_deg {
      residual.push(0);
    }

    let quad_poly = remaining.clone(); // [c, b, 1]

    for (i, &_root) in roots.iter().enumerate() {
      let (an, ad) = residues[i];
      let scale = (lcm / ad) * an * overall_factor;

      // Build cofactor_j(x) = prod_{k!=j}(x - r_k)
      let mut cofactor = vec![1i128];
      for (j, &other_root) in roots.iter().enumerate() {
        if i != j {
          let mut new_poly = vec![0i128; cofactor.len() + 1];
          for (k, &coeff) in cofactor.iter().enumerate() {
            new_poly[k] -= other_root * coeff;
            new_poly[k + 1] += coeff;
          }
          cofactor = new_poly;
        }
      }

      // Multiply cofactor by quad_poly
      let mut product = vec![0i128; cofactor.len() + quad_poly.len() - 1];
      for (ci, &cv) in cofactor.iter().enumerate() {
        for (qi, &qv) in quad_poly.iter().enumerate() {
          product[ci + qi] += cv * qv;
        }
      }

      // Subtract scale * product from residual
      for (k, &pv) in product.iter().enumerate() {
        if k < residual.len() {
          residual[k] -= scale * pv;
        }
      }
    }

    // Now residual = lcm * (Bx + C) * overall_factor * linear_product
    // Divide residual by (overall_factor * linear_product)
    let mut divisor_poly = lin_prod_poly.clone();
    // Multiply divisor by overall_factor
    for c in &mut divisor_poly {
      *c *= overall_factor;
    }
    // Polynomial division: residual / divisor_poly should give (lcm * B)x + (lcm * C)
    // Use poly_long_divide
    let (bc_scaled, rem_check) = poly_long_divide(&residual, &divisor_poly);
    if !rem_check.iter().all(|&c| c == 0) {
      return None;
    }

    // Trim trailing zeros from bc_scaled
    let mut bc_scaled = bc_scaled;
    while bc_scaled.len() > 1 && bc_scaled.last() == Some(&0) {
      bc_scaled.pop();
    }

    // bc_scaled should be degree 1: [lcm*C, lcm*B]
    if bc_scaled.len() > 2 {
      return None;
    }
    let primitive =
      integrate_linear_over_quadratic(&bc_scaled, &remaining, var)?;
    for term in crate::functions::collect_additive_terms(&primitive) {
      quad_terms.push(div2(term, Expr::Integer(lcm)));
    }
  } else if remaining_deg == 0 && roots.is_empty() {
    // No roots and no quadratic - can't decompose
    return None;
  }

  // Step 8: Combine all terms
  let mut all_terms: Vec<Expr> = Vec::new();
  if let Some(qi) = quotient_integral {
    all_terms.push(qi);
  }
  // ArcTan terms come before Log terms in Wolfram output ordering
  // Actually, looking at the expected outputs:
  // x/(1-x^3) → -(ArcTan[...]/Sqrt[3]) - Log[1 - x]/3 + Log[1 + x + x^2]/6
  // (2x+3)/(x^2+x+1) → (4*ArcTan[...])/Sqrt[3] + Log[...]
  // So ArcTan terms come first, then Log terms
  all_terms.extend(quad_terms);
  all_terms.extend(log_terms);

  if all_terms.is_empty() {
    return None;
  }

  Some(build_sum(all_terms))
}

/// LIATE priority for integration by parts: higher = choose as u first
/// Log > Inverse trig > Algebraic > Trig > Exponential
fn liate_priority(expr: &Expr, var: &str) -> i32 {
  match expr {
    Expr::FunctionCall { name, .. } => match name.as_str() {
      "Log" => 5,
      "ArcSin" | "ArcCos" | "ArcTan" => 4,
      "Sin" | "Cos" | "Tan" | "Sec" | "Csc" | "Cot" | "Sinh" | "Cosh" => 2,
      "Exp" => 1,
      _ => 3,
    },
    // x, x^n => algebraic
    Expr::Identifier(_) => 3,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    }
      // Any constant^(var-dependent) is exponential (E^x, e^x, 2^x, etc.)
      if is_constant_wrt(left, var) && !is_constant_wrt(right, var) => {
        1
      }
    _ => 3,
  }
}

/// Convert FunctionCall("Power", [base, exp]) → BinaryOp(Power, base, exp)
/// so that times_ast can combine powers with matching bases.
fn normalize_power(expr: Expr) -> Expr {
  if let Expr::FunctionCall { ref name, ref args } = expr
    && name == "Power"
    && args.len() == 2
  {
    return pow2(args[0].clone(), args[1].clone());
  }
  expr
}

/// Check if an expression is a pure exponential E^f(x).
fn is_exponential(expr: &Expr) -> bool {
  matches!(expr, Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    ..
  } if matches!(left.as_ref(), Expr::Constant(c) if c == "E"))
}

/// Compare two expressions by their string representation.
pub(crate) fn expr_str_eq(a: &Expr, b: &Expr) -> bool {
  expr_to_string(a) == expr_to_string(b)
}

/// Try to remove a specific factor from a product expression.
/// E.g., try_remove_factor(Times[2, E^x, (-1+x)], E^x) → Some(Times[2, (-1+x)])
/// E.g., try_remove_factor(E^x, E^x) → Some(Integer(1))
fn try_remove_factor(expr: &Expr, factor: &Expr) -> Option<Expr> {
  if expr_str_eq(expr, factor) {
    return Some(Expr::Integer(1));
  }
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      for (i, arg) in args.iter().enumerate() {
        if expr_str_eq(arg, factor) {
          let remaining: Vec<_> = args
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, a)| a.clone())
            .collect();
          return Some(if remaining.len() == 1 {
            remaining.into_iter().next().unwrap()
          } else {
            times(remaining)
          });
        }
      }
      None
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if expr_str_eq(left, factor) {
        Some(*right.clone())
      } else if expr_str_eq(right, factor) {
        Some(*left.clone())
      } else {
        None
      }
    }
    _ => None,
  }
}

std::thread_local! {
  // Radicands whose square root an antiderivative was built through by a
  // substitution (`t = x/Sqrt[q]`, `u = Sqrt[q]`, elliptic, piecewise
  // constant `(c x^m)^r/x^(m r)`). Such a primitive is only continuous
  // where `q` keeps its sign, so a definite integral across a zero of `q`
  // must not use it.
  static BRANCH_RADICANDS: std::cell::RefCell<Vec<Expr>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

/// Record that the antiderivative being built passes through `Sqrt[q]`.
fn note_branch_radicand(q: &Expr) {
  BRANCH_RADICANDS.with(|r| r.borrow_mut().push(q.clone()));
}

/// The value of an antiderivative built through `Sqrt[q]` at a bound
/// `point` where `q` vanishes, approached from the side of `other` (the
/// interval's other bound). Direct substitution divides by `Sqrt[0]`; the
/// one-sided limit replaces each half-integer power `q^(p/2)` by its limit
/// instead: 0 for `p > 0`, and for `p < 0` an infinity in the direction of
/// `1` where `q > 0` and of `I^p` where `q < 0` (the principal root of a
/// negative `q` is `I Sqrt[-q]`). `None` when no noted radicand vanishes
/// at `point`, or the limit is not a finite number.
fn branch_point_value(
  antideriv: &Expr,
  var: &str,
  point: &Expr,
  other: &Expr,
  radicands: &[Expr],
) -> Option<Expr> {
  use crate::functions::math_ast::try_eval_to_f64;
  let (p, o) = (try_eval_to_f64(point)?, try_eval_to_f64(other)?);
  if !(p.is_finite() && o.is_finite()) || p == o {
    return None;
  }
  let side = p + (o - p) * 1e-6;
  let mut rules = Vec::new();
  for q in radicands {
    let at = |v: &Expr| {
      crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_variable(q, var, v),
      )
      .ok()
    };
    if !matches!(at(point)?, Expr::Integer(0)) {
      continue;
    }
    let sign = try_eval_to_f64(&at(&Expr::Real(side))?)?;
    if sign == 0.0 {
      return None;
    }
    let direction = if sign > 0.0 { "1" } else { "I" };
    let rule = crate::syntax::string_to_expr(&format!(
      "Power[WoxiBranchRadicand$, p_Rational /; Denominator[p] == 2] :> \
       If[p > 0, 0, DirectedInfinity[{direction}^Numerator[p]]]"
    ))
    .ok()?;
    let q = crate::evaluator::evaluate_expr_to_expr(q).ok()?;
    rules.push(crate::syntax::substitute_variable(
      &rule,
      "WoxiBranchRadicand$",
      &q,
    ));
  }
  if rules.is_empty() {
    return None;
  }
  rules.push(Expr::Rule {
    pattern: Box::new(Expr::Identifier(var.to_string())),
    replacement: Box::new(point.clone()),
  });
  let value = crate::evaluator::evaluate_expr_to_expr(&call(
    "ReplaceAll",
    vec![antideriv.clone(), Expr::List(rules.into())],
  ))
  .ok()?;
  let finite = crate::functions::predicate_ast::is_numeric_q(&value)
    && !crate::syntax::expr_to_string(&value).contains("Infinity")
    && !crate::syntax::expr_to_string(&value).contains("Indeterminate");
  finite.then_some(value)
}

/// A definite integral whose antiderivative was built through `Sqrt[q]`,
/// across a real zero of `q` (a branch point): the antiderivative is only
/// continuous on either side of it, so the range is split at the zeros and
/// each piece integrated on its own, with one-sided values at the zeros
/// (`branch_point_value`). Beyond the zero the integrand is complex, as
/// wolframscript's result is:
/// `Integrate[1/((x^2 + 4) Sqrt[1 - x^2]), {x, 0, 2}]` is
/// `(Pi - I*ArcTanh[Sqrt[5/3]])/(2*Sqrt[5])`. The sum is checked against a
/// numerical integration, so a primitive that jumps elsewhere is not
/// trusted; `None` leaves the integral unevaluated.
fn integrate_across_branch_points(
  integrand: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
  radicands: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::math_ast::{
    try_eval_to_f64, try_extract_complex_float,
  };
  let (Some(l), Some(h)) = (try_eval_to_f64(lo), try_eval_to_f64(hi)) else {
    return Ok(None);
  };
  if !(l.is_finite() && h.is_finite()) || l >= h {
    return Ok(None);
  }
  let x = Expr::Identifier(var.to_string());
  let mut zeros: Vec<(f64, Expr)> = Vec::new();
  for q in radicands {
    let solved = crate::evaluator::evaluate_expr_to_expr(&call(
      "Solve",
      vec![
        call("Equal", vec![q.clone(), Expr::Integer(0)]),
        x.clone(),
        Expr::Identifier("Reals".into()),
      ],
    ))?;
    let Expr::List(sols) = &solved else {
      return Ok(None);
    };
    for sol in sols {
      let Expr::List(rules) = sol else {
        return Ok(None);
      };
      let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
        return Ok(None);
      };
      let Some(z) = try_eval_to_f64(replacement) else {
        return Ok(None);
      };
      if l < z && z < h && !zeros.iter().any(|(w, _)| (w - z).abs() < 1e-12) {
        zeros.push((z, replacement.as_ref().clone()));
      }
    }
  }
  if zeros.is_empty() {
    return Ok(None);
  }
  zeros.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
  let mut bounds = vec![lo.clone()];
  bounds.extend(zeros.into_iter().map(|(_, z)| z));
  bounds.push(hi.clone());
  let mut pieces = Vec::new();
  for w in bounds.windows(2) {
    let piece = integrate_ast(&[
      integrand.clone(),
      Expr::List(vec![x.clone(), w[0].clone(), w[1].clone()].into()),
    ])?;
    if matches!(&piece, Expr::FunctionCall { name, .. } if name == "Integrate")
    {
      return Ok(None);
    }
    pieces.push(piece);
  }
  let result = crate::evaluator::evaluate_expr_to_expr(&call(
    "Simplify",
    vec![plus(pieces)],
  ))?;
  let as_complex = |e: &Expr| {
    let n =
      crate::evaluator::evaluate_expr_to_expr(&call1("N", e.clone())).ok()?;
    try_eval_to_f64(&n)
      .map(|r| (r, 0.0))
      .or_else(|| try_extract_complex_float(&n))
  };
  let Some(exact) = as_complex(&result) else {
    return Ok(None);
  };
  let numeric = nintegrate_ast(&[
    integrand.clone(),
    Expr::List(vec![x, lo.clone(), hi.clone()].into()),
  ])?;
  let Some(numeric) = as_complex(&numeric) else {
    return Ok(None);
  };
  let error = (exact.0 - numeric.0).hypot(exact.1 - numeric.1);
  let scale = numeric.0.hypot(numeric.1).max(1.0);
  Ok((error <= 1e-6 * scale).then_some(result))
}

/// Whether the even radicand `q` (`a + b x^2` or `c x^m`) vanishes or
/// changes sign strictly inside `(lo, hi)`: its sign at the ends and, when
/// the interval contains it, at 0 (its only extremum) disagree, or it is 0
/// at 0.
fn radicand_vanishes_inside(q: &Expr, var: &str, lo: &Expr, hi: &Expr) -> bool {
  let at = |v: f64| -> Option<f64> {
    let point = crate::syntax::substitute_variable(q, var, &Expr::Real(v));
    let value = crate::evaluator::evaluate_expr_to_expr(&point).ok()?;
    crate::functions::math_ast::try_eval_to_f64(&value)
  };
  let bound = |e: &Expr| -> Option<f64> {
    if is_infinity(e) {
      Some(1e8)
    } else if is_negative_infinity(e) {
      Some(-1e8)
    } else {
      crate::functions::math_ast::try_eval_to_f64(e)
    }
  };
  // Unknown bounds or values: no proof of continuity.
  let (Some(l), Some(h)) = (bound(lo), bound(hi)) else {
    return true;
  };
  let (l, h) = (l.min(h), l.max(h));
  let mut values = vec![at(l), at(h)];
  if l < 0.0 && 0.0 < h {
    values.push(at(0.0));
  }
  let Some(values) = values.into_iter().collect::<Option<Vec<f64>>>() else {
    return true;
  };
  let interior_zero = l < 0.0 && 0.0 < h && values[2] == 0.0;
  interior_zero
    || values.iter().any(|v| *v > 0.0) && values.iter().any(|v| *v < 0.0)
}

std::thread_local! {
  // Recursion depth counter for integration by parts
  static IBP_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Check if expr is a polynomial in var (derivatives eventually reach 0).
fn is_polynomial_in(expr: &Expr, var: &str) -> bool {
  let mut current = expr.clone();
  for _ in 0..20 {
    if matches!(&current, Expr::Integer(0)) {
      return true;
    }
    match differentiate(&current, var) {
      Ok(d) => current = simplify(d),
      Err(_) => return false,
    }
  }
  false
}

/// Match `1/p(x)` where `p` is an irreducible-looking univariate polynomial
/// of degree ≥ 5 with no rational roots. Returns the wolframscript-style
/// `RootSum[Function[p in #1], Function[Log[x - #1] / p'(#1)]]` antiderivative.
/// Returns `None` for everything else, leaving the standard integration
/// rules in charge for low-degree denominators that have closed forms.
fn try_integrate_one_over_poly_rootsum(expr: &Expr, var: &str) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    expand_and_combine, extract_poly_coeffs, find_integer_root,
  };
  use BinaryOperator as B;
  // Match `Power[poly, -1]` in either BinaryOp or FunctionCall form.
  let poly_raw: Expr = match expr {
    Expr::BinaryOp {
      op: B::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(-1)) => (**left).clone(),
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(-1)) =>
    {
      args[0].clone()
    }
    _ => return None,
  };
  // Need an integer-coefficient univariate polynomial in `var` of degree ≥ 5.
  let poly = expand_and_combine(&poly_raw);
  let coeffs = extract_poly_coeffs(&poly, var)?;
  if coeffs.len() < 6 {
    return None;
  }
  // Skip when wolframscript's preferred form is plain Log/ArcTan: any
  // polynomial with a rational root factors out a linear term and the
  // standard partial-fractions path takes over instead. (`find_integer_root`
  // is sufficient for monic polynomials, which is the common case here.)
  if find_integer_root(&coeffs).is_some() {
    return None;
  }
  integrate_polynomial_residues(&[1], &coeffs, var)
}

/// For a square-free denominator, each simple pole r contributes
/// n(r) Log[x-r] / p'(r). Keep polynomial content outside RootSum and
/// reduce the residue before multiplying by the logarithm.
fn integrate_polynomial_residues(
  numerator: &[i128],
  denominator: &[i128],
  var: &str,
) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    coeffs_to_expr, expand_and_combine, poly_gcd,
  };
  let content = denominator.iter().copied().fold(0, gcd_i128);
  let content = if *denominator.last()? < 0 {
    content.checked_neg()?
  } else {
    content
  };
  if content == 0 {
    return None;
  }
  let primitive = denominator
    .iter()
    .map(|c| c.checked_div(content))
    .collect::<Option<Vec<_>>>()?;
  let derivative = primitive
    .iter()
    .enumerate()
    .skip(1)
    .map(|(k, c)| c.checked_mul(k as i128))
    .collect::<Option<Vec<_>>>()?;
  if poly_gcd(&primitive, &derivative)?.len() != 1 {
    return None;
  }
  let numerator_content = numerator.iter().copied().fold(0, gcd_i128);
  let numerator_content = if *numerator.iter().rev().find(|c| **c != 0)? < 0 {
    numerator_content.checked_neg()?
  } else {
    numerator_content
  };
  let derivative_content = derivative.iter().copied().fold(0, gcd_i128);
  let numerator = numerator
    .iter()
    .map(|c| c.checked_div(numerator_content))
    .collect::<Option<Vec<_>>>()?;
  let derivative = derivative
    .iter()
    .map(|c| c.checked_div(derivative_content))
    .collect::<Option<Vec<_>>>()?;
  let poly = coeffs_to_expr(&primitive, var);
  let pprime = coeffs_to_expr(&derivative, var);
  let numerator = coeffs_to_expr(&numerator, var);
  let residue =
    crate::functions::polynomial_ast::cancel_ast(&[div2(numerator, pprime)])
      .ok()?;
  let (num, den) =
    crate::functions::polynomial_ast::together::extract_num_den(&residue);
  // Substitute `x → #1` in both poly and p' to build the Function bodies.
  let poly_in_slot =
    crate::syntax::substitute_variable(&poly, var, &Expr::Slot(1));
  let num_in_slot =
    crate::syntax::substitute_variable(&num, var, &Expr::Slot(1));
  let den_in_slot = crate::syntax::substitute_variable(
    &expand_and_combine(&den),
    var,
    &Expr::Slot(1),
  );
  // Inner function body: Log[x - #1] / p'(#1).
  let var_expr = id_expr(var);
  let log_arg = minus2(var_expr, Expr::Slot(1));
  let log_term = call1("Log", log_arg);
  let body = div2(
    expand_and_combine(&times2(log_term, num_in_slot)),
    den_in_slot,
  );
  let body = crate::evaluator::evaluate_expr_to_expr(&body).ok()?;
  let log_fn = Expr::Function {
    body: Box::new(body),
  };
  let poly_fn = Expr::Function {
    body: Box::new(poly_in_slot),
  };
  Some(times2(
    div2(
      Expr::Integer(numerator_content),
      Expr::Integer(content.checked_mul(derivative_content)?),
    ),
    call("RootSum", vec![poly_fn, log_fn]),
  ))
}

/// Closed-form integration of polynomial × constant-base exponential:
/// ∫ P(x) * a^(c*x) dx = a^(c*x) * Σ_{k=0}^{deg} (-1)^k * P^(k)(x) / r^(k+1)
/// where r = c * Log[a] is the effective rate.
fn try_integrate_poly_times_const_exp(
  poly: &Expr,
  exponential: &Expr,
  base: &Expr,
  coeff: &Expr,
  var: &str,
) -> Option<Expr> {
  // For base E, Log[E] = 1, so rate = coeff directly.
  // For other bases, rate = coeff * Log[base].
  let rate = if matches!(base, Expr::Constant(c) if c == "E") {
    simplify(coeff.clone())
  } else {
    let log_base = call1("Log", base.clone());
    simplify(times2(coeff.clone(), log_base))
  };

  // Collect derivatives of poly until we reach 0
  let mut derivs = vec![poly.clone()];
  let mut current = poly.clone();
  for _ in 0..20 {
    match differentiate(&current, var) {
      Ok(d) => {
        let d = simplify(d);
        if matches!(&d, Expr::Integer(0)) {
          break;
        }
        derivs.push(d.clone());
        current = d;
      }
      Err(_) => return None,
    }
  }

  // For numeric rates (e.g., base E with fractional coeff), compute each term
  // directly with 1/rate^(k+1) to get clean integer coefficients.
  // For symbolic rates (non-E bases involving Log), use the common-denominator
  // form: (exponential * Σ P^(k)(x)*rate^(n-1-k)) / rate^n.
  let is_numeric_rate = matches!(&rate, Expr::Integer(_))
    || matches!(&rate, Expr::FunctionCall { name, .. } if name == "Rational");

  let n = derivs.len();

  if is_numeric_rate {
    // Direct approach: Σ (-1)^k * P^(k)(x) / rate^(k+1)
    let inv_rate =
      crate::functions::math_ast::divide_ast(&[Expr::Integer(1), rate.clone()])
        .unwrap_or_else(|_| div2(Expr::Integer(1), rate.clone()));

    let mut num_terms = Vec::new();
    for (k, deriv) in derivs.iter().enumerate() {
      let k1 = k as i128 + 1;
      let inv_rate_factor = if k1 == 1 {
        inv_rate.clone()
      } else {
        crate::functions::math_ast::power_two(&inv_rate, &Expr::Integer(k1))
          .unwrap_or_else(|_| pow2(inv_rate.clone(), Expr::Integer(k1)))
      };

      let mut term = simplify(times2(deriv.clone(), inv_rate_factor));

      if k % 2 == 1 {
        term = simplify(times2(Expr::Integer(-1), term));
      }

      num_terms.push(term);
    }

    let numerator = if num_terms.len() == 1 {
      num_terms.into_iter().next().unwrap()
    } else {
      let combined = plus(num_terms);
      crate::functions::polynomial_ast::expand_and_combine(&combined)
    };

    let result = simplify(times2(exponential.clone(), numerator));

    Some(result)
  } else {
    // Common-denominator approach: (exponential * Σ P^(k)(x)*rate^(n-1-k)) / rate^n
    let mut num_terms = Vec::new();
    for (k, deriv) in derivs.iter().enumerate() {
      let rate_power = n as i128 - 1 - k as i128;
      let rate_factor = if rate_power == 0 {
        Expr::Integer(1)
      } else if rate_power == 1 {
        rate.clone()
      } else {
        pow2(rate.clone(), Expr::Integer(rate_power))
      };

      let mut term = simplify(times2(deriv.clone(), rate_factor));

      if k % 2 == 1 {
        term = simplify(times2(Expr::Integer(-1), term));
      }

      num_terms.push(term);
    }

    let numerator = if num_terms.len() == 1 {
      num_terms.into_iter().next().unwrap()
    } else {
      let combined = plus(num_terms);
      crate::functions::polynomial_ast::expand_and_combine(&combined)
    };

    let denom = if n == 1 {
      rate
    } else {
      pow2(rate, Expr::Integer(n as i128))
    };

    let result_num = simplify(times2(exponential.clone(), numerator));

    Some(div2(result_num, denom))
  }
}

/// Try u-substitution for a product of two factors: ∫ f(x) * g(h(x)) dx.
/// If f(x) is proportional to h'(x), the integral is (1/c) * G(h(x))
/// where G is the antiderivative of g and f(x) = c * h'(x).
fn try_u_substitution_binary(
  left: &Expr,
  right: &Expr,
  var: &str,
) -> Option<Expr> {
  // Try both orderings: left * g(right_inner) and right * g(left_inner)
  for (factor, composite) in [(left, right), (right, left)] {
    // Look for composite functions: Exp[h(x)], Sin[h(x)], Cos[h(x)], etc.
    let (outer_fn, inner) = match composite {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left: base,
        right: exp,
      } => {
        // E^h(x) or base^h(x)
        if matches!(base.as_ref(), Expr::Constant(c) if c == "E")
          || matches!(base.as_ref(), Expr::Identifier(c) if c == "E")
        {
          ("Exp", exp.as_ref())
        } else {
          continue;
        }
      }
      Expr::FunctionCall { name, args }
        if args.len() == 1
          && matches!(name.as_str(), "Sin" | "Cos" | "Tan" | "Log" | "Exp") =>
      {
        (name.as_str(), &args[0])
      }
      _ => continue,
    };

    // Compute h'(x) and check if factor is proportional to h'(x)
    let h_deriv = differentiate(inner, var).ok()?;
    if is_constant_wrt(&h_deriv, var) && !is_constant_wrt(factor, var) {
      continue; // h'(x) is constant but factor depends on var — no match
    }
    // Try to compute factor / h'(x) and check if it's constant
    let ratio = crate::evaluator::evaluate_expr_to_expr(&div2(
      factor.clone(),
      h_deriv.clone(),
    ))
    .ok()?;
    if !is_constant_wrt(&ratio, var) {
      continue;
    }
    // factor = ratio * h'(x), so ∫ factor * g(h(x)) dx = ratio * G(h(x))
    // where G is the antiderivative of g.
    // Compute G(h(x)) directly based on the outer function.
    let antideriv_of_h = match outer_fn {
      "Exp" => composite.clone(), // G(Exp) = Exp, so G(h(x)) = Exp[h(x)]
      "Sin" => call1("Cos", inner.clone()), // ∫ Sin = -Cos → handle sign below
      "Cos" => call1("Sin", inner.clone()),
      _ => {
        continue; // Other functions: skip for now
      }
    };
    // For Sin, the antiderivative is -Cos, so flip the ratio sign
    let ratio = if outer_fn == "Sin" {
      crate::evaluator::evaluate_expr_to_expr(&neg1(ratio)).ok()?
    } else {
      ratio
    };
    // Multiply by the constant ratio
    let final_result =
      crate::evaluator::evaluate_expr_to_expr(&times2(ratio, antideriv_of_h))
        .ok()?;
    return Some(final_result);
  }
  // Strategy 2: ∫ c * f'(x) * f(x) dx = c * f(x)^2 / 2
  // More generally: ∫ c * h'(x) * g(h(x)) dx where one factor is
  // the derivative of the other (not wrapped in a composite function).
  for (candidate_h, other) in [(left, right), (right, left)] {
    // Skip trivial cases (variable itself)
    if matches!(candidate_h, Expr::Identifier(name) if name == var) {
      continue;
    }
    let h_deriv = differentiate(candidate_h, var).ok()?;
    if is_constant_wrt(&h_deriv, var) {
      continue; // h'(x) is constant — not useful
    }
    // Check if other = c * h'(x)
    let ratio =
      crate::evaluator::evaluate_expr_to_expr(&div2(other.clone(), h_deriv))
        .ok()?;
    if !is_constant_wrt(&ratio, var) {
      continue;
    }
    // ∫ c * h'(x) * h(x) dx = c * h(x)^2 / 2
    let result = crate::evaluator::evaluate_expr_to_expr(&times2(
      ratio,
      div2(
        pow2(candidate_h.clone(), Expr::Integer(2)),
        Expr::Integer(2),
      ),
    ))
    .ok()?;
    return Some(result);
  }
  // Strategy 3: ∫ c * h'(x) * h(x)^p dx = c * h(x)^(p+1)/(p+1) for a constant
  // power p ≠ -1, the u = h(x) substitution.  Catches e.g.
  //   ∫ x (a + b x^2)^p dx = (a + b x^2)^(p+1) / (2 b (p+1)).
  // Restricted to NON-integer p: integer powers are handled elsewhere and
  // Wolfram expands positive-integer results into polynomials (so the closed
  // form here would not match its output).
  for (composite, other) in [(left, right), (right, left)] {
    let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } = composite
    else {
      continue;
    };
    // base must depend on var; exp must be a constant, non-integer power.
    if is_constant_wrt(base, var)
      || !is_constant_wrt(exp, var)
      || matches!(exp.as_ref(), Expr::Integer(_))
    {
      continue;
    }
    let Ok(h_deriv) = differentiate(base, var) else {
      continue;
    };
    if is_constant_wrt(&h_deriv, var) {
      continue;
    }
    // other = c * h'(x)?
    let Ok(ratio) =
      crate::evaluator::evaluate_expr_to_expr(&div2(other.clone(), h_deriv))
    else {
      continue;
    };
    if !is_constant_wrt(&ratio, var) {
      continue;
    }
    // p + 1 (guaranteed ≠ 0 since p is not the integer -1)
    let Ok(p_plus_1) = crate::evaluator::evaluate_expr_to_expr(&plus2(
      *exp.clone(),
      Expr::Integer(1),
    )) else {
      continue;
    };
    if matches!(p_plus_1, Expr::Integer(0)) {
      continue;
    }
    // ratio * base^(p+1) / (p+1)
    let Ok(result) = crate::evaluator::evaluate_expr_to_expr(&times2(
      ratio,
      div2(pow2(*base.clone(), p_plus_1.clone()), p_plus_1),
    )) else {
      continue;
    };
    return Some(result);
  }
  None
}

/// Try integration by parts: ∫ u dv = u*v - ∫ v du
/// `factors` are the factors that depend on `var`.
/// We pick `u` using the LIATE heuristic and `dv` is the product of the remaining factors.
fn try_integration_by_parts(factors: &[&Expr], var: &str) -> Option<Expr> {
  if factors.len() < 2 {
    return None;
  }

  // Limit recursion depth to prevent infinite loops
  let depth = IBP_DEPTH.with(std::cell::Cell::get);
  if depth >= 5 {
    return None;
  }

  // Find the factor with the highest LIATE priority → that becomes u
  let mut best_u_idx = 0;
  let mut best_priority = liate_priority(factors[0], var);
  for (i, f) in factors.iter().enumerate().skip(1) {
    let p = liate_priority(f, var);
    if p > best_priority {
      best_priority = p;
      best_u_idx = i;
    }
  }

  let u = factors[best_u_idx];

  // dv is the product of the remaining factors
  let dv_factors: Vec<&Expr> = factors
    .iter()
    .enumerate()
    .filter(|(i, _)| *i != best_u_idx)
    .map(|(_, f)| *f)
    .collect();

  // Special case: polynomial × constant-base exponential (including E base)
  // Use closed-form formula: ∫ P(x)*a^(cx) dx = a^(cx) * Σ (-1)^k P^(k)(x) / (c*Log[a])^(k+1)
  // For a=E, rate = c*Log[E] = c, giving direct polynomial-times-E^(cx) integration.
  if dv_factors.len() == 1
    && let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } = dv_factors[0]
    && is_constant_wrt(base, var)
    && !is_constant_wrt(exp, var)
    && let Some(coeff) = try_match_linear_arg(exp, var)
    && is_polynomial_in(u, var)
  {
    return try_integrate_poly_times_const_exp(
      u,
      dv_factors[0],
      base,
      &coeff,
      var,
    );
  }

  // Polynomial times tangent has a finite polylogarithmic primitive.
  // Repeated integration by parts terminates when the polynomial's
  // derivatives vanish; Li_s[-Exp[2 I a x]] differentiates to
  // 2 I a Li_(s-1)[-Exp[2 I a x]].
  if dv_factors.len() == 1
    && let Expr::FunctionCall { name, args } = dv_factors[0]
    && name == "Tan"
    && args.len() == 1
    && let Some(a) = try_match_linear_arg(&args[0], var)
    && is_polynomial_in(u, var)
  {
    let i = id_expr("I");
    let rate = times(vec![Expr::Integer(2), i.clone(), a.clone()]);
    let exponential = pow2(id_expr("E"), times2(rate.clone(), id_expr(var)));
    let mut terms = vec![
      times2(i, integrate(u, var)?),
      neg1(div2(
        times2(
          u.clone(),
          call1("Log", plus2(Expr::Integer(1), exponential.clone())),
        ),
        a.clone(),
      )),
    ];
    let mut derivative = simplify(differentiate(u, var).ok()?);
    let mut order = 1;
    while !matches!(derivative, Expr::Integer(0)) {
      let coefficient = div2(
        if order % 2 == 0 {
          derivative.clone()
        } else {
          neg1(derivative.clone())
        },
        times2(a.clone(), pow2(rate.clone(), Expr::Integer(order))),
      );
      terms.push(times2(
        coefficient,
        call(
          "PolyLog",
          vec![Expr::Integer(order + 1), neg1(exponential.clone())],
        ),
      ));
      derivative = simplify(differentiate(&derivative, var).ok()?);
      order += 1;
    }
    return Some(plus(terms));
  }

  let dv_expr = if dv_factors.len() == 1 {
    dv_factors[0].clone()
  } else {
    times(dv_factors.iter().map(|f| (*f).clone()).collect())
  };

  // v = ∫ dv
  let v = integrate(&dv_expr, var)?;

  // du = D[u, var]
  let du = differentiate(u, var).ok()?;
  let du = simplify(du);

  // Decompose v into (v_core, v_denom) where v = v_core / v_denom
  // This allows proper fraction handling: u*v = (u*v_core)/v_denom
  let (v_core, v_denom) = if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left: v_num,
    right: v_den,
  } = &v
  {
    if is_constant_wrt(v_den, var) {
      (*v_num.clone(), Some(*v_den.clone()))
    } else {
      (v.clone(), None)
    }
  } else {
    (v.clone(), None)
  };

  // Result: u*v - ∫ v*du dx
  // When v is a fraction a/b, compute uv as (u*a)/b for proper display
  // e.g. Log[x] * (x^2/2) → (x^2*Log[x])/2 instead of x^2/2*Log[x]
  let uv = {
    let u_times_core = simplify(times2(u.clone(), v_core.clone()));
    if let Some(ref denom) = v_denom {
      div2(u_times_core, denom.clone())
    } else {
      u_times_core
    }
  };

  // If du is 0, the integral is just u*v
  if matches!(&du, Expr::Integer(0)) {
    return Some(uv);
  }

  // Normalize du: convert FunctionCall("Power", [base, exp]) → BinaryOp(Power)
  // so that times_ast can combine powers like x^2 * x^(-1) → x
  let du = normalize_power(du);

  // Compute v*du, decomposing v = numerator/constant for better simplification
  // (e.g., v = x^2/2, du = x^(-1) → numerator*du = x^2 * x^(-1) = x → v*du = x/2)
  let v_du = if let Some(ref denom) = v_denom {
    let num_du =
      crate::functions::math_ast::times_ast(&[v_core.clone(), du]).ok()?;
    simplify(div2(num_du, denom.clone()))
  } else {
    crate::functions::math_ast::times_ast(&[v, du]).ok()?
  };

  // Integrate v*du with increased depth
  IBP_DEPTH.with(|d| d.set(depth + 1));
  let int_v_du = integrate(&v_du, var);
  IBP_DEPTH.with(|d| d.set(depth));

  let int_v_du = int_v_du?;
  // Simplify to flatten nested products (e.g., BinaryOp(Times, 2, E^x*...) → Times[2, E^x, ...])
  let int_v_du = simplify(int_v_du);

  // Try to factor out common exponential factor (e.g., E^x from E^x*x - E^x → E^x*(-1+x))
  // This matches Wolfram's output form for exponential integrals.
  if is_exponential(&v_core)
    && let Some(quotient) = try_remove_factor(&int_v_du, &v_core)
  {
    // result = v_core * (u - quotient)
    // Expand the inner expression so e.g. x^2 - 2*(-1+x) becomes 2 - 2*x + x^2
    let inner =
      crate::functions::math_ast::subtract_ast(&[u.clone(), quotient]).ok()?;
    let inner = crate::functions::polynomial_ast::expand_and_combine(&inner);
    let result = simplify(times2(v_core, inner));
    return Some(result);
  }

  Some(simplify(minus2(uv, int_v_du)))
}

/// Integrate an expression with respect to a variable
/// ∫ c·g'(x)/g(x) dx = c·Log[g(x)]. Detects an integrand that is a constant
/// multiple of the logarithmic derivative of some sub-expression `g` (a
/// denominator factor). This catches transcendental `g` — Log[x], Sin[x],
/// 1 + E^x, … — that the polynomial-only rational path does not.
///
/// The test is exact: if `integrand · g / g'` evaluates to a value free of
/// `var`, then `integrand == c · g'/g` identically, so the antiderivative is
/// `c · Log[g]`.
/// ∫ c·g'(x)/g(x)^n dx = c·g(x)^(1-n)/(1-n) for an integer n >= 2 (the u = g(x)
/// substitution). Returns None unless the denominator is a power g^n (n >= 2)
/// and the numerator is a nonzero constant multiple of g'(x).
fn try_integrate_power_derivative(expr: &Expr, var: &str) -> Option<Expr> {
  // Extract the denominator: literal `a / b` or the Times[..., Power[d, -k]] form.
  let den = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      right,
      ..
    } => (**right).clone(),
    _ => extract_quotient_from_times(expr).map(|(_, d)| d)?,
  };
  // Denominator must be g^n with an integer n >= 2.
  let (g, n): (Expr, i128) = match &den {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => match right.as_ref() {
      Expr::Integer(k) => ((**left).clone(), *k),
      _ => return None,
    },
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      match &args[1] {
        Expr::Integer(k) => (args[0].clone(), *k),
        _ => return None,
      }
    }
    _ => return None,
  };
  if n < 2 || is_constant_wrt(&g, var) {
    return None;
  }
  let dg = differentiate(&g, var).ok()?;
  // ratio = expr · g^n / g' = numerator / g'  must be a nonzero constant.
  let ratio = times(vec![
    expr.clone(),
    pow(g.clone(), Expr::Integer(n)),
    pow(dg, Expr::Integer(-1)),
  ]);
  let c = crate::evaluator::evaluate_expr_to_expr(&ratio).ok()?;
  if !is_constant_wrt(&c, var) || matches!(&c, Expr::Integer(0)) {
    return None;
  }
  // result = c/(1 - n) * g^(1 - n)
  let result = times(vec![
    div2(c, Expr::Integer(1 - n)),
    pow(g, Expr::Integer(1 - n)),
  ]);
  crate::evaluator::evaluate_expr_to_expr(&result).ok()
}

/// ∫ c·u'(x)·f1^a·…·fk^a dx = c·f1^(a+1)·…·fk^(a+1)/(a+1), the substitution
/// u = f1·…·fk for k ≥ 2 factors sharing one non-integer exponent `a`, which
/// stay separate powers since they do not merge into `u^a`:
/// `∫ x (x - 1)^(1/8) (x + 1)^(1/8) dx` → `4/9 (x - 1)^(9/8) (x + 1)^(9/8)`.
fn try_integrate_split_power_derivative(
  expr: &Expr,
  var: &str,
) -> Option<Expr> {
  let factors = crate::functions::polynomial_ast::together::flatten_times_args(
    std::slice::from_ref(expr),
  );
  let mut exponent: Option<Expr> = None;
  let mut bases: Vec<Expr> = Vec::new();
  let mut rest: Vec<Expr> = Vec::new();
  for factor in factors {
    if let Some((base, exp)) = base_and_exponent(&factor)
      && matches!(&exp, Expr::FunctionCall { name, .. } if name == "Rational")
      && !is_constant_wrt(&base, var)
    {
      match &exponent {
        None => exponent = Some(exp),
        Some(a) if expr_str_eq(a, &exp) => {}
        Some(_) => return None,
      }
      bases.push(base);
    } else {
      rest.push(factor);
    }
  }
  let exponent = exponent?;
  if bases.len() < 2 {
    return None;
  }
  let du = differentiate(&times(bases.clone()), var).ok()?;
  let ratio = crate::evaluator::evaluate_function_call_ast(
    "Together",
    &[times(vec![times(rest), pow(du, Expr::Integer(-1))])],
  )
  .ok()?;
  if !is_constant_wrt(&ratio, var) || matches!(&ratio, Expr::Integer(0)) {
    return None;
  }
  let raised = crate::evaluator::evaluate_expr_to_expr(&call(
    "Plus",
    vec![exponent, Expr::Integer(1)],
  ))
  .ok()?;
  let mut parts = vec![ratio, pow(raised.clone(), Expr::Integer(-1))];
  parts.extend(bases.into_iter().map(|b| pow(b, raised.clone())));
  crate::evaluator::evaluate_expr_to_expr(&times(parts)).ok()
}

fn try_integrate_log_derivative(expr: &Expr, var: &str) -> Option<Expr> {
  // Decompose into a denominator. Either a literal `a / b` or the canonical
  // Times[..., Power[d, -k]] form.
  let den = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      right,
      ..
    } => (**right).clone(),
    _ => extract_quotient_from_times(expr).map(|(_, d)| d)?,
  };

  // Candidate `g`s: the whole denominator and each of its factors.
  let mut candidates = vec![den.clone()];
  candidates.extend(
    crate::functions::polynomial_ast::collect_multiplicative_factors(&den),
  );

  for g in candidates {
    if is_constant_wrt(&g, var) {
      continue;
    }
    let Ok(dg) = differentiate(&g, var) else {
      continue;
    };
    // ratio = integrand · g / g'
    let ratio =
      times(vec![expr.clone(), g.clone(), pow(dg, Expr::Integer(-1))]);
    let Ok(ratio_val) = crate::evaluator::evaluate_expr_to_expr(&ratio) else {
      continue;
    };
    if matches!(&ratio_val, Expr::Integer(0)) {
      continue;
    }
    let mut log_g = call1("Log", g.clone());
    // n = -1: integrand = c·g'/g → c·Log[g].
    if is_constant_wrt(&ratio_val, var) {
      if let Some(mut coeffs) =
        crate::functions::polynomial_ast::extract_poly_coeffs(
          &crate::functions::polynomial_ast::expand_and_combine(&g),
          var,
        )
        && coeffs.len() > 2
      {
        let content = coeffs.iter().copied().fold(0, gcd_i128);
        // A negative constant and leading coefficient share a removable
        // sign. Normalize it with the content before constructing Log;
        // this changes only the integration constant.
        let content = if coeffs[0] < 0 && coeffs.last().is_some_and(|c| *c < 0)
        {
          -content
        } else {
          content
        };
        if content != 1 && content != 0 {
          for coefficient in &mut coeffs {
            *coefficient /= content;
          }
          log_g = call1(
            "Log",
            crate::functions::polynomial_ast::coeffs_to_expr(&coeffs, var),
          );
        }
      }
      if let Some((numerator, denominator)) =
        crate::functions::math_ast::expr_to_rational(&ratio_val)
        && let Some(coeffs) =
          crate::functions::polynomial_ast::extract_poly_coeffs(
            &crate::functions::polynomial_ast::expand_and_combine(&g),
            var,
          )
        && coeffs.len() == 2
        && ((numerator < 0 && coeffs[0] < 0)
          || (coeffs[1] == -1 && denominator == 1 && numerator != -1))
      {
        log_g = call1(
          "Log",
          crate::functions::polynomial_ast::expand_and_combine(&neg1(g)),
        );
      }
      return Some(if matches!(&ratio_val, Expr::Integer(1)) {
        log_g
      } else {
        times(vec![ratio_val, log_g])
      });
    }
    // General power: integrand = c·Log[g]^n·g'/g (n ≠ -1) →
    // c·Log[g]^(n+1)/(n+1). Here ratio_val = c·Log[g]^n.
    if let Some((coeff, n)) =
      match_const_times_log_power(&ratio_val, &log_g, var)
      && n != -1
    {
      let new_exp = n + 1;
      let log_pow = pow(log_g, Expr::Integer(new_exp));
      let result = times(vec![
        coeff,
        log_pow,
        call("Rational", vec![Expr::Integer(1), Expr::Integer(new_exp)]),
      ]);
      if let Ok(v) = crate::evaluator::evaluate_expr_to_expr(&result) {
        return Some(v);
      }
    }
  }
  None
}

/// Match `c · Log[g]^n` (with `Log[g]` given as `log_g`): a constant `c` times a
/// single integer power of `log_g`. Returns `(c, n)`. Used to integrate
/// `Log[g]^n · g'/g` via the power rule `Log[g]^(n+1)/(n+1)`.
fn match_const_times_log_power(
  ratio: &Expr,
  log_g: &Expr,
  var: &str,
) -> Option<(Expr, i128)> {
  let log_g_str = expr_to_string(log_g);
  let as_log_power = |e: &Expr| -> Option<i128> {
    if expr_to_string(e) == log_g_str {
      return Some(1);
    }
    if let Expr::FunctionCall { name, args } = e
      && name == "Power"
      && args.len() == 2
      && expr_to_string(&args[0]) == log_g_str
      && let Expr::Integer(k) = &args[1]
    {
      return Some(*k);
    }
    if let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } = e
      && expr_to_string(left) == log_g_str
      && let Expr::Integer(k) = right.as_ref()
    {
      return Some(*k);
    }
    None
  };
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(ratio);
  let mut n: Option<i128> = None;
  let mut consts: Vec<Expr> = Vec::new();
  for f in factors {
    if let Some(k) = as_log_power(&f) {
      if n.is_some() {
        return None; // more than one Log[g] power factor
      }
      n = Some(k);
    } else if is_constant_wrt(&f, var) {
      consts.push(f);
    } else {
      return None; // a var-dependent factor that isn't a power of Log[g]
    }
  }
  let n = n?;
  let coeff = match consts.len() {
    0 => Expr::Integer(1),
    1 => consts.into_iter().next().unwrap(),
    _ => times(consts),
  };
  Some((coeff, n))
}

/// Exact integer square root, or None when `n` is not a perfect square.
fn int_sqrt_exact(n: i128) -> Option<i128> {
  if n < 0 {
    return None;
  }
  let mut x = (n as f64).sqrt() as i128;
  while x > 0 && x * x > n {
    x -= 1;
  }
  while (x + 1) * (x + 1) <= n {
    x += 1;
  }
  if x * x == n { Some(x) } else { None }
}

/// `Sqrt[e]` taken symbolically: perfect-square integers and even powers
/// reduce (`a^2 -> a`, `9 -> 3`), everything else becomes `Power[e, 1/2]`.
fn symbolic_sqrt(e: &Expr) -> Expr {
  let half = || call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
  match e {
    Expr::Integer(n) if *n >= 0 => {
      if let Some(r) = int_sqrt_exact(*n) {
        return Expr::Integer(r);
      }
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let Expr::Integer(k) = &args[1]
        && *k > 0
        && k % 2 == 0
      {
        return if *k == 2 {
          args[0].clone()
        } else {
          pow(args[0].clone(), Expr::Integer(k / 2))
        };
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Expr::Integer(k) = right.as_ref()
        && *k > 0
        && k % 2 == 0
      {
        return if *k == 2 {
          (**left).clone()
        } else {
          pow2(*left.clone(), Expr::Integer(k / 2))
        };
      }
    }
    _ => {}
  }
  pow(e.clone(), half())
}

/// True for a constant Wolfram treats as positive: a bare symbol or an even
/// power (a square). Used to decide the sign of a quadratic's constant term.
fn is_manifestly_positive_symbolic(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(_))
    || matches!(e, Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2
          && matches!(&args[1], Expr::Integer(k) if *k > 0 && k % 2 == 0))
    || matches!(e, Expr::BinaryOp { op: BinaryOperator::Power, right, .. }
        if matches!(right.as_ref(), Expr::Integer(k) if *k > 0 && k % 2 == 0))
}

/// Classify the constant term `q` of a quadratic denominator as
/// `(is_negative, Sqrt[|q|])`. Positive constants (positive numbers, squares,
/// bare symbols) give the ArcTan branch; a negated symbolic square (`-a^2`)
/// gives the ArcTanh branch. Returns None for ambiguous signs (e.g. a bare
/// negative number), so those defer to the partial-fraction/Log path.
fn classify_quadratic_const(q: &Expr) -> Option<(bool, Expr)> {
  match q {
    Expr::Integer(n) if *n > 0 => Some((false, symbolic_sqrt(q))),
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!((&args[0], &args[1]),
          (Expr::Integer(a), Expr::Integer(b)) if *a > 0 && *b > 0) =>
    {
      Some((false, symbolic_sqrt(q)))
    }
    _ if is_manifestly_positive_symbolic(q) => Some((false, symbolic_sqrt(q))),
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(-1))
        && is_manifestly_positive_symbolic(&args[1]) =>
    {
      Some((true, symbolic_sqrt(&args[1])))
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if is_manifestly_positive_symbolic(operand) => {
      Some((true, symbolic_sqrt(operand)))
    }
    _ => None,
  }
}

/// Coefficient `p` of `var^2` in `term` when `term` is `p * var^2` with `p`
/// constant w.r.t. `var`; None otherwise.
fn coeff_of_var_squared(term: &Expr, var: &str) -> Option<Expr> {
  let is_var_sq = |e: &Expr| {
    matches!(e, Expr::BinaryOp { op: BinaryOperator::Power, left, right }
        if matches!(left.as_ref(), Expr::Identifier(n) if n == var)
          && matches!(right.as_ref(), Expr::Integer(2)))
      || matches!(e, Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2
          && matches!(&args[0], Expr::Identifier(n) if n == var)
          && matches!(&args[1], Expr::Integer(2)))
  };
  if is_var_sq(term) {
    return Some(Expr::Integer(1));
  }
  let factors: Vec<Expr> = match term {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![(**left).clone(), (**right).clone()],
    _ => return None,
  };
  let mut coeff: Vec<Expr> = Vec::new();
  let mut found = false;
  for f in factors {
    if is_var_sq(&f) {
      if found {
        return None;
      }
      found = true;
    } else if is_constant_wrt(&f, var) {
      coeff.push(f);
    } else {
      return None;
    }
  }
  if !found {
    return None;
  }
  Some(match coeff.len() {
    0 => Expr::Integer(1),
    1 => coeff.into_iter().next().unwrap(),
    _ => times(coeff),
  })
}

/// ∫ 1/(p x^2 + q) dx for constants p, q (numeric or symbolic):
///   q > 0:  ArcTan[Sqrt[p/q] x] / Sqrt[p q]
///   q = -a^2 (symbolic): -ArcTanh[Sqrt[p/a^2] x] / Sqrt[p a^2]
/// Numeric `x^2 - c` (c a positive number) is deferred to the Log path.
fn try_integrate_reciprocal_quadratic(expr: &Expr, var: &str) -> Option<Expr> {
  // expr must be 1/base.
  let base = match expr {
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(-1)) =>
    {
      args[0].clone()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(-1)) => (**left).clone(),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(1)) => (**right).clone(),
    _ => return None,
  };

  let terms = crate::functions::polynomial_ast::collect_additive_terms(&base);
  if terms.len() < 2 {
    return None;
  }
  let mut p: Option<Expr> = None;
  let mut q_terms: Vec<Expr> = Vec::new();
  for t in &terms {
    if let Some(coeff) = coeff_of_var_squared(t, var) {
      if p.is_some() {
        return None; // two x^2 terms: not a simple quadratic
      }
      p = Some(coeff);
    } else if is_constant_wrt(t, var) {
      q_terms.push(t.clone());
    } else {
      return None; // a linear term or other var dependence: defer
    }
  }
  let p = p?;
  if q_terms.is_empty() {
    return None;
  }
  let q = match q_terms.len() {
    1 => q_terms.into_iter().next().unwrap(),
    _ => crate::evaluator::evaluate_expr_to_expr(&plus(q_terms)).ok()?,
  };

  // Leading coefficient must read as positive; the constant term decides the
  // ArcTan vs ArcTanh branch.
  let (p_neg, sqrt_p) = classify_quadratic_const(&p)?;
  if p_neg {
    return None;
  }
  let (is_neg, sqrt_q) = classify_quadratic_const(&q)?;

  let pow_neg1 = |e: Expr| pow(e, Expr::Integer(-1));
  // arg = sqrt_p * x / sqrt_q
  let arg = times(vec![sqrt_p.clone(), id_expr(var), pow_neg1(sqrt_q.clone())]);
  // norm = sqrt_p * sqrt_q
  let norm = times(vec![sqrt_p, sqrt_q]);
  let func = if is_neg { "ArcTanh" } else { "ArcTan" };
  let inner = call1(func, arg);
  let mut result_factors = vec![inner, pow_neg1(norm)];
  if is_neg {
    result_factors.insert(0, Expr::Integer(-1));
  }
  let result = times(result_factors);
  crate::evaluator::evaluate_expr_to_expr(&result).ok()
}

/// The radicand `q = a + b x^2` (numeric `a`, `b != 0`, no linear term) of
/// every half-integer power in `expr`, provided they all share it.
fn sqrt_quadratic_radicand(
  expr: &Expr,
  var: &str,
) -> Option<(Expr, Expr, Expr)> {
  let mut radicand: Option<Expr> = None;
  let mut ok = true;
  rewrite_subexprs(expr, &mut |e| {
    let power = match e {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((&args[0], &args[1]))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((left.as_ref(), right.as_ref())),
      _ => None,
    };
    if let Some((base, exponent)) = power
      && let Expr::FunctionCall { name: r, args: ra } = exponent
      && r == "Rational"
      && matches!(ra.as_slice(), [_, Expr::Integer(2)])
      && contains_var(base, var)
    {
      match &radicand {
        Some(q) if !expr_str_eq(q, base) => ok = false,
        _ => radicand = Some(base.clone()),
      }
      return Some(Some(e.clone()));
    }
    Some(None)
  })?;
  let q = radicand.filter(|_| ok)?;
  let rc_expr = crate::functions::polynomial_ast::coefficient_list_ast(&[
    q.clone(),
    id_expr(var),
  ])
  .ok()?;
  let Expr::List(rc) = &rc_expr else {
    return None;
  };
  let is_number = |e: &Expr| {
    matches!(e, Expr::Integer(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  if rc.len() != 3
    || !matches!(&rc[1], Expr::Integer(0))
    || !is_number(&rc[0])
    || !is_number(&rc[2])
    || matches!(&rc[0], Expr::Integer(0))
  {
    return None;
  }
  Some((q, rc[0].clone(), rc[2].clone()))
}

/// ∫ k x^(2j) A^(e1) C^(e2) dx for two quadratic radicands
/// `A = a + b x^2`, `C = c + d x^2` (numeric, no linear term), `j ∈ {0, 1}`
/// and half-integer exponents ±1/2, in elliptic integrals. With `a, c > 0`
/// and `x = Sin[θ]/Sqrt[-b/a]`:
///   ∫ dx/(Sqrt[A] Sqrt[C]) = EllipticF[ArcSin[Sqrt[-b/a] x], m]/(Sqrt[-b] Sqrt[c]),
///   ∫ Sqrt[C]/Sqrt[A] dx   = Sqrt[c] EllipticE[ArcSin[Sqrt[-b/a] x], m]/Sqrt[-b],
/// `m = a d/(b c)`, and `x^2/(Sqrt[A] Sqrt[C]) = (Sqrt[C]/Sqrt[A] -
/// c/(Sqrt[A] Sqrt[C]))/d`. A negative constant term is made positive by
/// the piecewise-constant factor `Sqrt[A]/Sqrt[-A]`. When both radicals
/// can play `A`, the one giving `|m| <= 1` is taken, then the one with
/// `b < 0`, as wolframscript does.
fn try_integrate_elliptic_radical_pair(expr: &Expr, var: &str) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let x = id_expr(var);
  let rational = |e: &Expr| -> Option<(i128, i128)> {
    crate::functions::math_ast::expr_to_rational(e)
  };
  // Collect the radical factors and the rest.
  let mut radicals: Vec<(Expr, i128)> = Vec::new(); // (radicand, 2*exponent)
  let mut rest: Vec<Expr> = Vec::new();
  for f in flatten_times_factors(expr) {
    let power = match &f {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((args[0].clone(), args[1].clone()))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((*left.clone(), *right.clone())),
      _ => None,
    };
    if let Some((base, exponent)) = power
      && contains_var(&base, var)
      && let Some((p, 2)) = rational(&exponent)
      && (p == 1 || p == -1)
    {
      radicals.push((base, p));
    } else {
      rest.push(f);
    }
  }
  let [(q1, e1), (q2, e2)] = radicals.as_slice() else {
    return None;
  };
  if expr_str_eq(q1, q2) {
    return None;
  }
  let coefficients = |q: &Expr| -> Option<((i128, i128), (i128, i128))> {
    let list = crate::functions::polynomial_ast::coefficient_list_ast(&[
      q.clone(),
      x.clone(),
    ])
    .ok()?;
    let Expr::List(c) = &list else {
      return None;
    };
    if c.len() != 3 || !matches!(&c[1], Expr::Integer(0)) {
      return None;
    }
    let (a, b) = (rational(&c[0])?, rational(&c[2])?);
    (a.0 != 0 && b.0 != 0).then_some((a, b))
  };
  let (c1, c2) = (coefficients(q1)?, coefficients(q2)?);
  note_branch_radicand(q1);
  note_branch_radicand(q2);
  // The remaining factor: k or k x^2.
  let rest = eval(times(rest))?;
  let x2_coefficient =
    eval(div2(rest.clone(), pow2(x.clone(), Expr::Integer(2))))?;
  let (k, has_x2) = if !contains_var(&rest, var) {
    (rest, false)
  } else if !contains_var(&x2_coefficient, var) {
    (x2_coefficient, true)
  } else {
    return None;
  };
  let num =
    |r: (i128, i128)| crate::functions::math_ast::make_rational(r.0, r.1);
  // Orient: `a_side` is the radical in the ArcSin argument.
  let orientations: Vec<(
    (Expr, (i128, i128), (i128, i128)),
    (Expr, (i128, i128), (i128, i128)),
  )> = match (*e1, *e2, has_x2) {
    (-1, -1, _) => vec![
      ((q1.clone(), c1.0, c1.1), (q2.clone(), c2.0, c2.1)),
      ((q2.clone(), c2.0, c2.1), (q1.clone(), c1.0, c1.1)),
    ],
    (1, -1, false) => {
      vec![((q2.clone(), c2.0, c2.1), (q1.clone(), c1.0, c1.1))]
    }
    (-1, 1, false) => {
      vec![((q1.clone(), c1.0, c1.1), (q2.clone(), c2.0, c2.1))]
    }
    _ => return None,
  };
  let m_of = |(a, b): ((i128, i128), (i128, i128)),
              (c, d): ((i128, i128), (i128, i128))| {
    // a d/(b c), as a float for choosing the orientation.
    let f = |r: (i128, i128)| r.0 as f64 / r.1 as f64;
    (f(a).abs() * f(d)) / (f(b) * f(c).abs())
  };
  let ((qa, a, b), (qc, c, d)) =
    orientations
      .into_iter()
      .min_by_key(|((_, a, b), (_, c, d))| {
        let m = m_of((*a, *b), (*c, *d));
        (m.abs() > 1.0, b.0 > 0)
      })?;
  // Make both constant terms positive: Sqrt[q] = Sqrt[q]/Sqrt[-q] Sqrt[-q].
  let e_a = if expr_str_eq(&qa, q1) { *e1 } else { *e2 };
  let e_c = if expr_str_eq(&qc, q1) { *e1 } else { *e2 };
  let flipped_a = a.0 < 0;
  let flipped_c = c.0 < 0;
  let negate = |r: (i128, i128)| (-r.0, r.1);
  let (a, b) = if flipped_a {
    (negate(a), negate(b))
  } else {
    (a, b)
  };
  let (c, d) = if flipped_c {
    (negate(c), negate(d))
  } else {
    (c, d)
  };
  let (a, b, c, d) = (num(a), num(b), num(c), num(d));
  let phi = call1(
    "ArcSin",
    times2(make_sqrt(div2(neg1(b.clone()), a.clone())), x.clone()),
  );
  let m = div2(times2(a.clone(), d.clone()), times2(b.clone(), c.clone()));
  let sqrt_neg_b = make_sqrt(neg1(b.clone()));
  let ratio = |q: &Expr, exponent: i128| {
    let r = div2(make_sqrt(q.clone()), make_sqrt(neg1(q.clone())));
    if exponent > 0 {
      r
    } else {
      pow2(r, Expr::Integer(-1))
    }
  };
  let mut factor = k;
  if flipped_a {
    factor = times2(factor, ratio(&qa, e_a));
  }
  let elliptic_f = call("EllipticF", vec![phi.clone(), m.clone()]);
  let elliptic_e = call("EllipticE", vec![phi, m]);
  let primitive = match (e_a, e_c, has_x2) {
    (-1, -1, false) => {
      if flipped_c {
        factor = times2(factor, ratio(&qc, e_c));
      }
      div2(elliptic_f, times2(sqrt_neg_b, make_sqrt(c)))
    }
    // (E - c F)/d with the shared prefactor Sqrt[c]/Sqrt[-b] taken out.
    (-1, -1, true) => {
      if flipped_c {
        factor = times2(factor, ratio(&qc, e_c));
      }
      div2(
        times2(make_sqrt(c), minus2(elliptic_e, elliptic_f)),
        times2(d, sqrt_neg_b),
      )
    }
    // A flipped numerator radical absorbs the 1/Sqrt[-b]:
    // `Sqrt[-1 + 3*x^2]/Sqrt[3 - 9*x^2]`.
    (-1, 1, false) => {
      if flipped_c {
        let merged = crate::evaluator::evaluate_function_call_ast(
          "Expand",
          &[times2(neg1(b.clone()), neg1(qc.clone()))],
        )
        .ok()?;
        factor = times2(factor, div2(make_sqrt(qc.clone()), make_sqrt(merged)));
        times2(make_sqrt(c), elliptic_e)
      } else {
        div2(times2(make_sqrt(c), elliptic_e), sqrt_neg_b)
      }
    }
    _ => return None,
  };
  eval(times2(factor, primitive))
}

/// ∫ (c x^m)^r f(x) dx for a constant `c` and a non-integer `r`, with the
/// piecewise-constant `(c x^m)^r/x^(m r)` taken out of the integral, the
/// form wolframscript writes:
/// `(Sqrt[a*x^4]*(x*Sqrt[1 + x^2] - ArcTanh[x/Sqrt[1 + x^2]]))/(2*x^2)`.
fn try_integrate_monomial_radical(expr: &Expr, var: &str) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let x = id_expr(var);
  let factors = flatten_times_factors(expr);
  let (index, base, r) = factors.iter().enumerate().find_map(|(i, f)| {
    let (base, r) = match f {
      Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
        (&args[0], &args[1])
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (left.as_ref(), right.as_ref()),
      _ => return None,
    };
    let fractional = matches!(r, Expr::FunctionCall { name, .. } if name == "Rational");
    let is_times = matches!(base, Expr::FunctionCall { name, .. } if name == "Times")
      || match_pure_power_of_var(base, var).is_some();
    (fractional && is_times && contains_var(base, var))
      .then(|| (i, base.clone(), r.clone()))
  })?;
  let Expr::Integer(m) = eval(call("Exponent", vec![base.clone(), x.clone()]))?
  else {
    return None;
  };
  let c = eval(div2(base.clone(), pow2(x.clone(), Expr::Integer(m))))?;
  // A linear base (`(-p)^(3/2)`) is left to
  // `try_integrate_monomial_times_negative_power`, which merges the powers.
  if m.abs() < 2 || contains_var(&c, var) {
    return None;
  }
  note_branch_radicand(&base);
  let mr = eval(times2(Expr::Integer(m), r.clone()))?;
  let constant_factor =
    div2(factors[index].clone(), pow2(x.clone(), mr.clone()));
  let mut rest: Vec<Expr> = factors
    .iter()
    .enumerate()
    .filter(|(i, _)| *i != index)
    .map(|(_, f)| f.clone())
    .collect();
  rest.push(pow2(x, mr));
  let rest = eval(times(rest))?;
  let primitive = integrate(&rest, var)?;
  let primitive =
    crate::evaluator::evaluate_expr_to_expr(&simplify(primitive)).ok()?;
  eval(times2(constant_factor, primitive))
}

/// ∫ f dx with `u = Sqrt[q]`, `q = a + b x^2`, for an integrand `f` with
/// `h = f Sqrt[q]/x` even in `x`: `x dx/Sqrt[q] = du/b` and
/// `x^2 = (u^2 - a)/b`, so the integral is `∫ h(u)/b du`. Covers
/// transcendental functions of the radical, e.g.
/// `∫ x Log[1 + Sqrt[1 - x^2]]/Sqrt[1 - x^2] dx`. Purely algebraic
/// integrands are left to [`try_integrate_rational_times_sqrt_quadratic`].
fn try_integrate_sqrt_quadratic_u_substitution(
  expr: &Expr,
  var: &str,
) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let (q, a, b) = sqrt_quadratic_radicand(expr, var)?;
  note_branch_radicand(&q);
  let x = id_expr(var);
  let sqrt_q = make_sqrt(q.clone());
  let h = eval(div2(times2(expr.clone(), sqrt_q.clone()), x.clone()))?;
  let mirrored = eval(crate::syntax::substitute_variable(
    &h,
    var,
    &neg1(x.clone()),
  ))?;
  if !expr_str_eq(&h, &mirrored) {
    return None;
  }
  let u_name = format!("{var}$u");
  let u = id_expr(&u_name);
  let in_u = replace_sqrt_powers(&h, &q, &u)?;
  let x_of_u = make_sqrt(div2(
    minus2(pow2(u.clone(), Expr::Integer(2)), a),
    b.clone(),
  ));
  let integrand = eval(div2(
    crate::syntax::substitute_variable(&in_u, var, &x_of_u),
    b,
  ))?;
  // Only even powers of x may remain, which the substitution turns into
  // polynomials in u: a leftover radical in u means h was not even.
  if contains_var(&integrand, var)
    || sqrt_quadratic_radicand(&integrand, &u_name).is_some()
  {
    return None;
  }
  let primitive = integrate(&integrand, &u_name)?;
  let result = eval(crate::syntax::substitute_variable(
    &primitive, &u_name, &sqrt_q,
  ))?;
  (!contains_var(&result, &u_name)).then_some(result)
}

/// `expr` with every power `q^(k/2)` (and `Sqrt[q]`) written `s^k`.
fn replace_sqrt_powers(expr: &Expr, q: &Expr, s: &Expr) -> Option<Expr> {
  rewrite_subexprs(expr, &mut |e| {
    let power = match e {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((&args[0], &args[1]))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((left.as_ref(), right.as_ref())),
      _ => None,
    };
    if let Some((base, exponent)) = power
      && expr_str_eq(base, q)
      && let Expr::FunctionCall { name, args } = exponent
      && name == "Rational"
      && let [Expr::Integer(k), Expr::Integer(2)] = args.as_slice()
    {
      return Some(Some(pow2(s.clone(), Expr::Integer(*k))));
    }
    if let Expr::FunctionCall { name, args } = e
      && name == "Sqrt"
      && args.len() == 1
      && expr_str_eq(&args[0], q)
    {
      return Some(Some(s.clone()));
    }
    Some(None)
  })
}

/// `expr`, an algebraic expression in `var` and `Sqrt[q]` that is in fact a
/// rational function of `var`, written as one: every `q^(k/2)` becomes `s^k`,
/// and after `Together` the numerator and denominator are reduced modulo
/// `s^2 - q`. `None` if `s` does not drop out.
fn rational_part_over_sqrt(expr: &Expr, q: &Expr, var: &str) -> Option<Expr> {
  let eval = |name: &str, args: Vec<Expr>| {
    crate::evaluator::evaluate_function_call_ast(name, &args).ok()
  };
  let s_name = format!("{var}$s");
  let s = id_expr(&s_name);
  let replaced = replace_sqrt_powers(expr, q, &s)?;
  let together = eval(
    "Together",
    vec![crate::evaluator::evaluate_expr_to_expr(&replaced).ok()?],
  )?;
  let modulus = minus2(pow2(s.clone(), Expr::Integer(2)), q.clone());
  let reduce = |e: Expr| {
    eval(
      "PolynomialRemainder",
      vec![eval("Expand", vec![e])?, modulus.clone(), s.clone()],
    )
  };
  let numerator = reduce(eval("Numerator", vec![together.clone()])?)?;
  let denominator = reduce(eval("Denominator", vec![together])?)?;
  // (n0 + n1 s)/(d0 + d1 s) = (n0 + n1 s)(d0 - d1 s)/(d0^2 - d1^2 q).
  let part = |e: &Expr, k: i128| {
    eval("Coefficient", vec![e.clone(), s.clone(), Expr::Integer(k)])
  };
  let (n0, n1) = (part(&numerator, 0)?, part(&numerator, 1)?);
  let (d0, d1) = (part(&denominator, 0)?, part(&denominator, 1)?);
  let rationalized_numerator = eval(
    "Expand",
    vec![minus2(
      times2(n0.clone(), d0.clone()),
      times(vec![n1.clone(), d1.clone(), q.clone()]),
    )],
  )?;
  let odd = eval(
    "Expand",
    vec![minus2(times2(n1, d0.clone()), times2(n0, d1.clone()))],
  )?;
  if !matches!(odd, Expr::Integer(0)) {
    return None;
  }
  let rationalized_denominator = eval(
    "Expand",
    vec![minus2(
      pow2(d0, Expr::Integer(2)),
      times2(pow2(d1, Expr::Integer(2)), q.clone()),
    )],
  )?;
  if contains_var(&rationalized_numerator, &s_name)
    || contains_var(&rationalized_denominator, &s_name)
  {
    return None;
  }
  // `Cancel` keeps wolframscript's signs (`1/(1 - x)`), but its GCD gives
  // up on large coefficients, where `Factor` still reduces the quotient.
  let quotient = div2(rationalized_numerator, rationalized_denominator);
  let canceled = eval("Cancel", vec![quotient.clone()])?;
  let factored = eval("Factor", vec![quotient])?;
  let size = |e: &Expr| match eval("LeafCount", vec![e.clone()]) {
    Some(Expr::Integer(n)) => n,
    _ => i128::MAX,
  };
  Some(if size(&factored) < size(&canceled) {
    factored
  } else {
    canceled
  })
}

/// ∫ R(x) q^(n/2) dx for a rational function `R` with rational coefficients
/// and an odd `n`, where `q = a + b x^2`. Writing the integrand as
/// `g(x)/Sqrt[q]` with `g` rational, `g = P/Q` is brought over the even
/// denominator `Q(x) Q(-x)` and split into even and odd parts:
///   ∫ E(x^2)/Sqrt[q] dx      — `t = x/Sqrt[q]`: `x^2 = a t^2/(1 - b t^2)`,
///                               `dx/Sqrt[q] = dt/(1 - b t^2)`;
///   ∫ x O(x^2)/Sqrt[q] dx    — `u = Sqrt[q]`: `x^2 = (u^2 - a)/b`,
///                               `x dx/Sqrt[q] = du/b`.
/// Both are rational integrals; their primitives are substituted back.
fn try_integrate_rational_times_sqrt_quadratic(
  expr: &Expr,
  var: &str,
) -> Option<Expr> {
  use crate::functions::polynomial_ast::is_polynomial;
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let (q, a, b) = sqrt_quadratic_radicand(expr, var)?;
  note_branch_radicand(&q);
  let x = id_expr(var);
  let sqrt_q = make_sqrt(q.clone());
  let g = eval(call1("Together", times2(expr.clone(), sqrt_q.clone())))?;
  let p = eval(call1("Numerator", g.clone()))?;
  let d = eval(call1("Denominator", g))?;
  if !is_polynomial(&p, var)
    || !is_polynomial(&d, var)
    || !contains_var(&d, var) && !contains_var(&p, var)
  {
    return None;
  }
  let coefficients = |e: &Expr| -> Option<Vec<Expr>> {
    let c_expr = crate::functions::polynomial_ast::coefficient_list_ast(&[
      e.clone(),
      x.clone(),
    ])
    .ok()?;
    let Expr::List(c) = &c_expr else {
      return None;
    };
    // Rational-number coefficients only, so the rational integrals below
    // have exact integer-coefficient forms.
    c.iter()
      .all(|c| {
        matches!(c, Expr::Integer(_))
          || matches!(c, Expr::FunctionCall { name, .. } if name == "Rational")
      })
      .then(|| c.to_vec())
  };
  // Bring the denominator to an even polynomial.
  let d_neg = eval(crate::syntax::substitute_variable(
    &d,
    var,
    &neg1(x.clone()),
  ))?;
  let (num, den) = if expr_str_eq(
    &eval(call1("Expand", d_neg.clone()))?,
    &eval(call1("Expand", d.clone()))?,
  ) {
    (p, d)
  } else {
    (
      eval(call1("Expand", times2(p, d_neg.clone())))?,
      eval(call1("Expand", times2(d, d_neg)))?,
    )
  };
  let num_c = coefficients(&num)?;
  let den_c = coefficients(&den)?;
  // y-polynomials (y = x^2) from the even / odd coefficient positions.
  let y = Expr::Identifier(format!("{var}$y"));
  let from_positions = |c: &[Expr], start: usize| -> Expr {
    plus(
      c.iter()
        .enumerate()
        .skip(start)
        .step_by(2)
        .map(|(i, ci)| {
          times2(ci.clone(), pow2(y.clone(), Expr::Integer((i / 2) as i128)))
        })
        .collect(),
    )
  };
  let even_num = eval(from_positions(&num_c, 0))?;
  let odd_num = eval(from_positions(&num_c, 1))?;
  let den_y = eval(from_positions(&den_c, 0))?;
  let y_name = format!("{var}$y");
  let mut parts = Vec::new();
  if !matches!(even_num, Expr::Integer(0)) {
    let t_name = format!("{var}$t");
    let t = id_expr(&t_name);
    let t2 = pow2(t.clone(), Expr::Integer(2));
    let one_minus = minus2(Expr::Integer(1), times2(b.clone(), t2.clone()));
    let y_of_t = div2(times2(a.clone(), t2), one_minus.clone());
    let integrand = div2(div2(even_num, den_y.clone()), one_minus);
    let integrand = eval(call1(
      "Together",
      crate::syntax::substitute_variable(&integrand, &y_name, &y_of_t),
    ))?;
    let primitive = integrate(&integrand, &t_name)?;
    parts.push(crate::syntax::substitute_variable(
      &primitive,
      &t_name,
      &div2(x.clone(), sqrt_q.clone()),
    ));
  }
  if !matches!(odd_num, Expr::Integer(0)) {
    let u_name = format!("{var}$u");
    let u = id_expr(&u_name);
    let y_of_u = div2(
      minus2(pow2(u.clone(), Expr::Integer(2)), a.clone()),
      b.clone(),
    );
    let integrand = div2(div2(odd_num, den_y), b.clone());
    let integrand = eval(call1(
      "Together",
      crate::syntax::substitute_variable(&integrand, &y_name, &y_of_u),
    ))?;
    let primitive = integrate(&integrand, &u_name)?;
    parts.push(crate::syntax::substitute_variable(
      &primitive, &u_name, &sqrt_q,
    ));
  }
  let result = eval(plus(parts))?;
  if contains_var(&result, &format!("{var}$t"))
    || contains_var(&result, &format!("{var}$u"))
  {
    return None;
  }
  // The algebraic terms are `Sqrt[q]` times a rational function; the
  // back-substitution leaves that rational function nested, so it is
  // collected over one denominator: `(x*Sqrt[1 - x^2])/(1 + x^2)`.
  fn is_algebraic(e: &Expr) -> bool {
    match e {
      Expr::FunctionCall { name, args } => {
        matches!(
          name.as_str(),
          "Plus" | "Times" | "Power" | "Rational" | "Sqrt"
        ) && args.iter().all(is_algebraic)
      }
      Expr::BinaryOp { left, right, .. } => {
        is_algebraic(left) && is_algebraic(right)
      }
      Expr::UnaryOp { operand, .. } => is_algebraic(operand),
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::Identifier(_) => true,
      _ => false,
    }
  }
  let (algebraic, transcendental): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_additive_terms(&eval(call1(
      "Expand",
      result.clone(),
    ))?)
    .into_iter()
    .partition(|t| contains_var(t, var) && is_algebraic(t));
  if algebraic.is_empty() {
    return Some(result);
  }
  let Some(rational) =
    rational_part_over_sqrt(&div2(plus(algebraic), sqrt_q.clone()), &q, var)
  else {
    return Some(result);
  };
  let mut terms = vec![times2(sqrt_q, rational)];
  terms.extend(transcendental);
  eval(plus(terms)).or(Some(result))
}

fn integrate(expr: &Expr, var: &str) -> Option<Expr> {
  integrate_by_rules(expr, var)
    .or_else(|| try_integrate_through_sqrt_quadratic(expr, var))
}

/// ∫ R(x) (a + b x^2)^(n/2) dx for a rational `R`, then
/// ∫ x G(x^2, Sqrt[a + b x^2])/Sqrt[a + b x^2] dx for a transcendental `G`.
fn try_integrate_through_sqrt_quadratic(
  expr: &Expr,
  var: &str,
) -> Option<Expr> {
  try_integrate_rational_times_sqrt_quadratic(expr, var)
    .or_else(|| try_integrate_sqrt_quadratic_u_substitution(expr, var))
}

/// ∫ g(x) S[c x + b] dx for a step `S` (`UnitStep` or `HeavisideTheta`)
/// of a linear argument with a numeric slope `c`, root `r = -b/c`, and a
/// `g` free of steps. The primitive that vanishes left of the step is
///   c > 0:  (G(x) - G(r)) S[c x + b]
///   c < 0:  G(x) - (G(x) - G(r)) S[-(c x + b)]   (S[u] = 1 - S[-u])
/// for G = ∫ g. Integrating by parts instead differentiates the step and
/// leaves a spurious point term.
fn try_integrate_step_product(expr: &Expr, var: &str) -> Option<Expr> {
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr);
  let is_step_of_var = |f: &Expr| {
    matches!(f, Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "UnitStep" | "HeavisideTheta")
        && args.len() == 1
        && !is_constant_wrt(&args[0], var))
  };
  let step_positions: Vec<usize> = factors
    .iter()
    .enumerate()
    .filter(|(_, f)| is_step_of_var(f))
    .map(|(i, _)| i)
    .collect();
  let [pos] = step_positions.as_slice() else {
    return None;
  };
  let Expr::FunctionCall {
    name: step_head,
    args: step_args,
  } = &factors[*pos]
  else {
    return None;
  };
  let u = &step_args[0];
  let slope = extract_linear_coefficient(u, var)?;
  let slope_value = crate::functions::math_ast::try_eval_to_f64(&slope)?;
  if slope_value == 0.0 {
    return None;
  }
  let rest: Vec<Expr> = factors
    .iter()
    .enumerate()
    .filter(|(i, _)| i != pos)
    .map(|(_, f)| f.clone())
    .collect();
  let g = match rest.len() {
    0 => Expr::Integer(1),
    1 => rest[0].clone(),
    _ => times(rest),
  };
  if ["UnitStep", "HeavisideTheta", "DiracDelta", "Piecewise"]
    .iter()
    .any(|h| expr_contains_head(&g, h))
  {
    return None;
  }
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let big_g = eval(&integrate(&g, var)?)?;
  if expr_contains_head(&big_g, "Integrate") {
    return None;
  }
  let offset = eval(&crate::syntax::substitute_variable(
    u,
    var,
    &Expr::Integer(0),
  ))?;
  let root = eval(&times(vec![
    Expr::Integer(-1),
    offset,
    pow(slope, Expr::Integer(-1)),
  ]))?;
  let at_root = crate::syntax::substitute_variable(&big_g, var, &root);
  let rise = eval(&plus(vec![
    big_g.clone(),
    times(vec![Expr::Integer(-1), at_root]),
  ]))?;
  if slope_value > 0.0 {
    return eval(&times(vec![rise, factors[*pos].clone()]));
  }
  let flipped = call1(step_head, times(vec![Expr::Integer(-1), u.clone()]));
  eval(&plus(vec![
    big_g,
    times(vec![Expr::Integer(-1), rise, flipped]),
  ]))
}

fn integrate_by_rules(expr: &Expr, var: &str) -> Option<Expr> {
  // `c/(a x + b)` with an integer content shared by c, a and b is cancelled
  // first, as Wolfram does: `2/(6 + 4 x)` integrates to `Log[3 + 2 x]/2`,
  // while `1/(6 + 4 x)` keeps `Log[6 + 4 x]/4`.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
    && let [Expr::Integer(c), factor] = args.as_slice()
    && let Some(reduced) = cancel_constant_over_linear(*c, factor, var)
  {
    return integrate(&reduced, var);
  }
  // Polynomial products should integrate coefficient by coefficient before
  // the integration-by-parts fallback can produce an uncollected primitive.
  if (matches!(expr, Expr::FunctionCall { name, .. } if name == "Times")
    || matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    ))
    && crate::functions::polynomial_ast::is_polynomial(expr, var)
    && crate::functions::polynomial_ast::together::flatten_times_args(
      std::slice::from_ref(expr),
    )
    .iter()
    .filter(|factor| !is_constant_wrt(factor, var))
    .count()
      > 1
  {
    let (constants, dependent): (Vec<_>, Vec<_>) =
      crate::functions::polynomial_ast::together::flatten_times_args(
        std::slice::from_ref(expr),
      )
      .into_iter()
      .partition(|factor| is_constant_wrt(factor, var));
    if !constants.is_empty() {
      let primitive = integrate(&times(dependent), var)?;
      return Some(times2(times(constants), primitive));
    }
    let expanded = crate::evaluator::evaluate_function_call_ast(
      "Expand",
      std::slice::from_ref(expr),
    )
    .ok()?;
    let collected = crate::evaluator::evaluate_function_call_ast(
      "Collect",
      &[expanded, id_expr(var)],
    )
    .ok()?;
    if !expr_str_eq(&collected, expr) {
      return integrate(&collected, var);
    }
  }
  // ∫ 1/(p x^2 + q) dx = ArcTan / Sqrt or -ArcTanh / Sqrt for constants p, q
  // (handles symbolic a^2 and leading coefficients that the integer-coefficient
  // rational path misses, e.g. 1/(x^2 + a^2), 1/(9 x^2 + 1)).
  if let Some(result) = try_integrate_reciprocal_quadratic(expr, var) {
    return Some(result);
  }

  // General constant check: ∫ c dy = c*y for any expression c independent of y
  // (handles compound expressions like x^2, Sin[x], etc. when integrating w.r.t. a different variable)
  if is_constant_wrt(expr, var) {
    return Some(times2(expr.clone(), id_expr(var)));
  }

  if let Some(result) = try_integrate_step_product(expr, var) {
    return Some(result);
  }

  // ∫ p(x)/Sqrt[a + b x^2] dx for polynomial p.
  if let Some(result) = try_integrate_poly_over_sqrt_quadratic(expr, var) {
    return Some(result);
  }

  // ∫ (c x^m)^r f(x) dx = (c x^m)^r/x^(m r) ∫ x^(m r) f(x) dx: the factor
  // in front is piecewise constant (`Sqrt[a x^4]/x^2`).
  if let Some(result) = try_integrate_monomial_radical(expr, var) {
    return Some(result);
  }

  // Products of two different quadratic radicals: EllipticF / EllipticE.
  if let Some(result) = try_integrate_elliptic_radical_pair(expr, var) {
    return Some(result);
  }

  // Closed form for `1/p(x)` with `p` an irreducible-looking degree-≥5
  // univariate polynomial: wolframscript emits a `RootSum[…]` shape.
  if let Some(rs) = try_integrate_one_over_poly_rootsum(expr, var) {
    return Some(rs);
  }

  // Trig quotients (Sin[x]*Sec[x], Cos[x]*Csc[x], Sin[x]^2/Cos[x], …) must
  // run before the generic log-derivative and by-parts rules, which produce
  // non-Wolfram forms for them (e.g. Log[1 - Cos[x]^2]/2, -1 - Log[Cos[x]]).
  {
    let mut num_factors: Vec<&Expr> = Vec::new();
    let mut den_factors: Vec<&Expr> = Vec::new();
    collect_times_factor_refs(expr, &mut num_factors, &mut den_factors);
    if num_factors.len() + den_factors.len() >= 2
      && let Some(result) =
        try_integrate_trig_quotient(&num_factors, &den_factors, var)
    {
      return Some(result);
    }
  }

  // ∫ c·g'(x)/g(x) dx = c·Log[g(x)] for a sub-expression g (covers
  // transcendental g such as Log[x], Sin[x], 1 + E^x).
  if let Some(result) = try_integrate_log_derivative(expr, var) {
    return Some(result);
  }

  // ∫ c·g'(x)/g(x)^n dx = c·g(x)^(1-n)/(1-n) (n >= 2), the u = g(x) substitution.
  if let Some(result) = try_integrate_power_derivative(expr, var) {
    return Some(result);
  }

  // ∫ c·u'·f1^a·…·fk^a dx with u = f1·…·fk, the factors kept apart.
  if let Some(result) = try_integrate_split_power_derivative(expr, var) {
    return Some(result);
  }

  // ∫ (a·x + b)^p dx for a constant exponent p (non-integer, or negative).
  if let Some(result) = try_integrate_linear_power(expr, var) {
    return Some(result);
  }

  if let Some(result) = try_integrate_monomial_times_negative_power(expr, var) {
    return Some(result);
  }

  // ∫ f(a·x + b) dx = F(a·x + b)/a — the shifted-argument cases, which the
  // per-function rules below only cover for a zero offset.
  if let Some(result) = try_integrate_linear_shift(expr, var) {
    return Some(result);
  }

  match expr {
    // Constant: ∫ c dx = c*x
    Expr::Integer(n) => Some(times2(Expr::Integer(*n), id_expr(var))),
    Expr::Real(f) => Some(times2(Expr::Real(*f), id_expr(var))),

    // Variable: ∫ x dx = x^2/2, ∫ c dx = c*x
    Expr::Identifier(name) => {
      if name == var {
        Some(div2(pow2(id_expr(var), Expr::Integer(2)), Expr::Integer(2)))
      } else {
        // Constant * x
        Some(times2(Expr::Identifier(name.clone()), id_expr(var)))
      }
    }

    // Binary operations
    Expr::BinaryOp { op, left, right } => {
      use BinaryOperator as B;
      match op {
        B::Plus => {
          // ∫ (a + b) dx = ∫ a dx + ∫ b dx
          let int_a = integrate(left, var)?;
          let int_b = integrate(right, var)?;
          Some(plus2(int_a, int_b))
        }
        B::Minus => {
          // ∫ (a - b) dx = ∫ a dx - ∫ b dx
          let int_a = integrate(left, var)?;
          let int_b = integrate(right, var)?;
          Some(minus2(int_a, int_b))
        }
        B::Times => {
          // c * f(x) where c is constant
          if is_constant_wrt(left, var) {
            let int_b = integrate(right, var)?;
            Some(times2(*left.clone(), int_b))
          } else if is_constant_wrt(right, var) {
            let int_a = integrate(left, var)?;
            Some(times2(*right.clone(), int_a))
          } else {
            // Both factors depend on var: try u-substitution first
            if let Some(result) = try_u_substitution_binary(left, right, var) {
              return Some(result);
            }
            // Try trig product
            if let Some(result) =
              try_integrate_sin_cos_product(&[left, right], var)
            {
              return Some(result);
            }
            // Trig product-to-sum: Sin[m x] Sin[n x], m != n, etc.
            if let Some(result) =
              try_integrate_trig_product_to_sum(&[left, right], var)
            {
              return Some(result);
            }
            // Trig quotients like Sin[x]*Tan[x] (= Sin^2/Cos)
            if let Some(result) =
              try_integrate_trig_quotient(&[left, right], &[], var)
            {
              return Some(result);
            }
            // Fall back to integration by parts
            try_integration_by_parts(&[left, right], var)
          }
        }
        B::Divide => {
          // f(x) / c where c is constant
          if is_constant_wrt(right, var) {
            let int_a = integrate(left, var)?;
            Some(div2(int_a, *right.clone()))
          } else {
            // If denominator is x^n, rewrite as numerator * x^(-n)
            if let Expr::BinaryOp {
              op: B::Power,
              left: base,
              right: exp,
            } = right.as_ref()
              && let Expr::Identifier(name) = base.as_ref()
              && name == var
              && is_constant_wrt(exp, var)
            {
              let neg_exp = Expr::UnaryOp {
                op: UnaryOperator::Minus,
                operand: exp.clone(),
              };
              let x_neg_n = pow2(*base.clone(), neg_exp);
              let rewritten = times2(*left.clone(), x_neg_n);
              if let Some(result) = integrate(&rewritten, var) {
                return Some(result);
              }
            }
            // ∫ E^(a*x) / (c*x) dx = ExpIntegralEi[a*x] / c
            // ∫ E^(a*x) / x dx = ExpIntegralEi[a*x]
            if let Some(result) = try_match_exp_over_linear(left, right, var) {
              return Some(result);
            }
            // ∫ Sin[a*x]/(c*x) dx = SinIntegral[a*x]/c (and Cos/Sinh/Cosh)
            if let Some(result) = try_match_si_ci_over_linear(left, right, var)
            {
              return Some(result);
            }
            // Trig quotients like Sin[x]^2/Cos[x]
            if let Some(result) =
              try_integrate_trig_quotient(&[left], &[right], var)
            {
              return Some(result);
            }
            // Try rational function integration (partial fractions)
            try_integrate_rational(left, right, var)
          }
        }
        B::Power => {
          // ∫ 1/Log[x] dx = LogIntegral[x]
          if let Expr::FunctionCall {
            name: lname,
            args: largs,
          } = left.as_ref()
            && lname == "Log"
            && largs.len() == 1
            && matches!(&largs[0], Expr::Identifier(nm) if nm == var)
            && matches!(right.as_ref(), Expr::Integer(-1))
          {
            return Some(call("LogIntegral", vec![id_expr(var)]));
          }
          // ∫ Log[x]^n dx = x · Σ_{k=0}^{n} (-1)^(n-k) (n!/k!) Log[x]^k
          // for integer n ≥ 1 (repeated integration by parts). wolframscript
          // keeps the x factored out, e.g. ∫ Log[x]^2 dx →
          // x (2 - 2 Log[x] + Log[x]^2).
          if let Expr::FunctionCall {
            name: lname,
            args: largs,
          } = left.as_ref()
            && lname == "Log"
            && largs.len() == 1
            && matches!(&largs[0], Expr::Identifier(nm) if nm == var)
            && let Expr::Integer(n) = right.as_ref()
            && *n >= 1
          {
            let n = *n;
            let fact = |m: i128| -> i128 { (1..=m).product() };
            let nf = fact(n);
            let logx = call1("Log", id_expr(var));
            let mut sum: Option<Expr> = None;
            for k in 0..=n {
              let mag = nf / fact(k);
              let coeff = if (n - k) % 2 == 0 { mag } else { -mag };
              let logpow = match k {
                0 => Expr::Integer(1),
                1 => logx.clone(),
                _ => pow2(logx.clone(), Expr::Integer(k)),
              };
              let term = times2(Expr::Integer(coeff), logpow);
              sum = Some(match sum {
                None => term,
                Some(s) => plus2(s, term),
              });
            }
            return Some(times2(id_expr(var), sum.unwrap()));
          }
          // ∫ 1/(a + b*x)^n dx for n ≥ 2 integer → -(a+b*x)^(1-n)/(b*(n-1))
          // Wolfram keeps this factored, matching wolframscript's
          // `Integrate[1/(1+x)^4, x]` → `-1/(3*(1+x)^3)`. Only applies when
          // the base is linear in the variable and n is a negative integer.
          if !matches!(left.as_ref(), Expr::Identifier(name) if name == var)
            && let Expr::Integer(n) = right.as_ref()
            && *n <= -2
            && let Some(slope) = extract_linear_coefficient(left, var)
          {
            let new_exp = Expr::Integer(*n + 1);
            let new_pow = pow2(*left.clone(), new_exp.clone());
            let divisor = simplify(times2(slope, new_exp));
            return Some(div2(new_pow, divisor));
          }
          // ∫ x^n dx = x^(n+1)/(n+1) where n is constant
          if let Expr::Identifier(name) = left.as_ref()
            && name == var
            && is_constant_wrt(right, var)
          {
            // When the exponent is a Real half-integer (e.g. 3.5), Wolfram
            // promotes the *exponent* of the antiderivative to a Rational
            // (`x^(9/2)`) while keeping the divisor as a Real (`/ 4.5`,
            // displayed as `0.222... * x^(9/2)`). We build a separate
            // `divisor_exp` so the exponent stays Rational while the
            // division uses the Real, matching wolframscript's split.
            let (new_exp, divisor_exp) = if let Expr::Real(f) = right.as_ref()
              && (f * 2.0).fract() == 0.0
            {
              let two_n_plus_2 = ((f + 1.0) * 2.0).round() as i128;
              (
                call(
                  "Rational",
                  vec![Expr::Integer(two_n_plus_2), Expr::Integer(2)],
                ),
                Expr::Real(f + 1.0),
              )
            } else {
              let s = simplify(plus2(*right.clone(), Expr::Integer(1)));
              (s.clone(), s)
            };
            // Special case: ∫ x^(-1) dx = Log[x]
            if matches!(&new_exp, Expr::Integer(0)) {
              return Some(call("Log", vec![id_expr(var)]));
            }
            let power_expr = pow2(*left.clone(), new_exp.clone());
            // When new_exp is a negative integer, use Wolfram canonical form:
            // x^n / n where n < 0 → Times[Rational[1, n], Power[x, n]]
            // e.g. x^(-2)/(-2) → Times[Rational[-1, 2], Power[x, -2]] → -1/2*1/x^2
            if let Expr::Integer(n) = &new_exp {
              let n = *n;
              if n < 0 {
                let abs_n = -n;
                // Build Rational[-1, abs_n] (= 1/n since n < 0)
                let coeff = if abs_n == 1 {
                  Expr::Integer(-1)
                } else {
                  call(
                    "Rational",
                    vec![Expr::Integer(-1), Expr::Integer(abs_n)],
                  )
                };
                return Some(times(vec![coeff, power_expr]));
              }
            }
            return Some(div2(power_expr, divisor_exp));
          }
          // ∫ E^x dx = E^x, ∫ E^(a*x) dx = E^(a*x)/a,
          // ∫ E^(-a*x^2) dx = Gaussian integral
          if matches!(left.as_ref(), Expr::Constant(c) if c == "E") {
            let exp_arg = right.as_ref();
            // ∫ E^x dx = E^x
            if let Expr::Identifier(n) = exp_arg
              && n == var
            {
              return Some(expr.clone());
            }
            // ∫ E^(a*x) dx = E^(a*x)/a
            if let Some(coeff) = try_match_linear_arg(exp_arg, var) {
              return Some(make_divided(expr.clone(), coeff));
            }
            // ∫ E^(-a*x^2) dx = Sqrt[Pi/a]/2 * Erf[Sqrt[a]*x]
            if let Some(coeff) = match_neg_a_x_squared(exp_arg, var) {
              return Some(make_gaussian_antiderivative(var, &coeff, "Erf"));
            }
            // ∫ E^(a*x^2) dx = Sqrt[Pi/a]/2 * Erfi[Sqrt[a]*x]  (a > 0)
            if let Some(coeff) = match_pos_a_x_squared(exp_arg, var) {
              return Some(make_gaussian_antiderivative(var, &coeff, "Erfi"));
            }
            // ∫ E^(-1/x^2) dx = x*E^(-1/x^2) + Sqrt[Pi]*Erf[1/x]
            // Standard integration-by-parts result; matches wolframscript
            // (which surfaces the `Erf[1/x]` term).
            if match_neg_inverse_x_squared(exp_arg, var) {
              let var_expr = id_expr(var);
              let inv_x = pow2(var_expr.clone(), Expr::Integer(-1));
              let term1 = times2(var_expr, expr.clone());
              let term2 =
                times2(make_sqrt(const_expr("Pi")), call1("Erf", inv_x));
              return Some(plus2(term1, term2));
            }
          }
          // ∫ a^x dx = a^x / Log[a], ∫ a^(c*x) dx = a^(c*x) / (c*Log[a])
          // where a is any constant base (not E, which is handled above)
          if is_constant_wrt(left, var) && !is_constant_wrt(right, var) {
            let exp_arg = right.as_ref();
            let log_a = call1("Log", *left.clone());
            // ∫ a^x dx = a^x / Log[a]
            if let Expr::Identifier(n) = exp_arg
              && n == var
            {
              return Some(div2(expr.clone(), log_a));
            }
            // ∫ a^(c*x) dx = a^(c*x) / (c * Log[a])
            if let Some(coeff) = try_match_linear_arg(exp_arg, var) {
              let divisor = simplify(times2(coeff, log_a));
              return Some(div2(expr.clone(), divisor));
            }
          }
          // ∫ Sin[x]^n dx, ∫ Cos[x]^n dx using Chebyshev expansion
          if let Expr::Integer(n) = right.as_ref()
            && *n >= 2
            && let Some(result) = if *n == 2 {
              try_integrate_trig_squared(left, var)
            } else {
              try_integrate_trig_power(left, *n, var)
                .or_else(|| try_integrate_tan_cot_power(left, *n, var))
            }
          {
            return Some(result);
          }
          // ∫ 1/Trig[x]^|n| dx: rewrite to the reciprocal-trig form
          // (Cos[x]^-2 → Sec[x]^2, Sin[x]^-2 → Csc[x]^2, …) and retry, so the
          // named-reciprocal integrators apply. The rewrite is an exact
          // identity; if the reciprocal form isn't integrable it falls through
          // unchanged.
          if let Expr::Integer(n) = right.as_ref()
            && *n < 0
            && let Expr::FunctionCall {
              name: tname,
              args: targs,
            } = left.as_ref()
            && targs.len() == 1
            && let Some(recip) = reciprocal_trig_name(tname)
          {
            let recip_call = call1(recip, targs[0].clone());
            // |n| == 1 yields the bare reciprocal (Sec[x]); higher powers keep
            // the Power wrapper (Sec[x]^2).
            let rewritten = if *n == -1 {
              recip_call
            } else {
              pow2(recip_call, Expr::Integer(-*n))
            };
            if let Some(result) = integrate(&rewritten, var) {
              return Some(result);
            }
          }
          // ∫ (a*x + b)^n dx where n >= 3 and the base is linear in var:
          // Use substitution: result = (a*x + b)^(n+1) / ((n+1) * a)
          // For n == 2, Wolfram expands instead, so we skip to the expand path.
          if let Expr::Integer(n) = right.as_ref()
            && *n >= 3
            && !is_constant_wrt(left, var)
            && let Some(a) = extract_linear_coefficient(left, var)
          {
            let n1 = Expr::Integer(*n + 1);
            let base_pow = pow2(left.as_ref().clone(), n1.clone());
            let denom = times(vec![n1, a]);
            return Some(div2(base_pow, denom));
          }
          // ∫ f(x)^n dx where n is a positive integer: try expanding (used for n == 2)
          if let Expr::Integer(n) = right.as_ref()
            && *n >= 2
            && !is_constant_wrt(left, var)
          {
            let expanded =
              crate::functions::polynomial_ast::expand_and_combine(expr);
            if !expr_str_eq(&expanded, expr) {
              return integrate(&expanded, var);
            }
          }
          // ∫ (1 - x^2)^(-1/2) dx = ArcSin[x]
          // ∫ (1 + x^2)^(-1/2) dx = ArcSinh[x]
          if is_rational_neg_half(right)
            && !is_constant_wrt(left, var)
            && let Some(result) = try_integrate_inverse_sqrt(left, var)
          {
            return Some(result);
          }
          // base^(-n) where base depends on var: treat as 1/base^n (rational)
          if let Expr::Integer(n) = right.as_ref()
            && *n < 0
            && !is_constant_wrt(left, var)
          {
            let denom = if *n == -1 {
              left.as_ref().clone()
            } else {
              pow2(*left.clone(), Expr::Integer(-*n))
            };
            // Try exp over linear
            if let Some(result) =
              try_match_exp_over_linear(&Expr::Integer(1), &denom, var)
            {
              return Some(result);
            }
            // Try rational function integration
            if let Some(result) =
              try_integrate_rational(&Expr::Integer(1), &denom, var)
            {
              return Some(result);
            }
          }
          None
        }
        _ => None,
      }
    }

    // Function calls
    Expr::FunctionCall { name, args } => {
      match name.as_str() {
        // Piecewise[{{val_i, cond_i}, …}, default?] is integrated piece by
        // piece. When the result has exactly two complementary conditions
        // (the second is the negation of the first), wolframscript drops
        // the second and uses its antiderivative as the default —
        // `∫ Piecewise[{{1, x ≤ 0}, {-1, x > 0}}] dx` →
        // `Piecewise[{{x, x ≤ 0}}, -x]`.
        "Piecewise" if !args.is_empty() => {
          let Expr::List(pieces) = &args[0] else {
            return None;
          };
          let mut new_pieces: Vec<Expr> = Vec::with_capacity(pieces.len());
          for item in pieces {
            if let Expr::List(pair) = item
              && pair.len() == 2
            {
              let antideriv = simplify(integrate(&pair[0], var)?);
              new_pieces
                .push(Expr::List(vec![antideriv, pair[1].clone()].into()));
            } else {
              return None;
            }
          }
          let default_expr = if args.len() == 2 {
            simplify(integrate(&args[1], var)?)
          } else {
            Expr::Integer(0)
          };
          // Detect 2-piece complementary conditions: drop the second piece
          // and promote its antiderivative to the default. Recognize
          // `x <= 0` ↔ `x > 0`, `x < 0` ↔ `x >= 0`, and (for symmetry) the
          // mirrored pair, anchored at any constant `c`.
          let is_complement =
            |a: &Expr, b: &Expr| -> bool { conditions_are_complementary(a, b) };
          // The default-0 case behaves like the no-default case: the two
          // complementary conditions partition the axis, so the default
          // is unreachable. (Piecewise evaluation normalizes a missing
          // default to an explicit 0, so both spellings arrive here.)
          let no_reachable_default = args.len() == 1
            || (args.len() == 2 && matches!(&args[1], Expr::Integer(0)));
          if no_reachable_default
            && new_pieces.len() == 2
            && let Expr::List(pair_a) = &new_pieces[0]
            && let Expr::List(pair_b) = &new_pieces[1]
            && pair_a.len() == 2
            && pair_b.len() == 2
            && is_complement(&pair_a[1], &pair_b[1])
          {
            return Some(call(
              "Piecewise",
              vec![
                Expr::List(vec![new_pieces[0].clone()].into()),
                pair_b[0].clone(),
              ],
            ));
          }
          Some(call(
            "Piecewise",
            if args.len() == 2 {
              vec![Expr::List(new_pieces.into()), default_expr]
            } else {
              vec![Expr::List(new_pieces.into())]
            },
          ))
        }
        "Plus" if args.len() >= 2 => {
          // ∫ (a + b + ...) dx = ∫ a dx + ∫ b dx + ...
          let integrals: Option<Vec<Expr>> =
            args.iter().map(|arg| integrate(arg, var)).collect();
          integrals.map(plus)
        }
        // ∫ RealSign[x] dx = Abs[x] (RealSign is the derivative of Abs
        // for real arguments, away from 0).
        "RealSign" if args.len() == 1 => {
          if matches!(&args[0], Expr::Identifier(n) if n == var) {
            Some(call1("Abs", id_expr(var)))
          } else {
            None
          }
        }
        // ∫ RealAbs[x] dx = (x * RealAbs[x]) / 2. Differentiating
        // (x*RealAbs[x])/2 with the rule d/dx[RealAbs[x]] = x/RealAbs[x]
        // collapses x^2/RealAbs[x] back to RealAbs[x], so the chosen
        // antiderivative recovers the original integrand (away from 0).
        "RealAbs" if args.len() == 1 => {
          if matches!(&args[0], Expr::Identifier(n) if n == var) {
            let x = id_expr(var);
            let real_abs_x = call1("RealAbs", x.clone());
            Some(div2(times2(x, real_abs_x), Expr::Integer(2)))
          } else {
            None
          }
        }
        "Sin" if args.len() == 1 => {
          // ∫ sin(a*x) dx = -cos(a*x)/a
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let cos_expr = call_expr("Cos", args);
            return Some(make_neg_divided(cos_expr, coeff));
          }
          // ∫ Sin[a*x^2] dx = Sqrt[Pi/2]/Sqrt[a] * FresnelS[Sqrt[a] Sqrt[2/Pi] x]
          if let Some(coeff) = match_pos_a_x_squared(&args[0], var) {
            return Some(make_fresnel_antiderivative(var, &coeff, "FresnelS"));
          }
          None
        }
        // Inverse trig antiderivatives for rational-linear arguments
        // `a*var` (no additive constant). Matches Mathematica's chosen
        // normalization where `q^2` and `p^2 x^2` live inside the Sqrt.
        "ArcSin" | "ArcCos" if args.len() == 1 => {
          let coeff = try_match_linear_arg(&args[0], var)?;
          let (p, q) = decompose_rational_coeff(&coeff)?;
          arcsin_arccos_linear_antideriv(name, args, var, p, q)
        }
        "ArcTan" if args.len() == 1 => {
          if let Expr::Identifier(name) = &args[0]
            && name == var
          {
            let x = id_expr(var);
            let x_sq = pow2(x.clone(), Expr::Integer(2));
            let one_plus = plus2(Expr::Integer(1), x_sq);
            let log_term = call1("Log", one_plus);
            // x ArcTan[x] - Log[1 + x^2] / 2
            return Some(minus2(
              times2(x, call_expr("ArcTan", args)),
              div2(log_term, Expr::Integer(2)),
            ));
          }
          None
        }
        // Integration by parts of the exponential/trig integral functions
        // (argument = x); each is x F[x] plus the elementary ∫ x F'[x]:
        //   ∫ SinIntegral[x]    = x SinIntegral[x]  + Cos[x]
        //   ∫ CosIntegral[x]    = x CosIntegral[x]  - Sin[x]
        //   ∫ SinhIntegral[x]   = x SinhIntegral[x] - Cosh[x]
        //   ∫ CoshIntegral[x]   = x CoshIntegral[x] - Sinh[x]
        //   ∫ ExpIntegralEi[x]  = x ExpIntegralEi[x] - E^x
        "SinIntegral" | "CosIntegral" | "SinhIntegral" | "CoshIntegral"
        | "ExpIntegralEi"
          if args.len() == 1 =>
        {
          if let Expr::Identifier(n) = &args[0]
            && n == var
          {
            let x = id_expr(var);
            let neg = |e: Expr| times2(Expr::Integer(-1), e);
            let correction = match name.as_str() {
              "SinIntegral" => call1("Cos", x.clone()),
              "CosIntegral" => neg(call1("Sin", x.clone())),
              "SinhIntegral" => neg(call1("Cosh", x.clone())),
              "CoshIntegral" => neg(call1("Sinh", x.clone())),
              _ => neg(pow2(const_expr("E"), x.clone())),
            };
            let x_f = times2(
              x,
              Expr::FunctionCall {
                name: name.clone(),
                args: args.clone(),
              },
            );
            return Some(simplify(plus2(x_f, correction)));
          }
          None
        }
        // Integration by parts of the inverse hyperbolic functions (arg = x):
        //   ∫ ArcSinh[x] = x ArcSinh[x] - Sqrt[1 + x^2]
        //   ∫ ArcCosh[x] = x ArcCosh[x] - Sqrt[-1 + x] Sqrt[1 + x]
        //   ∫ ArcTanh[x] = x ArcTanh[x] + Log[1 - x^2]/2
        //   ∫ ArcCoth[x] = x ArcCoth[x] + Log[1 - x^2]/2
        "ArcSinh" | "ArcCosh" | "ArcTanh" | "ArcCoth" if args.len() == 1 => {
          if let Expr::Identifier(n) = &args[0]
            && n == var
          {
            let x = id_expr(var);
            let sqrt = |e: Expr| call1("Sqrt", e);
            let x_sq = pow2(x.clone(), Expr::Integer(2));
            let correction = match name.as_str() {
              // -Sqrt[1 + x^2]
              "ArcSinh" => {
                times2(Expr::Integer(-1), sqrt(plus2(Expr::Integer(1), x_sq)))
              }
              // -Sqrt[-1 + x] Sqrt[1 + x] (wolframscript keeps the split radical)
              "ArcCosh" => times2(
                Expr::Integer(-1),
                times2(
                  sqrt(plus2(Expr::Integer(-1), x.clone())),
                  sqrt(plus2(Expr::Integer(1), x.clone())),
                ),
              ),
              // Log[1 - x^2]/2  (ArcTanh and ArcCoth share this)
              _ => div2(
                call("Log", vec![minus2(Expr::Integer(1), x_sq)]),
                Expr::Integer(2),
              ),
            };
            let x_f = times2(
              x,
              Expr::FunctionCall {
                name: name.clone(),
                args: args.clone(),
              },
            );
            return Some(simplify(plus2(x_f, correction)));
          }
          None
        }
        // Integration by parts of the error / Fresnel functions (argument = x):
        //   ∫ Erf[x]      = x Erf[x]      + E^(-x^2)/Sqrt[Pi]
        //   ∫ Erfc[x]     = x Erfc[x]     - E^(-x^2)/Sqrt[Pi]
        //   ∫ Erfi[x]     = x Erfi[x]     - E^(x^2)/Sqrt[Pi]
        //   ∫ FresnelS[x] = x FresnelS[x] + Cos[(Pi x^2)/2]/Pi
        //   ∫ FresnelC[x] = x FresnelC[x] - Sin[(Pi x^2)/2]/Pi
        "Erf" | "Erfc" | "Erfi" | "FresnelS" | "FresnelC"
          if args.len() == 1 =>
        {
          if let Expr::Identifier(n) = &args[0]
            && n == var
          {
            let x = id_expr(var);
            let x_sq = pow2(x.clone(), Expr::Integer(2));
            let sqrt_pi = call1("Sqrt", const_expr("Pi"));
            let neg = |e: Expr| times2(Expr::Integer(-1), e);
            // exp(-x^2)/Sqrt[Pi] used by Erf/Erfc.
            let gauss = || {
              div2(
                Expr::Integer(1),
                times2(pow2(const_expr("E"), x_sq.clone()), sqrt_pi.clone()),
              )
            };
            // (Pi x^2)/2 argument for the Fresnel corrections.
            let fresnel_arg =
              || div2(times2(const_expr("Pi"), x_sq.clone()), Expr::Integer(2));
            let correction = match name.as_str() {
              "Erf" => gauss(),
              "Erfc" => neg(gauss()),
              "Erfi" => {
                neg(div2(pow2(const_expr("E"), x_sq.clone()), sqrt_pi.clone()))
              }
              "FresnelS" => div2(call1("Cos", fresnel_arg()), const_expr("Pi")),
              _ => neg(div2(call1("Sin", fresnel_arg()), const_expr("Pi"))),
            };
            let x_f = times2(
              x,
              Expr::FunctionCall {
                name: name.clone(),
                args: args.clone(),
              },
            );
            return Some(simplify(plus2(x_f, correction)));
          }
          None
        }
        "Cos" if args.len() == 1 => {
          // ∫ cos(a*x) dx = sin(a*x)/a
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let sin_expr = call_expr("Sin", args);
            return Some(make_divided(sin_expr, coeff));
          }
          // ∫ Cos[a*x^2] dx = Sqrt[Pi/2]/Sqrt[a] * FresnelC[Sqrt[a] Sqrt[2/Pi] x]
          if let Some(coeff) = match_pos_a_x_squared(&args[0], var) {
            return Some(make_fresnel_antiderivative(var, &coeff, "FresnelC"));
          }
          None
        }
        "Exp" if args.len() == 1 => {
          // ∫ e^x dx = e^x
          if let Expr::Identifier(n) = &args[0]
            && n == var
          {
            return Some(call_expr("Exp", args));
          }
          // ∫ e^(a*x) dx = e^(a*x)/a  (linear argument)
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let exp_expr = call_expr("Exp", args);
            return Some(make_divided(exp_expr, coeff));
          }
          // ∫ Exp[-a*x^2] dx = Sqrt[Pi/a]/2 * Erf[Sqrt[a]*x]
          // (when a=1: Sqrt[Pi]/2 * Erf[x])
          if let Some(coeff) = match_neg_a_x_squared(&args[0], var) {
            return Some(make_gaussian_antiderivative(var, &coeff, "Erf"));
          }
          // ∫ Exp[a*x^2] dx = Sqrt[Pi/a]/2 * Erfi[Sqrt[a]*x]  (a > 0)
          if let Some(coeff) = match_pos_a_x_squared(&args[0], var) {
            return Some(make_gaussian_antiderivative(var, &coeff, "Erfi"));
          }
          None
        }
        "Sinh" if args.len() == 1 => {
          // ∫ sinh(a*x) dx = cosh(a*x)/a
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let cosh_expr = call_expr("Cosh", args);
            return Some(make_divided(cosh_expr, coeff));
          }
          None
        }
        "Cosh" if args.len() == 1 => {
          // ∫ cosh(a*x) dx = sinh(a*x)/a
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let sinh_expr = call_expr("Sinh", args);
            return Some(make_divided(sinh_expr, coeff));
          }
          None
        }
        "Tan" if args.len() == 1 => {
          // ∫ tan(a*x) dx = -Log[Cos[a*x]]/a
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let cos_expr = call_expr("Cos", args);
            let log_cos = call1("Log", cos_expr);
            return Some(make_neg_divided(log_cos, coeff));
          }
          None
        }
        "Cot" if args.len() == 1 => {
          // ∫ cot(a*x) dx = Log[Sin[a*x]]/a
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let sin_expr = call_expr("Sin", args);
            let log_sin = call1("Log", sin_expr);
            return Some(make_divided(log_sin, coeff));
          }
          None
        }
        "Tanh" if args.len() == 1 => {
          // ∫ tanh(a*x) dx = Log[Cosh[a*x]]/a
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let cosh_expr = call_expr("Cosh", args);
            let log_cosh = call1("Log", cosh_expr);
            return Some(make_divided(log_cosh, coeff));
          }
          None
        }
        "Coth" if args.len() == 1 => {
          // ∫ coth(a*x) dx = Log[Sinh[a*x]]/a
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let sinh_expr = call_expr("Sinh", args);
            let log_sinh = call1("Log", sinh_expr);
            return Some(make_divided(log_sinh, coeff));
          }
          None
        }
        "Sec" if args.len() == 1 => {
          // ∫ sec(a*x) dx = ArcCoth[Sin[a*x]]/a (wolframscript's form)
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let sin_expr = call_expr("Sin", args);
            let arccoth = call1("ArcCoth", sin_expr);
            return Some(make_divided(arccoth, coeff));
          }
          None
        }
        "Csc" if args.len() == 1 => {
          // ∫ csc(a*x) dx = -ArcTanh[Cos[a*x]]/a (wolframscript's form)
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let cos_expr = call_expr("Cos", args);
            let arctanh = call1("ArcTanh", cos_expr);
            return Some(make_neg_divided(arctanh, coeff));
          }
          None
        }
        "Sech" if args.len() == 1 => {
          // ∫ sech(a*x) dx = -ArcCot[Sinh[a*x]]/a (wolframscript's form)
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let sinh_expr = call_expr("Sinh", args);
            let arccot = call1("ArcCot", sinh_expr);
            return Some(make_neg_divided(arccot, coeff));
          }
          None
        }
        "Csch" if args.len() == 1 => {
          // ∫ csch(a*x) dx = -ArcTanh[Cosh[a*x]]/a (wolframscript's form)
          if let Some(coeff) = try_match_linear_arg(&args[0], var) {
            let cosh_expr = call_expr("Cosh", args);
            let arctanh = call1("ArcTanh", cosh_expr);
            return Some(make_neg_divided(arctanh, coeff));
          }
          None
        }
        "Log" if args.len() == 1 => {
          // ∫ Log[u] dx = x (Log[u] - 1) for u = x, and -x + x Log[a x] for a
          // linear argument — the forms wolframscript writes.
          if let Expr::Identifier(name) = &args[0]
            && name == var
          {
            let x = id_expr(var);
            return Some(times2(
              x,
              plus2(Expr::Integer(-1), call_expr("Log", args)),
            ));
          }
          // ∫ Log[a x] dx = -x + x Log[a x]: the scale does not factor out.
          if let Some(coefficient) = extract_linear_coefficient(&args[0], var)
            && matches!(
              crate::evaluator::evaluate_function_call_ast(
                "Subtract",
                &[args[0].clone(), times2(coefficient, id_expr(var)),],
              ),
              Ok(Expr::Integer(0))
            )
          {
            let x = id_expr(var);
            return Some(plus2(
              neg1(x.clone()),
              times2(x, call_expr("Log", args)),
            ));
          }
          // ∫ Log[Log[u]] dx with u = a*x + b linear in x:
          //   x*Log[Log[u]] - LogIntegral[u]/a        (b == 0)
          //   (u*Log[Log[u]])/a - LogIntegral[u]/a    (b != 0)
          if let Expr::FunctionCall {
            name: inner_name,
            args: inner_args,
          } = &args[0]
            && inner_name == "Log"
            && inner_args.len() == 1
          {
            let u = inner_args[0].clone();
            if let Some(coeff) = extract_linear_coefficient(&u, var) {
              let log_log = call_expr("Log", args);
              let first = if try_match_linear_arg(&u, var).is_some() {
                // u = a*x, so u/a = x
                times2(id_expr(var), log_log)
              } else {
                make_divided(times2(u.clone(), log_log), coeff.clone())
              };
              let li = call1("LogIntegral", u);
              return Some(plus2(first, make_neg_divided(li, coeff)));
            }
          }
          None
        }
        "Times" => {
          // ∫ (c1 * c2 * ... * f(x)) dx = c1 * c2 * ... * ∫ f(x) dx
          let (const_factors, var_factors): (Vec<_>, Vec<_>) =
            args.iter().partition(|a| is_constant_wrt(a, var));
          if var_factors.len() == 1 {
            let int_var = integrate(var_factors[0], var)?;
            let const_expr = if const_factors.is_empty() {
              return Some(int_var);
            } else if const_factors.len() == 1 {
              const_factors[0].clone()
            } else {
              times(const_factors.into_iter().cloned().collect())
            };
            Some(times2(const_expr, int_var))
          } else if var_factors.is_empty() {
            // All constant: ∫ c dx = c*x
            let const_expr = call_expr("Times", args);
            Some(times2(const_expr, id_expr(var)))
          } else {
            // Direct-derivative products: Sec*Tan, Csc*Cot, Sech*Tanh,
            // Csch*Coth (carrying through any constant factors).
            if let Some(result) =
              try_integrate_derivative_product(&var_factors, var)
            {
              if const_factors.is_empty() {
                return Some(result);
              }
              let const_expr = if const_factors.len() == 1 {
                const_factors[0].clone()
              } else {
                times(const_factors.iter().map(|e| (*e).clone()).collect())
              };
              return Some(times2(const_expr, result));
            }
            // Multiple variable-dependent factors: check for fraction form
            // Times[..., Power[den, -1]] → treat as numerator / denominator
            let mut num_var_factors: Vec<Expr> = Vec::new();
            let mut den_factors: Vec<Expr> = Vec::new();
            for vf in &var_factors {
              // Extract base and negative exponent from Power[base, -n]
              let neg_power = match vf {
                Expr::FunctionCall {
                  name: pname,
                  args: pargs,
                } if pname == "Power" && pargs.len() == 2 => {
                  if let Expr::Integer(n) = &pargs[1] {
                    if *n < 0 {
                      Some((pargs[0].clone(), *n))
                    } else {
                      None
                    }
                  } else {
                    None
                  }
                }
                Expr::BinaryOp {
                  op: BinaryOperator::Power,
                  left,
                  right,
                } => {
                  if let Expr::Integer(n) = right.as_ref() {
                    if *n < 0 {
                      Some((*left.clone(), *n))
                    } else {
                      None
                    }
                  } else {
                    None
                  }
                }
                _ => None,
              };
              if let Some((base, neg_exp)) = neg_power {
                if neg_exp == -1 {
                  den_factors.push(base);
                } else {
                  den_factors.push(pow2(base, Expr::Integer(-neg_exp)));
                }
              } else {
                num_var_factors.push((*vf).clone());
              }
            }
            if !den_factors.is_empty() {
              let numerator = if num_var_factors.is_empty() {
                Expr::Integer(1)
              } else if num_var_factors.len() == 1 {
                num_var_factors.remove(0)
              } else {
                times(num_var_factors)
              };
              let denominator = if den_factors.len() == 1 {
                den_factors.remove(0)
              } else {
                times(den_factors)
              };
              // Helper to multiply constant factors back to a result
              let apply_const = |result: Expr| -> Expr {
                if const_factors.is_empty() {
                  result
                } else {
                  let const_expr = if const_factors.len() == 1 {
                    const_factors[0].clone()
                  } else {
                    times(const_factors.iter().map(|e| (*e).clone()).collect())
                  };
                  times2(const_expr, result)
                }
              };
              // Try the same logic as the Divide arm
              if is_constant_wrt(&denominator, var)
                && let Some(int_num) = integrate(&numerator, var)
              {
                return Some(apply_const(
                  crate::functions::math_ast::make_divide(int_num, denominator),
                ));
              }
              // Try exp over linear: ∫ E^(a*x) / (c*x) dx
              if let Some(result) =
                try_match_exp_over_linear(&numerator, &denominator, var)
              {
                return Some(apply_const(result));
              }
              // ∫ Sin[a*x]/(c*x) dx = SinIntegral[a*x]/c (and Cos/Sinh/Cosh)
              if let Some(result) =
                try_match_si_ci_over_linear(&numerator, &denominator, var)
              {
                return Some(apply_const(result));
              }
              // Non-monic linear substitution needs the signed numerator
              // content to choose the logarithm argument consistently, and
              // a factor shared with the denominator is cancelled together
              // with its content: Wolfram reduces `2 x/(2 x - 4 x^2)` to
              // `1/(1 - 2 x)`, not `2/(2 - 4 x)`.
              let poly_coeffs = |e: &Expr| {
                crate::functions::polynomial_ast::extract_poly_coeffs(
                  &crate::functions::polynomial_ast::expand_and_combine(e),
                  var,
                )
              };
              let include_constants = !const_factors.is_empty()
                && poly_coeffs(&denominator).is_some_and(|den| {
                  (den.len() == 2 && den[1].abs() != 1)
                    || poly_coeffs(&numerator).is_some_and(|num| {
                      crate::functions::polynomial_ast::poly_gcd(&num, &den)
                        .is_some_and(|common| common.len() > 1)
                    })
                    || poly_coeffs(&apply_const(numerator.clone())).is_some_and(
                      |num| {
                        num.iter().chain(den.iter()).copied().fold(0, gcd_i128)
                          > 1
                      },
                    )
                })
                && poly_coeffs(&apply_const(numerator.clone())).is_some();
              let rational_numerator = if include_constants {
                apply_const(numerator.clone())
              } else {
                numerator.clone()
              };
              if let Some(result) =
                try_integrate_rational(&rational_numerator, &denominator, var)
              {
                return Some(if include_constants {
                  result
                } else {
                  apply_const(result)
                });
              }
            }
            // Try trig product: Sin[f]^m * Cos[f]^n
            let var_refs: Vec<&Expr> = var_factors.clone();
            // ∫ E^(a x) Sin[b x] dx / ∫ E^(a x) Cos[b x] dx
            if let Some(et_result) =
              try_integrate_exp_trig_product(&var_refs, var)
            {
              if const_factors.is_empty() {
                return Some(et_result);
              }
              let const_expr = if const_factors.len() == 1 {
                const_factors[0].clone()
              } else {
                times(const_factors.into_iter().cloned().collect())
              };
              return Some(times2(const_expr, et_result));
            }
            if let Some(trig_result) =
              try_integrate_sin_cos_product(&var_refs, var)
                .or_else(|| try_integrate_trig_quotient(&var_refs, &[], var))
                .or_else(|| try_integrate_tangent_product(&var_refs, var))
            {
              if const_factors.is_empty() {
                return Some(trig_result);
              }
              let const_expr = if const_factors.len() == 1 {
                const_factors[0].clone()
              } else {
                times(const_factors.into_iter().cloned().collect())
              };
              return Some(times2(const_expr, trig_result));
            }
            // Trig product-to-sum: Sin[m x] Sin[n x], m != n, etc.
            if let Some(pts_result) =
              try_integrate_trig_product_to_sum(&var_refs, var)
            {
              if const_factors.is_empty() {
                return Some(pts_result);
              }
              let const_expr = if const_factors.len() == 1 {
                const_factors[0].clone()
              } else {
                times(const_factors.into_iter().cloned().collect())
              };
              return Some(times2(const_expr, pts_result));
            }
            // Try u-substitution for pairs of variable-dependent factors
            if var_factors.len() == 2
              && let Some(usub_result) =
                try_u_substitution_binary(var_factors[0], var_factors[1], var)
            {
              let result = if const_factors.is_empty() {
                usub_result
              } else {
                let const_expr = if const_factors.len() == 1 {
                  const_factors[0].clone()
                } else {
                  times(const_factors.into_iter().cloned().collect())
                };
                times2(const_expr, usub_result)
              };
              return Some(result);
            }
            // Substitutions through a quadratic radical, ahead of the
            // integration by parts they would otherwise recurse into.
            if let Some(result) =
              try_integrate_through_sqrt_quadratic(expr, var)
            {
              return Some(result);
            }
            // Fall through to integration by parts
            if let Some(ibp_result) = try_integration_by_parts(&var_refs, var) {
              // Multiply back the constant factors
              if const_factors.is_empty() {
                Some(ibp_result)
              } else {
                let const_expr = if const_factors.len() == 1 {
                  const_factors[0].clone()
                } else {
                  times(const_factors.into_iter().cloned().collect())
                };
                Some(times2(const_expr, ibp_result))
              }
            } else {
              None
            }
          }
        }
        // Power[base, exp] as FunctionCall → normalize to BinaryOp and recurse
        "Power" if args.len() == 2 => {
          let as_binop = pow2(args[0].clone(), args[1].clone());
          integrate(&as_binop, var)
        }
        _ => None,
      }
    }

    // Unary minus
    Expr::UnaryOp { op, operand } => {
      if matches!(op, UnaryOperator::Minus) {
        let int = integrate(operand, var)?;
        Some(neg1(int))
      } else {
        None
      }
    }

    _ => None,
  }
}

/// Rebuild `expr` bottom-up, letting `f` replace a sub-expression first.
/// `f` returns `Some(Some(e))` to substitute `e`, `Some(None)` to descend
/// into the children, and `None` to give up on the whole rewrite.
fn rewrite_subexprs(
  expr: &Expr,
  f: &mut dyn FnMut(&Expr) -> Option<Option<Expr>>,
) -> Option<Expr> {
  if let Some(replacement) = f(expr)? {
    return Some(replacement);
  }
  Some(match expr {
    Expr::FunctionCall { name, args } => {
      let mut new_args = Vec::with_capacity(args.len());
      for a in args {
        new_args.push(rewrite_subexprs(a, f)?);
      }
      call(name, new_args)
    }
    Expr::List(items) => {
      let mut new_items = Vec::with_capacity(items.len());
      for a in items {
        new_items.push(rewrite_subexprs(a, f)?);
      }
      Expr::List(new_items.into())
    }
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(rewrite_subexprs(left, f)?),
      right: Box::new(rewrite_subexprs(right, f)?),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(rewrite_subexprs(operand, f)?),
    },
    other => other.clone(),
  })
}

/// The exponent `k·var` of `E^(k·var)` (or `Exp[k·var]`) as the reduced
/// rational `k = (p, q)`; `None` for any other expression.
fn exp_of_rational_multiple(expr: &Expr, var: &str) -> Option<(i128, i128)> {
  let exponent = match expr {
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[0], Expr::Constant(c) if c == "E") =>
    {
      &args[1]
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Constant(c) if c == "E") => right,
    Expr::FunctionCall { name, args } if name == "Exp" && args.len() == 1 => {
      &args[0]
    }
    _ => return None,
  };
  let coeff = try_match_linear_arg(exponent, var)?;
  let coeff = crate::evaluator::evaluate_expr_to_expr(&coeff).ok()?;
  let (p, q) = decompose_rational_coeff(&coeff)?;
  (p != 0).then_some((p, q))
}

/// ∫ R(E^(g·x)) dx for a function R in which `x` occurs only through
/// exponentials `E^(k·x)` with rational `k`: substitute `u = E^(g·x)`
/// (`g` the greatest common divisor of the `k`), integrate
/// `R(u)/(g·u)` in `u`, and substitute back. Covers e.g.
/// `∫ E^(2x)/(1 + E^x) dx = E^x - Log[1 + E^x]`.
fn try_integrate_exp_substitution(expr: &Expr, var: &str) -> Option<Expr> {
  let mut ks: Vec<(i128, i128)> = Vec::new();
  rewrite_subexprs(expr, &mut |e| {
    if let Some(k) = exp_of_rational_multiple(e, var) {
      ks.push(k);
      return Some(Some(e.clone()));
    }
    match e {
      Expr::Identifier(name) if name == var => None,
      Expr::Identifier(_)
      | Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(_, _)
      | Expr::String(_)
      | Expr::Constant(_)
      | Expr::FunctionCall { .. }
      | Expr::List(_)
      | Expr::BinaryOp { .. }
      | Expr::UnaryOp { .. } => Some(None),
      _ if is_constant_wrt(e, var) => Some(Some(e.clone())),
      _ => None,
    }
  })?;
  if ks.is_empty() {
    return None;
  }
  // g = gcd(numerators) / lcm(denominators)
  let (gp, gq) = ks.iter().fold((0i128, 1i128), |(ap, aq), &(bp, bq)| {
    let l = aq / gcd_i128(aq, bq) * bq;
    (gcd_i128(ap, bp), l)
  });
  if gp == 0 {
    return None;
  }
  let u_name = format!("{var}$expsubst");
  let u = id_expr(&u_name);
  let substituted = rewrite_subexprs(expr, &mut |e| {
    let Some((p, q)) = exp_of_rational_multiple(e, var) else {
      return Some(None);
    };
    // (p/q) / (gp/gq) is an integer by construction of g.
    let n = (p * gq) / (q * gp);
    Some(Some(if n == 1 {
      u.clone()
    } else {
      pow2(u.clone(), Expr::Integer(n))
    }))
  })?;
  if !is_constant_wrt(&substituted, var) {
    return None;
  }
  let g = if gq == 1 {
    Expr::Integer(gp)
  } else {
    call("Rational", vec![Expr::Integer(gp), Expr::Integer(gq)])
  };
  let integrand_u = crate::evaluator::evaluate_expr_to_expr(&times(vec![
    substituted,
    pow2(times2(g.clone(), u.clone()), Expr::Integer(-1)),
  ]))
  .ok()?;
  let primitive = crate::evaluator::evaluate_function_call_ast(
    "Integrate",
    &[integrand_u, u.clone()],
  )
  .ok()?;
  if expr_mentions_head(&primitive, "Integrate") {
    return None;
  }
  // Log[u] is Log[E^(g x)] = g x along the real line, which is how
  // wolframscript writes it (∫ 1/(1 + E^x) dx = x - Log[1 + E^x]).
  let linear = times2(g.clone(), id_expr(var));
  let primitive = rewrite_subexprs(&primitive, &mut |e| {
    Some(match e {
      Expr::FunctionCall { name, args }
        if name == "Log"
          && args.len() == 1
          && matches!(&args[0], Expr::Identifier(n) if *n == u_name) =>
      {
        Some(linear.clone())
      }
      _ => None,
    })
  })?;
  let back = crate::syntax::substitute_variable(
    &primitive,
    &u_name,
    &pow2(const_expr("E"), times2(g, id_expr(var))),
  );
  crate::evaluator::evaluate_expr_to_expr(&back).ok()
}

/// ∫ p(x)/q(x) dx for a rational function the partial-fraction rules
/// above miss in its given shape (e.g. `1/(x^2 (1 + x))`): decompose it
/// with `Apart` and integrate the decomposition term by term.
fn try_integrate_by_apart(expr: &Expr, var: &str) -> Option<Expr> {
  let eval = |name: &str, args: Vec<Expr>| {
    crate::evaluator::evaluate_function_call_ast(name, &args).ok()
  };
  let together = eval("Together", vec![expr.clone()])?;
  let num = eval("Numerator", vec![together.clone()])?;
  let den = eval("Denominator", vec![together])?;
  if is_constant_wrt(&den, var)
    || !crate::functions::polynomial_ast::is_polynomial(&num, var)
    || !crate::functions::polynomial_ast::is_polynomial(&den, var)
  {
    return None;
  }
  let apart = eval("Apart", vec![expr.clone(), id_expr(var)])?;
  if expr_str_eq(&apart, expr)
    || !matches!(&apart, Expr::FunctionCall { name, .. } if name == "Plus")
  {
    return None;
  }
  let primitive = eval("Integrate", vec![apart, id_expr(var)])?;
  (!expr_mentions_head(&primitive, "Integrate")).then_some(primitive)
}

/// ∫ f dx for a trigonometric integrand with multiple angles
/// (`Sin[n x]`, `Cos[n x]` for an integer `n ≥ 2`): expand those into
/// powers of `Sin[x]` and `Cos[x]`, distribute, and integrate the
/// resulting sum term by term. Covers e.g. `∫ Cos[2x] Tan[x] dx`.
fn try_integrate_multiple_angle_trig(expr: &Expr, var: &str) -> Option<Expr> {
  let mut changed = false;
  let rewritten = rewrite_subexprs(expr, &mut |e| {
    if let Expr::FunctionCall { name, args } = e
      && matches!(name.as_str(), "Sin" | "Cos")
      && args.len() == 1
      && let Some(coeff) = try_match_linear_arg(&args[0], var)
      && let Expr::Integer(n) = coeff
      && (2..=12).contains(&n.abs())
    {
      let expanded = crate::evaluator::evaluate_function_call_ast(
        "TrigExpand",
        std::slice::from_ref(e),
      )
      .ok()?;
      changed = true;
      return Some(Some(expanded));
    }
    Some(None)
  })?;
  if !changed {
    return None;
  }
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&rewritten).ok()?;
  let expanded =
    crate::evaluator::evaluate_function_call_ast("Expand", &[evaluated])
      .ok()?;
  let primitive = crate::evaluator::evaluate_function_call_ast(
    "Integrate",
    &[expanded, id_expr(var)],
  )
  .ok()?;
  if expr_mentions_head(&primitive, "Integrate") {
    return None;
  }
  Some(primitive)
}

/// Simplify an expression
pub fn simplify(mut expr: Expr) -> Expr {
  match &mut expr {
    Expr::BinaryOp { op, left, right } => {
      let op = *op;
      let left = simplify(*std::mem::replace(left, Box::new(Expr::Integer(0))));
      let right =
        simplify(*std::mem::replace(right, Box::new(Expr::Integer(0))));

      use BinaryOperator as B;
      match (&op, &left, &right) {
        // 0 + x = x
        (B::Plus, Expr::Integer(0), _) => return right,
        // x + 0 = x
        (B::Plus, _, Expr::Integer(0)) => return left,
        // 0 * x = 0
        (B::Times, Expr::Integer(0), _) | (B::Times, _, Expr::Integer(0)) => {
          return Expr::Integer(0);
        }
        // 1 * x = x
        (B::Times, Expr::Integer(1), _) => return right,
        // x * 1 = x
        (B::Times, _, Expr::Integer(1)) => return left,
        // x - 0 = x
        (B::Minus, _, Expr::Integer(0)) => return left,
        // 0 - n = -n  (for integers)
        (B::Minus, Expr::Integer(0), Expr::Integer(n)) => {
          return Expr::Integer(-n);
        }
        // 0 - (-x) = x
        (
          B::Minus,
          Expr::Integer(0),
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          },
        ) => {
          return *operand.clone();
        }
        // 0 - x = -x  (general)
        (B::Minus, Expr::Integer(0), _) => {
          return neg1(right);
        }
        // x / 1 = x
        (B::Divide, _, Expr::Integer(1)) => return left,
        // x^0 = 1
        (B::Power, _, Expr::Integer(0)) => return Expr::Integer(1),
        // x^1 = x
        (B::Power, _, Expr::Integer(1)) => return left,
        // 0^n = 0 (for n > 0)
        (B::Power, Expr::Integer(0), Expr::Integer(n)) if *n > 0 => {
          return Expr::Integer(0);
        }
        // 1^n = 1
        (B::Power, Expr::Integer(1), _) => return Expr::Integer(1),
        // Numeric simplification (an overflowing one is left to the
        // general path below, which works in big integers)
        (B::Plus, Expr::Integer(a), Expr::Integer(b))
          if a.checked_add(*b).is_some() =>
        {
          return Expr::Integer(a + b);
        }
        (B::Minus, Expr::Integer(a), Expr::Integer(b))
          if a.checked_sub(*b).is_some() =>
        {
          return Expr::Integer(a - b);
        }
        (B::Times, Expr::Integer(a), Expr::Integer(b))
          if a.checked_mul(*b).is_some() =>
        {
          return Expr::Integer(a * b);
        }
        _ => {}
      }

      // For Power, delegate to power_two for proper expansion (e.g. (3*x)^2 → 9*x^2)
      // Only for non-negative exponents to preserve canonical form
      if matches!(op, B::Power)
        && matches!(&right, Expr::Integer(n) if *n >= 0)
        && let Ok(result) = crate::functions::math_ast::power_two(&left, &right)
      {
        return result;
      }
      // For Times, delegate to times_ast for proper flattening and sorting
      if matches!(op, B::Times)
        && let Ok(result) =
          crate::functions::math_ast::times_ast(&[left.clone(), right.clone()])
      {
        return result;
      }
      // For Plus, delegate to plus_ast for proper sorting
      if matches!(op, B::Plus)
        && let Ok(result) =
          crate::functions::math_ast::plus_ast(&[left.clone(), right.clone()])
      {
        return result;
      }

      binop(op, left, right)
    }
    Expr::UnaryOp { op, operand } => {
      let op = *op;
      let operand =
        simplify(*std::mem::replace(operand, Box::new(Expr::Integer(0))));
      if matches!(&op, UnaryOperator::Minus) {
        if let Expr::Integer(0) = operand {
          return Expr::Integer(0);
        }
        if let Expr::Integer(n) = operand {
          return Expr::Integer(-n);
        }
        // --x → x (double negation)
        if let Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand: ref inner,
        } = operand
        {
          return *inner.clone();
        }
      }
      Expr::UnaryOp {
        op,
        operand: Box::new(operand),
      }
    }
    Expr::FunctionCall { name, args } => {
      let name = std::mem::take(name);
      let args: Vec<Expr> =
        std::mem::take(args).into_iter().map(simplify).collect();

      // Delegate Power[base, exp] to power_two for proper expansion
      // Only for non-negative exponents to avoid distributing (a*b)^(-n)
      // which changes canonical form (e.g. Sqrt[-1+x]*Sqrt[1+x] factor ordering)
      if name == "Power" && args.len() == 2 {
        let is_non_neg = matches!(&args[1], Expr::Integer(n) if *n >= 0);
        if is_non_neg
          && let Ok(result) =
            crate::functions::math_ast::power_two(&args[0], &args[1])
        {
          return result;
        }
      }
      // Convert Exp[x] → E^x
      if name == "Exp"
        && args.len() == 1
        && let Ok(result) =
          crate::functions::math_ast::power_two(&const_expr("E"), &args[0])
      {
        return result;
      }
      // Delegate Sqrt to handle Sqrt[0] → 0, Sqrt[1] → 1, etc.
      if name == "Sqrt" && args.len() == 1 {
        let canonical = make_sqrt(args[0].clone());
        if let Some(inner) = is_sqrt(&canonical) {
          if matches!(inner, Expr::Integer(0)) {
            return Expr::Integer(0);
          }
          if matches!(inner, Expr::Integer(1)) {
            return Expr::Integer(1);
          }
        }
      }

      Expr::FunctionCall {
        name,
        args: args.into(),
      }
    }
    _ => expr,
  }
}

/// Extract base and exponent from Power expressions (both BinaryOp and FunctionCall forms)
fn extract_power(expr: &Expr) -> Option<(Expr, Expr)> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((*left.clone(), *right.clone())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    _ => None,
  }
}

/// True if `expr` contains a super-polynomially growing function (Factorial,
/// Gamma, …) applied to a var-dependent argument. Substituting a large probe
/// value (1e6) into such an expression would materialize an astronomically
/// large number, so the numeric limit heuristics must skip it and rely on the
/// structural divergence analysis instead.
fn contains_explosive_of_var(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      (matches!(
        name.as_str(),
        "Factorial" | "Factorial2" | "Gamma" | "Hyperfactorial" | "BarnesG"
      ) && args.iter().any(|a| !is_constant_wrt(a, var)))
        || args.iter().any(|a| contains_explosive_of_var(a, var))
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_explosive_of_var(left, var)
        || contains_explosive_of_var(right, var)
    }
    Expr::UnaryOp { operand, .. } => contains_explosive_of_var(operand, var),
    Expr::List(items) => {
      items.iter().any(|a| contains_explosive_of_var(a, var))
    }
    _ => false,
  }
}

/// True if `expr` contains a `HarmonicNumber[…]` whose argument depends on
/// `var`. Used both to skip such expressions during cheap probes and to drive
/// the asymptotic rewrite below.
fn contains_harmonic_of_var(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      (name.as_str() == "HarmonicNumber"
        && args.iter().any(|a| !is_constant_wrt(a, var)))
        || args.iter().any(|a| contains_harmonic_of_var(a, var))
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_harmonic_of_var(left, var)
        || contains_harmonic_of_var(right, var)
    }
    Expr::UnaryOp { operand, .. } => contains_harmonic_of_var(operand, var),
    Expr::List(items) => items.iter().any(|a| contains_harmonic_of_var(a, var)),
    _ => false,
  }
}

/// True when the argument `g` of a `HarmonicNumber[g]` tends to +Infinity as
/// `var -> +Infinity` (so its asymptotic expansion is valid). Confirmed with a
/// cheap two-point probe — `g` is a plain expression here (no HarmonicNumber /
/// Factorial of `var`, which are excluded), so probing it is safe and fast.
fn harmonic_arg_tends_to_pos_inf(g: &Expr, var: &str) -> bool {
  if is_constant_wrt(g, var)
    || contains_explosive_of_var(g, var)
    || contains_harmonic_of_var(g, var)
  {
    return false;
  }
  let probe = |v: i128| -> Option<f64> {
    let s = crate::syntax::substitute_variable(g, var, &Expr::Integer(v));
    crate::evaluator::evaluate_expr_to_expr(&s)
      .ok()
      .and_then(|e| crate::functions::math_ast::try_eval_to_f64(&e))
  };
  matches!((probe(1000), probe(1_000_000)), (Some(a), Some(b)) if b > a && b > 1000.0)
}

/// The asymptotic expansion of `HarmonicNumber[g]` for large `g`:
///   Log[g] + EulerGamma + 1/(2 g) - 1/(12 g^2) + 1/(120 g^4).
/// Enough Euler–Maclaurin terms to resolve the common `n`-, `n^2`-scaled
/// limits exactly (matching wolframscript).
fn harmonic_asymptotic(g: &Expr) -> Expr {
  let pow = |e: i128| pow(g.clone(), Expr::Integer(e));
  let rat = |n: i128, d: i128| {
    call("Rational", vec![Expr::Integer(n), Expr::Integer(d)])
  };
  let term = |n: i128, d: i128, p: i128| times(vec![rat(n, d), pow(p)]);
  plus(vec![
    call1("Log", g.clone()),
    id_expr("EulerGamma"),
    term(1, 2, -1),
    term(-1, 12, -2),
    term(1, 120, -4),
  ])
}

/// Replace every `HarmonicNumber[g]` (1-arg, `g -> +Infinity`) in `expr` by its
/// asymptotic expansion so a limit at +Infinity resolves symbolically — and,
/// crucially, so the numeric fallback never substitutes a huge probe into
/// `HarmonicNumber`, whose exact rational value is astronomically expensive to
/// compute (a hang). Returns Some(rewritten) iff a replacement was made.
fn rewrite_harmonic_asymptotic(expr: &Expr, var: &str) -> Option<Expr> {
  match expr {
    Expr::FunctionCall { name, args }
      if name.as_str() == "HarmonicNumber"
        && args.len() == 1
        && harmonic_arg_tends_to_pos_inf(&args[0], var) =>
    {
      Some(harmonic_asymptotic(&args[0]))
    }
    // PolyGamma[0, g] = HarmonicNumber[g - 1] - EulerGamma
    //                 ~ Log[g] - 1/(2 g) - 1/(12 g^2) + 1/(120 g^4).
    Expr::FunctionCall { name, args }
      if name.as_str() == "PolyGamma"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(0))
        && harmonic_arg_tends_to_pos_inf(&args[1], var) =>
    {
      let g = &args[1];
      let term = |n: i128, d: i128, p: i128| {
        times(vec![
          call("Rational", vec![Expr::Integer(n), Expr::Integer(d)]),
          pow(g.clone(), Expr::Integer(p)),
        ])
      };
      Some(plus(vec![
        call1("Log", g.clone()),
        term(-1, 2, -1),
        term(-1, 12, -2),
        term(1, 120, -4),
      ]))
    }
    Expr::FunctionCall { name, args } => {
      let mut changed = false;
      let new_args: Vec<Expr> = args
        .iter()
        .map(|a| match rewrite_harmonic_asymptotic(a, var) {
          Some(n) => {
            changed = true;
            n
          }
          None => a.clone(),
        })
        .collect();
      changed.then(|| Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      })
    }
    Expr::BinaryOp { op, left, right } => {
      let nl = rewrite_harmonic_asymptotic(left, var);
      let nr = rewrite_harmonic_asymptotic(right, var);
      (nl.is_some() || nr.is_some()).then(|| {
        binop(
          *op,
          nl.unwrap_or_else(|| (**left).clone()),
          nr.unwrap_or_else(|| (**right).clone()),
        )
      })
    }
    Expr::UnaryOp { op, operand } => rewrite_harmonic_asymptotic(operand, var)
      .map(|n| Expr::UnaryOp {
        op: *op,
        operand: Box::new(n),
      }),
    Expr::List(items) => {
      let mut changed = false;
      let new: Vec<Expr> = items
        .iter()
        .map(|a| match rewrite_harmonic_asymptotic(a, var) {
          Some(n) => {
            changed = true;
            n
          }
          None => a.clone(),
        })
        .collect();
      changed.then(|| Expr::List(new.into()))
    }
    _ => None,
  }
}

/// The leading asymptotic form of a fast-growing sequence function whose
/// argument `g` tends to +Infinity, accurate to a relative error that
/// vanishes:
///   Factorial[g] ~ Sqrt[2 Pi g] (g/E)^g        (Stirling)
///   Gamma[g]     ~ Sqrt[2 Pi/g] (g/E)^g
///   Fibonacci[g] ~ ((1 + Sqrt[5])/2)^g/Sqrt[5]  (Binet)
///   LucasL[g]    ~ ((1 + Sqrt[5])/2)^g
fn leading_sequence_asymptotic(expr: &Expr, var: &str) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.len() != 1 || !harmonic_arg_tends_to_pos_inf(&args[0], var) {
    return None;
  }
  let g = args[0].clone();
  let half = || call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
  let sqrt = |e: Expr| pow(e, half());
  let two_pi = || times(vec![Expr::Integer(2), const_expr("Pi")]);
  let stirling_power = || {
    pow(
      times(vec![g.clone(), pow(const_expr("E"), Expr::Integer(-1))]),
      g.clone(),
    )
  };
  let golden_power = || {
    pow(
      times(vec![
        half(),
        plus(vec![Expr::Integer(1), sqrt(Expr::Integer(5))]),
      ]),
      g.clone(),
    )
  };
  Some(match name.as_str() {
    "Factorial" => times(vec![
      sqrt(times(vec![two_pi(), g.clone()])),
      stirling_power(),
    ]),
    "Gamma" => times(vec![
      sqrt(times(vec![two_pi(), pow(g.clone(), Expr::Integer(-1))])),
      stirling_power(),
    ]),
    "Fibonacci" => times(vec![
      golden_power(),
      pow(
        Expr::Integer(5),
        call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
      ),
    ]),
    "LucasL" => golden_power(),
    _ => return None,
  })
}

/// Replace the fast-growing sequence functions of
/// `leading_sequence_asymptotic` by their leading forms where only a vanishing
/// relative error is harmless: as factors of a product, and in the base of a
/// power whose exponent stays bounded (`(n!)^(1/n)`), since
/// `(1 + o(1))^e -> 1` then. Inside a sum the dropped terms could dominate,
/// so sums are left alone. Returns Some(rewritten) iff a replacement was made.
fn rewrite_multiplicative_asymptotic(expr: &Expr, var: &str) -> Option<Expr> {
  if let Some(lead) = leading_sequence_asymptotic(expr, var) {
    return Some(lead);
  }
  let power_parts = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    _ => None,
  };
  if let Some((base, exponent)) = power_parts {
    let exponent_bounded = is_constant_wrt(exponent, var) || {
      let l = limit_ast(&[
        exponent.clone(),
        rule_expr(id_expr(var), id_expr("Infinity")),
      ])
      .ok();
      l.is_some_and(|l| {
        is_constant_wrt(&l, var)
          && !matches!(&l, Expr::FunctionCall { name, .. } if name == "Limit")
          && is_finite_value(&l)
      })
    };
    if !exponent_bounded {
      return None;
    }
    return rewrite_multiplicative_asymptotic(base, var)
      .map(|b| pow(b, exponent.clone()));
  }
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut changed = false;
      let new_args: Vec<Expr> = args
        .iter()
        .map(|a| match rewrite_multiplicative_asymptotic(a, var) {
          Some(n) => {
            changed = true;
            n
          }
          None => a.clone(),
        })
        .collect();
      changed.then(|| times(new_args))
    }
    _ => None,
  }
}

/// Check if an expression approaches 1 when var -> Infinity
fn eval_at_infinity_is_one(expr: &Expr, var: &str) -> bool {
  if contains_explosive_of_var(expr, var) {
    return false;
  }
  // Substitute a large value and check if close to 1
  let subst =
    crate::syntax::substitute_variable(expr, var, &Expr::Integer(1_000_000));
  if let Ok(val) = crate::evaluator::evaluate_expr_to_expr(&subst)
    && let Some(f) = crate::functions::math_ast::try_eval_to_f64(&val)
  {
    return (f - 1.0).abs() < 0.01;
  }
  // Symbolic fallback for a base with free parameters (e.g. 1 + a/n): with
  // var -> Infinity the var-dependent terms vanish and the base is exactly 1.
  let subst_inf =
    crate::syntax::substitute_variable(expr, var, &id_expr("Infinity"));
  matches!(
    crate::evaluator::evaluate_expr_to_expr(&subst_inf),
    Ok(Expr::Integer(1))
  )
}

/// Check if an expression diverges to infinity when var -> Infinity
fn eval_at_infinity_diverges(expr: &Expr, var: &str) -> Option<bool> {
  if contains_explosive_of_var(expr, var) {
    return None;
  }
  let subst =
    crate::syntax::substitute_variable(expr, var, &Expr::Integer(1_000_000));
  if let Ok(val) = crate::evaluator::evaluate_expr_to_expr(&subst)
    && let Some(f) = crate::functions::math_ast::try_eval_to_f64(&val)
  {
    if f > 1e5 {
      return Some(true); // positive infinity
    }
    if f < -1e5 {
      return Some(false); // negative infinity (returns Some(false) for sign)
    }
  }
  None
}

/// Classify a sum of `c_i * trig[poly_i(var)]` summands as
/// `Interval[{-bound, bound}]` (if any two arguments have different
/// polynomial degrees in `var`) or `Indeterminate` (same polynomial
/// degree everywhere). Returns `None` if any summand isn't of that
/// shape — the caller should fall back to its other heuristics.
fn limit_bounded_oscillating_sum(expr: &Expr, var_name: &str) -> Option<Expr> {
  // Collect additive terms.
  let terms: Vec<Expr> = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let mut v =
        crate::functions::polynomial_ast::collect_additive_terms(left);
      v.extend(crate::functions::polynomial_ast::collect_additive_terms(
        right,
      ));
      v
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut v = Vec::new();
      for a in args {
        v.extend(crate::functions::polynomial_ast::collect_additive_terms(a));
      }
      v
    }
    _ => return None,
  };
  // At least two terms needed.
  if terms.len() < 2 {
    return None;
  }

  // For each term, extract (|coefficient|, argument-degree).
  // Sin/Cos accepts arbitrary polynomial in `var_name`. A trig argument
  // that doesn't depend on `var_name` is treated as constant (term
  // doesn't oscillate) and disqualifies the heuristic.
  let mut coeffs_abs: Vec<i128> = Vec::with_capacity(terms.len());
  let mut degrees: Vec<i128> = Vec::with_capacity(terms.len());
  for t in &terms {
    let (coeff_expr, body) = split_constant_factor(t, var_name)?;
    let trig_arg = match &body {
      Expr::FunctionCall { name, args }
        if (name == "Sin" || name == "Cos") && args.len() == 1 =>
      {
        &args[0]
      }
      _ => return None,
    };
    if !contains_var(trig_arg, var_name) {
      return None;
    }
    let deg =
      crate::functions::polynomial_ast::max_power_int(trig_arg, var_name)?;
    let abs_coeff = expr_to_abs_int(&coeff_expr)?;
    coeffs_abs.push(abs_coeff);
    degrees.push(deg);
  }

  // All same degree → Indeterminate. Otherwise → Interval[{-bound, bound}].
  let all_same_degree = degrees.windows(2).all(|w| w[0] == w[1]);
  if all_same_degree {
    return Some(id_expr("Indeterminate"));
  }
  let bound: i128 = coeffs_abs.iter().sum();
  Some(call1(
    "Interval",
    Expr::List(vec![Expr::Integer(-bound), Expr::Integer(bound)].into()),
  ))
}

/// Split an additive term `t` into `(coefficient, body)` where the
/// coefficient is the product of factors free of `var_name` and `body`
/// is the unique remaining factor. Returns None if there isn't exactly
/// one var-dependent factor.
fn split_constant_factor(t: &Expr, var_name: &str) -> Option<(Expr, Expr)> {
  // Pull out a leading unary minus.
  let (sign, inner) = match t {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => (-1i128, &**operand),
    _ => (1i128, t),
  };
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(inner);
  let (const_factors, var_factors): (Vec<Expr>, Vec<Expr>) = factors
    .into_iter()
    .partition(|f| !contains_var(f, var_name));
  if var_factors.len() != 1 {
    return None;
  }
  let coeff = if const_factors.is_empty() {
    Expr::Integer(sign)
  } else {
    let product = if const_factors.len() == 1 {
      const_factors.into_iter().next().unwrap()
    } else {
      times(const_factors)
    };
    if sign == -1 {
      times2(Expr::Integer(-1), product)
    } else {
      product
    }
  };
  Some((coeff, var_factors.into_iter().next().unwrap()))
}

/// Try to evaluate an Expr to its absolute integer value. Used by the
/// bounded-oscillating-sum heuristic where coefficients must be
/// integer-typed to compose a clean Interval bound.
fn expr_to_abs_int(expr: &Expr) -> Option<i128> {
  let evaluated = crate::evaluator::evaluate_expr_to_expr(expr)
    .unwrap_or_else(|_| expr.clone());
  if let Expr::Integer(n) = evaluated {
    return Some(n.unsigned_abs() as i128);
  }
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = &evaluated
    && let Expr::Integer(n) = **operand
  {
    return Some(n.unsigned_abs() as i128);
  }
  None
}

/// Cheap test: does `expr` mention `var_name` anywhere?
fn contains_var(expr: &Expr, var_name: &str) -> bool {
  !is_constant_wrt(expr, var_name)
}

use crate::functions::math_ast::expr_contains_head;

/// Whether `expr` is a finite real number literal (integer, rational, or real).
fn is_finite_real_number(expr: &Expr) -> bool {
  matches!(expr, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "Rational")
}

/// Structurally determine whether `expr` diverges to +Infinity (`Some(1)`) or
/// -Infinity (`Some(-1)`) as `var -> point`. Only the `point == +Infinity`
/// direction is handled; whenever the growth cannot be classified this returns
/// `None` so the caller falls back to the numeric heuristic. This catches the
/// slowly-growing monotonic forms (Log[x], Sqrt[x], x^(1/3), Log[Log[x]], …)
/// that never reach the numeric `|f| > 1e5` divergence threshold.
fn diverges_to_infinity(expr: &Expr, var: &str, point: &Expr) -> Option<i32> {
  if !is_infinity(point) {
    return None;
  }
  diverges_pos_infinity(expr, var)
}

fn diverges_pos_infinity(expr: &Expr, var: &str) -> Option<i32> {
  // The variable itself diverges to +Infinity.
  if let Expr::Identifier(name) = expr {
    return if name == var { Some(1) } else { None };
  }
  // Anything free of `var` stays finite.
  if is_constant_wrt(expr, var) {
    return None;
  }

  // -f
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = expr
  {
    return diverges_pos_infinity(operand, var).map(|s| -s);
  }

  // a - b  ==  a + (-b)
  if let Expr::BinaryOp {
    op: BinaryOperator::Minus,
    left,
    right,
  } = expr
  {
    let plus = plus(vec![(**left).clone(), neg1(*right.clone())]);
    return diverges_pos_infinity(&plus, var);
  }

  // Sqrt[g] and Log[g] (single argument): diverge iff their argument does.
  if let Expr::FunctionCall { name, args } = expr
    && args.len() == 1
    && (name == "Sqrt" || name == "Log")
  {
    return (diverges_pos_infinity(&args[0], var) == Some(1)).then_some(1);
  }

  // n!, n!!, Gamma[n] diverge to +Infinity when their argument does. (This
  // also lets the Log[g] case above resolve Log[n!] -> Infinity.)
  if let Expr::FunctionCall { name, args } = expr
    && args.len() == 1
    && (name == "Factorial" || name == "Factorial2" || name == "Gamma")
  {
    return (diverges_pos_infinity(&args[0], var) == Some(1)).then_some(1);
  }

  // base ^ exp, with a positive constant exponent.
  if let Some((base, exp)) = extract_power(expr)
    && is_constant_wrt(&exp, var)
    && let Some(ev) = crate::functions::math_ast::try_eval_to_f64(&exp)
    && ev > 0.0
  {
    return match diverges_pos_infinity(&base, var)? {
      1 => Some(1), // (+Infinity)^positive -> +Infinity
      -1 => match &exp {
        // (-Infinity)^k: sign by parity, only safe for integer powers.
        Expr::Integer(k) => Some(if k % 2 == 0 { 1 } else { -1 }),
        _ => None,
      },
      _ => None,
    };
  }

  // A product of powers of `var` and logarithms with positive net polynomial
  // order diverges (e.g. x/Log[x]); the sign is that of the expression at a
  // large argument. (net_poly_order returns None for Sin/E^x/… so those aren't
  // misclassified here.)
  if let Some(order) = net_poly_order(expr, var)
    && order > 0.0
    && let Some(v) = eval_at_large_n(expr, var, 1_000_000)
    && v != 0.0
  {
    return Some(if v > 0.0 { 1 } else { -1 });
  }

  // Product / sum of factors.
  times_divergence(expr, var).or_else(|| plus_divergence(expr, var))
}

/// Sign of divergence of a product, or `None` if it doesn't diverge / can't be
/// classified. A zero or non-divergent variable factor disqualifies it.
fn times_divergence(expr: &Expr, var: &str) -> Option<i32> {
  let factors: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![(**left).clone(), (**right).clone()],
    _ => return None,
  };
  let mut total = 1i32;
  let mut saw_divergent = false;
  for f in &factors {
    if is_constant_wrt(f, var) {
      let v = crate::functions::math_ast::try_eval_to_f64(f)?;
      if v == 0.0 {
        return None;
      }
      if v < 0.0 {
        total = -total;
      }
    } else {
      total *= diverges_pos_infinity(f, var)?;
      saw_divergent = true;
    }
  }
  saw_divergent.then_some(total)
}

/// Sign of divergence of a sum. Finite (constant) terms are ignored; a
/// non-constant term that doesn't itself diverge makes the sum unclassifiable,
/// and a mix of +Infinity and -Infinity terms is left indeterminate.
fn plus_divergence(expr: &Expr, var: &str) -> Option<i32> {
  let terms: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![(**left).clone(), (**right).clone()],
    _ => return None,
  };
  let mut has_pos = false;
  let mut has_neg = false;
  for t in &terms {
    if is_constant_wrt(t, var) {
      continue; // finite contribution
    }
    match diverges_pos_infinity(t, var) {
      Some(1) => has_pos = true,
      Some(-1) => has_neg = true,
      _ => return None, // bounded/oscillating/unknown term: bail
    }
  }
  match (has_pos, has_neg) {
    (true, false) => Some(1),
    (false, true) => Some(-1),
    _ => None, // no divergent term, or indeterminate Infinity - Infinity
  }
}

/// Structurally determine whether `expr` decays to 0 as `var -> +Infinity`.
/// Recognizes a negative constant power of a diverging base (1/Log[x],
/// 1/Sqrt[x], Log[x]^(-2), x^(-1/3)) and products of such with finite
/// factors (2/Log[x]). Returns false whenever it can't prove decay, so the
/// numeric path still gets a chance.
/// Net polynomial order of `var` in a product of powers of `var`, `Sqrt`s and
/// logarithms (logs count as order 0, since they grow slower than any positive
/// power). Returns `None` for any other var-dependent factor (Sin, E^x, …) so
/// such expressions aren't misclassified. Used to prove decay for mixed
/// log/power products like `Log[x]/Sqrt[x]` (order -1/2 -> 0).
fn net_poly_order(expr: &Expr, var: &str) -> Option<f64> {
  if is_constant_wrt(expr, var) {
    return Some(0.0);
  }
  match expr {
    Expr::Identifier(v) if v == var => Some(1.0),
    // Sqrt[g] has half the order of g.
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some(net_poly_order(&args[0], var)? / 2.0)
    }
    // Any (real) power of a diverging logarithm is sub-polynomial: order 0.
    Expr::FunctionCall { name, args }
      if name == "Log"
        && args.len() == 1
        && diverges_pos_infinity(&args[0], var) == Some(1) =>
    {
      Some(0.0)
    }
    // Times: orders add.
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut total = 0.0;
      for a in args {
        total += net_poly_order(a, var)?;
      }
      Some(total)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => Some(net_poly_order(left, var)? + net_poly_order(right, var)?),
    _ => {
      // base^exp with a constant exponent scales the base's order; this also
      // covers Log[g]^q (base order 0 -> 0) and x^p.
      if let Some((base, exp)) = extract_power(expr)
        && is_constant_wrt(&exp, var)
        && let Some(ev) = crate::functions::math_ast::try_eval_to_f64(&exp)
      {
        return Some(net_poly_order(&base, var)? * ev);
      }
      None
    }
  }
}

/// The leading asymptotic behavior of `expr` as the pair `(order, coeff)`
/// meaning `expr ~ coeff * var^order` — at `var -> +Infinity` when `at_zero`
/// is false, and at `var -> 0` when it is true. The only difference is which
/// end of a sum wins: the largest exponent dominates at infinity, the
/// smallest one at zero.
///
/// Only expressions built from finite numeric constants, `var`, `+`, `-`, `*`,
/// `/`, `Sqrt`, and powers with constant real exponents qualify — everything
/// else (logarithms, exponentials, trig, symbolic parameters or exponents)
/// returns `None` and is left to the other limit paths. A sum whose
/// highest-order terms cancel also returns `None`, since its true leading
/// order is then something this analysis cannot see (`Sqrt[x^2 + x] - x`).
///
/// The literal zero has order `-Infinity`, which makes it absorb correctly in
/// sums and still classify as a zero limit.
fn leading_power_behavior(
  expr: &Expr,
  var: &str,
  at_zero: bool,
) -> Option<(f64, Expr)> {
  const ORDER_EPS: f64 = 1e-9;
  // The order a vanishing term is given so that it never wins its sum.
  let neutral = if at_zero {
    f64::INFINITY
  } else {
    f64::NEG_INFINITY
  };

  // Combine two factors: orders add, coefficients multiply.
  let combine = |a: (f64, Expr), b: (f64, Expr)| -> Option<(f64, Expr)> {
    let coeff =
      crate::evaluator::evaluate_expr_to_expr(&times2(a.1, b.1)).ok()?;
    Some((a.0 + b.0, coeff))
  };

  // A constant contributes order 0; zero is the additive identity of the
  // whole analysis. A symbolic constant (`a` in `(a x + 1)/(x + 1)`) is kept
  // as-is — its value is only ever needed for a sign, and the callers that
  // need one check for it.
  if is_constant_wrt(expr, var) {
    match crate::functions::math_ast::try_eval_to_f64(expr) {
      Some(value) if !value.is_finite() => return None,
      Some(0.0) => return Some((neutral, Expr::Integer(0))),
      _ => return Some((0.0, expr.clone())),
    }
  }

  match expr {
    Expr::Identifier(name) if name == var => Some((1.0, Expr::Integer(1))),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (order, coeff) = leading_power_behavior(operand, var, at_zero)?;
      combine((order, coeff), (0.0, Expr::Integer(-1)))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => combine(
      leading_power_behavior(left, var, at_zero)?,
      leading_power_behavior(right, var, at_zero)?,
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let (no, nc) = leading_power_behavior(left, var, at_zero)?;
      let (do_, dc) = leading_power_behavior(right, var, at_zero)?;
      // A vanishing denominator is not a power-sum limit.
      if do_ == neutral {
        return None;
      }
      let coeff =
        crate::evaluator::evaluate_expr_to_expr(&div2(nc, dc)).ok()?;
      Some((no - do_, coeff))
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut acc = (0.0, Expr::Integer(1));
      for a in args {
        acc = combine(acc, leading_power_behavior(a, var, at_zero)?)?;
      }
      Some(acc)
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      leading_power_of(&args[0], 0.5, &Expr::Integer(1), var, at_zero)
    }
    // Sums: the highest-order terms decide, and their coefficients add.
    Expr::FunctionCall { name, args } if name == "Plus" => leading_of_sum(
      &args.iter().cloned().collect::<Vec<_>>(),
      var,
      at_zero,
      ORDER_EPS,
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => leading_of_sum(
      &[(**left).clone(), (**right).clone()],
      var,
      at_zero,
      ORDER_EPS,
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => leading_of_sum(
      &[(**left).clone(), neg1(*right.clone())],
      var,
      at_zero,
      ORDER_EPS,
    ),
    _ => {
      let (base, exponent) = extract_power(expr)?;
      if !is_constant_wrt(&exponent, var) {
        return None;
      }
      let p = crate::functions::math_ast::try_eval_to_f64(&exponent)?;
      if !p.is_finite() {
        return None;
      }
      leading_power_of(&base, p, &exponent, var, at_zero)
    }
  }
}

/// `base^p` where `p` is the numeric value of `exponent`. Split out so `Sqrt`
/// and `Power` share the sign handling: a non-integer power of a negative
/// leading coefficient is not real, so those are declined.
fn leading_power_of(
  base: &Expr,
  p: f64,
  exponent: &Expr,
  var: &str,
  at_zero: bool,
) -> Option<(f64, Expr)> {
  let (order, coeff) = leading_power_behavior(base, var, at_zero)?;
  if order.is_infinite() {
    return None;
  }
  // A non-integer power needs a non-negative leading coefficient to stay real,
  // so a symbolic one (whose sign is unknown) is declined there.
  if p.fract() != 0.0 {
    match crate::functions::math_ast::try_eval_to_f64(&coeff) {
      Some(c) if c >= 0.0 => {}
      _ => return None,
    }
  }
  let new_coeff =
    crate::evaluator::evaluate_expr_to_expr(&pow2(coeff, exponent.clone()))
      .ok()?;
  Some((order * p, new_coeff))
}

fn leading_of_sum(
  terms: &[Expr],
  var: &str,
  at_zero: bool,
  order_eps: f64,
) -> Option<(f64, Expr)> {
  let behaviors: Vec<(f64, Expr)> = terms
    .iter()
    .map(|t| leading_power_behavior(t, var, at_zero))
    .collect::<Option<Vec<_>>>()?;
  let neutral = if at_zero {
    f64::INFINITY
  } else {
    f64::NEG_INFINITY
  };
  let top = behaviors
    .iter()
    .map(|(o, _)| *o)
    .fold(neutral, if at_zero { f64::min } else { f64::max });
  if top == neutral {
    return Some((neutral, Expr::Integer(0)));
  }
  let leading: Vec<Expr> = behaviors
    .into_iter()
    .filter(|(o, _)| (top - *o).abs() <= order_eps)
    .map(|(_, c)| c)
    .collect();
  let sum = if leading.len() == 1 {
    leading.into_iter().next()?
  } else {
    plus(leading)
  };
  let coeff = crate::evaluator::evaluate_expr_to_expr(&sum).ok()?;
  // Cancellation among the leading terms hides the real leading order. A
  // symbolic sum that did not fold to zero is taken to be nonzero.
  let canceled = matches!(&coeff, Expr::Integer(0))
    || crate::functions::math_ast::try_eval_to_f64(&coeff) == Some(0.0);
  if canceled {
    return None;
  }
  Some((top, coeff))
}

fn tends_to_zero(expr: &Expr, var: &str) -> bool {
  // A negative constant power of a base that diverges to +/-Infinity.
  if let Some((base, exp)) = extract_power(expr)
    && is_constant_wrt(&exp, var)
    && let Some(ev) = crate::functions::math_ast::try_eval_to_f64(&exp)
    && ev < 0.0
    && diverges_pos_infinity(&base, var).is_some()
  {
    return true;
  }
  // A product of powers of `var` and logarithms whose net polynomial order is
  // negative decays to 0 (e.g. Log[x]/Sqrt[x], Log[x]^5/x). The power of `var`
  // dominates any logarithmic factor.
  if let Some(order) = net_poly_order(expr, var)
    && order < 0.0
  {
    return true;
  }
  // A product whose factors are all finite constants or decaying, with at
  // least one decaying factor (e.g. 2/Log[x]). A diverging factor (x/Log[x])
  // disqualifies it.
  let factors: Option<Vec<Expr>> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => Some(args.to_vec()),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => Some(vec![(**left).clone(), (**right).clone()]),
    _ => None,
  };
  if let Some(factors) = factors {
    let mut saw_zero = false;
    for f in &factors {
      if is_constant_wrt(f, var) {
        continue; // finite factor
      }
      if tends_to_zero(f, var) {
        saw_zero = true;
      } else {
        return false; // diverging or unclassifiable factor
      }
    }
    return saw_zero;
  }
  false
}

/// Detect decay-to-a-finite-value limits at +Infinity that the numeric path
/// misses for slowly-decaying terms: a pure 1/g(x) -> 0, or a sum whose only
/// var-dependent terms decay to 0 (1 + 1/Log[x] -> 1, 5 - 3/Sqrt[x] -> 5).
fn limit_decay_at_infinity(
  expr: &Expr,
  var: &str,
  point: &Expr,
) -> Option<Expr> {
  if !is_infinity(point) {
    return None;
  }
  if tends_to_zero(expr, var) {
    return Some(Expr::Integer(0));
  }
  // Sum: every var-dependent term must decay to 0; the limit is then the sum
  // of the constant terms.
  let terms: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![(**left).clone(), (**right).clone()],
    _ => return None,
  };
  let mut constant_terms: Vec<Expr> = Vec::new();
  let mut saw_decaying = false;
  for t in &terms {
    if is_constant_wrt(t, var) {
      constant_terms.push(t.clone());
    } else if tends_to_zero(t, var) {
      saw_decaying = true;
    } else {
      return None; // a term that neither stays constant nor decays
    }
  }
  if !saw_decaying {
    return None;
  }
  let sum = match constant_terms.len() {
    0 => Expr::Integer(0),
    1 => constant_terms.into_iter().next().unwrap(),
    _ => plus(constant_terms),
  };
  crate::evaluator::evaluate_expr_to_expr(&sum).ok()
}

/// The radicand of `Sqrt[P]` / `Power[P, 1/2]`, or `mag^2` for a polynomial
/// `mag` (so a polynomial term `p` counts as `Sqrt[p^2]` in a difference).
fn sqrt_radicand(mag: &Expr, _var: &str) -> Option<Expr> {
  if let Expr::FunctionCall { name, args } = mag
    && name == "Sqrt"
    && args.len() == 1
  {
    return Some(args[0].clone());
  }
  if let Some((base, exp)) = extract_power(mag)
    && matches!(
      &exp,
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2
          && matches!((&args[0], &args[1]), (Expr::Integer(1), Expr::Integer(2)))
    )
  {
    return Some(base);
  }
  // Treat the term as Sqrt[mag^2]; coefflist later rejects non-polynomials.
  let sq = pow2(mag.clone(), Expr::Integer(2));
  crate::evaluator::evaluate_function_call_ast("Expand", &[sq]).ok()
}

/// CoefficientList[P, var] as a vector of exact coefficient expressions
/// (ascending degree), or None if `P` isn't a polynomial in `var`.
fn poly_coefflist(p: &Expr, var: &str) -> Option<Vec<Expr>> {
  if !crate::functions::polynomial_ast::is_polynomial(p, var) {
    return None;
  }
  let cl = call("CoefficientList", vec![p.clone(), id_expr(var)]);
  let evaled = crate::evaluator::evaluate_expr_to_expr(&cl).ok()?;
  match &evaled {
    Expr::List(items) => Some(items.iter().cloned().collect()),
    _ => None,
  }
}

/// Limit at +Infinity of a two-term difference `Sqrt[A] - Sqrt[B]` (a
/// polynomial term `p` counting as `Sqrt[p^2]`), via the leading-coefficient
/// asymptotics. For radicands of equal degree `d` and equal leading
/// coefficient `c`, `Sqrt[A] - Sqrt[B] ~ (a1 - b1)/(2 Sqrt[c]) * x^(d/2 - 1)`,
/// where `a1`, `b1` are the next coefficients: 0 for `d < 2`, the finite
/// constant for `d == 2`. Other shapes return None.
fn limit_sqrt_difference(expr: &Expr, var: &str, point: &Expr) -> Option<Expr> {
  if !is_infinity(point) {
    return None;
  }
  let terms: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().cloned().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![(**left).clone(), (**right).clone()],
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => vec![(**left).clone(), neg((**right).clone())],
    _ => return None,
  };
  if terms.len() != 2 {
    return None;
  }
  // Classify each term: sign from a numeric probe, radicand of its magnitude.
  let mut pos_rad: Option<Expr> = None;
  let mut neg_rad: Option<Expr> = None;
  for t in &terms {
    let probe = eval_at_large_n(t, var, 1_000_000)?;
    if probe == 0.0 {
      return None;
    }
    let mag = if probe > 0.0 {
      t.clone()
    } else {
      simplify(neg(t.clone()))
    };
    let radicand = sqrt_radicand(&mag, var)?;
    if probe > 0.0 {
      if pos_rad.is_some() {
        return None;
      }
      pos_rad = Some(radicand);
    } else {
      if neg_rad.is_some() {
        return None;
      }
      neg_rad = Some(radicand);
    }
  }
  let (a, b) = (pos_rad?, neg_rad?);
  let ca = poly_coefflist(&a, var)?;
  let cb = poly_coefflist(&b, var)?;
  let d = ca.len().checked_sub(1)?;
  // Both radicands must be genuine polynomials of equal degree (>= 1) with the
  // same positive leading coefficient — otherwise the difference diverges.
  if d == 0 || cb.len().checked_sub(1)? != d || !expr_str_eq(&ca[d], &cb[d]) {
    return None;
  }
  if !matches!(
    crate::functions::math_ast::try_eval_to_f64(&ca[d]),
    Some(c) if c > 0.0
  ) {
    return None;
  }
  if d < 2 {
    // x^(d/2 - 1) -> 0 (d == 1).
    return Some(Expr::Integer(0));
  }
  if d == 2 {
    // (a1 - b1) / (2 Sqrt[c]).
    let result = div2(
      minus2(ca[d - 1].clone(), cb[d - 1].clone()),
      times(vec![Expr::Integer(2), call1("Sqrt", ca[d].clone())]),
    );
    return crate::evaluator::evaluate_expr_to_expr(&result).ok();
  }
  None
}

/// `Some((c, s, f))` when `term` is `c s Log[f]` with a numeric `c`, a
/// cofactor `s` free of logarithms of `var`, and an `f` that depends on
/// `var`.
fn scaled_log_of_var(term: &Expr, var: &str) -> Option<(Expr, Expr, Expr)> {
  let log_arg = |e: &Expr| match e {
    Expr::FunctionCall { name, args }
      if name == "Log"
        && args.len() == 1
        && !is_constant_wrt(&args[0], var) =>
    {
      Some(args[0].clone())
    }
    _ => None,
  };
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(term);
  let mut numeric = Vec::new();
  let mut cofactor = Vec::new();
  let mut arg = None;
  for factor in factors {
    if let Some(f) = log_arg(&factor) {
      if arg.is_some() {
        return None;
      }
      arg = Some(f);
    } else if crate::functions::predicate_ast::is_numeric_q(&factor)
      && crate::functions::math_ast::try_eval_to_f64(&factor).is_some()
    {
      numeric.push(factor);
    } else {
      cofactor.push(factor);
    }
  }
  let arg = arg?;
  if cofactor.iter().any(|c| expr_contains_head(c, "Log")) {
    return None;
  }
  let product = |v: Vec<Expr>| match v.len() {
    0 => Expr::Integer(1),
    1 => v.into_iter().next().unwrap(),
    _ => times(v),
  };
  Some((product(numeric), product(cofactor), arg))
}

/// Limits at Infinity assembled from the limits of the parts:
///  * `Log[f]` is `Log[L]` for a positive finite `L = Limit[f]`, and
///    `Infinity` when `f` diverges to `Infinity`;
///  * a sum `c1 Log[f1] + c2 Log[f2] + ...` of logarithms whose arguments
///    grow positive combines into `Log[f1^c1 f2^c2 ...]`, turning an
///    `Infinity - Infinity` into the logarithm of a ratio;
///  * a sum or product is the sum or product of the limits of its terms
///    when every one of them resolves and the combination is determinate.
fn limit_at_infinity_by_parts(
  expr: &Expr,
  var_name: &str,
  point: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // The parts recurse into limit_at_infinity, and the logarithmic product
  // rule rewrites a product into a sum of products, so bound the nesting.
  thread_local! {
    static BY_PARTS_DEPTH: std::cell::Cell<u32> =
      const { std::cell::Cell::new(0) };
  }
  struct DepthGuard;
  impl Drop for DepthGuard {
    fn drop(&mut self) {
      BY_PARTS_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
  }
  if BY_PARTS_DEPTH.with(std::cell::Cell::get) >= 6 {
    return Ok(None);
  }
  BY_PARTS_DEPTH.with(|d| d.set(d.get() + 1));
  let _guard = DepthGuard;

  let resolved = |r: &Expr| {
    !matches!(r, Expr::FunctionCall { name, .. } if name == "Limit")
      && is_constant_wrt(r, var_name)
  };
  let determinate =
    |r: &Expr| is_finite_value(r) || is_infinity(r) || is_negative_infinity(r);
  let sub_limit = |e: &Expr| limit_at_infinity(e, var_name, point);
  // Combining the part limits may meet `Infinity - Infinity`; that
  // candidate is discarded, and so are its messages.
  let quiet_eval = |e: &Expr| {
    let saved = crate::snapshot_warnings();
    crate::push_quiet();
    let r = crate::evaluator::evaluate_expr_to_expr(e);
    crate::pop_quiet();
    crate::restore_warnings(saved);
    r
  };
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Log" && args.len() == 1 && is_infinity(point) =>
    {
      let inner = sub_limit(&args[0])?;
      if is_infinity(&inner) {
        return Ok(Some(id_expr("Infinity")));
      }
      if resolved(&inner)
        && is_finite_value(&inner)
        && crate::functions::math_ast::try_eval_to_f64(&inner)
          .is_some_and(|v| v > 0.0)
      {
        return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&call1(
          "Log", inner,
        ))?));
      }
      Ok(None)
    }
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      if is_infinity(point) {
        // Logarithms sharing a cofactor `s` (up to a number) are grouped:
        // `x Log[1 + x] - x Log[x]` is `x Log[(1 + x)/x]`.
        let mut groups: Vec<(Expr, Vec<(Expr, Expr)>)> = Vec::new();
        let mut rest = Vec::new();
        for term in args {
          match scaled_log_of_var(term, var_name) {
            Some((c, s, f)) => {
              let key = expr_to_string(&s);
              match groups.iter_mut().find(|(g, _)| expr_to_string(g) == key) {
                Some((_, members)) => members.push((c, f)),
                None => groups.push((s, vec![(c, f)])),
              }
            }
            None => rest.push(term.clone()),
          }
        }
        let mut logs = Vec::new();
        for (s, members) in groups {
          if members.len() >= 2 {
            logs.push((s, members));
          } else {
            let (c, f) = members.into_iter().next().unwrap();
            rest.push(times(vec![c, s, call1("Log", f)]));
          }
        }
        // Combining is only valid where every argument is eventually
        // positive, which an argument diverging to Infinity or tending to a
        // positive limit guarantees.
        let eventually_positive = |f: &Expr| -> Result<bool, InterpreterError> {
          let l = sub_limit(f)?;
          Ok(
            is_infinity(&l)
              || (resolved(&l)
                && crate::functions::math_ast::try_eval_to_f64(&l)
                  .is_some_and(|v| v > 0.0)),
          )
        };
        if !logs.is_empty() {
          let mut all_positive = true;
          'check: for (_, members) in &logs {
            for (_, f) in members {
              if !eventually_positive(f)? {
                all_positive = false;
                break 'check;
              }
            }
          }
          if all_positive {
            for (s, members) in logs {
              let product = times(
                members
                  .into_iter()
                  .map(|(c, f)| pow2(f, c))
                  .collect::<Vec<_>>(),
              );
              let ratio = crate::evaluator::evaluate_expr_to_expr(&call(
                "Together",
                vec![product],
              ))?;
              rest.push(times(vec![s, call1("Log", ratio)]));
            }
            let combined =
              crate::evaluator::evaluate_expr_to_expr(&plus(rest))?;
            let result = sub_limit(&combined)?;
            if resolved(&result) {
              return Ok(Some(result));
            }
            return Ok(None);
          }
        }
      }
      let mut limits = Vec::with_capacity(args.len());
      for term in args {
        let l = sub_limit(term)?;
        if !resolved(&l) || !determinate(&l) {
          return Ok(None);
        }
        limits.push(l);
      }
      let sum = quiet_eval(&plus(limits));
      Ok(sum.ok().filter(|s| resolved(s) && determinate(s)))
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      let mut limits = Vec::with_capacity(args.len());
      for factor in args {
        let l = sub_limit(factor)?;
        if !resolved(&l) || !determinate(&l) {
          limits.clear();
          break;
        }
        limits.push(l);
      }
      if !limits.is_empty() {
        let product = quiet_eval(&times(limits));
        if let Ok(p) = product
          && resolved(&p)
          && determinate(&p)
        {
          return Ok(Some(p));
        }
      }
      if is_infinity(point) {
        return limit_of_positive_product_via_log(args, var_name, point);
      }
      Ok(None)
    }
    _ => Ok(None),
  }
}

/// A product of powers `b1^e1 b2^e2 ...` whose bases are eventually positive
/// is `E^(e1 Log[b1] + e2 Log[b2] + ...)`, which turns a race between
/// exponential and power growth (`n^(n + 1/2) E^-n`, a Stirling form) into
/// a sum. Its limit at Infinity is Infinity, 0 or `E^L` as the exponent
/// sum diverges up, down or tends to `L`.
fn limit_of_positive_product_via_log(
  factors: &[Expr],
  var_name: &str,
  point: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let mut terms = Vec::with_capacity(factors.len());
  for factor in factors {
    let (base, exponent) = match factor {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (args[0].clone(), args[1].clone())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => ((**left).clone(), (**right).clone()),
      other => (other.clone(), Expr::Integer(1)),
    };
    let positive = if is_constant_wrt(&base, var_name) {
      crate::functions::math_ast::try_eval_to_f64(&base)
        .is_some_and(|v| v > 0.0)
    } else {
      let l = limit_at_infinity(&base, var_name, point)?;
      is_infinity(&l)
        || (is_constant_wrt(&l, var_name)
          && crate::functions::math_ast::try_eval_to_f64(&l)
            .is_some_and(|v| v > 0.0))
    };
    if !positive {
      return Ok(None);
    }
    // Integer and rational bases are split into primes so that powers of
    // different integers with a common prime cancel (2^(2 n)/4^n).
    let prime_log = |n: i128, sign: i128, out: &mut Vec<Expr>| {
      let mut n = n;
      let mut p = 2i128;
      while p * p <= n {
        let mut k = 0;
        while n % p == 0 {
          n /= p;
          k += 1;
        }
        if k > 0 {
          out.push(times(vec![
            Expr::Integer(sign * k),
            call1("Log", Expr::Integer(p)),
          ]));
        }
        p += 1;
      }
      if n > 1 {
        out.push(times(vec![
          Expr::Integer(sign),
          call1("Log", Expr::Integer(n)),
        ]));
      }
    };
    let log = match &base {
      Expr::Identifier(e) | Expr::Constant(e) if e == "E" => Expr::Integer(1),
      Expr::Integer(n) if *n > 1 && *n < 1_000_000_000_000 => {
        let mut parts = Vec::new();
        prime_log(*n, 1, &mut parts);
        plus(parts)
      }
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && matches!(
            (&args[0], &args[1]),
            (Expr::Integer(p), Expr::Integer(q))
              if *p > 0 && *p < 1_000_000_000_000 && *q < 1_000_000_000_000
          ) =>
      {
        let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) else {
          unreachable!()
        };
        let mut parts = Vec::new();
        prime_log(*p, 1, &mut parts);
        prime_log(*q, -1, &mut parts);
        plus(parts)
      }
      _ => call1("Log", base),
    };
    terms.push(times(vec![exponent, log]));
  }
  let exponent_sum = crate::evaluator::evaluate_expr_to_expr(&call(
    "Expand",
    vec![plus(terms)],
  ))?;
  let l = limit_at_infinity(&exponent_sum, var_name, point)?;
  if is_infinity(&l) {
    return Ok(Some(id_expr("Infinity")));
  }
  if is_negative_infinity(&l) {
    return Ok(Some(Expr::Integer(0)));
  }
  if is_constant_wrt(&l, var_name)
    && !matches!(&l, Expr::FunctionCall { name, .. } if name == "Limit")
    && is_finite_value(&l)
  {
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&pow2(
      const_expr("E"),
      l,
    ))?));
  }
  Ok(None)
}

/// Handle limits at infinity.
/// Strategies:
/// 1. If expr is constant wrt var, return it directly
/// 2. Direct substitution heuristic (evaluate at large n) to classify the limit
/// 3. For f^g where f->1, g->inf: Limit = E^(Limit[g*(f-1)])
/// 4. For expressions going to 0 or a constant: detect via structure
fn limit_at_infinity(
  expr: &Expr,
  var_name: &str,
  point: &Expr,
) -> Result<Expr, InterpreterError> {
  // If the expression is constant wrt the variable, return it
  if is_constant_wrt(expr, var_name) {
    return crate::evaluator::evaluate_expr_to_expr(expr);
  }

  // Exact leading-order analysis for generalized power sums. The numeric
  // fallback below needs the expression to be within 1e-4 of its limit at
  // x = 10^7, which a slowly-approaching term never manages: `x/(x + Sqrt[x])`
  // is still 3e-4 away there, and `x/(x + x^(2/3))` is 5e-3 away. Deciding
  // those from the leading exponent instead is both exact and immediate.
  if is_infinity(point)
    && let Some((order, coeff)) = leading_power_behavior(expr, var_name, false)
  {
    const ORDER_EPS: f64 = 1e-9;
    if order > ORDER_EPS {
      // The limit diverges with the sign of the leading coefficient. Leaving
      // it as `coeff * Infinity` folds to ±Infinity for a numeric coefficient
      // and keeps wolframscript's `a Infinity` for a symbolic one.
      return crate::evaluator::evaluate_expr_to_expr(&times2(
        coeff,
        id_expr("Infinity"),
      ));
    } else if order < -ORDER_EPS {
      return Ok(Expr::Integer(0));
    }
    return Ok(coeff);
  }

  // Pull out multiplicative factors that are constant w.r.t. `var_name`.
  // Lets `Limit[a*f(n), n -> Infinity]` reduce to `a * Limit[f(n), n -> Infinity]`
  // — without this, our numeric-fallback path bails when the expression
  // contains free variables besides the limit target. Only apply when at
  // least one factor would actually be peeled off.
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr);
  if factors.len() >= 2 {
    let (constant_factors, var_factors): (Vec<Expr>, Vec<Expr>) = factors
      .into_iter()
      .partition(|f| is_constant_wrt(f, var_name));
    if !constant_factors.is_empty() && !var_factors.is_empty() {
      let var_part = if var_factors.len() == 1 {
        var_factors.into_iter().next().unwrap()
      } else {
        times(var_factors)
      };
      let inner_limit = limit_at_infinity(&var_part, var_name, point)?;
      // Only commit to the factored form if the recursive limit actually
      // resolved (didn't come back wrapped in a Limit[...] head).
      if !matches!(&inner_limit, Expr::FunctionCall { name, .. } if name == "Limit")
      {
        let mut all = constant_factors;
        all.push(inner_limit);
        let product = if all.len() == 1 {
          all.into_iter().next().unwrap()
        } else {
          times(all)
        };
        return crate::evaluator::evaluate_expr_to_expr(&product);
      }
    }
  }

  // Handle var itself: Limit[n, n -> Infinity] = Infinity
  if let Expr::Identifier(name) = expr
    && name == var_name
  {
    return Ok(point.clone());
  }

  if let Some(result) = limit_at_infinity_by_parts(expr, var_name, point)? {
    return Ok(result);
  }

  // Oscillating trig functions at +/- Infinity have no limit:
  // Limit[Sin[x], x -> Infinity] etc. -> Indeterminate.
  if let Expr::FunctionCall { name, args: targs } = expr
    && targs.len() == 1
    && matches!(name.as_str(), "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc")
    && let Expr::Identifier(arg_name) = &targs[0]
    && arg_name == var_name
  {
    return Ok(id_expr("Indeterminate"));
  }

  // Bounded oscillating sum at infinity: a sum of Sin/Cos terms with
  // polynomial arguments accumulates densely in [-bound, bound] when at
  // least one pair of trig arguments has different polynomial degrees
  // in `var_name` (wolframscript's heuristic for incommensurate
  // oscillation). With all arguments at the same polynomial degree the
  // sum is quasi-periodic and the limit stays Indeterminate.
  if let Some(result) = limit_bounded_oscillating_sum(expr, var_name) {
    return Ok(result);
  }

  // Handle f^g form (e.g., (1 + 1/n)^n -> E, or E^(-m/(m+1)) -> E^(-1))
  if let Some((base, exp)) = extract_power(expr) {
    // Constant base, variable exponent: lift the limit into the exponent.
    // Limit[c^g(n), n -> point] = c^Limit[g, n -> point] when c is free of n.
    if is_constant_wrt(&base, var_name) && !is_constant_wrt(&exp, var_name) {
      let rule = rule_expr(id_expr(var_name), point.clone());
      let exp_limit = limit_ast(&[exp.clone(), rule])?;
      // Only commit if the inner Limit fully resolved.
      if !matches!(&exp_limit, Expr::FunctionCall { name, .. } if name == "Limit")
      {
        let result = pow2(base.clone(), exp_limit);
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
    }
    // Check if base -> 1 and exponent -> Infinity (1^Infinity indeterminate form)
    if eval_at_infinity_is_one(&base, var_name)
      && eval_at_infinity_diverges(&exp, var_name).is_some()
    {
      // Use identity: Limit[f^g] = E^(Limit[g * (f - 1)]) when f -> 1, g -> inf
      let f_minus_1 = minus2(base, Expr::Integer(1));
      let product = times2(exp, f_minus_1);
      // Simplify g*(f - 1) first so a symbolic coefficient cancels (e.g.
      // n*((1 + a/n) - 1) → a); otherwise limit_ast's numeric fallback can't
      // resolve the parameterized form.
      let product =
        crate::evaluator::evaluate_expr_to_expr(&product).unwrap_or(product);
      // Take the limit of g * (f - 1) as var -> Infinity
      let rule = rule_expr(id_expr(var_name), point.clone());
      let exponent_limit = limit_ast(&[product, rule])?;

      // Return E^limit once the exponent limit has resolved — either a clean
      // number or a parameter-only expression like `a` (giving E^a). The only
      // rejected case is an unresolved Limit[...] still containing the var.
      let resolved = !matches!(&exponent_limit,
        Expr::FunctionCall { name, .. } if name == "Limit")
        && is_constant_wrt(&exponent_limit, var_name);
      if is_clean_value(&exponent_limit) || resolved {
        let result = simplify(pow2(const_expr("E"), exponent_limit));
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
    }
  }

  // Structural detection of monotonic divergence to +/-Infinity for forms the
  // numeric fast-path (which needs |f| > 1e5 at n = 1e6) misses because they
  // grow slowly: Log[x], Sqrt[x], x^(1/3), Log[2 x], Log[Log[x]], Log[x]^2, …
  if let Some(s) = diverges_to_infinity(expr, var_name, point) {
    return Ok(if s >= 0 {
      id_expr("Infinity")
    } else {
      neg1(id_expr("Infinity"))
    });
  }

  // Structural detection of decay to a finite value for slowly-decaying
  // reciprocals the numeric path misses: 1/Log[x] -> 0, 2/Log[x] -> 0,
  // 1 + 1/Log[x] -> 1, 5 - 3/Sqrt[x] -> 5.
  if let Some(result) = limit_decay_at_infinity(expr, var_name, point) {
    return Ok(result);
  }

  // Conjugate-difference forms (Sqrt[x^2+x] - x -> 1/2, Sqrt[n+1] - Sqrt[n]
  // -> 0) are ∞ - ∞ indeterminates the numeric path can't recognize exactly.
  if let Some(result) = limit_sqrt_difference(expr, var_name, point) {
    return Ok(result);
  }

  // Direct substitution of the limit point: if substituting `point` yields a
  // finite, variable-free value (e.g. HarmonicNumber[Infinity, 2] -> Pi^2/6,
  // ArcTan[Infinity] -> Pi/2, 1/n -> 0), that is the limit. Indeterminate
  // forms (0*Inf, Inf-Inf, Inf/Inf) evaluate to Indeterminate / ComplexInfinity
  // / Infinity and are rejected here, deferring to the heuristics below. This
  // also avoids the numeric fallback evaluating functions like HarmonicNumber
  // at n = 10^7, which would sum ten million terms.
  {
    let subst = crate::syntax::substitute_variable(expr, var_name, point);
    // The substitution is speculative — indeterminate forms like Inf/Inf emit
    // messages (e.g. Infinity::indet) we then discard, so suppress them.
    crate::push_quiet();
    let evaluated = crate::evaluator::evaluate_expr_to_expr(&subst);
    crate::pop_quiet();
    if let Ok(val) = evaluated
      && is_constant_wrt(&val, var_name)
      && (is_finite_value(&val)
        || is_infinity(&val)
        || is_negative_infinity(&val))
    {
      return Ok(val);
    }
  }

  // For simple expressions, try evaluating at two large values to detect convergence
  let sign = if is_negative_infinity(point) { -1 } else { 1 };
  let val1 = eval_at_large_n(expr, var_name, sign * 1_000_000);
  let val2 = eval_at_large_n(expr, var_name, sign * 10_000_000);
  if let (Some(f1), Some(f2)) = (val1, val2) {
    // Both diverging to +infinity
    if f1 > 1e5 && f2 > f1 {
      return Ok(id_expr("Infinity"));
    }
    // Both diverging to -infinity
    if f1 < -1e5 && f2 < f1 {
      return Ok(neg1(id_expr("Infinity")));
    }
    // Approaching zero: both values small and getting smaller
    if f2.abs() < 1e-4 && f2.abs() < f1.abs() {
      return Ok(Expr::Integer(0));
    }
    // Check convergence: values should be close (relative difference)
    let diff = (f1 - f2).abs();
    let scale = f1.abs().max(f2.abs()).max(1e-15);
    if diff / scale < 0.01 {
      // Converging to a nonzero limit — determine the value
      // Check if the limit is a known integer
      let rounded = f2.round();
      if (f2 - rounded).abs() < 1e-4 {
        return Ok(Expr::Integer(rounded as i128));
      }
      // Check for a simple rational p/q — the ratio-of-leading-coefficients
      // limit of a rational function (e.g. (x^2+1)/(2x^2-3) -> 1/2). The probe
      // points are a decade apart (n, 10n), so for the typical ~1/n
      // convergence a Richardson step `f2 + (f2-f1)/9` removes the leading
      // error term, sharpening the estimate. The tight tolerance keeps
      // irrational limits (Pi/2, Log[2], …) from matching.
      let l_ext = f2 + (f2 - f1) / 9.0;
      for q in 2..=36i128 {
        let pf = l_ext * q as f64;
        let p = pf.round();
        if (pf - p).abs() < 1e-6 {
          return Ok(crate::functions::math_ast::make_rational(p as i128, q));
        }
      }
      // Check for known constants
      if (f2 - std::f64::consts::E).abs() < 1e-3 {
        return Ok(const_expr("E"));
      }
      if (f2 - std::f64::consts::PI).abs() < 1e-3 {
        return Ok(const_expr("Pi"));
      }
      // Check for common multiples/fractions of Pi
      let pi = std::f64::consts::PI;
      let pi_fractions: &[(f64, i128, i128)] = &[
        (pi / 2.0, 1, 2),
        (-pi / 2.0, -1, 2),
        (pi / 3.0, 1, 3),
        (-pi / 3.0, -1, 3),
        (pi / 4.0, 1, 4),
        (-pi / 4.0, -1, 4),
        (pi / 6.0, 1, 6),
        (-pi / 6.0, -1, 6),
        (2.0 * pi / 3.0, 2, 3),
        (-2.0 * pi / 3.0, -2, 3),
        (3.0 * pi / 4.0, 3, 4),
        (-3.0 * pi / 4.0, -3, 4),
        (5.0 * pi / 6.0, 5, 6),
        (-5.0 * pi / 6.0, -5, 6),
        (-pi, -1, 1),
        (2.0 * pi, 2, 1),
        (-2.0 * pi, -2, 1),
      ];
      for &(val, numer, denom) in pi_fractions {
        if (f2 - val).abs() < 1e-3 {
          if denom == 1 {
            if numer == -1 {
              return Ok(neg1(const_expr("Pi")));
            }
            return Ok(times2(Expr::Integer(numer), const_expr("Pi")));
          }
          return Ok(times(vec![
            call("Rational", vec![Expr::Integer(numer), Expr::Integer(denom)]),
            const_expr("Pi"),
          ]));
        }
      }
    }
  }

  // Expressions with exponential growth in `var` (Exp/Sinh/Cosh/Tanh, E^x):
  // the 1e6 probe above overflows E^x, so probe at moderate points where the
  // exponentials stay in f64 range and the decaying part is negligible.
  if let Some(v) = exp_growth_limit_at_infinity(expr, var_name, point) {
    return Ok(v);
  }

  // Return unevaluated
  Ok(call(
    "Limit",
    vec![expr.clone(), rule_expr(id_expr(var_name), point.clone())],
  ))
}

/// True when `expr` contains an exponential-growth subterm in `var`: Exp / Sinh
/// / Cosh / Tanh / Coth / Sech / Csch with a var-dependent argument, or E raised
/// to a var-dependent power.
fn contains_exponential_of_var(expr: &Expr, var: &str) -> bool {
  // A growing exponential: E (or any numeric base > 1) raised to a
  // var-dependent power. Bases <= 1 decay and are handled by the ordinary
  // numeric probe.
  let is_e_pow = |base: &Expr, exp: &Expr| {
    if is_constant_wrt(exp, var) {
      return false;
    }
    matches!(base, Expr::Constant(c) if c == "E")
      || matches!(
        crate::functions::math_ast::try_eval_to_f64(base),
        Some(b) if b > 1.0
      )
  };
  match expr {
    Expr::FunctionCall { name, args } => {
      (matches!(
        name.as_str(),
        "Exp" | "Sinh" | "Cosh" | "Tanh" | "Coth" | "Sech" | "Csch"
      ) && args.iter().any(|a| !is_constant_wrt(a, var)))
        || (name == "Power" && args.len() == 2 && is_e_pow(&args[0], &args[1]))
        || args.iter().any(|a| contains_exponential_of_var(a, var))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if is_e_pow(left, right) => true,
    Expr::BinaryOp { left, right, .. } => {
      contains_exponential_of_var(left, var)
        || contains_exponential_of_var(right, var)
    }
    Expr::UnaryOp { operand, .. } => contains_exponential_of_var(operand, var),
    _ => false,
  }
}

/// True when `expr` contains a Power whose exponent depends on `var` (c^x,
/// x^x, …) — the case whose exact integer value explodes at large probes.
fn contains_var_power(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      (name == "Power" && args.len() == 2 && !is_constant_wrt(&args[1], var))
        || (name == "Exp" && !is_constant_wrt(&args[0], var))
        || args.iter().any(|a| contains_var_power(a, var))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      right,
      ..
    } if !is_constant_wrt(right, var) => true,
    Expr::BinaryOp { left, right, .. } => {
      contains_var_power(left, var) || contains_var_power(right, var)
    }
    Expr::UnaryOp { operand, .. } => contains_var_power(operand, var),
    _ => false,
  }
}

/// For x -> ±Infinity limits of expressions with exponential growth in `var`,
/// probe two moderate points (E^180 ≈ 1e78 stays within f64 range while
/// E^-90 ≈ 1e-39 makes decaying terms negligible) and recognize a clean
/// integer / simple-rational / zero / divergent limit.
fn exp_growth_limit_at_infinity(
  expr: &Expr,
  var: &str,
  point: &Expr,
) -> Option<Expr> {
  if !contains_exponential_of_var(expr, var) {
    return None;
  }
  let sign: i128 = if is_negative_infinity(point) { -1 } else { 1 };
  let f1 = eval_at_large_n(expr, var, sign * 90)?;
  let f2 = eval_at_large_n(expr, var, sign * 180)?;
  if !f1.is_finite() || !f2.is_finite() {
    return None;
  }
  // Divergence to ±Infinity.
  if f1.abs() > 1e5 && f2.abs() > f1.abs() {
    return Some(if f2 > 0.0 {
      id_expr("Infinity")
    } else {
      neg1(id_expr("Infinity"))
    });
  }
  // Approaching zero — both probes tiny and shrinking (the relative-agreement
  // gate below would otherwise reject these, since the values differ by orders
  // of magnitude even though both -> 0).
  if f1.abs() < 1e-6 && f2.abs() < f1.abs() {
    return Some(Expr::Integer(0));
  }
  // Require tight agreement between the two probes before committing.
  let diff = (f1 - f2).abs();
  let scale = f1.abs().max(f2.abs()).max(1e-12);
  if diff / scale > 1e-6 {
    return None;
  }
  let rounded = f2.round();
  if (f2 - rounded).abs() < 1e-9 {
    return Some(Expr::Integer(rounded as i128));
  }
  // Recognize a simple rational p/q (smallest denominator wins).
  for q in 2..=36i128 {
    let pf = f2 * q as f64;
    let p = pf.round();
    if (pf - p).abs() < 1e-7 {
      return Some(crate::functions::math_ast::make_rational(p as i128, q));
    }
  }
  None
}

/// True when `e` is a finite value: a number, or a constant expression (e.g.
/// Pi^2/6, Zeta[3]) that reduces to a finite real under N. The Infinity /
/// Indeterminate / ComplexInfinity / Undefined sentinels are explicitly
/// rejected so indeterminate forms don't get mistaken for a finite limit.
fn is_finite_value(e: &Expr) -> bool {
  if matches!(e, Expr::Identifier(n) | Expr::Constant(n)
    if n == "Infinity"
      || n == "Indeterminate"
      || n == "ComplexInfinity"
      || n == "Undefined")
  {
    return false;
  }
  // Reject any expression that still carries an infinity/indeterminate head.
  if matches!(e, Expr::FunctionCall { name, .. }
    if name == "DirectedInfinity" || name == "Indeterminate")
  {
    return false;
  }
  if let Some(f) = crate::functions::math_ast::try_eval_to_f64(e) {
    return f.is_finite();
  }
  // Symbolic constant such as Pi^2/6 or Zeta[3]: confirm it is finite via N.
  let napprox = call1("N", e.clone());
  if let Ok(nv) = crate::evaluator::evaluate_expr_to_expr(&napprox)
    && let Some(f) = crate::functions::math_ast::try_eval_to_f64(&nv)
  {
    return f.is_finite();
  }
  false
}

/// Evaluate an expression numerically at var = n
fn eval_at_large_n(expr: &Expr, var: &str, n: i128) -> Option<f64> {
  if contains_explosive_of_var(expr, var) {
    return None;
  }
  // At very large probe points, an expression with a variable exponent (c^x,
  // x^x) would otherwise require building astronomically large *exact*
  // integers (e.g. 3^1000000 has ~477k digits), which hangs. Substitute a
  // float there so the arithmetic stays in f64 — overflowing to Infinity
  // instantly — rather than computing the giant BigInteger. Moderate probes
  // (used by the exponential-limit fallback) keep exact integer substitution.
  let float_probe = n.abs() > 10_000 && contains_var_power(expr, var);
  // A machine probe that far out is no evidence for an expression with
  // exponential growth: its decaying factors underflow to `0.` and wipe
  // out the growing ones (`(3^x + 2^x)/3^x` reads as `0.`). Those limits
  // are probed at moderate points instead.
  if float_probe && contains_exponential_of_var(expr, var) {
    return None;
  }
  let point = if float_probe {
    Expr::Real(n as f64)
  } else {
    Expr::Integer(n)
  };
  let subst = crate::syntax::substitute_variable(expr, var, &point);
  let val = crate::evaluator::evaluate_expr_to_expr(&subst).ok()?;
  if let Some(f) = crate::functions::math_ast::try_eval_to_f64(&val) {
    return Some(f);
  }
  // Some functions stay symbolic at an exact integer argument but evaluate
  // numerically under N[...] (e.g. ArcCot[1000000]); fall back to that so the
  // numeric limit heuristic can still classify them.
  let napprox = call1("N", val);
  let nval = crate::evaluator::evaluate_expr_to_expr(&napprox).ok()?;
  crate::functions::math_ast::try_eval_to_f64(&nval)
}

/// Check if an expression is a "clean" value (integer, real, constant, or rational)
fn is_clean_value(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_) | Expr::Real(_) | Expr::Constant(_) => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      true
    }
    _ => crate::functions::math_ast::try_eval_to_f64(expr).is_some(),
  }
}

/// MaxLimit[f, x -> a] - largest limiting value (from above/right)
/// MinLimit[f, x -> a] - smallest limiting value (from below/left)
pub fn max_limit_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  one_sided_limit_ast(args, "MaxLimit", LimitDirection::FromAbove)
}

pub fn min_limit_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  one_sided_limit_ast(args, "MinLimit", LimitDirection::FromBelow)
}

fn one_sided_limit_ast(
  args: &[Expr],
  fn_name: &str,
  direction: LimitDirection,
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated(fn_name, args));
  }

  // Build Limit[expr, rule, Direction -> dir]
  let dir_str = match direction {
    LimitDirection::FromAbove => "FromAbove",
    LimitDirection::FromBelow => "FromBelow",
    LimitDirection::TwoSided => "FromAbove",
  };
  let direction_opt = rule_expr(id_expr("Direction"), str_expr(dir_str));

  let result = limit_ast(&[args[0].clone(), args[1].clone(), direction_opt])?;

  let is_indeterminate =
    matches!(&result, Expr::Identifier(s) if s == "Indeterminate");
  let is_unevaluated =
    matches!(&result, Expr::FunctionCall { name, .. } if name == "Limit");

  // When the directional limit does not resolve, a bounded oscillation still
  // has a definite limit superior / inferior. Sin[g] and Cos[g] with an
  // argument g that grows without bound oscillate over [-1, 1], so their
  // MaxLimit is 1 and MinLimit is -1 (matching wolframscript).
  if is_indeterminate || is_unevaluated {
    if let Some(v) = bounded_trig_extremum(&args[0], &args[1], fn_name)? {
      return Ok(v);
    }
    if is_unevaluated {
      return Ok(unevaluated(fn_name, args));
    }
  }

  Ok(result)
}

/// For `Sin[g]` / `Cos[g]` whose argument `g` tends to (complex) infinity at
/// the limit point, return the limsup (`MaxLimit` → 1) or liminf (`MinLimit`
/// → -1); otherwise None.
///
/// Two wrappers ride along, because they are what an asymptotic comparison
/// hands to `MaxLimit`: `Abs[Sin[g]]` sweeps [0, 1], so its liminf is 0 rather
/// than -1, and its reciprocal `1/Abs[Sin[g]]` sweeps [1, Infinity).
fn bounded_trig_extremum(
  expr: &Expr,
  rule: &Expr,
  fn_name: &str,
) -> Result<Option<Expr>, InterpreterError> {
  // 1/Abs[Sin[g]] — the reciprocal of something that gets arbitrarily close
  // to 0 while never exceeding 1.
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    right,
  } = expr
    && matches!(&**right, Expr::Integer(-1))
    && let Expr::FunctionCall { name, args: iargs } = &**left
    && name == "Abs"
    && iargs.len() == 1
    && bounded_trig_extremum(&iargs[0], rule, "MaxLimit")?.is_some()
  {
    return Ok(Some(if fn_name == "MaxLimit" {
      id_expr("Infinity")
    } else {
      Expr::Integer(1)
    }));
  }
  let Expr::FunctionCall { name, args: fargs } = expr else {
    return Ok(None);
  };
  if name == "Abs" && fargs.len() == 1 {
    // Abs[Csc[g]] is 1/Abs[Sin[g]]: arbitrarily close to 1, unbounded above.
    if let Expr::FunctionCall {
      name: inner,
      args: iargs,
    } = &fargs[0]
      && (inner == "Csc" || inner == "Sec")
      && iargs.len() == 1
    {
      let partner = if inner == "Csc" { "Sin" } else { "Cos" };
      let base = call1(partner, iargs[0].clone());
      return Ok(bounded_trig_extremum(&base, rule, "MaxLimit")?.map(|_| {
        if fn_name == "MaxLimit" {
          id_expr("Infinity")
        } else {
          Expr::Integer(1)
        }
      }));
    }
    // The oscillation is the same; only the lower end of the range moves.
    let inner = bounded_trig_extremum(&fargs[0], rule, "MaxLimit")?;
    return Ok(inner.map(|_| Expr::Integer(i128::from(fn_name == "MaxLimit"))));
  }
  // Csc[g] and Sec[g] (the evaluated forms of 1/Sin[g] and 1/Cos[g]) are
  // unbounded in both directions when their argument diverges.
  if (name == "Csc" || name == "Sec") && fargs.len() == 1 {
    let partner = if name == "Csc" { "Sin" } else { "Cos" };
    let base = call1(partner, fargs[0].clone());
    return Ok(bounded_trig_extremum(&base, rule, "MaxLimit")?.map(|_| {
      if fn_name == "MaxLimit" {
        id_expr("Infinity")
      } else {
        neg1(id_expr("Infinity"))
      }
    }));
  }
  if (name != "Sin" && name != "Cos") || fargs.len() != 1 {
    return Ok(None);
  }
  // The argument oscillates without settling iff its magnitude diverges.
  let abs_arg = call1("Abs", fargs[0].clone());
  let abs_limit = limit_ast(&[abs_arg, rule.clone()])?;
  let unbounded = matches!(&abs_limit, Expr::Identifier(s) if s == "Infinity");
  if !unbounded {
    return Ok(None);
  }
  Ok(Some(Expr::Integer(if fn_name == "MaxLimit" {
    1
  } else {
    -1
  })))
}

/// Direction for one-sided limits
#[derive(Debug, Clone, Copy, PartialEq)]
enum LimitDirection {
  /// Two-sided limit (default)
  TwoSided,
  /// From above (x -> x0+), i.e. from the right
  FromAbove,
  /// From below (x -> x0-), i.e. from the left
  FromBelow,
}

/// Parse the Direction option from a Rule like `Direction -> "FromAbove"`
fn parse_direction(option: &Expr) -> Option<LimitDirection> {
  if let Expr::Rule {
    pattern,
    replacement,
  } = option
    && let Expr::Identifier(name) = pattern.as_ref()
    && name == "Direction"
  {
    match replacement.as_ref() {
      Expr::String(s) if s == "FromAbove" => {
        return Some(LimitDirection::FromAbove);
      }
      Expr::String(s) if s == "FromBelow" => {
        return Some(LimitDirection::FromBelow);
      }
      // Direction -> -1 means from above (from the right, x -> x0+)
      Expr::Integer(n) if *n == -1 => {
        return Some(LimitDirection::FromAbove);
      }
      // Direction -> 1 means from below (from the left, x -> x0-)
      Expr::Integer(n) if *n == 1 => {
        return Some(LimitDirection::FromBelow);
      }
      _ => {}
    }
  }
  None
}

/// Check if two scalar comparisons cover the whole real line, i.e. one is
/// the negation of the other. Recognizes the four pair shapes that a
/// Piecewise-on-the-real-line typically takes: `x ≤ c` ↔ `x > c` and
/// `x < c` ↔ `x ≥ c`, in either order. Used by Integrate[Piecewise[…]] to
/// collapse two complementary pieces into one piece + default.
fn conditions_are_complementary(a: &Expr, b: &Expr) -> bool {
  let extract = |c: &Expr| -> Option<(Expr, ComparisonOp, Expr)> {
    if let Expr::Comparison {
      operands,
      operators,
    } = c
      && operators.len() == 1
      && operands.len() == 2
    {
      Some((operands[0].clone(), operators[0], operands[1].clone()))
    } else {
      None
    }
  };
  let Some((la, opa, ra)) = extract(a) else {
    return false;
  };
  let Some((lb, opb, rb)) = extract(b) else {
    return false;
  };
  // Same variable on the left, same constant on the right.
  if expr_to_string(&la) != expr_to_string(&lb)
    || expr_to_string(&ra) != expr_to_string(&rb)
  {
    return false;
  }
  matches!(
    (opa, opb),
    (ComparisonOp::LessEqual, ComparisonOp::Greater)
      | (ComparisonOp::Greater, ComparisonOp::LessEqual)
      | (ComparisonOp::Less, ComparisonOp::GreaterEqual)
      | (ComparisonOp::GreaterEqual, ComparisonOp::Less)
  )
}

/// Definite integral of a `Piecewise` with a zero default: integrate each
/// piece's value over the sub-interval of `[lo, hi]` where its condition
/// holds, and sum. Returns `None` (leaving the generic path to try) when the
/// integrand is not such a Piecewise, when any condition is not a simple
/// interval in `var`, when a bound is not numerically comparable, or when a
/// piece's sub-integral cannot be evaluated.
fn try_piecewise_definite_integral(
  integrand: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  let (pieces, default) = match integrand {
    Expr::FunctionCall { name, args }
      if name == "Piecewise" && !args.is_empty() =>
    {
      let Expr::List(pieces) = &args[0] else {
        return None;
      };
      (pieces, args.get(1).cloned().unwrap_or(Expr::Integer(0)))
    }
    // `f(x) * Piecewise[{{v, c}}, 0]` is `Piecewise[{{f(x) v, c}}, 0]`: a
    // zero default stays zero under multiplication, so pull the factor in.
    Expr::BinaryOp { .. } | Expr::FunctionCall { .. } => {
      let factors = flatten_times_factors(integrand);
      let zero_pw_pieces = |f: &Expr| -> Option<crate::ExprList> {
        let Expr::FunctionCall { name, args } = f else {
          return None;
        };
        let zero_default = match args.get(1) {
          None => true,
          Some(Expr::Integer(0)) => true,
          Some(Expr::Real(z)) => *z == 0.0,
          _ => false,
        };
        match args.first() {
          Some(Expr::List(pieces)) if name == "Piecewise" && zero_default => {
            Some(pieces.clone())
          }
          _ => None,
        }
      };
      let pw_positions: Vec<usize> = factors
        .iter()
        .enumerate()
        .filter(|(_, f)| zero_pw_pieces(f).is_some())
        .map(|(i, _)| i)
        .collect();
      if factors.len() < 2 || pw_positions.len() != 1 {
        return None;
      }
      let k = pw_positions[0];
      let pieces = zero_pw_pieces(&factors[k])?;
      let others: Vec<Expr> = factors
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != k)
        .map(|(_, f)| f.clone())
        .collect();
      let mut scaled = Vec::with_capacity(pieces.len());
      for piece in &pieces {
        let Expr::List(p) = piece else {
          return None;
        };
        if p.len() != 2 {
          return None;
        }
        let mut fs = others.clone();
        fs.push(p[0].clone());
        scaled.push(Expr::List(vec![call("Times", fs), p[1].clone()].into()));
      }
      let pw = call(
        "Piecewise",
        vec![Expr::List(scaled.into()), Expr::Integer(0)],
      );
      return try_piecewise_definite_integral(&pw, var, lo, hi);
    }
    _ => return None,
  };
  // Only the zero-default case is handled; a non-zero default would need the
  // complement of the pieces (and diverges over an unbounded axis).
  let default_is_zero = matches!(&default, Expr::Integer(0))
    || matches!(&default, Expr::Real(f) if *f == 0.0);
  if !default_is_zero {
    return None;
  }

  let bound_f64 = |e: &Expr| -> Option<f64> {
    crate::functions::math_ast::try_eval_to_f64_with_infinity(e)
  };
  // A symbolic limit may be complex: without assumptions wolframscript
  // leaves the integral as it is.
  let symbolic_limits: Vec<Expr> = [lo, hi]
    .into_iter()
    .filter(|b| bound_f64(b).is_none_or(f64::is_finite))
    .cloned()
    .collect();
  if symbolic_limits.iter().any(|b| bound_f64(b).is_none())
    && matches!(
      crate::evaluator::evaluate_expr_to_expr(&id_expr("$Assumptions")),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  {
    crate::emit_message(&format!(
      "Integrate::pwrl: Unable to prove that integration limits {} are real. Adding assumptions may help.",
      crate::syntax::expr_to_string(&Expr::List(symbolic_limits.into()))
    ));
    return Some(call(
      "Integrate",
      vec![
        integrand.clone(),
        Expr::List(vec![id_expr(var), lo.clone(), hi.clone()].into()),
      ],
    ));
  }
  if let Some(result) = parametric_piecewise_integral(pieces, var, lo, hi) {
    return result;
  }
  let mut terms: Vec<Expr> = Vec::new();
  for piece in pieces {
    let (val, cond) = match piece {
      Expr::List(p) if p.len() == 2 => (&p[0], &p[1]),
      _ => return None,
    };
    // A disjunction of intervals (`a <= x <= b || c <= x <= d`) integrates
    // the value over each of its disjoint intervals in turn.
    for (cond_lo, cond_hi) in piecewise_condition_intervals(cond, var)? {
      // Clip the condition's interval to the integration bounds.
      let eff_lo =
        tighter_definite_bound(lo, cond_lo.as_ref(), true, &bound_f64)?;
      let eff_hi =
        tighter_definite_bound(hi, cond_hi.as_ref(), false, &bound_f64)?;
      let (elf, ehf) = (bound_f64(&eff_lo)?, bound_f64(&eff_hi)?);
      if elf >= ehf {
        continue; // empty sub-interval contributes nothing
      }
      let sub = integrate_ast(&[
        val.clone(),
        Expr::List(vec![id_expr(var), eff_lo, eff_hi].into()),
      ])
      .ok()?;
      // If the piece could not be integrated, bail to the generic path.
      if expr_mentions_head(&sub, "Integrate") {
        return None;
      }
      terms.push(sub);
    }
  }
  if terms.is_empty() {
    return Some(Expr::Integer(0));
  }
  let sum = plus(terms);
  Some(crate::evaluator::evaluate_expr_to_expr(&sum).unwrap_or(sum))
}

/// The conditions of a `Piecewise` or `If` node that depend on `var`, if
/// `e` is such a switch.
fn var_switch_conditions<'a>(e: &'a Expr, var: &str) -> Option<Vec<&'a Expr>> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  let conds: Vec<&Expr> = match name.as_str() {
    "Piecewise" => match args.first() {
      Some(Expr::List(cases)) => cases
        .iter()
        .filter_map(|c| match c {
          Expr::List(p) if p.len() == 2 => Some(&p[1]),
          _ => None,
        })
        .collect(),
      _ => return None,
    },
    "If" if !args.is_empty() => vec![&args[0]],
    _ => return None,
  };
  conds.iter().any(|c| contains_var(c, var)).then_some(conds)
}

/// The argument of `e` when it is `Abs[u]` or `RealAbs[u]` with `u` linear
/// in `var` and vanishing at a real number, together with that zero: a
/// switch between `-u` and `u`.
fn linear_abs_switch<'a>(
  e: &'a Expr,
  var: &str,
) -> Option<(&'a Expr, f64, Expr)> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if !matches!(name.as_str(), "Abs" | "RealAbs") || args.len() != 1 {
    return None;
  }
  let u = &args[0];
  if !contains_var(u, var) {
    return None;
  }
  let slope = crate::evaluator::evaluate_expr_to_expr(&simplify(
    differentiate(u, var).ok()?,
  ))
  .ok()?;
  if contains_var(&slope, var) {
    return None;
  }
  let at_zero = crate::syntax::substitute_variable(u, var, &Expr::Integer(0));
  let root = crate::evaluator::evaluate_expr_to_expr(&times2(
    Expr::Integer(-1),
    div2(at_zero, slope),
  ))
  .ok()?;
  let x = crate::functions::math_ast::try_eval_to_f64(&root)?;
  x.is_finite().then_some((u, x, root))
}

/// Whether a `Piecewise` or `If` switching in `var`, or an `Abs` of an
/// argument linear in `var`, occurs in `e`.
fn has_var_switch(e: &Expr, var: &str) -> bool {
  linear_abs_switch(e, var).is_some()
    || has_piecewise_switch(e, var)
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(|c| has_var_switch(c, var))
}

/// Whether a `Piecewise` or `If` switching in `var` occurs in `e`.
fn has_piecewise_switch(e: &Expr, var: &str) -> bool {
  var_switch_conditions(e, var).is_some()
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(|c| has_piecewise_switch(c, var))
}

/// Collect the exact points where the `var` conditions of every
/// `Piecewise`/`If` in `e` can change truth value. `false` when a condition
/// compares a non-isolated expression in `var` (such as `x^2 < 1`), whose
/// switching points are not read off directly.
fn collect_switch_points(
  e: &Expr,
  var: &str,
  out: &mut Vec<(f64, Expr)>,
) -> bool {
  fn chain(operands: &[Expr], var: &str, out: &mut Vec<(f64, Expr)>) -> bool {
    let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var);
    for pair in operands.windows(2) {
      let other = if is_var(&pair[0]) {
        &pair[1]
      } else if is_var(&pair[1]) {
        &pair[0]
      } else if contains_var(&pair[0], var) || contains_var(&pair[1], var) {
        return false;
      } else {
        continue;
      };
      if contains_var(other, var) {
        return false;
      }
      match crate::functions::math_ast::try_eval_to_f64(other) {
        Some(v) if v.is_finite() => out.push((v, other.clone())),
        _ => return false,
      }
    }
    true
  }
  fn condition(c: &Expr, var: &str, out: &mut Vec<(f64, Expr)>) -> bool {
    if !contains_var(c, var) {
      return true;
    }
    match c {
      Expr::Comparison { operands, .. } => chain(operands, var, out),
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Inequality" => {
          let operands: Vec<Expr> = args.iter().step_by(2).cloned().collect();
          chain(&operands, var, out)
        }
        "Less" | "LessEqual" | "Greater" | "GreaterEqual" | "Equal"
        | "Unequal" => chain(args, var, out),
        "And" | "Or" | "Not" => args.iter().all(|a| condition(a, var, out)),
        _ => false,
      },
      Expr::BinaryOp {
        op: BinaryOperator::And | BinaryOperator::Or,
        left,
        right,
      } => condition(left, var, out) && condition(right, var, out),
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } => condition(operand, var, out),
      _ => false,
    }
  }
  if let Some(conds) = var_switch_conditions(e, var)
    && !conds.into_iter().all(|c| condition(c, var, out))
  {
    return false;
  }
  if let Some((_, x, root)) = linear_abs_switch(e, var) {
    out.push((x, root));
  }
  crate::syntax::expr_children(e)
    .into_iter()
    .all(|c| collect_switch_points(c, var, out))
}

/// Replace every `Piecewise`/`If` switching in `var` by the branch that is
/// active at `var = at`. `None` when a condition does not evaluate to
/// `True` or `False` there.
fn select_active_branches(e: &Expr, var: &str, at: &Expr) -> Option<Expr> {
  let truth = |c: &Expr| -> Option<bool> {
    let c = crate::syntax::substitute_variable(c, var, at);
    match &crate::evaluator::evaluate_expr_to_expr(&c).ok()? {
      Expr::Identifier(t) if t == "True" => Some(true),
      Expr::Identifier(t) if t == "False" => Some(false),
      _ => None,
    }
  };
  if var_switch_conditions(e, var).is_some()
    && let Expr::FunctionCall { name, args } = e
  {
    if name == "If" {
      if args.len() != 3 {
        return None;
      }
      let branch = if truth(&args[0])? { &args[1] } else { &args[2] };
      return select_active_branches(branch, var, at);
    }
    let Some(Expr::List(cases)) = args.first() else {
      return None;
    };
    for case in cases {
      let Expr::List(p) = case else {
        return None;
      };
      if p.len() == 2 && truth(&p[1])? {
        return select_active_branches(&p[0], var, at);
      }
    }
    let default = args.get(1).cloned().unwrap_or(Expr::Integer(0));
    return select_active_branches(&default, var, at);
  }
  // `Abs[u]` is `u` where `u > 0` and `-u` where `u < 0`.
  if let Some((u, _, _)) = linear_abs_switch(e, var) {
    let inner = select_active_branches(u, var, at)?;
    let value = crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_variable(&inner, var, at),
    )
    .ok()?;
    let v = crate::functions::math_ast::try_eval_to_f64(&value)?;
    return Some(if v > 0.0 {
      inner
    } else if v < 0.0 {
      times2(Expr::Integer(-1), inner)
    } else {
      return None;
    });
  }
  let failed = std::cell::Cell::new(false);
  let rebuilt = crate::syntax::map_children(e, &|c| {
    select_active_branches(c, var, at).unwrap_or_else(|| {
      failed.set(true);
      c.clone()
    })
  });
  (!failed.get()).then_some(rebuilt)
}

/// Definite integral over real numeric bounds of an integrand holding
/// `Piecewise`/`If` switches in `var` or `Abs` of arguments linear in `var`:
/// split the range at every switching point, integrate the branch active on
/// each sub-interval, and add up.
/// `None` when the bounds are not numeric, a switching point cannot be
/// read off, or a branch does not integrate. When a branch diverges, the
/// integral is reported over the whole range and left unevaluated.
fn try_split_piecewise_definite_integral(
  integrand: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  if let Some(value) = split_switch_definite_integral(integrand, var, lo, hi)? {
    Some(value)
  } else {
    // wolframscript reports a divergent integral of `Abs` this way, but
    // stays silent on one of a `Piecewise`.
    if !has_piecewise_switch(integrand, var) {
      crate::functions::integrate_singular::emit_idiv(integrand, lo, hi);
    }
    Some(call(
      "Integrate",
      vec![
        integrand.clone(),
        Expr::List(vec![id_expr(var), lo.clone(), hi.clone()].into()),
      ],
    ))
  }
}

/// The split integral of [`try_split_piecewise_definite_integral`];
/// `Some(None)` when a piece diverges.
fn split_switch_definite_integral(
  integrand: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Option<Expr>> {
  if !has_var_switch(integrand, var) {
    return None;
  }
  let to_f64 = crate::functions::math_ast::try_eval_to_f64_with_infinity;
  let (lo_f, hi_f) = (to_f64(lo)?, to_f64(hi)?);
  if lo_f.is_nan() || hi_f.is_nan() || lo_f == hi_f {
    return None;
  }
  if lo_f > hi_f {
    let Some(swapped) = split_switch_definite_integral(integrand, var, hi, lo)?
    else {
      return Some(None);
    };
    let negated = neg1(swapped);
    return Some(Some(
      crate::evaluator::evaluate_expr_to_expr(&negated).unwrap_or(negated),
    ));
  }
  let mut points = Vec::new();
  if !collect_switch_points(integrand, var, &mut points) {
    return None;
  }
  points.retain(|(v, _)| lo_f < *v && *v < hi_f);
  points.sort_by(|a, b| a.0.total_cmp(&b.0));
  points.dedup_by(|a, b| (a.0 - b.0).abs() <= 1e-12 * (1.0 + b.0.abs()));
  let mut edges = vec![(lo_f, lo.clone())];
  edges.extend(points);
  edges.push((hi_f, hi.clone()));
  let mut terms = Vec::with_capacity(edges.len() - 1);
  for w in edges.windows(2) {
    let ((af, a), (bf, b)) = (&w[0], &w[1]);
    let probe = match (af.is_finite(), bf.is_finite()) {
      (true, true) => f64::midpoint(*af, *bf),
      (false, true) => bf - 1.0,
      (true, false) => af + 1.0,
      (false, false) => 0.0,
    };
    let branch = select_active_branches(integrand, var, &Expr::Real(probe))?;
    // `Abs[x]^(-1)` becomes `(-x)^(-1)`: evaluate it to `-1/x`.
    let branch = crate::evaluator::evaluate_expr_to_expr(&branch).ok()?;
    // A piece that does not integrate is reported, if at all, over the whole
    // range by the caller, never over the sub-interval.
    let snapshot = crate::snapshot_warnings();
    crate::push_quiet();
    let sub = crate::evaluator::evaluate_expr_to_expr(&call(
      "Integrate",
      vec![
        branch,
        Expr::List(vec![id_expr(var), a.clone(), b.clone()].into()),
      ],
    ));
    // A quieted message joins `$MessageList` until the block ends.
    let diverged = crate::snapshot_warnings()
      .message_list()
      .get(snapshot.message_list().len()..)
      .is_some_and(|new| new.iter().any(|m| m == "Integrate::idiv"));
    crate::pop_quiet();
    crate::restore_warnings(snapshot);
    let sub = sub.ok()?;
    if expr_mentions_head(&sub, "Integrate") {
      return diverged.then_some(None);
    }
    terms.push(sub);
  }
  // wolframscript brings the pieces over a common denominator:
  // `(2*(-1 + E))/E`, not `2 - 2/E`.
  let sum = crate::evaluator::evaluate_expr_to_expr(&plus(terms)).ok()?;
  Some(Some(
    crate::functions::polynomial_ast::together_ast(std::slice::from_ref(&sum))
      .unwrap_or(sum),
  ))
}

/// Every lower and every upper bound a Piecewise condition puts on `var`,
/// without deciding which is tighter (they may involve parameters).
fn piecewise_condition_bound_lists(
  cond: &Expr,
  var: &str,
  lowers: &mut Vec<Expr>,
  uppers: &mut Vec<Expr>,
) -> Option<()> {
  let conjuncts: Vec<&Expr> = match cond {
    Expr::FunctionCall { name, args } if name == "And" => args.iter().collect(),
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    other => vec![other],
  };
  for c in conjuncts {
    if conjuncts_nest(c) {
      piecewise_condition_bound_lists(c, var, lowers, uppers)?;
      continue;
    }
    if let Some((l, h)) = piecewise_condition_bounds(c, var) {
      lowers.extend(l);
      uppers.extend(h);
    } else {
      // Symbolic bounds that cannot be intersected yet.
      let (l, h) = linear_comparison_bounds(c, var)?;
      lowers.extend(l);
      uppers.extend(h);
    }
  }
  Some(())
}

fn conjuncts_nest(c: &Expr) -> bool {
  matches!(c, Expr::FunctionCall { name, .. } if name == "And")
    || matches!(
      c,
      Expr::BinaryOp {
        op: BinaryOperator::And,
        ..
      }
    )
}

/// The definite integral of a zero-default Piecewise whose intervals have
/// parameters as endpoints (`0 <= x <= 1 && x <= w`). For each piece the
/// interval runs from the largest lower bound to the smallest upper one;
/// every choice of those two gives the antiderivative's difference under
/// the condition that makes them the tightest (an earlier bound wins a
/// tie) and that leaves the interval nonempty, reduced in the parameters.
/// `None` when every endpoint is numeric (the plain path handles that) or
/// the shape is not understood; `Some(None)` when it is but cannot be done.
fn parametric_piecewise_integral(
  pieces: &[Expr],
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Option<Expr>> {
  let numeric =
    |e: &Expr| crate::functions::math_ast::try_eval_to_f64_with_infinity(e);
  let mut pieces_bounds = Vec::with_capacity(pieces.len());
  let mut any_symbolic = false;
  for piece in pieces {
    let Expr::List(p) = piece else {
      return None;
    };
    let [val, cond] = p.as_slice() else {
      return None;
    };
    let (mut lowers, mut uppers) = (Vec::new(), Vec::new());
    piecewise_condition_bound_lists(cond, var, &mut lowers, &mut uppers)?;
    lowers.push(lo.clone());
    uppers.push(hi.clone());
    if lowers.iter().chain(&uppers).any(|b| numeric(b).is_none()) {
      any_symbolic = true;
    }
    pieces_bounds.push((val.clone(), lowers, uppers));
  }
  if !any_symbolic {
    return None;
  }
  // The parameters, for reducing the conditions.
  let mut params: Vec<Expr> = Vec::new();
  for (_, lowers, uppers) in &pieces_bounds {
    for b in lowers.iter().chain(uppers) {
      if let Ok(Expr::List(ref vs)) =
        crate::evaluator::evaluate_function_call_ast(
          "Variables",
          std::slice::from_ref(b),
        )
      {
        for v in vs {
          if !params.iter().any(|p| {
            crate::syntax::expr_to_string(p) == crate::syntax::expr_to_string(v)
          }) {
            params.push(v.clone());
          }
        }
      }
    }
  }
  if params.is_empty() {
    return Some(None);
  }
  let cmp = |a: &Expr, op: ComparisonOp, b: &Expr| Expr::Comparison {
    operands: vec![a.clone(), b.clone()],
    operators: vec![op],
  };
  // Infinite endpoints never bind; numeric ones fold into the tightest,
  // which keeps its place in the list.
  let fold = |bounds: &[Expr], lower: bool| -> Vec<Expr> {
    let mut best: Option<(f64, usize)> = None;
    for (i, b) in bounds.iter().enumerate() {
      if let Some(v) = numeric(b)
        && v.is_finite()
        && best.is_none_or(|(w, _)| if lower { v > w } else { v < w })
      {
        best = Some((v, i));
      }
    }
    bounds
      .iter()
      .enumerate()
      .filter(|(i, b)| match numeric(b) {
        Some(_) => best.is_some_and(|(_, j)| j == *i),
        None => true,
      })
      .map(|(_, b)| b.clone())
      .collect()
  };
  let mut result_pieces: Vec<Expr> = Vec::new();
  for (val, lowers, uppers) in &pieces_bounds {
    let (ls, us) = (fold(lowers, true), fold(uppers, false));
    if ls.is_empty() || us.is_empty() {
      // An unbounded side: only a zero value integrates to something finite.
      return Some(None);
    }
    for (i, l) in ls.iter().enumerate() {
      for (j, u) in us.iter().enumerate() {
        // At a tie a numeric lower bound binds (between two symbolic ones
        // the first), and the last upper bound, the integration limits
        // counting as written after the condition.
        let is_num = |e: &Expr| numeric(e).is_some();
        let mut conds: Vec<Expr> = Vec::new();
        for (k, other) in ls.iter().enumerate() {
          if k != i {
            let wins_tie = match (is_num(l), is_num(other)) {
              (true, false) => true,
              (false, true) => false,
              _ => i < k,
            };
            conds.push(cmp(
              l,
              if wins_tie {
                ComparisonOp::GreaterEqual
              } else {
                ComparisonOp::Greater
              },
              other,
            ));
          }
        }
        for (k, other) in us.iter().enumerate() {
          if k != j {
            conds.push(cmp(
              u,
              if j > k {
                ComparisonOp::LessEqual
              } else {
                ComparisonOp::Less
              },
              other,
            ));
          }
        }
        conds.push(cmp(l, ComparisonOp::Less, u));
        let reduced = crate::evaluator::evaluate_function_call_ast(
          "Reduce",
          &[call("And", conds), Expr::List(params.clone().into())],
        )
        .ok()?;
        if matches!(&reduced, Expr::Identifier(f) if f == "False") {
          continue;
        }
        if expr_mentions_head(&reduced, "Reduce") {
          return Some(None);
        }
        let value = integrate_ast(&[
          val.clone(),
          Expr::List(vec![id_expr(var), l.clone(), u.clone()].into()),
        ])
        .ok()?;
        if expr_mentions_head(&value, "Integrate") {
          return Some(None);
        }
        // Over one denominator: `(1 - w^2)/2`, not `1/2 - w^2/2`.
        let value = crate::evaluator::evaluate_function_call_ast(
          "Together",
          std::slice::from_ref(&value),
        )
        .unwrap_or(value);
        result_pieces.push(Expr::List(vec![value, reduced].into()));
      }
    }
  }
  if result_pieces.is_empty() {
    return Some(Some(Expr::Integer(0)));
  }
  // Listed in the canonical order of their values, as wolframscript does
  // (`1` before `w`, `3 - w` before `-1 + w`).
  let value_of = |piece: &Expr| match piece {
    Expr::List(p) => p[0].clone(),
    other => other.clone(),
  };
  if let Ok(Expr::List(ref order)) =
    crate::evaluator::evaluate_function_call_ast(
      "Ordering",
      &[Expr::List(result_pieces.iter().map(value_of).collect())],
    )
  {
    let sorted: Option<Vec<Expr>> = order
      .iter()
      .map(|k| match k {
        Expr::Integer(k) => result_pieces.get(*k as usize - 1).cloned(),
        _ => None,
      })
      .collect();
    if let Some(sorted) = sorted {
      result_pieces = sorted;
    }
  }
  let pw = call(
    "Piecewise",
    vec![Expr::List(result_pieces.into()), Expr::Integer(0)],
  );
  Some(Some(
    crate::evaluator::evaluate_expr_to_expr(&pw).unwrap_or(pw),
  ))
}

/// Resolve a Piecewise condition into a list of disjoint intervals for `var`.
/// An `Or` of interval conditions yields one interval per alternative; it
/// gives up (`None`) when the alternatives overlap, since summing them would
/// double count. Any other condition is a single interval.
fn piecewise_condition_intervals(
  cond: &Expr,
  var: &str,
) -> Option<Vec<(Option<Expr>, Option<Expr>)>> {
  let alternatives: Vec<&Expr> = match cond {
    Expr::FunctionCall { name, args } if name == "Or" => args.iter().collect(),
    Expr::BinaryOp {
      op: BinaryOperator::Or,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return Some(vec![piecewise_condition_bounds(cond, var)?]),
  };
  let mut intervals = Vec::new();
  for alt in alternatives {
    intervals.extend(piecewise_condition_intervals(alt, var)?);
  }
  let f = |e: &Option<Expr>, default: f64| match e {
    None => Some(default),
    Some(e) => crate::functions::math_ast::try_eval_to_f64_with_infinity(e),
  };
  let mut keyed = Vec::with_capacity(intervals.len());
  for iv in &intervals {
    keyed.push((f(&iv.0, f64::NEG_INFINITY)?, f(&iv.1, f64::INFINITY)?));
  }
  let mut order: Vec<usize> = (0..keyed.len()).collect();
  order.sort_by(|&a, &b| keyed[a].0.total_cmp(&keyed[b].0));
  if order.windows(2).any(|w| keyed[w[0]].1 > keyed[w[1]].0) {
    return None;
  }
  Some(order.into_iter().map(|i| intervals[i].clone()).collect())
}

/// Resolve a Piecewise condition into an interval `(lower, upper)` for `var`,
/// where `None` on a side means unbounded. Understands single comparisons,
/// uniform chained comparisons (`a < x < b`), the `Inequality[…]` form,
/// `Abs[x] < c`, and `And` intersections.
fn piecewise_condition_bounds(
  cond: &Expr,
  var: &str,
) -> Option<(Option<Expr>, Option<Expr>)> {
  let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var);
  let is_abs_var = |e: &Expr| {
    matches!(e,
    Expr::FunctionCall { name, args }
      if name == "Abs" && args.len() == 1 && is_var(&args[0]))
  };
  let less =
    |o: ComparisonOp| matches!(o, ComparisonOp::Less | ComparisonOp::LessEqual);
  let greater = |o: ComparisonOp| {
    matches!(o, ComparisonOp::Greater | ComparisonOp::GreaterEqual)
  };
  match cond {
    Expr::Identifier(t) if t == "True" => Some((None, None)),
    Expr::Comparison {
      operands,
      operators,
    } if operators.len() == 1 && operands.len() == 2 => {
      let op = operators[0];
      // Abs[x] < c / <= c -> (-c, c).
      if is_abs_var(&operands[0]) && less(op) {
        let c = operands[1].clone();
        return Some((Some(negate_bound(&c)), Some(c)));
      }
      if is_abs_var(&operands[1]) && greater(op) {
        let c = operands[0].clone();
        return Some((Some(negate_bound(&c)), Some(c)));
      }
      // var OP c, or c OP var (flip the operator).
      let (op, other) = if is_var(&operands[0]) {
        (op, operands[1].clone())
      } else if is_var(&operands[1]) {
        (flip_comparison_op(op), operands[0].clone())
      } else {
        return None;
      };
      if greater(op) {
        Some((Some(other), None))
      } else if less(op) {
        Some((None, Some(other)))
      } else {
        None
      }
    }
    // a < x < b (uniform chained comparison).
    Expr::Comparison {
      operands,
      operators,
    } if operators.len() == 2
      && operands.len() == 3
      && is_var(&operands[1]) =>
    {
      let (o1, o2) = (operators[0], operators[1]);
      if less(o1) && less(o2) {
        Some((Some(operands[0].clone()), Some(operands[2].clone())))
      } else if greater(o1) && greater(o2) {
        Some((Some(operands[2].clone()), Some(operands[0].clone())))
      } else {
        None
      }
    }
    // Inequality[a, op1, x, op2, b] (mixed operators).
    Expr::FunctionCall { name, args }
      if name == "Inequality" && args.len() == 5 && is_var(&args[2]) =>
    {
      let o1 = comparison_op_from_symbol(&args[1])?;
      let o2 = comparison_op_from_symbol(&args[3])?;
      if less(o1) && less(o2) {
        Some((Some(args[0].clone()), Some(args[4].clone())))
      } else {
        None
      }
    }
    // And[…] / a && b: intersect the bounds.
    Expr::FunctionCall { name, args } if name == "And" => {
      let mut lo: Option<Expr> = None;
      let mut hi: Option<Expr> = None;
      for c in args {
        let (l, h) = piecewise_condition_bounds(c, var)?;
        lo = intersect_bound(lo, l, true)?;
        hi = intersect_bound(hi, h, false)?;
      }
      Some((lo, hi))
    }
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => {
      let (l1, h1) = piecewise_condition_bounds(left, var)?;
      let (l2, h2) = piecewise_condition_bounds(right, var)?;
      Some((
        intersect_bound(l1, l2, true)?,
        intersect_bound(h1, h2, false)?,
      ))
    }
    // Comparisons in which `var` appears linearly (`0 <= 2 - x <= 1`).
    Expr::Comparison { .. } => {
      let (lowers, uppers) = linear_comparison_bounds(cond, var)?;
      let mut lo: Option<Expr> = None;
      let mut hi: Option<Expr> = None;
      for l in lowers {
        lo = intersect_bound(lo, Some(l), true)?;
      }
      for h in uppers {
        hi = intersect_bound(hi, Some(h), false)?;
      }
      Some((lo, hi))
    }
    _ => None,
  }
}

/// The lower and upper bounds on `var` of a (possibly chained) comparison
/// in which `var` appears linearly with a numeric coefficient: each link
/// `l op r` is `c var + d op 0`, so `var op -d/c` (flipped for `c < 0`).
fn linear_comparison_bounds(
  cond: &Expr,
  var: &str,
) -> Option<(Vec<Expr>, Vec<Expr>)> {
  let Expr::Comparison {
    operands,
    operators,
  } = cond
  else {
    return None;
  };
  let eval = |name: &str, args: Vec<Expr>| {
    crate::evaluator::evaluate_function_call_ast(name, &args).ok()
  };
  let (mut lowers, mut uppers) = (Vec::new(), Vec::new());
  for (k, op) in operators.iter().enumerate() {
    let less = matches!(op, ComparisonOp::Less | ComparisonOp::LessEqual);
    let greater =
      matches!(op, ComparisonOp::Greater | ComparisonOp::GreaterEqual);
    if !less && !greater {
      return None;
    }
    let d = eval(
      "Expand",
      vec![call(
        "Subtract",
        vec![operands[k].clone(), operands[k + 1].clone()],
      )],
    )?;
    if !matches!(
      eval("Exponent", vec![d.clone(), id_expr(var)])?,
      Expr::Integer(1)
    ) {
      return None;
    }
    let c = eval(
      "Coefficient",
      vec![d.clone(), id_expr(var), Expr::Integer(1)],
    )?;
    let cv = crate::functions::math_ast::try_eval_to_f64(&c)?;
    if cv == 0.0 {
      return None;
    }
    let rest = eval(
      "Expand",
      vec![call(
        "Subtract",
        vec![d.clone(), times2(c.clone(), id_expr(var))],
      )],
    )?;
    if !is_constant_wrt(&rest, var) {
      return None;
    }
    // Expanded, so the bound is a canonical sum (`Together` may hand back a
    // raw quotient).
    let bound = eval(
      "Expand",
      vec![call(
        "Times",
        vec![
          Expr::Integer(-1),
          rest,
          call("Power", vec![c, Expr::Integer(-1)]),
        ],
      )],
    )?;
    // `c var + d < 0`: an upper bound for positive `c`.
    if less == (cv > 0.0) {
      uppers.push(bound);
    } else {
      lowers.push(bound);
    }
  }
  Some((lowers, uppers))
}

/// Negate a numeric bound expression (`c` -> `-c`), keeping integers exact.
fn negate_bound(c: &Expr) -> Expr {
  match c {
    Expr::Integer(n) => Expr::Integer(-n),
    _ => neg1(c.clone()),
  }
}

fn flip_comparison_op(op: ComparisonOp) -> ComparisonOp {
  use ComparisonOp as C;
  match op {
    C::Less => C::Greater,
    C::LessEqual => C::GreaterEqual,
    C::Greater => C::Less,
    C::GreaterEqual => C::LessEqual,
    other => other,
  }
}

fn comparison_op_from_symbol(e: &Expr) -> Option<ComparisonOp> {
  use ComparisonOp as C;
  match e {
    Expr::Identifier(s) => match s.as_str() {
      "Less" => Some(C::Less),
      "LessEqual" => Some(C::LessEqual),
      "Greater" => Some(C::Greater),
      "GreaterEqual" => Some(C::GreaterEqual),
      _ => None,
    },
    _ => None,
  }
}

/// Combine two interval bounds on the same side, keeping the tighter one
/// (larger for the lower bound, smaller for the upper). `None` means unbounded.
fn intersect_bound(
  a: Option<Expr>,
  b: Option<Expr>,
  is_lower: bool,
) -> Option<Option<Expr>> {
  match (a, b) {
    (None, x) | (x, None) => Some(x),
    (Some(a), Some(b)) => {
      let af = crate::functions::math_ast::try_eval_to_f64_with_infinity(&a)?;
      let bf = crate::functions::math_ast::try_eval_to_f64_with_infinity(&b)?;
      let pick_a = if is_lower { af >= bf } else { af <= bf };
      Some(Some(if pick_a { a } else { b }))
    }
  }
}

/// Clip an integration bound against a condition bound, returning the tighter.
/// `is_lower` picks the larger of the two for a lower bound (smaller for upper).
fn tighter_definite_bound(
  int_bound: &Expr,
  cond_bound: Option<&Expr>,
  is_lower: bool,
  bound_f64: &dyn Fn(&Expr) -> Option<f64>,
) -> Option<Expr> {
  match cond_bound {
    None => Some(int_bound.clone()),
    Some(c) => {
      let ib = bound_f64(int_bound)?;
      let cb = bound_f64(c)?;
      let pick_int = if is_lower { ib >= cb } else { ib <= cb };
      Some(if pick_int {
        int_bound.clone()
      } else {
        c.clone()
      })
    }
  }
}

/// True if `expr` contains a `FunctionCall` with the given head anywhere.
fn expr_mentions_head(expr: &Expr, head: &str) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      name == head || args.iter().any(|a| expr_mentions_head(a, head))
    }
    Expr::BinaryOp { left, right, .. } => {
      expr_mentions_head(left, head) || expr_mentions_head(right, head)
    }
    Expr::UnaryOp { operand, .. } => expr_mentions_head(operand, head),
    Expr::List(items) => items.iter().any(|a| expr_mentions_head(a, head)),
    _ => false,
  }
}

/// Check if an expression contains a Piecewise function call anywhere.
fn contains_piecewise(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      if name == "Piecewise" {
        return true;
      }
      args.iter().any(contains_piecewise)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_piecewise(left) || contains_piecewise(right)
    }
    Expr::UnaryOp { operand, .. } => contains_piecewise(operand),
    _ => false,
  }
}

/// Extract (numerator, denominator) from a canonicalized Times expression.
/// Recognizes patterns like Times[Power[den, -1], num] or
/// Times[num, Power[den, -1]] including multi-factor products.
fn extract_quotient_from_times(expr: &Expr) -> Option<(Expr, Expr)> {
  let factors: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return None,
  };

  // Find Power[something, -1] factor(s) — those form the denominator
  let mut den_factors: Vec<Expr> = Vec::new();
  let mut num_factors: Vec<Expr> = Vec::new();

  for factor in &factors {
    // Check for Power[base, negative_integer] — these represent 1/base^|n|
    let inverse_base = match factor {
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(n) if *n < 0) =>
      {
        if let Expr::Integer(n) = &args[1] {
          if *n == -1 {
            Some(args[0].clone())
          } else {
            // Power[base, -k] → denominator is Power[base, k]
            Some(pow(args[0].clone(), Expr::Integer(-*n)))
          }
        } else {
          None
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(n) if *n < 0) => {
        if let Expr::Integer(n) = right.as_ref() {
          if *n == -1 {
            Some(left.as_ref().clone())
          } else {
            Some(pow2(*left.clone(), Expr::Integer(-*n)))
          }
        } else {
          None
        }
      }
      _ => None,
    };

    if let Some(den) = inverse_base {
      den_factors.push(den);
    } else {
      num_factors.push((*factor).clone());
    }
  }

  if den_factors.is_empty() {
    return None; // No denominator found
  }

  let numerator = if num_factors.len() == 1 {
    num_factors.pop().unwrap()
  } else if num_factors.is_empty() {
    Expr::Integer(1)
  } else {
    times(num_factors)
  };

  let denominator = if den_factors.len() == 1 {
    den_factors.pop().unwrap()
  } else {
    times(den_factors)
  };

  Some((numerator, denominator))
}

/// Evaluate an expression numerically at var = point + delta
fn eval_near_point(
  expr: &Expr,
  var: &str,
  point: &Expr,
  delta: f64,
) -> Option<f64> {
  let point_val = crate::functions::math_ast::try_eval_to_f64(point)?;
  let val_at = point_val + delta;
  let subst =
    crate::syntax::substitute_variable(expr, var, &Expr::Real(val_at));
  let result = crate::evaluator::evaluate_expr_to_expr(&subst).ok()?;
  crate::functions::math_ast::try_eval_to_f64(&result)
}

/// Compute a one-sided limit numerically by evaluating at points approaching x0
/// For a one-sided limit, cross-check the direct-substitution value against the
/// numerical one-sided limit. They agree when the function is continuous at the
/// point (return the exact `direct`); they disagree at a jump discontinuity
/// (e.g. Floor, Ceiling, Sign, UnitStep, FractionalPart), where the one-sided
/// limit — not the value at the point — is the answer, so return the numerical
/// result. Continuous cases keep their exact (possibly symbolic) form.
/// Heads that introduce a jump discontinuity (the function is piecewise
/// constant or otherwise steps). A two-sided limit at such a step does not
/// exist even though direct substitution returns a finite value.
fn contains_jump_discontinuous_head(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Floor"
          | "Ceiling"
          | "Round"
          | "IntegerPart"
          | "FractionalPart"
          | "Sign"
          | "RealSign"
          | "UnitStep"
          | "HeavisideTheta"
          | "Mod"
          | "Quotient"
          | "KroneckerDelta"
          | "DiscreteDelta"
          | "Boole"
      ) || args.iter().any(contains_jump_discontinuous_head)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_jump_discontinuous_head(left)
        || contains_jump_discontinuous_head(right)
    }
    Expr::UnaryOp { operand, .. } => contains_jump_discontinuous_head(operand),
    _ => false,
  }
}

fn reconcile_one_sided_direct(
  direct: Expr,
  expr: &Expr,
  var_name: &str,
  point: &Expr,
  direction: LimitDirection,
) -> Expr {
  if matches!(direction, LimitDirection::TwoSided) {
    // A finite value from direct substitution is the wrong answer when the
    // expression steps at the point: Limit[Floor[x], x -> 2] is Indeterminate
    // (left -> 1, right -> 2), not Floor[2] = 2. Detect a genuine jump by
    // comparing the two one-sided numerical limits; only override when both
    // sides resolve numerically and clearly disagree.
    if contains_jump_discontinuous_head(expr)
      && let Some(below) = numerical_one_sided_limit(
        expr,
        var_name,
        point,
        LimitDirection::FromBelow,
      )
      && let Some(above) = numerical_one_sided_limit(
        expr,
        var_name,
        point,
        LimitDirection::FromAbove,
      )
      && let (Some(lo), Some(hi)) = (
        crate::functions::math_ast::try_eval_to_f64(&below),
        crate::functions::math_ast::try_eval_to_f64(&above),
      )
      && lo.is_finite()
      && hi.is_finite()
      && (lo - hi).abs() > 1e-6 * (1.0 + lo.abs().max(hi.abs()))
    {
      return id_expr("Indeterminate");
    }
    return direct;
  }
  let d_f = match crate::functions::math_ast::try_eval_to_f64(&direct) {
    Some(v) if v.is_finite() => v,
    _ => return direct,
  };
  let Some(num) = numerical_one_sided_limit(expr, var_name, point, direction)
  else {
    return direct;
  };
  let n_f = match crate::functions::math_ast::try_eval_to_f64(&num) {
    Some(v) if v.is_finite() => v,
    _ => return direct,
  };
  let tol = 1e-4 * (1.0 + d_f.abs());
  if (d_f - n_f).abs() <= tol {
    direct
  } else {
    num
  }
}

fn numerical_one_sided_limit(
  expr: &Expr,
  var_name: &str,
  point: &Expr,
  direction: LimitDirection,
) -> Option<Expr> {
  let sign = match direction {
    LimitDirection::FromAbove => 1.0,
    LimitDirection::FromBelow => -1.0,
    LimitDirection::TwoSided => return None,
  };

  // Evaluate at decreasing distances from the point
  let deltas = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12];
  let mut vals = Vec::new();
  for &d in &deltas {
    let v = eval_near_point(expr, var_name, point, sign * d)?;
    if v.is_nan() {
      return None;
    }
    vals.push(v);
  }

  // Check for immediate infinity (even at the first sample point)
  if vals.iter().any(|v| v.is_infinite()) {
    // Determine sign from the first non-infinite value, or from the infinite ones
    let sign_positive = vals
      .iter()
      .find(|v| !v.is_infinite())
      .map_or_else(|| vals[0].is_sign_positive(), |v| *v > 0.0);
    if sign_positive {
      return Some(id_expr("Infinity"));
    }
    return Some(neg1(id_expr("Infinity")));
  }

  // Check if the values are monotonically diverging (sign consistent, magnitude increasing)
  let all_positive = vals.iter().all(|&v| v > 0.0);
  let all_negative = vals.iter().all(|&v| v < 0.0);
  let magnitudes_increasing = vals.windows(2).all(|w| w[1].abs() > w[0].abs());

  if magnitudes_increasing && (all_positive || all_negative) {
    // Check that the growth is unbounded (magnitude at least doubles over the range)
    if vals.last().unwrap().abs() > 2.0 * vals.first().unwrap().abs() {
      if all_positive {
        return Some(id_expr("Infinity"));
      }
      return Some(neg1(id_expr("Infinity")));
    }
  }

  // Check convergence to a finite value
  let last = *vals.last().unwrap();
  let second_last = vals[vals.len() - 2];
  let diff = (last - second_last).abs();
  let scale = last.abs().max(second_last.abs()).max(1e-15);
  if diff / scale < 0.01 || diff < 1e-10 {
    // Converging — determine the value
    let rounded = last.round();
    if (last - rounded).abs() < 1e-6 {
      return Some(Expr::Integer(rounded as i128));
    }
    // Check for known constants
    if (last - std::f64::consts::E).abs() < 1e-4 {
      return Some(const_expr("E"));
    }
    if (last - std::f64::consts::PI).abs() < 1e-4 {
      return Some(const_expr("Pi"));
    }
    // A rational multiple of Pi with a small denominator — the one-sided
    // values of ArcTan, ArcCot and friends at their jumps (`ArcCot[x]` from
    // below 0 is `-Pi/2`).
    let in_pi = last / std::f64::consts::PI;
    for q in 2..=12i128 {
      let p = (in_pi * q as f64).round();
      if p != 0.0 && (in_pi * q as f64 - p).abs() < 1e-9 * q as f64 {
        return crate::evaluator::evaluate_expr_to_expr(&call(
          "Times",
          vec![
            call("Rational", vec![Expr::Integer(p as i128), Expr::Integer(q)]),
            const_expr("Pi"),
          ],
        ))
        .ok();
      }
    }
    return Some(Expr::Real(last));
  }

  None
}

/// Compute a two-sided limit numerically by checking both sides agree
fn numerical_two_sided_limit(
  expr: &Expr,
  var_name: &str,
  point: &Expr,
) -> Option<Expr> {
  let from_above =
    numerical_one_sided_limit(expr, var_name, point, LimitDirection::FromAbove);
  let from_below =
    numerical_one_sided_limit(expr, var_name, point, LimitDirection::FromBelow);

  match (from_above, from_below) {
    (Some(a), Some(b)) => {
      // Check if both sides agree
      let a_val = crate::functions::math_ast::try_eval_to_f64(&a);
      let b_val = crate::functions::math_ast::try_eval_to_f64(&b);
      if let (Some(av), Some(bv)) = (a_val, b_val) {
        let diff = (av - bv).abs();
        let scale = av.abs().max(bv.abs()).max(1e-15);
        if diff / scale < 0.01 || diff < 1e-10 {
          // Both sides converge to the same value
          return Some(a);
        }
        // Sides disagree — indeterminate
        Some(id_expr("Indeterminate"))
      } else {
        // At least one side is infinite — check if they match symbolically
        let a_str = expr_to_string(&a);
        let b_str = expr_to_string(&b);
        if a_str == b_str {
          return Some(a);
        }
        // Different infinities — indeterminate
        Some(id_expr("Indeterminate"))
      }
    }
    _ => None,
  }
}

thread_local! {
  static LIMIT_PRODUCT_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// How a single factor of a product behaves at the limit point.
enum FactorAtPoint {
  Zero,
  Infinite,
  Finite,
  Unknown,
}

/// Substitute `var -> point` into `factor` and classify the resulting value.
fn classify_factor_at(factor: &Expr, var: &str, point: &Expr) -> FactorAtPoint {
  let subst = crate::syntax::substitute_variable(factor, var, point);
  let saved = crate::snapshot_warnings();
  crate::push_quiet();
  let res = crate::evaluator::evaluate_expr_to_expr(&subst);
  crate::pop_quiet();
  crate::restore_warnings(saved);
  let Ok(val) = res else {
    return FactorAtPoint::Unknown;
  };
  if matches!(&val, Expr::Integer(0))
    || matches!(&val, Expr::Real(f) if *f == 0.0)
  {
    FactorAtPoint::Zero
  } else if is_infinity(&val)
    || is_negative_infinity(&val)
    || matches!(&val, Expr::Identifier(n) if n == "ComplexInfinity")
    || matches!(&val, Expr::FunctionCall { name, .. } if name == "DirectedInfinity")
  {
    FactorAtPoint::Infinite
  } else if matches!(&val, Expr::Identifier(n) if n == "Indeterminate") {
    FactorAtPoint::Unknown
  } else if crate::functions::math_ast::try_eval_to_f64(&val)
    .is_some_and(|x| x != 0.0)
    || matches!(&val, Expr::Constant(_))
    || is_numeric_complex_constant(&val)
  {
    FactorAtPoint::Finite
  } else {
    FactorAtPoint::Unknown
  }
}

/// Build a Times of the given factors (or the single factor / 1).
fn product_of(mut factors: Vec<Expr>) -> Expr {
  match factors.len() {
    0 => Expr::Integer(1),
    1 => factors.pop().unwrap(),
    _ => times(factors),
  }
}

/// Resolve a `0 * Infinity` indeterminate product at a finite point.
///
/// Splits the product into the factor(s) diverging to infinity (`N`) and the
/// remaining factors that go to zero/finite values (`D`), then evaluates the
/// equivalent `Limit[N / (1/D)]` (an Infinity/Infinity form) via one L'Hopital
/// step. Returns `None` when the expression is not a clean `0 * Infinity`
/// product, so the caller can fall back to the numerical path.
fn limit_zero_times_infinity(
  expr: &Expr,
  var: &str,
  point: &Expr,
  rule_arg: &Expr,
) -> Option<Expr> {
  let factors: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().cloned().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left.as_ref().clone(), right.as_ref().clone()],
    _ => return None,
  };
  if factors.len() < 2 {
    return None;
  }

  let mut inf_factors: Vec<Expr> = Vec::new();
  let mut rest_factors: Vec<Expr> = Vec::new();
  let mut saw_zero = false;
  for f in &factors {
    match classify_factor_at(f, var, point) {
      FactorAtPoint::Infinite => inf_factors.push(f.clone()),
      FactorAtPoint::Zero => {
        saw_zero = true;
        rest_factors.push(f.clone());
      }
      FactorAtPoint::Finite => rest_factors.push(f.clone()),
      FactorAtPoint::Unknown => return None,
    }
  }
  // Only a genuine 0 * Infinity form qualifies.
  if !saw_zero || inf_factors.is_empty() || rest_factors.is_empty() {
    return None;
  }

  // Guard against pathological unbounded recursion.
  let depth = LIMIT_PRODUCT_DEPTH.with(std::cell::Cell::get);
  if depth >= 12 {
    return None;
  }

  // N = (product of diverging factors), D = (product of the rest, which
  // includes the vanishing factor so D -> 0). A product N * D can be rewritten
  // as a quotient two ways, and the choice decides whether one L'Hopital step
  // resolves it or the derivatives blow up:
  //   * 0/0 form:        D / (1/N)   — differentiate D (the zero) over 1/N
  //   * Infinity/Inf:    N / (1/D)   — differentiate N (the divergence) over 1/D
  // The 0/0 orientation is tried first: for e.g. Tan[Pi x/2] Log[2-x] it gives
  // Log[2-x] / Cot[Pi x/2], which resolves in one step to 2/Pi, whereas the
  // Infinity/Infinity orientation differentiates Tan into ever-larger Sec/Log
  // powers that never resolve. The original orientation is kept as a fallback
  // for forms the 0/0 one cannot close.
  let inf_part = product_of(inf_factors);
  let rest_part = product_of(rest_factors);

  // Build `d/dx[num] / d/dx[1/den]` (one L'Hopital step on `num / (1/den)`),
  // then recurse. Returns None if the step doesn't resolve or blows up.
  let try_orientation = |num: &Expr, den: &Expr| -> Option<Expr> {
    let recip = div2(Expr::Integer(1), den.clone());
    let dn = differentiate(num, var).ok()?;
    let d_recip = differentiate(&recip, var).ok()?;
    // Evaluate (not just `simplify`) the quotient so fractional/negative powers
    // recombine — e.g. (1/x)/(-1/2 x^(-3/2)) collapses to -2 Sqrt[x], which the
    // recursive Limit can then resolve by direct substitution.
    let quotient = div2(dn, d_recip);
    let new_expr =
      crate::evaluator::evaluate_expr_to_expr(&quotient).unwrap_or(quotient);
    // Skip an orientation whose derivative ratio has already blown up.
    if expr_node_count_capped(&new_expr, 160) >= 160 {
      return None;
    }
    LIMIT_PRODUCT_DEPTH.with(|d| d.set(depth + 1));
    let result = limit_ast(&[new_expr, rule_arg.clone()]);
    LIMIT_PRODUCT_DEPTH.with(|d| d.set(depth));
    match result {
      Ok(val) if !matches!(&val, Expr::FunctionCall { name, .. } if name == "Limit") => {
        Some(val)
      }
      _ => None,
    }
  };

  try_orientation(&rest_part, &inf_part)
    .or_else(|| try_orientation(&inf_part, &rest_part))
}

thread_local! {
  static LIMIT_POWER_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
  static LIMIT_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// RAII guard that decrements the global `limit_ast` recursion counter on every
/// exit path. Bounds repeated L'Hôpital / product-rewrite recursion so a
/// pathological limit (e.g. `Limit[Tan[Pi x/2] Log[2 - x], x -> 1]`, whose
/// derivatives grow without ever resolving) returns unevaluated instead of
/// hanging.
struct LimitDepthGuard;
impl Drop for LimitDepthGuard {
  fn drop(&mut self) {
    LIMIT_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
  }
}

/// Total node count of an expression, capped at `limit` (returns early once the
/// cap is reached). Used to detect L'Hôpital derivative blow-up cheaply.
pub(crate) fn expr_node_count_capped(expr: &Expr, limit: usize) -> usize {
  fn go(expr: &Expr, count: &mut usize, limit: usize) {
    if *count >= limit {
      return;
    }
    *count += 1;
    match expr {
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        for a in args {
          go(a, count, limit);
        }
      }
      Expr::BinaryOp { left, right, .. } => {
        go(left, count, limit);
        go(right, count, limit);
      }
      Expr::UnaryOp { operand, .. } => go(operand, count, limit),
      Expr::Rule {
        pattern,
        replacement,
      } => {
        go(pattern, count, limit);
        go(replacement, count, limit);
      }
      _ => {}
    }
  }
  let mut count = 0;
  go(expr, &mut count, limit);
  count
}

/// True for a (resolved) limit value that is `±Infinity`, `ComplexInfinity`, or
/// a `DirectedInfinity[...]` — but NOT `Indeterminate`. Used to classify the
/// exponent/base of a power-form limit.
fn is_infinite_value(expr: &Expr) -> bool {
  is_infinity(expr)
    || is_negative_infinity(expr)
    || matches!(expr, Expr::Identifier(name) if name == "ComplexInfinity")
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "DirectedInfinity")
}

/// Numerically check that `result` is the limit of `fg` (a power `f^g`) as
/// `var -> point`, by sampling `fg` just off the point and comparing. Used to
/// guard the symbolic power-form transform against a mis-evaluated inner limit:
/// only a result that agrees with the actual values near the point is accepted.
fn power_limit_matches_numerically(
  fg: &Expr,
  result: &Expr,
  var: &str,
  point: &Expr,
) -> bool {
  let x0 = match crate::functions::math_ast::try_eval_to_f64(point) {
    Some(v) if v.is_finite() => v,
    _ => return false,
  };
  let target = match crate::functions::math_ast::try_eval_to_f64(result) {
    Some(v) if v.is_finite() => v,
    _ => return false,
  };
  let tol = 0.03 * (1.0 + target.abs()) + 1e-9;
  for &delta in &[1e-5_f64, -1e-5, 1e-4, -1e-4] {
    let sample = Expr::Real(x0 + delta);
    let sub = crate::syntax::substitute_variable(fg, var, &sample);
    if let Some(v) = crate::functions::math_ast::try_eval_to_f64(&sub)
      && v.is_finite()
      && (v - target).abs() <= tol
    {
      return true;
    }
  }
  false
}

/// Resolve an indeterminate power-form limit `Limit[f^g, x -> x0]`. The forms
/// `0^0`, `1^Infinity`, and `Infinity^0` are indeterminate; for each, the limit
/// equals `Exp[Limit[g * Log[f], x -> x0]]`. The base/exponent sub-limits are
/// classified (with `Indeterminate` treated as a possibly-infinite candidate,
/// since Woxi returns Indeterminate for e.g. `Limit[1/x, x -> 0]`), and the
/// transformed result is accepted only after a numerical cross-check so a
/// mis-evaluated inner limit can never produce a wrong answer. Returns None
/// when `expr` is not a power, the form is not a candidate, the transformed
/// limit is not finite, or the numerical check fails.
fn limit_power_form(
  args: &[Expr],
  var_name: &str,
  point: &Expr,
) -> Option<Expr> {
  let (base, exp) = match &args[0] {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => ((**left).clone(), (**right).clone()),
    Expr::FunctionCall { name, args: pargs }
      if name == "Power" && pargs.len() == 2 =>
    {
      (pargs[0].clone(), pargs[1].clone())
    }
    _ => return None,
  };

  // Guard against unbounded re-entry (the transformed limit is itself a Limit).
  let depth = LIMIT_POWER_DEPTH.with(std::cell::Cell::get);
  if depth > 4 {
    return None;
  }

  // Build inner-limit argument lists that preserve the point (and direction).
  let inner_args = |e: Expr| {
    let mut v = vec![e, args[1].clone()];
    if args.len() == 3 {
      v.push(args[2].clone());
    }
    v
  };

  LIMIT_POWER_DEPTH.with(|d| d.set(depth + 1));
  let base_lim = limit_ast(&inner_args(base.clone()));
  let exp_lim = limit_ast(&inner_args(exp.clone()));
  LIMIT_POWER_DEPTH.with(|d| d.set(depth));

  let (Ok(base_lim), Ok(exp_lim)) = (base_lim, exp_lim) else {
    return None;
  };

  let is_indet = |e: &Expr| matches!(e, Expr::Identifier(n) | Expr::Constant(n) if n == "Indeterminate");
  let base_zero = matches!(&base_lim, Expr::Integer(0))
    || matches!(&base_lim, Expr::Real(f) if *f == 0.0);
  let base_one = matches!(&base_lim, Expr::Integer(1))
    || matches!(&base_lim, Expr::Real(f) if *f == 1.0);
  let base_inf = is_infinite_value(&base_lim) || is_indet(&base_lim);
  let exp_zero = matches!(&exp_lim, Expr::Integer(0))
    || matches!(&exp_lim, Expr::Real(f) if *f == 0.0);
  let exp_inf = is_infinite_value(&exp_lim) || is_indet(&exp_lim);

  // Candidate indeterminate forms: 0^0, 1^Infinity, Infinity^0.
  let candidate =
    (base_zero && exp_zero) || (base_one && exp_inf) || (base_inf && exp_zero);
  if !candidate {
    return None;
  }

  // L = Limit[g * Log[f], x -> x0]; the power limit is Exp[L].
  let g_log_f = times(vec![exp, call1("Log", base)]);
  LIMIT_POWER_DEPTH.with(|d| d.set(depth + 1));
  let l = limit_ast(&inner_args(g_log_f));
  LIMIT_POWER_DEPTH.with(|d| d.set(depth));
  let l = l.ok()?;
  if !is_finite_limit_value(&l) {
    return None;
  }

  let exp_l = call1("Exp", l);
  let result = crate::evaluator::evaluate_expr_to_expr(&exp_l).ok()?;
  if !power_limit_matches_numerically(&args[0], &result, var_name, point) {
    return None;
  }
  Some(result)
}

/// Limit[expr, x -> x0] - Compute the limit of expr as x approaches x0
/// Limit[expr, x -> x0, Direction -> "FromAbove"] - One-sided limit
/// Rewrite `Derivative[1][Abs][g]` to `Sign[g]` throughout an expression. Used
/// only inside the limit machinery: `D[Abs[x], x]` keeps the unevaluated `Abs'`
/// to match wolframscript, but over the reals `Abs'[g] = Sign[g]`, which the
/// L'Hôpital step needs to resolve quotients like `Abs[x]/x`.
fn abs_deriv_to_sign(expr: &Expr) -> Expr {
  // Detect Derivative[1][Abs][g] == CurriedCall{ CurriedCall{ Derivative[1],
  // [Abs] }, [g] }.
  if let Expr::CurriedCall { func, args } = expr
    && args.len() == 1
    && let Expr::CurriedCall {
      func: inner_func,
      args: inner_args,
    } = func.as_ref()
    && inner_args.len() == 1
    && matches!(&inner_args[0], Expr::Identifier(s) if s == "Abs")
    && let Expr::FunctionCall { name, args: order } = inner_func.as_ref()
    && name == "Derivative"
    && order.len() == 1
    && matches!(&order[0], Expr::Integer(1))
  {
    return call1("Sign", abs_deriv_to_sign(&args[0]));
  }
  match expr {
    Expr::BinaryOp { op, left, right } => {
      binop(*op, abs_deriv_to_sign(left), abs_deriv_to_sign(right))
    }
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(abs_deriv_to_sign(operand)),
    },
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(abs_deriv_to_sign).collect(),
    },
    other => other.clone(),
  }
}

/// A function head that Limit may safely substitute through: a structural or
/// arithmetic head, or any built-in function. An undefined user symbol (e.g.
/// `f`) is not — its continuity at the limit point is unknown.
fn limit_head_is_continuous_safe(name: &str) -> bool {
  matches!(
    name,
    "Plus"
      | "Times"
      | "Power"
      | "Subtract"
      | "Divide"
      | "Minus"
      | "Rational"
      | "Complex"
      | "List"
  ) || crate::evaluator::get_builtin_function_info(name).is_some()
}

/// True when `expr` applies an unknown (non-built-in) function to a
/// subexpression involving `var`, so its limit at a finite point can't be found
/// by substitution (`f[x]`, `Sin[f[x]]`, `g[x] h[x]`) — but not `f[0]`, whose
/// argument is free of `var`.
fn contains_unknown_function_of_var(expr: &Expr, var: &str) -> bool {
  use crate::functions::polynomial_ast::contains_var;
  match expr {
    Expr::FunctionCall { name, args } => {
      if !limit_head_is_continuous_safe(name)
        && args.iter().any(|a| contains_var(a, var))
      {
        return true;
      }
      args
        .iter()
        .any(|a| contains_unknown_function_of_var(a, var))
    }
    Expr::CurriedCall { func, args } => {
      contains_unknown_function_of_var(func, var)
        || args
          .iter()
          .any(|a| contains_unknown_function_of_var(a, var))
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_unknown_function_of_var(left, var)
        || contains_unknown_function_of_var(right, var)
    }
    Expr::UnaryOp { operand, .. } => {
      contains_unknown_function_of_var(operand, var)
    }
    Expr::List(items) => items
      .iter()
      .any(|i| contains_unknown_function_of_var(i, var)),
    _ => false,
  }
}

/// Whether the imaginary unit `I` occurs in `expr`.
fn expr_contains_imaginary_unit(expr: &Expr) -> bool {
  matches!(expr, Expr::Identifier(s) | Expr::Constant(s) if s == "I")
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "Complex")
    || crate::syntax::expr_children(expr)
      .into_iter()
      .any(expr_contains_imaginary_unit)
}

/// `expr` with `var` replaced by `-t` (`t` named `var$reflected`), where
/// `Log[var]` becomes `Log[t] + I Pi` and `var^p` with a non-integer `p`
/// becomes `(-1)^p t^p` — their principal values for `t > 0`. `None` when
/// `expr` has neither, so plain substitution is all a reflection would do.
///
/// Only the outermost `Limit` reflects: the strategies take many
/// sub-limits of series terms, and reflecting each of them again explodes.
fn reflect_branch_cut_terms(expr: &Expr, var: &str) -> Option<Expr> {
  if LIMIT_DEPTH.with(std::cell::Cell::get) > 1 {
    return None;
  }
  let t = Expr::Identifier(format!("{var}$reflected"));
  fn go(e: &Expr, var: &str, t: &Expr) -> Expr {
    let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var);
    match e {
      Expr::FunctionCall { name, args }
        if name == "Log" && args.len() == 1 && is_var(&args[0]) =>
      {
        return call(
          "Plus",
          vec![
            call("Log", vec![t.clone()]),
            call(
              "Times",
              vec![
                Expr::Identifier("I".to_string()),
                Expr::Constant("Pi".to_string()),
              ],
            ),
          ],
        );
      }
      _ => {}
    }
    let (base, exp) = match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (Some(left.as_ref()), Some(right.as_ref())),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (Some(&args[0]), Some(&args[1]))
      }
      _ => (None, None),
    };
    if let (Some(b), Some(p)) = (base, exp)
      && is_var(b)
      && !matches!(p, Expr::Integer(_))
      && !expr_has_var(p, var)
    {
      let p = go(p, var, t);
      return call(
        "Times",
        vec![
          call("Power", vec![Expr::Integer(-1), p.clone()]),
          call("Power", vec![t.clone(), p]),
        ],
      );
    }
    if is_var(e) {
      return call("Times", vec![Expr::Integer(-1), t.clone()]);
    }
    crate::syntax::map_children(e, &|c| go(c, var, t))
  }
  fn has_cut_term(e: &Expr, var: &str) -> bool {
    let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var);
    let here = match e {
      Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
        is_var(&args[0])
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => is_var(left) && !matches!(right.as_ref(), Expr::Integer(_)),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        is_var(&args[0]) && !matches!(&args[1], Expr::Integer(_))
      }
      _ => false,
    };
    here
      || crate::syntax::expr_children(e)
        .into_iter()
        .any(|c| has_cut_term(c, var))
  }
  if !has_cut_term(expr, var) {
    return None;
  }
  Some(go(expr, var, &t))
}

pub fn limit_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Limit[f, {x1 -> a1, …, xn -> an}] is the nested limit
  // lim_{x1 -> a1} ⋯ lim_{xn -> an} f: the last rule is taken first.
  if let Some(Expr::List(rules)) = args.get(1)
    && !rules.is_empty()
    && rules.iter().all(|r| matches!(r, Expr::Rule { .. }))
  {
    let mut current = args[0].clone();
    for rule in rules.iter().rev() {
      let mut step_args = vec![current, rule.clone()];
      step_args.extend(args[2..].iter().cloned());
      current = limit_ast(&step_args)?;
      if matches!(&current, Expr::FunctionCall { name, .. } if name == "Limit")
      {
        return Ok(unevaluated("Limit", args));
      }
    }
    return Ok(current);
  }
  let result = limit_strategies(args)?;
  // Several strategies recurse on a *rewritten* expression — a L'Hôpital
  // derivative ratio, an asymptotic expansion of HarmonicNumber or Gamma, a
  // reciprocal-trig rewrite — and hand back whatever the recursion returned.
  // When none of them resolves, the echo has to be the caller's own input:
  // `Limit[(x + Sqrt[x])/(x - Sqrt[x]), x -> 0]` must not come back as
  // `Limit[(1 + 1/(2 Sqrt[x]))/(1 - 1/(2 Sqrt[x])), x -> 0]`.
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Limit")
    && args.len() >= 2
  {
    return Ok(unevaluated("Limit", args));
  }
  Ok(result)
}

fn limit_strategies(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Limit expects 2 or 3 arguments".into(),
    ));
  }

  // Bound recursion: repeated L'Hôpital / product rewrites can differentiate an
  // expression that never resolves, exploding its size. Past the bound, return
  // the call unevaluated rather than hanging.
  let cur_depth = LIMIT_DEPTH.with(std::cell::Cell::get);
  if cur_depth > 16 {
    return Ok(unevaluated("Limit", args));
  }
  LIMIT_DEPTH.with(|d| d.set(cur_depth + 1));
  let _depth_guard = LimitDepthGuard;

  // Parse optional Direction from 3rd argument
  let direction = if args.len() == 3 {
    parse_direction(&args[2]).unwrap_or(LimitDirection::TwoSided)
  } else {
    LimitDirection::TwoSided
  };

  // Second argument must be a Rule: x -> x0
  let (var_name, point) = match &args[1] {
    Expr::Rule {
      pattern,
      replacement,
    } => {
      let name = match pattern.as_ref() {
        Expr::Identifier(n) => n.clone(),
        _ => {
          return Ok(unevaluated("Limit", args));
        }
      };
      (name, replacement.as_ref().clone())
    }
    _ => {
      return Ok(unevaluated("Limit", args));
    }
  };

  // The limit of an expression that doesn't involve the limit variable is the
  // expression itself (Limit[Log[a], x -> 0] = Log[a], at any point).
  if !crate::functions::polynomial_ast::contains_var(&args[0], &var_name) {
    return Ok(args[0].clone());
  }

  // A limit whose expression applies an unknown (undefined) function to
  // something involving the limit variable stays unevaluated: the function
  // could be discontinuous at the point, so wolframscript does not substitute.
  // Limit[f[x], x -> 0] is kept, but Limit[f[0] + x, x -> 0] = f[0] (the f[0]
  // argument is a var-free constant, so only the `+ x` term is substituted).
  if contains_unknown_function_of_var(&args[0], &var_name) {
    return Ok(unevaluated("Limit", args));
  }

  // Handle limits at Infinity
  if is_infinity(&point) || is_negative_infinity(&point) {
    // Replace HarmonicNumber[g] (g -> +Infinity) by its asymptotic expansion so
    // the limit resolves symbolically instead of the numeric fallback summing
    // HarmonicNumber at a huge probe value (astronomically slow — a hang).
    if is_infinity(&point)
      && let Some(rewritten) = rewrite_harmonic_asymptotic(&args[0], &var_name)
    {
      // Evaluate first so canceling Log terms (e.g. Log[n] - Log[n]) collapse
      // before the limit is taken.
      let collapsed = crate::evaluator::evaluate_expr_to_expr(&rewritten)
        .unwrap_or(rewritten);
      return limit_ast(&[collapsed, args[1].clone()]);
    }
    // Factorials, Gamma and Fibonacci/Lucas numbers in multiplicative
    // positions take their leading asymptotic forms; PowerExpand then
    // separates the (g/E)^g powers (g > 0 at +Infinity) so they cancel
    // against the rest of the product.
    // Gamma ratios that FunctionExpand collapses exactly
    // (Gamma[x + 1]/Gamma[x] -> x) are taken in that form first.
    if is_infinity(&point) && expr_contains_head(&args[0], "Gamma") {
      let expanded = crate::evaluator::evaluate_expr_to_expr(&call(
        "FunctionExpand",
        vec![args[0].clone()],
      ))?;
      if !expr_contains_head(&expanded, "Gamma") {
        return limit_ast(&[expanded, args[1].clone()]);
      }
    }
    if is_infinity(&point)
      && let Some(rewritten) =
        rewrite_multiplicative_asymptotic(&args[0], &var_name)
    {
      let expanded = crate::evaluator::evaluate_expr_to_expr(&call1(
        "PowerExpand",
        rewritten.clone(),
      ))
      .unwrap_or(rewritten);
      return limit_ast(&[expanded, args[1].clone()]);
    }
    let result = limit_at_infinity(&args[0], &var_name, &point)?;
    let unresolved = |r: &Expr| matches!(r, Expr::FunctionCall { name, .. } if name == "Limit");
    // At -Infinity, Log[x] and x^p (p not an integer) are on their branch
    // cut: with x = -t, t -> Infinity, they are Log[t] + I Pi and
    // (-1)^p t^p.
    if unresolved(&result)
      && is_negative_infinity(&point)
      && let Some(reflected) = reflect_branch_cut_terms(&args[0], &var_name)
    {
      let t = format!("{var_name}$reflected");
      let reflected = crate::evaluator::evaluate_expr_to_expr(&reflected)?;
      let resolved = limit_ast(&[
        reflected,
        Expr::Rule {
          pattern: Box::new(Expr::Identifier(t)),
          replacement: Box::new(Expr::Identifier("Infinity".to_string())),
        },
      ])?;
      if !unresolved(&resolved) {
        return Ok(resolved);
      }
    }
    // A product over a sum with a complex constant (`(I Pi + Log[t])/
    // Sqrt[t]`) resolves term by term once expanded.
    if unresolved(&result) && expr_contains_imaginary_unit(&args[0]) {
      let expanded = crate::evaluator::evaluate_expr_to_expr(&call(
        "Expand",
        vec![args[0].clone()],
      ))?;
      if matches!(&expanded, Expr::FunctionCall { name, .. } if name == "Plus")
        && expr_to_string(&expanded) != expr_to_string(&args[0])
      {
        let resolved = limit_ast(&[expanded, args[1].clone()])?;
        if !unresolved(&resolved) {
          return Ok(resolved);
        }
      }
    }
    // Fallback: FunctionExpand collapses Gamma ratios that the direct
    // asymptotic path does not recognize (e.g. Gamma[x+1]/Gamma[x] -> x, whose
    // limit at Infinity is then Infinity). Retry only when the expansion
    // actually changed the expression, so this cannot loop.
    if matches!(&result, Expr::FunctionCall { name, .. } if name == "Limit")
      && expr_contains_head(&args[0], "Gamma")
    {
      let expanded = crate::evaluator::evaluate_expr_to_expr(&call(
        "FunctionExpand",
        vec![args[0].clone()],
      ))?;
      if expr_to_string(&expanded) != expr_to_string(&args[0]) {
        return limit_ast(&[expanded, args[1].clone()]);
      }
    }
    return Ok(result);
  }

  // Limit[-f] = -Limit[f]: peel a Minus wrapper (Simplify produces forms
  // like -((Pi - z)/Sin[z])) so the exact L'Hôpital paths apply instead
  // of the low-accuracy numeric fallback.
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = &args[0]
  {
    let mut inner_args = vec![(**operand).clone(), args[1].clone()];
    if args.len() == 3 {
      inner_args.push(args[2].clone());
    }
    let inner = limit_ast(&inner_args)?;
    if !matches!(&inner, Expr::FunctionCall { name, .. } if name == "Limit") {
      return crate::evaluator::evaluate_expr_to_expr(&times2(
        Expr::Integer(-1),
        inner,
      ));
    }
    return Ok(unevaluated("Limit", args));
  }

  // Limit[c f] = c Limit[f] for a complex numeric constant c: the
  // strategies below compare real values, so `-I Pi/t` would not resolve.
  if let Expr::FunctionCall {
    name,
    args: factors,
  } = &args[0]
    && name == "Times"
    && let Some(pos) = factors.iter().position(|f| {
      is_numeric_complex_constant(f) && expr_contains_imaginary_unit(f)
    })
  {
    let c = factors[pos].clone();
    let rest: Vec<Expr> = factors
      .iter()
      .enumerate()
      .filter(|(i, _)| *i != pos)
      .map(|(_, f)| f.clone())
      .collect();
    let rest = if rest.len() == 1 {
      rest[0].clone()
    } else {
      call("Times", rest)
    };
    let mut inner_args = vec![rest, args[1].clone()];
    inner_args.extend(args[2..].iter().cloned());
    let inner = limit_ast(&inner_args)?;
    if !matches!(&inner, Expr::FunctionCall { name, .. } if name == "Limit") {
      return crate::evaluator::evaluate_expr_to_expr(&times2(c, inner));
    }
  }

  // Functions with known poles (Zeta at 1, Gamma at nonpositive integers)
  // get truncated Laurent models so pole-crossing products resolve exactly
  // (Limit[(z-1)*Zeta[z], z -> 1] is 1); without this, the product
  // strategies return a wrong 0 or a low-accuracy numeric probe.
  {
    let mut applied = false;
    let mut gamma_applied = false;
    let rewritten = rewrite_pole_models(
      &args[0],
      &var_name,
      &point,
      &mut applied,
      &mut gamma_applied,
    );
    if applied
      && !(gamma_applied
        && gamma_model_pathological(&args[0], &var_name, &point))
    {
      // Evaluate first (unevaluated PolyGamma constants hang Simplify's
      // rewrite loop), then Simplify so the model's pole factor cancels
      // against the rest of the product ((z+3)*(1/(z+3) + ...) must
      // expand before the limit, or the 0*Infinity strategies fall back
      // to a numeric probe).
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&rewritten)
        .unwrap_or(rewritten);
      let simplified = crate::evaluator::evaluate_expr_to_expr(&call(
        "Simplify",
        vec![evaluated.clone()],
      ))
      .unwrap_or(evaluated);
      let mut inner_args = vec![simplified, args[1].clone()];
      if args.len() == 3 {
        inner_args.push(args[2].clone());
      }
      return limit_ast(&inner_args);
    }
  }

  // Reciprocal trig forms miss the exact quotient paths (Simplify turns
  // (Pi+z)/Sin[z] into (Pi+z)*Csc[z], which only resolved numerically);
  // rewrite them as Sin/Cos quotients before picking a strategy.
  if let Some(rewritten) = rewrite_reciprocal_trig(&args[0]) {
    let mut inner_args = vec![rewritten, args[1].clone()];
    if args.len() == 3 {
      inner_args.push(args[2].clone());
    }
    return limit_ast(&inner_args);
  }

  // For one-sided limits, skip direct substitution when the expression
  // contains Piecewise, because substituting the exact boundary point may
  // select the wrong branch (e.g. the >= branch instead of the < branch).
  // In that case we fall through to numerical evaluation which correctly
  // approaches from the specified direction.
  let skip_direct_sub = contains_piecewise(&args[0]);

  // Strategy: try direct substitution first.
  // Suppress messages during trial substitution (e.g. Power::infy for Sin[x]/x at x=0)
  if !skip_direct_sub {
    let substituted =
      crate::syntax::substitute_variable(&args[0], &var_name, &point);
    let saved_warnings = crate::snapshot_warnings();
    crate::push_quiet();
    let result = crate::evaluator::evaluate_expr_to_expr(&substituted);
    crate::pop_quiet();
    crate::restore_warnings(saved_warnings);

    if let Ok(ref val) = result {
      // Check if the result is a valid numeric value (not Indeterminate, ComplexInfinity, etc.)
      match val {
        Expr::Integer(_) | Expr::Real(_) | Expr::Constant(_) => {
          return Ok(reconcile_one_sided_direct(
            val.clone(),
            &args[0],
            &var_name,
            &point,
            direction,
          ));
        }
        Expr::FunctionCall { name, args: fargs }
          if name == "Rational" && fargs.len() == 2 =>
        {
          // Check for 0/0 indeterminate form
          if matches!(&fargs[1], Expr::Integer(0)) {
            // Fall through to L'Hôpital
          } else {
            return Ok(reconcile_one_sided_direct(
              val.clone(),
              &args[0],
              &var_name,
              &point,
              direction,
            ));
          }
        }
        Expr::FunctionCall { name, .. }
          if name == "DirectedInfinity" || name == "Indeterminate" =>
        {
          // Fall through to try other methods
        }
        v if is_infinity(v) || is_negative_infinity(v) => {
          // Direct substitution produced a real, directed +/-Infinity
          // (e.g. Log[0] -> -Infinity); that signed value is the limit.
          // ComplexInfinity / DirectedInfinity (an unsigned or genuinely
          // two-sided divergence such as 1/x at 0) are handled by the arm
          // above and stay Indeterminate, so they are not affected.
          return result;
        }
        _ => {
          // Check if it evaluates to a number via N[]
          if crate::functions::math_ast::try_eval_to_f64(val).is_some() {
            return Ok(reconcile_one_sided_direct(
              val.clone(),
              &args[0],
              &var_name,
              &point,
              direction,
            ));
          }
          // Accept a finite complex-number constant (e.g. -I/2). Direct
          // substitution at a point where the expression is continuous is
          // exactly the limit; for complex points the result is a pure
          // numeric-complex form that try_eval_to_f64 can't see.
          if is_numeric_complex_constant(val) {
            return result;
          }
          // A substituted result free of the limit variable is the value at
          // a point of continuity (e.g. Limit[a x, x -> 2] = 2 a). Skip the
          // indeterminate/divergent markers so 0/0, 1/0, … still fall through
          // to L'Hôpital and the other strategies below.
          let is_special_marker = matches!(
            val,
            Expr::Identifier(s) | Expr::Constant(s)
              if s == "Indeterminate"
                || s == "ComplexInfinity"
                || s == "Infinity"
                || s == "Undefined"
          ) || is_infinity(val)
            || is_negative_infinity(val)
            || matches!(val, Expr::FunctionCall { name, .. } if name == "DirectedInfinity" || name == "Indeterminate");
          if !is_special_marker
            && !crate::functions::polynomial_ast::contains_var(val, &var_name)
          {
            return Ok(reconcile_one_sided_direct(
              val.clone(),
              &args[0],
              &var_name,
              &point,
              direction,
            ));
          }
          // Return unevaluated if substitution doesn't yield a clean result
        }
      }
    } else {
      // Substitution failed (e.g., division by zero)
    }
  }

  // Exact lowest-order analysis at the origin, the mirror image of the
  // leading-order analysis used at infinity: as `x -> 0` the *smallest*
  // exponent in a sum dominates. This settles quotients of power sums with
  // fractional exponents, which L'Hôpital below only turns into another
  // fractional-power quotient of the same shape and never resolves
  // (`(x + Sqrt[x])/(x - Sqrt[x]) -> -1`).
  //
  // The ratio of the two lowest-order terms is `(c1/c2) x^(p-q)`, which tends
  // to `c1/c2` when the orders match and to 0 when the numerator's is larger.
  // A negative net order `-k` diverges, and the two sides only agree when
  // `x^-k` keeps its sign across the origin — that is, when `k` is an even
  // integer. An odd integer flips the sign and a fractional power is not even
  // real to the left, so both give Indeterminate, matching wolframscript
  // (`1/x^2 -> Infinity` but `1/x`, `1/x^3`, and `1/Sqrt[x]` -> Indeterminate).
  if is_literal_zero(&point)
    && direction == LimitDirection::TwoSided
    && let Some((order, coeff)) =
      leading_power_behavior(&args[0], &var_name, true)
    && order.is_finite()
  {
    const ORDER_EPS: f64 = 1e-9;
    if order > ORDER_EPS {
      return Ok(Expr::Integer(0));
    }
    if order.abs() <= ORDER_EPS {
      return Ok(coeff);
    }
    let k = -order;
    let even_integer =
      (k - k.round()).abs() <= ORDER_EPS && (k.round() as i64) % 2 == 0;
    if !even_integer {
      return Ok(id_expr("Indeterminate"));
    }
    if let Some(c) = crate::functions::math_ast::try_eval_to_f64(&coeff) {
      return Ok(if c > 0.0 {
        id_expr("Infinity")
      } else {
        neg1(id_expr("Infinity"))
      });
    }
  }

  // Try L'Hôpital's rule for 0/0 forms
  // Extract numerator and denominator from either BinaryOp::Divide or
  // the canonical Times[Power[den, -1], num] form.
  let num_den: Option<(Expr, Expr)> = if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left: num,
    right: den,
  } = &args[0]
  {
    Some((*num.clone(), *den.clone()))
  } else {
    extract_quotient_from_times(&args[0])
  };

  if let Some((numerator, denominator)) = num_den {
    let num_at_point =
      crate::syntax::substitute_variable(&numerator, &var_name, &point);
    let den_at_point =
      crate::syntax::substitute_variable(&denominator, &var_name, &point);
    let saved2 = crate::snapshot_warnings();
    crate::push_quiet();
    let num_val = crate::evaluator::evaluate_expr_to_expr(&num_at_point);
    let den_val = crate::evaluator::evaluate_expr_to_expr(&den_at_point);
    crate::pop_quiet();
    crate::restore_warnings(saved2);

    let num_is_zero = matches!(&num_val, Ok(Expr::Integer(0)))
      || matches!(&num_val, Ok(Expr::Real(f)) if *f == 0.0);
    let den_is_zero = matches!(&den_val, Ok(Expr::Integer(0)))
      || matches!(&den_val, Ok(Expr::Real(f)) if *f == 0.0);

    if num_is_zero && den_is_zero {
      // Apply L'Hôpital: Limit[f'/g', x -> x0]
      if let (Ok(df), Ok(dg)) = (
        differentiate(&numerator, &var_name),
        differentiate(&denominator, &var_name),
      ) {
        // Limits run over the reals, where Abs'[g] = Sign[g]. D keeps the
        // unevaluated Derivative[1][Abs][g] (matching wolframscript), so rewrite
        // it here before recursing, otherwise Abs[x]/x-style quotients stall.
        let new_expr = div2(
          abs_deriv_to_sign(&simplify(df)),
          abs_deriv_to_sign(&simplify(dg)),
        );
        // Bail out of L'Hôpital if the derivative ratio has blown up: some
        // forms (e.g. Tan-based products) differentiate into ever-larger
        // expressions that never resolve, so recursing would only get slower.
        // Fall through to the numerical methods instead.
        if expr_node_count_capped(&new_expr, 160) < 160 {
          // Preserve the Direction option so one-sided limits of quotients
          // that reduce to a discontinuous function (e.g. Abs[x]/x -> Sign[x])
          // resolve to the correct side.
          let mut next_args = vec![new_expr, args[1].clone()];
          if args.len() == 3 {
            next_args.push(args[2].clone());
          }
          return limit_ast(&next_args);
        }
      }
    }
  }

  // A sum whose terms individually diverge at the point
  // (`1/(z-1) - 1/(z^2 - z)`, the Laurent model of `Zeta[z] - Zeta[z]/z`)
  // is combined over a common denominator first: the numerical fallback
  // would lose the cancellation between two ~1/h terms and report 0.
  if additive_terms(&args[0]).len() >= 2 {
    let combined = crate::evaluator::evaluate_expr_to_expr(&call(
      "Together",
      vec![args[0].clone()],
    ))?;
    if additive_terms(&combined).len() < 2
      && expr_to_string(&combined) != expr_to_string(&args[0])
    {
      let mut next_args = vec![combined, args[1].clone()];
      if args.len() == 3 {
        next_args.push(args[2].clone());
      }
      return limit_ast(&next_args);
    }
  }

  // Handle the 0 * Infinity indeterminate product at a finite point by
  // rewriting it as an Infinity/Infinity quotient and applying L'Hopital,
  // e.g. Limit[x Log[x], x -> 0] -> Limit[Log[x] / (1/x), x -> 0] = 0.
  // (Genuine quotients are already handled by the 0/0 block above, so this
  // only fires for products that direct substitution left Indeterminate.)
  if let Some(result) =
    limit_zero_times_infinity(&args[0], &var_name, &point, &args[1])
  {
    return Ok(result);
  }

  // Indeterminate power forms f^g (0^0, 1^Infinity, Infinity^0): resolve via
  // Exp[Limit[g Log[f]]] for an exact symbolic result, before the numerical
  // fallback (which would otherwise yield an approximate or wrong value, e.g.
  // (Cos[x])^(1/x^2) -> 1 instead of 1/Sqrt[E]).
  if let Some(result) = limit_power_form(args, &var_name, &point) {
    return Ok(result);
  }

  // The limit of a sum is the sum of the limits when each of them is
  // finite: `x - x Log[x]` at 0 is `0 - 0`, although the sum as a whole
  // fits none of the strategies above. A product with a sum among its
  // factors (`x (2 - 2 Log[x] + Log[x]^2)`) is expanded first. Only for the
  // outermost limit: the strategies above recurse on rewritten sums, and
  // splitting each of those again multiplies the work at every level.
  if cur_depth == 0 {
    let sum = match &args[0] {
      Expr::FunctionCall { name, .. } if name == "Plus" => {
        Some(args[0].clone())
      }
      Expr::FunctionCall {
        name,
        args: factors,
      } if name == "Times"
        && factors.iter().any(
          |f| matches!(f, Expr::FunctionCall { name, .. } if name == "Plus"),
        ) =>
      {
        crate::evaluator::evaluate_expr_to_expr(&call(
          "Expand",
          vec![args[0].clone()],
        ))
        .ok()
        .filter(
          |e| matches!(e, Expr::FunctionCall { name, .. } if name == "Plus"),
        )
      }
      _ => None,
    };
    if let Some(Expr::FunctionCall { args: terms, .. }) = &sum {
      let mut limits = Vec::with_capacity(terms.len());
      for term in terms {
        let mut term_args = args.to_vec();
        term_args[0] = term.clone();
        let limit = limit_ast(&term_args)?;
        if !is_finite_limit_value(&limit) {
          break;
        }
        limits.push(limit);
      }
      if limits.len() == terms.len() {
        return crate::evaluator::evaluate_expr_to_expr(&call("Plus", limits));
      }
    }
  }

  // Numerical approach for one-sided or two-sided limits
  match direction {
    LimitDirection::FromAbove | LimitDirection::FromBelow => {
      if let Some(result) =
        numerical_one_sided_limit(&args[0], &var_name, &point, direction)
      {
        return Ok(result);
      }
    }
    LimitDirection::TwoSided => {
      // Log[x] and fractional powers of x are complex to the left of 0:
      // the left-hand limit is the right-hand one of the reflection x = -t,
      // and the two-sided limit exists only when both sides agree
      // (`Limit[Log[x]/x, x -> 0]` is Indeterminate).
      if is_literal_zero(&point)
        && let Some(reflected) = reflect_branch_cut_terms(&args[0], &var_name)
      {
        let from_above =
          |e: Expr, v: String| -> Result<Expr, InterpreterError> {
            limit_ast(&[
              e,
              rule_expr(id_expr(&v), Expr::Integer(0)),
              rule_expr(
                id_expr("Direction"),
                Expr::String("FromAbove".to_string()),
              ),
            ])
          };
        let unresolved = |r: &Expr| matches!(r, Expr::FunctionCall { name, .. } if name == "Limit");
        let right = from_above(args[0].clone(), var_name.clone())?;
        let reflected = crate::evaluator::evaluate_expr_to_expr(&reflected)?;
        let t_name = format!("{var_name}$reflected");
        let mut left = from_above(reflected.clone(), t_name.clone())?;
        // `(-I Pi - Log[t])/t` resolves term by term once expanded; a sum
        // of infinities in different directions is Indeterminate.
        if unresolved(&left) {
          let expanded = crate::evaluator::evaluate_expr_to_expr(&call(
            "Expand",
            vec![reflected],
          ))?;
          if let Expr::FunctionCall { name, args: terms } = &expanded
            && name == "Plus"
          {
            let limits = terms
              .iter()
              .map(|term| from_above(term.clone(), t_name.clone()))
              .collect::<Result<Vec<_>, _>>()?;
            if !limits.iter().any(unresolved) {
              left = crate::evaluator::evaluate_expr_to_expr(&call(
                "Plus",
                limits.clone(),
              ))?;
              // Infinities in different directions: the sum heads the way of
              // the term that dominates every other infinite one.
              if matches!(&left, Expr::FunctionCall { name, .. } if name == "Plus")
              {
                let infinite: Vec<usize> = (0..terms.len())
                  .filter(|&i| !is_finite_limit_value(&limits[i]))
                  .collect();
                let dominant = infinite.iter().copied().find(|&d| {
                  infinite.iter().all(|&o| {
                    o == d
                      || crate::evaluator::evaluate_expr_to_expr(&call(
                        "Times",
                        vec![
                          terms[o].clone(),
                          call(
                            "Power",
                            vec![terms[d].clone(), Expr::Integer(-1)],
                          ),
                        ],
                      ))
                      .and_then(|ratio| from_above(ratio, t_name.clone()))
                      .is_ok_and(|r| matches!(r, Expr::Integer(0)))
                  })
                });
                left = match dominant {
                  Some(d) => limits[d].clone(),
                  None => unevaluated("Limit", args),
                };
              }
            }
          }
        }
        if !unresolved(&right)
          && !unresolved(&left)
          && !expr_contains_imaginary_unit(&right)
        {
          return Ok(if expr_to_string(&right) == expr_to_string(&left) {
            right
          } else {
            id_expr("Indeterminate")
          });
        }
      }
      if let Some(result) =
        numerical_two_sided_limit(&args[0], &var_name, &point)
      {
        return Ok(result);
      }
    }
  }

  // Return unevaluated
  Ok(unevaluated("Limit", args))
}

/// The limit of `(z - z0)^m * f` used by `residue_ast`. Residue assumes the
/// non-pole part is analytic at `z0`, so when the limit of an unknown-function
/// factor stays symbolic (`Limit[f[z], z -> 0]`, since Limit itself no longer
/// substitutes into undefined functions), the analytic value equals the direct
/// substitution — giving `Residue[f[z]/z, {z, 0}] = f[0]`, `.../z^2 = f'[0]`.
fn analytic_residue_limit(
  expr: &Expr,
  var_name: &str,
  z0: &Expr,
) -> Result<Expr, InterpreterError> {
  let rule = rule_expr(id_expr(var_name), z0.clone());
  let lim = limit_ast(&[expr.clone(), rule])?;
  if !matches!(&lim, Expr::FunctionCall { name, .. } if name == "Limit") {
    return Ok(lim);
  }
  let sub = crate::syntax::substitute_variable(expr, var_name, z0);
  crate::evaluator::evaluate_expr_to_expr(&sub)
}

/// Returns true if a (resolved) limit result is a finite value — i.e. it is
/// not Infinity / ComplexInfinity / Indeterminate / DirectedInfinity[...] and
/// is not an unresolved `Limit[...]` wrapper. Used by `residue_ast` to detect
/// the order of a pole.
fn is_finite_limit_value(expr: &Expr) -> bool {
  fn scan(expr: &Expr) -> bool {
    match expr {
      Expr::Identifier(s) => {
        !matches!(s.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate")
      }
      Expr::FunctionCall { name, args } => {
        if matches!(
          name.as_str(),
          "DirectedInfinity" | "Limit" | "Indeterminate"
        ) {
          return false;
        }
        args.iter().all(scan)
      }
      Expr::BinaryOp { left, right, .. } => scan(left) && scan(right),
      Expr::UnaryOp { operand, .. } => scan(operand),
      Expr::List(items) => items.iter().all(scan),
      _ => true,
    }
  }
  scan(expr)
}

/// Returns true if `expr` is a finite complex (or real) number constant — i.e.
/// built only from numeric atoms and the imaginary unit `I` combined with
/// arithmetic operators, containing no free variables and no infinities.
fn is_numeric_complex_constant(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_) | Expr::Real(_) => true,
    Expr::Identifier(s) => s == "I",
    Expr::Constant(_) => true,
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Rational" | "Complex" | "Times" | "Plus" | "Power"
      ) && args.iter().all(is_numeric_complex_constant)
    }
    Expr::BinaryOp { op, left, right } => {
      matches!(
        op,
        BinaryOperator::Plus
          | BinaryOperator::Minus
          | BinaryOperator::Times
          | BinaryOperator::Divide
          | BinaryOperator::Power
      ) && is_numeric_complex_constant(left)
        && is_numeric_complex_constant(right)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_numeric_complex_constant(operand),
    _ => false,
  }
}

/// Residue[expr, {z, z0}] — the residue of `expr` at the point `z = z0`, i.e.
/// the coefficient of `(z - z0)^(-1)` in the Laurent expansion.
///
/// Strategy: find the order `m` of the pole as the smallest `m >= 1` for which
/// `Limit[(z - z0)^m expr, z -> z0]` is finite, then apply the standard formula
///   Res = 1/(m-1)! * Limit[ d^(m-1)/dz^(m-1) ((z - z0)^m expr), z -> z0 ].
/// If no finite `m` is found within the search bound (e.g. an essential
/// singularity), the call is returned unevaluated.
/// Rewrite reciprocal trig heads (Csc, Sec, Cot and hyperbolic versions)
/// as Sin/Cos quotients. Returns None when nothing changed.
fn rewrite_reciprocal_trig(e: &Expr) -> Option<Expr> {
  fn walk(e: &Expr, changed: &mut bool) -> Expr {
    match e {
      Expr::FunctionCall { name, args } if args.len() == 1 => {
        let arg = walk(&args[0], changed);
        let recip =
          |head: &str| pow2(call1(head, arg.clone()), Expr::Integer(-1));
        let quot = |num_head: &str, den_head: &str| {
          div2(call1(num_head, arg.clone()), call1(den_head, arg.clone()))
        };
        match name.as_str() {
          "Csc" => {
            *changed = true;
            recip("Sin")
          }
          "Sec" => {
            *changed = true;
            recip("Cos")
          }
          "Cot" => {
            *changed = true;
            quot("Cos", "Sin")
          }
          "Csch" => {
            *changed = true;
            recip("Sinh")
          }
          "Sech" => {
            *changed = true;
            recip("Cosh")
          }
          "Coth" => {
            *changed = true;
            quot("Cosh", "Sinh")
          }
          _ => Expr::FunctionCall {
            name: name.clone(),
            args: vec![arg].into(),
          },
        }
      }
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(|a| walk(a, changed)).collect(),
      },
      Expr::BinaryOp { op, left, right } => {
        binop(*op, walk(left, changed), walk(right, changed))
      }
      Expr::UnaryOp { op, operand } => Expr::UnaryOp {
        op: *op,
        operand: Box::new(walk(operand, changed)),
      },
      Expr::List(items) => {
        Expr::List(items.iter().map(|a| walk(a, changed)).collect())
      }
      other => other.clone(),
    }
  }
  let mut changed = false;
  let out = walk(e, &mut changed);
  changed.then_some(out)
}

/// Power of `var` in a monomial `c*var^k` (c free of `var`); None when the
/// expression is not a monomial in `var`.
fn monomial_power_in(e: &Expr, var: &str) -> Option<i128> {
  use BinaryOperator as B;
  if !crate::functions::polynomial_ast::contains_var(e, var) {
    return Some(0);
  }
  match e {
    Expr::Identifier(v) if v == var => Some(1),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => monomial_power_in(operand, var),
    Expr::BinaryOp {
      op: B::Power,
      left,
      right,
    } => match right.as_ref() {
      Expr::Integer(k) => Some(monomial_power_in(left, var)? * k),
      _ => None,
    },
    Expr::BinaryOp {
      op: B::Times,
      left,
      right,
    } => Some(monomial_power_in(left, var)? + monomial_power_in(right, var)?),
    Expr::BinaryOp {
      op: B::Divide,
      left,
      right,
    } => Some(monomial_power_in(left, var)? - monomial_power_in(right, var)?),
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut total = 0i128;
      for a in args {
        total += monomial_power_in(a, var)?;
      }
      Some(total)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      match &args[1] {
        Expr::Integer(k) => Some(monomial_power_in(&args[0], var)? * k),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Entire functions whose composition with a reciprocal monomial is safe for
/// the essential-singularity substitution below.
const ENTIRE_HEADS: [&str; 5] = ["Exp", "Sin", "Cos", "Sinh", "Cosh"];

/// Gate for the essential-singularity substitution `u -> 1/w`: the shifted
/// expression (singularity at `var` = 0) must be built from polynomials in
/// `var`, monomial denominators, and whitelisted entire functions of
/// reciprocal monomials. Any other singular structure (e.g. a 1-z
/// denominator) makes the formal w-series the expansion at infinity, NOT the
/// local Laurent series, so the gate must reject it even though the series
/// machinery would happily expand it. Returns (safe, has_essential).
fn essential_series_safe(e: &Expr, var: &str) -> (bool, bool) {
  use BinaryOperator as B;
  if !crate::functions::polynomial_ast::contains_var(e, var) {
    return (true, false);
  }
  let both = |a: &Expr, b: &Expr| {
    let (sa, ea) = essential_series_safe(a, var);
    let (sb, eb) = essential_series_safe(b, var);
    (sa && sb, ea || eb)
  };
  match e {
    Expr::Identifier(v) if v == var => (true, false),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => essential_series_safe(operand, var),
    Expr::BinaryOp {
      op: B::Plus | B::Minus | B::Times,
      left,
      right,
    } => both(left, right),
    Expr::BinaryOp {
      op: B::Divide,
      left,
      right,
    } => {
      if monomial_power_in(right, var).is_some() {
        essential_series_safe(left, var)
      } else {
        (false, false)
      }
    }
    Expr::BinaryOp {
      op: B::Power,
      left,
      right,
    } => match right.as_ref() {
      Expr::Integer(k) if *k >= 0 => essential_series_safe(left, var),
      Expr::Integer(_) => (monomial_power_in(left, var).is_some(), false),
      exp
        if crate::functions::polynomial_ast::contains_var(exp, var)
        // c^u with a variable exponent: essential iff u is a reciprocal
        // monomial and the base is constant.
        && !crate::functions::polynomial_ast::contains_var(left, var)
          && matches!(monomial_power_in(exp, var), Some(k) if k < 0) =>
      {
        (true, true)
      }
      _ => (false, false),
    },
    Expr::FunctionCall { name, args }
      if (name == "Plus" || name == "Times") && !args.is_empty() =>
    {
      let mut safe = true;
      let mut ess = false;
      for a in args {
        let (s, e2) = essential_series_safe(a, var);
        safe &= s;
        ess |= e2;
      }
      (safe, ess)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      essential_series_safe(&pow2(args[0].clone(), args[1].clone()), var)
    }
    Expr::FunctionCall { name, args }
      if ENTIRE_HEADS.contains(&name.as_str()) && args.len() == 1 =>
    {
      if matches!(monomial_power_in(&args[0], var), Some(k) if k < 0) {
        (true, true)
      } else {
        (false, false)
      }
    }
    _ => (false, false),
  }
}

/// A Gamma pole model multiplied by ANOTHER pole at a nonzero point sends
/// the downstream Simplify calls into a pathologically slow polynomial
/// blowup with PolyGamma constants (minutes of compute where wolframscript
/// answers instantly), so those inputs stay unevaluated. Monomial
/// denominators at 0 (Gamma[z]/z^2) and zero factors ((z+3)*Gamma[z])
/// simplify fast and keep the model.
fn gamma_model_pathological(expr: &Expr, var: &str, z0: &Expr) -> bool {
  if matches!(z0, Expr::Integer(0)) {
    return false;
  }
  fn strip_modeled(e: &Expr) -> Expr {
    match e {
      Expr::FunctionCall { name, .. } if name == "Gamma" || name == "Zeta" => {
        Expr::Integer(1)
      }
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(strip_modeled).collect(),
      },
      Expr::BinaryOp { op, left, right } => {
        binop(*op, strip_modeled(left), strip_modeled(right))
      }
      Expr::UnaryOp { op, operand } => Expr::UnaryOp {
        op: *op,
        operand: Box::new(strip_modeled(operand)),
      },
      other => other.clone(),
    }
  }
  let stripped = strip_modeled(expr);
  if !crate::functions::polynomial_ast::contains_var(&stripped, var) {
    return false;
  }
  let saved = crate::snapshot_warnings();
  crate::push_quiet();
  let at_point = crate::evaluator::evaluate_expr_to_expr(
    &crate::syntax::substitute_variable(&stripped, var, z0),
  );
  crate::pop_quiet();
  crate::restore_warnings(saved);
  match at_point {
    Ok(v) => !is_finite_limit_value(&v),
    Err(_) => true,
  }
}

/// Truncated Laurent models for functions with known poles: Zeta at 1 and
/// Gamma at nonpositive integers. Three terms each (u^-1, constant, u), so
/// results are valid for total pole order <= 3; the caller caps the pole
/// order accordingly. Without the models, Limit falls back to a numeric
/// probe near the pole (Residue[Gamma[z], {z, -3}] stayed unevaluated) or
/// even returns a wrong 0 (Residue[Zeta[z], {z, 1}]).
fn rewrite_pole_models(
  e: &Expr,
  var: &str,
  z0: &Expr,
  applied: &mut bool,
  gamma_applied: &mut bool,
) -> Expr {
  let value_at = |u: &Expr| -> Option<Expr> {
    crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_variable(u, var, z0),
    )
    .ok()
  };
  let pow = |b: Expr, k: i128| pow2(b, Expr::Integer(k));
  if let Expr::FunctionCall { name, args } = e
    && args.len() == 1
    && crate::functions::polynomial_ast::contains_var(&args[0], var)
  {
    let u = &args[0];
    if name == "Zeta" && matches!(value_at(u), Some(Expr::Integer(1))) {
      // Zeta[u] = 1/(u-1) + EulerGamma - StieltjesGamma[1]*(u-1) + O((u-1)^2)
      *applied = true;
      let um1 = plus(vec![u.clone(), Expr::Integer(-1)]);
      return plus(vec![
        pow(um1.clone(), -1),
        id_expr("EulerGamma"),
        times(vec![
          Expr::Integer(-1),
          call1("StieltjesGamma", Expr::Integer(1)),
          um1,
        ]),
      ]);
    }
    if name == "Gamma"
      && let Some(Expr::Integer(n)) = value_at(u)
      && (-20..=0).contains(&n)
    {
      *gamma_applied = true;
      // Gamma[u] near -k: (-1)^k/k! * (1/(u+k) + PolyGamma[0,k+1]
      //   + (u+k)*(PolyGamma[0,k+1]^2 + PolyGamma[1,k+1])/2) + O((u+k)^2)
      *applied = true;
      let k = -n;
      let mut fact: i128 = 1;
      for j in 2..=k {
        fact *= j;
      }
      let sign = if k % 2 == 0 { 1 } else { -1 };
      let upk = plus(vec![u.clone(), Expr::Integer(k)]);
      let psi0 =
        call("PolyGamma", vec![Expr::Integer(0), Expr::Integer(k + 1)]);
      let psi1 =
        call("PolyGamma", vec![Expr::Integer(1), Expr::Integer(k + 1)]);
      // Emit a canonical atom (an uncanonical Rational[-1, 1] wrapper
      // sends downstream Simplify calls into a rewrite loop), and
      // pre-evaluate the constant coefficients: half-evaluated shapes
      // like Times[-1, 1 - EulerGamma] inside the sum also make
      // Simplify's rewrite loop cycle without terminating.
      let coeff = if fact == 1 {
        Expr::Integer(sign)
      } else {
        call("Rational", vec![Expr::Integer(sign), Expr::Integer(fact)])
      };
      return times(vec![
        coeff,
        plus(vec![
          pow(upk.clone(), -1),
          psi0.clone(),
          times(vec![
            call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
            upk,
            plus(vec![pow(psi0, 2), psi1]),
          ]),
        ]),
      ]);
    }
  }
  match e {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| rewrite_pole_models(a, var, z0, applied, gamma_applied))
        .collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      rewrite_pole_models(left, var, z0, applied, gamma_applied),
      rewrite_pole_models(right, var, z0, applied, gamma_applied),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(rewrite_pole_models(
        operand,
        var,
        z0,
        applied,
        gamma_applied,
      )),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| rewrite_pole_models(a, var, z0, applied, gamma_applied))
        .collect(),
    ),
    other => other.clone(),
  }
}

pub fn residue_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("Residue", args));

  if args.len() != 2 {
    return unevaluated();
  }

  let expr = &args[0];
  let (var_name, z0) = match &args[1] {
    Expr::List(items) if items.len() == 2 => match &items[0] {
      Expr::Identifier(n) => (n.clone(), items[1].clone()),
      _ => return unevaluated(),
    },
    _ => return unevaluated(),
  };

  // --- essential singularities -------------------------------------
  // (z-z0)^m * expr has a finite-order pole for NO m at an essential
  // singularity, and the limit loop below can even return a wrong
  // bounded-oscillation value (z*Sin[1/z] -> 0 while the residue of
  // Sin[1/z] is 1). When the gate holds, substitute z -> z0 + 1/w: the
  // Laurent coefficient c_{-1} at z0 becomes the w^1 series coefficient
  // of the composed expression, which the ordinary series machinery can
  // extract (Exp[1/z] -> 1, z^2*Sin[1/z] -> -1/6).
  {
    let shifted = if matches!(&z0, Expr::Integer(0)) {
      expr.clone()
    } else {
      crate::syntax::substitute_variable(
        expr,
        &var_name,
        &plus2(Expr::Identifier(var_name.clone()), z0.clone()),
      )
    };
    let (series_safe, has_essential) =
      essential_series_safe(&shifted, &var_name);
    if has_essential {
      if series_safe {
        let composed = crate::syntax::substitute_variable(
          &shifted,
          &var_name,
          &pow2(Expr::Identifier(var_name.clone()), Expr::Integer(-1)),
        );
        let coeff = crate::evaluator::evaluate_expr_to_expr(&call(
          "SeriesCoefficient",
          vec![
            composed,
            Expr::List(
              vec![
                Expr::Identifier(var_name.clone()),
                Expr::Integer(0),
                Expr::Integer(1),
              ]
              .into(),
            ),
          ],
        ));
        if let Ok(c) = coeff
          && !matches!(&c, Expr::FunctionCall { name, .. }
            if name == "SeriesCoefficient" || name == "SeriesData")
          && !contains_real(&c)
        {
          return Ok(c);
        }
      }
      // Unsafe or unresolved essential singularity: the pole-order loop
      // would be wrong, not just incomplete.
      return unevaluated();
    }
  }

  // --- known-pole Laurent models -------------------------------------
  let mut model_applied = false;
  let mut gamma_applied = false;
  let modeled = rewrite_pole_models(
    expr,
    &var_name,
    &z0,
    &mut model_applied,
    &mut gamma_applied,
  );
  if model_applied
    && gamma_applied
    && gamma_model_pathological(expr, &var_name, &z0)
  {
    return unevaluated();
  }
  // Evaluate the model before Simplify sees it: unevaluated PolyGamma
  // constants inside the quotient send Simplify's rewrite loop into a
  // non-terminating cycle (pre-existing; evaluation folds them to
  // EulerGamma forms that simplify cleanly).
  let expr = &if model_applied {
    crate::evaluator::evaluate_expr_to_expr(&modeled).unwrap_or(modeled)
  } else {
    expr.clone()
  };

  // Build g = (z - z0)^m * expr.
  let build_g = |m: i128| -> Expr {
    let shift = minus2(Expr::Identifier(var_name.clone()), z0.clone());
    let powered = pow2(shift, Expr::Integer(m));
    times2(powered, expr.clone())
  };

  // Fully simplify via the `Simplify` builtin (the internal `simplify` helper
  // does not cancel `(z - z0)^m * p / (z - z0)^m` the way the builtin does;
  // differentiating an uncanceled form would create spurious ∞ − ∞ limits).
  // The input is evaluated first: Simplify's rewrite loop can cycle without
  // terminating on half-canonical constructed trees (e.g. a raw
  // Times[Power[Minus[z, -1], 1], ...] with Times[-1, 1 - EulerGamma]
  // constants inside).
  let simplify_full = |e: Expr| -> Expr {
    let e = crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e);
    crate::evaluator::evaluate_expr_to_expr(&call1("Simplify", e))
      .unwrap_or_else(|_| id_expr("Indeterminate"))
  };

  // The internal pole-order probes evaluate at the singularity and would
  // print Power::infy etc.; wolframscript's Residue emits no messages.
  struct QuietGuard(crate::WarningSnapshot);
  impl Drop for QuietGuard {
    fn drop(&mut self) {
      crate::pop_quiet();
      crate::restore_warnings(std::mem::take(&mut self.0));
    }
  }
  let _quiet = QuietGuard({
    let saved = crate::snapshot_warnings();
    crate::push_quiet();
    saved
  });

  // The truncated Laurent models above carry three terms, so residues are
  // only trustworthy up to total pole order 3 when one was substituted.
  const MAX_ORDER: i128 = 12;
  let max_order = if model_applied { 3 } else { MAX_ORDER };
  for m in 1..=max_order {
    let g = simplify_full(build_g(m));
    let base_limit = analytic_residue_limit(&g, &var_name, &z0)?;
    if !is_finite_limit_value(&base_limit) {
      continue;
    }

    // Pole of order m. For a simple pole (m == 1) the residue is just the
    // limit itself; otherwise differentiate m-1 times before taking the limit.
    let to_limit = if m == 1 {
      g
    } else {
      let mut deriv = g;
      for _ in 0..(m - 1) {
        // Recombine and re-simplify after each derivative: the product
        // rule leaves canceling pole terms like 1/(z-1) - (z-1)/(z-1)^2
        // spread across the sum, which the limit only resolves
        // numerically otherwise; Together folds them into one quotient.
        let raw = differentiate_expr(&deriv, &var_name)?;
        let together = crate::evaluator::evaluate_expr_to_expr(&call(
          "Together",
          vec![raw.clone()],
        ))
        .unwrap_or(raw);
        deriv = simplify_full(together);
      }
      deriv
    };

    let limit_val = analytic_residue_limit(&to_limit, &var_name, &z0)?;
    if !is_finite_limit_value(&limit_val) {
      // Differentiation/limit didn't resolve cleanly — give up.
      return unevaluated();
    }

    // Divide by (m-1)! (a no-op for a simple pole, where (m-1)! == 1).
    let mut fact: i128 = 1;
    for k in 2..m {
      fact *= k;
    }
    let result = if fact == 1 {
      simplify_full(limit_val)
    } else {
      simplify_full(times2(
        limit_val,
        call("Rational", vec![Expr::Integer(1), Expr::Integer(fact)]),
      ))
    };

    // Only emit exact results. A floating-point value means the underlying
    // limit was resolved numerically (e.g. a 0·∞ trig form) and would not
    // match the exact symbolic residue — return unevaluated instead.
    if contains_real(&result) {
      return unevaluated();
    }
    return Ok(result);
  }

  unevaluated()
}

use crate::syntax::contains_inexact as contains_real;

/// Parse a series coefficient expression into an exact rational `(num, den)`.
/// Returns None for symbolic (non-rational) coefficients.
fn series_coeff_to_rat(e: &Expr) -> Option<(i128, i128)> {
  match e {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => series_coeff_to_rat(operand).map(|(n, d)| (-n, d)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
          Some(rat_reduce(*n, *d))
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// Solve a square rational linear system `A x = b` by Gaussian elimination.
/// Returns None if the matrix is singular.
fn rat_linear_solve(
  mut a: Vec<Vec<(i128, i128)>>,
  mut b: Vec<(i128, i128)>,
) -> Option<Vec<(i128, i128)>> {
  let n = b.len();
  for col in 0..n {
    // Find a pivot row with a nonzero entry in this column.
    let pivot = (col..n).find(|&r| a[r][col] != (0, 1))?;
    a.swap(col, pivot);
    b.swap(col, pivot);
    let inv_pivot = rat_div((1, 1), a[col][col]);
    // Normalize the pivot row.
    for j in col..n {
      a[col][j] = rat_mul(a[col][j], inv_pivot);
    }
    b[col] = rat_mul(b[col], inv_pivot);
    // Eliminate this column from every other row.
    for r in 0..n {
      if r == col || a[r][col] == (0, 1) {
        continue;
      }
      let factor = a[r][col];
      for j in col..n {
        a[r][j] =
          rat_add(a[r][j], (-factor.0 * a[col][j].0, factor.1 * a[col][j].1));
        a[r][j] = rat_reduce(a[r][j].0, a[r][j].1);
      }
      b[r] = rat_reduce(
        b[r].0 * (factor.1 * b[col].1) - factor.0 * b[col].0 * b[r].1,
        b[r].1 * (factor.1 * b[col].1),
      );
    }
  }
  Some(b)
}

/// PadeApproximant[f, {x, x0, {m, n}}] — the [m/n] Padé approximant of `f`
/// about `x = x0`: the rational function P(x)/Q(x) with deg P <= m, deg Q <= n,
/// Q(x0) = 1, whose Taylor series agrees with `f` through order m+n.
///
/// Only Padé approximants with exact rational Taylor coefficients and a
/// non-singular denominator system are handled; degenerate (singular) systems
/// — e.g. the Padé of an already-rational function — return unevaluated.
pub fn pade_approximant_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("PadeApproximant", args));
  if args.len() != 2 {
    return unevaluated();
  }
  // Parse {x, x0, {m, n}}.
  let spec = match &args[1] {
    Expr::List(items) if items.len() == 3 => items,
    _ => return unevaluated(),
  };
  let var = match &spec[0] {
    Expr::Identifier(v) => v.clone(),
    _ => return unevaluated(),
  };
  let x0 = spec[1].clone();
  let (m, n) = match &spec[2] {
    Expr::List(mn) if mn.len() == 2 => {
      match (
        crate::functions::math_ast::expr_to_i128(&mn[0]),
        crate::functions::math_ast::expr_to_i128(&mn[1]),
      ) {
        (Some(m), Some(n)) if m >= 0 && n >= 0 => (m, n),
        _ => return unevaluated(),
      }
    }
    // A single non-negative integer n is the diagonal [n/n] approximant,
    // i.e. PadeApproximant[f, {x, x0, n}] == PadeApproximant[f, {x, x0, {n, n}}].
    other => match crate::functions::math_ast::expr_to_i128(other) {
      Some(n) if n >= 0 => (n, n),
      _ => return unevaluated(),
    },
  };
  let order = (m + n) as usize;

  // Taylor coefficients c_0 .. c_{m+n} (of (x - x0)) via Series.
  let series = series_ast(&[
    args[0].clone(),
    Expr::List(
      vec![
        Expr::Identifier(var.clone()),
        x0.clone(),
        Expr::Integer(m + n),
      ]
      .into(),
    ),
  ])?;
  let mut c = vec![(0i128, 1i128); order + 1];
  match &series {
    Expr::FunctionCall { name, args: sd }
      if name == "SeriesData" && sd.len() == 6 =>
    {
      let Expr::List(coeffs) = &sd[2] else {
        return unevaluated();
      };
      let Some(nmin) = crate::functions::math_ast::expr_to_i128(&sd[3]) else {
        return unevaluated();
      };
      let Some(den) = crate::functions::math_ast::expr_to_i128(&sd[5]) else {
        return unevaluated();
      };
      if den != 1 {
        return unevaluated();
      }
      for (i, cf) in coeffs.iter().enumerate() {
        let k = nmin + i as i128;
        if k < 0 {
          return unevaluated(); // Laurent terms — out of scope.
        }
        if (k as usize) <= order {
          match series_coeff_to_rat(cf) {
            Some(r) => c[k as usize] = r,
            None => return unevaluated(),
          }
        }
      }
    }
    // Series returned a bare value (f free of the variable): constant function.
    other => match series_coeff_to_rat(other) {
      Some(r) => c[0] = r,
      None => return unevaluated(),
    },
  }

  let cval = |i: i128| -> (i128, i128) {
    if i < 0 || i as usize > order {
      (0, 1)
    } else {
      c[i as usize]
    }
  };

  // Denominator coefficients q_1..q_n solve  sum_j c_{m+k-j} q_j = -c_{m+k}.
  let nn = n as usize;
  let mut q_full = vec![(0i128, 1i128); nn + 1];
  q_full[0] = (1, 1);
  if nn > 0 {
    let mut amat = vec![vec![(0i128, 1i128); nn]; nn];
    let mut bvec = vec![(0i128, 1i128); nn];
    for r in 0..nn {
      for s in 0..nn {
        amat[r][s] = cval(m + r as i128 - s as i128);
      }
      let rhs = cval(m + r as i128 + 1);
      bvec[r] = (-rhs.0, rhs.1);
    }
    match rat_linear_solve(amat, bvec) {
      Some(sol) => {
        for (s, &qv) in sol.iter().enumerate() {
          q_full[s + 1] = qv;
        }
      }
      None => return unevaluated(),
    }
  }

  // Numerator p_k = sum_{j=0}^{min(k,n)} q_j c_{k-j}, k = 0..m.
  let mut p = vec![(0i128, 1i128); (m + 1) as usize];
  for (k, pk) in p.iter_mut().enumerate() {
    let mut acc = (0i128, 1i128);
    for j in 0..=nn.min(k) {
      acc = rat_add(acc, rat_mul(q_full[j], cval(k as i128 - j as i128)));
    }
    *pk = acc;
  }

  // Build polynomial expressions in the base (x - x0).
  let base = if matches!(&x0, Expr::Integer(0)) {
    Expr::Identifier(var.clone())
  } else {
    minus2(Expr::Identifier(var.clone()), x0.clone())
  };
  let build_poly = |coeffs: &[(i128, i128)]| -> Expr {
    let mut terms: Vec<Expr> = Vec::new();
    for (k, &coef) in coeffs.iter().enumerate() {
      if coef == (0, 1) {
        continue;
      }
      let power = match k {
        0 => Expr::Integer(1),
        1 => base.clone(),
        _ => pow2(base.clone(), Expr::Integer(k as i128)),
      };
      let term =
        crate::functions::math_ast::times_ast(&[rat_to_expr(coef), power])
          .unwrap_or(Expr::Integer(0));
      terms.push(term);
    }
    if terms.is_empty() {
      return Expr::Integer(0);
    }
    let sum =
      crate::functions::math_ast::plus_ast(&terms).unwrap_or(Expr::Integer(0));
    crate::evaluator::evaluate_expr_to_expr(&sum).unwrap_or(sum)
  };

  let p_expr = build_poly(&p);
  let q_expr = build_poly(&q_full);

  // Result P/Q. Building Times[P, Power[Q, -1]] keeps the displayed form as a
  // ratio of the two polynomials (Woxi does not auto-combine it).
  let result = div2(p_expr, q_expr);
  crate::evaluator::evaluate_expr_to_expr(&result).or_else(|_| unevaluated())
}

/// Truncated product of two rational coefficient vectors (indexed by power),
/// keeping terms up to and including order `n`.
fn poly_mul_trunc(
  a: &[(i128, i128)],
  b: &[(i128, i128)],
  n: usize,
) -> Vec<(i128, i128)> {
  let mut out = vec![(0i128, 1i128); n + 1];
  for (i, &ai) in a.iter().enumerate() {
    if i > n || ai == (0, 1) {
      continue;
    }
    for (j, &bj) in b.iter().enumerate() {
      if i + j > n {
        break;
      }
      out[i + j] = rat_add(out[i + j], rat_mul(ai, bj));
    }
  }
  out
}

/// InverseSeries[s] — power-series reversion. Given a `SeriesData` for
/// `y = a1 x + a2 x^2 + ...` (expanded about 0, with `a1 != 0` and no constant
/// term), returns the `SeriesData` for the inverse `x = b1 y + b2 y^2 + ...`
/// such that the composition is the identity.
///
/// The coefficients are found order by order: requiring `[y^n] f(g(y)) = 0`
/// for `n >= 2` isolates `b_n` linearly, since only the `m = 1` term `a1 b_n`
/// involves the unknown — every `g^m` with `m >= 2` reaches `b_n` only at order
/// `> n`. Only series with exact rational coefficients and integer step
/// (`den == 1`) are handled; anything else is returned unevaluated.
pub fn inverse_series_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("InverseSeries", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }

  let (var, x0, coeffs, nmax, den) = match &args[0] {
    Expr::FunctionCall { name, args: sd }
      if name == "SeriesData" && sd.len() == 6 =>
    {
      let coeffs = match &sd[2] {
        Expr::List(c) => c.clone(),
        _ => return unevaluated(),
      };
      let Some(nmin) = crate::functions::math_ast::expr_to_i128(&sd[3]) else {
        return unevaluated();
      };
      let Some(nmax) = crate::functions::math_ast::expr_to_i128(&sd[4]) else {
        return unevaluated();
      };
      let Some(den) = crate::functions::math_ast::expr_to_i128(&sd[5]) else {
        return unevaluated();
      };
      // Reversion about 0 requires f(0)=0 (no constant term) and a present
      // linear term, i.e. the series starts exactly at x^1.
      if nmin != 1 || den != 1 || !matches!(&sd[1], Expr::Integer(0)) {
        return unevaluated();
      }
      (sd[0].clone(), sd[1].clone(), coeffs, nmax, den)
    }
    _ => return unevaluated(),
  };
  let _ = den;

  let hi = (nmax - 1) as usize; // highest tracked order (coeff of x^hi)
  if hi == 0 {
    return unevaluated();
  }

  // a[k] = coefficient of x^k (a[0] unused). coeffs[i] is the order-(1+i) term.
  let mut a = vec![(0i128, 1i128); hi + 1];
  for (i, c) in coeffs.iter().enumerate() {
    let order = 1 + i;
    if order > hi {
      break;
    }
    match series_coeff_to_rat(c) {
      Some(r) => a[order] = r,
      None => return unevaluated(),
    }
  }
  if a[1] == (0, 1) {
    return unevaluated();
  }

  // b[k] = coefficient of y^k in the inverse series.
  let mut b = vec![(0i128, 1i128); hi + 1];
  b[1] = rat_div((1, 1), a[1]);
  for n in 2..=hi {
    // S = sum_{m=2}^{n} a[m] * [y^n] g^m, using only b[1..n-1].
    let mut gv = vec![(0i128, 1i128); n + 1];
    gv[1..n].copy_from_slice(&b[1..n]);
    let mut gpow = gv.clone(); // g^1
    let mut s = (0i128, 1i128);
    for m in 2..=n {
      gpow = poly_mul_trunc(&gpow, &gv, n); // g^m
      if a[m] != (0, 1) {
        s = rat_add(s, rat_mul(a[m], gpow[n]));
      }
    }
    // 0 = a[1] * b[n] + S  =>  b[n] = -S / a[1].
    b[n] = rat_div((-s.0, s.1), a[1]);
  }

  // Drop trailing zero coefficients (as wolframscript does) while keeping the
  // truncation order nmax unchanged.
  let mut last = hi;
  while last > 1 && b[last] == (0, 1) {
    last -= 1;
  }
  let out_coeffs: Vec<Expr> = (1..=last).map(|k| rat_to_expr(b[k])).collect();
  // The optional second argument renames the series variable in the result.
  let out_var = if args.len() == 2 {
    args[1].clone()
  } else {
    var
  };
  let data = vec![
    out_var,
    x0,
    Expr::List(out_coeffs.into()),
    Expr::Integer(1),
    Expr::Integer(nmax),
    Expr::Integer(1),
  ];
  Ok(call("SeriesData", data))
}

/// Parsed integer-power SeriesData: variable, center, coefficients (lowest to
/// highest), nmin, nmax. Only `den == 1` series are accepted.
struct ParsedSeries {
  var: Expr,
  center: Expr,
  coeffs: Vec<Expr>,
  nmin: i128,
  nmax: i128,
}

fn parse_integer_series(e: &Expr) -> Option<ParsedSeries> {
  if let Expr::FunctionCall { name, args } = e
    && name == "SeriesData"
    && args.len() == 6
    && let Expr::List(coeffs) = &args[2]
  {
    let nmin = crate::functions::math_ast::expr_to_i128(&args[3])?;
    let nmax = crate::functions::math_ast::expr_to_i128(&args[4])?;
    let den = crate::functions::math_ast::expr_to_i128(&args[5])?;
    if den != 1 {
      return None;
    }
    return Some(ParsedSeries {
      var: args[0].clone(),
      center: args[1].clone(),
      coeffs: coeffs.to_vec(),
      nmin,
      nmax,
    });
  }
  None
}

/// True when a value obtained by substituting the expansion point is a
/// non-finite placeholder (`Indeterminate`, `ComplexInfinity`, a
/// `DirectedInfinity`, or `Infinity`). Such a value means the direct Taylor
/// evaluation has hit a removable singularity or a pole, so the quotient
/// long-division fallback should be tried instead.
fn is_singular_series_value(e: &Expr) -> bool {
  match e {
    Expr::Constant(name) | Expr::Identifier(name) => {
      name == "Indeterminate" || name == "ComplexInfinity" || name == "Infinity"
    }
    Expr::FunctionCall { name, .. } => name == "DirectedInfinity",
    _ => false,
  }
}

/// Split an expression into `(numerator, denominator)` for series long
/// division. Unlike `Numerator`/`Denominator` (which canonicalize, e.g.
/// `1/Sin[x] → Csc[x]` with denominator 1), this keeps the literal quotient so
/// the denominator's vanishing factor is exposed. Handles `a/b`,
/// `Power[base, negative]`, and `Times[...]` with negative-power factors.
fn split_for_series(expr: &Expr) -> Option<(Expr, Expr)> {
  let times_of = |factors: Vec<Expr>| match factors.len() {
    0 => Expr::Integer(1),
    1 => factors.into_iter().next().unwrap(),
    _ => times(factors),
  };
  // Power[base, n] with n < 0 (in any of its AST spellings) → base^(-n) as a
  // denominator factor.
  let neg_power_den = |factor: &Expr| -> Option<Expr> {
    let (base, pos_exp) =
      crate::functions::math_ast::complex::get_negative_power_exponent(factor)?;
    Some(if matches!(pos_exp, Expr::Integer(1)) {
      base
    } else {
      pow(base, pos_exp)
    })
  };
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => Some(((**left).clone(), (**right).clone())),
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut num_f = Vec::new();
      let mut den_f = Vec::new();
      for a in args {
        if let Some(d) = neg_power_den(a) {
          den_f.push(d);
        } else {
          num_f.push(a.clone());
        }
      }
      if den_f.is_empty() {
        None
      } else {
        Some((times_of(num_f), times_of(den_f)))
      }
    }
    // Bare reciprocal power, e.g. Power[x, -2] or Sin[x]^-1.
    _ => neg_power_den(expr).map(|den| (Expr::Integer(1), den)),
  }
}

/// Power→coefficient map of an integer-power series, keyed by exponent.
/// Coefficients that are literally zero are dropped so the lowest key is the
/// valuation. A constant (var-independent) expression maps to a single
/// coefficient at power 0. Returns None when the expression is neither an
/// integer-power series nor a constant.
fn series_coeff_map(
  e: &Expr,
  var_name: &str,
) -> Option<std::collections::BTreeMap<i128, Expr>> {
  let mut map = std::collections::BTreeMap::new();
  if let Some(ps) = parse_integer_series(e) {
    for (i, c) in ps.coeffs.iter().enumerate() {
      let power = ps.nmin + i as i128;
      if !matches!(c, Expr::Integer(0)) {
        map.insert(power, c.clone());
      }
    }
    return Some(map);
  }
  // Bare constant (e.g. numerator `1`): series_ast returns the value itself.
  if is_constant_wrt(e, var_name) {
    if !matches!(e, Expr::Integer(0)) {
      map.insert(0, e.clone());
    }
    return Some(map);
  }
  None
}

/// Series of a quotient `num / den` about `x0` to the requested `order`, used
/// when the direct Taylor evaluation fails because numerator and denominator
/// both vanish at `x0` (removable singularity, e.g. `Sin[x]/x`) or only the
/// denominator vanishes (pole, e.g. `Cot[x]`). Expands numerator and
/// denominator into power series and performs power-series long division:
/// `num = den * quotient` solved coefficient by coefficient. Returns None when
/// either piece is not an integer-power series or the numerator is zero.
/// The value of `expr` at `x0`, evaluated quietly (see the probe in
/// `series_ast`).
fn probe_val_for_parts(
  expr: &Expr,
  var: &str,
  x0: &Expr,
) -> Result<Expr, InterpreterError> {
  let probe = crate::syntax::substitute_variable(expr, var, x0);
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let val = crate::evaluator::evaluate_expr_to_expr(&probe);
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  val
}

/// The series of a sum or product singular at `x0` as the sum or product of
/// its parts' series, each of which may be a Laurent series:
/// `x^2 (1 + 3/x + 2/x^2)/(1 - x^2)` is `2 + 3 x + 3 x^2 + …` though no
/// derivative of it can be taken at 0. A factor's order is raised by the
/// negative valuations of the others so the product reaches `order`.
fn try_series_by_parts(
  expr: &Expr,
  var: &str,
  x0: &Expr,
  order: i128,
) -> Option<Expr> {
  // A positive integer power of a part: the part's series, raised.
  let power_parts = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some(((**left).clone(), (**right).clone())),
    _ => None,
  };
  if let Some((base, Expr::Integer(k))) = &power_parts
    && *k >= 2
  {
    let probe = |n: i128| -> Option<(Expr, i128)> {
      let s = series_ast(&[
        base.clone(),
        Expr::List(vec![id_expr(var), x0.clone(), Expr::Integer(n)].into()),
      ])
      .ok()?;
      let parsed = parse_integer_series(&s)?;
      (!parsed.coeffs.iter().any(is_singular_series_value))
        .then_some((s, parsed.nmin))
    };
    let (_, v) = probe(order)?;
    let (s, _) = probe(order - (k - 1) * v)?;
    let raised = crate::evaluator::evaluate_expr_to_expr(&call(
      "Power",
      vec![s, Expr::Integer(*k)],
    ))
    .ok()?;
    parse_integer_series(&raised)?;
    return Some(raised);
  }
  let (parts, product) = match expr {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      (args.to_vec(), true)
    }
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      (args.to_vec(), false)
    }
    _ => return None,
  };
  let series_of = |e: &Expr, n: i128| -> Option<Expr> {
    let s = series_ast(&[
      e.clone(),
      Expr::List(vec![id_expr(var), x0.clone(), Expr::Integer(n)].into()),
    ])
    .ok()?;
    // A part that is not a plain power series of x (an unevaluated Series,
    // E^SeriesData, …) or carries non-finite coefficients spoils the whole.
    let parsed = parse_integer_series(&s)?;
    (!parsed.coeffs.iter().any(is_singular_series_value)).then_some(s)
  };
  let mut series: Vec<Expr> = Vec::with_capacity(parts.len());
  if product {
    // Valuations first, from a series at the requested order.
    let valuations: Vec<i128> = parts
      .iter()
      .map(|p| {
        if crate::functions::polynomial_ast::contains_var(p, var) {
          series_of(p, order)
            .and_then(|s| parse_integer_series(&s))
            .map(|s| s.nmin)
        } else {
          Some(0)
        }
      })
      .collect::<Option<_>>()?;
    let total: i128 = valuations.iter().sum();
    for (p, v) in parts.iter().zip(&valuations) {
      if !crate::functions::polynomial_ast::contains_var(p, var) {
        series.push(p.clone());
        continue;
      }
      series.push(series_of(p, order - (total - v))?);
    }
    let prod =
      crate::evaluator::evaluate_expr_to_expr(&call("Times", series)).ok()?;
    parse_integer_series(&prod)?;
    Some(prod)
  } else {
    for p in &parts {
      if crate::functions::polynomial_ast::contains_var(p, var) {
        series.push(series_of(p, order)?);
      } else {
        series.push(p.clone());
      }
    }
    let sum =
      crate::evaluator::evaluate_expr_to_expr(&call("Plus", series)).ok()?;
    parse_integer_series(&sum)?;
    Some(sum)
  }
}

fn try_series_quotient(
  num: &Expr,
  den: &Expr,
  var_name: &str,
  x0: &Expr,
  order: i128,
) -> Option<Expr> {
  // Expand numerator and denominator to a generous order so the long-division
  // recurrence has enough terms even after the leading powers cancel.
  let mut guard: i128 = 8;
  let make_args = |f: &Expr, guard: i128| {
    vec![
      f.clone(),
      Expr::List(
        vec![id_expr(var_name), x0.clone(), Expr::Integer(order + guard)]
          .into(),
      ),
    ]
  };
  // A numerator that is no plain power series (Stirling's E^(…) factor)
  // rules the quotient out before the denominator's series, which can be
  // costly, is computed.
  let num_s = series_ast(&make_args(num, guard)).ok()?;
  let mut num_map = series_coeff_map(&num_s, var_name)?;
  let mut den_s = series_ast(&make_args(den, guard)).ok()?;
  let mut den_map = series_coeff_map(&den_s, var_name)?;
  // A denominator vanishing to a high order (x^10 for `Series[1/x^10, {x,
  // 0, 0}]`) needs a deeper expansion before its leading term shows; the
  // numerator then has to reach as deep.
  while den_map.is_empty() && guard < 128 {
    guard *= 2;
    den_s = series_ast(&make_args(den, guard)).ok()?;
    den_map = series_coeff_map(&den_s, var_name)?;
    if !den_map.is_empty() {
      let num_s = series_ast(&make_args(num, guard)).ok()?;
      num_map = series_coeff_map(&num_s, var_name)?;
    }
  }

  // Valuations (lowest nonzero power) of numerator and denominator.
  let m = *den_map.keys().next()?; // denominator must be nonzero
  let bm = den_map.get(&m)?.clone();
  let p = match num_map.keys().next() {
    Some(p) => *p,
    None => return Some(Expr::Integer(0)), // numerator identically zero
  };
  let q_min = p - m;

  // Solve num = den * quotient for the quotient coefficients c_l, ascending.
  // c_l = (a_{l+m} - sum_{j>m} b_j c_{l+m-j}) / b_m
  let mut c_map: std::collections::BTreeMap<i128, Expr> =
    std::collections::BTreeMap::new();
  for l in q_min..=order {
    let target = l + m;
    let mut terms: Vec<Expr> =
      vec![num_map.get(&target).cloned().unwrap_or(Expr::Integer(0))];
    for (&j, bj) in &den_map {
      if j == m {
        continue;
      }
      if let Some(cl) = c_map.get(&(target - j)) {
        let prod = crate::functions::math_ast::times_ast(&[
          Expr::Integer(-1),
          bj.clone(),
          cl.clone(),
        ])
        .ok()?;
        terms.push(prod);
      }
    }
    let numer = crate::functions::math_ast::plus_ast(&terms).ok()?;
    let quot = div2(numer, bm.clone());
    let cl = crate::evaluator::evaluate_expr_to_expr(&quot).ok()?;
    c_map.insert(l, cl);
  }

  // Assemble the coefficient vector from q_min..=order, then trim leading and
  // trailing zeros the way the direct path does.
  let mut coefficients: Vec<Expr> = (q_min..=order)
    .map(|l| c_map.get(&l).cloned().unwrap_or(Expr::Integer(0)))
    .collect();
  let mut nmin = q_min;
  while !coefficients.is_empty() && matches!(coefficients[0], Expr::Integer(0))
  {
    coefficients.remove(0);
    nmin += 1;
  }
  if coefficients.is_empty() {
    // The quotient starts past the order: the empty series at its first
    // power (`Series[1/x, {x, 0, -2}]` is `SeriesData[x, 0, {}, -1, -1, 1]`).
    let v = q_min.max(order + 1);
    return Some(call(
      "SeriesData",
      vec![
        id_expr(var_name),
        x0.clone(),
        Expr::List(vec![].into()),
        Expr::Integer(v),
        Expr::Integer(v),
        Expr::Integer(1),
      ],
    ));
  }
  while coefficients.len() > 1
    && matches!(coefficients.last(), Some(Expr::Integer(0)))
  {
    coefficients.pop();
  }
  let data = vec![
    id_expr(var_name),
    x0.clone(),
    Expr::List(coefficients.into()),
    Expr::Integer(nmin),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  Some(call("SeriesData", data))
}

/// Truncated product of two power→coefficient maps, dropping terms at power
/// `>= max_power`. Coefficients are arbitrary expressions.
fn series_poly_mul(
  a: &std::collections::BTreeMap<i128, Expr>,
  b: &std::collections::BTreeMap<i128, Expr>,
  max_power: i128,
) -> std::collections::BTreeMap<i128, Expr> {
  let mut out: std::collections::BTreeMap<i128, Vec<Expr>> =
    std::collections::BTreeMap::new();
  for (pa, ca) in a {
    for (pb, cb) in b {
      let p = pa + pb;
      if p >= max_power {
        continue;
      }
      let term =
        crate::functions::math_ast::times_ast(&[ca.clone(), cb.clone()])
          .unwrap_or(Expr::Integer(0));
      out.entry(p).or_default().push(term);
    }
  }
  out
    .into_iter()
    .map(|(p, terms)| {
      let summed = crate::functions::math_ast::plus_ast(&terms)
        .unwrap_or(Expr::Integer(0));
      let canon =
        crate::evaluator::evaluate_expr_to_expr(&summed).unwrap_or(summed);
      (p, canon)
    })
    .collect()
}

/// Compose two integer-power series: `outer(inner(x))`. The inner series must
/// have a zero constant term (nmin >= 1) and the outer must be expanded about
/// 0. Returns None for forms outside this scope.
fn compose_series_pair(outer: &Expr, inner: &Expr) -> Option<Expr> {
  let s1 = parse_integer_series(outer)?;
  let s2 = parse_integer_series(inner)?;

  // Inner must have zero constant term; outer must be expanded about 0.
  if s2.nmin < 1 || !matches!(&s1.center, Expr::Integer(0)) {
    return None;
  }

  // h(x) = inner, as a power→coefficient map (all powers >= 1).
  let mut h_map: std::collections::BTreeMap<i128, Expr> =
    std::collections::BTreeMap::new();
  for (idx, c) in s2.coeffs.iter().enumerate() {
    h_map.insert(s2.nmin + idx as i128, c.clone());
  }
  let nmin_h = s2.nmin;

  // Result truncation order: M = min(nmin_h + nmax1 - 1, nmax2).
  let big_m = (nmin_h + s1.nmax - 1).min(s2.nmax);

  // Accumulate sum_i A_i * h^i, with A_i the coefficient of u^i in the outer
  // series. hpow tracks h^i (starting at h^0 = 1).
  let mut result: std::collections::BTreeMap<i128, Vec<Expr>> =
    std::collections::BTreeMap::new();
  let mut hpow: std::collections::BTreeMap<i128, Expr> =
    std::collections::BTreeMap::new();
  hpow.insert(0, Expr::Integer(1));

  for i in 0..s1.nmax {
    if i >= s1.nmin {
      let a_idx = (i - s1.nmin) as usize;
      if a_idx < s1.coeffs.len() {
        let a_i = &s1.coeffs[a_idx];
        if !matches!(a_i, Expr::Integer(0)) {
          for (p, c) in &hpow {
            if *p < big_m {
              let term = crate::functions::math_ast::times_ast(&[
                a_i.clone(),
                c.clone(),
              ])
              .unwrap_or(Expr::Integer(0));
              result.entry(*p).or_default().push(term);
            }
          }
        }
      }
    }
    // Prepare h^(i+1); stop once its lowest power leaves the truncation.
    if (i + 1) * nmin_h >= big_m {
      break;
    }
    hpow = series_poly_mul(&hpow, &h_map, big_m);
  }

  // Collapse each power's term list to a single canonical coefficient.
  let mut coeff_map: std::collections::BTreeMap<i128, Expr> =
    std::collections::BTreeMap::new();
  for (p, terms) in result {
    let summed =
      crate::functions::math_ast::plus_ast(&terms).unwrap_or(Expr::Integer(0));
    let canon =
      crate::evaluator::evaluate_expr_to_expr(&summed).unwrap_or(summed);
    coeff_map.insert(p, canon);
  }

  // Determine the coefficient range and build a dense list, trimming leading
  // and trailing zeros (matching wolframscript) while keeping nmax = M.
  let is_zero = |e: &Expr| matches!(e, Expr::Integer(0));
  let mut nmin_r = match coeff_map.iter().find(|(_, c)| !is_zero(c)) {
    Some((p, _)) => *p,
    None => big_m, // all zero
  };
  let mut dense: Vec<Expr> = Vec::new();
  if nmin_r < big_m {
    let mut hi = big_m - 1;
    while hi > nmin_r && coeff_map.get(&hi).is_none_or(is_zero) {
      hi -= 1;
    }
    for p in nmin_r..=hi {
      dense.push(coeff_map.get(&p).cloned().unwrap_or(Expr::Integer(0)));
    }
  } else {
    nmin_r = big_m;
  }
  let data = vec![
    s2.var.clone(),
    s2.center.clone(),
    Expr::List(dense.into()),
    Expr::Integer(nmin_r),
    Expr::Integer(big_m),
    Expr::Integer(1),
  ];
  Some(call("SeriesData", data))
}

/// `f[s]` for an elementary function `f` of a series `s` with no negative
/// powers, as Wolfram evaluates it: with `c0` the constant term of `s`,
/// the series of `f[c0 + y]` in `y` composed with `s - c0`.
/// `Exp[SeriesData[x, Infinity, {1/12, 0, -1/360}, 1, 4, 1]]` is
/// `SeriesData[x, Infinity, {1, 1/12, 1/288, -139/51840}, 0, 4, 1]`.
/// `None` for anything else (fractional or negative powers, an exact
/// constant term the function has no expansion about).
pub fn function_of_series(name: &str, sd: &Expr) -> Option<Expr> {
  if !matches!(
    name,
    "Exp"
      | "Log"
      | "Sin"
      | "Cos"
      | "Tan"
      | "Cot"
      | "Sec"
      | "Csc"
      | "Sinh"
      | "Cosh"
      | "Tanh"
      | "ArcSin"
      | "ArcCos"
      | "ArcTan"
      | "ArcSinh"
      | "ArcTanh"
      | "Sqrt"
  ) {
    return None;
  }
  let s = parse_integer_series(sd)?;
  if s.nmin < 0 {
    return None;
  }
  // Split off the constant term.
  let (c0, rest_coeffs, rest_nmin) = if s.nmin == 0 {
    (
      s.coeffs.first().cloned().unwrap_or(Expr::Integer(0)),
      s.coeffs.iter().skip(1).cloned().collect::<Vec<_>>(),
      1,
    )
  } else {
    (Expr::Integer(0), s.coeffs.clone(), s.nmin)
  };
  if rest_nmin >= s.nmax
    || rest_coeffs.iter().all(|c| matches!(c, Expr::Integer(0)))
  {
    return None;
  }
  let y = "Woxi`series$y".to_string();
  let outer_expr = call1(name, call("Plus", vec![c0, id_expr(&y)]));
  let outer = series_ast(&[
    crate::evaluator::evaluate_expr_to_expr(&outer_expr).ok()?,
    Expr::List(
      vec![id_expr(&y), Expr::Integer(0), Expr::Integer(s.nmax)].into(),
    ),
  ])
  .ok()?;
  let inner = call(
    "SeriesData",
    vec![
      s.var.clone(),
      s.center.clone(),
      Expr::List(rest_coeffs.into()),
      Expr::Integer(rest_nmin),
      Expr::Integer(s.nmax),
      Expr::Integer(1),
    ],
  );
  let composed = compose_series_pair(&outer, &inner)?;
  crate::evaluator::evaluate_expr_to_expr(&composed).ok()
}

/// ComposeSeries[s1, s2, ...] — substitute each series into the previous one,
/// i.e. s1(s2(s3(...))). Inner series must have a zero constant term and the
/// outer ones must be expanded about 0; otherwise the call is unevaluated.
pub fn compose_series_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("ComposeSeries", args));
  if args.len() < 2 {
    return unevaluated();
  }
  // Fold from the right: a(b(c)) = compose(a, compose(b, c)).
  let mut acc = args[args.len() - 1].clone();
  for outer in args[..args.len() - 1].iter().rev() {
    match compose_series_pair(outer, &acc) {
      Some(r) => acc = r,
      None => return unevaluated(),
    }
  }
  Ok(acc)
}

/// Rational arithmetic helpers for coefficient-based series computation
/// Represents a rational number as (numerator, denominator) with denominator > 0
fn rat_add(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}

fn rat_mul(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.0, a.1 * b.1)
}

fn rat_div(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  rat_reduce(a.0 * b.1, a.1 * b.0)
}

fn rat_to_expr(r: (i128, i128)) -> Expr {
  if r.1 == 1 {
    Expr::Integer(r.0)
  } else {
    crate::functions::math_ast::make_rational(r.0, r.1)
  }
}

/// Cauchy product of two coefficient vectors (convolution)
fn cauchy_product(
  a: &[(i128, i128)],
  b: &[(i128, i128)],
  n: usize,
) -> (i128, i128) {
  let mut sum = (0i128, 1i128);
  for k in 0..=n {
    if k < a.len() && (n - k) < b.len() {
      sum = rat_add(sum, rat_mul(a[k], b[n - k]));
    }
  }
  sum
}

/// Compute Tan[x] series coefficients around x=0 up to order n
/// Uses recurrence: tan'(x) = 1 + tan²(x), t(0) = 0
fn tan_series_coeffs(order: usize) -> Vec<(i128, i128)> {
  let mut t: Vec<(i128, i128)> = vec![(0, 1)]; // t_0 = 0
  for n in 0..order {
    // (n+1)*t_{n+1} = delta_{n,0} + sum_{k=0..n} t_k * t_{n-k}
    let mut rhs = cauchy_product(&t, &t, n);
    if n == 0 {
      rhs = rat_add(rhs, (1, 1));
    }
    // t_{n+1} = rhs / (n+1)
    t.push(rat_div(rhs, ((n + 1) as i128, 1)));
  }
  t
}

/// Compute Sec[x] series coefficients around x=0 up to order n
/// Uses: sec'(x) = sec(x)*tan(x), sec(0) = 1
/// If s = sec, t = tan: s'= s*t, t' = 1 + t^2 = s^2
fn sec_series_coeffs(order: usize) -> Vec<(i128, i128)> {
  let mut s: Vec<(i128, i128)> = vec![(1, 1)]; // s_0 = 1
  let mut t: Vec<(i128, i128)> = vec![(0, 1)]; // t_0 = 0
  for n in 0..order {
    // (n+1)*t_{n+1} = sum_{k=0..n} s_k * s_{n-k}
    let t_rhs = cauchy_product(&s, &s, n);
    t.push(rat_div(t_rhs, ((n + 1) as i128, 1)));
    // (n+1)*s_{n+1} = sum_{k=0..n} s_k * t_{n-k}
    let s_rhs = cauchy_product(&s, &t, n);
    s.push(rat_div(s_rhs, ((n + 1) as i128, 1)));
  }
  s
}

/// Compute Csc[x] series coefficients around x=0 up to order n
/// csc(x) = 1/sin(x), has a pole at x=0 so series starts at x^{-1}
/// Returns (coefficients, nmin) where nmin is the starting power
fn csc_series_coeffs(order: usize) -> (Vec<(i128, i128)>, i128) {
  // csc(x) = 1/x + x/6 + 7*x^3/360 + ...
  // Use: sin(x)*csc(x) = 1, solve for csc coefficients
  // sin coefficients: s_1 = 1, s_3 = -1/6, s_5 = 1/120, ...
  let total = order + 2; // need extra terms since csc starts at x^{-1}
  let mut sin_c: Vec<(i128, i128)> = Vec::new();
  let mut factorial = 1i128;
  for k in 0..=total {
    if k % 2 == 0 {
      sin_c.push((0, 1));
    } else {
      let sign = if (k / 2) % 2 == 0 { 1 } else { -1 };
      sin_c.push((sign, factorial));
    }
    if k < total {
      factorial *= (k + 1) as i128;
    }
  }
  // Recompute: sin_c[k] = coefficient of x^k in sin(x)
  // We need sin_c as rationals properly
  let mut sin_coeffs: Vec<(i128, i128)> = Vec::new();
  let mut fact = 1i128;
  for k in 0..=total {
    if k > 1 {
      fact *= k as i128;
    }
    if k % 2 == 0 {
      sin_coeffs.push((0, 1));
    } else {
      let sign = if (k / 2) % 2 == 0 { 1i128 } else { -1 };
      sin_coeffs.push(rat_reduce(sign, fact));
    }
  }

  // csc(x) = c_{-1}/x + c_1*x + c_3*x^3 + ...
  // sin(x)*csc(x) = 1
  // Shift: let csc(x) = (1/x) * C(x) where C(x) = c_0 + c_1*x + c_2*x^2 + ...
  // Then sin(x) * C(x) / x = 1, so sin(x)/x * C(x) = 1
  // sinc(x) = sin(x)/x = 1 - x^2/6 + x^4/120 - ...
  // sinc coefficients: sinc_k = sin_coeffs[k+1] (shift by one)
  let mut sinc: Vec<(i128, i128)> = Vec::new();
  for k in 0..=total {
    if k + 1 < sin_coeffs.len() {
      sinc.push(sin_coeffs[k + 1]);
    } else {
      sinc.push((0, 1));
    }
  }

  // C(x) = 1/sinc(x), so sinc*C = 1
  // c_0 = 1/sinc_0 = 1
  // c_n = -(1/sinc_0) * sum_{k=1..n} sinc_k * c_{n-k}
  let mut c: Vec<(i128, i128)> = vec![(1, 1)];
  for n in 1..=total {
    let mut s = (0i128, 1i128);
    for k in 1..=n {
      if k < sinc.len() && (n - k) < c.len() {
        s = rat_add(s, rat_mul(sinc[k], c[n - k]));
      }
    }
    c.push(rat_reduce(-s.0, s.1));
  }

  // csc(x) = c_0/x + c_1 + c_2*x + ... = c_0*x^{-1} + c_1*x^0 + ...
  // In SeriesData format, nmin = -1, coefficients are c_0, c_1, c_2, ...
  // But only keep up to order
  let keep = (order as i128 + 2) as usize; // from x^{-1} to x^{order}
  let coeffs: Vec<(i128, i128)> = c.into_iter().take(keep).collect();
  (coeffs, -1)
}

/// Compute Cot[x] series coefficients around x=0
/// Uses: cot'(x) = -1 - cot²(x) (but cot has pole at 0)
/// cot(x) = cos(x)/sin(x) = 1/x - x/3 - x^3/45 - ...
/// Returns (coefficients, nmin)
fn cot_series_coeffs(order: usize) -> (Vec<(i128, i128)>, i128) {
  // Use cos(x)/sin(x) = cot(x)
  // cos(x) = cot(x)*sin(x)
  // Similar to csc: let cot(x) = (1/x)*C(x)
  // cos(x) = C(x)*sin(x)/x = C(x)*sinc(x)
  let total = order + 2;

  let mut sin_coeffs: Vec<(i128, i128)> = Vec::new();
  let mut cos_coeffs: Vec<(i128, i128)> = Vec::new();
  let mut fact = 1i128;
  for k in 0..=total {
    if k > 1 {
      fact *= k as i128;
    }
    if k % 2 == 0 {
      let sign = if (k / 2) % 2 == 0 { 1i128 } else { -1 };
      cos_coeffs.push(rat_reduce(sign, fact));
      sin_coeffs.push((0, 1));
    } else {
      cos_coeffs.push((0, 1));
      let sign = if (k / 2) % 2 == 0 { 1i128 } else { -1 };
      sin_coeffs.push(rat_reduce(sign, fact));
    }
  }

  // sinc = sin(x)/x
  let mut sinc: Vec<(i128, i128)> = Vec::new();
  for k in 0..=total {
    if k + 1 < sin_coeffs.len() {
      sinc.push(sin_coeffs[k + 1]);
    } else {
      sinc.push((0, 1));
    }
  }

  // C(x)*sinc(x) = cos(x), where cot(x) = C(x)/x
  // c_0 = cos_0/sinc_0 = 1
  // c_n = (cos_n - sum_{k=1..n} sinc_k * c_{n-k}) / sinc_0
  let mut c: Vec<(i128, i128)> = vec![(1, 1)];
  for n in 1..=total {
    let mut s = if n < cos_coeffs.len() {
      cos_coeffs[n]
    } else {
      (0, 1)
    };
    for k in 1..=n {
      if k < sinc.len() && (n - k) < c.len() {
        s = rat_add(s, rat_mul((-sinc[k].0, sinc[k].1), c[n - k]));
      }
    }
    c.push(s);
  }

  let keep = (order as i128 + 2) as usize;
  let coeffs: Vec<(i128, i128)> = c.into_iter().take(keep).collect();
  (coeffs, -1)
}

/// Try coefficient-based series for known functions around x=0.
/// Returns Some((coefficients, nmin)) if handled, None otherwise.
fn try_fast_series(
  expr: &Expr,
  var_name: &str,
  x0: &Expr,
  order: i128,
) -> Option<(Vec<(i128, i128)>, i128)> {
  // Only for expansion around 0
  if !matches!(x0, Expr::Integer(0)) {
    return None;
  }

  // Only for f[var] form
  match expr {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      // Check inner arg is the variable
      if !matches!(&args[0], Expr::Identifier(v) if v == var_name) {
        return None;
      }
      // The tables are machine rationals: a negative order, or one high
      // enough to overflow them, takes the general path instead.
      if !(0..=20).contains(&order) {
        return None;
      }
      let n = order as usize;
      match name.as_str() {
        "Tan" => Some((tan_series_coeffs(n), 0)),
        "Sec" => Some((sec_series_coeffs(n), 0)),
        "Csc" => Some(csc_series_coeffs(n)),
        "Cot" => Some(cot_series_coeffs(n)),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Series[expr, {x, x0, n}] - Taylor series expansion
/// Normalize a `SeriesData[var, x0, coeffs, nmin, nmax, den]` by trimming
/// leading zero coefficients (advancing `nmin`) and trailing zero coefficients
/// (keeping `nmax`), matching wolframscript. Returns `Some(normalized)` only
/// when this actually changes the expression, so an already-normal SeriesData
/// is left unevaluated (no re-evaluation churn).
pub fn normalize_series_data(args: &[Expr]) -> Option<Expr> {
  if args.len() != 6 {
    return None;
  }
  let Expr::List(items) = &args[2] else {
    return None;
  };
  let nmin = match &args[3] {
    Expr::Integer(n) => *n,
    _ => return None,
  };
  let nmax = match &args[4] {
    Expr::Integer(n) => *n,
    _ => return None,
  };
  let mut coeffs: Vec<Expr> = items.to_vec();
  let mut new_nmin = nmin;
  while !coeffs.is_empty() && matches!(&coeffs[0], Expr::Integer(0)) {
    coeffs.remove(0);
    new_nmin += 1;
  }
  while !coeffs.is_empty() && matches!(coeffs.last(), Some(Expr::Integer(0))) {
    coeffs.pop();
  }
  // All-zero series collapses to the empty O[(var-x0)^nmax] form (nmin = nmax).
  let out_nmin = if coeffs.is_empty() { nmax } else { new_nmin };
  // No change → leave as-is.
  if out_nmin == nmin && coeffs.len() == items.len() {
    return None;
  }
  let data = vec![
    args[0].clone(),
    args[1].clone(),
    Expr::List(coeffs.into()),
    Expr::Integer(out_nmin),
    args[4].clone(),
    args[5].clone(),
  ];
  Some(call("SeriesData", data))
}

/// Flatten an expression into its additive summands, descending through
/// nested `Plus` (FunctionCall or BinaryOp) and treating `a - b` as
/// `a + (-1)*b`. A non-additive expression yields a single-element vector.
fn additive_terms(expr: &Expr) -> Vec<Expr> {
  use BinaryOperator as B;
  match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().flat_map(additive_terms).collect()
    }
    Expr::BinaryOp {
      op: B::Plus,
      left,
      right,
    } => {
      let mut t = additive_terms(left);
      t.extend(additive_terms(right));
      t
    }
    Expr::BinaryOp {
      op: B::Minus,
      left,
      right,
    } => {
      let mut t = additive_terms(left);
      let neg = neg((**right).clone());
      t.extend(additive_terms(&neg));
      t
    }
    _ => vec![expr.clone()],
  }
}

/// Flatten an expression into its multiplicative factors, descending through
/// nested `Times` (FunctionCall or BinaryOp). A non-product yields a
/// single-element vector.
fn multiplicative_factors(expr: &Expr) -> Vec<Expr> {
  use BinaryOperator as B;
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().flat_map(multiplicative_factors).collect()
    }
    Expr::BinaryOp {
      op: B::Times,
      left,
      right,
    } => {
      let mut f = multiplicative_factors(left);
      f.extend(multiplicative_factors(right));
      f
    }
    _ => vec![expr.clone()],
  }
}

/// If `f` has a leading non-integer rational power of the shift `(var - x0)`
/// (so that its expansion about `x0` is a genuine Puiseux series), return the
/// reduced exponent `(p, q)` with `q > 1` together with the analytic cofactor
/// `g = f / (var - x0)^(p/q)`. Handles `(var - x0)^(p/q)` directly and products
/// such as `Sqrt[x] Exp[x]`. The power exponents must be explicit integers or
/// `Rational`s; anything symbolic (or a purely integer total exponent) returns
/// `None`. `Sqrt[x]` expanded about a point where it is analytic (e.g. x0 = 1)
/// has no `(var - x0)` power factor and so returns `None`.
fn leading_fractional_power(
  f: &Expr,
  var: &str,
  x0: &Expr,
) -> Option<((i128, i128), Expr)> {
  let pow_exp = |e: &Expr| -> Option<(i128, i128)> {
    match e {
      Expr::Integer(k) => Some((*k, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(p), Expr::Integer(q)) if *q != 0 => Some((*p, *q)),
          _ => None,
        }
      }
      _ => None,
    }
  };
  // Whether `e` is the shift base `(var - x0)`: the bare variable when x0 == 0,
  // otherwise any expression that simplifies to `var - x0`.
  let is_base = |e: &Expr| -> bool {
    if matches!(x0, Expr::Integer(0)) {
      return matches!(e, Expr::Identifier(s) if s == var);
    }
    let diff = plus(vec![e.clone(), neg(id_expr(var)), x0.clone()]);
    matches!(
      crate::evaluator::evaluate_expr_to_expr(&diff),
      Ok(Expr::Integer(0))
    )
  };
  // Exponent contributed by a single factor that is a power of `(var - x0)`.
  let factor_exp = |fac: &Expr| -> Option<Option<(i128, i128)>> {
    // Outer Option: Some(None) = factor is part of g; Some(Some(r)) = power of
    // the base with exponent r; None = unrepresentable (bail).
    if is_base(fac) {
      return Some(Some((1, 1)));
    }
    match fac {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 && is_base(&args[0]) =>
      {
        pow_exp(&args[1]).map(Some)
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if is_base(left) => pow_exp(right).map(Some),
      // A factor that is not a power of the base is part of the cofactor g
      // (e.g. Exp[x], 1 + x, Sqrt[1 + x] — all analytic at x0).
      _ => Some(None),
    }
  };

  let factors = multiplicative_factors(f);
  let mut num = 0i128;
  let mut den = 1i128;
  let mut g_factors: Vec<Expr> = Vec::new();
  for fac in &factors {
    match factor_exp(fac)? {
      Some((p, q)) => {
        // num/den += p/q
        num = num * q + p * den;
        den *= q;
        let (rn, rd) = rat_reduce(num, den);
        num = rn;
        den = rd;
      }
      None => g_factors.push(fac.clone()),
    }
  }
  let (p, q) = rat_reduce(num, den);
  if q <= 1 {
    return None; // integer total exponent — not a Puiseux case.
  }
  let g = if g_factors.is_empty() {
    Expr::Integer(1)
  } else if g_factors.len() == 1 {
    g_factors.into_iter().next().unwrap()
  } else {
    times(g_factors)
  };
  Some(((p, q), g))
}

/// The series of `f` when it has no term up to `order`: Wolfram answers
/// with the empty series starting at the first power the expansion does
/// reach (`Series[x^3/(1 - x), {x, 0, 1}]` is `SeriesData[x, 0, {}, 3, 3,
/// 1]`), which is still a series to multiply or add. An expression free of
/// the variable stays 0.
fn empty_series_at_valuation(
  f: &Expr,
  var_name: &str,
  x0: &Expr,
  order: i128,
) -> Result<Expr, InterpreterError> {
  if !crate::functions::polynomial_ast::contains_var(f, var_name) {
    return Ok(Expr::Integer(0));
  }
  for higher in (order + 1)..=(order + 12) {
    let deeper = series_ast(&[
      f.clone(),
      Expr::List(
        vec![
          Expr::Identifier(var_name.to_string()),
          x0.clone(),
          Expr::Integer(higher),
        ]
        .into(),
      ),
    ])?;
    if let Expr::FunctionCall { name, args: sd } = &deeper
      && name == "SeriesData"
      && let (Expr::List(c), Expr::Integer(v)) = (&sd[2], &sd[3])
      && !c.is_empty()
    {
      return Ok(call(
        "SeriesData",
        vec![
          Expr::Identifier(var_name.to_string()),
          x0.clone(),
          Expr::List(vec![].into()),
          Expr::Integer(*v),
          Expr::Integer(*v),
          Expr::Integer(1),
        ],
      ));
    }
  }
  Ok(Expr::Integer(0))
}

pub fn series_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A number or an arithmetic combination is no expansion variable
  // (`Series[f, {q x, 0, 4}]`): Series::ivar, and the call stays as it is.
  // wolframscript evaluates the call twice before giving up, so the message
  // shows twice.
  for spec in args.iter().skip(1) {
    let var = match spec {
      Expr::List(items) if !items.is_empty() => &items[0],
      Expr::Rule { pattern, .. } => pattern.as_ref(),
      _ => continue,
    };
    if is_invalid_calculus_variable(var) {
      for _ in 0..2 {
        crate::emit_message(&format!(
          "Series::ivar: {} is not a valid variable.",
          crate::syntax::expr_to_message_form(var)
        ));
      }
      return Ok(unevaluated("Series", args));
    }
  }
  // A non-symbol variable (`f[x]`, `Sin[x]`, `x[1]`) stands for an atom:
  // expand in a fresh symbol put in its place, then put it back
  // (`Series[Sin[f[x]], {f[x], 0, 3}]`).
  if args.len() == 2 {
    let (var, rebuild): (&Expr, Box<dyn Fn(Expr) -> Expr>) = match &args[1] {
      Expr::List(items) if !items.is_empty() => {
        let rest = items[1..].to_vec();
        (
          &items[0],
          Box::new(move |v| {
            let mut spec = vec![v];
            spec.extend(rest.iter().cloned());
            Expr::List(spec.into())
          }),
        )
      }
      Expr::Rule {
        pattern,
        replacement,
      } => {
        let point = replacement.as_ref().clone();
        (
          pattern.as_ref(),
          Box::new(move |v| Expr::Rule {
            pattern: Box::new(v),
            replacement: Box::new(point.clone()),
          }),
        )
      }
      _ => (&args[1], Box::new(|v| v)),
    };
    if matches!(var, Expr::FunctionCall { .. } | Expr::CurriedCall { .. }) {
      let fresh = Expr::Identifier("$__SeriesKernelVar__".to_string());
      let body = replace_subexpr_simple(&args[0], var, &fresh);
      let result = series_ast(&[body, rebuild(fresh.clone())])?;
      if matches!(&result, Expr::FunctionCall { name, .. } if name == "Series")
      {
        return Ok(unevaluated("Series", args));
      }
      return crate::evaluator::evaluate_expr_to_expr(&replace_subexpr_simple(
        &result, &fresh, var,
      ));
    }
  }
  // Series[f, x -> x0] is the leading term of the expansion: the first
  // nonzero coefficient, with the order term right after it
  // (`Series[1 - Cos[y], y -> 0]` is `y^2/2 + O[y]^3`).
  if args.len() == 2
    && let Expr::Rule {
      pattern,
      replacement,
    } = &args[1]
    && !matches!(replacement.as_ref(), Expr::Identifier(s) if s == "Infinity")
  {
    for n in 0..=24 {
      let spec = Expr::List(
        vec![
          pattern.as_ref().clone(),
          replacement.as_ref().clone(),
          Expr::Integer(n),
        ]
        .into(),
      );
      let expansion = series_ast(&[args[0].clone(), spec])?;
      let Expr::FunctionCall { name, args: sd } = &expansion else {
        // A constant in the variable is its own leading term.
        return Ok(expansion);
      };
      if name == "Series" {
        return Ok(unevaluated("Series", args));
      }
      if name != "SeriesData" || sd.len() != 6 {
        return Ok(expansion);
      }
      let (Expr::List(coeffs), Expr::Integer(nmin)) = (&sd[2], &sd[3]) else {
        return Ok(unevaluated("Series", args));
      };
      if let Some((i, lead)) = coeffs
        .iter()
        .enumerate()
        .find(|(_, c)| !matches!(c, Expr::Integer(0)))
      {
        let order = nmin + i as i128;
        // The order term is one whole power past the leading one (`den`
        // steps of `x^(1/den)`: `Series[Sqrt[y], y -> 0]` is
        // `Sqrt[y] + O[y]^(3/2)`).
        let den = match &sd[5] {
          Expr::Integer(d) => *d,
          _ => 1,
        };
        return Ok(Expr::FunctionCall {
          name: "SeriesData".into(),
          args: vec![
            sd[0].clone(),
            sd[1].clone(),
            Expr::List(vec![lead.clone()].into()),
            Expr::Integer(order),
            Expr::Integer(order + den),
            sd[5].clone(),
          ]
          .into(),
        });
      }
    }
    return Ok(unevaluated("Series", args));
  }
  let result = series_ast_impl(args)?;
  // An expansion about Infinity whose coefficients still mention an infinite
  // quantity (`BesselJ[0, Infinity]`, `Derivative[0, 1][LegendreP][1/2,
  // Infinity]`) is a Taylor series taken at a point where the function has
  // none — its true expansion is asymptotic. Leave such a call unevaluated
  // rather than return a wrong series.
  if let Some(Expr::List(spec)) = args.get(1)
    && spec.len() == 3
    && matches!(&spec[1], Expr::Identifier(s) if s == "Infinity")
    && let Expr::FunctionCall { name, args: sd } = &result
    && name == "SeriesData"
    && sd.len() == 6
    && mentions_non_finite(&sd[2])
  {
    return Ok(unevaluated("Series", args));
  }
  Ok(result)
}

/// True when `e` contains `Infinity`, `ComplexInfinity`, `Indeterminate` or a
/// `DirectedInfinity[…]` anywhere in its tree.
fn mentions_non_finite(e: &Expr) -> bool {
  match e {
    Expr::Identifier(s)
      if matches!(
        s.as_str(),
        "Infinity" | "ComplexInfinity" | "Indeterminate"
      ) =>
    {
      true
    }
    Expr::FunctionCall { name, .. } if name == "DirectedInfinity" => true,
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .any(mentions_non_finite),
  }
}

/// Expand `expr` about `var == 0` through `t = Sqrt[var]`: half-integer
/// powers `var^(p/2)` become `t^p` and `var` itself `t^2`. Returns the series
/// in `var` when `expr` contains a half power of `var` and its expansion in
/// `t` holds only even powers (so it is an ordinary power series in `var`).
/// The series of `BesselJ[n, c var]` or `BesselI[n, c var]` (n a
/// nonnegative integer, c free of var) about 0 through `var^order`.
fn bessel_linear_series(
  expr: &Expr,
  var_name: &str,
  order: i128,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as ev;
  let Expr::FunctionCall { name, args } = expr else {
    return Ok(None);
  };
  let sign = match name.as_str() {
    "BesselJ" => -1,
    "BesselI" => 1,
    _ => return Ok(None),
  };
  if args.len() != 2 || order > 200 {
    return Ok(None);
  }
  let Expr::Integer(nu) = args[0] else {
    return Ok(None);
  };
  if nu < 0 || is_constant_wrt(&args[1], var_name) {
    return Ok(None);
  }
  let var = Expr::Identifier(var_name.to_string());
  // c = u/var must be free of var.
  let c = ev(&times(vec![
    args[1].clone(),
    call("Power", vec![var.clone(), Expr::Integer(-1)]),
  ]))?;
  if !is_constant_wrt(&c, var_name) {
    return Ok(None);
  }
  let half_c = ev(&times(vec![
    c,
    call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
  ]))?;
  let mut coeffs = Vec::new();
  let mut p = nu;
  while p <= order {
    if (p - nu) % 2 == 0 {
      let k = (p - nu) / 2;
      let denom = times(vec![
        call1("Factorial", Expr::Integer(k)),
        call1("Factorial", Expr::Integer(k + nu)),
      ]);
      let term = times(vec![
        call("Power", vec![Expr::Integer(sign), Expr::Integer(k)]),
        call("Power", vec![half_c.clone(), Expr::Integer(p)]),
        call("Power", vec![denom, Expr::Integer(-1)]),
      ]);
      coeffs.push(ev(&term)?);
    } else {
      coeffs.push(Expr::Integer(0));
    }
    p += 1;
  }
  if coeffs.is_empty() {
    return Ok(None);
  }
  let result = call(
    "SeriesData",
    vec![
      var,
      Expr::Integer(0),
      Expr::List(coeffs.into()),
      Expr::Integer(nu),
      Expr::Integer(order + 1),
      Expr::Integer(1),
    ],
  );
  Ok(Some(ev(&result)?))
}

/// Series of a sum term by term, with factors free of `var` kept outside,
/// so each term reaches the closed-form paths for its own head.
fn series_term_by_term(
  expr: &Expr,
  var: &str,
  spec: &Expr,
) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut parts = Vec::with_capacity(args.len());
      for a in args {
        parts.push(series_term_by_term(a, var, spec)?);
      }
      crate::evaluator::evaluate_expr_to_expr(&call("Plus", parts))
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let (consts, rest): (Vec<Expr>, Vec<Expr>) =
        args.iter().cloned().partition(|a| is_constant_wrt(a, var));
      if consts.is_empty() || rest.is_empty() {
        return series_ast(&[expr.clone(), spec.clone()]);
      }
      let rest = if rest.len() == 1 {
        rest.into_iter().next().unwrap()
      } else {
        times(rest)
      };
      let mut factors = consts;
      factors.push(series_term_by_term(&rest, var, spec)?);
      crate::evaluator::evaluate_expr_to_expr(&times(factors))
    }
    _ => series_ast(&[expr.clone(), spec.clone()]),
  }
}

fn series_via_square_root_substitution(
  expr: &Expr,
  var_name: &str,
  order: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let half_power = |e: &Expr| -> Option<i128> {
    let (base, exp) = match e {
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Power,
        left,
        right,
      } => (left.as_ref(), right.as_ref()),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      _ => return None,
    };
    if !matches!(base, Expr::Identifier(v) if v == var_name) {
      return None;
    }
    match exp {
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(2)) =>
      {
        match &args[0] {
          Expr::Integer(p) => Some(*p),
          _ => None,
        }
      }
      _ => None,
    }
  };
  let found = std::cell::Cell::new(false);
  let t_name = format!("Woxi`series$sqrt${var_name}");
  let t = Expr::Identifier(t_name.clone());
  let substituted = crate::functions::string_ast::map_expr_tree(expr, &|n| {
    if let Some(p) = half_power(n) {
      found.set(true);
      return Some(call("Power", vec![t.clone(), Expr::Integer(p)]));
    }
    if matches!(n, Expr::Identifier(v) if v == var_name) {
      return Some(call("Power", vec![t.clone(), Expr::Integer(2)]));
    }
    None
  });
  if !found.get() {
    return Ok(None);
  }
  let substituted = crate::evaluator::evaluate_expr_to_expr(&substituted)?;
  let spec = Expr::List(
    vec![t.clone(), Expr::Integer(0), Expr::Integer(2 * order + 1)].into(),
  );
  let series = series_term_by_term(&substituted, &t_name, &spec)?;
  let Expr::FunctionCall { name, args: sd } = &series else {
    return Ok(None);
  };
  if name != "SeriesData" || sd.len() != 6 {
    return Ok(None);
  }
  let (
    Expr::List(coeffs),
    Expr::Integer(nmin),
    Expr::Integer(nmax),
    Expr::Integer(1),
  ) = (&sd[2], &sd[3], &sd[4], &sd[5])
  else {
    return Ok(None);
  };
  if nmin.rem_euclid(2) != 0 {
    return Ok(None);
  }
  let mut kept = Vec::new();
  for (i, c) in coeffs.iter().enumerate() {
    if i % 2 == 0 {
      if contains_var(c, &t_name) {
        return Ok(None);
      }
      kept.push(c.clone());
    } else if !matches!(c, Expr::Integer(0)) {
      return Ok(None);
    }
  }
  let result = call(
    "SeriesData",
    vec![
      Expr::Identifier(var_name.to_string()),
      Expr::Integer(0),
      Expr::List(kept.into()),
      Expr::Integer(nmin / 2),
      Expr::Integer(nmax.div_euclid(2)),
      Expr::Integer(1),
    ],
  );
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?))
}

fn series_ast_impl(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "Series expects at least 2 arguments".into(),
    ));
  }

  // A list is expanded element by element: `Series[{Sin[x], Cos[x]}, …]`
  // is a list of two series.
  if let Expr::List(items) = &args[0] {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
      let mut item_args = args.to_vec();
      item_args[0] = item.clone();
      out.push(series_ast(&item_args)?);
    }
    return Ok(Expr::List(out.into()));
  }

  // Extract options (e.g., Assumptions -> x > 0) from remaining args
  let mut option_args = Vec::new();
  let mut spec_args = Vec::new();
  for arg in &args[2..] {
    if let Expr::Rule { .. } = arg {
      option_args.push(arg.clone());
    } else {
      spec_args.push(arg.clone());
    }
  }

  // Handle multivariate: Series[expr, {x, x0, nx}, {y, y0, ny}, ...]
  if !spec_args.is_empty() {
    // First expand in the first variable (pass options too)
    let mut first_args = vec![args[0].clone(), args[1].clone()];
    first_args.extend(option_args.clone());
    let first_result = series_ast(&first_args)?;
    // Then expand coefficients in each subsequent variable
    let mut result = first_result;
    for spec in &spec_args {
      result = expand_series_data_coefficients(&result, spec)?;
    }
    return Ok(result);
  }

  // Second argument: {x, x0, n}
  let (var_name, x0, order) = match &args[1] {
    Expr::List(items) if items.len() == 3 => {
      let name = match &items[0] {
        Expr::Identifier(n) => n.clone(),
        _ => {
          return Ok(unevaluated("Series", args));
        }
      };
      let order = match &items[2] {
        Expr::Integer(n) if i64::try_from(*n).is_ok() => *n,
        other => {
          crate::emit_message(&format!(
            "Series::serlim: Series order specification {} is not a \
             machine-sized integer.",
            crate::syntax::rendering_to_string_output(|| {
              crate::syntax::format_expr(other, crate::syntax::ExprForm::Output)
            })
          ));
          return Ok(unevaluated("Series", args));
        }
      };
      (name, items[1].clone(), order)
    }
    _ => {
      return Ok(unevaluated("Series", args));
    }
  };

  // A Series in the same variable that stayed unevaluated inside the
  // expression (its own order was unusable, say) is expanded as the
  // function it is a series of, as wolframscript does — rather than as an
  // unknown function of x, whose chain rule runs through its iterator and
  // grows exponentially with the order.
  let nested_series = |n: &Expr| match n {
    Expr::FunctionCall { name, args: inner }
      if name == "Series"
        && inner.len() >= 2
        && matches!(&inner[1], Expr::List(spec)
          if matches!(spec.first(), Some(Expr::Identifier(v)) if *v == var_name)) =>
    {
      Some(inner[0].clone())
    }
    _ => None,
  };
  let flattened =
    crate::functions::string_ast::map_expr_tree(&args[0], &nested_series);
  if crate::syntax::expr_to_string(&flattened)
    != crate::syntax::expr_to_string(&args[0])
  {
    let mut inner = args.to_vec();
    inner[0] = flattened;
    return series_ast(&inner);
  }

  // Sinc[u] has a removable singularity where u vanishes: the derivative
  // path samples Sin[u]/u at that point and divides by zero. There Sinc[u]
  // is expanded as the quotient Sin[u]/u, whose series the Laurent machinery
  // handles (the pole of 1/u cancels against the zero of Sin[u]). Elsewhere
  // Sinc stays as is, so its coefficients keep the Sinc[x0] form.
  let sinc_at_zero = |n: &Expr| match n {
    Expr::FunctionCall { name, args: inner }
      if name == "Sinc"
        && inner.len() == 1
        && !is_constant_wrt(&inner[0], &var_name)
        && matches!(
          probe_val_for_parts(&inner[0], &var_name, &x0),
          Ok(Expr::Integer(0))
        ) =>
    {
      Some(times(vec![
        call1("Sin", inner[0].clone()),
        call("Power", vec![inner[0].clone(), Expr::Integer(-1)]),
      ]))
    }
    _ => None,
  };
  let desinced =
    crate::functions::string_ast::map_expr_tree(&args[0], &sinc_at_zero);
  if crate::syntax::expr_to_string(&desinced)
    != crate::syntax::expr_to_string(&args[0])
  {
    let mut inner = args.to_vec();
    inner[0] = desinced;
    return series_ast(&inner);
  }

  // BesselJ/BesselI[n, c x] of a nonnegative integer order about 0 have
  // the explicit Maclaurin series
  // Sum[(±1)^k (c x/2)^(2 k + n)/(k! (k + n)!), {k, 0, ∞}].
  if order >= 0
    && matches!(&x0, Expr::Integer(0))
    && let Some(result) = bessel_linear_series(&args[0], &var_name, order)?
  {
    return Ok(result);
  }

  // A function of Sqrt[x] at x == 0 that is analytic in x itself
  // (Cos[Sqrt[x]], BesselI[0, 2 Sqrt[x]], …): the derivatives of the
  // half powers blow up at 0, so expand in t = Sqrt[x] instead (x = t^2)
  // and read the series back in x when only even powers of t remain.
  if order >= 0
    && matches!(&x0, Expr::Integer(0))
    && let Some(result) =
      series_via_square_root_substitution(&args[0], &var_name, order)?
  {
    return Ok(result);
  }

  // A negative order keeps only the principal part up to x^order: expand to
  // order 0 (every pole term is there) and cut the series back to the
  // next exponent past x^order.
  if order < 0 {
    let mut at_zero = args.to_vec();
    at_zero[1] =
      Expr::List(vec![id_expr(&var_name), x0.clone(), Expr::Integer(0)].into());
    let series = series_ast(&at_zero)?;
    if let Expr::FunctionCall { name, args: sd } = &series
      && name == "SeriesData"
      && sd.len() == 6
      && let (Expr::List(coeffs), Expr::Integer(nmin), Expr::Integer(den)) =
        (&sd[2], &sd[3], &sd[5])
    {
      let nmax = order * den + 1;
      let kept: Vec<Expr> = coeffs
        .iter()
        .enumerate()
        .filter(|(i, _)| nmin + (*i as i128) < nmax)
        .map(|(_, c)| c.clone())
        .collect();
      // With no term left the series is the bare order term at its
      // valuation, as for a positive order (see empty_series_at_valuation).
      let nmax = if kept.is_empty() { *nmin } else { nmax };
      let mut sd = sd.to_vec();
      sd[2] = Expr::List(kept.into());
      sd[4] = Expr::Integer(nmax);
      return crate::evaluator::evaluate_expr_to_expr(&call("SeriesData", sd));
    }
    return Ok(unevaluated("Series", args));
  }

  // Series[f, {x, Infinity, n}] expands in powers of 1/x. Substituting
  // x -> 1/t turns it into an ordinary expansion about t == 0, and the
  // resulting SeriesData carries straight over: the exponents are already
  // recorded as powers of 1/x once the base is Infinity.
  // Log[x] at Infinity has no expansion in powers of 1/x: Wolfram carries
  // it in the coefficients (`Series[x Log[x], {x, Infinity, 1}]` has the
  // coefficient Log[x] at x^1). Expand with Log[x] standing in as a
  // constant, then put it back.
  if matches!(&x0, Expr::Identifier(s) if s == "Infinity") {
    let log_x = call1("Log", id_expr(&var_name));
    let mut found = false;
    let stand_in = id_expr(&format!("Woxi`series$log${var_name}"));
    let replaced =
      crate::functions::string_ast::map_expr_tree(&args[0], &|n| {
        (crate::syntax::expr_to_string(n)
          == crate::syntax::expr_to_string(&log_x))
        .then(|| stand_in.clone())
      });
    found |= crate::syntax::expr_to_string(&replaced)
      != crate::syntax::expr_to_string(&args[0]);
    if found {
      let mut inner = args.to_vec();
      inner[0] = replaced;
      let series = series_ast(&inner)?;
      if let Expr::FunctionCall { name, args: sd } = &series
        && name == "SeriesData"
        && sd.len() == 6
        && let Expr::List(coeffs) = &sd[2]
      {
        let coeffs: Vec<Expr> = coeffs
          .iter()
          .map(|c| {
            let back = crate::syntax::substitute_variable(
              c,
              &format!("Woxi`series$log${var_name}"),
              &log_x,
            );
            crate::evaluator::evaluate_expr_to_expr(&call1("Expand", back))
              .unwrap_or_else(|_| c.clone())
          })
          .collect();
        let mut sd = sd.to_vec();
        sd[2] = Expr::List(coeffs.into());
        return crate::evaluator::evaluate_expr_to_expr(&call(
          "SeriesData",
          sd,
        ));
      }
    }
  }
  if matches!(&x0, Expr::Identifier(s) if s == "Infinity")
    && let Some(series) = special_asymptotic_series(&args[0], &var_name, order)?
  {
    return Ok(series);
  }
  if matches!(&x0, Expr::Identifier(s) if s == "Infinity")
    && let Some(series) = series_at_infinity(&args[0], &var_name, order)?
  {
    return Ok(series);
  }

  // Zeta[var] around var == 1 has a simple pole (residue 1). Its Laurent
  // series is 1/(var-1) + Sum_{n>=0} (-1)^n StieltjesGamma[n]/n! (var-1)^n,
  // with StieltjesGamma[0] = EulerGamma. The generic Taylor path would hit the
  // pole (Zeta[1] = ComplexInfinity) and emit Derivative[Zeta][1] terms.
  if order >= 0
    && matches!(&x0, Expr::Integer(1))
    && let Expr::FunctionCall { name, args: fa } = &args[0]
    && name == "Zeta"
    && fa.len() == 1
    && matches!(&fa[0], Expr::Identifier(v) if *v == var_name)
  {
    let mut coeffs = vec![Expr::Integer(1)]; // order -1: 1/(var-1)
    for n in 0..=order {
      let sign = if n % 2 == 0 { 1 } else { -1 };
      let mut fact: i128 = 1;
      for j in 2..=n {
        fact *= j;
      }
      let sg = call1("StieltjesGamma", Expr::Integer(n));
      // (-1)^n StieltjesGamma[n] / n! (StieltjesGamma[0] folds to EulerGamma)
      let coeff = if sign == 1 && fact == 1 {
        sg
      } else {
        times(vec![
          call("Rational", vec![Expr::Integer(sign), Expr::Integer(fact)]),
          sg,
        ])
      };
      coeffs.push(crate::evaluator::evaluate_expr_to_expr(&coeff)?);
    }
    let data = vec![
      Expr::Identifier(var_name.clone()),
      Expr::Integer(1),
      Expr::List(coeffs.into()),
      Expr::Integer(-1),
      Expr::Integer(order + 1),
      Expr::Integer(1),
    ];
    return Ok(call("SeriesData", data));
  }

  // If the expression does not depend on the expansion variable, its series
  // is the expression itself (wolframscript returns it directly, with no
  // SeriesData wrapper or O-term).
  if is_constant_wrt(&args[0], &var_name) {
    return crate::evaluator::evaluate_expr_to_expr(&args[0]);
  }

  // EllipticK[m] and EllipticE[m] are analytic at m == 0, but their
  // derivatives carry an apparent 1/m singularity, so the generic Taylor
  // path samples 0/0 there. Expand their hypergeometric forms instead.
  if let Some(rewritten) =
    elliptic_ke_hypergeometric_rewrite(&args[0], &var_name, &x0)
  {
    let mut inner = args.to_vec();
    inner[0] = rewritten;
    return series_ast(&inner);
  }

  // A rational function about 0 with numeric coefficients: divide the
  // power series of numerator and denominator. Repeated differentiation
  // swells exponentially with the order (a Molien series to x^20).
  if order >= 0
    && matches!(&x0, Expr::Integer(0))
    && let Some(series) = rational_function_series(&args[0], &var_name, order)
  {
    return Ok(series);
  }

  // Gamma[x] has a simple pole at x = 0; the direct coefficient path samples
  // Gamma[0] = ComplexInfinity and fails. Use the identity Gamma[x] = x!/x:
  // expand the analytic factorial one order higher, then divide by x by
  // shifting every exponent down one integer power (nmin/nmax -= den, the
  // coefficient list stays verbatim). Routing the numerator through the
  // Factorial series keeps the coefficients in wolframscript's canonical form
  // (e.g. (6*EulerGamma^2 + Pi^2)/12), which the generic `.../x` Laurent
  // division would otherwise re-fold into (EulerGamma^2 + Pi^2/6)/2.
  if matches!(&x0, Expr::Integer(0))
    && let Expr::FunctionCall { name, args: ga } = &args[0]
    && name == "Gamma"
    && ga.len() == 1
    && matches!(&ga[0], Expr::Identifier(n) if *n == var_name)
  {
    let fact_series = series_ast(&[
      call1("Factorial", ga[0].clone()),
      Expr::List(
        vec![ga[0].clone(), Expr::Integer(0), Expr::Integer(order + 1)].into(),
      ),
    ])?;
    if let Expr::FunctionCall { name, args: sd } = &fact_series
      && name == "SeriesData"
      && sd.len() == 6
      && let Expr::Integer(nmin) = &sd[3]
      && let Expr::Integer(nmax) = &sd[4]
      && let Expr::Integer(den) = &sd[5]
    {
      let data = vec![
        sd[0].clone(),
        sd[1].clone(),
        sd[2].clone(),
        Expr::Integer(nmin - den),
        Expr::Integer(nmax - den),
        sd[5].clone(),
      ];
      return Ok(call("SeriesData", data));
    }
  }

  // Laurent sums: the direct coefficient path samples the integrand near x0
  // and chokes on a summand with a pole there (e.g. `1/x + 1 + x` yields
  // ComplexInfinity coefficients). Series is linear, so when some summand is
  // singular at x0, expand each summand on its own and add the results — each
  // single term (including a bare `1/x`) expands correctly, and SeriesData
  // addition recombines them. Analytic sums (all summands finite at x0) fall
  // through to the normal path unchanged.
  {
    let terms = additive_terms(&args[0]);
    if terms.len() >= 2 {
      let needs_split = terms.iter().any(|t| {
        // A pole at x0: the direct coefficient sampling chokes on it. The
        // probe is quiet: its `Power::infy` is an artifact of the check.
        let at_x0 = probe_val_for_parts(t, &var_name, &x0);
        let has_pole = matches!(
          at_x0,
          Ok(Expr::Identifier(ref s))
            if s == "ComplexInfinity" || s == "Indeterminate" || s == "Infinity"
        ) || matches!(
          at_x0,
          Ok(Expr::FunctionCall { ref name, .. }) if name == "DirectedInfinity"
        );
        // A fractional leading power of (x - x0) needs the Puiseux path, which
        // applies to a single term — so split the sum and expand each.
        // Mixed-denominator SeriesData add correctly.
        let is_fractional =
          leading_fractional_power(t, &var_name, &x0).is_some();
        has_pole || is_fractional
      });
      if needs_split {
        let mut expanded: Vec<Expr> = Vec::with_capacity(terms.len());
        for t in &terms {
          let mut term_args = vec![t.clone(), args[1].clone()];
          term_args.extend(option_args.clone());
          expanded.push(series_ast(&term_args)?);
        }
        return crate::evaluator::evaluate_function_call_ast("Plus", &expanded);
      }
    }
  }

  // Puiseux (fractional-power) expansion about x0. The direct path assumes
  // integer powers and evaluates 0^(p/q); instead, factor f = (x-x0)^(p/q) g(x)
  // with g analytic at x0, expand g normally about x0, and shift exponents by
  // p/q. The result is a SeriesData with den = q whose coefficients are g's
  // coefficients interleaved with q-1 zeros (consecutive numerators step by q).
  if let Some(((p, q), g)) = leading_fractional_power(&args[0], &var_name, &x0)
  {
    // Expand g to enough integer orders M so that p/q + M reaches `order`.
    // M = max(0, floor(order - p/q)) = max(0, floor((order*q - p)/q)).
    let m = (((order * q - p) as f64) / q as f64).floor() as i128;
    let m = m.max(0);
    let g_series = series_ast(&[
      g,
      Expr::List(
        vec![
          Expr::Identifier(var_name.clone()),
          x0.clone(),
          Expr::Integer(m),
        ]
        .into(),
      ),
    ])?;
    // Map integer power k -> coefficient g_k (default 0).
    let g_coeff = |k: i128| -> Expr {
      match &g_series {
        Expr::FunctionCall { name, args: sd }
          if name == "SeriesData" && sd.len() == 6 =>
        {
          if let (Expr::List(cs), Some(gnmin)) =
            (&sd[2], crate::functions::math_ast::expr_to_i128(&sd[3]))
          {
            let idx = k - gnmin;
            if idx >= 0 && (idx as usize) < cs.len() {
              return cs[idx as usize].clone();
            }
          }
          Expr::Integer(0)
        }
        // g analytic and free of var (e.g. g == 1): only the k=0 coefficient.
        other => {
          if k == 0 {
            other.clone()
          } else {
            Expr::Integer(0)
          }
        }
      }
    };
    // Build coefficients at consecutive numerators p, p+1, ..., p + m*q.
    let mut coeffs: Vec<Expr> = Vec::with_capacity((m * q + 1) as usize);
    for j in 0..=(m * q) {
      coeffs.push(if j % q == 0 {
        g_coeff(j / q)
      } else {
        Expr::Integer(0)
      });
    }
    // Trim trailing zero coefficients (nmax still records the O-term).
    while coeffs.len() > 1 && matches!(coeffs.last(), Some(Expr::Integer(0))) {
      coeffs.pop();
    }
    let nmax = (order * q).max(p) + 1;
    let data = vec![
      Expr::Identifier(var_name.clone()),
      x0.clone(),
      Expr::List(coeffs.into()),
      Expr::Integer(p),
      Expr::Integer(nmax),
      Expr::Integer(q),
    ];
    return Ok(call("SeriesData", data));
  }

  // Series expansion at Infinity: substitute x -> 1/t, simplify, expand at
  // t = 0, then relabel the resulting SeriesData to base Infinity (a t^k term
  // at 0 is an x^-k term at Infinity, so the coefficients/exponents carry over
  // unchanged). Restricted to rational functions of the expansion variable so
  // that special functions (ExpIntegralEi, Log, …) keep their dedicated
  // asymptotic handlers further below.
  fn is_rational_function(expr: &Expr) -> bool {
    use BinaryOperator as B;
    match expr {
      Expr::Integer(_)
      | Expr::Real(_)
      | Expr::BigInteger(_)
      | Expr::Identifier(_) => true,
      Expr::BinaryOp { op, left, right } => match op {
        B::Plus | B::Minus | B::Times | B::Divide => {
          is_rational_function(left) && is_rational_function(right)
        }
        B::Power => {
          is_rational_function(left)
            && matches!(right.as_ref(), Expr::Integer(_))
        }
        _ => false,
      },
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => is_rational_function(operand),
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Plus" | "Times" => args.iter().all(is_rational_function),
        "Power" => {
          args.len() == 2
            && is_rational_function(&args[0])
            && matches!(&args[1], Expr::Integer(_))
        }
        "Rational" => true,
        _ => false,
      },
      _ => false,
    }
  }
  if matches!(&x0, Expr::Identifier(s) if s == "Infinity")
    && is_rational_function(&args[0])
  {
    let temp = format!("{var_name}$si");
    let recip = pow(Expr::Identifier(temp.clone()), Expr::Integer(-1));
    let substituted =
      crate::syntax::substitute_variable(&args[0], &var_name, &recip);
    // Compute the t = 0 expansion of the substituted form quietly: a function
    // that grows at infinity yields a pole at t = 0, whose intermediate
    // evaluation can emit spurious `Power::infy` messages even though the final
    // SeriesData is correct. wolframscript emits no such message here.
    crate::push_quiet();
    let inner_result: Result<Expr, InterpreterError> = (|| {
      // Cancel[Together[…]] clears the nested 1/t fractions and reduces the
      // result to a single canceled rational so the t = 0 expansion is clean.
      let simplified = crate::evaluator::evaluate_expr_to_expr(&call(
        "Cancel",
        vec![call1("Together", substituted)],
      ))?;
      let spec = Expr::List(
        vec![
          Expr::Identifier(temp.clone()),
          Expr::Integer(0),
          Expr::Integer(order),
        ]
        .into(),
      );
      let mut inner_args = vec![simplified, spec];
      inner_args.extend(option_args.clone());
      series_ast(&inner_args)
    })();
    crate::pop_quiet();
    let inner = inner_result?;
    if let Expr::FunctionCall {
      name: sd_name,
      args: sd,
    } = &inner
      && sd_name == "SeriesData"
      && sd.len() == 6
      && let Expr::List(coeffs) = &sd[2]
      && !coeffs.is_empty()
      && coeffs.iter().all(|c| is_constant_wrt(c, &temp))
    {
      let mut new_sd = sd.to_vec();
      new_sd[0] = Expr::Identifier(var_name.clone());
      new_sd[1] = id_expr("Infinity");
      return Ok(call("SeriesData", new_sd));
    }
    // Could not produce a clean expansion — leave the call symbolic instead of
    // emitting a bogus SeriesData.
    return Ok(unevaluated("Series", args));
  }

  // Series[QFactorial[n, q], {q, 0, k}] — expand the q-factorial directly
  // as the polynomial product (1+q)·(1+q+q²)·…·(1+q+…+q^{n-1}), truncating
  // at each step. The default Series path tries to expand the rational
  // form (1-q^n)/(1-q) which blows up combinatorially.
  if let Expr::FunctionCall {
    name: qf_name,
    args: qf_args,
  } = &args[0]
    && qf_name == "QFactorial"
    && qf_args.len() == 2
    && matches!(&qf_args[1], Expr::Identifier(v) if v == &var_name)
    && matches!(&x0, Expr::Integer(0))
    && order >= 0
    && let Expr::Integer(n) = &qf_args[0]
    && *n >= 0
  {
    return Ok(qfactorial_series_at_zero(&var_name, *n as usize, order));
  }

  // Series[BarnesG[x], {x, 0, n}] — the direct-differentiation path stalls
  // because BarnesG'[0] is formally indeterminate. Inject the closed-form
  // coefficients from the asymptotic expansion at z = 0 instead.
  if let Expr::FunctionCall {
    name: bname,
    args: bargs,
  } = &args[0]
    && bname == "BarnesG"
    && bargs.len() == 1
    && matches!(&bargs[0], Expr::Identifier(v) if v == &var_name)
    && matches!(&x0, Expr::Integer(0))
    && order >= 1
  {
    return Ok(barnes_g_series_at_zero(&var_name, order));
  }

  // Series[x!, {x, 0, n}] — coefficients involve PolyGamma derivatives at 1
  // (ψ′(1) = π²/6, etc.) that Woxi does not reduce to closed form. Inject the
  // known low-order coefficients so the result matches wolframscript.
  if let Expr::FunctionCall {
    name: fname,
    args: fargs,
  } = &args[0]
    && fname == "Factorial"
    && fargs.len() == 1
    && matches!(&fargs[0], Expr::Identifier(v) if v == &var_name)
    && matches!(&x0, Expr::Integer(0))
    && (0..=2).contains(&order)
  {
    return Ok(factorial_series_at_zero(&var_name, order));
  }

  // Series[x!!, {x, 0, n}] — same issue as Factorial: low-order coefficients
  // involve closed-form combinations of EulerGamma, Log[2], Log[Pi] and Pi^2.
  if let Expr::FunctionCall {
    name: f2name,
    args: f2args,
  } = &args[0]
    && f2name == "Factorial2"
    && f2args.len() == 1
    && matches!(&f2args[0], Expr::Identifier(v) if v == &var_name)
    && matches!(&x0, Expr::Integer(0))
    && (0..=2).contains(&order)
  {
    return Ok(factorial2_series_at_zero(&var_name, order));
  }

  // Series[Hyperfactorial[x], {x, 0, n}] — closed-form low-order Taylor
  // coefficients at 0 involve Log[2*Pi], EulerGamma, and Log[2*Pi]^2.
  if let Expr::FunctionCall {
    name: hfname,
    args: hfargs,
  } = &args[0]
    && hfname == "Hyperfactorial"
    && hfargs.len() == 1
    && matches!(&hfargs[0], Expr::Identifier(v) if v == &var_name)
    && matches!(&x0, Expr::Integer(0))
    && (0..=2).contains(&order)
  {
    return Ok(hyperfactorial_series_at_zero(&var_name, order));
  }

  // Series[Pochhammer[x, 1/2], {x, 0, n}] — closed-form low-order expansion.
  // Pochhammer[x, a] = Gamma[x + a] / Gamma[x] is singular at x = 0, so the
  // direct-Derivative path produces `Pochhammer[0, 1/2]` and partial
  // derivatives that Woxi can't reduce. Inject the known coefficients.
  if let Expr::FunctionCall {
    name: pname,
    args: pargs,
  } = &args[0]
    && pname == "Pochhammer"
    && pargs.len() == 2
    && matches!(&pargs[0], Expr::Identifier(v) if v == &var_name)
    && matches!(&pargs[1], Expr::FunctionCall { name: rn, args: ra }
      if rn == "Rational"
        && ra.len() == 2
        && matches!(&ra[0], Expr::Integer(1))
        && matches!(&ra[1], Expr::Integer(2)))
    && matches!(&x0, Expr::Integer(0))
    && (0..=2).contains(&order)
  {
    return Ok(pochhammer_half_series_at_zero(&var_name, order));
  }

  // Series[FactorialPower[x, n], {x, 0, ord}] — FactorialPower[x, n] with
  // positive integer n is the polynomial x*(x-1)*(x-2)*...*(x-n+1) whose
  // coefficients are signed Stirling numbers of the first kind. The
  // direct-differentiation path leaves `Derivative[k, 0][FactorialPower]`
  // placeholders; inject the polynomial coefficients instead.
  if let Expr::FunctionCall {
    name: fpname,
    args: fpargs,
  } = &args[0]
    && fpname == "FactorialPower"
    && fpargs.len() == 2
    && matches!(&fpargs[0], Expr::Identifier(v) if v == &var_name)
    && let Expr::Integer(n) = &fpargs[1]
    && *n >= 0
    && matches!(&x0, Expr::Integer(0))
    && order >= 0
  {
    return Ok(factorial_power_series_at_zero(&var_name, *n, order));
  }

  // Series[WeberE[v, z], {z, 0, n}] and Series[AngerJ[v, z], {z, 0, n}] —
  // the direct-Derivative path stalls because Woxi can't reduce
  // `Derivative[0, k][WeberE][v, 0]` symbolically. Inject the closed-form
  // coefficients (Cos/Sin and (v^2 - j^2) factors) instead. Skip for integer
  // ν, where the formula has 0/0 indeterminate forms (and AngerJ[n, x] is
  // BesselJ[n, x] anyway).
  if let Expr::FunctionCall {
    name: webname,
    args: webargs,
  } = &args[0]
    && (webname == "WeberE" || webname == "AngerJ")
    && webargs.len() == 2
    && matches!(&webargs[1], Expr::Identifier(v) if v == &var_name)
    && !matches!(&webargs[0], Expr::Integer(_))
    && matches!(&x0, Expr::Integer(0))
    && order >= 0
  {
    let is_weber = webname == "WeberE";
    return Ok(weber_anger_series_at_zero(
      &var_name,
      &webargs[0],
      order,
      is_weber,
    ));
  }

  // LucasL[n, var] with non-integer n: rewrite using the closed-form
  // first dominant root `((x + Sqrt[x^2 + 4])/2)^n`. Series of this
  // form yields the same coefficients as Wolfram's `Series[LucasL[n, x], …]`
  // (the second-root contribution drops out of the real series).
  if let Expr::FunctionCall {
    name: lname,
    args: largs,
  } = &args[0]
    && lname == "LucasL"
    && largs.len() == 2
    && matches!(&largs[1], Expr::Identifier(v) if v == &var_name)
    && !matches!(&largs[0], Expr::Integer(_))
  {
    let n_expr = largs[0].clone();
    let x_expr = largs[1].clone();
    // ((x + Sqrt[x^2 + 4])/2)^n
    let rewritten = pow(
      times(vec![
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
        plus(vec![
          x_expr.clone(),
          call1(
            "Sqrt",
            plus(vec![Expr::Integer(4), pow(x_expr, Expr::Integer(2))]),
          ),
        ]),
      ]),
      n_expr,
    );
    let mut new_args = vec![rewritten, args[1].clone()];
    new_args.extend(option_args.clone());
    return series_ast(&new_args);
  }

  // Try fast coefficient-based computation for known functions
  if let Some((rat_coeffs, nmin)) =
    try_fast_series(&args[0], &var_name, &x0, order)
  {
    let mut coefficients: Vec<Expr> =
      rat_coeffs.iter().map(|r| rat_to_expr(*r)).collect();
    let mut actual_nmin = nmin;

    // Strip leading zeros
    while !coefficients.is_empty()
      && matches!(coefficients[0], Expr::Integer(0))
    {
      coefficients.remove(0);
      actual_nmin += 1;
    }

    // Strip trailing zeros
    while coefficients.len() > 1
      && matches!(coefficients.last(), Some(Expr::Integer(0)))
    {
      coefficients.pop();
    }

    if coefficients.is_empty() {
      return empty_series_at_valuation(&args[0], &var_name, &x0, order);
    }
    let data = vec![
      Expr::Identifier(var_name),
      x0,
      Expr::List(coefficients.into()),
      Expr::Integer(actual_nmin),
      Expr::Integer(order + 1),
      Expr::Integer(1),
    ];
    return Ok(call("SeriesData", data));
  }

  // Fast path for ExpIntegralEi series
  if let Expr::FunctionCall {
    name: fname,
    args: fargs,
  } = &args[0]
    && fname == "ExpIntegralEi"
    && fargs.len() == 1
    && matches!(&fargs[0], Expr::Identifier(v) if v == &var_name)
  {
    if matches!(&x0, Expr::Integer(0)) {
      // Series[ExpIntegralEi[x], {x, 0, n}]
      // Ei(x) = EulerGamma + Log[|x|] + Σ_{k=1}^n x^k / (k * k!)
      // For x > 0: Ei(x) = EulerGamma + Log[x] + ...
      // For x < 0: Ei(x) = EulerGamma + Log[-x] + ...
      // Check Assumptions option for sign of x
      let mut assume_negative = false;
      for opt in &option_args {
        if let Expr::Rule {
          pattern,
          replacement,
        } = opt
          && matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Assumptions")
        {
          // Check if the assumption is x < 0
          if let Expr::Comparison {
            operands,
            operators,
          } = replacement.as_ref()
            && operands.len() == 2
            && matches!(&operands[0], Expr::Identifier(v) if v == &var_name)
            && matches!(&operands[1], Expr::Integer(0))
            && operators.len() == 1
            && matches!(&operators[0], ComparisonOp::Less)
          {
            assume_negative = true;
          }
        }
      }

      let log_arg = if assume_negative {
        // Log[-x]
        neg(Expr::Identifier(var_name.clone()))
      } else {
        // Log[x]
        Expr::Identifier(var_name.clone())
      };
      let c0 = plus(vec![id_expr("EulerGamma"), call1("Log", log_arg)]);
      let mut coefficients = vec![c0];
      let mut factorial: i128 = 1;
      for k in 1..=order {
        factorial *= k;
        // c_k = 1 / (k * k!)
        coefficients.push(rat_to_expr((1, k * factorial)));
      }
      let data = vec![
        Expr::Identifier(var_name),
        x0,
        Expr::List(coefficients.into()),
        Expr::Integer(0),
        Expr::Integer(order + 1),
        Expr::Integer(1),
      ];
      return Ok(call("SeriesData", data));
    }

    if matches!(&x0, Expr::Identifier(s) if s == "Infinity" || s == "DirectedInfinity")
      || matches!(&x0, Expr::FunctionCall { name, args: a } if name == "DirectedInfinity" && a.len() == 1 && matches!(&a[0], Expr::Integer(1)))
    {
      // Series[ExpIntegralEi[x], {x, Infinity, n}]
      // Asymptotic expansion: Ei(x) ~ E^x/x * Σ_{k=0}^{n-1} k!/x^k + regularization
      // The result in terms of SeriesData at Infinity:
      // SeriesData[x, Infinity, {coeffs...}, -1, -(n+1), -1]
      // where coefficients are k! (factorials)
      // But the output format from Wolfram is specific. Let me construct it differently.
      // Actually, Wolfram returns it as a proper SeriesData which // Normal gives the expression.
      //
      // Normal of the asymptotic expansion gives:
      // E^x * Sum[k!/x^(k+1), {k, 0, n-1}] + (Log[-1/x] - Log[-x] + 2*Log[x])/2
      //
      // Let me construct the SeriesData directly.
      // SeriesData[x, Infinity, {1, 1, 2, 6, 24, 120, ...}, 1, n+1, 1]
      // where the coefficients are k! and the powers are x^(-k-1)
      // The convention for series at infinity is different.

      // Build the Normal form directly since the SeriesData at infinity is complex
      // E^x*(n!/x^(n+1) + ... + 1/x^2 + 1/x) + (Log[-1/x] - Log[-x] + 2*Log[x])/2
      let mut exp_terms = Vec::new();
      let mut fact: i128 = 1;
      for k in 0..order {
        if k > 0 {
          fact *= k;
        }
        // k!/x^(k+1) = fact * Power[x, -(k+1)]
        let power =
          pow(Expr::Identifier(var_name.clone()), Expr::Integer(-(k + 1)));
        if fact == 1 {
          exp_terms.push(power);
        } else {
          exp_terms.push(times(vec![Expr::Integer(fact), power]));
        }
      }
      // Reverse to show highest power first (matching Wolfram output order)
      exp_terms.reverse();

      // E^x * (sum of terms)
      let exp_x = pow(const_expr("E"), Expr::Identifier(var_name.clone()));
      let exp_part = times({
        let mut a = vec![exp_x];
        if exp_terms.len() == 1 {
          a.push(exp_terms.into_iter().next().unwrap());
        } else {
          a.push(plus(exp_terms));
        }
        a
      });

      // Regularization term: (Log[-1/x] - Log[-x] + 2*Log[x])/2
      let log_neg_inv_x = call1(
        "Log",
        times(vec![
          Expr::Integer(-1),
          pow(Expr::Identifier(var_name.clone()), Expr::Integer(-1)),
        ]),
      );
      let log_neg_x = call1("Log", neg(Expr::Identifier(var_name.clone())));
      let two_log_x = times(vec![
        Expr::Integer(2),
        call1("Log", Expr::Identifier(var_name.clone())),
      ]);
      let log_sum = plus(vec![log_neg_inv_x, neg(log_neg_x), two_log_x]);
      let reg_term = div2(log_sum, Expr::Integer(2));

      let result = plus2(exp_part, reg_term);
      return Ok(result);
    }
  }

  // Quotient with a removable singularity or pole at x0: the direct Taylor
  // loop below evaluates f^(k)(x0) by substitution, which yields Indeterminate
  // or ComplexInfinity when numerator and denominator both vanish (e.g.
  // Sin[x]/x → 1 - x^2/6 + ...). Detect that case and fall back to
  // power-series long division of numerator by denominator.
  {
    let probe = crate::syntax::substitute_variable(&args[0], &var_name, &x0);
    // Evaluate the probe quietly: substituting x0 into a removable singularity
    // (e.g. Sin[x]/x → 0/0) intentionally produces ComplexInfinity/Indeterminate
    // here, which would otherwise emit spurious `Power::infy`/`Infinity::indet`
    // messages even though we recover the correct series below. wolframscript
    // emits no such message for these expansions. Snapshot/restore the message
    // buffers around the probe (push_quiet only silences printing, not capture).
    let snapshot = crate::snapshot_warnings();
    crate::push_quiet();
    let probe_val = crate::evaluator::evaluate_expr_to_expr(&probe);
    crate::pop_quiet();
    crate::restore_warnings(snapshot);
    if let Ok(val) = probe_val
      && is_singular_series_value(&val)
      && let Some((num, den)) = split_for_series(&args[0])
      && let Some(series) =
        try_series_quotient(&num, &den, &var_name, &x0, order)
    {
      return Ok(series);
    }
    if let Ok(val) = probe_val_for_parts(&args[0], &var_name, &x0)
      && is_singular_series_value(&val)
      && let Some(series) = try_series_by_parts(&args[0], &var_name, &x0, order)
    {
      return Ok(series);
    }
  }

  // Compute Taylor coefficients: f^(k)(x0) / k!
  let mut coefficients = Vec::new();
  let mut current_expr = args[0].clone();

  // k! computed incrementally as a BigInt: a fixed-width accumulator
  // overflows once `order` climbs into the 30s (34! already exceeds
  // i128::MAX), which a high-order `Series[…, {x, 0, 100}]` reaches easily.
  let mut factorial = num_bigint::BigInt::from(1);
  for k in 0..=order {
    // Evaluate current derivative at x0
    let substituted =
      crate::syntax::substitute_variable(&current_expr, &var_name, &x0);
    let value = crate::evaluator::evaluate_expr_to_expr(&substituted)?;

    if k >= 1 {
      factorial *= num_bigint::BigInt::from(k);
    }

    // Coefficient = value / k!
    let coeff = if matches!(&value, Expr::Integer(0)) {
      Expr::Integer(0)
    } else if factorial == num_bigint::BigInt::from(1) {
      value
    } else {
      // value / factorial
      match &value {
        Expr::Integer(n) => crate::functions::math_ast::make_rational_expr(
          &num_bigint::BigInt::from(*n),
          &factorial,
        ),
        // Handle Rational[n, d] / factorial → Rational[n, d*factorial] simplified
        Expr::FunctionCall { name, args: rargs }
          if name == "Rational"
            && rargs.len() == 2
            && matches!(&rargs[0], Expr::Integer(_))
            && matches!(&rargs[1], Expr::Integer(_)) =>
        {
          if let (Expr::Integer(n), Expr::Integer(d)) = (&rargs[0], &rargs[1]) {
            crate::functions::math_ast::make_rational_expr(
              &num_bigint::BigInt::from(*n),
              &(num_bigint::BigInt::from(*d) * &factorial),
            )
          } else {
            div2(
              value,
              crate::functions::math_ast::bigint_to_expr(factorial.clone()),
            )
          }
        }
        _ => {
          // value / factorial — fold the factorial into any leading
          // numeric coefficient via times_ast so e.g.
          // `Times[Rational[1, 2], Derivative[…]] / 2` collapses to
          // `Times[Rational[1, 4], Derivative[…]]` rather than leaving a
          // `BinaryOp::Divide` outside.
          let inv = call(
            "Rational",
            vec![
              Expr::Integer(1),
              crate::functions::math_ast::bigint_to_expr(factorial.clone()),
            ],
          );
          let val_clone = value.clone();
          crate::functions::math_ast::times_ast(&[value, inv]).unwrap_or_else(
            |_| {
              div2(
                val_clone,
                crate::functions::math_ast::bigint_to_expr(factorial.clone()),
              )
            },
          )
        }
      }
    };

    // Re-evaluate the coefficient so nested rational sub-expressions
    // collapse to a single canonical fraction. Without this the Taylor
    // expansion of `((x + Sqrt[x^2 + 4])/2)^(3/2)` keeps coefficients
    // like `((3*1)/8 + (3*1/2)/8)/2` instead of `9/32`, and so e.g.
    // `Series[LucasL[3/2, x], {x, 0, 5}]` doesn't match wolframscript.
    let coeff_simplified =
      crate::evaluator::evaluate_expr_to_expr(&coeff).unwrap_or(coeff);
    coefficients.push(coeff_simplified);

    // Differentiate for the next iteration (unless this is the last)
    if k < order {
      current_expr = match differentiate(&current_expr, &var_name) {
        Ok(d) => simplify(d),
        Err(_) => {
          return Ok(unevaluated("Series", args));
        }
      };
    }
  }

  // Strip leading zero coefficients and adjust nmin
  let mut nmin: i128 = 0;
  while !coefficients.is_empty() && matches!(coefficients[0], Expr::Integer(0))
  {
    coefficients.remove(0);
    nmin += 1;
  }

  // No term up to the order: Wolfram answers with the empty series that
  // starts at the first power the expansion does reach
  // (`Series[x^3/(1 - x), {x, 0, 1}]` is `SeriesData[x, 0, {}, 3, 3, 1]`),
  // which is still a series to multiply or add. An expression that is
  // zero altogether stays 0.
  if coefficients.is_empty() {
    return empty_series_at_valuation(&args[0], &var_name, &x0, order);
  }

  // Strip trailing zero coefficients (wolframscript drops them from the
  // coefficient list while keeping the truncation order nmax). The leading
  // strip above guarantees the first element is nonzero, so this never empties
  // the list.
  while coefficients.len() > 1
    && matches!(coefficients.last(), Some(Expr::Integer(0)))
  {
    coefficients.pop();
  }

  // Build SeriesData[x, x0, {c0, c1, ...}, nmin, nmax, 1]
  let data = vec![
    Expr::Identifier(var_name),
    x0,
    Expr::List(coefficients.into()),
    Expr::Integer(nmin),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  Ok(call("SeriesData", data))
}

/// Expand each coefficient of a SeriesData in a new variable.
/// Used for multivariate Series: each coefficient becomes a SeriesData in the new variable.
fn expand_series_data_coefficients(
  series: &Expr,
  spec: &Expr,
) -> Result<Expr, InterpreterError> {
  // series should be SeriesData[var, x0, {coeffs}, nmin, nmax, den]
  if let Expr::FunctionCall { name, args } = series
    && name == "SeriesData"
    && args.len() == 6
    && let Expr::List(coeffs) = &args[2]
  {
    // Expand each coefficient in the new variable
    let mut new_coeffs = Vec::new();
    for c in coeffs {
      let expanded = series_ast(&[c.clone(), spec.clone()])?;
      new_coeffs.push(expanded);
    }
    let data = vec![
      args[0].clone(), // var
      args[1].clone(), // x0
      Expr::List(new_coeffs.into()),
      args[3].clone(), // nmin
      args[4].clone(), // nmax
      args[5].clone(), // den
    ];
    return Ok(call("SeriesData", data));
  }
  // If not a SeriesData, just expand the expression
  series_ast(&[series.clone(), spec.clone()])
}

/// NIntegrate[expr, {var, lo, hi}] - Numerical integration
/// Detect `Exp[α·var²]` integrand where `α` is constant w.r.t. `var` —
/// matches `Exp[arg]` (FunctionCall), `E^arg` (BinaryOp::Power), and
/// `Power[E, arg]` (FunctionCall) shapes. The inner `arg` must
/// factor as `α · var^2` (any order, optional unary `-` baked into α).
/// Returns the α coefficient when matched.
fn detect_gaussian_coefficient(
  integrand: &Expr,
  var_name: &str,
) -> Option<Expr> {
  // Peel `Exp[arg]` or `E^arg`.
  let arg: &Expr = match integrand {
    Expr::FunctionCall { name, args } if name == "Exp" && args.len() == 1 => {
      &args[0]
    }
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && (matches!(&args[0], Expr::Identifier(s) if s == "E")
          || matches!(&args[0], Expr::Constant(s) if s == "E")) =>
    {
      &args[1]
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Identifier(s) if s == "E")
      || matches!(left.as_ref(), Expr::Constant(s) if s == "E") =>
    {
      right.as_ref()
    }
    _ => return None,
  };

  // `arg` should be `α · var^2` (possibly with α split into multiple
  // factors). Collect all multiplicative factors, separate out the
  // `var^2`, and take the product of everything else as `α`.
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(arg);
  let mut var_sq_count = 0;
  let mut alpha_factors: Vec<Expr> = Vec::new();
  for f in &factors {
    let is_var_sq = match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        matches!(left.as_ref(), Expr::Identifier(s) if s == var_name)
          && matches!(right.as_ref(), Expr::Integer(2))
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        matches!(&args[0], Expr::Identifier(s) if s == var_name)
          && matches!(&args[1], Expr::Integer(2))
      }
      _ => false,
    };
    if is_var_sq {
      var_sq_count += 1;
      continue;
    }
    // Anything that mentions `var` disqualifies the match.
    if !is_constant_wrt(f, var_name) {
      return None;
    }
    alpha_factors.push(f.clone());
  }
  if var_sq_count != 1 {
    return None;
  }
  let alpha = if alpha_factors.is_empty() {
    Expr::Integer(1)
  } else if alpha_factors.len() == 1 {
    alpha_factors.into_iter().next().unwrap()
  } else {
    times(alpha_factors)
  };
  crate::evaluator::evaluate_expr_to_expr(&alpha).ok()
}

/// Build `Sqrt[π/(-α)] · (Erf[hi·Sqrt[-α]] − Erf[lo·Sqrt[-α]]) / 2` as
/// a fully evaluated `Expr`. When `precision` is `Some(p)`, wraps the
/// result in `N[..., p]` so the output is a `p`-digit BigFloat.
fn gaussian_closed_form_integral(
  alpha: &Expr,
  lo: f64,
  hi: f64,
  precision: Option<i128>,
) -> Result<Expr, InterpreterError> {
  // Build `-α` and `Sqrt[-α]` as exact expressions so high-precision
  // evaluation later doesn't suffer f64-to-Real downcasting.
  let neg_alpha = neg(alpha.clone());
  let neg_alpha_eval = crate::evaluator::evaluate_expr_to_expr(&neg_alpha)?;
  let sqrt_neg_alpha = call1("Sqrt", neg_alpha_eval.clone());
  let pi_over_neg_alpha = div2(const_expr("Pi"), neg_alpha_eval.clone());
  let sqrt_pi_over = call1("Sqrt", pi_over_neg_alpha);

  let bound_expr = |v: f64| -> Expr {
    // Bounds come in as f64; turn integer-valued ones back into exact
    // Integers (so e.g. lo=-1, hi=1 → exact -1, 1).
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e18 {
      Expr::Integer(v as i128)
    } else {
      Expr::Real(v)
    }
  };
  let hi_arg = times(vec![bound_expr(hi), sqrt_neg_alpha.clone()]);
  let lo_arg = times(vec![bound_expr(lo), sqrt_neg_alpha]);
  let erf_hi = call1("Erf", hi_arg);
  let erf_lo = call1("Erf", lo_arg);
  let diff = minus2(erf_hi, erf_lo);
  let half = div2(diff, Expr::Integer(2));
  let result_symbolic = times(vec![sqrt_pi_over, half]);

  if let Some(p) = precision {
    let n_call = call("N", vec![result_symbolic, Expr::Integer(p)]);
    return crate::evaluator::evaluate_expr_to_expr(&n_call);
  }
  // No WorkingPrecision: f64.
  let n_call = call1("N", result_symbolic);
  crate::evaluator::evaluate_expr_to_expr(&n_call)
}

/// `` NIntegrate`GaussRuleData[n, MachinePrecision] ``: the `n`-point
/// Gauss–Legendre rule on `[0, 1]` as `{abscissas, weights, {}}`, the
/// abscissas ascending (the empty third list holds the error weights, which
/// a plain Gauss rule has none of).
pub fn gauss_rule_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("NIntegrate`GaussRuleData", args);
  let n = match &args[0] {
    Expr::Integer(n) if *n >= 1 && *n <= 100_000 => *n as usize,
    _ => {
      crate::emit_message(&format!(
        "NIntegrate`GaussRuleData::intpm: Positive machine-sized integer \
         expected at position 1 in {}.",
        crate::syntax::format_expr(
          &unevaluated(),
          crate::syntax::ExprForm::Output
        )
      ));
      return Ok(Expr::Identifier("$Failed".to_string()));
    }
  };
  if !matches!(&args[1], Expr::Identifier(s) if s == "MachinePrecision") {
    return Ok(unevaluated());
  }
  let mut rule = crate::functions::mesh_region::gauss_legendre_unit(n);
  rule.sort_by(|a, b| a.0.total_cmp(&b.0));
  let column = |f: fn(&(f64, f64)) -> f64| {
    Expr::List(rule.iter().map(|p| Expr::Real(f(p))).collect())
  };
  Ok(Expr::List(
    vec![column(|p| p.0), column(|p| p.1), Expr::List(vec![].into())].into(),
  ))
}

pub fn nintegrate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Machine underflow in the evaluated function is silent here.
  let _silent_underflow = crate::SilentMachineUnderflow::new();
  with_nintegrate_budget(|| nintegrate_ast_impl(args))
}

/// Whether `integrand` takes complex values with a nonzero imaginary part at
/// some sampled point of the real range [lo, hi].
fn integrand_is_complex_on(
  integrand: &Expr,
  var: &str,
  lo: f64,
  hi: f64,
) -> bool {
  let probe = |x: f64| -> bool {
    if !x.is_finite() {
      return false;
    }
    let substituted =
      crate::syntax::substitute_variable(integrand, var, &Expr::Real(x));
    let snapshot = crate::snapshot_warnings();
    crate::push_quiet();
    let value = crate::evaluator::evaluate_expr_to_expr(&substituted);
    crate::pop_quiet();
    crate::restore_warnings(snapshot);
    value.is_ok_and(|v| {
      crate::functions::math_ast::try_eval_to_f64(&v).is_none()
        && crate::functions::math_ast::try_extract_complex_float(&v)
          .is_some_and(|(re, im)| re.is_finite() && im.is_finite())
    })
  };
  let points: Vec<f64> = match (lo.is_finite(), hi.is_finite()) {
    (true, true) => [0.27, 0.61, 0.83]
      .iter()
      .map(|t| lo + (hi - lo) * t)
      .collect(),
    (true, false) => [0.7, 2.3, 5.1].iter().map(|d| lo + d).collect(),
    (false, true) => [0.7, 2.3, 5.1].iter().map(|d| hi - d).collect(),
    (false, false) => vec![-1.3, 0.4, 2.1],
  };
  points.into_iter().any(probe)
}

/// Whether `integrand` evaluates to a (real or complex) number at any of a
/// few interior points of the range.
fn integrand_numeric_somewhere(
  integrand: &Expr,
  var: &str,
  lo: f64,
  hi: f64,
) -> bool {
  let points: Vec<f64> = match (lo.is_finite(), hi.is_finite()) {
    (true, true) => [0.27, 0.5, 0.61, 0.83]
      .iter()
      .map(|t| lo + (hi - lo) * t)
      .collect(),
    (true, false) => [0.7, 2.3, 5.1].iter().map(|d| lo + d).collect(),
    (false, true) => [0.7, 2.3, 5.1].iter().map(|d| hi - d).collect(),
    (false, false) => vec![-1.3, 0.4, 2.1],
  };
  points.into_iter().any(|x| {
    let substituted =
      crate::syntax::substitute_variable(integrand, var, &Expr::Real(x));
    let snapshot = crate::snapshot_warnings();
    crate::push_quiet();
    // Numericized as the sampler numericizes it: an inner Integrate with no
    // closed form is a number once N turns it into an NIntegrate.
    let value = crate::evaluator::evaluate_expr_to_expr(&call1("N", substituted));
    crate::pop_quiet();
    crate::restore_warnings(snapshot);
    value.is_ok_and(|v| {
      crate::functions::math_ast::try_eval_to_f64(&v).is_some()
        || crate::functions::math_ast::try_extract_complex_float(&v).is_some()
        || matches!(&v, Expr::Identifier(s) if s == "Indeterminate" || s == "ComplexInfinity")
    })
  })
}

/// The base of a fractional power, whose zero can be a branch point or an
/// endpoint with an unbounded derivative even when the value stays finite.
fn fractional_power_base(expr: &Expr) -> Option<&Expr> {
  let fractional = |power: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(power)
      .is_some_and(|p| p.is_finite() && p.fract() != 0.0)
  };
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if fractional(right) => Some(left),
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some(&args[0])
    }
    Expr::FunctionCall { name, args }
      if name == "Power" && args.len() == 2 && fractional(&args[1]) =>
    {
      Some(&args[0])
    }
    _ => None,
  }
}

/// The points where a `Piecewise` in `integrand` switches pieces: the
/// numeric sides of the comparisons with `var` in its conditions. The
/// integrand is evaluated with `var` symbolic first, so a piecewise
/// function defined elsewhere (`f[x_] := Piecewise[…]`) is seen too.
fn piecewise_breakpoints(integrand: &Expr, var: &str) -> Vec<f64> {
  fn comparison_points(cond: &Expr, var: &str, out: &mut Vec<f64>) {
    let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var);
    let mut chain = |operands: &[Expr]| {
      for pair in operands.windows(2) {
        let other = if is_var(&pair[0]) {
          &pair[1]
        } else if is_var(&pair[1]) {
          &pair[0]
        } else {
          continue;
        };
        if let Some(v) = crate::functions::math_ast::try_eval_to_f64(other) {
          out.push(v);
        }
      }
    };
    match cond {
      Expr::Comparison { operands, .. } => chain(operands),
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Inequality" => {
          let operands: Vec<Expr> = args.iter().step_by(2).cloned().collect();
          chain(&operands);
        }
        "Less" | "LessEqual" | "Greater" | "GreaterEqual" | "Equal"
        | "Unequal" => chain(args),
        "And" | "Or" | "Not" => {
          for a in args {
            comparison_points(a, var, out);
          }
        }
        _ => {}
      },
      Expr::BinaryOp { left, right, .. } => {
        comparison_points(left, var, out);
        comparison_points(right, var, out);
      }
      Expr::UnaryOp { operand, .. } => comparison_points(operand, var, out),
      _ => {}
    }
  }
  // The zero of an argument linear in `var` (`Abs[0.3 - y]`): where `Abs`,
  // `Sign` or a step switches, and where an integrand like
  // `1/Sqrt[Abs[0.3 - y]]` is singular.
  fn linear_root(arg: &Expr, var: &str) -> Option<f64> {
    let at = |x: f64| {
      crate::functions::math_ast::try_eval_to_f64(
        &crate::evaluator::evaluate_expr_to_expr(
          &crate::syntax::substitute_variable(arg, var, &Expr::Real(x)),
        )
        .ok()?,
      )
    };
    let (f0, f1, fh) = (at(0.0)?, at(1.0)?, at(0.5)?);
    let slope = f1 - f0;
    if slope == 0.0
      || (fh - f64::midpoint(f0, f1)).abs()
        > 1e-12 * (1.0 + f0.abs() + f1.abs())
    {
      return None;
    }
    Some(-f0 / slope)
  }
  fn walk(e: &Expr, var: &str, out: &mut Vec<f64>) {
    if let Some(base) = fractional_power_base(e)
      && let Some(root) = linear_root(base, var)
    {
      out.push(root);
    }
    if let Expr::FunctionCall { name, args } = e
      && matches!(
        name.as_str(),
        "Abs" | "RealAbs" | "Sign" | "UnitStep" | "HeavisideTheta" | "Ramp"
      )
      && args.len() == 1
      && let Some(root) = linear_root(&args[0], var)
    {
      out.push(root);
    }
    if let Expr::FunctionCall { name, args } = e
      && name == "Piecewise"
      && let Some(Expr::List(cases)) = args.first()
    {
      for case in cases {
        if let Expr::List(pair) = case
          && pair.len() == 2
        {
          comparison_points(&pair[1], var, out);
        }
      }
    }
    for child in crate::syntax::expr_children(e) {
      walk(child, var, out);
    }
  }
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let symbolic = crate::evaluator::evaluate_expr_to_expr(integrand);
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  let mut out = Vec::new();
  walk(integrand, var, &mut out);
  if let Ok(symbolic) = symbolic {
    walk(&symbolic, var, &mut out);
  }
  out.retain(|v| v.is_finite());
  out
}

/// A limit of integration that is not a number: wolframscript reports
/// The interior point at fraction `t` (in (0, 1)) of the range [lo, hi],
/// stepping a fixed distance in from a finite end of a half-infinite range.
fn region_sample_point(lo: f64, hi: f64, t: f64) -> f64 {
  match (lo.is_finite(), hi.is_finite()) {
    (true, true) => lo + (hi - lo) * t,
    (true, false) => lo + 0.5 + 6.0 * t,
    (false, true) => hi - 0.5 - 6.0 * t,
    (false, false) => -2.0 + 4.0 * t,
  }
}

/// Whether `integrand` evaluates to a number at any of a few interior
/// points of the iterated region `outer` × `inner` (each a `{var, lo, hi}`
/// range; inner bounds may depend on the variables before them).
fn integrand_numeric_somewhere_in_region(
  integrand: &Expr,
  outer: &Expr,
  inner: &[Expr],
) -> bool {
  let ranges: Vec<&Expr> = std::iter::once(outer).chain(inner).collect();
  // A few diagonal points plus a couple of staggered ones, so a singular
  // line through the region does not hide the integrand's values.
  let fractions: [&[f64]; 6] = [
    &[0.5],
    &[0.27],
    &[0.61],
    &[0.83],
    &[0.27, 0.61, 0.83],
    &[0.83, 0.38, 0.17],
  ];
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let numeric = fractions.iter().any(|fr| {
    let mut expr = integrand.clone();
    let mut subs: Vec<(String, Expr)> = Vec::new();
    for (k, r) in ranges.iter().enumerate() {
      let Expr::List(items) = r else { return false };
      let Expr::Identifier(var) = &items[0] else {
        return false;
      };
      let bound = |e: &Expr| -> Option<f64> {
        let mut e = e.clone();
        for (v, val) in &subs {
          e = crate::syntax::substitute_variable(&e, v, val);
        }
        expr_to_bound(&crate::evaluator::evaluate_expr_to_expr(&e).ok()?)
      };
      let (Some(lo), Some(hi)) = (bound(&items[1]), bound(&items[items.len() - 1]))
      else {
        // A bound that is no number is reported by the inner integral.
        return true;
      };
      let x = Expr::Real(region_sample_point(lo, hi, fr[k % fr.len()]));
      expr = crate::syntax::substitute_variable(&expr, var, &x);
      subs.push((var.clone(), x));
    }
    crate::evaluator::evaluate_expr_to_expr(&call1("N", expr)).is_ok_and(|v| {
      crate::functions::math_ast::try_eval_to_f64(&v).is_some()
        || crate::functions::math_ast::try_extract_complex_float(&v).is_some()
        || matches!(&v, Expr::Identifier(s) if s == "Indeterminate" || s == "ComplexInfinity")
    })
  });
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  numeric
}

/// `NIntegrate::nlim` for the first such limit and leaves the call
/// unevaluated.
fn nintegrate_bad_limit(args: &[Expr], var: &str, bounds: &[Expr]) -> Expr {
  let bad = bounds
    .iter()
    .find(|e| {
      expr_to_bound(e).is_none()
        && crate::functions::list_helpers_ast::expr_to_complex_parts(e)
          .is_none()
    })
    .unwrap_or(&bounds[0]);
  crate::emit_message(&format!(
    "NIntegrate::nlim: {var} = {} is not a valid limit of integration.",
    crate::syntax::expr_to_string(bad)
  ));
  unevaluated_nintegrate(args)
}

fn mentions_identifier(expr: &Expr, name: &str) -> bool {
  matches!(expr, Expr::Identifier(n) if n == name)
    || crate::syntax::expr_children(expr)
      .into_iter()
      .any(|c| mentions_identifier(c, name))
}

fn unevaluated_nintegrate(args: &[Expr]) -> Expr {
  Expr::FunctionCall {
    name: "NIntegrate".to_string(),
    args: args.to_vec().into(),
  }
}

thread_local! {
  /// The integrand of the `NIntegrate` call being evaluated, as written and
  /// as evaluated. `NIntegrate` is `HoldAll`, and its messages show the
  /// integrand as written (`1/x^3`, or `g` when `g = 1/x^3`).
  static HELD_INTEGRAND: std::cell::RefCell<Option<(Expr, Expr)>> =
    const { std::cell::RefCell::new(None) };
}

/// Run `f`, an `NIntegrate` call whose integrand is `held` as written and
/// `evaluated` once evaluated, so that its messages can show it as written.
pub fn with_held_integrand<T>(
  held: &Expr,
  evaluated: &Expr,
  f: impl FnOnce() -> T,
) -> T {
  let saved = HELD_INTEGRAND
    .with(|h| h.borrow_mut().replace((held.clone(), evaluated.clone())));
  let result = f();
  HELD_INTEGRAND.with(|h| *h.borrow_mut() = saved);
  result
}

/// `integrand` as written, when it is the integrand of the `NIntegrate`
/// call being evaluated (not a part of it integrated on its own).
fn integrand_as_written(integrand: &Expr) -> Expr {
  HELD_INTEGRAND
    .with(|h| match &*h.borrow() {
      Some((held, evaluated))
        if crate::evaluator::pattern_matching::expr_equal(
          evaluated, integrand,
        ) =>
      {
        Some(held.clone())
      }
      _ => None,
    })
    .unwrap_or_else(|| integrand.clone())
}

/// Whether `integrand` is an odd function of `var`: `f[-x] + f[x]`
/// evaluates to 0, directly or after `Together`.
fn is_odd_integrand(integrand: &Expr, var: &str) -> bool {
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let result = (|| {
    let Ok(f) = crate::evaluator::evaluate_expr_to_expr(integrand) else {
      return false;
    };
    if is_constant_wrt(&f, var) {
      return false;
    }
    let mirrored = crate::syntax::substitute_variable(
      &f,
      var,
      &call(
        "Times",
        vec![Expr::Integer(-1), Expr::Identifier(var.to_string())],
      ),
    );
    let is_zero = |e: &Expr| matches!(e, Expr::Integer(0));
    crate::evaluator::evaluate_expr_to_expr(&call("Plus", vec![f, mirrored]))
      .is_ok_and(|sum| {
        is_zero(&sum)
          || crate::evaluator::evaluate_expr_to_expr(&call1("Together", sum))
            .is_ok_and(|t| is_zero(&t))
      })
  })();
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  result
}

/// `NIntegrate::ilim` for a second argument that is no `{x, a, b, …}`
/// range; the call stays unevaluated.
fn nintegrate_ilim(args: &[Expr]) -> Expr {
  crate::emit_message(&format!(
    "NIntegrate::ilim: Invalid integration variable or limit(s) in {}.",
    crate::syntax::format_expr(&args[1], crate::syntax::ExprForm::Output)
  ));
  call("NIntegrate", args.to_vec())
}

/// Heads that make an integrand change shape inside the region (a
/// condition, a step or kink function): the nested NIntegrate scans for
/// breakpoints when one occurs, and the cubature fast path stays away.
const NINTEGRATE_KINK_HEADS: &[&str] = &[
  "Boole",
  "UnitStep",
  "HeavisideTheta",
  "Piecewise",
  "If",
  "Which",
  "Abs",
  "Min",
  "Max",
  "Floor",
  "Ceiling",
  "Round",
  "Sign",
  "Clip",
  "Mod",
  "RealAbs",
  "UnitBox",
  "UnitTriangle",
  "Greater",
  "Less",
  "GreaterEqual",
  "LessEqual",
];

/// Globally adaptive Genz–Malik cubature (degree-7 rule with an embedded
/// degree-5 error estimate, A. C. Genz and A. A. Malik, J. Comput. Appl.
/// Math. 6 (1980)) of `f` over the box `[lo, hi]` in 2 ≤ n ≤ 15 dimensions:
/// the region with the largest error estimate is halved along the axis of
/// largest fourth difference until the total error meets
/// `max(abs_tol, rel_tol |I|)`. Returns the integral, its error estimate
/// and whether the goal was met before the evaluation budget ran out;
/// `None` when an integrand value is not a finite number.
fn genz_malik_cubature(
  f: &dyn Fn(&[f64]) -> f64,
  lo: &[f64],
  hi: &[f64],
  rel_tol: f64,
  abs_tol: f64,
  max_evals: usize,
) -> Option<(f64, f64, bool)> {
  let n = lo.len();
  if !(2..=15).contains(&n) {
    return None;
  }
  let nf = n as f64;
  let l2 = (9.0_f64 / 70.0).sqrt();
  let l3 = (9.0_f64 / 10.0).sqrt();
  let l4 = l3;
  let l5 = (9.0_f64 / 19.0).sqrt();
  let w1 = (12824.0 - 9120.0 * nf + 400.0 * nf * nf) / 19683.0;
  let w2 = 980.0 / 6561.0;
  let w3 = (1820.0 - 400.0 * nf) / 19683.0;
  let w4 = 200.0 / 19683.0;
  let w5 = 6859.0 / 19683.0 / 2f64.powi(n as i32);
  let e1 = (729.0 - 950.0 * nf + 50.0 * nf * nf) / 729.0;
  let e2 = 245.0 / 486.0;
  let e3 = (265.0 - 100.0 * nf) / 1458.0;
  let e4 = 25.0 / 729.0;
  let ratio = (l2 * l2) / (l3 * l3);
  let evals = std::cell::Cell::new(0usize);
  // (integral, error, split axis) of the box with centre `c`, half-widths `h`.
  let rule = |c: &[f64], h: &[f64]| -> Option<(f64, f64, usize)> {
    let vol: f64 = h.iter().map(|v| 2.0 * v).product();
    let mut x = c.to_vec();
    let eval = |x: &[f64]| -> Option<f64> {
      evals.set(evals.get() + 1);
      let v = f(x);
      v.is_finite().then_some(v)
    };
    let fc = eval(&x)?;
    let (mut s2, mut s3, mut s4, mut s5) = (0.0, 0.0, 0.0, 0.0);
    let mut best = (0usize, -1.0_f64);
    for i in 0..n {
      x[i] = c[i] - l2 * h[i];
      let a = eval(&x)?;
      x[i] = c[i] + l2 * h[i];
      let b = eval(&x)?;
      x[i] = c[i] - l3 * h[i];
      let p = eval(&x)?;
      x[i] = c[i] + l3 * h[i];
      let q = eval(&x)?;
      x[i] = c[i];
      s2 += a + b;
      s3 += p + q;
      let diff = (a + b - 2.0 * fc - ratio * (p + q - 2.0 * fc)).abs();
      if diff > best.1 {
        best = (i, diff);
      }
    }
    for i in 0..n {
      for j in (i + 1)..n {
        for (si, sj) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
          x[i] = c[i] + si * l4 * h[i];
          x[j] = c[j] + sj * l4 * h[j];
          s4 += eval(&x)?;
        }
        x[i] = c[i];
        x[j] = c[j];
      }
    }
    for mask in 0..(1usize << n) {
      for (k, xk) in x.iter_mut().enumerate() {
        let sign = if mask >> k & 1 == 1 { 1.0 } else { -1.0 };
        *xk = c[k] + sign * l5 * h[k];
      }
      s5 += eval(&x)?;
    }
    let i7 = vol * (w1 * fc + w2 * s2 + w3 * s3 + w4 * s4 + w5 * s5);
    let i5 = vol * (e1 * fc + e2 * s2 + e3 * s3 + e4 * s4);
    Some((i7, (i7 - i5).abs(), best.0))
  };
  struct Region {
    c: Vec<f64>,
    h: Vec<f64>,
    value: f64,
    err: f64,
    axis: usize,
  }
  impl PartialEq for Region {
    fn eq(&self, other: &Self) -> bool {
      self.err.total_cmp(&other.err).is_eq()
    }
  }
  impl Eq for Region {}
  impl PartialOrd for Region {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
      Some(self.cmp(other))
    }
  }
  impl Ord for Region {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
      self.err.total_cmp(&other.err)
    }
  }
  let c0: Vec<f64> = lo.iter().zip(hi).map(|(a, b)| 0.5 * (a + b)).collect();
  let h0: Vec<f64> = lo.iter().zip(hi).map(|(a, b)| 0.5 * (b - a)).collect();
  let (value, err, axis) = rule(&c0, &h0)?;
  let (mut total, mut total_err) = (value, err);
  let mut regions = std::collections::BinaryHeap::new();
  regions.push(Region {
    c: c0,
    h: h0,
    value,
    err,
    axis,
  });
  let mut splits = 0usize;
  loop {
    if total_err <= abs_tol.max(rel_tol * total.abs()) {
      // Re-sum to shed the drift of the running totals before deciding.
      total = regions.iter().map(|r| r.value).sum();
      total_err = regions.iter().map(|r| r.err).sum();
      if total_err <= abs_tol.max(rel_tol * total.abs()) {
        return Some((total, total_err, true));
      }
    }
    if evals.get() > max_evals {
      total = regions.iter().map(|r| r.value).sum();
      total_err = regions.iter().map(|r| r.err).sum();
      return Some((total, total_err, false));
    }
    // Halve the worst region along its axis of largest fourth difference.
    let r = regions.pop()?;
    total -= r.value;
    total_err -= r.err;
    let mut h = r.h.clone();
    h[r.axis] *= 0.5;
    for sign in [-1.0, 1.0] {
      let mut c = r.c.clone();
      c[r.axis] += sign * h[r.axis];
      let (value, err, axis) = rule(&c, &h)?;
      total += value;
      total_err += err;
      regions.push(Region {
        c,
        h: h.clone(),
        value,
        err,
        axis,
      });
    }
    splits += 1;
    if splits.is_multiple_of(1024) {
      total = regions.iter().map(|r| r.value).sum();
      total_err = regions.iter().map(|r| r.err).sum();
    }
  }
}

/// Fast path for a smooth integrand over a box in three or more dimensions:
/// the integrand compiled once and integrated by [`genz_malik_cubature`],
/// instead of nesting a whole one-dimensional `NIntegrate` per sample of
/// every outer variable (whose cost grows like the per-dimension sample
/// count to the power of the dimension). `None` when the call does not
/// qualify (options, moving bounds, kinks, non-numeric samples) or the
/// cubature does not converge.
fn nintegrate_box_cubature(
  integrand: &Expr,
  ranges: &[&Expr],
  tolerance: f64,
) -> Option<f64> {
  if ranges.len() < 3 || matches!(integrand, Expr::List(_)) {
    return None;
  }
  if NINTEGRATE_KINK_HEADS.iter().any(|h| {
    crate::functions::math_ast::numeric_utils::expr_contains_head(integrand, h)
  }) || matches!(integrand, Expr::Comparison { .. })
  {
    return None;
  }
  let mut vars = Vec::with_capacity(ranges.len());
  let mut lo = Vec::with_capacity(ranges.len());
  let mut hi = Vec::with_capacity(ranges.len());
  for r in ranges {
    let Expr::List(items) = r else { return None };
    let [Expr::Identifier(v), a, b] = items.as_slice() else {
      return None;
    };
    vars.push(v.clone());
    let bound = |e: &Expr| {
      crate::evaluator::evaluate_expr_to_expr(e)
        .ok()
        .and_then(|e| expr_to_bound(&e))
        .filter(|x| x.is_finite())
    };
    lo.push(bound(a)?);
    hi.push(bound(b)?);
  }
  // Bounds that move with another variable are not a box.
  for r in ranges {
    let Expr::List(items) = r else { return None };
    if vars.iter().any(|v| {
      mentions_identifier(&items[1], v) || mentions_identifier(&items[2], v)
    }) {
      return None;
    }
  }
  if lo.iter().zip(&hi).any(|(a, b)| a >= b) {
    return None;
  }
  let compiled =
    crate::functions::ode_ast::CompiledReal::new(integrand, &vars)?;
  let f = |x: &[f64]| compiled.eval(x);
  // The goal applies to the embedded degree-5 rule's error, which
  // overstates the degree-7 value's error by orders of magnitude.
  let (value, error, converged) =
    genz_malik_cubature(&f, &lo, &hi, 100.0 * tolerance, 1e-300, 5_000_000)?;
  if !converged {
    crate::emit_message(
      &crate::functions::string_ast::format_message_template(
        "NIntegrate::eincr: ",
        "The global error of the strategy GlobalAdaptive has increased more \
       than 2000 times. The global error is expected to decrease \
       monotonically after a number of integrand evaluations. Suspect one of \
       the following: the working precision is insufficient for the \
       specified precision goal; the integrand is highly oscillatory or it \
       is not a (piecewise) smooth function; or the true value of the \
       integral is 0. Increasing the value of the GlobalAdaptive option \
       MaxErrorIncreases might lead to a convergent numerical integration. \
       NIntegrate obtained `1` and `2` for the integral and error estimates.",
        &[message_real(value), message_real(error)],
      ),
    );
  }
  Some(value)
}

fn nintegrate_ast_impl(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "NIntegrate expects at least 2 arguments".into(),
    ));
  }

  // Every limit must be numeric, or depend on an outer integration
  // variable; the first one that is neither makes the call stay
  // unevaluated, before any integration starts.
  if args.len() > 2 {
    let mut outer: Vec<String> = Vec::new();
    for spec in &args[1..] {
      let Expr::List(items) = spec else { break };
      let Some(Expr::Identifier(var)) = items.first() else {
        break;
      };
      for limit in items.iter().skip(1) {
        if outer.iter().any(|v| mentions_identifier(limit, v)) {
          continue;
        }
        let value = crate::evaluator::evaluate_expr_to_expr(limit)?;
        if expr_to_bound(&value).is_none()
          && crate::functions::list_helpers_ast::expr_to_complex_parts(&value)
            .is_none()
        {
          return Ok(nintegrate_bad_limit(args, var, &[value]));
        }
      }
      outer.push(var.clone());
    }
  }

  // A list-valued integrand is integrated component-wise.
  if let Expr::List(items) = &args[0] {
    let mut results = Vec::with_capacity(items.len());
    for item in items {
      let mut sub_args = args.to_vec();
      sub_args[0] = item.clone();
      results.push(nintegrate_ast_impl(&sub_args)?);
    }
    return Ok(Expr::List(results.into()));
  }

  // `NIntegrate[f, Element[{x, y}, region]]` over a planar mesh region.
  if let Expr::FunctionCall { name, args: eargs } = &args[1]
    && name == "Element"
    && eargs.len() == 2
    && let Expr::List(var_items) = &eargs[0]
    && let Ok(region) = crate::evaluator::evaluate_expr_to_expr(&eargs[1])
    && crate::functions::mesh_region::is_mesh_region(&region)
  {
    let vars: Vec<String> = var_items
      .iter()
      .filter_map(|v| match v {
        Expr::Identifier(s) => Some(s.clone()),
        _ => None,
      })
      .collect();
    if vars.len() == var_items.len()
      && let Some(result) = crate::functions::mesh_region::nintegrate_over_mesh(
        &args[0], &vars, &region,
      )
    {
      return Ok(result);
    }
  }

  // Parse options from additional arguments (Tolerance, Method, MaxRecursion, etc.)
  let mut tolerance = 1e-10_f64;
  // Machine-precision global quadrature uses about half the available digits
  // for its error goal; its higher-order value retains the remaining digits.
  let mut gk_tolerance = 1e-8_f64;
  let mut max_recursion = 50_u32;
  let mut goal_tolerance: Option<f64> = None;
  let mut max_points: Option<u32> = None;
  let mut working_precision: Option<i128> = None;
  // `EvaluationMonitor :> expr` — evaluated (with the integration variable
  // bound) at every sampled point, e.g. to `Sow` the abscissae.
  let mut monitor: Option<Expr> = None;
  // Recognized method names — anything else triggers NIntegrate::bdmtd.
  // These are the standard Wolfram NIntegrate strategies; Woxi treats
  // them all as the same adaptive Simpson backend internally for now.
  const KNOWN_METHODS: &[&str] = &[
    "Automatic",
    "AdaptiveMonteCarlo",
    "ClenshawCurtisRule",
    "GaussBerntsenEspelidRule",
    "GaussKronrodRule",
    "LobattoKronrodRule",
    "NewtonCotesRule",
    "TrapezoidalRule",
    "AdaptiveQuasiMonteCarlo",
    "DoubleExponential",
    "DoubleExponentialOscillatory",
    "ExtrapolatingOscillatory",
    "LevinRule",
    "OscillatorySelection",
    "SymbolicPiecewiseSubdivision",
    "SymbolicPreprocessing",
    "DuffyCoordinates",
    "UnitCubeRescaling",
    "EvenOddSubdivision",
    "GaussKronrod",
    "GaussLegendre",
    "GlobalAdaptive",
    "InterpolationPointsSubdivision",
    "LocalAdaptive",
    "MonteCarlo",
    "MultidimensionalRule",
    "QuasiMonteCarlo",
    "Romberg",
    "Simpson",
    "Trapezoidal",
  ];
  let mut bad_method_call = false;
  for opt in &args[2..] {
    let (opt_name, opt_value) = match opt {
      Expr::FunctionCall { name, args: rargs }
        if (name == "Rule" || name == "RuleDelayed") && rargs.len() == 2 =>
      {
        match &rargs[0] {
          Expr::Identifier(s) => (s.as_str(), &rargs[1]),
          _ => continue,
        }
      }
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => match pattern.as_ref() {
        Expr::Identifier(s) => (s.as_str(), replacement.as_ref()),
        _ => continue,
      },
      _ => continue,
    };
    match opt_name {
      "Tolerance" => {
        if let Some(t) = crate::functions::math_ast::try_eval_to_f64(opt_value)
        {
          tolerance = t;
          gk_tolerance = t;
        }
      }
      // Loosening goals shrink the work: the quadrature stops once its
      // error estimate is below `10^-goal`. Tighter-than-default goals
      // keep the (already strict) built-in tolerance.
      "AccuracyGoal" | "PrecisionGoal" => {
        if let Some(g) = crate::functions::math_ast::try_eval_to_f64(opt_value)
          && g.is_finite()
        {
          goal_tolerance = Some(
            goal_tolerance
              .map_or(10f64.powf(-g), |t: f64| t.max(10f64.powf(-g))),
          );
        }
      }
      "MaxPoints" => {
        if let Some(n) = crate::functions::math_ast::expr_to_i128(opt_value)
          && n > 0
        {
          max_points = Some(u32::try_from(n).unwrap_or(u32::MAX));
        }
      }
      "MaxRecursion" => {
        if let Some(n) = crate::functions::math_ast::expr_to_i128(opt_value) {
          max_recursion = n.max(1) as u32;
        }
      }
      "WorkingPrecision" => {
        if let Some(p) = crate::functions::math_ast::expr_to_i128(opt_value)
          && p > 0
        {
          working_precision = Some(p);
        }
      }
      "Method" => {
        // Validate the method name. Strings like "GaussLegendre" must
        // match exactly; identifiers like Automatic are accepted too.
        // Lists like {"GaussLegendre", "Points" -> 5} are accepted by
        // checking only the leading method name.
        let method_name: Option<String> = match opt_value {
          Expr::String(s) => Some(s.clone()),
          Expr::Identifier(s) => Some(s.clone()),
          Expr::List(items) if !items.is_empty() => match &items[0] {
            Expr::String(s) => Some(s.clone()),
            Expr::Identifier(s) => Some(s.clone()),
            _ => None,
          },
          _ => None,
        };
        if let Some(name) = method_name
          && !KNOWN_METHODS.contains(&name.as_str())
        {
          // Wolfram emits one bdmtd per attempted recursion, but we
          // surface a single message and bail to the unevaluated form.
          crate::emit_message(
            "NIntegrate::bdmtd: The Method option should be a built-in method name or a list with a name followed by method options.",
          );
          bad_method_call = true;
        }
      }
      "EvaluationMonitor" => {
        monitor = Some(opt_value.clone());
      }
      _ => {} // Ignore unrecognized options (Wolfram does too).
    }
  }
  if bad_method_call {
    return Ok(unevaluated("NIntegrate", args));
  }
  if let Some(t) = goal_tolerance {
    tolerance = tolerance.max(t);
    gk_tolerance = t;
  }

  // Iterated / multi-dimensional integration: any argument after the first
  // range that is itself a range `{var, lo, hi, …}` (rather than an option
  // Rule) is an inner integration variable. Integrate over the outer variable
  // and, for each sampled abscissa, substitute it into the integrand and the
  // remaining ranges — whose bounds may depend on the outer variable, e.g.
  // `{y, 0, x}` — before integrating the rest recursively.
  let is_range = |e: &Expr| {
    matches!(e, Expr::List(items)
      if items.len() >= 3 && matches!(&items[0], Expr::Identifier(_)))
  };
  if args[2..].iter().any(is_range) {
    let mut inner_ranges: Vec<Expr> = Vec::new();
    let mut options: Vec<Expr> = Vec::new();
    for a in &args[2..] {
      if is_range(a) && options.is_empty() {
        inner_ranges.push(a.clone());
      } else {
        options.push(a.clone());
      }
    }
    let (Expr::List(outer), true) = (&args[1], is_range(&args[1])) else {
      return Ok(unevaluated("NIntegrate", args));
    };
    let Expr::Identifier(ovar) = &outer[0] else {
      return Ok(unevaluated("NIntegrate", args));
    };
    let ovar = ovar.clone();
    let olo = crate::evaluator::evaluate_expr_to_expr(&outer[1])
      .ok()
      .and_then(|e| expr_to_bound(&e));
    let ohi = crate::evaluator::evaluate_expr_to_expr(&outer[outer.len() - 1])
      .ok()
      .and_then(|e| expr_to_bound(&e));
    let (Some(olo), Some(ohi)) = (olo, ohi) else {
      return Ok(unevaluated("NIntegrate", args));
    };
    // Only finite outer bounds are handled here; an infinite outer range in an
    // iterated integral falls through to the unevaluated form.
    if !olo.is_finite() || !ohi.is_finite() {
      return Ok(unevaluated("NIntegrate", args));
    }
    let integrand0 = args[0].clone();
    if options.is_empty()
      && max_points.is_none()
      && let Some(v) = nintegrate_box_cubature(
        &integrand0,
        &std::iter::once(&args[1])
          .chain(inner_ranges.iter())
          .collect::<Vec<_>>(),
        gk_tolerance,
      )
    {
      return Ok(Expr::Real(v));
    }
    // An integrand that still holds a free symbol (`x + X + Y` integrated
    // over X and Y only) is not a number anywhere in the region: report it
    // once for the whole region and leave the call unevaluated, instead of
    // letting every inner integral fail and reading the failures as 0.
    if !matches!(&integrand0, Expr::List(_))
      && !integrand_numeric_somewhere_in_region(
        &integrand0,
        &args[1],
        &inner_ranges,
      )
    {
      let bounds: Vec<String> = std::iter::once(&args[1])
        .chain(inner_ranges.iter())
        .filter_map(|r| match r {
          Expr::List(items) => Some(format!(
            "{{{}, {}}}",
            crate::syntax::expr_to_output(
              &crate::evaluator::evaluate_expr_to_expr(&items[1])
                .unwrap_or_else(|_| items[1].clone())
            ),
            crate::syntax::expr_to_output(
              &crate::evaluator::evaluate_expr_to_expr(&items[items.len() - 1])
                .unwrap_or_else(|_| items[items.len() - 1].clone())
            ),
          )),
          _ => None,
        })
        .collect();
      crate::emit_message(&format!(
        "NIntegrate::inumr: The integrand {} has evaluated to non-numerical \
         values for all sampling points in the region with boundaries {{{}}}.",
        crate::syntax::expr_to_output(&integrand0),
        bounds.join(", "),
      ));
      return Ok(unevaluated("NIntegrate", args));
    }
    // A complex-valued integrand (`1/Sqrt[Cos[x y]]` where the cosine is
    // negative) is integrated as its real and imaginary parts: the
    // reduction below works with real samples.
    if !matches!(&integrand0, Expr::List(_))
      && !expr_contains_head(&integrand0, "Re")
      && !expr_contains_head(&integrand0, "Im")
      && integrand_samples_complex(&integrand0, &args[1], &inner_ranges)
    {
      let part = |head: &str| -> Result<Expr, InterpreterError> {
        let mut part_args = args.to_vec();
        part_args[0] = call(head, vec![integrand0.clone()]);
        nintegrate_ast(&part_args)
      };
      let re = part("Re")?;
      let im = part("Im")?;
      return crate::evaluator::evaluate_expr_to_expr(&call(
        "Plus",
        vec![
          re,
          call("Times", vec![Expr::Identifier("I".to_string()), im]),
        ],
      ));
    }
    // `MaxPoints` bounds the *total* number of samples, so an iterated
    // integral gives each of its `d` dimensions the `d`-th root of it. The
    // inner integrals are handed the matching share of the remaining
    // dimensions.
    let dims = 1 + inner_ranges.len();
    let per_dim_points = max_points
      .map(|n| (f64::from(n).powf(1.0 / dims as f64).ceil() as u32).max(1));
    let max_points = per_dim_points;
    if let Some(p) = per_dim_points {
      options.retain(|o| {
        !matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "MaxPoints"))
      });
      options.push(Expr::Rule {
        pattern: Box::new(Expr::Identifier("MaxPoints".to_string())),
        replacement: Box::new(Expr::Integer(
          i128::from(p).pow(inner_ranges.len() as u32),
        )),
      });
    }
    let inner_eval = |x: f64| -> Option<f64> {
      let x_expr = Expr::Real(x);
      let mut inner_args: Vec<Expr> =
        Vec::with_capacity(1 + inner_ranges.len() + options.len());
      inner_args.push(crate::syntax::substitute_variable(
        &integrand0,
        &ovar,
        &x_expr,
      ));
      for r in &inner_ranges {
        inner_args.push(crate::syntax::substitute_variable(r, &ovar, &x_expr));
      }
      // Options may refer to the outer variable too
      // (`Exclusions -> Cos[x y] == 0`).
      inner_args.extend(
        options
          .iter()
          .map(|o| crate::syntax::substitute_variable(o, &ovar, &x_expr)),
      );
      // Each outer sample is a whole inner integration, and the outer
      // reduction only asks for `outer_tolerance`, so an inner solve tighter
      // than that is wasted work (it multiplies the cost of the whole
      // iterated integral). Cap it unless the caller set an explicit goal.
      if !options.iter().any(|o| {
        matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(s)
            if matches!(s.as_str(), "Tolerance" | "AccuracyGoal" | "PrecisionGoal")))
      }) {
        inner_args.push(Expr::Rule {
          pattern: Box::new(Expr::Identifier("PrecisionGoal".to_string())),
          replacement: Box::new(Expr::Integer(8)),
        });
      }
      let result = nintegrate_ast(&inner_args).ok()?;
      crate::functions::math_ast::try_eval_to_f64(&result)
        .filter(|v| v.is_finite())
    };

    // Recognize the common area/volume shape — the inner dimension is
    // itself exactly `Boole[cond]` over a simple `{var, lo, hi}` range —
    // once, up front. When it matches, both the actual outer quadrature
    // and the kink-scan below can call `boole_exact_measure_with_crossings`
    // directly instead of going through the whole recursive `NIntegrate`
    // dispatch per outer sample (parsing options, re-entering this
    // function, …), and — the part that matters for correctness, not just
    // speed — get back how many True/False crossings the inner slice has,
    // not just its resulting measure.
    let boole_shape =
      if let (Expr::FunctionCall { name, args: bargs }, [Expr::List(items)]) =
        (&integrand0, inner_ranges.as_slice())
        && name == "Boole"
        && bargs.len() == 1
        && items.len() == 3
        && matches!(&items[0], Expr::Identifier(_))
      {
        let Expr::Identifier(ivar) = &items[0] else {
          unreachable!()
        };
        Some((
          bargs[0].clone(),
          ivar.clone(),
          items[1].clone(),
          items[2].clone(),
        ))
      } else {
        None
      };
    // `(measure, crossing count)` at outer sample `x`. The count is always
    // 0 outside the `Boole`-shape fast path — there's no way to recover it
    // from a generic reduction that only ever returns a single number —
    // which the kink-scan below compensates for by also treating a
    // transition through exactly 0 as a signal on its own.
    let measure_and_crossings = |x: f64| -> Option<(f64, usize)> {
      if let Some((cond, ivar, ilo_e, ihi_e)) = &boole_shape {
        let x_expr = Expr::Real(x);
        let cond_x = crate::syntax::substitute_variable(cond, &ovar, &x_expr);
        let eval_bound = |e: &Expr| {
          crate::functions::math_ast::try_eval_to_f64(
            &crate::evaluator::evaluate_expr_to_expr(
              &crate::syntax::substitute_variable(e, &ovar, &x_expr),
            )
            .ok()?,
          )
        };
        let ilo = eval_bound(ilo_e)?;
        let ihi = eval_bound(ihi_e)?;
        let (intervals, _, signature) =
          boole_exact_measure_with_crossings(&cond_x, ivar, ilo, ihi)?;
        Some((interval_total(&intervals), signature))
      } else {
        Some((inner_eval(x)?, 0))
      }
    };
    let eval_for_quadrature =
      |x: f64| -> Option<f64> { measure_and_crossings(x).map(|(v, _)| v) };

    // Tanh-sinh first, exactly like the base single-dimension case below:
    // the outer reduction of e.g. a disk's area/volume integral is smooth
    // in its interior but has a vertical-tangent (endpoint-singularity-like)
    // boundary at the outer variable's own extremes, which plain adaptive
    // Simpson converges to a tight tolerance on only by brute recursion.
    //
    // Loosen the tolerance this reduction itself has to hit: each sample
    // is already the result of a whole separate (inner) integration, so
    // demanding the same tightness as a single plain integral both costs
    // far more (every extra digit here means re-running the entire inner
    // integral at ever more outer sample points) and buys little, since
    // the inner estimate's own error already dominates. It also matters
    // for area/volume-style inner integrands (e.g. `Boole[…]`, handled
    // exactly by `boole_exact_measure` above): reaching the last few
    // digits of 1e-10 drives tanh-sinh's node-crowding arbitrarily close
    // to the outer endpoints, down to where the true region's width can
    // fall below any fixed sampling resolution and read as exactly zero —
    // an artificial cliff right where quadrature is sampling most densely
    // that breaks convergence for both methods.
    let outer_tolerance = tolerance.max(1e-7);

    // An area/volume-style inner reduction has a genuine kink in the outer
    // integrand's *derivative* at an interior point wherever the inner
    // slice's own topology changes — e.g. once |y| passes the point where
    // a horizontal strip stops meeting a disk at all (the measure hits
    // exactly 0), or the point where a cutting plane starts slicing all
    // the way through it instead of only partway (the crossing count
    // drops from 2 to 0 with no simple value to key off). Neither
    // tanh-sinh (built for endpoint behavior) nor plain adaptive Simpson
    // locates an interior kink on their own — both grind toward their
    // evaluation ceilings trying to quadrature across it as if it were
    // smooth. Scan for a change in (crossing count, measure-is-zero) —
    // whichever signal is available — and bisect each to a breakpoint,
    // splitting the range so every piece handed to tanh-sinh/Simpson is
    // smooth on its own interior.
    //
    // A smooth integrand over fixed inner bounds has no such kink, and the
    // 201 inner integrations of the scan would only spend the evaluation
    // budget the real quadrature then runs out of (a plain
    // `∫∫ Sin[t]^2 ds dt` came back 2% low), so the scan is reserved for
    // integrands that can change shape: a condition, a step or kink
    // function, or inner bounds that move with the outer variable.
    let may_kink = boole_shape.is_some()
      || inner_ranges.iter().any(|r| {
        crate::functions::polynomial_ast::expr_mentions_symbol(r, &ovar)
      })
      || NINTEGRATE_KINK_HEADS.iter().any(|h| {
        crate::functions::math_ast::numeric_utils::expr_contains_head(
          &integrand0,
          h,
        )
      })
      || matches!(&integrand0, Expr::Comparison { .. });
    const KINK_SCAN_POINTS: u32 = 200;
    let ospan = ohi - olo;
    let signature = |v: f64, count: usize| (count, v == 0.0);
    let mut kink_samples = Vec::with_capacity(KINK_SCAN_POINTS as usize + 1);
    for i in (0..=KINK_SCAN_POINTS).filter(|_| may_kink) {
      let y = if i == KINK_SCAN_POINTS {
        ohi
      } else {
        olo + ospan * f64::from(i) / f64::from(KINK_SCAN_POINTS)
      };
      if let Some((v, count)) = measure_and_crossings(y) {
        kink_samples.push((y, signature(v, count)));
      }
    }
    let mut breakpoints: Vec<f64> = Vec::new();
    for w in kink_samples.windows(2) {
      let (a, sig_a) = w[0];
      let (b, sig_b) = w[1];
      if sig_a == sig_b {
        continue;
      }
      let (mut lo_b, mut hi_b) = (a, b);
      for _ in 0..40 {
        let mid = f64::midpoint(lo_b, hi_b);
        match measure_and_crossings(mid) {
          Some((v, count)) if signature(v, count) == sig_a => lo_b = mid,
          Some(_) => hi_b = mid,
          None => break,
        }
      }
      breakpoints.push(f64::midpoint(lo_b, hi_b));
    }
    // An excluded curve (`Exclusions -> Cos[x y] == 0`) makes the inner
    // integral singular where the curve leaves the inner range through one
    // of its bounds: those outer values are breakpoints too.
    if let Some(Expr::List(first_inner)) = inner_ranges.first()
      && let Expr::Identifier(ivar) = &first_inner[0]
    {
      for opt in &options {
        let Expr::Rule {
          pattern,
          replacement,
        } = opt
        else {
          continue;
        };
        if !matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Exclusions")
        {
          continue;
        }
        let eqs: Vec<&Expr> = match replacement.as_ref() {
          Expr::List(items) => items.iter().collect(),
          other => vec![other],
        };
        for eq in eqs {
          for bound in [&first_inner[1], &first_inner[first_inner.len() - 1]] {
            let at_bound = crate::syntax::substitute_variable(eq, ivar, bound);
            breakpoints.extend(
              exclusion_points(&at_bound, &ovar, olo, ohi)
                .into_iter()
                .filter(|&p| p > olo && p < ohi),
            );
          }
        }
      }
    }
    breakpoints.sort_by(f64::total_cmp);
    breakpoints.dedup_by(|a, b| (*a - *b).abs() <= (ohi - olo) * 1e-13);

    let mut segment_bounds = Vec::with_capacity(breakpoints.len() + 2);
    segment_bounds.push(olo);
    segment_bounds.extend(breakpoints);
    segment_bounds.push(ohi);

    let mut total = 0.0;
    for seg in segment_bounds.windows(2) {
      let (a, b) = (seg[0], seg[1]);
      if b <= a {
        continue;
      }
      let piece =
        tanh_sinh(&eval_for_quadrature, a, b, outer_tolerance, max_points)
          .or_else(|| {
            adaptive_simpson(
              &eval_for_quadrature,
              a,
              b,
              outer_tolerance,
              max_recursion,
            )
          });
      match piece {
        Some(v) => total += v,
        None => {
          return Err(InterpreterError::EvaluationError(
            "NIntegrate: failed to converge or integrand is not numeric".into(),
          ));
        }
      }
    }
    return Ok(Expr::Real(total));
  }

  // Second argument is `{var, a, b}` or, with interior waypoints (e.g. a
  // singularity to break the interval at), `{var, a, b, c, …}`.
  let (var_name, evaluated_bounds) = match &args[1] {
    Expr::List(items) if items.len() >= 3 => {
      let var_name = match &items[0] {
        Expr::Identifier(name) => name.clone(),
        raw @ (Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
        | Expr::String(_)) => {
          crate::emit_message(&format!(
            "NIntegrate::itraw: Raw object {} cannot be used as an iterator.",
            crate::syntax::format_expr(raw, crate::syntax::ExprForm::Output)
          ));
          return Ok(call("NIntegrate", args.to_vec()));
        }
        _ => return Ok(nintegrate_ilim(args)),
      };
      let mut evaluated = Vec::with_capacity(items.len() - 1);
      for item in items.iter().skip(1) {
        evaluated.push(crate::evaluator::evaluate_expr_to_expr(item)?);
      }
      (var_name, evaluated)
    }
    _ => return Ok(nintegrate_ilim(args)),
  };

  // Waypoints that evaluate to a numeric quantity with a nonzero imaginary
  // part turn this into a contour integral along the piecewise-linear path
  // through those complex points — the standard way to state e.g. the
  // argument principle's `NIntegrate[f'[z]/f[z], {z, z0, z1, …, z0}]`.
  // Support it whenever any waypoint is genuinely complex, so a path with a
  // real starting point (e.g. `{z, 1, I, -1}`) still takes the contour
  // route instead of failing bound parsing on the second point.
  if evaluated_bounds
    .iter()
    .any(|e| matches!(crate::functions::list_helpers_ast::expr_to_complex_parts(e), Some((_, im)) if im != 0.0))
  {
    let waypoints: Option<Vec<(f64, f64)>> = evaluated_bounds
      .iter()
      .map(crate::functions::list_helpers_ast::expr_to_complex_parts)
      .collect();
    let Some(waypoints) = waypoints else {
      return Ok(nintegrate_bad_limit(args, &var_name, &evaluated_bounds));
    };
    return nintegrate_complex_path(
      &args[0],
      &var_name,
      &waypoints,
      tolerance,
      max_recursion,
    );
  }

  let mut bounds = Vec::with_capacity(evaluated_bounds.len());
  for e in &evaluated_bounds {
    let Some(bound) = expr_to_bound(e) else {
      return Ok(nintegrate_bad_limit(args, &var_name, &evaluated_bounds));
    };
    bounds.push(bound);
  }
  let lo = bounds[0];
  let hi = *bounds.last().unwrap();

  // An odd integrand over a range symmetric about 0 (`{x, -a, a}`, `a` may
  // be infinite) is zero by symmetry. Like Wolfram, only the right half
  // `{x, 0, a}` is integrated, to find out whether the integral exists: if
  // that half fails to converge, its `NIntegrate::ncvb` is followed by
  // `NIntegrate::oidiv`, so a divergent `1/x` on `{x, -1, 1}` or `x` on
  // `{x, -Infinity, Infinity}` is reported, not silently cancelled.
  if bounds.len() == 2
    && lo != 0.0
    && lo == -hi
    && monitor.is_none()
    && working_precision.is_none()
    && is_odd_integrand(&args[0], &var_name)
  {
    let mut half_args = args.to_vec();
    half_args[1] = Expr::List(
      vec![
        Expr::Identifier(var_name.clone()),
        Expr::Integer(0),
        evaluated_bounds.last().unwrap().clone(),
      ]
      .into(),
    );
    let depth = crate::quiet_depth();
    let before = crate::generated_message_count_of("NIntegrate::ncvb", depth);
    nintegrate_ast_impl(&half_args)?;
    let diverged =
      crate::generated_message_count_of("NIntegrate::ncvb", depth) > before;
    let has_exclusions = args[2..].iter().any(|opt| {
      matches!(opt, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Exclusions"))
    });
    if diverged && !has_exclusions {
      crate::emit_message(
        &crate::functions::string_ast::format_message_template(
          "NIntegrate::oidiv: ",
          "The odd integrand `1` is being considered as zero over the \
           specified region but may actually be divergent.",
          // As written, like Wolfram: `1/x^3`, not the evaluated `x^-3`.
          &[integrand_as_written(&args[0])],
        ),
      );
    }
    return Ok(Expr::Real(0.0));
  }

  // `Exclusions -> lhs == rhs` breaks the interval wherever the equation
  // holds (a singularity of the integrand there), like explicit waypoints.
  if lo.is_finite() && hi.is_finite() && lo < hi {
    let mut excluded: Vec<f64> = Vec::new();
    for opt in &args[2..] {
      if let Expr::Rule {
        pattern,
        replacement,
      } = opt
        && matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Exclusions")
      {
        let eqs: Vec<&Expr> = match replacement.as_ref() {
          Expr::List(items) => items.iter().collect(),
          other => vec![other],
        };
        for eq in eqs {
          excluded.extend(exclusion_points(eq, &var_name, lo, hi));
        }
      }
    }
    if !excluded.is_empty() {
      let mut interior: Vec<f64> = bounds[1..bounds.len() - 1].to_vec();
      interior.extend(excluded);
      interior.retain(|&p| p > lo && p < hi);
      interior.sort_by(f64::total_cmp);
      interior.dedup_by(|a, b| (*a - *b).abs() <= (hi - lo) * 1e-13);
      bounds = std::iter::once(lo)
        .chain(interior)
        .chain(std::iter::once(hi))
        .collect();
    }
  }

  // A pole inside the range is a waypoint: the quadrature then meets it as
  // an endpoint singularity and reports a divergent integral, instead of
  // letting the two sides cancel (`1/x` on `{x, -1, 1}`).
  if lo.is_finite() && hi.is_finite() && lo < hi {
    let poles = crate::functions::integrate_singular::interior_poles(
      &args[0], &var_name, lo, hi,
    );
    if !poles.is_empty() {
      let mut interior: Vec<f64> = bounds[1..bounds.len() - 1].to_vec();
      interior.extend(poles);
      interior.sort_by(f64::total_cmp);
      interior.dedup_by(|a, b| (*a - *b).abs() <= (hi - lo) * 1e-13);
      bounds = std::iter::once(lo)
        .chain(interior)
        .chain(std::iter::once(hi))
        .collect();
    }
  }

  let integrand = &args[0];

  // An integrand that is not a number anywhere in the range (it still
  // holds an unknown function or symbol) is reported, as Wolfram does,
  // and the call left unevaluated.
  if !integrand_numeric_somewhere(integrand, &var_name, lo, hi) {
    crate::emit_message(&format!(
      "NIntegrate::inumr: The integrand {} has evaluated to non-numerical \
       values for all sampling points in the region with boundaries {{{{{}, {}}}}}.",
      crate::syntax::expr_to_output(integrand),
      crate::syntax::expr_to_output(&evaluated_bounds[0]),
      crate::syntax::expr_to_output(evaluated_bounds.last().unwrap()),
    ));
    return Ok(unevaluated_nintegrate(args));
  }

  // The integral is split where a Piecewise in the integrand switches
  // pieces, so the quadrature never straddles a kink or jump (which made
  // it refine to its point limit on every such call).
  if bounds.iter().all(|b| b.is_finite()) {
    let breaks = piecewise_breakpoints(integrand, &var_name);
    if !breaks.is_empty() {
      let ascending = bounds[0] <= *bounds.last().unwrap();
      let mut refined = bounds.clone();
      for b in breaks {
        let inside = refined.windows(2).any(|w| {
          let (lo, hi) = (w[0].min(w[1]), w[0].max(w[1]));
          lo < b && b < hi
        });
        if inside {
          refined.push(b);
        }
      }
      refined.sort_by(|a, b| {
        if ascending {
          a.total_cmp(b)
        } else {
          b.total_cmp(a)
        }
      });
      refined.dedup();
      if bounds.len() == 2 {
        bounds = refined;
      }
    }
  }

  // A complex-valued integrand over a real range: its real and imaginary
  // parts are integrated separately (the real-valued quadrature below would
  // read every complex sample as missing). Detected by probing a few
  // interior points.
  if integrand_is_complex_on(integrand, &var_name, lo, hi) {
    let part = |head: &str| -> Result<Expr, InterpreterError> {
      let mut part_args = args.to_vec();
      part_args[0] = call1(head, integrand.clone());
      nintegrate_ast_impl(&part_args)
    };
    let re = part("Re")?;
    let im = part("Im")?;
    if let (Some(re), Some(im)) = (
      crate::functions::math_ast::try_eval_to_f64(&re),
      crate::functions::math_ast::try_eval_to_f64(&im),
    ) {
      return Ok(build_complex_float_expr(re, im));
    }
    return Ok(unevaluated("NIntegrate", args));
  }

  // Gaussian fast path: detect `Exp[α x²]` (or `E^(α x²)`) where α is a
  // numeric constant w.r.t. the integration variable. Use the closed
  // form `Sqrt[π/(-α)] * (Erf[hi·Sqrt[-α]] − Erf[lo·Sqrt[-α]])/2` so
  // narrow-peak inputs (e.g. α = -10^8) don't time out in adaptive
  // Simpson. When WorkingPrecision is set, evaluate via N[...] at that
  // precision so the output matches Wolfram's BigFloat form.
  if !lo.is_infinite()
    && !hi.is_infinite()
    && let Some(alpha) = detect_gaussian_coefficient(integrand, &var_name)
  {
    return gaussian_closed_form_integral(&alpha, lo, hi, working_precision);
  }

  // `Boole[cond]` fast/exact path: the integrand is a 0/1 indicator, so the
  // integral is exactly the total length of the sub-intervals of [lo, hi]
  // where `cond` holds — a region-measure computation, not a smooth
  // function to quadrature. Generic Simpson/tanh-sinh treat the jump at
  // each boundary crossing as noise: reaching a tight tolerance there
  // needs recursing to the evaluation-budget ceiling, which (for an
  // iterated integral whose *inner* dimension is a Boole condition,
  // e.g. computing a region's area or volume) gets hit at nearly every
  // outer sample point and either times out or — once bounded by a
  // shared budget (`NINTEGRATE_BUDGET`) — returns a badly biased
  // estimate instead. Locating the crossing(s) directly and integrating
  // the resulting piecewise-constant function exactly sidesteps both.
  if bounds.len() == 2
    && lo.is_finite()
    && hi.is_finite()
    && let Expr::FunctionCall { name, args: bargs } = integrand
    && name == "Boole"
    && bargs.len() == 1
    && let Some(measure) = boole_exact_measure(&bargs[0], &var_name, lo, hi)
  {
    return Ok(Expr::Real(measure));
  }
  // `f Boole[cond]`: integrate `f` over the sub-intervals where `cond`
  // holds. Quadrature across the jumps converged slowly and to the wrong
  // value (`x^2 Boole[x^2 + y^2 < 1]` over the square came out 1.4% low
  // after a minute).
  if bounds.len() == 2
    && lo.is_finite()
    && hi.is_finite()
    && let Some(value) =
      nintegrate_boole_product(args, integrand, &var_name, lo, hi)?
  {
    return Ok(value);
  }

  // Even-odd subdivision: a range symmetric about 0 is folded onto its
  // right half, `∫_{-a}^{a} f(x) dx = ∫_0^a (f(x) + f(-x)) dx`. An odd
  // part cancels exactly, and the quadrature never has to find a peak
  // whose only sample in the first, wide panel is a zero at the center
  // (`x^2 Exp[-x^2]` over `{x, -20, 20}` read as ~0 before).
  let has_exclusions = args[2..].iter().any(|opt| {
    matches!(opt, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Exclusions"))
  });
  if bounds.len() == 2
    && lo.is_finite()
    && lo < 0.0
    && hi == -lo
    && monitor.is_none()
    && working_precision.is_none()
    && !has_exclusions
  {
    let mirrored = crate::syntax::substitute_variable(
      integrand,
      &var_name,
      &call(
        "Times",
        vec![Expr::Integer(-1), Expr::Identifier(var_name.clone())],
      ),
    );
    let mut folded_args = args.to_vec();
    folded_args[0] = call("Plus", vec![integrand.clone(), mirrored]);
    folded_args[1] = Expr::List(
      vec![
        Expr::Identifier(var_name.clone()),
        Expr::Integer(0),
        Expr::Real(hi),
      ]
      .into(),
    );
    let folded = nintegrate_ast_impl(&folded_args)?;
    return Ok(match folded {
      Expr::Integer(0) => Expr::Real(0.0),
      other => other,
    });
  }

  // Evaluate the integrand at a point. A point where the integrand is not
  // finite (e.g. the removable singularity of Sin[x]/x at x = 0) is replaced
  // by its limit via a tiny perturbation, so adaptive quadrature does not
  // abort at such a point.
  // The integrand compiled once to float arithmetic: evaluating the
  // expression afresh at every sample (exact coefficients and all)
  // dominated a quadrature. Pieces the compiler does not know (`Gamma` of a
  // complex argument, say) are evaluated on their own, and machine
  // overflow on the way is retried with an unbounded exponent, so
  // `E^(4.*^4) Abs[Gamma[…]]^2` in a tail is the 0 it tends to, not
  // Infinity times 0.
  let compiled = if monitor.is_none() {
    crate::functions::polynomial_ast::solve::compile_numeric(
      integrand,
      std::slice::from_ref(&var_name),
    )
  } else {
    None
  };
  let raw = |point: &Expr| -> Option<f64> {
    let substituted =
      crate::syntax::substitute_variable(integrand, &var_name, point);
    let evaluated =
      crate::evaluator::evaluate_expr_to_expr(&substituted).ok()?;
    crate::functions::math_ast::try_eval_to_f64(&evaluated)
      .or_else(|| {
        let numeric =
          crate::evaluator::evaluate_expr_to_expr(&call1("N", evaluated))
            .ok()?;
        crate::functions::math_ast::try_eval_to_f64(&numeric)
      })
      .filter(|v| v.is_finite())
  };
  let sample = |point: &Expr| -> Option<f64> {
    if let Some(m) = &monitor {
      let substituted = crate::syntax::substitute_variable(m, &var_name, point);
      let _ = crate::evaluator::evaluate_expr_to_expr(&substituted);
    }
    let snapshot = crate::snapshot_warnings();
    crate::push_quiet();
    let value = raw(point);
    crate::pop_quiet();
    crate::restore_warnings(snapshot);
    value
  };
  let eval_at = |x: f64| -> Option<f64> {
    if let Some(node) = &compiled {
      let v = node.eval(&[x]);
      if v.is_finite() {
        return Some(v);
      }
    }
    sample(&Expr::Real(x)).or_else(|| {
      let d = x.abs().max(1.0) * 1e-10;
      raw(&Expr::Real(x + d)).or_else(|| raw(&Expr::Real(x - d)))
    })
  };
  // Keep a DE node's distance from a nonzero endpoint when adding it in
  // machine precision would lose the digits needed by a singular integrand.
  let eval_offset = |endpoint: f64, offset: f64| -> Option<f64> {
    if endpoint == 0.0 || offset.abs() > endpoint.abs() * 1e-8 {
      return eval_at(endpoint + offset);
    }
    use astro_float::RoundingMode;
    let rm = RoundingMode::ToEven;
    let point =
      crate::functions::math_ast::numerical::bigfloat_from_f64(endpoint, 512)
        .add(
          &crate::functions::math_ast::numerical::bigfloat_from_f64(
            offset, 512,
          ),
          512,
          rm,
        );
    let digits =
      crate::functions::math_ast::numerical::with_astro_consts(|cc| {
        crate::functions::math_ast::bigfloat_to_string(&point, None, rm, cc)
          .ok()
      })
      .ok()??;
    sample(&Expr::BigFloat(digits, 150.0))
  };

  fn collect_fractional_bases(expr: &Expr, bases: &mut Vec<Expr>) {
    if let Some(base) = fractional_power_base(expr) {
      bases.push(base.clone());
    }
    for child in crate::syntax::expr_children(expr) {
      collect_fractional_bases(child, bases);
    }
  }
  let symbolic =
    crate::with_messages_dropped(&["Power::infy", "Infinity::indet"], || {
      crate::evaluator::evaluate_expr_to_expr(integrand)
    })
    .ok();
  let mut endpoint_bases = Vec::new();
  collect_fractional_bases(
    symbolic.as_ref().unwrap_or(integrand),
    &mut endpoint_bases,
  );
  // Endpoint classification does not itself sample the quadrature or fire its
  // monitor. All finite waypoints share one adaptive error queue.
  // A sample for the divergence checks below. Like the endpoint
  // classification, it does not count as a quadrature point or fire the
  // evaluation monitor.
  let probe = |x: f64| -> Option<f64> {
    if let Some(node) = &compiled {
      let v = node.eval(&[x]);
      if v.is_finite() {
        return Some(v);
      }
    }
    let expression =
      crate::syntax::substitute_variable(integrand, &var_name, &Expr::Real(x));
    crate::with_messages_dropped(&["Power::infy", "Infinity::indet"], || {
      crate::evaluator::evaluate_expr_to_expr(&expression)
    })
    .ok()
    .and_then(|value| crate::functions::math_ast::try_eval_to_f64(&value))
  };
  let singular = |x: f64| {
    let expression =
      crate::syntax::substitute_variable(integrand, &var_name, &Expr::Real(x));
    crate::with_messages_dropped(&["Power::infy", "Infinity::indet"], || {
      crate::evaluator::evaluate_expr_to_expr(&expression)
    })
    .ok()
    .and_then(|value| crate::functions::math_ast::try_eval_to_f64(&value))
    .is_none_or(|value| !value.is_finite())
      || endpoint_bases.iter().any(|base| {
        let at_endpoint =
          crate::syntax::substitute_variable(base, &var_name, &Expr::Real(x));
        crate::with_messages_dropped(
          &["Power::infy", "Infinity::indet"],
          || crate::evaluator::evaluate_expr_to_expr(&at_endpoint),
        )
        .ok()
        .and_then(|e| crate::functions::math_ast::try_eval_to_f64(&e))
          == Some(0.0)
      })
  };
  // Every piece that ended without meeting its tolerance, its worst point
  // already mapped back to the integration variable. They are reported
  // together, as one `NIntegrate::ncvb`, once the whole range is summed:
  // a fallback estimate must never pass for a converged result.
  let shortfalls: std::cell::RefCell<Vec<GkOutcome>> =
    std::cell::RefCell::default();
  // A tail whose oscillation does not decay (`Sin[x]` on `{x, 0, ∞}`) has
  // only an averaged value.
  let bounded_divergent = std::cell::Cell::new(false);
  let accept = |outcome: GkOutcome, to_x: &dyn Fn(f64) -> f64| -> f64 {
    if !outcome.converged {
      shortfalls.borrow_mut().push(GkOutcome {
        worst: to_x(outcome.worst),
        ..outcome
      });
    }
    outcome.value
  };
  let finish = |total: f64| -> Result<Expr, InterpreterError> {
    // A finite end of a piece where the integrand grows at least like the
    // reciprocal of the distance: the integral diverges there, whatever
    // value the quadrature settled on.
    let last = bounds.len() - 1;
    for (i, &point) in bounds.iter().enumerate() {
      if !point.is_finite() {
        continue;
      }
      let sides = [(i > 0, -1.0), (i < last, 1.0)];
      if sides
        .iter()
        .any(|&(inside, side)| inside && endpoint_diverges(&probe, point, side))
      {
        shortfalls.borrow_mut().push(GkOutcome {
          value: total,
          error: total.abs(),
          converged: false,
          worst: point,
          depth: max_recursion,
        });
        break;
      }
    }
    if bounded_divergent.get() {
      crate::emit_message(
        "NIntegrate::deodiv: DoubleExponentialOscillatory returns a finite \
         integral estimate, but the integral might be divergent.",
      );
    }
    let shortfalls = shortfalls.borrow();
    if let Some(worst) =
      shortfalls.iter().max_by(|a, b| a.error.total_cmp(&b.error))
    {
      let error: f64 = shortfalls.iter().map(|o| o.error).sum();
      let depth = shortfalls.iter().map(|o| o.depth).max().unwrap_or(0);
      let var = Expr::Identifier(var_name.clone());
      crate::emit_message(
        &crate::functions::string_ast::format_message_template(
          "NIntegrate::ncvb: ",
          "NIntegrate failed to converge to prescribed accuracy after `1` \
         recursive bisections in `2` near `3` = `4`. NIntegrate obtained `5` \
         and `6` for the integral and error estimates.",
          &[
            Expr::Integer(i128::from(depth)),
            var.clone(),
            Expr::List(vec![var].into()),
            Expr::List(vec![message_real(worst.worst)].into()),
            message_real(total),
            message_real(error),
          ],
        ),
      );
    }
    Ok(Expr::Real(total))
  };

  if bounds.iter().all(|x| x.is_finite())
    && !expr_contains_head(integrand, "Re")
    && !expr_contains_head(integrand, "Im")
  {
    let panels: Option<Vec<_>> = bounds
      .windows(2)
      .map(|pair| gk11_panel(&eval_at, pair[0], pair[1], 0))
      .collect();
    if let Some(outcome) = panels.and_then(|panels| {
      adaptive_gk11(
        &eval_at,
        &eval_offset,
        panels,
        &singular,
        gk_tolerance,
        max_recursion,
        max_points,
      )
    }) {
      return finish(accept(outcome, &|x| x));
    }
  }

  // Integrate one finite sub-interval [a, b].
  let integrate_finite = |a: f64, b: f64| -> Option<f64> {
    // Projecting across a complex branch cut creates interior kinks; the
    // double-exponential rule is more robust for these component functions.
    if (expr_contains_head(integrand, "Re")
      || expr_contains_head(integrand, "Im"))
      && let Some(value) = tanh_sinh(&eval_at, a, b, tolerance, max_points)
    {
      return Some(value);
    }
    if let Some(outcome) = gk11_panel(&eval_at, a, b, 0).and_then(|root| {
      adaptive_gk11(
        &eval_at,
        &eval_offset,
        vec![root],
        &singular,
        gk_tolerance,
        max_recursion,
        max_points,
      )
    }) {
      return Some(accept(outcome, &|x| x));
    }
    if let Some(value) = tanh_sinh(&eval_at, a, b, tolerance, max_points) {
      return Some(value);
    }
    adaptive_simpson_checked(&eval_at, a, b, tolerance, max_recursion)
      .map(|outcome| accept(outcome, &|x| x))
  };

  // An integrand that oscillates (`Sin[x]/x`, `BesselJ[0, x]`, `Cos[x^2]`)
  // has no tail a change of variables can squeeze onto a finite interval:
  // the mapped integrand swings ever faster with growing amplitude. Its
  // integral over a half-line is instead summed between successive points
  // where its phase advances by π, and the series of those pieces
  // extrapolated to its limit.
  let oscillation =
    oscillatory_phase(symbolic.as_ref().unwrap_or(integrand), &var_name);
  // `∫_start^∞ f(sign·y) dy` in the coordinate `y = sign·x`.
  let oscillatory = |phase: &[f64], start: f64, sign: f64| -> Option<f64> {
    let f = |y: f64| eval_at(sign * y);
    let reflected: Vec<f64> = phase
      .iter()
      .enumerate()
      .map(|(k, c)| if k % 2 == 1 { sign * c } else { *c })
      .collect();
    let head = |y0: f64, y1: f64| -> Option<f64> {
      if sign > 0.0 {
        integrate_finite(y0, y1)
      } else {
        integrate_finite(-y1, -y0)
      }
    };
    let tail = oscillatory_half_line(
      &f,
      &reflected,
      start,
      &head,
      gk_tolerance,
      max_recursion,
    )?;
    if tail.bounded_divergent {
      bounded_divergent.set(true);
    }
    Some(accept(
      GkOutcome {
        value: tail.value,
        error: tail.error,
        converged: tail.converged,
        worst: tail.reached,
        depth: max_recursion,
      },
      &|y| sign * y,
    ))
  };

  // Integrate one sub-interval [a, b], handling infinite end bounds via a
  // tangent substitution. Interior waypoints are always finite.
  let integrate_segment = |a: f64, b: f64| -> Option<f64> {
    let a_inf = a.is_infinite() && a < 0.0;
    let b_inf = b.is_infinite() && b > 0.0;
    if let Some(phase) = &oscillation
      && (a_inf || b_inf)
    {
      let value = match (a_inf, b_inf) {
        // Split at 0 into two half-lines.
        (true, true) => oscillatory(phase, 0.0, -1.0)
          .and_then(|left| Some(left + oscillatory(phase, 0.0, 1.0)?)),
        (true, false) => oscillatory(phase, -b, -1.0),
        _ => oscillatory(phase, a, 1.0),
      };
      if value.is_some() {
        return value;
      }
    }
    // A tail that decays like a power of `x` below 3 is integrated past
    // `|x| = 1` in `u = Log[|x|]` (see slowly_decaying_tail_integral); the
    // tangent mapping below stops near 10^10, short of a sizable part of it.
    // A range infinite at both ends takes this way when both tails do.
    if oscillation.is_none()
      && (a_inf || b_inf)
      && let Some(value) = (|| {
        // ∫ over |x| ≥ c towards the end in direction `sign`.
        let tail = |sign: f64, c: f64| -> Option<f64> {
          if !tail_decays_slowly(&eval_at, sign) {
            return None;
          }
          if sign > 0.0 {
            return slowly_decaying_tail_integral(integrand, &var_name, c);
          }
          let minus_x = call(
            "Times",
            vec![Expr::Integer(-1), Expr::Identifier(var_name.clone())],
          );
          let mirrored =
            crate::syntax::substitute_variable(integrand, &var_name, &minus_x);
          slowly_decaying_tail_integral(&mirrored, &var_name, c)
        };
        if a_inf && b_inf {
          return Some(
            tail(1.0, 1.0)? + tail(-1.0, 1.0)? + integrate_finite(-1.0, 1.0)?,
          );
        }
        let (sign, end) = if b_inf { (1.0, a) } else { (-1.0, -b) };
        let c = end.max(1.0);
        let far = tail(sign, c)?;
        let near = match (end < c, b_inf) {
          (false, _) => 0.0,
          (true, true) => integrate_finite(a, c)?,
          (true, false) => integrate_finite(-c, b)?,
        };
        Some(near + far)
      })()
    {
      return Some(value);
    }
    let half_pi = std::f64::consts::FRAC_PI_2;
    let eps = 1e-10;
    // Integrate a mapped integrand `g` over [lo, hi]. Adaptive
    // Gauss-Kronrod on a few starting panels estimates its error from the
    // whole panel, so an integrand that oscillates (a product of Hermite
    // polynomials under a Gaussian) is not accepted early, as Simpson's
    // three-point comparison can do when the samples happen to agree.
    // Simpson is kept as the fallback for integrands GK cannot sample.
    let mapped = |g: &dyn Fn(f64) -> Option<f64>,
                  lo: f64,
                  hi: f64,
                  to_x: &dyn Fn(f64) -> f64| {
      const START_PANELS: usize = 8;
      let width = (hi - lo) / START_PANELS as f64;
      (0..START_PANELS)
        .map(|k| {
          let a = lo + width * k as f64;
          let b = if k + 1 == START_PANELS { hi } else { a + width };
          gk11_panel(&g, a, b, 0)
        })
        .collect::<Option<Vec<_>>>()
        .and_then(|panels| {
          adaptive_gk11(
            &g,
            &|endpoint: f64, offset: f64| g(endpoint + offset),
            panels,
            &|t: f64| t == lo || t == hi,
            gk_tolerance,
            max_recursion,
            max_points,
          )
        })
        .or_else(|| {
          adaptive_simpson_checked(g, lo, hi, tolerance, max_recursion)
        })
        .map(|outcome| {
          // The mapped range stops short of an infinite end. When the
          // integrand does not decay there faster than `1/x`, the integral
          // diverges and the estimate is only that of the cut-off range.
          // `t = hi` is +∞, or -∞ for a range (-∞, b); `t = lo` is -∞
          // for (-∞, ∞).
          let divergent_end = [
            (a_inf && b_inf, lo, -1.0),
            (a_inf && !b_inf, hi, -1.0),
            (b_inf, hi, 1.0),
          ]
          .into_iter()
          .find(|(inf, _, sign)| *inf && tail_diverges(&probe, *sign));
          match divergent_end {
            Some((_, t, _)) => accept(
              GkOutcome {
                converged: false,
                error: outcome.error.max(outcome.value.abs()),
                worst: t,
                ..outcome
              },
              to_x,
            ),
            None => accept(outcome, to_x),
          }
        })
    };
    if a_inf && b_inf {
      // (-∞, ∞): x = tan(t), dx = sec²(t) dt over (-π/2, π/2).
      let g = |t: f64| eval_at(t.tan()).map(|v| v / (t.cos() * t.cos()));
      mapped(&g, -half_pi + eps, half_pi - eps, &|t| t.tan())
    } else if a_inf {
      // (-∞, b): x = b - tan(t), t in (0, π/2).
      let g = |t: f64| eval_at(b - t.tan()).map(|v| v / (t.cos() * t.cos()));
      mapped(&g, eps, half_pi - eps, &|t| b - t.tan())
    } else if b_inf {
      // (a, ∞): x = a + tan(t), t in (0, π/2).
      let g = |t: f64| eval_at(a + t.tan()).map(|v| v / (t.cos() * t.cos()));
      mapped(&g, eps, half_pi - eps, &|t| a + t.tan())
    } else {
      integrate_finite(a, b)
    }
  };

  // Sum the integral over each consecutive pair of boundary points. A single
  // `{var, a, b}` range is just one segment.
  let mut total = 0.0;
  for pair in bounds.windows(2) {
    match integrate_segment(pair[0], pair[1]) {
      Some(v) => total += v,
      None => {
        return Err(InterpreterError::EvaluationError(
          "NIntegrate: failed to converge or integrand is not numeric".into(),
        ));
      }
    }
  }
  finish(total)
}

/// Whether the integrand grows at least like `1/|x - point|` when `x`
/// approaches the finite `point` from the side `side` (±1), keeping one
/// sign: then its integral up to `point` diverges.
fn endpoint_diverges(
  eval_at: &dyn Fn(f64) -> Option<f64>,
  point: f64,
  side: f64,
) -> bool {
  let scale = point.abs().max(1.0);
  let Some(values) = (3..=9)
    .map(|k| {
      let d = 10f64.powi(-k) * scale;
      eval_at(point + side * d).filter(|v| v.is_finite() && *v != 0.0)
    })
    .collect::<Option<Vec<f64>>>()
  else {
    return false;
  };
  if values.iter().any(|v| v.signum() != values[0].signum()) {
    return false;
  }
  values.windows(2).all(|w| {
    let growth = (w[1].abs() / w[0].abs()).log10();
    growth >= 1.0 - 1e-3
  })
}

/// Whether the integrand decays no faster than `1/x` towards the infinite
/// end in direction `sign`, keeping one sign: then its integral to that end
/// diverges. The local power `-d log|f| / d log|x|` is measured between
/// successive decades far out.
fn tail_diverges(eval_at: &dyn Fn(f64) -> Option<f64>, sign: f64) -> bool {
  let xs = [1e5, 1e6, 1e7, 1e8, 1e9];
  let Some(values) = xs
    .iter()
    .map(|x| eval_at(sign * x).filter(|v| v.is_finite() && *v != 0.0))
    .collect::<Option<Vec<f64>>>()
  else {
    return false;
  };
  if values.iter().any(|v| v.signum() != values[0].signum()) {
    return false;
  }
  values.windows(2).all(|w| {
    let decay = -(w[1].abs() / w[0].abs()).log10();
    decay <= 1.0 + 1e-3
  })
}

/// Whether the integrand decays towards the infinite end in direction
/// `sign` like a power of `x` between 1 and 3 (`x^-1.1`, `1/(x Log[x]^2)`,
/// `1/x^2`), keeping one sign. Such a tail holds a part of the integral
/// (a twentieth of `∫_3^∞ 1/(x Log[x]^2)`, `10^-10` of `∫_1^∞ 1/x^2`)
/// beyond the range a machine-number mapping samples.
pub(crate) fn tail_decays_slowly(
  eval_at: &dyn Fn(f64) -> Option<f64>,
  sign: f64,
) -> bool {
  let xs = [1e6, 1e7, 1e8, 1e9];
  let Some(values) = xs
    .iter()
    .map(|x| eval_at(sign * x).filter(|v| v.is_finite() && *v != 0.0))
    .collect::<Option<Vec<f64>>>()
  else {
    return false;
  };
  if values.iter().any(|v| v.signum() != values[0].signum()) {
    return false;
  }
  values.windows(2).all(|w| {
    let decay = -(w[1].abs() / w[0].abs()).log10();
    decay > 1.0 + 1e-3 && decay < 2.95
  })
}

/// `∫_c^∞ g(u) du` by exp-sinh (double-exponential) quadrature, with
/// `u = c + exp(π/2 sinh t)`: the transformed integrand decays
/// double-exponentially for an algebraically or exponentially decaying `g`.
/// The trapezoidal step is halved until two estimates agree. `None` when
/// `g` is not a finite number at a needed point or the estimates do not
/// settle.
pub(crate) fn exp_sinh_integral(
  g: &dyn Fn(f64) -> Option<f64>,
  c: f64,
) -> Option<f64> {
  use std::f64::consts::FRAC_PI_2;
  // The weighted integrand at `t`; `None` past the machine range of `u`,
  // where the terms have long become negligible.
  let term = |t: f64| -> Option<Option<f64>> {
    let e = (FRAC_PI_2 * t.sinh()).exp();
    let u = c + e;
    if !u.is_finite() {
      return Some(None);
    }
    let v = g(u)?;
    if !v.is_finite() {
      return None;
    }
    Some(Some(v * e * FRAC_PI_2 * t.cosh()))
  };
  // The sum of the terms at `t = (k + offset) h` for k = 0, 1, … in the
  // direction `dir`, until they stay negligible.
  let sweep = |h: f64, offset: f64, dir: f64, scale: f64| -> Option<f64> {
    let mut sum = 0.0;
    let mut quiet = 0;
    for k in 0..4000 {
      let t = dir * (k as f64 + offset) * h;
      // Far out, where the terms are already negligible, `g` may no longer
      // be computable (an overflowing `E^u` in it); that ends the sweep.
      let Some(v) = (match term(t) {
        Some(v) => v,
        None if quiet > 0 => break,
        None => return None,
      }) else {
        break;
      };
      sum += v;
      if v.abs() <= 1e-18 * (scale.max(sum.abs())).max(1e-300) {
        quiet += 1;
        if quiet >= 3 {
          break;
        }
      } else {
        quiet = 0;
      }
    }
    Some(sum)
  };
  let mut h = 1.0;
  let center = term(0.0)?.unwrap_or(0.0);
  let mut sum = center + sweep(h, 1.0, 1.0, 0.0)? + sweep(h, 1.0, -1.0, 0.0)?;
  let mut estimate = h * sum;
  for _ in 0..8 {
    let scale = sum.abs();
    let odd = sweep(h, 0.5, 1.0, scale)? + sweep(h, 0.5, -1.0, scale)?;
    sum += odd;
    h /= 2.0;
    let refined = h * sum;
    if (refined - estimate).abs() <= 1e-10 * refined.abs() {
      return Some(refined);
    }
    estimate = refined;
  }
  None
}

/// `∫_c^∞ f dx` for `c > 0` and an `f` of `var` whose tail decays slowly:
/// with `x = E^u` the integrand becomes `f(E^u) E^u`, which after
/// `PowerExpand` no longer leaves the machine range far out
/// (`1/(x Log[x]^2)` becomes `1/u^2`, `x^-1.1` becomes `E^(-0.1 u)`), and
/// that is integrated over `u ≥ Log[c]` by exp-sinh quadrature. `None` when
/// the transformed integrand cannot be evaluated or disagrees with `f`.
pub(crate) fn slowly_decaying_tail_integral(
  f: &Expr,
  var: &str,
  c: f64,
) -> Option<f64> {
  if c <= 0.0 {
    return None;
  }
  let u = Expr::Identifier(var.to_string());
  let exp_u = call("Power", vec![Expr::Constant("E".to_string()), u.clone()]);
  let transformed = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call1(
      "PowerExpand",
      call(
        "Times",
        vec![crate::syntax::substitute_variable(f, var, &exp_u), exp_u],
      ),
    ))
  })
  .ok()?;
  let compiled = crate::functions::polynomial_ast::solve::compile_numeric(
    &transformed,
    &[var.to_string()],
  );
  let value_of = |e: &Expr, x: f64| -> Option<f64> {
    let substituted =
      crate::syntax::substitute_variable(e, var, &Expr::Real(x));
    crate::quietly(|| {
      let v = crate::evaluator::evaluate_expr_to_expr(&call1("N", substituted))
        .ok()?;
      crate::functions::math_ast::try_eval_to_f64(&v)
    })
  };
  let g = |x: f64| -> Option<f64> {
    if let Some(node) = &compiled {
      let v = node.eval(&[x]);
      if v.is_finite() {
        return Some(v);
      }
    }
    value_of(&transformed, x).filter(|v| v.is_finite())
  };
  // PowerExpand is exact for x = E^u > 0; still, check the transformed
  // integrand against the original at a couple of points.
  let lo = c.ln();
  for du in [0.5, 3.0] {
    let x = (lo + du).exp();
    let (Some(expected), Some(got)) = (value_of(f, x), g(lo + du)) else {
      return None;
    };
    if (expected * x - got).abs() > 1e-8 * got.abs().max(1e-300) {
      return None;
    }
  }
  exp_sinh_integral(&g, lo)
}

/// A machine real as a message shows it: rounded to six significant digits,
/// the way wolframscript's `$MessagePrePrint` prints numbers.
fn message_real(x: f64) -> Expr {
  if !x.is_finite() || x == 0.0 {
    return Expr::Real(x);
  }
  Expr::Real(format!("{x:.5e}").parse().unwrap_or(x))
}

/// The phase `u(x)` (polynomial coefficients, index = degree) an integrand
/// oscillates with: the argument of its `Sin`, `Cos` and `Sinc` factors, or
/// the linear argument of a `BesselJ` or `BesselY`. Several linear phases
/// whose frequencies are integer multiples of the lowest one share that
/// one. `None` when the integrand does not oscillate, or does so in a way
/// the half-period series cannot follow: a phase that is not a polynomial,
/// incommensurate frequencies, or the periodic poles of `Tan` and its kin.
fn oscillatory_phase(expr: &Expr, var: &str) -> Option<Vec<f64>> {
  fn walk(e: &Expr, var: &str, phases: &mut Vec<Vec<f64>>) -> Option<()> {
    let mentions =
      |e: &Expr| crate::functions::polynomial_ast::expr_mentions_symbol(e, var);
    // `E^(I u)` oscillates with phase `u` (a complex integrand reaches the
    // quadrature as its `Re` and `Im` parts, `Re[E^(I x)/(1 + x^2)]`).
    if let Some((base, exponent)) = crate::functions::graphics::as_power(e)
      && matches!(base, Expr::Constant(c) if c == "E")
      && mentions(exponent)
      && let Ok(rotated) = crate::evaluator::evaluate_expr_to_expr(&call1(
        "Expand",
        call(
          "Times",
          vec![
            Expr::Integer(-1),
            Expr::Identifier("I".to_string()),
            exponent.clone(),
          ],
        ),
      ))
      && let Some(coeffs) =
        crate::functions::polynomial_ast::solve::inexact_poly_coeffs(
          &rotated, var,
        )
    {
      phases.push(coeffs);
      return Some(());
    }
    if let Expr::FunctionCall { name, args } = e
      && mentions(e)
    {
      let argument = match (name.as_str(), args.len()) {
        ("Sin" | "Cos" | "Sinc", 1) => Some((&args[0], false)),
        ("BesselJ" | "BesselY", 2) if !mentions(&args[0]) => {
          Some((&args[1], true))
        }
        (
          "BesselJ" | "BesselY" | "Tan" | "Cot" | "Sec" | "Csc" | "Sinh"
          | "Cosh" | "Tanh",
          _,
        ) => return None,
        _ => None,
      };
      if let Some((argument, linear_only)) = argument {
        let expanded = crate::evaluator::evaluate_expr_to_expr(&call1(
          "Expand",
          argument.clone(),
        ))
        .ok()?;
        let coeffs =
          crate::functions::polynomial_ast::solve::inexact_poly_coeffs(
            &expanded, var,
          )?;
        if linear_only && coeffs.len() != 2 {
          return None;
        }
        phases.push(coeffs);
        return Some(());
      }
    }
    for child in crate::syntax::expr_children(e) {
      walk(child, var, phases)?;
    }
    Some(())
  }
  let mut phases: Vec<Vec<f64>> = Vec::new();
  walk(expr, var, &mut phases)?;
  let first = phases.first()?.clone();
  let same_up_to_constant = |a: &[f64], b: &[f64]| {
    a.len() == b.len()
      && [1.0, -1.0].iter().any(|sign| {
        a.iter()
          .zip(b)
          .skip(1)
          .all(|(x, y)| (x - sign * y).abs() <= 1e-12 * x.abs().max(y.abs()))
      })
  };
  if phases.iter().all(|p| p == &first) {
    return Some(first);
  }
  if phases.iter().all(|p| same_up_to_constant(p, &first)) {
    let mut phase = first;
    phase[0] = 0.0;
    return Some(phase);
  }
  if phases.iter().any(|p| p.len() != 2) {
    return None;
  }
  let base = phases
    .iter()
    .map(|p| p[1].abs())
    .fold(f64::INFINITY, f64::min);
  phases
    .iter()
    .all(|p| {
      let ratio = p[1].abs() / base;
      (ratio - ratio.round()).abs() <= 1e-9 * ratio
    })
    .then(|| vec![0.0, base])
}

fn horner(coeffs: &[f64], x: f64) -> f64 {
  coeffs.iter().rev().fold(0.0, |acc, c| acc * x + c)
}

/// What [`oscillatory_half_line`] ended with. `reached` is the last point
/// the series summed to.
struct OscillatoryTail {
  value: f64,
  error: f64,
  converged: bool,
  bounded_divergent: bool,
  reached: f64,
}

/// `∫_start^∞ f(y) dy` for an integrand oscillating with the polynomial
/// phase `u(y)`. Past the last turning point of `u`, the points where `u`
/// advances by π split the half-line into half-periods. `head` integrates
/// from `start` to the first of them (it may hold an endpoint
/// singularity); every following half-period is a smooth piece for
/// Gauss–Kronrod. The partial sums of those pieces form an alternating (or,
/// for a squared oscillation, logarithmically convergent) series whose
/// limit Wynn's epsilon algorithm and Levin's u transformation extrapolate
/// — QUADPACK's QAWF scheme, with the transformation that settles best
/// chosen per call. Summing whole periods (pairs of pieces) is tried too: a
/// `1/(2 + Sin[x])` factor alternates between two different sequences.
fn oscillatory_half_line(
  f: &dyn Fn(f64) -> Option<f64>,
  phase: &[f64],
  start: f64,
  head: &dyn Fn(f64, f64) -> Option<f64>,
  tol: f64,
  max_depth: u32,
) -> Option<OscillatoryTail> {
  const MIN_TERMS: usize = 12;
  const MAX_TERMS: usize = 400;
  let pi = std::f64::consts::PI;
  let sign = phase.last()?.signum();
  // Past the Cauchy bound on the roots of u', the phase is monotone.
  let derivative: Vec<f64> = phase
    .iter()
    .enumerate()
    .skip(1)
    .map(|(k, c)| k as f64 * c)
    .collect();
  let lead = *derivative.last()?;
  let monotone_from = if derivative.len() > 1 {
    1.0
      + derivative[..derivative.len() - 1]
        .iter()
        .map(|d| (d / lead).abs())
        .fold(0.0, f64::max)
  } else {
    f64::NEG_INFINITY
  };
  let u = |y: f64| sign * horner(phase, y);
  let du = |y: f64| sign * horner(&derivative, y);
  // The point past `from` where the oriented phase reaches `target`.
  let phase_point = |target: f64, from: f64| -> Option<f64> {
    let slope = du(from);
    let mut step = if slope > 0.0 {
      ((target - u(from)) / slope).max(f64::EPSILON * from.abs().max(1.0))
    } else {
      1.0
    };
    let mut lo = from;
    let mut hi = from + step;
    let mut tries = 0;
    while u(hi) < target {
      lo = hi;
      step *= 2.0;
      hi = lo + step;
      tries += 1;
      if tries > 200 || !hi.is_finite() {
        return None;
      }
    }
    for _ in 0..200 {
      let mid = f64::midpoint(lo, hi);
      if mid <= lo || mid >= hi {
        break;
      }
      if u(mid) < target {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    Some(hi)
  };

  let from = start.max(monotone_from);
  let mut cycle = (u(from) / pi).floor() + 1.0;
  let mut y = phase_point(cycle * pi, from)?;
  let mut sum = head(start, y)?;
  let piece_tol = (tol * 1e-3).max(1e-14);
  let mut terms: Vec<f64> = Vec::new();
  let mut sums: Vec<f64> = Vec::new();
  // Per transformation: its successive estimates.
  let mut histories: [Vec<f64>; 4] = Default::default();
  let mut best: Option<(f64, f64)> = None;
  while terms.len() < MAX_TERMS {
    cycle += 1.0;
    let next = phase_point(cycle * pi, y)?;
    let piece = gk11_panel(&f, y, next, 0).and_then(|root| {
      adaptive_gk11(
        &f,
        &|endpoint: f64, offset: f64| f(endpoint + offset),
        vec![root],
        &|_| false,
        piece_tol,
        max_depth,
        None,
      )
    })?;
    y = next;
    sum += piece.value;
    terms.push(piece.value);
    sums.push(sum);
    if terms.len() < MIN_TERMS {
      continue;
    }
    let whole_periods = terms.len().is_multiple_of(2);
    let (period_terms, period_sums): (Vec<f64>, Vec<f64>) = if whole_periods {
      terms
        .chunks(2)
        .zip(sums.iter().skip(1).step_by(2))
        .map(|(pair, s)| (pair[0] + pair[1], *s))
        .unzip()
    } else {
      (Vec::new(), Vec::new())
    };
    let estimates = [
      wynn_epsilon(&sums),
      levin_u(&sums, &terms),
      whole_periods.then(|| wynn_epsilon(&period_sums)).flatten(),
      whole_periods
        .then(|| levin_u(&period_sums, &period_terms))
        .flatten(),
    ];
    best = None;
    for (i, (history, estimate)) in
      histories.iter_mut().zip(estimates).enumerate()
    {
      // The whole-period transformations only move on even counts; one
      // that breaks down starts its history afresh.
      if i < 2 || whole_periods {
        match estimate {
          Some(estimate) => history.push(estimate),
          None => history.clear(),
        }
      }
      if let [.., e3, e2, e1] = history.as_slice() {
        let error = (e1 - e2).abs().max((e1 - e3).abs());
        if error.is_finite()
          && best.is_none_or(|(_, best_error)| error < best_error)
        {
          best = Some((*e1, error));
        }
      }
    }
    if let Some((value, error)) = best
      && error <= 1e-2 * tol * value.abs().max(1.0)
    {
      break;
    }
  }
  let (value, error) = best?;

  // A series whose pieces do not shrink has no sum; one whose pieces
  // alternate in sign still has an Abel mean, which is what extrapolating
  // it gives (`∫_0^∞ Sin[x] dx` → 1).
  let n = terms.len();
  let mean_size = |range: std::ops::Range<usize>| {
    let len = range.len() as f64;
    terms[range].iter().map(|t| t.abs()).sum::<f64>() / len
  };
  let decaying = mean_size(3 * n / 4..n) < 0.9 * mean_size(n / 4..n / 2);
  let bounded_divergent = !decaying;
  if bounded_divergent {
    let alternating = terms[n / 2..]
      .windows(2)
      .filter(|w| w[0] * w[1] < 0.0)
      .count();
    if 5 * alternating < 4 * (n - n / 2 - 1) {
      return None;
    }
  }
  Some(OscillatoryTail {
    value,
    error,
    converged: bounded_divergent || error <= tol * value.abs().max(1.0),
    bounded_divergent,
    reached: y,
  })
}

/// Wynn's epsilon algorithm: the last entry of the highest even column of
/// the epsilon table built from the partial sums `sums` (at most their last
/// 60, beyond which the table only amplifies roundoff).
fn wynn_epsilon(sums: &[f64]) -> Option<f64> {
  let s = &sums[sums.len().saturating_sub(60)..];
  let mut best = *s.last()?;
  let mut previous = vec![0.0; s.len() + 1];
  let mut current = s.to_vec();
  let mut column = 0;
  while current.len() > 1 {
    let mut next = Vec::with_capacity(current.len() - 1);
    for i in 0..current.len() - 1 {
      let difference = current[i + 1] - current[i];
      // Two equal entries: an even column has reached the limit; an odd one
      // cannot be continued.
      if difference.abs()
        <= 4.0 * f64::EPSILON * current[i].abs().max(current[i + 1].abs())
      {
        return Some(if column % 2 == 0 {
          current[i + 1]
        } else {
          best
        });
      }
      next.push(previous[i + 1] + 1.0 / difference);
    }
    column += 1;
    if column % 2 == 0 {
      best = *next.last()?;
    }
    previous = current;
    current = next;
  }
  best.is_finite().then_some(best)
}

/// Levin's u transformation of the partial sums `sums` of the series with
/// terms `terms`, on (at most) the last 17 of them.
fn levin_u(sums: &[f64], terms: &[f64]) -> Option<f64> {
  let len = sums.len();
  if len < 2 || terms.len() != len {
    return None;
  }
  let k = (len - 1).min(16);
  let n = len - 1 - k;
  let (mut numerator, mut denominator) = (0.0, 0.0);
  let mut binomial = 1.0;
  for j in 0..=k {
    let index = n + j;
    let omega = (index as f64 + 1.0) * terms[index];
    if omega == 0.0 || !omega.is_finite() {
      return None;
    }
    let weight = binomial
      * ((index as f64 + 1.0) / ((n + k) as f64 + 1.0)).powi(k as i32 - 1)
      / omega;
    let weight = if j % 2 == 0 { weight } else { -weight };
    numerator += weight * sums[index];
    denominator += weight;
    binomial *= (k - j) as f64 / (j + 1) as f64;
  }
  let value = numerator / denominator;
  value.is_finite().then_some(value)
}

/// Numerically integrates `integrand` (a function of `var_name`) along the
/// piecewise-linear path through `waypoints` — the contour form
/// `NIntegrate[f, {z, z0, z1, …, zn}]` takes when the zi are complex. Each
/// segment is parametrized as `z(t) = a + t (b - a)`, `t ∈ [0, 1]`, so it
/// contributes `∫₀¹ f(z(t)) (b - a) dt`; the real and imaginary parts of
/// that complex-valued integrand are quadrated independently with the same
/// adaptive Simpson rule the real-valued path uses.
fn nintegrate_complex_path(
  integrand: &Expr,
  var_name: &str,
  waypoints: &[(f64, f64)],
  tolerance: f64,
  max_recursion: u32,
) -> Result<Expr, InterpreterError> {
  // The integrand compiled once to complex arithmetic in the path variable,
  // with the symbolic evaluation below for what it cannot do.
  let compiled =
    crate::functions::polynomial_ast::complex_numeric::compile_complex_vars(
      integrand,
      &[var_name.to_string()],
    );
  let eval_at = |re: f64, im: f64| -> Option<(f64, f64)> {
    if let Some(node) = &compiled {
      let v = node.eval_c(&[
        crate::functions::polynomial_ast::complex_numeric::C::new(re, im),
      ]);
      if v.re.is_finite() && v.im.is_finite() {
        return Some((v.re, v.im));
      }
    }
    // A sampled point that lands exactly on the real axis (e.g. a path
    // waypoint given as a plain real number) substitutes a plain Real,
    // not Complex[re, 0.], to avoid the integrand mixing a Real and a
    // Complex operand.
    let z_expr = if im == 0.0 {
      Expr::Real(re)
    } else {
      crate::evaluator::evaluate_function_call_ast(
        "Complex",
        &[Expr::Real(re), Expr::Real(im)],
      )
      .ok()?
    };
    let substituted =
      crate::syntax::substitute_variable(integrand, var_name, &z_expr);
    let evaluated =
      crate::evaluator::evaluate_expr_to_expr(&substituted).ok()?;
    // Read the real/imaginary parts back out via `Re`/`Im` rather than a
    // hand-rolled structural match on the evaluated expression: a real
    // coefficient times a complex sum (e.g. `-0.4*(0. + 2.*I)`) does not
    // always get distributed out to a flat `Plus[re, im*I]` shape, but
    // `Re`/`Im` already know how to reduce any such numeric form.
    let re_v = crate::functions::math_ast::try_eval_to_f64(
      &crate::evaluator::evaluate_expr_to_expr(&crate::helpers::call1(
        "Re",
        evaluated.clone(),
      ))
      .ok()?,
    )?;
    let im_v = crate::functions::math_ast::try_eval_to_f64(
      &crate::evaluator::evaluate_expr_to_expr(&crate::helpers::call1(
        "Im", evaluated,
      ))
      .ok()?,
    )?;
    Some((re_v, im_v))
  };

  let converge_err = || {
    InterpreterError::EvaluationError(
      "NIntegrate: failed to converge or integrand is not numeric".into(),
    )
  };

  let mut total_re = 0.0;
  let mut total_im = 0.0;
  for pair in waypoints.windows(2) {
    let (a_re, a_im) = pair[0];
    let (b_re, b_im) = pair[1];
    let d_re = b_re - a_re;
    let d_im = b_im - a_im;
    let real_part = |t: f64| -> Option<f64> {
      let (fr, fi) = eval_at(a_re + t * d_re, a_im + t * d_im)?;
      Some(fr * d_re - fi * d_im)
    };
    let imag_part = |t: f64| -> Option<f64> {
      let (fr, fi) = eval_at(a_re + t * d_re, a_im + t * d_im)?;
      Some(fr * d_im + fi * d_re)
    };
    total_re +=
      adaptive_simpson(&real_part, 0.0, 1.0, tolerance, max_recursion)
        .ok_or_else(converge_err)?;
    total_im +=
      adaptive_simpson(&imag_part, 0.0, 1.0, tolerance, max_recursion)
        .ok_or_else(converge_err)?;
  }

  crate::evaluator::evaluate_function_call_ast(
    "Complex",
    &[Expr::Real(total_re), Expr::Real(total_im)],
  )
}

/// Convert an expression to an f64 bound, supporting Infinity/-Infinity
fn expr_to_bound(expr: &Expr) -> Option<f64> {
  if matches!(expr, Expr::Identifier(s) if s == "Infinity") {
    return Some(f64::INFINITY);
  }
  if crate::functions::math_ast::is_neg_infinity(expr) {
    return Some(f64::NEG_INFINITY);
  }
  // DirectedInfinity[1] = Infinity, DirectedInfinity[-1] = -Infinity
  if let Expr::FunctionCall { name, args } = expr
    && name == "DirectedInfinity"
    && args.len() == 1
  {
    if matches!(&args[0], Expr::Integer(1)) {
      return Some(f64::INFINITY);
    }
    if matches!(&args[0], Expr::Integer(-1)) {
      return Some(f64::NEG_INFINITY);
    }
  }
  if let Some(v) = crate::functions::math_ast::try_eval_to_f64(expr) {
    return Some(v);
  }
  // Limits such as `Re[EllipticTheta[...]]` stay symbolic until `N`
  // evaluates them.
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let numeric = crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
    name: "N".to_string(),
    args: vec![expr.clone()].into(),
  });
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  match numeric {
    Ok(Expr::Real(f)) if f.is_finite() => Some(f),
    _ => None,
  }
}

/// Exactly integrates `Boole[cond]` (as a function of `var_name`, holding
/// any other symbols in `cond` at whatever constant value they already
/// evaluate to) over `[lo, hi]` by finding where `cond` changes between
/// true and false and summing the widths of the true sub-intervals — the
/// integral of a 0/1 indicator is, by definition, the measure of the set
/// where it's 1, not a quantity a smoothness-assuming quadrature rule
/// should approximate.
///
/// A coarse scan first brackets every crossing (a sign change between
/// consecutive samples), then each bracket is bisected to machine
/// precision. This only finds crossings the scan's resolution actually
/// samples past — adequate for the boundaries ordinary regions produce
/// (circles, polygons, finitely many algebraic conditions), but a
/// pathologically thin true/false sliver narrower than the scan step could
/// still be missed, same as any other sampling-based method.
///
/// Returns `None` if `cond` doesn't evaluate to a definite `True`/`False`
/// everywhere sampled (e.g. it depends on a genuinely symbolic quantity),
/// so the caller falls back to generic numeric quadrature.
fn boole_exact_measure(
  cond: &Expr,
  var_name: &str,
  lo: f64,
  hi: f64,
) -> Option<f64> {
  boole_exact_measure_with_crossings(cond, var_name, lo, hi)
    .map(|(intervals, _, _)| interval_total(&intervals))
}

/// The summed length of disjoint intervals.
fn interval_total(intervals: &[(f64, f64)]) -> f64 {
  intervals.iter().map(|(a, b)| b - a).sum()
}

/// A one-dimensional `NIntegrate` of a product with a single `Boole[cond]`
/// factor, as the sum of `NIntegrate`s of the other factors over the
/// sub-intervals of `[lo, hi]` where `cond` holds (`args` is the original
/// call, whose options each piece keeps). `None` when the integrand has no
/// such shape or a piece does not come out as a number.
fn nintegrate_boole_product(
  args: &[Expr],
  integrand: &Expr,
  var_name: &str,
  lo: f64,
  hi: f64,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall {
    name,
    args: factors,
  } = integrand
  else {
    return Ok(None);
  };
  if name != "Times" {
    return Ok(None);
  }
  let is_boole = |f: &Expr| matches!(f, Expr::FunctionCall { name, args } if name == "Boole" && args.len() == 1);
  // Several `Boole` factors hold together where their conjunction does.
  let conditions: Vec<Expr> = factors
    .iter()
    .filter_map(|f| match f {
      Expr::FunctionCall { name, args }
        if name == "Boole" && args.len() == 1 =>
      {
        Some(args[0].clone())
      }
      _ => None,
    })
    .collect();
  let condition = match conditions.len() {
    0 => return Ok(None),
    1 => conditions.into_iter().next().unwrap(),
    _ => call("And", conditions),
  };
  let Some((intervals, _, _)) =
    boole_exact_measure_with_crossings(&condition, var_name, lo, hi)
  else {
    return Ok(None);
  };
  let rest: Vec<Expr> =
    factors.iter().filter(|f| !is_boole(f)).cloned().collect();
  let rest = match rest.len() {
    1 => rest.into_iter().next().unwrap(),
    _ => call("Times", rest),
  };
  let mut total = 0.0;
  for (a, b) in intervals {
    let mut piece_args = args.to_vec();
    piece_args[0] = rest.clone();
    piece_args[1] = Expr::List(
      vec![
        Expr::Identifier(var_name.to_string()),
        Expr::Real(a),
        Expr::Real(b),
      ]
      .into(),
    );
    let piece = nintegrate_ast_impl(&piece_args)?;
    let Some(v) = crate::functions::math_ast::try_eval_to_f64(&piece) else {
      return Ok(None);
    };
    total += v;
  }
  Ok(Some(Expr::Real(total)))
}

/// As [`boole_exact_measure`], but returns the sub-intervals of `[lo, hi]`
/// where `cond` holds (whose total length is the measure) and the sorted
/// True/False crossing points it found. An outer integration reducing over this one
/// (an iterated `NIntegrate` whose inner dimension is this same `Boole[…]`
/// condition) uses the *count* of crossings, not just the resulting
/// measure, to detect its own interior kinks: the region's topology at a
/// given outer sample — how many crossings the inner slice has — changes
/// exactly where the outer variable's own quadrature needs a breakpoint
/// (e.g. where a cutting plane starts, or stops, missing a circle
/// entirely, or starts, or stops, cutting all the way through it), whether
/// that shows up in the measure as hitting zero, hitting its local
/// maximum, or nothing simple at all.
///
/// The third value is a signature of the slice's topology: the crossing
/// count, refined (when the condition compiles) by which elementary
/// comparison flips at each crossing — on a half-disk `x^2 + y^2 <= 1 &&
/// y > x` the count stays 2 where the line starts cutting the circle, but
/// the comparison bounding the slice from below changes.
fn boole_exact_measure_with_crossings(
  cond: &Expr,
  var_name: &str,
  lo: f64,
  hi: f64,
) -> Option<(Vec<(f64, f64)>, Vec<f64>, usize)> {
  let span = hi - lo;
  if !span.is_finite() || span <= 0.0 {
    return None;
  }
  // The condition compiled to float comparisons; the evaluator handles
  // what the compiler does not know.
  let compiled = compile_condition(cond, var_name);
  // Comparisons of polynomials of degree at most 2 (balls, disks,
  // ellipses, half-spaces) flip exactly at the real roots of their
  // differences, which are solved for instead of scanned: the scan's 400
  // samples and bisections, repeated for every outer sample of an iterated
  // integral, made a 3D ball's volume take seconds.
  let algebraic = compiled
    .as_ref()
    .and_then(|_| quadratic_comparison_roots(cond, var_name, lo, hi));
  let pred = |v: f64| -> Option<bool> {
    if let Some(c) = &compiled
      && let Some(b) = c.eval(v)
    {
      return Some(b);
    }
    let substituted =
      crate::syntax::substitute_variable(cond, var_name, &Expr::Real(v));
    match &crate::evaluator::evaluate_expr_to_expr(&substituted).ok()? {
      Expr::Identifier(s) if s == "True" => Some(true),
      Expr::Identifier(s) if s == "False" => Some(false),
      _ => None,
    }
  };

  // Only needs to bracket each crossing, not locate it — bisection below
  // refines to machine precision regardless of how coarse the bracket is.
  // Kept modest because the outer reduction of an iterated integral (e.g.
  // an area/volume double integral) calls this once per outer sample.
  let mut crossings = match algebraic {
    Some(roots) => roots,
    None => scan_crossings(&pred, compiled.as_ref(), lo, hi)?,
  };
  if compiled.is_some() {
    crossings.sort_by(f64::total_cmp);
    // Keep only the points where the condition itself changes.
    let mut bounds = vec![lo];
    bounds.extend(crossings.iter().copied());
    bounds.push(hi);
    let truth: Vec<Option<bool>> = bounds
      .windows(2)
      .map(|w| pred(f64::midpoint(w[0], w[1])))
      .collect();
    crossings = (0..crossings.len())
      .filter(|&i| truth[i] != truth[i + 1])
      .map(|i| crossings[i])
      .collect();
  }
  crossings.sort_by(f64::total_cmp);

  let mut points = Vec::with_capacity(crossings.len() + 2);
  points.push(lo);
  points.extend(crossings.iter().copied());
  points.push(hi);
  let mut intervals = Vec::new();
  for w in points.windows(2) {
    let (a, b) = (w[0], w[1]);
    if b > a && pred(f64::midpoint(a, b))? {
      intervals.push((a, b));
    }
  }
  let mut signature = crossings.len();
  if let Some(c) = &compiled {
    let eps = span * 1e-9;
    for &x in &crossings {
      let (before, after) = (c.atoms(x - eps), c.atoms(x + eps));
      let flipped = before
        .iter()
        .zip(&after)
        .position(|(p, q)| p != q)
        .map_or(0, |i| i + 1);
      signature = signature.wrapping_mul(31).wrapping_add(flipped);
    }
  }
  Some((intervals, crossings, signature))
}

/// The candidate True/False crossings of a condition on `[lo, hi]`, found
/// by scanning: every sign change of `pred` between scan samples, and of
/// each elementary comparison of `compiled`, bisected to machine
/// precision. `None` when `pred` is indeterminate at a sample.
fn scan_crossings(
  pred: &dyn Fn(f64) -> Option<bool>,
  compiled: Option<&CompiledCondition>,
  lo: f64,
  hi: f64,
) -> Option<Vec<f64>> {
  let span = hi - lo;
  // Only needs to bracket each crossing, not locate it — bisection below
  // refines to machine precision regardless of how coarse the bracket is.
  // Kept modest because the outer reduction of an iterated integral (e.g.
  // an area/volume double integral) calls this once per outer sample.
  const SCAN_POINTS: u32 = 400;
  let step = span / f64::from(SCAN_POINTS);
  let mut samples = Vec::with_capacity(SCAN_POINTS as usize + 1);
  for i in 0..=SCAN_POINTS {
    let v = if i == SCAN_POINTS {
      hi
    } else {
      lo + step * f64::from(i)
    };
    samples.push((v, pred(v)?));
  }

  // Bisect each bracketed True/False transition down to a precise crossing.
  let mut crossings = Vec::new();
  for w in samples.windows(2) {
    let ((a, pa), (b, _)) = (w[0], w[1]);
    if w[0].1 == w[1].1 {
      continue;
    }
    let (mut lo_b, mut hi_b) = (a, b);
    for _ in 0..60 {
      let mid = f64::midpoint(lo_b, hi_b);
      match pred(mid) {
        Some(p) if p == pa => lo_b = mid,
        Some(_) => hi_b = mid,
        // An indeterminate probe exactly at the crossing (e.g. a removable
        // discontinuity in `cond` itself) — stop refining, keep the
        // current bracket as the crossing location.
        None => break,
      }
    }
    crossings.push(f64::midpoint(lo_b, hi_b));
  }
  // A sliver where two comparisons overlap only briefly (where the line
  // `y > x` meets the circle `x^2 + y^2 <= 1`) can be thinner than the scan
  // step, but each comparison on its own flips over a wide range: locate
  // the flips of every elementary comparison and keep those where the
  // whole condition changes.
  if let Some(c) = compiled {
    let atom_samples: Vec<(f64, Vec<bool>)> =
      samples.iter().map(|&(v, _)| (v, c.atoms(v))).collect();
    for w in atom_samples.windows(2) {
      let ((a, aa), (b, ab)) = (&w[0], &w[1]);
      for k in 0..aa.len().min(ab.len()) {
        if aa[k] == ab[k] {
          continue;
        }
        let (mut lo_b, mut hi_b) = (*a, *b);
        for _ in 0..60 {
          let mid = f64::midpoint(lo_b, hi_b);
          match c.atoms(mid).get(k) {
            Some(&p) if p == aa[k] => lo_b = mid,
            Some(_) => hi_b = mid,
            None => break,
          }
        }
        let x = f64::midpoint(lo_b, hi_b);
        if !crossings
          .iter()
          .any(|&y: &f64| (y - x).abs() <= span * 1e-12)
        {
          crossings.push(x);
        }
      }
    }
  }
  Some(crossings)
}

/// The real roots in `(lo, hi)` of `lhs - rhs` for every elementary
/// comparison of the region condition `cond`, when each difference is a
/// polynomial of degree at most 2 in `var` with machine coefficients; the
/// condition can only change truth value at those points. `None` for any
/// other condition (a higher degree, a transcendental function, a
/// symbolic parameter), which is left to the scan.
fn quadratic_comparison_roots(
  cond: &Expr,
  var: &str,
  lo: f64,
  hi: f64,
) -> Option<Vec<f64>> {
  fn links<'a>(cond: &'a Expr, out: &mut Vec<(&'a Expr, &'a Expr)>) -> bool {
    match cond {
      Expr::Identifier(s) if s == "True" || s == "False" => true,
      Expr::Comparison { operands, .. } => {
        out.extend(operands.windows(2).map(|w| (&w[0], &w[1])));
        true
      }
      Expr::BinaryOp {
        op: BinaryOperator::And | BinaryOperator::Or,
        left,
        right,
      } => links(left, out) && links(right, out),
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } => links(operand, out),
      Expr::FunctionCall { name, args } => match name.as_str() {
        "And" | "Or" | "Not" => args.iter().all(|a| links(a, out)),
        "Less" | "LessEqual" | "Greater" | "GreaterEqual" | "Equal"
        | "Unequal"
          if args.len() >= 2 =>
        {
          out.extend(args.windows(2).map(|w| (&w[0], &w[1])));
          true
        }
        _ => false,
      },
      _ => false,
    }
  }
  let mut pairs = Vec::new();
  if !links(cond, &mut pairs) {
    return None;
  }
  let vars = [var.to_string()];
  let mut roots = Vec::new();
  for (lhs, rhs) in pairs {
    let g = call(
      "Plus",
      vec![
        lhs.clone(),
        call("Times", vec![Expr::Integer(-1), rhs.clone()]),
      ],
    );
    if !crate::functions::polynomial_ast::expr_contains_identifier(&g, var) {
      continue;
    }
    if !crate::functions::polynomial_ast::is_polynomial(&g, var)
      || !matches!(
        crate::functions::polynomial_ast::max_power_int(&g, var),
        Some(1 | 2)
      )
    {
      return None;
    }
    let node =
      crate::functions::polynomial_ast::solve::compile_numeric(&g, &vars)?;
    let f = |v: f64| node.eval(&[v]);
    // Coefficients of c0 + c1 v + c2 v^2 from three samples.
    let (fm, f0, fp) = (f(-1.0), f(0.0), f(1.0));
    if !(fm.is_finite() && f0.is_finite() && fp.is_finite()) {
      return None;
    }
    let (c0, c1, c2) = (f0, (fp - fm) / 2.0, f64::midpoint(fp, fm) - f0);
    let mut candidates = Vec::with_capacity(2);
    if c2 == 0.0 {
      if c1 != 0.0 {
        candidates.push(-c0 / c1);
      }
    } else {
      let disc = c1 * c1 - 4.0 * c2 * c0;
      if disc >= 0.0 {
        // The cancellation-free pair of quadratic roots.
        let sign = if c1 < 0.0 { -1.0 } else { 1.0 };
        let q = -0.5 * (c1 + sign * disc.sqrt());
        candidates.push(q / c2);
        if q != 0.0 {
          candidates.push(c0 / q);
        }
      }
    }
    for mut r in candidates {
      // Polish against the compiled difference itself.
      for _ in 0..3 {
        let d = c1 + 2.0 * c2 * r;
        let step = f(r) / d;
        if d == 0.0 || !step.is_finite() {
          break;
        }
        r -= step;
      }
      if r.is_finite() && r > lo && r < hi {
        roots.push(r);
      }
    }
  }
  roots.sort_by(f64::total_cmp);
  roots.dedup_by(|a, b| (*a - *b).abs() <= (hi - lo) * 1e-14);
  Some(roots)
}

/// The points of `(lo, hi)` where the equation `eq` (`Cos[x] == 0`) holds:
/// the sign changes of `lhs - rhs` on a fine scan, bisected, keeping only
/// genuine zeros (not the sign flips of a pole).
fn exclusion_points(eq: &Expr, var: &str, lo: f64, hi: f64) -> Vec<f64> {
  let (lhs, rhs) = match eq {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && matches!(operators.as_slice(), [ComparisonOp::Equal]) =>
    {
      (&operands[0], &operands[1])
    }
    Expr::FunctionCall { name, args } if name == "Equal" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return Vec::new(),
  };
  let g = call(
    "Plus",
    vec![
      lhs.clone(),
      call("Times", vec![Expr::Integer(-1), rhs.clone()]),
    ],
  );
  let Some(node) = crate::functions::polynomial_ast::solve::compile_numeric(
    &g,
    &[var.to_string()],
  ) else {
    return Vec::new();
  };
  let f = |x: f64| node.eval(&[x]);
  const SCAN: u32 = 4000;
  let step = (hi - lo) / f64::from(SCAN);
  let mut points = Vec::new();
  let mut prev = (lo, f(lo));
  for i in 1..=SCAN {
    let x = if i == SCAN {
      hi
    } else {
      lo + step * f64::from(i)
    };
    let cur = (x, f(x));
    if cur.1 == 0.0 && x < hi {
      points.push(x);
    } else if prev.1.is_finite()
      && cur.1.is_finite()
      && prev.1 != 0.0
      && prev.1.signum() != cur.1.signum()
    {
      let (mut a, mut b, fa) = (prev.0, cur.0, prev.1);
      for _ in 0..80 {
        let m = f64::midpoint(a, b);
        let fm = f(m);
        if !fm.is_finite() {
          break;
        }
        if fm.signum() == fa.signum() {
          a = m;
        } else {
          b = m;
        }
      }
      let root = f64::midpoint(a, b);
      let scale = prev.1.abs().max(cur.1.abs()).max(1.0);
      if f(root).abs() <= 1e-6 * scale {
        points.push(root);
      }
    }
    prev = cur;
  }
  points
}

/// Whether `f` takes a non-real value at some point of a coarse grid over
/// the iterated ranges `outer`, `inner…` (inner bounds may depend on the
/// outer variables, so each is evaluated after the outer ones are fixed).
fn integrand_samples_complex(f: &Expr, outer: &Expr, inner: &[Expr]) -> bool {
  const FRACTIONS: [f64; 3] = [0.21, 0.53, 0.87];
  fn go(f: &Expr, ranges: &[Expr]) -> bool {
    let Some((first, rest)) = ranges.split_first() else {
      return matches!(
        crate::evaluator::evaluate_expr_to_expr(&call("N", vec![f.clone()])),
        Ok(v) if expr_contains_imaginary_unit(&v)
      );
    };
    let Expr::List(items) = first else {
      return false;
    };
    let Expr::Identifier(var) = &items[0] else {
      return false;
    };
    let bound = |e: &Expr| {
      crate::evaluator::evaluate_expr_to_expr(e)
        .ok()
        .and_then(|e| crate::functions::math_ast::try_eval_to_f64(&e))
        .filter(|v| v.is_finite())
    };
    let (Some(lo), Some(hi)) =
      (bound(&items[1]), bound(&items[items.len() - 1]))
    else {
      return false;
    };
    FRACTIONS.iter().any(|t| {
      let v = Expr::Real(lo + (hi - lo) * t);
      let f_v = crate::syntax::substitute_variable(f, var, &v);
      let rest_v: Vec<Expr> = rest
        .iter()
        .map(|r| crate::syntax::substitute_variable(r, var, &v))
        .collect();
      go(&f_v, &rest_v)
    })
  }
  let mut ranges = vec![outer.clone()];
  ranges.extend(inner.iter().cloned());
  let snapshot = crate::snapshot_warnings();
  let complex = go(f, &ranges);
  crate::restore_warnings(snapshot);
  complex
}

/// A region condition (`1/4 <= x^2 + 4 y^2 <= 1 && y > x`) compiled to
/// machine arithmetic in one variable.
enum CompiledCondition {
  Compare(
    Vec<crate::functions::polynomial_ast::solve::NumNode>,
    Vec<ComparisonOp>,
  ),
  And(Vec<CompiledCondition>),
  Or(Vec<CompiledCondition>),
  Not(Box<CompiledCondition>),
  Const(bool),
}

impl CompiledCondition {
  /// The truth value of every elementary comparison (each link of a
  /// chained one) at `v`, in a fixed order; `false` where not a real.
  fn atoms(&self, v: f64) -> Vec<bool> {
    let mut out = Vec::new();
    self.collect_atoms(v, &mut out);
    out
  }

  fn collect_atoms(&self, v: f64, out: &mut Vec<bool>) {
    match self {
      CompiledCondition::Const(_) => {}
      CompiledCondition::Not(c) => c.collect_atoms(v, out),
      CompiledCondition::And(cs) | CompiledCondition::Or(cs) => {
        for c in cs {
          c.collect_atoms(v, out);
        }
      }
      CompiledCondition::Compare(sides, ops) => {
        let values: Vec<f64> = sides.iter().map(|s| s.eval(&[v])).collect();
        for (k, op) in ops.iter().enumerate() {
          out.push(compare_f64(*op, values[k], values[k + 1]).unwrap_or(false));
        }
      }
    }
  }

  /// The condition at `v`; `None` when a side is not a finite real.
  fn eval(&self, v: f64) -> Option<bool> {
    match self {
      CompiledCondition::Const(b) => Some(*b),
      CompiledCondition::Not(c) => c.eval(v).map(|b| !b),
      CompiledCondition::And(cs) => {
        let mut all = true;
        for c in cs {
          all &= c.eval(v)?;
        }
        Some(all)
      }
      CompiledCondition::Or(cs) => {
        let mut any = false;
        for c in cs {
          any |= c.eval(v)?;
        }
        Some(any)
      }
      CompiledCondition::Compare(sides, ops) => {
        let values: Vec<f64> = sides.iter().map(|s| s.eval(&[v])).collect();
        if values.iter().any(|x| !x.is_finite()) {
          return None;
        }
        let mut holds = true;
        for (k, op) in ops.iter().enumerate() {
          holds &= compare_f64(*op, values[k], values[k + 1])?;
        }
        Some(holds)
      }
    }
  }
}

/// `a op b` for machine reals; `None` for the structural comparisons.
fn compare_f64(op: ComparisonOp, a: f64, b: f64) -> Option<bool> {
  Some(match op {
    ComparisonOp::Less => a < b,
    ComparisonOp::LessEqual => a <= b,
    ComparisonOp::Greater => a > b,
    ComparisonOp::GreaterEqual => a >= b,
    ComparisonOp::Equal => a == b,
    ComparisonOp::NotEqual => a != b,
    ComparisonOp::SameQ | ComparisonOp::UnsameQ => return None,
  })
}

fn compile_condition(cond: &Expr, var: &str) -> Option<CompiledCondition> {
  let vars = [var.to_string()];
  let all = |items: &[Expr]| -> Option<Vec<CompiledCondition>> {
    items.iter().map(|c| compile_condition(c, var)).collect()
  };
  match cond {
    Expr::Identifier(s) if s == "True" => Some(CompiledCondition::Const(true)),
    Expr::Identifier(s) if s == "False" => {
      Some(CompiledCondition::Const(false))
    }
    Expr::Comparison {
      operands,
      operators,
    } => {
      let sides = operands
        .iter()
        .map(|o| {
          crate::functions::polynomial_ast::solve::compile_numeric(o, &vars)
        })
        .collect::<Option<Vec<_>>>()?;
      Some(CompiledCondition::Compare(sides, operators.clone()))
    }
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => Some(CompiledCondition::And(vec![
      compile_condition(left, var)?,
      compile_condition(right, var)?,
    ])),
    Expr::BinaryOp {
      op: BinaryOperator::Or,
      left,
      right,
    } => Some(CompiledCondition::Or(vec![
      compile_condition(left, var)?,
      compile_condition(right, var)?,
    ])),
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => Some(CompiledCondition::Not(Box::new(compile_condition(
      operand, var,
    )?))),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "And" => Some(CompiledCondition::And(all(args)?)),
      "Or" => Some(CompiledCondition::Or(all(args)?)),
      "Not" if args.len() == 1 => Some(CompiledCondition::Not(Box::new(
        compile_condition(&args[0], var)?,
      ))),
      "Less" | "LessEqual" | "Greater" | "GreaterEqual" | "Equal"
      | "Unequal"
        if args.len() >= 2 =>
      {
        let op = match name.as_str() {
          "Less" => ComparisonOp::Less,
          "LessEqual" => ComparisonOp::LessEqual,
          "Greater" => ComparisonOp::Greater,
          "GreaterEqual" => ComparisonOp::GreaterEqual,
          "Equal" => ComparisonOp::Equal,
          _ => ComparisonOp::NotEqual,
        };
        let sides = args
          .iter()
          .map(|o| {
            crate::functions::polynomial_ast::solve::compile_numeric(o, &vars)
          })
          .collect::<Option<Vec<_>>>()?;
        Some(CompiledCondition::Compare(sides, vec![op; args.len() - 1]))
      }
      _ => None,
    },
    _ => None,
  }
}

/// Adaptive Simpson's quadrature
/// Tanh-sinh (double-exponential) quadrature over a finite interval.
///
/// Its nodes crowd exponentially toward the endpoints and its weights vanish
/// there, so an integrand that blows up at an endpoint — `1/Sqrt[x]` on
/// `{0, 1}`, `Sqrt[Tan[x]]` on `{0, Pi/2}` — integrates to near machine
/// precision without the endpoint itself ever being sampled. Adaptive Simpson
/// cannot manage that: it needs a value *at* the endpoint, and substituting one
/// from just inside makes that sample arbitrarily large, which is what used to
/// turn `Sqrt[Tan[x]]` on `{0, Pi/2}` into 121 instead of 2.22.
///
/// Nodes are placed by their distance from the endpoint rather than by their
/// absolute position, since `1 - tanh(s)` cancels to nothing in double
/// precision once `s` is more than about 19.
///
/// Returns `None` when successive levels never agree to `tol`, which is the
/// caller's cue to fall back to the adaptive rule — tanh-sinh converges slowly
/// for a strongly oscillatory integrand.
pub(crate) fn tanh_sinh(
  f: &dyn Fn(f64) -> Option<f64>,
  a: f64,
  b: f64,
  tol: f64,
  max_points: Option<u32>,
) -> Option<f64> {
  if !a.is_finite() || !b.is_finite() || a == b {
    return None;
  }
  let radius = 0.5 * (b - a);
  let half_pi = std::f64::consts::FRAC_PI_2;
  // Beyond this the node's distance from the endpoint underflows to zero, so
  // there is nothing left to sample.
  // A hard backstop; the node loop normally stops earlier, once a term no
  // longer moves the sum. A strong singularity such as `x^(-0.99)` needs the
  // far nodes, whose contribution decays only like `distance^0.01`.
  const T_MAX: f64 = 6.5;
  const MAX_LEVELS: u32 = 11;
  let evaluations = std::cell::Cell::new(0u32);
  // Draw the ceiling from the shared cross-call `NIntegrate` budget (see
  // [`NINTEGRATE_BUDGET`]) instead of a fixed 20,000, so a nested/iterated
  // call can't each claim a full allotment of their own. `ReturnUnspent`
  // gives back whatever this call didn't spend when it drops, covering
  // every `return` below (including the early ones) uniformly.
  let max_evaluations = nintegrate_budget_take(20_000) as u32;
  // `MaxPoints -> n` stops refining once `n` samples are spent and keeps the
  // best estimate so far (Wolfram does the same, with an `NIntegrate::maxp`
  // warning), trading accuracy for a bounded cost per dimension.
  let point_cap = max_points.unwrap_or(u32::MAX);
  struct ReturnUnspent<'a> {
    taken: u32,
    evaluations: &'a std::cell::Cell<u32>,
  }
  impl Drop for ReturnUnspent<'_> {
    fn drop(&mut self) {
      nintegrate_budget_return(u64::from(
        self.taken.saturating_sub(self.evaluations.get()),
      ));
    }
  }
  let _return_unspent = ReturnUnspent {
    taken: max_evaluations,
    evaluations: &evaluations,
  };

  // `w * f(x)` for the node at abscissa parameter `t`, on the `b` side when
  // `toward_b` and on the `a` side otherwise. A node whose distance or weight
  // has underflowed, or where the integrand is not finite, contributes nothing.
  let term = |t: f64, toward_b: bool| -> f64 {
    let s = half_pi * t.sinh();
    if !s.is_finite() {
      return 0.0;
    }
    let decay = (-2.0 * s).exp();
    // `1 - tanh(s)`, and `1 / cosh(s)^2`, both without cancellation.
    let distance = 2.0 * decay / (1.0 + decay);
    let weight =
      half_pi * t.cosh() * 4.0 * decay / ((1.0 + decay) * (1.0 + decay));
    if distance == 0.0 || !distance.is_finite() || !weight.is_finite() {
      return 0.0;
    }
    let x = if toward_b {
      b - radius * distance
    } else {
      a + radius * distance
    };
    evaluations.set(evaluations.get() + 1);
    match f(x) {
      Some(v) if v.is_finite() => weight * v,
      _ => 0.0,
    }
  };

  // Level 0 samples the integer multiples of h = 1; each further level halves h
  // and adds the odd multiples, so every earlier node stays in the sum. The
  // running total is compensated: a few hundred weighted terms otherwise cost
  // the last bit of a smooth integrand's answer.
  let mut h = 1.0f64;
  let mut sum = term(0.0, true);
  let mut compensation = 0.0f64;
  let add = |sum: &mut f64, compensation: &mut f64, value: f64| {
    let t = *sum + value;
    *compensation += if sum.abs() >= value.abs() {
      (*sum - t) + value
    } else {
      (value - t) + *sum
    };
    *sum = t;
  };
  let mut previous: Option<f64> = None;
  for level in 0..=MAX_LEVELS {
    let step = if level == 0 { 1.0 } else { 2.0 };
    let mut k = 1.0;
    while k * h <= T_MAX {
      let added = term(k * h, true) + term(k * h, false);
      add(&mut sum, &mut compensation, added);
      k += step;
      // Once the outermost nodes stop moving the sum there is no tail left.
      if added.abs() <= f64::EPSILON * sum.abs() && k * h > 3.0 {
        break;
      }
    }
    let estimate = radius * h * (sum + compensation);
    if !estimate.is_finite() {
      return None;
    }
    if let Some(prev) = previous
      && (estimate - prev).abs() <= tol * estimate.abs().max(1.0)
    {
      return Some(estimate);
    }
    if evaluations.get() > max_evaluations {
      return None;
    }
    if evaluations.get() >= point_cap {
      return Some(estimate);
    }
    previous = Some(estimate);
    h *= 0.5;
  }
  None
}

/// Embedded Gauss--Kronrod (5,11) rule on [0,1], with the difference
/// between the Kronrod and Gauss weights as its error estimator.
const GK11_NODES: [f64; 11] = [
  0.007957319952578768,
  0.046910077030668004,
  0.122_916_636_714_575_4,
  0.23076534494715845,
  0.3601847934191084,
  0.5,
  0.6398152065808916,
  0.7692346550528415,
  0.8770833632854246,
  0.953089922969332,
  0.9920426800474212,
];
const GK11_WEIGHTS: [f64; 11] = [
  0.021291018375540916,
  0.057_616_658_311_236_7,
  0.09340039827824633,
  0.120_520_169_614_323_8,
  0.13642490095627946,
  0.1414937089287456,
  0.13642490095627946,
  0.120_520_169_614_323_8,
  0.09340039827824633,
  0.057_616_658_311_236_7,
  0.021291018375540916,
];
const GK11_ERROR: [f64; 11] = [
  0.021291018375540916,
  -0.0608467842168579,
  0.09340039827824633,
  -0.11879416563535941,
  0.13642490095627946,
  -0.14295073551569884,
  0.13642490095627946,
  -0.11879416563535941,
  0.09340039827824633,
  -0.0608467842168579,
  0.021291018375540916,
];

#[derive(Clone, Copy)]
struct QuadraturePanel {
  a: f64,
  b: f64,
  value: f64,
  error: f64,
  depth: u32,
}
fn gk11_panel(
  f: &impl Fn(f64) -> Option<f64>,
  a: f64,
  b: f64,
  depth: u32,
) -> Option<QuadraturePanel> {
  let mut values = [0.0; 11];
  let mut error = 0.0;
  for k in 0..11 {
    let v = f(a + (b - a) * GK11_NODES[k])?;
    if !v.is_finite() {
      return None;
    }
    values[k] = v;
    error += v * GK11_ERROR[k];
  }
  let mut value = values[5] * GK11_WEIGHTS[5];
  let mut correction = 0.0;
  for k in 0..5 {
    let term = (values[k] + values[10 - k]) * GK11_WEIGHTS[k];
    let next = value + term;
    correction += if value.abs() >= term.abs() {
      (value - next) + term
    } else {
      (term - next) + value
    };
    value = next;
  }
  Some(QuadraturePanel {
    a,
    b,
    value: (value + correction) * (b - a),
    error: (error * (b - a)).abs(),
    depth,
  })
}

/// What a global adaptive quadrature ended with: its estimate, the summed
/// error estimate of its panels, and whether that error met the tolerance.
/// When it did not (the evaluation budget ran out first), `worst` is the
/// middle of the panel with the largest error and `depth` the deepest
/// bisection reached — what `NIntegrate::ncvb` reports.
#[derive(Clone, Copy, Debug)]
struct GkOutcome {
  value: f64,
  error: f64,
  converged: bool,
  worst: f64,
  depth: u32,
}

impl GkOutcome {
  fn of(panels: &[QuadraturePanel], converged: bool) -> Self {
    let worst = panels
      .iter()
      .max_by(|a, b| a.error.total_cmp(&b.error))
      .map_or(f64::NAN, |p| f64::midpoint(p.a, p.b));
    GkOutcome {
      value: panels.iter().map(|p| p.value).sum(),
      error: panels.iter().map(|p| p.error).sum(),
      converged,
      worst,
      depth: panels.iter().map(|p| p.depth).max().unwrap_or(0),
    }
  }
}

/// Refine the interval with the largest error first, evaluating both
/// children before choosing the next interval. This avoids concentrating
/// evaluations at the endpoints of already-converged smooth intervals.
fn adaptive_gk11(
  f: &impl Fn(f64) -> Option<f64>,
  offset: &impl Fn(f64, f64) -> Option<f64>,
  mut panels: Vec<QuadraturePanel>,
  singular: &impl Fn(f64) -> bool,
  tol: f64,
  max_depth: u32,
  max_points: Option<u32>,
) -> Option<GkOutcome> {
  struct Budget {
    taken: u32,
    used: std::cell::Cell<u32>,
  }
  impl Drop for Budget {
    fn drop(&mut self) {
      nintegrate_budget_return(u64::from(
        self.taken.saturating_sub(self.used.get()),
      ));
    }
  }
  let budget = Budget {
    taken: nintegrate_budget_take(100_000) as u32,
    used: std::cell::Cell::new(panels.len() as u32 * 11),
  };
  let cap = max_points.unwrap_or(u32::MAX).min(budget.taken);
  // Each panel choice asks about the ends of every panel at the depth
  // limit; the answer for a point never changes, and computing it may run
  // the evaluator.
  let known: std::cell::RefCell<std::collections::HashMap<u64, bool>> =
    std::cell::RefCell::default();
  let singular = |x: f64| -> bool {
    if let Some(&answer) = known.borrow().get(&x.to_bits()) {
      return answer;
    }
    let answer = singular(x);
    known.borrow_mut().insert(x.to_bits(), answer);
    answer
  };
  let counted = |x: f64| {
    budget.used.set(budget.used.get() + 1);
    f(x)
  };
  let counted_offset = |endpoint: f64, distance: f64| {
    budget.used.set(budget.used.get() + 1);
    offset(endpoint, distance)
  };
  loop {
    let value: f64 = panels.iter().map(|p| p.value).sum();
    let error: f64 = panels.iter().map(|p| p.error).sum();
    if error <= tol * (1.0 + value.abs()) {
      return Some(GkOutcome::of(&panels, true));
    }
    if budget.used.get() + 22 > cap {
      return Some(GkOutcome::of(&panels, false));
    }
    let i = panels
      .iter()
      .enumerate()
      .filter(|(_, p)| {
        p.error > 0.0
          && (p.depth < max_depth
            || p.depth == max_depth
              && max_depth >= 4
              && (singular(p.a) || singular(p.b)))
      })
      .max_by(|(_, a), (_, b)| {
        // Equal-error panels retain insertion priority. Roundoff in the
        // weighted sums must not reorder symmetric regions.
        if (a.error - b.error).abs() <= 1e-12 * a.error.max(b.error) {
          std::cmp::Ordering::Equal
        } else {
          a.error.total_cmp(&b.error)
        }
      })?
      .0;
    let mut p = panels.remove(i);
    if p.depth >= 4 && (singular(p.a) || singular(p.b)) {
      let (result, evaluations) = singularity_de(
        &counted,
        &counted_offset,
        p.a,
        p.b,
        tol,
        cap.saturating_sub(budget.used.get()),
      )?;
      p.value = result;
      p.error = 0.0;
      panels.push(p);
      if evaluations == 0 || budget.used.get() >= cap {
        let error: f64 = panels.iter().map(|p| p.error).sum();
        let value: f64 = panels.iter().map(|p| p.value).sum();
        return Some(GkOutcome::of(
          &panels,
          error <= tol * (1.0 + value.abs()),
        ));
      }
      continue;
    }
    let mid = f64::midpoint(p.a, p.b);
    if mid == p.a || mid == p.b {
      return None;
    }
    panels.push(gk11_panel(&counted, p.a, mid, p.depth + 1)?);
    panels.push(gk11_panel(&counted, mid, p.b, p.depth + 1)?);
  }
}

/// Double-exponential singularity handler. Each side truncates its tail
/// independently; nested half-step rules reuse all previous evaluations.
fn singularity_de(
  f: &impl Fn(f64) -> Option<f64>,
  offset: &impl Fn(f64, f64) -> Option<f64>,
  a: f64,
  b: f64,
  tol: f64,
  cap: u32,
) -> Option<(f64, u32)> {
  let radius = (b - a) / 2.0;
  let half_pi = std::f64::consts::FRAC_PI_2;
  let mut used = 0;
  let mut sum = half_pi * f(f64::midpoint(a, b))?;
  used += 1;
  let mut correction = 0.0;
  let mut previous: Option<f64> = None;
  let mut h = 0.5;
  for level in 0..12 {
    for toward_b in [true, false] {
      let mut k = 1;
      loop {
        let t = k as f64 * h;
        if t > 6.5 {
          break;
        }
        let decay = (-2.0 * half_pi * t.sinh()).exp();
        let distance = 2.0 * decay / (1.0 + decay);
        let weight = half_pi * t.cosh() * 4.0 * decay / (1.0 + decay).powi(2);
        if distance == 0.0 || weight == 0.0 {
          break;
        }
        if used >= cap {
          return Some((radius * h * (sum + correction), used));
        }
        let value = if toward_b {
          offset(b, -radius * distance)
        } else {
          offset(a, radius * distance)
        }?;
        let term = weight * value;
        if !term.is_finite() {
          return None;
        }
        used += 1;
        let next = sum + term;
        correction += if sum.abs() >= term.abs() {
          (sum - next) + term
        } else {
          (term - next) + sum
        };
        sum = next;
        if t > 2.0 && term.abs() <= f64::EPSILON * sum.abs() {
          break;
        }
        k += if level == 0 { 1 } else { 2 };
      }
    }
    let value = radius * h * (sum + correction);
    // Halving the DE mesh gives quadratic error decay once its tails vanish.
    if let Some(old) = previous
      && (value - old).powi(2) <= tol * value.abs().max(1.0).powi(2)
    {
      return Some((value, used));
    }
    previous = Some(value);
    h *= 0.5;
  }
  None
}

fn adaptive_simpson(
  f: &dyn Fn(f64) -> Option<f64>,
  a: f64,
  b: f64,
  tol: f64,
  max_depth: u32,
) -> Option<f64> {
  adaptive_simpson_checked(f, a, b, tol, max_depth).map(|o| o.value)
}

/// [`adaptive_simpson`], also reporting whether every leaf met its share of
/// the tolerance. A leaf cut off by the depth limit or the node budget adds
/// its Richardson error to the outcome's error and marks it unconverged.
fn adaptive_simpson_checked(
  f: &dyn Fn(f64) -> Option<f64>,
  a: f64,
  b: f64,
  tol: f64,
  max_depth: u32,
) -> Option<GkOutcome> {
  let fa = f(a)?;
  let fb = f(b)?;
  let m = f64::midpoint(a, b);
  let fm = f(m)?;
  let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
  // A binary refinement to depth `max_depth` can visit up to 2^max_depth nodes
  // — for an integrand that never meets the tolerance (e.g. the oscillatory
  // Sin[x]/x transformed onto a finite interval) this never terminates in
  // practice. Cap the total number of subdivision nodes so NIntegrate always
  // returns in bounded time, falling back to the current estimate. Convergent
  // integrands stop at `error.abs() < tol` long before this ceiling, so it only
  // bounds the divergent fallback; keep it small enough that even in a debug
  // build the fallback returns in ~1s (each node re-interprets the integrand
  // expression, which is slow unoptimized) rather than brushing the test
  // harness's per-test timeout under parallel CI load. Draw the ceiling from
  // the shared cross-call budget (see [`NINTEGRATE_BUDGET`]) rather than a
  // fresh 10,000 every time, so a nested/iterated NIntegrate can't multiply
  // this cap once per dimension; give back whatever this call didn't spend.
  let budget = std::cell::Cell::new(nintegrate_budget_take(10_000));
  let cut_off = std::cell::Cell::new(None::<(f64, f64)>);
  let result = adaptive_simpson_rec(
    f, a, b, tol, whole, fa, fm, fb, max_depth, &budget, &cut_off,
  );
  nintegrate_budget_return(budget.get());
  let value = result?;
  Some(match cut_off.get() {
    None => GkOutcome {
      value,
      error: 0.0,
      converged: true,
      worst: f64::NAN,
      depth: 0,
    },
    Some((error, worst)) => GkOutcome {
      value,
      error,
      converged: false,
      worst,
      depth: max_depth,
    },
  })
}

#[allow(clippy::too_many_arguments)]
fn adaptive_simpson_rec(
  f: &dyn Fn(f64) -> Option<f64>,
  a: f64,
  b: f64,
  tol: f64,
  whole: f64,
  fa: f64,
  fm: f64,
  fb: f64,
  depth: u32,
  budget: &std::cell::Cell<u64>,
  cut_off: &std::cell::Cell<Option<(f64, f64)>>,
) -> Option<f64> {
  let m = f64::midpoint(a, b);
  let m1 = f64::midpoint(a, m);
  let m2 = f64::midpoint(m, b);
  let fm1 = f(m1)?;
  let fm2 = f(m2)?;
  let h = b - a;
  let left = h / 12.0 * (fa + 4.0 * fm1 + fm);
  let right = h / 12.0 * (fm + 4.0 * fm2 + fb);
  let refined = left + right;
  let error = (refined - whole) / 15.0;

  // Stop refining at the depth limit, when converged, or when the global node
  // budget is exhausted (the latter bounds wall-clock for non-converging
  // integrands).
  if depth == 0 || error.abs() < tol || budget.get() == 0 {
    if error.abs() >= tol {
      // Cut off unconverged: accumulate the error, remembering where the
      // first such leaf sits.
      let (sum, worst) = match cut_off.get() {
        Some((sum, worst)) => (sum + error.abs(), worst),
        None => (error.abs(), m),
      };
      cut_off.set(Some((sum, worst)));
    }
    Some(refined + error)
  } else {
    budget.set(budget.get() - 1);
    let left_result = adaptive_simpson_rec(
      f,
      a,
      m,
      tol / 2.0,
      left,
      fa,
      fm1,
      fm,
      depth - 1,
      budget,
      cut_off,
    )?;
    let right_result = adaptive_simpson_rec(
      f,
      m,
      b,
      tol / 2.0,
      right,
      fm,
      fm2,
      fb,
      depth - 1,
      budget,
      cut_off,
    )?;
    Some(left_result + right_result)
  }
}

/// Orthogonal-curvilinear scale factors h_i for a named coordinate system, so
/// the gradient component along variable i is `(1/h_i) ∂f/∂x_i`. Returns None
/// for an unknown system or a mismatched variable count.
fn coord_scale_factors(cs: &str, vars: &[Expr]) -> Option<Vec<Expr>> {
  let one = || Expr::Integer(1);
  let sin = |e: &Expr| call1("Sin", e.clone());
  let times = |a: Expr, b: Expr| times(vec![a, b]);
  match cs {
    // h_i = 1 for every Cartesian axis.
    "Cartesian" => Some(vars.iter().map(|_| one()).collect()),
    // {r, θ}: h = {1, r}.
    "Polar" if vars.len() == 2 => Some(vec![one(), vars[0].clone()]),
    // {r, θ, z}: h = {1, r, 1}.
    "Cylindrical" if vars.len() == 3 => {
      Some(vec![one(), vars[0].clone(), one()])
    }
    // {r, θ, φ} (θ the polar angle): h = {1, r, r Sin[θ]}.
    "Spherical" if vars.len() == 3 => Some(vec![
      one(),
      vars[0].clone(),
      times(vars[0].clone(), sin(&vars[1])),
    ]),
    _ => None,
  }
}

/// Build a product expression, dropping trivial factors of 1.
fn cc_product(factors: Vec<Expr>) -> Expr {
  let kept: Vec<Expr> = factors
    .into_iter()
    .filter(|f| !matches!(f, Expr::Integer(1)))
    .collect();
  match kept.len() {
    0 => Expr::Integer(1),
    1 => kept.into_iter().next().unwrap(),
    _ => times(kept),
  }
}

/// Build `1/e` as `Power[e, -1]` (left as 1 when e is 1).
fn cc_reciprocal(e: Expr) -> Expr {
  if matches!(e, Expr::Integer(1)) {
    return Expr::Integer(1);
  }
  pow(e, Expr::Integer(-1))
}

/// Divergence in orthogonal curvilinear coordinates with scale factors h:
/// Div F = (1/J) Σ_i ∂/∂x_i( (J/h_i) F_i ),  J = Π h_i.
fn divergence_curvilinear(
  funcs: &[Expr],
  var_names: &[String],
  scales: &[Expr],
) -> Result<Expr, InterpreterError> {
  let jac = cc_product(scales.to_vec());
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let mut terms = Vec::with_capacity(funcs.len());
  for i in 0..funcs.len() {
    let coef = eval(&cc_product(vec![
      jac.clone(),
      cc_reciprocal(scales[i].clone()),
    ]))?;
    let inner = eval(&cc_product(vec![coef, funcs[i].clone()]))?;
    terms.push(differentiate_expr(&inner, &var_names[i])?);
  }
  let sum = plus(terms);
  eval(&cc_product(vec![sum, cc_reciprocal(jac)]))
}

/// Laplacian in orthogonal curvilinear coordinates with scale factors h:
/// Lap f = (1/J) Σ_i ∂/∂x_i( (J/h_i²) ∂f/∂x_i ),  J = Π h_i.
fn laplacian_curvilinear(
  f: &Expr,
  var_names: &[String],
  scales: &[Expr],
) -> Result<Expr, InterpreterError> {
  let jac = cc_product(scales.to_vec());
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let mut terms = Vec::with_capacity(var_names.len());
  for (i, var) in var_names.iter().enumerate() {
    let coef = eval(&cc_product(vec![
      jac.clone(),
      cc_reciprocal(scales[i].clone()),
      cc_reciprocal(scales[i].clone()),
    ]))?;
    let dfi = differentiate_expr(f, var)?;
    let inner = eval(&cc_product(vec![coef, dfi]))?;
    terms.push(differentiate_expr(&inner, var)?);
  }
  let sum = plus(terms);
  eval(&cc_product(vec![sum, cc_reciprocal(jac)]))
}

/// Curl in orthogonal curvilinear coordinates with scale factors h.
/// 2D ({F1, F2}) gives the scalar (1/(h1 h2))[∂(h2 F2)/∂x1 − ∂(h1 F1)/∂x2].
/// 3D gives the vector whose i-th component (with (i,j,k) cyclic) is
/// (1/(hj hk))[∂(hk Fk)/∂xj − ∂(hj Fj)/∂xk].
fn curl_curvilinear(
  field: &[Expr],
  var_names: &[String],
  scales: &[Expr],
) -> Result<Expr, InterpreterError> {
  let eval = crate::evaluator::evaluate_expr_to_expr;
  // (1/(h_a h_b)) [ ∂(h_b F_b)/∂x_a − ∂(h_a F_a)/∂x_b ]
  let component = |a: usize, b: usize| -> Result<Expr, InterpreterError> {
    let prefactor =
      cc_reciprocal(cc_product(vec![scales[a].clone(), scales[b].clone()]));
    let hb_fb = eval(&cc_product(vec![scales[b].clone(), field[b].clone()]))?;
    let d1 = differentiate_expr(&hb_fb, &var_names[a])?;
    let ha_fa = eval(&cc_product(vec![scales[a].clone(), field[a].clone()]))?;
    let d2 = differentiate_expr(&ha_fa, &var_names[b])?;
    let inner = plus(vec![d1, cc_product(vec![Expr::Integer(-1), d2])]);
    eval(&cc_product(vec![prefactor, inner]))
  };
  if field.len() == 2 {
    return component(0, 1);
  }
  // 3D: component i uses axes (j, k) = ((i+1)%3, (i+2)%3).
  let mut comps = Vec::with_capacity(3);
  for i in 0..3 {
    comps.push(component((i + 1) % 3, (i + 2) % 3)?);
  }
  Ok(Expr::List(comps.into()))
}

/// Extract the coordinate-system scale factors from a 3rd argument, or None if
/// it is not a recognized system string / matched variable list.
fn coord_scales_from_arg(cs_arg: &Expr, vars: &[Expr]) -> Option<Vec<Expr>> {
  let cs = match cs_arg {
    Expr::String(s) | Expr::Identifier(s) => s.as_str(),
    _ => return None,
  };
  coord_scale_factors(cs, vars)
}

/// Grad[f, {x1, x2, ...}] - Gradient of a scalar function.
/// Grad[f, {x1, ...}, "Coordinates"] uses orthogonal-curvilinear scale factors.
pub fn grad_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "Grad expects 2 or 3 arguments".into(),
    ));
  }
  let unevaluated = || Ok(unevaluated("Grad", args));
  let Expr::List(vars) = &args[1] else {
    return unevaluated();
  };

  // Scale factors: all 1 for the plain (Cartesian) form, or system-specific.
  let scales: Vec<Expr> = if args.len() == 3 {
    let cs = match &args[2] {
      Expr::String(s) | Expr::Identifier(s) => s.as_str(),
      _ => return unevaluated(),
    };
    match coord_scale_factors(cs, vars) {
      Some(h) => h,
      None => return unevaluated(),
    }
  } else {
    vars.iter().map(|_| Expr::Integer(1)).collect()
  };

  // All variables must be plain symbols.
  let mut var_names = Vec::with_capacity(vars.len());
  for var in vars {
    match var {
      Expr::Identifier(s) => var_names.push(s.clone()),
      _ => return unevaluated(),
    }
  }

  // Grad appends the derivative index as the LAST axis of the result, so for a
  // scalar field f the result is the gradient vector {∂f/∂x_j}, and for an
  // array field f the gradient vector is appended at each leaf — e.g. for a
  // vector field result[[i, j]] = ∂f_i/∂x_j. Recurse over the field structure
  // to handle arbitrary tensor rank.
  grad_field(&args[0], &var_names, &scales)
}

/// Build the gradient of `field` with respect to `var_names`, applying the
/// per-variable scale factors. The derivative axis becomes the innermost axis.
fn grad_field(
  field: &Expr,
  var_names: &[String],
  scales: &[Expr],
) -> Result<Expr, InterpreterError> {
  if let Expr::List(items) = field {
    let mut rows = Vec::with_capacity(items.len());
    for item in items {
      rows.push(grad_field(item, var_names, scales)?);
    }
    return Ok(Expr::List(rows.into()));
  }

  let mut components = Vec::with_capacity(var_names.len());
  for (var_name, h) in var_names.iter().zip(scales) {
    let deriv = differentiate_expr(field, var_name)?;
    // component = (1/h) ∂f/∂x; the scale factor is 1 for Cartesian axes.
    let comp = if matches!(h, Expr::Integer(1)) {
      deriv
    } else {
      times(vec![deriv, pow(h.clone(), Expr::Integer(-1))])
    };
    let evald = crate::evaluator::evaluate_expr_to_expr(&comp)?;
    components.push(evald);
  }
  Ok(Expr::List(components.into()))
}

/// Wronskian[{f1, ..., fn}, x] = determinant of matrix of derivatives
pub fn wronskian_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Wronskian expects exactly 2 arguments".into(),
    ));
  }
  let Expr::List(funcs) = &args[0] else {
    return Ok(unevaluated("Wronskian", args));
  };
  let Expr::Identifier(var_name) = &args[1] else {
    return Ok(unevaluated("Wronskian", args));
  };

  let n = funcs.len();
  if n == 0 {
    return Ok(Expr::Integer(1));
  }

  // Build matrix: M[i][j] = D^j[funcs[i], x]
  let mut matrix_rows = Vec::with_capacity(n);
  for f in funcs {
    let mut row = Vec::with_capacity(n);
    let mut current = crate::evaluator::evaluate_expr_to_expr(f)?;
    row.push(current.clone());
    for _j in 1..n {
      current = differentiate_expr(&current, var_name)?;
      current = crate::evaluator::evaluate_expr_to_expr(&current)?;
      row.push(current.clone());
    }
    matrix_rows.push(Expr::List(row.into()));
  }

  let matrix = Expr::List(matrix_rows.into());
  let det = crate::functions::linear_algebra_ast::det_ast(&[matrix])?;
  let result = crate::evaluator::evaluate_expr_to_expr(&det)?;
  // Apply trig identities (e.g. Sin[x]^2 + Cos[x]^2 → 1) to simplify the determinant
  let simplified =
    crate::functions::polynomial_ast::apply_trig_identities(&result);
  let simplified_str = expr_to_string(&simplified);
  let result_str = expr_to_string(&result);
  if simplified_str == result_str {
    Ok(result)
  } else {
    crate::evaluator::evaluate_expr_to_expr(&simplified)
  }
}

/// Div[{f1, f2, ...}, {x1, x2, ...}] = divergence = Sum[D[fi, xi]]
pub fn div_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "Div expects 2 or 3 arguments".into(),
    ));
  }
  let unevaluated = || Ok(unevaluated("Div", args));
  let Expr::List(funcs) = &args[0] else {
    return unevaluated();
  };
  let Expr::List(vars) = &args[1] else {
    return unevaluated();
  };

  // The 3-argument form uses orthogonal-curvilinear scale factors. It is
  // defined for a rank-1 vector field, so the outer length must match.
  if args.len() == 3 {
    if funcs.len() != vars.len() {
      return unevaluated();
    }
    let Some(scales) = coord_scales_from_arg(&args[2], vars) else {
      return unevaluated();
    };
    let mut var_names = Vec::with_capacity(vars.len());
    for var in vars {
      match var {
        Expr::Identifier(s) => var_names.push(s.clone()),
        _ => return unevaluated(),
      }
    }
    return divergence_curvilinear(funcs, &var_names, &scales);
  }

  // Div contracts the LAST index of the field with the derivative variables.
  // For a rank-1 vector field f this is the scalar Σ_j ∂f_j/∂x_j; for an
  // array field it recurses over the outer structure, so a rank-2 tensor T
  // gives the vector result[[i]] = Σ_j ∂T[[i, j]]/∂x_j.
  let mut var_names = Vec::with_capacity(vars.len());
  for var in vars {
    match var {
      Expr::Identifier(s) => var_names.push(s.clone()),
      _ => return unevaluated(),
    }
  }
  match divergence_field(&args[0], &var_names)? {
    Some(result) => Ok(result),
    None => unevaluated(),
  }
}

/// Divergence of an array `field` contracting its last index with `var_names`.
/// Returns `None` when the field shape does not match the variable count.
fn divergence_field(
  field: &Expr,
  var_names: &[String],
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::List(items) = field else {
    return Ok(None);
  };
  // Recurse into higher-rank fields: if elements are themselves lists, the last
  // index is deeper, so map the divergence over the outer structure.
  if items.iter().any(|e| matches!(e, Expr::List(_))) {
    if !items.iter().all(|e| matches!(e, Expr::List(_))) {
      return Ok(None);
    }
    let mut rows = Vec::with_capacity(items.len());
    for item in items {
      match divergence_field(item, var_names)? {
        Some(r) => rows.push(r),
        None => return Ok(None),
      }
    }
    return Ok(Some(Expr::List(rows.into())));
  }

  // Base case: a rank-1 vector field. Contract Σ_j ∂f_j/∂x_j.
  if items.len() != var_names.len() {
    return Ok(None);
  }
  let mut terms = Vec::with_capacity(items.len());
  for (f, var_name) in items.iter().zip(var_names.iter()) {
    let deriv = differentiate_expr(f, var_name)?;
    terms.push(crate::evaluator::evaluate_expr_to_expr(&deriv)?);
  }
  if terms.len() == 1 {
    return Ok(Some(terms.into_iter().next().unwrap()));
  }
  let sum = plus(terms);
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&sum)?))
}

/// Laplacian[f, {x1, x2, ...}] = Sum of second partial derivatives
pub fn laplacian_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "Laplacian expects 2 or 3 arguments".into(),
    ));
  }
  let unevaluated = || Ok(unevaluated("Laplacian", args));
  let Expr::List(vars) = &args[1] else {
    return unevaluated();
  };

  // The 3-argument form uses orthogonal-curvilinear scale factors.
  if args.len() == 3 {
    let Some(scales) = coord_scales_from_arg(&args[2], vars) else {
      return unevaluated();
    };
    let mut var_names = Vec::with_capacity(vars.len());
    for var in vars {
      match var {
        Expr::Identifier(s) => var_names.push(s.clone()),
        _ => return unevaluated(),
      }
    }
    return laplacian_curvilinear(&args[0], &var_names, &scales);
  }

  let mut terms = Vec::with_capacity(vars.len());
  for var in vars {
    let Expr::Identifier(var_name) = var else {
      return unevaluated();
    };
    // Second derivative: D[D[f, x], x]
    let first = differentiate_expr(&args[0], var_name)?;
    let second = differentiate_expr(&first, var_name)?;
    let evald = crate::evaluator::evaluate_expr_to_expr(&second)?;
    terms.push(evald);
  }

  // Sum all terms
  if terms.len() == 1 {
    return Ok(terms.into_iter().next().unwrap());
  }
  let sum = plus(terms);
  crate::evaluator::evaluate_expr_to_expr(&sum)
}

/// Curl[{f1, f2}, {x1, x2}] - 2D curl (scalar)
/// Curl[{f1, f2, f3}, {x1, x2, x3}] - 3D curl (vector)
/// Rank (nesting depth) and dimensions of a rectangular array expression.
/// A non-list is rank 0 with no dimensions; dimensions are taken from the
/// first element at each level.
fn tensor_shape(expr: &Expr) -> (usize, Vec<usize>) {
  match expr {
    Expr::List(items) if !items.is_empty() => {
      let (sub_rank, sub_dims) = tensor_shape(&items[0]);
      let mut dims = Vec::with_capacity(sub_dims.len() + 1);
      dims.push(items.len());
      dims.extend(sub_dims);
      (sub_rank + 1, dims)
    }
    Expr::List(_) => (1, vec![0]),
    _ => (0, Vec::new()),
  }
}

/// All permutations of `0..n`, in lexicographic order.
fn permutations_of(n: usize) -> Vec<Vec<usize>> {
  fn go(prefix: &mut Vec<usize>, used: &mut [bool], out: &mut Vec<Vec<usize>>) {
    if prefix.len() == used.len() {
      out.push(prefix.clone());
      return;
    }
    for i in 0..used.len() {
      if !used[i] {
        used[i] = true;
        prefix.push(i);
        go(prefix, used, out);
        prefix.pop();
        used[i] = false;
      }
    }
  }
  let mut out = Vec::new();
  go(&mut Vec::new(), &mut vec![false; n], &mut out);
  out
}

/// The sign (±1) of a permutation of `0..n`.
fn permutation_sign(perm: &[usize]) -> i128 {
  let inversions = (0..perm.len())
    .flat_map(|i| (i + 1..perm.len()).map(move |j| (i, j)))
    .filter(|&(i, j)| perm[i] > perm[j])
    .count();
  if inversions % 2 == 0 { 1 } else { -1 }
}

pub fn curl_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "Curl expects 2 or 3 arguments".into(),
    ));
  }
  let Expr::List(vars) = &args[1] else {
    return Ok(unevaluated("Curl", args));
  };

  // The 3-argument form uses orthogonal-curvilinear scale factors and requires
  // a vector field of 2 (scalar result) or 3 (vector result) components.
  if args.len() == 3 {
    let unevaluated = || Ok(unevaluated("Curl", args));
    let Expr::List(field) = &args[0] else {
      return unevaluated();
    };
    if field.len() != vars.len() || !(field.len() == 2 || field.len() == 3) {
      return unevaluated();
    }
    let Some(scales) = coord_scales_from_arg(&args[2], vars) else {
      return unevaluated();
    };
    let mut var_names = Vec::with_capacity(vars.len());
    for v in vars {
      match v {
        Expr::Identifier(s) => var_names.push(s.clone()),
        _ => return unevaluated(),
      }
    }
    return curl_curvilinear(field, &var_names, &scales);
  }
  // Curl[s, {x, y}] for a scalar s: the 2D scalar curl equals
  // {-D[s, y], D[s, x]} (the perpendicular gradient). Matches Wolfram.
  if !matches!(&args[0], Expr::List(_)) && vars.len() == 2 {
    let Expr::Identifier(var1) = &vars[0] else {
      return Ok(unevaluated("Curl", args));
    };
    let Expr::Identifier(var2) = &vars[1] else {
      return Ok(unevaluated("Curl", args));
    };
    let dsdy = differentiate_expr(&args[0], var2)?;
    let dsdx = differentiate_expr(&args[0], var1)?;
    let neg_dsdy = crate::evaluator::evaluate_expr_to_expr(&times2(
      Expr::Integer(-1),
      dsdy,
    ))?;
    return Ok(Expr::List(vec![neg_dsdy, dsdx].into()));
  }
  let Expr::List(field) = &args[0] else {
    return Ok(unevaluated("Curl", args));
  };

  // Validate the field's rank and dimensions against the space dimension n,
  // matching wolframscript. The computed branches below assume a rank-1 vector
  // field of matching length; other shapes either have no curl (error message)
  // or use the antisymmetric-tensor form that Woxi does not yet compute (left
  // unevaluated).
  let n = vars.len();
  let (rank, dims) = tensor_shape(&args[0]);
  let unevaluated = || unevaluated("Curl", args);
  let field_str = expr_to_string(&args[0]);
  if rank == 1 {
    if dims[0] != n {
      crate::emit_message(&format!(
        "Curl::ndimv: There is no {}-dimensional curl for the {}-dimensional vector {}.",
        n, dims[0], field_str
      ));
      return Ok(unevaluated());
    }
    // dims[0] == n: a 2- or 3-vector is computed below; higher-dimensional
    // vectors give an antisymmetric tensor that is left unevaluated.
  } else {
    // rank >= 2
    if dims.iter().any(|&d| d != n) {
      let dims_list =
        Expr::List(dims.iter().map(|&d| Expr::Integer(d as i128)).collect());
      crate::emit_message(&format!(
        "Curl::ndimt: {} has dimensions {} and is therefore not a tensor in {}-dimensional space.",
        field_str,
        expr_to_string(&dims_list),
        n
      ));
      return Ok(unevaluated());
    }
    if rank >= n {
      crate::emit_message(&format!(
        "Curl::hrank: Tensor expression {field_str} does not have a curl because its rank, {rank}, is greater than or equal to the dimension {n}."
      ));
      return Ok(unevaluated());
    }
    // rank = n - 1: the curl is the scalar
    // (1/rank!) Σ ε[j, i1, …, ik] D[f[[i1, …, ik]], x_j] over all
    // permutations (j, i1, …, ik) of 1..n.
    if rank + 1 == n {
      let mut var_names = Vec::with_capacity(n);
      for v in vars {
        match v {
          Expr::Identifier(s) => var_names.push(s.clone()),
          _ => return Ok(unevaluated()),
        }
      }
      let mut terms = Vec::new();
      for perm in permutations_of(n) {
        let sign = permutation_sign(&perm);
        let mut component = &args[0];
        for &i in &perm[1..] {
          let Expr::List(items) = component else {
            return Ok(unevaluated());
          };
          component = &items[i];
        }
        let d = differentiate_expr(component, &var_names[perm[0]])?;
        terms.push(times2(Expr::Integer(sign), d));
      }
      let factorial: i128 = (1..=rank as i128).product();
      let sum = crate::evaluator::evaluate_expr_to_expr(&call("Plus", terms))?;
      return crate::evaluator::evaluate_expr_to_expr(&times2(
        call("Rational", vec![Expr::Integer(1), Expr::Integer(factorial)]),
        sum,
      ));
    }
    // rank < n - 1 with matching dimensions: an antisymmetric tensor result
    // (a SymmetrizedArray in wolframscript) that Woxi does not yet compute;
    // leave unevaluated rather than return a wrong value.
    return Ok(unevaluated());
  }

  if field.len() == 2 && vars.len() == 2 {
    // 2D curl: dF2/dx1 - dF1/dx2
    let Expr::Identifier(var1) = &vars[0] else {
      return Ok(unevaluated());
    };
    let Expr::Identifier(var2) = &vars[1] else {
      return Ok(unevaluated());
    };
    let df2_dx1 = differentiate_expr(&field[1], var1)?;
    let df1_dx2 = differentiate_expr(&field[0], var2)?;
    let result = minus2(df2_dx1, df1_dx2);
    crate::evaluator::evaluate_expr_to_expr(&result)
  } else if field.len() == 3 && vars.len() == 3 {
    // 3D curl: {dF3/dx2 - dF2/dx3, dF1/dx3 - dF3/dx1, dF2/dx1 - dF1/dx2}
    // Anything but symbols leaves the curl unevaluated.
    let Some(var_names) = vars
      .iter()
      .map(|v| match v {
        Expr::Identifier(s) => Some(s.as_str()),
        _ => None,
      })
      .collect::<Option<Vec<_>>>()
    else {
      return Ok(unevaluated());
    };

    let mut components = Vec::new();
    // Curl component i = dF_{(i+2)%3}/dx_{(i+1)%3} - dF_{(i+1)%3}/dx_{(i+2)%3}
    for i in 0..3 {
      let j = (i + 1) % 3;
      let k = (i + 2) % 3;
      let d1 = differentiate_expr(&field[k], var_names[j])?;
      let d2 = differentiate_expr(&field[j], var_names[k])?;
      let comp = minus2(d1, d2);
      components.push(crate::evaluator::evaluate_expr_to_expr(&comp)?);
    }
    Ok(Expr::List(components.into()))
  } else {
    Ok(unevaluated())
  }
}

/// `Dt[expr, x]` — total derivative, plus the higher-order and
/// multi-variable spellings `Dt[expr, {x, n}]` and `Dt[expr, x1, x2, …]`.
pub fn dt_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "Dt expects at least 2 arguments".into(),
    ));
  }

  // Dt[expr, …, Constants -> {c1, …}]: the ci have zero total derivative,
  // and every total derivative left over keeps the option.
  if let Some((Expr::Identifier(opt), consts, _)) =
    crate::functions::expr_form::rule_parts(&args[args.len() - 1])
    && opt == "Constants"
  {
    return dt_with_constants(args, consts);
  }

  // Dt threads over an equation: Dt[a == b, x] is Dt[a, x] == Dt[b, x].
  if let Expr::Comparison {
    operands,
    operators,
  } = &args[0]
    && operators
      .iter()
      .all(|op| matches!(op, crate::syntax::ComparisonOp::Equal))
  {
    let operands = operands
      .iter()
      .map(|o| {
        let mut sides = vec![o.clone()];
        sides.extend_from_slice(&args[1..]);
        dt_ast(&sides)
      })
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
      operands,
      operators: operators.clone(),
    });
  }

  // Dt[expr, x1, x2, …] — differentiate against each spec in turn.
  if args.len() > 2 {
    let inner = dt_ast(&[args[0].clone(), args[1].clone()])?;
    let mut rest = vec![inner];
    rest.extend_from_slice(&args[2..]);
    return dt_ast(&rest);
  }

  // Dt[expr, {x, n}] — the n-fold total derivative with respect to `x`.
  // Only a symbol with a non-negative integer order can be carried out;
  // anything else (a symbolic order, as in `Dt[E^-x^2, {x, n}]`) stays
  // unevaluated, exactly like wolframscript.
  if let Expr::List(items) = &args[1] {
    if items.len() == 2
      && let Expr::Identifier(var) = &items[0]
      && let Expr::Integer(order) = &items[1]
      && *order >= 0
    {
      let mut result = args[0].clone();
      for _ in 0..*order {
        result = simplify(total_differentiate(&result, var)?);
      }
      return Ok(result);
    }
    return Ok(unevaluated("Dt", args));
  }

  let var = match &args[1] {
    Expr::Identifier(s) => s.clone(),
    // A non-symbol differentiation variable has no total derivative rule;
    // hold the expression rather than erroring out.
    _ => return Ok(unevaluated("Dt", args)),
  };
  let result = total_differentiate(&args[0], &var)?;
  Ok(simplify(result))
}

/// `Dt[expr, spec…, Constants -> consts]` (and the total differential
/// `Dt[expr, Constants -> consts]`).
fn dt_with_constants(
  args: &[Expr],
  consts: &Expr,
) -> Result<Expr, InterpreterError> {
  let option = args[args.len() - 1].clone();
  let constants: Vec<String> = match consts {
    Expr::List(items) => {
      let mut names = Vec::with_capacity(items.len());
      for item in items {
        match item {
          Expr::Identifier(n) => names.push(n.clone()),
          _ => return Ok(unevaluated("Dt", args)),
        }
      }
      names
    }
    Expr::Identifier(n) => vec![n.clone()],
    _ => return Ok(unevaluated("Dt", args)),
  };
  let plain = &args[..args.len() - 1];
  if plain.is_empty() {
    return Ok(unevaluated("Dt", args));
  }
  let derivative = if plain.len() == 1 {
    dt_total_differential_ast(plain)?
  } else {
    dt_ast(plain)?
  };

  // A held Dt[c, …] of a declared constant vanishes.
  fn drop_constants(e: &Expr, constants: &[String]) -> Expr {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Dt"
          && matches!(&args[0], Expr::Identifier(n) if constants.contains(n)) =>
      {
        Expr::Integer(0)
      }
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(|a| drop_constants(a, constants)).collect(),
      },
      Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
        op: *op,
        left: Box::new(drop_constants(left, constants)),
        right: Box::new(drop_constants(right, constants)),
      },
      Expr::UnaryOp { op, operand } => Expr::UnaryOp {
        op: *op,
        operand: Box::new(drop_constants(operand, constants)),
      },
      Expr::List(items) => {
        Expr::List(items.iter().map(|a| drop_constants(a, constants)).collect())
      }
      _ => e.clone(),
    }
  }
  // The remaining held total derivatives carry the option along.
  fn add_option(e: &Expr, option: &Expr) -> Expr {
    match e {
      Expr::FunctionCall { name, args } if name == "Dt" => {
        let mut new_args: Vec<Expr> = args.to_vec();
        new_args.push(option.clone());
        Expr::FunctionCall {
          name: name.clone(),
          args: new_args.into(),
        }
      }
      Expr::FunctionCall { name, args } => Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(|a| add_option(a, option)).collect(),
      },
      Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
        op: *op,
        left: Box::new(add_option(left, option)),
        right: Box::new(add_option(right, option)),
      },
      Expr::UnaryOp { op, operand } => Expr::UnaryOp {
        op: *op,
        operand: Box::new(add_option(operand, option)),
      },
      Expr::List(items) => {
        Expr::List(items.iter().map(|a| add_option(a, option)).collect())
      }
      _ => e.clone(),
    }
  }
  let reduced = crate::evaluator::evaluate_expr_to_expr(&drop_constants(
    &derivative,
    &constants,
  ))?;
  Ok(add_option(&reduced, &option))
}

/// Rebuild a held `Dt[expr, spec…]` with its differentiation variables in
/// wolframscript's canonical shape: sorted by name, repeats folded into the
/// `{x, n}` order spec. `Dt[y, x, w, x]` prints as `Dt[y, w, {x, 2}]`.
///
/// Anything that is not a plain symbol or a `{symbol, integer}` spec (a
/// symbolic order, say) is left exactly where it is — the canonical order is
/// only known for the specs Woxi can read.
fn canonical_dt(args: &[Expr]) -> Expr {
  let mut specs: Vec<(String, i128)> = Vec::with_capacity(args.len() - 1);
  for spec in &args[1..] {
    match spec {
      Expr::Identifier(v) => specs.push((v.clone(), 1)),
      Expr::List(items)
        if items.len() == 2
          && matches!(&items[0], Expr::Identifier(_))
          && matches!(&items[1], Expr::Integer(n) if *n >= 1) =>
      {
        let Expr::Identifier(v) = &items[0] else {
          unreachable!()
        };
        let Expr::Integer(n) = &items[1] else {
          unreachable!()
        };
        specs.push((v.clone(), *n));
      }
      _ => return unevaluated("Dt", args),
    }
  }

  specs.sort_by(|a, b| a.0.cmp(&b.0));
  let mut merged: Vec<(String, i128)> = Vec::with_capacity(specs.len());
  for (var, order) in specs {
    match merged.last_mut() {
      Some(last) if last.0 == var => last.1 += order,
      _ => merged.push((var, order)),
    }
  }

  let mut new_args = Vec::with_capacity(merged.len() + 1);
  new_args.push(args[0].clone());
  for (var, order) in merged {
    new_args.push(if order == 1 {
      Expr::Identifier(var)
    } else {
      Expr::List(vec![Expr::Identifier(var), Expr::Integer(order)].into())
    });
  }
  unevaluated("Dt", &new_args)
}

/// Check if an expression is a true constant (number or named constant).
/// Unlike is_constant_wrt, this does NOT consider other variables as constant.
fn is_true_constant(expr: &Expr) -> bool {
  matches!(expr, Expr::Integer(_) | Expr::Real(_) | Expr::Constant(_))
}

/// Named symbols whose total differential is 0 (they carry the Constant
/// attribute), so they are not treated as Dt variables.
const DT_CONSTANT_SYMBOLS: &[&str] = &[
  "Pi",
  "E",
  "Degree",
  "EulerGamma",
  "GoldenRatio",
  "GoldenAngle",
  "Catalan",
  "Khinchin",
  "Glaisher",
  "I",
  "Infinity",
  "ComplexInfinity",
  "Indeterminate",
  "True",
  "False",
];

/// Collect the free atomic symbols of `expr` (the Dt variables), skipping
/// numeric/named constants and function heads. `Sin[x]` contributes `x`, not
/// `Sin`; `a x^2 + Sin[y]` contributes `a`, `x`, `y`.
fn collect_dt_symbols(expr: &Expr, out: &mut Vec<String>) {
  match expr {
    Expr::Identifier(n)
      if !DT_CONSTANT_SYMBOLS.contains(&n.as_str()) && !out.contains(n) =>
    {
      out.push(n.clone());
    }
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_dt_symbols(a, out);
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      collect_dt_symbols(left, out);
      collect_dt_symbols(right, out);
    }
    Expr::UnaryOp { operand, .. } => collect_dt_symbols(operand, out),
    Expr::List(items) => {
      for i in items {
        collect_dt_symbols(i, out);
      }
    }
    _ => {}
  }
}

/// Dt[expr] — total differential: the sum over each free variable v of
/// D[expr, v] * Dt[v] (matching wolframscript). A constant gives 0 and a bare
/// variable stays as the unevaluated Dt[v].
pub fn dt_total_differential_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let expr = &args[0];
  // Dt threads over an equation: Dt[a == b] is Dt[a] == Dt[b].
  if let Expr::Comparison {
    operands,
    operators,
  } = expr
    && operators
      .iter()
      .all(|op| matches!(op, crate::syntax::ComparisonOp::Equal))
  {
    let operands = operands
      .iter()
      .map(|o| dt_total_differential_ast(std::slice::from_ref(o)))
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
      operands,
      operators: operators.clone(),
    });
  }
  // Numeric/named constants: Dt = 0.
  if is_true_constant(expr) {
    return Ok(Expr::Integer(0));
  }
  let dt_of = |sym: &str| call1("Dt", id_expr(sym));
  // A bare variable is the base case: Dt[x] stays unevaluated (Dt[Pi] = 0).
  if let Expr::Identifier(n) = expr {
    if DT_CONSTANT_SYMBOLS.contains(&n.as_str()) {
      return Ok(Expr::Integer(0));
    }
    return Ok(dt_of(n));
  }
  let mut syms: Vec<String> = Vec::new();
  collect_dt_symbols(expr, &mut syms);
  if syms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  let mut sum: Option<Expr> = None;
  for v in &syms {
    let partial = differentiate(expr, v)?;
    if matches!(partial, Expr::Integer(0)) {
      continue;
    }
    let term = simplify(times2(partial, dt_of(v)));
    sum = Some(match sum {
      None => term,
      Some(acc) => plus2(acc, term),
    });
  }
  Ok(match sum {
    None => Expr::Integer(0),
    Some(s) => simplify(s),
  })
}

/// Total differentiation: like differentiate but treats all symbols as potentially
/// dependent on the differentiation variable (returns Dt[y, x] instead of 0).
fn total_differentiate(
  expr: &Expr,
  var: &str,
) -> Result<Expr, InterpreterError> {
  use BinaryOperator as B;

  match expr {
    // Constants
    Expr::Integer(_) | Expr::Real(_) | Expr::Constant(_) => {
      Ok(Expr::Integer(0))
    }

    // Variable
    Expr::Identifier(name) => {
      if name == var {
        Ok(Expr::Integer(1))
      } else {
        // Other variables may depend on var: return Dt[y, x]
        Ok(call("Dt", vec![expr.clone(), id_expr(var)]))
      }
    }

    // Binary operations
    Expr::BinaryOp { op, left, right } => match op {
      B::Plus => {
        let da = total_differentiate(left, var)?;
        let db = total_differentiate(right, var)?;
        Ok(simplify(plus2(da, db)))
      }
      B::Minus => {
        let da = total_differentiate(left, var)?;
        let db = total_differentiate(right, var)?;
        Ok(simplify(minus2(da, db)))
      }
      B::Times => {
        let da = total_differentiate(left, var)?;
        let db = total_differentiate(right, var)?;
        Ok(simplify(plus2(
          times2(da, *right.clone()),
          times2(*left.clone(), db),
        )))
      }
      B::Divide => {
        let da = total_differentiate(left, var)?;
        let db = total_differentiate(right, var)?;
        Ok(simplify(div2(
          minus2(times2(da, *right.clone()), times2(*left.clone(), db)),
          pow2(*right.clone(), Expr::Integer(2)),
        )))
      }
      B::Power => {
        if is_true_constant(right) || is_constant_wrt(right, var) {
          // f(x)^n: n * f(x)^(n-1) * Dt[f, x]
          let df = total_differentiate(left, var)?;
          Ok(simplify(times2(
            times2(
              *right.clone(),
              pow2(*left.clone(), plus2(Expr::Integer(-1), *right.clone())),
            ),
            df,
          )))
        } else if matches!(left.as_ref(), Expr::Constant(c) if c == "E") {
          // E^g: E^g * Dt[g, x]
          let dg = total_differentiate(right, var)?;
          Ok(simplify(times2(expr.clone(), dg)))
        } else {
          // General f^g: return unevaluated
          Ok(call("Dt", vec![expr.clone(), id_expr(var)]))
        }
      }
      _ => Ok(call("Dt", vec![expr.clone(), id_expr(var)])),
    },

    // Unary minus
    Expr::UnaryOp { op, operand } => {
      if matches!(op, UnaryOperator::Minus) {
        let d = total_differentiate(operand, var)?;
        Ok(neg1(d))
      } else {
        Ok(call("Dt", vec![expr.clone(), id_expr(var)]))
      }
    }

    // Known function calls - chain rule
    Expr::FunctionCall { name, args } => {
      match name.as_str() {
        // An already-held derivative gains one more variable rather than
        // nesting: Dt[Dt[y, x], x] is Dt[y, {x, 2}].
        "Dt" if args.len() >= 2 => {
          // A held total derivative is independent of the symbol it
          // differentiates, so Dt[Dt[y, x], y] is 0 (as is Dt[Dt[x, y], x]).
          if matches!(&args[0], Expr::Identifier(s) if s == var) {
            return Ok(Expr::Integer(0));
          }
          let mut new_args = args.to_vec();
          new_args.push(id_expr(var));
          Ok(canonical_dt(&new_args))
        }
        "Sin" if args.len() == 1 => {
          let df = total_differentiate(&args[0], var)?;
          Ok(simplify(times2(call_expr("Cos", args), df)))
        }
        "Cos" if args.len() == 1 => {
          let df = total_differentiate(&args[0], var)?;
          Ok(simplify(times2(neg1(call_expr("Sin", args)), df)))
        }
        "Tan" if args.len() == 1 => {
          let df = total_differentiate(&args[0], var)?;
          Ok(simplify(times2(
            pow2(call_expr("Sec", args), Expr::Integer(2)),
            df,
          )))
        }
        "Log" if args.len() == 1 => {
          let df = total_differentiate(&args[0], var)?;
          Ok(simplify(times2(
            pow2(args[0].clone(), Expr::Integer(-1)),
            df,
          )))
        }
        "Exp" if args.len() == 1 => {
          let df = total_differentiate(&args[0], var)?;
          Ok(simplify(times2(expr.clone(), df)))
        }
        "Sqrt" if args.len() == 1 => {
          // d/dx[sqrt(f)] = f'/(2*sqrt(f))
          let df = total_differentiate(&args[0], var)?;
          Ok(simplify(div2(df, times2(Expr::Integer(2), expr.clone()))))
        }
        "Plus" => {
          // Sum rule
          let mut terms = Vec::new();
          for arg in args {
            terms.push(total_differentiate(arg, var)?);
          }
          if terms.is_empty() {
            return Ok(Expr::Integer(0));
          }
          let mut result = terms.remove(0);
          for t in terms {
            result = plus2(result, t);
          }
          Ok(simplify(result))
        }
        "Times" if args.len() >= 2 => {
          // Product rule for n factors
          let mut sum_terms = Vec::new();
          for i in 0..args.len() {
            let di = total_differentiate(&args[i], var)?;
            let mut product = di;
            for (j, arg) in args.iter().enumerate() {
              if j != i {
                product = times2(product, arg.clone());
              }
            }
            sum_terms.push(product);
          }
          let mut result = sum_terms.remove(0);
          for t in sum_terms {
            result = plus2(result, t);
          }
          Ok(simplify(result))
        }
        _ => {
          // Unknown function: return unevaluated
          Ok(call("Dt", vec![expr.clone(), id_expr(var)]))
        }
      }
    }

    _ => Ok(call("Dt", vec![expr.clone(), id_expr(var)])),
  }
}

/// Asymptotic[f, x -> x0] returns the leading (lowest-order non-zero) term of
/// the series expansion of f at the finite point x0. Asymptotic[f, {x, x0, n}]
/// returns the series truncated at order n (Normal[Series[f, {x, x0, n}]]).
/// Infinite expansion points and other forms are left unevaluated.
pub fn asymptotic_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("Asymptotic", args));
  if args.len() != 2 {
    return unevaluated();
  }
  let f = &args[0];

  match &args[1] {
    // {x, x0, n} → Normal[Series[f, {x, x0, n}]].
    Expr::List(items)
      if items.len() == 3 && matches!(&items[0], Expr::Identifier(_)) =>
    {
      let series = crate::evaluator::evaluate_function_call_ast(
        "Series",
        &[f.clone(), args[1].clone()],
      )?;
      crate::evaluator::evaluate_function_call_ast("Normal", &[series])
    }
    // x -> x0 → leading term.
    Expr::Rule {
      pattern,
      replacement,
    } => {
      let var = match pattern.as_ref() {
        Expr::Identifier(name) => name.clone(),
        _ => return unevaluated(),
      };
      let x0 = replacement.as_ref().clone();
      // Only finite expansion points are handled here.
      let is_infinite = matches!(&x0, Expr::Identifier(n) if n == "Infinity" || n == "ComplexInfinity")
        || matches!(&x0, Expr::UnaryOp { op: UnaryOperator::Minus, operand }
            if matches!(operand.as_ref(), Expr::Identifier(n) if n == "Infinity"));
      if is_infinite {
        return unevaluated();
      }
      // The leading term is a finite quantity even when the series of f at x0
      // transiently divides by zero (e.g. Sin[x]/x); discard the messages those
      // intermediate steps emit, the way wolframscript's Asymptotic does.
      let snapshot = crate::snapshot_warnings();
      let mut found: Option<Expr> = None;
      for &order in &[6i128, 16, 40] {
        let spec = Expr::List(
          vec![
            Expr::Identifier(var.clone()),
            x0.clone(),
            Expr::Integer(order),
          ]
          .into(),
        );
        let series = crate::evaluator::evaluate_function_call_ast(
          "Series",
          &[f.clone(), spec],
        )?;
        if let Some(term) = leading_series_term(&series, &var, &x0) {
          found = Some(term);
          break;
        }
        // A non-SeriesData, non-zero result (e.g. a constant) is the answer.
        if !matches!(&series, Expr::FunctionCall { name, .. } if name == "SeriesData")
          && !matches!(&series, Expr::Integer(0))
          && !matches!(&series, Expr::Real(z) if *z == 0.0)
        {
          found = Some(series);
          break;
        }
      }
      crate::restore_warnings(snapshot);
      match found {
        Some(term) => crate::evaluator::evaluate_expr_to_expr(&term),
        None => unevaluated(),
      }
    }
    _ => unevaluated(),
  }
}

/// Extract the leading (first non-zero) term `c*(x-x0)^order` from a SeriesData
/// expression (`c*x^-order` at `x0 = Infinity`). Returns None when every
/// stored coefficient is zero.
pub fn leading_series_term(
  series: &Expr,
  var: &str,
  x0: &Expr,
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = series else {
    return None;
  };
  if name != "SeriesData" || args.len() < 6 {
    return None;
  }
  // SeriesData[var, x0, {coeffs}, nmin, nmax, denom]
  let Expr::List(coeffs) = &args[2] else {
    return None;
  };
  let nmin = crate::functions::math_ast::expr_to_i128(&args[3])?;
  let denom = crate::functions::math_ast::expr_to_i128(&args[5])?;
  let is_zero = |e: &Expr| {
    matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(z) if *z == 0.0)
  };
  for (i, c) in coeffs.iter().enumerate() {
    if is_zero(c) {
      continue;
    }
    let order = nmin + i as i128;
    if order == 0 {
      return Some(c.clone());
    }
    let exp = if denom == 1 {
      Expr::Integer(order)
    } else {
      crate::functions::math_ast::make_rational(order, denom)
    };
    if matches!(x0, Expr::Identifier(n) if n == "Infinity") {
      let neg_exp = if denom == 1 {
        Expr::Integer(-order)
      } else {
        crate::functions::math_ast::make_rational(-order, denom)
      };
      return Some(times(vec![c.clone(), pow(id_expr(var), neg_exp)]));
    }
    let base = if matches!(x0, Expr::Integer(0)) {
      id_expr(var)
    } else {
      call("Subtract", vec![id_expr(var), x0.clone()])
    };
    let pow = pow(base, exp);
    return Some(times(vec![c.clone(), pow]));
  }
  None
}

/// AsymptoticSolve[eqn, x -> x0, n] — find asymptotic solutions of eqn near x = x0 to order n.
///
/// Uses Series expansion and iterative coefficient solving.
pub fn asymptotic_solve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Ok(unevaluated("AsymptoticSolve", args));
  }

  // Parse the equation: eqn can be f == 0 or just f (treated as f == 0)
  let f_expr = match &args[0] {
    Expr::Comparison {
      operands,
      operators,
    } if operators.len() == 1
      && operators[0] == ComparisonOp::Equal
      && operands.len() == 2 =>
    {
      // f == g becomes f - g
      if matches!(&operands[1], Expr::Integer(0)) {
        operands[0].clone()
      } else {
        plus2(
          operands[0].clone(),
          times2(Expr::Integer(-1), operands[1].clone()),
        )
      }
    }
    // Also handle FunctionCall "Equal"
    Expr::FunctionCall {
      name,
      args: eq_args,
    } if name == "Equal" && eq_args.len() == 2 => {
      if matches!(&eq_args[1], Expr::Integer(0)) {
        eq_args[0].clone()
      } else {
        plus2(
          eq_args[0].clone(),
          times2(Expr::Integer(-1), eq_args[1].clone()),
        )
      }
    }
    other => other.clone(),
  };

  // Parse x -> x0
  let (var_name, x0) = match &args[1] {
    Expr::Rule {
      pattern,
      replacement,
    } => match pattern.as_ref() {
      Expr::Identifier(name) => (name.clone(), *replacement.clone()),
      _ => {
        return Ok(unevaluated("AsymptoticSolve", args));
      }
    },
    _ => {
      return Ok(unevaluated("AsymptoticSolve", args));
    }
  };

  // Parse order: must be a list {param, val, n} or a rule param -> val.
  // A plain integer is not valid (Wolfram returns unevaluated).
  let order = match &args[2] {
    Expr::List(items) if items.len() == 3 => match &items[2] {
      Expr::Integer(n) => *n,
      _ => {
        return Ok(unevaluated("AsymptoticSolve", args));
      }
    },
    Expr::Integer(n) => *n,
    _ => {
      return Ok(unevaluated("AsymptoticSolve", args));
    }
  };

  // When 3rd arg is a plain integer (not a list/rule with perturbation param),
  // Wolfram returns unevaluated.
  if matches!(&args[2], Expr::Integer(_)) {
    return Ok(unevaluated("AsymptoticSolve", args));
  }

  if order < 1 {
    return Ok(Expr::List(vec![].into()));
  }

  // Compute the series expansion of f around x0
  let series_result = series_ast(&[
    f_expr.clone(),
    Expr::List(
      vec![
        Expr::Identifier(var_name.clone()),
        x0.clone(),
        Expr::Integer(order),
      ]
      .into(),
    ),
  ])?;

  // Extract SeriesData coefficients
  let Some((coeffs, min_pow)) = extract_series_coefficients(&series_result)
  else {
    return Ok(unevaluated("AsymptoticSolve", args));
  };

  if coeffs.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }

  // Use the series to find solutions via InverseSeries approach:
  // f(x) = c0 + c1*(x-x0) + c2*(x-x0)^2 + ... = 0
  // If c0 == 0, x = x0 is already a solution. Look at the structure.
  // If c0 != 0, we need to solve for x-x0.

  // Use Newton-like iteration on the truncated polynomial
  // Build the polynomial: sum of c_k * t^(k + min_power) where t = x - x0
  // and solve this polynomial for t using Solve

  // Build the polynomial expression in a temporary variable
  let t_var = id_expr("AsymptoticSolve$t");

  let mut poly_terms: Vec<Expr> = Vec::new();
  for (i, coeff) in coeffs.iter().enumerate() {
    if matches!(coeff, Expr::Integer(0)) {
      continue;
    }
    let power = min_pow + i as i128;
    let term = if power == 0 {
      coeff.clone()
    } else if power == 1 {
      times2(coeff.clone(), t_var.clone())
    } else {
      times2(coeff.clone(), pow2(t_var.clone(), Expr::Integer(power)))
    };
    poly_terms.push(term);
  }

  if poly_terms.is_empty() {
    // f is identically zero to this order — any x works
    return Ok(Expr::List(
      vec![Expr::List(
        vec![rule_expr(Expr::Identifier(var_name), x0)].into(),
      )]
      .into(),
    ));
  }

  let poly_expr = if poly_terms.len() == 1 {
    poly_terms.pop().unwrap()
  } else {
    plus(poly_terms)
  };

  // Solve poly_expr == 0 for t
  use crate::evaluator::evaluate_expr_to_expr;

  let solve_expr = call(
    "Solve",
    vec![
      Expr::Comparison {
        operands: vec![poly_expr, Expr::Integer(0)],
        operators: vec![ComparisonOp::Equal],
      },
      id_expr("AsymptoticSolve$t"),
    ],
  );

  let solutions = evaluate_expr_to_expr(&solve_expr)?;

  // Convert solutions from t -> val to x -> x0 + val
  match &solutions {
    Expr::List(sol_list) => {
      let mut result = Vec::new();
      for sol in sol_list {
        if let Expr::List(rules) = sol {
          let mut new_rules = Vec::new();
          for rule in rules {
            if let Expr::Rule { replacement, .. } = rule {
              // x = x0 + t
              let x_val = if matches!(x0, Expr::Integer(0)) {
                *replacement.clone()
              } else {
                plus2(x0.clone(), *replacement.clone())
              };
              let simplified = evaluate_expr_to_expr(&x_val)?;
              new_rules.push(rule_expr(
                Expr::Identifier(var_name.clone()),
                simplified,
              ));
            }
          }
          if !new_rules.is_empty() {
            result.push(Expr::List(new_rules.into()));
          }
        }
      }
      Ok(Expr::List(result.into()))
    }
    _ => Ok(unevaluated("AsymptoticSolve", args)),
  }
}

/// Extract coefficients from a SeriesData expression.
/// Returns (coefficients, min_power).
fn extract_series_coefficients(expr: &Expr) -> Option<(Vec<Expr>, i128)> {
  match expr {
    Expr::FunctionCall { name, args } if name == "SeriesData" => {
      // SeriesData[var, x0, coeffs_list, nmin, nmax, den]
      if args.len() >= 4 {
        let coeffs = match &args[2] {
          Expr::List(items) => items.clone(),
          _ => return None,
        };
        let nmin = match &args[3] {
          Expr::Integer(n) => *n,
          _ => return None,
        };
        let den = if args.len() >= 6 {
          match &args[5] {
            Expr::Integer(d) => *d,
            _ => 1,
          }
        } else {
          1
        };
        // The actual power of the i-th coefficient is (nmin + i) / den
        // For simplicity, handle den == 1
        if den == 1 {
          Some((coeffs.to_vec(), nmin))
        } else {
          None
        }
      } else {
        None
      }
    }
    _ => None,
  }
}

/// DiscreteConvolve[f, g, n, m] — discrete convolution.
///
/// Computes Sum[f /. n -> k, g /. m -> (m - k), {k, -Infinity, Infinity}]
/// by building a Sum expression and evaluating it.
/// If `kernel` is `KroneckerDelta[n + d]` with the coefficient of `n` equal to
/// 1, return the constant offset `d` (which may itself be symbolic but must be
/// free of `n`). Returns None for any other kernel.
fn kronecker_delta_offset(kernel: &Expr, n_var: &str) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = kernel else {
    return None;
  };
  if name != "KroneckerDelta" || args.len() != 1 {
    return None;
  }
  let arg = &args[0];
  let at = |v: i128| -> Option<Expr> {
    crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_variable(arg, n_var, &Expr::Integer(v)),
    )
    .ok()
  };
  let d = at(0)?; // arg(0) = d
  let a1 = at(1)?; // arg(1) = 1 + d, so the coefficient of n is a1 - d
  let slope =
    crate::evaluator::evaluate_expr_to_expr(&plus2(a1, neg(d.clone()))).ok()?;
  if matches!(slope, Expr::Integer(1)) && is_constant_wrt(&d, n_var) {
    Some(d)
  } else {
    None
  }
}

/// True if `expr` applies an unrecognized (non-built-in) function head to an
/// argument that depends on `var` — e.g. an opaque `g[n]`. Used to keep
/// DiscreteConvolve's KroneckerDelta sifting from evaluating expressions that
/// wolframscript itself leaves symbolic.
fn discrete_convolve_has_opaque_fn(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      let head_opaque =
        crate::evaluator::get_builtin_function_info(name).is_none();
      if head_opaque && args.iter().any(|a| !is_constant_wrt(a, var)) {
        return true;
      }
      args.iter().any(|a| discrete_convolve_has_opaque_fn(a, var))
    }
    Expr::BinaryOp { left, right, .. } => {
      discrete_convolve_has_opaque_fn(left, var)
        || discrete_convolve_has_opaque_fn(right, var)
    }
    Expr::UnaryOp { operand, .. } => {
      discrete_convolve_has_opaque_fn(operand, var)
    }
    Expr::List(items) => items
      .iter()
      .any(|e| discrete_convolve_has_opaque_fn(e, var)),
    _ => false,
  }
}

pub fn discrete_convolve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 4 {
    return Ok(unevaluated("DiscreteConvolve", args));
  }

  let f_expr = &args[0];
  let g_expr = &args[1];
  let n_var = match &args[2] {
    Expr::Identifier(name) => name.clone(),
    _ => {
      return Ok(unevaluated("DiscreteConvolve", args));
    }
  };
  let m_var = match &args[3] {
    Expr::Identifier(name) => name.clone(),
    _ => {
      return Ok(unevaluated("DiscreteConvolve", args));
    }
  };

  // KroneckerDelta sifting: convolving with KroneckerDelta[n + d] shifts the
  // other sequence — DiscreteConvolve[h(n), KroneckerDelta[n + d], n, m] = h(m + d)
  // (and symmetrically, since convolution is commutative). wolframscript fires
  // this only for recognized functions, leaving an opaque undefined function of
  // n unevaluated; replicate that so we do not out-evaluate wolframscript.
  let sift = |other: &Expr, d: &Expr| -> Option<Expr> {
    if discrete_convolve_has_opaque_fn(other, &n_var) {
      return None;
    }
    let point = plus2(Expr::Identifier(m_var.clone()), d.clone());
    let point = crate::evaluator::evaluate_expr_to_expr(&point).ok()?;
    let substituted = crate::syntax::substitute_variable(other, &n_var, &point);
    crate::evaluator::evaluate_expr_to_expr(&substituted).ok()
  };
  if let Some(d) = kronecker_delta_offset(g_expr, &n_var)
    && let Some(res) = sift(f_expr, &d)
  {
    return Ok(res);
  }
  if let Some(d) = kronecker_delta_offset(f_expr, &n_var)
    && let Some(res) = sift(g_expr, &d)
  {
    return Ok(res);
  }

  // Build: Sum[(f /. n -> k$dc) * (g /. m -> (m - k$dc)), {k$dc, -Infinity, Infinity}]
  let k_var = "DiscreteConvolve$k";
  let k_expr = id_expr(k_var);

  // f /. n -> k
  let f_sub = crate::syntax::substitute_variable(f_expr, &n_var, &k_expr);

  // g /. n -> (m - k). Both f and g are functions of the convolution variable
  // n; the discrete convolution is Sum_k f[k] g[m-k], so g's n becomes m - k
  // (NOT m — g is not a function of the output variable).
  let m_minus_k = plus2(
    Expr::Identifier(m_var.clone()),
    times2(Expr::Integer(-1), k_expr.clone()),
  );
  let g_sub = crate::syntax::substitute_variable(g_expr, &n_var, &m_minus_k);

  // Build the product
  let product = times2(f_sub, g_sub);

  // Build Sum[product, {k, -Infinity, Infinity}]
  let sum_expr = call(
    "Sum",
    vec![
      product,
      Expr::List(
        vec![k_expr, neg(id_expr("Infinity")), id_expr("Infinity")].into(),
      ),
    ],
  );

  let result = crate::evaluator::evaluate_expr_to_expr(&sum_expr)?;
  // If the infinite sum did not reduce to a closed form it still references
  // the internal summation variable; in that case keep DiscreteConvolve
  // symbolic rather than leaking the raw `Sum[…, {k$dc, -Infinity, Infinity}]`.
  if !is_constant_wrt(&result, k_var) {
    return Ok(unevaluated("DiscreteConvolve", args));
  }
  Ok(result)
}

/// FrenetSerretSystem[{f1, f2, ...}, t] - Frenet-Serret system for a parametric curve
/// Returns {{curvatures...}, {tangent, normal, ...}} where:
/// - 2D: {{κ}, {T, N}}
/// - 3D: {{κ, τ}, {T, N, B}}
pub fn frenet_serret_system_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  frenet_serret_system_for("FrenetSerretSystem", args)
}

/// `FrenetSerretSystem`, with `head` (it or `ArcCurvature`) named in the
/// message for a second argument that is no variable.
fn frenet_serret_system_for(
  head: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() == 2
    && !matches!(&args[1], Expr::Identifier(s)
      if !matches!(s.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate" | "I"))
  {
    crate::emit_message(&format!(
      "{head}::ivar: {} is not a valid variable.",
      expr_to_string(&args[1])
    ));
    return Ok(unevaluated(head, args));
  }
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "FrenetSerretSystem expects exactly 2 arguments".into(),
    ));
  }

  // If the first argument is a scalar function f[t], treat it as the 2D curve {t, f[t]}
  let owned_components: Vec<Expr>;
  let components: &[Expr] = if let Expr::List(items) = &args[0] {
    items
  } else {
    owned_components = vec![args[1].clone(), args[0].clone()];
    &owned_components
  };

  let var_name = match &args[1] {
    Expr::Identifier(s) => s.as_str(),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "FrenetSerretSystem: second argument must be a variable".into(),
      ));
    }
  };

  let n = components.len();
  if !(2..=3).contains(&n) {
    return Ok(unevaluated("FrenetSerretSystem", args));
  }

  let eval = |e: &Expr| -> Result<Expr, InterpreterError> {
    crate::evaluator::evaluate_expr_to_expr(e)
  };

  // Compute first and second derivatives of each component
  let mut r1 = Vec::with_capacity(n); // r'
  let mut r2 = Vec::with_capacity(n); // r''
  for c in components {
    let d1 = differentiate_expr(c, var_name)?;
    let d1 = eval(&d1)?;
    let d2 = differentiate_expr(&d1, var_name)?;
    let d2 = eval(&d2)?;
    r1.push(d1);
    r2.push(d2);
  }

  // speed_sq = sum of r'[i]^2
  let speed_sq = sum_of_squares(&r1);
  let speed_sq = eval(&speed_sq)?;

  // speed = Sqrt[speed_sq]
  let speed = make_sqrt(speed_sq.clone());

  // T = r' / speed (unit tangent)
  let tangent: Vec<Expr> = r1
    .iter()
    .map(|c| eval(&div2(c.clone(), speed.clone())))
    .collect::<Result<Vec<_>, _>>()?;

  if n == 2 {
    // 2D case
    // κ = (x'*y'' - y'*x'') / (speed_sq)^(3/2)
    let numerator = minus2(
      times2(r1[0].clone(), r2[1].clone()),
      times2(r1[1].clone(), r2[0].clone()),
    );
    let denom = pow2(speed_sq, div2(Expr::Integer(3), Expr::Integer(2)));
    let kappa = eval(&div2(numerator, denom))?;

    // N = {-T2, T1} (rotate tangent 90° counterclockwise)
    let normal = vec![
      eval(&times2(Expr::Integer(-1), tangent[1].clone()))?,
      tangent[0].clone(),
    ];

    Ok(Expr::List(
      vec![
        Expr::List(vec![kappa].into()),
        Expr::List(
          vec![Expr::List(tangent.into()), Expr::List(normal.into())].into(),
        ),
      ]
      .into(),
    ))
  } else {
    // 3D case
    // r''' for torsion
    let mut r3 = Vec::with_capacity(3);
    for c in &r2 {
      let d3 = differentiate_expr(c, var_name)?;
      r3.push(eval(&d3)?);
    }

    // cross = r' × r''
    let cross = cross_product_3d(&r1, &r2);
    let cross: Vec<Expr> = cross
      .into_iter()
      .map(|c| eval(&c))
      .collect::<Result<Vec<_>, _>>()?;

    // norm_cross_sq = ||cross||^2
    let norm_cross_sq = sum_of_squares(&cross);
    let norm_cross_sq = eval(&norm_cross_sq)?;

    // Check if curvature is zero (straight line case)
    let is_zero_curvature = matches!(&norm_cross_sq, Expr::Integer(0));
    if is_zero_curvature {
      let zero_vec = Expr::List(
        vec![Expr::Integer(0), Expr::Integer(0), Expr::Integer(0)].into(),
      );
      return Ok(Expr::List(
        vec![
          Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()),
          Expr::List(
            vec![Expr::List(tangent.into()), zero_vec.clone(), zero_vec].into(),
          ),
        ]
        .into(),
      ));
    }

    // norm_cross = ||cross||
    let norm_cross = make_sqrt(norm_cross_sq.clone());

    // κ = ||cross|| / ||r'||^3 = norm_cross / speed_sq^(3/2)
    let speed_cubed = pow2(speed_sq, div2(Expr::Integer(3), Expr::Integer(2)));
    let kappa = eval(&div2(norm_cross.clone(), speed_cubed))?;

    // τ = (r' × r'') · r''' / ||r' × r''||^2
    let dot_cross_r3 = dot_product(&cross, &r3);
    let dot_cross_r3 = eval(&dot_cross_r3)?;
    let tau = eval(&div2(dot_cross_r3, norm_cross_sq))?;

    // B = (r' × r'') / ||r' × r''|| (unit binormal)
    let binormal: Vec<Expr> = cross
      .iter()
      .map(|c| eval(&div2(c.clone(), norm_cross.clone())))
      .collect::<Result<Vec<_>, _>>()?;

    // N = B × T (unit normal)
    let normal_cross = cross_product_3d(&binormal, &tangent);
    let normal: Vec<Expr> = normal_cross
      .into_iter()
      .map(|c| eval(&c))
      .collect::<Result<Vec<_>, _>>()?;

    Ok(Expr::List(
      vec![
        Expr::List(vec![kappa, tau].into()),
        Expr::List(
          vec![
            Expr::List(tangent.into()),
            Expr::List(normal.into()),
            Expr::List(binormal.into()),
          ]
          .into(),
        ),
      ]
      .into(),
    ))
  }
}

/// Helper: compute sum of squares of expressions
fn sum_of_squares(items: &[Expr]) -> Expr {
  let squared: Vec<Expr> = items
    .iter()
    .map(|e| pow2(e.clone(), Expr::Integer(2)))
    .collect();
  if squared.len() == 1 {
    squared.into_iter().next().unwrap()
  } else {
    plus(squared)
  }
}

/// Helper: compute cross product of two 3D vectors
fn cross_product_3d(a: &[Expr], b: &[Expr]) -> Vec<Expr> {
  vec![
    // a[1]*b[2] - a[2]*b[1]
    minus2(
      times2(a[1].clone(), b[2].clone()),
      times2(a[2].clone(), b[1].clone()),
    ),
    // a[2]*b[0] - a[0]*b[2]
    minus2(
      times2(a[2].clone(), b[0].clone()),
      times2(a[0].clone(), b[2].clone()),
    ),
    // a[0]*b[1] - a[1]*b[0]
    minus2(
      times2(a[0].clone(), b[1].clone()),
      times2(a[1].clone(), b[0].clone()),
    ),
  ]
}

/// ArcCurvature[curve, t] - curvature of a parametric curve
/// For 2D: κ = |x'*y'' - y'*x''| / (x'^2 + y'^2)^(3/2)
/// For 3D: κ = ||r' × r''|| / ||r'||^3
/// For scalar f[t]: treated as the 2D curve {t, f[t]}
/// AsymptoticIntegrate[f, x, {x, x0, n}] - series expansion of the antiderivative
/// Computes the antiderivative of f, then expands as a series to order n.
pub fn asymptotic_integrate_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Ok(unevaluated("AsymptoticIntegrate", args));
  }

  let f = &args[0];
  let var = &args[1];
  let spec = &args[2];

  // Definite-integral form: AsymptoticIntegrate[f, {t, a, b}, x -> x0]
  //                        or AsymptoticIntegrate[f, {t, a, b}, {x, x0, n}]
  // Expand f as a series in x at x0, then integrate over t from a to b.
  if let Expr::List(int_items) = var
    && int_items.len() == 3
    && matches!(&int_items[0], Expr::Identifier(_))
  {
    // leading_only = true for `x -> x0`, false for `{x, x0, n}`
    // For the rule form, expand the series order until a non-zero coefficient
    // is found (capped to avoid runaway expansion).
    let (x_var_expr, x0_expr, leading_only, mut order) = match spec {
      Expr::Rule {
        pattern,
        replacement,
      } => (
        pattern.as_ref().clone(),
        replacement.as_ref().clone(),
        true,
        1,
      ),
      Expr::FunctionCall { name, args: rargs }
        if name == "Rule" && rargs.len() == 2 =>
      {
        (rargs[0].clone(), rargs[1].clone(), true, 1)
      }
      Expr::List(items) if items.len() == 3 => {
        let n =
          crate::functions::math_ast::expr_to_i128(&items[2]).unwrap_or(1);
        (items[0].clone(), items[1].clone(), false, n)
      }
      _ => {
        return Ok(unevaluated("AsymptoticIntegrate", args));
      }
    };

    let max_order = if leading_only { 20 } else { order };
    let mut series_result;
    loop {
      let series_spec = Expr::List(
        vec![x_var_expr.clone(), x0_expr.clone(), Expr::Integer(order)].into(),
      );
      series_result = series_ast(&[f.clone(), series_spec])?;
      if !leading_only {
        break;
      }
      // Check if the series is identically zero up to this order; if so,
      // expand further.
      let all_zero = match &series_result {
        Expr::Integer(0) => true,
        Expr::FunctionCall { name, args: sargs }
          if name == "SeriesData" && sargs.len() >= 6 =>
        {
          if let Expr::List(coeffs) = &sargs[2] {
            coeffs.iter().all(|c| matches!(c, Expr::Integer(0)))
          } else {
            false
          }
        }
        _ => false,
      };
      if !all_zero || order >= max_order {
        break;
      }
      order += 1;
    }

    if let Expr::FunctionCall { name, args: sargs } = &series_result
      && name == "SeriesData"
      && sargs.len() >= 6
      && let Expr::List(coeffs) = &sargs[2]
    {
      let nmin =
        crate::functions::math_ast::expr_to_i128(&sargs[3]).unwrap_or(0);
      let den =
        crate::functions::math_ast::expr_to_i128(&sargs[5]).unwrap_or(1);

      let mut terms: Vec<Expr> = Vec::new();
      for (i, coeff) in coeffs.iter().enumerate() {
        let integrated = integrate_ast(&[coeff.clone(), var.clone()])?;
        let integrated_val =
          crate::evaluator::evaluate_expr_to_expr(&integrated)?;
        if matches!(integrated_val, Expr::Integer(0)) {
          continue;
        }
        let power_num = nmin + i as i128;
        let base = if matches!(&x0_expr, Expr::Integer(0)) {
          x_var_expr.clone()
        } else {
          minus2(x_var_expr.clone(), x0_expr.clone())
        };
        let power_expr = if power_num == 0 {
          Expr::Integer(1)
        } else if power_num == den {
          base
        } else {
          pow2(
            base,
            crate::functions::math_ast::make_rational(power_num, den),
          )
        };
        let term = if matches!(power_expr, Expr::Integer(1)) {
          integrated_val
        } else {
          times2(integrated_val, power_expr)
        };
        terms.push(crate::evaluator::evaluate_expr_to_expr(&term)?);
        if leading_only {
          break;
        }
      }

      if terms.is_empty() {
        return Ok(Expr::Integer(0));
      }
      let result = if terms.len() == 1 {
        terms.into_iter().next().unwrap()
      } else {
        plus(terms)
      };
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }

    // Fallback: series wasn't a SeriesData (e.g. f is constant).
    // Use Normal -> Integrate path.
    let polynomial = crate::evaluator::evaluate_expr_to_expr(&call(
      "Normal",
      vec![series_result],
    ))?;
    let integrated = integrate_ast(&[polynomial, var.clone()])?;
    return crate::evaluator::evaluate_expr_to_expr(&integrated);
  }

  // spec must be {x, x0, n}
  if !matches!(spec, Expr::List(items) if items.len() == 3) {
    return Ok(unevaluated("AsymptoticIntegrate", args));
  }

  // Try to compute the exact antiderivative first
  let antideriv_result = integrate_ast(&[f.clone(), var.clone()]);

  if let Ok(ref antideriv) = antideriv_result {
    // Check if integrate succeeded (not unevaluated)
    let is_unevaluated = matches!(antideriv, Expr::FunctionCall { name, .. } if name == "Integrate");
    if !is_unevaluated {
      // Expand the antiderivative as a series
      let series_result = series_ast(&[antideriv.clone(), spec.clone()])?;
      // Convert SeriesData to Normal polynomial
      let normal = call1("Normal", series_result);
      return crate::evaluator::evaluate_expr_to_expr(&normal);
    }
  }

  // Fallback: integrate the series term by term
  let series_result = series_ast(&[f.clone(), spec.clone()])?;

  match &series_result {
    Expr::FunctionCall { name, args: sargs }
      if name == "SeriesData" && sargs.len() >= 6 =>
    {
      if let Expr::List(coeffs) = &sargs[2] {
        let x0 = &sargs[1];
        let nmin =
          crate::functions::math_ast::expr_to_i128(&sargs[3]).unwrap_or(0);
        let nmax =
          crate::functions::math_ast::expr_to_i128(&sargs[4]).unwrap_or(0);
        let den =
          crate::functions::math_ast::expr_to_i128(&sargs[5]).unwrap_or(1);

        let var_name = match var {
          Expr::Identifier(s) => s.clone(),
          _ => {
            return Ok(unevaluated("AsymptoticIntegrate", args));
          }
        };

        // Integrate each series term: coeff * (x-x0)^(k/den) -> coeff/(k/den+1) * (x-x0)^(k/den+1)
        let mut terms = Vec::new();
        for (i, coeff) in coeffs.iter().enumerate() {
          if matches!(coeff, Expr::Integer(0)) {
            continue;
          }
          let power_num = nmin + i as i128;
          // After integration: new power = (power_num + den) / den
          let new_power_num = power_num + den;
          // Skip if the integrated power exceeds the requested order n
          // nmax is the truncation order of the original series
          if new_power_num > nmax {
            continue;
          }

          let base = if matches!(x0, Expr::Integer(0)) {
            Expr::Identifier(var_name.clone())
          } else {
            minus2(Expr::Identifier(var_name.clone()), x0.clone())
          };

          // coeff / (new_power_num / den) * (x - x0)^(new_power_num/den)
          // = coeff * den / new_power_num * (x - x0)^(new_power_num/den)
          let factor = times2(
            coeff.clone(),
            crate::functions::math_ast::make_rational(den, new_power_num),
          );
          let power_expr = if new_power_num == den {
            base.clone()
          } else {
            pow2(
              base,
              crate::functions::math_ast::make_rational(new_power_num, den),
            )
          };
          let term = times2(factor, power_expr);
          terms.push(crate::evaluator::evaluate_expr_to_expr(&term)?);
        }

        if terms.is_empty() {
          return Ok(Expr::Integer(0));
        }

        let result = if terms.len() == 1 {
          terms.into_iter().next().unwrap()
        } else {
          plus(terms)
        };

        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
    }
    _ => {}
  }

  Ok(unevaluated("AsymptoticIntegrate", args))
}

pub fn arc_curvature_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Reuse FrenetSerretSystem and extract the curvature
  let fss = frenet_serret_system_for("ArcCurvature", args)?;
  if matches!(&fss, Expr::FunctionCall { name, .. } if name == "ArcCurvature") {
    return Ok(fss);
  }
  // FrenetSerretSystem returns {{κ, ...}, {T, N, ...}}
  // Extract first element of first list
  if let Expr::List(outer) = &fss
    && let Some(Expr::List(curvatures)) = outer.first()
    && let Some(kappa) = curvatures.first()
  {
    // wolframscript simplifies the curvature (e.g. 1/Sqrt[Cos^2+Sin^2] -> 1).
    let simplified = crate::evaluator::evaluate_expr_to_expr(&call(
      "Simplify",
      vec![kappa.clone()],
    ))
    .unwrap_or_else(|_| kappa.clone());
    return Ok(simplified);
  }
  // Fallback: return unevaluated
  Ok(unevaluated("ArcCurvature", args))
}

/// Check if an expression contains a variable by name.
fn expr_has_var(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Identifier(name) => name == var,
    Expr::Integer(_) | Expr::Real(_) | Expr::String(_) | Expr::Constant(_) => {
      false
    }
    Expr::BinaryOp { left, right, .. } => {
      expr_has_var(left, var) || expr_has_var(right, var)
    }
    Expr::UnaryOp { operand, .. } => expr_has_var(operand, var),
    Expr::FunctionCall { name: n, args } => {
      if n == "Rational" {
        return false;
      }
      args.iter().any(|a| expr_has_var(a, var))
    }
    Expr::List(items) => items.iter().any(|a| expr_has_var(a, var)),
    _ => false,
  }
}

/// Try to compute DifferenceDelta for exponential expressions a^f(x).
/// Returns Some(simplified_expr) if the expression is Power[base, exponent]
/// where base doesn't depend on the variable.
/// Δ[a^f(x), {x, h}] = a^f(x) * (a^(f(x+h)-f(x)) - 1)
fn try_exponential_delta(expr: &Expr, var: &str, step: &Expr) -> Option<Expr> {
  let (base, exponent) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };

  // Base must not contain the variable
  if expr_has_var(base, var) {
    return None;
  }

  // Exponent must contain the variable
  if !expr_has_var(exponent, var) {
    return None;
  }

  // Compute f(x+h) - f(x) for the exponent
  let x_plus_h = plus2(id_expr(var), step.clone());
  let shifted_exp =
    crate::syntax::substitute_variable(exponent, var, &x_plus_h);

  // delta_exp = Expand[shifted_exp - exponent]
  let delta_exp = call("Expand", vec![minus2(shifted_exp, exponent.clone())]);

  // Result: base^exponent * (base^delta_exp - 1)
  let result = times2(
    expr.clone(),
    minus2(pow2(base.clone(), delta_exp), Expr::Integer(1)),
  );

  Some(result)
}

/// `DifferenceDelta[b^f[x], {x, n, h}]` with a symbolic order `n` and an
/// exponent `f` linear in `x`: the n-fold difference is
/// `b^f[x] (b^(f[x + h] - f[x]) - 1)^n`.
fn symbolic_order_exponential_delta(
  expr: &Expr,
  var: &str,
  order: &Expr,
  step: &Expr,
) -> Option<Expr> {
  if expr_has_var(order, var) || expr_has_var(step, var) {
    return None;
  }
  let first = try_exponential_delta(expr, var, step)?;
  // first = expr * (base^delta - 1); delta must be free of the variable.
  let Expr::BinaryOp { right, .. } = &first else {
    return None;
  };
  let factor = crate::evaluator::evaluate_expr_to_expr(right).ok()?;
  if expr_has_var(&factor, var) {
    return None;
  }
  Some(times2(expr.clone(), pow2(factor, order.clone())))
}

/// Try to compute DifferenceDelta for Sin/Cos using sum-to-product identities.
/// Δ[Sin[f(x)]] = 2*Sin[Δf/2]*Sin[Pi/2 + (f(x+h)+f(x))/2]
/// Δ[Cos[f(x)]] = -2*Sin[(f(x+h)+f(x))/2]*Sin[Δf/2]
/// where Δf = f(x+h) - f(x).
fn try_trig_delta(expr: &Expr, var: &str, step: &Expr) -> Option<Expr> {
  let (fn_name, arg) = match expr {
    Expr::FunctionCall { name, args }
      if (name == "Sin" || name == "Cos") && args.len() == 1 =>
    {
      (name.as_str(), &args[0])
    }
    _ => return None,
  };

  // Argument must contain the variable
  if !expr_has_var(arg, var) {
    return None;
  }

  let x_plus_h = plus2(id_expr(var), step.clone());
  let shifted_arg = crate::syntax::substitute_variable(arg, var, &x_plus_h);

  // Compute half_delta = (shifted_arg - arg) / 2 via evaluation
  let half_delta_raw = div2(
    call("Expand", vec![minus2(shifted_arg.clone(), arg.clone())]),
    Expr::Integer(2),
  );
  let half_delta =
    crate::evaluator::evaluate_expr_to_expr(&half_delta_raw).ok()?;

  // Build the second factor's argument. The mean of the two arguments is
  // `arg + half_delta`, so:
  //   Δ Sin[f] = 2 Sin[d] Cos[f + d]   with d = half_delta
  //   Δ Cos[f] = -2 Sin[d] Sin[f + d]
  // Wolfram writes both of those quarter-turn-shifted, keeping the shift
  // inside the argument as the one combined fraction `(2*d + Pi)/2` — which
  // is why it survives as written instead of collapsing back through the
  // trigonometric phase rules: `Δ Sin[f] = 2 Sin[d] Sin[(2d + Pi)/2 + f]`
  // and `Δ Cos[f] = 2 Sin[d] Cos[(2d + Pi)/2 + f]`.
  let const_part = div2(
    plus2(
      times2(Expr::Integer(2), half_delta.clone()),
      const_expr("Pi"),
    ),
    Expr::Integer(2),
  );
  let second_arg_expr = plus2(const_part, arg.clone());

  let result = times(vec![
    Expr::Integer(2),
    call1("Sin", half_delta),
    call1(fn_name, second_arg_expr),
  ]);

  Some(result)
}

/// DiscreteShift[f, x] — the discrete shift operator: substitutes x → x+1 in f.
/// DiscreteShift[f, {x, k}] shifts by k. Additional variable arguments are each
/// shifted by 1 (`DiscreteShift[f, x, y]`). The substituted result is expanded
/// only when its top-level head is Plus, matching wolframscript. A specifier
/// that is not a valid variable emits `General::ivar` and stays unevaluated.
pub fn discrete_shift_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DiscreteShift", args));
  if args.is_empty() {
    return unevaluated();
  }
  // With no variable specifier the shift is the identity.
  if args.len() == 1 {
    return crate::evaluator::evaluate_expr_to_expr(&args[0]);
  }

  // Parse and validate every variable specifier first so a single bad one
  // leaves the whole expression unevaluated (no partial shifts).
  let mut specs: Vec<(String, Expr)> = Vec::with_capacity(args.len() - 1);
  for spec in &args[1..] {
    match spec {
      Expr::Identifier(name) => {
        specs.push((name.clone(), Expr::Integer(1)));
      }
      Expr::List(items)
        if items.len() == 2 && matches!(&items[0], Expr::Identifier(_)) =>
      {
        if let Expr::Identifier(name) = &items[0] {
          specs.push((name.clone(), items[1].clone()));
        }
      }
      // {x, n, h}: n shifts of step h, i.e. x -> x + n h.
      Expr::List(items)
        if items.len() == 3 && matches!(&items[0], Expr::Identifier(_)) =>
      {
        if let Expr::Identifier(name) = &items[0] {
          specs.push((
            name.clone(),
            crate::helpers::times(vec![items[1].clone(), items[2].clone()]),
          ));
        }
      }
      _ => {
        crate::emit_message(&format!(
          "General::ivar: {} is not a valid variable.",
          expr_to_string(spec)
        ));
        return unevaluated();
      }
    }
  }

  // Apply each shift x → x + k.
  let mut result = args[0].clone();
  for (var, k) in &specs {
    let shifted = plus(vec![k.clone(), Expr::Identifier(var.clone())]);
    result = crate::syntax::substitute_variable(&result, var, &shifted);
  }
  let mut result = crate::evaluator::evaluate_expr_to_expr(&result)?;

  // With an integer shift wolframscript combines the result over a common
  // denominator, so `DiscreteShift[1/(2 n + 1), n]` becomes `(3 + 2 n)^-1`
  // rather than the unsimplified `(1 + 2 (1 + n))^-1`. A symbolic shift is left
  // as-is (e.g. `(1 + 2 (k + n))^-1`), so only fold for a purely integer step.
  if specs.iter().all(|(_, k)| matches!(k, Expr::Integer(_))) {
    result = crate::functions::polynomial_ast::together_ast(&[result])?;
  }

  // wolframscript expands the result only when its top-level head is Plus.
  let head =
    crate::evaluator::evaluate_function_call_ast("Head", &[result.clone()])?;
  if matches!(&head, Expr::Identifier(h) if h == "Plus") {
    return crate::functions::polynomial_ast::expand_ast(&[result]);
  }
  Ok(result)
}

/// DiscreteRatio[f, x] — the multiplicative analog of DifferenceDelta: the
/// ratio operator R[f] = DiscreteShift[f, x] / f (i.e. f(x+1)/f(x)).
/// DiscreteRatio[f, {x, k}] applies the operator k times, and the optional step
/// in `{x, k, h}` makes each shift x → x+h. Extra variable arguments compose
/// the operator in each variable. The result is simplified to match
/// wolframscript.
pub fn discrete_ratio_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DiscreteRatio", args));
  if args.is_empty() {
    return unevaluated();
  }
  if args.len() == 1 {
    return crate::evaluator::evaluate_expr_to_expr(&args[0]);
  }

  enum SpecResult {
    Ok(String, usize, Expr),
    Symbolic,
    Ivar(Expr),
    Dvar(Expr),
  }
  fn parse_spec(spec: &Expr) -> SpecResult {
    use crate::functions::math_ast::expr_to_i128;
    match spec {
      Expr::Identifier(v) => SpecResult::Ok(v.clone(), 1, Expr::Integer(1)),
      Expr::List(items)
        if !items.is_empty() && matches!(&items[0], Expr::Identifier(_)) =>
      {
        let Expr::Identifier(v) = &items[0] else {
          unreachable!()
        };
        if items.len() == 1 {
          return SpecResult::Ok(v.clone(), 1, Expr::Integer(1));
        }
        let order = match expr_to_i128(&items[1]) {
          Some(k) if k >= 0 => k as usize,
          Some(_) => return SpecResult::Dvar(spec.clone()),
          None if matches!(&items[1], Expr::Identifier(_)) => {
            return SpecResult::Symbolic;
          }
          None => return SpecResult::Dvar(spec.clone()),
        };
        let step = if items.len() >= 3 {
          items[2].clone()
        } else {
          Expr::Integer(1)
        };
        SpecResult::Ok(v.clone(), order, step)
      }
      _ => SpecResult::Ivar(spec.clone()),
    }
  }

  let mut specs: Vec<(String, usize, Expr)> = Vec::new();
  for spec in &args[1..] {
    match parse_spec(spec) {
      SpecResult::Ok(v, o, s) => specs.push((v, o, s)),
      SpecResult::Symbolic => return unevaluated(),
      SpecResult::Ivar(sp) => {
        crate::emit_message(&format!(
          "General::ivar: {} is not a valid variable.",
          expr_to_string(&sp)
        ));
        return unevaluated();
      }
      SpecResult::Dvar(sp) => {
        crate::emit_message(&format!(
          "DiscreteRatio::dvar: Ratio specifier {} does not have the form \
           {{variable, n}} or {{variable, n, h}}, where n is a non-negative \
           machine integer.",
          expr_to_string(&sp)
        ));
        return unevaluated();
      }
    }
  }

  let mut result = args[0].clone();
  for (var, order, step) in &specs {
    for _ in 0..*order {
      // R[g] = DiscreteShift[g, {var, step}] / g.
      let shift_spec =
        Expr::List(vec![Expr::Identifier(var.clone()), step.clone()].into());
      let shifted = discrete_shift_ast(&[result.clone(), shift_spec])?;
      let ratio = div(shifted, result.clone());
      result = crate::evaluator::evaluate_expr_to_expr(&ratio)?;
    }
  }
  // Cancel common factors to reach wolframscript's canonical ratio form
  // (Simplify would over-split e.g. (1+n)/n into 1 + 1/n).
  let canceled =
    crate::evaluator::evaluate_function_call_ast("Cancel", &[result])?;
  // FunctionExpand collapses factorial/Gamma/Pochhammer ratios that Cancel
  // leaves alone — e.g. DiscreteRatio[n!, n] = (1 + n)!/n! → 1 + n — while
  // preserving plain rational forms like (2 + n)/n, matching wolframscript.
  // Only adopt it when it fully reduces the ratio (no Gamma/Factorial left):
  // for higher-order or scaled arguments (e.g. (2 n)!) woxi can't reduce the
  // residual Gamma ratio, so keep the canceled form rather than swap one
  // unreduced display for another.
  let expanded = crate::evaluator::evaluate_function_call_ast(
    "FunctionExpand",
    std::slice::from_ref(&canceled),
  )?;
  let fully_reduced = !expr_mentions_head(&expanded, "Gamma")
    && !expr_mentions_head(&expanded, "Factorial");
  Ok(if fully_reduced { expanded } else { canceled })
}

/// Δ_h^n p(x) for a polynomial `p` and a symbolic order `n`, as
/// wolframscript writes it: `Σ_k (-1)^k C(n, k) p(x + h (n - k))` with
/// `p(x + h n - h k)` expanded in `k` and each `Σ_k (-1)^k C(n, k) k^j` as
/// a hypergeometric value — `HypergeometricPFQ[{-n}, {}, 1]` for `j = 0`,
/// `-n HypergeometricPFQ[{2, …, 2, 1 - n}, {1, …, 1}, 1]` (`j - 1` twos and
/// ones) otherwise. `None` unless `p` is a polynomial in `x`.
fn symbolic_order_polynomial_delta(
  expr: &Expr,
  var: &str,
  n: &Expr,
  h: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_function_call_ast as call_fn;
  let x = Expr::Identifier(var.to_string());
  if !matches!(
    call_fn("PolynomialQ", &[expr.clone(), x.clone()])?,
    Expr::Identifier(ref t) if t == "True"
  ) || !crate::functions::polynomial_ast::contains_var(expr, var)
  {
    return Ok(None);
  }
  let k_name = "\u{2620}delta\u{2620}";
  let k = Expr::Identifier(k_name.to_string());
  let shift = plus(vec![
    x.clone(),
    times(vec![
      h.clone(),
      plus(vec![n.clone(), times(vec![Expr::Integer(-1), k.clone()])]),
    ]),
  ]);
  let shifted = call_fn(
    "Expand",
    &[crate::syntax::substitute_variable(expr, var, &shift)],
  )?;
  let Expr::List(ref coeffs) = call_fn("CoefficientList", &[shifted, k])?
  else {
    return Ok(None);
  };
  let one = Expr::Integer(1);
  let one_minus_n =
    plus(vec![one.clone(), times(vec![Expr::Integer(-1), n.clone()])]);
  let mut terms = Vec::with_capacity(coeffs.len());
  for (j, c) in coeffs.iter().enumerate() {
    let sum = if j == 0 {
      call(
        "HypergeometricPFQ",
        vec![
          Expr::List(vec![times(vec![Expr::Integer(-1), n.clone()])].into()),
          Expr::List(vec![].into()),
          one.clone(),
        ],
      )
    } else {
      let mut upper = vec![Expr::Integer(2); j - 1];
      upper.push(one_minus_n.clone());
      times(vec![
        Expr::Integer(-1),
        n.clone(),
        call(
          "HypergeometricPFQ",
          vec![
            Expr::List(upper.into()),
            Expr::List(vec![one.clone(); j - 1].into()),
            one.clone(),
          ],
        ),
      ])
    };
    terms.push(times(vec![c.clone(), sum]));
  }
  Ok(Some(call_fn("Expand", &[plus(terms)])?))
}

/// DifferenceDelta[f, x] = f(x+1) - f(x)
/// DifferenceDelta[f, {x, n}] = n-th order forward difference with step 1
/// DifferenceDelta[f, {x, n, h}] = n-th order forward difference with step h
pub fn difference_delta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated("DifferenceDelta", args));
  }

  let expr = &args[0];

  // Parse second argument: x, {x, n}, or {x, n, h}
  let (var_name, order, step) = if args.len() == 1 {
    return Ok(unevaluated("DifferenceDelta", args));
  } else {
    match &args[1] {
      Expr::Identifier(name) => (name.clone(), 1usize, Expr::Integer(1)),
      Expr::List(items) if !items.is_empty() => {
        let var = match &items[0] {
          Expr::Identifier(name) => name.clone(),
          _ => {
            return Ok(unevaluated("DifferenceDelta", args));
          }
        };
        let n = if items.len() >= 2 {
          match crate::functions::math_ast::expr_to_i128(&items[1]) {
            Some(n) if n >= 0 => n as usize,
            _ => {
              // A symbolic order: Δ_h^n b^(c x + d) = b^(c x + d) (b^(c h) - 1)^n,
              // since each difference multiplies by the same factor.
              let h = items.get(2).cloned().unwrap_or(Expr::Integer(1));
              if !matches!(items[1], Expr::Integer(_) | Expr::Real(_))
                && let Some(result) = symbolic_order_exponential_delta(
                  expr,
                  var.as_str(),
                  &items[1],
                  &h,
                )
              {
                return crate::evaluator::evaluate_expr_to_expr(&result);
              }
              if let Some(result) = symbolic_order_polynomial_delta(
                expr,
                var.as_str(),
                &items[1],
                &h,
              )? {
                return Ok(result);
              }
              return Ok(unevaluated("DifferenceDelta", args));
            }
          }
        } else {
          1
        };
        let h = if items.len() >= 3 {
          items[2].clone()
        } else {
          Expr::Integer(1)
        };
        (var, n, h)
      }
      _ => {
        return Ok(unevaluated("DifferenceDelta", args));
      }
    }
  };

  if order == 0 {
    return crate::evaluator::evaluate_expr_to_expr(expr);
  }

  // Apply forward difference operator n times
  let mut current = expr.clone();
  for _ in 0..order {
    // Special case: Power[base, exponent] where base is independent of the variable.
    // Δ[base^f(x), {x, h}] = base^f(x) * (base^Δ[f(x)] - 1), which for f(x)=x
    // gives base^x * (base^h - 1). This avoids unsimplified a^(x+h) - a^x forms.
    if let Some(result) = try_exponential_delta(&current, &var_name, &step) {
      current = crate::evaluator::evaluate_expr_to_expr(&result)?;
      continue;
    }

    // Special case: Sin[f(x)] or Cos[f(x)] — use sum-to-product identities.
    // Δ[Sin[f(x)]] = 2*Cos[(f(x+h)+f(x))/2]*Sin[(f(x+h)-f(x))/2]
    // Δ[Cos[f(x)]] = -2*Sin[(f(x+h)+f(x))/2]*Sin[(f(x+h)-f(x))/2]
    // Then Cos[θ] → Sin[Pi/2 + θ] and -Sin[θ] → Sin[-Pi/2 + θ] to match Wolfram.
    if let Some(result) = try_trig_delta(&current, &var_name, &step) {
      current = crate::evaluator::evaluate_expr_to_expr(&result)?;
      continue;
    }

    // f(x + h)
    let x_plus_h = plus2(Expr::Identifier(var_name.clone()), step.clone());
    let shifted =
      crate::syntax::substitute_variable(&current, &var_name, &x_plus_h);
    // f(x + h) - f(x)
    let diff = minus2(shifted, current.clone());
    // wolframscript canonicalizes with a numeric step by factoring (which also
    // combines rational terms over a common denominator, e.g.
    // Δ[1/(2 n + 1)] = -2/((1 + 2 n) (3 + 2 n))); with a symbolic step it leaves
    // the result expanded (e.g. Δ[x^2, {x, 1, h}] = h^2 + 2 h x).
    let head = if matches!(step, Expr::Integer(_)) {
      "Factor"
    } else {
      "Expand"
    };
    let canonicalized = call1(head, diff);
    current = crate::evaluator::evaluate_expr_to_expr(&canonicalized)?;
  }

  Ok(current)
}

/// DifferenceQuotient[f, {x, h}] = (f(x+h) - f(x)) / h
/// DifferenceQuotient[f, x] = f(x+1) - f(x) (i.e. DifferenceDelta with step 1)
/// DifferenceQuotient[f, {x, h}, n] = n-th order difference quotient
pub fn difference_quotient_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Ok(unevaluated("DifferenceQuotient", args));
  }

  let expr = &args[0];

  // Parse second argument: only {x, h} form is supported (bare x returns unevaluated)
  let (var_name, step) = if args.len() >= 2 {
    match &args[1] {
      Expr::List(items) if items.len() == 2 => {
        let var = match &items[0] {
          Expr::Identifier(name) => name.clone(),
          _ => {
            return Ok(unevaluated("DifferenceQuotient", args));
          }
        };
        (var, items[1].clone())
      }
      _ => {
        return Ok(unevaluated("DifferenceQuotient", args));
      }
    }
  } else {
    return Ok(unevaluated("DifferenceQuotient", args));
  };

  let order = if args.len() == 3 {
    match crate::functions::math_ast::expr_to_i128(&args[2]) {
      Some(n) if n >= 0 => n as usize,
      _ => {
        return Ok(unevaluated("DifferenceQuotient", args));
      }
    }
  } else {
    1
  };

  if order == 0 {
    return crate::evaluator::evaluate_expr_to_expr(expr);
  }

  // Apply difference quotient n times: (DifferenceDelta[f, {x, 1, h}]) / h^n
  // Build DifferenceDelta args
  let delta_args = vec![
    expr.clone(),
    Expr::List(
      vec![
        Expr::Identifier(var_name.clone()),
        Expr::Integer(order as i128),
        step.clone(),
      ]
      .into(),
    ),
  ];
  let delta_result = difference_delta_ast(&delta_args)?;

  // Divide by h^n
  let divisor = if order == 1 {
    step.clone()
  } else {
    pow2(step.clone(), Expr::Integer(order as i128))
  };

  let quotient = div2(delta_result, divisor);
  let result = call1("Cancel", quotient);

  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// Helper: compute dot product of two vectors
fn dot_product(a: &[Expr], b: &[Expr]) -> Expr {
  let terms: Vec<Expr> = a
    .iter()
    .zip(b.iter())
    .map(|(ai, bi)| times2(ai.clone(), bi.clone()))
    .collect();
  if terms.len() == 1 {
    terms.into_iter().next().unwrap()
  } else {
    plus(terms)
  }
}

/// Compute Series[QFactorial[n, q], {q, 0, order}] as a polynomial.
/// QFactorial[n, q] = prod_{i=1..n} (1 + q + q^2 + ... + q^{i-1}).
fn qfactorial_series_at_zero(var_name: &str, n: usize, order: i128) -> Expr {
  let limit = order.max(0) as usize;
  // Start with constant polynomial 1.
  let mut coeffs: Vec<i128> = vec![1];
  for i in 1..=n {
    // Multiply by (1 + q + q^2 + ... + q^{i-1}).
    let factor_len = i;
    let new_len = (coeffs.len() + factor_len - 1).min(limit + 1);
    let mut new_coeffs = vec![0i128; new_len];
    for (a, ca) in coeffs.iter().enumerate() {
      if *ca == 0 {
        continue;
      }
      for b in 0..factor_len {
        let idx = a + b;
        if idx > limit {
          break;
        }
        new_coeffs[idx] += ca;
      }
    }
    coeffs = new_coeffs;
  }
  // Ensure the coefficient list has exactly limit+1 entries.
  coeffs.resize(limit + 1, 0);
  let coeff_exprs: Vec<Expr> = coeffs.into_iter().map(Expr::Integer).collect();
  let data = vec![
    id_expr(var_name),
    Expr::Integer(0),
    Expr::List(coeff_exprs.into()),
    Expr::Integer(0),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  call("SeriesData", data)
}

/// Build SeriesData[var, 0, {...}, 1, order+1, 1] for `Series[BarnesG[var], {var, 0, order}]`.
/// Replace every `EllipticK[a]` / `EllipticE[a]` in `expr` whose argument
/// `a` vanishes at `x0` by its hypergeometric form
///   EllipticK[m] = Pi/2 Hypergeometric2F1[1/2, 1/2, 1, m]
///   EllipticE[m] = Pi/2 Hypergeometric2F1[-1/2, 1/2, 1, m]
/// whose Taylor coefficients at m == 0 the generic path computes without
/// the spurious 1/m singularity of the elliptic derivatives. Returns `None`
/// when nothing was replaced.
fn elliptic_ke_hypergeometric_rewrite(
  expr: &Expr,
  var: &str,
  x0: &Expr,
) -> Option<Expr> {
  let replaced = std::cell::Cell::new(false);
  let rewritten = crate::functions::string_ast::map_expr_tree(expr, &|n| {
    let Expr::FunctionCall { name, args } = n else {
      return None;
    };
    if !(name == "EllipticK" || name == "EllipticE") || args.len() != 1 {
      return None;
    }
    let arg = &args[0];
    if is_constant_wrt(arg, var) {
      return None;
    }
    let at_x0 = crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_variable(arg, var, x0),
    )
    .ok()?;
    if !matches!(at_x0, Expr::Integer(0)) {
      return None;
    }
    let half =
      |p: i128| call("Rational", vec![Expr::Integer(p), Expr::Integer(2)]);
    let a = if name == "EllipticK" {
      half(1)
    } else {
      half(-1)
    };
    replaced.set(true);
    Some(times(vec![
      half(1),
      const_expr("Pi"),
      call(
        "Hypergeometric2F1",
        vec![a, half(1), Expr::Integer(1), arg.clone()],
      ),
    ]))
  });
  replaced.get().then_some(rewritten)
}

fn barnes_g_series_at_zero(var_name: &str, order: i128) -> Expr {
  let mut coeffs: Vec<Expr> = Vec::with_capacity(order.max(0) as usize);
  for k in 1..=order {
    coeffs.push(barnes_g_series_coefficient(k));
  }
  let data = vec![
    id_expr(var_name),
    Expr::Integer(0),
    Expr::List(coeffs.into()),
    Expr::Integer(1),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  call("SeriesData", data)
}

/// Coefficient `a_k` in the expansion BarnesG[z] = sum_{k≥1} a_k z^k around 0.
fn barnes_g_series_coefficient(k: i128) -> Expr {
  let evaluated = |e: Expr| -> Expr {
    crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e)
  };
  let int = |n: i128| Expr::Integer(n);
  let log = |arg: Expr| call1("Log", arg);
  let rational = |p: i128, q: i128| call("Rational", vec![int(p), int(q)]);
  let two_pi = times(vec![int(2), const_expr("Pi")]);
  let log_2pi = log(two_pi);
  // (-1 + Log[2*Pi]) / 2
  let half_term =
    times(vec![rational(1, 2), plus(vec![int(-1), log_2pi.clone()])]);

  match k {
    1 => int(1),
    2 => evaluated(plus(vec![id_expr("EulerGamma"), half_term])),
    _ => call(
      "Derivative",
      vec![call1("Derivative", int(k)), id_expr("BarnesG")],
    ),
  }
}

/// `Series[x!, {x, 0, order}]` — Taylor expansion of Factorial[x] at 0,
/// expressed with EulerGamma and Pi to match wolframscript's display.
fn factorial_series_at_zero(var_name: &str, order: i128) -> Expr {
  let int = |n: i128| Expr::Integer(n);
  let rational = |p: i128, q: i128| call("Rational", vec![int(p), int(q)]);

  let mut coeffs: Vec<Expr> = Vec::with_capacity(order.max(0) as usize + 1);
  for k in 0..=order {
    let raw = match k {
      0 => int(1),
      1 => neg(id_expr("EulerGamma")),
      2 => {
        // (6 EulerGamma^2 + Pi^2) / 12.
        let num = plus(vec![
          times(vec![int(6), pow(id_expr("EulerGamma"), int(2))]),
          pow(const_expr("Pi"), int(2)),
        ]);
        times(vec![rational(1, 12), num])
      }
      _ => unreachable!(),
    };
    coeffs.push(crate::evaluator::evaluate_expr_to_expr(&raw).unwrap_or(raw));
  }
  let data = vec![
    id_expr(var_name),
    Expr::Integer(0),
    Expr::List(coeffs.into()),
    Expr::Integer(0),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  call("SeriesData", data)
}

/// `Series[WeberE[v, z], {z, 0, order}]` (`is_weber == true`) or
/// `Series[AngerJ[v, z], {z, 0, order}]` (`is_weber == false`) using their
/// closed-form Taylor coefficients at z = 0:
///
/// WeberE: c_k(v) = (1 - (-1)^k Cos[π v]) / (π * denom_k(v))
/// AngerJ: c_k(v) = (-1)^k Sin[π v] / (π * denom_k(v))
///
/// where denom_k(v) is the product of (v^2 - j^2) over j ∈ {k, k-2, …}
/// down to 1 (if k odd) or 0 (if k even); j = 0 contributes a bare `v`.
fn weber_anger_series_at_zero(
  var_name: &str,
  nu: &Expr,
  order: i128,
  is_weber: bool,
) -> Expr {
  let int = |n: i128| Expr::Integer(n);
  let pi = const_expr("Pi");
  let nu_pi = times(vec![nu.clone(), pi.clone()]);

  // Build the numerator for coefficient k:
  //   WeberE: 1 - (-1)^k * Cos[π v]    (i.e. 1 - Cos[πν] if k even, 1 + Cos[πν] if k odd)
  //   AngerJ:        (-1)^k * Sin[π v]
  let make_numerator = |k: i128| -> Expr {
    let trig = call1(if is_weber { "Cos" } else { "Sin" }, nu_pi.clone());
    let k_even = k % 2 == 0;
    if is_weber {
      // 1 - sign*Cos where sign = (-1)^k
      if k_even {
        plus(vec![int(1), neg(trig)])
      } else {
        plus(vec![int(1), trig])
      }
    } else if k_even {
      trig
    } else {
      neg(trig)
    }
  };

  // Build the denominator factors (without the leading π):
  //   For j = 0: factor is v (just `nu`)
  //   For j > 0: factor is v^2 - j^2
  // Returns a single Expr (Times if multiple factors).
  let make_denom_no_pi = |k: i128| -> Expr {
    let mut factors: Vec<Expr> = Vec::new();
    // Collect j values: k, k-2, k-4, ..., down to 0 or 1.
    let mut j = k;
    while j >= 0 {
      if j == 0 {
        factors.push(nu.clone());
      } else {
        // v^2 - j^2
        factors.push(plus(vec![
          times(vec![int(-j * j), int(1)]),
          pow(nu.clone(), int(2)),
        ]));
      }
      j -= 2;
    }
    factors.reverse();
    if factors.len() == 1 {
      factors.remove(0)
    } else {
      times(factors)
    }
  };

  let mut coeffs: Vec<Expr> = Vec::with_capacity((order.max(0) + 1) as usize);
  for k in 0..=order {
    let num = make_numerator(k);
    let denom_no_pi = make_denom_no_pi(k);
    let denom = times(vec![pi.clone(), denom_no_pi]);
    let raw = div2(num, denom);
    coeffs.push(crate::evaluator::evaluate_expr_to_expr(&raw).unwrap_or(raw));
  }
  let data = vec![
    id_expr(var_name),
    Expr::Integer(0),
    Expr::List(coeffs.into()),
    Expr::Integer(0),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  call("SeriesData", data)
}

/// `Series[x!!, {x, 0, order}]` — Taylor expansion of `Factorial2[x]` at 0.
/// Coefficients involve EulerGamma, Log[2], Log[Pi], Log[64], and Pi^2.
fn factorial2_series_at_zero(var_name: &str, order: i128) -> Expr {
  let int = |n: i128| Expr::Integer(n);
  let rational = |p: i128, q: i128| call("Rational", vec![int(p), int(q)]);
  let log = |arg: Expr| call1("Log", arg);

  let mut coeffs: Vec<Expr> = Vec::with_capacity(order.max(0) as usize + 1);
  for k in 0..=order {
    let raw = match k {
      0 => int(1),
      1 => {
        // (-EulerGamma + Log[2]) / 2
        times(vec![
          rational(1, 2),
          plus(vec![neg(id_expr("EulerGamma")), log(int(2))]),
        ])
      }
      2 => {
        // (6 (EulerGamma - Log[2])^2 + Pi^2 (1 + Log[64] - 6 Log[Pi])) / 48
        let eg_minus_log2 = plus(vec![id_expr("EulerGamma"), neg(log(int(2)))]);
        let part_a = times(vec![int(6), pow(eg_minus_log2, int(2))]);
        let part_b = times(vec![
          pow(const_expr("Pi"), int(2)),
          plus(vec![
            int(1),
            log(int(64)),
            times(vec![int(-6), log(const_expr("Pi"))]),
          ]),
        ]);
        times(vec![rational(1, 48), plus(vec![part_a, part_b])])
      }
      _ => unreachable!(),
    };
    coeffs.push(crate::evaluator::evaluate_expr_to_expr(&raw).unwrap_or(raw));
  }
  let data = vec![
    id_expr(var_name),
    Expr::Integer(0),
    Expr::List(coeffs.into()),
    Expr::Integer(0),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  call("SeriesData", data)
}

/// `Series[FactorialPower[x, n], {x, 0, order}]` for non-negative integer n.
///
/// `FactorialPower[x, n]` is the falling factorial x*(x-1)*...*(x-n+1), a
/// polynomial whose Taylor coefficients at 0 are the signed Stirling numbers
/// of the first kind s(n, k). The leading non-zero coefficient is s(n, 1)
/// at x^1 (or s(0, 0) = 1 when n = 0).
fn factorial_power_series_at_zero(
  var_name: &str,
  n: i128,
  order: i128,
) -> Expr {
  let n_usize = n as usize;
  let stirling = signed_stirling_numbers(n_usize);
  let (min_idx, max_idx) = if n == 0 {
    (0usize, 0usize)
  } else {
    (1usize, n_usize)
  };
  let upper = max_idx.min(order.max(0) as usize);
  let coeffs: Vec<Expr> = (min_idx..=upper)
    .map(|k| Expr::Integer(stirling.get(k).copied().unwrap_or(0)))
    .collect();
  let data = vec![
    id_expr(var_name),
    Expr::Integer(0),
    Expr::List(coeffs.into()),
    Expr::Integer(min_idx as i128),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  call("SeriesData", data)
}

/// `Series[Hyperfactorial[x], {x, 0, order}]` — closed-form low-order
/// Taylor coefficients of `Hyperfactorial[x]` at 0.
/// `Series[Pochhammer[x, 1/2], {x, 0, order}]` for orders 0..=2.
///   Pochhammer[x, 1/2] = Sqrt[π] x − Sqrt[π] Log[4] x² + O(x³).
fn pochhammer_half_series_at_zero(var_name: &str, order: i128) -> Expr {
  let int = |n: i128| Expr::Integer(n);
  let sqrt_pi = call1("Sqrt", const_expr("Pi"));
  let log = |arg: Expr| call1("Log", arg);

  // Coefficients starting at x^1 (so SeriesData min = 1).
  let mut coeffs: Vec<Expr> = Vec::with_capacity(order.max(0) as usize);
  for k in 1..=order {
    let raw = match k {
      1 => sqrt_pi.clone(),
      2 => times(vec![int(-1), sqrt_pi.clone(), log(int(4))]),
      _ => unreachable!(),
    };
    coeffs.push(crate::evaluator::evaluate_expr_to_expr(&raw).unwrap_or(raw));
  }
  let data = vec![
    id_expr(var_name),
    Expr::Integer(0),
    Expr::List(coeffs.into()),
    Expr::Integer(1),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  call("SeriesData", data)
}

fn hyperfactorial_series_at_zero(var_name: &str, order: i128) -> Expr {
  let int = |n: i128| Expr::Integer(n);
  let rational = |p: i128, q: i128| call("Rational", vec![int(p), int(q)]);
  let log = |arg: Expr| call1("Log", arg);
  let two_pi = times(vec![int(2), const_expr("Pi")]);
  let log_2pi = log(two_pi);

  let mut coeffs: Vec<Expr> = Vec::with_capacity(order.max(0) as usize + 1);
  for k in 0..=order {
    let raw = match k {
      0 => int(1),
      1 => {
        // (1 - Log[2*Pi]) / 2
        times(vec![
          rational(1, 2),
          plus(vec![int(1), neg(log_2pi.clone())]),
        ])
      }
      2 => {
        // (5 - 4 EulerGamma - 2 Log[2 Pi] + Log[2 Pi]^2) / 8
        times(vec![
          rational(1, 8),
          plus(vec![
            int(5),
            times(vec![int(-4), id_expr("EulerGamma")]),
            times(vec![int(-2), log_2pi.clone()]),
            pow(log_2pi.clone(), int(2)),
          ]),
        ])
      }
      _ => unreachable!(),
    };
    coeffs.push(crate::evaluator::evaluate_expr_to_expr(&raw).unwrap_or(raw));
  }
  let data = vec![
    id_expr(var_name),
    Expr::Integer(0),
    Expr::List(coeffs.into()),
    Expr::Integer(0),
    Expr::Integer(order + 1),
    Expr::Integer(1),
  ];
  call("SeriesData", data)
}

/// Row `n` of the signed Stirling numbers of the first kind.
/// `out[k] = s(n, k)`, satisfying x(x-1)...(x-n+1) = sum_k s(n, k) x^k.
fn signed_stirling_numbers(n: usize) -> Vec<i128> {
  let mut row = vec![0i128; n + 1];
  row[0] = 1; // s(0,0) = 1
  let mut next = vec![0i128; n + 1];
  for i in 1..=n {
    next[0] = 0; // s(i,0) = 0
    for j in 1..=i {
      // s(i,j) = s(i-1,j-1) - (i-1)*s(i-1,j) (signed Stirling S1).
      next[j] = row[j - 1] - ((i - 1) as i128) * row[j];
    }
    (row, next) = (next, row);
  }
  row
}

/// The asymptotic expansions at Infinity of the special functions whose
/// expansion is not a Taylor series in `1/x` (Stirling's series and its
/// relatives), written the way Wolfram writes them: an essential factor
/// (`E^(…)`, `E^-x^2`) times a series in powers of `1/x`. Only for the plain
/// variable as argument.
fn special_asymptotic_series(
  expr: &Expr,
  var: &str,
  order: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args } = expr else {
    return Ok(None);
  };
  let is_var = |e: &Expr| matches!(e, Expr::Identifier(v) if v == var);
  let which = match (name.as_str(), args.as_slice()) {
    ("Gamma", [a]) if is_var(a) => "Gamma",
    ("LogGamma", [a]) if is_var(a) => "LogGamma",
    ("PolyGamma", [a]) if is_var(a) => "PolyGamma",
    ("PolyGamma", [Expr::Integer(0), a]) if is_var(a) => "PolyGamma",
    ("Erfc", [a]) if is_var(a) => "Erfc",
    _ => return Ok(None),
  };
  if !(0..=40).contains(&order) {
    return Ok(None);
  }
  let ev = |src: String| crate::interpret_to_expr(&src);
  let x = var;
  // `SeriesData[x, Infinity, coeffs, nmin, nmax, den]` with trailing zero
  // coefficients dropped.
  let series = |mut coeffs: Vec<Expr>, nmin: i128, nmax: i128, den: i128| {
    while matches!(coeffs.last(), Some(Expr::Integer(0))) {
      coeffs.pop();
    }
    call(
      "SeriesData",
      vec![
        id_expr(x),
        id_expr("Infinity"),
        Expr::List(coeffs.into()),
        Expr::Integer(nmin),
        Expr::Integer(nmax),
        Expr::Integer(den),
      ],
    )
  };
  let result = match which {
    "LogGamma" => {
      let mut c = vec![
        ev(format!("-1 + Log[{x}]"))?,
        ev(format!("(Log[2 Pi] - Log[{x}])/2"))?,
      ];
      for k in 1..=order {
        c.push(if k % 2 == 1 {
          ev(format!("BernoulliB[{}]/({k} ({}))", k + 1, k + 1))?
        } else {
          Expr::Integer(0)
        });
      }
      series(c, -1, order + 1, 1)
    }
    "PolyGamma" => {
      let mut c = vec![ev(format!("Log[{x}]"))?];
      for k in 1..=order {
        c.push(if k == 1 {
          ev("-1/2".to_string())?
        } else if k % 2 == 0 {
          ev(format!("-BernoulliB[{k}]/{k}"))?
        } else {
          Expr::Integer(0)
        });
      }
      series(c, 0, order + 1, 1)
    }
    "Erfc" => {
      // erfc(x) ~ e^-x^2/(Sqrt[Pi] x) Σ (-1)^j (2j-1)!!/(2x^2)^j
      let mut c = Vec::new();
      for k in 1..=order {
        c.push(if k % 2 == 1 {
          let j = (k - 1) / 2;
          ev(format!("(-1)^{j} Factorial2[2 {j} - 1]/(2^{j} Sqrt[Pi])"))?
        } else {
          Expr::Integer(0)
        });
      }
      let s = series(c, 1, order + 1, 1);
      call(
        "Times",
        vec![call("Power", vec![id_expr("E"), ev(format!("-{x}^2"))?]), s],
      )
    }
    _ => {
      // Stirling: Gamma[x] ~ E^(x (Log[x] - 1)) Sqrt[2 Pi/x] Σ g_k/x^k.
      const STIRLING: [&str; 10] = [
        "1",
        "1/12",
        "1/288",
        "-139/51840",
        "-571/2488320",
        "163879/209018880",
        "5246819/75246796800",
        "-534703531/902961561600",
        "-4483131259/86684309913600",
        "432261921612371/514904800886784000",
      ];
      if order as usize > STIRLING.len() {
        return Ok(None);
      }
      let mut c = Vec::new();
      for k in 0..order.max(1) as usize {
        if k > 0 {
          c.push(Expr::Integer(0));
        }
        c.push(ev(format!("({}) Sqrt[2 Pi]", STIRLING[k]))?);
      }
      let exponent =
        series(vec![ev(format!("-1 + Log[{x}]"))?], -1, order + 1, 1);
      call(
        "Times",
        vec![
          call("Power", vec![id_expr("E"), exponent]),
          series(c, 1, 2 * order + 1, 2),
        ],
      )
    }
  };
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?))
}

/// `Series[f, {x, Infinity, n}]` — expand `f` in powers of `1/x`.
///
/// Substituting `x -> 1/t` and expanding about `t == 0` gives exactly the
/// coefficient list Wolfram reports at Infinity, so only the variable and the
/// expansion point have to be swapped back. Anything the inner expansion
/// cannot resolve yields `None`, so the caller falls through to the
/// special-cased asymptotic expansions rather than producing a nonsensical
/// series.
/// A product of powers involving `Gamma[x]` at Infinity — typically Gamma
/// over its own Stirling approximation — expanded through its logarithm:
/// `Log[Gamma[x]]` is `LogGamma[x]`, whose series is known, the elementary
/// factors contribute their exponents, and when the essential parts cancel
/// the exponential of the resulting series is the answer.
/// `Gamma[x]/(E^-x x^(x - 1/2) Sqrt[2 Pi])` is
/// `1 + 1/(12 x) + 1/(288 x^2) + …`. `None` when some factor has no such logarithm or the essential
/// growth does not cancel.
fn gamma_product_series_at_infinity(
  expr: &Expr,
  var: &str,
  order: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let is_var = |e: &Expr| matches!(e, Expr::Identifier(v) if v == var);
  let mut factors: Vec<(Expr, Expr)> = Vec::new();
  let mut push = |e: &Expr| match e {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      factors.push((args[0].clone(), args[1].clone()));
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => factors.push(((**left).clone(), (**right).clone())),
    other => factors.push((other.clone(), Expr::Integer(1))),
  };
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().for_each(&mut push);
    }
    other => push(other),
  }
  let mut has_gamma = false;
  let mut log_terms: Vec<Expr> = Vec::new();
  for (base, exp) in &factors {
    if !is_constant_wrt(exp, var) && !is_constant_wrt(base, var) {
      // b^g with both depending on x: g Log[b] (x > 0 at Infinity).
      log_terms.push(times(vec![exp.clone(), call1("Log", base.clone())]));
      continue;
    }
    let log = match base {
      Expr::FunctionCall { name, args }
        if name == "Gamma" && args.len() == 1 && is_var(&args[0]) =>
      {
        has_gamma = true;
        call1("LogGamma", args[0].clone())
      }
      Expr::Constant(c) | Expr::Identifier(c) if c == "E" => Expr::Integer(1),
      b if is_constant_wrt(b, var) || is_var(b) => call1("Log", b.clone()),
      _ => return Ok(None),
    };
    // E^g contributes g itself.
    let term = if matches!(base, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
    {
      exp.clone()
    } else {
      times(vec![exp.clone(), log])
    };
    log_terms.push(term);
  }
  if !has_gamma {
    return Ok(None);
  }
  let log_sum =
    crate::evaluator::evaluate_expr_to_expr(&call("Plus", log_terms))?;
  let log_series = series_ast(&[
    log_sum,
    Expr::List(
      vec![id_expr(var), id_expr("Infinity"), Expr::Integer(order)].into(),
    ),
  ])?;
  // Gamma's own series runs in powers of x^(-1/2) (its Sqrt[2 Pi/x]
  // factor), and Wolfram keeps that grid for the product: the result is
  // stated over the denominator 2 with zero odd coefficients.
  let Some(series) = function_of_series("Exp", &log_series) else {
    return Ok(None);
  };
  let Expr::FunctionCall { name, args } = &series else {
    return Ok(Some(series));
  };
  if name != "SeriesData" || args.len() != 6 {
    return Ok(Some(series));
  }
  let (
    Expr::List(coeffs),
    Expr::Integer(nmin),
    Expr::Integer(nmax),
    Expr::Integer(1),
  ) = (&args[2], &args[3], &args[4], &args[5])
  else {
    return Ok(Some(series));
  };
  let mut doubled = Vec::with_capacity(coeffs.len() * 2);
  for (i, c) in coeffs.iter().enumerate() {
    if i > 0 {
      doubled.push(Expr::Integer(0));
    }
    doubled.push(c.clone());
  }
  Ok(Some(call(
    "SeriesData",
    vec![
      args[0].clone(),
      args[1].clone(),
      Expr::List(doubled.into()),
      Expr::Integer(2 * nmin),
      Expr::Integer(2 * nmax),
      Expr::Integer(2),
    ],
  )))
}

fn series_at_infinity(
  expr: &Expr,
  var: &str,
  order: i128,
) -> Result<Option<Expr>, InterpreterError> {
  // A special function whose expansion at Infinity is asymptotic (Gamma's
  // Stirling series, Erfc's e^-x^2 factor) has no Taylor series in 1/x:
  // differentiating it at 1/x -> 0 only grows without end. Only the bare
  // functions have their expansions (`special_asymptotic_series`).
  fn has_asymptotic_special(e: &Expr, var: &str) -> bool {
    if let Expr::FunctionCall { name, args } = e
      && matches!(
        name.as_str(),
        "Gamma"
          | "LogGamma"
          | "PolyGamma"
          | "Erf"
          | "Erfc"
          | "ExpIntegralEi"
          | "ExpIntegralE"
          | "HypergeometricU"
      )
      && args.iter().any(|a| !is_constant_wrt(a, var))
    {
      return true;
    }
    crate::syntax::expr_children(e)
      .into_iter()
      .any(|c| has_asymptotic_special(c, var))
  }
  if has_asymptotic_special(expr, var) {
    return gamma_product_series_at_infinity(expr, var, order);
  }
  let t = Expr::Identifier(format!("Global`{var}$inf"));
  let reciprocal = pow(t.clone(), Expr::Integer(-1));
  let substituted = crate::syntax::substitute_variable(expr, var, &reciprocal);

  // Negative powers of t have to be cleared before expanding about t == 0, or
  // the expansion divides by zero. Try progressively stronger normalizations
  // and keep the first that yields a series. PowerExpand comes last because it
  // assumes a positive base, which only holds as x runs to +Infinity.
  let normalize = |head: &str, e: &Expr| -> Result<Expr, InterpreterError> {
    crate::evaluator::evaluate_expr_to_expr(&call1(head, e.clone()))
  };
  let mut candidates = vec![normalize("Simplify", &substituted)?];
  let together = normalize("Together", &substituted)?;
  candidates.push(normalize("PowerExpand", &together)?);
  candidates.push(together);

  // Candidates that fail divide by zero along the way; those messages are an
  // artifact of the search, not of the user's expression.
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let mut series_args = None;
  for candidate in candidates {
    let inner = series_ast(&[
      candidate,
      Expr::List(
        vec![t.clone(), Expr::Integer(0), Expr::Integer(order)].into(),
      ),
    ])?;
    if let Expr::FunctionCall { name, args: sa } = &inner
      && name == "SeriesData"
      && sa.len() == 6
      // A coefficient list containing infinities means the expansion broke
      // down rather than converged.
      && !matches!(&sa[2], Expr::List(cs) if cs.iter().any(|c| {
        let r = expr_to_string(c);
        r.contains("Infinity") || r.contains("Indeterminate")
      }))
    {
      series_args = Some(sa.to_vec());
      break;
    }
  }
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  let Some(series_args) = series_args else {
    return Ok(None);
  };
  let mut rebased = series_args;
  rebased[0] = id_expr(var);
  rebased[1] = id_expr("Infinity");
  Ok(Some(call("SeriesData", rebased)))
}

// ---------------------------------------------------------------------------
// Asymptotic comparisons (Landau notation)
// ---------------------------------------------------------------------------

/// The answer to one asymptotic comparison. `Unknown` means the underlying
/// limit did not resolve, in which case the call stays unevaluated rather
/// than guessing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Verdict {
  True,
  False,
  Unknown,
}

impl Verdict {
  fn and(self, other: Self) -> Self {
    match (self, other) {
      // One definite `False` settles the conjunction even if the other side
      // never resolved.
      (Self::False, _) | (_, Self::False) => Self::False,
      (Self::True, Self::True) => Self::True,
      _ => Self::Unknown,
    }
  }

  fn into_expr(self) -> Option<Expr> {
    match self {
      Self::True => Some(bool_expr(true)),
      Self::False => Some(bool_expr(false)),
      Self::Unknown => None,
    }
  }
}

fn is_literal_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(r) if *r == 0.0)
}

/// True when the expression is a definite (non-symbolic) limit value, i.e. the
/// limit resolved to something we can decide on.
fn limit_resolved(e: &Expr) -> bool {
  !matches!(e, Expr::FunctionCall { name, .. }
    if name == "Limit" || name == "MaxLimit" || name == "MinLimit")
}

/// `f/g`, evaluated. `Limit` is much stronger on a canonicalized quotient
/// (`Sqrt[x]/x` resolves only once it has folded to `1/Sqrt[x]`), so the
/// division is put through the evaluator before the limit is taken.
fn ratio(f: &Expr, g: &Expr) -> Expr {
  let quotient = div2(f.clone(), g.clone());
  crate::evaluator::evaluate_expr_to_expr(&quotient).unwrap_or(quotient)
}

/// `f ∈ o(g)`: the ratio tends to zero.
fn little_o(
  f: &Expr,
  g: &Expr,
  rule: &Expr,
) -> Result<Verdict, InterpreterError> {
  // 0/0 is treated as satisfying every comparison, as wolframscript does.
  if is_literal_zero(f) {
    return Ok(Verdict::True);
  }
  if is_literal_zero(g) {
    return Ok(Verdict::False);
  }
  let l = limit_ast(&[ratio(f, g), rule.clone()])?;
  if !limit_resolved(&l) {
    return Ok(Verdict::Unknown);
  }
  Ok(if is_literal_zero(&l) {
    Verdict::True
  } else {
    Verdict::False
  })
}

/// `f ∈ O(g)`: the ratio stays bounded, i.e. `limsup |f/g| < Infinity`.
fn big_o(f: &Expr, g: &Expr, rule: &Expr) -> Result<Verdict, InterpreterError> {
  if is_literal_zero(f) {
    return Ok(Verdict::True);
  }
  if is_literal_zero(g) {
    return Ok(Verdict::False);
  }
  let abs_ratio = call1("Abs", ratio(f, g));
  // As with the quotient itself, `MaxLimit` sees much more of the structure
  // once `Abs` has been pushed through it (`Abs[1/Sin[x]]` → `1/Abs[Sin[x]]`).
  let abs_ratio =
    crate::evaluator::evaluate_expr_to_expr(&abs_ratio).unwrap_or(abs_ratio);
  let m = max_limit_ast(&[abs_ratio, rule.clone()])?;
  if !limit_resolved(&m) {
    return Ok(Verdict::Unknown);
  }
  if is_infinite_value(&m) {
    return Ok(Verdict::False);
  }
  // An indeterminate limit superior tells us nothing about boundedness.
  if matches!(&m, Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(Verdict::Unknown);
  }
  Ok(Verdict::True)
}

/// `f ~ g`: the ratio tends to one.
fn asymptotically_equivalent(
  f: &Expr,
  g: &Expr,
  rule: &Expr,
) -> Result<Verdict, InterpreterError> {
  if is_literal_zero(f) && is_literal_zero(g) {
    return Ok(Verdict::True);
  }
  if is_literal_zero(f) || is_literal_zero(g) {
    return Ok(Verdict::False);
  }
  let l = limit_ast(&[ratio(f, g), rule.clone()])?;
  if !limit_resolved(&l) {
    return Ok(Verdict::Unknown);
  }
  Ok(match &l {
    Expr::Integer(1) => Verdict::True,
    Expr::Real(r) if *r == 1.0 => Verdict::True,
    _ => Verdict::False,
  })
}

/// AsymptoticLess / AsymptoticLessEqual / AsymptoticGreater /
/// AsymptoticGreaterEqual / AsymptoticEqual / AsymptoticEquivalent —
/// `f ≺ g`, `f ⪯ g`, `f ≻ g`, `f ⪰ g`, `f ≍ g`, and `f ~ g` as the variable
/// approaches the limit point.
///
/// Each one is decided from `Limit` (or `MaxLimit`, for the `O`-style
/// relations) applied to `f/g`, so the coverage is exactly `Limit`'s. When the
/// limit does not resolve the call stays unevaluated instead of guessing; the
/// same goes for the multivariate `{x, …} -> {a, …}` form and for parametric
/// answers, which wolframscript reports as a `ConditionalExpression`.
pub fn asymptotic_comparison_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let original = || unevaluated(name, args);

  // A fourth argument is only allowed as options (`Assumptions -> …`); the
  // assumptions themselves are not used yet.
  if args.len() == 4 && !matches!(&args[3], Expr::Rule { .. } | Expr::List(_)) {
    return Ok(original());
  }

  let rule = &args[2];
  let Expr::Rule { pattern, .. } = rule else {
    crate::emit_message(&format!(
      "{}::lim: Limit specification {} is not of the form x -> x0.",
      name,
      expr_to_output(rule)
    ));
    return Ok(original());
  };
  // Only the single-variable form is decided here.
  if !matches!(&**pattern, Expr::Identifier(_)) {
    return Ok(original());
  }

  let (f, g) = (&args[0], &args[1]);
  let verdict = match name {
    "AsymptoticLess" => little_o(f, g, rule)?,
    "AsymptoticGreater" => little_o(g, f, rule)?,
    "AsymptoticLessEqual" => big_o(f, g, rule)?,
    "AsymptoticGreaterEqual" => big_o(g, f, rule)?,
    "AsymptoticEqual" => big_o(f, g, rule)?.and(big_o(g, f, rule)?),
    "AsymptoticEquivalent" => asymptotically_equivalent(f, g, rule)?,
    _ => Verdict::Unknown,
  };
  Ok(verdict.into_expr().unwrap_or_else(original))
}

/// `Series[f, {var, 0, order}]` for a rational function `f` of `var` with
/// rational coefficients, by dividing the coefficient lists of numerator
/// and denominator; None for anything else.
fn rational_function_series(f: &Expr, var: &str, order: i128) -> Option<Expr> {
  use num_bigint::BigInt;
  use num_traits::{One, Signed, Zero};
  type Q = (BigInt, BigInt);
  let norm = |n: BigInt, d: BigInt| -> Q {
    let g = crate::functions::math_ast::gcd_bigint(&n, &d);
    let (n, d) = if g.is_zero() {
      (n, d)
    } else {
      (n / &g, d / &g)
    };
    if d.is_negative() { (-n, -d) } else { (n, d) }
  };
  let eval = |head: &str, a: Vec<Expr>| {
    crate::evaluator::evaluate_function_call_ast(head, &a).ok()
  };
  let x = id_expr(var);
  let together = eval("Together", vec![f.clone()])?;
  let coeffs = |p: Expr| -> Option<Vec<Q>> {
    // Only a polynomial has its coefficient list: `CoefficientList` files a
    // non-polynomial part such as `Sqrt[1 + x^2]` under `x^0`.
    if !matches!(
      eval("PolynomialQ", vec![p.clone(), x.clone()]),
      Some(Expr::Identifier(ref t)) if t == "True"
    ) {
      return None;
    }
    let list = eval("CoefficientList", vec![p, x.clone()])?;
    let Expr::List(items) = &list else {
      return None;
    };
    items
      .iter()
      .map(crate::functions::math_ast::expr_to_big_rational)
      .collect()
  };
  let num = coeffs(eval("Numerator", vec![together.clone()])?)?;
  let den = coeffs(eval("Denominator", vec![together])?)?;
  // Leading zeros of the denominator are a pole of that order.
  let valuation = den.iter().position(|c| !c.0.is_zero())?;
  let den = &den[valuation..];
  if den.len() < 2 {
    // A polynomial (or a monomial pole): the generic path handles it.
    return None;
  }
  let terms = usize::try_from(order).ok()? + valuation + 1;
  let mut c: Vec<Q> = Vec::with_capacity(terms);
  for k in 0..terms {
    let (mut an, mut ad) = num
      .get(k)
      .cloned()
      .unwrap_or_else(|| (BigInt::zero(), BigInt::one()));
    for j in 1..=k.min(den.len() - 1) {
      let (bn, bd) = (&den[j].0 * &c[k - j].0, &den[j].1 * &c[k - j].1);
      (an, ad) = norm(&an * &bd - &bn * &ad, &ad * &bd);
    }
    c.push(norm(an * &den[0].1, ad * &den[0].0));
  }
  let first = c.iter().position(|v| !v.0.is_zero());
  let to_expr =
    |q: &Q| crate::functions::math_ast::make_rational_expr(&q.0, &q.1);
  // With no term up to the order, the remainder starts at the function's
  // own leading power when that is higher: `Series[x^3/(1 - x), {x, 0, 1}]`
  // is `SeriesData[x, 0, {}, 3, 3, 1]`.
  let mut order = order;
  if first.is_none()
    && let Some(lead) = num.iter().position(|v| !v.0.is_zero())
  {
    order = order.max(lead as i128 - valuation as i128 - 1);
  }
  let (nmin, list): (i128, Vec<Expr>) = match first {
    Some(i) => {
      let last = c.iter().rposition(|v| !v.0.is_zero())?;
      (
        i as i128 - valuation as i128,
        c[i..=last].iter().map(to_expr).collect(),
      )
    }
    None => (order + 1, Vec::new()),
  };
  Some(call(
    "SeriesData",
    vec![
      x,
      Expr::Integer(0),
      Expr::List(list.into()),
      Expr::Integer(nmin),
      Expr::Integer(order + 1),
      Expr::Integer(1),
    ],
  ))
}

#[cfg(test)]
mod antiderivative_check_tests {
  use super::antiderivative_is_contradicted;

  fn parse(s: &str) -> crate::syntax::Expr {
    crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::string_to_expr(s).unwrap(),
    )
    .unwrap()
  }

  fn contradicted(f: &str, primitive: &str) -> bool {
    antiderivative_is_contradicted(&parse(f), &parse(primitive), "x")
  }

  #[test]
  fn rejects_wrong_primitives() {
    assert!(contradicted("1/(x^2*Sqrt[4 + x^2])", "0"));
    assert!(contradicted(
      "1/(x*(1 + x)*(3 + 2*x))",
      "Log[x]/3 - Log[1 + x]"
    ));
    // Free parameters are sampled too.
    assert!(contradicted("1/(x^2*Sqrt[a + b*x^2])", "0"));
  }

  #[test]
  fn accepts_correct_primitives() {
    assert!(!contradicted(
      "1/(x^2*Sqrt[4 + x^2])",
      "-Sqrt[4 + x^2]/(4*x)"
    ));
    assert!(!contradicted("1/(x^2 + a)", "ArcTan[x/Sqrt[a]]/Sqrt[a]"));
    // Complex values off the real domain still agree.
    assert!(!contradicted("1/Sqrt[1 - x^2]", "ArcSin[x]"));
    assert!(!contradicted("Log[x - 3]", "(x - 3)*Log[x - 3] - x"));
  }

  #[test]
  fn inconclusive_checks_keep_the_result() {
    // An unknown function cannot be evaluated numerically.
    assert!(!contradicted("f[x]", "g[x]"));
  }
}
