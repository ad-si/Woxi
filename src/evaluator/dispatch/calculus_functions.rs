use super::*;
use crate::syntax::string_to_expr;

/// Check if the result of differentiation contains a
/// `Derivative[...][func_name][...]` pattern (as CurriedCall),
/// indicating the derivative couldn't be fully resolved.
fn contains_unresolved_derivative(expr: &Expr, func_name: &str) -> bool {
  match expr {
    // Match CurriedCall { func: CurriedCall { func: FunctionCall("Derivative", _), args: [Identifier(func_name)] }, args: _ }
    Expr::CurriedCall { func, args } => {
      let is_derivative_of_func = matches!(
        func.as_ref(),
        Expr::CurriedCall {
          func: inner_func,
          args: inner_args,
        } if matches!(inner_func.as_ref(), Expr::FunctionCall { name, .. } if name == "Derivative")
          && inner_args.iter().any(|a| matches!(a, Expr::Identifier(id) if id == func_name))
      );
      is_derivative_of_func
        || contains_unresolved_derivative(func, func_name)
        || args
          .iter()
          .any(|a| contains_unresolved_derivative(a, func_name))
    }
    Expr::FunctionCall { args, .. } | Expr::List(args) => args
      .iter()
      .any(|a| contains_unresolved_derivative(a, func_name)),
    Expr::BinaryOp { left, right, .. } => {
      contains_unresolved_derivative(left, func_name)
        || contains_unresolved_derivative(right, func_name)
    }
    Expr::UnaryOp { operand, .. } => {
      contains_unresolved_derivative(operand, func_name)
    }
    _ => false,
  }
}

/// Build the right-nested multiplication chain that wolframscript prints for
/// `Derivative[n][# ^ k &]` and the multivariate analogs. For n > k the
/// function collapses to `0`. For n <= k the chain has n integer factors
/// `k * (k-1) * … * (k-n+1)` wrapping the residual power: `1` when
/// `k - n == 0`, `var_expr` when `k - n == 1`, and `var_expr^(k-n)` otherwise.
pub fn build_var_power_derivative_chain(
  var_expr: &Expr,
  k: i128,
  n: i128,
) -> Option<Expr> {
  if n < 0 {
    return None;
  }
  if n > k {
    return Some(Expr::Integer(0));
  }
  let dn = k - n;
  let (mut result, start) = if dn == 0 {
    // The innermost factor is the literal `1` from `(k-n+1) * var^0`. The
    // chain ends with that 1 directly — no separate var factor remains.
    if n == 0 {
      return Some(Expr::Integer(1));
    }
    (Expr::Integer(1), n - 1)
  } else {
    let inner_var = if dn == 1 {
      var_expr.clone()
    } else {
      pow2(var_expr.clone(), Expr::Integer(dn))
    };
    if n == 0 {
      return Some(inner_var);
    }
    // Innermost numeric factor is `(dn + 1) = k - n + 1`.
    (times2(Expr::Integer(dn + 1), inner_var), n - 1)
  };
  // Wrap with the remaining numerics k, k-1, …, k-n+2 from outside in.
  for i in (0..start).rev() {
    let factor = k - i;
    result = times2(Expr::Integer(factor), result);
  }
  Some(result)
}

/// Try to factor `expr` as `c * var^p` where `c` is constant in `var` and `p`
/// is a positive integer. Returns `(c, p)` on success. The traversal walks
/// `BinaryOp::Times` and `Times[…]` factor structures without flattening, so
/// already-built right-nested chains stay intact.
pub fn extract_var_power_factor(
  expr: &Expr,
  var: &str,
) -> Option<(Expr, i128)> {
  use crate::functions::calculus_ast::is_constant_wrt;

  // `var` (i.e. `var^1`).
  if matches!(expr, Expr::Identifier(s) if s == var) {
    return Some((Expr::Integer(1), 1));
  }

  // `var^p` for positive integer `p`.
  let power_parts = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    _ => None,
  };
  if let Some((base, exp)) = power_parts
    && matches!(base, Expr::Identifier(s) if s == var)
    && let Expr::Integer(p) = exp
    && *p > 0
  {
    return Some((Expr::Integer(1), *p));
  }

  // `BinaryOp::Times` — descend into one side that depends on `var`, keep the
  // other side as part of the constant factor.
  if let Expr::BinaryOp {
    op: BinaryOperator::Times,
    left,
    right,
  } = expr
  {
    let l_const = is_constant_wrt(left, var);
    let r_const = is_constant_wrt(right, var);
    if l_const == r_const {
      return None; // both depend or both constant — can't isolate a single var^p
    }
    let (var_side, const_side) = if l_const {
      (right.as_ref(), left.as_ref())
    } else {
      (left.as_ref(), right.as_ref())
    };
    let (sub_factor, p) = extract_var_power_factor(var_side, var)?;
    let factor = if matches!(sub_factor, Expr::Integer(1)) {
      const_side.clone()
    } else if l_const {
      times2(const_side.clone(), sub_factor)
    } else {
      times2(sub_factor, const_side.clone())
    };
    return Some((factor, p));
  }

  // `FunctionCall["Times", […]]` — same idea with the flattened arg list.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
  {
    let mut const_factors: Vec<Expr> = Vec::new();
    let mut var_p: Option<i128> = None;
    for a in args {
      if is_constant_wrt(a, var) {
        const_factors.push(a.clone());
      } else if let Some((sub, p)) = extract_var_power_factor(a, var) {
        if !matches!(sub, Expr::Integer(1)) {
          const_factors.push(sub);
        }
        if var_p.is_some() {
          return None;
        }
        var_p = Some(p);
      } else {
        return None;
      }
    }
    let p = var_p?;
    let factor = match const_factors.len() {
      0 => Expr::Integer(1),
      1 => const_factors.into_iter().next().unwrap(),
      _ => times(const_factors),
    };
    return Some((factor, p));
  }

  None
}

/// Apply `Derivative[order][value][point]` for a `value` that is not a
/// symbol: the `InterpolatingFunction` that `y'[t] /. NDSolve[…]` splices in,
/// a pure function, or anything else whose derivative is itself applicable.
/// Returns `None` when no applicable derivative can be formed, so the caller
/// falls back to the symbolic paths.
fn apply_derivative_of_value(
  order: &Expr,
  value: &Expr,
  point: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let derivative = match evaluate_expr_to_expr(&Expr::CurriedCall {
    func: Box::new(call1("Derivative", order.clone())),
    args: vec![value.clone()],
  }) {
    Ok(d) => d,
    Err(e) => return Some(Err(e)),
  };
  // Only an applicable derivative is worth applying; anything else — above
  // all the unevaluated `Derivative[order][value]` itself — would flatten
  // straight back into this branch.
  let applicable = matches!(
    &derivative,
    Expr::Function { .. } | Expr::NamedFunction { .. }
  ) || matches!(
    &derivative,
    Expr::FunctionCall { name, .. } if name == "InterpolatingFunction"
  );
  if !applicable {
    return None;
  }
  Some(evaluate_expr_to_expr(&Expr::CurriedCall {
    func: Box::new(derivative),
    args: vec![point.clone()],
  }))
}

/// The `n`-th derivative of `func_name` as an expression in the symbol
/// `dummy`: `func_name[dummy]` is evaluated first, so a user definition
/// (`f[x_] := InterpolatingPolynomial[data, x]`) is differentiated through
/// what it computes. `None` when no symbolic derivative results (an
/// undefined `f`, or one whose rules do not fire on a symbol).
fn derivative_in_dummy(
  func_name: &str,
  n: usize,
  dummy: &str,
) -> Option<Result<Expr, InterpreterError>> {
  let key = (func_name.to_string(), n, dummy.to_string());
  let epoch = crate::epoch::current_epoch();
  if let Some(cached) = DERIVATIVES_IN_DUMMY.with(|c| {
    c.borrow()
      .get(&key)
      .filter(|(at, _)| *at == epoch)
      .map(|(_, d)| d.clone())
  }) {
    return cached.map(Ok);
  }
  let effects = crate::epoch::side_effect_count();
  let result = derivative_in_dummy_uncached(func_name, n, dummy);
  // Only a derivative taken without changing any definition or producing
  // a message can be reused: reading it again must not skip either.
  if crate::epoch::current_epoch() == epoch
    && crate::epoch::side_effect_count() == effects
    && !matches!(result, Some(Err(_)))
  {
    let value = result.as_ref().map(|r| r.as_ref().unwrap().clone());
    DERIVATIVES_IN_DUMMY.with(|c| {
      let mut cache = c.borrow_mut();
      if cache.len() >= DERIVATIVE_CACHE_LEN {
        cache.retain(|_, (at, _)| *at == epoch);
      }
      cache.insert(key, (epoch, value));
    });
  }
  result
}

/// How many derivatives [`DERIVATIVES_IN_DUMMY`] holds before the ones of
/// earlier epochs are dropped.
const DERIVATIVE_CACHE_LEN: usize = 256;

type DerivativeCache =
  std::collections::HashMap<(String, usize, String), (u64, Option<Expr>)>;

thread_local! {
  /// The derivatives [`derivative_in_dummy`] took, with the definitions
  /// epoch they were taken at (see `crate::epoch`). While the epoch stands
  /// still the same `f'` evaluates to the same derivative, so a plot
  /// sampling `f'[s]` at hundreds of points differentiates `f` only once —
  /// as Wolfram, whose `Derivative[1][f]` is a pure function built once.
  static DERIVATIVES_IN_DUMMY: std::cell::RefCell<DerivativeCache> =
    std::cell::RefCell::new(std::collections::HashMap::new());
}

fn derivative_in_dummy_uncached(
  func_name: &str,
  n: usize,
  dummy: &str,
) -> Option<Result<Expr, InterpreterError>> {
  let call = Expr::FunctionCall {
    name: func_name.to_string(),
    args: vec![id_expr(dummy)].into(),
  };
  // A built-in that takes more arguments (`BesselJ'[x]`) is only probed.
  let evaluated = if crate::evaluator::functions::is_builtin_symbol(func_name) {
    crate::quietly(|| evaluate_expr_to_expr(&call))
  } else {
    evaluate_expr_to_expr(&call)
  };
  let mut deriv = evaluated.unwrap_or(call);
  for _ in 0..n {
    deriv =
      crate::functions::calculus_ast::differentiate_expr(&deriv, dummy).ok()?;
    if contains_unresolved_derivative(&deriv, func_name) {
      return None;
    }
  }
  Some(evaluate_expr_to_expr(&deriv))
}

/// The `n`-th derivative of the function `func_name` at `x0` from its
/// values alone: the central difference of order `n` with step `h`,
/// extrapolated to `h -> 0` (Ridders' method — the error is a series in
/// `h^2`, so each halving of `h` removes one more term).
fn numeric_derivative(func_name: &str, n: usize, x0: f64) -> Option<f64> {
  let f = |x: f64| -> Option<f64> {
    let v =
      crate::evaluator::evaluate_function_call_ast(func_name, &[Expr::Real(x)])
        .ok()?;
    crate::functions::math_ast::try_eval_to_f64(&v).filter(|v| v.is_finite())
  };
  let binom = |n: usize, k: usize| -> f64 {
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
  };
  let difference = |h: f64| -> Option<f64> {
    let mut sum = 0.0;
    for k in 0..=n {
      let offset = (n as f64 / 2.0 - k as f64) * h;
      let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
      sum += sign * binom(n, k) * f(x0 + offset)?;
    }
    Some(sum / h.powi(n as i32))
  };
  const STEPS: usize = 10;
  let mut h = 0.1 * x0.abs().max(1.0);
  let mut table: Vec<Vec<f64>> = Vec::with_capacity(STEPS);
  let mut best = f64::NAN;
  let mut best_err = f64::INFINITY;
  for i in 0..STEPS {
    let mut row = vec![difference(h)?];
    let mut factor = 1.0;
    for j in 1..=i {
      factor *= 4.0;
      let value = (factor * row[j - 1] - table[i - 1][j - 1]) / (factor - 1.0);
      let err = (value - row[j - 1])
        .abs()
        .max((value - table[i - 1][j - 1]).abs());
      if err <= best_err {
        best_err = err;
        best = value;
      }
      row.push(value);
    }
    // Stop once the extrapolation starts to lose accuracy.
    if i > 0 && (row[i] - table[i - 1][i - 1]).abs() >= 2.0 * best_err {
      break;
    }
    table.push(row);
    h /= 2.0;
  }
  best.is_finite().then_some(best)
}

/// Whether `e` is a number: an order in `Derivative[n1, n2, …]`, not a
/// function to differentiate.
pub(crate) fn is_derivative_order(e: &Expr) -> bool {
  matches!(
    e,
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
  ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
    // (The orders for the elements of a list: `Derivative[1, {0, 0}]`.)
    || matches!(e, Expr::List(orders)
      if !orders.is_empty() && orders.iter().all(is_derivative_order))
}

/// An unevaluated derivative as the Wolfram Language holds it. The operator
/// form `Derivative[n][f][x]` is flattened to `Derivative[n, f, x]` while it
/// evaluates; what is left over is curried back, `Derivative[1][f][x]` (and
/// `Derivative[1][f]`), so its head is `Derivative[1][f]` and its length 1.
/// A number in the second slot belongs to a multi-index `Derivative[1, 0]`,
/// which stays as it is.
fn curried_derivative(args: &[Expr]) -> Expr {
  if !(2..=3).contains(&args.len())
    || !is_derivative_order(&args[0])
    || is_derivative_order(&args[1])
  {
    return unevaluated("Derivative", args);
  }
  let operator = Expr::CurriedCall {
    func: Box::new(call1("Derivative", args[0].clone())),
    args: vec![args[1].clone()],
  };
  match args.get(2) {
    Some(point) => Expr::CurriedCall {
      func: Box::new(operator),
      args: vec![point.clone()],
    },
    None => operator,
  }
}

/// Whether the call of `name` with `count` arguments is the list of its
/// calls on the entries of a list as first argument.
fn maps_over_first_list(name: &str, count: usize) -> bool {
  match name {
    "SumConvergence" | "SeriesCoefficient" => count == 2,
    "LaplaceTransform"
    | "InverseLaplaceTransform"
    | "MellinTransform"
    | "InverseMellinTransform"
    | "FourierSequenceTransform"
    | "FourierCoefficient"
    | "FourierSinCoefficient"
    | "FourierCosCoefficient"
    | "ZTransform"
    | "InverseZTransform"
    | "GeneratingFunction"
    | "ExponentialGeneratingFunction" => count == 3,
    "FourierTransform"
    | "InverseFourierTransform"
    | "FourierSinTransform"
    | "FourierCosTransform"
    | "InverseFourierSinTransform"
    | "InverseFourierCosTransform" => count >= 3,
    "Convolve" => count == 4,
    _ => false,
  }
}

/// Whether a function without a definition of its own occurs in `e`.
fn has_unknown_function(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. }
    if !crate::evaluator::functions::is_builtin_symbol(name))
    || crate::functions::dsolve_tools::mentions_head(e, "Derivative")
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(has_unknown_function)
}

/// A transform of a sequence without a value of its own is still linear:
/// the sum of the transforms of its terms, constants in front.
fn with_machine_numbers(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !crate::syntax::contains_inexact(&args[0])
    || crate::functions::predicate_ast::is_complex_number(&args[0])
  {
    return None;
  }
  let eval = |head: &str, a: Vec<Expr>| {
    crate::evaluator::evaluate_function_call_ast(head, &a)
  };
  let exact =
    eval("Rationalize", vec![args[0].clone(), Expr::Integer(0)]).ok()?;
  if crate::syntax::contains_inexact(&exact) {
    return None;
  }
  let value = eval(name, vec![exact, args[1].clone(), args[2].clone()]).ok()?;
  (!crate::functions::dsolve_tools::mentions_head(&value, name)).then(|| {
    let value = crate::evaluator::evaluate_expr_to_expr(&value)?;
    eval("N", vec![value])
  })
}

/// The transform of a polynomial, a sum with fractions, as one fraction:
/// `(E^x (1 + 2 x))/2`.
fn over_common_denominator(args: &[Expr], value: Expr) -> Expr {
  let of_polynomial = matches!(&args[1], Expr::Identifier(n)
    if crate::functions::polynomial_ast::is_polynomial(&args[0], n));
  if !of_polynomial {
    return value;
  }
  fn has_fraction(e: &Expr, inside: bool) -> bool {
    match e {
      Expr::FunctionCall { name, .. } if name == "Rational" => inside,
      Expr::FunctionCall { name, args } if name == "Plus" => {
        args.iter().any(|a| has_fraction(a, true))
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().any(|a| has_fraction(a, inside))
      }
      _ => false,
    }
  }
  if !has_fraction(&value, false) {
    return value;
  }
  crate::evaluator::evaluate_function_call_ast(
    "Together",
    std::slice::from_ref(&value),
  )
  .unwrap_or(value)
}

fn transform_by_terms(
  name: &str,
  args: &[Expr],
  result: Expr,
) -> Result<Expr, InterpreterError> {
  let [sequence, Expr::Identifier(index), point] = args else {
    return Ok(result);
  };
  if !matches!(&result, Expr::FunctionCall { name: head, .. } if head == name)
    || !matches!(point, Expr::Identifier(_))
    || (!has_unknown_function(sequence) && has_infinite_term(sequence, index))
  {
    return Ok(result);
  }
  let transform = |e: Expr| {
    crate::evaluator::evaluate_function_call_ast(
      name,
      &[e, args[1].clone(), point.clone()],
    )
  };
  let terms =
    crate::functions::polynomial_ast::collect_additive_terms(sequence);
  if terms.len() > 1 {
    let parts = terms
      .into_iter()
      .map(transform)
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_expr_to_expr(&plus(parts));
  }
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(sequence);
  // `a^n f[n]` scales the argument.
  if name != "ExponentialGeneratingFunction"
    && factors.len() > 1
    && let Some((i, base)) = factors.iter().enumerate().find_map(|(i, f)| {
      crate::functions::symbolic_sums::as_power(f)
        .filter(|(base, exponent)| {
          !depends_on(base, index)
            && matches!(exponent, Expr::Identifier(n) if n == index)
        })
        .map(|(base, _)| (i, base))
    })
  {
    let mut rest = factors.clone();
    rest.remove(i);
    let of_rest =
      transform(crate::evaluator::evaluate_expr_to_expr(&times(rest))?)?;
    let Expr::Identifier(at) = point else {
      return Ok(result);
    };
    let scaled = if name == "ZTransform" {
      div2(point.clone(), base)
    } else {
      times2(base, point.clone())
    };
    return crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_variable(&of_rest, at, &scaled),
    );
  }
  let (constant, moving): (Vec<Expr>, Vec<Expr>) = factors
    .into_iter()
    .partition(|factor| !depends_on(factor, index));
  if constant.is_empty() || moving.is_empty() {
    return Ok(result);
  }
  let rest =
    transform(crate::evaluator::evaluate_expr_to_expr(&times(moving))?)?;
  crate::evaluator::evaluate_expr_to_expr(&times2(times(constant), rest))
}

/// Whether one of the first terms of `sequence` is infinite.
fn has_infinite_term(sequence: &Expr, index: &str) -> bool {
  (0..=100).any(|n| {
    let term =
      crate::syntax::substitute_variable(sequence, index, &Expr::Integer(n));
    crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&term)).is_ok_and(
      |value| {
        crate::functions::calculus_ast::is_nonfinite_result(&value)
          && !matches!(&value, Expr::Identifier(s) if s == "Indeterminate")
      },
    )
  })
}

/// A transform of a sequence that is left as it is because one of its terms
/// is infinite reports that (`name::infy`).
fn report_infinite_term(name: &str, args: &[Expr], result: &Expr) {
  let [sequence, Expr::Identifier(index), _] = args else {
    return;
  };
  if !matches!(result, Expr::FunctionCall { name: head, .. } if head == name)
    || !depends_on(sequence, index)
    || crate::functions::calculus_ast::is_nonfinite_result(result)
  {
    return;
  }
  if has_infinite_term(sequence, index) {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!("{name}::infy: Infinite expression {{}} encountered."),
      &[&div2(Expr::Integer(1), Expr::Integer(0))],
    ));
  }
}

pub fn dispatch_calculus_functions(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // These map over a list of expressions in the first argument.
  if let Some(Expr::List(items)) = args.first()
    && maps_over_first_list(name, args.len())
    && (name != "SeriesCoefficient" || matches!(&args[1], Expr::List(_)))
  {
    let mapped: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut call_args = args.to_vec();
        call_args[0] = item.clone();
        crate::evaluator::evaluate_function_call_ast(name, &call_args)
      })
      .collect();
    return Some(mapped.map(|items| Expr::List(items.into())));
  }
  match name {
    "Derivative" if args.len() == 3 => {
      // `Derivative[n][f][x]` reaches us flattened to `Derivative[n, f, x]`.
      // When `f` is an applicable value rather than a symbol — most commonly
      // an `InterpolatingFunction` substituted in by `y'[t] /. NDSolve[…]` —
      // build `Derivative[n][f]` and apply the result to the point. A middle
      // argument that is a number belongs to the multi-index form
      // `Derivative[n1, n2][f]`, which flattens the same way and must not be
      // read as a function to differentiate.
      if matches!(&args[0], Expr::Integer(_))
        && matches!(
          &args[1],
          Expr::FunctionCall { .. }
            | Expr::CurriedCall { .. }
            | Expr::Function { .. }
            | Expr::NamedFunction { .. }
        )
        && let Some(value) =
        apply_derivative_of_value(&args[0], &args[1], &args[2])
      {
        return Some(value);
      }
      if let (Expr::Integer(n), Expr::Identifier(func_name)) =
        (&args[0], &args[1])
      {
        let dummy = "__derivative_var__";
        match derivative_in_dummy(func_name, *n as usize, dummy) {
          Some(Ok(deriv)) => {
            let substituted =
              crate::syntax::substitute_variable(&deriv, dummy, &args[2]);
            return Some(evaluate_expr_to_expr(&substituted));
          }
          Some(Err(e)) => return Some(Err(e)),
          None => {}
        }
        // No symbolic derivative (a `_?NumericQ` rule): at an inexact
        // point it is computed numerically, as Wolfram does.
        if let Expr::Real(x0) = &args[2]
          && *n >= 1
          && let Some(v) = numeric_derivative(func_name, *n as usize, *x0)
        {
          return Some(Ok(Expr::Real(v)));
        }
      }
      return Some(Ok(curried_derivative(args)));
    }
    "Derivative" if args.len() == 2 => {
      // Derivative[m][Derivative[n][f]] → Derivative[m + n][f]
      // (composition of single-variable derivatives sums the orders).
      // The inner Derivative reaches us flattened as
      // FunctionCall(Derivative, [n, f]) — applying Derivative[m][...]
      // to it currys to (m, FunctionCall(Derivative, [n, f])).
      if let (
        Expr::Integer(m),
        Expr::FunctionCall {
          name: inner_name,
          args: inner_args,
        },
      ) = (&args[0], &args[1])
        && inner_name == "Derivative"
        && inner_args.len() == 2
        && let Expr::Integer(n) = &inner_args[0]
      {
        return Some(Ok(Expr::CurriedCall {
          func: Box::new(call("Derivative", vec![Expr::Integer(*m + *n)])),
          args: vec![inner_args[1].clone()],
        }));
      }
      // `Derivative[n][expr]` where `expr` is not an identifier or pure
      // function (e.g. a String, FunctionCall like `h[1]`, etc.) keeps the
      // curried form unchanged in Wolfram, since there is no symbolic
      // derivative rule for such heads. Returning the CurriedCall avoids
      // collapsing to `Derivative[n, expr]` which would lose the AST shape
      // wolframscript preserves. Skip Integer/BigInteger arg shapes — those
      // belong to the multi-index `Derivative[n1, n2]` form, which is
      // unrelated to applying a derivative to a value.
      if !matches!(
        &args[1],
        Expr::Identifier(_)
          | Expr::Function { .. }
          | Expr::Integer(_)
          | Expr::BigInteger(_)
      ) && !is_derivative_order(&args[1])
        && !matches!((&args[0], &args[1]),
          (Expr::Integer(..0), Expr::NamedFunction { params, .. })
            if params.len() == 1)
      {
        return Some(Ok(Expr::CurriedCall {
          func: Box::new(call1("Derivative", args[0].clone())),
          args: vec![args[1].clone()],
        }));
      }
      // Derivative[n][f] → compute the nth derivative symbolically
      // and return as a pure function body&
      // A negative order is that many indefinite integrals:
      // `Derivative[-1][Sin]` is `-Cos[#1] &`. One that does not come out
      // in closed form keeps the derivative unevaluated.
      if let Expr::Integer(n) = &args[0]
        && *n < 0
        && let Expr::NamedFunction {
          params,
          body,
          bracketed,
        } = &args[1]
        && let [parameter] = &params[..]
      {
        let mut integral = body.as_ref().clone();
        for _ in 0..n.unsigned_abs() {
          integral = match crate::evaluator::evaluate_function_call_ast(
            "Integrate",
            &[integral, id_expr(parameter)],
          ) {
            Ok(value) => value,
            Err(e) => return Some(Err(e)),
          };
          if crate::evaluator::limit_reached()
            || crate::functions::dsolve_tools::mentions_head(
              &integral,
              "Integrate",
            )
          {
            return Some(Ok(curried_derivative(args)));
          }
        }
        return Some(Ok(Expr::NamedFunction {
          params: params.clone(),
          body: Box::new(integral),
          bracketed: *bracketed,
        }));
      }
      if let Expr::Integer(n) = &args[0]
        && *n < 0
        && matches!(&args[1], Expr::Identifier(_) | Expr::Function { .. })
      {
        let dummy = "__d_slot__";
        let mut body = match &args[1] {
          Expr::Identifier(func_name) => call1(func_name, id_expr(dummy)),
          function => Expr::CurriedCall {
            func: Box::new(function.clone()),
            args: vec![id_expr(dummy)],
          },
        };
        body = match crate::evaluator::evaluate_expr_to_expr(&body) {
          Ok(value) => value,
          Err(e) => return Some(Err(e)),
        };
        for _ in 0..n.unsigned_abs() {
          if crate::evaluator::limit_reached() {
            return Some(Ok(curried_derivative(args)));
          }
          body = match crate::evaluator::evaluate_function_call_ast(
            "Integrate",
            &[body, id_expr(dummy)],
          ) {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
          };
          if crate::functions::dsolve_tools::mentions_head(&body, "Integrate") {
            return Some(Ok(curried_derivative(args)));
          }
        }
        return Some(Ok(Expr::Function {
          body: Box::new(crate::syntax::substitute_variable(
            &body,
            dummy,
            &Expr::Slot(1),
          )),
        }));
      }
      if let Expr::Integer(n) = &args[0]
        && *n >= 0
      {
        let n = *n as usize;
        if let Expr::Identifier(func_name) = &args[1] {
          // Differentiate in a dummy variable, then replace it with Slot[1].
          let dummy = "__d_slot__";
          match derivative_in_dummy(func_name, n, dummy) {
            Some(Ok(deriv)) => {
              let with_slot = crate::syntax::substitute_variable(
                &deriv,
                dummy,
                &Expr::Slot(1),
              );
              // (A slot has another place in products than the variable.)
              let sorted = crate::quietly(|| {
                crate::evaluator::evaluate_expr_to_expr(&with_slot)
              })
              .unwrap_or(with_slot);
              return Some(Ok(Expr::Function {
                body: Box::new(sorted),
              }));
            }
            Some(Err(e)) => return Some(Err(e)),
            None => {}
          }
        }
        // Handle pure function: Derivative[n][body&] — the one-slot case of
        // the multi-index `Derivative[n1, …, nk][body &]`.
        if let Expr::Function { body } = &args[1]
          && let Some(result) =
            crate::evaluator::function_application::differentiate_function_body(
              body,
              &[n as i128],
            )
        {
          return Some(Ok(Expr::Function {
            body: Box::new(result),
          }));
        }
      }
      return Some(Ok(curried_derivative(args)));
    }
    "Derivative" if args.len() == 1 => {
      return Some(Ok(unevaluated("Derivative", args)));
    }
    // D[f] is f itself: the derivative with respect to no variables.
    "D" if args.len() == 1 => {
      return Some(Ok(args[0].clone()));
    }
    // A derivative of what is indeterminate is so as well.
    "D" | "Dt"
      if matches!(args.first(), Some(Expr::Identifier(s))
        if s == "Indeterminate") =>
    {
      return Some(Ok(id_expr("Indeterminate")));
    }
    // D and Dt thread over the sides of a rule.
    "D" | "Dt"
      if args.len() >= 2 - usize::from(name == "Dt")
        && matches!(&args[0], Expr::Rule { .. } | Expr::RuleDelayed { .. }) =>
    {
      let (lhs, rhs, delayed) = match &args[0] {
        Expr::Rule {
          pattern,
          replacement,
        } => (pattern, replacement, false),
        Expr::RuleDelayed {
          pattern,
          replacement,
        } => (pattern, replacement, true),
        _ => unreachable!(),
      };
      let side = |e: &Expr| {
        let mut call = vec![e.clone()];
        call.extend(args[1..].iter().cloned());
        crate::evaluator::evaluate_function_call_ast(name, &call)
      };
      let (l, r) = match (side(lhs), side(rhs)) {
        (Ok(l), Ok(r)) => (Box::new(l), Box::new(r)),
        (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
      };
      return Some(Ok(if delayed {
        Expr::RuleDelayed {
          pattern: l,
          replacement: r,
        }
      } else {
        Expr::Rule {
          pattern: l,
          replacement: r,
        }
      }));
    }
    "D" if args.len() >= 2 => {
      return Some(crate::functions::calculus_ast::d_ast(args));
    }
    // Dt threads over a list in its first argument.
    "Dt" if matches!(args, [Expr::List(_)]) => {
      let Expr::List(items) = &args[0] else {
        unreachable!()
      };
      let mut out = Vec::with_capacity(items.len());
      for item in items {
        let mut call = vec![item.clone()];
        call.extend(args[1..].iter().cloned());
        match crate::evaluator::evaluate_function_call_ast("Dt", &call) {
          Ok(r) => out.push(r),
          Err(e) => return Some(Err(e)),
        }
      }
      return Some(Ok(Expr::List(out.into())));
    }
    "Dt" if args.len() == 1 => {
      return Some(crate::functions::calculus_ast::dt_total_differential_ast(
        args,
      ));
    }
    "Dt" if args.len() >= 2 => {
      return Some(crate::functions::calculus_ast::dt_ast(args));
    }
    // Coordinates are different from each other, and no numbers.
    "Curl" | "Div" | "Grad" | "Laplacian"
      if matches!(args.get(1), Some(Expr::List(vars))
        if vars.iter().enumerate().any(|(i, v)| {
          matches!(v, Expr::Identifier(s) if s == "I")
            || vars[..i].iter().any(|w| crate::evaluator::expr_equal(v, w))
        })) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "Curl" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::calculus_ast::curl_ast(args));
    }
    "FrenetSerretSystem" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::calculus_ast::frenet_serret_system_ast(
        args,
      ));
    }
    "Grad" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::calculus_ast::grad_ast(args));
    }
    "Laplacian" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::calculus_ast::laplacian_ast(args));
    }
    // A scalar (what is no list) has no divergence over a list of
    // variables.
    "Div"
      if args.len() == 2
        && matches!(&args[1], Expr::List(_))
        && !matches!(&args[0], Expr::List(_))
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "SparseArray") =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Div::sclr: The scalar expression ",
        &args[0],
        " does not have a divergence.",
      ));
      return Some(Ok(unevaluated("Div", args)));
    }
    "Div" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::calculus_ast::div_ast(args));
    }
    "Wronskian" if args.len() == 2 => {
      return Some(crate::functions::calculus_ast::wronskian_ast(args));
    }
    // Nothing is integrated or taken to a limit under assumptions that
    // cannot hold.
    "Integrate" | "Limit"
      if args.len() >= 3
        && args[2..].iter().any(|a| {
          matches!(a, Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(o)
              if o == "Assumptions"))
        })
        && crate::functions::assumption_conflicts::report_conflicting_assumptions(name, args) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    // A call such as `f'[t]` is a variable like any other.
    "Integrate"
      if args.len() == 2
        && let Some(variable) = match &args[1] {
          Expr::List(range) => range.first(),
          one => Some(one),
        }
        && matches!(variable, Expr::CurriedCall { .. }) =>
    {
      let symbol = id_expr("System`Private`variable");
      let plain: Vec<Expr> = args
        .iter()
        .map(|a| {
          crate::functions::calculus_ast::replace_subexpr_simple(
            a, variable, &symbol,
          )
        })
        .collect();
      let value =
        match crate::evaluator::evaluate_function_call_ast(name, &plain) {
          Ok(value) => value,
          Err(e) => return Some(Err(e)),
        };
      if crate::functions::dsolve_tools::mentions_head(&value, "Integrate") {
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(crate::evaluator::evaluate_expr_to_expr(
        &crate::functions::calculus_ast::replace_subexpr_simple(
          &value, &symbol, variable,
        ),
      ));
    }
    "Integrate" if args.len() >= 2 => {
      return Some(
        crate::functions::calculus_ast::integrate_ast(args)
          .map(|integral| match args {
            [f, Expr::Identifier(var)] => {
              crate::functions::integrate_symmetric_logs::with_symmetric_logs(
                f, var, &integral,
              )
              .unwrap_or(integral)
            }
            [f, Expr::List(range)] => {
              crate::functions::integrate_symmetric_logs::with_one_log(
                f, range, &integral,
              )
              .unwrap_or(integral)
            }
            _ => integral,
          })
          .and_then(without_constant_factors)
          .and_then(|value| inexact_logarithms(args, value))
          .map(without_zero_constant),
      );
    }
    "NIntegrate`GaussRuleData" if args.len() == 2 => {
      return Some(crate::functions::calculus_ast::gauss_rule_data_ast(args));
    }
    "NIntegrate" if args.len() >= 2 => {
      let result = crate::functions::calculus_ast::nintegrate_ast(args);
      // No number could be had of the integrand.
      if let Err(InterpreterError::EvaluationError(text)) = &result
        && text.starts_with("NIntegrate: failed to converge")
        && let Expr::List(range) = &args[1]
        && let [_, low, high, ..] = &range[..]
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "NIntegrate::inumr: The integrand {} has evaluated to non-numerical \
           values for all sampling points in the region with boundaries {}.",
          &[
            &args[0],
            &Expr::List(
              vec![Expr::List(vec![low.clone(), high.clone()].into())].into(),
            ),
          ],
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(result);
    }
    "Limit" if args.len() >= 2 => {
      return Some(crate::functions::calculus_ast::limit_call_ast(args));
    }
    // (Assumptions, in place or in a list, do not change a residue.)
    "Residue"
      if args.len() >= 2
        && args[2..].iter().all(|a| match a {
          Expr::List(options) => {
            options.iter().all(crate::syntax::is_rule_expr)
          }
          option => crate::syntax::is_rule_expr(option),
        }) =>
    {
      let result = crate::functions::calculus_ast::residue_ast(&args[..2]);
      return Some(result.map(|r| match &r {
        Expr::FunctionCall { name, .. } if name == "Residue" => {
          unevaluated("Residue", args)
        }
        _ => r,
      }));
    }
    "InverseSeries" if (1..=2).contains(&args.len()) => {
      return Some(crate::functions::calculus_ast::inverse_series_ast(args));
    }
    "ComposeSeries" if args.len() >= 2 => {
      return Some(crate::functions::calculus_ast::compose_series_ast(args));
    }
    "PadeApproximant" if args.len() == 2 => {
      return Some(crate::functions::calculus_ast::pade_approximant_ast(args));
    }
    // DiscreteLimit[expr, n -> val] / DiscreteLimit[expr, {m -> ..., n -> ...}]
    // The Method option only chooses how the limit is found, not its value.
    "DiscreteLimit"
      if args.len() == 3
        && matches!(&args[2], Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "Method")) =>
    {
      let result = crate::evaluator::evaluate_function_call_ast(
        "DiscreteLimit",
        &args[..2],
      );
      return Some(result.map(|r| match &r {
        Expr::FunctionCall { name, .. } if name == "DiscreteLimit" => {
          unevaluated("DiscreteLimit", args)
        }
        _ => r,
      }));
    }
    "DiscreteLimit" if args.len() == 2 => {
      return Some(
        crate::functions::limit_discrete::discrete_limit_ast(args).map(|l| {
          // (A quotient's limit is that of its leading coefficients.)
          crate::functions::limit_discrete::leading_quotient(args).unwrap_or_else(
            || crate::functions::calculus_ast::numeric_like_input(l, args),
          )
        }),
      );
    }
    "MaxLimit" if args.len() >= 2 => {
      return Some(crate::functions::calculus_ast::max_limit_ast(args));
    }
    "AsymptoticLess"
    | "AsymptoticLessEqual"
    | "AsymptoticGreater"
    | "AsymptoticGreaterEqual"
    | "AsymptoticEqual"
    | "AsymptoticEquivalent"
      if args.len() == 3 || args.len() == 4 =>
    {
      return Some(crate::functions::calculus_ast::asymptotic_comparison_ast(
        name, args,
      ));
    }
    "MinLimit" if args.len() >= 2 => {
      return Some(crate::functions::calculus_ast::min_limit_ast(args));
    }
    // What does not depend on the variable is its own expansion at infinity.
    "Series"
      if args.len() >= 2
        && let Some(k) = args[1..].iter().position(|spec| {
          use crate::functions::calculus_ast as ca;
          let Expr::List(items) = spec else {
            return false;
          };
          let [Expr::Identifier(x), point, Expr::Integer(_)] = &items[..]
          else {
            return false;
          };
          (ca::is_infinity(point) || ca::is_negative_infinity(point))
            && match &args[0] {
              Expr::List(of) => of.iter().any(|e| ca::is_constant_wrt(e, x)),
              e => ca::is_constant_wrt(e, x),
            }
        }) =>
    {
      let again = |args: &[Expr]| {
        crate::evaluator::evaluate_function_call_ast(name, args)
      };
      if let Expr::List(items) = &args[0] {
        return Some(
          items
            .iter()
            .map(|item| {
              let mut args = args.to_vec();
              args[0] = item.clone();
              again(&args)
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|items| Expr::List(items.into())),
        );
      }
      let mut rest = args.to_vec();
      rest.remove(k + 1);
      return Some(if let [only] = &rest[..] {
        Ok(only.clone())
      } else {
        again(&rest)
      });
    }
    "Series" if args.len() >= 2 => {
      return Some(crate::functions::calculus_ast::series_ast(args));
    }
    // Normalize a directly-constructed SeriesData (trim leading/trailing zero
    // coefficients). Falls through (left unevaluated) when already normal.
    "SeriesData" if args.len() == 6 => {
      if let Some(value) =
        crate::functions::calculus_ast::series_data_of_non_variable(args)
      {
        return Some(Ok(value));
      }
      if let Some(normalized) =
        crate::functions::calculus_ast::normalize_series_data(args)
      {
        return Some(Ok(normalized));
      }
    }
    "AsymptoticSolve" if args.len() == 3 || args.len() == 4 => {
      return Some(crate::functions::asymptotic_solve::asymptotic_solve_ast(
        args,
      ));
    }
    "Asymptotic" if args.len() == 2 => {
      return Some(crate::functions::calculus_ast::asymptotic_ast(args));
    }
    "DiscreteConvolve" if args.len() == 4 => {
      // (The sum tried on the way reports nothing of its own.)
      return Some(crate::quietly(|| {
        crate::functions::calculus_ast::discrete_convolve_ast(args)
      }));
    }
    // SeriesCoefficient[f, {x, x0, nx}, {y, y0, ny}, …] with integer
    // orders: the coefficient in x, then that coefficient's coefficient in
    // y, and so on.
    "SeriesCoefficient"
      if args.len() >= 3
        && args[1..].iter().all(|a| {
          matches!(a, Expr::List(items) if items.len() == 3
            && crate::functions::math_ast::expr_to_rational(&items[2])
              .is_some())
        }) =>
    {
      let mut f = args[0].clone();
      for spec in &args[1..] {
        if matches!(f, Expr::Integer(0)) {
          break;
        }
        f = match crate::evaluator::evaluate_function_call_ast(
          "SeriesCoefficient",
          &[f, spec.clone()],
        ) {
          Ok(c) => c,
          Err(e) => return Some(Err(e)),
        };
      }
      return Some(Ok(f));
    }
    // A call as the variable is one like a symbol.
    "SeriesCoefficient"
      if args.len() == 2
        && let Expr::List(spec) = &args[1]
        && let [variable @ Expr::FunctionCall { name: head, .. }, point, order] =
          spec.as_ref()
        && !matches!(head.as_str(), "Plus" | "Times" | "Power" | "Rational")
        && !crate::functions::predicate_ast::is_numeric_q(variable) =>
    {
      let symbol = Expr::Identifier("WoxiSeriesVariable".to_string());
      let f = crate::functions::string_ast::map_expr_tree(
        &args[0],
        &|e: &Expr| {
          crate::evaluator::expr_equal(e, variable).then(|| symbol.clone())
        },
      );
      let own = Expr::List(
        vec![symbol.clone(), point.clone(), order.clone()].into(),
      );
      let result = crate::evaluator::evaluate_function_call_ast(
        "SeriesCoefficient",
        &[f, own],
      );
      return Some(result.map(|r| {
        if crate::functions::dsolve_tools::mentions_head(
          &r,
          "SeriesCoefficient",
        ) {
          unevaluated("SeriesCoefficient", args)
        } else {
          crate::syntax::substitute_variable(
            &r,
            "WoxiSeriesVariable",
            variable,
          )
        }
      }));
    }
    // A series that could not be expanded has no coefficients.
    "SeriesCoefficient"
      if matches!(args.first(), Some(Expr::FunctionCall { name, args: series })
        if name == "Series"
          && series.len() == 2
          && !matches!(series[1], Expr::List(_) | Expr::Rule { .. })) =>
    {
      return Some(Ok(unevaluated("SeriesCoefficient", args)));
    }
    // Anything but a series is its own zeroth coefficient
    // (`SeriesCoefficient[f[x], 0]` is `f[x]`).
    "SeriesCoefficient"
      if args.len() == 2
        && matches!(args[1], Expr::Integer(0))
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "SeriesData") =>
    {
      return Some(Ok(args[0].clone()));
    }
    "SeriesCoefficient" if args.len() == 2 => {
      // SeriesCoefficient[SeriesData[x, x0, coeffs, nmin, nmax, den], q]
      // — query a SeriesData directly. `q` may be an Integer or a
      // `Rational[p, r]`; the target index into `coeffs` is
      // `q * den - nmin`. If that isn't an integer (q's numerator·den
      // isn't divisible by q's denominator) the series has no term at
      // that exponent → 0. If the index falls below nmin the series
      // starts later → 0. If the index is at/beyond the tracked range
      // (`coeffs.len()`) we don't know the coefficient → Indeterminate.
      if let Expr::FunctionCall {
        name: sd_name,
        args: sd_args,
      } = &args[0]
        && sd_name == "SeriesData"
        && sd_args.len() >= 6
        && let Expr::List(coeffs) = &sd_args[2]
        && let Some(nmin) =
          crate::functions::math_ast::expr_to_i128(&sd_args[3])
        && let Some(den) = crate::functions::math_ast::expr_to_i128(&sd_args[5])
        && den > 0
      {
        // `{y, y0, n}` with another variable: what does not depend on it has
        // only the zeroth coefficient. About another point there is none.
        if let Expr::List(spec) = &args[1]
          && let [variable, point, order] = &spec[..]
        {
          if let Expr::Identifier(y) = variable
            && !crate::evaluator::expr_equal(variable, &sd_args[0])
          {
            if !crate::functions::calculus_ast::is_constant_wrt(&args[0], y) {
              return Some(Ok(unevaluated("SeriesCoefficient", args)));
            }
            return match order {
              Expr::Integer(0) => Some(Ok(args[0].clone())),
              Expr::Integer(_) => Some(Ok(Expr::Integer(0))),
              _ => None,
            };
          }
          if !crate::evaluator::expr_equal(point, &sd_args[1]) {
            return Some(Ok(unevaluated("SeriesCoefficient", args)));
          }
        }
        // Normalize q to (num, denom) with denom > 0. The index may be given
        // as a bare Integer/Rational exponent or as a `{x, x0, n}` spec, in
        // which case the exponent n is used (matching wolframscript, e.g.
        // SeriesCoefficient[Series[Exp[x], {x, 0, 10}], {x, 0, 5}] == 1/120).
        let (q_num, q_den): (i128, i128) = match &args[1] {
          Expr::Integer(n) => (*n, 1),
          Expr::FunctionCall { name: rn, args: ra }
            if rn == "Rational" && ra.len() == 2 =>
          {
            match (&ra[0], &ra[1]) {
              (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => (*n, *d),
              _ => return None,
            }
          }
          Expr::List(spec) if spec.len() == 3 => {
            (crate::functions::math_ast::expr_to_i128(&spec[2])?, 1)
          }
          _ => return None,
        };
        // target_n = q * den = (q_num * den) / q_den must be integer.
        let scaled = q_num * den;
        if scaled % q_den != 0 {
          return Some(Ok(unevaluated("SeriesCoefficient", args)));
        }
        let target_n = scaled / q_den;
        let idx = target_n - nmin;
        if idx < 0 {
          return Some(Ok(Expr::Integer(0)));
        }
        let idx_u = idx as usize;
        if idx_u < coeffs.len() {
          return Some(Ok(coeffs[idx_u].clone()));
        }
        return Some(Ok(if matches!(args[1], Expr::List(_)) {
          unevaluated("SeriesCoefficient", args)
        } else {
          id_expr("Indeterminate")
        }));
      }
      // A fractional power of x: looked up in the series up to the next
      // whole power (`SeriesCoefficient[Sqrt[x], {x, 0, 1/2}]` is 1).
      if let Expr::List(spec) = &args[1]
        && let [x, x0, order] = &spec[..]
        && let Some((p, q)) = crate::functions::math_ast::expr_to_rational(order)
        && q > 1
        && p.abs() < 1000 * q
      {
        let up_to = Expr::Integer(p.div_euclid(q) + 1);
        let series = crate::functions::calculus_ast::series_ast(&[
          args[0].clone(),
          Expr::List(vec![x.clone(), x0.clone(), up_to].into()),
        ]);
        if let Ok(Expr::FunctionCall {
          name: ref head,
          args: ref parts,
        }) = series
          && head == "SeriesData"
          && let [_, _, Expr::List(coefficients), low, high, den] = &parts[..]
          && let (
            Expr::Integer(low),
            Expr::Integer(high),
            Expr::Integer(den),
          ) = (low, high, den)
        {
          if p * den % q != 0 || p * den / q < *low {
            return Some(Ok(Expr::Integer(0)));
          }
          let index = p * den / q;
          if index < *high {
            return Some(Ok(
              coefficients
                .get((index - low) as usize)
                .cloned()
                .unwrap_or(Expr::Integer(0)),
            ));
          }
        }
        return Some(Ok(unevaluated("SeriesCoefficient", args)));
      }
      // SeriesCoefficient[f, {x, x0, n}]
      if let Expr::List(spec) = &args[1]
        && spec.len() == 3
        && let Some(n) = crate::functions::math_ast::expr_to_i128(&spec[2])
      {
        // Compute Series[f, {x, x0, n}], from the poles on.
        let mut up_to = spec.to_vec();
        up_to[2] = Expr::Integer(n.max(0));
        let series_result = crate::functions::calculus_ast::series_ast(&[
          args[0].clone(),
          Expr::List(up_to.into()),
        ]);
        match series_result {
          Ok(Expr::FunctionCall {
            ref name,
            args: ref sargs,
          }) if name == "SeriesData" && sargs.len() >= 6 => {
            // SeriesData[x, x0, coeffs, nmin, nmax, den]
            if let Expr::List(ref coeffs) = sargs[2]
              && let Some(nmin) =
                crate::functions::math_ast::expr_to_i128(&sargs[3])
              && let Some(den) =
                crate::functions::math_ast::expr_to_i128(&sargs[5])
            {
              return Some(Ok(
                usize::try_from(n * den - nmin)
                  .ok()
                  .and_then(|i| coeffs.get(i).cloned())
                  .unwrap_or(Expr::Integer(0)),
              ));
            }
          }
          // A series free of x (an `f` that cancels to a constant) has
          // only its zeroth coefficient.
          Ok(ref constant)
            if matches!(&spec[0], Expr::Identifier(v)
              if !crate::functions::polynomial_ast::contains_var(constant, v))
              && !matches!(constant, Expr::FunctionCall { name, .. }
                if name == "Series") =>
          {
            return Some(Ok(if n == 0 {
              constant.clone()
            } else {
              Expr::Integer(0)
            }));
          }
          // A function without other singularities than at infinity (and 0)
          // has one Laurent series, in powers of x: that of `E^x` is the one
          // around 0.
          Ok(_)
            if matches!(&spec[1], Expr::Identifier(p) | Expr::Constant(p)
              if p == "Infinity")
              && let Expr::Identifier(x) = &spec[0]
              && is_entire_up_to_powers(&args[0], x) =>
          {
            let around_zero = Expr::List(
              vec![spec[0].clone(), Expr::Integer(0), Expr::Integer(-n)]
                .into(),
            );
            return Some(crate::evaluator::evaluate_function_call_ast(
              "SeriesCoefficient",
              &[args[0].clone(), around_zero],
            ));
          }
          Ok(_) => {}
          Err(e) => return Some(Err(e)),
        }
      }
      // SeriesCoefficient[f, {x, 0, n}] with a *symbolic* index n — closed forms
      // for a handful of standard functions, returned as a Piecewise.
      if let Some(result) = symbolic_series_coefficient(&args[0], &args[1])
        .or_else(|| shifted_series_coefficient(&args[0], &args[1]))
      {
        return Some(crate::evaluator::evaluate_expr_to_expr(&result));
      }
      if let Some(result) =
        crate::functions::series_coefficients::symbolic_index(
          &args[0], &args[1],
        )
      {
        return Some(Ok(result));
      }
      return Some(Ok(unevaluated("SeriesCoefficient", args)));
    }
    "RSolve"
      if let [equations, functions, Expr::List(variables)] = args
        && let [variable @ Expr::Identifier(_)] = &variables[..] =>
    {
      let result = crate::functions::rsolve_ast::rsolve_ast(&[
        equations.clone(),
        functions.clone(),
        variable.clone(),
      ]);
      return Some(result.map(|solved| match solved {
        Expr::FunctionCall { ref name, .. } if name == "RSolve" => {
          unevaluated("RSolve", args)
        }
        other => other,
      }));
    }
    "RSolve" if args.len() == 3 => {
      return Some(crate::functions::rsolve_ast::rsolve_ast(args));
    }
    "RSolveValue" if args.len() == 3 => {
      return Some(crate::functions::rsolve_ast::rsolve_value_ast(args));
    }
    // In a variable that is no symbol everything is constant.
    "GeneratingFunction" | "ExponentialGeneratingFunction" | "ZTransform"
    | "LaplaceTransform"
      if args.len() == 3
        && !matches!(args[1], Expr::Identifier(_) | Expr::List(_))
        && !crate::functions::predicate_ast::is_numeric_q(&args[1])
        && !contains_subexpression(&args[0], &args[1]) =>
    {
      let mut in_symbol = args.to_vec();
      in_symbol[1] = id_expr("Global`TransformVariable$");
      return Some(crate::evaluator::evaluate_function_call_ast(
        name, &in_symbol,
      ));
    }
    // The first term of `0^n` is no number.
    "GeneratingFunction" | "ExponentialGeneratingFunction"
      if args.len() == 3
        && crate::functions::symbolic_sums::as_power(&args[0]).is_some_and(
          |(base, exponent)| {
            matches!(base, Expr::Integer(0))
              && crate::evaluator::expr_equal(&exponent, &args[1])
          },
        ) =>
    {
      return Some(crate::evaluator::evaluate_expr_to_expr(&pow2(
        Expr::Integer(0),
        Expr::Integer(0),
      )));
    }
    "ZTransform"
      if args.len() == 3 && !matches!(args[1], Expr::List(_)) =>
    {
      return Some(
        with_machine_numbers(name, args).unwrap_or_else(|| {
          crate::functions::ztransform_ast::z_transform_ast(args)
            .inspect(|result| report_infinite_term(name, args, result))
            .and_then(|result| transform_by_terms(name, args, result))
        }),
      );
    }
    // At a number or an expression, the sequence is found first.
    "InverseZTransform"
      if args.len() == 3
        && matches!(args[1], Expr::Identifier(_))
        && !matches!(args[2], Expr::Identifier(_) | Expr::List(_))
        && !crate::syntax::is_rule_expr(&args[2]) =>
    {
      let index = Expr::Identifier("InverseZTransform$n".into());
      let sequence = match evaluate_function_call_ast(
        name,
        &[args[0].clone(), args[1].clone(), index],
      ) {
        Ok(s) => s,
        Err(e) => return Some(Err(e)),
      };
      if crate::functions::dsolve_tools::mentions_head(&sequence, name) {
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(evaluate_expr_to_expr(&crate::syntax::substitute_variable(
        &sequence,
        "InverseZTransform$n",
        &args[2],
      )));
    }
    "InverseZTransform"
      if args.len() == 3 && !matches!(args[1], Expr::List(_)) =>
    {
      return Some(crate::functions::ztransform_ast::inverse_z_transform_ast(
        args,
      ));
    }
    "HankelTransform" | "InverseHankelTransform"
      if args.len() == 3 || args.len() == 4 =>
    {
      return Some(Ok(
        crate::functions::integral_operators::hankel_transform_ast(name, args),
      ));
    }
    "GreenFunction" if args.len() == 4 => {
      return Some(Ok(
        crate::functions::integral_operators::green_function_ast(args)
          .unwrap_or_else(|| unevaluated(name, args)),
      ));
    }
    "DEigenvalues" | "DEigensystem" if args.len() >= 4 => {
      return Some(Ok(crate::functions::integral_operators::deigen_ast(
        name, args,
      )));
    }
    "Convolve" if args.len() >= 4 => {
      return Some(crate::functions::convolve_ast::convolve_ast(args));
    }
    "FourierSeries" | "FourierTrigSeries" | "FourierSinSeries"
    | "FourierCosSeries"
      if args.len() >= 3 =>
    {
      return Some(crate::functions::fourier_series::fourier_series_ast(
        name, args,
      ));
    }
    "FourierCoefficient" if args.len() == 3 => {
      return Some(crate::functions::ztransform_ast::fourier_coefficient_ast(
        args,
      ));
    }
    "FourierSinCoefficient" if args.len() == 3 => {
      return Some(
        crate::functions::ztransform_ast::fourier_sin_cos_coefficient_ast(
          args, true,
        ),
      );
    }
    "FourierCosCoefficient" if args.len() == 3 => {
      return Some(
        crate::functions::ztransform_ast::fourier_sin_cos_coefficient_ast(
          args, false,
        ),
      );
    }
    "SumConvergence" if args.len() == 2 => {
      return Some(crate::functions::sum_convergence_ast::sum_convergence_ast(
        args,
      ));
    }
    "FunctionRange" if args.len() == 3 => {
      return Some(crate::functions::function_range_ast::function_range_ast(
        args,
      ));
    }
    "CountRoots" if args.len() == 2 => {
      return Some(crate::functions::count_roots_ast::count_roots_ast(args));
    }
    // DependentVariables -> {…} only names the functions; the table is the
    // one the second argument asks for.
    "RecurrenceTable"
      if args.len() == 4
        && matches!(&args[3], Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "DependentVariables")) =>
    {
      return Some(crate::functions::rsolve_ast::recurrence_table_ast(
        &args[..3],
      ));
    }
    "RecurrenceTable"
      if args.len() >= 4
        && args[3..].iter().all(|a| matches!(a, Expr::List(_))) =>
    {
      return Some(crate::functions::rsolve_ast::recurrence_table_multi_ast(
        args,
      ));
    }
    "RecurrenceTable" if args.len() == 3 => {
      return Some(crate::functions::rsolve_ast::recurrence_table_ast(args));
    }
    // DSolve[eqns]: the unknown functions and their
    // independent variables are read off the derivatives in the equations.
    "DSolve" if args.len() == 1 => {
      return Some(match dsolve_unknowns(&args[0]) {
        Ok(Some((funcs, vars))) => {
          crate::evaluator::evaluate_function_call_ast(
            name,
            &[args[0].clone(), funcs, vars],
          )
        }
        Ok(None) => Ok(unevaluated(name, args)),
        Err(e) => Err(e),
      });
    }
    // Variables given with their ranges, `{x, xmin, xmax}` (one argument
    // each), name the variables; the ranges only bound the domain.
    "DSolve" | "DSolveValue"
      if args.len() >= 3
        && args[2..].iter().all(|a| {
          matches!(a, Expr::List(r) if r.len() == 3 && matches!(r[0], Expr::Identifier(_)))
        }) =>
    {
      let vars: Vec<Expr> = args[2..]
        .iter()
        .map(|a| match a {
          Expr::List(r) => r[0].clone(),
          _ => unreachable!(),
        })
        .collect();
      let var_spec = if vars.len() == 1 {
        vars[0].clone()
      } else {
        Expr::List(vars.into())
      };
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &[args[0].clone(), args[1].clone(), var_spec],
      ));
    }
    "DSolve" if args.len() == 3 => {
      return Some(crate::functions::ode_ast::dsolve_ast(args));
    }
    // What holds no unknown has the same value for every solution.
    "DSolveValue"
      if args.len() == 3
        && (crate::functions::predicate_ast::is_numeric_q(&args[1])
          || matches!(&args[1], Expr::FunctionCall { name, args: of }
            if crate::evaluator::get_builtin_attributes(name)
              .contains(crate::evaluator::Attributes::NumericFunction)
              && of.iter().all(|a| crate::evaluator::expr_equal(a, &args[2]))))
        && !crate::functions::polynomial_ast::comparisons_of(&args[0])
          .is_empty() =>
    {
      return Some(Ok(args[1].clone()));
    }
    // Any expression in the unknowns: the solutions as functions, put in.
    "DSolveValue"
      if args.len() == 3
        && dsolve_target_functions(&args[1], &args[2]).is_some() =>
    {
      let functions = dsolve_target_functions(&args[1], &args[2])?;
      let solved = match crate::evaluator::evaluate_function_call_ast(
        "DSolve",
        &[
          args[0].clone(),
          Expr::List(functions.into()),
          args[2].clone(),
        ],
      ) {
        Ok(solved) => solved,
        Err(e) => return Some(Err(e)),
      };
      if let Expr::List(ref solutions) = solved
        && let Some(rules @ Expr::List(_)) = solutions.first()
      {
        return Some(
          crate::evaluator::pattern_matching::apply_replace_all_ast(
            &args[1], rules,
          )
          .and_then(|e| evaluate_expr_to_expr(&e)),
        );
      }
      return Some(Ok(unevaluated("DSolveValue", args)));
    }
    "DSolveValue" if args.len() == 3 => {
      // DSolveValue[eqs, y[x], x] = value from DSolve[eqs, y[x], x]
      let result =
        crate::functions::ode_ast::dsolve_ast_with_head(args, "DSolveValue");
      return Some(match result {
        Ok(result_expr) => extract_value_from_solve_result(&result_expr)
          .map(Ok)
          .unwrap_or(Ok(result_expr)),
        err => err,
      });
    }
    // `Interpolation[data, x, opts…]` builds the interpolation of `data`
    // and evaluates it at `x`.
    "Interpolation" if args.len() >= 2 && !crate::syntax::is_rule_expr(&args[1]) => {
      let mut fn_args = vec![args[0].clone()];
      fn_args.extend(args[2..].iter().cloned());
      let function =
        match crate::functions::ode_ast::interpolation_ast(&fn_args, name) {
          Ok(f) => f,
          Err(e) => return Some(Err(e)),
        };
      // Data that builds no function leaves the call as written.
      if matches!(&function, Expr::FunctionCall { name: head, .. } if head == name)
      {
        return Some(Ok(crate::helpers::unevaluated(name, args)));
      }
      // (A list holds one coordinate for each dimension.)
      return Some(evaluate_expr_to_expr(&Expr::CurriedCall {
        func: Box::new(function),
        args: match &args[1] {
          Expr::List(point) => point.to_vec(),
          point => vec![point.clone()],
        },
      }));
    }
    "Interpolation" | "ListInterpolation" if !args.is_empty() => {
      return Some(crate::functions::ode_ast::interpolation_ast(args, name));
    }
    "InterpolatingFunctionDomain"
    | "InterpolatingFunctionCoordinates"
    | "InterpolatingFunctionGrid"
    | "InterpolatingFunctionValuesOnGrid"
      if args.len() == 1 =>
    {
      return Some(
        crate::functions::ode_ast::interpolating_function_anatomy_ast(
          name, args,
        ),
      );
    }
    "NDSolve" if args.len() >= 3 => {
      return Some(crate::functions::ode_ast::ndsolve_ast(args));
    }
    "NDSolve`ProcessEquations" => {
      return Some(crate::functions::ode_ast::ndsolve_process_equations_ast(
        args,
      ));
    }
    "NDSolve`Reinitialize" => {
      return Some(crate::functions::ode_ast::ndsolve_reinitialize_ast(args));
    }
    "NDSolve`Iterate" => {
      return Some(crate::functions::ode_ast::ndsolve_iterate_ast(args));
    }
    "NDSolve`ProcessSolutions" => {
      return Some(crate::functions::ode_ast::ndsolve_process_solutions_ast(
        args,
      ));
    }
    "ParametricNDSolve" | "ParametricNDSolveValue" if args.len() >= 4 => {
      if let Some(result) = parametric_ndsolve(name, args) {
        return Some(Ok(result));
      }
    }
    "NDSolveValue" if args.len() >= 3 => {
      if let Some(value) = value_of_solution(args) {
        return Some(Ok(value));
      }
      let result =
        crate::functions::ode_ast::ndsolve_ast_with_head(args, "NDSolveValue");
      return Some(match result {
        Ok(result_expr) => extract_value_from_solve_result(&result_expr)
          .map(Ok)
          .unwrap_or(Ok(result_expr)),
        err => err,
      });
    }
    "LaplaceTransform" | "InverseLaplaceTransform"
      if args.len() > 3
        && let Some(assumptions) =
          laplace_transform_assumptions(name, &args[3..]) =>
    {
      let plain = call(name, args[..3].to_vec());
      let result = match assumptions {
        Some(condition) => {
          crate::evaluator::assuming_only(&condition, &plain)
        }
        None => crate::evaluator::evaluate_expr_to_expr(&plain),
      };
      return Some(result.map(|value| {
        if matches!(&value, Expr::FunctionCall { name: head, .. } if head == name)
        {
          call(name, args.to_vec())
        } else {
          value
        }
      }));
    }
    "LaplaceTransform"
    | "InverseLaplaceTransform"
    | "ZTransform"
    | "InverseZTransform"
      if args.len() == 3
        && let (Expr::List(from), Expr::List(to)) = (&args[1], &args[2])
        && from.len() == to.len()
        && !from.is_empty()
        && !(name == "InverseLaplaceTransform"
          && from.iter().all(crate::functions::predicate_ast::is_numeric_q))
        && let Some(result) =
          transform_of_several_variables(name, &args[0], from, to) =>
    {
      // (What one of the variables leaves open stays as a whole.)
      return Some(result.map(|value| {
        if name == "ZTransform"
          && crate::functions::dsolve_tools::mentions_head(&value, name)
        {
          unevaluated(name, args)
        } else {
          value
        }
      }));
    }
    // So does a sum or product as the one of the inverse transform, though
    // not without a word.
    "InverseLaplaceTransform"
      if let [f, variable, to @ Expr::Identifier(_)] = args
        && !crate::functions::predicate_ast::is_numeric_q(variable)
        && (matches!(variable, Expr::String(_))
          || matches!(variable, Expr::FunctionCall { name, .. }
            if matches!(name.as_str(), "Plus" | "Times"))
          || matches!(
            variable,
            Expr::BinaryOp {
              op: crate::syntax::BinaryOperator::Plus
                | crate::syntax::BinaryOperator::Minus
                | crate::syntax::BinaryOperator::Times
                | crate::syntax::BinaryOperator::Divide,
              ..
            }
          )) =>
    {
      if !matches!(variable, Expr::String(_)) {
        for _ in 0..2 {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "General::ivar: ",
            variable,
            " is not a valid variable.",
          ));
        }
      }
      let stand_in = Expr::Identifier("Transform$Variable".to_string());
      let plain = crate::functions::calculus_ast::replace_subexpr_simple(
        f, variable, &stand_in,
      );
      return Some(inverse_laplace_transform(&plain, &stand_in, to));
    }
    // A power or call as the variable stands for itself wherever it occurs.
    "LaplaceTransform" | "InverseLaplaceTransform"
      if let [f, variable, to] = args
        && !crate::functions::predicate_ast::is_numeric_q(variable)
        && (matches!(variable, Expr::FunctionCall { name, .. }
          if !matches!(name.as_str(), "Plus" | "Times"))
          || matches!(
            variable,
            Expr::BinaryOp {
              op: crate::syntax::BinaryOperator::Power,
              ..
            }
          )) =>
    {
      let stand_in = Expr::Identifier("Transform$Variable".to_string());
      let replace = crate::functions::calculus_ast::replace_subexpr_simple;
      // (Nothing is known of polynomials in a power.)
      if name == "LaplaceTransform"
        && crate::functions::symbolic_sums::as_power(variable).is_some()
        && let plain = replace(f, variable, &stand_in)
        && crate::functions::polynomial_ast::contains_var(
          &plain,
          "Transform$Variable",
        )
        && crate::functions::polynomial_ast::is_polynomial(
          &plain,
          "Transform$Variable",
        )
      {
        return Some(Ok(unevaluated(name, args)));
      }
      let result = match crate::evaluator::evaluate_function_call_ast(
        name,
        &[
          replace(f, variable, &stand_in),
          stand_in.clone(),
          to.clone(),
        ],
      ) {
        Ok(result) => result,
        Err(e) => return Some(Err(e)),
      };
      return Some(
        if crate::functions::math_ast::expr_contains_head(&result, name) {
          Ok(unevaluated(name, args))
        } else {
          crate::evaluator::evaluate_expr_to_expr(&replace(
            &result, &stand_in, variable,
          ))
        },
      );
    }
    "LaplaceTransform" if args.len() == 3 => {
      return Some(laplace_transform(&args[0], &args[1], &args[2]));
    }
    "MellinTransform" if args.len() == 3 => {
      return Some(mellin_transform(&args[0], &args[1], &args[2]));
    }
    "InverseMellinTransform" if args.len() == 3 => {
      return Some(inverse_mellin_transform(&args[0], &args[1], &args[2]));
    }
    // At anything but a variable the transform is simplified.
    "InverseLaplaceTransform"
      if let [f, Expr::Identifier(s), t] = args
        && !matches!(t, Expr::Identifier(_) | Expr::List(_))
        && !crate::functions::predicate_ast::is_numeric_q(t)
        && !crate::functions::polynomial_ast::contains_var(t, s) =>
    {
      let result = match inverse_laplace_transform(f, &args[1], t) {
        Ok(result) => result,
        Err(e) => return Some(Err(e)),
      };
      if crate::functions::dsolve_tools::mentions_head(&result, name) {
        return Some(Ok(result));
      }
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Simplify",
        &[result],
      ));
    }
    "InverseLaplaceTransform" if args.len() == 3 => {
      return Some(inverse_laplace_transform(&args[0], &args[1], &args[2]));
    }
    "FourierTransform"
    | "InverseFourierTransform"
    | "FourierSinTransform"
    | "FourierCosTransform"
    | "InverseFourierSinTransform"
    | "InverseFourierCosTransform"
      if args.len() >= 3 =>
    {
      // What does not depend on the variable, or on one that is a number, is
      // a constant.
      let (function, variable, frequency) = (&args[0], &args[1], &args[2]);
      if matches!(function, Expr::Integer(0)) && args.len() == 3 {
        return Some(Ok(Expr::Integer(0)));
      }
      let constant = match variable {
        Expr::Identifier(t) => !depends_on(function, t),
        Expr::List(_) => false,
        other => {
          // What is no variable is reported for each of the parts of the
          // transform (more often for a sum of several terms).
          if args.len() == 3
            && !crate::functions::predicate_ast::is_numeric_q(other)
            && crate::functions::calculus_ast::is_invalid_variable(other)
          {
            let times = if name.ends_with("FourierTransform") {
              2
            } else {
              8
            };
            let terms =
              crate::functions::polynomial_ast::collect_additive_terms(other)
                .len();
            // (A string is none only to the real transforms.)
            if times > 2 || !matches!(other, Expr::String(_)) {
              let message = crate::syntax::format_message_slots(
                "General::ivar: {} is not a valid variable.",
                &[other],
              );
              for _ in 0..times * terms {
                crate::emit_message(&message);
              }
            }
          }
          true
        }
      };
      if constant
        && args.len() == 3
        && matches!(frequency, Expr::Identifier(w) if !depends_on(function, w))
        && !matches!(function, Expr::List(_))
      {
        let two_pi =
          make_sqrt(make_times(vec![Expr::Integer(2), const_expr("Pi")]));
        let value = match name {
          "FourierSinTransform" | "InverseFourierSinTransform"
            if crate::functions::predicate_ast::is_numeric_q(variable) =>
          {
            Some(vec![Expr::Integer(0)])
          }
          "FourierCosTransform" | "InverseFourierCosTransform"
            if crate::functions::predicate_ast::is_numeric_q(variable) =>
          {
            Some(vec![
              variable.clone(),
              function.clone(),
              two_pi,
              make_dirac_delta(frequency.clone()),
            ])
          }
          "InverseFourierSinTransform" | "InverseFourierCosTransform"
            if matches!(variable, Expr::Identifier(_)) =>
          {
            None
          }
          "FourierSinTransform" | "InverseFourierSinTransform" => {
            Some(vec![
              function.clone(),
              make_sqrt(div2(Expr::Integer(2), const_expr("Pi"))),
              make_power(frequency.clone(), Expr::Integer(-1)),
            ])
          }
          "InverseFourierTransform"
            if matches!(variable, Expr::Identifier(_)) =>
          {
            None
          }
          "FourierTransform"
          | "FourierCosTransform"
          | "InverseFourierCosTransform"
          | "InverseFourierTransform" => Some(vec![
            function.clone(),
            two_pi,
            make_dirac_delta(frequency.clone()),
          ]),
          _ => None,
        };
        if let Some(factors) = value {
          return Some(crate::evaluator::evaluate_expr_to_expr(&make_times(
            factors,
          )));
        }
      }
      // Constants in front of a function that is not known come out.
      if args.len() == 3
        && let Expr::Identifier(t) = variable
        && let (constants, others) =
          crate::functions::polynomial_ast::collect_multiplicative_factors(
            function,
          )
          .into_iter()
          .partition::<Vec<_>, _>(|f| !depends_on(f, t))
        && !constants.is_empty()
        && others.iter().any(has_unknown_function)
      {
        return Some(
          crate::evaluator::evaluate_function_call_ast(
            name,
            &[times(others), variable.clone(), frequency.clone()],
          )
          .and_then(|transform| {
            crate::evaluator::evaluate_expr_to_expr(&times2(
              times(constants),
              transform,
            ))
          }),
        );
      }
      // Terms with functions that are not known are transformed one by one.
      if args.len() == 3
        && let Expr::Identifier(t) = variable
        && let terms = crate::functions::polynomial_ast::collect_additive_terms(
          function,
        )
        && terms.len() > 1
        && terms
          .iter()
          .any(|term| depends_on(term, t) && has_unknown_function(term))
      {
        let transforms = terms
          .into_iter()
          .map(|term| {
            crate::evaluator::evaluate_function_call_ast(
              name,
              &[term, variable.clone(), frequency.clone()],
            )
          })
          .collect::<Result<Vec<_>, _>>();
        return Some(transforms.and_then(|parts| {
          crate::evaluator::evaluate_expr_to_expr(&plus(parts))
        }));
      }
      let transform = fourier_family(name, args);
      // So do they when the transform is not found.
      if let Ok(Expr::FunctionCall { name: head, .. }) = &transform
        && head == name
        && args.len() == 3
        && let Expr::Identifier(t) = variable
        && let (constants, others) =
          crate::functions::polynomial_ast::collect_multiplicative_factors(
            function,
          )
          .into_iter()
          .partition::<Vec<_>, _>(|f| !depends_on(f, t))
        && !constants.is_empty()
        && !others.is_empty()
      {
        let inner = crate::evaluator::evaluate_expr_to_expr(&times(others));
        return Some(inner.and_then(|inner| {
          crate::evaluator::evaluate_expr_to_expr(&times2(
            times(constants),
            call(name, vec![inner, variable.clone(), frequency.clone()]),
          ))
        }));
      }
      return Some(transform);
    }
    "FunctionDomain" if args.len() >= 2 && args.len() <= 3 => {
      return Some(crate::functions::function_domain_ast::function_domain_ast(
        args,
      ));
    }
    "AsymptoticIntegrate" if args.len() == 3 => {
      return Some(crate::functions::calculus_ast::asymptotic_integrate_ast(
        args,
      ));
    }
    "ArcCurvature" if args.len() == 2 => {
      return Some(crate::functions::calculus_ast::arc_curvature_ast(args));
    }
    // DifferenceDelta[f, s1, s2, …] differences in each variable in turn
    // (the operators commute).
    "DifferenceDelta"
      if args.len() >= 3
        && !args.iter().any(|a| matches!(a, Expr::Rule { .. })) =>
    {
      let mut result = args[0].clone();
      for spec in &args[1..] {
        result = match crate::functions::calculus_ast::difference_delta_ast(&[
          result,
          spec.clone(),
        ]) {
          Ok(r) => r,
          Err(e) => return Some(Err(e)),
        };
        if matches!(&result, Expr::FunctionCall { name: h, .. } if h == "DifferenceDelta")
        {
          return Some(Ok(unevaluated(name, args)));
        }
      }
      if matches!(
        crate::evaluator::evaluate_function_call_ast(
          "PolynomialQ",
          std::slice::from_ref(&result),
        ),
        Ok(Expr::Identifier(ref yes)) if yes == "True"
      ) {
        return Some(crate::evaluator::evaluate_function_call_ast(
          "Factor",
          &[result],
        ));
      }
      return Some(Ok(result));
    }
    "DifferenceDelta" if !args.is_empty() => {
      return Some(crate::functions::calculus_ast::difference_delta_ast(args));
    }
    "DiscreteShift" if !args.is_empty() => {
      return Some(crate::functions::calculus_ast::discrete_shift_ast(args));
    }
    "DiscreteRatio" if !args.is_empty() => {
      return Some(crate::functions::calculus_ast::discrete_ratio_ast(args));
    }
    // DifferenceQuotient[f, spec, Assumptions -> a]: the quotient refined
    // under the assumptions.
    "DifferenceQuotient"
      if args.len() >= 3
        && matches!(args.last(), Some(Expr::Rule { pattern, .. })
          if matches!(pattern.as_ref(), Expr::Identifier(o) if o == "Assumptions")) =>
    {
      let (pos, opts) = super::split_trailing_options(args);
      if opts.len() != 1 {
        return Some(Ok(unevaluated(name, args)));
      }
      let quotient =
        match crate::functions::calculus_ast::difference_quotient_ast(pos) {
          Ok(q) => q,
          Err(e) => return Some(Err(e)),
        };
      if matches!(&quotient, Expr::FunctionCall { name: h, .. } if h == "DifferenceQuotient")
      {
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(crate::evaluator::evaluate_expr_to_expr(&call1(
        "Cancel",
        call("Refine", vec![quotient, opts[0].1.clone()]),
      )));
    }
    // DifferenceQuotient[f, {x, n, h}, {y, m, k}, …]: the n-th difference
    // in x with step h, and so on for each variable, over h^n k^m ….
    "DifferenceQuotient"
      if args.len() >= 2
        && args[1..].iter().all(|a| matches!(a, Expr::List(items) if items.len() == 2 || items.len() == 3))
        && (args.len() >= 3 || matches!(&args[1], Expr::List(items) if items.len() == 3)) =>
    {
      let mut deltas = vec![args[0].clone()];
      let mut divisor = Vec::new();
      for spec in &args[1..] {
        let Expr::List(items) = spec else {
          return None;
        };
        let (n, h) = match items.len() {
          2 => (Expr::Integer(1), items[1].clone()),
          _ => (items[1].clone(), items[2].clone()),
        };
        if !matches!(n, Expr::Integer(0..)) {
          return Some(Ok(unevaluated(name, args)));
        }
        deltas.push(Expr::List(vec![items[0].clone(), n.clone(), h.clone()].into()));
        divisor.push(call("Power", vec![h, n]));
      }
      let delta =
        match crate::evaluator::evaluate_function_call_ast("DifferenceDelta", &deltas) {
          Ok(d) => d,
          Err(e) => return Some(Err(e)),
        };
      if matches!(&delta, Expr::FunctionCall { name: h, .. } if h == "DifferenceDelta") {
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(crate::evaluator::evaluate_expr_to_expr(&call(
        "Times",
        vec![delta, call("Power", vec![call("Times", divisor), Expr::Integer(-1)])],
      )));
    }
    "DifferenceQuotient" if !args.is_empty() => {
      return Some(crate::functions::calculus_ast::difference_quotient_ast(
        args,
      ));
    }
    "DirichletTransform" if args.len() == 3 => {
      return Some(Ok(
        match &args[1] {
          Expr::Identifier(n) => {
            crate::functions::symbolic_sums::dirichlet_transform(
              &args[0], n, &args[2],
            )
          }
          _ => None,
        }
        .unwrap_or_else(|| unevaluated("DirichletTransform", args)),
      ));
    }
    "GeneratingFunction" if args.len() == 3 => {
      // A sequence with one nonzero term is that term of the sum.
      if let (Expr::Identifier(n), x) = (&args[1], &args[2])
        && ["KroneckerDelta", "DiscreteDelta"].iter().any(|delta| {
          crate::functions::dsolve_tools::mentions_head(&args[0], delta)
        })
        && let Ok(sum) = crate::functions::sum_ast(&[
          crate::helpers::times2(
            args[0].clone(),
            crate::helpers::pow2(x.clone(), args[1].clone()),
          ),
          Expr::List(
            vec![id_expr(n), Expr::Integer(0), id_expr("Infinity")].into(),
          ),
        ])
        && !crate::functions::dsolve_tools::mentions_head(&sum, "Sum")
      {
        return Some(Ok(sum));
      }
      return Some(
        with_machine_numbers(name, args).unwrap_or_else(|| {
          generating_function(&args[0], &args[1], &args[2])
            .inspect(|result| report_infinite_term(name, args, result))
            .and_then(|result| transform_by_terms(name, args, result))
            .map(|value| over_common_denominator(args, value))
        }),
      );
    }
    "ExponentialGeneratingFunction" if args.len() == 3 => {
      return Some(
        with_machine_numbers(name, args).unwrap_or_else(|| {
          exponential_generating_function(&args[0], &args[1], &args[2])
            .inspect(|result| report_infinite_term(name, args, result))
            .and_then(|result| transform_by_terms(name, args, result))
            .map(|value| over_common_denominator(args, value))
        }),
      );
    }
    // InverseFunction[f] — returns the inverse of known functions
    "InverseFunction" if args.len() == 1 => {
      // `Abs` takes its negative branch.
      if matches!(&args[0], Expr::Identifier(s) if s == "Abs") {
        report_multivalued_inverse();
        return Some(Ok(Expr::Function {
          body: Box::new(neg(Expr::Slot(1))),
        }));
      }
      // `Sin[#] &` is the function itself.
      if let Expr::Function { body } = &args[0]
        && let Expr::FunctionCall { name: head, args: at } = body.as_ref()
        && matches!(&at[..], [Expr::Slot(1)])
        && !matches!(head.as_str(), "Abs" | "Sqrt")
        && let Some(Ok(inverse)) =
          dispatch_calculus_functions("InverseFunction", &[id_expr(head)])
        && let Expr::Identifier(inverse) = &inverse
      {
        return Some(Ok(Expr::Function {
          body: Box::new(call1(inverse, Expr::Slot(1))),
        }));
      }
      // InverseFunction[Function[body]] — invert algebraically via Solve.
      if let Expr::Function { body } = &args[0]
        && let Some(inverted) = invert_pure_function(body)
      {
        // (Only quotients of linear functions have one inverse.)
        let linear = |e: &Expr| {
          let of_t = crate::syntax::substitute_slots(e, &[id_expr("$t")]);
          crate::functions::symbolic_sums::linear(&of_t, "$t").is_some()
            || crate::functions::calculus_ast::is_constant_wrt(&of_t, "$t")
        };
        let evaluated = crate::evaluator::evaluate_expr_to_expr(
          &crate::syntax::substitute_slots(body, &[id_expr("$t")]),
        );
        let single = evaluated.as_ref().is_ok_and(|b| {
          let (above, below) =
            crate::functions::polynomial_ast::together::extract_num_den(b);
          linear(&above) && linear(&below)
        }) || matches!(body.as_ref(), Expr::FunctionCall { name, .. }
          if name == "Sqrt");
        if !single {
          report_multivalued_inverse();
        }
        return Some(Ok(inverted));
      }

      // A geometric transform inverts by inverting its homogeneous matrix,
      // so every constructor (Translation/Rotation/Scaling/Affine/…) is
      // covered at once — they all reduce to a TransformationFunction.
      if let Expr::FunctionCall {
        name: tf_name,
        args: tf_args,
      } = &args[0]
        && tf_name == "TransformationFunction"
        && tf_args.len() == 1
      {
        let inverse = crate::evaluator::evaluate_expr_to_expr(&call1(
          "Inverse",
          tf_args[0].clone(),
        ));
        if let Ok(matrix @ Expr::List(_)) = inverse {
          return Some(Ok(call1("TransformationFunction", matrix)));
        }
      }

      // A symbol defined by one rule `f[x_] := body` inverts as the pure
      // function `body` of `#`.
      if let Expr::Identifier(func_name) = &args[0]
        && let Some(body) = single_argument_definition(func_name)
        && let Some(inverted) = invert_pure_function(&body)
      {
        return Some(Ok(inverted));
      }

      if let Expr::Identifier(func_name) = &args[0] {
        let inverse = match func_name.as_str() {
          // Trig -> ArcTrig
          "Sin" => Some("ArcSin"),
          "Cos" => Some("ArcCos"),
          "Tan" => Some("ArcTan"),
          "Cot" => Some("ArcCot"),
          "Sec" => Some("ArcSec"),
          "Csc" => Some("ArcCsc"),
          // Hyperbolic -> ArcHyperbolic
          "Sinh" => Some("ArcSinh"),
          "Cosh" => Some("ArcCosh"),
          "Tanh" => Some("ArcTanh"),
          "Coth" => Some("ArcCoth"),
          "Sech" => Some("ArcSech"),
          "Csch" => Some("ArcCsch"),
          // ArcTrig -> Trig
          "ArcSin" => Some("Sin"),
          "ArcCos" => Some("Cos"),
          "ArcTan" => Some("Tan"),
          "ArcCot" => Some("Cot"),
          "ArcSec" => Some("Sec"),
          "ArcCsc" => Some("Csc"),
          // ArcHyperbolic -> Hyperbolic
          "ArcSinh" => Some("Sinh"),
          "ArcCosh" => Some("Cosh"),
          "ArcTanh" => Some("Tanh"),
          "ArcCoth" => Some("Coth"),
          "ArcSech" => Some("Sech"),
          "ArcCsch" => Some("Csch"),
          // Exp <-> Log
          "Exp" => Some("Log"),
          "Log" => Some("Exp"),
          _ => None,
        };
        if let Some(inv_name) = inverse {
          return Some(Ok(id_expr(inv_name)));
        }
      }
    }
    _ => {}
  }
  None
}

/// The `Assumptions` among the options of a Laplace transform; `None` when
/// one of them is not an option of `head`.
fn laplace_transform_assumptions(
  head: &str,
  options: &[Expr],
) -> Option<Option<Expr>> {
  let mut assumptions = None;
  for option in options {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = option
    else {
      return None;
    };
    let Expr::Identifier(name) = pattern.as_ref() else {
      return None;
    };
    let known = match name.as_str() {
      "Analytic" | "PrincipalValue" => head == "LaplaceTransform",
      "AccuracyGoal" | "Assumptions" | "GenerateConditions" | "Method"
      | "PerformanceGoal" | "PrecisionGoal" | "WorkingPrecision" => true,
      _ => false,
    };
    if !known {
      return None;
    }
    if name == "Assumptions" {
      assumptions = Some(replacement.as_ref().clone());
    }
  }
  Some(assumptions)
}

/// Compute the Laplace transform of expr with respect to variable t, yielding a function of s.
fn laplace_transform(
  expr: &Expr,
  t_expr: &Expr,
  s_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let t = match t_expr {
    Expr::Identifier(name) => name.as_str(),
    _ => {
      return Ok(call(
        "LaplaceTransform",
        vec![expr.clone(), t_expr.clone(), s_expr.clone()],
      ));
    }
  };

  // The transform threads over equations and lists:
  // LaplaceTransform[x''[t] + x[t] == 0, t, s] transforms each side.
  match expr {
    Expr::Comparison {
      operands,
      operators,
    } => {
      let operands = operands
        .iter()
        .map(|o| laplace_transform(o, t_expr, s_expr))
        .collect::<Result<Vec<_>, _>>()?;
      return crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
        operands,
        operators: operators.clone(),
      });
    }
    Expr::List(items) => {
      let items = items
        .iter()
        .map(|i| laplace_transform(i, t_expr, s_expr))
        .collect::<Result<Vec<_>, _>>()?;
      return Ok(Expr::List(items.into()));
    }
    _ => {}
  }
  // The new variable must not depend on the old one.
  if depends_on(s_expr, t) {
    return Ok(call(
      "LaplaceTransform",
      vec![expr.clone(), t_expr.clone(), s_expr.clone()],
    ));
  }
  // A pole of `t` at 0 leaves the integral divergent.
  if let Some(result) = laplace_of_pole(expr, t, t_expr, s_expr) {
    return result;
  }
  // An unknown function of t has no transform to give: it stays as it is
  // (and stands for itself in the transforms of its derivatives).
  if unknown_function_of(expr, t).is_some() {
    return Ok(call(
      "LaplaceTransform",
      vec![expr.clone(), t_expr.clone(), s_expr.clone()],
    ));
  }

  if let Some(result) = laplace_transform_inner(expr, t, s_expr) {
    crate::evaluator::evaluate_expr_to_expr(&result)
  } else if let Some(result) = laplace_from_start(expr, t, s_expr) {
    Ok(result)
  } else if !depends_on(s_expr, t)
    && let Some(result) =
      crate::functions::laplace_rules::transform(expr, t, s_expr)
  {
    Ok(result)
  } else {
    // Return unevaluated
    Ok(call(
      "LaplaceTransform",
      vec![expr.clone(), t_expr.clone(), s_expr.clone()],
    ))
  }
}

/// The transform of a sum with a term `c t^p`, `p <= -1`, which stays as it
/// is. The constant of a single such term comes out.
fn laplace_of_pole(
  expr: &Expr,
  t: &str,
  t_expr: &Expr,
  s_expr: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  let split = |term: &Expr| -> (Vec<Expr>, Vec<Expr>) {
    collect_multiplicative_factors(term)
      .into_iter()
      .partition(|f| depends_on(f, t))
  };
  let is_pole = |factor: &Expr| {
    let Some((base, exponent)) =
      crate::functions::symbolic_sums::as_power(factor)
    else {
      return false;
    };
    matches!(&base, Expr::Identifier(name) if name == t)
      && crate::functions::math_ast::try_eval_to_f64(&exponent)
        .is_some_and(|p| p <= -1.0)
  };
  let terms = collect_additive_terms(expr);
  let has_pole = terms.iter().any(|term| {
    let (dependent, _) = split(term);
    matches!(&dependent[..], [factor] if is_pole(factor))
  });
  if !has_pole {
    return None;
  }
  let stays =
    |e: Expr| call("LaplaceTransform", vec![e, t_expr.clone(), s_expr.clone()]);
  if terms.len() > 1 {
    return Some(Ok(stays(expr.clone())));
  }
  let (dependent, mut constants) = split(expr);
  constants.push(stays(dependent.into_iter().next()?));
  // (The call itself is not evaluated again.)
  Some(match constants.len() {
    1 => Ok(constants.remove(0)),
    _ => crate::evaluator::evaluate_function_call_ast("Times", &constants),
  })
}

/// The transform of `g[t]` from where a step switches it on, `t0 >= 0`:
/// `E^(-s t0)` times the transform of `g[t + t0]`, or the integral of
/// `g[t] E^(-s t)` from `t0` when `g` has the square root of a quadratic.
fn laplace_from_start(expr: &Expr, t: &str, s: &Expr) -> Option<Expr> {
  use crate::functions::dsolve_tools::{ev, eval, mentions_head, together};
  let mut start = None;
  let mut rest = Vec::new();
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr)
  {
    match &factor {
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "HeavisideTheta" | "UnitStep")
          && args.len() == 1
          && start.is_none()
          && depends_on(&args[0], t) =>
      {
        let (slope, offset) = laplace_affine(&args[0], t)?;
        if crate::functions::math_ast::try_eval_to_f64(&slope)? <= 0.0 {
          return None;
        }
        start = Some(eval(&div2(neg(offset), slope)));
      }
      _ => rest.push(factor),
    }
  }
  let rest = eval(&times(rest));
  let t0 = match start {
    Some(t0) => {
      let signs = crate::functions::assumed_sign::AssumedSigns::active();
      if signs.sign(&t0)? != 1 {
        // The step is on from the beginning.
        let whole = laplace_transform(&rest, &id_expr(t), s).ok()?;
        return (!mentions_head(&whole, "LaplaceTransform")).then_some(whole);
      }
      t0
    }
    None => Expr::Integer(0),
  };
  if !matches!(t0, Expr::Integer(0)) {
    let moved = ev(
      "Expand",
      vec![ev(
        "TrigExpand",
        vec![crate::syntax::substitute_variable(
          &rest,
          t,
          &plus2(id_expr(t), t0.clone()),
        )],
      )],
    );
    if let Some(shifted) = laplace_transform_inner(&moved, t, s) {
      return Some(eval(&times2(
        pow(const_expr("E"), neg(times2(s.clone(), t0))),
        together(shifted),
      )));
    }
  }
  if !has_quadratic_root(&rest, t) {
    return None;
  }
  let integral = call(
    "Integrate",
    vec![
      eval(&times2(
        rest,
        pow(const_expr("E"), neg(times2(s.clone(), id_expr(t)))),
      )),
      Expr::List(vec![id_expr(t), t0, id_expr("Infinity")].into()),
    ],
  );
  let decays = call("Greater", vec![s.clone(), Expr::Integer(0)]);
  let value = crate::evaluator::assuming_ast(&[decays, integral]).ok()?;
  (!mentions_head(&value, "Integrate")).then_some(value)
}

/// Whether `e` has a half-integer power of a quadratic in `t`.
fn has_quadratic_root(e: &Expr, t: &str) -> bool {
  let (base, exponent) = crate::functions::math_ast::extract_base_exponent(e);
  let half = matches!(
    crate::functions::math_ast::expr_to_rational(&exponent),
    Some((_, 2))
  );
  (half
    && matches!(
      crate::functions::dsolve_tools::ev("Exponent", vec![base, id_expr(t)]),
      Expr::Integer(2)
    ))
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(|c| has_quadratic_root(c, t))
}

/// Check if an expression depends on variable t
fn depends_on(expr: &Expr, t: &str) -> bool {
  match expr {
    Expr::Identifier(name) => name == t,
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Constant(_)
    | Expr::BigInteger(_)
    | Expr::BigFloat(..) => false,
    Expr::FunctionCall { args, .. } => args.iter().any(|a| depends_on(a, t)),
    Expr::List(items) => items.iter().any(|a| depends_on(a, t)),
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => depends_on(pattern, t) || depends_on(replacement, t),
    Expr::BinaryOp { left, right, .. } => {
      depends_on(left, t) || depends_on(right, t)
    }
    Expr::UnaryOp { operand, .. } => depends_on(operand, t),
    Expr::CurriedCall { func, args } => {
      depends_on(func, t) || args.iter().any(|a| depends_on(a, t))
    }
    Expr::Comparison { operands, .. } => {
      operands.iter().any(|a| depends_on(a, t))
    }
    _ => true, // conservative: assume depends
  }
}

/// Extract the function name and args from an expression, handling both
/// FunctionCall and BinaryOp forms uniformly.
fn as_func_args(expr: &Expr) -> Option<(&str, Vec<&Expr>)> {
  match expr {
    Expr::FunctionCall { name, args } => {
      Some((name.as_str(), args.iter().collect()))
    }
    Expr::BinaryOp { op, left, right } => {
      let name = match op {
        BinaryOperator::Plus => "Plus",
        BinaryOperator::Minus => "Plus", // a - b is Plus[a, Times[-1, b]]
        BinaryOperator::Times => "Times",
        BinaryOperator::Divide => "Times", // a / b is Times[a, Power[b, -1]]
        BinaryOperator::Power => "Power",
        _ => return None,
      };
      Some((name, vec![left.as_ref(), right.as_ref()]))
    }
    _ => None,
  }
}

/// Try to compute Laplace transform symbolically. Returns None if not recognized.
/// Decompose an argument that is affine in `t` — `c*t + b` — into its slope
/// `c` and constant `b`. Returns None when the argument is not linear in `t`.
fn laplace_affine(arg: &Expr, t: &str) -> Option<(Expr, Expr)> {
  let expanded;
  let arg = if matches!(as_func_args(arg), Some(("Times", _)))
    && extract_linear_coeff(arg, t).is_none()
  {
    // c (t + b)
    expanded =
      crate::evaluator::evaluate_expr_to_expr(&call1("Expand", arg.clone()))
        .ok()?;
    &expanded
  } else {
    arg
  };
  let terms: Vec<Expr> = match as_func_args(arg) {
    Some(("Plus", args)) => args.into_iter().cloned().collect(),
    _ => vec![arg.clone()],
  };
  let mut c_terms: Vec<Expr> = Vec::new();
  let mut b_terms: Vec<Expr> = Vec::new();
  for term in &terms {
    if depends_on(term, t) {
      c_terms.push(extract_linear_coeff(term, t)?);
    } else {
      b_terms.push(term.clone());
    }
  }
  if c_terms.is_empty() {
    return None;
  }
  let c = make_plus(c_terms);
  let b = if b_terms.is_empty() {
    Expr::Integer(0)
  } else {
    make_plus(b_terms)
  };
  Some((c, b))
}

/// Laplace transform of `UnitStep[arg]` / `HeavisideTheta[arg]` where `arg` is
/// affine in `t` with a positive numeric slope. See the call site for the rule.
fn laplace_unit_step(arg: &Expr, t: &str, s: &Expr) -> Option<Expr> {
  let (c, b) = laplace_affine(arg, t)?;
  let c_val = crate::functions::math_ast::try_eval_to_f64(&c)?;
  if c_val <= 0.0 {
    return None;
  }
  // Step location t0 = -b/c.
  let t0 = crate::evaluator::evaluate_expr_to_expr(&make_times(vec![
    Expr::Integer(-1),
    b,
    make_power(c, Expr::Integer(-1)),
  ]))
  .ok()?;
  let t0_val = crate::functions::math_ast::try_eval_to_f64(&t0)?;
  let inv_s = make_power(s.clone(), Expr::Integer(-1));
  if t0_val <= 0.0 {
    // The step has already fired at t = 0, so it is 1 over all of [0, inf).
    return Some(inv_s);
  }
  // Exp[-t0*s] / s.
  Some(make_times(vec![
    make_power(
      const_expr("E"),
      make_times(vec![Expr::Integer(-1), t0, s.clone()]),
    ),
    inv_s,
  ]))
}

/// The head of `f[t]` when `f` is a symbol with no meaning of its own (an
/// unknown function of `t`, as in a differential equation).
fn unknown_function_of<'a>(expr: &'a Expr, t: &str) -> Option<&'a str> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.len() != 1
    || !matches!(&args[0], Expr::Identifier(v) if v == t)
    || crate::evaluator::functions::is_builtin_symbol(name)
  {
    return None;
  }
  Some(name.as_str())
}

/// L[f^(n)(t)] = s^n L[f(t)] - Σ_k s^(n-1-k) f^(k)(0) for an unknown f.
fn laplace_of_derivative(expr: &Expr, t: &str, s: &Expr) -> Option<Expr> {
  let args = crate::syntax::derivative_call_args(expr)?;
  if args.len() != 3 {
    return None;
  }
  let (Expr::Integer(n), Expr::Identifier(f), Expr::Identifier(v)) =
    (&args[0], &args[1], &args[2])
  else {
    return None;
  };
  if v != t || *n < 1 || crate::evaluator::functions::is_builtin_symbol(f) {
    return None;
  }
  let transform = call(
    "LaplaceTransform",
    vec![
      call(f, vec![Expr::Identifier(t.into())]),
      Expr::Identifier(t.into()),
      s.clone(),
    ],
  );
  let mut terms =
    vec![times(vec![pow(s.clone(), Expr::Integer(*n)), transform])];
  for k in 0..*n {
    let at_zero = if k == 0 {
      call(f, vec![Expr::Integer(0)])
    } else {
      call(
        "Derivative",
        vec![
          Expr::Integer(k),
          Expr::Identifier(f.clone()),
          Expr::Integer(0),
        ],
      )
    };
    terms.push(neg(times(vec![
      pow(s.clone(), Expr::Integer(n - 1 - k)),
      at_zero,
    ])));
  }
  Some(plus(terms))
}

/// The factors of `expr` as a product (the expression itself when it is none).
fn laplace_factors(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let mut factors = laplace_factors(left);
      factors.push(pow(right.as_ref().clone(), Expr::Integer(-1)));
      factors
    }
    _ => match as_func_args(expr) {
      Some(("Times", args)) => {
        args.into_iter().flat_map(laplace_factors).collect()
      }
      _ => vec![expr.clone()],
    },
  }
}

/// L[g(t) DiracDelta[c t + b]] = g(t0) E^(-t0 s)/Abs[c] with t0 = -b/c: the
/// spike contributes when it lies in the integration range (one at t = 0
/// counts in full), and behind HeavisideTheta[t0] when that is undecided.
/// L[DiracDelta^(n)[t - t0]] = s^n E^(-t0 s) likewise.
fn laplace_dirac_delta(expr: &Expr, t: &str, s: &Expr) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let mut factors = laplace_factors(expr);
  let (position, order, argument) =
    factors.iter().enumerate().find_map(|(i, f)| match f {
      Expr::FunctionCall { name, args }
        if name == "DiracDelta" && args.len() == 1 =>
      {
        Some((i, 0, args[0].clone()))
      }
      _ => match crate::syntax::derivative_call_args(f)?.as_slice() {
        [Expr::Integer(n), Expr::Identifier(head), argument]
          if head == "DiracDelta" && *n >= 1 =>
        {
          Some((i, *n, argument.clone()))
        }
        _ => None,
      },
    })?;
  factors.remove(position);
  let (c, b) = laplace_affine(&argument, t)?;
  let c_value = crate::functions::math_ast::try_eval_to_f64(&c)?;
  if c_value == 0.0
    || (order > 0
      && (c_value != 1.0 || factors.iter().any(|f| depends_on(f, t))))
  {
    return None;
  }
  let t0 = eval(times(vec![
    Expr::Integer(-1),
    b,
    pow(c.clone(), Expr::Integer(-1)),
  ]))?;
  let t0_value = crate::functions::math_ast::try_eval_to_f64(&t0);
  if t0_value.is_some_and(|v| v < 0.0) {
    return Some(Expr::Integer(0));
  }
  let mut result: Vec<Expr> = factors
    .iter()
    .map(|f| crate::syntax::substitute_variable(f, t, &t0))
    .collect();
  if order > 0 {
    result.push(pow(s.clone(), Expr::Integer(order)));
  }
  if t0_value.is_none() {
    result.push(call1("HeavisideTheta", t0.clone()));
  }
  result.push(pow(call1("Abs", c), Expr::Integer(-1)));
  result.push(pow(const_expr("E"), neg(times(vec![t0, s.clone()]))));
  Some(times(result))
}

/// The convolution theorem: the transform of `Integrate[f[u] g[t - u],
/// {u, 0, t}]` is the product of the transforms of `f[t]` and `g[t]`.
fn laplace_convolution(expr: &Expr, t: &str, s: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let [integrand, Expr::List(range)] = args.as_slice() else {
    return None;
  };
  let [
    Expr::Identifier(u),
    Expr::Integer(0),
    Expr::Identifier(upper),
  ] = range.as_slice()
  else {
    return None;
  };
  if name != "Integrate" || upper != t || u == t {
    return None;
  }
  let t_expr = Expr::Identifier(t.into());
  let u_expr = Expr::Identifier(u.clone());
  let mut constants = Vec::new();
  let mut of_u = Vec::new();
  let mut of_difference = Vec::new();
  for factor in laplace_factors(integrand) {
    match (depends_on(&factor, t), depends_on(&factor, u)) {
      (false, false) => constants.push(factor),
      (false, true) => {
        of_u.push(crate::syntax::substitute_variable(&factor, u, &t_expr));
      }
      _ => {
        // g(t - u) becomes g(t) under t -> t + u.
        let shifted = crate::evaluator::evaluate_expr_to_expr(
          &crate::syntax::substitute_variable(
            &factor,
            t,
            &plus(vec![t_expr.clone(), u_expr.clone()]),
          ),
        )
        .ok()?;
        if depends_on(&shifted, u) {
          return None;
        }
        of_difference.push(shifted);
      }
    }
  }
  let transform = |factors: Vec<Expr>| {
    let product =
      crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()?;
    laplace_transform_inner(&product, t, s)
  };
  let first = transform(of_u)?;
  let second = transform(of_difference)?;
  constants.extend([first, second]);
  Some(times(constants))
}

/// Transforms of functions written with `Floor`, `Ceiling` or `Mod`: the
/// staircases themselves, b^Floor[t], and functions of t only through
/// t - Floor[c t]/c, which have the period 1/c.
fn laplace_of_steps(expr: &Expr, t: &str, s: &Expr) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let int = Expr::Integer;
  let recip = |e: Expr| pow(e, int(-1));
  // E^(p s) for the period p, and E^(p s) - 1.
  let growth =
    |p: &Expr| pow(const_expr("E"), times(vec![p.clone(), s.clone()]));
  let gap = |p: &Expr| plus(vec![int(-1), growth(p)]);
  // The period of Floor[c t]: 1/c for a positive or symbolic c.
  let period = |argument: &Expr| {
    let c = extract_linear_coeff(argument, t)?;
    if crate::functions::math_ast::try_eval_to_f64(&c).is_some_and(|v| v <= 0.0)
    {
      return None;
    }
    eval(recip(c))
  };
  let is_one = |e: &Expr| matches!(e, Expr::Integer(1));
  // Sawtooth[t] = scale (t/p - Floor[t/p]), of slope scale/p.
  let sawtooth = |scale: Expr, p: &Expr, factored: bool| {
    if factored && matches!(p, Expr::Integer(1 | 2)) {
      // scale (2 + p s - p s Coth[p s/2])/(2 p s^2), with p = 2 cancelled.
      let (constant, angle) = if is_one(p) {
        (int(2), times(vec![s.clone(), recip(int(2))]))
      } else {
        (int(1), s.clone())
      };
      let coth = call1("Coth", angle);
      return Some(times(vec![
        scale,
        recip(int(2)),
        plus(vec![constant, s.clone(), neg(times(vec![s.clone(), coth]))]),
        pow(s.clone(), int(-2)),
      ]));
    }
    let whole = matches!(p, Expr::Integer(_));
    if whole && !is_one(p) {
      let slope = eval(div2(p.clone(), scale))?;
      let tail = plus(vec![
        int(-1),
        growth(p),
        neg(times(vec![p.clone(), s.clone()])),
      ]);
      return Some(recip(plus(vec![
        times(vec![slope.clone(), pow(s.clone(), int(2))]),
        times(vec![slope, p.clone(), pow(s.clone(), int(3)), recip(tail)]),
      ])));
    }
    let slope = eval(div2(scale.clone(), p.clone()))?;
    let (outer, slope, scale) = if is_one(p) {
      (scale, int(1), int(1))
    } else {
      (int(1), slope, scale)
    };
    Some(times(vec![
      outer,
      plus(vec![
        slope,
        neg(times(vec![scale, s.clone(), recip(gap(p))])),
      ]),
      pow(s.clone(), int(-2)),
    ]))
  };

  if let Expr::FunctionCall { name, args } = expr {
    match (name.as_str(), args.as_slice()) {
      ("Floor", [argument]) => {
        let p = period(argument)?;
        return Some(recip(times(vec![gap(&p), s.clone()])));
      }
      ("Ceiling", [argument]) => {
        let p = period(argument)?;
        return Some(if is_one(&p) {
          times(vec![growth(&p), recip(times(vec![gap(&p), s.clone()]))])
        } else {
          recip(plus(vec![
            s.clone(),
            neg(times(vec![s.clone(), recip(growth(&p))])),
          ]))
        });
      }
      ("Mod", [Expr::Identifier(v), p]) if v == t => {
        if crate::functions::math_ast::try_eval_to_f64(p)? <= 0.0 {
          return None;
        }
        return sawtooth(p.clone(), p, !is_one(p));
      }
      _ => {}
    }
  }
  // b^Floor[t]
  if let Some(("Power", parts)) = as_func_args(expr)
    && let [base, Expr::FunctionCall { name, args }] = parts.as_slice()
    && name == "Floor"
    && matches!(args.as_slice(), [Expr::Identifier(v)] if v == t)
    && !depends_on(base, t)
  {
    let one = int(1);
    return Some(times(vec![
      gap(&one),
      recip(times(vec![
        plus(vec![growth(&one), neg((*base).clone())]),
        s.clone(),
      ])),
    ]));
  }

  // Constant factors are pulled out by linearity.
  if laplace_factors(expr).iter().any(|f| !depends_on(f, t)) {
    return None;
  }
  // A function of t - Floor[t/p] p alone.
  let mut floors: Vec<Expr> = Vec::new();
  let fresh = Expr::Identifier("$LaplaceStep$".into());
  let normalized = replace_steps(expr, t, &fresh, &mut floors);
  let [argument] = floors.as_slice() else {
    return None;
  };
  let p = period(argument)?;
  crate::functions::math_ast::try_eval_to_f64(&p)?;
  // scale (t/p - Floor[t/p]) written out as a sum.
  if let Some(("Plus", terms)) = as_func_args(expr) {
    let [a, b] = terms.as_slice() else {
      return None;
    };
    let (line, step) =
      if depends_on(&replace_steps(a, t, &fresh, &mut vec![]), t) {
        (*a, *b)
      } else {
        (*b, *a)
      };
    let slope = extract_linear_coeff(line, t)?;
    let scale = eval(times(vec![
      int(-1),
      step.clone(),
      recip(call1("Floor", argument.clone())),
    ]))?;
    let expected = eval(div2(scale.clone(), p.clone()))?;
    if depends_on(&scale, t)
      || expr_to_string(&expected) != expr_to_string(&slope)
    {
      return None;
    }
    let plain = is_one(&scale) || expr_to_string(&scale) == expr_to_string(&p);
    return sawtooth(scale, &p, plain);
  }
  let shift = plus(vec![
    Expr::Identifier(t.into()),
    times(vec![p.clone(), fresh.clone()]),
  ]);
  let within = eval(call1(
    "ExpandAll",
    crate::syntax::substitute_variable(&normalized, t, &shift),
  ))?;
  if depends_on(&within, "$LaplaceStep$") {
    return None;
  }
  let full = eval(laplace_transform_inner(&within, t, s)?)?;
  // Sin[a t] and Cos[a t] over whole half periods.
  if let Expr::FunctionCall { name, args } = &within
    && matches!(name.as_str(), "Sin" | "Cos")
    && let [argument] = args.as_slice()
    && let Some(a) = extract_linear_coeff(argument, t)
    && let Expr::Integer(turns) =
      eval(times(vec![a, p.clone(), recip(const_expr("Pi"))]))?
  {
    return Some(if turns % 2 == 0 {
      full
    } else {
      times(vec![
        full,
        call1("Coth", times(vec![p, s.clone(), recip(int(2))])),
      ])
    });
  }
  let later = eval(crate::syntax::substitute_variable(
    &within,
    t,
    &plus(vec![Expr::Identifier(t.into()), p.clone()]),
  ))?;
  let later = eval(call1("Expand", later))?;
  let rest = eval(laplace_transform_inner(&later, t, s)?)?;
  // A polynomial of degree n: both transforms over s^(n + 1).
  let degree = eval(call(
    "Exponent",
    vec![within.clone(), Expr::Identifier(t.into())],
  ));
  let polynomial = matches!(
    eval(call("PolynomialQ", vec![within, Expr::Identifier(t.into())])),
    Some(Expr::Identifier(ref b)) if b == "True"
  );
  if polynomial && let Some(Expr::Integer(n)) = degree {
    let over = pow(s.clone(), int(n + 1));
    let top = eval(call1("Expand", times(vec![full.clone(), over.clone()])))?;
    let carry = eval(call1(
      "Factor",
      times(vec![plus(vec![rest, neg(full)]), over.clone()]),
    ))?;
    return Some(times(vec![
      plus(vec![top, neg(times(vec![carry, recip(gap(&p))]))]),
      recip(over),
    ]));
  }
  let ratio = eval(call1("Simplify", times(vec![rest, recip(full.clone())])))?;
  Some(times(vec![
    plus(vec![growth(&p), neg(ratio)]),
    full,
    recip(gap(&p)),
  ]))
}

/// `expr` with every `Floor[c t]` replaced by `step`, and their distinct
/// arguments gathered in `arguments`.
fn replace_steps(
  expr: &Expr,
  t: &str,
  step: &Expr,
  arguments: &mut Vec<Expr>,
) -> Expr {
  if let Expr::FunctionCall { name, args } = expr
    && name == "Floor"
    && args.len() == 1
    && extract_linear_coeff(&args[0], t).is_some()
  {
    let text = expr_to_string(&args[0]);
    if !arguments.iter().any(|a| expr_to_string(a) == text) {
      arguments.push(args[0].clone());
    }
    return step.clone();
  }
  // Mod[t, p] is t - p Floor[t/p].
  if let Expr::FunctionCall { name, args } = expr
    && name == "Mod"
    && let [Expr::Identifier(v), p] = args.as_slice()
    && v == t
    && !depends_on(p, t)
    && let Ok(count) = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Floor",
      times(vec![args[0].clone(), pow(p.clone(), Expr::Integer(-1))]),
    ))
  {
    let count = replace_steps(&count, t, step, arguments);
    return plus(vec![args[0].clone(), neg(times(vec![p.clone(), count]))]);
  }
  match expr {
    Expr::FunctionCall { name, args } => call(
      name,
      args
        .iter()
        .map(|a| replace_steps(a, t, step, arguments))
        .collect(),
    ),
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(replace_steps(left, t, step, arguments)),
      right: Box::new(replace_steps(right, t, step, arguments)),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(replace_steps(operand, t, step, arguments)),
    },
    other => other.clone(),
  }
}

/// Oscillations with a phase, f[c t + b] for Sin, Cos, Sinh and Cosh, the
/// exponential E^(c t + b), and the sum of a sine and a cosine of one
/// frequency, whose transforms share a denominator.
fn laplace_shifted_oscillation(expr: &Expr, t: &str, s: &Expr) -> Option<Expr> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let int = Expr::Integer;
  // (numerator, frequency) of coefficient Sin[w t] or coefficient Cos[w t].
  let wave = |term: &Expr| {
    let (with_t, without): (Vec<Expr>, Vec<Expr>) = laplace_factors(term)
      .into_iter()
      .partition(|f| depends_on(f, t));
    let [Expr::FunctionCall { name, args }] = with_t.as_slice() else {
      return None;
    };
    let [argument] = args.as_slice() else {
      return None;
    };
    let w = extract_linear_coeff(argument, t)?;
    let top = match name.as_str() {
      "Sin" => w.clone(),
      "Cos" => s.clone(),
      _ => return None,
    };
    let mut factors = without;
    factors.push(top);
    Some((name.clone(), times(factors), w))
  };
  match as_func_args(expr)? {
    ("Plus", terms) => {
      let [a, b] = terms.as_slice() else {
        return None;
      };
      let ((f, top_a, w_a), (g, top_b, w_b)) = (wave(a)?, wave(b)?);
      if f == g || expr_to_string(&w_a) != expr_to_string(&w_b) {
        return None;
      }
      let below = plus(vec![pow(s.clone(), int(2)), pow(w_a, int(2))]);
      eval(call1(
        "Simplify",
        times(vec![plus(vec![top_a, top_b]), pow(below, int(-1))]),
      ))
    }
    ("Power", parts) if matches!(parts[0], Expr::Constant(e) | Expr::Identifier(e) if e == "E") =>
    {
      let (c, b) = laplace_affine(parts[1], t)?;
      if matches!(b, Expr::Integer(0)) {
        return None;
      }
      Some(times(vec![
        pow(const_expr("E"), b),
        pow(plus(vec![s.clone(), neg(c)]), int(-1)),
      ]))
    }
    (name @ ("Sin" | "Cos" | "Sinh" | "Cosh"), parts) if parts.len() == 1 => {
      let (c, b) = laplace_affine(parts[0], t)?;
      if matches!(b, Expr::Integer(0)) {
        return None;
      }
      let hyperbolic = name.ends_with('h');
      let (sine, cosine) = if hyperbolic {
        (call1("Sinh", b.clone()), call1("Cosh", b))
      } else {
        (call1("Sin", b.clone()), call1("Cos", b))
      };
      let top = match name {
        "Sin" | "Sinh" => {
          vec![times(vec![c.clone(), cosine]), times(vec![s.clone(), sine])]
        }
        "Cos" => vec![
          times(vec![s.clone(), cosine]),
          neg(times(vec![c.clone(), sine])),
        ],
        _ => vec![times(vec![s.clone(), cosine]), times(vec![c.clone(), sine])],
      };
      let square = pow(c, int(2));
      let below = plus(vec![
        pow(s.clone(), int(2)),
        if hyperbolic { neg(square) } else { square },
      ]);
      eval(call1(
        "Together",
        times(vec![plus(top), pow(below, int(-1))]),
      ))
    }
    _ => None,
  }
}

fn laplace_transform_inner(expr: &Expr, t: &str, s: &Expr) -> Option<Expr> {
  // L[constant, t, s] = constant/s (if expr doesn't depend on t)
  if !depends_on(expr, t) {
    return Some(times(vec![expr.clone(), pow(s.clone(), Expr::Integer(-1))]));
  }
  if unknown_function_of(expr, t).is_some() {
    return Some(call(
      "LaplaceTransform",
      vec![expr.clone(), Expr::Identifier(t.into()), s.clone()],
    ));
  }
  if let Some(result) = laplace_of_derivative(expr, t, s)
    .or_else(|| laplace_dirac_delta(expr, t, s))
    .or_else(|| laplace_convolution(expr, t, s))
    .or_else(|| laplace_of_steps(expr, t, s))
    .or_else(|| laplace_shifted_oscillation(expr, t, s))
  {
    return Some(result);
  }

  // L[t, t, s] = 1/s^2
  if let Expr::Identifier(name) = expr
    && name == t
  {
    return Some(pow(s.clone(), Expr::Integer(-2)));
  }

  if let Some((fname, fargs)) = as_func_args(expr) {
    // L[UnitStep[c*t + b], t, s] / L[HeavisideTheta[...]] for a positive
    // numeric slope c: the step sits at t0 = -b/c. When t0 <= 0 the whole
    // [0, inf) integration range is in the "1" region, giving 1/s; otherwise
    // the delay contributes Exp[-t0 s]/s.
    if (fname == "UnitStep" || fname == "HeavisideTheta")
      && fargs.len() == 1
      && let Some(res) = laplace_unit_step(fargs[0], t, s)
    {
      return Some(res);
    }

    // L[t^n, t, s] = n! / s^(n+1) for integer n >= 0
    if fname == "Power" && fargs.len() == 2 {
      // Check if base is the variable t (as Identifier)
      if let Expr::Identifier(base) = fargs[0]
        && base == t
        && !depends_on(fargs[1], t)
      {
        // t^n → Gamma[n+1] * s^(-n-1)
        let n = fargs[1];
        return Some(times(vec![
          call1("Gamma", plus(vec![n.clone(), Expr::Integer(1)])),
          pow(s.clone(), plus(vec![Expr::Integer(-1), neg(n.clone())])),
        ]));
      }
      // L[E^(a*t), t, s] = 1/(s - a)  — E can be Identifier("E") or Constant("E")
      let is_e = matches!(fargs[0], Expr::Identifier(b) if b == "E")
        || matches!(fargs[0], Expr::Constant(b) if b == "E");
      if is_e && let Some(a) = extract_linear_coeff(fargs[1], t) {
        return Some(pow(plus(vec![s.clone(), neg(a)]), Expr::Integer(-1)));
      }
    }

    // L[Sin[a*t], t, s] = a/(s^2 + a^2)
    if fname == "Sin"
      && fargs.len() == 1
      && let Some(a) = extract_linear_coeff(fargs[0], t)
    {
      return Some(times(vec![
        a.clone(),
        pow(
          plus(vec![
            pow(s.clone(), Expr::Integer(2)),
            pow(a, Expr::Integer(2)),
          ]),
          Expr::Integer(-1),
        ),
      ]));
    }

    // L[Cos[a*t], t, s] = s/(s^2 + a^2)
    if fname == "Cos"
      && fargs.len() == 1
      && let Some(a) = extract_linear_coeff(fargs[0], t)
    {
      return Some(times(vec![
        s.clone(),
        pow(
          plus(vec![
            pow(s.clone(), Expr::Integer(2)),
            pow(a, Expr::Integer(2)),
          ]),
          Expr::Integer(-1),
        ),
      ]));
    }

    // L[Cosh[a*t], t, s] = s/(s^2 - a^2);  L[Sinh[a*t], t, s] = a/(s^2 - a^2)
    if (fname == "Cosh" || fname == "Sinh")
      && fargs.len() == 1
      && let Some(a) = extract_linear_coeff(fargs[0], t)
    {
      // denom = s^2 - a^2  (Wolfram prints this as `-a^2 + s^2`)
      let denom = plus(vec![
        pow(s.clone(), Expr::Integer(2)),
        times(vec![Expr::Integer(-1), pow(a.clone(), Expr::Integer(2))]),
      ]);
      let numerator = if fname == "Cosh" { s.clone() } else { a };
      return Some(times(vec![numerator, pow(denom, Expr::Integer(-1))]));
    }

    // L[BesselJ[n, a*t], t, s] = a^n / (Sqrt[a^2 + s^2] * (s + Sqrt[a^2 + s^2])^n)
    if fname == "BesselJ"
      && fargs.len() == 2
      && !depends_on(fargs[0], t)
      && let Some(a) = extract_linear_coeff(fargs[1], t)
    {
      let n = fargs[0];
      // sqrt_term = Sqrt[a^2 + s^2]
      let sqrt_term = pow(
        plus(vec![
          pow(a.clone(), Expr::Integer(2)),
          pow(s.clone(), Expr::Integer(2)),
        ]),
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      );
      // result = a^n / (sqrt_term * (s + sqrt_term)^n)
      //        = Times[Power[a, n], Power[sqrt_term, -1], Power[Plus[s, sqrt_term], Times[-1, n]]]
      return Some(times(vec![
        pow(a, n.clone()),
        pow(sqrt_term.clone(), Expr::Integer(-1)),
        pow(plus(vec![s.clone(), sqrt_term]), neg(n.clone())),
      ]));
    }

    // Linearity: L[a + b, t, s] = L[a, t, s] + L[b, t, s]
    if fname == "Plus" {
      let mut terms = Vec::new();
      for arg in &fargs {
        terms.push(laplace_transform_inner(arg, t, s)?);
      }
      return Some(plus(terms));
    }

    // s-shifting theorem: L[E^(c t) g(t), t, s] = (L[g, t, s])(s - c). Because
    // every base transform here is a function of the passed spectral variable,
    // we simply recurse with `s` replaced by `s - c`. Only applied when there is
    // a genuine non-exponential t-dependent factor left (otherwise the bare
    // E^(c t) rule plus ordinary linearity already handle it).
    if fname == "Times" && fargs.len() >= 2 {
      let mut exp_coeffs: Vec<Expr> = Vec::new();
      let mut rest: Vec<Expr> = Vec::new();
      for arg in &fargs {
        if let Some(c) = extract_exp_coeff(arg, t) {
          exp_coeffs.push(c);
        } else {
          rest.push((*arg).clone());
        }
      }
      // Cosh/Sinh produce a difference-of-squares denominator `s^2 - a^2`;
      // after the shift wolframscript canonicalizes those inconsistently
      // (factoring the Cosh case, expanding the Sinh case), so decline the
      // shift there and leave the call unevaluated rather than emit a
      // form-divergent result.
      let touches_hyperbolic =
        rest.iter().any(|a| contains_head(a, t, &["Cosh", "Sinh"]));
      if !exp_coeffs.is_empty()
        && !touches_hyperbolic
        && rest.iter().any(|a| depends_on(a, t))
      {
        let c_sum = if exp_coeffs.len() == 1 {
          exp_coeffs.remove(0)
        } else {
          plus(exp_coeffs)
        };
        let s_shifted = plus(vec![s.clone(), neg(c_sum)]);
        let g = if rest.len() == 1 {
          rest.remove(0)
        } else {
          times(rest)
        };
        if let Some(res) = laplace_transform_inner(&g, t, &s_shifted) {
          return Some(res);
        }
      }
    }

    // Linearity: L[c * f(t), t, s] = c * L[f(t), t, s] where c doesn't depend on t
    if fname == "Times" && fargs.len() >= 2 {
      let mut constants = Vec::new();
      let mut t_dependent = Vec::new();
      for arg in &fargs {
        if depends_on(arg, t) {
          t_dependent.push((*arg).clone());
        } else {
          constants.push((*arg).clone());
        }
      }
      if !constants.is_empty() && !t_dependent.is_empty() {
        let t_part = if t_dependent.len() == 1 {
          t_dependent[0].clone()
        } else {
          times(t_dependent)
        };
        if let Some(lt) = laplace_transform_inner(&t_part, t, s) {
          constants.push(lt);
          return Some(times(constants));
        }
      }
    }
  }

  None
}

/// True when `expr` contains a call to one of `heads` whose argument depends on
/// `t` (used to detect Cosh/Sinh subexpressions before applying the s-shift).
fn contains_head(expr: &Expr, t: &str, heads: &[&str]) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      (heads.contains(&name.as_str()) && args.iter().any(|a| depends_on(a, t)))
        || args.iter().any(|a| contains_head(a, t, heads))
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_head(left, t, heads) || contains_head(right, t, heads)
    }
    Expr::UnaryOp { operand, .. } => contains_head(operand, t, heads),
    Expr::List(items) => items.iter().any(|a| contains_head(a, t, heads)),
    _ => false,
  }
}

/// Extract the coefficient `c` when `factor` is `E^(c t)` for some `c` that is
/// constant in `t` (i.e. the exponent is linear in `t`). Handles both the
/// direct `Power[E, c t]` form and the reciprocal `Power[Power[E, a t], -1]`
/// form (yielding `c = -a`). Returns None for any other factor.
fn extract_exp_coeff(factor: &Expr, t: &str) -> Option<Expr> {
  let (fname, fargs) = as_func_args(factor)?;
  if fname != "Power" || fargs.len() != 2 {
    return None;
  }
  let is_e = |e: &Expr| {
    matches!(e, Expr::Identifier(b) if b == "E")
      || matches!(e, Expr::Constant(b) if b == "E")
  };
  if is_e(fargs[0]) {
    return extract_linear_coeff(fargs[1], t);
  }
  // Reciprocal form: Power[Power[E, a t], -1] == E^(-a t).
  if matches!(fargs[1], Expr::Integer(-1))
    && let Some(("Power", inner)) = as_func_args(fargs[0])
    && inner.len() == 2
    && is_e(inner[0])
  {
    let a = extract_linear_coeff(inner[1], t)?;
    return Some(neg(a));
  }
  None
}

/// Extract coefficient `a` from expression of the form `a*t` or just `t` (returns 1).
/// Returns None if the expression is not linear in t.
fn extract_linear_coeff(expr: &Expr, t: &str) -> Option<Expr> {
  let mut factors = laplace_factors(expr);
  let position = factors
    .iter()
    .position(|f| matches!(f, Expr::Identifier(name) if name == t))?;
  factors.remove(position);
  if factors.iter().any(|f| depends_on(f, t)) {
    return None;
  }
  Some(match factors.len() {
    0 => Expr::Integer(1),
    1 => factors.remove(0),
    _ => times(factors),
  })
}

/// A transform over several variables, taken over one after the other. What
/// of it stays a transform must be free of the variables that follow; else
/// there is no value.
fn transform_of_several_variables(
  name: &str,
  expr: &Expr,
  from: &[Expr],
  to: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // The known transforms of two variables that are not products.
  if name == "InverseLaplaceTransform"
    && let (
      [Expr::Identifier(p), Expr::Identifier(q)],
      [Expr::Identifier(x), Expr::Identifier(y)],
    ) = (from, to)
    && let Some(result) =
      inverse_laplace_2d(&normalize_to_func_calls(expr), p, q, x, y)
  {
    return Some(crate::evaluator::evaluate_expr_to_expr(&result));
  }
  let distinct = |vars: &[Expr]| {
    vars.iter().enumerate().all(|(i, v)| {
      matches!(v, Expr::Identifier(_))
        && vars[..i]
          .iter()
          .all(|w| expr_to_string(w) != expr_to_string(v))
    })
  };
  if !distinct(from) {
    return None;
  }
  let mut value = expr.clone();
  for (k, (variable, target)) in from.iter().zip(to).enumerate() {
    value = match crate::evaluator::evaluate_function_call_ast(
      name,
      &[value, variable.clone(), target.clone()],
    ) {
      Ok(value) => value,
      Err(e) => return Some(Err(e)),
    };
    let open = {
      let mut calls = Vec::new();
      collect_calls_of(&value, name, &mut calls);
      calls
    };
    let blocked = |call: &Expr| {
      from[k + 1..]
        .iter()
        .any(|v| matches!(v, Expr::Identifier(v) if depends_on(call, v)))
    };
    if open.iter().any(blocked) {
      return None;
    }
  }
  Some(Ok(value))
}

/// The calls of the function `name` in `e`.
fn collect_calls_of(e: &Expr, name: &str, out: &mut Vec<Expr>) {
  if matches!(e, Expr::FunctionCall { name: head, .. } if head == name) {
    out.push(e.clone());
    return;
  }
  for child in crate::syntax::expr_children(e) {
    collect_calls_of(child, name, out);
  }
}

/// Compute the inverse Laplace transform of expr(s) with respect to s, yielding f(t).
fn inverse_laplace_transform(
  expr: &Expr,
  s_expr: &Expr,
  t_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  if let (Expr::Identifier(s), Expr::Identifier(t)) = (s_expr, t_expr)
    && s != "I"
    && !depends_on(expr, t)
    && let Some(result) = inverse_laplace_raised_wave(expr, s, t)?
  {
    return Ok(result);
  }
  // A number in place of `s` leaves `F` a constant.
  let numbers = |e: &Expr| match e {
    Expr::List(items) => {
      !items.is_empty()
        && items
          .iter()
          .all(crate::functions::predicate_ast::is_numeric_q)
    }
    _ => crate::functions::predicate_ast::is_numeric_q(e),
  };
  if matches!(t_expr, Expr::Real(t) if *t < 0.0) {
    return Ok(call(
      "InverseLaplaceTransform",
      vec![expr.clone(), s_expr.clone(), t_expr.clone()],
    ));
  }
  if numbers(s_expr) {
    let targets = match (s_expr, t_expr) {
      (Expr::List(s), Expr::List(t)) if s.len() == t.len() => t.to_vec(),
      (Expr::List(_), _) | (_, Expr::List(_)) => Vec::new(),
      (_, t) => vec![t.clone()],
    };
    let free =
      |t: &Expr| matches!(t, Expr::Identifier(name) if !depends_on(expr, name));
    if !targets.is_empty() && targets.iter().all(free) {
      let mut factors = vec![expr.clone()];
      factors.extend(targets.into_iter().map(|t| call1("DiracDelta", t)));
      return crate::evaluator::evaluate_expr_to_expr(&times(factors));
    }
  }
  // `F` must not mention the new variable; numbers still move out.
  if let Expr::Identifier(target) = t_expr
    && expr_to_string(s_expr) != *target
    && depends_on(expr, target)
  {
    let (numbers, rest): (Vec<Expr>, Vec<Expr>) =
      crate::functions::polynomial_ast::collect_multiplicative_factors(expr)
        .into_iter()
        .partition(crate::functions::predicate_ast::is_numeric_q);
    let rest = match <[Expr; 1]>::try_from(rest) {
      Ok([single]) => single,
      Err(rest) => times(rest),
    };
    let kept = call(
      "InverseLaplaceTransform",
      vec![rest, s_expr.clone(), t_expr.clone()],
    );
    return Ok(if numbers.is_empty() {
      call(
        "InverseLaplaceTransform",
        vec![expr.clone(), s_expr.clone(), t_expr.clone()],
      )
    } else {
      times(numbers.into_iter().chain([kept]).collect())
    });
  }

  let s = match s_expr {
    Expr::Identifier(name)
      if matches!(t_expr, Expr::Identifier(_)) || !depends_on(t_expr, name) =>
    {
      name.as_str()
    }
    _ => {
      return Ok(call(
        "InverseLaplaceTransform",
        vec![expr.clone(), s_expr.clone(), t_expr.clone()],
      ));
    }
  };
  let unevaluated = || {
    call(
      "InverseLaplaceTransform",
      vec![expr.clone(), s_expr.clone(), t_expr.clone()],
    )
  };
  let t = if let Expr::Identifier(name) = t_expr {
    name.as_str()
  } else {
    let mut used = std::collections::HashSet::new();
    crate::syntax::collect_identifier_names(expr, &mut used);
    crate::syntax::collect_identifier_names(s_expr, &mut used);
    crate::syntax::collect_identifier_names(t_expr, &mut used);
    let mut dummy = "t$".to_string();
    let mut suffix = 0;
    while used.contains(&dummy) {
      suffix += 1;
      dummy = format!("t${suffix}");
    }
    let transformed = inverse_laplace_transform(
      expr,
      s_expr,
      &Expr::Identifier(dummy.clone()),
    )?;
    if matches!(&transformed, Expr::FunctionCall { name, .. } if name == "InverseLaplaceTransform")
    {
      return Ok(unevaluated());
    }
    let substituted =
      crate::syntax::substitute_variable(&transformed, &dummy, t_expr);
    return crate::evaluator::evaluate_expr_to_expr(&substituted);
  };

  // `s^p` with a complex `p` of a nonnegative real part has no inverse.
  let (outside, inside): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr)
      .into_iter()
      .partition(|f| !depends_on(f, s));
  if let [single] = &inside[..]
    && let Some((Expr::Identifier(ref base), power)) =
      crate::functions::symbolic_sums::as_power(single)
    && *base == *s
    && let Some((re, im)) =
      crate::functions::math_ast::try_extract_complex_float(&power)
    && im != 0.0
    && re >= 0.0
  {
    let kept = call(
      "InverseLaplaceTransform",
      vec![single.clone(), s_expr.clone(), t_expr.clone()],
    );
    return Ok(if outside.is_empty() {
      kept
    } else {
      times(outside.into_iter().chain([kept]).collect())
    });
  }

  // Normalize the expression by converting BinaryOps to FunctionCall form
  let normalized = normalize_to_func_calls(expr);
  let normalized =
    crate::evaluator::evaluate_expr_to_expr(&normalized).unwrap_or(normalized);
  if let Some(result) = inverse_laplace_time_shift(&normalized, s, t)? {
    return Ok(result);
  }
  if let Some(result) = inverse_laplace_shifted_sum(&normalized, s, t)? {
    return Ok(result);
  }
  if let Some(result) = inverse_laplace_linear_power(&normalized, s, t, false)?
  {
    return Ok(result);
  }
  if let Some(result) = inverse_laplace_symbolic_power(&normalized, s, t) {
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  if let Some(result) = inverse_laplace_fractional_pole(&normalized, s, t) {
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  if let Some(result) = inverse_laplace_bessel(&normalized, s, t) {
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  if let Some(result) = inverse_laplace_inner(&normalized, s, t) {
    let result = crate::evaluator::evaluate_expr_to_expr(&result)?;
    Ok(pull_common_symbolic_factor(&result, t).unwrap_or(result))
  } else if let Some(result) =
    inverse_laplace_linear_power(&normalized, s, t, true)?
  {
    // (A pole that is no number: `1/(a + b p q)`.)
    Ok(result)
  } else if let Some(result) = inverse_laplace_inexact(&normalized, s, t)? {
    Ok(result)
  } else if let Some(result) = inverse_laplace_by_linearity(&normalized, s, t)?
  {
    Ok(result)
  } else {
    Ok(unevaluated())
  }
}

/// `c/(s^n (s - r))` for a symbolic `n`: an incomplete gamma function,
/// `c E^(r t) (Gamma[n] - Gamma[n, r t])/(r^n Gamma[n])`.
fn inverse_laplace_symbolic_power(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Option<Expr> {
  let mut constant = Vec::new();
  let mut order = None;
  let mut pole = None;
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr)
  {
    if !depends_on(&factor, s) {
      constant.push(factor);
      continue;
    }
    let (base, exponent) = crate::functions::symbolic_sums::as_power(&factor)?;
    if matches!(&base, Expr::Identifier(v) if v == s) {
      let negated =
        crate::evaluator::evaluate_expr_to_expr(&neg(exponent)).ok()?;
      if order.is_some() || !matches!(negated, Expr::Identifier(_)) {
        return None;
      }
      order = Some(negated);
    } else {
      let (slope, offset) = crate::functions::symbolic_sums::linear(&base, s)?;
      if pole.is_some()
        || !matches!(exponent, Expr::Integer(-1))
        || !matches!(slope, Expr::Integer(1))
      {
        return None;
      }
      pole = Some(crate::evaluator::evaluate_expr_to_expr(&neg(offset)).ok()?);
    }
  }
  let (n, r) = (order?, pole?);
  let rt = times2(r.clone(), id_expr(t));
  constant.extend([
    pow2(id_expr("E"), rt.clone()),
    minus2(
      call1("Gamma", n.clone()),
      call("Gamma", vec![n.clone(), rt]),
    ),
    pow2(r, neg(n.clone())),
    pow2(call1("Gamma", n), Expr::Integer(-1)),
  ]);
  Some(times(constant))
}

/// `c/(k s^a + b)` for a positive `a` that is no integer transforms to
/// `c/k t^(a - 1) MittagLefflerE[a, a, -b/k t^a]`, which for `a = 1/2` is
/// written with `Erfc`.
fn inverse_laplace_fractional_pole(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  use crate::functions::symbolic_sums::as_power;
  let (constant, rest): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(expr)
      .into_iter()
      .partition(|f| !depends_on(f, s));
  let [single] = &rest[..] else {
    return None;
  };
  let (denominator, Expr::Integer(-1)) = as_power(single)? else {
    return None;
  };
  let (offset, power): (Vec<Expr>, Vec<Expr>) =
    collect_additive_terms(&denominator)
      .into_iter()
      .partition(|f| !depends_on(f, s));
  let [power] = &power[..] else {
    return None;
  };
  if offset.is_empty() {
    return None;
  }
  let (scale, power): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(power)
      .into_iter()
      .partition(|f| !depends_on(f, s));
  let [power] = &power[..] else {
    return None;
  };
  let (base, a) = as_power(power)?;
  let half = matches!(&a, Expr::FunctionCall { name, args }
    if name == "Rational" && matches!(args[..], [Expr::Integer(1), Expr::Integer(2)]));
  if !matches!(&base, Expr::Identifier(name) if name == s)
    || matches!(a, Expr::Integer(_))
    || crate::functions::math_ast::try_eval_to_f64(&a)? <= 0.0
  {
    return None;
  }
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let (k, b, t) = (times(scale), plus(offset), id_expr(t));
  let ratio = eval(div2(b.clone(), k.clone()))?;
  let transform = if half {
    let root = || pow2(t.clone(), a.clone());
    let pi = Expr::Constant("Pi".to_string());
    minus2(
      pow2(
        times(vec![k.clone(), call1("Sqrt", pi), root()]),
        Expr::Integer(-1),
      ),
      times(vec![
        eval(div2(ratio.clone(), k))?,
        pow2(
          Expr::Constant("E".to_string()),
          times2(pow2(ratio.clone(), Expr::Integer(2)), t.clone()),
        ),
        call1("Erfc", times2(ratio, root())),
      ]),
    )
  } else {
    times(vec![
      pow2(k, Expr::Integer(-1)),
      pow2(t.clone(), minus2(a.clone(), Expr::Integer(1))),
      call(
        "MittagLefflerE",
        vec![a.clone(), a.clone(), neg(times2(ratio, pow2(t, a)))],
      ),
    ])
  };
  let mut factors = constant;
  factors.push(eval(transform)?);
  Some(times(factors))
}

/// The transform of `E^(k/s)/s^q` for a `q` that is no integer:
/// `Cosh[2 Sqrt[k t]]/(Sqrt[Pi] Sqrt[t])` for 1/2,
/// `Sinh[2 Sqrt[k t]]/(Sqrt[k] Sqrt[Pi])` for 3/2 and Bessel functions of
/// order `q - 1` in general.
fn inverse_laplace_fractional_bessel(
  k: &Expr,
  q: &Expr,
  t: &str,
) -> Option<Expr> {
  let ratio = crate::functions::math_ast::make_rational;
  let time = id_expr(t);
  let sqrt = |e: Expr| pow(e, ratio(1, 2));
  match crate::functions::math_ast::expr_to_rational(q) {
    Some((n, _)) if n <= 0 => return None,
    Some((n @ (1 | 3), 2)) => {
      let argument =
        times2(Expr::Integer(2), sqrt(times2(k.clone(), time.clone())));
      let below = if n == 1 { time } else { k.clone() };
      return Some(div2(
        call1(if n == 1 { "Cosh" } else { "Sinh" }, argument),
        times2(sqrt(const_expr("Pi")), sqrt(below)),
      ));
    }
    // (Those of higher order are written with both.)
    Some((_, 2)) => return None,
    _ => {}
  }
  let (head, a) = if crate::functions::math_ast::term_is_negative(k) {
    (
      "BesselJ",
      crate::evaluator::evaluate_expr_to_expr(&neg1(k.clone())).ok()?,
    )
  } else {
    ("BesselI", k.clone())
  };
  let half = |e: Expr| {
    crate::evaluator::evaluate_expr_to_expr(&call1(
      "Expand",
      div2(e, Expr::Integer(2)),
    ))
    .ok()
  };
  let less = minus2(q.clone(), Expr::Integer(1));
  Some(times(vec![
    pow(a.clone(), half(minus2(Expr::Integer(1), q.clone()))?),
    pow(time.clone(), div2(less.clone(), Expr::Integer(2))),
    call(
      head,
      vec![less, times(vec![Expr::Integer(2), sqrt(a), sqrt(time)])],
    ),
  ]))
}

/// `c E^(-a/s)/s^n` for an integer `n` of at least 1 transforms to
/// `c (t/a)^((n - 1)/2) BesselJ[n - 1, 2 Sqrt[a t]]`, and `c E^(a/s)/s^n` to
/// the same with `BesselI`.
fn inverse_laplace_bessel(expr: &Expr, s: &str, t: &str) -> Option<Expr> {
  use crate::functions::symbolic_sums::as_power;
  let mut rest = Vec::new();
  let mut order = None;
  let mut fractional = None;
  let mut scale = None;
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr)
  {
    if !depends_on(&factor, s) {
      rest.push(factor);
      continue;
    }
    match as_power(&factor)? {
      (Expr::Identifier(ref v), Expr::Integer(n)) if v == s && n < 0 => {
        order = Some(-n);
      }
      (Expr::Identifier(ref v), exponent)
        if v == s && !depends_on(&exponent, s) && fractional.is_none() =>
      {
        fractional =
          Some(crate::evaluator::evaluate_expr_to_expr(&neg1(exponent)).ok()?);
      }
      (Expr::Constant(ref e) | Expr::Identifier(ref e), exponent)
        if e == "E" && scale.is_none() =>
      {
        let a = crate::evaluator::evaluate_expr_to_expr(&times2(
          exponent,
          id_expr(s),
        ))
        .ok()?;
        if depends_on(&a, s) {
          return None;
        }
        scale = Some(a);
      }
      _ => return None,
    }
  }
  if let Some(order_) = fractional {
    if order.is_some() {
      return None;
    }
    rest.push(inverse_laplace_fractional_bessel(&scale?, &order_, t)?);
    return Some(times(rest));
  }
  let (scale, order) = (scale?, order.unwrap_or(0));
  let (head, a) = if crate::functions::math_ast::term_is_negative(&scale) {
    (
      "BesselJ",
      crate::evaluator::evaluate_expr_to_expr(&neg1(scale)).ok()?,
    )
  } else {
    ("BesselI", scale)
  };
  let half = |n: i128| crate::functions::math_ast::make_rational(n, 2);
  // Without a pole the exponential starts with 1, a pulse.
  let (order, sign, pulse) = match (order, head) {
    (0, "BesselJ") => (2, Expr::Integer(-1), true),
    (0, _) => (2, Expr::Integer(1), true),
    _ => (order, Expr::Integer(1), false),
  };
  let argument = times(vec![
    Expr::Integer(2),
    pow(a.clone(), half(1)),
    pow(id_expr(t), half(1)),
  ]);
  if pulse {
    let regular = times(vec![
      sign,
      pow(a, half(1)),
      pow(id_expr(t), half(-1)),
      call(head, vec![Expr::Integer(1), argument]),
    ]);
    return rest
      .is_empty()
      .then(|| plus2(regular, call1("DiracDelta", id_expr(t))));
  }
  rest.push(pow(id_expr(t), half(order - 1)));
  rest.push(pow(a, half(1 - order)));
  rest.push(call(head, vec![Expr::Integer(order - 1), argument]));
  Some(times(rest))
}

/// A negative fractional power of a linear polynomial: `(a + b s)^(-q)`
/// transforms to `t^(q - 1)/(b^q E^(a t/b) Gamma[q])`.
fn inverse_laplace_linear_power(
  expr: &Expr,
  s: &str,
  t: &str,
  integers: bool,
) -> Result<Option<Expr>, InterpreterError> {
  let evaluate = crate::evaluator::evaluate_expr_to_expr;
  let Some(("Power", parts)) = as_func_args(expr) else {
    return Ok(None);
  };
  let [base, exponent] = parts[..] else {
    return Ok(None);
  };
  if !(matches!(exponent, Expr::FunctionCall { name, .. } if name == "Rational")
    || integers && matches!(exponent, Expr::Integer(_)))
    || crate::functions::math_ast::try_eval_to_f64(exponent)
      .is_none_or(|v| v >= 0.0)
    || !depends_on(base, s)
  {
    return Ok(None);
  }
  let coefficients =
    evaluate(&call("CoefficientList", vec![base.clone(), id_expr(s)]))?;
  let Expr::List(coefficients) = &coefficients else {
    return Ok(None);
  };
  let [a, b] = &coefficients[..] else {
    return Ok(None);
  };
  // (A pure power has its own rule.)
  if matches!(a, Expr::Integer(0)) && !integers {
    return Ok(None);
  }
  let q = evaluate(&crate::helpers::neg(exponent.clone()))?;
  evaluate(&times(vec![
    pow(b.clone(), exponent.clone()),
    pow(id_expr(t), minus2(q.clone(), Expr::Integer(1))),
    pow(
      const_expr("E"),
      crate::helpers::neg(div2(times2(a.clone(), id_expr(t)), b.clone())),
    ),
    pow(call1("Gamma", q), Expr::Integer(-1)),
  ]))
  .map(Some)
}

/// The terms of a sum one by one, and factors free of `s` in front, when the
/// whole has no known transform: `2 f[s] + 1/s` gives `1 + 2 L[f[s]]`.
fn inverse_laplace_by_linearity(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let (s_id, t_id) = (id_expr(s), id_expr(t));
  if let Expr::FunctionCall { name, args: terms } = expr
    && name == "Plus"
  {
    let parts = terms
      .iter()
      .map(|term| inverse_laplace_transform(term, &s_id, &t_id))
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_expr_to_expr(&plus(parts)).map(Some);
  }
  let (free, rest): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr)
      .into_iter()
      .partition(|f| !depends_on(f, s));
  if free.is_empty() || rest.is_empty() {
    return Ok(None);
  }
  let rest = crate::evaluator::evaluate_expr_to_expr(&times(rest))?;
  let transform = inverse_laplace_transform(&rest, &s_id, &t_id)?;
  crate::evaluator::evaluate_expr_to_expr(&times(
    free.into_iter().chain([transform]).collect(),
  ))
  .map(Some)
}

/// A sum whose terms all carry a power of the same `t`-free symbol or
/// constant has it pulled out, the lowest power in front, as wolframscript
/// returns an inverse transform: `1/a^2 - Cos[a t]/a^2` is
/// `(1 - Cos[a t])/a^2` and `t/a^2 - Sin[a t]/a^3` is
/// `(a t - Sin[a t])/a^3`. Numeric factors stay in the terms.
fn pull_common_symbolic_factor(sum: &Expr, t: &str) -> Option<Expr> {
  let Expr::FunctionCall { name, args: terms } = sum else {
    return None;
  };
  if name != "Plus" || terms.len() < 2 {
    return None;
  }
  let is_unit = |e: &Expr| matches!(e, Expr::Identifier(n) | Expr::Constant(n) if n == "I" || n == "E");
  // The `(base, exponent)` powers of a term with an integer exponent and a
  // `t`-free symbol or constant base.
  let powers = |term: &Expr| -> Vec<(Expr, i128)> {
    let factors: Vec<Expr> = match as_func_args(term) {
      Some(("Times", fa)) => fa.into_iter().cloned().collect(),
      _ => vec![term.clone()],
    };
    factors
      .into_iter()
      .filter_map(|f| {
        let (base, k) = match as_func_args(&f) {
          Some(("Power", pa)) if pa.len() == 2 => match pa[1] {
            Expr::Integer(k) => (pa[0].clone(), *k),
            _ => return None,
          },
          _ => (f.clone(), 1),
        };
        (matches!(base, Expr::Identifier(_) | Expr::Constant(_))
          && !is_unit(&base)
          && !depends_on(&base, t))
        .then_some((base, k))
      })
      .collect()
  };
  let all: Vec<Vec<(Expr, i128)>> = terms.iter().map(powers).collect();
  let mut common = Vec::new();
  for (base, _) in &all[0] {
    let exponents: Option<Vec<i128>> = all
      .iter()
      .map(|ps| {
        ps.iter()
          .find(|(b, _)| {
            crate::syntax::expr_to_string(b)
              == crate::syntax::expr_to_string(base)
          })
          .map(|(_, k)| *k)
      })
      .collect();
    let Some(exponents) = exponents else { continue };
    if exponents.iter().all(|k| *k < 0) || exponents.iter().all(|k| *k > 0) {
      let k = *exponents.iter().min()?;
      common.push(pow(base.clone(), Expr::Integer(k)));
    }
  }
  if common.is_empty() {
    return None;
  }
  let factor = crate::evaluator::evaluate_expr_to_expr(&times(common)).ok()?;
  let inner: Vec<Expr> = terms
    .iter()
    .map(|term| {
      crate::evaluator::evaluate_expr_to_expr(&times(vec![
        term.clone(),
        pow(factor.clone(), Expr::Integer(-1)),
      ]))
    })
    .collect::<Result<_, _>>()
    .ok()?;
  crate::evaluator::evaluate_expr_to_expr(&times(vec![factor, plus(inner)]))
    .ok()
}

/// Machine-precision input whose exact rules don't apply directly (e.g. a
/// product of `1./(s - p)` factors with numeric complex poles): invert the
/// rationalized expression exactly and return the numericized result.
/// Rationalization first tries the default tolerance, which recovers the
/// short decimals a machine number was typed or computed as, and then the
/// exact binary value.
fn inverse_laplace_inexact(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Result<Option<Expr>, InterpreterError> {
  if !crate::syntax::contains_inexact(expr) {
    return Ok(None);
  }
  let mut seen = Vec::new();
  for tolerance in [None, Some(Expr::Integer(0))] {
    let mut rationalize_args = vec![expr.clone()];
    rationalize_args.extend(tolerance);
    let exact = crate::evaluator::evaluate_expr_to_expr(&call(
      "Rationalize",
      rationalize_args,
    ))?;
    if crate::syntax::contains_inexact(&exact)
      || seen.contains(&format!("{exact:?}"))
    {
      continue;
    }
    let transformed = inverse_laplace_transform(
      &exact,
      &Expr::Identifier(s.to_string()),
      &Expr::Identifier(t.to_string()),
    )?;
    if !matches!(&transformed, Expr::FunctionCall { name, .. } if name == "InverseLaplaceTransform")
    {
      return crate::evaluator::evaluate_expr_to_expr(&call1("N", transformed))
        .map(Some);
    }
    seen.push(format!("{exact:?}"));
  }
  Ok(None)
}

/// Linearity over a sum with time-shifted terms, which the term-wise rules
/// of `inverse_laplace_inner` don't cover:
/// `1/s - E^(-2 s)/s` → `1 - HeavisideTheta[-2 + t]`. Each shifted term is
/// transformed on its own (by the second shift theorem), the unshifted
/// terms together, so a rational part keeps its combined closed form.
fn inverse_laplace_shifted_sum(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args } = expr else {
    return Ok(None);
  };
  if name != "Plus" {
    return Ok(None);
  }
  let is_shift = |f: &Expr| match as_func_args(f) {
    Some(("Power", pa)) if pa.len() == 2 => {
      matches!(pa[0], Expr::Constant(n) | Expr::Identifier(n) if n == "E")
        && depends_on(pa[1], s)
    }
    _ => false,
  };
  let has_shift = |term: &Expr| match as_func_args(term) {
    Some(("Times", fa)) => fa.iter().any(|f| is_shift(f)),
    _ => is_shift(term),
  };
  let (shifted, unshifted): (Vec<Expr>, Vec<Expr>) =
    args.iter().cloned().partition(|term| has_shift(term));
  if shifted.is_empty() {
    return Ok(None);
  }
  let s_id = id_expr(s);
  let t_id = id_expr(t);
  let is_unevaluated = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "InverseLaplaceTransform");
  let mut parts = Vec::with_capacity(shifted.len() + 1);
  if !unshifted.is_empty() {
    let part = inverse_laplace_transform(&plus(unshifted), &s_id, &t_id)?;
    if is_unevaluated(&part) {
      return Ok(None);
    }
    parts.push(part);
  }
  for term in &shifted {
    let part = inverse_laplace_transform(term, &s_id, &t_id)?;
    if is_unevaluated(&part) {
      return Ok(None);
    }
    parts.push(part);
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(parts)).map(Some)
}

/// The second shift theorem: `E^(-a s) G(s)` with `a > 0` transforms to
/// `g(t - a) HeavisideTheta[t - a]`, `g` the transform of `G`. The shifted
/// exponentials have their exponents expanded, a machine constant part
/// pulled out as a factor (`E^(2/3 - t/3)`, `1.72539/E^(0.454545 t)`).
fn inverse_laplace_time_shift(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args } = expr else {
    return Ok(None);
  };
  if name != "Times" {
    return Ok(None);
  }
  let is_e =
    |b: &Expr| matches!(b, Expr::Constant(n) | Expr::Identifier(n) if n == "E");
  let mut shift: Option<(usize, Expr)> = None;
  let power_parts = |f: &Expr| -> Option<(Expr, Expr)> {
    match f {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((args[0].clone(), args[1].clone()))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((left.as_ref().clone(), right.as_ref().clone())),
      _ => None,
    }
  };
  for (i, f) in args.iter().enumerate() {
    if let Some((base, exponent)) = power_parts(f)
      && is_e(&base)
      && let pa = [base, exponent]
      && let Some(k) = extract_linear_coeff(&pa[1], s)
      && crate::functions::math_ast::try_eval_to_f64(&k)
        .is_some_and(|v| v < 0.0)
      && crate::evaluator::evaluate_expr_to_expr(&crate::helpers::minus2(
        pa[1].clone(),
        times(vec![k.clone(), id_expr(s)]),
      ))
      .is_ok_and(|r| matches!(r, Expr::Integer(0)))
    {
      shift = Some((i, k));
      break;
    }
  }
  let Some((index, k)) = shift else {
    return Ok(None);
  };
  let rest: Vec<Expr> = args
    .iter()
    .enumerate()
    .filter(|(i, _)| *i != index)
    .map(|(_, a)| a.clone())
    .collect();
  let rest = crate::evaluator::evaluate_expr_to_expr(&times(rest))?;
  // A constant times the shift is a shifted DiracDelta, which the plain
  // rules give without a step factor.
  if !depends_on(&rest, s) {
    return Ok(None);
  }
  let g = inverse_laplace_transform(&rest, &id_expr(s), &id_expr(t))?;
  if matches!(&g, Expr::FunctionCall { name, .. } if name == "InverseLaplaceTransform")
  {
    return Ok(None);
  }
  // t - a with a = -k.
  let shifted_t = plus(vec![id_expr(t), k]);
  let shifted = crate::syntax::substitute_variable(&g, t, &shifted_t);
  let shifted = crate::evaluator::evaluate_expr_to_expr(&shifted)?;
  fn expand_exponents(e: &Expr) -> Expr {
    let mapped = crate::syntax::map_children(e, &expand_exponents);
    let parts = match &mapped {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some(vec![args[0].clone(), args[1].clone()])
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some(vec![left.as_ref().clone(), right.as_ref().clone()]),
      _ => None,
    };
    if let Some(args) = parts
      && matches!(&args[0], Expr::Constant(n) | Expr::Identifier(n) if n == "E")
    {
      let expanded = crate::evaluator::evaluate_function_call_ast(
        "Expand",
        std::slice::from_ref(&args[1]),
      )
      .unwrap_or_else(|_| args[1].clone());
      // A machine constant term of the exponent becomes a numeric factor.
      if let Expr::FunctionCall {
        name: pn,
        args: terms,
      } = &expanded
        && pn == "Plus"
        && let Some(pos) = terms.iter().position(|t| matches!(t, Expr::Real(_)))
      {
        let constant = terms[pos].clone();
        let others: Vec<Expr> = terms
          .iter()
          .enumerate()
          .filter(|(i, _)| *i != pos)
          .map(|(_, t)| t.clone())
          .collect();
        return times(vec![
          call("Exp", vec![constant]),
          pow(args[0].clone(), plus(others)),
        ]);
      }
      return pow(args[0].clone(), expanded);
    }
    mapped
  }
  let result = times(vec![
    expand_exponents(&shifted),
    call1("HeavisideTheta", shifted_t),
  ]);
  crate::evaluator::evaluate_expr_to_expr(&result).map(Some)
}

/// Two-variable inverse Laplace transform L^-1_{p, q}[F](x, y).
///
/// We don't implement the general Efros theorem; instead we recognize a
/// small library of F shapes whose closed-form inverses are documented
/// in standard references and match wolframscript:
///
///   F = 1/(p*q)         → 1
///   F = 1/(p + q)       → DiracDelta[-x + y]
///   F = 1/(1 + p*q)     → BesselJ[0, 2*Sqrt[x]*Sqrt[y]]
///   F = 1/Sqrt[1 + p*q] → Cosh[2*Sqrt[-(x*y)]]/(Pi*Sqrt[x]*Sqrt[y])
/// `c/(a + b p q)` in two variables transforms to
/// `c/b BesselJ[0, 2 Sqrt[a/b] Sqrt[x] Sqrt[y]]`.
fn inverse_laplace_2d_bessel(
  expr: &Expr,
  p: &str,
  q: &str,
  x: &str,
  y: &str,
) -> Option<Expr> {
  let evaluate = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let free = |e: &Expr| !depends_on(e, p) && !depends_on(e, q);
  let (num, den) =
    crate::functions::polynomial_ast::together::extract_num_den(expr);
  let terms = crate::functions::polynomial_ast::collect_additive_terms(&den);
  let [first, second] = &terms[..] else {
    return None;
  };
  let (a, product) = if free(first) {
    (first, second)
  } else {
    (second, first)
  };
  let b = evaluate(div2(product.clone(), times2(id_expr(p), id_expr(q))))?;
  if !free(&num) || !free(a) || !free(&b) {
    return None;
  }
  let ratio = evaluate(div2(a.clone(), b.clone()))?;
  let (head, ratio) = if crate::functions::math_ast::term_is_negative(&ratio) {
    ("BesselI", evaluate(neg1(ratio))?)
  } else {
    ("BesselJ", ratio)
  };
  let mut factors = vec![Expr::Integer(2)];
  if crate::functions::predicate_ast::is_numeric_q(&ratio) {
    factors.extend([make_sqrt(ratio), make_sqrt(id_expr(x))]);
  } else {
    factors.push(make_sqrt(evaluate(times2(ratio, id_expr(x)))?));
  }
  factors.push(make_sqrt(id_expr(y)));
  Some(times2(
    div2(num, b),
    call(head, vec![Expr::Integer(0), times(factors)]),
  ))
}

fn inverse_laplace_2d(
  expr: &Expr,
  p: &str,
  q: &str,
  x: &str,
  y: &str,
) -> Option<Expr> {
  if let Some(result) = inverse_laplace_2d_bessel(expr, p, q, x, y) {
    return Some(result);
  }
  // F = 1/(p*q): extract num/den and check denominator = p*q.
  let (num, den) =
    crate::functions::polynomial_ast::together::extract_num_den(expr);

  let is_product_pq = |e: &Expr| -> bool {
    // Match p*q or q*p in any AST shape.
    let extract_factors = |e: &Expr| -> Vec<Expr> {
      if let Some((fname, fargs)) = as_func_args(e)
        && fname == "Times"
      {
        return fargs.iter().map(|f| (*f).clone()).collect();
      }
      if let Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } = e
      {
        return vec![(**left).clone(), (**right).clone()];
      }
      vec![e.clone()]
    };
    let factors = extract_factors(e);
    if factors.len() != 2 {
      return false;
    }
    let has_p = factors
      .iter()
      .any(|f| matches!(f, Expr::Identifier(n) if n == p));
    let has_q = factors
      .iter()
      .any(|f| matches!(f, Expr::Identifier(n) if n == q));
    has_p && has_q
  };

  let is_sum_pq = |e: &Expr| -> bool {
    let extract_terms = |e: &Expr| -> Vec<Expr> {
      if let Some((fname, fargs)) = as_func_args(e)
        && fname == "Plus"
      {
        return fargs.iter().map(|f| (*f).clone()).collect();
      }
      if let Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } = e
      {
        return vec![(**left).clone(), (**right).clone()];
      }
      vec![e.clone()]
    };
    let terms = extract_terms(e);
    if terms.len() != 2 {
      return false;
    }
    let has_p = terms
      .iter()
      .any(|f| matches!(f, Expr::Identifier(n) if n == p));
    let has_q = terms
      .iter()
      .any(|f| matches!(f, Expr::Identifier(n) if n == q));
    has_p && has_q
  };

  let is_one_plus_pq = |e: &Expr| -> bool {
    // 1 + p*q in any order.
    let extract_terms = |e: &Expr| -> Vec<Expr> {
      if let Some((fname, fargs)) = as_func_args(e)
        && fname == "Plus"
      {
        return fargs.iter().map(|f| (*f).clone()).collect();
      }
      if let Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } = e
      {
        return vec![(**left).clone(), (**right).clone()];
      }
      vec![e.clone()]
    };
    let terms = extract_terms(e);
    if terms.len() != 2 {
      return false;
    }
    let has_one = terms.iter().any(|t| matches!(t, Expr::Integer(1)));
    let has_pq = terms.iter().any(is_product_pq);
    has_one && has_pq
  };

  let sqrt_x = || call1("Sqrt", id_expr(x));
  let sqrt_y = || call1("Sqrt", id_expr(y));

  // Case 1: F = 1/(p*q) → 1.
  if matches!(&num, Expr::Integer(1)) && is_product_pq(&den) {
    return Some(Expr::Integer(1));
  }

  // Case 2: F = 1/(p + q) → DiracDelta[-x + y].
  if matches!(&num, Expr::Integer(1)) && is_sum_pq(&den) {
    return Some(call1("DiracDelta", plus(vec![neg(id_expr(x)), id_expr(y)])));
  }

  // Case 3: F = 1/(1 + p*q) → BesselJ[0, 2*Sqrt[x]*Sqrt[y]].
  if matches!(&num, Expr::Integer(1)) && is_one_plus_pq(&den) {
    return Some(call(
      "BesselJ",
      vec![
        Expr::Integer(0),
        times(vec![Expr::Integer(2), sqrt_x(), sqrt_y()]),
      ],
    ));
  }

  // Case 4: F = 1/Sqrt[1 + p*q] → Cosh[2*Sqrt[-(x*y)]] / (Pi*Sqrt[x]*Sqrt[y]).
  // The denominator after `extract_num_den` peels one (-1) exponent off
  // Power[1 + p*q, -1/2]; what's left is Sqrt[1 + p*q] (or
  // (1 + p*q)^(1/2)). Match either form.
  let is_sqrt_one_plus_pq = |e: &Expr| -> bool {
    if let Expr::FunctionCall { name, args } = e
      && name == "Sqrt"
      && args.len() == 1
    {
      return is_one_plus_pq(&args[0]);
    }
    if let Some((fname, fargs)) = as_func_args(e)
      && fname == "Power"
      && fargs.len() == 2
      && let Expr::FunctionCall { name: rn, args: ra } = &fargs[1]
      && rn == "Rational"
      && ra.len() == 2
      && matches!(&ra[0], Expr::Integer(1))
      && matches!(&ra[1], Expr::Integer(2))
    {
      return is_one_plus_pq(fargs[0]);
    }
    false
  };
  if matches!(&num, Expr::Integer(1)) && is_sqrt_one_plus_pq(&den) {
    let neg_xy = times(vec![Expr::Integer(-1), id_expr(x), id_expr(y)]);
    let cosh_arg = times(vec![Expr::Integer(2), call1("Sqrt", neg_xy)]);
    let cosh = call1("Cosh", cosh_arg);
    let pi_sqrt_xy = times(vec![const_expr("Pi"), sqrt_x(), sqrt_y()]);
    return Some(div2(cosh, pi_sqrt_xy));
  }

  None
}

/// Try to compute inverse Laplace transform symbolically.
fn inverse_laplace_inner(expr: &Expr, s: &str, t: &str) -> Option<Expr> {
  // L^-1[c] = c * DiracDelta[t] for c independent of s.
  if !depends_on(expr, s) {
    let dirac = call1("DiracDelta", id_expr(t));
    if matches!(expr, Expr::Integer(1)) {
      return Some(dirac);
    }
    return Some(times(vec![expr.clone(), dirac]));
  }

  if let Some((fname, fargs)) = as_func_args(expr) {
    // L^-1[s^(-n)] = t^(n-1) / Gamma[n]
    if fname == "Power" && fargs.len() == 2 {
      if let Expr::Identifier(base) = fargs[0]
        && base == s
      {
        // s^(-n) → t^(n-1) / Gamma[n]  (where n > 0)
        // The exponent is fargs[1], which should be negative
        if let Expr::Integer(exp) = fargs[1]
          && *exp < 0
        {
          let n = -exp; // positive
          if n == 1 {
            // s^(-1) → 1
            return Some(Expr::Integer(1));
          }
          // s^(-n) → t^(n-1) / (n-1)!
          return Some(times(vec![
            pow(id_expr(t), Expr::Integer(n - 1)),
            pow(call1("Gamma", Expr::Integer(n)), Expr::Integer(-1)),
          ]));
        }
      }

      // L^-1[E^(k s)] = DiracDelta[t + k] (time shift). The exponent must be a
      // pure multiple of s (no s-independent additive part), otherwise the
      // constant factor E^b would be lost.
      let is_e = matches!(fargs[0], Expr::Constant(b) if b == "E")
        || matches!(fargs[0], Expr::Identifier(b) if b == "E");
      let exponent_is_sum = matches!(fargs[1], Expr::FunctionCall { name, .. } if name == "Plus")
        || matches!(
          fargs[1],
          Expr::BinaryOp {
            op: BinaryOperator::Plus,
            ..
          }
        );
      if is_e
        && !exponent_is_sum
        && let Some(k) = extract_linear_coeff(fargs[1], s)
      {
        return Some(call("DiracDelta", vec![plus(vec![id_expr(t), k])]));
      }

      // L^-1[(s^2 + a^2)^(-1)] = Sin[a*t] / a, and the hyperbolic counterpart
      // L^-1[(s^2 - a^2)^(-1)] = Sinh[a*t] / a (a negative constant term).
      if matches!(fargs[1], Expr::Integer(-1))
        && let Some(a_squared) = extract_s_squared_plus_const(fargs[0], s)
      {
        let (a, func) = match negative_const_magnitude(&a_squared) {
          Some(c) => (sqrt_of_expr(&c), "Sinh"),
          None => (sqrt_of_expr(&a_squared), "Sin"),
        };
        return Some(times(vec![
          pow(a.clone(), Expr::Integer(-1)),
          call(func, vec![times(vec![a, id_expr(t)])]),
        ]));
      }

      // L^-1[(s^2 + a^2)^(-1/2)] = BesselJ[0, a*t], and the hyperbolic
      // counterpart L^-1[(s^2 - a^2)^(-1/2)] = BesselI[0, a*t] (a negative
      // constant term).
      if is_rational_literal(fargs[1], -1, 2)
        && let Some(a_squared) = extract_s_squared_plus_const(fargs[0], s)
      {
        let (a, func) = match negative_const_magnitude(&a_squared) {
          Some(c) => (sqrt_of_expr(&c), "BesselI"),
          None => (sqrt_of_expr(&a_squared), "BesselJ"),
        };
        return Some(call(
          func,
          vec![Expr::Integer(0), times(vec![a, id_expr(t)])],
        ));
      }

      // L^-1[(s + c)^(-n)] = t^(n-1) E^(-c t) / Gamma[n] for a negative
      // rational (non-integer) exponent -n, e.g. 1/Sqrt[s + c].
      if let Expr::FunctionCall { name, args } = fargs[1]
        && name == "Rational"
        && args.len() == 2
        && let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1])
        && *p < 0
        && *q > 1
      {
        let shift = match fargs[0] {
          Expr::Identifier(v) if v == s => Some(Expr::Integer(0)),
          base => extract_linear_s_offset(base, s),
        };
        if let Some(c) = shift {
          let n = fargs[1].clone();
          let n = crate::evaluator::evaluate_expr_to_expr(&neg(n)).ok()?;
          let t_id = id_expr(t);
          return Some(times(vec![
            pow(t_id.clone(), plus(vec![n.clone(), Expr::Integer(-1)])),
            pow(const_expr("E"), times(vec![Expr::Integer(-1), c, t_id])),
            pow(call1("Gamma", n), Expr::Integer(-1)),
          ]));
        }
      }

      // L^-1[(s - a)^(-1)] = E^(a*t) or L^-1[(s + a)^(-1)] = E^(-a*t)
      if let Expr::Integer(-1) = fargs[1] {
        // Check if fargs[0] is (s + something) or (s - something)
        if let Some(neg_a) = extract_linear_s_offset(fargs[0], s) {
          // (s + neg_a)^(-1) → E^(-neg_a * t)
          let exponent = times(vec![Expr::Integer(-1), neg_a, id_expr(t)]);
          return Some(pow(const_expr("E"), exponent));
        }
      }
    }

    // L^-1[a/(s^2 + a^2)] = Sin[a*t] and L^-1[s/(s^2 + a^2)] = Cos[a*t]
    if fname == "Times" && fargs.len() == 2 {
      // L^-1[Log[k s]/s] = Log[k] - EulerGamma - Log[t] for k independent of s.
      let log_over_s = [(0, 1), (1, 0)].iter().find_map(|&(i, j)| {
        let is_inv_s = matches!(
          as_func_args(fargs[j]),
          Some(("Power", pa)) if pa.len() == 2
            && matches!(pa[0], Expr::Identifier(v) if v == s)
            && matches!(pa[1], Expr::Integer(-1))
        );
        if !is_inv_s {
          return None;
        }
        let (ln, la) = as_func_args(fargs[i])?;
        if ln != "Log" || la.len() != 1 {
          return None;
        }
        match la[0] {
          Expr::Identifier(v) if v == s => Some(Expr::Integer(1)),
          inner => {
            let (n2, fa) = as_func_args(inner)?;
            if n2 != "Times" {
              return None;
            }
            let (dep, rest): (Vec<Expr>, Vec<Expr>) =
              fa.into_iter().cloned().partition(|x| depends_on(x, s));
            if dep.len() == 1
              && matches!(&dep[0], Expr::Identifier(v) if v == s)
            {
              Some(times(rest))
            } else {
              None
            }
          }
        }
      });
      if let Some(k) = log_over_s {
        return Some(plus(vec![
          call1("Log", k),
          neg(const_expr("EulerGamma")),
          times(vec![Expr::Integer(-1), call1("Log", id_expr(t))]),
        ]));
      }
      // Check for pattern: X * (s^2 + a^2)^(-1)
      let (numerator, denom_base) = if is_power_neg1(fargs[1]) {
        (fargs[0], get_power_base(fargs[1]))
      } else if is_power_neg1(fargs[0]) {
        (fargs[1], get_power_base(fargs[0]))
      } else {
        (fargs[0], None)
      };

      if let Some(denom) = denom_base {
        // Check if denom is s^2 +/- a^2. A negative constant term gives the
        // hyperbolic forms: s/(s^2 - a^2) → Cosh[a t], 1/(s^2 - a^2) → Sinh[a t]/a.
        if let Some(a_squared) = extract_s_squared_plus_const(denom, s) {
          let (a, cos_name, sin_name) =
            match negative_const_magnitude(&a_squared) {
              Some(c) => (sqrt_of_expr(&c), "Cosh", "Sinh"),
              None => (sqrt_of_expr(&a_squared), "Cos", "Sin"),
            };
          // numerator / (s^2 + a^2)
          if let Expr::Identifier(n) = numerator
            && n == s
          {
            // s / (s^2 + a^2) → Cos[a t]  (or Cosh[a t])
            return Some(call(cos_name, vec![times(vec![a, id_expr(t)])]));
          }
          // For numerator/(s^2 + a^2) → (numerator/a) * Sin[a*t]
          if !depends_on(numerator, s) {
            return Some(times(vec![
              numerator.clone(),
              pow(a.clone(), Expr::Integer(-1)),
              call(sin_name, vec![times(vec![a, id_expr(t)])]),
            ]));
          }
        }
      }
    }

    // Linearity: L^-1[a + b] = L^-1[a] + L^-1[b]
    if fname == "Plus" {
      let mut terms = Vec::new();
      for arg in &fargs {
        terms.push(inverse_laplace_inner(arg, s, t)?);
      }
      return Some(plus(terms));
    }

    // Linearity: L^-1[c * F(s)] = c * L^-1[F(s)] where c doesn't depend on s
    if fname == "Times" && fargs.len() >= 2 {
      let mut constants = Vec::new();
      let mut s_dependent = Vec::new();
      for arg in &fargs {
        if depends_on(arg, s) {
          s_dependent.push((*arg).clone());
        } else {
          constants.push((*arg).clone());
        }
      }
      if !constants.is_empty() && !s_dependent.is_empty() {
        let s_part = if s_dependent.len() == 1 {
          s_dependent[0].clone()
        } else {
          times(s_dependent)
        };
        if let Some(inv) = inverse_laplace_inner(&s_part, s, t) {
          constants.push(inv);
          return Some(times(constants));
        }
      }
    }
  }

  // A proper rational function with exact (integer/rational) coefficients
  // is inverted exactly, term by term, off its partial-fraction
  // decomposition — repeated poles included.
  if let Some(result) = inverse_laplace_exact_rational(expr, s, t) {
    return Some(result);
  }

  // Exact coefficients keep the result exact, with the roots of the
  // denominator as radicals or `Root` objects.
  if !crate::syntax::contains_inexact(expr)
    && let Some(result) = inverse_laplace_by_roots(expr, s, t)
  {
    return Some(result);
  }

  // Last resort: a general partial-fraction inversion for a proper
  // rational function with purely numeric coefficients, e.g. a
  // Demonstrations transfer function whose denominator is a cubic or
  // higher — past what the specific pole shapes above cover.
  if let Some(result) = inverse_laplace_partial_fractions(expr, s, t) {
    return Some(result);
  }

  if let Some(result) =
    crate::functions::laplace_rules::inverse_of_tables(expr, s, t)
  {
    return Some(result);
  }
  // A power of a quadratic with symbolic coefficients.
  let quotient =
    crate::functions::together_ast(std::slice::from_ref(expr)).ok()?;
  if let (Ok(num), Ok(den)) = (
    crate::functions::numerator_ast(std::slice::from_ref(&quotient)),
    crate::functions::denominator_ast(&[quotient]),
  ) && let Some(("Power", power)) = as_func_args(&den)
    && let [base, Expr::Integer(k)] = &power[..]
    && let Some(result) =
      crate::functions::laplace_rules::inverse_of_repeated_quadratic(
        &num, base, *k, s, t,
      )
  {
    return Some(result);
  }

  // A rational function with symbolic coefficients (`1/(s (s^2 + a^2))`,
  // `1/(s (s^2 + Pi^2))`): split it with Apart and invert the terms, each
  // of which matches one of the single-pole shapes above.
  if let Some(result) = inverse_laplace_symbolic_apart(expr, s, t) {
    return Some(result);
  }

  None
}

/// Inverse transform of a rational function in `s` with symbolic
/// coefficients, term by term off its `Apart` decomposition. `None` when
/// `Apart` leaves the expression in one piece or a term has no rule.
fn inverse_laplace_symbolic_apart(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Option<Expr> {
  let s_id = id_expr(s);
  let combined =
    crate::functions::together_ast(std::slice::from_ref(expr)).ok()?;
  let num =
    crate::functions::numerator_ast(std::slice::from_ref(&combined)).ok()?;
  let den = crate::functions::denominator_ast(&[combined]).ok()?;
  if !crate::functions::polynomial_ast::is_polynomial(&num, s)
    || !crate::functions::polynomial_ast::is_polynomial(&den, s)
    || !depends_on(&den, s)
  {
    return None;
  }
  let decomposed =
    crate::functions::polynomial_ast::apart_ast(&[expr.clone(), s_id]).ok()?;
  let decomposed = crate::evaluator::evaluate_expr_to_expr(&decomposed).ok()?;
  let Expr::FunctionCall { name, args } = &decomposed else {
    return None;
  };
  if name != "Plus" {
    return None;
  }
  let mut inverted = Vec::with_capacity(args.len());
  for term in args {
    inverted.push(inverse_laplace_inner(term, s, t)?);
  }
  Some(plus(inverted))
}

/// Exact inversion of a proper rational function `P(s)/Q(s)` whose
/// coefficients are exact numbers.
///
/// `Apart` splits it into terms over a single power of an irreducible
/// factor, and each term has a closed-form inverse:
///
///   c/(s - r)^k                → c t^(k-1) E^(r t)/(k-1)!
///   (A s + B)/(s^2 + p s + q)  → E^(a t) (A Cos[w t] + ((B + A a)/w) Sin[w t])
///                                with a = -p/2, w = Sqrt[q - p^2/4]
///
/// and the real-root counterpart of the quadratic (an irreducible-over-Q
/// factor with irrational roots, e.g. `s^2 - 2`) uses `Cosh`/`Sinh` with
/// `w = Sqrt[p^2/4 - q]`. An improper fraction keeps a polynomial part,
/// which `Apart` hands over as its own term and which inverts to
/// `DiracDelta` derivatives (`L^-1[s^k] = DiracDelta^(k)[t]`). Anything
/// else — a repeated quadratic factor, a symbolic or machine-number
/// coefficient — returns `None` so the caller can fall back to its
/// numeric residue sum.
fn inverse_laplace_exact_rational(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Option<Expr> {
  let s_id = id_expr(s);
  let combined =
    crate::functions::together_ast(std::slice::from_ref(expr)).ok()?;
  let num_expr =
    crate::functions::numerator_ast(std::slice::from_ref(&combined)).ok()?;
  let den_expr = crate::functions::denominator_ast(&[combined]).ok()?;
  // Exact coefficients only — a float anywhere routes to the numeric
  // fallback, which is what produced the answer before this path existed.
  polynomial_exact_coeffs(&num_expr, &s_id)?;
  polynomial_exact_coeffs(&den_expr, &s_id)?;

  let decomposed =
    crate::functions::polynomial_ast::apart_ast(&[expr.clone(), s_id.clone()])
      .ok()?;
  let decomposed = crate::evaluator::evaluate_expr_to_expr(&decomposed).ok()?;
  let terms: Vec<Expr> = match &decomposed {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    other => vec![other.clone()],
  };

  let mut inverted = Vec::with_capacity(terms.len());
  let mut repeated = false;
  for term in &terms {
    let inverse = inverse_laplace_exact_term(term, s, t)?;
    // (`t` next to a wave comes from a repeated quadratic factor.)
    repeated |= contains_head(&inverse, t, &["Sin", "Cos"])
      && inverse_laplace_repeats(term, s);
    inverted.push(inverse);
  }
  let sum = crate::evaluator::evaluate_expr_to_expr(&plus(inverted)).ok()?;
  if repeated && terms.len() > 1 {
    use crate::functions::dsolve_tools::{ev, together};
    return Some(together(ev("Expand", vec![sum])));
  }
  // wolframscript simplifies the residue sum before returning it, which
  // for distinct poles means collecting the exponentials:
  // `E^(-t)/2 - E^(-2 t) + E^(-3 t)/2` comes back as
  // `(-1 + E^t)^2/(2 E^(3 t))`. Apply the same regrouping, on the same
  // cost test Simplify uses.
  // Three and more distinct real poles go over one denominator:
  // `(3 - 5*E^(2*t) + 2*E^(5*t))/(30*E^(3*t))`.
  let simple_real_poles = terms.len() > 2
    && terms.iter().all(|term| {
      use crate::functions::dsolve_tools::ev;
      let denominator = ev("Denominator", vec![term.clone()]);
      matches!(
        ev("Exponent", vec![denominator, s_id.clone()]),
        Expr::Integer(1)
      )
    });
  if simple_real_poles {
    return crate::evaluator::evaluate_expr_to_expr(&call1("Simplify", sum))
      .ok();
  }
  let count = crate::functions::polynomial_ast::wl_simplify_count;
  // A double pole gives exponentials with polynomials: one fraction with the
  // numerator collected, `(1 + E^(3 t) (-1 + 3 t))/(9 E^(2 t))`.
  if let Some(collected) = double_pole_sum(&terms, &sum, s)
    && count(&collected) <= count(&sum)
  {
    return Some(collected);
  }
  Some(
    crate::functions::polynomial_ast::factor_exponential_sum(&sum)
      .filter(|regrouped| count(regrouped) <= count(&sum))
      .unwrap_or(sum),
  )
}

/// The inverse `sum` of partial fractions with real poles, one of them of
/// the second order and none higher, in the form wolframscript gives it.
fn double_pole_sum(terms: &[Expr], sum: &Expr, s: &str) -> Option<Expr> {
  use crate::functions::dsolve_tools::ev;
  let s_id = id_expr(s);
  let mut double = false;
  let mut at_zero = false;
  let mut double_at_zero = false;
  for term in terms {
    let denominator = ev("Denominator", vec![term.clone()]);
    let mut second_order = false;
    match ev("Exponent", vec![denominator.clone(), s_id.clone()]) {
      Expr::Integer(1) => {}
      Expr::Integer(2)
        if crate::functions::polynomial_ast::collect_multiplicative_factors(
          &denominator,
        )
        .iter()
        .any(|f| {
          crate::functions::symbolic_sums::as_power(f).is_some_and(
            |(base, k)| matches!(k, Expr::Integer(2)) && depends_on(&base, s),
          )
        }) =>
      {
        double = true;
        second_order = true;
      }
      _ => return None,
    }
    let value =
      crate::syntax::substitute_variable(&denominator, s, &Expr::Integer(0));
    let vanishes = matches!(
      crate::evaluator::evaluate_expr_to_expr(&value),
      Ok(Expr::Integer(0))
    );
    at_zero |= vanishes;
    double_at_zero |= vanishes && second_order;
  }
  if !double || (at_zero && !double_at_zero) {
    return None;
  }
  let whole = ev("Together", vec![sum.clone()]);
  if at_zero {
    // Without exponentials next to `t` the numbers alone come out.
    return Some(ev("Simplify", vec![sum.clone()]));
  }
  let numerator = ev("Simplify", vec![ev("Numerator", vec![whole.clone()])]);
  let collected = crate::evaluator::evaluate_expr_to_expr(&div2(
    numerator,
    ev("Denominator", vec![whole]),
  ))
  .ok()?;
  let count = crate::functions::polynomial_ast::wl_simplify_count;
  let simplified = ev("Simplify", vec![collected.clone()]);
  Some(if count(&simplified) == count(&collected) {
    simplified
  } else {
    collected
  })
}

/// Whether a term has a power of a quadratic in its denominator.
fn inverse_laplace_repeats(term: &Expr, s: &str) -> bool {
  use crate::functions::dsolve_tools::ev;
  crate::functions::polynomial_ast::collect_multiplicative_factors(&ev(
    "Denominator",
    vec![term.clone()],
  ))
  .iter()
  .any(|f| {
    matches!(as_func_args(f), Some(("Power", p))
      if p.len() == 2 && depends_on(p[0], s))
  })
}

/// Inverse-transform one `Apart` term — see `inverse_laplace_exact_rational`
/// for the closed forms. `None` for any shape outside them.
fn inverse_laplace_exact_term(term: &Expr, s: &str, t: &str) -> Option<Expr> {
  let s_id = id_expr(s);
  let t_id = id_expr(t);
  let factors: Vec<Expr> = match as_func_args(term) {
    Some(("Times", args)) => args.into_iter().cloned().collect(),
    _ => vec![term.clone()],
  };

  // Split the factors into the s-free coefficient, the numerator (every
  // remaining positive-power factor) and the one negative power that
  // carries the pole.
  let mut coeff: Vec<Expr> = Vec::new();
  let mut numerator: Vec<Expr> = Vec::new();
  let mut pole: Option<(Expr, i128)> = None;
  for factor in &factors {
    if !depends_on(factor, s) {
      coeff.push(factor.clone());
      continue;
    }
    match as_func_args(factor) {
      Some((name, args))
        if name == "Power"
          && args.len() == 2
          && matches!(args[1], Expr::Integer(n) if *n < 0) =>
      {
        let Expr::Integer(n) = args[1] else {
          return None;
        };
        if pole.is_some() {
          return None;
        }
        pole = Some((args[0].clone(), -n));
      }
      _ => numerator.push(factor.clone()),
    }
  }
  let coeff = if coeff.is_empty() {
    Expr::Integer(1)
  } else {
    times(coeff)
  };
  let num = if numerator.is_empty() {
    Expr::Integer(1)
  } else {
    times(numerator)
  };

  // No pole at all: the polynomial part of an improper fraction, whose
  // inverse is the matching sum of DiracDelta derivatives.
  let Some((den, k)) = pole else {
    let coeffs = polynomial_exact_coeffs(&times(vec![coeff, num]), &s_id)?;
    let terms: Vec<Expr> = coeffs
      .iter()
      .enumerate()
      .map(|(degree, c)| {
        times(vec![c.clone(), dirac_delta_derivative(degree as i128, t)])
      })
      .collect();
    return Some(plus(terms));
  };

  let den_coeffs = polynomial_exact_coeffs(&den, &s_id)?;
  let num_coeffs = polynomial_exact_coeffs(&num, &s_id)?;
  match den_coeffs.len() {
    // Linear factor `c1 s + c0`, to the k-th power: the pole sits at
    // r = -c0/c1 and the factor contributes c1^-k.
    2 => {
      if num_coeffs.len() > 1 {
        return None;
      }
      let (c0, c1) = (&den_coeffs[0], &den_coeffs[1]);
      let root = times(vec![
        Expr::Integer(-1),
        c0.clone(),
        pow(c1.clone(), Expr::Integer(-1)),
      ]);
      let mut parts = vec![
        coeff,
        num,
        pow(c1.clone(), Expr::Integer(-k)),
        pow(call1("Factorial", Expr::Integer(k - 1)), Expr::Integer(-1)),
        pow(const_expr("E"), times(vec![root, t_id.clone()])),
      ];
      if k > 1 {
        parts.push(pow(t_id, Expr::Integer(k - 1)));
      }
      Some(times(parts))
    }
    // Irreducible quadratic `c2 s^2 + c1 s + c0`, first power only.
    3 => {
      if k != 1 {
        return Some(times(vec![
          coeff,
          crate::functions::laplace_rules::inverse_of_repeated_quadratic(
            &num, &den, k, s, t,
          )?,
        ]));
      }
      if num_coeffs.len() > 2 {
        return None;
      }
      let c2 = &den_coeffs[2];
      let inv_c2 = pow(c2.clone(), Expr::Integer(-1));
      let monic = |c: &Expr| times(vec![c.clone(), inv_c2.clone()]);
      let p = monic(&den_coeffs[1]);
      let q = monic(&den_coeffs[0]);
      // a = -p/2, and the pole pair sits at a ± Sqrt[a^2 - q].
      let a = times(vec![
        call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
        p,
      ]);
      let a = crate::evaluator::evaluate_expr_to_expr(&a).ok()?;
      let disc = plus(vec![pow(a.clone(), Expr::Integer(2)), neg(q.clone())]);
      let disc = crate::evaluator::evaluate_expr_to_expr(&disc).ok()?;
      let disc_value = literal_value(&disc)?;
      // A pair of complex poles oscillates, a pair of real (irrational)
      // ones grows hyperbolically.
      let (w2, cos_name, sin_name) = if disc_value < 0.0 {
        (neg(disc.clone()), "Cos", "Sin")
      } else {
        (disc.clone(), "Cosh", "Sinh")
      };
      let w = call1("Sqrt", w2);
      let w = crate::evaluator::evaluate_expr_to_expr(&w).ok()?;
      let big_a = num_coeffs.get(1).cloned().unwrap_or(Expr::Integer(0));
      let big_b = num_coeffs.first().cloned().unwrap_or(Expr::Integer(0));
      // (A s + B)/((s - a)^2 + w^2)
      //   = A E^(a t) Cos[w t] + ((B + A a)/w) E^(a t) Sin[w t]
      let sin_coeff = times(vec![
        plus(vec![big_b, times(vec![big_a.clone(), a.clone()])]),
        pow(w.clone(), Expr::Integer(-1)),
      ]);
      let wt = times(vec![w, t_id.clone()]);
      let oscillation = plus(vec![
        times(vec![big_a, call1(cos_name, wt.clone())]),
        times(vec![sin_coeff, call1(sin_name, wt)]),
      ]);
      Some(times(vec![
        coeff,
        inv_c2,
        pow(const_expr("E"), times(vec![a, t_id])),
        oscillation,
      ]))
    }
    _ => None,
  }
}

/// `DiracDelta^(k)[t]`: the k-th derivative of `DiracDelta` at `t`, and
/// plain `DiracDelta[t]` for k = 0. This is `L^-1[s^k]`.
fn dirac_delta_derivative(k: i128, t: &str) -> Expr {
  let t_id = id_expr(t);
  if k == 0 {
    return call1("DiracDelta", t_id);
  }
  Expr::CurriedCall {
    func: Box::new(Expr::CurriedCall {
      func: Box::new(call1("Derivative", Expr::Integer(k))),
      args: vec![id_expr("DiracDelta")],
    }),
    args: vec![t_id],
  }
}

/// `CoefficientList[poly, var]` as exact numbers, lowest degree first.
/// `None` if any coefficient isn't an exact number once evaluated — a
/// machine real, a symbol or anything else keeps the caller on its
/// numeric path.
fn polynomial_exact_coeffs(poly: &Expr, var: &Expr) -> Option<Vec<Expr>> {
  let list =
    crate::functions::coefficient_list_quiet(&[poly.clone(), var.clone()])
      .ok()?;
  let Expr::List(ref items) = list else {
    return None;
  };
  items
    .iter()
    .map(|item| {
      let evaluated = crate::evaluator::evaluate_expr_to_expr(item).ok()?;
      is_exact_number(&evaluated).then_some(evaluated)
    })
    .collect()
}

/// Is this an exact number — an integer, a rational, or a `Times`/`Plus`
/// built only from those? (`Apart` hands back coefficients like
/// `Rational[-1, 5]` already evaluated, so a shallow check suffices.)
fn is_exact_number(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_) => true,
    Expr::FunctionCall { name, args } if name == "Rational" => {
      args.len() == 2 && args.iter().all(is_exact_number)
    }
    _ => false,
  }
}

/// The inverse transform of a proper quotient of polynomials with distinct
/// roots `r` of the denominator `q`, `Σ p(r)/q'(r) E^(r t)`. The terms of two
/// conjugate roots are written with a cosine and a sine. Of the denominators
/// with symbols only `c s^n - a` is inverted.
fn inverse_laplace_by_roots(expr: &Expr, s: &str, t: &str) -> Option<Expr> {
  use crate::functions::math_ast::try_extract_complex_float;
  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let combined =
    crate::functions::together_ast(std::slice::from_ref(expr)).ok()?;
  let above =
    crate::functions::numerator_ast(std::slice::from_ref(&combined)).ok()?;
  let below = crate::functions::denominator_ast(&[combined]).ok()?;
  let variable = id_expr(s);
  let coefficients = |poly: &Expr| -> Option<Vec<Expr>> {
    match crate::functions::coefficient_list_quiet(&[
      poly.clone(),
      variable.clone(),
    ])
    .ok()?
    {
      Expr::List(ref items) => Some(items.to_vec()),
      _ => None,
    }
  };
  let (p, q) = (coefficients(&above)?, coefficients(&below)?);
  if q.len() < 4 || p.len() >= q.len() {
    return None;
  }
  let numeric = p
    .iter()
    .chain(&q)
    .all(crate::functions::predicate_ast::is_numeric_q);
  let binomial = q[1..q.len() - 1]
    .iter()
    .all(|c| matches!(c, Expr::Integer(0)));
  if !(numeric || (binomial && q.len() <= 7))
    || p
      .iter()
      .chain(&q)
      .any(|c| crate::functions::polynomial_ast::contains_var(c, t))
  {
    return None;
  }
  let time = id_expr(t);
  // `1/(s^4 - k^4)`.
  if binomial && q.len() == 5 && p.len() == 1 {
    let fourth = ev(neg(div2(q[0].clone(), q[4].clone())))?;
    let positive = !crate::functions::predicate_ast::is_numeric_q(&fourth)
      || crate::functions::math_ast::try_eval_to_f64(&fourth)
        .is_some_and(|v| v > 0.0);
    if positive {
      let k = ev(call1(
        "PowerExpand$Inner",
        pow2(fourth, div2(Expr::Integer(1), Expr::Integer(4))),
      ))?;
      let growth = |n: i128| {
        pow2(
          const_expr("E"),
          times(vec![Expr::Integer(n), k.clone(), time.clone()]),
        )
      };
      return ev(div2(
        times2(
          p[0].clone(),
          plus(vec![
            Expr::Integer(-1),
            growth(2),
            times(vec![
              Expr::Integer(-2),
              growth(1),
              call1("Sin", times2(k.clone(), time.clone())),
            ]),
          ]),
        ),
        times(vec![
          Expr::Integer(4),
          q[4].clone(),
          pow2(k.clone(), Expr::Integer(3)),
          growth(1),
        ]),
      ));
    }
  }
  let equation = Expr::Comparison {
    operands: vec![below.clone(), Expr::Integer(0)],
    operators: vec![crate::syntax::ComparisonOp::Equal],
  };
  let solutions = crate::quietly(|| {
    crate::functions::polynomial_ast::solve_ast(&[equation, variable.clone()])
  })
  .ok()?;
  let Expr::List(ref solutions) = solutions else {
    return None;
  };
  let mut roots: Vec<Expr> = Vec::new();
  for solution in solutions {
    let Expr::List(rules) = solution else {
      return None;
    };
    let [Expr::Rule { replacement, .. }] = rules.as_slice() else {
      return None;
    };
    if roots
      .iter()
      .any(|r| crate::evaluator::expr_equal(r, replacement))
    {
      return None;
    }
    roots.push(replacement.as_ref().clone());
  }
  if roots.len() != q.len() - 1 {
    return None;
  }
  let slope = ev(call("D", vec![below, variable]))?;
  let residue = |root: &Expr| {
    ev(div2(
      crate::syntax::substitute_variable(&above, s, root),
      crate::syntax::substitute_variable(&slope, s, root),
    ))
  };
  let wave = |rate: Expr| pow2(const_expr("E"), times2(rate, time.clone()));
  if !numeric {
    let terms = roots
      .iter()
      .map(|root| Some(times2(residue(root)?, wave(root.clone()))))
      .collect::<Option<Vec<_>>>()?;
    return Some(plus(terms));
  }
  let mut terms = Vec::new();
  for root in &roots {
    let (_, im) = try_extract_complex_float(&ev(call1("N", root.clone()))?)?;
    let c = residue(root)?;
    if im.abs() < 1e-12 {
      terms.push(times2(c, wave(root.clone())));
    } else if im > 0.0 {
      let part = |name: &str, e: &Expr| {
        ev(call1("ComplexExpand", call1(name, e.clone())))
      };
      let angle = times2(part("Im", root)?, time.clone());
      terms.push(times2(
        wave(part("Re", root)?),
        plus2(
          times(vec![
            Expr::Integer(2),
            part("Re", &c)?,
            call1("Cos", angle.clone()),
          ]),
          times(vec![
            Expr::Integer(-2),
            part("Im", &c)?,
            call1("Sin", angle),
          ]),
        ),
      ));
    }
  }
  Some(plus(terms))
}

/// General numeric partial-fraction inversion for a proper rational
/// function `P(s)/Q(s)` with purely numeric coefficients — the case that
/// remains once a Manipulate control's numeric value has been substituted
/// into a transfer function, so none of `s`, `s^2 + a^2`, etc. patterns
/// above match a plain `1/(s+1)` or `1/(s^2+a^2)` shape.
///
/// Finds `Q`'s roots numerically (the same Durand-Kerner solver behind
/// `Roots`/`NRoots`) and sums simple-pole residues: a real root `r`
/// contributes `Residue * E^(r t)`, and each complex-conjugate pair
/// `a ± b i` contributes `E^(a t) (2 Re[Residue] Cos[b t] - 2
/// Im[Residue] Sin[b t])` (the residues of a conjugate pair are
/// themselves conjugates, so summing `Residue * E^((a+bi) t)` with its
/// conjugate term collapses to that real oscillation).
///
/// Returns `None` — leaving the call unevaluated, as before — whenever the
/// assumption doesn't hold: a coefficient isn't a plain number, the
/// fraction is improper, or `Q` has a repeated (or near-repeated) root,
/// which needs the different `t^k E^(r t)` term this simple-pole formula
/// doesn't produce.
fn inverse_laplace_partial_fractions(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Option<Expr> {
  let combined =
    crate::functions::together_ast(std::slice::from_ref(expr)).ok()?;
  let num_expr =
    crate::functions::numerator_ast(std::slice::from_ref(&combined)).ok()?;
  let den_expr = crate::functions::denominator_ast(&[combined]).ok()?;
  if !depends_on(&den_expr, s) {
    return None;
  }

  let s_id = id_expr(s);
  let num_coeffs = polynomial_f64_coeffs(&num_expr, &s_id)?;
  let den_coeffs = polynomial_f64_coeffs(&den_expr, &s_id)?;
  let den_degree = den_coeffs.len().checked_sub(1)?;
  if den_degree < 1 {
    // A constant "denominator" — not actually rational in s.
    return None;
  }
  // An improper fraction carries a polynomial part: divide it out, invert
  // it as DiracDelta derivatives and continue with the proper remainder.
  let (quotient, num_coeffs) = if num_coeffs.len() >= den_coeffs.len() {
    poly_divide_f64(&num_coeffs, &den_coeffs)
  } else {
    (Vec::new(), num_coeffs)
  };

  let roots =
    crate::functions::polynomial_ast::solve::durand_kerner_roots(&den_coeffs);
  let scale = roots
    .iter()
    .fold(1.0_f64, |m, &(re, im)| m.max(re.hypot(im)));
  for i in 0..roots.len() {
    for j in (i + 1)..roots.len() {
      let (ar, ai) = roots[i];
      let (br, bi) = roots[j];
      if (ar - br).hypot(ai - bi) < 1e-6 * scale {
        return None;
      }
    }
  }

  let deriv_coeffs: Vec<f64> = (1..den_coeffs.len())
    .map(|k| den_coeffs[k] * k as f64)
    .collect();

  let e_const = || const_expr("E");
  let t_id = || id_expr(t);

  let mut terms: Vec<Expr> = quotient
    .iter()
    .enumerate()
    .filter(|&(_, &c)| c != 0.0)
    .map(|(degree, &c)| {
      times(vec![
        Expr::Real(c),
        dirac_delta_derivative(degree as i128, t),
      ])
    })
    .collect();
  let mut consumed = vec![false; roots.len()];
  for i in 0..roots.len() {
    if consumed[i] {
      continue;
    }
    let (re, im) = roots[i];
    let (pr, pi) = eval_poly_complex(&num_coeffs, re, im);
    let (qr, qi) = eval_poly_complex(&deriv_coeffs, re, im);
    if qr == 0.0 && qi == 0.0 {
      return None;
    }
    let (rr, ri) = complex_div(pr, pi, qr, qi);
    let exp_part = pow(e_const(), times(vec![Expr::Real(re), t_id()]));
    if im.abs() < 1e-9 * scale.max(1.0) {
      terms.push(times(vec![Expr::Real(rr), exp_part]));
      continue;
    }
    let j = ((i + 1)..roots.len()).find(|&j| {
      let (br, bi) = roots[j];
      !consumed[j]
        && (br - re).abs() < 1e-6 * scale
        && (bi + im).abs() < 1e-6 * scale
    })?;
    consumed[j] = true;
    let cos_part = call("Cos", vec![times(vec![Expr::Real(im), t_id()])]);
    let sin_part = call("Sin", vec![times(vec![Expr::Real(im), t_id()])]);
    let oscillation = plus(vec![
      times(vec![Expr::Real(2.0 * rr), cos_part]),
      times(vec![Expr::Real(-2.0 * ri), sin_part]),
    ]);
    terms.push(times(vec![exp_part, oscillation]));
  }

  Some(plus(terms))
}

/// `CoefficientList[poly, var]`, converted to `f64`s from lowest to highest
/// degree. `None` if any coefficient isn't a plain number once evaluated,
/// which routes the caller back to leaving the call unevaluated.
pub(crate) fn polynomial_f64_coeffs(
  poly: &Expr,
  var: &Expr,
) -> Option<Vec<f64>> {
  let list =
    crate::functions::coefficient_list_quiet(&[poly.clone(), var.clone()])
      .ok()?;
  let Expr::List(ref items) = list else {
    return None;
  };
  items
    .iter()
    .map(|item| {
      let evaluated = crate::evaluator::evaluate_expr_to_expr(item).ok()?;
      literal_value(&evaluated)
    })
    .collect()
}

/// Divide one polynomial by another, both lowest-degree-first as from
/// `CoefficientList`, into `(quotient, remainder)`. Used to split off the
/// polynomial part of an improper fraction.
pub(crate) fn poly_divide_f64(
  num: &[f64],
  den: &[f64],
) -> (Vec<f64>, Vec<f64>) {
  let mut rem = num.to_vec();
  let den_degree = den.len() - 1;
  let lead = den[den_degree];
  let mut quotient = vec![0.0; rem.len().saturating_sub(den_degree)];
  while rem.len() > den_degree {
    let shift = rem.len() - 1 - den_degree;
    let factor = rem[rem.len() - 1] / lead;
    quotient[shift] = factor;
    for (k, d) in den.iter().enumerate() {
      rem[shift + k] -= factor * d;
    }
    rem.pop();
  }
  (quotient, rem)
}

/// Evaluate a real-coefficient polynomial (lowest-degree-first, as from
/// `CoefficientList`) at a complex point via Horner's method.
pub(crate) fn eval_poly_complex(
  coeffs: &[f64],
  zr: f64,
  zi: f64,
) -> (f64, f64) {
  let mut re = 0.0;
  let mut im = 0.0;
  for &c in coeffs.iter().rev() {
    let nr = re * zr - im * zi + c;
    let ni = re * zi + im * zr;
    re = nr;
    im = ni;
  }
  (re, im)
}

/// Complex division `(ar + ai i) / (br + bi i)`.
pub(crate) fn complex_div(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
  let denom = br * br + bi * bi;
  ((ar * br + ai * bi) / denom, (ai * br - ar * bi) / denom)
}

/// If `c` is a negative constant (a negative number, `Times[-1, X]`, or a
/// negative rational), return its positive magnitude. Used to route a
/// `1/(s^2 - c)` denominator to the hyperbolic Sinh/Cosh inverse transforms.
fn negative_const_magnitude(c: &Expr) -> Option<Expr> {
  match c {
    Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-n)),
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(-1)) =>
    {
      Some(args[1].clone())
    }
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(n) if *n < 0) =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
        Some(call("Rational", vec![Expr::Integer(-p), Expr::Integer(*q)]))
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Extract offset from s + c or Plus[s, c] form. Returns the constant part.
fn extract_linear_s_offset(expr: &Expr, s: &str) -> Option<Expr> {
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Plus"
    && fargs.len() == 2
  {
    if let Expr::Identifier(v) = fargs[0]
      && v == s
      && !depends_on(fargs[1], s)
    {
      return Some(fargs[1].clone());
    }
    if let Expr::Identifier(v) = fargs[1]
      && v == s
      && !depends_on(fargs[0], s)
    {
      return Some(fargs[0].clone());
    }
  }
  None
}

/// Check if expr is X^(-1)
fn is_power_neg1(expr: &Expr) -> bool {
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Power"
    && fargs.len() == 2
  {
    return matches!(fargs[1], Expr::Integer(-1));
  }
  false
}

/// Get base from X^(-1), returning X
fn get_power_base(expr: &Expr) -> Option<&Expr> {
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Power"
    && fargs.len() == 2
    && matches!(fargs[1], Expr::Integer(-1))
  {
    return Some(fargs[0]);
  }
  None
}

/// Try to extract the "a" from a^2 (i.e. Power[a, 2] → a, integer n → sqrt as integer if perfect square)
fn sqrt_of_expr(expr: &Expr) -> Expr {
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Power"
    && fargs.len() == 2
    && matches!(fargs[1], Expr::Integer(2))
  {
    return fargs[0].clone();
  }
  if let Expr::Integer(n) = expr {
    let root = (*n as f64).sqrt();
    if root == root.floor() && root >= 0.0 {
      return Expr::Integer(root as i128);
    }
  }
  // Fallback: return Sqrt[expr]
  pow(
    expr.clone(),
    call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
  )
}

/// Check if expr is s^2 + c where c doesn't depend on s. Returns c.
/// True when `expr` is the exact rational literal `num/den`, in either the
/// evaluated `Rational[num, den]` form or the parsed `num/den` division.
fn is_rational_literal(expr: &Expr, num: i128, den: i128) -> bool {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!((&args[0], &args[1]), (Expr::Integer(p), Expr::Integer(q)) if *p == num && *q == den)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      matches!((left.as_ref(), right.as_ref()), (Expr::Integer(p), Expr::Integer(q)) if *p == num && *q == den)
    }
    _ => false,
  }
}

fn extract_s_squared_plus_const(expr: &Expr, s: &str) -> Option<Expr> {
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Plus"
    && fargs.len() == 2
  {
    // Check each arg: one should be s^2, other should be constant
    for i in 0..2 {
      let other = 1 - i;
      if is_s_squared(fargs[i], s) && !depends_on(fargs[other], s) {
        return Some(fargs[other].clone());
      }
    }
  }
  None
}

/// Recursively convert BinaryOp forms to FunctionCall forms
fn normalize_to_func_calls(expr: &Expr) -> Expr {
  match expr {
    Expr::BinaryOp { op, left, right } => {
      let left = normalize_to_func_calls(left);
      let right = normalize_to_func_calls(right);
      match op {
        BinaryOperator::Plus => plus(vec![left, right]),
        BinaryOperator::Minus => plus(vec![left, neg(right)]),
        BinaryOperator::Times => times(vec![left, right]),
        BinaryOperator::Divide => {
          times(vec![left, pow(right, Expr::Integer(-1))])
        }
        BinaryOperator::Power => pow(left, right),
        _ => expr.clone(),
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let inner = normalize_to_func_calls(operand);
      neg(inner)
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(normalize_to_func_calls).collect(),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(normalize_to_func_calls).collect())
    }
    _ => expr.clone(),
  }
}

/// Check if expr is s^2
fn is_s_squared(expr: &Expr, s: &str) -> bool {
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Power"
    && fargs.len() == 2
    && let Expr::Identifier(base) = fargs[0]
  {
    return base == s && matches!(fargs[1], Expr::Integer(2));
  }
  false
}

// ── FourierTransform implementation ──────────────────────────────────
// Convention: F[f(t), t, ω] = (1/√(2π)) ∫_{-∞}^{∞} f(t) e^{iωt} dt

/// Helper to build Sqrt[expr]
fn make_sqrt(expr: Expr) -> Expr {
  pow(
    expr,
    call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
  )
}

/// Helper to build Times[args...]
fn make_times(args: Vec<Expr>) -> Expr {
  if args.len() == 1 {
    args.into_iter().next().unwrap()
  } else {
    times(args)
  }
}

/// Helper to build Plus[args...]
fn make_plus(args: Vec<Expr>) -> Expr {
  if args.len() == 1 {
    args.into_iter().next().unwrap()
  } else {
    plus(args)
  }
}

/// Helper to build Power[base, exp]
fn make_power(base: Expr, exp: Expr) -> Expr {
  pow(base, exp)
}

/// Helper to build DiracDelta[x]
fn make_dirac_delta(arg: Expr) -> Expr {
  call1("DiracDelta", arg)
}

/// Collect like terms that share the same DiracDelta and structural factors.
/// E.g. I*Sqrt[Pi/2]*DiracDelta[a] + Sqrt[Pi/2]*DiracDelta[a]
///   → (1 + I)*Sqrt[Pi/2]*DiracDelta[a]
fn collect_dirac_like_terms(terms: Vec<Expr>) -> Vec<Expr> {
  use std::collections::BTreeMap;

  /// Check if a factor is a "scalar" coefficient (numeric or I)
  fn is_scalar(f: &Expr) -> bool {
    match f {
      Expr::Integer(_) | Expr::Real(_) => true,
      Expr::Constant(s) if s == "I" => true,
      Expr::FunctionCall { name, .. } if name == "Rational" => true,
      _ => false,
    }
  }

  /// Extract from a term: (base_key, scalar_factors, base_factors_with_dirac)
  /// base = structural factors + DiracDelta, scalar = numeric/I coefficients
  fn extract_base_and_scalar(
    term: &Expr,
  ) -> Option<(String, Vec<Expr>, Vec<Expr>)> {
    let factors: Vec<Expr> = match term {
      Expr::FunctionCall { name, args } if name == "Times" => {
        // Flatten nested Times
        let mut flat = Vec::new();
        for a in args {
          if let Expr::FunctionCall {
            name: n,
            args: inner,
          } = a
            && n == "Times"
          {
            flat.extend(inner.iter().cloned());
            continue;
          }
          flat.push(a.clone());
        }
        flat
      }
      Expr::FunctionCall { name, .. } if name == "DiracDelta" => {
        vec![term.clone()]
      }
      _ => return None,
    };

    // Must contain DiracDelta
    if !factors.iter().any(
      |f| matches!(f, Expr::FunctionCall { name, .. } if name == "DiracDelta"),
    ) {
      return None;
    }

    let mut scalar_parts: Vec<Expr> = Vec::new();
    let mut base_parts: Vec<Expr> = Vec::new();

    for f in factors {
      if is_scalar(&f) {
        scalar_parts.push(f);
      } else {
        base_parts.push(f);
      }
    }

    let base_key = base_parts
      .iter()
      .map(expr_to_string)
      .collect::<Vec<_>>()
      .join("*");

    Some((base_key, scalar_parts, base_parts))
  }

  // Group by base (structural + DiracDelta)
  let mut groups: BTreeMap<String, (Vec<Expr>, Vec<Vec<Expr>>)> =
    BTreeMap::new();
  let mut non_dirac: Vec<Expr> = Vec::new();

  for term in terms {
    if let Some((key, scalar, base)) = extract_base_and_scalar(&term) {
      groups
        .entry(key)
        .or_insert_with(|| (base, Vec::new()))
        .1
        .push(scalar);
    } else {
      non_dirac.push(term);
    }
  }

  let mut result = non_dirac;
  for (_, (base_factors, scalar_groups)) in groups {
    if scalar_groups.len() == 1 {
      // Only one term - reconstruct as-is
      let mut factors = scalar_groups.into_iter().next().unwrap();
      factors.extend(base_factors);
      result.push(if factors.len() == 1 {
        factors.into_iter().next().unwrap()
      } else {
        make_times(factors)
      });
    } else {
      // Multiple terms - sum the scalar parts
      let scalar_terms: Vec<Expr> = scalar_groups
        .into_iter()
        .map(|factors| {
          if factors.is_empty() {
            Expr::Integer(1)
          } else if factors.len() == 1 {
            factors.into_iter().next().unwrap()
          } else {
            make_times(factors)
          }
        })
        .collect();
      let scalar_sum = make_plus(scalar_terms);
      let scalar_eval = crate::evaluator::evaluate_expr_to_expr(&scalar_sum)
        .unwrap_or(scalar_sum);
      let mut all_factors = vec![scalar_eval];
      all_factors.extend(base_factors);
      result.push(make_times(all_factors));
    }
  }

  result
}

/// Compute Fourier transform of expr w.r.t. variable t, into variable w.
/// MellinTransform[f, x, s] — table-driven Mellin transform matching
/// wolframscript for the classical entries (exponentials, powers of
/// 1 + x, trig, Log[1 + x], step functions, DiracDelta, Erfc, BesselJ)
/// plus linearity, the x^p shift rule, and the x^k substitution rule.
/// Unknown integrands stay unevaluated.
fn mellin_transform(
  expr: &Expr,
  x_expr: &Expr,
  s_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "MellinTransform",
      vec![expr.clone(), x_expr.clone(), s_expr.clone()],
    ))
  };
  let Expr::Identifier(x) = x_expr else {
    // A non-symbol "variable" makes every integrand a constant, so the
    // constant rule applies (wolframscript does the same).
    let result = make_times(vec![
      expr.clone(),
      Expr::Integer(2),
      id_expr("Pi"),
      call(
        "DiracDelta",
        vec![make_times(vec![id_expr("I"), s_expr.clone()])],
      ),
    ]);
    return crate::evaluator::evaluate_expr_to_expr(&result);
  };

  let normalized = normalize_to_func_calls(expr);
  let normalized =
    crate::evaluator::evaluate_expr_to_expr(&normalized).unwrap_or(normalized);
  // Evaluation can re-introduce BinaryOp/Divide shapes; flatten them back
  // to FunctionCall form so the table matchers see one representation.
  let normalized = normalize_to_func_calls(&normalized);

  if let Some(result) = mellin_inner(&normalized, x, s_expr) {
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  // The terms of a sum and what is beside a constant stay by themselves.
  let terms =
    crate::functions::polynomial_ast::collect_additive_terms(&normalized);
  if terms.len() > 1 {
    let transforms = terms
      .iter()
      .map(|t| mellin_transform(t, x_expr, s_expr))
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_expr_to_expr(&plus(transforms));
  }
  let (constants, others): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(
      &normalized,
    )
    .into_iter()
    .partition(|f| !contains_variable(f, x));
  if constants.is_empty() || others.is_empty() {
    return unevaluated();
  }
  let inner = crate::evaluator::evaluate_expr_to_expr(&times(others))?;
  crate::evaluator::evaluate_expr_to_expr(&times2(
    times(constants),
    call(
      "MellinTransform",
      vec![inner, x_expr.clone(), s_expr.clone()],
    ),
  ))
}

/// InverseMellinTransform[F, s, x] — the reverse of the MellinTransform
/// table, matching wolframscript's (sometimes unsimplified) result forms.
/// Whether `f` is made of integer powers of `x` and of `E^p`, `Sin[p]`, …
/// for polynomials `p` in `x`.
fn is_entire_up_to_powers(f: &Expr, x: &str) -> bool {
  let polynomial =
    |e: &Expr| crate::functions::polynomial_ast::is_polynomial(e, x);
  if polynomial(f) {
    return true;
  }
  if let Some((base, exponent)) = &crate::functions::symbolic_sums::as_power(f)
  {
    return match exponent {
      Expr::Integer(n) => {
        matches!(base, Expr::Identifier(s) if s == x)
          || *n > 0 && is_entire_up_to_powers(base, x)
      }
      _ => !depends_on(base, x) && polynomial(exponent),
    };
  }
  match as_func_args(f) {
    Some((head, parts)) => match head {
      "Plus" | "Times" => parts.iter().all(|p| is_entire_up_to_powers(p, x)),
      "Sin" | "Cos" | "Sinh" | "Cosh" | "Exp" => {
        parts.len() == 1 && polynomial(parts[0])
      }
      _ => false,
    },
    None => false,
  }
}

fn inverse_mellin_transform(
  expr: &Expr,
  s_expr: &Expr,
  x_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "InverseMellinTransform",
      vec![expr.clone(), s_expr.clone(), x_expr.clone()],
    ))
  };
  let Expr::Identifier(sv) = s_expr else {
    return unevaluated();
  };

  let normalized = normalize_to_func_calls(expr);
  let normalized =
    crate::evaluator::evaluate_expr_to_expr(&normalized).unwrap_or(normalized);
  let normalized = normalize_to_func_calls(&normalized);

  match inverse_mellin_inner(&normalized, sv, x_expr) {
    Some((result, needs_eval)) => {
      if needs_eval {
        crate::evaluator::evaluate_expr_to_expr(&result)
      } else {
        Ok(result)
      }
    }
    None => unevaluated(),
  }
}

/// Reverse Mellin table. Returns (result, needs_eval) — some wolframscript
/// forms are deliberately unsimplified and must not be re-evaluated.
fn inverse_mellin_inner(
  expr: &Expr,
  sv: &str,
  x: &Expr,
) -> Option<(Expr, bool)> {
  let e_pow = |e: Expr| pow2(id_expr("E"), e);
  let is_s = |e: &Expr| matches!(e, Expr::Identifier(v) if v == sv);
  let is_pi = |e: &Expr| {
    matches!(e, Expr::Constant(c) if c == "Pi")
      || matches!(e, Expr::Identifier(v) if v == "Pi")
  };
  // Gamma[u] → Some(u)
  let gamma_arg = |e: &Expr| -> Option<Expr> {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Gamma" && args.len() == 1 =>
      {
        Some(args[0].clone())
      }
      _ => None,
    }
  };
  // (Pi s)/2 as a Times factor multiset {1/2, Pi, s}.
  let is_half_pi_s = |e: &Expr| -> bool {
    let Some((n, fs)) = as_func_args(e) else {
      return false;
    };
    if n != "Times" || fs.len() != 3 {
      return false;
    }
    let mut has_half = false;
    let mut has_pi = false;
    let mut has_s = false;
    for f in &fs {
      match f {
        Expr::FunctionCall { name, args }
          if name == "Rational"
            && args.len() == 2
            && matches!(&args[0], Expr::Integer(1))
            && matches!(&args[1], Expr::Integer(2)) =>
        {
          has_half = true;
        }
        e if is_pi(e) => has_pi = true,
        Expr::Identifier(v) if v == sv => has_s = true,
        _ => return false,
      }
    }
    has_half && has_pi && has_s
  };
  // Pi s as {Pi, s}.
  let is_pi_s = |e: &Expr| -> bool {
    let Some((n, fs)) = as_func_args(e) else {
      return false;
    };
    n == "Times"
      && fs.len() == 2
      && fs.iter().any(|f| is_pi(f))
      && fs.iter().any(|f| is_s(f))
  };

  // Sums: linearity.
  if let Some((n, fs)) = as_func_args(expr)
    && n == "Plus"
  {
    let mut parts = Vec::new();
    for f in &fs {
      let (r, _) = inverse_mellin_inner(f, sv, x)?;
      parts.push(r);
    }
    return Some((make_plus(parts), true));
  }

  // Collect the expression as a flat factor list.
  let mut factors: Vec<Expr> = Vec::new();
  fn flatten_factors(e: &Expr, out: &mut Vec<Expr>) {
    if let Some((n, fs)) = as_func_args(e)
      && n == "Times"
    {
      for f in fs {
        flatten_factors(f, out);
      }
    } else if let Some((n, fs)) = as_func_args(e)
      && n == "Power"
      && fs.len() == 2
      && matches!(fs[1], Expr::Integer(-1))
      && matches!(as_func_args(fs[0]), Some((bn, _)) if bn == "Times")
    {
      let Some((_, inner)) = as_func_args(fs[0]) else {
        unreachable!()
      };
      for f in inner {
        out.push(pow(f.clone(), Expr::Integer(-1)));
      }
    } else {
      out.push(e.clone());
    }
  }
  flatten_factors(expr, &mut factors);

  let (consts, sparts): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(|f| !depends_on(f, sv));

  let with_consts = |result: Expr, consts: &[Expr]| -> (Expr, bool) {
    if consts.is_empty() {
      (result, true)
    } else {
      let mut all = consts.to_vec();
      all.push(result);
      (make_times(all), true)
    }
  };

  // Single s-dependent factor cases.
  if sparts.len() == 1 {
    let f = &sparts[0];
    // Gamma[s, a] → E^(-x) for x > a.
    if let Expr::FunctionCall { name, args } = f
      && name == "Gamma"
      && let [order, from] = &args[..]
      && is_s(order)
      && !depends_on(from, sv)
    {
      let step = call1("HeavisideTheta", minus2(x.clone(), from.clone()));
      let result = make_times(vec![step, e_pow(neg(x.clone()))]);
      return Some(with_consts(result, &consts));
    }
    // Gamma[s] → E^(-x); Gamma[s + p] → x^p E^(-x); Gamma[s/n] (with a
    // 1/n constant) → E^(-x^n).
    if let Some(garg) = gamma_arg(f) {
      if is_s(&garg) {
        return Some(with_consts(e_pow(neg(x.clone())), &consts));
      }
      if let Some((n, ps)) = as_func_args(&garg)
        && n == "Plus"
        && ps.len() == 2
      {
        let (shift, svar) = if is_s(ps[0]) {
          (ps[1], ps[0])
        } else {
          (ps[0], ps[1])
        };
        let _ = svar;
        if is_s(if is_s(ps[0]) { ps[0] } else { ps[1] })
          && !depends_on(shift, sv)
        {
          let result = make_times(vec![
            make_power(x.clone(), shift.clone()),
            e_pow(neg(x.clone())),
          ]);
          return Some(with_consts(result, &consts));
        }
      }
      // Gamma[s/n]: Times[Rational[1, n], s].
      if let Some((n, fs)) = as_func_args(&garg)
        && n == "Times"
        && fs.len() == 2
      {
        let (rat, svar) = if is_s(fs[1]) {
          (fs[0], fs[1])
        } else {
          (fs[1], fs[0])
        };
        let _ = svar;
        if is_s(if is_s(fs[1]) { fs[1] } else { fs[0] })
          && let Expr::FunctionCall { name, args } = rat
          && name == "Rational"
          && args.len() == 2
          && matches!(&args[0], Expr::Integer(1))
          && let Expr::Integer(nn) = &args[1]
        {
          // The 1/n prefactor must be among the constants.
          let inv_n =
            call("Rational", vec![Expr::Integer(1), Expr::Integer(*nn)]);
          let pos = consts
            .iter()
            .position(|c| expr_to_string(c) == expr_to_string(&inv_n))?;
          let mut rest = consts.clone();
          rest.remove(pos);
          let result = e_pow(neg(make_power(x.clone(), Expr::Integer(*nn))));
          return Some(with_consts(result, &rest));
        }
      }
      return None;
    }
    // Gamma[s]^2 → 2 BesselK[0, 2 Sqrt[x]].
    if let Some((n, fs)) = as_func_args(f)
      && n == "Power"
      && fs.len() == 2
      && matches!(fs[1], Expr::Integer(2))
      && gamma_arg(fs[0]).is_some_and(|g| is_s(&g))
    {
      let result = make_times(vec![
        Expr::Integer(2),
        call(
          "BesselK",
          vec![
            Expr::Integer(0),
            make_times(vec![Expr::Integer(2), make_sqrt(x.clone())]),
          ],
        ),
      ]);
      return Some(with_consts(result, &consts));
    }
    // 1/s → HeavisideTheta[1 - x].
    if let Some((n, fs)) = as_func_args(f)
      && n == "Power"
      && fs.len() == 2
      && matches!(fs[1], Expr::Integer(-1))
      && is_s(fs[0])
    {
      let result = call(
        "HeavisideTheta",
        vec![make_plus(vec![Expr::Integer(1), neg(x.clone())])],
      );
      return Some(with_consts(result, &consts));
    }
    // Pi Csc[Pi s] → Pi/(Pi + Pi x), returned unsimplified like
    // wolframscript.
    if let Some((n, fs)) = as_func_args(f)
      && n == "Csc"
      && fs.len() == 1
      && is_pi_s(fs[0])
      && consts.len() == 1
      && is_pi(&consts[0])
    {
      let result = div2(
        const_expr("Pi"),
        make_plus(vec![
          const_expr("Pi"),
          make_times(vec![const_expr("Pi"), x.clone()]),
        ]),
      );
      return Some((result, false));
    }
    return None;
  }

  // Two s-dependent factors.
  if sparts.len() == 2 {
    let find = |pred: &dyn Fn(&Expr) -> bool| -> Option<usize> {
      sparts.iter().position(pred)
    };
    // Gamma[s] * Sin/Cos[(Pi s)/2] → Sin[x]/Cos[x].
    if let Some(gi) = find(&|f| gamma_arg(f).is_some_and(|g| is_s(&g))) {
      let other = &sparts[1 - gi];
      if let Some((n, fs)) = as_func_args(other)
        && (n == "Sin" || n == "Cos")
        && fs.len() == 1
        && is_half_pi_s(fs[0])
      {
        let result = call1(n, x.clone());
        return Some(with_consts(result, &consts));
      }
      // Gamma[s] * a^(-s) → E^(-(a x)).
      if let Some((n, fs)) = as_func_args(other)
        && n == "Power"
        && fs.len() == 2
        && !depends_on(fs[0], sv)
      {
        let is_neg_s = match as_func_args(fs[1]) {
          Some((tn, tf)) if tn == "Times" && tf.len() == 2 => {
            tf.iter().any(|f| matches!(f, Expr::Integer(-1)))
              && tf.iter().any(|f| is_s(f))
          }
          _ => false,
        };
        if is_neg_s {
          let result = e_pow(neg(make_times(vec![fs[0].clone(), x.clone()])));
          return Some(with_consts(result, &consts));
        }
      }
      // Gamma[a - s] * Gamma[s] / Gamma[a] → (1 + x)^(-a).
      if let Some(ga) = gamma_arg(other)
        && let Some((n, ps)) = as_func_args(&ga)
        && n == "Plus"
        && ps.len() == 2
      {
        let (a_part, neg_s) = if depends_on(ps[0], sv) {
          (ps[1], ps[0])
        } else {
          (ps[0], ps[1])
        };
        let neg_s_ok = match as_func_args(neg_s) {
          Some((tn, tf)) if tn == "Times" && tf.len() == 2 => {
            tf.iter().any(|f| matches!(f, Expr::Integer(-1)))
              && tf.iter().any(|f| is_s(f))
          }
          _ => false,
        };
        if neg_s_ok && !depends_on(a_part, sv) {
          // Require the 1/Gamma[a] constant.
          let inv_gamma = expr_to_string(&pow(
            call1("Gamma", a_part.clone()),
            Expr::Integer(-1),
          ));
          let pos =
            consts.iter().position(|c| expr_to_string(c) == inv_gamma)?;
          let mut rest = consts.clone();
          rest.remove(pos);
          let result = pow2(
            make_plus(vec![Expr::Integer(1), x.clone()]),
            neg1(a_part.clone()),
          );
          if rest.is_empty() {
            return Some((result, false));
          }
          let mut all = rest;
          all.push(result);
          return Some((make_times(all), true));
        }
      }
    }
    // Pi Csc[Pi s] / s → Log[1 + x^(-1)].
    let csc_i = find(&|f| {
      matches!(as_func_args(f), Some((n, fs))
        if n == "Csc" && fs.len() == 1 && is_pi_s(fs[0]))
    });
    let inv_s_i = find(&|f| {
      matches!(as_func_args(f), Some((n, fs))
        if n == "Power" && fs.len() == 2
          && matches!(fs[1], Expr::Integer(-1)) && is_s(fs[0]))
    });
    if let (Some(_), Some(_)) = (csc_i, inv_s_i)
      && consts.len() == 1
      && is_pi(&consts[0])
    {
      let result = call1(
        "Log",
        make_plus(vec![
          Expr::Integer(1),
          make_power(x.clone(), Expr::Integer(-1)),
        ]),
      );
      return Some((result, false));
    }
  }

  None
}

/// Core Mellin table. Returns None when no rule applies.
fn mellin_inner(expr: &Expr, x: &str, s: &Expr) -> Option<Expr> {
  let two_pi_delta = |arg: Expr| -> Expr {
    make_times(vec![
      Expr::Integer(2),
      id_expr("Pi"),
      call("DiracDelta", vec![make_times(vec![id_expr("I"), arg])]),
    ])
  };
  let gamma = |arg: Expr| -> Expr { call1("Gamma", arg) };

  // Constants: M[c] = c 2 Pi DiracDelta[I s].
  if !contains_variable(expr, x) {
    // (What depends on the new variable is no constant.)
    if let Expr::Identifier(name) = s
      && contains_variable(expr, name)
    {
      let kept =
        |e: Expr| call("MellinTransform", vec![e, id_expr(x), s.clone()]);
      let split = |parts: Vec<Expr>| -> (Vec<Expr>, Vec<Expr>) {
        parts.into_iter().partition(|p| !contains_variable(p, name))
      };
      let terms =
        crate::functions::polynomial_ast::collect_additive_terms(expr);
      if terms.len() > 1 {
        return Some(make_plus(
          terms
            .into_iter()
            .map(|t| mellin_inner(&t, x, s).unwrap_or_else(|| kept(t)))
            .collect(),
        ));
      }
      let (mut constants, rest) = split(
        crate::functions::polynomial_ast::collect_multiplicative_factors(expr),
      );
      if constants.is_empty() {
        return None;
      }
      constants.push(kept(make_times(rest)));
      return Some(make_times(constants));
    }
    return Some(make_times(vec![expr.clone(), two_pi_delta(s.clone())]));
  }

  match expr {
    // Linearity over sums.
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let parts: Option<Vec<Expr>> =
        args.iter().map(|a| mellin_inner(a, x, s)).collect();
      Some(make_plus(parts?))
    }

    // Products: pull out constant factors, then apply the x^p shift rule.
    Expr::FunctionCall { name, args } if name == "Times" => {
      let (consts, deps): (Vec<Expr>, Vec<Expr>) =
        args.iter().cloned().partition(|a| !contains_variable(a, x));
      if deps.is_empty() {
        return Some(make_times(vec![
          make_times(consts),
          two_pi_delta(s.clone()),
        ]));
      }
      // x^p (or bare x) among the factors shifts s by p.
      if deps.len() > 1 {
        for (i, d) in deps.iter().enumerate() {
          let p = match d {
            Expr::Identifier(name) if name == x => Some(Expr::Integer(1)),
            Expr::FunctionCall { name, args }
              if name == "Power"
                && args.len() == 2
                && matches!(&args[0], Expr::Identifier(b) if b == x)
                && !contains_variable(&args[1], x) =>
            {
              Some(args[1].clone())
            }
            _ => None,
          };
          if let Some(p) = p {
            let mut rest: Vec<Expr> = deps.clone();
            rest.remove(i);
            let shifted = make_plus(vec![p, s.clone()]);
            let inner = mellin_inner(&make_times(rest), x, &shifted)?;
            return Some(make_times(vec![make_times(consts), inner]));
          }
        }
        return None;
      }
      let inner = mellin_inner(&deps[0], x, s)?;
      if consts.is_empty() {
        Some(inner)
      } else {
        Some(make_times(vec![make_times(consts), inner]))
      }
    }

    // Bare x: M[x^p] = 2 Pi DiracDelta[I (p + s)].
    Expr::Identifier(name) if name == x => {
      Some(two_pi_delta(make_plus(vec![Expr::Integer(1), s.clone()])))
    }

    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      let (base, exp) = (&args[0], &args[1]);
      // x^p.
      if matches!(base, Expr::Identifier(b) if b == x)
        && !contains_variable(exp, x)
      {
        return Some(two_pi_delta(make_plus(vec![exp.clone(), s.clone()])));
      }
      // E^u — exponential entries.
      if matches!(base, Expr::Identifier(b) if b == "E")
        || matches!(base, Expr::Constant(c) if c == "E")
      {
        let (coeff, n) = decompose_coeff_power(exp, x)?;
        // Need u = -a x^n with a = -coeff and Re[a] > 0 (E^(+a x^n)
        // diverges); symbolic a is assumed valid like wolframscript.
        let a = crate::evaluator::evaluate_expr_to_expr(&neg(coeff)).ok()?;
        if let Some(v) = crate::functions::math_ast::try_eval_to_f64(&a)
          && v <= 0.0
        {
          return None;
        }
        // An oscillating exponential has no transform here.
        if crate::functions::predicate_ast::is_numeric_q(&a)
          && crate::functions::math_ast::try_eval_to_f64(&a).is_none()
        {
          return None;
        }
        if let Some(v) = crate::functions::math_ast::try_eval_to_f64(&n)
          && v <= 0.0
        {
          return None;
        }
        let s_over_n = if matches!(n, Expr::Integer(1)) {
          s.clone()
        } else {
          make_times(vec![s.clone(), make_power(n.clone(), Expr::Integer(-1))])
        };
        let mut factors = vec![gamma(s_over_n.clone())];
        if !matches!(n, Expr::Integer(1)) {
          factors.push(make_power(n.clone(), Expr::Integer(-1)));
        }
        if !matches!(a, Expr::Integer(1)) {
          factors.push(make_power(a, neg(s_over_n)));
        }
        return Some(make_times(factors));
      }
      // (c + x^k)^(-p) with c free of x.
      if let Expr::FunctionCall {
        name: bname,
        args: bargs,
      } = base
        && bname == "Plus"
        && bargs.len() == 2
        && !contains_variable(exp, x)
      {
        let (c, xpart) = if contains_variable(&bargs[0], x) {
          (&bargs[1], &bargs[0])
        } else {
          (&bargs[0], &bargs[1])
        };
        if contains_variable(c, x) {
          return None;
        }
        let k = match xpart {
          Expr::Identifier(b) if b == x => Expr::Integer(1),
          Expr::FunctionCall {
            name: pname,
            args: pargs,
          } if pname == "Power"
            && pargs.len() == 2
            && matches!(&pargs[0], Expr::Identifier(b) if b == x)
            && !contains_variable(&pargs[1], x) =>
          {
            pargs[1].clone()
          }
          _ => return None,
        };
        // p = -exp must be "positive" (numeric check when possible).
        let p =
          crate::evaluator::evaluate_expr_to_expr(&neg(exp.clone())).ok()?;
        if let Expr::Integer(v) = p
          && v <= 0
        {
          return None;
        }
        // Substitution rule: s -> s/k, result scaled by 1/k.
        let s_eff = if matches!(k, Expr::Integer(1)) {
          s.clone()
        } else {
          make_times(vec![s.clone(), make_power(k.clone(), Expr::Integer(-1))])
        };
        // M[(c + y)^(-p)](t) = c^(t-p) Gamma[p-t] Gamma[t] / Gamma[p],
        // displayed via Pi Csc[Pi t] when p == 1.
        let core = if matches!(p, Expr::Integer(1)) {
          make_times(vec![
            id_expr("Pi"),
            call("Csc", vec![make_times(vec![id_expr("Pi"), s_eff.clone()])]),
          ])
        } else {
          make_times(vec![
            gamma(make_plus(vec![p.clone(), neg(s_eff.clone())])),
            gamma(s_eff.clone()),
            make_power(gamma(p.clone()), Expr::Integer(-1)),
          ])
        };
        let mut factors = vec![core];
        if !matches!(c, Expr::Integer(1)) {
          factors.push(make_power(c.clone(), make_plus(vec![s_eff, neg(p)])));
        }
        if !matches!(k, Expr::Integer(1)) {
          factors.push(make_power(k, Expr::Integer(-1)));
        }
        return Some(make_times(factors));
      }
      None
    }

    Expr::FunctionCall { name, args } if args.len() == 1 => {
      let u = &args[0];
      match name.as_str() {
        // Sin[a x] / Cos[a x].
        "Sin" | "Cos" => {
          let (coeff, n) = decompose_coeff_power(u, x)?;
          if !matches!(n, Expr::Integer(1)) {
            return None;
          }
          let half_pi_s = make_times(vec![
            id_expr("Pi"),
            s.clone(),
            call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
          ]);
          let mut factors = vec![
            gamma(s.clone()),
            Expr::FunctionCall {
              name: name.clone(),
              args: vec![half_pi_s].into(),
            },
          ];
          if !matches!(coeff, Expr::Integer(1)) {
            factors.push(make_power(coeff, neg(s.clone())));
          }
          Some(make_times(factors))
        }
        // Log[1 + x] = Pi Csc[Pi s] / s.
        "Log" => {
          let Expr::FunctionCall {
            name: pname,
            args: pargs,
          } = u
          else {
            return None;
          };
          if pname != "Plus" || pargs.len() != 2 {
            return None;
          }
          let ok = matches!(&pargs[0], Expr::Integer(1))
            && matches!(&pargs[1], Expr::Identifier(b) if b == x)
            || matches!(&pargs[1], Expr::Integer(1))
              && matches!(&pargs[0], Expr::Identifier(b) if b == x);
          if !ok {
            return None;
          }
          Some(make_times(vec![
            id_expr("Pi"),
            call("Csc", vec![make_times(vec![id_expr("Pi"), s.clone()])]),
            make_power(s.clone(), Expr::Integer(-1)),
          ]))
        }
        // UnitStep[1 - x] / HeavisideTheta[1 - x] = 1/s.
        "UnitStep" | "HeavisideTheta" => {
          let Expr::FunctionCall {
            name: pname,
            args: pargs,
          } = u
          else {
            return None;
          };
          if pname != "Plus" || pargs.len() != 2 {
            return None;
          }
          let is_neg_x = |e: &Expr| {
            matches!(e, Expr::FunctionCall { name, args }
              if name == "Times" && args.len() == 2
                && matches!(&args[0], Expr::Integer(-1))
                && matches!(&args[1], Expr::Identifier(b) if b == x))
          };
          let ok = matches!(&pargs[0], Expr::Integer(1)) && is_neg_x(&pargs[1])
            || matches!(&pargs[1], Expr::Integer(1)) && is_neg_x(&pargs[0]);
          if !ok {
            return None;
          }
          Some(make_power(s.clone(), Expr::Integer(-1)))
        }
        // DiracDelta[x - a] = a^(s - 1).
        "DiracDelta" => {
          let Expr::FunctionCall {
            name: pname,
            args: pargs,
          } = u
          else {
            return None;
          };
          if pname != "Plus" || pargs.len() != 2 {
            return None;
          }
          let (xterm, cterm) = if matches!(&pargs[0], Expr::Identifier(b) if b == x)
          {
            (&pargs[0], &pargs[1])
          } else if matches!(&pargs[1], Expr::Identifier(b) if b == x) {
            (&pargs[1], &pargs[0])
          } else {
            return None;
          };
          let _ = xterm;
          if contains_variable(cterm, x) {
            return None;
          }
          let a = crate::evaluator::evaluate_expr_to_expr(&neg(cterm.clone()))
            .ok()?;
          Some(make_power(a, make_plus(vec![Expr::Integer(-1), s.clone()])))
        }
        // Erfc[x] = Gamma[1/2 + s/2] / (Sqrt[Pi] s).
        "Erfc" => {
          if !matches!(u, Expr::Identifier(b) if b == x) {
            return None;
          }
          let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
          Some(make_times(vec![
            gamma(make_plus(vec![
              half.clone(),
              make_times(vec![half.clone(), s.clone()]),
            ])),
            make_power(make_sqrt(id_expr("Pi")), Expr::Integer(-1)),
            make_power(s.clone(), Expr::Integer(-1)),
          ]))
        }
        _ => None,
      }
    }

    // BesselJ[n, x] = 2^(s-1) Gamma[(n+s)/2] / Gamma[(2+n-s)/2].
    Expr::FunctionCall { name, args }
      if name == "BesselJ"
        && args.len() == 2
        && !contains_variable(&args[0], x)
        && matches!(&args[1], Expr::Identifier(b) if b == x) =>
    {
      let n = args[0].clone();
      let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
      Some(make_times(vec![
        make_power(
          Expr::Integer(2),
          make_plus(vec![Expr::Integer(-1), s.clone()]),
        ),
        gamma(make_times(vec![
          half.clone(),
          make_plus(vec![n.clone(), s.clone()]),
        ])),
        make_power(
          gamma(make_plus(vec![
            Expr::Integer(1),
            make_times(vec![half.clone(), n]),
            make_times(vec![Expr::Integer(-1), half, s.clone()]),
          ])),
          Expr::Integer(-1),
        ),
      ]))
    }

    _ => None,
  }
}

/// Decompose `u` as coeff * x^n (coeff free of x). Returns (coeff, n);
/// bare x gives (1, 1).
fn decompose_coeff_power(u: &Expr, x: &str) -> Option<(Expr, Expr)> {
  match u {
    Expr::Identifier(b) if b == x => Some((Expr::Integer(1), Expr::Integer(1))),
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[0], Expr::Identifier(b) if b == x)
        && !contains_variable(&args[1], x) =>
    {
      Some((Expr::Integer(1), args[1].clone()))
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let (consts, deps): (Vec<Expr>, Vec<Expr>) =
        args.iter().cloned().partition(|a| !contains_variable(a, x));
      if deps.len() != 1 || consts.is_empty() {
        return None;
      }
      let (inner_c, n) = decompose_coeff_power(&deps[0], x)?;
      if !matches!(inner_c, Expr::Integer(1)) {
        return None;
      }
      let coeff =
        crate::evaluator::evaluate_expr_to_expr(&make_times(consts)).ok()?;
      Some((coeff, n))
    }
    _ => None,
  }
}

fn has_dirac_delta(e: &Expr) -> bool {
  crate::functions::dsolve_tools::mentions_head(e, "DiracDelta")
}

/// The options of the Fourier transforms.
const FOURIER_OPTIONS: [&str; 8] = [
  "AccuracyGoal",
  "Assumptions",
  "FourierParameters",
  "GenerateConditions",
  "Method",
  "PerformanceGoal",
  "PrecisionGoal",
  "WorkingPrecision",
];

/// `FourierTransform` and its inverse, and the sine and cosine transforms
/// and theirs: `head[f, t, w, options]`.
fn fourier_family(head: &str, args: &[Expr]) -> Result<Expr, InterpreterError> {
  use crate::functions::fourier_pairs::Convention;
  let unevaluated = || Ok(call(head, args.to_vec()));
  let (mut a, mut b) = (Expr::Integer(0), Expr::Integer(1));
  for option in &args[3..] {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = option
    else {
      return unevaluated();
    };
    let name = match pattern.as_ref() {
      Expr::Identifier(name) | Expr::String(name) => name.as_str(),
      _ => return unevaluated(),
    };
    if !FOURIER_OPTIONS.contains(&name) {
      return unevaluated();
    }
    if name == "FourierParameters" {
      let value = crate::evaluator::evaluate_expr_to_expr(replacement)?;
      match &value {
        Expr::List(pair) if pair.len() == 2 => {
          a = pair[0].clone();
          b = pair[1].clone();
        }
        _ => {
          crate::emit_message(&format!(
            "Fourier::fpopt: The value of the option FourierParameters -> {} \
             should be a length-2 list.",
            crate::syntax::expr_to_string(&value)
          ));
          return unevaluated();
        }
      }
    }
  }
  if crate::functions::math_ast::try_eval_to_f64(&b) == Some(0.0) {
    return unevaluated();
  }
  let normalize = |e: &Expr| {
    let flat = normalize_to_func_calls(e);
    crate::evaluator::evaluate_expr_to_expr(&flat).unwrap_or(flat)
  };
  let f = match &args[1] {
    Expr::Identifier(t) => {
      crate::functions::calculus_ast::mirrored_piecewise(&args[0], t)
        .map_or_else(|| normalize(&args[0]), |mirrored| normalize(&mirrored))
    }
    _ => normalize(&args[0]),
  };
  // The function must not mention the new variable.
  if let Expr::Identifier(target) = &args[2]
    && expr_to_string(&args[1]) != *target
    && depends_on(&f, target)
  {
    return unevaluated();
  }
  let inverse = head.starts_with("Inverse");
  if head.ends_with("SinTransform") || head.ends_with("CosTransform") {
    // The sine and cosine transforms are involutions: the inverse is the
    // same operator but for the scale, and its point keeps its sign.
    let is_sin = head.ends_with("SinTransform");
    let scale = Convention::new(&a, &b, inverse);
    let point = Convention::new(&a, &b, false).point(&args[2]);
    if !is_sin
      && let (Expr::List(ts), Expr::List(ws)) = (&args[1], &args[2])
      && ts.len() == 2
      && ws.len() == 2
      && args.len() == 3
      && let Some(result) = fourier_cos_transform_2d_radial(&args[0], ts, ws)
    {
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    let Expr::Identifier(t) = &args[1] else {
      return unevaluated();
    };
    // Evaluation can re-introduce BinaryOp/Divide shapes; flatten again so
    // the table matchers see one representation.
    let f = normalize_to_func_calls(&f);
    let value =
      fourier_sin_cos_transform_inner(&f, t, &point, is_sin).or_else(|| {
        crate::functions::fourier_pairs::half_line_wave(&f, t, &point, is_sin)
      });
    return match value {
      Some(result) => {
        Ok(scale.scaled(crate::evaluator::evaluate_expr_to_expr(&result)?))
      }
      None => unevaluated(),
    };
  }
  let convention = Convention::new(&a, &b, inverse);
  let one = |f: &Expr, t: &Expr, w: &Expr| -> Option<Expr> {
    let Expr::Identifier(t) = t else {
      return None;
    };
    let point = convention.point(w);
    if let Some(moved) = fourier_of_derivative(head, f, t, w, &point) {
      return Some(moved);
    }
    let value = if inverse {
      inverse_fourier_inner(f, t, &point)
    } else {
      fourier_transform_inner(f, t, &point)
    }?;
    Some(
      convention.scaled(crate::evaluator::evaluate_expr_to_expr(&value).ok()?),
    )
  };
  // Multidimensional case: head[f, {t1, ...}, {w1, ...}].
  let result = if let (Expr::List(ts), Expr::List(ws)) = (&args[1], &args[2]) {
    if ts.len() != ws.len() || ts.is_empty() {
      return unevaluated();
    }
    if args.len() == 3
      && !inverse
      && let Some(result) = fourier_transform_multi(&args[0], ts, ws)
    {
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    ts.iter()
      .zip(ws.iter())
      .try_fold(f.clone(), |value, (t, w)| one(&normalize(&value), t, w))
      .filter(|value| {
        !crate::functions::dsolve_tools::mentions_head(value, head)
      })
      .map(|value| {
        if is_isotropic_gaussian(&f, ts) {
          together_exponent(&value)
        } else {
          value
        }
      })
  } else {
    one(&f, &args[1], &args[2])
  };
  match result {
    Some(result) => {
      let value = crate::evaluator::evaluate_expr_to_expr(&result)?;
      // (A delta function away from its point is no value of the transform.)
      if matches!(value, Expr::Integer(0))
        && !matches!(f, Expr::Integer(0))
        && crate::functions::predicate_ast::is_numeric_q(&args[2])
      {
        return unevaluated();
      }
      Ok(value)
    }
    None => unevaluated(),
  }
}

/// The transform of `Derivative[n][g][t]`: `(-I point)^n` times that of
/// `g[t]`, which stays without options, as in wolframscript.
fn fourier_of_derivative(
  head: &str,
  f: &Expr,
  t: &str,
  w: &Expr,
  point: &Expr,
) -> Option<Expr> {
  let Expr::CurriedCall { func, args } = f else {
    return None;
  };
  let Expr::CurriedCall {
    func: derivative,
    args: function,
  } = func.as_ref()
  else {
    return None;
  };
  let Expr::FunctionCall { name, args: order } = derivative.as_ref() else {
    return None;
  };
  if name != "Derivative" {
    return None;
  }
  let ([Expr::Identifier(g)], [Expr::Integer(n)], [Expr::Identifier(v)]) =
    (&function[..], order.as_slice(), &args[..])
  else {
    return None;
  };
  if v != t || g == "DiracDelta" {
    return None;
  }
  Some(make_times(vec![
    make_power(
      make_times(vec![Expr::Integer(-1), const_expr("I"), point.clone()]),
      Expr::Integer(*n),
    ),
    call(head, vec![call1(g, id_expr(t)), id_expr(t), w.clone()]),
  ]))
}

/// Whether `f` is `E^(-a (x^2 + y^2))` in the two variables `ts`.
fn is_isotropic_gaussian(f: &Expr, ts: &[Expr]) -> bool {
  let (base, exponent) = crate::functions::math_ast::extract_base_exponent(f);
  let [x, y] = ts else {
    return false;
  };
  let radius = make_plus(vec![
    make_power(x.clone(), Expr::Integer(2)),
    make_power(y.clone(), Expr::Integer(2)),
  ]);
  let quotient =
    crate::functions::dsolve_tools::ev("Cancel", vec![div2(exponent, radius)]);
  matches!(&base, Expr::Constant(e) | Expr::Identifier(e) if e == "E")
    && [x, y].iter().all(|v| match v {
      Expr::Identifier(v) => !depends_on(&quotient, v),
      _ => false,
    })
}

/// `e` with the exponents of its powers of `E` over one denominator.
fn together_exponent(e: &Expr) -> Expr {
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(e);
  make_times(
    factors
      .into_iter()
      .map(|factor| {
        let (base, exponent) =
          crate::functions::math_ast::extract_base_exponent(&factor);
        if matches!(&base, Expr::Constant(e) | Expr::Identifier(e) if e == "E")
        {
          make_power(
            base,
            crate::functions::dsolve_tools::ev("Together", vec![exponent]),
          )
        } else {
          factor
        }
      })
      .collect(),
  )
}

/// Multidimensional Fourier transform — currently only recognizes the
/// 2-D radial identity F[1/Sqrt[x² + y²], {x, y}, {u, v}] = 1/Sqrt[u² + v²].
fn fourier_transform_multi(
  expr: &Expr,
  ts: &[Expr],
  ws: &[Expr],
) -> Option<Expr> {
  if ts.len() != 2 {
    return None;
  }
  // Identifier names for the two variables.
  let (Expr::Identifier(t1), Expr::Identifier(t2)) = (&ts[0], &ts[1]) else {
    return None;
  };
  let normalized = normalize_to_func_calls(expr);
  let normalized =
    crate::evaluator::evaluate_expr_to_expr(&normalized).unwrap_or(normalized);

  // Match 1 / Sqrt[t1² + t2²] in various equivalent forms.
  let (constants, rest): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(
      &normalized,
    )
    .into_iter()
    .partition(|f| !depends_on(f, t1) && !depends_on(f, t2));
  if !constants.is_empty() && !rest.is_empty() {
    let of_rest = fourier_transform_multi(&times(rest), ts, ws)?;
    return crate::evaluator::evaluate_expr_to_expr(&times2(
      times(constants),
      of_rest,
    ))
    .ok();
  }
  let is_radial_inv_sqrt = is_inv_sqrt_sum_of_squares(&normalized, t1, t2);
  if is_radial_inv_sqrt {
    // 1 / Sqrt[w1² + w2²]
    let sum_sq = make_plus(vec![
      make_power(ws[0].clone(), Expr::Integer(2)),
      make_power(ws[1].clone(), Expr::Integer(2)),
    ]);
    return Some(make_power(make_sqrt(sum_sq), Expr::Integer(-1)));
  }
  None
}

/// True when `expr` represents 1/Sqrt[t1² + t2²].
fn is_inv_sqrt_sum_of_squares(expr: &Expr, t1: &str, t2: &str) -> bool {
  let is_neg_half = |e: &Expr| -> bool {
    matches!(e, Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2
          && matches!((&args[0], &args[1]), (Expr::Integer(-1), Expr::Integer(2))))
  };
  let is_pos_half = |e: &Expr| -> bool {
    matches!(e, Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2
          && matches!((&args[0], &args[1]), (Expr::Integer(1), Expr::Integer(2))))
  };
  if let Some((name, args)) = as_func_args(expr)
    && name == "Power"
    && args.len() == 2
  {
    // (..)^(-1/2)
    if is_neg_half(args[1]) {
      return is_sum_of_t1sq_t2sq(args[0], t1, t2);
    }
    // Power[Sqrt[..], -1] or Power[Power[.., 1/2], -1]
    if matches!(args[1], Expr::Integer(-1)) {
      if let Some(s) = crate::functions::math_ast::is_sqrt(args[0]) {
        return is_sum_of_t1sq_t2sq(s, t1, t2);
      }
      if let Some((pn, pa)) = as_func_args(args[0])
        && pn == "Power"
        && pa.len() == 2
        && is_pos_half(pa[1])
      {
        return is_sum_of_t1sq_t2sq(pa[0], t1, t2);
      }
    }
  }
  false
}

fn is_sum_of_t1sq_t2sq(expr: &Expr, t1: &str, t2: &str) -> bool {
  let is_t_sq = |e: &Expr, t: &str| -> bool {
    if let Some((name, args)) = as_func_args(e)
      && name == "Power"
      && args.len() == 2
      && matches!(args[0], Expr::Identifier(s) if s == t)
      && matches!(args[1], Expr::Integer(2))
    {
      return true;
    }
    false
  };
  if let Some((name, args)) = as_func_args(expr)
    && name == "Plus"
    && args.len() == 2
  {
    return (is_t_sq(args[0], t1) && is_t_sq(args[1], t2))
      || (is_t_sq(args[0], t2) && is_t_sq(args[1], t1));
  }
  false
}

/// Try to compute Fourier transform symbolically. Returns None if not recognized.
/// Match a `q*var^2` term, returning the constant coefficient `q` (or 1 for a
/// bare `var^2`). Returns None when `term` is not a pure square of `var`.
fn match_var_squared(term: &Expr, var: &str) -> Option<Expr> {
  let is_var_sq = |e: &Expr| -> bool {
    matches!(as_func_args(e), Some((n, a))
      if n == "Power" && a.len() == 2
        && matches!(a[0], Expr::Identifier(s) if s == var)
        && matches!(a[1], Expr::Integer(2)))
  };
  if is_var_sq(term) {
    return Some(Expr::Integer(1));
  }
  if let Some((name, args)) = as_func_args(term)
    && name == "Times"
  {
    let mut coeff_factors: Vec<Expr> = Vec::new();
    let mut found = false;
    for f in &args {
      if is_var_sq(f) {
        if found {
          return None;
        }
        found = true;
      } else if depends_on(f, var) {
        return None;
      } else {
        coeff_factors.push((*f).clone());
      }
    }
    if found {
      return Some(if coeff_factors.is_empty() {
        Expr::Integer(1)
      } else {
        make_times(coeff_factors)
      });
    }
  }
  None
}

/// Decompose `p + q*var^2` (with a positive numeric constant `p` and positive
/// numeric coefficient `q`, and no other `var` dependence) into `(p, q)`.
fn match_inv_quadratic(base: &Expr, var: &str) -> Option<(Expr, Expr)> {
  let (name, args) = as_func_args(base)?;
  if name != "Plus" {
    return None;
  }
  let mut p_terms: Vec<Expr> = Vec::new();
  let mut q: Option<Expr> = None;
  for term in &args {
    if depends_on(term, var) {
      let coeff = match_var_squared(term, var)?;
      if q.is_some() {
        return None;
      }
      q = Some(coeff);
    } else {
      p_terms.push((*term).clone());
    }
  }
  if p_terms.is_empty() {
    return None;
  }
  let p = make_plus(p_terms);
  let q = q?;
  let positive = |e: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(e).is_some_and(|v| v > 0.0)
  };
  if positive(&p) && positive(&q) {
    Some((p, q))
  } else {
    None
  }
}

/// Fourier (or, by symmetry, inverse-Fourier) transform of the Lorentzian
/// `1/(p + q*var^2)` with positive numeric `p, q`, evaluated at `out`:
///   Sqrt[Pi/2] / Sqrt[p*q] * Exp[-Sqrt[p/q] * Abs[out]].
/// Under the default FourierParameters this pair is symmetric, so the same
/// formula serves both directions. Returns None when `expr` is not of this
/// form.
fn fourier_lorentzian(expr: &Expr, var: &str, out: &Expr) -> Option<Expr> {
  let (name, args) = as_func_args(expr)?;
  if name != "Power" || args.len() != 2 || !matches!(args[1], Expr::Integer(-1))
  {
    return None;
  }
  let (p, q) = match_inv_quadratic(args[0], var)?;
  let sqrt_pi_2 = make_sqrt(make_times(vec![
    const_expr("Pi"),
    make_power(Expr::Integer(2), Expr::Integer(-1)),
  ]));
  let inv_sqrt_pq = make_power(
    make_sqrt(make_times(vec![p.clone(), q.clone()])),
    Expr::Integer(-1),
  );
  let b = make_sqrt(make_times(vec![p, make_power(q, Expr::Integer(-1))]));
  let exp_part = make_power(
    const_expr("E"),
    make_times(vec![Expr::Integer(-1), b, call1("Abs", out.clone())]),
  );
  Some(make_times(vec![sqrt_pi_2, inv_sqrt_pq, exp_part]))
}

/// The transform of `expr` in `t` at `w`, for the default parameters.
fn fourier_transform_inner(expr: &Expr, t: &str, w: &Expr) -> Option<Expr> {
  use crate::functions::fourier_pairs::{delta_at, fourier_pair};
  // F[1/(p + q*t^2)] = Sqrt[Pi/2]/Sqrt[p*q] * Exp[-Sqrt[p/q]*Abs[w]].
  if let Some(res) = fourier_lorentzian(expr, t, w) {
    return Some(res);
  }

  // F[constant] = constant * Sqrt[2*Pi] * DiracDelta[w]
  if !depends_on(expr, t) {
    return Some(make_times(vec![
      expr.clone(),
      make_sqrt(make_times(vec![Expr::Integer(2), const_expr("Pi")])),
      make_dirac_delta(w.clone()),
    ]));
  }

  // F[DiracDelta[t]] = 1/Sqrt[2*Pi]
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "DiracDelta"
    && fargs.len() == 1
  {
    if let Expr::Identifier(v) = fargs[0]
      && v == t
    {
      return Some(make_power(
        make_times(vec![Expr::Integer(2), const_expr("Pi")]),
        call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
      ));
    }
    // F[DiracDelta[t - a]] = E^(i*a*w) / Sqrt[2*Pi]
    if let Some(neg_a) = extract_linear_s_offset(fargs[0], t) {
      // DiracDelta[t + neg_a] means shift by -neg_a
      // F = E^(i*(-neg_a)*w) / Sqrt[2*Pi]
      return Some(make_times(vec![
        make_power(
          const_expr("E"),
          make_times(vec![
            const_expr("I"),
            make_times(vec![Expr::Integer(-1), neg_a]),
            w.clone(),
          ]),
        ),
        make_power(
          make_times(vec![Expr::Integer(2), const_expr("Pi")]),
          call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
        ),
      ]));
    }
  }

  // F[UnitBox[c*t]] for constant c. Let a = 1/c (the box width in t).
  // For UnitBox[c*t]: the indicator is non-zero on |c*t| < 1/2, i.e. width 1/a.
  // Result = (1/|c|) / Sqrt[2*Pi] * Sinc[w / (2|c|)]
  //       = a/Sqrt[2*Pi] * Sinc[a*w/2]
  // Wolfram simplifies for even a: a=2k gives k*Sqrt[2/Pi]*Sinc[k*w].
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "UnitBox"
    && fargs.len() == 1
    && let Some(coeff) = extract_linear_coeff(fargs[0], t)
  {
    // a = 1/coeff
    let a = match &coeff {
      Expr::Integer(c) if *c > 0 => Some(*c),
      _ => None,
    };
    // If coeff is exactly 1/n for integer n > 0, then a = n.
    let a_from_recip = match &coeff {
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(1), Expr::Integer(d)) if *d > 0 => Some(*d),
          _ => None,
        }
      }
      _ => None,
    };
    let inv_a = a; // coeff = a → 1/a in front; w arg w/(2a)
    if let Some(av) = a_from_recip {
      // coeff = 1/av, so UnitBox[t/av]. result = av/Sqrt[2π] * Sinc[av*w/2]
      let half_aw = if av % 2 == 0 {
        // av*w/2 = (av/2)*w
        let k = av / 2;
        if k == 1 {
          w.clone()
        } else {
          make_times(vec![Expr::Integer(k), w.clone()])
        }
      } else {
        // av*w/2 stays as fraction
        make_times(vec![
          call("Rational", vec![Expr::Integer(av), Expr::Integer(2)]),
          w.clone(),
        ])
      };
      let sinc = call1("Sinc", half_aw);
      // Prefactor
      let prefactor = if av % 2 == 0 {
        // av/Sqrt[2π] = (av/2) * Sqrt[2/π]
        let k = av / 2;
        let sqrt_two_over_pi = make_sqrt(make_times(vec![
          Expr::Integer(2),
          make_power(const_expr("Pi"), Expr::Integer(-1)),
        ]));
        if k == 1 {
          sqrt_two_over_pi
        } else {
          make_times(vec![Expr::Integer(k), sqrt_two_over_pi])
        }
      } else {
        // av/Sqrt[2π]
        let sqrt_2pi =
          make_sqrt(make_times(vec![Expr::Integer(2), const_expr("Pi")]));
        let inv_sqrt = make_power(sqrt_2pi, Expr::Integer(-1));
        if av == 1 {
          inv_sqrt
        } else {
          make_times(vec![Expr::Integer(av), inv_sqrt])
        }
      };
      return Some(make_times(vec![prefactor, sinc]));
    }
    if let Some(c_val) = inv_a {
      // coeff = c (positive integer), UnitBox[c*t].
      // result = (1/c)/Sqrt[2π] * Sinc[w/(2c)]
      let arg = if c_val == 1 {
        // w/2
        make_times(vec![
          call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
          w.clone(),
        ])
      } else {
        make_times(vec![
          call("Rational", vec![Expr::Integer(1), Expr::Integer(2 * c_val)]),
          w.clone(),
        ])
      };
      let sinc = call1("Sinc", arg);
      let sqrt_2pi =
        make_sqrt(make_times(vec![Expr::Integer(2), const_expr("Pi")]));
      let inv_sqrt = make_power(sqrt_2pi, Expr::Integer(-1));
      let prefactor = if c_val == 1 {
        inv_sqrt
      } else {
        make_times(vec![
          call("Rational", vec![Expr::Integer(1), Expr::Integer(c_val)]),
          inv_sqrt,
        ])
      };
      return Some(make_times(vec![prefactor, sinc]));
    }
  }

  if let Some((fname, fargs)) = as_func_args(expr) {
    // F[E^(-a*t^2)] = E^(-w^2/(4a)) / Sqrt[2a]
    if fname == "Power" && fargs.len() == 2 {
      let is_e = matches!(fargs[0], Expr::Identifier(b) if b == "E")
        || matches!(fargs[0], Expr::Constant(b) if b == "E");
      if is_e {
        if let Some(a) = match_neg_a_t_squared(fargs[1], t) {
          // F[E^(-a*t^2)] = E^(-w^2/(4a)) / Sqrt[2a]
          return Some(make_times(vec![
            make_power(
              const_expr("E"),
              make_times(vec![
                Expr::Integer(-1),
                make_power(w.clone(), Expr::Integer(2)),
                make_power(
                  make_times(vec![Expr::Integer(4), a.clone()]),
                  Expr::Integer(-1),
                ),
              ]),
            ),
            make_power(
              make_times(vec![Expr::Integer(2), a]),
              call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
            ),
          ]));
        }
        // F[E^(-a*|t|)] = Sqrt[2/Pi] * a / (a^2 + w^2)
        if let Some(a) = match_neg_a_abs_t(fargs[1], t) {
          return Some(make_times(vec![
            make_sqrt(make_times(vec![
              Expr::Integer(2),
              make_power(const_expr("Pi"), Expr::Integer(-1)),
            ])),
            a.clone(),
            make_power(
              make_plus(vec![
                make_power(a, Expr::Integer(2)),
                make_power(w.clone(), Expr::Integer(2)),
              ]),
              Expr::Integer(-1),
            ),
          ]));
        }
      }
    }

    // F[Sin[a*t]] = I*Sqrt[Pi/2] * (DiracDelta[w-a] - DiracDelta[w+a])
    // Wait, Mathematica gives: I*Sqrt[Pi/2]*DiracDelta[-a + w] - I*Sqrt[Pi/2]*DiracDelta[a + w]
    if fname == "Sin"
      && fargs.len() == 1
      && let Some(a) = extract_linear_coeff(fargs[0], t)
    {
      let coeff = make_times(vec![
        const_expr("I"),
        make_sqrt(make_times(vec![
          const_expr("Pi"),
          make_power(Expr::Integer(2), Expr::Integer(-1)),
        ])),
      ]);
      return Some(make_plus(vec![
        make_times(vec![
          coeff.clone(),
          delta_at(make_times(vec![Expr::Integer(-1), a.clone()]), w),
        ]),
        make_times(vec![Expr::Integer(-1), coeff, delta_at(a, w)]),
      ]));
    }

    // F[Cos[a*t]] = Sqrt[Pi/2] * (DiracDelta[w-a] + DiracDelta[w+a])
    if fname == "Cos"
      && fargs.len() == 1
      && let Some(a) = extract_linear_coeff(fargs[0], t)
    {
      let coeff = make_sqrt(make_times(vec![
        const_expr("Pi"),
        make_power(Expr::Integer(2), Expr::Integer(-1)),
      ]));
      return Some(make_plus(vec![
        make_times(vec![
          coeff.clone(),
          delta_at(make_times(vec![Expr::Integer(-1), a.clone()]), w),
        ]),
        make_times(vec![coeff, delta_at(a, w)]),
      ]));
    }

    // F[1/t] = (I*Pi*Sign[w])/Sqrt[2*Pi]
    if fname == "Power"
      && fargs.len() == 2
      && let Expr::Identifier(base) = fargs[0]
      && base == t
      && matches!(fargs[1], Expr::Integer(-1))
    {
      return Some(make_times(vec![
        const_expr("I"),
        make_sqrt(div2(const_expr("Pi"), Expr::Integer(2))),
        call1("Sign", w.clone()),
      ]));
    }

    // Linearity: F[a + b] = F[a] + F[b]
    if fname == "Plus" {
      // Decaying parts share one fraction.
      if let Some(whole) = fourier_pair(expr, t, w)
        && !has_dirac_delta(&whole)
      {
        return Some(whole);
      }
      let mut terms = Vec::new();
      for arg in &fargs {
        // Flatten nested Plus results
        match fourier_transform_inner(arg, t, w)? {
          Expr::FunctionCall { ref name, ref args } if name == "Plus" => {
            terms.extend(args.iter().cloned());
          }
          ft => terms.push(ft),
        }
      }
      // Collect like terms that share the same DiracDelta factor
      let terms = collect_dirac_like_terms(terms);
      let sum = make_plus(terms);
      // The constant of a DiracDelta[t] joins the fraction of the rest.
      if has_dirac_delta(expr) && !has_dirac_delta(&sum) {
        let scale =
          make_sqrt(make_times(vec![Expr::Integer(2), const_expr("Pi")]));
        let whole = crate::functions::dsolve_tools::together(make_times(vec![
          make_plus(
            crate::functions::polynomial_ast::collect_additive_terms(&sum)
              .into_iter()
              .map(|term| make_times(vec![term, scale.clone()]))
              .collect(),
          ),
        ]));
        return Some(div2(whole, scale));
      }
      return Some(sum);
    }

    // Linearity: F[c * f(t)] = c * F[f(t)] where c doesn't depend on t
    if fname == "Times" && fargs.len() >= 2 {
      let mut constants = Vec::new();
      let mut t_dependent = Vec::new();
      for arg in &fargs {
        if depends_on(arg, t) {
          t_dependent.push((*arg).clone());
        } else {
          constants.push((*arg).clone());
        }
      }
      if !constants.is_empty() && !t_dependent.is_empty() {
        let t_part = if t_dependent.len() == 1 {
          t_dependent[0].clone()
        } else {
          times(t_dependent)
        };
        if let Some(ft) = fourier_transform_inner(&t_part, t, w) {
          // A sum of impulses takes the factor into each of its terms.
          let terms =
            crate::functions::polynomial_ast::collect_additive_terms(&ft);
          if terms.len() > 1
            && terms.iter().all(|term| {
              has_dirac_delta(term)
                || crate::syntax::mentions_symbol(term, "DiracDelta")
            })
          {
            return Some(make_plus(
              terms
                .into_iter()
                .map(|term| {
                  let mut factors = constants.clone();
                  factors.push(term);
                  make_times(factors)
                })
                .collect(),
            ));
          }
          constants.push(ft);
          return Some(make_times(constants));
        }
      }
    }
  }

  fourier_pair(expr, t, w)
}

/// Match exponent of form -a*t^2 where a > 0 and return a.
fn match_neg_a_t_squared(exp: &Expr, t: &str) -> Option<Expr> {
  // After normalization, -t^2 might appear as Times[-1, Power[t, 2]]
  // and -a*t^2 as Times[-1, a, Power[t, 2]] or Times[Times[-1, a], Power[t, 2]]
  if let Some((fname, fargs)) = as_func_args(exp)
    && fname == "Times"
  {
    // Find t^2 factor and collect the rest
    let mut t_sq_idx = None;
    for (i, arg) in fargs.iter().enumerate() {
      if let Some(("Power", pargs)) = as_func_args(arg)
        && pargs.len() == 2
        && let Expr::Identifier(v) = pargs[0]
        && v == t
        && matches!(pargs[1], Expr::Integer(2))
      {
        t_sq_idx = Some(i);
        break;
      }
    }
    if let Some(idx) = t_sq_idx {
      let rest: Vec<_> = fargs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != idx)
        .map(|(_, a)| (*a).clone())
        .collect();
      if rest.iter().all(|a| !depends_on(a, t)) {
        // The coefficient of t^2 is the product of rest
        // We need it to be negative (i.e. -a where a > 0)
        // Return a = -coefficient
        let coeff = if rest.len() == 1 {
          rest[0].clone()
        } else {
          times(rest)
        };
        // a = -coeff (negate)
        return Some(make_times(vec![Expr::Integer(-1), coeff]));
      }
    }
  }
  None
}

/// Match exponent of form -a*Abs[t] and return a.
fn match_neg_a_abs_t(exp: &Expr, t: &str) -> Option<Expr> {
  if let Some((fname, fargs)) = as_func_args(exp)
    && fname == "Times"
  {
    // Find Abs[t] factor
    let mut abs_idx = None;
    for (i, arg) in fargs.iter().enumerate() {
      if let Some(("Abs", aargs)) = as_func_args(arg)
        && aargs.len() == 1
        && let Expr::Identifier(v) = aargs[0]
        && v == t
      {
        abs_idx = Some(i);
        break;
      }
    }
    if let Some(idx) = abs_idx {
      let rest: Vec<_> = fargs
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != idx)
        .map(|(_, a)| (*a).clone())
        .collect();
      if rest.iter().all(|a| !depends_on(a, t)) {
        let coeff = if rest.len() == 1 {
          rest[0].clone()
        } else {
          times(rest)
        };
        return Some(make_times(vec![Expr::Integer(-1), coeff]));
      }
    }
  }
  None
}

// ── InverseFourierTransform implementation ───────────────────────────
// Convention: F^-1[g(w), w, t] = (1/√(2π)) ∫_{-∞}^{∞} g(w) e^{-iwt} dw

/// The inverse transform at `-minus_t`: the forward one at `minus_t`, but for
/// the form of the transform of `Sinc`.
fn inverse_fourier_inner(expr: &Expr, w: &str, minus_t: &Expr) -> Option<Expr> {
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Sinc"
    && fargs.len() == 1
    && let Expr::Identifier(v) = fargs[0]
    && v == w
  {
    // F^-1[Sinc[w]] = (Sqrt[Pi/2] * (Sign[1 - t] + Sign[1 + t])) / 2.
    // Recovers the indicator of (-1, 1) (mod the Sqrt[2π] normalization)
    // since Sinc is the forward transform of UnitBox[t/2].
    let sign =
      |point: Expr| call1("Sign", make_plus(vec![Expr::Integer(1), point]));
    return Some(make_times(vec![
      make_sqrt(div2(const_expr("Pi"), Expr::Integer(2))),
      make_plus(vec![
        sign(minus_t.clone()),
        sign(make_times(vec![Expr::Integer(-1), minus_t.clone()])),
      ]),
      make_power(Expr::Integer(2), Expr::Integer(-1)),
    ]));
  }
  fourier_transform_inner(expr, w, minus_t)
}

/// Extract the value from a DSolve-like result: {{y[x] -> value}} -> value
/// `NDSolveValue[eqns, expr, {t, a, b}]` for an `expr` of the solution
/// (`y[2]`, `y[1]^2 + 1`, `y'[1]`): its value with the unknowns put in.
/// An `expr` without an unknown is its own value; `None` where it is one or
/// a list of them.
fn value_of_solution(args: &[Expr]) -> Option<Expr> {
  // (Symbols may stand for the equations and the value.)
  let evaluated;
  let args = if args[..2].iter().any(|a| matches!(a, Expr::Identifier(_))) {
    evaluated = crate::functions::ode_ast::evaluate_ndsolve_args(args).ok()?;
    &evaluated[..]
  } else {
    args
  };
  let Expr::List(domain) = &args[2] else {
    return None;
  };
  let Some(Expr::Identifier(t)) = domain.first() else {
    return None;
  };
  // An unknown, or its value at the variable.
  let is_plain = |e: &Expr| match e {
    Expr::Identifier(_) => true,
    Expr::FunctionCall { args, .. } => {
      matches!(&args[..], [Expr::Identifier(x)] if x == t)
    }
    _ => false,
  };
  let mut unknowns: Vec<String> = Vec::new();
  collect_unknowns(&args[0], &mut unknowns);
  if unknowns.is_empty() {
    return None;
  }
  unknowns.retain(|u| mentions_function(&args[1], u));
  if unknowns.is_empty() {
    crate::emit_message(
      "NDSolveValue::noout: No functions were specified for output from \
       NDSolveValue.",
    );
    return Some(args[1].clone());
  }
  match &args[1] {
    Expr::List(items) if items.iter().all(is_plain) => return None,
    e if is_plain(e) => return None,
    _ => {}
  }
  let mut solve = args.to_vec();
  solve[1] = Expr::List(unknowns.iter().map(|u| id_expr(u)).collect());
  let solution =
    crate::functions::ode_ast::ndsolve_ast_with_head(&solve, "NDSolveValue")
      .ok()?;
  let Expr::List(solutions) = &solution else {
    return None;
  };
  let first = solutions.first()?;
  matches!(first, Expr::List(_)).then_some(())?;
  crate::evaluator::evaluate_function_call_ast(
    "ReplaceAll",
    &[args[1].clone(), first.clone()],
  )
  .ok()
}

/// The functions whose derivatives occur in `e`.
fn collect_unknowns(e: &Expr, out: &mut Vec<String>) {
  if let Expr::CurriedCall { func, args } = e
    && let Expr::FunctionCall { name, .. } = func.as_ref()
    && name == "Derivative"
    && let [Expr::Identifier(f)] = &args[..]
    && !out.contains(f)
  {
    out.push(f.clone());
  }
  if let Expr::CurriedCall { func, .. } = e {
    collect_unknowns(func, out);
  }
  for child in crate::syntax::expr_children(e) {
    collect_unknowns(child, out);
  }
}

/// Whether `f` occurs in `e`, as a symbol or as a head.
fn mentions_function(e: &Expr, f: &str) -> bool {
  matches!(e, Expr::Identifier(n) if n == f)
    || matches!(e, Expr::FunctionCall { name, .. } if name == f)
    || matches!(e, Expr::CurriedCall { func, .. } if mentions_function(func, f))
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(|c| mentions_function(c, f))
}

fn extract_value_from_solve_result(expr: &Expr) -> Option<Expr> {
  fn replacement_of(rule: &Expr) -> Option<Expr> {
    match rule {
      Expr::Rule { replacement, .. } => Some(replacement.as_ref().clone()),
      Expr::FunctionCall { name, args }
        if name == "Rule" && args.len() == 2 =>
      {
        Some(args[1].clone())
      }
      _ => None,
    }
  }
  let Expr::List(outer) = expr else { return None };
  let Some(Expr::List(inner)) = outer.first() else {
    return None;
  };
  match &inner[..] {
    [] => None,
    [single] => replacement_of(single),
    // A system's solution is one rule per function; the value is the list of
    // their right-hand sides, in the order the functions were asked for.
    many => many
      .iter()
      .map(replacement_of)
      .collect::<Option<Vec<_>>>()
      .map(|values| Expr::List(values.into())),
  }
}

/// The value of a number literal. `Pi` and the like are left symbolic.
fn literal_value(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => literal_value(operand).map(|v| -v),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      Some(literal_value(&args[0])? / literal_value(&args[1])?)
    }
    _ => None,
  }
}

fn contains_variable(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Identifier(name) => name == var,
    Expr::Integer(_) | Expr::Real(_) | Expr::String(_) => false,
    Expr::BinaryOp { left, right, .. } => {
      contains_variable(left, var) || contains_variable(right, var)
    }
    Expr::UnaryOp { operand, .. } => contains_variable(operand, var),
    Expr::FunctionCall { name, args } => {
      if name == "Rational" {
        return false;
      }
      args.iter().any(|a| contains_variable(a, var))
    }
    Expr::List(items) => items.iter().any(|a| contains_variable(a, var)),
    _ => false,
  }
}

/// GeneratingFunction[a_n, n, x] = Sum[a_n * x^n, {n, 0, Infinity}]
/// SeriesCoefficient[f, {x, 0, n}] with a symbolic index `n`. Recognizes a few
/// standard Maclaurin series and returns the general term as a Piecewise:
///   Exp[a x]        -> {{a^n/n!,           n >= 0}, 0}
///   Cosh[a x]       -> {{a^n/n!, Mod[n,2]==0 && n >= 0}, 0}
///   Sinh[a x]       -> {{a^n/n!, Mod[n,2]==1 && n >= 0}, 0}
///   1/(1 - a x)^k   -> {{Binomial[n+k-1, k-1] a^n, n >= 0}, 0}
/// Returns `None` for anything else (left unevaluated), matching wolframscript's
/// support for these forms.
/// The unknown functions in a target of `DSolveValue` that is no plain
/// `y`, `y[x]` or list of them: `{y}` for `y[2]` or `y'[x] + 1`.
fn dsolve_target_functions(target: &Expr, var: &Expr) -> Option<Vec<Expr>> {
  let Expr::Identifier(x) = var else {
    return None;
  };
  let plain = |e: &Expr| match e {
    Expr::Identifier(_) => true,
    Expr::FunctionCall { args, .. } => {
      matches!(&args[..], [Expr::Identifier(v)] if v == x)
    }
    _ => false,
  };
  let is_plain = match target {
    Expr::List(items) => items.iter().all(plain),
    e => plain(e),
  };
  if is_plain {
    return None;
  }
  fn collect(e: &Expr, found: &mut Vec<String>) {
    let mut add = |name: &String| {
      if !found.contains(name) {
        found.push(name.clone());
      }
    };
    match e {
      Expr::FunctionCall { name, args } => {
        if args.len() == 1
          && name.chars().next().is_some_and(char::is_lowercase)
        {
          add(name);
        }
        for a in args {
          collect(a, found);
        }
      }
      Expr::CurriedCall { func, args } => {
        if let Expr::CurriedCall { func: d, args: of } = func.as_ref()
          && matches!(d.as_ref(), Expr::FunctionCall { name, .. }
            if name == "Derivative")
          && let [Expr::Identifier(name)] = &of[..]
        {
          add(name);
        }
        for a in args {
          collect(a, found);
        }
      }
      other => {
        for c in crate::syntax::expr_children(other) {
          collect(c, found);
        }
      }
    }
  }
  let mut found = Vec::new();
  collect(target, &mut found);
  (!found.is_empty()).then(|| found.iter().map(|name| id_expr(name)).collect())
}

/// `SeriesCoefficient[f, {x, x0, n}]` for a logarithm of a linear function,
/// and for a sine or cosine away from 0.
fn shifted_series_coefficient(f: &Expr, spec: &Expr) -> Option<Expr> {
  let Expr::List(parts) = spec else {
    return None;
  };
  let [Expr::Identifier(x), center, n @ Expr::Identifier(nvar)] =
    parts.as_slice()
  else {
    return None;
  };
  let Expr::FunctionCall { name, args } = f else {
    return None;
  };
  let [argument] = args.as_slice() else {
    return None;
  };
  if crate::functions::polynomial_ast::contains_var(center, x)
    || crate::functions::polynomial_ast::contains_var(argument, nvar)
  {
    return None;
  }
  let ev = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let int = Expr::Integer;
  let slope = ev(&call("D", vec![argument.clone(), id_expr(x)]))?;
  if crate::functions::polynomial_ast::contains_var(&slope, x)
    || matches!(slope, Expr::Integer(0))
  {
    return None;
  }
  let value = ev(&crate::syntax::substitute_variable(argument, x, center))?;
  let when = |coefficient: Expr, condition: Expr| {
    Expr::List(vec![coefficient, condition].into())
  };
  let compare = |op: ComparisonOp, bound: i128| Expr::Comparison {
    operands: vec![n.clone(), int(bound)],
    operators: vec![op],
  };
  let cases = match name.as_str() {
    "Log" if !matches!(value, Expr::Integer(0)) => {
      let ratio = ev(&div2(slope, value.clone()))?;
      let terms = times(vec![
        pow2(ev(&neg(ratio))?, n.clone()),
        pow2(n.clone(), int(-1)),
      ]);
      let mut cases =
        vec![when(neg(terms), compare(ComparisonOp::GreaterEqual, 1))];
      let constant = ev(&call1("Log", value))?;
      if !matches!(constant, Expr::Integer(0)) {
        cases.push(when(constant, compare(ComparisonOp::Equal, 0)));
      }
      cases
    }
    "Sinh" | "Cosh" if !matches!(value, Expr::Integer(0)) => {
      let even = i128::from(name == "Sinh");
      let case = |head: &str, parity: i128| {
        when(
          div2(
            times2(pow2(slope.clone(), n.clone()), call1(head, value.clone())),
            call1("Factorial", n.clone()),
          ),
          call(
            "And",
            vec![
              Expr::Comparison {
                operands: vec![
                  call("Mod", vec![n.clone(), int(2)]),
                  int(parity),
                ],
                operators: vec![ComparisonOp::Equal],
              },
              compare(ComparisonOp::GreaterEqual, 0),
            ],
          ),
        )
      };
      vec![case("Cosh", even), case("Sinh", 1 - even)]
    }
    "Sin" | "Cos" if !matches!(value, Expr::Integer(0)) => {
      let phase = plus2(value, div2(times2(n.clone(), id_expr("Pi")), int(2)));
      let term = div2(
        times2(pow2(slope, n.clone()), call1(name, phase)),
        call1("Factorial", n.clone()),
      );
      vec![when(term, compare(ComparisonOp::GreaterEqual, 0))]
    }
    _ => return None,
  };
  Some(call("Piecewise", vec![Expr::List(cases.into()), int(0)]))
}

fn symbolic_series_coefficient(f: &Expr, spec: &Expr) -> Option<Expr> {
  let Expr::List(parts) = spec else {
    return None;
  };
  if parts.len() != 3 {
    return None;
  }
  let Expr::Identifier(x) = &parts[0] else {
    return None;
  };
  if !matches!(&parts[1], Expr::Integer(0)) {
    return None;
  }
  let Expr::Identifier(nvar) = &parts[2] else {
    return None;
  };

  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let is_int = |e: &Expr, v: i128| matches!(e, Expr::Integer(k) if *k == v);
  // Coefficient[e, x, deg].
  let coeff = |e: &Expr, deg: i128| -> Option<Expr> {
    ev(call(
      "Coefficient",
      vec![e.clone(), Expr::Identifier(x.clone()), Expr::Integer(deg)],
    ))
  };
  // Extract `a` when `arg == a*x` exactly (linear monomial, no constant term).
  let linear = |arg: &Expr| -> Option<Expr> {
    if !is_int(&coeff(arg, 0)?, 0) {
      return None;
    }
    let a = coeff(arg, 1)?;
    let residual = ev(call1(
      "Expand",
      minus2(arg.clone(), times2(a.clone(), Expr::Identifier(x.clone()))),
    ))?;
    is_int(&residual, 0).then_some(a)
  };
  // `(a)` string with parentheses so a negative `a` keeps its sign inside a power.
  let paren = |a: &Expr| format!("({})", expr_to_string(a));

  // Build and parse `Piecewise[{{coeff, cond}}, 0]`.
  let build = |coeff_src: String, cond: &str| -> Option<Expr> {
    let src = format!("Piecewise[{{{{{coeff_src}, {cond}}}}}, 0]");
    string_to_expr(&src).ok()
  };

  // A numeric factor goes into the coefficient.
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(f);
  if let [factor, function @ Expr::FunctionCall { args, .. }] = &factors[..]
    && args.len() == 1
    && crate::functions::predicate_ast::is_numeric_q(factor)
    && let Some(plain) = symbolic_series_coefficient(function, spec)
    && let Expr::FunctionCall { name, args } = &plain
    && name == "Piecewise"
    && let [Expr::List(cases), Expr::Integer(0)] = args.as_slice()
    && let [Expr::List(case)] = cases.as_slice()
    && let [value, condition] = case.as_slice()
  {
    return ev(call(
      "Piecewise",
      vec![
        Expr::List(
          vec![Expr::List(
            vec![times2(factor.clone(), value.clone()), condition.clone()]
              .into(),
          )]
          .into(),
        ),
        Expr::Integer(0),
      ],
    ));
  }
  // `c x^m E^(a x^k)` has a coefficient at every k-th power from `x^m` on.
  {
    let int = Expr::Integer;
    let as_power = crate::functions::symbolic_sums::as_power;
    let variable = |e: &Expr| matches!(e, Expr::Identifier(s) if s == x);
    let monomial = |e: &Expr| -> Option<(Expr, i128)> {
      let mut rest = Vec::new();
      let mut degree = 0;
      for factor in
        crate::functions::polynomial_ast::collect_multiplicative_factors(e)
      {
        if variable(&factor) {
          degree += 1;
        } else if let Some((base, Expr::Integer(p @ 1..))) = as_power(&factor)
          && variable(&base)
        {
          degree += p;
        } else if crate::functions::polynomial_ast::contains_var(&factor, x) {
          return None;
        } else {
          rest.push(factor);
        }
      }
      Some((ev(times(rest))?, degree))
    };
    let mut outside = Vec::new();
    let mut exponent = None;
    for factor in &factors {
      match as_power(factor) {
        Some((Expr::Constant(ref b) | Expr::Identifier(ref b), p))
          if b == "E"
            && exponent.is_none()
            && crate::functions::polynomial_ast::contains_var(&p, x) =>
        {
          exponent = Some(p);
        }
        _ => outside.push(factor.clone()),
      }
    }
    if let Some(exponent) = exponent
      && let Some((a, k @ 2..)) = monomial(&exponent)
      && let Some((c, m)) = monomial(&if outside.is_empty() {
        int(1)
      } else {
        times(outside)
      })
      && crate::functions::predicate_ast::is_numeric_q(&c)
    {
      let n = &parts[2];
      let condition = |offset: i128| {
        let index = plus2(int(-offset), n.clone());
        let index = if offset == 0 { n.clone() } else { index };
        call(
          "And",
          vec![
            call("Equal", vec![call("Mod", vec![index, int(k)]), int(0)]),
            call("GreaterEqual", vec![n.clone(), int(offset)]),
          ],
        )
      };
      let ratio = div2(n.clone(), int(k));
      let value = if is_int(&a, 1) {
        Some(div2(
          c,
          call1("Gamma", div2(plus2(int(k - m), n.clone()), int(k))),
        ))
      } else if m == 0
        && is_int(&c, 1)
        && crate::functions::math_ast::expr_to_rational(&a)
          .is_some_and(|(p, _)| p > 0)
      {
        Some(div2(
          pow2(a, ratio.clone()),
          call1("Gamma", plus2(int(1), ratio)),
        ))
      } else {
        None
      };
      if let Some(value) = value {
        return ev(call(
          "Piecewise",
          vec![
            Expr::List(
              vec![Expr::List(vec![value, condition(m)].into())].into(),
            ),
            int(0),
          ],
        ));
      }
    }
  }
  // Series with the numbers of Euler and Bernoulli.
  if let Expr::FunctionCall { name, args } = f
    && let [argument] = args.as_slice()
    && let Some(a) = linear(argument)
    && !is_int(&a, 0)
  {
    let n = nvar;
    let slope = format!("{}^{n}", paren(&a));
    let odd = format!("Mod[{n}, 2] == 1");
    let bernoulli = format!("(-1 + 2^(1 + {n}))*BernoulliB[1 + {n}]");
    let unit = is_int(&a, 1);
    let found = match name.as_str() {
      "Sech" => {
        Some((format!("{slope}*EulerE[{n}]/{n}!"), format!("{n} >= 0")))
      }
      "Sec" => Some((
        format!("(I*{})^{n}*EulerE[{n}]/{n}!", paren(&a)),
        format!("Mod[{n}, 2] == 0 && {n} >= 0"),
      )),
      "Tanh" => Some((
        format!("2^(1 + {n})*{slope}*{bernoulli}/(1 + {n})!"),
        format!("{odd} && {n} >= 1"),
      )),
      "Tan" => Some((
        match &a {
          Expr::Integer(k) => format!(
            "I^(1 + {n})*({})^{n}*(-1 + (-1)^{n})*{bernoulli}/(1 + {n})!",
            k.checked_mul(2)?
          ),
          _ => format!(
            "I^(1 + {n})*2^{n}*{slope}*(-1 + (-1)^{n})*{bernoulli}/(1 + {n})!"
          ),
        },
        format!("{n} >= 1"),
      )),
      "ArcSin" if unit => Some((
        format!("Pochhammer[1/2, (-1 + {n})/2]/({n}*((-1 + {n})/2)!)"),
        format!("{odd} && {n} >= 0"),
      )),
      "Erf" if unit => Some((
        format!("(-2*I)*I^{n}/({n}*Sqrt[Pi]*((-1 + {n})/2)!)"),
        format!("{odd} && {n} >= 0"),
      )),
      "Coth" if unit => {
        return ev(
          string_to_expr(&format!(
            "Piecewise[{{{{1, {n} == -1}}, {{2^(1 + {n})*BernoulliB[1 + {n}]/\
             (1 + {n})!, {n} >= 0 && {odd}}}}}, 0]"
          ))
          .ok()?,
        );
      }
      _ => None,
    };
    if let Some((coefficient, condition)) = found {
      return ev(build(coefficient, &condition)?);
    }
  }
  // `1/(E^x - 1)` and `x/(E^x - 1)`.
  let below = |e: &Expr| expr_to_string(e) == format!("(-1 + E^{x})^(-1)");
  if below(f) {
    return ev(build(
      format!("BernoulliB[1 + {nvar}]/(1 + {nvar})!"),
      &format!("{nvar} >= -1"),
    )?);
  }
  if expr_to_string(f) == format!("{x}/(-1 + E^{x})") {
    return ev(build(
      format!("NorlundB[{nvar}, 1]/{nvar}!"),
      &format!("{nvar} >= 0"),
    )?);
  }

  match f {
    // Exp[a x] = E^(a x): a^n / n!.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Constant(c) if c == "E") => {
      let a = linear(right)?;
      build(
        format!("{}^{nvar}/{nvar}!", paren(&a)),
        &format!("{nvar} >= 0"),
      )
    }
    // 1/(1 - a x)^k = (1 - a x)^(-k): Binomial[n+k-1, k-1] a^n.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } if matches!(exp.as_ref(), Expr::Integer(k) if *k < 0) => {
      let Expr::Integer(neg_k) = exp.as_ref() else {
        return None;
      };
      let k = -neg_k;
      // base must be `1 - a x`: constant term 1, linear in x.
      if !is_int(&coeff(base, 0)?, 1) {
        return None;
      }
      let neg_a = coeff(base, 1)?; // = -a
      let a = ev(neg(neg_a))?;
      let residual = ev(call1(
        "Expand",
        minus2(
          base.as_ref().clone(),
          string_to_expr(&format!("1 - {}*{x}", paren(&a))).ok()?,
        ),
      ))?;
      if !is_int(&residual, 0) {
        return None;
      }
      let km1 = k - 1;
      // The rising product, multiplied out but for alternating signs.
      let rising = (1..=km1)
        .map(|j| format!("({nvar} + {j})"))
        .collect::<Vec<_>>()
        .join("*");
      let factorial = (1..=km1)
        .map(|j| j.to_string())
        .collect::<Vec<_>>()
        .join("*");
      let binom = match (km1, expr_to_string(&a).as_str()) {
        (0, _) => "1".to_string(),
        (_, "-1") => format!("{rising}/({factorial})"),
        _ => format!("Expand[{rising}]/({factorial})"),
      };
      build(
        format!("{binom}*{}^{nvar}", paren(&a)),
        &format!("{nvar} >= 0"),
      )
    }
    // (a + b x)^p with a positive-integer or fractional exponent p: the
    // binomial series a^(p-n) b^n Binomial[p, n]. A positive integer p
    // truncates at n = p (so the index is bounded), while a fraction runs for
    // all n >= 0. The constant term a must be non-zero.
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } if matches!(exp.as_ref(), Expr::Integer(p) if *p >= 1)
      || matches!(exp.as_ref(),
        Expr::FunctionCall { name, .. } if name == "Rational") =>
    {
      // base must be `a + b x`: a non-zero constant term plus a linear term.
      let a = coeff(base, 0)?;
      if is_int(&a, 0) {
        return None;
      }
      let b = coeff(base, 1)?;
      let residual = ev(call1(
        "Expand",
        minus2(
          base.as_ref().clone(),
          string_to_expr(&format!("{} + {}*{x}", paren(&a), paren(&b))).ok()?,
        ),
      ))?;
      if !is_int(&residual, 0) {
        return None;
      }
      let p_str = expr_to_string(exp);
      let cond = match exp.as_ref() {
        Expr::Integer(p) => {
          format!("Inequality[0, LessEqual, {nvar}, LessEqual, {p}]")
        }
        _ => format!("{nvar} >= 0"),
      };
      build(
        format!(
          "{}^({p_str} - {nvar})*{}^{nvar}*Binomial[{p_str}, {nvar}]",
          paren(&a),
          paren(&b)
        ),
        &cond,
      )
    }
    // Log[1 + a x]: -((-a)^n / n) for n >= 1.
    Expr::FunctionCall { name, args: fa } if name == "Log" && fa.len() == 1 => {
      if !is_int(&coeff(&fa[0], 0)?, 1) {
        return None;
      }
      let a = coeff(&fa[0], 1)?;
      let residual = ev(call1(
        "Expand",
        minus2(
          fa[0].clone(),
          string_to_expr(&format!("1 + {}*{x}", paren(&a))).ok()?,
        ),
      ))?;
      if !is_int(&residual, 0) {
        return None;
      }
      build(
        format!("-((-{})^{nvar}/{nvar})", paren(&a)),
        &format!("{nvar} >= 1"),
      )
    }
    // Cosh[a x] / Sinh[a x]: a^n/n! on the even / odd indices.
    Expr::FunctionCall { name, args: fa }
      if (name == "Cosh" || name == "Sinh") && fa.len() == 1 =>
    {
      let a = linear(&fa[0])?;
      let parity = i32::from(name != "Cosh");
      build(
        format!("{}^{nvar}/{nvar}!", paren(&a)),
        &format!("Mod[{nvar}, 2] == {parity} && {nvar} >= 0"),
      )
    }
    _ => None,
  }
}

fn generating_function(
  expr: &Expr,
  n_expr: &Expr,
  x_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let n = match n_expr {
    Expr::Identifier(name) => name.as_str(),
    // Multivariate: GeneratingFunction[a, {n, m}, {x, y}]
    Expr::List(ns) => {
      if let Expr::List(xs) = x_expr
        && ns.len() == xs.len()
        && ns.len() >= 2
      {
        return generating_function_multivariate(expr, ns, xs);
      }
      return Ok(call(
        "GeneratingFunction",
        vec![expr.clone(), n_expr.clone(), x_expr.clone()],
      ));
    }
    _ => {
      return Ok(call(
        "GeneratingFunction",
        vec![expr.clone(), n_expr.clone(), x_expr.clone()],
      ));
    }
  };

  if let Some(result) = gf_inner(expr, n, x_expr)? {
    crate::evaluator::evaluate_expr_to_expr(&result)
  } else if let Some(sum) = crate::functions::symbolic_sums::power_series_sum(
    &times2(expr.clone(), pow2(x_expr.clone(), n_expr.clone())),
    n,
  ) {
    Ok(sum)
  } else {
    Ok(call(
      "GeneratingFunction",
      vec![expr.clone(), n_expr.clone(), x_expr.clone()],
    ))
  }
}

/// Multivariate generating function: reduce from right to left
fn generating_function_multivariate(
  expr: &Expr,
  ns: &[Expr],
  xs: &[Expr],
) -> Result<Expr, InterpreterError> {
  // Process innermost variable first (rightmost), then work outward
  let mut result = expr.clone();
  for i in (0..ns.len()).rev() {
    let n_var = &ns[i];
    let x_var = &xs[i];
    result = generating_function(&result, n_var, x_var)?;
    // If it came back unevaluated, we can't continue
    if let Expr::FunctionCall { ref name, .. } = result
      && name == "GeneratingFunction"
    {
      return Ok(call(
        "GeneratingFunction",
        vec![
          expr.clone(),
          Expr::List(ns.to_vec().into()),
          Expr::List(xs.to_vec().into()),
        ],
      ));
    }
  }
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// Core pattern matching for generating functions.
/// Returns Some(result) if a closed form is found, None otherwise.
fn gf_inner(
  expr: &Expr,
  n: &str,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // Case 0: expr doesn't depend on n => constant * 1/(1-x)
  if !depends_on(expr, n) {
    // c/(1-x)
    return Ok(Some(div2(
      expr.clone(),
      minus2(Expr::Integer(1), x.clone()),
    )));
  }

  // Case 1: expr = n (just the variable)
  if matches!(expr, Expr::Identifier(name) if name == n) {
    // x/(-1+x)^2  (canonical Wolfram form; (1-x)^2 = (-1+x)^2 since power is even)
    return Ok(Some(div2(
      x.clone(),
      pow2(plus2(Expr::Integer(-1), x.clone()), Expr::Integer(2)),
    )));
  }

  // Fibonacci[n] and LucasL[n]: the classic linear-recurrence sequences share
  // the denominator 1 - x - x^2. wolframscript renders them with the
  // `-1 + x + x^2` denominator, so build that exact form.
  if let Expr::FunctionCall {
    name: fname,
    args: fargs,
  } = expr
    && fargs.len() == 1
    && matches!(&fargs[0], Expr::Identifier(v) if v == n)
  {
    let xs = expr_to_string(x);
    let src = match fname.as_str() {
      "Fibonacci" => Some(format!("-({xs}/(-1 + {xs} + {xs}^2))")),
      "LucasL" => Some(format!("(-2 + {xs})/(-1 + {xs} + {xs}^2)")),
      "CatalanNumber" => Some(format!("2/(1 + Sqrt[1 - 4*{xs}])")),
      "HarmonicNumber" => Some(format!("Log[1 - {xs}]/(-1 + {xs})")),
      _ => None,
    };
    if let Some(src) = src
      && let Ok(parsed) = string_to_expr(&src)
    {
      return Ok(Some(parsed));
    }
  }

  // Handle Divide explicitly (before as_func_args normalizes it)
  // Also handle canonical Times[..., Power[..., -1]] and Power[..., -1] forms
  {
    let (num, den) =
      crate::functions::polynomial_ast::together::extract_num_den(expr);
    if !matches!(&den, Expr::Integer(1))
      && let Some(result) = gf_divide(&num, &den, n, x)?
    {
      return Ok(Some(result));
    }
  }

  // Handle Minus: a - b => a + (-b)
  if let Expr::BinaryOp {
    op: BinaryOperator::Minus,
    left,
    right,
  } = expr
  {
    let neg_right = times2(Expr::Integer(-1), *right.clone());
    let as_plus = plus2(*left.clone(), neg_right);
    return gf_inner(&as_plus, n, x);
  }

  // Check for function call / binary op patterns
  if let Some((fname, fargs)) = as_func_args(expr) {
    match fname {
      "Power" if fargs.len() == 2 => {
        return Ok(gf_power(fargs[0], fargs[1], n, x));
      }
      "Plus" => {
        return gf_plus(expr, n, x);
      }
      "Times" => {
        return gf_times(expr, n, x);
      }
      "Factorial" if fargs.len() == 1 => {
        // 1/n! case is handled in gf_times via Power[Factorial[n], -1]
      }
      "Binomial" if fargs.len() == 2 => {
        return Ok(gf_binomial(fargs[0], fargs[1], n, x));
      }
      _ => {}
    }
  }

  // Case: f[n+k] — shifted sequence
  if let Expr::FunctionCall {
    name: fname,
    args: fargs,
  } = expr
    && fargs.len() == 1
    && let Some((shift, inner_var)) = extract_shift(&fargs[0], n)
    && shift > 0
  {
    // GeneratingFunction[f[n+k], n, x] = (1/x^k) * (GF[f[n],n,x] - Sum[f[i]*x^i, {i,0,k-1}])
    let base_expr = Expr::FunctionCall {
      name: fname.clone(),
      args: vec![id_expr(inner_var)].into(),
    };
    let gf_base =
      call("GeneratingFunction", vec![base_expr, id_expr(n), x.clone()]);
    // Subtract the first k terms
    let mut subtract_terms = Vec::new();
    for i in 0..shift {
      let fi = Expr::FunctionCall {
        name: fname.clone(),
        args: vec![Expr::Integer(i as i128)].into(),
      };
      let term = times2(fi, pow2(x.clone(), Expr::Integer(i as i128)));
      subtract_terms.push(term);
    }
    let subtracted = subtract_terms.into_iter().reduce(plus2);
    let numerator = if let Some(sub) = subtracted {
      minus2(gf_base, sub)
    } else {
      gf_base
    };
    let result = div2(numerator, pow2(x.clone(), Expr::Integer(shift as i128)));
    return Ok(Some(result));
  }

  Ok(None)
}

/// Extract shift from expression like n+1, n+2, etc.
/// Returns (shift, variable_name) if the expression is var + constant.
fn extract_shift<'a>(expr: &'a Expr, var: &str) -> Option<(i64, &'a str)> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      if let Expr::Identifier(name) = left.as_ref()
        && name == var
        && let Expr::Integer(k) = right.as_ref()
      {
        return Some((*k as i64, name.as_str()));
      }
      if let Expr::Identifier(name) = right.as_ref()
        && name == var
        && let Expr::Integer(k) = left.as_ref()
      {
        return Some((*k as i64, name.as_str()));
      }
      None
    }
    // Handle FunctionCall Plus[k, n] form
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() == 2 => {
      if let Expr::Identifier(id) = &args[0]
        && id == var
        && let Expr::Integer(k) = &args[1]
      {
        return Some((*k as i64, id.as_str()));
      }
      if let Expr::Identifier(id) = &args[1]
        && id == var
        && let Expr::Integer(k) = &args[0]
      {
        return Some((*k as i64, id.as_str()));
      }
      None
    }
    _ => None,
  }
}

/// Handle Power[base, exp] in generating function context
fn gf_power(
  base: &Expr,
  exp: &Expr,
  n: &str,
  x: &Expr,
) -> std::option::Option<Expr> {
  // Case: a^n where a doesn't depend on n => 1/(1 - a*x)
  if matches!(exp, Expr::Identifier(name) if name == n) && !depends_on(base, n)
  {
    return Some(pow2(
      minus2(Expr::Integer(1), times2(base.clone(), x.clone())),
      Expr::Integer(-1),
    ));
  }

  // Case: n^k where k is a positive integer => Eulerian number formula
  if matches!(base, Expr::Identifier(name) if name == n)
    && !depends_on(exp, n)
    && let Expr::Integer(k) = exp
  {
    let k = *k;
    if k >= 2 {
      return Some(gf_n_power_k(k, x));
    }
  }

  // Case: Power[Factorial[n], -1] => 1/n! => E^x
  if let Expr::Integer(-1) = exp
    && let Expr::FunctionCall { name, args } = base
    && name == "Factorial"
    && args.len() == 1
    && matches!(&args[0], Expr::Identifier(var) if var == n)
  {
    return Some(pow2(const_expr("E"), x.clone()));
  }

  // Case: Power[Factorial[n], -2] => 1/(n!)^2 => BesselI[0, 2*Sqrt[x]]
  if let Expr::Integer(-2) = exp
    && let Expr::FunctionCall { name, args } = base
    && name == "Factorial"
    && args.len() == 1
    && matches!(&args[0], Expr::Identifier(var) if var == n)
  {
    return Some(call(
      "BesselI",
      vec![
        Expr::Integer(0),
        times2(
          Expr::Integer(2),
          crate::functions::math_ast::make_sqrt(x.clone()),
        ),
      ],
    ));
  }

  None
}

/// Generating function for n^k: Sum[n^k * x^n, {n, 0, inf}]
/// Uses the formula involving Eulerian numbers: result = Sum[A(k,j) * x^(j+1), j=0..k-1] / (1-x)^(k+1)
/// where A(k,j) are the Eulerian numbers.
fn gf_n_power_k(k: i128, x: &Expr) -> Expr {
  // Compute Eulerian numbers A(k, j) for j = 0..k-1
  let k_usize = k as usize;
  let eulerian = compute_eulerian_numbers(k_usize);

  // Build numerator polynomial: Sum[A(k,j) * x^(j+1), j=0..k-1]
  // over the denominator (-1+x)^(k+1), the canonical Wolfram form. Since
  // (1-x) = -(-1+x), (1-x)^(k+1) = (-1)^(k+1) * (-1+x)^(k+1): for an odd
  // power the numerator's terms are negated to compensate.
  let sign = if (k + 1) % 2 != 0 { -1i128 } else { 1 };
  let mut num_terms: Vec<Expr> = Vec::new();
  for (j, &coeff) in eulerian.iter().enumerate() {
    let signed_coeff = sign * coeff;
    if signed_coeff == 0 {
      continue;
    }
    let power = (j + 1) as i128;
    let x_pow = if power == 1 {
      x.clone()
    } else {
      pow2(x.clone(), Expr::Integer(power))
    };
    if signed_coeff == 1 {
      num_terms.push(x_pow);
    } else if signed_coeff == -1 {
      num_terms.push(times2(Expr::Integer(-1), x_pow));
    } else {
      num_terms.push(times2(Expr::Integer(signed_coeff), x_pow));
    }
  }

  let numerator = if num_terms.len() == 1 {
    num_terms.into_iter().next().unwrap()
  } else {
    num_terms.into_iter().reduce(plus2).unwrap()
  };

  let denominator =
    pow2(plus2(Expr::Integer(-1), x.clone()), Expr::Integer(k + 1));

  div2(numerator, denominator)
}

/// Compute Eulerian numbers A(k, j) for j = 0..k-1
fn compute_eulerian_numbers(k: usize) -> Vec<i128> {
  // A(k, j) = sum_{i=0}^{j} (-1)^i * C(k+1, i) * (j+1-i)^k
  let mut result = Vec::with_capacity(k);
  for j in 0..k {
    let mut val: i128 = 0;
    for i in 0..=j {
      let sign = if i % 2 == 0 { 1i128 } else { -1 };
      let binom = crate::functions::binomial_coeff(k as i128 + 1, i as i128);
      let base = (j + 1 - i) as i128;
      let power = base.pow(k as u32);
      val += sign * binom * power;
    }
    result.push(val);
  }
  result
}

/// Handle Plus (sum) in generating function — linearity
fn gf_plus(
  expr: &Expr,
  n: &str,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // Collect all terms
  let terms = collect_plus_terms(expr);

  let mut result_terms = Vec::new();
  for term in &terms {
    if let Some(gf) = gf_inner(term, n, x)? {
      result_terms.push(gf);
    } else {
      return Ok(None); // Can't evaluate one term, give up
    }
  }

  let result = result_terms.into_iter().reduce(plus2).unwrap();
  Ok(Some(result))
}

/// Collect all additive terms from a Plus expression tree
fn collect_plus_terms(expr: &Expr) -> Vec<&Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let mut terms = collect_plus_terms(left);
      terms.extend(collect_plus_terms(right));
      terms
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().collect()
    }
    _ => vec![expr],
  }
}

/// Handle Times (product) in generating function
fn gf_times(
  expr: &Expr,
  n: &str,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // Collect all multiplicative factors
  let factors = collect_times_factors(expr);

  // Separate factors into n-dependent and constant
  let mut constants: Vec<&Expr> = Vec::new();
  let mut n_dependent: Vec<&Expr> = Vec::new();

  for factor in &factors {
    if depends_on(factor, n) {
      n_dependent.push(factor);
    } else {
      constants.push(factor);
    }
  }

  // If there's a constant factor, factor it out
  if !constants.is_empty() && !n_dependent.is_empty() {
    let const_product = if constants.len() == 1 {
      (*constants[0]).clone()
    } else {
      constants.iter().copied().cloned().reduce(times2).unwrap()
    };

    let n_product = if n_dependent.len() == 1 {
      (*n_dependent[0]).clone()
    } else {
      n_dependent.iter().copied().cloned().reduce(times2).unwrap()
    };

    if let Some(inner_gf) = gf_inner(&n_product, n, x)? {
      return Ok(Some(times2(const_product, inner_gf)));
    }
  }

  // All factors depend on n: recombine and try as a single expression
  // Handle common combined patterns:

  // c * a^n pattern (all together)
  let recombined = if n_dependent.len() >= 2 {
    n_dependent.iter().copied().cloned().reduce(times2).unwrap()
  } else if n_dependent.len() == 1 {
    (*n_dependent[0]).clone()
  } else {
    return Ok(None);
  };

  // Try specific combined patterns like (-1)^n which is Power[-1, n]
  if let Some((fname, fargs)) = as_func_args(&recombined)
    && fname == "Power"
    && fargs.len() == 2
  {
    return Ok(gf_power(fargs[0], fargs[1], n, x));
  }

  // Try expanding the product and handling as a sum
  // e.g. n*(-1+n) → -n + n^2
  let expanded = crate::functions::polynomial_ast::expand_expr(&recombined);
  if expr_to_string(&expanded) != expr_to_string(&recombined) {
    return gf_inner(&expanded, n, x);
  }

  Ok(None)
}

/// Collect all multiplicative factors from a Times expression tree
fn collect_times_factors(expr: &Expr) -> Vec<&Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let mut factors = collect_times_factors(left);
      factors.extend(collect_times_factors(right));
      factors
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().collect()
    }
    _ => vec![expr],
  }
}

/// Handle Binomial[expr1, expr2] patterns
fn gf_binomial(
  top: &Expr,
  bottom: &Expr,
  n: &str,
  x: &Expr,
) -> std::option::Option<Expr> {
  // Binomial[n, k] where k is constant: x^k/(-1+x)^(k+1) (with sign adjustment)
  // Canonical Wolfram form uses (-1+x) as base.
  // (1-x)^(k+1) = (-1)^(k+1) * (-1+x)^(k+1), so negate numerator when (k+1) is odd.
  if matches!(top, Expr::Identifier(name) if name == n)
    && !depends_on(bottom, n)
    && let Expr::Integer(k) = bottom
  {
    let power = k + 1;
    let x_pow = pow2(x.clone(), Expr::Integer(*k));
    let num = if power % 2 != 0 {
      times2(Expr::Integer(-1), x_pow)
    } else {
      x_pow
    };
    return Some(div2(
      num,
      pow2(plus2(Expr::Integer(-1), x.clone()), Expr::Integer(power)),
    ));
  }

  // Binomial[2n, n] => 1/Sqrt[1-4x]
  if !depends_on(bottom, n) {
    return None;
  }
  if matches!(bottom, Expr::Identifier(name) if name == n) {
    // Check if top is 2*n
    if let Some((fname, fargs)) = as_func_args(top)
      && fname == "Times"
      && fargs.len() == 2
    {
      let is_2n = (matches!(fargs[0], Expr::Integer(2))
        && matches!(fargs[1], Expr::Identifier(name) if name == n))
        || (matches!(fargs[1], Expr::Integer(2))
          && matches!(fargs[0], Expr::Identifier(name) if name == n));
      if is_2n {
        // 1/Sqrt[1 - 4*x]
        return Some(pow2(
          minus2(Expr::Integer(1), times2(Expr::Integer(4), x.clone())),
          call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
        ));
      }
    }
  }

  None
}

/// Handle Divide in generating function context
fn gf_divide(
  num: &Expr,
  den: &Expr,
  n: &str,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // 1/(n+k) for a positive integer k:
  //   Sum[x^m/(m+k), {m,0,Inf}]
  //     = (-Log[1-x]/x - Sum[x^(m-1)/m, {m,1,k-1}]) / x^(k-1)
  // (k=1 gives the familiar -Log[1-x]/x).
  if matches!(num, Expr::Integer(1)) {
    if let Some((fname, fargs)) = as_func_args(den)
      && fname == "Plus"
      && fargs.len() == 2
    {
      let n_and_k = |a: &Expr, b: &Expr| -> Option<i64> {
        match (a, b) {
          (Expr::Identifier(name), Expr::Integer(k))
            if name == n && *k >= 1 =>
          {
            i64::try_from(*k).ok()
          }
          _ => None,
        }
      };
      if let Some(k) =
        n_and_k(fargs[0], fargs[1]).or_else(|| n_and_k(fargs[1], fargs[0]))
      {
        let xs = expr_to_string(x);
        let km1 = k - 1;
        let src = format!(
          "(-Log[1 - {xs}]/{xs} - Sum[{xs}^(m - 1)/m, {{m, 1, {km1}}}])/{xs}^{km1}"
        );
        if let Ok(parsed) = string_to_expr(&src) {
          return Ok(Some(parsed));
        }
      }
    }

    // 1/Factorial[n] => E^x
    if let Expr::FunctionCall { name, args } = den
      && name == "Factorial"
      && args.len() == 1
      && matches!(&args[0], Expr::Identifier(var) if var == n)
    {
      return Ok(Some(pow2(const_expr("E"), x.clone())));
    }
  }

  // General: numerator / denominator — try to handle as num * den^(-1)
  if !depends_on(num, n) && depends_on(den, n) {
    // 1/Power[base, k] => Power[base, -k] (avoid infinite recursion in gf_inner)
    if matches!(num, Expr::Integer(1))
      && let Some((dname, dargs)) = as_func_args(den)
      && dname == "Power"
      && dargs.len() == 2
      && let Expr::Integer(k) = dargs[1]
      && *k > 0
    {
      return Ok(gf_power(dargs[0], &Expr::Integer(-*k), n, x));
    }

    // const / f(n) — rewrite as const * f(n)^(-1) and try
    let inv_den = pow2(den.clone(), Expr::Integer(-1));
    let product = times2(num.clone(), inv_den);
    // Guard against infinite recursion: `gf_inner` re-extracts a numerator and
    // denominator from `product`, so if that decomposition is the same one we
    // started with (e.g. `1/(2 n + 1)`), recursing would loop forever. Give up
    // and leave the generating function unevaluated instead.
    let (pnum, pden) =
      crate::functions::polynomial_ast::together::extract_num_den(&product);
    if expr_to_string(&pnum) == expr_to_string(num)
      && expr_to_string(&pden) == expr_to_string(den)
    {
      return Ok(None);
    }
    return gf_inner(&product, n, x);
  }

  Ok(None)
}

// ─── ExponentialGeneratingFunction ──────────────────────────────────────

/// ExponentialGeneratingFunction[a_n, n, x] = Sum[a_n * x^n / n!, {n, 0, Infinity}]
fn exponential_generating_function(
  expr: &Expr,
  n_expr: &Expr,
  x_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let n = match n_expr {
    Expr::Identifier(name) => name.as_str(),
    _ => {
      return Ok(call(
        "ExponentialGeneratingFunction",
        vec![expr.clone(), n_expr.clone(), x_expr.clone()],
      ));
    }
  };

  if let Some(result) = egf_inner(expr, n, x_expr)? {
    crate::evaluator::evaluate_expr_to_expr(&result)
  } else if let Some(sum) = crate::functions::symbolic_sums::power_series_sum(
    &div2(
      times2(expr.clone(), pow2(x_expr.clone(), n_expr.clone())),
      call1("Factorial", n_expr.clone()),
    ),
    n,
  ) {
    Ok(sum)
  } else {
    Ok(call(
      "ExponentialGeneratingFunction",
      vec![expr.clone(), n_expr.clone(), x_expr.clone()],
    ))
  }
}

/// Try to compute the polynomial part P(x) such that EGF = E^x * P(x).
/// Returns Some(polynomial) if the expression has this form, None otherwise.
/// This allows combining polynomial parts before multiplying by E^x,
/// producing properly factored output like E^x*(1+x) instead of E^x + E^x*x.
fn egf_poly_part(
  expr: &Expr,
  n: &str,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // Constant (doesn't depend on n) => P(x) = constant
  if !depends_on(expr, n) {
    return Ok(Some(expr.clone()));
  }

  // n => P(x) = x
  if matches!(expr, Expr::Identifier(name) if name == n) {
    return Ok(Some(x.clone()));
  }

  // Handle Minus: a - b => a + (-b)
  if let Expr::BinaryOp {
    op: BinaryOperator::Minus,
    left,
    right,
  } = expr
  {
    let neg_right = times2(Expr::Integer(-1), *right.clone());
    let as_plus = plus2(*left.clone(), neg_right);
    return egf_poly_part(&as_plus, n, x);
  }

  if let Some((fname, fargs)) = as_func_args(expr) {
    match fname {
      "Plus" => {
        // Sum of polynomials
        let terms = egf_collect_plus_terms(expr);
        let mut poly_parts = Vec::new();
        for term in &terms {
          if let Some(p) = egf_poly_part(term, n, x)? {
            poly_parts.push(p);
          } else {
            return Ok(None);
          }
        }
        let sum = if poly_parts.len() == 1 {
          poly_parts.remove(0)
        } else {
          plus(poly_parts)
        };
        return Ok(Some(sum));
      }
      "Times" => {
        // c * f(n) where c doesn't depend on n => P(x) = c * Pf(x)
        let factors = egf_collect_times_factors(expr);
        let mut constants = Vec::new();
        let mut n_dependent = Vec::new();
        for factor in &factors {
          if depends_on(factor, n) {
            n_dependent.push((*factor).clone());
          } else {
            constants.push((*factor).clone());
          }
        }
        if !constants.is_empty() && !n_dependent.is_empty() {
          let rest = if n_dependent.len() == 1 {
            n_dependent.remove(0)
          } else {
            let mut product = n_dependent.remove(0);
            for f in n_dependent {
              product = times2(product, f);
            }
            product
          };
          if let Some(inner_poly) = egf_poly_part(&rest, n, x)? {
            let c = if constants.len() == 1 {
              constants.remove(0)
            } else {
              let mut product = constants.remove(0);
              for ci in constants {
                product = times2(product, ci);
              }
              product
            };
            return Ok(Some(times2(c, inner_poly)));
          }
        }
      }
      "Power" if fargs.len() == 2 => {
        // n^k where k is a non-negative integer => P(x) = factored Stirling polynomial
        if matches!(fargs[0], Expr::Identifier(name) if name == n)
          && let Some(k) = egf_expr_to_nonneg_int(fargs[1])
        {
          return Ok(Some(egf_stirling_polynomial(k, x)));
        }
      }
      _ => {}
    }
  }

  // n^k via BinaryOp::Power
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    right,
  } = expr
    && matches!(left.as_ref(), Expr::Identifier(name) if name == n)
    && let Some(k) = egf_expr_to_nonneg_int(right)
  {
    return Ok(Some(egf_stirling_polynomial(k, x)));
  }

  Ok(None)
}

/// Core EGF pattern matching.
/// Returns Some(result) if a closed form is found, None otherwise.
fn egf_inner(
  expr: &Expr,
  n: &str,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // First try the polynomial approach: EGF = E^x * P(x)
  // This produces properly factored results like E^x*(1+x) instead of E^x + E^x*x
  if let Some(poly) = egf_poly_part(expr, n, x)? {
    return Ok(Some(times2(pow2(const_expr("E"), x.clone()), poly)));
  }

  // Handle Minus: a - b => a + (-b)
  if let Expr::BinaryOp {
    op: BinaryOperator::Minus,
    left,
    right,
  } = expr
  {
    let neg_right = times2(Expr::Integer(-1), *right.clone());
    let as_plus = plus2(*left.clone(), neg_right);
    return egf_inner(&as_plus, n, x);
  }

  // Handle Divide: a / b => a * b^(-1)
  if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left,
    right,
  } = expr
  {
    let as_times =
      times2(*left.clone(), pow2(*right.clone(), Expr::Integer(-1)));
    return egf_inner(&as_times, n, x);
  }

  if let Some((fname, fargs)) = as_func_args(expr) {
    match fname {
      "Plus" => {
        return egf_plus(expr, n, x);
      }
      "Times" => {
        return egf_times(expr, n, x);
      }
      "Power" if fargs.len() == 2 => {
        return Ok(egf_power(fargs[0], fargs[1], n, x));
      }
      "Factorial" if fargs.len() == 1 => {
        // EGF[n!, n, x] = 1/(1-x)
        if matches!(fargs[0], Expr::Identifier(name) if name == n) {
          return Ok(Some(pow2(
            minus2(Expr::Integer(1), x.clone()),
            Expr::Integer(-1),
          )));
        }
      }
      // EGF[Sin[n], n, x] = E^(x*Cos[1]) * Sin[x*Sin[1]]
      // Derived from: Sin[n] = Im[e^(in)], so EGF = Im[e^(x*e^i)]
      //   = Im[e^(x*(cos1 + i*sin1))] = e^(x*cos1) * sin(x*sin1)
      // Wolfram outputs: Sin[x*Sin[1]]*(Cosh[x*Cos[1]] + Sinh[x*Cos[1]])
      // which equals e^(x*Cos[1]) * Sin[x*Sin[1]] since Cosh+Sinh = E^x
      "Sin"
        if fargs.len() == 1
          && matches!(fargs[0], Expr::Identifier(name) if name == n) =>
      {
        // Build: Sin[x*Sin[1]] * (Cosh[x*Cos[1]] + Sinh[x*Cos[1]])
        let cos1 = call1("Cos", Expr::Integer(1));
        let sin1 = call1("Sin", Expr::Integer(1));
        let x_cos1 = times2(x.clone(), cos1);
        let x_sin1 = times2(x.clone(), sin1);
        let sin_part = call1("Sin", x_sin1);
        let cosh_part = call1("Cosh", x_cos1.clone());
        let sinh_part = call1("Sinh", x_cos1);
        let exp_part = plus2(cosh_part, sinh_part);
        return Ok(Some(times2(sin_part, exp_part)));
      }
      // EGF[Cos[n], n, x] = E^(x*Cos[1]) * Cos[x*Sin[1]]
      "Cos"
        if fargs.len() == 1
          && matches!(fargs[0], Expr::Identifier(name) if name == n) =>
      {
        let cos1 = call1("Cos", Expr::Integer(1));
        let sin1 = call1("Sin", Expr::Integer(1));
        let x_cos1 = times2(x.clone(), cos1);
        let x_sin1 = times2(x.clone(), sin1);
        let cos_part = call1("Cos", x_sin1);
        let cosh_part = call1("Cosh", x_cos1.clone());
        let sinh_part = call1("Sinh", x_cos1);
        let exp_part = plus2(cosh_part, sinh_part);
        return Ok(Some(times2(cos_part, exp_part)));
      }
      _ => {}
    }
  }

  Ok(None)
}

/// EGF for Plus: linearity (fallback when poly_part doesn't work)
fn egf_plus(
  expr: &Expr,
  n: &str,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let terms = egf_collect_plus_terms(expr);
  let mut results = Vec::new();
  for term in &terms {
    if let Some(r) = egf_inner(term, n, x)? {
      results.push(r);
    } else {
      return Ok(None);
    }
  }
  let mut sum = results.remove(0);
  for r in results {
    sum = plus2(sum, r);
  }
  Ok(Some(sum))
}

/// EGF for Times: factor out constants, handle c * f(n)
fn egf_times(
  expr: &Expr,
  n: &str,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let factors = egf_collect_times_factors(expr);

  let mut constants = Vec::new();
  let mut n_dependent = Vec::new();
  for factor in &factors {
    if depends_on(factor, n) {
      n_dependent.push((*factor).clone());
    } else {
      constants.push((*factor).clone());
    }
  }

  if !constants.is_empty() && !n_dependent.is_empty() {
    let c = if constants.len() == 1 {
      constants.remove(0)
    } else {
      let mut product = constants.remove(0);
      for ci in constants {
        product = times2(product, ci);
      }
      product
    };
    let rest = if n_dependent.len() == 1 {
      n_dependent.remove(0)
    } else {
      let mut product = n_dependent.remove(0);
      for f in n_dependent {
        product = times2(product, f);
      }
      product
    };
    if let Some(inner) = egf_inner(&rest, n, x)? {
      return Ok(Some(times2(c, inner)));
    }
    return Ok(None);
  }

  Ok(None)
}

/// EGF for Power[base, exp]
fn egf_power(
  base: &Expr,
  exp: &Expr,
  n: &str,
  x: &Expr,
) -> std::option::Option<Expr> {
  // Case: c^n where c doesn't depend on n => e^(c*x)
  if !depends_on(base, n) && matches!(exp, Expr::Identifier(name) if name == n)
  {
    return Some(pow2(const_expr("E"), times2(base.clone(), x.clone())));
  }

  // Case: n^k where k is a non-negative integer
  // EGF[n^k, n, x] = e^x * Sum[S(k,j) * x^j, {j=0..k}]
  if matches!(base, Expr::Identifier(name) if name == n)
    && let Some(k) = egf_expr_to_nonneg_int(exp)
  {
    let poly = egf_stirling_polynomial(k, x);
    return Some(times2(pow2(const_expr("E"), x.clone()), poly));
  }

  None
}

/// Collect all terms from a Plus expression.
fn egf_collect_plus_terms(expr: &Expr) -> Vec<&Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let mut terms = egf_collect_plus_terms(left);
      terms.extend(egf_collect_plus_terms(right));
      terms
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().collect()
    }
    _ => vec![expr],
  }
}

/// Collect all factors from a Times expression.
fn egf_collect_times_factors(expr: &Expr) -> Vec<&Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let mut factors = egf_collect_times_factors(left);
      factors.extend(egf_collect_times_factors(right));
      factors
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().collect()
    }
    _ => vec![expr],
  }
}

/// Extract a non-negative integer from an expression.
fn egf_expr_to_nonneg_int(expr: &Expr) -> Option<usize> {
  match expr {
    Expr::Integer(n) if *n >= 0 => Some(*n as usize),
    _ => None,
  }
}

/// Compute the Stirling polynomial: Sum[S(k,j) * x^j, {j=0..k}]
/// For k >= 1, factors out x: x * (S(k,1) + S(k,2)*x + ... + S(k,k)*x^(k-1))
/// to match Wolfram's canonical form (e.g. E^x*x*(1+x) instead of E^x*(x+x^2)).
fn egf_stirling_polynomial(k: usize, x: &Expr) -> Expr {
  // k=0: S(0,0)=1, polynomial is just 1
  if k == 0 {
    return Expr::Integer(1);
  }

  // For k >= 1, S(k,0) = 0, so all terms have j >= 1.
  // Factor out x: build inner = S(k,1) + S(k,2)*x + ... + S(k,k)*x^(k-1)
  let stirling = egf_stirling_numbers(k);
  let mut inner_terms: Vec<Expr> = Vec::new();
  for j in 1..=k {
    let s = stirling[j];
    if s == 0 {
      continue;
    }
    // shifted power: j-1
    let shifted = j - 1;
    let term = if shifted == 0 {
      Expr::Integer(s as i128)
    } else if shifted == 1 {
      if s == 1 {
        x.clone()
      } else {
        times2(Expr::Integer(s as i128), x.clone())
      }
    } else {
      let x_power = pow2(x.clone(), Expr::Integer(shifted as i128));
      if s == 1 {
        x_power
      } else {
        times2(Expr::Integer(s as i128), x_power)
      }
    };
    inner_terms.push(term);
  }

  if inner_terms.is_empty() {
    return Expr::Integer(0);
  }

  let inner = if inner_terms.len() == 1 {
    inner_terms.remove(0)
  } else {
    plus(inner_terms)
  };

  // x * inner (or just x if inner is 1)
  if matches!(&inner, Expr::Integer(1)) {
    x.clone()
  } else {
    times2(x.clone(), inner)
  }
}

/// Compute Stirling numbers of the second kind S(k, j) for j = 0..k.
fn egf_stirling_numbers(k: usize) -> Vec<u64> {
  let mut row = vec![0u64; k + 1];
  row[0] = 1; // S(0,0) = 1
  let mut next = vec![0u64; k + 1];
  for i in 1..=k {
    next[0] = 0; // S(i,0) = 0
    for j in 1..=i {
      // S(i,j) = S(i-1,j-1) + j*S(i-1,j) (Stirling S2)
      next[j] = row[j - 1] + (j as u64) * row[j];
    }
    (row, next) = (next, row);
  }
  row
}

// ── FourierSinTransform / FourierCosTransform ───────────────────────
// FourierSinTransform[f, t, w] = sqrt(2/pi) * Integrate[f * Sin[w*t], {t, 0, Infinity}]
// FourierCosTransform[f, t, w] = sqrt(2/pi) * Integrate[f * Cos[w*t], {t, 0, Infinity}]

/// Try to compute Fourier sine or cosine transform symbolically.
/// is_sin: true for sine transform, false for cosine transform.
fn fourier_sin_cos_transform_inner(
  expr: &Expr,
  t: &str,
  w: &Expr,
  is_sin: bool,
) -> Option<Expr> {
  // sqrt(2/Pi) prefactor
  let prefactor = make_sqrt(make_times(vec![
    Expr::Integer(2),
    make_power(const_expr("Pi"), Expr::Integer(-1)),
  ]));

  // Handle linearity: c * f(t) where c doesn't depend on t
  if let Some((fname, fargs)) = as_func_args(expr) {
    if fname == "Times" {
      // Flatten nested Times so a Divide-normalized product like
      // Times[Times[c, t], Power[..., -1]] exposes all its factors.
      fn flatten_times_args(args: &[&Expr], out: &mut Vec<Expr>) {
        for a in args {
          if let Some((n, inner)) = as_func_args(a)
            && n == "Times"
          {
            flatten_times_args(&inner, out);
          } else if let Some((n, inner)) = as_func_args(a)
            && n == "Power"
            && inner.len() == 2
            && matches!(inner[1], Expr::Integer(-1))
            && matches!(as_func_args(inner[0]), Some((bn, _)) if bn == "Times")
          {
            // 1/(c*f) — split the fused reciprocal into 1/c * 1/f.
            let Some((_, factors)) = as_func_args(inner[0]) else {
              unreachable!()
            };
            for f in factors {
              out.push(pow(f.clone(), Expr::Integer(-1)));
            }
          } else {
            out.push((*a).clone());
          }
        }
      }
      let mut flat: Vec<Expr> = Vec::new();
      flatten_times_args(&fargs, &mut flat);
      let fargs: Vec<&Expr> = flat.iter().collect();
      let mut coeff_parts = Vec::new();
      let mut t_parts = Vec::new();
      for a in &fargs {
        if depends_on(a, t) {
          t_parts.push((*a).clone());
        } else {
          coeff_parts.push((*a).clone());
        }
      }
      if !coeff_parts.is_empty() && !t_parts.is_empty() {
        let inner = if t_parts.len() == 1 {
          t_parts.into_iter().next().unwrap()
        } else {
          make_times(t_parts)
        };
        if let Some(result) =
          fourier_sin_cos_transform_inner(&inner, t, w, is_sin)
        {
          let mut all = coeff_parts;
          all.push(result);
          return Some(make_times(all));
        }
      }
    } else if fname == "Plus" {
      let mut results = Vec::new();
      for a in &fargs {
        results.push(fourier_sin_cos_transform_inner(a, t, w, is_sin)?);
      }
      return Some(make_plus(results));
    }
  }

  // FST[E^(-a*t), t, w] = sqrt(2/Pi) * w / (a^2 + w^2) (for a > 0)
  // FCT[E^(-a*t), t, w] = sqrt(2/Pi) * a / (a^2 + w^2) (for a > 0)
  if let Some(exp_arg) = is_exp_of(expr) {
    // Check if exp_arg = -a*t (negative linear in t)
    if let Some(neg_coeff) = extract_neg_linear_coeff(exp_arg, t) {
      let a = neg_coeff;
      let a2_plus_w2 = make_plus(vec![
        make_power(a.clone(), Expr::Integer(2)),
        make_power(w.clone(), Expr::Integer(2)),
      ]);
      let result = if is_sin {
        // sqrt(2/Pi) * w / (a^2 + w^2)
        make_times(vec![
          prefactor,
          w.clone(),
          make_power(a2_plus_w2, Expr::Integer(-1)),
        ])
      } else {
        // sqrt(2/Pi) * a / (a^2 + w^2)
        make_times(vec![
          prefactor,
          a,
          make_power(a2_plus_w2, Expr::Integer(-1)),
        ])
      };
      return Some(result);
    }
  }

  // FST[t, t, w] — just the variable itself
  if let Expr::Identifier(name) = expr
    && name == t
    && is_sin
  {
    // FST[t, t, w] = sqrt(2/Pi) * ... not well-defined (diverges)
    return None;
  }

  // FST[1/t, t, w] = Sqrt[Pi/2] Sign[w]
  if is_sin
    && let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Power"
    && fargs.len() == 2
    && matches!(&fargs[0], Expr::Identifier(v) if v == t)
    && matches!(&fargs[1], Expr::Integer(-1))
  {
    return Some(make_times(vec![
      make_sqrt(make_times(vec![
        const_expr("Pi"),
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      ])),
      call1("Sign", w.clone()),
    ]));
  }

  // FST/FCT[1/Sqrt[t], t, w] = 1/Sqrt[w] (for w > 0)
  // The unified result follows from ∫_0^∞ t^(-1/2) sin/cos(w t) dt = sqrt(π/(2w)).
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Power"
    && fargs.len() == 2
    && matches!(&fargs[0], Expr::Identifier(v) if v == t)
    && is_neg_half(fargs[1])
  {
    return Some(make_power(make_sqrt(w.clone()), Expr::Integer(-1)));
  }

  // FST[Cos[c*t]/t, t, w] = (Pi - Pi*Sign[c-w]) / (2*Sqrt[2*Pi]) for c > 0.
  // For numeric Real w, wolframscript materializes the result as
  // `Real + 0.*I` (a complex zero), so reproduce that form here.
  if is_sin && let Some(c) = extract_cos_at_over_t(expr, t) {
    let c_minus_w = make_plus(vec![
      c.clone(),
      make_times(vec![Expr::Integer(-1), w.clone()]),
    ]);
    // c_num: numeric value of c (or None).
    let c_num = crate::functions::math_ast::try_eval_to_f64(&c);
    let w_is_real = matches!(w, Expr::Real(_));
    let w_num = crate::functions::math_ast::try_eval_to_f64(w);
    if w_is_real && let (Some(cv), Some(wv)) = (c_num, w_num) {
      // Numeric Real path → `value + 0.*I`. Compute as Pi/Sqrt[2*Pi] to
      // match wolframscript's exact f64 (1.2533141373155003), not the
      // alternative form Sqrt[Pi/2] which rounds to 1.2533141373155001.
      let pi = std::f64::consts::PI;
      let value = if (cv - wv).abs() < 1e-15 * cv.abs().max(1.0) {
        // c == w boundary: Pi/(2*Sqrt[2*Pi])
        pi / (2.0 * (2.0 * pi).sqrt())
      } else if wv > cv {
        // w > c: Pi/Sqrt[2*Pi]
        pi / (2.0 * pi).sqrt()
      } else {
        0.0
      };
      return Some(make_plus(vec![
        Expr::Real(value),
        make_times(vec![Expr::Real(0.0), id_expr("I")]),
      ]));
    }
    // Integer w branch: produce symbolic value.
    if let Expr::Integer(wi) = w
      && let Some(cv) = c_num
    {
      let wv = *wi as f64;
      if (cv - wv).abs() < 1e-15 * cv.abs().max(1.0) {
        // Pi/(2*Sqrt[2*Pi])
        return Some(make_times(vec![
          const_expr("Pi"),
          make_power(
            make_times(vec![
              Expr::Integer(2),
              make_sqrt(make_times(vec![Expr::Integer(2), const_expr("Pi")])),
            ]),
            Expr::Integer(-1),
          ),
        ]));
      } else if wv > cv {
        // Pi/Sqrt[2*Pi]
        return Some(make_times(vec![
          const_expr("Pi"),
          make_power(
            make_sqrt(make_times(vec![Expr::Integer(2), const_expr("Pi")])),
            Expr::Integer(-1),
          ),
        ]));
      }
      return Some(Expr::Integer(0));
    }
    // Symbolic path: (Pi - Pi*Sign[c-w]) / (2*Sqrt[2*Pi]).
    let sign = call1("Sign", c_minus_w);
    let numer = make_plus(vec![
      const_expr("Pi"),
      make_times(vec![Expr::Integer(-1), const_expr("Pi"), sign]),
    ]);
    let denom = make_times(vec![
      Expr::Integer(2),
      make_sqrt(make_times(vec![Expr::Integer(2), const_expr("Pi")])),
    ]);
    return Some(make_times(vec![
      numer,
      make_power(denom, Expr::Integer(-1)),
    ]));
  }

  // FCT[1/(c + t^2)] = Sqrt[c^(-1)] Sqrt[Pi/2] E^(-w/Sqrt[c^(-1)]) and
  // FST[t/(c + t^2)] = Sqrt[Pi/2] E^(-w/Sqrt[c^(-1)]) — both printed via
  // Sqrt[c^(-1)] like wolframscript (c is the constant term as given, so
  // 1/(a^2 + t^2) shows Sqrt[a^(-2)]).
  {
    // Split an optional leading t factor (the sine case).
    let (has_t_factor, core) = match as_func_args(expr) {
      Some((fname, fargs))
        if fname == "Times"
          && fargs.len() == 2
          && matches!(&fargs[0], Expr::Identifier(v) if v == t) =>
      {
        (true, fargs[1].clone())
      }
      Some((fname, fargs))
        if fname == "Times"
          && fargs.len() == 2
          && matches!(&fargs[1], Expr::Identifier(v) if v == t) =>
      {
        (true, fargs[0].clone())
      }
      _ => (false, expr.clone()),
    };
    if has_t_factor == is_sin
      && let Some((fname, fargs)) = as_func_args(&core)
      && fname == "Power"
      && fargs.len() == 2
      && matches!(&fargs[1], Expr::Integer(-1))
      && let Some((pname, pargs)) = as_func_args(fargs[0])
      && pname == "Plus"
      && pargs.len() == 2
    {
      let (c, tsq) = if depends_on(pargs[0], t) {
        (&pargs[1], &pargs[0])
      } else {
        (&pargs[0], &pargs[1])
      };
      let tsq_ok = matches!(as_func_args(tsq), Some((n, a))
        if n == "Power" && a.len() == 2
          && matches!(&a[0], Expr::Identifier(v) if v == t)
          && matches!(&a[1], Expr::Integer(2)));
      // (A negative constant puts poles on the real line.)
      let negative = crate::functions::math_ast::try_eval_to_f64(c)
        .is_some_and(|v| v <= 0.0);
      if tsq_ok && !negative && !depends_on(c, t) {
        let inv_amp = make_sqrt(make_power((*c).clone(), Expr::Integer(-1)));
        let decay = make_power(
          const_expr("E"),
          make_times(vec![
            Expr::Integer(-1),
            w.clone(),
            make_power(inv_amp.clone(), Expr::Integer(-1)),
          ]),
        );
        let sqrt_pi_half = make_sqrt(make_times(vec![
          const_expr("Pi"),
          call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
        ]));
        let mut factors = vec![sqrt_pi_half, decay];
        if !is_sin {
          factors.insert(0, inv_amp);
        }
        return Some(make_times(factors));
      }
    }
  }

  // FST[t E^(-a t^2)] = w E^(-w^2/(4a)) / (2 Sqrt[2] a^(3/2)).
  if is_sin
    && let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Times"
    && fargs.len() == 2
  {
    let (t_factor, exp_factor) = if matches!(&fargs[0], Expr::Identifier(v) if v == t)
    {
      (Some(&fargs[0]), &fargs[1])
    } else if matches!(&fargs[1], Expr::Identifier(v) if v == t) {
      (Some(&fargs[1]), &fargs[0])
    } else {
      (None, &fargs[0])
    };
    if t_factor.is_some()
      && let Some(exp_arg) = is_exp_of(exp_factor)
      && let Some(a) = extract_neg_quadratic_coeff(exp_arg, t)
    {
      let decay = make_power(
        const_expr("E"),
        make_times(vec![
          Expr::Integer(-1),
          make_power(w.clone(), Expr::Integer(2)),
          make_power(
            make_times(vec![Expr::Integer(4), a.clone()]),
            Expr::Integer(-1),
          ),
        ]),
      );
      let denom = make_times(vec![
        Expr::Integer(2),
        make_sqrt(Expr::Integer(2)),
        make_power(
          a,
          call("Rational", vec![Expr::Integer(3), Expr::Integer(2)]),
        ),
      ]);
      return Some(make_times(vec![
        w.clone(),
        decay,
        make_power(denom, Expr::Integer(-1)),
      ]));
    }
  }

  // FCT[E^(-a*t^2), t, w] = E^(-w^2/(4a)) / Sqrt[2 a]   for a > 0.
  // (FST has no closed form in elementary functions — uses DawsonF.)
  if !is_sin
    && let Some(exp_arg) = is_exp_of(expr)
    && let Some(a) = extract_neg_quadratic_coeff(exp_arg, t)
  {
    let four_a = make_times(vec![Expr::Integer(4), a.clone()]);
    let w_sq = make_power(w.clone(), Expr::Integer(2));
    let neg_w_sq_over_4a = make_times(vec![
      Expr::Integer(-1),
      w_sq,
      make_power(four_a, Expr::Integer(-1)),
    ]);
    let numerator = make_power(const_expr("E"), neg_w_sq_over_4a);
    let two_a = make_times(vec![Expr::Integer(2), a]);
    let denom = make_sqrt(two_a);
    return Some(make_times(vec![
      numerator,
      make_power(denom, Expr::Integer(-1)),
    ]));
  }

  None
}

/// Match the 2-D radial identity FCT[1/Sqrt[t1^2 + t2^2], {t1, t2}, {w1, w2}]
/// → 1/Sqrt[w1^2 + w2^2]. Returns None when the input doesn't fit.
fn fourier_cos_transform_2d_radial(
  expr: &Expr,
  ts: &[Expr],
  ws: &[Expr],
) -> Option<Expr> {
  let t1 = if let Expr::Identifier(n) = &ts[0] {
    n.as_str()
  } else {
    return None;
  };
  let t2 = if let Expr::Identifier(n) = &ts[1] {
    n.as_str()
  } else {
    return None;
  };

  let normalized = normalize_to_func_calls(expr);
  let normalized =
    crate::evaluator::evaluate_expr_to_expr(&normalized).unwrap_or(normalized);

  // Expect Power[Plus[t1^2, t2^2], -1/2].
  let (pname, pargs) =
    as_func_args(&normalized).filter(|(n, _)| *n == "Power")?;
  if !is_neg_half(pargs[1]) {
    return None;
  }
  let _ = pname;
  let (sname, sargs) = as_func_args(pargs[0]).filter(|(n, _)| *n == "Plus")?;
  if sargs.len() != 2 {
    return None;
  }
  let is_var_sq = |e: &Expr, v: &str| -> bool {
    if let Some((n, a)) = as_func_args(e)
      && n == "Power"
      && a.len() == 2
      && matches!(a[0], Expr::Identifier(s) if s == v)
      && matches!(a[1], Expr::Integer(2))
    {
      return true;
    }
    false
  };
  let saw_t1 = is_var_sq(sargs[0], t1) && is_var_sq(sargs[1], t2);
  let saw_t2 = is_var_sq(sargs[0], t2) && is_var_sq(sargs[1], t1);
  if !(saw_t1 || saw_t2) {
    return None;
  }
  let _ = sname;

  let w_sum = make_plus(vec![
    make_power(ws[0].clone(), Expr::Integer(2)),
    make_power(ws[1].clone(), Expr::Integer(2)),
  ]);
  Some(make_power(make_sqrt(w_sum), Expr::Integer(-1)))
}

/// True if `e` represents the rational -1/2.
fn is_neg_half(e: &Expr) -> bool {
  if let Expr::FunctionCall { name, args } = e
    && name == "Rational"
    && args.len() == 2
    && matches!(&args[0], Expr::Integer(-1))
    && matches!(&args[1], Expr::Integer(2))
  {
    return true;
  }
  false
}

/// If `expr = -a * t^2` for some `a` independent of `t`, return `a`.
/// Accepts `Times[-1, Power[t, 2]]` (a=1) and `Times[c, Power[t, 2]]` for
/// negative numeric `c` (a = -c).
fn extract_neg_quadratic_coeff(expr: &Expr, t: &str) -> Option<Expr> {
  let (_, fargs) = as_func_args(expr).filter(|(n, _)| *n == "Times")?;

  let mut has_neg = false;
  let mut numeric_factor: Option<i128> = None;
  let mut has_t_sq = false;
  let mut other: Vec<Expr> = Vec::new();
  for a in fargs {
    if let Some((pname, pargs)) = as_func_args(a)
      && pname == "Power"
      && pargs.len() == 2
      && matches!(&pargs[0], Expr::Identifier(v) if v == t)
      && matches!(&pargs[1], Expr::Integer(2))
    {
      has_t_sq = true;
      continue;
    }
    match a {
      Expr::Integer(-1) => has_neg = true,
      Expr::Integer(n) if *n < 0 => {
        has_neg = true;
        numeric_factor = Some(numeric_factor.unwrap_or(1) * (-*n));
      }
      Expr::Integer(n) if *n > 0 => {
        numeric_factor = Some(numeric_factor.unwrap_or(1) * *n);
      }
      _ if !depends_on(a, t) => other.push(a.clone()),
      _ => return None,
    }
  }
  if !has_t_sq || !has_neg {
    return None;
  }
  // Reassemble the absolute value of the coefficient.
  let mut parts: Vec<Expr> = Vec::new();
  if let Some(n) = numeric_factor
    && n != 1
  {
    parts.push(Expr::Integer(n));
  }
  parts.extend(other);
  Some(match parts.len() {
    0 => Expr::Integer(1),
    1 => parts.into_iter().next().unwrap(),
    _ => make_times(parts),
  })
}

/// Check if expr is E^(something) or Exp[something], return the exponent.
fn is_exp_of(expr: &Expr) -> Option<&Expr> {
  if let Some((fname, fargs)) = as_func_args(expr) {
    if fname == "Exp" && fargs.len() == 1 {
      return Some(fargs[0]);
    }
    if fname == "Power"
      && fargs.len() == 2
      && matches!(&fargs[0], Expr::Identifier(e) | Expr::Constant(e) if e == "E")
    {
      return Some(fargs[1]);
    }
  }
  None
}

/// Try to invert a pure-function body `Function[body]`. Returns the inverted
/// `Function[new_body]` or None if the body isn't algebraically invertible.
///
/// Strategy: substitute `Slot[1]` with a fresh variable `x`, solve
/// `body == y` for `x`, then rewrite the solution rhs by replacing `y` with
/// `Slot[1]` and wrap the result in `Function[…]`.
fn report_multivalued_inverse() {
  crate::emit_message(
    "InverseFunction::ifun: Inverse functions are being used. Values may be \
     lost for multivalued inverses.",
  );
}

fn invert_pure_function(body: &Expr) -> Option<Expr> {
  // Substitute Slot[1] in the body with a sentinel identifier `$inv_x$`.
  let x_name = "$inv_x$";
  let y_name = "$inv_y$";
  let x_expr = id_expr(x_name);
  let y_expr = id_expr(y_name);
  let body_x =
    crate::syntax::substitute_slots(body, std::slice::from_ref(&x_expr));

  // Build `Equal[body_x, y]` and solve for x.
  // The body is evaluated first so that symbols with values (e.g. a
  // parameter set outside the function) take part as their values.
  let body_x = crate::evaluator::evaluate_expr_to_expr(&body_x).ok()?;
  let eq = call("Equal", vec![body_x, y_expr.clone()]);
  let solve_result = crate::quietly(|| {
    crate::functions::polynomial_ast::solve_ast(&[eq, x_expr.clone()])
  })
  .ok()?;

  // Expect `{{x -> rhs}}` or `{{x -> rhs1}, ...}`. Take the first rule's rhs.
  let Expr::List(solutions) = &solve_result else {
    return None;
  };
  if solutions.is_empty() {
    return None;
  }
  let Expr::List(first) = &solutions[0] else {
    return None;
  };
  if first.is_empty() {
    return None;
  }
  // Rule form: x -> rhs, encoded as `Rule` or `Expr::Rule`.
  let rhs = extract_rule_rhs(&first[0], x_name)?;
  // The principal branch of a periodic function.
  let rhs = match &rhs {
    Expr::FunctionCall { name, args }
      if name == "ConditionalExpression" && args.len() == 2 =>
    {
      crate::evaluator::evaluate_expr_to_expr(
        &crate::functions::calculus_ast::replace_subexpr_simple(
          &args[0],
          &call1("C", Expr::Integer(1)),
          &Expr::Integer(0),
        ),
      )
      .ok()?
    }
    _ => rhs.clone(),
  };

  // Substitute the sentinel y with Slot[1].
  let rhs_slot = substitute_identifier(&rhs, y_name, &Expr::Slot(1));
  // If the rhs still references the original x sentinel, give up — the
  // equation didn't truly solve in closed form.
  if contains_identifier(&rhs_slot, x_name) {
    return None;
  }
  // The slot takes its place among the other symbols, and a number common
  // to a linear inverse stands in front.
  let rhs_slot = crate::evaluator::evaluate_expr_to_expr(&rhs_slot).ok()?;
  let rhs_slot = match &rhs_slot {
    Expr::FunctionCall { name, .. } if name == "Plus" => {
      crate::functions::polynomial_ast::factor_terms_ast(std::slice::from_ref(
        &rhs_slot,
      ))
      .unwrap_or(rhs_slot)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    } => crate::functions::polynomial_ast::factor_terms_ast(
      std::slice::from_ref(&rhs_slot),
    )
    .unwrap_or(rhs_slot),
    _ => rhs_slot,
  };
  Some(Expr::Function {
    body: Box::new(rhs_slot),
  })
}

fn extract_rule_rhs(e: &Expr, x_name: &str) -> Option<Expr> {
  if let Expr::Rule {
    pattern,
    replacement,
  } = e
    && matches!(pattern.as_ref(), Expr::Identifier(s) if s == x_name)
  {
    return Some((**replacement).clone());
  }
  if let Expr::RuleDelayed {
    pattern,
    replacement,
  } = e
    && matches!(pattern.as_ref(), Expr::Identifier(s) if s == x_name)
  {
    return Some((**replacement).clone());
  }
  if let Expr::FunctionCall { name, args } = e
    && (name == "Rule" || name == "RuleDelayed")
    && args.len() == 2
    && matches!(&args[0], Expr::Identifier(s) if s == x_name)
  {
    return Some(args[1].clone());
  }
  None
}

fn substitute_identifier(expr: &Expr, name: &str, replacement: &Expr) -> Expr {
  match expr {
    Expr::Identifier(s) if s == name => replacement.clone(),
    Expr::FunctionCall { name: fname, args } => Expr::FunctionCall {
      name: fname.clone(),
      args: args
        .iter()
        .map(|a| substitute_identifier(a, name, replacement))
        .collect::<Vec<_>>()
        .into(),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| substitute_identifier(a, name, replacement))
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_identifier(left, name, replacement),
      substitute_identifier(right, name, replacement),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_identifier(operand, name, replacement)),
    },
    other => other.clone(),
  }
}

fn contains_identifier(expr: &Expr, name: &str) -> bool {
  match expr {
    Expr::Identifier(s) => s == name,
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| contains_identifier(a, name))
    }
    Expr::List(items) => items.iter().any(|a| contains_identifier(a, name)),
    Expr::BinaryOp { left, right, .. } => {
      contains_identifier(left, name) || contains_identifier(right, name)
    }
    Expr::UnaryOp { operand, .. } => contains_identifier(operand, name),
    _ => false,
  }
}

/// If expr = -a * t where a doesn't depend on t, return a.
/// Recognize `Cos[c*t] / t` (any equivalent form) and return `c`. Returns
/// `Some(Integer(1))` for the bare `Cos[t]/t` case. `c` must be constant
/// in `t`.
fn extract_cos_at_over_t(expr: &Expr, t: &str) -> Option<Expr> {
  let (name, args) = as_func_args(expr)?;
  if name != "Times" {
    return None;
  }
  // Find a Cos[...] factor whose argument is c*t or t, and a Power[t, -1]
  // factor. Everything else must be constant in t.
  let mut cos_arg: Option<&Expr> = None;
  let mut has_inv_t = false;
  let mut other: Vec<Expr> = Vec::new();
  for a in args {
    if let Some((fname, fargs)) = as_func_args(a)
      && fname == "Cos"
      && fargs.len() == 1
      && depends_on(fargs[0], t)
    {
      if cos_arg.is_some() {
        return None;
      }
      cos_arg = Some(fargs[0]);
      continue;
    }
    if let Some((fname, fargs)) = as_func_args(a)
      && fname == "Power"
      && fargs.len() == 2
      && matches!(fargs[0], Expr::Identifier(v) if v == t)
      && matches!(fargs[1], Expr::Integer(-1))
    {
      has_inv_t = true;
      continue;
    }
    if depends_on(a, t) {
      return None;
    }
    other.push(a.clone());
  }
  let arg = cos_arg?;
  if !has_inv_t {
    return None;
  }
  let c = extract_linear_coeff(arg, t)?;
  if !other.is_empty() {
    // Multiply c by the other constant factors.
    let mut all = vec![c];
    all.extend(other);
    return Some(make_times(all));
  }
  Some(c)
}

fn extract_neg_linear_coeff(expr: &Expr, t: &str) -> Option<Expr> {
  if let Some((fname, fargs)) = as_func_args(expr)
    && fname == "Times"
  {
    let mut has_t = false;
    let mut has_neg = false;
    let mut coeffs = Vec::new();
    for a in fargs {
      if let Expr::Identifier(v) = a
        && v == t
      {
        has_t = true;
        continue;
      }
      if matches!(a, Expr::Integer(-1)) {
        has_neg = true;
        continue;
      }
      if depends_on(a, t) {
        return None;
      }
      coeffs.push(a.clone());
    }
    if has_t && has_neg {
      return Some(if coeffs.is_empty() {
        Expr::Integer(1)
      } else if coeffs.len() == 1 {
        coeffs.into_iter().next().unwrap()
      } else {
        make_times(coeffs)
      });
    }
  }
  // Check if it's -t directly: BinaryOp Times(-1, t)
  if let Expr::BinaryOp {
    op: BinaryOperator::Times,
    left,
    right,
  } = expr
    && matches!(left.as_ref(), Expr::Integer(-1))
    && matches!(right.as_ref(), Expr::Identifier(v) if v == t)
  {
    return Some(Expr::Integer(1));
  }
  None
}

/// `ParametricNDSolve[eqns, y, {x, x0, x1}, {p1, ...}]` yields
/// `{y -> ParametricFunction[Function[{p1, ...}, y /. First[NDSolve[…]]]]}`,
/// and `ParametricNDSolveValue[eqns, expr, dom, {p1, ...}]` yields
/// `ParametricFunction[Function[{p1, ...}, NDSolveValue[…]]]`: the parameters are
/// substituted when the function is applied, so the solve itself is always
/// delegated to the canonical `NDSolve` / `NDSolveValue`.
fn parametric_ndsolve(name: &str, args: &[Expr]) -> Option<Expr> {
  let n_pos = args
    .iter()
    .take_while(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .count();
  if n_pos != 4 {
    return None;
  }
  let params: Vec<String> = match &args[3] {
    Expr::List(items) => items
      .iter()
      .map(|p| match p {
        Expr::Identifier(n) => Some(n.clone()),
        _ => None,
      })
      .collect::<Option<Vec<_>>>()?,
    Expr::Identifier(n) => vec![n.clone()],
    _ => return None,
  };
  let callx = |head: &str, dep: &Expr| {
    call(head, {
      let mut a = vec![args[0].clone(), dep.clone(), args[2].clone()];
      a.extend(args[4..].iter().cloned());
      a
    })
  };
  let function = |body: Expr| {
    call1(
      "ParametricFunction",
      Expr::NamedFunction {
        params: params.clone(),
        body: Box::new(body),
        bracketed: true,
      },
    )
  };
  if name == "ParametricNDSolveValue" {
    return Some(function(callx("NDSolveValue", &args[1])));
  }
  let deps: Vec<Expr> = match &args[1] {
    Expr::Identifier(_) => vec![args[1].clone()],
    Expr::List(items)
      if items.iter().all(|d| matches!(d, Expr::Identifier(_))) =>
    {
      items.to_vec()
    }
    _ => return None,
  };
  let rules: Vec<Expr> = deps
    .iter()
    .map(|dep| {
      rule_expr(
        dep.clone(),
        function(call(
          "ReplaceAll",
          vec![dep.clone(), call1("First", callx("NDSolve", &args[1]))],
        )),
      )
    })
    .collect();
  Some(Expr::List(rules.into()))
}

/// The body of `name`'s definition, in terms of `#`, when it has exactly
/// one: `f[x_] := 3/8 - x/2` gives `3/8 - #/2`.
fn single_argument_definition(name: &str) -> Option<Expr> {
  // Only the one unrestricted rule `f[x_] := body` counts: values for
  // specific arguments (`h[0] = 1`) and rules for restricted patterns
  // (`k[x_Integer] := …`) are passed over, as in wolframscript, where
  // `h[0] = 1; h[x_] := 2 x; InverseFunction[h]` is `#1/2 &`.
  let defs = crate::FUNC_DEFS.with(|m| m.borrow().get(name).cloned())?;
  let mut general = defs
    .iter()
    .map(crate::evaluator::stored_rule::StoredRule::parts)
    .filter(|(params, conditions, defaults, heads, blank_types, _)| {
      params.len() == 1
        && conditions.iter().all(Option::is_none)
        && defaults.iter().all(Option::is_none)
        && heads.iter().all(Option::is_none)
        && blank_types.first() == Some(&1)
    });
  let (params, _, _, _, _, body) = general.next()?;
  if general.next().is_some() {
    return None;
  }
  Some(crate::syntax::substitute_variable(
    body,
    &params[0],
    &Expr::Slot(1),
  ))
}

/// The unknown functions of a differential equation (or list of them) and
/// their independent variables, as the second and third arguments of the
/// three-argument `DSolve`: `y[x]` and `x` for one function of one variable,
/// `{y[x], z[x]}` and `x` for a system, `u[x, t]` and `{x, t}` for a PDE.
/// `None` when no derivative `f'[v]` of an unknown function appears, or the
/// functions do not share their variables.
fn dsolve_unknowns(
  eqns: &Expr,
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  let rule = crate::syntax::string_to_expr(
    "Derivative[__][f_Symbol][v__Symbol] :> {f, {v}}",
  )?;
  let found = crate::evaluator::evaluate_function_call_ast(
    "Cases",
    &[eqns.clone(), rule, id_expr("Infinity")],
  )?;
  let found =
    crate::evaluator::evaluate_function_call_ast("DeleteDuplicates", &[found])?;
  let Expr::List(pairs) = &found else {
    return Ok(None);
  };
  let mut funcs: Vec<Expr> = Vec::new();
  let mut vars: Option<Vec<Expr>> = None;
  for pair in pairs {
    let Expr::List(fv) = pair else {
      return Ok(None);
    };
    let (Some(Expr::Identifier(f)), Some(Expr::List(v))) =
      (fv.first(), fv.get(1))
    else {
      return Ok(None);
    };
    let key = |vs: &[Expr]| vs.iter().map(expr_to_string).collect::<Vec<_>>();
    match &vars {
      Some(existing) if key(existing) != key(v) => return Ok(None),
      _ => vars = Some(v.to_vec()),
    }
    let applied = call(f, v.to_vec());
    let shown = expr_to_string(&applied);
    if !funcs.iter().any(|g| expr_to_string(g) == shown) {
      funcs.push(applied);
    }
  }
  let Some(vars) = vars else {
    return Ok(None);
  };
  let funcs = if funcs.len() == 1 {
    funcs.remove(0)
  } else {
    Expr::List(funcs.into())
  };
  let vars = if vars.len() == 1 {
    vars[0].clone()
  } else {
    Expr::List(vars.into())
  };
  Ok(Some((funcs, vars)))
}

/// `k Log[x - c]` for a machine number `k`, whatever the sign of the
/// denominator, and `k p` for a polynomial `p` worked out where the integrand
/// has fractions.
fn inexact_single_term(
  integrand: &Expr,
  factors: &[Expr],
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::math_ast::try_eval_to_f64;
  let (front, body) = match factors {
    [body] => (Expr::Integer(1), body),
    [front, body] if try_eval_to_f64(front).is_some() => (front.clone(), body),
    _ => return Ok(None),
  };
  if let Expr::FunctionCall { name, args } = body
    && name == "Log"
    && let [line] = args.as_slice()
    && let Some((slope, offset)) =
      crate::functions::symbolic_sums::linear(line, var)
    && let (Some(m), Some(c)) =
      (try_eval_to_f64(&slope), try_eval_to_f64(&offset))
    && matches!(offset, Expr::Integer(_) | Expr::Real(_))
    && c != 0.0
    && (m.abs() == 1.0 && c != m || matches!(slope, Expr::Real(_)))
  {
    let (slope, offset) = if m.abs() == 1.0 {
      (Expr::Integer(1), c * m)
    } else {
      (Expr::Real(m), c)
    };
    let front = match front {
      Expr::Integer(-1) => Expr::Real(-1.0),
      other => other,
    };
    let log = call1(
      "Log",
      plus2(Expr::Real(offset), times2(slope, id_expr(var))),
    );
    // (`1.` in front would stay.)
    let integral = if try_eval_to_f64(&front) == Some(1.0) {
      log
    } else {
      times2(front, log)
    };
    return crate::evaluator::evaluate_expr_to_expr(&integral).map(Some);
  }
  if matches!(front, Expr::Real(_))
    && crate::functions::polynomial_ast::is_polynomial(integrand, var)
    && crate::functions::polynomial_ast::collect_multiplicative_factors(
      integrand,
    )
    .iter()
    .flat_map(crate::functions::polynomial_ast::collect_additive_terms)
    .any(|term| {
      crate::functions::polynomial_ast::collect_multiplicative_factors(&term)
        .iter()
        .any(|f| matches!(f, Expr::FunctionCall { name, .. } if name == "Rational"))
    })
  {
    return crate::evaluator::evaluate_function_call_ast(
      "Expand",
      &[times(factors.to_vec())],
    )
    .map(Some);
  }
  Ok(None)
}

/// What [`inexact_reciprocal_quadratic`] makes of an integrand.
enum ReciprocalQuadratic {
  Integral(Expr),
  /// The exact integral is the one to give.
  StaysExact,
  Other,
}

/// The integral of `c/(x^2 + b x - a)` or `c/(a - b x - x^2)` with machine
/// numbers, `a > 0`: `c (h Log[p - 1. x] - h Log[n + 1. x])` with the roots
/// `p` and `-n`.
fn inexact_reciprocal_quadratic(
  integrand: &Expr,
  var: &str,
) -> Result<ReciprocalQuadratic, InterpreterError> {
  use crate::functions::math_ast::{expr_to_rational, try_eval_to_f64};
  let other = Ok(ReciprocalQuadratic::Other);
  let (num, den) =
    crate::functions::polynomial_ast::together::extract_num_den(integrand);
  if try_eval_to_f64(&num).is_none()
    || !crate::functions::polynomial_ast::is_polynomial(&den, var)
  {
    return other;
  }
  let list = crate::evaluator::evaluate_function_call_ast(
    "CoefficientList",
    &[den.clone(), id_expr(var)],
  )?;
  let Expr::List(coefficients) = &list else {
    return other;
  };
  let [free, middle, lead] = &coefficients[..] else {
    return other;
  };
  let (Some(q0), Some(q1), Some(q2)) = (
    try_eval_to_f64(free),
    try_eval_to_f64(middle),
    try_eval_to_f64(lead),
  ) else {
    return other;
  };
  if q2.abs() != 1.0 || q0 * q2 >= 0.0 {
    return other;
  }
  let (b, a) = (q1 * q2, -q0 * q2);
  let root = (b * b + 4.0 * a).sqrt();
  // A sum with rational roots is taken apart exactly.
  let sum =
    crate::functions::polynomial_ast::collect_additive_terms(&den).len() > 1;
  if sum
    && b != 0.0
    && [free, middle, lead]
      .iter()
      .all(|c| expr_to_rational(c).is_some())
    && root.fract() == 0.0
  {
    return Ok(ReciprocalQuadratic::StaysExact);
  }
  // (Without a middle term the roots are one number.)
  let (p, n) = if b == 0.0 {
    (a.sqrt(), a.sqrt())
  } else {
    let p = (root - b) / 2.0;
    (p, a / p)
  };
  let x = id_expr(var);
  let height = 1.0 / (p + n);
  let falling = call1(
    "Log",
    plus2(Expr::Real(p), times2(Expr::Real(-1.0), x.clone())),
  );
  let rising = call1("Log", plus2(Expr::Real(n), x));
  let logarithms = with_machine_ones(
    &plus2(
      times2(Expr::Real(height), falling),
      times2(Expr::Real(-height), rising),
    ),
    var,
  );
  let front = crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[num, lead.clone()],
  )?;
  Ok(ReciprocalQuadratic::Integral(
    if matches!(front, Expr::Integer(1)) {
      crate::evaluator::evaluate_expr_to_expr(&logarithms)?
    } else {
      let front = if matches!(front, Expr::Integer(-1)) {
        Expr::Real(-1.0)
      } else {
        front
      };
      crate::evaluator::evaluate_expr_to_expr(&times2(front, logarithms))?
    },
  ))
}

/// `e` with the ones that machine arithmetic leaves: `Log[2. + 1. x]` and
/// `1. Log[2. - 1. x]`, but `Log[1. + x]`.
fn with_machine_ones(e: &Expr, var: &str) -> Expr {
  // The offset and slope of a logarithm that does not start with a 1.
  let line = |e: &Expr| match e {
    Expr::FunctionCall { name, args } if name == "Log" => {
      let (slope, offset) =
        crate::functions::symbolic_sums::linear(args.first()?, var)?;
      crate::functions::math_ast::try_eval_to_f64(&offset)
        .is_some_and(|c| c != 0.0 && c != 1.0)
        .then_some((slope, offset))
    }
    _ => None,
  };
  if matches!(e, Expr::FunctionCall { name, .. } if name == "Log") {
    return match line(e) {
      Some((slope, offset))
        if crate::functions::math_ast::try_eval_to_f64(&slope) == Some(1.0) =>
      {
        call1("Log", plus2(offset, times2(Expr::Real(1.0), id_expr(var))))
      }
      _ => e.clone(),
    };
  }
  let terms = crate::functions::polynomial_ast::collect_additive_terms(e);
  if terms.len() > 1 {
    return plus(
      terms
        .iter()
        .map(|term| {
          let written = with_machine_ones(term, var);
          if matches!(term, Expr::Identifier(_)) || line(term).is_some() {
            times2(Expr::Real(1.0), written)
          } else {
            written
          }
        })
        .collect(),
    );
  }
  crate::syntax::map_children(e, &|child| {
    if matches!(child, Expr::Identifier(_)) {
      child.clone()
    } else {
      with_machine_ones(child, var)
    }
  })
}

/// The indefinite integral of a rational function with machine numbers. Where
/// a sum of logarithms has one of `c - x`, `c > 0`, all its numbers are
/// machine numbers: `1.5 (0.5 Log[1. - 1. x] - 0.5 Log[1. + x])`.
fn inexact_logarithms(
  args: &[Expr],
  value: Expr,
) -> Result<Expr, InterpreterError> {
  let [integrand, Expr::Identifier(var)] = args else {
    return Ok(value);
  };
  if !crate::syntax::contains_inexact(integrand) {
    return Ok(value);
  }
  match inexact_reciprocal_quadratic(integrand, var)? {
    ReciprocalQuadratic::Integral(integral) => return Ok(integral),
    ReciprocalQuadratic::StaysExact => return Ok(value),
    ReciprocalQuadratic::Other => {}
  }
  let falls = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args } if name == "Log"
    && matches!(args.as_slice(), [line]
      if crate::functions::symbolic_sums::linear(line, var)
        .is_some_and(|(slope, offset)| {
          let number = crate::functions::math_ast::try_eval_to_f64;
          number(&slope).is_some_and(|s| s < 0.0)
            && number(&offset).is_some_and(|c| c > 0.0)
        })))
  };
  let mut factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&value);
  if let Some(integral) = inexact_single_term(integrand, &factors, var)? {
    return Ok(integral);
  }
  let mut changed = false;
  for factor in &mut factors {
    let terms =
      crate::functions::polynomial_ast::collect_additive_terms(factor);
    let logarithmic = terms.len() > 1
      && terms.iter().any(|term| {
        crate::functions::polynomial_ast::collect_multiplicative_factors(term)
          .iter()
          .any(falls)
      });
    if !logarithmic {
      continue;
    }
    let numbers = crate::evaluator::evaluate_function_call_ast(
      "N",
      std::slice::from_ref(factor),
    )?;
    *factor = with_machine_ones(&numbers, var);
    changed = true;
  }
  if !changed {
    return Ok(value);
  }
  crate::evaluator::evaluate_expr_to_expr(&times(factors))
}

/// A machine zero among the terms of an integral is no constant to keep.
fn without_zero_constant(integral: Expr) -> Expr {
  let zero = |e: &Expr| matches!(e, Expr::Real(x) if *x == 0.0);
  match &integral {
    Expr::FunctionCall { name, args }
      if name == "Plus" && args.len() > 1 && args.iter().any(zero) =>
    {
      let mut rest: Vec<Expr> =
        args.iter().filter(|t| !zero(t)).cloned().collect();
      if rest.len() == 1 {
        rest.remove(0)
      } else {
        call("Plus", rest)
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } if zero(left) => right.as_ref().clone(),
    _ => integral,
  }
}

/// An indefinite integral that stays, with the constant factors of its
/// integrand in front: `Integrate[a f[x]/10, x]` is
/// `(a Integrate[f[x], x])/10`.
fn without_constant_factors(integral: Expr) -> Result<Expr, InterpreterError> {
  let Expr::FunctionCall { name, args } = &integral else {
    return Ok(integral);
  };
  let [integrand, Expr::Identifier(var)] = &args[..] else {
    return Ok(integral);
  };
  if name != "Integrate" {
    return Ok(integral);
  }
  let (constants, rest): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::together::flatten_times_args(
      std::slice::from_ref(integrand),
    )
    .into_iter()
    .partition(|f| crate::functions::calculus_ast::is_constant_wrt(f, var));
  if constants.is_empty() || rest.is_empty() {
    return Ok(integral);
  }
  let rest = crate::evaluator::evaluate_expr_to_expr(&times(rest))?;
  let mut factors = constants;
  factors.push(unevaluated("Integrate", &[rest, args[1].clone()]));
  crate::evaluator::evaluate_function_call_ast("Times", &factors)
}

/// Whether `part` is `e` or occurs in it.
fn contains_subexpression(e: &Expr, part: &Expr) -> bool {
  crate::evaluator::expr_equal(e, part)
    || crate::syntax::expr_children(e)
      .iter()
      .any(|child| contains_subexpression(child, part))
}

/// The inverse transform of `c/(s (a s^2 + b))`: the wave `c (1 - Cos[w t])/b`
/// with `w^2 = b/a`, a square of a sine where that is rational.
fn inverse_laplace_raised_wave(
  expr: &Expr,
  s: &str,
  t: &str,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::polynomial_ast as poly;
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let (constant, denominator) = poly::together::extract_num_den(expr);
  if depends_on(&constant, s) || crate::syntax::contains_inexact(expr) {
    return Ok(None);
  }
  let Expr::List(ref coefficients) = eval(&call(
    "CoefficientList",
    vec![call1("Expand", denominator), id_expr(s)],
  ))?
  else {
    return Ok(None);
  };
  let [Expr::Integer(0), low, Expr::Integer(0), high] = &coefficients[..]
  else {
    return Ok(None);
  };
  if depends_on(low, s) || depends_on(high, s) {
    return Ok(None);
  }
  let square = eval(&div2(low.clone(), high.clone()))?;
  let positive = crate::functions::math_ast::try_eval_to_f64(&square)
    .is_some_and(|w| w > 0.0);
  if positive && crate::functions::math_ast::expr_to_rational(&square).is_some()
  {
    let half_turn = eval(&times(vec![
      call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      call1("Sqrt", square),
      id_expr(t),
    ]))?;
    let squared = eval(&times(vec![
      Expr::Integer(2),
      constant.clone(),
      pow2(low.clone(), Expr::Integer(-1)),
      pow2(call1("Sin", half_turn.clone()), Expr::Integer(2)),
    ]))?;
    let turn = times2(Expr::Integer(2), half_turn);
    let plain = eval(&times(vec![
      constant,
      pow2(low.clone(), Expr::Integer(-1)),
      minus2(Expr::Integer(1), call1("Cos", turn)),
    ]))?;
    let count = poly::simplify::wl_simplify_count;
    return Ok(Some(if count(&plain) < count(&squared) {
      plain
    } else {
      squared
    }));
  }
  let frequency = if positive {
    eval(&call1("Sqrt", square))?
  } else if let Some((base, Expr::Integer(2))) =
    crate::functions::symbolic_sums::as_power(&square)
    && matches!(base, Expr::Identifier(_))
  {
    base
  } else {
    return Ok(None);
  };
  let wave = call1("Cos", times2(frequency, id_expr(t)));
  eval(&times(vec![
    constant,
    pow2(low.clone(), Expr::Integer(-1)),
    minus2(Expr::Integer(1), wave),
  ]))
  .map(Some)
}
