use super::utilities::expr_to_f64;
#[allow(unused_imports)]
use super::utilities::*;
use super::*;
use crate::functions::math_ast::gcd_i128;

/// The number of steps from which `AnglePath` computes a numeric path in
/// machine numbers.
const ANGLE_PATH_MACHINE_LENGTH: usize = 100;

/// AnglePath[{θ1, θ2, ...}] - path with unit steps and cumulative turning angles.
/// AnglePath[{{r1, θ1}, {r2, θ2}, ...}] - path with specified step lengths.
pub fn angle_path_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // The count is checked by the arity table; the three-argument form is
  // not supported yet.
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated("AnglePath", args));
  }
  let invalid_steps = |steps: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "AnglePath::steps: Invalid steps specification ",
      steps,
      ".",
    ));
    Ok(unevaluated("AnglePath", args))
  };

  // AnglePath[{{x0, y0}, θ0}, steps] form: consume initial position and
  // starting angle from the first argument, then treat the second argument
  // as the step list.
  let (start_pos, start_angle, items_vec): (
    Option<Expr>,
    Option<Expr>,
    Vec<Expr>,
  ) = if args.len() == 2 {
    // The steps are checked before the initialization.
    if !matches!(&args[1], Expr::List(_)) {
      return invalid_steps(&args[1]);
    }
    let Some((pos, theta)) = parse_initial_spec(&args[0]) else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "AnglePath::init: Invalid angle path initialization ",
        &args[0],
        ".",
      ));
      return Ok(unevaluated("AnglePath", args));
    };
    let step_items = match &args[1] {
      Expr::List(items) => items.clone(),
      other => return invalid_steps(other),
    };
    (Some(pos), Some(theta), step_items.to_vec())
  } else {
    let step_items = match &args[0] {
      Expr::List(items) => items.clone(),
      other => return invalid_steps(other),
    };
    (None, None, step_items.to_vec())
  };
  let items = &items_vec;

  // Start at origin
  let mut x = 0.0_f64;
  let mut y = 0.0_f64;
  let mut angle = 0.0_f64;
  let mut points: Vec<Expr> = Vec::with_capacity(items.len() + 1);

  // Check if all items are numeric (pure angles) or {step, angle} pairs
  let is_pair_form = items
    .first()
    .is_some_and(|item| matches!(item, Expr::List(_)));
  // Steps are all angles or all `{step, angle}` pairs, never a mix.
  if items.iter().any(|item| match item {
    Expr::List(pair) => !is_pair_form || pair.len() != 2,
    _ => is_pair_form,
  }) {
    let spec = if args.len() == 2 { &args[1] } else { &args[0] };
    return invalid_steps(spec);
  }

  // Use numeric mode only when every input converts to a float AND at least
  // one input is an explicit Real. Integer-only inputs stay symbolic so
  // Cos/Sin are preserved, and any non-numeric input (e.g. `{a, b}`) stays
  // symbolic so the output can still be produced.
  let any_real = if is_pair_form {
    items.iter().any(|item| {
      if let Expr::List(pair) = item {
        pair.iter().any(|p| matches!(p, Expr::Real(_)))
      } else {
        matches!(item, Expr::Real(_))
      }
    })
  } else {
    items.iter().any(|item| matches!(item, Expr::Real(_)))
  };
  // A path of 100 or more steps whose entries are all numeric is computed
  // in machine numbers, as in wolframscript, even when the entries are
  // exact (`AnglePath[Pi/2 Table[(-1)^k, {k, 100}]]` ends at
  // `{50., -50.}`; with 99 steps it is the exact `{49, -50}`).
  let long_path = items.len() >= ANGLE_PATH_MACHINE_LENGTH;
  let to_f64 = |e: &Expr| {
    expr_to_f64(e).or_else(|| {
      if long_path {
        crate::functions::math_ast::numeric_utils::try_eval_to_f64(e)
      } else {
        None
      }
    })
  };
  let all_floatable = if is_pair_form {
    items.iter().all(|item| {
      if let Expr::List(pair) = item {
        pair.len() == 2
          && to_f64(&pair[0]).is_some()
          && to_f64(&pair[1]).is_some()
      } else {
        to_f64(item).is_some()
      }
    })
  } else {
    items.iter().all(|item| to_f64(item).is_some())
  } && start_pos.as_ref().is_none_or(|pos| {
    matches!(pos, Expr::List(pair) if pair.iter().all(|c| to_f64(c).is_some()))
  }) && start_angle.as_ref().is_none_or(|t| to_f64(t).is_some());
  let use_numeric = all_floatable && (any_real || long_path);

  if use_numeric {
    // Numeric mode
    if let Some(Expr::List(pair)) = &start_pos
      && pair.len() == 2
    {
      x = to_f64(&pair[0]).ok_or_else(|| {
        InterpreterError::EvaluationError(
          "AnglePath: starting x must be numeric".into(),
        )
      })?;
      y = to_f64(&pair[1]).ok_or_else(|| {
        InterpreterError::EvaluationError(
          "AnglePath: starting y must be numeric".into(),
        )
      })?;
    }
    if let Some(theta_expr) = &start_angle {
      angle = to_f64(theta_expr).ok_or_else(|| {
        InterpreterError::EvaluationError(
          "AnglePath: starting angle must be numeric".into(),
        )
      })?;
    }
    points.push(Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()));

    for item in items {
      let (step, theta) = if is_pair_form {
        if let Expr::List(pair) = item {
          if pair.len() != 2 {
            return Err(InterpreterError::EvaluationError(
              "AnglePath: each element must be a number or {step, angle} pair"
                .into(),
            ));
          }
          let s = to_f64(&pair[0]).ok_or_else(|| {
            InterpreterError::EvaluationError(
              "AnglePath: step must be numeric".into(),
            )
          })?;
          let t = to_f64(&pair[1]).ok_or_else(|| {
            InterpreterError::EvaluationError(
              "AnglePath: angle must be numeric".into(),
            )
          })?;
          (s, t)
        } else {
          let t = to_f64(item).ok_or_else(|| {
            InterpreterError::EvaluationError(
              "AnglePath: angle must be numeric".into(),
            )
          })?;
          (1.0, t)
        }
      } else {
        let t = to_f64(item).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "AnglePath: angle must be numeric".into(),
          )
        })?;
        (1.0, t)
      };

      angle += theta;
      x += step * angle.cos();
      y += step * angle.sin();
      points.push(Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()));
    }
  } else {
    // Symbolic mode: keep exact Cos/Sin. The position is a running sum
    // advanced by one step at a time, so a long path costs a linear number
    // of `Plus` evaluations rather than re-summing every earlier step.
    let mut cum_angle = start_angle.clone().unwrap_or(Expr::Integer(0));

    let (mut px, mut py) = match &start_pos {
      Some(Expr::List(pair)) if pair.len() == 2 => {
        (pair[0].clone(), pair[1].clone())
      }
      _ => (Expr::Integer(0), Expr::Integer(0)),
    };
    points.push(Expr::List(vec![px.clone(), py.clone()].into()));

    for item in items {
      let (step, theta) = if is_pair_form {
        if let Expr::List(pair) = item {
          if pair.len() != 2 {
            return Err(InterpreterError::EvaluationError(
              "AnglePath: each element must be a number or {step, angle} pair"
                .into(),
            ));
          }
          (pair[0].clone(), pair[1].clone())
        } else {
          let theta = item.clone();
          (Expr::Integer(1), theta)
        }
      } else {
        (Expr::Integer(1), item.clone())
      };

      // cum_angle += theta
      cum_angle = crate::evaluator::evaluate_function_call_ast(
        "Plus",
        &[cum_angle, theta],
      )?;

      // cos_term = step * Cos[cum_angle], sin_term = step * Sin[cum_angle]
      let cos_val = crate::evaluator::evaluate_function_call_ast(
        "Cos",
        &[cum_angle.clone()],
      )?;
      let sin_val = crate::evaluator::evaluate_function_call_ast(
        "Sin",
        &[cum_angle.clone()],
      )?;
      let cos_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[step.clone(), cos_val],
      )?;
      let sin_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[step, sin_val],
      )?;

      px =
        crate::evaluator::evaluate_function_call_ast("Plus", &[px, cos_term])?;
      py =
        crate::evaluator::evaluate_function_call_ast("Plus", &[py, sin_term])?;

      points.push(Expr::List(vec![px.clone(), py.clone()].into()));
    }
  }

  Ok(Expr::List(points.into()))
}

/// Parse the 2-argument form's first argument into (position, initial_angle).
/// Two shapes are accepted, matching Wolfram:
///   `{{x0, y0}, θ0}` — start point with an initial heading θ0, and
///   `{x0, y0}`       — start point facing angle 0.
/// Returns None for anything else (the caller emits `AnglePath::init`).
fn parse_initial_spec(expr: &Expr) -> Option<(Expr, Expr)> {
  // Anything but a list is the starting angle, from the origin.
  let Expr::List(items) = expr else {
    return Some((
      Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()),
      expr.clone(),
    ));
  };
  if items.len() != 2 {
    return None;
  }
  // Nested form `{{x0, y0}, θ0}`.
  if let Expr::List(pos) = &items[0]
    && pos.len() == 2
  {
    return Some((Expr::List(pos.clone()), items[1].clone()));
  }
  // Flat point `{x0, y0}` (neither component is itself a list): face angle 0.
  if !matches!(&items[0], Expr::List(_)) && !matches!(&items[1], Expr::List(_))
  {
    return Some((expr.clone(), Expr::Integer(0)));
  }
  None
}

/// AST-based Product: product of list elements or iterator product.
/// Recognize the integrand `1 + 1/var^2` across the AST shapes Woxi
/// produces for that input. Used by the infinite-product closed form
/// `Product[1 + 1/k², {k, 1, ∞}] = Sinh[π]/π` so we don't depend on the
/// exact canonical form of the body.
/// True if `body` represents `1 - 1/var^4` in any canonical AST form Woxi
/// parses: `Plus[1, Times[-1, Power[var, -4]]]`, `1 + Power[var, -4]*-1`,
/// `1 - 1/var^4` (BinaryOp), etc.
fn body_is_one_minus_one_over_var_quartic(body: &Expr, var_name: &str) -> bool {
  let is_var_to_neg_four = |e: &Expr| -> bool {
    if let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } = e
      && matches!(left.as_ref(), Expr::Identifier(s) if s == var_name)
      && matches!(right.as_ref(), Expr::Integer(-4))
    {
      return true;
    }
    if let Expr::FunctionCall { name, args } = e
      && name == "Power"
      && args.len() == 2
      && matches!(&args[0], Expr::Identifier(s) if s == var_name)
      && matches!(&args[1], Expr::Integer(-4))
    {
      return true;
    }
    false
  };
  // `var^4` (positive exponent), used in `1 - 1/var^4` BinaryOp form.
  let is_var_to_four = |e: &Expr| -> bool {
    if let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } = e
      && matches!(left.as_ref(), Expr::Identifier(s) if s == var_name)
      && matches!(right.as_ref(), Expr::Integer(4))
    {
      return true;
    }
    if let Expr::FunctionCall { name, args } = e
      && name == "Power"
      && args.len() == 2
      && matches!(&args[0], Expr::Identifier(s) if s == var_name)
      && matches!(&args[1], Expr::Integer(4))
    {
      return true;
    }
    false
  };
  // Recognize `-1 * var^-4` or `var^-4 * -1`.
  let is_neg_one_over_var_quartic = |e: &Expr| -> bool {
    // `Times[-1, var^-4]`.
    if let Expr::FunctionCall { name, args } = e
      && name == "Times"
      && args.len() == 2
      && ((matches!(&args[0], Expr::Integer(-1))
        && is_var_to_neg_four(&args[1]))
        || (matches!(&args[1], Expr::Integer(-1))
          && is_var_to_neg_four(&args[0])))
    {
      return true;
    }
    // `-1/var^4` as BinaryOp Times.
    if let Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } = e
      && ((matches!(left.as_ref(), Expr::Integer(-1))
        && is_var_to_neg_four(right))
        || (matches!(right.as_ref(), Expr::Integer(-1))
          && is_var_to_neg_four(left)))
    {
      return true;
    }
    // `Divide[-1, var^4]`.
    if let Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } = e
      && matches!(left.as_ref(), Expr::Integer(-1))
      && is_var_to_four(right)
    {
      return true;
    }
    false
  };
  // Match `Plus[1, -1 * var^-4]` in either FunctionCall or BinaryOp form.
  if let Expr::FunctionCall { name, args } = body
    && name == "Plus"
    && args.len() == 2
  {
    return (matches!(&args[0], Expr::Integer(1))
      && is_neg_one_over_var_quartic(&args[1]))
      || (matches!(&args[1], Expr::Integer(1))
        && is_neg_one_over_var_quartic(&args[0]));
  }
  if let Expr::BinaryOp {
    op: BinaryOperator::Plus,
    left,
    right,
  } = body
  {
    return (matches!(left.as_ref(), Expr::Integer(1))
      && is_neg_one_over_var_quartic(right))
      || (matches!(right.as_ref(), Expr::Integer(1))
        && is_neg_one_over_var_quartic(left));
  }
  // `1 - 1/var^4` BinaryOp Minus.
  if let Expr::BinaryOp {
    op: BinaryOperator::Minus,
    left,
    right,
  } = body
    && matches!(left.as_ref(), Expr::Integer(1))
  {
    // right side must be `1/var^4`.
    if let Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left: rl,
      right: rr,
    } = right.as_ref()
      && matches!(rl.as_ref(), Expr::Integer(1))
      && is_var_to_four(rr)
    {
      return true;
    }
    if is_var_to_neg_four(right) {
      return true;
    }
  }
  false
}

/// If `body` is `var + a` — a sum of exactly one bare `var` factor (coefficient
/// 1) and at least one term free of `var` — return the constant shift `a`.
///    Higher-degree or scaled var terms (`var^2`, `2 var`) return None.
///    The integer shift `a` if `expr` is the monic linear polynomial `var + a`
///    (`var` alone gives `0`). Non-monic (`2 var`), non-integer or non-linear
///    expressions give `None`.
fn monic_int_shift(expr: &Expr, var_name: &str) -> Option<i128> {
  if matches!(expr, Expr::Identifier(n) if n == var_name) {
    return Some(0);
  }
  match linear_shift_of_var(expr, var_name)? {
    Expr::Integer(v) => Some(v),
    _ => None,
  }
}

/// Closed form for `Product[(var + a)/(var + b), {var, 1, n}]` with
/// non-negative integer shifts `a, b`, where `n = max_expr`. Returns `None`
/// (leaving the product symbolic) when the body is not such a ratio.
/// Closed form for `Product[(var + a)/(var + b), {var, k0, n}]` with integer
/// shifts `a, b` (`n = max_expr`). Returns the un-evaluated ratio, or None when
/// a factor could vanish or the constant overflows.
fn telescope_linear_pair(
  a: i128,
  b: i128,
  max_expr: &Expr,
  k0: i128,
) -> Option<Expr> {
  if a == b {
    return Some(Expr::Integer(1));
  }
  // The factors (k + j) range over j ∈ (lo, hi]; the smallest factor value in
  // the product is k0 + lo + 1 (at k = k0, j = lo + 1). Require every factor to
  // stay positive over [k0, n] so nothing vanishes (and no division by zero);
  // i.e. k0 + lo + 1 ≥ 1. For the classic k0 = 1 case this reduces to the old
  // `a, b ≥ 0` guard.
  if k0 + a.min(b) + 1 < 1 {
    return None;
  }
  telescoped_ratio(a, b, max_expr, k0)
}

/// `Π_{k=k0}^{n} (k + a)/(k + b)` without a look at vanishing factors.
fn telescoped_ratio(
  a: i128,
  b: i128,
  max_expr: &Expr,
  k0: i128,
) -> Option<Expr> {
  let (lo, hi) = (a.min(b), a.max(b));
  // Build Π_{j=lo+1}^{hi} (n + j) and the constant Π_{j=lo+1}^{hi} (k0 + j - 1).
  let mut factors: Vec<Expr> = Vec::new();
  let mut konst: i128 = 1;
  for j in (lo + 1)..=hi {
    factors.push(plus2(max_expr.clone(), Expr::Integer(j)));
    konst = konst.checked_mul(k0 + j - 1)?; // overflow — leave symbolic
  }
  let prod = times(factors);
  // a > b: (Π (n+j)) / konst ; a < b: konst / (Π (n+j)).
  Some(if a > b {
    div2(prod, Expr::Integer(konst))
  } else {
    div2(Expr::Integer(konst), prod)
  })
}

/// Integer shifts of a monic polynomial that factors completely into monic
/// linear integer-root factors `∏ (var + c_i)` (multiplicity repeated). Returns
/// None when the polynomial has a non-unit content, a non-monic-linear factor
/// (e.g. `2 var`, `var^2 + 1`) or an irrational root — leaving the product
/// symbolic. `k` → `[0]`, `k^2 - 1` → `[-1, 1]`, `k^2` → `[0, 0]`.
fn monic_linear_int_shifts(poly: &Expr, var_name: &str) -> Option<Vec<i128>> {
  // Fast path: a bare monic linear polynomial (matches the old single-factor
  // behavior without invoking the factorizer).
  if let Some(a) = monic_int_shift(poly, var_name) {
    return Some(vec![a]);
  }
  let factor_list =
    crate::evaluator::evaluate_expr_to_expr(&call1("FactorList", poly.clone()))
      .ok()?;
  let Expr::List(ref entries) = factor_list else {
    return None;
  };
  let mut shifts: Vec<i128> = Vec::new();
  for entry in entries {
    let Expr::List(pair) = entry else {
      return None;
    };
    if pair.len() != 2 {
      return None;
    }
    let mult = match &pair[1] {
      Expr::Integer(m) if *m >= 0 => *m,
      _ => return None,
    };
    match &pair[0] {
      // Numeric content must be a unit so the polynomial is monic.
      Expr::Integer(1) => {}
      Expr::Integer(_) => return None,
      factor => {
        let a = monic_int_shift(factor, var_name)?;
        for _ in 0..mult {
          shifts.push(a);
        }
      }
    }
  }
  Some(shifts)
}

fn rational_telescoping_product(
  body: &Expr,
  var_name: &str,
  max_expr: &Expr,
  k0: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let together = eval(&call1("Together", body.clone()))?;
  let num = eval(&call1("Numerator", together.clone()))?;
  let den = eval(&call1("Denominator", together))?;
  // Numbers are counted apart.
  let mut constant: Vec<Expr> = Vec::new();
  let mut without_content = |side: Expr, exponent: i128| {
    let content = crate::functions::polynomial_ast::factor_terms_list_ast(
      std::slice::from_ref(&side),
    );
    let Ok(Expr::List(ref parts)) = content else {
      return side;
    };
    let [Expr::Integer(c @ 2..), rest] = &parts[..] else {
      return side;
    };
    constant.push(pow2(Expr::Integer(*c), Expr::Integer(exponent)));
    rest.clone()
  };
  let num = without_content(num, 1);
  let den = without_content(den, -1);
  // Factor numerator and denominator into monic linear integer-root factors.
  //   Product[(k-1)(k+1)/k^2, {k, 2, n}] = (1/n) * ((n+1)/2) = (1+n)/(2n).
  // Both sides must factor completely and share the same number of factors so
  // the telescoping pairs up (equal degree ⇒ the product stays rational).
  let (Some(mut num_shifts), Some(mut den_shifts)) = (
    monic_linear_int_shifts(&num, var_name),
    monic_linear_int_shifts(&den, var_name),
  ) else {
    return Ok(None);
  };
  if num_shifts.is_empty() || den_shifts.is_empty() {
    return Ok(None);
  }
  // Pair the factors in a deterministic (sorted) order and telescope each pair.
  num_shifts.sort_unstable();
  den_shifts.sort_unstable();
  // From a negative start the factors may pass zero: a single quotient of
  // neighbors is telescoped all the same.
  if k0 < 0
    && let ([a], [b]) = (&num_shifts[..], &den_shifts[..])
    && a < b
    && (b - a == 1 || k0 + a > -100)
    && k0 + b <= 0
  {
    return telescoped_ratio(*a, *b, max_expr, k0)
      .map(|r| eval(&r))
      .transpose();
  }
  if k0 < 0
    && let ([a], [b]) = (&num_shifts[..], &den_shifts[..])
    && a - b == 1
    && k0 + b < 0
  {
    return telescoped_ratio(*a, *b, max_expr, k0)
      .map(|r| eval(&r))
      .transpose();
  }
  let mut factors: Vec<Expr> = Vec::new();
  // The smallest shifts of the longer side stay without a partner: each is a
  // factorial, `(n + c)!/(k0 + c - 1)!`.
  let paired = num_shifts.len().min(den_shifts.len());
  for (shifts, exponent) in [(&mut num_shifts, 1), (&mut den_shifts, -1)] {
    let single = shifts.len() - paired;
    for c in shifts.drain(..single) {
      if k0 + c < 1 {
        return Ok(None);
      }
      let rising = |upper: Expr, at_zero: bool| {
        if at_zero {
          call1("Factorial", upper)
        } else {
          call1("Gamma", plus2(upper, Expr::Integer(c + 1)))
        }
      };
      let product = div2(
        rising(max_expr.clone(), c == 0),
        call1("Gamma", Expr::Integer(k0 + c)),
      );
      factors.push(pow2(product, Expr::Integer(exponent)));
    }
  }
  for (a, b) in num_shifts.into_iter().zip(den_shifts) {
    let Some(pair) = telescope_linear_pair(a, b, max_expr, k0) else {
      return Ok(None);
    };
    factors.push(pair);
  }
  let result = eval(&if factors.len() == 1 {
    factors.pop().unwrap()
  } else {
    times(factors)
  })?;
  // Under a number the factors are multiplied out.
  let (above, below) =
    crate::functions::polynomial_ast::together::extract_num_den(&result);
  let linear: Vec<Expr> =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&below)
      .into_iter()
      .filter(|f| !matches!(f, Expr::Integer(_)))
      .collect();
  let result = if matches!(above, Expr::Integer(_))
    && linear.len() > 1
    && linear
      .iter()
      .all(|f| crate::functions::symbolic_sums::as_power(f).is_none())
    && !mentions_factorial(&below)
  {
    div2(above, eval(&call1("Expand", below))?)
  } else {
    result
  };
  let count = plus2(max_expr.clone(), Expr::Integer(1 - k0));
  let powers = constant.into_iter().map(|c| pow2(c, count.clone()));
  let all: Vec<Expr> = powers.chain([result]).collect();
  Ok(Some(eval(&times(all))?))
}

fn mentions_factorial(e: &Expr) -> bool {
  ["Factorial", "Gamma", "Pochhammer"]
    .iter()
    .any(|head| crate::functions::dsolve_tools::mentions_head(e, head))
}

/// An explicit real number (Integer, Rational, or Real) as f64; None for
/// symbolic values (including constants like Pi).
fn explicit_real(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(r) => Some(*r),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) if *q != 0 => {
          Some(*p as f64 / *q as f64)
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// A CoefficientList entry as an exact `(num, den)` rational, or None.
fn coeff_to_ratio(e: &Expr) -> Option<(i128, i128)> {
  match e {
    Expr::Integer(n) => Some((*n, 1)),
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
}

/// Integer-cleared coefficient list of `poly` in `var` (ascending powers, the
/// leading entry nonzero), or None when `poly` is not a polynomial with
/// rational coefficients.
fn integer_coefficient_list(poly: &Expr, var_name: &str) -> Option<Vec<i128>> {
  // Not a probe of CoefficientList, which complains about a non-polynomial.
  if !crate::functions::polynomial_ast::is_polynomial(poly, var_name) {
    return None;
  }
  let list = crate::evaluator::evaluate_expr_to_expr(&call(
    "CoefficientList",
    vec![poly.clone(), id_expr(var_name)],
  ))
  .ok()?;
  let Expr::List(ref items) = list else {
    return None;
  };
  let ratios: Vec<(i128, i128)> =
    items.iter().map(coeff_to_ratio).collect::<Option<_>>()?;
  let mut lcm: i128 = 1;
  for &(_, d) in &ratios {
    let g = gcd_i128(lcm, d);
    lcm = (lcm / g).checked_mul(d.abs())?;
  }
  let mut out = Vec::with_capacity(ratios.len());
  for &(n, d) in &ratios {
    out.push(n.checked_mul(lcm / d)?);
  }
  while out.len() > 1 && *out.last().unwrap() == 0 {
    out.pop();
  }
  Some(out)
}

/// Horner evaluation of an ascending integer polynomial at integer `x`,
/// overflow-checked.
fn horner_i128(coeffs: &[i128], x: i128) -> Option<i128> {
  let mut acc: i128 = 0;
  for &c in coeffs.iter().rev() {
    acc = acc.checked_mul(x)?.checked_add(c)?;
  }
  Some(acc)
}

/// Synthetic division of an ascending integer polynomial by `(var - r)`,
/// returning the ascending integer quotient (assumes `r` is an exact root).
fn deflate_i128(coeffs: &[i128], r: i128) -> Option<Vec<i128>> {
  let desc: Vec<i128> = coeffs.iter().rev().copied().collect();
  let n = desc.len();
  let mut quot = vec![0i128; n - 1];
  let mut carry = desc[0];
  quot[0] = carry;
  for i in 1..n - 1 {
    carry = desc[i].checked_add(carry.checked_mul(r)?)?;
    quot[i] = carry;
  }
  quot.reverse();
  Some(quot)
}

/// Integer roots of an ascending integer polynomial with multiplicity, if it
/// fully splits over the integers; otherwise None (non-integer/irrational root
/// present, or the constant term is too large for the divisor search).
fn integer_roots_with_mult(mut c: Vec<i128>) -> Option<Vec<i128>> {
  const MAX_A0: i128 = 100_000;
  let mut roots = Vec::new();
  while c.len() > 1 && c[0] == 0 {
    roots.push(0);
    c.remove(0);
  }
  while c.len() > 1 {
    let a0 = c[0].abs();
    if a0 == 0 {
      roots.push(0);
      c.remove(0);
      continue;
    }
    if a0 > MAX_A0 {
      return None;
    }
    let mut found = None;
    'outer: for d in 1..=a0 {
      if a0 % d == 0 {
        for cand in [d, -d] {
          if horner_i128(&c, cand)? == 0 {
            found = Some(cand);
            break 'outer;
          }
        }
      }
    }
    let r = found?;
    c = deflate_i128(&c, r)?;
    roots.push(r);
  }
  Some(roots)
}

/// `Sum[body, {var, start, Infinity, step}]` as the sum over `j` from 0 of
/// `body` at `start + step j`; `None` without a closed form.
fn sum_from_offset(
  body: &Expr,
  var: &str,
  start: &Expr,
  step: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  if matches!(step, Expr::Integer(1))
    && let Some(tail) = power_series_tail(body, var, start)
  {
    return Ok(Some(tail));
  }
  let index = plus2(start.clone(), times2(step.clone(), id_expr(var)));
  let reindexed = crate::evaluator::evaluate_expr_to_expr(&call1(
    "ExpandAll",
    crate::syntax::substitute_index_variable(body, var, &index),
  ))?;
  // What does not depend on the index stands in front.
  let (constant, rest): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(
      &reindexed,
    )
    .into_iter()
    .flat_map(|f| split_exponent(f, var))
    .partition(|f| !crate::functions::polynomial_ast::contains_var(f, var));
  let sum = crate::quietly(|| {
    sum_ast(&[
      times(rest),
      Expr::List(
        vec![id_expr(var), Expr::Integer(0), id_expr("Infinity")].into(),
      ),
    ])
  })?;
  if has_sum_over(&sum, &[var.to_string()]) {
    return Ok(None);
  }
  crate::evaluator::evaluate_expr_to_expr(&times2(times(constant), sum))
    .map(Some)
}

/// `Sum[b^k k^p, {k, m, Infinity}]` and `Sum[b^k/k!, {k, m, Infinity}]` from
/// a symbolic (or complex) `m`: the whole series without its first terms.
fn power_series_tail(body: &Expr, var: &str, start: &Expr) -> Option<Expr> {
  use crate::functions::integrate_kernels::as_power;
  use crate::functions::primitive_rules::form;
  if crate::functions::math_ast::expr_to_rational(start).is_some()
    || crate::syntax::contains_inexact(body)
    || crate::syntax::contains_inexact(start)
  {
    return None;
  }
  let is_index = |e: &Expr| matches!(e, Expr::Identifier(v) if v == var);
  let contains =
    |e: &Expr| crate::functions::polynomial_ast::contains_var(e, var);
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let body = &eval(body)?;
  let mut scale = Vec::new();
  let mut base = Vec::new();
  let mut power = 0i128;
  let mut factorial = false;
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(body)
  {
    if !contains(&factor) {
      scale.push(factor);
      continue;
    }
    let (b, e) = as_power(&factor)
      .map_or((factor.clone(), Expr::Integer(1)), |(b, e)| {
        (b.clone(), e.clone())
      });
    if is_index(&b) && !contains(&e) {
      power += expr_to_i128(&e)?;
    } else if !contains(&b) {
      // b^(c k) is (b^c)^k.
      let (c, zero) = crate::functions::symbolic_sums::linear(&e, var)?;
      if !matches!(zero, Expr::Integer(0)) {
        return None;
      }
      base.push(eval(&pow2(b, c))?);
    } else if matches!(e, Expr::Integer(-1))
      && matches!(&b, Expr::FunctionCall { name, args }
        if name == "Factorial" && args.len() == 1 && is_index(&args[0]))
    {
      factorial = true;
    } else {
      return None;
    }
  }
  let base = eval(&times(base))?;
  let slots = [("b$", &base), ("m$", start)];
  let one = matches!(base, Expr::Integer(1));
  let sum = match (power, factorial) {
    (0, true) if one => {
      let scale = eval(&times(scale))?;
      return eval(&form(
        "a$ E - a$ E Gamma[m$, 1]/Gamma[m$]",
        &[slots[1], ("a$", &scale)],
      ));
    }
    (0, true) => form("E^b$ (Gamma[m$] - Gamma[m$, b$])/Gamma[m$]", &slots),
    (_, true) | (0, _) => return None,
    _ if one => return None,
    // Over a number the binomial expansion of (m + j)^p around m sums up.
    (p, _)
      if (1..=12).contains(&p)
        && crate::functions::math_ast::try_eval_to_f64(&base).is_some() =>
    {
      let mut terms = Vec::new();
      for j in 0..=p {
        let index = || id_expr(var);
        let moment = sum_ast(&[
          times2(
            if j == 0 {
              Expr::Integer(1)
            } else {
              pow2(index(), Expr::Integer(j))
            },
            pow2(base.clone(), index()),
          ),
          Expr::List(
            vec![index(), Expr::Integer(0), id_expr("Infinity")].into(),
          ),
        ])
        .ok()?;
        crate::functions::math_ast::try_eval_to_f64(&moment)?;
        terms.push(times(vec![
          call("Binomial", vec![Expr::Integer(p), Expr::Integer(j)]),
          pow2(start.clone(), Expr::Integer(p - j)),
          moment,
        ]));
      }
      let sum = times(vec![
        times(scale),
        pow2(base.clone(), start.clone()),
        plus(terms),
      ]);
      return eval(&call1("Simplify", sum));
    }
    (1, _) => {
      let line = eval(&form("m$ + b$ - m$ b$", &slots))?;
      form("b$^m$ s$/(b$ - 1)^2", &[slots[0], slots[1], ("s$", &line)])
    }
    (-1, _) if crate::functions::math_ast::try_eval_to_f64(&base).is_none() => {
      form("-HarmonicNumber[m$ - 1, 1, b$] - Log[1 - b$]", &slots)
    }
    (p, _) if (2..=30).contains(&p) => {
      // Sum[k^p b^k, {k, 1, Infinity}] over the Eulerian numbers.
      let mut eulerian: Vec<i128> = vec![1];
      for n in 2..=p {
        eulerian = (0..n)
          .map(|j| {
            let at = |i: i128| {
              usize::try_from(i)
                .ok()
                .and_then(|i| eulerian.get(i))
                .copied()
                .unwrap_or(0)
            };
            (j + 1) * at(j) + (n - j) * at(j - 1)
          })
          .collect();
      }
      let numerator = plus(
        eulerian
          .iter()
          .zip(1..)
          .map(|(a, j)| {
            times2(Expr::Integer(*a), pow2(base.clone(), Expr::Integer(j)))
          })
          .collect(),
      );
      let whole = div2(
        numerator,
        pow2(minus2(Expr::Integer(1), base.clone()), Expr::Integer(p + 1)),
      );
      minus2(
        whole,
        call(
          "HarmonicNumber",
          vec![
            minus2(start.clone(), Expr::Integer(1)),
            Expr::Integer(-p),
            base.clone(),
          ],
        ),
      )
    }
    _ => return None,
  };
  eval(&times2(times(scale), sum))
}

/// `b^(u + v)` as the factors `b^u`, `b^v` where `u` is free of `var`.
fn split_exponent(factor: Expr, var: &str) -> Vec<Expr> {
  let contains = crate::functions::polynomial_ast::contains_var;
  let Some((base, exponent)) =
    crate::functions::integrate_kernels::as_power(&factor)
      .map(|(b, e)| (b.clone(), e.clone()))
  else {
    return vec![factor];
  };
  let terms =
    crate::functions::polynomial_ast::collect_additive_terms(&exponent);
  let (free, bound): (Vec<Expr>, Vec<Expr>) =
    terms.into_iter().partition(|t| !contains(t, var));
  if contains(&base, var) || free.is_empty() || bound.is_empty() {
    return vec![factor];
  }
  vec![pow2(base.clone(), plus(free)), pow2(base, plus(bound))]
}

/// `2 x^k`: a number other than 1 times powers of symbols with the index in
/// the exponent, whose product has no value.
/// Whether `body` is a product of powers with exponents linear in `var`, one
/// of them with a constant term: `x^(1 + n)`, `x^(1 + n)*y^n`. (A plain `x^n`
/// stays without a message.)
fn has_offset_power_product(body: &Expr, var: &str) -> bool {
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(body);
  let mut offset = false;
  factors.iter().all(|f| {
    if matches!(f, Expr::Identifier(s) if s != var) {
      return true;
    }
    let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(f)
    else {
      return false;
    };
    if crate::functions::polynomial_ast::contains_var(&base, var) {
      return false;
    }
    let Some((slope, start)) =
      crate::functions::symbolic_sums::linear(&exponent, var)
    else {
      return false;
    };
    offset |= !matches!(start, Expr::Integer(0));
    !matches!(slope, Expr::Integer(0))
  }) && offset
}

fn has_numeric_power_product(body: &Expr, var: &str) -> bool {
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(body);
  let (numbers, powers): (Vec<_>, Vec<_>) = factors
    .iter()
    .partition(|f| crate::functions::predicate_ast::is_numeric_q(f));
  // `2^n` grows by itself, whatever stays constant beside it.
  let grows = factors.iter().any(|f| {
    crate::functions::symbolic_sums::as_power(f).is_some_and(|(b, e)| {
      matches!(&e, Expr::Identifier(i) if i == var)
        && crate::functions::predicate_ast::is_numeric_q(&b)
        && crate::functions::math_ast::try_eval_to_f64(&b)
          .is_some_and(|v| v.abs() > 1.0)
    })
  });
  if grows {
    return factors.iter().all(|f| {
      !crate::functions::polynomial_ast::contains_var(f, var)
        || crate::functions::symbolic_sums::as_power(f)
          .is_some_and(|(_, e)| matches!(&e, Expr::Identifier(i) if i == var))
    });
  }
  !powers.is_empty()
    && numbers.iter().any(|n| {
      crate::functions::math_ast::try_eval_to_f64(n)
        .is_some_and(|v| v.abs() > 1.0)
    })
    && powers.iter().all(|p| {
      crate::functions::symbolic_sums::as_power(p).is_some_and(|(b, e)| {
        matches!(&b, Expr::Identifier(_))
          && matches!(&e, Expr::Identifier(i) if i == var)
      })
    })
}

/// Whether the infinite product of `body` is zero, its factors tending to a
/// number below one in size, or diverges, the factors tending to infinity.
/// `None` where the limit does not settle it. (Factors with `Gamma` that
/// vanish are reported as divergent.)
fn product_tail(body: &Expr, var: &str) -> Option<bool> {
  if !crate::functions::polynomial_ast::contains_var(body, var) {
    return None;
  }
  let limit = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call(
      "Limit",
      vec![body.clone(), rule_expr(id_expr(var), id_expr("Infinity"))],
    ))
  })
  .ok()?;
  if matches!(&limit, Expr::Identifier(s) if s == "Infinity")
    || crate::functions::math_ast::is_neg_infinity(&limit)
  {
    return Some(false);
  }
  let size = crate::functions::math_ast::try_eval_to_f64(&limit)?.abs();
  (size < 1.0 - 1e-9)
    .then(|| !crate::functions::dsolve_tools::mentions_head(body, "Gamma"))
}

/// Closed form for `Product[R(var), {var, n0, Infinity}]` where `R` is a
/// rational function whose numerator and denominator both factor over the
/// integers into linear factors. With equal degree and equal leading
/// coefficient, let `{r_i}` be the numerator roots and `{s_j}` the denominator
/// roots:
///   * `Σr_i = Σs_j` → converges to `∏_j Γ(n0 - s_j) / ∏_i Γ(n0 - r_i)`
///   * `Σr_i > Σs_j` → `0`
///   * `Σr_i < Σs_j` → diverges (emits `Product::div`, left unevaluated)
///     Returns None when the body is not such a rational function. Rational
///     (non-integer) roots — e.g. `Product[1 - 1/(4 n^2), …] = 2/Pi` — are left
///     unevaluated.
fn infinite_integer_root_product(
  body: &Expr,
  var_name: &str,
  n0: i128,
) -> Result<Option<Expr>, InterpreterError> {
  if n0 < 1 {
    return Ok(None);
  }
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let together = eval(&call1("Together", body.clone()))?;
  let num = eval(&call1("Numerator", together.clone()))?;
  let den = eval(&call1("Denominator", together))?;
  let (Some(cn), Some(cd)) = (
    integer_coefficient_list(&num, var_name),
    integer_coefficient_list(&den, var_name),
  ) else {
    return Ok(None);
  };
  // Both must genuinely depend on var and share the same degree.
  if cn.len() <= 1 || cd.len() != cn.len() {
    return Ok(None);
  }
  // Convergence to a finite nonzero value needs R(n) → 1, i.e. equal leading
  // coefficients of the original (un-cleared) numerator and denominator.
  let deg = Expr::Integer((cn.len() - 1) as i128);
  let coeff = |p: &Expr| {
    eval(&call(
      "Coefficient",
      vec![p.clone(), id_expr(var_name), deg.clone()],
    ))
  };
  let lead_diff = eval(&minus2(coeff(&num)?, coeff(&den)?))?;
  if !matches!(lead_diff, Expr::Integer(0)) {
    return Ok(None);
  }
  let (Some(rnum), Some(rden)) =
    (integer_roots_with_mult(cn), integer_roots_with_mult(cd))
  else {
    return Ok(None);
  };
  let sum_r: i128 = rnum.iter().sum();
  let sum_s: i128 = rden.iter().sum();
  use std::cmp::Ordering;
  match sum_r.cmp(&sum_s) {
    Ordering::Greater => Ok(Some(Expr::Integer(0))),
    Ordering::Less => {
      crate::emit_message("Product::div: Product does not converge.");
      Ok(None)
    }
    Ordering::Equal => {
      // A numerator root ≥ n0 zeroes a factor → the whole product is 0.
      if rnum.iter().any(|&r| r >= n0) {
        return Ok(Some(Expr::Integer(0)));
      }
      // A denominator root ≥ n0 is a pole → leave unevaluated.
      if rden.iter().any(|&s| s >= n0) {
        return Ok(None);
      }
      let gamma = |k: i128| call1("Gamma", Expr::Integer(n0 - k));
      let num_factors: Vec<Expr> = rden.iter().map(|&s| gamma(s)).collect();
      let den_factors: Vec<Expr> = rnum.iter().map(|&r| gamma(r)).collect();
      let result = div2(times(num_factors), times(den_factors));
      Ok(Some(eval(&result)?))
    }
  }
}

fn linear_shift_of_var(body: &Expr, var_name: &str) -> Option<Expr> {
  use crate::functions::calculus_ast::is_constant_wrt;
  let terms: Vec<&Expr> = match body {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return None,
  };
  let mut found_var = false;
  let mut consts: Vec<Expr> = Vec::new();
  for t in terms {
    if matches!(t, Expr::Identifier(n) if n == var_name) {
      if found_var {
        return None;
      }
      found_var = true;
    } else if is_constant_wrt(t, var_name) {
      consts.push(t.clone());
    } else {
      return None;
    }
  }
  if !found_var || consts.is_empty() {
    return None;
  }
  Some(if consts.len() == 1 {
    consts.remove(0)
  } else {
    plus(consts)
  })
}

fn body_is_one_plus_one_over_var_squared(body: &Expr, var_name: &str) -> bool {
  let is_var_squared = |e: &Expr| -> bool {
    matches!(
      e,
      Expr::BinaryOp { op: BinaryOperator::Power, left, right }
        if matches!(left.as_ref(), Expr::Identifier(s) if s == var_name)
          && matches!(right.as_ref(), Expr::Integer(2))
    ) || matches!(
      e,
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[0], Expr::Identifier(s) if s == var_name)
          && matches!(&args[1], Expr::Integer(2))
    )
  };
  let is_one_over_var_squared = |e: &Expr| -> bool {
    // `1 / var^2`
    if let Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } = e
      && matches!(left.as_ref(), Expr::Integer(1))
      && is_var_squared(right.as_ref())
    {
      return true;
    }
    // `var^(-2)` (canonical form for reciprocal squares)
    if let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } = e
      && matches!(left.as_ref(), Expr::Identifier(s) if s == var_name)
      && matches!(right.as_ref(), Expr::Integer(-2))
    {
      return true;
    }
    if let Expr::FunctionCall { name, args } = e
      && name == "Power"
      && args.len() == 2
      && matches!(&args[0], Expr::Identifier(s) if s == var_name)
      && matches!(&args[1], Expr::Integer(-2))
    {
      return true;
    }
    false
  };
  // Match the Plus shapes: Plus[1, 1/var^2] or Plus[1/var^2, 1] in either
  // BinaryOp::Plus or FunctionCall["Plus", …] form.
  if let Expr::BinaryOp {
    op: BinaryOperator::Plus,
    left,
    right,
  } = body
  {
    return (matches!(left.as_ref(), Expr::Integer(1))
      && is_one_over_var_squared(right))
      || (matches!(right.as_ref(), Expr::Integer(1))
        && is_one_over_var_squared(left));
  }
  if let Expr::FunctionCall { name, args } = body
    && name == "Plus"
    && args.len() == 2
  {
    return (matches!(&args[0], Expr::Integer(1))
      && is_one_over_var_squared(&args[1]))
      || (matches!(&args[1], Expr::Integer(1))
        && is_one_over_var_squared(&args[0]));
  }
  false
}

/// Upper bound on how many terms a multiple `Sum` / `Product` is willing to
/// enumerate one by one.  Beyond it the symbolic inside-out route is the only
/// tractable one (`Sum[i j, {i, 1, 10^6}, {j, 1, 10^6}]` has 10^12 terms but
/// closes in seconds symbolically).
const MAX_ENUMERATED_ITERATION_TERMS: u64 = 100_000;

/// The concrete values an iterator spec runs over, together with its variable
/// name — `None` when the spec is symbolic, unbounded, or not a plain integer
/// range.
///
/// `Sum` and `Product` are `HoldAll`, so Wolfram substitutes the *outermost*
/// iterator's value into the still-held inner sum before evaluating it.
/// Evaluating the innermost sum first, with the outer variable left symbolic,
/// can pick a different definition of a user-defined summand — `f[0, l, 0]`
/// matches a catch-all `f[0, _, _] = 0` rule instead of the specific
/// `f[0, 0, 0] = 1` — and silently return a wrong total.  Enumerating the
/// outer iterator first avoids that.
fn concrete_iterator_values(spec: &Expr) -> Option<(String, Vec<Expr>)> {
  let Expr::List(items) = spec else {
    return None;
  };
  let Some(Expr::Identifier(var)) = items.first() else {
    return None;
  };
  let var = var.clone();

  // `{i, {v1, v2, …}}` iterates the list elements verbatim.
  if items.len() == 2 {
    let evaluated =
      iterator_values(crate::evaluator::evaluate_expr_to_expr(&items[1]).ok()?);
    if let Expr::List(values) = &evaluated {
      return Some((var, values.to_vec()));
    }
  }

  let bound = |e: &Expr| -> Option<i128> {
    expr_to_i128(&crate::evaluator::evaluate_expr_to_expr(e).ok()?)
  };
  let (min, max, step) = match items.len() {
    // `{i, max}` is sugar for `{i, 1, max}`.
    2 => (1, bound(&items[1])?, 1),
    3 => (bound(&items[1])?, bound(&items[2])?, 1),
    4 => (bound(&items[1])?, bound(&items[2])?, bound(&items[3])?),
    _ => return None,
  };
  if step == 0 {
    return None;
  }
  let mut values = Vec::new();
  let mut cur = min;
  while (step > 0 && cur <= max) || (step < 0 && cur >= max) {
    values.push(Expr::Integer(cur));
    if values.len() as u64 > MAX_ENUMERATED_ITERATION_TERMS {
      return None;
    }
    cur = cur.checked_add(step)?;
  }
  Some((var, values))
}

/// The per-iterator concrete value lists of a multiple `Sum` / `Product`, or
/// `None` when any iterator is symbolic or the total term count exceeds
/// [`MAX_ENUMERATED_ITERATION_TERMS`].
fn concrete_iteration_grid(specs: &[Expr]) -> Option<Vec<(String, Vec<Expr>)>> {
  let mut grid = Vec::with_capacity(specs.len());
  let mut total: u64 = 1;
  for spec in specs {
    let entry = concrete_iterator_values(spec)?;
    total = total.checked_mul(entry.1.len() as u64)?;
    if total > MAX_ENUMERATED_ITERATION_TERMS {
      return None;
    }
    grid.push(entry);
  }
  Some(grid)
}

/// An inner iterator spec of a multiple `Sum` / `Product` with the outer
/// index replaced by one of its values. Its bounds are evaluated right away
/// (`{j, 3 - i, 2}` at `i = 1` becomes `{j, 2, 2}`), like the bounds of any
/// iterator, so the inner sum sees concrete integers rather than an
/// unevaluated `3 - 1`.
fn substitute_into_spec(
  spec: &Expr,
  var: &str,
  value: &Expr,
) -> Result<Expr, InterpreterError> {
  let substituted = crate::syntax::substitute_index_variable(spec, var, value);
  let Expr::List(items) = &substituted else {
    return Ok(substituted);
  };
  let mut out = Vec::with_capacity(items.len());
  for (i, item) in items.iter().enumerate() {
    out.push(if i == 0 {
      item.clone()
    } else {
      crate::evaluator::evaluate_expr_to_expr(item)?
    });
  }
  Ok(Expr::List(out.into()))
}

/// The outermost iterator of a multiple `Sum` / `Product` and its values,
/// when it should be enumerated before the inner iterators are evaluated:
/// either the whole grid is concrete and small, or the outer iterator is
/// concrete and an inner spec depends on it (`{i, 3, 5}, {j, i - 1}`). In the
/// latter case the inner bounds only become concrete once `i` is substituted;
/// evaluating the inner sum first would run its summand with `i` symbolic,
/// which is not what Wolfram's `HoldAll` evaluation order does.
fn outer_iteration_values(specs: &[Expr]) -> Option<(String, Vec<Expr>)> {
  if let Some(grid) = concrete_iteration_grid(specs) {
    return grid.into_iter().next();
  }
  let (var, values) = concrete_iterator_values(specs.first()?)?;
  let dependent = specs[1..]
    .iter()
    .any(|spec| !crate::functions::calculus_ast::is_constant_wrt(spec, &var));
  dependent.then_some((var, values))
}

/// A sum with an iterator `{Infinity}`: the summand that many times.
pub(crate) fn endlessly_repeated(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let endless = |e: &Expr| {
    matches!(e, Expr::List(spec) if matches!(&spec[..], [end]
      if crate::functions::calculus_ast::is_infinity(end)))
  };
  let Some(at) = args.iter().skip(1).position(endless) else {
    return Ok(None);
  };
  let mut rest = args.to_vec();
  rest.remove(at + 1);
  if !rest[1..]
    .iter()
    .all(|e| matches!(e, Expr::List(spec) if spec.len() > 1))
  {
    return Ok(None);
  }
  // The innermost sum is taken first.
  if rest.len() > 1 && at + 1 == args.len() - 1 {
    rest[0] = times2(rest[0].clone(), id_expr("Infinity"));
    return crate::evaluator::evaluate_expr_to_expr(&call("Sum", rest))
      .map(Some);
  }
  let once = if rest.len() == 1 {
    crate::evaluator::evaluate_expr_to_expr(&rest[0])?
  } else {
    let sum = crate::evaluator::evaluate_expr_to_expr(&call("Sum", rest))?;
    if crate::functions::dsolve_tools::mentions_head(&sum, "Sum") {
      return Ok(None);
    }
    sum
  };
  if matches!(once, Expr::Integer(0)) {
    return Ok(Some(once));
  }
  crate::evaluator::evaluate_expr_to_expr(&times2(once, id_expr("Infinity")))
    .map(Some)
}

/// Whether the terms of an infinite sum have a pole at a whole number after
/// the first index (from a fraction on a multiple one, `1/n^2` from `-1/2`).
fn passes_through_pole(args: &[Expr]) -> bool {
  has_pole(args, |pole, from| pole > from)
}

fn has_pole(args: &[Expr], reached: impl Fn(f64, f64) -> bool) -> bool {
  use crate::functions::math_ast::{expr_to_rational, try_eval_to_f64};
  let [body, Expr::List(spec)] = args else {
    return false;
  };
  let [Expr::Identifier(n), start, end] = &spec[..] else {
    return false;
  };
  if !crate::functions::calculus_ast::is_infinity(end) {
    return false;
  }
  let Some(from) = try_eval_to_f64(start) else {
    return false;
  };
  let whole = matches!(start, Expr::Integer(_));
  if !whole && from.fract() == 0.0 {
    return false;
  }
  let Ok(denominator) = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call1(
      "Factor",
      call1("Denominator", call1("Together", body.clone())),
    ))
  }) else {
    return false;
  };
  crate::functions::polynomial_ast::collect_multiplicative_factors(&denominator)
    .iter()
    .map(|f| {
      crate::functions::symbolic_sums::as_power(f)
        .unwrap_or_else(|| (f.clone(), Expr::Integer(1)))
    })
    .filter(|(_, k)| {
      matches!(k, Expr::Integer(2..)) || whole && matches!(k, Expr::Integer(1))
    })
    .filter_map(|(base, _)| crate::functions::symbolic_sums::linear(&base, n))
    .any(|(slope, constant)| {
      let (Some((a, b)), Some((c, d))) =
        (expr_to_rational(&slope), expr_to_rational(&constant))
      else {
        return false;
      };
      // The root `-(c/d)/(a/b)`.
      a != 0
        && (b * c) % (a * d) == 0
        && reached(-((b * c) / (a * d)) as f64, from)
    })
}

/// An infinite sum whose very first term is infinite is not taken: the term
/// is reported. (But for a power of the index itself, `1/n^2` from 0.)
fn starts_at_pole(args: &[Expr]) -> bool {
  let [body, Expr::List(spec)] = args else {
    return false;
  };
  let [Expr::Identifier(n), Expr::Integer(start), _] = &spec[..] else {
    return false;
  };
  let power_of_index = *start == 0
    && crate::functions::polynomial_ast::collect_multiplicative_factors(body)
      .iter()
      .all(|f| {
        crate::functions::calculus_ast::is_constant_wrt(f, n)
          || crate::functions::symbolic_sums::as_power(f).is_some_and(
            |(base, exponent)| {
              matches!(base, Expr::Identifier(ref b) if b == n)
                && crate::functions::calculus_ast::is_constant_wrt(&exponent, n)
            },
          )
      });
  !power_of_index && has_pole(args, |pole, from| pole == from)
}

/// A sum or a product of anything but nothing that starts at `Infinity`
/// stays.
fn from_infinity(head: &str, args: &[Expr]) -> Option<Expr> {
  use crate::functions::calculus_ast::is_infinity;
  let [body, Expr::List(spec)] = args else {
    return None;
  };
  let [Expr::Identifier(_), start, end] = &spec[..] else {
    return None;
  };
  if !is_infinity(start)
    || matches!(
      crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(body)),
      Ok(Expr::Integer(0))
    )
  {
    return None;
  }
  if head == "Sum" && is_infinity(end) {
    for _ in 0..2 {
      crate::emit_message(
        "Infinity::indet: Indeterminate expression -Infinity + Infinity \
         encountered.",
      );
    }
  }
  Some(unevaluated(head, args))
}

pub fn product_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(value) = over_symbolic_steps("Product", args) {
    return Ok(value);
  }
  if is_list_over_nothing(args) {
    return Ok(Expr::Integer(1));
  }
  if let Some(whole) = from_infinity("Product", args) {
    return Ok(whole);
  }
  if let Some(result) = trivial_iteration(args, "Product")? {
    return Ok(result);
  }
  if reports_complex_bounds(args, "Product") {
    return Ok(unevaluated("Product", args));
  }
  if let Some(value) = with_distinct_indices(args, product_ast)? {
    return Ok(value);
  }
  if let Some(expanded) = expand_index_dependent_symbols(args) {
    return product_ast(&expanded);
  }
  if let Some(value) = doubling_product(args) {
    return Ok(value);
  }
  // Factors of zero leave zero, however many a symbolic range has.
  if let [body, outer @ .., Expr::List(spec)] = args
    && let [Expr::Identifier(_), bounds @ ..] = &spec[..]
    && let [last] | [_, last] | [_, last, _] = bounds
  {
    let first = if bounds.len() > 1 {
      bounds[0].clone()
    } else {
      Expr::Integer(1)
    };
    let length =
      crate::evaluator::evaluate_expr_to_expr(&minus2(last.clone(), first))?;
    if !matches!(last, Expr::List(_))
      && !crate::functions::predicate_ast::is_numeric_q(&length)
      && !crate::functions::calculus_ast::is_infinity(&length)
      && let factor =
        crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(body))?
      && matches!(factor, Expr::Integer(0) | Expr::Real(0.0))
    {
      if outer.is_empty() {
        return Ok(factor);
      }
      let mut rest = vec![factor];
      rest.extend(outer.iter().cloned());
      return product_ast(&rest);
    }
  }
  // Steps are counted.
  if let [body, Expr::List(spec)] = args
    && let [
      Expr::Identifier(k),
      Expr::Integer(first),
      end,
      Expr::Integer(step @ 2..),
    ] = &spec[..]
    && crate::functions::calculus_ast::is_infinity(end)
  {
    let index = plus2(
      Expr::Integer(*first),
      times2(Expr::Integer(*step), id_expr(k)),
    );
    let every = crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_index_variable(body, k, &index),
    )?;
    let product = product_ast(&[
      every,
      Expr::List(vec![id_expr(k), Expr::Integer(0), end.clone()].into()),
    ])?;
    return Ok(
      if crate::functions::dsolve_tools::mentions_head(&product, "Product") {
        unevaluated("Product", args)
      } else {
        product
      },
    );
  }
  if let Some(value) = telescoping_from_symbolic_start(args) {
    return Ok(value);
  }
  // Without end, a factor of zero leaves zero, and a product that vanishes
  // is a machine number where its factors are.
  if let [body, Expr::List(spec)] = args
    && let [Expr::Identifier(_), _, end] = &spec[..]
    && crate::functions::calculus_ast::is_infinity(end)
  {
    let factor =
      crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(body))?;
    if matches!(factor, Expr::Integer(0) | Expr::Real(0.0)) {
      return Ok(factor);
    }
    let product = product_ast_expanded(args)?;
    if matches!(product, Expr::FunctionCall { ref name, .. }
      if name == "Product")
      && starts_with_zero(args)
    {
      return Ok(Expr::Integer(0));
    }
    return Ok(match product {
      Expr::Integer(0)
        if crate::functions::math_ast::contains_inexact_real(body) =>
      {
        Expr::Real(0.0)
      }
      product => product,
    });
  }
  if let Some(value) = product_from_symbolic_start(args) {
    return Ok(value);
  }
  if let Some(value) = product_from_fraction(args) {
    return Ok(value);
  }
  if let Some(value) = telescoping_symbolic_product(args)? {
    return Ok(value);
  }
  let product = product_ast_expanded(args)?;
  if matches!(product, Expr::FunctionCall { ref name, .. } if name == "Product")
    && starts_with_zero(args)
  {
    return Ok(Expr::Integer(0));
  }
  // The factors of a sum may have a product where the sum has none.
  if matches!(product, Expr::FunctionCall { ref name, .. } if name == "Product")
    && let [body, Expr::List(spec)] = args
    && let [Expr::Identifier(k), start, end] = &spec[..]
    && !crate::functions::predicate_ast::is_numeric_q(start)
    && !crate::functions::predicate_ast::is_numeric_q(end)
  {
    let factored = crate::evaluator::evaluate_function_call_ast(
      "Factor",
      std::slice::from_ref(body),
    )?;
    let (num, den) =
      crate::functions::polynomial_ast::together::extract_num_den(&factored);
    let linear = |e: &Expr| {
      crate::functions::polynomial_ast::collect_multiplicative_factors(e)
        .iter()
        .all(|f| {
          !crate::functions::polynomial_ast::contains_var(f, k)
            || crate::functions::symbolic_sums::linear(f, k).is_some()
        })
    };
    if !crate::evaluator::expr_equal(&factored, body)
      && linear(&num)
      && linear(&den)
    {
      let value = product_ast_expanded(&[factored, args[1].clone()])?;
      if !crate::functions::dsolve_tools::mentions_head(&value, "Product") {
        return Ok(value);
      }
    }
  }
  Ok(product)
}

/// `Product` of a rational function of `k` from a symbolic start, whose
/// linear factors cancel along the way: the factors `k + a` with offsets in
/// whole steps from each other and exponents that add up to zero are
/// `g(k)/g(k + 1)`, so that the product is `g(start)/g(end + 1)`.
fn telescoping_from_symbolic_start(args: &[Expr]) -> Option<Expr> {
  use crate::functions::predicate_ast::is_numeric_q;
  let [body, Expr::List(spec)] = args else {
    return None;
  };
  let [Expr::Identifier(k), start, end] = &spec[..] else {
    return None;
  };
  let varies = |e: &Expr| crate::functions::polynomial_ast::contains_var(e, k);
  let endless = crate::functions::calculus_ast::is_infinity(end);
  if is_numeric_q(start)
    || varies(start)
    || varies(end)
    || !varies(body)
    || !endless && is_numeric_q(end) && !matches!(end, Expr::Integer(_))
  {
    return None;
  }
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let factored = eval(&call1("Factor", body.clone()))?;
  let (num, den) =
    crate::functions::polynomial_ast::together::extract_num_den(&factored);
  // Offsets of one kind from their first, with the exponents.
  let mut kinds: Vec<(Expr, std::collections::BTreeMap<i128, i128>)> =
    Vec::new();
  let mut constants = Vec::new();
  for (side, sign) in [(num, 1), (den, -1)] {
    for factor in
      crate::functions::polynomial_ast::collect_multiplicative_factors(&side)
    {
      let (base, exponent) =
        match crate::functions::symbolic_sums::as_power(&factor) {
          Some((base, Expr::Integer(e))) => (base, e),
          _ => (factor.clone(), 1),
        };
      let exponent = exponent.checked_mul(sign)?;
      if !varies(&base) {
        constants.push(pow2(base, Expr::Integer(exponent)));
        continue;
      }
      let (slope, offset) = crate::functions::symbolic_sums::linear(&base, k)?;
      constants.push(pow2(slope.clone(), Expr::Integer(exponent)));
      let offset = eval(&div2(offset, slope))?;
      let mut found = false;
      for (first, steps) in &mut kinds {
        if let Expr::Integer(step) =
          eval(&call1("Expand", minus2(offset.clone(), first.clone())))?
        {
          *steps.entry(step).or_insert(0) += exponent;
          found = true;
          break;
        }
      }
      if !found {
        kinds.push((offset, [(0, exponent)].into()));
      }
    }
  }
  let constant = eval(&times(constants))?;
  let plain = matches!(constant, Expr::Integer(1));
  if endless && !plain {
    return None;
  }
  // `g`, as the base points with the exponents of the factors above them.
  let mut parts: Vec<(Expr, i128)> = Vec::new();
  let mut degree = 0;
  for (first, steps) in kinds {
    let (low, high) = (*steps.keys().next()?, *steps.keys().next_back()?);
    if steps.values().sum::<i128>() != 0 || high - low > 20 {
      return None;
    }
    let mut exponent = 0;
    for step in low..high {
      exponent += steps.get(&step).copied().unwrap_or(0);
      if exponent != 0 {
        parts.push((plus2(first.clone(), Expr::Integer(step)), exponent));
        degree += exponent;
      }
    }
  }
  if parts.is_empty() || endless && degree != 0 {
    return None;
  }
  let g = |at: &Expr, sign: i128| {
    times(
      parts
        .iter()
        .map(|(offset, e)| {
          pow2(plus2(at.clone(), offset.clone()), Expr::Integer(sign * e))
        })
        .collect(),
    )
  };
  if endless {
    return eval(&g(start, 1));
  }
  let last = g(&plus2(end.clone(), Expr::Integer(1)), -1);
  let count = plus(vec![Expr::Integer(1), end.clone(), neg1(start.clone())]);
  let result = eval(&times(vec![pow2(constant, count), g(start, 1), last]))?;
  let (num, _) =
    crate::functions::polynomial_ast::together::extract_num_den(&result);
  if plain && is_numeric_q(&num) {
    return eval(&call1("ExpandDenominator", result));
  }
  Some(result)
}

/// `Product[(k + a + d)/(k + a), {k, k0, n}]` for a symbolic `a` and a whole
/// number `d`: all but `d` factors at either end cancel.
fn telescoping_symbolic_product(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let [body, Expr::List(spec)] = args else {
    return Ok(None);
  };
  let [Expr::Identifier(k), Expr::Integer(k0), end] = &spec[..] else {
    return Ok(None);
  };
  if crate::functions::predicate_ast::is_numeric_q(end)
    || crate::functions::calculus_ast::is_infinity(end)
  {
    return Ok(None);
  }
  let (num, den) =
    crate::functions::polynomial_ast::together::extract_num_den(body);
  let shift = |e: &Expr| {
    crate::functions::symbolic_sums::linear(e, k)
      .filter(|(slope, _)| matches!(slope, Expr::Integer(1)))
      .map(|(_, offset)| offset)
  };
  let (Some(above), Some(below)) = (shift(&num), shift(&den)) else {
    return Ok(None);
  };
  let eval = crate::evaluator::evaluate_expr_to_expr;
  if crate::functions::predicate_ast::is_numeric_q(&below) {
    return Ok(None);
  }
  let Expr::Integer(d) =
    eval(&call1("Expand", minus2(above.clone(), below.clone())))?
  else {
    return Ok(None);
  };
  if d == 0 || d.abs() > 20 {
    return Ok(None);
  }
  let low = if d > 0 { below } else { above };
  let ends = |from: &Expr, first: i128| {
    times(
      (0..d.abs())
        .map(|j| {
          plus(vec![from.clone(), low.clone(), Expr::Integer(first + j)])
        })
        .collect(),
    )
  };
  let ratio = div2(ends(end, 1), ends(&Expr::Integer(*k0), 0));
  eval(&if d > 0 {
    ratio
  } else {
    pow2(ratio, Expr::Integer(-1))
  })
  .map(Some)
}

/// Whether the first factor of a product from a whole number to something
/// that is none is zero.
fn starts_with_zero(args: &[Expr]) -> bool {
  let [body, Expr::List(spec)] = args else {
    return false;
  };
  let [
    Expr::Identifier(k),
    start @ Expr::Integer(_),
    end,
    step @ ..,
  ] = &spec[..]
  else {
    return false;
  };
  if !matches!(step, [] | [Expr::Integer(1..)]) {
    return false;
  }
  // (A power without end stays as it is.)
  if crate::functions::calculus_ast::is_infinity(end)
    && crate::functions::polynomial_ast::is_polynomial(body, k)
  {
    return false;
  }
  !matches!(end, Expr::Integer(_))
    && matches!(
      crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_variable(body, k, start)
      )),
      Ok(Expr::Integer(0))
    )
}

/// `Product[c (a k + b)^m, {k, r, n}]` from a fraction `r` to a symbolic
/// `n`, as a quotient of Gamma functions: `Product[k, {k, 1/3, n}]` is
/// `Gamma[1 + n]/Gamma[1/3]`.
fn product_from_fraction(args: &[Expr]) -> Option<Expr> {
  use crate::functions::math_ast::expr_to_rational;
  use crate::functions::polynomial_ast::contains_var;
  let [body, Expr::List(spec)] = args else {
    return None;
  };
  let [Expr::Identifier(k), start, last] = &spec[..] else {
    return None;
  };
  if expr_to_rational(start)?.1 == 1
    || crate::functions::predicate_ast::is_numeric_q(last)
    || contains_var(last, k)
    || crate::syntax::contains_inexact(body)
    || crate::functions::math_ast::expr_contains_head(last, "DirectedInfinity")
    || matches!(last, Expr::Identifier(s) if s == "Infinity" || s == "ComplexInfinity" || s == "Indeterminate")
  {
    return None;
  }
  let run = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let count = run(&plus2(
    minus2(Expr::Integer(1), start.clone()),
    last.clone(),
  ))?;
  let mut parts = Vec::new();
  let mut with_index = 0;
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(body)
  {
    if !contains_var(&factor, k) {
      parts.push(pow2(factor, count.clone()));
      continue;
    }
    with_index += 1;
    let (base, exponent) = match &factor {
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Divide,
        left,
        right,
      } if matches!(left.as_ref(), Expr::Integer(1)) => {
        (right.as_ref().clone(), Expr::Integer(-1))
      }
      _ => crate::functions::symbolic_sums::as_power(&factor)
        .unwrap_or_else(|| (factor.clone(), Expr::Integer(1))),
    };
    if contains_var(&exponent, k) {
      return None;
    }
    let (slope, offset) = crate::functions::symbolic_sums::linear(&base, k)?;
    if expr_to_rational(&slope)?.0 <= 0 {
      return None;
    }
    let offset = run(&div2(offset, slope.clone()))?;
    let first = run(&plus2(start.clone(), offset.clone()))?;
    let (n, d) = expr_to_rational(&first)?;
    // (A factor that is 0.)
    if n <= 0 && d == 1 {
      return None;
    }
    let power = |e: Expr| pow2(e, exponent.clone());
    parts.push(power(pow2(slope, count.clone())));
    parts.push(power(call1(
      "Gamma",
      plus(vec![Expr::Integer(1), offset, last.clone()]),
    )));
    parts.push(power(run(&pow2(call1("Gamma", first), Expr::Integer(-1)))?));
  }
  if with_index != 1 {
    return None;
  }
  run(&times(parts))
}

/// `Product[c (a k + b)^m …, {k, n, last}]` for a whole number `last` and a
/// symbolic `n`: rising factorials of `last + 1 - n` factors.
fn product_from_symbolic_start(args: &[Expr]) -> Option<Expr> {
  use crate::functions::predicate_ast::is_numeric_q;
  let [body, Expr::List(spec)] = args else {
    return None;
  };
  let [Expr::Identifier(k), start, Expr::Integer(last)] = &spec[..] else {
    return None;
  };
  if is_numeric_q(start)
    || crate::functions::polynomial_ast::contains_var(start, k)
    || !crate::functions::polynomial_ast::contains_var(body, k)
  {
    return None;
  }
  let count = minus2(Expr::Integer(last.checked_add(1)?), start.clone());
  let mut parts = Vec::new();
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(body)
  {
    let (base, exponent) = match &factor {
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Divide,
        left,
        right,
      } if matches!(left.as_ref(), Expr::Integer(1)) => {
        (right.as_ref().clone(), Expr::Integer(-1))
      }
      _ => crate::functions::symbolic_sums::as_power(&factor)
        .unwrap_or_else(|| (factor.clone(), Expr::Integer(1))),
    };
    if !crate::functions::polynomial_ast::contains_var(&factor, k) {
      parts.push(pow2(factor, count.clone()));
      continue;
    }
    if !matches!(exponent, Expr::Integer(_)) {
      return None;
    }
    let (slope, offset) = crate::functions::symbolic_sums::linear(&base, k)?;
    let rising = call(
      "Pochhammer",
      vec![
        plus2(start.clone(), div2(offset, slope.clone())),
        count.clone(),
      ],
    );
    parts.push(pow2(times2(pow2(slope, count.clone()), rising), exponent));
  }
  crate::evaluator::evaluate_expr_to_expr(&times(parts)).ok()
}

/// `Product[1 + b^(c 2^k), {k, lo, hi}]` for a symbolic or infinite `hi`:
/// each factor `1 + u` is `(1 - u^2)/(1 - u)`, `u^2` being the next `u`.
fn doubling_product(args: &[Expr]) -> Option<Expr> {
  use crate::functions::math_ast::try_eval_to_f64;
  let [body, Expr::List(spec)] = args else {
    return None;
  };
  let [Expr::Identifier(k), lo, hi] = spec.as_slice() else {
    return None;
  };
  let endless = crate::functions::calculus_ast::is_infinity(hi);
  if !endless && try_eval_to_f64(hi).is_some() {
    return None;
  }
  let ev = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let terms = crate::functions::polynomial_ast::collect_additive_terms(body);
  let [Expr::Integer(1), u] = &terms[..] else {
    return None;
  };
  let (base, exponent) = crate::functions::symbolic_sums::as_power(u)?;
  if crate::functions::polynomial_ast::contains_var(&base, k)
    || !crate::functions::polynomial_ast::contains_var(&exponent, k)
  {
    return None;
  }
  let at = |e: &Expr, v: &Expr| crate::syntax::substitute_variable(e, k, v);
  let next = at(&exponent, &plus2(id_expr(k), Expr::Integer(1)));
  let twice = times2(Expr::Integer(2), exponent.clone());
  if !matches!(
    ev(&call1("Simplify", minus2(next, twice)))?,
    Expr::Integer(0)
  ) {
    return None;
  }
  // A numeric base keeps the product as written.
  if !endless && try_eval_to_f64(&base).is_some() {
    return None;
  }
  let first = ev(&at(u, lo))?;
  if endless {
    if try_eval_to_f64(&first).is_some_and(|v| v.abs() >= 1.0) {
      return None;
    }
    return ev(&pow2(minus2(Expr::Integer(1), first), Expr::Integer(-1)));
  }
  let last = at(u, &plus2(hi.clone(), Expr::Integer(1)));
  let less = |e: Expr| plus2(Expr::Integer(-1), e);
  ev(&div2(less(last), less(first)))
}

/// Says so when an iterator cannot count from one of its bounds to the other,
/// being complex numbers whose distance is no real multiple of the step
/// (`{n, 1, 2 I}`; `{n, I, I + 3}` and `{n, 0, 3 I, I}` can).
fn reports_complex_bounds(args: &[Expr], head: &str) -> bool {
  use crate::functions::math_ast::try_extract_complex_float;
  use crate::functions::predicate_ast::{is_complex_number, is_numeric_expr};
  let countless = |spec: &&Expr| {
    let Expr::List(items) = spec else {
      return false;
    };
    let (min, max, step) = match items.as_slice() {
      [_, max] => (Expr::Integer(1), max, Expr::Integer(1)),
      [_, min, max] => (min.clone(), max, Expr::Integer(1)),
      [_, min, max, step] => (min.clone(), max, step.clone()),
      _ => return false,
    };
    let bounds = [&min, max, &step];
    if !bounds.iter().any(|b| is_complex_number(b))
      || !bounds
        .iter()
        .all(|b| is_complex_number(b) || is_numeric_expr(b))
    {
      return false;
    }
    let [Some(a), Some(b), Some(d)] = bounds.map(try_extract_complex_float)
    else {
      return false;
    };
    let (re, im) = (b.0 - a.0, b.1 - a.1);
    im * d.0 - re * d.1 != 0.0
  };
  let Some(spec) = args.iter().skip(1).find(countless) else {
    return false;
  };
  // (Reported on both ways the bounds are tried.)
  for _ in 0..2 {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::iterb: Iterator "),
      spec,
      " does not have appropriate bounds.",
    ));
  }
  true
}

/// An iterator of a multiple Sum or Product: a list or a variable. With one
/// of another form (`Sum[i, {i, 3}, 0]`) the whole call stays as written.
fn is_iterator_form(spec: &Expr) -> bool {
  matches!(spec, Expr::List(_) | Expr::Identifier(_))
}

/// What Sum and Product make of their summand before reading the
/// iterators (wolframscript-verified): a sum of 0 is 0 and a product of 1 is
/// 1 whatever the iterators are, and a summand written as a list gives the
/// list of the sums of its elements (`Sum[{1, 2}, 0]` is
/// `{Sum[1, 0], Sum[2, 0]}`) unless a string iterator cannot be localized.
fn trivial_iteration(
  args: &[Expr],
  head: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let [body, specs @ ..] = args else {
    return Ok(None);
  };
  if specs.is_empty() {
    return Ok(None);
  }
  let identity = i128::from(head != "Sum");
  if matches!(body, Expr::Integer(n) if *n == identity) {
    return Ok(Some(Expr::Integer(identity)));
  }
  let Expr::List(items) = body else {
    return Ok(None);
  };
  if specs.iter().any(|spec| match spec {
    Expr::String(_) => true,
    Expr::List(parts) => matches!(parts.first(), Some(Expr::String(_))),
    _ => false,
  }) {
    return Ok(None);
  }
  let mut results = Vec::with_capacity(items.len());
  for item in items {
    let mut call_args = Vec::with_capacity(args.len());
    call_args.push(item.clone());
    call_args.extend_from_slice(specs);
    results.push(if head == "Sum" {
      sum_ast(&call_args)?
    } else {
      product_ast(&call_args)?
    });
  }
  Ok(Some(Expr::List(results.into())))
}

/// What an iterator `{i, min, max, 0}` makes of a `Sum` or `Product`
/// (`head`): the body at `min` when the bounds agree, else the call as
/// written, after the division by the step has reported the zero. `None` for
/// any other iterator.
fn zero_step_iteration(
  head: &str,
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let [body, Expr::List(items)] = args else {
    return Ok(None);
  };
  let [Expr::Identifier(var), min, max, step] = items.as_slice() else {
    return Ok(None);
  };
  let step = crate::evaluator::evaluate_expr_to_expr(step)?;
  // An infinite step leaves the first value alone.
  if crate::functions::math_ast::try_eval_to_f64_with_infinity(&step)
    .is_some_and(f64::is_infinite)
  {
    return crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_index_variable(body, var, min),
    )
    .map(Some);
  }
  let is_zero =
    matches!(&step, Expr::Integer(0)) || matches!(&step, Expr::Real(0.0));
  if !is_zero {
    return Ok(None);
  }
  if let Some((_, value)) = single_value_iterator(items) {
    return crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_index_variable(body, var, &value),
    )
    .map(Some);
  }
  if crate::functions::math_ast::try_eval_to_f64(min).is_some()
    && crate::functions::math_ast::try_eval_to_f64(max).is_some()
  {
    crate::evaluator::evaluate_expr_to_expr(&pow(step, Expr::Integer(-1)))?;
  }
  Ok(Some(unevaluated(head, args)))
}

/// The body of a `Sum` or `Product` at every value `Table` visits for
/// `iter_spec`; `None` when Table cannot iterate it.
fn iteration_terms(
  body: &Expr,
  iter_spec: &Expr,
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  let terms = crate::quietly(|| {
    crate::evaluator::evaluate_function_call_ast(
      "Table",
      &[Expr::Integer(0), iter_spec.clone()],
    )
  })?;
  if !matches!(terms, Expr::List(_)) {
    return Ok(None);
  }
  let terms = crate::evaluator::evaluate_function_call_ast(
    "Table",
    &[body.clone(), iter_spec.clone()],
  )?;
  Ok(match &terms {
    Expr::List(terms) => Some(terms.to_vec()),
    _ => None,
  })
}

/// `Product[body, {var, min, max}]` for a symbolic `max`, where `body` is a
/// polynomial with a root at one of `min`, …, 0, or `c/var^m` with `min < 0`.
fn product_from_nonpositive(
  body: &Expr,
  var: &str,
  min: i128,
  max: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let ev = crate::evaluator::evaluate_expr_to_expr;
  if crate::functions::polynomial_ast::is_polynomial(body, var) {
    for at in min.max(-100)..=0 {
      let value = ev(&crate::syntax::substitute_index_variable(
        body,
        var,
        &Expr::Integer(at),
      ))?;
      if matches!(value, Expr::Integer(0)) {
        return Ok(Some(Expr::Integer(0)));
      }
    }
    return Ok(None);
  }
  if min >= 0 {
    return Ok(None);
  }
  let mut constants = Vec::new();
  let mut power = None;
  // (A held body still has its quotients as written.)
  let (numerator, denominator) =
    crate::functions::polynomial_ast::together::extract_num_den(body);
  let mut factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(
      &numerator,
    );
  factors.retain(|f| !matches!(f, Expr::Integer(1)));
  for factor in crate::functions::polynomial_ast::collect_multiplicative_factors(
    &denominator,
  ) {
    let (base, exponent) = crate::functions::symbolic_sums::as_power(&factor)
      .unwrap_or((factor, Expr::Integer(1)));
    if !matches!(base, Expr::Integer(1)) {
      factors.push(pow2(base, ev(&neg(exponent))?));
    }
  }
  for factor in factors {
    match crate::functions::symbolic_sums::as_power(&factor) {
      Some((Expr::Identifier(ref v), Expr::Integer(m)))
        if v == var && m < 0 =>
      {
        power = Some(m);
      }
      _ if crate::functions::polynomial_ast::contains_var(&factor, var) => {
        return Ok(None);
      }
      _ => constants.push(factor),
    }
  }
  let Some(power) = power else {
    return Ok(None);
  };
  let count = plus2(max.clone(), Expr::Integer(1 - min));
  let rising = call("Pochhammer", vec![Expr::Integer(min), count.clone()]);
  let mut factors = vec![pow2(rising, Expr::Integer(power))];
  if !constants.is_empty() {
    factors.push(pow2(times(constants), count));
  }
  ev(&times(factors)).map(Some)
}

/// The product over `var` from `min` of factors with `(var + c)!`,
/// `Gamma[var + c]` and `Binomial[max, var]` in Barnes G-functions; the
/// product of the other factors has to close as well.
fn product_of_factorials(
  body: &Expr,
  var: &str,
  min: i128,
  max: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::symbolic_sums::{as_power, linear};
  let barnes = |c: i128| call1("BarnesG", plus2(Expr::Integer(c), max.clone()));
  let mut done = Vec::new();
  let mut rest = Vec::new();
  // `BarnesG[c + max]` with its exponent.
  let mut barnes_powers: Vec<(i128, i128)> = Vec::new();
  let body = crate::evaluator::evaluate_expr_to_expr(body)?;
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(&body)
  {
    let (base, exponent) = as_power(&factor)
      .filter(|(_, k)| matches!(k, Expr::Integer(_)))
      .unwrap_or((factor.clone(), Expr::Integer(1)));
    // `Gamma[var + shift]`.
    let shift = match &base {
      Expr::FunctionCall { name, args } if args.len() == 1 => {
        let offset = linear(&args[0], var).and_then(|(slope, offset)| {
          match (slope, offset) {
            (Expr::Integer(1), Expr::Integer(c)) => Some(c),
            _ => None,
          }
        });
        match name.as_str() {
          "Factorial" => offset.map(|c| c + 1),
          "Gamma" => offset,
          _ => None,
        }
      }
      _ => None,
    };
    if let Some(shift) = shift.filter(|s| s + min > 0) {
      let start = call1("BarnesG", Expr::Integer(shift + min));
      done.push(pow2(start, neg(exponent.clone())));
      if let Expr::Integer(k) = exponent {
        barnes_powers.push((shift + 1, k));
      }
      continue;
    }
    if let Expr::FunctionCall { name, args } = &base
      && name == "Binomial"
      && min <= 1
      && let [n, Expr::Identifier(k)] = args.as_slice()
      && k == var
      && crate::evaluator::expr_equal(n, max)
    {
      let gamma = call1("Gamma", plus2(Expr::Integer(1), max.clone()));
      let inner = pow2(gamma, exponent.clone());
      done.push(pow2(inner, max.clone()));
      done.push(pow2(times2(barnes(1), barnes(2)), neg(exponent.clone())));
      continue;
    }
    rest.push(factor);
  }
  if done.is_empty() {
    return Ok(None);
  }
  // `BarnesG[z + 1]/BarnesG[z]` is `Gamma[z]`.
  while let Some(above) = barnes_powers.iter().position(|(_, k)| *k > 0)
    && let Some(below) = barnes_powers.iter().position(|(_, k)| *k < 0)
  {
    let ((a, k), (b, l)) = (barnes_powers[above], barnes_powers[below]);
    let common = k.min(-l);
    for c in a.min(b)..a.max(b) {
      done.push(pow2(
        call1("Gamma", plus2(Expr::Integer(c), max.clone())),
        Expr::Integer(if a > b { common } else { -common }),
      ));
    }
    barnes_powers[above].1 -= common;
    barnes_powers[below].1 += common;
  }
  for (c, k) in barnes_powers {
    done.push(pow2(barnes(c), Expr::Integer(k)));
  }
  if !rest.is_empty() {
    let spec = Expr::List(
      vec![
        Expr::Identifier(var.to_string()),
        Expr::Integer(min),
        max.clone(),
      ]
      .into(),
    );
    let product = product_ast(&[
      crate::evaluator::evaluate_expr_to_expr(&times(rest))?,
      spec,
    ])?;
    if crate::functions::dsolve_tools::mentions_head(&product, "Product") {
      return Ok(None);
    }
    done.push(product);
  }
  crate::evaluator::evaluate_expr_to_expr(&times(done)).map(Some)
}

/// The Dirichlet regularization of the infinite product of `c n^k` or of
/// `a n + b` from `first` on: `c^Zeta[0, q] E^(-k Zeta'[0, q])` with the
/// derivative by the exponent.
fn regularized_product(
  body: &Expr,
  var: &str,
  first: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as ev;
  use crate::functions::polynomial_ast::contains_var;
  let Some(first) = expr_to_i128(first).filter(|n| *n >= 1) else {
    return Ok(None);
  };
  let body = ev(body)?;
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&body);
  let (constants, varying): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(|f| !contains_var(f, var));
  let [factor] = varying.as_slice() else {
    return Ok(None);
  };
  let (base, power) = match crate::functions::symbolic_sums::as_power(factor) {
    Some((b, Expr::Integer(k))) if k > 0 => (b, k),
    Some(_) => return Ok(None),
    None => (factor.clone(), 1),
  };
  let Some((slope, offset)) =
    crate::functions::symbolic_sums::linear(&base, var)
  else {
    return Ok(None);
  };
  let shift = ev(&div2(offset, slope.clone()))?;
  if constants.iter().chain([&slope]).any(|c| {
    !crate::functions::math_ast::try_eval_to_f64(c).is_some_and(|v| v > 0.0)
  }) || crate::functions::math_ast::expr_to_rational(&shift).is_none()
    || ((power > 1 || !constants.is_empty())
      && !matches!(shift, Expr::Integer(0)))
  {
    return Ok(None);
  }
  // The factors are `c (n + q)^k` for `n` from 0 on.
  let start = ev(&plus2(Expr::Integer(first), shift))?;
  let mut scale = constants;
  scale.push(pow2(slope, Expr::Integer(power)));
  let scale = pow2(
    times(scale),
    minus2(div2(Expr::Integer(1), Expr::Integer(2)), start.clone()),
  );
  // `E^(-Zeta'[0, q])` is `Sqrt[2 Pi]/Gamma[q]`, kept as it is from 3 on
  // and between the halves.
  let known = match crate::functions::math_ast::expr_to_rational(&start) {
    Some((q, 1)) => q <= 2,
    Some((_, d)) => d == 2,
    None => false,
  };
  let tail = match &start {
    _ if !known => pow2(
      const_expr("E"),
      neg(Expr::CurriedCall {
        func: Box::new(Expr::CurriedCall {
          func: Box::new(call(
            "Derivative",
            vec![Expr::Integer(1), Expr::Integer(0)],
          )),
          args: vec![id_expr("Zeta")],
        }),
        args: vec![Expr::Integer(0), start.clone()],
      }),
    ),
    _ => div2(
      call1("Sqrt", times2(Expr::Integer(2), const_expr("Pi"))),
      call1("Gamma", start.clone()),
    ),
  };
  ev(&times2(scale, pow2(tail, Expr::Integer(power)))).map(Some)
}

/// [`product_ast`] for a call whose factor already had its index-dependent
/// symbols replaced (see [`sum_ast_expanded`]).
fn product_ast_expanded(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Trailing options are not iterators; none of Product's change the answer
  // here, so they are accepted and dropped.
  {
    let (positional, options) = split_iteration_options(args);
    if !options.is_empty() {
      if positional.len() < 2 {
        return Ok(unevaluated("Product", args));
      }
      if regularization_option(&options).as_deref() == Some("Dirichlet")
        && let [body, Expr::List(spec)] = positional.as_slice()
        && let [Expr::Identifier(var), first, last] = spec.as_slice()
        && crate::functions::calculus_ast::is_infinity(last)
      {
        if let Some(value) = regularized_product(body, var, first)? {
          return Ok(value);
        }
        // (A product that converges has its value.)
        let value = crate::quietly(|| product_ast(&positional))?;
        if !crate::functions::dsolve_tools::mentions_head(&value, "Product") {
          return Ok(value);
        }
        let mut kept = vec![
          crate::evaluator::evaluate_expr_to_expr(body)?,
          positional[1].clone(),
        ];
        kept.extend(options.iter().cloned());
        return Ok(unevaluated("Product", &kept));
      }
      return product_ast(&positional);
    }
  }
  if is_endless_step(args) {
    return Ok(unevaluated("Product", args));
  }
  if let Some(result) = zero_step_iteration("Product", args)? {
    return Ok(result);
  }
  if args.len() == 1 {
    // Product[{a, b, c}] -> a * b * c
    let Expr::List(items) = &args[0] else {
      return Ok(unevaluated("Product", args));
    };

    let mut product = 1.0;
    for item in items {
      if let Some(n) = expr_to_f64(item) {
        product *= n;
      } else {
        return Ok(unevaluated("Product", args));
      }
    }
    return Ok(f64_to_expr(product));
  }

  // Multi-dimensional Product: Product[expr, {i,...}, {j,...}, ...] =>
  // Product[Product[expr, {j,...}], {i,...}] (the rightmost iterator is
  // innermost), mirroring multi-index Sum.
  if args.len() > 2 {
    if args[1..].iter().any(|spec| !is_iterator_form(spec)) {
      return Ok(unevaluated("Product", args));
    }
    // See `outer_iteration_values`: enumerate outermost-first when possible.
    if let Some((var, values)) = outer_iteration_values(&args[1..]) {
      let mut acc = Expr::Integer(1);
      for value in values {
        let mut inner = Vec::with_capacity(args.len() - 1);
        inner.push(crate::syntax::substitute_index_variable(
          &args[0], &var, &value,
        ));
        for spec in &args[2..] {
          inner.push(substitute_into_spec(spec, &var, &value)?);
        }
        let val = product_ast_expanded(&inner)?;
        acc = crate::functions::math_ast::times_ast(&[acc, val])?;
      }
      return Ok(acc);
    }
    let body = &args[0];
    let inner_iter = &args[args.len() - 1];
    let inner_product = product_ast(&[body.clone(), inner_iter.clone()])?;
    if args.len() == 3 {
      return product_ast(&[inner_product, args[1].clone()]);
    }
    let mut new_args = vec![inner_product];
    new_args.extend_from_slice(&args[1..args.len() - 1]);
    return product_ast(&new_args);
  }

  // Indefinite product: Product[f[x], x] is the product of f[k] for k from
  // 1 to x - 1, as wolframscript gives it (`Product[x, x]` is `(-1 + x)!`).
  // One that does not close stays as written.
  if args.len() == 2
    && let Expr::Identifier(var_name) = &args[1]
  {
    let fresh_name = format!("$product_indef_{var_name}_$");
    let fresh = Expr::Identifier(fresh_name.clone());
    let body =
      crate::syntax::substitute_index_variable(&args[0], var_name, &fresh);
    let upper =
      plus(vec![Expr::Integer(-1), Expr::Identifier(var_name.clone())]);
    let spec = Expr::List(vec![fresh, Expr::Integer(1), upper].into());
    let product = product_ast(&[body, spec])?;
    if crate::functions::polynomial_ast::contains_var(&product, &fresh_name) {
      return Ok(unevaluated("Product", args));
    }
    return Ok(product);
  }

  if args.len() == 2 {
    // Product[expr, {i, min, max}] -> multiply expr for each i
    let body = &args[0];
    let iter_spec = &args[1];

    match iter_spec {
      Expr::List(items) if items.len() >= 2 => {
        let var_name = match &items[0] {
          Expr::Identifier(name) => name.clone(),
          _ => {
            return Ok(unevaluated("Product", args));
          }
        };

        // A machine-real start or step makes every iterator value a machine
        // real (`{i, 1., 3}` visits `1., 2., 3.`), exactly the values Table
        // walks: multiply those.
        if items.len() >= 3 {
          let machine = |e: &Expr| {
            matches!(
              crate::evaluator::evaluate_expr_to_expr(e),
              Ok(Expr::Real(_))
            )
          };
          if machine(&items[1]) || items.get(3).is_some_and(machine) {
            // (Table's own complaint about a symbolic end is none of ours.)
            let table = || {
              crate::evaluator::evaluate_function_call_ast(
                "Table",
                &[body.clone(), iter_spec.clone()],
              )
            };
            let numeric = items[1..].iter().all(|e| {
              crate::evaluator::evaluate_expr_to_expr(e).is_ok_and(|v| {
                crate::functions::predicate_ast::is_numeric_q(&v)
              })
            });
            let terms = if numeric {
              table()?
            } else {
              crate::quietly(table)?
            };
            if let Expr::List(terms) = &terms {
              return crate::functions::math_ast::times_ast(terms);
            }
          }
        }

        // Check for list iteration form: {i, list}
        if items.len() == 2 {
          let evaluated_second = iterator_values(
            crate::evaluator::evaluate_expr_to_expr(&items[1])?,
          );
          if let Expr::List(list_items) = &evaluated_second {
            // Product[expr, {i, list}] -> iterate over list elements
            let values = list_items
              .iter()
              .map(|item| {
                crate::evaluator::evaluate_expr_to_expr(
                  &crate::syntax::substitute_index_variable(
                    body, &var_name, item,
                  ),
                )
              })
              .collect::<Result<Vec<_>, _>>()?;
            return crate::evaluator::evaluate_function_call_ast(
              "Times", &values,
            );
          }
        }

        // Check if bounds are numeric
        let bounds = if items.len() == 2 {
          expr_to_i128(&items[1]).map(|max| (1i128, max))
        } else {
          match (expr_to_i128(&items[1]), expr_to_i128(&items[2])) {
            (Some(min), Some(max)) => Some((min, max)),
            _ => None,
          }
        };

        // Bounds a real number of steps apart (`{i, 1/2, 5/2}`, `{i, 3.5}`,
        // `{i, a, a + 3}`) visit the values Table walks.
        if bounds.is_none()
          && let Some(terms) = iteration_terms(body, iter_spec)?
        {
          return crate::evaluator::evaluate_function_call_ast("Times", &terms);
        }

        // A step other than 1 with a symbolic bound: over the index of the
        // value, `i = min + step (j - 1)`.
        if bounds.is_none()
          && let [_, min, max, step] = items.as_slice()
          && !matches!(step, Expr::Integer(1))
        {
          if crate::functions::math_ast::expr_to_rational(step).is_none()
            || matches!(max, Expr::Identifier(s) if s == "Infinity")
          {
            return Ok(unevaluated("Product", args));
          }
          // From a start that is no multiple of the step, the first factor
          // stands apart and the others count from the step after it.
          let last = crate::evaluator::evaluate_expr_to_expr(&call1(
            "Floor",
            div2(minus2(max.clone(), min.clone()), step.clone()),
          ))?;
          if let (Some(first), Some(width)) =
            (expr_to_i128(min), expr_to_i128(step))
            && first > 0
            && width > 1
            && first % width != 0
            && crate::functions::polynomial_ast::is_polynomial(body, &var_name)
          {
            let at = |index: Expr| {
              crate::evaluator::evaluate_expr_to_expr(
                &crate::syntax::substitute_index_variable(
                  body, &var_name, &index,
                ),
              )
            };
            let factor = at(crate::evaluator::evaluate_expr_to_expr(&plus2(
              min.clone(),
              times2(step.clone(), Expr::Identifier(var_name.clone())),
            ))?)?;
            let rest = product_ast(&[
              factor,
              Expr::List(vec![items[0].clone(), last].into()),
            ])?;
            if crate::functions::polynomial_ast::contains_var(&rest, &var_name)
            {
              return Ok(unevaluated("Product", args));
            }
            return crate::evaluator::evaluate_expr_to_expr(&times2(
              at(min.clone())?,
              rest,
            ));
          }
          let count = crate::evaluator::evaluate_expr_to_expr(&call1(
            "Floor",
            call1(
              "Expand",
              div2(
                plus2(minus2(max.clone(), min.clone()), step.clone()),
                step.clone(),
              ),
            ),
          ))?;
          let index = crate::evaluator::evaluate_expr_to_expr(&call1(
            "Expand",
            plus2(
              min.clone(),
              times2(
                step.clone(),
                minus2(Expr::Identifier(var_name.clone()), Expr::Integer(1)),
              ),
            ),
          ))?;
          let factor = crate::evaluator::evaluate_expr_to_expr(
            &crate::syntax::substitute_index_variable(body, &var_name, &index),
          )?;
          let result = product_ast(&[
            factor,
            Expr::List(vec![items[0].clone(), count].into()),
          ])?;
          if crate::functions::polynomial_ast::contains_var(&result, &var_name)
          {
            return Ok(unevaluated("Product", args));
          }
          return Ok(result);
        }

        // If bounds are symbolic, try to compute symbolic product
        if bounds.is_none() {
          let min_concrete = if items.len() == 2 {
            Some(1i128) // {i, n} implies min = 1
          } else {
            expr_to_i128(&items[1])
          };
          let max_concrete = if items.len() == 2 {
            expr_to_i128(&items[1])
          } else {
            expr_to_i128(&items[2])
          };
          let max_expr = if items.len() == 2 {
            &items[1]
          } else {
            &items[2]
          };
          let min_expr = if items.len() == 2 {
            &Expr::Integer(1)
          } else {
            &items[1]
          };

          let max_is_infinity =
            matches!(max_expr, Expr::Identifier(s) if s == "Infinity");

          // Body independent of the iteration variable:
          //   Product[c, {k, min, max}] = c^(max - min + 1)
          if !crate::functions::polynomial_ast::contains_var(body, &var_name)
            && !max_is_infinity
          {
            let count = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
              Expr::Integer(1),
              max_expr.clone(),
              neg(min_expr.clone()),
            ]))?;
            let power = pow2(body.clone(), count);
            return crate::evaluator::evaluate_expr_to_expr(&power);
          }

          // Product[k^p, {k, m, n}] = n!^p/(m - 1)!^p.
          if let Some(min_val) = min_concrete.filter(|m| *m >= 2)
            && !max_is_infinity
            && max_concrete.is_none()
            && let Some((Expr::Identifier(ref base), ref exponent)) =
              crate::functions::symbolic_sums::as_power(body)
            && base == &var_name
            && !crate::functions::polynomial_ast::contains_var(
              exponent, &var_name,
            )
          {
            let power = |e: Expr| pow2(call1("Factorial", e), exponent.clone());
            return crate::evaluator::evaluate_expr_to_expr(&div2(
              power(max_expr.clone()),
              power(Expr::Integer(min_val - 1)),
            ));
          }

          if let Some(min_val) = min_concrete.filter(|m| *m >= 0)
            && !max_is_infinity
            && max_concrete.is_none()
            && let Some(value) =
              product_of_factorials(body, &var_name, min_val, max_expr)?
          {
            return Ok(value);
          }

          // Over 0 the powers of the variable vanish, and `c/k^m` from a
          // negative bound is a rising factorial.
          if let Some(min_val) = min_concrete.filter(|m| *m <= 1)
            && !max_is_infinity
            && max_concrete.is_none()
            && let Some(value) =
              product_from_nonpositive(body, &var_name, min_val, max_expr)?
          {
            return Ok(value);
          }

          // Body is the iteration variable itself: Product[k, {k, ...}]
          // (the closed forms below use Factorial/Pochhammer, which are only
          // valid for a finite upper limit).
          if matches!(body, Expr::Identifier(name) if name == &var_name)
            && !max_is_infinity
          {
            if let Some(min_val) = min_concrete {
              if max_concrete.is_none() {
                // Product[k, {k, concrete_min, symbolic_max}]
                // = max! / (min-1)!
                let n_factorial = call1("Factorial", max_expr.clone());
                if min_val == 1 {
                  return Ok(n_factorial);
                }
                // Compute (min-1)! as a concrete integer
                let mut denom: i128 = 1;
                for j in 2..min_val {
                  denom *= j;
                }
                // (min-1)! == 1 (min <= 2): the product is just max!.
                if denom == 1 {
                  return Ok(n_factorial);
                }
                return Ok(div2(n_factorial, Expr::Integer(denom)));
              }
            } else if max_concrete.is_none() {
              // Product[k, {k, sym_min, sym_max}]
              // = Pochhammer[min, 1 - min + max]
              return crate::evaluator::evaluate_expr_to_expr(&call(
                "Pochhammer",
                vec![
                  min_expr.clone(),
                  // 1 - min + max
                  plus2(
                    minus2(Expr::Integer(1), min_expr.clone()),
                    max_expr.clone(),
                  ),
                ],
              ));
            }
          }

          // Body is var + a (a free of var, a != 0):
          //   Product[k + a, {k, 1, n}] = Pochhammer[1 + a, n].
          // wolframscript prints this as the Gamma ratio Gamma[1+a+n]/Gamma[1+a]
          // for a numeric shift (e.g. Gamma[2+n], Gamma[3+n]/2,
          // (2 Gamma[3/2+n])/Sqrt[Pi]), but keeps Pochhammer for a symbolic
          // shift.
          if min_concrete == Some(1)
            && max_concrete.is_none()
            && !max_is_infinity
            && let Some(a) = linear_shift_of_var(body, &var_name)
          {
            let one_plus_a = crate::evaluator::evaluate_expr_to_expr(&plus2(
              Expr::Integer(1),
              a.clone(),
            ))?;
            let positive_number = match &one_plus_a {
              Expr::Integer(p) => *p >= 1,
              Expr::FunctionCall { name, args }
                if name == "Rational" && args.len() == 2 =>
              {
                matches!((&args[0], &args[1]),
                  (Expr::Integer(num), Expr::Integer(den))
                    if *num > 0 && *den > 0)
              }
              _ => false,
            };
            if positive_number {
              // Gamma[1 + a + n] / Gamma[1 + a]
              let gamma = |arg: Expr| call1("Gamma", arg);
              let result = div2(
                gamma(plus2(one_plus_a.clone(), max_expr.clone())),
                gamma(one_plus_a),
              );
              return crate::evaluator::evaluate_expr_to_expr(&result);
            }
            // A genuinely symbolic shift keeps the Pochhammer form; a
            // non-positive numeric shift falls through (unhandled edge).
            let is_number = matches!(&one_plus_a, Expr::Integer(_))
              || matches!(&one_plus_a,
                Expr::FunctionCall { name, .. } if name == "Rational");
            if !is_number {
              return Ok(call(
                "Pochhammer",
                vec![one_plus_a, max_expr.clone()],
              ));
            }
          }

          // From a later start the first factors are divided out:
          //   Product[k + a, {k, 3, n}]
          //     = Pochhammer[1 + a, n]/((1 + a) (2 + a)).
          if let Some(first @ 2..=20) = min_concrete
            && max_concrete.is_none()
            && !max_is_infinity
            && let Some(a) = linear_shift_of_var(body, &var_name)
            && !crate::functions::predicate_ast::is_numeric_q(&a)
          {
            let one_plus_a = crate::evaluator::evaluate_expr_to_expr(&plus2(
              Expr::Integer(1),
              a.clone(),
            ))?;
            let skipped = times(
              (1..first)
                .map(|k| plus2(Expr::Integer(k), a.clone()))
                .collect(),
            );
            return crate::evaluator::evaluate_expr_to_expr(&div2(
              call("Pochhammer", vec![one_plus_a, max_expr.clone()]),
              skipped,
            ));
          }

          // Rational telescoping product:
          //   Product[(k + a)/(k + b), {k, k0, n}]
          // with integer shifts a, b telescopes to a finite product of linear
          // factors in n. Together the body, split into numerator/denominator,
          // and require each to be a monic linear polynomial `var + integer`.
          // For a > b the result is
          //   Π_{j=b+1}^{a} (n + j) / Π_{j=b+1}^{a} (k0 + j - 1) ;
          // for a < b it is the reciprocal. (`var + a` alone, with a constant
          // denominator, is handled by the linear-shift case above.)
          if let Some(k0) = min_concrete
            && max_concrete.is_none()
            && !max_is_infinity
            && let Some(result) =
              rational_telescoping_product(body, &var_name, max_expr, k0)?
          {
            return Ok(result);
          }

          // Body is c^var: Product[c^i, {i, 1, n}] = c^(n*(1+n)/2)
          // (the closed forms below assume a finite upper limit; an infinite
          // limit must fall through to stay unevaluated like wolframscript).
          if let Some(1) = min_concrete
            && max_concrete.is_none()
            && !max_is_infinity
            && let Expr::BinaryOp {
              op: BinaryOperator::Power,
              left: base,
              right: exp,
            } = body
          {
            if matches!(exp.as_ref(), Expr::Identifier(name) if name == &var_name)
              && !crate::functions::polynomial_ast::contains_var(
                base, &var_name,
              )
            {
              // Product[c^i, {i, 1, n}] = c^((n*(1+n))/2)
              let n = max_expr.clone();
              let exponent = div2(
                times2(n.clone(), plus2(Expr::Integer(1), n)),
                Expr::Integer(2),
              );
              return Ok(pow2(*base.clone(), exponent));
            }

            // Product[i^k, {i, 1, n}] = n!^k
            if matches!(base.as_ref(), Expr::Identifier(name) if name == &var_name)
              && !crate::functions::polynomial_ast::contains_var(exp, &var_name)
            {
              return Ok(pow2(
                call1("Factorial", max_expr.clone()),
                *exp.clone(),
              ));
            }
          }

          // Monomial body c*var^p (p a nonzero integer, c free of var):
          //   Product[c var^p, {k, 1, n}] = c^n * n!^p.
          // wolframscript keeps the bare factorial when c == 1
          // (Product[1/k] -> n!^(-1)) but switches to Gamma[1+n] once a
          // coefficient is present (Product[2 k] -> 2^n Gamma[1+n]).
          if min_concrete == Some(1)
            && max_concrete.is_none()
            && !max_is_infinity
            && crate::functions::polynomial_ast::contains_var(body, &var_name)
            && let Ok(dbody) =
              crate::functions::calculus_ast::differentiate_expr(
                body, &var_name,
              )
          {
            // p = (d body / d var) * var / body — the exponent of a monomial.
            let p_expr = call1(
              "Simplify",
              times(vec![
                dbody,
                Expr::Identifier(var_name.clone()),
                pow(body.clone(), Expr::Integer(-1)),
              ]),
            );
            let p_val = crate::evaluator::evaluate_expr_to_expr(&p_expr).ok();
            if let Some(p) = p_val.as_ref().and_then(expr_to_i128)
              && p != 0
            {
              // c = body with var -> 1.
              let c = crate::evaluator::evaluate_expr_to_expr(
                &crate::syntax::substitute_index_variable(
                  body,
                  &var_name,
                  &Expr::Integer(1),
                ),
              )?;
              if !crate::functions::polynomial_ast::contains_var(&c, &var_name)
              {
                let c_is_one = matches!(&c, Expr::Integer(1));
                let base = if c_is_one || p < 0 {
                  call1("Factorial", max_expr.clone())
                } else {
                  call1("Gamma", plus2(Expr::Integer(1), max_expr.clone()))
                };
                let pow_part = if p == 1 {
                  base
                } else {
                  pow2(base, Expr::Integer(p))
                };
                // Coefficient c^n. wolframscript renders a *unit fraction* 1/b as
                // a denominator power (Product[k/2] -> Gamma[1+n]/2^n), but keeps
                // any other coefficient as c^n (Product[2k/3] -> (2/3)^n Gamma).
                let pow_n = |b: &Expr| pow2(b.clone(), max_expr.clone());
                let unit_fraction_den = match &c {
                  Expr::FunctionCall { name, args }
                    if name == "Rational" && args.len() == 2 =>
                  {
                    match (&args[0], &args[1]) {
                      (Expr::Integer(1), Expr::Integer(b)) => Some(*b),
                      _ => None,
                    }
                  }
                  _ => None,
                };
                let result = if c_is_one {
                  pow_part
                } else if let Some(b) = unit_fraction_den {
                  div2(pow_part, pow_n(&Expr::Integer(b)))
                } else {
                  times(vec![pow_n(&c), pow_part])
                };
                return crate::evaluator::evaluate_expr_to_expr(&result);
              }
            }
          }

          if max_concrete.is_none()
            && let Some(result) =
              crate::functions::symbolic_sums::symbolic_product(
                body, &var_name, min_expr, max_expr,
              )
          {
            return Ok(result);
          }

          // Closed form for the classical infinite product
          //   ∏_{k=1}^∞ (1 + 1/k²) = Sinh[π] / π
          // (the `x = π` case of the Weierstrass factorization
          //   sinh(x)/x = ∏_{k=1}^∞ (1 + x²/(kπ)²)).
          // Recognized when min == 1, max == Infinity, and the body is
          // `1 + 1/var^2` in any of the canonical AST shapes.
          if let Some(1) = min_concrete
            && matches!(max_expr, Expr::Identifier(s) if s == "Infinity")
            && body_is_one_plus_one_over_var_squared(body, &var_name)
          {
            return Ok(div2(call1("Sinh", const_expr("Pi")), const_expr("Pi")));
          }

          // Closed form for ∏_{k=2}^∞ (1 - 1/k⁴) = Sinh[π] / (4 π).
          // Comes from (1 - x²/k²)(1 + x²/k²) at x = 1 over k ≥ 2: the k = 1
          // factor is 0, but starting at k = 2 the residual product is
          // Sinh[π] · sin[π] / π² which is 0/π² = 0 — instead the standard
          // result is obtained by L'Hôpital at x → 1 of the truncated form.
          if let Some(2) = min_concrete
            && matches!(max_expr, Expr::Identifier(s) if s == "Infinity")
            && body_is_one_minus_one_over_var_quartic(body, &var_name)
          {
            return Ok(div2(
              call1("Sinh", const_expr("Pi")),
              times2(Expr::Integer(4), const_expr("Pi")),
            ));
          }

          // Constant body over an infinite range: convergence depends on the
          // value. Π c = 1 for c==1, 0 for a positive c<1 (and c==0), and
          // diverges for |c|>1. A negative c in [-1,0) and any symbolic value
          // are left unevaluated, matching wolframscript.
          if matches!(max_expr, Expr::Identifier(s) if s == "Infinity")
            && !crate::functions::polynomial_ast::contains_var(body, &var_name)
            && let Some(c) =
              explicit_real(&crate::evaluator::evaluate_expr_to_expr(body)?)
          {
            if c == 1.0 {
              return Ok(Expr::Integer(1));
            }
            if (0.0..1.0).contains(&c) {
              return Ok(Expr::Integer(0));
            }
            if !(-1.0..=1.0).contains(&c) {
              crate::emit_message("Product::div: Product does not converge.");
              return Ok(unevaluated("Product", args));
            }
          }

          // Infinite product of a rational function that splits over the
          // integers: Product[(n-1)(n+1)/n^2, {n, 2, Infinity}] = 1/2, etc.
          if let Some(n0) = min_concrete
            && matches!(max_expr, Expr::Identifier(s) if s == "Infinity")
            && let Some(result) =
              infinite_integer_root_product(body, &var_name, n0)?
          {
            return Ok(result);
          }

          // Terms with provable tail behavior: |term| -> Infinity means the
          // product diverges (Product::div, matching wolframscript for n,
          // n^2, Sqrt[n], n/2, -n and 2^n alike), and |term| -> 0 drives
          // the product to 0 (Product[1/n] = 0, Product[2/n] = 0).
          if matches!(max_expr, Expr::Identifier(s) if s == "Infinity")
            && let Some(n0) = min_concrete
            && product_early_terms_clean(body, &var_name, n0)
            && let Some((rate, degree)) = product_growth(body, &var_name)
          {
            let diverges = rate > 0.0 || (rate == 0.0 && degree > 0.0);
            let vanishes = rate < 0.0 || (rate == 0.0 && degree < 0.0);
            if diverges {
              crate::emit_message("Product::div: Product does not converge.");
              return Ok(unevaluated("Product", args));
            }
            if vanishes {
              return Ok(Expr::Integer(0));
            }
          }
          let body = &crate::evaluator::evaluate_expr_to_expr(body)?;
          if max_is_infinity
            && let Some(vanishes) = product_tail(body, &var_name)
          {
            if vanishes {
              return Ok(Expr::Integer(0));
            }
            crate::emit_message("Product::div: Product does not converge.");
          } else if max_is_infinity
            && (has_numeric_power_product(body, &var_name)
              || has_offset_power_product(body, &var_name))
          {
            crate::emit_message("Product::div: Product does not converge.");
          }

          // For other symbolic cases, return unevaluated
          return Ok(call("Product", vec![body.clone(), iter_spec.clone()]));
        }

        let (min, max) = bounds.unwrap();

        let step = match items.get(3) {
          None => 1,
          Some(step) => match expr_to_i128(step) {
            Some(0) => return Ok(unevaluated("Product", args)),
            Some(step) => step,
            // A rational step (`{i, 1, 2, 1/2}`) visits the values Table
            // walks.
            None => {
              return match iteration_terms(body, iter_spec)? {
                Some(terms) => {
                  crate::evaluator::evaluate_function_call_ast("Times", &terms)
                }
                None => Ok(unevaluated("Product", args)),
              };
            }
          },
        };

        // Collect evaluated values for each iteration
        let mut values: Vec<Expr> = Vec::new();
        let mut i = min;
        while (step > 0 && i <= max) || (step < 0 && i >= max) {
          let substituted = crate::syntax::substitute_index_variable(
            body,
            &var_name,
            &Expr::Integer(i),
          );
          let val = crate::evaluator::evaluate_expr_to_expr(&substituted)?;
          values.push(val);
          i += step;
        }

        return crate::evaluator::evaluate_function_call_ast("Times", &values);
      }
      _ => {}
    }
  }

  Ok(unevaluated("Product", args))
}

/// AST-based Sum: sum of list elements or iterator sum.
/// Whether wolframscript's Sum::div message fires for an infinite sum of
/// this term. The provable classes: a term with no iterator dependence
/// (nonzero constant, including a symbolic one — wolframscript treats it
/// as generically nonzero), the bare Log[var] term, and rational-function
/// / fractional-power terms whose asymptotic growth exponent is >= -1
/// (the p-series divergence boundary: 1/n, 1/Sqrt[n], n^(3/2),
/// (n^2+1)/(n^2-1) all message). Exponentials (2^n), oscillating terms
/// ((-1)^n) and Log-mixed terms stay silent — wolframscript is silent for
/// 2^n and Log[n]/n itself.
fn sum_term_provably_divergent(body: &Expr, var: &str) -> bool {
  let evaluated = crate::evaluator::evaluate_expr_to_expr(body)
    .unwrap_or_else(|_| body.clone());
  if !summand_contains_var(&evaluated, var) {
    // Constant term: divergent unless it is exactly zero.
    return !matches!(&evaluated, Expr::Integer(0))
      && !matches!(&evaluated, Expr::Real(r) if *r == 0.0);
  }
  // Bare Log[var], possibly with a nonzero numeric prefactor.
  if let Expr::FunctionCall { name, args } = &evaluated
    && name == "Log"
    && args.len() == 1
    && matches!(&args[0], Expr::Identifier(v) if v == var)
  {
    return true;
  }
  // Combine sums of fractions first so telescoping-style cancellation is
  // visible: 1/n - 1/(n+1) is 1/(n(n+1)) (degree -2, convergent), while
  // the termwise maximum degree would wrongly say -1.
  let combined = crate::evaluator::evaluate_function_call_ast(
    "Together",
    std::slice::from_ref(&evaluated),
  )
  .unwrap_or(evaluated);
  match summand_growth_degree(&combined, var) {
    Some(d) => d >= -1.0,
    None => false,
  }
}

/// Whether the summand mentions the iteration variable.
fn summand_contains_var(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Identifier(name) => name == var,
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(|a| summand_contains_var(a, var))
    }
    Expr::BinaryOp { left, right, .. } => {
      summand_contains_var(left, var) || summand_contains_var(right, var)
    }
    Expr::UnaryOp { operand, .. } => summand_contains_var(operand, var),
    _ => false,
  }
}

/// Asymptotic growth exponent of an algebraic term in `var`: the d with
/// term ~ c*var^d as var -> Infinity. None for anything outside the
/// polynomial/rational/fractional-power class (exponentials with var in
/// the exponent, Log factors, unknown functions of var).
fn summand_growth_degree(expr: &Expr, var: &str) -> Option<f64> {
  if !summand_contains_var(expr, var) {
    // A var-free factor is degree 0 — but reject non-numeric leaves like
    // symbolic parameters only when they are the whole summand (handled
    // by the constant case); as factors they don't change the growth.
    return Some(0.0);
  }
  match expr {
    Expr::Identifier(name) if name == var => Some(1.0),
    Expr::FunctionCall { name, args } if name == "Plus" => args
      .iter()
      .map(|a| summand_growth_degree(a, var))
      .collect::<Option<Vec<_>>>()
      .map(|ds| ds.into_iter().fold(f64::NEG_INFINITY, f64::max)),
    Expr::FunctionCall { name, args } if name == "Times" => args
      .iter()
      .map(|a| summand_growth_degree(a, var))
      .sum::<Option<f64>>(),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      let exp = summand_numeric_value(&args[1])?;
      if summand_contains_var(&args[1], var) {
        return None; // var in the exponent: exponential class
      }
      Some(summand_growth_degree(&args[0], var)? * exp)
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some(summand_growth_degree(&args[0], var)? * 0.5)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => Some(
      summand_growth_degree(left, var)?.max(summand_growth_degree(right, var)?),
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => Some(
      summand_growth_degree(left, var)?.max(summand_growth_degree(right, var)?),
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => Some(
      summand_growth_degree(left, var)? + summand_growth_degree(right, var)?,
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => Some(
      summand_growth_degree(left, var)? - summand_growth_degree(right, var)?,
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if summand_contains_var(right, var) {
        return None;
      }
      let exp = summand_numeric_value(right)?;
      Some(summand_growth_degree(left, var)? * exp)
    }
    Expr::UnaryOp { operand, .. } => summand_growth_degree(operand, var),
    _ => None,
  }
}

/// Numeric value of a var-free exponent (integer or rational).
fn summand_numeric_value(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Integer(n) => Some(*n as f64),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
          Some(*n as f64 / *d as f64)
        }
        _ => None,
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(-summand_numeric_value(operand)?),
    _ => None,
  }
}

/// The first few product terms must be finite, nonzero numerics before
/// the tail analysis may conclude anything (a zero or pole among the
/// early factors changes the story entirely).
fn product_early_terms_clean(body: &Expr, var: &str, n0: i128) -> bool {
  for k in 0..5 {
    let substituted = crate::syntax::substitute_index_variable(
      body,
      var,
      &Expr::Integer(n0 + k),
    );
    let Ok(value) = crate::evaluator::evaluate_expr_to_expr(&substituted)
    else {
      return false;
    };
    match crate::functions::math_ast::n_ast(&[value]) {
      Ok(Expr::Real(r)) if r.is_finite() && r != 0.0 => {}
      Ok(Expr::Integer(i)) if i != 0 => {}
      _ => return false,
    }
  }
  true
}

/// Asymptotic growth of a product term as (exponential rate, algebraic
/// degree): term ~ e^(rate*var) * var^degree. Exponential factors a^var
/// (numeric positive a, exponent linear in var) contribute ln(a)*slope to
/// the rate; polynomial/rational/fractional-power structure contributes
/// to the degree. None for anything else (Log factors, a^n with
/// non-numeric base, unknown functions of var).
fn product_growth(expr: &Expr, var: &str) -> Option<(f64, f64)> {
  if !summand_contains_var(expr, var) {
    return Some((0.0, 0.0));
  }
  match expr {
    Expr::Identifier(name) if name == var => Some((0.0, 1.0)),
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let parts: Vec<(f64, f64)> = args
        .iter()
        .map(|a| product_growth(a, var))
        .collect::<Option<Vec<_>>>()?;
      if parts.iter().any(|(r, _)| *r != 0.0) {
        return None; // mixed exponential sums are out of scope
      }
      Some((
        0.0,
        parts
          .into_iter()
          .map(|(_, d)| d)
          .fold(f64::NEG_INFINITY, f64::max),
      ))
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut rate = 0.0;
      let mut degree = 0.0;
      for a in args {
        let (r, d) = product_growth(a, var)?;
        rate += r;
        degree += d;
      }
      Some((rate, degree))
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      product_growth_power(&args[0], &args[1], var)
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      let (r, d) = product_growth(&args[0], var)?;
      if r != 0.0 {
        return None;
      }
      Some((0.0, d * 0.5))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } => {
      let (rl, dl) = product_growth(left, var)?;
      let (rr, dr) = product_growth(right, var)?;
      if rl != 0.0 || rr != 0.0 {
        return None;
      }
      Some((0.0, dl.max(dr)))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let (rl, dl) = product_growth(left, var)?;
      let (rr, dr) = product_growth(right, var)?;
      Some((rl + rr, dl + dr))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let (rl, dl) = product_growth(left, var)?;
      let (rr, dr) = product_growth(right, var)?;
      Some((rl - rr, dl - dr))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => product_growth_power(left, right, var),
    Expr::UnaryOp { operand, .. } => product_growth(operand, var),
    _ => None,
  }
}

/// Growth of base^exp: a var-free numeric exponent scales the base growth;
/// a positive numeric base with a var-linear exponent is an exponential
/// factor with rate ln(base)*slope.
fn product_growth_power(
  base: &Expr,
  exp: &Expr,
  var: &str,
) -> Option<(f64, f64)> {
  if !summand_contains_var(exp, var) {
    let q = summand_numeric_value(exp)?;
    let (r, d) = product_growth(base, var)?;
    return Some((r * q, d * q));
  }
  if summand_contains_var(base, var) {
    return None; // var in both base and exponent (n^n): out of scope
  }
  let a = summand_numeric_value(base)?;
  if a <= 0.0 {
    return None;
  }
  let slope = linear_slope_in(exp, var)?;
  Some((a.ln() * slope, 0.0))
}

/// The slope k of an expression linear in var (k*var + c with numeric k).
fn linear_slope_in(expr: &Expr, var: &str) -> Option<f64> {
  if !summand_contains_var(expr, var) {
    return Some(0.0);
  }
  match expr {
    Expr::Identifier(name) if name == var => Some(1.0),
    Expr::FunctionCall { name, args } if name == "Plus" => args
      .iter()
      .map(|a| linear_slope_in(a, var))
      .sum::<Option<f64>>(),
    Expr::FunctionCall { name, args } if name == "Times" => {
      // Exactly one var-bearing factor, all others numeric.
      let mut slope: Option<f64> = None;
      let mut coeff = 1.0;
      for a in args {
        if summand_contains_var(a, var) {
          if slope.is_some() {
            return None;
          }
          slope = Some(linear_slope_in(a, var)?);
        } else {
          coeff *= summand_numeric_value(a)?;
        }
      }
      Some(coeff * slope?)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => Some(linear_slope_in(left, var)? + linear_slope_in(right, var)?),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => Some(linear_slope_in(left, var)? - linear_slope_in(right, var)?),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if summand_contains_var(left, var) && summand_contains_var(right, var) {
        return None;
      }
      if summand_contains_var(left, var) {
        Some(linear_slope_in(left, var)? * summand_numeric_value(right)?)
      } else {
        Some(summand_numeric_value(left)? * linear_slope_in(right, var)?)
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(-linear_slope_in(operand, var)?),
    _ => None,
  }
}

/// Split off the trailing options of a `Sum`/`Product` call. Every argument
/// after the summand is either an iterator, which is always a list whose first
/// element is the iteration variable, or an option, which is a rule or a list of
/// them. Without this the iterator machinery took an option for an iterator and
/// mangled the whole result — `Sum[n, {n, 1, 10}, Method -> Automatic]` came out
/// as a ten-term sum of `Sum[k, Method -> Automatic]`.
fn split_iteration_options(args: &[Expr]) -> (Vec<Expr>, Vec<Expr>) {
  let is_rule = |e: &Expr| {
    matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. })
      || matches!(e, Expr::FunctionCall { name, args }
        if (name == "Rule" || name == "RuleDelayed") && args.len() == 2)
  };
  let is_option = |e: &Expr| match e {
    // A list of rules is an option list; an iterator's first element is the
    // iteration variable, never a rule.
    Expr::List(items) => !items.is_empty() && items.iter().all(&is_rule),
    other => is_rule(other),
  };
  let mut positional = Vec::with_capacity(args.len());
  let mut options = Vec::new();
  for arg in args {
    if is_option(arg) {
      match arg {
        Expr::List(items) => options.extend(items.iter().cloned()),
        other => options.push(other.clone()),
      }
    } else {
      positional.push(arg.clone());
    }
  }
  (positional, options)
}

/// The `Regularization` setting of a `Sum` call, if it names one.
fn regularization_option(options: &[Expr]) -> Option<String> {
  options.iter().find_map(|opt| {
    let (pattern, replacement) = match opt {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref()),
      _ => return None,
    };
    if !matches!(pattern, Expr::Identifier(n) if n == "Regularization") {
      return None;
    }
    match replacement {
      Expr::String(s) => Some(s.clone()),
      Expr::Identifier(s) if s == "None" => None,
      _ => None,
    }
  })
}

/// The regularized value of a divergent `Sum[body, {var, from, Infinity}]`.
///
/// Both schemes are linear and are defined on a polynomial summand, so the
/// summand is decomposed into `Σ c_k var^k` and each power replaced by the value
/// its scheme assigns it:
///
/// * `"Dirichlet"` sums `Σ_{n>=1} n^k` as the Dirichlet series it continues,
///   giving `Zeta[-k]`.
/// * `"Abel"` applies to an alternating summand `(-1)^var p[var]`, whose Abel
///   sum is `-eta(-k) = -(1 - 2^(k+1)) Zeta[-k]` per power.
///
/// A starting index other than 1 is corrected for by adding back the terms
/// below it or subtracting the ones above. Anything outside these families —
/// `1/n`, `2^n` — returns `None` and is left unevaluated, as wolframscript
/// leaves it.
fn regularized_infinite_sum(
  body: &Expr,
  var: &str,
  from: i128,
  scheme: &str,
) -> Result<Option<Expr>, InterpreterError> {
  // Abel needs the alternating factor peeled off first; what is left has to be
  // the polynomial part.
  let (polynomial, alternating) = match scheme {
    "Dirichlet" => (body.clone(), false),
    "Abel" => match strip_alternating_factor(body, var) {
      Some(rest) => (rest, true),
      None => return Ok(None),
    },
    _ => return Ok(None),
  };
  // A non-polynomial (`1/n`) has no regularized value here; CoefficientList
  // would complain about it.
  if !crate::functions::polynomial_ast::is_polynomial(&polynomial, var) {
    return Ok(None);
  }
  let coefficients =
    crate::functions::polynomial_ast::coefficient_list_quiet(&[
      polynomial,
      id_expr(var),
    ])?;
  let Expr::List(ref coefficients) = coefficients else {
    return Ok(None);
  };
  // Every coefficient has to be free of the summation variable. Substituting a
  // value for it and seeing whether anything changed is exact, where a substring
  // search on the printed form would trip over a name like `Sin` containing `n`.
  let mentions_var = |e: &Expr| {
    let probe =
      crate::syntax::substitute_index_variable(e, var, &Expr::Integer(0));
    expr_to_string(&probe) != expr_to_string(e)
  };
  if coefficients.iter().any(mentions_var) {
    return Ok(None);
  }
  let mut terms: Vec<Expr> = Vec::with_capacity(coefficients.len());
  for (k, coefficient) in coefficients.iter().enumerate() {
    let zeta = call1("Zeta", Expr::Integer(-(k as i128)));
    // Zeta[1] is a pole, so a 1/n-like term has no regularized value here.
    let value = if alternating {
      // -(1 - 2^(k+1)) Zeta[-k]
      times(vec![
        Expr::Integer(-1),
        plus(vec![Expr::Integer(1), Expr::Integer(-(1i128 << (k + 1)))]),
        zeta,
      ])
    } else {
      zeta
    };
    terms.push(times(vec![coefficient.clone(), value]));
  }
  let canonical = crate::evaluator::evaluate_expr_to_expr(&plus(terms))?;
  // A pole (`Zeta[1]`, from a `1/n` term) leaves `ComplexInfinity` or an
  // unevaluated `Zeta` behind instead of a value; either means the summand is
  // outside the scheme's reach.
  let rendered = expr_to_string(&canonical);
  if rendered.contains("ComplexInfinity")
    || rendered.contains("Indeterminate")
    || rendered.contains("Zeta")
  {
    return Ok(None);
  }
  // The schemes above sum from 1; shift to the requested starting index.
  let mut result = canonical;
  if from < 1 {
    for n in from..1 {
      let term = crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_index_variable(body, var, &Expr::Integer(n)),
      )?;
      result = crate::functions::math_ast::plus_ast(&[result, term])?;
    }
  } else {
    for n in 1..from {
      let term = crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_index_variable(body, var, &Expr::Integer(n)),
      )?;
      let negated = crate::evaluator::evaluate_expr_to_expr(&neg(term))?;
      result = crate::functions::math_ast::plus_ast(&[result, negated])?;
    }
  }
  Ok(Some(result))
}

/// Peel a `(-1)^var` factor off an alternating summand, returning what is left.
fn strip_alternating_factor(body: &Expr, var: &str) -> Option<Expr> {
  let is_alternating = |e: &Expr| -> bool {
    let (base, exponent) = match e {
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
      _ => return false,
    };
    matches!(base, Expr::Integer(-1))
      && matches!(exponent, Expr::Identifier(v) if v == var)
  };
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(body);
  let mut rest: Vec<Expr> = Vec::with_capacity(factors.len());
  let mut found = false;
  for factor in factors {
    if !found && is_alternating(&factor) {
      found = true;
      continue;
    }
    rest.push(factor);
  }
  if !found {
    return None;
  }
  Some(match rest.len() {
    0 => Expr::Integer(1),
    1 => rest.into_iter().next().unwrap(),
    _ => times(rest),
  })
}

/// True for `Indeterminate`, `ComplexInfinity`, `Infinity` (in any of the
/// spellings a negation can leave it in: a bare identifier, `-Infinity` as
/// `UnaryOp[Minus, …]`, or `Times[-1, Infinity]`), or a `DirectedInfinity[…]`
/// — the markers a division or a pole (`1/0`, `PolyGamma[0]`, `Log[0]`, …)
/// evaluates to, rather than raising an `InterpreterError`.
fn is_nonfinite_boundary_value(expr: &Expr) -> bool {
  let is_infinity = |e: &Expr| matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity");
  if is_infinity(expr)
    || matches!(expr, Expr::Identifier(s) if s == "Indeterminate" || s == "ComplexInfinity")
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "DirectedInfinity")
  {
    return true;
  }
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = expr
  {
    return is_infinity(operand);
  }
  let times_args: Option<&[Expr]> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => Some(args),
    _ => None,
  };
  if let Some(args) = times_args
    && args.len() == 2
  {
    return (matches!(&args[0], Expr::Integer(-1)) && is_infinity(&args[1]))
      || (matches!(&args[1], Expr::Integer(-1)) && is_infinity(&args[0]));
  }
  if let Expr::BinaryOp {
    op: BinaryOperator::Times,
    left,
    right,
  } = expr
  {
    return (matches!(left.as_ref(), Expr::Integer(-1)) && is_infinity(right))
      || (matches!(right.as_ref(), Expr::Integer(-1)) && is_infinity(left));
  }
  false
}

/// Rewrite the harmonic-number spelling of an indefinite sum's
/// antidifference into the polygamma spelling wolframscript reports.
///
/// An antidifference is only fixed up to an additive constant, and the two
/// engines pick different ones. Closing `Sum[1/k^s, k]` through the definite
/// sum `Sum[1/j^s, {j, 1, k - 1}]` lands on `HarmonicNumber[k - 1, s]`;
/// wolframscript drops that form's `Zeta[s]` offset (`EulerGamma`, for
/// `s == 1`) and reports the polygamma term alone. For an integer `s >= 1`,
///
///   HarmonicNumber[k-1, s] = Zeta[s] + (-1)^(s+1)/(s-1)! PolyGamma[s-1, k]
///
/// so `Sum[1/k, k]` is `PolyGamma[0, k]`, `Sum[1/k^2, k]` is
/// `-PolyGamma[1, k]`, `Sum[1/k^3, k]` is `PolyGamma[2, k]/2`, and so on.
/// Every `HarmonicNumber[…]` in the result is rewritten, so a scaled summand
/// (`Sum[3/k, k]` → `3 PolyGamma[0, k]`) is normalized too. A symbolic order
/// keeps the harmonic form, which is what wolframscript reports for it
/// (`Sum[1/k^s, k]` → `HarmonicNumber[-1 + k, s]`).
fn harmonic_antidifference_as_polygamma(expr: &Expr, var_name: &str) -> Expr {
  // Highest order rewritten: `(s-1)!` is the coefficient's denominator, so
  // this only has to stay inside i128 — well beyond any order a closed form
  // is asked for in practice.
  const MAX_ORDER: i128 = 20;
  let rewrite = |args: &[Expr]| -> Option<Expr> {
    // The argument must be exactly `var - 1`; anything else is a harmonic
    // number that did not come from this antidifference.
    let shifted = crate::helpers::plus2(
      args.first()?.clone(),
      crate::helpers::minus2(Expr::Integer(1), id_expr(var_name)),
    );
    if !matches!(
      crate::evaluator::evaluate_expr_to_expr(&shifted),
      Ok(Expr::Integer(0))
    ) {
      return None;
    }
    let order = match args.len() {
      1 => 1,
      2 => match &args[1] {
        Expr::Integer(s) if (1..=MAX_ORDER).contains(s) => *s,
        _ => return None,
      },
      _ => return None,
    };
    let factorial: i128 = (1..order).product();
    let coefficient = call(
      "Rational",
      vec![
        Expr::Integer(if order % 2 == 0 { -1 } else { 1 }),
        Expr::Integer(factorial),
      ],
    );
    let polygamma = crate::helpers::call(
      "PolyGamma",
      vec![Expr::Integer(order - 1), id_expr(var_name)],
    );
    crate::evaluator::evaluate_expr_to_expr(&crate::helpers::times2(
      coefficient,
      polygamma,
    ))
    .ok()
  };
  match expr {
    Expr::FunctionCall { name, args } if name == "HarmonicNumber" => {
      rewrite(args).unwrap_or_else(|| expr.clone())
    }
    Expr::FunctionCall { name, args } => call(
      name.as_str(),
      args
        .iter()
        .map(|a| harmonic_antidifference_as_polygamma(a, var_name))
        .collect(),
    ),
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| harmonic_antidifference_as_polygamma(a, var_name))
        .collect(),
    ),
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      harmonic_antidifference_as_polygamma(left, var_name),
      harmonic_antidifference_as_polygamma(right, var_name),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(harmonic_antidifference_as_polygamma(
        operand, var_name,
      )),
    },
    _ => expr.clone(),
  }
}

/// Add all terms of a finite sum with a single `Plus`. Folding them in one at
/// a time re-sorts the growing symbolic sum at every step, which is
/// quadratic for sums with many distinct terms.
fn plus_all(terms: Vec<Expr>) -> Result<Expr, InterpreterError> {
  use crate::functions::math_ast::canonical_polynomial::plain_call_sum_owned;
  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  // Long sums of products of calls are moved into the total, not copied.
  match plain_call_sum_owned(terms) {
    Ok(sum) => Ok(sum),
    Err(terms) => crate::functions::math_ast::plus_ast(&terms),
  }
}

/// The iteration variables of a Sum/Product call's iterator specs.
fn iteration_variable_names(args: &[Expr]) -> Vec<String> {
  args
    .get(1..)
    .unwrap_or_default()
    .iter()
    .filter_map(|spec| match spec {
      Expr::List(items) => match items.first() {
        Some(Expr::Identifier(var)) => Some(var.clone()),
        _ => None,
      },
      _ => None,
    })
    .collect()
}

/// A summand evaluates with its indices bound, so a symbol whose value
/// mentions an index (`r = n^2; Sum[r, {n, 3}]`) means that value. The
/// summand is handled by substituting the indices, which cannot reach into
/// such a symbol: those symbols are replaced by their values first (read
/// with the indices localized, like Block).
fn expand_index_dependent_symbols(args: &[Expr]) -> Option<Vec<Expr>> {
  let vars = iteration_variable_names(args);
  if vars.is_empty() || args.is_empty() {
    return None;
  }
  let mut names = std::collections::HashSet::new();
  crate::syntax::collect_identifier_names(&args[0], &mut names);
  names.retain(|n| !vars.contains(n));
  if names.is_empty() {
    return None;
  }
  use crate::evaluator::symbol_values::{
    restore_symbol_values, take_symbol_values,
  };
  let saved: Vec<_> = vars.iter().map(|v| take_symbol_values(v)).collect();
  let mut replacements: Vec<(String, Expr)> = Vec::new();
  for name in names {
    let has_value = crate::ENV.with(|e| e.borrow().contains_key(&name));
    if !has_value {
      continue;
    }
    let Ok(value) =
      crate::evaluator::evaluate_expr_to_expr(&Expr::Identifier(name.clone()))
    else {
      continue;
    };
    if vars
      .iter()
      .any(|v| crate::functions::polynomial_ast::contains_var(&value, v))
    {
      replacements.push((name, value));
    }
  }
  for values in saved.into_iter().rev() {
    restore_symbol_values(values);
  }
  if replacements.is_empty() {
    return None;
  }
  let mut new_args = args.to_vec();
  for (name, value) in &replacements {
    new_args[0] =
      crate::syntax::substitute_index_variable(&new_args[0], name, value);
  }
  Some(new_args)
}

/// `work` on a multiple sum or product whose inner index has the name of an
/// outer one, `Sum[k, {k, 3}, {k, 4}]`, with the inner one renamed: it hides
/// the outer one in the summand and in later ranges. `None` if no index is
/// repeated or the value still holds the new name.
fn with_distinct_indices(
  args: &[Expr],
  work: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Result<Option<Expr>, InterpreterError> {
  const FRESH: &str = "$woxiInnerIndex";
  let index = |spec: &Expr| match spec {
    Expr::List(items) if items.len() >= 2 => match &items[0] {
      Expr::Identifier(name) => Some(name.clone()),
      _ => None,
    },
    _ => None,
  };
  let Some((at, name)) = (2..args.len()).rev().find_map(|j| {
    let name = index(&args[j])?;
    args[1..j]
      .iter()
      .any(|spec| index(spec).as_ref() == Some(&name))
      .then_some((j, name))
  }) else {
    return Ok(None);
  };
  let fresh_name = format!("{FRESH}{at}");
  let fresh = Expr::Identifier(fresh_name.clone());
  let mut renamed = args.to_vec();
  renamed[0] =
    crate::syntax::substitute_index_variable(&args[0], &name, &fresh);
  if let Expr::List(items) = &args[at] {
    let mut items = items.to_vec();
    items[0] = fresh.clone();
    renamed[at] = Expr::List(items.into());
  }
  for spec in &mut renamed[at + 1..] {
    *spec = crate::syntax::substitute_index_variable(spec, &name, &fresh);
  }
  let value = work(&renamed)?;
  Ok(
    (!crate::functions::polynomial_ast::contains_var(&value, &fresh_name))
      .then_some(value),
  )
}

/// The index, the first value and the end of the only range of a sum that
/// starts at an exact fraction such as 1/2.
fn range_from_fraction(args: &[Expr]) -> Option<(&Expr, &Expr, Expr)> {
  let [_, Expr::List(spec)] = args else {
    return None;
  };
  let [index @ Expr::Identifier(_), start, end] = &spec[..] else {
    return None;
  };
  let (_, denominator) = crate::functions::math_ast::expr_to_rational(start)?;
  if denominator == 1 || crate::syntax::contains_inexact(start) {
    return None;
  }
  let end = crate::evaluator::evaluate_expr_to_expr(end).ok()?;
  Some((index, start, end))
}

/// A sum from a fraction to a symbol has no closed form.
fn is_open_sum_from_fraction(args: &[Expr]) -> bool {
  range_from_fraction(args).is_some_and(|(index, _, end)| {
    !crate::functions::calculus_ast::is_infinity(&end)
      && crate::functions::math_ast::try_eval_to_f64(&end).is_none()
      && matches!(index, Expr::Identifier(name)
        if !crate::functions::calculus_ast::is_constant_wrt(&args[0], name))
  })
}

/// An infinite sum from a fraction on as one over the integers from 0.
fn sum_from_fraction(args: &[Expr]) -> Option<Expr> {
  let (index, start, end) = range_from_fraction(args)?;
  if !crate::functions::calculus_ast::is_infinity(&end) {
    return None;
  }
  let Expr::Identifier(name) = index else {
    return None;
  };
  let shifted = crate::syntax::substitute_index_variable(
    &args[0],
    name,
    &plus2(index.clone(), start.clone()),
  );
  let range = Expr::List(vec![index.clone(), Expr::Integer(0), end].into());
  let value = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call("Sum", vec![shifted, range]))
  })
  .ok()?;
  if crate::functions::dsolve_tools::mentions_head(&value, "Sum") {
    return None;
  }
  // (Values of the zeta function stay next to the terms left out.)
  if crate::syntax::expr_to_string(&value).contains("Pi^") {
    return Some(value);
  }
  crate::evaluator::evaluate_function_call_ast("Together", &[value]).ok()
}

/// The only range of a sum or product in symbolic or broken steps, as one over the
/// number of the steps: `Sum[k, {k, 0, m, s}]` has `Floor[m/s]` of them.
/// `None` where that has no closed form.
fn over_symbolic_steps(head: &str, args: &[Expr]) -> Option<Expr> {
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let [body, Expr::List(spec)] = args else {
    return None;
  };
  let [Expr::Identifier(var), start, end, step] = &spec[..] else {
    return None;
  };
  let [start, end, step] =
    [start, end, step].map(|e| crate::quietly(|| eval(e)).ok());
  let (start, end, step) = (start?, end?, step?);
  // (A broken step to a symbolic end is counted alike.)
  let symbolic = crate::evaluator::has_free_symbols;
  let broken = !matches!(step, Expr::Integer(_))
    && !crate::syntax::contains_inexact(&step)
    && symbolic(&minus2(end.clone(), start.clone()));
  if !(symbolic(&step) || broken)
    || matches!(step, Expr::List(_) | Expr::String(_))
    || crate::functions::calculus_ast::is_infinity(&end)
    || [&start, &end, &step]
      .iter()
      .any(|e| crate::functions::polynomial_ast::contains_var(e, var))
  {
    return None;
  }
  let index = plus2(start.clone(), times2(step.clone(), id_expr(var)));
  let steps = "Global`Steps$";
  let counted = vec![
    crate::syntax::substitute_index_variable(body, var, &index),
    Expr::List(vec![id_expr(var), Expr::Integer(0), id_expr(steps)].into()),
  ];
  let value = crate::quietly(|| eval(&call(head, counted))).ok()?;
  if crate::functions::dsolve_tools::mentions_head(&value, head) {
    return None;
  }
  let count = call1("Floor", div2(minus2(end, start), step));
  eval(&crate::syntax::substitute_variable(&value, steps, &count)).ok()
}

pub fn sum_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Infinite sums are taken from each of several starts, finite ones not.
  if let [body, Expr::List(spec)] = args
    && let [index @ Expr::Identifier(_), Expr::List(starts), end] = &spec[..]
  {
    if !crate::functions::calculus_ast::is_infinity(end) {
      return Ok(unevaluated("Sum", args));
    }
    let mut sums = Vec::with_capacity(starts.len());
    for start in starts {
      let sum = crate::evaluator::evaluate_expr_to_expr(&call(
        "Sum",
        vec![
          body.clone(),
          Expr::List(vec![index.clone(), start.clone(), end.clone()].into()),
        ],
      ))?;
      if crate::functions::dsolve_tools::mentions_head(&sum, "Sum") {
        return Ok(unevaluated("Sum", args));
      }
      sums.push(sum);
    }
    return Ok(Expr::List(sums.into()));
  }
  if let Some(value) = over_symbolic_steps("Sum", args) {
    return Ok(value);
  }
  if let [body, range @ Expr::List(_)] = args
    && let Some(result) = sum_of_powers_of_zero(body, range, args)
  {
    return Ok(result);
  }
  if is_list_over_nothing(args) {
    return Ok(Expr::Integer(0));
  }
  if let Some(whole) = from_infinity("Sum", args) {
    return Ok(whole);
  }
  if let [body, range @ Expr::List(spec)] = args
    && let [Expr::Identifier(n), start, end] = &spec[..]
    && crate::functions::calculus_ast::is_infinity(end)
    && let Ok(body) =
      crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(body))
    && let own = [body, range.clone()]
    && starts_at_pole(&own)
  {
    crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_variable(&own[0], n, start),
    )?;
    return Ok(unevaluated("Sum", &own));
  }
  if passes_through_pole(args) {
    // (An infinite sum goes there without a word.)
    if let [body, Expr::List(spec)] = args
      && let [Expr::Identifier(k), _, end] = &spec[..]
      && crate::functions::calculus_ast::is_infinity(end)
    {
      if sum_term_provably_divergent(body, k) {
        crate::emit_message("Sum::div: Sum does not converge.");
        return Ok(unevaluated(
          "Sum",
          &[
            crate::evaluator::evaluate_expr_to_expr(body)?,
            args[1].clone(),
          ],
        ));
      }
      // (A rational summand meets its pole as it is added up.)
      if summand_growth_degree(body, k).is_none() {
        return Ok(id_expr("ComplexInfinity"));
      }
    }
    return crate::evaluator::evaluate_expr_to_expr(&pow2(
      Expr::Integer(0),
      Expr::Integer(-1),
    ));
  }
  // Nothing adds up to nothing, however often.
  if let [body, Expr::List(spec)] = args
    && let [Expr::Identifier(_), _, end] = &spec[..]
    && crate::functions::calculus_ast::is_infinity(end)
    && matches!(
      crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(body)),
      Ok(Expr::Integer(0))
    )
  {
    return Ok(Expr::Integer(0));
  }
  // What has no value adds up to nothing that converges.
  if let [Expr::Identifier(body), Expr::List(spec)] = args
    && body == "Indeterminate"
    && let [Expr::Identifier(_), _, end] = &spec[..]
    && crate::functions::calculus_ast::is_infinity(end)
  {
    crate::emit_message("Sum::div: Sum does not converge.");
    return Ok(unevaluated("Sum", args));
  }
  if let Some(result) = partial_binomial_sum(args) {
    return Ok(result);
  }
  // From 0 on, the powers `n^s` have a term that is no number.
  if let [body, Expr::List(spec)] = args
    && let [Expr::Identifier(var), Expr::Integer(..=0), end] = &spec[..]
    && crate::functions::calculus_ast::is_infinity(end)
    && let written = crate::evaluator::evaluate_expr_to_expr(body)?
    && let start = &spec[1]
    && (match_symbolic_p_series_exponent(&written, var)?.is_some()
      || match_reciprocal_power(&written, var).is_some())
  {
    // From -1 on that term is all that is left of a symbolic power.
    if matches!(start, Expr::Integer(..=-1)) {
      return crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_index_variable(
          &written,
          var,
          &Expr::Integer(0),
        ),
      );
    }
    let singular = crate::syntax::substitute_index_variable(
      &written,
      var,
      &Expr::Integer(0),
    );
    crate::evaluator::evaluate_expr_to_expr(&singular)?;
    return Ok(unevaluated("Sum", &[written, args[1].clone()]));
  }
  if is_open_sum_from_fraction(args) {
    return Ok(unevaluated("Sum", args));
  }
  let depth = SUM_DEPTH.get();
  if depth == 0 {
    DIVERGENCE_REPORTED.set(false);
  }
  SUM_DEPTH.set(depth + 1);
  let result = sum_ast_nested(args);
  if matches!(&result, Ok(Expr::FunctionCall { name, .. }) if name == "Sum") {
    if let Some(shifted) = sum_from_fraction(args) {
      SUM_DEPTH.set(depth);
      return Ok(shifted);
    }
    report_term_at_zero(args);
  }
  SUM_DEPTH.set(depth);
  result
}

/// `Sum[c x^k Binomial[m, k], {k, from, n}]` up to a symbolic `n` apart from
/// `m`: the whole binomial series without its tail.
fn partial_binomial_sum(args: &[Expr]) -> Option<Expr> {
  use crate::functions::polynomial_ast::contains_var;
  let [body, Expr::List(spec)] = args else {
    return None;
  };
  let [
    Expr::Identifier(k),
    Expr::Integer(from),
    n @ Expr::Identifier(end),
  ] = &spec[..]
  else {
    return None;
  };
  if !(0..=20).contains(from)
    || end == "Infinity"
    || !crate::functions::dsolve_tools::mentions_head(body, "Binomial")
  {
    return None;
  }
  let is_index = |e: &Expr| matches!(e, Expr::Identifier(v) if v == k);
  let ev = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e).ok();
  let mut constant = Vec::new();
  let mut base = Expr::Integer(1);
  let mut order = None;
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(&ev(body)?)
  {
    match &factor {
      Expr::FunctionCall { name, args }
        if name == "Binomial"
          && args.len() == 2
          && order.is_none()
          && is_index(&args[1])
          && !contains_var(&args[0], k) =>
      {
        order = Some(args[0].clone());
      }
      f if !contains_var(f, k) => constant.push(factor.clone()),
      f => {
        let (b, e) = crate::functions::symbolic_sums::as_power(f)?;
        if !is_index(&e)
          || !matches!(base, Expr::Integer(1))
          || !matches!(b, Expr::Identifier(_) | Expr::Integer(-1))
        {
          return None;
        }
        base = b;
      }
    }
  }
  let order = order?;
  if contains_var(&order, end) || contains_var(&base, end) {
    return None;
  }
  if matches!(base, Expr::Integer(-1)) {
    if *from != 0 {
      return None;
    }
    constant.push(pow2(base, n.clone()));
    constant.push(call(
      "Binomial",
      vec![plus2(Expr::Integer(-1), order), n.clone()],
    ));
    return ev(&times(constant));
  }
  let term = |k: Expr| {
    times2(
      pow2(base.clone(), k.clone()),
      call("Binomial", vec![order.clone(), k]),
    )
  };
  let tail = plus2(
    Expr::Integer(-1),
    call(
      "Hypergeometric2F1",
      vec![
        Expr::Integer(1),
        minus2(n.clone(), order.clone()),
        plus2(Expr::Integer(1), n.clone()),
        neg(base.clone()),
      ],
    ),
  );
  let mut terms = vec![
    pow2(plus2(Expr::Integer(1), base.clone()), order.clone()),
    times(vec![Expr::Integer(-1), term(n.clone()), tail]),
  ];
  for k in 0..*from {
    terms.push(neg(term(Expr::Integer(k))));
  }
  constant.push(plus(terms));
  ev(&times(constant))
}

/// A sum from a negative number to a symbolic end that runs over a pole at 0
/// says so.
fn report_term_at_zero(args: &[Expr]) {
  if let [body, Expr::List(spec)] = args
    && let [
      Expr::Identifier(k),
      Expr::Integer(..0),
      end @ Expr::Identifier(_),
    ] = &spec[..]
    && !crate::functions::calculus_ast::is_infinity(end)
    && crate::functions::polynomial_ast::contains_var(body, k)
  {
    let at_zero =
      crate::syntax::substitute_index_variable(body, k, &Expr::Integer(0));
    let value = || crate::evaluator::evaluate_expr_to_expr(&at_zero);
    if matches!(crate::quietly(value), Ok(Expr::Identifier(ref s))
      if s == "ComplexInfinity")
    {
      let _ = value();
    }
  }
}

/// Whether lists are added or multiplied over an empty range of numbers:
/// there is no list to take the shape from.
fn is_list_over_nothing(args: &[Expr]) -> bool {
  use crate::functions::math_ast::try_eval_to_f64;
  let [Expr::List(_), Expr::List(spec)] = args else {
    return false;
  };
  let (low, high) = match &spec[..] {
    [_, high] => (Some(1.0), try_eval_to_f64(high)),
    [_, low, high] => (try_eval_to_f64(low), try_eval_to_f64(high)),
    _ => return false,
  };
  low.zip(high).is_some_and(|(low, high)| high < low)
}

thread_local! {
  /// How many `Sum` calls are being worked out inside each other.
  static SUM_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
  /// Whether the outermost of them has reported that it diverges.
  static DIVERGENCE_REPORTED: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// The sum to infinity of terms with a factor `0^(a n + b)`: they vanish
/// for positive exponents, and the sum stays when it starts with others.
fn sum_of_powers_of_zero(
  body: &Expr,
  range: &Expr,
  args: &[Expr],
) -> Option<Expr> {
  use crate::functions::math_ast::try_eval_to_f64;
  use crate::functions::symbolic_sums::{as_power, linear};
  let Expr::List(items) = range else {
    return None;
  };
  let [Expr::Identifier(var), min, Expr::Identifier(max)] = &items[..] else {
    return None;
  };
  if max != "Infinity" {
    return None;
  }
  let min = try_eval_to_f64(min)?;
  let (numerator, _) =
    crate::functions::polynomial_ast::together::extract_num_den(body);
  let (slope, offset) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(
      &numerator,
    )
    .iter()
    .find_map(|factor| {
      let (base, exponent) = as_power(factor)?;
      let zero = match &base {
        Expr::Integer(0) => true,
        Expr::UnaryOp { operand, .. } => {
          matches!(operand.as_ref(), Expr::Integer(0))
        }
        _ => false,
      };
      zero.then(|| linear(&exponent, var)).flatten()
    })?;
  let (slope, offset) = (try_eval_to_f64(&slope)?, try_eval_to_f64(&offset)?);
  if slope <= 0.0 {
    return None;
  }
  let first = slope * min + offset;
  if first > 0.0 {
    return Some(Expr::Integer(0));
  }
  let shown = crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(body));
  (first < 0.0).then(|| {
    unevaluated(
      "Sum",
      &[shown.unwrap_or_else(|_| body.clone()), args[1].clone()],
    )
  })
}

/// Whether `body` is `c r^k`, which grows without bound on one side of a sum
/// over all integers whatever `r` is.
fn is_geometric(body: &Expr, var: &str) -> bool {
  use crate::functions::symbolic_sums::{as_power, linear};
  let Ok(term) =
    crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(body))
  else {
    return false;
  };
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&term);
  let mut powers = 0;
  for factor in factors.iter().filter(|f| summand_contains_var(f, var)) {
    match as_power(factor) {
      Some((base, exponent))
        if !summand_contains_var(&base, var)
          && linear(&exponent, var).is_some() =>
      {
        powers += 1;
      }
      _ => return false,
    }
  }
  powers > 0
}

/// Says that a sum diverges, once for all the sums it is worked out through.
fn report_divergent_sum() {
  if !DIVERGENCE_REPORTED.replace(true) {
    crate::emit_message("Sum::div: Sum does not converge.");
  }
}

/// Whether the terms of an infinite series are seen not to tend to zero:
/// numeric terms (up to factors and addends free of the index) that are as
/// large far out as they are early on.
fn terms_stay_away_from_zero(body: &Expr, var: &str) -> bool {
  let Ok(term) =
    crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(body))
  else {
    return false;
  };
  // Symbolic addends cannot make up for a term that does not vanish.
  let term = match &term {
    Expr::FunctionCall { name, args } if name == "Plus" => plus(
      args
        .iter()
        .filter(|a| {
          crate::functions::polynomial_ast::contains_var(a, var)
            || crate::functions::predicate_ast::is_numeric_q(a)
        })
        .cloned()
        .collect(),
    ),
    _ => term,
  };
  // Symbolic factors free of the index do not matter.
  let factors = match &term {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    _ => vec![term.clone()],
  };
  let (dependent, _): (Vec<Expr>, Vec<Expr>) = factors
    .into_iter()
    .partition(|f| crate::functions::polynomial_ast::contains_var(f, var));
  if dependent.is_empty() {
    return false;
  }
  // (wolframscript has no word on some series that compare to the harmonic
  // one, nor on those of arc tangents.)
  let logarithm = dependent
    .iter()
    .any(|f| matches!(f, Expr::FunctionCall { name, .. } if name == "Log"));
  let term = times(dependent);
  let mentions =
    |f: &str| crate::functions::dsolve_tools::mentions_head(&term, f);
  if mentions("ArcTan") || mentions("Boole") {
    return false;
  }
  let compared = !logarithm && !mentions("Sin");
  // The largest |a(n)|, the smallest and largest n a(n) of some indices.
  let window = |from: i128| -> Option<(f64, f64, f64)> {
    let (mut size, mut low, mut high) = (0.0_f64, f64::MAX, f64::MIN);
    for n in from..from + 12 {
      let at =
        crate::syntax::substitute_index_variable(&term, var, &Expr::Integer(n));
      let value =
        crate::evaluator::evaluate_function_call_ast("N", &[at]).ok()?;
      let (re, im) =
        crate::functions::math_ast::try_extract_complex_f64(&value)?;
      if re.is_nan() || im.is_nan() {
        return None;
      }
      size = size.max(re.hypot(im));
      let scaled = if im == 0.0 { re * n as f64 } else { 0.0 };
      low = low.min(scaled);
      high = high.max(scaled);
    }
    Some((size, low, high))
  };
  crate::quietly(|| {
    let mut before: Option<(f64, f64, f64)> = None;
    for from in [40, 150, 600] {
      let Some(now) = window(from) else {
        return false;
      };
      if let Some(before) = before {
        // Once the terms overflow they have grown.
        if now.0.is_infinite() {
          return before.0 >= 1.0;
        }
        // Terms of one sign no smaller than some c/n add up to infinity.
        let like_harmonic = compared
          && (before.1 > 0.0 && now.1 >= before.1 * (1.0 - 1e-12)
            || before.2 < 0.0 && now.2 <= before.2 * (1.0 - 1e-12));
        if now.0 == 0.0 || now.0 < 0.98 * before.0 && !like_harmonic {
          return false;
        }
      }
      before = Some(now);
    }
    true
  })
}

/// Whether the terms are `c 0^n` for `n` from a positive integer on.
fn is_sum_of_zero_powers(args: &[Expr]) -> bool {
  let [body, Expr::List(spec)] = args else {
    return false;
  };
  let [Expr::Identifier(var), Expr::Integer(1..), _] = &spec[..] else {
    return false;
  };
  let mut powers = 0;
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(body)
  {
    let (base, exponent) = match &factor {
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
      other => (other, other),
    };
    if matches!(base, Expr::Integer(0))
      && matches!(exponent, Expr::Identifier(e) if e == var)
    {
      powers += 1;
    } else if crate::functions::polynomial_ast::contains_var(&factor, var) {
      return false;
    }
  }
  powers > 0
}

fn sum_ast_nested(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(result) = trivial_iteration(args, "Sum")? {
    return Ok(result);
  }
  if reports_complex_bounds(args, "Sum") {
    return Ok(unevaluated("Sum", args));
  }
  if let Some(value) = with_distinct_indices(args, sum_ast)? {
    return Ok(value);
  }
  if is_sum_of_zero_powers(args) {
    return Ok(Expr::Integer(0));
  }
  // An inexact bound makes no closed form with a symbolic one.
  if let [_, Expr::List(spec)] = args
    && let [_, Expr::Real(_), end] = &spec[..]
    && !matches!(end, Expr::Identifier(s) if s == "Infinity")
    && !crate::functions::predicate_ast::is_numeric_q(end)
    && matches!(end, Expr::Identifier(_))
  {
    return Ok(unevaluated("Sum", args));
  }
  // A series from an inexact bound is the number of the exact one.
  if let [body, Expr::List(spec)] = args
    && let [var, Expr::Real(from), end] = &spec[..]
    && matches!(end, Expr::Identifier(s) if s == "Infinity")
  {
    let exact = crate::evaluator::evaluate_function_call_ast(
      "Rationalize",
      &[Expr::Real(*from), Expr::Integer(0)],
    )?;
    let series = sum_ast(&[
      body.clone(),
      Expr::List(vec![var.clone(), exact, end.clone()].into()),
    ])?;
    if !crate::functions::predicate_ast::is_numeric_q(&series) {
      return Ok(unevaluated("Sum", args));
    }
    // (The zeta function of a machine number for the powers of the index.)
    let first = *from as i128;
    if let Expr::Identifier(var) = var
      && first as f64 == *from
      && (1..100).contains(&first)
      && let Some(s) = match_reciprocal_power(body, var)
      && s >= 2
      && let Expr::Real(zeta) =
        crate::functions::math_ast::zeta_ast(&[Expr::Real(s as f64)])?
    {
      let before: f64 = (1..first).map(|k| (k as f64).powi(-(s as i32))).sum();
      return Ok(Expr::Real(zeta - before));
    }
    return crate::evaluator::evaluate_function_call_ast("N", &[series]);
  }
  if let Some(expanded) = expand_index_dependent_symbols(args) {
    return sum_ast(&expanded);
  }
  sum_ast_expanded(args)
}

/// [`sum_ast`] for a call whose summand already had its index-dependent
/// symbols replaced (see [`expand_index_dependent_symbols`]). The terms of a
/// multiple sum enumerated outermost-first go through here: substituting a
/// concrete index value cannot bring in such a symbol, and looking again
/// would read every symbol of the summand (a large matrix, say) once per
/// term.
fn sum_ast_expanded(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let result = sum_ast_unevaluated_body(args)?;
  // A sum that does not close is all-or-nothing in wolframscript: the call
  // comes back as written — every iterator spec (`{j, n}` stays `{j, n}`) and
  // option in place, even when an inner sum of a multiple Sum did close —
  // with only its summand evaluated, so later rules such as `x -> 0.3` act on
  // the evaluated terms rather than on the held input.
  let (positional, _) = split_iteration_options(args);
  let vars: Option<Vec<String>> = positional
    .get(1..)
    .unwrap_or_default()
    .iter()
    .map(|spec| match spec {
      Expr::List(items) => match items.first() {
        Some(Expr::Identifier(var)) => Some(var.clone()),
        _ => None,
      },
      _ => None,
    })
    .collect();
  let Some(vars) = vars.filter(|vars| !vars.is_empty()) else {
    return Ok(result);
  };
  if !has_sum_over(&result, &vars) {
    return Ok(result);
  }
  // The indices are localized like in Block (a global value of one must not
  // leak in) but keep their own names, which is what messages from the
  // summand quote. Unlike Block, the result is not evaluated again once the
  // global values are back: it is the body of a held Sum.
  use crate::evaluator::symbol_values::{
    restore_symbol_values, take_symbol_values,
  };
  let saved: Vec<_> = vars.iter().map(|var| take_symbol_values(var)).collect();
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&args[0]);
  for values in saved.into_iter().rev() {
    restore_symbol_values(values);
  }
  let mut held = args.to_vec();
  if let Ok(evaluated) = evaluated {
    held[0] = evaluated;
  }
  Ok(call("Sum", held))
}

/// Whether `expr` still contains a `Sum` over one of `vars` — i.e. the sum
/// over those iterators did not close.
fn has_sum_over(expr: &Expr, vars: &[String]) -> bool {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Sum"
        && args.iter().skip(1).any(|spec| {
          matches!(spec, Expr::List(items)
            if matches!(items.first(), Some(Expr::Identifier(v)) if vars.contains(v)))
        }) =>
    {
      true
    }
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| has_sum_over(a, vars))
    }
    Expr::List(items) => items.iter().any(|a| has_sum_over(a, vars)),
    Expr::BinaryOp { left, right, .. } => {
      has_sum_over(left, vars) || has_sum_over(right, vars)
    }
    Expr::UnaryOp { operand, .. } => has_sum_over(operand, vars),
    _ => false,
  }
}

/// `Sum[f[n] KroneckerDelta[a n + b], {n, from, Infinity}]`, which is `f` at
/// the one index where the argument vanishes.
fn sifted_sum(
  body: &Expr,
  var: &str,
  from: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as evaluate;
  use crate::functions::integrate_kernels::linear;
  if !crate::functions::dsolve_tools::mentions_head(body, "KroneckerDelta")
    && !crate::functions::dsolve_tools::mentions_head(body, "DiscreteDelta")
  {
    return Ok(None);
  }
  let from = match from {
    Expr::Integer(n) => Some(*n),
    e if crate::functions::calculus_ast::is_negative_infinity(e) => None,
    _ => return Ok(None),
  };
  let body = evaluate(body)?;
  let mut factors = collect_multiplicative_factors(&body);
  let argument = |f: &Expr| match f {
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      ("KroneckerDelta" | "DiscreteDelta", [x]) => Some(x.clone()),
      ("KroneckerDelta", [x, y]) => Some(minus2(x.clone(), y.clone())),
      _ => None,
    },
    _ => None,
  };
  let Some((at, slope, offset)) =
    factors.iter().enumerate().find_map(|(i, f)| {
      let (slope, offset) = linear(&argument(f)?, var)?;
      Some((i, slope, offset))
    })
  else {
    return Ok(None);
  };
  factors.remove(at);
  let index = evaluate(&div2(neg(offset), slope))?;
  match &index {
    Expr::Integer(n) if from.is_none_or(|from| *n >= from) => {
      let rest =
        crate::syntax::substitute_index_variable(&times(factors), var, &index);
      evaluate(&rest).map(Some)
    }
    Expr::Integer(_) => Ok(Some(Expr::Integer(0))),
    Expr::FunctionCall { name, .. } if name == "Rational" => {
      Ok(Some(Expr::Integer(0)))
    }
    _ => Ok(None),
  }
}

fn sum_ast_unevaluated_body(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    // Sum requires at least 2 arguments
    return Ok(unevaluated("Sum", args));
  }
  // Options are not iterators. Regularization assigns a value to a divergent
  // sum; the rest do not change the answer here and are simply accepted.
  let (positional, options) = split_iteration_options(args);
  if !options.is_empty() {
    if positional.len() < 2 {
      return Ok(unevaluated("Sum", args));
    }
    if let Some(scheme) = regularization_option(&options)
      && let Expr::List(spec) = &positional[1]
      && spec.len() == 3
      && let Expr::Identifier(var) = &spec[0]
      && matches!(&spec[2], Expr::Identifier(s) if s == "Infinity")
      && let Some(from) = expr_to_i128(&spec[1])
      && let Some(value) =
        regularized_infinite_sum(&positional[0], var, from, &scheme)?
    {
      return Ok(value);
    }
    if regularization_option(&options).is_some() {
      // A summand outside the schemes' reach: wolframscript keeps the call.
      return Ok(unevaluated("Sum", args));
    }
    return sum_ast(&positional);
  }

  // `0^n` has no first term to start an infinite sum with.
  if let [body, Expr::List(spec)] = args
    && let [Expr::Identifier(var), Expr::Integer(0), last] = spec.as_slice()
    && crate::functions::calculus_ast::is_infinity(last)
    && crate::functions::polynomial_ast::collect_multiplicative_factors(
      &crate::functions::polynomial_ast::together::extract_num_den(body).0,
    )
    .iter()
    .any(|f| {
      crate::functions::symbolic_sums::as_power(f).is_some_and(|(b, e)| {
        matches!(b, Expr::Integer(0))
          && matches!(&e, Expr::Identifier(i) if i == var)
      })
    })
  {
    crate::evaluator::evaluate_expr_to_expr(&pow2(
      Expr::Integer(0),
      Expr::Integer(0),
    ))?;
    return Ok(unevaluated("Sum", args));
  }

  if is_endless_step(args) {
    return Ok(unevaluated("Sum", args));
  }
  if let Some(result) = zero_step_iteration("Sum", args)? {
    return Ok(result);
  }

  if let [body, Expr::List(spec)] = args
    && let [Expr::Identifier(var), from, to] = &spec[..]
    && matches!(to, Expr::Identifier(s) if s == "Infinity")
    && let Some(result) = sifted_sum(body, var, from)?
  {
    return Ok(result);
  }

  // Indefinite sum: Sum[f[i], i] → ∑_{k=0}^{i-1} f[k] (the antidifference F
  // where F(i+1) - F(i) = f(i), with F(0) = 0).
  // wolframscript: Sum[1, i] = i, Sum[i, i] = ((-1 + i)*i)/2,
  // Sum[i^3, i] = ((-1+i)^2*i^2)/4.
  //
  // Implementation: compute ∑_{k=1}^{i-1} f[k] (the path with proven symbolic
  // support) and add f(0). For f=1 this gives 1 + (i-1) = i; for f=i it gives
  // 0 + i(i-1)/2 = i(i-1)/2.
  if args.len() == 2
    && let Expr::Identifier(var_name) = &args[1]
  {
    // A summand free of the variable is added var times: `Sum[a, x]` is
    // `a*x`.
    if !crate::functions::polynomial_ast::contains_var(&args[0], var_name) {
      return crate::functions::math_ast::times_ast(&[
        crate::evaluator::evaluate_expr_to_expr(&args[0])?,
        args[1].clone(),
      ]);
    }
    if let Some(sum) =
      crate::functions::symbolic_sums::indefinite_sum(&args[0], var_name)
    {
      return Ok(sum);
    }
    let fresh_name = format!("$sum_indef_{var_name}_$");
    let fresh = Expr::Identifier(fresh_name.clone());
    let body_in_fresh =
      crate::syntax::substitute_index_variable(&args[0], var_name, &fresh);
    // Upper bound: var - 1, built as `(-1) + var` for canonical Plus form.
    let upper =
      plus(vec![Expr::Integer(-1), Expr::Identifier(var_name.clone())]);
    let iter_spec =
      Expr::List(vec![fresh.clone(), Expr::Integer(1), upper].into());
    let inner_sum_raw = sum_ast(&[body_in_fresh, iter_spec])?;
    // `inner_sum_raw` may not have closed to a value (e.g. `PolyGamma`/`Sin`
    // have no Sum handling at all), in which case it still holds the fresh
    // dummy — as both the summand's argument and, inside the held
    // `Sum[…]`'s own iterator spec, the bound variable name. Substituting
    // the dummy back to the caller's variable in that case would let the
    // bound variable shadow the free occurrence in its own upper bound
    // (`Sum[f[k], {k, 1, -1 + k}]`), which is ill-formed — so hand back the
    // original call unevaluated instead of a broken partial rewrite.
    if crate::functions::polynomial_ast::contains_var(
      &inner_sum_raw,
      &fresh_name,
    ) {
      return Ok(unevaluated("Sum", args));
    }
    let inner_sum = crate::syntax::substitute_index_variable(
      &inner_sum_raw,
      &fresh_name,
      &Expr::Identifier(var_name.clone()),
    );
    let inner_sum = harmonic_antidifference_as_polygamma(&inner_sum, var_name);
    // Evaluate f(0). A summand with a genuine pole at 0 (`1/k`,
    // `PolyGamma[k]`, …) makes this boundary term non-finite even though
    // the antidifference itself is perfectly well defined there (e.g.
    // `Sum[1/i, i]` closes to `PolyGamma[0, i]`, matching wolframscript,
    // which is exactly `inner_sum` alone) — so a non-finite f(0) is dropped
    // rather than poisoning the whole result through `Plus`.
    let f_at_zero = crate::syntax::substitute_index_variable(
      &args[0],
      var_name,
      &Expr::Integer(0),
    );
    // A pole at 0 is only probed here, so its `Infinity::indet`/`Power::infy`
    // message is not one wolframscript reports.
    crate::push_quiet();
    let f_at_zero_eval = crate::evaluator::evaluate_expr_to_expr(&f_at_zero);
    crate::pop_quiet();
    let f_at_zero_eval = f_at_zero_eval?;
    if is_nonfinite_boundary_value(&f_at_zero_eval) {
      return Ok(inner_sum);
    }
    return crate::functions::math_ast::plus_ast(&[f_at_zero_eval, inner_sum]);
  }

  // Multi-dimensional Sum: Sum[expr, {i,...}, {j,...}, ...] => Sum[Sum[expr, {j,...}], {i,...}]
  if args.len() > 2 {
    if args[1..].iter().any(|spec| !is_iterator_form(spec)) {
      return Ok(unevaluated("Sum", args));
    }
    // Enumerate outermost-first when possible (see `outer_iteration_values`),
    // matching Wolfram's `HoldAll` substitution order.
    if let Some((var, values)) = outer_iteration_values(&args[1..]) {
      let mut terms = Vec::with_capacity(values.len());
      for value in values {
        let mut inner = Vec::with_capacity(args.len() - 1);
        inner.push(crate::syntax::substitute_index_variable(
          &args[0], &var, &value,
        ));
        for spec in &args[2..] {
          inner.push(substitute_into_spec(spec, &var, &value)?);
        }
        terms.push(sum_ast_expanded(&inner)?);
      }
      return plus_all(terms);
    }
    // Evaluate innermost sum first (last iterator), then wrap outward
    let body = &args[0];
    let inner_iter = &args[args.len() - 1];
    let inner_sum = sum_ast(&[body.clone(), inner_iter.clone()])?;
    if args.len() == 3 {
      return sum_ast(&[inner_sum, args[1].clone()]);
    }
    let mut new_args = vec![inner_sum];
    new_args.extend_from_slice(&args[1..args.len() - 1]);
    return sum_ast(&new_args);
  }

  // Sum[expr, {i, min, max}] or variants
  let body = &args[0];
  let iter_spec = &args[1];

  match iter_spec {
    Expr::List(items) if items.len() >= 2 => {
      let var_name = match &items[0] {
        Expr::Identifier(name) => name.clone(),
        _ => {
          return Ok(unevaluated("Sum", args));
        }
      };

      // A machine-real start or step over a finite range makes every
      // iterator value a machine real (`{i, 1, 3, 1.}` visits `1., 2., 3.`),
      // exactly the values Table walks: add those.
      if items.len() >= 3 {
        let machine = |e: &Expr| {
          matches!(
            crate::evaluator::evaluate_expr_to_expr(e),
            Ok(Expr::Real(_))
          )
        };
        let finite_max = crate::evaluator::evaluate_expr_to_expr(&items[2])
          .ok()
          .and_then(|m| crate::functions::math_ast::try_eval_to_f64(&m))
          .is_some_and(f64::is_finite);
        if finite_max
          && (machine(&items[1]) || items.get(3).is_some_and(machine))
        {
          let terms = crate::evaluator::evaluate_function_call_ast(
            "Table",
            &[body.clone(), iter_spec.clone()],
          )?;
          if let Expr::List(terms) = &terms {
            return crate::functions::math_ast::plus_ast(terms);
          }
        }
      }

      // Check for list iteration form: {i, list}
      if items.len() == 2 {
        let evaluated_second =
          iterator_values(crate::evaluator::evaluate_expr_to_expr(&items[1])?);
        if let Expr::List(list_items) = &evaluated_second {
          // Sum[expr, {i, {v1, v2, ...}}] -> iterate over list elements
          let mut terms = Vec::with_capacity(list_items.len());
          for item in list_items {
            let substituted =
              crate::syntax::substitute_index_variable(body, &var_name, item);
            terms.push(crate::evaluator::evaluate_expr_to_expr(&substituted)?);
          }
          return plus_all(terms);
        }
      }

      // Short form `Sum[expr, {i, max}]` is sugar for `Sum[expr, {i, 1, max}]`.
      // Forward to the 3-element form so symbolic / Infinity bounds work.
      if items.len() == 2 {
        let new_iter = Expr::List(
          vec![items[0].clone(), Expr::Integer(1), items[1].clone()].into(),
        );
        return sum_ast(&[body.clone(), new_iter]);
      }

      // Non-integer bounds or step, e.g. {k, 0.5, 2, 0.5} or {k, 0, 1, 1/4}:
      // the iterator values are exactly those of `Range`.
      if items.len() == 4
        && !matches!(&items[2], Expr::Identifier(s) if s == "Infinity")
        && (expr_to_i128(&items[1]).is_none()
          || expr_to_i128(&items[2]).is_none()
          || expr_to_i128(&items[3]).is_none())
        // A symbolic bound is no Range: that would only report Range::range.
        && items[1..4]
          .iter()
          .all(|b| crate::functions::math_ast::try_eval_to_f64(b).is_some())
        && let Ok(range) = super::range_ast(&[
          items[1].clone(),
          items[2].clone(),
          items[3].clone(),
        ])
        && let Expr::List(values) = &range
      {
        let mut terms = Vec::with_capacity(values.len());
        for value in values {
          let substituted =
            crate::syntax::substitute_index_variable(body, &var_name, value);
          terms.push(crate::evaluator::evaluate_expr_to_expr(&substituted)?);
        }
        return plus_all(terms);
      }

      // Infinite range with an explicit integer step, {i, min, Infinity, s}:
      // the unit step is the plain infinite sum, and a larger step reindexes
      // i = min + s j over {j, 0, Infinity}.
      if items.len() == 4
        && matches!(&items[2], Expr::Identifier(s) if s == "Infinity")
        && let (Some(min), Some(step)) =
          (expr_to_i128(&items[1]), expr_to_i128(&items[3]))
        && step >= 1
      {
        let iter = |lo: i128, v: Expr| {
          Expr::List(crate::ExprList::from(vec![
            Expr::Identifier(var_name.clone()),
            Expr::Integer(lo),
            v,
          ]))
        };
        let inf = Expr::Identifier("Infinity".to_string());
        if step == 1 {
          return sum_ast(&[body.clone(), iter(min, inf)]);
        }
        if let Some(result) =
          try_stepped_power_series(body, &var_name, min, step)?
        {
          return Ok(result);
        }
        let scaled =
          times2(Expr::Integer(step), Expr::Identifier(var_name.clone()));
        // First as i = r + s j with r = min mod s, so a step that divides
        // the lower bound reads as the plain series in s j
        // (`Sum[x^n/n, {n, 2, Infinity, 2}]` is the one in x^(2 j)/(2 j)).
        let r = min.rem_euclid(step);
        let residue_index = if r == 0 {
          scaled.clone()
        } else {
          plus2(Expr::Integer(r), scaled.clone())
        };
        let residue_form = crate::syntax::substitute_index_variable(
          body,
          &var_name,
          &residue_index,
        );
        let result =
          sum_ast(&[residue_form, iter((min - r) / step, inf.clone())])?;
        if !matches!(&result, Expr::FunctionCall { name, .. } if name == "Sum")
        {
          return Ok(result);
        }
        let index = plus2(Expr::Integer(min), scaled);
        let reindexed =
          crate::syntax::substitute_index_variable(body, &var_name, &index);
        let result = sum_ast(&[reindexed.clone(), iter(0, inf.clone())])?;
        // Keep the original form when the reindexed series has no closed form.
        if matches!(&result, Expr::FunctionCall { name, .. } if name == "Sum") {
          return Ok(unevaluated("Sum", args));
        }
        return Ok(result);
      }

      // A sum from -Infinity runs over the negated index from the other end.
      if items.len() == 3
        && crate::functions::math_ast::is_neg_infinity(&items[1])
        && !matches!(&items[2], Expr::Identifier(s) if s == "Infinity")
      {
        let negate = |e: Expr| times2(Expr::Integer(-1), e);
        let reflected = crate::syntax::substitute_index_variable(
          body,
          &var_name,
          &negate(id_expr(&var_name)),
        );
        let result = sum_ast(&[
          reflected,
          Expr::List(
            vec![
              items[0].clone(),
              crate::evaluator::evaluate_expr_to_expr(&negate(
                items[2].clone(),
              ))?,
              id_expr("Infinity"),
            ]
            .into(),
          ),
        ])?;
        return Ok(if has_sum_over(&result, std::slice::from_ref(&var_name)) {
          unevaluated("Sum", args)
        } else {
          result
        });
      }

      // Check for infinite sum: {i, min, Infinity}
      if items.len() == 3
        && let Expr::Identifier(s) = &items[2]
        && s == "Infinity"
      {
        // No closed form of a series is its value where the terms do not
        // vanish (`Sum[I^n, {n, 0, Infinity}]`).
        if terms_stay_away_from_zero(body, &var_name) {
          report_divergent_sum();
          return Ok(unevaluated("Sum", args));
        }
        // The closed forms below are for an integer lower bound; a symbolic
        // or infinite one (a bilateral sum from -Infinity) is not the sum
        // from 1.
        let min_int = expr_to_i128(&items[1]);
        if let Some(min_val) = min_int
          && let Some(result) = try_infinite_sum(body, &var_name, min_val)?
        {
          return over_one_denominator(result, body, &var_name);
        }
        // The held body may use user-defined functions of the index, e.g.
        // c[2, n] with c[2, n_] := 1/n!; retry on its evaluated form.
        if let Some(min_val) = min_int
          && let Ok(evaluated) = crate::evaluator::evaluate_expr_to_expr(body)
          && crate::syntax::expr_to_string(&evaluated)
            != crate::syntax::expr_to_string(body)
          && let Some(result) =
            try_infinite_sum(&evaluated, &var_name, min_val)?
        {
          return over_one_denominator(result, body, &var_name);
        }
        if min_int.is_none()
          && let Some(tail) = power_series_tail(body, &var_name, &items[1])
        {
          return Ok(tail);
        }
        if let Some(result) = crate::functions::symbolic_sums::infinite_sum(
          body, &var_name, &items[1],
        ) {
          return over_one_denominator(result, body, &var_name);
        }
        // Sum of an exact zero term is 0 (wolframscript agrees).
        if matches!(
          crate::evaluator::evaluate_expr_to_expr(body),
          Ok(Expr::Integer(0))
        ) {
          return Ok(Expr::Integer(0));
        }
        // From any other lower bound: over the distance to it, where that
        // has a closed form.
        if min_int.is_none()
          && !crate::functions::math_ast::is_neg_infinity(&items[1])
          && let Some(result) =
            sum_from_offset(body, &var_name, &items[1], &Expr::Integer(1))?
        {
          return Ok(result);
        }
        // Could not evaluate symbolically. wolframscript proves many of
        // these divergent and says so before leaving the sum unevaluated.
        // (A term that is switched off somewhere may leave a finite sum.)
        if !crate::functions::dsolve_tools::mentions_head(body, "Boole")
          && (sum_term_provably_divergent(body, &var_name)
            || crate::functions::math_ast::is_neg_infinity(&items[1])
              && is_geometric(body, &var_name))
        {
          report_divergent_sum();
        }
        return Ok(unevaluated("Sum", args));
      }

      // Fast path: Sum[Factorial[var], {var, min, max(, step)}] with integer
      // bounds, min >= 0, step >= 1. Uses a running product so each factorial
      // is built incrementally instead of recomputed from scratch.
      if (items.len() == 3 || items.len() == 4)
        && let Expr::FunctionCall {
          name: fname,
          args: fargs,
        } = body
        && fname == "Factorial"
        && fargs.len() == 1
        && matches!(&fargs[0], Expr::Identifier(fv) if fv == &var_name)
      {
        let min_int = expr_to_i128(&items[1]);
        let max_int = expr_to_i128(&items[2]);
        let step_int = if items.len() == 4 {
          expr_to_i128(&items[3])
        } else {
          Some(1)
        };
        if let (Some(min), Some(max), Some(step)) = (min_int, max_int, step_int)
          && step >= 1
          && min >= 0
          && max >= min
        {
          let mut fact = BigInt::from(1);
          for k in 2..=min {
            fact *= BigInt::from(k);
          }
          let mut sum = BigInt::from(0);
          let mut i = min;
          while i <= max {
            sum += &fact;
            for s in 1..=step {
              let next = i + s;
              if next >= 2 {
                fact *= BigInt::from(next);
              }
            }
            i += step;
          }
          return Ok(crate::functions::math_ast::bigint_to_expr(sum));
        }
      }

      // {i, a, b, s} with symbolic bounds or step: reindex as i = a + s j
      // over {j, 0, (b - a)/s}, which the unit-step symbolic machinery
      // handles. Only done when the trip count simplifies to a
      // division-free expression, i.e. the step divides the span.
      if items.len() == 4
        && (expr_to_i128(&items[1]).is_none()
          || expr_to_i128(&items[2]).is_none()
          || expr_to_i128(&items[3]).is_none())
        && !matches!(expr_to_i128(&items[3]), Some(0))
        && matches!(&items[2], Expr::Identifier(s) if s == "Infinity")
      {
        return Ok(
          match sum_from_offset(body, &var_name, &items[1], &items[3])? {
            Some(result) => result,
            None => unevaluated("Sum", args),
          },
        );
      }
      if items.len() == 4
        && (expr_to_i128(&items[1]).is_none()
          || expr_to_i128(&items[2]).is_none()
          || expr_to_i128(&items[3]).is_none())
        && !matches!(expr_to_i128(&items[3]), Some(0))
        && (crate::functions::math_ast::try_eval_to_f64(&items[1]).is_none()
          || expr_to_i128(&items[1]).is_some())
      {
        let (a, b, s) = (&items[1], &items[2], &items[3]);
        let span = crate::evaluator::evaluate_expr_to_expr(&div2(
          minus2(b.clone(), a.clone()),
          s.clone(),
        ))?;
        // A concrete step that need not divide the span makes the last index
        // value a + s Floor[(b - a)/s] (`Sum[k^i, {i, 0, n, 2}]`).
        let span = if crate::syntax::expr_to_string(&span).contains('/')
          && expr_to_i128(s).is_some_and(|s| s >= 2)
        {
          crate::evaluator::evaluate_expr_to_expr(&call1("Floor", span))?
        } else {
          span
        };
        if !crate::syntax::expr_to_string(&span).contains('/')
          || matches!(&span, Expr::FunctionCall { name, .. } if name == "Floor")
        {
          let index = plus2(
            a.clone(),
            times2(s.clone(), Expr::Identifier(var_name.clone())),
          );
          let reindexed =
            crate::syntax::substitute_index_variable(body, &var_name, &index);
          let result = sum_ast(&[
            reindexed,
            Expr::List(crate::ExprList::from(vec![
              Expr::Identifier(var_name.clone()),
              Expr::Integer(0),
              span,
            ])),
          ])?;
          // An open reindexed sum hands back the call as written.
          if has_sum_over(&result, std::slice::from_ref(&var_name)) {
            return Ok(unevaluated("Sum", args));
          }
          return Ok(result);
        }
      }

      // Try real-valued iteration when bounds are numeric but not integers
      if items.len() == 3 {
        let min_int = expr_to_i128(&items[1]);
        let max_int = expr_to_i128(&items[2]);
        if min_int.is_none() || max_int.is_none() {
          // Numeric bounds: the values Table walks.
          let numeric =
            |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e).is_some();
          if numeric(&items[1])
            && numeric(&items[2])
            && let Some(terms) = iteration_terms(body, &args[1])?
          {
            return plus_all(terms);
          }
        }
      }

      // Try iterating when the difference between bounds is real
      // (handles complex bounds like {k, I, I+1})
      if items.len() == 3 {
        let diff = crate::functions::math_ast::plus_ast(&[
          items[2].clone(),
          neg1(items[1].clone()),
        ]);
        if let Ok(diff_expr) = diff {
          let diff_eval = crate::evaluator::evaluate_expr_to_expr(&diff_expr);
          // A machine bound leaves an inexact zero imaginary part
          // (`(1.5 + 1.*I) - I` is `1.5 + 0.*I`); the span is still real.
          if let Ok(ref de) = diff_eval
            && let Some(range) = crate::functions::math_ast::try_eval_to_f64(de)
              .or_else(|| {
                crate::functions::math_ast::try_extract_complex_float(de)
                  .filter(|&(_, im)| im == 0.0)
                  .map(|(re, _)| re)
              })
            && (0.0..10000.0).contains(&range)
          {
            let n_iters = range.floor() as i128 + 1;
            let min_eval = crate::evaluator::evaluate_expr_to_expr(&items[1])?;
            let mut terms = Vec::with_capacity(n_iters as usize);
            for j in 0..n_iters {
              let iter_val = if j == 0 {
                min_eval.clone()
              } else {
                crate::evaluator::evaluate_expr_to_expr(&plus2(
                  min_eval.clone(),
                  Expr::Integer(j),
                ))?
              };
              let substituted = crate::syntax::substitute_index_variable(
                body, &var_name, &iter_val,
              );
              terms
                .push(crate::evaluator::evaluate_expr_to_expr(&substituted)?);
            }
            return plus_all(terms);
          }
        }
      }

      // Try symbolic Sum when bounds are not both concrete integers
      if items.len() == 3 {
        let min_concrete = expr_to_i128(&items[1]);
        let max_concrete = expr_to_i128(&items[2]);
        if min_concrete.is_none() || max_concrete.is_none() {
          if let Some(result) = crate::functions::symbolic_sums::finite_sum(
            body, &var_name, &items[1], &items[2],
          ) {
            return Ok(result);
          }
          if let Some(result) = try_symbolic_sum(
            body,
            &var_name,
            &items[1],
            &items[2],
            min_concrete,
          )? {
            // Evaluate to simplify the symbolic result
            return crate::evaluator::evaluate_expr_to_expr(&result);
          }
          if let Some(result) = crate::functions::symbolic_sums::termwise_sum(
            body, &var_name, &items[1], &items[2],
          ) {
            return Ok(result);
          }
          return Ok(unevaluated("Sum", args));
        }
      }

      // Extract min, max, step
      let (min, max, step) = if items.len() == 2 {
        let max_val = expr_to_i128(&items[1]).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "Sum: iterator bounds must be integers".into(),
          )
        })?;
        (1i128, max_val, 1i128)
      } else if items.len() == 3 {
        let min_val = expr_to_i128(&items[1]).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "Sum: iterator bounds must be integers".into(),
          )
        })?;
        let max_val = expr_to_i128(&items[2]).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "Sum: iterator bounds must be integers".into(),
          )
        })?;
        (min_val, max_val, 1i128)
      } else {
        // items.len() == 4: {i, min, max, step}
        if expr_to_i128(&items[1]).is_none()
          || expr_to_i128(&items[2]).is_none()
          || expr_to_i128(&items[3]).is_none()
        {
          return Ok(unevaluated("Sum", args));
        }
        let min_val = expr_to_i128(&items[1]).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "Sum: iterator bounds must be integers".into(),
          )
        })?;
        let max_val = expr_to_i128(&items[2]).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "Sum: iterator bounds must be integers".into(),
          )
        })?;
        let step_val = expr_to_i128(&items[3]).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "Sum: step must be an integer".into(),
          )
        })?;
        if step_val == 0 {
          return Err(InterpreterError::EvaluationError(
            "Sum: step cannot be zero".into(),
          ));
        }
        (min_val, max_val, step_val)
      };

      // Closed-form fast paths to avoid pathological iteration for large
      // bounds (e.g. Sum[k, {k, 3, 10^20-1, 3}]).
      let n_terms: Option<i128> = if step > 0 && max >= min {
        Some((max - min) / step + 1)
      } else if step < 0 && max <= min {
        Some((min - max) / (-step) + 1)
      } else if min == max {
        Some(1)
      } else {
        // Empty sum
        Some(0)
      };
      if let Some(n) = n_terms {
        if n == 0 {
          return Ok(Expr::Integer(0));
        }
        // Sum[c, {k, ...}] when body doesn't reference k: c * n_terms.
        if !crate::functions::polynomial_ast::contains_var(body, &var_name) {
          let val = crate::evaluator::evaluate_expr_to_expr(body)?;
          return crate::functions::math_ast::times_ast(&[
            val,
            Expr::Integer(n),
          ]);
        }
        // Sum[k, {k, a, b, c}] = n_terms * (first + last) / 2.
        if matches!(body, Expr::Identifier(name) if name == &var_name) {
          let last = min + step * (n - 1);
          let sum_num =
            BigInt::from(n) * (BigInt::from(min) + BigInt::from(last));
          let sum = sum_num / BigInt::from(2);
          return Ok(crate::functions::math_ast::bigint_to_expr(sum));
        }
      }

      let mut terms = Vec::new();
      let mut i = min;
      while if step > 0 { i <= max } else { i >= max } {
        let substituted = crate::syntax::substitute_index_variable(
          body,
          &var_name,
          &Expr::Integer(i),
        );
        terms.push(crate::evaluator::evaluate_expr_to_expr(&substituted)?);
        i += step;
      }
      return plus_all(terms);
    }
    _ => {}
  }

  Ok(unevaluated("Sum", args))
}

/// The exponent `s` of a monomial `var^s` in the summation variable, with a
/// bare `var` read as `s = 1`. `None` when `f` is not a power of `var` with
/// a concrete integer exponent.
fn monomial_power_of_var(f: &Expr, var_name: &str) -> Option<i128> {
  match f {
    Expr::Identifier(name) if name == var_name => Some(1),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Identifier(name) if name == var_name) => {
      match right.as_ref() {
        Expr::Integer(s) => Some(*s),
        _ => None,
      }
    }
    _ => None,
  }
}

/// `Sum_{k=1}^{upper} k^s`, as a raw (unfactored) polynomial expression in
/// `upper`, via Faulhaber's formula with Bernoulli numbers:
/// `1/(s+1) * Sum_{j=0}^s Binomial[s+1, j] BernoulliB[j] (upper+1)^(s+1-j)`.
fn faulhaber_power_sum(
  s: i128,
  upper: &Expr,
) -> Result<Expr, InterpreterError> {
  let upper_plus_1 = plus2(upper.clone(), Expr::Integer(1));
  let mut terms: Vec<Expr> = Vec::with_capacity((s + 1) as usize);
  for j in 0..=s {
    let bern =
      crate::functions::math_ast::bernoulli_b_ast(&[Expr::Integer(j)])?;
    // Every odd Bernoulli number past B_1 is zero; skip those terms.
    if matches!(&bern, Expr::Integer(0)) {
      continue;
    }
    let binom = crate::functions::math_ast::binomial_ast(&[
      Expr::Integer(s + 1),
      Expr::Integer(j),
    ])?;
    let power_term = pow2(upper_plus_1.clone(), Expr::Integer(s + 1 - j));
    terms.push(times2(times2(binom, bern), power_term));
  }
  let raw = div2(plus(terms), Expr::Integer(s + 1));
  crate::evaluator::evaluate_expr_to_expr(&raw)
}

/// The exponent `s` when `body` is exactly `var^s * HarmonicNumber[var]`
/// (either factor order; a bare `var` factor reads as `s = 1`). `None` for
/// any other shape, including a `HarmonicNumber` with a second (order)
/// argument.
fn monomial_times_single_harmonic(body: &Expr, var_name: &str) -> Option<i128> {
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(body);
  if factors.len() != 2 {
    return None;
  }
  let is_harmonic = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "HarmonicNumber"
        && args.len() == 1
        && matches!(&args[0], Expr::Identifier(v) if v == var_name))
  };
  if is_harmonic(&factors[0]) {
    monomial_power_of_var(&factors[1], var_name)
  } else if is_harmonic(&factors[1]) {
    monomial_power_of_var(&factors[0], var_name)
  } else {
    None
  }
}

/// The exponent `s` when `body` is exactly `var^s * PolyGamma[0, var]` (or
/// the one-argument `PolyGamma[var]`), in either factor order; a bare
/// `PolyGamma[0, var]` reads as `s = 0` and a bare `var` factor as `s = 1`.
/// `None` for any other shape, including a higher-order polygamma.
fn monomial_times_single_digamma(body: &Expr, var_name: &str) -> Option<i128> {
  let is_digamma = |e: &Expr| match e {
    Expr::FunctionCall { name, args } if name == "PolyGamma" => match &args[..]
    {
      [Expr::Identifier(v)] | [Expr::Integer(0), Expr::Identifier(v)] => {
        v == var_name
      }
      _ => false,
    },
    _ => false,
  };
  if is_digamma(body) {
    return Some(0);
  }
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(body);
  match &factors[..] {
    [a, b] if is_digamma(a) => monomial_power_of_var(b, var_name),
    [a, b] if is_digamma(b) => monomial_power_of_var(a, var_name),
    _ => None,
  }
}

/// `Sum_{k=1}^{upper} poly(k)` for an arbitrary univariate polynomial `poly`
/// in `var_name`, by summing each of its monomial terms through
/// `faulhaber_power_sum` (the constant term contributes `c_0 * upper`).
fn sum_polynomial_over_var(
  poly: &Expr,
  var_name: &str,
  upper: &Expr,
) -> Result<Expr, InterpreterError> {
  let coeffs = crate::functions::polynomial_ast::coefficient_list_quiet(&[
    poly.clone(),
    id_expr(var_name),
  ])?;
  let Expr::List(ref items) = coeffs else {
    return crate::evaluator::evaluate_expr_to_expr(&Expr::Integer(0));
  };
  let mut terms: Vec<Expr> = Vec::new();
  for (degree, coeff) in items.iter().enumerate() {
    if matches!(coeff, Expr::Integer(0)) {
      continue;
    }
    let piece = if degree == 0 {
      times2(coeff.clone(), upper.clone())
    } else {
      times2(coeff.clone(), faulhaber_power_sum(degree as i128, upper)?)
    };
    terms.push(piece);
  }
  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(terms))
}

/// `Sum[Binomial[n, k]^p x^k, {k, 0, n}]` for a power `p` above 1 (above 2
/// without `x`).
fn binomial_power_sum(body: &Expr, k: &str, n: &Expr) -> Option<Expr> {
  let index = |e: &Expr| matches!(e, Expr::Identifier(v) if v == k);
  let (mut power, mut bases) = (None, Vec::new());
  for factor in
    crate::functions::polynomial_ast::collect_multiplicative_factors(body)
  {
    let (base, exponent) = crate::functions::symbolic_sums::as_power(&factor)?;
    if let (Expr::FunctionCall { name, args }, Expr::Integer(p @ 2..=20)) =
      (&base, &exponent)
      && name == "Binomial"
      && args.len() == 2
      && index(&args[1])
      && expr_to_string(&args[0]) == expr_to_string(n)
      && power.is_none()
    {
      power = Some(*p);
      continue;
    }
    // `c^(m k)` is the k-th power of `c^m`.
    let (slope, start) = crate::functions::symbolic_sums::linear(&exponent, k)?;
    if !crate::functions::calculus_ast::is_constant_wrt(&base, k)
      || !matches!(start, Expr::Integer(0))
    {
      return None;
    }
    bases.push(pow(base, slope));
  }
  let p = power?;
  let x = crate::evaluator::evaluate_expr_to_expr(&times(bases)).ok()?;
  let one = || Expr::Integer(1);
  let of =
    |value: Expr, count: i128| Expr::List(vec![value; count as usize].into());
  let minus_n = neg(n.clone());
  match (p, &x) {
    (2, Expr::Integer(1 | -1)) => None,
    (2, x) if crate::functions::predicate_ast::is_numeric_q(x) => Some(call(
      "Hypergeometric2F1",
      vec![minus_n.clone(), minus_n, one(), x.clone()],
    )),
    (2, x) => Some(times2(
      pow(minus2(one(), x.clone()), n.clone()),
      call(
        "LegendreP",
        vec![
          n.clone(),
          div2(plus2(one(), x.clone()), minus2(one(), x.clone())),
        ],
      ),
    )),
    // Dixon's identity: only an even `n` leaves something.
    (3, Expr::Integer(-1)) => {
      let half = div2(n.clone(), Expr::Integer(2));
      Some(div2(
        times(vec![
          pow(id_expr("I"), n.clone()),
          plus2(one(), pow(Expr::Integer(-1), n.clone())),
          call("Binomial", vec![n.clone(), half.clone()]),
          call("Binomial", vec![times2(Expr::Integer(3), half), n.clone()]),
        ]),
        Expr::Integer(2),
      ))
    }
    _ => Some(call(
      "HypergeometricPFQ",
      vec![
        of(minus_n, p),
        of(one(), p - 1),
        times2(Expr::Integer(if p % 2 == 0 { 1 } else { -1 }), x),
      ],
    )),
  }
}

/// Binomial theorem with a polynomial weight P of the index:
/// `Sum[c P(k) Binomial[n, k] a^k b^(n-k), {k, 0, n}]`, where the upper limit
/// equals the Binomial's first argument. `k (k-1) … (k-l+1)` contributes
/// `n (n-1) … (n-l+1) a^l (a + b)^(n-l)`. For a lower limit of 1 the first
/// term is taken off. `a + b == 0` gives `KroneckerDelta[n]`.
fn try_binomial_theorem_sum(
  body: &Expr,
  var_name: &str,
  min: i128,
  max_expr: &Expr,
) -> Option<Expr> {
  let mut split = split_summand(body, var_name)?;
  let position = split.rest.iter().position(|f| {
    matches!(f, Expr::FunctionCall { name, args }
      if name == "Binomial" && args.len() == 2
        && matches!(&args[1], Expr::Identifier(s) if s == var_name)
        && expr_to_string(&args[0]) == expr_to_string(max_expr))
  })?;
  split.rest.remove(position);
  let n = max_expr.clone();
  let weights = if split.rest.is_empty() {
    vec![Expr::Integer(1)]
  } else {
    falling_factorial_coefficients(&times(split.rest.clone()), var_name)?
  };

  // A power b^(m (n - k)) belongs to b, any other one to a.
  let (mut a, mut b) = (Vec::new(), Vec::new());
  let mut constants = split.constants.clone();
  for p in &split.powers {
    let reversed = sum_ev(call1(
      "Expand",
      plus2(p.offset.clone(), times2(p.slope.clone(), n.clone())),
    ));
    let negative = matches!(&p.slope, Expr::Integer(m) if *m < 0);
    let n_names = iteration_free_symbols(&n);
    if negative
      && !n_names.is_empty()
      && !n_names
        .iter()
        .any(|s| crate::functions::polynomial_ast::contains_var(&reversed, s))
    {
      b.push(pow2(
        p.base.clone(),
        times2(Expr::Integer(-1), p.slope.clone()),
      ));
      constants.push(pow2(p.base.clone(), reversed));
    } else {
      a.push(p.ratio());
      constants.push(pow2(p.base.clone(), p.offset.clone()));
    }
  }
  let a = sum_ev(times(a));
  let b = sum_ev(times(b));
  let total = sum_ev(plus2(a.clone(), b.clone()));
  let total = if [&a, &b].iter().any(|e| expr_to_string(e).contains(" + ")) {
    sum_ev(call1("Simplify", total))
  } else {
    sum_ev(call1("Together", total))
  };
  let constant = sum_ev(times(constants));
  let degree = weights.len() - 1;
  if matches!(total, Expr::Integer(0)) {
    return (min == 0 && degree == 0).then(|| {
      times(vec![
        constant,
        weights[0].clone(),
        call1("KroneckerDelta", n.clone()),
      ])
    });
  }
  if degree == 0 && min == 1 && !matches!(b, Expr::Integer(1)) {
    // b^n (-1 + ((a + b)/b)^n)
    let ratio = sum_ev(call1(
      "Together",
      times(vec![total, pow2(b.clone(), Expr::Integer(-1))]),
    ));
    return Some(times(vec![
      constant,
      weights[0].clone(),
      pow2(b, n.clone()),
      plus2(Expr::Integer(-1), pow2(ratio, n)),
    ]));
  }
  let first = times(vec![
    Expr::Integer(-1),
    weights[0].clone(),
    pow2(b, n.clone()),
  ]);
  let mut falling = vec![Expr::Integer(1)];
  let mut terms = Vec::new();
  for (l, weight) in weights.into_iter().enumerate() {
    if l > 0 {
      falling.push(plus2(n.clone(), Expr::Integer(1 - l as i128)));
    }
    let mut term = falling.clone();
    term.push(weight);
    term.push(pow2(a.clone(), Expr::Integer(l as i128)));
    term.push(pow2(total.clone(), Expr::Integer((degree - l) as i128)));
    terms.push(times(term));
  }
  let mut inner = sum_ev(plus(terms));
  if degree > 0 {
    inner = sum_factored(inner);
  }
  let power = pow2(total, plus2(n, Expr::Integer(-(degree as i128))));
  let mut result = times(vec![inner, power]);
  if min == 1 {
    let first = sum_ev(first);
    if !matches!(first, Expr::Integer(0)) {
      result = plus2(first, result);
    }
  }
  Some(times(vec![constant, result]))
}

/// The sum of [`try_binomial_theorem_sum`] from a later term on: the whole one
/// without its first terms.
fn try_late_binomial_theorem_sum(
  body: &Expr,
  var_name: &str,
  min: i128,
  max_expr: &Expr,
) -> Option<Expr> {
  let whole = try_binomial_theorem_sum(body, var_name, 0, max_expr)?;
  let whole = sum_ev(whole);
  let whole =
    if crate::functions::math_ast::expr_contains_head(&whole, "KroneckerDelta")
    {
      Expr::Integer(0)
    } else {
      whole
    };
  let mut terms = vec![whole];
  for k in 0..min {
    terms.push(times2(
      Expr::Integer(-1),
      sum_ev(call1(
        "FunctionExpand",
        crate::syntax::substitute_variable(body, var_name, &Expr::Integer(k)),
      )),
    ));
  }
  // Powers `b^(n + m)` count as multiples of `b^n` when factored.
  let sum = sum_ev(call1("Expand", plus(terms)));
  let mut powers = Vec::new();
  let split = split_number_powers(&sum, &mut powers);
  let mut result = sum_factored(sum_ev(call1("Together", split)));
  for (i, (base, exponent)) in powers.into_iter().enumerate() {
    result = crate::syntax::substitute_variable(
      &result,
      &power_placeholder(i),
      &pow2(Expr::Integer(base), exponent),
    );
  }
  Some(result)
}

fn power_placeholder(i: usize) -> String {
  // (Sorted before the other variables, as the leading one.)
  format!("$$power{i}")
}

/// `e` with every power `b^(m + c u)` of an integer `b` as `b^m` times a
/// placeholder for `(b^c)^u`, listed in `powers`.
fn split_number_powers(e: &Expr, powers: &mut Vec<(i128, Expr)>) -> Expr {
  if let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(e)
    && let Some((p, q @ 2..)) = expr_to_rational(&base)
    && p > 0
    && expr_to_rational(&exponent).is_none()
  {
    let below = sum_ev(times2(Expr::Integer(-1), exponent.clone()));
    return times2(
      split_number_powers(&pow2(Expr::Integer(p), exponent), powers),
      split_number_powers(&pow2(Expr::Integer(q), below), powers),
    );
  }
  if let Some((Expr::Integer(base), exponent)) =
    crate::functions::symbolic_sums::as_power(e)
    && base > 1
    && !matches!(exponent, Expr::Integer(_))
    && expr_to_rational(&exponent).is_none()
  {
    let mut number = 0;
    let mut rest = Vec::new();
    for term in crate::functions::polynomial_ast::collect_additive_terms(
      &sum_ev(call1("Expand", exponent)),
    ) {
      match term {
        Expr::Integer(m) => number += m,
        other => rest.push(other),
      }
    }
    let mut factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(
        &sum_ev(plus(rest)),
      );
    let coefficient = match factors.first() {
      Some(Expr::Integer(c)) if *c != 0 => {
        let c = *c;
        factors.remove(0);
        c
      }
      _ => 1,
    };
    let whole = u32::try_from(coefficient.unsigned_abs())
      .ok()
      .and_then(|c| base.checked_pow(c));
    if let Some(whole) = whole {
      let exponent = sum_ev(times(factors));
      let i = powers
        .iter()
        .position(|(b, u)| {
          *b == whole && crate::evaluator::expr_equal(u, &exponent)
        })
        .unwrap_or_else(|| {
          powers.push((whole, exponent));
          powers.len() - 1
        });
      return times2(
        pow2(Expr::Integer(base), Expr::Integer(number)),
        pow2(
          id_expr(&power_placeholder(i)),
          Expr::Integer(coefficient.signum()),
        ),
      );
    }
  }
  match e {
    Expr::FunctionCall { name, args } => call(
      name,
      args
        .iter()
        .map(|a| split_number_powers(a, powers))
        .collect(),
    ),
    other => other.clone(),
  }
}

/// The symbols an index limit is written with.
fn iteration_free_symbols(e: &Expr) -> Vec<String> {
  match &sum_ev(call1("Variables", e.clone())) {
    Expr::List(items) => items
      .iter()
      .filter_map(|i| match i {
        Expr::Identifier(name) => Some(name.clone()),
        _ => None,
      })
      .collect(),
    _ => Vec::new(),
  }
}

/// Try to evaluate a symbolic Sum where at least one bound is not a concrete
/// integer. Returns Some(expr) if a known closed form is found, None otherwise.
fn try_symbolic_sum(
  body: &Expr,
  var_name: &str,
  min_expr: &Expr,
  max_expr: &Expr,
  min_concrete: Option<i128>,
) -> Result<Option<Expr>, InterpreterError> {
  // If body doesn't contain the iteration variable, it's a constant sum:
  // Sum[c, {var, min, max}] = c * (max - min + 1)
  if !crate::functions::polynomial_ast::contains_var(body, var_name) {
    let count =
      plus2(Expr::Integer(1), minus2(max_expr.clone(), min_expr.clone()));
    return Ok(Some(times2(body.clone(), count)));
  }

  // Linearity over a constant factor: Sum[c * f(k), ...] = c * Sum[f(k), ...].
  {
    let factors: Option<Vec<Expr>> = match body {
      Expr::FunctionCall { name, args } if name == "Times" => {
        Some(args.iter().cloned().collect())
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => Some(vec![(**left).clone(), (**right).clone()]),
      // f / c → f * c^-1, so a constant denominator pulls out (Sum[k/2]).
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => Some(vec![
        (**left).clone(),
        pow2(*right.clone(), Expr::Integer(-1)),
      ]),
      _ => None,
    };
    if let Some(factors) = factors {
      let (const_factors, var_factors): (Vec<Expr>, Vec<Expr>) =
        factors.into_iter().partition(|f| {
          !crate::functions::polynomial_ast::contains_var(f, var_name)
        });
      if !const_factors.is_empty() && !var_factors.is_empty() {
        let inner_body = if var_factors.len() == 1 {
          var_factors[0].clone()
        } else {
          times(var_factors)
        };
        if let Some(inner_sum) = try_symbolic_sum(
          &inner_body,
          var_name,
          min_expr,
          max_expr,
          min_concrete,
        )? {
          let mut all = const_factors;
          all.push(inner_sum);
          let result = times(all);
          return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
        }
      }
    }
  }

  // Sum[Fibonacci[k], {k, a, n}] = Fibonacci[n + 2] - Fibonacci[a + 1]
  // (telescoping from Fibonacci[k] = Fibonacci[k+2] - Fibonacci[k+1]). Valid for
  // any lower bound; a = 1 or 0 gives the familiar Fibonacci[n+2] - 1.
  if let Expr::FunctionCall { name, args } = body
    && name == "Fibonacci"
    && args.len() == 1
    && matches!(&args[0], Expr::Identifier(v) if v == var_name)
  {
    let fib = |arg: Expr| call1("Fibonacci", arg);
    let result = minus2(
      fib(plus2(max_expr.clone(), Expr::Integer(2))),
      fib(plus2(min_expr.clone(), Expr::Integer(1))),
    );
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // Sum[1/(c k + a), {k, lo, hi}] = (PolyGamma[0, hi + b + 1]
  //                                  - PolyGamma[0, lo + b])/c, b = a/c,
  // from PolyGamma[0, z + 1] - PolyGamma[0, z] = 1/z. A rational shift `b`
  // takes wolframscript's HarmonicNumber forms instead, so it is left to the
  // other rules.
  if let Some((c, b)) = reciprocal_linear_shift(body, var_name)? {
    let polygamma = |arg: Expr| call("PolyGamma", vec![Expr::Integer(0), arg]);
    let difference = plus2(
      polygamma(plus(vec![max_expr.clone(), b.clone(), Expr::Integer(1)])),
      times2(Expr::Integer(-1), polygamma(plus2(min_expr.clone(), b))),
    );
    let result = times2(pow2(c, Expr::Integer(-1)), difference);
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // Sum[Fibonacci[k]^2, {k, a, n}] = Fibonacci[n] Fibonacci[n+1]
  //                                  - Fibonacci[a-1] Fibonacci[a].
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    right,
  } = body
    && matches!(right.as_ref(), Expr::Integer(2))
    && let Expr::FunctionCall { name, args } = left.as_ref()
    && name == "Fibonacci"
    && args.len() == 1
    && matches!(&args[0], Expr::Identifier(v) if v == var_name)
  {
    let fib = |arg: Expr| call1("Fibonacci", arg);
    let shift = |e: &Expr, d: i128| plus2(e.clone(), Expr::Integer(d));
    let prod = |a: Expr, b: Expr| times2(a, b);
    let result = minus2(
      prod(fib(max_expr.clone()), fib(shift(max_expr, 1))),
      prod(fib(shift(min_expr, -1)), fib(min_expr.clone())),
    );
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // Vandermonde: Sum[Binomial[N, k]^2, {k, 0, N}] = Binomial[2 N, N]. Requires
  // the full range (min == 0, upper bound == the binomial's first argument).
  if let Some(0) = min_concrete
    && let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } = body
    && matches!(right.as_ref(), Expr::Integer(2))
    && let Expr::FunctionCall { name, args } = left.as_ref()
    && name == "Binomial"
    && args.len() == 2
    && matches!(&args[1], Expr::Identifier(v) if v == var_name)
    && expr_to_string(&args[0]) == expr_to_string(max_expr)
  {
    let two_n = times2(Expr::Integer(2), max_expr.clone());
    let result = call("Binomial", vec![two_n, max_expr.clone()]);
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // Higher powers, and those with `x^k`, are Legendre and hypergeometric
  // functions.
  if let Some(min @ ..=1) = min_concrete
    && let Some(mut result) = binomial_power_sum(body, var_name, max_expr)
  {
    // (The term at 0 is 1, those below it are 0.)
    if min == 1 {
      result = plus2(Expr::Integer(-1), result);
    }
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // Binomial theorem: Sum[c Binomial[N, k] r^k, {k, 0, N}] = c (1 + r)^N.
  // (The terms below 0 vanish.)
  if let Some(min @ ..=1) = min_concrete
    && let Some(result) =
      try_binomial_theorem_sum(body, var_name, min.max(0), max_expr)
  {
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  if let Some(min @ 1..=20) = min_concrete
    && let Some(result) =
      try_late_binomial_theorem_sum(body, var_name, min, max_expr)
  {
    return Ok(Some(result));
  }

  // Sum[k^s, {k, 1, n}] = Faulhaber's formula, for any concrete positive
  // integer power s (a bare `k` counts as s = 1). The raw expansion is
  // handed to `Factor` so the printed form matches wolframscript's own
  // canonical grouping (verified for s = 2..5 against the previously
  // hand-derived formulas here — e.g. `Factor[n^3/3 + n^2/2 + n/6]`
  // reproduces `n*(1+n)*(1+2*n)/6` exactly) instead of one hardcoded
  // closed form per degree.
  if let Some(1) = min_concrete
    && let Some(s) = monomial_power_of_var(body, var_name)
    && (1..=64).contains(&s)
  {
    let evaluated = faulhaber_power_sum(s, max_expr)?;
    let factored = crate::functions::polynomial_ast::factor_ast(&[evaluated])?;
    return Ok(Some(factored));
  }

  // Any polynomial with numeric coefficients, from any integer lower bound
  // `a`, through H(n) = Factor[Sum_{k=0}^n p(k)], in the shape wolframscript
  // prints: H(n) itself for a = 0 (`Sum[j^2, {j, 0, m}]` is
  // `(m*(1 + m)*(1 + 2*m))/6`); for a > 0 the first terms come off over a
  // common denominator (`Sum[j, {j, 2, m}]` is `(-2 + m + m^2)/2`, while
  // `Sum[j, {j, 1, m}]`, whose p(0) is 0, keeps H(n)); for a < 0 the terms
  // below zero are added on as a number (`-1 + (m*(1 + m))/2`).
  if let Some(a) = min_concrete
    && (-64..=64).contains(&a)
    && crate::functions::polynomial_ast::is_polynomial(body, var_name)
    && let Ok(Expr::List(ref coeffs)) =
      crate::functions::polynomial_ast::coefficient_list_quiet(&[
        body.clone(),
        id_expr(var_name),
      ])
    && (2..=65).contains(&coeffs.len())
    && coeffs.iter().all(|c| {
      matches!(c, Expr::Integer(_) | Expr::BigInteger(_))
        || matches!(c, Expr::FunctionCall { name, .. } if name == "Rational")
    })
  {
    let p_at = |k: i128| {
      crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_index_variable(
          body,
          var_name,
          &Expr::Integer(k),
        ),
      )
    };
    let from_zero = crate::evaluator::evaluate_expr_to_expr(&plus2(
      p_at(0)?,
      sum_polynomial_over_var(body, var_name, max_expr)?,
    ))?;
    let h_top = crate::functions::polynomial_ast::factor_ast(&[from_zero])?;
    if a == 0 {
      return Ok(Some(h_top));
    }
    if a > 0 {
      let skipped = plus_all((0..a).map(p_at).collect::<Result<Vec<_>, _>>()?)?;
      if matches!(skipped, Expr::Integer(0)) {
        return Ok(Some(h_top));
      }
      let diff =
        crate::evaluator::evaluate_expr_to_expr(&minus2(h_top, skipped))?;
      return Ok(Some(crate::functions::polynomial_ast::together_ast(&[
        diff,
      ])?));
    }
    let below = plus_all((a..0).map(p_at).collect::<Result<Vec<_>, _>>()?)?;
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&plus2(
      below, h_top,
    ))?));
  }

  // Sum[k^s * HarmonicNumber[k], {k, 1, n}] via discrete summation by parts
  // (the technique the "Summation by Parts" Demonstration illustrates):
  // with S(x) = Sum_{k=1}^x k^s and ΔH_k = H_{k+1} - H_k = 1/(k+1),
  //   Sum_{k=1}^n k^s H_k = S(n) H_n - Sum_{k=1}^{n-1} S(k)/(k+1).
  // Dividing S(k) by (k+1) gives S(k) = (k+1) q(k) + r, where the remainder
  // r = S(-1) is a constant, so
  //   Sum_{k=1}^{n-1} S(k)/(k+1) = Sum_{k=1}^{n-1} q(k) + r (H_n - 1),
  // and Sum_{k=1}^{n-1} q(k) closes term-by-term through the same Faulhaber
  // formula (q has degree s, one less than S). Verified numerically against
  // the brute-force sum for many (s, n) pairs, and the s = 2..5 cases here
  // print through the same `Factor` pass validated above.
  if let Some(1) = min_concrete
    && let Some(s) = monomial_times_single_harmonic(body, var_name)
    && (1..=64).contains(&s)
  {
    let k = id_expr(var_name);
    let s_of_k = faulhaber_power_sum(s, &k)?;
    let k_plus_1 = plus2(k.clone(), Expr::Integer(1));
    let qr =
      crate::functions::polynomial_ast::polynomial_quotient_remainder_ast(&[
        s_of_k, k_plus_1, k,
      ])?;
    if let Expr::List(ref qr_list) = qr
      && qr_list.len() == 2
    {
      let q_of_k = qr_list[0].clone();
      let remainder = qr_list[1].clone();
      let n_minus_1 = plus2(max_expr.clone(), Expr::Integer(-1));
      let q_sum = sum_polynomial_over_var(&q_of_k, var_name, &n_minus_1)?;
      // `S(k) = (k+1) q(k) + r` (the division above) holds for every `k`,
      // so at `k = n` it gives `S(n) - r = (n+1) q(n)` without an explicit
      // `S(n)` recomputation, and (used below) `(S(n)-r)/(n+1) = q(n)`.
      let q_of_n = crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_index_variable(&q_of_k, var_name, max_expr),
      )?;
      let n_plus_1 = plus2(max_expr.clone(), Expr::Integer(1));
      // wolframscript states this identity with the *shifted* harmonic
      // number `HarmonicNumber[n + 1]` rather than `HarmonicNumber[n]`
      // (matching the convention already used elsewhere in this file, e.g.
      // `Sum[1/k, k] = HarmonicNumber[-1 + k]`) — rewriting `H(n) = H(n+1)
      // - 1/(n+1)` moves the coefficient of `H(n)` (`S(n) - r`) onto
      // `H(n+1)` and folds the `-1/(n+1)` part into the polynomial
      // remainder as `- (S(n)-r)/(n+1) = -q(n)`.
      let h_coeff_raw = crate::evaluator::evaluate_expr_to_expr(&times2(
        n_plus_1,
        q_of_n.clone(),
      ))?;
      let poly_part_raw = crate::evaluator::evaluate_expr_to_expr(&minus2(
        minus2(remainder, q_sum),
        q_of_n,
      ))?;
      let h_n1 =
        call1("HarmonicNumber", plus2(max_expr.clone(), Expr::Integer(1)));
      // Keep the `HarmonicNumber[n+1]` coefficient and the plain polynomial
      // remainder separate through `Factor` (`Factor` alone can't regroup
      // terms around the opaque `HarmonicNumber[…]` atom once they're mixed
      // into one `Plus`, so factoring the combined expression would hand
      // back the fully expanded, far uglier polynomial instead).
      let h_coeff =
        crate::functions::polynomial_ast::factor_ast(&[h_coeff_raw])?;
      let poly_part =
        crate::functions::polynomial_ast::factor_ast(&[poly_part_raw])?;
      let result = crate::evaluator::evaluate_expr_to_expr(&plus2(
        times2(h_coeff, h_n1),
        poly_part,
      ))?;
      return Ok(Some(result));
    }
  }

  // Sum[PolyGamma[1, k], {k, 1, n}] = H(n) + n PolyGamma[1, 1 + n]
  if let Some(1) = min_concrete
    && let Expr::FunctionCall { name, args } = body
    && name == "PolyGamma"
    && matches!(args.as_slice(), [Expr::Integer(1), Expr::Identifier(v)]
      if v == var_name)
  {
    let n = || max_expr.clone();
    let psi = call(
      "PolyGamma",
      vec![Expr::Integer(1), plus2(Expr::Integer(1), n())],
    );
    return crate::evaluator::evaluate_expr_to_expr(&plus2(
      call1("HarmonicNumber", n()),
      times2(n(), psi),
    ))
    .map(Some);
  }

  // Sum[k^s * PolyGamma[0, k], {k, 1, n}]: closed forms for s = 0 and 1,
  // MultipleHarmonicNumber[n, {-s, 1}] less EulerGamma times the power sum
  // for higher s.
  if let Some(1) = min_concrete
    && let Some(s) = monomial_times_single_digamma(body, var_name)
    && (0..=64).contains(&s)
  {
    let n = || max_expr.clone();
    let psi = call(
      "PolyGamma",
      vec![Expr::Integer(0), plus2(n(), Expr::Integer(1))],
    );
    if s <= 1 {
      // n (-1 + psi) and -n (3 + n - 2 (1 + n) psi)/4
      let value = if s == 0 {
        times2(n(), plus2(Expr::Integer(-1), psi))
      } else {
        let bracket = plus(vec![
          Expr::Integer(3),
          n(),
          times(vec![Expr::Integer(-2), plus2(Expr::Integer(1), n()), psi]),
        ]);
        times(vec![
          crate::functions::math_ast::make_rational(-1, 4),
          n(),
          bracket,
        ])
      };
      return crate::evaluator::evaluate_expr_to_expr(&value).map(Some);
    }
    // PolyGamma[0, k] is the sum of 1/j for j < k, less EulerGamma.
    let power_sum = crate::functions::polynomial_ast::factor_ast(&[
      crate::evaluator::evaluate_expr_to_expr(&faulhaber_power_sum(
        s, max_expr,
      )?)?,
    ])?;
    return crate::evaluator::evaluate_expr_to_expr(&plus2(
      times(vec![Expr::Integer(-1), const_expr("EulerGamma"), power_sum]),
      call(
        "MultipleHarmonicNumber",
        vec![
          n(),
          Expr::List(vec![Expr::Integer(-s), Expr::Integer(1)].into()),
        ],
      ),
    ))
    .map(Some);
  }

  // Sum[HarmonicNumber[k], {k, a, n}] for a number a: (n + 1) H(n + 1) -
  // (n + 1) less the first a - 1 terms.
  if let Some(from) = min_concrete
    && (from == 0 || (2..=1000).contains(&from))
    && let Expr::FunctionCall { name, args } = body
    && name == "HarmonicNumber"
    && matches!(args.as_slice(), [Expr::Identifier(v)] if v == var_name)
  {
    let int = Expr::Integer;
    let top = max_expr.clone();
    if from == 0 {
      let harmonic = call1("HarmonicNumber", top.clone());
      return crate::evaluator::evaluate_expr_to_expr(&plus(vec![
        neg1(top.clone()),
        harmonic.clone(),
        times2(top, harmonic),
      ]))
      .map(Some);
    }
    let skipped =
      plus((1..from).map(|k| call1("HarmonicNumber", int(k))).collect());
    let next = plus2(top, int(1));
    let harmonic = call1("HarmonicNumber", next.clone());
    let sum = plus(vec![
      times2(next.clone(), harmonic),
      neg1(next),
      neg1(skipped),
    ]);
    return crate::evaluator::evaluate_expr_to_expr(&call1(
      "Together",
      call1("Expand", sum),
    ))
    .map(Some);
  }

  if let Some(1) = min_concrete {
    // Sum[HarmonicNumber[k], {k, 1, n}]      = HyperHarmonicNumber[2, n]
    // Sum[HarmonicNumber[k, r], {k, 1, n}]   = HyperHarmonicNumber[2, n, r]
    // (the r-fold cumulative sum of harmonic numbers), when the order r is
    // constant with respect to the summation variable.
    if let Expr::FunctionCall {
      name: hname,
      args: hargs,
    } = body
      && hname == "HarmonicNumber"
      && !hargs.is_empty()
      && matches!(&hargs[0], Expr::Identifier(v) if v == var_name)
    {
      let mut hhn = vec![Expr::Integer(2), max_expr.clone()];
      let ok = match hargs.len() {
        1 => true,
        2 if !crate::functions::polynomial_ast::contains_var(
          &hargs[1], var_name,
        ) =>
        {
          hhn.push(hargs[1].clone());
          true
        }
        _ => false,
      };
      if ok {
        return Ok(Some(call("HyperHarmonicNumber", hhn)));
      }
    }

    // Sum[1/k^s, {k, 1, n}] = HarmonicNumber[n, s]
    if let Some(s) = match_reciprocal_power(body, var_name)
      && s >= 1
    {
      return Ok(Some(call(
        "HarmonicNumber",
        if s == 1 {
          vec![max_expr.clone()]
        } else {
          vec![max_expr.clone(), Expr::Integer(s as i128)]
        },
      )));
    }

    // Sum[c^i, {i, 1, n}] = c*(c^n - 1)/(c - 1) (geometric series)
    // In Divide form: Sum[1/c^i, {i, 1, n}] = (c^n - 1)/(c^n * (c - 1))
    // or equivalently: (-1 + c^n)/c^n
    // Detect body = 1/c^var (Divide or Power with negative exponent)
    if let Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } = body
      && matches!(left.as_ref(), Expr::Integer(1))
    {
      // 1 / c^var
      if let Expr::BinaryOp {
        op: BinaryOperator::Power,
        left: base,
        right: exp,
      } = right.as_ref()
        && matches!(exp.as_ref(), Expr::Identifier(name) if name == var_name)
      {
        // Sum[1/c^i, {i, 1, n}] = (-1 + c^n)/(c^n*(c-1))
        // For c=2: (-1 + 2^n)/2^n
        let c = base.as_ref();
        let n = max_expr.clone();
        let c_to_n = pow2(c.clone(), n);
        return Ok(Some(div2(
          plus2(Expr::Integer(-1), c_to_n.clone()),
          c_to_n,
        )));
      }
    }
  }

  // Sum[c^(q*var), {var, 0, n}] = (c^(q*(n+1)) - 1) / (c^q - 1) — generalized
  // geometric series with a coefficient `q` in the exponent (constant w.r.t.
  // `var`). Handles e.g. `Sum[a^(k*n), {k, 0, m-1}]` →
  // `(a^(m*n) - 1) / (a^n - 1)` after simplifying `q*((m-1)+1) = q*m`.
  if matches!(min_concrete, Some(0))
    && let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } = body
    && crate::functions::polynomial_ast::contains_var(exp, var_name)
    && !crate::functions::polynomial_ast::contains_var(base, var_name)
  {
    // Write `exp` as `q * var + r` with `q`, `r` constant w.r.t. `var`.
    let terms: Vec<Expr> = match exp.as_ref() {
      Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => vec![*left.clone(), *right.clone()],
      other => vec![other.clone()],
    };
    let mut q_parts = Vec::new();
    let mut r_parts = Vec::new();
    let mut linear = true;
    for t in &terms {
      if !crate::functions::polynomial_ast::contains_var(t, var_name) {
        r_parts.push(t.clone());
      } else if let Some(q) = linear_coeff_of_var(t, var_name) {
        q_parts.push(q);
      } else {
        linear = false;
      }
    }
    if linear && !q_parts.is_empty() {
      let q = if q_parts.len() == 1 {
        q_parts.remove(0)
      } else {
        plus(q_parts)
      };
      // The ratio's power past the top term prints expanded, as in
      // wolframscript: `k^(3 + 3*m)`, not `k^(3*(1 + m))`.
      let top_exp = crate::functions::polynomial_ast::expand_and_combine(
        &crate::evaluator::evaluate_expr_to_expr(&times2(
          q.clone(),
          plus2(Expr::Integer(1), max_expr.clone()),
        ))?,
      );
      let c_to_q = pow2(*base.clone(), q);
      let numer = plus2(Expr::Integer(-1), pow2(*base.clone(), top_exp));
      let denom = plus2(Expr::Integer(-1), c_to_q);
      let mut result = div2(numer, denom);
      // The constant part of the exponent is a common factor `base^r`.
      if !r_parts.is_empty() {
        let r = if r_parts.len() == 1 {
          r_parts.remove(0)
        } else {
          plus(r_parts)
        };
        result = times2(pow2(*base.clone(), r), result);
      }
      return Ok(Some(
        crate::evaluator::evaluate_expr_to_expr(&result).unwrap_or(result),
      ));
    }
  }

  // Sum[k, {k, a, n}] where a is symbolic
  if min_concrete.is_none()
    && matches!(body, Expr::Identifier(name) if name == var_name)
  {
    // Sum[k, {k, a, n}] = (a+n)*(n-a+1)/2
    let a = min_expr.clone();
    let n = max_expr.clone();
    return Ok(Some(div2(
      times2(
        plus2(a.clone(), n.clone()),
        plus2(minus2(n, a), Expr::Integer(1)),
      ),
      Expr::Integer(2),
    )));
  }

  Ok(None)
}

/// Check if a body expression matches the Leibniz series: (-1)^k / (2k+1).
/// We verify by evaluating at k=0,1,2,3,4 and checking against expected values.
fn is_leibniz_body(body: &Expr, var_name: &str) -> bool {
  // Expected values: f(0)=1, f(1)=-1/3, f(2)=1/5, f(3)=-1/7, f(4)=1/9
  let expected: [(i128, f64); 5] = [
    (0, 1.0),
    (1, -1.0 / 3.0),
    (2, 1.0 / 5.0),
    (3, -1.0 / 7.0),
    (4, 1.0 / 9.0),
  ];
  for (k, exp_val) in &expected {
    let substituted = crate::syntax::substitute_index_variable(
      body,
      var_name,
      &Expr::Integer(*k),
    );
    if let Ok(result) = crate::evaluator::evaluate_expr_to_expr(&substituted) {
      if let Some(val) = crate::functions::math_ast::try_eval_to_f64(&result) {
        if (val - exp_val).abs() > 1e-12 {
          return false;
        }
      } else {
        return false;
      }
    } else {
      return false;
    }
  }
  true
}

/// Match a geometric-series body `c * base^var` where `base` is free of `var`
/// and symbolic (not a plain number), and `var` appears only as the exponent.
/// Returns `(coefficient, base)`.
/// Split an exponent `k + rest` into the summand-free part `k` (None when
/// there is none) and the remaining `rest`, which carries the variable.
/// Power series summed over an arithmetic progression of indices,
/// {var, min, Infinity, step}, for the forms whose sections have their own
/// closed forms:
///   Sum[c b^n/n, {n, 1, Infinity, 2}]        = c ArcTanh[b]
///   Sum[c n b^n, {n, m, Infinity, s}]        = c b^m (m + (s - m) b^s)/(-1 + b^s)^2
///   Sum[c b^n/n!^2, {n, m, Infinity, 2}]     = (F(b) ± F(-b))/2 minus the
///                                              terms before m, with F the
///                                              Bessel series.
fn try_stepped_power_series(
  body: &Expr,
  var_name: &str,
  min: i128,
  step: i128,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as ev;
  let evaluated = ev(body)?;
  if step == 2
    && min == 1
    && let Some((coeff, base)) = match_log_geometric(&evaluated, var_name)
  {
    return Ok(Some(ev(&times(vec![coeff, call1("ArcTanh", base)]))?));
  }
  if min >= 0
    && let Some((1, ratio)) = match_arith_geometric(&evaluated, var_name)
    && crate::functions::math_ast::try_eval_to_f64(&ratio).is_none()
  {
    let q = pow2(ratio.clone(), Expr::Integer(step));
    let numer = ev(&times(vec![
      pow2(ratio, Expr::Integer(min)),
      ev(&plus(vec![
        Expr::Integer(min),
        times(vec![Expr::Integer(step - min), q.clone()]),
      ]))?,
    ]))?;
    let denom = ev(&pow2(plus2(Expr::Integer(-1), q), Expr::Integer(2)))?;
    return Ok(Some(ev(&times(vec![
      numer,
      pow2(denom, Expr::Integer(-1)),
    ]))?));
  }
  if let Some(result) =
    try_geometric_partial_fraction_sum(&evaluated, var_name, min, step)?
  {
    return Ok(Some(result));
  }
  // `Sum[x^n/n!, {n, 5, Infinity, 7}]`: the ratios of the terms are those of
  // a hypergeometric function of `(x/s)^s`.
  if (6..=64).contains(&step)
    && min >= 0
    && let Some(base) = match_exponential_series(&evaluated, var_name)?
  {
    let residue = min % step;
    let parameters: Vec<Expr> = (1..=step)
      .filter(|i| residue + i != step)
      .map(|i| crate::functions::math_ast::make_rational(residue + i, step))
      .collect();
    let argument = ev(&div2(
      pow2(base.clone(), Expr::Integer(step)),
      pow2(Expr::Integer(step), Expr::Integer(step)),
    ))?;
    let value = call(
      "HypergeometricPFQ",
      vec![
        Expr::List(Vec::new().into()),
        Expr::List(parameters.into()),
        argument,
      ],
    );
    let term = |n: i128| {
      div2(
        pow2(base.clone(), Expr::Integer(n)),
        call1("Factorial", Expr::Integer(n)),
      )
    };
    // The terms before the first one are taken off again: all of them but
    // for the factor of the first.
    let missing: Vec<Expr> = (0..min / step)
      .map(|j| neg(div2(term(residue + j * step), term(residue))))
      .collect();
    let mut series = missing;
    series.push(value);
    return Ok(Some(ev(&times2(term(residue), ev(&plus(series))?))?));
  }
  if step == 2
    && min >= 0
    && let Some((coeff, base)) = match_bessel_series(&evaluated, var_name)?
  {
    let f_plus = bessel_square_factorial_series(&base)?;
    let neg = ev(&times(vec![Expr::Integer(-1), base.clone()]))?;
    let f_minus = bessel_square_factorial_series(&neg)?;
    let sign = if min % 2 == 0 { 1 } else { -1 };
    let mut terms = vec![div2(
      plus2(f_plus, times(vec![Expr::Integer(sign), f_minus])),
      Expr::Integer(2),
    )];
    // Drop the section's terms below `min`.
    let mut n = min % 2;
    while n < min {
      let fact = ev(&call1("Factorial", Expr::Integer(n)))?;
      terms.push(times(vec![
        Expr::Integer(-1),
        div2(
          pow2(base.clone(), Expr::Integer(n)),
          pow2(fact, Expr::Integer(2)),
        ),
      ]));
      n += 2;
    }
    return Ok(Some(ev(&times(vec![coeff, plus(terms)]))?));
  }
  Ok(None)
}

/// The `x` of a body `x^var/var!` (free of `var`).
fn match_exponential_series(
  body: &Expr,
  var_name: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let var = Expr::Identifier(var_name.to_string());
  let power = crate::evaluator::evaluate_expr_to_expr(&times2(
    body.clone(),
    call1("Factorial", var.clone()),
  ))?;
  Ok(match crate::functions::symbolic_sums::as_power(&power) {
    Some((base, exponent))
      if crate::evaluator::expr_equal(&exponent, &var)
        && !summand_contains_var(&base, var_name) =>
    {
      Some(base)
    }
    _ => None,
  })
}

/// What multiplying the infinite step by 0 reports.
pub(crate) const ENDLESS_STEP: &str =
  "Infinity::indet: Indeterminate expression 0 Infinity encountered.";

/// Whether `spec` is an infinite range in infinite steps,
/// `{n, 1, Infinity, Infinity}`.
pub(crate) fn is_endless_range(spec: &Expr) -> bool {
  use crate::functions::calculus_ast::{is_infinity, is_negative_infinity};
  matches!(spec, Expr::List(items) if matches!(&items[..], [_, _, end, step]
    if is_infinity(end) && (is_infinity(step) || is_negative_infinity(step))))
}

/// Report an iterator over an endless range: the position of each value is
/// `0 Infinity`. Whether it is one.
fn is_endless_step(args: &[Expr]) -> bool {
  let endless = matches!(args, [_, spec] if is_endless_range(spec));
  if endless {
    for _ in 0..4 {
      crate::emit_message(ENDLESS_STEP);
    }
  }
  endless
}

/// Match a geometric body `c * base^(slope var + offset) …`, returning the
/// constant factor and the ratio of successive terms.
fn match_geometric_base(body: &Expr, var_name: &str) -> Option<(Expr, Expr)> {
  let split = split_summand(body, var_name)?;
  (split.rest.is_empty() && !split.powers.is_empty())
    .then(|| constant_and_ratio(&split))
}

/// Sum[c r^k, {k, min, Infinity}] = c r^min/(1 - r). A numeric ratio needs
/// |r| < 1; a symbolic one gives the formal closed form, over `-1 + r` except
/// for a series from 0 with numeric exponents and one from 1 whose ratio is a
/// product or a sum.
fn geometric_series(body: &Expr, var_name: &str, min: i128) -> Option<Expr> {
  let split = split_summand(body, var_name)?;
  if !split.rest.is_empty() || split.powers.is_empty() {
    return None;
  }
  let (constant, ratio) = constant_and_ratio(&split);
  let numeric = crate::functions::math_ast::try_eval_to_f64(&ratio);
  if numeric.is_some_and(|r| r.abs() >= 1.0)
    || crate::evaluator::evaluate_function_call_ast(
      "N",
      std::slice::from_ref(&ratio),
    )
    .ok()
    .and_then(|r| crate::functions::math_ast::try_extract_complex_f64(&r))
    .is_some_and(|(re, im)| re.hypot(im) >= 1.0 - 1e-14)
  {
    return None;
  }
  let first = match min {
    0 => constant,
    1 => times(vec![constant, ratio.clone()]),
    _ => times(vec![constant, pow2(ratio.clone(), Expr::Integer(min))]),
  };
  let whole = match split.powers.as_slice() {
    [power] => {
      crate::functions::math_ast::try_eval_to_f64(&power.slope).is_some()
    }
    _ => true,
  };
  // A ratio 1/u is written with u alone: c r^min/(1 - r) = c u^(1-min)/(u-1).
  if let Some(inverse) = split.reciprocal_of_ratio() {
    return Some(sum_ev(times(vec![
      first,
      inverse.clone(),
      pow2(plus2(Expr::Integer(-1), inverse), Expr::Integer(-1)),
    ])));
  }
  let composite = matches!(&ratio, Expr::FunctionCall { name, .. }
      if name == "Times" || name == "Plus")
    || matches!(
      &ratio,
      Expr::BinaryOp {
        op: BinaryOperator::Times
          | BinaryOperator::Plus
          | BinaryOperator::Minus,
        ..
      }
    );
  if numeric.is_some() || min == 0 && whole || min == 1 && composite {
    // The sign goes into a ratio factor that is a sum: 1 + E^t (-1 + p).
    let mut factors: Vec<Expr> =
      split.powers.iter().map(IndexPower::ratio).collect();
    let negated = match factors.iter_mut().find(|f| {
      matches!(f, Expr::FunctionCall { name, .. } if name == "Plus")
        || matches!(
          f,
          Expr::BinaryOp {
            op: BinaryOperator::Plus | BinaryOperator::Minus,
            ..
          }
        )
    }) {
      Some(sum) => {
        *sum = sum_ev(times2(Expr::Integer(-1), sum.clone()));
        times(factors)
      }
      None => times2(Expr::Integer(-1), ratio),
    };
    let gap = plus2(Expr::Integer(1), negated);
    return Some(sum_ev(div2(first, gap)));
  }
  let first = times(vec![Expr::Integer(-1), first]);
  Some(sum_ev(div2(first, plus2(Expr::Integer(-1), ratio))))
}

/// `Sum[c r^k, {k, min, Infinity}]` with a symbolic ratio from a negative
/// start is a single fraction: `c/(r^-min - r^(1 - min))`, multiplied out for
/// a monomial `r` with integer coefficient.
fn geometric_series_from_below(
  body: &Expr,
  var_name: &str,
  min: i128,
) -> Option<Expr> {
  let split = split_summand(body, var_name)?;
  if !split.rest.is_empty()
    || split.powers.is_empty()
    || split.reciprocal_of_ratio().is_some()
  {
    return None;
  }
  let (constant, ratio) = constant_and_ratio(&split);
  let ratio = sum_ev(ratio);
  if crate::functions::predicate_ast::is_numeric_q(&ratio) {
    return None;
  }
  let power = |e: i128| pow2(ratio.clone(), Expr::Integer(e));
  if min <= -2 && matches!(ratio, Expr::Identifier(_)) {
    return Some(sum_ev(times(vec![
      Expr::Integer(-1),
      constant,
      pow2(plus2(Expr::Integer(-1), ratio.clone()), Expr::Integer(-1)),
      power(min),
    ])));
  }
  let monomial =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&ratio)
      .iter()
      .all(|f| match crate::functions::symbolic_sums::as_power(f) {
        Some((base, e)) => {
          matches!(base, Expr::Identifier(_)) && matches!(e, Expr::Integer(1..))
        }
        None => matches!(f, Expr::Identifier(_) | Expr::Integer(_)),
      });
  if monomial {
    let denominator = crate::evaluator::evaluate_function_call_ast(
      "Expand",
      &[minus2(power(-min), power(1 - min))],
    )
    .ok()?;
    return Some(sum_ev(div2(constant, denominator)));
  }
  crate::evaluator::evaluate_function_call_ast(
    "Simplify",
    &[div2(
      times2(constant, power(min)),
      minus2(Expr::Integer(1), ratio.clone()),
    )],
  )
  .ok()
}

/// Match an arithmetico-geometric body `var^p * r^var`, returning `(p, r)`
/// where `p >= 1` is the polynomial degree and `r` the geometric ratio.
fn match_arith_geometric(body: &Expr, var_name: &str) -> Option<(i128, Expr)> {
  let split = split_summand(body, var_name)?;
  let [monomial] = split.rest.as_slice() else {
    return None;
  };
  let p = monomial_power_of_var(monomial, var_name).filter(|p| *p >= 1)?;
  if split.powers.is_empty() {
    return None;
  }
  let (constant, ratio) = constant_and_ratio(&split);
  matches!(constant, Expr::Integer(1)).then_some((p, ratio))
}

/// Whether `e` is a multiplicative product (either AST shape).
fn is_times_expr(e: &Expr) -> bool {
  matches!(
    e,
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    }
  ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Times")
}

/// If `exp` is `c * var` for a constant `c` (and `var` appears exactly once),
/// return `c`; otherwise None. `var` alone gives `1`.
/// Match `body = 1/(c var + a)` with a numeric slope `c` and a shift
/// `b = a/c` that is free of `var` and not a rational number. Returns
/// `(c, b)`.
fn reciprocal_linear_shift(
  body: &Expr,
  var_name: &str,
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  let den = match body {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(-1)) => left.as_ref(),
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(-1)) =>
    {
      &args[0]
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if is_one(left) => right.as_ref(),
    _ => return Ok(None),
  };
  let var = Expr::Identifier(var_name.to_string());
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let is_true = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "True");
  if !is_true(&eval(&call("PolynomialQ", vec![den.clone(), var.clone()]))?)
    || !matches!(
      eval(&call("Exponent", vec![den.clone(), var.clone()]))?,
      Expr::Integer(1)
    )
  {
    return Ok(None);
  }
  let coefficient = |k: i128| {
    eval(&call(
      "Coefficient",
      vec![den.clone(), var.clone(), Expr::Integer(k)],
    ))
  };
  let c = coefficient(1)?;
  if !matches!(c, Expr::Integer(_) | Expr::BigInteger(_))
    && !matches!(&c, Expr::FunctionCall { name, .. } if name == "Rational")
  {
    return Ok(None);
  }
  let b = eval(&times2(coefficient(0)?, pow2(c.clone(), Expr::Integer(-1))))?;
  if matches!(b, Expr::Integer(_) | Expr::BigInteger(_))
    || matches!(&b, Expr::FunctionCall { name, .. } if name == "Rational")
    || !crate::functions::calculus_ast::is_constant_wrt(&b, var_name)
  {
    return Ok(None);
  }
  Ok(Some((c, b)))
}

fn linear_coeff_of_var(exp: &Expr, var_name: &str) -> Option<Expr> {
  fn collect_times(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        collect_times(left, out);
        collect_times(right, out);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          collect_times(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        collect_times(left, out);
        out.push(sum_ev(pow2(right.as_ref().clone(), Expr::Integer(-1))));
      }
      other => out.push(other.clone()),
    }
  }
  let mut factors = Vec::new();
  collect_times(exp, &mut factors);
  let mut var_seen = 0;
  let mut consts: Vec<Expr> = Vec::new();
  for f in &factors {
    if matches!(f, Expr::Identifier(n) if n == var_name) {
      var_seen += 1;
    } else if crate::functions::calculus_ast::is_constant_wrt(f, var_name) {
      consts.push(f.clone());
    } else {
      return None;
    }
  }
  if var_seen != 1 {
    return None;
  }
  Some(match consts.len() {
    0 => Expr::Integer(1),
    1 => consts.remove(0),
    _ => times(consts),
  })
}

/// Match a logarithmic-series body `coeff * base^var / var`, i.e. a geometric
/// term over the first power of the summation variable. Returns `(coeff, base)`
/// with `base` the product of all `base^var` factors. Used for the Mercator
/// series Sum[base^k/k, {k,1,Infinity}] = -Log[1 - base]. Reciprocal forms such
/// as `1/(2^n n)` and `2^(-n)/n` are normalized to base `1/2`.
fn match_log_geometric(body: &Expr, var_name: &str) -> Option<(Expr, Expr)> {
  // Push 1/e as multiplicative factors, distributing over products and folding
  // one level of power so 1/(2^n n) yields [2^(-n), n^(-1)].
  fn recip(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        recip(left, out);
        recip(right, out);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          recip(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => out.push(pow2(
        *left.clone(),
        times2(Expr::Integer(-1), *right.clone()),
      )),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        out.push(pow(
          args[0].clone(),
          times2(Expr::Integer(-1), args[1].clone()),
        ));
      }
      other => out.push(pow2(other.clone(), Expr::Integer(-1))),
    }
  }
  fn collect(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        collect(left, out);
        collect(right, out);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          collect(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        collect(left, out);
        recip(right, out);
      }
      // (a*b)^(-1) → distribute as 1/a * 1/b.
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(-1))
        && is_times_expr(left) =>
      {
        recip(left, out);
      }
      other => out.push(other.clone()),
    }
  }
  fn power_base(f: &Expr, var_name: &str) -> Option<Expr> {
    let (base, exp) = match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (left.as_ref().clone(), right.as_ref().clone()),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (args[0].clone(), args[1].clone())
      }
      _ => return None,
    };
    // Evaluate the (held) exponent so `0 - n` and `-1 * n` both read as a linear
    // multiple of the variable; the effective base for `base^(c var)` is
    // `base^c`, e.g. `2^(-n)` → `1/2`.
    let exp = crate::evaluator::evaluate_expr_to_expr(&exp).unwrap_or(exp);
    let coeff = linear_coeff_of_var(&exp, var_name)?;
    if matches!(coeff, Expr::Integer(1)) {
      return Some(base);
    }
    // Only an integer exponent coefficient keeps the closed form matching
    // wolframscript; leave a symbolic coefficient for the general path.
    if !matches!(coeff, Expr::Integer(_) | Expr::BigInteger(_)) {
      return None;
    }
    let eff = pow2(base, coeff);
    Some(crate::evaluator::evaluate_expr_to_expr(&eff).unwrap_or(eff))
  }
  let is_recip_var = |f: &Expr| -> bool {
    let (base, exp) = match f {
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
      _ => return false,
    };
    matches!(base, Expr::Identifier(n) if n == var_name)
      && matches!(exp, Expr::Integer(-1))
  };

  let mut factors = Vec::new();
  collect(body, &mut factors);
  let mut bases: Vec<Expr> = Vec::new();
  let mut seen_recip_var = false;
  let mut coeff_factors: Vec<Expr> = Vec::new();
  for f in &factors {
    if let Some(b) = power_base(f, var_name) {
      bases.push(b);
      continue;
    }
    if !seen_recip_var && is_recip_var(f) {
      seen_recip_var = true;
      continue;
    }
    if !crate::functions::calculus_ast::is_constant_wrt(f, var_name) {
      return None;
    }
    coeff_factors.push(f.clone());
  }
  if !seen_recip_var || bases.is_empty() {
    return None;
  }
  if bases
    .iter()
    .any(|b| !crate::functions::calculus_ast::is_constant_wrt(b, var_name))
  {
    return None;
  }
  let base = if bases.len() == 1 {
    bases.pop().unwrap()
  } else {
    crate::evaluator::evaluate_expr_to_expr(&times(bases)).ok()?
  };
  let coeff = match coeff_factors.len() {
    0 => Expr::Integer(1),
    1 => coeff_factors.into_iter().next().unwrap(),
    _ => times(coeff_factors),
  };
  Some((coeff, base))
}

/// The factors of a summand, sorted by how they depend on the index `k`:
/// constants, powers `base^(slope k + offset)` of a constant base, and the
/// rest.
struct SummandFactors {
  constants: Vec<Expr>,
  powers: Vec<IndexPower>,
  rest: Vec<Expr>,
}

impl SummandFactors {
  /// `u` for a single power whose ratio is `1/u`, as in x^(-k) or E^(-k t).
  fn reciprocal_of_ratio(&self) -> Option<Expr> {
    let [power] = self.powers.as_slice() else {
      return None;
    };
    // `(1/Pi)^k`
    if let Some((base, Expr::Integer(n))) =
      crate::functions::symbolic_sums::as_power(&sum_ev(power.base.clone()))
      && n < 0
      && matches!(power.slope, Expr::Integer(s) if s > 0)
      && expr_to_rational(&base).is_none()
    {
      return Some(sum_ev(pow2(
        base,
        times2(Expr::Integer(-n), power.slope.clone()),
      )));
    }
    // (A rational ratio gives a number either way.)
    if expr_to_rational(&power.base).is_some()
      && crate::functions::math_ast::try_eval_to_f64(&power.slope).is_some()
      || !expr_to_string(&sum_ev(power.slope.clone())).starts_with('-')
    {
      return None;
    }
    Some(sum_ev(pow2(
      power.base.clone(),
      times2(Expr::Integer(-1), power.slope.clone()),
    )))
  }
}

struct IndexPower {
  base: Expr,
  slope: Expr,
  offset: Expr,
}

impl IndexPower {
  /// `base^slope`, the ratio of successive terms.
  fn ratio(&self) -> Expr {
    sum_ev(pow2(self.base.clone(), self.slope.clone()))
  }
}

fn sum_ev(e: Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e)
}

fn sum_factored(e: Expr) -> Expr {
  crate::functions::polynomial_ast::factored(&e).unwrap_or(e)
}

fn split_summand(body: &Expr, var_name: &str) -> Option<SummandFactors> {
  use crate::functions::calculus_ast::is_constant_wrt;
  fn collect(e: &Expr, inverted: bool, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        collect(left, inverted, out);
        collect(right, !inverted, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        collect(left, inverted, out);
        collect(right, inverted, out);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          collect(a, inverted, out);
        }
      }
      other => match power_parts(other) {
        Some((base, Expr::Integer(-1))) => collect(&base, !inverted, out),
        _ if inverted => out.push(pow2(other.clone(), Expr::Integer(-1))),
        _ => out.push(other.clone()),
      },
    }
  }
  let mut factors = Vec::new();
  collect(body, false, &mut factors);
  let mut split = SummandFactors {
    constants: Vec::new(),
    powers: Vec::new(),
    rest: Vec::new(),
  };
  for factor in factors {
    if is_constant_wrt(&factor, var_name) {
      split.constants.push(factor);
      continue;
    }
    let (factor, sign) = match power_parts(&factor) {
      Some((inner, Expr::Integer(-1))) if power_parts(&inner).is_some() => {
        (inner, -1)
      }
      _ => (factor, 1),
    };
    if let Some((base, exponent)) = power_parts(&factor)
      && is_constant_wrt(&base, var_name)
    {
      let exponent =
        sum_ev(call1("Expand", times(vec![Expr::Integer(sign), exponent])));
      let coefficients = index_coefficients(&exponent, var_name)?;
      let [offset, slope] = <[Expr; 2]>::try_from(coefficients).ok()?;
      split.powers.push(IndexPower {
        base,
        slope,
        offset,
      });
      continue;
    }
    split.rest.push(if sign < 0 {
      pow2(factor, Expr::Integer(-1))
    } else {
      factor
    });
  }
  Some(split)
}

/// `(base, exponent)` of a power in either AST shape.
fn power_parts(e: &Expr) -> Option<(Expr, Expr)> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref().clone(), right.as_ref().clone())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    _ => None,
  }
}

/// The coefficients of a polynomial in the index, lowest first; `None` for
/// anything else.
fn index_coefficients(e: &Expr, var_name: &str) -> Option<Vec<Expr>> {
  let var = Expr::Identifier(var_name.into());
  let is_polynomial = sum_ev(call("PolynomialQ", vec![e.clone(), var.clone()]));
  if !matches!(&is_polynomial, Expr::Identifier(b) if b == "True") {
    return None;
  }
  match &sum_ev(call("CoefficientList", vec![e.clone(), var])) {
    Expr::List(items) => Some(items.to_vec()),
    _ => None,
  }
}

/// `a` with `polynomial(k) = Sum a[l] k (k-1) … (k-l+1)`.
fn falling_factorial_coefficients(
  polynomial: &Expr,
  var_name: &str,
) -> Option<Vec<Expr>> {
  let coefficients = index_coefficients(polynomial, var_name)?;
  let degree = coefficients.len().checked_sub(1)?;
  if degree > 32 {
    return None;
  }
  // Stirling numbers of the second kind, row by row.
  let mut stirling: Vec<i128> = vec![1];
  let mut result = vec![Vec::new(); degree + 1];
  for (p, coefficient) in coefficients.iter().enumerate() {
    for (l, number) in stirling.iter().enumerate() {
      if *number != 0 {
        result[l]
          .push(times(vec![Expr::Integer(*number), coefficient.clone()]));
      }
    }
    if p < degree {
      let mut next = vec![0; stirling.len() + 1];
      for (l, number) in stirling.iter().enumerate() {
        next[l] += number.checked_mul(l as i128)?;
        next[l + 1] += number;
      }
      stirling = next;
    }
  }
  Some(
    result
      .into_iter()
      .map(|terms| sum_ev(call1("Expand", plus(terms))))
      .collect(),
  )
}

/// `polynomial(k + shift)`.
fn shift_index(polynomial: &Expr, var_name: &str, shift: i128) -> Expr {
  if shift == 0 {
    return polynomial.clone();
  }
  let moved = plus2(Expr::Identifier(var_name.into()), Expr::Integer(shift));
  sum_ev(crate::syntax::substitute_variable(
    polynomial, var_name, &moved,
  ))
}

/// The product of the constants of a summand and of the powers of its
/// exponent offsets, and the ratio of successive powers.
fn constant_and_ratio(split: &SummandFactors) -> (Expr, Expr) {
  let mut constant = split.constants.clone();
  for p in &split.powers {
    constant.push(pow2(p.base.clone(), p.offset.clone()));
  }
  let ratio = split.powers.iter().map(IndexPower::ratio).collect();
  (sum_ev(times(constant)), sum_ev(times(ratio)))
}

/// Sum[c P(k) r^k/(k + j)!, {k, min, Infinity}] for a polynomial P. With
/// i = k + j the falling factorials of i sum to i (i-1) … r^i/i! -> r^l E^r;
/// the terms below `min` are taken off again (those of a negative factorial
/// vanish).
fn exponential_series(body: &Expr, var_name: &str, min: i128) -> Option<Expr> {
  let mut split = split_summand(body, var_name)?;
  // The argument of the factorial below the fraction bar.
  let factorial_argument = |f: &Expr| {
    let (base, exponent) = power_parts(f)?;
    match (&base, exponent) {
      (Expr::FunctionCall { name, args }, Expr::Integer(-1))
        if name == "Factorial" && args.len() == 1 =>
      {
        Some(args[0].clone())
      }
      _ => None,
    }
  };
  let (position, argument) = split
    .rest
    .iter()
    .enumerate()
    .find_map(|(i, f)| Some((i, factorial_argument(f)?)))?;
  split.rest.remove(position);
  let j = match index_coefficients(&argument, var_name)?.as_slice() {
    [Expr::Integer(j), Expr::Integer(1)] if j.abs() <= 32 => *j,
    _ => return None,
  };
  let first = (min + j).max(0);
  if first > 32 {
    return None;
  }
  let (constant, ratio) = constant_and_ratio(&split);
  let polynomial =
    shift_index(&times(std::mem::take(&mut split.rest)), var_name, -j);
  let weights = falling_factorial_coefficients(&polynomial, var_name)?;
  let power = |n: i128| match n {
    0 => Expr::Integer(1),
    _ => pow2(ratio.clone(), Expr::Integer(n)),
  };
  let weight = sum_ev(plus(
    weights
      .into_iter()
      .enumerate()
      .map(|(l, a)| times(vec![a, power(l as i128)]))
      .collect(),
  ));
  let series = times(vec![pow(const_expr("E"), ratio.clone()), weight]);
  let mut head = Vec::new();
  for i in 0..first {
    let at_i = crate::syntax::substitute_variable(
      &polynomial,
      var_name,
      &Expr::Integer(i),
    );
    head.push(times(vec![
      Expr::Integer(-1),
      at_i,
      power(i),
      pow2(call1("Factorial", Expr::Integer(i)), Expr::Integer(-1)),
    ]));
  }
  let head = sum_ev(plus(head));
  if first == 0 || matches!(head, Expr::Integer(0)) {
    return Some(sum_ev(times(vec![constant, power(-j), series])));
  }
  let inner = sum_ev(times(vec![power(-j), plus(vec![series, head])]));
  Some(sum_ev(times(vec![constant, sum_factored(inner)])))
}

/// Sum[c P(k) r^k, {k, min, Infinity}] for a polynomial P of positive
/// degree: i (i-1) … (i-l+1) r^i sums to l! r^l/(1 - r)^(l+1).
fn polynomial_geometric_series(
  body: &Expr,
  var_name: &str,
  min: i128,
) -> Option<Expr> {
  let split = split_summand(body, var_name)?;
  if split.powers.is_empty() || split.rest.is_empty() {
    return None;
  }
  let polynomial = shift_index(&times(split.rest.clone()), var_name, min);
  let weights = falling_factorial_coefficients(&polynomial, var_name)?;
  let (constant, ratio) = constant_and_ratio(&split);
  let value = crate::functions::math_ast::try_eval_to_f64(&ratio);
  if value.is_some_and(|r| r.abs() >= 1.0) {
    return None;
  }
  let r = Expr::Identifier("$SumRatio$".into());
  let gap = plus2(Expr::Integer(1), times2(Expr::Integer(-1), r.clone()));
  let mut factorial = 1i128;
  let mut terms = Vec::new();
  for (l, a) in weights.into_iter().enumerate() {
    let l = l as i128;
    factorial = factorial.checked_mul(l.max(1))?;
    terms.push(times(vec![
      a,
      Expr::Integer(factorial),
      pow2(r.clone(), Expr::Integer(l)),
      pow2(gap.clone(), Expr::Integer(-l - 1)),
    ]));
  }
  let closed = sum_ev(call1(
    "Factor",
    times(vec![pow2(r, Expr::Integer(min)), plus(terms)]),
  ));
  let name = "$SumRatio$";
  let closed = match split.reciprocal_of_ratio() {
    Some(inverse) => {
      let flipped = crate::syntax::substitute_variable(
        &closed,
        name,
        &pow2(Expr::Identifier(name.into()), Expr::Integer(-1)),
      );
      let flipped = sum_factored(flipped);
      crate::syntax::substitute_variable(&flipped, name, &inverse)
    }
    None => crate::syntax::substitute_variable(&closed, name, &ratio),
  };
  Some(sum_ev(times(vec![constant, closed])))
}

/// Reduce a rational (num, den) to lowest terms with a positive denominator.
fn tr_reduce(n: i128, d: i128) -> (i128, i128) {
  if d == 0 {
    return (n, 0);
  }
  let g = gcd_i128(n, d).max(1);
  let (mut n, mut d) = (n / g, d / g);
  if d < 0 {
    n = -n;
    d = -d;
  }
  (n, d)
}

fn tr_add(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  tr_reduce(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}
fn tr_mul(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  tr_reduce(a.0 * b.0, a.1 * b.1)
}

/// Parse an evaluated expression as an exact rational (n, d).
fn tr_as_rat(e: &Expr) -> Option<(i128, i128)> {
  match e {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) => Some((*n, *d)),
        _ => None,
      }
    }
    _ => None,
  }
}

/// `CoefficientList[op[body], var]` as a vector of exact rationals, or None if
/// the result isn't a list of rational coefficients (e.g. non-polynomial).
fn tr_coeff_list(
  body: &Expr,
  var_name: &str,
  op: &str,
) -> Option<Vec<(i128, i128)>> {
  let part =
    crate::evaluator::evaluate_expr_to_expr(&call1(op, body.clone())).ok()?;
  // Not a probe of CoefficientList, which complains about a non-polynomial.
  if !crate::functions::polynomial_ast::is_polynomial(&part, var_name) {
    return None;
  }
  let cl = call("CoefficientList", vec![part, id_expr(var_name)]);
  let evaled = crate::evaluator::evaluate_expr_to_expr(&cl).ok()?;
  let Expr::List(items) = &evaled else {
    return None;
  };
  items.iter().map(tr_as_rat).collect()
}

/// Horner evaluation of a polynomial (rational coefficients, ascending degree)
/// at an integer point.
fn tr_poly_eval(coeffs: &[(i128, i128)], x: i128) -> (i128, i128) {
  let mut acc = (0i128, 1i128);
  for c in coeffs.iter().rev() {
    acc = tr_add(tr_mul(acc, (x, 1)), *c);
  }
  acc
}

/// Evaluate the derivative of a polynomial at an integer point.
fn tr_poly_deriv_eval(coeffs: &[(i128, i128)], x: i128) -> (i128, i128) {
  // d/dx sum c_k x^k = sum k c_k x^(k-1).
  let deriv: Vec<(i128, i128)> = coeffs
    .iter()
    .enumerate()
    .skip(1)
    .map(|(k, c)| tr_mul(*c, (k as i128, 1)))
    .collect();
  tr_poly_eval(&deriv, x)
}

/// Exact harmonic number H_a = sum_{k=1}^{a} 1/k (H_0 = 0).
fn tr_harmonic(a: i128) -> (i128, i128) {
  let mut h = (0i128, 1i128);
  for k in 1..=a {
    h = tr_add(h, (1, k));
  }
  h
}

/// Sum of a convergent rational summand with simple integer poles, evaluated
/// in closed form via residues:
/// `Sum[P(n)/Q(n), {n, min, Infinity}] = -sum_r residue_r * H_{min-1-r}`,
/// where r ranges over the (integer, simple) roots of Q. Returns None unless
/// every pole is a simple integer at or below `min-1` and the series converges
/// (the residues sum to zero, i.e. the summand decays like 1/n^2).
fn try_telescoping_rational_sum(
  body: &Expr,
  var_name: &str,
  min: i128,
) -> std::option::Option<Expr> {
  // Trim trailing zero coefficients to get true degrees.
  let trim = |mut v: Vec<(i128, i128)>| {
    while v.len() > 1 && v.last() == Some(&(0, 1)) {
      v.pop();
    }
    v
  };
  let mut num = tr_coeff_list(body, var_name, "Numerator").map_or_default(trim);
  let mut den =
    tr_coeff_list(body, var_name, "Denominator").map_or_default(trim);
  // Woxi's Numerator/Denominator don't split a reciprocal power such as
  // Power[n^2 + n, -1]; in that case the numerator comes back empty. Recover
  // the form 1/Q by inverting the body: if body^-1 is a polynomial Q, the
  // summand is 1/Q.
  if num.is_empty() {
    let recip = pow(body.clone(), Expr::Integer(-1));
    if let Some(q) = tr_coeff_list(&recip, var_name, "Together").map(trim)
      && q.len() > 1
    {
      num = vec![(1, 1)];
      den = q;
    }
  }
  // An empty coefficient list means the numerator/denominator isn't a genuine
  // polynomial in `var`; leave it to other paths.
  if num.is_empty() || den.is_empty() {
    return None;
  }
  let deg_num = num.len() - 1;
  let deg_den = den.len() - 1;
  // Need a genuine rational function that decays at least like 1/n^2.
  if deg_den < deg_num + 2 || deg_den == 0 {
    return None;
  }

  // Find the integer roots of Q with multiplicity. A root at 0 shows up as a
  // run of leading zero coefficients; other integer roots divide the lowest
  // non-zero coefficient (rational root theorem, integer candidates only).
  let mut roots: Vec<i128> = Vec::new();
  // Strip integer denominators so the candidate search works on integers.
  let lcm_den = den.iter().try_fold(1i128, |acc, &(_, d)| {
    let g = gcd_i128(acc, d);
    (acc / g).checked_mul(d)
  })?;
  let int_coeffs: Vec<i128> = den
    .iter()
    .map(|&(n, d)| n.checked_mul(lcm_den / d))
    .collect::<Option<_>>()?;
  // Roots at 0 (trailing zero constant terms).
  let mut lowest = 0usize;
  while lowest < int_coeffs.len() && int_coeffs[lowest] == 0 {
    roots.push(0);
    lowest += 1;
  }
  if lowest >= int_coeffs.len() {
    return None;
  }
  let reduced = &int_coeffs[lowest..];
  let c0 = reduced[0];
  // Candidate integer roots r divide c0 (leading coefficient need not be 1, but
  // for these telescoping cases the relevant roots are integer divisors of c0).
  let c0a = c0.abs();
  for cand in 1..=c0a {
    if c0a % cand != 0 {
      continue;
    }
    for r in [cand, -cand] {
      // Horner test on the integer polynomial.
      let acc = reduced
        .iter()
        .rev()
        .try_fold(0i128, |acc, c| acc.checked_mul(r)?.checked_add(*c))?;
      if acc == 0 {
        roots.push(r);
      }
    }
  }
  // Every pole must be simple and the roots must account for the full degree
  // (Q factors completely over the integers with no repeats).
  if roots.len() != deg_den {
    return None;
  }
  let mut sorted = roots.clone();
  sorted.sort_unstable();
  if sorted.windows(2).any(|w| w[0] == w[1]) {
    return None; // a repeated pole is not handled here
  }
  // No pole may lie inside the summation range [min, Infinity).
  if roots.iter().any(|&r| r > min - 1) {
    return None;
  }

  let mut total = (0i128, 1i128);
  let mut residue_sum = (0i128, 1i128);
  for &r in &roots {
    let pr = tr_poly_eval(&num, r);
    let dpr = tr_poly_deriv_eval(&den, r);
    if dpr.0 == 0 {
      return None;
    }
    // residue = P(r) / Q'(r)
    let c = tr_mul(pr, (dpr.1, dpr.0));
    residue_sum = tr_add(residue_sum, c);
    let h = tr_harmonic(min - 1 - r);
    total = tr_add(total, tr_mul((-c.0, c.1), h));
  }
  // Convergence requires the 1/n coefficient (sum of residues) to vanish.
  if residue_sum.0 != 0 {
    return None;
  }
  let (n, d) = tr_reduce(total.0, total.1);
  Some(crate::functions::math_ast::make_rational(n, d))
}

/// Evaluate an ascending polynomial (rational coefficients) at a rational point.
fn tr_poly_eval_rat(coeffs: &[(i128, i128)], x: (i128, i128)) -> (i128, i128) {
  let mut acc = (0i128, 1i128);
  for c in coeffs.iter().rev() {
    acc = tr_add(tr_mul(acc, x), *c);
  }
  acc
}

/// Evaluate the derivative of an ascending polynomial at a rational point.
fn tr_poly_deriv_eval_rat(
  coeffs: &[(i128, i128)],
  x: (i128, i128),
) -> (i128, i128) {
  let deriv: Vec<(i128, i128)> = coeffs
    .iter()
    .enumerate()
    .skip(1)
    .map(|(k, c)| tr_mul(*c, (k as i128, 1)))
    .collect();
  tr_poly_eval_rat(&deriv, x)
}

/// Sum of a convergent rational summand with simple RATIONAL poles whose
/// residues cancel within each fractional class, telescoping to an exact
/// rational, e.g. `Sum[1/(4 n^2 - 1), {n, 1, Infinity}] = 1/2`. Generalizes
/// `try_telescoping_rational_sum` (integer poles) via the residue/digamma
/// identity `Sum[P/Q] = -sum_r residue_r * PolyGamma[0, min - r]`, with
/// `PolyGamma[0, q0 + m] = PolyGamma[0, q0] + sum_{j<m} 1/(q0 + j)`. The
/// transcendental `PolyGamma[0, q0]` terms cancel only when the residues in each
/// fractional class `q0` sum to zero; otherwise the value is transcendental
/// (e.g. `Sum[1/(9 n^2 - 1)]` involves Pi) and is left unevaluated.
fn try_rational_pole_telescoping_sum(
  body: &Expr,
  var_name: &str,
  min: i128,
) -> std::option::Option<Expr> {
  use std::collections::{HashMap, HashSet};
  let trim = |mut v: Vec<(i128, i128)>| {
    while v.len() > 1 && v.last() == Some(&(0, 1)) {
      v.pop();
    }
    v
  };
  let mut num = tr_coeff_list(body, var_name, "Numerator").map_or_default(trim);
  let mut den =
    tr_coeff_list(body, var_name, "Denominator").map_or_default(trim);
  if num.is_empty() {
    let recip = pow(body.clone(), Expr::Integer(-1));
    if let Some(q) = tr_coeff_list(&recip, var_name, "Together").map(trim)
      && q.len() > 1
    {
      num = vec![(1, 1)];
      den = q;
    }
  }
  if num.is_empty() || den.is_empty() {
    return None;
  }
  let deg_num = num.len() - 1;
  let deg_den = den.len() - 1;
  // Need a genuine rational function that decays at least like 1/n^2.
  if deg_den < deg_num + 2 || deg_den == 0 {
    return None;
  }

  // Integer-clear the denominator for the rational-root search.
  let lcm_den = den.iter().fold(1i128, |acc, &(_, d)| {
    let g = gcd_i128(acc, d);
    acc / g * d
  });
  let mut int_coeffs: Vec<i128> =
    den.iter().map(|&(n, d)| n * (lcm_den / d)).collect();
  let mut roots: Vec<(i128, i128)> = Vec::new();
  // Factor out n (root 0); a repeated zero root is not handled here.
  let mut zero_mult = 0;
  while int_coeffs.len() > 1 && int_coeffs[0] == 0 {
    zero_mult += 1;
    int_coeffs.remove(0);
  }
  if zero_mult > 1 {
    return None;
  }
  if zero_mult == 1 {
    roots.push((0, 1));
  }
  // Rational root theorem on the reduced (nonzero constant term) polynomial.
  if int_coeffs.len() > 1 {
    const LIMIT: i128 = 100_000;
    let c0 = int_coeffs[0].abs();
    let cd = int_coeffs[int_coeffs.len() - 1].abs();
    if c0 == 0 || c0 > LIMIT || cd > LIMIT {
      return None;
    }
    let divisors =
      |m: i128| -> Vec<i128> { (1..=m).filter(|d| m % d == 0).collect() };
    let rat: Vec<(i128, i128)> = int_coeffs.iter().map(|&c| (c, 1)).collect();
    let mut seen: HashSet<(i128, i128)> = HashSet::new();
    for p in divisors(c0) {
      for q in divisors(cd) {
        for sgn in [1i128, -1] {
          let r = tr_reduce(sgn * p, q);
          if !seen.insert(r) {
            continue;
          }
          if tr_poly_eval_rat(&rat, r) == (0, 1) {
            roots.push(r);
          }
        }
      }
    }
  }
  // Q must split completely into distinct rational linear factors.
  if roots.len() != deg_den {
    return None;
  }
  // Every pole must lie strictly below the integer summation start, so q = min-r
  // is positive and no integer pole falls in [min, Infinity).
  for &r in &roots {
    if r.0 >= min * r.1 {
      return None;
    }
  }

  let mut total = (0i128, 1i128);
  let mut residue_sum = (0i128, 1i128);
  let mut class_residue: HashMap<(i128, i128), (i128, i128)> = HashMap::new();
  for &r in &roots {
    let pr = tr_poly_eval_rat(&num, r);
    let dpr = tr_poly_deriv_eval_rat(&den, r);
    if dpr.0 == 0 {
      return None;
    }
    let c = tr_mul(pr, (dpr.1, dpr.0)); // residue = P(r)/Q'(r)
    residue_sum = tr_add(residue_sum, c);
    // q = min - r, decomposed as q0 + m with q0 in (0, 1], m >= 0.
    let q = tr_add((min, 1), (-r.0, r.1));
    if q.0 <= 0 {
      return None;
    }
    let floor = q.0.div_euclid(q.1);
    let frac = tr_reduce(q.0 - floor * q.1, q.1);
    let (q0, m) = if frac.0 == 0 {
      ((1, 1), floor - 1)
    } else {
      (frac, floor)
    };
    if m > 100_000 {
      return None; // guard against overflow in the harmonic accumulation
    }
    let e = class_residue.entry(q0).or_insert((0, 1));
    *e = tr_add(*e, c);
    // inner = sum_{j=0}^{m-1} 1/(q0 + j)
    let mut inner = (0i128, 1i128);
    for j in 0..m {
      let denom = tr_add(q0, (j, 1));
      inner = tr_add(inner, (denom.1, denom.0));
    }
    total = tr_add(total, tr_mul((-c.0, c.1), inner));
  }
  // Convergence (sum of residues zero) and a rational value (each fractional
  // class cancels, so the transcendental PolyGamma[0, q0] terms drop out).
  if residue_sum.0 != 0 {
    return None;
  }
  if class_residue.values().any(|v| v.0 != 0) {
    return None;
  }
  let (n, d) = tr_reduce(total.0, total.1);
  Some(crate::functions::math_ast::make_rational(n, d))
}

fn try_infinite_sum(
  body: &Expr,
  var_name: &str,
  min: i128,
) -> Result<Option<Expr>, InterpreterError> {
  // Terms with a factorial start where its argument reaches zero:
  // `2^n/(n + 1)!` from -2 is `2^(n - 1)/n!` from 0.
  if min < 0
    && let Ok(body) =
      &crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(body))
    && crate::functions::dsolve_tools::mentions_head(body, "Factorial")
  {
    let term = |k: &Expr| {
      crate::quietly(|| {
        crate::evaluator::evaluate_expr_to_expr(
          &crate::syntax::substitute_index_variable(body, var_name, k),
        )
      })
    };
    let mut first = min;
    while first < 0 && matches!(term(&Expr::Integer(first))?, Expr::Integer(0))
    {
      first += 1;
    }
    let shifted = term(&plus2(id_expr(var_name), Expr::Integer(first)))?;
    let whole = Expr::List(
      vec![id_expr(var_name), Expr::Integer(0), id_expr("Infinity")].into(),
    );
    let sum = crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&call(
        "Sum",
        vec![shifted, whole],
      ))
    })?;
    if !crate::functions::dsolve_tools::mentions_head(&sum, "Sum") {
      return Ok(Some(sum));
    }
  }

  // Geometric series Sum[c base^var, {var, m, Infinity}].
  if min >= 0
    && let Some(result) = geometric_series(body, var_name, min)
  {
    return Ok(Some(result));
  }

  if let Some(result) =
    crate::functions::infinite_sums::zeta_series(body, var_name, min)
  {
    return Ok(Some(result));
  }

  // Exponential series Sum[c P(var) base^var/(var + j)!, {var, m, Infinity}].
  if min >= 0
    && let Some(result) = exponential_series(body, var_name, min)
  {
    return Ok(Some(result));
  }

  // Taylor series of the circular / hyperbolic functions:
  //   Sum[(-1)^n x^(2n+1)/(2n+1)!, {n, 0, Inf}] = Sin[x]
  //   Sum[(-1)^n x^(2n)/(2n)!,     {n, 0, Inf}] = Cos[x]
  //   Sum[x^(2n+1)/(2n+1)!,        {n, 0, Inf}] = Sinh[x]
  //   Sum[x^(2n)/(2n)!,            {n, 0, Inf}] = Cosh[x]
  // including shifted spellings. With b = 2j + p (p the parity selecting the
  // function) and s the term ratio sign, Sum[s^n x^(2n+b)/(2n+b)!, {n, min,
  // Inf}] = s^(min+j) (F[x] - Sum[s^k x^(2k+p)/(2k+p)!, {k, 0, min+j-1}]).
  // Re-indexing by k = n + j gives the s^j prefactor while the dropped head
  // terms keep their own s^k signs. A base exponent offset b' /= b
  // contributes a plain x^(b'-b) factor (e.g. Sum[(-1)^n x^(2n)/(2n+1)!] =
  // Sin[x]/x). The dropped head terms are put over a common denominator, the
  // way wolframscript prints them (e.g. (-6 x + x^3 + 6 Sin[x])/6).
  if min >= 0
    && let Some(series) = match_factorial_trig_series(body, var_name)
  {
    let j = series.fact_off / 2;
    let p = series.fact_off % 2;
    let shift = min + j;
    let func = match (series.alternating, p) {
      (true, 1) => "Sin",
      (true, 0) => "Cos",
      (false, 1) => "Sinh",
      _ => "Cosh",
    };
    // Overall sign s^j * sign0. wolframscript distributes this sign into the
    // head-corrected sum (`x - Sin[x]`) but keeps any other coefficient
    // factored outside of it (`2*(-x + Sin[x])`, `(-x + Sin[x])/x`), so the
    // sign goes into the terms and the rest stays an outer product.
    let negate = (series.alternating && j % 2 != 0) ^ (series.sign0 < 0);
    let signed = |e: Expr, flip: bool| {
      if flip {
        crate::functions::math_ast::times_ast(&[Expr::Integer(-1), e])
      } else {
        Ok(e)
      }
    };
    let f_call = call1(func, series.base.clone());
    let mut terms = vec![signed(f_call, negate)?];
    // Subtract the head terms x^(2k+p)/(2k+p)! for k = 0 .. shift-1; each
    // carries its own alternating sign from the re-indexed series.
    for k in 0..shift {
      let exponent = 2 * k + p;
      let head = if exponent == 0 {
        Expr::Integer(1)
      } else if exponent == 1 {
        series.base.clone()
      } else {
        pow2(series.base.clone(), Expr::Integer(exponent))
      };
      let head = if exponent > 1 {
        crate::functions::math_ast::divide_ast(&[
          head,
          call1("Factorial", Expr::Integer(exponent)),
        ])?
      } else {
        head
      };
      let flip = !negate ^ (series.alternating && k % 2 != 0);
      terms.push(signed(head, flip)?);
    }
    // wolframscript prints the head-corrected sum over a common denominator.
    let inner = crate::functions::math_ast::plus_ast(&terms)?;
    let inner = crate::evaluator::evaluate_function_call_ast(
      "Together",
      std::slice::from_ref(&inner),
    )
    .unwrap_or(inner);
    let mut outer: Vec<Expr> = Vec::new();
    if !matches!(series.coeff, Expr::Integer(1)) {
      outer.push(series.coeff.clone());
    }
    if series.base_off != series.fact_off {
      outer.push(pow2(
        series.base.clone(),
        Expr::Integer(series.base_off - series.fact_off),
      ));
    }
    let closed = if outer.is_empty() {
      inner
    } else {
      outer.push(inner);
      crate::functions::math_ast::times_ast(&outer)?
    };
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&closed)?));
  }

  // Logarithmic series Sum[base^k/k, {k, 1, Infinity}] = -Log[1 - base]
  // (the Mercator/Taylor series for -Log[1-x]). A numeric base needs
  // |base| < 1 to converge; a symbolic base yields the formal result.
  if min == 1
    && let Some((coeff, base)) = match_log_geometric(body, var_name)
  {
    // The Mercator series Sum[base^k/k] converges on the real interval
    // [-1, 1): base == 1 is the divergent harmonic series, |base| > 1
    // diverges, but base == -1 converges conditionally to -Log[2]. (A
    // complex base on the unit circle, e.g. I, also converges and is left
    // to the formal closed form.)
    if let Some(b) = crate::functions::math_ast::try_eval_to_f64(&base)
      && !(-1.0..1.0).contains(&b)
    {
      return Ok(None);
    }
    // -coeff * Log[1 - base]
    let log_term = call1(
      "Log",
      plus2(Expr::Integer(1), times2(Expr::Integer(-1), base)),
    );
    let closed = times(vec![Expr::Integer(-1), coeff, log_term]);
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&closed)?));
  }

  // Alternating p-series Sum[(-1)^(n+c)/n^s, {n, 1, Infinity}] = sign *
  // DirichletEta[s] (sign = -(-1)^c). Covers the cases the Mercator block above
  // misses — the (-1)^(n+1) sign convention and s >= 2 (e.g. Pi^2/12).
  if min == 1
    && let Some((sign, s)) = match_alternating_reciprocal_power(body, var_name)
    && s >= 1
  {
    let eta = call1("DirichletEta", Expr::Integer(s as i128));
    let result = if sign < 0 {
      crate::functions::math_ast::times_ast(&[Expr::Integer(-1), eta])?
    } else {
      eta
    };
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // Arithmetico-geometric series Sum[c P(k) r^k, {k, m, Infinity}].
  if min >= 0
    && let Some(result) = polynomial_geometric_series(body, var_name, min)
  {
    return Ok(Some(result));
  }

  // Try Leibniz formula: Sum[(-1)^k / (2k+1), {k, 0, Infinity}] = Pi/4
  if min == 0 && is_leibniz_body(body, var_name) {
    return Ok(Some(div2(const_expr("Pi"), Expr::Integer(4))));
  }

  // Sums over the odd positive integers 1, 3, 5, …:
  //   Sum[1/(2n-1)^s, {n, 1, Inf}]          = DirichletLambda[s]   (s >= 2)
  //   Sum[(-1)^(n+1)/(2n-1)^s, {n, 1, Inf}] = DirichletBeta[s]     (s >= 1)
  // (and the (2n+1), {n, 0, …} spellings). The lambda/beta closed forms match
  // wolframscript (Pi^2/8, Pi/4, Pi^3/32, …). Non-alternating s == 1 is the
  // divergent Sum[1/(2n-1)] and is excluded.
  if let Some((alternating, sign, s)) =
    match_odd_reciprocal(body, var_name, min)
    && (alternating && s >= 1 || !alternating && s >= 2)
  {
    let func = if alternating {
      "DirichletBeta"
    } else {
      "DirichletLambda"
    };
    let call = call1(func, Expr::Integer(s as i128));
    let result = if sign < 0 {
      crate::functions::math_ast::times_ast(&[Expr::Integer(-1), call])?
    } else {
      call
    };
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // Reciprocal power of a pure multiple of the index:
  //   Sum[1/(a n)^s, {n, 1, Inf}] = Zeta[s] / a^s  (s >= 2)
  // e.g. Sum[1/(2n)^2] = Pi^2/24, Sum[1/(a n)^2] = Pi^2/(6 a^2). The pure-`n`
  // base (a == 1) is left to the plain Zeta[s] p-series handler below.
  if min == 1
    && let Some((a, s)) = match_scaled_reciprocal_power(body, var_name)
    && s >= 2
  {
    let zeta = call1("Zeta", Expr::Integer(s as i128));
    let a_pow = pow2(a, Expr::Integer(-(s as i128)));
    let result = crate::functions::math_ast::times_ast(&[zeta, a_pow])?;
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // For min < 1, compute initial terms and delegate to min=1 case:
  // Bessel series Sum[c base^var/var!^2, {var, m, Infinity}] for m = 0 and
  // (with c == 1) m = 1, the latter as -1 + the m = 0 value.
  if (min == 0 || min == 1)
    && let Some((coeff, base)) = match_bessel_series(body, var_name)?
    && (min == 0 || matches!(coeff, Expr::Integer(1)))
  {
    let series = bessel_square_factorial_series(&base)?;
    let result = if min == 0 {
      times(vec![coeff, series])
    } else {
      plus(vec![Expr::Integer(-1), series])
    };
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // A symbolic geometric term times a rational function of the index with
  // simple poles at integer shifts, e.g. Sum[x^n/(n (n + 1)), {n, 1, Inf}]:
  // each partial fraction is a shifted Mercator series.
  if let Some(result) =
    try_geometric_partial_fraction_sum(body, var_name, min, 1)?
  {
    return Ok(Some(result));
  }

  if min < 0
    && let Some(result) = geometric_series_from_below(body, var_name, min)
  {
    return Ok(Some(result));
  }

  // Sum[f(n), {n, min, Infinity}] = f(min) + f(min+1) + ... + f(0) + Sum[f(n), {n, 1, Infinity}]
  if min < 1 {
    if let Some(tail_sum) = try_infinite_sum(body, var_name, 1)? {
      let mut acc = tail_sum;
      for k in min..1 {
        let substituted = crate::syntax::substitute_index_variable(
          body,
          var_name,
          &Expr::Integer(k),
        );
        let val = crate::quietly(|| {
          crate::evaluator::evaluate_expr_to_expr(&substituted)
        })?;
        acc = crate::functions::math_ast::plus_ast(&[acc, val])?;
      }
      return Ok(Some(acc));
    }
    return Ok(None);
  }

  // Convergent rational summand with simple integer poles telescopes to an
  // exact rational, e.g. Sum[1/(n(n+1)), {n, 1, Infinity}] = 1. Handled for
  // any finite lower bound >= 1.
  if let Some(result) = try_telescoping_rational_sum(body, var_name, min) {
    return Ok(Some(result));
  }

  // Same idea, but for simple rational poles whose residues cancel within each
  // fractional class, e.g. Sum[1/(4 n^2 - 1), {n, 1, Infinity}] = 1/2.
  if let Some(result) = try_rational_pole_telescoping_sum(body, var_name, min) {
    return Ok(Some(result));
  }

  // For min > 1, reduce to the min = 1 series and subtract the head terms,
  // e.g. Sum[r^n, {n, 2, Infinity}] = Sum[r^n, {n, 1, Infinity}] - r. This only
  // fires when the min = 1 series itself has a closed form, so it inherits that
  // form's exactness and stays unevaluated otherwise (no new form divergence).
  if min > 1 {
    if let Some(base_sum) = try_infinite_sum(body, var_name, 1)? {
      let mut acc = base_sum;
      for k in 1..min {
        let substituted = crate::syntax::substitute_index_variable(
          body,
          var_name,
          &Expr::Integer(k),
        );
        let val = crate::evaluator::evaluate_expr_to_expr(&substituted)?;
        let neg =
          crate::functions::math_ast::times_ast(&[Expr::Integer(-1), val])?;
        acc = crate::functions::math_ast::plus_ast(&[acc, neg])?;
      }
      return Ok(Some(acc));
    }
    return Ok(None);
  }

  if min != 1 {
    return Ok(None);
  }

  // Try to detect the pattern 1/var^s (i.e., var^(-s))
  // The body for 1/n^2 is: Times[1, Power[Power[n, 2], -1]]
  // which evaluates/simplifies to Power[n, -2] conceptually,
  // but in practice we need to match the AST structure.
  if let Some(s) = match_reciprocal_power(body, var_name) {
    if s >= 2 && s % 2 == 0 {
      // Zeta(s) for even s: (-1)^(s/2+1) * B_s * (2*Pi)^s / (2 * s!)
      return Ok(Some(zeta_even(s)?));
    }
    // Odd s >= 3: no known closed form in terms of Pi (returns Zeta[s])
    if s >= 3 && s % 2 == 1 {
      return Ok(Some(call1("Zeta", Expr::Integer(s as i128))));
    }
  }

  // Symbolic exponent p-series: Sum[var^e, {var, 1, Infinity}] = Zeta[-e], the
  // Riemann zeta function. For example Sum[1/n^s] = Sum[n^(-s)] = Zeta[s] and
  // Sum[n^s] = Zeta[-s]. Numeric exponents are handled by the reciprocal-power
  // path above; here we only take over when the exponent is symbolic.
  if let Some(zeta_arg) = match_symbolic_p_series_exponent(body, var_name)? {
    return Ok(Some(call1("Zeta", zeta_arg)));
  }

  // Sum[1/c^i, {i, 1, Infinity}] = 1/(c-1) for integer c > 1
  // Detect body = 1/c^var (Divide form)
  if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left,
    right,
  } = body
    && matches!(left.as_ref(), Expr::Integer(1))
    && let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } = right.as_ref()
    && matches!(exp.as_ref(), Expr::Identifier(name) if name == var_name)
    && let Some(c) = expr_to_i128(base)
    && c > 1
  {
    // Sum = 1/(c-1)
    return Ok(Some(crate::functions::math_ast::make_rational(1, c - 1)));
  }

  Ok(None)
}

/// Match `c base^var / var!^2` (c and base free of `var`), returning
/// `(c, base)`.
fn match_bessel_series(
  body: &Expr,
  var_name: &str,
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  let has_factorial = |e: &Expr| {
    crate::syntax::expr_to_string(e).contains('!')
      || crate::syntax::expr_to_string(e).contains("Factorial")
  };
  if !has_factorial(body) {
    return Ok(None);
  }
  let fact = call1("Factorial", Expr::Identifier(var_name.to_string()));
  let scaled = crate::evaluator::evaluate_expr_to_expr(&times(vec![
    body.clone(),
    pow2(fact, Expr::Integer(2)),
  ]))?;
  if has_factorial(&scaled) {
    return Ok(None);
  }
  Ok(match_geometric_base(&scaled, var_name))
}

/// The closed form of Sum[base^n/n!^2, {n, 0, Infinity}]: with base = k r
/// for a numeric factor k, BesselI[0, 2 Sqrt[k] Sqrt[r]], or
/// BesselJ[0, 2 Sqrt[-k] Sqrt[r]] when k points into the left half-plane
/// (Sum[(-x)^n/n!^2, …] is BesselJ[0, 2 Sqrt[x]]).
fn bessel_square_factorial_series(
  base: &Expr,
) -> Result<Expr, InterpreterError> {
  let base = crate::evaluator::evaluate_expr_to_expr(base)?;
  let is_number = |e: &Expr| {
    matches!(
      crate::evaluator::evaluate_expr_to_expr(&call1("NumericQ", e.clone())),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  };
  let (k, rest) = match &base {
    e if is_number(e) => (e.clone(), None),
    Expr::FunctionCall { name, args } if name == "Times" => {
      let (nums, syms): (Vec<Expr>, Vec<Expr>) =
        args.iter().cloned().partition(|a| is_number(a));
      let k = crate::evaluator::evaluate_expr_to_expr(&times(nums))?;
      let rest = if syms.len() == 1 {
        syms.into_iter().next().unwrap()
      } else {
        times(syms)
      };
      (k, Some(rest))
    }
    other => (Expr::Integer(1), Some(other.clone())),
  };
  let part = |head: &str| -> Result<f64, InterpreterError> {
    let v = crate::evaluator::evaluate_expr_to_expr(&call1(head, k.clone()))?;
    Ok(crate::functions::math_ast::try_eval_to_f64(&v).unwrap_or(0.0))
  };
  let (re, im) = (part("Re")?, part("Im")?);
  let left = re < 0.0 || (re == 0.0 && im < 0.0);
  let (head, k) = if left {
    (
      "BesselJ",
      crate::evaluator::evaluate_expr_to_expr(&times(vec![
        Expr::Integer(-1),
        k,
      ]))?,
    )
  } else {
    ("BesselI", k)
  };
  let mut arg = vec![Expr::Integer(2), call1("Sqrt", k)];
  if let Some(r) = rest {
    arg.push(call1("PowerExpand$Inner", call1("Sqrt", r)));
  }
  let arg = crate::evaluator::evaluate_expr_to_expr(&times(arg))?;
  Ok(call(head, vec![Expr::Integer(0), arg]))
}

/// Sum[c b^var R[var], {var, min, Infinity, step}] (step 1 or 2) for a
/// symbolic ratio `b` and a rational `R` whose partial fractions are all
/// `A/(var + a)` with integer `a` and `min + a >= 1`. Each fraction is
/// b^(-a) times a tail of a logarithmic series in m = var + a: over all m
/// it is -Log[1 - b]; over the odd m ArcTanh[b], over the even m
/// -Log[1 - b^2]/2. The total is brought over a common denominator, as
/// wolframscript renders it:
///   Sum[x^n/(n (n + 1)), {n, 1, Infinity}] = (x + Log[1 - x] - x Log[1 - x])/x
fn try_geometric_partial_fraction_sum(
  body: &Expr,
  var_name: &str,
  min: i128,
  step: i128,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as ev;
  use crate::functions::calculus_ast::is_constant_wrt;
  if !(step == 1 || step == 2) {
    return Ok(None);
  }
  let var = Expr::Identifier(var_name.to_string());
  let body = ev(body)?;
  let factors: Vec<Expr> = match &body {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    other => vec![other.clone()],
  };
  let power_parts = |e: &Expr| -> Option<(Expr, Expr)> {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some((left.as_ref().clone(), right.as_ref().clone())),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        Some((args[0].clone(), args[1].clone()))
      }
      _ => None,
    }
  };
  let mut base: Option<Expr> = None;
  let mut coeff = Vec::new();
  let mut rational = Vec::new();
  for f in factors {
    if is_constant_wrt(&f, var_name) {
      coeff.push(f);
      continue;
    }
    if base.is_none()
      && let Some((b, e)) = power_parts(&f)
      && matches!(&e, Expr::Identifier(v) if v == var_name)
      && is_constant_wrt(&b, var_name)
    {
      base = Some(b);
      continue;
    }
    rational.push(f);
  }
  let Some(base) = base else {
    return Ok(None);
  };
  if rational.is_empty()
    || crate::functions::math_ast::try_eval_to_f64(&base).is_some()
  {
    return Ok(None);
  }
  let r = times(rational);
  for part in ["Numerator", "Denominator"] {
    let side = ev(&call1(part, r.clone()))?;
    let poly = ev(&call("PolynomialQ", vec![side, var.clone()]))?;
    if !matches!(&poly, Expr::Identifier(t) if t == "True") {
      return Ok(None);
    }
  }
  let apart = ev(&call("Apart", vec![r, var.clone()]))?;
  let terms: Vec<Expr> = match &apart {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    other => vec![other.clone()],
  };
  let neg = |e: Expr| times(vec![Expr::Integer(-1), e]);
  // Sum of b^m/m over m >= 1 (step 1), or over the odd (m >= 1) or even
  // (m >= 2) m (step 2), with the first index of that range.
  let full_series = |parity_odd: bool| -> (Expr, i128) {
    if step == 1 {
      let l = call1("Log", plus2(Expr::Integer(1), neg(base.clone())));
      (neg(l), 1)
    } else if parity_odd {
      (call1("ArcTanh", base.clone()), 1)
    } else {
      let b2 = pow2(base.clone(), Expr::Integer(2));
      let l = call1("Log", plus2(Expr::Integer(1), neg(b2)));
      (div2(neg(l), Expr::Integer(2)), 2)
    }
  };
  let mut pieces = Vec::new();
  for t in terms {
    let num = ev(&call1("Numerator", t.clone()))?;
    let den = ev(&call1("Denominator", t.clone()))?;
    if !is_constant_wrt(&num, var_name) {
      return Ok(None);
    }
    let degree = ev(&call("Exponent", vec![den.clone(), var.clone()]))?;
    if !matches!(degree, Expr::Integer(1)) {
      return Ok(None);
    }
    let lead = ev(&call("Coefficient", vec![den.clone(), var.clone()]))?;
    if !is_constant_wrt(&lead, var_name) {
      return Ok(None);
    }
    let shift = ev(&plus2(div2(den, lead.clone()), neg(var.clone())))?;
    let Some(a) = expr_to_i128(&shift) else {
      return Ok(None);
    };
    let first = min + a;
    if first < 1 {
      return Ok(None);
    }
    let (series, start) = full_series(first.rem_euclid(2) == 1);
    // Drop the terms of the series before `first`.
    let mut tail = vec![series];
    let mut m = start;
    while m < first {
      tail.push(neg(div2(
        pow2(base.clone(), Expr::Integer(m)),
        Expr::Integer(m),
      )));
      m += step;
    }
    pieces.push(times(vec![
      div2(num, lead),
      pow2(base.clone(), Expr::Integer(-a)),
      plus(tail),
    ]));
  }
  coeff.push(plus(pieces));
  let total = ev(&times(coeff))?;
  Ok(Some(ev(&call1("Together", total))?))
}

/// Match the pattern `1/var^s` in the body expression.
/// Returns Some(s) if the body is equivalent to var^(-s) with s a positive integer.
/// Decompose `expr` into multiplicative numerator and denominator factors,
/// flattening nested Times and turning Divide into a denominator factor.
fn collect_factors(
  expr: &Expr,
  num: &mut Vec<Expr>,
  den: &mut Vec<Expr>,
  invert: bool,
) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      collect_factors(left, num, den, invert);
      collect_factors(right, num, den, invert);
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        collect_factors(a, num, den, invert);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      collect_factors(left, num, den, invert);
      collect_factors(right, num, den, !invert);
    }
    _ => {
      if invert {
        den.push(expr.clone());
      } else {
        num.push(expr.clone());
      }
    }
  }
}

/// If `e` is an integer-linear function of `var` (`coeff*var + const`), return
/// `(coeff, const)`. Determined by evaluating at var = 0, 1, 2.
fn linear_in_var(e: &Expr, var: &str) -> Option<(i128, i128)> {
  let at = |v: i128| -> Option<i128> {
    let s = crate::syntax::substitute_index_variable(e, var, &Expr::Integer(v));
    match crate::evaluator::evaluate_expr_to_expr(&s).ok()? {
      Expr::Integer(n) => Some(n),
      _ => None,
    }
  };
  let (e0, e1, e2) = (at(0)?, at(1)?, at(2)?);
  let coeff = e1 - e0;
  if e2 - e1 != coeff {
    return None;
  }
  Some((coeff, e0))
}

/// Match an alternating reciprocal-power summand `(-1)^(c*var+d) / var^s`
/// (with `c` odd, so the sign genuinely alternates). The infinite sum is
/// `sign * DirichletEta[s]` where `sign = -(-1)^d` — i.e. `(-1)^n/n^s` sums to
/// `-eta(s)` and `(-1)^(n+1)/n^s` to `+eta(s)`. Returns `(sign, s)`.
fn match_alternating_reciprocal_power(
  body: &Expr,
  var_name: &str,
) -> Option<(i32, i64)> {
  let mut num: Vec<Expr> = Vec::new();
  let mut den: Vec<Expr> = Vec::new();
  collect_factors(body, &mut num, &mut den, false);

  // Find and remove a (-1)^(linear) factor in the numerator.
  let mut sign: Option<i32> = None;
  let mut rest_num: Vec<Expr> = Vec::new();
  for f in num {
    if sign.is_none()
      && let Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } = &f
      && matches!(left.as_ref(), Expr::Integer(-1))
      && let Some((coeff, c)) = linear_in_var(right, var_name)
      && coeff % 2 != 0
    {
      sign = Some(if c.rem_euclid(2) == 0 { -1 } else { 1 });
    } else {
      rest_num.push(f);
    }
  }
  let sign = sign?;

  // The remaining factors must form 1/var^s.
  let one = Expr::Integer(1);
  let numerator = match rest_num.len() {
    0 => one.clone(),
    1 => rest_num.into_iter().next().unwrap(),
    _ => times(rest_num),
  };
  let remaining = if den.is_empty() {
    numerator
  } else {
    let denominator = if den.len() == 1 {
      den.into_iter().next().unwrap()
    } else {
      times(den)
    };
    div2(numerator, denominator)
  };
  let s = match_reciprocal_power(&remaining, var_name)?;
  Some((sign, s))
}

/// A factorial power-series summand matched by
/// [`match_factorial_trig_series`]:
/// `coeff * sign0 * s^var * base^(2 var + base_off) / (2 var + fact_off)!`
/// with `s = -1` when `alternating` (from a `(-1)^(odd var + d)` factor,
/// `sign0 = (-1)^d`) and `s = 1` otherwise.
struct FactorialTrigSeries {
  coeff: Expr,
  base: Expr,
  alternating: bool,
  sign0: i32,
  fact_off: i128,
  base_off: i128,
}

/// Match the Taylor-series summand of the circular / hyperbolic functions:
/// `c * (-1)^(k var + d) * base^(2 var + b') / (2 var + b)!` (the sign factor
/// and the base power each optional). Such sums fold to Sin / Cos (with the
/// alternating sign) or Sinh / Cosh (without), per the parity of `b`.
fn match_factorial_trig_series(
  body: &Expr,
  var_name: &str,
) -> Option<FactorialTrigSeries> {
  fn as_power(f: &Expr) -> Option<(&Expr, &Expr)> {
    match f {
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
    }
  }
  let is_const =
    |e: &Expr| crate::functions::calculus_ast::is_constant_wrt(e, var_name);

  let mut num: Vec<Expr> = Vec::new();
  let mut den: Vec<Expr> = Vec::new();
  collect_factors(body, &mut num, &mut den, false);

  // Fold explicit `f^-1` numerator factors into the denominator so that
  // `x^(2n+1) Factorial[2n+1]^-1` matches like the Divide spelling.
  num.retain(|f| {
    if let Some((b, e)) = as_power(f)
      && matches!(e, Expr::Integer(-1))
    {
      den.push(b.clone());
      false
    } else {
      true
    }
  });

  // The denominator must contain exactly one Factorial[2 var + b] factor;
  // any other factor must be free of the variable (a coefficient divisor).
  let mut fact_off: Option<i128> = None;
  let mut coeff_den: Vec<Expr> = Vec::new();
  for f in den {
    if fact_off.is_none()
      && let Expr::FunctionCall { name, args } = &f
      && name == "Factorial"
      && args.len() == 1
      && let Some((2, b)) = linear_in_var(&args[0], var_name)
    {
      fact_off = Some(b);
      continue;
    }
    if !is_const(&f) {
      return None;
    }
    coeff_den.push(f);
  }
  let fact_off = fact_off?;
  if fact_off < 0 {
    return None;
  }

  // The numerator may contain a `(-1)^(odd var + d)` sign factor and a
  // `base^(2 var + b')` power; everything else must be a coefficient.
  let mut alternating = false;
  let mut sign0 = 1i32;
  let mut base: Option<(Expr, i128)> = None;
  let mut coeff_num: Vec<Expr> = Vec::new();
  for f in num {
    if let Some((pb, pe)) = as_power(&f) {
      if !alternating
        && matches!(pb, Expr::Integer(-1))
        && let Some((k, d)) = linear_in_var(pe, var_name)
        && k % 2 != 0
      {
        alternating = true;
        sign0 = if d.rem_euclid(2) == 0 { 1 } else { -1 };
        continue;
      }
      if base.is_none()
        && is_const(pb)
        && let Some((2, bp)) = linear_in_var(pe, var_name)
      {
        base = Some((pb.clone(), bp));
        continue;
      }
    }
    if !is_const(&f) {
      return None;
    }
    coeff_num.push(f);
  }
  // Without an explicit base power the series is evaluated at base = 1
  // (e.g. Sum[(-1)^n/(2n+1)!] = Sin[1]).
  let (base, base_off) = base.unwrap_or((Expr::Integer(1), fact_off));

  let numerator = match coeff_num.len() {
    0 => Expr::Integer(1),
    1 => coeff_num.into_iter().next().unwrap(),
    _ => times(coeff_num),
  };
  let coeff = if coeff_den.is_empty() {
    numerator
  } else {
    let denominator = if coeff_den.len() == 1 {
      coeff_den.into_iter().next().unwrap()
    } else {
      times(coeff_den)
    };
    div2(numerator, denominator)
  };

  Some(FactorialTrigSeries {
    coeff,
    base,
    alternating,
    sign0,
    fact_off,
    base_off,
  })
}

/// Like `match_reciprocal_power` but for an arbitrary (var-dependent) base:
/// recognizes `1/base^s` written as `Power[base, -s]`, `Divide[1, Power[base,
/// s]]`, `Divide[1, base]`, or `Power[Power[base, s], -1]`. Returns `(base, s)`.
fn match_reciprocal_power_general(
  expr: &Expr,
  var_name: &str,
) -> Option<(Expr, i64)> {
  let has_var =
    |e: &Expr| crate::functions::polynomial_ast::contains_var(e, var_name);
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let e = get_integer(right)?;
      if e < 0 && has_var(left) {
        if e == -1
          && let Expr::BinaryOp {
            op: BinaryOperator::Power,
            left: l2,
            right: r2,
          } = left.as_ref()
          && let Some(s) = get_integer(r2)
          && s > 0
          && has_var(l2)
        {
          return Some(((**l2).clone(), s as i64));
        }
        return Some(((**left).clone(), (-e) as i64));
      }
      None
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if is_one(left) => {
      if let Expr::BinaryOp {
        op: BinaryOperator::Power,
        left: base,
        right: exp,
      } = right.as_ref()
        && let Some(s) = get_integer(exp)
        && s > 0
        && has_var(base)
      {
        return Some(((**base).clone(), s as i64));
      }
      has_var(right).then(|| ((**right).clone(), 1))
    }
    _ => None,
  }
}

/// Match `1/(a*n)^s` — a reciprocal power whose base is a pure (offset-free)
/// multiple `a*n` of the index, with `a` constant w.r.t. `n` and `a != 1`.
/// Returns `(a, s)`; the sum is then `Zeta[s]/a^s`.
fn match_scaled_reciprocal_power(
  body: &Expr,
  var_name: &str,
) -> Option<(Expr, i64)> {
  let mut num: Vec<Expr> = Vec::new();
  let mut den: Vec<Expr> = Vec::new();
  collect_factors(body, &mut num, &mut den, false);
  let numerator = match num.len() {
    0 => Expr::Integer(1),
    1 => num.into_iter().next().unwrap(),
    _ => times(num),
  };
  let remaining = if den.is_empty() {
    numerator
  } else {
    let denominator = if den.len() == 1 {
      den.into_iter().next().unwrap()
    } else {
      times(den)
    };
    div2(numerator, denominator)
  };
  let (base, s) = match_reciprocal_power_general(&remaining, var_name)?;
  if !crate::functions::polynomial_ast::contains_var(&base, var_name) {
    return None;
  }
  // a = base / n must be constant w.r.t. n (so base == a*n with no offset).
  let ratio = div2(base, id_expr(var_name));
  let a = crate::evaluator::evaluate_expr_to_expr(&ratio).ok()?;
  if crate::functions::polynomial_ast::contains_var(&a, var_name)
    || matches!(a, Expr::Integer(1))
  {
    return None;
  }
  Some((a, s))
}

/// Match a summand over the odd positive integers: `[(-1)^(c*n+e)] /
/// (2n+b)^s`, where `2*min+b == 1` so the base runs through 1, 3, 5, …. Returns
/// `(alternating, sign, s)` — `Sum[1/(2n+b)^s] = DirichletLambda[s]` and
/// `Sum[(-1)^(…)/(2n+b)^s] = sign * DirichletBeta[s]` (sign = (-1)^(e-min)).
fn match_odd_reciprocal(
  body: &Expr,
  var_name: &str,
  min: i128,
) -> Option<(bool, i32, i64)> {
  let mut num: Vec<Expr> = Vec::new();
  let mut den: Vec<Expr> = Vec::new();
  collect_factors(body, &mut num, &mut den, false);

  let mut alternating = false;
  let mut sign = 1i32;
  let mut rest_num: Vec<Expr> = Vec::new();
  for f in num {
    if !alternating
      && let Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } = &f
      && matches!(left.as_ref(), Expr::Integer(-1))
      && let Some((coeff, e)) = linear_in_var(right, var_name)
      && coeff % 2 != 0
    {
      alternating = true;
      sign = if (e - min).rem_euclid(2) == 0 { 1 } else { -1 };
    } else {
      rest_num.push(f);
    }
  }

  let numerator = match rest_num.len() {
    0 => Expr::Integer(1),
    1 => rest_num.into_iter().next().unwrap(),
    _ => times(rest_num),
  };
  let remaining = if den.is_empty() {
    numerator
  } else {
    let denominator = if den.len() == 1 {
      den.into_iter().next().unwrap()
    } else {
      times(den)
    };
    div2(numerator, denominator)
  };

  let (base, s) = match_reciprocal_power_general(&remaining, var_name)?;
  let (c, b) = linear_in_var(&base, var_name)?;
  if c != 2 || 2 * min + b != 1 {
    return None;
  }
  Some((alternating, sign, s))
}

/// Detect a p-series `1/var^s` / `var^(-s)` with a *symbolic* exponent and
/// return the Riemann-zeta argument, i.e. the `s` for which the sum equals
/// `Zeta[s]`. Numeric exponents deliberately return `None` so the closed-form
/// (or divergence) handlers keep them. `Sum[var^e] = Zeta[-e]`, so the returned
/// argument is `-e` for a bare `Power[var, e]` and `s` for `Divide[1, var^s]`.
fn match_symbolic_p_series_exponent(
  body: &Expr,
  var_name: &str,
) -> Result<Option<Expr>, InterpreterError> {
  // Divide[1, Power[var, s]] with symbolic s -> Zeta[s].
  if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left,
    right,
  } = body
    && is_one(left)
    && let Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } = right.as_ref()
    && matches!(base.as_ref(), Expr::Identifier(name) if name == var_name)
    && !crate::functions::predicate_ast::is_numeric_q(exp)
  {
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(exp)?));
  }

  // Power[var, e] with symbolic e -> Zeta[-e].
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    right,
  } = body
    && matches!(left.as_ref(), Expr::Identifier(name) if name == var_name)
    && !crate::functions::predicate_ast::is_numeric_q(right)
  {
    let neg = crate::functions::math_ast::times_ast(&[
      Expr::Integer(-1),
      right.as_ref().clone(),
    ])?;
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&neg)?));
  }

  Ok(None)
}

fn match_reciprocal_power(body: &Expr, var_name: &str) -> Option<i64> {
  match body {
    // Direct Power[var, -s]
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Expr::Identifier(name) = left.as_ref()
        && name == var_name
        && let Some(exp) = get_integer(right)
        && exp < 0
      {
        return Some(-exp as i64);
      }
      // Power[Power[var, s], -1]
      match_power_inverse(body, var_name)
    }
    // Divide[1, Power[var, s]] or Divide[1, var]  (how 1/var^s is stored internally)
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      if is_one(left) {
        // 1 / var^s
        if let Expr::BinaryOp {
          op: BinaryOperator::Power,
          left: base,
          right: exp,
        } = right.as_ref()
          && let Expr::Identifier(name) = base.as_ref()
          && name == var_name
          && let Some(s) = get_integer(exp)
          && s > 0
        {
          return Some(s as i64);
        }
        // 1 / var => s = 1
        if let Expr::Identifier(name) = right.as_ref()
          && name == var_name
        {
          return Some(1);
        }
      }
      None
    }
    // Times[1, Power[Power[var, s], -1]]  (FullForm representation)
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if is_one(left) {
        return match_power_inverse(right, var_name);
      }
      if is_one(right) {
        return match_power_inverse(left, var_name);
      }
      None
    }
    _ => match_power_inverse(body, var_name),
  }
}

/// Match Power[Power[var, s], -1] or Power[var, -s]
fn match_power_inverse(expr: &Expr, var_name: &str) -> Option<i64> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      // Power[something, -1] where something = Power[var, s]
      if let Some(-1) = get_integer(right) {
        if let Expr::BinaryOp {
          op: BinaryOperator::Power,
          left: inner_left,
          right: inner_right,
        } = left.as_ref()
          && let Expr::Identifier(name) = inner_left.as_ref()
          && name == var_name
          && let Some(s) = get_integer(inner_right)
          && s > 0
        {
          return Some(s as i64);
        }
        // Power[var, -1] => s = 1
        if let Expr::Identifier(name) = left.as_ref()
          && name == var_name
        {
          return Some(1);
        }
      }
      // Power[var, -s] directly
      if let Expr::Identifier(name) = left.as_ref()
        && name == var_name
        && let Some(exp) = get_integer(right)
        && exp < 0
      {
        return Some(-exp as i64);
      }
      None
    }
    _ => None,
  }
}

/// Get an integer value from an Expr
fn get_integer(expr: &Expr) -> Option<i128> {
  match expr {
    Expr::Integer(n) => Some(*n),
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      n.to_i128()
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => match operand.as_ref() {
      Expr::Integer(n) => Some(-n),
      Expr::BigInteger(n) => {
        use num_traits::ToPrimitive;
        (-n).to_i128()
      }
      _ => None,
    },
    _ => None,
  }
}

fn is_one(expr: &Expr) -> bool {
  matches!(expr, Expr::Integer(1))
    || matches!(expr, Expr::BigInteger(n) if *n == BigInt::from(1))
}

/// ζ(s) for an even `s`, a rational number times a power of Pi.
fn zeta_even(s: i64) -> Result<Expr, InterpreterError> {
  let value = crate::functions::math_ast::zeta_ast(&[Expr::Integer(s.into())])?;
  crate::evaluator::evaluate_expr_to_expr(&value)
}

/// AnglePath3D[{step1, step2, …}] — the 3D angle path: an orientation frame
/// starts at the identity and each step left-multiplies it by
/// RollPitchYawMatrix of the NEGATED angles, then moves along the frame's
/// first row. Steps are {α, β, γ} angle triples or {dist, {α, β, γ}} pairs.
/// All arithmetic goes through the evaluator, so exact angles give exact
/// radical coordinates like wolframscript's. Invalid specifications emit
/// ::steps. AnglePath3D[init, steps] starts at the point `init`, or at
/// `{point, angles}` with the frame turned by the angles.
pub fn angle_path_3d_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("AnglePath3D", args));
  let [initial @ .., steps] = args else {
    return unevaluated();
  };
  let steps_err = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "AnglePath3D::steps: Invalid steps specification ",
      steps,
      ".",
    ));
    unevaluated()
  };
  // The given start, and the angles its frame is turned by.
  let triple = |e: &Expr| {
    matches!(e, Expr::List(items)
      if items.len() == 3 && !items.iter().any(|i| matches!(i, Expr::List(_))))
  };
  let (start, turn): (Option<&Expr>, Option<&Expr>) = match initial {
    [] => (None, None),
    [point] if triple(point) => (Some(point), None),
    [Expr::List(items)]
      if matches!(items.len(), 1 | 2) && items.iter().all(triple) =>
    {
      (Some(&items[0]), items.get(1))
    }
    [bad, ..] => {
      crate::emit_message(&crate::syntax::format_message_slots(
        "AnglePath3D::initp: Invalid point initialization {}.",
        &[bad],
      ));
      return unevaluated();
    }
  };
  let Expr::List(steps) = steps else {
    return steps_err();
  };

  let eval = crate::evaluator::evaluate_expr_to_expr;
  let zero = || Expr::Integer(0);
  // Real step data gives a real origin ({0., 0., 0.}), like wolframscript.
  fn contains_real(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(..) => true,
      Expr::List(items) => items.iter().any(contains_real),
      _ => false,
    }
  }
  let origin = || {
    if steps.iter().any(contains_real) {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    }
  };
  let mut point = Expr::List(vec![origin(), origin(), origin()].into());
  // The frame as an explicit 3×3 matrix expression, starting at identity.
  let mut frame = Expr::List(
    vec![
      Expr::List(vec![Expr::Integer(1), zero(), zero()].into()),
      Expr::List(vec![zero(), Expr::Integer(1), zero()].into()),
      Expr::List(vec![zero(), zero(), Expr::Integer(1)].into()),
    ]
    .into(),
  );
  if let Some(start) = start {
    point = start.clone();
  }
  if let Some(Expr::List(angles)) = turn {
    let negated = Expr::List(angles.iter().map(|a| neg(a.clone())).collect());
    frame = eval(&call1("RollPitchYawMatrix", negated))?;
    if !matches!(&frame, Expr::List(_)) {
      return unevaluated();
    }
  }
  let mut points: Vec<Expr> = vec![point.clone()];

  // Pad a 2-angle {α, β} step to the full Euler triple {α, β, 0}.
  let to_triple = |a: &crate::ExprList| -> Vec<Expr> {
    if a.len() == 2 {
      vec![a[0].clone(), a[1].clone(), Expr::Integer(0)]
    } else {
      a.to_vec()
    }
  };
  for step in steps {
    // {α, β, γ}, {α, β} (γ = 0), or the same wrapped as {dist, {…}}.
    let (dist, angles): (Option<&Expr>, Vec<Expr>) = match step {
      Expr::List(items)
        if (items.len() == 2 || items.len() == 3)
          && items.iter().all(|x| !matches!(x, Expr::List(_))) =>
      {
        (None, to_triple(items))
      }
      Expr::List(items)
        if items.len() == 2
          && matches!(&items[1], Expr::List(a) if a.len() == 2 || a.len() == 3) =>
      {
        match &items[1] {
          Expr::List(a) => (Some(&items[0]), to_triple(a)),
          _ => unreachable!(),
        }
      }
      _ => return steps_err(),
    };
    let negated = Expr::List(angles.iter().map(|a| neg(a.clone())).collect());
    let rotation = eval(&call1("RollPitchYawMatrix", negated))?;
    if !matches!(&rotation, Expr::List(_)) {
      // Symbolic angles keep the whole call unevaluated.
      return unevaluated();
    }
    frame = eval(&call("Dot", vec![rotation, frame.clone()]))?;
    let mut direction =
      eval(&call("Part", vec![frame.clone(), Expr::Integer(1)]))?;
    if let Some(d) = dist {
      direction = eval(&times(vec![d.clone(), direction]))?;
    }
    point = eval(&plus(vec![point.clone(), direction]))?;
    points.push(point.clone());
  }
  Ok(Expr::List(points.into()))
}

/// A sum over reciprocal powers of every other integer (or of every third,
/// …), a number and a multiple of a power of `Pi`, as one fraction:
/// `Sum[1/(2 n + 1)^2, {n, 1, Infinity}]` is `(-8 + Pi^2)/8`.
fn over_one_denominator(
  value: Expr,
  body: &Expr,
  var: &str,
) -> Result<Expr, InterpreterError> {
  use crate::functions::math_ast::expr_to_rational;
  use crate::functions::polynomial_ast as poly;
  let holds_pi_and_number = |e: &Expr| {
    let terms = poly::collect_additive_terms(e);
    terms.len() == 2
      && terms.iter().any(|t| expr_to_rational(t).is_some())
      && terms.iter().any(|t| {
        let (numbers, others): (Vec<Expr>, Vec<Expr>) =
          poly::collect_multiplicative_factors(t)
            .into_iter()
            .partition(|f| expr_to_rational(f).is_some());
        numbers.len() < 2
          && matches!(&others[..], [power]
          if crate::functions::symbolic_sums::as_power(power).is_some_and(
            |(base, _)| crate::syntax::expr_to_string(&base) == "Pi",
          ))
      })
  };
  if !poly::collect_multiplicative_factors(&value)
    .iter()
    .any(holds_pi_and_number)
  {
    return Ok(value);
  }
  // Whether the index has another coefficient than 1 in the linear factor
  // of a denominator.
  let spacing = |e: &Expr| {
    poly::collect_multiplicative_factors(e)
      .iter()
      .find_map(|f| {
        let mut base = crate::functions::symbolic_sums::as_power(f)?.0;
        // (`1/(2 n + 1)^2` as it was written.)
        if let Some((inner, _)) =
          crate::functions::symbolic_sums::as_power(&base)
        {
          base = inner;
        }
        let base = crate::evaluator::evaluate_expr_to_expr(&base).ok()?;
        if poly::collect_additive_terms(&base).len() < 2 {
          return None;
        }
        let (slope, _) = crate::functions::symbolic_sums::linear(&base, var)?;
        expr_to_rational(&slope).map(|(n, d)| n.abs() != d)
      })
  };
  let body = &crate::evaluator::evaluate_expr_to_expr(body)?;
  // A power multiplied out with one as its leading coefficient is one of
  // `n + a`.
  let monic = |f: &Expr| {
    crate::functions::symbolic_sums::as_power(f).is_some_and(|(base, _)| {
      crate::evaluator::evaluate_function_call_ast(
        "CoefficientList",
        &[base, id_expr(var)],
      )
      .is_ok_and(|list| {
        matches!(&list, Expr::List(items)
          if items.len() > 1
            && matches!(items.last(), Some(Expr::Integer(1))))
      })
    })
  };
  let spaced = match spacing(body) {
    Some(spaced) => spaced,
    None if poly::collect_multiplicative_factors(body).iter().any(monic) => {
      false
    }
    None => spacing(&crate::evaluator::evaluate_function_call_ast(
      "Factor",
      std::slice::from_ref(body),
    )?)
    .unwrap_or(false),
  };
  if spaced {
    crate::evaluator::evaluate_function_call_ast("Together", &[value])
  } else {
    Ok(value)
  }
}
