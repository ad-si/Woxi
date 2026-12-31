use super::integrals::arbitrary_precision_of;
use super::*;

/// `J_n(-z) = (-1)^n J_n(z)`, and the same for `I_n` — the parity both have
/// in their *argument* at integer order, which is separate from the parity
/// in their order. `BesselY` and `BesselK` have no such rule: a negative
/// argument puts them on the other side of their branch cut, and
/// wolframscript leaves those unevaluated.
///
/// Returns `None` when the rule does not apply (non-integer order, or an
/// argument that is not a negation). Machine reals never reach here —
/// `strip_negation` skips them, and their numeric kernels are already
/// sign-correct.
fn negated_argument_parity(
  n_expr: &Expr,
  z_expr: &Expr,
  reduce: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::Integer(n) = n_expr else {
    return Ok(None);
  };
  let Some(positive_z) = strip_negation(z_expr) else {
    return Ok(None);
  };
  let reduced = reduce(&[n_expr.clone(), positive_z])?;
  if n.unsigned_abs() & 1 == 0 {
    return Ok(Some(reduced));
  }
  Ok(Some(crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[Expr::Integer(-1), reduced],
  )?))
}

/// True if `z_expr` is `<zero_name>[order, k, ...]` whose first argument equals
/// `n_expr` AND both `order` and `k` are concrete positive integers — the only
/// case where wolframscript simplifies `BesselJ[n, BesselJZero[n, k, ...]]` to
/// 0. For symbolic n or k, the simplification is not applied.
fn is_matching_bessel_zero(
  n_expr: &Expr,
  z_expr: &Expr,
  zero_name: &str,
) -> bool {
  if let Expr::FunctionCall { name, args } = z_expr
    && name == zero_name
    && args.len() >= 2
    && exprs_equal_simple(&args[0], n_expr)
    && matches!(n_expr, Expr::Integer(n) if *n >= 0)
    && matches!(&args[1], Expr::Integer(k) if *k >= 1)
  {
    return true;
  }
  false
}

/// Conservative structural equality for the order argument: enough to match
/// the common cases `Integer == Integer`, `Real == Real`, and identical
/// symbolic forms.
fn exprs_equal_simple(a: &Expr, b: &Expr) -> bool {
  match (a, b) {
    (Expr::Integer(x), Expr::Integer(y)) => x == y,
    (Expr::Real(x), Expr::Real(y)) => x == y,
    (Expr::Identifier(x), Expr::Identifier(y)) => x == y,
    _ => expr_to_string(a) == expr_to_string(b),
  }
}

/// BesselJ[n, z] - Bessel function of the first kind
/// The value of a Bessel function at 0 for a real order that is no integer:
/// `J` and `I` vanish or have a pole by the sign of the order, `Y` and `K`
/// always have one.
fn half_order_at_zero(kind: char, order: &Expr, z: &Expr) -> Option<Expr> {
  // (An irrational order such as `Pi` waits for a machine zero.)
  let machine = matches!(z, Expr::Real(r) if *r == 0.0);
  let usable = if machine {
    crate::functions::predicate_ast::is_numeric_q(order)
      && !crate::syntax::contains_inexact(order)
  } else {
    matches!(z, Expr::Integer(0))
      && crate::functions::math_ast::is_concrete_number(order)
  };
  if !usable || matches!(order, Expr::Integer(_)) {
    return None;
  }
  let order = try_eval_to_f64(order)?;
  if order.fract() == 0.0 {
    return None;
  }
  Some(if matches!(kind, 'J' | 'I') && order > 0.0 {
    if machine {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    }
  } else {
    id_expr("ComplexInfinity")
  })
}

pub fn bessel_j_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "BesselJ expects exactly 2 arguments".into(),
    ));
  }
  let n_expr = &args[0];
  let z_expr = &args[1];
  if let Some(value) = half_order_at_zero('J', n_expr, z_expr)
    && !matches!(n_expr, Expr::Real(r) if *r > 0.0)
  {
    return Ok(value);
  }

  // BesselJ[n, BesselJZero[n, k, ...]] = 0 by definition of the zeros.
  if is_matching_bessel_zero(n_expr, z_expr, "BesselJZero") {
    return Ok(Expr::Integer(0));
  }

  // Extract numeric values (an exact order like 1/2 included, as for the
  // other Bessel functions)
  let n_val = expr_to_f64(n_expr);
  let z_val = expr_to_f64(z_expr);

  // Special case: BesselJ[n, 0] for integer n
  if matches!(z_expr, Expr::Integer(0))
    && let Expr::Integer(n) = n_expr
  {
    return if *n == 0 {
      Ok(Expr::Integer(1))
    } else {
      Ok(Expr::Integer(0))
    };
  }

  // Numeric evaluation when both args are numeric and at least one is Real
  let is_numeric_eval = n_val.is_some()
    && z_val.is_some()
    && (matches!(z_expr, Expr::Real(_)) || matches!(n_expr, Expr::Real(_)));

  // Complex (or negative-real, branch-cut) arguments evaluate numerically.
  if let Some(result) = bessel_complex_numeric('J', n_expr, z_expr) {
    return Ok(result);
  }

  if is_numeric_eval {
    let n = n_val.unwrap();
    let z = z_val.unwrap();
    let result = bessel_j(n, z);
    return Ok(Expr::Real(result));
  }

  // Closed-form rules at half-integer orders. Use the standard recurrence
  //   J_{n+1}(z) = (2n/z) J_n(z) - J_{n-1}(z)
  // anchored at J_{±1/2}. Walks numerically through the integer m in n = m/2.
  // wolframscript only expands when the argument contains free symbols;
  // exact numeric arguments (6, 2/3, Pi) stay unevaluated.
  if let Some((n_num, n_den)) = expr_to_rational(n_expr)
    && n_den == 2
    && (n_num.unsigned_abs() <= 51)
    && !crate::functions::predicate_ast::is_numeric_q(z_expr)
    && let Some(result) = half_int_bessel_j(n_num, z_expr)?
  {
    return Ok(result);
  }

  // Negative argument at integer order: J_n(-z) = (-1)^n * J_n(z). Runs
  // after the half-integer rules so `BesselJ[1/2, -x]` still expands.
  if let Some(reduced) = negated_argument_parity(n_expr, z_expr, bessel_j_ast)?
  {
    return Ok(reduced);
  }

  // Negative integer order: J_{-n}(z) = (-1)^n * J_n(z).
  if let Expr::Integer(n) = n_expr
    && *n < 0
  {
    let pos_n = -n;
    let parity = pos_n.unsigned_abs() & 1;
    let positive_call =
      call("BesselJ", vec![Expr::Integer(pos_n), z_expr.clone()]);
    return if parity == 0 {
      Ok(positive_call)
    } else {
      crate::evaluator::evaluate_expr_to_expr(&neg(positive_call))
    };
  }

  // Return unevaluated
  Ok(unevaluated("BesselJ", args))
}

/// Compute BesselJ[m/2, z] for odd integer m using the recurrence
/// J_{n+1}(z) = (2n/z) J_n(z) - J_{n-1}(z).
///
/// We work in the factored form J_{m/2}(z) = (Sqrt[2/Pi]/Sqrt[z]) * P_m(z),
/// where P_1 = Sin[z], P_{-1} = Cos[z], and the recurrence transfers to
/// P_{m+2} = (m/z) * P_m - P_{m-2}. Computing only P keeps the result a
/// single Times expression after the final wrap, matching wolframscript's
/// canonical print form.
fn half_int_bessel_j(
  m: i128,
  z_expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  if m % 2 == 0 {
    return Ok(None);
  }
  let p = half_int_bessel_polynomial(m, z_expr, "Sin", "Cos", BesselSign::J)?;
  Ok(Some(wrap_with_sqrt_factor(&p, z_expr)?))
}

/// Compute BesselI[m/2, z] for odd integer m. Anchors P_1 = Sinh[z],
/// P_{-1} = Cosh[z]; recurrence P_{m+2} = -(m/z) * P_m + P_{m-2}.
fn half_int_bessel_i(
  m: i128,
  z_expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  if m % 2 == 0 {
    return Ok(None);
  }
  let p = half_int_bessel_polynomial(m, z_expr, "Sinh", "Cosh", BesselSign::I)?;
  // For multi-term polynomials wolframscript prints BesselI in the rationalized
  // form `Distribute[2*P, Plus] / (Sqrt[2*Pi] Sqrt[z])` instead of the bare
  // `Sqrt[2/Pi]*P/Sqrt[z]`. Single-term P (e.g. BesselI[1/2,z] = Sinh[z]) keeps
  // the original `Sqrt[2/Pi]*Sinh[z]/Sqrt[z]` form.
  if is_plus_expr(&p) {
    Ok(Some(wrap_with_sqrt_factor_rationalized(&p, z_expr)?))
  } else {
    Ok(Some(wrap_with_sqrt_factor(&p, z_expr)?))
  }
}

fn is_plus_expr(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, .. } if name == "Plus" => true,
    Expr::BinaryOp { op, .. } => {
      matches!(op, BinaryOperator::Plus | BinaryOperator::Minus)
    }
    _ => false,
  }
}

fn wrap_with_sqrt_factor_rationalized(
  p: &Expr,
  z_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  // Build Distribute[2*p, Plus] / (Sqrt[2*Pi] * Sqrt[z]).
  let two_p = times(vec![Expr::Integer(2), p.clone()]);
  let distributed = call("Distribute", vec![two_p, id_expr("Plus")]);
  let denom = times(vec![
    call1("Sqrt", times(vec![Expr::Integer(2), id_expr("Pi")])),
    call1("Sqrt", z_expr.clone()),
  ]);
  let expr = times(vec![distributed, pow(denom, Expr::Integer(-1))]);
  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// Sign convention for the half-integer Bessel polynomial recurrence.
#[derive(Clone, Copy)]
enum BesselSign {
  /// Forward: P_{m+2} = (m/z) * P_m - P_{m-2}; backward: P_{m-2} = (m/z) P_m - P_{m+2}
  J,
  /// Forward: P_{m+2} = -(m/z) * P_m + P_{m-2}; backward: P_{m-2} = (m/z) P_m + P_{m+2}
  I,
}

/// Compute `P_{m}` for the half-integer Bessel recurrence, parameterized on
/// the two trig anchors (P_1 and P_{-1}) and the sign convention
/// (J vs I family).
fn half_int_bessel_polynomial(
  m: i128,
  z_expr: &Expr,
  trig_pos: &str,
  trig_neg: &str,
  sign: BesselSign,
) -> Result<Expr, InterpreterError> {
  let mut prev = call1(trig_neg, z_expr.clone()); // P_{-1}
  let mut curr = call1(trig_pos, z_expr.clone()); // P_{1}
  let raw = if m == 1 {
    curr
  } else if m == -1 {
    prev
  } else if m > 1 {
    let mut m_cur: i128 = 1;
    while m_cur < m {
      let next =
        bessel_poly_recurrence(&curr, &prev, m_cur, z_expr, sign, true)?;
      prev = curr;
      curr = next;
      m_cur += 2;
    }
    curr
  } else {
    let mut a = prev; // P_{-1}
    let mut b = curr; // P_{1}
    let mut m_cur: i128 = -1;
    while m_cur > m {
      let next = bessel_poly_recurrence(&a, &b, m_cur, z_expr, sign, false)?;
      b = a;
      a = next;
      m_cur -= 2;
    }
    a
  };
  // For the J family (BesselJ and BesselY) wolframscript prints the polynomial
  // fully expanded, so distribute the nested `(k/z) * P_k` factors produced by
  // the recurrence into separate monomials, e.g. (3 (-Cos[z] + Sin[z]/z))/z ->
  // (-3 Cos[z])/z + (3 Sin[z])/z^2 (matching BesselJ[5/2, z]). The I family
  // keeps trig coefficients collected and is wrapped separately, so leave it.
  // For |m| <= 3 the polynomial is already flat and Expand is a no-op anyway.
  if matches!(sign, BesselSign::J) {
    crate::evaluator::evaluate_function_call_ast("Expand", &[raw])
  } else {
    Ok(raw)
  }
}

/// One step of the half-integer Bessel polynomial recurrence.
///
/// J family, forward: P_{m+2} = (m/z) * P_m - P_{m-2}
/// J family, backward: P_{m-2} = (m/z) * P_m - P_{m+2}
/// I family, forward: P_{m+2} = -(m/z) * P_m + P_{m-2}
/// I family, backward: P_{m-2} = (m/z) * P_m + P_{m+2}
fn bessel_poly_recurrence(
  p_n: &Expr,
  p_other: &Expr,
  coef: i128,
  z_expr: &Expr,
  sign: BesselSign,
  forward: bool,
) -> Result<Expr, InterpreterError> {
  // Coefficient on the (m/z) * P_m term and on P_{other}.
  let (a_coef, b_coef): (i128, i128) = match (sign, forward) {
    (BesselSign::J, _) => (coef, -1), // (m/z) P_m - P_other
    (BesselSign::I, true) => (-coef, 1), // -(m/z) P_m + P_other
    (BesselSign::I, false) => (coef, 1), // (m/z) P_m + P_other
  };
  let expr = plus(vec![
    times(vec![
      Expr::Integer(a_coef),
      pow(z_expr.clone(), Expr::Integer(-1)),
      p_n.clone(),
    ]),
    times(vec![Expr::Integer(b_coef), p_other.clone()]),
  ]);
  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// Wrap a half-integer Bessel polynomial as Sqrt[2/Pi] * P / Sqrt[z].
fn wrap_with_sqrt_factor(
  p: &Expr,
  z_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let expr = times(vec![
    call1(
      "Sqrt",
      times(vec![
        Expr::Integer(2),
        pow(id_expr("Pi"), Expr::Integer(-1)),
      ]),
    ),
    p.clone(),
    pow(call1("Sqrt", z_expr.clone()), Expr::Integer(-1)),
  ]);
  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// BesselJZero[n, k] — k-th positive zero of the Bessel function J_n.
/// BesselJZero[n, k, x0] — same, with an initial-guess hint x0 (Wolfram
/// accepts this 3-arg form and leaves it unevaluated until used numerically).
pub fn bessel_j_zero_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "BesselJZero expects 2 or 3 arguments".into(),
    ));
  }
  // Orders n and -n share their zeros.
  if let Expr::Integer(n) = &args[0]
    && *n < 0
  {
    let mut positive = args.to_vec();
    positive[0] = Expr::Integer(-n);
    return bessel_j_zero_ast(&positive);
  }

  // Extract numeric values, accepting Integer / Real / BigFloat (so that
  // N[BesselJZero[n, k], precision] flows through after N propagates the
  // precision marker to each arg).
  let n_val = match &args[0] {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::BigFloat(digits, _) => digits.parse::<f64>().ok(),
    _ => None,
  };
  let k_val = match &args[1] {
    Expr::Integer(k) => Some(*k),
    Expr::Real(f) if *f == f.floor() && *f > 0.0 => Some(*f as i128),
    Expr::BigFloat(digits, _) => digits.parse::<f64>().ok().and_then(|f| {
      if f == f.floor() && f > 0.0 {
        Some(f as i128)
      } else {
        None
      }
    }),
    _ => None,
  };

  // Numeric evaluation when n or k carries a numeric type beyond a bare
  // Integer (Real or BigFloat from N[…, prec]).
  let has_numeric = matches!(&args[0], Expr::Real(_) | Expr::BigFloat(_, _))
    || matches!(&args[1], Expr::Real(_) | Expr::BigFloat(_, _));
  if has_numeric
    && let (Some(n), Some(k)) = (n_val, k_val)
    && k >= 1
  {
    // An index past the machine integers (from a huge Real) only has
    // the asymptotic expansion; failing that it stays unevaluated.
    if k > 1_000_000_000_000_000 {
      let kf = super::try_eval_to_f64(&args[1]).unwrap_or(k as f64);
      return Ok(match large_index_bessel_zero(n, kf, true) {
        Some(z) => Expr::Real(z),
        None => unevaluated(
          &format!("Bessel{}Zero", if true { "J" } else { "Y" }),
          args,
        ),
      });
    }
    let result = bessel_j_zero(n, k as usize);
    return Ok(Expr::Real(result));
  }

  // Return unevaluated (symbolic)
  Ok(unevaluated("BesselJZero", args))
}

/// BesselYZero[n, k] — k-th positive zero of the Bessel function Y_n
pub fn bessel_y_zero_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "BesselYZero expects exactly 2 arguments".into(),
    ));
  }
  // Orders n and -n share their zeros.
  if let Expr::Integer(n) = &args[0]
    && *n < 0
  {
    let mut positive = args.to_vec();
    positive[0] = Expr::Integer(-n);
    return bessel_y_zero_ast(&positive);
  }
  // Same Integer/Real/BigFloat extraction as bessel_j_zero_ast so that
  // N[BesselYZero[n, k], precision] flows through to the numeric path.
  let n_val = match &args[0] {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::BigFloat(digits, _) => digits.parse::<f64>().ok(),
    _ => None,
  };
  let k_val = match &args[1] {
    Expr::Integer(k) => Some(*k),
    Expr::Real(f) if *f == f.floor() && *f > 0.0 => Some(*f as i128),
    Expr::BigFloat(digits, _) => digits.parse::<f64>().ok().and_then(|f| {
      if f == f.floor() && f > 0.0 {
        Some(f as i128)
      } else {
        None
      }
    }),
    _ => None,
  };
  let has_numeric = matches!(&args[0], Expr::Real(_) | Expr::BigFloat(_, _))
    || matches!(&args[1], Expr::Real(_) | Expr::BigFloat(_, _));
  if has_numeric
    && let (Some(n), Some(k)) = (n_val, k_val)
    && k >= 1
  {
    // An index past the machine integers (from a huge Real) only has
    // the asymptotic expansion; failing that it stays unevaluated.
    if k > 1_000_000_000_000_000 {
      let kf = super::try_eval_to_f64(&args[1]).unwrap_or(k as f64);
      return Ok(match large_index_bessel_zero(n, kf, false) {
        Some(z) => Expr::Real(z),
        None => unevaluated(
          &format!("Bessel{}Zero", if false { "J" } else { "Y" }),
          args,
        ),
      });
    }
    let result = bessel_y_zero(n, k as usize);
    return Ok(Expr::Real(result));
  }
  Ok(unevaluated("BesselYZero", args))
}

/// Find the k-th positive zero of Y_n(x) using bisection + Newton's method.
/// Y_n(x) is a Bessel function of the second kind; its first zero for n=0
/// is `0.8935776066…`. The implementation mirrors `bessel_j_zero` but
/// evaluates `bessel_y` and uses the recurrence
/// `Y'_n(x) = n/x · Y_n(x) − Y_{n+1}(x)` for Newton refinement.
fn bessel_y_zero_uncached(n: f64, k: usize) -> f64 {
  let step = 0.5;
  // Y_n diverges at x = 0, so start the scan past a small positive
  // value (and past `n * 0.5` for large `n`, where the first zero
  // tracks the order).
  let start = if n > 0.0 { (n * 0.5).max(step) } else { step };
  let mut x = start;
  let mut prev_val = bessel_y(n, x);
  let mut zeros_found = 0;
  loop {
    let next_x = x + step;
    let next_val = bessel_y(n, next_x);
    if prev_val * next_val < 0.0 {
      zeros_found += 1;
      if zeros_found == k {
        let mut lo = x;
        let mut hi = next_x;
        let mut lo_val = prev_val;
        for _ in 0..60 {
          let mid = f64::midpoint(lo, hi);
          let mid_val = bessel_y(n, mid);
          if mid_val == 0.0 {
            return mid;
          }
          if lo_val * mid_val < 0.0 {
            hi = mid;
          } else {
            lo = mid;
            lo_val = mid_val;
          }
        }
        let mut root = f64::midpoint(lo, hi);
        for _ in 0..20 {
          let yn = bessel_y(n, root);
          let yn1 = bessel_y(n + 1.0, root);
          let deriv = (n / root) * yn - yn1;
          if deriv.abs() < 1e-300 {
            break;
          }
          let delta = yn / deriv;
          root -= delta;
          if delta.abs() < 1e-15 * root.abs() {
            break;
          }
        }
        return root;
      }
    }
    prev_val = next_val;
    x = next_x;
    if x > n + (k as f64) * std::f64::consts::PI + 100.0 {
      break;
    }
  }
  f64::NAN
}

/// Find the k-th positive zero of J_n(x), memoized: a plot whose integrand
/// holds an exact `BesselJZero[n, k]` asks for the same zero at every
/// sample point, and each scan costs hundreds of Bessel evaluations.
pub(crate) fn bessel_j_zero(n: f64, k: usize) -> f64 {
  if let Some(z) = large_order_bessel_zero(n, k, true) {
    return z;
  }
  if let Some(z) = large_index_bessel_zero(n, k as f64, true) {
    return z;
  }
  cached_bessel_zero('J', n, k, bessel_j_zero_uncached)
}

/// Find the k-th positive zero of Y_n(x), memoized like [`bessel_j_zero`].
pub(crate) fn bessel_y_zero(n: f64, k: usize) -> f64 {
  if let Some(z) = large_order_bessel_zero(n, k, false) {
    return z;
  }
  if let Some(z) = large_index_bessel_zero(n, k as f64, false) {
    return z;
  }
  cached_bessel_zero('Y', n, k, bessel_y_zero_uncached)
}

/// The k-th zero of J_ν (or Y_ν) for an order so large that scanning for
/// sign changes from ν/2 would never end, from the uniform expansion
/// (DLMF 10.21.43) ν + t·|a| + (3/20)·|a|²/t with t = (ν/2)^(1/3) and a
/// the k-th zero of Ai (of Bi for Y). Its next term is O(1/ν), below a
/// machine ulp of the zero once ν passes 10^8.
fn large_order_bessel_zero(n: f64, k: usize, j: bool) -> Option<f64> {
  if !(n >= 1.0e8 && n.is_finite()) || (k as f64) > n.cbrt() {
    return None;
  }
  let a = if j {
    super::airy::airy_ai_zero_f64(k as i128)
  } else {
    super::airy::airy_bi_zero_f64(k as i128)
  }
  .abs();
  let t = (n / 2.0).cbrt();
  Some(n + t * a + 0.15 * a * a / t)
}

/// The k-th zero of J_ν (or Y_ν) for an index so large that scanning for
/// it would never end, from McMahon's expansion (DLMF 10.21.19)
/// β − (μ−1)/(8β) − 4(μ−1)(7μ−31)/(3(8β)³) − 32(μ−1)(83μ²−982μ+3779)/(15(8β)⁵)
/// with μ = 4ν² and β = (k + ν/2 − 1/4)π (− 3/4 for Y). Past k = 10^4
/// with k ≫ ν² its next term is below a machine ulp of the zero.
fn large_index_bessel_zero(n: f64, kf: f64, j: bool) -> Option<f64> {
  if kf < 1.0e4 || !n.is_finite() || kf < 100.0 * (n * n + 1.0) {
    return None;
  }
  let shift = if j { 0.25 } else { 0.75 };
  let beta = (kf + n / 2.0 - shift) * std::f64::consts::PI;
  let mu = 4.0 * n * n;
  let b8 = 8.0 * beta;
  Some(
    beta
      - (mu - 1.0) / b8
      - 4.0 * (mu - 1.0) * (7.0 * mu - 31.0) / (3.0 * b8.powi(3))
      - 32.0 * (mu - 1.0) * (83.0 * mu * mu - 982.0 * mu + 3779.0)
        / (15.0 * b8.powi(5)),
  )
}

fn cached_bessel_zero(
  kind: char,
  n: f64,
  k: usize,
  compute: fn(f64, usize) -> f64,
) -> f64 {
  use std::cell::RefCell;
  use std::collections::HashMap;
  thread_local! {
    static ZEROS: RefCell<HashMap<(char, u64, usize), f64>> =
      RefCell::new(HashMap::new());
  }
  let key = (kind, n.to_bits(), k);
  if let Some(v) = ZEROS.with(|z| z.borrow().get(&key).copied()) {
    return v;
  }
  let v = compute(n, k);
  ZEROS.with(|z| z.borrow_mut().insert(key, v));
  v
}

/// Find the k-th positive zero of J_n(x) using bisection + Newton's method
fn bessel_j_zero_uncached(n: f64, k: usize) -> f64 {
  // Find zeros by scanning for sign changes, then refining with bisection
  let step = 0.5;
  let start = if n > 0.0 { n * 0.5 } else { step };
  let mut x = start;
  let mut prev_val = bessel_j(n, x);
  let mut zeros_found = 0;

  loop {
    let next_x = x + step;
    let next_val = bessel_j(n, next_x);

    if prev_val * next_val < 0.0 {
      // Sign change: there's a zero in [x, next_x]
      zeros_found += 1;
      if zeros_found == k {
        // Refine using bisection then Newton
        let mut lo = x;
        let mut hi = next_x;
        let mut lo_val = prev_val;

        // Bisection to get close
        for _ in 0..60 {
          let mid = f64::midpoint(lo, hi);
          let mid_val = bessel_j(n, mid);
          if mid_val == 0.0 {
            return mid;
          }
          if lo_val * mid_val < 0.0 {
            hi = mid;
          } else {
            lo = mid;
            lo_val = mid_val;
          }
        }

        // Newton's method to polish
        let mut root = f64::midpoint(lo, hi);
        for _ in 0..20 {
          let jn = bessel_j(n, root);
          // J'_n(x) = n/x * J_n(x) - J_{n+1}(x)
          let jn1 = bessel_j(n + 1.0, root);
          let deriv = (n / root) * jn - jn1;
          if deriv.abs() < 1e-300 {
            break;
          }
          let delta = jn / deriv;
          root -= delta;
          if delta.abs() < 1e-15 * root.abs() {
            break;
          }
        }
        return root;
      }
    }

    prev_val = next_val;
    x = next_x;

    // Safety: if we've searched very far, give up
    if x > n + (k as f64) * std::f64::consts::PI + 100.0 {
      break;
    }
  }

  f64::NAN
}

/// Machine Bessel J_n(z) for real n and z (see [`bessel_f64`]); a negative
/// z needs an integer order, J_n(−z) = (−1)^n J_n(z).
pub fn bessel_j(n: f64, z: f64) -> f64 {
  if z == 0.0 {
    return if n == 0.0 { 1.0 } else { 0.0 };
  }
  if z < 0.0 {
    if n.fract() != 0.0 {
      return f64::NAN;
    }
    let sign = if (n as i64) % 2 == 0 { 1.0 } else { -1.0 };
    return sign * bessel_j(n, -z);
  }
  bessel_f64(BesselKind::J, n, z).unwrap_or(f64::NAN)
}

/// BesselI[n, z] - Modified Bessel function of the first kind
pub fn bessel_i_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "BesselI expects exactly 2 arguments".into(),
    ));
  }
  let n_expr = &args[0];
  let z_expr = &args[1];
  if let Some(value) = half_order_at_zero('I', n_expr, z_expr)
    && !matches!(n_expr, Expr::Real(r) if *r > 0.0)
  {
    return Ok(value);
  }

  // BesselI[n, 0] for integer n: I_0(0) = 1, I_n(0) = 0 for n != 0
  if matches!(z_expr, Expr::Integer(0))
    && let Expr::Integer(n) = n_expr
  {
    return if *n == 0 {
      Ok(Expr::Integer(1))
    } else {
      Ok(Expr::Integer(0))
    };
  }

  // Integer-order symmetry: BesselI[-n, z] = BesselI[n, z] for integer n.
  if let Expr::Integer(n) = n_expr
    && *n < 0
  {
    return bessel_i_ast(&[Expr::Integer(-*n), z_expr.clone()]);
  }

  // Numeric evaluation
  let n_val = expr_to_f64(n_expr);
  let z_val = expr_to_f64(z_expr);
  let is_numeric_eval = n_val.is_some()
    && z_val.is_some()
    && (matches!(z_expr, Expr::Real(_)) || matches!(n_expr, Expr::Real(_)));

  // Complex (or negative-real, branch-cut) arguments evaluate numerically.
  if let Some(result) = bessel_complex_numeric('I', n_expr, z_expr) {
    return Ok(result);
  }

  if is_numeric_eval {
    let result = bessel_i(n_val.unwrap(), z_val.unwrap());
    return Ok(Expr::Real(result));
  }

  // Closed-form rules at half-integer orders. Anchored at I_{±1/2}; the
  // recurrence I_{n+1}(z) = I_{n-1}(z) - (2n/z) I_n(z) (sign-flipped vs J).
  // Exact numeric arguments stay unevaluated (wolframscript).
  if let Some((n_num, n_den)) = expr_to_rational(n_expr)
    && n_den == 2
    && (n_num.unsigned_abs() <= 51)
    && !crate::functions::predicate_ast::is_numeric_q(z_expr)
    && let Some(result) = half_int_bessel_i(n_num, z_expr)?
  {
    return Ok(result);
  }

  // Negative argument at integer order: I_n(-z) = (-1)^n * I_n(z).
  if let Some(reduced) = negated_argument_parity(n_expr, z_expr, bessel_i_ast)?
  {
    return Ok(reduced);
  }

  Ok(unevaluated("BesselI", args))
}

/// Machine Bessel I_n(z) for real n and z (see [`bessel_f64`]); a negative
/// z needs an integer order.
pub fn bessel_i(n: f64, z: f64) -> f64 {
  if z == 0.0 {
    return if n == 0.0 { 1.0 } else { 0.0 };
  }
  if z < 0.0 {
    // I_n(−z) = (−1)^n I_n(z) for integer n.
    if n.fract() != 0.0 {
      return f64::NAN;
    }
    let sign = if (n as i64) % 2 == 0 { 1.0 } else { -1.0 };
    return sign * bessel_i(n, -z);
  }
  bessel_f64(BesselKind::I, n, z).unwrap_or(f64::NAN)
}

/// BesselK[n, z] - Modified Bessel function of the second kind
pub fn bessel_k_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "BesselK expects exactly 2 arguments".into(),
    ));
  }
  let n_expr = &args[0];
  let z_expr = &args[1];
  if let Some(value) = half_order_at_zero('K', n_expr, z_expr)
    && !matches!(n_expr, Expr::Real(r) if *r > 0.0)
  {
    return Ok(value);
  }

  // BesselK[n, 0]: K_0(0) = Infinity, K_n(0) = ComplexInfinity for n > 0
  if matches!(z_expr, Expr::Integer(0))
    && let Expr::Integer(n) = n_expr
  {
    return if *n == 0 {
      Ok(id_expr("Infinity"))
    } else {
      Ok(id_expr("ComplexInfinity"))
    };
  }

  // Numeric evaluation
  let n_val = expr_to_f64(n_expr);
  let z_val = expr_to_f64(z_expr);
  let is_numeric_eval = n_val.is_some()
    && z_val.is_some()
    && (matches!(z_expr, Expr::Real(_)) || matches!(n_expr, Expr::Real(_)));

  // Complex (or negative-real, branch-cut) arguments evaluate numerically.
  if let Some(result) = bessel_complex_numeric('K', n_expr, z_expr) {
    return Ok(result);
  }

  if is_numeric_eval {
    let n = n_val.unwrap();
    let z = z_val.unwrap();
    // At the origin K_0(0) = Infinity, but every other order diverges as
    // ComplexInfinity (the numeric series would give NaN/0 there). The n = 0
    // case falls through to bessel_k, which returns Infinity.
    if z == 0.0 && n != 0.0 {
      return Ok(id_expr("ComplexInfinity"));
    }
    let result = bessel_k(n, z);
    return Ok(Expr::Real(result));
  }

  // Closed-form rules at half-integer orders. K_{1/2}(z) = K_{-1/2}(z) =
  // Sqrt[Pi/(2z)] * E^(-z); K_{n+1}(z) = (2n/z) K_n(z) + K_{n-1}(z).
  // K is symmetric: K_{-n}(z) = K_n(z).
  // Exact numeric arguments stay unevaluated (wolframscript).
  if let Some((n_num, n_den)) = expr_to_rational(n_expr)
    && n_den == 2
    && (n_num.unsigned_abs() <= 51)
    && !crate::functions::predicate_ast::is_numeric_q(z_expr)
    && let Some(result) = half_int_bessel_k(n_num, z_expr)?
  {
    return Ok(result);
  }

  // Negative integer order: K is symmetric, K_{-n}(z) = K_n(z).
  if let Expr::Integer(n) = n_expr
    && *n < 0
  {
    return Ok(call("BesselK", vec![Expr::Integer(-n), z_expr.clone()]));
  }

  Ok(unevaluated("BesselK", args))
}

/// Compute BesselK[m/2, z] for odd integer m. Anchors P_1 = P_{-1} = 1
/// (since K_{1/2} = K_{-1/2} = Sqrt[Pi/(2z)] E^(-z)); recurrence is
/// P_{m+2} = (m/z) P_m + P_{m-2}. Result is wrapped as
/// Sqrt[Pi/2] * P / (E^z * Sqrt[z]).
fn half_int_bessel_k(
  m: i128,
  z_expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  if m % 2 == 0 {
    return Ok(None);
  }
  // K is symmetric in n; reduce to |m|.
  let m = m.unsigned_abs() as i128;
  let p = bessel_k_polynomial(m, z_expr)?;
  Ok(Some(wrap_bessel_k_factor(&p, z_expr)?))
}

/// Compute the K-family polynomial P_m. Anchors P_1 = P_{-1} = 1.
/// Recurrence: P_{m+2} = (m/z) P_m + P_{m-2}.
fn bessel_k_polynomial(
  m: i128,
  z_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  if m == 1 {
    return Ok(Expr::Integer(1));
  }
  let mut prev = Expr::Integer(1); // P_{-1}
  let mut curr = Expr::Integer(1); // P_{1}
  let mut m_cur: i128 = 1;
  while m_cur < m {
    // P_{m_cur+2} = (m_cur/z) * curr + prev
    let next_expr = plus(vec![
      times(vec![
        Expr::Integer(m_cur),
        pow(z_expr.clone(), Expr::Integer(-1)),
        curr.clone(),
      ]),
      prev.clone(),
    ]);
    let next = crate::evaluator::evaluate_expr_to_expr(&next_expr)?;
    prev = curr;
    curr = next;
    m_cur += 2;
  }
  // Expand so the nested `(k/z) * P_k` factors distribute into separate
  // monomials, matching wolframscript's BesselK[5/2, z] = ... (1 + 3/z^2 + 3/z).
  crate::evaluator::evaluate_function_call_ast("Expand", &[curr])
}

/// Wrap K-polynomial: Sqrt[Pi/2] * P / (E^z * Sqrt[z]).
fn wrap_bessel_k_factor(
  p: &Expr,
  z_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let expr = times(vec![
    // Sqrt[Pi/2]
    call1(
      "Sqrt",
      times(vec![
        id_expr("Pi"),
        pow(Expr::Integer(2), Expr::Integer(-1)),
      ]),
    ),
    p.clone(),
    // 1 / E^z = E^(-z)
    pow(const_expr("E"), neg(z_expr.clone())),
    // 1 / Sqrt[z]
    pow(call1("Sqrt", z_expr.clone()), Expr::Integer(-1)),
  ]);
  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// Machine Bessel K_n(z) for real n and z > 0 (see [`bessel_f64`]).
pub fn bessel_k(n: f64, z: f64) -> f64 {
  // The pole at the origin; the callers report the order-dependent form.
  if z == 0.0 {
    return f64::INFINITY;
  }
  bessel_f64(BesselKind::K, n, z).unwrap_or(f64::NAN)
}

/// BesselY[n, z] - Bessel function of the second kind
pub fn bessel_y_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "BesselY expects exactly 2 arguments".into(),
    ));
  }
  let n_expr = &args[0];
  let z_expr = &args[1];
  if let Some(value) = half_order_at_zero('Y', n_expr, z_expr)
    && !matches!(n_expr, Expr::Real(r) if *r > 0.0)
  {
    return Ok(value);
  }

  // BesselY[n, BesselYZero[n, k, ...]] = 0 by definition of the zeros.
  if is_matching_bessel_zero(n_expr, z_expr, "BesselYZero") {
    return Ok(Expr::Integer(0));
  }

  // BesselY[n, 0]: Y_0(0) = -Infinity, Y_n(0) = ComplexInfinity for n > 0
  if matches!(z_expr, Expr::Integer(0))
    && let Expr::Integer(n) = n_expr
  {
    return if *n == 0 {
      Ok(neg(id_expr("Infinity")))
    } else {
      Ok(id_expr("ComplexInfinity"))
    };
  }

  // Numeric evaluation
  let n_val = expr_to_f64(n_expr);
  let z_val = expr_to_f64(z_expr);
  let is_numeric_eval = n_val.is_some()
    && z_val.is_some()
    && (matches!(z_expr, Expr::Real(_)) || matches!(n_expr, Expr::Real(_)));

  // Complex (or negative-real, branch-cut) arguments evaluate numerically.
  if let Some(result) = bessel_complex_numeric('Y', n_expr, z_expr) {
    return Ok(result);
  }

  if is_numeric_eval {
    let n = n_val.unwrap();
    let z = z_val.unwrap();
    // At the origin Y_0(0) = -Infinity, but every other order diverges as
    // ComplexInfinity (the numeric series would give NaN/0 there). The n = 0
    // case falls through to bessel_y, which returns -Infinity.
    if z == 0.0 && n != 0.0 {
      return Ok(id_expr("ComplexInfinity"));
    }
    let result = bessel_y(n, z);
    return Ok(Expr::Real(result));
  }

  // Closed-form rules at half-integer orders.
  // Y_{m/2}(z) = -(-1)^k * J_{-m/2}(z) where k = (m-1)/2,
  // derived from Y_n = (J_n cos(n*Pi) - J_{-n}) / sin(n*Pi) at n = m/2.
  // We bake the sign into J_{-m/2}'s inner polynomial so the result
  // displays as Sqrt[2/Pi] * P / Sqrt[z] without an outer negation
  // wrapper (matching wolframscript).
  if let Some((n_num, n_den)) = expr_to_rational(n_expr)
    && n_den == 2
    && (n_num.unsigned_abs() <= 51)
    && (-n_num) % 2 != 0
    && !crate::functions::predicate_ast::is_numeric_q(z_expr)
  {
    let k = (n_num - 1).div_euclid(2);
    let sign: i128 = if k.rem_euclid(2) == 0 { -1 } else { 1 };
    let p =
      half_int_bessel_polynomial(-n_num, z_expr, "Sin", "Cos", BesselSign::J)?;
    let p_signed = if sign < 0 {
      crate::evaluator::evaluate_expr_to_expr(&neg(p))?
    } else {
      p
    };
    return wrap_with_sqrt_factor(&p_signed, z_expr);
  }

  // Negative integer order: Y_{-n}(z) = (-1)^n * Y_n(z).
  if let Expr::Integer(n) = n_expr
    && *n < 0
  {
    let pos_n = -n;
    let positive_call =
      call("BesselY", vec![Expr::Integer(pos_n), z_expr.clone()]);
    return if pos_n.unsigned_abs() & 1 == 0 {
      Ok(positive_call)
    } else {
      crate::evaluator::evaluate_expr_to_expr(&neg(positive_call))
    };
  }

  Ok(unevaluated("BesselY", args))
}

/// Machine Bessel Y_n(z) for real n and z > 0 (see [`bessel_f64`]).
pub fn bessel_y(n: f64, z: f64) -> f64 {
  // The pole at the origin; the callers report the order-dependent form.
  if z == 0.0 {
    return f64::NEG_INFINITY;
  }
  bessel_f64(BesselKind::Y, n, z).unwrap_or(f64::NAN)
}

/// SphericalBesselJ[n, z] — spherical Bessel function of the first kind.
/// SphericalBesselJ[n, z] = Sqrt[Pi/(2z)] * BesselJ[n + 1/2, z]
/// The four Coulomb wave functions, distinguished only by which spherical
/// function they reduce to at eta == 0 and the leading coefficient.
#[derive(Clone, Copy)]
enum CoulombKind {
  F,
  G,
  H1,
  H2,
}

/// CoulombF/G/H1/H2[L, eta, z]. At eta == 0 the Coulomb wave functions reduce
/// to spherical Bessel/Hankel functions, matching wolframscript:
///   CoulombF[L, 0, z]  =  z SphericalBesselJ[L, z]      (= Sin[z]    at L == 0)
///   CoulombG[L, 0, z]  = -z SphericalBesselY[L, z]      (= Cos[z]    at L == 0)
///   CoulombH1[L, 0, z] = I z SphericalHankelH1[L, z]    (= E^(I z)   at L == 0)
///   CoulombH2[L, 0, z] = -I z SphericalHankelH2[L, z]   (= E^(-I z)  at L == 0)
/// Nonzero eta (the genuine Coulomb regime) is left unevaluated, as wolframscript
/// keeps it symbolic.
pub fn coulomb_f_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  coulomb_wave_reduce(args, CoulombKind::F)
}

pub fn coulomb_g_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  coulomb_wave_reduce(args, CoulombKind::G)
}

pub fn coulomb_h1_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  coulomb_wave_reduce(args, CoulombKind::H1)
}

pub fn coulomb_h2_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  coulomb_wave_reduce(args, CoulombKind::H2)
}

fn coulomb_wave_reduce(
  args: &[Expr],
  kind: CoulombKind,
) -> Result<Expr, InterpreterError> {
  let name = match kind {
    CoulombKind::F => "CoulombF",
    CoulombKind::G => "CoulombG",
    CoulombKind::H1 => "CoulombH1",
    CoulombKind::H2 => "CoulombH2",
  };
  let uneval = || Ok(unevaluated(name, args));
  if args.len() != 3 {
    return uneval();
  }
  let (l, eta, z) = (&args[0], &args[1], &args[2]);
  // The elementary reduction only applies at eta == 0.
  let eta_zero = matches!(eta, Expr::Integer(0))
    || matches!(eta, Expr::Real(f) if *f == 0.0);
  if !eta_zero {
    // Nonzero eta (the genuine Coulomb regime), numerically once an argument
    // is inexact: F from its confluent-hypergeometric form, G from the
    // reflection formula at a non-integer order, H1 = G + i F, H2 = G - i F.
    let inexact = [l, eta, z].iter().any(|a| contains_inexact_real(a));
    if inexact
      && is_real_numeric(l)
      && let (Some(lf), Some(e), Some(r)) = (
        try_eval_to_f64(l),
        try_extract_complex_float(eta),
        try_extract_complex_float(z),
      )
    {
      let real = e.1 == 0.0 && r.1 == 0.0 && r.0 > 0.0;
      let (f, g) = coulomb_fg_c(lf, e, r);
      let g = match g {
        Some(g) => Some(g),
        // An integer order: G from the outgoing wave (real arguments only).
        None if real && lf >= 0.0 && lf.fract() == 0.0 => {
          let hplus = coulomb_hplus_expr(lf as i128, eta, z);
          let v = crate::evaluator::evaluate_expr_to_expr(&call1("Re", hplus))?;
          try_eval_to_f64(&v).map(|v| (v, 0.0))
        }
        None => None,
      };
      let out = |c: Cx| {
        if real {
          Expr::Real(c.0)
        } else {
          build_complex_float_expr(c.0, c.1)
        }
      };
      let both = |sign: f64| -> Option<Expr> {
        let g = g?;
        let (re, im) = (g.0 - sign * f.1, g.1 + sign * f.0);
        Some(if real {
          build_complex_float_expr(g.0, sign * f.0)
        } else {
          build_complex_float_expr(re, im)
        })
      };
      let v = match kind {
        CoulombKind::F => Some(out(f)),
        CoulombKind::G => g.map(out),
        CoulombKind::H1 => both(1.0),
        CoulombKind::H2 => both(-1.0),
      };
      if let Some(v) = v {
        return Ok(v);
      }
    }
    return uneval();
  }
  let i_unit = || id_expr("I");
  // L == 0: the spherical functions collapse to elementary form.
  if matches!(l, Expr::Integer(0)) {
    let elem = match kind {
      CoulombKind::F => call1("Sin", z.clone()),
      CoulombKind::G => call1("Cos", z.clone()),
      // E^(I z) and E^(-I z).
      CoulombKind::H1 => call1("Exp", times(vec![i_unit(), z.clone()])),
      CoulombKind::H2 => {
        call1("Exp", times(vec![Expr::Integer(-1), i_unit(), z.clone()]))
      }
    };
    return crate::evaluator::evaluate_expr_to_expr(&elem);
  }
  // General order: (coefficient) * z * SphericalXxx[L, z].
  let sph_name = match kind {
    CoulombKind::F => "SphericalBesselJ",
    CoulombKind::G => "SphericalBesselY",
    CoulombKind::H1 => "SphericalHankelH1",
    CoulombKind::H2 => "SphericalHankelH2",
  };
  let sph = call(sph_name, vec![l.clone(), z.clone()]);
  // Leading factors before z: F -> none, G -> -1, H1 -> I, H2 -> -I.
  let mut factors: Vec<Expr> = match kind {
    CoulombKind::F => vec![],
    CoulombKind::G => vec![Expr::Integer(-1)],
    CoulombKind::H1 => vec![i_unit()],
    CoulombKind::H2 => vec![Expr::Integer(-1), i_unit()],
  };
  factors.push(z.clone());
  factors.push(sph);
  let result = times(factors);
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// The outgoing Coulomb wave H+_L(eta, rho) = G_L + i F_L, as an (unevaluated)
/// expression:
///   H+ = (-i)^L e^(pi eta/2) e^(i sigma_L) W_{-i eta, L+1/2}(-2 i rho)
/// with sigma_L = Arg[Gamma[L+1+i eta]] the Coulomb phase shift. G = Re(H+),
/// H1 = H+, H2 = Conjugate(H+). Uses the evaluator's complex WhittakerW/Gamma.
fn coulomb_hplus_expr(l: i128, eta: &Expr, rho: &Expr) -> Expr {
  let i_unit = id_expr("I");
  // (-i)^L
  let neg_i_pow = pow(neg(i_unit.clone()), Expr::Integer(l));
  // e^(pi eta / 2)
  let exp_norm = call1(
    "Exp",
    times(vec![
      call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      const_expr("Pi"),
      eta.clone(),
    ]),
  );
  // e^(i sigma_L), sigma_L = Arg[Gamma[L+1 + i eta]]
  let sigma = call1(
    "Arg",
    call1(
      "Gamma",
      plus(vec![
        Expr::Integer(l + 1),
        times(vec![i_unit.clone(), eta.clone()]),
      ]),
    ),
  );
  let exp_phase = call1("Exp", times(vec![i_unit.clone(), sigma]));
  // WhittakerW[-i eta, L+1/2, -2 i rho]
  let whittaker = call(
    "WhittakerW",
    vec![
      times(vec![Expr::Integer(-1), i_unit.clone(), eta.clone()]),
      plus(vec![
        Expr::Integer(l),
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      ]),
      times(vec![Expr::Integer(-2), i_unit, rho.clone()]),
    ],
  );
  times(vec![neg_i_pow, exp_norm, exp_phase, whittaker])
}

/// A spherical Bessel function of complex machine arguments through the
/// cylindrical one: `Sqrt[Pi/(2 z)] BesselJ[n + 1/2, z]`. `None` unless that
/// comes out as a number.
fn spherical_from_cylindrical(
  bessel: &str,
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let [n, z] = args else {
    return Ok(None);
  };
  if !args.iter().any(contains_inexact_real)
    || !args
      .iter()
      .all(crate::functions::predicate_ast::is_numeric_q)
  {
    return Ok(None);
  }
  // Sqrt[Pi/2]/Sqrt[z]: on the branch cut the sign differs from that of
  // Sqrt[Pi/(2z)].
  let on_cut = try_eval_to_f64(z).is_some_and(|z| z < 0.0);
  let value = crate::evaluator::evaluate_expr_to_expr(&times(vec![
    Expr::Integer(if on_cut { -1 } else { 1 }),
    call1(
      "Sqrt",
      div2(const_expr("Pi"), times2(Expr::Integer(2), z.clone())),
    ),
    call(
      bessel,
      vec![plus2(n.clone(), make_rational(1, 2)), z.clone()],
    ),
  ]))?;
  Ok(
    try_extract_complex_float(&value)
      .filter(|(re, im)| re.is_finite() && im.is_finite())
      .map(|_| value),
  )
}

pub fn spherical_bessel_j_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("SphericalBesselJ", args));
  }

  let n_expr = &args[0];
  let z_expr = &args[1];
  if matches!(z_expr, Expr::Integer(0))
    && !matches!(n_expr, Expr::Real(_))
    && try_eval_to_f64(n_expr).is_some_and(|n| n > 0.0)
  {
    return Ok(Expr::Integer(0));
  }

  // Handle z = 0 case: SphericalBesselJ[0, 0] = 1, SphericalBesselJ[n, 0] = 0 for n > 0
  if matches!(z_expr, Expr::Integer(0))
    && let Some(n) = expr_to_i128(n_expr)
  {
    if n == 0 {
      return Ok(Expr::Integer(1));
    } else if n > 0 {
      return Ok(Expr::Integer(0));
    }
  }

  if let Some(value) = spherical_reflection("SphericalBesselJ", args) {
    return value;
  }

  // For numeric evaluation, compute Sqrt[Pi/(2z)] * BesselJ[n + 1/2, z]
  let has_real =
    matches!(n_expr, Expr::Real(_)) || matches!(z_expr, Expr::Real(_));
  let n_f64 = try_eval_to_f64(n_expr);
  let z_f64 = try_eval_to_f64(z_expr);

  // For a non-negative integer order with a real argument, evaluate the exact
  // elementary closed form rather than routing through the half-integer Bessel
  // series (which loses several ULPs even for n = 0). Spherical Bessel
  // functions of the first kind satisfy
  //   j_0(z) = Sin[z]/z,  j_1(z) = Sin[z]/z^2 - Cos[z]/z,
  //   j_{k+1}(z) = (2k+1)/z * j_k(z) - j_{k-1}(z),
  // so the upward recurrence reproduces wolframscript's value to machine
  // precision in the well-conditioned regime.
  if has_real
    && let (Some(n_val), Some(z_val)) = (n_f64, z_f64)
    && n_val >= 0.0
    && n_val.fract() == 0.0
    && n_val < 1.0e7
    && z_val != 0.0
  {
    let s = z_val.sin();
    let c = z_val.cos();
    let result = if n_val == 0.0 {
      s / z_val
    } else if z_val * z_val / 4.0 < n_val + 1.5 {
      // Below the turning point the upward recurrence is unstable (it
      // subtracts nearly equal terms). For small z the series
      //   j_n(z) = z^n/(2n+1)!! Sum[(-z^2/4)^k/(k! (n + 3/2)_k)]
      // has decreasing terms from the start, so no cancellation.
      // z^n/(2n+1)!!, which underflows long before a huge n is reached.
      let mut lead = 1.0f64;
      let mut k = 1.0;
      while k <= n_val && lead != 0.0 {
        lead *= z_val / (2.0 * k + 1.0);
        k += 1.0;
      }
      let q = -z_val * z_val / 4.0;
      let mut term = 1.0;
      let mut sum = 1.0;
      for k in 1..500 {
        let kf = k as f64;
        term *= q / (kf * (n_val + 0.5 + kf));
        sum += term;
        if term.abs() < 1e-17 * sum.abs() {
          break;
        }
      }
      lead * sum
    } else if z_val.abs() < n_val
      && let Some(bj) = crate::functions::math_ast::bessel_bigfloat::bessel_f64(
        crate::functions::math_ast::bessel_bigfloat::BesselKind::J,
        n_val + 0.5,
        z_val.abs(),
      )
    {
      // Between the series region and the turning point: Sqrt[Pi/(2z)]
      // J_{n+1/2}(z) from the arbitrary-precision Bessel core, with
      // j_n(-z) = (-1)^n j_n(z).
      let parity = if z_val < 0.0 && (n_val as u64) % 2 == 1 {
        -1.0
      } else {
        1.0
      };
      parity * (std::f64::consts::PI / (2.0 * z_val.abs())).sqrt() * bj
    } else {
      let mut j_prev = s / z_val; // j_0
      let mut j_curr = s / (z_val * z_val) - c / z_val; // j_1
      for k in 1..(n_val as u32) {
        let j_next = (2 * k + 1) as f64 / z_val * j_curr - j_prev;
        j_prev = j_curr;
        j_curr = j_next;
      }
      j_curr
    };
    // A negative argument puts Sqrt[Pi/(2z)] on its branch cut, so
    // wolframscript returns a complex number with a zero imaginary part.
    if z_val < 0.0 {
      return crate::evaluator::evaluate_function_call_ast(
        "Complex",
        &[Expr::Real(result), Expr::Real(0.0)],
      );
    }
    return Ok(Expr::Real(result));
  }

  if has_real
    && let (Some(n_val), Some(z_val)) = (n_f64, z_f64)
    && z_val > 0.0
  {
    let bessel_result = crate::evaluator::evaluate_expr_to_expr(&call(
      "BesselJ",
      vec![Expr::Real(n_val + 0.5), Expr::Real(z_val)],
    ))?;
    if let Some(bj) = try_eval_to_f64(&bessel_result) {
      let result = (std::f64::consts::PI / (2.0 * z_val)).sqrt() * bj;
      return Ok(Expr::Real(result));
    }
  }

  if args.iter().any(is_complex_argument)
    && let Some(value) =
      super::complex_special::inexact_special_value("SphericalBesselJ", args)
  {
    return Ok(value);
  }
  if is_complex_argument(n_expr)
    && args.iter().any(contains_inexact_real)
    && try_extract_complex_float(z_expr) == Some((0.0, 0.0))
    && try_extract_complex_float(n_expr).is_some_and(|(re, _)| re > 0.0)
  {
    return Ok(build_complex_float_expr_keep_real(0.0, 0.0));
  }
  if let Some(value) = spherical_from_cylindrical("BesselJ", args)? {
    return Ok(value);
  }

  // Return unevaluated for symbolic case
  Ok(unevaluated("SphericalBesselJ", args))
}

/// Whether `e` is a number off the real axis.
fn is_complex_argument(e: &Expr) -> bool {
  try_extract_complex_float(e).is_some_and(|(_, im)| im != 0.0)
}

/// Helper to build a Hankel-type function from two Bessel-type results
/// A spherical Bessel function of an integer order at an argument with a
/// minus sign: `j[n, -z] = (-1)^n j[n, z]`, `y[n, -z] = -(-1)^n y[n, z]` and
/// `h1[n, -z] = (-1)^n h2[n, z]`. `None` for anything else.
fn spherical_reflection(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let [Expr::Integer(n), z] = args else {
    return None;
  };
  if contains_inexact_real(z) {
    return None;
  }
  let positive = strip_negation(z)?;
  let (reflected, odd) = match name {
    "SphericalBesselJ" => (name, false),
    "SphericalBesselY" => (name, true),
    "SphericalHankelH1" => ("SphericalHankelH2", false),
    "SphericalHankelH2" => ("SphericalHankelH1", false),
    _ => return None,
  };
  let value = call(reflected, vec![args[0].clone(), positive]);
  Some(crate::evaluator::evaluate_expr_to_expr(
    &if (n % 2 != 0) == odd {
      value
    } else {
      neg(value)
    },
  ))
}

fn build_hankel(
  name: &str,
  j_name: &str,
  y_name: &str,
  sign: i128,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(format!(
      "{name} expects exactly 2 arguments"
    )));
  }
  // Y has a pole at 0 for every order, so the Hankel functions are
  // ComplexInfinity there.
  if matches!(&args[1], Expr::Integer(0))
    || matches!(&args[1], Expr::Real(f) if *f == 0.0)
  {
    return Ok(Expr::Identifier("ComplexInfinity".to_string()));
  }
  // A negative integer order reflects: H[-n, z] = (-1)^n H[n, z].
  // (The spherical ones have the half-integer orders and do not.)
  if let Expr::Integer(n) = &args[0]
    && *n < 0
    && !name.starts_with("Spherical")
  {
    let reflected = call(name, vec![Expr::Integer(-n), args[1].clone()]);
    let value = if n % 2 == 0 {
      reflected
    } else {
      times(vec![Expr::Integer(-1), reflected])
    };
    return crate::evaluator::evaluate_expr_to_expr(&value);
  }
  if let Some(value) = spherical_reflection(name, args) {
    return value;
  }
  // Only an inexact argument evaluates: `HankelH1[1, 2]` stays as it is.
  if !args.iter().any(contains_inexact_real) {
    return Ok(unevaluated(name, args));
  }
  if (args.iter().any(is_complex_argument)
    || arbitrary_precision_of(&[&args[0], &args[1]]).is_some())
    && let Some(value) =
      super::complex_special::inexact_special_value(name, args)
  {
    return Ok(value);
  }
  // Try numeric evaluation: compute BesselJ + sign*I*BesselY
  let j_result =
    crate::evaluator::evaluate_expr_to_expr(&call(j_name, args.to_vec()))?;
  let y_result =
    crate::evaluator::evaluate_expr_to_expr(&call(y_name, args.to_vec()))?;
  // Only proceed if both evaluated to numbers
  let j_val = try_eval_to_f64(&j_result);
  let y_val = try_eval_to_f64(&y_result);
  if let (Some(j), Some(y)) = (j_val, y_val)
    && j.is_finite()
    && y.is_finite()
  {
    let expr = plus(vec![
      Expr::Real(j),
      times(vec![
        call("Complex", vec![Expr::Integer(0), Expr::Integer(sign)]),
        Expr::Real(y),
      ]),
    ]);
    return crate::evaluator::evaluate_expr_to_expr(&expr);
  }
  // Complex values — a negative real argument puts `BesselY` (and a
  // non-integer order `BesselJ`) on its branch cut: J + sign i Y.
  if let (Some((jr, ji)), Some((yr, yi))) = (
    try_extract_complex_float(&j_result),
    try_extract_complex_float(&y_result),
  ) && (contains_inexact_real(&j_result) || contains_inexact_real(&y_result))
    && [jr, ji, yr, yi].iter().all(|v| v.is_finite())
  {
    let s = sign as f64;
    return Ok(build_complex_float_expr(jr - s * yi, ji + s * yr));
  }
  Ok(unevaluated(name, args))
}

/// SphericalBesselY[n, z] — spherical Bessel function of the second kind.
/// For non-negative integer `n` and nonzero real `z`, evaluate via the
/// closed-form base cases and the standard upward three-term recurrence
///   y_{n+1}(x) = (2n+1)/x · y_n(x) - y_{n-1}(x)
/// with y_0(x) = -cos(x)/x, y_1(x) = -sin(x)/x - cos(x)/x^2.
/// Falls back to Sqrt[Pi/(2z)] * BesselY[n + 1/2, z] for non-integer `n`.
pub fn spherical_bessel_y_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("SphericalBesselY", args));
  }

  let n_expr = &args[0];
  let z_expr = &args[1];
  if matches!(z_expr, Expr::Integer(0)) {
    return Ok(id_expr("ComplexInfinity"));
  }
  if let Some(value) = spherical_reflection("SphericalBesselY", args) {
    return value;
  }
  // (Orders this large leave every range.)
  if args.iter().any(contains_inexact_real)
    && try_eval_to_f64(n_expr).is_some_and(|n| n.abs() > 1e15)
  {
    return Ok(unevaluated("SphericalBesselY", args));
  }

  let has_real =
    matches!(n_expr, Expr::Real(_)) || matches!(z_expr, Expr::Real(_));
  let z_f64 = try_eval_to_f64(z_expr);

  // Integer-order direct evaluation (more accurate than the BesselY route).
  if has_real
    && let Some(n) = expr_to_i128(n_expr)
    && n >= 0
    && let Some(z) = z_f64
    && z != 0.0
  {
    let s = z.sin();
    let c = z.cos();
    let mut prev = -c / z; // y_0
    let mut curr = -s / z - c / (z * z); // y_1
    let result = if n == 0 {
      prev
    } else {
      for k in 1..n {
        let next = (2.0 * k as f64 + 1.0) / z * curr - prev;
        prev = curr;
        curr = next;
      }
      curr
    };
    // A negative argument puts Sqrt[Pi/(2z)] on its branch cut, so
    // wolframscript returns a complex number with a zero imaginary part.
    if z < 0.0 {
      return crate::evaluator::evaluate_function_call_ast(
        "Complex",
        &[Expr::Real(result), Expr::Real(0.0)],
      );
    }
    return Ok(Expr::Real(result));
  }

  // Fallback: Sqrt[Pi/(2z)] * BesselY[n + 1/2, z] for non-integer order.
  let n_f64 = try_eval_to_f64(n_expr);
  if has_real
    && let (Some(n_val), Some(z_val)) = (n_f64, z_f64)
    && z_val > 0.0
  {
    let bessel_result = crate::evaluator::evaluate_expr_to_expr(&call(
      "BesselY",
      vec![Expr::Real(n_val + 0.5), Expr::Real(z_val)],
    ))?;
    if let Some(by) = try_eval_to_f64(&bessel_result) {
      let result = (std::f64::consts::PI / (2.0 * z_val)).sqrt() * by;
      return Ok(Expr::Real(result));
    }
  }

  if args.iter().any(is_complex_argument)
    && let Some(value) =
      super::complex_special::inexact_special_value("SphericalBesselY", args)
  {
    return Ok(value);
  }
  if is_complex_argument(n_expr)
    && args.iter().any(contains_inexact_real)
    && try_extract_complex_float(z_expr) == Some((0.0, 0.0))
  {
    return Ok(id_expr("ComplexInfinity"));
  }
  if let Some(value) = spherical_from_cylindrical("BesselY", args)? {
    return Ok(value);
  }

  // Return unevaluated for symbolic case
  Ok(unevaluated("SphericalBesselY", args))
}

/// HankelH1[n, z] = BesselJ[n, z] + I * BesselY[n, z]
pub fn hankel_h1_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  build_hankel("HankelH1", "BesselJ", "BesselY", 1, args)
}

/// HankelH2[n, z] = BesselJ[n, z] - I * BesselY[n, z]
pub fn hankel_h2_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  build_hankel("HankelH2", "BesselJ", "BesselY", -1, args)
}

/// SphericalHankelH1[n, z] = SphericalBesselJ[n, z] + I * SphericalBesselY[n, z]
pub fn spherical_hankel_h1_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  build_hankel(
    "SphericalHankelH1",
    "SphericalBesselJ",
    "SphericalBesselY",
    1,
    args,
  )
}

/// SphericalHankelH2[n, z] = SphericalBesselJ[n, z] - I * SphericalBesselY[n, z]
pub fn spherical_hankel_h2_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  build_hankel(
    "SphericalHankelH2",
    "SphericalBesselJ",
    "SphericalBesselY",
    -1,
    args,
  )
}

// ─── Kelvin functions ─────────────────────────────────────────────────

/// Which of the four Kelvin functions.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kelvin {
  Ber,
  Bei,
  Ker,
  Kei,
}

/// `Kelvin…[nu, 0]` for a real order, as wolframscript gives it: the
/// series' constant term, `ComplexInfinity` where it has a pole, and a
/// machine number only when an argument is one and the value is not 0.
/// `None` (unevaluated) for a symbolic or complex order, but for `KelvinKei`
/// which is `Indeterminate` there.
fn kelvin_at_zero(kind: Kelvin, nu: &Expr, x: &Expr) -> Option<Expr> {
  let x_inexact = match x {
    Expr::Integer(0) => false,
    Expr::Real(f) if *f == 0.0 => true,
    _ => return None,
  };
  let nu_value = match nu {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      crate::functions::math_ast::try_eval_to_f64(nu)
    }
    _ => None,
  };
  let Some(nu_value) = nu_value else {
    let symbolic = !matches!(nu, Expr::Integer(_) | Expr::Real(_))
      && crate::functions::math_ast::try_extract_complex_f64(nu).is_none();
    return (kind == Kelvin::Kei && symbolic)
      .then(|| Expr::Identifier("Indeterminate".into()));
  };
  let inexact = x_inexact || matches!(nu, Expr::Real(_));
  let number = |exact: Expr, value: f64| {
    if inexact { Expr::Real(value) } else { exact }
  };
  let pole = || Expr::Identifier("ComplexInfinity".into());
  Some(match kind {
    Kelvin::Ber | Kelvin::Bei if nu_value < 0.0 => pole(),
    Kelvin::Ber if nu_value == 0.0 => number(Expr::Integer(1), 1.0),
    Kelvin::Bei if nu_value == 0.0 => number(Expr::Integer(0), 0.0),
    Kelvin::Ber | Kelvin::Bei => Expr::Integer(0),
    Kelvin::Ker if nu_value == 0.0 => Expr::Identifier("Infinity".into()),
    // ker_2 is the one order whose leading term is purely imaginary.
    Kelvin::Ker if nu_value.abs() == 2.0 => number(
      Expr::FunctionCall {
        name: "Rational".into(),
        args: vec![Expr::Integer(1), Expr::Integer(2)].into(),
      },
      0.5,
    ),
    Kelvin::Kei if nu_value == 0.0 => number(
      Expr::FunctionCall {
        name: "Times".into(),
        args: vec![
          Expr::FunctionCall {
            name: "Rational".into(),
            args: vec![Expr::Integer(-1), Expr::Integer(4)].into(),
          },
          Expr::Identifier("Pi".into()),
        ]
        .into(),
      },
      -std::f64::consts::FRAC_PI_4,
    ),
    Kelvin::Ker | Kelvin::Kei => pole(),
  })
}
// Defined via BesselJ on a rotated argument:
//   ber(x) + I·bei(x) = BesselJ[0, x·e^(3 Pi I/4)]
//   ker(x) + I·kei(x) = e^(-Pi·I/2)·BesselK[0, x·e^(Pi I/4)]
// The real-valued series for ber and bei are used directly.

/// Real-valued `ber(x)` via its power series.
fn ber_series(x: f64) -> f64 {
  let u = (x * 0.5) * (x * 0.5);
  let mut term = 1.0; // k=0 term
  let mut sum = term;
  for k in 1..200usize {
    let k2 = (2 * k) as f64;
    term *= -u * u / ((k2 - 1.0) * k2 * (k2 - 1.0) * k2);
    sum += term;
    if term.abs() < 1e-18 * sum.abs().max(1.0) {
      break;
    }
  }
  sum
}

/// Real-valued `bei(x)` via its power series.
fn bei_series(x: f64) -> f64 {
  let u = (x * 0.5) * (x * 0.5);
  let mut term = u; // k=0 term = (x/2)^2
  let mut sum = term;
  for k in 1..200usize {
    let k2 = (2 * k) as f64;
    term *= -u * u / (k2 * (k2 + 1.0) * k2 * (k2 + 1.0));
    sum += term;
    if term.abs() < 1e-18 * sum.abs().max(1.0) {
      break;
    }
  }
  sum
}

/// Complex-valued `ber(z)` via its power series; same series as the real
/// version but with complex arithmetic.
fn ber_series_complex(re: f64, im: f64) -> (f64, f64) {
  let half_re = re * 0.5;
  let half_im = im * 0.5;
  // u = (z/2)^2
  let u_re = half_re * half_re - half_im * half_im;
  let u_im = 2.0 * half_re * half_im;
  // u_sq = (z/2)^4
  let u_sq_re = u_re * u_re - u_im * u_im;
  let u_sq_im = 2.0 * u_re * u_im;

  let mut term_re = 1.0_f64; // k=0 term = 1
  let mut term_im = 0.0_f64;
  let mut sum_re = term_re;
  let mut sum_im = term_im;
  for k in 1..200usize {
    let k2 = (2 * k) as f64;
    let denom = (k2 - 1.0) * k2 * (k2 - 1.0) * k2;
    let factor = -1.0 / denom;
    let new_re = (term_re * u_sq_re - term_im * u_sq_im) * factor;
    let new_im = (term_re * u_sq_im + term_im * u_sq_re) * factor;
    term_re = new_re;
    term_im = new_im;
    sum_re += term_re;
    sum_im += term_im;
    let term_mag2 = term_re * term_re + term_im * term_im;
    let sum_mag2 = sum_re * sum_re + sum_im * sum_im;
    if term_mag2 < 1e-36 * sum_mag2.max(1.0) {
      break;
    }
  }
  (sum_re, sum_im)
}

/// Complex-valued `bei(z)` via its power series; same series as the real
/// version but with complex arithmetic.
fn bei_series_complex(re: f64, im: f64) -> (f64, f64) {
  let half_re = re * 0.5;
  let half_im = im * 0.5;
  // u = (z/2)^2
  let u_re = half_re * half_re - half_im * half_im;
  let u_im = 2.0 * half_re * half_im;
  // u_sq = (z/2)^4
  let u_sq_re = u_re * u_re - u_im * u_im;
  let u_sq_im = 2.0 * u_re * u_im;

  let mut term_re = u_re; // k=0 term = (z/2)^2
  let mut term_im = u_im;
  let mut sum_re = term_re;
  let mut sum_im = term_im;
  for k in 1..200usize {
    let k2 = (2 * k) as f64;
    let denom = k2 * (k2 + 1.0) * k2 * (k2 + 1.0);
    let factor = -1.0 / denom;
    let new_re = (term_re * u_sq_re - term_im * u_sq_im) * factor;
    let new_im = (term_re * u_sq_im + term_im * u_sq_re) * factor;
    term_re = new_re;
    term_im = new_im;
    sum_re += term_re;
    sum_im += term_im;
    let term_mag2 = term_re * term_re + term_im * term_im;
    let sum_mag2 = sum_re * sum_re + sum_im * sum_im;
    if term_mag2 < 1e-36 * sum_mag2.max(1.0) {
      break;
    }
  }
  (sum_re, sum_im)
}

/// 2-arg `ber_ν(x)`/`bei_ν(x)` via the series:
///   J_ν(x e^{3πI/4}) = (x/2)^ν e^{3πIν/4} Σ_{k≥0} (-1)^k (x/2)^{2k}/(k! Γ(ν+k+1)) e^{3πIk/2}
/// Splitting the inner sum by `k mod 2` into real/imaginary parts gives:
///   ber_ν(x) = (x/2)^ν (cos(3πν/4) S_re - sin(3πν/4) S_im)
///   bei_ν(x) = (x/2)^ν (sin(3πν/4) S_re + cos(3πν/4) S_im)
/// where
///   S_re = Σ_{m≥0} (-1)^m (x/2)^{4m} / ((2m)! Γ(ν+2m+1))
///   S_im = Σ_{m≥0} (-1)^m (x/2)^{4m+2} / ((2m+1)! Γ(ν+2m+2))
fn ber_bei_nu_series(nu: f64, x: f64) -> (f64, f64) {
  use std::f64::consts::PI;
  let half = x * 0.5;
  let half2 = half * half;
  let half4 = half2 * half2;

  let mut s_re = 0.0_f64;
  let mut s_im = 0.0_f64;
  // term_re: (x/2)^(4m) / ((2m)! Γ(ν+2m+1))
  // term_im: (x/2)^(4m+2) / ((2m+1)! Γ(ν+2m+2))
  let mut term_re = (-ln_gamma(nu + 1.0)).exp(); // m=0
  let mut term_im = half2 * (-ln_gamma(nu + 2.0)).exp(); // m=0
  s_re += term_re;
  s_im += term_im;
  for m in 1..200usize {
    let m2 = (2 * m) as f64;
    let m2p1 = (2 * m + 1) as f64;
    // term_re_m = -term_re_{m-1} * half4 / ((2m-1)*(2m)*(ν+2m-1)*(ν+2m))
    term_re *= -half4 / (m2 * (m2 - 1.0) * (nu + m2 - 1.0) * (nu + m2));
    // term_im_m = -term_im_{m-1} * half4 / ((2m)*(2m+1)*(ν+2m)*(ν+2m+1))
    term_im *= -half4 / (m2 * m2p1 * (nu + m2) * (nu + m2p1));
    s_re += term_re;
    s_im += term_im;
    if term_re.abs() < 1e-18 * s_re.abs().max(1.0)
      && term_im.abs() < 1e-18 * s_im.abs().max(1.0)
    {
      break;
    }
  }
  let pref = half.powf(nu);
  let theta = 0.75 * PI * nu;
  let c = theta.cos();
  let s = theta.sin();
  let ber = pref * (c * s_re - s * s_im);
  let bei = pref * (s * s_re + c * s_im);
  (ber, bei)
}

/// KelvinBer[x] - real part of BesselJ[0, x·e^(3πI/4)].
pub fn kelvin_ber_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if !(args.len() == 1 || args.len() == 2) {
    return Err(InterpreterError::EvaluationError(
      "KelvinBer expects 1 or 2 arguments".into(),
    ));
  }
  // Order 0 at a machine complex argument: the one-argument series.
  if args.len() == 2
    && matches!(&args[0], Expr::Integer(0))
    && crate::syntax::contains_inexact(&args[1])
    && try_extract_complex_f64(&args[1]).is_some_and(|(_, im)| im != 0.0)
  {
    return kelvin_ber_ast(&args[1..]);
  }
  if args.len() == 2 {
    if let Some(value) = kelvin_at_zero(Kelvin::Ber, &args[0], &args[1]) {
      return Ok(value);
    }
    let nu = match &args[0] {
      Expr::Integer(n) => Some(*n as f64),
      Expr::Real(f) => Some(*f),
      _ => None,
    };
    let x = match &args[1] {
      Expr::Integer(n) if *n > 0 => Some(*n as f64),
      Expr::Real(f) if *f > 0.0 => Some(*f),
      _ => None,
    };
    // Only numericize when an argument is inexact (a Real). With exact integer
    // / symbolic arguments wolframscript keeps the symbolic two-argument form.
    let any_real =
      matches!(&args[0], Expr::Real(_)) || matches!(&args[1], Expr::Real(_));
    if any_real && let (Some(nu), Some(x)) = (nu, x) {
      let (ber, _) = ber_bei_nu_series(nu, x);
      return Ok(Expr::Real(ber));
    }
    return Ok(unevaluated("KelvinBer", args));
  }
  if let Some(x) = match &args[0] {
    Expr::Real(f) => Some(*f),
    _ => None,
  } {
    return Ok(Expr::Real(ber_series(x)));
  }
  if let Some((re, im)) = try_extract_complex_f64(&args[0])
    && im != 0.0
    && crate::syntax::contains_inexact(&args[0])
  {
    let (rr, ri) = ber_series_complex(re, im);
    return Ok(build_complex_float_expr(rr, ri));
  }
  // KelvinBer[z] = KelvinBer[0, z] for exact/symbolic z (matches wolframscript).
  if let Some(value) = kelvin_at_zero(Kelvin::Ber, &Expr::Integer(0), &args[0])
  {
    return Ok(value);
  }
  Ok(call("KelvinBer", vec![Expr::Integer(0), args[0].clone()]))
}

/// KelvinBei[x] - imaginary part of BesselJ[0, x·e^(3πI/4)].
pub fn kelvin_bei_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if !(args.len() == 1 || args.len() == 2) {
    return Err(InterpreterError::EvaluationError(
      "KelvinBei expects 1 or 2 arguments".into(),
    ));
  }
  // Order 0 at a machine complex argument: the one-argument series.
  if args.len() == 2
    && matches!(&args[0], Expr::Integer(0))
    && crate::syntax::contains_inexact(&args[1])
    && try_extract_complex_f64(&args[1]).is_some_and(|(_, im)| im != 0.0)
  {
    return kelvin_bei_ast(&args[1..]);
  }
  if args.len() == 2 {
    if let Some(value) = kelvin_at_zero(Kelvin::Bei, &args[0], &args[1]) {
      return Ok(value);
    }
    let nu = match &args[0] {
      Expr::Integer(n) => Some(*n as f64),
      Expr::Real(f) => Some(*f),
      _ => None,
    };
    let x = match &args[1] {
      Expr::Integer(n) if *n > 0 => Some(*n as f64),
      Expr::Real(f) if *f > 0.0 => Some(*f),
      _ => None,
    };
    // Only numericize when an argument is inexact (a Real). With exact integer
    // / symbolic arguments wolframscript keeps the symbolic two-argument form.
    let any_real =
      matches!(&args[0], Expr::Real(_)) || matches!(&args[1], Expr::Real(_));
    if any_real && let (Some(nu), Some(x)) = (nu, x) {
      let (_, bei) = ber_bei_nu_series(nu, x);
      return Ok(Expr::Real(bei));
    }
    return Ok(unevaluated("KelvinBei", args));
  }
  if let Some(x) = match &args[0] {
    Expr::Real(f) => Some(*f),
    _ => None,
  } {
    return Ok(Expr::Real(bei_series(x)));
  }
  if let Some((re, im)) = try_extract_complex_f64(&args[0])
    && im != 0.0
    && crate::syntax::contains_inexact(&args[0])
  {
    let (rr, ri) = bei_series_complex(re, im);
    return Ok(build_complex_float_expr(rr, ri));
  }
  // KelvinBei[z] = KelvinBei[0, z] for exact/symbolic z (matches wolframscript).
  if let Some(value) = kelvin_at_zero(Kelvin::Bei, &Expr::Integer(0), &args[0])
  {
    return Ok(value);
  }
  Ok(call("KelvinBei", vec![Expr::Integer(0), args[0].clone()]))
}

/// Real-valued `ker(x)` via the standard power series (DLMF 10.65.6).
///   ker(x) = -[γ + ln(x/2)] ber(x) + (π/4) bei(x)
///          + Σ_{k=1..} (-1)^k φ(2k) (x/2)^(4k) / ((2k)!)^2
/// where φ(n) = 1 + 1/2 + … + 1/n.
fn ker_series(x: f64) -> f64 {
  use std::f64::consts::PI;
  let euler_gamma = std::f64::consts::EULER_GAMMA;
  let half = x * 0.5;
  let half2 = half * half;
  let mut total =
    -(euler_gamma + (half).ln()) * ber_series(x) + (PI / 4.0) * bei_series(x);
  // k = 1..∞: term_k = (-1)^k * φ(2k) * half^(4k) / ((2k)!)^2
  let mut phi = 0.0_f64; // φ(0)
  let mut fact_sq = 1.0_f64; // ((2*0)!)^2 = 1
  let mut half_pow = 1.0_f64; // half^(4*0)
  for k in 1..200usize {
    // accumulate φ(2k-1), φ(2k)
    let n2m1 = (2 * k - 1) as f64;
    let n2 = (2 * k) as f64;
    phi += 1.0 / n2m1 + 1.0 / n2;
    fact_sq *= n2m1 * n2 * n2m1 * n2; // ((2k)!)^2 / ((2k-2)!)^2
    half_pow *= half2 * half2;
    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
    let term = sign * phi * half_pow / fact_sq;
    total += term;
    if term.abs() < 1e-18 * total.abs().max(1.0) {
      break;
    }
  }
  total
}

/// Real-valued `kei(x)` via the standard power series (DLMF 10.65.7).
///   kei(x) = -[γ + ln(x/2)] bei(x) - (π/4) ber(x)
///          + Σ_{k=0..} (-1)^k φ(2k+1) (x/2)^(4k+2) / ((2k+1)!)^2
fn kei_series(x: f64) -> f64 {
  use std::f64::consts::PI;
  let euler_gamma = std::f64::consts::EULER_GAMMA;
  let half = x * 0.5;
  let half2 = half * half;
  let mut total =
    -(euler_gamma + (half).ln()) * bei_series(x) - (PI / 4.0) * ber_series(x);
  // k = 0..∞: term_k = (-1)^k * φ(2k+1) * half^(4k+2) / ((2k+1)!)^2
  let mut phi = 1.0_f64; // φ(1)
  let mut fact_sq = 1.0_f64; // ((2*0+1)!)^2 = 1
  let mut half_pow = half2; // half^(4*0+2)
  total += phi * half_pow / fact_sq;
  for k in 1..200usize {
    let n2 = (2 * k) as f64;
    let n2p1 = (2 * k + 1) as f64;
    phi += 1.0 / n2 + 1.0 / n2p1;
    fact_sq *= n2 * n2p1 * n2 * n2p1; // ((2k+1)!)^2 / ((2k-1)!)^2
    half_pow *= half2 * half2;
    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
    let term = sign * phi * half_pow / fact_sq;
    total += term;
    if term.abs() < 1e-18 * total.abs().max(1.0) {
      break;
    }
  }
  total
}

/// Complex-valued `ker(z)` via the same series as the real version. The
/// log term becomes complex via `Log[r] + I·θ`; the rest is straight
/// complex arithmetic.
fn ker_series_complex(re: f64, im: f64) -> (f64, f64) {
  use std::f64::consts::PI;
  let euler_gamma = std::f64::consts::EULER_GAMMA;
  let half_re = re * 0.5;
  let half_im = im * 0.5;
  // ln(z/2) = ln|z/2| + I*arg(z/2)
  let ln_mag = 0.5 * (half_re * half_re + half_im * half_im).ln();
  let ln_arg = half_im.atan2(half_re);
  // half^2, half^4 (complex)
  let half2_re = half_re * half_re - half_im * half_im;
  let half2_im = 2.0 * half_re * half_im;
  let half4_re = half2_re * half2_re - half2_im * half2_im;
  let half4_im = 2.0 * half2_re * half2_im;

  let (ber_re, ber_im) = ber_series_complex(re, im);
  let (bei_re, bei_im) = bei_series_complex(re, im);
  // -(γ + ln(z/2)) * ber(z) + (π/4) * bei(z)
  let a_re = -(euler_gamma + ln_mag);
  let a_im = -ln_arg;
  let mut total_re = a_re * ber_re - a_im * ber_im + (PI / 4.0) * bei_re;
  let mut total_im = a_re * ber_im + a_im * ber_re + (PI / 4.0) * bei_im;

  // Σ_{k=1..} (-1)^k φ(2k) (z/2)^(4k) / ((2k)!)^2
  let mut phi = 0.0_f64;
  let mut fact_sq = 1.0_f64;
  let mut half_pow_re = 1.0_f64; // (z/2)^0
  let mut half_pow_im = 0.0_f64;
  for k in 1..200usize {
    let n2m1 = (2 * k - 1) as f64;
    let n2 = (2 * k) as f64;
    phi += 1.0 / n2m1 + 1.0 / n2;
    fact_sq *= n2m1 * n2 * n2m1 * n2;
    let new_re = half_pow_re * half4_re - half_pow_im * half4_im;
    let new_im = half_pow_re * half4_im + half_pow_im * half4_re;
    half_pow_re = new_re;
    half_pow_im = new_im;
    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
    let factor = sign * phi / fact_sq;
    let term_re = factor * half_pow_re;
    let term_im = factor * half_pow_im;
    total_re += term_re;
    total_im += term_im;
    let term_mag2 = term_re * term_re + term_im * term_im;
    let total_mag2 = total_re * total_re + total_im * total_im;
    if term_mag2 < 1e-36 * total_mag2.max(1.0) {
      break;
    }
  }
  (total_re, total_im)
}

/// Complex-valued `kei(z)` via the same series as the real version.
fn kei_series_complex(re: f64, im: f64) -> (f64, f64) {
  use std::f64::consts::PI;
  let euler_gamma = std::f64::consts::EULER_GAMMA;
  let half_re = re * 0.5;
  let half_im = im * 0.5;
  let ln_mag = 0.5 * (half_re * half_re + half_im * half_im).ln();
  let ln_arg = half_im.atan2(half_re);
  let half2_re = half_re * half_re - half_im * half_im;
  let half2_im = 2.0 * half_re * half_im;
  let half4_re = half2_re * half2_re - half2_im * half2_im;
  let half4_im = 2.0 * half2_re * half2_im;

  let (ber_re, ber_im) = ber_series_complex(re, im);
  let (bei_re, bei_im) = bei_series_complex(re, im);
  // -(γ + ln(z/2)) * bei(z) - (π/4) * ber(z)
  let a_re = -(euler_gamma + ln_mag);
  let a_im = -ln_arg;
  let mut total_re = a_re * bei_re - a_im * bei_im - (PI / 4.0) * ber_re;
  let mut total_im = a_re * bei_im + a_im * bei_re - (PI / 4.0) * ber_im;

  // Σ_{k=0..} (-1)^k φ(2k+1) (z/2)^(4k+2) / ((2k+1)!)^2
  // k = 0 term = φ(1) * (z/2)^2 / 1 = half2
  let mut phi = 1.0_f64;
  let mut fact_sq = 1.0_f64;
  let mut half_pow_re = half2_re;
  let mut half_pow_im = half2_im;
  total_re += phi * half_pow_re / fact_sq;
  total_im += phi * half_pow_im / fact_sq;
  for k in 1..200usize {
    let n2 = (2 * k) as f64;
    let n2p1 = (2 * k + 1) as f64;
    phi += 1.0 / n2 + 1.0 / n2p1;
    fact_sq *= n2 * n2p1 * n2 * n2p1;
    let new_re = half_pow_re * half4_re - half_pow_im * half4_im;
    let new_im = half_pow_re * half4_im + half_pow_im * half4_re;
    half_pow_re = new_re;
    half_pow_im = new_im;
    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
    let factor = sign * phi / fact_sq;
    let term_re = factor * half_pow_re;
    let term_im = factor * half_pow_im;
    total_re += term_re;
    total_im += term_im;
    let term_mag2 = term_re * term_re + term_im * term_im;
    let total_mag2 = total_re * total_re + total_im * total_im;
    if term_mag2 < 1e-36 * total_mag2.max(1.0) {
      break;
    }
  }
  (total_re, total_im)
}

/// 2-arg `ker_ν(x)`/`kei_ν(x)` for non-integer ν > 0 via
///   ker_ν + I·kei_ν = e^{-νπI/2} K_ν(x e^{πI/4})
///                   = (π/(2 sin νπ)) [(ber_{-ν}+I·bei_{-ν}) - e^{-νπI}(ber_ν+I·bei_ν)]
/// which reduces to
///   ker_ν(x) = (π/(2 sin νπ)) (ber_{-ν}(x) - cos(νπ) ber_ν(x) - sin(νπ) bei_ν(x))
///   kei_ν(x) = (π/(2 sin νπ)) (bei_{-ν}(x) - cos(νπ) bei_ν(x) + sin(νπ) ber_ν(x))
fn ker_kei_nu_series(nu: f64, x: f64) -> Option<(f64, f64)> {
  use std::f64::consts::PI;
  // Handle integer ν via a separate path to avoid 1/sin(νπ) → ∞.
  if (nu - nu.round()).abs() < 1e-12 {
    return None;
  }
  let (ber_p, bei_p) = ber_bei_nu_series(nu, x);
  let (ber_m, bei_m) = ber_bei_nu_series(-nu, x);
  let s_nu_pi = (nu * PI).sin();
  let c_nu_pi = (nu * PI).cos();
  let c = PI / (2.0 * s_nu_pi);
  let ker = c * (ber_m - c_nu_pi * ber_p - s_nu_pi * bei_p);
  let kei = c * (bei_m - c_nu_pi * bei_p + s_nu_pi * ber_p);
  Some((ker, kei))
}

/// KelvinKer[x] - real part of e^(-Pi·I/2)·BesselK[0, x·e^(Pi I/4)].
pub fn kelvin_ker_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if !(args.len() == 1 || args.len() == 2) {
    return Err(InterpreterError::EvaluationError(
      "KelvinKer expects 1 or 2 arguments".into(),
    ));
  }
  // Order 0 at a machine complex argument: the one-argument series.
  if args.len() == 2
    && matches!(&args[0], Expr::Integer(0))
    && crate::syntax::contains_inexact(&args[1])
    && try_extract_complex_f64(&args[1]).is_some_and(|(_, im)| im != 0.0)
  {
    return kelvin_ker_ast(&args[1..]);
  }
  if args.len() == 2 {
    if let Some(value) = kelvin_at_zero(Kelvin::Ker, &args[0], &args[1]) {
      return Ok(value);
    }
    let nu = match &args[0] {
      Expr::Integer(n) => Some(*n as f64),
      Expr::Real(f) => Some(*f),
      _ => None,
    };
    let x = match &args[1] {
      Expr::Integer(n) if *n > 0 => Some(*n as f64),
      Expr::Real(f) if *f > 0.0 => Some(*f),
      _ => None,
    };
    // Only numericize when an argument is inexact (a Real). With exact integer
    // / symbolic arguments wolframscript keeps the symbolic two-argument form.
    let any_real =
      matches!(&args[0], Expr::Real(_)) || matches!(&args[1], Expr::Real(_));
    if any_real
      && let (Some(nu), Some(x)) = (nu, x)
      && let Some((ker, _)) = ker_kei_nu_series(nu, x)
    {
      return Ok(Expr::Real(ker));
    }
    return Ok(unevaluated("KelvinKer", args));
  }
  if let Some(x) = match &args[0] {
    Expr::Real(f) if *f > 0.0 => Some(*f),
    _ => None,
  } {
    return Ok(Expr::Real(ker_series(x)));
  }
  if let Some((re, im)) = try_extract_complex_f64(&args[0])
    && im != 0.0
    && crate::syntax::contains_inexact(&args[0])
  {
    let (rr, ri) = ker_series_complex(re, im);
    return Ok(build_complex_float_expr(rr, ri));
  }
  // KelvinKer[z] = KelvinKer[0, z] for exact/symbolic z (matches wolframscript).
  if let Some(value) = kelvin_at_zero(Kelvin::Ker, &Expr::Integer(0), &args[0])
  {
    return Ok(value);
  }
  Ok(call("KelvinKer", vec![Expr::Integer(0), args[0].clone()]))
}

/// KelvinKei[x] - imaginary part of e^(-Pi·I/2)·BesselK[0, x·e^(Pi I/4)].
pub fn kelvin_kei_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if !(args.len() == 1 || args.len() == 2) {
    return Err(InterpreterError::EvaluationError(
      "KelvinKei expects 1 or 2 arguments".into(),
    ));
  }
  // Order 0 at a machine complex argument: the one-argument series.
  if args.len() == 2
    && matches!(&args[0], Expr::Integer(0))
    && crate::syntax::contains_inexact(&args[1])
    && try_extract_complex_f64(&args[1]).is_some_and(|(_, im)| im != 0.0)
  {
    return kelvin_kei_ast(&args[1..]);
  }
  if args.len() == 2 {
    if let Some(value) = kelvin_at_zero(Kelvin::Kei, &args[0], &args[1]) {
      return Ok(value);
    }
    let nu = match &args[0] {
      Expr::Integer(n) => Some(*n as f64),
      Expr::Real(f) => Some(*f),
      _ => None,
    };
    let x = match &args[1] {
      Expr::Integer(n) if *n > 0 => Some(*n as f64),
      Expr::Real(f) if *f > 0.0 => Some(*f),
      _ => None,
    };
    // Only numericize when an argument is inexact (a Real). With exact integer
    // / symbolic arguments wolframscript keeps the symbolic two-argument form.
    let any_real =
      matches!(&args[0], Expr::Real(_)) || matches!(&args[1], Expr::Real(_));
    if any_real
      && let (Some(nu), Some(x)) = (nu, x)
      && let Some((_, kei)) = ker_kei_nu_series(nu, x)
    {
      return Ok(Expr::Real(kei));
    }
    return Ok(unevaluated("KelvinKei", args));
  }
  if let Some(x) = match &args[0] {
    Expr::Real(f) if *f > 0.0 => Some(*f),
    _ => None,
  } {
    return Ok(Expr::Real(kei_series(x)));
  }
  if let Some((re, im)) = try_extract_complex_f64(&args[0])
    && im != 0.0
    && crate::syntax::contains_inexact(&args[0])
  {
    let (rr, ri) = kei_series_complex(re, im);
    return Ok(build_complex_float_expr(rr, ri));
  }
  // KelvinKei[z] = KelvinKei[0, z] for exact/symbolic z (matches wolframscript).
  if let Some(value) = kelvin_at_zero(Kelvin::Kei, &Expr::Integer(0), &args[0])
  {
    return Ok(value);
  }
  Ok(call("KelvinKei", vec![Expr::Integer(0), args[0].clone()]))
}

type Cx = (f64, f64);

fn cx_mul(a: Cx, b: Cx) -> Cx {
  (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn cx_ln(a: Cx) -> Cx {
  (a.0.hypot(a.1).ln(), a.1.atan2(a.0))
}

fn cx_exp(a: Cx) -> Cx {
  let m = a.0.exp();
  (m * a.1.cos(), m * a.1.sin())
}

/// (z/2)^p for real p. Integer powers use repeated multiplication so that
/// negative real arguments stay exact instead of going through the log.
fn cx_half_pow(half: Cx, p: f64) -> Cx {
  if p == p.floor() && p.abs() < 1e6 {
    let mut r = (1.0, 0.0);
    for _ in 0..(p.abs() as u64) {
      r = cx_mul(r, half);
    }
    if p < 0.0 {
      let d = r.0 * r.0 + r.1 * r.1;
      return (r.0 / d, -r.1 / d);
    }
    return r;
  }
  let (lr, li) = cx_ln(half);
  cx_exp((p * lr, p * li))
}

/// Power series for J_nu(z) (sign = -1) and I_nu(z) (sign = +1) at a complex
/// argument and real order nu (not a negative integer):
///   (z/2)^nu / Gamma(nu+1) * Sum_k (sign*(z/2)^2)^k / (k! (nu+1)_k)
/// Returns the value with the sum of its terms' magnitudes, which bounds
/// the sum's rounding error (see [`MACHINE_SERIES_MAX_LOSS`]).
fn bessel_series_complex(nu: f64, z: Cx, sign: f64) -> (Cx, f64) {
  let half = (z.0 * 0.5, z.1 * 0.5);
  let u = cx_mul(half, half);
  let u = (sign * u.0, sign * u.1);
  let pref = cx_half_pow(half, nu);
  let g = 1.0 / gamma_fn(nu + 1.0);
  let mut term = (g, 0.0);
  let mut sum = term;
  let mut magnitude = g.abs();
  for k in 1..500usize {
    let f = 1.0 / (k as f64 * (nu + k as f64));
    term = cx_mul(term, (u.0 * f, u.1 * f));
    sum = (sum.0 + term.0, sum.1 + term.1);
    magnitude += term.0.hypot(term.1);
    if term.0.hypot(term.1) < 1e-17 * sum.0.hypot(sum.1).max(1e-300) {
      break;
    }
  }
  (cx_mul(pref, sum), magnitude * pref.0.hypot(pref.1))
}

/// Sum_{k>=0} (psi(k+1) + psi(n+k+1)) * (sign*u)^k / (k! (n+k)!) with
/// u = (z/2)^2, shared by the integer-order Y_n and K_n expansions, with
/// the sum of its terms' magnitudes.
fn bessel_digamma_series_complex(n: u64, z: Cx, sign: f64) -> (Cx, f64) {
  let half = (z.0 * 0.5, z.1 * 0.5);
  let u = cx_mul(half, half);
  let u = (sign * u.0, sign * u.1);
  let n_f = n as f64;
  let mut fact_n = 1.0;
  for i in 1..=n {
    fact_n *= i as f64;
  }
  let mut term = (1.0 / fact_n, 0.0);
  let mut sum = (0.0, 0.0);
  let mut magnitude = 0.0;
  for k in 0..500usize {
    let kf = k as f64;
    let w = digamma(kf + 1.0) + digamma(n_f + kf + 1.0);
    let contrib = (term.0 * w, term.1 * w);
    sum = (sum.0 + contrib.0, sum.1 + contrib.1);
    magnitude += contrib.0.hypot(contrib.1);
    let f = 1.0 / ((kf + 1.0) * (n_f + kf + 1.0));
    term = cx_mul(term, (u.0 * f, u.1 * f));
    if k > 2
      && contrib.0.hypot(contrib.1) < 1e-17 * sum.0.hypot(sum.1).max(1e-300)
    {
      break;
    }
  }
  (sum, magnitude)
}

/// Finite sum Sum_{k=0}^{n-1} (n-k-1)!/k! * (sign*(z/2)^2)^k, multiplied by
/// (z/2)^(-n); the leading part of the Y_n and K_n expansions. Returns the
/// value with the sum of its terms' magnitudes.
fn bessel_finite_sum_complex(n: u64, z: Cx, sign: f64) -> (Cx, f64) {
  let half = (z.0 * 0.5, z.1 * 0.5);
  let u = cx_mul(half, half);
  let u = (sign * u.0, sign * u.1);
  let mut sum = (0.0, 0.0);
  let mut upow = (1.0, 0.0);
  let mut ratio = 1.0; // (n-k-1)!/k!
  let mut magnitude = 0.0;
  for i in 1..n {
    ratio *= i as f64;
  }
  for k in 0..n {
    sum = (sum.0 + ratio * upow.0, sum.1 + ratio * upow.1);
    magnitude += ratio * upow.0.hypot(upow.1);
    upow = cx_mul(upow, u);
    let kf = k as f64;
    if n >= k + 2 {
      ratio /= (n as f64 - kf - 1.0) * (kf + 1.0);
    }
  }
  let scale = cx_half_pow(half, -(n as f64));
  (cx_mul(sum, scale), magnitude * scale.0.hypot(scale.1))
}

/// The largest ratio between the magnitude of the terms a machine Bessel
/// series combines and the magnitude of its result that
/// [`bessel_complex_numeric`] accepts: the rounding error then stays near
/// 1e-14 relative. Past it the cancellation is absorbed at extended
/// precision, which is about a hundred times slower.
const MACHINE_SERIES_MAX_LOSS: f64 = 16.0;

/// J, I, Y or K of real order `nu` at a complex argument from the machine
/// power series, with the magnitude of the terms they combine: its ratio to
/// the value's magnitude measures the cancellation.
fn bessel_complex_machine(kind: char, nu: f64, z: Cx) -> (Cx, f64) {
  let sign = if matches!(kind, 'J' | 'Y') { -1.0 } else { 1.0 };
  let is_int = nu == nu.floor();
  let half = (z.0 * 0.5, z.1 * 0.5);
  let ln_half = cx_ln(half);
  let pi = std::f64::consts::PI;
  let scale = |c: Cx, f: f64| (c.0 * f, c.1 * f);
  if is_int {
    let n = nu.abs() as u64;
    let neg_odd = nu < 0.0 && n % 2 == 1;
    let nf = n as f64;
    let (direct, direct_mag) = bessel_series_complex(nf, z, sign);
    let (digamma_sum, digamma_mag) = bessel_digamma_series_complex(n, z, sign);
    let half_n = cx_half_pow(half, nf);
    let digamma_term = cx_mul(half_n, digamma_sum);
    let digamma_mag = digamma_mag * half_n.0.hypot(half_n.1);
    let (finite, finite_mag) = bessel_finite_sum_complex(n, z, -sign);
    let log_mag = direct_mag * ln_half.0.hypot(ln_half.1);
    return match kind {
      'J' | 'I' => {
        // J_{-n} = (-1)^n J_n, I_{-n} = I_n
        let v = if kind == 'J' && neg_odd {
          scale(direct, -1.0)
        } else {
          direct
        };
        (v, direct_mag)
      }
      'Y' => {
        // Y_n = (2/pi) J_n ln(z/2) - (1/pi) finite - (1/pi) digamma_term
        let jl = cx_mul(direct, ln_half);
        let y = (
          (2.0 * jl.0 - finite.0 - digamma_term.0) / pi,
          (2.0 * jl.1 - finite.1 - digamma_term.1) / pi,
        );
        let y = if neg_odd { scale(y, -1.0) } else { y };
        (y, (2.0 * log_mag + finite_mag + digamma_mag) / pi)
      }
      _ => {
        // K_n = (1/2) finite - (-1)^n ln(z/2) I_n + (-1)^n (1/2) digamma_term
        let par = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
        let il = cx_mul(direct, ln_half);
        (
          (
            0.5 * finite.0 - par * il.0 + 0.5 * par * digamma_term.0,
            0.5 * finite.1 - par * il.1 + 0.5 * par * digamma_term.1,
          ),
          0.5 * finite_mag + log_mag + 0.5 * digamma_mag,
        )
      }
    };
  }
  match kind {
    'J' | 'I' => bessel_series_complex(nu, z, sign),
    'Y' => {
      // Y_nu = (J_nu cos(nu pi) - J_{-nu}) / sin(nu pi)
      let (jp, jp_mag) = bessel_series_complex(nu, z, -1.0);
      let (jm, jm_mag) = bessel_series_complex(-nu, z, -1.0);
      let s = (nu * pi).sin();
      let c = (nu * pi).cos();
      (
        ((jp.0 * c - jm.0) / s, (jp.1 * c - jm.1) / s),
        (jp_mag * c.abs() + jm_mag) / s.abs(),
      )
    }
    _ => {
      // K_nu = pi/2 (I_{-nu} - I_nu) / sin(nu pi)
      let (ip, ip_mag) = bessel_series_complex(nu, z, 1.0);
      let (im, im_mag) = bessel_series_complex(-nu, z, 1.0);
      let f = pi / 2.0 / (nu * pi).sin();
      (
        ((im.0 - ip.0) * f, (im.1 - ip.1) * f),
        (ip_mag + im_mag) * f.abs(),
      )
    }
  }
}

/// `(cos νπ, sin νπ)`, exact at the integers and half-integers so the
/// branch-cut values below keep their exact zero parts.
fn cos_sin_pi(nu: f64) -> (f64, f64) {
  let two_nu = 2.0 * nu;
  if two_nu.fract() == 0.0 {
    // ν = m/2: cycle through (1, 0), (0, 1), (-1, 0), (0, -1).
    return match (two_nu.rem_euclid(4.0)) as i64 {
      0 => (1.0, 0.0),
      1 => (0.0, 1.0),
      2 => (-1.0, 0.0),
      _ => (0.0, -1.0),
    };
  }
  let angle = std::f64::consts::PI * nu;
  (angle.cos(), angle.sin())
}

/// J, I, Y or K of real order `nu` at the negative real argument `-x`
/// (`x > 0`), on the principal branch `-x = x e^(iπ)` (DLMF 10.11.1–2,
/// 10.34.1–2):
///   J_ν(-x) = e^(iνπ) J_ν(x),  I_ν(-x) = e^(iνπ) I_ν(x),
///   Y_ν(-x) = e^(-iνπ) Y_ν(x) + 2i cos(νπ) J_ν(x),
///   K_ν(-x) = e^(-iνπ) K_ν(x) - iπ I_ν(x),
/// from the real-argument values.
fn bessel_negative_real(kind: char, nu: f64, x: f64) -> Option<Cx> {
  use crate::functions::math_ast::bessel_bigfloat::{BesselKind, bessel_f64};
  let (c, s) = cos_sin_pi(nu);
  let real = |k: BesselKind| bessel_f64(k, nu, x);
  Some(match kind {
    'J' => {
      let j = real(BesselKind::J)?;
      (c * j, s * j)
    }
    'I' => {
      let i = real(BesselKind::I)?;
      (c * i, s * i)
    }
    'Y' => {
      let y = real(BesselKind::Y)?;
      let j = real(BesselKind::J)?;
      (c * y, -s * y + 2.0 * c * j)
    }
    _ => {
      let k = real(BesselKind::K)?;
      let i = real(BesselKind::I)?;
      (c * k, -s * k - std::f64::consts::PI * i)
    }
  })
}

/// `BesselJ` for `'J'`, and so on.
fn bessel_name(kind: char) -> &'static str {
  match kind {
    'J' => "BesselJ",
    'I' => "BesselI",
    'Y' => "BesselY",
    _ => "BesselK",
  }
}

/// BesselJ/I/Y/K of a complex order: its value for inexact arguments, and
/// its limit at 0. `None` for any other call.
fn bessel_complex_order(
  kind: char,
  n_expr: &Expr,
  z_expr: &Expr,
) -> Option<Expr> {
  let (order, order_im) = try_extract_complex_float(n_expr)?;
  if order_im == 0.0 && !has_inexact_imag_term(n_expr) {
    return None;
  }
  let args = [n_expr.clone(), z_expr.clone()];
  let first_kind = matches!(kind, 'J' | 'I');
  if order_im == 0.0 {
    // `2.5 + 0.*I` is the real order, but for the first kind of a
    // non-integer order wolframscript keeps the zero imaginary part.
    let call =
      call(bessel_name(kind), vec![Expr::Real(order), args[1].clone()]);
    let value = crate::evaluator::evaluate_expr_to_expr(&call).ok()?;
    return Some(match value {
      Expr::Real(v) if first_kind && order.fract() != 0.0 => {
        build_complex_float_expr_keep_real(v, 0.0)
      }
      value => value,
    });
  }
  if try_extract_complex_float(z_expr)? == (0.0, 0.0) {
    // |z^order| neither vanishes nor diverges for an imaginary order.
    return Some(if order == 0.0 {
      id_expr("Indeterminate")
    } else if !first_kind || order < 0.0 {
      id_expr("ComplexInfinity")
    } else if args.iter().any(contains_inexact_real) {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }
  super::complex_special::inexact_special_value(bessel_name(kind), &args)
}

/// Numeric BesselJ/I/Y/K for an inexact complex argument, or a negative real
/// argument where the real-line evaluators have no value (Y, K, and J, I at
/// non-integer order). Returns `None` when the arguments don't qualify.
fn bessel_complex_numeric(
  kind: char,
  n_expr: &Expr,
  z_expr: &Expr,
) -> Option<Expr> {
  if let Some(value) = bessel_complex_order(kind, n_expr, z_expr) {
    return Some(value);
  }
  let nu = expr_to_f64(n_expr)?;
  let (re, im) = try_extract_complex_float(z_expr)?;
  if !(contains_inexact_real(z_expr) || contains_inexact_real(n_expr)) {
    return None;
  }
  if re == 0.0 && im == 0.0 {
    return None;
  }
  let negative_real = im == 0.0 && re < 0.0;
  // `3. + 0.*I` is a complex number with a zero imaginary part, unlike `3.`.
  let complex_arg =
    crate::functions::math_ast::arithmetic::contains_imaginary_unit(z_expr);
  let needs_branch = matches!(kind, 'Y' | 'K') || nu != nu.floor();
  if im == 0.0 && !complex_arg && !(negative_real && needs_branch) {
    return None;
  }
  if im == 0.0 && re > 0.0 {
    // A complex argument on the positive real axis (`3. + 0.*I`) gives the
    // real value; wolframscript keeps the zero imaginary part except for an
    // integer-order Y or K.
    use crate::functions::math_ast::bessel_bigfloat::{BesselKind, bessel_f64};
    let real_kind = match kind {
      'J' => BesselKind::J,
      'I' => BesselKind::I,
      'Y' => BesselKind::Y,
      _ => BesselKind::K,
    };
    let v = bessel_f64(real_kind, nu, re)?;
    return Some(if matches!(kind, 'Y' | 'K') && nu == nu.floor() {
      Expr::Real(v)
    } else {
      build_complex_float_expr_keep_real(v, 0.0)
    });
  }
  // Arbitrary-precision arguments keep their precision.
  if arbitrary_precision_of(&[n_expr, z_expr]).is_some()
    && let Some(value) = super::complex_special::inexact_special_value(
      bessel_name(kind),
      &[n_expr.clone(), z_expr.clone()],
    )
  {
    return Some(value);
  }
  if negative_real && let Some((r, i)) = bessel_negative_real(kind, nu, -re) {
    // An integer-order J or I is real there: `J_2(-3. + 0.*I)` is
    // `0.486… + 0.*I`, keeping the zero imaginary part like wolframscript.
    return Some(if i == 0.0 {
      build_complex_float_expr_keep_real(r, 0.0)
    } else {
      build_complex_float_expr(r, i)
    });
  }
  let ((r, i), magnitude) = bessel_complex_machine(kind, nu, (re, im));
  let size = r.hypot(i);
  if !(size.is_finite() && magnitude <= MACHINE_SERIES_MAX_LOSS * size)
    // The extended-precision evaluation absorbs the series' cancellation
    // (the J series at |z| = 40 adds terms near e^40) and that of the Y/K
    // reflection formulas.
    && let Some(value) = super::complex_special::inexact_special_value(
      bessel_name(kind),
      &[n_expr.clone(), z_expr.clone()],
    )
  {
    return Some(value);
  }
  Some(build_complex_float_expr(r, i))
}

// ─── Machine Coulomb wave functions for general order ─────────────────

fn cw_mul(a: Cx, b: Cx) -> Cx {
  (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn cw_div(a: Cx, b: Cx) -> Cx {
  let d = b.0 * b.0 + b.1 * b.1;
  ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}
fn cw_exp(a: Cx) -> Cx {
  let r = a.0.exp();
  (r * a.1.cos(), r * a.1.sin())
}
fn cw_ln(a: Cx) -> Cx {
  (a.0.hypot(a.1).ln(), a.1.atan2(a.0))
}
fn cw_cos(a: Cx) -> Cx {
  (a.0.cos() * a.1.cosh(), -a.0.sin() * a.1.sinh())
}
fn cw_sin(a: Cx) -> Cx {
  (a.0.sin() * a.1.cosh(), a.0.cos() * a.1.sinh())
}
fn cw_lgamma(a: Cx) -> Cx {
  super::zeta_functions::log_gamma_complex(a.0, a.1)
}

/// The regularized `1F1(a; b; z)/Γ(b)`, also at the poles `b = -m` of `Γ`:
/// `(a)_(m+1) z^(m+1)/(m+1)! 1F1(a + m + 1; m + 2; z)`.
fn hyp1f1_regularized_c(a: Cx, b: f64, z: Cx) -> Cx {
  if b <= 0.0 && b.fract() == 0.0 {
    let m = -b as u32;
    let mut coef = (1.0, 0.0);
    for k in 0..=m {
      coef = cw_mul(
        coef,
        cw_div(
          cw_mul((a.0 + f64::from(k), a.1), z),
          (f64::from(k + 1), 0.0),
        ),
      );
    }
    let shifted = (a.0 + f64::from(m) + 1.0, a.1);
    let h = super::hypergeometric::hypergeometric_1f1_complex(
      shifted,
      (f64::from(m) + 2.0, 0.0),
      z,
    );
    return cw_mul(coef, h);
  }
  let h = super::hypergeometric::hypergeometric_1f1_complex(a, (b, 0.0), z);
  let lg = cw_lgamma((b, 0.0));
  cw_mul(h, cw_exp((-lg.0, -lg.1)))
}

/// `F_l(η, z) = C_l(η) z^(l+1) e^(-i z) 1F1(l + 1 - i η; 2l + 2; 2 i z)`,
/// `C_l(η) = 2^l e^((-π η + lnΓ(1+l+iη) + lnΓ(1+l-iη))/2) / Γ(2l + 2)`
/// (DLMF 33.2.4, 33.2.5), for real `l` and complex `η`, `z`.
fn coulomb_f_c(l: f64, eta: Cx, z: Cx) -> Cx {
  let ieta = (-eta.1, eta.0);
  let lp = cw_lgamma((1.0 + l + ieta.0, ieta.1));
  let lm = cw_lgamma((1.0 + l - ieta.0, -ieta.1));
  let expo = (
    (-std::f64::consts::PI * eta.0 + lp.0 + lm.0) / 2.0 + l * 2f64.ln(),
    (-std::f64::consts::PI * eta.1 + lp.1 + lm.1) / 2.0,
  );
  let zpow = cw_exp(cw_mul((l + 1.0, 0.0), cw_ln(z)));
  let e = cw_exp((z.1, -z.0));
  let h = hyp1f1_regularized_c(
    (l + 1.0 - ieta.0, -ieta.1),
    2.0 * l + 2.0,
    (-2.0 * z.1, 2.0 * z.0),
  );
  cw_mul(cw_mul(cw_exp(expo), zpow), cw_mul(e, h))
}

/// The Coulomb phase `σ_l(η) = (lnΓ(1+l+iη) - lnΓ(1+l-iη)) / 2i`.
fn coulomb_sigma(l: f64, eta: Cx) -> Cx {
  let ieta = (-eta.1, eta.0);
  let lp = cw_lgamma((1.0 + l + ieta.0, ieta.1));
  let lm = cw_lgamma((1.0 + l - ieta.0, -ieta.1));
  let d = (lp.0 - lm.0, lp.1 - lm.1);
  // d / (2i) = (d.1 - i d.0) / 2
  (d.1 / 2.0, -d.0 / 2.0)
}

/// `G_l = (F_l cos χ - F_(-l-1)) / sin χ` with
/// `χ = σ_l - σ_(-l-1) - (l + 1/2) π` (DLMF 33.2.11 continued to complex
/// `η`); `2l` must not be an integer (there the formula is 0/0).
fn coulomb_g_reflection(l: f64, eta: Cx, z: Cx) -> Cx {
  let f = coulomb_f_c(l, eta, z);
  let f2 = coulomb_f_c(-l - 1.0, eta, z);
  let s1 = coulomb_sigma(l, eta);
  let s2 = coulomb_sigma(-l - 1.0, eta);
  let chi = (s1.0 - s2.0 - (l + 0.5) * std::f64::consts::PI, s1.1 - s2.1);
  let num = cw_mul(f, cw_cos(chi));
  cw_div((num.0 - f2.0, num.1 - f2.1), cw_sin(chi))
}

/// `(F, G)` for a real order `l`; `G` only where `2l` is not an integer.
fn coulomb_fg_c(l: f64, eta: Cx, z: Cx) -> (Cx, Option<Cx>) {
  let f = coulomb_f_c(l, eta, z);
  if (2.0 * l).fract() == 0.0 {
    return (f, None);
  }
  (f, Some(coulomb_g_reflection(l, eta, z)))
}
