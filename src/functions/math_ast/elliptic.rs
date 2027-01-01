#[allow(unused_imports)]
use super::*;

/// True if `e` contains an inexact (machine) number. Elliptic functions
/// numericize only when an argument is inexact; exact (integer/rational)
/// arguments stay symbolic, matching wolframscript (`N[...]` makes the
/// arguments inexact first via the NumericFunction path).
pub(super) fn expr_is_inexact(e: &Expr) -> bool {
  match e {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::BinaryOp { left, right, .. } => {
      expr_is_inexact(left) || expr_is_inexact(right)
    }
    Expr::UnaryOp { operand, .. } => expr_is_inexact(operand),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(expr_is_inexact)
    }
    _ => false,
  }
}

/// EllipticK[m] - Complete elliptic integral of the first kind
pub fn elliptic_k_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "EllipticK expects exactly 1 argument".into(),
    ));
  }

  match &args[0] {
    Expr::Integer(0) => {
      // EllipticK[0] = Pi/2
      Ok(div2(id_expr("Pi"), Expr::Integer(2)))
    }
    Expr::Integer(1) => {
      // EllipticK[1] = ComplexInfinity (pole)
      Ok(id_expr("ComplexInfinity"))
    }
    Expr::Real(f) => {
      if *f == 1.0 {
        Ok(id_expr("ComplexInfinity"))
      } else if *f < 1.0 {
        // Compute via arithmetic-geometric mean: K(m) = pi / (2 * AGM(1, sqrt(1 - m)))
        Ok(Expr::Real(elliptic_k(*f)))
      } else {
        let (re, im) = elliptic_k_c64((*f, 0.0));
        Ok(build_complex_float_expr(re, im))
      }
    }
    m if expr_is_inexact(m)
      && let Some(m) = try_extract_complex_float(m) =>
    {
      if m == (1.0, 0.0) {
        return Ok(id_expr("ComplexInfinity"));
      }
      let (re, im) = elliptic_k_c64(m);
      Ok(build_complex_float_expr(re, im))
    }
    _ => Ok(unevaluated("EllipticK", args)),
  }
}

/// Compute complete elliptic integral K(m) using the arithmetic-geometric mean
fn elliptic_k(m: f64) -> f64 {
  let mut a = 1.0;
  let mut b = (1.0 - m).sqrt();
  for _ in 0..100 {
    let a_new = f64::midpoint(a, b);
    let b_new = (a * b).sqrt();
    if (a_new - b_new).abs() < 1e-16 {
      return std::f64::consts::PI / (2.0 * a_new);
    }
    a = a_new;
    b = b_new;
  }
  std::f64::consts::PI / (2.0 * a)
}

/// EllipticNomeQ[m] - Elliptic nome q(m) = exp(-Pi * K(1-m) / K(m))
pub fn elliptic_nome_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "EllipticNomeQ expects exactly 1 argument".into(),
    ));
  }

  match &args[0] {
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    Expr::Integer(1) => Ok(Expr::Integer(1)),
    Expr::Real(f) => {
      if *f == 0.0 {
        Ok(Expr::Real(0.0))
      } else if *f == 1.0 {
        Ok(Expr::Real(1.0))
      } else if *f > 0.0 && *f < 1.0 {
        let k_m = elliptic_k(*f);
        let k_1m = elliptic_k(1.0 - *f);
        let q = (-std::f64::consts::PI * k_1m / k_m).exp();
        Ok(Expr::Real(q))
      } else if *f < 0.0 {
        // For m < 0, use the identity q(m) = -q(m/(m-1)), with
        // m' = m/(m-1) ∈ (0, 1).
        let m_prime = *f / (*f - 1.0);
        let k_m = elliptic_k(m_prime);
        let k_1m = elliptic_k(1.0 - m_prime);
        let q = -(-std::f64::consts::PI * k_1m / k_m).exp();
        Ok(Expr::Real(q))
      } else {
        let (re, im) = elliptic_nome_c64((*f, 0.0));
        Ok(build_complex_float_expr(re, im))
      }
    }
    m if expr_is_inexact(m)
      && let Some(m) = try_extract_complex_float(m) =>
    {
      let (re, im) = elliptic_nome_c64(m);
      Ok(build_complex_float_expr(re, im))
    }
    // Symbolic special case: EllipticNomeQ[1/2] = E^(-Pi) (since K(1/2)=K(1-1/2)=K(1/2))
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&rargs[0], &rargs[1])
        && *n == 1
        && *d == 2
      {
        // q(1/2) = exp(-Pi * K(1/2) / K(1/2)) = exp(-Pi)
        return Ok(pow(const_expr("E"), neg(const_expr("Pi"))));
      }
      Ok(exact_nome(&args[0]))
    }
    Expr::Integer(_) => Ok(exact_nome(&args[0])),
    _ => Ok(unevaluated("EllipticNomeQ", args)),
  }
}

/// `E^(-Pi K(1 - m)/K(m))` for an exact `m`.
fn exact_nome(m: &Expr) -> Expr {
  crate::functions::primitive_rules::form(
    "E^(-((Pi EllipticK[1 - m$])/EllipticK[m$]))",
    &[("m$", m)],
  )
}

/// Numeric inverse of the elliptic nome: the parameter m in [0, 1] with
/// EllipticNomeQ[m] == q. The nome q(m) = exp(-Pi K(1-m)/K(m)) increases
/// monotonically from 0 (m = 0) to 1 (m = 1), so the root is found by bisection.
fn inverse_elliptic_nome_q_numeric(q: f64) -> f64 {
  if q >= 1.0 {
    return 1.0;
  }
  if q == 0.0 {
    return 0.0;
  }
  let (m, mc) = nome_parameter_pair(q.abs());
  // q → -q is τ → τ + 1, where λ becomes λ / (λ - 1).
  if q < 0.0 { -m / mc } else { m }
}

/// `(m, 1 - m)` for a nome `0 < q < 1`, each without cancellation: from
/// the theta series at q itself up to e^(-π), and past it from the
/// modular transform q' = e^(π²/ln q) < e^(-π), where m and 1 - m swap.
fn nome_parameter_pair(q: f64) -> (f64, f64) {
  // (m, 1 - m) = (θ₂⁴, θ₄⁴)/θ₃⁴ with θ₂⁴ = 16 q (Σ_{n≥0} q^(n(n+1)))⁴.
  let series = |q: f64| -> (f64, f64) {
    let (mut s, mut t3, mut t4) = (0.0_f64, 1.0_f64, 1.0_f64);
    let mut n = 0.0_f64;
    loop {
      let ts = q.powf(n * (n + 1.0));
      s += ts;
      if n >= 1.0 {
        let tq = 2.0 * q.powf(n * n);
        t3 += tq;
        t4 += if n % 2.0 == 0.0 { tq } else { -tq };
        if ts <= 1e-18 * s && tq <= 1e-18 {
          break;
        }
      }
      n += 1.0;
    }
    let r = s / t3;
    let r4 = t4 / t3;
    (16.0 * q * (r * r) * (r * r), (r4 * r4) * (r4 * r4))
  };
  if q <= (-std::f64::consts::PI).exp() {
    series(q)
  } else {
    let qp = (std::f64::consts::PI * std::f64::consts::PI / q.ln()).exp();
    let (m, mc) = series(qp);
    (mc, m)
  }
}

/// InverseEllipticNomeQ[q] - inverse elliptic nome: the parameter m with
/// EllipticNomeQ[m] == q. Exact (integer/rational) arguments stay symbolic
/// except the elementary q = 0 -> 0 and q = 1 -> 1; inexact (machine-real)
/// arguments evaluate numerically by bisection.
pub fn inverse_elliptic_nome_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "InverseEllipticNomeQ expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    Expr::Integer(1) => Ok(Expr::Integer(1)),
    // The nome lies in |q| < 1 (q = 1. is the limit m = 1); past it the
    // call stays as it is.
    Expr::Real(f) if *f == 1.0 || f.abs() < 1.0 => {
      Ok(Expr::Real(inverse_elliptic_nome_q_numeric(*f)))
    }
    Expr::Real(_) => Ok(unevaluated("InverseEllipticNomeQ", args)),
    other => {
      if expr_is_inexact(other)
        && let Some(q) = expr_to_f64(other)
      {
        return Ok(Expr::Real(inverse_elliptic_nome_q_numeric(q)));
      }
      Ok(unevaluated("InverseEllipticNomeQ", args))
    }
  }
}

/// EllipticE[m] - Complete elliptic integral of the second kind
pub fn elliptic_e_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "EllipticE expects 1 or 2 arguments".into(),
    ));
  }

  // Two-argument form: EllipticE[phi, m] - incomplete elliptic integral of the second kind
  if args.len() == 2 {
    let phi_expr = &args[0];
    let m_expr = &args[1];

    // EllipticE[0, m] = 0
    if is_expr_zero(phi_expr) {
      if matches!(phi_expr, Expr::Real(_)) || matches!(m_expr, Expr::Real(_)) {
        return Ok(Expr::Real(0.0));
      }
      return Ok(Expr::Integer(0));
    }

    // EllipticE[phi, 0] = phi (the integrand collapses to 1).
    if let Some(result) = elliptic_param_zero_reduces_to_first(phi_expr, m_expr)
    {
      return Ok(result);
    }

    if let Some(result) =
      elliptic_at_quarter_periods("EllipticE", phi_expr, m_expr)
    {
      return result;
    }

    // Numeric evaluation
    let phi_val = expr_to_f64(phi_expr);
    let m_val = expr_to_f64(m_expr);
    let is_numeric_eval = phi_val.is_some()
      && m_val.is_some()
      && (matches!(phi_expr, Expr::Real(_)) || matches!(m_expr, Expr::Real(_)));

    if is_numeric_eval {
      let phi = phi_val.unwrap();
      let m = m_val.unwrap();
      let e = elliptic_e_incomplete(phi, m);
      if !e.is_nan() {
        return Ok(Expr::Real(e));
      }
      let (re, im) = elliptic_e_complex((phi, 0.0), (m, 0.0));
      return Ok(build_complex_float_expr(re, im));
    }

    // Machine-complex amplitude and/or parameter.
    if (expr_is_inexact(phi_expr) || expr_is_inexact(m_expr))
      && let (Some(phi), Some(m)) = (
        try_extract_complex_float(phi_expr),
        try_extract_complex_float(m_expr),
      )
    {
      let (re, im) = elliptic_e_complex(phi, m);
      return Ok(build_complex_float_expr(re, im));
    }

    return Ok(unevaluated("EllipticE", args));
  }

  // One-argument form: EllipticE[m] - complete elliptic integral
  match &args[0] {
    Expr::Integer(0) => {
      // EllipticE[0] = Pi/2
      Ok(div2(id_expr("Pi"), Expr::Integer(2)))
    }
    Expr::Integer(1) => {
      // EllipticE[1] = 1
      Ok(Expr::Integer(1))
    }
    Expr::Real(f) => {
      if *f == 0.0 {
        Ok(Expr::Real(std::f64::consts::FRAC_PI_2))
      } else if *f == 1.0 {
        Ok(Expr::Real(1.0))
      } else if *f < 1.0 {
        Ok(Expr::Real(elliptic_e(*f)))
      } else {
        let (re, im) = elliptic_e_c64((*f, 0.0));
        Ok(build_complex_float_expr(re, im))
      }
    }
    m if expr_is_inexact(m)
      && let Some(m) = try_extract_complex_float(m) =>
    {
      let (re, im) = if m == (1.0, 0.0) {
        (1.0, 0.0)
      } else {
        elliptic_e_c64(m)
      };
      Ok(build_complex_float_expr_keep_real(re, im))
    }
    _ => Ok(unevaluated("EllipticE", args)),
  }
}

/// Compute complete elliptic integral E(m) for any m < 1.
///
/// Uses Carlson's symmetric form E(m) = R_F(0, 1-m, 1) - m/3 R_D(0, 1-m, 1),
/// which stays accurate over the whole range, including m close to 1 where
/// the power series in m converges far too slowly to be usable. Small
/// non-negative m keep the quickly converging power series.
fn elliptic_e(m: f64) -> f64 {
  if (0.0..=0.5).contains(&m) {
    return elliptic_e_series(m);
  }
  let delta = 1.0 - m;
  carlson_rf(0.0, delta, 1.0) - m / 3.0 * carlson_rd(0.0, delta, 1.0)
}

/// Compute complete elliptic integral E(m) via series expansion, used for
/// 0 <= m <= 1/2 where it converges quickly.
/// E(m) = (pi/2) * [1 - sum_{n=1}^inf ((2n-1)!!/(2n)!!)^2 * m^n / (2n-1)]
fn elliptic_e_series(m: f64) -> f64 {
  // E(m) = (pi/2) * Σ_{n=0}^∞ ((2n)!/(2^n n!))^2 * (-m^n)/((2n-1)*4^n)
  // Simpler: E(m) = (pi/2) * [1 - Σ_{n=1}^∞ (1/2 choose n)^2 * m^n / (2n-1)]
  // Using the series: E(m) = pi/2 * Σ t_n where
  // t_0 = 1, t_n = t_{n-1} * ((2n-1)/(2n))^2 * m * (2n-1)/(2n+1-2) ... hmm

  // Better: use the standard power series
  // E(m) = pi/2 * [1 - (1/2)^2 * m/1 - (1*3)^2/(2*4)^2 * m^2/3 - (1*3*5)^2/(2*4*6)^2 * m^3/5 - ...]
  // Term_n = ((2n-1)!!/(2n)!!)^2 * m^n / (2n-1) for n >= 1
  let mut sum = 1.0;
  let mut coeff = 1.0; // ((2n-1)!!/(2n)!!)^2

  for n in 1..500 {
    let nf = n as f64;
    // coeff_n = coeff_{n-1} * ((2n-1)/(2n))^2
    let ratio = (2.0 * nf - 1.0) / (2.0 * nf);
    coeff *= ratio * ratio;
    let term = coeff * m.powi(n) / (2.0 * nf - 1.0);
    sum -= term;
    if term.abs() < 1e-16 * sum.abs() {
      break;
    }
  }

  std::f64::consts::FRAC_PI_2 * sum
}

/// JacobiZeta[phi, m] - Jacobi zeta function
/// Z(phi, m) = E(phi, m) - (E(m)/K(m)) * F(phi, m)
pub fn jacobi_zeta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "JacobiZeta expects exactly 2 arguments".into(),
    ));
  }

  let phi_expr = &args[0];
  let m_expr = &args[1];

  // JacobiZeta[0, m] = 0
  if is_expr_zero(phi_expr) {
    if matches!(phi_expr, Expr::Real(_)) || matches!(m_expr, Expr::Real(_)) {
      return Ok(Expr::Real(0.0));
    }
    return Ok(Expr::Integer(0));
  }

  // JacobiZeta[phi, 0] = 0
  if is_expr_zero(m_expr) {
    if matches!(phi_expr, Expr::Real(_)) || matches!(m_expr, Expr::Real(_)) {
      return Ok(Expr::Real(0.0));
    }
    return Ok(Expr::Integer(0));
  }

  // Numeric evaluation
  let phi_val = expr_to_f64(phi_expr);
  let m_val = expr_to_f64(m_expr);
  let is_numeric_eval = phi_val.is_some()
    && m_val.is_some()
    && (matches!(phi_expr, Expr::Real(_)) || matches!(m_expr, Expr::Real(_)));

  if is_numeric_eval {
    let phi = phi_val.unwrap();
    let m = m_val.unwrap();
    let e_phi_m = elliptic_e_incomplete(phi, m);
    let e_m = elliptic_e(m);
    let k_m = elliptic_k(m);
    let f_phi_m = elliptic_f(phi, m);
    return Ok(Expr::Real(e_phi_m - (e_m / k_m) * f_phi_m));
  }

  Ok(unevaluated("JacobiZeta", args))
}

/// Splits an amplitude into `phi = r + k Pi` with `r` in (-Pi/2, Pi/2], the
/// range where the Carlson forms below hold. F and E grow by twice the
/// complete integral per period.
fn reduce_amplitude(phi: f64) -> (f64, f64) {
  let k = ((phi - std::f64::consts::FRAC_PI_2) / std::f64::consts::PI).ceil();
  (phi - k * std::f64::consts::PI, k)
}

/// `1 - m Sin[r]^2`, with rounding noise around the branch point
/// (`m Sin[r]^2` within a few ulps of 1, e.g. EllipticF[x, Csc[x]^2]) set to 0.
fn elliptic_delta(s: f64, m: f64) -> f64 {
  let ms2 = m * s * s;
  let delta = 1.0 - ms2;
  if delta.abs() <= 8.0 * f64::EPSILON * ms2.abs() {
    0.0
  } else {
    delta
  }
}

/// E(phi, m) = Sin[r] R_F(Cos[r]^2, 1 - m Sin[r]^2, 1)
///   minus m Sin[r]^3 / 3 R_D(Cos[r]^2, 1 - m Sin[r]^2, 1) + 2 k E(m).
/// NaN where the result is complex (1 - m Sin[r]^2 < 0).
pub fn elliptic_e_incomplete(phi: f64, m: f64) -> f64 {
  if phi == 0.0 {
    return 0.0;
  }
  let (r, k) = reduce_amplitude(phi);
  let (s, c) = r.sin_cos();
  let delta = elliptic_delta(s, m);
  if delta < 0.0 || (k != 0.0 && m > 1.0) {
    return f64::NAN;
  }
  let c2 = c * c;
  let e = s * carlson_rf(c2, delta, 1.0)
    - m * s * s * s / 3.0 * carlson_rd(c2, delta, 1.0);
  if k == 0.0 {
    e
  } else {
    e + 2.0 * k * elliptic_e(m)
  }
}

/// EllipticF[phi, m] - Incomplete elliptic integral of the first kind
/// F(phi, m) = integral from 0 to phi of 1/sqrt(1 - m*sin^2(theta)) dtheta
pub fn elliptic_f_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "EllipticF expects exactly 2 arguments".into(),
    ));
  }

  let phi_expr = &args[0];
  let m_expr = &args[1];

  // EllipticF[0, m] = 0 (Real if any argument is Real)
  if is_expr_zero(phi_expr) {
    if matches!(phi_expr, Expr::Real(_)) || matches!(m_expr, Expr::Real(_)) {
      return Ok(Expr::Real(0.0));
    }
    return Ok(Expr::Integer(0));
  }

  // EllipticF[phi, Infinity] = 0: the integrand 1/Sqrt[1 - m Sin[t]^2]
  // vanishes like 1/Sqrt[m].
  if matches!(m_expr, Expr::Identifier(s) if s == "Infinity") {
    return Ok(Expr::Integer(0));
  }

  // EllipticF[phi, 0] = phi (the integrand collapses to 1).
  if let Some(result) = elliptic_param_zero_reduces_to_first(phi_expr, m_expr) {
    return Ok(result);
  }

  if let Some(result) =
    elliptic_at_quarter_periods("EllipticK", phi_expr, m_expr)
  {
    return result;
  }

  // Numeric evaluation
  let phi_val = expr_to_f64(phi_expr);
  let m_val = expr_to_f64(m_expr);
  let is_numeric_eval = phi_val.is_some()
    && m_val.is_some()
    && (matches!(phi_expr, Expr::Real(_)) || matches!(m_expr, Expr::Real(_)));

  if is_numeric_eval {
    let phi = phi_val.unwrap();
    let m = m_val.unwrap();
    let f = elliptic_f(phi, m);
    if !f.is_nan() {
      return Ok(Expr::Real(f));
    }
    let (re, im) = elliptic_f_c64((phi, 0.0), (m, 0.0));
    return Ok(build_complex_float_expr(re, im));
  }

  // Machine-complex amplitude and/or parameter, e.g. the argument produced
  // by `ArcSin` of a complex number.
  if (expr_is_inexact(phi_expr) || expr_is_inexact(m_expr))
    && let (Some(phi), Some(m)) = (
      try_extract_complex_float(phi_expr),
      try_extract_complex_float(m_expr),
    )
  {
    let (re, im) = elliptic_f_c64(phi, m);
    return Ok(build_complex_float_expr(re, im));
  }

  Ok(unevaluated("EllipticF", args))
}

/// The incomplete integral at the amplitude `k Pi/2`: `k` times the complete
/// one, `None` at another or an inexact amplitude.
fn elliptic_at_quarter_periods(
  complete: &str,
  phi: &Expr,
  m: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if expr_is_inexact(phi) || expr_is_inexact(m) {
    return None;
  }
  let quarters = crate::functions::math_ast::times_ast(&[
    phi.clone(),
    Expr::Integer(2),
    pow2(const_expr("Pi"), Expr::Integer(-1)),
  ])
  .ok()?;
  let Expr::Integer(k) = quarters else {
    return None;
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&times2(
    Expr::Integer(k),
    call1(complete, m.clone()),
  )))
}

/// At parameter m == 0, EllipticF[phi, 0] = EllipticE[phi, 0] = phi and
/// JacobiAmplitude[u, 0] = u. Returns the first argument (made Real when any
/// argument is inexact, matching wolframscript), or None when m is not zero.
pub(crate) fn elliptic_param_zero_reduces_to_first(
  first: &Expr,
  m_expr: &Expr,
) -> Option<Expr> {
  if !is_expr_zero(m_expr) {
    return None;
  }
  let inexact =
    matches!(first, Expr::Real(_)) || matches!(m_expr, Expr::Real(_));
  if inexact && let Some(v) = expr_to_f64(first) {
    return Some(Expr::Real(v));
  }
  Some(first.clone())
}

type C64 = (f64, f64);

fn c_mul(a: C64, b: C64) -> C64 {
  (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn c_exp(a: C64) -> C64 {
  let r = a.0.exp();
  (r * a.1.cos(), r * a.1.sin())
}

fn c_ln(a: C64) -> C64 {
  (a.0.hypot(a.1).ln(), a.1.atan2(a.0))
}

fn c_sin(a: C64) -> C64 {
  (a.0.sin() * a.1.cosh(), a.0.cos() * a.1.sinh())
}

fn c_cos(a: C64) -> C64 {
  (a.0.cos() * a.1.cosh(), -a.0.sin() * a.1.sinh())
}

/// K(m) = R_F(0, 1 - m, 1) for complex m.
pub(crate) fn elliptic_k_c64(m: C64) -> C64 {
  carlson_rf_complex((0.0, 0.0), (1.0 - m.0, -m.1), (1.0, 0.0))
}

/// The complete integral `E(m) = R_F(0, 1 - m, 1) - (m/3) R_D(0, 1 - m, 1)`
/// for complex m.
fn elliptic_e_c64(m: C64) -> C64 {
  use crate::functions::math_ast::carlson::carlson_rd_complex;
  let one_minus_m = (1.0 - m.0, -m.1);
  let rf = carlson_rf_complex((0.0, 0.0), one_minus_m, (1.0, 0.0));
  let rd = carlson_rd_complex((0.0, 0.0), one_minus_m, (1.0, 0.0));
  let rd_term = c_mul((m.0 / 3.0, m.1 / 3.0), rd);
  (rf.0 - rd_term.0, rf.1 - rd_term.1)
}

/// The nome `exp(-Pi K(1 - m)/K(m))` for complex m.
fn elliptic_nome_c64(m: C64) -> C64 {
  let k = elliptic_k_c64(m);
  let other = elliptic_k_c64((1.0 - m.0, -m.1));
  let size = k.0 * k.0 + k.1 * k.1;
  let ratio = (
    (other.0 * k.0 + other.1 * k.1) / size,
    (other.1 * k.0 - other.0 * k.1) / size,
  );
  let pi = std::f64::consts::PI;
  let scale = (-pi * ratio.0).exp();
  let phase = -pi * ratio.1;
  (scale * phase.cos(), scale * phase.sin())
}

/// F(phi, m) for complex phi and m:
/// `Sin[r] R_F(Cos[r]^2, 1 - m Sin[r]^2, 1) + 2 k K(m)` with `phi = r + k Pi` and `|Re r| <= Pi/2`, the principal
/// branch WL uses (the quasi-periodic continuation in Re phi).
pub(crate) fn elliptic_f_c64(phi: C64, m: C64) -> C64 {
  if phi.0 == 0.0 && phi.1 == 0.0 {
    return (0.0, 0.0);
  }
  let pi = std::f64::consts::PI;
  let k = if phi.0.abs() > std::f64::consts::FRAC_PI_2 {
    (phi.0 / pi).round()
  } else {
    0.0
  };
  let r = (phi.0 - k * pi, phi.1);
  let s = c_sin(r);
  let c = c_cos(r);
  let s2 = c_mul(s, s);
  let ms2 = c_mul(m, s2);
  let f = c_mul(
    s,
    carlson_rf_complex(c_mul(c, c), (1.0 - ms2.0, -ms2.1), (1.0, 0.0)),
  );
  if k == 0.0 {
    return f;
  }
  let kk = elliptic_k_c64(m);
  (f.0 + 2.0 * k * kk.0, f.1 + 2.0 * k * kk.1)
}

/// E(phi, m) for complex phi and m, in Carlson form on the same principal
/// branch as `elliptic_f_c64`:
/// `Sin[r] R_F(c², Δ, 1) - (m/3) Sin[r]^3 R_D(c², Δ, 1) + 2 k E(m)` with
/// `Δ = 1 - m Sin[r]^2` and `phi = r + k Pi`. (A quadrature along the
/// segment lost six digits at the branch point of the integrand.)
fn elliptic_e_complex(phi: C64, m: C64) -> C64 {
  use crate::functions::math_ast::carlson::carlson_rd_complex;
  if phi.0 == 0.0 && phi.1 == 0.0 {
    return (0.0, 0.0);
  }
  let pi = std::f64::consts::PI;
  let k = if phi.0.abs() > std::f64::consts::FRAC_PI_2 {
    (phi.0 / pi).round()
  } else {
    0.0
  };
  let r = (phi.0 - k * pi, phi.1);
  let s = c_sin(r);
  let c = c_cos(r);
  let s2 = c_mul(s, s);
  let ms2 = c_mul(m, s2);
  let delta = (1.0 - ms2.0, -ms2.1);
  let c2 = c_mul(c, c);
  let rf = carlson_rf_complex(c2, delta, (1.0, 0.0));
  let rd = carlson_rd_complex(c2, delta, (1.0, 0.0));
  let s3 = c_mul(s2, s);
  let m_s3_third = c_mul((m.0 / 3.0, m.1 / 3.0), s3);
  let e = c_mul(s, rf);
  let corr = c_mul(m_s3_third, rd);
  let value = (e.0 - corr.0, e.1 - corr.1);
  if k == 0.0 {
    return value;
  }
  let complete = elliptic_e_c64(m);
  (
    value.0 + 2.0 * k * complete.0,
    value.1 + 2.0 * k * complete.1,
  )
}

/// F(phi, m) = Sin[r] R_F(Cos[r]^2, 1 - m Sin[r]^2, 1) + 2 k K(m).
/// NaN where the result is complex (1 - m Sin[r]^2 < 0).
pub fn elliptic_f(phi: f64, m: f64) -> f64 {
  if phi == 0.0 {
    return 0.0;
  }
  let (r, k) = reduce_amplitude(phi);
  let (s, c) = r.sin_cos();
  let delta = elliptic_delta(s, m);
  if delta < 0.0 || (k != 0.0 && m >= 1.0) {
    return f64::NAN;
  }
  if delta == 0.0 && c == 0.0 {
    return f64::INFINITY;
  }
  let f = s * carlson_rf(c * c, delta, 1.0);
  if k == 0.0 {
    f
  } else {
    f + 2.0 * k * elliptic_k(m)
  }
}

/// EllipticPi[n, m] - Complete elliptic integral of the third kind
/// EllipticPi[n, phi, m] - Incomplete elliptic integral of the third kind
/// Pi(n|m) = integral from 0 to pi/2 of 1/((1-n*sin^2(theta))*sqrt(1-m*sin^2(theta))) dtheta
pub fn elliptic_pi_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "EllipticPi expects 2 or 3 arguments".into(),
    ));
  }

  let inexact = args.iter().any(expr_is_inexact);
  if args.len() == 3 && is_expr_zero(&args[1]) {
    return Ok(if inexact {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }
  // The characteristic 0 drops out: EllipticK[m] or EllipticF[phi, m].
  if is_expr_zero(&args[0]) {
    return if args.len() == 2 {
      elliptic_k_ast(&args[1..])
    } else {
      elliptic_f_ast(&args[1..])
    };
  }
  if let Some(value) = elliptic_pi_special(args) {
    return value;
  }
  // (`N[…, p]` has its own arbitrary-precision code.)
  if inexact
    && !args.iter().any(|a| matches!(a, Expr::BigFloat(..)))
    && let Some(values) = args
      .iter()
      .map(try_extract_complex_float)
      .collect::<Option<Vec<C64>>>()
  {
    let (n, m) = (values[0], values[values.len() - 1]);
    let phi = (args.len() == 3).then(|| values[1]);
    // The complete integral, which an amplitude past Pi/2 contains, diverges
    // for n = 1, for m = 1 and for n = m > 1.
    let one = (1.0, 0.0);
    let beyond = phi.is_none_or(|p| p.0.abs() > std::f64::consts::FRAC_PI_2);
    if beyond && (n == one || m == one || (n == m && n.1 == 0.0 && n.0 > 1.0)) {
      return Ok(Expr::Identifier("ComplexInfinity".into()));
    }
    if n.1 == 0.0
      && m.1 == 0.0
      && phi.is_none_or(|p| p.1 == 0.0)
      && let Some(value) = elliptic_pi_real(n.0, phi.map(|p| p.0), m.0)
    {
      return Ok(Expr::Real(value));
    }
    if let Some((re, im)) = elliptic_pi_c64(n, phi, m) {
      let imaginary_path = phi.is_some_and(|p| p.0 == 0.0 && p.1 != 0.0);
      return Ok(if imaginary_path && n.1 == 0.0 && m.1 == 0.0 {
        build_complex_float_expr_keep_real(0.0, im)
      } else {
        build_complex_float_expr(re, im)
      });
    }
  }

  Ok(unevaluated("EllipticPi", args))
}

/// The integral of the third kind from 0 to `phi`, as
/// `s R_F(c², Δ, 1) + n/3 s³ R_J(c², Δ, 1, 1 - n s²)` with `s = Sin[r]`,
/// `c = Cos[r]`, `Δ = 1 - m s²` and `phi = r + k Pi`, plus `2 k` complete
/// ones. (`phi` is None for the complete integral.) A pole on a real path is
/// passed by Cauchy's principal value; None where the side taken by a
/// complex path is open.
fn elliptic_pi_c64(n: C64, phi: Option<C64>, m: C64) -> Option<C64> {
  let half_pi = std::f64::consts::FRAC_PI_2;
  let pi = std::f64::consts::PI;
  let k = match phi {
    Some(p) if p.0.abs() > half_pi => (p.0 / pi).round(),
    _ => 0.0,
  };
  let r = phi.map(|p| (p.0 - k * pi, p.1));
  let (s, c) = match r {
    Some(r) => (c_sin(r), c_cos(r)),
    None => ((1.0, 0.0), (0.0, 0.0)),
  };
  let s2 = c_mul(s, s);
  let c2 = c_mul(c, c);
  let ms2 = c_mul(m, s2);
  let ns2 = c_mul(n, s2);
  let one = (1.0, 0.0);
  // (Without a negative zero, which the square roots would read as the other
  // side of their branch cut.)
  let delta = (1.0 - ms2.0, 0.0 - ms2.1);
  let p = (1.0 - ns2.0, 0.0 - ns2.1);
  let rf = c_mul(s, carlson_rf_complex(c2, delta, one));
  let rj = c_mul(
    c_mul((n.0 / 3.0, n.1 / 3.0), c_mul(s2, s)),
    carlson_rj_complex(c2, delta, one, p),
  );
  let mut value = (rf.0 + rj.0, rf.1 + rj.1);
  // Half the jump between the two sides of the pole at `Sin[t]² = 1/n`:
  // `Pi I/(2 Sqrt[n - 1] Sqrt[1 - m/n])`.
  let denominator = {
    let over_n = c_mul(m, (n.0, -n.1));
    let norm = n.0 * n.0 + n.1 * n.1;
    c_mul(
      csqrt((n.0 - 1.0, n.1)),
      csqrt((1.0 - over_n.0 / norm, 0.0 - over_n.1 / norm)),
    )
  };
  let half_jump = {
    let norm = denominator.0 * denominator.0 + denominator.1 * denominator.1;
    (
      half_pi * denominator.1 / norm,
      half_pi * denominator.0 / norm,
    )
  };
  let real_path = r.is_none_or(|r| r.1 == 0.0);
  let past_pole = n.1 == 0.0
    && n.0 > 1.0
    && r.is_none_or(|r| r.0.abs() > (1.0 / n.0.sqrt()).asin());
  if past_pole && real_path && m.1 == 0.0 {
    let sign = if s.0 < 0.0 { -1.0 } else { 1.0 };
    value.0 += sign * half_jump.0;
    value.1 += sign * half_jump.1;
  } else if past_pole && r.is_some() {
    return None;
  } else {
    // The estimate on the pole's two sides, or beside a complex pole.
    let shift = if past_pole { 1e-2 } else { 0.0 };
    let above = elliptic_pi_estimate((n.0, n.1 + shift), s, m);
    let below = elliptic_pi_estimate((n.0, n.1 - shift), s, m);
    let off = (
      f64::midpoint(above.0, below.0) - value.0,
      f64::midpoint(above.1, below.1) - value.1,
    );
    let norm = half_jump.0 * half_jump.0 + half_jump.1 * half_jump.1;
    let steps = ((off.0 * half_jump.0 + off.1 * half_jump.1) / norm).round();
    if steps.is_finite() {
      value.0 += steps * half_jump.0;
      value.1 += steps * half_jump.1;
    }
  }
  if k == 0.0 {
    return Some(value);
  }
  let complete = elliptic_pi_c64(n, None, m)?;
  Some((
    value.0 + 2.0 * k * complete.0,
    value.1 + 2.0 * k * complete.1,
  ))
}

/// The same integral summed numerically, to a few digits: enough to tell on
/// which sheet the duplication formula of R_J landed. With `u = s Sin[t]`
/// the square roots stay off their branch cuts.
fn elliptic_pi_estimate(n: C64, s: C64, m: C64) -> C64 {
  let s2 = c_mul(s, s);
  let square_root = |factor: C64, sin2: f64| {
    let v = c_mul(factor, s2);
    csqrt((1.0 - v.0 * sin2, 0.0 - v.1 * sin2))
  };
  let ns2 = c_mul(n, s2);
  let density = |t: f64| {
    let sin2 = t.sin().powi(2);
    let pole = (1.0 - ns2.0 * sin2, 0.0 - ns2.1 * sin2);
    let roots = c_mul(square_root((1.0, 0.0), sin2), square_root(m, sin2));
    let d = c_mul(pole, roots);
    let scale = t.cos() / (d.0 * d.0 + d.1 * d.1);
    (d.0 * scale, -d.1 * scale)
  };
  let pieces = 16;
  let width = std::f64::consts::FRAC_PI_2 / f64::from(pieces);
  let mut sum = (0.0, 0.0);
  for i in 0..pieces {
    let middle = (f64::from(i) + 0.5) * width;
    for (node, weight) in elliptic_gl_nodes_weights() {
      let v = density(middle + node * width / 2.0);
      sum.0 += v.0 * weight * width / 2.0;
      sum.1 += v.1 * weight * width / 2.0;
    }
  }
  c_mul(sum, s)
}

/// The machine value for real arguments where it is real.
fn elliptic_pi_real(n: f64, phi: Option<f64>, m: f64) -> Option<f64> {
  use crate::functions::math_ast::numerical::bigfloat_from_f64;
  let bits = 192;
  let mut cc = astro_float::Consts::new().ok()?;
  let phi = phi.map(|p| bigfloat_from_f64(p, bits));
  let value = elliptic_pi_bigfloat(
    &bigfloat_from_f64(n, bits),
    phi.as_ref(),
    &bigfloat_from_f64(m, bits),
    bits,
    astro_float::RoundingMode::ToEven,
    &mut cc,
  )?;
  crate::functions::math_ast::bigfloat_to_f64_approx(&value)
}

/// A closed form in `x` (the amplitude) and `m` (the parameter), evaluated.
fn elliptic_pi_closed_form(
  template: &str,
  x: &Expr,
  m: &Expr,
) -> Result<Expr, InterpreterError> {
  let form = crate::syntax::string_to_expr(template)?;
  let form = crate::syntax::substitute_variable(&form, "m$Ell", m);
  let form = crate::syntax::substitute_variable(&form, "x$Ell", x);
  crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&form))
}

/// The symbolic special values of `EllipticPi[n, m]` and
/// `EllipticPi[n, x, m]`.
fn elliptic_pi_special(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  const STRIP: &str = "(-Pi/2 < Re[x$Ell] < Pi/2 || (Re[x$Ell] == -Pi/2 \
                       && Im[x$Ell] > 0) || (Re[x$Ell] == Pi/2 && \
                       Im[x$Ell] < 0))";
  let is_one = |e: &Expr| {
    matches!(e, Expr::Integer(1)) || matches!(e, Expr::Real(f) if *f == 1.0)
  };
  let infinity = || Some(Ok(Expr::Identifier("ComplexInfinity".to_string())));
  match args {
    [n, m] => {
      // At n = 1 the integrand is not integrable at Pi/2, whatever m is, and
      // likewise at m = 1.
      if is_one(n) || is_one(m) {
        return infinity();
      }
      if [n, m]
        .iter()
        .any(|e| crate::functions::math_ast::contains_infinity(e))
      {
        return Some(Ok(Expr::Integer(0)));
      }
      if is_expr_zero(m)
        && let Expr::Real(n) = n
      {
        let value = if *n > 1.0 {
          0.0
        } else {
          std::f64::consts::FRAC_PI_2 / (1.0 - n).sqrt()
        };
        return Some(Ok(Expr::Real(value)));
      }
      if matches!(m, Expr::Integer(0)) && !expr_is_inexact(n) {
        return Some(elliptic_pi_closed_form(
          "Piecewise[{{Pi/(2 Sqrt[1 - x$Ell]), -Pi < Arg[1 - x$Ell] < Pi && \
           x$Ell != 1}, {ComplexInfinity, x$Ell == 1}}, 0]",
          n,
          m,
        ));
      }
      None
    }
    [n, x, m] => {
      // Every quarter turn adds a complete integral.
      if !expr_is_inexact(x) {
        let turns = crate::evaluator::evaluate_expr_to_expr(&div2(
          times2(Expr::Integer(2), x.clone()),
          id_expr("Pi"),
        ));
        if let Ok(turns @ Expr::Integer(_)) = turns {
          return Some(crate::evaluator::evaluate_expr_to_expr(&times2(
            turns,
            call("EllipticPi", vec![n.clone(), m.clone()]),
          )));
        }
      }
      // (Numbers go to the numeric code.)
      if args.iter().any(expr_is_inexact)
        && args.iter().all(|a| try_extract_complex_float(a).is_some())
      {
        return None;
      }
      if is_one(n) {
        let log = "(Log[Sec[x$Ell] (1 + Sin[x$Ell])] + \
                   Sec[x$Ell] Tan[x$Ell])/2";
        if matches!(m, Expr::Integer(0 | 1)) {
          let (value, strip) = if is_one(m) {
            (log, STRIP)
          } else {
            (
              "Tan[x$Ell]",
              "(-Pi/2 < Re[x$Ell] < Pi/2 || (Re[x$Ell] == Pi/2 && \
               Im[x$Ell] < 0) || (Re[x$Ell] == -Pi/2 && Im[x$Ell] > 0))",
            )
          };
          return Some(elliptic_pi_closed_form(
            &format!("Piecewise[{{{{{value}, {strip}}}}}, ComplexInfinity]"),
            x,
            m,
          ));
        }
        let value = "EllipticF[x$Ell, m$Ell] + (-EllipticE[x$Ell, m$Ell] + \
                     Sqrt[1 - m$Ell Sin[x$Ell]^2] Tan[x$Ell])/(1 - m$Ell)";
        return Some(elliptic_pi_closed_form(
          &format!(
            "Piecewise[{{{{{value}, -Pi < Arg[1 - m$Ell] < Pi && m$Ell != 1 \
             && {STRIP}}}, {{{log}, m$Ell == 1 && {STRIP}}}, {{{value}, \
             Im[m$Ell] == 0 && Re[m$Ell] > 1 && {STRIP} && \
             Arg[-1 + m$Ell Sin[x$Ell]^2] != 0}}}}, ComplexInfinity]"
          ),
          x,
          m,
        ));
      }
      if !is_expr_zero(m)
        && crate::evaluator::pattern_matching::expr_equal(n, m)
      {
        let value = "(EllipticE[x$Ell, m$Ell] - m$Ell Cos[x$Ell] \
                     Sin[x$Ell]/Sqrt[1 - m$Ell Sin[x$Ell]^2])/(1 - m$Ell)";
        let log = "(Log[Sec[x$Ell] (1 + Sin[x$Ell])] + \
                   Sec[x$Ell] Tan[x$Ell])/2";
        return Some(elliptic_pi_closed_form(
          &format!(
            "Piecewise[{{{{{value}, -Pi < Arg[1 - m$Ell] < Pi && \
             m$Ell != 1}}, {{{log}, m$Ell == 1 && {STRIP}}}, {{{value}, \
             Im[m$Ell] == 0 && Re[m$Ell] > 1 && {STRIP} && \
             Arg[-1 + m$Ell Sin[x$Ell]^2] != 0}}}}, ComplexInfinity]"
          ),
          x,
          m,
        ));
      }
      None
    }
    _ => None,
  }
}

/// EllipticTheta[a, z, q] - Jacobi theta function
/// a = 1,2,3,4 selects which theta function
/// `z` is exactly `k Pi` for a nonzero integer `k` (`Pi`, `-Pi`, `3 Pi`).
fn is_integer_multiple_of_pi(z: &Expr) -> bool {
  let ratio = crate::evaluator::evaluate_expr_to_expr(&div2(
    z.clone(),
    Expr::Identifier("Pi".to_string()),
  ));
  matches!(ratio, Ok(Expr::Integer(_) | Expr::BigInteger(_)))
}

pub fn elliptic_theta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "EllipticTheta expects exactly 3 arguments".into(),
    ));
  }

  let a_val = match &args[0] {
    Expr::Integer(n) if *n >= 1 && *n <= 4 => *n as u32,
    // N[...] can demote the integer index to a machine Real (e.g. 3.); accept
    // an integer-valued Real so the numeric path still fires.
    Expr::Real(f) if f.fract() == 0.0 && *f >= 1.0 && *f <= 4.0 => *f as u32,
    _ => {
      return Ok(unevaluated("EllipticTheta", args));
    }
  };

  let q = &args[2];

  // EllipticTheta[a, z, 0]: theta1=0, theta2=0, theta3=1, theta4=1
  if is_expr_zero(q) {
    return match a_val {
      1 | 2 => Ok(Expr::Integer(0)),
      3 | 4 => Ok(Expr::Integer(1)),
      _ => unreachable!(),
    };
  }

  let z = &args[1];

  // theta1 is odd in z and antiperiodic with period Pi, so
  // theta1(k Pi, q) = 0 for every integer k inside the unit disk |q| < 1,
  // where the series converges. An exact numeric nome is decided there
  // (outside it the call stays); for a symbolic nome wolframscript gives
  // `ConditionalExpression[0, Abs[q] < 1]` at z = 0 and keeps the call
  // at the other multiples of Pi. (A machine nome keeps the numeric path.)
  if a_val == 1 && !expr_is_inexact(q) && is_integer_multiple_of_pi(z) {
    let modulus = crate::functions::math_ast::try_extract_complex_f64(q)
      .map(|(re, im)| re.hypot(im));
    match modulus {
      Some(m) if m < 1.0 => return Ok(Expr::Integer(0)),
      Some(_) => return Ok(unevaluated("EllipticTheta", args)),
      None if is_expr_zero(z) => {
        return Ok(call(
          "ConditionalExpression",
          vec![
            Expr::Integer(0),
            Expr::Comparison {
              operands: vec![call1("Abs", q.clone()), Expr::Integer(1)],
              operators: vec![ComparisonOp::Less],
            },
          ],
        ));
      }
      None => return Ok(unevaluated("EllipticTheta", args)),
    }
  }
  if a_val == 1 && is_expr_zero(z) && !expr_is_inexact(q) {
    return Ok(Expr::Integer(0));
  }

  // Numeric evaluation only when an argument is inexact (a machine number).
  // Exact arguments (integers/rationals) stay symbolic, matching
  // wolframscript; `N[...]` forces numericization via the NumericFunction
  // path (which makes the arguments inexact first).
  if (expr_is_inexact(z) || expr_is_inexact(q))
    && let (Some(z_f), Some(q_f)) = (expr_to_f64(z), expr_to_f64(q))
  {
    return Ok(Expr::Real(elliptic_theta_numeric(a_val, z_f, q_f)));
  }

  // Machine-complex z and/or nome q.
  if (expr_is_inexact(z) || expr_is_inexact(q))
    && let (Some(z_c), Some(q_c)) =
      (try_extract_complex_float(z), try_extract_complex_float(q))
  {
    let (re, im) = elliptic_theta_complex(a_val, z_c, q_c);
    return Ok(build_complex_float_expr(re, im));
  }

  // Unevaluated (symbolic)
  Ok(unevaluated("EllipticTheta", args))
}

/// Jacobi theta function for complex z and nome q (principal branch of
/// q^e = Exp[e Log[q]]).
fn elliptic_theta_complex(a: u32, z: C64, q: C64) -> C64 {
  let lq = c_ln(q);
  let qpow = |e: f64| c_exp((lq.0 * e, lq.1 * e));
  let mut sum = (0.0, 0.0);
  for n in 0..100 {
    let nf = n as f64;
    let term = if a <= 2 {
      let e = (nf + 0.5) * (nf + 0.5);
      let w = 2.0 * nf + 1.0;
      let arg = (w * z.0, w * z.1);
      let trig = if a == 1 { c_sin(arg) } else { c_cos(arg) };
      let t = c_mul(qpow(e), trig);
      if a == 1 && n % 2 == 1 {
        (-t.0, -t.1)
      } else {
        t
      }
    } else {
      if n == 0 {
        continue;
      }
      let w = 2.0 * nf;
      let t = c_mul(qpow(nf * nf), c_cos((w * z.0, w * z.1)));
      if a == 4 && n % 2 == 1 {
        (-t.0, -t.1)
      } else {
        t
      }
    };
    sum.0 += 2.0 * term.0;
    sum.1 += 2.0 * term.1;
    if term.0.hypot(term.1) < 1e-17 {
      break;
    }
  }
  if a >= 3 {
    sum.0 += 1.0;
  }
  sum
}

/// Compute Jacobi theta function numerically via series expansion
fn elliptic_theta_numeric(a: u32, z: f64, q: f64) -> f64 {
  match a {
    1 => {
      // θ₁(z, q) = 2 Σ_{n=0}^∞ (-1)^n q^{(n+1/2)²} sin((2n+1)z)
      let mut sum = 0.0;
      for n in 0..100 {
        let nf = n as f64;
        let exp = (nf + 0.5) * (nf + 0.5);
        let term = q.powf(exp) * ((2.0 * nf + 1.0) * z).sin();
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign * term;
        if term.abs() < 1e-16 {
          break;
        }
      }
      2.0 * sum
    }
    2 => {
      // θ₂(z, q) = 2 Σ_{n=0}^∞ q^{(n+1/2)²} cos((2n+1)z)
      let mut sum = 0.0;
      for n in 0..100 {
        let nf = n as f64;
        let exp = (nf + 0.5) * (nf + 0.5);
        let term = q.powf(exp) * ((2.0 * nf + 1.0) * z).cos();
        sum += term;
        if term.abs() < 1e-16 {
          break;
        }
      }
      2.0 * sum
    }
    3 => {
      // θ₃(z, q) = 1 + 2 Σ_{n=1}^∞ q^{n²} cos(2nz)
      let mut sum = 1.0;
      for n in 1..100 {
        let nf = n as f64;
        let term = q.powf(nf * nf) * (2.0 * nf * z).cos();
        sum += 2.0 * term;
        if term.abs() < 1e-16 {
          break;
        }
      }
      sum
    }
    4 => {
      // θ₄(z, q) = 1 + 2 Σ_{n=1}^∞ (-1)^n q^{n²} cos(2nz)
      let mut sum = 1.0;
      for n in 1..100 {
        let nf = n as f64;
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        let term = q.powf(nf * nf) * (2.0 * nf * z).cos();
        sum += 2.0 * sign * term;
        if term.abs() < 1e-16 {
          break;
        }
      }
      sum
    }
    _ => unreachable!(),
  }
}

/// EllipticThetaPrime[a, z, q] - derivative of Jacobi theta function w.r.t. z
pub fn elliptic_theta_prime_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "EllipticThetaPrime expects exactly 3 arguments".into(),
    ));
  }

  let a_val = match &args[0] {
    Expr::Integer(n) if *n >= 1 && *n <= 4 => *n as u32,
    _ => {
      return Ok(unevaluated("EllipticThetaPrime", args));
    }
  };

  let z = &args[1];
  let q = &args[2];

  if let (Some(z_f), Some(q_f)) = (expr_to_f64(z), expr_to_f64(q)) {
    return Ok(Expr::Real(elliptic_theta_prime_numeric(a_val, z_f, q_f)));
  }
  if (expr_is_inexact(z) || expr_is_inexact(q))
    && let (Some(z_c), Some(q_c)) =
      (try_extract_complex_float(z), try_extract_complex_float(q))
  {
    let (re, im) = elliptic_theta_prime_complex(a_val, z_c, q_c);
    return Ok(
      crate::functions::math_ast::build_complex_float_expr_keep_real(re, im),
    );
  }

  Ok(unevaluated("EllipticThetaPrime", args))
}

/// The derivative of [`elliptic_theta_complex`] in `z`.
fn elliptic_theta_prime_complex(a: u32, z: C64, q: C64) -> C64 {
  let lq = c_ln(q);
  let mut sum = (0.0, 0.0);
  for n in 0..100 {
    let (order, exponent) = if a <= 2 {
      let half = n as f64 + 0.5;
      (2.0 * half, half * half)
    } else {
      let whole = n as f64 + 1.0;
      (2.0 * whole, whole * whole)
    };
    let angle = (order * z.0, order * z.1);
    // (The sign of -Sin, and that of (-1)^n.)
    let (trig, sign) = if a == 1 {
      (c_cos(angle), if n % 2 == 0 { 1.0 } else { -1.0 })
    } else if a == 4 {
      (c_sin(angle), if n % 2 == 0 { 1.0 } else { -1.0 })
    } else {
      (c_sin(angle), -1.0)
    };
    let power = c_exp((lq.0 * exponent, lq.1 * exponent));
    let term = c_mul(power, trig);
    let scale = 2.0 * sign * order;
    sum.0 += scale * term.0;
    sum.1 += scale * term.1;
    if order * term.0.hypot(term.1) < 1e-17 {
      break;
    }
  }
  sum
}

/// Compute derivative of Jacobi theta function numerically via series expansion
fn elliptic_theta_prime_numeric(a: u32, z: f64, q: f64) -> f64 {
  match a {
    1 => {
      // θ₁'(z, q) = 2 Σ_{n=0}^∞ (-1)^n q^{(n+1/2)²} (2n+1) cos((2n+1)z)
      let mut sum = 0.0;
      for n in 0..100 {
        let nf = n as f64;
        let exp = (nf + 0.5) * (nf + 0.5);
        let coeff = 2.0 * nf + 1.0;
        let term = q.powf(exp) * coeff * (coeff * z).cos();
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign * term;
        if term.abs() < 1e-16 {
          break;
        }
      }
      2.0 * sum
    }
    2 => {
      // θ₂'(z, q) = -2 Σ_{n=0}^∞ q^{(n+1/2)²} (2n+1) sin((2n+1)z)
      let mut sum = 0.0;
      for n in 0..100 {
        let nf = n as f64;
        let exp = (nf + 0.5) * (nf + 0.5);
        let coeff = 2.0 * nf + 1.0;
        let term = q.powf(exp) * coeff * (coeff * z).sin();
        sum += term;
        if term.abs() < 1e-16 {
          break;
        }
      }
      -2.0 * sum
    }
    3 => {
      // θ₃'(z, q) = -4 Σ_{n=1}^∞ n q^{n²} sin(2nz)
      let mut sum = 0.0;
      for n in 1..100 {
        let nf = n as f64;
        let term = nf * q.powf(nf * nf) * (2.0 * nf * z).sin();
        sum += term;
        if term.abs() < 1e-16 {
          break;
        }
      }
      -4.0 * sum
    }
    4 => {
      // θ₄'(z, q) = -4 Σ_{n=1}^∞ (-1)^n n q^{n²} sin(2nz)
      let mut sum = 0.0;
      for n in 1..100 {
        let nf = n as f64;
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        let term = nf * q.powf(nf * nf) * (2.0 * nf * z).sin();
        sum += sign * term;
        if term.abs() < 1e-16 {
          break;
        }
      }
      -4.0 * sum
    }
    _ => unreachable!(),
  }
}

/// DedekindEta[τ] - Dedekind eta modular elliptic function η(τ).
///
/// Defined for τ in the upper half-plane (Im(τ) > 0) by
///   η(τ) = e^(πiτ/12) * Product[(1 - e^(2πinτ)), {n, 1, ∞}].
///
/// We also recognize the exact value η(i) = Γ(1/4)/(2*π^(3/4)).
pub fn dedekind_eta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "DedekindEta expects exactly 1 argument".into(),
    ));
  }

  // Exact case: η(I) = Gamma[1/4] / (2 * Pi^(3/4))
  if matches!(&args[0], Expr::Identifier(s) if s == "I") {
    // Construct Gamma[1/4] / (2*Pi^(3/4)) explicitly.
    let gamma_quarter = call1(
      "Gamma",
      call("Rational", vec![Expr::Integer(1), Expr::Integer(4)]),
    );
    let pi_three_quarters = pow(
      id_expr("Pi"),
      call("Rational", vec![Expr::Integer(3), Expr::Integer(4)]),
    );
    let denom = times2(Expr::Integer(2), pi_three_quarters);
    let result = div2(gamma_quarter, denom);
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }

  // Numeric evaluation when τ is a complex number with Im(τ) > 0
  // AND it contains a floating-point component (otherwise stay symbolic
  // — e.g. `2*I` should not auto-evaluate numerically).
  let has_real_part = expr_contains_real(&args[0]);
  if has_real_part
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im > 0.0
  {
    let (eta_re, eta_im) = dedekind_eta_numeric(re, im);
    return Ok(build_complex_float_expr(eta_re, eta_im));
  }

  Ok(unevaluated("DedekindEta", args))
}

fn expr_contains_real(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::BinaryOp { left, right, .. } => {
      expr_contains_real(left) || expr_contains_real(right)
    }
    Expr::UnaryOp { operand, .. } => expr_contains_real(operand),
    Expr::FunctionCall { args, .. } => args.iter().any(expr_contains_real),
    _ => false,
  }
}

/// Compute η(τ) for τ = re + im*i, im > 0.
/// Uses the q-series with q = exp(2πiτ), |q| = exp(-2π*im) < 1.
fn dedekind_eta_numeric(re: f64, im: f64) -> (f64, f64) {
  let pi = std::f64::consts::PI;

  // q = exp(2*pi*i*tau) = exp(-2*pi*im) * exp(2*pi*i*re)
  let q_abs = (-2.0 * pi * im).exp();
  let q_arg = 2.0 * pi * re;
  let (q_re, q_im) = (q_abs * q_arg.cos(), q_abs * q_arg.sin());

  // Prefactor exp(pi*i*tau/12) = exp(-pi*im/12) * exp(pi*i*re/12)
  let pre_abs = (-pi * im / 12.0).exp();
  let pre_arg = pi * re / 12.0;
  let (pre_re, pre_im) = (pre_abs * pre_arg.cos(), pre_abs * pre_arg.sin());

  // Product over n = 1 .. of (1 - q^n).
  // q^n recurrence: q^(n+1) = q^n * q (complex multiplication).
  let mut prod_re = 1.0;
  let mut prod_im = 0.0;
  let mut qn_re = q_re;
  let mut qn_im = q_im;
  for _ in 1..500 {
    // (1 - q^n)
    let factor_re = 1.0 - qn_re;
    let factor_im = -qn_im;
    // prod *= factor
    let new_re = prod_re * factor_re - prod_im * factor_im;
    let new_im = prod_re * factor_im + prod_im * factor_re;
    let delta = (new_re - prod_re).hypot(new_im - prod_im);
    prod_re = new_re;
    prod_im = new_im;
    if delta < 1e-17 * prod_re.hypot(prod_im).max(1e-300) {
      break;
    }
    // q^(n+1) = q^n * q
    let nqn_re = qn_re * q_re - qn_im * q_im;
    let nqn_im = qn_re * q_im + qn_im * q_re;
    qn_re = nqn_re;
    qn_im = nqn_im;
  }

  // result = pre * prod
  let res_re = pre_re * prod_re - pre_im * prod_im;
  let res_im = pre_re * prod_im + pre_im * prod_re;
  (res_re, res_im)
}

// ─── ModularLambda / KleinInvariantJ ───────────────────────────────────

type C = (f64, f64);
fn cmul(a: C, b: C) -> C {
  (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn cdiv(a: C, b: C) -> C {
  let d = b.0 * b.0 + b.1 * b.1;
  ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}
fn cadd(a: C, b: C) -> C {
  (a.0 + b.0, a.1 + b.1)
}
fn csub(a: C, b: C) -> C {
  (a.0 - b.0, a.1 - b.1)
}
fn cscale(a: C, s: f64) -> C {
  (a.0 * s, a.1 * s)
}
fn cpowi(a: C, n: u32) -> C {
  let mut r = (1.0, 0.0);
  for _ in 0..n {
    r = cmul(r, a);
  }
  r
}

/// ModularLambda(τ) = (θ₂(0,q)/θ₃(0,q))^4 with nome q = e^(iπτ), for
/// τ = re + im·i, im > 0. Returned as a complex (re, im).
///     θ₂(0,q) = 2 Σ_{n≥0} q^{(n+1/2)²},  θ₃(0,q) = 1 + 2 Σ_{n≥1} q^{n²}.
/// Since q = r·e^{iφ} with r = e^{-π·im}, φ = π·re, the exponents are real
/// and q^e = r^e·(cos(eφ) + i·sin(eφ)).
fn modular_lambda_numeric(re: f64, im: f64) -> C {
  let pi = std::f64::consts::PI;
  let r = (-pi * im).exp();
  let phi = pi * re;
  let mut t2: C = (0.0, 0.0);
  let mut t3: C = (1.0, 0.0);
  for n in 0..5000u32 {
    let e2 = (n as f64 + 0.5).powi(2);
    let mag2 = r.powf(e2);
    t2 = cadd(t2, (mag2 * (e2 * phi).cos(), mag2 * (e2 * phi).sin()));
    let mut mag3 = 0.0;
    if n >= 1 {
      let e3 = (n as f64).powi(2);
      mag3 = r.powf(e3);
      t3 = cadd(
        t3,
        (2.0 * mag3 * (e3 * phi).cos(), 2.0 * mag3 * (e3 * phi).sin()),
      );
    }
    if mag2 < 1e-18 && (n == 0 || mag3 < 1e-18) {
      break;
    }
  }
  t2 = cscale(t2, 2.0);
  cpowi(cdiv(t2, t3), 4)
}

/// Jacobi theta constants (θ₂, θ₃, θ₄)(0, q) for a nome q = r·e^{iφ}, |q| < 1.
///     θ₂ = 2 Σ_{n≥0} q^{(n+1/2)²},  θ₃ = 1 + 2 Σ_{n≥1} q^{n²},
///     θ₄ = 1 + 2 Σ_{n≥1} (-1)ⁿ q^{n²}.
fn theta_constants(r: f64, phi: f64) -> (C, C, C) {
  let mut t2: C = (0.0, 0.0);
  let mut t3: C = (1.0, 0.0);
  let mut t4: C = (1.0, 0.0);
  for n in 0..5000u32 {
    let e2 = (n as f64 + 0.5).powi(2);
    let mag2 = r.powf(e2);
    t2 = cadd(t2, (mag2 * (e2 * phi).cos(), mag2 * (e2 * phi).sin()));
    let mut mag3 = 0.0;
    if n >= 1 {
      let e3 = (n as f64).powi(2);
      mag3 = r.powf(e3);
      let term = (2.0 * mag3 * (e3 * phi).cos(), 2.0 * mag3 * (e3 * phi).sin());
      t3 = cadd(t3, term);
      let sign = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
      t4 = cadd(t4, cscale(term, sign));
    }
    if mag2 < 1e-18 && (n == 0 || mag3 < 1e-18) {
      break;
    }
  }
  (cscale(t2, 2.0), t3, t4)
}

/// Invariants {g₂, g₃} of the Weierstrass ℘-function for the lattice with
/// half-periods ω₁, ω₂ (complex). Returns None when the half-periods are
/// (numerically) collinear, i.e. their ratio is real. Using τ = ω₂/ω₁ with
/// Im(τ) > 0 (swap the two if not), nome q = e^{iπτ}, and the theta constants:
///     e₁ = c(θ₃⁴+θ₄⁴)/3,  e₂ = c(θ₂⁴−θ₄⁴)/3,  e₃ = −c(θ₂⁴+θ₃⁴)/3,
/// with c = (π/(2ω₁))², then g₂ = 2(e₁²+e₂²+e₃²), g₃ = 4 e₁ e₂ e₃.
pub(crate) fn weierstrass_invariants_numeric(w1: C, w2: C) -> Option<(C, C)> {
  let pi = std::f64::consts::PI;
  let (mut a, mut b) = (w1, w2);
  let mut tau = cdiv(b, a);
  if tau.1 < 0.0 {
    std::mem::swap(&mut a, &mut b);
    tau = cdiv(b, a);
  }
  // Collinear (real ratio) half-periods do not define a lattice.
  if tau.1.abs() <= 1e-12 * tau.0.hypot(tau.1).max(1.0) {
    return None;
  }
  let r = (-pi * tau.1).exp();
  let phi = pi * tau.0;
  let (t2, t3, t4) = theta_constants(r, phi);
  let (t2_4, t3_4, t4_4) = (cpowi(t2, 4), cpowi(t3, 4), cpowi(t4, 4));
  let c = cpowi(cdiv((pi, 0.0), (2.0 * a.0, 2.0 * a.1)), 2);
  let third = 1.0 / 3.0;
  let e1 = cmul(c, cscale(cadd(t3_4, t4_4), third));
  let e2 = cmul(c, cscale(csub(t2_4, t4_4), third));
  let e3 = cmul(c, cscale(cadd(t2_4, t3_4), -third));
  let g2 = cscale(cadd(cadd(cpowi(e1, 2), cpowi(e2, 2)), cpowi(e3, 2)), 2.0);
  let g3 = cscale(cmul(cmul(e1, e2), e3), 4.0);
  Some((g2, g3))
}

/// The two lattices with extra symmetry have closed-form invariants that
/// wolframscript returns even for *exact* half-periods. For the square
/// (lemniscatic) lattice with ω₂/ω₁ = ±I the invariants are
/// {Gamma[1/4]^8 / (256 Pi^2 ω₁^4), 0}; for the hexagonal (equianharmonic)
/// lattice with ω₂/ω₁ a primitive 6th root of unity (exp(±I π/3) or
/// exp(±2 I π/3)) they are {0, Gamma[1/3]^18 / (4096 Pi^6 ω₁^6)}.
///
/// The scale factor ω₁^4 (resp. ω₁^6) is invariant under swapping the two
/// half-periods or multiplying ω₂ by the symmetry root, so it does not matter
/// which period is taken as ω₁. Returns Ok(None) for every other lattice
/// (no exact closed form; wolframscript leaves those unevaluated too).
fn weierstrass_cm_invariants(
  w1e: &Expr,
  w2e: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // Evaluate the (possibly transcendental) half-periods to complex floats via
  // N[…] so ratios like Exp[I π/3] or (1 + I Sqrt[3])/2 are recognized.
  let to_complex = |e: &Expr| -> Option<(f64, f64)> {
    let n = call1("N", e.clone());
    let r = crate::evaluator::evaluate_expr_to_expr(&n).ok()?;
    try_extract_complex_float(&r)
  };
  let (Some(w1), Some(w2)) = (to_complex(w1e), to_complex(w2e)) else {
    return Ok(None);
  };
  // τ = ω₂/ω₁
  let den = w1.0 * w1.0 + w1.1 * w1.1;
  if den <= 0.0 {
    return Ok(None);
  }
  let tau_re = (w2.0 * w1.0 + w2.1 * w1.1) / den;
  let tau_im = (w2.1 * w1.0 - w2.0 * w1.1) / den;
  let tol = 1e-9;
  let close = |a: f64, b: f64| (a - b).abs() < tol;
  // Square lattice: τ = ±I (Re τ = 0, |Im τ| = 1).
  let is_square = close(tau_re, 0.0) && close(tau_im.abs(), 1.0);
  // Hexagonal lattice: |τ| = 1 and |Re τ| = 1/2.
  let is_hex = close(tau_re.hypot(tau_im), 1.0) && close(tau_re.abs(), 0.5);
  if !is_square && !is_hex {
    return Ok(None);
  }
  let pow = |base: Expr, exp: i128| pow2(base, Expr::Integer(exp));
  let gamma = |num: i128, den: i128| {
    call1(
      "Gamma",
      call("Rational", vec![Expr::Integer(num), Expr::Integer(den)]),
    )
  };
  let pi = id_expr("Pi");
  let build = |gamma_arg_den: i128,
               gamma_pow: i128,
               coeff: i128,
               pi_pow: i128,
               w_pow: i128| {
    div2(
      pow(gamma(1, gamma_arg_den), gamma_pow),
      times(vec![
        Expr::Integer(coeff),
        pow(pi.clone(), pi_pow),
        pow(w1e.clone(), w_pow),
      ]),
    )
  };
  let (g2, g3) = if is_square {
    // Gamma[1/4]^8 / (256 Pi^2 ω₁^4)
    (build(4, 8, 256, 2, 4), Expr::Integer(0))
  } else {
    // Gamma[1/3]^18 / (4096 Pi^6 ω₁^6)
    (Expr::Integer(0), build(3, 18, 4096, 6, 6))
  };
  let g2 = crate::evaluator::evaluate_expr_to_expr(&g2)?;
  let g3 = crate::evaluator::evaluate_expr_to_expr(&g3)?;
  Ok(Some(Expr::List(vec![g2, g3].into())))
}

/// WeierstrassInvariants[{ω₁, ω₂}] — the invariants {g₂, g₃} of the lattice
/// generated by the half-periods ω₁, ω₂. Numeric when a half-period is inexact;
/// exact half-periods stay symbolic except for the two CM lattices (square and
/// hexagonal), which have the closed forms wolframscript returns.
pub fn weierstrass_invariants_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "WeierstrassInvariants expects exactly 1 argument".into(),
    ));
  }
  let unevaluated = || Ok(unevaluated("WeierstrassInvariants", args));
  let periods = match &args[0] {
    Expr::List(items) if items.len() == 2 => items,
    _ => return unevaluated(),
  };
  if !expr_contains_real(&periods[0]) && !expr_contains_real(&periods[1]) {
    // Exact half-periods: only the square and hexagonal CM lattices have a
    // closed form; every other exact lattice stays symbolic.
    if let Some(cm) = weierstrass_cm_invariants(&periods[0], &periods[1])? {
      return Ok(cm);
    }
    return unevaluated();
  }
  let (Some(w1), Some(w2)) = (
    try_extract_complex_float(&periods[0]),
    try_extract_complex_float(&periods[1]),
  ) else {
    return unevaluated();
  };
  match weierstrass_invariants_numeric(w1, w2) {
    Some((g2, g3)) => Ok(Expr::List(
      vec![
        build_complex_float_expr_keep_real(g2.0, g2.1),
        build_complex_float_expr_keep_real(g3.0, g3.1),
      ]
      .into(),
    )),
    None => unevaluated(),
  }
}

/// WeierstrassHalfPeriods[{g₂, g₃}] — the fundamental half-periods {ω₁, ω₂} of
/// the lattice with the given invariants. Handled for the real, positive-
/// discriminant regime (g₂³ − 27 g₃² > 0), where the ℘ cubic 4t³ − g₂t − g₃
/// has three real roots e₁ > e₂ > e₃ and the lattice is rectangular:
///     ω₁ = K(m)/√(e₁−e₃),  ω₂ = i·K(1−m)/√(e₁−e₃),  m = (e₂−e₃)/(e₁−e₃).
/// Numeric only when an argument is inexact (matching wolframscript). The
/// rhombic case (negative discriminant) and complex invariants stay symbolic.
pub fn weierstrass_half_periods_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "WeierstrassHalfPeriods expects exactly 1 argument".into(),
    ));
  }
  let unevaluated = || Ok(unevaluated("WeierstrassHalfPeriods", args));
  let items = match &args[0] {
    Expr::List(items) if items.len() == 2 => items,
    _ => return unevaluated(),
  };
  if !expr_contains_real(&items[0]) && !expr_contains_real(&items[1]) {
    return unevaluated();
  }
  // Real invariants only; a complex g₂/g₃ falls back to symbolic.
  let (g2, g3) = match (
    try_extract_complex_float(&items[0]),
    try_extract_complex_float(&items[1]),
  ) {
    (Some((a, ai)), Some((b, bi))) if ai == 0.0 && bi == 0.0 => (a, b),
    _ => return unevaluated(),
  };
  // Positive discriminant ⇒ three real roots ⇒ rectangular lattice (this also
  // forces g₂ > 0, so the depressed cubic is in the casus irreducibilis).
  let disc = g2 * g2 * g2 - 27.0 * g3 * g3;
  if disc <= 0.0 || g2 <= 0.0 {
    return unevaluated();
  }
  // Roots of 4t³ − g₂t − g₃ = 0 via the trigonometric method for t³ + pt + q.
  let p = -g2 / 4.0;
  let q = -g3 / 4.0;
  let pi = std::f64::consts::PI;
  let amp = 2.0 * (-p / 3.0).sqrt();
  let phi = ((3.0 * q) / (2.0 * p) * (-3.0 / p).sqrt())
    .clamp(-1.0, 1.0)
    .acos();
  let mut e: Vec<f64> = (0..3)
    .map(|k| amp * (phi / 3.0 - 2.0 * pi * (k as f64) / 3.0).cos())
    .collect();
  e.sort_by(|a, b| b.partial_cmp(a).unwrap());
  let (e1, e2, e3) = (e[0], e[1], e[2]);
  let d = e1 - e3;
  let m = (e2 - e3) / d;
  let sq = d.sqrt();
  let omega1 = elliptic_k(m) / sq;
  let omega2_im = elliptic_k(1.0 - m) / sq;
  Ok(Expr::List(
    vec![
      Expr::Real(omega1),
      build_complex_float_expr_keep_real(0.0, omega2_im),
    ]
    .into(),
  ))
}

/// ModularLambda[τ] — the elliptic modular lambda function.
pub fn modular_lambda_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ModularLambda expects exactly 1 argument".into(),
    ));
  }
  let unevaluated = || Ok(unevaluated("ModularLambda", args));
  // Exact value at the lemniscatic point: λ(i) = 1/2.
  if matches!(&args[0], Expr::Identifier(s) if s == "I") {
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Rational",
      vec![Expr::Integer(1), Expr::Integer(2)],
    ));
  }
  // Numeric (machine-precision) argument in the upper half-plane.
  if expr_contains_real(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im > 0.0
  {
    let (lr, li) = modular_lambda_numeric(re, im);
    return Ok(build_complex_float_expr(lr, li));
  }
  unevaluated()
}

/// KleinInvariantJ[τ] — the normalized modular invariant J(τ) = j(τ)/1728.
/// In terms of λ = ModularLambda(τ):
///     J = (4/27)·(1 - λ + λ²)³ / (λ²·(1 - λ)²).
pub fn klein_invariant_j_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "KleinInvariantJ expects exactly 1 argument".into(),
    ));
  }
  let unevaluated = || Ok(unevaluated("KleinInvariantJ", args));
  // J is periodic with period 1: an exact integer term drops out, whether
  // it is the real part of a complex number or a summand of a symbolic sum.
  if !crate::syntax::contains_inexact(&args[0])
    && !matches!(&args[0], Expr::Integer(_) | Expr::BigInteger(_))
  {
    let integer_term = match &args[0] {
      Expr::FunctionCall { name, args: terms } if name == "Plus" => terms
        .iter()
        .find(|t| matches!(t, Expr::Integer(n) if *n != 0))
        .cloned(),
      _ => None,
    }
    .or_else(|| {
      match crate::evaluator::evaluate_function_call_ast(
        "Re",
        std::slice::from_ref(&args[0]),
      ) {
        Ok(Expr::Integer(n)) if n != 0 => Some(Expr::Integer(n)),
        _ => None,
      }
    });
    if let Some(n) = integer_term {
      let shifted = crate::evaluator::evaluate_function_call_ast(
        "Subtract",
        &[args[0].clone(), n],
      )?;
      return crate::evaluator::evaluate_function_call_ast(
        "KleinInvariantJ",
        &[shifted],
      );
    }
  }
  // Exact value at the lemniscatic point: J(i) = 1.
  if matches!(&args[0], Expr::Identifier(s) if s == "I") {
    return Ok(Expr::Integer(1));
  }
  if expr_contains_real(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im > 0.0
  {
    let lam = modular_lambda_numeric(re, im);
    let one = (1.0, 0.0);
    // 1 - λ + λ²
    let num_base = cadd(csub(one, lam), cpowi(lam, 2));
    let num = cscale(cpowi(num_base, 3), 4.0 / 27.0);
    // λ²·(1 - λ)²
    let den = cmul(cpowi(lam, 2), cpowi(csub(one, lam), 2));
    let (jr, ji) = cdiv(num, den);
    // wolframscript reports the j-invariant as a complex machine number even on
    // the imaginary axis (e.g. `166.375 + 0.*I`), so keep the imaginary part.
    return Ok(build_complex_float_expr_keep_real(jr, ji));
  }
  unevaluated()
}

// ─── EllipticExp ───────────────────────────────────────────────────────
//
// EllipticExp[u, {a, b}] is the inverse of EllipticLog on the elliptic
// curve y² = x³ + a x² + b x. For real u and real positive-discriminant
// parameters, return {x, y} numerically.
//
// Derivation. Writing the integrand on [x, ∞] and substituting w = 1/√t:
//     F(x) := ∫_x^∞ dt / (2·√(t³ + a t² + b t))
//           = ∫_0^{1/√x} dw / √(1 + a w² + b w⁴)   (=: G(τ), τ = 1/√x)
// G is monotone, well-defined for all τ ≥ 0, and G(0) = 0. We invert it
// with Newton's method (G′(τ) = 1/√(1 + a τ² + b τ⁴)) and recover
// x = 1/τ², y = ±√(x³ + a x² + b x). EllipticLog has the sign convention
// `u < 0 ⇒ y > 0`, so `y = -sign(u)·|y|`.

pub fn elliptic_exp_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("EllipticExp", args));
  }
  // The curve's coefficients are a pair: a number or a list of another
  // length is ellnp.
  if matches!(&args[1], Expr::List(items) if items.len() != 2)
    || crate::functions::predicate_ast::is_numeric_q(&args[1])
  {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "EllipticExp::ellnp: The argument ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&args[1]),
      crate::syntax::MessagePiece::Text(
        " is not an ordered pair; a list of length 2 is expected.".to_string(),
      ),
    ]));
    return Ok(unevaluated("EllipticExp", args));
  }
  let Some(u) = expr_to_real_f64(&args[0]) else {
    return Ok(unevaluated("EllipticExp", args));
  };
  let (a, b) = match &args[1] {
    Expr::List(items) if items.len() == 2 => {
      match (expr_to_real_f64(&items[0]), expr_to_real_f64(&items[1])) {
        (Some(a), Some(b)) => (a, b),
        _ => {
          return Ok(unevaluated("EllipticExp", args));
        }
      }
    }
    _ => {
      return Ok(unevaluated("EllipticExp", args));
    }
  };
  if u == 0.0 {
    return Ok(Expr::List(
      vec![id_expr("ComplexInfinity"), id_expr("ComplexInfinity")].into(),
    ));
  }
  // Only numericize when an argument is inexact; exact arguments stay symbolic.
  if !(expr_is_inexact(&args[0]) || expr_is_inexact(&args[1])) {
    return Ok(unevaluated("EllipticExp", args));
  }
  match elliptic_exp_real(u, a, b) {
    Some((x, y)) => Ok(Expr::List(vec![Expr::Real(x), Expr::Real(y)].into())),
    None => Ok(unevaluated("EllipticExp", args)),
  }
}

fn expr_to_real_f64(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(r) => Some(*r),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      let n = expr_to_real_f64(&args[0])?;
      let d = expr_to_real_f64(&args[1])?;
      Some(n / d)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut prod = 1.0;
      for a in args {
        prod *= expr_to_real_f64(a)?;
      }
      Some(prod)
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut sum = 0.0;
      for a in args {
        sum += expr_to_real_f64(a)?;
      }
      Some(sum)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      let base = expr_to_real_f64(&args[0])?;
      let exp = expr_to_real_f64(&args[1])?;
      Some(base.powf(exp))
    }
    _ => None,
  }
}

/// Compute EllipticExp[u, {a, b}] for real u, a, b. Returns None if the
/// inversion fails (e.g. u out of the real range of EllipticLog).
fn elliptic_exp_real(u: f64, a: f64, b: f64) -> Option<(f64, f64)> {
  let target = u.abs();
  // Newton's method to find τ such that G(τ) = target.
  // For small target, G(τ) ≈ τ, so τ ≈ target is a good initial guess.
  let mut tau = target;
  for _ in 0..200 {
    let val = elliptic_g(tau, a, b);
    let deriv = 1.0 / (1.0 + a * tau * tau + b * tau.powi(4)).sqrt();
    let step = (target - val) / deriv;
    let mut new_tau = tau + step;
    if !new_tau.is_finite() || new_tau <= 0.0 {
      new_tau = tau * 0.5;
    }
    if (new_tau - tau).abs() < 1e-15 * (1.0 + tau.abs()) {
      tau = new_tau;
      break;
    }
    tau = new_tau;
  }
  if !tau.is_finite() || tau <= 0.0 {
    return None;
  }
  let x = 1.0 / (tau * tau);
  let radicand = x * x * x + a * x * x + b * x;
  if radicand < 0.0 {
    return None;
  }
  let y_abs = radicand.sqrt();
  let y = if u > 0.0 { -y_abs } else { y_abs };
  Some((x, y))
}

/// G(τ) = ∫_0^τ dw / √(1 + a w² + b w⁴), via 64-point Gauss-Legendre
/// quadrature on [0, τ]. The integrand is smooth (no singularities), so
/// the rule converges to near machine precision for τ of moderate size.
fn elliptic_g(tau: f64, a: f64, b: f64) -> f64 {
  if tau <= 0.0 {
    return 0.0;
  }
  let nodes = elliptic_gl_nodes_weights();
  let half = tau * 0.5;
  let mut sum = 0.0;
  for (t, w) in nodes {
    let wval = half * (t + 1.0);
    let f = 1.0 / (1.0 + a * wval * wval + b * wval.powi(4)).sqrt();
    sum += w * f;
  }
  half * sum
}

// Cache of Gauss-Legendre 64-point nodes/weights on [-1, 1]. Computed
// once per process using the same Newton iteration as elsewhere in
// math_ast/misc_special.rs but kept local so this module does not
// depend on misc_special's internals.
fn elliptic_gl_nodes_weights() -> &'static [(f64, f64)] {
  use std::sync::OnceLock;
  static NODES: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
  NODES.get_or_init(compute_gl64)
}

fn compute_gl64() -> Vec<(f64, f64)> {
  let n = 64;
  let mut out = Vec::with_capacity(n);
  for i in 0..n {
    let mut x =
      -(std::f64::consts::PI * (4 * i + 3) as f64 / (4 * n + 2) as f64).cos();
    for _ in 0..100 {
      let (p, dp) = legendre_p_and_deriv(n, x);
      let dx = -p / dp;
      x += dx;
      if dx.abs() < 1e-16 {
        break;
      }
    }
    let (_, dp) = legendre_p_and_deriv(n, x);
    let w = 2.0 / ((1.0 - x * x) * dp * dp);
    out.push((x, w));
  }
  out
}

fn legendre_p_and_deriv(n: usize, x: f64) -> (f64, f64) {
  let mut p0 = 1.0;
  let mut p1 = x;
  for k in 1..n {
    let pk = ((2 * k + 1) as f64 * x * p1 - k as f64 * p0) / ((k + 1) as f64);
    p0 = p1;
    p1 = pk;
  }
  let dp = (n as f64) * (x * p1 - p0) / (x * x - 1.0);
  (p1, dp)
}

/// Jacobi theta series θ1..θ4 at (v, q), plus θ1'(0, q).
fn jacobi_theta1(v: f64, q: f64) -> f64 {
  let mut sum = 0.0;
  for n in 0..40 {
    let e = (n as f64) + 0.5;
    let term = q.powf(e * e) * ((2 * n + 1) as f64 * v).sin();
    sum += if n % 2 == 0 { term } else { -term };
  }
  2.0 * sum
}

fn jacobi_theta2(v: f64, q: f64) -> f64 {
  let mut sum = 0.0;
  for n in 0..40 {
    let e = (n as f64) + 0.5;
    sum += q.powf(e * e) * ((2 * n + 1) as f64 * v).cos();
  }
  2.0 * sum
}

fn jacobi_theta3(v: f64, q: f64) -> f64 {
  let mut sum = 0.0;
  for n in 1..40 {
    sum += q.powf((n * n) as f64) * (2.0 * n as f64 * v).cos();
  }
  1.0 + 2.0 * sum
}

fn jacobi_theta4(v: f64, q: f64) -> f64 {
  let mut sum = 0.0;
  for n in 1..40 {
    let term = q.powf((n * n) as f64) * (2.0 * n as f64 * v).cos();
    sum += if n % 2 == 0 { term } else { -term };
  }
  1.0 + 2.0 * sum
}

fn jacobi_theta1_prime0(q: f64) -> f64 {
  let mut sum = 0.0;
  for n in 0..40 {
    let e = (n as f64) + 0.5;
    let term = (2 * n + 1) as f64 * q.powf(e * e);
    sum += if n % 2 == 0 { term } else { -term };
  }
  2.0 * sum
}

/// Numeric Neville theta θs/θc/θd/θn at real z, m ∈ [0, 1].
fn neville_theta_numeric(kind: char, z: f64, m: f64) -> Option<f64> {
  if !(0.0..=1.0).contains(&m) || !z.is_finite() {
    return None;
  }
  if m == 0.0 {
    return Some(match kind {
      's' => z.sin(),
      'c' => z.cos(),
      _ => 1.0,
    });
  }
  if m == 1.0 {
    return Some(match kind {
      's' => z.sinh(),
      'n' => z.cosh(),
      _ => 1.0,
    });
  }
  let k = elliptic_k(m);
  let kp = elliptic_k(1.0 - m);
  let q = (-std::f64::consts::PI * kp / k).exp();
  let v = std::f64::consts::PI * z / (2.0 * k);
  Some(match kind {
    's' => {
      2.0 * k * jacobi_theta1(v, q)
        / (std::f64::consts::PI * jacobi_theta1_prime0(q))
    }
    'c' => jacobi_theta2(v, q) / jacobi_theta2(0.0, q),
    'd' => jacobi_theta3(v, q) / jacobi_theta3(0.0, q),
    _ => jacobi_theta4(v, q) / jacobi_theta4(0.0, q),
  })
}

/// Neville theta for complex z, or a parameter outside [0, 1].
fn neville_theta_complex(kind: char, z: C64, m: f64) -> Option<C64> {
  let pi = std::f64::consts::PI;
  let k = elliptic_k_c64((m, 0.0));
  // (Beyond 1 the quarter period below the cut is the one in use.)
  let k = if m > 1.0 { (k.0, -k.1.abs()) } else { k };
  let other = elliptic_k_c64((1.0 - m, 0.0));
  let other = if m < 0.0 {
    (other.0, -other.1.abs())
  } else {
    other
  };
  let quotient = |a: C64, b: C64| -> C64 {
    let size = b.0 * b.0 + b.1 * b.1;
    (
      (a.0 * b.0 + a.1 * b.1) / size,
      (a.1 * b.0 - a.0 * b.1) / size,
    )
  };
  let exponential =
    |a: C64| -> C64 { (a.0.exp() * a.1.cos(), a.0.exp() * a.1.sin()) };
  let ratio = quotient(other, k);
  let log_nome = (-pi * ratio.0, -pi * ratio.1);
  if log_nome.0 >= 0.0 {
    return None;
  }
  let v = quotient((pi * z.0 / 2.0, pi * z.1 / 2.0), k);
  // The powers of the nome in front of the waves, relative to the first.
  let sum = |first: i32, shift: f64, term: &dyn Fn(i32) -> C64| -> C64 {
    let mut total = (0.0, 0.0);
    for n in first..40 {
      let e = f64::from(n) + shift;
      let e = e * e - shift * shift;
      let weight = exponential((log_nome.0 * e, log_nome.1 * e));
      let part = c_mul(weight, term(n));
      total = (total.0 + part.0, total.1 + part.1);
    }
    total
  };
  let sign = |n: i32| if n % 2 == 0 { 1.0 } else { -1.0 };
  let scaled = |a: C64, s: f64| (a.0 * s, a.1 * s);
  let result = match kind {
    's' => {
      let above = sum(0, 0.5, &|n| {
        scaled(c_sin(scaled(v, f64::from(2 * n + 1))), sign(n))
      });
      let below = sum(0, 0.5, &|n| (f64::from(2 * n + 1) * sign(n), 0.0));
      c_mul(scaled(k, 2.0 / pi), quotient(above, below))
    }
    'c' => quotient(
      sum(0, 0.5, &|n| c_cos(scaled(v, f64::from(2 * n + 1)))),
      sum(0, 0.5, &|_| (1.0, 0.0)),
    ),
    _ => {
      let series = |v: C64| {
        let waves = sum(1, 0.0, &|n| {
          let s = if kind == 'd' { 2.0 } else { 2.0 * sign(n) };
          scaled(c_cos(scaled(v, f64::from(2 * n))), s)
        });
        (1.0 + waves.0, waves.1)
      };
      quotient(series(v), series((0.0, 0.0)))
    }
  };
  (result.0.is_finite() && result.1.is_finite()).then_some(result)
}

/// NevilleThetaS/C/D/N[z, m]: exact special values at z == 0, m == 0,
/// m == 1; odd/even parity extraction on literal negative arguments;
/// machine evaluation for real z and m in [0, 1]; everything else stays
/// unevaluated (matching wolframscript, which keeps exact arguments
/// symbolic).
pub fn neville_theta_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let kind = name.as_bytes()[12].to_ascii_lowercase() as char;
  let unevaluated = || Ok(unevaluated(name, args));
  if args.len() != 2 {
    let word = if args.len() == 1 {
      "argument"
    } else {
      "arguments"
    };
    crate::emit_message(&format!(
      "{}::argr: {} called with {} {}; 2 arguments are expected.",
      name,
      name,
      args.len(),
      word
    ));
    return unevaluated();
  }
  let (z, m) = (&args[0], &args[1]);
  let trig = |head: &str, arg: Expr| {
    crate::evaluator::evaluate_expr_to_expr(&call1(head, arg))
  };
  // z == 0: {s, c, d, n} → {0, 1, 1, 1}.
  if matches!(z, Expr::Integer(0)) {
    return Ok(Expr::Integer(i128::from(kind != 's')));
  }
  // m == 0: {Sin[z], Cos[z], 1, 1}; m == 1: {Sinh[z], 1, 1, Cosh[z]}.
  if matches!(m, Expr::Integer(0)) {
    return match kind {
      's' => trig("Sin", z.clone()),
      'c' => trig("Cos", z.clone()),
      _ => Ok(Expr::Integer(1)),
    };
  }
  if matches!(m, Expr::Integer(1)) {
    return match kind {
      's' => trig("Sinh", z.clone()),
      'n' => trig("Cosh", z.clone()),
      _ => Ok(Expr::Integer(1)),
    };
  }
  // Parity: θs is odd, the others even.
  let negated = match z {
    Expr::FunctionCall { name: tn, args: ta }
      if tn == "Times"
        && ta.len() == 2
        && matches!(&ta[0], Expr::Integer(-1)) =>
    {
      Some(ta[1].clone())
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some((**operand).clone()),
    _ => None,
  };
  if let Some(pos) = negated {
    let inner = call(name, vec![pos, m.clone()]);
    let flipped = crate::evaluator::evaluate_expr_to_expr(&inner)?;
    return if kind == 's' {
      crate::evaluator::evaluate_expr_to_expr(&neg(flipped))
    } else {
      Ok(flipped)
    };
  }
  // Machine evaluation only when a Real is present (exact numeric
  // arguments stay symbolic in wolframscript).
  let has_real = matches!(z, Expr::Real(_)) || matches!(m, Expr::Real(_));
  if has_real
    && let (Some(zv), Some(mv)) = (try_eval_to_f64(z), try_eval_to_f64(m))
    && let Some(v) = neville_theta_numeric(kind, zv, mv)
  {
    return Ok(Expr::Real(v));
  }
  if (crate::syntax::contains_inexact(z) || crate::syntax::contains_inexact(m))
    && let Some(zv) = try_extract_complex_float(z)
    && let Some(mv) = try_eval_to_f64(m)
    && let Some((re, im)) = neville_theta_complex(kind, zv, mv)
  {
    // (Real arguments below 1 give real values.)
    return Ok(if zv.1 == 0.0 && mv <= 1.0 {
      Expr::Real(re)
    } else {
      crate::functions::math_ast::machine_complex_expr(re, im)
    });
  }
  unevaluated()
}
