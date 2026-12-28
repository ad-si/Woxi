#[allow(unused_imports)]
use super::*;
use num_traits::{Signed, ToPrimitive, Zero};

/// Helper - constants are kept symbolic, no direct f64 conversion in expr_to_num.
pub fn constant_to_f64(_name: &str) -> Option<f64> {
  None
}

pub fn expr_to_num(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::Constant(name) => constant_to_f64(name),
    Expr::Identifier(name) => constant_to_f64(name),
    // Handle Rational[numer, denom]
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Some(numer), Some(denom)) =
        (expr_to_num(&args[0]), expr_to_num(&args[1]))
        && denom != 0.0
      {
        return Some(numer / denom);
      }
      None
    }
    _ => None,
  }
}

/// Machine-real `x^n` for an exact `Integer` exponent `n`, reproducing the
/// multiplication chains wolframscript uses so results agree to the last ULP
/// (libm `pow` rounds differently, e.g. `7.488095238095239^-2`).
///
/// Empirically reverse-engineered from wolframscript by matching the exact
/// f64 products over thousands of random bases and exponents:
/// - exponents 2..=15 use a fixed chain table,
/// - larger exponents peel a base-4 digit while the remaining exponent has
///   an odd bit length and a binary digit while it has an even bit length
///   (squaring the half-power when the digit is 0),
/// - negative exponents are the reciprocal of the positive power.
///
/// A positive machine real to the half-integer power `p/2` (`p` odd), as
/// wolframscript computes it: x^(n + 1/2) is x^n Sqrt[x] and x^-(n + 1/2)
/// is (1/x^n)(1/Sqrt[x]) — `3.^(-1/2)` is 0.5773502691896258, one ULP off
/// libm's pow.
pub fn machine_half_power(x: f64, p: i128) -> f64 {
  let xn = wolfram_powi(x, (p.abs() - 1) / 2);
  if p > 0 {
    xn * x.sqrt()
  } else {
    (1.0 / xn) * (1.0 / x.sqrt())
  }
}

pub fn wolfram_powi(x: f64, n: i128) -> f64 {
  if n == 0 {
    return 1.0;
  }
  let m = n.unsigned_abs();
  let r = if m == 1 {
    x
  } else {
    wolfram_pow_chain(x, x * x, m, &|a, b| a * b)
  };
  if n < 0 { 1.0 / r } else { r }
}

/// The multiplication chain shared by real and complex machine integer
/// powers (see `wolfram_powi` for the empirically derived structure).
fn wolfram_pow_chain<T: Copy>(
  x: T,
  x2: T,
  k: u128,
  mul: &impl Fn(T, T) -> T,
) -> T {
  let chain = |k| wolfram_pow_chain(x, x2, k, mul);
  match k {
    1 => x,
    2 => x2,
    3 => mul(x, x2),
    4 => mul(x2, x2),
    6 => {
      let x3 = mul(x, x2);
      mul(x3, x3)
    }
    8 => {
      let x4 = mul(x2, x2);
      mul(x4, x4)
    }
    10 => {
      let x5 = chain(5);
      mul(x5, x5)
    }
    12 => {
      let x6 = mul(x2, mul(x2, x2));
      mul(x6, x6)
    }
    14 => {
      let x7 = mul(mul(x, x2), mul(x2, x2));
      mul(x7, x7)
    }
    5 | 7 | 9 | 11 | 13 | 15 => mul(x, chain(k - 1)),
    _ => {
      let odd_bit_length = (128 - k.leading_zeros()) % 2 == 1;
      if odd_bit_length {
        match k % 4 {
          0 => {
            let h = chain(k / 2);
            mul(h, h)
          }
          1 => mul(x, chain(k - 1)),
          2 => mul(x2, chain(k - 2)),
          _ => mul(mul(x, x2), chain(k - 3)),
        }
      } else if k.is_multiple_of(2) {
        let h = chain(k / 2);
        mul(h, h)
      } else {
        mul(x, chain(k - 1))
      }
    }
  }
}

/// Reciprocal of a machine complex number, `1/(c + d*I)`, as wolframscript
/// computes it: scale both parts by a power of two (exact) so the squares stay
/// in range, form the denominator `c*c + d*d` with a single rounding via a
/// fused multiply-add, then divide.
///
/// Smith's algorithm — the usual overflow-safe alternative, and what this used
/// to do — is a ULP off on more than half of all inputs; the scaled fused form
/// reproduces wolframscript on every sampled case, including denormal and
/// near-overflow magnitudes where the unscaled form loses bits outright.
fn complex_reciprocal(c: f64, d: f64) -> (f64, f64) {
  let m = c.abs().max(d.abs());
  if !m.is_finite() || m == 0.0 {
    let den = c.mul_add(c, d * d);
    return (c / den, -d / den);
  }
  // Put the larger part in [0.5, 1). The scale is a power of two, so applying
  // and undoing it is exact. Denormals report a biased exponent of 0; the
  // clamp keeps the resulting factor representable.
  let biased = ((m.to_bits() >> 52) & 0x7ff) as i32;
  let scale_exp = (1022 - biased).clamp(-1000, 1000);
  let s = f64::from_bits(((scale_exp + 1023) as u64) << 52);
  let (cs, ds) = (c * s, d * s);
  let den = cs.mul_add(cs, ds * ds);
  (s * (cs / den), -s * (ds / den))
}

/// Machine-complex `z^n` for an exact `Integer` exponent: the same
/// multiplication chains as `wolfram_powi` with complex multiplications,
/// and — for negative exponents — `complex_reciprocal` of the positive
/// power, both matching wolframscript bit-for-bit (verified over random
/// batches by the differential fuzzer). Returns `(re, im)`.
pub fn wolfram_powi_complex(re: f64, im: f64, n: i128) -> (f64, f64) {
  if n == 0 {
    return (1.0, 0.0);
  }
  let cmul = |a: (f64, f64), b: (f64, f64)| -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
  };
  let z = (re, im);
  let m = n.unsigned_abs();
  let (c, d) = if m == 1 {
    z
  } else {
    wolfram_pow_chain(z, cmul(z, z), m, &cmul)
  };
  if n > 0 {
    return (c, d);
  }
  complex_reciprocal(c, d)
}

/// The error function erf(x), within one ulp on the whole real line. (An
/// alternating Taylor series loses digits to cancellation from |x| ≈ 2 on.)
pub fn erf_f64(x: f64) -> f64 {
  libm::erf(x)
}

/// Compute erfc(x) for large x using the continued fraction representation.
/// erfc(x) = exp(-x^2) / (x * sqrt(pi)) * CF
pub fn erfc_cf(x: f64) -> f64 {
  // Modified Lentz's method for the continued fraction
  // erfc(x) = (exp(-x^2)/sqrt(pi)) * 1/(x + 1/(2x + 2/(x + 3/(2x + ...))))
  // Using the form: a_n / (b_n + ...) where a_1=1, a_n = (n-1)/2, b_n = x
  let mut f = x;
  let mut c = x;
  let mut d = 0.0;
  let tiny = 1e-30;

  for n in 1..5000 {
    let a_n = n as f64 * 0.5;
    let b_n = x;
    d = b_n + a_n * d;
    if d.abs() < tiny {
      d = tiny;
    }
    c = b_n + a_n / c;
    if c.abs() < tiny {
      c = tiny;
    }
    d = 1.0 / d;
    let delta = c * d;
    f *= delta;
    if (delta - 1.0).abs() <= f64::EPSILON / 4.0 {
      break;
    }
  }

  exp_neg_square(x) / (f * std::f64::consts::PI.sqrt())
}

/// e^(-x²) without the rounding of x² itself: x is split into a 26-bit
/// head h (whose square is exact) and the rest, and e^(-x²) is
/// e^(-h²) e^(-(x - h)(x + h)).
fn exp_neg_square(x: f64) -> f64 {
  let h = f64::from_bits(x.to_bits() & !((1u64 << 26) - 1));
  (-h * h).exp() * (-(x - h) * (x + h)).exp()
}

/// Complementary error function erfc(x) = 1 - erf(x), accurate for all x >= 0.
/// For x >= 1 the continued fraction (erfc_cf) is used directly — there
/// `1 - erf(x)` would lose precision to cancellation since erf(x) is near 1.
pub fn erfc_f64(x: f64) -> f64 {
  // Where 1 - erf(x) cancels and the continued fraction converges slowly,
  // the value comes from the arbitrary-precision core.
  if (0.25..27.0).contains(&x)
    && let Some(v) = super::numerical::erfc_f64_accurate(x)
  {
    return v;
  }
  if x >= 1.0 {
    erfc_cf(x)
  } else {
    1.0 - erf_f64(x)
  }
}

/// Compute the inverse error function using a rational approximation
/// followed by Newton-Raphson refinement.
/// Uses the approach from J.M. Blair, "Rational Chebyshev approximations
/// for the inverse of the error function" (1976).
pub fn inverse_erf_f64(x: f64) -> f64 {
  if x == 0.0 {
    return 0.0;
  }
  // InverseErf is odd
  let sign = if x < 0.0 { -1.0 } else { 1.0 };
  let x = x.abs();

  if x >= 1.0 {
    return sign * f64::INFINITY;
  }
  // Past 1/2, 1 - x is exact and the root is found from the tail erfc,
  // which keeps its relative accuracy where erf(y) is near 1.
  if x > 0.5 {
    return sign * inverse_erfc_tail(1.0 - x);
  }

  // Central region: series around 0 as the starting point,
  //   InverseErf(x) ≈ sqrt(pi)/2 * (x + pi/12 * x^3 + ...)
  let a = x * std::f64::consts::FRAC_PI_2.sqrt();
  let x2 = a * a;
  let mut result =
    a * (1.0 + x2 * (1.0 / 3.0 + x2 * (7.0 / 30.0 + x2 * (127.0 / 630.0))));

  // Newton-Raphson refinement: f(y) = erf(y) - x = 0
  // f'(y) = 2/sqrt(pi) * exp(-y^2)
  for _ in 0..50 {
    let err = erf_f64(result) - x;
    let deriv = 2.0 / std::f64::consts::PI.sqrt() * (-result * result).exp();
    let correction = err / deriv;
    result -= correction;
    if correction.abs() < 1e-15 * result.abs() {
      break;
    }
  }

  sign * erf_newton_polish(false, result, x)
}

/// The root of erfc(y) = q for 0 < q < 1/2 (so y > 0.47).
///
/// Newton's method on erfc itself converges slowly from a starting point
/// below the root (each step advances only about 1/(2 y)), so it is applied
/// to log(erfc(y)) - log(q) instead, which is nearly the quadratic
/// -y^2 - log(y sqrt(pi)) in the tail and converges quadratically from the
/// asymptotic starting point. It iterates until the step is negligible.
fn inverse_erfc_tail(q: f64) -> f64 {
  let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
  let log_q = q.ln();
  // erfc(y) ~ exp(-y^2) / (y sqrt(pi)): y^2 + log(y sqrt(pi)) = -log(q).
  let l = -log_q;
  let mut y = (l - 0.5 * (std::f64::consts::PI * l).ln()).max(0.25).sqrt();
  for _ in 0..100 {
    let e = erfc_f64(y);
    if e <= 0.0 || !e.is_finite() {
      break;
    }
    // d/dy log(erfc(y)) = -(2/sqrt(pi)) exp(-y^2) / erfc(y)
    let deriv = -two_over_sqrt_pi * (-y * y).exp() / e;
    if deriv == 0.0 || !deriv.is_finite() {
      break;
    }
    let step = (e.ln() - log_q) / deriv;
    y -= step;
    if step.abs() <= 1e-16 * y.abs() {
      break;
    }
  }
  erf_newton_polish(true, y, q)
}

/// One last Newton step on `erf(y) = target` (`erfc` when `complement`)
/// with the residual taken at extended precision, which rounds the root
/// correctly.
fn erf_newton_polish(complement: bool, y: f64, target: f64) -> f64 {
  let deriv = 2.0 / std::f64::consts::PI.sqrt() * (-y * y).exp();
  let deriv = if complement { -deriv } else { deriv };
  if deriv == 0.0 || !deriv.is_finite() {
    return y;
  }
  match super::numerical::erf_residual_f64(complement, y, target) {
    Some(r) if (r / deriv).is_finite() => y - r / deriv,
    _ => y,
  }
}

/// InverseErfc[x] for 0 < x < 2, with x > 1 reflected as
/// -InverseErfc[2 - x], as wolframscript does. For x >= 1/2, 1 - x is exact
/// and the root comes from the central InverseErf; below, from the tail.
pub fn inverse_erfc_f64(x: f64) -> f64 {
  if x == 1.0 {
    return 0.0;
  }
  if x > 1.0 {
    return -inverse_erfc_f64(2.0 - x);
  }
  if x <= 0.0 {
    return f64::INFINITY;
  }
  if x >= 0.5 {
    return inverse_erf_f64(1.0 - x);
  }
  inverse_erfc_tail(x)
}

/// Compute the imaginary error function erfi(x) using the Taylor series.
/// erfi(x) = (2/sqrt(pi)) * sum_{n=0}^{inf} x^(2n+1) / (n! * (2n+1))
pub fn erfi_f64(x: f64) -> f64 {
  // The machine series accumulates rounding (a few ulps already at
  // x = 1, and hundreds of terms past |x| = 4, where they grow until
  // n ≈ x²); the value is rounded from the arbitrary-precision core.
  // Beyond |x| ≈ 26.6 it overflows a machine number anyway.
  if x != 0.0
    && x.abs() < 27.0
    && let Some(v) = super::numerical::erfi_f64_accurate(x)
  {
    return v;
  }
  // erfi is an odd function
  let sign = if x < 0.0 { -1.0 } else { 1.0 };
  let x = x.abs();

  // Taylor series: erfi(x) = (2/sqrt(pi)) * sum_{n=0}^inf x^(2n+1) / (n! * (2n+1))
  // Note: unlike erf, there is no (-1)^n factor, so all terms are positive for x > 0
  let mut sum = 0.0;
  let mut term = x; // first term: x
  sum += term;
  for n in 1..200 {
    term *= x * x / (n as f64);
    let contribution = term / (2 * n + 1) as f64;
    sum += contribution;
    if contribution.abs() < 1e-16 * sum.abs() {
      break;
    }
  }
  sign * sum * 2.0 / std::f64::consts::PI.sqrt()
}

/// Compute Dawson's integral F(x) = exp(-x^2) * integral_0^x exp(t^2) dt.
/// Equivalent to (sqrt(pi)/2) * exp(-x^2) * erfi(x).
/// For small |x| a Taylor series is used; for larger |x| the stable
/// product form via erfi is used (erfi grows like exp(x^2), so the
/// exp(-x^2) factor keeps the result finite). For very large |x| the
/// asymptotic expansion F(x) ~ 1/(2x) + 1/(4x^3) + ... is used.
pub fn dawson_f64(x: f64) -> f64 {
  // Dawson's function is odd.
  let sign = if x < 0.0 { -1.0 } else { 1.0 };
  let ax = x.abs();

  if ax < 1.0 {
    // Taylor series: F(x) = sum_{n=0}^inf (-1)^n 2^n x^(2n+1) / (2n+1)!!
    // where (2n+1)!! = 1*3*5*...*(2n+1). Converges fast and without
    // cancellation problems for small |x|.
    let mut term = ax; // n = 0 term: x / 1!! = x
    let mut sum = term;
    let x2 = ax * ax;
    for n in 0..200 {
      // term_{n+1} = term_n * (-2 x^2) / (2n+3)
      term *= -2.0 * x2 / (2 * n + 3) as f64;
      sum += term;
      if term.abs() < 1e-17 * sum.abs() {
        break;
      }
    }
    return sign * sum;
  }

  if ax < 6.0 {
    // Stable product form: F(x) = (sqrt(pi)/2) exp(-x^2) erfi(x).
    // Compute erfi via its series scaled by exp(-x^2) to avoid overflow.
    // erfi(x) = (2/sqrt(pi)) sum x^(2n+1)/(n!(2n+1)); multiply by
    // (sqrt(pi)/2) exp(-x^2): F = exp(-x^2) sum x^(2n+1)/(n!(2n+1)).
    let x2 = ax * ax;
    let mut term = ax;
    let mut sum = term;
    for n in 1..400 {
      term *= x2 / n as f64;
      let contribution = term / (2 * n + 1) as f64;
      sum += contribution;
      if contribution.abs() < 1e-18 * sum.abs() {
        break;
      }
    }
    return sign * (-x2).exp() * sum;
  }

  // Asymptotic expansion for large |x|:
  // F(x) ~ 1/(2x) [ 1 + 1/(2x^2) + 3/(2x^2)^2 + 15/(2x^2)^3 + ... ]
  // with coefficient ratio (2k-1)/(2x^2).
  let inv = 1.0 / (2.0 * ax * ax);
  let mut term = 1.0;
  let mut sum = 1.0;
  for k in 1..40 {
    term *= (2 * k - 1) as f64 * inv;
    sum += term;
    if term.abs() < 1e-17 * sum.abs() {
      break;
    }
  }
  sign * sum / (2.0 * ax)
}

/// Recursively try to evaluate any expression to f64.
/// This handles constants (Pi, E, Degree), arithmetic operations, and known functions.
/// Used by N[], comparisons, and anywhere a numeric value is needed from a symbolic expression.
/// Whether a `BigFloat`'s digit string is zero. Judged by the mantissa,
/// not by the machine value: `1e-400` underflows a machine number but is
/// no zero.
pub fn bigfloat_digits_are_zero(digits: &str) -> bool {
  let mantissa = digits.split(['e', 'E', '*']).next().unwrap_or(digits);
  mantissa
    .trim_start_matches(['-', '+'])
    .chars()
    .all(|c| c == '0' || c == '.')
}

/// The machine `(re, im)` parts of `Root[f, k]`, real or not: a non-real
/// root has no single real value, but its real and imaginary parts and its
/// modulus are real numbers.
fn root_complex_parts(expr: &Expr) -> Option<(f64, f64)> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Root" || !(args.len() == 2 || args.len() == 3) {
    return None;
  }
  let value = super::numerical::root_n_eval(&args[0], &args[1])?;
  try_extract_complex_float(&value)
}

/// `|Root[f, k]|` for a non-real root.
fn complex_root_modulus(expr: &Expr) -> Option<f64> {
  root_complex_parts(expr).map(|(re, im)| re.hypot(im))
}

/// The machine complex value `(re, im)` of a NumericQ expression, found by
/// evaluating it under `N`. `None` for a non-numeric expression or one `N`
/// cannot reduce to a number.
fn numeric_complex_parts(expr: &Expr) -> Option<(f64, f64)> {
  if !crate::functions::predicate_ast::is_numeric_q(expr) {
    return None;
  }
  let value = crate::evaluator::evaluate_function_call_ast(
    "N",
    std::slice::from_ref(expr),
  )
  .ok()?;
  let (re, im) = try_extract_complex_float(&value)?;
  (re.is_finite() && im.is_finite()).then_some((re, im))
}

/// The machine value of `Pi`, `E` or `Degree` — what `N` gives for them —
/// read without evaluating `N`, which products like `60. Degree` would
/// otherwise do for every factor they inspect.
pub fn real_constant_f64(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Constant(name) | Expr::Identifier(name) => match name.as_str() {
      "Pi" => Some(std::f64::consts::PI),
      "E" => Some(std::f64::consts::E),
      "Degree" => Some(std::f64::consts::PI / 180.0),
      _ => None,
    },
    _ => None,
  }
}

fn is_e_constant(e: &Expr) -> bool {
  matches!(e, Expr::Constant(name) | Expr::Identifier(name) if name == "E")
}

/// The machine value of a `BigFloat`'s digits. One written with a positive
/// exponent has none: it stands for an integer part of many digits, which
/// callers that round it need all of. Nor has one below the machine range.
pub fn bigfloat_digits_to_f64(digits: &str) -> Option<f64> {
  if !digits.contains("*^-") {
    return digits.parse().ok();
  }
  let value: f64 = digits.replace("*^", "e").parse().ok()?;
  (value != 0.0 || bigfloat_digits_are_zero(digits)).then_some(value)
}

/// The machine value of a numeric expression, or None.
///
/// Exact numbers beyond the machine range (the radicals of huge integers a
/// rationalized system's exact solution is made of) overflow or underflow
/// in machine arithmetic even when their value is moderate; such an
/// expression is evaluated at higher precision instead.
pub fn try_eval_to_f64(expr: &Expr) -> Option<f64> {
  // A bare integer rounds directly (to an infinity beyond the machine
  // range); `N` could not say more about it, only take longer.
  if let Expr::BigInteger(n) = expr {
    use num_traits::ToPrimitive;
    return n.to_f64();
  }
  // A NaN is no real value: the real formula met a value that is complex
  // (`ArcSin[2]`, `Sqrt[-2]` inside a call) or undefined.
  let machine = try_eval_to_f64_machine(expr).filter(|v| !v.is_nan());
  if machine.is_some_and(|v| v.is_finite() && v != 0.0)
    || !contains_huge_integer(expr)
  {
    return machine;
  }
  let precise = crate::evaluator::evaluate_function_call_ast(
    "N",
    &[expr.clone(), Expr::Integer(30)],
  )
  .ok()?;
  match &precise {
    Expr::BigFloat(digits, _) => {
      crate::functions::math_ast::bigfloat_digits_to_f64(digits)
    }
    Expr::Real(v) => Some(*v),
    Expr::Integer(n) => Some(*n as f64),
    _ => machine,
  }
}

/// Whether `expr` holds an integer too large for machine arithmetic.
fn contains_huge_integer(expr: &Expr) -> bool {
  match expr {
    Expr::BigInteger(n) => n.bits() > 500,
    Expr::List(items) => items.iter().any(contains_huge_integer),
    Expr::FunctionCall { args, .. } => args.iter().any(contains_huge_integer),
    Expr::BinaryOp { left, right, .. } => {
      contains_huge_integer(left) || contains_huge_integer(right)
    }
    Expr::UnaryOp { operand, .. } => contains_huge_integer(operand),
    _ => false,
  }
}

fn try_eval_to_f64_machine(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Integer(n) => Some(*n as f64),
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      n.to_f64()
    }
    Expr::Real(f) => Some(*f),
    Expr::BigFloat(digits, _) => {
      crate::functions::math_ast::bigfloat_digits_to_f64(digits)
    }
    Expr::Constant(name) => match name.as_str() {
      "Pi" => Some(std::f64::consts::PI),
      "-Pi" => Some(-std::f64::consts::PI),
      "E" => Some(std::f64::consts::E),
      "Degree" => Some(std::f64::consts::PI / 180.0),
      "-Degree" => Some(-std::f64::consts::PI / 180.0),
      _ => None,
    },
    Expr::Identifier(name) => match name.as_str() {
      "Pi" => Some(std::f64::consts::PI),
      "E" => Some(std::f64::consts::E),
      "Degree" => Some(std::f64::consts::PI / 180.0),
      "EulerGamma" => Some(std::f64::consts::EULER_GAMMA),
      "Catalan" => Some(0.915_965_594_177_219),
      "GoldenRatio" => Some(std::f64::consts::GOLDEN_RATIO),
      "GoldenAngle" => Some(2.399_963_229_728_653_5),
      "Glaisher" => Some(1.2824271291006226),
      "Khinchin" => Some(2.6854520010653064),
      "MachinePrecision" => Some(15.954589770191003),
      _ => None,
    },
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => try_eval_to_f64_machine(operand).map(|v| -v),
    Expr::BinaryOp { op, left, right } => {
      let l = try_eval_to_f64_machine(left)?;
      let r = try_eval_to_f64_machine(right)?;
      match op {
        BinaryOperator::Plus => Some(l + r),
        BinaryOperator::Minus => Some(l - r),
        BinaryOperator::Times => Some(l * r),
        BinaryOperator::Divide => {
          if r == 0.0 {
            None
          } else {
            Some(l / r)
          }
        }
        BinaryOperator::Power => {
          // A power of E is the exponential function, not a power of
          // E's rounded value: `N[E^2]` is `7.38905609893065`.
          if is_e_constant(left) {
            return Some(r.exp());
          }
          if l > 0.0
            && let Expr::FunctionCall { name, args } = right.as_ref()
            && name == "Rational"
            && let [Expr::Integer(p), Expr::Integer(2)] = args.as_slice()
          {
            return Some(machine_half_power(l, *p));
          }
          let result = l.powf(r);
          if result.is_nan() { None } else { Some(result) }
        }
        _ => None,
      }
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Rational" if args.len() == 2 => {
        // Prefer a bignum-aware ratio so huge exact rationals whose numerator
        // and denominator overflow f64 individually still convert correctly.
        if let (Some(num), Some(den)) =
          (expr_to_bigint(&args[0]), expr_to_bigint(&args[1]))
        {
          return big_rational_to_f64(&num, &den);
        }
        let n = try_eval_to_f64_machine(&args[0])?;
        let d = try_eval_to_f64_machine(&args[1])?;
        if d == 0.0 { None } else { Some(n / d) }
      }
      // `Root[poly &, k]` is an exact algebraic number: it keeps its exact
      // form when printed, but it counts as a number wherever one is wanted
      // — a polyhedron's vertex coordinates, say, which is how Wolfram
      // writes the ones that are not expressible in radicals. Only a real
      // root has an f64; a complex one has no single value here.
      "Root" if args.len() == 2 || args.len() == 3 => {
        match super::numerical::root_n_eval(&args[0], &args[1])? {
          Expr::Real(v) => Some(v),
          _ => None,
        }
      }
      "RootSum" if args.len() == 2 => {
        match super::numerical::root_sum_n_eval(&args[0], &args[1])? {
          Expr::Real(v) => Some(v),
          _ => None,
        }
      }
      // `Re`/`Im` of a non-real `Root[f, k]` are real numbers (NumericQ),
      // so e.g. `Point[ReIm[root]]` has numeric coordinates.
      "Re" | "Im"
        if args.len() == 1
          && matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Root") =>
      {
        let (re, im) = root_complex_parts(&args[0])?;
        Some(if name == "Re" { re } else { im })
      }
      // `ZetaZero[k]` is inherently complex (1/2 + i t_k, with no closed
      // form for t_k), so it can't flow through the generic real-only
      // NumericFunction fallback below. Handle Re/Im of it directly so
      // e.g. `t - Im[ZetaZero[1]]` numericalizes when `t` is real, the
      // same contamination rule that already applies to `Zeta[3] + 1.0`.
      "Re"
        if args.len() == 1
          && matches!(&args[0], Expr::FunctionCall { name, args: fa }
          if name == "ZetaZero" && (fa.len() == 1 || fa.len() == 2)) =>
      {
        match &args[0] {
          Expr::FunctionCall { args: fa, .. } if fa.len() == 2 => {
            let k = expr_to_i128(&fa[0])?;
            super::zeta_zero_t_after(k, try_eval_to_f64_machine(&fa[1])?)
              .map(|_| 0.5)
          }
          Expr::FunctionCall { args: fa, .. } => {
            expr_to_i128(&fa[0]).filter(|k| *k != 0).map(|_| 0.5)
          }
          _ => None,
        }
      }
      "Im"
        if args.len() == 1
          && matches!(&args[0], Expr::FunctionCall { name, args: fa }
          if name == "ZetaZero" && (fa.len() == 1 || fa.len() == 2)) =>
      {
        match &args[0] {
          Expr::FunctionCall { args: fa, .. } if fa.len() == 2 => {
            let k = expr_to_i128(&fa[0])?;
            super::zeta_zero_t_after(k, try_eval_to_f64_machine(&fa[1])?)
          }
          Expr::FunctionCall { args: fa, .. } => {
            expr_to_i128(&fa[0]).and_then(super::zeta_zero_t_for_k)
          }
          _ => None,
        }
      }
      // Auxiliary Fresnel moduli: symbolic for exact arguments but
      // numericizable (so N[FresnelF[1]] works).
      "FresnelF" | "FresnelG" if args.len() == 1 => {
        let x = try_eval_to_f64_machine(&args[0])?;
        Some(fresnel_fg_numeric(name == "FresnelF", x))
      }
      // Champernowne constants: numeric (NumericQ True) but symbolic until
      // numericized.
      "ChampernowneNumber" if args.len() <= 1 => match args.first() {
        None => Some(champernowne_f64(10)),
        Some(Expr::Integer(b)) if *b >= 2 => Some(champernowne_f64(*b)),
        _ => None,
      },
      // Stieltjes constants (machine-precision values from wolframscript)
      "StieltjesGamma" if args.len() == 1 => match &args[0] {
        Expr::Integer(0) => Some(std::f64::consts::EULER_GAMMA),
        Expr::Integer(1) => Some(-0.07281584548367673),
        Expr::Integer(2) => Some(-0.00969036319287232),
        Expr::Integer(3) => Some(0.002053834420303346),
        Expr::Integer(4) => Some(0.0023253700654673),
        Expr::Integer(5) => Some(0.0007933238173010627),
        Expr::Integer(6) => Some(-0.0002387693454301996),
        Expr::Integer(7) => Some(-0.000527289567057751),
        Expr::Integer(8) => Some(-0.0003521233538030395),
        Expr::Integer(9) => Some(-0.00003439477441808805),
        Expr::Integer(10) => Some(0.0002053328149090648),
        _ => None,
      },
      "Sin" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::sin)
      }
      "Cos" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::cos)
      }
      "Tan" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::tan)
      }
      "Sec" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).and_then(|v| {
          let c = v.cos();
          if c == 0.0 { None } else { Some(1.0 / c) }
        })
      }
      "Csc" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).and_then(|v| {
          let s = v.sin();
          if s == 0.0 { None } else { Some(1.0 / s) }
        })
      }
      "Cot" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).and_then(|v| {
          let s = v.sin();
          if s == 0.0 { None } else { Some(v.cos() / s) }
        })
      }
      "ArcSin" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::asin)
      }
      "ArcCos" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::acos)
      }
      "ArcTan" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::atan)
      }
      "Sinh" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::sinh)
      }
      "Cosh" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::cosh)
      }
      "Tanh" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::tanh)
      }
      "Coth" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(|v| 1.0 / v.tanh())
      }
      "Sech" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(|v| 1.0 / v.cosh())
      }
      "Csch" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(|v| 1.0 / v.sinh())
      }
      "ArcSinh" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::asinh)
      }
      "ArcCosh" if args.len() == 1 => try_eval_to_f64_machine(&args[0])
        .and_then(|v| if v >= 1.0 { Some(v.acosh()) } else { None }),
      "ArcTanh" if args.len() == 1 => try_eval_to_f64_machine(&args[0])
        .and_then(|v| if v.abs() < 1.0 { Some(v.atanh()) } else { None }),
      // Bessel functions with exact numeric arguments stay symbolic but
      // must numericize under Real contagion (2.*BesselI[0, 3] is a
      // machine real in wolframscript).
      "BesselI" if args.len() == 2 => {
        let n = try_eval_to_f64_machine(&args[0])?;
        let z = try_eval_to_f64_machine(&args[1])?;
        let v = bessel_i(n, z);
        v.is_finite().then_some(v)
      }
      "BesselJ" if args.len() == 2 => {
        let n = try_eval_to_f64_machine(&args[0])?;
        let z = try_eval_to_f64_machine(&args[1])?;
        let v = bessel_j(n, z);
        v.is_finite().then_some(v)
      }
      // Zeros stay symbolic for exact arguments but numericize under
      // Real contagion (BesselJZero[0, 2]/2. is a machine real).
      "BesselJZero" | "BesselYZero" if args.len() == 2 => {
        let n = try_eval_to_f64_machine(&args[0])?;
        let k = match &args[1] {
          Expr::Integer(k) if *k >= 1 => *k as usize,
          _ => return None,
        };
        let v = if name == "BesselJZero" {
          crate::functions::math_ast::bessel::bessel_j_zero(n, k)
        } else {
          crate::functions::math_ast::bessel::bessel_y_zero(n, k)
        };
        v.is_finite().then_some(v)
      }
      "BesselK" if args.len() == 2 => {
        let n = try_eval_to_f64_machine(&args[0])?;
        let z = try_eval_to_f64_machine(&args[1])?;
        let v = bessel_k(n, z);
        v.is_finite().then_some(v)
      }
      "BesselY" if args.len() == 2 => {
        let n = try_eval_to_f64_machine(&args[0])?;
        let z = try_eval_to_f64_machine(&args[1])?;
        let v = bessel_y(n, z);
        v.is_finite().then_some(v)
      }
      "Sqrt" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::sqrt)
      }
      "Abs" if args.len() == 1 => try_eval_to_f64_machine(&args[0])
        .map(f64::abs)
        .or_else(|| complex_root_modulus(&args[0]))
        .or_else(|| {
          numeric_complex_parts(&args[0]).map(|(re, im)| re.hypot(im))
        }),
      // `Re`/`Im`/`Arg` of any other numeric quantity — one that is complex
      // on its way through, such as `ExpIntegralEi[ZetaZero[1] Log[39]]` —
      // are real numbers (NumericQ), so e.g. `Point[ReIm[...]]` has numeric
      // coordinates just as it does after `N`.
      "Re" | "Im" | "Arg" if args.len() == 1 => {
        let (re, im) = match try_eval_to_f64_machine(&args[0]) {
          Some(v) => (v, 0.0),
          None => numeric_complex_parts(&args[0])?,
        };
        Some(match name.as_str() {
          "Re" => re,
          "Im" => im,
          _ => im.atan2(re),
        })
      }
      "Exp" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::exp)
      }
      "Erf" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(erf_f64)
      }
      "Erfc" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(erfc_f64)
      }
      "Erfi" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(erfi_f64)
      }
      "DawsonF" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(dawson_f64)
      }
      "FresnelS" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(fresnel_s_numeric)
      }
      "FresnelC" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(fresnel_c_numeric)
      }
      "InverseErf" if args.len() == 1 => try_eval_to_f64_machine(&args[0])
        .and_then(|v| {
          if v > -1.0 && v < 1.0 {
            Some(inverse_erf_f64(v))
          } else {
            None
          }
        }),
      "Log" if args.len() == 1 => try_eval_to_f64_machine(&args[0])
        .and_then(|v| if v > 0.0 { Some(v.ln()) } else { None }),
      "Log" if args.len() == 2 => {
        let base = try_eval_to_f64_machine(&args[0])?;
        let val = try_eval_to_f64_machine(&args[1])?;
        if base > 0.0 && base != 1.0 && val > 0.0 {
          Some(val.ln() / base.ln())
        } else {
          None
        }
      }
      "Log10" if args.len() == 1 => try_eval_to_f64_machine(&args[0])
        .and_then(|v| if v > 0.0 { Some(v.log10()) } else { None }),
      "Log2" if args.len() == 1 => try_eval_to_f64_machine(&args[0])
        .and_then(|v| if v > 0.0 { Some(v.log2()) } else { None }),
      "Power" if args.len() == 2 => {
        if is_e_constant(&args[0]) {
          return Some(try_eval_to_f64_machine(&args[1])?.exp());
        }
        let b = try_eval_to_f64_machine(&args[0])?;
        if b > 0.0
          && let Expr::FunctionCall { name: r, args: ra } = &args[1]
          && r == "Rational"
          && let [Expr::Integer(p), Expr::Integer(2)] = ra.as_slice()
        {
          return Some(machine_half_power(b, *p));
        }
        let e = try_eval_to_f64_machine(&args[1])?;
        let result = b.powf(e);
        if result.is_nan() { None } else { Some(result) }
      }
      "Floor" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::floor)
      }
      "Floor" if args.len() == 2 => {
        let x = try_eval_to_f64_machine(&args[0])?;
        let a = try_eval_to_f64_machine(&args[1])?;
        if a == 0.0 {
          None
        } else {
          Some((x / a).floor() * a)
        }
      }
      "Ceiling" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::ceil)
      }
      "Ceiling" if args.len() == 2 => {
        let x = try_eval_to_f64_machine(&args[0])?;
        let a = try_eval_to_f64_machine(&args[1])?;
        if a == 0.0 {
          None
        } else {
          Some((x / a).ceil() * a)
        }
      }
      "Round" if args.len() == 1 => {
        try_eval_to_f64_machine(&args[0]).map(f64::round)
      }
      "Times" => {
        let mut product = 1.0;
        for arg in args {
          product *= try_eval_to_f64_machine(arg)?;
        }
        Some(product)
      }
      "Plus" => {
        let mut sum = 0.0;
        for arg in args {
          sum += try_eval_to_f64_machine(arg)?;
        }
        Some(sum)
      }
      "Factorial" if args.len() == 1 => {
        if let Expr::Integer(n) = &args[0]
          && *n >= 0
          && *n <= 170
        {
          let mut result = 1.0f64;
          for i in 2..=(*n as u64) {
            result *= i as f64;
          }
          return Some(result);
        }
        None
      }
      // Fallback for a NumericQ special function with no hand-rolled case
      // above (e.g. InverseBetaRegularized, InverseGammaRegularized): the
      // real numeric implementation lives in the function's own dispatch,
      // triggered by calling it with machine-Real arguments. Matches how
      // `n_eval` re-evaluates an unhandled FunctionCall through the full
      // evaluator. Extracting the result directly (rather than recursing
      // into `try_eval_to_f64`) avoids looping forever on a user function
      // tagged `NumericFunction` that has no definition to reduce it.
      // (A call with an argument count its function refuses stays as it is
      // and is no number; it is not evaluated again to find out.)
      other
        if crate::functions::predicate_ast::is_numeric_function(other)
          && crate::evaluator::dispatch::arg_count::get_arg_count_range(
            other,
          )
          .is_none_or(|(min, max)| (min..=max).contains(&args.len())) =>
      {
        // Arguments in NHoldFirst/NHoldRest/NHoldAll positions (e.g. the
        // index of `ZetaZero[k]`) stay exact, as they do under `N`.
        let attrs = crate::evaluator::get_builtin_attributes(other);
        let held = |i: usize| {
          attrs.contains(crate::evaluator::Attributes::NHoldAll)
            || (i == 0
              && attrs.contains(crate::evaluator::Attributes::NHoldFirst))
            || (i > 0
              && attrs.contains(crate::evaluator::Attributes::NHoldRest))
        };
        let mut real_args = Vec::with_capacity(args.len());
        for (i, a) in args.iter().enumerate() {
          real_args.push(if held(i) {
            a.clone()
          } else {
            Expr::Real(try_eval_to_f64_machine(a)?)
          });
        }
        if real_args.iter().all(|a| !matches!(a, Expr::Real(_))) {
          return None;
        }
        let new_expr = call(other, real_args);
        match crate::evaluator::evaluate_expr_to_expr(&new_expr) {
          Ok(Expr::Real(v)) => Some(v),
          Ok(Expr::Integer(n)) => Some(n as f64),
          Ok(Expr::BigInteger(ref n)) => {
            use num_traits::ToPrimitive;
            n.to_f64()
          }
          Ok(Expr::BigFloat(ref digits, _)) => {
            crate::functions::math_ast::bigfloat_digits_to_f64(digits)
          }
          _ => None,
        }
      }
      _ => None,
    },
    _ => None,
  }
}

/// Helper to create numeric result (Integer if whole, Real otherwise)
pub fn num_to_expr(n: f64) -> Expr {
  if n.fract() == 0.0 && n.abs() < i128::MAX as f64 {
    Expr::Integer(n as i128)
  } else {
    Expr::Real(n)
  }
}

/// Convert a BigInt to Expr::Integer if it fits in i128, otherwise Expr::BigInteger
pub fn bigint_to_expr(n: BigInt) -> Expr {
  use num_traits::ToPrimitive;
  match n.to_i128() {
    // i128::MIN stays big: its negation, which printing a sign or taking an
    // absolute value needs, does not fit.
    Some(i) if i != i128::MIN => Expr::Integer(i),
    _ => Expr::BigInteger(n),
  }
}

/// Try to extract an i128 from Integer or BigInteger (if it fits).
pub fn expr_to_i128(e: &Expr) -> Option<i128> {
  use num_traits::ToPrimitive;
  match e {
    Expr::Integer(n) => Some(*n),
    // i128::MIN is kept big (see bigint_to_expr).
    Expr::BigInteger(n) => n.to_i128().filter(|&i| i != i128::MIN),
    _ => None,
  }
}

/// Extract a BigInt from Integer or BigInteger.
pub fn expr_to_bigint(e: &Expr) -> Option<BigInt> {
  match e {
    Expr::Integer(n) => Some(BigInt::from(*n)),
    Expr::BigInteger(n) => Some(n.clone()),
    _ => None,
  }
}

/// Converts the rational `num / den` to the nearest f64, staying correct when
/// the numerator and denominator individually overflow f64's range even though
/// their ratio is representable (e.g. `2^2000 / 3^1000`). A naive
/// `num.to_f64() / den.to_f64()` would compute `inf / inf = NaN` there.
/// Returns None when `den` is zero.
fn big_rational_to_f64(num: &BigInt, den: &BigInt) -> Option<f64> {
  use num_traits::ToPrimitive;
  if den.is_zero() {
    return None;
  }
  let sign = u64::from(num.is_negative() ^ den.is_negative()) << 63;
  if num.is_zero() {
    return Some(f64::from_bits(sign));
  }
  let numerator = num.abs();
  let denominator = den.abs();
  // Division rounds once when both integer operands are exactly representable.
  if numerator.bits() <= 53 && denominator.bits() <= 53 {
    return Some(num.to_f64()? / den.to_f64()?);
  }
  let mut exponent = numerator.bits() as i64 - denominator.bits() as i64;
  let below_power = if exponent >= 0 {
    numerator < (&denominator << exponent as usize)
  } else {
    (&numerator << (-exponent) as usize) < denominator
  };
  if below_power {
    exponent -= 1;
  }
  if exponent > 1023 {
    return Some(f64::from_bits(sign | (0x7ff << 52)));
  }
  if exponent < -1075 {
    return Some(f64::from_bits(sign));
  }

  // Divide at the target binary spacing, including subnormal spacing.
  // The exact remainder supplies the guard/sticky information for ties-to-even.
  let shift = (52 - exponent).min(1074);
  let (scaled_num, scaled_den) = if shift >= 0 {
    (numerator << shift as usize, denominator)
  } else {
    (numerator, denominator << (-shift) as usize)
  };
  let quotient = &scaled_num / &scaled_den;
  let remainder = scaled_num % &scaled_den;
  let mut significand = quotient.to_u64()?;
  let twice_remainder = remainder << 1usize;
  if twice_remainder > scaled_den
    || (twice_remainder == scaled_den && significand & 1 != 0)
  {
    significand += 1;
  }
  if exponent < -1022 {
    return Some(f64::from_bits(sign | significand));
  }
  if significand == 1u64 << 53 {
    significand >>= 1;
    exponent += 1;
  }
  if exponent > 1023 {
    return Some(f64::from_bits(sign | (0x7ff << 52)));
  }
  Some(f64::from_bits(
    sign
      | (((exponent + 1023) as u64) << 52)
      | (significand & ((1u64 << 52) - 1)),
  ))
}

/// Check if an expression requires BigInt arithmetic (exceeds f64 precision).
/// f64 can only represent integers exactly up to 2^53.
pub fn needs_bigint_arithmetic(expr: &Expr) -> bool {
  match expr {
    Expr::BigInteger(_) => true,
    Expr::Integer(n) => n.unsigned_abs() > (1u128 << 53),
    _ => false,
  }
}

/// Extract an exact rational (numer, denom) from an Expr.
/// Integer n → (n, 1), Rational[n, d] → (n, d), otherwise None.
pub fn expr_to_rational(expr: &Expr) -> Option<(i128, i128)> {
  match expr {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some((*n, *d))
      } else {
        None
      }
    }
    _ => None,
  }
}

/// True if the expression tree contains an inexact (Real or BigFloat)
/// literal anywhere. Used to decide between exact/symbolic and
/// machine-precision numerical evaluation.
pub fn contains_inexact_real(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::List(items) => items.iter().any(contains_inexact_real),
    Expr::FunctionCall { args, .. } => args.iter().any(contains_inexact_real),
    Expr::BinaryOp { left, right, .. } => {
      contains_inexact_real(left) || contains_inexact_real(right)
    }
    Expr::UnaryOp { operand, .. } => contains_inexact_real(operand),
    Expr::Comparison { operands, .. } => {
      operands.iter().any(contains_inexact_real)
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => contains_inexact_real(pattern) || contains_inexact_real(replacement),
    Expr::CurriedCall { func, args } => {
      contains_inexact_real(func) || args.iter().any(contains_inexact_real)
    }
    _ => false,
  }
}

/// True if the expression tree contains a machine-precision Real literal
/// (BigFloats do not count). Distinguishes exact directions like
/// `(1 + 2 I)/Sqrt[5]` from inexact ones like `1. + 2. I`.
pub fn expr_contains_real(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) => true,
    Expr::List(items) => items.iter().any(expr_contains_real),
    Expr::FunctionCall { args, .. } => args.iter().any(expr_contains_real),
    Expr::BinaryOp { left, right, .. } => {
      expr_contains_real(left) || expr_contains_real(right)
    }
    Expr::UnaryOp { operand, .. } => expr_contains_real(operand),
    Expr::Comparison { operands, .. } => {
      operands.iter().any(expr_contains_real)
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => expr_contains_real(pattern) || expr_contains_real(replacement),
    Expr::CurriedCall { func, args } => {
      expr_contains_real(func) || args.iter().any(expr_contains_real)
    }
    _ => false,
  }
}

/// True for a literal concrete number: Integer, Real, BigInteger, BigFloat,
/// Rational, or a negated concrete number.
pub fn is_concrete_number(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::BigInteger(_)
    | Expr::BigFloat(_, _) => true,
    Expr::FunctionCall { name, .. } => name == "Rational",
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_concrete_number(operand),
    _ => false,
  }
}

/// Format an f64 value as a BigFloat string with the given number of
/// significant digits.
pub fn format_bigfloat_value(value: f64, sig_digits: usize) -> String {
  if value == 0.0 {
    return "0.".to_string();
  }
  let sign = if value < 0.0 { "-" } else { "" };
  let abs_val = value.abs();
  let magnitude = abs_val.log10().floor() as i32;
  let decimal_places = ((sig_digits as i32) - magnitude - 1).max(0) as usize;
  let formatted = format!("{sign}{abs_val:.decimal_places$}");
  if formatted.contains('.') {
    formatted
  } else {
    format!("{formatted}.")
  }
}

/// Compute GCD of two integers using Euclidean algorithm
pub fn gcd_i128(a: i128, b: i128) -> i128 {
  // Use `unsigned_abs` (u128) so `i128::MIN` (whose `abs()` overflows) is
  // handled correctly, e.g. gcd(-2^127, 1).
  let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
  while b != 0 {
    (a, b) = (b, a % b);
  }
  a as i128
}

/// Compute GCD of two u64 values using Euclidean algorithm
pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
  while b != 0 {
    (a, b) = (b, a % b);
  }
  a
}

/// Compute GCD of two unsigned integers using Euclidean algorithm
pub fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
  while b != 0 {
    (a, b) = (b, a % b);
  }
  a
}

/// Compute the (non-negative) LCM of two integers; 0 if either is 0.
pub fn lcm_i128(a: i128, b: i128) -> i128 {
  if a == 0 || b == 0 {
    return 0;
  }
  (a / gcd_i128(a, b) * b).abs()
}

/// Compute the (non-negative) GCD of two BigInts.
pub fn gcd_bigint(a: &BigInt, b: &BigInt) -> BigInt {
  let (mut a, mut b) = (a.abs(), b.abs());
  // A power-of-two operand (a rational's 2^k denominator) shares only its
  // twos: the Euclidean loop would take a quadratic number of digit steps
  // on million-digit operands.
  for (p, q) in [(&a, &b), (&b, &a)] {
    if let (Some(tp), Some(tq)) = (p.trailing_zeros(), q.trailing_zeros())
      && (p >> tp) == BigInt::from(1)
    {
      return BigInt::from(1) << tp.min(tq);
    }
  }
  // Lehmer's algorithm: the quotients of a run of Euclidean steps follow
  // from the leading bits of both numbers, and are applied at once.
  if a < b {
    std::mem::swap(&mut a, &mut b);
  }
  const LEADING: u64 = 62;
  while b.bits() > LEADING {
    let shift = a.bits() - LEADING;
    let leading = |v: &BigInt| i128::try_from(v >> shift).unwrap_or(0);
    let (mut x, mut y) = (leading(&a), leading(&b));
    // a' = p a + q b and b' = r a + s b.
    let (mut p, mut q, mut r, mut s) = (1i128, 0i128, 0i128, 1i128);
    while y + r != 0 && y + s != 0 {
      let quotient = (x + p) / (y + r);
      if quotient != (x + q) / (y + s) {
        break;
      }
      (p, r) = (r, p - quotient * r);
      (q, s) = (s, q - quotient * s);
      (x, y) = (y, x - quotient * y);
    }
    (a, b) = if q == 0 {
      let rest = &a % &b;
      (b, rest)
    } else {
      (&a * p + &b * q, &a * r + &b * s)
    };
  }
  while !b.is_zero() {
    let r = &a % &b;
    (a, b) = (b, r);
  }
  a
}

/// Reduce n/d to lowest terms with a positive denominator.
pub fn rat_reduce(n: i128, d: i128) -> (i128, i128) {
  let g = gcd_i128(n, d).max(1);
  let (n, d) = (n / g, d / g);
  if d < 0 { (-n, -d) } else { (n, d) }
}

pub fn rat_reduce_bigint(n: &BigInt, d: &BigInt) -> (BigInt, BigInt) {
  let mut g = gcd_bigint(n, d);
  if g.is_zero() {
    g = BigInt::from(1);
  }
  let (n, d) = (n / &g, d / g);
  if d.is_negative() { (-n, -d) } else { (n, d) }
}

/// Primes up to here are stripped by trial division before anything more
/// expensive is tried.
const SQUARE_FACTOR_TRIAL_BOUND: u64 = 100_000;

/// Past this size the leftover cofactor is left inside the radical rather
/// than handed to the general factorizer: the work Pollard's rho needs grows
/// as the fourth root of the number, so a bound keeps a stray big radicand
/// from stalling an evaluation.
const SQUARE_FACTOR_FACTORIZE_BITS: u64 = 80;

/// Extract the largest perfect-square factor from a positive integer:
/// returns `(outside, inside)` with `n == outside^2 * inside`, so
/// `Sqrt[n] = outside * Sqrt[inside]`. Small primes come out by trial
/// division, and whatever survives is factored properly, so a square factor
/// too large to reach by trial division (`100003^2 * 115` →
/// `100003 * Sqrt[115]`) still comes out. Only a cofactor past
/// [`SQUARE_FACTOR_FACTORIZE_BITS`] stays in `inside` unexamined.
///
/// This is the one place a radical is reduced. Every caller — `Sqrt` of an
/// integer, of a rational, and the `c * Sqrt[r]` merge in `times_ast` —
/// goes through it, so they always agree on how far a radical reduces.
/// While they disagreed the merge rewrote a radical that `Sqrt` promptly
/// reduced further, and the two rewrote each other forever.
pub fn extract_square_factor_big(n: &BigInt) -> (BigInt, BigInt) {
  let one = BigInt::from(1);
  if n <= &one {
    return (one, n.clone());
  }
  if let Some(small) = n.to_u64() {
    let (outside, inside) = extract_square_factor_u64(small);
    return (BigInt::from(outside), BigInt::from(inside));
  }
  let mut outside = BigInt::from(1);
  let mut inside = BigInt::from(1);
  let mut rest = n.clone();

  let mut f: u64 = 2;
  while f <= SQUARE_FACTOR_TRIAL_BOUND {
    let fb = BigInt::from(f);
    if &fb * &fb > rest {
      // No factor up to `sqrt(rest)` is left, so `rest` is 1 or a prime.
      return (outside, inside * rest);
    }
    let mut count: u32 = 0;
    while (&rest % &fb).is_zero() {
      rest /= &fb;
      count += 1;
    }
    if count >= 2 {
      outside *= fb.pow(count / 2);
    }
    if count % 2 == 1 {
      inside *= &fb;
    }
    f += 1;
  }

  if rest > one {
    let r = rest.sqrt();
    if &r * &r == rest {
      outside *= r;
    } else if rest.bits() <= SQUARE_FACTOR_FACTORIZE_BITS {
      let Some(rest_uint) = rest.to_biguint() else {
        return (outside, inside * rest);
      };
      for (prime, exponent) in num_prime::nt_funcs::factorize(rest_uint) {
        let prime = BigInt::from(prime);
        if exponent >= 2 {
          outside *= prime.pow(exponent as u32 / 2);
        }
        if exponent % 2 == 1 {
          inside *= &prime;
        }
      }
    } else {
      inside *= rest;
    }
  }
  (outside, inside)
}

/// [`extract_square_factor_big`] for a radicand that fits a `u64`, by
/// native trial division. Once the trial factor passes `sqrt(rest)` the
/// cofactor is 1 or a prime, so the general factorizer is only consulted
/// for a cofactor whose smallest prime factor exceeds the trial bound.
fn extract_square_factor_u64(n: u64) -> (u64, u64) {
  let mut outside: u64 = 1;
  let mut inside: u64 = 1;
  let mut rest = n;
  let mut f: u64 = 2;
  while f <= SQUARE_FACTOR_TRIAL_BOUND {
    if f * f > rest {
      return (outside, inside * rest);
    }
    let mut count: u32 = 0;
    while rest.is_multiple_of(f) {
      rest /= f;
      count += 1;
    }
    if count >= 2 {
      outside *= f.pow(count / 2);
    }
    if count % 2 == 1 {
      inside *= f;
    }
    f += if f == 2 { 1 } else { 2 };
  }
  if rest > 1 {
    let r = rest.isqrt();
    if r * r == rest {
      outside *= r;
    } else {
      for (prime, exponent) in num_prime::nt_funcs::factorize64(rest) {
        if exponent >= 2 {
          outside *= prime.pow(exponent as u32 / 2);
        }
        if exponent % 2 == 1 {
          inside *= prime;
        }
      }
    }
  }
  (outside, inside)
}

/// [`extract_square_factor_big`] for an i128 radicand. Non-positive input
/// has no square factor to give, so it reports `(1, 1)`.
pub fn extract_square_factor_i128(n: i128) -> (i128, i128) {
  let (outside, inside) = extract_square_factor_big(&BigInt::from(n.max(1)));
  // Both factors divide `n`, so both fit wherever `n` did.
  (
    i128::try_from(&outside).unwrap_or(1),
    i128::try_from(&inside).unwrap_or(n.max(1)),
  )
}

/// Create a rational or integer result from numerator/denominator
/// Simplifies the fraction and returns Integer if denominator is 1
pub fn make_rational(numer: i128, denom: i128) -> Expr {
  if denom == 0 {
    // Division by zero - shouldn't reach here but be safe
    return call("Rational", vec![Expr::Integer(numer), Expr::Integer(denom)]);
  }

  // Simplify
  let (numer, denom) = rat_reduce(numer, denom);

  if denom == 1 {
    Expr::Integer(numer)
  } else {
    call("Rational", vec![Expr::Integer(numer), Expr::Integer(denom)])
  }
}

/// Create a canonical Sqrt expression: Power[x, Rational[1, 2]]
/// In Wolfram Language, Sqrt[x] is just syntactic sugar for Power[x, 1/2].
pub fn make_sqrt(arg: Expr) -> Expr {
  pow2(arg, make_rational(1, 2))
}

/// Check if an expression is a Sqrt (i.e. Power[x, Rational[1, 2]])
/// and return the argument if so.
pub fn is_sqrt(expr: &Expr) -> Option<&Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if is_half(right) {
        Some(left)
      } else {
        None
      }
    }
    Expr::FunctionCall { name, args }
      if name == "Power" && args.len() == 2 && is_half(&args[1]) =>
    {
      Some(&args[0])
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some(&args[0])
    }
    _ => None,
  }
}

/// Check if an expression is Rational[1, 2]
pub(super) fn is_half(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(1))
        && matches!(&args[1], Expr::Integer(2))
  )
}

/// Convert complex rational components to an Expr.
/// Given (re_num/re_den) + (im_num/im_den)*I, produce the canonical expression.
pub fn complex_rational_to_expr(
  re_n: i128,
  re_d: i128,
  im_n: i128,
  im_d: i128,
) -> Expr {
  let real_part = make_rational(re_n, re_d);
  let imag_part = make_rational(im_n, im_d);

  // Pure real
  if im_n == 0 {
    return real_part;
  }

  // Pure imaginary
  let i_expr = id_expr("I");
  if re_n == 0 {
    if matches!(&imag_part, Expr::Integer(1)) {
      return i_expr;
    }
    if matches!(&imag_part, Expr::Integer(-1)) {
      return neg1(i_expr);
    }
    return times2(imag_part, i_expr);
  }

  // General complex: real + imag*I
  let imag_term = if matches!(&imag_part, Expr::Integer(1)) {
    i_expr
  } else if matches!(&imag_part, Expr::Integer(-1)) {
    neg1(i_expr)
  } else {
    times2(imag_part, i_expr)
  };

  plus2(real_part, imag_term)
}

/// Multiply a numeric scalar (Integer, Rational, or Real) by an expression.
/// Handles identity (1 * x = x) and zero (0 * x = 0).
pub fn multiply_scalar_by_expr(
  scalar: &Expr,
  expr: &Expr,
) -> Result<Expr, InterpreterError> {
  match scalar {
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    Expr::Integer(1) => Ok(expr.clone()),
    Expr::Integer(-1) => Ok(neg(expr.clone())),
    _ => Ok(times2(scalar.clone(), expr.clone())),
  }
}

/// Try to extract exact complex parts (re, im) from an expression as rational tuples (num, den).
/// Returns Some(((re_num, re_den), (im_num, im_den))) if the expression is a numeric complex number.
/// Handles patterns like: a + b*I, a - b*I, b*I, I, and plain reals.
pub fn try_extract_complex_exact(
  expr: &Expr,
) -> Option<((i128, i128), (i128, i128))> {
  match expr {
    // Pure imaginary: I
    Expr::Identifier(name) if name == "I" => Some(((0, 1), (1, 1))),
    // Real number (integer or rational)
    _ if expr_to_rational(expr).is_some() => {
      let (n, d) = expr_to_rational(expr).unwrap();
      Some(((n, d), (0, 1)))
    }
    // -I or -expr
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let ((rn, rd), (in_, id)) = try_extract_complex_exact(operand)?;
      Some(((-rn, rd), (-in_, id)))
    }
    // Times: n * I, or n * (m * I), etc.
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let lc = try_extract_complex_exact(left)?;
      let rc = try_extract_complex_exact(right)?;
      // (a + bi)(c + di) = (ac - bd) + (ad + bc)i
      let ((an, ad_), (bn, bd_)) = lc;
      let ((cn, cd), (dn, dd)) = rc;
      // Real part: (an/ad_)*(cn/cd) - (bn/bd_)*(dn/dd)
      // = (an*cn)/(ad_*cd) - (bn*dn)/(bd_*dd)
      let re_n1 = an.checked_mul(cn)?;
      let re_d1 = ad_.checked_mul(cd)?;
      let re_n2 = bn.checked_mul(dn)?;
      let re_d2 = bd_.checked_mul(dd)?;
      // re = re_n1/re_d1 - re_n2/re_d2 = (re_n1*re_d2 - re_n2*re_d1) / (re_d1*re_d2)
      let re_num = re_n1.checked_mul(re_d2)? - re_n2.checked_mul(re_d1)?;
      let re_den = re_d1.checked_mul(re_d2)?;
      // Imag part: (an/ad_)*(dn/dd) + (bn/bd_)*(cn/cd)
      let im_n1 = an.checked_mul(dn)?;
      let im_d1 = ad_.checked_mul(dd)?;
      let im_n2 = bn.checked_mul(cn)?;
      let im_d2 = bd_.checked_mul(cd)?;
      let im_num = im_n1.checked_mul(im_d2)? + im_n2.checked_mul(im_d1)?;
      let im_den = im_d1.checked_mul(im_d2)?;
      Some(((re_num, re_den), (im_num, im_den)))
    }
    // Plus: a + b*I
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let ((an, ad_), (bn, bd_)) = try_extract_complex_exact(left)?;
      let ((cn, cd), (dn, dd)) = try_extract_complex_exact(right)?;
      // (a + bi) + (c + di) = (a+c) + (b+d)i
      let re_num = an.checked_mul(cd)? + cn.checked_mul(ad_)?;
      let re_den = ad_.checked_mul(cd)?;
      let im_num = bn.checked_mul(dd)? + dn.checked_mul(bd_)?;
      let im_den = bd_.checked_mul(dd)?;
      Some(((re_num, re_den), (im_num, im_den)))
    }
    // Minus: a - b*I
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      let ((an, ad_), (bn, bd_)) = try_extract_complex_exact(left)?;
      let ((cn, cd), (dn, dd)) = try_extract_complex_exact(right)?;
      let re_num = an.checked_mul(cd)? - cn.checked_mul(ad_)?;
      let re_den = ad_.checked_mul(cd)?;
      let im_num = bn.checked_mul(dd)? - dn.checked_mul(bd_)?;
      let im_den = bd_.checked_mul(dd)?;
      Some(((re_num, re_den), (im_num, im_den)))
    }
    // FunctionCall Times[...] - flattened form
    Expr::FunctionCall { name, args } if name == "Times" => {
      if args.is_empty() {
        return None;
      }
      let mut result = try_extract_complex_exact(&args[0])?;
      for arg in &args[1..] {
        let rhs = try_extract_complex_exact(arg)?;
        let ((an, ad_), (bn, bd_)) = result;
        let ((cn, cd), (dn, dd)) = rhs;
        let re_n1 = an.checked_mul(cn)?;
        let re_d1 = ad_.checked_mul(cd)?;
        let re_n2 = bn.checked_mul(dn)?;
        let re_d2 = bd_.checked_mul(dd)?;
        let re_num = re_n1.checked_mul(re_d2)? - re_n2.checked_mul(re_d1)?;
        let re_den = re_d1.checked_mul(re_d2)?;
        let im_n1 = an.checked_mul(dn)?;
        let im_d1 = ad_.checked_mul(dd)?;
        let im_n2 = bn.checked_mul(cn)?;
        let im_d2 = bd_.checked_mul(cd)?;
        let im_num = im_n1.checked_mul(im_d2)? + im_n2.checked_mul(im_d1)?;
        let im_den = im_d1.checked_mul(im_d2)?;
        result = ((re_num, re_den), (im_num, im_den));
      }
      Some(result)
    }
    // FunctionCall Plus[...] - flattened form
    Expr::FunctionCall { name, args } if name == "Plus" => {
      if args.is_empty() {
        return None;
      }
      let mut result = try_extract_complex_exact(&args[0])?;
      for arg in &args[1..] {
        let rhs = try_extract_complex_exact(arg)?;
        let ((an, ad_), (bn, bd_)) = result;
        let ((cn, cd), (dn, dd)) = rhs;
        let re_num = an.checked_mul(cd)? + cn.checked_mul(ad_)?;
        let re_den = ad_.checked_mul(cd)?;
        let im_num = bn.checked_mul(dd)? + dn.checked_mul(bd_)?;
        let im_den = bd_.checked_mul(dd)?;
        result = ((re_num, re_den), (im_num, im_den));
      }
      Some(result)
    }
    _ => None,
  }
}

/// An exact rational as a reduced `(numerator, denominator)` pair with a
/// positive denominator.
pub type BigRat = (BigInt, BigInt);

/// An exact complex number as its real and imaginary [`BigRat`] parts.
pub type BigComplex = (BigRat, BigRat);

fn big_rat(n: &BigInt, d: &BigInt) -> BigRat {
  rat_reduce_bigint(n, d)
}

pub(crate) fn big_rat_add(a: &BigRat, b: &BigRat) -> BigRat {
  big_rat(&(&a.0 * &b.1 + &b.0 * &a.1), &(&a.1 * &b.1))
}

pub(crate) fn big_rat_mul(a: &BigRat, b: &BigRat) -> BigRat {
  big_rat(&(&a.0 * &b.0), &(&a.1 * &b.1))
}

fn big_rat_neg(a: &BigRat) -> BigRat {
  (-&a.0, a.1.clone())
}

/// An Integer, BigInteger, or `Rational` of either as a [`BigRat`].
pub fn expr_to_big_rational(e: &Expr) -> Option<BigRat> {
  if let Some(n) = expr_to_bigint(e) {
    return Some((n, BigInt::from(1)));
  }
  match e {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      let d = expr_to_bigint(&args[1])?;
      if d.is_zero() {
        return None;
      }
      Some(big_rat(&expr_to_bigint(&args[0])?, &d))
    }
    _ => None,
  }
}

pub fn big_complex_mul(a: &BigComplex, b: &BigComplex) -> BigComplex {
  let ((ar, ai), (br, bi)) = (a, b);
  (
    big_rat_add(&big_rat_mul(ar, br), &big_rat_neg(&big_rat_mul(ai, bi))),
    big_rat_add(&big_rat_mul(ar, bi), &big_rat_mul(ai, br)),
  )
}

pub fn big_complex_add(a: &BigComplex, b: &BigComplex) -> BigComplex {
  (big_rat_add(&a.0, &b.0), big_rat_add(&a.1, &b.1))
}

/// `a / b`, or None when `b` is zero.
pub fn big_complex_div(a: &BigComplex, b: &BigComplex) -> Option<BigComplex> {
  let ((br, bi), conj) = (b, (b.0.clone(), big_rat_neg(&b.1)));
  let mag = big_rat_add(&big_rat_mul(br, br), &big_rat_mul(bi, bi));
  if mag.0.is_zero() {
    return None;
  }
  let inv_mag = (mag.1, mag.0);
  let num = big_complex_mul(a, &conj);
  Some((big_rat_mul(&num.0, &inv_mag), big_rat_mul(&num.1, &inv_mag)))
}

/// [`try_extract_complex_exact`] without the i128 limit: the parts of an
/// exact complex number whose integers may be arbitrarily large.
pub fn try_extract_complex_exact_big(expr: &Expr) -> Option<BigComplex> {
  let zero = || (BigInt::zero(), BigInt::from(1));
  let fold = |args: &[Expr], times: bool| -> Option<BigComplex> {
    let mut acc = try_extract_complex_exact_big(args.first()?)?;
    for arg in &args[1..] {
      let rhs = try_extract_complex_exact_big(arg)?;
      acc = if times {
        big_complex_mul(&acc, &rhs)
      } else {
        big_complex_add(&acc, &rhs)
      };
    }
    Some(acc)
  };
  match expr {
    Expr::Identifier(name) if name == "I" => {
      Some((zero(), (BigInt::from(1), BigInt::from(1))))
    }
    _ if expr_to_big_rational(expr).is_some() => {
      Some((expr_to_big_rational(expr)?, zero()))
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (re, im) = try_extract_complex_exact_big(operand)?;
      Some((big_rat_neg(&re), big_rat_neg(&im)))
    }
    Expr::BinaryOp { op, left, right } => {
      let l = try_extract_complex_exact_big(left)?;
      let r = try_extract_complex_exact_big(right)?;
      match op {
        BinaryOperator::Times => Some(big_complex_mul(&l, &r)),
        BinaryOperator::Plus => Some(big_complex_add(&l, &r)),
        BinaryOperator::Minus => {
          Some(big_complex_add(&l, &(big_rat_neg(&r.0), big_rat_neg(&r.1))))
        }
        _ => None,
      }
    }
    Expr::FunctionCall { name, args } if name == "Times" => fold(args, true),
    Expr::FunctionCall { name, args } if name == "Plus" => fold(args, false),
    _ => None,
  }
}

/// Whether `expr` is built only from numbers, `I`, `Rational`, `Plus`,
/// `Times` and negation, with at least one BigInteger among them: the only
/// shape [`try_extract_complex_exact_beyond_i128`] can succeed on. Stops at
/// the first leaf that is not a number, so a large symbolic expression costs
/// next to nothing — this runs for every Head/pattern check.
fn numeric_with_big_integer(expr: &Expr) -> bool {
  fn walk(e: &Expr, big: &mut bool) -> bool {
    match e {
      Expr::BigInteger(_) => {
        *big = true;
        true
      }
      Expr::Integer(_) => true,
      Expr::Identifier(name) => name == "I",
      Expr::UnaryOp { operand, .. } => walk(operand, big),
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
        left,
        right,
      } => walk(left, big) && walk(right, big),
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Plus" | "Times" | "Rational") =>
      {
        args.iter().all(|a| walk(a, big))
      }
      _ => false,
    }
  }
  let mut big = false;
  walk(expr, &mut big) && big
}

/// A non-real exact complex number with a part past i128, the case
/// [`try_extract_complex_exact`] cannot represent. Cheap to call on
/// anything: the BigInt extraction only runs when a BigInteger is present.
pub fn try_extract_complex_exact_beyond_i128(
  expr: &Expr,
) -> Option<BigComplex> {
  if !numeric_with_big_integer(expr) {
    return None;
  }
  try_extract_complex_exact_big(expr).filter(|(_, im)| !im.0.is_zero())
}

/// The canonical expression for an exact complex number with big parts; the
/// same shape [`complex_rational_to_expr`] builds for i128 parts.
pub fn big_complex_to_expr(c: &BigComplex) -> Expr {
  use num_traits::ToPrimitive;
  let ((rn, rd), (in_, id)) = c;
  if let (Some(rn), Some(rd), Some(in_), Some(id)) =
    (rn.to_i128(), rd.to_i128(), in_.to_i128(), id.to_i128())
  {
    return complex_rational_to_expr(rn, rd, in_, id);
  }
  let real_part = make_rational_expr(rn, rd);
  if in_.is_zero() {
    return real_part;
  }
  let imag_term = times(vec![make_rational_expr(in_, id), id_expr("I")]);
  if rn.is_zero() {
    imag_term
  } else {
    plus(vec![real_part, imag_term])
  }
}

/// Like [`try_eval_to_f64`], but also accepts a machine `Complex[re, im]`
/// whose imaginary part is zero, or no more than rounding noise beside the
/// real part, as the real number `re`. Scoped to samplers — a plot's
/// per-point evaluator, say — where an expression that is mathematically
/// real (a `SphericalHarmonicY` combination whose imaginary parts cancel,
/// `Exp[Log[x]]` at a negative `x`) can still evaluate through complex
/// intermediates and come out in that shape. `try_eval_to_f64` itself stays
/// strict: many callers rely on it rejecting a genuine `Complex[…]`.
///
/// The noise is measured against the real part alone, so that a complex
/// value of tiny magnitude (`1.*^-20 (1 + I)`) is not taken for a real one.
pub fn try_eval_to_f64_lenient(expr: &Expr) -> Option<f64> {
  if let Some(v) = try_eval_to_f64(expr) {
    return Some(v);
  }
  let (re, im) = try_extract_complex_float(expr)?;
  (im.abs() <= IMAGINARY_NOISE * re.abs()).then_some(re)
}

/// The largest imaginary part, relative to the real one, that
/// [`try_eval_to_f64_lenient`] takes for rounding noise.
const IMAGINARY_NOISE: f64 = 1e-10;

/// True when `e` is a machine complex number `re + im*I` with an inexact
/// imaginary part, including a `0.` one (`-2.2 + 0.*I`), which
/// `try_extract_complex_float` alone cannot tell from a plain real.
pub fn has_inexact_imag_term(e: &Expr) -> bool {
  fn is_real_times_i(e: &Expr) -> bool {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        matches!(**left, Expr::Real(_))
          && matches!(&**right, Expr::Identifier(n) if n == "I")
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        matches!(args.as_slice(),
          [Expr::Real(_), Expr::Identifier(n)] if n == "I")
      }
      _ => false,
    }
  }
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } => is_real_times_i(left) || is_real_times_i(right),
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().any(is_real_times_i)
    }
    _ => false,
  }
}

/// The parts of a machine complex number: an inexact value with an
/// imaginary term, including a zero one (`Complex[1., 0.]`, which is
/// `1. + 0.*I`). `None` for real and exact values.
pub fn machine_complex_parts(expr: &Expr) -> Option<(f64, f64)> {
  if !contains_inexact_real(expr) {
    return None;
  }
  let (re, im) = try_extract_complex_float(expr)?;
  (im != 0.0 || has_inexact_imag_term(expr)).then_some((re, im))
}

/// A machine complex result: both parts stay, so a zero imaginary part shows
/// as `re + 0.*I` and a unit imaginary number as `0. + 1.*I`, not `I`.
pub fn machine_complex_result(re: f64, im: f64) -> Expr {
  if re.is_nan() || im.is_nan() {
    return id_expr("Indeterminate");
  }
  if re.is_finite() && im.is_finite() {
    machine_complex_expr(re, im)
  } else {
    build_complex_float_expr(re, im)
  }
}

/// The expression `Complex[re, im]` evaluates to for machine numbers, built
/// directly rather than through the evaluator: both parts are kept, also
/// when one is zero (`0. + 1.*I`, `2. + 0.*I`).
pub fn machine_complex_expr(re: f64, im: f64) -> Expr {
  // A part that is not finite takes the evaluator's own path.
  if !(re.is_finite() && im.is_finite()) {
    return crate::evaluator::evaluate_function_call_ast(
      "Complex",
      &[Expr::Real(re), Expr::Real(im)],
    )
    .unwrap_or(Expr::Real(f64::NAN));
  }
  // A zero imaginary part is written as a plain zero, and so is a zero real
  // part beside it.
  let (re, im) = if im == 0.0 {
    (if re == 0.0 { 0.0 } else { re }, 0.0)
  } else {
    (re, im)
  };
  let imaginary = crate::helpers::call(
    "Times",
    vec![Expr::Real(im), Expr::Identifier("I".to_string())],
  );
  crate::helpers::call("Plus", vec![Expr::Real(re), imaginary])
}

/// Try to extract float complex parts (re, im) from an expression.
/// Returns Some((re, im)) if the expression contains float components with I.
pub fn try_extract_complex_float(expr: &Expr) -> Option<(f64, f64)> {
  match expr {
    Expr::Identifier(name) | Expr::Constant(name) if name == "I" => {
      Some((0.0, 1.0))
    }
    Expr::Integer(n) => Some((*n as f64, 0.0)),
    Expr::BigInteger(n) => {
      Some((big_rational_to_f64(n, &BigInt::from(1))?, 0.0))
    }
    Expr::Real(f) => Some((*f, 0.0)),
    Expr::BigFloat(digits, _) => Some((
      crate::functions::math_ast::bigfloat_digits_to_f64(digits)?,
      0.0,
    )),
    // `Pi`/`E` surface as `Expr::Constant` when built directly but as a
    // plain `Expr::Identifier` when they arrive via a symbolic reciprocal
    // like `Power[Pi, -1]` from dividing by `2 Pi I` — both must extract
    // the same way, or this fast complex-multiply path silently bails out
    // (via the `?` below) and falls through to a slower symbolic route.
    Expr::Constant(name) | Expr::Identifier(name)
      if name == "Pi" || name == "E" =>
    {
      Some((
        match name.as_str() {
          "Pi" => std::f64::consts::PI,
          "E" => std::f64::consts::E,
          _ => unreachable!(),
        },
        0.0,
      ))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) => {
          Some((*n as f64 / *d as f64, 0.0))
        }
        // Parts past i128 (the coefficients of an exact Cardano root).
        (n, d) => Some((
          big_rational_to_f64(
            &crate::functions::math_ast::expr_to_bigint(n)?,
            &crate::functions::math_ast::expr_to_bigint(d)?,
          )?,
          0.0,
        )),
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (re, im) = try_extract_complex_float(operand)?;
      Some((-re, -im))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let (a, b) = try_extract_complex_float(left)?;
      let (c, d) = try_extract_complex_float(right)?;
      Some((a * c - b * d, a * d + b * c))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let (a, b) = try_extract_complex_float(left)?;
      let (c, d) = try_extract_complex_float(right)?;
      Some((a + c, b + d))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      let (a, b) = try_extract_complex_float(left)?;
      let (c, d) = try_extract_complex_float(right)?;
      Some((a - c, b - d))
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      if args.is_empty() {
        return None;
      }
      let mut result = try_extract_complex_float(&args[0])?;
      for arg in &args[1..] {
        let (c, d) = try_extract_complex_float(arg)?;
        let (a, b) = result;
        result = (a * c - b * d, a * d + b * c);
      }
      Some(result)
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      if args.is_empty() {
        return None;
      }
      let mut result = try_extract_complex_float(&args[0])?;
      for arg in &args[1..] {
        let (c, d) = try_extract_complex_float(arg)?;
        result = (result.0 + c, result.1 + d);
      }
      Some(result)
    }
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      Some((try_eval_to_f64(&args[0])?, try_eval_to_f64(&args[1])?))
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      let (br, bi) = try_extract_complex_float(&args[0])?;
      let (er, ei) = try_extract_complex_float(&args[1])?;
      Some(crate::functions::polynomial_ast::solve::complex_pow(
        br, bi, er, ei,
      ))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let (br, bi) = try_extract_complex_float(left)?;
      let (er, ei) = try_extract_complex_float(right)?;
      Some(crate::functions::polynomial_ast::solve::complex_pow(
        br, bi, er, ei,
      ))
    }
    // Any other exact real-valued numeric function (`Log[39]`, `Sin[1]`,
    // `ArcTan[2]`) contributes its machine value, so `(2. + I) Log[2]`
    // collapses to one machine complex number like `(2. + I) Pi` does.
    Expr::FunctionCall { .. } => try_eval_to_f64(expr)
      .filter(|v| v.is_finite())
      .map(|v| (v, 0.0)),
    _ => None,
  }
}

/// Build a complex number expression from float parts.
pub fn build_complex_float_expr(re: f64, im: f64) -> Expr {
  if re.is_nan() || im.is_nan() {
    return id_expr("Indeterminate");
  }
  let i_expr = id_expr("I");
  let im_abs = im.abs();

  if im == 0.0 {
    return num_to_expr(re);
  }

  if re == 0.0 {
    let im_term = if im_abs == 1.0 {
      i_expr
    } else {
      times2(Expr::Real(im_abs), i_expr)
    };
    if im > 0.0 { im_term } else { neg1(im_term) }
  } else {
    // A machine-complex result keeps its Real head even for an integral real
    // part: wolframscript prints (1.5 + 2.5 I)^2 as -4. + 7.5*I, not -4 + 7.5*I,
    // and a unit imaginary part as 2.5 - 1.*I, not 2.5 - I.
    let im_term = times2(Expr::Real(im_abs), i_expr);
    let re_expr = Expr::Real(re);
    if im > 0.0 {
      plus2(re_expr, im_term)
    } else {
      minus2(re_expr, im_term)
    }
  }
}

/// Like `build_complex_float_expr` but always shows the real part as `Real(0.)`
/// when it's zero. Matches wolframscript's NRoots/N output that prints e.g.
/// `0. + 1.*I` rather than just `I` for pure imaginary numerics.
pub fn build_complex_float_expr_keep_real(re: f64, im: f64) -> Expr {
  if re.is_nan() || im.is_nan() {
    return id_expr("Indeterminate");
  }
  let i_expr = id_expr("I");
  let im_abs = im.abs();
  // Always materialize the coefficient as `Real * I` so the |coeff|==1 case
  // prints as `1.*I` rather than bare `I` — wolframscript's numeric form.
  let im_term = times2(Expr::Real(im_abs), i_expr);
  let re_expr = Expr::Real(re);
  if im >= 0.0 {
    plus2(re_expr, im_term)
  } else {
    minus2(re_expr, im_term)
  }
}

/// Build a complex number expression from exact rational parts.
/// Handles special cases: 0 + bi = bi, a + 0i = a, coefficient ±1 elision, etc.
pub fn build_complex_expr(
  re_num: i128,
  re_den: i128,
  im_num: i128,
  im_den: i128,
) -> Expr {
  let re = make_rational(re_num, re_den);
  if im_num == 0 {
    return re; // Pure real
  }

  let (in_s, id_s) = rat_reduce(im_num, im_den);
  let i_expr = id_expr("I");

  // Build the imaginary term with correct sign handling
  let im_abs_num = in_s.abs();
  let im_positive = in_s > 0;

  // Build |im| * I
  let im_term = if im_abs_num == 1 && id_s == 1 {
    i_expr
  } else {
    let coeff = make_rational(im_abs_num, id_s);
    times2(coeff, i_expr)
  };

  // Check if real part is zero
  if re_num == 0 {
    // Pure imaginary
    return if im_positive {
      im_term
    } else if im_abs_num == 1 && id_s == 1 {
      // -I
      neg1(im_term)
    } else {
      // -n*I: build Times[-n, I] directly
      let coeff = make_rational(-im_abs_num, id_s);
      times2(coeff, id_expr("I"))
    };
  }

  // Build re ± im*I
  if im_positive {
    plus2(re, im_term)
  } else {
    minus2(re, im_term)
  }
}

/// Try to extract complex parts as (re: f64, im: f64) from an expression.
/// Handles Real, Integer, I, Plus, Times, Minus, Complex, and FunctionCall variants.
pub fn try_extract_complex_f64(expr: &Expr) -> Option<(f64, f64)> {
  match expr {
    Expr::Identifier(name) if name == "I" => Some((0.0, 1.0)),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (r, i) = try_extract_complex_f64(operand)?;
      Some((-r, -i))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let (ar, ai) = try_extract_complex_f64(left)?;
      let (br, bi) = try_extract_complex_f64(right)?;
      Some((ar * br - ai * bi, ar * bi + ai * br))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let (ar, ai) = try_extract_complex_f64(left)?;
      let (br, bi) = try_extract_complex_f64(right)?;
      Some((ar + br, ai + bi))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      let (ar, ai) = try_extract_complex_f64(left)?;
      let (br, bi) = try_extract_complex_f64(right)?;
      Some((ar - br, ai - bi))
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut re = 0.0;
      let mut im = 0.0;
      for arg in args {
        let (r, i) = try_extract_complex_f64(arg)?;
        re += r;
        im += i;
      }
      Some((re, im))
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut re = 1.0;
      let mut im = 0.0;
      for arg in args {
        let (r, i) = try_extract_complex_f64(arg)?;
        let new_re = re * r - im * i;
        let new_im = re * i + im * r;
        re = new_re;
        im = new_im;
      }
      Some((re, im))
    }
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      let r = try_eval_to_f64(&args[0])?;
      let i = try_eval_to_f64(&args[1])?;
      Some((r, i))
    }
    _ => {
      // Try as pure real
      let v = try_eval_to_f64(expr)?;
      Some((v, 0.0))
    }
  }
}

/// Log of the gamma function using Lanczos approximation.
pub fn ln_gamma(x: f64) -> f64 {
  if x < 0.5 {
    let pi = std::f64::consts::PI;
    (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x)
  } else {
    let x = x - 1.0;
    let g = 7.0;
    let c = [
      0.999_999_999_999_809_9,
      676.5203681218851,
      -1259.1392167224028,
      771.323_428_777_653_1,
      -176.615_029_162_140_6,
      12.507343278686905,
      -0.13857109526572012,
      9.984_369_578_019_572e-6,
      1.5056327351493116e-7,
    ];
    let mut sum = c[0];
    for (i, &ci) in c.iter().enumerate().skip(1) {
      sum += ci / (x + i as f64);
    }
    let t = x + g + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + sum.ln()
  }
}

/// Regularized incomplete beta function I_x(a, b) using continued fraction (Lentz's method).
/// Returns the value of the regularized incomplete beta function.
pub fn regularized_beta_inc(x: f64, a: f64, b: f64) -> f64 {
  if x <= 0.0 {
    return 0.0;
  }
  if x >= 1.0 {
    return 1.0;
  }
  // Use symmetry relation when x > (a+1)/(a+b+2) for better convergence
  if x > (a + 1.0) / (a + b + 2.0) {
    return 1.0 - regularized_beta_inc(1.0 - x, b, a);
  }
  // Compute the log of the prefix: x^a * (1-x)^b / (a * B(a,b))
  let log_prefix = a * x.ln() + b * (1.0 - x).ln() - ln_gamma(a) - ln_gamma(b)
    + ln_gamma(a + b)
    - a.ln();
  let prefix = log_prefix.exp();
  // Continued fraction using Lentz's method
  let mut c = 1.0;
  let mut f;
  let mut d = 1.0 - (a + b) * x / (a + 1.0);
  if d.abs() < 1e-30 {
    d = 1e-30;
  }
  d = 1.0 / d;
  f = d;
  for m in 1..=200 {
    let m_f64 = m as f64;
    // Even step: d_{2m}
    let numerator_even =
      m_f64 * (b - m_f64) * x / ((a + 2.0 * m_f64 - 1.0) * (a + 2.0 * m_f64));
    d = 1.0 + numerator_even * d;
    if d.abs() < 1e-30 {
      d = 1e-30;
    }
    c = 1.0 + numerator_even / c;
    if c.abs() < 1e-30 {
      c = 1e-30;
    }
    d = 1.0 / d;
    f *= c * d;
    // Odd step: d_{2m+1}
    let numerator_odd = -(a + m_f64) * (a + b + m_f64) * x
      / ((a + 2.0 * m_f64) * (a + 2.0 * m_f64 + 1.0));
    d = 1.0 + numerator_odd * d;
    if d.abs() < 1e-30 {
      d = 1e-30;
    }
    c = 1.0 + numerator_odd / c;
    if c.abs() < 1e-30 {
      c = 1e-30;
    }
    d = 1.0 / d;
    let delta = c * d;
    f *= delta;
    if (delta - 1.0).abs() < 1e-15 {
      break;
    }
  }
  prefix * f
}

/// Check if an expression contains Infinity (used for Abs)
pub fn contains_infinity(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(name)
      if name == "Infinity" || name == "ComplexInfinity" =>
    {
      true
    }
    Expr::UnaryOp { operand, .. } => contains_infinity(operand),
    Expr::BinaryOp { left, right, .. } => {
      contains_infinity(left) || contains_infinity(right)
    }
    Expr::FunctionCall { name, args } if name == "Times" || name == "Plus" => {
      args.iter().any(contains_infinity)
    }
    Expr::FunctionCall { name, args }
      if name == "DirectedInfinity" && !args.is_empty() =>
    {
      true
    }
    _ => false,
  }
}

/// Check if an expression contains any float (Real or BigFloat) values.
pub fn contains_float(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::BinaryOp { left, right, .. } => {
      contains_float(left) || contains_float(right)
    }
    Expr::UnaryOp { operand, .. } => contains_float(operand),
    Expr::FunctionCall { args, .. } => args.iter().any(contains_float),
    Expr::List(items) => items.iter().any(contains_float),
    _ => false,
  }
}

/// Extract f64 from various numeric expression types
pub fn expr_to_f64(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Real(f) => Some(*f),
    Expr::Integer(n) => Some(*n as f64),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
        Some(*p as f64 / *q as f64)
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Whether `expr` contains a `FunctionCall` with the given head anywhere.
pub fn expr_contains_head(expr: &Expr, head: &str) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      name == head || args.iter().any(|a| expr_contains_head(a, head))
    }
    Expr::BinaryOp { left, right, .. } => {
      expr_contains_head(left, head) || expr_contains_head(right, head)
    }
    Expr::UnaryOp { operand, .. } => expr_contains_head(operand, head),
    Expr::List(items) => items.iter().any(|a| expr_contains_head(a, head)),
    Expr::CurriedCall { func, args } => {
      expr_contains_head(func, head)
        || args.iter().any(|a| expr_contains_head(a, head))
    }
    // Rules, comparisons, associations, …: their parts.
    _ => crate::syntax::expr_children(expr)
      .iter()
      .any(|c| expr_contains_head(c, head)),
  }
}

/// Parts of a machine-complex value in one of the two shapes the arithmetic
/// produces: the infix `re ± coeff*I` that [`build_complex_float_expr`]
/// builds, or the `Plus[re, Times[im, I]]` call the general `Plus` path
/// normalizes to. Anything else, including exact `I` or a zero real part,
/// is `None`. A zero imaginary part (`0.001 + 0.*I`) is accepted.
pub fn machine_complex_shape(expr: &Expr) -> Option<(f64, f64)> {
  machine_complex_shape_any_real(expr).filter(|(re, _)| *re != 0.0)
}

/// [`machine_complex_shape`] that also takes a zero real part
/// (`0. + 0.*I`, `0. + 2.5*I`).
pub fn machine_complex_shape_any_real(expr: &Expr) -> Option<(f64, f64)> {
  let (infix, sign, re_e, im_e): (bool, f64, &Expr, &Expr) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => (true, 1.0, left, right),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => (true, -1.0, left, right),
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() == 2 => {
      (false, 1.0, &args[0], &args[1])
    }
    _ => return None,
  };
  let Expr::Real(re) = re_e else {
    return None;
  };
  let (coeff, unit): (&Expr, &Expr) = match im_e {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => (left, right),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  let (Expr::Real(im), Expr::Identifier(i)) = (coeff, unit) else {
    return None;
  };
  if i != "I" || (infix && *im < 0.0) || !re.is_finite() || !im.is_finite() {
    return None;
  }
  Some((*re, sign * *im))
}

/// [`machine_complex_shape`] restricted to a non-zero imaginary part.
pub fn canonical_machine_complex(expr: &Expr) -> Option<(f64, f64)> {
  machine_complex_shape(expr).filter(|(_, im)| *im != 0.0)
}

/// Whether `expr` is a machine-complex number already in the
/// `Plus[re, Times[im, I]]` form evaluation leaves it in.
pub fn is_normalized_machine_complex(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { .. })
    && machine_complex_shape(expr).is_some()
}

/// [`machine_complex_shape_any_real`] without the negative zeros, which the
/// general `Plus` path may still fold away (`-0. + 0.*I`).
pub fn signed_machine_complex_shape(expr: &Expr) -> Option<(f64, f64)> {
  let negative_zero = |x: f64| x == 0.0 && x.is_sign_negative();
  machine_complex_shape_any_real(expr)
    .filter(|(re, im)| !negative_zero(*re) && !negative_zero(*im))
}

/// The `Plus[re, Times[im, I]]` form the general `Plus` path leaves a
/// machine-complex sum in.
pub fn normalized_machine_complex(re: f64, im: f64) -> Expr {
  plus(vec![
    Expr::Real(re),
    times(vec![Expr::Real(im), id_expr("I")]),
  ])
}

/// Direct IEEE evaluation of `l op r` when at least one operand is a
/// canonical machine-complex number and the other a Real, small Integer or
/// machine-complex number, skipping the symbolic Plus/Times/Power
/// machinery (which costs ~100k instructions per operation and made
/// complex-iteration loops such as Julia sets unusably slow). Results use
/// the same formulas as the general path; anything that would degenerate
/// (a zero or non-finite part, unsupported operand mix) returns `None` so
/// the general path decides.
pub fn fast_machine_complex_binop(
  op: BinaryOperator,
  l: &Expr,
  r: &Expr,
) -> Option<Expr> {
  enum Operand {
    Real(f64),
    Complex(f64, f64),
    /// `x + 0.*I`: only a Divide numerator takes it (as `x`); the general
    /// path is inconsistent for it elsewhere, so it is left to that path.
    ZeroImag(f64),
    ExactI,
  }
  fn classify(e: &Expr) -> Option<Operand> {
    match e {
      Expr::Real(x) if x.is_finite() => Some(Operand::Real(*x)),
      Expr::Integer(n) if n.unsigned_abs() < (1u128 << 53) => {
        Some(Operand::Real(*n as f64))
      }
      Expr::Identifier(i) if i == "I" => Some(Operand::ExactI),
      _ => machine_complex_shape(e).map(|(a, b)| {
        if b == 0.0 {
          Operand::ZeroImag(a)
        } else {
          Operand::Complex(a, b)
        }
      }),
    }
  }
  // A positive machine-size base to a machine-complex power is
  // `exp(w log z)`, as the general `Power` path computes it.
  if matches!(op, BinaryOperator::Power)
    && let Some(base) = match l {
      Expr::Real(x) if *x > 0.0 && *x != 1.0 && x.is_finite() => Some(*x),
      Expr::Integer(n) if *n >= 2 && *n < (1i128 << 53) => Some(*n as f64),
      _ => None,
    }
    && let Some((c, d)) = machine_complex_shape_any_real(r)
  {
    let (re, im) = super::machine_complex_powf(base, 0.0, c, d);
    return (re.is_finite() && im.is_finite())
      .then(|| machine_complex_result(re, im));
  }
  let lo = classify(l)?;
  let ro = classify(r)?;
  let parts = |o: &Operand| match o {
    Operand::Real(x) => (*x, 0.0),
    Operand::Complex(a, b) => (*a, *b),
    Operand::ZeroImag(x) => (*x, 0.0),
    Operand::ExactI => (0.0, 1.0),
  };
  let is_cx = |o: &Operand| matches!(o, Operand::Complex(..));
  let ((a, b), (c, d)) = (parts(&lo), parts(&ro));
  // A product of two machine-complex numbers (a zero imaginary part
  // included) keeps both parts whatever they come out as:
  // `(1. + 2. I) (1. - 2. I)` is `5. + 0.*I`, and an exact `0` factor gives
  // the machine complex zero.
  if matches!(op, BinaryOperator::Times) {
    let complex_like =
      |o: &Operand| matches!(o, Operand::Complex(..) | Operand::ZeroImag(_));
    let exact_zero = |e: &Expr| matches!(e, Expr::Integer(0));
    let exact_one = |e: &Expr| matches!(e, Expr::Integer(1));
    // An exact `1` leaves the other factor as it is.
    if exact_one(l) && complex_like(&ro) {
      return Some(r.clone());
    }
    if exact_one(r) && complex_like(&lo) {
      return Some(l.clone());
    }
    let product = if complex_like(&lo) && complex_like(&ro) {
      Some((a * c - b * d, a * d + b * c))
    } else if (exact_zero(l) && complex_like(&ro))
      || (exact_zero(r) && complex_like(&lo))
    {
      Some((0.0, 0.0))
    } else {
      None
    };
    if let Some((re, im)) = product {
      let negative_zero = |x: f64| x == 0.0 && x.is_sign_negative();
      if !re.is_finite()
        || !im.is_finite()
        || negative_zero(re)
        || negative_zero(im)
      {
        return None;
      }
      return Some(build_complex_float_expr_keep_real(re, im));
    }
  }
  if !is_cx(&lo) && !is_cx(&ro) {
    return None;
  }
  if !matches!(op, BinaryOperator::Divide)
    && (matches!(lo, Operand::ZeroImag(_))
      || matches!(ro, Operand::ZeroImag(_)))
  {
    return None;
  }
  let (re, im) = match op {
    BinaryOperator::Plus => (a + c, b + d),
    BinaryOperator::Minus => (a - c, b - d),
    BinaryOperator::Times => match (&lo, &ro) {
      (Operand::Real(x), Operand::Complex(p, q))
      | (Operand::Complex(p, q), Operand::Real(x)) => (x * p, x * q),
      _ => return None,
    },
    BinaryOperator::Divide => match (&lo, &ro) {
      (Operand::Real(x) | Operand::ZeroImag(x), Operand::Complex(p, q)) => {
        let (rc, rd) = wolfram_powi_complex(*p, *q, -1);
        (x * rc, x * rd)
      }
      // A complex quotient is the product with the reciprocal (`z/z`
      // cancels in the general path instead).
      (Operand::Complex(..), Operand::Complex(p, q)) if (a, b) != (*p, *q) => {
        let (rc, rd) = wolfram_powi_complex(*p, *q, -1);
        (a * rc - b * rd, a * rd + b * rc)
      }
      _ => return None,
    },
    BinaryOperator::Power => match (&lo, r) {
      (Operand::Complex(p, q), Expr::Integer(n)) if *n != 0 && *n != 1 => {
        wolfram_powi_complex(*p, *q, *n)
      }
      _ => return None,
    },
    _ => return None,
  };
  if re == 0.0 || im == 0.0 || !re.is_finite() || !im.is_finite() {
    return None;
  }
  Some(
    if matches!(op, BinaryOperator::Plus | BinaryOperator::Minus) {
      normalized_machine_complex(re, im)
    } else {
      build_complex_float_expr(re, im)
    },
  )
}

#[cfg(test)]
mod rational_machine_rounding_tests {
  use super::*;

  #[test]
  fn rational_rounds_once_with_ties_to_even() {
    let denominator = BigInt::from(1) << 53usize;
    for (offset, bits) in [(1, 1.0f64.to_bits()), (3, 1.0f64.to_bits() + 2)] {
      let numerator = &denominator + offset;
      assert_eq!(
        big_rational_to_f64(&numerator, &denominator)
          .unwrap()
          .to_bits(),
        bits
      );
      assert_eq!(
        big_rational_to_f64(&(-numerator), &denominator)
          .unwrap()
          .to_bits(),
        bits | (1u64 << 63)
      );
    }
    let denominator = BigInt::from(1) << 54usize;
    assert_eq!(
      big_rational_to_f64(&(&denominator + 3), &denominator)
        .unwrap()
        .to_bits(),
      1.0f64.to_bits() + 1
    );
  }

  #[test]
  fn rational_rounds_at_subnormal_and_overflow_boundaries() {
    let denominator = BigInt::from(1) << 1075usize;
    assert_eq!(
      big_rational_to_f64(&BigInt::from(1), &denominator)
        .unwrap()
        .to_bits(),
      0
    );
    assert_eq!(
      big_rational_to_f64(&BigInt::from(3), &denominator)
        .unwrap()
        .to_bits(),
      2
    );
    let normal_boundary = (BigInt::from(1) << 53usize) - 1;
    assert_eq!(
      big_rational_to_f64(&normal_boundary, &denominator)
        .unwrap()
        .to_bits(),
      1u64 << 52
    );
    let largest = ((BigInt::from(1) << 53usize) - 1) << 971usize;
    assert_eq!(
      big_rational_to_f64(&largest, &BigInt::from(1)),
      Some(f64::MAX)
    );
    let overflow = ((BigInt::from(1) << 54usize) - 1) << 970usize;
    assert_eq!(
      big_rational_to_f64(&overflow, &BigInt::from(1)),
      Some(f64::INFINITY)
    );
    let huge = BigInt::from(10).pow(400);
    assert_eq!(big_rational_to_f64(&huge, &(&huge / 10)), Some(10.0));
  }
}
