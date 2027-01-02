use super::*;
use crate::functions::math_ast::bigfloat_fast::FastTranscendental;
use num_traits::{Signed, Zero};
use std::cell::RefCell;

/// The primes below `limit`, by the sieve of Eratosthenes.
fn primes_below(limit: usize) -> Vec<u64> {
  let mut composite = vec![false; limit.max(2)];
  let mut primes = Vec::new();
  for i in 2..limit {
    if !composite[i] {
      primes.push(i as u64);
      let mut j = i * i;
      while j < limit {
        composite[j] = true;
        j += i;
      }
    }
  }
  primes
}

/// Walk the primes up to `limit` segment by segment (a segmented sieve, so
/// memory stays small), calling `visit` with each until it returns false.
fn for_each_prime_up_to(limit: u64, mut visit: impl FnMut(u64) -> bool) {
  if limit < 2 {
    return;
  }
  let root = ((limit as f64).sqrt() as u64 + 1) as usize;
  let base = primes_below(root + 1);
  const SEGMENT: u64 = 1 << 18;
  let mut low = 2u64;
  let mut sieve = vec![true; SEGMENT as usize];
  while low <= limit {
    let high = (low + SEGMENT - 1).min(limit);
    let len = (high - low + 1) as usize;
    sieve[..len].iter_mut().for_each(|v| *v = true);
    for &p in &base {
      if p * p > high {
        break;
      }
      let mut start = (low.div_ceil(p) * p).max(p * p);
      while start <= high {
        sieve[(start - low) as usize] = false;
        start += p;
      }
    }
    for (offset, &is_prime) in sieve[..len].iter().enumerate() {
      if is_prime && !visit(low + offset as u64) {
        return;
      }
    }
    low = high + 1;
  }
}

/// Above this, prime counting switches from sieving to Lucy's method.
const LUCY_THRESHOLD: u64 = 10_000_000;
/// Lucy's method keeps two `sqrt(n)`-sized tables and runs in O(n^(3/4));
/// beyond this bound neither its memory nor its time is reasonable.
const LUCY_LIMIT: u64 = 100_000_000_000_000;

/// Integer square root (floor).
fn isqrt_u64(n: u64) -> u64 {
  let mut r = (n as f64).sqrt() as u64;
  while r * r > n {
    r -= 1;
  }
  while (r + 1) * (r + 1) <= n {
    r += 1;
  }
  r
}

/// pi(n) by Lucy_Hedgehog's method: S(v) counts the integers in 2..=v not
/// yet crossed off, for every v of the form n / k, and each prime p
/// up to sqrt(n) updates S(v) -= S(v / p) - S(p - 1) for v >= p^2. Time
/// O(n^(3/4)), memory O(sqrt(n)).
fn lucy_prime_pi(n: u64) -> u64 {
  if n < 2 {
    return 0;
  }
  let r = isqrt_u64(n) as usize;
  // small[v] = S(v) for v <= r; large[k] = S(n / k) for k <= r.
  let mut small: Vec<u64> =
    (0..=r as u64).map(|v| v.saturating_sub(1)).collect();
  let mut large: Vec<u64> = (0..=r as u64)
    .map(|k| n.checked_div(k).map_or(0, |q| q - 1))
    .collect();
  for p in 2..=r {
    if small[p] == small[p - 1] {
      continue; // p is composite
    }
    let sp = small[p - 1];
    let p2 = (p as u64) * (p as u64);
    // Large values n / k with n / k >= p^2, i.e. k <= n / p^2.
    let kmax = ((n / p2) as usize).min(r);
    for k in 1..=kmax {
      let d = k * p;
      let v = if d <= r {
        large[d]
      } else {
        small[(n / d as u64) as usize]
      };
      large[k] -= v - sp;
    }
    // Small values v in p^2..=r.
    if p2 <= r as u64 {
      for v in (p2 as usize..=r).rev() {
        small[v] -= small[v / p] - sp;
      }
    }
  }
  large[1]
}

/// The number of primes up to `n`.
fn prime_count(n: i128) -> i128 {
  if n < 2 {
    return 0;
  }
  if n >= LUCY_THRESHOLD as i128 && n <= LUCY_LIMIT as i128 {
    return lucy_prime_pi(n as u64) as i128;
  }
  let mut count = 0i128;
  for_each_prime_up_to(n as u64, |_| {
    count += 1;
    true
  });
  count
}

thread_local! {
  /// The first primes, kept between calls so `Table[Prime[k], {k, n}]`
  /// sieves once.
  static SMALL_PRIMES: std::cell::RefCell<Vec<u64>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

/// The logarithmic integral li(x) for x > 1 (Ramanujan's series).
fn log_integral(x: f64) -> f64 {
  let l = x.ln();
  let mut sum = 0.0;
  let mut term = 1.0; // (-1)^(k-1) l^k / (k! 2^(k-1)), built incrementally
  let mut inner = 0.0; // Sum_{j=0}^{floor((k-1)/2)} 1/(2j+1)
  for k in 1..200 {
    term *= if k == 1 { l } else { -l / (k as f64 * 2.0) };
    if (k - 1) % 2 == 0 {
      inner += 1.0 / (k as f64);
    }
    let add = term * inner;
    sum += add;
    if add.abs() < 1e-17 * sum.abs() {
      break;
    }
  }
  std::f64::consts::EULER_GAMMA + l.ln() + x.sqrt() * sum
}

/// The primes in `lo..=hi` (a segmented sieve over that window).
fn primes_in_window(lo: u64, hi: u64) -> Vec<u64> {
  let lo = lo.max(2);
  if hi < lo {
    return Vec::new();
  }
  let base = primes_below(isqrt_u64(hi) as usize + 2);
  let mut is_prime = vec![true; (hi - lo + 1) as usize];
  for &p in &base {
    if p * p > hi {
      break;
    }
    let mut m = (lo.div_ceil(p) * p).max(p * p);
    while m <= hi {
      is_prime[(m - lo) as usize] = false;
      m += p;
    }
  }
  is_prime
    .iter()
    .enumerate()
    .filter(|(_, b)| **b)
    .map(|(i, _)| lo + i as u64)
    .collect()
}

/// The n-th prime for large n: count the primes up to an estimate
/// li^(-1)(n) with Lucy's method, then sieve the short window between the
/// estimate and the target.
fn nth_prime_by_counting(n: u64) -> u64 {
  // Newton iteration for li(x) = n, from x = n ln n.
  let nf = n as f64;
  let mut x = nf * nf.ln();
  for _ in 0..50 {
    let step = (log_integral(x) - nf) * x.ln();
    x -= step;
    if step.abs() < 1.0 {
      break;
    }
  }
  let mut pivot = x.max(2.0) as u64;
  let mut count = lucy_prime_pi(pivot);
  const WINDOW: u64 = 1 << 22;
  if count >= n {
    // Walk down: the n-th prime is at or below the pivot.
    loop {
      let lo = pivot.saturating_sub(WINDOW - 1).max(2);
      let primes = primes_in_window(lo, pivot);
      let c = primes.len() as u64;
      if count - c < n {
        return primes[(n - (count - c) - 1) as usize];
      }
      count -= c;
      pivot = lo - 1;
    }
  }
  loop {
    let primes = primes_in_window(pivot + 1, pivot + WINDOW);
    let c = primes.len() as u64;
    if count + c >= n {
      return primes[(n - count - 1) as usize];
    }
    count += c;
    pivot += WINDOW;
  }
}

/// The `n`-th prime (`n >= 1`).
fn nth_prime(n: i128) -> i128 {
  if n <= 0 {
    return 0;
  }
  // An upper bound for p_n (Rosser): n (ln n + ln ln n) for n >= 6.
  let nf = n as f64;
  let bound = if n < 6 {
    15.0
  } else {
    nf * (nf.ln() + nf.ln().ln()) + 3.0
  } as u64;
  const CACHE_LIMIT: u64 = 50_000_000;
  if bound <= CACHE_LIMIT {
    return SMALL_PRIMES.with(|cache| {
      let mut cache = cache.borrow_mut();
      if (cache.len() as i128) < n {
        *cache = primes_below(bound as usize + 1);
      }
      cache[(n - 1) as usize] as i128
    });
  }
  if bound > LUCY_THRESHOLD && bound <= LUCY_LIMIT {
    return nth_prime_by_counting(n as u64) as i128;
  }
  let mut count = 0i128;
  let mut found = 0u64;
  for_each_prime_up_to(bound, |p| {
    count += 1;
    if count == n {
      found = p;
      return false;
    }
    true
  });
  found as i128
}

/// Primality test for i128 values (Miller-Rabin via BigInt beyond 1u128 << 53).
pub fn is_prime_i128(n: i128) -> bool {
  if n < 2 {
    return false;
  }
  if n < 4 {
    return true;
  }

  if n.unsigned_abs() >= (1u128 << 53) {
    // For large integers, use Miller-Rabin instead of trial division
    let big = BigInt::from(n);
    is_prime_bigint(&big)
  } else {
    if n % 2 == 0 || n % 3 == 0 {
      return false;
    }

    let sqrt_n = (n as f64).sqrt() as i128;
    for i in (5..=sqrt_n).step_by(6) {
      // (5 + 6k) + [1,3,4,5] -> (6 + 6k) + [0,2,3,4] -> multiple of 2 or 3, already tested
      if n % i == 0 || n % (i + 2) == 0 {
        return false;
      }
    }
    true
  }
}

/// GCD[a, b, ...] - Greatest common divisor.
///
/// Accepts integers and rationals. For rationals,
/// `GCD[a/b, c/d] = GCD[a, c] / LCM[b, d]`.
/// When GCD/LCM is given an inexact (Real/BigFloat) argument it stays
/// unevaluated, but wolframscript first warns: `<F>::exact: Argument <v> in
/// <F>[...] is not an exact number.`, naming the first inexact argument (the
/// args are already Orderless-sorted by the time we see them). Purely symbolic
/// arguments (e.g. Pi) do not trigger the message.
fn emit_gcd_lcm_exact_message(name: &str, args: &[Expr]) {
  if let Some(inexact) = args
    .iter()
    .find(|a| matches!(a, Expr::Real(_) | Expr::BigFloat(_, _)))
  {
    let call = unevaluated(name, args);
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!("{name}::exact: Argument ")),
      crate::syntax::MessagePiece::Expr(inexact),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&call),
      crate::syntax::MessagePiece::Text(" is not an exact number.".to_string()),
    ]));
  }
}

/// Round p/d (d > 0) to the nearest integer, breaking ties to even (matching
/// wolframscript's Round). Used for Gaussian-integer division.
fn round_half_even_div(p: i128, d: i128) -> i128 {
  let q = p.div_euclid(d);
  let r = p.rem_euclid(d); // 0 <= r < d
  // `r` against `d - r` rather than `2 r` against `d`, which can overflow.
  if r < d - r {
    q
  } else if r > d - r {
    q + 1
  } else if q % 2 == 0 {
    q
  } else {
    q + 1
  }
}

/// Remainder of the Gaussian division a / b (a, b as (re, im) integer pairs):
/// r = a - b*Round[a/b], with the quotient rounded component-wise. `b` must be
/// nonzero.
/// `None` when the numbers are too large for machine arithmetic.
fn gaussian_rem(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
  let (ar, ai) = a;
  let (br, bi) = b;
  let denom = br.checked_mul(br)?.checked_add(bi.checked_mul(bi)?)?;
  // a * conj(b) = (ar*br + ai*bi) + (ai*br - ar*bi) i
  let (qr, qi) = gaussian_mul_checked(a, (br, bi.checked_neg()?))?;
  let q_re = round_half_even_div(qr, denom);
  let q_im = round_half_even_div(qi, denom);
  // b*q = (br*q_re - bi*q_im) + (br*q_im + bi*q_re) i
  let (pr, pi) = gaussian_mul_checked(b, (q_re, q_im))?;
  Some((ar.checked_sub(pr)?, ai.checked_sub(pi)?))
}

/// `gaussian_rem` for numbers of any size.
fn gaussian_rem_big(
  a: &(BigInt, BigInt),
  b: &(BigInt, BigInt),
) -> (BigInt, BigInt) {
  let denom: BigInt = &b.0 * &b.0 + &b.1 * &b.1;
  // Round[n/d] = Floor[(2 n + d)/(2 d)]; ties do not matter for a gcd.
  let nearest = |n: BigInt| -> BigInt {
    num_traits::Euclid::div_euclid(&(n * 2 + &denom), &(&denom * 2))
  };
  let q_re = nearest(&a.0 * &b.0 + &a.1 * &b.1);
  let q_im = nearest(&a.1 * &b.0 - &a.0 * &b.1);
  (
    &a.0 - (&b.0 * &q_re - &b.1 * &q_im),
    &a.1 - (&b.0 * &q_im + &b.1 * &q_re),
  )
}

/// `gaussian_gcd` for numbers whose products leave the machine range. The
/// gcd is no larger than either number.
fn gaussian_gcd_big(
  mut a: (BigInt, BigInt),
  mut b: (BigInt, BigInt),
) -> (BigInt, BigInt) {
  let zero = (BigInt::from(0), BigInt::from(0));
  while b != zero {
    let r = gaussian_rem_big(&a, &b);
    a = b;
    b = r;
  }
  a
}

fn gaussian_to_big(z: (i128, i128)) -> (BigInt, BigInt) {
  (BigInt::from(z.0), BigInt::from(z.1))
}

/// LCM of Gaussian integers: (a / gcd(a, b)) * b, normalized to the
/// canonical associate (Re > 0, Im >= 0). `(0, 0)` if any is zero.
fn gaussian_lcm(numbers: &[(i128, i128)]) -> (BigInt, BigInt) {
  let zero = (BigInt::from(0), BigInt::from(0));
  let mut lcm = (BigInt::from(1), BigInt::from(0));
  for &z in numbers {
    let z = gaussian_to_big(z);
    if z == zero {
      return zero;
    }
    let g = gaussian_gcd_big(lcm.clone(), z.clone());
    let norm: BigInt = &g.0 * &g.0 + &g.1 * &g.1;
    let quotient = (
      (&lcm.0 * &g.0 + &lcm.1 * &g.1) / &norm,
      (&lcm.1 * &g.0 - &lcm.0 * &g.1) / &norm,
    );
    lcm = (
      &quotient.0 * &z.0 - &quotient.1 * &z.1,
      &quotient.0 * &z.1 + &quotient.1 * &z.0,
    );
  }
  let nil = BigInt::from(0);
  while !(lcm.0 > nil && lcm.1 >= nil) {
    lcm = (-lcm.1, lcm.0); // multiply by i
  }
  lcm
}

/// Normalize a nonzero Gaussian integer to its canonical associate with
/// Re > 0 and Im >= 0 (multiplying by a unit 1, i, -1, or -i), matching
/// wolframscript's GCD representative. `(0, 0)` maps to itself.
fn gaussian_normalize(mut g: (i128, i128)) -> (i128, i128) {
  if g == (0, 0) {
    return g;
  }
  for _ in 0..4 {
    let (re, im) = g;
    if re > 0 && im >= 0 {
      return g;
    }
    g = (-im, re); // multiply by i
  }
  g
}

/// GCD of two Gaussian integers via the Euclidean algorithm over Z[i].
fn gaussian_gcd(mut a: (i128, i128), mut b: (i128, i128)) -> (i128, i128) {
  while b != (0, 0) {
    let Some(r) = gaussian_rem(a, b) else {
      let g = gaussian_gcd_big(gaussian_to_big(a), gaussian_to_big(b));
      return match (i128::try_from(&g.0), i128::try_from(&g.1)) {
        (Ok(re), Ok(im)) => gaussian_normalize((re, im)),
        _ => (1, 0),
      };
    };
    a = b;
    b = r;
  }
  gaussian_normalize(a)
}

/// An inverse of `a` modulo `m` over the Gaussian integers (any
/// representative), or `None` when they are not coprime or an intermediate
/// value overflows.
fn gaussian_inverse(a: (i128, i128), m: (i128, i128)) -> Option<(i128, i128)> {
  let sub = |x: (i128, i128), y: (i128, i128)| -> Option<(i128, i128)> {
    Some((x.0.checked_sub(y.0)?, x.1.checked_sub(y.1)?))
  };
  // Invariant: r_i = s_i * a (mod m).
  let (mut r0, mut r1) = (a, m);
  let (mut s0, mut s1) = ((1i128, 0i128), (0i128, 0i128));
  while r1 != (0, 0) {
    let rem = gaussian_rem(r0, r1)?;
    // q = (r0 - rem) / r1, exact.
    let q = gaussian_exact_div(sub(r0, rem)?, r1);
    let s2 = sub(s0, gaussian_mul_checked(q, s1)?)?;
    (r0, r1) = (r1, rem);
    (s0, s1) = (s1, s2);
  }
  // r0 is a gcd; it must be a unit u, and then s0 / u is the inverse.
  match r0 {
    (1, 0) => Some(s0),
    (-1, 0) => Some((-s0.0, -s0.1)),
    (0, 1) => Some((s0.1, -s0.0)), // s0 / i = -i s0
    (0, -1) => Some((-s0.1, s0.0)), // s0 / -i = i s0
    _ => None,
  }
}

/// The number of Gaussian prime factors of a nonzero Gaussian integer,
/// counted with multiplicity (units excluded).
pub(crate) fn gaussian_prime_factor_count(z: (i128, i128)) -> Option<i128> {
  let (_, factors) = gaussian_factorization(z.0, z.1)?;
  Some(factors.iter().map(|(_, e)| *e).sum())
}

/// Whether a nonzero Gaussian integer is square free (no repeated prime
/// factor up to units), or `None` when it cannot be factored.
pub(crate) fn gaussian_square_free(z: (i128, i128)) -> Option<bool> {
  let (_, factors) = gaussian_factorization(z.0, z.1)?;
  Some(factors.iter().all(|(_, e)| *e <= 1))
}

/// Exact Gaussian division a / b, assuming b divides a evenly (b nonzero).
fn gaussian_exact_div(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
  let (ar, ai) = a;
  let (br, bi) = b;
  let denom = br * br + bi * bi;
  // a * conj(b) / denom
  ((ar * br + ai * bi) / denom, (ai * br - ar * bi) / denom)
}

/// Extract a Gaussian integer (re, im) from an expression, or None if it is not
/// an exact complex number with integer real and imaginary parts.
pub(crate) fn expr_to_gaussian_int(expr: &Expr) -> Option<(i128, i128)> {
  let ((rn, rd), (in_, id)) = try_extract_complex_exact(expr)?;
  if rd == 1 && id == 1 {
    Some((rn, in_))
  } else {
    None
  }
}

/// `GCD` or `LCM` of numbers in Q(I) that are not all Gaussian integers:
/// the value of the integer multiples by a common denominator, divided by
/// it again.
fn gaussian_rational_gcd_lcm(
  name: &str,
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let Some(parts) = args
    .iter()
    .map(try_extract_complex_exact)
    .collect::<Option<Vec<_>>>()
  else {
    return Ok(None);
  };
  let integral =
    |((_, rd), (_, id)): &((i128, i128), (i128, i128))| *rd == 1 && *id == 1;
  if parts.iter().all(|((_, _), (im, _))| *im == 0)
    || parts.iter().all(integral)
  {
    return Ok(None);
  }
  let mut common = 1i128;
  for ((_, rd), (_, id)) in &parts {
    for d in [*rd, *id] {
      let g = crate::functions::math_ast::gcd_i128(common, d);
      let Some(next) = (common / g).checked_mul(d) else {
        return Ok(None);
      };
      common = next;
    }
  }
  let scaled = args
    .iter()
    .map(|a| {
      crate::evaluator::evaluate_expr_to_expr(&times2(
        Expr::Integer(common),
        a.clone(),
      ))
    })
    .collect::<Result<Vec<_>, _>>()?;
  let value = crate::evaluator::evaluate_function_call_ast(name, &scaled)?;
  crate::evaluator::evaluate_expr_to_expr(&div2(value, Expr::Integer(common)))
    .map(Some)
}

pub fn gcd_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(Expr::Integer(0));
  }
  if let Some(value) = gaussian_rational_gcd_lcm("GCD", args)? {
    return Ok(value);
  }

  // Gaussian-integer GCD: when at least one argument is a complex (Gaussian)
  // integer, run the Euclidean algorithm over Z[i] and return the canonical
  // associate (Re > 0, Im >= 0), e.g. GCD[7 + 3 I, 2] = 1 + I.
  if let Some(gs) = args
    .iter()
    .map(expr_to_gaussian_int)
    .collect::<Option<Vec<_>>>()
    && gs.iter().any(|(_, im)| *im != 0)
  {
    let mut g = (0i128, 0i128);
    for &z in &gs {
      g = gaussian_gcd(g, z);
    }
    let (re, im) = g;
    if im == 0 {
      return Ok(Expr::Integer(re));
    }
    let complex = call("Complex", vec![Expr::Integer(re), Expr::Integer(im)]);
    return crate::evaluator::evaluate_expr_to_expr(&complex);
  }

  // Convert each arg to (numerator, denominator); bail out for non-numeric.
  let mut fractions: Vec<(BigInt, BigInt)> = Vec::with_capacity(args.len());
  for arg in args {
    if let Some(f) = expr_to_fraction(arg) {
      fractions.push(f);
    } else {
      emit_gcd_lcm_exact_message("GCD", args);
      return Ok(unevaluated("GCD", args));
    }
  }

  // GCD over the numerators; LCM over the denominators.
  let mut num_gcd = fractions[0].0.clone().abs();
  let mut den_lcm = fractions[0].1.clone().abs();
  for (n, d) in &fractions[1..] {
    num_gcd = gcd_bigint(&num_gcd, n);
    den_lcm = lcm_bigint(&den_lcm, &d.clone());
  }

  Ok(make_rational_expr(&num_gcd, &den_lcm))
}

/// Extended Euclidean algorithm: returns (gcd, s, t) where a*s + b*t = gcd
fn extended_gcd_bigint(a: &BigInt, b: &BigInt) -> (BigInt, BigInt, BigInt) {
  if b.is_zero() {
    if a.is_zero() {
      return (BigInt::from(0), BigInt::from(0), BigInt::from(0));
    }
    let sign = if a.is_negative() { -1 } else { 1 };
    return (a.abs(), BigInt::from(sign), BigInt::from(0));
  }
  let (mut old_r, mut r) = (a.clone(), b.clone());
  let (mut old_s, mut s) = (BigInt::from(1), BigInt::from(0));
  let (mut old_t, mut t) = (BigInt::from(0), BigInt::from(1));

  while !r.is_zero() {
    let q = &old_r / &r;
    let new_r = &old_r - &q * &r;
    (old_r, r) = (r, new_r);
    let new_s = &old_s - &q * &s;
    (old_s, s) = (s, new_s);
    let new_t = &old_t - &q * &t;
    (old_t, t) = (t, new_t);
  }

  // Ensure gcd is positive
  if old_r < BigInt::from(0) {
    (old_r, old_s, old_t) = (-old_r, -old_s, -old_t);
  }
  (old_r, old_s, old_t)
}

/// ExtendedGCD[a, b, ...] - Extended greatest common divisor
pub fn extended_gcd_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let held = unevaluated("ExtendedGCD", args);
  if args.is_empty() {
    return Ok(held);
  }
  if let Some(bad) = args.iter().find(|a| contains_inexact_real(a)) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text("ExtendedGCD::exact: Argument ".into()),
      crate::syntax::MessagePiece::Expr(bad),
      crate::syntax::MessagePiece::Text(" in ".into()),
      crate::syntax::MessagePiece::Expr(&held),
      crate::syntax::MessagePiece::Text(" is not an exact number.".into()),
    ]));
    return Ok(held);
  }
  if args
    .iter()
    .any(|a| matches!(a, Expr::FunctionCall { name, .. } if name == "Rational"))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ExtendedGCD::egcd: Arguments in ",
      &held,
      " should be integers.",
    ));
    return Ok(held);
  }

  let integers: Option<Vec<BigInt>> = args
    .iter()
    .map(|arg| match arg {
      Expr::Integer(n) => Some(BigInt::from(*n)),
      Expr::BigInteger(n) => Some(n.clone()),
      _ => None,
    })
    .collect();
  let Some(integers) = integers else {
    let gaussian: Option<Vec<(i128, i128)>> =
      args.iter().map(expr_to_gaussian_int).collect();
    let Some((gcd, coefficients)) =
      gaussian.and_then(|z| gaussian_extended_gcd(&z))
    else {
      return Ok(held);
    };
    let coefficients: Result<Vec<Expr>, InterpreterError> = coefficients
      .into_iter()
      .map(|(re, im)| gaussian_to_expr(re, im))
      .collect();
    return Ok(Expr::List(
      vec![
        gaussian_to_expr(gcd.0, gcd.1)?,
        Expr::List(coefficients?.into()),
      ]
      .into(),
    ));
  };

  // One argument at a time: with g = sum(a_i c_i), the next gcd is
  // g s + a t = sum(a_i c_i s) + a t. (A second argument of 0 gives the
  // absolute value and the sign.)
  let (mut gcd, sign, _) = extended_gcd_bigint(&integers[0], &BigInt::from(0));
  let mut coefficients = vec![sign];
  if let Some(second) = integers.get(1) {
    let (g, s, t) = extended_gcd_bigint(&integers[0], second);
    gcd = g;
    coefficients = vec![s, t];
  }
  for value in integers.iter().skip(2) {
    let (g, s, t) = extended_gcd_bigint(&gcd, value);
    for c in &mut coefficients {
      *c = &*c * &s;
    }
    coefficients.push(t);
    gcd = g;
  }
  Ok(Expr::List(
    vec![
      bigint_to_expr(gcd),
      Expr::List(coefficients.into_iter().map(bigint_to_expr).collect()),
    ]
    .into(),
  ))
}

/// The gcd of Gaussian integers, in the first quadrant, and factors that
/// combine them to it. `None` when a value overflows.
fn gaussian_extended_gcd(
  values: &[(i128, i128)],
) -> Option<((i128, i128), Vec<(i128, i128)>)> {
  let sub = |x: (i128, i128), y: (i128, i128)| -> Option<(i128, i128)> {
    Some((x.0.checked_sub(y.0)?, x.1.checked_sub(y.1)?))
  };
  let mut gcd = *values.first()?;
  let mut coefficients = vec![(1i128, 0i128)];
  for &value in &values[1..] {
    let norm =
      |z: (i128, i128)| z.0.checked_pow(2)?.checked_add(z.1.checked_pow(2)?);
    let (mut r0, mut r1) = (gcd, value);
    let (mut s0, mut s1) = ((1i128, 0i128), (0i128, 0i128));
    let (mut t0, mut t1) = ((0i128, 0i128), (1i128, 0i128));
    // The larger one is divided by the smaller.
    if r1 != (0, 0) && norm(r0)? < norm(r1)? {
      std::mem::swap(&mut r0, &mut r1);
      std::mem::swap(&mut s0, &mut s1);
      std::mem::swap(&mut t0, &mut t1);
    }
    while r1 != (0, 0) {
      let rem = gaussian_rem(r0, r1)?;
      let q = gaussian_exact_div(sub(r0, rem)?, r1);
      (s0, s1) = (s1, sub(s0, gaussian_mul_checked(q, s1)?)?);
      (t0, t1) = (t1, sub(t0, gaussian_mul_checked(q, t1)?)?);
      (r0, r1) = (r1, rem);
    }
    for c in &mut coefficients {
      *c = gaussian_mul_checked(*c, s0)?;
    }
    coefficients.push(t0);
    gcd = r0;
  }
  let normal = gaussian_normalize(gcd);
  if gcd != (0, 0) {
    let unit = gaussian_exact_div(normal, gcd);
    for c in &mut coefficients {
      *c = gaussian_mul_checked(*c, unit)?;
    }
  }
  Some((normal, coefficients))
}

/// LCM[a, b, ...] - Least common multiple.
///
/// Accepts integers and rationals. For rationals,
/// `LCM[a/b, c/d] = LCM[a, c] / GCD[b, d]`.
pub fn lcm_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // LCM requires at least one argument: wolframscript emits LCM::argm and
  // returns unevaluated (unlike GCD[], which is the identity 0).
  if args.is_empty() {
    crate::emit_message(
      "LCM::argm: LCM called with 0 arguments; 1 or more arguments are expected.",
    );
    return Ok(call0("LCM"));
  }

  if let Some(value) = gaussian_rational_gcd_lcm("LCM", args)? {
    return Ok(value);
  }

  // Gaussian-integer LCM: when at least one argument is a complex (Gaussian)
  // integer, combine via (a/gcd)*b over Z[i] and return the canonical associate
  // (Re > 0, Im >= 0), e.g. LCM[1 + I, 1 - I] = 1 + I.
  if let Some(gs) = args
    .iter()
    .map(expr_to_gaussian_int)
    .collect::<Option<Vec<_>>>()
    && gs.iter().any(|(_, im)| *im != 0)
  {
    let (re, im) = gaussian_lcm(&gs);
    if im == BigInt::from(0) {
      return Ok(bigint_to_expr(re));
    }
    let complex = call("Complex", vec![bigint_to_expr(re), bigint_to_expr(im)]);
    return crate::evaluator::evaluate_expr_to_expr(&complex);
  }

  let mut fractions: Vec<(BigInt, BigInt)> = Vec::with_capacity(args.len());
  for arg in args {
    if let Some(f) = expr_to_fraction(arg) {
      fractions.push(f);
    } else {
      emit_gcd_lcm_exact_message("LCM", args);
      return Ok(unevaluated("LCM", args));
    }
  }

  let mut num_lcm = fractions[0].0.clone().abs();
  let mut den_gcd = fractions[0].1.clone().abs();
  for (n, d) in &fractions[1..] {
    num_lcm = lcm_bigint(&num_lcm, &n.clone());
    den_gcd = gcd_bigint(&den_gcd, d);
  }

  Ok(make_rational_expr(&num_lcm, &den_gcd))
}

/// Convert an Expr to (numerator, denominator) if it's an integer, big
/// integer, or `Rational[p, q]`. Returns None otherwise.
fn expr_to_fraction(expr: &Expr) -> Option<(BigInt, BigInt)> {
  match expr {
    Expr::Integer(n) => Some((BigInt::from(*n), BigInt::from(1))),
    Expr::BigInteger(n) => Some((n.clone(), BigInt::from(1))),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      let num = match &args[0] {
        Expr::Integer(n) => BigInt::from(*n),
        Expr::BigInteger(n) => n.clone(),
        _ => return None,
      };
      let den = match &args[1] {
        Expr::Integer(n) => BigInt::from(*n),
        Expr::BigInteger(n) => n.clone(),
        _ => return None,
      };
      Some((num, den))
    }
    _ => None,
  }
}

/// LCM helper for BigInts. LCM(0, _) = LCM(_, 0) = 0.
fn lcm_bigint(a: &BigInt, b: &BigInt) -> BigInt {
  use num_traits::Zero;
  if a.is_zero() || b.is_zero() {
    return BigInt::from(0);
  }
  let g = gcd_bigint(a, b);
  (a.abs() / g) * b.abs()
}

/// Reduce numerator/denominator and emit either an Integer (when the
/// denominator is 1) or a `Rational[p, q]` Expr.
pub fn make_rational_expr(num: &BigInt, den: &BigInt) -> Expr {
  if den.is_zero() {
    // Wolfram returns ComplexInfinity for 1/0 — preserve that here so
    // callers see the same surface behavior.
    return id_expr("ComplexInfinity");
  }
  let (n, d) = rat_reduce_bigint(num, den);
  reduced_rational_expr(n, d)
}

/// [`make_rational_expr`] for a fraction already in lowest terms with a
/// non-negative denominator, without the GCD.
pub fn reduced_rational_expr(num: BigInt, den: BigInt) -> Expr {
  use num_traits::One;
  if den.is_zero() {
    return id_expr("ComplexInfinity");
  }
  if den.is_one() {
    return bigint_to_expr(num);
  }
  call("Rational", vec![bigint_to_expr(num), bigint_to_expr(den)])
}

/// Split-recursive factorial helper based on Fateman's `kg` algorithm.
/// k(n, m) computes n * (n-m) * (n-2m) * … (down to a value ≤ m).
/// When n is even and m > 1, factors of 2 are extracted and deferred
/// to a single left-shift at the end, avoiding redundant bignum work.
/// See Fateman, "Comments on Factorial Programs" (2006).
fn kg_inner(n: i128, m: i128, shift: &mut u64) -> BigInt {
  if n & 1 == 0 && m > 1 {
    // n is even, m > 1: factor out 2s — k(n,m) = 2^(n/2) * k(n/2, m/2)
    *shift += (n >> 1) as u64;
    kg_inner(n >> 1, m >> 1, shift)
  } else if n <= m {
    BigInt::from(n)
  } else {
    kg_inner(n, m << 1, shift) * kg_inner(n - m, m << 1, shift)
  }
}

/// Extract a finite f64 value from a `Real` or `BigFloat`. Returns the
/// numeric value plus the BigFloat precision marker when the input was a
/// BigFloat, so the caller can re-tag the result.
fn factorial2_extract_real(expr: &Expr) -> Option<(f64, Option<f64>)> {
  match expr {
    Expr::Real(f) => Some((*f, None)),
    Expr::BigFloat(digits, prec) => {
      digits.parse::<f64>().ok().map(|v| (v, Some(*prec)))
    }
    _ => None,
  }
}

/// Factorial[n] or n!
/// Factorial[n] = Gamma[n+1]
/// For negative integers, returns ComplexInfinity.
/// For floats, computes Gamma[n+1] numerically.
/// For half-integer rationals, computes Gamma[n+1] symbolically.
pub fn factorial_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Factorial expects exactly 1 argument".into(),
    ));
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Infinity") {
    return Ok(args[0].clone());
  }
  if let Some(n) = expr_to_i128(&args[0]) {
    if n < 0 {
      // Factorial of negative integers is ComplexInfinity
      return Ok(id_expr("ComplexInfinity"));
    }
    if n <= 1 {
      return Ok(Expr::Integer(1));
    }
    // Past the machine integers n! stays as it is; below them, one with
    // more than 2^52 bits is past $MaxNumber, and a smaller one still
    // has to fit in memory.
    if i64::try_from(n).is_err() {
      return Ok(Expr::FunctionCall {
        name: "Factorial".into(),
        args: args.to_vec().into(),
      });
    }
    let bits = n as f64 * (n as f64 / std::f64::consts::E).log2();
    if bits > (1u64 << 52) as f64 {
      crate::emit_message("General::ovfl: Overflow occurred in computation.");
      return Ok(Expr::FunctionCall {
        name: "Overflow".into(),
        args: vec![].into(),
      });
    }
    crate::evaluator::reserve_memory((bits / 8.0) as u128)?;
    let mut shift: u64 = 0;
    let result = kg_inner(n, 1, &mut shift);
    Ok(bigint_to_expr(result << shift))
  } else if let Expr::Real(f) = &args[0] {
    // Factorial has poles at the negative integers: Factorial[-n.] =
    // Gamma[1 - n] = ComplexInfinity. The numeric gamma_fn returns a large
    // finite garbage value at those poles instead of diverging, so detect
    // them explicitly. (A negative non-integer, e.g. -1.5, stays finite.)
    if *f < 0.0 && f.fract() == 0.0 {
      return Ok(id_expr("ComplexInfinity"));
    }
    // An integer-valued real index gives the exact factorial rounded to a
    // machine real: Factorial[5.0] -> 120., not the float-Gamma
    // 120.00000000000021. Compute the exact integer factorial, then convert
    // to f64 so the rounding matches wolframscript's exact-then-round.
    // (170! is the largest factorial below the f64 range; beyond that
    // wolframscript switches to arbitrary precision, left to the Gamma path.)
    if f.fract() == 0.0 && *f >= 0.0 && *f <= 170.0 {
      use num_traits::ToPrimitive;
      let n = *f as i128;
      let exact = if n <= 1 {
        BigInt::from(1)
      } else {
        let mut shift: u64 = 0;
        kg_inner(n, 1, &mut shift) << shift
      };
      return Ok(Expr::Real(exact.to_f64().unwrap_or(f64::INFINITY)));
    }
    // Factorial[x] = Gamma[x+1] for real numbers
    let result = gamma_fn(*f + 1.0);
    if result.is_infinite() {
      Ok(
        super::gamma::gamma_beyond_machine_range(*f, 1)
          .unwrap_or_else(|| id_expr("ComplexInfinity")),
      )
    } else {
      Ok(Expr::Real(result))
    }
  } else if let Some((re, im)) = try_extract_complex_float(&args[0])
    && im != 0.0
    && contains_inexact_real(&args[0])
  {
    // Complex floating-point argument: Factorial[z] = Gamma[z+1].
    let (gr, gi) = gamma_complex(re + 1.0, im);
    Ok(build_complex_float_expr(gr, gi))
  } else {
    // For rationals and other symbolic expressions, delegate to Gamma[n+1]
    // Build the expression Gamma[n + 1] and evaluate via gamma_ast
    let n_plus_1 = match &args[0] {
      // Handle Rational[p, q] — compute (p + q) / q = Rational[p + q, q]
      Expr::FunctionCall { name, args: ra }
        if name == "Rational" && ra.len() == 2 =>
      {
        if let (Expr::Integer(p), Expr::Integer(q)) = (&ra[0], &ra[1]) {
          call("Rational", vec![Expr::Integer(p + q), Expr::Integer(*q)])
        } else {
          // Can't simplify, return unevaluated
          return Ok(unevaluated("Factorial", args));
        }
      }
      _ => {
        // Return unevaluated for other symbolic arguments
        return Ok(unevaluated("Factorial", args));
      }
    };
    // A value Gamma has no closed form for keeps the factorial:
    // `(1/3)!` stays, while `(1/2)!` is `Sqrt[Pi]/2`.
    let value = gamma_ast(&[n_plus_1])?;
    if matches!(&value, Expr::FunctionCall { name, .. } if name == "Gamma") {
      return Ok(unevaluated("Factorial", args));
    }
    Ok(value)
  }
}

/// Factorial2[n] - Double factorial: n!! = n * (n-2) * (n-4) * ...
pub fn factorial2_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Factorial2 expects exactly 1 argument".into(),
    ));
  }
  if let Some(n) = expr_to_i128(&args[0]) {
    // Beyond machine size the double factorial stays symbolic, as
    // `Factorial` does.
    if i64::try_from(n).is_err() {
      return Ok(unevaluated("Factorial2", args));
    }
    if n < -1 {
      // Negative odd integers: n!! = (n+2)!! / (n+2)
      // (-1)!! = 1, (-3)!! = -1, (-5)!! = 1/3, (-7)!! = -1/15, ...
      if n % 2 != 0 {
        // (-n)!! = (-1)^((n-1)/2) / (n-2)!! for n>1 odd
        let mut denom = BigInt::from(1);
        let mut i = -n - 2;
        while i >= 2 {
          denom *= i;
          i -= 2;
        }

        let numer = BigInt::from(if (-n + 1) % 4 == 0 { -1 } else { 1 });
        return Ok(make_rational_expr(&numer, &denom));
      }
      // The poles of Gamma[n/2 + 1].
      return Ok(id_expr("ComplexInfinity"));
    }
    if n == -1 || n == 0 {
      return Ok(Expr::Integer(1));
    }
    let mut result = BigInt::from(1);
    let mut i = n;
    while i >= 2 {
      result *= i;
      i -= 2;
    }
    Ok(bigint_to_expr(result))
  } else if matches!(&args[0], Expr::Identifier(s) if s == "Infinity") {
    Ok(args[0].clone())
  } else if let Some((x, bf_prec)) = factorial2_extract_real(&args[0]) {
    if x < 0.0 && x % 2.0 == 0.0 {
      return Ok(id_expr("ComplexInfinity"));
    }
    // Real argument: evaluate via the analytic continuation used by
    // Wolfram. For all real x:
    //   x!! = 2^(x/2 + (1 - Cos[π x])/4) * Gamma[x/2 + 1]
    //         / π^((1 - Cos[π x])/4)
    // This reduces to the integer recurrence when x is a non-negative
    // integer and coincides with wolframscript on non-integer reals.
    let shift = (1.0 - (std::f64::consts::PI * x).cos()) / 4.0;
    let pow2 = 2.0f64.powf(x / 2.0 + shift);
    let gamma = gamma_fn(x / 2.0 + 1.0);
    let pi_pow = std::f64::consts::PI.powf(shift);
    let result = pow2 * gamma / pi_pow;
    if result.is_nan() || result.is_infinite() {
      return Ok(unevaluated("Factorial2", args));
    }
    // BigFloat input → BigFloat result at the same precision marker, so
    // `N[Pi!!, 6]` lands on a precision-tagged real instead of falling back
    // to the unevaluated form.
    if let Some(prec) = bf_prec {
      let display_str = format!("{result:?}");
      return Ok(Expr::BigFloat(display_str, prec));
    }
    Ok(Expr::Real(result))
  } else {
    Ok(unevaluated("Factorial2", args))
  }
}

/// Subfactorial[n] - Count of derangements: !n = n! * Sum[(-1)^k/k!, {k, 0, n}]
pub fn subfactorial_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Subfactorial expects exactly 1 argument".into(),
    ));
  }
  // Handle float args that are whole numbers (e.g., 6.0 → 6)
  // Track whether the input was a float so we return a float result.
  let is_float_input = matches!(&args[0], Expr::Real(_));
  let n_opt = expr_to_i128(&args[0]).or_else(|| {
    if let Expr::Real(f) = &args[0]
      && f.fract() == 0.0
      && *f >= 0.0
      && *f <= i128::MAX as f64
    {
      return Some(*f as i128);
    }
    None
  });
  if let Some(n) = n_opt {
    if n < 0 {
      return Ok(unevaluated("Subfactorial", args));
    }
    // !n has about n log2(n) bits.
    if n > 1_000_000 {
      crate::evaluator::reserve_memory(
        (n as u128).saturating_mul(128 - n.leading_zeros() as u128) / 8,
      )?;
    }
    let result = if n == 0 {
      Expr::Integer(1)
    } else if n == 1 {
      Expr::Integer(0)
    } else {
      bigint_to_expr(subfactorial_big(n as u64))
    };
    if is_float_input {
      // Convert integer result to Real for float inputs (matches Wolfram).
      let f = match &result {
        Expr::Integer(i) => *i as f64,
        _ => return Ok(result),
      };
      Ok(Expr::Real(f))
    } else {
      Ok(result)
    }
  } else {
    Ok(unevaluated("Subfactorial", args))
  }
}

/// !n from !m = m !(m-1) + (-1)^m, !0 = 1. Each step is the affine map
/// D -> m D + (-1)^m; the maps of a range compose to D -> A D + B, and
/// splitting the range in halves keeps the big multiplications balanced,
/// where the step-by-step recurrence was quadratic in the digit count.
fn subfactorial_big(n: u64) -> BigInt {
  /// The composed map (A, B) of steps lo..=hi.
  fn affine(lo: u64, hi: u64) -> (BigInt, BigInt) {
    if hi - lo < 32 {
      let mut a = BigInt::from(1);
      let mut b = BigInt::from(0);
      for m in lo..=hi {
        a *= m;
        b = b * m + if m % 2 == 0 { 1 } else { -1 };
      }
      return (a, b);
    }
    let mid = lo + (hi - lo) / 2;
    let (a1, b1) = affine(lo, mid);
    let (a2, b2) = affine(mid + 1, hi);
    // Apply the lower half first: A2 (A1 D + B1) + B2.
    (&a2 * a1, a2 * b1 + b2)
  }
  if n == 0 {
    return BigInt::from(1);
  }
  let (a, b) = affine(1, n);
  a + b
}

/// Whether `x` is a numeric quantity that is not an explicit number
/// (`Pi`, `Sqrt[2]`): wolframscript writes Fibonacci and Lucas
/// polynomials out at such a point only for the lowest degrees.
fn numeric_non_number(x: &Expr) -> bool {
  let q = |f: &str| {
    matches!(
      crate::evaluator::evaluate_function_call_ast(f, std::slice::from_ref(x)),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  };
  q("NumericQ") && !q("NumberQ")
}

/// A degree-n Fibonacci/Lucas polynomial value holds O(n) terms or digits:
/// past 10^7 it is reported as out of memory rather than built.
fn reserve_polynomial_degree(n: i128) -> Result<(), InterpreterError> {
  if n.unsigned_abs() > 10_000_000 {
    crate::evaluator::reserve_memory(
      n.unsigned_abs()
        .saturating_mul(std::mem::size_of::<Expr>() as u128),
    )?;
  }
  Ok(())
}

/// LucasL[n] - Lucas number L_n.
/// LucasL[n, x] - Lucas polynomial: L_0(x) = 2, L_1(x) = x,
/// L_{n+1}(x) = x * L_n(x) + L_{n-1}(x). Stays symbolic when n is not
/// a non-negative integer; series-expansion is wired up in
/// `series_ast` for non-integer n via the closed form
/// `((x + Sqrt[x^2 + 4])/2)^n`.
pub fn lucas_l_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "LucasL expects 1 or 2 arguments".into(),
    ));
  }

  if args.len() == 2 {
    // Two-argument form: Lucas polynomial in x.
    // Negative index uses the reflection LucasL[-n, x] = (-1)^n LucasL[n, x].
    let Some(n_raw) = expr_to_i128(&args[0]) else {
      if let Some(form) = inexact_degree_form("LucasL", &args[0], &args[1])? {
        return Ok(form);
      }
      return Ok(
        super::orthogonal_bigfloat::inexact_orthogonal_value("LucasL", args)
          .unwrap_or_else(|| unevaluated("LucasL", args)),
      );
    };
    if n_raw.unsigned_abs() > 2 && numeric_non_number(&args[1]) {
      return Ok(unevaluated("LucasL", args));
    }
    reserve_polynomial_degree(n_raw)?;
    let negate = n_raw < 0 && n_raw % 2 != 0;
    let n = n_raw.unsigned_abs() as usize;
    let x = &args[1];
    let apply_sign = |e: Expr| -> Result<Expr, InterpreterError> {
      if negate {
        crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[Expr::Integer(-1), e],
        )
      } else {
        Ok(e)
      }
    };
    // L_0(x) = 2; L_1(x) = x.
    if n == 0 {
      return Ok(Expr::Integer(2));
    }
    if n == 1 {
      return apply_sign(x.clone());
    }
    // Build via the recurrence symbolically, expanding after each step
    // so `LucasL[5, y]` returns `5*y + 5*y^3 + y^5` rather than a
    // nested-Times tree.
    let mut prev: Expr = Expr::Integer(2);
    let mut curr: Expr = x.clone();
    for _ in 2..=n {
      let next = plus(vec![times(vec![x.clone(), curr.clone()]), prev]);
      let expanded =
        crate::evaluator::evaluate_function_call_ast("Expand", &[next])?;
      prev = curr;
      curr = expanded;
    }
    let signed = apply_sign(curr)?;
    // The step-wise Expand leaves a rational argument's terms un-summed
    // (LucasL[4, 1/3] -> 20/9 + 19/81); evaluate so they fold to a single
    // value (199/81). A symbolic polynomial is already canonical, so this is
    // idempotent for it.
    return crate::evaluator::evaluate_expr_to_expr(&signed);
  }

  // Real argument: analytic continuation
  // LucasL[x] = phi^x + Cos[pi x] phi^-x (phi = golden ratio).
  if let Expr::Real(x) = &args[0] {
    let phi = f64::midpoint(1.0, 5.0_f64.sqrt());
    let val = phi.powf(*x) + (std::f64::consts::PI * *x).cos() * phi.powf(-*x);
    return Ok(Expr::Real(val));
  }

  // Negative index uses the reflection LucasL[-n] = (-1)^n LucasL[n].
  let Some(n_raw) = expr_to_i128(&args[0]) else {
    return Ok(unevaluated("LucasL", args));
  };
  // As for Fibonacci, an index this large cannot be computed.
  if n_raw.unsigned_abs() >= 1 << 36 {
    return Ok(call("Overflow", vec![]));
  }
  let negate = n_raw < 0 && n_raw % 2 != 0;
  let n = n_raw.unsigned_abs() as usize;
  // L(0) = 2, L(1) = 1, L(n) = L(n-1) + L(n-2)
  if n == 0 {
    return Ok(Expr::Integer(2));
  }
  // L(n) = 2 F(n + 1) - F(n), from the fast-doubling Fibonacci pair.
  let result: BigInt = {
    let (f, f_next) = fibonacci_pair(n as u128);
    (f_next << 1) - f
  };
  Ok(bigint_to_expr(if negate { -result } else { result }))
}

/// ChineseRemainder[{r1,r2,...}, {m1,m2,...}] - Chinese Remainder Theorem
pub fn chinese_remainder_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "ChineseRemainder expects 2 or 3 arguments".into(),
    ));
  }
  let uneval = || Ok(unevaluated("ChineseRemainder", args));
  // The optional third argument shifts the result into [d, d + lcm).
  let offset = if args.len() == 3 {
    match expr_to_bigint(&args[2]) {
      Some(d) => Some(d),
      None => return uneval(),
    }
  } else {
    None
  };
  let Expr::List(remainders) = &args[0] else {
    return uneval();
  };
  let Expr::List(moduli) = &args[1] else {
    return uneval();
  };
  // Mismatched lengths are a reported argument error, not a hard failure.
  if remainders.len() != moduli.len() {
    if remainders
      .iter()
      .chain(moduli.iter())
      .all(crate::functions::predicate_ast::is_numeric_q)
    {
      crate::emit_message(
        "ChineseRemainder::pilist: The arguments to ChineseRemainder must be two lists of integers of identical length, with the second list containing only positive integers.",
      );
    }
    return uneval();
  }
  // No congruences means nothing to solve.
  if remainders.is_empty() {
    return uneval();
  }

  // Arbitrary-precision integers, so congruences with huge moduli (whose
  // product overflows any machine type) are solved exactly.
  let mut r_vals: Vec<BigInt> = Vec::new();
  let mut m_vals: Vec<BigInt> = Vec::new();
  for (r, m) in remainders.iter().zip(moduli.iter()) {
    match (expr_to_bigint(r), expr_to_bigint(m)) {
      (Some(rv), Some(mv)) if mv.is_positive() => {
        r_vals.push(rv);
        m_vals.push(mv);
      }
      _ => {
        if [r, m]
          .iter()
          .all(|e| crate::functions::predicate_ast::is_numeric_q(e))
        {
          crate::emit_message(
            "ChineseRemainder::pilist: The arguments to ChineseRemainder must be two lists of integers of identical length, with the second list containing only positive integers.",
          );
        }
        return uneval();
      }
    }
  }

  // Iterative extended GCD: returns (g, x) with a*x ≡ g (mod b).
  fn extended_gcd(a: &BigInt, b: &BigInt) -> (BigInt, BigInt) {
    let (mut old_r, mut r) = (a.clone(), b.clone());
    let (mut old_s, mut s) = (BigInt::from(1), BigInt::from(0));
    while !r.is_zero() {
      let q = &old_r / &r;
      let next_r = &old_r - &q * &r;
      old_r = std::mem::replace(&mut r, next_r);
      let next_s = &old_s - &q * &s;
      old_s = std::mem::replace(&mut s, next_s);
    }
    (old_r, old_s)
  }

  let rem_euclid = |a: &BigInt, m: &BigInt| -> BigInt {
    let r = a % m;
    if r.is_negative() { r + m } else { r }
  };

  // Solve using CRT iteratively
  let mut result = rem_euclid(&r_vals[0], &m_vals[0]);
  let mut modulus = m_vals[0].clone();

  for (ri, mi) in r_vals.iter().zip(m_vals.iter()).skip(1) {
    let ri = rem_euclid(ri, mi);
    let (g, p) = extended_gcd(&modulus, mi);
    let diff = &ri - &result;
    if !(&diff % &g).is_zero() {
      // Incompatible congruences: no solution. wolframscript leaves the call
      // unevaluated rather than erroring.
      return uneval();
    }
    let lcm = &modulus / &g * mi;
    let k = rem_euclid(&(&diff / &g * &p), &(mi / &g));
    result = rem_euclid(&(&result + &modulus * k), &lcm);
    modulus = lcm;
  }

  // The 2-argument form returns the smallest non-negative solution (in
  // [0, modulus)); the 3-argument form returns the smallest solution >= d
  // (in [d, d + modulus)).
  match offset {
    None => Ok(bigint_to_expr(result)),
    Some(d) => {
      let shifted = rem_euclid(&(&result - &d), &modulus);
      Ok(bigint_to_expr(d + shifted))
    }
  }
}

/// DivisorSum[n, form] — applies form to each divisor and sums
/// DivisorSum[n, form, cond] — also filters by cond[div]
/// The sums of `1`, `d^k` and `MoebiusMu[d]` over the divisors of a symbol.
fn divisor_sum_of_symbol(n: &Expr, f: &Expr) -> Option<Expr> {
  let d = "DivisorSum`d";
  let summand = crate::quietly(|| {
    crate::functions::list_helpers_ast::apply_func_ast(f, &id_expr(d))
  })
  .ok()?;
  let is_divisor = |e: &Expr| matches!(e, Expr::Identifier(s) if s == d);
  let order = match &summand {
    Expr::Integer(1) => Expr::Integer(0),
    e if is_divisor(e) => Expr::Integer(1),
    Expr::FunctionCall { name, args }
      if name == "MoebiusMu" && is_divisor(&args[0]) =>
    {
      return Some(call1(
        "KroneckerDelta",
        minus2(Expr::Integer(1), n.clone()),
      ));
    }
    e => {
      let (base, exponent) = crate::functions::symbolic_sums::as_power(e)?;
      if !is_divisor(&base) || !matches!(exponent, Expr::Integer(_)) {
        return None;
      }
      exponent
    }
  };
  Some(call("DivisorSigma", vec![order, n.clone()]))
}

pub fn divisor_sum_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "DivisorSum expects 2 or 3 arguments".into(),
    ));
  }
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n > 0 => n,
    _ => {
      if crate::functions::predicate_ast::is_complex_number(&args[0])
        || matches!(&args[0], Expr::Real(_) | Expr::BigFloat(..))
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "DivisorSum::exact: Argument {} in {} is not an exact number.",
          &[&args[0], &unevaluated("DivisorSum", args)],
        ));
      }
      if args.len() == 2
        && matches!(&args[0], Expr::Identifier(_))
        && let Some(value) = divisor_sum_of_symbol(&args[0], &args[1])
      {
        return crate::evaluator::evaluate_expr_to_expr(&value);
      }
      return Ok(unevaluated("DivisorSum", args));
    }
  };
  let func = &args[1];
  let cond = if args.len() == 3 {
    Some(&args[2])
  } else {
    None
  };

  // Get divisors via fast factorization (the O(√n) trial-division path hangs
  // on the ~10^20 terms of RosettaCode's aliquot-sequence-classifications,
  // even though those terms have very few divisors).
  let n_u = n as u128;
  let divs: Vec<i128> = if let Some(d) = divisors_u128(n_u) {
    d.into_iter().map(|x| x as i128).collect()
  } else {
    // Fallback: O(√n) trial division.
    let sqrt_n = (n_u as f64).sqrt() as u128;
    let mut small_divs: Vec<u128> = Vec::new();
    let mut large_divs: Vec<u128> = Vec::new();
    for i in 1..=sqrt_n {
      if n_u.is_multiple_of(i) {
        small_divs.push(i);
        if i != n_u / i {
          large_divs.push(n_u / i);
        }
      }
    }
    large_divs.reverse();
    let mut divs: Vec<i128> =
      Vec::with_capacity(small_divs.len() + large_divs.len());
    divs.extend(small_divs.iter().map(|&x| x as i128));
    divs.extend(large_divs.iter().map(|&x| x as i128));
    divs
  };

  // Apply function to each divisor and sum, filtering by cond if present
  let mut sum = Expr::Integer(0);
  for d in divs {
    if let Some(c) = cond {
      let keep = crate::evaluator::apply_function_to_arg(c, &Expr::Integer(d))?;
      let keep = crate::evaluator::evaluate_expr_to_expr(&keep)?;
      if !matches!(&keep, Expr::Identifier(s) if s == "True") {
        continue;
      }
    }
    let val = crate::evaluator::apply_function_to_arg(func, &Expr::Integer(d))?;
    sum = plus_ast(&[sum, val])?;
  }
  Ok(sum)
}

// ─── Combinatorics Functions ─────────────────────────────────────

/// BernoulliB[n] - nth Bernoulli number
/// BernoulliB[n, z] - nth Bernoulli polynomial
pub fn bernoulli_b_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "BernoulliB expects 1 or 2 arguments".into(),
    ));
  }
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n as usize,
    _ => {
      let call = unevaluated("BernoulliB", args);
      // Anything numeric but a non-negative integer is reported.
      if crate::functions::predicate_ast::is_numeric_q(&args[0]) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "BernoulliB::intnm: Non-negative machine-sized integer expected at \
           position 1 in ",
          &call,
          ".",
        ));
      }
      return Ok(call);
    }
  };

  if args.len() == 2 {
    return bernoulli_polynomial(n, &args[1]);
  }

  if n == 0 {
    return Ok(Expr::Integer(1));
  }
  if n == 1 {
    return Ok(make_rational(-1, 2));
  }
  if n % 2 != 0 {
    return Ok(Expr::Integer(0));
  }
  let (num, den) = bernoulli_big(n);
  Ok(make_rational_expr(&num, &den))
}

thread_local! {
  /// Even Bernoulli numbers B_0, B_2, B_4, … computed so far, as reduced
  /// BigInt fractions.
  static EVEN_BERNOULLI: RefCell<Vec<(BigInt, BigInt)>> =
    RefCell::new(vec![(BigInt::from(1), BigInt::from(1))]);
}

/// The Bernoulli number B_n for an even `n` from
/// `|B_n| = 2 n! Zeta[n]/(2 Pi)^n`: the denominator is the product of the
/// primes `p` with `p - 1` dividing `n` (von Staudt-Clausen), so the
/// numerator is the integer nearest to the denominator times that.
fn bernoulli_from_zeta(n: usize) -> (BigInt, BigInt) {
  let one = BigInt::from(1);
  let primes = primes_below(n + 2);
  let denominator: BigInt = primes
    .iter()
    .filter(|&&p| n.is_multiple_of(p as usize - 1))
    .product();
  let factorial: BigInt = (1..=n as u64).product();
  let numerator: BigInt = factorial * &denominator * 2;
  // The bits of the result, with some to spare for the rounding errors.
  let two_pi_bits = (2.0 * std::f64::consts::PI).log2() * n as f64;
  let bits = (numerator.bits() as f64 - two_pi_bits).max(0.0) as u64 + 128;

  // `Pi 2^bits` by Machin's formula `16 ArcTan[1/5] - 4 ArcTan[1/239]`.
  let arctan_inverse = |k: u32| -> BigInt {
    let mut power = (&one << bits) / k;
    let mut sum = power.clone();
    let square = k * k;
    let mut j = 1u32;
    while !power.is_zero() {
      power /= square;
      j += 2;
      let term = &power / j;
      if j % 4 == 3 {
        sum -= term;
      } else {
        sum += term;
      }
    }
    sum
  };
  let pi: BigInt = arctan_inverse(5) * 16 - arctan_inverse(239) * 4;

  // `(2 Pi)^n` as `mantissa 2^exponent`.
  type Float = (BigInt, i64);
  let product = |a: &Float, b: &Float| -> Float {
    let mantissa = &a.0 * &b.0;
    let surplus = mantissa.bits().saturating_sub(bits);
    (mantissa >> surplus, a.1 + b.1 + surplus as i64)
  };
  let mut power: Float = (one.clone(), 0);
  let mut square: Float = (pi, 1 - bits as i64);
  let mut rest = n;
  while rest > 0 {
    if rest & 1 == 1 {
      power = product(&power, &square);
    }
    rest >>= 1;
    if rest > 0 {
      square = product(&square, &square);
    }
  }

  // Zeta[n] as the product of `1/(1 - p^-n)` over the primes.
  const GUARD: u64 = 64;
  let shift = GUARD as i64 - power.1;
  let scaled = if shift >= 0 {
    numerator << shift as u64
  } else {
    numerator >> (-shift) as u64
  };
  let mut value = scaled / &power.0;
  for p in primes {
    let below = num_traits::pow(BigInt::from(p), n) - &one;
    let correction = &value / below;
    if correction.is_zero() {
      break;
    }
    value += correction;
  }
  let magnitude = (value + (&one << (GUARD - 1))) >> GUARD;
  if n.is_multiple_of(4) {
    (-magnitude, denominator)
  } else {
    (magnitude, denominator)
  }
}

/// The Bernoulli number B_n as a reduced (numerator, denominator) pair.
/// Even ones are cached, so asking for B_2, B_4, … in turn (as asymptotic
/// series do) costs one recurrence step each.
pub fn bernoulli_big(n: usize) -> (BigInt, BigInt) {
  if n == 1 {
    return (BigInt::from(-1), BigInt::from(2));
  }
  if !n.is_multiple_of(2) {
    return (BigInt::from(0), BigInt::from(1));
  }
  // Far beyond what is known, a single number is faster from its closed form.
  if n >= 100 && EVEN_BERNOULLI.with(|cache| cache.borrow().len() + 8 < n / 2) {
    return bernoulli_from_zeta(n);
  }
  EVEN_BERNOULLI.with(|cache| {
    let mut b = cache.borrow_mut();
    while b.len() <= n / 2 {
      // B(m) = -1/(m+1) * sum_{k=0}^{m-1} C(m+1, k) * B(k), where the only
      // odd k with B(k) != 0 is k = 1.
      let m = 2 * b.len();
      let mut num = BigInt::from(0);
      let mut den = BigInt::from(1);
      let mut add = |tn: BigInt, td: &BigInt| {
        let (rn, rd) =
          rat_reduce_bigint(&(&num * td + tn * &den), &(&den * td));
        num = rn;
        den = rd;
      };
      for (j, (bn, bd)) in b.iter().enumerate() {
        let binom = binomial_coeff_big((m + 1) as i128, (2 * j) as i128);
        add(binom * bn, bd);
      }
      // k = 1: C(m+1, 1) * (-1/2)
      add(BigInt::from(-((m + 1) as i64)), &BigInt::from(2));
      let (rn, rd) =
        rat_reduce_bigint(&-num, &(den * BigInt::from((m + 1) as i64)));
      b.push((rn, rd));
    }
    b[n / 2].clone()
  })
}

use crate::functions::math_ast::numeric_utils::BigRat;

/// Compute the nth Bernoulli polynomial B_n(z) = sum_{k=0}^{n} C(n,k) * B_k * z^(n-k)
fn bernoulli_polynomial(n: usize, z: &Expr) -> Result<Expr, InterpreterError> {
  use crate::functions::math_ast::numeric_utils::{big_rat_add, big_rat_mul};
  let one = || BigInt::from(1);
  let rat = |n: i128| (BigInt::from(n), one());

  // First compute all Bernoulli numbers B_0 through B_n as rationals
  let mut b_nums: Vec<BigRat> = Vec::with_capacity(n + 1);
  b_nums.push(rat(1)); // B(0) = 1
  if n >= 1 {
    b_nums.push((BigInt::from(-1), BigInt::from(2))); // B(1) = -1/2
  }
  for m in 2..=n {
    if m % 2 != 0 {
      b_nums.push(rat(0));
      continue;
    }
    let mut sum = rat(0);
    let mut binom = one();
    for (k, b) in b_nums.iter().enumerate().take(m) {
      sum = big_rat_add(&sum, &big_rat_mul(&(binom.clone(), one()), b));
      binom = binom * BigInt::from(m + 1 - k) / BigInt::from(k + 1);
    }
    b_nums.push(big_rat_mul(&(BigInt::from(-1), BigInt::from(m + 1)), &sum));
  }

  // coeffs[j] = coefficient of z^j = C(n, n-j) * B_(n-j)
  let mut coeffs: Vec<BigRat> = vec![rat(0); n + 1];
  let mut binom = one(); // C(n, k)
  for (k, b) in b_nums.iter().enumerate() {
    coeffs[n - k] = big_rat_mul(&(binom.clone(), one()), b);
    binom = binom * BigInt::from(n - k) / BigInt::from(k + 1);
  }
  polynomial_from_rational_coeffs(&coeffs, z)
}

/// `Σ coeffs[k] z^k`: an exact rational for an exact rational `z`,
/// otherwise the evaluated polynomial in `z`.
fn polynomial_from_rational_coeffs(
  coeffs: &[BigRat],
  z: &Expr,
) -> Result<Expr, InterpreterError> {
  use crate::functions::math_ast::numeric_utils::{
    big_rat_add, big_rat_mul, expr_to_big_rational,
  };
  if let Some(z_val) = expr_to_big_rational(z) {
    // Horner's method.
    let mut result: BigRat = (BigInt::from(0), BigInt::from(1));
    for c in coeffs.iter().rev() {
      result = big_rat_add(&big_rat_mul(&result, &z_val), c);
    }
    return Ok(make_rational_expr(&result.0, &result.1));
  }

  let terms: Vec<Expr> = coeffs
    .iter()
    .enumerate()
    .filter(|(_, (cn, _))| !cn.is_zero())
    .map(|(k, (cn, cd))| {
      let coeff_expr = make_rational_expr(cn, cd);
      if k == 0 {
        return coeff_expr;
      }
      let power = if k == 1 {
        z.clone()
      } else {
        pow2(z.clone(), Expr::Integer(k as i128))
      };
      if cn == cd {
        power
      } else if *cn == -cd {
        times2(Expr::Integer(-1), power)
      } else {
        times2(coeff_expr, power)
      }
    })
    .collect();
  match terms.len() {
    0 => Ok(Expr::Integer(0)),
    1 => crate::evaluator::evaluate_expr_to_expr(&terms[0]),
    _ => crate::evaluator::evaluate_expr_to_expr(&plus(terms)),
  }
}

/// EulerE[n] - nth Euler number
/// EulerE[n, z] - nth Euler polynomial
pub fn euler_e_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "EulerE expects 1 or 2 arguments".into(),
    ));
  }

  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n as usize,
    _ => {
      let call = unevaluated("EulerE", args);
      // Anything numeric but a non-negative integer is reported.
      if crate::functions::predicate_ast::is_numeric_q(&args[0]) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "EulerE::intnm: Non-negative machine-sized integer expected at \
           position 1 in ",
          &call,
          ".",
        ));
      }
      return Ok(call);
    }
  };

  if args.len() == 1 {
    // Euler number E(n)
    // E(0) = 1, E(odd) = 0
    // E(2m) = -sum_{k=0}^{m-1} C(2m, 2k) * E(2k)
    if n == 0 {
      return Ok(Expr::Integer(1));
    }
    if n % 2 != 0 {
      return Ok(Expr::Integer(0));
    }

    let m = n / 2;
    let mut e_even: Vec<BigInt> = Vec::with_capacity(m + 1);
    e_even.push(BigInt::from(1)); // E(0) = 1

    for i in 1..=m {
      let nn = 2 * i;
      let mut sum = BigInt::from(0);
      let mut binom = BigInt::from(1); // C(nn, 0)
      for k in 0..i {
        sum += &binom * &e_even[k];
        // C(nn, 2k+2) = C(nn, 2k) * (nn-2k)*(nn-2k-1) / ((2k+1)*(2k+2))
        binom = binom * BigInt::from(nn - 2 * k) * BigInt::from(nn - 2 * k - 1)
          / BigInt::from((2 * k + 1) * (2 * k + 2));
      }
      e_even.push(-sum);
    }

    let result = e_even[m].clone();
    // Convert BigInt to Expr
    Ok(bigint_to_expr(result))
  } else {
    // Euler polynomial E_n(z)
    // Build using integration relation:
    // E_0(x) = 1
    // E_n(x) = integral(n * E_{n-1}(x)) + C
    // where C is chosen so E_n(0) + E_n(1) = 0 for n >= 1
    //
    // Represent polynomial as vector of rational coefficients (num, den)
    // coeffs[k] = coefficient of x^k
    euler_polynomial(n, &args[1])
  }
}

/// Compute the nth Euler polynomial and either evaluate at a point or return symbolic expression
fn euler_polynomial(n: usize, z: &Expr) -> Result<Expr, InterpreterError> {
  use crate::functions::math_ast::numeric_utils::{big_rat_add, big_rat_mul};
  // coeffs[k] = coefficient of x^k; E_0(x) = 1.
  let mut coeffs: Vec<BigRat> = vec![(BigInt::from(1), BigInt::from(1))];
  for degree in 1..=n {
    // E_degree(x) = integral(degree * E_{degree-1}(x)) + C, with C fixed by
    // E_n(0) + E_n(1) = 0, i.e. C = -1/2 * sum_{k>=1} new_coeffs[k].
    let mut new_coeffs: Vec<BigRat> = Vec::with_capacity(degree + 1);
    new_coeffs.push((BigInt::from(0), BigInt::from(1)));
    for (k, c) in coeffs.iter().enumerate() {
      new_coeffs
        .push(big_rat_mul(c, &(BigInt::from(degree), BigInt::from(k + 1))));
    }
    let sum_at_1 = new_coeffs[1..]
      .iter()
      .fold((BigInt::from(0), BigInt::from(1)), |acc, c| {
        big_rat_add(&acc, c)
      });
    new_coeffs[0] =
      big_rat_mul(&sum_at_1, &(BigInt::from(-1), BigInt::from(2)));
    coeffs = new_coeffs;
  }
  polynomial_from_rational_coeffs(&coeffs, z)
}

/// BellB[n] - nth Bell number
/// BellB[n, x] - nth Bell polynomial
pub fn bell_b_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "BellB expects 1 or 2 arguments".into(),
    ));
  }

  // Past the machine integers: wolframscript sums StirlingS2[n, k] over k,
  // whose first terms refuse n (it then runs on without end); the call
  // stays as it is.
  if let Expr::Integer(n) = &args[0]
    && *n > i64::MAX as i128
  {
    for k in 0..4 {
      crate::emit_message(&format!(
        "StirlingS2::intnm: Non-negative machine-sized integer expected at \
         position 1 in StirlingS2[{n}, {k}]."
      ));
    }
    return Ok(unevaluated("BellB", args));
  }
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n as usize,
    _ => {
      let call = unevaluated("BellB", args);
      // As with BernoulliB/EulerE: a concrete first argument that isn't a
      // non-negative integer emits intnm; symbolic stays silent; the Bell
      // polynomial form never emits it.
      if args.len() == 1 && is_concrete_number(&args[0]) {
        crate::emit_message(&format!(
          "BellB::intnm: Non-negative machine-sized integer expected at position 1 in {}.",
          crate::syntax::expr_to_message_form(&call)
        ));
      }
      return Ok(call);
    }
  };

  if args.len() == 1 {
    // Bell number B_n via the Bell triangle
    if n == 0 {
      return Ok(Expr::Integer(1));
    }
    // Compute using the Bell triangle (first column of each row), in BigInt
    // so large Bell numbers (e.g. BellB[50], 48 digits) don't overflow i128.
    let zero = BigInt::from(0);
    let one = BigInt::from(1);
    let mut row = vec![zero.clone(); n + 1];
    row[0].clone_from(&one);
    let mut next = vec![zero.clone(); n + 1];
    for i in 1..=n {
      next[0] = &row[i - 1] - &row[0];
      for j in 1..=i {
        next[j] = &next[j - 1] + &row[j - 1];
      }
      (row, next) = (next, row);
    }

    Ok(bigint_to_expr(row[n].clone()))
  } else {
    // Bell polynomial B_n(x) = sum_{k=0}^{n} S(n,k) * x^k
    // where S(n,k) is the Stirling number of the second kind
    if n == 0 {
      return Ok(Expr::Integer(1));
    }
    // Compute Stirling numbers of the second kind for all k, in BigInt so
    // large coefficients (e.g. BellB[50, x]) don't overflow i128.
    let zero = BigInt::from(0);
    let one = BigInt::from(1);
    let mut row = vec![zero.clone(); n + 1];
    row[0].clone_from(&one); // S(0,0) = 1
    let mut next = vec![zero.clone(); n + 1];
    for i in 1..=n {
      next[0].clone_from(&zero); // S(i,0) = 0
      for j in 1..=i {
        // S(i,j) = S(i-1,j-1) + j*S(i-1,j) (Stirling S2)
        next[j] = &row[j - 1] + BigInt::from(j as i128) * &row[j];
      }
      (row, next) = (next, row);
    }
    // Build polynomial: sum_{k=0}^{n} S(n,k) * x^k
    let x = &args[1];
    let mut terms = Vec::new();
    for k in 0..=n {
      let s = row[k].clone();
      if s == zero {
        continue;
      }
      let is_one = s == one;
      let coeff = bigint_to_expr(s);
      let term = if k == 0 {
        coeff
      } else if k == 1 {
        if is_one {
          x.clone()
        } else {
          times2(coeff, x.clone())
        }
      } else {
        let power = pow2(x.clone(), Expr::Integer(k as i128));
        if is_one { power } else { times2(coeff, power) }
      };
      terms.push(term);
    }
    if terms.is_empty() {
      return Ok(Expr::Integer(0));
    }
    // Build sum of terms
    let mut result = terms[0].clone();
    for term in &terms[1..] {
      result = plus2(result, term.clone());
    }
    crate::evaluator::evaluate_expr_to_expr(&result)
  }
}

/// PauliMatrix[k] - kth Pauli matrix (k=0,1,2,3)
pub fn pauli_matrix_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "PauliMatrix expects exactly 1 argument".into(),
    ));
  }
  let Some(k) = expr_to_i128(&args[0]) else {
    return Ok(unevaluated("PauliMatrix", args));
  };
  let i_expr = id_expr("I");
  let neg_i = times2(Expr::Integer(-1), i_expr.clone());
  match k {
    0 => Ok(Expr::List(
      vec![
        Expr::List(vec![Expr::Integer(1), Expr::Integer(0)].into()),
        Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into()),
      ]
      .into(),
    )),
    1 => Ok(Expr::List(
      vec![
        Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into()),
        Expr::List(vec![Expr::Integer(1), Expr::Integer(0)].into()),
      ]
      .into(),
    )),
    2 => {
      let neg_i_eval = crate::evaluator::evaluate_expr_to_expr(&neg_i)?;
      Ok(Expr::List(
        vec![
          Expr::List(vec![Expr::Integer(0), neg_i_eval].into()),
          Expr::List(vec![i_expr, Expr::Integer(0)].into()),
        ]
        .into(),
      ))
    }
    3 => Ok(Expr::List(
      vec![
        Expr::List(vec![Expr::Integer(1), Expr::Integer(0)].into()),
        Expr::List(vec![Expr::Integer(0), Expr::Integer(-1)].into()),
      ]
      .into(),
    )),
    _ => Ok(unevaluated("PauliMatrix", args)),
  }
}

/// CatalanNumber[n] - nth Catalan number = C(2n,n)/(n+1)
pub fn catalan_number_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "CatalanNumber expects exactly 1 argument".into(),
    ));
  }
  // A real argument evaluates numerically (wolframscript: CatalanNumber[3.0]
  // -> 5., CatalanNumber[2.5] -> 3.104...). An integer-valued real yields the
  // exact integer rounded to a machine real; a non-integer real uses the
  // analytic continuation CatalanNumber[z] = 4^z Gamma[z+1/2] /
  // (Sqrt[Pi] Gamma[z+2]).
  if let Expr::Real(f) = &args[0] {
    use num_traits::ToPrimitive;
    if f.fract() == 0.0 {
      // Past 2^20 the exact integer is too long to build: the value comes
      // from Stirling's series instead. Past 10^16 wolframscript gives up
      // (it overflows and runs into $RecursionLimit).
      if *f > 1e16 {
        crate::emit_message("General::ovfl: Overflow occurred in computation.");
        return Ok(call("Overflow", vec![]));
      }
      if *f > 1_048_576.0 {
        return catalan_number_stirling(*f);
      }
      let m = *f as i128;
      let exact = if m >= 0 {
        let two_m = BigInt::from(2 * m);
        let mut c = BigInt::from(1);
        for i in 0..m {
          c = c * (&two_m - BigInt::from(i)) / BigInt::from(i + 1);
        }
        c / BigInt::from(m + 1)
      } else if m == -1 {
        BigInt::from(-1)
      } else {
        BigInt::from(0)
      };
      // Past the machine range it becomes an arbitrary-precision number of
      // machine precision, as wolframscript's machine overflow does.
      return match exact.to_f64().filter(|v| v.is_finite()) {
        Some(v) => Ok(Expr::Real(v)),
        None => crate::evaluator::evaluate_function_call_ast(
          "N",
          &[
            bigint_to_expr(exact),
            // The precision wolframscript gives such a number, one ulp
            // above $MachinePrecision.
            Expr::Real(15.954589770191005),
          ],
        ),
      };
    }
    let z = *f;
    let val = 4.0_f64.powf(z) * gamma_fn(z + 0.5)
      / (std::f64::consts::PI.sqrt() * gamma_fn(z + 2.0));
    return Ok(Expr::Real(val));
  }

  // A half-integer reaches Gamma values with a closed form
  // (`CatalanNumber[1/2]` is `8/(3 Pi)`), or the poles of Gamma[n + 1/2].
  if let Expr::FunctionCall { name, args: parts } = &args[0]
    && name == "Rational"
    && let [Expr::Integer(_), Expr::Integer(2)] = parts.as_slice()
  {
    let gamma = |shift: Expr| call1("Gamma", plus2(args[0].clone(), shift));
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      times2(
        pow(Expr::Integer(4), args[0].clone()),
        gamma(make_rational(1, 2)),
      ),
      times2(call1("Sqrt", id_expr("Pi")), gamma(Expr::Integer(2))),
    ));
  }

  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n,
    // Analytic continuation collapses at negative integers: the only
    // non-zero value is CatalanNumber[-1] = -1; CatalanNumber[-n] = 0 for
    // n >= 2 (the Gamma in the numerator stays finite while the
    // denominator Gamma[2 + n] has a pole).
    Some(-1) => return Ok(Expr::Integer(-1)),
    Some(_) => return Ok(Expr::Integer(0)),
    None => {
      return Ok(unevaluated("CatalanNumber", args));
    }
  };

  // CatalanNumber[n] = Binomial[2n, n] / (n + 1), in BigInt so large results
  // (e.g. CatalanNumber[100], 57 digits) don't overflow i128.
  let result = binomial_coeff_big(2 * n, n) / BigInt::from(n + 1);
  Ok(bigint_to_expr(result))
}

/// CatalanNumber[m] for an integer-valued machine real m past 2^20, as a
/// number of the precision wolframscript gives an overflowing machine
/// result. ln C(m) = lnΓ(2m + 1) − lnΓ(m + 1) − lnΓ(m + 2) is summed from
/// Stirling's series at 256 bits (ln C(m) ≈ 1.39 m needs ~140 bits for 30
/// digits of C(m)), then split into a power of ten and its mantissa.
fn catalan_number_stirling(m: f64) -> Result<Expr, InterpreterError> {
  use astro_float::{BigFloat, RoundingMode};
  const BITS: usize = 256;
  let rm = RoundingMode::ToEven;
  let big =
    |v: f64| crate::functions::math_ast::numerical::bigfloat_from_f64(v, BITS);
  crate::functions::math_ast::numerical::with_astro_consts(|cc| {
    // lnΓ(z) = (z − ½) ln z − z + ½ ln 2π + Σ B₂ₖ / (2k (2k − 1) z^(2k−1)).
    let ln_gamma = |z: &BigFloat, cc: &mut astro_float::Consts| {
      let half = big(0.5);
      let mut sum = z
        .sub(&half, BITS, rm)
        .mul(&z.ln_fast(BITS, rm, cc), BITS, rm)
        .sub(z, BITS, rm);
      let two_pi = cc.pi(BITS, rm).mul(&big(2.0), BITS, rm);
      sum =
        sum.add(&two_pi.ln_fast(BITS, rm, cc).mul(&half, BITS, rm), BITS, rm);
      // B₂ₖ / (2k (2k − 1)) for k = 1..5 as exact fractions.
      let terms: [(f64, f64); 5] = [
        (1.0, 12.0),
        (-1.0, 360.0),
        (1.0, 1260.0),
        (-1.0, 1680.0),
        (1.0, 1188.0),
      ];
      let z2 = z.mul(z, BITS, rm);
      let mut power = z.clone();
      for (num, den) in terms {
        let term = big(num).div(&big(den).mul(&power, BITS, rm), BITS, rm);
        sum = sum.add(&term, BITS, rm);
        power = power.mul(&z2, BITS, rm);
      }
      sum
    };
    let mb = big(m);
    let one = big(1.0);
    let two = big(2.0);
    let ln_c = ln_gamma(&mb.mul(&two, BITS, rm).add(&one, BITS, rm), cc)
      .sub(&ln_gamma(&mb.add(&one, BITS, rm), cc), BITS, rm)
      .sub(&ln_gamma(&mb.add(&two, BITS, rm), cc), BITS, rm);
    let ln10 = cc.ln_10(BITS, rm);
    let log10 = ln_c.div(&ln10, BITS, rm);
    let exponent = log10.floor();
    let fraction = log10.sub(&exponent, BITS, rm);
    let mantissa = fraction.mul(&ln10, BITS, rm).exp_fast(BITS, rm, cc);
    let exponent: i64 = exponent
      .format(astro_float::Radix::Dec, rm, cc)
      .ok()
      .and_then(|s| {
        let s = s.strip_prefix('.').map(|r| format!("0.{r}")).unwrap_or(s);
        s.parse::<f64>().ok()
      })
      .map(|v| v.round() as i64)?;
    // 30 significant decimal digits of the mantissa in [1, 10).
    let scaled = mantissa
      // 10^29 as an exact product (1e29 itself is no machine number).
      .mul(&big(1e14).mul(&big(1e15), BITS, rm), BITS, rm)
      .round(0, rm)
      .format(astro_float::Radix::Dec, rm, cc)
      .ok()?;
    let scaled = scaled
      .strip_prefix('.')
      .map(|r| format!("0.{r}"))
      .unwrap_or(scaled);
    let (digits, exp10) = scaled.split_once('e')?;
    let digits: String = digits.chars().filter(char::is_ascii_digit).collect();
    let digits = digits.trim_start_matches('0');
    let width: usize = exp10.parse().ok()?;
    let mut digits: String = digits.chars().take(width).collect();
    while digits.len() < width {
      digits.push('0');
    }
    // A mantissa that rounded up to 10 moves into the next decade.
    let (digits, exponent) = if digits.len() > 30 {
      (digits[..30].to_string(), exponent + 1)
    } else {
      (digits, exponent)
    };
    Some(Expr::BigFloat(
      format!("{}.{}e{exponent}", &digits[..1], &digits[1..]),
      15.954589770191005,
    ))
  })?
  .ok_or_else(|| {
    InterpreterError::EvaluationError(
      "CatalanNumber: Stirling series failed".into(),
    )
  })
}

/// StirlingS1[n, k] - Stirling number of the first kind (signed)
/// Unevaluated Stirling call; a concrete numeric argument that is not a
/// non-negative machine integer emits `::intnm` with the offending
/// position, matching wolframscript (symbolic arguments stay silent).
fn stirling_intnm_unevaluated(fname: &str, args: &[Expr], pos: usize) -> Expr {
  // (Waiting for a symbolic second argument.)
  if !matches!(
    &args[1],
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_)
  ) {
    return unevaluated(fname, args);
  }
  let call = unevaluated(fname, args);
  if is_concrete_number(&args[pos - 1]) {
    crate::emit_message(&format!(
      "{fname}::intnm: Non-negative machine-sized integer expected at position {pos} in {}.",
      crate::syntax::expr_to_message_form(&call)
    ));
  }
  call
}

pub fn stirling_s1_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "StirlingS1 expects exactly 2 arguments".into(),
    ));
  }
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n as usize,
    _ => return Ok(stirling_intnm_unevaluated("StirlingS1", args, 1)),
  };
  let k = match expr_to_i128(&args[1]) {
    Some(k) if k >= 0 => k as usize,
    _ => return Ok(stirling_intnm_unevaluated("StirlingS1", args, 2)),
  };

  if k > n {
    return Ok(Expr::Integer(0));
  }
  if n == 0 && k == 0 {
    return Ok(Expr::Integer(1));
  }
  if k == 0 {
    return Ok(Expr::Integer(0));
  }

  let zero = BigInt::from(0);
  let one = BigInt::from(1);
  let mut row = vec![zero.clone(); k + 1];
  row[0].clone_from(&one); // s(0,0) = 1
  let mut next = vec![zero.clone(); k + 1];
  for i in 1..=n {
    next[0].clone_from(&zero); // s(i,0) = 0
    for j in 1..=k.min(i) {
      // s(i,j) = s(i-1,j-1) - (i-1)*s(i-1,j) (signed Stirling S1)
      next[j] = &row[j - 1] - BigInt::from(i - 1) * &row[j];
    }
    (row, next) = (next, row);
  }
  Ok(bigint_to_expr(row[k].clone()))
}

/// StirlingS2[n, k] - Stirling number of the second kind
pub fn stirling_s2_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "StirlingS2 expects exactly 2 arguments".into(),
    ));
  }
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n as usize,
    _ => return Ok(stirling_intnm_unevaluated("StirlingS2", args, 1)),
  };
  let k = match expr_to_i128(&args[1]) {
    Some(k) if k >= 0 => k as usize,
    _ => return Ok(stirling_intnm_unevaluated("StirlingS2", args, 2)),
  };

  if k > n {
    return Ok(Expr::Integer(0));
  }
  if n == 0 && k == 0 {
    return Ok(Expr::Integer(1));
  }
  if k == 0 {
    return Ok(Expr::Integer(0));
  }

  let zero = BigInt::from(0);
  let one = BigInt::from(1);
  let mut row = vec![zero.clone(); k + 1];
  row[0].clone_from(&one); // S(0,0) = 1.
  let mut next = vec![zero.clone(); k + 1];
  for i in 1..=n {
    next[0].clone_from(&zero); // S(i,0) = 0
    for j in 1..=k.min(i) {
      // S(i,j) = S(i-1,j-1) + j*S(i-1,j) (Stirling S2)
      next[j] = &row[j - 1] + BigInt::from(j) * &row[j];
    }
    (row, next) = (next, row);
  }
  Ok(bigint_to_expr(row[k].clone()))
}

/// Digamma function approximation using the asymptotic series.
/// ψ(x) for x > 0 using recurrence and Stirling-like expansion.
pub fn digamma(mut x: f64) -> f64 {
  let mut result = 0.0;
  // Use recurrence ψ(x+1) = ψ(x) + 1/x to shift x to large values
  while x < 20.0 {
    result -= 1.0 / x;
    x += 1.0;
  }
  // Asymptotic expansion: ψ(x) ~ ln(x) - 1/(2x) - Σ B_{2k}/(2k·x^{2k})
  result += x.ln() - 0.5 / x;
  let x2 = x * x;
  let mut xpow = x2;
  // B_2/(2·x^2), B_4/(4·x^4), B_6/(6·x^6), ...
  let coeffs = [
    1.0 / 12.0,       // B_2/2 = 1/12
    -1.0 / 120.0,     // B_4/4 = -1/30 / 4
    1.0 / 252.0,      // B_6/6
    -1.0 / 240.0,     // B_8/8
    1.0 / 132.0,      // B_10/10
    -691.0 / 32760.0, // B_12/12
    1.0 / 12.0,       // B_14/14
  ];
  for coeff in &coeffs {
    result -= coeff / xpow;
    xpow *= x2;
  }
  result
}

/// HarmonicNumber[n] - Returns the nth harmonic number H_n = 1 + 1/2 + ... + 1/n.
/// HarmonicNumber[n, r] - Returns the generalized harmonic number H_{n,r} = Sum[1/k^r, {k,1,n}].
/// True when an expression carries an inexact (machine-precision) real, so
/// HarmonicNumber should numericize. Exact arguments — integers, rationals and
/// exact irrationals like Sqrt[2] or Pi — stay symbolic, matching wolframscript
/// (HarmonicNumber[1/2] is kept unevaluated, HarmonicNumber[0.5] is not).
fn harmonic_arg_is_inexact(e: &Expr) -> bool {
  match e {
    Expr::Real(_) => true,
    Expr::FunctionCall { args, .. } => args.iter().any(harmonic_arg_is_inexact),
    Expr::BinaryOp { left, right, .. } => {
      harmonic_arg_is_inexact(left) || harmonic_arg_is_inexact(right)
    }
    Expr::UnaryOp { operand, .. } => harmonic_arg_is_inexact(operand),
    _ => false,
  }
}

/// `Sum[i^-r, {i, 1, n}]` for an inexact complex order `r`, as a machine
/// complex number; `None` unless `r` is one.
fn harmonic_complex_order_sum(n: i128, order: &Expr) -> Option<Expr> {
  if !crate::functions::math_ast::contains_float(order) {
    return None;
  }
  let (rr, ri) = crate::functions::math_ast::try_extract_complex_float(order)?;
  if ri == 0.0 {
    return None;
  }
  let (mut re, mut im) = (0.0_f64, 0.0_f64);
  for i in 1..=n {
    let l = (i as f64).ln();
    let mag = (-rr * l).exp();
    re += mag * (ri * l).cos();
    im -= mag * (ri * l).sin();
  }
  Some(crate::functions::math_ast::build_complex_float_expr(re, im))
}

/// `HarmonicNumber[x, r]` for real `x > -1` (not a non-negative integer)
/// and real `r`, at least one of them inexact; `None` otherwise.
fn harmonic_number_inexact(x: &Expr, r: &Expr) -> Option<Expr> {
  // An integral machine index with a complex inexact order is the finite
  // sum (N[HarmonicNumber[27, 5 - I]] numericizes the index to 27.).
  if let Expr::Real(xf) = x
    && xf.fract() == 0.0
    && *xf >= 0.0
    && *xf <= 1.0e7
    && let Some(v) = harmonic_complex_order_sum(*xf as i128, r)
  {
    return Some(v);
  }
  let inexact = |e: &Expr| matches!(e, Expr::Real(_) | Expr::BigFloat(..));
  let precision = [x, r]
    .iter()
    .filter_map(|e| match e {
      Expr::BigFloat(_, p) => Some(*p),
      _ => None,
    })
    .reduce(f64::min);
  let machine = matches!(x, Expr::Real(_)) || matches!(r, Expr::Real(_));
  if !(inexact(x) || inexact(r) || harmonic_arg_is_inexact(x))
    || !crate::functions::math_ast::is_real_numeric(x)
    || !crate::functions::math_ast::is_real_numeric(r)
    || matches!(expr_to_i128(x), Some(n) if n >= 0)
  {
    return None;
  }
  let xv = try_eval_to_f64(x)?;
  if xv <= -1.0 {
    return None;
  }
  let call = call("HarmonicNumber", vec![x.clone(), r.clone()]);
  match precision {
    Some(p) if !machine => {
      crate::functions::math_ast::bigfloat_function_value(&call, p)
    }
    _ => {
      crate::functions::math_ast::machine_function_value(&call).map(Expr::Real)
    }
  }
}

/// HarmonicNumber[n, r, s] - the generalized harmonic number of order r with
/// decoration value s, Sum[s^i/i^r, {i, 1, n}].
///   s = 1 is HarmonicNumber[n, r], and n = Infinity gives PolyLog[r, s].
///   A non-negative integer n sums the terms: numerically when r or s is
///   inexact, and expanded for exact arguments with n <= 4 (as the 2-argument
///   form does), e.g. HarmonicNumber[4, r, s] = s + s^2/2^r + s^3/3^r + s^4/4^r.
///   Any other numeric n with an inexact argument uses
///   PolyLog[r, s] - s^(n + 1) LerchPhi[s, r, n + 1].
fn harmonic_number_decorated(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (n, r, s) = (&args[0], &args[1], &args[2]);
  let symbolic = || Ok(unevaluated("HarmonicNumber", args));
  if matches!(s, Expr::Integer(1)) {
    return crate::evaluator::evaluate_function_call_ast(
      "HarmonicNumber",
      &[n.clone(), r.clone()],
    );
  }
  if matches!(n, Expr::Identifier(v) | Expr::Constant(v) if v == "Infinity") {
    return crate::evaluator::evaluate_function_call_ast(
      "PolyLog",
      &[r.clone(), s.clone()],
    );
  }
  let inexact = harmonic_arg_is_inexact(n)
    || harmonic_arg_is_inexact(r)
    || harmonic_arg_is_inexact(s);
  let is_numeric = |e: &Expr| {
    crate::functions::math_ast::try_extract_complex_float(
      &crate::evaluator::evaluate_expr_to_expr(&call1("N", e.clone()))
        .unwrap_or(Expr::Integer(0)),
    )
    .is_some()
  };
  if let Some(count) = expr_to_i128(n)
    && matches!(n, Expr::Integer(_))
    && count >= 0
  {
    if count == 0 {
      return Ok(Expr::Integer(0));
    }
    if !(inexact && is_numeric(r) && is_numeric(s) && count <= 100_000)
      && count > 4
      && !matches!(r, Expr::Integer(_) if count <= 1000)
    {
      return symbolic();
    }
    let terms: Vec<Expr> = (1..=count)
      .map(|i| {
        times2(
          pow2(s.clone(), Expr::Integer(i)),
          pow2(pow2(Expr::Integer(i), r.clone()), Expr::Integer(-1)),
        )
      })
      .collect();
    let sum = if terms.len() == 1 {
      terms.into_iter().next().unwrap()
    } else {
      plus(terms)
    };
    return crate::evaluator::evaluate_expr_to_expr(&sum);
  }
  if inexact && is_numeric(n) && is_numeric(r) && is_numeric(s) {
    let n1 = plus(vec![n.clone(), Expr::Integer(1)]);
    let value = minus2(
      call("PolyLog", vec![r.clone(), s.clone()]),
      times2(
        pow2(s.clone(), n1.clone()),
        call("LerchPhi", vec![s.clone(), r.clone(), n1]),
      ),
    );
    let result = crate::evaluator::evaluate_expr_to_expr(&call1("N", value))?;
    if matches!(result, Expr::Real(_))
      || crate::functions::math_ast::try_extract_complex_float(&result)
        .is_some()
    {
      return Ok(result);
    }
  }
  symbolic()
}

pub fn harmonic_number_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 3 {
    return harmonic_number_decorated(args);
  }
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "HarmonicNumber expects 1 or 2 arguments".into(),
    ));
  }

  // Order 1 is the ordinary harmonic number: HarmonicNumber[n, 1] is
  // HarmonicNumber[n].
  if args.len() == 2 && matches!(args[1], Expr::Integer(1)) {
    return harmonic_number_ast(&args[..1]);
  }

  // Infinity argument: the limiting value of the (generalized) harmonic
  // series. H[Infinity] diverges -> Infinity; H[Infinity, s] -> Zeta[s] for
  // s > 1, Infinity for 0 <= s <= 1, and Indeterminate for s < 0. Handling
  // this directly also stops Limit[HarmonicNumber[n, s], n -> Infinity] from
  // falling into the numeric fallback, which would try to sum ~10^7 terms.
  let is_infinity = matches!(&args[0],
    Expr::Identifier(n) | Expr::Constant(n) if n == "Infinity");
  if is_infinity {
    if args.len() == 1 {
      return Ok(id_expr("Infinity"));
    }
    if let Some(s) = expr_to_num(&args[1]) {
      if s > 1.0 {
        let zeta = call1("Zeta", args[1].clone());
        return crate::evaluator::evaluate_expr_to_expr(&zeta);
      } else if s >= 0.0 {
        return Ok(id_expr("Infinity"));
      }
      if matches!(args[1], Expr::Integer(-1)) {
        super::arithmetic::emit_power_indet("Infinity", "Infinity", "0");
      }
      return Ok(id_expr("Indeterminate"));
    }
    // Symbolic order: stay unevaluated.
    return Ok(unevaluated("HarmonicNumber", args));
  }

  // An inexact argument or order with a real non-integer index: H(x, r) is
  // Zeta[r] - HurwitzZeta[r, x + 1] (PolyGamma[x + 1] + EulerGamma at
  // r = 1), numericized at the arguments' precision. (A non-negative integer
  // index is the finite sum, handled below.)
  if args.len() == 2
    && let Some(v) = harmonic_number_inexact(&args[0], &args[1])
  {
    return Ok(v);
  }

  // Handle inexact real argument: H(x) = digamma(x+1) + EulerGamma. Only a
  // machine-precision real numericizes; exact non-integer arguments (1/2,
  // Sqrt[2], Pi, …) stay symbolic like wolframscript.
  if args.len() == 1
    && harmonic_arg_is_inexact(&args[0])
    && let Some(x) = expr_to_num(&args[0])
  {
    // The negative integers are poles of ψ(x + 1).
    return Ok(
      match crate::functions::math_ast::polygamma_f64(0, x + 1.0) {
        Some(psi) => Expr::Real(psi + std::f64::consts::EULER_GAMMA),
        None => id_expr("ComplexInfinity"),
      },
    );
  }

  // At an index that is no whole number the power sums are the values of
  // those polynomials; below 0 the sum runs backwards.
  if args.len() == 2
    && let Expr::Integer(r) = args[1]
    && r <= 0
    && !matches!(&args[0], Expr::Integer(n) if *n >= 0)
  {
    if r == 0 {
      return Ok(args[0].clone());
    }
    let below = match &args[0] {
      Expr::Integer(n) => Some((*n, false)),
      Expr::Real(f) if *f < 0.0 && f.fract() == 0.0 && *f > -1e7 => {
        Some((*f as i128, true))
      }
      _ => None,
    };
    if let Some((n, machine)) = below {
      let sum = harmonic_number_ast(&[Expr::Integer(-1 - n), args[1].clone()])?;
      let value = if r % 2 == 0 { neg(sum) } else { sum };
      return if machine {
        n_ast(&[value])
      } else {
        crate::evaluator::evaluate_expr_to_expr(&value)
      };
    }
    if r >= -10 && crate::functions::predicate_ast::is_numeric_q(&args[0]) {
      let index = id_expr("Woxi`n");
      let polynomial = harmonic_number_ast(&[index.clone(), args[1].clone()])?;
      let value = crate::functions::polynomial_ast::solve::substitute_expr(
        &polynomial,
        &index,
        &args[0],
      );
      return crate::evaluator::evaluate_expr_to_expr(&call1("Expand", value));
    }
  }

  // HarmonicNumber[n, -j] with a negative integer order is the power sum
  // Sum[k^j, {k, 1, n}] (Faulhaber), a polynomial in n. wolframscript renders
  // it expanded. Only handle a symbolic first argument here; concrete
  // non-negative integers are summed exactly below.
  if args.len() == 2
    && expr_to_num(&args[0]).is_none()
    && let Some(r) = expr_to_i128(&args[1])
    && r < 0
  {
    // wolframscript expands the power sums up to the tenth.
    if r < -10 {
      return Ok(unevaluated("HarmonicNumber", args));
    }
    let j = -r;
    let k = id_expr("k");
    let summand = if j == 1 {
      k.clone()
    } else {
      // Build the BinaryOp Power form (k^j), which Sum's closed-form path
      // recognizes; FunctionCall Power[k, j] would be left unevaluated.
      pow2(k.clone(), Expr::Integer(j))
    };
    let sum = call(
      "Sum",
      vec![
        summand,
        Expr::List(vec![k, Expr::Integer(1), args[0].clone()].into()),
      ],
    );
    let expanded = call1("Expand", sum);
    return crate::evaluator::evaluate_expr_to_expr(&expanded);
  }

  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n,
    Some(_) => {
      // HarmonicNumber[n, r] = Zeta[r] - HurwitzZeta[r, n+1]. At a negative
      // integer n the Hurwitz zeta has a pole for a positive order r, so the
      // harmonic number diverges to ComplexInfinity. (For r <= 0 it is a
      // finite Faulhaber polynomial, left to the existing handling; a symbolic
      // order stays unevaluated.)
      let order_is_positive = match args.get(1) {
        None => true, // the 1-argument form has order 1
        Some(r_expr) => matches!(expr_to_i128(r_expr), Some(r) if r >= 1),
      };
      if order_is_positive {
        return Ok(id_expr("ComplexInfinity"));
      }
      return Ok(unevaluated("HarmonicNumber", args));
    }
    None => {
      return Ok(unevaluated("HarmonicNumber", args));
    }
  };

  let r = if args.len() == 2 {
    if let Some(r) = expr_to_i128(&args[1]) {
      r
    } else {
      // A non-integer order with a non-negative integer n: the generalized
      // harmonic number is the finite sum Sum_{i=1}^n i^(-r).
      let order = &args[1];
      // An inexact (machine-real) order numericizes for any n.
      if harmonic_arg_is_inexact(order)
        && let Some(rv) = expr_to_num(order)
      {
        let mut acc = 0.0_f64;
        for i in 1..=n {
          acc += (i as f64).powf(-rv);
        }
        return Ok(Expr::Real(acc));
      }
      // An inexact complex order: the same sum, term i^-r = e^(-r Log[i]).
      if let Some(v) = harmonic_complex_order_sum(n, order) {
        return Ok(v);
      }
      // An exact non-integer order (symbolic, rational, Pi, …) is rendered
      // expanded by wolframscript only for small n (n <= 4); larger n stays
      // symbolic.
      if n <= 4 {
        let mut terms: Vec<Expr> = Vec::with_capacity(n as usize);
        let unbounded = matches!(order, Expr::Identifier(o) if o == "Infinity");
        for i in 1..=n {
          if unbounded {
            terms.push(pow2(
              pow2(Expr::Integer(i), order.clone()),
              Expr::Integer(-1),
            ));
          } else if i == 1 {
            terms.push(Expr::Integer(1));
          } else {
            let neg_order = neg(order.clone());
            terms.push(pow2(Expr::Integer(i), neg_order));
          }
        }
        let sum = match terms.len() {
          0 => Expr::Integer(0),
          1 => terms.pop().unwrap(),
          _ => plus(terms),
        };
        return crate::evaluator::evaluate_expr_to_expr(&sum);
      }
      return Ok(unevaluated("HarmonicNumber", args));
    }
  } else {
    1
  };

  if n == 0 {
    return Ok(Expr::Integer(0));
  }
  if n == 1 {
    return Ok(Expr::Integer(1));
  }
  // An index or order past the machine integers stays as it is; otherwise
  // the sum has about n·|r|·log2(n) bits, which have to fit in memory.
  if i64::try_from(r).is_err() || i64::try_from(n).is_err() {
    return Ok(unevaluated("HarmonicNumber", args));
  }
  crate::evaluator::reserve_memory(
    (n as f64 * r.unsigned_abs() as f64 * (n as f64).log2() / 8.0)
      .min(u128::MAX as f64) as u128,
  )?;

  // Compute as exact rational: sum of 1/k^r for k = 1 to n
  // Use BigInt numerator and denominator
  let (mut num, mut den) = (BigInt::from(0), BigInt::from(1));
  if r >= 0 {
    // Standard case: sum of 1/k^r, by halves so that the products stay
    // balanced.
    fn halves(from: i128, to: i128, r: usize) -> (BigInt, BigInt) {
      if from == to {
        return (BigInt::from(1), num_traits::pow::pow(BigInt::from(from), r));
      }
      let middle = from + (to - from) / 2;
      let (n1, d1) = halves(from, middle, r);
      let (n2, d2) = halves(middle + 1, to, r);
      let sum = &n1 * &d2 + &n2 * &d1;
      rat_reduce_bigint(&sum, &(d1 * d2))
    }
    (num, den) = halves(1, n, r as usize);
  } else {
    // Negative r: sum of k^|r| (each term is an integer, result is integer)
    let abs_r = r.unsigned_abs() as usize;
    for k in 1..=n {
      let k_big = BigInt::from(k);
      let k_pow = num_traits::pow::pow(k_big, abs_r);
      num += k_pow;
    }
  }

  // Convert to our representation
  if den == BigInt::from(1) {
    Ok(bigint_to_expr(num))
  } else {
    Ok(call(
      "Rational",
      vec![bigint_to_expr(num), bigint_to_expr(den)],
    ))
  }
}

/// MultipleHarmonicNumber[n, {s1, …, sk}] - the finite multiple harmonic sum
///   Sum over  n ≥ i1 > i2 > … > ik ≥ 1  of  Product_j 1/ij^sj
/// (strictly decreasing indices). The one-argument form
/// MultipleHarmonicNumber[n] uses the weight {1}, i.e. the ordinary harmonic
/// number H_n. Only a non-negative integer `n` and a list of integer weights are
/// evaluated; anything else stays unevaluated.
pub fn multiple_harmonic_number_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("MultipleHarmonicNumber", args);
  if let Some(weights) = args.get(1) {
    // A symbol may still become a list or an integer (a string is let be).
    let undecided = |e: &Expr| {
      matches!(
        e,
        Expr::Identifier(_) | Expr::String(_) | Expr::FunctionCall { .. }
      ) && !crate::functions::predicate_ast::is_numeric_q(e)
    };
    let listed = matches!(weights, Expr::List(_));
    if !listed && !undecided(weights) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "MultipleHarmonicNumber::list: List expected at position 2 in ",
        &unevaluated(),
        ".",
      ));
    }
    let n = &args[0];
    if listed
      && let Some(factors) = args.get(2)
      && !matches!(factors, Expr::List(_))
      && !undecided(factors)
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "MultipleHarmonicNumber::list: List expected at position 3 in ",
        &unevaluated(),
        ".",
      ));
      return Ok(unevaluated());
    }
    let single = matches!(weights, Expr::List(w) if w.len() == 1);
    if !single && expr_to_i128(n).is_none() && !undecided(n) {
      crate::emit_message(&crate::syntax::format_message_slots(
        "MultipleHarmonicNumber::intarg: Argument {} of \
         MultipleHarmonicNumber[{}, …] must be an integer.",
        &[n, n],
      ));
    }
    if !listed {
      return Ok(unevaluated());
    }
  }
  if args.is_empty() || args.len() > 3 {
    return Ok(unevaluated());
  }
  // Factors of 1 change nothing.
  if let [n, Expr::List(weights), Expr::List(factors)] = args
    && weights.len() == factors.len()
    && factors.iter().all(|x| matches!(x, Expr::Integer(1)))
  {
    let plain = [n.clone(), args[1].clone()];
    return crate::quietly(|| multiple_harmonic_number_ast(&plain));
  }
  // `n` must be a non-negative integer; otherwise a single weight r makes
  // it HarmonicNumber[n, r] (HarmonicNumber[n] for r = 1).
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n,
    _ => {
      let weight = match args {
        [_] => Some(Expr::Integer(1)),
        [_, Expr::List(w)] if w.len() == 1 => Some(w[0].clone()),
        _ => None,
      };
      return match weight {
        Some(Expr::Integer(1)) => crate::evaluator::evaluate_function_call_ast(
          "HarmonicNumber",
          &args[..1],
        ),
        Some(r) => crate::evaluator::evaluate_function_call_ast(
          "HarmonicNumber",
          &[args[0].clone(), r],
        ),
        None => Ok(unevaluated()),
      };
    }
  };
  // Weights that are other numbers: each index is followed by the sum over
  // the smaller ones, `1/4 + (1 + 1/Sqrt[2])/9` for the weights 2 and 1/2.
  if let [_, Expr::List(weights)] = args
    && weights.len() > 1
    && n <= 1000
    && weights.iter().any(|w| expr_to_i128(w).is_none())
    && weights
      .iter()
      .all(crate::functions::predicate_ast::is_numeric_q)
  {
    let reciprocal = |k: i128, w: &Expr| {
      div2(Expr::Integer(1), pow2(Expr::Integer(k), w.clone()))
    };
    // The sums up to each bound, from the last weight on.
    let mut inner: Vec<Expr> = vec![Expr::Integer(1); n as usize + 1];
    for weight in weights.iter().rev() {
      let mut sums = vec![Expr::Integer(0)];
      let mut terms: Vec<Expr> = Vec::new();
      for k in 1..=n {
        terms
          .push(times2(reciprocal(k, weight), inner[k as usize - 1].clone()));
        sums.push(crate::evaluator::evaluate_expr_to_expr(&plus(
          terms.clone(),
        ))?);
      }
      inner = sums;
    }
    return Ok(inner.pop().unwrap_or(Expr::Integer(0)));
  }
  // Weight list: {1} for the one-argument form, otherwise a list of
  // integers.
  let exps: Vec<i32> = if args.len() == 1 {
    vec![1]
  } else if let Expr::List(items) = &args[1] {
    if items.is_empty() {
      return Ok(unevaluated());
    }
    let mut v = Vec::with_capacity(items.len());
    for it in items {
      match expr_to_i128(it) {
        Some(s) => match i32::try_from(s) {
          Ok(s) => v.push(s),
          Err(_) => return Ok(unevaluated()),
        },
        // Of one weight that is no integer it is a harmonic number, whose
        // first ones are written out.
        None if items.len() == 1 && args.len() == 2 => {
          let number = crate::functions::predicate_ast::is_numeric_q(it);
          return if n < 5 || number {
            let terms = (1..=n)
              .map(|k| {
                div2(Expr::Integer(1), pow2(Expr::Integer(k), it.clone()))
              })
              .collect();
            crate::evaluator::evaluate_expr_to_expr(&plus(terms))
          } else {
            crate::evaluator::evaluate_function_call_ast(
              "HarmonicNumber",
              &[args[0].clone(), it.clone()],
            )
          };
        }
        None => return Ok(unevaluated()),
      }
    }
    v
  } else {
    return Ok(unevaluated());
  };

  // MultipleHarmonicNumber[n, {s…}, {x…}]: each index ij also contributes
  // the factor xj^ij.
  let xs: Vec<Expr> = match args.get(2) {
    None => Vec::new(),
    Some(Expr::List(items)) if items.len() == exps.len() => items.to_vec(),
    Some(_) => return Ok(unevaluated()),
  };

  // Past the machine integers a single weight is the harmonic number of
  // that order, which stays symbolic; deeper sums stay as they are.
  if i64::try_from(n).is_err() {
    return match (exps.as_slice(), xs.is_empty()) {
      ([1], true) => crate::evaluator::evaluate_expr_to_expr(&call1(
        "HarmonicNumber",
        args[0].clone(),
      )),
      ([s], true) => crate::evaluator::evaluate_expr_to_expr(&call(
        "HarmonicNumber",
        vec![args[0].clone(), Expr::Integer(i128::from(*s))],
      )),
      _ => Ok(unevaluated()),
    };
  }
  // One term per strictly decreasing index tuple: n^k / k! of them.
  let tuples = (1..=exps.len()).fold(1.0f64, |acc, j| {
    acc * (n as f64 - j as f64 + 1.0).max(0.0) / j as f64
  });
  crate::evaluator::reserve_memory(
    (tuples * std::mem::size_of::<Expr>() as f64).min(u128::MAX as f64) as u128,
  )?;

  // Recursively enumerate each strictly-decreasing index tuple, accumulating
  // its value ∏ ij^-sj (times ∏ xj^ij).
  fn gen_terms(
    exps: &[i32],
    xs: &[Expr],
    max_i: i128,
    value: &(BigInt, BigInt),
    powers: &mut Vec<Expr>,
    terms: &mut Vec<Expr>,
  ) {
    let Some((&s, rest)) = exps.split_first() else {
      let unit = div2(
        bigint_to_expr(value.0.clone()),
        bigint_to_expr(value.1.clone()),
      );
      terms.push(if powers.is_empty() {
        unit
      } else {
        let mut factors = powers.clone();
        factors.push(unit);
        times(factors)
      });
      return;
    };
    // Leave room for the `rest.len()` smaller indices still to be chosen.
    let mut i = rest.len() as i128 + 1;
    while i <= max_i {
      let power = BigInt::from(i).pow(s.unsigned_abs());
      let next = if s < 0 {
        (&value.0 * power, value.1.clone())
      } else {
        (value.0.clone(), &value.1 * power)
      };
      if let Some(x) = xs.first() {
        powers.push(pow2(x.clone(), Expr::Integer(i)));
      }
      let rest_xs = if xs.is_empty() { xs } else { &xs[1..] };
      gen_terms(rest, rest_xs, i - 1, &next, powers, terms);
      if !xs.is_empty() {
        powers.pop();
      }
      i += 1;
    }
  }
  let mut terms: Vec<Expr> = Vec::new();
  gen_terms(
    &exps,
    &xs,
    n,
    &(BigInt::from(1), BigInt::from(1)),
    &mut Vec::new(),
    &mut terms,
  );
  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(terms))
}

/// AlternatingHarmonicNumber[n] - Sum[(-1)^(k+1)/k, {k,1,n}].
/// AlternatingHarmonicNumber[n, r] - Sum[(-1)^(k+1)/k^r, {k,1,n}].
/// AlternatingHarmonicNumber[n, r, x] - Sum[(-1)^(k+1) x^k/k^r, {k,1,n}].
///
/// Only exact arguments are evaluated: wolframscript routes Real n/r through
/// its internal Hurwitz-zeta closed form (and an analytic continuation for
/// non-integer n), whose float rounding differs from direct summation in the
/// last digits, so Real n/r stay unevaluated here.
pub fn alternating_harmonic_number_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = unevaluated("AlternatingHarmonicNumber", args);
  // `1^Infinity` has no value.
  if let [_, order] = args
    && crate::functions::calculus_ast::is_infinity(order)
  {
    return crate::evaluator::evaluate_expr_to_expr(&pow2(
      Expr::Integer(1),
      order.clone(),
    ));
  }

  // Exact negation of the order r, used to build k^(-r) terms.
  fn negate_exact(r: &Expr) -> Option<Expr> {
    match r {
      Expr::Integer(p) => Some(Expr::Integer(-p)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        let p = expr_to_bigint(&args[0])?;
        Some(call("Rational", vec![bigint_to_expr(-p), args[1].clone()]))
      }
      _ => None,
    }
  }

  // Sum[(-1)^(k+1) x^k / k^r] built term by term; Woxi's Plus fold keeps
  // wolframscript's term order (e.g. 1 - 1/Sqrt[2] + 1/Sqrt[3]) and handles
  // exact, Real, and complex x uniformly.
  fn build_alternating_sum(n: i128, neg_r: &Expr, x: Option<&Expr>) -> Expr {
    let mut terms = Vec::new();
    for k in 1..=n {
      let k_pow = pow2(Expr::Integer(k), neg_r.clone());
      let mut factors = Vec::new();
      if k % 2 == 0 {
        factors.push(Expr::Integer(-1));
      }
      if let Some(x) = x {
        factors.push(pow2(x.clone(), Expr::Integer(k)));
      }
      factors.push(k_pow);
      terms.push(if factors.len() == 1 {
        factors.pop().unwrap()
      } else {
        times(factors)
      });
    }
    plus(terms)
  }

  let is_exact_order = |r: &Expr| {
    expr_to_i128(r).is_some()
      || matches!(r, Expr::FunctionCall { name, args }
           if name == "Rational" && args.len() == 2)
  };

  // An order past the machine integers: the first term alone is 1, any
  // longer sum stays as it is (each further term is a power k^r).
  if args.len() == 2
    && matches!(&args[1], Expr::Integer(r) if i64::try_from(*r).is_err())
      | matches!(&args[1], Expr::BigInteger(_))
  {
    return Ok(match expr_to_i128(&args[0]) {
      Some(0) => Expr::Integer(0),
      Some(1) => Expr::Integer(1),
      _ => unevaluated,
    });
  }

  // An index past the machine integers is not summed term by term.
  if matches!(&args[0], Expr::Integer(n) if i64::try_from(*n).is_err())
    || matches!(&args[0], Expr::BigInteger(_))
  {
    return Ok(unevaluated);
  }

  // Order 1 is the harmonic number of one argument, and a negative order
  // is not summed.
  if let [n, order @ Expr::Integer(r)] = args
    && !matches!(n, Expr::Identifier(s) if s == "Infinity")
  {
    if *r < -1 && !matches!(n, Expr::Integer(0..=4)) {
      return Ok(unevaluated);
    }
    if matches!(order, Expr::Integer(1)) {
      return alternating_harmonic_number_ast(std::slice::from_ref(n));
    }
  }

  // n = Infinity: closed forms via DirichletEta / PolyLog.
  let is_infinity = matches!(&args[0],
    Expr::Identifier(n) | Expr::Constant(n) if n == "Infinity");
  if is_infinity {
    let log2 = call1("Log", Expr::Integer(2));
    match args.len() {
      1 => return crate::evaluator::evaluate_expr_to_expr(&log2),
      2 => {
        let r = &args[1];
        if matches!(r, Expr::Real(_) | Expr::BigFloat(_, _)) {
          return Ok(unevaluated);
        }
        if expr_to_i128(r) == Some(1) {
          return crate::evaluator::evaluate_expr_to_expr(&log2);
        }
        // Eta[r] in wolframscript's form: ((-2 + 2^r) Zeta[r])/2^r
        let two_pow_r = |exp: Expr| pow2(Expr::Integer(2), exp);
        let eta = times(vec![
          plus(vec![Expr::Integer(-2), two_pow_r(r.clone())]),
          call1("Zeta", r.clone()),
          two_pow_r(neg(r.clone())),
        ]);
        return crate::evaluator::evaluate_expr_to_expr(&eta);
      }
      _ => {
        // Sum[(-1)^(k+1) x^k/k^r, {k,1,Infinity}] = -PolyLog[r, -x]
        let poly_log = times(vec![
          Expr::Integer(-1),
          call("PolyLog", vec![args[1].clone(), neg(args[2].clone())]),
        ]);
        return crate::evaluator::evaluate_expr_to_expr(&poly_log);
      }
    }
  }

  // A machine real index: AlternatingHarmonicNumber[x] =
  // Log[2] - (-1)^x LerchPhi[-1, 1, x + 1], with
  // LerchPhi[-1, 1, a] = (Digamma[(a + 1)/2] - Digamma[a/2])/2 (a > 0). A negative
  // integer -n gives -AlternatingHarmonicNumber[n - 1], as in wolframscript.
  if args.len() == 1
    && let Expr::Real(x) = &args[0]
    && x.is_finite()
  {
    let x = *x;
    if x == x.round() && x.abs() < 1e6 {
      let m = if x >= 0.0 { x } else { -x - 1.0 };
      let mut sum = 0.0;
      for k in 1..=(m as i64) {
        let t = 1.0 / k as f64;
        sum += if k % 2 == 0 { -t } else { t };
      }
      return Ok(Expr::Real(if x >= 0.0 { sum } else { -sum }));
    }
    let a = x + 1.0;
    let mut phi = (digamma(f64::midpoint(a, 1.0)) - digamma(a / 2.0)) / 2.0;
    // wolframscript's LerchPhi divides by |a + n| (it uses
    // ((a + n)^2)^(s/2)), so the terms with a + n < 0 change sign.
    let mut n = 0.0;
    while a + n < 0.0 && n < 1e6 {
      let sign = if (n as i64) % 2 == 0 { 1.0 } else { -1.0 };
      phi -= 2.0 * sign / (a + n);
      n += 1.0;
    }
    let (c, s) = (
      (std::f64::consts::PI * x).cos(),
      (std::f64::consts::PI * x).sin(),
    );
    let re = std::f64::consts::LN_2 - c * phi;
    let im = -s * phi;
    return Ok(crate::functions::math_ast::build_complex_float_expr(re, im));
  }

  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n,
    // Negative integers and all non-exact-integer arguments stay symbolic
    // (wolframscript leaves AlternatingHarmonicNumber[-3] unevaluated too).
    _ => return Ok(unevaluated),
  };

  if args.len() <= 2 {
    // The empty and single-term sums collapse for ANY order, even symbolic:
    // wolframscript gives AlternatingHarmonicNumber[0, x] == 0 and [1, x] == 1.
    if n == 0 {
      return Ok(Expr::Integer(0));
    }
    if n == 1 {
      return Ok(Expr::Integer(1));
    }

    let r_expr = if args.len() == 2 {
      args[1].clone()
    } else {
      Expr::Integer(1)
    };

    if let Some(r) = expr_to_i128(&r_expr) {
      // Exact rational alternating sum, mirroring harmonic_number_ast.
      let (mut num, mut den) = (BigInt::from(0), BigInt::from(1));
      if r >= 0 {
        for k in 1..=n {
          let k_pow = num_traits::pow::pow(BigInt::from(k), r as usize);
          let signed = if k % 2 == 0 {
            -den.clone()
          } else {
            den.clone()
          };
          (num, den) = (&num * &k_pow + signed, &den * &k_pow);
          (num, den) = rat_reduce_bigint(&num, &den);
        }
      } else {
        // Negative order: alternating power sum, always an integer.
        for k in 1..=n {
          let k_pow =
            num_traits::pow::pow(BigInt::from(k), r.unsigned_abs() as usize);
          if k % 2 == 0 {
            num -= k_pow;
          } else {
            num += k_pow;
          }
        }
      }
      return if den == BigInt::from(1) {
        Ok(bigint_to_expr(num))
      } else {
        Ok(call(
          "Rational",
          vec![bigint_to_expr(num), bigint_to_expr(den)],
        ))
      };
    }

    // Rational order: term-built symbolic sum (1 - 1/Sqrt[2] + 1/Sqrt[3]).
    if let Some(neg_r) = negate_exact(&r_expr) {
      let sum = build_alternating_sum(n, &neg_r, None);
      return crate::evaluator::evaluate_expr_to_expr(&sum);
    }
    return Ok(unevaluated);
  }

  // Three arguments: wolframscript only evaluates for concrete numeric x
  // (AlternatingHarmonicNumber[1, r, x] stays unevaluated).
  let r_expr = &args[1];
  let x = &args[2];
  if !is_exact_order(r_expr)
    || !crate::functions::predicate_ast::is_numeric_q(x)
  {
    return Ok(unevaluated);
  }
  if n == 0 {
    return Ok(Expr::Integer(0));
  }
  let Some(neg_r) = negate_exact(r_expr) else {
    return Ok(unevaluated);
  };
  let sum = build_alternating_sum(n, &neg_r, Some(x));
  crate::evaluator::evaluate_expr_to_expr(&sum)
}

/// HyperHarmonicNumber[r, n] - the hyperharmonic number H_n^(r): r-fold
/// iterated partial sums of the harmonic series.
/// HyperHarmonicNumber[r, n, s] - iterated sums over the base 1/k^s.
/// HyperHarmonicNumber[r, n, s, x] - iterated sums over the base x^k/k^s.
///
/// Evaluated via the coefficient form
/// Sum[Binomial[n - k + r - 1, r - 1] x^k / k^s, {k, 1, n}].
///
/// NOTE the argument order: the ORDER r comes first (wolframscript's
/// convention), so HyperHarmonicNumber[1, n] == HarmonicNumber[n].
///
/// Only exact arguments are evaluated: wolframscript computes Real arguments
/// through digamma/Gamma closed forms whose float rounding differs from
/// direct summation in the last digits, so Reals stay unevaluated here.
/// A symbolic s with r >= 1 and n >= 1 also stays unevaluated — wolframscript
/// leaks the internal System`HarmonicNumberDump`MQHN[...] symbol for it,
/// which is a bug not worth reproducing.
pub fn hyper_harmonic_number_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = unevaluated("HyperHarmonicNumber", args);

  let contains_real = |e: &Expr| -> bool {
    fn walk(e: &Expr) -> bool {
      match e {
        Expr::Real(_) | Expr::BigFloat(_, _) => true,
        Expr::BinaryOp { left, right, .. } => walk(left) || walk(right),
        Expr::UnaryOp { operand, .. } => walk(operand),
        Expr::FunctionCall { args, .. } | Expr::List(args) => {
          args.iter().any(walk)
        }
        _ => false,
      }
    }
    walk(e)
  };
  if args.iter().any(contains_real) {
    return Ok(unevaluated);
  }

  // The first order is the harmonic number, of any index.
  if (2..=3).contains(&args.len()) && matches!(&args[0], Expr::Integer(1)) {
    return crate::evaluator::evaluate_function_call_ast(
      "HarmonicNumber",
      &args[1..],
    );
  }

  // The order r and the index n must be concrete non-negative integers.
  let (Some(r), Some(n)) = (expr_to_i128(&args[0]), expr_to_i128(&args[1]))
  else {
    return Ok(unevaluated);
  };
  if r < 0 || n < 0 {
    return Ok(unevaluated);
  }
  // An index past the machine integers: the closed form
  // Binomial[n + r - 1, r - 1] (HarmonicNumber[n + r - 1] - H_(r-1)),
  // whose harmonic number stays symbolic.
  if args.len() == 2
    && r >= 1
    && n >= 1
    && (i64::try_from(n).is_err() || i64::try_from(r).is_err())
  {
    let top = Expr::Integer(n + r - 1);
    let form = times2(
      call("Binomial", vec![top.clone(), Expr::Integer(r - 1)]),
      plus2(
        call1("HarmonicNumber", top),
        neg(call1("HarmonicNumber", Expr::Integer(r - 1))),
      ),
    );
    return crate::evaluator::evaluate_expr_to_expr(&form);
  }

  let s = if args.len() >= 3 {
    args[2].clone()
  } else {
    Expr::Integer(1)
  };
  let x = args.get(3);

  // The empty sum is 0 for any s and x, even symbolic ones.
  if n == 0 {
    return Ok(Expr::Integer(0));
  }

  let neg_s = |s: &Expr| -> Expr {
    match s {
      Expr::Integer(p) => Expr::Integer(-p),
      _ => neg(s.clone()),
    }
  };

  // r = 0 is the plain base term x^n / n^s; wolframscript evaluates it even
  // for symbolic s and x (e.g. HyperHarmonicNumber[0, 5, s] -> 5^(-s)).
  if r == 0 {
    let n_pow = pow2(Expr::Integer(n), neg_s(&s));
    let term = match x {
      Some(x) => times(vec![pow2(x.clone(), Expr::Integer(n)), n_pow]),
      None => n_pow,
    };
    return crate::evaluator::evaluate_expr_to_expr(&term);
  }

  // r >= 1: the exponent s must be an exact Integer/Rational, and x (when
  // present) a concrete numeric value.
  let s_is_exact = expr_to_i128(&s).is_some()
    || matches!(&s, Expr::FunctionCall { name, args }
         if name == "Rational" && args.len() == 2);
  if !s_is_exact {
    return Ok(unevaluated);
  }
  if let Some(x) = x
    && !crate::functions::predicate_ast::is_numeric_q(x)
  {
    return Ok(unevaluated);
  }

  // Binomial[n - k + r - 1, r - 1] as an exact BigInt.
  let binom = |m: i128, j: i128| -> BigInt {
    let mut acc = BigInt::from(1);
    for i in 0..j {
      acc = acc * BigInt::from(m - i) / BigInt::from(i + 1);
    }
    acc
  };

  let neg_s = neg_s(&s);
  let mut terms = Vec::new();
  for k in 1..=n {
    let coeff = bigint_to_expr(binom(n - k + r - 1, r - 1));
    let k_pow = pow2(Expr::Integer(k), neg_s.clone());
    let mut factors = vec![coeff];
    if let Some(x) = x {
      factors.push(pow2(x.clone(), Expr::Integer(k)));
    }
    factors.push(k_pow);
    terms.push(times(factors));
  }
  let sum = plus(terms);
  crate::evaluator::evaluate_expr_to_expr(&sum)
}

/// Prime[n] - Returns the nth prime number
pub fn prime_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Prime expects exactly 1 argument".into(),
    ));
  }
  let unevaluated = unevaluated("Prime", args);
  // Prime requires an exact positive integer index. wolframscript rejects
  // every Real argument with Prime::intpp, even an integer-valued one like
  // 3.0, so do NOT coerce Reals to integers here.
  if let Some(n) = expr_to_i128(&args[0])
    && n >= 1
  {
    // wolframscript gives the primes below 2^63 only: past their count,
    // PrimePi[2^63], the call stays as it is.
    if n > 216_289_611_853_439_384 {
      return Ok(unevaluated);
    }
    return Ok(Expr::Integer(nth_prime(n)));
  }
  if matches!(&args[0], Expr::BigInteger(b) if b.sign() == num_bigint::Sign::Plus)
  {
    return Ok(unevaluated);
  }
  // Every other number (non-positive integer, rational, real, complex) is
  // rejected with Prime::intpp; non-numbers such as Pi, Sqrt[2] or x stay
  // unevaluated silently.
  if crate::functions::predicate_ast::is_numeric_expr(&args[0]) {
    crate::emit_message(&crate::syntax::message_with_expr_2d(
      "Prime::intpp: Positive integer argument expected in ",
      &unevaluated,
      ".",
    ));
  }
  Ok(unevaluated)
}

/// Fibonacci[n] - Returns the nth Fibonacci number.
/// Fibonacci[n, x] - Returns the nth Fibonacci polynomial in x.
///
/// The Fibonacci polynomials satisfy F_0(x) = 0, F_1(x) = 1, and
/// F_n(x) = x * F_{n-1}(x) + F_{n-2}(x). For negative indices,
/// F_{-n}(x) = (-1)^{n+1} F_n(x). When `x` is itself an integer or
/// rational, the recurrence collapses to a single number.
pub fn fibonacci_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 2 {
    return fibonacci_polynomial_ast(&args[0], &args[1]);
  }

  // Inexact argument: the analytic continuation
  // Fibonacci[x] = (phi^x - Cos[pi x] phi^-x) / Sqrt[5], where phi is the
  // golden ratio. This is what wolframscript returns for non-integer (and
  // for N[Fibonacci[1/2]], which first numericizes the index to a Real).
  if let Some(v) =
    crate::functions::math_ast::orthogonal_bigfloat::inexact_orthogonal_value(
      "Fibonacci",
      args,
    )
  {
    return Ok(v);
  }

  match expr_to_i128(&args[0]) {
    // An index this large has a result of tens of gigabytes; wolframscript
    // answers Overflow[] for Fibonacci[10^20 + 1] rather than compute it.
    Some(n) if n.unsigned_abs() >= 1 << 36 => Ok(call("Overflow", vec![])),
    Some(n) => {
      if n < 0 {
        let pos_n = (-n) as u128;
        let fib = fibonacci_number_bigint(pos_n);
        let sign = if pos_n.is_multiple_of(2) {
          BigInt::from(-1)
        } else {
          BigInt::from(1)
        };
        Ok(bigint_to_expr(sign * fib))
      } else {
        Ok(bigint_to_expr(fibonacci_number_bigint(n as u128)))
      }
    }
    None => Ok(unevaluated("Fibonacci", args)),
  }
}

/// `Fibonacci[ν, x]` or `LucasL[ν, x]` with a machine number for `ν` and a
/// symbolic `x`, written out with `u = x + Sqrt[x^2 + 4]`:
/// `2^-ν u^ν ∓ Cos[ν Pi] 2^ν u^-ν`, over the root for `Fibonacci`.
fn inexact_degree_form(
  head: &str,
  degree: &Expr,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let machine =
    super::try_extract_complex_float(degree).is_some() && contains_real(degree);
  if !machine || crate::functions::predicate_ast::is_numeric_q(x) {
    return Ok(None);
  }
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let fibonacci = head == "Fibonacci";
  if matches!(degree, Expr::Real(v) if *v == 0.0) {
    return Ok(Some(Expr::Real(if fibonacci { 0.0 } else { 2.0 })));
  }
  let root = eval(&call1(
    "Sqrt",
    plus2(Expr::Integer(4), pow2(x.clone(), Expr::Integer(2))),
  ))?;
  let base = plus2(x.clone(), root.clone());
  let minus_degree = eval(&neg1(degree.clone()))?;
  let two = |e: &Expr| pow2(Expr::Integer(2), e.clone());
  let inverse_two = pow2(two(&minus_degree), Expr::Integer(-1));
  let cosine = call1("Cos", times2(degree.clone(), const_expr("Pi")));
  let sign = Expr::Integer(if fibonacci { -1 } else { 1 });
  let falling = eval(&times(vec![sign, cosine, inverse_two]))?;
  let sum = plus2(
    times2(falling, pow2(base.clone(), minus_degree.clone())),
    times2(eval(&two(&minus_degree))?, pow2(base, degree.clone())),
  );
  eval(&if fibonacci { div2(sum, root) } else { sum }).map(Some)
}

/// Whether `e` has a machine number in it.
fn contains_real(e: &Expr) -> bool {
  match e {
    Expr::Real(_) => true,
    Expr::FunctionCall { args, .. } => args.iter().any(contains_real),
    Expr::BinaryOp { left, right, .. } => {
      contains_real(left) || contains_real(right)
    }
    Expr::UnaryOp { operand, .. } => contains_real(operand),
    _ => false,
  }
}

/// Fibonacci[n, x] - the n-th Fibonacci polynomial evaluated at `x`.
fn fibonacci_polynomial_ast(
  n_arg: &Expr,
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  let Some(n) = expr_to_i128(n_arg) else {
    // A non-integer degree with real inexact arguments is the analytic
    // continuation (phi^n - Cos[n Pi] phi^-n)/Sqrt[x^2 + 4].
    let args = [n_arg.clone(), x.clone()];
    if let Some(v) =
      crate::functions::math_ast::orthogonal_bigfloat::inexact_orthogonal_value(
        "Fibonacci",
        &args,
      )
    {
      return Ok(v);
    }
    if let Some(form) = inexact_degree_form("Fibonacci", n_arg, x)? {
      return Ok(form);
    }
    return Ok(call("Fibonacci", args.to_vec()));
  };
  if n.unsigned_abs() > 1 && numeric_non_number(x) {
    return Ok(call("Fibonacci", vec![n_arg.clone(), x.clone()]));
  }
  reserve_polynomial_degree(n)?;

  // Negative index: F_{-n}(x) = (-1)^{n+1} F_n(x)
  if n < 0 {
    let pos = -n;
    let positive = fibonacci_polynomial_ast(&Expr::Integer(pos), x)?;
    if pos % 2 == 0 {
      // (-1)^{n+1} = -1 when n is even (since -n flips parity to odd)
      return crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[Expr::Integer(-1), positive],
      );
    }
    return Ok(positive);
  }

  if n == 0 {
    return Ok(Expr::Integer(0));
  }
  if n == 1 {
    return Ok(Expr::Integer(1));
  }

  // A symbolic x takes the closed form F_n(x) = Σ_k C(n-1-k, k)
  // x^(n-1-2k), expanded: the recurrence below nests x*b + a unexpanded,
  // and that tree grows like the Fibonacci numbers themselves
  // (Fibonacci[20, x] did not finish).
  if !crate::functions::predicate_ast::is_numeric_expr(x) {
    let n = n as usize;
    let mut terms = Vec::with_capacity(n / 2 + 1);
    let mut c = BigInt::from(1);
    for k in 0..=(n - 1) / 2 {
      let power = (n - 1 - 2 * k) as i128;
      let monomial = match power {
        0 => Expr::Integer(1),
        1 => x.clone(),
        _ => Expr::FunctionCall {
          name: "Power".into(),
          args: vec![x.clone(), Expr::Integer(power)].into(),
        },
      };
      terms.push(Expr::FunctionCall {
        name: "Times".into(),
        args: vec![bigint_to_expr(c.clone()), monomial].into(),
      });
      // C(n-2-k, k+1) = C(n-1-k, k) (n-1-2k)(n-2-2k) / ((k+1)(n-1-k)).
      if 2 * k + 2 < n {
        c = c * (n - 1 - 2 * k) * (n - 2 - 2 * k) / ((k + 1) * (n - 1 - k));
      }
    }
    let sum = crate::evaluator::evaluate_function_call_ast("Plus", &terms)?;
    return crate::evaluator::evaluate_function_call_ast("Expand", &[sum]);
  }

  // Iterative recurrence: a = F_{k-2}, b = F_{k-1}, next = x*b + a, which
  // collapses to a number at every step.
  let mut a = Expr::Integer(0);
  let mut b = Expr::Integer(1);
  for _ in 2..=n {
    let xb = crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[x.clone(), b.clone()],
    )?;
    let next = crate::evaluator::evaluate_function_call_ast("Plus", &[xb, a])?;
    a = b;
    b = next;
  }
  // For symbolic `x`, expand the result so it prints in canonical form.
  if matches!(x, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_)) {
    Ok(b)
  } else {
    crate::evaluator::evaluate_function_call_ast("Expand", &[b])
  }
}

fn fibonacci_number_bigint(n: u128) -> BigInt {
  fibonacci_pair(n).0
}

/// (F(n), F(n + 1)) by fast doubling — F(2k) = F(k) (2 F(k+1) - F(k)),
/// F(2k+1) = F(k)^2 + F(k+1)^2 — walking the bits of n from the top: a
/// logarithmic number of multiplications. Adding the terms one by one
/// took 14 s for F(10^6); this takes a fraction of a second.
fn fibonacci_pair(n: u128) -> (BigInt, BigInt) {
  let mut a = BigInt::from(0); // F(k)
  let mut b = BigInt::from(1); // F(k + 1)
  for bit in (0..128 - n.leading_zeros()).rev() {
    let two_b = &b << 1;
    let c = &a * (&two_b - &a); // F(2k)
    let d = &a * &a + &b * &b; // F(2k + 1)
    if (n >> bit) & 1 == 1 {
      b = &c + &d;
      a = d;
    } else {
      a = c;
      b = d;
    }
  }
  (a, b)
}

/// FactorInteger[n] - Returns the prime factorization of n
pub fn factor_integer_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "FactorInteger expects 1 or 2 arguments".into(),
    ));
  }

  // Only an exact number factors (a list threads): `x`, `Pi` and `1.5`
  // are FactorInteger::exact.
  if !matches!(&args[0], Expr::List(_)) {
    let number_q =
      crate::evaluator::evaluate_function_call_ast("NumberQ", &args[..1])?;
    let exact = matches!(&number_q, Expr::Identifier(t) if t == "True")
      && !super::numeric_utils::contains_inexact_real(&args[0]);
    if !exact {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "FactorInteger::exact: Argument ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[0]),
        crate::syntax::MessagePiece::Text(" in ".to_string()),
        crate::syntax::MessagePiece::Expr(&unevaluated("FactorInteger", args)),
        crate::syntax::MessagePiece::Text(
          " is not an exact number.".to_string(),
        ),
      ]));
      return Ok(unevaluated("FactorInteger", args));
    }
  }

  // FactorInteger[n, GaussianIntegers -> True/False]: factor over the
  // Gaussian integers. `False` behaves like the ordinary 1-argument form.
  if args.len() == 2
    && let Expr::Rule {
      pattern,
      replacement,
    } = &args[1]
    && matches!(pattern.as_ref(), Expr::Identifier(s) if s == "GaussianIntegers")
  {
    return match replacement.as_ref() {
      Expr::Identifier(s) if s == "True" => factor_integer_gaussian(&args[0]),
      _ => factor_integer_ast(&args[..1]),
    };
  }

  // FactorInteger[n, k]: partial factorization, pulling out at most k distinct
  // factors.
  // 0 and 1 have nothing to pull out, and Automatic is the full
  // factorization.
  if args.len() == 2 {
    if matches!(&args[0], Expr::Integer(0 | 1))
      || matches!(&args[1], Expr::Identifier(s) if s == "Automatic")
    {
      return factor_integer_ast(&args[..1]);
    }
    return factor_integer_partial(&args[0], &args[1]);
  }

  match &args[0] {
    Expr::Integer(n) => Ok(factor_integer_i128(*n)),
    Expr::BigInteger(n) => Ok(factor_integer_bigint(n)),
    // Handle Rational[numerator, denominator]
    Expr::FunctionCall {
      name,
      args: rat_args,
    } if name == "Rational" && rat_args.len() == 2 => {
      factor_integer_rational(&rat_args[0], &rat_args[1])
    }
    // A Gaussian integer argument factors over ℤ[i] directly.
    e if extract_gaussian_integer_big(e)
      .is_some_and(|(_, im)| !im.is_zero()) =>
    {
      factor_integer_gaussian(&args[0])
    }
    _ => Ok(unevaluated("FactorInteger", args)),
  }
}

/// Recognize an exact Gaussian integer `re + im I`.
fn extract_gaussian_integer(expr: &Expr) -> Option<(i128, i128)> {
  if let Expr::Integer(n) = expr {
    return Some((*n, 0));
  }
  let ((rn, rd), (in_, id)) = try_extract_complex_exact(expr)?;
  if rd == 1 && id == 1 {
    Some((rn, in_))
  } else {
    None
  }
}

/// `FactorInteger[n, GaussianIntegers -> True]` — factorization over the
/// Gaussian integers ℤ[i]. The result is `{{unit, 1}, {prime, exp}, …}` where
/// the optional leading unit (one of ±1, ±I) is shown only when it is not 1,
/// and the Gaussian primes are sorted by real part, then imaginary part.
/// Works for Gaussian integers of arbitrary size (see
/// [`gaussian_factorization_big`]).
fn factor_integer_gaussian(n_expr: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "FactorInteger",
      vec![
        n_expr.clone(),
        rule_expr(id_expr("GaussianIntegers"), bool_expr(true)),
      ],
    ))
  };

  let Some((a, b)) = extract_gaussian_integer_big(n_expr) else {
    return unevaluated();
  };
  // Zero is returned as a single {0, 1} entry.
  if a.is_zero() && b.is_zero() {
    return Ok(Expr::List(
      vec![Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into())].into(),
    ));
  }
  let Some((unit, gprimes)) = gaussian_factorization_big(&a, &b) else {
    return unevaluated();
  };

  let one = (BigInt::from(1), BigInt::zero());
  let mut factors: Vec<Expr> = Vec::new();
  if unit != one || gprimes.is_empty() {
    factors.push(Expr::List(
      vec![gaussian_big_to_expr(&unit.0, &unit.1)?, Expr::Integer(1)].into(),
    ));
  }
  for ((re, im), e) in gprimes {
    factors.push(Expr::List(
      vec![gaussian_big_to_expr(&re, &im)?, Expr::Integer(e)].into(),
    ));
  }
  Ok(Expr::List(factors.into()))
}

/// Recognize an exact Gaussian integer `re + im I` with arbitrarily large
/// parts.
fn extract_gaussian_integer_big(expr: &Expr) -> Option<(BigInt, BigInt)> {
  match expr {
    Expr::Integer(n) => return Some((BigInt::from(*n), BigInt::zero())),
    Expr::BigInteger(n) => return Some((n.clone(), BigInt::zero())),
    _ => {}
  }
  let ((rn, rd), (in_, id)) = try_extract_complex_exact_big(expr)?;
  let one = BigInt::from(1);
  if rd == one && id == one {
    Some((rn, in_))
  } else {
    None
  }
}

/// Render a Gaussian integer `re + im·I` with BigInt parts as an `Expr`.
fn gaussian_big_to_expr(
  re: &BigInt,
  im: &BigInt,
) -> Result<Expr, InterpreterError> {
  if im.is_zero() {
    return Ok(bigint_to_expr(re.clone()));
  }
  crate::evaluator::evaluate_expr_to_expr(&call(
    "Complex",
    vec![bigint_to_expr(re.clone()), bigint_to_expr(im.clone())],
  ))
}

/// Exact quotient z/w in ℤ[i] (BigInt parts), or None when w does not
/// divide z.
fn gaussian_div_big(
  z: &(BigInt, BigInt),
  w: &(BigInt, BigInt),
) -> Option<(BigInt, BigInt)> {
  let n = &w.0 * &w.0 + &w.1 * &w.1;
  if n.is_zero() {
    return None;
  }
  let re = &z.0 * &w.0 + &z.1 * &w.1;
  let im = &z.1 * &w.0 - &z.0 * &w.1;
  if (&re % &n).is_zero() && (&im % &n).is_zero() {
    Some((re / &n, im / &n))
  } else {
    None
  }
}

/// Rational prime factorization `[(p, e)]` of `|n|` (n != 0), sorted by p.
fn rational_prime_factors_big(n: &BigInt) -> Vec<(BigInt, i128)> {
  let mut out = Vec::new();
  if let Expr::List(pairs) = &factor_integer_bigint(&n.abs()) {
    for pair in pairs {
      if let Expr::List(pe) = pair
        && let (Some(p), Expr::Integer(e)) = (expr_to_bigint(&pe[0]), &pe[1])
        && p > BigInt::from(1)
      {
        out.push((p, *e));
      }
    }
  }
  out
}

/// Canonical Gaussian factorization of a nonzero Gaussian integer `a + b I`:
/// `(unit, [(first-quadrant prime, exponent)])` sorted by (re, im), the
/// order wolframscript uses (e.g. the inert prime 3 sorts between 2 + 3 I
/// and 3 + 2 I).
///
/// The norm a² + b² is factored into rational primes (for a real input the
/// factorization of |a| with doubled exponents), then `a + b I` is
/// trial-divided by the canonical prime representatives:
///   * `p = 2`:         the ramified prime `1 + I`, once per factor 2 of the
///     norm;
///   * `p ≡ 3 (mod 4)`: inert — the rational prime `p`, with half the norm
///     exponent;
///   * `p ≡ 1 (mod 4)`: splits into `s + t I` and `t + s I` with
///     `s² + t² = p`, `0 < s < t`.
///
/// Whatever remains after all divisions is the leading unit.
fn gaussian_factorization_big(
  a: &BigInt,
  b: &BigInt,
) -> Option<((BigInt, BigInt), Vec<((BigInt, BigInt), i128)>)> {
  if a.is_zero() && b.is_zero() {
    return None;
  }
  let rational: Vec<(BigInt, i128)> = if b.is_zero() {
    rational_prime_factors_big(a)
      .into_iter()
      .map(|(p, e)| (p, 2 * e))
      .collect()
  } else if a.is_zero() {
    rational_prime_factors_big(b)
      .into_iter()
      .map(|(p, e)| (p, 2 * e))
      .collect()
  } else {
    rational_prime_factors_big(&(a * a + b * b))
  };

  let zero = BigInt::zero();
  let one = BigInt::from(1);
  let two = BigInt::from(2);
  let four = BigInt::from(4);
  let mut z = (a.clone(), b.clone());
  let mut gprimes: Vec<((BigInt, BigInt), i128)> = Vec::new();
  for (p, e) in rational {
    if p == two {
      let w = (one.clone(), one.clone());
      for _ in 0..e {
        z = gaussian_div_big(&z, &w)?;
      }
      gprimes.push((w, e));
    } else if &p % &four == BigInt::from(3) {
      if e % 2 != 0 {
        return None;
      }
      let w = (p.clone(), zero.clone());
      for _ in 0..(e / 2) {
        z = gaussian_div_big(&z, &w)?;
      }
      gprimes.push((w, e / 2));
    } else {
      let (s, t) = sum_of_two_squares_big(&p)?;
      let w1 = (s.clone(), t.clone());
      let w2 = (t, s);
      let mut k1 = 0i128;
      while k1 < e {
        let Some(q) = gaussian_div_big(&z, &w1) else {
          break;
        };
        z = q;
        k1 += 1;
      }
      for _ in 0..(e - k1) {
        z = gaussian_div_big(&z, &w2)?;
      }
      if k1 > 0 {
        gprimes.push((w1, k1));
      }
      if e - k1 > 0 {
        gprimes.push((w2, e - k1));
      }
    }
  }
  gprimes.sort_by(|x, y| x.0.cmp(&y.0));
  Some((z, gprimes))
}

/// [`gaussian_factorization_big`] restricted to i128 inputs and outputs.
fn gaussian_factorization(
  a: i128,
  b: i128,
) -> Option<((i128, i128), Vec<((i128, i128), i128)>)> {
  use num_traits::ToPrimitive;
  let (unit, gprimes) =
    gaussian_factorization_big(&BigInt::from(a), &BigInt::from(b))?;
  let small = |z: &(BigInt, BigInt)| Some((z.0.to_i128()?, z.1.to_i128()?));
  let unit = small(&unit)?;
  let gprimes = gprimes
    .iter()
    .map(|(p, e)| Some((small(p)?, *e)))
    .collect::<Option<Vec<_>>>()?;
  Some((unit, gprimes))
}

/// Exact quotient z/w in ℤ[i], or None when w does not divide z.
fn gaussian_div(z: (i128, i128), w: (i128, i128)) -> Option<(i128, i128)> {
  let n = w.0 * w.0 + w.1 * w.1;
  let re = z.0 * w.0 + z.1 * w.1;
  let im = z.1 * w.0 - z.0 * w.1;
  if re % n == 0 && im % n == 0 {
    Some((re / n, im / n))
  } else {
    None
  }
}

fn gaussian_mul_checked(
  a: (i128, i128),
  b: (i128, i128),
) -> Option<(i128, i128)> {
  let re = a.0.checked_mul(b.0)?.checked_sub(a.1.checked_mul(b.1)?)?;
  let im = a.0.checked_mul(b.1)?.checked_add(a.1.checked_mul(b.0)?)?;
  Some((re, im))
}

fn gaussian_pow(mut base: (i128, i128), mut e: i128) -> Option<(i128, i128)> {
  let mut acc = (1i128, 0i128);
  while e > 0 {
    if e & 1 == 1 {
      acc = gaussian_mul_checked(acc, base)?;
    }
    e >>= 1;
    if e > 0 {
      base = gaussian_mul_checked(base, base)?;
    }
  }
  Some(acc)
}

/// The first-quadrant associate (re > 0, im >= 0) of a nonzero Gaussian
/// integer.
fn gaussian_first_quadrant(mut z: (i128, i128)) -> (i128, i128) {
  for _ in 0..3 {
    if z.0 > 0 && z.1 >= 0 {
      return z;
    }
    z = (-z.1, z.0); // multiply by I
  }
  z
}

/// Divisors of a Gaussian integer (or of a rational integer over ℤ[i]):
/// one first-quadrant representative per associate class, sorted by
/// (re, im). None for zero, overflow, or too many divisors.
fn gaussian_divisors(a: i128, b: i128) -> Option<Vec<(i128, i128)>> {
  let (_, gprimes) = gaussian_factorization(a, b)?;
  let count: i128 = gprimes.iter().map(|&(_, e)| e + 1).product();
  if count > 4096 {
    return None;
  }
  let mut divisors: Vec<(i128, i128)> = vec![(1, 0)];
  for &(p, e) in &gprimes {
    let mut next = Vec::with_capacity(divisors.len() * (e as usize + 1));
    for d in &divisors {
      let mut acc = *d;
      next.push(acc);
      for _ in 0..e {
        acc = gaussian_mul_checked(acc, p)?;
        next.push(acc);
      }
    }
    divisors = next;
  }
  let mut out: Vec<(i128, i128)> =
    divisors.into_iter().map(gaussian_first_quadrant).collect();
  out.sort_unstable();
  Some(out)
}

/// DivisorSigma over ℤ[i]: k = 0 counts associate classes; k >= 1 uses the
/// multiplicative formula prod (p^(k(e+1)) - 1)/(p^k - 1) over the
/// canonical first-quadrant primes.
fn gaussian_divisor_sigma(k: i128, a: i128, b: i128) -> Option<(i128, i128)> {
  let (_, gprimes) = gaussian_factorization(a, b)?;
  if k == 0 {
    let count: i128 = gprimes.iter().map(|&(_, e)| e + 1).product();
    return Some((count, 0));
  }
  let mut acc = (1i128, 0i128);
  for &(p, e) in &gprimes {
    let num = {
      let (re, im) = gaussian_pow(p, k.checked_mul(e + 1)?)?;
      (re - 1, im)
    };
    let den = {
      let (re, im) = gaussian_pow(p, k)?;
      (re - 1, im)
    };
    let term = gaussian_div(num, den)?;
    acc = gaussian_mul_checked(acc, term)?;
  }
  Some(acc)
}

/// Render a Gaussian integer `re + im·I` as an `Expr` — a bare `Integer` when
/// `im == 0`, otherwise the evaluated `Complex[re, im]`.
fn gaussian_to_expr(re: i128, im: i128) -> Result<Expr, InterpreterError> {
  if im == 0 {
    return Ok(Expr::Integer(re));
  }
  crate::evaluator::evaluate_expr_to_expr(&call(
    "Complex",
    vec![Expr::Integer(re), Expr::Integer(im)],
  ))
}

/// For a prime `p ≡ 1 (mod 4)`, return `(a, b)` with `a² + b² = p` and
/// `0 < a < b` (unique up to order by Fermat's two-square theorem).
///
/// Uses the Hermite–Serret / Cornacchia method: find x with x² ≡ -1 (mod p)
/// from a quadratic non-residue c as x = c^((p-1)/4), then run the Euclidean
/// algorithm on (p, x) until the remainder drops below √p.
fn sum_of_two_squares_big(p: &BigInt) -> Option<(BigInt, BigInt)> {
  let one = BigInt::from(1);
  let four = BigInt::from(4);
  if p <= &one || p % &four != one {
    return None;
  }
  let p_minus_1 = p - &one;
  let half = &p_minus_1 / BigInt::from(2);
  let quarter = &p_minus_1 / &four;
  // Find x with x² ≡ -1 (mod p).
  let mut c = BigInt::from(2);
  let x = loop {
    if &c >= p {
      return None;
    }
    if c.modpow(&half, p) == p_minus_1 {
      break c.modpow(&quarter, p);
    }
    c += &one;
  };
  let root = p.sqrt();
  let (mut r0, mut r1) = (p.clone(), x);
  while r1 > root {
    let r2 = &r0 % &r1;
    r0 = r1;
    r1 = r2;
  }
  let s = r1;
  let rest = p - &s * &s;
  let t = rest.sqrt();
  if &t * &t != rest || s.is_zero() {
    return None;
  }
  Some(if s < t { (s, t) } else { (t, s) })
}

/// `FactorInteger[n, k]` — partial factorization that pulls out at most `k`
/// distinct factors. The full factorization is collapsed by keeping the `k - 1`
/// largest prime powers separate and combining the remaining (smaller) prime
/// powers into a single composite cofactor, e.g. `FactorInteger[60, 2]` →
/// `{{5, 1}, {12, 1}}`. `k = 1` returns `{{n, 1}}` (no factoring). When the
/// number already has `≤ k` distinct primes the full factorization is returned.
///
/// The sign of a negative number goes to the cofactor when there is one and to
/// the last prime power otherwise (`FactorInteger[-12, 3]` is
/// `{{-3, 1}, {2, 2}}`). The numerator and the denominator of a fraction are
/// factored on their own.
fn factor_integer_partial(
  n_expr: &Expr,
  k_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    || Ok(call("FactorInteger", vec![n_expr.clone(), k_expr.clone()]));

  // k must be a positive integer.
  let k = match k_expr {
    Expr::Integer(k) if *k >= 1 => *k,
    _ => return unevaluated(),
  };

  let list_of = |pairs: Vec<(Expr, i128)>| {
    Expr::List(
      pairs
        .into_iter()
        .map(|(p, e)| Expr::List(vec![p, Expr::Integer(e)].into()))
        .collect(),
    )
  };
  // k == 1 never factors: report the number itself.
  if k == 1
    && (matches!(n_expr, Expr::Integer(_))
      || extract_gaussian_integer_big(n_expr).is_some()
      || matches!(n_expr, Expr::FunctionCall { name, .. } if name == "Rational"))
  {
    return Ok(list_of(vec![(n_expr.clone(), 1)]));
  }
  if let Expr::FunctionCall { name, args } = n_expr
    && name == "Rational"
    && let [Expr::Integer(p), Expr::Integer(q)] = &args[..]
    && *q > 1
  {
    let part = |n: i128| -> Option<Vec<(i128, i128)>> {
      let factored =
        factor_integer_partial(&Expr::Integer(n), &Expr::Integer(k)).ok()?;
      let Expr::List(items) = &factored else {
        return None;
      };
      items
        .iter()
        .map(|item| match item {
          Expr::List(pair) => match &pair[..] {
            [Expr::Integer(p), Expr::Integer(e)] => Some((*p, *e)),
            _ => None,
          },
          _ => None,
        })
        .collect()
    };
    let (Some(above), Some(below)) = (part(p.abs()), part(*q)) else {
      return unevaluated();
    };
    let mut pairs: Vec<(Expr, i128)> = above
      .into_iter()
      .filter(|(p, _)| *p != 1)
      .map(|(p, e)| (Expr::Integer(p), e))
      .collect();
    let count = below.len();
    let p_negative = *p < 0;
    for (i, (p, e)) in below.into_iter().enumerate() {
      if p_negative && i + 1 == count {
        let Some(value) = u32::try_from(e).ok().and_then(|e| p.checked_pow(e))
        else {
          return unevaluated();
        };
        pairs.push((make_rational(-1, value), 1));
      } else {
        pairs.push((Expr::Integer(p), -e));
      }
    }
    pairs.sort_by(|(a, _), (b, _)| {
      let value = |e: &Expr| {
        crate::functions::math_ast::try_eval_to_f64(e).unwrap_or(f64::NAN)
      };
      value(a).total_cmp(&value(b))
    });
    return Ok(list_of(pairs));
  }
  let Expr::Integer(signed) = n_expr else {
    return unevaluated();
  };
  let Some(n) = signed.checked_abs() else {
    return unevaluated();
  };

  // Fully factor, then extract the (prime, exponent) pairs (sorted ascending by
  // prime, which `factor_integer_i128` already guarantees).
  let full = factor_integer_i128(n);
  let pairs: Vec<(i128, i128)> = match &full {
    Expr::List(items) => items
      .iter()
      .filter_map(|it| match it {
        Expr::List(pv)
          if pv.len() == 2
            && matches!(pv[0], Expr::Integer(_))
            && matches!(pv[1], Expr::Integer(_)) =>
        {
          match (&pv[0], &pv[1]) {
            (Expr::Integer(p), Expr::Integer(e)) => Some((*p, *e)),
            _ => None,
          }
        }
        _ => None,
      })
      .collect(),
    _ => return unevaluated(),
  };

  let m = pairs.len() as i128;
  let mut result_pairs: Vec<(i128, i128)> = if m <= k {
    // Already few enough distinct primes — full factorization.
    pairs
  } else {
    // Combine the smallest (m - (k - 1)) prime powers into one cofactor and
    // keep the (k - 1) largest prime powers separate. The cofactor divides n,
    // so it cannot overflow i128.
    let n_combine = (m - (k - 1)) as usize;
    let mut cofactor: i128 = 1;
    for &(p, e) in &pairs[..n_combine] {
      cofactor *= p.pow(e as u32);
    }
    let mut out = vec![(cofactor, 1)];
    out.extend_from_slice(&pairs[n_combine..]);
    if *signed < 0 {
      out[0].0 = -cofactor;
    }
    out.sort_by_key(|&(p, _)| p);
    out
  };
  if *signed < 0
    && m <= k
    && let Some((p, e)) = result_pairs.pop()
  {
    result_pairs.insert(0, (-p.pow(e as u32), 1));
  }

  Ok(Expr::List(
    result_pairs
      .into_iter()
      .map(|(p, e)| Expr::List(vec![Expr::Integer(p), Expr::Integer(e)].into()))
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// Factor a rational number p/q: factor numerator and denominator separately,
/// then merge with denominator factors getting negative exponents.
fn factor_integer_rational(
  numer: &Expr,
  denom: &Expr,
) -> Result<Expr, InterpreterError> {
  use std::collections::BTreeMap;

  // Factor numerator and denominator
  let numer_factors = factor_integer_ast(std::slice::from_ref(numer))?;
  let denom_factors = factor_integer_ast(std::slice::from_ref(denom))?;

  // Collect into a map: prime -> exponent
  let mut factor_map: BTreeMap<i128, i128> = BTreeMap::new();
  let mut has_neg_one = false;

  if let Expr::List(pairs) = &numer_factors {
    for pair in pairs {
      if let Expr::List(pv) = pair
        && pv.len() == 2
        && let Expr::Integer(p) = &pv[0]
        && let Expr::Integer(e) = &pv[1]
      {
        if *p == -1 {
          has_neg_one = true;
        } else if *p != 1 {
          // Drop the trivial unit factor from FactorInteger[1] = {{1, 1}};
          // wolframscript: FactorInteger[1/6] = {{2, -1}, {3, -1}}.
          *factor_map.entry(*p).or_insert(0) += e;
        }
      }
    }
  }

  if let Expr::List(pairs) = &denom_factors {
    for pair in pairs {
      if let Expr::List(pv) = pair
        && pv.len() == 2
        && let Expr::Integer(p) = &pv[0]
        && let Expr::Integer(e) = &pv[1]
      {
        if *p == -1 {
          has_neg_one = !has_neg_one;
        } else if *p != 1 {
          *factor_map.entry(*p).or_insert(0) -= e;
        }
      }
    }
  }

  let mut result: Vec<Expr> = Vec::new();

  if has_neg_one {
    result.push(Expr::List(vec![Expr::Integer(-1), Expr::Integer(1)].into()));
  }

  for (prime, exp) in &factor_map {
    if *exp != 0 {
      result.push(Expr::List(
        vec![Expr::Integer(*prime), Expr::Integer(*exp)].into(),
      ));
    }
  }

  Ok(Expr::List(result.into()))
}

fn factor_integer_i128(n: i128) -> Expr {
  if n == 0 {
    // wolframscript: FactorInteger[0] = {{0, 1}} (0 treated as 0^1).
    return Expr::List(
      vec![Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into())].into(),
    );
  }

  // For large integers where trial division would be too slow,
  // delegate to the BigInt path which uses Pollard's rho
  if n.unsigned_abs() > (1u128 << 53) {
    return factor_integer_bigint(&BigInt::from(n));
  }

  let mut factors: Vec<Expr> = Vec::new();
  let mut num = n.unsigned_abs();

  if n < 0 {
    factors.push(Expr::List(vec![Expr::Integer(-1), Expr::Integer(1)].into()));
  }

  if num == 1 {
    if factors.is_empty() {
      // FactorInteger[1] → {{1, 1}}
      factors.push(Expr::List(vec![Expr::Integer(1), Expr::Integer(1)].into()));
    }
    return Expr::List(factors.into());
  }

  // Handle factor of 2
  let mut count = 0i128;
  while num.is_multiple_of(2) {
    count += 1;
    num /= 2;
  }
  if count > 0 {
    factors.push(Expr::List(
      vec![Expr::Integer(2), Expr::Integer(count)].into(),
    ));
  }

  // Handle odd factors (safe for small n where trial division is fast)
  let mut i: u128 = 3;
  while i * i <= num {
    let mut count = 0i128;
    while num.is_multiple_of(i) {
      count += 1;
      num /= i;
    }
    if count > 0 {
      factors.push(Expr::List(
        vec![Expr::Integer(i as i128), Expr::Integer(count)].into(),
      ));
    }
    i += 2;
  }

  if num > 1 {
    factors.push(Expr::List(
      vec![Expr::Integer(num as i128), Expr::Integer(1)].into(),
    ));
  }

  Expr::List(factors.into())
}

/// The cyclotomic split of a number `b^k - 1` or `b^k + 1` (b >= 2,
/// k >= 2): `b^k - 1 = Π_{d | k} Φ_d(b)` and `b^k + 1 = Π Φ_d(b)` over the
/// divisors d of 2k that do not divide k. Each piece is far smaller than
/// the number, so a Mersenne number like 2^500 - 1 factors piece by piece
/// instead of handing a 500-bit composite to Pollard's rho. None when `n`
/// has no such form (or splits into fewer than two pieces).
fn cyclotomic_pieces(n: &BigInt) -> Option<Vec<BigInt>> {
  use num_traits::{One, Pow, Zero};
  let one = BigInt::one();
  let gcd_big = |x: &BigInt, y: &BigInt| {
    let (mut a, mut b) = (x.clone(), y.clone());
    while !b.is_zero() {
      let r = &a % &b;
      a = b;
      b = r;
    }
    a
  };
  if n.bits() < 64 {
    return None;
  }
  let divisors = |k: u64| (1..=k).filter(move |d| k.is_multiple_of(*d));
  let mobius = |mut m: u64| -> i32 {
    let mut mu = 1;
    let mut p = 2;
    while p * p <= m {
      if m.is_multiple_of(p) {
        m /= p;
        if m.is_multiple_of(p) {
          return 0;
        }
        mu = -mu;
      }
      p += 1;
    }
    if m > 1 { -mu } else { mu }
  };
  // Φ_d(b) = Π_{e | d} (b^e - 1)^μ(d/e)
  let cyclotomic = |d: u64, b: &BigInt| -> BigInt {
    let (mut num, mut den) = (BigInt::one(), BigInt::one());
    for e in divisors(d) {
      let term = Pow::pow(b, e) - &one;
      match mobius(d / e) {
        1 => num *= term,
        -1 => den *= term,
        _ => {}
      }
    }
    num / den
  };
  for (sign, m) in [(-1, n + &one), (1, n - &one)] {
    // The largest exponent k with m = b^k (smallest base).
    let bits = m.bits();
    for k in (2..=bits).rev() {
      let b = m.nth_root(k as u32);
      if b < BigInt::from(2) || Pow::pow(&b, k) != m {
        continue;
      }
      // n = b^k + sign·(-1): sign -1 means n = b^k - 1.
      let ds: Vec<u64> = if sign == -1 {
        divisors(k).collect()
      } else {
        divisors(2 * k).filter(|d| k % d != 0).collect()
      };
      let mut pieces: Vec<BigInt> = Vec::new();
      for d in ds {
        let phi = cyclotomic(d, &b);
        // Aurifeuillian split for base 2: with d = 4h, h odd, Φ_d(2)
        // divides 2^(2h) + 1 = (2^h - 2^((h+1)/2) + 1)(2^h + 2^((h+1)/2) + 1).
        if b == BigInt::from(2) && d % 4 == 0 && (d / 4) % 2 == 1 && d > 4 {
          let h = d / 4;
          let a = Pow::pow(&b, h);
          let c = Pow::pow(&b, h.div_ceil(2));
          let lower = gcd_big(&phi, &(&a - &c + &one));
          let upper = &phi / &lower;
          if lower > one && upper > one {
            pieces.push(lower);
            pieces.push(upper);
            continue;
          }
        }
        pieces.push(phi);
      }
      let pieces: Vec<BigInt> =
        pieces.into_iter().filter(|p| *p > one).collect();
      return (pieces.len() >= 2).then_some(pieces);
    }
  }
  None
}

fn factor_integer_bigint(n: &BigInt) -> Expr {
  use num_traits::{One, Signed, Zero};

  // b^k ± 1: factor the cyclotomic pieces separately and merge.
  if n.is_positive()
    && let Some(pieces) = cyclotomic_pieces(n)
  {
    let mut merged: std::collections::BTreeMap<BigInt, i128> =
      std::collections::BTreeMap::new();
    for piece in &pieces {
      if let Expr::List(pairs) = &factor_integer_bigint(piece) {
        for pair in pairs {
          if let Expr::List(pe) = pair
            && let (Some(p), Expr::Integer(e)) =
              (expr_to_bigint(&pe[0]), &pe[1])
          {
            *merged.entry(p).or_insert(0) += e;
          }
        }
      }
    }
    return Expr::List(
      merged
        .into_iter()
        .map(|(p, e)| {
          Expr::List(vec![bigint_to_expr(p), Expr::Integer(e)].into())
        })
        .collect(),
    );
  }

  if n.is_zero() {
    // wolframscript: FactorInteger[0] = {{0, 1}} (0 treated as 0^1).
    return Expr::List(
      vec![Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into())].into(),
    );
  }

  let mut factors: Vec<Expr> = Vec::new();

  if n.is_negative() {
    factors.push(Expr::List(vec![Expr::Integer(-1), Expr::Integer(1)].into()));
  }

  let mut remaining = n.abs();
  let one = BigInt::one();

  if remaining == one {
    return Expr::List(factors.into());
  }

  // Trial division for small primes
  let two = BigInt::from(2);
  let mut count = 0i128;
  while (&remaining % &two).is_zero() {
    count += 1;
    remaining /= &two;
  }
  if count > 0 {
    factors.push(Expr::List(
      vec![Expr::Integer(2), Expr::Integer(count)].into(),
    ));
  }

  let trial_limit = 1_000_000u64;
  let mut i = 3u64;
  while i <= trial_limit {
    let bi = BigInt::from(i);
    if &bi * &bi > remaining {
      break;
    }
    let mut count = 0i128;
    while (&remaining % &bi).is_zero() {
      count += 1;
      remaining /= &bi;
    }
    if count > 0 {
      factors.push(Expr::List(
        vec![Expr::Integer(i as i128), Expr::Integer(count)].into(),
      ));
    }
    i += 2;
  }

  // Factor remaining cofactor using num_prime (Pollard's rho + SQUFOF)
  if remaining > one {
    let remaining_uint = remaining.to_biguint().unwrap();
    let prime_factors = num_prime::nt_funcs::factorize(remaining_uint);
    for (factor, exponent) in prime_factors {
      let factor_bigint = BigInt::from(factor);
      // Merge with existing factor or add new entry
      let mut merged = false;
      for f in &mut factors {
        if let Expr::List(pair) = f {
          let matches = match (&pair[0], &factor_bigint) {
            (Expr::Integer(a), b) => BigInt::from(*a) == *b,
            (Expr::BigInteger(a), b) => a == b,
            _ => false,
          };
          if matches {
            if let Expr::Integer(ref mut exp) = pair[1] {
              *exp += exponent as i128;
            }
            merged = true;
            break;
          }
        }
      }
      if !merged {
        factors.push(Expr::List(
          vec![
            bigint_to_expr(factor_bigint),
            Expr::Integer(exponent as i128),
          ]
          .into(),
        ));
      }
    }
  }

  // Sort factors by prime value
  factors.sort_by(|a, b| {
    let a_val = match a {
      Expr::List(pair) => match &pair[0] {
        Expr::Integer(n) => BigInt::from(*n),
        Expr::BigInteger(n) => n.clone(),
        _ => BigInt::zero(),
      },
      _ => BigInt::zero(),
    };
    let b_val = match b {
      Expr::List(pair) => match &pair[0] {
        Expr::Integer(n) => BigInt::from(*n),
        Expr::BigInteger(n) => n.clone(),
        _ => BigInt::zero(),
      },
      _ => BigInt::zero(),
    };
    a_val.cmp(&b_val)
  });

  Expr::List(factors.into())
}

// ─── IntegerPartitions ─────────────────────────────────────────────
// IntegerPartitions[n] — all partitions of n
// IntegerPartitions[n, k] — partitions with at most k parts
// IntegerPartitions[n, {k}] — partitions with exactly k parts
// IntegerPartitions[n, {kmin, kmax}] — partitions with kmin..kmax parts
// IntegerPartitions[n, kspec, {d1, d2, ...}] — using only given elements
// kspec can be All (equivalent to no constraint)
pub fn integer_partitions_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A negative count -m gives the last m partitions.
  if let Some(Expr::Integer(m)) = args.get(3)
    && *m < 0
  {
    let all = integer_partitions_ast(&args[..3])?;
    let Expr::List(parts) = &all else {
      return Ok(unevaluated("IntegerPartitions", args));
    };
    let skip = parts.len().saturating_sub(m.unsigned_abs() as usize);
    return Ok(Expr::List(
      parts.iter().skip(skip).cloned().collect::<Vec<_>>().into(),
    ));
  }
  let not_rational = |e: &Expr| expr_to_rational(e).is_none();
  if let Some(parts) = args.get(2)
    && !matches!(parts, Expr::Identifier(s) if s == "All")
    && !not_rational(&args[0])
    && match parts {
      Expr::List(items) => items.iter().any(not_rational),
      single => not_rational(single),
    }
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "IntegerPartitions::rseq: Position 3 of ",
      &unevaluated("IntegerPartitions", args),
      " must be All, a rational number or a list of rational numbers.",
    ));
    return Ok(unevaluated("IntegerPartitions", args));
  }
  // A single number is the largest part.
  if let Some(part) = args.get(2)
    && !matches!(part, Expr::List(_) | Expr::Identifier(_))
  {
    let mut listed = args.to_vec();
    listed[2] = crate::evaluator::evaluate_function_call_ast(
      "Range",
      std::slice::from_ref(part),
    )?;
    let sums = integer_partitions_ast(&listed)?;
    return Ok(if matches!(sums, Expr::List(_)) {
      sums
    } else {
      unevaluated("IntegerPartitions", args)
    });
  }
  // Parts that cancel out can be repeated forever.
  if let Some(Expr::List(parts)) = args.get(2)
    && let Some(length) = args.get(1)
    && {
      let endless = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "All" || s == "Infinity");
      endless(length)
        || matches!(length, Expr::List(l) if l.get(1).is_some_and(endless))
    }
  {
    let signs: Vec<i128> = parts
      .iter()
      .filter_map(expr_to_rational)
      .map(|(n, _)| n.signum())
      .collect();
    if signs.contains(&0) || signs.contains(&1) && signs.contains(&-1) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "IntegerPartitions::undef: ",
        &unevaluated("IntegerPartitions", args),
        " contains partitions that are undefined because they are infinitely \
         large.",
      ));
      return Ok(unevaluated("IntegerPartitions", args));
    }
  }
  // A negative number is a sum of negative parts.
  if let (Some((..0, _)), Some(Expr::List(parts))) =
    (expr_to_rational(&args[0]), args.get(2))
    && parts
      .iter()
      .all(|p| expr_to_rational(p).is_some_and(|(n, _)| n < 0))
  {
    let mut opposite = args.to_vec();
    opposite[0] =
      crate::evaluator::evaluate_expr_to_expr(&neg(args[0].clone()))?;
    opposite[2] =
      crate::evaluator::evaluate_expr_to_expr(&neg(args[2].clone()))?;
    let sums = integer_partitions_ast(&opposite)?;
    if !matches!(sums, Expr::List(_)) {
      return Ok(unevaluated("IntegerPartitions", args));
    }
    return crate::evaluator::evaluate_expr_to_expr(&neg(sums));
  }
  // Parse n
  let fraction = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Rational");
  let whole = expr_to_i128(&args[0]).filter(|_| {
    !matches!(args.get(2), Some(Expr::List(parts)) if parts.iter().any(fraction))
  });
  let Some(n) = whole else {
    let Some((_, mut scale)) = expr_to_rational(&args[0]) else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "IntegerPartitions::rat: Position 1 of ",
        &unevaluated("IntegerPartitions", args),
        " must be a rational number.",
      ));
      return Ok(unevaluated("IntegerPartitions", args));
    };
    // A fraction is no sum of integers, but one of the parts given. Scaled
    // by the common denominator all of them are integers.
    let parts = match args.get(2) {
      None => return Ok(Expr::List(vec![].into())),
      Some(Expr::Identifier(s)) if s == "All" => {
        return Ok(Expr::List(vec![].into()));
      }
      Some(Expr::List(parts)) => parts,
      Some(_) => return Ok(unevaluated("IntegerPartitions", args)),
    };
    for part in parts {
      let Some((_, den)) = expr_to_rational(part) else {
        return Ok(unevaluated("IntegerPartitions", args));
      };
      let common = scale / gcd_i128(scale, den);
      let Some(lcm) = common.checked_mul(den) else {
        return Ok(unevaluated("IntegerPartitions", args));
      };
      scale = lcm;
    }
    let scaled = |e: &Expr| {
      crate::evaluator::evaluate_expr_to_expr(&times2(
        Expr::Integer(scale),
        e.clone(),
      ))
    };
    let mut integral = args.to_vec();
    integral[0] = scaled(&args[0])?;
    integral[2] =
      Expr::List(parts.iter().map(scaled).collect::<Result<_, _>>()?);
    let result = integer_partitions_ast(&integral)?;
    if !matches!(result, Expr::List(_)) {
      return Ok(unevaluated("IntegerPartitions", args));
    }
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      result,
      Expr::Integer(scale),
    ));
  };

  let negative = n < 0;
  let n = n.max(0) as u64;

  // Positive infinity, either the symbol Infinity or DirectedInfinity[1].
  let is_pos_inf = |e: &Expr| {
    matches!(e, Expr::Identifier(s) if s == "Infinity")
      || matches!(e, Expr::FunctionCall { name, args: a }
        if name == "DirectedInfinity"
          && a.len() == 1
          && matches!(&a[0], Expr::Integer(1)))
  };
  // An invalid length spec at position 2 emits nninfseq and stays unevaluated.
  let nninfseq = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "IntegerPartitions::nninfseq: Position 2 of ",
      &unevaluated("IntegerPartitions", args),
      " must be All, Infinity, nmax, {nmin}, {nmin, nmax} or {nmin, nmax, dn}, where nmin is a non-negative integer, nmax is a non-negative integer or Infinity, and dn is a nonzero integer.",
    ));
    Ok(unevaluated("IntegerPartitions", args))
  };

  // Parse length constraints from the second arg into
  // (min parts, max parts, part-count step).
  let (min_len, max_len, len_step): (u64, u64, u64) = if args.len() >= 2 {
    match &args[1] {
      // IntegerPartitions[n, All] / [n, Infinity] — no bounds (0..n parts, so
      // the empty partition of 0 is included).
      Expr::Identifier(s) if s == "All" => (0, n.max(1), 1),
      e if is_pos_inf(e) => (0, n.max(1), 1),
      // IntegerPartitions[n, k] — at most k parts (0..k, so 0 parts qualify).
      e if expr_to_i128(e).is_some() => match expr_to_i128(e).unwrap() {
        k if k >= 0 => (0, k as u64, 1),
        _ => return nninfseq(),
      },
      // IntegerPartitions[n, {k}] — exactly k parts.
      Expr::List(lst) if lst.len() == 1 => match expr_to_i128(&lst[0]) {
        Some(k) if k >= 0 => (k as u64, k as u64, 1),
        _ => return nninfseq(),
      },
      // IntegerPartitions[n, {kmin, kmax}] — range of parts (kmax may be
      // Infinity, meaning no upper bound).
      Expr::List(lst) if lst.len() == 2 => {
        let hi = if is_pos_inf(&lst[1]) {
          Some(n as i128)
        } else {
          expr_to_i128(&lst[1])
        };
        match (expr_to_i128(&lst[0]), hi) {
          (Some(lo), Some(hi)) if lo >= 0 && hi >= 0 => {
            (lo as u64, hi as u64, 1)
          }
          _ => return nninfseq(),
        }
      }
      // IntegerPartitions[n, {kmin, kmax, dn}] — part counts kmin, kmin+dn, …
      Expr::List(lst) if lst.len() == 3 => {
        let hi = if is_pos_inf(&lst[1]) {
          Some(n as i128)
        } else {
          expr_to_i128(&lst[1])
        };
        match (expr_to_i128(&lst[0]), hi, expr_to_i128(&lst[2])) {
          (Some(lo), Some(hi), Some(dn)) if lo >= 0 && hi >= 0 && dn > 0 => {
            (lo as u64, hi as u64, dn as u64)
          }
          _ => return nninfseq(),
        }
      }
      _ => return nninfseq(),
    }
  } else {
    (1, n.max(1), 1)
  };
  if negative {
    return Ok(Expr::List(vec![].into()));
  }
  // At least as many partitions as there are of n into exactly
  // k = min(max_len, n) parts, about n^(k-1) / (k! (k-1)!) while k is
  // small next to √n and never more than p(n) ~ e^(π √(2n/3)) / (4 √3 n):
  // each is one list at least.
  if args.len() <= 2 && min_len <= max_len && n > 0 {
    let nf = n as f64;
    let k = (max_len.min(n) as f64).max(1.0);
    let ln_fact =
      |x: f64| crate::functions::math_ast::numeric_utils::ln_gamma(x + 1.0);
    let ln_fixed = if k * k <= nf {
      (k - 1.0) * nf.ln() - ln_fact(k) - ln_fact(k - 1.0)
    } else {
      f64::INFINITY
    };
    let ln_all = std::f64::consts::PI * (2.0 * nf / 3.0).sqrt()
      - (4.0 * 3f64.sqrt() * nf).ln();
    let ln_count = ln_fixed.min(ln_all);
    let bytes = (ln_count + (std::mem::size_of::<Expr>() as f64).ln()).exp();
    crate::evaluator::reserve_memory(bytes.min(1e30) as u128)?;
  }

  // Parse allowed elements from third arg
  let allowed_signed: Option<Vec<i128>> = if args.len() >= 3 {
    match &args[2] {
      Expr::Identifier(s) if s == "All" => None,
      Expr::List(elems) => {
        let mut vals = Vec::new();
        for e in elems {
          match expr_to_i128(e) {
            Some(v) => vals.push(v),
            _ => {
              return Ok(unevaluated("IntegerPartitions", args));
            }
          }
        }
        // The parts are taken from the last one listed to the first.
        vals.reverse();
        Some(vals)
      }
      _ => {
        return Ok(unevaluated("IntegerPartitions", args));
      }
    }
  } else {
    None
  };

  // Parse max results from fourth arg
  let max_results: Option<usize> = if args.len() >= 4 {
    match expr_to_i128(&args[3]) {
      Some(k) if k >= 0 => Some(k as usize),
      _ => {
        return Ok(unevaluated("IntegerPartitions", args));
      }
    }
  } else {
    None
  };

  // When a part-count step is in effect the count limit must be applied after
  // filtering by step, so let the generators run unbounded in that case.
  let gen_max = if len_step == 1 { max_results } else { None };
  // Keep only partitions whose length matches the step, then truncate.
  let apply_step = |lens: Vec<Vec<u64>>| -> Vec<Vec<u64>> {
    let mut kept: Vec<Vec<u64>> = if len_step == 1 {
      lens
    } else {
      lens
        .into_iter()
        .filter(|p| (p.len() as u64 - min_len).is_multiple_of(len_step))
        .collect()
    };
    if len_step != 1
      && let Some(m) = max_results
    {
      kept.truncate(m);
    }
    kept
  };

  // Special case: n == 0
  // The only partition of 0 is the empty partition {}, which has 0 parts
  if n == 0 {
    if min_len == 0 || (args.len() < 2) {
      return Ok(Expr::List(vec![Expr::List(vec![].into())].into()));
    }
    return Ok(Expr::List(vec![].into()));
  }

  if let Some(elems) = &allowed_signed {
    let mut result = Vec::new();
    PartitionSearch {
      elems,
      min_len,
      max_len,
      max_results: gen_max,
    }
    .run(n as i128, 0, &mut Vec::new(), &mut result);
    if len_step != 1 {
      result.retain(|p| (p.len() as u64 - min_len).is_multiple_of(len_step));
      result.truncate(max_results.unwrap_or(usize::MAX));
    }
    return Ok(Expr::List(
      result
        .into_iter()
        .map(|p| Expr::List(p.into_iter().map(Expr::Integer).collect()))
        .collect(),
    ));
  }

  let mut result = Vec::new();
  generate_partitions(
    n,
    n,
    max_len,
    min_len,
    &mut Vec::new(),
    &mut result,
    gen_max,
  );

  let result = apply_step(result);
  Ok(Expr::List(
    result
      .into_iter()
      .map(|p| {
        Expr::List(p.into_iter().map(|v| Expr::Integer(v as i128)).collect())
      })
      .collect(),
  ))
}

/// Generate all partitions of `remaining` where each part <= `max_part`,
/// with total number of parts between `min_len` and `max_len`.
fn generate_partitions(
  remaining: u64,
  max_part: u64,
  max_len: u64,
  min_len: u64,
  current: &mut Vec<u64>,
  result: &mut Vec<Vec<u64>>,
  max_results: Option<usize>,
) {
  if max_results.is_some_and(|m| result.len() >= m) {
    return;
  }
  if remaining == 0 {
    if current.len() as u64 >= min_len {
      result.push(current.clone());
    }
    return;
  }
  if current.len() as u64 >= max_len {
    return;
  }
  let upper = remaining.min(max_part);
  for part in (1..=upper).rev() {
    current.push(part);
    generate_partitions(
      remaining - part,
      part,
      max_len,
      min_len,
      current,
      result,
      max_results,
    );
    current.pop();
    if max_results.is_some_and(|m| result.len() >= m) {
      return;
    }
  }
}

/// The partitions into given parts, which are used in the order of `elems`
/// (any integers, repeated ones counting as different).
struct PartitionSearch<'a> {
  elems: &'a [i128],
  min_len: u64,
  max_len: u64,
  max_results: Option<usize>,
}

impl PartitionSearch<'_> {
  fn full(&self, result: &[Vec<i128>]) -> bool {
    self.max_results.is_some_and(|m| result.len() >= m)
  }

  /// Extends `current` by parts from `start` on that sum to `remaining`.
  fn run(
    &self,
    remaining: i128,
    start: usize,
    current: &mut Vec<i128>,
    result: &mut Vec<Vec<i128>>,
  ) {
    let parts = &self.elems[start..];
    let left = self.max_len.saturating_sub(current.len() as u64) as i128;
    let (Some(largest), Some(smallest)) =
      (parts.iter().max(), parts.iter().min())
    else {
      return;
    };
    // What the parts left can reach; with none left only 0.
    let reachable = remaining <= left.saturating_mul((*largest).max(0))
      && remaining >= left.saturating_mul((*smallest).min(0));
    if left > 0 && reachable && (remaining != 0 || *smallest <= 0) {
      for (i, part) in parts.iter().enumerate() {
        if *part > remaining && *smallest >= 0 {
          continue;
        }
        current.push(*part);
        self.run(remaining - part, start + i, current, result);
        current.pop();
        if self.full(result) {
          return;
        }
      }
    }
    // (Longer ones, with zeros or cancelling parts added, come first.)
    if remaining == 0 && current.len() as u64 >= self.min_len {
      result.push(current.clone());
    }
  }
}

/// Prime factorization of `n` as `(prime, exponent)` pairs, using the fast
/// integer factorizer (Pollard's rho for large `n`). Returns `None` if `n`
/// doesn't fit `i128` or can't be parsed. Far faster than O(√n) trial
/// division for highly-composite or large inputs (e.g. the ~10^20 terms of an
/// aliquot sequence): the cost is factorization + d(n), not √n.
pub(crate) fn prime_factorization_u128(n: u128) -> Option<Vec<(u128, u32)>> {
  if n == 1 {
    return Some(Vec::new());
  }
  let ni = i128::try_from(n).ok()?;
  let factored = factor_integer_i128(ni);
  let Expr::List(pairs) = &factored else {
    return None;
  };
  let mut out = Vec::with_capacity(pairs.len());
  for pair in pairs {
    let Expr::List(pv) = pair else { return None };
    if pv.len() != 2 {
      return None;
    }
    let (p, e) = (expr_to_i128(&pv[0])?, expr_to_i128(&pv[1])?);
    if p == 1 {
      continue; // FactorInteger[1] yields {{1, 1}}
    }
    if p < 2 || e < 1 {
      return None;
    }
    out.push((p as u128, e as u32));
  }
  Some(out)
}

/// All divisors of `n` (sorted ascending), via fast factorization. Returns
/// `None` to signal the caller should fall back (only on un-factorable input).
pub(crate) fn divisors_u128(n: u128) -> Option<Vec<u128>> {
  let factors = prime_factorization_u128(n)?;
  let mut divs = vec![1u128];
  for &(p, e) in &factors {
    let base = divs.clone();
    let mut pk = 1u128;
    for _ in 0..e {
      pk = pk.checked_mul(p)?;
      for &d in &base {
        divs.push(d.checked_mul(pk)?);
      }
    }
  }
  divs.sort_unstable();
  Some(divs)
}

/// The value of a `GaussianIntegers -> True/False` option argument.
fn gaussian_integers_option(opt: &Expr) -> Option<bool> {
  let value = |v: &Expr| match v {
    Expr::Identifier(s) if s == "True" => Some(true),
    Expr::Identifier(s) if s == "False" => Some(false),
    _ => None,
  };
  if let Expr::Rule {
    pattern,
    replacement,
  } = opt
    && matches!(pattern.as_ref(), Expr::Identifier(s) if s == "GaussianIntegers")
  {
    return value(replacement);
  }
  if let Expr::FunctionCall { name, args } = opt
    && (name == "Rule" || name == "RuleDelayed")
    && args.len() == 2
    && matches!(&args[0], Expr::Identifier(s) if s == "GaussianIntegers")
  {
    return value(&args[1]);
  }
  None
}

fn divisors_gaussian_expr(
  a: i128,
  b: i128,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Some(divs) = gaussian_divisors(a, b) else {
    return Ok(unevaluated("Divisors", args));
  };
  let mut items = Vec::with_capacity(divs.len());
  for (re, im) in divs {
    items.push(gaussian_to_expr(re, im)?);
  }
  Ok(Expr::List(items.into()))
}

pub fn divisors_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Divisors[n, GaussianIntegers -> True] lists divisors over ℤ[i];
  // GaussianIntegers -> False is the ordinary form.
  if args.len() == 2 {
    return match gaussian_integers_option(&args[1]) {
      Some(true) => match extract_gaussian_integer(&args[0]) {
        Some((a, b)) if (a, b) != (0, 0) => divisors_gaussian_expr(a, b, args),
        _ => Ok(unevaluated("Divisors", args)),
      },
      Some(false) => divisors_ast(&args[..1]),
      None => Ok(unevaluated("Divisors", args)),
    };
  }
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Divisors expects exactly 1 argument".into(),
    ));
  }

  // Divisors[z] for a proper Gaussian integer lists one first-quadrant
  // representative per associate class.
  if let Some((a, b)) = extract_gaussian_integer(&args[0])
    && b != 0
  {
    return divisors_gaussian_expr(a, b, args);
  }

  let n = match expr_to_i128(&args[0]) {
    // Divisors[0] is undefined; Wolfram leaves the call unevaluated.
    Some(0) => {
      return Ok(unevaluated("Divisors", args));
    }
    Some(n) => n.unsigned_abs(),
    None => {
      return Ok(unevaluated("Divisors", args));
    }
  };

  let divs = if let Some(d) = divisors_u128(n) {
    d
  } else {
    // Fallback: O(√n) trial division.
    let mut divs = Vec::new();
    let sqrt_n = (n as f64).sqrt() as u128;
    for i in 1..=sqrt_n {
      if n % i == 0 {
        divs.push(i);
        if i != n / i {
          divs.push(n / i);
        }
      }
    }
    divs.sort_unstable();
    divs
  };
  Ok(Expr::List(
    divs.into_iter().map(|d| Expr::Integer(d as i128)).collect(),
  ))
}

fn divisor_sigma_gaussian_expr(
  k_expr: &Expr,
  a: i128,
  b: i128,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("DivisorSigma", args));
  let Some(k) = expr_to_i128(k_expr).filter(|&k| k >= 0) else {
    return unevaluated();
  };
  match gaussian_divisor_sigma(k, a, b) {
    Some((re, im)) => gaussian_to_expr(re, im),
    None => unevaluated(),
  }
}

/// DivisorSigma[k, n] - Returns the sum of the k-th powers of divisors of n
pub fn divisor_sigma_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // DivisorSigma[k, n, GaussianIntegers -> True] and Gaussian-integer n
  // use the multiplicative formula over the canonical ℤ[i] primes.
  if args.len() == 3 {
    return match gaussian_integers_option(&args[2]) {
      Some(true) => match extract_gaussian_integer(&args[1]) {
        Some((a, b)) if (a, b) != (0, 0) => {
          divisor_sigma_gaussian_expr(&args[0], a, b, args)
        }
        _ => Ok(unevaluated("DivisorSigma", args)),
      },
      Some(false) => divisor_sigma_ast(&args[..2]),
      None => Ok(unevaluated("DivisorSigma", args)),
    };
  }
  if args.len() == 2
    && let Some((a, b)) = extract_gaussian_integer(&args[1])
    && b != 0
  {
    return divisor_sigma_gaussian_expr(&args[0], a, b, args);
  }
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "DivisorSigma expects exactly 2 arguments".into(),
    ));
  }

  // The order may be negative. Since divisors pair as d <-> n/d,
  //   DivisorSigma[-p, n] = sum_{d|n} d^{-p} = sigma_p(n) / n^p  (a rational).
  // Any other order k (symbolic, rational, real, complex) is the
  // multiplicative formula over the prime factorization n = Π p^e:
  //   Π (p^((e+1) k) - 1) / (p^k - 1).
  // An order past the machine integers takes the general formula, whose
  // powers overflow the way wolframscript's do.
  let Some(order) =
    expr_to_i128(&args[0]).filter(|k| k.unsigned_abs() <= i64::MAX as u128)
  else {
    let n = match &args[1] {
      Expr::Integer(n) if *n != 0 => Expr::Integer(n.abs()),
      Expr::BigInteger(b) => bigint_to_expr(b.abs()),
      _ => return Ok(unevaluated("DivisorSigma", args)),
    };
    let factors =
      crate::evaluator::evaluate_function_call_ast("FactorInteger", &[n])?;
    let Expr::List(pairs) = &factors else {
      return Ok(unevaluated("DivisorSigma", args));
    };
    let k = &args[0];
    // A machine-real order is evaluated the way wolframscript does it:
    // x = p^k once, then x^(e+1) by repeated squaring, one quotient per
    // prime multiplied in turn.
    if let Expr::Real(kf) = k {
      let mut value = 1.0_f64;
      for pair in pairs {
        let Expr::List(pe) = pair else {
          return Ok(unevaluated("DivisorSigma", args));
        };
        let (Some(p), Some(e)) = (
          pe.first().and_then(expr_to_i128),
          pe.get(1).and_then(expr_to_i128),
        ) else {
          return Ok(unevaluated("DivisorSigma", args));
        };
        if p == 1 {
          continue;
        }
        let x = (p as f64).powf(*kf);
        let Ok(e1) = i32::try_from(e + 1) else {
          return Ok(unevaluated("DivisorSigma", args));
        };
        value *= if x == 1.0 {
          // Order 0: the quotient's limit, the number of prime powers.
          e1 as f64
        } else {
          (x.powi(e1) - 1.0) / (x - 1.0)
        };
      }
      return Ok(Expr::Real(value));
    }
    let power = |p: &Expr, exponent: Expr| Expr::FunctionCall {
      name: "Power".to_string(),
      args: vec![p.clone(), exponent].into(),
    };
    let minus_one_plus = |e: Expr| Expr::FunctionCall {
      name: "Plus".to_string(),
      args: vec![Expr::Integer(-1), e].into(),
    };
    let mut terms = Vec::new();
    for pair in pairs {
      let Expr::List(pe) = pair else {
        return Ok(unevaluated("DivisorSigma", args));
      };
      let [p, e] = &pe[..] else {
        return Ok(unevaluated("DivisorSigma", args));
      };
      if matches!(p, Expr::Integer(1)) {
        continue;
      }
      let e1 = crate::evaluator::evaluate_function_call_ast(
        "Plus",
        &[e.clone(), Expr::Integer(1)],
      )?;
      let top_exponent = Expr::FunctionCall {
        name: "Times".to_string(),
        args: vec![e1, k.clone()].into(),
      };
      terms.push(minus_one_plus(power(p, top_exponent)));
      terms.push(power(
        &minus_one_plus(power(p, k.clone())),
        Expr::Integer(-1),
      ));
    }
    if terms.is_empty() {
      return Ok(Expr::Integer(1));
    }
    return crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "Times".to_string(),
      args: terms.into(),
    });
  };

  let n = match expr_to_i128(&args[1]) {
    Some(0) => {
      // 0 has no (finite) divisor sum; wolframscript leaves it unevaluated
      // rather than raising an error.
      return Ok(unevaluated("DivisorSigma", args));
    }
    Some(n) => n.unsigned_abs(),
    None => {
      return Ok(unevaluated("DivisorSigma", args));
    }
  };

  // Compute sigma_p(n) = sum of p-th powers of divisors, where p = |order|.
  // The powers soon outgrow machine integers (DivisorSigma[2, 10^30]), so
  // the sum is a big integer.
  let p = order.unsigned_abs() as u32;
  let power = |d: u128| num_bigint::BigInt::from(d).pow(p);
  let mut sum = num_bigint::BigInt::zero();
  if let Some(divs) = divisors_u128(n) {
    for d in divs {
      sum += power(d);
    }
  } else {
    // Fallback: O(√n) trial division.
    let sqrt_n = (n as f64).sqrt() as u128;
    for i in 1..=sqrt_n {
      if n % i == 0 {
        sum += power(i);
        if i != n / i {
          sum += power(n / i);
        }
      }
    }
  }

  if order >= 0 {
    Ok(bigint_to_expr(sum))
  } else {
    // Negative order: divide by n^p to get the exact rational sigma_p(n)/n^p.
    crate::evaluator::evaluate_function_call_ast(
      "Rational",
      &[bigint_to_expr(sum), bigint_to_expr(power(n))],
    )
  }
}

/// MoebiusMu[n] - Returns the Möbius function value
pub fn moebius_mu_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "MoebiusMu expects exactly 1 argument".into(),
    ));
  }

  // A Gaussian integer m + n I works over the Gaussian integers: 0 when a
  // prime factor repeats, otherwise (-1)^(number of prime factors).
  if let Some((re, im)) = expr_to_gaussian_int(&args[0])
    && im != 0
  {
    return Ok(match gaussian_factorization(re, im) {
      Some((_, factors)) => {
        if factors.iter().any(|(_, e)| *e > 1) {
          Expr::Integer(0)
        } else if factors.len() % 2 == 0 {
          Expr::Integer(1)
        } else {
          Expr::Integer(-1)
        }
      }
      None => unevaluated("MoebiusMu", args),
    });
  }

  // Integer arguments only: MoebiusMu[0] is 0, negative n uses |n|
  // (matching wolframscript). Anything else stays unevaluated.
  let is_integer = matches!(&args[0], Expr::Integer(_) | Expr::BigInteger(_));
  let n = match expr_to_i128(&args[0]) {
    Some(0) if is_integer => return Ok(Expr::Integer(0)),
    Some(v) if is_integer => v.unsigned_abs(),
    _ => {
      return Ok(unevaluated("MoebiusMu", args));
    }
  };

  if n == 1 {
    return Ok(Expr::Integer(1));
  }

  let mut num = n;
  let mut prime_count = 0;

  // Check for factor 2
  if num % 2 == 0 {
    prime_count += 1;
    num /= 2;
    if num % 2 == 0 {
      return Ok(Expr::Integer(0)); // Has squared factor
    }
  }

  // Check odd factors
  let mut i: u128 = 3;
  while i * i <= num {
    if num % i == 0 {
      prime_count += 1;
      num /= i;
      if num % i == 0 {
        return Ok(Expr::Integer(0)); // Has squared factor
      }
    }
    i += 2;
  }

  if num > 1 {
    prime_count += 1;
  }

  Ok(Expr::Integer(if prime_count % 2 == 0 { 1 } else { -1 }))
}

/// Whether `e` is numeric without being an exact (complex) rational.
pub(crate) fn is_no_exact_number(e: &Expr) -> bool {
  crate::functions::predicate_ast::is_numeric_q(e)
    && (super::numeric_utils::contains_inexact_real(e)
      || !matches!(
        crate::evaluator::evaluate_function_call_ast(
          "NumberQ",
          std::slice::from_ref(e),
        ),
        Ok(Expr::Identifier(ref t)) if t == "True"
      ))
}

/// EulerPhi[n] - Returns Euler's totient function
pub fn euler_phi_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "EulerPhi expects exactly 1 argument".into(),
    ));
  }

  if let Some(n) = expr_to_i128(&args[0]) {
    if n == 0 {
      return Ok(Expr::Integer(0));
    }
    let mut num = n.unsigned_abs();
    let mut result = num;
    let mut p: u128 = 2;
    while p * p <= num {
      if num % p == 0 {
        while num % p == 0 {
          num /= p;
        }
        result -= result / p;
      }
      p += 1;
    }
    if num > 1 {
      result -= result / num;
    }
    return Ok(Expr::Integer(result as i128));
  }

  if let Expr::BigInteger(n) = &args[0] {
    return euler_phi_bigint(n).map(bigint_to_expr);
  }

  let call = unevaluated("EulerPhi", args);
  // A concrete non-integer number emits ::int like wolframscript
  // (EulerPhi[1/2], EulerPhi[2.5]); symbolic arguments stay silent.
  if crate::functions::predicate_ast::is_numeric_q(&args[0]) {
    crate::emit_message(&format!(
      "EulerPhi::int: Integer expected at position 1 in {}.",
      crate::syntax::expr_to_message_form(&call)
    ));
  }
  Ok(call)
}

/// Compute Euler's totient function for a BigInt by factoring and applying
/// φ(n) = ∏ pᵢ^(eᵢ-1) (pᵢ - 1).
fn euler_phi_bigint(n: &BigInt) -> Result<BigInt, InterpreterError> {
  use num_traits::{One, Zero};
  if n.is_zero() {
    return Ok(BigInt::zero());
  }
  let n_abs = n.abs();
  if n_abs == BigInt::one() {
    return Ok(BigInt::one());
  }
  let factors_expr = factor_integer_bigint(&n_abs);
  let Expr::List(factors) = &factors_expr else {
    return Err(InterpreterError::EvaluationError(
      "EulerPhi: unexpected factorization result".into(),
    ));
  };
  let mut result = BigInt::one();
  for f in factors {
    let Expr::List(pair) = f else { continue };
    if pair.len() != 2 {
      continue;
    }
    let Some(p) = expr_to_bigint(&pair[0]) else {
      continue;
    };
    if p == BigInt::from(-1) {
      continue;
    }
    let Some(e) = expr_to_i128(&pair[1]) else {
      continue;
    };
    if e < 1 {
      continue;
    }
    let p_minus_one = &p - BigInt::one();
    let p_pow = if e == 1 {
      BigInt::one()
    } else {
      p.pow((e - 1) as u32)
    };
    result = result * p_pow * p_minus_one;
  }
  Ok(result)
}

/// Compute Euler's totient function for a positive integer.
pub fn euler_phi_i128(n: i128) -> i128 {
  if n <= 0 {
    return 0;
  }
  let mut num = n as u128;
  let mut result = n as u128;
  let mut p: u128 = 2;
  while p * p <= num {
    if num.is_multiple_of(p) {
      while num.is_multiple_of(p) {
        num /= p;
      }
      result -= result / p;
    }
    p += 1;
  }
  if num > 1 {
    result -= result / num;
  }
  result as i128
}

/// CarmichaelLambda[n] - Compute the Carmichael lambda function.
/// The smallest positive integer m such that a^m ≡ 1 (mod n) for all a coprime to n.
pub fn carmichael_lambda_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "CarmichaelLambda expects exactly 1 argument".into(),
    ));
  }

  let n = match expr_to_i128(&args[0]) {
    Some(0) => return Ok(Expr::Integer(0)),
    Some(n) => n.unsigned_abs(),
    _ => {
      return Ok(unevaluated("CarmichaelLambda", args));
    }
  };

  Ok(Expr::Integer(carmichael_lambda_u128(n) as i128))
}

/// Carmichael lambda λ(n): the smallest m with a^m ≡ 1 (mod n) for all a
/// coprime to n. λ(0) is defined here as 0 and λ(1) as 1.
fn carmichael_lambda_u128(n: u128) -> u128 {
  if n == 0 {
    return 0;
  }
  if n <= 1 {
    return 1;
  }

  // The LCM of λ(p^k) over the prime powers.
  prime_powers(n).into_iter().fold(1, |result, (p, pk)| {
    let lambda_pk = if p == 2 {
      if pk <= 2 {
        1 // lambda(2) = 1
      } else if pk == 4 {
        2 // lambda(4) = 2
      } else {
        pk / 4 // lambda(2^k) = 2^(k-2) for k >= 3
      }
    } else {
      // lambda(p^k) = phi(p^k) = p^(k-1) * (p - 1)
      (pk / p) * (p - 1)
    };
    lcm_u128(result, lambda_pk)
  })
}

fn lcm_u128(a: u128, b: u128) -> u128 {
  if a == 0 || b == 0 {
    0
  } else {
    a / gcd_u128(a, b) * b
  }
}

/// JacobiSymbol[n, m] - Compute the Jacobi symbol (n/m)
pub fn jacobi_symbol_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "JacobiSymbol expects exactly 2 arguments".into(),
    ));
  }

  let Some(n) = expr_to_i128(&args[0]) else {
    return Ok(unevaluated("JacobiSymbol", args));
  };

  let Some(m) = expr_to_i128(&args[1]) else {
    return Ok(unevaluated("JacobiSymbol", args));
  };

  // wolframscript defines JacobiSymbol[a, n] for all integers n via the
  // Kronecker-symbol extension (even/zero/negative n included); for odd
  // positive n it coincides with the ordinary Jacobi symbol.
  Ok(Expr::Integer(kronecker_symbol(n, m)))
}

/// Compute the Jacobi symbol (a/n) using the standard algorithm
fn jacobi_symbol(mut a: i128, mut n: i128) -> i128 {
  if n == 1 {
    return 1;
  }
  if a == 0 {
    return 0;
  }

  // Reduce a mod n (keep non-negative)
  a = ((a % n) + n) % n;
  let mut result: i128 = 1;

  while a != 0 {
    // Factor out powers of 2
    while a % 2 == 0 {
      a /= 2;
      let n_mod_8 = n % 8;
      if n_mod_8 == 3 || n_mod_8 == 5 {
        result = -result;
      }
    }
    // Apply quadratic reciprocity
    std::mem::swap(&mut a, &mut n);
    if a % 4 == 3 && n % 4 == 3 {
      result = -result;
    }
    a %= n;
  }

  if n == 1 { result } else { 0 }
}

/// Compute the Kronecker symbol (a/n), the extension of the Jacobi symbol to
/// all integers n (including even, zero and negative). wolframscript defines
/// both `JacobiSymbol[a, n]` and `KroneckerSymbol[a, n]` by this same symbol.
pub fn kronecker_symbol(a: i128, n: i128) -> i128 {
  if n == 0 {
    return i128::from(a == 1 || a == -1);
  }
  if n == 1 {
    return 1;
  }
  if n == -1 {
    return if a < 0 { -1 } else { 1 };
  }

  // (a/2): 0 for even a, +1 for a ≡ ±1 (mod 8), -1 for a ≡ ±3 (mod 8).
  if n == 2 {
    if a % 2 == 0 {
      return 0;
    }
    let a_mod_8 = a.rem_euclid(8);
    return if a_mod_8 == 1 || a_mod_8 == 7 { 1 } else { -1 };
  }
  if n == -2 {
    return kronecker_symbol(a, -1) * kronecker_symbol(a, 2);
  }

  // For negative n, factor out the sign.
  if n < 0 {
    return kronecker_symbol(a, -1) * kronecker_symbol(a, -n);
  }

  // n > 2 and positive. Factor out the powers of 2, then use the Jacobi symbol
  // for the remaining odd part.
  let mut n_rem = n;
  let mut result: i128 = 1;

  let mut twos = 0;
  while n_rem % 2 == 0 {
    n_rem /= 2;
    twos += 1;
  }
  if twos > 0 {
    let k2 = kronecker_symbol(a, 2);
    for _ in 0..twos {
      result *= k2;
    }
  }

  if n_rem > 1 {
    result *= jacobi_symbol(a, n_rem);
  }

  result
}

/// CoprimeQ[a, b, ...] - Tests if integers are pairwise coprime
pub fn coprime_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // CoprimeQ[] is False in wolframscript (there is no unit to be coprime to).
  if args.is_empty() {
    return Ok(bool_expr(false));
  }

  // Single argument: CoprimeQ[n] tests whether n is a unit (GCD[n] == 1),
  // which for integers means |n| == 1. wolframscript: CoprimeQ[1] = True,
  // CoprimeQ[5] = CoprimeQ[x] = False. This case is reached on its own and
  // as the per-element result of the Listable threading of a single list,
  // e.g. CoprimeQ[{6, 35}] -> {CoprimeQ[6], CoprimeQ[35]} -> {False, False}.
  if args.len() == 1 {
    let is_unit =
      matches!(expr_to_i128(&args[0]), Some(n) if n.unsigned_abs() == 1);
    return Ok(bool_expr(is_unit));
  }

  // Gaussian-integer CoprimeQ: when at least one argument is a complex
  // (Gaussian) integer, two values are coprime iff their gcd over Z[i] is a
  // unit (the canonical associate 1). Coprimality is tested pairwise.
  if let Some(gs) = args
    .iter()
    .map(expr_to_gaussian_int)
    .collect::<Option<Vec<_>>>()
    && gs.iter().any(|(_, im)| *im != 0)
  {
    for i in 0..gs.len() {
      for j in (i + 1)..gs.len() {
        if gaussian_gcd(gs[i], gs[j]) != (1, 0) {
          return Ok(bool_expr(false));
        }
      }
    }
    return Ok(bool_expr(true));
  }

  // Every argument must be an integer; anything else (a rational, a
  // radical, a symbol) is coprime to nothing.
  let Some(nums) = args.iter().map(expr_to_bigint).collect::<Option<Vec<_>>>()
  else {
    return Ok(bool_expr(false));
  };

  // Check all pairs are coprime, i.e. GCD == 1. A zero argument must NOT be
  // coerced to 1: GCD[0, n] = |n|, so CoprimeQ[0, 5] is False and only
  // CoprimeQ[0, 1] (GCD 1) is True.
  let one = BigInt::from(1);
  for i in 0..nums.len() {
    for j in (i + 1)..nums.len() {
      if crate::functions::math_ast::numeric_utils::gcd_bigint(
        &nums[i], &nums[j],
      ) != one
      {
        return Ok(bool_expr(false));
      }
    }
  }

  Ok(bool_expr(true))
}

/// Binomial[n, k] - Binomial coefficient
pub fn binomial_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Binomial expects exactly 2 arguments".into(),
    ));
  }
  // Binomial[k, k] = 1 for any k (including symbolic), matching wolframscript.
  // Inexact arguments (machine reals) yield 1. rather than the exact integer.
  if expr_to_string(&args[0]) == expr_to_string(&args[1]) {
    let inexact = matches!(&args[0], Expr::Real(_) | Expr::BigFloat(_, _))
      || matches!(&args[1], Expr::Real(_) | Expr::BigFloat(_, _));
    return Ok(if inexact {
      Expr::Real(1.0)
    } else {
      Expr::Integer(1)
    });
  }
  // Binomial[n, 0.] is 1. for every n, symbolic or not.
  if matches!(&args[1], Expr::Real(k) if *k == 0.0) {
    return Ok(Expr::Real(1.0));
  }
  // Binomial[k + m, k] with a symbolic k is Binomial[k + m, m] for a small m.
  if !crate::functions::predicate_ast::is_numeric_expr(&args[0])
    && !crate::functions::predicate_ast::is_numeric_expr(&args[1])
    && !matches!(&args[1], Expr::List(_))
    && let Expr::Integer(m @ 1..=5) = crate::evaluator::evaluate_expr_to_expr(
      &minus2(args[0].clone(), args[1].clone()),
    )?
  {
    return binomial_ast(&[args[0].clone(), Expr::Integer(m)]);
  }
  match (expr_to_i128(&args[0]), expr_to_i128(&args[1])) {
    // One factor per step again: a value that takes more steps than a
    // machine integer counts, or a negative argument past those, stays.
    (Some(n), Some(k))
      if if n < 0 {
        i64::try_from(n).is_err() && (k >= 0 || k <= n)
          || i64::try_from(k).is_err()
      } else {
        k >= 0 && k <= n && i64::try_from(k.min(n - k)).is_err()
      } =>
    {
      Ok(unevaluated("Binomial", args))
    }
    (Some(n), Some(k)) => Ok(bigint_to_expr(binomial_coeff_big(n, k))),
    // One factor per step: past the machine integers it stays unevaluated.
    (None, Some(k)) if i64::try_from(k).is_err() => Ok(Expr::FunctionCall {
      name: "Binomial".into(),
      args: args.to_vec().into(),
    }),
    // A symbolic n expands only up to k = 5, as in wolframscript.
    (None, Some(k))
      if k > 5
        && !crate::functions::predicate_ast::is_numeric_expr(&args[0]) =>
    {
      Ok(Expr::FunctionCall {
        name: "Binomial".into(),
        args: args.to_vec().into(),
      })
    }
    (None, Some(k)) if k >= 0 => {
      // Generalized binomial for non-integer n with non-negative integer k:
      // Binomial[n, k] = n*(n-1)*...*(n-k+1) / k!
      // Works for Rational n, symbolic n, etc.
      let k = k as usize;
      if k == 0 {
        // An inexact number n gives an inexact 1 (Binomial[-2.5, 0] is 1.).
        let inexact =
          crate::functions::predicate_ast::is_numeric_expr(&args[0])
            && crate::functions::math_ast::numeric_utils::contains_inexact_real(
              &args[0],
            );
        return Ok(if inexact {
          Expr::Real(1.0)
        } else {
          Expr::Integer(1)
        });
      }
      // Compute falling factorial: n * (n-1) * ... * (n-k+1)
      crate::evaluator::reserve_memory(
        k as u128 * std::mem::size_of::<Expr>() as u128,
      )?;
      let mut numer_factors: Vec<Expr> = Vec::with_capacity(k);
      for i in 0..k {
        let factor = plus_ast(&[args[0].clone(), Expr::Integer(-(i as i128))])?;
        numer_factors.push(factor);
      }
      let numer = times_ast(&numer_factors)?;
      // k! can exceed i128 (34! already overflows), so accumulate in BigInt.
      let mut denom_val = BigInt::from(1);
      for i in 1..=(k as i128) {
        denom_val *= BigInt::from(i);
      }
      let denom = bigint_to_expr(denom_val);
      divide_ast(&[numer, denom])
    }
    _ => {
      // A non-real numeric n with a negative integer k puts the pole of
      // Gamma[k+1] in the denominator while Gamma[n+1] stays finite, so the
      // coefficient is exactly 0 (Binomial[3 + 2 I, -1] == 0).
      let k_negative_integer = match &args[1] {
        Expr::Real(k) => *k < 0.0 && k.fract() == 0.0,
        other => expr_to_i128(other).is_some_and(|k| k < 0),
      };
      if k_negative_integer
        && crate::functions::predicate_ast::is_numeric_q(&args[0])
        && crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(
          &args[0],
        )
        .is_some_and(|(_, im)| im != 0.0)
      {
        return Ok(Expr::Integer(0));
      }
      // Try Real evaluation using Gamma function
      let n_f64 = match &args[0] {
        Expr::Real(f) => Some(*f),
        Expr::Integer(n) => Some(*n as f64),
        _ => try_eval_to_f64(&args[0]),
      };
      let k_f64 = match &args[1] {
        Expr::Real(f) => Some(*f),
        Expr::Integer(n) => Some(*n as f64),
        _ => try_eval_to_f64(&args[1]),
      };
      if let (Some(n), Some(k)) = (n_f64, k_f64) {
        // A negative integer n (as a machine real) with a non-negative integer
        // k collides Gamma poles in both the numerator (Gamma[n+1]) and the
        // denominator (Gamma[n-k+1]), so the Gamma-ratio path yields NaN/Inf.
        // Use the finite falling-factorial definition instead:
        //   Binomial[n, k] = n (n-1) ... (n-k+1) / k!
        if n < 0.0
          && n.fract() == 0.0
          && k >= 0.0
          && k.fract() == 0.0
          && k <= 170.0
        {
          let kk = k as i128;
          let mut numer = 1.0;
          for i in 0..kk {
            numer *= n - i as f64;
          }
          let mut fact = 1.0;
          for i in 1..=kk {
            fact *= i as f64;
          }
          return Ok(Expr::Real(numer / fact));
        }
        // Poles of Gamma in numerator/denominator: a Gamma at a
        // non-positive integer is ComplexInfinity. If the denominator is
        // infinite (and the numerator is not), Binomial is 0.
        let is_nonpos_integer = |x: f64| {
          x <= 0.0 && (x.fract() == 0.0 || (x - x.round()).abs() < 1e-12)
        };
        let num_pole = is_nonpos_integer(n + 1.0);
        let den_pole_k = is_nonpos_integer(k + 1.0);
        let den_pole_nk = is_nonpos_integer(n - k + 1.0);
        if (den_pole_k || den_pole_nk) && !num_pole {
          return Ok(Expr::Integer(0));
        }
        // Only the numerator has a pole → ComplexInfinity.
        if num_pole && !den_pole_k && !den_pole_nk {
          return Ok(id_expr("ComplexInfinity"));
        }
        // Exact numbers: the Gamma ratio in closed form where every Gamma
        // has one (half-integers), else the call stays as it is.
        if !args.iter().any(crate::syntax::contains_inexact) {
          // n - k a non-negative integer m: Pochhammer[k + 1, m] / m!.
          let m = n - k;
          if m >= 0.0 && m.fract() == 0.0 && m <= 1.0e6 {
            return crate::evaluator::evaluate_expr_to_expr(&call(
              "Times",
              vec![
                call(
                  "Pochhammer",
                  vec![
                    call("Plus", vec![args[1].clone(), Expr::Integer(1)]),
                    Expr::Integer(m as i128),
                  ],
                ),
                call(
                  "Power",
                  vec![
                    call1("Factorial", Expr::Integer(m as i128)),
                    Expr::Integer(-1),
                  ],
                ),
              ],
            ));
          }
          let g = |e: Expr| call1("Gamma", e);
          let ratio = crate::evaluator::evaluate_expr_to_expr(&call(
            "Times",
            vec![
              g(call("Plus", vec![args[0].clone(), Expr::Integer(1)])),
              call(
                "Power",
                vec![
                  g(call("Plus", vec![args[1].clone(), Expr::Integer(1)])),
                  Expr::Integer(-1),
                ],
              ),
              call(
                "Power",
                vec![
                  g(call(
                    "Plus",
                    vec![
                      args[0].clone(),
                      call("Times", vec![Expr::Integer(-1), args[1].clone()]),
                      Expr::Integer(1),
                    ],
                  )),
                  Expr::Integer(-1),
                ],
              ),
            ],
          ))?;
          let has_gamma =
            crate::syntax::expr_to_string(&ratio).contains("Gamma[");
          return Ok(if has_gamma {
            unevaluated("Binomial", args)
          } else {
            ratio
          });
        }
        // Arbitrary-precision arguments: the value at the lowest of their
        // precisions.
        if let Some(v) = bigfloat_args_value("Binomial", args) {
          return Ok(v);
        }
        // Binomial[n, k] = Gamma[n+1] / (Gamma[k+1] * Gamma[n-k+1])
        // n - k a small non-negative integer m: the finite product
        // (k+1)(k+2)…(k+m)/m!, exact to rounding.
        let m = n - k;
        if m >= 0.0 && m.fract() == 0.0 && m <= 170.0 {
          let mut r = 1.0;
          for i in 1..=(m as i64) {
            r = r * (k + i as f64) / i as f64;
          }
          return Ok(Expr::Real(r));
        }
        let (a, b, c) = (n + 1.0, k + 1.0, n - k + 1.0);
        let direct = libm::tgamma(a) / (libm::tgamma(b) * libm::tgamma(c));
        if direct.is_finite() && direct != 0.0 {
          return Ok(Expr::Real(direct));
        }
        // Past the machine range of Gamma: the ratio in 128-bit arithmetic.
        if [a, b, c].iter().all(|x| x.abs() < 1.0e6) {
          use crate::functions::math_ast::numerical::{
            bigfloat_from_f64, bigfloat_to_f64_approx, gamma_bigfloat,
            with_thread_consts,
          };
          let v = with_thread_consts(|cc| {
            let rm = astro_float::RoundingMode::ToEven;
            let g = |x: f64, cc: &mut astro_float::Consts| {
              gamma_bigfloat(&bigfloat_from_f64(x, 128), 128, rm, cc)
            };
            let (ga, gb, gc) = (g(a, cc), g(b, cc), g(c, cc));
            bigfloat_to_f64_approx(&ga.div(&gb.mul(&gc, 128, rm), 128, rm))
          });
          if let Some(v) = v
            && v.is_finite()
          {
            return Ok(Expr::Real(v));
          }
        }
        // Signed log-gammas.
        let (la, sa) = libm::lgamma_r(a);
        let (lb, sb) = libm::lgamma_r(b);
        let (lc, sc) = libm::lgamma_r(c);
        let sign = f64::from(sa * sb * sc);
        Ok(Expr::Real(sign * (la - lb - lc).exp()))
      } else {
        Ok(unevaluated("Binomial", args))
      }
    }
  }
}

/// PascalBinomial[n, k] gives the binomial coefficient obtained by continuing
/// Pascal's triangle. It agrees with Binomial[n, k] everywhere except that it
/// is 0 whenever k is a negative integer — where Binomial can be nonzero on the
/// negative diagonal (e.g. Binomial[-1, -1] == 1 but PascalBinomial[-1, -1] == 0).
pub fn pascal_binomial_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "PascalBinomial expects exactly 2 arguments".into(),
    ));
  }
  // A negative *integer* k forces 0 (Pascal's triangle has no entries left of
  // the first column). The zero is inexact when n is inexact, matching Binomial.
  if let Expr::Integer(k) = &args[1]
    && *k < 0
  {
    let inexact = matches!(&args[0], Expr::Real(_) | Expr::BigFloat(_, _));
    return Ok(if inexact {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }
  // Otherwise PascalBinomial agrees exactly with Binomial.
  let result = binomial_ast(args)?;
  // If Binomial stayed unevaluated, keep the PascalBinomial head.
  if let Expr::FunctionCall { name, .. } = &result
    && name == "Binomial"
  {
    return Ok(unevaluated("PascalBinomial", args));
  }
  Ok(result)
}

/// Compute a binomial coefficient as an arbitrary-precision BigInt, so large
/// results (e.g. Binomial[1000, 500], 300 digits) don't overflow i128. The
/// generalized negative-argument identities match `binomial_coeff`.
pub fn binomial_coeff_big(n: i128, k: i128) -> BigInt {
  if k < 0 {
    if n >= 0 {
      return BigInt::from(0);
    }
    let negate = (n + k) % 2 != 0;
    let r = binomial_coeff_big(-k - 1, -n - 1);
    return if negate { -r } else { r };
  }
  if k == 0 {
    return BigInt::from(1);
  }
  if n >= 0 {
    if k > n {
      return BigInt::from(0);
    }
    // Use the smaller of k and n-k for efficiency.
    let k = k.min(n - k);
    let mut result = BigInt::from(1);
    for i in 0..k {
      result = result * BigInt::from(n - i) / BigInt::from(i + 1);
    }
    result
  } else {
    // Generalized: Binomial[-n, k] = (-1)^k * Binomial[n+k-1, k].
    let negate = k % 2 != 0;
    let r = binomial_coeff_big(-n + k - 1, k);
    if negate { -r } else { r }
  }
}

/// Compute binomial coefficient for arbitrary integers (generalized)
pub fn binomial_coeff(n: i128, k: i128) -> i128 {
  if k < 0 {
    // Binomial[n, k] with negative k is zero unless n is also a negative
    // integer, where wolframscript uses
    //   Binomial[n, k] = (-1)^(n+k) Binomial[-k-1, -n-1].
    // e.g. Binomial[-3, -3] = 1 and Binomial[-3, -5] = 6.
    if n >= 0 {
      return 0;
    }
    let negate = (n + k) % 2 != 0;
    let r = binomial_coeff(-k - 1, -n - 1);
    return if negate { -r } else { r };
  }
  if k == 0 {
    return 1;
  }
  if n >= 0 {
    if k > n {
      return 0;
    }
    // Use the smaller of k and n-k for efficiency
    let k = k.min(n - k);
    let mut result: i128 = 1;
    for i in 0..k {
      result = result * (n - i) / (i + 1);
    }
    result
  } else {
    // Generalized: Binomial[-n, k] = (-1)^k * Binomial[n+k-1, k]
    let negate = k % 2 != 0;
    let r = binomial_coeff(-n + k - 1, k);
    if negate { -r } else { r }
  }
}

// ─── Multinomial ───────────────────────────────────────────────────

/// Multinomial[n1, n2, ...] - Multinomial coefficient (n1+n2+...)! / (n1! * n2! * ...)
///
/// Multinomial has the `Orderless` attribute in Wolfram, so arguments are
/// canonically sorted before evaluation. Numbers sort before symbols, and
/// symbols sort lexicographically.
/// `head[args]` at the lowest precision among `args`, when at least one is
/// an arbitrary-precision number and all are real numbers without a machine
/// real among them.
fn bigfloat_args_value(head: &str, args: &[Expr]) -> Option<Expr> {
  let precision = args
    .iter()
    .filter_map(|a| match a {
      Expr::BigFloat(_, p) => Some(*p),
      _ => None,
    })
    .reduce(f64::min)?;
  let all_exact_or_bigfloat = args.iter().all(|a| {
    matches!(a, Expr::BigFloat(..))
      || (!crate::syntax::contains_inexact(a)
        && crate::functions::predicate_ast::is_numeric_q(a)
        && crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(
          a,
        )
        .is_some_and(|(_, im)| im == 0.0))
  });
  if !all_exact_or_bigfloat {
    return None;
  }
  let call = Expr::FunctionCall {
    name: head.to_string(),
    args: args.to_vec().into(),
  };
  crate::functions::math_ast::numerical::bigfloat_function_value(
    &call, precision,
  )
}

pub fn multinomial_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() == 1 {
    return Ok(Expr::Integer(1));
  }

  // Orderless: sort args canonically (numbers first, then symbolic by sort key).
  let mut sorted_args = args.to_vec();
  crate::functions::list_helpers_ast::stable_sort_by(
    &mut sorted_args,
    crate::functions::list_helpers_ast::sorting::canonical_cmp,
  );
  let args = sorted_args.as_slice();

  let unevaluated = || unevaluated("Multinomial", args);

  // Fast path: all integers → integer arithmetic via the cumulative
  // binomial product Multinomial[n1,..,nk] = prod_j Binomial[n1+..+nj, nj].
  // This is valid for negative integers too (binomial_coeff handles the
  // negative cases), e.g. Multinomial[1, 2, -1] = 0 and
  // Multinomial[-3, 1] = -2, matching wolframscript.
  let mut int_vals: Option<Vec<i128>> = Some(Vec::with_capacity(args.len()));
  for a in args {
    if let Expr::Integer(n) = a {
      int_vals.as_mut().unwrap().push(*n);
    } else {
      int_vals = None;
      break;
    }
  }
  if let Some(ints) = int_vals {
    // Accumulate in BigInt so large multinomials don't overflow i128.
    let mut total: i128 = 0;
    let mut result = BigInt::from(1);
    for &n in &ints {
      total += n;
      result *= binomial_coeff_big(total, n);
    }
    return Ok(bigint_to_expr(result));
  }

  if let Some(v) = bigfloat_args_value("Multinomial", args) {
    return Ok(v);
  }

  use expr_to_rational;
  let symbolic_indices: Vec<usize> = (0..args.len())
    .filter(|&i| expr_to_rational(&args[i]).is_none())
    .collect();

  // 2-arg symbolic case keeps a single Binomial form for backward
  // compatibility with the existing convention.
  if args.len() == 2 && symbolic_indices.len() >= 2 {
    let sum = plus(vec![args[0].clone(), args[1].clone()]);
    let binom = call("Binomial", vec![sum, args[1].clone()]);
    return crate::evaluator::evaluate_expr_to_expr(&binom);
  }

  if symbolic_indices.len() >= 2 {
    return Ok(unevaluated());
  }

  // From here on: 0 or 1 symbolic, the rest are integers/rationals.
  if symbolic_indices.len() == 1 {
    let sym_idx = symbolic_indices[0];
    let sym = args[sym_idx].clone();
    let rest: Vec<Expr> = args
      .iter()
      .enumerate()
      .filter(|(i, _)| *i != sym_idx)
      .map(|(_, e)| e.clone())
      .collect();

    // Compute Multinomial(rest) — must reduce to a number for us to
    // factor cleanly.
    let multi_rest = multinomial_ast(&rest)?;
    if expr_to_rational(&multi_rest).is_none() {
      return Ok(unevaluated());
    }

    // Build sum_total = sym + sum(rest) and the leading Binomial.
    let mut sum_args = Vec::with_capacity(args.len());
    sum_args.push(sym.clone());
    sum_args.extend(rest.iter().cloned());
    let sum_total = crate::evaluator::evaluate_expr_to_expr(&plus(sum_args))?;
    let binom = call("Binomial", vec![sum_total, sym]);
    let product = times(vec![binom, multi_rest]);
    return crate::evaluator::evaluate_expr_to_expr(&product);
  }

  // All args are integers/rationals (mixed). Iterate Multinomial as a
  // product of Binomials, preferring integer args in the k position so
  // each Binomial reduces.
  let mut sorted = args.to_vec();
  sorted.sort_by_key(|a| i32::from(!matches!(a, Expr::Integer(_))));
  let mut result: Expr = Expr::Integer(1);
  let mut remaining: Vec<Expr> = sorted;
  while remaining.len() > 1 {
    let first = remaining[0].clone();
    let sum_expr =
      crate::evaluator::evaluate_expr_to_expr(&plus(remaining.clone()))?;
    let binom_expr = crate::evaluator::evaluate_expr_to_expr(&call(
      "Binomial",
      vec![sum_expr, first],
    ))?;
    result = crate::evaluator::evaluate_expr_to_expr(&times(vec![
      result, binom_expr,
    ]))?;
    remaining.remove(0);
  }
  Ok(result)
}

// ─── PowerMod ──────────────────────────────────────────────────────

/// PowerMod[a, b, m] - Modular exponentiation: a^b mod m
pub fn power_mod_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "PowerMod expects exactly 3 arguments".into(),
    ));
  }
  // Numbers other than Gaussian integers have no residues.
  let is_number = crate::functions::predicate_ast::is_numeric_q;
  let is_fraction = |e: &Expr| {
    is_no_exact_number(e)
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  if args.iter().all(is_number)
    && (is_fraction(&args[0])
      || is_fraction(&args[2])
      || is_no_exact_number(&args[1])
      || expr_to_bigint(&args[1]).is_none()
        && expr_to_rational(&args[1]).is_none())
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "PowerMod::pmod: The base and modulus arguments in {} must be Gaussian \
       integers, and the power must be an integer or rational.",
      &[&unevaluated("PowerMod", args)],
    ));
    return Ok(unevaluated("PowerMod", args));
  }
  // No roots of Gaussian integers are looked for.
  if let Some((_, degree)) = expr_to_rational(&args[1])
    && degree > 1
    && args.iter().all(is_number)
    && crate::functions::predicate_ast::is_complex_number(&args[0])
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "PowerMod::root: The equation x^{degree} = {{}} (mod {{}}) has no \
         integer solutions."
      ),
      &[&args[0], &args[2]],
    ));
    return Ok(unevaluated("PowerMod", args));
  }
  // Modular root: PowerMod[a, 1/n, m] returns an x with x^n ≡ a (mod m), or an
  // unevaluated result with a PowerMod::root message when no such x exists.
  if let Some(n) = rational_reciprocal_exponent(&args[1]) {
    return power_mod_root_ast(args, n);
  }
  // PowerMod[a, p/q, m] is the q-th root of the power p.
  if let Expr::FunctionCall { name, args: parts } = &args[1]
    && name == "Rational"
    && let [p @ Expr::Integer(_), Expr::Integer(q)] = &parts[..]
    && *q > 1
  {
    let power = power_mod_ast(&[args[0].clone(), p.clone(), args[2].clone()])?;
    if matches!(power, Expr::Integer(_)) {
      let root =
        power_mod_ast(&[power.clone(), make_rational(1, *q), args[2].clone()])?;
      if matches!(root, Expr::Integer(_)) {
        return Ok(root);
      }
    }
    // (A base without an inverse has been reported as such.)
    if matches!(p, Expr::Integer(..0)) && !matches!(power, Expr::Integer(_)) {
      crate::emit_message(&crate::syntax::format_message_slots(
        &format!(
          "PowerMod::root: The equation x^{q} = {{}} (mod {{}}) has no \
           integer solutions."
        ),
        &[&args[0], &args[2]],
      ));
    }
    return Ok(unevaluated("PowerMod", args));
  }
  if let Some(result) = gaussian_power_mod(args)? {
    return Ok(result);
  }
  match (
    expr_to_bigint(&args[0]),
    expr_to_bigint(&args[1]),
    expr_to_bigint(&args[2]),
  ) {
    (Some(base), Some(exp), Some(modulus)) => {
      use num_traits::Zero;
      if modulus.is_zero() {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "PowerMod::divz: The argument 0 in PowerMod[".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[0]),
          crate::syntax::MessagePiece::Text(", ".to_string()),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(
            ", 0] should be nonzero.".to_string(),
          ),
        ]));
        return Ok(unevaluated("PowerMod", args));
      }
      use num_traits::{One, Signed};
      // b^0 is 1 for every modulus, reduced into the modulus' range, so
      // PowerMod[3, 0, -7] is Mod[1, -7] == -6.
      if exp.is_zero() {
        return Ok(bigint_to_expr(
          (BigInt::one() % &modulus + &modulus) % &modulus,
        ));
      }
      // Any other power with a negative modulus stays unevaluated.
      if modulus.is_negative() {
        return Ok(unevaluated("PowerMod", args));
      }
      let reduced = (base % &modulus + &modulus) % &modulus;
      let base = if exp.is_negative() {
        if let Some(inv) = reduced.modinv(&modulus) {
          inv
        } else {
          // The message names the base already reduced modulo m.
          crate::emit_message(&format!(
            "PowerMod::ninv: {reduced} is not invertible modulo {modulus}."
          ));
          return Ok(unevaluated("PowerMod", args));
        }
      } else {
        reduced
      };
      Ok(bigint_to_expr(base.modpow(&exp.abs(), &modulus)))
    }
    _ => Ok(unevaluated("PowerMod", args)),
  }
}

/// `PowerMod[a, b, m]` for Gaussian integers `a` and `m` (at least one of
/// them non-real) and an integer `b >= 0`: square-and-multiply with every
/// product reduced by `Mod`, which picks the same residue as `Mod[a^b, m]`.
/// `None` for any other arguments.
fn gaussian_power_mod(args: &[Expr]) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_function_call_ast as eval_call;
  use num_traits::{Signed, Zero};
  let gaussian =
    |e: &Expr| -> Result<Option<(BigInt, BigInt)>, InterpreterError> {
      if !matches!(e, Expr::FunctionCall { .. } | Expr::BinaryOp { .. })
        && !matches!(e, Expr::Identifier(i) if i == "I")
      {
        return Ok(None);
      }
      let re = expr_to_bigint(&eval_call("Re", std::slice::from_ref(e))?);
      let im = expr_to_bigint(&eval_call("Im", std::slice::from_ref(e))?);
      Ok(re.zip(im))
    };
  let parts = |e: &Expr| -> Result<Option<(BigInt, BigInt)>, InterpreterError> {
    match expr_to_bigint(e) {
      Some(n) => Ok(Some((n, BigInt::zero()))),
      None => gaussian(e),
    }
  };
  let Some(exp) = expr_to_bigint(&args[1]) else {
    return Ok(None);
  };
  let (Some(a), Some(m)) = (parts(&args[0])?, parts(&args[2])?) else {
    return Ok(None);
  };
  if (a.1.is_zero() && m.1.is_zero()) || (m.0.is_zero() && m.1.is_zero()) {
    return Ok(None);
  }
  if exp.is_negative() {
    use num_traits::ToPrimitive;
    let small = |z: &(BigInt, BigInt)| z.0.to_i128().zip(z.1.to_i128());
    let (Some(a), Some(m)) = (small(&a), small(&m)) else {
      return Ok(None);
    };
    let Some((re, im)) = gaussian_inverse(a, m) else {
      crate::emit_message(&crate::syntax::format_message_slots(
        "PowerMod::ninv: {} is not invertible modulo {}.",
        &[&args[0], &args[2]],
      ));
      return Ok(Some(unevaluated("PowerMod", args)));
    };
    // Modulo an integer both parts of the inverse itself are reduced.
    if m.1 == 0 && exp == BigInt::from(-1) {
      return gaussian_to_expr(
        re.rem_euclid(m.0.abs()),
        im.rem_euclid(m.0.abs()),
      )
      .map(Some);
    }
    return power_mod_ast(&[
      gaussian_to_expr(re, im)?,
      bigint_to_expr(-exp),
      args[2].clone(),
    ])
    .map(Some);
  }
  let modulus = &args[2];
  let reduce = |x: Expr| eval_call("Mod", &[x, modulus.clone()]);
  let mut result = reduce(Expr::Integer(1))?;
  let mut base = reduce(args[0].clone())?;
  let bits = exp.to_str_radix(2);
  for (i, bit) in bits.chars().rev().enumerate() {
    if bit == '1' {
      result = reduce(eval_call("Times", &[result, base.clone()])?)?;
    }
    if i + 1 < bits.len() {
      base = reduce(eval_call("Times", &[base.clone(), base])?)?;
    }
  }
  Ok(Some(result))
}

/// If `expr` is a unit fraction 1/n (stored as Rational[1, n]) with n ≥ 2,
/// return n; otherwise None.
fn rational_reciprocal_exponent(expr: &Expr) -> Option<u128> {
  use num_traits::ToPrimitive;
  if let Expr::FunctionCall { name, args } = expr
    && name == "Rational"
    && args.len() == 2
    && expr_to_bigint(&args[0]) == Some(BigInt::from(1))
  {
    let n = expr_to_bigint(&args[1])?.to_u128()?;
    if n >= 2 {
      return Some(n);
    }
  }
  None
}

/// Largest modulus for which the modular root is found by exhaustive search.
/// Beyond this the call is left unevaluated to avoid long scans.
const MOD_SQRT_BRUTE_LIMIT: u128 = 100_000_000;

/// PowerMod[a, 1/n, m] - a modular n-th root of a modulo m.
///
/// wolframscript returns the unique root via x = a^(n^-1 mod λ(m)) when a is a
/// unit and gcd(n, λ(m)) = 1, and emits a `PowerMod::root` message when no root
/// exists. When several roots exist and gcd(n, λ(m)) ≠ 1 (n ≥ 3),
/// wolframscript's specific choice depends on per-prime CRT lifting and is not
/// reproducible here, so the call is left unevaluated rather than returning a
/// possibly-wrong root. The n = 2 case returns the smallest root, matching
/// wolframscript.
fn power_mod_root_ast(
  args: &[Expr],
  n: u128,
) -> Result<Expr, InterpreterError> {
  use num_traits::{ToPrimitive, Zero};
  let unevaluated = || Ok(unevaluated("PowerMod", args));
  let exp_str = || expr_to_string(&args[1]);
  let (Some(a), Some(m)) = (expr_to_bigint(&args[0]), expr_to_bigint(&args[2]))
  else {
    return unevaluated();
  };
  if m.is_zero() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "PowerMod::divz: The argument 0 in PowerMod[",
      &args[0],
      &format!(", {}, 0] should be nonzero.", exp_str()),
    ));
    return unevaluated();
  }
  let no_root = || {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "PowerMod::root: The equation x^{n} = "
      )),
      crate::syntax::MessagePiece::Expr(&args[0]),
      crate::syntax::MessagePiece::Text(" (mod ".to_string()),
      crate::syntax::MessagePiece::Expr(&args[2]),
      crate::syntax::MessagePiece::Text(
        ") has no integer solutions.".to_string(),
      ),
    ]));
    unevaluated()
  };
  // wolframscript finds no root for any negative modulus.
  if m.sign() == num_bigint::Sign::Minus {
    return no_root();
  }
  let m_abs = m.magnitude().clone();
  let Some(m_u) = m_abs.to_u128() else {
    return unevaluated();
  };
  if m_u > MOD_SQRT_BRUTE_LIMIT {
    return unevaluated();
  }
  // Reduce a into [0, m).
  let a_red = ((&a % &m) + &m) % &m;
  let a_u = a_red.to_u128().unwrap_or(0);

  // Closed form for a unit with gcd(n, λ(m)) = 1: a^(n^-1 mod λ(m)) mod m is
  // the unique root and matches wolframscript exactly.
  if gcd_u128(a_u, m_u) == 1 {
    let lambda = carmichael_lambda_u128(m_u);
    if lambda > 0
      && let Some(n_inv) = mod_inverse((n % lambda) as i128, lambda as i128)
    {
      let b = mod_pow_unsigned(a_u, n_inv as u128, m_u);
      if mod_pow_unsigned(b, n, m_u) == a_u {
        return Ok(Expr::Integer(b as i128));
      }
    }
  }

  match chosen_modular_root(a_u, n, m_u) {
    Some(x) => Ok(Expr::Integer(x as i128)),
    None => no_root(),
  }
}

/// The root of `x^n = a (mod m)` that wolframscript picks among several.
///
/// A prime power that shares a factor with `a` contributes its smallest root
/// (except for cube roots). Modulo each other prime the root is the smallest
/// one for cube roots and the largest one for higher roots, and of the
/// numbers that agree with all of these the smallest solution is taken; a
/// square root is the smallest solution right away.
fn chosen_modular_root(a: u128, n: u128, m: u128) -> Option<u128> {
  let root = |modulus: u128, largest: bool| {
    let mut solutions =
      (0..modulus).filter(|x| mod_pow_unsigned(*x, n, modulus) == a % modulus);
    if largest {
      solutions.next_back()
    } else {
      solutions.next()
    }
  };
  // (modulus, residue) of the numbers to choose from.
  let mut constraints: Vec<(u128, u128)> = Vec::new();
  for (p, power) in prime_powers(m) {
    if n != 3 && power > p && a.is_multiple_of(p) {
      constraints.push((power, root(power, false)?));
    } else if n > 2 {
      constraints.push((p, root(p, n > 3)?));
    }
  }
  let (mut step, mut start) = (1u128, 0u128);
  for (modulus, residue) in constraints {
    while start % modulus != residue {
      start += step;
    }
    step *= modulus;
  }
  (start..m)
    .step_by(step as usize)
    .find(|x| mod_pow_unsigned(*x, n, m) == a)
}

/// The primes dividing `n`, each with its full power in `n`.
fn prime_powers(mut n: u128) -> Vec<(u128, u128)> {
  let mut powers = Vec::new();
  let mut p: u128 = 2;
  while p * p <= n {
    let mut power: u128 = 1;
    while n.is_multiple_of(p) {
      power *= p;
      n /= p;
    }
    if power > 1 {
      powers.push((p, power));
    }
    p += 1;
  }
  if n > 1 {
    powers.push((n, n));
  }
  powers
}

/// Binary exponentiation: base^exp mod modulus (all unsigned)
/// Uses BigUint for intermediate multiplication to avoid u128 overflow.
fn mod_pow_unsigned(base: u128, mut exp: u128, modulus: u128) -> u128 {
  use num_bigint::BigUint;
  use num_traits::ToPrimitive;

  if modulus == 1 {
    return 0;
  }
  let m = BigUint::from(modulus);
  let mut result = BigUint::from(1u32);
  let mut b = BigUint::from(base % modulus);
  while exp > 0 {
    if exp % 2 == 1 {
      result = result * &b % &m;
    }
    exp >>= 1;
    b = &b * &b % &m;
  }
  result.to_u128().unwrap_or(0)
}

/// Extended Euclidean algorithm for modular inverse
fn mod_inverse(a: i128, m: i128) -> Option<i128> {
  let m_abs = m.abs();
  let a = ((a % m_abs) + m_abs) % m_abs;
  let (mut old_r, mut r) = (a, m_abs);
  let (mut old_s, mut s) = (1i128, 0i128);
  while r != 0 {
    let q = old_r / r;
    let temp_r = r;
    r = old_r - q * r;
    old_r = temp_r;
    let temp_s = s;
    s = old_s - q * s;
    old_s = temp_s;
  }
  if old_r == 1 {
    Some(((old_s % m_abs) + m_abs) % m_abs)
  } else {
    None // No inverse exists
  }
}

// ─── MersennePrimeExponent ─────────────────────────────────────────

/// Known Mersenne prime exponents (OEIS A000043): the primes p for which
/// 2^p - 1 is prime.
const MERSENNE_EXPONENTS: &[i128] = &[
  2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127, 521, 607, 1279, 2203, 2281,
  3217, 4253, 4423, 9689, 9941, 11213, 19937, 21701, 23209, 44497, 86243,
  110503, 132049, 216091, 756839, 859433, 1257787, 1398269, 2976221, 3021377,
  6972593, 13466917, 20996011, 24036583, 25964951, 30402457, 32582657,
  37156667, 42643801, 43112609, 57885161, 74207281, 77232917, 82589933,
];

/// MersennePrimeExponent[n] - gives the nth Mersenne prime exponent
/// A Mersenne prime is a prime of the form 2^p - 1; this returns p.
pub fn mersenne_prime_exponent_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "MersennePrimeExponent expects exactly 1 argument".into(),
    ));
  }
  // A list is mapped over (MersennePrimeExponent is not Listable, but
  // maps over one, as PerfectNumber does).
  if let Expr::List(items) = &args[0] {
    return Ok(Expr::List(
      items
        .iter()
        .map(|i| {
          crate::evaluator::evaluate_function_call_ast(
            "MersennePrimeExponent",
            std::slice::from_ref(i),
          )
        })
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    ));
  }

  let non_positive = match &args[0] {
    Expr::Integer(n) => *n < 1,
    Expr::BigInteger(n) => n.sign() != num_bigint::Sign::Plus,
    _ => false,
  };
  if non_positive {
    let n = crate::syntax::expr_to_string(&args[0]);
    crate::emit_message(&format!(
      "MersennePrimeExponent::pintprm: Parameter {n} at position 1 in \
       MersennePrimeExponent[{n}] is expected to be a positive integer."
    ));
    return Ok(unevaluated("MersennePrimeExponent", args));
  }
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 1 && n <= MERSENNE_EXPONENTS.len() as i128 => n as usize,
    _ => {
      return Ok(unevaluated("MersennePrimeExponent", args));
    }
  };

  Ok(Expr::Integer(MERSENNE_EXPONENTS[n - 1]))
}

/// MersennePrimeExponentQ[n] - True if n is a Mersenne prime exponent, i.e.
/// 2^n - 1 is prime. Returns False for anything that is not such an integer
/// (composites, non-exponent primes, non-integers/symbols), matching
/// wolframscript's curated list of known exponents.
pub fn mersenne_prime_exponent_q_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "MersennePrimeExponentQ expects exactly 1 argument".into(),
    ));
  }
  let is_exponent = match expr_to_i128(&args[0]) {
    Some(n) => MERSENNE_EXPONENTS.contains(&n),
    None => false,
  };
  Ok(bool_expr(is_exponent))
}

// ─── PrimePi ───────────────────────────────────────────────────────

/// PrimePi[n] - Counts the number of primes <= n
pub fn prime_pi_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "PrimePi expects exactly 1 argument".into(),
    ));
  }
  match expr_to_i128(&args[0]) {
    Some(n) => {
      if n < 2 {
        return Ok(Expr::Integer(0));
      }
      Ok(Expr::Integer(prime_count(n)))
    }
    None if matches!(&args[0], Expr::Real(_)) => {
      let f = if let Expr::Real(f) = &args[0] {
        *f
      } else {
        unreachable!()
      };
      if f < 2.0 {
        return Ok(Expr::Integer(0));
      }
      // Past the integers the count is taken over, it stays as it is.
      if f >= 1e38 {
        return Ok(unevaluated("PrimePi", args));
      }
      let n = f.floor() as i128;
      Ok(Expr::Integer(prime_count(n)))
    }
    _ => {
      // Try to evaluate symbolic constants (Pi, E, etc.) to f64
      if let Some(f) = try_eval_to_f64(&args[0]) {
        if f < 2.0 {
          return Ok(Expr::Integer(0));
        }
        let n = f.floor() as i128;
        Ok(Expr::Integer(prime_count(n)))
      } else {
        Ok(unevaluated("PrimePi", args))
      }
    }
  }
}

// ─── BigInt Primality (Miller-Rabin) ──────────────────────────────

/// Miller-Rabin primality test for BigInt values.
/// Uses deterministic witnesses for small numbers and a set of strong
/// witnesses that provides correct results for all numbers < 3.317e24,
/// plus additional witnesses for larger numbers.
pub fn is_prime_bigint(n: &BigInt) -> bool {
  use num_traits::{One, Zero};

  let one = BigInt::one();
  let two = &one + &one;
  let three = &two + &one;

  if *n <= one {
    return false;
  }
  if *n == two || *n == three {
    return true;
  }
  if (n % &two).is_zero() || (n % &three).is_zero() {
    return false;
  }

  // Small primes trial division
  let small_primes: &[u64] = &[
    5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73,
    79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157,
    163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239,
    241, 251,
  ];
  for &p in small_primes {
    let bp = BigInt::from(p);
    if *n == bp {
      return true;
    }
    if (n % &bp).is_zero() {
      return false;
    }
  }

  // Write n-1 = d * 2^r
  let n_minus_1 = n - &one;
  let mut d = n_minus_1.clone();
  let mut r: u64 = 0;
  while (&d % &two).is_zero() {
    d /= &two;
    r += 1;
  }

  // Witness bases — deterministic for numbers < 3.317e24,
  // and probabilistically correct (error < 2^-128) for larger numbers
  let witnesses: &[u64] = &[2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

  'witness: for &a in witnesses {
    let a_big = BigInt::from(a);
    if a_big >= *n {
      continue;
    }
    let mut x = a_big.modpow(&d, n);
    if x == one || x == n_minus_1 {
      continue;
    }
    for _ in 0..r - 1 {
      x = x.modpow(&two, n);
      if x == n_minus_1 {
        continue 'witness;
      }
    }
    return false;
  }
  true
}

// ─── NextPrime ─────────────────────────────────────────────────────

/// NextPrime[n] - Returns the smallest prime greater than n
/// Negative primes (-2, -3, -5, ...) are included in the search space.
pub fn next_prime_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "NextPrime expects 1 or 2 arguments".into(),
    ));
  }

  // An exact number between two integers steps from the one it is past.
  if !matches!(
    &args[0],
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::List(_)
  ) && expr_to_rational(&args[0]).is_none()
    && try_eval_to_f64(&args[0]).is_some()
  {
    let backwards = matches!(args.get(1), Some(Expr::Integer(k)) if *k < 0);
    let floor = crate::evaluator::evaluate_function_call_ast(
      if backwards { "Ceiling" } else { "Floor" },
      &args[..1],
    )?;
    if matches!(floor, Expr::Integer(_) | Expr::BigInteger(_)) {
      let mut shifted = args.to_vec();
      shifted[0] = floor;
      return next_prime_ast(&shifted);
    }
  }
  // A list of steps gives a list for every number.
  if let [n, Expr::List(steps)] = args {
    return Ok(Expr::List(
      steps
        .iter()
        .map(|k| next_prime_ast(&[n.clone(), k.clone()]))
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    ));
  }
  let k: i128 = if args.len() == 2 {
    // wolframscript steps through the primes with Nest, which takes only a
    // machine count: past that it reports the Nest it would have run.
    let huge = match &args[1] {
      Expr::Integer(k) if i64::try_from(*k).is_err() => {
        Some((*k < 0, Expr::Integer(k.abs())))
      }
      Expr::BigInteger(k) => Some((
        k.sign() == num_bigint::Sign::Minus,
        bigint_to_expr(k.magnitude().clone().into()),
      )),
      _ => None,
    };
    if let Some((backwards, steps)) = huge {
      let step = if backwards {
        "NumberTheory`NextPrimeDump`PreviousPrime"
      } else {
        "NextPrime"
      };
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "Nest::intnm: Non-negative machine-sized integer expected at position 3 in Nest[{step}, "
        )),
        crate::syntax::MessagePiece::Expr(&args[0]),
        crate::syntax::MessagePiece::Text(", ".to_string()),
        crate::syntax::MessagePiece::Expr(&steps),
        crate::syntax::MessagePiece::Text("].".to_string()),
      ]));
      return Ok(unevaluated("NextPrime", args));
    }
    match &args[1] {
      Expr::Integer(k) => *k,
      _ => {
        return Ok(unevaluated("NextPrime", args));
      }
    }
  } else {
    1
  };

  // NextPrime[n, 0] is n itself when n is a (possibly negative) prime and
  // stays unevaluated otherwise.
  if k == 0 {
    let prime = expr_to_bigint(&args[0])
      .is_some_and(|n| is_prime_bigint(&n.magnitude().clone().into()));
    return Ok(if prime {
      args[0].clone()
    } else {
      unevaluated("NextPrime", args)
    });
  }

  // A machine real past the i128 range: its exact integer value.
  let big_real = match &args[0] {
    Expr::Real(f) if f.is_finite() && f.abs() >= 1e38 => {
      use num_traits::FromPrimitive;
      BigInt::from_f64(*f).map(Expr::BigInteger)
    }
    _ => None,
  };
  // Handle BigInteger separately (only supports k=1 / forward)
  if let Expr::BigInteger(n) = big_real.as_ref().unwrap_or(&args[0]) {
    if k == 1 {
      return Ok(bigint_to_expr(next_prime_after_bigint(n)));
    } else if k > 1 {
      let mut current = next_prime_after_bigint(n);
      for _ in 1..k {
        current = next_prime_after_bigint(&current);
      }
      return Ok(bigint_to_expr(current));
    }
    return Ok(unevaluated("NextPrime", args));
  }

  // A non-integer x: the primes after x are those after Floor[x], the
  // primes before it those before Ceiling[x] (NextPrime[7/2] is 5).
  let n = match &args[0] {
    Expr::Integer(n) => *n,
    Expr::Real(f) if k < 0 => f.ceil() as i128,
    Expr::Real(f) => f.floor() as i128,
    Expr::FunctionCall { name, args: ra }
      if name == "Rational" && ra.len() == 2 =>
    {
      match (&ra[0], &ra[1]) {
        (Expr::Integer(p), Expr::Integer(q)) if *q > 0 => {
          let floor = p.div_euclid(*q);
          if k < 0 { floor + 1 } else { floor }
        }
        _ => return Ok(unevaluated("NextPrime", args)),
      }
    }
    _ => {
      return Ok(unevaluated("NextPrime", args));
    }
  };

  if k > 0 {
    let mut current = n;
    for _ in 0..k {
      current = next_prime_after(current);
    }
    Ok(Expr::Integer(current))
  } else if k < 0 {
    let mut current = n;
    for _ in 0..(-k) {
      current = prev_prime_before(current);
    }
    Ok(Expr::Integer(current))
  } else {
    // k == 0: return unevaluated
    Ok(unevaluated("NextPrime", args))
  }
}

/// Find the smallest prime > n (including negative primes like -2, -3, -5, ...).
fn next_prime_after(n: i128) -> i128 {
  // For n >= 1: search upward from n+1
  if n >= 1 {
    let mut candidate = n + 1;
    while !is_prime_i128(candidate) {
      candidate += 1;
    }
    return candidate;
  }
  // For n < -2: check negative primes between n and -2 (exclusive of n, inclusive of -2)
  // A negative prime is -p where p is a positive prime.
  // Search from n+1 upward: for each candidate c, check if |c| is prime.
  if n < -2 {
    for c in (n + 1)..=-2 {
      if c < 0 && is_prime_i128(-c) {
        return c;
      }
    }
  }
  // No negative prime found > n, or n is -2, -1, or 0: smallest positive prime is 2
  2
}

/// Find the largest prime < n (including negative primes).
/// The prime sequence is: ..., -7, -5, -3, -2, 2, 3, 5, 7, 11, ...
fn prev_prime_before(n: i128) -> i128 {
  // For n > 2: search downward among positive primes
  if n > 2 {
    let mut candidate = n - 1;
    while candidate >= 2 {
      if is_prime_i128(candidate) {
        return candidate;
      }
      candidate -= 1;
    }
    // No positive prime found < n, so previous is -2
    return -2;
  }
  // For n == 2 or n == 1 or n == 0 or n == -1: previous prime is -2
  if n > -2 {
    return -2;
  }
  // For n == -2: previous prime is -3
  // For n < -2: search downward among negative primes
  let mut candidate = n - 1;
  loop {
    if is_prime_i128(-candidate) {
      return candidate;
    }
    candidate -= 1;
  }
}

/// Find the smallest prime > n for BigInt values.
fn next_prime_after_bigint(n: &BigInt) -> BigInt {
  use num_traits::{One, Zero};

  let one = BigInt::one();
  let two = &one + &one;

  // For positive n, search upward
  if *n >= one {
    let mut candidate = n + &one;
    // Ensure candidate is odd
    if (&candidate % &two).is_zero() {
      candidate += &one;
    }
    // If candidate is 2, check it
    if candidate == two {
      return two;
    }
    loop {
      if is_prime_bigint(&candidate) {
        return candidate;
      }
      candidate += &two;
    }
  }

  // For negative or zero n, delegate to i128 path for small values
  // since BigInt negative values that reach here would be small enough
  let zero = BigInt::zero();
  if *n <= zero {
    return BigInt::from(2);
  }

  unreachable!()
}

// ─── ModularInverse ────────────────────────────────────────────────

/// ModularInverse[a, m] - the modular inverse of a modulo m.
/// Returns k such that a*k ≡ 1 (mod m), or returns unevaluated if no inverse exists.
pub fn modular_inverse_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ModularInverse expects exactly 2 arguments".into(),
    ));
  }
  let unevaluated = || Ok(unevaluated("ModularInverse", args));

  use num_traits::{One, Signed, Zero};

  // Gaussian integers: the extended Euclidean algorithm over Z[i], reduced
  // with Mod (which rounds the Gaussian quotient).
  if let (Some(a), Some(m)) = (
    expr_to_gaussian_int(&args[0]),
    expr_to_gaussian_int(&args[1]),
  ) && (a.1 != 0 || m.1 != 0)
    && m != (0, 0)
  {
    let Some(inv) = gaussian_inverse(a, m) else {
      crate::emit_message(&crate::syntax::format_message_slots(
        "ModularInverse::ninv: {} is not invertible modulo {}.",
        &[&args[0], &args[1]],
      ));
      return unevaluated();
    };
    // Both parts are taken modulo a positive integer.
    if m.1 == 0 && m.0 > 0 {
      return gaussian_to_expr(inv.0.rem_euclid(m.0), inv.1.rem_euclid(m.0));
    }
    let inv = gaussian_to_expr(inv.0, inv.1)?;
    return crate::evaluator::evaluate_function_call_ast(
      "Mod",
      &[inv, args[1].clone()],
    );
  }

  // Both arguments must be ordinary integers (a zero modulus is refused
  // before that).
  let first = if matches!(args[1], Expr::Integer(0))
    && crate::functions::predicate_ast::is_numeric_q(&args[0])
  {
    Some(BigInt::from(1))
  } else {
    expr_to_bigint(&args[0])
  };
  let (Some(a), Some(m)) = (first, expr_to_bigint(&args[1])) else {
    crate::emit_message(
      "ModularInverse::minv: The two arguments to ModularInverse must be \
       ordinary or Gaussian integers.",
    );
    return unevaluated();
  };

  // The modulus must be nonzero.
  if m.is_zero() {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("ModularInverse::intnz: Nonzero integer expected at position 2 in ModularInverse[".to_string()),
crate::syntax::MessagePiece::Expr(&args[0]),
crate::syntax::MessagePiece::Text(", ".to_string()),
crate::syntax::MessagePiece::Expr(&args[1]),
crate::syntax::MessagePiece::Text("].".to_string()),
]));
    return unevaluated();
  }

  let m_abs = m.abs();

  // The inverse modulo (+/-)1 is 0.
  if m_abs.is_one() {
    return Ok(Expr::Integer(0));
  }

  // Extended Euclidean algorithm. `a` and the modulus must be coprime.
  let (gcd, x, _) = extended_gcd_bigint(&a, &m_abs);
  if !gcd.is_one() {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text("ModularInverse::ninv: ".to_string()),
      crate::syntax::MessagePiece::Expr(&args[0]),
      crate::syntax::MessagePiece::Text(
        " is not invertible modulo ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&args[1]),
      crate::syntax::MessagePiece::Text(".".to_string()),
    ]));
    return unevaluated();
  }

  // Canonical inverse in [0, |m|).
  let mut result = ((x % &m_abs) + &m_abs) % &m_abs;
  // A negative modulus uses the representative in (m, 0].
  if m.is_negative() && !result.is_zero() {
    result -= &m_abs;
  }
  Ok(bigint_to_expr(result))
}

// ─── BitLength ─────────────────────────────────────────────────────

/// BitLength[n] - Number of bits in the binary representation
/// For n >= 0: Floor[Log2[n]] + 1, with BitLength[0] = 0
/// For n < 0: BitLength[-n - 1] (2's complement convention)
pub fn bit_length_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "BitLength expects exactly 1 argument".into(),
    ));
  }
  match expr_to_bigint(&args[0]) {
    Some(n) => {
      use num_traits::Zero;
      let val = if n < BigInt::from(0) {
        -n - BigInt::from(1)
      } else {
        n
      };
      if val.is_zero() {
        Ok(Expr::Integer(0))
      } else {
        Ok(Expr::Integer(val.bits() as i128))
      }
    }
    None => Ok(unevaluated("BitLength", args)),
  }
}

// ─── Bitwise operations ──────────────────────────────────────────

/// BitAnd[n1, n2, ...] - bitwise AND
pub fn bit_and_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(bitwise_op("BitAnd", args, |a, b| a & b, -1, Some(0), false))
}

/// BitOr[n1, n2, ...] - bitwise OR
pub fn bit_or_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(bitwise_op("BitOr", args, |a, b| a | b, 0, Some(-1), false))
}

/// BitXor[n1, n2, ...] - bitwise XOR
pub fn bit_xor_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(bitwise_op("BitXor", args, |a, b| a ^ b, 0, None, true))
}

/// The Flat, Orderless bitwise operations: the integer arguments combine
/// into one, the symbolic ones are sorted, and a repeated symbol is
/// absorbed (`BitAnd[x, y, y, x]` is `BitAnd[x, y]`) or, for BitXor,
/// cancels in pairs (`BitXor[x, y, y, x]` is 0). The identity (-1 for
/// AND, 0 for OR and XOR) drops out and an absorbing element (0 for AND,
/// -1 for OR) is the whole result.
fn bitwise_op(
  name: &str,
  args: &[Expr],
  op: fn(BigInt, &BigInt) -> BigInt,
  identity: i128,
  absorbing: Option<i128>,
  cancel_pairs: bool,
) -> Expr {
  // OneIdentity: a single argument returns itself (numeric or symbolic).
  if args.len() == 1 {
    return args[0].clone();
  }
  let mut number: Option<BigInt> = None;
  let mut symbols: Vec<Expr> = Vec::new();
  for arg in args {
    match arg {
      Expr::Integer(_) | Expr::BigInteger(_) => {
        let n = expr_to_bigint(arg).unwrap_or_default();
        number = Some(match number {
          Some(r) => op(r, &n),
          None => n,
        });
      }
      Expr::Identifier(_) | Expr::FunctionCall { .. }
        if !crate::functions::predicate_ast::is_numeric_q(arg) =>
      {
        symbols.push(arg.clone());
      }
      _ => return unevaluated(name, args),
    }
  }
  if symbols.is_empty() {
    return match number {
      Some(n) => bigint_to_expr(n),
      None => Expr::Integer(identity),
    };
  }
  if let (Some(n), Some(a)) = (&number, absorbing)
    && *n == BigInt::from(a)
  {
    return Expr::Integer(a);
  }
  crate::functions::list_helpers_ast::stable_sort_by(
    &mut symbols,
    crate::functions::list_helpers_ast::canonical_cmp,
  );
  let mut reduced: Vec<Expr> = Vec::with_capacity(symbols.len());
  for sym in symbols {
    let same = reduced
      .last()
      .is_some_and(|last| expr_to_string(last) == expr_to_string(&sym));
    match (same, cancel_pairs) {
      (true, true) => {
        reduced.pop();
      }
      (true, false) => {}
      (false, _) => reduced.push(sym),
    }
  }
  let mut out: Vec<Expr> = Vec::new();
  if let Some(n) = number
    && n != BigInt::from(identity)
  {
    out.push(bigint_to_expr(n));
  }
  out.extend(reduced);
  match out.len() {
    0 => Expr::Integer(identity),
    1 => out.pop().unwrap(),
    _ => unevaluated(name, &out),
  }
}

/// BitNot[n] - bitwise NOT (complement)
pub fn bit_not_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "BitNot expects exactly 1 argument".into(),
    ));
  }
  match expr_to_bigint(&args[0]) {
    Some(n) => Ok(bigint_to_expr(!n)),
    None => Ok(unevaluated("BitNot", args)),
  }
}

/// BitShiftRight[n, k] - shift n right by k bits (default k=1)
/// A non-integer number shifts exactly: BitShiftLeft[3/4, 2] is 3 and
/// BitShiftRight[2.5, 1] is 1.25, the number times 2^k.
fn scale_by_power_of_two(
  n: &Expr,
  k: i64,
) -> Option<Result<Expr, InterpreterError>> {
  let is_number = matches!(
    crate::evaluator::evaluate_function_call_ast("NumberQ", std::slice::from_ref(n)),
    Ok(Expr::Identifier(ref t)) if t == "True"
  );
  if !is_number || k.unsigned_abs() > 1_000_000 {
    return None;
  }
  let factor = crate::evaluator::evaluate_function_call_ast(
    "Power",
    &[Expr::Integer(2), Expr::Integer(k as i128)],
  );
  Some(factor.and_then(|f| {
    crate::evaluator::evaluate_function_call_ast("Times", &[n.clone(), f])
  }))
}

/// A number that is no whole count of bits to shift by.
fn report_no_shift_count(head: &str, args: &[Expr]) {
  if matches!(args[1], Expr::Real(_) | Expr::BigFloat(_, _))
    || crate::functions::math_ast::expr_to_rational(&args[1]).is_some()
    || crate::functions::predicate_ast::is_complex_number(&args[1])
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "{head}::intm: Machine-sized integer expected at position 2 in {{}}."
      ),
      &[&unevaluated(head, args)],
    ));
  }
}

pub fn bit_shift_right_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (n_expr, k) = match args.len() {
    1 => (&args[0], 1i64),
    2 => {
      let Some(count) = expr_to_bigint(&args[1]) else {
        report_no_shift_count("BitShiftRight", args);
        return Ok(unevaluated("BitShiftRight", args));
      };
      let Ok(k_val) = count.try_into() else {
        return Ok(unevaluated("BitShiftRight", args));
      };
      (&args[0], k_val)
    }
    _ => {
      return Ok(unevaluated("BitShiftRight", args));
    }
  };
  match expr_to_bigint(n_expr) {
    Some(n) => shift_left_bits(n, k.checked_neg().unwrap_or(i64::MAX)),
    None => scale_by_power_of_two(n_expr, k.checked_neg().unwrap_or(i64::MAX))
      .unwrap_or_else(|| Ok(unevaluated("BitShiftRight", args))),
  }
}

/// Wolfram's right shift truncates toward zero (BitShiftRight[-7, 1] is
/// -3, BitShiftRight[-1, 1] is 0), unlike the arithmetic `>>` operator
/// which floors (-7 >> 1 == -4). Division by 2^k gives the truncating
/// behavior for either sign.
fn truncating_shift_right(n: BigInt, k: usize) -> BigInt {
  use num_traits::One;
  n / (BigInt::one() << k)
}

/// BitShiftLeft[n, k] - shift n left by k bits (default k=1)
pub fn bit_shift_left_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (n_expr, k) = match args.len() {
    1 => (&args[0], 1i64),
    2 => {
      let Some(count) = expr_to_bigint(&args[1]) else {
        report_no_shift_count("BitShiftLeft", args);
        return Ok(unevaluated("BitShiftLeft", args));
      };
      let Ok(k_val) = count.try_into() else {
        return Ok(unevaluated("BitShiftLeft", args));
      };
      (&args[0], k_val)
    }
    _ => {
      return Ok(unevaluated("BitShiftLeft", args));
    }
  };
  match expr_to_bigint(n_expr) {
    // Negative shifts are truncating right shifts (see
    // truncating_shift_right): BitShiftLeft[-7, -1] is -3.
    Some(n) => shift_left_bits(n, k),
    None => scale_by_power_of_two(n_expr, k)
      .unwrap_or_else(|| Ok(unevaluated("BitShiftLeft", args))),
  }
}

// ─── IntegerExponent ──────────────────────────────────────────────

/// FrobeniusNumber[{a1, a2, ...}] - Largest integer that cannot be represented
/// as a non-negative integer linear combination of the given positive integers.
/// Returns Infinity if the GCD is not 1, -1 if 1 is in the set.
pub fn frobenius_number_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("FrobeniusNumber", args));
  }

  let items = match &args[0] {
    Expr::List(items) => items.as_slice(),
    _ => &[],
  };

  if items.is_empty() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FrobeniusNumber::coef: The first argument ",
      &args[0],
      " of FrobeniusNumber should be a nonempty list of positive integers.",
    ));
    return Ok(unevaluated("FrobeniusNumber", args));
  }

  // Extract positive integers
  let mut nums: Vec<i128> = Vec::new();
  for item in items {
    match item {
      e if expr_to_i128(e).is_some_and(|n| n > 0) => {
        nums.push(expr_to_i128(e).unwrap());
      }
      _ => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "FrobeniusNumber::coef: The first argument ",
          &args[0],
          " of FrobeniusNumber should be a nonempty list of positive integers.",
        ));
        return Ok(unevaluated("FrobeniusNumber", args));
      }
    }
  }

  // If 1 is in the set, every non-negative integer is representable
  if nums.contains(&1) {
    return Ok(Expr::Integer(-1));
  }

  // Compute GCD of all elements
  let mut g = nums[0];
  for &n in &nums[1..] {
    g = gcd_i128(g, n);
  }

  // If GCD > 1, infinitely many integers can't be represented
  if g > 1 {
    return Ok(id_expr("Infinity"));
  }

  // For two coprime numbers, use the closed formula: a*b - a - b
  if nums.len() == 2 {
    let (a, b) = (nums[0], nums[1]);
    return Ok(Expr::Integer(a * b - a - b));
  }

  // General case: dynamic programming
  // Upper bound for Frobenius number: a1*a2 - a1 - a2 (using two smallest)
  nums.sort_unstable();
  let a0 = nums[0] as usize;

  // Use the round-robin algorithm (Wilf) based on shortest paths
  // Build shortest-path array: n[i] = smallest number representable that is ≡ i (mod a0)
  let mut n_arr = vec![i128::MAX; a0];
  n_arr[0] = 0;

  // BFS/relaxation
  let mut changed = true;
  while changed {
    changed = false;
    for residue in 0..a0 {
      if n_arr[residue] == i128::MAX {
        continue;
      }
      for &aj in &nums[1..] {
        let new_val = n_arr[residue] + aj;
        let new_residue = (new_val as usize) % a0;
        if new_val < n_arr[new_residue] {
          n_arr[new_residue] = new_val;
          changed = true;
        }
      }
    }
  }

  // Frobenius number is max(n_arr) - a0
  let max_n = *n_arr.iter().max().unwrap();
  Ok(Expr::Integer(max_n - a0 as i128))
}

/// FrobeniusSolve[{a1, ..., an}, b] - All non-negative integer solutions
/// (x1, ..., xn) to a1*x1 + ... + an*xn == b.
///
/// FrobeniusSolve[{a1, ..., an}, b, m] returns at most m solutions (m a
/// positive integer or `All`).
pub fn frobenius_solve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Ok(unevaluated("FrobeniusSolve", args));
  }

  // First argument: a non-empty list of positive integers.
  let Expr::List(items) = &args[0] else {
    return Ok(unevaluated("FrobeniusSolve", args));
  };
  let coef_err = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FrobeniusSolve::coef: The first argument ",
      &args[0],
      " of FrobeniusSolve should be a nonempty list of positive integers.",
    ));
    Ok::<Expr, InterpreterError>(unevaluated("FrobeniusSolve", args))
  };
  if items.is_empty() {
    return coef_err();
  }
  let mut coeffs: Vec<i128> = Vec::with_capacity(items.len());
  for item in items {
    match expr_to_i128(item) {
      Some(n) if n > 0 => coeffs.push(n),
      _ => return coef_err(),
    }
  }

  // Second argument: a non-negative integer target. One past i128 has a
  // single solution for a lone coefficient and too many for more of them.
  let target = match (expr_to_i128(&args[1]), &args[1]) {
    (Some(n), _) if n >= 0 => n,
    (None, Expr::BigInteger(big)) if big.sign() == num_bigint::Sign::Plus => {
      if coeffs.len() == 1 {
        let c = BigInt::from(coeffs[0]);
        return Ok(if (big % &c) == BigInt::from(0) {
          Expr::List(
            vec![Expr::List(vec![bigint_to_expr(big / c)].into())].into(),
          )
        } else {
          Expr::List(Vec::new().into())
        });
      }
      if args.len() == 2
        || matches!(&args[2], Expr::Identifier(a) if a == "All")
      {
        crate::emit_message(
          "FrobeniusSolve::nsmet: This problem cannot be solved with the methods available to FrobeniusSolve.",
        );
      }
      return Ok(unevaluated("FrobeniusSolve", args));
    }
    _ => {
      return Ok(unevaluated("FrobeniusSolve", args));
    }
  };

  // Third argument: positive integer limit or `All`.
  let limit: Option<usize> = if args.len() == 3 {
    match &args[2] {
      Expr::Identifier(s) if s == "All" => None,
      e => match expr_to_i128(e) {
        Some(n) if n > 0 => Some(n as usize),
        _ => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "FrobeniusSolve::nsol: The number ",
            &args[2],
            " of requested solutions should be a positive integer.",
          ));
          return Ok(unevaluated("FrobeniusSolve", args));
        }
      },
    }
  } else {
    None
  };

  // Without a limit, a target of 2^63 times the product of the two
  // smallest coefficients or more is refused: the solutions would outnumber
  // the machine integers. (A lone coefficient has its one solution at any
  // size.)
  let refused = coeffs.len() > 1 && {
    let mut sorted = coeffs.clone();
    sorted.sort_unstable();
    sorted[0]
      .checked_mul(sorted[1])
      .and_then(|p| p.checked_mul(1i128 << 63))
      .is_none_or(|bound| target >= bound)
  };
  if limit.is_none() && refused {
    crate::emit_message(
      "FrobeniusSolve::nsmet: This problem cannot be solved with the methods available to FrobeniusSolve.",
    );
    return Ok(unevaluated("FrobeniusSolve", args));
  }
  // About target^(k-1) / ((k-1)! prod c) solutions of k entries each.
  let k = coeffs.len();
  let estimate = (1..k).fold(1.0f64, |acc, i| acc * target as f64 / i as f64)
    / coeffs.iter().map(|c| *c as f64).product::<f64>()
    * coeffs[0] as f64;
  let solutions = match limit {
    Some(l) => (l as f64).min(estimate + 1.0),
    None => estimate + 1.0,
  };
  crate::evaluator::reserve_memory(
    (solutions * (k + 1) as f64 * std::mem::size_of::<Expr>() as f64)
      .min(u128::MAX as f64) as u128,
  )?;
  let gcd = |a: i128, b: i128| {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
      (a, b) = (b, a % b);
    }
    a
  };
  // rest_gcd[i]: the gcd of the coefficients after position i.
  let rest_gcd: Vec<i128> = (0..k)
    .map(|i| coeffs[i + 1..].iter().fold(0, |g, c| gcd(g, *c)))
    .collect();

  // Enumerate solutions in lexicographic order. The recursion fixes x1, then
  // x2, ..., so iterating x_i = 0, 1, ... yields lex-sorted solutions. Only
  // the x_i that leave a remainder the later coefficients' gcd divides are
  // visited: an arithmetic progression, so a hopeless huge target is not
  // scanned one value at a time.
  #[allow(clippy::too_many_arguments)]
  fn enumerate(
    coeffs: &[i128],
    rest_gcd: &[i128],
    target: i128,
    current: &mut Vec<Expr>,
    results: &mut Vec<Expr>,
    limit: Option<usize>,
  ) -> Result<bool, InterpreterError> {
    if limit.is_some_and(|l| results.len() >= l) {
      return Ok(true);
    }
    if coeffs.len() == 1 {
      let c = coeffs[0];
      if target % c == 0 {
        let k = target / c;
        current.push(Expr::Integer(k));
        results.push(Expr::List(current.clone().into()));
        current.pop();
      }
      return Ok(limit.is_some_and(|l| results.len() >= l));
    }
    crate::evaluator::check_limits()?;
    let c0 = coeffs[0];
    let g = rest_gcd[0];
    let max_x = target / c0;
    // x c0 ≡ target (mod g): the first such x below g, then every
    // g / gcd(c0, g) after it.
    let step = g / {
      let (mut a, mut b) = (c0 % g, g);
      while b != 0 {
        (a, b) = (b, a % b);
      }
      a
    };
    let Some(first) =
      (0..step.min(max_x + 1)).find(|x| (target - x * c0) % g == 0)
    else {
      return Ok(false);
    };
    let mut x = first;
    while x <= max_x {
      current.push(Expr::Integer(x));
      let stop = enumerate(
        &coeffs[1..],
        &rest_gcd[1..],
        target - x * c0,
        current,
        results,
        limit,
      )?;
      current.pop();
      if stop {
        return Ok(true);
      }
      x += step;
    }
    Ok(false)
  }

  let mut results: Vec<Expr> = Vec::new();
  let mut current: Vec<Expr> = Vec::with_capacity(coeffs.len());
  enumerate(
    &coeffs,
    &rest_gcd,
    target,
    &mut current,
    &mut results,
    limit,
  )?;
  Ok(Expr::List(results.into()))
}

/// PartitionsP[n] - Number of unrestricted partitions of the integer n
pub fn partitions_p_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "PartitionsP expects exactly 1 argument".into(),
    ));
  }

  match expr_to_i128(&args[0]) {
    Some(n) => {
      if n < 0 {
        return Ok(Expr::Integer(0));
      }
      // The table up to n holds n values of about π√(2n/3)/ln 2 bits.
      if n > 100_000 {
        let bits = std::f64::consts::PI * (2.0 * n as f64 / 3.0).sqrt()
          / std::f64::consts::LN_2;
        crate::evaluator::reserve_memory(
          (n as u128).saturating_mul((bits / 8.0) as u128 + 16),
        )?;
      }
      let n = n as usize;
      let result = partitions_p(n);
      Ok(bigint_to_expr(result))
    }
    None => Ok(unevaluated("PartitionsP", args)),
  }
}

thread_local! {
  static PARTITIONS_PQ: RefCell<PartitionsPQ> = RefCell::new(PartitionsPQ::new());
}

// cache of p(n), q(n)
struct PartitionsPQ {
  p: Vec<BigInt>,
  q: Vec<BigInt>,
}

impl PartitionsPQ {
  fn new() -> Self {
    Self {
      p: vec![BigInt::from(1)],
      q: vec![BigInt::from(1)],
    }
  }

  fn get_p(&mut self, n: usize) -> BigInt {
    let m = self.p.len();
    for i in m..=n {
      // Compute using Euler's pentagonal number theorem
      // p(n) = Sum_{k=1}^{\inf} (-1)^{k+1} (p(n-k(3k-1)/2) + p(n-k(3k+1)/2))
      let mut sum = BigInt::from(0);
      let mut idx1 = i as isize;
      for k in 1..=i as isize {
        idx1 -= 3 * k - 2;
        if idx1 < 0 {
          break;
        }

        let mut val = self.p[idx1 as usize].clone();
        let idx2 = idx1 - k;
        if idx2 >= 0 {
          val = &val + &self.p[idx2 as usize];
        }

        if k % 2 == 0 { sum -= val } else { sum += val }
      }
      self.p.push(sum);
    }
    self.p[n].clone()
  }

  fn get_q(&mut self, n: usize) -> BigInt {
    let m = self.q.len();
    for i in m..=n {
      // q(n) = p(n) - Sum_{k=1}^{Floor[n/2]} p(k)q(n-2k)
      let mut sum = self.get_p(i);
      for k in 1..=(i / 2) {
        sum -= &self.p[k] * &self.q[i - 2 * k];
      }
      self.q.push(sum);
    }
    self.q[n].clone()
  }
}

fn partitions_p(n: usize) -> BigInt {
  PARTITIONS_PQ.with(|cache| cache.borrow_mut().get_p(n))
}

/// PartitionsQ[n] - Number of partitions of n into distinct parts
pub fn partitions_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "PartitionsQ expects exactly 1 argument".into(),
    ));
  }

  match expr_to_i128(&args[0]) {
    Some(n) => {
      if n < 0 {
        return Ok(Expr::Integer(0));
      }
      // The table up to n holds n values of about π√(2n/3)/ln 2 bits.
      if n > 100_000 {
        let bits = std::f64::consts::PI * (2.0 * n as f64 / 3.0).sqrt()
          / std::f64::consts::LN_2;
        crate::evaluator::reserve_memory(
          (n as u128).saturating_mul((bits / 8.0) as u128 + 16),
        )?;
      }
      let n = n as usize;
      let result = partitions_q(n);
      Ok(bigint_to_expr(result))
    }
    None => Ok(unevaluated("PartitionsQ", args)),
  }
}

/// ArithmeticGeometricMean[a, b] - Computes the arithmetic-geometric mean
pub fn arithmetic_geometric_mean_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ArithmeticGeometricMean expects exactly 2 arguments".into(),
    ));
  }

  // At least one argument is an inexact (machine-real) number, so the result
  // is a machine real rather than an exact/symbolic expression.
  let inexact =
    matches!(&args[0], Expr::Real(_)) || matches!(&args[1], Expr::Real(_));

  // AGM[a, 0] = AGM[0, b] = 0, returning the zero argument so its type
  // (exact 0 vs. machine 0.) is preserved, matching wolframscript.
  let is_zero = |e: &Expr| {
    matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(x) if *x == 0.0)
  };
  if is_zero(&args[0]) {
    return Ok(args[0].clone());
  }
  if is_zero(&args[1]) {
    return Ok(args[1].clone());
  }

  // AGM[a, -a] = 0: when the two arguments are negatives of each other their
  // sum vanishes, and the geometric step Sqrt[a*(-a)] together with the mean 0
  // collapses the whole sequence to zero. This holds for exact, machine-real,
  // and purely symbolic negations (e.g. AGM[x, -x]). Detect it structurally by
  // testing whether a + b evaluates to zero, and preserve exactness (a
  // machine-real argument yields 0. rather than 0), matching wolframscript.
  if let Ok(sum) = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
    args[0].clone(),
    args[1].clone(),
  ]))
    && is_zero(&sum)
  {
    return Ok(if inexact {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }

  // AGM[a, a] = a for equal symbolic atoms (bare symbols and constants such as
  // Pi). Compound equal arguments (e.g. x + 1, Sqrt[2]) stay unevaluated,
  // matching wolframscript; equal numbers are handled by the numeric path
  // below.
  if matches!(&args[0], Expr::Identifier(_) | Expr::Constant(_))
    && expr_to_string(&args[0]) == expr_to_string(&args[1])
  {
    return Ok(args[0].clone());
  }

  let (fa, fb) = if inexact {
    (try_eval_to_f64(&args[0]), try_eval_to_f64(&args[1]))
  } else {
    (expr_to_f64(&args[0]), expr_to_f64(&args[1]))
  };

  // AGM[a, a] = a. With a machine-real argument the result is a machine real.
  if let (Some(a), Some(b)) = (fa, fb)
    && a == b
  {
    if inexact {
      return Ok(Expr::Real(a));
    }
    return Ok(args[0].clone());
  }

  // Numeric evaluation when both are numeric and at least one is Real.
  // The AGM iteration converges to a real value only for arguments of the
  // same sign; AGM[-a, -b] = -AGM[a, b]. Mixed-sign reals yield a complex
  // value and are left for symbolic handling.
  if let (Some(a), Some(b)) = (fa, fb)
    && inexact
    && ((a > 0.0 && b > 0.0) || (a < 0.0 && b < 0.0))
    && let Some(value) = agm(a, b)
  {
    return Ok(Expr::Real(if a < 0.0 { -value } else { value }));
  }

  // Stay unevaluated for symbolic/exact inputs
  Ok(unevaluated("ArithmeticGeometricMean", args))
}

/// The machine arithmetic-geometric mean of two positive reals, computed
/// the way wolframscript computes it: plain double-precision iteration of
/// a' = (a + b)/2, b' = Sqrt[a b] until the two meet or stop changing. That
/// is not always the correctly rounded value (AGM[1.8, 1.2] comes out one
/// ulp high), and a product that underflows takes the result to 0 — both
/// as in wolframscript. A product that *overflows* is redone on arguments
/// scaled by a power of two, which is exact, and scaled back.
fn agm(a: f64, b: f64) -> Option<f64> {
  fn iterate(mut a: f64, mut b: f64) -> f64 {
    // Each step at least halves the gap once the values are close, and a
    // subnormal pair underflows to zero within a few thousand halvings.
    for _ in 0..4096 {
      let next_a = f64::midpoint(a, b);
      let next_b = (a * b).sqrt();
      if next_a == next_b || (next_a == a && next_b == b) {
        return next_a;
      }
      a = next_a;
      b = next_b;
    }
    a
  }
  let (a, b) = (a.abs(), b.abs());
  let value = iterate(a, b);
  if value.is_finite() {
    return Some(value);
  }
  let exponent = a.max(b).log2().ceil() as i32;
  // In two halves, so that 2^1024 (for arguments near the largest double)
  // never has to exist on its own.
  let scale = |x: f64, e: i32| x * 2f64.powi(e / 2) * 2f64.powi(e - e / 2);
  let value =
    scale(iterate(scale(a, -exponent), scale(b, -exponent)), exponent);
  value.is_finite().then_some(value)
}

/// Compute q(n) - number of partitions into distinct parts
fn partitions_q(n: usize) -> BigInt {
  PARTITIONS_PQ.with(|cache| cache.borrow_mut().get_q(n))
}

/// PrimeOmega[n] - number of prime factors with multiplicity
pub fn prime_omega_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // PrimeOmega is Listable: thread over a list of arguments.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|x| prime_omega_ast(std::slice::from_ref(x)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // A complex number counts its prime factors over the Gaussian integers.
  if let Some((re, im)) = expr_to_gaussian_int(&args[0])
    && im != 0
    && let Some((_, factors)) = gaussian_factorization(re, im)
  {
    return Ok(Expr::Integer(factors.iter().map(|(_, e)| *e).sum()));
  }
  // wolframscript leaves PrimeOmega[0] unevaluated (0 has no prime
  // factorization); without this guard FactorInteger[0] = {{0, 1}} would
  // be miscounted as one prime factor.
  // A number that is no exact rational (a machine number, `Pi`) has none.
  let inexact = is_no_exact_number(&args[0]);
  if !inexact
    && !matches!(&args[0], Expr::Integer(n) if *n != 0)
    && !matches!(&args[0], Expr::BigInteger(_))
  {
    return Ok(unevaluated("PrimeOmega", args));
  }
  if inexact {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "PrimeOmega::exact: Argument ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&args[0]),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated("PrimeOmega", args)),
      crate::syntax::MessagePiece::Text(" is not an exact number.".to_string()),
    ]));
    return Ok(unevaluated("PrimeOmega", args));
  }
  let factors = factor_integer_ast(args)?;
  if let Expr::List(ref pairs) = factors {
    let mut total: i128 = 0;
    for pair in pairs {
      if let Expr::List(pv) = pair
        && pv.len() == 2
        && let Expr::Integer(exp) = &pv[1]
      {
        // Skip the {-1, 1} and {1, 1} factors
        if let Expr::Integer(base) = &pv[0]
          && (*base == -1 || *base == 1)
        {
          continue;
        }
        total += *exp;
      }
    }
    Ok(Expr::Integer(total))
  } else {
    Ok(unevaluated("PrimeOmega", args))
  }
}

/// PrimeNu[n] - number of distinct prime factors
pub fn prime_nu_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // PrimeNu is Listable: thread over a list of arguments.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|x| prime_nu_ast(std::slice::from_ref(x)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // A complex number counts its prime factors over the Gaussian integers.
  if let Some((re, im)) = expr_to_gaussian_int(&args[0])
    && im != 0
    && let Some((_, factors)) = gaussian_factorization(re, im)
  {
    return Ok(Expr::Integer(factors.len() as i128));
  }
  // wolframscript leaves PrimeNu[0] unevaluated (0 has no prime
  // factorization); without this guard FactorInteger[0] = {{0, 1}} would
  // be miscounted as one distinct prime.
  // A number that is no exact rational (a machine number, `Pi`) has none.
  let inexact = is_no_exact_number(&args[0]);
  if !inexact
    && !matches!(&args[0], Expr::Integer(n) if *n != 0)
    && !matches!(&args[0], Expr::BigInteger(_))
  {
    return Ok(unevaluated("PrimeNu", args));
  }
  if inexact {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "PrimeNu::exact: Argument ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&args[0]),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated("PrimeNu", args)),
      crate::syntax::MessagePiece::Text(" is not an exact number.".to_string()),
    ]));
    return Ok(unevaluated("PrimeNu", args));
  }
  let factors = factor_integer_ast(args)?;
  if let Expr::List(ref pairs) = factors {
    let mut count: i128 = 0;
    for pair in pairs {
      if let Expr::List(pv) = pair
        && pv.len() == 2
      {
        // Skip the {-1, 1} and {1, 1} factors
        if let Expr::Integer(base) = &pv[0]
          && (*base == -1 || *base == 1)
        {
          continue;
        }
        count += 1;
      }
    }
    Ok(Expr::Integer(count))
  } else {
    Ok(unevaluated("PrimeNu", args))
  }
}

/// BitSet[n, k] - set the k-th bit (0-indexed) of n to 1: n | (1 << k)
/// BitSet[n, {k1, k2, ...}] - map over list of bit positions
pub fn bit_set_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("BitSet", args));
  }

  // Handle list of bit positions
  if let Expr::List(positions) = &args[1] {
    let results: Vec<Expr> = positions
      .iter()
      .map(|pos| {
        bit_set_ast(&[args[0].clone(), pos.clone()]).unwrap_or_else(|_| {
          call("BitSet", vec![args[0].clone(), pos.clone()])
        })
      })
      .collect();
    return Ok(Expr::List(results.into()));
  }

  let Some(n) = expr_to_bigint(&args[0]) else {
    return Ok(unevaluated("BitSet", args));
  };

  let k = match &args[1] {
    Expr::Integer(k) if (0..=i64::MAX as i128).contains(k) => *k as u64,
    _ => {
      return Ok(unevaluated("BitSet", args));
    }
  };

  Ok(bigint_to_expr(n | single_bit(k)?))
}

/// BitClear[n, k] - clear the k-th bit (0-indexed) of n to 0: n & ~(1 << k)
/// BitClear[n, {k1, k2, ...}] - map over list of bit positions
pub fn bit_clear_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("BitClear", args));
  }

  if let Expr::List(positions) = &args[1] {
    let results: Vec<Expr> = positions
      .iter()
      .map(|pos| {
        bit_clear_ast(&[args[0].clone(), pos.clone()]).unwrap_or_else(|_| {
          call("BitClear", vec![args[0].clone(), pos.clone()])
        })
      })
      .collect();
    return Ok(Expr::List(results.into()));
  }

  let Some(n) = expr_to_bigint(&args[0]) else {
    return Ok(unevaluated("BitClear", args));
  };

  let k = match &args[1] {
    Expr::Integer(k) if (0..=i64::MAX as i128).contains(k) => *k as u64,
    _ => {
      return Ok(unevaluated("BitClear", args));
    }
  };
  // A bit above a non-negative n is already clear.
  if n.sign() != num_bigint::Sign::Minus && k >= n.bits() {
    return Ok(bigint_to_expr(n));
  }

  Ok(bigint_to_expr(n & !single_bit(k)?))
}

/// BitFlip[n, k] - flip the k-th bit of n: n XOR (1 << k)
/// For k >= 0: flip bit k (0-indexed from LSB)
/// For k < 0: flip bit (BitLength(n) + k) from LSB
pub fn bit_flip_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("BitFlip", args));
  }

  let Some(n) = expr_to_bigint(&args[0]) else {
    return Ok(unevaluated("BitFlip", args));
  };

  let k = match &args[1] {
    Expr::Integer(k) => *k,
    Expr::BigInteger(k) if k.sign() == num_bigint::Sign::Minus => {
      return Ok(bigint_to_expr(n));
    }
    _ => {
      return Ok(unevaluated("BitFlip", args));
    }
  };
  // A position past the machine integers or past $MaxNumber's bits:
  // the flip is BitXor[n, BitShiftLeft[1, k]], whose shift reports it.
  if k >= 1 << 52 {
    let form = call(
      "BitXor",
      vec![
        bigint_to_expr(n),
        call("BitShiftLeft", vec![Expr::Integer(1), args[1].clone()]),
      ],
    );
    return crate::evaluator::evaluate_expr_to_expr(&form);
  }

  let bit_pos = if k >= 0 {
    k as u64
  } else {
    // Negative index: count from MSB
    let bit_length = n.bits();
    if bit_length == 0 {
      return Ok(unevaluated("BitFlip", args));
    }
    let pos = bit_length as i128 + k;
    // A position left of the highest set bit leaves n unchanged.
    if pos < 0 {
      return Ok(bigint_to_expr(n));
    }
    pos as u64
  };

  Ok(bigint_to_expr(n ^ single_bit(bit_pos)?))
}

/// 2^k, once there is the memory for its k bits.
fn single_bit(k: u64) -> Result<BigInt, InterpreterError> {
  crate::evaluator::reserve_memory(u128::from(k / 8))?;
  Ok(BigInt::from(1) << k)
}

/// n shifted left by k bits (right for a negative k, truncating toward
/// zero). A result longer than $MaxNumber's 2^52 bits overflows.
fn shift_left_bits(n: BigInt, k: i64) -> Result<Expr, InterpreterError> {
  if k >= 0 {
    if n.bits() == 0 {
      return Ok(Expr::Integer(0));
    }
    if n.bits().saturating_add(k as u64) > 1 << 52 {
      crate::emit_message("General::ovfl: Overflow occurred in computation.");
      return Ok(call("Overflow", vec![]));
    }
    crate::evaluator::reserve_memory(u128::from((n.bits() + k as u64) / 8))?;
    Ok(bigint_to_expr(n << k as usize))
  } else if k.unsigned_abs() >= n.bits() {
    Ok(Expr::Integer(0))
  } else {
    Ok(bigint_to_expr(truncating_shift_right(
      n,
      k.unsigned_abs() as usize,
    )))
  }
}

/// Hyperfactorial[n] - Product of k^k for k=1..n
/// For negative integers: H(-m) = (-1)^(m*(m-1)/2) * Product[k^k, {k, 1, m-1}]
pub fn hyperfactorial_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(n) = expr_to_i128(&args[0]) {
    if n.unsigned_abs() > i64::MAX as u128 {
      return Ok(unevaluated("Hyperfactorial", args));
    }
    // Π k^k has about (m^2/2) log2 m bits.
    let m = n.unsigned_abs() as f64;
    crate::evaluator::reserve_memory(
      (m * m / 2.0 * m.max(2.0).log2() / 8.0).min(u128::MAX as f64) as u128,
    )?;
    if n == 0 || n == 1 {
      return Ok(Expr::Integer(1));
    }
    if n > 0 {
      let mut result = BigInt::from(1);
      for k in 1..=n {
        let k_big = BigInt::from(k);
        result *= num_traits::pow::Pow::pow(&k_big, k as u64);
      }
      return Ok(bigint_to_expr(result));
    }
    // Negative integers: H(-m) = (-1)^(m*(m-1)/2) * Product[k^k, {k, 1, m-1}]
    let m = (-n) as u64;
    let mut product = BigInt::from(1);
    for k in 1..m {
      let k_big = BigInt::from(k);
      product *= num_traits::pow::Pow::pow(&k_big, k);
    }
    let sign_exp = (m * (m - 1) / 2) % 2;
    if sign_exp == 1 {
      product = -product;
    }
    return Ok(bigint_to_expr(product));
  }
  // Machine reals: H(z) = Gamma(z+1)^z / BarnesG(z+1), which is real and
  // positive for z > -1 (the K-function continuation).
  if let Expr::Real(z) = &args[0]
    && *z > -1.0
    && z.is_finite()
  {
    if *z >= 0.0 && z.fract() == 0.0 && *z <= 150.0 {
      let h: f64 = (1..=*z as u32).map(|k| (k as f64).powi(k as i32)).product();
      return Ok(Expr::Real(h));
    }
    let log_g = super::gamma::log_barnes_g_float(z + 1.0);
    let log_h = z * super::gamma::lgamma(z + 1.0) - log_g;
    let h = log_h.exp();
    if log_g.is_infinite() || h.is_infinite() {
      crate::emit_message("General::ovfl: Overflow occurred in computation.");
      return Ok(crate::helpers::call0("Overflow"));
    }
    return Ok(Expr::Real(h));
  }
  if let Some(closed) = hyperfactorial_of_fraction(&args[0])? {
    return Ok(closed);
  }
  Ok(unevaluated("Hyperfactorial", args))
}

/// `Hyperfactorial[n/2]` in terms of `Glaisher`, stepped from the value at
/// 1/2 by `H(z) = z^z H(z - 1)`.
fn hyperfactorial_of_fraction(
  z: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args } = z else {
    return Ok(None);
  };
  let ("Rational", [Expr::Integer(p), Expr::Integer(q @ 2)]) =
    (name.as_str(), &args[..])
  else {
    return Ok(None);
  };
  if p.abs() > 200 {
    return Ok(None);
  }
  let form = crate::functions::primitive_rules::form;
  let mut value = form("Glaisher^(3/2)/(2^(13/24)*E^(1/8))", &[]);
  let mut at = 1;
  while at < *p {
    at += q;
    let step = make_rational(at, *q);
    value = times2(value, pow2(step.clone(), step));
  }
  while at > *p {
    let step = make_rational(at, *q);
    value = div2(value, pow2(step.clone(), step));
    at -= q;
  }
  crate::evaluator::evaluate_expr_to_expr(&value).map(Some)
}

/// DeBruijnSequence[alphabet, n] - De Bruijn sequence
/// Returns a cyclic sequence of minimum length in which every possible
/// subsequence of length n from the given alphabet appears exactly once.
pub fn debruijn_sequence_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let alphabet = match &args[0] {
    Expr::List(items) => items.clone(),
    Expr::Integer(size @ 0..) => (0..*size).map(Expr::Integer).collect(),
    // The sequence over the characters of a string is a string.
    Expr::String(text) => {
      let characters: Vec<Expr> =
        text.chars().map(|c| Expr::String(c.to_string())).collect();
      let sequence = debruijn_sequence_ast(&[
        Expr::List(characters.into()),
        args[1].clone(),
      ])?;
      return Ok(match &sequence {
        Expr::List(items) => Expr::String(
          items
            .iter()
            .filter_map(|c| match c {
              Expr::String(c) => Some(c.as_str()),
              _ => None,
            })
            .collect(),
        ),
        _ => unevaluated("DeBruijnSequence", args),
      });
    }
    _ => {
      return Ok(unevaluated("DeBruijnSequence", args));
    }
  };
  let n = match expr_to_i128(&args[1]) {
    Some(n) if n >= 1 => n as usize,
    _ => {
      return Ok(unevaluated("DeBruijnSequence", args));
    }
  };

  let k = alphabet.len();
  if k == 0 {
    return Ok(Expr::List(vec![].into()));
  }
  if k == 1 {
    return Ok(Expr::List(vec![alphabet[0].clone()].into()));
  }

  // Martin's algorithm for generating De Bruijn sequences
  let mut sequence: Vec<usize> = Vec::new();
  let mut a = vec![0usize; k * n + 1];

  fn db(
    t: usize,
    p: usize,
    n: usize,
    k: usize,
    a: &mut Vec<usize>,
    seq: &mut Vec<usize>,
  ) {
    if t > n {
      if n.is_multiple_of(p) {
        for i in 1..=p {
          seq.push(a[i]);
        }
      }
    } else {
      a[t] = a[t - p];
      db(t + 1, p, n, k, a, seq);
      for j in (a[t - p] + 1)..k {
        a[t] = j;
        db(t + 1, t, n, k, a, seq);
      }
    }
  }

  db(1, 1, n, k, &mut a, &mut sequence);

  let result: Vec<Expr> =
    sequence.iter().map(|&idx| alphabet[idx].clone()).collect();
  Ok(Expr::List(result.into()))
}

/// BellY[n, k, {x1, x2, ...}] - Partial Bell polynomial (Bell Y polynomial)
/// B_{n,k}(x1, x2, ..., x_{n-k+1})
/// Uses the formula: sum over all partitions of n into k parts
/// The columns of a matrix given as a list of equal-length rows.
fn matrix_columns(m: &Expr) -> Option<Vec<Vec<Expr>>> {
  let Expr::List(rows) = m else { return None };
  let rows: Vec<&[Expr]> = rows
    .iter()
    .map(|r| match r {
      Expr::List(c) => Some(c.as_slice()),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let width = rows.first()?.len();
  if width == 0 || rows.iter().any(|r| r.len() != width) {
    return None;
  }
  Some(
    (0..width)
      .map(|j| rows.iter().map(|r| r[j].clone()).collect())
      .collect(),
  )
}

/// The generalized partial Bell polynomial of the composition of the
/// functions whose derivatives are `cols` (outermost first):
/// B(n, k, {g, rest…}) = Sum[B(j, k, g) B(n, j, rest…), {j, k, n}].
fn bell_y_composition(
  n: usize,
  k: usize,
  cols: &[Vec<Expr>],
) -> Result<Expr, InterpreterError> {
  if k > n {
    return Ok(Expr::Integer(0));
  }
  Ok(bell_y_compositions(n, cols)?.swap_remove(k))
}

/// B(n, k, cols) for every k in 0..=n, by dynamic programming from the
/// innermost function out. The recursion of the defining sum went one
/// stack frame deep per column and branched n ways at each, so a matrix of
/// a thousand columns overflowed the stack (and its time was exponential).
fn bell_y_compositions(
  n: usize,
  cols: &[Vec<Expr>],
) -> Result<Vec<Expr>, InterpreterError> {
  // B(n, j, {}) = δ(n, j).
  let mut inner: Vec<Expr> =
    (0..=n).map(|j| Expr::Integer(i128::from(j == n))).collect();
  for (depth, col) in cols.iter().enumerate().rev() {
    crate::evaluator::check_limits()?;
    let partial = |j: usize, k: usize| {
      bell_y_ast(&[
        Expr::Integer(j as i128),
        Expr::Integer(k as i128),
        Expr::List(col.clone().into()),
      ])
    };
    // The innermost function alone: its own partial polynomials.
    if depth + 1 == cols.len() {
      inner = (0..=n).map(|k| partial(n, k)).collect::<Result<_, _>>()?;
      continue;
    }
    let mut outer = Vec::with_capacity(n + 1);
    for k in 0..=n {
      let mut terms = Vec::new();
      for (j, w) in inner.iter().enumerate().skip(k) {
        if matches!(w, Expr::Integer(0)) {
          continue;
        }
        let b = partial(j, k)?;
        if matches!(b, Expr::Integer(0)) {
          continue;
        }
        terms.push(crate::helpers::times2(b, w.clone()));
      }
      outer.push(crate::evaluator::evaluate_expr_to_expr(
        &crate::helpers::call("Plus", terms),
      )?);
    }
    inner = outer;
  }
  Ok(inner)
}

/// BellY[m]: the generalized Bell polynomial of the matrix m, whose first
/// column weighs the generalized partial polynomials of the others.
pub fn bell_y_matrix_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Some(cols) = matrix_columns(&args[0]) else {
    return Ok(unevaluated("BellY", args));
  };
  let n = cols[0].len();
  let compositions = bell_y_compositions(n, &cols[1..])?;
  let mut terms = Vec::new();
  for (k, inner) in compositions.into_iter().enumerate().skip(1) {
    // Each partial polynomial is factored: `3*a2*a3*b1*(a3^2*b2 + a2*b3)`.
    let inner = crate::evaluator::evaluate_expr_to_expr(
      &crate::helpers::call1("Factor", inner),
    )?;
    terms.push(crate::helpers::times2(cols[0][k - 1].clone(), inner));
  }
  crate::evaluator::evaluate_expr_to_expr(&crate::helpers::call("Plus", terms))
}

pub fn bell_y_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 3
    && let Some(position) = args[..2].iter().position(|a| {
      crate::functions::predicate_ast::is_numeric_q(a)
        && !matches!(a, Expr::Integer(n) if *n >= 0)
    })
  {
    let held = unevaluated("BellY", args);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "BellY::intnm: Non-negative machine-sized integer expected at \
         position {} in ",
        position + 1
      ),
      &held,
      ".",
    ));
    return Ok(held);
  }
  // BellY[n, k, m] with a matrix m: the generalized partial polynomial.
  if args.len() == 3
    && let Some(cols) = matrix_columns(&args[2])
    && matches!(&args[2], Expr::List(rows) if rows.iter().all(|r| matches!(r, Expr::List(_))))
    && let (Some(n), Some(k)) = (expr_to_i128(&args[0]), expr_to_i128(&args[1]))
    && n >= 0
    && k >= 0
  {
    return bell_y_composition(n as usize, k as usize, &cols);
  }
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n as usize,
    _ => {
      return Ok(unevaluated("BellY", args));
    }
  };
  let k = match expr_to_i128(&args[1]) {
    Some(k) if k >= 0 => k as usize,
    _ => {
      return Ok(unevaluated("BellY", args));
    }
  };
  let xs = match &args[2] {
    Expr::List(items) => items.clone(),
    _ => {
      return Ok(unevaluated("BellY", args));
    }
  };

  // Base cases
  if n == 0 && k == 0 {
    return Ok(Expr::Integer(1));
  }
  if k == 0 || n == 0 {
    return Ok(Expr::Integer(0));
  }
  if k > n {
    return Ok(Expr::Integer(0));
  }

  // Generate all partitions of n into exactly k parts,
  // where each part is between 1 and n-k+1
  // A partition here is (j1, j2, ..., j_{n-k+1}) where j_i >= 0,
  // sum(i * j_i) = n, sum(j_i) = k
  let max_part = n - k + 1;
  let mut terms: Vec<Expr> = Vec::new();

  // Enumerate partitions using recursive approach
  let mut partition = vec![0usize; max_part + 1]; // partition[i] = count of parts equal to i
  bell_y_enumerate(n, k, max_part, &mut partition, &xs, &mut terms)?;

  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  if terms.len() == 1 {
    return Ok(terms.into_iter().next().unwrap());
  }
  crate::evaluator::evaluate_function_call_ast("Plus", &terms)
}

/// Recursively enumerate partitions for BellY
fn bell_y_enumerate(
  remaining_sum: usize,
  remaining_parts: usize,
  max_val: usize,
  partition: &mut Vec<usize>,
  xs: &[Expr],
  terms: &mut Vec<Expr>,
) -> Result<(), InterpreterError> {
  if remaining_parts == 0 {
    if remaining_sum == 0 {
      // Compute the term: n! / (prod(j_i!) * prod((i!)^j_i)) * prod(x_i^j_i)
      // The coefficient is: n! / (j1! * j2! * ... * (1!)^j1 * (2!)^j2 * ...)
      // But for BellY, the formula is:
      // (n! / prod(j_i! * i!^j_i)) * prod(x_i^j_i)
      // where the sum is over partitions satisfying sum(i*j_i)=n, sum(j_i)=k
      let n: usize = partition
        .iter()
        .enumerate()
        .map(|(i, &count)| i * count)
        .sum();
      let mut coeff_num = BigInt::from(1);
      // n!
      for i in 1..=n {
        coeff_num *= BigInt::from(i);
      }
      let mut coeff_den = BigInt::from(1);
      let mut factors: Vec<Expr> = Vec::new();
      for (i, &j_i) in partition.iter().enumerate() {
        if i == 0 || j_i == 0 {
          continue;
        }
        // j_i!
        for m in 1..=j_i {
          coeff_den *= BigInt::from(m);
        }
        // (i!)^j_i
        let mut i_fact = BigInt::from(1);
        for m in 1..=i {
          i_fact *= BigInt::from(m);
        }
        for _ in 0..j_i {
          coeff_den *= &i_fact;
        }
        // x_i^j_i (x is 0-indexed, x[0] = x_1 which corresponds to i=1)
        // A variable that is not given is zero, and so is the term.
        let Some(x) = xs.get(i - 1) else {
          return Ok(());
        };
        if j_i == 1 {
          factors.push(x.clone());
        } else {
          factors.push(pow(x.clone(), Expr::Integer(j_i as i128)));
        }
      }
      let coeff = coeff_num / coeff_den;
      let coeff_expr = bigint_to_expr(coeff.clone());
      let term = if coeff == BigInt::from(1) && !factors.is_empty() {
        if factors.len() == 1 {
          factors[0].clone()
        } else {
          times(factors)
        }
      } else if factors.is_empty() {
        coeff_expr
      } else {
        let mut all = vec![coeff_expr];
        all.extend(factors);
        times(all)
      };
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&term)?;
      terms.push(evaluated);
    }
    return Ok(());
  }

  if max_val == 0 {
    return Ok(());
  }

  // Try each count for parts of size max_val
  let max_count = std::cmp::min(remaining_parts, remaining_sum / max_val);
  for count in (0..=max_count).rev() {
    partition[max_val] = count;
    bell_y_enumerate(
      remaining_sum - max_val * count,
      remaining_parts - count,
      max_val - 1,
      partition,
      xs,
      terms,
    )?;
  }
  partition[max_val] = 0;
  Ok(())
}

/// FiniteGroupCount[n] - Number of groups of order n
/// Uses a lookup table for orders 1-2047
pub fn finite_group_count_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 0 => n as usize,
    Some(_) => {
      // Negative: return unevaluated (Wolfram returns error message)
      return Ok(unevaluated("FiniteGroupCount", args));
    }
    None => {
      return Ok(unevaluated("FiniteGroupCount", args));
    }
  };

  if n < FINITE_GROUP_COUNT_TABLE.len() {
    return Ok(bigint_to_expr(BigInt::from(FINITE_GROUP_COUNT_TABLE[n])));
  }

  // Beyond lookup table range, return unevaluated
  Ok(unevaluated("FiniteGroupCount", args))
}

/// FiniteAbelianGroupCount[n] - Number of abelian groups of order n
/// Equals the product of partition numbers of the exponents in the prime factorization
pub fn finite_abelian_group_count_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let n = match expr_to_i128(&args[0]) {
    Some(n) if n >= 1 => n,
    // There are no abelian groups of order 0, so Wolfram returns 0.
    Some(0) => return Ok(bigint_to_expr(BigInt::from(0))),
    // Any other number is no group order; a symbol may yet become one.
    _ => {
      if crate::functions::predicate_ast::is_numeric_q(&args[0]) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "FiniteAbelianGroupCount::intp: Positive integer expected at \
           position 1 in ",
          &unevaluated("FiniteAbelianGroupCount", args),
          ".",
        ));
      }
      return Ok(unevaluated("FiniteAbelianGroupCount", args));
    }
  };

  if n == 1 {
    return Ok(Expr::Integer(1));
  }

  // Factor n and compute product of partition counts of exponents
  let mut num = n.unsigned_abs();
  let mut result = BigInt::from(1);

  // Factor out 2
  let mut exp = 0usize;
  while num % 2 == 0 {
    exp += 1;
    num /= 2;
  }
  if exp > 0 {
    result *= partitions_p(exp);
  }

  // Factor out odd primes
  let mut i: u128 = 3;
  while i * i <= num {
    let mut exp = 0usize;
    while num % i == 0 {
      exp += 1;
      num /= i;
    }
    if exp > 0 {
      result *= partitions_p(exp);
    }
    i += 2;
  }
  if num > 1 {
    // Remaining prime factor with exponent 1, partitions_p(1) = 1
    // result *= 1; -- no-op
  }

  Ok(bigint_to_expr(result))
}

// Lookup table for FiniteGroupCount[n] for n = 0..2047
// Source: OEIS A000001
#[rustfmt::skip]
const FINITE_GROUP_COUNT_TABLE: &[u64] = &[
  /* 0 */ 0, 1, 1, 1, 2, 1, 2, 1, 5, 2, 2, 1, 5, 1, 2, 1,
  /* 16 */ 14, 1, 5, 1, 5, 2, 2, 1, 15, 2, 2, 5, 4, 1, 4, 1,
  /* 32 */ 51, 1, 2, 1, 14, 1, 2, 2, 14, 1, 6, 1, 4, 2, 2, 1,
  /* 48 */ 52, 2, 5, 1, 5, 1, 15, 2, 13, 2, 2, 1, 13, 1, 2, 4,
  /* 64 */ 267, 1, 4, 1, 5, 1, 4, 1, 50, 1, 2, 3, 4, 1, 6, 1,
  /* 80 */ 52, 15, 2, 1, 15, 1, 2, 1, 12, 1, 10, 1, 4, 2, 2, 1,
  /* 96 */ 231, 1, 5, 2, 16, 1, 4, 1, 14, 2, 2, 1, 45, 1, 6, 2,
  /* 112 */ 43, 1, 6, 1, 5, 4, 2, 1, 47, 2, 2, 1, 4, 5, 16, 1,
  /* 128 */ 2328, 2, 4, 1, 10, 1, 2, 5, 15, 1, 4, 1, 11, 1, 2, 1,
  /* 144 */ 197, 1, 2, 6, 5, 1, 13, 1, 12, 2, 4, 2, 18, 1, 2, 1,
  /* 160 */ 238, 1, 55, 1, 5, 2, 2, 1, 57, 2, 4, 5, 4, 1, 4, 2,
  /* 176 */ 42, 1, 2, 1, 37, 1, 4, 2, 12, 1, 6, 1, 4, 13, 4, 1,
  /* 192 */ 1543, 1, 2, 2, 12, 1, 10, 1, 52, 2, 2, 2, 12, 2, 2, 2,
  /* 208 */ 51, 1, 12, 1, 5, 1, 2, 1, 177, 1, 2, 2, 15, 1, 6, 1,
  /* 224 */ 197, 6, 2, 1, 15, 1, 4, 2, 14, 1, 16, 1, 4, 2, 4, 1,
  /* 240 */ 208, 1, 5, 67, 5, 2, 4, 1, 12, 1, 15, 1, 46, 2, 2, 1,
  /* 256 */ 56092, 1, 6, 1, 15, 2, 2, 1, 39, 1, 4, 1, 4, 1, 30, 1,
  /* 272 */ 54, 5, 2, 4, 10, 1, 2, 4, 40, 1, 4, 1, 4, 2, 4, 1,
  /* 288 */ 1045, 2, 4, 2, 5, 1, 23, 1, 14, 5, 2, 1, 49, 2, 2, 1,
  /* 304 */ 42, 2, 10, 1, 9, 2, 6, 1, 61, 1, 2, 4, 4, 1, 4, 1,
  /* 320 */ 1640, 1, 4, 1, 176, 2, 2, 2, 15, 1, 12, 1, 4, 5, 2, 1,
  /* 336 */ 228, 1, 5, 1, 15, 1, 18, 5, 12, 1, 2, 1, 12, 1, 10, 14,
  /* 352 */ 195, 1, 4, 2, 5, 2, 2, 1, 162, 2, 2, 3, 11, 1, 6, 1,
  /* 368 */ 42, 2, 4, 1, 15, 1, 4, 7, 12, 1, 60, 1, 11, 2, 2, 1,
  /* 384 */ 20169, 2, 2, 4, 5, 1, 12, 1, 44, 1, 2, 1, 30, 1, 2, 5,
  /* 400 */ 221, 1, 6, 1, 5, 16, 6, 1, 46, 1, 6, 1, 4, 1, 10, 1,
  /* 416 */ 235, 2, 4, 1, 41, 1, 2, 2, 14, 2, 4, 1, 4, 2, 4, 1,
  /* 432 */ 775, 1, 4, 1, 5, 1, 6, 1, 51, 13, 4, 1, 18, 1, 2, 1,
  /* 448 */ 1396, 1, 34, 1, 5, 2, 2, 1, 54, 1, 2, 5, 11, 1, 12, 1,
  /* 464 */ 51, 4, 2, 1, 55, 1, 4, 2, 12, 1, 6, 2, 11, 2, 2, 1,
  /* 480 */ 1213, 1, 2, 2, 12, 1, 261, 1, 14, 2, 10, 1, 12, 1, 4, 4,
  /* 496 */ 42, 2, 4, 1, 56, 1, 2, 2, 195, 2, 6, 6, 4, 1, 8, 1,
  /* 512 */ 10494213, 15, 2, 1, 15, 1, 4, 1, 49, 1, 10, 1, 4, 6, 2, 1,
  /* 528 */ 170, 2, 4, 2, 9, 1, 4, 1, 12, 1, 2, 2, 119, 1, 2, 2,
  /* 544 */ 246, 1, 24, 1, 5, 4, 16, 1, 39, 1, 2, 2, 4, 1, 16, 1,
  /* 560 */ 180, 1, 2, 1, 10, 1, 2, 49, 12, 1, 12, 1, 11, 1, 4, 2,
  /* 576 */ 8681, 1, 5, 2, 15, 1, 6, 1, 15, 4, 2, 1, 66, 1, 4, 1,
  /* 592 */ 51, 1, 30, 1, 5, 2, 4, 1, 205, 1, 6, 4, 4, 7, 4, 1,
  /* 608 */ 195, 3, 6, 1, 36, 1, 2, 2, 35, 1, 6, 1, 15, 5, 2, 1,
  /* 624 */ 260, 15, 2, 2, 5, 1, 32, 1, 12, 2, 2, 1, 12, 2, 4, 2,
  /* 640 */ 21541, 1, 4, 1, 9, 2, 4, 1, 757, 1, 10, 5, 4, 1, 6, 2,
  /* 656 */ 53, 5, 4, 1, 40, 1, 2, 2, 12, 1, 18, 1, 4, 2, 4, 1,
  /* 672 */ 1280, 1, 2, 17, 16, 1, 4, 1, 53, 1, 4, 1, 51, 1, 15, 2,
  /* 688 */ 42, 2, 8, 1, 5, 4, 2, 1, 44, 1, 2, 1, 36, 1, 62, 1,
  /* 704 */ 1387, 1, 2, 1, 10, 1, 6, 4, 15, 1, 12, 2, 4, 1, 2, 1,
  /* 720 */ 840, 1, 5, 2, 5, 2, 13, 1, 40, 504, 4, 1, 18, 1, 2, 6,
  /* 736 */ 195, 2, 10, 1, 15, 5, 4, 1, 54, 1, 2, 2, 11, 1, 39, 1,
  /* 752 */ 42, 1, 4, 2, 189, 1, 2, 2, 39, 1, 6, 1, 4, 2, 2, 1,
  /* 768 */ 1090235, 1, 12, 1, 5, 1, 16, 4, 15, 5, 2, 1, 53, 1, 4, 5,
  /* 784 */ 172, 1, 4, 1, 5, 1, 4, 2, 137, 1, 2, 1, 4, 1, 24, 1,
  /* 800 */ 1211, 2, 2, 1, 15, 1, 4, 1, 14, 1, 113, 1, 16, 2, 4, 1,
  /* 816 */ 205, 1, 2, 11, 20, 1, 4, 1, 12, 5, 4, 1, 30, 1, 4, 2,
  /* 832 */ 1630, 2, 6, 1, 9, 13, 2, 1, 186, 2, 2, 1, 4, 2, 10, 2,
  /* 848 */ 51, 2, 10, 1, 10, 1, 4, 5, 12, 1, 12, 1, 11, 2, 2, 1,
  /* 864 */ 4725, 1, 2, 3, 9, 1, 8, 1, 14, 4, 4, 5, 18, 1, 2, 1,
  /* 880 */ 221, 1, 68, 1, 15, 1, 2, 1, 61, 2, 4, 15, 4, 1, 4, 1,
  /* 896 */ 19349, 2, 2, 1, 150, 1, 4, 7, 15, 2, 6, 1, 4, 2, 8, 1,
  /* 912 */ 222, 1, 2, 4, 5, 1, 30, 1, 39, 2, 2, 1, 34, 2, 2, 4,
  /* 928 */ 235, 1, 18, 2, 5, 1, 2, 2, 222, 1, 4, 2, 11, 1, 6, 1,
  /* 944 */ 42, 13, 4, 1, 15, 1, 10, 1, 42, 1, 10, 2, 4, 1, 2, 1,
  /* 960 */ 11394, 2, 4, 2, 5, 1, 12, 1, 42, 2, 4, 1, 900, 1, 2, 6,
  /* 976 */ 51, 1, 6, 2, 34, 5, 2, 1, 46, 1, 4, 2, 11, 1, 30, 1,
  /* 992 */ 196, 2, 6, 1, 10, 1, 2, 15, 199, 1, 4, 1, 4, 2, 2, 1,
  /* 1008 */ 954, 1, 6, 2, 13, 1, 23, 2, 12, 2, 2, 1, 37, 1, 4, 2,
  /* 1024 */ 49487365422, 4, 66, 2, 5, 19, 4, 1, 54, 1, 4, 2, 11, 1, 4, 1,
  /* 1040 */ 231, 1, 2, 1, 36, 2, 2, 2, 12, 1, 40, 1, 4, 51, 4, 2,
  /* 1056 */ 1028, 1, 5, 1, 15, 1, 10, 1, 35, 2, 4, 1, 12, 1, 4, 4,
  /* 1072 */ 42, 1, 4, 2, 5, 1, 10, 1, 583, 2, 2, 6, 4, 2, 6, 1,
  /* 1088 */ 1681, 6, 4, 1, 77, 1, 2, 2, 15, 1, 16, 1, 51, 2, 4, 1,
  /* 1104 */ 170, 1, 4, 5, 5, 1, 12, 1, 12, 2, 2, 1, 46, 1, 4, 2,
  /* 1120 */ 1092, 1, 8, 1, 5, 14, 2, 2, 39, 1, 4, 2, 4, 1, 254, 1,
  /* 1136 */ 42, 2, 2, 1, 41, 1, 2, 5, 39, 1, 4, 1, 11, 1, 10, 1,
  /* 1152 */ 157877, 1, 2, 4, 16, 1, 6, 1, 49, 13, 4, 1, 18, 1, 4, 1,
  /* 1168 */ 53, 1, 32, 1, 5, 1, 2, 2, 279, 1, 4, 2, 11, 1, 4, 3,
  /* 1184 */ 235, 2, 2, 1, 99, 1, 8, 2, 14, 1, 6, 1, 11, 14, 2, 1,
  /* 1200 */ 1040, 1, 2, 1, 13, 2, 16, 1, 12, 5, 27, 1, 12, 1, 2, 69,
  /* 1216 */ 1387, 1, 16, 1, 20, 2, 4, 1, 164, 4, 2, 2, 4, 1, 12, 1,
  /* 1232 */ 153, 2, 2, 1, 15, 1, 2, 2, 51, 1, 30, 1, 4, 1, 4, 1,
  /* 1248 */ 1460, 1, 55, 4, 5, 1, 12, 2, 14, 1, 4, 1, 131, 1, 2, 2,
  /* 1264 */ 42, 3, 6, 1, 5, 5, 4, 1, 44, 1, 10, 3, 11, 1, 10, 1,
  /* 1280 */ 1116461, 5, 2, 1, 10, 1, 2, 4, 35, 1, 12, 1, 11, 1, 2, 1,
  /* 1296 */ 3609, 1, 4, 2, 50, 1, 24, 1, 12, 2, 2, 1, 18, 1, 6, 2,
  /* 1312 */ 244, 1, 18, 1, 9, 2, 2, 1, 181, 1, 2, 51, 4, 2, 12, 1,
  /* 1328 */ 42, 1, 8, 5, 61, 1, 4, 1, 12, 1, 6, 1, 11, 2, 4, 1,
  /* 1344 */ 11720, 1, 2, 1, 5, 1, 112, 1, 52, 1, 2, 2, 12, 1, 4, 4,
  /* 1360 */ 245, 1, 4, 1, 9, 5, 2, 1, 211, 2, 4, 2, 38, 1, 6, 15,
  /* 1376 */ 195, 15, 6, 2, 29, 1, 2, 1, 14, 1, 32, 1, 4, 2, 4, 1,
  /* 1392 */ 198, 1, 4, 8, 5, 1, 4, 1, 153, 1, 2, 1, 227, 2, 4, 5,
  /* 1408 */ 19324, 1, 8, 1, 5, 4, 4, 1, 39, 1, 2, 2, 15, 4, 16, 1,
  /* 1424 */ 53, 6, 4, 1, 40, 1, 12, 5, 12, 1, 4, 2, 4, 1, 2, 1,
  /* 1440 */ 5958, 1, 4, 5, 12, 2, 6, 1, 14, 4, 10, 1, 40, 1, 2, 2,
  /* 1456 */ 179, 1, 1798, 1, 15, 2, 4, 1, 61, 1, 2, 5, 4, 1, 46, 1,
  /* 1472 */ 1387, 1, 6, 2, 36, 2, 2, 1, 49, 1, 24, 1, 11, 10, 2, 1,
  /* 1488 */ 222, 1, 4, 3, 5, 1, 10, 1, 41, 2, 4, 1, 174, 1, 2, 2,
  /* 1504 */ 195, 2, 4, 1, 15, 1, 6, 1, 889, 1, 2, 2, 4, 1, 12, 2,
  /* 1520 */ 178, 13, 2, 1, 15, 4, 4, 1, 12, 1, 20, 1, 4, 5, 4, 1,
  /* 1536 */ 408641062, 1, 2, 60, 36, 1, 4, 1, 15, 2, 2, 1, 46, 1, 16, 1,
  /* 1552 */ 54, 1, 24, 2, 5, 2, 4, 1, 221, 1, 4, 1, 11, 1, 30, 1,
  /* 1568 */ 928, 2, 4, 1, 10, 2, 2, 13, 14, 1, 4, 1, 11, 2, 6, 1,
  /* 1584 */ 697, 1, 4, 3, 5, 1, 8, 1, 12, 5, 2, 2, 64, 1, 4, 2,
  /* 1600 */ 10281, 1, 10, 1, 5, 1, 4, 1, 54, 1, 8, 2, 11, 1, 4, 1,
  /* 1616 */ 51, 6, 2, 1, 477, 1, 2, 2, 56, 5, 6, 1, 11, 5, 4, 1,
  /* 1632 */ 1213, 1, 4, 2, 5, 1, 72, 1, 68, 2, 2, 1, 12, 1, 2, 13,
  /* 1648 */ 42, 1, 38, 1, 9, 2, 2, 2, 137, 1, 2, 5, 11, 1, 6, 1,
  /* 1664 */ 21507, 5, 10, 1, 15, 1, 4, 1, 34, 2, 60, 2, 4, 5, 2, 1,
  /* 1680 */ 1005, 2, 5, 2, 5, 1, 4, 1, 12, 1, 10, 1, 30, 1, 10, 1,
  /* 1696 */ 235, 1, 6, 1, 50, 309, 4, 2, 39, 7, 2, 1, 11, 1, 36, 2,
  /* 1712 */ 42, 2, 2, 5, 40, 1, 2, 2, 39, 1, 12, 1, 4, 3, 2, 1,
  /* 1728 */ 47937, 1, 4, 2, 5, 1, 13, 1, 35, 4, 4, 1, 37, 1, 4, 2,
  /* 1744 */ 51, 1, 16, 1, 9, 1, 30, 2, 64, 1, 2, 14, 4, 1, 4, 1,
  /* 1760 */ 1285, 1, 2, 1, 228, 1, 2, 5, 53, 1, 8, 2, 4, 2, 2, 4,
  /* 1776 */ 260, 1, 6, 1, 15, 1, 110, 1, 12, 2, 4, 1, 12, 1, 4, 5,
  /* 1792 */ 1083553, 1, 12, 1, 5, 1, 4, 1, 749, 1, 4, 2, 11, 3, 30, 1,
  /* 1808 */ 54, 13, 6, 1, 15, 2, 2, 9, 12, 1, 10, 1, 35, 2, 2, 1,
  /* 1824 */ 1264, 2, 4, 6, 5, 1, 18, 1, 14, 2, 4, 1, 117, 1, 2, 2,
  /* 1840 */ 178, 1, 6, 1, 5, 4, 4, 1, 162, 2, 10, 1, 4, 1, 16, 1,
  /* 1856 */ 1630, 2, 2, 2, 56, 1, 10, 15, 15, 1, 4, 1, 4, 2, 12, 1,
  /* 1872 */ 1096, 1, 2, 21, 9, 1, 6, 1, 39, 5, 2, 1, 18, 1, 4, 2,
  /* 1888 */ 195, 1, 120, 1, 9, 2, 2, 1, 54, 1, 4, 4, 36, 1, 4, 1,
  /* 1904 */ 186, 2, 2, 1, 36, 1, 6, 15, 12, 1, 8, 1, 4, 5, 4, 1,
  /* 1920 */ 241004, 1, 5, 1, 15, 4, 10, 1, 15, 2, 4, 1, 34, 1, 2, 4,
  /* 1936 */ 167, 1, 12, 1, 15, 1, 2, 1, 3973, 1, 4, 1, 4, 1, 40, 1,
  /* 1952 */ 235, 11, 2, 1, 15, 1, 6, 1, 144, 1, 18, 1, 4, 2, 2, 2,
  /* 1968 */ 203, 1, 4, 15, 15, 1, 12, 2, 39, 1, 4, 1, 120, 1, 2, 2,
  /* 1984 */ 1388, 1, 6, 1, 13, 4, 4, 1, 39, 1, 2, 5, 4, 1, 66, 1,
  /* 2000 */ 963, 1, 8, 1, 10, 2, 4, 4, 12, 2, 12, 1, 4, 2, 4, 2,
  /* 2016 */ 6538, 1, 2, 2, 20, 1, 6, 2, 46, 63, 2, 1, 88, 1, 12, 1,
  /* 2032 */ 42, 1, 10, 2, 5, 5, 2, 1, 175, 2, 2, 2, 11, 1, 12, 1,
];

/// Return 2*j as i128 if `expr` is a non-negative integer or half-integer,
/// else None. Supports `Rational[n, 2]` and `Integer`.
fn two_half_int(expr: &Expr) -> Option<i128> {
  match expr_to_rational(expr) {
    Some((n, 1)) => Some(n.checked_mul(2)?),
    Some((n, 2)) => Some(n),
    _ => None,
  }
}

/// ThreeJSymbol[{j1, m1}, {j2, m2}, {j3, m3}]
///
/// Currently implements only the degenerate cases that evaluate to 0:
/// - m1 + m2 + m3 ≠ 0
/// - |m_i| > j_i for any i
/// - |j1 - j2| > j3 or j3 > j1 + j2 (triangle inequality)
///
/// For all other (valid) cases the call is returned unchanged.
/// Does a 3j symbol vanish by the triangle condition or for impossible
/// projections? That is reported. (Twice the angular momenta are given.)
fn three_j_vanishes(two_j: [i128; 3], two_m: [i128; 3]) -> bool {
  let [j1, j2, j3] = two_j;
  let (tag, fault) = if j3 < (j1 - j2).abs()
    || j3 > j1 + j2
    || (j1 + j2 + j3).rem_euclid(2) != 0
  {
    ("tri", "triangular")
  } else if two_m.iter().sum::<i128>() != 0
    || two_j
      .iter()
      .zip(&two_m)
      .any(|(j, m)| m.abs() > *j || (j - m).rem_euclid(2) != 0)
  {
    ("phy", "physical")
  } else {
    return false;
  };
  let pairs = two_j
    .iter()
    .zip(&two_m)
    .map(|(j, m)| {
      Expr::List(vec![make_rational(*j, 2), make_rational(*m, 2)].into())
    })
    .collect();
  crate::emit_message(&crate::syntax::format_message_slots(
    &format!("ClebschGordan::{tag}: {{}} is not {fault}."),
    &[&call("ThreeJSymbol", pairs)],
  ));
  true
}

/// 0 with a message when a projection is a fraction other than a half-integer.
fn unphysical_projection(pairs: &[Expr]) -> Option<Expr> {
  let fine = pairs.iter().all(|p| {
    matches!(p, Expr::List(items) if items.len() == 2
      && two_half_int(&items[0]).is_some()
      && try_eval_to_f64(&items[1]).is_some())
  });
  if !fine {
    return None;
  }
  crate::emit_message(&crate::syntax::format_message_slots(
    "ClebschGordan::phy: {} is not physical.",
    &[&call("ThreeJSymbol", pairs.to_vec())],
  ));
  Some(Expr::Integer(0))
}

/// The zero of a symbol of which some `j` is a number but no half of a
/// natural one, reported as `head::tri` about `symbol`.
fn no_triangle(head: &str, symbol: &Expr, js: &[&Expr]) -> Option<Expr> {
  let numeric = crate::functions::predicate_ast::is_numeric_q;
  if !js.iter().all(|j| numeric(j))
    || js.iter().all(|j| two_half_int(j).is_some_and(|j| j >= 0))
  {
    return None;
  }
  crate::emit_message(&crate::syntax::format_message_slots(
    &format!("{head}::tri: {{}} is not triangular."),
    &[symbol],
  ));
  Some(Expr::Integer(0))
}

/// `no_triangle` for the pairs `{j, m}` of `ThreeJSymbol`, all of numbers.
fn no_triangle_of_pairs(pairs: &[Expr]) -> Option<Expr> {
  let mut js = Vec::new();
  for pair in pairs {
    let Expr::List(items) = pair else {
      return None;
    };
    let [j, m] = &items[..] else {
      return None;
    };
    if !crate::functions::predicate_ast::is_numeric_q(m) {
      return None;
    }
    js.push(j);
  }
  no_triangle("ClebschGordan", &call("ThreeJSymbol", pairs.to_vec()), &js)
}

pub fn three_j_symbol_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "ThreeJSymbol expects exactly 3 arguments".into(),
    ));
  }
  if let Some(zero) = no_triangle_of_pairs(args) {
    return Ok(zero);
  }
  let unchanged = || unevaluated("ThreeJSymbol", args);
  let mut two_j = [0i128; 3];
  let mut two_m = [0i128; 3];
  for (i, arg) in args.iter().enumerate() {
    let Expr::List(items) = arg else {
      return Ok(unchanged());
    };
    if items.len() != 2 {
      return Ok(unchanged());
    }
    let (Some(j2), Some(m2)) =
      (two_half_int(&items[0]), two_half_int_signed(&items[1]))
    else {
      if let Some(zero) = unphysical_projection(args) {
        return Ok(zero);
      }
      return Ok(unchanged());
    };
    two_j[i] = j2;
    two_m[i] = m2;
  }
  if three_j_vanishes(two_j, two_m) {
    return Ok(Expr::Integer(0));
  }
  // m1 + m2 + m3 must be 0
  if two_m[0] + two_m[1] + two_m[2] != 0 {
    return Ok(Expr::Integer(0));
  }
  // |m_i| <= j_i
  for i in 0..3 {
    if two_m[i].abs() > two_j[i] {
      return Ok(Expr::Integer(0));
    }
    // j_i - m_i must be an integer, i.e. 2j_i and 2m_i have the same parity
    if (two_j[i] - two_m[i]).rem_euclid(2) != 0 {
      return Ok(Expr::Integer(0));
    }
  }
  // Triangle inequality: |j1 - j2| <= j3 <= j1 + j2
  let (j1, j2, j3) = (two_j[0], two_j[1], two_j[2]);
  if j3 < (j1 - j2).abs() || j3 > j1 + j2 {
    return Ok(Expr::Integer(0));
  }
  // j1 + j2 + j3 must be an integer (i.e. 2(j1+j2+j3) even)
  if (j1 + j2 + j3).rem_euclid(2) != 0 {
    return Ok(Expr::Integer(0));
  }
  let (m1, m2, m3) = (two_m[0], two_m[1], two_m[2]);

  // Wigner 3j Racah formula:
  //   (j1 m1, j2 m2, j3 m3) = (-1)^(j1-j2-m3)
  //     · Sqrt[Δ²(j1,j2,j3) · Π_i (j_i+m_i)!·(j_i-m_i)!]
  //     · Σ_t (-1)^t / [t!·(j1+j2-j3-t)!·(j1-m1-t)!·(j2+m2-t)!
  //                      · (j3-j2+m1+t)!·(j3-j1-m2+t)!]
  // Everything below is computed in integer 2j/2m units; halve the
  // sums/differences before plugging into factorial.
  fn fact(n: i128) -> BigInt {
    let mut acc = BigInt::from(1);
    for i in 2..=n {
      acc *= i;
    }
    acc
  }
  // Δ²(j1, j2, j3): same form as the 6j helper (uses 2j units).
  let n1 = (j1 + j2 - j3) / 2;
  let n2 = i128::midpoint(j1 - j2, j3);
  let n3 = (-j1 + j2 + j3) / 2;
  let nd = (j1 + j2 + j3) / 2 + 1;
  let mut radicand_num = fact(n1) * fact(n2) * fact(n3);
  let radicand_den = fact(nd);
  // Π_i (j_i + m_i)!·(j_i - m_i)! using 2j/2m units (every sum/difference
  // is even because (2j_i, 2m_i) share parity).
  for i in 0..3 {
    let p = i128::midpoint(two_j[i], two_m[i]);
    let m = (two_j[i] - two_m[i]) / 2;
    radicand_num *= fact(p);
    radicand_num *= fact(m);
  }

  // Σ_t. t ranges over integers because every (j ± m), (j1+j2-j3) etc.
  // is an integer here.
  let t_min = [0, (j2 - j3 - m1) / 2, (j1 + m2 - j3) / 2]
    .into_iter()
    .max()
    .unwrap();
  let t_max = [(j1 + j2 - j3) / 2, (j1 - m1) / 2, i128::midpoint(j2, m2)]
    .into_iter()
    .min()
    .unwrap();
  let mut sum_num = BigInt::from(0);
  let mut sum_den = BigInt::from(1);
  let mut t = t_min;
  while t <= t_max {
    let denoms = [
      t,
      (j1 + j2 - j3) / 2 - t,
      (j1 - m1) / 2 - t,
      i128::midpoint(j2, m2) - t,
      i128::midpoint(j3 - j2, m1) + t,
      (j3 - j1 - m2) / 2 + t,
    ];
    if denoms.iter().any(|d| *d < 0) {
      t += 1;
      continue;
    }
    let mut term_den = BigInt::from(1);
    for d in denoms {
      term_den *= fact(d);
    }
    let term_num = BigInt::from(1);
    let sign = if t.rem_euclid(2) == 0 { 1 } else { -1 };
    let new_num =
      &sum_num * &term_den + BigInt::from(sign) * &term_num * &sum_den;
    let new_den = &sum_den * &term_den;
    sum_num = new_num;
    sum_den = new_den;
    t += 1;
  }

  // Sign factor: (-1)^(j1 - j2 - m3). Compute in 2j/2m units; the
  // exponent is an integer because the parity check ensures
  // 2(j1 - j2 - m3) is even.
  let outer_sign_exp = (j1 - j2 - m3) / 2;
  let outer_sign: i128 = if outer_sign_exp.rem_euclid(2) == 0 {
    1
  } else {
    -1
  };
  // Combine the outer sign with the sum's coefficient.
  sum_num *= outer_sign;

  // Split radicand into a perfect-square scalar (pulled outside) and the
  // remaining square-free residue (kept under Sqrt).
  let (out_n, in_n) = extract_perfect_square_bigint(&radicand_num);
  let (out_d, in_d) = extract_perfect_square_bigint(&radicand_den);
  let coeff_num = sum_num * &out_n;
  let coeff_den = &sum_den * &out_d;
  let coeff_expr = bigint_rational_to_expr(&coeff_num, &coeff_den);
  let radicand_expr = if in_d == BigInt::from(1) {
    bigint_to_expr(in_n)
  } else {
    crate::evaluator::evaluate_function_call_ast(
      "Rational",
      &[bigint_to_expr(in_n), bigint_to_expr(in_d)],
    )?
  };
  let sqrt =
    crate::evaluator::evaluate_function_call_ast("Sqrt", &[radicand_expr])?;
  crate::evaluator::evaluate_function_call_ast("Times", &[coeff_expr, sqrt])
}

/// SixJSymbol[{j1, j2, j3}, {j4, j5, j6}] via the Racah closed form:
///   6j = Δ(j1,j2,j3) Δ(j4,j5,j3) Δ(j4,j2,j6) Δ(j1,j5,j6) · Σ_t f(t)
/// where Δ(a,b,c) = √[(a+b-c)!(a-b+c)!(-a+b+c)!/(a+b+c+1)!] and the sum
/// over t covers the values for which every factorial argument is
/// non-negative. We accumulate the rational result symbolically as
/// `(rational coefficient) * Sqrt[rational under-radical]` and let the
/// evaluator combine these — for the all-integer triangle case this
/// collapses cleanly to a plain Rational.
pub fn six_j_symbol_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "SixJSymbol expects exactly 2 arguments".into(),
    ));
  }
  let unchanged = || unevaluated("SixJSymbol", args);
  if let [Expr::List(upper), Expr::List(lower)] = args
    && upper.len() == 3
    && lower.len() == 3
    && let js = upper.iter().chain(lower.iter()).collect::<Vec<_>>()
    && let Some(zero) = no_triangle("SixJSymbol", &unchanged(), &js)
  {
    return Ok(zero);
  }
  let mut two_j = [0i128; 6];
  // Track exactly-one symbolic j-index for the Piecewise fallback.
  let mut symbolic: Option<(usize, String)> = None;
  for (group, arg) in args.iter().enumerate() {
    let Expr::List(items) = arg else {
      return Ok(unchanged());
    };
    if items.len() != 3 {
      return Ok(unchanged());
    }
    for (k, item) in items.iter().enumerate() {
      let pos = group * 3 + k;
      if let Some(v) = two_half_int(item) {
        if v < 0 {
          return Ok(unchanged());
        }
        two_j[pos] = v;
      } else if let Expr::Identifier(name) = item {
        if symbolic.is_some() {
          return Ok(unchanged());
        }
        symbolic = Some((pos, name.clone()));
        two_j[pos] = i128::MIN; // placeholder
      } else {
        return Ok(unchanged());
      }
    }
  }

  // Symbolic branch: try each non-negative integer j-value in 2j-units
  // and emit a Piecewise of (value, var == k) branches for the ones that
  // produce a non-zero coefficient.
  if let Some((idx, sym_name)) = symbolic {
    return six_j_symbol_symbolic(args, idx, &sym_name, two_j);
  }
  let [j1, j2, j3, j4, j5, j6] = two_j;
  let triangles = [(j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3)];
  for (a, b, c) in triangles {
    if c < (a - b).abs() || c > a + b || (a + b + c).rem_euclid(2) != 0 {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "SixJSymbol::tri: SixJSymbol[".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[0]),
        crate::syntax::MessagePiece::Text(", ".to_string()),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text("] is not triangular.".to_string()),
      ]));
      return Ok(Expr::Integer(0));
    }
  }

  // Compute Δ²(a, b, c) = (a+b-c)!(a-b+c)!(-a+b+c)!/(a+b+c+1)! using
  // half-integer arithmetic — every triangle has an even sum so each of
  // (a±b±c)/2 is an integer.
  fn fact(n: i128) -> BigInt {
    let mut acc = BigInt::from(1);
    for i in 2..=n {
      acc *= i;
    }
    acc
  }
  fn delta_sq_num_den(a: i128, b: i128, c: i128) -> (BigInt, BigInt) {
    // Each triangle satisfies a+b+c even, so the half-integer factorials
    // collapse to integer factorials.
    let n1 = (a + b - c) / 2;
    let n2 = i128::midpoint(a - b, c);
    let n3 = (-a + b + c) / 2;
    let nd = (a + b + c) / 2 + 1;
    (fact(n1) * fact(n2) * fact(n3), fact(nd))
  }
  // Δ_total² = Π Δ²(triangle_i). Accumulate as (num, den).
  let mut delta_sq_num = BigInt::from(1);
  let mut delta_sq_den = BigInt::from(1);
  for (a, b, c) in triangles {
    let (n, d) = delta_sq_num_den(a, b, c);
    delta_sq_num *= n;
    delta_sq_den *= d;
  }

  // Sum range for t (in units of 2j):
  //   t_min = max(j1+j2+j3, j1+j5+j6, j4+j2+j6, j4+j5+j3)
  //   t_max = min(j1+j2+j4+j5, j1+j3+j4+j6, j2+j3+j5+j6)
  let two_t_min = [j1 + j2 + j3, j1 + j5 + j6, j4 + j2 + j6, j4 + j5 + j3]
    .into_iter()
    .max()
    .unwrap();
  let two_t_max = [j1 + j2 + j4 + j5, j1 + j3 + j4 + j6, j2 + j3 + j5 + j6]
    .into_iter()
    .min()
    .unwrap();

  // The Racah sum runs over integer t = two_t / 2; since each two_t* is
  // a sum of (potentially half-)integers with consistent parity, both
  // bounds share that parity, so step by 2 in two-units.
  let mut sum_num = BigInt::from(0);
  let mut sum_den = BigInt::from(1);
  let mut two_t = two_t_min;
  while two_t <= two_t_max {
    if two_t.rem_euclid(2) != 0 {
      // Half-integer t — Racah's sum is over integer t; if either bound
      // is half-integer we'd be in a different branch. Skip just in case.
      two_t += 2;
      continue;
    }
    let t = two_t / 2;
    let term_num = fact(t + 1);
    // Denominators (each non-negative by construction).
    let denoms = [
      (two_t - (j1 + j2 + j3)) / 2,
      (two_t - (j1 + j5 + j6)) / 2,
      (two_t - (j4 + j2 + j6)) / 2,
      (two_t - (j4 + j5 + j3)) / 2,
      ((j1 + j2 + j4 + j5) - two_t) / 2,
      ((j1 + j3 + j4 + j6) - two_t) / 2,
      ((j2 + j3 + j5 + j6) - two_t) / 2,
    ];
    let mut term_den = BigInt::from(1);
    for d in denoms {
      term_den *= fact(d);
    }
    let sign = if t.rem_euclid(2) == 0 { 1 } else { -1 };
    // sum += sign * term_num / term_den
    //      = (sign * term_num * sum_den + sum_num * term_den)
    //        / (sum_den * term_den)
    let new_num =
      &sum_num * &term_den + BigInt::from(sign) * &term_num * &sum_den;
    let new_den = &sum_den * &term_den;
    sum_num = new_num;
    sum_den = new_den;
    two_t += 2;
  }

  // Result = sqrt(delta_sq_num / delta_sq_den) * (sum_num / sum_den).
  // Split delta_sq into a perfect-square scalar (pulled outside Sqrt) and
  // a square-free residue. Done with BigInt arithmetic so it scales past
  // the u64 trial-division Sqrt fall back to.
  let (delta_sq_outside_num, delta_sq_inside_num) =
    extract_perfect_square_bigint(&delta_sq_num);
  let (delta_sq_outside_den, delta_sq_inside_den) =
    extract_perfect_square_bigint(&delta_sq_den);
  // sqrt(delta_sq_num/delta_sq_den) = (out_n/out_d) * Sqrt[in_n/in_d]
  // result = (sum_num · out_n) / (sum_den · out_d) · Sqrt[in_n/in_d]
  let coeff_num = sum_num * &delta_sq_outside_num;
  let coeff_den = &sum_den * &delta_sq_outside_den;
  let coeff_expr = bigint_rational_to_expr(&coeff_num, &coeff_den);
  let radicand_expr = if delta_sq_inside_den == BigInt::from(1) {
    bigint_to_expr(delta_sq_inside_num)
  } else {
    crate::evaluator::evaluate_function_call_ast(
      "Rational",
      &[
        bigint_to_expr(delta_sq_inside_num),
        bigint_to_expr(delta_sq_inside_den),
      ],
    )?
  };
  // Evaluate Sqrt eagerly so a perfect-square residue collapses before
  // Times is applied (`evaluate_function_call_ast` does not descend into
  // args).
  let sqrt =
    crate::evaluator::evaluate_function_call_ast("Sqrt", &[radicand_expr])?;
  crate::evaluator::evaluate_function_call_ast("Times", &[coeff_expr, sqrt])
}

/// Symbolic-index branch for `SixJSymbol`: with exactly one of the six
/// j-arguments a bare `Identifier`, enumerate the non-negative integer
/// values for that position permitted by all four triangle inequalities
/// and emit a `Piecewise[{{value, var == k}, …}, 0]` keyed on each
/// supported `k`. Returns plain `0` when the support is empty.
fn six_j_symbol_symbolic(
  args: &[Expr],
  sym_pos: usize,
  sym_name: &str,
  mut two_j: [i128; 6],
) -> Result<Expr, InterpreterError> {
  // The four triangle (a, b, c) tuples in terms of indices 0..6:
  //   (0, 1, 2), (0, 4, 5), (3, 1, 5), (3, 4, 2)
  let triangles: [(usize, usize, usize); 4] =
    [(0, 1, 2), (0, 4, 5), (3, 1, 5), (3, 4, 2)];

  // For each triangle that contains `sym_pos`, derive the constraint on
  // two_j[sym_pos]. A valid 2j must be a non-negative integer that
  // satisfies `|a - b| ≤ c ≤ a + b` plus `a + b + c ≡ 0 (mod 2)`. We
  // enforce the same `a + b + c` even parity across all four triangles
  // by collecting bounds for each triangle that contains sym_pos and
  // intersecting them.
  //
  // The sym 2j value `v` must be a non-negative integer in 2j-units;
  // we'll iterate over candidate values from 0 up to `j_max_total`
  // (the largest |a+b| from any containing triangle) and keep those
  // that pass every triangle check (both containing and not).
  let mut upper_bound: i128 = 0;
  for tri in &triangles {
    for &pos in &[tri.0, tri.1, tri.2] {
      if pos == sym_pos {
        let others: Vec<usize> = [tri.0, tri.1, tri.2]
          .iter()
          .copied()
          .filter(|&p| p != sym_pos)
          .collect();
        upper_bound = upper_bound.max(two_j[others[0]] + two_j[others[1]]);
      }
    }
  }
  // Triangles not containing sym_pos must already be valid; if any
  // fails, the whole symbol is 0.
  for &(a, b, c) in &triangles {
    if a != sym_pos && b != sym_pos && c != sym_pos {
      let ta = two_j[a];
      let tb = two_j[b];
      let tc = two_j[c];
      if tc < (ta - tb).abs()
        || tc > ta + tb
        || (ta + tb + tc).rem_euclid(2) != 0
      {
        return Ok(Expr::Integer(0));
      }
    }
  }

  // Enumerate candidate symbolic j-values in 2j-units. We only emit
  // branches for integer (not half-integer) j — wolframscript's
  // Piecewise condition restricts to integer m in our audit case.
  let mut branches: Vec<Expr> = Vec::new();
  for v_2j in (0..=upper_bound).step_by(2) {
    two_j[sym_pos] = v_2j;
    // Validate all triangles for this candidate.
    let mut ok = true;
    for &(a, b, c) in &triangles {
      let ta = two_j[a];
      let tb = two_j[b];
      let tc = two_j[c];
      if tc < (ta - tb).abs()
        || tc > ta + tb
        || (ta + tb + tc).rem_euclid(2) != 0
      {
        ok = false;
        break;
      }
    }
    if !ok {
      continue;
    }
    // Compute the concrete SixJSymbol by rebuilding args with the
    // forced value substituted in.
    let group = sym_pos / 3;
    let k = sym_pos % 3;
    let mut new_args = args.to_vec();
    if let Expr::List(items) = &new_args[group] {
      let mut new_items: Vec<Expr> = items.to_vec();
      let v_j = v_2j / 2;
      let forced = if v_2j.rem_euclid(2) == 0 {
        Expr::Integer(v_j)
      } else {
        make_rational(v_2j, 2)
      };
      new_items[k] = forced.clone();
      new_args[group] = Expr::List(new_items.into());
    }
    let value = six_j_symbol_ast(&new_args)?;
    if matches!(&value, Expr::Integer(0)) {
      continue;
    }
    let forced_value = Expr::Integer(v_2j / 2);
    let cond = Expr::Comparison {
      operands: vec![id_expr(sym_name), forced_value],
      operators: vec![ComparisonOp::Equal],
    };
    branches.push(Expr::List(vec![value, cond].into()));
  }

  if branches.is_empty() {
    return Ok(Expr::Integer(0));
  }
  Ok(call(
    "Piecewise",
    vec![Expr::List(branches.into()), Expr::Integer(0)],
  ))
}

/// Split `n` (assumed positive) into `(outside, inside)` such that
/// `n == outside^2 · inside` and `inside` is square-free. Operates on
/// BigInt directly so it works for arguments far beyond u64 range — the
/// general `Sqrt` path trial-divides over u64.
fn extract_perfect_square_bigint(n: &BigInt) -> (BigInt, BigInt) {
  use num_traits::Zero;
  if n.is_zero() {
    return (BigInt::from(1), BigInt::from(0));
  }
  let mut outside = BigInt::from(1);
  let mut inside = n.clone();
  let mut factor = BigInt::from(2);
  loop {
    let fsq = &factor * &factor;
    if fsq > inside {
      break;
    }
    while (&inside % &fsq).is_zero() {
      outside *= &factor;
      inside /= &fsq;
    }
    factor += 1;
  }
  (outside, inside)
}

fn bigint_rational_to_expr(num: &BigInt, den: &BigInt) -> Expr {
  use num_traits::One;
  if den.is_zero() {
    return id_expr("ComplexInfinity");
  }
  let (n, d) = rat_reduce_bigint(num, den);
  if d.is_one() {
    return bigint_to_expr(n);
  }
  call("Rational", vec![bigint_to_expr(n), bigint_to_expr(d)])
}

/// Like `two_half_int` but preserves sign — used for the m projections in
/// ThreeJSymbol, which may be negative.
fn two_half_int_signed(expr: &Expr) -> Option<i128> {
  // UnaryOp::Minus wrapping an integer/rational.
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = expr
  {
    return two_half_int_signed(operand).map(|v| -v);
  }
  match expr_to_rational(expr) {
    Some((n, 1)) => n.checked_mul(2),
    Some((n, 2)) => Some(n),
    _ => None,
  }
}

/// ClebschGordan[{j1, m1}, {j2, m2}, {j, m}]
///
/// Currently implements only the cases that evaluate to easily-determined
/// values:
/// - Returns 0 for degenerate inputs (invalid projections, triangle failure,
///   integer-parity mismatch).
/// - Returns 1 for the "stretched state" m1 = ±j1, m2 = ±j2 (same sign),
///   m = m1 + m2 = ±(j1+j2), j = j1+j2.
///
/// All other (valid) cases return the call unchanged.
pub fn clebsch_gordan_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "ClebschGordan expects exactly 3 arguments".into(),
    ));
  }
  let unchanged = || unevaluated("ClebschGordan", args);
  if let [first, second, Expr::List(last)] = args
    && let [j, m] = &last[..]
    && let Ok(m) = crate::evaluator::evaluate_expr_to_expr(&neg1(m.clone()))
    && let Some(zero) = no_triangle_of_pairs(&[
      first.clone(),
      second.clone(),
      Expr::List(vec![j.clone(), m].into()),
    ])
  {
    return Ok(zero);
  }
  let mut two_j = [0i128; 3];
  let mut two_m = [0i128; 3];
  // Track which `m_i` (if any) is symbolic so we can fall through to the
  // Piecewise path below.
  let mut symbolic_m: Option<(usize, String)> = None;
  for (i, arg) in args.iter().enumerate() {
    let Expr::List(items) = arg else {
      return Ok(unchanged());
    };
    if items.len() != 2 {
      return Ok(unchanged());
    }
    let Some(tj) = two_half_int(&items[0]) else {
      return Ok(unchanged());
    };
    two_j[i] = tj;
    if let Some(tm) = two_half_int_signed(&items[1]) {
      two_m[i] = tm;
    } else if let Expr::Identifier(name) = &items[1] {
      // Symbolic m_i — only allow exactly one.
      if symbolic_m.is_some() {
        return Ok(unchanged());
      }
      symbolic_m = Some((i, name.clone()));
      // Placeholder until we solve the constraint below.
      two_m[i] = i128::MIN;
    } else if let [a, b, Expr::List(last)] = args
      && let [j, m] = &last[..]
      && let Ok(m) = crate::evaluator::evaluate_expr_to_expr(&neg1(m.clone()))
      && let Some(zero) = unphysical_projection(&[
        a.clone(),
        b.clone(),
        Expr::List(vec![j.clone(), m].into()),
      ])
    {
      return Ok(zero);
    } else {
      return Ok(unchanged());
    }
  }

  // Symbolic-m branch: solve m1 + m2 = m3 for the missing projection,
  // then emit a Piecewise wrapping the concrete CG at that value.
  if let Some((idx, sym_name)) = symbolic_m {
    // Solve for the missing two_m[idx].
    two_m[idx] = match idx {
      0 => two_m[2] - two_m[1], // m1 = m3 - m2
      1 => two_m[2] - two_m[0], // m2 = m3 - m1
      2 => two_m[0] + two_m[1], // m3 = m1 + m2
      _ => unreachable!(),
    };
    // The forced m_idx is in 2m-units; the externally-visible m is
    // half of that. If 2m is odd we need a half-integer Rational; the
    // condition itself stays `m == forced` regardless.
    let forced_m_expr = if two_m[idx].rem_euclid(2) == 0 {
      Expr::Integer(two_m[idx] / 2)
    } else {
      make_rational(two_m[idx], 2)
    };
    // Build the concrete-m args and recurse so all the existing
    // selection-rule machinery runs.
    let mut concrete_args: Vec<Expr> = args.to_vec();
    if let Expr::List(items) = &concrete_args[idx]
      && items.len() == 2
    {
      let mut new_items: Vec<Expr> = items.to_vec();
      new_items[1] = forced_m_expr.clone();
      concrete_args[idx] = Expr::List(new_items.into());
    }
    let value = clebsch_gordan_ast(&concrete_args)?;
    // If the concrete CG evaluates to a literal 0 (i.e. the forced m
    // violates |m_i| ≤ j_i or some other rule), the Piecewise has no
    // non-zero branch — just return 0.
    if matches!(&value, Expr::Integer(0)) {
      return Ok(Expr::Integer(0));
    }
    let condition = Expr::Comparison {
      operands: vec![Expr::Identifier(sym_name.clone()), forced_m_expr],
      operators: vec![ComparisonOp::Equal],
    };
    let branch = Expr::List(vec![value, condition].into());
    let pw_args = Expr::List(vec![branch].into());
    return Ok(call("Piecewise", vec![pw_args, Expr::Integer(0)]));
  }

  let (j1, j2, j3) = (two_j[0], two_j[1], two_j[2]);
  let (m1, m2, m3) = (two_m[0], two_m[1], two_m[2]);

  if three_j_vanishes(two_j, [m1, m2, -m3]) {
    return Ok(Expr::Integer(0));
  }
  // m1 + m2 must equal m.
  if m1 + m2 != m3 {
    return Ok(Expr::Integer(0));
  }
  for i in 0..3 {
    if two_m[i].abs() > two_j[i] {
      return Ok(Expr::Integer(0));
    }
    // j_i - m_i must be an integer, i.e. 2j_i and 2m_i share parity.
    if (two_j[i] - two_m[i]).rem_euclid(2) != 0 {
      return Ok(Expr::Integer(0));
    }
  }
  // Triangle inequality on j1, j2, j3.
  if j3 < (j1 - j2).abs() || j3 > j1 + j2 {
    return Ok(Expr::Integer(0));
  }
  if (j1 + j2 + j3).rem_euclid(2) != 0 {
    return Ok(Expr::Integer(0));
  }

  // Stretched state: j = j1 + j2, |m_i| = j_i with matching signs.
  if j3 == j1 + j2
    && m1.abs() == j1
    && m2.abs() == j2
    && m1.signum() * m2.signum() >= 0
    && m1 + m2 == m3
  {
    return Ok(Expr::Integer(1));
  }

  // General case via the standard CG↔3j relation:
  //   CG[{j1,m1},{j2,m2},{j,m}] = (-1)^(j1-j2+m) · Sqrt[2j+1]
  //                                · ThreeJSymbol[{j1,m1},{j2,m2},{j,-m}]
  let neg_m3 = bigint_to_expr(BigInt::from(-m3)).pipe_through_rational(2);
  let three_j_args = vec![
    Expr::List(
      vec![
        bigint_to_expr(BigInt::from(j1)).pipe_through_rational(2),
        bigint_to_expr(BigInt::from(m1)).pipe_through_rational(2),
      ]
      .into(),
    ),
    Expr::List(
      vec![
        bigint_to_expr(BigInt::from(j2)).pipe_through_rational(2),
        bigint_to_expr(BigInt::from(m2)).pipe_through_rational(2),
      ]
      .into(),
    ),
    Expr::List(
      vec![
        bigint_to_expr(BigInt::from(j3)).pipe_through_rational(2),
        neg_m3,
      ]
      .into(),
    ),
  ];
  let three_j = three_j_symbol_ast(&three_j_args)?;
  // (-1)^(j1 - j2 + m3): the parity check above guarantees this exponent
  // is an integer.
  let outer_sign_exp = i128::midpoint(j1 - j2, m3);
  let outer_sign: i128 = if outer_sign_exp.rem_euclid(2) == 0 {
    1
  } else {
    -1
  };
  // Sqrt[2j3 + 1] in 2j-units: 2j3 + 1 = j3 + 1 because j3 here is the
  // _doubled_ value. Wait — j3 above is `two_j[2]`, so the actual angular
  // momentum is j3/2 and 2(j3/2) + 1 = j3 + 1. ✓
  let sqrt_factor = crate::evaluator::evaluate_function_call_ast(
    "Sqrt",
    &[Expr::Integer(j3 + 1)],
  )?;
  crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[Expr::Integer(outer_sign), sqrt_factor, three_j],
  )
}

/// Helper for `clebsch_gordan_ast`: convert an integer in 2j (or 2m)
/// units back to a half-integer Expr (i.e., divide by `denom`).
trait PipeThroughRational {
  fn pipe_through_rational(self, denom: i128) -> Expr;
}
impl PipeThroughRational for Expr {
  fn pipe_through_rational(self, denom: i128) -> Expr {
    if denom == 1 {
      return self;
    }
    if let Self::Integer(n) = self {
      if n.rem_euclid(denom) == 0 {
        return Self::Integer(n / denom);
      }
      return make_rational(n, denom);
    }
    self
  }
}

/// FareySequence[n] - ascending Farey fractions of order n;
/// FareySequence[n, k] - the k-th element (1-indexed).
///
/// Message policy matches wolframscript: a non-positive integer order
/// emits FareySequence::intpm and yields Null in the 1-argument form
/// only; an out-of-range positive integer rank emits
/// FareySequence::rank and stays unevaluated; everything else
/// (symbolic, rational, rank 0) stays silently unevaluated.
pub fn farey_sequence_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("FareySequence", args);
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated(args));
  }
  let n = match &args[0] {
    // Past the machine integers: like a non-positive order alone, quietly
    // unevaluated with a rank.
    Expr::Integer(k) if *k >= 1 && i64::try_from(*k).is_err() => {
      if args.len() == 2 {
        return Ok(unevaluated(args));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FareySequence::intpm: Positive machine-sized integer expected at position 1 in ",
        &unevaluated(args),
        ".",
      ));
      return Ok(null_expr());
    }
    Expr::Integer(k) if *k >= 1 => *k,
    Expr::Integer(_) if args.len() == 1 => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FareySequence::intpm: Positive machine-sized integer expected at position 1 in ",
        &unevaluated(args),
        ".",
      ));
      return Ok(null_expr());
    }
    _ => return Ok(unevaluated(args)),
  };

  // The sequence has about 3 n^2 / Pi^2 terms.
  crate::evaluator::reserve_memory(
    (0.304 * (n as f64).powi(2) * std::mem::size_of::<Expr>() as f64) as u128,
  )?;

  // Farey neighbor recurrence: from adjacent a/b, c/d the next term is
  // (k*c - a)/(k*d - b) with k = (n + b) div d.
  let mut terms: Vec<Expr> = Vec::new();
  let (mut a, mut b, mut c, mut d) = (0i128, 1i128, 1i128, n);
  terms.push(Expr::Integer(0));
  while c <= n {
    let k = (n + b) / d;
    let (c2, d2) = (k * c - a, k * d - b);
    a = c;
    b = d;
    c = c2;
    d = d2;
    // Farey neighbors satisfy b*c - a*d = 1, so a/b is already in lowest
    // terms and needs no (BigInt) gcd reduction.
    terms.push(if b == 1 {
      Expr::Integer(a)
    } else {
      call("Rational", vec![Expr::Integer(a), Expr::Integer(b)])
    });
  }

  if args.len() == 1 {
    return Ok(Expr::List(terms.into()));
  }
  match &args[1] {
    Expr::Integer(rank) if *rank >= 1 => {
      if *rank > terms.len() as i128 {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!(
            "FareySequence::rank: Farey sequence rank {rank} at position 2 of "
          ),
          &unevaluated(args),
          &format!(
            " is expected to be a positive integer less than or equal to {}.",
            terms.len()
          ),
        ));
        return Ok(unevaluated(args));
      }
      Ok(terms.swap_remove(*rank as usize - 1))
    }
    _ => Ok(unevaluated(args)),
  }
}

/// Fibonorial[n] - product of the first n Fibonacci numbers.
/// Negative integers give ComplexInfinity; non-integer numbers emit
/// Fibonorial::intnm and stay unevaluated; symbols stay quiet.
pub fn fibonorial_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("Fibonorial", args);
  if args.len() != 1 {
    return Ok(unevaluated(args));
  }
  let is_non_integer_number = match &args[0] {
    Expr::Real(_) => true,
    Expr::FunctionCall { name, .. } if name == "Rational" => true,
    _ => false,
  };
  match &args[0] {
    Expr::Integer(n) if *n >= 0 && i64::try_from(*n).is_err() => {
      Ok(unevaluated(args))
    }
    Expr::Integer(n) if *n >= 0 => {
      // F_1 ⋯ F_n has about 0.347 n^2 bits.
      let m = *n as f64;
      crate::evaluator::reserve_memory((0.347 * m * m / 8.0) as u128)?;
      let mut product = BigInt::from(1);
      let (mut a, mut b) = (BigInt::from(1), BigInt::from(1));
      for _ in 0..*n {
        product *= &a;
        let next = &a + &b;
        a = b;
        b = next;
      }
      Ok(bigint_to_expr(product))
    }
    Expr::Integer(_) => Ok(id_expr("ComplexInfinity")),
    _ if is_non_integer_number => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Fibonorial::intnm: Non-negative machine-sized integer expected at position 1 in ",
        &unevaluated(args),
        ".",
      ));
      Ok(unevaluated(args))
    }
    _ => Ok(unevaluated(args)),
  }
}
