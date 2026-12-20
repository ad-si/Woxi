//! Asymptotically fast high-precision arithmetic on top of astro-float.
//!
//! astro-float computes `ln` and `exp` by argument reduction and a power
//! series, which costs about `p` multiplications at `p` bits: a logarithm at
//! 250,000 digits took minutes where wolframscript takes a second. Above a
//! threshold the logarithm here uses the arithmetic-geometric mean (a
//! fixed number of square roots per bit-doubling, O(M(p) log p)), and the
//! exponential inverts it by Newton's iteration.
//!
//! (astro-float's FFT product is no help for exact integers: through 16M
//! bits it is 2–3× slower than num-bigint's Toom-3, conversions aside.)

use astro_float::{BigFloat, Consts, Exponent, RoundingMode, Sign, Word};

/// Precision (bits) from which the AGM logarithm beats astro-float's series.
const AGM_LN_BITS: usize = 2_048;
/// Precision (bits) from which the Newton exponential beats astro-float's.
const NEWTON_EXP_BITS: usize = 3_500;

/// `ln` and `exp` that switch to the asymptotically fast methods at high
/// precision; at low precision, and for special values, they are
/// astro-float's own.
pub(crate) trait FastTranscendental {
  fn ln_fast(&self, p: usize, rm: RoundingMode, cc: &mut Consts) -> BigFloat;
  fn exp_fast(&self, p: usize, rm: RoundingMode, cc: &mut Consts) -> BigFloat;
  fn pow_fast(
    &self,
    y: &BigFloat,
    p: usize,
    rm: RoundingMode,
    cc: &mut Consts,
  ) -> BigFloat;
}

impl FastTranscendental for BigFloat {
  fn ln_fast(&self, p: usize, rm: RoundingMode, cc: &mut Consts) -> BigFloat {
    if p < AGM_LN_BITS
      || self.is_nan()
      || self.is_inf()
      || self.is_zero()
      || self.is_negative()
    {
      return self.ln(p, rm, cc);
    }
    // ln 2 is cached across calls (`cached_constant`).
    if *self == BigFloat::from_word(2, 64) {
      let mut ln2 = cached_constant(1, p + 64, cc);
      if ln2.set_precision(p, rm).is_ok() {
        return ln2;
      }
    }
    agm_ln(self, p, rm, cc).unwrap_or_else(|| self.ln(p, rm, cc))
  }

  fn exp_fast(&self, p: usize, rm: RoundingMode, cc: &mut Consts) -> BigFloat {
    if p < NEWTON_EXP_BITS || self.is_nan() || self.is_inf() || self.is_zero() {
      return self.exp(p, rm, cc);
    }
    newton_exp(self, p, rm, cc).unwrap_or_else(|| self.exp(p, rm, cc))
  }

  /// self^y: an integer y by repeated squaring, otherwise (self > 0) as
  /// exp(y·ln self), carrying as many extra bits as the magnitude of
  /// y·ln self takes from the exponential's relative precision.
  /// astro-float's own `pow` is never used on finite values: it does not
  /// terminate when the power is exact (1.5^2., 4^1.5).
  fn pow_fast(
    &self,
    y: &BigFloat,
    p: usize,
    rm: RoundingMode,
    cc: &mut Consts,
  ) -> BigFloat {
    if self.is_nan() || self.is_inf() || y.is_nan() || y.is_inf() {
      return self.pow(y, p, rm, cc);
    }
    if y.is_zero() {
      return BigFloat::from_word(1, p);
    }
    if y.is_int()
      && let Some(n) = bigfloat_round_to_i64(y)
      && n.unsigned_abs() < 1 << 32
    {
      let w = p + 2 * bit_length(n.unsigned_abs() as usize) + 64;
      let work = RoundingMode::ToEven;
      let mut r = self.powi(n.unsigned_abs() as usize, w, work);
      if n < 0 {
        r = BigFloat::from_word(1, w).div(&r, w, work);
      }
      if r.set_precision(p, rm).is_err() {
        return self.pow(y, p, rm, cc);
      }
      return r;
    }
    if self.is_zero() || self.is_negative() {
      return self.pow(y, p, rm, cc);
    }
    let magnitude = |x: &BigFloat| i64::from(x.exponent().unwrap_or(0)).max(0);
    // |ln self| < 2^(bits of self's exponent) + 1.
    let log_bits = 64
      - i64::from(self.exponent().unwrap_or(0))
        .unsigned_abs()
        .leading_zeros();
    let extra = usize::try_from(magnitude(y) + i64::from(log_bits) + 64)
      .unwrap_or(usize::MAX / 4);
    let w = p + extra;
    let t =
      self
        .ln_fast(w, RoundingMode::ToEven, cc)
        .mul(y, w, RoundingMode::ToEven);
    t.exp_fast(p, rm, cc)
  }
}

thread_local! {
  /// The most precise π and ln 2 computed so far: astro-float keeps its
  /// series state but divides it out on every request, which at a million
  /// bits costs as much as a logarithm.
  static CONSTANTS: std::cell::RefCell<[Option<BigFloat>; 2]> =
    const { std::cell::RefCell::new([None, None]) };
}

/// π (`which` 0) or ln 2 (`which` 1) at `p` bits.
fn cached_constant(which: usize, p: usize, cc: &mut Consts) -> BigFloat {
  let rm = RoundingMode::ToEven;
  let cached = CONSTANTS.with(|c| {
    c.borrow()[which]
      .as_ref()
      .filter(|v| v.precision().is_some_and(|q| q >= p))
      .cloned()
  });
  if let Some(mut v) = cached
    && v.set_precision(p, rm).is_ok()
  {
    return v;
  }
  let v = match which {
    0 => cc.pi(p, rm),
    _ if p >= 4 * AGM_LN_BITS => {
      agm_ln2(p, cc).unwrap_or_else(|| cc.ln_2(p, rm))
    }
    _ => cc.ln_2(p, rm),
  };
  CONSTANTS.with(|c| c.borrow_mut()[which] = Some(v.clone()));
  v
}

/// Number of bits of `n`.
fn bit_length(n: usize) -> usize {
  n.bit_width() as usize
}

/// `x` with its binary exponent moved by `shift` (multiplied by 2^shift),
/// or `None` past the exponent range.
fn scale2(x: &BigFloat, shift: i64) -> Option<BigFloat> {
  let e = i64::from(x.exponent()?) + shift;
  let e = Exponent::try_from(e).ok()?;
  let mut y = x.clone();
  y.set_exponent(e);
  Some(y)
}

/// ln(s) = π / (2·AGM(1, 4/s)) at `w` bits, for s ≥ 2^(w/2).
fn agm_ln_of_large(
  s: &BigFloat,
  w: usize,
  cc: &mut Consts,
) -> Option<BigFloat> {
  let work = RoundingMode::ToEven;
  let mut a = BigFloat::from_word(1, w);
  let mut b = BigFloat::from_word(4, w).div(s, w, work);
  let limit = 2 * bit_length(w) + 16;
  for _ in 0..limit {
    let sum = a.add(&b, w, work);
    let next_a = scale2(&sum, -1)?;
    let next_b = a.mul(&b, w, work).sqrt(w, work);
    let diff = next_a.sub(&next_b, w, work);
    a = next_a;
    b = next_b;
    if diff.is_zero()
      || i64::from(diff.exponent()?)
        < i64::from(a.exponent()?) - i64::try_from(w).ok()?
    {
      break;
    }
  }
  if a.is_nan() || a.is_zero() {
    return None;
  }
  let pi = cached_constant(0, w, cc);
  Some(pi.div(&scale2(&a, 1)?, w, work))
}

/// ln 2 at `p` bits as ln(2^m)/m by the AGM: at high precision astro-float's
/// series for it is several times slower.
fn agm_ln2(p: usize, cc: &mut Consts) -> Option<BigFloat> {
  let w = p + 64 + 3 * bit_length(p);
  let m = w / 2 + 8;
  let mut s = BigFloat::from_word(1, w);
  s.set_exponent(Exponent::try_from(m + 1).ok()?);
  let ln_s = agm_ln_of_large(&s, w, cc)?;
  let mut ln2 = ln_s.div(
    &BigFloat::from_u64(u64::try_from(m).ok()?, 64),
    w,
    RoundingMode::ToEven,
  );
  ln2.set_precision(p, RoundingMode::ToEven).ok()?;
  Some(ln2)
}

/// ln(x) for x > 0 at `p` bits from ln(s) ≈ π / (2·AGM(1, 4/s)), with
/// s = x·2^m > 2^(w/2) so that the formula's error stays below 2^-w.
fn agm_ln(
  x: &BigFloat,
  p: usize,
  rm: RoundingMode,
  cc: &mut Consts,
) -> Option<BigFloat> {
  let work = RoundingMode::ToEven;
  let one = BigFloat::from_word(1, 64);
  // Near 1 the result is the difference of two numbers near (w/2)·ln 2:
  // every leading zero of x - 1 costs a bit.
  let d = x.sub_full_prec(&one);
  if d.is_zero() {
    return Some(BigFloat::from_word(0, p));
  }
  let near_one = usize::try_from(-i64::from(d.exponent()?)).unwrap_or(0);
  let guard = 64 + 3 * bit_length(p);
  let w = p + guard + near_one;
  // s = x·2^m with exponent w/2 + 4.
  let target = i64::try_from(w / 2 + 4).ok()?;
  let m = target - i64::from(x.exponent()?);
  let mut s = scale2(x, m)?;
  s.set_precision(w.max(s.precision()?), work).ok()?;

  let ln_s = agm_ln_of_large(&s, w, cc)?;
  // m·ln 2, with the bits m's magnitude takes from ln 2's precision.
  let m_bits = bit_length(usize::try_from(m.unsigned_abs()).ok()?);
  let ln2 = cached_constant(1, w + m_bits, cc);
  let m_ln2 = ln2.mul(&BigFloat::from_i64(m, 64), w + m_bits, work);
  let mut result = ln_s.sub(&m_ln2, w, work);
  if result.is_nan() {
    return None;
  }
  result.set_precision(p, rm).ok()?;
  Some(result)
}

/// exp(x) at `p` bits: x = n·ln 2 + r with |r| ≤ ln 2 / 2, then Newton's
/// iteration y ← y·(1 + r - ln y) from a low-precision start, doubling the
/// precision every step; exp(x) = 2^n·exp(r).
fn newton_exp(
  x: &BigFloat,
  p: usize,
  rm: RoundingMode,
  cc: &mut Consts,
) -> Option<BigFloat> {
  let work = RoundingMode::ToEven;
  let ex = i64::from(x.exponent()?);
  // Past 2^31 the result leaves the exponent range: astro-float reports
  // the overflow or underflow itself.
  if ex > 31 {
    return None;
  }
  let guard = 64 + 3 * bit_length(p);
  let w = p + guard;
  let int_bits = usize::try_from(ex.max(0)).ok()?;
  // n = round(x / ln 2) and r = x - n·ln 2, exact enough that r carries
  // w bits after the cancellation.
  let ln2 = cached_constant(1, w + int_bits + 64, cc);
  let q = x.div(&ln2, 128, work);
  let n = bigfloat_round_to_i64(&q)?;
  let r = x.sub(
    &ln2.mul(&BigFloat::from_i64(n, 64), w + int_bits + 64, work),
    w + int_bits + 64,
    work,
  );
  if r.is_nan() {
    return None;
  }
  // The precisions of the Newton steps, from w halving down to the start.
  let start = 1024usize;
  let mut steps = vec![w];
  while *steps.last()? / 2 > start {
    let last = *steps.last()?;
    steps.push(last / 2 + 32);
  }
  steps.reverse();
  // The seed from astro-float's series, on r rounded to the seed's
  // precision: the series works at its argument's precision.
  let mut seed = r.clone();
  seed.set_precision(start + 64, work).ok()?;
  let mut y = seed.exp(start + 64, work, cc);
  for &pk in &steps {
    let t = r.sub(&y.ln_fast(pk, work, cc), pk, work);
    y = y.add(&y.mul(&t, pk, work), pk, work);
  }
  let mut result = scale2(&y, n)?;
  if result.is_nan() {
    return None;
  }
  result.set_precision(p, rm).ok()?;
  Some(result)
}

/// The nearest integer to a BigFloat of magnitude below 2^62.
fn bigfloat_round_to_i64(x: &BigFloat) -> Option<i64> {
  if x.is_zero() {
    return Some(0);
  }
  let (m, _, s, e, _) = x.as_raw_parts()?;
  if e > 62 {
    return None;
  }
  if e < 0 {
    return Some(0);
  }
  // x = 0.m · 2^e: the top word holds the leading bits.
  let top = *m.last()?;
  let e = e as u32;
  let int = if e == 0 { 0 } else { top >> (Word::BITS - e) };
  let half = if e < Word::BITS {
    (top >> (Word::BITS - 1 - e)) & 1
  } else {
    0
  };
  let magnitude = i64::try_from(int + half).ok()?;
  Some(if s == Sign::Neg {
    -magnitude
  } else {
    magnitude
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  fn consts() -> Consts {
    Consts::new().unwrap()
  }

  /// Relative difference of two BigFloats, as a power of two.
  fn close(a: &BigFloat, b: &BigFloat, bits: i64) -> bool {
    let rm = RoundingMode::ToEven;
    let d = a.sub(b, a.precision().unwrap() + 64, rm);
    d.is_zero()
      || i64::from(d.exponent().unwrap()) - i64::from(a.exponent().unwrap())
        < -bits
  }

  #[test]
  fn agm_ln_matches_series() {
    let mut cc = consts();
    let rm = RoundingMode::ToEven;
    let p = 4096;
    for x in [
      BigFloat::from_f64(1.5, p),
      BigFloat::from_f64(1e-300, p),
      BigFloat::from_f64(7.25e200, p),
      BigFloat::from_f64(1.0 + 1e-12, p),
      BigFloat::from_f64(0.999_999, p),
      BigFloat::from_word(10, p),
    ] {
      let fast = agm_ln(&x, p, rm, &mut cc).unwrap();
      let slow = x.ln(p, rm, &mut cc);
      assert!(close(&fast, &slow, p as i64 - 4), "{x}");
    }
  }

  #[test]
  fn newton_exp_matches_series() {
    let mut cc = consts();
    let rm = RoundingMode::ToEven;
    let p = 4096;
    for x in [
      BigFloat::from_f64(1.5, p),
      BigFloat::from_f64(-37.75, p),
      BigFloat::from_f64(1e-9, p),
      BigFloat::from_f64(1234.5, p),
      BigFloat::from_f64(-0.3, p),
    ] {
      let fast = newton_exp(&x, p, rm, &mut cc).unwrap();
      let slow = x.exp(p, rm, &mut cc);
      assert!(close(&fast, &slow, p as i64 - 4), "{x}");
    }
  }

  #[test]
  fn agm_ln2_matches_series() {
    let mut cc = consts();
    let p = 20_000;
    let fast = agm_ln2(p, &mut cc).unwrap();
    let slow = cc.ln_2(p, RoundingMode::ToEven);
    assert!(close(&fast, &slow, p as i64 - 4));
  }
}
