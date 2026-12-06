//! Machine values of the hypergeometric family where their series cancel.
//!
//! The double-precision series for `1F1`, `0F1`, `pFq` and `2F1` lose all
//! accuracy when their terms grow far beyond the result — `1F1[1, 2, -39.44]`
//! adds terms near `10^15` to reach `0.025`. Those cases are summed here at
//! extended precision, with guard bits grown until the measured cancellation
//! is absorbed (the real series is the one behind the orthogonal polynomials,
//! [`super::orthogonal_bigfloat::pfq_bigfloat`]). `HypergeometricU` combines
//! two such series and Gamma factors at the same precision, and uses its
//! asymptotic expansion for large arguments.

use astro_float::{BigFloat, RoundingMode};

use crate::functions::math_ast::{
  bigfloat_to_f64_approx, numerical::bigfloat_from_f64, with_thread_consts,
};

use super::orthogonal_bigfloat::{
  pfq_bigfloat, pfq_series, rgamma, with_guard,
};

const RM: RoundingMode = RoundingMode::ToEven;

/// Bits a series may lose to cancellation before it is no longer worth
/// summing at extended precision (the cost grows with the square of it).
const MAX_LOSS_BITS: f64 = 3000.0;

/// `log2(max |term| / |sum|)` of the double-precision series `pFq(a; b; z)`,
/// the cancellation an extended-precision sum has to absorb, or `None` when
/// the series does not settle (divergent, or a pole in `b`).
pub(crate) fn pfq_cancellation_bits(
  a: &[f64],
  b: &[f64],
  z: f64,
) -> Option<f64> {
  let mut term = 1.0_f64;
  let mut sum = 1.0_f64;
  let mut max_log = 0.0_f64;
  let mut log_term = 0.0_f64;
  for n in 0..200_000 {
    let nf = n as f64;
    let mut ratio = z / (nf + 1.0);
    for &ai in a {
      ratio *= ai + nf;
    }
    for &bi in b {
      if bi + nf == 0.0 {
        return None;
      }
      ratio /= bi + nf;
    }
    if ratio == 0.0 {
      break;
    }
    // Track the terms in logs so huge ones do not overflow.
    log_term += ratio.abs().log2();
    max_log = max_log.max(log_term);
    term *= ratio;
    if term.is_finite() {
      sum += term;
    }
    if log_term < max_log - 80.0 && ratio.abs() < 1.0 {
      break;
    }
    if n == 199_999 {
      return None;
    }
  }
  // When the sum itself overflowed or vanished, the loss is unknown.
  if !sum.is_finite() || sum == 0.0 {
    return Some(max_log);
  }
  Some(max_log - sum.abs().log2())
}

/// `pFq(a; b; z)` for real machine arguments, rounded from a 64-bit value
/// summed past its cancellation; `None` when the series diverges or the
/// cancellation is too large to absorb.
pub(crate) fn pfq_f64(a: &[f64], b: &[f64], z: f64) -> Option<f64> {
  if a.iter().chain(b).any(|v| !v.is_finite()) || !z.is_finite() {
    return None;
  }
  if pfq_cancellation_bits(a, b, z)? > MAX_LOSS_BITS {
    return None;
  }
  let a: Vec<BigFloat> = a.iter().map(|&v| bigfloat_from_f64(v, 64)).collect();
  let b: Vec<BigFloat> = b.iter().map(|&v| bigfloat_from_f64(v, 64)).collect();
  let z = bigfloat_from_f64(z, 64);
  let v = pfq_bigfloat(&a, &b, &z, 64, RM)?;
  bigfloat_to_f64_approx(&v).filter(|v| v.is_finite())
}

/// Whether the double-precision series `pFq(a; b; z)` cancels enough to need
/// the extended-precision sum (more than ~10 of its 53 bits).
pub(crate) fn pfq_needs_extended(a: &[f64], b: &[f64], z: f64) -> bool {
  pfq_cancellation_bits(a, b, z).is_some_and(|bits| bits > 10.0)
}

/// A complex number as a pair of BigFloats.
#[derive(Clone)]
struct Cbf {
  re: BigFloat,
  im: BigFloat,
}

impl Cbf {
  fn from_f64(c: (f64, f64), w: usize) -> Self {
    Cbf {
      re: bigfloat_from_f64(c.0, w),
      im: bigfloat_from_f64(c.1, w),
    }
  }
  fn add(&self, o: &Cbf, w: usize) -> Cbf {
    Cbf {
      re: self.re.add(&o.re, w, RM),
      im: self.im.add(&o.im, w, RM),
    }
  }
  fn mul(&self, o: &Cbf, w: usize) -> Cbf {
    Cbf {
      re: self
        .re
        .mul(&o.re, w, RM)
        .sub(&self.im.mul(&o.im, w, RM), w, RM),
      im: self
        .re
        .mul(&o.im, w, RM)
        .add(&self.im.mul(&o.re, w, RM), w, RM),
    }
  }
  fn div(&self, o: &Cbf, w: usize) -> Cbf {
    let d = o.re.mul(&o.re, w, RM).add(&o.im.mul(&o.im, w, RM), w, RM);
    let num = self.mul(
      &Cbf {
        re: o.re.clone(),
        im: o.im.neg(),
      },
      w,
    );
    Cbf {
      re: num.re.div(&d, w, RM),
      im: num.im.div(&d, w, RM),
    }
  }
  /// The larger binary exponent of the two parts (≈ log2 |z|).
  fn exp2(&self) -> i64 {
    let e = |b: &BigFloat| {
      if b.is_zero() {
        i64::MIN / 4
      } else {
        i64::from(b.exponent().unwrap_or(i32::MIN / 4))
      }
    };
    e(&self.re).max(e(&self.im))
  }
  fn is_zero(&self) -> bool {
    self.re.is_zero() && self.im.is_zero()
  }
}

/// The series `pFq(a; b; z)` for complex parameters and argument at `w`
/// bits, with the bits its largest term exceeds the sum by; `None` for a
/// pole in `b` or a series that does not settle within the term budget.
fn pfq_series_complex(
  a: &[(f64, f64)],
  b: &[(f64, f64)],
  z: (f64, f64),
  w: usize,
) -> Option<(Cbf, i64)> {
  let a: Vec<Cbf> = a.iter().map(|&c| Cbf::from_f64(c, w)).collect();
  let b: Vec<Cbf> = b.iter().map(|&c| Cbf::from_f64(c, w)).collect();
  pfq_series_cbf(&a, &b, &Cbf::from_f64(z, w), w)
}

/// [`pfq_series_complex`] with the parameters and argument already at `w`
/// bits (so non-binary values like 2/3 keep their precision).
fn pfq_series_cbf(
  a: &[Cbf],
  b: &[Cbf],
  z: &Cbf,
  w: usize,
) -> Option<(Cbf, i64)> {
  let mut term = Cbf::from_f64((1.0, 0.0), w);
  let mut sum = term.clone();
  let mut max_exp = 1i64;
  let mut small_run = 0;
  let max_terms = 64 * w + 20_000;
  for k in 0..max_terms {
    let kc = Cbf::from_f64((k as f64, 0.0), w);
    let mut num = z.clone();
    for ai in a {
      num = num.mul(&ai.add(&kc, w), w);
    }
    let mut den = Cbf::from_f64(((k + 1) as f64, 0.0), w);
    for bi in b {
      let bk = bi.add(&kc, w);
      if bk.is_zero() {
        return None;
      }
      den = den.mul(&bk, w);
    }
    term = term.mul(&num, w).div(&den, w);
    if term.is_zero() {
      return Some((sum.clone(), max_exp - sum.exp2()));
    }
    sum = sum.add(&term, w);
    max_exp = max_exp.max(term.exp2());
    if term.exp2() < sum.exp2() - w as i64 - 2 {
      small_run += 1;
      if small_run >= 2 {
        return Some((sum.clone(), max_exp - sum.exp2()));
      }
    } else {
      small_run = 0;
    }
  }
  None
}

/// Cancellation of the complex double-precision series, as for
/// [`pfq_cancellation_bits`].
fn pfq_cancellation_bits_complex(
  a: &[(f64, f64)],
  b: &[(f64, f64)],
  z: (f64, f64),
) -> Option<f64> {
  let cmul = |x: (f64, f64), y: (f64, f64)| {
    (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0)
  };
  let cdiv = |x: (f64, f64), y: (f64, f64)| {
    let d = y.0 * y.0 + y.1 * y.1;
    ((x.0 * y.0 + x.1 * y.1) / d, (x.1 * y.0 - x.0 * y.1) / d)
  };
  let mut log_term = 0.0_f64;
  let mut max_log = 0.0_f64;
  let mut term = (1.0, 0.0);
  let mut sum = (1.0, 0.0);
  for n in 0..200_000 {
    let nf = n as f64;
    let mut ratio = cdiv(z, (nf + 1.0, 0.0));
    for &ai in a {
      ratio = cmul(ratio, (ai.0 + nf, ai.1));
    }
    for &bi in b {
      let bk = (bi.0 + nf, bi.1);
      if bk == (0.0, 0.0) {
        return None;
      }
      ratio = cdiv(ratio, bk);
    }
    let r = ratio.0.hypot(ratio.1);
    if r == 0.0 {
      break;
    }
    log_term += r.log2();
    max_log = max_log.max(log_term);
    term = cmul(term, ratio);
    if term.0.is_finite() && term.1.is_finite() {
      sum = (sum.0 + term.0, sum.1 + term.1);
    }
    if log_term < max_log - 80.0 && r < 1.0 {
      break;
    }
    if n == 199_999 {
      return None;
    }
  }
  let s = sum.0.hypot(sum.1);
  if !s.is_finite() || s == 0.0 {
    return Some(max_log);
  }
  Some(max_log - s.log2())
}

/// Complex `pFq(a; b; z)` at machine precision past the series'
/// cancellation; `None` when there is none worth correcting (more than ~10
/// bits), it is too large to absorb, or the series does not settle.
pub(crate) fn pfq_complex_f64_if_cancelling(
  a: &[(f64, f64)],
  b: &[(f64, f64)],
  z: (f64, f64),
) -> Option<(f64, f64)> {
  let loss = pfq_cancellation_bits_complex(a, b, z)?;
  if loss <= 10.0 || loss > MAX_LOSS_BITS {
    return None;
  }
  let mut guard = 32 + loss.ceil() as usize;
  loop {
    let (v, lost) = pfq_series_complex(a, b, z, 64 + guard)?;
    let lost = lost.max(0) as usize;
    if lost + 16 <= guard || guard > 2 * MAX_LOSS_BITS as usize {
      return Some((
        bigfloat_to_f64_approx(&v.re)?,
        bigfloat_to_f64_approx(&v.im)?,
      ));
    }
    guard = lost + 64;
  }
}

/// The asymptotic expansion `U(a, b, z) ~ z^-a Σ (a)_k (a-b+1)_k/k! (-z)^-k`
/// (DLMF 13.7.3) for real `z > 0`, summed to its smallest term; `None` when
/// that term is not below the machine precision of the sum.
fn hypergeometric_u_asymptotic(a: f64, b: f64, z: f64) -> Option<f64> {
  let mut term = 1.0_f64;
  let mut sum = 1.0_f64;
  for k in 0..500 {
    let kf = k as f64;
    let next = term * (a + kf) * (a - b + 1.0 + kf) / ((kf + 1.0) * -z);
    if next == 0.0 {
      return Some(sum * z.powf(-a));
    }
    if next.abs() >= term.abs() {
      return None;
    }
    term = next;
    sum += term;
    if term.abs() < 1e-17 * sum.abs() {
      return Some(sum * z.powf(-a));
    }
  }
  None
}

/// `U(a, b, z)` for real machine arguments with `z > 0`: the asymptotic
/// expansion where it reaches machine precision, otherwise
///   U = Γ(1-b)/Γ(a-b+1) M(a, b, z) + Γ(b-1)/Γ(a) z^(1-b) M(a-b+1, 2-b, z)
/// (DLMF 13.2.42) at extended precision, which absorbs both the series'
/// cancellation and the one between the two terms. At an integer `b` (a
/// removable singularity of that formula) it is the mean of the formula at
/// `b ± ε`, whose error is `O(ε²)`, with `ε` far below the working precision.
pub(crate) fn hypergeometric_u_f64(a: f64, b: f64, z: f64) -> Option<f64> {
  if z <= 0.0 || !a.is_finite() || !b.is_finite() || !z.is_finite() {
    return None;
  }
  if let Some(v) = hypergeometric_u_asymptotic(a, b, z) {
    return Some(v);
  }
  // Both series grow like e^z, so that is the loss to anticipate.
  if z * std::f64::consts::LOG2_E > MAX_LOSS_BITS {
    return None;
  }
  with_thread_consts(|cc| {
    let at = |bv: &BigFloat, w: usize, cc: &mut astro_float::Consts| {
      let one = BigFloat::from_i32(1, w);
      let two = BigFloat::from_i32(2, w);
      let av = bigfloat_from_f64(a, w);
      let zv = bigfloat_from_f64(z, w);
      let a1b = av.sub(bv, w, RM).add(&one, w, RM);
      let (m1, l1) = pfq_series(
        std::slice::from_ref(&av),
        std::slice::from_ref(bv),
        &zv,
        w,
        RM,
      )?;
      let (m2, l2) = pfq_series(
        std::slice::from_ref(&a1b),
        &[two.sub(bv, w, RM)],
        &zv,
        w,
        RM,
      )?;
      // Γ(1-b)/Γ(a-b+1) and Γ(b-1)/Γ(a), as products of reciprocals.
      let g1 = rgamma(&a1b, w, RM, cc).div(
        &rgamma(&one.sub(bv, w, RM), w, RM, cc),
        w,
        RM,
      );
      let g2 = rgamma(&av, w, RM, cc).div(
        &rgamma(&bv.sub(&one, w, RM), w, RM, cc),
        w,
        RM,
      );
      let zpow = one
        .sub(bv, w, RM)
        .mul(
          &crate::functions::math_ast::ln_above_integer(&zv, w, RM, cc),
          w,
          RM,
        )
        .exp(w, RM, cc);
      let t1 = g1.mul(&m1, w, RM);
      let t2 = g2.mul(&zpow, w, RM).mul(&m2, w, RM);
      let s = t1.add(&t2, w, RM);
      let e = |x: &BigFloat| {
        if x.is_zero() {
          i64::MIN / 4
        } else {
          i64::from(x.exponent().unwrap_or(0))
        }
      };
      let lost = (e(&t1).max(e(&t2)) - e(&s)).max(0) + l1.max(l2);
      Some((s, lost))
    };
    let is_int = b.fract() == 0.0;
    let v = with_guard(64, |w| {
      let bv = bigfloat_from_f64(b, w);
      if !is_int {
        return at(&bv, w, cc);
      }
      // ε = 2^-(w/2): the O(ε²) error stays below the working precision.
      let eps = BigFloat::from_i32(1, w).div(
        &BigFloat::from_i32(2, w).powi(w / 2, w, RM),
        w,
        RM,
      );
      let (up, l1) = at(&bv.add(&eps, w, RM), w, cc)?;
      let (down, l2) = at(&bv.sub(&eps, w, RM), w, cc)?;
      let mean = up.add(&down, w, RM).div(&BigFloat::from_i32(2, w), w, RM);
      // Next to Γ's pole the two terms of each evaluation grow like 1/ε
      // and cancel; `at` measures that loss itself.
      Some((mean, l1.max(l2)))
    })?;
    bigfloat_to_f64_approx(&v)
  })
  .filter(|v| v.is_finite())
}
