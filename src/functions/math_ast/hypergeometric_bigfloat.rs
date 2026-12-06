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

/// `(c1, c2, √3)` of the Airy Maclaurin series at `w` bits, cached per
/// precision: the two Gamma values dominate the cost of a single evaluation,
/// and plots call it for thousands of points at the same few precisions.
fn airy_constants(
  w: usize,
  cc: &mut astro_float::Consts,
) -> (BigFloat, BigFloat, BigFloat) {
  thread_local! {
    static CACHE: std::cell::RefCell<
      std::collections::HashMap<usize, (BigFloat, BigFloat, BigFloat)>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());
  }
  if let Some(v) = CACHE.with(|c| c.borrow().get(&w).cloned()) {
    return v;
  }
  let one = BigFloat::from_i32(1, w);
  let three = BigFloat::from_i32(3, w);
  let third = one.div(&three, w, RM);
  let two_thirds = third.add(&third, w, RM);
  let ln3 = crate::functions::math_ast::ln_above_integer(&three, w, RM, cc);
  let cbrt3 = ln3.mul(&third, w, RM).exp(w, RM, cc);
  let gamma = |v: &BigFloat, cc: &mut astro_float::Consts| {
    crate::functions::math_ast::gamma_bigfloat(v, w, RM, cc)
  };
  let c1 = one.div(
    &cbrt3.mul(&cbrt3, w, RM).mul(&gamma(&two_thirds, cc), w, RM),
    w,
    RM,
  );
  let c2 = one.div(&cbrt3.mul(&gamma(&third, cc), w, RM), w, RM);
  let v = (c1, c2, three.sqrt(w, RM));
  CACHE.with(|c| c.borrow_mut().insert(w, v.clone()));
  v
}

/// A double-double number `hi + lo` with `|lo| <= ulp(hi)/2` (about 106
/// bits), built from error-free transformations.
#[derive(Clone, Copy)]
struct Dd(f64, f64);

impl Dd {
  fn quick_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    Dd(s, b - (s - a))
  }
  fn add(self, y: Dd) -> Dd {
    let s = self.0 + y.0;
    let bb = s - self.0;
    let e = (self.0 - (s - bb)) + (y.0 - bb) + self.1 + y.1;
    Dd::quick_two_sum(s, e)
  }
  fn neg(self) -> Dd {
    Dd(-self.0, -self.1)
  }
  fn mul(self, y: Dd) -> Dd {
    let p = self.0 * y.0;
    let e = self.0.mul_add(y.0, -p) + (self.0 * y.1 + self.1 * y.0);
    Dd::quick_two_sum(p, e)
  }
  /// Division by an `f64` that is exact (a small integer here).
  fn div_f64(self, d: f64) -> Dd {
    let q = self.0 / d;
    let p = q * d;
    let e = q.mul_add(d, -p);
    Dd::quick_two_sum(q, ((self.0 - p) - e + self.1) / d)
  }
}

/// The Airy Maclaurin series of [`airy_complex_f64`] summed in
/// double-double arithmetic. Alongside the value it accumulates the same
/// sums over the absolute values of every product's parts, which bound the
/// rounding error of each component; the result is accepted when that bound
/// leaves well over 53 correct bits in both the real and the imaginary part,
/// so rounding it to a double gives the correctly rounded value of the
/// extended-precision path. Plots evaluate tens of thousands of points, most
/// of which pass, at a fraction of the BigFloat cost.
fn airy_complex_f64_direct(bi: bool, z: (f64, f64)) -> Option<(f64, f64)> {
  type C = (Dd, Dd);
  // 1/(3^(2/3) Γ(2/3)), 1/(3^(1/3) Γ(1/3)) and √3 as double-doubles.
  const C1: Dd = Dd(0.3550280538878172, 2.05233632436212e-17);
  const C2: Dd = Dd(0.2588194037928068, -2.522243111610832e-17);
  const SQRT3: Dd = Dd(1.7320508075688772, 1.0035084221806903e-16);
  let mul = |a: C, b: C| -> C {
    (
      a.0.mul(b.0).add(a.1.mul(b.1).neg()),
      a.0.mul(b.1).add(a.1.mul(b.0)),
    )
  };
  let add = |a: C, b: C| -> C { (a.0.add(b.0), a.1.add(b.1)) };
  let div = |a: C, d: f64| -> C { (a.0.div_f64(d), a.1.div_f64(d)) };
  // Absolute-value evaluation of the same products.
  let amul = |m: (f64, f64), a: (f64, f64)| {
    (m.0 * a.0 + m.1 * a.1, m.0 * a.1 + m.1 * a.0)
  };
  let zc: C = (Dd(z.0, 0.0), Dd(z.1, 0.0));
  let az = (z.0.abs(), z.1.abs());
  let z3 = mul(mul(zc, zc), zc);
  let az3 = amul(amul(az, az), az);
  let one: C = (Dd(1.0, 0.0), Dd(0.0, 0.0));
  let (mut f, mut g) = (one, zc);
  let (mut f_term, mut g_term) = (one, zc);
  let (mut mf_term, mut mg_term) = ((1.0, 0.0), az);
  let (mut mf, mut mg) = (mf_term, mg_term);
  let tiny = 2f64.powi(-110);
  let mut converged = false;
  for k in 1..300 {
    let k3 = (3 * k) as f64;
    let (df, dg) = ((k3 - 1.0) * k3, k3 * (k3 + 1.0));
    f_term = div(mul(f_term, z3), df);
    g_term = div(mul(g_term, z3), dg);
    f = add(f, f_term);
    g = add(g, g_term);
    let mft = amul(mf_term, az3);
    let mgt = amul(mg_term, az3);
    mf_term = (mft.0 / df, mft.1 / df);
    mg_term = (mgt.0 / dg, mgt.1 / dg);
    mf = (mf.0 + mf_term.0, mf.1 + mf_term.1);
    mg = (mg.0 + mg_term.0, mg.1 + mg_term.1);
    if mf_term.0 + mf_term.1 <= tiny * (mf.0 + mf.1)
      && mg_term.0 + mg_term.1 <= tiny * (mg.0 + mg.1)
    {
      converged = true;
      break;
    }
  }
  if !converged {
    return None;
  }
  let t1 = (f.0.mul(C1), f.1.mul(C1));
  let t2 = (g.0.mul(C2), g.1.mul(C2));
  let v = if bi {
    let s = add(t1, t2);
    (s.0.mul(SQRT3), s.1.mul(SQRT3))
  } else {
    add(t1, (t2.0.neg(), t2.1.neg()))
  };
  let bound = (C1.0 * mf.0 + C2.0 * mg.0, C1.0 * mf.1 + C2.0 * mg.1);
  // The double-double error is a small multiple of 2^-104 times the bound;
  // allowing 2^36 of cancellation still leaves more than 60 correct bits.
  let limit = 2f64.powi(36);
  if !(bound.0 <= limit * v.0.0.abs() && bound.1 <= limit * v.1.0.abs()) {
    return None;
  }
  Some((v.0.0, v.1.0))
}

/// Complex `AiryAi` (`bi = false`) or `AiryBi` (`bi = true`) at machine
/// precision from the Maclaurin series (DLMF 9.4.1–9.4.2)
///   Ai = c1 F − c2 z G,  Bi = √3 (c1 F + c2 z G),
///   F = 0F1(; 2/3; z³/9),  G = 0F1(; 4/3; z³/9),
///   c1 = 1/(3^(2/3) Γ(2/3)),  c2 = 1/(3^(1/3) Γ(1/3)),
/// at extended precision: the two terms grow like `e^ζ`, `ζ = (2/3) z^(3/2)`,
/// while Ai decays like `e^−ζ` off the negative axis, so up to `2ζ` bits
/// cancel. `None` when that is too many.
pub(crate) fn airy_complex_f64(bi: bool, z: (f64, f64)) -> Option<(f64, f64)> {
  let abs_z = z.0.hypot(z.1);
  let zeta = (2.0 / 3.0) * abs_z.powf(1.5);
  let expected = 2.0 * zeta * std::f64::consts::LOG2_E;
  if !abs_z.is_finite() || expected > MAX_LOSS_BITS {
    return None;
  }
  if let Some(v) = airy_complex_f64_direct(bi, z) {
    return Some(v);
  }
  with_thread_consts(|cc| {
    // Rounded up so that the cached constants are reused across points.
    let mut guard = (32 + expected.ceil() as usize).next_multiple_of(64);
    loop {
      let w = 64 + guard;
      let one = BigFloat::from_i32(1, w);
      let three = BigFloat::from_i32(3, w);
      let third = one.div(&three, w, RM);
      let two_thirds = third.add(&third, w, RM);
      let real = |v: BigFloat| Cbf {
        re: v,
        im: BigFloat::from_i32(0, w),
      };
      let zc = Cbf::from_f64(z, w);
      let z3_9 = zc
        .mul(&zc, w)
        .mul(&zc, w)
        .div(&real(BigFloat::from_i32(9, w)), w);
      let (f, lf) = pfq_series_cbf(&[], &[real(two_thirds.clone())], &z3_9, w)?;
      let (g, lg) =
        pfq_series_cbf(&[], &[real(one.add(&third, w, RM))], &z3_9, w)?;
      let (c1, c2, sqrt3) = airy_constants(w, cc);
      let t1 = f.mul(&real(c1), w);
      let t2 = zc.mul(&g, w).mul(&real(c2), w);
      let combined = if bi {
        t1.add(&t2, w).mul(&real(sqrt3), w)
      } else {
        t1.add(
          &Cbf {
            re: t2.re.neg(),
            im: t2.im.neg(),
          },
          w,
        )
      };
      let lost =
        (t1.exp2().max(t2.exp2()) - combined.exp2()).max(0) + lf.max(lg);
      let lost = lost.max(0) as usize;
      if lost + 16 <= guard || guard > 2 * MAX_LOSS_BITS as usize {
        return Some((
          bigfloat_to_f64_approx(&combined.re)?,
          bigfloat_to_f64_approx(&combined.im)?,
        ));
      }
      guard = (lost + 64).next_multiple_of(64);
    }
  })
}
