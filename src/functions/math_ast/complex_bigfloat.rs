//! Complex numbers as pairs of arbitrary-precision floats, with the
//! elementary functions on their principal branches.
//!
//! Every function works at `w` bits and returns NaN parts (see
//! [`Cbf::is_finite`]) at a pole or a singular point instead of panicking,
//! so callers decide what an undefined value means.

use crate::functions::math_ast::bigfloat_fast::FastTranscendental;
use astro_float::{BigFloat, Consts, RoundingMode};
use std::rc::Rc;

use crate::functions::math_ast::numerical::bigfloat_from_f64;

const RM: RoundingMode = RoundingMode::ToEven;

/// A complex number as a pair of BigFloats.
#[derive(Clone, Debug)]
pub(crate) struct Cbf {
  pub(crate) re: BigFloat,
  pub(crate) im: BigFloat,
}

impl Cbf {
  pub(crate) fn new(re: BigFloat, im: BigFloat) -> Self {
    Cbf { re, im }
  }
  pub(crate) fn real(re: BigFloat, w: usize) -> Self {
    Cbf {
      re,
      im: BigFloat::from_word(0, w),
    }
  }
  pub(crate) fn from_f64(c: (f64, f64), w: usize) -> Self {
    Cbf {
      re: bigfloat_from_f64(c.0, w),
      im: bigfloat_from_f64(c.1, w),
    }
  }
  fn nan() -> Self {
    Cbf {
      re: BigFloat::nan(None),
      im: BigFloat::nan(None),
    }
  }
  pub(crate) fn add(&self, o: &Cbf, w: usize) -> Cbf {
    Cbf {
      re: self.re.add(&o.re, w, RM),
      im: self.im.add(&o.im, w, RM),
    }
  }
  pub(crate) fn sub(&self, o: &Cbf, w: usize) -> Cbf {
    Cbf {
      re: self.re.sub(&o.re, w, RM),
      im: self.im.sub(&o.im, w, RM),
    }
  }
  pub(crate) fn mul(&self, o: &Cbf, w: usize) -> Cbf {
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
  /// The quotient, NaN for a zero divisor.
  pub(crate) fn div(&self, o: &Cbf, w: usize) -> Cbf {
    if o.is_zero() {
      return Cbf::nan();
    }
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
  /// `i z`.
  fn mul_i(&self) -> Cbf {
    Cbf {
      re: self.im.neg(),
      im: self.re.clone(),
    }
  }
  /// The larger binary exponent of the two parts (≈ log2 |z|).
  pub(crate) fn exp2(&self) -> i64 {
    let e = |b: &BigFloat| {
      if b.is_zero() {
        i64::MIN / 4
      } else {
        i64::from(b.exponent().unwrap_or(i32::MIN / 4))
      }
    };
    e(&self.re).max(e(&self.im))
  }
  pub(crate) fn is_zero(&self) -> bool {
    self.re.is_zero() && self.im.is_zero()
  }
  pub(crate) fn is_finite(&self) -> bool {
    !(self.re.is_nan()
      || self.im.is_nan()
      || self.re.is_inf()
      || self.im.is_inf())
  }
  /// `max(|re|, |im|)`, within a factor √2 of `|z|`.
  pub(crate) fn magnitude(&self) -> BigFloat {
    let (a, b) = (self.re.abs(), self.im.abs());
    if a > b { a } else { b }
  }
  /// `z` raised to a machine integer, by repeated squaring (no branch cut).
  pub(crate) fn powi(&self, n: i64, w: usize) -> Cbf {
    let mut result = Cbf::from_f64((1.0, 0.0), w);
    let mut base = self.clone();
    let mut k = n.unsigned_abs();
    while k > 0 {
      if k & 1 == 1 {
        result = result.mul(&base, w);
      }
      k >>= 1;
      if k > 0 {
        base = base.mul(&base, w);
      }
    }
    if n < 0 {
      Cbf::from_f64((1.0, 0.0), w).div(&result, w)
    } else {
      result
    }
  }
  /// `e^z`.
  pub(crate) fn exp(&self, w: usize, cc: &mut Consts) -> Cbf {
    let r = self.re.exp_fast(w, RM, cc);
    Cbf {
      re: r.mul(&self.im.cos(w, RM, cc), w, RM),
      im: r.mul(&self.im.sin(w, RM, cc), w, RM),
    }
  }
  /// The principal logarithm, `Log[|z|] + I Arg[z]`; NaN at 0.
  pub(crate) fn ln(&self, w: usize, cc: &mut Consts) -> Cbf {
    if self.is_zero() {
      return Cbf::nan();
    }
    let n2 =
      self
        .re
        .mul(&self.re, w, RM)
        .add(&self.im.mul(&self.im, w, RM), w, RM);
    let half = BigFloat::from_f64(0.5, w);
    Cbf {
      re: n2.ln_fast(w, RM, cc).mul(&half, w, RM),
      im: atan2(&self.im, &self.re, w, cc),
    }
  }
  /// The principal power `e^(s Log[z])`; NaN for a zero base with an
  /// exponent that is not positive.
  ///
  /// A real power of a real number is formed from its modulus and phase,
  /// so a phase that is a multiple of `Pi/2` gives exact zero parts:
  /// `Sqrt[-3]` is purely imaginary, as Wolfram makes it, rather than a
  /// rounding error off the imaginary axis (which would put a value like
  /// `x/Sqrt[1 - x^2]` on the wrong side of a branch cut).
  pub(crate) fn pow(&self, s: &Cbf, w: usize, cc: &mut Consts) -> Cbf {
    if self.im.is_zero() && s.im.is_zero() {
      return self.real_pow(&s.re, w, cc);
    }
    if self.is_zero() {
      return Cbf::nan();
    }
    s.mul(&self.ln(w, cc), w).exp(w, cc)
  }

  fn real_pow(&self, s: &BigFloat, w: usize, cc: &mut Consts) -> Cbf {
    let zero = || BigFloat::from_word(0, w);
    if self.re.is_zero() {
      return if s.is_positive() {
        Cbf::real(zero(), w)
      } else {
        Cbf::nan()
      };
    }
    // `2 s` when it is a machine integer: a power of the square root, and a
    // phase that is a multiple of `Pi/2`.
    let twice = s.mul(&BigFloat::from_word(2, w), w, RM);
    let half_steps = if twice.is_int() {
      crate::functions::math_ast::bigfloat_to_f64_approx(&twice)
        .filter(|q| q.abs() < 2f64.powi(52))
        .map(|q| q as i64)
    } else {
      None
    };
    let modulus = self.re.abs();
    // astro-float's own `pow` (and `sqrt` past an exact root) round
    // correctly by retrying at higher precision, which never ends when the
    // power is exact (`Sqrt[x^2]` at a real `x`), so neither is used here.
    let r = match half_steps {
      Some(q) => {
        let root =
          modulus
            .ln_fast(w, RM, cc)
            .mul(&BigFloat::from_f64(0.5, w), w, RM);
        Cbf::real(root.exp_fast(w, RM, cc), w).powi(q, w).re
      }
      None => modulus.ln_fast(w, RM, cc).mul(s, w, RM).exp_fast(w, RM, cc),
    };
    if self.re.is_positive() {
      return Cbf::real(r, w);
    }
    // e^(I Pi s): exact at quarter turns.
    if let Some(q) = half_steps {
      let (c, sn) = match q.rem_euclid(4) {
        0 => (1, 0),
        1 => (0, 1),
        2 => (-1, 0),
        _ => (0, -1),
      };
      let part = |k: i32| match k {
        0 => zero(),
        1 => r.clone(),
        _ => r.neg(),
      };
      return Cbf::new(part(c), part(sn));
    }
    let angle = s.mul(&cc.pi(w, RM), w, RM);
    Cbf::new(
      r.mul(&angle.cos(w, RM, cc), w, RM),
      r.mul(&angle.sin(w, RM, cc), w, RM),
    )
  }
  pub(crate) fn sqrt(&self, w: usize, cc: &mut Consts) -> Cbf {
    if self.is_zero() {
      return self.clone();
    }
    self.pow(&Cbf::from_f64((0.5, 0.0), w), w, cc)
  }
  pub(crate) fn sin(&self, w: usize, cc: &mut Consts) -> Cbf {
    Cbf {
      re: self.re.sin(w, RM, cc).mul(&self.im.cosh(w, RM, cc), w, RM),
      im: self.re.cos(w, RM, cc).mul(&self.im.sinh(w, RM, cc), w, RM),
    }
  }
  pub(crate) fn cos(&self, w: usize, cc: &mut Consts) -> Cbf {
    Cbf {
      re: self.re.cos(w, RM, cc).mul(&self.im.cosh(w, RM, cc), w, RM),
      im: self
        .re
        .sin(w, RM, cc)
        .mul(&self.im.sinh(w, RM, cc), w, RM)
        .neg(),
    }
  }
  /// `sinh z = -i sin(i z)`.
  pub(crate) fn sinh(&self, w: usize, cc: &mut Consts) -> Cbf {
    let s = self.mul_i().sin(w, cc);
    Cbf {
      re: s.im,
      im: s.re.neg(),
    }
  }
  /// `cosh z = cos(i z)`.
  pub(crate) fn cosh(&self, w: usize, cc: &mut Consts) -> Cbf {
    self.mul_i().cos(w, cc)
  }
  fn one(w: usize) -> Cbf {
    Cbf::from_f64((1.0, 0.0), w)
  }
  /// `ArcSin[z] = -I Log[I z + Sqrt[1 - z^2]]`.
  pub(crate) fn asin(&self, w: usize, cc: &mut Consts) -> Cbf {
    let root = Cbf::one(w).sub(&self.mul(self, w), w).sqrt(w, cc);
    let l = self.mul_i().add(&root, w).ln(w, cc);
    Cbf {
      re: l.im,
      im: l.re.neg(),
    }
  }
  /// `ArcCos[z] = Pi/2 - ArcSin[z]`.
  pub(crate) fn acos(&self, w: usize, cc: &mut Consts) -> Cbf {
    let half_pi = cc.pi(w, RM).div(&BigFloat::from_word(2, w), w, RM);
    Cbf::real(half_pi, w).sub(&self.asin(w, cc), w)
  }
  /// `ArcTan[z] = I/2 (Log[1 - I z] - Log[1 + I z])`.
  pub(crate) fn atan(&self, w: usize, cc: &mut Consts) -> Cbf {
    let iz = self.mul_i();
    let one = Cbf::one(w);
    let d = one.sub(&iz, w).ln(w, cc).sub(&one.add(&iz, w).ln(w, cc), w);
    let half = BigFloat::from_f64(0.5, w);
    // I/2 (a + b I) = -b/2 + a/2 I
    Cbf {
      re: d.im.mul(&half, w, RM).neg(),
      im: d.re.mul(&half, w, RM),
    }
  }
  /// `ArcSinh[z] = Log[z + Sqrt[z^2 + 1]]`.
  pub(crate) fn asinh(&self, w: usize, cc: &mut Consts) -> Cbf {
    let root = self.mul(self, w).add(&Cbf::one(w), w).sqrt(w, cc);
    self.add(&root, w).ln(w, cc)
  }
  /// `ArcCosh[z] = Log[z + Sqrt[z + 1] Sqrt[z - 1]]`.
  pub(crate) fn acosh(&self, w: usize, cc: &mut Consts) -> Cbf {
    let one = Cbf::one(w);
    let root = self
      .add(&one, w)
      .sqrt(w, cc)
      .mul(&self.sub(&one, w).sqrt(w, cc), w);
    self.add(&root, w).ln(w, cc)
  }
  /// `ArcTanh[z] = (Log[1 + z] - Log[1 - z])/2`.
  pub(crate) fn atanh(&self, w: usize, cc: &mut Consts) -> Cbf {
    let one = Cbf::one(w);
    let d = one
      .add(self, w)
      .ln(w, cc)
      .sub(&one.sub(self, w).ln(w, cc), w);
    let half = BigFloat::from_f64(0.5, w);
    Cbf {
      re: d.re.mul(&half, w, RM),
      im: d.im.mul(&half, w, RM),
    }
  }
}

/// The angle of the point `(x, y)` in `(-Pi, Pi]`. A zero `y` of either
/// sign counts as the upper side, so the negative real axis has angle `Pi`
/// as `Arg` gives it (astro-float keeps the sign of a zero, and `1 - z^2`
/// at a real `z` can produce `-0`).
fn atan2(y: &BigFloat, x: &BigFloat, w: usize, cc: &mut Consts) -> BigFloat {
  let pi = cc.pi(w, RM);
  if y.is_zero() {
    return if x.is_negative() {
      pi
    } else {
      BigFloat::from_word(0, w)
    };
  }
  if x.is_zero() {
    let half_pi = pi.div(&BigFloat::from_word(2, w), w, RM);
    return if y.is_negative() {
      half_pi.neg()
    } else {
      half_pi
    };
  }
  let base = y.div(x, w, RM).atan(w, RM, cc);
  if x.is_positive() {
    base
  } else if y.is_negative() {
    base.sub(&pi, w, RM)
  } else {
    base.add(&pi, w, RM)
  }
}

impl Cbf {
  /// `Gamma[z]` to about `w` bits, by Spouge's approximation
  /// `Gamma[z + 1] = (z + a)^(z + 1/2) e^-(z + a)
  ///   (c0 + Sum[c_k / (z + k), {k, a - 1}])`
  /// with `a ≈ 0.4 w` (relative error below `(2 Pi)^-a`), and the
  /// reflection `Gamma[z] Gamma[1 - z] = Pi / Sin[Pi z]` left of `1/2`.
  /// NaN at a pole.
  pub(crate) fn gamma(&self, w: usize, cc: &mut Consts) -> Cbf {
    let half = BigFloat::from_f64(0.5, w);
    if self.re < half {
      // Gamma[z] = Pi / (Sin[Pi z] Gamma[1 - z]).
      let pi = cc.pi(w + 64, RM);
      let one = Cbf::from_f64((1.0, 0.0), w);
      let s = Cbf::real(pi.clone(), w).mul(self, w + 64).sin(w + 64, cc);
      if s.is_zero() {
        return Cbf::nan();
      }
      let g = one.sub(self, w + 64).gamma(w, cc);
      return Cbf::real(pi, w).div(&s.mul(&g, w + 64), w);
    }
    // The coefficients alternate and grow to about e^a: work with that
    // many extra bits.
    let a = (w as f64 * 0.42).ceil() as i64 + 4;
    let wp = w + (a as f64 * std::f64::consts::LOG2_E * 1.5) as usize + 64;
    let z = self.sub(&Cbf::from_f64((1.0, 0.0), wp), wp);
    let af = BigFloat::from_i64(a, wp);
    let coefficients = spouge_coefficients(a, wp, cc);
    let mut sum = Cbf::real(coefficients[0].clone(), wp);
    for (k, c) in coefficients.iter().enumerate().skip(1) {
      // c / (z + k) for a real c.
      let re = z.re.add(&BigFloat::from_i64(k as i64, wp), wp, RM);
      let norm = re.mul(&re, wp, RM).add(&z.im.mul(&z.im, wp, RM), wp, RM);
      let scale = c.div(&norm, wp, RM);
      sum = Cbf::new(
        sum.re.add(&re.mul(&scale, wp, RM), wp, RM),
        sum.im.sub(&z.im.mul(&scale, wp, RM), wp, RM),
      );
    }
    let za = z.add(&Cbf::real(af, wp), wp);
    let exponent = z.add(&Cbf::from_f64((0.5, 0.0), wp), wp);
    // (z + a)^(z + 1/2) e^-(z + a)
    let prefactor = exponent.mul(&za.ln(wp, cc), wp).sub(&za, wp).exp(wp, cc);
    prefactor.mul(&sum, w)
  }
}

thread_local! {
  /// The coefficients of Spouge's approximation by `(a, wp)`: they do not
  /// depend on the argument and cost far more than the rest of `gamma`.
  static SPOUGE: std::cell::RefCell<Vec<(i64, usize, Rc<[BigFloat]>)>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

/// How many precisions [`SPOUGE`] keeps.
const SPOUGE_ENTRIES: usize = 12;

/// `c0 = Sqrt[2 Pi]` and
/// `c_k = (-1)^(k-1) / (k-1)! (a - k)^(k - 1/2) e^(a - k)` for `0 < k < a`.
fn spouge_coefficients(a: i64, wp: usize, cc: &mut Consts) -> Rc<[BigFloat]> {
  let cached = SPOUGE.with(|cache| {
    let cache = cache.borrow();
    let hit = cache.iter().find(|(ka, kw, _)| (*ka, *kw) == (a, wp));
    hit.map(|(_, _, c)| Rc::clone(c))
  });
  if let Some(c) = cached {
    return c;
  }
  let two_pi = cc.pi(wp, RM).mul(&BigFloat::from_i32(2, wp), wp, RM);
  let mut coefficients = vec![two_pi.sqrt(wp, RM)];
  let af = BigFloat::from_i64(a, wp);
  let mut factorial = BigFloat::from_i32(1, wp);
  for k in 1..a {
    if k > 1 {
      factorial = factorial.mul(&BigFloat::from_i64(k - 1, wp), wp, RM);
    }
    let base = af.sub(&BigFloat::from_i64(k, wp), wp, RM);
    let power = base
      .ln_fast(wp, RM, cc)
      .mul(&BigFloat::from_f64(k as f64 - 0.5, wp), wp, RM)
      .add(&base, wp, RM)
      .exp_fast(wp, RM, cc);
    let c = power.div(&factorial, wp, RM);
    coefficients.push(if k % 2 == 0 { c.neg() } else { c });
  }
  let coefficients: Rc<[BigFloat]> = coefficients.into();
  SPOUGE.with(|cache| {
    let mut cache = cache.borrow_mut();
    if cache.len() == SPOUGE_ENTRIES {
      cache.remove(0);
    }
    cache.push((a, wp, Rc::clone(&coefficients)));
  });
  coefficients
}
