//! Special functions of complex parameters and argument at any precision:
//! `Hypergeometric2F1`, `LegendreP`, `LegendreQ` and the Bessel and Hankel
//! functions.
//!
//! Every value carries a bound on its absolute error ([`Approx`]), so the
//! cancellation in a series or a connection formula is measured rather than
//! guessed, and [`converge`] raises the working precision until the bits
//! asked for are correct. The machine values are rounded from the same cores
//! at 64 bits, see [`special_function_value`].

use astro_float::{BigFloat, Consts, RoundingMode};

use super::complex_bigfloat::Cbf;
use super::integrals::arbitrary_precision_of;
use super::numerical::{MACHINE_OVERFLOW_PRECISION, set_precision_exact};
use crate::functions::math_ast::{
  bigfloat_to_f64_approx, contains_inexact_real, has_inexact_imag_term,
  machine_complex_result, n_eval_arbitrary, try_extract_complex_float,
};
use crate::helpers::call;
use crate::syntax::Expr;

const RM: RoundingMode = RoundingMode::ToEven;

/// The exponent standing for "exactly zero" ([`Cbf::exp2`] of 0).
const ZERO_EXP: i64 = i64::MIN / 4;

/// The most working precision a value is worth.
const MAX_BITS: usize = 40_000;

/// The most terms a series is summed to.
const MAX_TERMS: usize = 200_000;

/// The largest ratio the defining series is summed at.
const SERIES_RADIUS: f64 = 0.8;

/// A complex value with the binary exponent of a bound on its error.
#[derive(Clone, Debug)]
struct Approx {
  v: Cbf,
  err: i64,
}

impl Approx {
  /// A value whose relative error is about `2^(slack - w)`.
  fn rounded(v: Cbf, w: usize, slack: i64) -> Self {
    let err = if v.is_zero() {
      ZERO_EXP
    } else {
      v.exp2() - w as i64 + slack
    };
    Approx { v, err }
  }
  fn add(&self, o: &Approx, w: usize) -> Approx {
    let v = self.v.add(&o.v, w);
    let rounding = v.exp2() - w as i64;
    Approx {
      err: self.err.max(o.err).max(rounding) + 1,
      v,
    }
  }
  fn neg(&self) -> Approx {
    Approx {
      v: negated(&self.v),
      err: self.err,
    }
  }
  fn sub(&self, o: &Approx, w: usize) -> Approx {
    self.add(&o.neg(), w)
  }
  fn mul(&self, o: &Approx, w: usize) -> Approx {
    let v = self.v.mul(&o.v, w);
    let (a, b) = (self.v.exp2(), o.v.exp2());
    let err = (self.err.max(ZERO_EXP) + b)
      .max(o.err.max(ZERO_EXP) + a)
      .max(self.err + o.err)
      .max(a + b - w as i64);
    Approx {
      v,
      err: err.max(ZERO_EXP) + 2,
    }
  }
  /// The quotient by a value known to full precision.
  fn div(&self, o: &Approx, w: usize) -> Approx {
    let inverse = one(w).div(&o.v, w);
    let relative = (o.err - o.v.exp2()).max(-(w as i64)) + 3;
    let err = inverse.exp2() + relative;
    self.mul(&Approx { v: inverse, err }, w)
  }
}

fn one(w: usize) -> Cbf {
  Cbf::from_f64((1.0, 0.0), w)
}

fn int(n: i64, w: usize) -> Cbf {
  Cbf::real(BigFloat::from_i64(n, w), w)
}

fn negated(z: &Cbf) -> Cbf {
  Cbf::new(z.re.neg(), z.im.neg())
}

fn halved(z: &Cbf, w: usize) -> Cbf {
  let half = BigFloat::from_f64(0.5, w);
  Cbf::new(z.re.mul(&half, w, RM), z.im.mul(&half, w, RM))
}

/// `|z|` as a machine number (infinite past its range).
fn size(z: &Cbf) -> f64 {
  let part = |b: &BigFloat| bigfloat_to_f64_approx(b).unwrap_or(f64::INFINITY);
  part(&z.re).hypot(part(&z.im))
}

/// `z` as an integer when it is exactly one.
fn exact_integer(z: &Cbf) -> Option<i64> {
  if !z.im.is_zero() || !(z.re.is_zero() || z.re.is_int()) {
    return None;
  }
  bigfloat_to_f64_approx(&z.re)
    .filter(|v| v.abs() < 1.0e9)
    .map(|v| v as i64)
}

/// `-n` when `z` is the nonpositive integer `n`.
fn pole_index(z: &Cbf) -> Option<i64> {
  exact_integer(z).filter(|n| *n <= 0).map(|n| -n)
}

/// `2^-k`.
fn power_of_half(k: usize, w: usize) -> Cbf {
  Cbf::real(BigFloat::from_f64(0.5, w).powi(k, w, RM), w)
}

/// `Sin[Pi z]`, relatively accurate next to its zeros at the integers.
fn sin_pi(z: &Cbf, w: usize, cc: &mut Consts) -> Approx {
  let nearest = z.re.add(&BigFloat::from_f64(0.5, w), w, RM).floor();
  let rest = Cbf::new(z.re.sub(&nearest, w, RM), z.im.clone());
  let pi = Cbf::real(cc.pi(w, RM), w);
  let s = rest.mul(&pi, w).sin(w, cc);
  let odd = !nearest
    .mul(&BigFloat::from_f64(0.5, w), w, RM)
    .fract()
    .is_zero();
  Approx::rounded(if odd { negated(&s) } else { s }, w, 4)
}

/// `Cos[Pi z] = Sin[Pi (z + 1/2)]`.
fn cos_pi(z: &Cbf, w: usize, cc: &mut Consts) -> Approx {
  sin_pi(&z.add(&Cbf::from_f64((0.5, 0.0), w), w), w, cc)
}

/// `1/Gamma[z]`, which is entire: 0 at the poles of `Gamma`.
fn reciprocal_gamma(z: &Cbf, w: usize, cc: &mut Consts) -> Approx {
  if pole_index(z).is_some() {
    return Approx::rounded(Cbf::from_f64((0.0, 0.0), w), w, 0);
  }
  if z.re < BigFloat::from_f64(0.5, w) {
    // 1/Gamma[z] = Sin[Pi z] Gamma[1 - z]/Pi.
    let g = Approx::rounded(one(w).sub(z, w).gamma(w, cc), w, 4);
    let pi = Approx::rounded(Cbf::real(cc.pi(w, RM), w), w, 1);
    return sin_pi(z, w, cc).mul(&g, w).div(&pi, w);
  }
  Approx::rounded(one(w).div(&z.gamma(w, cc), w), w, 6)
}

/// `e^z`, whose relative error is the absolute error of `z`.
fn exp(z: &Approx, w: usize, cc: &mut Consts) -> Approx {
  let slack = (z.err + w as i64).max(z.v.exp2()).max(0) + 3;
  Approx::rounded(z.v.exp(w, cc), w, slack)
}

/// The principal power `base^s`.
fn power(base: &Cbf, s: &Cbf, w: usize, cc: &mut Consts) -> Approx {
  if s.is_zero() {
    return Approx::rounded(one(w), w, 0);
  }
  let exponent = Approx::rounded(base.ln(w, cc).mul(s, w), w, 4);
  exp(&exponent, w, cc)
}

/// Runs `eval` with a growing guard until `bits` bits of its value are
/// correct. A part of the value below the error bound is zero.
fn converge(
  bits: usize,
  mut eval: impl FnMut(usize) -> Option<Approx>,
) -> Option<Cbf> {
  // Working precisions are whole words, so that the cached coefficients of
  // Gamma are found again.
  let mut w = (bits + 64).next_multiple_of(64);
  loop {
    let r = eval(w)?;
    if !r.v.is_finite() {
      return None;
    }
    let correct = r.v.exp2() - r.err;
    let settled = correct >= bits as i64 + 8;
    if settled || r.err <= ZERO_EXP / 2 || w >= MAX_BITS {
      let zero = || BigFloat::from_word(0, bits);
      let clean = |b: &BigFloat| {
        if b.is_zero() || i64::from(b.exponent().unwrap_or(0)) <= r.err {
          zero()
        } else {
          b.add(&zero(), bits, RM)
        }
      };
      return Some(Cbf::new(clean(&r.v.re), clean(&r.v.im)));
    }
    // A value that cancelled to nothing says only that all `w` bits are
    // gone, so the precision at most about doubles.
    let missing = bits as i64 + 8 - correct.max(-(w as i64));
    w = (w + missing as usize + 64)
      .next_multiple_of(64)
      .min(MAX_BITS);
  }
}

/// The value at 0 of a function regular there whose formula is 0/0 at 0:
/// the mean of `eval` at `±e` for `e = 2^-(w/2 + 16)`, off by a term of
/// order `e^2`. The formula loses about `w/2` bits so close to 0, and as many
/// again where a connection formula inside it is 0/0 at the same point,
/// hence the doubled precision.
fn removable(
  w: usize,
  mut eval: impl FnMut(&Cbf, usize) -> Option<Approx>,
) -> Option<Approx> {
  let doubled = 2 * w + 64;
  let shift = power_of_half(w / 2 + 16, doubled);
  let above = eval(&shift, doubled)?;
  let below = eval(&negated(&shift), doubled)?;
  let sum = above.add(&below, doubled);
  Some(Approx {
    v: halved(&sum.v, doubled),
    err: sum.err.max(sum.v.exp2() - w as i64),
  })
}

// ─── Hypergeometric2F1 ────────────────────────────────────────────────

/// `2F1[a, b, c, z]/Gamma[c]` by its series
/// `Σ (a)_k (b)_k/(Gamma[c + k] k!) z^k`, for `|z| < 1` or a terminating
/// one. At a nonpositive integer `c = -n` the first `n + 1` terms vanish.
fn regularized_2f1_series(
  a: &Cbf,
  b: &Cbf,
  c: &Cbf,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let product = |k: i64| {
    let k = int(k, w);
    a.add(&k, w).mul(&b.add(&k, w), w).mul(z, w)
  };
  let (first, start) = match pole_index(c) {
    None => (reciprocal_gamma(c, w, cc), 0),
    Some(n) => {
      if n as usize > MAX_TERMS {
        return None;
      }
      let mut term = one(w);
      for k in 0..=n {
        term = term.mul(&product(k), w).div(&int(k + 1, w), w);
      }
      (Approx::rounded(term, w, 8), n + 1)
    }
  };
  let largest_parameter = size(a).max(size(b)).max(size(c));
  let mut term = first.v.clone();
  let mut sum = term.clone();
  let mut peak = term.exp2();
  let mut previous = peak;
  let mut k = start;
  while !term.is_zero() {
    if (k - start) as usize > MAX_TERMS {
      return None;
    }
    let den = c.add(&int(k, w), w).mul(&int(k + 1, w), w);
    term = term.mul(&product(k), w).div(&den, w);
    sum = sum.add(&term, w);
    k += 1;
    peak = peak.max(term.exp2());
    // Past the parameters the ratio of the terms falls toward |z|.
    let falling = term.exp2() <= previous;
    previous = term.exp2();
    if falling && k as f64 > largest_parameter && previous < peak - w as i64 - 8
    {
      break;
    }
  }
  let relative = (first.err - first.v.exp2()).max(-(w as i64));
  let growth = i64::from((k as u64 + 1).ilog2()) + 3;
  Some(Approx {
    v: sum,
    err: if peak <= ZERO_EXP {
      ZERO_EXP
    } else {
      peak + relative + growth
    },
  })
}

/// `2F1[a, b, c, z]/Gamma[c]`, an entire function of the parameters, on the
/// principal branch (real `z > 1` counts as below the cut).
///
/// The series is summed at whichever of `z`, `z/(z - 1)`, `1 - z`, `1/z`,
/// `1/(1 - z)` and `1 - 1/z` is small (DLMF 15.8). None is near
/// `e^(±I Pi/3)`, where a Taylor step leads there instead.
fn regularized_2f1(
  a: &Cbf,
  b: &Cbf,
  c: &Cbf,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let terminates = pole_index(a).is_some() || pole_index(b).is_some();
  let size_z = size(z);
  if terminates || size_z <= SERIES_RADIUS {
    return regularized_2f1_series(a, b, c, z, w, cc);
  }
  let rest = one(w).sub(z, w);
  if rest.is_zero() {
    // Gauss: Gamma[c - a - b]/(Gamma[c - a] Gamma[c - b]).
    let s = c.sub(a, w).sub(b, w);
    if !s.re.is_positive() || s.re.is_zero() {
      return None;
    }
    let numerator = Approx::rounded(s.gamma(w, cc), w, 4);
    return Some(
      numerator
        .mul(&reciprocal_gamma(&c.sub(a, w), w, cc), w)
        .mul(&reciprocal_gamma(&c.sub(b, w), w, cc), w),
    );
  }
  let size_rest = size(&rest);
  // For real z > 1 the argument z/(z - 1) is on the cut as well, reached
  // from the other side; 1 - z and 1/z cover that half-line alone.
  let on_cut = z.im.is_zero() && rest.re.is_negative();
  let through_pfaff = |ratio: f64| if on_cut { f64::INFINITY } else { ratio };
  let candidates = [
    through_pfaff(size_z / size_rest),
    size_rest,
    1.0 / size_z,
    through_pfaff(1.0 / size_rest),
    through_pfaff(size_rest / size_z),
  ];
  let mut best = 0;
  for (i, ratio) in candidates.iter().enumerate() {
    if *ratio < candidates[best] {
      best = i;
    }
  }
  if candidates[0] <= SERIES_RADIUS {
    best = 0;
  }
  if candidates[best] > SERIES_RADIUS {
    return regularized_2f1_taylor(a, b, c, z, w, cc);
  }
  match best {
    1 => regularized_2f1_at_one(a, b, c, &rest, w, cc),
    2 => regularized_2f1_at_infinity(a, b, c, z, w, cc),
    // (1 - z)^-a 2F1[a, c - b, c, z/(z - 1)], whose argument is itself
    // small, near 1 or large.
    _ => {
      let moved = z.div(&negated(&rest), w);
      let partner = c.sub(b, w);
      let inner = match best {
        0 => regularized_2f1_series(a, &partner, c, &moved, w, cc),
        3 => {
          let inner_rest = one(w).div(&rest, w);
          regularized_2f1_at_one(a, &partner, c, &inner_rest, w, cc)
        }
        _ => regularized_2f1_at_infinity(a, &partner, c, &moved, w, cc),
      }?;
      Some(power(&rest, &negated(a), w, cc).mul(&inner, w))
    }
  }
}

/// [`regularized_2f1`] at `z = 1 - rest` from the series in `rest`
/// (DLMF 15.8.4).
fn regularized_2f1_at_one(
  a: &Cbf,
  b: &Cbf,
  c: &Cbf,
  rest: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let s = c.sub(a, w).sub(b, w);
  if exact_integer(&s).is_some() {
    return removable(w, |shift, w| {
      regularized_2f1_at_one(&a.add(shift, w), b, c, rest, w, cc)
    });
  }
  let (ca, cb) = (c.sub(a, w), c.sub(b, w));
  let regular = regularized_2f1_series(a, b, &one(w).sub(&s, w), rest, w, cc)?
    .mul(&reciprocal_gamma(&ca, w, cc), w)
    .mul(&reciprocal_gamma(&cb, w, cc), w);
  let singular =
    regularized_2f1_series(&ca, &cb, &one(w).add(&s, w), rest, w, cc)?
      .mul(&power(rest, &s, w, cc), w)
      .mul(&reciprocal_gamma(a, w, cc), w)
      .mul(&reciprocal_gamma(b, w, cc), w);
  Some(
    regular
      .sub(&singular, w)
      .mul(&Approx::rounded(Cbf::real(cc.pi(w, RM), w), w, 1), w)
      .div(&sin_pi(&s, w, cc), w),
  )
}

/// [`regularized_2f1`] from the series in `1/z` (DLMF 15.8.2).
fn regularized_2f1_at_infinity(
  a: &Cbf,
  b: &Cbf,
  c: &Cbf,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let d = b.sub(a, w);
  if exact_integer(&d).is_some() {
    return removable(w, |shift, w| {
      regularized_2f1_at_infinity(&a.add(shift, w), b, c, z, w, cc)
    });
  }
  let inverse = one(w).div(z, w);
  let mut branch = |p: &Cbf, q: &Cbf, index: Cbf| -> Option<Approx> {
    let shifted = p.sub(c, w).add(&one(w), w);
    Some(
      regularized_2f1_series(p, &shifted, &index, &inverse, w, cc)?
        .mul(&power(&negated(z), &negated(p), w, cc), w)
        .mul(&reciprocal_gamma(q, w, cc), w)
        .mul(&reciprocal_gamma(&c.sub(p, w), w, cc), w),
    )
  };
  let first = branch(a, b, one(w).sub(&d, w))?;
  let second = branch(b, a, one(w).add(&d, w))?;
  Some(
    first
      .sub(&second, w)
      .mul(&Approx::rounded(Cbf::real(cc.pi(w, RM), w), w, 1), w)
      .div(&sin_pi(&d, w, cc), w),
  )
}

/// [`regularized_2f1`] for `z` near `e^(±I Pi/3)`: a Taylor step from the
/// point on the same ray where the series still converges fast. The
/// difference to a second evaluation at a higher precision bounds the
/// error, which the two starting values pass on.
fn regularized_2f1_taylor(
  a: &Cbf,
  b: &Cbf,
  c: &Cbf,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let coarse = taylor_step(a, b, c, z, w, cc)?;
  let fine_bits = w + 128;
  let fine = taylor_step(a, b, c, z, fine_bits, cc)?;
  let difference = fine.sub(&coarse, fine_bits).exp2();
  Some(Approx {
    err: difference.max(fine.exp2() - w as i64) + 8,
    v: fine,
  })
}

fn taylor_step(
  a: &Cbf,
  b: &Cbf,
  c: &Cbf,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Cbf> {
  let start = z.mul(&Cbf::from_f64((0.7 / size(z), 0.0), w), w);
  let step = z.sub(&start, w);
  let up = |p: &Cbf| p.add(&one(w), w);
  let ab = a.mul(b, w);
  let value = regularized_2f1_series(a, b, c, &start, w, cc)?.v;
  let slope = regularized_2f1_series(&up(a), &up(b), &up(c), &start, w, cc)?
    .v
    .mul(&ab, w);
  // z (1 - z) y'' + (c - (a + b + 1) z) y' - a b y = 0 about `start`.
  let p0 = start.mul(&one(w).sub(&start, w), w);
  let p1 = one(w).sub(&start.add(&start, w), w);
  let q1 = negated(&up(&a.add(b, w)));
  let q0 = c.add(&q1.mul(&start, w), w);
  let (mut previous, mut current) = (value.clone(), slope.mul(&step, w));
  let mut sum = value.add(&current, w);
  let mut peak = value.exp2().max(current.exp2());
  let step_squared = step.mul(&step, w);
  let largest_parameter = size(a).max(size(b)).max(size(c));
  for n in 0..MAX_TERMS as i64 {
    // The terms t_n = y_n step^n.
    let k1 = p1
      .mul(&int(n, w), w)
      .add(&q0, w)
      .mul(&int(n + 1, w), w)
      .mul(&step, w);
    let k0 = q1
      .sub(&int(n - 1, w), w)
      .mul(&int(n, w), w)
      .sub(&ab, w)
      .mul(&step_squared, w);
    let numerator = k1.mul(&current, w).add(&k0.mul(&previous, w), w);
    let denominator = negated(&p0.mul(&int((n + 1) * (n + 2), w), w));
    let next = numerator.div(&denominator, w);
    previous = std::mem::replace(&mut current, next);
    sum = sum.add(&current, w);
    peak = peak.max(current.exp2());
    if n as f64 > 4.0 * largest_parameter
      && current.exp2().max(previous.exp2()) < peak - w as i64 - 8
    {
      return Some(sum);
    }
  }
  None
}

/// `Hypergeometric2F1[a, b, c, z]`, divided by `Gamma[c]` if `regularized`.
fn hypergeometric_2f1_cbf(
  regularized: bool,
  a: &Cbf,
  b: &Cbf,
  c: &Cbf,
  z: &Cbf,
  bits: usize,
  cc: &mut Consts,
) -> Option<Cbf> {
  if !regularized && pole_index(c).is_some() {
    return None;
  }
  converge(bits, |w| {
    let value = regularized_2f1(a, b, c, z, w, cc)?;
    if regularized {
      return Some(value);
    }
    let gamma = reciprocal_gamma(c, w, cc);
    Some(value.div(&gamma, w))
  })
}

// ─── LegendreP and LegendreQ ──────────────────────────────────────────

/// The branch-cut conventions of `LegendreP[nu, mu, a, z]`: the prefactor
/// is `((1 + z)/(1 - z))^(mu/2)` for the types 1 and 2 and
/// `((z + 1)/(z - 1))^(mu/2)` for type 3.
fn legendre_prefactor(
  mu: &Cbf,
  kind: i64,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Approx {
  if mu.is_zero() {
    return Approx::rounded(one(w), w, 0);
  }
  let above = one(w).add(z, w);
  let below = one(w).sub(z, w);
  let below = if kind == 3 { negated(&below) } else { below };
  // The two powers cancel next to z = -1, never in the logarithm's phase.
  let half = halved(mu, w);
  power(&above, &half, w, cc).mul(&power(&below, &negated(&half), w, cc), w)
}

/// `LegendreP[nu, mu, kind, z]` as
/// `prefactor 2F1[-nu, nu + 1, 1 - mu, (1 - z)/2]/Gamma[1 - mu]`; the
/// regularized `2F1` is finite at positive integer orders too.
fn legendre_p(
  nu: &Cbf,
  mu: &Cbf,
  kind: i64,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let unit = one(w);
  let value = regularized_2f1(
    &negated(nu),
    &nu.add(&unit, w),
    &unit.sub(mu, w),
    &halved(&unit.sub(z, w), w),
    w,
    cc,
  )?;
  Some(value.mul(&legendre_prefactor(mu, kind, z, w, cc), w))
}

/// `LegendreQ[nu, mu, kind, z]` from
/// `Pi/(2 Sin[mu Pi]) (Cos[mu Pi] P[nu, mu, z] -
///   Gamma[nu + mu + 1]/Gamma[nu - mu + 1] P[nu, -mu, z])`,
/// for type 3 with `E^(I mu Pi)` in front and without the cosine
/// (DLMF 14.9.2, 14.3.10). The formula is 0/0 at integer orders. Without an
/// order, a degree that is no integer has
/// `Pi/(2 Sin[nu Pi]) (Cos[nu Pi] P[nu, z] - P[nu, -z])` instead.
fn legendre_q(
  nu: &Cbf,
  mu: &Cbf,
  kind: i64,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let half_pi = halved(&Cbf::real(cc.pi(w, RM), w), w);
  let half_pi = Approx::rounded(half_pi, w, 1);
  if mu.is_zero() && kind != 3 && exact_integer(nu).is_none() {
    let zero = Cbf::from_f64((0.0, 0.0), w);
    let here = legendre_p(nu, &zero, kind, z, w, cc)?;
    let there = legendre_p(nu, &zero, kind, &negated(z), w, cc)?;
    return Some(
      here
        .mul(&cos_pi(nu, w, cc), w)
        .sub(&there, w)
        .mul(&half_pi, w)
        .div(&sin_pi(nu, w, cc), w),
    );
  }
  if exact_integer(mu).is_some() {
    return removable(w, |shift, w| {
      legendre_q(nu, &mu.add(shift, w), kind, z, w, cc)
    });
  }
  let next = nu.add(&one(w), w);
  let top = reciprocal_gamma(&next.add(mu, w), w, cc);
  if top.v.is_zero() {
    return None;
  }
  let ratio = reciprocal_gamma(&next.sub(mu, w), w, cc).div(&top, w);
  let direct = legendre_p(nu, mu, kind, z, w, cc)?;
  let reflected = legendre_p(nu, &negated(mu), kind, z, w, cc)?.mul(&ratio, w);
  let combined = if kind == 3 {
    let phase = cos_pi(mu, w, cc).add(
      &sin_pi(mu, w, cc)
        .mul(&Approx::rounded(Cbf::from_f64((0.0, 1.0), w), w, 0), w),
      w,
    );
    direct.sub(&reflected, w).mul(&phase, w)
  } else {
    direct.mul(&cos_pi(mu, w, cc), w).sub(&reflected, w)
  };
  Some(combined.mul(&half_pi, w).div(&sin_pi(mu, w, cc), w))
}

/// `LegendreP` (`second` false) or `LegendreQ` with the arguments
/// `[nu, z]`, `[nu, mu, z]` or `[nu, mu, kind, z]`.
fn legendre_cbf(
  second: bool,
  args: &[Cbf],
  bits: usize,
  cc: &mut Consts,
) -> Option<Cbf> {
  let zero = Cbf::from_f64((0.0, 0.0), bits);
  let (nu, mu, kind, z) = match args {
    [nu, z] => (nu, &zero, 1, z),
    [nu, mu, z] => (nu, mu, 1, z),
    [nu, mu, kind, z] => (nu, mu, exact_integer(kind)?, z),
    _ => return None,
  };
  let at = |v: i64| exact_integer(z) == Some(v);
  if !(1..=3).contains(&kind) || at(1) || at(-1) {
    return None;
  }
  let function = if second { legendre_q } else { legendre_p };
  converge(bits, |w| function(nu, mu, kind, z, w, cc))
}

// ─── Bessel functions ─────────────────────────────────────────────────

/// `J` (`alternating`) or `I` of order `nu` by the power series
/// `(z/2)^nu Σ (∓z^2/4)^k/(k! Gamma[nu + k + 1])`. At a negative integer
/// order `-n` the first `n` terms vanish.
fn bessel_series(
  alternating: bool,
  nu: &Cbf,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let half = halved(z, w);
  let square = half.mul(&half, w);
  let step = if alternating {
    negated(&square)
  } else {
    square
  };
  let next = nu.add(&one(w), w);
  let scale = match exact_integer(nu) {
    Some(n) => Approx::rounded(
      half.powi(n, w),
      w,
      i64::from((n.unsigned_abs() + 1).ilog2()) + 4,
    ),
    None => power(&half, nu, w, cc),
  };
  let (first, start) = match pole_index(&next) {
    None => (reciprocal_gamma(&next, w, cc), 0),
    Some(n) => {
      let start = n + 1;
      if start as usize > MAX_TERMS {
        return None;
      }
      let mut term = one(w);
      for k in 1..=start {
        term = term.mul(&step, w).div(&int(k, w), w);
      }
      (Approx::rounded(term, w, 12), start)
    }
  };
  let mut term = first.v.clone();
  let mut sum = term.clone();
  let mut peak = term.exp2();
  let mut k = start;
  // Past this index the terms fall.
  let settled = size(z) + size(nu);
  while !term.is_zero() {
    k += 1;
    if (k - start) as usize > MAX_TERMS {
      return None;
    }
    let den = nu.add(&int(k, w), w).mul(&int(k, w), w);
    term = term.mul(&step, w).div(&den, w);
    sum = sum.add(&term, w);
    peak = peak.max(term.exp2());
    if k as f64 > settled && term.exp2() < peak - w as i64 - 8 {
      break;
    }
  }
  let relative = (first.err - first.v.exp2()).max(-(w as i64));
  let growth = i64::from((k as u64 + 1).ilog2()) + 3;
  let sum = Approx {
    v: sum,
    err: (peak + relative + growth).max(ZERO_EXP),
  };
  Some(sum.mul(&scale, w))
}

/// `Σ a_k(nu) t^k` with `a_k = a_(k-1) (4 nu^2 - (2k - 1)^2)/(8k)`, the sum
/// in Hankel's expansions (DLMF 10.17.1); `None` when its terms start to
/// grow before they are negligible.
fn hankel_sum(nu: &Cbf, t: &Cbf, w: usize) -> Option<Approx> {
  let four_square = nu.mul(nu, w).mul(&int(4, w), w);
  let mut term = one(w);
  let mut sum = term.clone();
  let mut peak = term.exp2();
  let order = size(nu);
  for k in 1..MAX_TERMS as i64 {
    let odd = int((2 * k - 1) * (2 * k - 1), w);
    let next = term
      .mul(&four_square.sub(&odd, w), w)
      .mul(t, w)
      .div(&int(8 * k, w), w);
    if next.exp2() > term.exp2() && k as f64 > order {
      return None;
    }
    term = next;
    sum = sum.add(&term, w);
    peak = peak.max(term.exp2());
    if term.exp2() < peak - w as i64 - 8 {
      return Some(Approx {
        v: sum,
        err: peak - w as i64 + 12,
      });
    }
  }
  None
}

/// `J`, `Y`, `I`, `K`, or the Hankel functions `1` and `2`, from Hankel's
/// expansions for large `z` with `Re z >= 0` (DLMF 10.17.5, 10.40.1–5).
fn bessel_asymptotic(
  kind: char,
  nu: &Cbf,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let i = Approx::rounded(Cbf::from_f64((0.0, 1.0), w), w, 0);
  let pi = Cbf::real(cc.pi(w, RM), w);
  let inverse = one(w).div(z, w);
  // 1/Sqrt[2 Pi z]
  let scale = power(
    &pi.mul(z, w).mul(&int(2, w), w),
    &Cbf::from_f64((-0.5, 0.0), w),
    w,
    cc,
  );
  let exact = |v: Cbf| Approx::rounded(v, w, 1);
  match kind {
    'J' | 'Y' => {
      let first = bessel_asymptotic('1', nu, z, w, cc)?;
      let second = bessel_asymptotic('2', nu, z, w, cc)?;
      let half = exact(Cbf::from_f64((0.5, 0.0), w));
      Some(if kind == 'J' {
        first.add(&second, w).mul(&half, w)
      } else {
        second.sub(&first, w).mul(&half, w).mul(&i, w)
      })
    }
    '1' | '2' => {
      let turn = if kind == '1' { i.clone() } else { i.neg() };
      // z - nu Pi/2 - Pi/4
      let shift = nu.add(&Cbf::from_f64((0.5, 0.0), w), w).mul(&pi, w);
      let angle = exact(z.clone()).sub(&exact(halved(&shift, w)), w);
      let sum = hankel_sum(nu, &turn.v.mul(&inverse, w), w)?;
      Some(
        exp(&angle.mul(&turn, w), w, cc)
          .mul(&sum, w)
          .mul(&scale, w)
          .mul(&exact(int(2, w)), w),
      )
    }
    _ => {
      let falling = exp(&exact(negated(z)), w, cc)
        .mul(&hankel_sum(nu, &inverse, w)?, w)
        .mul(&scale, w);
      if kind == 'K' {
        return Some(falling.mul(&exact(pi), w));
      }
      let rising = exp(&exact(z.clone()), w, cc)
        .mul(&hankel_sum(nu, &negated(&inverse), w)?, w)
        .mul(&scale, w);
      let above = !z.im.is_negative();
      let phase = half_turns(nu, above, w, cc).mul(&i, w);
      let falling = falling.mul(&phase, w);
      Some(if above {
        rising.add(&falling, w)
      } else {
        rising.sub(&falling, w)
      })
    }
  }
}

/// `E^(I Pi nu)`, or `E^(-I Pi nu)` when not `positive`.
fn half_turns(nu: &Cbf, positive: bool, w: usize, cc: &mut Consts) -> Approx {
  let i = Cbf::from_f64((0.0, if positive { 1.0 } else { -1.0 }), w);
  let sine = sin_pi(nu, w, cc).mul(&Approx::rounded(i, w, 0), w);
  cos_pi(nu, w, cc).add(&sine, w)
}

/// `J`, `Y`, `I`, `K`, or the Hankel functions `1` and `2`, of any complex
/// order at `z != 0`.
fn bessel(
  kind: char,
  nu: &Cbf,
  z: &Cbf,
  w: usize,
  cc: &mut Consts,
) -> Option<Approx> {
  let i = Approx::rounded(Cbf::from_f64((0.0, 1.0), w), w, 0);
  let distance = size(z);
  // The terms of Hankel's expansions fall to about e^(-2 |z|).
  if distance > 0.4 * w as f64 && distance > 0.5 * size(nu).powi(2) {
    if !z.re.is_negative() || z.re.is_zero() {
      if let Some(value) = bessel_asymptotic(kind, nu, z, w, cc) {
        return Some(value);
      }
    } else if matches!(kind, '1' | '2') {
      let j = bessel('J', nu, z, w, cc)?;
      let y = bessel('Y', nu, z, w, cc)?.mul(&i, w);
      return Some(if kind == '1' {
        j.add(&y, w)
      } else {
        j.sub(&y, w)
      });
    } else {
      // z = E^(±I Pi) (-z), with the upper sign on the negative axis
      // (DLMF 10.11.1–2, 10.34.1–2).
      let above = z.im.is_zero() || !z.im.is_negative();
      let opposite = negated(z);
      let same_kind = bessel_asymptotic(kind, nu, &opposite, w, cc);
      if let Some(value) = same_kind {
        let turned = matches!(kind, 'J' | 'I');
        let value = value.mul(&half_turns(nu, above == turned, w, cc), w);
        if turned {
          return Some(value);
        }
        let (partner, factor) = if kind == 'Y' {
          let two = Approx::rounded(int(2, w), w, 0);
          ('J', cos_pi(nu, w, cc).mul(&two, w))
        } else {
          let pi = Cbf::real(cc.pi(w, RM), w);
          ('I', Approx::rounded(negated(&pi), w, 1))
        };
        let extra = bessel_asymptotic(partner, nu, &opposite, w, cc)?
          .mul(&factor, w)
          .mul(&i, w);
        return Some(if above {
          value.add(&extra, w)
        } else {
          value.sub(&extra, w)
        });
      }
    }
  }
  // The power series adds terms near e^|z|.
  if distance > 0.5 * MAX_BITS as f64 {
    return None;
  }
  match kind {
    'J' | 'I' => bessel_series(kind == 'J', nu, z, w, cc),
    _ if exact_integer(nu).is_some() => {
      removable(w, |shift, w| bessel(kind, &nu.add(shift, w), z, w, cc))
    }
    'K' => {
      // Pi/2 (I[-nu, z] - I[nu, z])/Sin[nu Pi]
      let half_pi = halved(&Cbf::real(cc.pi(w, RM), w), w);
      let minus = bessel_series(false, &negated(nu), z, w, cc)?;
      let plus = bessel_series(false, nu, z, w, cc)?;
      Some(
        minus
          .sub(&plus, w)
          .mul(&Approx::rounded(half_pi, w, 1), w)
          .div(&sin_pi(nu, w, cc), w),
      )
    }
    'Y' => {
      // (J[nu, z] Cos[nu Pi] - J[-nu, z])/Sin[nu Pi]
      let minus = bessel_series(true, &negated(nu), z, w, cc)?;
      let plus = bessel_series(true, nu, z, w, cc)?;
      Some(
        plus
          .mul(&cos_pi(nu, w, cc), w)
          .sub(&minus, w)
          .div(&sin_pi(nu, w, cc), w),
      )
    }
    _ => {
      // (J[-nu, z] - E^(-I nu Pi) J[nu, z])/(I Sin[nu Pi]) and its mirror
      // image, which cancel less than J ± I Y.
      let first = kind == '1';
      let minus = bessel_series(true, &negated(nu), z, w, cc)?;
      let plus = bessel_series(true, nu, z, w, cc)?
        .mul(&half_turns(nu, !first, w, cc), w);
      let quotient = minus.sub(&plus, w).div(&sin_pi(nu, w, cc), w).mul(&i, w);
      Some(if first { quotient.neg() } else { quotient })
    }
  }
}

/// The Bessel function `name[nu, z]`, or `Sqrt[Pi/(2 z)]` times the one of
/// order `nu + 1/2` for the spherical ones.
fn bessel_cbf(
  name: &str,
  nu: &Cbf,
  z: &Cbf,
  bits: usize,
  cc: &mut Consts,
) -> Option<Cbf> {
  if z.is_zero() {
    return None;
  }
  let (spherical, cylindrical) = match name.strip_prefix("Spherical") {
    Some(rest) => (true, rest),
    None => (false, name),
  };
  let kind = match cylindrical {
    "BesselJ" => 'J',
    "BesselY" => 'Y',
    "BesselI" => 'I',
    "BesselK" => 'K',
    "HankelH1" => '1',
    "HankelH2" => '2',
    _ => return None,
  };
  converge(bits, |w| {
    if !spherical {
      return bessel(kind, nu, z, w, cc);
    }
    let half = Cbf::from_f64((0.5, 0.0), w);
    let ratio = halved(&Cbf::real(cc.pi(w, RM), w), w).div(z, w);
    let scale = power(&ratio, &half, w, cc);
    Some(bessel(kind, &nu.add(&half, w), z, w, cc)?.mul(&scale, w))
  })
}

// ─── Entry points ─────────────────────────────────────────────────────

/// Whether `name` is one of the functions of [`bessel_cbf`].
pub(crate) fn is_bessel_name(name: &str) -> bool {
  matches!(
    name,
    "BesselJ"
      | "BesselY"
      | "BesselI"
      | "BesselK"
      | "HankelH1"
      | "HankelH2"
      | "SphericalBesselJ"
      | "SphericalBesselY"
      | "SphericalHankelH1"
      | "SphericalHankelH2"
  )
}

/// The value of `name[args…]` to `bits` bits; `None` at a singular point or
/// for a function that is not one of these.
pub(crate) fn special_function_cbf(
  name: &str,
  args: &[Cbf],
  bits: usize,
  cc: &mut Consts,
) -> Option<Cbf> {
  let value = match (name, args) {
    ("Hypergeometric2F1", [a, b, c, z]) => {
      hypergeometric_2f1_cbf(false, a, b, c, z, bits, cc)
    }
    ("Hypergeometric2F1Regularized", [a, b, c, z]) => {
      hypergeometric_2f1_cbf(true, a, b, c, z, bits, cc)
    }
    ("LegendreP", _) => legendre_cbf(false, args, bits, cc),
    ("LegendreQ", _) => legendre_cbf(true, args, bits, cc),
    (name, [nu, z]) if is_bessel_name(name) => {
      bessel_cbf(name, nu, z, bits, cc)
    }
    ("ExpIntegralE", [nu, z]) => {
      super::integrals::exp_integral_e_complex(nu, z, bits, cc)
    }
    ("Gamma", [a, z]) => {
      super::integrals::upper_incomplete_gamma_complex(a, z, bits, cc)
    }
    _ => None,
  }?;
  value.is_finite().then_some(value)
}

/// [`special_function_cbf`] for machine numbers, as machine numbers; `None`
/// also for a value past the machine range.
pub(crate) fn special_function_f64(
  name: &str,
  args: &[(f64, f64)],
) -> Option<(f64, f64)> {
  if args.iter().any(|a| !a.0.is_finite() || !a.1.is_finite()) {
    return None;
  }
  machine_value(name, args)?
}

/// The value at finite machine arguments, `Some(None)` when it overflows.
fn machine_value(
  name: &str,
  args: &[(f64, f64)],
) -> Option<Option<(f64, f64)>> {
  let quick = match (name, args) {
    ("Hypergeometric2F1", &[a, b, c, z]) => {
      super::hypergeometric::hypergeometric_2f1_machine(a, b, c, z)
    }
    ("LegendreP", &[nu, z]) => legendre_p_machine(nu, z),
    ("LegendreQ", &[nu, z]) => legendre_q_machine(nu, z),
    _ => None,
  };
  if let Some(value) = quick {
    return Some(Some(value));
  }
  let args: Vec<Cbf> = args.iter().map(|&a| Cbf::from_f64(a, 64)).collect();
  let value = crate::functions::math_ast::with_thread_consts(|cc| {
    special_function_cbf(name, &args, 64, cc)
  })?;
  let part = |b: &BigFloat| bigfloat_to_f64_approx(b).filter(|v| v.is_finite());
  Some(part(&value.re).zip(part(&value.im)))
}

/// `LegendreP[nu, z]` in double precision where that is accurate.
fn legendre_p_machine(nu: (f64, f64), z: (f64, f64)) -> Option<(f64, f64)> {
  super::hypergeometric::hypergeometric_2f1_machine(
    (-nu.0, -nu.1),
    (nu.0 + 1.0, nu.1),
    (1.0, 0.0),
    (0.5 - 0.5 * z.0, -0.5 * z.1),
  )
}

/// `LegendreQ[nu, x]` in double precision for a real degree well away from
/// the integers and `-1 < x < 1`, unless the two terms cancel.
fn legendre_q_machine(nu: (f64, f64), z: (f64, f64)) -> Option<(f64, f64)> {
  if nu.1 != 0.0 || z.1 != 0.0 || z.0.abs() >= 1.0 {
    return None;
  }
  // The angle modulo a full turn keeps its accuracy at large degrees.
  let (sin, cos) = (std::f64::consts::PI * (nu.0 % 2.0)).sin_cos();
  if sin.abs() < 0.1 {
    return None;
  }
  let here = legendre_p_machine(nu, z)?.0 * cos;
  let there = legendre_p_machine(nu, (-z.0, 0.0))?.0;
  let difference = here - there;
  if difference.abs() < 0.125 * here.abs().max(there.abs()) {
    return None;
  }
  Some((std::f64::consts::FRAC_PI_2 * difference / sin, 0.0))
}

/// `name[args…]` when an argument is inexact and all are numbers: a machine
/// value if a machine number is among them, otherwise one at the lowest
/// precision of the arguments. A machine value past the machine range comes
/// back as a big number, as in wolframscript. `None` leaves the call to the
/// caller (exact or symbolic arguments, singular points).
pub(crate) fn inexact_special_value(name: &str, args: &[Expr]) -> Option<Expr> {
  if !args.iter().any(contains_inexact_real) {
    return None;
  }
  let arguments: Vec<&Expr> = args.iter().collect();
  if let Some(precision) = arbitrary_precision_of(&arguments) {
    return value_from_exact(name, args, precision);
  }
  let parts: Vec<(f64, f64)> = args
    .iter()
    .map(try_extract_complex_float)
    .collect::<Option<_>>()?;
  if parts.iter().any(|a| !a.0.is_finite() || !a.1.is_finite()) {
    return None;
  }
  let Some((re, im)) = machine_value(name, &parts)? else {
    return value_from_exact(name, args, MACHINE_OVERFLOW_PRECISION);
  };
  let real = args
    .iter()
    .zip(&parts)
    .all(|(a, p)| p.1 == 0.0 && !has_inexact_imag_term(a));
  Some(if im == 0.0 && real {
    Expr::Real(re)
  } else {
    machine_complex_result(re, im)
  })
}

/// The value of `name` at the exact numbers the inexact `args` stand for.
pub(crate) fn value_from_exact(
  name: &str,
  args: &[Expr],
  precision: f64,
) -> Option<Expr> {
  let exact = call(name, args.iter().map(set_precision_exact).collect());
  let value = n_eval_arbitrary(&exact, precision).ok()?;
  // An imaginary part too small to show at that precision (the `-I Pi` of
  // `ExpIntegralE[1, -1000.]`) is dropped.
  if let Expr::FunctionCall { name, args } = &value
    && name == "Plus"
    && args.len() == 2
    && matches!(&args[0], Expr::BigFloat(..))
    && let Expr::FunctionCall { name, args: im } = &args[1]
    && name == "Times"
    && im
      .iter()
      .any(|f| matches!(f, Expr::BigFloat(_, precision) if *precision < 1.0))
  {
    return Some(args[0].clone());
  }
  (!matches!(&value, Expr::FunctionCall { name: n, .. } if n == name))
    .then_some(value)
}
