//! Arbitrary-precision evaluation of the Lambert W function (`ProductLog`).

use crate::functions::math_ast::bigfloat_fast::FastTranscendental;
use astro_float::{BigFloat, Consts, RoundingMode};

use crate::functions::math_ast::bigfloat_to_f64_approx;

type Complex = (BigFloat, BigFloat);

/// Newton steps allowed before giving up; the convergence is quadratic, so
/// a good start needs about a dozen even at thousands of digits.
const MAX_STEPS: usize = 200;

fn exponent(b: &BigFloat) -> i64 {
  if b.is_zero() {
    i64::MIN / 4
  } else {
    b.exponent().map_or(i64::MIN / 4, i64::from)
  }
}

fn size(z: &Complex) -> i64 {
  exponent(&z.0).max(exponent(&z.1))
}

fn mul(a: &Complex, b: &Complex, bits: usize, rm: RoundingMode) -> Complex {
  (
    a.0
      .mul(&b.0, bits, rm)
      .sub(&a.1.mul(&b.1, bits, rm), bits, rm),
    a.0
      .mul(&b.1, bits, rm)
      .add(&a.1.mul(&b.0, bits, rm), bits, rm),
  )
}

fn div(a: &Complex, b: &Complex, bits: usize, rm: RoundingMode) -> Complex {
  let norm = b
    .0
    .mul(&b.0, bits, rm)
    .add(&b.1.mul(&b.1, bits, rm), bits, rm);
  let product = mul(a, &(b.0.clone(), b.1.neg()), bits, rm);
  (
    product.0.div(&norm, bits, rm),
    product.1.div(&norm, bits, rm),
  )
}

/// Principal square root in machine arithmetic.
fn sqrt_f64((re, im): (f64, f64)) -> (f64, f64) {
  let modulus = re.hypot(im);
  let a = f64::midpoint(modulus, re).max(0.0).sqrt();
  let b = f64::midpoint(modulus, -re).max(0.0).sqrt();
  (a, if im < 0.0 { -b } else { b })
}

fn ln_f64((re, im): (f64, f64)) -> (f64, f64) {
  (re.hypot(im).ln(), im.atan2(re))
}

/// `ln z` as a machine number, for `z` of any magnitude.
fn machine_ln(z: &Complex, cc: &mut Consts) -> Option<(f64, f64)> {
  let (bits, rm) = (64, RoundingMode::ToEven);
  let larger = if exponent(&z.0) >= exponent(&z.1) {
    z.0.abs()
  } else {
    z.1.abs()
  };
  let re = bigfloat_to_f64_approx(&z.0.div(&larger, bits, rm))?;
  let im = bigfloat_to_f64_approx(&z.1.div(&larger, bits, rm))?;
  let ln_larger = bigfloat_to_f64_approx(&larger.ln_fast(bits, rm, cc))?;
  let (ln_modulus, argument) = ln_f64((re, im));
  Some((ln_larger + ln_modulus, argument))
}

/// `W_k(z)`, the solution `w` of `w E^w == z` on branch `k`, by Newton's
/// method. `None` at the logarithmic singularity `z == 0` of the branches
/// other than the principal one.
pub(crate) fn lambert_w_bigfloat(
  k: i64,
  z: &Complex,
  bits: usize,
  rm: RoundingMode,
  cc: &mut Consts,
) -> Option<Complex> {
  let zero = BigFloat::from_i32(0, bits);
  if z.0.is_zero() && z.1.is_zero() {
    return (k == 0).then(|| (zero.clone(), zero));
  }
  let one = BigFloat::from_i32(1, bits);
  // Distance from the branch point -1/E, as 1 + E z.
  let wide = bits + 64;
  let e = BigFloat::from_i32(1, wide).exp_fast(wide, rm, cc);
  let offset = (
    e.mul(&z.0, wide, rm)
      .add(&BigFloat::from_i32(1, wide), wide, rm),
    e.mul(&z.1, wide, rm),
  );
  if offset.0.is_zero() && offset.1.is_zero() && (k == 0 || k == -1) {
    return Some((one.neg(), zero));
  }
  let real = z.1.is_zero()
    && !offset.0.is_negative()
    && (k == 0 || (k == -1 && z.0.is_negative()));
  // The sheets that meet at the branch point: 0 with -1 above the cut and
  // with 1 below it.
  let upper = !z.1.is_negative() || z.1.is_zero();
  let meets_branch_point = k == 0 || (k == -1 && upper) || (k == 1 && !upper);
  let near = if size(&offset) < 64 {
    (
      bigfloat_to_f64_approx(&offset.0)?,
      bigfloat_to_f64_approx(&offset.1)?,
    )
  } else {
    (f64::INFINITY, 0.0)
  };
  let distance = near.0.hypot(near.1);
  let guess =
    if meets_branch_point && distance < 0.5 || (k == 0 && distance < 2.0) {
      // w = -1 + p - p^2/3 + 11 p^3/72 - …, p = ±Sqrt[2 (1 + E z)].
      let p = sqrt_f64((2.0 * near.0, 2.0 * near.1));
      let p = if k == 0 { p } else { (-p.0, -p.1) };
      let square = (p.0 * p.0 - p.1 * p.1, 2.0 * p.0 * p.1);
      let cube = (
        square.0 * p.0 - square.1 * p.1,
        square.0 * p.1 + square.1 * p.0,
      );
      (
        -1.0 + p.0 - square.0 / 3.0 + 11.0 * cube.0 / 72.0,
        p.1 - square.1 / 3.0 + 11.0 * cube.1 / 72.0,
      )
    } else if k == 0 && distance < 8.0 {
      let e = std::f64::consts::E;
      ln_f64((1.0 + (near.0 - 1.0) / e, near.1 / e))
    } else if real && k == -1 {
      let (ln, _) = machine_ln(&(z.0.neg(), zero.clone()), cc)?;
      (ln - (-ln).ln(), 0.0)
    } else {
      let ln = machine_ln(z, cc)?;
      let sheet = (ln.0, ln.1 + 2.0 * std::f64::consts::PI * k as f64);
      let correction = ln_f64(sheet);
      (sheet.0 - correction.0, sheet.1 - correction.1)
    };
  // Near the branch point `1 + w` is small and divides the error.
  let guard = 64 + (-size(&offset)).clamp(0, 4 * bits as i64) as usize;
  let w_bits = bits + guard;
  let mut w = (
    BigFloat::from_f64(guess.0, w_bits),
    BigFloat::from_f64(if real { 0.0 } else { guess.1 }, w_bits),
  );
  let unit = BigFloat::from_i32(1, w_bits);
  let mut converged = false;
  for _ in 0..MAX_STEPS {
    // w <- w - (w - z E^-w)/(1 + w)
    let modulus = w.0.neg().exp_fast(w_bits, rm, cc);
    let angle = w.1.neg();
    let inverse_exp = (
      modulus.mul(&angle.cos(w_bits, rm, cc), w_bits, rm),
      modulus.mul(&angle.sin(w_bits, rm, cc), w_bits, rm),
    );
    let target = mul(z, &inverse_exp, w_bits, rm);
    let residual = (
      w.0.sub(&target.0, w_bits, rm),
      w.1.sub(&target.1, w_bits, rm),
    );
    let step = div(
      &residual,
      &(w.0.add(&unit, w_bits, rm), w.1.clone()),
      w_bits,
      rm,
    );
    if step.0.is_nan() || step.1.is_nan() {
      return None;
    }
    w = (w.0.sub(&step.0, w_bits, rm), w.1.sub(&step.1, w_bits, rm));
    if converged {
      return Some((w.0.add(&zero, bits, rm), w.1.add(&zero, bits, rm)));
    }
    // Once half of the bits are settled, one more step settles the rest.
    converged = size(&step) < size(&w) - (bits as i64) / 2 - 8;
  }
  None
}
