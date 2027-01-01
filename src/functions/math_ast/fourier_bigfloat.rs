//! `Fourier` and `InverseFourier` of arrays of arbitrary-precision numbers.
//!
//! The transform runs along every axis at the working precision of the
//! lowest-precision entry, with twiddle factors `e^(2πik/n)` tabulated once
//! per length; the result carries that precision. Parts below it (the
//! imaginary parts of the transform of a symmetric list, say) are zeros of
//! the matching accuracy.

use super::numerical::{expr_to_bigfloat, with_astro_consts};
use super::{bigfloat_to_f64_approx, bigfloat_to_string, wl_fraction_digits};
use crate::syntax::Expr;
use astro_float::{BigFloat, Consts, RoundingMode};

const RM: RoundingMode = RoundingMode::ToEven;

type Complex = (BigFloat, BigFloat);

/// The precision of an array of numbers whose inexact ones are all
/// arbitrary-precision numbers, and its shape; `None` when it holds a
/// machine number, something that is not a number, or no arbitrary-precision
/// number at all, or is not rectangular.
fn array_precision(e: &Expr) -> Option<(f64, Vec<usize>)> {
  fn visit(
    e: &Expr,
    depth: usize,
    shape: &mut Vec<usize>,
    lowest: &mut f64,
  ) -> bool {
    match e {
      Expr::List(items) => {
        if items.is_empty() {
          return false;
        }
        if shape.len() == depth {
          shape.push(items.len());
        } else if shape.get(depth) != Some(&items.len()) {
          return false;
        }
        items.iter().all(|x| visit(x, depth + 1, shape, lowest))
      }
      _ if depth != shape.len() => false,
      Expr::BigFloat(..) => record(e, lowest),
      Expr::Integer(_) | Expr::BigInteger(_) => true,
      Expr::FunctionCall { name, args } if name == "Rational" => {
        args.iter().all(|a| matches!(a, Expr::Integer(_)))
      }
      // Complex numbers: `re + im I`, `im I` or `Complex[re, im]`.
      Expr::FunctionCall { name, args } if name == "Complex" => args
        .iter()
        .all(|a| scalar_part(a).is_some_and(|p| record(p, lowest))),
      _ => complex_parts(e)
        .is_some_and(|(re, im)| record(&re, lowest) && record(&im, lowest)),
    }
  }
  fn record(e: &Expr, lowest: &mut f64) -> bool {
    // A zero of some accuracy (`0``20`) has no precision.
    if let Expr::BigFloat(digits, p) = e
      && digits != "0"
    {
      *lowest = lowest.min(*p);
    }
    true
  }
  let mut shape = Vec::new();
  let mut lowest = f64::INFINITY;
  (visit(e, 0, &mut shape, &mut lowest)
    && !shape.is_empty()
    && lowest.is_finite()
    && lowest > 0.0)
    .then_some((lowest, shape))
}

/// A real number part: an integer, a rational or an arbitrary-precision
/// number.
fn scalar_part(e: &Expr) -> Option<&Expr> {
  match e {
    Expr::BigFloat(..) | Expr::Integer(_) | Expr::BigInteger(_) => Some(e),
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.iter().all(|a| matches!(a, Expr::Integer(_))) =>
    {
      Some(e)
    }
    _ => None,
  }
}

/// The real and imaginary parts of a complex number with exact or
/// arbitrary-precision parts.
fn complex_parts(e: &Expr) -> Option<(Expr, Expr)> {
  let (re, im) =
    crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
      e,
    )?;
  (scalar_part(&re).is_some() && scalar_part(&im).is_some()).then_some((re, im))
}

fn read(e: &Expr, bits: usize, cc: &mut Consts) -> Option<Complex> {
  let real = |x: &Expr, cc: &mut Consts| expr_to_bigfloat(x, bits, RM, cc).ok();
  if let Some(x) = scalar_part(e) {
    return Some((real(x, cc)?, BigFloat::from_i32(0, bits)));
  }
  if let Expr::FunctionCall { name, args } = e
    && name == "Complex"
    && args.len() == 2
  {
    return Some((real(&args[0], cc)?, real(&args[1], cc)?));
  }
  let (re, im) = complex_parts(e)?;
  Some((real(&re, cc)?, real(&im, cc)?))
}

/// The transform of `array` with parameters `{a, b}`, or `None` when the
/// array holds no arbitrary-precision numbers (or a machine number) or the
/// parameters are no integers.
pub(crate) fn fourier_bigfloat(
  array: &Expr,
  param_a: f64,
  param_b: f64,
  inverse: bool,
) -> Option<Expr> {
  if param_a.fract() != 0.0 || param_b.fract() != 0.0 {
    return None;
  }
  let (precision, shape) = array_precision(array)?;
  let bits = (precision * std::f64::consts::LOG2_10).ceil() as usize + 96;
  let (data, transformed) = with_astro_consts(|cc| -> Option<_> {
    let mut data: Vec<Complex> = Vec::new();
    fn flatten(
      e: &Expr,
      bits: usize,
      cc: &mut Consts,
      out: &mut Vec<Complex>,
    ) -> Option<()> {
      if let Expr::List(items) = e {
        for x in items {
          flatten(x, bits, cc, out)?;
        }
        Some(())
      } else {
        out.push(read(e, bits, cc)?);
        Some(())
      }
    }
    flatten(array, bits, cc, &mut data)?;
    let total = data.len();
    let mut stride = total;
    for &n in &shape {
      stride /= n;
      transform_axis(&mut data, n, stride, param_a, param_b, inverse, bits, cc);
    }
    Some((data, total))
  })
  .ok()??;
  let _ = transformed;

  // Parts below the precision of the result are zeros of that accuracy.
  let largest = data
    .iter()
    .flat_map(|(re, im)| [re, im])
    .filter_map(bigfloat_to_f64_approx)
    .fold(0.0f64, |m, x| m.max(x.abs()));
  let accuracy = precision - largest.max(f64::MIN_POSITIVE).log10();
  let threshold = 10f64.powf(-accuracy);
  let negligible = |x: &BigFloat| {
    bigfloat_to_f64_approx(x).is_none_or(|v| v.abs() < threshold)
  };
  let any_complex = data.iter().any(|(_, im)| !negligible(im));
  let to_expr = |x: &BigFloat| -> Option<Expr> {
    if negligible(x) {
      return Some(Expr::BigFloat("0".into(), accuracy));
    }
    let digits = wl_fraction_digits(x, precision);
    let s = with_astro_consts(|cc| bigfloat_to_string(x, Some(digits), RM, cc))
      .ok()?
      .ok()?;
    Some(Expr::BigFloat(s, precision))
  };
  let mut values = Vec::with_capacity(data.len());
  for (re, im) in &data {
    let re = to_expr(re)?;
    values.push(if any_complex {
      crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "Complex".to_string(),
        args: vec![re, to_expr(im)?].into(),
      })
      .ok()?
    } else {
      re
    });
  }
  fn build(values: &[Expr], shape: &[usize]) -> Expr {
    match shape {
      [] => values[0].clone(),
      [n, rest @ ..] => {
        let sub: usize = rest.iter().product();
        Expr::List(
          (0..*n)
            .map(|i| build(&values[i * sub..(i + 1) * sub], rest))
            .collect(),
        )
      }
    }
  }
  Some(build(&values, &shape))
}

/// Transforms every line of length `n` and spacing `stride` of `data` in
/// place: `v_s = n^((a−1)/2) Σ_r u_r e^(2πi b r s/n)` (`n^((−1−a)/2)` and
/// `−b` for the inverse).
#[allow(clippy::too_many_arguments)]
fn transform_axis(
  data: &mut [Complex],
  n: usize,
  stride: usize,
  param_a: f64,
  param_b: f64,
  inverse: bool,
  bits: usize,
  cc: &mut Consts,
) {
  let (power, sign) = if inverse {
    (-1.0 - param_a, -param_b)
  } else {
    (param_a - 1.0, param_b)
  };
  // n^(power/2) = √n^power, power an integer.
  let root = BigFloat::from_u64(n as u64, bits).sqrt(bits, RM);
  let mut scaling = BigFloat::from_i32(1, bits);
  for _ in 0..(power.abs() as u64) {
    scaling = if power > 0.0 {
      scaling.mul(&root, bits, RM)
    } else {
      scaling.div(&root, bits, RM)
    };
  }
  // e^(2πik/n) for k = 0 … n−1.
  let two_pi = cc.pi(bits, RM).mul(&BigFloat::from_i32(2, bits), bits, RM);
  let twiddles: Vec<Complex> = (0..n)
    .map(|k| {
      let angle = two_pi
        .mul(&BigFloat::from_u64(k as u64, bits), bits, RM)
        .div(&BigFloat::from_u64(n as u64, bits), bits, RM);
      (angle.cos(bits, RM, cc), angle.sin(bits, RM, cc))
    })
    .collect();
  let b = sign as i64;
  let modulus = n as i64;
  let block = stride * n;
  let zero = BigFloat::from_i32(0, bits);
  for base in (0..data.len()).step_by(block) {
    for off in 0..stride {
      let line: Vec<Complex> = (0..n)
        .map(|k| data[base + off + k * stride].clone())
        .collect();
      for s in 0..n {
        let (mut re, mut im) = (zero.clone(), zero.clone());
        for (r, (ur, ui)) in line.iter().enumerate() {
          let k = (b * (r as i64) % modulus * (s as i64)).rem_euclid(modulus);
          let (c, w) = &twiddles[k as usize];
          re = re.add(
            &ur.mul(c, bits, RM).sub(&ui.mul(w, bits, RM), bits, RM),
            bits,
            RM,
          );
          im = im.add(
            &ur.mul(w, bits, RM).add(&ui.mul(c, bits, RM), bits, RM),
            bits,
            RM,
          );
        }
        data[base + off + s * stride] =
          (re.mul(&scaling, bits, RM), im.mul(&scaling, bits, RM));
      }
    }
  }
}
