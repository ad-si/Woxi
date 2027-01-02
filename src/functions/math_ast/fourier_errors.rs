//! The errors of a discrete Fourier transform in significance arithmetic.
//!
//! Every number carries the absolute errors of its parts, in units of
//! `10^-p` for data of precision `p`. The errors depend on how the transform
//! is computed, which follows wolframscript: an odd length is summed
//! directly, real data of an even length is packed into a complex transform
//! of half the length, and a complex transform splits off its power of two.

use std::f64::consts::{PI, SQRT_2};

/// A complex number and the absolute errors of its parts.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Inexact {
  pub re: f64,
  pub im: f64,
  pub re_err: f64,
  pub im_err: f64,
}

impl Inexact {
  /// A number whose relative error is one unit.
  pub(super) fn of_data(re: f64, im: f64) -> Self {
    if im == 0.0 {
      return Self {
        re,
        im,
        re_err: re.abs(),
        im_err: 0.0,
      };
    }
    let err = re.hypot(im) / SQRT_2;
    Self {
      re,
      im,
      re_err: err,
      im_err: err,
    }
  }

  /// `e^(2πi k/n)`, exact for quarter turns and from an angle in `(−π, π]`
  /// with a relative error of one unit otherwise.
  fn twiddle(k: i64, n: usize) -> Self {
    let n = n as i64;
    let mut k = k.rem_euclid(n);
    if 2 * k > n {
      k -= n;
    }
    if 4 * k % n == 0 {
      let (re, im) = match 4 * k / n {
        0 => (1.0, 0.0),
        1 => (0.0, 1.0),
        2 => (-1.0, 0.0),
        _ => (0.0, -1.0),
      };
      return Self {
        re,
        im,
        ..Self::default()
      };
    }
    let angle = 2.0 * PI * k as f64 / n as f64;
    let (im, re) = angle.sin_cos();
    Self {
      re,
      im,
      re_err: (angle * im).abs(),
      im_err: (angle * re).abs(),
    }
  }

  fn plus(self, other: Self, sign: f64) -> Self {
    Self {
      re: self.re + sign * other.re,
      im: self.im + sign * other.im,
      re_err: self.re_err + other.re_err,
      im_err: self.im_err + other.im_err,
    }
  }

  fn times(self, other: Self) -> Self {
    let (a, b) = (self.re.abs(), self.im.abs());
    let (c, d) = (other.re.abs(), other.im.abs());
    Self {
      re: self.re * other.re - self.im * other.im,
      im: self.re * other.im + self.im * other.re,
      re_err: a * other.re_err
        + c * self.re_err
        + b * other.im_err
        + d * self.im_err,
      im_err: a * other.im_err
        + d * self.re_err
        + b * other.re_err
        + c * self.im_err,
    }
  }

  fn conjugate(self) -> Self {
    Self {
      im: -self.im,
      ..self
    }
  }
}

/// `v_s = Σ_r u_r e^(2πi b r s/n)` with its errors.
pub(super) fn transform(line: &[Inexact], b: i64) -> Vec<Inexact> {
  let n = line.len();
  // Another frequency step is no transform that splits.
  if b.abs() != 1 {
    return direct(line, b);
  }
  if line.iter().all(|u| u.im == 0.0 && u.im_err == 0.0) && n.is_multiple_of(2)
  {
    real_even(line, b)
  } else {
    complex(line, b)
  }
}

fn direct(line: &[Inexact], b: i64) -> Vec<Inexact> {
  let n = line.len();
  (0..n)
    .map(|s| {
      line
        .iter()
        .enumerate()
        .fold(Inexact::default(), |sum, (r, u)| {
          let turns = (r * s % n) as i64;
          sum.plus(u.times(Inexact::twiddle(b * turns, n)), 1.0)
        })
    })
    .collect()
}

/// Real data `u` as the complex numbers `u_(2j) + i u_(2j+1)`.
fn real_even(line: &[Inexact], b: i64) -> Vec<Inexact> {
  let n = line.len();
  let half = n / 2;
  let packed: Vec<Inexact> = line
    .chunks(2)
    .map(|pair| Inexact {
      re: pair[0].re,
      im: pair[1].re,
      re_err: pair[0].re_err,
      im_err: pair[1].re_err,
    })
    .collect();
  let z = complex(&packed, b);
  let mut out = vec![Inexact::default(); n];
  for (at, sign) in [(0, 1.0), (half, -1.0)] {
    out[at] = Inexact {
      re: z[0].re + sign * z[0].im,
      im: 0.0,
      re_err: z[0].re_err + z[0].im_err,
      im_err: 0.0,
    };
  }
  for k in 1..=half / 2 {
    if 2 * k == half {
      // The factor is ±i, which puts the parts back in place.
      let v = if b > 0 { z[k] } else { z[k].conjugate() };
      out[k] = v;
      out[n - k] = v.conjugate();
      continue;
    }
    let mirrored = z[half - k].conjugate();
    let halved = |v: Inexact| Inexact {
      re: v.re / 2.0,
      im: v.im / 2.0,
      re_err: v.re_err / 2.0,
      im_err: v.im_err / 2.0,
    };
    let even = halved(z[k].plus(mirrored, 1.0));
    let odd = halved(z[k].plus(mirrored, -1.0));
    // Divided by i.
    let odd = Inexact {
      re: odd.im,
      im: -odd.re,
      re_err: odd.im_err,
      im_err: odd.re_err,
    };
    let odd = odd.times(Inexact::twiddle(b * k as i64, n));
    out[k] = even.plus(odd, 1.0);
    out[n - k] = out[k].conjugate();
    out[half + k] = even.plus(odd, -1.0);
    out[half - k] = out[half + k].conjugate();
  }
  out
}

/// A complex transform: a length `2^t m` with an odd `m` is one of length `m`
/// over transforms of length `2^t`, without factors between them.
fn complex(line: &[Inexact], b: i64) -> Vec<Inexact> {
  let n = line.len();
  let two = 1 << n.trailing_zeros();
  let odd = n / two;
  if odd == 1 {
    return power_of_two(line, b);
  }
  if two == 1 {
    return direct(line, b);
  }
  let columns: Vec<Vec<Inexact>> = (0..odd)
    .map(|i| {
      let column: Vec<Inexact> =
        (0..two).map(|j| line[(two * i + odd * j) % n]).collect();
      power_of_two(&column, b)
    })
    .collect();
  let mut out = vec![Inexact::default(); n];
  for s in 0..two {
    let row: Vec<Inexact> = columns.iter().map(|c| c[s]).collect();
    let row = direct(&row, b);
    for k in (s..n).step_by(two) {
      out[k] = row[k % odd];
    }
  }
  out
}

fn power_of_two(line: &[Inexact], b: i64) -> Vec<Inexact> {
  let n = line.len();
  if n <= 2 {
    return direct(line, b);
  }
  let half = n / 2;
  let part = |first: usize| {
    let part: Vec<Inexact> =
      line.iter().skip(first).step_by(2).copied().collect();
    power_of_two(&part, b)
  };
  let (even, odd) = (part(0), part(1));
  let odd: Vec<Inexact> = (0..half)
    .map(|k| odd[k].times(Inexact::twiddle(b * k as i64, n)))
    .collect();
  let sums = (0..half).map(|k| even[k].plus(odd[k], 1.0));
  let differences = (0..half).map(|k| even[k].plus(odd[k], -1.0));
  sums.chain(differences).collect()
}
