//! The iterative deconvolution methods of `ListDeconvolve` and
//! `ImageDeconvolve`: `"SteepestDescent"`, `"RichardsonLucy"`, `"Hybrid"`
//! and `"TotalVariation"`.
//!
//! The blur operator is the same spectral operator the regularized inverse
//! filters use (a DCT diagonalization with reflexive boundaries for
//! symmetric kernels, a DFT with periodic boundaries otherwise), so every
//! product with the operator, its adjoint or the preconditioner is a
//! pointwise product of transform coefficients.
//!
//! - `"SteepestDescent"`: gradient steps on `‖A x − b‖²` with the exactly
//!   minimizing step length.
//! - `"RichardsonLucy"`: the multiplicative maximum-likelihood update for
//!   Poisson noise, which keeps the estimate nonnegative.
//! - `"Hybrid"`: Golub–Kahan bidiagonalization with a Tikhonov-regularized
//!   projected problem whose parameter is chosen by generalized
//!   cross-validation in every step.
//! - `"TotalVariation"`: lagged-diffusivity fixed point iterations for
//!   `‖A x − b‖²/2 + μ TV(x)`, each solved by conjugate gradients.
//!
//! With `"Preconditioned" -> True`, steepest descent and the hybrid method
//! run with the truncated spectral inverse of the kernel (cut off at the
//! GCV-chosen TSVD level) as preconditioner, and Richardson–Lucy uses the
//! Biggs–Andrews vector extrapolation.

use super::{Array, C, EPS, Method, Psf, Settings, construct_psf};
use super::{fmin, gcv_tsvd, norm2, separable, threshold_abs};

/// Iterations run for `MaxIterations -> Automatic`.
const DEFAULT_ITERATIONS: usize = 10;

/// The total variation weight for `"Regularization" -> Automatic`.
const DEFAULT_TV_WEIGHT: f64 = 0.002;

/// Smoothing of `|∇x|` in the total variation term.
const TV_SMOOTHING: f64 = 1e-3;

/// Conjugate gradient steps per total variation iteration.
const TV_INNER_STEPS: usize = 10;

/// The unnormalized DFT `Σ_r x_r exp(sign 2πi r k / n)` of any length: a
/// radix-2 FFT for powers of two, Bluestein's chirp-z algorithm otherwise.
fn fft(x: &[C], sign: f64) -> Vec<C> {
  let n = x.len();
  if n <= 1 {
    return x.to_vec();
  }
  if n.is_power_of_two() {
    let mut out = x.to_vec();
    crate::functions::math_ast::fft_pow2_in_place(&mut out, sign);
    return out;
  }
  // exp(sign π i j² / n), with j² reduced modulo 2n to keep the angle small.
  let chirp: Vec<C> = (0..n)
    .map(|j| {
      let k = (j * j) % (2 * n);
      let (s, c) =
        (sign * std::f64::consts::PI * k as f64 / n as f64).sin_cos();
      (c, s)
    })
    .collect();
  let m = (2 * n - 1).next_power_of_two();
  let mut a = vec![(0.0, 0.0); m];
  for r in 0..n {
    a[r] = mul(x[r], chirp[r]);
  }
  let mut b = vec![(0.0, 0.0); m];
  b[0] = conj(chirp[0]);
  for j in 1..n {
    b[j] = conj(chirp[j]);
    b[m - j] = conj(chirp[j]);
  }
  crate::functions::math_ast::fft_pow2_in_place(&mut a, -1.0);
  crate::functions::math_ast::fft_pow2_in_place(&mut b, -1.0);
  for (a, b) in a.iter_mut().zip(&b) {
    *a = mul(*a, *b);
  }
  crate::functions::math_ast::fft_pow2_in_place(&mut a, 1.0);
  (0..n)
    .map(|k| {
      let z = mul(a[k], chirp[k]);
      (z.0 / m as f64, z.1 / m as f64)
    })
    .collect()
}

/// `Σ_r u_r cos(π (2r + 1) k / (2n))` via one FFT (Makhoul's reordering).
fn dct2_unnormalized(u: &[f64]) -> Vec<f64> {
  let n = u.len();
  let mut v = vec![(0.0, 0.0); n];
  for r in 0..n.div_ceil(2) {
    v[r] = (u[2 * r], 0.0);
  }
  for r in 0..n / 2 {
    v[n - 1 - r] = (u[2 * r + 1], 0.0);
  }
  let big = fft(&v, -1.0);
  (0..n)
    .map(|k| {
      let (s, c) =
        (-std::f64::consts::PI * k as f64 / (2.0 * n as f64)).sin_cos();
      mul(big[k], (c, s)).0
    })
    .collect()
}

/// The inverse of [`dct2_unnormalized`].
fn dct2_unnormalized_inverse(x: &[f64]) -> Vec<f64> {
  let n = x.len();
  let big: Vec<C> = (0..n)
    .map(|k| {
      let (s, c) =
        (std::f64::consts::PI * k as f64 / (2.0 * n as f64)).sin_cos();
      let opposite = if k == 0 { 0.0 } else { x[n - k] };
      mul((c, s), (x[k], -opposite))
    })
    .collect();
  let v = fft(&big, 1.0);
  let mut u = vec![0.0; n];
  for r in 0..n.div_ceil(2) {
    u[2 * r] = v[r].0 / n as f64;
  }
  for r in 0..n / 2 {
    u[2 * r + 1] = v[n - 1 - r].0 / n as f64;
  }
  u
}

/// The same transform as the shared `dct` helper (`FourierDCT[x, 2]`,
/// rescaled for rank 2), computed with FFTs: the iterative methods
/// transform the data several times per iteration.
fn dct(data: &[f64], dims: &[usize]) -> Vec<f64> {
  let mut out = data.to_vec();
  separable(&mut out, dims, |u| {
    let scale = 1.0 / (u.len() as f64).sqrt();
    dct2_unnormalized(u)
      .into_iter()
      .map(|v| v * scale)
      .collect()
  });
  if dims.len() == 2 {
    let sq2 = 2f64.sqrt();
    for (i, v) in out.iter_mut().enumerate() {
      *v *= 2.0;
      if i / dims[1] == 0 {
        *v /= sq2;
      }
      if i % dims[1] == 0 {
        *v /= sq2;
      }
    }
  }
  out
}

/// The inverse of [`dct`], like the shared `idct` helper.
fn idct(data: &[f64], dims: &[usize]) -> Vec<f64> {
  let mut out = data.to_vec();
  if dims.len() == 2 {
    let sq2 = 2f64.sqrt();
    for (i, v) in out.iter_mut().enumerate() {
      *v /= 2.0;
      if i / dims[1] == 0 {
        *v *= sq2;
      }
      if i % dims[1] == 0 {
        *v *= sq2;
      }
    }
  }
  separable(&mut out, dims, |u| {
    let scale = (u.len() as f64).sqrt();
    dct2_unnormalized_inverse(u)
      .into_iter()
      .map(|v| v * scale)
      .collect()
  });
  out
}

/// `Fourier[x, FourierParameters -> {1, -1}]` (or `InverseFourier`) like
/// the shared `dft` helper, computed with FFTs.
fn dft(data: &[C], dims: &[usize], inverse: bool) -> Vec<C> {
  let mut out = data.to_vec();
  separable(&mut out, dims, |u| {
    if inverse {
      let n = u.len() as f64;
      fft(u, 1.0)
        .into_iter()
        .map(|z| (z.0 / n, z.1 / n))
        .collect()
    } else {
      fft(u, -1.0)
    }
  });
  out
}

/// The blur operator, diagonal in a DCT or DFT basis.
struct Operator {
  dims: Vec<usize>,
  /// Whether the basis is the DCT (the eigenvalues are then real).
  cosine: bool,
  eigen: Vec<C>,
}

impl Operator {
  fn new(psf: &Array, dims: &[usize]) -> Self {
    match construct_psf(psf, dims, true) {
      Psf::Dct(a, e) => Operator {
        dims: dims.to_vec(),
        cosine: true,
        eigen: a
          .iter()
          .zip(&e)
          .map(|(a, e)| (a / threshold_abs(*e, EPS), 0.0))
          .collect(),
      },
      Psf::Dft(a) => Operator {
        dims: dims.to_vec(),
        cosine: false,
        eigen: a,
      },
    }
  }

  fn forward(&self, x: &[f64]) -> Vec<C> {
    if self.cosine {
      dct(x, &self.dims).into_iter().map(|v| (v, 0.0)).collect()
    } else {
      let xc: Vec<C> = x.iter().map(|&v| (v, 0.0)).collect();
      dft(&xc, &self.dims, false)
    }
  }

  fn inverse(&self, z: &[C]) -> Vec<f64> {
    if self.cosine {
      let re: Vec<f64> = z.iter().map(|z| z.0).collect();
      idct(&re, &self.dims)
    } else {
      dft(z, &self.dims, true).into_iter().map(|z| z.0).collect()
    }
  }

  /// Multiplies `x` by the operator whose eigenvalue `i` is `f(i)`.
  fn apply(&self, x: &[f64], f: impl Fn(usize) -> C) -> Vec<f64> {
    let z: Vec<C> = self
      .forward(x)
      .into_iter()
      .enumerate()
      .map(|(i, z)| mul(f(i), z))
      .collect();
    self.inverse(&z)
  }

  /// `A x`.
  fn blur(&self, x: &[f64]) -> Vec<f64> {
    self.apply(x, |i| self.eigen[i])
  }

  /// `Transpose[A] . x`.
  fn adjoint(&self, x: &[f64]) -> Vec<f64> {
    self.apply(x, |i| conj(self.eigen[i]))
  }

  /// The TSVD level that generalized cross-validation picks for `b`: the
  /// cutoff of the preconditioner.
  fn cutoff(&self, b: &[f64]) -> f64 {
    let s: Vec<f64> = self.eigen.iter().map(|z| norm2(*z).sqrt()).collect();
    let xb: Vec<f64> =
      self.forward(b).iter().map(|z| norm2(*z).sqrt()).collect();
    gcv_tsvd(&s, &xb).max(EPS)
  }
}

fn mul(a: C, b: C) -> C {
  (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn conj(a: C) -> C {
  (a.0, -a.1)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
  a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
  for (y, x) in y.iter_mut().zip(x) {
    *y += alpha * x;
  }
}

/// Runs the iterative method of `settings` on data `b` blurred by `psf`.
pub(super) fn solve(psf: &Array, b: &Array, settings: Settings) -> Vec<f64> {
  let op = Operator::new(psf, &b.dims);
  let iterations = settings.iterations.unwrap_or(DEFAULT_ITERATIONS);
  match settings.method {
    Method::SteepestDescent => {
      steepest_descent(&op, &b.data, iterations, settings.preconditioned)
    }
    Method::RichardsonLucy => {
      richardson_lucy(&op, &b.data, iterations, settings.preconditioned)
    }
    Method::Hybrid => hybrid(&op, &b.data, iterations, settings.preconditioned),
    Method::TotalVariation => total_variation(
      &op,
      &b.data,
      iterations,
      settings.param.unwrap_or(DEFAULT_TV_WEIGHT),
    ),
    _ => unreachable!("spectral methods are not iterative"),
  }
}

fn steepest_descent(
  op: &Operator,
  b: &[f64],
  iterations: usize,
  preconditioned: bool,
) -> Vec<f64> {
  let cutoff = if preconditioned { op.cutoff(b) } else { 0.0 };
  let mut x = b.to_vec();
  for _ in 0..iterations {
    let ax = op.blur(&x);
    let r: Vec<f64> = b.iter().zip(&ax).map(|(b, a)| b - a).collect();
    let g = op.adjoint(&r);
    let d = if preconditioned {
      op.apply(&g, |i| (1.0 / norm2(op.eigen[i]).max(cutoff * cutoff), 0.0))
    } else {
      g.clone()
    };
    let ad = op.blur(&d);
    let denom = dot(&ad, &ad);
    if denom <= 0.0 {
      break;
    }
    axpy(&mut x, dot(&g, &d) / denom, &d);
  }
  x
}

fn richardson_lucy(
  op: &Operator,
  b: &[f64],
  iterations: usize,
  accelerated: bool,
) -> Vec<f64> {
  let tiny = f64::MIN_POSITIVE.sqrt();
  // The column sums of the operator normalize the update.
  let norm = op.adjoint(&vec![1.0; b.len()]);
  let step = |y: &[f64]| -> Vec<f64> {
    let ay = op.blur(y);
    let ratio: Vec<f64> = b
      .iter()
      .zip(&ay)
      .map(|(b, a)| if *a > tiny { b / a } else { 0.0 })
      .collect();
    let back = op.adjoint(&ratio);
    y.iter()
      .zip(&back)
      .zip(&norm)
      .map(|((y, c), n)| {
        let v = if *n > tiny { y * c / n } else { y * c };
        v.max(0.0)
      })
      .collect()
  };
  let mut x: Vec<f64> = b.iter().map(|v| v.max(0.0)).collect();
  let mut prev = x.clone();
  // The last two update directions, for the extrapolation.
  let mut g1: Option<Vec<f64>> = None;
  let mut g2: Option<Vec<f64>> = None;
  for _ in 0..iterations {
    let y: Vec<f64> = match (accelerated, &g1, &g2) {
      (true, Some(g1), Some(g2)) => {
        let beta = (dot(g1, g2) / dot(g2, g2).max(tiny)).clamp(0.0, 1.0);
        x.iter()
          .zip(&prev)
          .map(|(x, p)| (x + beta * (x - p)).max(0.0))
          .collect()
      }
      _ => x.clone(),
    };
    let next = step(&y);
    let g: Vec<f64> = next.iter().zip(&y).map(|(n, y)| n - y).collect();
    g2 = g1.take();
    g1 = Some(g);
    prev = std::mem::replace(&mut x, next);
  }
  x
}

/// One-sided Jacobi SVD of the `rows` × `cols` matrix `m` (row-major,
/// `rows ≥ cols`): the singular values, the left singular vectors as
/// columns of a `rows` × `cols` matrix and the right ones as columns of a
/// `cols` × `cols` matrix.
fn jacobi_svd(
  m: &[f64],
  rows: usize,
  cols: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
  let mut u = m.to_vec();
  let mut v = vec![0.0; cols * cols];
  for i in 0..cols {
    v[i * cols + i] = 1.0;
  }
  for _ in 0..60 {
    let mut rotated = false;
    for p in 0..cols {
      for q in p + 1..cols {
        let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
        for r in 0..rows {
          let (a, b) = (u[r * cols + p], u[r * cols + q]);
          alpha += a * a;
          beta += b * b;
          gamma += a * b;
        }
        if gamma.abs() <= 1e-15 * (alpha * beta).sqrt() || gamma == 0.0 {
          continue;
        }
        rotated = true;
        let zeta = (beta - alpha) / (2.0 * gamma);
        let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
        let t = if zeta == 0.0 { 1.0 } else { t };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = c * t;
        for r in 0..rows {
          let (a, b) = (u[r * cols + p], u[r * cols + q]);
          u[r * cols + p] = c * a - s * b;
          u[r * cols + q] = s * a + c * b;
        }
        for r in 0..cols {
          let (a, b) = (v[r * cols + p], v[r * cols + q]);
          v[r * cols + p] = c * a - s * b;
          v[r * cols + q] = s * a + c * b;
        }
      }
    }
    if !rotated {
      break;
    }
  }
  let sigma: Vec<f64> = (0..cols)
    .map(|j| {
      (0..rows)
        .map(|r| u[r * cols + j].powi(2))
        .sum::<f64>()
        .sqrt()
    })
    .collect();
  for (j, &s) in sigma.iter().enumerate() {
    if s > 0.0 {
      for r in 0..rows {
        u[r * cols + j] /= s;
      }
    }
  }
  (sigma, u, v)
}

/// Removes from `w` its components along the (orthonormal) `basis`.
fn reorthogonalize(w: &mut [f64], basis: &[Vec<f64>]) {
  for q in basis {
    let c = dot(w, q);
    axpy(w, -c, q);
  }
}

fn hybrid(
  op: &Operator,
  b: &[f64],
  iterations: usize,
  preconditioned: bool,
) -> Vec<f64> {
  // Right preconditioning: the iteration runs on A.Q with Q diagonal in the
  // spectral basis, and the solution is Q applied to its result.
  let cutoff = if preconditioned { op.cutoff(b) } else { 0.0 };
  let q = |i: usize| -> f64 {
    if preconditioned {
      1.0 / norm2(op.eigen[i]).sqrt().max(cutoff)
    } else {
      1.0
    }
  };
  let m = |x: &[f64]| {
    op.apply(x, |i| {
      let e = op.eigen[i];
      (e.0 * q(i), e.1 * q(i))
    })
  };
  let mt = |x: &[f64]| {
    op.apply(x, |i| {
      let e = conj(op.eigen[i]);
      (e.0 * q(i), e.1 * q(i))
    })
  };

  let beta1 = dot(b, b).sqrt();
  if beta1 == 0.0 {
    return vec![0.0; b.len()];
  }
  let mut us: Vec<Vec<f64>> = vec![b.iter().map(|v| v / beta1).collect()];
  let mut vs: Vec<Vec<f64>> = Vec::new();
  let mut alphas: Vec<f64> = Vec::new();
  let mut betas: Vec<f64> = Vec::new();
  for k in 0..iterations {
    let mut w = mt(&us[k]);
    if let Some(v) = vs.last() {
      axpy(&mut w, -betas[k - 1], v);
    }
    reorthogonalize(&mut w, &vs);
    let alpha = dot(&w, &w).sqrt();
    if alpha <= EPS * beta1 {
      break;
    }
    for x in &mut w {
      *x /= alpha;
    }
    vs.push(w);
    alphas.push(alpha);
    let mut p = m(&vs[k]);
    axpy(&mut p, -alpha, &us[k]);
    reorthogonalize(&mut p, &us);
    let beta = dot(&p, &p).sqrt();
    betas.push(beta);
    if beta <= EPS * beta1 {
      break;
    }
    for x in &mut p {
      *x /= beta;
    }
    us.push(p);
  }
  let k = vs.len();
  if k == 0 {
    return b.to_vec();
  }

  // The projected problem min ‖B y − β₁ e₁‖² + λ² ‖y‖² with the
  // (k+1) × k lower bidiagonal B.
  let rows = k + 1;
  let mut bm = vec![0.0; rows * k];
  for j in 0..k {
    bm[j * k + j] = alphas[j];
    if j < betas.len() {
      bm[(j + 1) * k + j] = betas[j];
    }
  }
  let (sigma, u, v) = jacobi_svd(&bm, rows, k);
  let c: Vec<f64> = (0..k).map(|j| beta1 * u[j]).collect();
  let outside = (beta1 * beta1 - dot(&c, &c)).max(0.0);
  let smax = sigma.iter().fold(0.0f64, |m, s| m.max(*s));
  let gcv = |lambda: f64| {
    let l2 = lambda * lambda;
    let mut num = outside;
    let mut tr = (rows - k) as f64;
    for j in 0..k {
      let f = l2 / (sigma[j] * sigma[j] + l2);
      num += (f * c[j]).powi(2);
      tr += f;
    }
    num / (tr * tr).max(EPS)
  };
  let lambda = fmin(gcv, 0.0, smax, 1e-4);
  let l2 = lambda * lambda;
  let mut y = vec![0.0; k];
  for j in 0..k {
    let s = sigma[j];
    let d = s * s + l2;
    if d > 0.0 {
      let coef = s * c[j] / d;
      for (r, slot) in y.iter_mut().enumerate() {
        *slot += coef * v[r * k + j];
      }
    }
  }
  let mut x = vec![0.0; b.len()];
  for (j, vj) in vs.iter().enumerate() {
    axpy(&mut x, y[j], vj);
  }
  if preconditioned {
    op.apply(&x, |i| (q(i), 0.0))
  } else {
    x
  }
}

/// Forward differences along every axis (zero at the far edge).
fn gradient(x: &[f64], dims: &[usize]) -> Vec<Vec<f64>> {
  let st = super::strides(dims);
  (0..dims.len())
    .map(|k| {
      (0..x.len())
        .map(|i| {
          let pos = (i / st[k]) % dims[k];
          if pos + 1 < dims[k] {
            x[i + st[k]] - x[i]
          } else {
            0.0
          }
        })
        .collect()
    })
    .collect()
}

/// The adjoint of [`gradient`] (a negative divergence).
fn gradient_adjoint(g: &[Vec<f64>], dims: &[usize]) -> Vec<f64> {
  let st = super::strides(dims);
  let n = g.first().map_or(0, Vec::len);
  let mut out = vec![0.0; n];
  for (k, gk) in g.iter().enumerate() {
    for (i, slot) in out.iter_mut().enumerate() {
      let pos = (i / st[k]) % dims[k];
      if pos > 0 {
        *slot += gk[i - st[k]];
      }
      if pos + 1 < dims[k] {
        *slot -= gk[i];
      }
    }
  }
  out
}

fn total_variation(
  op: &Operator,
  b: &[f64],
  iterations: usize,
  weight: f64,
) -> Vec<f64> {
  let dims = &op.dims;
  let atb = op.adjoint(b);
  let mut x = b.to_vec();
  for _ in 0..iterations {
    // The diffusivity lagged at the current estimate.
    let g = gradient(&x, dims);
    let w: Vec<f64> = (0..x.len())
      .map(|i| {
        let m2: f64 = g.iter().map(|gk| gk[i] * gk[i]).sum();
        1.0 / (m2 + TV_SMOOTHING * TV_SMOOTHING).sqrt()
      })
      .collect();
    let normal = |v: &[f64]| -> Vec<f64> {
      let mut out = op.adjoint(&op.blur(v));
      if weight > 0.0 {
        let gv: Vec<Vec<f64>> = gradient(v, dims)
          .into_iter()
          .map(|gk| gk.iter().zip(&w).map(|(g, w)| g * w).collect())
          .collect();
        axpy(&mut out, weight, &gradient_adjoint(&gv, dims));
      }
      out
    };
    // Conjugate gradients on the normal equations, warm-started at x.
    let nx = normal(&x);
    let mut r: Vec<f64> = atb.iter().zip(&nx).map(|(a, n)| a - n).collect();
    let mut p = r.clone();
    let mut rr = dot(&r, &r);
    for _ in 0..TV_INNER_STEPS {
      if rr <= 0.0 {
        break;
      }
      let np = normal(&p);
      let pnp = dot(&p, &np);
      if pnp <= 0.0 {
        break;
      }
      let alpha = rr / pnp;
      axpy(&mut x, alpha, &p);
      axpy(&mut r, -alpha, &np);
      let rr_new = dot(&r, &r);
      let beta = rr_new / rr;
      rr = rr_new;
      for (p, r) in p.iter_mut().zip(&r) {
        *p = r + beta * *p;
      }
    }
  }
  x
}

#[cfg(test)]
mod tests {
  use super::*;

  fn close(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
  }

  #[test]
  fn fast_transforms_match_the_shared_ones() {
    for dims in [vec![7], vec![8], vec![5, 6], vec![4, 3, 5]] {
      let n: usize = dims.iter().product();
      let x: Vec<f64> = (0..n).map(|i| ((i * 37 % 11) as f64).sin()).collect();
      assert!(close(&dct(&x, &dims), &super::super::dct(&x, &dims)));
      assert!(close(&idct(&x, &dims), &super::super::idct(&x, &dims)));
      assert!(close(&idct(&dct(&x, &dims), &dims), &x));
      let xc: Vec<C> = x.iter().map(|&v| (v, 0.5 * v)).collect();
      for inverse in [false, true] {
        let fast = dft(&xc, &dims, inverse);
        let slow = super::super::dft(&xc, &dims, inverse);
        let flat = |z: Vec<C>| -> Vec<f64> {
          z.into_iter().flat_map(|(a, b)| [a, b]).collect()
        };
        assert!(close(&flat(fast), &flat(slow)));
      }
    }
  }
}
