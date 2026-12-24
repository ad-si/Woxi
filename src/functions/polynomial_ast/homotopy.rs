//! Numeric solution of square polynomial systems by homotopy continuation.
//!
//! A system `f_1 == … == f_n == 0` in `n` unknowns with machine-number
//! coefficients is deformed into the start system `x_i^{d_i} == 1`
//! (`d_i` the total degree of `f_i`), whose `d_1 ⋯ d_n` roots are known,
//! and every one of them is tracked to the target system along
//!
//! ```text
//! H(x, t) = (1 - t) γ g(x) + t f(x),   t: 0 → 1
//! ```
//!
//! With a generic complex `γ` (the "gamma trick") the paths avoid
//! singularities for `t < 1`, so every isolated root of `f` is the end of
//! some path; the remaining paths run off to infinity. This finds all the
//! isolated roots of a square system without eliminating variables, which
//! with machine coefficients grows rounding errors and intermediate
//! expressions out of hand.

/// A complex machine number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cx {
  pub re: f64,
  pub im: f64,
}

impl Cx {
  pub(crate) const fn new(re: f64, im: f64) -> Self {
    Cx { re, im }
  }
  const ZERO: Cx = Cx::new(0.0, 0.0);
  const ONE: Cx = Cx::new(1.0, 0.0);
  fn add(self, o: Cx) -> Cx {
    Cx::new(self.re + o.re, self.im + o.im)
  }
  fn sub(self, o: Cx) -> Cx {
    Cx::new(self.re - o.re, self.im - o.im)
  }
  fn mul(self, o: Cx) -> Cx {
    Cx::new(
      self.re * o.re - self.im * o.im,
      self.re * o.im + self.im * o.re,
    )
  }
  fn scale(self, s: f64) -> Cx {
    Cx::new(self.re * s, self.im * s)
  }
  fn div(self, o: Cx) -> Cx {
    let d = o.re * o.re + o.im * o.im;
    Cx::new(
      (self.re * o.re + self.im * o.im) / d,
      (self.im * o.re - self.re * o.im) / d,
    )
  }
  fn abs(self) -> f64 {
    self.re.hypot(self.im)
  }
  fn powi(self, n: u32) -> Cx {
    let mut result = Cx::ONE;
    let mut base = self;
    let mut e = n;
    while e > 0 {
      if e & 1 == 1 {
        result = result.mul(base);
      }
      base = base.mul(base);
      e >>= 1;
    }
    result
  }
  fn is_finite(self) -> bool {
    self.re.is_finite() && self.im.is_finite()
  }
}

/// A polynomial in `n` unknowns as a list of `(exponents, coefficient)`
/// terms.
#[derive(Clone, Debug)]
pub(crate) struct Poly {
  pub terms: Vec<(Vec<u32>, Cx)>,
}

impl Poly {
  fn degree(&self) -> u32 {
    self
      .terms
      .iter()
      .map(|(e, _)| e.iter().sum::<u32>())
      .max()
      .unwrap_or(0)
  }

  fn eval(&self, x: &[Cx]) -> Cx {
    self.terms.iter().fold(Cx::ZERO, |acc, (exps, c)| {
      let mut term = *c;
      for (xi, &e) in x.iter().zip(exps) {
        if e > 0 {
          term = term.mul(xi.powi(e));
        }
      }
      acc.add(term)
    })
  }

  /// The partial derivatives at `x`.
  fn gradient(&self, x: &[Cx]) -> Vec<Cx> {
    let mut grad = vec![Cx::ZERO; x.len()];
    for (exps, c) in &self.terms {
      for (j, g) in grad.iter_mut().enumerate() {
        if exps[j] == 0 {
          continue;
        }
        let mut term = c.scale(exps[j] as f64);
        for (k, (xk, &e)) in x.iter().zip(exps).enumerate() {
          let e = if k == j { e - 1 } else { e };
          if e > 0 {
            term = term.mul(xk.powi(e));
          }
        }
        *g = g.add(term);
      }
    }
    grad
  }
}

/// Solves `a · x = b` by Gaussian elimination with partial pivoting.
fn solve_linear(mut a: Vec<Vec<Cx>>, mut b: Vec<Cx>) -> Option<Vec<Cx>> {
  let n = b.len();
  for col in 0..n {
    let pivot = (col..n).max_by(|&i, &j| {
      a[i][col]
        .abs()
        .partial_cmp(&a[j][col].abs())
        .unwrap_or(std::cmp::Ordering::Equal)
    })?;
    if a[pivot][col].abs() < 1e-300 || !a[pivot][col].is_finite() {
      return None;
    }
    a.swap(col, pivot);
    b.swap(col, pivot);
    for row in col + 1..n {
      let factor = a[row][col].div(a[col][col]);
      if factor == Cx::ZERO {
        continue;
      }
      for k in col..n {
        let sub = factor.mul(a[col][k]);
        a[row][k] = a[row][k].sub(sub);
      }
      let sub = factor.mul(b[col]);
      b[row] = b[row].sub(sub);
    }
  }
  let mut x = vec![Cx::ZERO; n];
  for row in (0..n).rev() {
    let mut sum = b[row];
    for k in row + 1..n {
      sum = sum.sub(a[row][k].mul(x[k]));
    }
    x[row] = sum.div(a[row][row]);
  }
  x.iter().all(|v| v.is_finite()).then_some(x)
}

fn norm(x: &[Cx]) -> f64 {
  x.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

/// The homotopy between the start system and the target system, in
/// projective coordinates `X = (X_0, X_1, …, X_n)` with `x_i = X_i / X_0`.
///
/// The target and start polynomials are homogenized with `X_0`, and the
/// random linear equation `a · X == 1` picks one representative of each
/// projective point. A path running off to infinity in affine coordinates
/// then stays finite and ends where `X_0` vanishes, which tells it apart
/// from a path ending at a root.
struct Homotopy<'a> {
  /// The homogenized target polynomials, in `n + 1` unknowns.
  target: &'a [Poly],
  degrees: Vec<u32>,
  gamma: Cx,
  patch: Vec<Cx>,
}

impl Homotopy<'_> {
  /// The start polynomial `X_{i+1}^{d_i} - X_0^{d_i}`.
  fn start_value(&self, x: &[Cx], i: usize) -> Cx {
    let d = self.degrees[i];
    x[i + 1].powi(d).sub(x[0].powi(d))
  }

  fn patch_value(&self, x: &[Cx]) -> Cx {
    self
      .patch
      .iter()
      .zip(x)
      .fold(Cx::ZERO, |acc, (a, v)| acc.add(a.mul(*v)))
      .sub(Cx::ONE)
  }

  /// `H(X, t)`.
  fn value(&self, x: &[Cx], t: f64) -> Vec<Cx> {
    let mut out: Vec<Cx> = self
      .target
      .iter()
      .enumerate()
      .map(|(i, f)| {
        let g = self.start_value(x, i);
        self.gamma.mul(g).scale(1.0 - t).add(f.eval(x).scale(t))
      })
      .collect();
    out.push(self.patch_value(x));
    out
  }

  /// `∂H/∂X` at `(X, t)`.
  fn jacobian(&self, x: &[Cx], t: f64) -> Vec<Vec<Cx>> {
    let mut rows: Vec<Vec<Cx>> = self
      .target
      .iter()
      .zip(&self.degrees)
      .enumerate()
      .map(|(i, (f, &d))| {
        let mut row: Vec<Cx> =
          f.gradient(x).into_iter().map(|v| v.scale(t)).collect();
        let weight = self.gamma.scale((1.0 - t) * d as f64);
        row[i + 1] = row[i + 1].add(weight.mul(x[i + 1].powi(d - 1)));
        row[0] = row[0].sub(weight.mul(x[0].powi(d - 1)));
        row
      })
      .collect();
    rows.push(self.patch.clone());
    rows
  }

  /// `dX/dt` along the path through `(X, t)`: `-(∂H/∂X)⁻¹ ∂H/∂t`.
  fn tangent(&self, x: &[Cx], t: f64) -> Option<Vec<Cx>> {
    let mut dt: Vec<Cx> = self
      .target
      .iter()
      .enumerate()
      .map(|(i, f)| {
        let g = self.start_value(x, i);
        f.eval(x).sub(self.gamma.mul(g)).scale(-1.0)
      })
      .collect();
    dt.push(Cx::ZERO);
    solve_linear(self.jacobian(x, t), dt)
  }

  /// Newton's method on `H(·, t)` from `X`; `None` unless it converges
  /// within a few steps.
  fn correct(&self, x: &[Cx], t: f64) -> Option<Vec<Cx>> {
    let mut x = x.to_vec();
    let mut last = f64::INFINITY;
    for _ in 0..4 {
      let rhs: Vec<Cx> = self
        .value(&x, t)
        .into_iter()
        .map(|v| v.scale(-1.0))
        .collect();
      let dx = solve_linear(self.jacobian(&x, t), rhs)?;
      for (xi, d) in x.iter_mut().zip(&dx) {
        *xi = xi.add(*d);
      }
      let size = norm(&dx);
      if size <= 1e-11 * (1.0 + norm(&x)) {
        return Some(x);
      }
      // A correction that does not shrink means the predicted point lay
      // outside Newton's region of convergence.
      if size > 0.5 * last {
        return None;
      }
      last = size;
    }
    (last <= 1e-8 * (1.0 + norm(&x))).then_some(x)
  }

  /// A fourth-order Runge–Kutta step of `dX/dt` from `(X, t)`.
  fn predict(&self, x: &[Cx], t: f64, h: f64) -> Option<Vec<Cx>> {
    let shifted = |x: &[Cx], k: &[Cx], s: f64| -> Vec<Cx> {
      x.iter().zip(k).map(|(a, b)| a.add(b.scale(s))).collect()
    };
    let k1 = self.tangent(x, t)?;
    let k2 = self.tangent(&shifted(x, &k1, h / 2.0), t + h / 2.0)?;
    let k3 = self.tangent(&shifted(x, &k2, h / 2.0), t + h / 2.0)?;
    let k4 = self.tangent(&shifted(x, &k3, h), t + h)?;
    Some(
      (0..x.len())
        .map(|i| {
          let sum =
            k1[i].add(k2[i].scale(2.0)).add(k3[i].scale(2.0)).add(k4[i]);
          x[i].add(sum.scale(h / 6.0))
        })
        .collect(),
    )
  }
}

/// Follows the path from `start` (at `t = 0`) to near `t = 1` and returns
/// its end point in projective coordinates; `None` when the step size
/// collapses well before the end.
fn track(homotopy: &Homotopy, start: Vec<Cx>) -> Option<Vec<Cx>> {
  let mut x = start;
  let mut t = 0.0_f64;
  let mut h = 0.01_f64;
  let mut successes = 0;
  // Paths ending at a singular point converge only slowly as `t → 1`; once
  // this close, the end point is refined against the target directly.
  const END_GAME: f64 = 1e-10;
  for _ in 0..100_000 {
    if 1.0 - t <= END_GAME {
      return Some(x);
    }
    let step = h.min(1.0 - t);
    let next = homotopy
      .predict(&x, t, step)
      .and_then(|p| homotopy.correct(&p, t + step))
      .filter(|p| {
        // A step must not jump between paths: the corrected point stays
        // close to where the path was.
        let moved: Vec<Cx> = p.iter().zip(&x).map(|(a, b)| a.sub(*b)).collect();
        norm(&moved) <= f64::midpoint(1.0, norm(&x)) || step < 1e-6
      });
    if let Some(p) = next {
      x = p;
      t += step;
      successes += 1;
      if successes >= 3 {
        h = (h * 2.0).min(0.05);
        successes = 0;
      }
    } else {
      h /= 2.0;
      successes = 0;
      if h < 1e-15 {
        // Stuck close to the end: hand the point to the refinement.
        return (1.0 - t < 1e-5).then_some(x);
      }
    }
  }
  None
}

/// Newton's method on the target system from `x`. Returns the refined point
/// and whether it converged.
fn refine(target: &[Poly], x: &[Cx]) -> (Vec<Cx>, bool) {
  let mut x = x.to_vec();
  for _ in 0..50 {
    let rhs: Vec<Cx> = target.iter().map(|f| f.eval(&x).scale(-1.0)).collect();
    let jac: Vec<Vec<Cx>> = target.iter().map(|f| f.gradient(&x)).collect();
    let Some(dx) = solve_linear(jac, rhs) else {
      break;
    };
    for (xi, d) in x.iter_mut().zip(&dx) {
      *xi = xi.add(*d);
    }
    if !x.iter().all(|v| v.is_finite()) {
      return (x, false);
    }
    if norm(&dx) <= 1e-15 * (1.0 + norm(&x)) {
      break;
    }
  }
  let ok = residual_is_small(target, &x);
  (x, ok)
}

/// Whether every polynomial nearly vanishes at `x`, measured against the
/// size of its terms there (polynomials scaled to coefficients of at most
/// one).
fn residual_is_small(target: &[Poly], x: &[Cx]) -> bool {
  target.iter().all(|f| {
    let scale = f
      .terms
      .iter()
      .map(|(exps, c)| {
        exps
          .iter()
          .zip(x)
          .fold(c.abs(), |acc, (&e, xi)| acc * xi.abs().powi(e as i32))
      })
      .fold(0.0, f64::max);
    // The coefficients are scaled to at most one, so the scale never
    // drops below that: at a root where every term vanishes (a factor
    // `x` at `x == 0`) the residual is measured absolutely.
    f.eval(x).abs() <= 1e-9 * scale.max(1.0)
  })
}

/// More paths than this and the tracking takes too long.
const MAX_PATHS: u64 = 1024;

/// The isolated roots of a square system, as [`solve_square_system`] finds
/// them.
pub(crate) struct SquareSystemRoots {
  /// Each root once, with negligible real and imaginary parts set to
  /// exactly zero.
  pub roots: Vec<Vec<Cx>>,
  /// Whether several paths ended at what counts as one root. That is a
  /// multiple root or roots too close together to tell apart (a line
  /// nearly tangent to a circle), which continuation cannot decide.
  pub merged: bool,
}

/// All isolated roots of the square system `target` (as many polynomials as
/// unknowns). `None` when the system is not square, too big, or some path
/// could not be followed to its end, so that the result might be
/// incomplete.
pub(crate) fn solve_square_system(
  target: &[Poly],
) -> Option<SquareSystemRoots> {
  let n = target.len();
  if n == 0
    || target
      .iter()
      .any(|f| f.terms.iter().any(|(e, _)| e.len() != n))
  {
    return None;
  }
  // Scale each equation so its largest coefficient is one.
  let target: Vec<Poly> = target
    .iter()
    .map(|f| {
      let big = f.terms.iter().map(|(_, c)| c.abs()).fold(0.0, f64::max);
      Poly {
        terms: f
          .terms
          .iter()
          .filter(|(_, c)| c.abs() > 0.0)
          .map(|(e, c)| (e.clone(), c.scale(1.0 / big)))
          .collect(),
      }
    })
    .collect();
  let degrees: Vec<u32> = target.iter().map(Poly::degree).collect();
  if degrees.contains(&0) {
    return None;
  }
  let paths = degrees
    .iter()
    .try_fold(1_u64, |acc, &d| acc.checked_mul(d as u64))?;
  if paths > MAX_PATHS {
    return None;
  }
  // Homogenize: `X_0` makes up every term's degree to the polynomial's.
  let homogeneous: Vec<Poly> = target
    .iter()
    .zip(&degrees)
    .map(|(f, &d)| Poly {
      terms: f
        .terms
        .iter()
        .map(|(e, c)| {
          let mut exps = Vec::with_capacity(n + 1);
          exps.push(d - e.iter().sum::<u32>());
          exps.extend_from_slice(e);
          (exps, *c)
        })
        .collect(),
    })
    .collect();
  // Fixed "random" constants keep the result reproducible.
  let pseudo_random = |k: usize| {
    let angle = 2.0
      * std::f64::consts::PI
      * (0.618_033_988_749_895 * (k + 3) as f64).fract();
    Cx::new(angle.cos(), angle.sin())
  };
  let homotopy = Homotopy {
    target: &homogeneous,
    degrees: degrees.clone(),
    gamma: Cx::new(0.638_172_518_303_591, 0.769_877_316_528_143),
    patch: (0..=n).map(pseudo_random).collect(),
  };
  let mut found: Vec<Vec<Cx>> = Vec::new();
  let mut merged = false;
  for index in 0..paths {
    // The start point: a tuple of roots of unity, `index` read in mixed
    // radix `degrees`, scaled onto the patch.
    let mut rest = index;
    let mut start: Vec<Cx> = vec![Cx::ONE];
    start.extend(degrees.iter().map(|&d| {
      let k = rest % d as u64;
      rest /= d as u64;
      let angle = 2.0 * std::f64::consts::PI * k as f64 / d as f64;
      Cx::new(angle.cos(), angle.sin())
    }));
    let on_patch = homotopy.patch_value(&start).add(Cx::ONE);
    let start: Vec<Cx> = start.iter().map(|v| v.div(on_patch)).collect();
    let end = track(&homotopy, start)?;
    let size = norm(&end);
    if end[0].abs() <= 1e-12 * size {
      // At infinity.
      continue;
    }
    let affine: Vec<Cx> = end[1..].iter().map(|v| v.div(end[0])).collect();
    let (root, converged) = refine(&target, &affine);
    if !converged {
      // Not a root: the path was still closing in on infinity.
      if end[0].abs() <= 1e-2 * size {
        continue;
      }
      return None;
    }
    let scale = 1.0 + norm(&root);
    let duplicate = found.iter().any(|r| {
      r.iter()
        .zip(&root)
        .all(|(a, b)| a.sub(*b).abs() <= 1e-6 * scale)
    });
    if duplicate {
      merged = true;
    } else {
      found.push(root);
    }
  }
  // Rounding leaves tiny real or imaginary parts where the exact root has
  // none. With them dropped, a real root of a real system is polished once
  // more in real arithmetic, where the rounding of the complex products no
  // longer limits Newton's method.
  let real_system = target
    .iter()
    .all(|f| f.terms.iter().all(|(_, c)| c.im == 0.0));
  for root in &mut found {
    let snap = |root: &mut Vec<Cx>| {
      let tiny = 1e-12 * (1.0 + norm(root));
      for v in root.iter_mut() {
        if v.im.abs() <= tiny {
          v.im = 0.0;
        }
        if v.re.abs() <= tiny {
          v.re = 0.0;
        }
      }
    };
    snap(root);
    if real_system && root.iter().all(|v| v.im == 0.0) {
      let (polished, converged) = refine(&target, root);
      if converged && polished.iter().all(|v| v.im == 0.0) {
        *root = polished;
        snap(root);
      }
    }
  }
  // Real roots first, each group in lexicographic order of the values,
  // where values that differ only by rounding count as equal.
  let compare = |p: f64, q: f64| {
    if (p - q).abs() <= 1e-9 * (1.0 + p.abs().max(q.abs())) {
      std::cmp::Ordering::Equal
    } else {
      p.total_cmp(&q)
    }
  };
  found.sort_by(|a, b| {
    let complex = |r: &[Cx]| r.iter().any(|v| v.im != 0.0);
    complex(a).cmp(&complex(b)).then_with(|| {
      a.iter()
        .zip(b)
        .map(|(p, q)| compare(p.re, q.re).then(compare(p.im, q.im)))
        .find(|o| o.is_ne())
        .unwrap_or(std::cmp::Ordering::Equal)
    })
  });
  Some(SquareSystemRoots {
    roots: found,
    merged,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  fn poly(terms: &[(&[u32], f64)]) -> Poly {
    Poly {
      terms: terms
        .iter()
        .map(|(e, c)| (e.to_vec(), Cx::new(*c, 0.0)))
        .collect(),
    }
  }

  #[test]
  fn paths_ending_at_one_root_are_reported_merged() {
    // (x - 0.3)^2 + 1e-17 == 0, y == x: a conjugate pair 6e-9 apart.
    let system = [
      poly(&[(&[2, 0], 1.0), (&[1, 0], -0.6), (&[0, 0], 0.09 + 1e-17)]),
      poly(&[(&[1, 0], 1.0), (&[0, 1], -1.0)]),
    ];
    let solved = solve_square_system(&system).unwrap();
    assert_eq!(solved.roots.len(), 1);
    assert!(solved.merged);
    // x^2 + y^2 == 1, x == y: two distinct roots.
    let system = [
      poly(&[(&[2, 0], 1.0), (&[0, 2], 1.0), (&[0, 0], -1.0)]),
      poly(&[(&[1, 0], 1.0), (&[0, 1], -1.0)]),
    ];
    assert!(!solve_square_system(&system).unwrap().merged);
  }

  #[test]
  fn circle_and_line() {
    // x^2 + y^2 == 1, x == y
    let system = [
      poly(&[(&[2, 0], 1.0), (&[0, 2], 1.0), (&[0, 0], -1.0)]),
      poly(&[(&[1, 0], 1.0), (&[0, 1], -1.0)]),
    ];
    let roots = solve_square_system(&system).unwrap().roots;
    assert_eq!(roots.len(), 2);
    let r = std::f64::consts::FRAC_1_SQRT_2;
    // Real roots, in ascending order.
    assert!(roots.iter().flatten().all(|v| v.im == 0.0));
    assert!((roots[0][0].re + r).abs() < 1e-14);
    assert!((roots[1][1].re - r).abs() < 1e-14);
  }

  #[test]
  fn complex_roots_and_roots_at_infinity() {
    // x y == 1, x^2 == -1: two complex roots, two paths to infinity.
    let system = [
      poly(&[(&[1, 1], 1.0), (&[0, 0], -1.0)]),
      poly(&[(&[2, 0], 1.0), (&[0, 0], 1.0)]),
    ];
    let roots = solve_square_system(&system).unwrap().roots;
    assert_eq!(roots.len(), 2);
    // Exactly imaginary: the rounding in the real parts is dropped.
    assert_eq!(roots[0][0].re, 0.0);
    assert!((roots[0][0].im + 1.0).abs() < 1e-14);
    assert!((roots[0][1].im - 1.0).abs() < 1e-14);
  }

  #[test]
  fn root_where_every_term_of_an_equation_vanishes() {
    // x (x - y) == 0, x^2 + y^2 == 2: roots (±1, ±1) and (0, ±√2). At
    // x == 0 each term of the first equation vanishes, so its residual
    // has to be judged absolutely.
    let system = [
      Poly {
        terms: vec![
          (vec![2, 0], Cx::new(1.0, 0.0)),
          (vec![1, 1], Cx::new(-1.0, 0.0)),
        ],
      },
      Poly {
        terms: vec![
          (vec![2, 0], Cx::new(1.0, 0.0)),
          (vec![0, 2], Cx::new(1.0, 0.0)),
          (vec![0, 0], Cx::new(-2.0, 0.0)),
        ],
      },
    ];
    let roots = solve_square_system(&system).unwrap().roots;
    let values: Vec<(f64, f64)> =
      roots.iter().map(|r| (r[0].re, r[1].re)).collect();
    let s = std::f64::consts::SQRT_2;
    let expected = [(-1.0, -1.0), (0.0, -s), (0.0, s), (1.0, 1.0)];
    assert_eq!(values.len(), expected.len());
    for ((x, y), (ex, ey)) in values.iter().zip(expected) {
      assert!(
        (x - ex).abs() < 1e-14 && (y - ey).abs() < 1e-14,
        "{values:?}"
      );
    }
  }
}
