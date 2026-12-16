//! The method of lines for `NDSolve` PDE systems first order in time and
//! one-dimensional in space.
//!
//! Every unknown `u_j[t, x]` is sampled on a uniform grid in `x`; spatial
//! derivatives become finite-difference stencils (Fornberg weights, of
//! `"DifferenceOrder"` 4 by default like Wolfram's `"TensorProductGrid"`,
//! centered in the interior and shifted one-sided toward the ends). Each
//! evolution equation may combine the time derivatives of several unknowns
//! linearly, `Σ_j m_ij(x) ∂u_j/∂t == f_i(u, u_x, u_xx, …, t, x)`, so the
//! semi-discrete system is `M y' == F(t, y)` with a block-diagonal mass
//! matrix `M`. A boundary condition replaces the evolution equation of the
//! unknown it constrains at that end of the grid by an algebraic row (`M`
//! row zero), whatever its form: Dirichlet, Neumann, Robin, a flux
//! condition coupling several unknowns. An unknown of second order in `x`
//! without a condition at one end keeps its evolution equation there,
//! discretized one-sidedly (Wolfram's "artificial boundary", announced by
//! `NDSolve::bcart`), and both ends tied together (`u[t, a] == u[t, b]`)
//! make the grid periodic.
//!
//! The resulting index-1 differential-algebraic system is integrated with
//! the stiffly accurate Rodas4 Rosenbrock method of
//! [`super::stiff`] (adaptive steps, a finite-difference Jacobian built
//! from a few colored evaluations), on banded matrices: the state is
//! ordered by grid point, interleaved for a periodic grid so that its
//! wrap-around stencils stay banded too.

use super::stiff::{RODAS_A, RODAS_C, RODAS_CC, RODAS_D, RODAS_GAMMA};
use super::*;

/// Options of `Method -> {"MethodOfLines", "SpatialDiscretization" ->
/// {"TensorProductGrid", …}}` the grid honors.
#[derive(Clone, Default)]
pub(super) struct MolOptions {
  pub min_points: Option<usize>,
  pub max_points: Option<usize>,
  pub difference_order: Option<usize>,
  /// A finite element problem (`Method -> "FiniteElement"`, or written
  /// with `DirichletCondition`/`NeumannValue`), whose piecewise
  /// coefficients of second derivatives are read in flux form.
  pub finite_element: bool,
}

impl MolOptions {
  /// Read the grid options out of `NDSolve`'s trailing option rules.
  pub(super) fn from_rules(opts: &[Expr]) -> Self {
    let mut out = Self::default();
    fn key(e: &Expr) -> String {
      match e {
        Expr::String(s) => s.clone(),
        Expr::Identifier(s) => s.clone(),
        other => expr_to_string(other),
      }
    }
    fn walk(e: &Expr, out: &mut MolOptions) {
      match e {
        Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        } => {
          let as_count = || match replacement.as_ref() {
            Expr::Integer(k) if *k > 1 => Some(*k as usize),
            _ => None,
          };
          match key(pattern).as_str() {
            "MinPoints" => out.min_points = as_count(),
            "MaxPoints" => out.max_points = as_count(),
            "DifferenceOrder" => {
              out.difference_order = as_count().filter(|p| *p <= 8);
            }
            "Method"
              if matches!(replacement.as_ref(), Expr::String(m) if m == "FiniteElement")
                || matches!(replacement.as_ref(), Expr::List(items)
                  if matches!(items.first(), Some(Expr::String(m)) if m == "FiniteElement")) =>
            {
              out.finite_element = true;
            }
            _ => walk(replacement, out),
          }
        }
        Expr::List(items) => items.iter().for_each(|i| walk(i, out)),
        _ => {}
      }
    }
    for o in opts {
      walk(o, &mut out);
    }
    out
  }
}

/// One appearance of an unknown: `Derivative[dt, dx][u_j][t_arg, x_arg]`
/// (orders 0 for the plain call), with the arguments in time/space roles.
struct Occ {
  j: usize,
  dt: usize,
  dx: usize,
  t_arg: Expr,
  x_arg: Expr,
}

/// Every appearance of the unknowns in `expr`; `None` when an unknown is
/// used in any other way (bare, with the wrong arity, as an argument).
fn collect_occurrences(
  expr: &Expr,
  u_names: &[String],
  swap: bool,
  out: &mut Vec<Occ>,
) -> Option<()> {
  for (j, name) in u_names.iter().enumerate() {
    if let Some((dt, dx, t_arg, x_arg)) = match_pde_term_roles(expr, name, swap)
    {
      if expr_references_any(&t_arg, u_names)
        || expr_references_any(&x_arg, u_names)
      {
        return None;
      }
      out.push(Occ {
        j,
        dt,
        dx,
        t_arg,
        x_arg,
      });
      return Some(());
    }
  }
  match expr {
    Expr::Identifier(n) if u_names.contains(n) => return None,
    Expr::FunctionCall { name, .. } if u_names.contains(name) => return None,
    _ => {}
  }
  for c in expr_children(expr) {
    collect_occurrences(c, u_names, swap, out)?;
  }
  Some(())
}

/// Replace every appearance of an unknown by its placeholder: the time
/// derivative `Derivative[1, 0][u_j]` by `NDSolve$T{j}`, the `k`-th space
/// derivative (`k == 0` the value) by `NDSolve$D{k}U{j}`.
fn placeholderize(expr: &Expr, u_names: &[String], swap: bool) -> Expr {
  for (j, name) in u_names.iter().enumerate() {
    if let Some((dt, dx, _, _)) = match_pde_term_roles(expr, name, swap) {
      return Expr::Identifier(if dt == 1 {
        format!("NDSolve$T{j}")
      } else {
        format!("NDSolve$D{dx}U{j}")
      });
    }
  }
  map_children(expr, &|c| placeholderize(c, u_names, swap))
}

/// A maximum matching of the left vertices (`adj[l]` lists the right
/// vertices `l` may take) into `0..n_right`, by augmenting paths.
fn bipartite_match(adj: &[Vec<usize>], n_right: usize) -> Vec<Option<usize>> {
  fn augment(
    l: usize,
    adj: &[Vec<usize>],
    seen: &mut [bool],
    right_of: &mut [Option<usize>],
  ) -> bool {
    for &r in &adj[l] {
      if seen[r] {
        continue;
      }
      seen[r] = true;
      if right_of[r].is_none_or(|l2| augment(l2, adj, seen, right_of)) {
        right_of[r] = Some(l);
        return true;
      }
    }
    false
  }
  let mut right_of: Vec<Option<usize>> = vec![None; n_right];
  for l in 0..adj.len() {
    let mut seen = vec![false; n_right];
    augment(l, adj, &mut seen, &mut right_of);
  }
  let mut left_to = vec![None; adj.len()];
  for (r, l) in right_of.iter().enumerate() {
    if let Some(l) = l {
      left_to[*l] = Some(r);
    }
  }
  left_to
}

/// Fornberg's finite-difference weights for the `m`-th derivative at `z`
/// from the values at the nodes `xs`.
pub(super) fn fd_weights(z: f64, xs: &[f64], m: usize) -> Vec<f64> {
  let n = xs.len();
  let mut c = vec![vec![0.0; m + 1]; n];
  let mut c1 = 1.0;
  let mut c4 = xs[0] - z;
  c[0][0] = 1.0;
  for i in 1..n {
    let mn = i.min(m);
    let mut c2 = 1.0;
    let c5 = c4;
    c4 = xs[i] - z;
    for j in 0..i {
      let c3 = xs[i] - xs[j];
      c2 *= c3;
      if j == i - 1 {
        for k in (1..=mn).rev() {
          c[i][k] = c1 * (k as f64 * c[i - 1][k - 1] - c5 * c[i - 1][k]) / c2;
        }
        c[i][0] = -c1 * c5 * c[i - 1][0] / c2;
      }
      for k in (1..=mn).rev() {
        c[j][k] = (c4 * c[j][k] - k as f64 * c[j][k - 1]) / c3;
      }
      c[j][0] = c4 * c[j][0] / c3;
    }
    c1 = c2;
  }
  c.iter().map(|row| row[m]).collect()
}

/// A square banded matrix with `kl` sub- and `ku` super-diagonals, stored
/// by rows with room for the fill-in of partial pivoting, and its LU
/// factorization in place (LINPACK `dgbfa`/`dgbsl` order of operations).
#[derive(Clone)]
pub(super) struct Band {
  n: usize,
  kl: usize,
  ku: usize,
  ld: usize,
  a: Vec<f64>,
  piv: Vec<usize>,
}

impl Band {
  pub(super) fn new(n: usize, kl: usize, ku: usize) -> Self {
    let ld = 2 * kl + ku + 1;
    Self {
      n,
      kl,
      ku,
      ld,
      a: vec![0.0; n * ld],
      piv: vec![0; n],
    }
  }

  fn at(&self, i: usize, j: usize) -> usize {
    i * self.ld + (j + self.kl - i)
  }

  fn get(&self, i: usize, j: usize) -> f64 {
    self.a[self.at(i, j)]
  }

  /// Negate every entry in place.
  pub(super) fn negate(&mut self) {
    for v in &mut self.a {
      *v = -*v;
    }
  }

  /// Zero every entry of row `i`.
  pub(super) fn clear_row(&mut self, i: usize) {
    let lo = i.saturating_sub(self.kl);
    let hi = (i + self.ku).min(self.n - 1);
    for j in lo..=hi {
      let k = self.at(i, j);
      self.a[k] = 0.0;
    }
  }

  pub(super) fn add(&mut self, i: usize, j: usize, v: f64) {
    let k = self.at(i, j);
    self.a[k] += v;
  }

  pub(super) fn factor(&mut self) -> bool {
    let n = self.n;
    for k in 0..n {
      let last = (k + self.kl).min(n - 1);
      let mut p = k;
      let mut best = self.get(k, k).abs();
      for i in k + 1..=last {
        let v = self.get(i, k).abs();
        if v > best {
          best = v;
          p = i;
        }
      }
      if best == 0.0 || !best.is_finite() {
        return false;
      }
      self.piv[k] = p;
      let right = (k + self.kl + self.ku).min(n - 1);
      if p != k {
        for j in k..=right {
          let (a, b) = (self.at(k, j), self.at(p, j));
          self.a.swap(a, b);
        }
      }
      let pivot = self.get(k, k);
      for i in k + 1..=last {
        let l = self.get(i, k) / pivot;
        let ik = self.at(i, k);
        self.a[ik] = l;
        if l != 0.0 {
          for j in k + 1..=right {
            let kj = self.get(k, j);
            if kj != 0.0 {
              let ij = self.at(i, j);
              self.a[ij] -= l * kj;
            }
          }
        }
      }
    }
    true
  }

  pub(super) fn solve(&self, b: &mut [f64]) {
    let n = self.n;
    for k in 0..n {
      let p = self.piv[k];
      if p != k {
        b.swap(k, p);
      }
      let bk = b[k];
      if bk != 0.0 {
        for i in k + 1..=(k + self.kl).min(n - 1) {
          b[i] -= self.get(i, k) * bk;
        }
      }
    }
    for k in (0..n).rev() {
      let mut s = b[k];
      for j in k + 1..=(k + self.kl + self.ku).min(n - 1) {
        s -= self.get(k, j) * b[j];
      }
      b[k] = s / self.get(k, k);
    }
  }
}

/// The finite-difference stencil of one derivative order at one grid
/// point: grid indices and weights.
struct Stencil {
  idx: Vec<usize>,
  w: Vec<f64>,
}

/// What one row of the semi-discrete system evaluates at its grid point.
#[derive(Clone, Copy)]
enum RowKind {
  /// The evolution equation with this index.
  Evolution(usize),
  /// The boundary condition with this index (an algebraic row).
  Boundary(usize),
  /// The zero natural flux of this unknown's evolution equation (finite
  /// element semantics of an end without a condition).
  NaturalFlux(usize),
}

/// The discretized system, ready for the integrator.
struct MolSystem {
  n: usize,
  n_pts: usize,
  periodic: bool,
  xs: Vec<f64>,
  /// Highest space-derivative order the rows read.
  k_max: usize,
  /// `stencils[k - 1][g]`: the `k`-th derivative at grid point `g`.
  stencils: Vec<Vec<Stencil>>,
  /// Compiled row functions over `[D{k}U{j}…, t, x]`.
  evolution_fns: Vec<NumFn>,
  boundary_fns: Vec<NumFn>,
  natural_fns: Vec<NumFn>,
  /// `rows[g][s]`: what row `s` of grid point `g` evaluates.
  rows: Vec<Vec<RowKind>>,
  /// `mass[g][s][j]`: the coefficient of `∂u_j/∂t` in row `s` at `g`.
  mass: Vec<Vec<Vec<f64>>>,
  /// Mass coefficients compiled over `[t, x]`, when they vary in time:
  /// `(evolution equation, unknown, coefficient)`.
  mass_t: Vec<(usize, usize, NumFn)>,
  /// Grid points sitting on a near-singularity of a row coefficient (see
  /// [`singular_points`]): their evolution rows average the coefficients
  /// over the point's cell instead of reading them at the point itself.
  singular: Vec<bool>,
  /// `flux_form[e]`: the unknowns whose second derivative evolution
  /// equation `e` multiplies by a piecewise coefficient, with that
  /// coefficient's per-point [`FluxForm`].
  flux_form: Vec<Vec<(usize, Vec<FluxForm>)>>,
}

/// A piecewise coefficient `c(x)` of `u_xx` at one grid point, read the way
/// the finite element method reads it: `c u_xx == (c u_x)_x - c' u_x` with
/// `c'` the derivative away from the jumps, so the flux `c u_x` stays
/// continuous across a jump of `c`.
#[derive(Clone, Copy)]
struct FluxForm {
  /// `c` at the point.
  c: f64,
  /// `c'` (the piecewise derivative) at the point.
  dc: f64,
  /// The effective coefficients of the faces to the previous and the next
  /// point: the harmonic mean `h / ∫ dx / c` over the interval.
  k_lo: f64,
  k_hi: f64,
  /// `(c, c')` at the middles of the half-cells below and above the
  /// point, when `c` jumps between them: the point then sits on an
  /// interface, and its row is the mean of the row read on either side.
  halves: Option<[(f64, f64); 2]>,
}

impl MolSystem {
  /// The state index of grid point `g`'s first unknown. A periodic grid
  /// interleaves its two halves (0, N-1, 1, N-2, …) so that every stencil,
  /// wrap-around included, stays within a narrow band.
  fn pos(&self, g: usize) -> usize {
    let p = if !self.periodic || 2 * g < self.n_pts {
      if self.periodic { 2 * g } else { g }
    } else {
      2 * (self.n_pts - 1 - g) + 1
    };
    p * self.n
  }

  /// `F(t, y)`, the right-hand sides of all rows.
  fn residual(&self, t: f64, y: &[f64]) -> Result<Vec<f64>, InterpreterError> {
    let n = self.n;
    let n_vars = (self.k_max + 1) * n + 2;
    let mut out = vec![0.0; y.len()];
    let mut vars = vec![0.0; n_vars];
    for g in 0..self.n_pts {
      let base = self.pos(g);
      vars[..n].copy_from_slice(&y[base..base + n]);
      for k in 1..=self.k_max {
        let st = &self.stencils[k - 1][g];
        for j in 0..n {
          let mut s = 0.0;
          for (&gi, &w) in st.idx.iter().zip(&st.w) {
            s += w * y[self.pos(gi) + j];
          }
          vars[k * n + j] = s;
        }
      }
      vars[n_vars - 2] = t;
      vars[n_vars - 1] = self.xs[g];
      for s in 0..n {
        out[base + s] = match self.rows[g][s] {
          RowKind::Evolution(e) if self.singular[g] => {
            // Two-point Gauss quadrature over the cell around the point.
            let half = cell_gauss_offset(&self.xs, g);
            let mut sum = 0.0;
            for off in [-half, half] {
              vars[n_vars - 1] = self.xs[g] + off;
              sum += self.evolution_fns[e].eval(&vars)?;
            }
            vars[n_vars - 1] = self.xs[g];
            sum / 2.0
          }
          RowKind::Evolution(e) => {
            let f = &self.evolution_fns[e];
            if self.flux_form[e]
              .iter()
              .any(|(_, fs)| fs[g].halves.is_some())
            {
              out[base + s] = self.interface_row(e, g, y, &vars)?;
              continue;
            }
            let flux_vars;
            let vars = if self.flux_form[e].is_empty() {
              &vars
            } else {
              flux_vars = self.flux_form_vars(e, g, y, &vars, None);
              &flux_vars
            };
            let v = f.eval(vars)?;
            if v.is_finite() {
              v
            } else {
              self.removable_limit(f, g, vars)?
            }
          }
          RowKind::Boundary(b) => self.boundary_fns[b].eval(&vars)?,
          RowKind::NaturalFlux(j) => self.natural_fns[j].eval(&vars)?,
        };
      }
    }
    Ok(out)
  }

  /// `vars` with the first and second derivatives of the unknowns whose
  /// `u_xx` evolution equation `e` multiplies by a piecewise coefficient
  /// replaced by their flux forms — `u_x` the mean face flux over `c`,
  /// `u_xx` `((c u_x)_x - c' u_x) / c` — from three-point differences, at
  /// interior points where the coefficient does not vanish.
  fn flux_form_vars(
    &self,
    e: usize,
    g: usize,
    y: &[f64],
    vars: &[f64],
    half: Option<usize>,
  ) -> Vec<f64> {
    let mut out = vars.to_vec();
    if g == 0 || g + 1 >= self.n_pts {
      return out;
    }
    let n = self.n;
    let h = self.xs[g + 1] - self.xs[g];
    for (j, forms) in &self.flux_form[e] {
      let mut ff = forms[g];
      // On one side of an interface, the coefficient of that side.
      if let Some((c, dc)) = half.and_then(|k| ff.halves.map(|hs| hs[k])) {
        ff.c = c;
        ff.dc = dc;
      }
      if ff.c == 0.0 || !ff.c.is_finite() {
        continue;
      }
      let (lo, mid, hi) = (
        y[self.pos(g - 1) + j],
        y[self.pos(g) + j],
        y[self.pos(g + 1) + j],
      );
      let (flux_lo, flux_hi) =
        (ff.k_lo * (mid - lo) / h, ff.k_hi * (hi - mid) / h);
      // The flux is continuous, so the slope at the point is the mean
      // flux over the point's own coefficient (a central difference would
      // read the far steeper slope across a jump).
      let slope = (flux_lo + flux_hi) / (2.0 * ff.c);
      out[n + j] = slope;
      out[2 * n + j] = ((flux_hi - flux_lo) / h - ff.dc * slope) / ff.c;
    }
    out
  }

  /// Evolution row `e` at grid point `g` on a jump of a piecewise `u_xx`
  /// coefficient. As the finite element method integrates a row over the
  /// point's cell, the row is read at the middle of each half-cell, with
  /// that side's coefficient (and every other piecewise factor, such as a
  /// source confined to one material, taken on that side too), and the
  /// two are weighted by the half-cells' lengths. Reading it at the point
  /// alone would put one side's source over the whole cell, an error that
  /// only shrinks linearly with the grid spacing.
  fn interface_row(
    &self,
    e: usize,
    g: usize,
    y: &[f64],
    vars: &[f64],
  ) -> Result<f64, InterpreterError> {
    let f = &self.evolution_fns[e];
    let x = self.xs[g];
    let x_index = vars.len() - 1;
    let (h_lo, h_hi) = (x - self.xs[g - 1], self.xs[g + 1] - x);
    let mut sum = 0.0;
    for (k, (offset, weight)) in [(-h_lo / 4.0, h_lo), (h_hi / 4.0, h_hi)]
      .into_iter()
      .enumerate()
    {
      let mut side = self.flux_form_vars(e, g, y, vars, Some(k));
      side[x_index] = x + offset;
      let v = f.eval(&side)?;
      let v = if v.is_finite() {
        v
      } else {
        self.removable_limit(f, g, &side)?
      };
      sum += weight * v;
    }
    Ok(sum / (h_lo + h_hi))
  }

  /// A row with a removable singularity at grid point `g` (the `u_x / x`
  /// of a radial Laplacian `(1/x) ∂x(x ∂x u)` at `x == 0`): the mean of
  /// the row at `x ± δ`, with the derivative values carried there by
  /// their Taylor expansion. The `1/δ` parts of the two sides cancel, and
  /// `u_x / x` tends to `u_xx` as it should.
  fn removable_limit(
    &self,
    f: &NumFn,
    g: usize,
    vars: &[f64],
  ) -> Result<f64, InterpreterError> {
    let (n, n_vars) = (self.n, vars.len());
    let x = self.xs[g];
    let h = if g + 1 < self.n_pts {
      self.xs[g + 1] - x
    } else {
      x - self.xs[g - 1]
    };
    let delta = 1e-4 * h.abs();
    let mut sum = 0.0;
    for sign in [-1.0, 1.0] {
      let d = sign * delta;
      let mut shifted = vars.to_vec();
      for k in 0..self.k_max {
        for j in 0..n {
          shifted[k * n + j] += d * vars[(k + 1) * n + j];
        }
      }
      shifted[n_vars - 1] = x + d;
      sum += f.eval(&shifted)?;
    }
    Ok(sum / 2.0)
  }

  /// Refresh the time-dependent mass coefficients for time `t`.
  fn update_mass(&mut self, t: f64) -> Result<(), InterpreterError> {
    if self.mass_t.is_empty() {
      return Ok(());
    }
    for g in 0..self.n_pts {
      for s in 0..self.n {
        if let RowKind::Evolution(e) = self.rows[g][s] {
          for (e2, j, f) in &self.mass_t {
            if *e2 == e {
              self.mass[g][s][*j] = f.eval(&[t, self.xs[g]])?;
            }
          }
        }
      }
    }
    Ok(())
  }

  /// The grid points whose rows read grid point `g`'s values.
  fn readers(&self) -> Vec<Vec<usize>> {
    let mut readers: Vec<Vec<usize>> =
      (0..self.n_pts).map(|g| vec![g]).collect();
    for k in 1..=self.k_max {
      for (g, st) in self.stencils[k - 1].iter().enumerate() {
        for &gi in &st.idx {
          if !readers[gi].contains(&g) {
            readers[gi].push(g);
          }
        }
      }
    }
    readers
  }
}

/// The offset of the two Gauss points of grid point `g`'s cell (half a
/// spacing to either side) from the point: `h / (2√3)`.
fn cell_gauss_offset(xs: &[f64], g: usize) -> f64 {
  let h = if g + 1 < xs.len() {
    xs[g + 1] - xs[g]
  } else {
    xs[g] - xs[g - 1]
  };
  h / (2.0 * 3.0_f64.sqrt())
}

/// A stationary field row that is not finite at grid point `i` (the
/// `u_r / r` of a radial Laplacian `(1/r) ∂r(r ∂r u)` written on a domain
/// symmetric about `r == 0`, with a grid point on the axis): the mean of the
/// row at `±δ` along the first axis where that gives a finite value, the
/// derivatives carried there by their Taylor expansion. The `1/δ` parts of
/// the two sides cancel, so `u_r / r` tends to `u_rr` as it should. `vars`
/// holds the derivatives `D{d0}x{d1}U{j}` at index `(d0 * 3 + d1) * n + j`
/// followed by the two coordinates. A row singular along both axes stays
/// non-finite.
fn stationary_removable_limit(
  f: &NumFn,
  vars: &[f64],
  n: usize,
  coords: &[Vec<f64>; 2],
  i: [usize; 2],
) -> Result<f64, InterpreterError> {
  let idx = |d0: usize, d1: usize, j: usize| (d0 * 3 + d1) * n + j;
  let mut last = f64::NAN;
  for axis in [1, 0] {
    let xs = &coords[axis];
    if xs.len() < 2 {
      continue;
    }
    let g = i[axis];
    let h = if g + 1 < xs.len() {
      xs[g + 1] - xs[g]
    } else {
      xs[g] - xs[g - 1]
    };
    let delta = 1e-4 * h.abs();
    let mut sum = 0.0;
    for sign in [-1.0, 1.0] {
      let d = sign * delta;
      let mut shifted = vars.to_vec();
      for d0 in 0..=2 {
        for d1 in 0..=2 {
          let next = if axis == 0 {
            (d0 < 2).then(|| idx(d0 + 1, d1, 0))
          } else {
            (d1 < 2).then(|| idx(d0, d1 + 1, 0))
          };
          if let Some(next) = next {
            for j in 0..n {
              shifted[idx(d0, d1, j)] += d * vars[next + j];
            }
          }
        }
      }
      shifted[9 * n + axis] = xs[g] + d;
      sum += f.eval(&shifted)?;
    }
    last = sum / 2.0;
    if last.is_finite() {
      return Ok(last);
    }
  }
  Ok(last)
}

/// The response of a compiled row to each of its first `n_inputs` inputs
/// alone, the others zero: the coefficients of a linear row. `fixed` sets
/// the remaining inputs (the coordinates).
fn row_coefficients(f: &NumFn, n_inputs: usize, fixed: &[f64]) -> Vec<f64> {
  let mut vars = vec![0.0; n_inputs];
  vars.extend_from_slice(fixed);
  let base = f.eval(&vars).unwrap_or(f64::NAN);
  (0..n_inputs)
    .map(|i| {
      vars[i] = 1.0;
      let v = f.eval(&vars).unwrap_or(f64::NAN) - base;
      vars[i] = 0.0;
      v
    })
    .collect()
}

/// The interior grid points at which a row coefficient is (nearly)
/// singular: a pole like the `1/(r + 10^-6)` of a radial operator written
/// on a symmetric domain lands right on a grid point, where reading the
/// coefficient gives a value many times that of both neighbors and wrecks
/// the solution. `at[g]` holds the coefficients at point `g`; a point is
/// singular when one of them is more than 50 times both neighbors' there
/// (all finite). An exact pole (`1/r` at `r == 0`) is a removable
/// singularity that takes its limit instead, so it is left alone. Such points take the cell average of the
/// coefficients, as the quadrature of a finite element method would.
fn spiking_points(at: &[Vec<f64>]) -> Vec<bool> {
  let mut flags = vec![false; at.len()];
  for g in 1..at.len().saturating_sub(1) {
    flags[g] = (0..at[g].len()).any(|i| {
      let (c, l, r) = (at[g][i], at[g - 1][i], at[g + 1][i]);
      l.is_finite()
        && r.is_finite()
        && c.is_finite()
        && c.abs() > 50.0 * l.abs().max(r.abs()).max(1e-300)
    });
  }
  flags
}

/// The grid points of a method-of-lines system whose evolution rows have a
/// singular coefficient there (see [`spiking_points`]).
fn singular_points(sys: &MolSystem, t0: f64) -> Vec<bool> {
  let n_inputs = (sys.k_max + 1) * sys.n;
  let mut flags = vec![false; sys.n_pts];
  if sys.periodic {
    return flags;
  }
  for f in &sys.evolution_fns {
    let at: Vec<Vec<f64>> = sys
      .xs
      .iter()
      .map(|&x| row_coefficients(f, n_inputs, &[t0, x]))
      .collect();
    for (flag, s) in flags.iter_mut().zip(spiking_points(&at)) {
      *flag |= s;
    }
  }
  flags
}

/// The Jacobian's sparsity: column groups whose grid points no row reads
/// together, and the band widths of the interleaved state.
struct JacobianPlan {
  readers: Vec<Vec<usize>>,
  groups: Vec<Vec<usize>>,
  kl: usize,
  ku: usize,
}

fn jacobian_plan(sys: &MolSystem) -> JacobianPlan {
  let readers = sys.readers();
  let mut groups: Vec<Vec<usize>> = Vec::new();
  let mut taken: Vec<Vec<bool>> = Vec::new();
  for g in 0..sys.n_pts {
    let slot = taken
      .iter()
      .position(|rows| readers[g].iter().all(|&r| !rows[r]));
    let slot = slot.unwrap_or_else(|| {
      groups.push(Vec::new());
      taken.push(vec![false; sys.n_pts]);
      groups.len() - 1
    });
    groups[slot].push(g);
    for &r in &readers[g] {
      taken[slot][r] = true;
    }
  }
  let (mut kl, mut ku) = (0usize, 0usize);
  for (g, rs) in readers.iter().enumerate() {
    let col = sys.pos(g);
    for &r in rs {
      let row = sys.pos(r);
      if col > row {
        ku = ku.max(col - row);
      } else {
        kl = kl.max(row - col);
      }
    }
  }
  JacobianPlan {
    readers,
    groups,
    kl: kl + sys.n - 1,
    ku: ku + sys.n - 1,
  }
}

/// `W = M / (h γ) - J` in banded form, with `J = ∂F/∂y` by forward
/// differences over the column groups (all unknowns of a group's points at
/// once, one unknown at a time).
fn assemble_jacobian(
  sys: &MolSystem,
  plan: &JacobianPlan,
  t: f64,
  y: &[f64],
  f0: &[f64],
) -> Result<Option<Band>, InterpreterError> {
  let n = sys.n;
  let total = y.len();
  let mut jac = Band::new(total, plan.kl, plan.ku);
  let mut probe = y.to_vec();
  for group in &plan.groups {
    for j in 0..n {
      let deltas: Vec<f64> = group
        .iter()
        .map(|&g| f64::EPSILON.sqrt() * y[sys.pos(g) + j].abs().max(1e-5))
        .collect();
      for (&g, d) in group.iter().zip(&deltas) {
        probe[sys.pos(g) + j] += d;
      }
      let fp = sys.residual(t, &probe)?;
      for (&g, d) in group.iter().zip(&deltas) {
        let col = sys.pos(g) + j;
        probe[col] = y[col];
        for &r in &plan.readers[g] {
          let rb = sys.pos(r);
          for s in 0..n {
            let v = (fp[rb + s] - f0[rb + s]) / d;
            if !v.is_finite() {
              return Ok(None);
            }
            if v != 0.0 {
              jac.add(rb + s, col, v);
            }
          }
        }
      }
    }
  }
  Ok(Some(jac))
}

/// `-J + c M` as a fresh banded matrix.
fn shifted_matrix(sys: &MolSystem, jac: &Band, c: f64) -> Band {
  let mut w = Band::new(jac.n, jac.kl, jac.ku);
  for (dst, src) in w.a.iter_mut().zip(&jac.a) {
    *dst = -src;
  }
  if c != 0.0 {
    for g in 0..sys.n_pts {
      let b = sys.pos(g);
      for s in 0..sys.n {
        for j in 0..sys.n {
          let m = sys.mass[g][s][j];
          if m != 0.0 {
            w.add(b + s, b + j, c * m);
          }
        }
      }
    }
  }
  w
}

fn mass_times(sys: &MolSystem, v: &[f64]) -> Vec<f64> {
  let mut out = vec![0.0; v.len()];
  for g in 0..sys.n_pts {
    let b = sys.pos(g);
    for s in 0..sys.n {
      let mut acc = 0.0;
      for j in 0..sys.n {
        acc += sys.mass[g][s][j] * v[b + j];
      }
      out[b + s] = acc;
    }
  }
  out
}

/// Whether row `(g, s)` is algebraic (its mass row is zero).
fn is_algebraic(sys: &MolSystem, g: usize, s: usize) -> bool {
  sys.mass[g][s].iter().all(|m| *m == 0.0)
}

/// Make the initial state satisfy the algebraic rows (boundary conditions
/// the initial profile does not meet) by Newton iterations on the
/// algebraic rows' own unknowns, the differential values held fixed.
fn consistent_initial_state(
  sys: &MolSystem,
  plan: &JacobianPlan,
  t0: f64,
  y: &mut [f64],
) -> Result<bool, InterpreterError> {
  let alg: Vec<usize> = (0..sys.n_pts)
    .flat_map(|g| (0..sys.n).map(move |s| (g, s)))
    .filter(|&(g, s)| is_algebraic(sys, g, s))
    .map(|(g, s)| sys.pos(g) + s)
    .collect();
  if alg.is_empty() {
    return Ok(true);
  }
  let mut is_alg = vec![false; y.len()];
  for &i in &alg {
    is_alg[i] = true;
  }
  for _ in 0..20 {
    let f = sys.residual(t0, y)?;
    let worst = alg.iter().map(|&i| f[i].abs()).fold(0.0_f64, f64::max);
    let scale = y.iter().map(|v| v.abs()).fold(1e-300_f64, f64::max);
    if worst <= 1e-12 * scale.max(1.0) {
      return Ok(true);
    }
    let Some(jac) = assemble_jacobian(sys, plan, t0, y, &f)? else {
      return Ok(false);
    };
    // Rows of differential components become identity rows (no change).
    let mut a = Band::new(jac.n, jac.kl, jac.ku);
    for i in 0..jac.n {
      if is_alg[i] {
        let lo = i.saturating_sub(jac.kl);
        let hi = (i + jac.ku).min(jac.n - 1);
        for j in lo..=hi {
          if is_alg[j] {
            a.add(i, j, jac.get(i, j));
          }
        }
      } else {
        a.add(i, i, 1.0);
      }
    }
    if !a.factor() {
      return Ok(false);
    }
    let mut rhs: Vec<f64> = (0..y.len())
      .map(|i| if is_alg[i] { -f[i] } else { 0.0 })
      .collect();
    a.solve(&mut rhs);
    for i in 0..y.len() {
      if is_alg[i] {
        y[i] += rhs[i];
      }
    }
  }
  Ok(true)
}

/// Integrate `M y' = F(t, y)` from `t0` to `t1` by Rodas4 steps. Returns
/// the accepted `(t, y)` points (starting at `t0`), or `None` when the
/// integration fails.
fn integrate(
  sys: &mut MolSystem,
  plan: &JacobianPlan,
  y0: Vec<f64>,
  t0: f64,
  t1: f64,
) -> Result<Option<Vec<(f64, Vec<f64>)>>, InterpreterError> {
  const RTOL: f64 = 1e-6;
  const MAX_STEPS: usize = 20_000;
  let span = t1 - t0;
  let n_state = y0.len();
  // Absolute tolerances from each unknown's own scale.
  fn unknown_scale(sys: &MolSystem, y: &[f64], j: usize) -> f64 {
    (0..sys.n_pts)
      .map(|g| y[sys.pos(g) + j].abs())
      .fold(0.0_f64, f64::max)
  }
  let global = (0..sys.n)
    .map(|j| unknown_scale(sys, &y0, j))
    .fold(0.0_f64, f64::max)
    .max(1e-12);
  let mut scales: Vec<f64> = (0..sys.n)
    .map(|j| unknown_scale(sys, &y0, j).max(1e-3 * global))
    .collect();
  let mut atol = vec![0.0; n_state];
  let fill_atol = |atol: &mut [f64], scales: &[f64], sys: &MolSystem| {
    for g in 0..sys.n_pts {
      for j in 0..sys.n {
        atol[sys.pos(g) + j] = RTOL * scales[j];
      }
    }
  };
  fill_atol(&mut atol, &scales, sys);

  let h_max = span / 100.0;
  let h_min = 16.0 * f64::EPSILON * t0.abs().max(t1.abs()).max(span);
  let mut h = (span * 1e-6).max(h_min * 4.0);
  let mut t = t0;
  let mut y = y0;
  sys.update_mass(t)?;
  let mut f0 = sys.residual(t, &y)?;
  let mut points = vec![(t, y.clone())];
  let mut steps = 0usize;
  let mut failures = 0usize;
  while t1 - t > h_min {
    steps += 1;
    if steps > MAX_STEPS {
      return Ok(None);
    }
    h = h.min(h_max).min(t1 - t);
    let Some(jac) = assemble_jacobian(sys, plan, t, &y, &f0)? else {
      return Ok(None);
    };
    let dt = f64::EPSILON.sqrt() * t.abs().max(h);
    let ft: Vec<f64> = sys
      .residual(t + dt, &y)?
      .iter()
      .zip(&f0)
      .map(|(a, b)| (a - b) / dt)
      .collect();
    let mut w = shifted_matrix(sys, &jac, 1.0 / (h * RODAS_GAMMA));
    if !w.factor() {
      h /= 2.0;
      if h < h_min {
        return Ok(None);
      }
      continue;
    }
    let mut ks: Vec<Vec<f64>> = Vec::with_capacity(6);
    let mut u = y.clone();
    let mut bad = false;
    for stage in 0..6 {
      let (fu, tcoef) = if stage == 0 {
        (f0.clone(), RODAS_D[0])
      } else {
        if stage <= 4 {
          u.clone_from(&y);
          for (k, kv) in ks.iter().enumerate() {
            let a = RODAS_A[stage - 1][k];
            if a != 0.0 {
              for i in 0..n_state {
                u[i] += a * kv[i];
              }
            }
          }
        } else {
          for i in 0..n_state {
            u[i] += ks[stage - 1][i];
          }
        }
        let tc = if stage <= 3 { RODAS_C[stage - 1] } else { 1.0 };
        let fu = sys.residual(t + tc * h, &u)?;
        (fu, if stage <= 3 { RODAS_D[stage] } else { 0.0 })
      };
      let mut rhs: Vec<f64> =
        fu.iter().zip(&ft).map(|(a, b)| a + h * tcoef * b).collect();
      if stage > 0 {
        let mut comb = vec![0.0; n_state];
        for (k, kv) in ks.iter().enumerate() {
          let c = RODAS_CC[stage - 1][k] / h;
          if c != 0.0 {
            for i in 0..n_state {
              comb[i] += c * kv[i];
            }
          }
        }
        for (r, m) in rhs.iter_mut().zip(mass_times(sys, &comb)) {
          *r += m;
        }
      }
      if rhs.iter().any(|v| !v.is_finite()) {
        bad = true;
        break;
      }
      w.solve(&mut rhs);
      ks.push(rhs);
    }
    if bad {
      failures += 1;
      if failures > 30 {
        return Ok(None);
      }
      h /= 4.0;
      continue;
    }
    let y_new: Vec<f64> = (0..n_state).map(|i| u[i] + ks[5][i]).collect();
    let error = ((0..n_state)
      .map(|i| {
        let e = ks[5][i] / (atol[i] + RTOL * y[i].abs().max(y_new[i].abs()));
        e * e
      })
      .sum::<f64>()
      / n_state as f64)
      .sqrt();
    if !error.is_finite() {
      h /= 4.0;
      if h < h_min {
        return Ok(None);
      }
      continue;
    }
    let factor = (0.9 * error.powf(-0.25)).clamp(0.2, 6.0);
    if error > 1.0 {
      h *= factor;
      if h < h_min {
        return Ok(None);
      }
      continue;
    }
    t = if t1 - (t + h) <= h_min { t1 } else { t + h };
    y = y_new;
    sys.update_mass(t)?;
    f0 = sys.residual(t, &y)?;
    if f0.iter().any(|v| !v.is_finite()) {
      return Ok(None);
    }
    points.push((t, y.clone()));
    // An unknown starting out at zero gets its tolerance from the scale
    // it reaches.
    let mut grew = false;
    for (j, sc) in scales.iter_mut().enumerate() {
      let now = unknown_scale(sys, &y, j);
      if now > *sc {
        *sc = now;
        grew = true;
      }
    }
    if grew {
      fill_atol(&mut atol, &scales, sys);
    }
    h *= factor;
  }
  Ok(Some(points))
}

/// The number of grid points: enough for every initial profile to be
/// resolved (its cubic interpolation between grid points within 10^-4 of
/// its own scale), at least 51 (64 periodic), at most 1025, and within
/// `MinPoints`/`MaxPoints`.
pub(super) fn choose_points(
  ics: &[NumFn],
  x_min: f64,
  x_max: f64,
  periodic: bool,
  opts: &MolOptions,
) -> usize {
  let candidates: &[usize] = if periodic {
    &[64, 128, 256, 512, 1024]
  } else {
    &[51, 101, 201, 401, 801, 1025]
  };
  let resolved = |n_pts: usize| -> bool {
    let intervals = if periodic { n_pts } else { n_pts - 1 };
    let dx = (x_max - x_min) / intervals as f64;
    ics.iter().all(|ic| {
      let at = |x: f64| ic.eval(&[x]).unwrap_or(f64::NAN);
      let vals: Vec<f64> =
        (0..=intervals).map(|g| at(x_min + g as f64 * dx)).collect();
      let scale = vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
      if scale == 0.0 || vals.iter().any(|v| !v.is_finite()) {
        return true;
      }
      (1..intervals.saturating_sub(1)).all(|g| {
        let mid = at(x_min + (g as f64 + 0.5) * dx);
        let cubic = (-vals[g - 1] + 9.0 * vals[g] + 9.0 * vals[g + 1]
          - vals[g + 2])
          / 16.0;
        (cubic - mid).abs() <= 1e-4 * scale
      })
    })
  };
  let mut n_pts = *candidates.last().unwrap();
  for &c in candidates {
    if resolved(c) {
      n_pts = c;
      break;
    }
  }
  if let Some(lo) = opts.min_points {
    n_pts = n_pts.max(lo);
  }
  if let Some(hi) = opts.max_points {
    n_pts = n_pts.min(hi + 1);
  }
  n_pts.max(5)
}

/// Solve the PDE system `eq_items` for `u_names` with `t_dom` as the
/// evolution variable and `x_dom` as the gridded one (`swap` when the
/// unknowns are called as `u[x, t]`). `natural_flux` gives an end without
/// a condition the zero-flux condition of the finite element method
/// instead of a one-sided equation. `Ok(None)` when the equations do not
/// have the supported shape.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_pde_mol(
  eq_items: &[Expr],
  all_names: &[String],
  t_dom: &PdeDomain,
  x_dom: &PdeDomain,
  dim0_dom: &PdeDomain,
  swap: bool,
  natural_flux: bool,
  opts: &MolOptions,
) -> Result<Option<Expr>, InterpreterError> {
  // A row that cannot be evaluated numerically (a complex coefficient, an
  // unknown function) means the system is not of this shape.
  match solve_pde_mol_inner(
    eq_items,
    all_names,
    t_dom,
    x_dom,
    dim0_dom,
    swap,
    natural_flux,
    opts,
  ) {
    Err(InterpreterError::EvaluationError(_)) => Ok(None),
    other => other,
  }
}

#[allow(clippy::too_many_arguments)]
fn solve_pde_mol_inner(
  eq_items: &[Expr],
  all_names: &[String],
  t_dom: &PdeDomain,
  x_dom: &PdeDomain,
  dim0_dom: &PdeDomain,
  swap: bool,
  natural_flux: bool,
  opts: &MolOptions,
) -> Result<Option<Expr>, InterpreterError> {
  let (t_name, x_name) = (t_dom.name.as_str(), x_dom.name.as_str());
  let near =
    |v: f64, target: f64| (v - target).abs() <= 1e-9 * target.abs().max(1.0);
  let is_ident = |e: &Expr, n: &str| matches!(e, Expr::Identifier(m) if m == n);

  // `DirichletCondition[u[…] == g, x == x0]` is the condition at that end.
  let mut eqs: Vec<Expr> = Vec::with_capacity(eq_items.len());
  for eq in eq_items {
    if let Expr::FunctionCall { name, args } = eq
      && name == "DirichletCondition"
    {
      let [cond, pred] = args.as_slice() else {
        return Ok(None);
      };
      let Some((Expr::Identifier(v), x0)) = as_equal_pair(pred) else {
        return Ok(None);
      };
      // On the start of the evolution variable it is the initial condition.
      let on_start =
        v == t_name && nval_to_f64(x0).is_some_and(|v| near(v, t_dom.min));
      if !on_start && (v != x_name || nval_to_f64(x0).is_none()) {
        return Ok(None);
      }
      eqs.push(crate::syntax::substitute_variable(cond, v, x0));
    } else {
      eqs.push(eq.clone());
    }
  }

  // Only the unknowns the equations mention are solved for; the others
  // come back as themselves.
  let mentioned: Vec<String> = all_names
    .iter()
    .filter(|u| {
      eqs
        .iter()
        .any(|e| mentions_head(e, u) || expr_contains_ident(e, u))
    })
    .cloned()
    .collect();
  if mentioned.is_empty() {
    return Ok(None);
  }
  let u_names = &mentioned[..];
  let n = u_names.len();

  enum Class {
    Evolution,
    Initial(usize, Expr),
    Bc(bool),
    Periodic(usize),
  }
  let mut classes: Vec<Class> = Vec::with_capacity(eqs.len());
  let mut occs_of: Vec<Vec<Occ>> = Vec::with_capacity(eqs.len());
  for eq in &eqs {
    let Some((lhs, rhs)) = as_equal_pair(eq) else {
      return Ok(None);
    };
    let mut occs = Vec::new();
    if collect_occurrences(eq, u_names, swap, &mut occs).is_none()
      || occs.is_empty()
    {
      return Ok(None);
    }
    let generic = occs
      .iter()
      .all(|o| is_ident(&o.t_arg, t_name) && is_ident(&o.x_arg, x_name));
    let class = if generic {
      if !occs.iter().any(|o| o.dt == 1)
        || occs.iter().any(|o| o.dt > 1 || (o.dt == 1 && o.dx > 0))
      {
        return Ok(None);
      }
      Class::Evolution
    } else if occs.iter().all(|o| {
      o.dt == 0
        && o.dx == 0
        && is_ident(&o.x_arg, x_name)
        && nval_to_f64(&o.t_arg).is_some_and(|v| near(v, t_dom.min))
    }) {
      let j = occs[0].j;
      let Some(value) =
        try_pde_initial_condition(eq, &u_names[j], x_name, t_dom.min, swap)
      else {
        return Ok(None);
      };
      if occs.len() != 1 || expr_references_any(&value, u_names) {
        return Ok(None);
      }
      Class::Initial(j, value)
    } else if occs.iter().all(|o| o.dt == 0 && is_ident(&o.t_arg, t_name)) {
      let mut ends = Vec::with_capacity(occs.len());
      for o in &occs {
        match nval_to_f64(&o.x_arg) {
          Some(v) if near(v, x_dom.min) => ends.push(false),
          Some(v) if near(v, x_dom.max) => ends.push(true),
          _ => return Ok(None),
        }
      }
      if ends.iter().all(|e| *e == ends[0]) {
        Class::Bc(ends[0])
      } else if occs.len() == 2
        && occs[0].j == occs[1].j
        && occs[0].dx == occs[1].dx
        && ends[0] != ends[1]
        && match_pde_term_roles(lhs, &u_names[occs[0].j], swap).is_some()
        && match_pde_term_roles(rhs, &u_names[occs[0].j], swap).is_some()
      {
        Class::Periodic(occs[0].j)
      } else {
        return Ok(None);
      }
    } else {
      return Ok(None);
    };
    classes.push(class);
    occs_of.push(occs);
  }

  // Each unknown's evolution equation (one with its time derivative).
  let evo_idx: Vec<usize> = (0..eqs.len())
    .filter(|&e| matches!(classes[e], Class::Evolution))
    .collect();
  if evo_idx.len() != n {
    return Ok(None);
  }
  let evo_adj: Vec<Vec<usize>> = (0..n)
    .map(|j| {
      (0..n)
        .filter(|&e| occs_of[evo_idx[e]].iter().any(|o| o.j == j && o.dt == 1))
        .collect()
    })
    .collect();
  let evo_of: Vec<usize> = match bipartite_match(&evo_adj, n)
    .into_iter()
    .collect::<Option<Vec<usize>>>()
  {
    Some(m) => m,
    None => return Ok(None),
  };

  // Initial conditions, exactly one per unknown.
  let mut ic_exprs: Vec<Option<Expr>> = vec![None; n];
  for c in &classes {
    if let Class::Initial(j, v) = c {
      if ic_exprs[*j].is_some() {
        return Ok(None);
      }
      ic_exprs[*j] = Some(v.clone());
    }
  }
  let Some(ic_exprs) = ic_exprs.into_iter().collect::<Option<Vec<Expr>>>()
  else {
    return Ok(None);
  };

  // Space orders: of each unknown in the evolution equations, overall.
  let mut s_order = vec![0usize; n];
  for &e in &evo_idx {
    for o in &occs_of[e] {
      s_order[o.j] = s_order[o.j].max(o.dx);
    }
  }
  let mut k_max = s_order.iter().copied().max().unwrap_or(0);
  for (e, c) in classes.iter().enumerate() {
    if matches!(c, Class::Bc(_)) {
      for o in &occs_of[e] {
        k_max = k_max.max(o.dx);
      }
    }
  }

  let periodic_set: Vec<usize> = classes
    .iter()
    .filter_map(|c| match c {
      Class::Periodic(j) => Some(*j),
      _ => None,
    })
    .collect();
  let bc_eqs = |hi: bool| -> Vec<usize> {
    (0..eqs.len())
      .filter(|&e| matches!(classes[e], Class::Bc(h) if h == hi))
      .collect()
  };
  let periodic = !periodic_set.is_empty();
  // `(row kinds at the low end, at the high end)` per unknown.
  let mut end_rows: [Vec<Option<RowKind>>; 2] = [vec![None; n], vec![None; n]];
  let mut missing_bc = false;
  if periodic {
    if (0..n).any(|j| s_order[j] > 0 && !periodic_set.contains(&j))
      || !bc_eqs(false).is_empty()
      || !bc_eqs(true).is_empty()
    {
      return Ok(None);
    }
  } else {
    if s_order.iter().any(|&s| s > 2) {
      return Ok(None);
    }
    for (side, hi) in [(0usize, false), (1usize, true)] {
      let bcs = bc_eqs(hi);
      let adj: Vec<Vec<usize>> = bcs
        .iter()
        .map(|&e| {
          (0..n)
            .filter(|&j| s_order[j] > 0 && occs_of[e].iter().any(|o| o.j == j))
            .collect()
        })
        .collect();
      let matched = bipartite_match(&adj, n);
      for (b, m) in matched.iter().enumerate() {
        let Some(j) = m else {
          return Ok(None);
        };
        end_rows[side][*j] = Some(RowKind::Boundary(bcs[b]));
      }
      for j in 0..n {
        if end_rows[side][j].is_none() && s_order[j] == 2 {
          if natural_flux {
            end_rows[side][j] = Some(RowKind::NaturalFlux(j));
          } else {
            missing_bc = true;
          }
        }
      }
    }
  }

  // Compile the rows over the placeholder variables.
  let mut var_names: Vec<String> = Vec::new();
  for k in 0..=k_max {
    for j in 0..n {
      var_names.push(format!("NDSolve$D{k}U{j}"));
    }
  }
  var_names.push(t_name.to_string());
  var_names.push(x_name.to_string());
  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  // `∂e/∂v`; `D` of a piecewise coefficient leaves `If[cond, 0, 0]`
  // factors behind, collapsed so the result is recognized as constant.
  let partial = |e: &Expr, v: &str| -> Result<Expr, InterpreterError> {
    let d = ev(call("D", vec![e.clone(), Expr::Identifier(v.to_string())]))?;
    ev(collapse_identical_if_branches(&d))
  };
  let t_vars: Vec<String> = (0..n).map(|j| format!("NDSolve$T{j}")).collect();
  let has_placeholder = |e: &Expr| {
    t_vars.iter().any(|v| expr_contains_ident(e, v))
      || var_names[..var_names.len() - 2]
        .iter()
        .any(|v| expr_contains_ident(e, v))
  };
  let mut evolution_fns = Vec::with_capacity(n);
  let mut f_exprs = Vec::with_capacity(n);
  // `mass_exprs[e][j]`
  let mut mass_exprs: Vec<Vec<Expr>> = Vec::with_capacity(n);
  for &e in &evo_idx {
    let (lhs, rhs) = as_equal_pair(&eqs[e]).unwrap();
    let residual =
      placeholderize(&minus2(lhs.clone(), rhs.clone()), u_names, swap);
    let mut masses = Vec::with_capacity(n);
    for tv in &t_vars {
      let m = partial(&residual, tv)?;
      if has_placeholder(&m) {
        return Ok(None);
      }
      masses.push(m);
    }
    let mut r0 = residual;
    for tv in &t_vars {
      r0 = crate::syntax::substitute_variable(&r0, tv, &Expr::Integer(0));
    }
    let f = ev(neg1(r0))?;
    if t_vars.iter().any(|v| expr_contains_ident(&f, v)) {
      return Ok(None);
    }
    evolution_fns.push(NumFn::new(f.clone(), &var_names));
    f_exprs.push(f);
    mass_exprs.push(masses);
  }
  let mut boundary_fns = Vec::with_capacity(eqs.len());
  for (e, c) in classes.iter().enumerate() {
    if let Class::Bc(_) = c {
      let (lhs, rhs) = as_equal_pair(&eqs[e]).unwrap();
      let f = placeholderize(&minus2(rhs.clone(), lhs.clone()), u_names, swap);
      boundary_fns.push(NumFn::new(ev(f)?, &var_names));
    } else {
      boundary_fns.push(NumFn::new(Expr::Integer(0), &var_names));
    }
  }
  // The natural flux of unknown j's evolution equation: Σ_k c_k u_k,x with
  // c_k the coefficient of u_k,xx (evaluated at each end separately).
  let mut natural_fns = Vec::with_capacity(n);
  for j in 0..n {
    let needs = end_rows
      .iter()
      .any(|side| matches!(side[j], Some(RowKind::NaturalFlux(_))));
    if !needs {
      natural_fns.push(NumFn::new(Expr::Integer(0), &var_names));
      continue;
    }
    let f = &f_exprs[evo_of[j]];
    let mut terms = Vec::with_capacity(n);
    for k in 0..n {
      let c = partial(f, &format!("NDSolve$D2U{k}"))?;
      if has_placeholder(&c) {
        return Ok(None);
      }
      terms.push(times2(c, Expr::Identifier(format!("NDSolve$D1U{k}"))));
    }
    natural_fns.push(NumFn::new(ev(plus(terms))?, &var_names));
  }
  let ic_fns: Vec<NumFn> = ic_exprs
    .into_iter()
    .map(|e| NumFn::new(e, &[x_name.to_string()]))
    .collect();

  // The grid and its stencils.
  let n_pts = choose_points(&ic_fns, x_dom.min, x_dom.max, periodic, opts);
  let intervals = if periodic { n_pts } else { n_pts - 1 };
  let dx = (x_dom.max - x_dom.min) / intervals as f64;
  let xs: Vec<f64> = (0..n_pts).map(|g| x_dom.min + g as f64 * dx).collect();
  let p = opts.difference_order.unwrap_or(4);
  let mut stencils: Vec<Vec<Stencil>> = Vec::with_capacity(k_max);
  for k in 1..=k_max {
    let width = (2 * k.div_ceil(2) - 1 + p).min(n_pts);
    let half = width / 2;
    let mut per_point = Vec::with_capacity(n_pts);
    for g in 0..n_pts {
      let (idx, offsets): (Vec<usize>, Vec<f64>) = if periodic {
        (0..width)
          .map(|i| {
            let off = i as i64 - half as i64;
            let gi = (g as i64 + off).rem_euclid(n_pts as i64) as usize;
            (gi, off as f64 * dx)
          })
          .unzip()
      } else {
        let start = g.saturating_sub(half).min(n_pts - width);
        (start..start + width)
          .map(|gi| (gi, (gi as f64 - g as f64) * dx))
          .unzip()
      };
      let w = fd_weights(0.0, &offsets, k);
      per_point.push(Stencil { idx, w });
    }
    stencils.push(per_point);
  }

  // Piecewise coefficients of second derivatives, read in flux form by
  // the finite element method; the method of lines takes `c u_xx` as it
  // is written.
  let mut flux_form: Vec<Vec<(usize, Vec<FluxForm>)>> =
    vec![Vec::new(); f_exprs.len()];
  if !periodic && k_max >= 2 && opts.finite_element {
    let tx = [t_name.to_string(), x_name.to_string()];
    for (e, f) in f_exprs.iter().enumerate() {
      for j in 0..n {
        let c = partial(f, &format!("NDSolve$D2U{j}"))?;
        if has_placeholder(&c)
          || expr_contains_ident(&c, t_name)
          || !has_discontinuous_head(&c)
        {
          continue;
        }
        let dc = partial(&c, x_name)?;
        let (c_fn, dc_fn) = (NumFn::new(c, &tx), NumFn::new(dc, &tx));
        let at = |fun: &NumFn, x: f64| fun.eval(&[t_dom.min, x]);
        // `h / ∫ dx / c` over `[a, b]` by the midpoint rule; the
        // arithmetic mean where `c` vanishes or changes sign.
        let face = |a: f64, b: f64| -> Result<f64, InterpreterError> {
          const M: usize = 32;
          let (mut inv, mut sum, mut sign_ok) = (0.0, 0.0, true);
          let (ca, cb) = (at(&c_fn, a)?, at(&c_fn, b)?);
          for i in 0..M {
            let v = at(&c_fn, a + (b - a) * (i as f64 + 0.5) / M as f64)?;
            sign_ok &= v != 0.0 && v.signum() == ca.signum();
            inv += 1.0 / v;
            sum += v;
          }
          Ok(if sign_ok && inv.is_finite() && inv != 0.0 {
            M as f64 / inv
          } else if (ca + cb).is_finite() {
            sum / M as f64
          } else {
            f64::NAN
          })
        };
        let mut forms = Vec::with_capacity(n_pts);
        let mut usable = true;
        for g in 0..n_pts {
          let x = xs[g];
          let k_lo = if g > 0 { face(xs[g - 1], x)? } else { 0.0 };
          let k_hi = if g + 1 < n_pts {
            face(x, xs[g + 1])?
          } else {
            0.0
          };
          let halves = if g > 0 && g + 1 < n_pts {
            let lo = x - (x - xs[g - 1]) / 4.0;
            let hi = x + (xs[g + 1] - x) / 4.0;
            let (c_lo, c_hi) = (at(&c_fn, lo)?, at(&c_fn, hi)?);
            (c_lo != c_hi)
              .then(|| -> Result<_, InterpreterError> {
                Ok([(c_lo, at(&dc_fn, lo)?), (c_hi, at(&dc_fn, hi)?)])
              })
              .transpose()?
          } else {
            None
          };
          let ff = FluxForm {
            c: at(&c_fn, x)?,
            dc: at(&dc_fn, x)?,
            k_lo,
            k_hi,
            halves,
          };
          usable &= ff.dc.is_finite()
            && k_lo.is_finite()
            && k_hi.is_finite()
            && ff.halves.is_none_or(|hs| {
              hs.iter()
                .all(|(c, dc)| *c != 0.0 && c.is_finite() && dc.is_finite())
            });
          forms.push(ff);
        }
        if usable {
          flux_form[e].push((j, forms));
        }
      }
    }
  }

  // Rows per grid point and their mass coefficients.
  let mass_fns: Vec<Vec<NumFn>> = mass_exprs
    .iter()
    .map(|ms| {
      ms.iter()
        .map(|m| {
          NumFn::new(m.clone(), &[t_name.to_string(), x_name.to_string()])
        })
        .collect()
    })
    .collect();
  let mut mass_t = Vec::new();
  for (e, ms) in mass_exprs.iter().enumerate() {
    for (j, m) in ms.iter().enumerate() {
      if expr_contains_ident(m, t_name) {
        mass_t.push((
          e,
          j,
          NumFn::new(m.clone(), &[t_name.to_string(), x_name.to_string()]),
        ));
      }
    }
  }
  let mut rows = Vec::with_capacity(n_pts);
  let mut mass = Vec::with_capacity(n_pts);
  for g in 0..n_pts {
    let side = if periodic {
      None
    } else if g == 0 {
      Some(0)
    } else if g == n_pts - 1 {
      Some(1)
    } else {
      None
    };
    let mut row = Vec::with_capacity(n);
    let mut mrow = Vec::with_capacity(n);
    for s in 0..n {
      let kind = side
        .and_then(|sd| end_rows[sd][s])
        .unwrap_or(RowKind::Evolution(evo_of[s]));
      let m: Vec<f64> = match kind {
        RowKind::Evolution(e) => {
          let mut v = Vec::with_capacity(n);
          for j in 0..n {
            let val = mass_fns[e][j].eval(&[t_dom.min, xs[g]])?;
            if !val.is_finite() {
              return Ok(None);
            }
            v.push(val);
          }
          v
        }
        _ => vec![0.0; n],
      };
      row.push(kind);
      mrow.push(m);
    }
    rows.push(row);
    mass.push(mrow);
  }
  let mut sys = MolSystem {
    n,
    n_pts,
    periodic,
    xs,
    k_max,
    stencils,
    evolution_fns,
    boundary_fns,
    natural_fns,
    rows,
    mass,
    mass_t,
    singular: Vec::new(),
    flux_form,
  };
  sys.singular = singular_points(&sys, t_dom.min);
  let plan = jacobian_plan(&sys);

  // The initial state, consistent with the algebraic rows.
  let mut y0 = vec![0.0; n_pts * n];
  for g in 0..n_pts {
    for j in 0..n {
      let v = ic_fns[j].eval(&[sys.xs[g]])?;
      if !v.is_finite() {
        return Ok(None);
      }
      y0[sys.pos(g) + j] = v;
    }
  }
  if !consistent_initial_state(&sys, &plan, t_dom.min, &mut y0)? {
    return Ok(None);
  }
  if missing_bc {
    crate::emit_message(&format!(
      "{}::bcart: Warning: an insufficient number of boundary conditions \
       have been specified for the direction of independent variable {}. \
       Artificial boundary effects may be present in the solution.",
      super::ndsolve_message_head(),
      x_name
    ));
  }
  let Some(points) = integrate(&mut sys, &plan, y0, t_dom.min, t_dom.max)?
  else {
    return Ok(None);
  };

  // Keep the rows an interpolation in time needs: about every hundredth of
  // the span, and wherever some unknown moved by 1% of its scale.
  let span = t_dom.max - t_dom.min;
  let scale_of = |y: &[f64], j: usize| {
    (0..n_pts)
      .map(|g| y[sys.pos(g) + j].abs())
      .fold(0.0_f64, f64::max)
  };
  let scales: Vec<f64> = (0..n)
    .map(|j| {
      points
        .iter()
        .map(|(_, y)| scale_of(y, j))
        .fold(0.0_f64, f64::max)
        .max(1e-300)
    })
    .collect();
  let mut kept: Vec<usize> = vec![0];
  for (i, (t, y)) in points.iter().enumerate().skip(1) {
    let (lt, ly) = &points[*kept.last().unwrap()];
    let moved = kept.len() < 1000
      && (0..n).any(|j| {
        (0..n_pts).any(|g| {
          let k = sys.pos(g) + j;
          (y[k] - ly[k]).abs() > 0.01 * scales[j]
        })
      });
    if i + 1 == points.len() || t - lt >= span / 100.0 * (1.0 - 1e-9) || moved {
      kept.push(i);
    }
  }
  let ts: Vec<f64> = kept.iter().map(|&i| points[i].0).collect();
  let mut out_xs = sys.xs.clone();
  if periodic {
    out_xs.push(x_dom.max);
  }
  let profile = |y: &[f64], j: usize| -> Vec<f64> {
    let mut row: Vec<f64> = (0..n_pts).map(|g| y[sys.pos(g) + j]).collect();
    if periodic {
      row.push(row[0]);
    }
    row
  };

  let t_is_dim0 = t_dom.name == dim0_dom.name;
  let (dim0, dim1) = if t_is_dim0 {
    (t_dom, x_dom)
  } else {
    (x_dom, t_dom)
  };
  let (c0, c1) = if t_is_dim0 {
    (&ts, &out_xs)
  } else {
    (&out_xs, &ts)
  };
  let reals =
    |v: &[f64]| Expr::List(v.iter().map(|x| Expr::Real(*x)).collect());
  let domain = Expr::List(
    vec![
      Expr::List(vec![Expr::Real(dim0.min), Expr::Real(dim0.max)].into()),
      Expr::List(vec![Expr::Real(dim1.min), Expr::Real(dim1.max)].into()),
    ]
    .into(),
  );
  let orders = Expr::List(vec![Expr::Integer(3), Expr::Integer(3)].into());
  let coords = Expr::List(vec![reals(c0), reals(c1)].into());
  let mut rules = Vec::with_capacity(all_names.len());
  for name in all_names {
    let Some(j) = u_names.iter().position(|u| u == name) else {
      rules.push(rule_expr(
        Expr::Identifier(name.clone()),
        Expr::Identifier(name.clone()),
      ));
      continue;
    };
    let tx: Vec<Vec<f64>> =
      kept.iter().map(|&i| profile(&points[i].1, j)).collect();
    let grid = if t_is_dim0 { tx } else { transpose_grid(&tx) };
    let grid_expr = Expr::List(grid.iter().map(|row| reals(row)).collect());
    rules.push(rule_expr(
      Expr::Identifier(name.clone()),
      call(
        "InterpolatingFunction",
        vec![domain.clone(), grid_expr, orders.clone(), coords.clone()],
      ),
    ));
  }
  Ok(Some(Expr::List(vec![Expr::List(rules.into())].into())))
}

/// Whether `expr` contains a head that makes a coefficient jump (`If`,
/// `Piecewise`, `UnitStep`, `HeavisideTheta`, `Boole`).
fn has_discontinuous_head(expr: &Expr) -> bool {
  ["If", "Piecewise", "UnitStep", "HeavisideTheta", "Boole"]
    .iter()
    .any(|h| mentions_head(expr, h))
}

// ─── Stationary PDE systems on a rectangle ──────────────────────────────

/// A stationary system's rows at one grid point of a rectangle.
#[derive(Clone, Copy)]
enum StationaryRow {
  /// The field equation with this index.
  Field(usize),
  /// The boundary equation with this index.
  Boundary(usize),
  /// The zero natural flux of unknown `.1`'s field equation across an edge
  /// normal to axis `.0`.
  NaturalFlux(usize, usize),
}

/// `NDSolve` of a stationary PDE system in two variables on a rectangle —
/// an elliptic problem (`κ (u_xx + u_yy) == v(y) u_x`, conditions on every
/// edge) or one first order in a variable with conditions at both of its
/// ends (counter-current flow): every unknown is sampled on a tensor grid,
/// derivatives become second-order finite differences, boundary conditions
/// replace the field equation of the unknown they constrain on their edge
/// (a Dirichlet condition wins at a corner), and the algebraic system is
/// solved by Newton iterations on a banded Jacobian. `natural_flux` gives an
/// edge without a condition the zero flux of the finite element method
/// (the `NeumannValue` form); otherwise, and for an unknown only first
/// order across the edge, the field equation holds there one-sidedly.
pub(super) fn solve_pde_stationary(
  eqs: &[Expr],
  all_names: &[String],
  doms: [&PdeDomain; 2],
  natural_flux: bool,
  opts: &MolOptions,
) -> Result<Option<Expr>, InterpreterError> {
  match solve_pde_stationary_inner(eqs, all_names, doms, natural_flux, opts) {
    Err(InterpreterError::EvaluationError(_)) => Ok(None),
    other => other,
  }
}

fn solve_pde_stationary_inner(
  eq_items: &[Expr],
  all_names: &[String],
  doms_declared: [&PdeDomain; 2],
  natural_flux: bool,
  opts: &MolOptions,
) -> Result<Option<Expr>, InterpreterError> {
  let near =
    |v: f64, target: f64| (v - target).abs() <= 1e-9 * target.abs().max(1.0);
  let mentioned: Vec<String> = all_names
    .iter()
    .filter(|u| {
      eq_items
        .iter()
        .any(|e| mentions_head(e, u) || expr_contains_ident(e, u))
    })
    .cloned()
    .collect();
  if mentioned.is_empty() {
    return Ok(None);
  }
  let u_names = &mentioned[..];
  let n = u_names.len();

  // `DirichletCondition[eq, v == v0]` is the condition on that edge.
  let mut eqs: Vec<Expr> = Vec::with_capacity(eq_items.len());
  for eq in eq_items {
    if let Expr::FunctionCall { name, args } = eq
      && name == "DirichletCondition"
    {
      let [cond, pred] = args.as_slice() else {
        return Ok(None);
      };
      let Some((Expr::Identifier(v), v0)) = as_equal_pair(pred) else {
        return Ok(None);
      };
      if nval_to_f64(v0).is_none() {
        return Ok(None);
      }
      eqs.push(crate::syntax::substitute_variable(cond, v, v0));
    } else {
      eqs.push(eq.clone());
    }
  }

  // Which variable each call-argument position holds, read off the first
  // appearance of an unknown at a generic point.
  let mut all_occs: Vec<Vec<Occ>> = Vec::with_capacity(eqs.len());
  for eq in &eqs {
    as_equal_pair(eq).ok_or_else(|| {
      InterpreterError::EvaluationError("not an equation".into())
    })?;
    let mut occs = Vec::new();
    if collect_occurrences(eq, u_names, false, &mut occs).is_none()
      || occs.is_empty()
    {
      return Ok(None);
    }
    all_occs.push(occs);
  }
  let var_at = |e: &Expr| -> Option<usize> {
    let Expr::Identifier(v) = e else { return None };
    doms_declared.iter().position(|d| d.name == *v)
  };
  let mut slot_dom: Option<[usize; 2]> = None;
  for occs in &all_occs {
    for o in occs {
      if let (Some(a), Some(b)) = (var_at(&o.t_arg), var_at(&o.x_arg))
        && a != b
      {
        slot_dom = Some([a, b]);
      }
    }
  }
  let Some(slot_dom) = slot_dom else {
    return Ok(None);
  };
  let doms = [doms_declared[slot_dom[0]], doms_declared[slot_dom[1]]];
  let names = [doms[0].name.as_str(), doms[1].name.as_str()];
  let is_var = |e: &Expr, axis: usize| matches!(e, Expr::Identifier(v) if v == names[axis]);
  let args_of = |o: &Occ| [o.t_arg.clone(), o.x_arg.clone()];
  let orders_of = |o: &Occ| [o.dt, o.dx];

  // Classify: field equations (every appearance at a generic point) and
  // edge conditions (one argument at an end of its range).
  let mut field_idx = Vec::new();
  // `edges[axis][side]`: the conditions on that edge.
  let mut edges: [[Vec<usize>; 2]; 2] = Default::default();
  for (e, occs) in all_occs.iter().enumerate() {
    if occs
      .iter()
      .all(|o| is_var(&o.t_arg, 0) && is_var(&o.x_arg, 1))
    {
      if occs.iter().any(|o| o.dt > 2 || o.dx > 2) {
        return Ok(None);
      }
      field_idx.push(e);
      continue;
    }
    let mut edge: Option<(usize, usize)> = None;
    for o in occs {
      let a = args_of(o);
      let mut this = None;
      for axis in 0..2 {
        if is_var(&a[1 - axis], 1 - axis)
          && let Some(v) = nval_to_f64(&a[axis])
        {
          let side = if near(v, doms[axis].min) {
            0
          } else if near(v, doms[axis].max) {
            1
          } else {
            return Ok(None);
          };
          if orders_of(o)[axis] > 1 {
            return Ok(None);
          }
          this = Some((axis, side));
        }
      }
      let Some(this) = this else {
        return Ok(None);
      };
      if edge.is_some_and(|e2| e2 != this) {
        return Ok(None);
      }
      edge = Some(this);
    }
    let (axis, side) = edge.unwrap();
    edges[axis][side].push(e);
  }
  if field_idx.len() != n {
    return Ok(None);
  }
  // A field equation per unknown, matched through the unknown's own
  // highest derivatives.
  let field_adj: Vec<Vec<usize>> = (0..n)
    .map(|j| {
      (0..n)
        .filter(|&e| {
          all_occs[field_idx[e]]
            .iter()
            .any(|o| o.j == j && o.dt + o.dx > 0)
        })
        .collect()
    })
    .collect();
  let Some(field_of) = bipartite_match(&field_adj, n)
    .into_iter()
    .collect::<Option<Vec<usize>>>()
  else {
    return Ok(None);
  };
  // `order[axis][j]`: the highest derivative of unknown j along the axis.
  let mut order = [vec![0usize; n], vec![0usize; n]];
  for &e in &field_idx {
    for o in &all_occs[e] {
      order[0][o.j] = order[0][o.j].max(o.dt);
      order[1][o.j] = order[1][o.j].max(o.dx);
    }
  }
  if (0..n).all(|j| order[0][j] + order[1][j] == 0) {
    return Ok(None);
  }

  // The rows each edge supplies, per unknown.
  let mut edge_rows: [[Vec<Option<StationaryRow>>; 2]; 2] = Default::default();
  let mut is_dirichlet = vec![false; eqs.len()];
  for axis in 0..2 {
    for side in 0..2 {
      let bcs = &edges[axis][side];
      let adj: Vec<Vec<usize>> = bcs
        .iter()
        .map(|&e| {
          (0..n)
            .filter(|&j| {
              order[axis][j] > 0 && all_occs[e].iter().any(|o| o.j == j)
            })
            .collect()
        })
        .collect();
      let mut rows = vec![None; n];
      for (b, m) in bipartite_match(&adj, n).iter().enumerate() {
        // A condition left over (WL lets `NeumannValue[0, x == 0]` stand
        // next to a Dirichlet value on the same edge) is dropped, the
        // Dirichlet value taking precedence below.
        let Some(j) = m else {
          // Without the finite element form, two conditions on one edge
          // (a value and a slope: Cauchy data) are no stationary problem.
          if !natural_flux {
            return Ok(None);
          }
          continue;
        };
        rows[*j] = Some(StationaryRow::Boundary(bcs[b]));
      }
      for &e in bcs {
        is_dirichlet[e] = all_occs[e].iter().all(|o| o.dt + o.dx == 0);
      }
      // A Dirichlet condition beats a flux condition on the same edge.
      for &e in bcs {
        if is_dirichlet[e]
          && let [o] = all_occs[e].as_slice()
        {
          rows[o.j] = Some(StationaryRow::Boundary(e));
        }
      }
      for j in 0..n {
        if rows[j].is_none() && order[axis][j] == 2 {
          // An elliptic unknown needs a condition on every edge, unless
          // the finite element form gives it the natural zero flux.
          if !natural_flux {
            return Ok(None);
          }
          rows[j] = Some(StationaryRow::NaturalFlux(axis, j));
        }
      }
      edge_rows[axis][side] = rows;
    }
  }

  // Compile the rows over `[D{d0}x{d1}U{j}…, v0, v1]`.
  let mut var_names = Vec::with_capacity(9 * n + 2);
  for d0 in 0..=2 {
    for d1 in 0..=2 {
      for j in 0..n {
        var_names.push(format!("NDSolve$D{d0}x{d1}U{j}"));
      }
    }
  }
  var_names.push(names[0].to_string());
  var_names.push(names[1].to_string());
  let var_index = |d0: usize, d1: usize, j: usize| (d0 * 3 + d1) * n + j;
  fn placeholders2(expr: &Expr, u_names: &[String]) -> Expr {
    for (j, name) in u_names.iter().enumerate() {
      if let Some((d0, d1, _, _)) = match_pde_term(expr, name) {
        return Expr::Identifier(format!("NDSolve$D{d0}x{d1}U{j}"));
      }
    }
    map_children(expr, &|c| placeholders2(c, u_names))
  }
  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let row_expr = |e: usize| -> Result<Expr, InterpreterError> {
    let (lhs, rhs) = as_equal_pair(&eqs[e]).unwrap();
    ev(placeholders2(&minus2(rhs.clone(), lhs.clone()), u_names))
  };
  let mut fns: Vec<Option<NumFn>> = (0..eqs.len()).map(|_| None).collect();
  let mut field_exprs: Vec<Option<Expr>> = vec![None; eqs.len()];
  for e in 0..eqs.len() {
    let f = row_expr(e)?;
    fns[e] = Some(NumFn::new(f.clone(), &var_names));
    field_exprs[e] = Some(f);
  }
  let state_placeholder = |e: &Expr| {
    var_names[..var_names.len() - 2]
      .iter()
      .any(|v| expr_contains_ident(e, v))
  };
  // Natural flux rows: Σ_k c_k ∂u_k/∂n with c_k the coefficient of the
  // second derivative across the edge.
  let mut natural: [Vec<Option<NumFn>>; 2] = [
    (0..n).map(|_| None).collect(),
    (0..n).map(|_| None).collect(),
  ];
  for axis in 0..2 {
    for j in 0..n {
      let wanted = (0..2).any(|side| {
        matches!(
          edge_rows[axis][side][j],
          Some(StationaryRow::NaturalFlux(..))
        )
      });
      if !wanted {
        continue;
      }
      let f = field_exprs[field_idx[field_of[j]]].as_ref().unwrap();
      let mut terms = Vec::with_capacity(n);
      for k in 0..n {
        let (d2, d1) = if axis == 0 {
          ((2, 0), (1, 0))
        } else {
          ((0, 2), (0, 1))
        };
        let c = ev(call(
          "D",
          vec![
            f.clone(),
            Expr::Identifier(format!("NDSolve$D{}x{}U{k}", d2.0, d2.1)),
          ],
        ))?;
        let c = ev(collapse_identical_if_branches(&c))?;
        if state_placeholder(&c) {
          return Ok(None);
        }
        terms.push(times2(
          c,
          Expr::Identifier(format!("NDSolve$D{}x{}U{k}", d1.0, d1.1)),
        ));
      }
      natural[axis][j] = Some(NumFn::new(ev(plus(terms))?, &var_names));
    }
  }

  // The grid: second-order differences; along an axis where some unknown
  // is convected faster than it diffuses, fine enough for a cell Péclet
  // number below 2.
  let p = opts.difference_order.unwrap_or(2);
  let mut sizes = [41usize, 41usize];
  for axis in 0..2 {
    let span = doms[axis].max - doms[axis].min;
    let mut needed = 41.0_f64;
    for (j, &fe) in field_of.iter().enumerate() {
      let f = fns[field_idx[fe]].as_ref().unwrap();
      let (i1, i2) = if axis == 0 {
        (var_index(1, 0, j), var_index(2, 0, j))
      } else {
        (var_index(0, 1, j), var_index(0, 2, j))
      };
      for s in 0..=8 {
        let mut vars = vec![0.0; var_names.len()];
        vars[9 * n] =
          doms[0].min + (doms[0].max - doms[0].min) * s as f64 / 8.0;
        vars[9 * n + 1] =
          doms[1].min + (doms[1].max - doms[1].min) * s as f64 / 8.0;
        let base = f.eval(&vars)?;
        let mut probe = vars.clone();
        probe[i1] = 1.0;
        let conv = (f.eval(&probe)? - base).abs();
        let mut probe = vars.clone();
        probe[i2] = 1.0;
        let diff = (f.eval(&probe)? - base).abs();
        if conv > 0.0 && diff > 0.0 {
          needed = needed.max(conv / diff * span / 1.5);
        } else if conv > 0.0 && order[axis][j] == 1 {
          needed = needed.max(101.0);
        }
      }
    }
    sizes[axis] = (needed.ceil() as usize).clamp(41, 241);
    if let Some(lo) = opts.min_points {
      sizes[axis] = sizes[axis].max(lo);
    }
    if let Some(hi) = opts.max_points {
      sizes[axis] = sizes[axis].min(hi + 1);
    }
  }
  // Keep the banded system affordable: the narrower axis runs fastest.
  while sizes[0] * sizes[1] * n > 40_000 {
    let big = usize::from(sizes[0] < sizes[1]);
    sizes[big] = sizes[big] * 3 / 4;
  }
  let coords: [Vec<f64>; 2] = [0, 1].map(|axis| {
    let m = sizes[axis];
    let d = (doms[axis].max - doms[axis].min) / (m - 1) as f64;
    (0..m).map(|i| doms[axis].min + i as f64 * d).collect()
  });
  // `singular[axis][i]`: a field row has a singular coefficient at index
  // `i` along the axis (see [`spiking_points`]), probed across the middle
  // of the other axis.
  let singular: [Vec<bool>; 2] = [0, 1].map(|axis| {
    let other = coords[1 - axis][sizes[1 - axis] / 2];
    let mut flags = vec![false; sizes[axis]];
    for &fe in &field_of {
      let f = fns[field_idx[fe]].as_ref().unwrap();
      let at: Vec<Vec<f64>> = coords[axis]
        .iter()
        .map(|&x| {
          let fixed = if axis == 0 { [x, other] } else { [other, x] };
          row_coefficients(f, 9 * n, &fixed)
        })
        .collect();
      for (flag, s) in flags.iter_mut().zip(spiking_points(&at)) {
        *flag |= s;
      }
    }
    flags
  });
  // `stencils[axis][k - 1][i]`
  let stencils: [Vec<Vec<Stencil>>; 2] = [0, 1].map(|axis| {
    let m = sizes[axis];
    let h = coords[axis][1] - coords[axis][0];
    (1..=2)
      .map(|k: usize| {
        let width = (2 * k.div_ceil(2) - 1 + p).min(m);
        let half = width / 2;
        (0..m)
          .map(|i| {
            let start = i.saturating_sub(half).min(m - width);
            let idx: Vec<usize> = (start..start + width).collect();
            let offs: Vec<f64> =
              idx.iter().map(|&g| (g as f64 - i as f64) * h).collect();
            Stencil {
              w: fd_weights(0.0, &offs, k),
              idx,
            }
          })
          .collect()
      })
      .collect()
  });
  // `taps[axis][d][i]`: grid indices and weights of the `d`-th derivative
  // along the axis at index `i` (`d == 0` the value itself).
  let taps: [Vec<Vec<Vec<(usize, f64)>>>; 2] = [0, 1].map(|axis| {
    let mut per_order =
      vec![(0..sizes[axis]).map(|i| vec![(i, 1.0)]).collect()];
    for st in &stencils[axis] {
      per_order.push(
        st.iter()
          .map(|s| s.idx.iter().copied().zip(s.w.iter().copied()).collect())
          .collect(),
      );
    }
    per_order
  });
  // An unknown only first order along an axis, with its condition at one
  // end only, is carried from that end: its first derivative is taken
  // upwind (from the points on the condition's side), as central
  // differences of a purely convected profile decouple odd and even
  // points.
  let upwind: [Vec<Option<Vec<Vec<(usize, f64)>>>>; 2] = [0, 1].map(|axis| {
    let m = sizes[axis];
    let h = coords[axis][1] - coords[axis][0];
    (0..n)
      .map(|j| {
        if order[axis][j] != 1 {
          return None;
        }
        let has = |side: usize| {
          edges[axis][side]
            .iter()
            .any(|&e| all_occs[e].iter().any(|o| o.j == j))
        };
        let from_lo = match (has(0), has(1)) {
          (true, false) => true,
          (false, true) => false,
          _ => return None,
        };
        let width = (p + 1).min(m);
        Some(
          (0..m)
            .map(|i| {
              let start = if from_lo {
                (i + 1).saturating_sub(width)
              } else {
                i.min(m - width)
              };
              let idx: Vec<usize> = (start..start + width).collect();
              let offs: Vec<f64> =
                idx.iter().map(|&g| (g as f64 - i as f64) * h).collect();
              idx.into_iter().zip(fd_weights(0.0, &offs, 1)).collect()
            })
            .collect(),
        )
      })
      .collect()
  });
  // The derivative placeholders some row reads.
  let mut used = vec![false; 9 * n];
  for e in field_exprs.iter().flatten() {
    for (k, v) in var_names[..9 * n].iter().enumerate() {
      used[k] |= expr_contains_ident(e, v);
    }
  }
  for k in 0..n {
    for (d0, d1) in [(1, 0), (0, 1)] {
      used[var_index(d0, d1, k)] = true;
    }
  }
  // A removable singularity's limit (see [`stationary_removable_limit`])
  // carries each derivative read to the shifted point by the next one.
  for d0 in (0..=2).rev() {
    for d1 in (0..=2).rev() {
      for k in 0..n {
        if used[var_index(d0, d1, k)] {
          if d0 < 2 {
            used[var_index(d0 + 1, d1, k)] = true;
          }
          if d1 < 2 {
            used[var_index(d0, d1 + 1, k)] = true;
          }
        }
      }
    }
  }
  let inner = usize::from(sizes[1] <= sizes[0]);
  let outer = 1 - inner;
  let pos = |i: [usize; 2]| (i[outer] * sizes[inner] + i[inner]) * n;
  let total = sizes[0] * sizes[1] * n;

  // The row kind of every (point, unknown).
  let row_of = |i: [usize; 2], s: usize| -> StationaryRow {
    let mut found: Option<StationaryRow> = None;
    for axis in 0..2 {
      let side = if i[axis] == 0 {
        0
      } else if i[axis] == sizes[axis] - 1 {
        1
      } else {
        continue;
      };
      if let Some(r) = edge_rows[axis][side][s] {
        let dirichlet =
          matches!(r, StationaryRow::Boundary(e) if is_dirichlet[e]);
        let found_dirichlet =
          matches!(found, Some(StationaryRow::Boundary(e)) if is_dirichlet[e]);
        if found.is_none() || (dirichlet && !found_dirichlet) {
          found = Some(r);
        }
      }
    }
    found.unwrap_or(StationaryRow::Field(field_idx[field_of[s]]))
  };
  let points: Vec<[usize; 2]> = (0..sizes[0])
    .flat_map(|a| (0..sizes[1]).map(move |b| [a, b]))
    .collect();
  let kinds: Vec<Vec<StationaryRow>> = points
    .iter()
    .map(|&i| (0..n).map(|s| row_of(i, s)).collect())
    .collect();

  let residual = |y: &[f64]| -> Result<Vec<f64>, InterpreterError> {
    let mut out = vec![0.0; total];
    let mut vars = vec![0.0; var_names.len()];
    for (pi, &i) in points.iter().enumerate() {
      for d0 in 0..=2 {
        for d1 in 0..=2 {
          for j in 0..n {
            if !used[var_index(d0, d1, j)] {
              continue;
            }
            let list0 = match (&upwind[0][j], d0, d1) {
              (Some(up), 1, 0) => &up[i[0]],
              _ => &taps[0][d0][i[0]],
            };
            let list1 = match (&upwind[1][j], d0, d1) {
              (Some(up), 0, 1) => &up[i[1]],
              _ => &taps[1][d1][i[1]],
            };
            let mut s = 0.0;
            for &(a, wa) in list0 {
              for &(b, wb) in list1 {
                s += wa * wb * y[pos([a, b]) + j];
              }
            }
            vars[var_index(d0, d1, j)] = s;
          }
        }
      }
      vars[9 * n] = coords[0][i[0]];
      vars[9 * n + 1] = coords[1][i[1]];
      let base = pos(i);
      for s in 0..n {
        out[base + s] = match kinds[pi][s] {
          StationaryRow::Field(e) if singular[0][i[0]] || singular[1][i[1]] => {
            // Two-point Gauss quadrature across the singular axes' cells.
            let offsets = [0, 1].map(|axis| {
              if singular[axis][i[axis]] {
                cell_gauss_offset(&coords[axis], i[axis])
              } else {
                0.0
              }
            });
            let f = fns[e].as_ref().unwrap();
            let mut sum = 0.0;
            for s0 in [-1.0, 1.0] {
              for s1 in [-1.0, 1.0] {
                vars[9 * n] = coords[0][i[0]] + s0 * offsets[0];
                vars[9 * n + 1] = coords[1][i[1]] + s1 * offsets[1];
                sum += f.eval(&vars)?;
              }
            }
            vars[9 * n] = coords[0][i[0]];
            vars[9 * n + 1] = coords[1][i[1]];
            sum / 4.0
          }
          StationaryRow::Field(e) => {
            let f = fns[e].as_ref().unwrap();
            let v = f.eval(&vars)?;
            if v.is_finite() {
              v
            } else {
              stationary_removable_limit(f, &vars, n, &coords, i)?
            }
          }
          StationaryRow::Boundary(e) => fns[e].as_ref().unwrap().eval(&vars)?,
          StationaryRow::NaturalFlux(axis, j) => {
            natural[axis][j].as_ref().unwrap().eval(&vars)?
          }
        };
      }
    }
    Ok(out)
  };

  // Jacobian structure: a point's rows read the points of its stencils.
  let reach: [usize; 2] = [0, 1].map(|axis| {
    stencils[axis]
      .iter()
      .flat_map(|per_point| {
        per_point
          .iter()
          .enumerate()
          .flat_map(|(i, st)| st.idx.iter().map(move |&g| g.abs_diff(i)))
      })
      .max()
      .unwrap_or(0)
  });
  let band = (reach[outer] * sizes[inner] + reach[inner] + 1) * n;
  // Column groups: points further apart than twice the reach along some
  // axis never feed the same row.
  let period = [2 * reach[0] + 1, 2 * reach[1] + 1];
  let mut groups: Vec<Vec<usize>> = vec![Vec::new(); period[0] * period[1]];
  for (pi, i) in points.iter().enumerate() {
    groups[(i[0] % period[0]) * period[1] + i[1] % period[1]].push(pi);
  }
  let reads = |row: [usize; 2], col: [usize; 2]| {
    row[0].abs_diff(col[0]) <= reach[0] && row[1].abs_diff(col[1]) <= reach[1]
  };

  let mut y = vec![0.0; total];
  let mut converged = false;
  for _ in 0..25 {
    let f0 = residual(&y)?;
    let scale = y.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    let mut jac = Band::new(total, band, band);
    let mut probe = y.clone();
    for group in &groups {
      for j in 0..n {
        let delta = f64::EPSILON.sqrt() * scale;
        for &pi in group {
          probe[pos(points[pi]) + j] += delta;
        }
        let fp = residual(&probe)?;
        for &pi in group {
          let col_pt = points[pi];
          let col = pos(col_pt) + j;
          probe[col] = y[col];
          let (a0, a1) = (
            col_pt[0].saturating_sub(reach[0]),
            (col_pt[0] + reach[0]).min(sizes[0] - 1),
          );
          let (b0, b1) = (
            col_pt[1].saturating_sub(reach[1]),
            (col_pt[1] + reach[1]).min(sizes[1] - 1),
          );
          for a in a0..=a1 {
            for b in b0..=b1 {
              if !reads([a, b], col_pt) {
                continue;
              }
              let rb = pos([a, b]);
              for s in 0..n {
                let v = (fp[rb + s] - f0[rb + s]) / delta;
                if !v.is_finite() {
                  return Ok(None);
                }
                if v != 0.0 {
                  jac.add(rb + s, col, v);
                }
              }
            }
          }
        }
      }
    }
    if !jac.factor() {
      return Ok(None);
    }
    let mut step: Vec<f64> = f0.iter().map(|v| -v).collect();
    jac.solve(&mut step);
    if step.iter().any(|v| !v.is_finite()) {
      return Ok(None);
    }
    let size = step.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (yi, d) in y.iter_mut().zip(&step) {
      *yi += d;
    }
    let new_scale = y.iter().fold(1e-300_f64, |m, v| m.max(v.abs()));
    if size <= 1e-9 * new_scale {
      converged = true;
      break;
    }
  }
  if !converged {
    return Ok(None);
  }

  // Interpolating functions over the declared variable order.
  let reals =
    |v: &[f64]| Expr::List(v.iter().map(|x| Expr::Real(*x)).collect());
  // The functions take their arguments in the unknowns' own order.
  let (first, second) = (0, 1);
  let domain = Expr::List(
    [first, second]
      .iter()
      .map(|&ax| {
        Expr::List(
          vec![Expr::Real(doms[ax].min), Expr::Real(doms[ax].max)].into(),
        )
      })
      .collect(),
  );
  let orders = Expr::List(vec![Expr::Integer(3), Expr::Integer(3)].into());
  let coords_expr =
    Expr::List(vec![reals(&coords[first]), reals(&coords[second])].into());
  let mut rules = Vec::with_capacity(all_names.len());
  for name in all_names {
    let Some(j) = u_names.iter().position(|u| u == name) else {
      rules.push(rule_expr(
        Expr::Identifier(name.clone()),
        Expr::Identifier(name.clone()),
      ));
      continue;
    };
    let grid: Vec<Expr> = (0..sizes[first])
      .map(|a| {
        let row: Vec<f64> = (0..sizes[second])
          .map(|b| {
            let mut i = [0, 0];
            i[first] = a;
            i[second] = b;
            y[pos(i) + j]
          })
          .collect();
        reals(&row)
      })
      .collect();
    rules.push(rule_expr(
      Expr::Identifier(name.clone()),
      call(
        "InterpolatingFunction",
        vec![
          domain.clone(),
          Expr::List(grid.into()),
          orders.clone(),
          coords_expr.clone(),
        ],
      ),
    ));
  }
  Ok(Some(Expr::List(vec![Expr::List(rules.into())].into())))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn fornberg_weights_reproduce_the_classic_stencils() {
    let w = fd_weights(0.0, &[-1.0, 0.0, 1.0], 2);
    assert!((w[0] - 1.0).abs() < 1e-12 && (w[1] + 2.0).abs() < 1e-12);
    let w = fd_weights(0.0, &[-2.0, -1.0, 0.0, 1.0, 2.0], 1);
    let want = [1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0];
    for (a, b) in w.iter().zip(want) {
      assert!((a - b).abs() < 1e-12, "{w:?}");
    }
  }

  #[test]
  fn banded_lu_solves_with_pivoting() {
    // [[0, 1, 0], [2, 1, 1], [0, 3, 4]] x = [1, 5, 10] has x = [1, 1, 7/4].
    let mut a = Band::new(3, 1, 1);
    for (i, j, v) in [
      (0, 1, 1.0),
      (1, 0, 2.0),
      (1, 1, 1.0),
      (1, 2, 1.0),
      (2, 1, 3.0),
      (2, 2, 4.0),
    ] {
      a.add(i, j, v);
    }
    assert!(a.factor());
    let mut b = vec![1.0, 5.0, 10.0];
    a.solve(&mut b);
    // Check A x == b.
    let x = b;
    let r = [x[1], 2.0 * x[0] + x[1] + x[2], 3.0 * x[1] + 4.0 * x[2]];
    for (got, want) in r.iter().zip([1.0, 5.0, 10.0]) {
      assert!((got - want).abs() < 1e-12, "{x:?}");
    }
  }
}
