//! A stiff fallback for `NDSolve`'s first-order systems.
//!
//! The explicit RK4 integrator diverges on a stiff system — the Oregonator
//! model of the Belousov–Zhabotinsky reaction, with rate constants 2500
//! times apart, say — long before its step is small enough to be stable.
//! Such a leg is integrated with Hairer & Wanner's Rodas4: a linearly
//! implicit, stiffly accurate order-4 Rosenbrock method with an embedded
//! order-3 error estimate, stable for any step size, whose Jacobian comes
//! from finite differences.

use super::*;

/// Relative and absolute local-error tolerances.
const RTOL: f64 = 1e-8;
const ATOL: f64 = 1e-10;

/// The longest step is the leg over this. On a stiff problem's slow
/// manifold the error estimate lets the step grow far beyond what the
/// solution between the accepted points can be recovered over (by the
/// method's continuous extension or by interpolation): `y' == -10^5 (y -
/// Cos[t])` took steps of 0.16, and its values between them were off by
/// 1e-4.
const MAX_STEP_FRACTION: f64 = 100.0;

/// Accepted plus rejected steps a leg may take before giving up. The
/// order-2 method needs ~500 steps per unit of `x` on a stiff problem whose
/// slow solution varies on a unit scale (`y' = -10^5 (y - Cos[x])`), so a
/// leg of a few hundred units must fit.
const MAX_STEPS: usize = 2_000_000;

/// The right-hand side `f(x, y)` of `y' = f(x, y)`; `None` where it cannot
/// be evaluated.
pub(super) type Rhs<'a> =
  dyn Fn(f64, &[f64]) -> Result<Option<Vec<f64>>, InterpreterError> + 'a;

/// The Jacobian `∂f/∂y` at `(x, y)` in closed form, where the system has
/// one; `None` asks for the finite-difference one.
pub(super) type Jac<'a> = dyn Fn(f64, &[f64]) -> Option<Vec<Vec<f64>>> + 'a;

/// Integrate `y' = f(x, y)` from `x_from` to `x_to` with adaptive
/// Rosenbrock steps. Returns every accepted point, starting at `x_from`, or
/// `None` when the right-hand side fails or the step size collapses.
pub(super) fn rosenbrock_leg(
  f: &Rhs,
  jac: Option<&Jac>,
  autonomous: bool,
  init: &[f64],
  x_from: f64,
  x_to: f64,
) -> Result<Option<Vec<(f64, Vec<f64>)>>, InterpreterError> {
  rosenbrock_leg_crossing(
    f,
    jac,
    autonomous,
    init,
    x_from,
    x_to,
    &|_, _, _, _| false,
  )
}

/// [`rosenbrock_leg`] ending after the first step `crossing` holds across
/// (see [`rosenbrock_leg_until`]).
pub(super) fn rosenbrock_leg_crossing(
  f: &Rhs,
  jac: Option<&Jac>,
  autonomous: bool,
  init: &[f64],
  x_from: f64,
  x_to: f64,
  crossing: &dyn Fn(f64, &[f64], f64, &[f64]) -> bool,
) -> Result<Option<Vec<(f64, Vec<f64>)>>, InterpreterError> {
  let (atol, rtol) = error_goals((ATOL, RTOL));
  rosenbrock_leg_until(
    f, jac, autonomous, init, x_from, x_to, MAX_STEPS, rtol, atol, crossing,
  )
}

/// [`rosenbrock_leg`] with its own tolerances, giving up after `max_steps`
/// accepted plus rejected steps — for a right-hand side so expensive (a
/// Newton solve per evaluation) that a leg crawling toward a singular
/// point must stop early. `autonomous` says `f` does not depend on `x`, so
/// its time derivative is zero rather than differenced.
#[allow(clippy::too_many_arguments)]
pub(super) fn rosenbrock_leg_limited(
  f: &Rhs,
  jac: Option<&Jac>,
  autonomous: bool,
  init: &[f64],
  x_from: f64,
  x_to: f64,
  max_steps: usize,
  rtol: f64,
  atol: f64,
) -> Result<Option<Vec<(f64, Vec<f64>)>>, InterpreterError> {
  rosenbrock_leg_until(
    f,
    jac,
    autonomous,
    init,
    x_from,
    x_to,
    max_steps,
    rtol,
    atol,
    &|_, _, _, _| false,
  )
}

/// [`rosenbrock_leg_limited`] that also ends after the first accepted step
/// across which `crossing(x0, y0, x1, y1)` holds — an event's condition
/// turning true. The leg then ends short of `x_to`, at that step's end, so
/// that an event which stops the integration is found before the steps go
/// on to the end of a long leg (and perhaps into trouble beyond the event).
#[allow(clippy::too_many_arguments)]
pub(super) fn rosenbrock_leg_until(
  f: &Rhs,
  jac: Option<&Jac>,
  autonomous: bool,
  init: &[f64],
  x_from: f64,
  x_to: f64,
  max_steps: usize,
  rtol: f64,
  atol: f64,
  crossing: &dyn Fn(f64, &[f64], f64, &[f64]) -> bool,
) -> Result<Option<Vec<(f64, Vec<f64>)>>, InterpreterError> {
  let n = init.len();
  let span = x_to - x_from;
  if span == 0.0 || n == 0 {
    return Ok(Some(vec![(x_from, init.to_vec())]));
  }
  let dir = span.signum();

  let mut x = x_from;
  let mut y = init.to_vec();
  let mut points = vec![(x, y.clone())];
  let Some(mut f0) = f(x, &y)? else {
    return Ok(None);
  };
  // A first step that changes `y` by about the tolerance.
  let scale0 = y
    .iter()
    .zip(&f0)
    .map(|(yi, fi)| fi.abs() / (atol + rtol * yi.abs()))
    .fold(0.0_f64, f64::max);
  let mut h = if scale0 > 0.0 {
    (0.8 * rtol.cbrt() / scale0).min(span.abs() / 10.0)
  } else {
    span.abs() / 100.0
  };
  let h_min = 16.0 * f64::EPSILON * x_from.abs().max(x_to.abs()).max(1.0);
  let mut failures = 0;
  let mut sparsity = JacobianSparsity::default();
  let mut prev_step: Option<DenseStep> = None;

  for _ in 0..max_steps {
    if (x_to - x) * dir <= h_min {
      return Ok(Some(points));
    }
    h = h.min((x_to - x).abs()).min(span.abs() / MAX_STEP_FRACTION);
    let hs = h * dir;

    // The Jacobian (in closed form where the system gives it, else by
    // forward differences) and the time derivative.
    let analytic = jac.and_then(|j| j(x, &y));
    let jacobian = if let Some(j) = analytic {
      j
    } else {
      let Some(j) = sparsity.jacobian(f, x, &y, &f0)? else {
        return Ok(None);
      };
      j
    };
    // Differenced over a step sized to the leg rather than to the current
    // step: the first steps of a leg starting at 0 are tiny, and a
    // right-hand side that solves constraints by Newton iteration is only
    // exact to its convergence tolerance, which a difference over a step of
    // 1e-12 blows up into a derivative of order one.
    let t: Vec<f64> = if autonomous {
      vec![0.0; n]
    } else {
      let dt = f64::EPSILON.sqrt() * x.abs().max(span.abs());
      let Some(ft) = f(x + dt * dir, &y)? else {
        return Ok(None);
      };
      ft.iter()
        .zip(&f0)
        .map(|(a, b)| (a - b) / (dt * dir))
        .collect()
    };

    // One Rodas4 step (Hairer & Wanner's stiffly accurate order-4
    // Rosenbrock method with an embedded order-3 solution): six linear
    // solves with W = I/(h γ) - J, the last stage's increment being the
    // error estimate.
    let inv_hg = 1.0 / (hs * RODAS_GAMMA);
    let w: Vec<Vec<f64>> = (0..n)
      .map(|i| {
        (0..n)
          .map(|j| f64::from(u8::from(i == j)) * inv_hg - jacobian[i][j])
          .collect()
      })
      .collect();
    let Some(lu) = MassLu::factor(w) else {
      h /= 2.0;
      if h < min_step_at(x) {
        return Ok(None);
      }
      continue;
    };
    // `MassLu::solve` answers `W·v = -c`.
    let solve = |b: Vec<f64>| -> Vec<f64> {
      lu.solve(&b.iter().map(|v| -v).collect::<Vec<_>>())
    };
    let mut ks: Vec<Vec<f64>> = Vec::with_capacity(6);
    let mut stage_failed = false;
    let mut u = y.clone();
    for stage in 0..6 {
      let (fu, tcoef) = if stage == 0 {
        (f0.clone(), RODAS_D[0])
      } else {
        // The stage point: y plus the a-combination of the previous
        // increments (stages 5 and 6 add the last increment to u).
        if stage <= 4 {
          u.clone_from(&y);
          for (k, kv) in ks.iter().enumerate() {
            let a = RODAS_A[stage - 1][k];
            if a != 0.0 {
              for i in 0..n {
                u[i] += a * kv[i];
              }
            }
          }
        } else {
          for i in 0..n {
            u[i] += ks[stage - 1][i];
          }
        }
        let tc = if stage <= 3 { RODAS_C[stage - 1] } else { 1.0 };
        let Some(fu) = f(x + tc * hs, &u)? else {
          stage_failed = true;
          break;
        };
        (fu, if stage <= 3 { RODAS_D[stage] } else { 0.0 })
      };
      let mut rhs: Vec<f64> =
        fu.iter().zip(&t).map(|(a, b)| a + hs * tcoef * b).collect();
      if stage > 0 {
        for (k, kv) in ks.iter().enumerate() {
          let c = RODAS_CC[stage - 1][k] / hs;
          if c != 0.0 {
            for i in 0..n {
              rhs[i] += c * kv[i];
            }
          }
        }
      }
      ks.push(solve(rhs));
    }
    if stage_failed {
      failures += 1;
      if failures > MAX_EVALUATION_FAILURES {
        return Ok(None);
      }
      h /= 4.0;
      continue;
    }
    let y_new: Vec<f64> = (0..n).map(|i| u[i] + ks[5][i]).collect();
    // The weighted root-mean-square norm of the error, as in Hairer &
    // Wanner's codes: a max norm lets one component's estimate hold the
    // whole step back.
    let error = ((0..n)
      .map(|i| {
        let e = ks[5][i] / (atol + rtol * y[i].abs().max(y_new[i].abs()));
        e * e
      })
      .sum::<f64>()
      / n as f64)
      .sqrt();
    if !error.is_finite() {
      h /= 4.0;
      if h < min_step_at(x) {
        return Ok(None);
      }
      continue;
    }
    let factor = (0.9 * error.powf(-0.25)).clamp(0.2, 6.0);
    if error > 1.0 {
      h *= factor;
      if h < min_step_at(x) {
        return Ok(None);
      }
      continue;
    }
    let Some(f_new) = f(x + hs, &y_new)? else {
      failures += 1;
      if failures > MAX_EVALUATION_FAILURES {
        return Ok(None);
      }
      h /= 4.0;
      continue;
    };
    let step = DenseStep::new(x, hs, &y, &y_new, &ks);
    let x_prev = x;
    x += hs;
    if (x_to - x) * dir <= h_min {
      x = x_to;
    }
    grade_points(&mut points, prev_step.as_ref(), &step);
    let crossed = crossing(x_prev, &y, x, &y_new);
    y = y_new;
    f0 = f_new;
    points.push((x, y.clone()));
    if crossed {
      return Ok(Some(points));
    }
    prev_step = Some(step);
    h *= factor;
  }
  Ok(None)
}

/// Rodas4's continuous extension (Hairer & Wanner's `RODAS`, `D21`…`D35`):
/// the solution inside a step from its two ends and two combinations of the
/// stage increments, accurate to third order.
const RODAS_DENSE: [[f64; 5]; 2] = [
  [
    10.12623508344586,
    -7.487995877610167,
    -34.80091861555747,
    -7.992771707568823,
    1.025137723295662,
  ],
  [
    -0.6762803392801253,
    6.087714651678606,
    16.43084320892478,
    24.76722511418386,
    -6.594389125716872,
  ],
];

/// One accepted step and what its continuous extension needs.
pub(super) struct DenseStep {
  x0: f64,
  h: f64,
  y0: Vec<f64>,
  y1: Vec<f64>,
  c2: Vec<f64>,
  c3: Vec<f64>,
}

impl DenseStep {
  fn new(x0: f64, h: f64, y0: &[f64], y1: &[f64], ks: &[Vec<f64>]) -> Self {
    let combine = |w: &[f64; 5]| -> Vec<f64> {
      (0..y0.len())
        .map(|i| (0..5).map(|j| w[j] * ks[j][i]).sum())
        .collect()
    };
    Self {
      x0,
      h,
      y0: y0.to_vec(),
      y1: y1.to_vec(),
      c2: combine(&RODAS_DENSE[0]),
      c3: combine(&RODAS_DENSE[1]),
    }
  }

  /// The solution at `x`, inside the step.
  pub(super) fn at(&self, x: f64) -> Vec<f64> {
    let s = (x - self.x0) / self.h;
    (0..self.y0.len())
      .map(|i| {
        (1.0 - s) * self.y0[i]
          + s * (self.y1[i] + (1.0 - s) * (self.c2[i] + s * self.c3[i]))
      })
      .collect()
  }
}

/// How much longer one interval of the returned grid may be than the next.
const GRADE: f64 = 3.0;

/// The solution is handed back as values on the accepted points, which a
/// cubic interpolates four at a time. A long step right next to a short one
/// (a steady state that a step change in a control abruptly ends, the step
/// size collapsing there) makes such a cubic swing far outside the data, so
/// the long step gets intermediate points from its continuous extension,
/// spaced to grow by at most [`GRADE`] from the short step's length. `step`
/// is the step just accepted, whose start is `points`' last point.
fn grade_points(
  points: &mut Vec<(f64, Vec<f64>)>,
  prev: Option<&DenseStep>,
  step: &DenseStep,
) {
  let short = step.h.abs();
  let dir = step.h.signum();
  if let Some(prev) = prev {
    let long = prev.h.abs();
    if long > GRADE * short {
      // The end of the previous step, finer toward its end.
      let Some(last) = points.pop() else { return };
      let mut offsets = Vec::new();
      let mut d = short * GRADE;
      while d < long / GRADE.sqrt() {
        offsets.push(d);
        d *= GRADE;
      }
      for d in offsets.into_iter().rev() {
        let xq = last.0 - dir * d;
        points.push((xq, prev.at(xq)));
      }
      points.push(last);
    } else if short > GRADE * long {
      // The start of this step, coarser away from its start.
      let start = step.x0;
      let mut d = long * GRADE;
      while d < short / GRADE.sqrt() {
        let xq = start + dir * d;
        points.push((xq, step.at(xq)));
        d *= GRADE;
      }
    }
  }
}

/// Rodas4 (Hairer & Wanner, as tabulated in DifferentialEquations.jl):
/// γ, the stage times c2..c4, the time-derivative weights d1..d4, the
/// stage combinations a and the increment couplings C.
pub(super) const RODAS_GAMMA: f64 = 0.25;
pub(super) const RODAS_C: [f64; 3] = [0.386, 0.21, 0.63];
pub(super) const RODAS_D: [f64; 4] = [0.25, -0.1043, 0.1035, -0.0362];
pub(super) const RODAS_A: [[f64; 4]; 4] = [
  [1.544, 0.0, 0.0, 0.0],
  [0.9466785280815826, 0.2557011698983284, 0.0, 0.0],
  [
    3.314825187068521,
    2.896124015972201,
    0.9986419139977817,
    0.0,
  ],
  [
    1.221224509226641,
    6.019134481288629,
    12.53708332932087,
    -0.687886036105895,
  ],
];
pub(super) const RODAS_CC: [[f64; 5]; 5] = [
  [-5.6688, 0.0, 0.0, 0.0, 0.0],
  [-2.430093356833875, -0.2063599157091915, 0.0, 0.0, 0.0],
  [
    -0.1073529058151375,
    -9.594562251023355,
    -20.47028614809616,
    0.0,
    0.0,
  ],
  [
    7.496443313967647,
    -10.24680431464352,
    -33.99990352819905,
    11.7089089320616,
    0.0,
  ],
  [
    8.083246795921522,
    -7.981132988064893,
    -31.52159432874371,
    16.31930543123136,
    -6.058818238834054,
  ],
];

/// The sparsity of a large system's Jacobian, learned from full
/// Jacobians, and the column groups (Curtis, Powell & Reid) whose columns
/// touch disjoint rows, so that one evaluation of `f` differences a whole
/// group. A method-of-lines system, each equation coupling a few
/// neighbors, then costs a handful of evaluations per Jacobian instead of
/// one per unknown. The full Jacobian is recomputed every
/// `JACOBIAN_PATTERN_REFRESH` uses and its pattern merged in, so an entry
/// that happened to vanish where the pattern was taken is soon picked up.
#[derive(Default)]
struct JacobianSparsity {
  /// For each column, the rows where it has been seen nonzero.
  rows: Vec<Vec<usize>>,
  groups: Vec<Vec<usize>>,
  uses: usize,
}

const JACOBIAN_PATTERN_REFRESH: usize = 25;

impl JacobianSparsity {
  fn jacobian(
    &mut self,
    f: &Rhs,
    x: f64,
    y: &[f64],
    f0: &[f64],
  ) -> Result<Option<Vec<Vec<f64>>>, InterpreterError> {
    let n = y.len();
    let refresh = self.uses.is_multiple_of(JACOBIAN_PATTERN_REFRESH);
    self.uses += 1;
    if n < 16 || refresh || self.groups.is_empty() {
      let Some(jac) = jacobian(f, x, y, f0)? else {
        return Ok(None);
      };
      if n >= 16 {
        self.learn(&jac);
      }
      return Ok(Some(jac));
    }
    let mut jac = vec![vec![0.0; n]; n];
    let mut probe = y.to_vec();
    for group in &self.groups {
      let deltas: Vec<f64> = group
        .iter()
        .map(|&j| f64::EPSILON.sqrt() * y[j].abs().max(1e-5))
        .collect();
      for (&j, d) in group.iter().zip(&deltas) {
        probe[j] = y[j] + d;
      }
      let Some(fg) = f(x, &probe)? else {
        return Ok(None);
      };
      for (&j, d) in group.iter().zip(&deltas) {
        probe[j] = y[j];
        for &i in &self.rows[j] {
          jac[i][j] = (fg[i] - f0[i]) / d;
        }
      }
    }
    Ok(Some(jac))
  }

  /// Merge a full Jacobian's nonzero pattern in and regroup the columns
  /// greedily; when grouping saves little, keep differencing column by
  /// column (no groups).
  fn learn(&mut self, jac: &[Vec<f64>]) {
    let n = jac.len();
    if self.rows.len() != n {
      self.rows = vec![Vec::new(); n];
    }
    for (j, rows) in self.rows.iter_mut().enumerate() {
      for (i, row) in jac.iter().enumerate() {
        if row[j] != 0.0 && !rows.contains(&i) {
          rows.push(i);
        }
      }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut taken: Vec<Vec<bool>> = Vec::new();
    for j in 0..n {
      let slot = taken
        .iter()
        .position(|rows| self.rows[j].iter().all(|&i| !rows[i]));
      let g = if let Some(g) = slot {
        g
      } else {
        groups.push(Vec::new());
        taken.push(vec![false; n]);
        groups.len() - 1
      };
      groups[g].push(j);
      for &i in &self.rows[j] {
        taken[g][i] = true;
      }
    }
    self.groups = if groups.len() * 2 <= n {
      groups
    } else {
      Vec::new()
    };
  }
}

/// `∂f/∂y` at `(x, y)` by forward differences, given `f0 = f(x, y)`.
fn jacobian(
  f: &Rhs,
  x: f64,
  y: &[f64],
  f0: &[f64],
) -> Result<Option<Vec<Vec<f64>>>, InterpreterError> {
  let n = y.len();
  let mut jac = vec![vec![0.0; n]; n];
  let mut probe = y.to_vec();
  for j in 0..n {
    let delta = f64::EPSILON.sqrt() * y[j].abs().max(1e-5);
    probe[j] = y[j] + delta;
    let Some(fj) = f(x, &probe)? else {
      return Ok(None);
    };
    probe[j] = y[j];
    for i in 0..n {
      jac[i][j] = (fj[i] - f0[i]) / delta;
    }
  }
  Ok(Some(jac))
}

/// The shortest step from `x` that still counts as one: a few units in the
/// last place of `x` itself. Measured at the current point rather than at
/// the leg's far end, so that a fast transient right at a start of 0 (a rate
/// that is huge only while the state is still tiny) can take the minute
/// steps it needs however long the whole leg is; at `x == 0` any positive
/// step moves on.
fn min_step_at(x: f64) -> f64 {
  (16.0 * f64::EPSILON * x.abs()).max(f64::MIN_POSITIVE)
}

/// Steps the explicit adaptive fallback may take before handing a leg to
/// the stiff method.
const MAX_EXPLICIT_STEPS: usize = 1_000_000;

/// Steps of a leg whose right-hand side cannot be evaluated (the state
/// left the domain of a `Log`, or an algebraic constraint has no root
/// there) before the leg is given up. Shrinking the step and growing it
/// again after each success would otherwise probe the boundary for up to
/// the whole step budget — and each failed evaluation of a DAE's
/// constraints is a full failing Newton run.
const MAX_EVALUATION_FAILURES: usize = 20;

/// Integrate `y' = f(x, y)` from `x_from` to `x_to` with the adaptive
/// Dormand–Prince 5(4) pair — the explicit fallback for a leg the fixed RK4
/// grid cannot follow, such as a spiking membrane model whose fast phases
/// last a fraction of a nominal step. `None` when the right-hand side fails
/// or the steps the error control asks for collapse (a stiff system, left
/// to [`rosenbrock_leg`]).
pub(super) fn dormand_prince_leg(
  f: &Rhs,
  init: &[f64],
  x_from: f64,
  x_to: f64,
  detect_stiffness: bool,
) -> Result<Option<Vec<(f64, Vec<f64>)>>, InterpreterError> {
  let (points, end) = dormand_prince_leg_until(
    f,
    init,
    x_from,
    x_to,
    detect_stiffness,
    &|_, _, _, _| false,
    0,
  )?;
  Ok(matches!(end, LegEnd::Done).then_some(points))
}

/// How a [`dormand_prince_leg_until`] leg ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum LegEnd {
  /// It reached `x_to`.
  Done,
  /// It stopped at the first point where `crossing` holds.
  Event,
  /// The error control found the system stiff.
  Stiff,
  /// The right-hand side failed or the step size collapsed.
  Failed,
}

/// Coefficients of the Dormand–Prince pair's continuous extension (Hairer,
/// Nørsett & Wanner, `dopri5`): the fourth-order interpolant inside a step.
const DENSE: [f64; 7] = [
  -12715105075.0 / 11282082432.0,
  0.0,
  87487479700.0 / 32700410799.0,
  -10690763975.0 / 1880347072.0,
  701980252875.0 / 199316789632.0,
  -1453857185.0 / 822651844.0,
  69997945.0 / 29380423.0,
];

/// The state at `x0 + theta h` inside the accepted step from `(x0, y0)` to
/// `y1` whose seven stages are `k` (the last one at the step's end).
fn dense_state(
  y0: &[f64],
  y1: &[f64],
  k: &[Vec<f64>],
  h: f64,
  theta: f64,
) -> Vec<f64> {
  (0..y0.len())
    .map(|i| {
      let diff = y1[i] - y0[i];
      let b = h * k[0][i] - diff;
      let c = diff - h * k[6][i] - b;
      let d = h * (0..7).map(|j| DENSE[j] * k[j][i]).sum::<f64>();
      y0[i]
        + theta * (diff + (1.0 - theta) * (b + theta * (c + (1.0 - theta) * d)))
    })
    .collect()
}

/// [`dormand_prince_leg`] that also ends at the first point where
/// `crossing(x0, y0, x1, y1)` holds across a step — an event's condition
/// turning true. The crossing is located on the step's continuous extension
/// and the leg ends with a step to it. Returns the points reached, also when
/// the leg could not be finished, and how it ended.
///
/// `interior` points from the continuous extension are added inside every
/// step: an interpolation through the accepted points alone is far less
/// accurate between them than the steps are at them.
#[allow(clippy::too_many_arguments)]
pub(super) fn dormand_prince_leg_until(
  f: &Rhs,
  init: &[f64],
  x_from: f64,
  x_to: f64,
  detect_stiffness: bool,
  crossing: &dyn Fn(f64, &[f64], f64, &[f64]) -> bool,
  interior: usize,
) -> Result<(Vec<(f64, Vec<f64>)>, LegEnd), InterpreterError> {
  let (atol, rtol) = error_goals((ATOL, RTOL));
  const C: [f64; 7] =
    [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0];
  const A: [[f64; 6]; 7] = [
    [0.0; 6],
    [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
    [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
    [
      19372.0 / 6561.0,
      -25360.0 / 2187.0,
      64448.0 / 6561.0,
      -212.0 / 729.0,
      0.0,
      0.0,
    ],
    [
      9017.0 / 3168.0,
      -355.0 / 33.0,
      46732.0 / 5247.0,
      49.0 / 176.0,
      -5103.0 / 18656.0,
      0.0,
    ],
    [
      35.0 / 384.0,
      0.0,
      500.0 / 1113.0,
      125.0 / 192.0,
      -2187.0 / 6784.0,
      11.0 / 84.0,
    ],
  ];
  // Fifth-order weights (the last stage's row) minus the fourth-order ones.
  const E: [f64; 7] = [
    71.0 / 57600.0,
    0.0,
    -71.0 / 16695.0,
    71.0 / 1920.0,
    -17253.0 / 339200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
  ];

  let n = init.len();
  let span = x_to - x_from;
  if span == 0.0 || n == 0 {
    return Ok((vec![(x_from, init.to_vec())], LegEnd::Done));
  }
  let dir = span.signum();
  let mut x = x_from;
  let mut y = init.to_vec();
  let mut points = vec![(x, y.clone())];
  let Some(mut k0) = f(x, &y)? else {
    return Ok((points, LegEnd::Failed));
  };
  let scale0 = y
    .iter()
    .zip(&k0)
    .map(|(yi, fi)| fi.abs() / (atol + rtol * yi.abs()))
    .fold(0.0_f64, f64::max);
  let mut h = if scale0 > 0.0 {
    (0.1 * scale0.powf(-0.2)).min(span.abs() / 10.0)
  } else {
    span.abs() / 100.0
  };
  // A leg taken adaptively for its goals still looks at least as closely as
  // the fixed grid does, so that no narrow feature (a pulse the solution
  // rests before) is stepped over, and keeps to `MaxStepSize`.
  let longest = if goals_beat_the_grid() {
    STEP_HINT
      .with(std::cell::Cell::get)
      .unwrap_or(f64::INFINITY)
      .min(span.abs() / 1000.0)
      .max(span.abs() / (MAX_EXPLICIT_STEPS / 2) as f64)
  } else {
    f64::INFINITY
  };
  let h_min = 16.0 * f64::EPSILON * x_from.abs().max(x_to.abs()).max(1.0);
  let (mut stiff_steps, mut calm_steps) = (0, 0);
  let mut failures = 0;

  for _ in 0..MAX_EXPLICIT_STEPS {
    if (x_to - x) * dir <= h_min {
      return Ok((points, LegEnd::Done));
    }
    h = h.min((x_to - x).abs()).min(longest);
    if h < min_step_at(x) {
      return Ok((points, LegEnd::Failed));
    }
    let hs = h * dir;
    let mut k: Vec<Vec<f64>> = Vec::with_capacity(7);
    k.push(k0.clone());
    let mut failed = false;
    // The sixth stage's argument, for the stiffness estimate below.
    let mut y_stage6 = Vec::new();
    for stage in 1..7 {
      let ys: Vec<f64> = (0..n)
        .map(|i| {
          y[i] + hs * (0..stage).map(|j| A[stage][j] * k[j][i]).sum::<f64>()
        })
        .collect();
      if stage == 5 {
        y_stage6.clone_from(&ys);
      }
      match f(x + C[stage] * hs, &ys)? {
        Some(ks) if ks.iter().all(|v| v.is_finite()) => k.push(ks),
        _ => {
          failed = true;
          break;
        }
      }
    }
    if failed {
      failures += 1;
      if failures > MAX_EVALUATION_FAILURES {
        return Ok((points, LegEnd::Failed));
      }
      h /= 4.0;
      continue;
    }
    // The fifth-order solution is the last stage's argument (FSAL).
    let y_new: Vec<f64> = (0..n)
      .map(|i| y[i] + hs * (0..6).map(|j| A[6][j] * k[j][i]).sum::<f64>())
      .collect();
    let error = (0..n)
      .map(|i| {
        let e = (hs * (0..7).map(|j| E[j] * k[j][i]).sum::<f64>()).abs();
        e / (atol + rtol * y[i].abs().max(y_new[i].abs()))
      })
      .fold(0.0_f64, f64::max);
    if !error.is_finite() {
      h /= 4.0;
      continue;
    }
    let factor = (0.9 * error.powf(-0.2)).clamp(0.2, 5.0);
    if error > 1.0 {
      h *= factor;
      continue;
    }
    // Hairer's stiffness detection: the last two stages share the abscissa
    // x + h, so |k7 - k6| / |y7 - y6| estimates the Jacobian's dominant
    // eigenvalue. When h |λ| keeps reaching the stability boundary the
    // explicit method only crawls on, so the leg is left to the stiff one.
    // The step size hovers around that boundary, so the count of stiff
    // steps is only reset after six calm ones in a row.
    let num: f64 = (0..n).map(|i| (k[6][i] - k[5][i]).powi(2)).sum();
    let den: f64 = (0..n).map(|i| (y_new[i] - y_stage6[i]).powi(2)).sum();
    if detect_stiffness && den > 0.0 && h * h * num > 3.25 * 3.25 * den {
      calm_steps = 0;
      stiff_steps += 1;
      if stiff_steps >= 15 {
        return Ok((points, LegEnd::Stiff));
      }
    } else {
      calm_steps += 1;
      if calm_steps >= 6 {
        stiff_steps = 0;
      }
    }
    let x_new = if (x_to - (x + hs)) * dir <= h_min {
      x_to
    } else {
      x + hs
    };
    if crossing(x, &y, x_new, &y_new) {
      // The first point of the step where the condition holds, bisected on
      // the continuous extension, and a step to it.
      let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
      for _ in 0..50 {
        let mid = f64::midpoint(lo, hi);
        let ym = dense_state(&y, &y_new, &k, hs, mid);
        if crossing(x, &y, x + mid * hs, &ym) {
          hi = mid;
        } else {
          lo = mid;
        }
      }
      let (x_event, y_event) = if hi >= 1.0 {
        (x_new, y_new.clone())
      } else {
        let he = hi * hs;
        let mut ke: Vec<Vec<f64>> = vec![k[0].clone()];
        for stage in 1..7 {
          let ys: Vec<f64> = (0..n)
            .map(|i| {
              y[i]
                + he * (0..stage).map(|j| A[stage][j] * ke[j][i]).sum::<f64>()
            })
            .collect();
          match f(x + C[stage] * he, &ys)? {
            Some(ks) if ks.iter().all(|v| v.is_finite()) => ke.push(ks),
            _ => break,
          }
        }
        let y_step = if ke.len() == 7 {
          (0..n)
            .map(|i| {
              y[i] + he * (0..6).map(|j| A[6][j] * ke[j][i]).sum::<f64>()
            })
            .collect()
        } else {
          dense_state(&y, &y_new, &k, hs, hi)
        };
        (x + he, y_step)
      };
      for j in 1..=interior {
        let theta = hi * j as f64 / (interior + 1) as f64;
        points.push((x + theta * hs, dense_state(&y, &y_new, &k, hs, theta)));
      }
      points.push((x_event, y_event));
      return Ok((points, LegEnd::Event));
    }
    for j in 1..=interior {
      let theta = j as f64 / (interior + 1) as f64;
      points.push((x + theta * hs, dense_state(&y, &y_new, &k, hs, theta)));
    }
    x = x_new;
    y = y_new;
    k0 = k.pop().unwrap_or_default();
    points.push((x, y.clone()));
    h *= factor;
  }
  Ok((points, LegEnd::Failed))
}

#[cfg(test)]
mod tests {
  use super::*;

  // The leg stops where the condition first holds, located on the
  // continuous extension: y' = y crosses 2 at log 2.
  #[test]
  fn dormand_prince_stops_at_a_crossing() {
    let growth = |_: f64, y: &[f64]| Ok(Some(vec![y[0]]));
    let (points, end) = dormand_prince_leg_until(
      &growth,
      &[1.0],
      0.0,
      5.0,
      false,
      &|_, _, _, y1| y1[0] >= 2.0,
      0,
    )
    .unwrap();
    assert_eq!(end, LegEnd::Event);
    let (x, y) = points.last().unwrap();
    // Within the fourth-order interpolant's error at the 1e-8 tolerance.
    assert!((x - 2.0f64.ln()).abs() < 1e-7, "{x}");
    assert!((y[0] - 2.0).abs() < 1e-7, "{y:?}");
  }

  // The stiff method resolves a slow solution under a fast relaxation
  // (`y' = -10^5 (y - cos x)`) over a long leg without running out of steps.
  #[test]
  fn rodas4_is_accurate_and_takes_few_steps() {
    // y' = -y: e^-1 at 1, within the tolerance.
    let decay = |_: f64, y: &[f64]| Ok(Some(vec![-y[0]]));
    let points = rosenbrock_leg(&decay, None, false, &[1.0], 0.0, 1.0)
      .unwrap()
      .expect("integrates");
    let err = (points.last().unwrap().1[0] - (-1.0f64).exp()).abs();
    assert!(err < 1e-8, "{err}");
    // A stiff linear pair with eigenvalues -1 and -10^4: an order-4
    // method follows the slow mode in far fewer steps than an order-2 one
    // (about 3000 here).
    let pair = |_: f64, y: &[f64]| {
      Ok(Some(vec![-y[0] + 9999.0 * y[1], -10000.0 * y[1]]))
    };
    let points = rosenbrock_leg(&pair, None, false, &[1.0, 1.0], 0.0, 10.0)
      .unwrap()
      .expect("integrates");
    // y1 = (2 e^-x - e^(-10^4 x)), y2 = e^(-10^4 x).
    let y = &points.last().unwrap().1;
    assert!((y[0] - 2.0 * (-10.0f64).exp()).abs() < 1e-8, "{y:?}");
    assert!(points.len() < 600, "{} steps", points.len());
  }

  #[test]
  fn long_stiff_leg_completes() {
    let stiff = |x: f64, y: &[f64]| Ok(Some(vec![-1e5 * (y[0] - x.cos())]));
    let points = rosenbrock_leg(&stiff, None, false, &[0.0], 0.0, 300.0)
      .unwrap()
      .expect("integrates");
    let (x, y) = points.last().unwrap();
    assert_eq!(*x, 300.0);
    // y = cos x + 10^-5 sin x + O(10^-10).
    let err = (y[0] - (300.0f64.cos() + 1e-5 * 300.0f64.sin())).abs();
    assert!(err < 1e-7, "{err}");
  }

  // A right-hand side known not to read `x` is not differenced in time: of
  // one that is exact only to rounding noise (a Newton solve per
  // evaluation), that difference is the noise blown up, which held the
  // steps of a slow solution far below what it allows.
  #[test]
  fn autonomous_leg_ignores_noise_in_time() {
    let calls = std::cell::Cell::new(0u64);
    let noisy = |_: f64, y: &[f64]| {
      calls.set(calls.get() + 1);
      let k = calls.get().wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11;
      let noise = 1e-12 * ((k as f64) / ((1u64 << 53) as f64) - 0.5);
      Ok(Some(vec![-y[0] / 100.0 + noise]))
    };
    // The exact Jacobian, so that only the time derivative sees the noise.
    let jac = |_: f64, _: &[f64]| Some(vec![vec![-0.01]]);
    let run = |autonomous: bool| {
      rosenbrock_leg(&noisy, Some(&jac), autonomous, &[1.0], 0.0, 1000.0)
        .unwrap()
        .expect("integrates")
    };
    let differenced = run(false);
    let autonomous = run(true);
    let end = autonomous.last().unwrap();
    assert_eq!(end.0, 1000.0);
    assert!((end.1[0] - (-10.0f64).exp()).abs() < 1e-6, "{:?}", end.1);
    assert!(
      autonomous.len() * 2 < differenced.len(),
      "{} vs {} steps",
      autonomous.len(),
      differenced.len()
    );
  }

  // A right-hand side with no value past x = 1 makes both legs give up
  // after a bounded number of evaluations instead of probing the boundary
  // with ever smaller steps for the whole step budget.
  #[test]
  fn undefined_right_hand_side_gives_up_quickly() {
    let calls = std::cell::Cell::new(0usize);
    let undefined_past_one = |x: f64, y: &[f64]| {
      calls.set(calls.get() + 1);
      Ok((x <= 1.0).then(|| vec![-y[0]]))
    };
    assert!(
      dormand_prince_leg(&undefined_past_one, &[1.0], 0.0, 10.0, true)
        .unwrap()
        .is_none()
    );
    assert!(calls.get() < 5_000, "{} evaluations", calls.get());
    calls.set(0);
    assert!(
      rosenbrock_leg(&undefined_past_one, None, false, &[1.0], 0.0, 10.0)
        .unwrap()
        .is_none()
    );
    assert!(calls.get() < 5_000, "{} evaluations", calls.get());
  }

  // A stiff system makes the explicit leg give up quickly so the stiff
  // method takes over; a non-stiff one integrates to the end.
  #[test]
  fn explicit_leg_detects_stiffness() {
    let stiff = |x: f64, y: &[f64]| Ok(Some(vec![-1e5 * (y[0] - x.cos())]));
    assert!(
      dormand_prince_leg(&stiff, &[1.0], 0.0, 300.0, true)
        .unwrap()
        .is_none()
    );
    let decay = |_: f64, y: &[f64]| Ok(Some(vec![-y[0]]));
    let points = dormand_prince_leg(&decay, &[1.0], 0.0, 10.0, true)
      .unwrap()
      .expect("integrates");
    assert!((points.last().unwrap().1[0] - (-10.0f64).exp()).abs() < 1e-9);
  }
}
