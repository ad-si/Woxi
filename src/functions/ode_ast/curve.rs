//! Implicit curves for `NDSolve`.
//!
//! A system whose algebraic equations (no derivative in them) leave exactly
//! one degree of freedom, closed by equations in the first derivatives —
//! typically a unit-speed condition —
//!
//! ```text
//! {x[s]^2 + y[s]^2 == 1, x'[s]^2 + y'[s]^2 == 1,
//!  x[0] == 1, y[0] == 0, x'[0] == 0, y'[0] == 1}
//! ```
//!
//! traces a curve `g(y) == 0` parameterized by arclength. The tangent
//! `y'` solves `J_g(y) y' == 0` together with the derivative equations
//! (Newton's method, started from the previous tangent so the direction
//! stays continuous and the stated `y'(s0)` picks the orientation). The
//! curve is advanced with RK4 and every step is projected back onto
//! `g(y) == 0`.

use super::*;

/// Number of steps the whole requested interval is nominally cut into, as
/// for the ordinary integrator.
const NOMINAL_STEPS: f64 = 1000.0;
const MAX_NEWTON_ITERATIONS: usize = 50;
/// A Newton correction this small (relative to the unknowns) is the last
/// one: with quadratic convergence what is left after it is below rounding.
/// The residual itself cannot tell — with large coefficients (a spectral
/// collocation matrix) rounding alone keeps it far above any fixed bound.
const NEWTON_CONVERGED: f64 = 1e-9;
/// The longest step is the whole interval over this.
const MAX_STEP_DIVISIONS: f64 = 10.0;
/// Projected points from the step's cubic inside a step longer than the
/// nominal one.
const INTERIOR_POINTS: usize = 3;

struct Curve {
  /// Residuals of the algebraic equations over `[x, y…, y'…]`.
  algebraic: Vec<NumFn>,
  /// How each algebraic residual's derivatives in `y` are found; `None`
  /// when one of them can only be differenced.
  algebraic_jacobian: Option<Vec<JacobianRow>>,
  /// Residuals of the derivative equations over `[x, y…, y'…]`.
  derivative: Vec<NumFn>,
  /// Whether every derivative residual has a [`NumFn::gradient`].
  derivative_gradients: bool,
  n: usize,
  /// `WhenEvent`s on the curve, with what they need to be evaluated.
  events: Vec<StateEvent>,
  funcs: Vec<SysFunc>,
  var_names: Vec<String>,
  x_name: String,
}

/// The derivatives of one algebraic residual in the unknowns.
enum JacobianRow {
  /// Read off the compiled residual itself ([`NumFn::gradient`]).
  Gradient,
  /// Taken symbolically, one per unknown (`None` where the residual does not
  /// read it).
  Symbolic(Vec<Option<NumFn>>),
}

/// The largest absolute value.
fn max_abs(v: &[f64]) -> f64 {
  v.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

impl Curve {
  fn vars(&self, x: f64, y: &[f64], p: &[f64]) -> Vec<f64> {
    let mut v = Vec::with_capacity(1 + 2 * self.n);
    v.push(x);
    v.extend_from_slice(y);
    v.extend_from_slice(p);
    v
  }

  fn constraint(
    &self,
    x: f64,
    y: &[f64],
  ) -> Result<Vec<f64>, InterpreterError> {
    let vars = self.vars(x, y, &vec![0.0; self.n]);
    self.algebraic.iter().map(|g| g.eval(&vars)).collect()
  }

  /// Jacobian of the algebraic equations with respect to `y`.
  fn jacobian(
    &self,
    x: f64,
    y: &[f64],
  ) -> Result<Vec<Vec<f64>>, InterpreterError> {
    if let Some(rows) = &self.algebraic_jacobian {
      let vars = self.vars(x, y, &vec![0.0; self.n]);
      return rows
        .iter()
        .zip(&self.algebraic)
        .map(|(row, g)| match row {
          JacobianRow::Gradient => Ok(g.gradient(&vars).map_or_else(
            || vec![f64::NAN; self.n],
            |d| d[1..=self.n].to_vec(),
          )),
          JacobianRow::Symbolic(entries) => entries
            .iter()
            .map(|d| d.as_ref().map_or(Ok(0.0), |d| d.eval(&vars)))
            .collect(),
        })
        .collect();
    }
    let mut jac = vec![vec![0.0; self.n]; self.algebraic.len()];
    let mut probe = y.to_vec();
    for j in 0..self.n {
      let h = 1e-6 * (1.0 + y[j].abs());
      probe[j] = y[j] + h;
      let hi = self.constraint(x, &probe)?;
      probe[j] = y[j] - h;
      let lo = self.constraint(x, &probe)?;
      probe[j] = y[j];
      for (i, row) in jac.iter_mut().enumerate() {
        row[j] = (hi[i] - lo[i]) / (2.0 * h);
      }
    }
    Ok(jac)
  }

  /// Jacobian of the derivative equations with respect to `y'`.
  fn derivative_jacobian(
    &self,
    x: f64,
    y: &[f64],
    p: &[f64],
  ) -> Result<Vec<Vec<f64>>, InterpreterError> {
    if self.derivative_gradients {
      let vars = self.vars(x, y, p);
      return Ok(
        self
          .derivative
          .iter()
          .filter_map(|h| h.gradient(&vars))
          .map(|mut d| d.split_off(1 + self.n))
          .collect(),
      );
    }
    let mut probe = p.to_vec();
    let mut rows = vec![vec![0.0; self.n]; self.derivative.len()];
    for j in 0..self.n {
      let h = 1e-6 * (1.0 + p[j].abs());
      probe[j] = p[j] + h;
      let hi = self.vars(x, y, &probe);
      probe[j] = p[j] - h;
      let lo = self.vars(x, y, &probe);
      probe[j] = p[j];
      for (row, hf) in rows.iter_mut().zip(&self.derivative) {
        row[j] = (hf.eval(&hi)? - hf.eval(&lo)?) / (2.0 * h);
      }
    }
    Ok(rows)
  }

  /// The tangent `y'` at `(x, y)`, found by Newton's method from `guess`.
  fn tangent(
    &self,
    x: f64,
    y: &[f64],
    guess: &[f64],
  ) -> Result<Option<Vec<f64>>, InterpreterError> {
    let jac = self.jacobian(x, y)?;
    let mut p = guess.to_vec();
    let residual = |p: &[f64]| -> Result<Vec<f64>, InterpreterError> {
      let mut r: Vec<f64> = jac
        .iter()
        .map(|row| row.iter().zip(p).map(|(a, b)| a * b).sum())
        .collect();
      let vars = self.vars(x, y, p);
      for h in &self.derivative {
        r.push(h.eval(&vars)?);
      }
      Ok(r)
    };
    for _ in 0..MAX_NEWTON_ITERATIONS {
      let r = residual(&p)?;
      if r.iter().any(|v| !v.is_finite()) {
        return Ok(None);
      }
      if max_abs(&r) < 1e-13 {
        return Ok(Some(p));
      }
      // Jacobian of the residual: the constraint rows are linear in `p`,
      // the derivative rows are differentiated at the current `p`.
      let mut m = jac.clone();
      m.extend(self.derivative_jacobian(x, y, &p)?);
      let Some(dp) = solve_dense_linear(m, r.iter().map(|v| -v).collect())
      else {
        return Ok(None);
      };
      for (pi, d) in p.iter_mut().zip(&dp) {
        *pi += d;
      }
      if max_abs(&dp) <= NEWTON_CONVERGED * (1.0 + max_abs(&p)) {
        return Ok(Some(p));
      }
    }
    Ok(None)
  }

  /// Move `y` onto `g(y) == 0` along the shortest Newton steps.
  fn project(&self, x: f64, y: &mut [f64]) -> Result<bool, InterpreterError> {
    for _ in 0..MAX_NEWTON_ITERATIONS {
      let g = self.constraint(x, y)?;
      if g.iter().any(|v| !v.is_finite()) {
        return Ok(false);
      }
      if max_abs(&g) < 1e-13 {
        return Ok(true);
      }
      let jac = self.jacobian(x, y)?;
      // Minimum-norm correction `dy = -Jᵀ (J Jᵀ)⁻¹ g`.
      let k = jac.len();
      let mut gram = vec![vec![0.0; k]; k];
      for a in 0..k {
        for b in a..k {
          let dot = jac[a].iter().zip(&jac[b]).map(|(u, v)| u * v).sum();
          gram[a][b] = dot;
          gram[b][a] = dot;
        }
      }
      let Some(lambda) =
        solve_dense_linear(gram, g.iter().map(|v| -v).collect())
      else {
        return Ok(false);
      };
      let mut moved = 0.0_f64;
      for (j, yj) in y.iter_mut().enumerate() {
        let d: f64 = (0..k).map(|i| jac[i][j] * lambda[i]).sum();
        *yj += d;
        moved = moved.max(d.abs());
      }
      if moved <= NEWTON_CONVERGED * (1.0 + max_abs(y)) {
        return Ok(true);
      }
    }
    let g = self.constraint(x, y)?;
    Ok(max_abs(&g) < 1e-9)
  }

  /// Trace the curve from `(x0, y0)` with initial tangent `p0` to `x_end`.
  /// The points come back in the order visited, starting after `x0`. A
  /// curve that cannot be followed any further (it leaves the region where
  /// the equations are defined) ends there, like an `NDSolve` solution cut
  /// short at a singularity.
  fn trace(
    &self,
    x0: f64,
    y0: &[f64],
    p0: &[f64],
    x_end: f64,
    total_span: f64,
  ) -> Result<Vec<(f64, Vec<f64>)>, InterpreterError> {
    let span = x_end - x0;
    let mut points = Vec::new();
    if span == 0.0 {
      return Ok(points);
    }
    // The first step is the nominal one, as for the ordinary integrator;
    // after that the error estimate sizes the steps, which a smooth curve
    // lets grow up to a tenth of the interval. A step that fails (the curve
    // leaves the region where the equations are real, or a Newton solve
    // does not converge) or turns the tangent too sharply is halved and
    // retried. Where even a tiny step fails, the curve ends, like an
    // `NDSolve` solution cut short at a singularity.
    let nominal =
      span / (NOMINAL_STEPS * span.abs() / total_span).ceil().max(1.0);
    let min_step = nominal.abs() * 1e-9;
    let max_step = total_span.abs() / MAX_STEP_DIVISIONS;
    let mut h = nominal;
    let mut x = x0;
    let mut y = y0.to_vec();
    let mut guess = p0.to_vec();
    while (x_end - x) * span.signum() > 0.0 {
      let last = (x + h - x_end) * span.signum() >= 0.0;
      let step = if last { x_end - x } else { h };
      let attempt = self.controlled_step(x, &y, &guess, step)?;
      let Some((y_new, tangent, error)) = attempt else {
        h /= 2.0;
        if h.abs() < min_step {
          return Ok(points);
        }
        continue;
      };
      // RK4's local error scales as the fifth power of the step.
      let factor = (0.9 * error.powf(-0.2)).clamp(0.2, 4.0);
      if error > 1.0 {
        h *= factor;
        if h.abs() < min_step {
          return Ok(points);
        }
        continue;
      }
      if let Some((x_ev, y_ev, stop)) =
        self.event_on_step(x, &y, &guess, step, &y_new, &tangent)?
      {
        points.push((x_ev, y_ev.clone()));
        if stop {
          return Ok(points);
        }
      }
      let x_new = if last { x_end } else { x + step };
      // Points inside a long step, on the cubic through its ends with the
      // tangents there, projected onto the curve: the interpolation through
      // the steps' ends alone would be much less accurate between them.
      if step.abs() > nominal.abs() {
        for k in 1..=INTERIOR_POINTS {
          let t = k as f64 / (INTERIOR_POINTS + 1) as f64;
          let (h00, h10) =
            ((1.0 + 2.0 * t) * (1.0 - t).powi(2), t * (1.0 - t).powi(2));
          let (h01, h11) = (t * t * (3.0 - 2.0 * t), t * t * (t - 1.0));
          let mut yi: Vec<f64> = (0..self.n)
            .map(|j| {
              h00 * y[j]
                + h10 * step * guess[j]
                + h01 * y_new[j]
                + h11 * step * tangent[j]
            })
            .collect();
          let xi = x + t * step;
          if self.project(xi, &mut yi)? {
            points.push((xi, yi));
          }
        }
      }
      x = x_new;
      y = y_new;
      guess = tangent;
      points.push((x, y.clone()));
      h = (step * factor).abs().min(max_step) * span.signum();
    }
    Ok(points)
  }

  /// The first active `WhenEvent` that fires on the step of length `h`
  /// from `(x, y)` with tangent `guess` (ending at `y_new` with tangent
  /// `tangent_new`): its point, located by bisecting the step, after its
  /// action has run, and whether the action stops the integration. An event
  /// on a derivative (`T'[s] == 0`, the extremum of a boiling-point curve)
  /// reads it from the tangent.
  fn event_on_step(
    &self,
    x: f64,
    y: &[f64],
    guess: &[f64],
    h: f64,
    y_new: &[f64],
    tangent_new: &[f64],
  ) -> Result<Option<(f64, Vec<f64>, bool)>, InterpreterError> {
    for ev in self.events.iter().filter(|e| e.active.get()) {
      let value = |x: f64, y: &[f64], p: &[f64]| {
        let state: Vec<f64> = y.iter().chain(p).copied().collect();
        ev.value(x, &state, &self.funcs, &self.var_names)
      };
      let (Some(before), Some(after)) =
        (value(x, y, guess), value(x + h, y_new, tangent_new))
      else {
        continue;
      };
      if !ev.fires(before, after) {
        continue;
      }
      // Bisect the step length for the firing point.
      let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
      let mut at = (x + h, y_new.to_vec());
      for _ in 0..50 {
        let mid = f64::midpoint(lo, hi);
        let Some((y_mid, t_mid)) = self.rk4_step(x, y, guess, h * mid)? else {
          break;
        };
        match value(x + h * mid, &y_mid, &t_mid) {
          Some(v) if ev.fires(before, v) => {
            hi = mid;
            at = (x + h * mid, y_mid);
          }
          Some(_) => lo = mid,
          None => break,
        }
      }
      let offsets: Vec<usize> = (0..self.n).collect();
      let outcome = ev.run(
        at.0,
        &at.1,
        &self.funcs,
        &offsets,
        &self.var_names,
        &self.x_name,
      )?;
      return Ok(Some((at.0, outcome.state, outcome.stop)));
    }
    Ok(None)
  }

  /// A step of length `h` as two half steps, with its local error: the
  /// Richardson estimate `|whole - halves| / 15` relative to `atol + rtol
  /// |y|`, within tolerance when at most 1. `None` when a stage fails.
  #[allow(clippy::type_complexity)]
  fn controlled_step(
    &self,
    x: f64,
    y: &[f64],
    guess: &[f64],
    h: f64,
  ) -> Result<Option<(Vec<f64>, Vec<f64>, f64)>, InterpreterError> {
    const RTOL: f64 = 1e-8;
    const ATOL: f64 = 1e-10;
    let Some((whole, _)) = self.rk4_step(x, y, guess, h)? else {
      return Ok(None);
    };
    let Some((mid, t_mid)) = self.rk4_step(x, y, guess, h / 2.0)? else {
      return Ok(None);
    };
    let Some((halves, tangent)) =
      self.rk4_step(x + h / 2.0, &mid, &t_mid, h / 2.0)?
    else {
      return Ok(None);
    };
    // The Richardson estimate relative to the tolerance; a non-finite one
    // counts as a failed step.
    let error = whole
      .iter()
      .zip(&halves)
      .map(|(a, b)| (a - b).abs() / 15.0 / (ATOL + RTOL * a.abs().max(b.abs())))
      .fold(0.0_f64, f64::max);
    Ok(error.is_finite().then_some((halves, tangent, error)))
  }

  /// One RK4 step of length `h` along the curve, projected back onto it.
  /// `None` when a stage fails or the tangent turns by more than ~25°
  /// across the step (too long a step to follow the curve faithfully).
  fn rk4_step(
    &self,
    x: f64,
    y: &[f64],
    guess: &[f64],
    h: f64,
  ) -> Result<Option<(Vec<f64>, Vec<f64>)>, InterpreterError> {
    let Some(k1) = self.tangent(x, y, guess)? else {
      return Ok(None);
    };
    let stage = |scale: f64, k: &[f64]| -> Vec<f64> {
      y.iter().zip(k).map(|(a, b)| a + scale * b).collect()
    };
    let Some(k2) = self.tangent(x + h / 2.0, &stage(h / 2.0, &k1), &k1)? else {
      return Ok(None);
    };
    let Some(k3) = self.tangent(x + h / 2.0, &stage(h / 2.0, &k2), &k2)? else {
      return Ok(None);
    };
    let Some(k4) = self.tangent(x + h, &stage(h, &k3), &k3)? else {
      return Ok(None);
    };
    let cosine = |a: &[f64], b: &[f64]| {
      let dot: f64 = a.iter().zip(b).map(|(u, v)| u * v).sum();
      let na: f64 = a.iter().map(|u| u * u).sum::<f64>().sqrt();
      let nb: f64 = b.iter().map(|u| u * u).sum::<f64>().sqrt();
      dot / (na * nb)
    };
    if cosine(&k1, &k4).partial_cmp(&0.9) != Some(std::cmp::Ordering::Greater) {
      return Ok(None);
    }
    let mut y_new: Vec<f64> = (0..self.n)
      .map(|j| y[j] + h / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]))
      .collect();
    if !self.project(x + h, &mut y_new)? {
      return Ok(None);
    }
    Ok(Some((y_new, k4)))
  }
}

/// `NDSolve[{g(y) == 0 …, h(y') == 0 …, conditions}, {y…}, {x, lo, hi}]` for
/// algebraic equations `g` and first-order derivative equations `h` that
/// together determine as many equations as there are unknowns.
pub(super) fn ndsolve_implicit_curve(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::List(domain) = &args[2] else {
    return Ok(None);
  };
  let (Expr::Identifier(x_name), 3) = (&domain[0], domain.len()) else {
    return Ok(None);
  };
  let (Some(lo), Some(hi)) = (nval_to_f64(&domain[1]), nval_to_f64(&domain[2]))
  else {
    return Ok(None);
  };
  if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
    return Ok(None);
  }

  let dep_items: Vec<&Expr> = match &args[1] {
    Expr::List(items) => items.iter().collect(),
    other => vec![other],
  };
  let mut funcs: Vec<SysFunc> = Vec::new();
  for item in dep_items {
    match item {
      Expr::Identifier(name) => funcs.push(SysFunc {
        name: name.clone(),
        order: 0,
        function_form: true,
        ics: Vec::new(),
      }),
      Expr::FunctionCall { name, args: fargs }
        if fargs.len() == 1
          && matches!(&fargs[0], Expr::Identifier(a) if a == x_name) =>
      {
        funcs.push(SysFunc {
          name: name.clone(),
          order: 0,
          function_form: false,
          ics: Vec::new(),
        });
      }
      _ => return Ok(None),
    }
  }
  let n = funcs.len();
  if n < 2 {
    return Ok(None);
  }

  let mut eq_items = Vec::new();
  flatten_eq_list(&args[0], &mut eq_items);
  let eq_items = flatten_chained_equalities(&eq_items);
  let mut algebraic_eqs = Vec::new();
  let mut derivative_eqs = Vec::new();
  // Initial `[value, slope]` per function and the point they are given at.
  let mut start: Vec<[Option<f64>; 2]> = vec![[None, None]; n];
  let mut x0: Option<f64> = None;
  let mut raw_events = Vec::new();
  for eq in &eq_items {
    if let Expr::FunctionCall { name, args: wargs } = eq
      && name == "WhenEvent"
      && wargs.len() == 2
    {
      raw_events.push(RawStateEvent {
        condition: wargs[0].clone(),
        action: wargs[1].clone(),
      });
      continue;
    }
    if let Some(fi) = funcs
      .iter()
      .position(|f| is_initial_condition(eq, &f.name, x_name))
    {
      let Some((order, at, value)) =
        parse_numeric_initial_condition(eq, &funcs[fi].name)
      else {
        return Ok(None);
      };
      if order > 1 || x0.is_some_and(|p| (p - at).abs() > 1e-12) {
        return Ok(None);
      }
      x0 = Some(at);
      start[fi][order] = Some(value);
      continue;
    }
    let order = funcs
      .iter()
      .map(|f| max_derivative_order(eq, &f.name))
      .max()
      .unwrap_or(0);
    match order {
      0 => algebraic_eqs.push(eq.clone()),
      1 => derivative_eqs.push(eq.clone()),
      _ => return Ok(None),
    }
  }
  if algebraic_eqs.is_empty()
    || derivative_eqs.is_empty()
    || algebraic_eqs.len() + derivative_eqs.len() != n
  {
    return Ok(None);
  }
  let Some(x0) = x0 else {
    return Ok(None);
  };
  if x0 < lo || x0 > hi {
    return Ok(None);
  }
  // Every value has to be given; a slope may be left out (it only seeds the
  // tangent's Newton iteration, which the given slopes orient), but not all
  // of them.
  let Some(y0) = start.iter().map(|s| s[0]).collect::<Option<Vec<f64>>>()
  else {
    return Ok(None);
  };
  if start.iter().all(|s| s[1].is_none()) {
    return Ok(None);
  }
  let p0: Vec<f64> = start.iter().map(|s| s[1].unwrap_or(0.0)).collect();

  let mut var_names = vec![x_name.clone()];
  var_names.extend(funcs.iter().map(|f| placeholder_name(&f.name, 0)));
  var_names.extend(funcs.iter().map(|f| placeholder_name(&f.name, 1)));
  let residuals = |eqs: &[Expr]| -> Result<Vec<Expr>, InterpreterError> {
    eqs
      .iter()
      .map(|eq| {
        Ok(substitute_function_values(
          &normalize_equation(eq)?,
          &funcs,
          x_name,
        ))
      })
      .collect()
  };
  let compile = |eqs: &[Expr]| -> Result<Vec<NumFn>, InterpreterError> {
    Ok(
      residuals(eqs)?
        .into_iter()
        .map(|r| NumFn::new(r, &var_names))
        .collect(),
    )
  };
  let algebraic = compile(&algebraic_eqs)?;
  let derivative = compile(&derivative_eqs)?;
  // The algebraic residuals' derivatives in each unknown they read, from the
  // compiled residual or else taken symbolically once: differencing the Jacobian at every tangent and projection costs
  // two evaluations of every residual per unknown.
  let algebraic_jacobian = {
    let unknowns = &var_names[1..=n];
    residuals(&algebraic_eqs)?
      .iter()
      .zip(&algebraic)
      .map(|(r, g)| {
        if g.has_gradient() {
          return Some(JacobianRow::Gradient);
        }
        let mut read = Vec::new();
        collect_var_refs(r, unknowns, &mut read);
        (0..n)
          .map(|j| {
            if !read.iter().any(|(_, idx)| *idx == j) {
              return Some(None);
            }
            let d = differentiate_expr(r, &unknowns[j]).ok()?;
            if crate::functions::math_ast::expr_contains_head(&d, "D")
              || crate::functions::math_ast::expr_contains_head(
                &d,
                "Derivative",
              )
            {
              return None;
            }
            Some(Some(NumFn::new(d, &var_names)))
          })
          .collect::<Option<Vec<_>>>()
          .map(JacobianRow::Symbolic)
      })
      .collect::<Option<Vec<_>>>()
  };
  let events = raw_events
    .into_iter()
    .map(|raw| StateEvent::new(raw, &funcs, x_name, &var_names))
    .collect();
  let curve = Curve {
    algebraic,
    algebraic_jacobian,
    derivative_gradients: derivative.iter().all(NumFn::has_gradient),
    derivative,
    n,
    events,
    funcs,
    var_names: var_names.clone(),
    x_name: x_name.clone(),
  };
  let funcs = &curve.funcs;

  let mut y_start = y0;
  if !curve.project(x0, &mut y_start)? {
    return Ok(None);
  }
  let Some(p_start) = curve.tangent(x0, &y_start, &p0)? else {
    return Ok(None);
  };
  let total = hi - lo;
  let mut before = curve.trace(x0, &y_start, &p_start, lo, total)?;
  let after = curve.trace(x0, &y_start, &p_start, hi, total)?;
  if before.is_empty() && after.is_empty() {
    return Ok(None);
  }
  before.reverse();
  let mut points = before;
  points.push((x0, y_start));
  points.extend(after);

  let x_lo = points.first().map_or(lo, |p| p.0);
  let x_hi = points.last().map_or(hi, |p| p.0);
  let mut rules = Vec::with_capacity(n);
  for (fi, f) in funcs.iter().enumerate() {
    let domain = Expr::List(
      vec![Expr::List(vec![Expr::Real(x_lo), Expr::Real(x_hi)].into())].into(),
    );
    let data = Expr::List(
      points
        .iter()
        .map(|(x, y)| {
          Expr::List(vec![Expr::Real(*x), Expr::Real(y[fi])].into())
        })
        .collect(),
    );
    let interp = call(
      "InterpolatingFunction",
      vec![domain, data, Expr::Integer(NDSOLVE_INTERPOLATION_ORDER)],
    );
    rules.push(if f.function_form {
      rule_expr(Expr::Identifier(f.name.clone()), interp)
    } else {
      rule_expr(
        Expr::FunctionCall {
          name: f.name.clone(),
          args: vec![Expr::Identifier(x_name.clone())].into(),
        },
        Expr::CurriedCall {
          func: Box::new(interp),
          args: vec![Expr::Identifier(x_name.clone())],
        },
      )
    });
  }
  Ok(Some(Expr::List(vec![Expr::List(rules.into())].into())))
}
