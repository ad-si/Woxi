//! State-space models `StateSpaceModel[{a, b, c, d}]`: `x' == a x + b u`,
//! `y == c x + d u`, with `c` the identity and `d` zero when left out.

use super::*;

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn ev(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn dot(a: &Expr, b: &Expr) -> Option<Expr> {
  ev(&call("Dot", vec![a.clone(), b.clone()]))
}

fn transposed(a: &Expr) -> Option<Expr> {
  ev(&call1("Transpose", a.clone()))
}

/// The rows of a matrix.
fn rows(m: &Expr) -> Option<Vec<Vec<Expr>>> {
  let Expr::List(items) = m else {
    return None;
  };
  let rows: Vec<Vec<Expr>> = items
    .iter()
    .map(|r| match r {
      Expr::List(cells) => Some(cells.to_vec()),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let width = rows.first()?.len();
  (width > 0 && rows.iter().all(|r| r.len() == width)).then_some(rows)
}

fn matrix(rows: Vec<Vec<Expr>>) -> Expr {
  Expr::List(rows.into_iter().map(|r| Expr::List(r.into())).collect())
}

pub(crate) struct StateSpace {
  pub(crate) a: Expr,
  pub(crate) b: Expr,
  pub(crate) c: Expr,
  pub(crate) d: Expr,
  pub(crate) order: usize,
  pub(crate) inputs: usize,
  pub(crate) outputs: usize,
}

impl StateSpace {
  pub(crate) fn from_expr(e: &Expr) -> Option<Self> {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    let [Expr::List(parts)] = &args[..] else {
      return None;
    };
    if name != "StateSpaceModel" || !(2..=4).contains(&parts.len()) {
      return None;
    }
    let (a, b) = (rows(&parts[0])?, rows(&parts[1])?);
    let order = a.len();
    if a[0].len() != order || b.len() != order {
      return None;
    }
    let inputs = b[0].len();
    let c = match parts.get(2) {
      Some(c) => c.clone(),
      None => ev(&call1("IdentityMatrix", int(order as i128)))?,
    };
    let c_rows = rows(&c)?;
    if c_rows[0].len() != order {
      return None;
    }
    let outputs = c_rows.len();
    let d = match parts.get(3) {
      Some(d) => d.clone(),
      None => matrix(vec![vec![int(0); inputs]; outputs]),
    };
    let d_rows = rows(&d)?;
    if d_rows.len() != outputs || d_rows[0].len() != inputs {
      return None;
    }
    Some(Self {
      a: parts[0].clone(),
      b: parts[1].clone(),
      c,
      d,
      order,
      inputs,
      outputs,
    })
  }

  /// `{c, c.a, ..., c.a^(n-1)}` stacked.
  fn observability(&self) -> Option<Expr> {
    let mut block = self.c.clone();
    let mut out = Vec::new();
    for k in 0..self.order {
      if k > 0 {
        block = dot(&block, &self.a)?;
      }
      out.extend(rows(&block)?);
    }
    Some(matrix(out))
  }

  /// `{b, a.b, ..., a^(n-1).b}` side by side.
  fn controllability(&self) -> Option<Expr> {
    let mut block = self.b.clone();
    let mut out = vec![Vec::new(); self.order];
    for k in 0..self.order {
      if k > 0 {
        block = dot(&self.a, &block)?;
      }
      for (row, part) in out.iter_mut().zip(rows(&block)?) {
        row.extend(part);
      }
    }
    Some(matrix(out))
  }

  /// `s I - a` inverted.
  fn resolvent(&self, s: &str) -> Option<Expr> {
    let identity = call1("IdentityMatrix", int(self.order as i128));
    ev(&call1(
      "Inverse",
      minus2(times2(id_expr(s), identity), self.a.clone()),
    ))
  }

  /// The matrix of numerators over the common denominator `Det[a - s I]`.
  fn transfer_function(&self, s: &str) -> Option<Expr> {
    let identity = call1("IdentityMatrix", int(self.order as i128));
    let denominator = ev(&call1(
      "Expand",
      call1(
        "Det",
        ev(&minus2(self.a.clone(), times2(id_expr(s), identity)))?,
      ),
    ))?;
    let gain = dot(&dot(&self.c, &self.resolvent(s)?)?, &self.b)?;
    let numerators = rows(&gain)?
      .into_iter()
      .zip(rows(&self.d)?)
      .map(|(g, d)| {
        g.into_iter()
          .zip(d)
          .map(|(g, d)| {
            let whole = times2(plus2(g, d), denominator.clone());
            ev(&call1("Expand", call1("Cancel", call1("Together", whole))))
          })
          .collect::<Option<Vec<_>>>()
      })
      .collect::<Option<Vec<_>>>()?;
    Some(call(
      "TransferFunctionModel",
      vec![
        Expr::List(vec![matrix(numerators), denominator].into()),
        id_expr(s),
      ],
    ))
  }

  /// The states for the inputs `u[t]` from the state `start`.
  fn states(
    &self,
    inputs: &[Expr],
    start: Option<&[Expr]>,
    t: &str,
  ) -> Option<Vec<Expr>> {
    if inputs.len() != self.inputs {
      return None;
    }
    let s = "StateResponse$s";
    let b = rows(&self.b)?;
    let transforms = inputs
      .iter()
      .map(|u| {
        ev(&call(
          "LaplaceTransform",
          vec![u.clone(), id_expr(t), id_expr(s)],
        ))
      })
      .collect::<Option<Vec<_>>>()?;
    // (s I - a) X == x0 + b U
    let right: Vec<Vec<Expr>> = (0..self.order)
      .map(|i| {
        let mut terms: Vec<Expr> = b[i]
          .iter()
          .zip(&transforms)
          .map(|(b, u)| times2(b.clone(), u.clone()))
          .collect();
        if let Some(x) = start {
          terms.push(x[i].clone());
        }
        vec![plus(terms)]
      })
      .collect();
    let images = dot(&self.resolvent(s)?, &ev(&matrix(right))?)?;
    let step = inputs
      .iter()
      .any(|u| crate::functions::dsolve_tools::mentions_head(u, "UnitStep"));
    rows(&images)?
      .into_iter()
      .map(|x| {
        let x = ev(&call1("Together", x[0].clone()))?;
        let value = ev(&call(
          "InverseLaplaceTransform",
          vec![x, id_expr(s), id_expr(t)],
        ))?;
        if crate::functions::dsolve_tools::mentions_head(
          &value,
          "InverseLaplaceTransform",
        ) || crate::functions::polynomial_ast::contains_var(&value, s)
        {
          return None;
        }
        let value = ev(&call1("Together", value))?;
        if step && start.is_none() {
          return ev(&times2(value, call1("UnitStep", id_expr(t))));
        }
        Some(value)
      })
      .collect()
  }
}

/// The system and the initial state of `ssm` or `{ssm, x0}`.
fn system_and_start(e: &Expr) -> Option<(StateSpace, Option<Vec<Expr>>)> {
  if let Expr::List(items) = e
    && let [system, Expr::List(start)] = items.as_slice()
  {
    let system = StateSpace::from_expr(system)?;
    return (start.len() == system.order)
      .then(|| (system, Some(start.to_vec())));
  }
  Some((StateSpace::from_expr(e)?, None))
}

fn input_list(u: &Expr) -> Vec<Expr> {
  match u {
    Expr::List(items) => items.to_vec(),
    single => vec![single.clone()],
  }
}

/// `StateResponse[system, u, t]`, or `OutputResponse` of a state-space model.
pub(crate) fn response(args: &[Expr], output: bool) -> Option<Expr> {
  let [system, u, Expr::Identifier(t)] = args else {
    return None;
  };
  let (system, start) = system_and_start(system)?;
  let inputs = input_list(u);
  let states = system.states(&inputs, start.as_deref(), t)?;
  if !output {
    return Some(Expr::List(states.into()));
  }
  let column = |v: Vec<Expr>| matrix(v.into_iter().map(|x| vec![x]).collect());
  let through = rows(&dot(&system.c, &column(states))?)?;
  let direct = rows(&dot(&system.d, &column(inputs))?)?;
  through
    .into_iter()
    .zip(direct)
    .map(|(y, d)| ev(&plus2(y[0].clone(), d[0].clone())))
    .collect::<Option<Vec<_>>>()
    .map(|v| Expr::List(v.into()))
}

/// The controllable companion form of a proper rational function with one
/// input and one output.
pub(crate) fn realization(model: &Expr) -> Option<Expr> {
  let tf = crate::functions::control_systems::TfModel::from_expr(model)?;
  if tf.outputs() != 1 || tf.inputs() != 1 || tf.sampling_period.is_some() {
    return None;
  }
  let coefficients = |p: &Expr| -> Option<Vec<Expr>> {
    let p = ev(&call1("Expand", p.clone()))?;
    if !crate::functions::polynomial_ast::is_polynomial(&p, &tf.var) {
      return None;
    }
    match ev(&call("CoefficientList", vec![p, id_expr(&tf.var)]))? {
      Expr::List(ref items) => Some(items.to_vec()),
      _ => None,
    }
  };
  let mut above = coefficients(&tf.nums[0][0])?;
  let below = coefficients(&tf.dens[0][0])?;
  let n = below.len().checked_sub(1).filter(|n| *n > 0)?;
  if above.len() > n + 1 {
    return None;
  }
  above.resize(n + 1, int(0));
  let lead = &below[n];
  let monic = |c: &Expr| ev(&div2(c.clone(), lead.clone()));
  let direct = monic(&above[n])?;
  let mut a = vec![vec![int(0); n]; n];
  for (i, row) in a.iter_mut().enumerate().take(n - 1) {
    row[i + 1] = int(1);
  }
  for (cell, c) in a[n - 1].iter_mut().zip(&below) {
    *cell = ev(&neg1(monic(c)?))?;
  }
  let b = (0..n).map(|i| vec![int(i128::from(i + 1 == n))]).collect();
  let c = above
    .iter()
    .zip(&below)
    .take(n)
    .map(|(p, q)| ev(&minus2(monic(p)?, times2(direct.clone(), monic(q)?))))
    .collect::<Option<Vec<_>>>()?;
  Some(call1(
    "StateSpaceModel",
    Expr::List(
      vec![
        matrix(a),
        matrix(b),
        matrix(vec![c]),
        matrix(vec![vec![direct]]),
      ]
      .into(),
    ),
  ))
}

/// `TransferFunctionModel[ssm, s]`.
pub(crate) fn transfer_function(args: &[Expr]) -> Option<Expr> {
  let [system, Expr::Identifier(s)] = args else {
    return None;
  };
  StateSpace::from_expr(system)?.transfer_function(s)
}

/// Whether all eigenvalues have a negative real part; `None` if unknown.
fn is_stable(a: &Expr) -> Option<bool> {
  let values = ev(&call1("N", call1("Eigenvalues", a.clone())))?;
  let Expr::List(ref values) = values else {
    return None;
  };
  let mut stable = true;
  for v in values {
    let real = crate::functions::math_ast::try_eval_to_f64(&ev(&call1(
      "Re",
      v.clone(),
    ))?)?;
    stable &= real < 0.0;
  }
  Some(stable)
}

/// The functions of one state-space model that look at its structure.
pub(crate) fn property(name: &str, model: &Expr) -> Option<Expr> {
  let is_test = matches!(name, "ControllableModelQ" | "ObservableModelQ");
  let Some(system) = StateSpace::from_expr(model) else {
    if name == "SystemsModelOrder"
      && matches!(model, Expr::FunctionCall { name, .. }
        if name == "TransferFunctionModel")
    {
      crate::emit_message(
        "SystemsModelOrder::nspt: SystemsModelOrder does not currently support TransferFunctionModel objects.",
      );
      return None;
    }
    if is_test
      && !matches!(model, Expr::FunctionCall { name, .. }
        if name.ends_with("Model"))
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::invsys2: "),
        model,
        " is not a valid StateSpaceModel or AffineStateSpaceModel.",
      ));
    }
    return None;
  };
  let full = |m: Expr| {
    let rank = ev(&call1("MatrixRank", m))?;
    Some(bool_expr(
      matches!(rank, Expr::Integer(r) if r == system.order as i128),
    ))
  };
  match name {
    "ControllabilityMatrix" => system.controllability(),
    "ObservabilityMatrix" => system.observability(),
    "ControllableModelQ" => full(system.controllability()?),
    "ObservableModelQ" => full(system.observability()?),
    "SystemsModelOrder" => Some(int(system.order as i128)),
    "SystemsModelDimensions" => Some(Expr::List(
      vec![int(system.inputs as i128), int(system.outputs as i128)].into(),
    )),
    "ControllabilityGramian" | "ObservabilityGramian" => {
      let controllability = name.starts_with('C');
      if !is_stable(&system.a)? {
        let kind = if controllability {
          "controllability"
        } else {
          "observability"
        };
        let mut parts = vec![system.a.clone()];
        parts.push(if controllability {
          system.b.clone()
        } else {
          system.c.clone()
        });
        if !controllability {
          return None;
        }
        let shown = call(
          "StateSpaceModel",
          vec![
            Expr::List(parts.into()),
            rule_expr(id_expr("SamplingPeriod"), id_expr("None")),
          ],
        );
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{name}::uns: The {kind} Gramian is not defined because "),
          &shown,
          " is unstable.",
        ));
        return None;
      }
      // a.w + w.a^T == -b.b^T, and the dual.
      let (a, square) = if controllability {
        (system.a.clone(), dot(&system.b, &transposed(&system.b)?)?)
      } else {
        (
          transposed(&system.a)?,
          dot(&transposed(&system.c)?, &system.c)?,
        )
      };
      let solved = ev(&call("LyapunovSolve", vec![a, ev(&neg1(square))?]))?;
      matches!(solved, Expr::List(_)).then_some(solved)
    }
    _ => None,
  }
}
