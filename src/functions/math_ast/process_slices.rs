//! Time slices of random processes (random walks, autoregressive and
//! moving-average processes, Markov chains), their spectral densities, the
//! classes of a Markov chain and the steady state of an M/M/c queue.

use super::*;

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn ev(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn as_call(e: &Expr) -> Option<(&str, &[Expr])> {
  match e {
    Expr::FunctionCall { name, args } => Some((name.as_str(), args)),
    _ => None,
  }
}

/// `proc[t]` as the process and the time.
fn slice(dist: &Expr) -> Option<(&Expr, &Expr)> {
  match dist {
    Expr::CurriedCall { func, args } if args.len() == 1 => {
      Some((func.as_ref(), &args[0]))
    }
    _ => None,
  }
}

/// The constant of an autoregressive moving-average process, its mean being
/// `c/(1 - Total[ar])`.
fn arma_mean(proc: &Expr) -> Option<Expr> {
  let (_, args) = as_call(proc)?;
  let (ar, _, _) = extract_arma_params(proc)?;
  let constant = match args.first()? {
    Expr::List(_) => return Some(int(0)),
    c => c.clone(),
  };
  let rest = plus(
    std::iter::once(int(1))
      .chain(ar.into_iter().map(neg1))
      .collect(),
  );
  ev(&div2(constant, rest))
}

/// `p` and `q` of a random walk with steps up, down (and none).
fn walk(proc: &Expr) -> Option<(Expr, Expr, bool)> {
  match as_call(proc)? {
    ("RandomWalkProcess", [p]) => {
      Some((p.clone(), minus2(int(1), p.clone()), false))
    }
    ("RandomWalkProcess", [p, q]) => Some((p.clone(), q.clone(), true)),
    _ => None,
  }
}

/// The probabilities of a Markov chain at the time `t`, state by state.
fn chain_probabilities(dist: &Expr) -> Option<Vec<Expr>> {
  let (proc, _) = slice(dist)?;
  let ("DiscreteMarkovProcess", [_, Expr::List(rows)]) = as_call(proc)? else {
    return None;
  };
  (1..=rows.len() as i128)
    .map(|k| {
      let p = pdf_ast(&[dist.clone(), int(k)]).ok()?;
      (!matches!(&p, Expr::FunctionCall { name, .. } if name == "PDF"))
        .then_some(p)
    })
    .collect()
}

/// `(l, m, c)` of `QueueingProcess[l, m, c, Infinity, 0]`.
fn queue(proc: &Expr) -> Option<(Expr, Expr, i128)> {
  match as_call(proc)? {
    ("QueueingProcess", [l, m, Expr::Integer(c), capacity, _])
      if *c > 0 && crate::functions::calculus_ast::is_infinity(capacity) =>
    {
      Some((l.clone(), m.clone(), *c))
    }
    _ => None,
  }
}

/// Whether a queue is known to be overloaded.
fn overloaded(l: &Expr, m: &Expr, c: i128) -> bool {
  match (try_eval_to_f64(l), try_eval_to_f64(m)) {
    (Some(l), Some(m)) => l >= m * c as f64,
    _ => false,
  }
}

/// The named distribution of a slice or a steady state.
pub(crate) fn named_distribution(dist: &Expr) -> Option<Expr> {
  if let Some((proc, _)) = slice(dist) {
    let (_, _, _) = extract_arma_params(proc)?;
    let mean = arma_mean(proc)?;
    let variance = arma_variance(proc)?;
    return Some(call(
      "NormalDistribution",
      vec![mean, ev(&call1("Sqrt", variance))?],
    ));
  }
  let ("StationaryDistribution", [proc]) = as_call(dist)? else {
    return None;
  };
  let (l, m, 1) = queue(proc)? else {
    return None;
  };
  if overloaded(&l, &m, 1) {
    return None;
  }
  ev(&call1("GeometricDistribution", minus2(int(1), div2(l, m))))
}

fn arma_variance(proc: &Expr) -> Option<Expr> {
  let (ar, ma, v) = extract_arma_params(proc)?;
  let square = |b: &Expr| pow2(b.clone(), int(2));
  match (ar.as_slice(), ma.as_slice()) {
    ([], ma) => ev(&times2(
      plus(
        std::iter::once(int(1))
          .chain(ma.iter().map(square))
          .collect(),
      ),
      v,
    )),
    ([a], [] | [_]) => {
      let b = ma.first().cloned().unwrap_or(int(0));
      let above = plus(vec![
        int(1),
        times(vec![int(2), a.clone(), b.clone()]),
        square(&b),
      ]);
      ev(&div2(
        ev(&call1("Expand", neg1(times2(above, v))))?,
        minus2(square(a), int(1)),
      ))
    }
    _ => ev(&arma_covariance(proc, &int(0), &int(0))?),
  }
}

/// `Mean` or `Variance` of a slice.
pub(crate) fn moment(dist: &Expr, variance: bool) -> Option<Expr> {
  if let Some((proc, t)) = slice(dist) {
    if extract_arma_params(proc).is_some() {
      return if variance {
        arma_variance(proc)
      } else {
        arma_mean(proc)
      };
    }
    if let Some((p, q, lazy)) = walk(proc) {
      let per_step = match (variance, lazy) {
        (false, false) => plus2(int(-1), times2(int(2), p)),
        (false, true) => minus2(p, q),
        (true, false) => times(vec![int(4), q, p]),
        (true, true) => {
          plus(vec![p.clone(), neg1(pow2(minus2(p, q.clone()), int(2))), q])
        }
      };
      return ev(&times2(per_step, t.clone()));
    }
    let p = chain_probabilities(dist)?;
    let raw = |power: i128| {
      plus(
        p.iter()
          .enumerate()
          .map(|(i, p)| times2(pow2(int(i as i128 + 1), int(power)), p.clone()))
          .collect(),
      )
    };
    return ev(&if variance {
      minus2(raw(2), pow2(raw(1), int(2)))
    } else {
      raw(1)
    });
  }
  let named = named_distribution(dist)?;
  let value = if variance {
    variance_ast(&[named])
  } else {
    mean_ast(&[named])
  };
  value.ok()
}

/// `PDF` or `CDF` of a slice at `x`.
pub(crate) fn probability(
  dist: &Expr,
  x: &Expr,
  cumulative: bool,
) -> Option<Expr> {
  if let Some((proc, t)) = slice(dist)
    && let Some((p, q, false)) = walk(proc)
  {
    if cumulative {
      // The steps up are binomial, x = 2 k - t.
      let steps = match (t, x) {
        (Expr::Integer(t), Expr::Integer(x)) => (t + x).div_euclid(2),
        _ => return None,
      };
      let binomial = call("BinomialDistribution", vec![t.clone(), p]);
      return ev(&call("CDF", vec![binomial, int(steps)]));
    }
    let up = plus2(t.clone(), x.clone());
    let down = minus2(t.clone(), x.clone());
    let half = |e: &Expr| div2(e.clone(), int(2));
    let value = div2(
      times(vec![
        plus2(int(1), pow2(int(-1), up.clone())),
        pow2(q, half(&down)),
        pow2(p, half(&up)),
        call("Binomial", vec![t.clone(), half(&up)]),
      ]),
      int(2),
    );
    let at_least = |e: Expr| call("GreaterEqual", vec![e, int(0)]);
    if let (Expr::Integer(t), Expr::Integer(x)) = (t, x) {
      return if x.abs() > *t || (t + x) % 2 != 0 {
        Some(int(0))
      } else {
        ev(&value)
      };
    }
    let condition = if let Expr::Integer(t) = t {
      call(
        "Inequality",
        vec![
          int(-t),
          id_expr("LessEqual"),
          x.clone(),
          id_expr("LessEqual"),
          int(*t),
        ],
      )
    } else {
      call("And", vec![at_least(up), at_least(down)])
    };
    return ev(&call(
      "Piecewise",
      vec![
        Expr::List(vec![Expr::List(vec![value, condition].into())].into()),
        int(0),
      ],
    ));
  }
  if !cumulative
    && matches!(x, Expr::Identifier(_))
    && let Some(("StationaryDistribution", [proc])) = as_call(dist)
    && let Some((l, m, 1)) = queue(proc)
    && !overloaded(&l, &m, 1)
  {
    let value = neg1(div2(
      times2(
        minus2(l.clone(), m.clone()),
        pow2(div2(l, m.clone()), x.clone()),
      ),
      m,
    ));
    let condition = call("GreaterEqual", vec![x.clone(), int(0)]);
    return ev(&call(
      "Piecewise",
      vec![
        Expr::List(vec![Expr::List(vec![value, condition].into())].into()),
        int(0),
      ],
    ));
  }
  let named = named_distribution(dist)?;
  let head = if cumulative { "CDF" } else { "PDF" };
  ev(&call(head, vec![named, x.clone()]))
}

/// `PowerSpectralDensity[proc, w]`: `v |b(E^(I w))|^2/|a(E^(I w))|^2`.
pub(crate) fn power_spectral_density(proc: &Expr, w: &Expr) -> Option<Expr> {
  let (ar, ma, v) = extract_arma_params(proc)?;
  // |1 + c1 z + ...|^2 for |z| == 1 as a sum of Cos[k w].
  let square = |tail: Vec<Expr>| {
    let c: Vec<Expr> = std::iter::once(int(1)).chain(tail).collect();
    let mut terms = Vec::new();
    for k in 0..c.len() {
      let lag = plus(
        (k..c.len())
          .map(|i| times2(c[i].clone(), c[i - k].clone()))
          .collect(),
      );
      terms.push(if k == 0 {
        lag
      } else {
        times(vec![
          int(2),
          ev(&lag)?,
          call1("Cos", times2(int(k as i128), w.clone())),
        ])
      });
    }
    ev(&plus(terms))
  };
  ev(&div2(
    times2(v, square(ma)?),
    square(ar.into_iter().map(neg1).collect())?,
  ))
}

/// The states each state leads to, itself included.
fn reachable(rows: &[Vec<Expr>]) -> Vec<Vec<bool>> {
  let n = rows.len();
  let mut to: Vec<Vec<bool>> = (0..n)
    .map(|i| {
      (0..n)
        .map(|j| i == j || !matches!(rows[i][j], Expr::Integer(0)))
        .collect()
    })
    .collect();
  for k in 0..n {
    for i in 0..n {
      if to[i][k] {
        let through = to[k].clone();
        for (cell, reached) in to[i].iter_mut().zip(through) {
          *cell |= reached;
        }
      }
    }
  }
  to
}

/// `MarkovProcessProperties[DiscreteMarkovProcess[start, m], property]`.
pub(crate) fn markov_property(proc: &Expr, property: &str) -> Option<Expr> {
  let ("DiscreteMarkovProcess", [_, Expr::List(m)]) = as_call(proc)? else {
    return None;
  };
  let rows = m
    .iter()
    .map(|r| match r {
      Expr::List(cells) if cells.len() == m.len() => Some(cells.to_vec()),
      _ => None,
    })
    .collect::<Option<Vec<_>>>()?;
  let n = rows.len();
  let to = reachable(&rows);
  let mut classes: Vec<Vec<usize>> = Vec::new();
  for i in 0..n {
    if !classes.iter().any(|c| c.contains(&i)) {
      classes.push((0..n).filter(|&j| to[i][j] && to[j][i]).collect());
    }
  }
  let closed = |c: &Vec<usize>| {
    c.iter()
      .all(|&i| (0..n).all(|j| !to[i][j] || c.contains(&j)))
  };
  let period = |c: &Vec<usize>| {
    // The greatest common divisor of the lengths of the cycles.
    let mut level = vec![None; n];
    level[c[0]] = Some(0i128);
    let mut queue = std::collections::VecDeque::from([c[0]]);
    let mut period = 0;
    while let Some(i) = queue.pop_front() {
      let here = level[i].unwrap_or(0);
      for &j in c {
        if matches!(rows[i][j], Expr::Integer(0)) {
          continue;
        }
        match level[j] {
          None => {
            level[j] = Some(here + 1);
            queue.push_back(j);
          }
          Some(l) => period = gcd_i128(period, (here + 1 - l).abs()),
        }
      }
    }
    period
  };
  let listed = |classes: Vec<&Vec<usize>>| {
    Expr::List(
      classes
        .into_iter()
        .map(|c| Expr::List(c.iter().map(|&i| int(i as i128 + 1)).collect()))
        .collect(),
    )
  };
  let (recurrent, transient): (Vec<_>, Vec<_>) =
    classes.iter().partition(|c| closed(c));
  let aperiodic = || recurrent.iter().all(|c| period(c) == 1);
  Some(match property {
    // The recurrent ones come first.
    "CommunicatingClasses" => {
      listed(recurrent.iter().chain(&transient).copied().collect())
    }
    "RecurrentClasses" => listed(recurrent),
    "TransientClasses" => listed(transient),
    "AbsorbingClasses" => {
      listed(recurrent.into_iter().filter(|c| c.len() == 1).collect())
    }
    "PeriodicClasses" => {
      listed(recurrent.into_iter().filter(|c| period(c) > 1).collect())
    }
    "Irreducible" => bool_expr(classes.len() == 1),
    "Aperiodic" => bool_expr(aperiodic()),
    "Primitive" => bool_expr(classes.len() == 1 && aperiodic()),
    "TransitionMatrix" => Expr::List(m.clone()),
    "HoldingTimeMean" => {
      let stay = (0..n)
        .map(|i| {
          let p = rows[i][i].clone();
          if matches!(p, Expr::Integer(1)) {
            return Some(id_expr("Infinity"));
          }
          ev(&div2(p.clone(), minus2(int(1), p)))
        })
        .collect::<Option<Vec<_>>>()?;
      Expr::List(stay.into())
    }
    "LimitTransitionMatrix" if recurrent.len() == 1 && aperiodic() => {
      // Every row is the stationary distribution of the one closed class.
      let c = recurrent[0];
      let mut system: Vec<Expr> = c
        .iter()
        .map(|&j| {
          Expr::List(
            c.iter()
              .map(|&i| minus2(rows[i][j].clone(), int(i128::from(i == j))))
              .collect(),
          )
        })
        .collect();
      let last = system.len() - 1;
      system[last] = Expr::List(vec![int(1); c.len()].into());
      let mut right = vec![int(0); c.len()];
      right[last] = int(1);
      let solved = ev(&call(
        "LinearSolve",
        vec![Expr::List(system.into()), Expr::List(right.into())],
      ))?;
      let Expr::List(ref solved) = solved else {
        return None;
      };
      let row: Vec<Expr> = (0..n)
        .map(|j| {
          c.iter()
            .position(|&i| i == j)
            .map_or(int(0), |k| solved[k].clone())
        })
        .collect();
      Expr::List(vec![Expr::List(row.into()); n].into())
    }
    _ => return None,
  })
}

/// `QueueProperties[QueueingProcess[l, m, c], property]`.
pub(crate) fn queue_property(proc: &Expr, property: &str) -> Option<Expr> {
  let (l, m, c) = queue(proc)?;
  let ("QueueingProcess", [.., start]) = as_call(proc)? else {
    return None;
  };
  let load = div2(l.clone(), m.clone());
  let servers = int(c);
  match property {
    "ArrivalRate" => return Some(l),
    "ServiceRate" => return Some(m),
    "ServiceChannels" => return Some(servers),
    "SystemCapacity" => return Some(id_expr("Infinity")),
    "InitialState" => return Some(start.clone()),
    "QueueNotation" => return Some(Expr::String(format!("M/M/{c}"))),
    "UtilizationFactor" | "Throughput" | "MeanQueueSize" | "MeanSystemSize"
    | "MeanQueueTime" | "MeanSystemTime" => {}
    _ => return None,
  }
  if overloaded(&l, &m, c) {
    return Some(call1("Missing", Expr::String("NotAvailable".into())));
  }
  let use_factor = div2(load.clone(), servers.clone());
  // The probability of an empty system, and the mean number waiting.
  let factorial = |k: i128| int((1..=k).product());
  let waiting = || {
    let idle = plus(
      (0..c)
        .map(|k| div2(pow2(load.clone(), int(k)), factorial(k)))
        .chain(std::iter::once(div2(
          pow2(load.clone(), servers.clone()),
          times2(factorial(c), minus2(int(1), use_factor.clone())),
        )))
        .collect(),
    );
    div2(
      times2(pow2(load.clone(), servers.clone()), use_factor.clone()),
      times(vec![
        factorial(c),
        pow2(minus2(int(1), use_factor.clone()), int(2)),
        idle,
      ]),
    )
  };
  if c == 1 {
    let spare = minus2(m.clone(), l.clone());
    return ev(&match property {
      "UtilizationFactor" => use_factor,
      "Throughput" => l,
      "MeanQueueSize" => div2(pow2(l, int(2)), times2(m, spare)),
      "MeanSystemSize" => div2(l, spare),
      "MeanQueueTime" => div2(l, times2(m, spare)),
      _ => pow2(spare, int(-1)),
    });
  }
  let value = match property {
    "UtilizationFactor" => use_factor,
    "Throughput" => l,
    "MeanQueueSize" => waiting(),
    "MeanSystemSize" => plus2(waiting(), load),
    "MeanQueueTime" => div2(waiting(), l),
    _ => plus2(div2(waiting(), l), pow2(m, int(-1))),
  };
  ev(&call1("Factor", value))
}
