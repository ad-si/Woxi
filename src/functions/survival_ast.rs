//! `SurvivalModelFit[data]`: the Kaplan–Meier estimate of the survival
//! function from (possibly right-censored) event times, as a
//! `SurvivalModel` object that can be evaluated at a time or queried for
//! properties such as `"PointwiseBands"` and `"EventMatrixPlot"`.

use crate::InterpreterError;
use crate::functions::math_ast::event_observations;
use crate::functions::math_ast::numeric_utils::inverse_erf_f64;
use crate::functions::math_ast::try_eval_to_f64;
use crate::syntax::Expr;

fn call(name: &str, args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  }
}

/// `SurvivalModelFit[data, opts]` with `data` a list of event times or an
/// `EventData[times, censoring]`.
pub fn survival_model_fit_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || call("SurvivalModelFit", args.to_vec());
  let Some(data) = args.first() else {
    return Ok(unevaluated());
  };
  let Some((times, _)) = event_observations(data) else {
    return Ok(unevaluated());
  };
  if times.is_empty() {
    return Ok(unevaluated());
  }
  let mut level = Expr::Real(0.95);
  for opt in &args[1..] {
    match opt {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n)
        if n == "ConfidenceLevel") =>
      {
        match try_eval_to_f64(replacement) {
          Some(c) if c > 0.0 && c < 1.0 => level = (**replacement).clone(),
          _ => return Ok(unevaluated()),
        }
      }
      _ => return Ok(unevaluated()),
    }
  }
  let data = match data {
    Expr::List(_) => call("EventData", vec![data.clone()]),
    _ => data.clone(),
  };
  Ok(call(
    "SurvivalModel",
    vec![Expr::Association(vec![
      (
        Expr::String("Method".into()),
        Expr::String("KaplanMeier".into()),
      ),
      (Expr::String("Data".into()), data),
      (Expr::String("ConfidenceLevel".into()), level),
    ])],
  ))
}

/// The pieces of a `SurvivalModel[<|…|>]`.
struct Model {
  times: Vec<f64>,
  censored: Vec<bool>,
  exact: bool,
  level: f64,
}

fn model(func_args: &[Expr]) -> Option<Model> {
  let [Expr::Association(entries)] = func_args else {
    return None;
  };
  let get = |key: &str| {
    entries
      .iter()
      .find(|(k, _)| matches!(k, Expr::String(s) if s == key))
      .map(|(_, v)| v)
  };
  let data = get("Data")?;
  let (times, censored) = event_observations(data)?;
  let exact = match data {
    Expr::FunctionCall { args, .. } => {
      matches!(args.first(), Some(Expr::List(ts))
        if ts.iter().all(|t| matches!(t, Expr::Integer(_))))
    }
    _ => false,
  };
  let level = try_eval_to_f64(get("ConfidenceLevel")?)?;
  Some(Model {
    times,
    censored,
    exact,
    level,
  })
}

/// For each distinct event (uncensored) time in increasing order: the
/// time, the number of events then and the number at risk just before it.
fn event_table(m: &Model) -> Vec<(f64, usize, usize)> {
  let mut event_times: Vec<f64> = m
    .times
    .iter()
    .zip(&m.censored)
    .filter(|(_, c)| !**c)
    .map(|(t, _)| *t)
    .collect();
  event_times.sort_by(f64::total_cmp);
  event_times.dedup();
  event_times
    .into_iter()
    .map(|t| {
      let events = m
        .times
        .iter()
        .zip(&m.censored)
        .filter(|(s, c)| **s == t && !**c)
        .count();
      let at_risk = m.times.iter().filter(|s| **s >= t).count();
      (t, events, at_risk)
    })
    .collect()
}

/// The Kaplan–Meier estimate and Greenwood's sum Σ d/(n (n - d)) at `x`.
fn estimate(m: &Model, x: f64) -> (f64, f64, Vec<(i64, i64)>) {
  let mut survival = 1.0;
  let mut greenwood = 0.0;
  let mut factors = Vec::new();
  for (t, d, n) in event_table(m) {
    if t > x {
      break;
    }
    let (d, n) = (d as f64, n as f64);
    survival *= 1.0 - d / n;
    if n > d {
      greenwood += d / (n * (n - d));
    }
    factors.push(((n - d) as i64, n as i64));
  }
  (survival, greenwood, factors)
}

/// The pointwise confidence interval at `x`, from Greenwood's variance on
/// the log-log scale (the default `ConfidenceTransform`), which keeps the
/// interval inside [0, 1].
fn pointwise_band(m: &Model, x: f64) -> (f64, f64) {
  let (s, greenwood, _) = estimate(m, x);
  if s <= 0.0 || s >= 1.0 {
    return (s, s);
  }
  let z = std::f64::consts::SQRT_2 * inverse_erf_f64(m.level);
  let spread = (z * greenwood.sqrt() / s.ln()).exp();
  // ln s < 0, so `spread` < 1: s^spread is the upper limit.
  (s.powf(1.0 / spread), s.powf(spread))
}

/// `SurvivalModel[…][x]` and `SurvivalModel[…]["property"]`. `None` leaves
/// the application unevaluated.
pub fn apply_survival_model(func_args: &[Expr], args: &[Expr]) -> Option<Expr> {
  let m = model(func_args)?;
  let [arg] = args else {
    return None;
  };
  if let Expr::String(property) = arg {
    match property.as_str() {
      "EventMatrixPlot" => Some(event_matrix_plot(&m)),
      "Properties" => Some(Expr::List(
        ["EventMatrixPlot", "PointwiseBands", "SurvivalFunction"]
          .iter()
          .map(|p| Expr::String((*p).to_string()))
          .collect::<Vec<_>>()
          .into(),
      )),
      _ => None,
    }
  } else {
    let x = try_eval_to_f64(arg)?;
    let (survival, _, factors) = estimate(&m, x);
    if m.exact && !matches!(arg, Expr::Real(_) | Expr::BigFloat(..)) {
      let product = call(
        "Times",
        factors
          .into_iter()
          .map(|(p, q)| {
            call(
              "Rational",
              vec![Expr::Integer(p as i128), Expr::Integer(q as i128)],
            )
          })
          .collect(),
      );
      return crate::evaluator::evaluate_expr_to_expr(&product).ok();
    }
    Some(Expr::Real(survival))
  }
}

/// `SurvivalModel[…]["PointwiseBands"][x]`: `{lower, upper}`.
pub fn apply_survival_bands(
  func_args: &[Expr],
  property: &str,
  args: &[Expr],
) -> Option<Expr> {
  if property != "PointwiseBands" {
    return None;
  }
  let m = model(func_args)?;
  let [arg] = args else {
    return None;
  };
  let x = try_eval_to_f64(arg)?;
  let (lower, upper) = pointwise_band(&m, x);
  Some(Expr::List(
    vec![Expr::Real(lower), Expr::Real(upper)].into(),
  ))
}

/// One horizontal line per observation, from time 0 to its time, ending in
/// a filled point at an event and an open circle at a censored time.
fn event_matrix_plot(m: &Model) -> Expr {
  let point =
    |x: f64, y: f64| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into());
  let mut lines = Vec::new();
  let mut events = Vec::new();
  let mut censored = Vec::new();
  for (i, (&t, &c)) in m.times.iter().zip(&m.censored).enumerate() {
    let y = (i + 1) as f64;
    lines.push(Expr::List(vec![point(0.0, y), point(t, y)].into()));
    if c {
      censored.push(call(
        "Circle",
        vec![point(t, y), call("Offset", vec![Expr::Integer(3)])],
      ));
    } else {
      events.push(point(t, y));
    }
  }
  let mut primitives = vec![
    call(
      "RGBColor",
      vec![
        Expr::Real(0.368417),
        Expr::Real(0.506779),
        Expr::Real(0.709798),
      ],
    ),
    call("Line", vec![Expr::List(lines.into())]),
    call("PointSize", vec![Expr::Identifier("Medium".into())]),
  ];
  if !events.is_empty() {
    primitives.push(call("Point", vec![Expr::List(events.into())]));
  }
  primitives.extend(censored);
  let opt = |name: &str, value: Expr| Expr::Rule {
    pattern: Box::new(Expr::Identifier(name.into())),
    replacement: Box::new(value),
  };
  call(
    "Graphics",
    vec![
      Expr::List(primitives.into()),
      opt("Frame", Expr::Identifier("True".into())),
      opt(
        "FrameLabel",
        Expr::List(
          vec![
            Expr::String("time".into()),
            Expr::String("observation".into()),
          ]
          .into(),
        ),
      ),
      opt(
        "AspectRatio",
        Expr::Real(1.0 / std::f64::consts::GOLDEN_RATIO),
      ),
      opt(
        "PlotRange",
        Expr::List(
          vec![
            Expr::List(
              vec![Expr::Integer(0), Expr::Identifier("All".into())].into(),
            ),
            Expr::List(
              vec![Expr::Real(0.5), Expr::Real(m.times.len() as f64 + 0.5)]
                .into(),
            ),
          ]
          .into(),
        ),
      ),
    ],
  )
}
