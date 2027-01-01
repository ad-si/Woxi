//! `FindDistributionParameters[data, dist]`: maximum-likelihood estimates
//! of the symbolic parameters of `dist` — in closed form where there is
//! one, numerically otherwise.

use crate::InterpreterError;
use crate::functions::math_ast::try_eval_to_f64;
use crate::helpers::rule_expr;
use crate::syntax::Expr;

fn call(name: &str, args: Vec<Expr>) -> Expr {
  Expr::FunctionCall {
    name: name.to_string(),
    args: args.into(),
  }
}

fn rule(p: &Expr, v: f64) -> Expr {
  Expr::Rule {
    pattern: Box::new(p.clone()),
    replacement: Box::new(Expr::Real(v)),
  }
}

fn unevaluated(args: &[Expr]) -> Expr {
  call("FindDistributionParameters", args.to_vec())
}

/// Whether `e` is a parameter to estimate rather than a fixed value.
fn is_parameter(e: &Expr) -> bool {
  try_eval_to_f64(e).is_none()
}

/// The two ends of `UniformDistribution[{a, b}]` and its discrete relative.
fn uniform_bounds(dist_args: &[Expr]) -> Option<&[Expr]> {
  match dist_args {
    [Expr::List(bounds)] if bounds.len() == 2 => Some(bounds),
    _ => None,
  }
}

/// Whether a value may come from a distribution, whatever its parameters
/// (a number among them counts: `BinomialDistribution[3, p]` ends at 3).
fn in_support(name: &str, dist_args: &[Expr], x: f64) -> bool {
  let fixed = |i: usize| dist_args.get(i).and_then(try_eval_to_f64);
  match name {
    "PoissonDistribution"
    | "GeometricDistribution"
    | "NegativeBinomialDistribution" => x >= 0.0,
    "BinomialDistribution" => x >= 0.0 && fixed(0).is_none_or(|n| x <= n),
    "BernoulliDistribution" => x == 0.0 || x == 1.0,
    "LogSeriesDistribution" => x >= 1.0,
    "UniformDistribution" | "DiscreteUniformDistribution" => {
      uniform_bounds(dist_args).is_none_or(|bounds| {
        try_eval_to_f64(&bounds[0]).is_none_or(|a| x >= a)
          && try_eval_to_f64(&bounds[1]).is_none_or(|b| x <= b)
      })
    }
    "ExponentialDistribution" => x >= 0.0,
    "HalfNormalDistribution"
    | "RayleighDistribution"
    | "GammaDistribution"
    | "LogNormalDistribution"
    | "ChiSquareDistribution"
    | "ChiDistribution"
    | "InverseGammaDistribution"
    | "MaxwellDistribution"
    | "InverseGaussianDistribution" => x > 0.0,
    "WeibullDistribution" => x > fixed(2).unwrap_or(0.0),
    "BetaDistribution" => 0.0 < x && x < 1.0,
    "ParetoDistribution" if dist_args.len() == 2 => {
      x > 0.0 && fixed(0).is_none_or(|k| x >= k)
    }
    _ => true,
  }
}

/// Report the data and the distribution of an estimation that cannot start:
/// `head` (`EstimatedDistribution`, `FindDistributionParameters`) stays
/// unevaluated then.
fn rejects_estimation(head: &str, args: &[Expr]) -> bool {
  use crate::syntax::{format_message_pieces, format_message_with_expr};
  let (data, distribution) = (&args[0], &args[1]);
  let values: Option<&[Expr]> = match data {
    Expr::List(items) => Some(items),
    Expr::Identifier(_) | Expr::String(_) => Some(&[]),
    e if try_eval_to_f64(e).is_some() => Some(&[]),
    _ => None,
  };
  let known = |name: &str| {
    name.ends_with("Distribution") && crate::evaluator::is_builtin_symbol(name)
  };
  let insufficient = || {
    crate::emit_message(&format!(
      "{head}::insffdt: There is insufficient data to proceed with the \
       computation. The data must contain at least 1 elements."
    ));
    true
  };
  match distribution {
    Expr::FunctionCall { name, .. } if known(name) => {}
    _ if !matches!(data, Expr::List(_))
      && values.is_some_and(<[Expr]>::is_empty) =>
    {
      return insufficient();
    }
    // Processes are fitted to paths.
    Expr::FunctionCall { name, .. } if name.ends_with("Process") => {
      return false;
    }
    _ => {
      crate::emit_message(&format_message_with_expr(
        &format!("{head}::ntdist: The value "),
        distribution,
        " is not a recognized distribution.",
      ));
      return true;
    }
  }
  let Some(values) = values else {
    return false;
  };
  if values.is_empty() {
    return insufficient();
  }
  let Expr::FunctionCall { name, args: parts } = distribution else {
    return false;
  };
  let counts = matches!(
    name.as_str(),
    "PoissonDistribution"
      | "GeometricDistribution"
      | "NegativeBinomialDistribution"
      | "BinomialDistribution"
      | "BernoulliDistribution"
      | "LogSeriesDistribution"
      | "DiscreteUniformDistribution"
  );
  // Points of several coordinates and quantities have checks of their own.
  let supported = values.iter().all(|v| match v {
    Expr::List(_) => true,
    Expr::FunctionCall { name, .. } if name == "Quantity" => true,
    // (Counts are integers; `2.` is none.)
    v if counts && !matches!(v, Expr::Integer(_)) => false,
    v => try_eval_to_f64(v).is_some_and(|x| in_support(name, parts, x)),
  });
  if !supported {
    crate::emit_message(&format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "{head}::ntsprt: One or more data points are not in support of the \
         process or distribution "
      )),
      crate::syntax::MessagePiece::Expr(distribution),
      crate::syntax::MessagePiece::Text(".".to_string()),
    ]));
  }
  !supported
}

pub fn find_distribution_parameters_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || rejects_estimation("FindDistributionParameters", args) {
    return Ok(unevaluated(args));
  }
  let Some((data, censored)) = event_observations(&args[0]) else {
    return Ok(unevaluated(args));
  };
  let Expr::FunctionCall {
    name: dist_name,
    args: dist_args,
  } = &args[1]
  else {
    return Ok(unevaluated(args));
  };
  if data.is_empty() {
    return Ok(unevaluated(args));
  }
  // Optional starting values `{{p, p0}, …}`; options follow.
  let mut starts: Vec<(Expr, f64)> = Vec::new();
  for extra in &args[2..] {
    match extra {
      Expr::List(specs) => {
        for spec in specs {
          let Expr::List(pair) = spec else {
            return Ok(unevaluated(args));
          };
          let [p, v] = pair.as_slice() else {
            return Ok(unevaluated(args));
          };
          let Some(v) = try_eval_to_f64(v) else {
            return Ok(unevaluated(args));
          };
          starts.push((p.clone(), v));
        }
      }
      Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n)
          if n == "ParameterEstimator" || n == "AccuracyGoal" || n == "PrecisionGoal" || n == "WorkingPrecision" || n == "MaxIterations") =>
        {}
      _ => return Ok(unevaluated(args)),
    }
  }
  let params: Vec<usize> = (0..dist_args.len())
    .filter(|&i| is_parameter(&dist_args[i]))
    .collect();
  if params.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  let any_censored = censored.iter().any(|&c| c);
  if !any_censored
    && let Some(rules) = closed_form(dist_name, dist_args, &params, &data)
  {
    return Ok(Expr::List(rules.into()));
  }
  // Trial points outside the parameters' domain are expected on the way;
  // their messages are not the user's.
  crate::push_quiet();
  let result = numeric_mle(
    args, dist_name, dist_args, &params, &data, &censored, &starts,
  );
  crate::pop_quiet();
  result
}

/// The observed values and whether each one is right-censored: a plain
/// list of numbers, or `EventData[times]` / `EventData[times, censoring]`
/// with censoring indicators 0 (event) and 1 (right-censored).
pub(crate) fn event_observations(data: &Expr) -> Option<(Vec<f64>, Vec<bool>)> {
  let numbers = |e: &Expr| -> Option<Vec<f64>> {
    let Expr::List(items) = e else {
      return None;
    };
    items.iter().map(try_eval_to_f64).collect()
  };
  match data {
    Expr::List(_) => {
      let values = numbers(data)?;
      let censored = vec![false; values.len()];
      Some((values, censored))
    }
    Expr::FunctionCall { name, args } if name == "EventData" => {
      match args.as_ref() {
        [times] => {
          let values = numbers(times)?;
          let censored = vec![false; values.len()];
          Some((values, censored))
        }
        [times, indicators] => {
          let values = numbers(times)?;
          let flags = numbers(indicators)?;
          if flags.len() != values.len()
            || flags.iter().any(|&f| f != 0.0 && f != 1.0)
          {
            return None;
          }
          Some((values, flags.iter().map(|&f| f == 1.0).collect()))
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// The maximum-likelihood estimates with a formula.
fn closed_form(
  name: &str,
  dist_args: &[Expr],
  params: &[usize],
  data: &[f64],
) -> Option<Vec<Expr>> {
  let n = data.len() as f64;
  let mean = data.iter().sum::<f64>() / n;
  let all = params.len() == dist_args.len();
  match (name, dist_args.len()) {
    ("NormalDistribution", 2) if all => {
      let sd =
        (data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
      Some(vec![rule(&dist_args[0], mean), rule(&dist_args[1], sd)])
    }
    ("NormalDistribution", 2) if params == [0] => {
      Some(vec![rule(&dist_args[0], mean)])
    }
    ("LogNormalDistribution", 2) if all && data.iter().all(|&x| x > 0.0) => {
      let logs: Vec<f64> = data.iter().map(|x| x.ln()).collect();
      let mu = logs.iter().sum::<f64>() / n;
      let sigma =
        (logs.iter().map(|l| (l - mu).powi(2)).sum::<f64>() / n).sqrt();
      Some(vec![rule(&dist_args[0], mu), rule(&dist_args[1], sigma)])
    }
    ("ExponentialDistribution", 1) if all => {
      Some(vec![rule(&dist_args[0], 1.0 / mean)])
    }
    ("PoissonDistribution", 1) if all => Some(vec![rule(&dist_args[0], mean)]),
    // The likelihood of a uniform distribution grows as the interval
    // shrinks onto the data.
    ("UniformDistribution" | "DiscreteUniformDistribution", 1) => {
      let bounds = uniform_bounds(dist_args)?;
      let extremes = [
        data.iter().copied().fold(f64::INFINITY, f64::min),
        data.iter().copied().fold(f64::NEG_INFINITY, f64::max),
      ];
      Some(
        bounds
          .iter()
          .zip(extremes)
          .filter(|(bound, _)| is_parameter(bound))
          .map(|(bound, v)| {
            if name == "UniformDistribution" {
              rule(bound, v)
            } else {
              rule_expr(bound.clone(), Expr::Integer(v as i128))
            }
          })
          .collect(),
      )
    }
    ("InverseGaussianDistribution", 2) if all => {
      let excess = data.iter().map(|x| 1.0 / x - 1.0 / mean).sum::<f64>() / n;
      (excess > 0.0).then(|| {
        vec![rule(&dist_args[0], mean), rule(&dist_args[1], 1.0 / excess)]
      })
    }
    ("GeometricDistribution", 1) if all => Some(vec![rule(
      &dist_args[0],
      n / (n + data.iter().sum::<f64>()),
    )]),
    ("BinomialDistribution", 2) => binomial_mle(dist_args, params, data, mean),
    // The mean -θ/((1 - θ) Log[1 - θ]) increases with θ on (0, 1).
    ("LogSeriesDistribution", 1) if all && mean > 1.0 => {
      let mean_at = |t: f64| -t / ((1.0 - t) * (1.0 - t).ln());
      let (mut lo, mut hi) = (1e-15, 1.0 - 1e-15);
      for _ in 0..200 {
        let mid = f64::midpoint(lo, hi);
        if mean_at(mid) > mean {
          hi = mid;
        } else {
          lo = mid;
        }
      }
      Some(vec![rule(&dist_args[0], f64::midpoint(lo, hi))])
    }
    ("LaplaceDistribution", 2) if all => {
      let mut sorted = data.to_vec();
      sorted.sort_by(f64::total_cmp);
      let m = sorted.len();
      let median = if m % 2 == 1 {
        sorted[m / 2]
      } else {
        f64::midpoint(sorted[m / 2 - 1], sorted[m / 2])
      };
      let scale = data.iter().map(|x| (x - median).abs()).sum::<f64>() / n;
      Some(vec![
        rule(&dist_args[0], median),
        rule(&dist_args[1], scale),
      ])
    }
    _ => None,
  }
}

/// Maximum-likelihood estimates for `BinomialDistribution[n, p]` from
/// non-negative integer counts: p = mean / n for a known n, and otherwise
/// the integer n ≥ max(data) of highest (profile) likelihood.
fn binomial_mle(
  dist_args: &[Expr],
  params: &[usize],
  data: &[f64],
  mean: f64,
) -> Option<Vec<Expr>> {
  if data.iter().any(|&x| x < 0.0 || x.fract() != 0.0) {
    return None;
  }
  let max = data.iter().copied().fold(0.0, f64::max);
  let log_likelihood = |n: f64, p: f64| -> f64 {
    data
      .iter()
      .map(|&x| {
        ln_gamma(n + 1.0) - ln_gamma(x + 1.0) - ln_gamma(n - x + 1.0)
          + x * p.ln()
          + (n - x) * (1.0 - p).ln()
      })
      .sum()
  };
  // The best integer n in [max, cap], with p given as a function of n.
  let best_n = |p_of: &dyn Fn(f64) -> f64| -> Option<f64> {
    let cap = (100.0 * max).max(1000.0);
    let mut best: Option<(f64, f64)> = None;
    let mut n = max.max(1.0);
    while n <= cap {
      let p = p_of(n);
      if p > 0.0 && p < 1.0 {
        let ll = log_likelihood(n, p);
        if best.is_none_or(|(_, b)| ll > b) {
          best = Some((n, ll));
        }
      }
      n += 1.0;
    }
    // A maximum at the cap means the likelihood keeps growing: no estimate.
    best.filter(|(n, _)| *n < cap).map(|(n, _)| n)
  };
  let int_rule = |p: &Expr, v: f64| Expr::Rule {
    pattern: Box::new(p.clone()),
    replacement: Box::new(Expr::Integer(v as i128)),
  };
  match params {
    [1] => {
      let n = try_eval_to_f64(&dist_args[0])?;
      (n >= max && n > 0.0).then(|| vec![rule(&dist_args[1], mean / n)])
    }
    [0] => {
      let p = try_eval_to_f64(&dist_args[1])?;
      let n = best_n(&|_| p)?;
      Some(vec![int_rule(&dist_args[0], n)])
    }
    [0, 1] => {
      let n = best_n(&|n| mean / n)?;
      Some(vec![
        int_rule(&dist_args[0], n),
        rule(&dist_args[1], mean / n),
      ])
    }
    _ => None,
  }
}

/// The logarithm of the gamma function for positive arguments (Lanczos).
fn ln_gamma(x: f64) -> f64 {
  const G: f64 = 7.0;
  const C: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
  ];
  if x < 0.5 {
    let pi = std::f64::consts::PI;
    return (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x);
  }
  let x = x - 1.0;
  let mut a = C[0];
  let t = x + G + 0.5;
  for (i, c) in C.iter().enumerate().skip(1) {
    a += c / (x + i as f64);
  }
  0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// Maximize the log-likelihood numerically: a Nelder–Mead search from the
/// given starting values (1 for the others), then Newton steps on the
/// score to settle the last digits.
fn numeric_mle(
  args: &[Expr],
  dist_name: &str,
  dist_args: &[Expr],
  params: &[usize],
  data: &[f64],
  censored: &[bool],
  starts: &[(Expr, f64)],
) -> Result<Expr, InterpreterError> {
  // The density as an expression in a placeholder point, evaluated once.
  let point = Expr::Identifier("Woxi`FindDistributionParametersPoint".into());
  let names: Vec<String> = params
    .iter()
    .map(|&i| format!("Woxi`FindDistributionParameter{i}"))
    .collect();
  let mut placeholder_args = dist_args.to_vec();
  for (k, &i) in params.iter().enumerate() {
    placeholder_args[i] = Expr::Identifier(names[k].clone());
  }
  let placeholder_dist = call(dist_name, placeholder_args);
  let density = crate::evaluator::evaluate_expr_to_expr(&call(
    "PDF",
    vec![placeholder_dist.clone(), point.clone()],
  ))?;
  if matches!(&density, Expr::FunctionCall { name, .. } if name == "PDF") {
    return Ok(unevaluated(args));
  }
  // A right-censored observation contributes the probability of
  // surviving past it instead of the density at it.
  let any_censored = censored.iter().any(|&c| c);
  let survival = if any_censored {
    let survival = crate::evaluator::evaluate_expr_to_expr(&call(
      "SurvivalFunction",
      vec![placeholder_dist, point.clone()],
    ))?;
    if matches!(&survival, Expr::FunctionCall { name, .. }
      if name == "SurvivalFunction")
    {
      return Ok(unevaluated(args));
    }
    survival
  } else {
    density.clone()
  };
  let log_likelihood = |values: &[f64]| -> f64 {
    let at_values = |e: &Expr| {
      let mut at_params = e.clone();
      for (name, v) in names.iter().zip(values) {
        at_params =
          crate::syntax::substitute_variable(&at_params, name, &Expr::Real(*v));
      }
      crate::evaluator::evaluate_expr_to_expr(&at_params)
    };
    let Ok(density_at) = at_values(&density) else {
      return f64::NEG_INFINITY;
    };
    let Ok(survival_at) = at_values(&survival) else {
      return f64::NEG_INFINITY;
    };
    let mut total = 0.0;
    for (&x, &is_censored) in data.iter().zip(censored) {
      let at = crate::syntax::substitute_variable(
        if is_censored {
          &survival_at
        } else {
          &density_at
        },
        "Woxi`FindDistributionParametersPoint",
        &Expr::Real(x),
      );
      let value = crate::evaluator::evaluate_expr_to_expr(&at)
        .ok()
        .and_then(|e| try_eval_to_f64(&e));
      match value {
        Some(p) if p > 0.0 && p.is_finite() => total += p.ln(),
        _ => return f64::NEG_INFINITY,
      }
    }
    total
  };
  let mut x0: Vec<f64> = params
    .iter()
    .map(|&i| {
      starts
        .iter()
        .find(|(p, _)| {
          crate::syntax::expr_to_string(p)
            == crate::syntax::expr_to_string(&dist_args[i])
        })
        .map_or(1.0, |(_, v)| *v)
    })
    .collect();
  let objective = |v: &[f64]| {
    let ll = log_likelihood(v);
    if ll.is_finite() { -ll } else { f64::INFINITY }
  };
  if !objective(&x0).is_finite() {
    // Unit parameters can put the data where the density underflows
    // (a scale of 1 for times in the hundreds); retry the parameters
    // without a given start at the data's own scale, keeping the most
    // likely finite candidate.
    let mean = data.iter().sum::<f64>() / data.len() as f64;
    let free: Vec<usize> = (0..params.len())
      .filter(|&k| {
        !starts.iter().any(|(p, _)| {
          crate::syntax::expr_to_string(p)
            == crate::syntax::expr_to_string(&dist_args[params[k]])
        })
      })
      .collect();
    let scales = [1.0, mean, 1.0 / mean];
    let mut best_start: Option<(f64, Vec<f64>)> = None;
    if free.len() <= 4 && mean.is_finite() && mean != 0.0 {
      for combo in 0..scales.len().pow(free.len() as u32) {
        let mut candidate = x0.clone();
        let mut code = combo;
        for &k in &free {
          candidate[k] = scales[code % scales.len()];
          code /= scales.len();
        }
        let value = objective(&candidate);
        if value.is_finite()
          && best_start.as_ref().is_none_or(|(b, _)| value < *b)
        {
          best_start = Some((value, candidate));
        }
      }
    }
    match best_start {
      Some((_, start)) => x0 = start,
      None => return Ok(unevaluated(args)),
    }
  }
  let mut best = crate::functions::polynomial_ast::solve::nelder_mead_minimize(
    &objective,
    &|_: &mut [f64]| {},
    &x0,
    4000,
  );
  // Newton steps on the score — the exact derivatives of the summed
  // log-density, with the Hessian from differences of the score — settle
  // the digits the simplex search leaves.
  let positive_branch = |f: &Expr| match f {
    Expr::FunctionCall { name, args: pw }
      if name == "Piecewise"
        && matches!(pw.first(), Some(Expr::List(cases)) if cases.len() == 1) =>
    {
      match &pw[0] {
        Expr::List(cases) => match &cases[0] {
          Expr::List(case) if case.len() == 2 => case[0].clone(),
          _ => f.clone(),
        },
        _ => f.clone(),
      }
    }
    _ => f.clone(),
  };
  let log_density = call("Log", vec![positive_branch(&density)]);
  let log_survival = call("Log", vec![positive_branch(&survival)]);
  let derivatives = |f: &Expr| -> Option<Vec<Expr>> {
    names
      .iter()
      .map(|name| {
        crate::evaluator::evaluate_expr_to_expr(&call(
          "D",
          vec![f.clone(), Expr::Identifier(name.clone())],
        ))
        .ok()
      })
      .collect()
  };
  let scores = derivatives(&log_density).zip(if any_censored {
    derivatives(&log_survival)
  } else {
    derivatives(&log_density)
  });
  if let Some((scores, survival_scores)) = scores {
    let score = |values: &[f64]| -> Option<Vec<f64>> {
      scores
        .iter()
        .zip(&survival_scores)
        .map(|(d, sd)| {
          let at_values = |e: &Expr| {
            let mut at_params = e.clone();
            for (name, v) in names.iter().zip(values) {
              at_params = crate::syntax::substitute_variable(
                &at_params,
                name,
                &Expr::Real(*v),
              );
            }
            crate::evaluator::evaluate_expr_to_expr(&at_params).ok()
          };
          let density_at = at_values(d)?;
          let survival_at = at_values(sd)?;
          let mut total = 0.0;
          for (&x, &is_censored) in data.iter().zip(censored) {
            let at = crate::syntax::substitute_variable(
              if is_censored {
                &survival_at
              } else {
                &density_at
              },
              "Woxi`FindDistributionParametersPoint",
              &Expr::Real(x),
            );
            total += crate::evaluator::evaluate_expr_to_expr(&at)
              .ok()
              .and_then(|e| try_eval_to_f64(&e))
              .filter(|v| v.is_finite())?;
          }
          Some(total)
        })
        .collect()
    };
    let m = best.len();
    for _ in 0..30 {
      let Some(g) = score(&best) else {
        break;
      };
      let mut hess = vec![vec![0.0; m]; m];
      let mut ok = true;
      for j in 0..m {
        let h = 1e-6 * best[j].abs().max(1e-6);
        let mut up = best.clone();
        let mut down = best.clone();
        up[j] += h;
        down[j] -= h;
        match (score(&up), score(&down)) {
          (Some(gu), Some(gd)) => {
            for i in 0..m {
              hess[i][j] = (gu[i] - gd[i]) / (2.0 * h);
            }
          }
          _ => ok = false,
        }
      }
      if !ok {
        break;
      }
      let Some(step) = solve_small(&hess, &g) else {
        break;
      };
      let candidate: Vec<f64> =
        best.iter().zip(&step).map(|(b, s)| b - s).collect();
      if !objective(&candidate).is_finite() {
        break;
      }
      let size = step
        .iter()
        .zip(&best)
        .map(|(s, b)| (s / b.abs().max(1e-12)).abs())
        .fold(0.0, f64::max);
      best = candidate;
      if size < 1e-15 {
        break;
      }
    }
  }
  Ok(Expr::List(
    params
      .iter()
      .zip(&best)
      .map(|(&i, &v)| rule(&dist_args[i], v))
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// Solve the small dense system `a x = b` by Gaussian elimination.
fn solve_small(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
  let n = b.len();
  let mut m: Vec<Vec<f64>> = a
    .iter()
    .zip(b)
    .map(|(row, &bi)| {
      let mut r = row.clone();
      r.push(bi);
      r
    })
    .collect();
  for c in 0..n {
    let pivot =
      (c..n).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
    if m[pivot][c].abs() < 1e-300 {
      return None;
    }
    m.swap(c, pivot);
    for r in 0..n {
      if r != c {
        let f = m[r][c] / m[c][c];
        for k in c..=n {
          m[r][k] -= f * m[c][k];
        }
      }
    }
  }
  Some((0..n).map(|i| m[i][n] / m[i][i]).collect())
}

/// `EstimatedDistribution[data, dist, …]`: `dist` with the estimates of
/// `FindDistributionParameters[data, dist, …]` in place of its parameters.
pub fn estimated_distribution_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || rejects_estimation("EstimatedDistribution", args) {
    return Ok(call("EstimatedDistribution", args.to_vec()));
  }
  // Data in one unit fit the distribution of their magnitudes, which is
  // then a distribution of quantities in that unit.
  if let Expr::List(items) = &args[0]
    && let Some((magnitudes, unit)) = common_unit(items)
    && !matches!(&args[1], Expr::FunctionCall { name, .. }
      if name == "QuantityDistribution")
  {
    let mut rest = args.to_vec();
    rest[0] = Expr::List(magnitudes.into());
    let fitted = estimated_distribution_ast(&rest)?;
    if matches!(&fitted, Expr::FunctionCall { name, .. }
      if name == "EstimatedDistribution")
    {
      return Ok(call("EstimatedDistribution", args.to_vec()));
    }
    return Ok(call("QuantityDistribution", vec![fitted, unit]));
  }
  let rules = find_distribution_parameters_ast(args)?;
  if !matches!(&rules, Expr::List(_)) {
    return Ok(call("EstimatedDistribution", args.to_vec()));
  }
  crate::evaluator::evaluate_expr_to_expr(&call(
    "ReplaceAll",
    vec![args[1].clone(), rules],
  ))
}

/// The magnitudes of `items` when all are quantities in the same unit,
/// and that unit.
fn common_unit(items: &[Expr]) -> Option<(Vec<Expr>, Expr)> {
  let mut unit: Option<&Expr> = None;
  let mut magnitudes = Vec::with_capacity(items.len());
  for item in items {
    let Expr::FunctionCall { name, args } = item else {
      return None;
    };
    if name != "Quantity" || args.len() != 2 {
      return None;
    }
    match unit {
      None => unit = Some(&args[1]),
      Some(u)
        if crate::syntax::expr_to_string(u)
          == crate::syntax::expr_to_string(&args[1]) => {}
      Some(_) => return None,
    }
    magnitudes.push(args[0].clone());
  }
  Some((magnitudes, unit?.clone()))
}
