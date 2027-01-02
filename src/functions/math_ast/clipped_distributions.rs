//! `TruncatedDistribution` and `CensoredDistribution` with bounds beyond the
//! values their distribution takes.

use super::*;
use crate::evaluator::evaluate_expr_to_expr;
use crate::functions::math_ast::exact_expectation::continuous_support;

/// The least and the greatest value of a distribution, and whether its values
/// are integers.
fn support(dist: &Expr) -> Option<(Expr, Expr, bool)> {
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  let ends = |spec: &Expr| match spec {
    Expr::List(ends) if ends.len() == 2 => {
      (!ends.iter().any(|e| matches!(e, Expr::List(_))))
        .then(|| (ends[0].clone(), ends[1].clone()))
    }
    _ => None,
  };
  let infinity = || id_expr("Infinity");
  let (low, high, discrete) = match (name.as_str(), args.as_slice()) {
    ("UniformDistribution" | "TriangularDistribution", [spec, ..]) => {
      let (low, high) = ends(spec)?;
      (low, high, false)
    }
    ("DiscreteUniformDistribution", [spec]) => {
      let (low, high) = ends(spec)?;
      (low, high, true)
    }
    ("PoissonDistribution" | "GeometricDistribution", [_]) => {
      (Expr::Integer(0), infinity(), true)
    }
    ("BinomialDistribution", [n, _]) => (Expr::Integer(0), n.clone(), true),
    (name, params) => {
      let (low, high) = continuous_support(name, params)?;
      (evaluate_expr_to_expr(&low).ok()?, high, false)
    }
  };
  Some((low, high, discrete))
}

/// The value of a bound, infinite ones included.
fn bound_value(e: &Expr) -> Option<f64> {
  match e {
    Expr::Identifier(s) if s == "Infinity" => Some(f64::INFINITY),
    _ if is_neg_infinity(e) => Some(f64::NEG_INFINITY),
    _ => try_eval_to_f64(e),
  }
}

/// A truncated or censored distribution whose bounds reach past the values of
/// `dist`: those bounds end at the outermost values, and bounds that cut
/// nothing off leave `dist` itself. A truncated uniform distribution is one
/// over what is left. `None` when the bounds stay as they are.
pub fn clipped_distribution(
  head: &str,
  bounds: &Expr,
  dist: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::List(ends) = bounds else {
    return None;
  };
  let [low, high] = ends.as_slice() else {
    return None;
  };
  if [low, high].iter().any(|e| matches!(e, Expr::List(_))) {
    return None;
  }
  let (first, last, discrete) = support(dist)?;
  let truncated = head == "TruncatedDistribution";
  let Expr::FunctionCall { name, .. } = dist else {
    return None;
  };
  let value = |e: Expr| evaluate_expr_to_expr(&e);
  if truncated && name.ends_with("UniformDistribution") {
    // A distribution that is none has no values to keep.
    if let (Some(a), Some(b)) = (bound_value(&first), bound_value(&last))
      && a > b
    {
      return None;
    }
    // The values of a discrete distribution lie above the lower bound.
    let (low, high) = if discrete {
      (
        plus2(Expr::Integer(1), call1("Floor", low.clone())),
        call1("Floor", high.clone()),
      )
    } else {
      (low.clone(), high.clone())
    };
    let low = match value(call("Max", vec![first, low])) {
      Ok(low) => low,
      Err(e) => return Some(Err(e)),
    };
    let high = match value(call("Min", vec![last, high])) {
      Ok(high) => high,
      Err(e) => return Some(Err(e)),
    };
    let empty = match (bound_value(&low), bound_value(&high)) {
      (Some(a), Some(b)) => a > b || a == b && !discrete,
      _ => false,
    };
    if discrete && empty {
      return None;
    }
    let left = Expr::List(vec![low, high].into());
    if !empty {
      return Some(value(call1(name, left)));
    }
    return (!crate::evaluator::expr_equal(&left, bounds))
      .then(|| Ok(call(head, vec![left, dist.clone()])));
  }
  if truncated && discrete {
    return None;
  }
  let (a, b) = (bound_value(low)?, bound_value(high)?);
  let (from, to) = (bound_value(&first)?, bound_value(&last)?);
  if a <= from && b >= to {
    return Some(Ok(dist.clone()));
  }
  let kept = |out: bool, end: &Expr, bound: &Expr| {
    if out { end.clone() } else { bound.clone() }
  };
  (a < from || b > to).then(|| {
    let ends = vec![kept(a < from, &first, low), kept(b > to, &last, high)];
    Ok(call(head, vec![Expr::List(ends.into()), dist.clone()]))
  })
}
