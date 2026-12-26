use super::utilities::expr_to_f64;
#[allow(unused_imports)]
use super::utilities::*;
use super::*;
use crate::functions::math_ast::{gcd_i128, rat_reduce};

/// Shared AllTrue/AnyTrue/NoneTrue implementation: apply the predicate
/// to every element at exactly the requested level (default 1) and
/// combine via And/Or/Nor, mirroring wolframscript: non-boolean test
/// results stay symbolic (AllTrue[{a, b}, f] = f[a] && f[b]), atoms
/// have no level-1 elements and yield the vacuous result, general
/// heads and associations are traversed, and an invalid level emits
/// ::intnm.
fn quantifier_ast(
  fname: &str,
  combiner: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let level: usize = if args.len() == 3 {
    match &args[2] {
      Expr::Integer(n) if (0..=i64::MAX as i128).contains(n) => *n as usize,
      _ => {
        let call = unevaluated(fname, args);
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!(
            "{fname}::intnm: Non-negative machine-sized integer expected at position 3 in "
          ),
          &call,
          ".",
        ));
        return Ok(call);
      }
    }
  } else {
    1
  };

  let mut elements = Vec::new();
  collect_at_level(&args[0], level, &mut elements);

  let results: Result<Vec<Expr>, InterpreterError> = elements
    .iter()
    .map(|e| apply_func_ast(&args[1], e))
    .collect();
  crate::evaluator::evaluate_function_call_ast(combiner, &results?)
}

/// AST-based AllTrue: And of the predicate over elements at a level.
pub fn all_true_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  quantifier_ast("AllTrue", "And", args)
}

/// AST-based AnyTrue: Or of the predicate over elements at a level.
pub fn any_true_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  quantifier_ast("AnyTrue", "Or", args)
}

/// AST-based NoneTrue: Nor of the predicate over elements at a level.
pub fn none_true_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  quantifier_ast("NoneTrue", "Nor", args)
}

/// Helper: collect all parts at a given level depth.
/// Level 0 = the expression itself, level 1 = direct sub-parts, etc.
fn collect_at_level(expr: &Expr, level: usize, result: &mut Vec<Expr>) {
  if level == 0 {
    result.push(expr.clone());
    return;
  }
  match expr {
    Expr::List(items) => {
      for item in items {
        collect_at_level(item, level - 1, result);
      }
    }
    Expr::Association(pairs) => {
      // Association level 1 parts are the values
      for (_key, value) in pairs {
        collect_at_level(value, level - 1, result);
      }
    }
    // The parts of any other head (`x -> 1`, `x^2`), atoms having none.
    _ => {
      for item in expr_children(expr).unwrap_or_default() {
        collect_at_level(&item, level - 1, result);
      }
    }
  }
}

/// AllMatch[list, pattern] - True if all elements at level 1 match pattern
/// AllMatch[list, pattern, n] - True if all elements at level n match pattern
pub fn all_match_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "AllMatch expects 2 or 3 arguments".into(),
    ));
  }
  let level = if args.len() == 3 {
    match &args[2] {
      Expr::Integer(n) if *n >= 0 => *n as usize,
      _ => {
        return Ok(unevaluated("AllMatch", args));
      }
    }
  } else {
    1
  };

  let mut parts = Vec::new();
  collect_at_level(&args[0], level, &mut parts);

  for part in &parts {
    if !matches_pattern_ast(part, &args[1]) {
      return Ok(bool_expr(false));
    }
  }
  Ok(bool_expr(true))
}

/// AnyMatch[list, pattern] - True if any element at level 1 matches pattern
/// AnyMatch[list, pattern, n] - True if any element at level n matches pattern
pub fn any_match_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "AnyMatch expects 2 or 3 arguments".into(),
    ));
  }
  let level = if args.len() == 3 {
    match &args[2] {
      Expr::Integer(n) if *n >= 0 => *n as usize,
      _ => {
        return Ok(unevaluated("AnyMatch", args));
      }
    }
  } else {
    1
  };

  let mut parts = Vec::new();
  collect_at_level(&args[0], level, &mut parts);

  for part in &parts {
    if matches_pattern_ast(part, &args[1]) {
      return Ok(bool_expr(true));
    }
  }
  Ok(bool_expr(false))
}

/// AST-based GroupBy: group elements by the value of a function.
/// GroupBy[{a, b, c}, f] -> association of f[x] -> {elements with that f value}
pub fn group_by_ast(
  list: &Expr,
  func: &Expr,
) -> Result<Expr, InterpreterError> {
  // On an association, group its values by `f` (or `f -> g`). Each group is a
  // sub-association preserving the original keys, so e.g.
  // GroupBy[<|a -> 1, b -> 2, c -> 3|>, EvenQ] gives
  // <|False -> <|a -> 1, c -> 3|>, True -> <|b -> 2|>|>.
  if let Expr::Association(assoc_pairs) = list {
    // `{f1, f2, …}` sub-groups level by level, the innermost group still
    // being a sub-association of the original keys.
    if let Expr::List(funcs) = func {
      return group_by_nested_assoc(assoc_pairs, funcs);
    }
    let (key_func, val_func): (&Expr, Option<&Expr>) = match func {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => (pattern.as_ref(), Some(replacement.as_ref())),
      _ => (func, None),
    };
    use std::collections::HashMap;
    let mut groups: HashMap<String, Vec<(Expr, Expr)>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (k, v) in assoc_pairs {
      let key = apply_func_ast(key_func, v)?;
      let key_str = expr_to_string(&key);
      let stored = match val_func {
        Some(g) => apply_func_ast(g, v)?,
        None => v.clone(),
      };
      if let Some(group) = groups.get_mut(&key_str) {
        group.push((k.clone(), stored));
      } else {
        order.push(key_str.clone());
        groups.insert(key_str, vec![(k.clone(), stored)]);
      }
    }
    let pairs: Vec<(Expr, Expr)> = order
      .into_iter()
      .map(|ks| {
        let entries = groups.remove(&ks).unwrap();
        let key_expr =
          crate::syntax::string_to_expr(&ks).unwrap_or(Expr::Raw(ks));
        (key_expr, Expr::Association(entries))
      })
      .collect();
    return Ok(Expr::Association(pairs));
  }

  let Expr::List(items) = list else {
    return Ok(call("GroupBy", vec![list.clone(), func.clone()]));
  };

  // `GroupBy[list, {f1, f2, ...}]` groups by `f1`, then sub-groups each result
  // by `f2`, and so on, producing nested associations.
  if let Expr::List(funcs) = func {
    return group_by_nested(items, funcs);
  }

  // `GroupBy[list, f -> g]` groups by `f` but stores `g[element]` in each
  // group instead of the element itself.
  let (key_func, val_func): (&Expr, Option<&Expr>) = match func {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => (pattern.as_ref(), Some(replacement.as_ref())),
    _ => (func, None),
  };

  use std::collections::HashMap;
  let mut groups: HashMap<String, Vec<Expr>> = HashMap::new();
  let mut order: Vec<String> = Vec::new();

  for item in items {
    let key = apply_func_ast(key_func, item)?;
    let key_str = expr_to_string(&key);
    let value = match val_func {
      Some(g) => apply_func_ast(g, item)?,
      None => item.clone(),
    };
    if let Some(group) = groups.get_mut(&key_str) {
      group.push(value);
    } else {
      order.push(key_str.clone());
      groups.insert(key_str, vec![value]);
    }
  }

  // Build association preserving order
  let pairs: Vec<(Expr, Expr)> = order
    .into_iter()
    .map(|k| {
      let items = groups.remove(&k).unwrap();
      let key_expr = crate::syntax::string_to_expr(&k).unwrap_or(Expr::Raw(k));
      (key_expr, Expr::List(items.into()))
    })
    .collect();

  Ok(Expr::Association(pairs))
}

/// Nested GroupBy: group `items` by `funcs[0]`, then recursively group each
/// result by the remaining functions. With a single function this is the
/// ordinary flat grouping; an empty list leaves the items ungrouped.
fn group_by_nested(
  items: &[Expr],
  funcs: &[Expr],
) -> Result<Expr, InterpreterError> {
  if funcs.is_empty() {
    return Ok(Expr::List(items.to_vec().into()));
  }

  use std::collections::HashMap;
  let mut groups: HashMap<String, Vec<Expr>> = HashMap::new();
  let mut order: Vec<String> = Vec::new();
  for item in items {
    let key = apply_func_ast(&funcs[0], item)?;
    let key_str = expr_to_string(&key);
    if let Some(group) = groups.get_mut(&key_str) {
      group.push(item.clone());
    } else {
      order.push(key_str.clone());
      groups.insert(key_str, vec![item.clone()]);
    }
  }

  let rest = &funcs[1..];
  let mut pairs: Vec<(Expr, Expr)> = Vec::with_capacity(order.len());
  for k in order {
    let group_items = groups.remove(&k).unwrap();
    let key_expr = crate::syntax::string_to_expr(&k).unwrap_or(Expr::Raw(k));
    let value = if rest.is_empty() {
      Expr::List(group_items.into())
    } else {
      group_by_nested(&group_items, rest)?
    };
    pairs.push((key_expr, value));
  }
  Ok(Expr::Association(pairs))
}

/// `GroupBy[assoc, {f1, f2, …}]`: the association counterpart of
/// [`group_by_nested`]. The level functions see the association's *values*,
/// and the innermost group keeps the original keys, so with one level this
/// agrees with `GroupBy[assoc, f]`.
fn group_by_nested_assoc(
  entries: &[(Expr, Expr)],
  funcs: &[Expr],
) -> Result<Expr, InterpreterError> {
  if funcs.is_empty() {
    return Ok(Expr::Association(entries.to_vec()));
  }

  use std::collections::HashMap;
  let mut groups: HashMap<String, Vec<(Expr, Expr)>> = HashMap::new();
  let mut order: Vec<String> = Vec::new();
  for (k, v) in entries {
    let key = apply_func_ast(&funcs[0], v)?;
    let key_str = expr_to_string(&key);
    if let Some(group) = groups.get_mut(&key_str) {
      group.push((k.clone(), v.clone()));
    } else {
      order.push(key_str.clone());
      groups.insert(key_str, vec![(k.clone(), v.clone())]);
    }
  }

  let rest = &funcs[1..];
  let mut pairs: Vec<(Expr, Expr)> = Vec::with_capacity(order.len());
  for k in order {
    let group_entries = groups.remove(&k).unwrap();
    let key_expr = crate::syntax::string_to_expr(&k).unwrap_or(Expr::Raw(k));
    let value = if rest.is_empty() {
      Expr::Association(group_entries)
    } else {
      group_by_nested_assoc(&group_entries, rest)?
    };
    pairs.push((key_expr, value));
  }
  Ok(Expr::Association(pairs))
}

/// Apply `GroupBy`'s reducer to the grouped values. A `{f1, …, fk}` spec
/// nests the result k levels deep and the reducer runs on the innermost
/// groups, so `depth` is the length of the spec (1 for a plain one). A depth
/// of 0 — from the empty spec `{}`, which does not group at all — reduces the
/// whole collection.
pub fn reduce_groups_ast(
  grouped: &Expr,
  reducer: &Expr,
  depth: usize,
) -> Result<Expr, InterpreterError> {
  if depth == 0 {
    return apply_func_ast(reducer, grouped);
  }
  match grouped {
    Expr::Association(pairs) => {
      let reduced: Result<Vec<(Expr, Expr)>, InterpreterError> = pairs
        .iter()
        .map(|(k, v)| {
          Ok((k.clone(), reduce_groups_ast(v, reducer, depth - 1)?))
        })
        .collect();
      Ok(Expr::Association(reduced?))
    }
    other => Ok(other.clone()),
  }
}

/// Closed-form Median for known distributions. Returns None for
/// distributions whose median Woxi cannot express symbolically.
fn distribution_median(name: &str, dargs: &[Expr]) -> Option<Expr> {
  if let Some(r) =
    crate::functions::math_ast::extended_distributions::extended_property(
      "Median", name, dargs, None,
    )
  {
    return r.ok();
  }
  match name {
    "ErlangDistribution" => crate::functions::math_ast::quantile_ast(&[
      call(name, dargs.to_vec()),
      crate::functions::math_ast::make_rational(1, 2),
    ])
    .ok()
    .filter(
      |q| !matches!(q, Expr::FunctionCall { name, .. } if name == "Quantile"),
    ),
    "SinghMaddalaDistribution" | "BenktanderWeibullDistribution" => {
      crate::functions::quantile_distribution_closed_form(
        name,
        dargs,
        &crate::functions::math_ast::make_rational(1, 2),
      )
    }
    "PowerDistribution" if dargs.len() == 2 => {
      // Median[PowerDistribution[k, a]] = 1/(2^(1/a) k).
      let (k, a) = (dargs[0].clone(), dargs[1].clone());
      let med = div2(
        Expr::Integer(1),
        times(vec![pow2(Expr::Integer(2), pow2(a, Expr::Integer(-1))), k]),
      );
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "LogisticDistribution" => match dargs.len() {
      0 => Some(Expr::Integer(0)),
      2 => Some(dargs[0].clone()),
      _ => None,
    },
    "HalfNormalDistribution" if dargs.len() == 1 => {
      let theta = dargs[0].clone();
      // Median = Sqrt[Pi] * InverseErf[1/2] / theta
      let sqrt_pi = call1("Sqrt", id_expr("Pi"));
      let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
      let inverse_erf_half = call1("InverseErf", half);
      let numer = times(vec![sqrt_pi, inverse_erf_half]);
      let med = div2(numer, theta);
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "FrechetDistribution" if dargs.len() == 2 || dargs.len() == 3 => {
      let a = dargs[0].clone();
      let b = dargs[1].clone();
      let mu = if dargs.len() == 3 {
        Some(dargs[2].clone())
      } else {
        None
      };
      // Median = μ + b * Log[2]^(-1/a) ≡ μ + b / Log[2]^(1/a)
      let log2 = call1("Log", Expr::Integer(2));
      let inv_a = div2(Expr::Integer(1), a);
      let denom = pow(log2, inv_a);
      let b_over = div2(b, denom);
      let med = match mu {
        Some(m) => plus2(m, b_over),
        None => b_over,
      };
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "ExtremeValueDistribution" => {
      let (a, b) = match dargs.len() {
        0 => (Expr::Integer(0), Expr::Integer(1)),
        2 => (dargs[0].clone(), dargs[1].clone()),
        _ => return None,
      };
      // Median = a - b * Log[Log[2]]
      let log2 = call1("Log", Expr::Integer(2));
      let log_log2 = call1("Log", log2);
      let med = minus2(a, times2(b, log_log2));
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "LaplaceDistribution" if dargs.len() == 2 => {
      // Median[LaplaceDistribution[mu, beta]] = mu
      Some(dargs[0].clone())
    }
    "HypoexponentialDistribution" if dargs.len() == 1 => {
      hypoexponential_median(&dargs[0])
    }
    "NormalDistribution" if dargs.len() == 2 => {
      // Median[NormalDistribution[mu, sigma]] = mu (symmetric about mu)
      Some(dargs[0].clone())
    }
    "CauchyDistribution" if dargs.len() == 2 => {
      // Median[CauchyDistribution[a, b]] = a (symmetric about a)
      Some(dargs[0].clone())
    }
    "ChiDistribution" if dargs.len() == 1 => {
      // Median[ChiDistribution[v]] =
      //   Sqrt[2] * Sqrt[InverseGammaRegularized[v/2, 0, 1/2]].
      let v = dargs[0].clone();
      let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
      let v_half = div2(v, Expr::Integer(2));
      let inv_gamma = call(
        "InverseGammaRegularized",
        vec![v_half, Expr::Integer(0), half],
      );
      let sqrt_inner = call1("Sqrt", inv_gamma);
      let sqrt2 = call1("Sqrt", Expr::Integer(2));
      let med = times2(sqrt2, sqrt_inner);
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "BernoulliDistribution" if dargs.len() == 1 => {
      // Median[BernoulliDistribution[p]] = Piecewise[{{1, p > 1/2}}, 0].
      let p = dargs[0].clone();
      let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
      let cond = Expr::Comparison {
        operands: vec![p, half],
        operators: vec![ComparisonOp::Greater],
      };
      let pair = Expr::List(vec![Expr::Integer(1), cond].into());
      let cases = Expr::List(vec![pair].into());
      let med = call("Piecewise", vec![cases, Expr::Integer(0)]);
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "DagumDistribution" if dargs.len() == 3 => {
      // Median[DagumDistribution[p, a, b]] = b / (-1 + 2^(1/p))^(1/a),
      // from inverting the CDF (1 + (b/x)^a)^(-p) = 1/2.
      let p = dargs[0].clone();
      let a = dargs[1].clone();
      let b = dargs[2].clone();
      let inv_p = div2(Expr::Integer(1), p);
      let two_pow = pow2(Expr::Integer(2), inv_p);
      let base = plus2(Expr::Integer(-1), two_pow);
      let inv_a = div2(Expr::Integer(1), a);
      let denom = pow2(base, inv_a);
      let med = div2(b, denom);
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "BetaDistribution" if dargs.len() == 2 => {
      // Median[BetaDistribution[a, b]] = InverseBetaRegularized[1/2, a, b].
      let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
      Some(call(
        "InverseBetaRegularized",
        vec![half, dargs[0].clone(), dargs[1].clone()],
      ))
    }
    "ParetoDistribution" if dargs.len() == 2 => {
      // Median[ParetoDistribution[k, a]] = k * 2^(1/a)
      let k = dargs[0].clone();
      let a = dargs[1].clone();
      let inv_a = div2(Expr::Integer(1), a);
      let pow_term = pow2(Expr::Integer(2), inv_a);
      let med = times2(k, pow_term);
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "WeibullDistribution" if dargs.len() == 2 => {
      let a = dargs[0].clone();
      let b = dargs[1].clone();
      // Median = b * Log[2]^(1/a)
      let log2 = call1("Log", Expr::Integer(2));
      let inv_a = div2(Expr::Integer(1), a);
      let pow_term = pow2(log2, inv_a);
      let med = times2(b, pow_term);
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "LogNormalDistribution" if dargs.len() == 2 => {
      // Median[LogNormalDistribution[mu, sigma]] = E^mu
      let med = pow2(const_expr("E"), dargs[0].clone());
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "ExponentialDistribution" if dargs.len() == 1 => {
      // Median[ExponentialDistribution[lambda]] = Log[2]/lambda. Reuses
      // the closed-form Quantile path which already returns -Log[1-p]/lambda.
      let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
      let quantile_call = call(
        "Quantile",
        vec![unevaluated("ExponentialDistribution", dargs), half],
      );
      crate::evaluator::evaluate_expr_to_expr(&quantile_call).ok()
    }
    "UniformDistribution" | "ArcSinDistribution" if dargs.len() == 1 => {
      let Expr::List(bounds) = &dargs[0] else {
        return None;
      };
      if bounds.len() != 2 {
        return None;
      }
      // Median = (a + b)/2. ArcSinDistribution is also symmetric about
      // the midpoint of its support, so the same formula applies.
      let sum = plus2(bounds[0].clone(), bounds[1].clone());
      let med = div2(sum, Expr::Integer(2));
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "StudentTDistribution" if dargs.len() == 1 => {
      // Median[StudentTDistribution[v]] = 0 (symmetric about 0 for every v).
      Some(Expr::Integer(0))
    }
    "RayleighDistribution" if dargs.len() == 1 => {
      let sigma = dargs[0].clone();
      // Median = sigma * Sqrt[Log[4]]
      let log4 = call1("Log", Expr::Integer(4));
      let sqrt_log4 = call1("Sqrt", log4);
      let med = times2(sigma, sqrt_log4);
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "DiscreteUniformDistribution" if dargs.len() == 1 => {
      let Expr::List(bounds) = &dargs[0] else {
        return None;
      };
      if bounds.len() != 2 {
        return None;
      }
      let imin = bounds[0].clone();
      let imax = bounds[1].clone();
      // Median = -1 + min + Max[1, Ceiling[(1 + max - min)/2]]
      let diff = minus2(imax, imin.clone());
      let one_plus_diff = plus2(Expr::Integer(1), diff);
      let half = div2(one_plus_diff, Expr::Integer(2));
      let ceiling = call1("Ceiling", half);
      let max_call = call("Max", vec![Expr::Integer(1), ceiling]);
      let med = plus2(Expr::Integer(-1), plus2(imin, max_call));
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "InverseGammaDistribution" if dargs.len() == 2 => {
      let a = dargs[0].clone();
      let b = dargs[1].clone();
      // Median = b / InverseGammaRegularized[a, 1/2]
      let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
      let denom = call("InverseGammaRegularized", vec![a, half]);
      let med = div2(b, denom);
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    "GompertzMakehamDistribution" if dargs.len() == 2 => {
      let lambda = dargs[0].clone();
      let xi = dargs[1].clone();
      // Median = Log[1 + Log[2]/xi] / lambda
      let log2 = call1("Log", Expr::Integer(2));
      let log2_over_xi = div2(log2, xi);
      let one_plus = plus2(Expr::Integer(1), log2_over_xi);
      let log_arg = call1("Log", one_plus);
      let med = div2(log_arg, lambda);
      crate::evaluator::evaluate_expr_to_expr(&med).ok()
    }
    // Median[dist] = Quantile[dist, 1/2]. Any distribution not matched by a
    // specific arm above (the gamma family, the discrete BinomialDistribution /
    // PoissonDistribution / GeometricDistribution / DiscreteUniformDistribution,
    // GumbelDistribution, FRatioDistribution, …) delegates to the closed-form
    // 1/2 quantile, which wolframscript uses to define the median.
    _ => {
      let half = crate::functions::math_ast::make_rational(1, 2);
      crate::functions::math_ast::quantile_distribution_closed_form(
        name, dargs, &half,
      )
    }
  }
}

/// `Median[HypoexponentialDistribution[{lambda_1, ..., lambda_n}]]`.
///
/// The CDF F(x) of a hypoexponential with distinct positive rates is
///   F(x) = 1 - Σ_i c_i e^(-lambda_i x),  c_i = Π_{j ≠ i} lambda_j/(lambda_j - lambda_i).
/// The median is the solution of F(x) = 1/2. For a single rate the
/// distribution collapses to ExponentialDistribution[lambda] (median
/// Log[2]/lambda). For integer-rate cases we additionally check whether
/// x = Log[2] (i.e. u = 1/2) is a root — when so, F has the closed-form
/// median Log[2].
fn hypoexponential_median(arg: &Expr) -> Option<Expr> {
  let Expr::List(rates) = arg else {
    return None;
  };
  if rates.is_empty() {
    return None;
  }
  // Single-rate case: HypoexponentialDistribution[{lambda}] = Exp(lambda).
  if rates.len() == 1 {
    let lambda = rates[0].clone();
    let log2 = call1("Log", Expr::Integer(2));
    let med = div2(log2, lambda);
    return crate::evaluator::evaluate_expr_to_expr(&med).ok();
  }

  // Multi-rate case: only handle distinct positive-integer rates and test
  // whether u = 1/2 is a root of the CDF polynomial Σ_i c_i u^lambda_i = 1/2.
  let mut int_rates: Vec<i128> = Vec::with_capacity(rates.len());
  for r in rates {
    let Expr::Integer(n) = r else { return None };
    if *n <= 0 {
      return None;
    }
    int_rates.push(*n);
  }
  // Distinct rates required for the simple partial-fraction formula.
  let mut sorted = int_rates.clone();
  sorted.sort_unstable();
  for w in sorted.windows(2) {
    if w[0] == w[1] {
      return None;
    }
  }

  // Compute Σ_i c_i / 2^lambda_i as an exact rational p/q (with q > 0).
  // We accumulate as (num, den) in lowest terms.
  let n = int_rates.len();
  let mut sum_num: i128 = 0;
  let mut sum_den: i128 = 1;
  for i in 0..n {
    let li = int_rates[i];
    // c_i = Π_{j ≠ i} lambda_j / (lambda_j - lambda_i).
    let mut ci_num: i128 = 1;
    let mut ci_den: i128 = 1;
    for j in 0..n {
      if j == i {
        continue;
      }
      let lj = int_rates[j];
      ci_num = ci_num.checked_mul(lj)?;
      let diff = lj - li;
      ci_den = ci_den.checked_mul(diff)?;
    }
    // term = c_i / 2^lambda_i = ci_num / (ci_den * 2^li)
    let pow_two = 1i128.checked_shl(li.try_into().ok()?)?;
    let term_den = ci_den.checked_mul(pow_two)?;
    let term_num = ci_num;
    // Add term_num/term_den to sum_num/sum_den.
    let new_num =
      sum_num.checked_mul(term_den)? + term_num.checked_mul(sum_den)?;
    let new_den = sum_den.checked_mul(term_den)?;
    (sum_num, sum_den) = rat_reduce(new_num, new_den);
  }

  // sum equals 1/2 iff 2 * sum_num == sum_den.
  if sum_num.checked_mul(2)? == sum_den {
    return Some(call1("Log", Expr::Integer(2)));
  }
  None
}

/// Numeric ordering key for a Median element. Handles plain numbers and
/// rationals directly, and falls back to numericizing symbolic-but-real values
/// (Pi, E, Sin[1], ...) via `N[expr]` so an exact list like {Pi, E, 1} can be
/// sorted. Returns `None` for non-numeric expressions.
fn median_sort_key(e: &Expr) -> Option<f64> {
  if let Some(n) = crate::functions::math_ast::expr_to_num(e) {
    return Some(n);
  }
  let n_call = call1("N", e.clone());
  match crate::evaluator::evaluate_expr_to_expr(&n_call).ok()? {
    Expr::Real(f) => Some(f),
    Expr::Integer(n) => Some(n as f64),
    other => crate::functions::math_ast::expr_to_num(&other),
  }
}

/// AST-based Median: calculate median of a list.
pub fn median_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  // A SparseArray argument is handled via its dense form.
  if let Some(dense) = super::densify_sparse_array(list) {
    return median_ast(&dense);
  }
  // Distribution-form input: Median[dist] → quantile at p = 1/2.
  if let Expr::FunctionCall { name, args } = list
    && independent_components(list).is_none()
    && let Some(med) = distribution_median(name, args)
  {
    return Ok(med);
  }
  let Expr::List(items) = list else {
    crate::functions::math_ast::emit_rectt_if_numeric(
      "Median",
      std::slice::from_ref(list),
    );
    return Ok(call1("Median", list.clone()));
  };

  // Median requires a rectangular array of real numbers; a ragged/mixed array
  // or one with symbolic or complex entries emits Median::rectn. (Empty lists
  // pass through to the unevaluated handling below.)
  if !items.is_empty()
    && let Some(uneval) =
      crate::functions::math_ast::rectn_if_not_real_rectangular(
        "Median",
        std::slice::from_ref(list),
      )
  {
    return Ok(uneval);
  }

  if items.is_empty() {
    return Ok(call1("Median", Expr::List(vec![].into())));
  }
  // The middle one of an odd number of dates.
  if items.len() % 2 == 1
    && items.iter().all(
      |e| matches!(e, Expr::FunctionCall { name, .. } if name == "DateObject"),
    )
    && let Expr::List(sorted) = &crate::evaluator::evaluate_function_call_ast(
      "Sort",
      std::slice::from_ref(list),
    )?
  {
    return Ok(sorted[items.len() / 2].clone());
  }

  // Check for list-of-lists (matrix) input → columnwise median
  if items.iter().all(|item| matches!(item, Expr::List(_))) {
    let rows: Vec<&crate::ExprList> = items
      .iter()
      .filter_map(|item| {
        if let Expr::List(row) = item {
          Some(row)
        } else {
          None
        }
      })
      .collect();
    if !rows.is_empty() {
      let ncols = rows[0].len();
      if rows.iter().all(|r| r.len() == ncols) {
        let mut result = Vec::new();
        for col in 0..ncols {
          let column: Vec<Expr> = rows.iter().map(|r| r[col].clone()).collect();
          let col_median = median_ast(&Expr::List(column.into()))?;
          result.push(col_median);
        }
        return Ok(Expr::List(result.into()));
      }
    }
  }

  // Quantity lists sharing one unit: sort by magnitude, then take the middle
  // element (odd count) or the mean of the two middle ones (even count).
  // Matches wolframscript (e.g. Median[{Quantity[2,"m"], Quantity[4,"m"]}]).
  let is_quantity = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "Quantity" && args.len() == 2)
  };
  if items.iter().all(is_quantity) {
    let unit_key = |e: &Expr| -> Option<String> {
      if let Expr::FunctionCall { args, .. } = e {
        Some(expr_to_string(&args[1]))
      } else {
        None
      }
    };
    let mag = |e: &Expr| -> Option<f64> {
      if let Expr::FunctionCall { args, .. } = e {
        expr_to_f64(&args[0])
      } else {
        None
      }
    };
    let u0 = unit_key(&items[0]);
    if u0.is_some()
      && items.iter().all(|i| unit_key(i) == u0)
      && items.iter().all(|i| mag(i).is_some())
    {
      let mut sorted: Vec<Expr> = items.iter().cloned().collect();
      sorted.sort_by(|a, b| {
        mag(a)
          .unwrap()
          .partial_cmp(&mag(b).unwrap())
          .unwrap_or(std::cmp::Ordering::Equal)
      });
      let len = sorted.len();
      if len % 2 == 1 {
        return Ok(sorted[len / 2].clone());
      }
      let avg = div2(
        plus(vec![sorted[len / 2 - 1].clone(), sorted[len / 2].clone()]),
        Expr::Integer(2),
      );
      return crate::evaluator::evaluate_expr_to_expr(&avg);
    }
  }

  // Check if all items are integers
  let all_integers = items.iter().all(|i| matches!(i, Expr::Integer(_)));

  if all_integers {
    // Sort integer values
    let mut int_values: Vec<i128> = items
      .iter()
      .filter_map(|i| {
        if let Expr::Integer(n) = i {
          Some(*n)
        } else {
          None
        }
      })
      .collect();
    int_values.sort_unstable();

    let len = int_values.len();
    if len % 2 == 1 {
      Ok(Expr::Integer(int_values[len / 2]))
    } else {
      // Average of two middle values
      let a = int_values[len / 2 - 1];
      let b = int_values[len / 2];
      let sum = a + b;
      if sum % 2 == 0 {
        Ok(Expr::Integer(sum / 2))
      } else {
        // Return as Rational
        Ok(call("Rational", vec![Expr::Integer(sum), Expr::Integer(2)]))
      }
    }
  } else {
    // Numeric sort key for every element. `median_sort_key` handles rationals
    // and symbolic-but-real values (Pi, E, Sin[1], ...) so we can order an
    // exact list like {Pi, E, 1} or {1/2, 1/3, 1/4}. If any element has no
    // numeric value the rectn check above should already have bailed, but stay
    // safe.
    let mut keyed: Vec<(f64, &Expr)> = Vec::with_capacity(items.len());
    for item in items {
      if let Some(n) = median_sort_key(item) {
        keyed.push((n, item));
      } else {
        return Ok(call1("Median", list.clone()));
      }
    }
    keyed.sort_by(|a, b| {
      a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
    });

    let len = keyed.len();

    // Median returns the middle element verbatim (odd count) or the mean of the
    // two middle elements (even count), preserving each element's exact/inexact
    // nature: the selected element keeps its type, and the even-case mean is
    // re-evaluated so it simplifies (e.g. {1/2,1/3,1/4,1/5} -> 7/24,
    // {Pi,E,1,2} -> (2 + E)/2, {1.,3} -> 2.).
    if len % 2 == 1 {
      Ok(keyed[len / 2].1.clone())
    } else {
      let avg = div2(
        plus(vec![keyed[len / 2 - 1].1.clone(), keyed[len / 2].1.clone()]),
        Expr::Integer(2),
      );
      crate::evaluator::evaluate_expr_to_expr(&avg)
    }
  }
}

/// Helper to convert an expression to f64, handling Rational.
fn take_expr_to_f64(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Integer(n) => Some(*n as f64),
    Expr::Real(f) => Some(*f),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(a), Expr::Integer(b)) = (&args[0], &args[1]) {
        Some(*a as f64 / *b as f64)
      } else {
        None
      }
    }
    _ => None,
  }
}

/// TakeLargest/TakeSmallest over an association: rank entries by their
/// (numeric) value and return an association of the `n` extreme key -> value
/// pairs, sorted by value (descending for largest, ascending for smallest;
/// stable, so ties keep their original order).
fn take_extreme_assoc(
  pairs: &[(Expr, Expr)],
  n: i128,
  largest: bool,
) -> Option<Result<Expr, InterpreterError>> {
  // Require every value to be numeric; otherwise let the caller leave the
  // call unevaluated.
  let mut keyed: Vec<((Expr, Expr), f64)> = Vec::with_capacity(pairs.len());
  for (k, v) in pairs {
    let val = take_expr_to_f64(v)?;
    keyed.push(((k.clone(), v.clone()), val));
  }
  if n < 0 || n as usize > keyed.len() {
    return None;
  }
  keyed.sort_by(|a, b| {
    let o = a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal);
    if largest { o.reverse() } else { o }
  });
  let result: Vec<(Expr, Expr)> = keyed
    .into_iter()
    .take(n as usize)
    .map(|(kv, _)| kv)
    .collect();
  Some(Ok(Expr::Association(result)))
}

/// AST-based TakeLargest: take n largest elements.
///
/// Non-numeric elements (like `Missing[...]`) are silently dropped,
/// matching Wolfram's default ExcludedForms -> {_Missing} behavior.
pub fn take_largest_ast(
  list: &Expr,
  n: i128,
) -> Result<Expr, InterpreterError> {
  if let Expr::Association(pairs) = list
    && let Some(result) = take_extreme_assoc(pairs, n, true)
  {
    return result;
  }
  let Expr::List(items) = list else {
    return Ok(call("TakeLargest", vec![list.clone(), Expr::Integer(n)]));
  };

  // Extract numeric values, skipping non-numeric entries.
  let mut keyed: Vec<(f64, Expr)> = Vec::new();
  for item in items {
    if let Some(v) = take_expr_to_f64(item) {
      keyed.push((v, item.clone()));
    }
  }

  // Only fail if we'd need more numeric values than the list contains.
  if n as usize > keyed.len() {
    return Ok(call("TakeLargest", vec![list.clone(), Expr::Integer(n)]));
  }

  keyed
    .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

  let result: Vec<Expr> =
    keyed.into_iter().take(n as usize).map(|(_, e)| e).collect();

  Ok(Expr::List(result.into()))
}

/// AST-based TakeLargest with explicit ExcludedForms option.
///
/// Items matching any pattern in `excluded_forms` are filtered out
/// before sorting. Remaining items are sorted in canonical descending
/// order (the reverse of `Sort`), then the first `n` are returned.
pub fn take_largest_excluded_ast(
  list: &Expr,
  n: i128,
  excluded_forms: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Expr::List(items) = list else {
    return Ok(call("TakeLargest", vec![list.clone(), Expr::Integer(n)]));
  };

  let filtered: Vec<Expr> = items
    .iter()
    .filter(|it| {
      !excluded_forms.iter().any(|p| {
        crate::evaluator::pattern_matching::match_pattern(it, p).is_some()
      })
    })
    .cloned()
    .collect();

  if n as usize > filtered.len() {
    return Ok(call("TakeLargest", vec![list.clone(), Expr::Integer(n)]));
  }

  let mut sorted = filtered;
  crate::functions::list_helpers_ast::stable_sort_by(&mut sorted, |a, b| {
    super::sorting::canonical_cmp(b, a)
  });
  sorted.truncate(n as usize);
  Ok(Expr::List(sorted.into()))
}

/// AST-based TakeSmallest with explicit ExcludedForms option.
pub fn take_smallest_excluded_ast(
  list: &Expr,
  n: i128,
  excluded_forms: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Expr::List(items) = list else {
    return Ok(call("TakeSmallest", vec![list.clone(), Expr::Integer(n)]));
  };

  let filtered: Vec<Expr> = items
    .iter()
    .filter(|it| {
      !excluded_forms.iter().any(|p| {
        crate::evaluator::pattern_matching::match_pattern(it, p).is_some()
      })
    })
    .cloned()
    .collect();

  if n as usize > filtered.len() {
    return Ok(call("TakeSmallest", vec![list.clone(), Expr::Integer(n)]));
  }

  let mut sorted = filtered;
  crate::functions::list_helpers_ast::stable_sort_by(
    &mut sorted,
    super::sorting::canonical_cmp,
  );
  sorted.truncate(n as usize);
  Ok(Expr::List(sorted.into()))
}

/// AST-based TakeSmallest: take n smallest elements.
///
/// Non-numeric elements (like `Missing[...]`) are silently dropped,
/// matching Wolfram's default ExcludedForms -> {_Missing} behavior.
pub fn take_smallest_ast(
  list: &Expr,
  n: i128,
) -> Result<Expr, InterpreterError> {
  if let Expr::Association(pairs) = list
    && let Some(result) = take_extreme_assoc(pairs, n, false)
  {
    return result;
  }
  let Expr::List(items) = list else {
    return Ok(call("TakeSmallest", vec![list.clone(), Expr::Integer(n)]));
  };

  // Extract numeric values, skipping non-numeric entries.
  let mut keyed: Vec<(f64, Expr)> = Vec::new();
  for item in items {
    if let Some(v) = take_expr_to_f64(item) {
      keyed.push((v, item.clone()));
    }
  }

  if n as usize > keyed.len() {
    return Ok(call("TakeSmallest", vec![list.clone(), Expr::Integer(n)]));
  }

  keyed
    .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

  let result: Vec<Expr> =
    keyed.into_iter().take(n as usize).map(|(_, e)| e).collect();

  Ok(Expr::List(result.into()))
}

/// AST-based MinMax: return {min, max} of a list.
///
/// Supports the optional second argument that expands the returned
/// interval:
///   MinMax[list, d]             → {min - d,    max + d}
///   MinMax[list, {dMin, dMax}]  → {min - dMin, max + dMax}
///   MinMax[list, Scaled[d]]     → {min - d*r,  max + d*r}  with r = max - min
pub fn min_max_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated("MinMax", args));
  }
  // MinMax of an Interval is {Min[iv], Max[iv]}; reuse the list path so the
  // optional expansion second argument still applies.
  if let Expr::FunctionCall { name, .. } = &args[0]
    && name == "Interval"
  {
    let bound = |head: &str| {
      crate::evaluator::evaluate_function_call_ast(head, &[args[0].clone()])
    };
    // Only reduce when the bounds resolve to concrete numbers; symbolic
    // intervals stay unevaluated.
    if let (Ok(mn), Ok(mx)) = (bound("Min"), bound("Max"))
      && take_expr_to_f64(&mn).is_some()
      && take_expr_to_f64(&mx).is_some()
    {
      let mut new_args = args.to_vec();
      new_args[0] = Expr::List(vec![mn, mx].into());
      return min_max_ast(&new_args);
    }
    return Ok(unevaluated("MinMax", args));
  }
  let list = &args[0];
  let Expr::List(items) = list else {
    return Ok(unevaluated("MinMax", args));
  };

  if items.is_empty() {
    return Ok(Expr::List(
      vec![id_expr("Infinity"), neg1(id_expr("Infinity"))].into(),
    ));
  }

  // Evaluate Min and Max through the normal evaluator so the result keeps
  // exact integer / rational arithmetic.
  let min_expr =
    crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "Min".to_string(),
      args: items.clone(),
    })?;
  let max_expr =
    crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "Max".to_string(),
      args: items.clone(),
    })?;

  // If no expansion argument was provided, return {min, max} directly.
  let Some(expansion) = args.get(1) else {
    return Ok(Expr::List(vec![min_expr, max_expr].into()));
  };

  // Extract (dMin, dMax) from the expansion argument.
  let (d_min, d_max): (Expr, Expr) = match expansion {
    Expr::List(pair) if pair.len() == 2 => (pair[0].clone(), pair[1].clone()),
    Expr::FunctionCall { name, args: a }
      if name == "Scaled" && a.len() == 1 =>
    {
      // Scale the expansion by the data range r = max - min.
      let range = plus(vec![max_expr.clone(), neg(min_expr.clone())]);
      let scaled = times(vec![a[0].clone(), range]);
      let scaled = crate::evaluator::evaluate_expr_to_expr(&scaled)?;
      (scaled.clone(), scaled)
    }
    d => (d.clone(), d.clone()),
  };

  let new_min =
    crate::evaluator::evaluate_expr_to_expr(&plus(vec![min_expr, neg(d_min)]))?;
  let new_max =
    crate::evaluator::evaluate_expr_to_expr(&plus(vec![max_expr, d_max]))?;

  Ok(Expr::List(vec![new_min, new_max].into()))
}

/// Gather[list] - gathers elements into sublists of identical elements
/// Emit `<F>::list: List expected at position 1 in <call>.` and build
/// the unevaluated call (Gather/GatherBy/Tally require a List subject).
fn list_expected_message(fname: &str, args: Vec<Expr>) -> Expr {
  let call = call(fname, args);
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{fname}::list: List expected at position 1 in "),
    &call,
    ".",
  ));
  call
}

pub fn gather_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  let Expr::List(items) = list else {
    return Ok(list_expected_message("Gather", vec![list.clone()]));
  };
  let mut groups: Vec<Vec<Expr>> = Vec::new();
  for item in items {
    let found = groups
      .iter_mut()
      .find(|g| expr_to_string(&g[0]) == expr_to_string(item));
    if let Some(group) = found {
      group.push(item.clone());
    } else {
      groups.push(vec![item.clone()]);
    }
  }
  Ok(Expr::List(
    groups.into_iter().map(|v| Expr::List(v.into())).collect(),
  ))
}

/// Gather[list, test] - gather into sublists using a custom equivalence test.
/// Each element joins the first existing group whose first (representative)
/// element satisfies `test[rep, elem]`, otherwise it starts a new group.
pub fn gather_with_test_ast(
  list: &Expr,
  test: &Expr,
) -> Result<Expr, InterpreterError> {
  let Expr::List(items) = list else {
    return Ok(list_expected_message(
      "Gather",
      vec![list.clone(), test.clone()],
    ));
  };
  let mut groups: Vec<Vec<Expr>> = Vec::new();
  'outer: for item in items {
    for group in &mut groups {
      let result =
        super::utilities::apply_func_to_two_args(test, &group[0], item)?;
      if matches!(result, Expr::Identifier(ref s) if s == "True") {
        group.push(item.clone());
        continue 'outer;
      }
    }
    groups.push(vec![item.clone()]);
  }
  Ok(Expr::List(
    groups.into_iter().map(|v| Expr::List(v.into())).collect(),
  ))
}

/// GatherBy[list, f] - gathers elements into sublists by applying f.
/// GatherBy[list, {f1, f2, ...}] - nested gather: first by `f1`, then each
/// resulting group is recursively gathered by `f2`, and so on.
pub fn gather_by_ast(
  func: &Expr,
  list: &Expr,
) -> Result<Expr, InterpreterError> {
  // Handle the nested list-of-functions form.
  if let Expr::List(funcs) = func {
    let items = match list {
      Expr::List(items) => items.clone(),
      _ => {
        return Ok(list_expected_message(
          "GatherBy",
          vec![list.clone(), func.clone()],
        ));
      }
    };
    return gather_by_nested(&items, funcs);
  }
  let Expr::List(items) = list else {
    return Ok(list_expected_message(
      "GatherBy",
      vec![list.clone(), func.clone()],
    ));
  };
  let mut groups: Vec<(String, Vec<Expr>)> = Vec::new();
  for item in items {
    let key = apply_func_ast(func, item)?;
    let key_str = expr_to_string(&key);
    let found = groups.iter_mut().find(|(k, _)| *k == key_str);
    if let Some((_, group)) = found {
      group.push(item.clone());
    } else {
      groups.push((key_str, vec![item.clone()]));
    }
  }
  Ok(Expr::List(
    groups
      .into_iter()
      .map(|(_, v)| Expr::List(v.into()))
      .collect(),
  ))
}

fn gather_by_nested(
  items: &[Expr],
  funcs: &[Expr],
) -> Result<Expr, InterpreterError> {
  if funcs.is_empty() {
    // No further grouping: return the items as a flat list unchanged.
    return Ok(Expr::List(items.to_vec().into()));
  }
  let func = &funcs[0];
  let rest = &funcs[1..];
  let mut groups: Vec<(String, Vec<Expr>)> = Vec::new();
  for item in items {
    let key = apply_func_ast(func, item)?;
    let key_str = expr_to_string(&key);
    let found = groups.iter_mut().find(|(k, _)| *k == key_str);
    if let Some((_, group)) = found {
      group.push(item.clone());
    } else {
      groups.push((key_str, vec![item.clone()]));
    }
  }
  let mut result: Vec<Expr> = Vec::with_capacity(groups.len());
  for (_, group) in groups {
    if rest.is_empty() {
      result.push(Expr::List(group.into()));
    } else {
      result.push(gather_by_nested(&group, rest)?);
    }
  }
  Ok(Expr::List(result.into()))
}

/// Split works on any nonatomic expression, keeping its head on the
/// result and every group; atoms emit `Split::normal` (with the given
/// extra display arguments) and return None.
fn split_subject<'a>(
  list: &'a Expr,
  display_args: &[Expr],
) -> Option<(&'a [Expr], Option<&'a str>)> {
  match list {
    Expr::List(items) => Some((items.as_slice(), None)),
    Expr::FunctionCall { name, args } => {
      Some((args.as_slice(), Some(name.as_str())))
    }
    _ => {
      let mut call_args = vec![list.clone()];
      call_args.extend(display_args.iter().cloned());
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Split::normal: Nonatomic expression expected at position 1 in ",
        &call("Split", call_args),
        ".",
      ));
      None
    }
  }
}

fn wrap_groups(groups: Vec<Vec<Expr>>, head: Option<&str>) -> Expr {
  let wrap = |v: Vec<Expr>| -> Expr {
    match head {
      Some(h) => call(h, v),
      None => Expr::List(v.into()),
    }
  };
  wrap(groups.into_iter().map(wrap).collect())
}

/// Split[list] - splits into sublists of identical consecutive elements
pub fn split_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  let Some((items, head)) = split_subject(list, &[]) else {
    return Ok(call1("Split", list.clone()));
  };
  if items.is_empty() {
    return Ok(wrap_groups(Vec::new(), head));
  }
  let mut groups: Vec<Vec<Expr>> = vec![vec![items[0].clone()]];
  for item in items.iter().skip(1) {
    let last_group = groups.last().unwrap();
    if expr_to_string(&last_group[0]) == expr_to_string(item) {
      groups.last_mut().unwrap().push(item.clone());
    } else {
      groups.push(vec![item.clone()]);
    }
  }
  Ok(wrap_groups(groups, head))
}

/// Split[list, test] - splits list where consecutive elements satisfy test function
pub fn split_with_test_ast(
  list: &Expr,
  test: &Expr,
) -> Result<Expr, InterpreterError> {
  let Some((items, head)) = split_subject(list, std::slice::from_ref(test))
  else {
    return Ok(call("Split", vec![list.clone(), test.clone()]));
  };
  if items.is_empty() {
    return Ok(wrap_groups(Vec::new(), head));
  }
  let mut groups: Vec<Vec<Expr>> = vec![vec![items[0].clone()]];
  for item in items.iter().skip(1) {
    let last_item = groups.last().unwrap().last().unwrap();
    let test_result = apply_func_to_two_args(test, last_item, item)?;
    let passes = matches!(
      &test_result,
      Expr::Identifier(name) if name == "True"
    );
    if passes {
      groups.last_mut().unwrap().push(item.clone());
    } else {
      groups.push(vec![item.clone()]);
    }
  }
  Ok(wrap_groups(groups, head))
}

/// SplitBy[list, f] - splits into sublists of consecutive elements with same f value
/// SplitBy[list, {f1, f2, ...}] - nested split: first by f1, then by f2 within
/// each resulting group, and so on. Equivalent to
/// `Map[SplitBy[#, f2] &, SplitBy[list, f1]]` with a final `Fold`.
pub fn split_by_ast(
  func: &Expr,
  list: &Expr,
) -> Result<Expr, InterpreterError> {
  // If `func` is a list of functions, apply them hierarchically.
  if let Expr::List(funcs) = func {
    // The base case `SplitBy[list, {}]` is a no-op wrap — Mathematica
    // returns the list unchanged at that level.
    if funcs.is_empty() {
      return Ok(list.clone());
    }
    // Apply the first function to get a top-level partition, then recurse
    // on each group with the rest of the functions.
    let first = &funcs[0];
    let rest_funcs = Expr::List(funcs[1..].to_vec().into());
    let grouped = split_by_ast(first, list)?;
    let groups: Vec<Expr> = match &grouped {
      Expr::List(items) => items.to_vec(),
      _ => return Ok(grouped),
    };
    let mut result = Vec::with_capacity(groups.len());
    for g in groups {
      if funcs.len() == 1 {
        result.push(g);
      } else {
        result.push(split_by_ast(&rest_funcs, &g)?);
      }
    }
    return Ok(Expr::List(result.into()));
  }

  let Expr::List(items) = list else {
    // SplitBy delegates to Split, so wolframscript's message shows
    // the desugared test: Split[x, g[#1] === g[#2] & ].
    let code = format!(
      "Hold[Split[{list}, ({func})[#1] === ({func})[#2] &]]",
      list = expr_to_string(list),
      func = expr_to_string(func),
    );
    let shown = crate::syntax::string_to_expr(&code)
      .ok()
      .and_then(|held| match &held {
        Expr::FunctionCall { args, .. } => args.first().cloned(),
        _ => None,
      })
      .unwrap_or_else(|| call("SplitBy", vec![list.clone(), func.clone()]));
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Split::normal: Nonatomic expression expected at position 1 in ",
      &shown,
      ".",
    ));
    return Ok(call("SplitBy", vec![list.clone(), func.clone()]));
  };
  if items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  let mut prev_key = apply_func_ast(func, &items[0])?;
  let mut groups: Vec<Vec<Expr>> = vec![vec![items[0].clone()]];
  for item in items.iter().skip(1) {
    let key = apply_func_ast(func, item)?;
    if expr_to_string(&key) == expr_to_string(&prev_key) {
      groups.last_mut().unwrap().push(item.clone());
    } else {
      groups.push(vec![item.clone()]);
      prev_key = key;
    }
  }
  Ok(Expr::List(
    groups.into_iter().map(|v| Expr::List(v.into())).collect(),
  ))
}

/// Convert a bin-edge expression to `f64`, accepting `Infinity` / `-Infinity`
/// in whichever representation the evaluator preserves them.
fn edge_to_f64(e: &Expr) -> Option<f64> {
  if let Some(v) = numeric_expr_to_f64(e) {
    return Some(v);
  }
  // An exact numeric edge (`-(Sqrt[2] InverseErfc[1/10])` from an
  // InverseCDF) is its numeric value.
  if let Some(v) = crate::functions::math_ast::try_eval_to_f64(e) {
    return Some(v);
  }
  // Bare Infinity symbol → +∞.
  if matches!(e, Expr::Identifier(s) if s == "Infinity") {
    return Some(f64::INFINITY);
  }
  // DirectedInfinity[1] → +∞, DirectedInfinity[-1] → -∞.
  if let Expr::FunctionCall { name, args } = e
    && name == "DirectedInfinity"
    && args.len() == 1
  {
    return match &args[0] {
      Expr::Integer(1) => Some(f64::INFINITY),
      Expr::Integer(-1) => Some(f64::NEG_INFINITY),
      _ => None,
    };
  }
  // Times[-1, +∞] → -∞.
  if let Expr::FunctionCall { name, args } = e
    && name == "Times"
    && args.len() == 2
    && matches!(&args[0], Expr::Integer(-1))
  {
    let inner = edge_to_f64(&args[1])?;
    return Some(-inner);
  }
  // -Infinity is stored as UnaryOp[Minus, Infinity] inside an unevaluated
  // List (the evaluator leaves it as-is to preserve the surface syntax).
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = e
  {
    let inner = edge_to_f64(operand)?;
    return Some(-inner);
  }
  None
}

/// `head::step` for a bin width that is not positive (the call then stays
/// unevaluated).
fn bin_step_message(head: &str, dx: f64) {
  let shown = if dx.fract() == 0.0 && dx.abs() < 1e15 {
    format!("{}", dx as i64)
  } else {
    crate::syntax::format_expr(&Expr::Real(dx), crate::syntax::ExprForm::Output)
  };
  crate::emit_message(&format!(
    "{head}::step: The bin step size {shown} is expected to be positive."
  ));
}

/// The bins of one coordinate.
enum DimBins {
  /// The `n` bins `[lo + i dx, lo + (i + 1) dx)`.
  Uniform { lo: f64, dx: f64, n: usize },
  /// The bins `[e_i, e_(i+1))` between consecutive edges.
  Edges(Vec<f64>),
}

impl DimBins {
  fn len(&self) -> usize {
    match self {
      DimBins::Uniform { n, .. } => *n,
      DimBins::Edges(e) => e.len() - 1,
    }
  }

  /// The bin holding `v`, if any.
  fn index(&self, v: f64) -> Option<usize> {
    match self {
      DimBins::Uniform { lo, dx, n } => {
        let idx = ((v - lo) / dx).floor();
        (v >= *lo && idx >= 0.0 && (idx as usize) < *n).then_some(idx as usize)
      }
      DimBins::Edges(e) => {
        (0..e.len() - 1).find(|&i| e[i] <= v && v < e[i + 1])
      }
    }
  }
}

/// The bins of one coordinate whose values are `values`: no spec or a bare
/// width `dx` gives `dx`-wide bins aligned to multiples of `dx` covering the
/// values; `{min, max}` unit-width and `{min, max, dx}` `dx`-wide bins from
/// `min` (only whole bins inside `[min, max]`); `{{e1, …, en}}` the bins
/// `[e_i, e_(i+1))`. `None` for any other spec (or a non-positive width,
/// after `head::step`).
fn dimension_bins(
  head: &str,
  values: &[f64],
  spec: Option<&Expr>,
) -> Option<DimBins> {
  let covering = |dx: f64| -> (f64, f64, f64) {
    let data_min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let data_max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lo = (data_min / dx).floor() * dx;
    if (data_min - lo).abs() < 1e-12 {
      lo -= dx;
    }
    let mut hi = (data_max / dx).ceil() * dx;
    if (data_max - hi).abs() < 1e-12 {
      hi += dx;
    }
    (lo, hi, dx)
  };
  let (min_val, max_val, dx) = match spec {
    None => covering(1.0),
    Some(dx)
      if !matches!(dx, Expr::List(_))
        && let Some(dx) = crate::functions::math_ast::try_eval_to_f64(dx) =>
    {
      // A zero width divides the data range by zero before it is refused.
      if dx == 0.0 {
        crate::emit_message(
          "Infinity::indet: Indeterminate expression 0 ComplexInfinity encountered.",
        );
      }
      covering(dx)
    }
    Some(Expr::List(outer))
      if outer.len() == 1
        && matches!(&outer[0], Expr::List(edges) if edges.len() >= 2
          || edges.iter().any(|e| edge_to_f64(e).is_none())) =>
    {
      let Expr::List(edges) = &outer[0] else {
        unreachable!()
      };
      let values: Option<Vec<f64>> = edges.iter().map(edge_to_f64).collect();
      if values.is_none() {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{head}::cvals: The bin specification "),
          &Expr::List(outer.clone()),
          " is not a list containing real values, Infinity and -Infinity.",
        ));
      }
      return values.map(DimBins::Edges);
    }
    Some(Expr::List(spec))
      if (spec.len() == 2 || spec.len() == 3)
        && spec.iter().all(|e| numeric_expr_to_f64(e).is_some()) =>
    {
      let min_v = numeric_expr_to_f64(&spec[0])?;
      let max_v = numeric_expr_to_f64(&spec[1])?;
      let dx = match spec.get(2) {
        Some(dx) => numeric_expr_to_f64(dx)?,
        None => 1.0,
      };
      (min_v, max_v, dx)
    }
    // Anything else is no bin specification: `head::bins`.
    Some(other) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{head}::bins: The bin specification "),
        other,
        " is invalid for the given data.",
      ));
      return None;
    }
  };
  if dx <= 0.0 {
    bin_step_message(head, dx);
    return None;
  }
  // Only whole bins that fit within [min, max] are produced — a trailing
  // partial range (e.g. {0, 10, 3} leaves [9, 10]) is dropped.
  let n = ((max_val - min_val) / dx + 1e-9).floor().max(0.0);
  // More bins than a machine integer counts leaves the call unevaluated
  // (`BinCounts[{1, 10^20}]`); fewer that cannot fit in memory fail like
  // any other allocation.
  // (A NaN count is too many as well.)
  if n.partial_cmp(&(i64::MAX as f64)) != Some(std::cmp::Ordering::Less) {
    return None;
  }
  crate::evaluator::reserve_memory(
    (n * std::mem::size_of::<Vec<Expr>>() as f64) as u128,
  )
  .ok()?;
  let n = n as usize;
  Some(DimBins::Uniform { lo: min_val, dx, n })
}

/// The points of `{{x1, y1, …}, …}` binned in every coordinate by the specs
/// `args[1..]` (each one of [`dimension_bins`]): the number of bins per
/// coordinate and the bins, flat in row-major order (first coordinate
/// outermost). Points outside any coordinate's bins are dropped.
fn bin_points_nd(
  head: &str,
  args: &[Expr],
) -> Option<(Vec<usize>, Vec<Vec<Expr>>)> {
  let Expr::List(data) = &args[0] else {
    return None;
  };
  let specs = &args[1..];
  let mut points: Vec<(Vec<f64>, &Expr)> = Vec::with_capacity(data.len());
  for e in data {
    let Expr::List(coords) = e else {
      return None;
    };
    if coords.len() != specs.len() {
      return None;
    }
    points.push((
      coords
        .iter()
        .map(numeric_expr_to_f64)
        .collect::<Option<_>>()?,
      e,
    ));
  }
  let mut bins_per_dim = Vec::with_capacity(specs.len());
  for (d, spec) in specs.iter().enumerate() {
    let column: Vec<f64> = points.iter().map(|(v, _)| v[d]).collect();
    bins_per_dim.push(dimension_bins(head, &column, Some(spec))?);
  }
  let dims: Vec<usize> = bins_per_dim.iter().map(DimBins::len).collect();
  let total = dims
    .iter()
    .try_fold(1usize, |acc, &n| acc.checked_mul(n))
    .filter(|&t| t <= 100_000_000)?;
  let mut bins: Vec<Vec<Expr>> = vec![Vec::new(); total];
  'points: for (v, e) in &points {
    let mut flat = 0usize;
    for (x, b) in v.iter().zip(&bins_per_dim) {
      let Some(i) = b.index(*x) else {
        continue 'points;
      };
      flat = flat * b.len() + i;
    }
    bins[flat].push((*e).clone());
  }
  Some((dims, bins))
}

/// Nest row-major `items` one level per entry of `dims`.
fn nest_bins(items: &mut impl Iterator<Item = Expr>, dims: &[usize]) -> Expr {
  match dims.split_first() {
    None => items
      .next()
      .unwrap_or(Expr::List(crate::ExprList::default())),
    Some((&n, rest)) => Expr::List(
      (0..n)
        .map(|_| nest_bins(items, rest))
        .collect::<Vec<_>>()
        .into(),
    ),
  }
}

/// BinCounts[data, spec] — the number of data points in each bin of
/// [`bin_lists_1d`]; more than one spec counts in several dimensions.
pub fn bin_counts_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() > 2 {
    return Ok(match bin_points_nd("BinCounts", args) {
      Some((dims, bins)) => nest_bins(
        &mut bins.into_iter().map(|b| Expr::Integer(b.len() as i128)),
        &dims,
      ),
      None => unevaluated("BinCounts", args),
    });
  }
  let Expr::List(data) = &args[0] else {
    vectmat_message("BinCounts");
    return Ok(unevaluated("BinCounts", args));
  };
  Ok(match bin_lists_1d("BinCounts", data, args.get(1)) {
    Some(bins) => Expr::List(
      bins
        .into_iter()
        .map(|b| Expr::Integer(b.len() as i128))
        .collect(),
    ),
    None => unevaluated("BinCounts", args),
  })
}

/// BinLists[data, spec] — the data points of each bin of [`bin_lists_1d`].
pub fn bin_lists_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() >= 3 {
    return Ok(match bin_points_nd("BinLists", args) {
      Some((dims, bins)) => {
        nest_bins(&mut bins.into_iter().map(|b| Expr::List(b.into())), &dims)
      }
      None => unevaluated("BinLists", args),
    });
  }
  let Expr::List(data) = &args[0] else {
    vectmat_message("BinLists");
    return Ok(unevaluated("BinLists", args));
  };
  Ok(match bin_lists_1d("BinLists", data, args.get(1)) {
    Some(bins) => {
      Expr::List(bins.into_iter().map(|b| Expr::List(b.into())).collect())
    }
    None => unevaluated("BinLists", args),
  })
}

fn vectmat_message(head: &str) {
  crate::emit_message(&format!(
    "{head}::vectmat: The first argument is expected to be a unit-compatible vector or a matrix with unit-compatible columns."
  ));
}

/// Sort the numeric elements of `data` into the bins of `spec` (see
/// [`dimension_bins`]). Values outside every bin are dropped. `None` for an
/// unsupported spec or data without a number (after reporting either).
fn bin_lists_1d(
  head: &str,
  data: &[Expr],
  spec: Option<&Expr>,
) -> Option<Vec<Vec<Expr>>> {
  let values: Vec<(f64, &Expr)> = data
    .iter()
    .filter_map(|e| numeric_expr_to_f64(e).map(|v| (v, e)))
    .collect();
  if values.is_empty() {
    vectmat_message(head);
    return None;
  }
  let column: Vec<f64> = values.iter().map(|(v, _)| *v).collect();
  let dim = dimension_bins(head, &column, spec)?;
  let mut bins: Vec<Vec<Expr>> = vec![Vec::new(); dim.len()];
  for &(v, expr) in &values {
    if let Some(i) = dim.index(v) {
      bins[i].push(expr.clone());
    }
  }
  Some(bins)
}

/// Round a positive value to the nearest "nice" number (1, 2, 5, 10, 20, 50, …)
/// using log-scale distance to decide which is closest.
fn nice_number(x: f64) -> f64 {
  if x <= 0.0 {
    return 1.0;
  }
  let exp = x.log10().floor() as i32;
  let base = 10f64.powi(exp);
  let candidates = [1.0 * base, 2.0 * base, 5.0 * base, 10.0 * base];
  let log_x = x.ln();
  candidates
    .iter()
    .copied()
    .min_by(|a, b| {
      (a.ln() - log_x)
        .abs()
        .partial_cmp(&(b.ln() - log_x).abs())
        .unwrap()
    })
    .unwrap()
}

/// Compute the interquartile range (Q3 - Q1) of a sorted slice.
fn interquartile_range(sorted: &[f64]) -> f64 {
  let n = sorted.len();
  if n < 2 {
    return 0.0;
  }
  let q1 = wolfram_quantile(sorted, 0.25);
  let q3 = wolfram_quantile(sorted, 0.75);
  q3 - q1
}

/// Wolfram's default Quantile: h = n*p, j = floor(h), g = h - j.
/// If g > 0: x_{j+1}, else x_j (1-based indexing).
fn wolfram_quantile(sorted: &[f64], p: f64) -> f64 {
  let n = sorted.len();
  if n == 0 {
    return 0.0;
  }
  let h = n as f64 * p;
  let j = h.floor() as usize;
  let g = h - j as f64;
  if g > 1e-12 {
    // x_{j+1}, 0-based: sorted[j]
    sorted[j.min(n - 1)]
  } else {
    // x_j, 0-based: sorted[j-1], but j could be 0
    if j == 0 {
      sorted[0]
    } else {
      sorted[(j - 1).min(n - 1)]
    }
  }
}

/// True when every value is an integer multiple of `dx` (within tolerance).
/// In that case wolframscript centers the histogram bins on the values (edges
/// offset by dx/2) so no value lands on a bin boundary.
fn all_multiples_of(values: &[f64], dx: f64) -> bool {
  dx > 0.0
    && values.iter().all(|&v| {
      let r = v / dx;
      (r - r.round()).abs() < 1e-9 * (1.0 + r.abs())
    })
}

/// Round the Freedman-Diaconis bin-width estimate to a "nice" number
/// (1, 2, 5, 10, …) the way wolframscript does: of the two nice candidates
/// bracketing the estimate, one the data is commensurate with (every value
/// an integer multiple — those bins get centered on the values) wins even
/// when the other is log-nearer; otherwise the log-nearest is chosen.
/// Verified against wolframscript: integer data with estimate 1.82 gets
/// dx = 1 (commensurate) over the nearer 2, while even-valued data with
/// estimate 9.28 gets the plain nearest 10 (2 is not a bracketing
/// candidate, and neither 5 nor 10 is commensurate).
fn wl_nice_bin_width(est: f64, values: &[f64]) -> f64 {
  if est <= 0.0 {
    return 1.0;
  }
  let base = 10f64.powi(est.log10().floor() as i32);
  let candidates = [base, 2.0 * base, 5.0 * base, 10.0 * base];
  let hi_idx = candidates.iter().position(|&c| c >= est).unwrap_or(3);
  let (lo, hi) = (candidates[hi_idx.saturating_sub(1)], candidates[hi_idx]);
  let lo_comm = all_multiples_of(values, lo);
  let hi_comm = all_multiples_of(values, hi);
  if lo_comm != hi_comm {
    return if lo_comm { lo } else { hi };
  }
  if (est / lo).ln().abs() <= (hi / est).ln().abs() {
    lo
  } else {
    hi
  }
}

/// Wolfram-compatible 1-D histogram bin placement, shared by HistogramList
/// and BubbleHistogram. Returns `(min_edge, max_edge, dx, centered)` for
/// auto-binning (`width == None`, Freedman-Diaconis estimate rounded via
/// `wl_nice_bin_width`) or an explicit bin width. `centered` is set when the
/// data is commensurate with `dx` and the bins are centered on the values;
/// wolframscript then reports the edges as reals even when integer-valued.
/// `values` must be non-empty.
pub(crate) fn wl_bin_spec(
  values: &[f64],
  width: Option<f64>,
) -> (f64, f64, f64, bool) {
  let (data_min, data_max, dx) = if let Some(dx) = width {
    let mn = values.iter().copied().fold(f64::INFINITY, f64::min);
    let mx = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (mn, mx, dx)
  } else {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let data_min = sorted[0];
    let data_max = sorted[sorted.len() - 1];
    let n = sorted.len() as f64;
    let iqr = interquartile_range(&sorted);
    let dx = if iqr > 0.0 {
      wl_nice_bin_width(2.0 * iqr / n.cbrt(), &sorted)
    } else {
      fallback_bin_width(&sorted)
    };
    (data_min, data_max, dx)
  };
  place_bins(values, data_min, data_max, dx)
}

/// The bin width used when a rule's estimate degenerates (zero spread):
/// Sturges' rule over the range, or a nice width around the common value
/// of all-identical data. `sorted` must be non-empty and sorted.
fn fallback_bin_width(sorted: &[f64]) -> f64 {
  let data_min = sorted[0];
  let data_max = sorted[sorted.len() - 1];
  if data_max > data_min {
    let sturges_bins = ((sorted.len() as f64).log2() + 1.0).ceil().max(1.0);
    wl_nice_bin_width((data_max - data_min) / sturges_bins, sorted)
  } else {
    let v = data_min.abs();
    if v == 0.0 { 1.0 } else { nice_number(v) }
  }
}

/// Place bins of width `dx` over `[data_min, data_max]`: centered on the
/// values when the data is commensurate with `dx`, else aligned to the
/// multiples of `dx`. Returns `(min_edge, max_edge, dx, centered)`.
fn place_bins(
  values: &[f64],
  data_min: f64,
  data_max: f64,
  dx: f64,
) -> (f64, f64, f64, bool) {
  if data_max > data_min && all_multiples_of(values, dx) {
    // Center bins on the values: edges at value ± dx/2.
    (data_min - dx / 2.0, data_max + dx / 2.0, dx, true)
  } else {
    let lo = (data_min / dx).floor() * dx;
    let mut hi = (data_max / dx).ceil() * dx;
    // Ensure data_max is strictly inside the last bin
    if (data_max - hi).abs() < 1e-12 * dx.max(1.0) {
      hi += dx;
    }
    (lo, hi, dx, false)
  }
}

/// True for the names of the bin-width rules a Histogram `bspec` string can
/// select.
/// How a histogram takes a bin specification `bspec`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BinCheck {
  /// A specification it bins by.
  Valid,
  /// Reported (`hbins`) and replaced by automatic binning: a count that is
  /// no integer, an unknown rule name, a symbol.
  Automatic,
  /// Reported (`hbins`), leaving the call unevaluated: a count below 1, a
  /// width that is not positive, a malformed list.
  Rejected,
}

/// Classify the bin specification `spec` of `head` (`Histogram`,
/// `HistogramList`, …) as wolframscript does, reporting `hbins` for one it
/// cannot use.
pub(crate) fn check_bin_spec(head: &str, spec: &Expr) -> BinCheck {
  let check = classify_bin_spec(spec);
  if check != BinCheck::Valid {
    report_bin_spec(head, spec);
  }
  check
}

/// `check_bin_spec` for a bivariate histogram given one bare `spec` for
/// both axes: one it falls back from is quoted per axis (`{x, x}`).
pub(crate) fn check_bin_spec_2d(head: &str, spec: &Expr) -> BinCheck {
  let check = classify_bin_spec(spec);
  match check {
    BinCheck::Valid => {}
    BinCheck::Automatic => report_bin_spec(
      head,
      &Expr::List(vec![spec.clone(), spec.clone()].into()),
    ),
    BinCheck::Rejected => report_bin_spec(head, spec),
  }
  check
}

fn report_bin_spec(head: &str, shown: &Expr) {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{head}::hbins: The bin specification "),
    shown,
    " cannot be used to determine either how many or which bins to use.",
  ));
}

pub(crate) fn classify_bin_spec(spec: &Expr) -> BinCheck {
  let number = |e: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(e)
      .filter(|_| crate::functions::predicate_ast::is_numeric_q(e))
  };
  match spec {
    Expr::Integer(n) if *n >= 1 => BinCheck::Valid,
    Expr::BigInteger(n) if n.sign() == num_bigint::Sign::Plus => {
      BinCheck::Valid
    }
    Expr::Integer(_) | Expr::BigInteger(_) => BinCheck::Rejected,
    Expr::Identifier(name) if name == "Automatic" => BinCheck::Valid,
    Expr::String(name) if is_binning_method(name) => BinCheck::Valid,
    Expr::List(items) => match items.as_slice() {
      // Explicit bin edges, a bin-delimiter rule ({"Raw", n}, {"Log", n}).
      [Expr::List(_)] | [Expr::String(_), ..] => BinCheck::Valid,
      [width] if number(width).is_some_and(|w| w > 0.0) => BinCheck::Valid,
      [lo, hi, width]
        if matches!(
          (number(lo), number(hi), number(width)),
          (Some(lo), Some(hi), Some(w)) if w > 0.0 && hi > lo
        ) =>
      {
        BinCheck::Valid
      }
      _ => BinCheck::Rejected,
    },
    // A bin-delimiter function.
    Expr::Function { .. } | Expr::NamedFunction { .. } => BinCheck::Valid,
    // A negative count, -Infinity among them.
    other if crate::functions::calculus_ast::is_negative_infinity(other) => {
      BinCheck::Rejected
    }
    other => match number(other) {
      Some(v) if v < 0.0 => BinCheck::Rejected,
      _ => BinCheck::Automatic,
    },
  }
}

pub(crate) fn is_binning_method(name: &str) -> bool {
  matches!(
    name,
    "FreedmanDiaconis" | "Knuth" | "Scott" | "Sturges" | "Wand"
  )
}

/// The sample standard deviation (n - 1 denominator) of `values`.
fn sample_std_dev(values: &[f64]) -> f64 {
  let n = values.len();
  if n < 2 {
    return 0.0;
  }
  let mean = values.iter().sum::<f64>() / n as f64;
  let ss: f64 = values.iter().map(|v| (v - mean) * (v - mean)).sum();
  (ss / (n - 1) as f64).sqrt()
}

/// Wand's kernel estimate of the density functional `psi_r` (r = 2 or 4)
/// with a Gaussian kernel of bandwidth `g`:
/// `psi_r = 1/(n^2 g^(r+1)) Sum_i Sum_j phi^(r)((x_i - x_j)/g)`.
/// Large samples are binned onto a fine linear grid first, which keeps the
/// double sum cheap without changing the estimate noticeably.
fn wand_psi(sorted: &[f64], r: u32, g: f64) -> f64 {
  let phi = |z: f64| (-z * z / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
  let deriv = |z: f64| match r {
    2 => (z * z - 1.0) * phi(z),
    _ => (z.powi(4) - 6.0 * z * z + 3.0) * phi(z),
  };
  let n = sorted.len() as f64;
  const GRID: usize = 401;
  let (points, weights): (Vec<f64>, Vec<f64>) = if sorted.len() <= GRID {
    (sorted.to_vec(), vec![1.0; sorted.len()])
  } else {
    // Linear binning onto an equally spaced grid over the data range.
    let lo = sorted[0];
    let hi = sorted[sorted.len() - 1];
    let delta = (hi - lo) / (GRID - 1) as f64;
    let mut w = vec![0.0; GRID];
    for &x in sorted {
      let pos = (x - lo) / delta;
      let i = (pos.floor() as usize).min(GRID - 2);
      let frac = pos - i as f64;
      w[i] += 1.0 - frac;
      w[i + 1] += frac;
    }
    ((0..GRID).map(|i| lo + i as f64 * delta).collect(), w)
  };
  let mut sum = 0.0;
  for (i, (&xi, &wi)) in points.iter().zip(&weights).enumerate() {
    if wi == 0.0 {
      continue;
    }
    // Diagonal term once, symmetric off-diagonal pairs twice.
    sum += wi * wi * deriv(0.0);
    for (&xj, &wj) in points[i + 1..].iter().zip(&weights[i + 1..]) {
      sum += 2.0 * wi * wj * deriv((xi - xj) / g);
    }
  }
  sum / (n * n * g.powi(r as i32 + 1))
}

/// Knuth's Bayesian rule: the number of equal-width bins over the data
/// range that maximizes the log posterior
/// `n Log[M] + LogGamma[M/2] - M LogGamma[1/2] - LogGamma[n + M/2]
///  + Sum_k LogGamma[n_k + 1/2]`.
fn knuth_bin_count(sorted: &[f64]) -> usize {
  use crate::functions::math_ast::numeric_utils::ln_gamma;
  let n = sorted.len();
  let lo = sorted[0];
  let hi = sorted[n - 1];
  let max_bins = n.clamp(1, 1000);
  let mut best = (1usize, f64::NEG_INFINITY);
  for m in 1..=max_bins {
    let mf = m as f64;
    let mut counts = vec![0usize; m];
    for &x in sorted {
      let k = (((x - lo) / (hi - lo)) * mf).floor() as usize;
      counts[k.min(m - 1)] += 1;
    }
    let posterior = n as f64 * mf.ln() + ln_gamma(mf / 2.0)
      - mf * ln_gamma(0.5)
      - ln_gamma(n as f64 + mf / 2.0)
      + counts
        .iter()
        .map(|&c| ln_gamma(c as f64 + 0.5))
        .sum::<f64>();
    if posterior > best.1 {
      best = (m, posterior);
    }
  }
  best.0
}

/// The raw (not yet rounded) bin width a named binning rule estimates for
/// `sorted` (non-empty, sorted). `None` for an unknown rule name.
fn binning_method_width(sorted: &[f64], method: &str) -> Option<f64> {
  let n = sorted.len() as f64;
  let range = sorted[sorted.len() - 1] - sorted[0];
  Some(match method {
    "FreedmanDiaconis" => 2.0 * interquartile_range(sorted) / n.cbrt(),
    "Scott" => 3.49 * sample_std_dev(sorted) / n.cbrt(),
    "Sturges" => range / (n.log2().ceil() + 1.0),
    "Knuth" => {
      if range > 0.0 {
        range / knuth_bin_count(sorted) as f64
      } else {
        0.0
      }
    }
    "Wand" => {
      // Wand's two-stage direct plug-in rule: estimate psi_4 with a
      // normal-reference bandwidth, use it for the bandwidth of psi_2, and
      // take h = (6 / (-psi_2 n))^(1/3).
      let sd = sample_std_dev(sorted);
      let iqr_scale = interquartile_range(sorted) / 1.349;
      let scale = if iqr_scale > 0.0 {
        sd.min(iqr_scale)
      } else {
        sd
      };
      if scale <= 0.0 {
        return Some(0.0);
      }
      let g4 = (2.0 / (5.0 * n)).powf(1.0 / 7.0) * 2f64.sqrt() * scale;
      let psi4 = wand_psi(sorted, 4, g4);
      if psi4 <= 0.0 {
        return Some(0.0);
      }
      let g2 = ((2.0 / std::f64::consts::PI).sqrt() / (psi4 * n)).powf(0.2);
      let psi2 = wand_psi(sorted, 2, g2);
      if psi2 >= 0.0 {
        return Some(0.0);
      }
      (6.0 / (-psi2 * n)).cbrt()
    }
    _ => return None,
  })
}

/// Bin placement for a named binning rule (`"Sturges"`, `"Scott"`,
/// `"FreedmanDiaconis"`, `"Wand"`, `"Knuth"`): the rule's width estimate
/// rounded to a nice width exactly as automatic binning rounds its own,
/// then placed like `wl_bin_spec`. `None` for an unknown rule name.
/// `values` must be non-empty.
pub(crate) fn wl_named_bin_spec(
  values: &[f64],
  method: &str,
) -> Option<(f64, f64, f64, bool)> {
  let mut sorted = values.to_vec();
  sorted.sort_by(f64::total_cmp);
  let est = binning_method_width(&sorted, method)?;
  let dx = if est > 0.0 && est.is_finite() {
    wl_nice_bin_width(est, &sorted)
  } else {
    fallback_bin_width(&sorted)
  };
  Some(place_bins(values, sorted[0], sorted[sorted.len() - 1], dx))
}

/// Bin edges for the `HistogramList[data, n]` bin-count spec, both as exact
/// (integer/rational) or Real `Expr`s for display and as `f64`s for counting.
pub(crate) struct NBinEdges {
  pub(crate) exprs: Vec<Expr>,
  pub(crate) f64s: Vec<f64>,
}

/// wolframscript's `Equal` on machine reals: equal when they agree in all
/// but their last seven binary digits (relative tolerance 2^-46).
fn ws_machine_eq(a: f64, b: f64) -> bool {
  a == b || (a - b).abs() <= a.abs().max(b.abs()) * 2f64.powi(-46)
}

/// The f64 value of `mant * 10^e` (correctly rounded while `10^|e|` fits in
/// an i128; the astronomically large/small tail falls back to `powi`).
fn nice_width_f64(mant: i128, e: i32) -> f64 {
  if e >= 0 {
    match 10i128
      .checked_pow(e as u32)
      .and_then(|p| p.checked_mul(mant))
    {
      Some(v) => v as f64,
      None => mant as f64 * 10f64.powi(e),
    }
  } else {
    match 10i128.checked_pow(e.unsigned_abs()) {
      Some(d) => mant as f64 / d as f64,
      None => mant as f64 * 10f64.powi(e),
    }
  }
}

/// wolframscript's `defaultBinwidthSmoother`: snap a width to the linearly
/// nearest of {1, 2, 5, 10}*10^Floor[Log[10, w]] (ties to the smaller),
/// returned as an exact `(mantissa, exponent)` pair with mantissa 1/2/5.
/// `None` when the width is ~0 (all data identical).
fn ws_smooth_width(w: f64) -> Option<(i128, i32)> {
  if w.abs() <= 2.0 * f64::EPSILON {
    return None;
  }
  let e = (w.ln() / 10f64.ln()).floor() as i32;
  let mut best = (1i128, e);
  let mut best_diff = f64::INFINITY;
  for mant in [1i128, 2, 5, 10] {
    let diff = (nice_width_f64(mant, e) - w).abs();
    if diff < best_diff {
      best_diff = diff;
      best = (mant, e);
    }
  }
  Some(if best.0 == 10 { (1, best.1 + 1) } else { best })
}

/// The mantissa test from wolframscript's `BinOffset`: the granularity's
/// `MantissaExponent` mantissa equals 0.1/0.2/0.5/1. up to machine-`Equal`
/// tolerance (so float noise like 0.09999999999999998 still passes as 1.).
fn ws_gran_mantissa_nice(g: f64) -> bool {
  // Negated on purpose: a NaN granularity is not nice either.
  #[allow(clippy::neg_cmp_op_on_partial_ord)]
  if !(g > 0.0) || !g.is_finite() {
    return false;
  }
  let e = (g.ln() / 10f64.ln()).floor() as i32;
  let mut m = g / 10f64.powi(e + 1);
  while m >= 1.0 {
    m /= 10.0;
  }
  while m < 0.1 {
    m *= 10.0;
  }
  [0.1, 0.2, 0.5, 1.0].iter().any(|&t| ws_machine_eq(m, t))
}

/// `n * 10^e` as an exact Integer (e >= 0) or reduced Rational (e < 0).
fn pow10_multiple_expr(n: i128, e: i32) -> Option<Expr> {
  if e >= 0 {
    Some(Expr::Integer(n.checked_mul(10i128.checked_pow(e as u32)?)?))
  } else {
    let mut num = n;
    let mut den = 10i128.checked_pow(e.unsigned_abs())?;
    let g = gcd_i128(num, den).max(1);
    num /= g;
    den /= g;
    Some(if den == 1 {
      Expr::Integer(num)
    } else {
      call("Rational", vec![Expr::Integer(num), Expr::Integer(den)])
    })
  }
}

/// All-identical data: exactly `n` machine-real bins over mean ± 1/2
/// (wolframscript's `min === max` branch with `steps = 1/n`).
fn zero_range_bins(values: &[f64], n: usize) -> NBinEdges {
  let mean = values.iter().sum::<f64>() / values.len() as f64;
  let base = mean - 0.5;
  let inv = 1.0 / n as f64;
  let f64s: Vec<f64> = (0..=n).map(|i| base + i as f64 * inv).collect();
  NBinEdges {
    exprs: f64s.iter().map(|&x| Expr::Real(x)).collect(),
    f64s,
  }
}

/// Bin edges for `HistogramList[data, n]`, replicating wolframscript's
/// internal `userBinningN` exactly (decoded from the kernel's DownValues):
///
///   delta = (max-min)/(n-1)            (plain max-min for n == 1)
///   delta = Max[delta, granularity]    (granularity = smallest nonzero gap
///                                       between sorted values; exactly 1
///                                       for single-point data)
///   delta = smoother(delta)            (nearest of {1,2,5,10}*10^k, exact)
///   edges = Range[Floor[(min+eps)(1+2 eps), delta],
///                 Ceiling[(max+eps)(1+2 eps), delta], delta] - offset
///
/// The epsilon fudge pushes a maximum lying exactly on an edge into an extra
/// bin (and, for negative on-edge minima, adds an extra bin below — a
/// wolframscript quirk this reproduces faithfully). For n == 1 only the two
/// end edges are kept. The `offset` is granularity/2 when granularity equals
/// delta (machine-`Equal` tolerance), its mantissa is 1/2/5, and the FIRST
/// data value is a multiple of it — that centers the bins on the values and
/// turns the edges into machine Reals; otherwise the edges stay exact
/// integers/rationals. `values` must be in the original data order.
pub(crate) fn wl_user_binning_n(values: &[f64], n: i128) -> Option<NBinEdges> {
  // A huge n only shrinks the raw width below the granularity, which
  // then sets the bins.
  if values.is_empty() || n < 1 {
    return None;
  }
  let nn = n as usize;
  let min_d = values.iter().copied().fold(f64::INFINITY, f64::min);
  let max_d = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
  if !min_d.is_finite() || !max_d.is_finite() {
    return None;
  }
  let raw = if n == 1 {
    max_d - min_d
  } else {
    (max_d - min_d) / (n - 1) as f64
  };
  let single = values.len() == 1;
  let gran = if single {
    1.0
  } else {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let g = sorted
      .windows(2)
      .map(|w| w[1] - w[0])
      .filter(|&d| d != 0.0)
      .fold(f64::INFINITY, f64::min);
    if g.is_finite() { g } else { 0.0 }
  };

  let Some((mant, e)) = ws_smooth_width(gran.max(raw)) else {
    return Some(zero_range_bins(values, nn));
  };
  let delta_f = nice_width_f64(mant, e);
  let x_lo = (min_d + f64::EPSILON) * (1.0 + 2.0 * f64::EPSILON);
  let x_hi = (max_d + f64::EPSILON) * (1.0 + 2.0 * f64::EPSILON);
  let lo = (x_lo / delta_f).floor();
  let hi = (x_hi / delta_f).ceil();
  if !(lo.abs() < 4.0e18 && hi.abs() < 4.0e18) {
    return None;
  }
  let (m_lo, m_hi) = (lo as i128, hi as i128);
  if m_lo >= m_hi {
    return Some(zero_range_bins(values, nn));
  }
  let multiples: Vec<i128> = if n == 1 {
    vec![m_lo, m_hi]
  } else {
    if m_hi - m_lo > 1_000_000 {
      return None;
    }
    (m_lo..=m_hi).collect()
  };

  // BinOffset[delta, granularity, Automatic, first]: half-granularity
  // centering (using the first data value only — wolframscript's result
  // really does depend on the data order here).
  let centered = ws_gran_mantissa_nice(gran)
    && ws_machine_eq(gran, delta_f)
    && ws_machine_eq((values[0] / gran).round_ties_even() * gran, values[0]);

  let mut exprs = Vec::with_capacity(multiples.len());
  let mut f64s = Vec::with_capacity(multiples.len());
  for &m in &multiples {
    let num = m.checked_mul(mant)?;
    let ef = nice_width_f64(num, e);
    if centered && single {
      // Single point: granularity is the exact integer 1 (and so is delta),
      // so the half-bin offset stays exact: m - 1/2 = (2m - 1)/2.
      exprs.push(call(
        "Rational",
        vec![
          Expr::Integer(num.checked_mul(2)?.checked_sub(1)?),
          Expr::Integer(2),
        ],
      ));
      f64s.push(ef - 0.5);
    } else if centered {
      let o = gran / 2.0;
      exprs.push(Expr::Real(ef - o));
      f64s.push(ef - o);
    } else {
      exprs.push(pow10_multiple_expr(num, e)?);
      f64s.push(ef);
    }
  }
  Some(NBinEdges { exprs, f64s })
}

/// Count `values` into the strict half-open bins `[e_i, e_{i+1})` defined by
/// `edges` — wolframscript's bin-count path really does drop a value lying
/// exactly on the last edge (or outside the edges entirely).
fn count_into_edges(values: &[f64], edges: &[f64]) -> Vec<i128> {
  let nb = edges.len().saturating_sub(1);
  let mut counts = vec![0i128; nb];
  for &v in values {
    let k = edges.partition_point(|&edge| edge <= v);
    if k > 0 && k <= nb {
      counts[k - 1] += 1;
    }
  }
  counts
}

/// HistogramList[data] - returns {bin_edges, counts}
/// HistogramList[data, n] - target bin count
/// HistogramList[data, {dx}] - explicit bin width
/// HistogramList[data, {min, max, dx}] - explicit bin specification
/// The heights a `HistogramList` height specification asks for, from the
/// bin edges and counts. Probabilities and cumulative heights are machine
/// numbers in Wolfram even for exact counts, densities stay exact, and a
/// function is applied to the edges and counts. Totals are over the binned
/// points only. None for an unknown specification name.
fn histogram_heights(
  hspec: &Expr,
  edges: &crate::ExprList,
  counts: &crate::ExprList,
) -> Result<Option<Expr>, InterpreterError> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let edges_list = Expr::List(edges.clone());
  let counts_list = Expr::List(counts.clone());
  let Expr::String(name) = hspec else {
    return eval(Expr::CurriedCall {
      func: Box::new(hspec.clone()),
      args: vec![edges_list, counts_list],
    })
    .map(Some);
  };
  let total = eval(call("Total", vec![counts_list.clone()]))?;
  let widths = || -> Vec<Expr> {
    edges
      .windows(2)
      .map(|w| minus2(w[1].clone(), w[0].clone()))
      .collect()
  };
  let per_bin =
    |f: &dyn Fn(&Expr, &Expr) -> Expr| -> Result<Expr, InterpreterError> {
      let items: Vec<Expr> = counts
        .iter()
        .zip(widths())
        .map(|(c, w)| eval(f(c, &w)))
        .collect::<Result<_, _>>()?;
      Ok(Expr::List(items.into()))
    };
  let heights = match name.as_str() {
    "Count" | "LogCount" => counts_list,
    "Probability" => {
      eval(call1("N", div2(counts_list.clone(), total.clone())))?
    }
    "PDF" | "ProbabilityDensity" => {
      per_bin(&|c, w| div2(c.clone(), times2(total.clone(), w.clone())))?
    }
    "Intensity" => per_bin(&|c, w| div2(c.clone(), w.clone()))?,
    "CDF" => eval(call1(
      "Accumulate",
      call1("N", div2(counts_list.clone(), total.clone())),
    ))?,
    "CumulativeCount" => {
      eval(call1("Accumulate", call1("N", counts_list.clone())))?
    }
    // Wolfram leaves this one as an unevaluated call on the edges and counts.
    "SurvivalFunction" => {
      call("SurvivalFunction", vec![edges_list, counts_list])
    }
    _ => return Ok(None),
  };
  Ok(Some(heights))
}

pub fn histogram_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // HistogramList[data, bspec, hspec]: the counts of the two-argument form,
  // turned into the requested heights.
  if args.len() == 3 {
    let binned = if matches!(&args[1], Expr::Identifier(a) if a == "Automatic")
    {
      histogram_list_ast(&args[..1])?
    } else {
      histogram_list_ast(&args[..2])?
    };
    let Expr::List(parts) = &binned else {
      return Ok(unevaluated("HistogramList", args));
    };
    let [Expr::List(edges), Expr::List(counts)] = parts.as_slice() else {
      return Ok(unevaluated("HistogramList", args));
    };
    let Some(heights) = histogram_heights(&args[2], edges, counts)? else {
      return Ok(unevaluated("HistogramList", args));
    };
    return Ok(Expr::List(vec![Expr::List(edges.clone()), heights].into()));
  }
  let Expr::List(data) = &args[0] else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "HistogramList::ldata: ",
      &args[0],
      " is not a valid dataset or list of datasets.",
    ));
    return Ok(unevaluated("HistogramList", args));
  };

  let values: Vec<f64> = data.iter().filter_map(numeric_expr_to_f64).collect();

  if values.is_empty() {
    return Ok(Expr::List(
      vec![Expr::List(vec![].into()), Expr::List(vec![].into())].into(),
    ));
  }

  // `force_real_edges` is set when the bins are centered on commensurate data:
  // wolframscript then reports the edges as reals (e.g. `{0.5, 1.5, 2.5}` and
  // `{1., 3., 5.}`) even when they are integer-valued.
  let bins = args
    .get(1)
    .map(|spec| check_bin_spec("HistogramList", spec));
  if bins == Some(BinCheck::Rejected) {
    return Ok(unevaluated("HistogramList", args));
  }
  let (min_val, max_val, dx, force_real_edges) =
    if args.len() == 1 || bins == Some(BinCheck::Automatic) {
      // Auto-binning: Freedman-Diaconis rule with nice number rounding
      wl_bin_spec(&values, None)
    } else if args.len() == 2 {
      match &args[1] {
        // HistogramList[data, n] — target bin count
        Expr::Integer(n) if *n >= 1 => {
          let Some(bins) = wl_user_binning_n(&values, *n) else {
            return Ok(unevaluated("HistogramList", args));
          };
          let counts = count_into_edges(&values, &bins.f64s);
          return Ok(Expr::List(
            vec![
              Expr::List(bins.exprs.into()),
              Expr::List(counts.into_iter().map(Expr::Integer).collect()),
            ]
            .into(),
          ));
        }
        // HistogramList[data, "Scott"] etc. — a named bin-width rule
        Expr::String(method) => match wl_named_bin_spec(&values, method) {
          Some(spec) => spec,
          None => return Ok(unevaluated("HistogramList", args)),
        },
        // HistogramList[data, {dx}]
        Expr::List(spec) if spec.len() == 1 => {
          let dx = match numeric_expr_to_f64(&spec[0]) {
            Some(v) if v > 0.0 => v,
            _ => {
              return Ok(unevaluated("HistogramList", args));
            }
          };
          wl_bin_spec(&values, Some(dx))
        }
        // HistogramList[data, {min, max, dx}]
        Expr::List(spec) if spec.len() == 3 => {
          let Some(min_v) = numeric_expr_to_f64(&spec[0]) else {
            return Ok(unevaluated("HistogramList", args));
          };
          let Some(max_v) = numeric_expr_to_f64(&spec[1]) else {
            return Ok(unevaluated("HistogramList", args));
          };
          let dx = match numeric_expr_to_f64(&spec[2]) {
            Some(v) if v > 0.0 => v,
            _ => {
              return Ok(unevaluated("HistogramList", args));
            }
          };
          (min_v, max_v, dx, false)
        }
        _ => {
          return Ok(unevaluated("HistogramList", args));
        }
      }
    } else {
      return Ok(unevaluated("HistogramList", args));
    };

  if dx <= 0.0 {
    return Err(InterpreterError::EvaluationError(
      "HistogramList: bin width must be positive".into(),
    ));
  }

  // Only whole bins [min + i*dx, min + (i+1)*dx) that fit within [min, max]
  // are produced; a trailing partial range is dropped and out-of-range values
  // are not capped into the last bin.
  let num_bins = ((max_val - min_val) / dx + 1e-9).floor().max(0.0) as usize;
  if num_bins == 0 {
    return Ok(Expr::List(
      vec![Expr::List(vec![].into()), Expr::List(vec![].into())].into(),
    ));
  }

  let mut counts = vec![0i128; num_bins];
  for &v in &values {
    if v < min_val {
      continue;
    }
    let idx = ((v - min_val) / dx).floor();
    if idx >= 0.0 && (idx as usize) < num_bins {
      counts[idx as usize] += 1;
    }
  }

  // Build bin edges list
  let mut edges = Vec::with_capacity(num_bins + 1);
  for i in 0..=num_bins {
    let e = min_val + i as f64 * dx;
    edges.push(if force_real_edges {
      Expr::Real(e)
    } else {
      f64_to_expr(e)
    });
  }

  Ok(Expr::List(
    vec![
      Expr::List(edges.into()),
      Expr::List(counts.into_iter().map(Expr::Integer).collect()),
    ]
    .into(),
  ))
}

/// Resolve the count of `TakeLargestBy`/`TakeSmallestBy` over `len`
/// elements: a non-negative integer up to `len`, or `UpTo[n]` clamped to it.
/// Anything else emits wolframscript's message (`insuff` for more elements
/// than there are, `Infinity` included; `innfup` for a malformed count) and
/// gives `None`.
pub(crate) fn take_by_count(
  name: &str,
  spec: &Expr,
  len: usize,
) -> Option<usize> {
  let insuff = |n: &str| {
    crate::emit_message(&format!(
      "{name}::insuff: Cannot take {n} element(s) from a list of length {len}."
    ));
    None
  };
  match spec {
    Expr::Integer(n) if (0..=i64::MAX as i128).contains(n) => {
      if *n as u128 > len as u128 {
        insuff(&n.to_string())
      } else {
        Some(*n as usize)
      }
    }
    Expr::Identifier(s) if s == "Infinity" => insuff("Infinity"),
    Expr::FunctionCall { name: up, args }
      if up == "UpTo"
        && args.len() == 1
        && matches!(&args[0], Expr::Integer(n) if *n >= 0) =>
    {
      let Expr::Integer(n) = &args[0] else {
        return None;
      };
      Some((*n as usize).min(len))
    }
    _ => {
      take_count_shape_message(name, spec);
      None
    }
  }
}

/// Shared helper for TakeLargestBy/TakeSmallestBy on an association: rank the
/// key→value pairs by `f` applied to each value and keep the top/bottom `n`,
/// returning an association ordered by that ranking.
fn take_by_assoc(
  pairs: &[(Expr, Expr)],
  f: &Expr,
  n: usize,
  largest: bool,
) -> Result<Expr, InterpreterError> {
  let mut with_keys: Vec<(Expr, (Expr, Expr))> = Vec::new();
  for (k, v) in pairs {
    let key = crate::evaluator::evaluate_expr_to_expr(&call(
      "Apply",
      vec![f.clone(), Expr::List(vec![v.clone()].into())],
    ))?;
    with_keys.push((key, (k.clone(), v.clone())));
  }
  crate::functions::list_helpers_ast::stable_sort_by(&mut with_keys, |a, b| {
    let ord = compare_exprs(&a.0, &b.0);
    // ord > 0 means a.key < b.key.
    let base = if ord > 0 {
      std::cmp::Ordering::Greater
    } else if ord < 0 {
      std::cmp::Ordering::Less
    } else {
      std::cmp::Ordering::Equal
    };
    if largest { base } else { base.reverse() }
  });
  let result: Vec<(Expr, Expr)> =
    with_keys.into_iter().take(n).map(|(_, kv)| kv).collect();
  Ok(Expr::Association(result))
}

pub fn take_largest_by_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "TakeLargestBy expects exactly 3 arguments".into(),
    ));
  }
  if let Expr::Association(pairs) = &args[0] {
    match take_by_count("TakeLargestBy", &args[2], pairs.len()) {
      Some(n) => return take_by_assoc(pairs, &args[1], n, true),
      None => {
        return Ok(unevaluated("TakeLargestBy", args));
      }
    }
  }
  let Expr::List(list) = &args[0] else {
    return Ok(unevaluated("TakeLargestBy", args));
  };
  let f = &args[1];
  let Some(n) = take_by_count("TakeLargestBy", &args[2], list.len()) else {
    return Ok(unevaluated("TakeLargestBy", args));
  };

  // Compute f[item] for each item
  let mut with_keys: Vec<(Expr, Expr)> = Vec::new();
  for item in list {
    let key = crate::evaluator::evaluate_expr_to_expr(&call(
      "Apply",
      vec![f.clone(), Expr::List(vec![item.clone()].into())],
    ))?;
    with_keys.push((key, item.clone()));
  }
  // Sort descending by key (largest first)
  // compare_exprs returns 1 if first < second in canonical order
  crate::functions::list_helpers_ast::stable_sort_by(&mut with_keys, |a, b| {
    let ord = compare_exprs(&a.0, &b.0);
    // ord > 0 means a.key < b.key, so b should come first (descending)
    if ord > 0 {
      std::cmp::Ordering::Greater
    } else if ord < 0 {
      std::cmp::Ordering::Less
    } else {
      std::cmp::Ordering::Equal
    }
  });
  let result: Vec<Expr> =
    with_keys.into_iter().take(n).map(|(_, v)| v).collect();
  Ok(Expr::List(result.into()))
}

/// TakeSmallestBy[list, f, n] - take the n smallest elements sorted by f
/// `innfup` for a count that is no non-negative integer, `Infinity` or
/// `UpTo` specification (one too large for the list is reported elsewhere).
fn take_count_shape_message(name: &str, spec: &Expr) {
  let well_formed = match spec {
    Expr::Integer(n) => (0..=i64::MAX as i128).contains(n),
    Expr::Identifier(s) => s == "Infinity",
    Expr::FunctionCall { name, .. } => {
      name == "UpTo" || name == "DirectedInfinity"
    }
    _ => false,
  };
  if !well_formed {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "{name}::innfup: Non-negative integer, Infinity or valid UpTo \
         specification expected instead of "
      ),
      spec,
      ".",
    ));
  }
}

pub fn take_smallest_by_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "TakeSmallestBy expects exactly 3 arguments".into(),
    ));
  }
  if let Expr::Association(pairs) = &args[0] {
    match take_by_count("TakeSmallestBy", &args[2], pairs.len()) {
      Some(n) => return take_by_assoc(pairs, &args[1], n, false),
      None => {
        return Ok(unevaluated("TakeSmallestBy", args));
      }
    }
  }
  let Expr::List(list) = &args[0] else {
    return Ok(unevaluated("TakeSmallestBy", args));
  };
  let f = &args[1];
  let Some(n) = take_by_count("TakeSmallestBy", &args[2], list.len()) else {
    return Ok(unevaluated("TakeSmallestBy", args));
  };

  // Compute f[item] for each item
  let mut with_keys: Vec<(Expr, Expr)> = Vec::new();
  for item in list {
    let key = crate::evaluator::evaluate_expr_to_expr(&call(
      "Apply",
      vec![f.clone(), Expr::List(vec![item.clone()].into())],
    ))?;
    with_keys.push((key, item.clone()));
  }
  // Sort ascending by key (smallest first)
  // compare_exprs returns 1 if first < second in canonical order
  crate::functions::list_helpers_ast::stable_sort_by(&mut with_keys, |a, b| {
    let ord = compare_exprs(&a.0, &b.0);
    // ord > 0 means a.key < b.key, so a should come first (ascending)
    if ord > 0 {
      std::cmp::Ordering::Less
    } else if ord < 0 {
      std::cmp::Ordering::Greater
    } else {
      std::cmp::Ordering::Equal
    }
  });
  let result: Vec<Expr> =
    with_keys.into_iter().take(n).map(|(_, v)| v).collect();
  Ok(Expr::List(result.into()))
}

/// AllSameBy[list, f] - True if f[x] gives the same value for all elements
pub fn all_same_by_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "AllSameBy expects 2 arguments".into(),
    ));
  }
  // Under any head the elements are compared.
  let children = match &args[0] {
    Expr::List(items) => items.to_vec(),
    Expr::Association(pairs) => pairs.iter().map(|(_, v)| v.clone()).collect(),
    // (The numerator and denominator of a fraction are compared, too.)
    Expr::FunctionCall { name, args: parts } if name == "Rational" => {
      parts.to_vec()
    }
    // (As are the real and imaginary part of a complex number.)
    other if crate::functions::predicate_ast::is_complex_number(other) => {
      let part = |head: &str| {
        crate::evaluator::evaluate_expr_to_expr(&call1(head, other.clone()))
      };
      vec![part("Re")?, part("Im")?]
    }
    other => match crate::functions::list_helpers_ast::expr_children(other) {
      Some(c) => c,
      None => return Ok(unevaluated("AllSameBy", args)),
    },
  };
  let items = &children;
  if items.is_empty() {
    return Ok(bool_expr(true));
  }
  let first_val = apply_func_ast(&args[1], &items[0])?;
  let first_str = expr_to_string(&first_val);
  for item in &items[1..] {
    let val = apply_func_ast(&args[1], item)?;
    if expr_to_string(&val) != first_str {
      return Ok(bool_expr(false));
    }
  }
  Ok(bool_expr(true))
}

/// `ClusteringComponents[list]` — assign each element of a 1-D numeric list
/// to a cluster index. Uses a single-largest-gap split: sort the values,
/// find the largest consecutive gap, and partition into two groups at that
/// gap. Returns `{1, 1, …, 2, 2, …}` mapping each input position to a
/// cluster index — matching wolframscript's
/// `ClusteringComponents[{1, 2, 3, 1, 2, 10, 100}]` → `{1, 1, 1, 1, 1, 1, 2}`.
///
/// Falls back to the unevaluated form for inputs that aren't a flat list of
/// numbers — multi-dimensional or symbolic clustering would need a more
/// general algorithm.
pub fn clustering_components_ast(
  list: &Expr,
) -> Result<Expr, InterpreterError> {
  let items = if let Expr::List(items) = list {
    items.clone()
  } else {
    crate::emit_message(
      "ClusteringComponents::nosup: This type of data is not supported.",
    );
    return Ok(call1("ClusteringComponents", list.clone()));
  };
  if items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  let mut values: Vec<f64> = Vec::with_capacity(items.len());
  for item in &items {
    if let Some(v) = expr_to_f64(item) {
      values.push(v);
    } else {
      return Ok(call1("ClusteringComponents", list.clone()));
    }
  }
  // All identical: a single cluster.
  let (min, max) = values
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
      (lo.min(*v), hi.max(*v))
    });
  if min == max {
    return Ok(Expr::List(vec![Expr::Integer(1); values.len()].into()));
  }
  // Find the largest gap between consecutive sorted values.
  let mut sorted = values.clone();
  sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
  let mut max_gap = 0.0_f64;
  let mut max_gap_lower = sorted[0];
  for w in sorted.windows(2) {
    let gap = w[1] - w[0];
    if gap > max_gap {
      max_gap = gap;
      max_gap_lower = w[0];
    }
  }
  // Threshold: half-way through the largest gap. Values ≤ threshold go to
  // cluster 1 (the lower band), the rest to cluster 2.
  let threshold = max_gap_lower + max_gap / 2.0;
  let labels: Vec<Expr> = values
    .iter()
    .map(|v| Expr::Integer(if *v <= threshold { 1 } else { 2 }))
    .collect();
  Ok(Expr::List(labels.into()))
}

/// `ClusteringComponents[list, n]` — split a 1-D numeric list into
/// `n` clusters by cutting at the `n - 1` largest consecutive gaps
/// in the sorted values, then label each input position by the
/// cluster index of its value (lower bands = lower labels).
///
/// This matches wolframscript's *partition* for the audit cases
/// (e.g. `{1, 2, 3, 7, 8}` with `n = 2` → `{1, 1, 1, 2, 2}`); the
/// label *numbering* differs from wolframscript when wolframscript
/// chooses a non-ascending order — both are valid clusterings of the
/// same data.
pub fn clustering_components_n_ast(
  list: &Expr,
  n_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  // Data that is no list is reported before the count is looked at.
  if !matches!(list, Expr::List(_)) {
    crate::emit_message(
      "ClusteringComponents::nosup: This type of data is not supported.",
    );
    return Ok(call(
      "ClusteringComponents",
      vec![list.clone(), n_expr.clone()],
    ));
  }
  let n = match n_expr {
    Expr::Integer(k) if *k >= 1 => *k as usize,
    _ => {
      return Ok(call(
        "ClusteringComponents",
        vec![list.clone(), n_expr.clone()],
      ));
    }
  };
  let items = if let Expr::List(items) = list {
    items.clone()
  } else {
    crate::emit_message(
      "ClusteringComponents::nosup: This type of data is not supported.",
    );
    return Ok(call(
      "ClusteringComponents",
      vec![list.clone(), n_expr.clone()],
    ));
  };
  if items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  let mut values: Vec<f64> = Vec::with_capacity(items.len());
  for item in &items {
    if let Some(v) = expr_to_f64(item) {
      values.push(v);
    } else {
      return Ok(call(
        "ClusteringComponents",
        vec![list.clone(), n_expr.clone()],
      ));
    }
  }

  // n = 1: everything in cluster 1.
  if n == 1 {
    return Ok(Expr::List(vec![Expr::Integer(1); values.len()].into()));
  }
  // n ≥ number of unique values: each unique value forms its own
  // cluster; pad to at most `values.len()` distinct clusters.
  let max_clusters = values.len().min(n);

  // Sort with original indices so we can find the largest gaps.
  let mut indexed: Vec<(usize, f64)> =
    values.iter().enumerate().map(|(i, &v)| (i, v)).collect();
  indexed
    .sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

  // Gaps between consecutive sorted values.
  let mut gaps: Vec<(usize, f64)> =
    Vec::with_capacity(indexed.len().saturating_sub(1));
  for i in 0..indexed.len().saturating_sub(1) {
    gaps.push((i, indexed[i + 1].1 - indexed[i].1));
  }
  // Pick the top `max_clusters - 1` gap *positions*. Sort by gap size
  // descending, take the first `max_clusters - 1`, then re-sort by
  // position so the cluster boundaries are in left-to-right order.
  let cuts_needed = max_clusters.saturating_sub(1);
  gaps
    .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
  let mut cut_positions: Vec<usize> =
    gaps.iter().take(cuts_needed).map(|(p, _)| *p).collect();
  cut_positions.sort_unstable();

  // Assign cluster labels (1-indexed, ascending in value).
  let mut sorted_labels: Vec<usize> = vec![0; indexed.len()];
  let mut cluster = 1usize;
  let mut cut_idx = 0usize;
  for (i, label) in sorted_labels.iter_mut().enumerate() {
    if cut_idx < cut_positions.len() && i > cut_positions[cut_idx] {
      cluster += 1;
      cut_idx += 1;
    }
    *label = cluster;
  }

  // Map back to original positions.
  let mut out: Vec<Expr> = vec![Expr::Integer(0); values.len()];
  for (sorted_pos, label) in sorted_labels.iter().enumerate() {
    let orig_idx = indexed[sorted_pos].0;
    out[orig_idx] = Expr::Integer(*label as i128);
  }
  Ok(Expr::List(out.into()))
}

/// Try to read a `FindClusters` input as `keys -> vals` (single rule
/// whose left/right sides are equal-length lists) or as a list of rules
/// `{key -> val, …}`. Returns `(keys, values)` on success.
fn extract_rule_style_input(list: &Expr) -> Option<(Vec<Expr>, Vec<Expr>)> {
  // Form: `{k1, k2, …} -> {v1, v2, …}` (single rule containing two equal-length lists).
  if let Expr::Rule {
    pattern,
    replacement,
  } = list
    && let (Expr::List(ks), Expr::List(vs)) =
      (pattern.as_ref(), replacement.as_ref())
    && ks.len() == vs.len()
    && !ks.is_empty()
  {
    return Some((ks.to_vec(), vs.to_vec()));
  }
  // Form: `{k1 -> v1, k2 -> v2, …}` — every list element is a Rule.
  if let Expr::List(items) = list
    && !items.is_empty()
    && items.iter().all(|e| matches!(e, Expr::Rule { .. }))
  {
    let mut ks = Vec::with_capacity(items.len());
    let mut vs = Vec::with_capacity(items.len());
    for item in items {
      if let Expr::Rule {
        pattern,
        replacement,
      } = item
      {
        ks.push(pattern.as_ref().clone());
        vs.push(replacement.as_ref().clone());
      }
    }
    return Some((ks, vs));
  }
  None
}

/// Cluster `keys` (1-D numeric) via single-largest-gap split, then
/// group the corresponding `vals` and return `{{vals_high}, {vals_low}}`
/// — wolframscript's `FindClusters[{1->a, 2->b, 10->c}]` is
/// `{{c}, {a, b}}`, with the high-key cluster listed first.
fn cluster_keys_emit_values(
  keys: &[Expr],
  vals: &[Expr],
  raw_input: &Expr,
) -> Expr {
  // Numeric keys only.
  let mut numeric_keys: Vec<f64> = Vec::with_capacity(keys.len());
  for k in keys {
    match expr_to_f64(k) {
      Some(v) => numeric_keys.push(v),
      None => {
        return call1("FindClusters", raw_input.clone());
      }
    }
  }
  if numeric_keys.is_empty() {
    return Expr::List(vec![].into());
  }
  if numeric_keys.len() == 1 {
    return Expr::List(vec![Expr::List(vec![vals[0].clone()].into())].into());
  }
  // Locate the largest gap on the *sorted* keys.
  let n = numeric_keys.len();
  let mut sort_idx: Vec<usize> = (0..n).collect();
  sort_idx.sort_by(|&a, &b| {
    numeric_keys[a]
      .partial_cmp(&numeric_keys[b])
      .unwrap_or(std::cmp::Ordering::Equal)
  });
  let mut max_gap = f64::NEG_INFINITY;
  let mut max_gap_pos = 0usize;
  for i in 0..n - 1 {
    let g = numeric_keys[sort_idx[i + 1]] - numeric_keys[sort_idx[i]];
    if g > max_gap {
      max_gap = g;
      max_gap_pos = i;
    }
  }
  // All keys identical — single cluster.
  if max_gap == 0.0 || !max_gap.is_finite() {
    return Expr::List(vec![Expr::List(vals.to_vec().into())].into());
  }
  // Threshold halfway through the largest gap.
  let threshold = numeric_keys[sort_idx[max_gap_pos]] + max_gap / 2.0;
  // Bucket vals into low/high groups, preserving input order within each.
  let mut low: Vec<Expr> = Vec::new();
  let mut high: Vec<Expr> = Vec::new();
  for i in 0..n {
    if numeric_keys[i] <= threshold {
      low.push(vals[i].clone());
    } else {
      high.push(vals[i].clone());
    }
  }
  // wolframscript prints the high-key cluster first.
  Expr::List(vec![Expr::List(high.into()), Expr::List(low.into())].into())
}

/// `FindClusters[list]` / `FindClusters[list, k]` — dispatch entry that
/// hands off to the 1-arg path when no cluster count is given, or runs
/// the explicit `k-1` largest-gap split when `k` is provided. Also
/// accepts a `DistanceFunction -> fn` option, which switches to a
/// distance-based equivalence-class clustering.
pub fn find_clusters_ast_n(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(unevaluated("FindClusters", args));
  }
  // A symbol, a number or an empty list holds no examples.
  if matches!(
    &args[0],
    Expr::Identifier(_)
      | Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::String(_)
  ) || matches!(&args[0], Expr::List(items) if items.is_empty())
  {
    crate::emit_message(
      "FindClusters::mlmpty: The dataset should contain at least one \
       informative example (non-missing) for training.",
    );
    return Ok(unevaluated("FindClusters", args));
  }
  // Any other expression that is no list, association or rule is no
  // dataset at all.
  if matches!(&args[0], Expr::FunctionCall { name, .. }
    if !matches!(name.as_str(), "Dataset" | "Association" | "Rule"))
  {
    crate::emit_message(
      "FindClusters::mlbddata: The data is not formatted correctly.",
    );
    return Ok(unevaluated("FindClusters", args));
  }
  // More clusters than distinct examples: wolframscript says so and
  // returns as many clusters as there are distinct examples.
  if let [
    Expr::List(items),
    k @ (Expr::Integer(_) | Expr::BigInteger(_)),
  ] = args
  {
    let mut distinct: Vec<String> = items.iter().map(expr_to_string).collect();
    distinct.sort_unstable();
    distinct.dedup();
    let unique = distinct.len();
    let too_many = match k {
      Expr::Integer(k) => *k > unique as i128,
      Expr::BigInteger(k) => k.sign() == num_bigint::Sign::Plus,
      _ => false,
    };
    if too_many && unique > 0 {
      let k = expr_to_string(k);
      crate::emit_message(&format!(
        "FindClusters::fewerclust: The requested number of clusters {k} is \
         more than the number of unique examples {unique}. Fewer clusters \
         will be returned."
      ));
      let numeric = |e: &Expr| {
        crate::functions::math_ast::try_eval_to_f64(e).is_some()
          || matches!(e, Expr::List(v) if v.iter().all(|x|
            crate::functions::math_ast::try_eval_to_f64(x).is_some()))
      };
      let distance = if items.iter().all(numeric) {
        Some("EuclideanDistance")
      } else if items.iter().all(|e| matches!(e, Expr::Identifier(_))) {
        Some("HammingDistance")
      } else {
        None
      };
      if let Some(distance) = distance {
        crate::emit_message(&format!(
          "FindClusters::fewerclust2: The selected clustering method \
           Agglomerate and distance function {distance} could not \
           distinguish as many as {k} clusters on the given data. Fewer \
           clusters will be returned."
        ));
      }
      return find_clusters_ast_n(&[
        args[0].clone(),
        Expr::Integer(unique as i128),
      ]);
    }
  }
  // Pull out a DistanceFunction option from any trailing arg. Other
  // recognized options (Method, CriterionFunction, …) are accepted
  // and silently ignored — the default algorithm is used regardless.
  let mut distance_fn: Option<Expr> = None;
  let mut k_arg: Option<&Expr> = None;
  for arg in &args[1..] {
    if let Some(fnexpr) = extract_distance_function_option(arg) {
      distance_fn = Some(fnexpr);
    } else if is_ignorable_findclusters_option(arg) {
      // skip — unsupported but recognized; fall back to default
    } else {
      k_arg = Some(arg);
    }
  }
  // Numeric vectors are clustered geometrically (agglomerative, average
  // linkage) under a standard metric.
  if let Expr::List(items) = &args[0]
    && let Some(points) = numeric_vectors(items)
  {
    let metric = match &distance_fn {
      None => Some(VectorMetric::Euclidean),
      Some(Expr::Identifier(f)) => match f.as_str() {
        "EuclideanDistance" => Some(VectorMetric::Euclidean),
        "SquaredEuclideanDistance" => Some(VectorMetric::SquaredEuclidean),
        "ManhattanDistance" => Some(VectorMetric::Manhattan),
        "ChessboardDistance" => Some(VectorMetric::Chessboard),
        _ => None,
      },
      _ => None,
    };
    let k = match k_arg {
      None => Some(None),
      Some(Expr::Integer(n)) if *n >= 1 => Some(Some(*n as usize)),
      _ => None,
    };
    if let (Some(metric), Some(k)) = (metric, k) {
      let groups = agglomerative_clusters(&points, k, metric);
      return Ok(Expr::List(
        groups
          .into_iter()
          .map(|g| {
            Expr::List(
              g.into_iter()
                .map(|i| items[i].clone())
                .collect::<Vec<_>>()
                .into(),
            )
          })
          .collect::<Vec<_>>()
          .into(),
      ));
    }
  }
  if let Some(fnexpr) = distance_fn {
    return find_clusters_distance_fn(&args[0], &fnexpr, args);
  }
  if let Some(kexp) = k_arg {
    let k = match kexp {
      Expr::Integer(n) if *n >= 1 => *n as usize,
      _ => {
        return Ok(unevaluated("FindClusters", args));
      }
    };
    return Ok(find_clusters_with_k(&args[0], k, args));
  }
  find_clusters_ast(&args[0])
}

#[derive(Clone, Copy)]
enum VectorMetric {
  Euclidean,
  SquaredEuclidean,
  Manhattan,
  Chessboard,
}

/// The items as numeric vectors of one common length (at least 2).
fn numeric_vectors(items: &[Expr]) -> Option<Vec<Vec<f64>>> {
  let points: Vec<Vec<f64>> = items
    .iter()
    .map(|it| match it {
      Expr::List(xs) => {
        xs.iter().map(try_eval_to_f64).collect::<Option<Vec<f64>>>()
      }
      _ => None,
    })
    .collect::<Option<_>>()?;
  let dim = points.first()?.len();
  (dim >= 2 && points.iter().all(|p| p.len() == dim)).then_some(points)
}

/// Average-linkage agglomerative clustering into `k` groups, or — with no
/// `k` — cut where the merge distance jumps the most. Groups, and the
/// points within them, are in order of first appearance.
fn agglomerative_clusters(
  points: &[Vec<f64>],
  k: Option<usize>,
  metric: VectorMetric,
) -> Vec<Vec<usize>> {
  let n = points.len();
  let dist = |a: &[f64], b: &[f64]| -> f64 {
    let it = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    match metric {
      VectorMetric::Euclidean => it.map(|d| d * d).sum::<f64>().sqrt(),
      VectorMetric::SquaredEuclidean => it.map(|d| d * d).sum(),
      VectorMetric::Manhattan => it.sum(),
      VectorMetric::Chessboard => it.fold(0.0, f64::max),
    }
  };
  let d: Vec<Vec<f64>> = (0..n)
    .map(|i| (0..n).map(|j| dist(&points[i], &points[j])).collect())
    .collect();
  let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
  let mut history: Vec<(Vec<Vec<usize>>, f64)> = Vec::new();
  let target = k.unwrap_or(1).max(1);
  while groups.len() > target {
    let mut best = (0, 1, f64::INFINITY);
    for a in 0..groups.len() {
      for b in a + 1..groups.len() {
        let total: f64 = groups[a]
          .iter()
          .flat_map(|&i| groups[b].iter().map(move |&j| (i, j)))
          .map(|(i, j)| d[i][j])
          .sum();
        let avg = total / (groups[a].len() * groups[b].len()) as f64;
        if avg < best.2 {
          best = (a, b, avg);
        }
      }
    }
    history.push((groups.clone(), best.2));
    let merged = groups.remove(best.1);
    groups[best.0].extend(merged);
    groups[best.0].sort_unstable();
  }
  if k.is_none() && history.len() >= 2 {
    // history[i] holds the grouping before the i-th merge at height h_i;
    // stop before the merge whose height jumps most above the previous one.
    let mut cut = None;
    let mut biggest = 0.0;
    for i in 1..history.len() {
      let jump = history[i].1 - history[i - 1].1;
      if jump > biggest {
        biggest = jump;
        cut = Some(i);
      }
    }
    if let Some(i) = cut
      && history[i].1 > 2.0 * history[i - 1].1.max(f64::MIN_POSITIVE)
    {
      groups.clone_from(&history[i].0);
    }
  }
  groups.sort_by_key(|g| g[0]);
  groups
}

/// Recognize `Method`, `CriterionFunction`, `PerformanceGoal`,
/// `WorkingPrecision`, etc. — `FindClusters` options that Woxi
/// accepts but doesn't use to switch algorithm.
fn is_ignorable_findclusters_option(opt: &Expr) -> bool {
  let key = match opt {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      if let Expr::Identifier(s) = pattern.as_ref() {
        s.as_str()
      } else {
        return false;
      }
    }
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      if let Expr::Identifier(s) = &args[0] {
        s.as_str()
      } else {
        return false;
      }
    }
    _ => return false,
  };
  matches!(
    key,
    "Method"
      | "CriterionFunction"
      | "PerformanceGoal"
      | "WorkingPrecision"
      | "Weights"
      | "FeatureExtractor"
      | "FeatureNames"
      | "RandomSeeding"
      | "Tolerance"
  )
}

/// Extract `DistanceFunction -> fn` from a single option argument.
fn extract_distance_function_option(opt: &Expr) -> Option<Expr> {
  if let Expr::Rule {
    pattern,
    replacement,
  } = opt
    && let Expr::Identifier(s) = pattern.as_ref()
    && s == "DistanceFunction"
  {
    return Some((**replacement).clone());
  }
  if let Expr::FunctionCall { name, args } = opt
    && (name == "Rule" || name == "RuleDelayed")
    && args.len() == 2
    && let Expr::Identifier(s) = &args[0]
    && s == "DistanceFunction"
  {
    return Some(args[1].clone());
  }
  None
}

/// `FindClusters[list, DistanceFunction -> fn]` — group items into
/// equivalence classes where every internal pairwise distance is zero.
/// Clusters are emitted in descending order of their first item's input
/// index, matching wolframscript on simple cases like the Length-based
/// distance test in the docs.
fn find_clusters_distance_fn(
  list: &Expr,
  distance_fn: &Expr,
  raw_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let items = match list {
    Expr::List(items) => items.clone(),
    _ => {
      return Ok(unevaluated("FindClusters", raw_args));
    }
  };
  if items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  let n = items.len();
  // Union-Find over indices, joining pairs with zero distance.
  let mut parent: Vec<usize> = (0..n).collect();
  fn find(parent: &mut [usize], x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
      root = parent[root];
    }
    let mut cur = x;
    while parent[cur] != root {
      let nxt = parent[cur];
      parent[cur] = root;
      cur = nxt;
    }
    root
  }
  for i in 0..n {
    for j in (i + 1)..n {
      let d =
        crate::functions::list_helpers_ast::utilities::apply_func_to_two_args(
          distance_fn,
          &items[i],
          &items[j],
        )?;
      let is_zero = matches!(&d, Expr::Integer(0))
        || matches!(&d, Expr::Real(v) if *v == 0.0);
      if is_zero {
        let ri = find(&mut parent, i);
        let rj = find(&mut parent, j);
        if ri != rj {
          parent[ri] = rj;
        }
      }
    }
  }
  // Group indices by root, preserving input order within each group.
  let mut groups: Vec<(usize, Vec<Expr>)> = Vec::new();
  for i in 0..n {
    let r = find(&mut parent, i);
    if let Some(g) = groups.iter_mut().find(|(rt, _)| *rt == r) {
      g.1.push(items[i].clone());
    } else {
      groups.push((r, vec![items[i].clone()]));
    }
  }
  // Wolframscript orders the clusters with the highest first-input-index
  // first (later-encountered cluster first).
  groups.sort_by_key(|g| std::cmp::Reverse(g.0));
  let result: Vec<Expr> = groups
    .into_iter()
    .map(|(_, g)| Expr::List(g.into()))
    .collect();
  Ok(Expr::List(result.into()))
}

/// `FindClusters[list, k]` — split a 1-D numeric list into exactly `k`
/// clusters by cutting at the `k - 1` largest gaps between sorted
/// values. Preserves the input ordering inside each cluster, so e.g.
/// `FindClusters[{1, 2, 10, 11, 20, 21}, 2]` → `{{1, 2, 10, 11}, {20, 21}}`.
/// Single-linkage agglomerative clustering of `String` items into `k`
/// groups using `EditDistance` (Levenshtein) as the pairwise metric.
/// Returns clusters in the order of their first input element so the
/// output is deterministic and preserves input order within each
/// cluster.
fn agglomerative_cluster_strings(items: &[Expr], k: usize) -> Expr {
  let n = items.len();
  if n == 0 {
    return Expr::List(vec![].into());
  }
  if k <= 1 {
    return Expr::List(vec![Expr::List(items.to_vec().into())].into());
  }
  if k >= n {
    return Expr::List(
      items
        .iter()
        .map(|e| Expr::List(vec![e.clone()].into()))
        .collect(),
    );
  }
  let strs: Vec<&str> = items
    .iter()
    .map(|e| match e {
      Expr::String(s) => s.as_str(),
      _ => "",
    })
    .collect();
  // Pairwise EditDistance.
  let dist =
    |i: usize, j: usize| -> u32 { edit_distance_str(strs[i], strs[j]) };
  // Each item starts in its own cluster (cluster id == initial item idx).
  let mut cluster_of: Vec<usize> = (0..n).collect();
  let mut active: std::collections::BTreeSet<usize> = (0..n).collect();
  // Repeatedly merge the two closest clusters until `k` remain.
  while active.len() > k {
    let mut best: Option<(u32, usize, usize)> = None;
    let act: Vec<usize> = active.iter().copied().collect();
    for i in 0..act.len() {
      for j in (i + 1)..act.len() {
        let ci = act[i];
        let cj = act[j];
        // Single-linkage: minimum pairwise distance between any items
        // currently labeled `ci` vs any items labeled `cj`.
        let mut min_d = u32::MAX;
        for p in 0..n {
          if cluster_of[p] != ci {
            continue;
          }
          for q in 0..n {
            if cluster_of[q] != cj {
              continue;
            }
            let d = dist(p, q);
            if d < min_d {
              min_d = d;
            }
          }
        }
        if best.is_none_or(|(d, _, _)| min_d < d) {
          best = Some((min_d, ci, cj));
        }
      }
    }
    let (_, ci, cj) = best.unwrap();
    // Merge cj into ci.
    for label in &mut cluster_of {
      if *label == cj {
        *label = ci;
      }
    }
    active.remove(&cj);
  }
  // Emit clusters in the order their first member appears in the input.
  let mut seen: std::collections::BTreeSet<usize> =
    std::collections::BTreeSet::new();
  let mut order: Vec<usize> = Vec::new();
  for i in 0..n {
    if seen.insert(cluster_of[i]) {
      order.push(cluster_of[i]);
    }
  }
  let groups: Vec<Expr> = order
    .into_iter()
    .map(|cid| {
      let members: Vec<Expr> = (0..n)
        .filter(|&i| cluster_of[i] == cid)
        .map(|i| items[i].clone())
        .collect();
      Expr::List(members.into())
    })
    .collect();
  Expr::List(groups.into())
}

/// Levenshtein distance between two byte-strings (ASCII fast path).
fn edit_distance_str(a: &str, b: &str) -> u32 {
  let a: Vec<char> = a.chars().collect();
  let b: Vec<char> = b.chars().collect();
  let (m, n) = (a.len(), b.len());
  if m == 0 {
    return n as u32;
  }
  if n == 0 {
    return m as u32;
  }
  let mut prev: Vec<u32> = (0..=n as u32).collect();
  let mut curr: Vec<u32> = vec![0; n + 1];
  for i in 1..=m {
    curr[0] = i as u32;
    for j in 1..=n {
      let cost = u32::from(a[i - 1] != b[j - 1]);
      curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
    }
    std::mem::swap(&mut prev, &mut curr);
  }
  prev[n]
}

fn find_clusters_with_k(list: &Expr, k: usize, raw_args: &[Expr]) -> Expr {
  let items = match list {
    Expr::List(items) => items.clone(),
    _ => {
      return unevaluated("FindClusters", raw_args);
    }
  };
  if items.is_empty() {
    return Expr::List(vec![].into());
  }
  if k == 1 {
    return Expr::List(vec![Expr::List(items)].into());
  }
  if k >= items.len() {
    // One element per cluster.
    return Expr::List(
      items
        .into_iter()
        .map(|e| Expr::List(vec![e].into()))
        .collect(),
    );
  }
  // Convert items to f64 for gap analysis. If any item isn't numeric,
  // try the string-input path via agglomerative clustering on
  // `EditDistance`.
  let mut values: Vec<f64> = Vec::with_capacity(items.len());
  let mut all_numeric = true;
  for item in &items {
    if let Some(v) = expr_to_f64(item) {
      values.push(v);
    } else {
      all_numeric = false;
      break;
    }
  }
  if !all_numeric {
    if items.iter().all(|e| matches!(e, Expr::String(_))) {
      return agglomerative_cluster_strings(&items, k);
    }
    return unevaluated("FindClusters", raw_args);
  }
  // Sort indices by value to find gaps in ascending value order.
  let n = values.len();
  let mut sort_idx: Vec<usize> = (0..n).collect();
  sort_idx.sort_by(|&a, &b| {
    values[a]
      .partial_cmp(&values[b])
      .unwrap_or(std::cmp::Ordering::Equal)
  });
  // Compute (gap, position-in-sorted) for each adjacent pair.
  let mut gaps: Vec<(f64, usize)> = (0..n - 1)
    .map(|i| (values[sort_idx[i + 1]] - values[sort_idx[i]], i))
    .collect();
  // Pick the (k-1) largest-gap positions.
  gaps
    .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
  let mut cut_positions: Vec<usize> =
    gaps.iter().take(k - 1).map(|(_, p)| *p).collect();
  cut_positions.sort_unstable();
  // Assign each input index a cluster label (1..=k) based on its
  // position in the sorted order and the cut positions. Lower-value
  // elements end up in cluster 1.
  let mut labels: Vec<usize> = vec![0; n];
  let mut cluster: usize = 1;
  let mut next_cut = 0usize;
  for (sorted_pos, &orig_idx) in sort_idx.iter().enumerate() {
    if next_cut < cut_positions.len() && sorted_pos > cut_positions[next_cut] {
      cluster += 1;
      next_cut += 1;
    }
    labels[orig_idx] = cluster;
  }
  // Group elements by cluster label, preserving input order.
  let mut groups: Vec<Vec<Expr>> = vec![Vec::new(); k];
  for (i, item) in items.iter().enumerate() {
    let c = labels[i];
    if c >= 1 && c <= k {
      groups[c - 1].push(item.clone());
    }
  }
  let result: Vec<Expr> = groups
    .into_iter()
    .filter(|g| !g.is_empty())
    .map(|v| Expr::List(v.into()))
    .collect();
  Expr::List(result.into())
}

/// `FindClusters[list]` — partition `list` into clusters, returning each
/// cluster as a sublist. Reuses `ClusteringComponents` to obtain a label
/// per element, then groups by label in cluster-id order.
///
/// Falls back to the unevaluated form for inputs that
/// `ClusteringComponents` can't label (e.g. non-numeric data or shapes
/// the underlying algorithm doesn't yet handle).
fn find_clusters_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  // Rule-style inputs: `{key -> val, ...}` and `keys -> vals` — cluster by
  // the *keys* and emit the matching values, ordered with the high-key
  // cluster first (matching wolframscript's
  // `FindClusters[{1->a, 2->b, 10->c}]` → `{{c}, {a, b}}`).
  if let Some((keys, vals)) = extract_rule_style_input(list) {
    return Ok(cluster_keys_emit_values(&keys, &vals, list));
  }
  let items = match list {
    Expr::List(items) => items.clone(),
    _ => {
      return Ok(call1("FindClusters", list.clone()));
    }
  };
  if items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  // Delegate the labeling step to ClusteringComponents.
  let components = clustering_components_ast(list)?;
  let labels = match &components {
    Expr::List(ls) if ls.len() == items.len() => ls.clone(),
    _ => {
      return Ok(call1("FindClusters", list.clone()));
    }
  };
  // Determine the highest cluster id; group elements by id, preserving
  // the input order within each group.
  let mut max_id: i128 = 0;
  for l in &labels {
    if let Expr::Integer(k) = l {
      if *k > max_id {
        max_id = *k;
      }
    } else {
      return Ok(call1("FindClusters", list.clone()));
    }
  }
  let n = max_id as usize;
  let mut groups: Vec<Vec<Expr>> = vec![Vec::new(); n];
  for (item, label) in items.iter().zip(labels.iter()) {
    if let Expr::Integer(k) = label
      && *k >= 1
      && (*k as usize) <= n
    {
      groups[(*k as usize) - 1].push(item.clone());
    }
  }
  // Drop empty clusters (defensive — shouldn't occur with valid labels).
  let result: Vec<Expr> = groups
    .into_iter()
    .filter(|g| !g.is_empty())
    .map(|v| Expr::List(v.into()))
    .collect();
  Ok(Expr::List(result.into()))
}
