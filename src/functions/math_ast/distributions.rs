use super::*;
use crate::evaluator::evaluate_expr_to_expr;

fn sqrt(a: Expr) -> Expr {
  make_sqrt(a)
}

fn factorial(a: Expr) -> Expr {
  call1("Factorial", a)
}

fn gamma(z: Expr) -> Expr {
  call1("Gamma", z)
}

fn e() -> Expr {
  const_expr("E")
}

fn pi() -> Expr {
  const_expr("Pi")
}

fn infinity() -> Expr {
  id_expr("Infinity")
}

fn neg_infinity() -> Expr {
  neg1(infinity())
}

fn indeterminate() -> Expr {
  id_expr("Indeterminate")
}

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn piecewise(pairs: Vec<(Expr, Expr)>, default: Expr) -> Expr {
  let cases = Expr::List(
    pairs
      .into_iter()
      .map(|(val, cond)| Expr::List(vec![val, cond].into()))
      .collect(),
  );
  call("Piecewise", vec![cases, default])
}

fn comparison(left: Expr, op: ComparisonOp, right: Expr) -> Expr {
  Expr::Comparison {
    operands: vec![left, right],
    operators: vec![op],
  }
}

fn comparison3(
  a: Expr,
  op1: ComparisonOp,
  b: Expr,
  op2: ComparisonOp,
  c: Expr,
) -> Expr {
  Expr::Comparison {
    operands: vec![a, b, c],
    operators: vec![op1, op2],
  }
}

fn eval(expr: &Expr) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(expr)
}

/// `ErlangDistribution[k, λ]` is identical to `GammaDistribution[k, 1/λ]`
/// (Erlang parameterizes by rate, Gamma by scale). Return the equivalent
/// Gamma parameters `{k, 1/λ}` so every distribution property reuses the Gamma
/// machinery and matches wolframscript.
pub fn erlang_gamma_dargs(
  dargs: &[Expr],
) -> Result<Vec<Expr>, InterpreterError> {
  let inv_lambda = eval(&div2(int(1), dargs[1].clone()))?;
  Ok(vec![dargs[0].clone(), inv_lambda])
}

/// PDF[dist, x] - Probability density function
/// PDF[dist] - Pure function form (returns unevaluated for now)
/// `posprm`: the parameter at (1-based) position `pos` of the distribution
/// `dist` is not positive.
pub(crate) fn emit_posprm(dist: &Expr, pos: usize) {
  emit_parameter_message(dist, "posprm", pos, "be positive");
}

/// `dist::tag: Parameter p at position pos in dist is expected to
/// requirement.`, the form of a distribution's parameter checks.
pub(crate) fn emit_parameter_message(
  dist: &Expr,
  tag: &str,
  pos: usize,
  requirement: &str,
) {
  let Expr::FunctionCall { name, args } = dist else {
    return;
  };
  let Some(arg) = args.get(pos - 1) else {
    return;
  };
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    crate::syntax::MessagePiece::Text(format!("{name}::{tag}: Parameter ")),
    crate::syntax::MessagePiece::Expr(arg),
    crate::syntax::MessagePiece::Text(format!(" at position {pos} in ")),
    crate::syntax::MessagePiece::Expr(dist),
    crate::syntax::MessagePiece::Text(format!(
      " is expected to {requirement}."
    )),
  ]));
}

/// `ReliabilityDistribution[formula, {{var1, dist1}, {var2, dist2}, …}]` is
/// the lifetime distribution of a coherent system whose Boolean structure
/// function `formula` is true exactly when the system is up, built from
/// independent components that are up (`vari` → `True`) until their own
/// failure time `disti`.
///
/// The system survival function at time `t` is a sum over the Boolean
/// assignments that make `formula` true of the product, over every
/// component, of its own survival function (component up) or CDF
/// (component down):
///   S(t) = Σ_{b: formula[b]} Π_i (SurvivalFunction[disti, t] if bi else
///          1 - SurvivalFunction[disti, t])
/// found by brute-force enumeration of the truth table — every real
/// Demonstration has only a handful of components. Returns `None` when the
/// spec doesn't parse or a component's own SurvivalFunction isn't
/// supported, so callers fall back to staying unevaluated.
pub(crate) fn reliability_distribution_survival(
  dargs: &[Expr],
  t: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  if dargs.len() != 2 {
    return Ok(None);
  }
  let Expr::List(pairs) = &dargs[1] else {
    return Ok(None);
  };
  let mut vars: Vec<Expr> = Vec::with_capacity(pairs.len());
  let mut sf: Vec<Expr> = Vec::with_capacity(pairs.len());
  let mut cdf: Vec<Expr> = Vec::with_capacity(pairs.len());
  for pair in pairs {
    let Expr::List(pv) = pair else {
      return Ok(None);
    };
    if pv.len() != 2 {
      return Ok(None);
    }
    let s = survival_function_ast(&[pv[1].clone(), t.clone()])?;
    if matches!(&s, Expr::FunctionCall { name, .. } if name == "SurvivalFunction")
    {
      // The component's own distribution isn't supported yet.
      return Ok(None);
    }
    let c = eval(&minus2(int(1), s.clone()))?;
    vars.push(pv[0].clone());
    sf.push(s);
    cdf.push(c);
  }
  let n = vars.len();
  if n == 0 || n > 16 {
    return Ok(None);
  }
  let formula = &dargs[0];
  let mut terms: Vec<Expr> = Vec::new();
  for mask in 0u32..(1u32 << n) {
    let rules: Vec<Expr> = (0..n)
      .map(|i| rule_expr(vars[i].clone(), bool_expr((mask >> i) & 1 == 1)))
      .collect();
    let substituted = call(
      "ReplaceAll",
      vec![formula.clone(), Expr::List(rules.into())],
    );
    let truth = eval(&substituted)?;
    if !matches!(&truth, Expr::Identifier(s) if s == "True") {
      continue;
    }
    let factors: Vec<Expr> = (0..n)
      .map(|i| {
        if (mask >> i) & 1 == 1 {
          sf[i].clone()
        } else {
          cdf[i].clone()
        }
      })
      .collect();
    terms.push(times(factors));
  }
  if terms.is_empty() {
    return Ok(Some(int(0)));
  }
  Ok(Some(eval(&plus(terms))?))
}

/// Whether `cond` is exactly `var >= 0`/`var > 0` (or the flipped `0 <=
/// var`/`0 < var`) — true throughout `[0, Infinity)`, the domain `Mean`
/// integrates a `ReliabilityDistribution`'s survival function over.
fn is_nonneg_condition(cond: &Expr, var_name: &str) -> bool {
  let Expr::Comparison {
    operands,
    operators,
  } = cond
  else {
    return false;
  };
  if operands.len() != 2 || operators.len() != 1 {
    return false;
  }
  let is_var = |e: &Expr| matches!(e, Expr::Identifier(n) if n == var_name);
  let is_zero = |e: &Expr| matches!(e, Expr::Integer(0));
  match operators[0] {
    ComparisonOp::GreaterEqual | ComparisonOp::Greater => {
      is_var(&operands[0]) && is_zero(&operands[1])
    }
    ComparisonOp::LessEqual | ComparisonOp::Less => {
      is_zero(&operands[0]) && is_var(&operands[1])
    }
    _ => false,
  }
}

/// Replace every single-piece `Piecewise[{{val, var >= 0}}, default]` (as
/// built by [`survival_function_ast`] for the common continuous
/// distributions) with its `val` branch. Safe only where `var` is already
/// known to range over `[0, Infinity)` — i.e. right before integrating a
/// `ReliabilityDistribution`'s survival function for `Mean`, which is
/// exactly that domain and would otherwise leave `Integrate` unable to see
/// through the condition.
pub(crate) fn strip_nonneg_piecewise(expr: &Expr, var_name: &str) -> Expr {
  if let Expr::FunctionCall { name, args } = expr {
    if name == "Piecewise"
      && args.len() == 2
      && let Expr::List(pieces) = &args[0]
      && pieces.len() == 1
      && let Expr::List(pair) = &pieces[0]
      && pair.len() == 2
      && is_nonneg_condition(&pair[1], var_name)
    {
      return strip_nonneg_piecewise(&pair[0], var_name);
    }
    let new_args: Vec<Expr> = args
      .iter()
      .map(|a| strip_nonneg_piecewise(a, var_name))
      .collect();
    return call(name, new_args);
  }
  expr.clone()
}

/// `E[T] = Integrate[S(t), {t, 0, Infinity}]` for a `ReliabilityDistribution`
/// built from `ExponentialDistribution` components, computed in closed form
/// rather than through the general `Integrate` machinery.
///
/// After `Expand`, `S(t)` (with its `t >= 0` `Piecewise` wrappers already
/// stripped — see [`strip_nonneg_piecewise`]) is a sum of terms, each of the
/// form `coefficient * E^(-λ t)` for some rate `λ` that is a sum of a subset
/// of the component rates. Each term integrates to `coefficient / λ`
/// directly: `Integrate[E^(-λ t), {t, 0, Infinity}] = 1/λ`, which holds for
/// every `λ` this notebook family produces (a positive combination of
/// positive failure rates) without needing `Integrate`'s own — and here
/// unavailable, since the rates are symbolic — positivity assumptions.
/// Returns `None` for any term that doesn't fit this shape, so the caller
/// can fall back to the general integrator.
pub(crate) fn reliability_mean_from_survival(
  s: &Expr,
  var: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let expanded = eval(&call1("Expand", s.clone()))?;
  let terms: Vec<Expr> = match &expanded {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().cloned().collect()
    }
    other => vec![other.clone()],
  };
  let mut contributions: Vec<Expr> = Vec::with_capacity(terms.len());
  for term in &terms {
    let factors: Vec<Expr> = match term {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().cloned().collect()
      }
      other => vec![other.clone()],
    };
    let mut exponent: Option<Expr> = None;
    let mut coef_factors: Vec<Expr> = Vec::new();
    for f in &factors {
      if let Expr::FunctionCall { name, args } = f
        && name == "Power"
        && args.len() == 2
        && matches!(&args[0], Expr::Identifier(b) if b == "E")
      {
        if exponent.is_some() {
          // Expand should already have combined same-base powers; a second
          // one means the shape isn't what this closed form expects.
          return Ok(None);
        }
        exponent = Some(args[1].clone());
      } else {
        coef_factors.push(f.clone());
      }
    }
    let Some(exponent) = exponent else {
      // No decay factor: this term is constant in t, and would integrate
      // to Infinity over [0, Infinity) — not a shape this closed form
      // (or a well-formed reliability survival function) produces.
      return Ok(None);
    };
    let slope = eval(&crate::functions::calculus_ast::d_ast(&[
      exponent.clone(),
      var.clone(),
    ])?)?;
    let residual = eval(&minus2(exponent, times2(slope.clone(), var.clone())))?;
    if !matches!(&residual, Expr::Integer(0)) {
      // Not purely linear (or has a nonzero constant term) in var.
      return Ok(None);
    }
    let lambda = eval(&neg1(slope))?;
    let coefficient = if coef_factors.is_empty() {
      int(1)
    } else {
      eval(&times(coef_factors))?
    };
    contributions.push(eval(&div2(coefficient, lambda))?);
  }
  Ok(Some(eval(&plus(contributions))?))
}

/// `E[T] = Integrate[S(t), {t, 0, Infinity}]` for a `ReliabilityDistribution`
/// whose components are all `ExponentialDistribution`s, computed directly
/// from the rates rather than through [`reliability_distribution_survival`]
/// and `Expand`, whose Power/Times canonicalization can group `E^(-r t)`
/// factors into a shape [`reliability_mean_from_survival`] doesn't
/// recognize.
///
/// For each satisfying truth assignment of the structure `formula`, the
/// survival term `Product_i (p_i if up else 1 - p_i)` (`p_i = E^(-r_i t)`)
/// is expanded by hand: every "down" component independently keeps its `1`
/// or contributes a signed `-p_i`. Every subterm produced this way is
/// `± E^(-(Σ r_i for i in some component subset) t)`; subterms are grouped
/// by that subset (as a bitmask) and their signs summed, so terms that
/// cancel across different assignments actually cancel. Each surviving
/// group with `coefficient ≠ 0` integrates to `coefficient / Σ r_i`.
/// Returns `None` when a component isn't `ExponentialDistribution`, the
/// system is too large, or a nonzero constant (rate-0) term survives —
/// meaning the integral diverges, which shouldn't happen for a coherent
/// structure but is checked rather than assumed.
pub(crate) fn reliability_distribution_mean_exponential(
  dargs: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  if dargs.len() != 2 {
    return Ok(None);
  }
  let Expr::List(pairs) = &dargs[1] else {
    return Ok(None);
  };
  let mut vars: Vec<Expr> = Vec::with_capacity(pairs.len());
  let mut rates: Vec<Expr> = Vec::with_capacity(pairs.len());
  for pair in pairs {
    let Expr::List(pv) = pair else {
      return Ok(None);
    };
    if pv.len() != 2 {
      return Ok(None);
    }
    let Expr::FunctionCall {
      name: dname,
      args: ddargs,
    } = &pv[1]
    else {
      return Ok(None);
    };
    if dname != "ExponentialDistribution" || ddargs.len() != 1 {
      return Ok(None);
    }
    vars.push(pv[0].clone());
    rates.push(ddargs[0].clone());
  }
  let n = vars.len();
  if n == 0 || n > 12 {
    return Ok(None);
  }
  let formula = &dargs[0];
  // net[component subset bitmask] = signed count of subterms whose
  // contributing components are exactly that subset.
  let mut net: std::collections::HashMap<u32, i64> =
    std::collections::HashMap::new();
  for b in 0u32..(1u32 << n) {
    let rules: Vec<Expr> = (0..n)
      .map(|i| rule_expr(vars[i].clone(), bool_expr((b >> i) & 1 == 1)))
      .collect();
    let substituted = call(
      "ReplaceAll",
      vec![formula.clone(), Expr::List(rules.into())],
    );
    let truth = eval(&substituted)?;
    if !matches!(&truth, Expr::Identifier(s) if s == "True") {
      continue;
    }
    let false_positions: Vec<usize> =
      (0..n).filter(|&i| (b >> i) & 1 == 0).collect();
    let m = false_positions.len();
    for t_mask in 0u32..(1u32 << m) {
      let mut group_mask = b;
      let mut sign_flips = 0u32;
      for (k, &pos) in false_positions.iter().enumerate() {
        if (t_mask >> k) & 1 == 1 {
          group_mask |= 1 << pos;
          sign_flips += 1;
        }
      }
      let sign: i64 = if sign_flips.is_multiple_of(2) { 1 } else { -1 };
      *net.entry(group_mask).or_insert(0) += sign;
    }
  }
  let mut contributions: Vec<Expr> = Vec::new();
  for (mask, coeff) in &net {
    if *coeff == 0 {
      continue;
    }
    if *mask == 0 {
      // A nonzero constant term never decays: the integral diverges.
      return Ok(None);
    }
    let rate_terms: Vec<Expr> = (0..n)
      .filter(|&i| (mask >> i) & 1 == 1)
      .map(|i| rates[i].clone())
      .collect();
    let lambda = eval(&plus(rate_terms))?;
    contributions.push(eval(&div2(int(*coeff as i128), lambda))?);
  }
  Ok(Some(eval(&plus(contributions))?))
}

/// The density `-S'` of a survival function `S` from its derivative `S'`.
/// For a piecewise `S` the derivative is `Indeterminate` at the breakpoints,
/// where the density is `0` as everywhere outside its pieces, and the pieces
/// where it is `0` anyway are dropped — `Piecewise[{{0, t < 0}, {-3/E^(3
/// t), t > 0}}, Indeterminate]` gives `Piecewise[{{3/E^(3 t), t > 0}}, 0]`,
/// as wolframscript gives the PDF of a `ReliabilityDistribution`.
fn density_from_derivative(
  deriv: Expr,
  time: &Expr,
) -> Result<Expr, InterpreterError> {
  if let Expr::FunctionCall { name, args } = &deriv
    && name == "Piecewise"
    && args.len() == 2
    && let Expr::List(pieces) = &args[0]
  {
    let mut kept = Vec::with_capacity(pieces.len());
    for piece in pieces {
      let Expr::List(pair) = piece else {
        return eval(&neg1(deriv.clone()));
      };
      if pair.len() != 2 {
        return eval(&neg1(deriv.clone()));
      }
      // A piece on a single point (`t == 0`) carries no density.
      let is_point = matches!(&pair[1], Expr::Comparison { operators, .. }
        if operators.iter().all(|o| matches!(o, ComparisonOp::Equal)));
      let value = eval(&neg1(pair[0].clone()))?;
      if !is_point && !matches!(value, Expr::Integer(0)) {
        kept.push(Expr::List(vec![value, pair[1].clone()].into()));
      }
    }
    let default = match &args[1] {
      Expr::Identifier(s) if s == "Indeterminate" => int(0),
      other => eval(&neg1(other.clone()))?,
    };
    // Where `S` is smooth at the origin its derivative vanishes up to there
    // and is the default beyond.
    if kept.is_empty() && !matches!(default, Expr::Integer(0)) {
      let after = Expr::Comparison {
        operands: vec![time.clone(), int(0)],
        operators: vec![ComparisonOp::Greater],
      };
      let piece = Expr::List(vec![default, after].into());
      return eval(&call(
        "Piecewise",
        vec![Expr::List(vec![piece].into()), int(0)],
      ));
    }
    return eval(&call("Piecewise", vec![Expr::List(kept.into()), default]));
  }
  eval(&neg1(deriv))
}

/// Hazard function of a `ReliabilityDistribution` at `x`: `-S'(x)/S(x)` on
/// each piece of its survival function `S`, taken piece by piece so the
/// value at a breakpoint is the one of the piece that holds there (the
/// hazard of a series system of exponential components is their total rate
/// from `t = 0` on). `None` when the survival function is not known.
fn reliability_distribution_hazard(
  dargs: &[Expr],
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let dummy_name = "$WoxiReliabilityT$";
  let dummy = id_expr(dummy_name);
  let Some(s) = reliability_distribution_survival(dargs, &dummy)? else {
    return Ok(None);
  };
  // One piecewise function rather than a combination of the components'.
  let s = eval(&call1("PiecewiseExpand", s))?;
  let ratio = |s: &Expr| -> Result<Expr, InterpreterError> {
    let deriv =
      crate::functions::calculus_ast::d_ast(&[s.clone(), dummy.clone()])?;
    eval(&div2(neg1(deriv), s.clone()))
  };
  let hazard = match &s {
    Expr::FunctionCall { name, args }
      if name == "Piecewise"
        && args.len() == 2
        && matches!(&args[0], Expr::List(_)) =>
    {
      let Expr::List(pieces) = &args[0] else {
        unreachable!()
      };
      let mut out = Vec::with_capacity(pieces.len());
      for piece in pieces {
        let Expr::List(pair) = piece else {
          return Ok(None);
        };
        if pair.len() != 2 {
          return Ok(None);
        }
        let h = ratio(&pair[0])?;
        if !matches!(h, Expr::Integer(0)) {
          out.push(Expr::List(vec![h, pair[1].clone()].into()));
        }
      }
      eval(&call(
        "Piecewise",
        vec![Expr::List(out.into()), ratio(&args[1])?],
      ))?
    }
    other => ratio(other)?,
  };
  Ok(Some(eval(&crate::syntax::substitute_variable(
    &hazard, dummy_name, x,
  ))?))
}

/// PDF of a `ReliabilityDistribution` at `x`: `-d/dx S(x)`, where `S` is its
/// survival function. Differentiates against `x` directly when it is
/// already a bare variable, otherwise against a fresh dummy so `D` has
/// something to differentiate against, then substitutes `x` back in.
fn reliability_distribution_pdf(
  dargs: &[Expr],
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let is_var = matches!(x, Expr::Identifier(_));
  let dummy = if is_var {
    x.clone()
  } else {
    id_expr("$WoxiReliabilityT$")
  };
  let Some(s) = reliability_distribution_survival(dargs, &dummy)? else {
    return Ok(None);
  };
  // One piecewise function rather than a combination of the components'.
  let s = eval(&call1("PiecewiseExpand", s))?;
  let deriv = crate::functions::calculus_ast::d_ast(&[s, dummy.clone()])?;
  let pdf = density_from_derivative(deriv, &dummy)?;
  if is_var {
    Ok(Some(pdf))
  } else {
    let Expr::Identifier(dummy_name) = &dummy else {
      unreachable!()
    };
    Ok(Some(eval(&crate::syntax::substitute_variable(
      &pdf, dummy_name, x,
    ))?))
  }
}

/// Distributions on the integers.
const INTEGER_DISTRIBUTIONS: &[&str] = &[
  "BernoulliDistribution",
  "BetaBinomialDistribution",
  "BetaNegativeBinomialDistribution",
  "BinomialDistribution",
  "BorelTannerDistribution",
  "DiscreteUniformDistribution",
  "GeometricDistribution",
  "HypergeometricDistribution",
  "LogSeriesDistribution",
  "NegativeBinomialDistribution",
  "PascalDistribution",
  "PoissonConsulDistribution",
  "PoissonDistribution",
  "PolyaAeppliDistribution",
  "SkellamDistribution",
  "WaringYuleDistribution",
  "ZipfDistribution",
];

/// Is `x` a number that is no integer?
fn is_fractional_number(x: &Expr) -> bool {
  !matches!(x, Expr::Integer(_) | Expr::BigInteger(_))
    && try_eval_to_f64(x).is_some_and(|v| v.is_finite() && v.fract() != 0.0)
}

pub fn pdf_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  at_compound_point("PDF", pdf_ast_at_point, args)
}

fn pdf_ast_at_point(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let [Expr::FunctionCall { name, .. }, x] = args
    && INTEGER_DISTRIBUTIONS.contains(&name.as_str())
    && is_fractional_number(x)
  {
    return Ok(int(0));
  }
  if let [dist, x] = args
    && let Some(value) =
      crate::functions::math_ast::process_slices::probability(dist, x, false)
  {
    return Ok(value);
  }
  // The factors of a density can leave the machine range where the density
  // itself is an ordinary number (`x^999 E^-x/999!` at 1000), so a machine
  // value of zero or none is taken again from the exact parameters.
  if let [Expr::FunctionCall { args: params, .. }, x] = args
    && params.iter().chain([x]).any(|e| matches!(e, Expr::Real(_)))
    && params.iter().chain([x]).all(|e| {
      matches!(e, Expr::Integer(_))
        || matches!(e, Expr::Real(f) if f.is_finite())
        || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
    })
  {
    match crate::quietly(|| pdf_ast_direct(args)) {
      Ok(value @ Expr::Real(v)) if v.is_finite() && v != 0.0 => {
        return Ok(value);
      }
      Ok(Expr::Real(_)) => {
        let exact = crate::quietly(|| {
          let exact = args
            .iter()
            .map(crate::functions::math_ast::numerical::set_precision_exact)
            .collect::<Vec<_>>();
          let density = pdf_ast_direct(&exact).ok()?;
          let value = crate::functions::math_ast::numerical::n_eval_arbitrary(
            &density, 30.0,
          )
          .ok()?;
          crate::functions::math_ast::try_eval_to_f64(&value)
        });
        if let Some(v) = exact
          && v.is_normal()
        {
          return Ok(Expr::Real(v));
        }
      }
      _ => {}
    }
  }
  pdf_ast_direct(args)
}

fn pdf_ast_direct(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "PDF expects 1 or 2 arguments".into(),
    ));
  }

  if args.len() == 1 {
    return distribution_operator_form("PDF", &args[0], pdf_ast);
  }

  let dist = &args[0];
  if let Expr::FunctionCall { name, args: params } = dist
    && let Some(found) =
      super::derived_distributions::derived_density(name, params, &args[1])
  {
    return Ok(found);
  }

  if let Some(r) =
    crate::functions::math_ast::categorical::categorical_pdf(dist, &args[1])
  {
    return r;
  }

  // PDF[DiscreteMarkovProcess[...][t], x] — the state distribution after
  // t steps, as a Boole sum.
  if args.len() == 2
    && let Expr::CurriedCall { func, args: targs } = dist
    && let Expr::FunctionCall { name, args: dargs } = func.as_ref()
    && targs.len() == 1
  {
    if name == "DiscreteMarkovProcess" {
      return dmp_step_pdf(dargs, &targs[0], &args[1])
        .map(|r| r.unwrap_or_else(|| unevaluated("PDF", args)));
    }
    if let Some(slice) = process_slice_distribution(name, dargs, &targs[0]) {
      return pdf_ast(&[slice, args[1].clone()]);
    }
  }

  // Extract distribution name and parameters
  let (dist_name, dargs) = match dist {
    Expr::FunctionCall { name, args: dargs } => {
      (name.as_str(), dargs.as_slice())
    }
    _ => {
      return Ok(unevaluated("PDF", args));
    }
  };
  if let Some(r) =
    crate::functions::math_ast::extended_distributions::extended_property(
      "PDF",
      dist_name,
      dargs,
      Some(&args[1]),
    )
  {
    return r;
  }
  if let Some(r) =
    crate::functions::math_ast::numeric_distributions::numeric_distribution_property(
      "PDF", dist_name, dargs, &args[1],
    )
  {
    return r;
  }

  // PDF[StationaryDistribution[DiscreteMarkovProcess[...]], x].
  if dist_name == "StationaryDistribution"
    && args.len() == 2
    && dargs.len() == 1
    && let Expr::FunctionCall { name, args: mp } = &dargs[0]
    && name == "DiscreteMarkovProcess"
  {
    return dmp_stationary_pdf(mp, &args[1])
      .map(|r| r.unwrap_or_else(|| unevaluated("PDF", args)));
  }

  if args.len() == 1 {
    // PDF[dist] - return unevaluated for now
    return Ok(unevaluated("PDF", args));
  }

  if dist_name == "SmoothKernelDistribution" {
    return Ok(
      smooth_kernel_value(dargs, &args[1], false)
        .unwrap_or_else(|| unevaluated("PDF", args)),
    );
  }

  // PDF of a ReliabilityDistribution is -d/dx of its own survival function.
  if dist_name == "ReliabilityDistribution"
    && let Some(value) = reliability_distribution_pdf(dargs, &args[1])?
  {
    return Ok(value);
  }

  // A truncated distribution renormalizes its base density over the kept
  // interval, and is zero outside it.
  if dist_name == "TruncatedDistribution"
    && let Some(value) = truncated_distribution_value("PDF", dist, &args[1])?
  {
    return Ok(value);
  }

  // PDF[MixtureDistribution[{w1, …}, {d1, …}], x] is the weight-normalized sum
  // of the component PDFs: Σ w_i PDF[d_i, x] / Σ w_i.
  if dist_name == "MixtureDistribution" && dargs.len() == 2 {
    let x = args[1].clone();
    return mixture_weighted_component_quantity(dargs, |d| {
      pdf_ast(&[d.clone(), x.clone()])
    })?
    .map_or_else(
      || Ok(unevaluated("PDF", args)),
      |density| {
        if crate::functions::math_ast::expr_contains_head(&density, "Piecewise")
          && matches!(x, Expr::Identifier(_))
        {
          crate::evaluator::evaluate_function_call_ast(
            "PiecewiseExpand",
            &[density],
          )
        } else {
          Ok(density)
        }
      },
    );
  }

  // ErlangDistribution[k, λ] == GammaDistribution[k, 1/λ]
  if dist_name == "ErlangDistribution" && dargs.len() == 2 {
    let gamma = call("GammaDistribution", erlang_gamma_dargs(dargs)?);
    return pdf_ast(&[gamma, args[1].clone()]);
  }

  if let Some(sides) = uniform_box(dist_name, dargs) {
    return uniform_box_value(&sides, &args[1], false)
      .unwrap_or_else(|| Ok(unevaluated("PDF", args)));
  }

  // Thread a univariate PDF over a list of points (discrete PDFs otherwise leak
  // the list into a Piecewise condition). Multivariate distributions take a
  // list as a single point, so they are excluded.
  if let Expr::List(xs) = &args[1]
    && !is_multivariate_distribution(dist_name)
  {
    let results: Result<Vec<Expr>, InterpreterError> = xs
      .iter()
      .map(|xi| pdf_ast(&[args[0].clone(), xi.clone()]))
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  let x = args[1].clone();

  match dist_name {
    "ProbabilityDistribution" => pdf_probability_distribution(dargs, x),
    "NormalDistribution" => pdf_normal(dargs, x),
    "MultinormalDistribution" => pdf_multinormal(dargs, &x),
    "ProductDistribution" => {
      if let Some(density) = product_density_at_reals(dargs, &x)? {
        return Ok(density);
      }
      let density = pdf_product_distribution(dargs, &x);
      // At a point with numbers in it the pieces fold.
      let at_numbers = matches!(&x, Expr::List(vs)
        if vs.iter().any(|v| try_eval_to_f64(v).is_some()));
      if at_numbers
        && !matches!(&density, Expr::FunctionCall { name, .. } if name == "PDF")
      {
        eval(&density)
      } else {
        Ok(density)
      }
    }
    "DataDistribution" => match histogram_pdf_cdf(dargs, &x, false)
      .or_else(|| kernel_mixture_pdf_cdf(dargs, &x, false))
      .or_else(|| data_distribution_pdf_cdf(dargs, &x, false).map(Ok))
    {
      Some(v) => v,
      None => Ok(call("PDF", vec![unevaluated("DataDistribution", dargs), x])),
    },
    "UniformDistribution" => pdf_uniform(dargs, x),
    "UniformSumDistribution" => pdf_uniform_sum(dargs, x),
    "BetaBinomialDistribution" => pdf_beta_binomial(dargs, x),
    "BetaPrimeDistribution" => pdf_beta_prime(dargs, x),
    "NoncentralChiSquareDistribution" => pdf_noncentral_chi_square(dargs, x),
    "ExponentialPowerDistribution" => pdf_exponential_power(dargs, x),
    "RiceDistribution" => pdf_rice(dargs, x),
    "MinStableDistribution" => pdf_min_stable(dargs, x),
    "MaxStableDistribution" => pdf_max_stable(dargs, x),
    "TriangularDistribution" => pdf_triangular(dargs, x),
    "MaxwellDistribution" => pdf_maxwell(dargs, x),
    "BirnbaumSaundersDistribution" => pdf_birnbaum_saunders(dargs, x),
    "LevyDistribution" => pdf_levy(dargs, x),
    "LindleyDistribution" => pdf_lindley(dargs, x),
    "WignerSemicircleDistribution" => pdf_wigner_semicircle(dargs, x),
    "MarchenkoPasturDistribution" => pdf_marchenko_pastur(dargs, x),
    "SechDistribution" => pdf_sech(dargs, x),
    "MoyalDistribution" => pdf_moyal(dargs, x),
    "BorelTannerDistribution" => pdf_borel_tanner(dargs, x),
    "BenktanderGibratDistribution" => pdf_benktander_gibrat(dargs, x),
    "GumbelDistribution" => pdf_gumbel(dargs, x),
    "SkewNormalDistribution" => pdf_skew_normal(dargs, x),
    "ZipfDistribution" => pdf_zipf(dargs, x),
    "BenfordDistribution" => pdf_benford(dargs, x),
    "BenktanderWeibullDistribution" => pdf_benktander_weibull(dargs, x),
    "ExponentialDistribution" => pdf_exponential(dargs, x),
    "PoissonDistribution" => pdf_poisson(dargs, x),
    "PoissonConsulDistribution" => pdf_poisson_consul(dargs, &x),
    "MeixnerDistribution" => pdf_meixner(dargs, x),
    "LogGammaDistribution" => pdf_loggamma(dargs, x),
    "ExpGammaDistribution" if dargs.len() == 3 => {
      Ok(crate::functions::primitive_rules::form(
        "E^(-E^((x$ - m$)/t$) + k$ (x$ - m$)/t$)/(t$ Gamma[k$])",
        &[
          ("k$", &dargs[0]),
          ("t$", &dargs[1]),
          ("m$", &dargs[2]),
          ("x$", &x),
        ],
      ))
    }
    "SkellamDistribution" => pdf_skellam(dargs, x),
    "HypoexponentialDistribution" => pdf_hypoexponential(dargs, x),
    "CoxianDistribution" => pdf_coxian(dargs, x),
    "HyperexponentialDistribution" => pdf_hyperexponential(dargs, x),
    "VonMisesDistribution" => pdf_vonmises(dargs, x),
    "BeniniDistribution" => pdf_benini(dargs, x),
    "HotellingTSquareDistribution" => pdf_hotelling(dargs, x),
    "TukeyLambdaDistribution" => tukey_lambda_pdf_cdf(dargs, x, true),
    "TsallisQGaussianDistribution" => tsallis_qgaussian_pdf(dargs, x),
    "VarianceGammaDistribution" => variance_gamma_pdf(dargs, x),
    "HoytDistribution" => hoyt_pdf(dargs, x),
    "FailureDistribution" => pdf_failure_distribution(dargs, x),
    "FirstPassageTimeDistribution" => pdf_first_passage(dargs, x),
    "BernoulliDistribution" => pdf_bernoulli(dargs, x),
    "BinomialDistribution" => pdf_binomial(dargs, x),
    "HypergeometricDistribution" => pdf_hypergeometric(dargs, x),
    "FisherHypergeometricDistribution" => Ok(
      pdf_fisher_hypergeometric(dargs, &x)
        .unwrap_or_else(|| unevaluated("PDF", args)),
    ),
    "BinormalDistribution" => pdf_binormal(dargs, x),
    "InverseGammaDistribution" => pdf_inverse_gamma(dargs, x),
    "GammaDistribution" => pdf_gamma(dargs, x),
    "BetaDistribution" => pdf_beta(dargs, x),
    "KumaraswamyDistribution" => pdf_kumaraswamy(dargs, x),
    "BatesDistribution" => Ok(
      bates_piecewise(dargs, &x, false)
        .unwrap_or_else(|| unevaluated("PDF", args)),
    ),
    "KDistribution" => Ok(
      k_distribution(dargs, Some(x), false)
        .unwrap_or_else(|| unevaluated("PDF", args)),
    ),
    "DavisDistribution" => {
      Ok(davis_pdf(dargs, x).unwrap_or_else(|| unevaluated("PDF", args)))
    }
    "FisherZDistribution" => {
      Ok(fisher_z(dargs, x, false).unwrap_or_else(|| unevaluated("PDF", args)))
    }
    "PowerDistribution" => pdf_power(dargs, x),
    "PERTDistribution" => pdf_pert(dargs, x),
    "StudentTDistribution" => pdf_student_t(dargs, x),
    "NoncentralStudentTDistribution" => Ok(pdf_noncentral_student_t(dargs, x)),
    "LogNormalDistribution" => pdf_lognormal(dargs, x),
    "ChiSquareDistribution" => pdf_chi_square(dargs, x),
    "ParetoDistribution" => pdf_pareto(dargs, x),
    "WeibullDistribution" => pdf_weibull(dargs, x),
    "GeometricDistribution" => pdf_geometric(dargs, x),
    "LogSeriesDistribution" => pdf_log_series(dargs, x),
    "NakagamiDistribution" => pdf_nakagami(dargs, x),
    "LogLogisticDistribution" => pdf_log_logistic(dargs, x),
    "CauchyDistribution" => pdf_cauchy(dargs, x),
    "DiscreteUniformDistribution" => pdf_discrete_uniform(dargs, &x),
    "LaplaceDistribution" => pdf_laplace(dargs, x),
    "RayleighDistribution" => pdf_rayleigh(dargs, x),
    "MultinomialDistribution" => pdf_multinomial(dargs, &x),
    "NegativeMultinomialDistribution" => pdf_negative_multinomial(dargs, x),
    "DirichletDistribution" => pdf_dirichlet(dargs, x),
    "NegativeBinomialDistribution" => pdf_negative_binomial(dargs, x),
    "MultivariatePoissonDistribution" => pdf_multivariate_poisson(dargs, x),
    "MultivariateTDistribution" => pdf_multivariate_t(dargs, &x),
    "MultivariateHypergeometricDistribution" => {
      pdf_multivariate_hypergeometric(dargs, &x)
    }
    "HalfNormalDistribution" => pdf_half_normal(dargs, x),
    "ChiDistribution" => pdf_chi(dargs, x),
    "LogisticDistribution" => pdf_logistic(dargs, x),
    "InverseChiSquareDistribution" => pdf_inverse_chi_square(dargs, x),
    "FrechetDistribution" => pdf_frechet(dargs, x),
    "ExtremeValueDistribution" => pdf_extreme_value(dargs, x),
    "GompertzMakehamDistribution" => pdf_gompertz_makeham(dargs, x),
    "InverseGaussianDistribution" => pdf_inverse_gaussian(dargs, x),
    "StableDistribution" => pdf_stable(dargs, x),
    "ArcSinDistribution" => pdf_arcsin(dargs, x),
    "PascalDistribution" => pdf_pascal(dargs, x),
    "DagumDistribution" => pdf_dagum(dargs, x),
    "SinghMaddalaDistribution" => pdf_singh_maddala(dargs, x),
    "HyperbolicDistribution" => pdf_hyperbolic(dargs, x),
    "NoncentralFRatioDistribution" => pdf_noncentral_f(dargs, x),
    "FRatioDistribution" => pdf_f_ratio(dargs, x),
    "WaringYuleDistribution" => pdf_waring_yule(dargs, x),
    "BetaNegativeBinomialDistribution" if dargs.len() == 3 => {
      pdf_beta_negative_binomial(dargs, x)
    }
    "PolyaAeppliDistribution" if dargs.len() == 2 => pdf_polya_aeppli(dargs, x),
    "JohnsonDistribution" => pdf_johnson(dargs, x),
    _ => Ok(unevaluated("PDF", args)),
  }
}

/// The components of a joint distribution of independent variables, each with
/// its coordinate of `x`.
fn components_at_point(
  distribution: &Expr,
  x: &Expr,
) -> Option<Vec<(Expr, Expr)>> {
  let (Expr::FunctionCall { name, args }, Expr::List(point)) =
    (distribution, x)
  else {
    return None;
  };
  let components: Vec<Expr> = match (name.as_str(), args.as_slice()) {
    ("ProductDistribution", _) => independent_components(distribution)?,
    ("MultinormalDistribution", [Expr::List(means), Expr::List(rows)])
      if means.len() == rows.len()
        && matrix_symmetric_positive_definite(rows) != Some(false) =>
    {
      let mut components = Vec::with_capacity(rows.len());
      for (i, (mean, row)) in means.iter().zip(rows).enumerate() {
        let Expr::List(row) = row else {
          return None;
        };
        if row.len() != rows.len()
          || !row
            .iter()
            .enumerate()
            .all(|(j, c)| i == j || is_expr_zero(c))
        {
          return None;
        }
        let deviation = eval(&call1("Sqrt", row[i].clone())).ok()?;
        components
          .push(call("NormalDistribution", vec![mean.clone(), deviation]));
      }
      components
    }
    _ => return None,
  };
  (components.len() == point.len() && !components.is_empty())
    .then(|| components.into_iter().zip(point.iter().cloned()).collect())
}

/// `SurvivalFunction[dist, x] = 1 - CDF[dist, x]`.
pub fn survival_function_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "SurvivalFunction expects 1 or 2 arguments".into(),
    ));
  }
  if args.len() == 1 {
    return distribution_operator_form(
      "SurvivalFunction",
      &args[0],
      survival_function_ast,
    );
  }
  if let Some(parts) = components_at_point(&args[0], &args[1]) {
    let factors = parts
      .iter()
      .map(|(component, x)| {
        survival_function_ast(&[component.clone(), x.clone()])
      })
      .collect::<Result<Vec<_>, _>>()?;
    let closed = !factors.iter().any(|f| {
      matches!(f, Expr::FunctionCall { name, .. }
        if name == "SurvivalFunction" || name == "Piecewise")
    });
    return if closed {
      eval(&times(factors))
    } else {
      Ok(unevaluated("SurvivalFunction", args))
    };
  }
  // At each of several points.
  if let (Expr::FunctionCall { name, .. }, Expr::List(points)) =
    (&args[0], &args[1])
    && name == "PoissonDistribution"
  {
    let values = points
      .iter()
      .map(|x| survival_function_ast(&[args[0].clone(), x.clone()]))
      .collect::<Result<Vec<_>, _>>()?;
    return Ok(Expr::List(values.into()));
  }
  if let Some(beta) = one_component_dirichlet(args) {
    return survival_function_ast(&beta);
  }
  if let Some(value) = joint_survival(&args[0], &args[1])? {
    return Ok(value);
  }
  // wolframscript has no survivors below the range of this one.
  if matches!(&args[0], Expr::FunctionCall { name, .. }
    if name == "HyperexponentialDistribution")
    && try_eval_to_f64(&args[1]).is_some_and(|x| x < 0.0)
  {
    return Ok(int(0));
  }
  // FailureDistribution has its own survival shape:
  // Piecewise[{{1, t < 0}}, 1 - cdfvalue] (wolframscript-verified).
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "FailureDistribution"
  {
    if let Some((value, _)) = failure_distribution_cdf_value(dargs, &args[1])? {
      let complement = plus(vec![int(1), neg(value)]);
      let below = comparison(args[1].clone(), ComparisonOp::Less, int(0));
      return eval(&piecewise(vec![(int(1), below)], complement));
    }
    return Ok(unevaluated("SurvivalFunction", args));
  }
  // ReliabilityDistribution's survival function is computed directly from
  // its component survival functions rather than via CDF (see
  // `reliability_distribution_survival`).
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "ReliabilityDistribution"
  {
    return Ok(
      reliability_distribution_survival(dargs, &args[1])?
        .unwrap_or_else(|| unevaluated("SurvivalFunction", args)),
    );
  }
  if let Some((_, above)) = empirical_weights(&args[0], &args[1])?
    && matches!(above, Expr::Integer(0))
  {
    return Ok(above);
  }

  // With machine numbers, `1 - CDF` rounds to 0 deep in the upper tail.
  // Build the survival function symbolically against a dummy variable —
  // where the complement is rewritten into the upper-tail closed form
  // (`Erfc`, `GammaRegularized[a, z]`, `BetaRegularized`, `E^u`) — and
  // substitute the point into that.
  if contains_inexact_real(&args[0]) || contains_inexact_real(&args[1]) {
    let x = &args[1];
    let numeric_point = !matches!(x, Expr::Identifier(_))
      && try_eval_to_f64(x).is_some_and(f64::is_finite);
    if numeric_point {
      let dummy_name = "$WoxiSurvivalX$";
      let dummy = id_expr(dummy_name);
      let sym = survival_function_ast(&[args[0].clone(), dummy])?;
      let is_closed_form = !expr_contains_head(&sym, "CDF")
        && !expr_contains_head(&sym, "SurvivalFunction")
        && crate::functions::polynomial_ast::expr_mentions_symbol(
          &sym, dummy_name,
        );
      if is_closed_form {
        let value =
          eval(&crate::syntax::substitute_variable(&sym, dummy_name, x))?;
        if matches!(value, Expr::Real(_)) {
          return Ok(value);
        }
      }
    }
  }

  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "LogLogisticDistribution"
    && let [g, s] = &dargs[..]
  {
    let x = &args[1];
    let value = pow2(
      plus2(int(1), pow2(div2(x.clone(), s.clone()), g.clone())),
      int(-1),
    );
    return eval(&call(
      "Piecewise",
      vec![
        Expr::List(
          vec![Expr::List(
            vec![
              value,
              Expr::Comparison {
                operands: vec![x.clone(), int(0)],
                operators: vec![ComparisonOp::Greater],
              },
            ]
            .into(),
          )]
          .into(),
        ),
        int(1),
      ],
    ));
  }

  // `SurvivalFunction[PoissonDistribution[m], n]` stays the regularized gamma
  // function, also where that could be written out.
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "PoissonDistribution"
    && let [m] = &dargs[..]
    && !contains_inexact_real(m)
    && crate::functions::predicate_ast::is_numeric_q(m)
    && let Some(x) = try_eval_to_f64(&args[1]).filter(|x| *x >= 1.0)
  {
    return Ok(call(
      "GammaRegularized",
      vec![int(x.floor() as i128 + 1), int(0), m.clone()],
    ));
  }

  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "ParetoDistribution"
    && let [k, a] | [k, a, _] = &dargs[..]
  {
    let x = &args[1];
    let (scaled, start, op) = match dargs.get(2) {
      Some(m) => (
        plus2(int(1), div2(minus2(x.clone(), m.clone()), k.clone())),
        m,
        ComparisonOp::Greater,
      ),
      None => (div2(x.clone(), k.clone()), k, ComparisonOp::GreaterEqual),
    };
    let value = pow2(scaled, neg(a.clone()));
    return eval(&piecewise(
      vec![(value, comparison(x.clone(), op, start.clone()))],
      int(1),
    ));
  }

  // Student's t is symmetric: its survival function is the CDF of the
  // mirrored distribution at the mirrored point.
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "StudentTDistribution"
    && matches!(dargs.len(), 1 | 3)
    && (matches!(&args[1], Expr::Identifier(_))
      || dargs.len() == 1
        && crate::functions::predicate_ast::is_numeric_q(&args[1])
        && !contains_inexact_real(&args[1])
        && !contains_inexact_real(&args[0]))
  {
    let mut mirrored = dargs.to_vec();
    if mirrored.len() == 3 {
      mirrored[0] = eval(&neg(mirrored[0].clone()))?;
    }
    return cdf_student_t(&mirrored, eval(&neg(args[1].clone()))?);
  }

  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "JohnsonDistribution"
    && let Some(survival) = survival_johnson(dargs, &args[1])?
  {
    return Ok(survival);
  }

  // At a number the sum over the rest (and nothing below the range).
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "LogSeriesDistribution"
    && let [p] = &dargs[..]
    && let (Some(x), Some(value)) =
      (try_eval_to_f64(&args[1]), try_eval_to_f64(p))
    && (0.0..1.0).contains(&value)
  {
    return if x < 1.0 {
      Ok(int(0))
    } else {
      let first = plus2(int(1), call1("Floor", args[1].clone()));
      let rest = call("Beta", vec![p.clone(), first, int(0)]);
      let all = call1("Log", minus2(int(1), p.clone()));
      eval(&neg(div2(rest, all)))
    };
  }

  let cdf = cdf_ast(args)?;
  if matches!(&cdf, Expr::FunctionCall { name, .. } if name == "CDF") {
    return Ok(unevaluated("SurvivalFunction", args));
  }

  // A Piecewise CDF complements piece by piece (with the pieces folded
  // individually — evaluating the assembled Piecewise would mangle the
  // exponentials), matching wolframscript's
  // Piecewise[{{E^(-(a*x)), x >= 0}}, 1] instead of 1 - Piecewise[...].
  if let Expr::FunctionCall { name, args: pargs } = &cdf
    && name == "Piecewise"
    && !pargs.is_empty()
    && let Expr::List(pieces) = &pargs[0]
  {
    let mut new_pieces: Vec<Expr> = Vec::with_capacity(pieces.len());
    let mut all_pairs = true;
    for piece in pieces {
      if let Expr::List(pair) = piece
        && pair.len() == 2
      {
        let val = match uniform_sum_count(&args[0]) {
          // Half the sum of 1 and what is left of twice the distribution
          // function, over a common denominator.
          Some(n) if !matches!(&pair[0], Expr::Integer(_)) => {
            let factorial = int((1..=n).product::<i128>() * 2);
            let doubled = eval(&call1(
              "Expand",
              times2(
                minus2(div2(int(1), int(2)), pair[0].clone()),
                factorial.clone(),
              ),
            ))?;
            plus2(make_rational(1, 2), div2(doubled, factorial))
          }
          _ => complement_cdf_value(&pair[0])?,
        };
        new_pieces.push(Expr::List(vec![val, pair[1].clone()].into()));
      } else {
        all_pairs = false;
        break;
      }
    }
    if all_pairs {
      let default = pargs.get(1).cloned().unwrap_or(int(0));
      if let Some(result) =
        survival_with_zero_default(&args[0], &args[1], &new_pieces, &default)?
      {
        return Ok(result);
      }
      let new_default = if matches!(&args[0], Expr::FunctionCall { name, .. }
        if name == "HyperexponentialDistribution")
      {
        int(0)
      } else if matches!(&args[0], Expr::FunctionCall { name, .. }
        if name == "CoxianDistribution")
      {
        int(1)
      } else {
        complement_cdf_value(&default)?
      };
      return Ok(call(
        "Piecewise",
        vec![Expr::List(new_pieces.into()), new_default],
      ));
    }
  }

  // Erfc-based CDF (normal family): 1 - Erfc[z]/2 = Erfc[-z]/2.
  // Simplify normalizes the negated argument the way wolframscript
  // prints it: (-m + x)/(Sqrt[2]*s) rather than -((m - x)/(Sqrt[2]*s)).
  if let Some(z) = match_erfc_half(&cdf) {
    let neg_z = eval(&call("Simplify", vec![times2(int(-1), z)]))?;
    return Ok(div2(call1("Erfc", neg_z), int(2)));
  }

  complement_cdf_value(&cdf)
}

/// `SurvivalFunction[dist, x]` as it is asked for: at an exact number the
/// complement of a normal distribution is not worked out,
/// `1 - Erfc[-(1/Sqrt[2])]/2`.
pub fn survival_function_call(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let [dist, x] = args
    && matches!(dist, Expr::FunctionCall { name, .. }
      if name == "NormalDistribution")
    && crate::functions::predicate_ast::is_numeric_q(x)
    && !contains_inexact_real(x)
    && !contains_inexact_real(dist)
  {
    let cdf = cdf_ast(args)?;
    if match_erfc_half(&cdf).is_some() {
      return eval(&minus2(int(1), cdf));
    }
  }
  survival_function_ast(args)
}

/// The survival function of a distribution on a bounded range. Its CDF ends
/// with the piece that is 1 beyond the range and is 0 by default; here the
/// default is 0 and the range below is the piece that is 1. `None` for a CDF
/// of another shape.
fn survival_with_zero_default(
  dist: &Expr,
  x: &Expr,
  pieces: &[Expr],
  default: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let part = |piece: &Expr| match piece {
    Expr::List(pair) if pair.len() == 2 => {
      Some((pair[0].clone(), pair[1].clone()))
    }
    _ => None,
  };
  let (Some(first), Some(last)) =
    (pieces.first().and_then(part), pieces.last().and_then(part))
  else {
    return Ok(None);
  };
  if pieces.len() < 2
    || !is_expr_zero(default)
    || !is_expr_zero(&last.0)
    || !matches!(&last.1, Expr::Comparison { operators, .. }
      if matches!(operators.as_slice(),
        [ComparisonOp::Greater | ComparisonOp::GreaterEqual]))
  {
    return Ok(None);
  }
  let (
    Expr::FunctionCall { name, args: dargs },
    Expr::Comparison {
      operands,
      operators,
    },
  ) = (dist, &first.1)
  else {
    return Ok(None);
  };
  if name == "UniformDistribution" {
    return Ok(None);
  }
  let mut kept = pieces[..pieces.len() - 1].to_vec();
  let piece =
    |value: Expr, condition: Expr| Expr::List(vec![value, condition].into());
  // The range below is a piece of its own already.
  if !matches!(&first.0, Expr::Integer(1)) {
    let below = match (operands.as_slice(), operators.as_slice()) {
      ([low, _, _], [ComparisonOp::Less, _]) => {
        comparison(x.clone(), ComparisonOp::LessEqual, low.clone())
      }
      ([low, _, _], [ComparisonOp::LessEqual, _]) => {
        comparison(x.clone(), ComparisonOp::Less, low.clone())
      }
      _ => return Ok(None),
    };
    if name == "WignerSemicircleDistribution" {
      kept.insert(0, piece(int(1), below));
    } else {
      kept.push(piece(int(1), below));
    }
  }
  match (name.as_str(), &dargs[..]) {
    // (With an inexact point the upper tail form is the accurate one.)
    ("BetaDistribution", [a, b]) if !matches!(x, Expr::Identifier(s) if s == "$WoxiSurvivalX$") =>
    {
      let value = eval(&call(
        "BetaRegularized",
        vec![x.clone(), int(1), a.clone(), b.clone()],
      ))?;
      kept[0] = piece(value, first.1.clone());
    }
    ("DiscreteUniformDistribution", [Expr::List(range)])
      if range.len() == 2 && kept.len() == 2 =>
    {
      let count = plus(vec![int(1), neg(range[0].clone()), range[1].clone()]);
      let above = minus2(range[1].clone(), call1("Floor", x.clone()));
      if let Some((_, condition)) = part(&kept[1]) {
        kept[1] = piece(eval(&div2(above, count))?, condition);
      }
    }
    _ => {}
  }
  Ok(Some(call(
    "Piecewise",
    vec![Expr::List(kept.into()), int(0)],
  )))
}

/// `1 - value` for a CDF value, written as the upper-tail closed form where
/// the value is a lower-tail special function (as wolframscript does), so
/// a machine evaluation keeps its relative accuracy deep in the tail:
///   1 - GammaRegularized[a, 0, z] = GammaRegularized[a, z] (and back),
///   1 - BetaRegularized[z, a, b] = BetaRegularized[1 - z, b, a].
/// The number of terms of a `UniformSumDistribution[n]`.
fn uniform_sum_count(distribution: &Expr) -> Option<i128> {
  match distribution {
    Expr::FunctionCall { name, args } if name == "UniformSumDistribution" => {
      match args.as_slice() {
        [Expr::Integer(n @ 1..=30)] => Some(*n),
        // (Over the default range.)
        [Expr::Integer(n @ 1..=30), Expr::List(range)]
          if matches!(
            range.as_slice(),
            [Expr::Integer(0), Expr::Integer(1)]
          ) =>
        {
          Some(*n)
        }
        _ => None,
      }
    }
    _ => None,
  }
}

fn complement_cdf_value(value: &Expr) -> Result<Expr, InterpreterError> {
  if let Expr::FunctionCall { name, args } = value {
    match (name.as_str(), args.len()) {
      ("GammaRegularized", 3) if is_expr_zero(&args[1]) => {
        return eval(&call(
          "GammaRegularized",
          vec![args[0].clone(), args[2].clone()],
        ));
      }
      ("GammaRegularized", 2) => {
        return eval(&call(
          "GammaRegularized",
          vec![args[0].clone(), int(0), args[1].clone()],
        ));
      }
      ("BetaRegularized", 3) => {
        // (`1 - y^2/(1 + y^2)` is `1/(1 + y^2)`.)
        let one_minus_z = eval(&minus2(int(1), args[0].clone()))?;
        let one_minus_z = if matches!(&args[0], Expr::Identifier(_))
          || expr_to_rational(&one_minus_z).is_some()
        {
          one_minus_z
        } else {
          eval(&call1("Together", one_minus_z))?
        };
        return eval(&call(
          "BetaRegularized",
          vec![one_minus_z, args[2].clone(), args[1].clone()],
        ));
      }
      ("MarcumQ", 4) if is_expr_zero(&args[2]) => {
        return eval(&call(
          "MarcumQ",
          vec![args[0].clone(), args[1].clone(), args[3].clone()],
        ));
      }
      _ => {}
    }
  }
  if let Some(tail) = complement_error_function(value)? {
    return Ok(tail);
  }
  eval(&minus2(int(1), value.clone()))
}

/// `1 - value` for a sum with one term that is an error function or the
/// angle of an exponential, which turns into its complement:
///   1 - Erfc[z] = Erf[z],          1 - Erf[z] = Erfc[z],
///   1 - Erfc[z]/2 = Erfc[-z]/2,    1/2 - Erf[z]/2 = Erfc[z]/2,
///   1 - 2 ArcTan[E^z]/Pi = 2 ArcTan[E^-z]/Pi.
fn complement_error_function(
  value: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let heads = ["Erf", "Erfc", "ArcTan"];
  let mentions = |e: &Expr| {
    heads
      .iter()
      .filter(|h| crate::functions::dsolve_tools::mentions_head(e, h))
      .count()
  };
  if mentions(value) != 1 {
    return Ok(None);
  }
  let expanded = eval(&call1("Expand", value.clone()))?;
  let mut constant = (1i128, 1i128);
  let mut special = None;
  let mut rest = Vec::new();
  for term in
    crate::functions::polynomial_ast::collect_additive_terms(&expanded)
  {
    if let Some((n, d)) = expr_to_rational(&term) {
      constant = (constant.0 * d - n * constant.1, constant.1 * d);
    } else if mentions(&term) == 0 {
      rest.push(neg(term));
    } else if special.is_none() {
      special = Some(term);
    } else {
      return Ok(None);
    }
  }
  let Some(term) = special else {
    return Ok(None);
  };
  let factors = crate::functions::polynomial_ast::together::flatten_times_args(
    std::slice::from_ref(&term),
  );
  let (functions, scale): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(|f| mentions(f) > 0);
  let [Expr::FunctionCall { name, args }] = &functions[..] else {
    return Ok(None);
  };
  let [z] = &args[..] else {
    return Ok(None);
  };
  let scale = eval(&times(scale))?;
  let whole = constant.0 == constant.1;
  let half = constant.0 * 2 == constant.1;
  let scale_is = |n, d| expr_to_rational(&scale) == Some((n, d));
  let negated = |z: &Expr| eval(&call1("Simplify", neg(z.clone())));
  let complement = match name.as_str() {
    "Erfc" if whole && scale_is(1, 1) => call1("Erf", z.clone()),
    "Erf" if whole && scale_is(1, 1) => call1("Erfc", z.clone()),
    "Erfc" if whole && scale_is(1, 2) => {
      div2(call1("Erfc", negated(z)?), int(2))
    }
    "Erf" if half && scale_is(1, 2) => div2(call1("Erfc", z.clone()), int(2)),
    "ArcTan"
      if whole
        && let Some((
          Expr::Identifier(base) | Expr::Constant(base),
          exponent,
        )) = crate::functions::symbolic_sums::as_power(z)
          .as_ref()
          .map(|(b, x)| (b.clone(), x.clone()))
          .as_ref()
        && base == "E"
        && matches!(eval(&times2(scale.clone(), pi()))?, Expr::Integer(2)) =>
    {
      let inverse = pow2(id_expr("E"), negated(exponent)?);
      times2(scale, call1("ArcTan", inverse))
    }
    _ => return Ok(None),
  };
  rest.push(complement);
  eval(&plus(rest)).map(Some)
}

/// `head[dist, x]` computed by `compute`. A distribution with closed forms for
/// a symbol only has them at an expression such as `2 x` as well: there `x`
/// stands in place of the symbol.
fn at_compound_point(
  head: &str,
  compute: fn(&[Expr]) -> Result<Expr, InterpreterError>,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // (No distribution has a value at a distribution.)
  if let [
    Expr::FunctionCall { .. },
    Expr::FunctionCall { name, args: own },
  ] = args
    && super::distribution_parameters::is_distribution_name(name)
    && !own.is_empty()
  {
    return Ok(unevaluated(head, args));
  }
  // A point of several dimensions is a list of that length, and a list of
  // such points has a value for each.
  if let [dist, x] = args
    && let Some(dimension) = dimension_of_lists(dist)
  {
    let is_point = |e: &Expr| {
      matches!(e, Expr::List(items) if items.len() == dimension
        && !items.iter().any(|i| matches!(i, Expr::List(_))))
    };
    match x {
      x if is_point(x) => {}
      Expr::List(points)
        if !points.is_empty() && points.iter().all(is_point) =>
      {
        return points
          .iter()
          .map(|p| at_compound_point(head, compute, &[dist.clone(), p.clone()]))
          .collect::<Result<Vec<_>, _>>()
          .map(|values| Expr::List(values.into()));
      }
      _ => return Ok(unevaluated(head, args)),
    }
  }
  let value = compute(args)?;
  let [dist @ Expr::FunctionCall { name, .. }, x] = args else {
    return Ok(value);
  };
  if !matches!(&value, Expr::FunctionCall { name, args }
    if name == head && args.len() == 2)
    || matches!(x, Expr::Identifier(_) | Expr::List(_) | Expr::String(_))
    || is_multivariate_distribution(name)
    || try_eval_to_f64(x).is_some()
    || crate::functions::predicate_ast::is_numeric_q(x)
  {
    return Ok(value);
  }
  let point = "$WoxiPoint$";
  let at_symbol = compute(&[dist.clone(), id_expr(point)])?;
  if crate::functions::dsolve_tools::mentions_head(&at_symbol, head) {
    return Ok(value);
  }
  eval(&crate::syntax::substitute_variable(&at_symbol, point, x))
}

/// The dimension of a distribution given by lists of parameters.
fn dimension_of_lists(dist: &Expr) -> Option<usize> {
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  let ((
    "MultinomialDistribution"
    | "NegativeMultinomialDistribution"
    | "MultivariatePoissonDistribution"
    | "MultivariateHypergeometricDistribution",
    [_, list],
  )
  | ("MultivariateTDistribution", [list, _] | [_, list, _])) =
    (name.as_str(), &args[..])
  else {
    return None;
  };
  match list {
    Expr::List(items) => Some(items.len()),
    _ => None,
  }
}

/// `HazardFunction[dist, x] = PDF[dist, x] / SurvivalFunction[dist, x]`.
///
/// Supported for distributions whose per-piece ratio simplifies to
/// wolframscript's closed form (Exponential, Pareto) plus the standard
/// normal. Other distributions stay unevaluated rather than risking a
/// differently-shaped (though equivalent) answer.
/// The weights an empirical distribution of numbers gives to `x` and to what
/// is above it; a sum of none is the exact 0, but at `x` a machine number
/// like the weights.
fn empirical_weights(
  dist: &Expr,
  x: &Expr,
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  let Expr::FunctionCall { name, args } = dist else {
    return Ok(None);
  };
  let (
    true,
    [
      Expr::String(kind) | Expr::Identifier(kind),
      Expr::List(spec),
      Expr::Integer(1),
      _,
    ],
  ) = (name == "DataDistribution", &args[..])
  else {
    return Ok(None);
  };
  let ("Empirical", [Expr::List(weights), Expr::List(values), _], Some(at)) = (
    kind.as_str(),
    &spec[..],
    crate::functions::math_ast::try_eval_to_f64(x),
  ) else {
    return Ok(None);
  };
  let (mut here, mut above) = (Vec::new(), Vec::new());
  for (weight, value) in weights.iter().zip(values.iter()) {
    let Some(v) = crate::functions::math_ast::try_eval_to_f64(value) else {
      return Ok(None);
    };
    if v == at {
      here.push(weight.clone());
    } else if v > at {
      above.push(weight.clone());
    }
  }
  let inexact = weights.iter().any(crate::syntax::contains_inexact);
  let here = if here.is_empty() && inexact {
    Expr::Real(0.0)
  } else {
    eval(&plus(here))?
  };
  Ok(Some((here, eval(&plus(above))?)))
}

pub fn hazard_function_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("HazardFunction", args);
  if args.len() != 2 {
    return Ok(unevaluated(args));
  }
  let (dist_name, dargs) = match &args[0] {
    Expr::FunctionCall { name, args } => (name.as_str(), args.as_slice()),
    _ => return Ok(unevaluated(args)),
  };
  let x = args[1].clone();
  // The weight at a point over that from the point on.
  if let Some((here, above)) = empirical_weights(&args[0], &x)? {
    return if matches!(above, Expr::Integer(0))
      && matches!(here, Expr::Real(0.0))
    {
      Ok(above)
    } else if matches!(here, Expr::Integer(0) | Expr::Real(0.0)) {
      Ok(here)
    } else {
      eval(&div2(here.clone(), plus2(here, above)))
    };
  }
  if components_at_point(&args[0], &x).is_some()
    || dist_name == "NegativeMultinomialDistribution"
      && joint_survival(&args[0], &x)?.is_some()
  {
    // (Of whole numbers, those from the point on survive.)
    let survival = match &x {
      Expr::List(xs) if joint_survival(&args[0], &x)?.is_some() => {
        let before = xs
          .iter()
          .map(|x| minus2(x.clone(), int(1)))
          .collect::<Vec<_>>();
        survival_function_ast(&[
          args[0].clone(),
          eval(&Expr::List(before.into()))?,
        ])?
      }
      _ => survival_function_ast(args)?,
    };
    let density = crate::evaluator::evaluate_function_call_ast("PDF", args)?;
    let closed = |e: &Expr, head: &str| {
      !matches!(e, Expr::FunctionCall { name, .. }
        if name == head || name == "Piecewise")
    };
    return if closed(&survival, "SurvivalFunction") && closed(&density, "PDF") {
      eval(&div2(density, survival))
    } else {
      Ok(unevaluated(args))
    };
  }

  // Standard normal: Sqrt[2/Pi]/(E^(x^2/2)*Erfc[x/Sqrt[2]])
  let is_std_normal = dist_name == "NormalDistribution"
    && (dargs.is_empty()
      || (dargs.len() == 2
        && matches!(&dargs[0], Expr::Integer(0))
        && matches!(&dargs[1], Expr::Integer(1))));
  if is_std_normal && matches!(&x, Expr::Identifier(_)) {
    let sqrt = |e: Expr| call1("Sqrt", e);
    return Ok(div2(
      sqrt(div2(int(2), pi())),
      times(vec![
        pow2(id_expr("E"), div2(pow2(x.clone(), int(2)), int(2))),
        call("Erfc", vec![div2(x.clone(), sqrt(int(2)))]),
      ]),
    ));
  }

  // Closed forms where the density over the survival function simplifies.
  let on = |value: Expr, condition: &str, border: Expr| {
    eval(&piecewise(
      vec![(value, call(condition, vec![x.clone(), border]))],
      int(0),
    ))
  };
  match (dist_name, dargs) {
    ("WeibullDistribution", [a, b, rest @ ..]) if rest.len() < 2 => {
      let start = rest.first().cloned().unwrap_or(int(0));
      let scaled = div2(minus2(x.clone(), start.clone()), b.clone());
      let value = div2(
        times2(a.clone(), pow2(scaled, minus2(a.clone(), int(1)))),
        b.clone(),
      );
      return on(value, "Greater", start);
    }
    ("ParetoDistribution", [k, a]) => {
      return on(div2(a.clone(), x.clone()), "GreaterEqual", k.clone());
    }
    ("ParetoDistribution", [k, a, m]) => {
      let value =
        div2(a.clone(), plus(vec![k.clone(), neg(m.clone()), x.clone()]));
      return on(value, "Greater", m.clone());
    }
    ("ParetoDistribution", [k, a, g, m]) => {
      let shifted = minus2(x.clone(), m.clone());
      let inverse = pow2(g.clone(), int(-1));
      let value = div2(
        times2(
          a.clone(),
          pow2(shifted.clone(), plus2(int(-1), inverse.clone())),
        ),
        times2(
          g.clone(),
          plus2(pow2(k.clone(), inverse.clone()), pow2(shifted, inverse)),
        ),
      );
      return on(value, "GreaterEqual", m.clone());
    }
    ("RayleighDistribution", [s]) => {
      return on(div2(x.clone(), pow2(s.clone(), int(2))), "Greater", int(0));
    }
    ("GompertzMakehamDistribution", [a, b]) => {
      let growth = pow2(id_expr("E"), times2(a.clone(), x.clone()));
      return on(
        times(vec![a.clone(), b.clone(), growth]),
        "GreaterEqual",
        int(0),
      );
    }
    ("GeometricDistribution", [p]) => {
      return on(p.clone(), "GreaterEqual", int(0));
    }
    ("WaringYuleDistribution", [a, rest @ ..]) if rest.len() < 2 => {
      let b = rest.first().cloned().unwrap_or(int(1));
      let value = div2(a.clone(), plus(vec![a.clone(), b, x.clone()]));
      return on(value, "GreaterEqual", int(0));
    }
    ("ZipfDistribution", [n, r]) => {
      let order = eval(&plus2(int(1), r.clone()))?;
      let sum = |to: Expr| call("HarmonicNumber", vec![to, order.clone()]);
      let value = div2(
        pow2(x.clone(), neg(order.clone())),
        minus2(sum(n.clone()), sum(minus2(x.clone(), int(1)))),
      );
      let support = call("LessEqual", vec![int(1), x.clone(), n.clone()]);
      return eval(&piecewise(vec![(value, support)], int(0)));
    }
    ("LogGammaDistribution", [a, b, m]) => {
      let value = crate::functions::primitive_rules::form(
        "(1 - m$ + x$)^(-1 - 1/b$) Log[1 - m$ + x$]^(a$ - 1)
          /(b$^a$ Gamma[a$, Log[1 - m$ + x$]/b$])",
        &[("a$", a), ("b$", b), ("m$", m), ("x$", &x)],
      );
      return on(value, "GreaterEqual", m.clone());
    }
    ("BenfordDistribution", [b]) => {
      let log = |e: Expr| call1("Log", e);
      let value = div2(
        log(plus2(int(1), pow2(x.clone(), int(-1)))),
        log(div2(b.clone(), x.clone())),
      );
      return eval(&piecewise(
        vec![(
          value,
          Expr::Comparison {
            operands: vec![int(1), x.clone(), b.clone()],
            operators: vec![
              crate::syntax::ComparisonOp::LessEqual,
              crate::syntax::ComparisonOp::Less,
            ],
          },
        )],
        int(0),
      ));
    }
    ("GumbelDistribution", [a, b]) => {
      let phase = div2(minus2(x.clone(), a.clone()), b.clone());
      return eval(&div2(pow2(id_expr("E"), phase), b.clone()));
    }
    ("NormalDistribution", [m, s]) => {
      let shifted = eval(&minus2(x.clone(), m.clone()))?;
      let root = |e: Expr| call1("Sqrt", e);
      let bell = pow2(
        id_expr("E"),
        div2(
          pow2(shifted.clone(), int(2)),
          times2(int(2), pow2(s.clone(), int(2))),
        ),
      );
      let tail = call1("Erfc", div2(shifted, times2(root(int(2)), s.clone())));
      return eval(&div2(
        root(div2(int(2), pi())),
        times(vec![bell, s.clone(), tail]),
      ));
    }
    ("LogisticDistribution", [m, b]) => {
      let phase = div2(minus2(m.clone(), x.clone()), b.clone());
      let one = plus2(int(1), pow2(id_expr("E"), phase));
      return eval(&div2(int(1), times2(b.clone(), one)));
    }
    _ => {}
  }

  if let Some(hazard) = super::distribution_forms::closed_form(
    &args[0],
    &super::distribution_forms::Property::Hazard(&x),
  ) {
    return Ok(hazard);
  }

  // Where the density vanishes at a given point, so does the hazard.
  let at_number = match &x {
    Expr::List(xs) => {
      !xs.is_empty() && xs.iter().all(|e| try_eval_to_f64(e).is_some())
    }
    e => try_eval_to_f64(e).is_some(),
  };
  if at_number
    && dist_name != "ReliabilityDistribution"
    && matches!(pdf_ast(args)?, Expr::Integer(0))
  {
    return Ok(int(0));
  }
  // At an inexact point the quotient is a number.
  if matches!(x, Expr::Real(_)) && dist_name != "ReliabilityDistribution" {
    let density = pdf_ast(args)?;
    let survival = survival_function_ast(args)?;
    if try_eval_to_f64(&density).is_some()
      && try_eval_to_f64(&survival).is_some_and(|s| s != 0.0)
    {
      return eval(&div2(density, survival));
    }
  }

  if !matches!(
    dist_name,
    "ExponentialDistribution"
      | "ParetoDistribution"
      | "ReliabilityDistribution"
      | "HyperexponentialDistribution"
      | "HypoexponentialDistribution"
  ) {
    return Ok(unevaluated(args));
  }

  if dist_name == "ReliabilityDistribution"
    && let Some(hazard) = reliability_distribution_hazard(dargs, &x)?
  {
    return Ok(hazard);
  }

  // Mixtures of exponentials stay a plain quotient.
  let plain = matches!(
    dist_name,
    "HyperexponentialDistribution" | "HypoexponentialDistribution"
  );
  let simplify_ratio = |p: Expr, s: Expr| -> Result<Expr, InterpreterError> {
    if is_expr_zero(&p) {
      return Ok(int(0));
    }
    let ratio = div2(p, s);
    eval(&if plain {
      ratio
    } else {
      call1("Simplify", ratio)
    })
  };

  let pdf = pdf_ast(args)?;
  let sf = survival_function_ast(args)?;

  // Piecewise PDF and SF with identical conditions: divide piece-wise
  if let (
    Expr::FunctionCall {
      name: pn,
      args: pargs,
    },
    Expr::FunctionCall {
      name: sn,
      args: sargs,
    },
  ) = (&pdf, &sf)
    && pn == "Piecewise"
    && sn == "Piecewise"
    && !pargs.is_empty()
    && !sargs.is_empty()
    && let (Expr::List(p_pieces), Expr::List(s_pieces)) = (&pargs[0], &sargs[0])
    && p_pieces.len() == s_pieces.len()
  {
    let mut new_pieces: Vec<Expr> = Vec::with_capacity(p_pieces.len());
    for (pp, sp) in p_pieces.iter().zip(s_pieces.iter()) {
      let (Expr::List(p_pair), Expr::List(s_pair)) = (pp, sp) else {
        return Ok(unevaluated(args));
      };
      if p_pair.len() != 2
        || s_pair.len() != 2
        || expr_to_string(&p_pair[1]) != expr_to_string(&s_pair[1])
      {
        return Ok(unevaluated(args));
      }
      let ratio = simplify_ratio(p_pair[0].clone(), s_pair[0].clone())?;
      new_pieces.push(Expr::List(vec![ratio, p_pair[1].clone()].into()));
    }
    return Ok(call(
      "Piecewise",
      vec![Expr::List(new_pieces.into()), int(0)],
    ));
  }

  // Numeric argument: the piecewise branch has already been selected
  simplify_ratio(pdf, sf)
}

/// Match `Erfc[z]/2` (as Divide or Times[1/2, ...]) and return z.
fn match_erfc_half(expr: &Expr) -> Option<Expr> {
  let erfc_arg = |e: &Expr| -> Option<Expr> {
    if let Expr::FunctionCall { name, args } = e
      && name == "Erfc"
      && args.len() == 1
    {
      Some(args[0].clone())
    } else {
      None
    }
  };
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(2)) => erfc_arg(left),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      match (&args[0], &args[1]) {
        (Expr::FunctionCall { name: rn, args: ra }, other)
        | (other, Expr::FunctionCall { name: rn, args: ra })
          if rn == "Rational"
            && ra.len() == 2
            && matches!(&ra[0], Expr::Integer(1))
            && matches!(&ra[1], Expr::Integer(2)) =>
        {
          erfc_arg(other)
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// Closed-form Quantile[dist, q] for distributions whose inverse CDF is
/// elementary. Returns `Some(expr)` when the head is recognized. Callers
/// should try this before the numerical fallback.
pub fn quantile_distribution_closed_form(
  dist_name: &str,
  dargs: &[Expr],
  q: &Expr,
) -> Option<Expr> {
  // Numeric q in [0, 1] only; the symbolic-q forms wolframscript returns
  // are ConditionalExpression/Piecewise wrappers that are out of scope.
  // (A rational with big-integer parts has no machine expr_to_num value.)
  // An exact number such as Pi/4 has one through the evaluator.
  let q_num = expr_to_num(q).or_else(|| {
    crate::functions::predicate_ast::is_numeric_q(q)
      .then(|| try_eval_to_f64(q))
      .flatten()
  })?;
  if !(0.0..=1.0).contains(&q_num) {
    return None;
  }
  let is_exact_q = !crate::syntax::contains_inexact(q);
  if dist_name == "HypoexponentialDistribution" {
    return hypoexponential_quantile(dargs, q);
  }
  // The ends of the range are open while the parameter is a symbol.
  if (dist_name == "PoissonDistribution" && (q_num == 0.0 || q_num == 1.0)
    || dist_name == "GeometricDistribution" && q_num == 0.0)
    && dargs.iter().any(crate::evaluator::has_free_symbols)
  {
    return None;
  }

  // Builders for the elementary inverse-CDF formulas below.
  let log = |x: Expr| call1("Log", x);
  let sqrt = |x: Expr| call1("Sqrt", x);
  let neg = |x: Expr| times2(int(-1), x);
  let one_minus_q = || minus2(int(1), q.clone());

  match dist_name {
    // Empirical DataDistribution: the smallest support value whose
    // cumulative weight reaches q (inclusive)
    "DataDistribution" if kernel_mixture_parts(dargs).is_some() => {
      if is_exact_q {
        return None;
      }
      kernel_mixture_quantile(dargs, q_num)
    }
    "DataDistribution" => {
      let (weights, values) = empirical_points(dargs)?;
      let mut cum = 0.0;
      for (w, v) in weights.iter().zip(values.iter()) {
        cum += try_eval_to_f64(w)?;
        if cum >= q_num - 1e-12 {
          return Some(v.clone());
        }
      }
      values.last().cloned()
    }
    // ZipfDistribution at a machine-real probability: the smallest k whose
    // cumulative mass reaches q, summed term by term (wolframscript leaves
    // an exact q unevaluated).
    "ZipfDistribution" if !is_exact_q => {
      let (n, rho) = match dargs {
        [rho] => (None, try_eval_to_f64(rho)?),
        [n, rho] => (Some(try_eval_to_f64(n)?), try_eval_to_f64(rho)?),
        _ => return None,
      };
      if rho <= 0.0 {
        return None;
      }
      if q_num >= 1.0 {
        return Some(match n {
          Some(n) => Expr::Integer(n as i128),
          None => Expr::Identifier("Infinity".to_string()),
        });
      }
      let norm = match n {
        Some(n) => (1..=n as u64).map(|k| (k as f64).powf(-rho - 1.0)).sum(),
        None => {
          try_eval_to_f64(&eval(&call1("Zeta", Expr::Real(rho + 1.0))).ok()?)?
        }
      };
      let limit = n.map_or(10_000_000, |n| n as u64);
      let mut cum = 0.0;
      for k in 1..=limit {
        cum += (k as f64).powf(-rho - 1.0) / norm;
        if cum >= q_num - 1e-15 {
          return Some(Expr::Integer(k as i128));
        }
      }
      None
    }
    // Quantile[ExponentialDistribution[lambda], q] = -Log[1 - q] / lambda
    "ExponentialDistribution" if dargs.len() == 1 => {
      // Edges: the generic formula would leave Infinity/lambda unreduced
      if q_num == 1.0 && is_exact_q {
        return Some(infinity());
      }
      if q_num == 0.0 && is_exact_q {
        return Some(int(0));
      }
      let lambda = dargs[0].clone();
      let one_minus_q = minus2(int(1), q.clone());
      let log_term = call1("Log", one_minus_q);
      let neg_log = times2(int(-1), log_term);
      let expr = div2(neg_log, lambda);
      eval(&expr).ok()
    }
    // Quantile[ExponentialPowerDistribution[k, m, s], q] =
    // m ± s (k InverseGammaRegularized[1/k, 2 Min[q, 1 - q]])^(1/k)
    "ExponentialPowerDistribution" if dargs.len() == 3 => {
      let (k, m, s) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
      if q_num == 0.0 || q_num == 1.0 {
        return Some(if q_num == 0.0 {
          neg_infinity()
        } else {
          infinity()
        });
      }
      if q_num == 0.5 {
        return eval(&m).ok();
      }
      let (tail, side) = if q_num < 0.5 {
        (q.clone(), int(-1))
      } else {
        (one_minus_q(), int(1))
      };
      let inverse = eval(&call(
        "InverseGammaRegularized",
        vec![pow(k.clone(), int(-1)), times2(int(2), tail)],
      ))
      .ok()?;
      let distance = pow(times2(k.clone(), inverse), pow(k, int(-1)));
      eval(&plus2(m, times(vec![side, s, distance]))).ok()
    }
    // Quantile[CauchyDistribution[a, b], q] = a + b*Tan[Pi*(q - 1/2)]
    "CauchyDistribution" if dargs.len() == 2 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(neg_infinity());
        }
        if q_num == 1.0 {
          return Some(infinity());
        }
      }
      let (a, b) = (dargs[0].clone(), dargs[1].clone());
      let pi = pi();
      let q_minus_half = minus2(q.clone(), make_rational(1, 2));
      let tan = call1("Tan", times2(pi, q_minus_half));
      eval(&plus2(a, times2(b, tan))).ok()
    }
    // Quantile[WeibullDistribution[k, λ], q] = λ (-Log[1 - q])^(1/k)
    "WeibullDistribution" if dargs.len() == 2 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(int(0));
        }
        if q_num == 1.0 {
          return Some(infinity());
        }
      }
      let (k, lam) = (dargs[0].clone(), dargs[1].clone());
      eval(&times2(lam, pow(neg(log(one_minus_q())), div2(int(1), k)))).ok()
    }
    // Quantile[ParetoDistribution[k, α], q] = k (1 - q)^(-1/α)
    "ParetoDistribution" if dargs.len() == 2 => {
      if is_exact_q && q_num == 1.0 {
        return Some(infinity());
      }
      let (kmin, alpha) = (dargs[0].clone(), dargs[1].clone());
      eval(&times2(kmin, pow(one_minus_q(), div2(int(-1), alpha)))).ok()
    }
    // Quantile[RayleighDistribution[σ], q] = σ Sqrt[-Log[(1 - q)^2]]
    "RayleighDistribution" if dargs.len() == 1 => {
      let sigma = dargs[0].clone();
      if is_exact_q && q_num == 1.0 {
        return eval(&times2(sigma, infinity())).ok();
      }
      eval(&times2(sigma, sqrt(neg(log(pow(one_minus_q(), int(2))))))).ok()
    }
    // Quantile[LaplaceDistribution[μ, β], q]: μ + β Log[2 q] for q ≤ 1/2,
    // else μ − β Log[2 (1 − q)].
    "LaplaceDistribution" if dargs.len() == 2 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(neg_infinity());
        }
        if q_num == 1.0 {
          return Some(infinity());
        }
      }
      let (mu, beta) = (dargs[0].clone(), dargs[1].clone());
      let body = if q_num <= 0.5 {
        plus2(mu, times2(beta, log(times2(int(2), q.clone()))))
      } else {
        minus2(mu, times2(beta, log(times2(int(2), one_minus_q()))))
      };
      eval(&body).ok()
    }
    // Quantile[LogisticDistribution[μ, β], q] = μ − β Log[-1 + 1/q]
    "LogisticDistribution" if dargs.len() == 2 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(neg_infinity());
        }
        if q_num == 1.0 {
          return Some(infinity());
        }
      }
      let (mu, beta) = (dargs[0].clone(), dargs[1].clone());
      eval(&minus2(
        mu,
        times2(beta, log(plus2(int(-1), div2(int(1), q.clone())))),
      ))
      .ok()
    }
    // b ((1 - p)^(-1/q) - 1)^(1/a)
    "SinghMaddalaDistribution"
      if dargs.len() == 3 && q_num > 0.0 && q_num < 1.0 =>
    {
      let tail = pow2(one_minus_q(), neg(pow2(dargs[0].clone(), int(-1))));
      eval(&times2(
        dargs[2].clone(),
        pow2(plus2(int(-1), tail), pow2(dargs[1].clone(), int(-1))),
      ))
      .ok()
    }
    // (((1 - b) ProductLog[a E^(a/(1 - b)) (1 - p)^(b/(b - 1))/(1 - b)])/a)
    //   ^(1/b), and 1 - Log[1 - p]/a for b == 1.
    "BenktanderWeibullDistribution"
      if dargs.len() == 2 && q_num > 0.0 && q_num < 1.0 =>
    {
      let (a, b) = (&dargs[0], &dargs[1]);
      let exponential = minus2(int(1), div2(log(one_minus_q()), a.clone()));
      if matches!(ms_numeric(b), Some(1.0)) {
        return eval(&exponential).ok();
      }
      let rest = || minus2(int(1), b.clone());
      let inner = div2(
        times(vec![
          pow2(one_minus_q(), neg(div2(b.clone(), rest()))),
          a.clone(),
          pow2(id_expr("E"), div2(a.clone(), rest())),
        ]),
        rest(),
      );
      let general = pow2(
        div2(times2(rest(), call1("ProductLog", inner)), a.clone()),
        pow2(b.clone(), int(-1)),
      );
      if ms_numeric(b).is_some() {
        return eval(&general).ok();
      }
      let one = comparison(b.clone(), ComparisonOp::Equal, int(1));
      eval(&piecewise(vec![(exponential, one)], general)).ok()
    }
    // Quantile[MaxStableDistribution[μ, σ, ξ], q] =
    //   μ - σ (1 - (-Log[q])^-ξ)/ξ   (μ - σ Log[-Log[q]] for ξ = 0),
    // and for MinStableDistribution the mirror image in 1 - q:
    //   μ + σ (1 - (-Log[1 - q])^-ξ)/ξ   (μ + σ Log[-Log[1 - q]] for ξ = 0).
    "MaxStableDistribution" | "MinStableDistribution" if dargs.len() == 3 => {
      let xi = try_eval_to_f64(&dargs[2])?;
      let is_max = dist_name == "MaxStableDistribution";
      if is_exact_q && (q_num == 0.0 || q_num == 1.0) {
        // The support ends at μ ∓ σ/ξ on the bounded side.
        let bounded = if is_max {
          (q_num == 0.0 && xi > 0.0) || (q_num == 1.0 && xi < 0.0)
        } else {
          (q_num == 0.0 && xi < 0.0) || (q_num == 1.0 && xi > 0.0)
        };
        if bounded {
          let edge = div2(dargs[1].clone(), dargs[2].clone());
          return eval(&if is_max {
            minus2(dargs[0].clone(), edge)
          } else {
            plus2(dargs[0].clone(), edge)
          })
          .ok();
        }
        return Some(if q_num == 0.0 {
          neg_infinity()
        } else {
          infinity()
        });
      }
      let (mu, sigma) = (dargs[0].clone(), dargs[1].clone());
      let inner = if is_max { q.clone() } else { one_minus_q() };
      let body = if xi == 0.0 {
        times2(sigma, log(neg(log(inner))))
      } else {
        div2(
          times2(
            sigma,
            minus2(
              int(1),
              call("Power", vec![neg(log(inner)), neg(dargs[2].clone())]),
            ),
          ),
          dargs[2].clone(),
        )
      };
      eval(&if is_max {
        minus2(mu, body)
      } else {
        plus2(mu, body)
      })
      .ok()
    }
    // Quantile[GumbelDistribution[μ, β], q] = μ + β Log[-Log[1 - q]]
    "GumbelDistribution" if dargs.len() == 2 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(neg_infinity());
        }
        if q_num == 1.0 {
          return Some(infinity());
        }
      }
      let (mu, beta) = (dargs[0].clone(), dargs[1].clone());
      eval(&plus2(mu, times2(beta, log(neg(log(one_minus_q())))))).ok()
    }
    // Quantile[TriangularDistribution[{a, b}, c], q]: a + Sqrt[q (b-a) (c-a)]
    // up to the mode's cumulative mass (c-a)/(b-a), else
    // b - Sqrt[(1-q) (b-a) (b-c)].
    "TriangularDistribution" => {
      let (a, b, c) = triangular_params(dargs).ok()??;
      let width = minus2(b.clone(), a.clone());
      let left_mass = div2(minus2(c.clone(), a.clone()), width.clone());
      let on_left = try_eval_to_f64(&eval(&left_mass).ok()?)? >= q_num;
      let body = if on_left {
        plus2(a.clone(), sqrt(times(vec![q.clone(), width, minus2(c, a)])))
      } else {
        minus2(
          b.clone(),
          sqrt(times(vec![one_minus_q(), width, minus2(b, c)])),
        )
      };
      eval(&body).ok()
    }
    // Quantile[UniformDistribution[{a, b}], q] = (1 - q)*a + q*b
    "UniformDistribution" if dargs.len() == 1 => {
      let (a, b) = match &dargs[0] {
        Expr::List(bounds) if bounds.len() == 2 => {
          (bounds[0].clone(), bounds[1].clone())
        }
        _ => return None,
      };
      eval(&plus2(
        times2(minus2(int(1), q.clone()), a),
        times2(q.clone(), b),
      ))
      .ok()
    }
    // Quantile[NormalDistribution[m, s], q] = m - Sqrt[2]*s*InverseErfc[2q]
    "NormalDistribution" if dargs.is_empty() || dargs.len() == 2 => {
      let (m, s) = if dargs.is_empty() {
        (int(0), int(1))
      } else {
        (dargs[0].clone(), dargs[1].clone())
      };
      // Symbolic parameters keep the closed form even at a machine
      // probability: Quantile[NormalDistribution[m, s], 0.95] is
      // m + 1.6448536269514724 s (and the median 0. + m).
      let symbolic_parameters =
        try_eval_to_f64(&m).is_none() || try_eval_to_f64(&s).is_none();
      if is_exact_q || symbolic_parameters {
        if is_exact_q && (q_num == 0.0 || q_num == 1.0) {
          let end = if q_num == 0.0 {
            neg_infinity()
          } else {
            infinity()
          };
          // (A symbolic deviation may be anything.)
          return if try_eval_to_f64(&s).is_some() {
            Some(end)
          } else {
            eval(&plus2(m, times2(s, end))).ok()
          };
        }
        // InverseErfc[1] = 0: the median is exactly m
        if let Some((1, 2)) = expr_to_rational(q) {
          return eval(&m).ok();
        }
        // m - Sqrt[2]*s*InverseErfc[2q]. Evaluating the result reflects
        // InverseErfc[2q] for q > 1/2 (2q > 1 → -InverseErfc[2-2q]) and folds
        // the sign, matching wolframscript while preserving the factor order.
        let two_q = eval(&times2(int(2), q.clone())).ok()?;
        let inverse_erfc = call1("InverseErfc", two_q);
        let sqrt2 = call1("Sqrt", int(2));
        let factors: Vec<Expr> = match &s {
          Expr::Integer(1) => vec![sqrt2, inverse_erfc],
          _ => vec![sqrt2, s.clone(), inverse_erfc],
        };
        let term = neg(times(factors));
        let result = match &m {
          Expr::Integer(0) => term,
          _ => plus(vec![m.clone(), term]),
        };
        return eval(&result).ok();
      }
      // Machine-precision q: numeric inverse CDF (requires numeric m, s;
      // a numeric expression such as Log[2] is numericized)
      let m_num = try_eval_to_f64(&m)?;
      let s_num = try_eval_to_f64(&s)?;
      // -InverseErfc[2q] rather than InverseErf[2q - 1]: 2q is exact, while
      // 2q - 1 rounds to -1 for tiny q.
      let z = -inverse_erfc_f64(2.0 * q_num);
      Some(Expr::Real(m_num + s_num * std::f64::consts::SQRT_2 * z))
    }
    // Quantile[LogNormalDistribution[m, s], q] = E^(m + Sqrt[2] s InverseErf[2q - 1]),
    // the exponential of the NormalDistribution[m, s] quantile.
    "LogNormalDistribution" if dargs.len() == 2 && is_exact_q => {
      if q_num == 0.0 {
        return Some(Expr::Integer(0));
      }
      if q_num == 1.0 {
        return Some(infinity());
      }
      let normal =
        quantile_distribution_closed_form("NormalDistribution", dargs, q)?;
      eval(&pow(Expr::Constant("E".to_string()), normal)).ok()
    }
    "LogNormalDistribution" if dargs.len() == 2 => {
      let m_num = try_eval_to_f64(&dargs[0])?;
      let s_num = try_eval_to_f64(&dargs[1])?;
      if q_num == 0.0 {
        return Some(Expr::Integer(0));
      }
      if q_num == 1.0 {
        return Some(infinity());
      }
      let z = -inverse_erfc_f64(2.0 * q_num);
      Some(Expr::Real(
        (m_num + s_num * std::f64::consts::SQRT_2 * z).exp(),
      ))
    }
    // Quantile[GammaDistribution[a, b], q] = b InverseGammaRegularized[a, 0, q]
    "GammaDistribution" if dargs.len() == 2 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(int(0));
        }
        if q_num == 1.0 {
          return Some(infinity());
        }
      }
      let (a, b) = (dargs[0].clone(), dargs[1].clone());
      let igr = call("InverseGammaRegularized", vec![a, int(0), q.clone()]);
      eval(&times2(b, igr)).ok()
    }
    // ChiSquareDistribution[v] = GammaDistribution[v/2, 2], so the quantile is
    // 2 InverseGammaRegularized[v/2, 0, q].
    "ChiSquareDistribution" if dargs.len() == 1 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(int(0));
        }
        if q_num == 1.0 {
          return Some(infinity());
        }
      }
      let half_v = eval(&div2(dargs[0].clone(), int(2))).ok()?;
      let igr =
        call("InverseGammaRegularized", vec![half_v, int(0), q.clone()]);
      eval(&times2(int(2), igr)).ok()
    }
    // Quantile[NakagamiDistribution[m, w], q]
    //   = Sqrt[w InverseGammaRegularized[m, 0, q]/m].
    "NakagamiDistribution" if dargs.len() == 2 && is_exact_q => {
      if q_num == 0.0 {
        return Some(int(0));
      }
      if q_num == 1.0 {
        return Some(infinity());
      }
      let igr = call(
        "InverseGammaRegularized",
        vec![dargs[0].clone(), int(0), q.clone()],
      );
      eval(&sqrt(div2(times2(dargs[1].clone(), igr), dargs[0].clone()))).ok()
    }
    // Quantile[BetaDistribution[a, b], q] = InverseBetaRegularized[q, a, b].
    // For an exact interior q wolframscript returns an algebraic Root object,
    // which Woxi does not reproduce, so that case is left unevaluated; the
    // numeric (machine-real q) path evaluates by bisection.
    "BetaDistribution" if dargs.len() == 2 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(int(0));
        }
        if q_num == 1.0 {
          return Some(int(1));
        }
        return None;
      }
      let (a, b) = (dargs[0].clone(), dargs[1].clone());
      eval(&call("InverseBetaRegularized", vec![q.clone(), a, b])).ok()
    }
    // Quantile[StudentTDistribution[nu], q]. For q > 1/2 this is
    // Sqrt[nu (1/InverseBetaRegularized[2(1-q), nu/2, 1/2] - 1)], with the sign
    // flipped below the median and 0 at it. Only numeric nu is handled:
    // wolframscript keeps the radical joined (Sqrt[nu (...)]) there, whereas a
    // symbolic nu splits it into Sqrt[nu] Sqrt[...]. (The location/scale form
    // StudentTDistribution[mu, sigma, nu] is not yet a recognized distribution
    // in Woxi, so it is intentionally not handled here.)
    // The location–scale form at a machine probability: μ + σ times the
    // standard quantile. (An exact q has a Root-object form in wolframscript.)
    "StudentTDistribution"
      if dargs.len() == 3 && matches!(q, Expr::Real(_)) =>
    {
      let standard = quantile_distribution_closed_form(
        dist_name,
        std::slice::from_ref(&dargs[2]),
        q,
      )?;
      eval(&plus2(dargs[0].clone(), times2(dargs[1].clone(), standard))).ok()
    }
    "StudentTDistribution" if dargs.len() == 1 => {
      let nu = dargs[0].clone();
      let symbolic = expr_to_num(&nu).is_none();
      if symbolic && !crate::evaluator::has_free_symbols(&nu) {
        return None;
      }

      if is_exact_q && q_num == 0.0 {
        return Some(neg_infinity());
      }
      if is_exact_q && q_num == 1.0 {
        return Some(infinity());
      }
      if q_num == 0.5 {
        return Some(int(0));
      }
      let s = if q_num > 0.5 {
        eval(&times2(int(2), one_minus_q())).ok()?
      } else {
        eval(&times2(int(2), q.clone())).ok()?
      };
      let ibr = call(
        "InverseBetaRegularized",
        vec![s, div2(nu.clone(), int(2)), make_rational(1, 2)],
      );
      let excess = plus2(int(-1), pow(ibr, int(-1)));
      // (The root of a symbol stands by itself.)
      let radical = if symbolic {
        times2(sqrt(nu), sqrt(excess))
      } else {
        sqrt(times2(nu, excess))
      };
      let signed = if q_num < 0.5 { neg(radical) } else { radical };
      eval(&signed).ok()
    }
    // Quantile[FRatioDistribution[n, m], q] =
    //   (m/n) (1/InverseBetaRegularized[1, -q, m/2, n/2] - 1).
    // The generalized 4-arg InverseBetaRegularized[1, -q, m/2, n/2] equals the
    // 3-arg InverseBetaRegularized[1 - q, m/2, n/2]; wolframscript prints the
    // 4-arg form. Only numeric n, m are handled: a symbolic m would reorder the
    // (Plus)*m product relative to wolframscript's m*(Plus) ordering.
    "FRatioDistribution" if dargs.len() == 2 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(int(0));
        }
        if q_num == 1.0 {
          return Some(infinity());
        }
      }
      let (n, m) = (dargs[0].clone(), dargs[1].clone());
      expr_to_num(&n)?;
      expr_to_num(&m)?;
      let ibr = call(
        "InverseBetaRegularized",
        vec![
          int(1),
          eval(&neg(q.clone())).ok()?,
          div2(m.clone(), int(2)),
          div2(n.clone(), int(2)),
        ],
      );
      eval(&div2(times2(m, plus2(int(-1), pow(ibr, int(-1)))), n)).ok()
    }
    // (An exact probability leaves this one alone.)
    "BorelTannerDistribution" if !is_exact_q => {
      quantile_discrete(dist_name, dargs, q, q_num)
    }
    "BinomialDistribution"
    | "PoissonDistribution"
    | "GeometricDistribution"
    | "NegativeBinomialDistribution"
    | "PascalDistribution"
    | "BetaBinomialDistribution"
    | "WaringYuleDistribution"
    | "BenfordDistribution"
    | "BernoulliDistribution"
    | "BetaNegativeBinomialDistribution"
    | "HypergeometricDistribution"
    | "LogSeriesDistribution"
    | "PolyaAeppliDistribution"
    | "SkellamDistribution"
    | "DiscreteUniformDistribution" => {
      quantile_discrete(dist_name, dargs, q, q_num)
    }
    _ => None,
  }
}

/// InverseSurvivalFunction[dist, q] — the value x with SurvivalFunction == q,
/// i.e. InverseCDF[dist, 1 - q]. For most distributions wolframscript's form
/// agrees with InverseCDF at 1 - q (so we delegate); the gamma/normal family is
/// expressed natively in the survival parametrization (upper InverseErfc /
/// InverseGammaRegularized). Returns `None` (unevaluated) for everything else.
pub fn inverse_survival_closed_form(
  dist_name: &str,
  dargs: &[Expr],
  q: &Expr,
) -> Option<Expr> {
  let q_num = expr_to_num(q)?;
  if !(0.0..=1.0).contains(&q_num) {
    return None;
  }
  let is_exact_q = !matches!(q, Expr::Real(_));

  match dist_name {
    // InverseSurvivalFunction[NormalDistribution[m, s], q]
    //   = m + Sqrt[2] s InverseErfc[2 q]
    "NormalDistribution" if dargs.is_empty() || dargs.len() == 2 => {
      let (m, s) = if dargs.is_empty() {
        (int(0), int(1))
      } else {
        (dargs[0].clone(), dargs[1].clone())
      };
      if is_exact_q {
        if q_num == 0.0 {
          return Some(infinity());
        }
        if q_num == 1.0 {
          return Some(neg_infinity());
        }
        // InverseErfc[1] = 0, so the median survival point is exactly m.
        if let Some((1, 2)) = expr_to_rational(q) {
          return eval(&m).ok();
        }
      }
      let two_q = eval(&times2(int(2), q.clone())).ok()?;
      let inverse_erfc = call1("InverseErfc", two_q);
      let sqrt2 = call1("Sqrt", int(2));
      let factors: Vec<Expr> = match &s {
        Expr::Integer(1) => vec![sqrt2, inverse_erfc],
        _ => vec![sqrt2, s.clone(), inverse_erfc],
      };
      let term = times(factors);
      // Evaluate so InverseErfc[2q] reflects for q > 1/2 (matching the Quantile
      // path), e.g. Sqrt[2] InverseErfc[3/2] -> -(Sqrt[2] InverseErfc[1/2]).
      let result = match &m {
        Expr::Integer(0) => term,
        _ => plus(vec![m.clone(), term]),
      };
      eval(&result).ok()
    }
    // InverseSurvivalFunction[GammaDistribution[a, b], q]
    //   = b InverseGammaRegularized[a, q]
    "GammaDistribution" if dargs.len() == 2 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(infinity());
        }
        if q_num == 1.0 {
          return Some(int(0));
        }
      }
      let igr =
        call("InverseGammaRegularized", vec![dargs[0].clone(), q.clone()]);
      eval(&times2(dargs[1].clone(), igr)).ok()
    }
    // ChiSquareDistribution[v] = GammaDistribution[v/2, 2]
    "ChiSquareDistribution" if dargs.len() == 1 => {
      if is_exact_q {
        if q_num == 0.0 {
          return Some(infinity());
        }
        if q_num == 1.0 {
          return Some(int(0));
        }
      }
      let igr = call(
        "InverseGammaRegularized",
        vec![div2(dargs[0].clone(), int(2)), q.clone()],
      );
      eval(&times2(int(2), igr)).ok()
    }
    // Distributions whose survival inverse shares the InverseCDF[dist, 1 - q]
    // form (verified against wolframscript): delegate to the quantile.
    "ExponentialDistribution"
    | "UniformDistribution"
    | "CauchyDistribution"
    | "LogisticDistribution"
    | "WeibullDistribution"
    | "ParetoDistribution"
    | "GumbelDistribution"
    | "LaplaceDistribution"
    | "RayleighDistribution"
    | "BinomialDistribution"
    | "PoissonDistribution"
    | "GeometricDistribution"
    | "NegativeBinomialDistribution"
    | "PascalDistribution"
    | "BetaBinomialDistribution"
    | "WaringYuleDistribution"
    | "BenfordDistribution"
    | "BetaNegativeBinomialDistribution"
    | "HypergeometricDistribution"
    | "LogSeriesDistribution"
    | "PolyaAeppliDistribution"
    | "SkellamDistribution"
    | "DiscreteUniformDistribution" => {
      let one_minus_q = eval(&minus2(int(1), q.clone())).ok()?;
      quantile_distribution_closed_form(dist_name, dargs, &one_minus_q)
    }
    _ => None,
  }
}

/// Whether a distribution takes on single values only.
pub fn is_discrete_distribution(distribution: &Expr) -> bool {
  let Expr::FunctionCall { name, args } = distribution else {
    return false;
  };
  discrete_support(name, args).is_some()
    || matches!(
      name.as_str(),
      "BernoulliDistribution"
        | "BetaBinomialDistribution"
        | "BinomialDistribution"
        | "DataDistribution"
        | "DiscreteUniformDistribution"
        | "EmpiricalDistribution"
        | "HypergeometricDistribution"
        | "LogSeriesDistribution"
        | "NegativeBinomialDistribution"
        | "PascalDistribution"
        | "ZipfDistribution"
    )
}

/// The integer support `(min, max)` of a discrete distribution; `max` is `None`
/// for unbounded support.
pub(super) fn discrete_support(
  dist_name: &str,
  dargs: &[Expr],
) -> Option<(i128, Option<i128>)> {
  let as_int = |e: &Expr| {
    expr_to_num(e)
      .filter(|v| v.fract() == 0.0)
      .map(|v| v as i128)
  };
  match dist_name {
    "BinomialDistribution" if dargs.len() == 2 => {
      Some((0, Some(as_int(&dargs[0])?)))
    }
    "PoissonDistribution" if dargs.len() == 1 => Some((0, None)),
    "GeometricDistribution" if dargs.len() == 1 => Some((0, None)),
    "NegativeBinomialDistribution" if dargs.len() == 2 => Some((0, None)),
    // Pascal support starts at the number of successes n.
    "PascalDistribution" if dargs.len() == 2 => {
      Some((as_int(&dargs[0])?, None))
    }
    // BetaBinomialDistribution[a, b, n] has finite support 0..n.
    "BetaBinomialDistribution" if dargs.len() == 3 => {
      Some((0, Some(as_int(&dargs[2])?)))
    }
    // Yule and Waring distributions: unbounded support 0..∞.
    "WaringYuleDistribution" if matches!(dargs.len(), 1 | 2) => Some((0, None)),
    "BetaNegativeBinomialDistribution" if dargs.len() == 3 => Some((0, None)),
    "PolyaAeppliDistribution" if dargs.len() == 2 => Some((0, None)),
    "LogSeriesDistribution" if dargs.len() == 1 => Some((1, None)),
    "BorelTannerDistribution" if dargs.len() == 2 => {
      Some((as_int(&dargs[1])?, None))
    }
    // n draws from m successes among t objects.
    "HypergeometricDistribution" if dargs.len() == 3 => {
      let (n, m) = (as_int(&dargs[0])?, as_int(&dargs[1])?);
      Some(((n + m - as_int(&dargs[2])?).max(0), Some(n.min(m))))
    }
    // BenfordDistribution[b] ranges over the leading digits 1..b-1.
    "BenfordDistribution" if dargs.len() == 1 => {
      Some((1, Some(as_int(&dargs[0])? - 1)))
    }
    "BernoulliDistribution" if dargs.len() == 1 => Some((0, Some(1))),
    "DiscreteUniformDistribution" if dargs.len() == 1 => match &dargs[0] {
      Expr::List(b) if b.len() == 2 => {
        Some((as_int(&b[0])?, Some(as_int(&b[1])?)))
      }
      _ => None,
    },
    _ => None,
  }
}

/// Quantile/InverseCDF for a discrete distribution: the smallest integer k in
/// the support with CDF[dist, k] >= q. q <= 0 gives the support minimum and
/// q >= 1 the support maximum (Infinity for unbounded support).
fn quantile_discrete(
  dist_name: &str,
  dargs: &[Expr],
  q: &Expr,
  q_num: f64,
) -> Option<Expr> {
  // The Skellam distribution lives on all the integers.
  let two_sided = dist_name == "SkellamDistribution" && dargs.len() == 2;
  let (kmin, kmax) = if two_sided {
    (0, None)
  } else {
    discrete_support(dist_name, dargs)?
  };
  if q_num <= 0.0 {
    return Some(if two_sided { neg_infinity() } else { int(kmin) });
  }
  if q_num >= 1.0 {
    return Some(kmax.map_or_else(infinity, int));
  }
  let dist = unevaluated(dist_name, dargs);
  // Without a closed CDF the probabilities are added up.
  let mut totals: Vec<f64> = Vec::new();
  let mut summed = |k: i128| -> Option<bool> {
    const LONGEST_SUM: i128 = 20_000;
    if two_sided || k - kmin > LONGEST_SUM {
      return None;
    }
    while (totals.len() as i128) <= k - kmin {
      let at = kmin + totals.len() as i128;
      let p = eval(&call1("N", call("PDF", vec![dist.clone(), int(at)])))
        .ok()
        .and_then(|p| try_eval_to_f64(&p))?;
      totals.push(totals.last().copied().unwrap_or(0.0) + p);
    }
    Some(totals[(k - kmin) as usize] >= q_num * (1.0 - 1e-14))
  };
  // Whether CDF[dist, k] >= q; None when that is undecided.
  let mut reached = |k: i128| -> Option<bool> {
    let cdf_k = eval(&call("CDF", vec![dist.clone(), int(k)])).ok()?;
    match &eval(&comparison(cdf_k, ComparisonOp::GreaterEqual, q.clone()))
      .ok()?
    {
      Expr::Identifier(s) if s == "True" => Some(true),
      Expr::Identifier(s) if s == "False" => Some(false),
      _ => summed(k),
    }
  };
  // Below zero, start from a point that is not reached yet.
  let mut kmin = kmin;
  if two_sided && reached(kmin)? {
    let mut step: i128 = 1;
    while reached(-step)? {
      step = step.checked_mul(2).filter(|&s| s < 1 << 60)?;
    }
    kmin = -step;
  }
  // The smallest k with CDF[dist, k] >= q. The CDF is non-decreasing, so
  // gallop up from kmin and then bisect: O(log k) CDF evaluations instead
  // of one per integer (Median[PoissonDistribution[10^6]] took 10^6 of
  // them, and the scan gave up past that).
  if reached(kmin)? {
    return Some(int(kmin));
  }
  let mut lo = kmin; // CDF[lo] < q
  let mut step: i128 = 1;
  let mut hi = loop {
    let k = kmin.checked_add(step)?;
    if let Some(m) = kmax
      && k >= m
    {
      break m;
    }
    if reached(k)? {
      break k;
    }
    lo = k;
    step = step.checked_mul(2).filter(|&s| s < 1 << 100)?;
  };
  // CDF[lo] < q <= CDF[hi] (at kmax the CDF is 1).
  while hi - lo > 1 {
    let mid = lo + (hi - lo) / 2;
    if reached(mid)? {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  Some(int(hi))
}

/// Numerical inverse-CDF for distributions whose CDF Woxi can compute
/// symbolically or numerically. Returns `Some(quantile)` if successful,
/// `None` if the head isn't recognized (caller falls back), or `Err` for
/// hard failures.
pub fn quantile_distribution_numeric(
  dist_name: &str,
  dargs: &[Expr],
  q: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  if dist_name != "ProbabilityDistribution" {
    return Ok(quantile_continuous_by_bisection(dist_name, dargs, q));
  }
  if dargs.len() != 2 {
    return Ok(None);
  }
  let q_val = match q {
    Expr::Integer(n) => *n as f64,
    Expr::Real(f) => *f,
    _ => return Ok(None),
  };
  if !(0.0..=1.0).contains(&q_val) {
    return Err(InterpreterError::EvaluationError(format!(
      "Quantile: probability {q_val} not in [0, 1]"
    )));
  }

  let Expr::List(items) = &dargs[1] else {
    return Ok(None);
  };
  if items.len() != 3 {
    return Ok(None);
  }
  let Expr::Identifier(_var) = &items[0] else {
    return Ok(None);
  };
  let lo = try_eval_to_f64(&items[1]).unwrap_or(0.0);
  let hi_expr = &items[2];
  // Bracket the upper bound; for Infinity, start with lo + 1 and expand.
  let mut hi_known = try_eval_to_f64(hi_expr);
  let hi_is_infinite = matches!(hi_expr, Expr::Identifier(n) if n == "Infinity")
    || hi_known.is_some_and(f64::is_infinite);
  if hi_is_infinite {
    hi_known = None;
  }
  let dist_expr = unevaluated("ProbabilityDistribution", dargs);
  // Helper: numeric CDF evaluation at `x`.
  let cdf_at = |x: f64| -> Option<f64> {
    let val = cdf_ast(&[dist_expr.clone(), Expr::Real(x)]).ok()?;
    try_eval_to_f64(&val)
  };

  // Establish an upper bracket. For infinite support, double until CDF ≥ q.
  let mut hi: f64 = if let Some(h) = hi_known {
    h
  } else {
    let mut h = (lo + 1.0).max(1.0);
    for _ in 0..60 {
      match cdf_at(h) {
        Some(c) if c >= q_val => break,
        _ => h *= 2.0,
      }
    }
    h
  };
  let mut lo_b = lo;
  // Bisection: ~50 iterations gives ≈1e-15 precision for any sane support.
  for _ in 0..80 {
    let mid = f64::midpoint(lo_b, hi);
    let Some(c) = cdf_at(mid) else {
      return Ok(None);
    };
    if c < q_val {
      lo_b = mid;
    } else {
      hi = mid;
    }
    if (hi - lo_b).abs() < 1e-14 {
      break;
    }
  }
  Ok(Some(Expr::Real(f64::midpoint(lo_b, hi))))
}

/// Machine-precision quantile of a continuous distribution without a
/// closed-form inverse: bisect its numeric CDF. Only machine-real
/// probabilities qualify; exact ones stay symbolic, as in wolframscript.
fn quantile_continuous_by_bisection(
  dist_name: &str,
  dargs: &[Expr],
  q: &Expr,
) -> Option<Expr> {
  let continuous = matches!(
    dist_name,
    "TriangularDistribution"
      | "ExtremeValueDistribution"
      | "ChiDistribution"
      | "MaxwellDistribution"
      | "HalfNormalDistribution"
      | "LevyDistribution"
      | "InverseGaussianDistribution"
      | "KumaraswamyDistribution"
      | "BatesDistribution"
      | "KDistribution"
      | "DavisDistribution"
      | "FisherZDistribution"
      | "FrechetDistribution"
      | "LogLogisticDistribution"
      | "WignerSemicircleDistribution"
      | "NakagamiDistribution"
      | "NoncentralChiSquareDistribution"
      | "RiceDistribution"
      | "DataDistribution"
  );
  let Expr::Real(q_val) = q else {
    return None;
  };
  let q_val = *q_val;
  if !(continuous && q_val > 0.0 && q_val < 1.0) {
    return None;
  }
  let dist = unevaluated(dist_name, dargs);
  let cdf_at = |x: f64| -> Option<f64> {
    let val = eval(&call("CDF", vec![dist.clone(), Expr::Real(x)])).ok()?;
    try_eval_to_f64(&val).filter(|c| c.is_finite())
  };
  // Bracket the quantile by doubling outwards from [-1, 1].
  let (mut lo, mut hi) = (-1.0_f64, 1.0_f64);
  let mut grown = 0;
  while cdf_at(hi)? < q_val {
    hi *= 2.0;
    grown += 1;
    if grown > 1100 {
      return None;
    }
  }
  while cdf_at(lo)? >= q_val {
    lo *= 2.0;
    grown += 1;
    if grown > 2200 {
      return None;
    }
  }
  for _ in 0..200 {
    let mid = f64::midpoint(lo, hi);
    if mid <= lo || mid >= hi {
      break;
    }
    if cdf_at(mid)? < q_val {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  Some(Expr::Real(hi))
}

/// PDF[ProbabilityDistribution[pdf_expr, {var, lo, hi}], t] substitutes `t`
/// for the dummy variable in the pdf expression, returning a piecewise that
/// is zero outside `[lo, hi]`.
/// Raw moment `E[x^k]` of `ProbabilityDistribution[pdf, {x, lo, hi}]`
/// (continuous: `Integrate[x^k pdf, {x, lo, hi}]`) or of
/// `ProbabilityDistribution[pmf, {x, lo, hi, step}]` (discrete:
/// `Sum[x^k pmf, {x, lo, hi, step}]`). `None` when the distribution is not of
/// one of these forms or the moment does not evaluate to a closed value.
pub fn probability_distribution_raw_moment(
  dargs: &[Expr],
  k: i128,
) -> Result<Option<Expr>, InterpreterError> {
  if let Some(named) = with_named_variable(dargs) {
    return probability_distribution_raw_moment(&named, k);
  }
  let [pdf, Expr::List(range)] = dargs else {
    return Ok(None);
  };
  if !matches!(range.len(), 3 | 4) || !matches!(&range[0], Expr::Identifier(_))
  {
    return Ok(None);
  }
  let integrand = times(vec![pow(range[0].clone(), int(k)), pdf.clone()]);
  let head = if range.len() == 3 { "Integrate" } else { "Sum" };
  let result = eval(&call(head, vec![integrand, Expr::List(range.clone())]))?;
  let unresolved =
    |e: &Expr| crate::syntax::expr_to_string(e).contains(&format!("{head}["));
  Ok(if unresolved(&result) {
    None
  } else {
    Some(result)
  })
}

/// `(Mean, Variance)` of a `ProbabilityDistribution[…]` from its first two
/// raw moments.
pub fn probability_distribution_mean_variance(
  dargs: &[Expr],
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  let (Some(m1), Some(m2)) = (
    probability_distribution_raw_moment(dargs, 1)?,
    probability_distribution_raw_moment(dargs, 2)?,
  ) else {
    return Ok(None);
  };
  // (The density need not be normalized.)
  let Some(mass) = probability_distribution_raw_moment(dargs, 0)? else {
    return Ok(None);
  };
  let squares = if matches!(mass, Expr::Integer(_)) {
    times(vec![minus2(mass, int(2)), pow(m1.clone(), int(2))])
  } else {
    times(vec![int(-1), pow(m1.clone(), int(2))])
  };
  let variance = eval(&plus(vec![m2, squares]))?;
  Ok(Some((m1, variance)))
}

/// The arguments of a `ProbabilityDistribution` whose range does not name a
/// symbol (`{2/3, 0, 1}`), with one in its place: the density is a constant.
fn with_named_variable(dargs: &[Expr]) -> Option<Vec<Expr>> {
  let [pdf, Expr::List(range)] = dargs else {
    return None;
  };
  if !matches!(range.len(), 3 | 4)
    || matches!(range[0], Expr::Identifier(_) | Expr::List(_))
  {
    return None;
  }
  let mut named = range.to_vec();
  named[0] = Expr::Identifier("ProbabilityDistribution`x".to_string());
  Some(vec![pdf.clone(), Expr::List(named.into())])
}

fn pdf_probability_distribution(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  use crate::functions::plot::substitute_var;
  if dargs.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "ProbabilityDistribution: missing pdf".into(),
    ));
  }
  if let Some(named) = with_named_variable(dargs) {
    return pdf_probability_distribution(&named, x);
  }
  let pdf = &dargs[0];
  // Univariate: single iterator. Multivariate PDF[…, {a, b}] isn't supported here.
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("ProbabilityDistribution", dargs), x],
    ))
  };
  if dargs.len() != 2 {
    return unevaluated(x);
  }
  let Expr::List(items) = &dargs[1] else {
    return unevaluated(x);
  };
  if items.len() != 3 {
    return unevaluated(x);
  }
  let Expr::Identifier(var) = &items[0] else {
    return unevaluated(x);
  };
  let lo = items[1].clone();
  let hi = items[2].clone();
  let density = substitute_var(pdf, var, &x);
  let cond =
    comparison3(lo, ComparisonOp::LessEqual, x, ComparisonOp::LessEqual, hi);
  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// CDF[ProbabilityDistribution[pdf, {var, lo, hi}], t] = Integrate[pdf, {var, lo, t}].
/// Returns 0 for t < lo and 1 for t > hi (piecewise).
fn cdf_probability_distribution(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("ProbabilityDistribution", dargs), x],
    ))
  };
  if dargs.len() != 2 {
    return unevaluated(x);
  }
  if let Some(named) = with_named_variable(dargs) {
    return cdf_probability_distribution(&named, x);
  }
  let pdf = &dargs[0];
  let Expr::List(items) = &dargs[1] else {
    return unevaluated(x);
  };
  if items.len() != 3 {
    return unevaluated(x);
  }
  let Expr::Identifier(var) = &items[0] else {
    return unevaluated(x);
  };
  let lo = items[1].clone();
  let integral = call(
    "Integrate",
    vec![
      pdf.clone(),
      Expr::List(vec![Expr::Identifier(var.clone()), lo, x].into()),
    ],
  );
  eval(&integral)
}

/// PDF[NormalDistribution[mu, sigma], x] = 1/(E^((-mu + x)^2/(2*sigma^2))*Sqrt[2*Pi]*sigma)
fn pdf_normal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let (mu, sigma) = match dargs.len() {
    0 => (int(0), int(1)),
    2 => (dargs[0].clone(), dargs[1].clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "NormalDistribution expects 0 or 2 arguments".into(),
      ));
    }
  };

  // 1/(E^((x - mu)^2/(2*sigma^2)) * Sqrt[2*Pi] * sigma)
  let diff = minus2(x, mu);
  let diff_sq = pow2(diff, int(2));
  let two_sigma_sq = times2(int(2), pow2(sigma.clone(), int(2)));
  let exponent = div2(diff_sq, two_sigma_sq);
  let exp_part = pow2(e(), exponent);
  let sqrt_part = sqrt(times2(int(2), pi()));
  let denominator = times2(times2(exp_part, sqrt_part), sigma);
  let result = div2(int(1), denominator);
  eval(&result)
}

/// PDF[UniformDistribution[{a, b}], x] = Piecewise[{{1/(b-a), a <= x <= b}}, 0]
fn pdf_uniform(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let (a, b) = match dargs.len() {
    0 => (int(0), int(1)),
    1 => {
      if let Expr::List(bounds) = &dargs[0] {
        if bounds.len() == 2 {
          (bounds[0].clone(), bounds[1].clone())
        } else {
          return Ok(call(
            "PDF",
            vec![unevaluated("UniformDistribution", dargs), x],
          ));
        }
      } else {
        return Ok(call(
          "PDF",
          vec![unevaluated("UniformDistribution", dargs), x],
        ));
      }
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "UniformDistribution expects 0 or 1 argument".into(),
      ));
    }
  };

  let density = eval(&div2(int(1), minus2(b.clone(), a.clone())))?;
  let cond =
    comparison3(a, ComparisonOp::LessEqual, x, ComparisonOp::LessEqual, b);

  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[ExponentialDistribution[lambda], x] = Piecewise[{{lambda*E^(-lambda*x), x >= 0}}, 0]
fn pdf_exponential(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ExponentialDistribution expects 1 argument".into(),
    ));
  }
  let lambda = dargs[0].clone();

  let density =
    eval(&div2(lambda.clone(), pow2(e(), times2(lambda, x.clone()))))?;
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));

  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[PoissonDistribution[mu], k] = Piecewise[{{mu^k/(E^mu * k!), k >= 0}}, 0]
fn pdf_poisson(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "PoissonDistribution expects 1 argument".into(),
    ));
  }
  let mu = dargs[0].clone();

  let numerator = pow2(mu.clone(), x.clone());
  let denominator = times2(pow2(e(), mu), factorial(x.clone()));
  let density = eval(&div2(numerator, denominator))?;
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));

  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[MeixnerDistribution[a, b, m, d], x] =
///   2^(2d-1) E^(b(x-m)/a) Cos[b/2]^(2d)
///     Gamma[d - I(x-m)/a] Gamma[d + I(x-m)/a] / (a Pi Gamma[2d])
/// Support is all reals (no Piecewise). Numeric points evaluate through the
/// complex Gamma factors (Chop drops the residual zero imaginary part); the
/// fully-symbolic form matches wolframscript except for the Times order of the
/// two conjugate Gamma factors.
fn pdf_meixner(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 4 {
    return Err(InterpreterError::EvaluationError(
      "MeixnerDistribution expects 4 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();
  let m = dargs[2].clone();
  let d = dargs[3].clone();

  let xm = minus2(x, m); // x - m
  let i = id_expr("I");
  let iy = div2(times2(i, xm.clone()), a.clone()); // I (x-m)/a
  let two_pow = pow2(int(2), plus2(int(-1), times2(int(2), d.clone())));
  let e_part = pow2(e(), div2(times2(b.clone(), xm), a.clone()));
  let cos_part = pow2(call1("Cos", div2(b, int(2))), times2(int(2), d.clone()));
  let g1 = gamma(minus2(d.clone(), iy.clone()));
  let g2 = gamma(plus2(d.clone(), iy));
  let numerator =
    times2(times2(times2(times2(two_pow, e_part), cos_part), g1), g2);
  let denominator = times2(times2(a, pi()), gamma(times2(int(2), d)));
  eval(&div2(numerator, denominator))
}

/// PDF[PoissonConsulDistribution[m, lam], k] =
///   Piecewise[{{(E^(-(k lam) - m) m (k lam + m)^(k-1))/k!, k >= 0}}, 0]
/// Values are exact; the symbolic form differs from wolframscript only in the
/// Times factor order of `m` vs the power (a Times-canonicalization quirk),
/// and StandardDeviation keeps the (1-lam) factor inside the Sqrt.
fn pdf_poisson_consul(
  dargs: &[Expr],
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "PoissonConsulDistribution expects 2 arguments".into(),
    ));
  }
  let m = dargs[0].clone();
  let lam = dargs[1].clone();
  let k = x.clone();

  let klam = times2(k.clone(), lam);
  let klam_m = plus2(klam.clone(), m.clone()); // k lam + m
  // E^(-(k lam) - m)
  let exp_part = pow2(e(), minus2(times2(int(-1), klam), m.clone()));
  // (k lam + m)^(-1 + k)
  let pow_part = pow2(klam_m, plus2(int(-1), k.clone()));
  let numerator = times2(times2(exp_part, m), pow_part);
  let density = eval(&div2(numerator, factorial(k.clone())))?;
  let cond = comparison(k, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[SkellamDistribution[a, b], k] =
///   (a/b)^(k/2) * E^(-a-b) * BesselI[k, 2 Sqrt[a b]]   (for all integers k).
fn pdf_skellam(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "SkellamDistribution expects 2 arguments".into(),
    ));
  }
  let (a, b) = (dargs[0].clone(), dargs[1].clone());
  let ratio_pow = pow2(div2(a.clone(), b.clone()), div2(x.clone(), int(2)));
  let exp_part = pow2(
    e(),
    plus2(times2(int(-1), a.clone()), times2(int(-1), b.clone())),
  );
  let bessel = call(
    "BesselI",
    vec![x, times2(int(2), call1("Sqrt", times2(a, b)))],
  );
  eval(&times2(times2(ratio_pow, exp_part), bessel))
}

/// CDF[SkellamDistribution[a, b], k] =
///   1 - MarcumQ[-Floor[k], Sqrt[2] Sqrt[a], Sqrt[2] Sqrt[b]].
fn cdf_skellam(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "SkellamDistribution expects 2 arguments".into(),
    ));
  }
  let (a, b) = (dargs[0].clone(), dargs[1].clone());
  let sqrt2 = call1("Sqrt", int(2));
  let marcum = call(
    "MarcumQ",
    vec![
      times2(int(-1), call1("Floor", x)),
      times2(sqrt2.clone(), call1("Sqrt", a)),
      times2(sqrt2, call1("Sqrt", b)),
    ],
  );
  eval(&minus2(int(1), marcum))
}

/// PDF[BernoulliDistribution[p], k] = Piecewise[{{1-p, k==0}, {p, k==1}}, 0]
fn pdf_bernoulli(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "BernoulliDistribution expects 1 argument".into(),
    ));
  }
  let p = dargs[0].clone();

  let one_minus_p = eval(&minus2(int(1), p.clone()))?;
  let cond0 = comparison(x.clone(), ComparisonOp::Equal, int(0));
  let cond1 = comparison(x, ComparisonOp::Equal, int(1));

  eval(&piecewise(vec![(one_minus_p, cond0), (p, cond1)], int(0)))
}

/// PDF[BinomialDistribution[n, p], k] =
///   Piecewise[{{Binomial[n, k] p^k (1-p)^(n-k), 0 <= k <= n}}, 0]
fn pdf_binomial(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "BinomialDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let p = dargs[1].clone();

  // A numeric k outside the support has no mass (and the density formula
  // would divide by zero at p = 0 or 1).
  if let (Some(k), Expr::Integer(nn)) =
    (crate::functions::math_ast::try_eval_to_f64(&x), &n)
    && matches!(&x, Expr::Integer(_) | Expr::Real(_))
    && (k < 0.0 || k > *nn as f64 || k.fract() != 0.0)
  {
    let inexact =
      crate::functions::math_ast::numeric_utils::contains_inexact_real(&p);
    return Ok(if inexact { Expr::Real(0.0) } else { int(0) });
  }
  // p = 0 or 1 puts all the mass on k = 0 or k = n (0^0 is 1 here, not
  // Indeterminate): an exact 1 or 0 inside the support.
  let pv = crate::functions::math_ast::try_eval_to_f64(&p);
  if let Some(pv) = pv.filter(|v| *v == 0.0 || *v == 1.0) {
    let mass_at = if pv == 0.0 { int(0) } else { n.clone() };
    if let (Expr::Integer(k), Expr::Integer(nn)) = (&x, &n)
      && (0..=*nn).contains(k)
    {
      let hit = if pv == 0.0 { *k == 0 } else { k == nn };
      return Ok(int(i128::from(hit)));
    }
    if matches!(&p, Expr::Integer(_))
      && !matches!(&x, Expr::Integer(_) | Expr::Real(_))
    {
      let cond = Expr::Comparison {
        operands: vec![x, mass_at],
        operators: vec![ComparisonOp::Equal],
      };
      return eval(&piecewise(vec![(int(1), cond)], int(0)));
    }
  }

  // The powers of a machine probability can underflow where the mass is an
  // ordinary number (`n = 2000`, `p = 0.5`, `k = 1000`), so they are taken
  // in arbitrary precision.
  if let (Expr::Integer(nn), Some(k), Some(pv)) = (
    &n,
    crate::functions::math_ast::try_eval_to_f64(&x)
      .filter(|_| matches!(&x, Expr::Integer(_) | Expr::Real(_))),
    pv.filter(|_| matches!(&p, Expr::Real(_))),
  ) && k * pv.ln() + (*nn as f64 - k) * (1.0 - pv).ln()
    < f64::MIN_POSITIVE.ln()
  {
    let k = Expr::Integer(k as i128);
    let exact_p = call(
      "SetPrecision",
      vec![p.clone(), Expr::Identifier("Infinity".into())],
    );
    let exact_p = eval(&exact_p)?;
    let exact_q = eval(&minus2(int(1), exact_p.clone()))?;
    let mass = times2(
      call("Binomial", vec![n.clone(), k.clone()]),
      times2(
        pow2(exact_p, k.clone()),
        pow2(exact_q, eval(&minus2(n.clone(), k))?),
      ),
    );
    if let Ok(value) =
      crate::functions::math_ast::numerical::n_eval_arbitrary(&mass, 30.0)
      && let Some(v) = crate::functions::math_ast::try_eval_to_f64(&value)
    {
      return Ok(Expr::Real(v));
    }
  }

  let binom = call("Binomial", vec![n.clone(), x.clone()]);
  let p_k = pow2(p.clone(), x.clone());
  // (1 - p)^(n - k); pre-evaluate the base and exponent so they collapse.
  let q_nk = pow2(
    eval(&minus2(int(1), p))?,
    eval(&minus2(n.clone(), x.clone()))?,
  );
  let density = eval(&times2(binom, times2(p_k, q_nk)))?;
  // 0 <= k <= n.
  let cond = Expr::Comparison {
    operands: vec![int(0), x, n],
    operators: vec![ComparisonOp::LessEqual, ComparisonOp::LessEqual],
  };
  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[HypergeometricDistribution[n, ns, nt], k] =
///   Piecewise[
///     {{Binomial[ns, k]*Binomial[nt-ns, n-k]/Binomial[nt, n], 0 <= k <= n}},
///     0]
/// (For non-trivial parameter constraints, the support is
///  max(0, n + ns - nt) <= k <= min(n, ns); when the implicit bounds are
///  automatically satisfied (e.g. n <= ns and n + ns <= nt), the
///  Piecewise condition collapses to 0 <= k <= n.)
fn pdf_hypergeometric(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "HypergeometricDistribution expects 3 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let ns = dargs[1].clone();
  let nt = dargs[2].clone();

  let binom = |a: Expr, b: Expr| call("Binomial", vec![a, b]);
  // Pre-evaluate the density expression so e.g. Binomial[100 - 50, ...]
  // collapses to Binomial[50, ...]. Piecewise holds its arguments, so we
  // can't rely on a subsequent global pass to simplify these.
  let numerator = times2(
    binom(ns.clone(), x.clone()),
    binom(
      eval(&minus2(nt.clone(), ns))?,
      eval(&minus2(n.clone(), x.clone()))?,
    ),
  );
  let denominator = eval(&binom(nt, n.clone()))?;
  let density = eval(&div2(numerator, denominator))?;
  // Build 0 <= k <= n as a single chained comparison.
  let cond = Expr::Comparison {
    operands: vec![int(0), x, n],
    operators: vec![ComparisonOp::LessEqual, ComparisonOp::LessEqual],
  };
  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[FisherHypergeometricDistribution[n, ns, nt, w], k] for explicit
/// counts and a numeric point k: the hypergeometric weight of k successes
/// times the odds ratio w^k, normalized over the possible k. `None` for
/// symbolic counts or a symbolic k.
fn pdf_fisher_hypergeometric(dargs: &[Expr], x: &Expr) -> Option<Expr> {
  /// Largest sample size whose normalizing sum is written out.
  const MAX_DRAWS: i128 = 1000;
  let [Expr::Integer(n), Expr::Integer(ns), Expr::Integer(nt), odds] = dargs
  else {
    return None;
  };
  let (n, ns, nt) = (*n, *ns, *nt);
  if n < 1 || n > nt || n > MAX_DRAWS || ns < 0 || ns > nt {
    return None;
  }
  if try_eval_to_f64(odds).is_some_and(|w| w <= 0.0) {
    return None;
  }
  let point = try_eval_to_f64(x)?;
  let low = (n + ns - nt).max(0);
  let high = n.min(ns);
  if point.fract() != 0.0 || point < low as f64 || point > high as f64 {
    return Some(int(0));
  }
  let k = point as i128;
  // The common factor w^low is left out of every weight, so the ratio is in
  // lowest terms.
  let weight = |j: i128| {
    times2(
      times2(
        call("Binomial", vec![int(ns), int(j)]),
        call("Binomial", vec![int(nt - ns), int(n - j)]),
      ),
      pow2(odds.clone(), int(j - low)),
    )
  };
  let total = call("Plus", (low..=high).map(weight).collect());
  eval(&div2(weight(k), total)).ok()
}

/// PDF[BinormalDistribution[rho], {x, y}],
/// PDF[BinormalDistribution[{sigma1, sigma2}, rho], {x, y}],
/// PDF[BinormalDistribution[{mu1, mu2}, {sigma1, sigma2}, rho], {x, y}]:
///   PDF = exp(-Q / (2 (1 - rho^2))) / (2 Pi sigma1 sigma2 Sqrt[1 - rho^2])
/// where Q is the standardized quadratic form
///   ((x - mu1)/sigma1)^2
///   - 2 rho ((x - mu1)/sigma1) ((y - mu2)/sigma2)
///   + ((y - mu2)/sigma2)^2.
fn pdf_binormal(dargs: &[Expr], xy: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |xy: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("BinormalDistribution", dargs), xy],
    ))
  };
  let Expr::List(coords) = &xy else {
    return unevaluated(xy);
  };
  if coords.len() != 2 {
    return unevaluated(xy);
  }
  let x = coords[0].clone();
  let y = coords[1].clone();
  let (mu1, mu2, sigma1, sigma2, rho) = match dargs.len() {
    1 => (int(0), int(0), int(1), int(1), dargs[0].clone()),
    2 => {
      let Expr::List(sigmas) = &dargs[0] else {
        return Err(InterpreterError::EvaluationError(
          "BinormalDistribution: expected {sigma1, sigma2}".into(),
        ));
      };
      if sigmas.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "BinormalDistribution: expected {sigma1, sigma2}".into(),
        ));
      }
      (
        int(0),
        int(0),
        sigmas[0].clone(),
        sigmas[1].clone(),
        dargs[1].clone(),
      )
    }
    3 => {
      let (Expr::List(mus), Expr::List(sigmas)) = (&dargs[0], &dargs[1]) else {
        return Err(InterpreterError::EvaluationError(
          "BinormalDistribution: expected {mu1, mu2}, {sigma1, sigma2}".into(),
        ));
      };
      if mus.len() != 2 || sigmas.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "BinormalDistribution: expected {mu1, mu2}, {sigma1, sigma2}".into(),
        ));
      }
      (
        mus[0].clone(),
        mus[1].clone(),
        sigmas[0].clone(),
        sigmas[1].clone(),
        dargs[2].clone(),
      )
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "BinormalDistribution expects 1, 2, or 3 arguments".into(),
      ));
    }
  };
  // Standardized coordinates u = (x - mu1)/sigma1, v = (y - mu2)/sigma2.
  let u = div2(minus2(x, mu1), sigma1.clone());
  let v = div2(minus2(y, mu2), sigma2.clone());
  // Q = u^2 - 2 rho u v + v^2
  let q = plus2(
    minus2(
      pow2(u.clone(), int(2)),
      times2(int(2), times2(rho.clone(), times2(u, v.clone()))),
    ),
    pow2(v, int(2)),
  );
  // exponent = -Q / (2 (1 - rho^2))
  let one_minus_rho_sq = minus2(int(1), pow2(rho.clone(), int(2)));
  let _ = &rho;
  // -Q on its own first, so the sign spreads over Q's terms.
  let neg_q = eval(&times2(int(-1), q))?;
  let exponent = div2(neg_q, times2(int(2), one_minus_rho_sq.clone()));
  // PDF = E^exponent / (2 Pi Sqrt[1 - rho^2] sigma1 sigma2)
  let denom = times2(
    times2(int(2), pi()),
    times2(sqrt(one_minus_rho_sq), times2(sigma1, sigma2)),
  );
  let numer = pow2(e(), exponent);
  eval(&div2(numer, denom))
}

/// PDF[CauchyDistribution[a, b], x] = 1/(Pi*b*(1+((x-a)/b)^2))
fn pdf_cauchy(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let (a, b) = match dargs.len() {
    0 => (int(0), int(1)),
    2 => (dargs[0].clone(), dargs[1].clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "CauchyDistribution expects 0 or 2 arguments".into(),
      ));
    }
  };
  // 1 / (Pi * b * (1 + ((x - a) / b)^2))
  let diff = minus2(x, a);
  let ratio = div2(diff, b.clone());
  let denom = times2(times2(pi(), b), plus2(int(1), pow2(ratio, int(2))));
  eval(&div2(int(1), denom))
}

/// PDF[GeometricDistribution[p], k] = Piecewise[{{(1-p)^k * p, k >= 0}}, 0]
fn pdf_geometric(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "GeometricDistribution expects 1 argument".into(),
    ));
  }
  let p = dargs[0].clone();
  let one_minus_p = minus2(int(1), p.clone());
  let density = eval(&times2(pow2(one_minus_p, x.clone()), p))?;
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[LogSeriesDistribution[t], k] =
///   Piecewise[{{-(t^k/(k*Log[1 - t])), k >= 1}}, 0]
fn pdf_log_series(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "LogSeriesDistribution expects 1 argument".into(),
    ));
  }
  let t = dargs[0].clone();
  let log_1mt = call1("Log", minus2(int(1), t.clone()));
  let density = times2(
    int(-1),
    div2(pow2(t, x.clone()), times2(x.clone(), log_1mt)),
  );
  // For a concrete integer k, pick the branch directly. Feeding k = 0 through
  // the piecewise would evaluate the density (k in the denominator) and emit a
  // spurious Power::infy message even though the 0 branch is selected.
  if let Expr::Integer(k) = &x {
    return if *k >= 1 { eval(&density) } else { Ok(int(0)) };
  }
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(1));
  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[NakagamiDistribution[m, w], x] = Piecewise[{{
///   (2 (m/w)^m x^(-1 + 2 m))/(E^((m x^2)/w) Gamma[m]), x > 0}}, 0]
fn pdf_nakagami(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "NakagamiDistribution expects 2 arguments".into(),
    ));
  }
  let m = dargs[0].clone();
  let w = dargs[1].clone();
  // numerator = 2 (m/w)^m x^(-1 + 2 m)
  let numer = times2(
    times2(int(2), pow2(div2(m.clone(), w.clone()), m.clone())),
    pow2(x.clone(), plus2(int(-1), times2(int(2), m.clone()))),
  );
  // denominator = E^((m x^2)/w) Gamma[m]
  let denom = times2(
    pow2(e(), div2(times2(m.clone(), pow2(x.clone(), int(2))), w)),
    gamma(m),
  );
  let density = div2(numer, denom);
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// CDF[NakagamiDistribution[m, w], x] =
///   Piecewise[{{GammaRegularized[m, 0, (m x^2)/w], x > 0}}, 0]
fn cdf_nakagami(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "NakagamiDistribution expects 2 arguments".into(),
    ));
  }
  let m = dargs[0].clone();
  let w = dargs[1].clone();
  let value = call(
    "GammaRegularized",
    vec![
      m.clone(),
      int(0),
      div2(times2(m, pow2(x.clone(), int(2))), w),
    ],
  );
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// PDF[LogLogisticDistribution[g, s], x] =
///   Piecewise[{{(g x^(-1 + g))/(s^g (1 + (x/s)^g)^2), x > 0}}, 0]
fn pdf_log_logistic(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LogLogisticDistribution expects 2 arguments".into(),
    ));
  }
  let g = dargs[0].clone();
  let s = dargs[1].clone();
  // numerator = g x^(-1 + g)
  let numer = times2(g.clone(), pow2(x.clone(), plus2(int(-1), g.clone())));
  // denominator = s^g (1 + (x/s)^g)^2
  let denom = times2(
    pow2(s.clone(), g.clone()),
    pow2(plus2(int(1), pow2(div2(x.clone(), s), g)), int(2)),
  );
  let density = div2(numer, denom);
  // Concrete x <= 0 is outside the support. Evaluating the density there would
  // raise x^(-1 + g) (or (x/s)^g) at x = 0 for g < 1 and emit a spurious
  // Power::infy message even though the piecewise selects the 0 branch.
  if let Some(xv) = expr_to_num(&x)
    && xv <= 0.0
  {
    return Ok(int(0));
  }
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// CDF[LogLogisticDistribution[g, s], x] =
///   Piecewise[{{(1 + (x/s)^(-g))^(-1), x > 0}}, 0]
fn cdf_log_logistic(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LogLogisticDistribution expects 2 arguments".into(),
    ));
  }
  let g = dargs[0].clone();
  let s = dargs[1].clone();
  let value = pow2(
    plus2(int(1), pow2(div2(x.clone(), s), times2(int(-1), g))),
    int(-1),
  );
  // Concrete x <= 0 is outside the support; return 0 directly. At x = 0 the
  // value has (x/s)^(-g) = 0^(-g), which would emit a spurious Power::infy
  // message even though the piecewise selects the 0 branch.
  if let Some(xv) = expr_to_num(&x)
    && xv <= 0.0
  {
    return Ok(int(0));
  }
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// ─── CDF ──────────────────────────────────────────────────────────────

/// CDF[dist, x] - Cumulative distribution function
/// Distributions whose sample value is itself a list (a single multivariate
/// point), so a list argument to PDF/CDF must NOT be threaded over.
/// The sides `(min, max)` of `UniformDistribution[{{a, b}, …}]` over a box.
fn uniform_box(name: &str, dargs: &[Expr]) -> Option<Vec<(Expr, Expr)>> {
  let ("UniformDistribution", [Expr::List(sides)]) = (name, dargs) else {
    return None;
  };
  if sides.is_empty() {
    return None;
  }
  sides
    .iter()
    .map(|side| match side {
      Expr::List(ends) if ends.len() == 2 => {
        Some((ends[0].clone(), ends[1].clone()))
      }
      _ => None,
    })
    .collect()
}

/// The independent components of a multivariate distribution made of such: a
/// uniform one over a box, or a product.
pub fn independent_components(dist: &Expr) -> Option<Vec<Expr>> {
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  if let Some(sides) = uniform_box(name, args) {
    let side =
      |(a, b)| call1("UniformDistribution", Expr::List(vec![a, b].into()));
    return Some(sides.into_iter().map(side).collect());
  }
  // (A factor `{dist, n}` stands for n of them.)
  (name == "ProductDistribution"
    && !args.is_empty()
    && args.iter().all(|a| {
      matches!(a, Expr::FunctionCall { name, args }
        if name.ends_with("Distribution")
          && uniform_box(name, args).is_none()
          && !is_multivariate_distribution(name))
    }))
  .then(|| args.to_vec())
}

/// The density (or, if `cumulative`, the distribution function) of the
/// uniform distribution over a box at a point.
fn uniform_box_value(
  sides: &[(Expr, Expr)],
  point: &Expr,
  cumulative: bool,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::List(xs) = point else {
    return None;
  };
  if xs.len() != sides.len() {
    return None;
  }
  let not_negative = |hi: &Expr, lo: &Expr| {
    comparison(
      minus2(hi.clone(), lo.clone()),
      ComparisonOp::GreaterEqual,
      int(0),
    )
  };
  let mut conditions: Vec<Expr> = xs
    .iter()
    .zip(sides)
    .map(|(x, (a, _))| not_negative(x, a))
    .collect();
  let volume = times(
    sides
      .iter()
      .map(|(a, b)| minus2(b.clone(), a.clone()))
      .collect(),
  );
  let value = if cumulative {
    let covered = xs.iter().zip(sides).map(|(x, (a, b))| {
      minus2(call("Min", vec![b.clone(), x.clone()]), a.clone())
    });
    div2(times(covered.collect()), volume)
  } else {
    conditions
      .extend(xs.iter().zip(sides).map(|(x, (_, b))| not_negative(b, x)));
    div2(int(1), volume)
  };
  Some(eval(&piecewise(
    vec![(value, call("And", conditions))],
    int(0),
  )))
}

/// A Dirichlet distribution with two parameters at `{x}` is a beta
/// distribution at `x`.
fn one_component_dirichlet(args: &[Expr]) -> Option<[Expr; 2]> {
  let [Expr::FunctionCall { name, args: params }, Expr::List(point)] = args
  else {
    return None;
  };
  let ([Expr::List(shapes)], [x]) = (&params[..], &point[..]) else {
    return None;
  };
  (name == "DirichletDistribution" && shapes.len() == 2)
    .then(|| [call("BetaDistribution", shapes.to_vec()), x.clone()])
}

/// The probability that every component of a multinomial or negative
/// multinomial variable exceeds its bound, for numbers throughout.
fn joint_survival(
  dist: &Expr,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let (Expr::FunctionCall { name, args }, Expr::List(xs)) = (dist, x) else {
    return Ok(None);
  };
  let [n, Expr::List(probs)] = &args[..] else {
    return Ok(None);
  };
  let numeric = |e: &Expr| crate::functions::predicate_ast::is_numeric_q(e);
  if xs.len() != probs.len()
    || xs.len() > 8
    || !numeric(n)
    || !probs.iter().chain(xs.iter()).all(numeric)
  {
    return Ok(None);
  }
  let Some(bounds) = xs
    .iter()
    .map(|x| try_eval_to_f64(x).map(f64::floor))
    .collect::<Option<Vec<f64>>>()
  else {
    return Ok(None);
  };
  match (name.as_str(), n) {
    (
      "MultinomialDistribution" | "MultivariateHypergeometricDistribution",
      Expr::Integer(total @ 0..=60),
    ) => {
      // Every way to share the trials with each count over its bound.
      fn share(
        left: i128,
        lows: &[i128],
        counts: &mut Vec<i128>,
        out: &mut Vec<Vec<i128>>,
      ) {
        let Some((low, rest)) = lows.split_first() else {
          return;
        };
        if rest.is_empty() {
          if left >= *low {
            counts.push(left);
            out.push(counts.clone());
            counts.pop();
          }
          return;
        }
        for k in *low..=left {
          counts.push(k);
          share(left - k, rest, counts, out);
          counts.pop();
        }
      }
      let lows: Vec<i128> =
        bounds.iter().map(|b| (*b + 1.0).max(0.0) as i128).collect();
      let mut points = Vec::new();
      share(*total, &lows, &mut Vec::new(), &mut points);
      let terms = points
        .into_iter()
        .map(|p| {
          if name == "MultivariateHypergeometricDistribution" {
            let choose =
              |m: Expr, k: i128| call("Binomial", vec![m, Expr::Integer(k)]);
            let ways = probs
              .iter()
              .zip(p)
              .map(|(m, k)| choose(m.clone(), k))
              .collect();
            return eval(&div2(
              times(ways),
              choose(plus(probs.to_vec()), *total),
            ));
          }
          let point = Expr::List(p.into_iter().map(Expr::Integer).collect());
          crate::evaluator::evaluate_function_call_ast(
            "PDF",
            &[dist.clone(), point],
          )
        })
        .collect::<Result<Vec<_>, _>>()?;
      eval(&plus(terms)).map(Some)
    }
    ("NegativeMultinomialDistribution", _) => {
      let bounded: Vec<usize> =
        (0..xs.len()).filter(|&i| bounds[i] >= 0.0).collect();
      // Inclusion and exclusion over the components below their bounds.
      let mut terms = vec![int(1)];
      for mask in 1u32..1 << bounded.len() {
        let chosen: Vec<usize> = bounded
          .iter()
          .enumerate()
          .filter(|(bit, _)| mask >> bit & 1 == 1)
          .map(|(_, i)| *i)
          .collect();
        let others = (0..xs.len())
          .filter(|i| !chosen.contains(i))
          .map(|i| neg(probs[i].clone()));
        let rest = plus(std::iter::once(int(1)).chain(others).collect());
        let marginal = chosen
          .iter()
          .map(|&i| eval(&div2(probs[i].clone(), rest.clone())))
          .collect::<Result<Vec<_>, _>>()?;
        let value = cdf_negative_multinomial(
          &[n.clone(), Expr::List(marginal.into())],
          Expr::List(chosen.iter().map(|&i| xs[i].clone()).collect()),
        )?;
        terms.push(if chosen.len() % 2 == 1 {
          neg(value)
        } else {
          value
        });
      }
      eval(&plus(terms)).map(Some)
    }
    _ => Ok(None),
  }
}

fn is_multivariate_distribution(name: &str) -> bool {
  matches!(
    name,
    "MultinormalDistribution"
      | "BinormalDistribution"
      | "MultivariatePoissonDistribution"
      | "MultinomialDistribution"
      | "NegativeMultinomialDistribution"
      | "DirichletDistribution"
      | "ProductDistribution"
      | "CopulaDistribution"
      | "MultivariateTDistribution"
      | "MultivariateHypergeometricDistribution"
  )
}

pub fn cdf_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  at_compound_point("CDF", cdf_ast_at_point, args)
}

fn cdf_ast_at_point(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // (A ratio of squares is never negative.)
  if let [Expr::FunctionCall { name, .. }, x] = args
    && name == "NoncentralFRatioDistribution"
    && try_eval_to_f64(x).is_some_and(|x| x <= 0.0)
  {
    return Ok(int(0));
  }
  if let [Expr::FunctionCall { name, args: params }, x] = args
    && name == "ArcSinDistribution"
    && let [Expr::List(bounds)] = &params[..]
    && bounds.len() == 2
    && try_eval_to_f64(x)
      .zip(try_eval_to_f64(&bounds[0]))
      .is_some_and(|(x, start)| x < start)
  {
    return Ok(int(0));
  }
  if let [dist, x] = args
    && let Some(value) =
      crate::functions::math_ast::process_slices::probability(dist, x, true)
  {
    return Ok(value);
  }
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "CDF expects 1 or 2 arguments".into(),
    ));
  }

  if args.len() == 1 {
    return distribution_operator_form("CDF", &args[0], cdf_ast);
  }

  if let Some(beta) = one_component_dirichlet(args) {
    return cdf_ast(&beta);
  }
  let dist = &args[0];
  if let Expr::FunctionCall { name, args: params } = dist
    && let Some(found) =
      super::derived_distributions::derived_cumulative(name, params, &args[1])
  {
    return Ok(found);
  }

  // CDF over process time slices delegates to the slice distribution.
  if args.len() == 2
    && let Expr::CurriedCall { func, args: targs } = dist
    && let Expr::FunctionCall { name, args: dargs } = func.as_ref()
    && targs.len() == 1
    && let Some(slice) = process_slice_distribution(name, dargs, &targs[0])
  {
    return cdf_ast(&[slice, args[1].clone()]);
  }

  let (dist_name, dargs) = match dist {
    Expr::FunctionCall { name, args: dargs } => {
      (name.as_str(), dargs.as_slice())
    }
    _ => {
      return Ok(unevaluated("CDF", args));
    }
  };

  if args.len() == 1 {
    return Ok(unevaluated("CDF", args));
  }
  if let Some(r) =
    crate::functions::math_ast::extended_distributions::extended_property(
      "CDF",
      dist_name,
      dargs,
      Some(&args[1]),
    )
  {
    return r;
  }
  if let Some(r) =
    crate::functions::math_ast::numeric_distributions::numeric_distribution_property(
      "CDF", dist_name, dargs, &args[1],
    )
  {
    return r;
  }

  if dist_name == "SmoothKernelDistribution" {
    return Ok(
      smooth_kernel_value(dargs, &args[1], true)
        .unwrap_or_else(|| unevaluated("CDF", args)),
    );
  }

  // CDF[ReliabilityDistribution[…], t] = 1 - SurvivalFunction[…, t].
  if dist_name == "ReliabilityDistribution" {
    return Ok(match reliability_distribution_survival(dargs, &args[1])? {
      Some(s) => eval(&minus2(int(1), s))?,
      None => unevaluated("CDF", args),
    });
  }

  if dist_name == "TruncatedDistribution"
    && let Some(value) = truncated_distribution_value("CDF", dist, &args[1])?
  {
    return Ok(value);
  }

  // Censoring clamps rather than discards, so the CDF is held at 0 below the
  // range and at 1 from its top on.
  if dist_name == "CensoredDistribution"
    && let Some(value) = censored_distribution_value("CDF", dist, &args[1])?
  {
    return Ok(value);
  }

  // CDF[MixtureDistribution[{w1, …}, {d1, …}], x] is the weight-normalized sum
  // of the component CDFs: Σ w_i CDF[d_i, x] / Σ w_i.
  if dist_name == "MixtureDistribution" && dargs.len() == 2 {
    let x = args[1].clone();
    return Ok(
      mixture_weighted_component_quantity(dargs, |d| {
        cdf_ast(&[d.clone(), x.clone()])
      })?
      .unwrap_or_else(|| unevaluated("CDF", args)),
    );
  }

  // ErlangDistribution[k, λ] == GammaDistribution[k, 1/λ]
  if dist_name == "ErlangDistribution" && dargs.len() == 2 {
    let gamma = call("GammaDistribution", erlang_gamma_dargs(dargs)?);
    return cdf_ast(&[gamma, args[1].clone()]);
  }

  if let Some(sides) = uniform_box(dist_name, dargs) {
    return uniform_box_value(&sides, &args[1], true)
      .unwrap_or_else(|| Ok(unevaluated("CDF", args)));
  }

  // For a univariate distribution, a list of values means "evaluate the CDF at
  // each point" — thread over it. (Multivariate distributions take a list as a
  // single point, so they are excluded.) Without this, discrete CDFs built as
  // a Piecewise leak a list into the Piecewise condition.
  if let Expr::List(xs) = &args[1]
    && !is_multivariate_distribution(dist_name)
  {
    let results: Result<Vec<Expr>, InterpreterError> = xs
      .iter()
      .map(|xi| cdf_ast(&[args[0].clone(), xi.clone()]))
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  let x = args[1].clone();

  match dist_name {
    "ProbabilityDistribution" => cdf_probability_distribution(dargs, x),
    "MarchenkoPasturDistribution" => cdf_marchenko_pastur(dargs, x),
    "BenfordDistribution" => cdf_benford(dargs, x),
    "BenktanderWeibullDistribution" => cdf_benktander_weibull(dargs, x),
    "SinghMaddalaDistribution" => cdf_singh_maddala(dargs, x),
    "DagumDistribution" if let [p, a, b] = dargs => {
      let body = pow2(
        plus2(int(1), pow2(div2(x.clone(), b.clone()), neg(a.clone()))),
        neg(p.clone()),
      );
      let cond = comparison(x, ComparisonOp::Greater, int(0));
      eval(&piecewise(vec![(body, cond)], int(0)))
    }
    "HypergeometricDistribution"
      if let (
        [Expr::Integer(n), Expr::Integer(ns), Expr::Integer(nt)],
        Some(at),
      ) = (dargs, try_eval_to_f64(&x))
        && 0 <= *n
        && *n <= *nt
        && *n <= 10_000
        && (0..=*nt).contains(ns) =>
    {
      // The probabilities up to the point, from the smallest count on.
      let least = (*n + *ns - *nt).max(0);
      let most = (*n).min(*ns);
      let last = at.floor();
      if last < least as f64 {
        return Ok(int(0));
      }
      if last >= most as f64 {
        return Ok(int(1));
      }
      let choose = super::number_theory::binomial_coeff_big;
      let total: BigInt = (least..=last as i128)
        .map(|k| choose(*ns, k) * choose(*nt - *ns, *n - k))
        .sum();
      let value = crate::functions::math_ast::make_rational_expr(
        &total,
        &choose(*nt, *n),
      );
      if matches!(x, Expr::Real(_)) {
        eval(&call1("N", value))
      } else {
        Ok(value)
      }
    }
    "UniformSumDistribution" => cdf_uniform_sum(dargs, x),
    "BetaBinomialDistribution" => cdf_beta_binomial(dargs, x),
    "BetaPrimeDistribution" => cdf_beta_prime(dargs, x),
    "NoncentralChiSquareDistribution" => cdf_noncentral_chi_square(dargs, x),
    "ExponentialPowerDistribution" => cdf_exponential_power(dargs, x),
    "RiceDistribution" => cdf_rice(dargs, x),
    "MinStableDistribution" => cdf_min_stable(dargs, x),
    "MaxStableDistribution" => cdf_max_stable(dargs, x),
    "TriangularDistribution" => cdf_triangular(dargs, x),
    "MaxwellDistribution" => cdf_maxwell(dargs, x),
    "BirnbaumSaundersDistribution" => cdf_birnbaum_saunders(dargs, x),
    "LevyDistribution" => cdf_levy(dargs, x),
    "LindleyDistribution" => cdf_lindley(dargs, x),
    "WignerSemicircleDistribution" => cdf_wigner_semicircle(dargs, x),
    "SechDistribution" => cdf_sech(dargs, x),
    "MoyalDistribution" => cdf_moyal(dargs, x),
    "BenktanderGibratDistribution" => cdf_benktander_gibrat(dargs, x),
    "GumbelDistribution" => cdf_gumbel(dargs, x),
    "SkewNormalDistribution" => cdf_skew_normal(dargs, x),
    "NormalDistribution" => cdf_normal(dargs, x),
    "DataDistribution" => match histogram_pdf_cdf(dargs, &x, true)
      .or_else(|| kernel_mixture_pdf_cdf(dargs, &x, true))
      .or_else(|| data_distribution_pdf_cdf(dargs, &x, true).map(Ok))
    {
      Some(v) => v,
      None => Ok(call("CDF", vec![unevaluated("DataDistribution", dargs), x])),
    },
    "UniformDistribution" => cdf_uniform(dargs, x),
    "ExponentialDistribution" => cdf_exponential(dargs, x),
    "PoissonDistribution" => cdf_poisson(dargs, x),
    "SkellamDistribution" => cdf_skellam(dargs, x),
    "HypoexponentialDistribution" => cdf_hypoexponential(dargs, x),
    "CoxianDistribution" => cdf_coxian(dargs, x),
    "HyperexponentialDistribution" => cdf_hyperexponential(dargs, x),
    "BeniniDistribution" => cdf_benini(dargs, x),
    "HotellingTSquareDistribution" => cdf_hotelling(dargs, x),
    "TukeyLambdaDistribution" => tukey_lambda_pdf_cdf(dargs, x, false),
    "TsallisQGaussianDistribution" => tsallis_qgaussian_cdf(dargs, x),
    "FailureDistribution" => cdf_failure_distribution(dargs, x),
    "FirstPassageTimeDistribution" => cdf_first_passage(dargs, x),
    "BernoulliDistribution" => cdf_bernoulli(dargs, x),
    "BinomialDistribution" => cdf_binomial(dargs, x),
    "NegativeBinomialDistribution" => cdf_negative_binomial(dargs, x),
    "PascalDistribution" => cdf_pascal(dargs, x),
    "InverseGammaDistribution" => cdf_inverse_gamma(dargs, x),
    "GammaDistribution" => cdf_gamma(dargs, x),
    "BetaDistribution" => cdf_beta(dargs, x),
    "KumaraswamyDistribution" => cdf_kumaraswamy(dargs, x),
    "BatesDistribution" => Ok(
      bates_piecewise(dargs, &x, true)
        .unwrap_or_else(|| unevaluated("CDF", args)),
    ),
    "KDistribution" => Ok(
      k_distribution(dargs, Some(x), true)
        .unwrap_or_else(|| unevaluated("CDF", args)),
    ),
    "FisherZDistribution" => {
      Ok(fisher_z(dargs, x, true).unwrap_or_else(|| unevaluated("CDF", args)))
    }
    "PowerDistribution" => cdf_power(dargs, x),
    "PERTDistribution" => cdf_pert(dargs, x),
    "ExpGammaDistribution" => cdf_expgamma(dargs, x),
    "LogGammaDistribution" => cdf_loggamma(dargs, x),
    "LogNormalDistribution" => cdf_lognormal(dargs, x),
    "ChiSquareDistribution" => cdf_chi_square(dargs, x),
    "ParetoDistribution" => cdf_pareto(dargs, x),
    "WeibullDistribution" => cdf_weibull(dargs, x),
    "GeometricDistribution" => cdf_geometric(dargs, x),
    "LogSeriesDistribution" => cdf_log_series(dargs, x),
    "NakagamiDistribution" => cdf_nakagami(dargs, x),
    "LogLogisticDistribution" => cdf_log_logistic(dargs, x),
    "CauchyDistribution" => cdf_cauchy(dargs, x),
    "DiscreteUniformDistribution" => cdf_discrete_uniform(dargs, x),
    "LaplaceDistribution" => cdf_laplace(dargs, x),
    "RayleighDistribution" => cdf_rayleigh(dargs, x),
    "NegativeMultinomialDistribution" => cdf_negative_multinomial(dargs, x),
    "HalfNormalDistribution" => cdf_half_normal(dargs, x),
    "ChiDistribution" => cdf_chi(dargs, x),
    "LogisticDistribution" => cdf_logistic(dargs, x),
    "InverseChiSquareDistribution" => cdf_inverse_chi_square(dargs, x),
    "FrechetDistribution" => cdf_frechet(dargs, x),
    "ExtremeValueDistribution" => cdf_extreme_value(dargs, x),
    "GompertzMakehamDistribution" => cdf_gompertz_makeham(dargs, x),
    "InverseGaussianDistribution" => cdf_inverse_gaussian(dargs, x),
    "StableDistribution" => cdf_stable(dargs, x),
    "StudentTDistribution" => cdf_student_t(dargs, x),
    "NoncentralStudentTDistribution" => Ok(cdf_noncentral_student_t(dargs, x)),
    "FRatioDistribution" => cdf_f_ratio(dargs, x),
    "WaringYuleDistribution" => cdf_waring_yule(dargs, x),
    "BetaNegativeBinomialDistribution" | "PolyaAeppliDistribution"
      if discrete_support(dist_name, dargs).is_some()
        && dargs.iter().all(|a| try_eval_to_f64(a).is_some())
        && matches!(x, Expr::Integer(k) if k <= 200) =>
    {
      let Expr::Integer(last) = x else {
        unreachable!()
      };
      let dist = unevaluated(dist_name, dargs);
      let terms = (0..=last)
        .map(|k| pdf_ast(&[dist.clone(), int(k)]))
        .collect::<Result<Vec<_>, _>>()?;
      eval(&plus(terms))
    }
    "ZipfDistribution" => cdf_zipf(dargs, x),
    "JohnsonDistribution" => cdf_johnson(dargs, x),
    "MultinormalDistribution" => cdf_multinormal(dargs, &x),
    _ => Ok(unevaluated("CDF", args)),
  }
}

/// CDF[MultinormalDistribution[mu, sigma], {x1, …, xn}], following
/// wolframscript's three-way split:
///
/// * A covariance matrix that is numeric but not symmetric positive
///   definite is rejected outright with `posdefprm` — the distribution
///   does not exist, so no consumer of it evaluates.
/// * A *diagonal* covariance makes the components independent, so the
///   joint CDF is the product of the marginals and has the closed form
///   `Product[Erfc[(mu_i - x_i)/(Sqrt[2] Sqrt[sigma_ii])]/2]`. That is
///   what wolframscript returns for exact and symbolic arguments alike
///   (`Erfc[-(1/Sqrt[2])]^2/4`, `(Erfc[-(x/Sqrt[2])] Erfc[-(y/Sqrt[2])])/4`);
///   with machine-precision arguments the same expression collapses to a
///   number on evaluation.
/// * Correlated components have no elementary closed form. wolframscript
///   only produces a value when some argument is inexact — i.e. when the
///   answer is explicitly numeric — and leaves an exact call unevaluated.
///   Woxi computes that value for the bivariate case via numeric
///   integration of the classical reduction to a single integral,
///   Φ2(h, k; ρ) = ∫_{-∞}^{h} φ(t) Φ((k - ρt)/√(1-ρ²)) dt, where h, k are
///   the standardized coordinates and ρ is the correlation.
fn cdf_multinormal(dargs: &[Expr], x: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated_call = || {
    unevaluated(
      "CDF",
      &[unevaluated("MultinormalDistribution", dargs), x.clone()],
    )
  };
  let [Expr::List(mu), sigma_expr @ Expr::List(sigma)] = dargs else {
    return Ok(unevaluated_call());
  };
  let Expr::List(point) = x else {
    return Ok(unevaluated_call());
  };
  let n = mu.len();
  if n == 0 || sigma.len() != n || point.len() != n {
    return Ok(unevaluated_call());
  }
  let mut rows: Vec<&crate::ExprList> = Vec::with_capacity(n);
  for row in sigma {
    match row {
      Expr::List(cells) if cells.len() == n => rows.push(cells),
      _ => return Ok(unevaluated_call()),
    }
  }
  // A numeric covariance matrix that isn't symmetric positive definite
  // describes no distribution at all.
  if matrix_symmetric_positive_definite(sigma) == Some(false) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "MultinormalDistribution::posdefprm: The value ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(sigma_expr),
      crate::syntax::MessagePiece::Text(" at position 2 in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated(
        "MultinormalDistribution",
        dargs,
      )),
      crate::syntax::MessagePiece::Text(
        " is expected to be a symmetric positive definite matrix.".to_string(),
      ),
    ]));
    return Ok(unevaluated_call());
  }

  let is_zero = |e: &Expr| {
    matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(v) if *v == 0.0)
  };
  let diagonal = (0..n).all(|i| (0..n).all(|j| i == j || is_zero(&rows[i][j])));

  if diagonal {
    // Independent components: ∏ Φ((x_i - mu_i)/sigma_i), written with
    // Erfc the way wolframscript prints it.
    let factors: Vec<Expr> = (0..n)
      .map(|i| {
        let centered = plus2(mu[i].clone(), times2(int(-1), point[i].clone()));
        let scale =
          times2(call1("Sqrt", int(2)), call1("Sqrt", rows[i][i].clone()));
        div2(call1("Erfc", div2(centered, scale)), int(2))
      })
      .collect();
    return eval(&times(factors));
  }

  // Correlated components: only the explicitly numeric bivariate case.
  let inexact = dargs.iter().chain(std::iter::once(x)).any(contains_real);
  if !inexact || n != 2 {
    return Ok(unevaluated_call());
  }
  let (Some(mu1), Some(mu2)) = (expr_to_num(&mu[0]), expr_to_num(&mu[1]))
  else {
    return Ok(unevaluated_call());
  };
  let (Some(s11), Some(s12), Some(s22)) = (
    expr_to_num(&rows[0][0]),
    expr_to_num(&rows[0][1]),
    expr_to_num(&rows[1][1]),
  ) else {
    return Ok(unevaluated_call());
  };
  let (Some(x1), Some(x2)) = (expr_to_num(&point[0]), expr_to_num(&point[1]))
  else {
    return Ok(unevaluated_call());
  };
  let rho = s12 / (s11.sqrt() * s22.sqrt());
  let h = (x1 - mu1) / s11.sqrt();
  let k = (x2 - mu2) / s22.sqrt();
  Ok(Expr::Real(bivariate_normal_cdf(h, k, rho)))
}

/// Whether `expr` contains a machine-precision real anywhere inside it —
/// the marker that makes wolframscript produce a number rather than an
/// exact result.
fn contains_real(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) => true,
    Expr::List(items) => items.iter().any(contains_real),
    Expr::FunctionCall { args, .. } => args.iter().any(contains_real),
    _ => false,
  }
}

/// Whether `sigma` is a square, symmetric, positive definite numeric
/// matrix. `None` when some entry isn't numeric, so the caller can decide
/// whether an unverifiable (symbolic) matrix is acceptable.
fn matrix_symmetric_positive_definite(sigma: &crate::ExprList) -> Option<bool> {
  let p = sigma.len();
  let mut m = vec![vec![0.0f64; p]; p];
  for (i, row) in sigma.iter().enumerate() {
    let Expr::List(cells) = row else {
      return Some(false);
    };
    if cells.len() != p {
      return Some(false);
    }
    for (j, cell) in cells.iter().enumerate() {
      m[i][j] = try_eval_to_f64(cell)?;
    }
  }
  let scale = m.iter().flatten().fold(1.0f64, |acc, v| acc.max(v.abs()));
  let tol = 1e-9 * scale;
  for i in 0..p {
    for j in 0..i {
      if (m[i][j] - m[j][i]).abs() > tol {
        return Some(false);
      }
    }
  }
  // Positive definiteness via the leading principal minors (Sylvester).
  for k in 1..=p {
    let mut minor: Vec<Vec<f64>> = (0..k).map(|i| m[i][..k].to_vec()).collect();
    let mut det = 1.0f64;
    for col in 0..k {
      let pivot = (col..k)
        .max_by(|&a, &b| {
          minor[a][col]
            .abs()
            .partial_cmp(&minor[b][col].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(col);
      if minor[pivot][col].abs() < 1e-12 * scale.max(1.0) {
        det = 0.0;
        break;
      }
      if pivot != col {
        minor.swap(pivot, col);
        det = -det;
      }
      det *= minor[col][col];
      for r in col + 1..k {
        let f = minor[r][col] / minor[col][col];
        for c in col..k {
          minor[r][c] -= f * minor[col][c];
        }
      }
    }
    if det <= 0.0 {
      return Some(false);
    }
  }
  Some(true)
}

fn std_normal_cdf(t: f64) -> f64 {
  f64::midpoint(1.0, erf_f64(t / std::f64::consts::SQRT_2))
}

/// CDF of the standard bivariate normal distribution, P(X <= h, Y <= k) for
/// unit-variance X, Y with correlation `rho`.
fn bivariate_normal_cdf(h: f64, k: f64, rho: f64) -> f64 {
  bivariate_normal_upper(-h, -k, rho).clamp(0.0, 1.0)
}

/// P(X >= dh, Y >= dk) for standard bivariate normal deviates with
/// correlation `r`, by Genz's algorithm ("Numerical Computation of
/// Rectangular Bivariate and Trivariate Normal and t Probabilities",
/// Statistics and Computing 14 (2004) 251–260).
///
/// The integral ∂/∂r Φ2 = φ2 is integrated in the angular variable
/// θ = arcsin(r), whose integrand is entire and bell-shaped, with
/// Gauss-Legendre nodes chosen by |r| — 3, 6 or 10 of them. Near
/// |r| = 1 the integrand develops a boundary singularity, so that branch
/// integrates the difference against its leading asymptotic expansion
/// instead. Both reach close to full double precision, where a plain
/// quadrature of the marginal-conditioning form only manages ~1e-14 —
/// enough to show up in the last two printed digits.
fn bivariate_normal_upper(dh: f64, dk: f64, r: f64) -> f64 {
  // Gauss-Legendre nodes/weights on the half-interval (the rule is
  // applied symmetrically about the midpoint, hence the ±x pairs below).
  const W3: [f64; 3] =
    [0.1713244923791705, 0.3607615730481384, 0.4679139345726904];
  const X3: [f64; 3] = [
    0.9324695142031522,
    0.6612093864662647,
    0.238_619_186_083_197,
  ];
  const W6: [f64; 6] = [
    0.04717533638651177,
    0.1069393259953183,
    0.1600783285433464,
    0.2031674267230659,
    0.2334925365383547,
    0.2491470458134029,
  ];
  const X6: [f64; 6] = [
    0.9815606342467191,
    0.904_117_256_370_475,
    0.769_902_674_194_305,
    0.5873179542866171,
    0.3678314989981802,
    0.1252334085114692,
  ];
  const W10: [f64; 10] = [
    0.01761400713915212,
    0.04060142980038694,
    0.06267204833410906,
    0.08327674157670475,
    0.1019301198172404,
    0.1181945319615184,
    0.1316886384491766,
    0.1420961093183821,
    0.1491729864726037,
    0.1527533871307259,
  ];
  const X10: [f64; 10] = [
    0.9931285991850949,
    0.9639719272779138,
    0.912_234_428_251_326,
    0.8391169718222188,
    0.7463319064601508,
    0.636_053_680_726_515,
    0.5108670019508271,
    0.3737060887154196,
    0.2277858511416451,
    0.07652652113349733,
  ];
  let (w, x): (&[f64], &[f64]) = if r.abs() < 0.3 {
    (&W3, &X3)
  } else if r.abs() < 0.75 {
    (&W6, &X6)
  } else {
    (&W10, &X10)
  };
  let two_pi = 2.0 * std::f64::consts::PI;

  let (h, mut k) = (dh, dk);
  let mut hk = h * k;
  let mut bvn = 0.0;

  if r.abs() < 0.925 {
    if r != 0.0 {
      let hs = f64::midpoint(h * h, k * k);
      let asr = r.asin();
      for (wi, xi) in w.iter().zip(x.iter()) {
        for sign in [-1.0, 1.0] {
          let sn = (asr * (sign * xi + 1.0) / 2.0).sin();
          bvn += wi * ((sn * hk - hs) / (1.0 - sn * sn)).exp();
        }
      }
      bvn = bvn * asr / (2.0 * two_pi);
    }
    return bvn + std_normal_cdf(-h) * std_normal_cdf(-k);
  }

  if r < 0.0 {
    k = -k;
    hk = -hk;
  }
  if r.abs() < 1.0 {
    let as_ = (1.0 - r) * (1.0 + r);
    let mut a = as_.sqrt();
    let bs = (h - k) * (h - k);
    let c = (4.0 - hk) / 8.0;
    let d = (12.0 - hk) / 16.0;
    let asr = -(bs / as_ + hk) / 2.0;
    if asr > -100.0 {
      bvn = a
        * asr.exp()
        * (1.0 - c * (bs - as_) * (1.0 - d * bs / 5.0) / 3.0
          + c * d * as_ * as_ / 5.0);
    }
    if -hk < 100.0 {
      let b = bs.sqrt();
      bvn -= (-hk / 2.0).exp()
        * two_pi.sqrt()
        * std_normal_cdf(-b / a)
        * b
        * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
    }
    a /= 2.0;
    for (wi, xi) in w.iter().zip(x.iter()) {
      for sign in [-1.0, 1.0] {
        let xs = (a * (sign * xi + 1.0)).powi(2);
        let rs = (1.0 - xs).sqrt();
        let asr = -(bs / xs + hk) / 2.0;
        if asr > -100.0 {
          bvn += a
            * wi
            * asr.exp()
            * ((-hk * (1.0 - rs) / (2.0 * (1.0 + rs))).exp() / rs
              - (1.0 + c * xs * (1.0 + d * xs)));
        }
      }
    }
    bvn = -bvn / two_pi;
  }
  if r > 0.0 {
    bvn + std_normal_cdf(-h.max(k))
  } else {
    bvn = -bvn;
    if k > h {
      bvn += std_normal_cdf(k) - std_normal_cdf(h);
    }
    bvn
  }
}

/// CDF[NormalDistribution[mu, sigma], x] = Erfc[(mu - x)/(Sqrt[2]*sigma)]/2
fn cdf_normal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let (mu, sigma) = match dargs.len() {
    0 => (int(0), int(1)),
    2 => (dargs[0].clone(), dargs[1].clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "NormalDistribution expects 0 or 2 arguments".into(),
      ));
    }
  };

  // Erfc[(mu - x) / (Sqrt[2] * sigma)] / 2
  let erfc_arg = div2(minus2(mu, x), times2(sqrt(int(2)), sigma));
  let erfc_call = call1("Erfc", erfc_arg);
  let result = div2(erfc_call, int(2));
  eval(&result)
}

/// CDF[UniformDistribution[{a, b}], x] = Piecewise[{{(x-a)/(b-a), a<=x<=b}, {1, x>b}}, 0]
fn cdf_uniform(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let (a, b) = match dargs.len() {
    0 => (int(0), int(1)),
    1 => {
      if let Expr::List(bounds) = &dargs[0] {
        if bounds.len() == 2 {
          (bounds[0].clone(), bounds[1].clone())
        } else {
          return Ok(call(
            "CDF",
            vec![unevaluated("UniformDistribution", dargs), x],
          ));
        }
      } else {
        return Ok(call(
          "CDF",
          vec![unevaluated("UniformDistribution", dargs), x],
        ));
      }
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "UniformDistribution expects 0 or 1 argument".into(),
      ));
    }
  };

  let value = eval(&div2(
    minus2(x.clone(), a.clone()),
    minus2(b.clone(), a.clone()),
  ))?;
  let cond_middle = comparison3(
    a,
    ComparisonOp::LessEqual,
    x.clone(),
    ComparisonOp::LessEqual,
    b.clone(),
  );
  let cond_above = comparison(x, ComparisonOp::Greater, b);

  eval(&piecewise(
    vec![(value, cond_middle), (int(1), cond_above)],
    int(0),
  ))
}

/// CDF[ExponentialDistribution[lambda], x] = Piecewise[{{1 - E^(-lambda*x), x >= 0}}, 0]
fn cdf_exponential(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ExponentialDistribution expects 1 argument".into(),
    ));
  }
  let lambda = dargs[0].clone();

  let value =
    eval(&minus2(int(1), pow2(e(), times2(neg1(lambda), x.clone()))))?;
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));

  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[PoissonDistribution[mu], k] = Piecewise[{{GammaRegularized[Floor[k]+1, mu], k >= 0}}, 0]
/// For integer k, this equals sum_{i=0}^{k} mu^i * E^(-mu) / i!
fn cdf_poisson(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "PoissonDistribution expects 1 argument".into(),
    ));
  }
  let mu = dargs[0].clone();

  // GammaRegularized[Floor[k] + 1, mu]
  let floor_k_plus_1 = plus2(call1("Floor", x.clone()), int(1));
  let value = call("GammaRegularized", vec![floor_k_plus_1, mu]);
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));

  let result = piecewise(vec![(value, cond)], int(0));
  eval(&result)
}

/// CDF[BernoulliDistribution[p], k] = Piecewise[{{0, k<0}, {1-p, 0<=k<1}}, 1]
fn cdf_bernoulli(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "BernoulliDistribution expects 1 argument".into(),
    ));
  }
  let p = dargs[0].clone();

  let one_minus_p = eval(&minus2(int(1), p))?;
  let cond_neg = comparison(x.clone(), ComparisonOp::Less, int(0));
  let cond_middle = comparison3(
    int(0),
    ComparisonOp::LessEqual,
    x,
    ComparisonOp::Less,
    int(1),
  );

  eval(&piecewise(
    vec![(int(0), cond_neg), (one_minus_p, cond_middle)],
    int(1),
  ))
}

/// CDF[BinomialDistribution[n, p], k] =
///   Piecewise[{{BetaRegularized[1 - p, n - Floor[k], 1 + Floor[k]],
///               0 <= k < n}, {1, k >= n}}, 0]
fn cdf_binomial(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "BinomialDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let p = dargs[1].clone();

  let floor_k = call1("Floor", x.clone());
  // BetaRegularized[1 - p, n - Floor[k], 1 + Floor[k]] is the regularized
  // incomplete beta form of the binomial CDF; it collapses to the exact
  // rational at numeric points and stays symbolic otherwise.
  let value = call(
    "BetaRegularized",
    vec![
      minus2(int(1), p),
      minus2(n.clone(), floor_k.clone()),
      plus2(int(1), floor_k),
    ],
  );
  // At a number only the number of trials can decide.
  if !crate::functions::predicate_ast::is_numeric_q(&n)
    && let Some(at) = try_eval_to_f64(&x)
  {
    if at < 0.0 {
      return Ok(int(0));
    }
    if at < 1.0 {
      return eval(&pow(minus2(int(1), dargs[1].clone()), n));
    }
    return eval(&piecewise(
      vec![(value, comparison(x, ComparisonOp::Less, n))],
      int(1),
    ));
  }
  let cond_mid = comparison3(
    int(0),
    ComparisonOp::LessEqual,
    x.clone(),
    ComparisonOp::Less,
    n.clone(),
  );
  let cond_high = comparison(x, ComparisonOp::GreaterEqual, n);

  eval(&piecewise(
    vec![(value, cond_mid), (int(1), cond_high)],
    int(0),
  ))
}

/// CDF[LogSeriesDistribution[t], k] =
///   Piecewise[{{1 + Beta[t, 1 + Floor[k], 0]/Log[1 - t], k >= 1}}, 0]
fn cdf_log_series(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "LogSeriesDistribution expects 1 argument".into(),
    ));
  }
  let t = dargs[0].clone();
  let log_1mt = call1("Log", minus2(int(1), t.clone()));
  // Beta[t, 1 + Floor[k], 0] — the incomplete beta B_t(1 + Floor[k], 0).
  let beta = call(
    "Beta",
    vec![t, plus2(int(1), call1("Floor", x.clone())), int(0)],
  );
  // At a number everything is over the common logarithm.
  let value = if crate::functions::predicate_ast::is_numeric_q(&x)
    && crate::functions::predicate_ast::is_numeric_q(&dargs[0])
  {
    let log = eval(&neg(log_1mt))?;
    div2(plus2(neg(beta), log.clone()), log)
  } else {
    plus2(int(1), div2(beta, log_1mt))
  };
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(1));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[GeometricDistribution[p], k] = Piecewise[{{1 - (1-p)^(Floor[k]+1), k >= 0}}, 0]
fn cdf_geometric(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "GeometricDistribution expects 1 argument".into(),
    ));
  }
  let p = dargs[0].clone();
  let one_minus_p = minus2(int(1), p);
  let floor_k_plus_1 = plus2(call1("Floor", x.clone()), int(1));
  let value = minus2(int(1), pow2(one_minus_p, floor_k_plus_1));
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[NegativeBinomialDistribution[n, p], k] =
///   Piecewise[{{BetaRegularized[p, n, 1 + Floor[k]], k >= 0}}, 0]
/// (the regularized incomplete beta form; collapses to the exact rational at
/// integer points and stays symbolic otherwise).
fn cdf_negative_binomial(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "NegativeBinomialDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let p = dargs[1].clone();
  let floor_k = call1("Floor", x.clone());
  let value = call("BetaRegularized", vec![p, n, plus2(int(1), floor_k)]);
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[PascalDistribution[n, p], k] =
///   Piecewise[{{BetaRegularized[p, n, 1 - n + Floor[k]], k >= n}}, 0]
/// The Pascal distribution counts the number of trials until the n-th success,
/// so its support starts at k = n (vs. k = 0 for NegativeBinomialDistribution).
fn cdf_pascal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "PascalDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let p = dargs[1].clone();
  let floor_k = call1("Floor", x.clone());
  // 1 - n + Floor[k]
  let third = plus2(minus2(int(1), n.clone()), floor_k);
  let value = call("BetaRegularized", vec![p, n.clone(), third]);
  let cond = comparison(x, ComparisonOp::GreaterEqual, n);
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[CauchyDistribution[a, b], x] = 1/2 + ArcTan[(x-a)/b]/Pi
fn cdf_cauchy(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let (a, b) = match dargs.len() {
    0 => (int(0), int(1)),
    2 => (dargs[0].clone(), dargs[1].clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "CauchyDistribution expects 0 or 2 arguments".into(),
      ));
    }
  };
  // 1/2 + ArcTan[(x - a) / b] / Pi
  let arctan = call1("ArcTan", div2(minus2(x, a), b));
  eval(&plus2(
    call("Rational", vec![int(1), int(2)]),
    div2(arctan, pi()),
  ))
}

/// PDF[GammaDistribution[alpha, beta], x] = Piecewise[{{x^(alpha-1) E^(-x/beta) / (beta^alpha Gamma[alpha]), x > 0}}, 0]
fn pdf_gamma(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "GammaDistribution expects 2 arguments".into(),
    ));
  }
  let alpha = dargs[0].clone();
  let beta = dargs[1].clone();

  // x^(alpha-1)
  let x_part = pow2(x.clone(), minus2(alpha.clone(), int(1)));
  // E^(-x/beta)
  let exp_part = pow2(e(), neg1(div2(x.clone(), beta.clone())));
  // beta^alpha * Gamma[alpha]
  let denom = times2(pow2(beta, alpha.clone()), gamma(alpha));
  let value = eval(&div2(times2(x_part, exp_part), denom))?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[GammaDistribution[alpha, beta], x] = Piecewise[{{GammaRegularized[alpha, 0, x/beta], x > 0}}, 0]
fn cdf_gamma(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "GammaDistribution expects 2 arguments".into(),
    ));
  }
  let alpha = dargs[0].clone();
  let beta = dargs[1].clone();

  let value = call(
    "GammaRegularized",
    vec![alpha, int(0), div2(x.clone(), beta)],
  );
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// PDF[InverseGammaDistribution[a, b], x] = Piecewise[{{(b/x)^a/(E^(b/x)*x*Gamma[a]), x > 0}}, 0]
fn pdf_inverse_gamma(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "InverseGammaDistribution expects 2 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();

  // (b/x)^a
  let bx_a = pow2(div2(b.clone(), x.clone()), a.clone());
  // E^(b/x)
  let exp_part = pow2(e(), div2(b, x.clone()));
  // x * Gamma[a]
  let denom = times2(x.clone(), gamma(a));
  let value = eval(&div2(bx_a, times2(exp_part, denom)))?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// CDF[InverseGammaDistribution[a, b], x] = Piecewise[{{GammaRegularized[a, b/x], x > 0}}, 0]
fn cdf_inverse_gamma(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "InverseGammaDistribution expects 2 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();

  let value = call("GammaRegularized", vec![a, div2(b, x.clone())]);
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// PDF[LogisticDistribution[m, s], x] = E^((m - x)/s)/((1 + E^((m - x)/s))^2*s)
fn pdf_logistic(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LogisticDistribution expects 2 arguments".into(),
    ));
  }
  let m = dargs[0].clone();
  let s = dargs[1].clone();

  // E^((m - x)/s)
  let exp_val = pow2(e(), div2(minus2(m, x), s.clone()));
  // (1 + E^(...))^2
  let denom_sq = pow2(plus2(int(1), exp_val.clone()), int(2));
  let value = div2(exp_val, times2(denom_sq, s));
  eval(&value)
}

// CDF[LogisticDistribution[m, s], x] = 1/(1 + E^((m - x)/s))
fn cdf_logistic(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LogisticDistribution expects 2 arguments".into(),
    ));
  }
  let m = dargs[0].clone();
  let s = dargs[1].clone();

  let exp_val = pow2(e(), div2(minus2(m, x), s));
  let denom = plus2(int(1), exp_val);
  eval(&pow2(denom, int(-1)))
}

// PDF[InverseChiSquareDistribution[n], x] = Piecewise[{{(x^(-1))^(1+n/2)/(2^(n/2)*E^(1/(2*x))*Gamma[n/2]), x > 0}}, 0]
fn pdf_inverse_chi_square(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "InverseChiSquareDistribution expects 1 argument".into(),
    ));
  }
  let n = dargs[0].clone();

  // (x^(-1))^(1 + n/2) / (2^(n/2) * E^(1/(2*x)) * Gamma[n/2])
  // Use BinaryOp Power for (x^(-1))^(1+n/2) which the evaluator flattens.
  // Then wrap in divide which puts it in the numerator.
  let x_part = pow2(
    pow2(x.clone(), int(-1)),
    plus2(int(1), div2(n.clone(), int(2))),
  );
  // 2^(n/2)
  let two_part = pow2(int(2), div2(n.clone(), int(2)));
  // E^(1/(2*x))
  let exp_part = pow2(e(), div2(int(1), times2(int(2), x.clone())));
  // Gamma[n/2]
  let gamma_part = gamma(div2(n, int(2)));
  let value = eval(&div2(
    x_part,
    times2(two_part, times2(exp_part, gamma_part)),
  ))?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// CDF[InverseChiSquareDistribution[n], x] = Piecewise[{{GammaRegularized[n/2, 1/(2*x)], x > 0}}, 0]
fn cdf_inverse_chi_square(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "InverseChiSquareDistribution expects 1 argument".into(),
    ));
  }
  let n = dargs[0].clone();

  let value = call(
    "GammaRegularized",
    vec![div2(n, int(2)), div2(int(1), times2(int(2), x.clone()))],
  );
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// PDF[FrechetDistribution[a, b], x] = Piecewise[{{(a*(x/b)^(-1 - a))/(b*E^(x/b)^(-a)), x > 0}}, 0]
// PDF[FrechetDistribution[a, b, c], x] = Piecewise[{{(a*((x-c)/b)^(-1 - a))/(b*E^((x-c)/b)^(-a)), x > c}}, 0]
fn pdf_frechet(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 && dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "FrechetDistribution expects 2 or 3 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();
  let (shifted, threshold) = if dargs.len() == 3 {
    let c = dargs[2].clone();
    (minus2(x.clone(), c.clone()), c)
  } else {
    (x.clone(), int(0))
  };

  let xb = div2(shifted, b.clone());
  // ((x-c)/b)^(-1 - a)
  let xb_part = pow2(xb.clone(), neg1(plus2(int(1), a.clone())));
  // E^((x-c)/b)^(-a)
  let exp_part = pow2(e(), pow2(xb, neg1(a.clone())));
  let value = eval(&div2(times2(a, xb_part), times2(b, exp_part)))?;
  let cond = comparison(x, ComparisonOp::Greater, threshold);
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// CDF[FrechetDistribution[a, b], x] = Piecewise[{{E^(-(x/b)^(-a)), x > 0}}, 0]
// CDF[FrechetDistribution[a, b, c], x] = Piecewise[{{E^(-((x-c)/b)^(-a)), x > c}}, 0]
fn cdf_frechet(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 && dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "FrechetDistribution expects 2 or 3 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();
  let (shifted, threshold) = if dargs.len() == 3 {
    let c = dargs[2].clone();
    (minus2(x.clone(), c.clone()), c)
  } else {
    (x.clone(), int(0))
  };

  let value = pow2(e(), neg1(pow2(div2(shifted, b), neg1(a))));
  let value = eval(&value)?;
  let cond = comparison(x, ComparisonOp::Greater, threshold);
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// PDF[ExtremeValueDistribution[a, b], x] = E^(-E^((a - x)/b) + (a - x)/b)/b
fn pdf_extreme_value(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ExtremeValueDistribution expects 2 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();

  let ab = div2(minus2(a.clone(), x), b.clone());
  // E^(-E^((a-x)/b) + (a-x)/b)
  let exp_arg = plus2(neg1(pow2(e(), ab.clone())), ab);
  let exp_arg_eval = eval(&exp_arg)?;
  eval(&div2(pow2(e(), exp_arg_eval), b))
}

// CDF[ExtremeValueDistribution[a, b], x] = E^(-E^((a - x)/b))
fn cdf_extreme_value(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ExtremeValueDistribution expects 2 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();

  let ab = div2(minus2(a, x), b);
  eval(&pow2(e(), neg1(pow2(e(), ab))))
}

/// `Variance[GompertzMakehamDistribution[l, x0]]` for concrete numeric `l`,
/// `x0`: Simpson's rule against the closed-form density (no elementary
/// closed form exists for the second central moment), evaluated directly in
/// `f64` rather than through the AST integrator so that repeated calls
/// (e.g. from `FindRoot` fitting `l`/`x0` to a target mean/stdev) stay fast.
/// The upper cutoff is extended until the CDF leaves negligible tail mass.
fn gompertz_makeham_variance_numeric(l: f64, x0: f64, mean: f64) -> f64 {
  let pdf = |x: f64| -> f64 {
    let lx = l * x;
    l * x0 * (lx + (1.0 - lx.exp()) * x0).exp()
  };
  let cdf = |x: f64| -> f64 { 1.0 - ((1.0 - (l * x).exp()) * x0).exp() };
  let mut hi = mean.abs().max(1.0) * 4.0;
  for _ in 0..200 {
    if cdf(hi) > 1.0 - 1e-13 {
      break;
    }
    hi *= 1.5;
  }
  let n = 4_000;
  let dx = hi / n as f64;
  let mut sum = 0.0;
  for i in 0..=n {
    let x = i as f64 * dx;
    let weight = if i == 0 || i == n { 0.5 } else { 1.0 };
    sum += weight * (x - mean).powi(2) * pdf(x);
  }
  sum * dx
}

// PDF[GompertzMakehamDistribution[l, x0], x] = Piecewise[{{E^(l*x + (1 - E^(l*x))*x0)*l*x0, x >= 0}}, 0]
fn pdf_gompertz_makeham(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "GompertzMakehamDistribution expects 2 arguments".into(),
    ));
  }
  let l = dargs[0].clone();
  let x0 = dargs[1].clone();

  // l*x
  let lx = times2(l.clone(), x.clone());
  // E^(l*x)
  let e_lx = pow2(e(), lx.clone());
  // (1 - E^(l*x))*x0
  let inner = times2(minus2(int(1), e_lx), x0.clone());
  // l*x + (1 - E^(l*x))*x0
  let exp_arg = plus2(lx, inner);
  let value = eval(&times2(times2(pow2(e(), exp_arg), l), x0))?;
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// CDF[GompertzMakehamDistribution[l, x0], x] = Piecewise[{{1 - E^((1 - E^(l*x))*x0), x >= 0}}, 0]
fn cdf_gompertz_makeham(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "GompertzMakehamDistribution expects 2 arguments".into(),
    ));
  }
  let l = dargs[0].clone();
  let x0 = dargs[1].clone();

  let e_lx = pow2(e(), times2(l, x.clone()));
  let inner = times2(minus2(int(1), e_lx), x0);
  let value = minus2(int(1), pow2(e(), inner));
  let value = eval(&value)?;
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// PDF[InverseGaussianDistribution[m, l], x] = Piecewise[{{Sqrt[l/x^3]/(E^((l*(-m+x)^2)/(2*m^2*x))*Sqrt[2*Pi]), x > 0}}, 0]
fn pdf_inverse_gaussian(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "InverseGaussianDistribution expects 2 arguments".into(),
    ));
  }
  let m = dargs[0].clone();
  let l = dargs[1].clone();
  // Outside the support the density is zero; evaluating the closed form
  // at x = 0 would divide by zero.
  if let Some(xv) = try_eval_to_f64(&x)
    && xv <= 0.0
  {
    return Ok(if matches!(x, Expr::Real(_)) {
      Expr::Real(0.0)
    } else {
      int(0)
    });
  }

  // Sqrt[l/x^3]
  let numer = sqrt(div2(l.clone(), pow2(x.clone(), int(3))));
  // l*(-m+x)^2 / (2*m^2*x)
  let exp_arg = div2(
    times2(l, pow2(minus2(x.clone(), m.clone()), int(2))),
    times2(int(2), times2(pow2(m, int(2)), x.clone())),
  );
  // E^(exp_arg)
  let exp_part = pow2(e(), exp_arg);
  // Sqrt[2*Pi]
  let sqrt_2pi = sqrt(times2(int(2), pi()));
  let value = eval(&div2(numer, times2(exp_part, sqrt_2pi)))?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// CDF[InverseGaussianDistribution[m, l], x]
fn cdf_inverse_gaussian(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "InverseGaussianDistribution expects 2 arguments".into(),
    ));
  }
  let m = dargs[0].clone();
  let l = dargs[1].clone();
  if try_eval_to_f64(&x).is_some_and(|xv| xv <= 0.0) {
    return Ok(int(0));
  }

  // Sqrt[l/x]
  let sqrt_lx = sqrt(div2(l.clone(), x.clone()));
  // Erfc[((m - x)*Sqrt[l/x])/(Sqrt[2]*m)]/2
  let erfc1_arg = div2(
    times2(minus2(m.clone(), x.clone()), sqrt_lx.clone()),
    times2(sqrt(int(2)), m.clone()),
  );
  let erfc1 = div2(call1("Erfc", erfc1_arg), int(2));
  // E^((2*l)/m) * Erfc[(Sqrt[l/x]*(m + x))/(Sqrt[2]*m)]/2
  let exp_part = pow2(e(), div2(times2(int(2), l), m.clone()));
  let erfc2_arg = div2(
    times2(sqrt_lx, plus2(m.clone(), x.clone())),
    times2(sqrt(int(2)), m),
  );
  let erfc2 = div2(call1("Erfc", erfc2_arg), int(2));
  let value = eval(&plus2(erfc1, times2(exp_part, erfc2)))?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

// ─── Probability ─────────────────────────────────────────────────────

/// Probability[event, x \[Distributed] dist]
/// Probability[event, x \[Distributed] d1 && y \[Distributed] d2 && ...]
/// event can be: x > a, x < a, x >= a, x <= a, x == k, a < x < b, etc.
pub fn probability_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  probability_value(args).map(|p| half_gamma_as_erf(&p))
}

/// `GammaRegularized[1/2, 0, z]`, a chi-square or gamma probability, as
/// `Erf[Sqrt[z]]`.
fn half_gamma_as_erf(e: &Expr) -> Expr {
  if let Expr::FunctionCall { name, args } = e
    && name == "GammaRegularized"
    && let [half, Expr::Integer(0), z] = args.as_slice()
    && matches!(expr_to_num(half), Some(0.5))
    && !matches!(half, Expr::Real(_))
    && let Ok(erf) = eval(&call1("Erf", call1("Sqrt", z.clone())))
  {
    return erf;
  }
  e.clone()
}

fn probability_value(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Probability expects 2 arguments".into(),
    ));
  }

  let event = &args[0];
  let dist_spec = &args[1];

  // A certain / impossible event has probability 1 / 0 under any distribution.
  if let Expr::Identifier(b) = event {
    if b == "True" {
      return Ok(Expr::Integer(1));
    }
    if b == "False" {
      return Ok(Expr::Integer(0));
    }
  }

  // Conditional probability: P[A \[Conditioned] B, x ~ d] = P[A && B, x ~ d] / P[B, x ~ d].
  if let Expr::FunctionCall { name, args: cargs } = event
    && name == "Conditioned"
    && cargs.len() == 2
  {
    let joint = call("And", vec![cargs[0].clone(), cargs[1].clone()]);
    let p_joint = probability_ast(&[joint, dist_spec.clone()])?;
    let p_cond = probability_ast(&[cargs[1].clone(), dist_spec.clone()])?;
    return eval(&div2(p_joint, p_cond));
  }
  let unevaluated = || Ok(unevaluated("Probability", args));
  // Joint distribution form:
  //   x \[Distributed] d1 && y \[Distributed] d2 && ...
  // Handle it by enumerating the finite discrete support of every variable.
  if let Some(pairs) = collect_distributed_pairs(dist_spec)
    .or_else(|| super::derived_distributions::distributed_list(dist_spec))
    && pairs.len() >= 2
  {
    if let Some(result) = try_joint_probability_discrete(event, &pairs)? {
      return eval(&call1("Together", result));
    }
    if let Some(result) =
      super::derived_distributions::joint_probability(event, &pairs)
    {
      return Ok(result);
    }
    return unevaluated();
  }

  if let Some(result) = through_plain_variable("Probability", event, dist_spec)?
  {
    return Ok(result);
  }

  // Parse Distributed[var, dist] from the second argument
  let (var_name, dist) = match dist_spec {
    Expr::FunctionCall { name, args: dargs }
      if name == "Distributed" && dargs.len() == 2 =>
    {
      if let Expr::Identifier(v) = &dargs[0] {
        (v.as_str(), &dargs[1])
      } else {
        return unevaluated();
      }
    }
    _ => {
      return unevaluated();
    }
  };
  // A symbol or number in place of the distribution has no CDF to read.
  if !matches!(dist, Expr::List(_)) && !names_distribution(dist) {
    return unevaluated();
  }

  // Empirical (data-list) distribution:
  //   Probability[event, x \[Distributed] {d1, …, dn}]
  // is the fraction of data points that satisfy the event. Only comparison
  // events (inequalities/equalities and their logical combinations) are
  // treated this way; other predicates (e.g. EvenQ[x]) fall through to the
  // event-algebra path, matching wolframscript.
  if let Expr::List(data) = dist
    && !data.is_empty()
    && is_comparison_event(event)
  {
    let mut count: i128 = 0;
    for d in data {
      let substituted = crate::evaluator::evaluate_expr_to_expr(&call(
        "ReplaceAll",
        vec![event.clone(), rule_expr(id_expr(var_name), d.clone())],
      ))?;
      if matches!(&substituted, Expr::Identifier(s) if s == "True") {
        count += 1;
      }
    }
    return eval(&div2(int(count), int(data.len() as i128)));
  }

  // An empirical distribution (EmpiricalDistribution[data] evaluates to
  // DataDistribution["Empirical", {weights, values, False}, 1, n]) gives
  // the event the total weight of the values that satisfy it.
  if let Expr::FunctionCall { name, args: dargs } = dist
    && name == "DataDistribution"
    && dargs.len() == 4
    && matches!(&dargs[0], Expr::Identifier(k) | Expr::String(k) if k == "Empirical")
    && matches!(&dargs[2], Expr::Integer(1))
    && let Expr::List(spec) = &dargs[1]
    && let [Expr::List(weights), Expr::List(values), _] = spec.as_slice()
    && weights.len() == values.len()
    && is_comparison_event(event)
  {
    let mut terms = Vec::new();
    for (w, v) in weights.iter().zip(values.iter()) {
      let holds = crate::evaluator::evaluate_expr_to_expr(&call(
        "ReplaceAll",
        vec![event.clone(), rule_expr(id_expr(var_name), v.clone())],
      ))?;
      match &holds {
        Expr::Identifier(b) if b == "True" => terms.push(w.clone()),
        Expr::Identifier(b) if b == "False" => {}
        _ => return unevaluated(),
      }
    }
    return eval(&plus(
      std::iter::once(int(0) as Expr)
        .chain(terms)
        .collect::<Vec<_>>(),
    ));
  }

  // P[event, x \[Distributed] ProbabilityDistribution[pdf, {x, lo, hi}]]
  // = Integrate[pdf * Boole[event], {x, lo, hi}], reduced to a sub-range
  // integral for simple `x > k` / `x < k` / `a < x < b` events.
  if let Expr::FunctionCall { name, args: dargs } = dist
    && name == "ProbabilityDistribution"
    && let Some(result) =
      try_probability_probability_distribution(event, var_name, dargs)?
  {
    return Ok(result);
  }

  // Determine if distribution is discrete
  let is_discrete = distribution_kind(dist) == Some(DistributionKind::Discrete);

  // Parse the event condition and compute probability
  let result = probability_from_event(event, var_name, dist, is_discrete)?;
  // An event left unevaluated must not be evaluated again: that would
  // dispatch straight back here.
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Probability")
  {
    return Ok(result);
  }
  // Sums of symbolic point probabilities are in their final form.
  if let Expr::FunctionCall { args, .. } = dist
    && is_discrete
    && !super::exact_expectation::is_numeric(args)
  {
    return Ok(result);
  }
  if let Expr::FunctionCall { name, .. } = dist
    && matches!(
      name.as_str(),
      "NormalDistribution" | "LogNormalDistribution"
    )
    && let Expr::Comparison { operands, .. } = event
  {
    let absolute = operands
      .iter()
      .any(|o| crate::functions::dsolve_tools::mentions_head(o, "Abs"));
    if absolute
      || operands
        .iter()
        .any(|o| matches!(o, Expr::Identifier(v) if v == var_name))
    {
      return normal_probability(&result, absolute);
    }
  }
  // Apply Together to normalize fractions (e.g. 1 - E^(-2) → (-1 + E^2)/E^2)
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Piecewise") {
    return Ok(result);
  }
  eval(&call1("Together", result))
}

/// A probability under a normal distribution in the functions
/// wolframscript writes it in: `Erf` of positive numbers, and `Erfc` for
/// symbolic bounds and for bounds on `Abs[x]`.
fn normal_probability(
  value: &Expr,
  bounds_absolute: bool,
) -> Result<Expr, InterpreterError> {
  fn numbers(e: &Expr) -> Expr {
    if let Expr::FunctionCall { name, args } = e
      && name == "Erfc"
      && args.len() == 1
      && let Some(z) = crate::functions::math_ast::try_eval_to_f64(&args[0])
      && !matches!(args[0], Expr::Real(_))
    {
      return if z < 0.0 {
        let opposite = times2(int(-1), args[0].clone());
        plus2(int(1), call1("Erf", opposite))
      } else {
        minus2(int(1), call1("Erf", args[0].clone()))
      };
    }
    crate::syntax::map_children(e, &|c| numbers(c))
  }
  let numeric = numbers(value);
  // Two symbolic tails share the factor 1/2.
  if matches!(value, Expr::FunctionCall { name, args }
  if name == "Plus" && args.len() == 2
    && args.iter().all(|t| {
      crate::functions::dsolve_tools::mentions_head(t, "Erfc")
    }))
    && crate::evaluator::pattern_matching::expr_equal(&numeric, value)
  {
    return eval(&call1("Together", value.clone()));
  }
  if !crate::evaluator::pattern_matching::expr_equal(&numeric, value) {
    let together = eval(&call1("Together", numeric))?;
    if !bounds_absolute {
      return Ok(together);
    }
    let complementary = eval(&call(
      "ReplaceAll",
      vec![
        together,
        crate::syntax::string_to_expr("Erf[z_] :> 1 - Erfc[z]")?,
      ],
    ))?;
    return Ok(complementary);
  }
  // 1 - Erfc[-z]/2 is Erfc[z]/2, written that way when z is the simpler.
  if let Some(z) = upper_tail(value)
    && crate::functions::math_ast::strip_negation(&z).is_some()
  {
    let opposite = eval(&times2(int(-1), z))?;
    return eval(&div2(call1("Erfc", opposite), int(2)));
  }
  Ok(value.clone())
}

/// The `z` of `1 - Erfc[z]/2`.
fn upper_tail(value: &Expr) -> Option<Expr> {
  let double = eval(&call1(
    "Expand",
    times2(int(-2), plus2(value.clone(), int(-1))),
  ))
  .ok()?;
  match &double {
    Expr::FunctionCall { name, args } if name == "Erfc" && args.len() == 1 => {
      Some(args[0].clone())
    }
    _ => None,
  }
}

/// True when `event` is a comparison chain (inequality/equality) or a logical
/// combination of such — i.e. an event wolframscript interprets as a subset of
/// the sample space. Arbitrary predicate calls (e.g. `EvenQ[x]`) are not
/// comparison events, so the empirical-probability path leaves them alone.
fn is_comparison_event(event: &Expr) -> bool {
  match event {
    Expr::Comparison { .. } => true,
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "And"
          | "Or"
          | "Not"
          | "Nor"
          | "Nand"
          | "Xor"
          | "Implies"
          | "Equivalent"
      ) =>
    {
      !args.is_empty() && args.iter().all(is_comparison_event)
    }
    _ => false,
  }
}

fn probability_from_event(
  event: &Expr,
  var: &str,
  dist: &Expr,
  is_discrete: bool,
) -> Result<Expr, InterpreterError> {
  // On a discrete distribution, whether an end point is included matters,
  // which the simple CDF shortcuts below ignore.
  if is_discrete
    && let Some(result) = probability_of_real_cells(event, var, dist)?
  {
    return Ok(result);
  }
  // Handle And conditions: a < x && x < b  →  a < x < b
  if let Expr::FunctionCall { name, args } = event
    && name == "And"
    && args.len() == 2
  {
    // Try to extract compound inequality: lower < x && x < upper
    if let (Some((lo, lo_op)), Some((hi, hi_op))) = (
      extract_bound(&args[0], var, true),
      extract_bound(&args[1], var, false),
    ) {
      // P[lo < x < hi] = CDF[dist, hi] - CDF[dist, lo]
      let cdf_hi = cdf_ast(&[dist.clone(), hi])?;
      let cdf_lo = cdf_ast(&[dist.clone(), lo])?;
      let result = minus2(cdf_hi, cdf_lo);
      // Adjust for inclusive/exclusive bounds if needed (for continuous, same)
      let _ = (lo_op, hi_op); // For continuous distributions, < vs <= doesn't matter
      return eval(&result);
    }
    // Try reversed: x < upper && lower < x
    if let (Some((hi, hi_op)), Some((lo, lo_op))) = (
      extract_bound(&args[0], var, false),
      extract_bound(&args[1], var, true),
    ) {
      let cdf_hi = cdf_ast(&[dist.clone(), hi])?;
      let cdf_lo = cdf_ast(&[dist.clone(), lo])?;
      let result = minus2(cdf_hi, cdf_lo);
      let _ = (lo_op, hi_op);
      return eval(&result);
    }
  }

  // 1 - CDF, for the gamma family as the upper incomplete function.
  let above = |cdf: Expr, bound: &Expr| match &cdf {
    // At a symbolic bound, as the survival function is written.
    Expr::FunctionCall { name, .. }
      if !is_discrete
        && try_eval_to_f64(bound).is_none()
        && (name == "Piecewise" || match_erfc_half(&cdf).is_some()) =>
    {
      survival_function_ast(&[dist.clone(), bound.clone()])
    }
    Expr::FunctionCall { name, .. } if name == "GammaRegularized" => {
      eval(&call1("FunctionExpand", complement_cdf_value(&cdf)?))
    }
    _ => eval(&minus2(int(1), cdf)),
  };
  // Handle Comparison: a < x, x > a, a <= x <= b, etc.
  if let Expr::Comparison {
    operands,
    operators,
  } = event
  {
    // Two-operand comparison: x > a, x < a, x >= a, x <= a, x == a
    if operands.len() == 2 && operators.len() == 1 {
      let op = &operators[0];
      let (left, right) = (&operands[0], &operands[1]);

      // The other side is a bound only when it is free of the variable.
      let is_left_var = matches!(left, Expr::Identifier(n) if n == var)
        && !contains_variable(right, var);
      let is_right_var = matches!(right, Expr::Identifier(n) if n == var)
        && !contains_variable(left, var);

      // x == k → PDF[dist, k] for discrete distributions
      if *op == ComparisonOp::Equal {
        // A single value of a continuous variable has no probability.
        if (is_left_var || is_right_var)
          && distribution_kind(dist) == Some(DistributionKind::Continuous)
        {
          return Ok(int(0));
        }
        let value = if is_left_var { right } else { left };
        if is_left_var || is_right_var {
          let point = pdf_ast(&[dist.clone(), value.clone()])?;
          return Ok(if is_discrete && matches!(value, Expr::Identifier(_)) {
            super::derived_distributions::probability_of_symbol(point, value)
          } else {
            point
          });
        }
      }

      // x > a → 1 - CDF[dist, a]
      if is_left_var
        && (*op == ComparisonOp::Greater || *op == ComparisonOp::GreaterEqual)
      {
        return above(cdf_ast(&[dist.clone(), right.clone()])?, right);
      }
      // x < a → CDF[dist, a]
      if is_left_var
        && (*op == ComparisonOp::Less || *op == ComparisonOp::LessEqual)
      {
        return cdf_ast(&[dist.clone(), right.clone()]);
      }
      // a > x → CDF[dist, a]  (same as x < a)
      if is_right_var
        && (*op == ComparisonOp::Greater || *op == ComparisonOp::GreaterEqual)
      {
        return cdf_ast(&[dist.clone(), left.clone()]);
      }
      // a < x → 1 - CDF[dist, a]
      if is_right_var
        && (*op == ComparisonOp::Less || *op == ComparisonOp::LessEqual)
      {
        return above(cdf_ast(&[dist.clone(), left.clone()])?, left);
      }
    }

    // Three-operand comparison: a < x < b, a <= x <= b
    if operands.len() == 3 && operators.len() == 2 {
      let (lo, mid, hi) = (&operands[0], &operands[1], &operands[2]);
      if matches!(mid, Expr::Identifier(n) if n == var) {
        // lo < x < hi → CDF[dist, hi] - CDF[dist, lo]
        let both_less = matches!(
          (&operators[0], &operators[1]),
          (
            ComparisonOp::Less | ComparisonOp::LessEqual,
            ComparisonOp::Less | ComparisonOp::LessEqual
          )
        );
        if both_less {
          let cdf_hi = cdf_ast(&[dist.clone(), hi.clone()])?;
          let cdf_lo = cdf_ast(&[dist.clone(), lo.clone()])?;
          return eval(&minus2(cdf_hi, cdf_lo));
        }
      }
    }
  }

  // Any other combination of inequalities in `var`: measure the set of
  // real numbers where it holds.
  if let Some(result) = probability_of_real_cells(event, var, dist)? {
    return Ok(result);
  }

  // Unevaluated fallback
  Ok(call(
    "Probability",
    vec![
      event.clone(),
      call("Distributed", vec![id_expr(var), dist.clone()]),
    ],
  ))
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum DistributionKind {
  Continuous,
  Discrete,
}

/// `PDF[dist]`, `CDF[dist]`, `SurvivalFunction[dist]`: the pure function
/// `Function[\[FormalX], f[dist, \[FormalX]], Listable]` for a univariate
/// distribution whose `f` evaluates; otherwise the call stays unevaluated.
fn distribution_operator_form(
  head: &str,
  dist: &Expr,
  f: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let unevaluated_call = || Ok(unevaluated(head, std::slice::from_ref(dist)));
  if distribution_kind(dist).is_none()
    && !matches!(dist, Expr::FunctionCall { name, .. }
      if super::distribution_functions::FUNCTIONS
        .iter()
        .any(|row| row.0 == name))
  {
    return unevaluated_call();
  }
  // The Cauchy distribution has a form with slots, the normal distribution
  // one without the attribute.
  let is = |family: &str| matches!(dist, Expr::FunctionCall { name, .. } if name == family);
  if is("CauchyDistribution")
    || is("NormalDistribution") && matches!(head, "Quantile" | "InverseCDF")
  {
    let slot = Expr::Slot(1);
    let body = f(&[dist.clone(), slot])?;
    return Ok(Expr::Function {
      body: Box::new(body),
    });
  }
  let formal_x = id_expr("\u{F817}");
  let body = f(&[dist.clone(), formal_x.clone()])?;
  if matches!(&body, Expr::FunctionCall { name, .. } if name == head) {
    return unevaluated_call();
  }
  // (So has an exponential power distribution that is a normal one.)
  let is_centered_normal = matches!(dist, Expr::FunctionCall { name, args }
    if name == "ExponentialPowerDistribution"
      && matches!(&args[..], [Expr::Integer(2), Expr::Integer(0), _]));
  if is("NormalDistribution") || head == "PDF" && is_centered_normal {
    return Ok(call("Function", vec![formal_x, body]));
  }
  Ok(call("Function", vec![formal_x, body, id_expr("Listable")]))
}

/// `HazardFunction[dist]` and `InverseSurvivalFunction[dist]`.
pub(crate) fn distribution_operator_ast(
  head: &str,
  dist: &Expr,
) -> Result<Expr, InterpreterError> {
  match head {
    "HazardFunction" => distribution_operator_form(head, dist, |args| {
      crate::evaluator::evaluate_function_call_ast("HazardFunction", args)
    }),
    "Quantile" | "InverseCDF" => {
      distribution_operator_form(head, dist, |args| {
        crate::evaluator::evaluate_function_call_ast("Quantile", args)
      })
    }
    _ => distribution_operator_form(head, dist, |args| {
      crate::evaluator::evaluate_function_call_ast(
        "InverseSurvivalFunction",
        args,
      )
    }),
  }
}

/// Whether a univariate distribution head is continuous or discrete, for
/// the families whose `CDF` (and, if discrete, `PDF`) Woxi evaluates.
fn distribution_kind(dist: &Expr) -> Option<DistributionKind> {
  let Expr::FunctionCall { name, .. } = dist else {
    return None;
  };
  Some(match name.as_str() {
    "PoissonDistribution"
    | "BernoulliDistribution"
    | "BinomialDistribution"
    | "GeometricDistribution"
    | "NegativeBinomialDistribution"
    | "DiscreteUniformDistribution"
    | "PascalDistribution"
    | "HypergeometricDistribution"
    | "BetaBinomialDistribution"
    | "LogSeriesDistribution"
    | "ZipfDistribution"
    | "SkellamDistribution"
    | "WaringYuleDistribution"
    | "BorelTannerDistribution"
    | "BenfordDistribution" => DistributionKind::Discrete,
    "NormalDistribution"
    | "UniformDistribution"
    | "ExponentialDistribution"
    | "LaplaceDistribution"
    | "CauchyDistribution"
    | "GammaDistribution"
    | "BetaDistribution"
    | "LogNormalDistribution"
    | "ChiSquareDistribution"
    | "StudentTDistribution"
    | "WeibullDistribution"
    | "ParetoDistribution"
    | "RayleighDistribution"
    | "LogisticDistribution"
    | "TriangularDistribution"
    | "HalfNormalDistribution"
    | "ChiDistribution"
    | "MaxwellDistribution"
    | "GumbelDistribution"
    | "ExtremeValueDistribution"
    | "FrechetDistribution"
    | "ArcSinDistribution"
    | "FRatioDistribution"
    | "InverseGammaDistribution"
    | "InverseGaussianDistribution"
    | "LevyDistribution"
    | "KumaraswamyDistribution"
    | "SechDistribution"
    | "WignerSemicircleDistribution" => DistributionKind::Continuous,
    _ => return None,
  })
}

/// `Probability[event, x ~ dist]` for a boolean combination of inequalities
/// in `x` alone: the real line is split into the intervals where the event
/// holds (see `univariate_real_cells`), each measured through the CDF.
/// `None` when the event or the distribution is outside that scope.
fn probability_of_real_cells(
  event: &Expr,
  var: &str,
  dist: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Some(kind) = distribution_kind(dist) else {
    return Ok(None);
  };
  let Some(cells) =
    crate::functions::polynomial_ast::univariate_real_cells(event, var)
  else {
    return Ok(None);
  };
  let cdf = |x: &Expr| cdf_ast(&[dist.clone(), x.clone()]);
  if kind == DistributionKind::Discrete {
    let whole = |end: &Option<(Expr, bool)>, lower: bool| {
      let Some((value, closed)) = end else {
        return Some(None);
      };
      let next = match (lower, closed) {
        (true, true) => call1("Ceiling", value.clone()),
        (true, false) => plus2(call1("Floor", value.clone()), int(1)),
        (false, true) => call1("Floor", value.clone()),
        (false, false) => plus2(call1("Ceiling", value.clone()), int(-1)),
      };
      match eval(&next) {
        Ok(Expr::Integer(n)) => Some(Some(n)),
        _ => None,
      }
    };
    let ends: Option<Vec<_>> = cells
      .intervals()
      .iter()
      .map(|i| Some((whole(&i.lower, true)?, whole(&i.upper, false)?)))
      .collect();
    if let Some(ends) = ends
      && let Some(found) =
        super::derived_distributions::probability_of_values(dist, &ends)
    {
      return Ok(Some(found));
    }
  }
  // A discrete distribution lives on the integers: P[x <= u] is the CDF at
  // Floor[u], P[x < u] the CDF at Ceiling[u] - 1.
  let below = |x: &Expr, inclusive: bool| -> Result<Expr, InterpreterError> {
    if kind == DistributionKind::Continuous {
      return cdf(x);
    }
    let end = if inclusive {
      call1("Floor", x.clone())
    } else {
      plus2(call1("Ceiling", x.clone()), int(-1))
    };
    cdf(&eval(&end)?)
  };
  let mut terms = Vec::new();
  for interval in cells.intervals() {
    if interval.upper.is_none()
      && let Some((l, closed)) = &interval.lower
    {
      let cdf = below(l, !closed)?;
      if match_erfc_half(&cdf).is_some()
        || matches!(&cdf, Expr::FunctionCall { name, .. }
          if name == "GammaRegularized")
          && kind == DistributionKind::Discrete
      {
        terms.push(if kind == DistributionKind::Discrete {
          complement_cdf_value(&cdf)?
        } else {
          survival_function_ast(&[dist.clone(), l.clone()])?
        });
        continue;
      }
    }
    let upper = match &interval.upper {
      None => int(1),
      Some((u, closed)) => below(u, *closed)?,
    };
    let lower = match &interval.lower {
      None => int(0),
      Some((l, closed)) => below(l, !closed)?,
    };
    terms.push(minus2(upper, lower));
  }
  let total = terms.into_iter().reduce(plus2).unwrap_or_else(|| int(0));
  Ok(Some(eval(&total)?))
}

/// Walk an `And[Distributed[x1, d1], Distributed[x2, d2], ...]` expression
/// (or a single `Distributed[x, d]`) and collect every `(var, dist)` pair.
/// Returns `None` if any branch isn't a well-formed `Distributed[...]`.
fn collect_distributed_pairs(expr: &Expr) -> Option<Vec<(String, Expr)>> {
  fn walk(expr: &Expr, out: &mut Vec<(String, Expr)>) -> bool {
    match expr {
      Expr::FunctionCall { name, args } if name == "And" => {
        args.iter().all(|a| walk(a, out))
      }
      Expr::FunctionCall { name, args }
        if name == "Distributed" && args.len() == 2 =>
      {
        if let Expr::Identifier(v) = &args[0] {
          out.push((v.clone(), args[1].clone()));
          true
        } else {
          false
        }
      }
      _ => false,
    }
  }
  let mut out = Vec::new();
  if walk(expr, &mut out) && !out.is_empty() {
    Some(out)
  } else {
    None
  }
}

/// Return the finite integer support of a discrete distribution as
/// `(Vec<Expr>, point_probability)` if and only if we can enumerate it
/// cheaply. Currently supports `DiscreteUniformDistribution[{a, b}]`.
fn discrete_finite_support(dist: &Expr) -> Option<(Vec<Expr>, Expr)> {
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  match name.as_str() {
    "DiscreteUniformDistribution" => {
      if args.len() != 1 {
        return None;
      }
      let Expr::List(range) = &args[0] else {
        return None;
      };
      if range.len() != 2 {
        return None;
      }
      let (Expr::Integer(lo), Expr::Integer(hi)) = (&range[0], &range[1])
      else {
        return None;
      };
      if hi < lo {
        return None;
      }
      let count = hi - lo + 1;
      let support: Vec<Expr> = (*lo..=*hi).map(Expr::Integer).collect();
      let prob = call("Rational", vec![int(1), int(count)]);
      Some((support, prob))
    }
    _ => None,
  }
}

/// Attempt to compute a joint discrete probability by enumerating the
/// Cartesian product of each variable's finite support. Returns `Ok(None)`
/// if any distribution isn't a supported discrete finite distribution.
fn try_joint_probability_discrete(
  event: &Expr,
  pairs: &[(String, Expr)],
) -> Result<Option<Expr>, InterpreterError> {
  // Collect (support, point_prob) for every variable.
  let mut per_var: Vec<(String, Vec<Expr>, Expr)> =
    Vec::with_capacity(pairs.len());
  for (var, dist) in pairs {
    let Some((support, prob)) = discrete_finite_support(dist) else {
      return Ok(None);
    };
    per_var.push((var.clone(), support, prob));
  }

  // Accumulate probability mass for all points where the event evaluates
  // to True after substituting the sampled values for each variable.
  let mut total: Expr = Expr::Integer(0);
  // Iterate the Cartesian product via an index vector.
  let sizes: Vec<usize> = per_var.iter().map(|(_, s, _)| s.len()).collect();
  let mut idx = vec![0usize; sizes.len()];
  loop {
    // Build the substituted event.
    let mut substituted = event.clone();
    let mut point_prob: Expr = Expr::Integer(1);
    for (i, (var, support, pprob)) in per_var.iter().enumerate() {
      substituted = crate::functions::plot::substitute_var(
        &substituted,
        var,
        &support[idx[i]],
      );
      point_prob = eval(&times(vec![point_prob, pprob.clone()]))?;
    }
    let evaluated = evaluate_expr_to_expr(&substituted)?;
    let is_true = matches!(&evaluated, Expr::Identifier(n) if n == "True");
    if is_true {
      total = eval(&plus(vec![total, point_prob]))?;
    }

    // Advance the index vector (little-endian odometer).
    let mut i = 0;
    loop {
      if i == sizes.len() {
        return Ok(Some(total));
      }
      idx[i] += 1;
      if idx[i] < sizes[i] {
        break;
      }
      idx[i] = 0;
      i += 1;
    }
  }
}

/// Extract a bound from a comparison involving the variable.
/// If `lower` is true, look for patterns like "a < x" or "a <= x" (lower bound = a).
/// If `lower` is false, look for patterns like "x < b" or "x <= b" (upper bound = b).
/// Returns (bound_value, operator).
fn extract_bound(
  expr: &Expr,
  var: &str,
  lower: bool,
) -> Option<(Expr, ComparisonOp)> {
  if let Expr::Comparison {
    operands,
    operators,
  } = expr
    && operands.len() == 2
    && operators.len() == 1
  {
    let op = &operators[0];
    let (left, right) = (&operands[0], &operands[1]);
    let is_left_var = matches!(left, Expr::Identifier(n) if n == var);
    let is_right_var = matches!(right, Expr::Identifier(n) if n == var);

    if lower {
      // Looking for: a < x or a <= x (lower bound is a)
      if is_right_var
        && matches!(op, ComparisonOp::Less | ComparisonOp::LessEqual)
      {
        return Some((left.clone(), *op));
      }
      // x > a or x >= a (lower bound is a)
      if is_left_var
        && matches!(op, ComparisonOp::Greater | ComparisonOp::GreaterEqual)
      {
        return Some((right.clone(), *op));
      }
    } else {
      // Looking for: x < b or x <= b (upper bound is b)
      if is_left_var
        && matches!(op, ComparisonOp::Less | ComparisonOp::LessEqual)
      {
        return Some((right.clone(), *op));
      }
      // b > x or b >= x (upper bound is b)
      if is_right_var
        && matches!(op, ComparisonOp::Greater | ComparisonOp::GreaterEqual)
      {
        return Some((left.clone(), *op));
      }
    }
  }
  None
}

// ─── Expectation ─────────────────────────────────────────────────────

/// Expectation[f(x), x \[Distributed] dist]
/// Computes E[f(x)] for known distributions.
/// `head[e, v \[Distributed] dist]` for a `v` that is no symbol: with a
/// symbol in its place, or without any variable where `v` is a number, a
/// string or a sum.
fn through_plain_variable(
  head: &str,
  e: &Expr,
  dist_spec: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args } = dist_spec else {
    return Ok(None);
  };
  let (true, [v, dist]) = (name == "Distributed", args.as_slice()) else {
    return Ok(None);
  };
  if matches!(v, Expr::Identifier(_) | Expr::List(_))
    || !names_distribution(dist)
  {
    return Ok(None);
  }
  let none = crate::functions::predicate_ast::is_numeric_q(v)
    || matches!(v, Expr::String(_))
    || matches!(v, Expr::FunctionCall { name, .. } if name == "Plus");
  if none {
    let without =
      crate::functions::string_ast::map_expr_tree(e, &|part: &Expr| {
        crate::evaluator::expr_equal(part, v).then(|| id_expr("Null"))
      });
    if !matches!(v, Expr::FunctionCall { .. })
      && !crate::evaluator::expr_equal(&without, e)
    {
      return Ok(None);
    }
    return Ok(match head {
      "Expectation" => Some(e.clone()),
      _ => Some(eval(&call1("Boole", e.clone()))?),
    });
  }
  let symbol = id_expr("System`Private`variate");
  let within = |from: &Expr, to: &Expr, e: Expr| {
    crate::functions::string_ast::map_expr_tree(&e, &|part: &Expr| {
      crate::evaluator::expr_equal(part, from).then(|| to.clone())
    })
  };
  let result = eval(&call(
    head,
    vec![
      within(v, &symbol, e.clone()),
      call("Distributed", vec![symbol.clone(), dist.clone()]),
    ],
  ))?;
  if expr_contains_head(&result, head) {
    return Ok(None);
  }
  Ok(Some(eval(&within(&symbol, v, result))?))
}

pub fn expectation_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Expectation expects 2 arguments".into(),
    ));
  }

  let expr = &args[0];
  let dist_spec = &args[1];
  let unevaluated = || Ok(unevaluated("Expectation", args));

  // E[f | cond] = E[f Boole[cond]] / P[cond].
  if let Expr::FunctionCall { name, args: cargs } = expr
    && name == "Conditioned"
    && cargs.len() == 2
  {
    let weighted = eval(&call(
      "Expectation",
      vec![
        times2(cargs[0].clone(), call1("Boole", cargs[1].clone())),
        dist_spec.clone(),
      ],
    ))?;
    let probability = eval(&call(
      "Probability",
      vec![cargs[1].clone(), dist_spec.clone()],
    ))?;
    if expr_contains_head(&weighted, "Expectation")
      || expr_contains_head(&probability, "Probability")
    {
      return unevaluated();
    }
    return eval(&div2(weighted, probability));
  }

  // Independent random variables, each with its own distribution: the
  // expectation over one after another.
  if let Expr::List(specs) = dist_spec
    && !specs.is_empty()
  {
    let mut result = expr.clone();
    for spec in specs {
      result = eval(&call("Expectation", vec![result, spec.clone()]))?;
      if expr_contains_head(&result, "Expectation") {
        return unevaluated();
      }
    }
    return Ok(result);
  }

  // A variable such as `x[1]` or `f[y]` is one like any other, and a number
  // or a sum is none that could occur.
  if let Some(result) = through_plain_variable("Expectation", expr, dist_spec)?
  {
    return Ok(result);
  }

  // Parse Distributed[vars, dist] — vars may be a single Identifier or a List
  // (for multivariate distributions such as ProbabilityDistribution[..., {x,…}, {y,…}]).
  let (vars, dist) = match dist_spec {
    Expr::FunctionCall { name, args: dargs }
      if name == "Distributed" && dargs.len() == 2 =>
    {
      let vars = match &dargs[0] {
        Expr::Identifier(v) => vec![v.clone()],
        Expr::List(items) => {
          let mut names = Vec::with_capacity(items.len());
          for item in items {
            if let Expr::Identifier(n) = item {
              names.push(n.clone());
            } else {
              return unevaluated();
            }
          }
          names
        }
        _ => {
          return unevaluated();
        }
      };
      (vars, &dargs[1])
    }
    _ => {
      return unevaluated();
    }
  };

  // An empirical distribution (EmpiricalDistribution[…], weighted or not)
  // weighs `expr` at each of its values.
  if vars.len() == 1
    && let Expr::FunctionCall { name, args: dargs } = dist
    && name == "DataDistribution"
    && let Some((weights, values)) = empirical_points(dargs)
  {
    let var = &vars[0];
    let terms: Vec<Expr> = weights
      .into_iter()
      .zip(values)
      .map(|(w, v)| {
        times2(
          w,
          call(
            "ReplaceAll",
            vec![expr.clone(), rule_expr(Expr::Identifier(var.clone()), v)],
          ),
        )
      })
      .collect();
    return eval(&Expr::FunctionCall {
      name: "Plus".to_string(),
      args: terms.into(),
    });
  }

  // Empirical (data-list) distribution:
  //   Expectation[expr, x \[Distributed] {d1, …, dn}]
  // is the sample mean of `expr` with `x` replaced by each data point.
  if let Expr::List(data) = dist
    && vars.len() == 1
    && !data.is_empty()
  {
    let var = &vars[0];
    let substituted: Vec<Expr> = data
      .iter()
      .map(|d| {
        call(
          "ReplaceAll",
          vec![
            expr.clone(),
            rule_expr(Expr::Identifier(var.clone()), d.clone()),
          ],
        )
      })
      .collect();
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Mean",
      vec![Expr::List(substituted.into())],
    ));
  }

  // Get distribution name and parameters
  let (dist_name, dargs) = match dist {
    Expr::FunctionCall { name, args: da } => (name.as_str(), da.as_slice()),
    _ => {
      return unevaluated();
    }
  };

  // ProbabilityDistribution[pdf, {x, lo, hi}, …] — evaluate as
  // Integrate[expr*pdf, {x, lo, hi}, …] after renaming the distribution's
  // dummy variables to the names supplied in `Distributed[vars, …]`.
  if dist_name == "ProbabilityDistribution"
    && let Some(result) =
      try_expectation_probability_distribution(expr, &vars, dargs)?
  {
    return Ok(result);
  }

  // CensoredDistribution[{a, b}, base] truncates `base` to the interval
  // [a, b], piling mass that falls outside onto the boundary. So
  //   E[f(x), x ~ CensoredDistribution[{a, b}, base]]
  //     = f(a)*P[X < a] + ∫_a^b f(x)*pdf_base(x) dx + f(b)*P[X > b]
  // where the boundary probabilities come from base's CDF.
  if dist_name == "CensoredDistribution"
    && vars.len() == 1
    && let Some(result) = try_expectation_censored(expr, &vars[0], dargs)?
  {
    return Ok(result);
  }

  // Additively-separable expectations against a multivariate
  // distribution with known marginals reduce to a sum of univariate
  // expectations. Each term in the Plus must touch at most one of the
  // distribution variables (constants pass through, mixed terms like
  // `x*y` keep the call symbolic).
  if vars.len() >= 2
    && let Some(marginals) = multivariate_marginals(dist_name, dargs, &vars)
    && let Some(result) =
      try_separable_multivariate_expectation(expr, &vars, &marginals)?
  {
    return Ok(result);
  }

  // For unsupported parameterizations (e.g. list-of-vars over a standard
  // distribution) just return unevaluated.
  if vars.len() != 1 {
    return unevaluated();
  }
  let var_name = vars.into_iter().next().unwrap();

  // Compute E[f(x)] using known moment formulas when a closed form exists
  // for this distribution. Distributions with no such formula (e.g. a
  // TruncatedDistribution wrapping a distribution with no elementary
  // variance) fall through to the symbolic/numerical paths below instead
  // of aborting the whole computation.
  let mean_variance = distribution_mean_variance(dist_name, dargs).ok();

  if let Some((mean, variance)) = &mean_variance {
    // Check if expr is just the variable (E[x] = mean)
    if matches!(expr, Expr::Identifier(n) if *n == var_name) {
      let mean = eval(mean)?;
      return if matches!(&mean, Expr::Identifier(n) if n == "Indeterminate") {
        unevaluated()
      } else {
        Ok(mean)
      };
    }

    // Check if expr is x^2 (E[x^2] = Var + Mean^2)
    if is_power_of_var(expr, &var_name, 2) {
      // For LogNormal and Weibull, Var + Mean^2 does not simplify to the
      // clean closed-form second moment (E^(2 m + 2 s^2), b^2 Gamma[1 +
      // 2/a]), so use the raw-moment formula directly.
      if matches!(
        dist_name,
        "LogNormalDistribution"
          | "WeibullDistribution"
          | "HalfNormalDistribution"
      ) && let Some(raw) = distribution_raw_moment(dist_name, dargs, 2)
      {
        return Ok(raw);
      }
      // A mean that exists only for some parameters is zero there.
      let result = if dist_name == "StudentTDistribution" && dargs.len() == 1 {
        variance.clone()
      } else {
        plus2(variance.clone(), pow2(mean.clone(), int(2)))
      };
      let result = eval(&result)?;
      return if matches!(&result, Expr::Identifier(n) if n == "Indeterminate") {
        unevaluated()
      } else {
        Ok(result)
      };
    }

    // Check for linear expressions: a*x + b
    if let Some((a, b)) = extract_linear(expr, &var_name) {
      // E[a*x + b] = a*E[x] + b
      let result = plus2(times2(a, mean.clone()), b);
      return eval(&result);
    }
  }

  // Polynomial integrands: exact raw moments (the numerical fallback
  // below truncates integration domains and used to return e.g. 0.7422
  // for E[x^3] under ExponentialDistribution[2] instead of 3/4)
  if let Some(result) =
    polynomial_expectation(expr, &var_name, dist_name, dargs)
  {
    return Ok(result);
  }

  // E[Boole[cond]] = Probability[cond, dist] — exact, rather than the numerical
  // integration below (which both loses precision and misses the clean closed
  // form, e.g. E[Boole[x > 0]] over a standard normal is exactly 1/2).
  if let Expr::FunctionCall { name, args: bargs } = expr
    && name == "Boole"
    && bargs.len() == 1
  {
    let prob = call("Probability", vec![bargs[0].clone(), dist_spec.clone()]);
    let prob = eval(&prob)?;
    return if distribution_kind(dist) == Some(DistributionKind::Discrete) {
      eval(&call1("Together", prob))
    } else {
      Ok(prob)
    };
  }

  // An indicator or piecewise integrand: integrate (or sum) it against the
  // density exactly, rather than by quadrature.
  if (expr_contains_head(expr, "Boole")
    || expr_contains_head(expr, "Piecewise"))
    && let Some(result) =
      indicator_expectation(expr, &var_name, dist, dist_name, dargs)
  {
    return Ok(result);
  }

  // Try exact symbolic integration E[g(x)] = ∫ g(x) f(x) dx over the support
  // before falling back to quadrature, so e.g.
  // Expectation[Sin[x], x ∈ UniformDistribution[{0, Pi}]] = 2/Pi rather than a
  // numerical surrogate.
  let expanded = eval(&call1("Expand", expr.clone()))?;
  if !crate::evaluator::pattern_matching::expr_equal(&expanded, expr)
    && let Some(result) =
      polynomial_expectation(&expanded, &var_name, dist_name, dargs)
  {
    return eval(&call1("Factor", result));
  }
  if !super::exact_expectation::is_numeric(dargs)
    && let Some(result) = super::exact_expectation::exact_expectation(
      expr, &var_name, dist_name, dargs,
    )
  {
    return Ok(result);
  }
  if let Some(result) =
    try_symbolic_expectation(expr, &var_name, dist_name, dargs)
  {
    return Ok(result);
  }

  if let Some(result) = super::exact_expectation::exact_expectation(
    expr, &var_name, dist_name, dargs,
  ) {
    return Ok(result);
  }
  // Only machine numbers call for quadrature.
  if contains_inexact_real(expr) || dargs.iter().any(contains_inexact_real) {
    return Ok(expectation_numerical(expr, &var_name, dist_name, dargs));
  }
  unevaluated()
}

/// Attempt an exact expectation via symbolic definite integration of
/// `g(x) f(x)` over the distribution's support. Returns None when the support
/// is not known symbolically or the definite integral does not evaluate.
fn try_symbolic_expectation(
  expr: &Expr,
  var: &str,
  dist_name: &str,
  dargs: &[Expr],
) -> Option<Expr> {
  // E[g(x)] over UniformDistribution[{a, b}] is Integrate[g, {x, a, b}]/(b-a).
  let (lo, hi) = match dist_name {
    "UniformDistribution" => match dargs {
      [] => (int(0), int(1)),
      [Expr::List(bounds)] if bounds.len() == 2 => {
        (bounds[0].clone(), bounds[1].clone())
      }
      _ => return None,
    },
    _ => return None,
  };
  let iter = Expr::List(vec![id_expr(var), lo.clone(), hi.clone()].into());
  let integral = call("Integrate", vec![expr.clone(), iter]);
  let result = eval(&div2(integral, minus2(hi, lo))).ok()?;
  // A definite integral that could not be done leaves an Integrate head; reject
  // it so the numerical fallback runs.
  if expr_contains_head(&result, "Integrate") {
    return None;
  }
  // The value for general exponents.
  if let Expr::FunctionCall { name, args } = &result
    && name == "ConditionalExpression"
  {
    return args.first().cloned();
  }
  Some(result)
}

use crate::functions::math_ast::expr_contains_head;

/// Split `expr` into `(c, rest)` where `c` is constant w.r.t. `var`.
/// Pulls out a single Times-factor or returns `(1, expr)`.
fn strip_constant_multiplier(expr: &Expr, var: &str) -> (Expr, Expr) {
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut consts: Vec<Expr> = Vec::new();
      let mut rest: Vec<Expr> = Vec::new();
      for arg in args {
        if contains_variable(arg, var) {
          rest.push(arg.clone());
        } else {
          consts.push(arg.clone());
        }
      }
      let c = match consts.len() {
        0 => Expr::Integer(1),
        1 => consts.remove(0),
        _ => times(consts),
      };
      let r = match rest.len() {
        0 => Expr::Integer(1),
        1 => rest.remove(0),
        _ => times(rest),
      };
      (c, r)
    }
    other => (Expr::Integer(1), other.clone()),
  }
}

/// Compute `Probability[event, x \[Distributed] ProbabilityDistribution[pdf, {x, lo, hi}]]`
/// by integrating the pdf over the sub-range carved out by `event`.
///
/// Supported event shapes (single variable, single iterator only):
///   - `x > k`, `x >= k`        → Integrate[pdf, {x, max(k,lo), hi}]
///   - `x < k`, `x <= k`        → Integrate[pdf, {x, lo, min(k,hi)}]
///   - `a < x < b`, `a ≤ x ≤ b` → Integrate[pdf, {x, max(a,lo), min(b,hi)}]
///   - `x \[Conditioned] y`     → P[x ∧ y] / P[y]
///     Returns `None` if the shape isn't recognized so the caller can fall back.
fn try_probability_probability_distribution(
  event: &Expr,
  var_name: &str,
  dargs: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::plot::substitute_var;

  if dargs.len() != 2 {
    return Ok(None);
  }
  let pdf_raw = &dargs[0];
  let iter = &dargs[1];

  let Expr::List(iter_items) = iter else {
    return Ok(None);
  };
  if iter_items.len() != 3 {
    return Ok(None);
  }
  let Expr::Identifier(dummy) = &iter_items[0] else {
    return Ok(None);
  };
  let lo = &iter_items[1];
  let hi = &iter_items[2];

  // Rename the distribution's dummy var to the user-supplied var_name in the pdf.
  let pdf = if dummy == var_name {
    pdf_raw.clone()
  } else {
    substitute_var(pdf_raw, dummy, &id_expr(var_name))
  };

  // Helper: build Integrate[pdf, {var, a, b}].
  let build_integral = |a: Expr, b: Expr| -> Expr {
    call(
      "Integrate",
      vec![
        pdf.clone(),
        Expr::List(vec![id_expr(var_name), a, b].into()),
      ],
    )
  };

  // Conditional events come in as Conditioned[lhs, rhs] (now parsed natively).
  // P[A \[Conditioned] B, x ~ d] = P[A ∧ B, x ~ d] / P[B, x ~ d] —
  // handled by the caller; nothing to do here.

  // `And[a, b]`: intersection of two sub-ranges, i.e. the tighter range. We
  // detect simple `var > k1 && var > k2` (etc.) shapes that reduce to a
  // single bounded integral.
  if let Expr::FunctionCall {
    name: head,
    args: aargs,
  } = event
    && head == "And"
    && aargs.len() == 2
  {
    let extract = |e: &Expr| -> Option<(ComparisonOp, Expr)> {
      // Returns (op, threshold) for `var <op> k` or `k <op> var` rephrased
      // so the variable is on the left.
      if let Expr::Comparison {
        operands,
        operators,
      } = e
        && operands.len() == 2
        && operators.len() == 1
      {
        let op = operators[0];
        let left = &operands[0];
        let right = &operands[1];
        let is_left_var = matches!(left, Expr::Identifier(n) if n == var_name);
        let is_right_var =
          matches!(right, Expr::Identifier(n) if n == var_name);
        if is_left_var {
          return Some((op, right.clone()));
        }
        if is_right_var {
          let flipped = match op {
            ComparisonOp::Less => ComparisonOp::Greater,
            ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
            ComparisonOp::Greater => ComparisonOp::Less,
            ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
            other => other,
          };
          return Some((flipped, left.clone()));
        }
      }
      None
    };
    if let (Some((op1, k1)), Some((op2, k2))) =
      (extract(&aargs[0]), extract(&aargs[1]))
    {
      let is_lower = |op: &ComparisonOp| {
        matches!(op, ComparisonOp::Greater | ComparisonOp::GreaterEqual)
      };
      let is_upper = |op: &ComparisonOp| {
        matches!(op, ComparisonOp::Less | ComparisonOp::LessEqual)
      };
      // Both lower bounds → use the larger one. Both upper → use the smaller.
      // One of each → bounded interval.
      let new_lo;
      let new_hi;
      if is_lower(&op1) && is_lower(&op2) {
        new_lo = call("Max", vec![k1, k2]);
        new_hi = hi.clone();
      } else if is_upper(&op1) && is_upper(&op2) {
        new_lo = lo.clone();
        new_hi = call("Min", vec![k1, k2]);
      } else if is_lower(&op1) && is_upper(&op2) {
        new_lo = k1;
        new_hi = k2;
      } else if is_upper(&op1) && is_lower(&op2) {
        new_lo = k2;
        new_hi = k1;
      } else {
        return Ok(None);
      }
      let integral = build_integral(new_lo, new_hi);
      return Ok(Some(eval(&integral)?));
    }
  }

  // Two-operand comparison
  if let Expr::Comparison {
    operands,
    operators,
  } = event
    && operands.len() == 2
    && operators.len() == 1
  {
    let op = &operators[0];
    let left = &operands[0];
    let right = &operands[1];
    let is_left_var = matches!(left, Expr::Identifier(n) if n == var_name);
    let is_right_var = matches!(right, Expr::Identifier(n) if n == var_name);

    // x > k or x >= k  →  Integrate[pdf, {x, k, hi}]
    if is_left_var
      && (*op == ComparisonOp::Greater || *op == ComparisonOp::GreaterEqual)
    {
      let integral = build_integral(right.clone(), hi.clone());
      return Ok(Some(eval(&integral)?));
    }
    // x < k or x <= k  →  Integrate[pdf, {x, lo, k}]
    if is_left_var
      && (*op == ComparisonOp::Less || *op == ComparisonOp::LessEqual)
    {
      let integral = build_integral(lo.clone(), right.clone());
      return Ok(Some(eval(&integral)?));
    }
    // k < x → x > k
    if is_right_var
      && (*op == ComparisonOp::Less || *op == ComparisonOp::LessEqual)
    {
      let integral = build_integral(left.clone(), hi.clone());
      return Ok(Some(eval(&integral)?));
    }
    // k > x → x < k
    if is_right_var
      && (*op == ComparisonOp::Greater || *op == ComparisonOp::GreaterEqual)
    {
      let integral = build_integral(lo.clone(), left.clone());
      return Ok(Some(eval(&integral)?));
    }
  }

  // Three-operand chained comparison: a < x < b
  if let Expr::Comparison {
    operands,
    operators,
  } = event
    && operands.len() == 3
    && operators.len() == 2
    && matches!(&operands[1], Expr::Identifier(n) if n == var_name)
  {
    let both_less = matches!(
      (&operators[0], &operators[1]),
      (
        ComparisonOp::Less | ComparisonOp::LessEqual,
        ComparisonOp::Less | ComparisonOp::LessEqual
      )
    );
    if both_less {
      let integral = build_integral(operands[0].clone(), operands[2].clone());
      return Ok(Some(eval(&integral)?));
    }
  }

  Ok(None)
}

/// Numerical wrapper for `Probability` — returns `N[Probability[…]]`.
pub fn n_probability_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let prob = probability_ast(args)?;
  // If it stayed unevaluated, re-wrap as NProbability so the user sees the
  // numerical-evaluation request rather than the symbolic fallback.
  if matches!(&prob, Expr::FunctionCall { name, .. } if name == "Probability") {
    if let Some(p) = n_probability_by_integration(&args[0], &args[1])? {
      return Ok(p);
    }
    return Ok(unevaluated("NProbability", args));
  }
  eval(&call1("N", prob))
}

/// `NProbability[event, x ~ dist]` for a continuous `dist` and an event
/// `Probability` can't decide symbolically (e.g. one calling a numeric-only
/// function): integrate `PDF[dist, x] Boole[event]` over the real line.
fn n_probability_by_integration(
  event: &Expr,
  dist_spec: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args } = dist_spec else {
    return Ok(None);
  };
  if name != "Distributed" || args.len() != 2 {
    return Ok(None);
  }
  let (Expr::Identifier(var), dist) = (&args[0], &args[1]) else {
    return Ok(None);
  };
  if distribution_kind(dist) != Some(DistributionKind::Continuous) {
    return Ok(None);
  }
  // Only a fully numeric event and distribution can be integrated.
  let probe = Expr::Real(0.5);
  let event_at = eval(&call(
    "ReplaceAll",
    vec![event.clone(), rule_expr(id_expr(var), probe.clone())],
  ))?;
  let density_at =
    eval(&call("N", vec![call("PDF", vec![dist.clone(), probe])]))?;
  if !matches!(&event_at, Expr::Identifier(b) if b == "True" || b == "False")
    || !matches!(density_at, Expr::Real(_) | Expr::Integer(_))
  {
    return Ok(None);
  }
  let x = id_expr(var);
  let integrand = times2(
    call("PDF", vec![dist.clone(), x.clone()]),
    call1("Boole", event.clone()),
  );
  let result = eval(&call(
    "NIntegrate",
    vec![
      integrand,
      Expr::List(
        vec![x, times2(int(-1), id_expr("Infinity")), id_expr("Infinity")]
          .into(),
      ),
    ],
  ));
  Ok(match result {
    Ok(r @ Expr::Real(_)) => Some(r),
    _ => None,
  })
}

/// Whether `d`, the right side of `x \[Distributed] d`, names a
/// distribution or a random process (rather than a symbol or a number,
/// which leave the call unevaluated).
fn names_distribution(d: &Expr) -> bool {
  matches!(d, Expr::FunctionCall { name, .. }
    if name.ends_with("Distribution") || name.ends_with("Process"))
}

/// The argument checks `Probability`, `Expectation`, `NProbability` and
/// `NExpectation` share: an argument after the second that is no option is
/// `nonopt` (and for `NExpectation` also `input`), and a second argument
/// that is no specification of random variables is `input`. Returns the
/// call to leave unevaluated, or `None` when the arguments are well formed.
pub fn probability_family_arguments(head: &str, args: &[Expr]) -> Option<Expr> {
  use crate::syntax::MessagePiece::{Expr as E, Text as T};
  let held = unevaluated(head, args);
  let is_option = |e: &Expr| match e {
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
    Expr::List(items) => items
      .iter()
      .all(|i| matches!(i, Expr::Rule { .. } | Expr::RuleDelayed { .. })),
    _ => false,
  };
  let input = || crate::emit_message(&format!("{head}::input: Invalid input."));
  // They look at their random variables before their options.
  if matches!(
    head,
    "Expectation" | "Probability" | "NProbability" | "NExpectation"
  ) && !spec(&args[1], head)
  {
    // (`Distributed` has reported a missing argument itself.)
    if !matches!(&args[1], Expr::FunctionCall { name, args }
      if name == "Distributed"
        && (args.len() == 1 || (args.len() > 2 && head == "Probability")))
    {
      input();
    }
    return Some(held);
  }
  if let Some(culprit) = args[2..].iter().find(|a| !is_option(a)) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      T(format!("{head}::nonopt: Options expected (instead of ")),
      E(culprit),
      T(") beyond position 2 in ".into()),
      E(&held),
      T(". An option must be a rule or a list of rules.".into()),
    ]));
    if head == "NExpectation" {
      input();
    }
    return Some(held);
  }
  // The second argument names the random variables and their
  // distributions, possibly conditioned or joined with `&&`. The numeric
  // forms need an actual distribution (NProbability also takes a data
  // list).
  fn spec(e: &Expr, head: &str) -> bool {
    match e {
      Expr::List(items) => {
        !items.is_empty() && items.iter().all(|i| spec(i, head))
      }
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Distributed" if args.len() > 2 && head == "Expectation" => true,
        "Distributed" if args.len() == 2 => match head {
          "NProbability" => {
            names_distribution(&args[1]) || matches!(&args[1], Expr::List(_))
          }
          "NExpectation" => names_distribution(&args[1]),
          _ => true,
        },
        "Conditioned" => args.len() == 2 && spec(&args[1], head),
        "And" => args.iter().all(|a| spec(a, head)),
        _ => false,
      },
      _ => false,
    }
  }
  if !spec(&args[1], head) {
    input();
    return Some(held);
  }
  None
}

/// Numerical wrapper for `Expectation` — returns `N[Expectation[…]]`.
pub fn n_expectation_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let exp = expectation_ast(args)?;
  // (No random variable leaves nothing to integrate over.)
  let fixed = matches!(args, [_, Expr::FunctionCall { name, args: spec }]
    if name == "Distributed"
      && spec
        .first()
        .is_some_and(crate::functions::predicate_ast::is_numeric_q));
  if fixed
    || matches!(&exp, Expr::FunctionCall { name, .. } if name == "Expectation")
  {
    if let [expr, Expr::FunctionCall { name, args: spec }] = args
      && name == "Distributed"
      && let [
        Expr::Identifier(var),
        Expr::FunctionCall { name, args: params },
      ] = spec.as_slice()
      && super::exact_expectation::is_numeric(params)
    {
      let value = expectation_numerical(expr, var, name, params);
      if !expr_contains_head(&value, "Expectation") {
        return Ok(value);
      }
    }
    return Ok(unevaluated("NExpectation", args));
  }
  eval(&call1("N", exp))
}

/// Implements `Expectation[f(x), x ~ CensoredDistribution[{a, b}, base]]`.
/// `dargs` is `[{a, b}, base_dist]`. Returns `None` if the shape doesn't
/// match so the caller can fall through.
fn try_expectation_censored(
  expr: &Expr,
  var: &str,
  dargs: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::plot::substitute_var;
  if dargs.len() != 2 {
    return Ok(None);
  }
  let Expr::List(bounds) = &dargs[0] else {
    return Ok(None);
  };
  if bounds.len() != 2 {
    return Ok(None);
  }
  let a = bounds[0].clone();
  let b = bounds[1].clone();
  let base = &dargs[1];

  // For a ProbabilityDistribution base, we have direct access to the pdf and
  // its domain. The integral over [a, b] uses the renamed pdf.
  if let Expr::FunctionCall {
    name: base_name,
    args: base_args,
  } = base
    && base_name == "ProbabilityDistribution"
    && base_args.len() == 2
    && let Expr::List(iter) = &base_args[1]
    && iter.len() == 3
    && let Expr::Identifier(dummy) = &iter[0]
  {
    let pdf = if dummy == var {
      base_args[0].clone()
    } else {
      substitute_var(&base_args[0], dummy, &id_expr(var))
    };
    // Integrate f(x) * pdf(x) from a to b.
    let mid_integral = call(
      "Integrate",
      vec![
        times2(expr.clone(), pdf.clone()),
        Expr::List(vec![id_expr(var), a.clone(), b.clone()].into()),
      ],
    );
    // P[X < a] and P[X > b] via integrals of pdf over (lo, a) / (b, hi).
    let p_below = {
      let lo = iter[1].clone();
      call(
        "Integrate",
        vec![
          pdf.clone(),
          Expr::List(vec![id_expr(var), lo, a.clone()].into()),
        ],
      )
    };
    let p_above = {
      let hi = iter[2].clone();
      call(
        "Integrate",
        vec![pdf, Expr::List(vec![id_expr(var), b.clone(), hi].into())],
      )
    };
    let f_at_a = substitute_var(expr, var, &a);
    let f_at_b = substitute_var(expr, var, &b);
    let total = plus2(
      times2(f_at_a, p_below),
      plus2(eval(&mid_integral)?, times2(f_at_b, p_above)),
    );
    return Ok(Some(eval(&total)?));
  }

  // For a base distribution Woxi already understands, use its CDF / PDF.
  // We compute the components via integrals against PDF if available.
  let base_name = match base {
    Expr::FunctionCall { name, .. } => name.as_str(),
    _ => return Ok(None),
  };
  // Generic numerical fallback would go here. For now, only the
  // ProbabilityDistribution path is wired up since that covers the
  // example notebook; bail out otherwise.
  let _ = base_name;
  Ok(None)
}

/// Compute `Expectation[f, vars \[Distributed] ProbabilityDistribution[pdf, {a,…}, {b,…}, …]]`
/// by reducing to `Integrate[f * pdf, {a,…}, …]` over the declared domain.
///
/// `dargs` is the argument list of the `ProbabilityDistribution` head:
/// `[pdf_expr, {var1, lo, hi}, {var2, lo, hi}, …]`.
/// `vars` are the names supplied in the `Distributed[…]` LHS; they replace
/// the distribution's dummy variable names so the user can write
/// `Expectation[x, x ~ ProbabilityDistribution[2/y^3, {y, 1, ∞}]]`
/// and have `y` rebound to `x` for the integral.
fn try_expectation_probability_distribution(
  expr: &Expr,
  vars: &[String],
  dargs: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::plot::substitute_var;

  if dargs.len() < 2 {
    return Ok(None);
  }
  let pdf = &dargs[0];
  let iters = &dargs[1..];

  // Number of supplied variables must match the number of iterators.
  if iters.len() != vars.len() {
    return Ok(None);
  }

  // Substitute distribution's dummy variable names with user-supplied names
  // in both the pdf and integration iterators.
  let mut pdf_sub = pdf.clone();
  let mut new_iters: Vec<Expr> = Vec::with_capacity(iters.len());
  for (i, iter) in iters.iter().enumerate() {
    let Expr::List(items) = iter else {
      return Ok(None);
    };
    if items.len() != 3 {
      return Ok(None);
    }
    let Expr::Identifier(dummy) = &items[0] else {
      return Ok(None);
    };
    let target = &vars[i];
    if dummy != target {
      let new_var = Expr::Identifier(target.clone());
      pdf_sub = substitute_var(&pdf_sub, dummy, &new_var);
    }
    new_iters.push(Expr::List(
      vec![
        Expr::Identifier(target.clone()),
        items[1].clone(),
        items[2].clone(),
      ]
      .into(),
    ));
  }

  // Build Integrate[expr * pdf, iter1, iter2, …]
  let integrand = times2(expr.clone(), pdf_sub);
  let mut integrate_args: Vec<Expr> = Vec::with_capacity(1 + new_iters.len());
  integrate_args.push(integrand);
  integrate_args.extend(new_iters);
  let integral = call("Integrate", integrate_args);
  Ok(Some(eval(&integral)?))
}

/// Parameters of a BinormalDistribution as `(m1, m2, s1, s2, rho)`.
///   BinormalDistribution[{m1, m2}, {s1, s2}, rho]  — full form
///   BinormalDistribution[rho]                       — standard (means 0,
///                                                     unit variances)
/// Returns `None` for any other shape.
pub fn binormal_params(
  dargs: &[Expr],
) -> Option<(Expr, Expr, Expr, Expr, Expr)> {
  match dargs {
    [Expr::List(m), Expr::List(s), rho] if m.len() == 2 && s.len() == 2 => {
      Some((
        m[0].clone(),
        m[1].clone(),
        s[0].clone(),
        s[1].clone(),
        rho.clone(),
      ))
    }
    [rho] => Some((
      Expr::Integer(0),
      Expr::Integer(0),
      Expr::Integer(1),
      Expr::Integer(1),
      rho.clone(),
    )),
    _ => None,
  }
}

/// Returns (Mean, Variance) as symbolic expressions for known distributions.
pub fn distribution_mean_variance(
  dist_name: &str,
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  // Over a box the components are taken one by one.
  if let Some(sides) = uniform_box(dist_name, dargs) {
    let mut means = Vec::with_capacity(sides.len());
    let mut variances = Vec::with_capacity(sides.len());
    for (a, b) in sides {
      let side = [Expr::List(vec![a, b].into())];
      let (mean, variance) = distribution_mean_variance(dist_name, &side)?;
      means.push(mean);
      variances.push(variance);
    }
    return Ok((Expr::List(means.into()), Expr::List(variances.into())));
  }
  if let Some(found) =
    super::derived_distributions::mean_and_variance(dist_name, dargs)
  {
    return Ok(found);
  }
  match dist_name {
    "SmoothKernelDistribution" => smooth_kernel_mean_variance(dargs)
      .ok_or_else(|| {
        InterpreterError::EvaluationError(
          "SmoothKernelDistribution: unsupported specification".into(),
        )
      }),
    "ErlangDistribution" if dargs.len() == 2 => distribution_mean_variance(
      "GammaDistribution",
      &erlang_gamma_dargs(dargs)?,
    ),
    "CoxianDistribution" => coxian_mean_variance(dargs),
    "BatesDistribution" => bates_mean_variance(dargs).ok_or_else(|| {
      InterpreterError::EvaluationError(
        "BatesDistribution: unsupported specification".into(),
      )
    }),
    "KDistribution" => k_mean_variance(dargs).ok_or_else(|| {
      InterpreterError::EvaluationError(
        "KDistribution: unsupported specification".into(),
      )
    }),
    "FisherZDistribution" => fisher_z_mean_variance(dargs).ok_or_else(|| {
      InterpreterError::EvaluationError(
        "FisherZDistribution: unsupported specification".into(),
      )
    }),
    "DavisDistribution" => davis_mean_variance(dargs).ok_or_else(|| {
      InterpreterError::EvaluationError(
        "DavisDistribution: unsupported specification".into(),
      )
    }),
    "VonMisesDistribution" => {
      let Some(()) = vonmises_checked(dargs) else {
        return Err(InterpreterError::EvaluationError(
          "VonMisesDistribution: invalid parameters".into(),
        ));
      };
      // Only the mean has a closed form; Variance/StandardDeviation
      // stay unevaluated in wolframscript (VonMises is not listed for
      // the variance dispatch, so the second component is unused).
      Ok((dargs[0].clone(), indeterminate()))
    }
    "HyperexponentialDistribution" => hyperexponential_mean_variance(dargs),
    "BeniniDistribution" => benini_mean_variance(dargs),
    "HotellingTSquareDistribution" => hotelling_mean_variance(dargs),
    "TukeyLambdaDistribution" => tukey_lambda_mean_variance(dargs),
    "TsallisQGaussianDistribution" => tsallis_qgaussian_mean_variance(dargs),
    "VarianceGammaDistribution" => variance_gamma_mean_variance(dargs),
    "HoytDistribution" => hoyt_mean_variance(dargs),
    "CompoundPoissonDistribution" => compound_poisson_mean_variance(dargs),
    "WakebyDistribution" => wakeby_mean_variance(dargs),
    "MaxwellDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "MaxwellDistribution expects 1 argument".into(),
        ));
      }
      maxwell_mean_variance(&dargs[0])
    }
    "BorelTannerDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "BorelTannerDistribution expects 2 arguments".into(),
        ));
      }
      borel_tanner_mean_variance(&dargs[0], &dargs[1])
    }
    "BenktanderGibratDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "BenktanderGibratDistribution expects 2 arguments".into(),
        ));
      }
      benktander_gibrat_mean_variance(&dargs[0], &dargs[1])
    }
    "ZipfDistribution" => zipf_mean_variance(dargs),
    "WaringYuleDistribution" => waring_yule_mean_variance(dargs),
    "BenfordDistribution" => benford_mean_variance(dargs),
    "BenktanderWeibullDistribution" => benktander_weibull_mean_variance(dargs),
    "GumbelDistribution" => gumbel_mean_variance(dargs),
    "SkewNormalDistribution" => skew_normal_mean_variance(dargs),
    "SechDistribution" => sech_mean_variance(dargs),
    "WignerSemicircleDistribution" => wigner_mean_variance(dargs),
    // Mean s^2 and variance l s^4.
    "MarchenkoPasturDistribution" if dargs.len() == 2 => {
      let s2 = pow2(dargs[1].clone(), int(2));
      Ok((
        eval(&s2)?,
        eval(&times(vec![dargs[0].clone(), pow2(s2, int(2))]))?,
      ))
    }
    "TriangularDistribution" => triangular_mean_variance(dargs),
    "MaxStableDistribution" => {
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "MaxStableDistribution expects 3 arguments".into(),
        ));
      }
      max_stable_mean_variance(&dargs[0], &dargs[1], &dargs[2])
    }
    "MinStableDistribution" => {
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "MinStableDistribution expects 3 arguments".into(),
        ));
      }
      min_stable_mean_variance(&dargs[0], &dargs[1], &dargs[2])
    }
    "RiceDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "RiceDistribution expects 2 arguments".into(),
        ));
      }
      rice_mean_variance(&dargs[0], &dargs[1])
    }
    "ExponentialPowerDistribution" => {
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "ExponentialPowerDistribution expects 3 arguments".into(),
        ));
      }
      let (k, m, s) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
      // Mean = m; Var = k^(2/k) s^2 Gamma[3/k] / Gamma[1/k]
      let var = div2(
        times2(
          pow2(k.clone(), div2(int(2), k.clone())),
          times2(pow2(s, int(2)), gamma(div2(int(3), k.clone()))),
        ),
        gamma(pow2(k, int(-1))),
      );
      Ok((m, var))
    }
    "NoncentralChiSquareDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "NoncentralChiSquareDistribution expects 2 arguments".into(),
        ));
      }
      let (nu, lam) = (dargs[0].clone(), dargs[1].clone());
      // Mean = v + l, Var = 2 v + 4 l
      let mean = plus2(nu.clone(), lam.clone());
      let var = plus2(times2(int(2), nu), times2(int(4), lam));
      Ok((mean, var))
    }
    "BetaPrimeDistribution" if dargs.len() == 4 => {
      Ok(beta_prime4_mean_variance(dargs))
    }
    "BetaPrimeDistribution" => {
      if dargs.len() != 2 && dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "BetaPrimeDistribution expects 2 to 4 arguments".into(),
        ));
      }
      // The 3-argument form BetaPrimeDistribution[p, q, s] scales the standard
      // mean by s and the variance by s^2.
      let scale = if dargs.len() == 3 {
        dargs[2].clone()
      } else {
        int(1)
      };
      let (p, q) = (dargs[0].clone(), dargs[1].clone());
      // Resolve the q-conditions up front for numeric q so the dead
      // branch never evaluates (a literal p/0 would message infy)
      let q_num: Option<f64> = match &q {
        Expr::Integer(v) => Some(*v as f64),
        Expr::Real(v) => Some(*v),
        Expr::FunctionCall { name, args } if name == "Rational" => {
          match (&args[0], &args[1]) {
            (Expr::Integer(a), Expr::Integer(b)) if *b != 0 => {
              Some(*a as f64 / *b as f64)
            }
            _ => None,
          }
        }
        _ => None,
      };
      let mean_base = div2(p.clone(), plus2(int(-1), q.clone()));
      // Mean = Piecewise[{{p/(q-1), q > 1}}, Infinity]; the 3-arg form scales
      // this by the scale parameter s.
      let mean_value = if dargs.len() == 3 {
        eval(&times2(scale.clone(), mean_base))?
      } else {
        mean_base
      };
      let mean = match q_num {
        Some(v) if v > 1.0 => mean_value,
        Some(_) => infinity(),
        None => piecewise(
          vec![(
            mean_value,
            comparison(q.clone(), ComparisonOp::Greater, int(1)),
          )],
          infinity(),
        ),
      };
      // Var = Piecewise[{{p(p+q-1)/((q-2)(q-1)^2), q > 2}}, Indeterminate];
      // the 3-arg form scales this by s^2.
      let var_base = div2(
        times2(p.clone(), plus2(plus2(int(-1), p.clone()), q.clone())),
        times2(
          plus2(int(-2), q.clone()),
          pow2(plus2(int(-1), q.clone()), int(2)),
        ),
      );
      let var_value = if dargs.len() == 3 {
        eval(&times2(pow2(scale.clone(), int(2)), var_base))?
      } else {
        var_base
      };
      let var = match q_num {
        Some(v) if v > 2.0 => var_value,
        Some(_) => indeterminate(),
        None => piecewise(
          vec![(var_value, comparison(q, ComparisonOp::Greater, int(2)))],
          indeterminate(),
        ),
      };
      Ok((mean, var))
    }
    "BetaBinomialDistribution" => {
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "BetaBinomialDistribution expects 3 arguments".into(),
        ));
      }
      let (a, b, n) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
      // Mean = a n / (a + b)
      let mean =
        div2(times2(a.clone(), n.clone()), plus2(a.clone(), b.clone()));
      // Var = a b n (a + b + n) / ((a + b)^2 (1 + a + b))
      let var = div2(
        times2(
          times2(a.clone(), b.clone()),
          times2(n.clone(), plus2(plus2(a.clone(), b.clone()), n)),
        ),
        times2(
          pow2(plus2(a.clone(), b.clone()), int(2)),
          plus2(int(1), plus2(a, b)),
        ),
      );
      Ok((mean, var))
    }
    "ExpGammaDistribution" => {
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "ExpGammaDistribution expects 3 arguments".into(),
        ));
      }
      let (k, t, m) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
      let polygamma = |n: i128| call("PolyGamma", vec![int(n), k.clone()]);
      // Mean = m + t PolyGamma[0, k]; Variance = t^2 PolyGamma[1, k].
      let mean = plus2(m, times2(t.clone(), polygamma(0)));
      let var = times2(pow2(t, int(2)), polygamma(1));
      Ok((mean, var))
    }
    "LogGammaDistribution" => {
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "LogGammaDistribution expects 3 arguments".into(),
        ));
      }
      let (a, b, m) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
      // Mean = Piecewise[{{-1 + (1-b)^(-a) + m, b < 1}}, Infinity]
      let mean_val = plus2(
        plus2(
          int(-1),
          pow2(minus2(int(1), b.clone()), times2(int(-1), a.clone())),
        ),
        m,
      );
      let mean = piecewise(
        vec![(mean_val, comparison(b.clone(), ComparisonOp::Less, int(1)))],
        infinity(),
      );
      // Var = Piecewise[{{(1-2b)^(-a) - (1-b)^(-2a), b < 1/2}}, Infinity]
      let var_val = minus2(
        pow2(
          minus2(int(1), times2(int(2), b.clone())),
          times2(int(-1), a.clone()),
        ),
        pow2(minus2(int(1), b.clone()), times2(int(-2), a)),
      );
      let var = piecewise(
        vec![(
          var_val,
          comparison(b, ComparisonOp::Less, div2(int(1), int(2))),
        )],
        infinity(),
      );
      Ok((mean, var))
    }
    "PERTDistribution" => {
      let Some((a, b, m, g)) = pert_params(dargs) else {
        return Err(InterpreterError::EvaluationError(
          "PERTDistribution expects {min, max} and a mode".into(),
        ));
      };
      if dargs.len() == 2 {
        // Mean = (a + b + 4 m)/6; Variance = ((-a+5b-4m)(-5a+b+4m))/252.
        let mean = eval(&div2(
          plus2(plus2(a.clone(), b.clone()), times2(int(4), m.clone())),
          int(6),
        ))?;
        let f1 = plus2(
          plus2(times2(int(-1), a.clone()), times2(int(5), b.clone())),
          times2(int(-4), m.clone()),
        );
        let f2 = plus2(plus2(times2(int(-5), a), b), times2(int(4), m));
        let var = eval(&div2(times2(f1, f2), int(252)))?;
        Ok((mean, var))
      } else {
        // Mean = (a + b + g m)/(2 + g);
        // Variance = ((-a + b + b g - g m)(b - a(1 + g) + g m)) /
        //   ((2 + g)^2 (3 + g)). The symbolic form is value-correct but
        //   the caller's canonicalization orders the two Plus factors
        //   differently from wolframscript (the known sum-vs-sum Times
        //   ordering divergence).
        let mean = eval(&div2(
          plus2(plus2(a.clone(), b.clone()), times2(g.clone(), m.clone())),
          plus2(int(2), g.clone()),
        ))?;
        let numeric = [&a, &b, &m, &g]
          .iter()
          .all(|e| try_eval_to_f64(e).is_some());
        let f1 = plus(vec![
          times2(int(-1), a.clone()),
          b.clone(),
          times2(b.clone(), g.clone()),
          times2(int(-1), times2(g.clone(), m.clone())),
        ]);
        let f2 = plus(vec![
          b,
          times2(int(-1), times2(a, plus2(int(1), g.clone()))),
          times2(g.clone(), m),
        ]);
        let var_expr = div2(
          times2(f1, f2),
          times2(pow2(plus2(int(2), g.clone()), int(2)), plus2(int(3), g)),
        );
        let var = if numeric { eval(&var_expr)? } else { var_expr };
        Ok((mean, var))
      }
    }
    "PowerDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "PowerDistribution expects 2 arguments".into(),
        ));
      }
      let (k, a) = (dargs[0].clone(), dargs[1].clone());
      // Mean = a/(k + a k); Variance = a/((1+a)^2 (2+a) k^2).
      let mean = eval(&div2(
        a.clone(),
        plus2(k.clone(), times2(a.clone(), k.clone())),
      ))?;
      let var = eval(&div2(
        a.clone(),
        times2(
          times2(pow2(plus2(int(1), a.clone()), int(2)), plus2(int(2), a)),
          pow2(k, int(2)),
        ),
      ))?;
      Ok((mean, var))
    }
    "KumaraswamyDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "KumaraswamyDistribution expects 2 arguments".into(),
        ));
      }
      let (a, b) = (dargs[0].clone(), dargs[1].clone());
      let beta = |y: Expr| call("Beta", vec![b.clone(), y]);
      // Mean = b Beta[b, 1 + 1/a]; raw 2nd moment = b Beta[b, 1 + 2/a].
      let mean =
        times2(b.clone(), beta(plus2(int(1), div2(int(1), a.clone()))));
      let raw2 = times2(b.clone(), beta(plus2(int(1), div2(int(2), a))));
      // Variance = E[x^2] - Mean^2.
      let var = eval(&minus2(raw2, pow2(mean.clone(), int(2))))?;
      Ok((mean, var))
    }
    "BetaNegativeBinomialDistribution" => {
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "BetaNegativeBinomialDistribution expects 3 arguments".into(),
        ));
      }
      let (a, b, n) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
      let a_minus_1 = plus2(int(-1), a.clone());
      // Mean = Piecewise[{{b n/(a-1), a > 1}}, Infinity]
      let mean_val = div2(times2(b.clone(), n.clone()), a_minus_1.clone());
      let mean = piecewise(
        vec![(
          mean_val,
          comparison(a.clone(), ComparisonOp::Greater, int(1)),
        )],
        infinity(),
      );
      // Var = Piecewise[{{b(a+b-1)n(a+n-1)/((a-2)(a-1)^2), a > 2}}, Infinity]
      let num = times2(
        times2(b.clone(), plus2(plus2(int(-1), a.clone()), b)),
        times2(n.clone(), plus2(plus2(int(-1), a.clone()), n)),
      );
      let den = times2(plus2(int(-2), a.clone()), pow2(a_minus_1, int(2)));
      let var_val = div2(num, den);
      let var = piecewise(
        vec![(var_val, comparison(a, ComparisonOp::Greater, int(2)))],
        infinity(),
      );
      Ok((mean, var))
    }
    "UniformSumDistribution" => {
      // Mean = n(a+b)/2, Var = n(b-a)^2/12 (default range {0, 1})
      let (n, a, b) = match dargs {
        [n] => (n.clone(), int(0), int(1)),
        [n, Expr::List(bounds)] if bounds.len() == 2 => {
          (n.clone(), bounds[0].clone(), bounds[1].clone())
        }
        _ => {
          return Err(InterpreterError::EvaluationError(
            "UniformSumDistribution expects n or n, {min, max}".into(),
          ));
        }
      };
      let mean = div2(times2(plus2(a.clone(), b.clone()), n.clone()), int(2));
      let var = div2(times2(pow2(minus2(b, a), int(2)), n), int(12));
      Ok((mean, var))
    }
    "NormalDistribution" => {
      let (mu, sigma) = match dargs.len() {
        0 => (int(0), int(1)),
        2 => (dargs[0].clone(), dargs[1].clone()),
        _ => {
          return Err(InterpreterError::EvaluationError(
            "NormalDistribution expects 0 or 2 arguments".into(),
          ));
        }
      };
      // Mean = mu, Var = sigma^2
      Ok((mu, pow2(sigma, int(2))))
    }
    "UniformDistribution" => {
      let (a, b) = match dargs.len() {
        0 => (int(0), int(1)),
        1 => {
          if let Expr::List(bounds) = &dargs[0] {
            if bounds.len() == 2 {
              (bounds[0].clone(), bounds[1].clone())
            } else {
              return Err(InterpreterError::EvaluationError(
                "UniformDistribution: expected {min, max}".into(),
              ));
            }
          } else {
            return Err(InterpreterError::EvaluationError(
              "UniformDistribution: expected a list".into(),
            ));
          }
        }
        _ => {
          return Err(InterpreterError::EvaluationError(
            "UniformDistribution expects 0 or 1 argument".into(),
          ));
        }
      };
      // Mean = (a+b)/2, Var = (b-a)^2/12
      let mean = div2(plus2(a.clone(), b.clone()), int(2));
      let var = div2(pow2(minus2(b, a), int(2)), int(12));
      Ok((mean, var))
    }
    "ExponentialDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "ExponentialDistribution expects 1 argument".into(),
        ));
      }
      let lambda = dargs[0].clone();
      // Mean = 1/lambda, Var = 1/lambda^2
      let mean = div2(int(1), lambda.clone());
      let var = div2(int(1), pow2(lambda, int(2)));
      Ok((mean, var))
    }
    "PoissonDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "PoissonDistribution expects 1 argument".into(),
        ));
      }
      let mu = dargs[0].clone();
      // Mean = mu, Var = mu
      Ok((mu.clone(), mu))
    }
    "BernoulliDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "BernoulliDistribution expects 1 argument".into(),
        ));
      }
      let p = dargs[0].clone();
      // Mean = p, Var = p(1-p)
      let var = times2(p.clone(), minus2(int(1), p.clone()));
      Ok((p, var))
    }
    "SkellamDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "SkellamDistribution expects 2 arguments".into(),
        ));
      }
      // X = Poisson(a) - Poisson(b): Mean = a - b, Var = a + b.
      let (a, b) = (dargs[0].clone(), dargs[1].clone());
      Ok((minus2(a.clone(), b.clone()), plus2(a, b)))
    }
    "PolyaAeppliDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "PolyaAeppliDistribution expects 2 arguments".into(),
        ));
      }
      // Geometric-Poisson: Mean = t/(1-p), Var = (1+p) t / (1-p)^2.
      let (t, p) = (dargs[0].clone(), dargs[1].clone());
      let one_minus_p = minus2(int(1), p.clone());
      let mean = div2(t.clone(), one_minus_p.clone());
      let var = div2(times2(plus2(int(1), p), t), pow2(one_minus_p, int(2)));
      Ok((mean, var))
    }
    "ChiDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "ChiDistribution expects 1 argument".into(),
        ));
      }
      // Mean = Sqrt[2] Gamma[(1+k)/2] / Gamma[k/2];
      // Var  = k - 2 Gamma[(1+k)/2]^2 / Gamma[k/2]^2.
      // Simplify re-combines the Sqrt ratios that arise from evaluating the
      // half-integer Gammas (e.g. Sqrt[Pi]/Sqrt[2] -> Sqrt[Pi/2]).
      let k = dargs[0].clone();
      let g_kp1 = gamma(div2(plus2(int(1), k.clone()), int(2)));
      let g_k = gamma(div2(k.clone(), int(2)));
      let mean_raw =
        div2(times2(call1("Sqrt", int(2)), g_kp1.clone()), g_k.clone());
      let mean = eval(&call1("Simplify", mean_raw))?;
      let var_raw = minus2(
        k,
        div2(times2(int(2), pow2(g_kp1, int(2))), pow2(g_k, int(2))),
      );
      let var = if crate::functions::predicate_ast::is_numeric_q(&dargs[0]) {
        eval(&var_raw)?
      } else {
        eval(&call1("Simplify", var_raw))?
      };
      Ok((mean, var))
    }
    "BinomialDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "BinomialDistribution expects 2 arguments".into(),
        ));
      }
      let n = dargs[0].clone();
      let p = dargs[1].clone();
      // Mean = n*p, Var = n*(1-p)*p
      let mean = times2(n.clone(), p.clone());
      let var = times2(times2(n, minus2(int(1), p.clone())), p);
      Ok((mean, var))
    }
    "GammaDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "GammaDistribution expects 2 arguments".into(),
        ));
      }
      let alpha = dargs[0].clone();
      let beta = dargs[1].clone();
      // Mean = alpha*beta, Var = alpha*beta^2
      let mean = times2(alpha.clone(), beta.clone());
      let var = times2(alpha, pow2(beta, int(2)));
      Ok((mean, var))
    }
    "HypergeometricDistribution" => {
      // HypergeometricDistribution[n, n_succ, n_tot]: draw n without
      // replacement from a population of n_tot with n_succ successes.
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "HypergeometricDistribution expects 3 arguments".into(),
        ));
      }
      let n = dargs[0].clone();
      let ns = dargs[1].clone();
      let nt = dargs[2].clone();
      // Mean = (n*ns)/nt.
      let mean = div2(times2(n.clone(), ns.clone()), nt.clone());
      // Var = (n*ns*(1 - ns/nt)*(nt - n)) / ((nt - 1)*nt).
      let var = div2(
        times2(
          times2(
            times2(n.clone(), ns.clone()),
            minus2(int(1), div2(ns, nt.clone())),
          ),
          minus2(nt.clone(), n),
        ),
        times2(minus2(nt.clone(), int(1)), nt),
      );
      Ok((mean, var))
    }
    "BetaDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "BetaDistribution expects 2 arguments".into(),
        ));
      }
      let a = dargs[0].clone();
      let b = dargs[1].clone();
      // Mean = a/(a+b), Var = a*b / ((a+b)^2 * (a+b+1))
      let ab = plus2(a.clone(), b.clone());
      let mean = div2(a.clone(), ab.clone());
      let var = div2(
        times2(a, b),
        times2(pow2(ab.clone(), int(2)), plus2(ab, int(1))),
      );
      Ok((mean, var))
    }
    "StudentTDistribution" => {
      // Standard StudentTDistribution[nu] (mean 0, scale 1) or the
      // location-scale StudentTDistribution[m, s, nu].
      let (m, s, nu) = match dargs.len() {
        1 => (int(0), int(1), dargs[0].clone()),
        3 => (dargs[0].clone(), dargs[1].clone(), dargs[2].clone()),
        _ => {
          return Err(InterpreterError::EvaluationError(
            "StudentTDistribution expects 1 or 3 arguments".into(),
          ));
        }
      };
      // Mean = Piecewise[{{m, nu > 1}}, Indeterminate]
      let mean = piecewise(
        vec![(m, comparison(nu.clone(), ComparisonOp::Greater, int(1)))],
        indeterminate(),
      );
      // Var = Piecewise[{{s^2 nu/(nu-2), nu > 2}}, Indeterminate];
      // for the 1-arg form s == 1, giving nu/(nu-2).
      let var_value = if matches!(s, Expr::Integer(1)) {
        div2(nu.clone(), plus2(int(-2), nu.clone()))
      } else {
        div2(
          times2(pow2(s, int(2)), nu.clone()),
          plus2(int(-2), nu.clone()),
        )
      };
      let var = piecewise(
        vec![(var_value, comparison(nu, ComparisonOp::Greater, int(2)))],
        indeterminate(),
      );
      Ok((mean, var))
    }
    "FRatioDistribution" => {
      // FRatioDistribution[n, m]: F distribution with n and m degrees of
      // freedom. Mean and variance exist only for m > 2 and m > 4.
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "FRatioDistribution expects 2 arguments".into(),
        ));
      }
      let n = dargs[0].clone();
      let m = dargs[1].clone();
      // Mean = Piecewise[{{m/(-2 + m), m > 2}}, Indeterminate]
      let mean = piecewise(
        vec![(
          div2(m.clone(), plus2(int(-2), m.clone())),
          comparison(m.clone(), ComparisonOp::Greater, int(2)),
        )],
        indeterminate(),
      );
      // Var = Piecewise[{{(2 m^2 (-2 + m + n)) /
      //                   ((-4 + m) (-2 + m)^2 n), m > 4}}, Indeterminate]
      let var_num = times2(
        times2(int(2), pow2(m.clone(), int(2))),
        plus2(plus2(int(-2), m.clone()), n.clone()),
      );
      let var_den = times2(
        times2(
          plus2(int(-4), m.clone()),
          pow2(plus2(int(-2), m.clone()), int(2)),
        ),
        n,
      );
      let var = piecewise(
        vec![(
          div2(var_num, var_den),
          comparison(m, ComparisonOp::Greater, int(4)),
        )],
        indeterminate(),
      );
      Ok((mean, var))
    }
    "LogNormalDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "LogNormalDistribution expects 2 arguments".into(),
        ));
      }
      let mu = dargs[0].clone();
      let sigma = dargs[1].clone();
      // Mean = E^(mu + sigma^2/2)
      let mean = pow2(
        id_expr("E"),
        plus2(mu.clone(), div2(pow2(sigma.clone(), int(2)), int(2))),
      );
      // Var = E^(2*mu + sigma^2) * (E^(sigma^2) - 1)
      let var = times2(
        pow2(
          id_expr("E"),
          plus2(times2(int(2), mu), pow2(sigma.clone(), int(2))),
        ),
        minus2(pow2(id_expr("E"), pow2(sigma, int(2))), int(1)),
      );
      Ok((mean, var))
    }
    "ChiSquareDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "ChiSquareDistribution expects 1 argument".into(),
        ));
      }
      let k = dargs[0].clone();
      // Mean = k, Var = 2*k
      let mean = k.clone();
      let var = times2(int(2), k);
      Ok((mean, var))
    }
    "ParetoDistribution" if dargs.len() == 3 => {
      Ok(pareto3_mean_variance(dargs))
    }
    "ParetoDistribution" if dargs.len() == 4 => {
      Ok(pareto4_mean_variance(dargs))
    }
    "ParetoDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "ParetoDistribution expects 2 arguments".into(),
        ));
      }
      let k = dargs[0].clone();
      let a = dargs[1].clone();
      // Mean = Piecewise[{{a*k/(-1+a), a > 1}}, Indeterminate]
      let mean = piecewise(
        vec![(
          div2(times2(a.clone(), k.clone()), plus2(int(-1), a.clone())),
          comparison(a.clone(), ComparisonOp::Greater, int(1)),
        )],
        indeterminate(),
      );
      // Var = Piecewise[{{a*k^2 / ((-2+a)*(-1+a)^2), a > 2}}, Indeterminate]
      let var = piecewise(
        vec![(
          div2(
            times2(a.clone(), pow2(k, int(2))),
            times2(
              plus2(int(-2), a.clone()),
              pow2(plus2(int(-1), a.clone()), int(2)),
            ),
          ),
          comparison(a, ComparisonOp::Greater, int(2)),
        )],
        indeterminate(),
      );
      Ok((mean, var))
    }
    "WeibullDistribution" => {
      if dargs.len() != 2 && dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "WeibullDistribution expects 2 or 3 arguments".into(),
        ));
      }
      let a = dargs[0].clone();
      let b = dargs[1].clone();
      // Mean = b * Gamma[1 + 1/a]; the 3-argument form adds the location m.
      let base_mean =
        times2(b.clone(), gamma(plus2(int(1), div2(int(1), a.clone()))));
      let mean = if dargs.len() == 3 {
        plus2(dargs[2].clone(), base_mean)
      } else {
        base_mean
      };
      // Var = b^2 * (Gamma[1 + 2/a] - Gamma[1 + 1/a]^2)
      let var = times2(
        pow2(b, int(2)),
        minus2(
          gamma(plus2(int(1), div2(int(2), a.clone()))),
          pow2(gamma(plus2(int(1), div2(int(1), a))), int(2)),
        ),
      );
      Ok((mean, var))
    }
    "HalfNormalDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "HalfNormalDistribution expects 1 argument".into(),
        ));
      }
      let theta = dargs[0].clone();
      // Mean = 1/theta
      let mean = div2(int(1), theta.clone());
      // Variance = (Pi - 2) / (2 * theta^2). Built as (-2 + Pi)/(...) so
      // the rendered output matches wolframscript's canonical ordering.
      let var = div2(plus2(int(-2), pi()), times2(int(2), pow2(theta, int(2))));
      Ok((mean, var))
    }
    "InverseGaussianDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "InverseGaussianDistribution expects 2 arguments".into(),
        ));
      }
      let mu = dargs[0].clone();
      let lambda = dargs[1].clone();
      // Mean = mu; Variance = mu^3 / lambda
      let mean = mu.clone();
      let var = div2(pow2(mu, int(3)), lambda);
      Ok((mean, var))
    }
    "LogisticDistribution" => {
      let (mu, beta) = match dargs.len() {
        0 => (int(0), int(1)),
        2 => (dargs[0].clone(), dargs[1].clone()),
        _ => {
          return Err(InterpreterError::EvaluationError(
            "LogisticDistribution expects 0 or 2 arguments".into(),
          ));
        }
      };
      // Mean = mu; Variance = beta^2 * Pi^2 / 3.
      let mean = mu;
      let var = div2(times2(pow2(beta, int(2)), pow2(pi(), int(2))), int(3));
      Ok((mean, var))
    }
    "HypoexponentialDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "HypoexponentialDistribution expects 1 argument".into(),
        ));
      }
      let Expr::List(rates) = &dargs[0] else {
        return Err(InterpreterError::EvaluationError(
          "HypoexponentialDistribution: expected a list of rates".into(),
        ));
      };
      if rates.is_empty() {
        return Err(InterpreterError::EvaluationError(
          "HypoexponentialDistribution: rate list cannot be empty".into(),
        ));
      }
      // Mean = sum_i 1/lambda_i; Variance = sum_i 1/lambda_i^2. The
      // hypoexponential is a sum of independent exponentials, so the
      // mean and variance add term by term.
      let mean_terms: Vec<Expr> =
        rates.iter().map(|r| div2(int(1), r.clone())).collect();
      let var_terms: Vec<Expr> = rates
        .iter()
        .map(|r| div2(int(1), pow2(r.clone(), int(2))))
        .collect();
      let mean = plus(mean_terms);
      let var = plus(var_terms);
      Ok((mean, var))
    }
    "ExtremeValueDistribution" => {
      let (a, b) = match dargs.len() {
        0 => (int(0), int(1)),
        2 => (dargs[0].clone(), dargs[1].clone()),
        _ => {
          return Err(InterpreterError::EvaluationError(
            "ExtremeValueDistribution expects 0 or 2 arguments".into(),
          ));
        }
      };
      // Mean = a + b * EulerGamma
      let mean = plus2(a, times2(b.clone(), const_expr("EulerGamma")));
      // Variance = b^2 * Pi^2 / 6
      let var = div2(times2(pow2(b, int(2)), pow2(pi(), int(2))), int(6));
      Ok((mean, var))
    }
    "StableDistribution" => {
      // Canonical 5-arg form: StableDistribution[type, alpha, beta, mu, sigma].
      // type ∈ {0, 1} selects between the two standard parameterizations.
      if dargs.len() != 5 {
        return Err(InterpreterError::EvaluationError(
          "StableDistribution expects 5 arguments (canonical form)".into(),
        ));
      }
      let type_ = dargs[0].clone();
      let alpha = dargs[1].clone();
      let beta = dargs[2].clone();
      let mu = dargs[3].clone();
      let sigma = dargs[4].clone();
      let indet = indeterminate();
      // Mean exists when 1 < alpha <= 2.
      // Type 0: Mean = mu - beta * sigma * Tan[Pi * alpha / 2]
      // Type 1: Mean = mu
      let mean_branch = match &type_ {
        Expr::Integer(0) => {
          let tan_arg = div2(times2(alpha.clone(), pi()), int(2));
          let tan_term = call1("Tan", tan_arg);
          minus2(mu.clone(), times2(times2(beta, sigma.clone()), tan_term))
        }
        _ => mu.clone(),
      };
      let mean = piecewise(
        vec![(
          mean_branch,
          comparison3(
            int(2),
            ComparisonOp::GreaterEqual,
            alpha.clone(),
            ComparisonOp::Greater,
            int(1),
          ),
        )],
        indet.clone(),
      );
      // Variance is finite only for alpha == 2 (Gaussian limit), where it
      // is 2 * sigma^2. Holds for both type parameterizations.
      let var = piecewise(
        vec![(
          times2(int(2), pow2(sigma, int(2))),
          comparison(alpha, ComparisonOp::Equal, int(2)),
        )],
        indet,
      );
      Ok((mean, var))
    }
    "InverseGammaDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "InverseGammaDistribution expects 2 arguments".into(),
        ));
      }
      let a = dargs[0].clone();
      let b = dargs[1].clone();
      let indet = indeterminate();
      // Mean = Piecewise[{{b/(-1 + a), a > 1}}, Indeterminate]
      let mean_branch = div2(b.clone(), plus2(int(-1), a.clone()));
      let mean = piecewise(
        vec![(
          mean_branch,
          comparison(a.clone(), ComparisonOp::Greater, int(1)),
        )],
        indet.clone(),
      );
      // Variance = Piecewise[{{b^2/((-2 + a)*(-1 + a)^2), a > 2}},
      //                      Indeterminate]
      let denom = times2(
        plus2(int(-2), a.clone()),
        pow2(plus2(int(-1), a.clone()), int(2)),
      );
      let var_branch = div2(pow2(b, int(2)), denom);
      let var = piecewise(
        vec![(var_branch, comparison(a, ComparisonOp::Greater, int(2)))],
        indet,
      );
      Ok((mean, var))
    }
    "GompertzMakehamDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "GompertzMakehamDistribution expects 2 arguments".into(),
        ));
      }
      let lambda = dargs[0].clone();
      let xi = dargs[1].clone();
      // Mean = (E^xi * Gamma[0, xi]) / lambda
      let gamma_0_xi = call("Gamma", vec![int(0), xi.clone()]);
      let mean =
        div2(times2(pow2(e(), xi.clone()), gamma_0_xi), lambda.clone());
      // The variance has no *elementary* closed form, but it does have one
      // in terms of the exponential integral and a ₃F₃ (the same one
      // wolframscript reports):
      //
      //   Var = -E^ξ (-6 γ² - π² + 6 E^ξ Ei(-ξ)²
      //               + 12 ξ ₃F₃({1,1,1}, {2,2,2}, -ξ)
      //               - 12 γ Log[ξ] - 6 Log[ξ]²) / (6 λ²)
      //
      // With concrete numeric parameters (as produced by, e.g., FindRoot
      // fitting a distribution to a target mean/stdev) the second central
      // moment is integrated against the density numerically instead, which
      // keeps repeated calls cheap and hands back a plain machine number.
      let var = match (try_eval_to_f64(&lambda), try_eval_to_f64(&xi)) {
        (Some(l), Some(x0)) if l != 0.0 => {
          let mean_num = try_eval_to_f64(&eval(&mean)?).unwrap_or(0.0);
          Expr::Real(gompertz_makeham_variance_numeric(l, x0, mean_num))
        }
        _ => {
          // `EulerGamma` is not one of the grammar's `Constant` symbols
          // (only `Pi`, `E` and `Degree` are), so it has to be spelled as
          // an `Identifier` or `N[…]` will not fold it to a number.
          let euler_gamma = id_expr("EulerGamma");
          let log_xi = call1("Log", xi.clone());
          let ei = call1("ExpIntegralEi", neg1(xi.clone()));
          let pfq = call(
            "HypergeometricPFQ",
            vec![
              Expr::List(vec![int(1), int(1), int(1)].into()),
              Expr::List(vec![int(2), int(2), int(2)].into()),
              neg1(xi.clone()),
            ],
          );
          let bracket = plus(vec![
            times2(int(-6), pow2(euler_gamma.clone(), int(2))),
            neg1(pow2(pi(), int(2))),
            times2(int(6), times2(pow2(e(), xi.clone()), pow2(ei, int(2)))),
            times2(int(12), times2(xi.clone(), pfq)),
            times2(int(-12), times2(euler_gamma, log_xi.clone())),
            times2(int(-6), pow2(log_xi, int(2))),
          ]);
          eval(&div2(
            neg1(times2(pow2(e(), xi), bracket)),
            times2(int(6), pow2(lambda.clone(), int(2))),
          ))?
        }
      };
      Ok((mean, var))
    }
    "FrechetDistribution" => {
      if dargs.len() != 2 && dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "FrechetDistribution expects 2 or 3 arguments".into(),
        ));
      }
      let a = dargs[0].clone();
      let b = dargs[1].clone();
      let mu = if dargs.len() == 3 {
        Some(dargs[2].clone())
      } else {
        None
      };
      // Mean = Piecewise[{{μ + b * Gamma[1 - 1/a], 1 < a}}, Infinity]
      let gamma_1_minus_inv_a = gamma(minus2(int(1), div2(int(1), a.clone())));
      let b_gamma = times2(b.clone(), gamma_1_minus_inv_a.clone());
      let mean_value = match &mu {
        Some(m) => plus2(m.clone(), b_gamma),
        None => b_gamma,
      };
      let mean = piecewise(
        vec![(
          mean_value,
          comparison(int(1), ComparisonOp::Less, a.clone()),
        )],
        infinity(),
      );
      // Var = Piecewise[{{b^2 * (Gamma[1 - 2/a] - Gamma[1 - 1/a]^2), a > 2}}, Infinity]
      // (Variance is translation-invariant — μ drops out.)
      let gamma_1_minus_2_a = gamma(minus2(int(1), div2(int(2), a.clone())));
      let var = piecewise(
        vec![(
          times2(
            pow2(b, int(2)),
            minus2(gamma_1_minus_2_a, pow2(gamma_1_minus_inv_a, int(2))),
          ),
          comparison(a, ComparisonOp::Greater, int(2)),
        )],
        infinity(),
      );
      Ok((mean, var))
    }
    "GeometricDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "GeometricDistribution expects 1 argument".into(),
        ));
      }
      let p = dargs[0].clone();
      // Mean = -1 + 1/p, Var = (1-p)/p^2. wolframscript returns the mean in
      // the expanded `Apart` form (-1 + p^(-1)), but keeps the variance as the
      // combined fraction.
      let mean = plus2(int(-1), pow2(p.clone(), int(-1)));
      let var = div2(minus2(int(1), p.clone()), pow2(p, int(2)));
      Ok((mean, var))
    }
    // SuzukiDistribution has no closed-form PDF/CDF (wolframscript leaves the
    // symbolic forms unevaluated and only computes the PDF numerically via
    // integration, which is not implemented here). Its Mean and Variance are
    // clean closed forms. The fully-symbolic Variance differs from
    // wolframscript only in Plus term order (value-correct); every numeric
    // parameterization agrees exactly.
    "MeixnerDistribution" => {
      if dargs.len() != 4 {
        return Err(InterpreterError::EvaluationError(
          "MeixnerDistribution expects 4 arguments".into(),
        ));
      }
      let a = dargs[0].clone();
      let b = dargs[1].clone();
      let m = dargs[2].clone();
      let d = dargs[3].clone();
      // Mean = m + a d Tan[b/2]
      let mean = plus2(
        m,
        times2(
          times2(a.clone(), d.clone()),
          call1("Tan", div2(b.clone(), int(2))),
        ),
      );
      // Variance = a^2 d Sec[b/2]^2 / 2
      let var = div2(
        times2(
          times2(pow2(a, int(2)), d),
          pow2(call1("Sec", div2(b, int(2))), int(2)),
        ),
        int(2),
      );
      Ok((mean, var))
    }
    "SuzukiDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "SuzukiDistribution expects 2 arguments".into(),
        ));
      }
      let m = dargs[0].clone();
      let n = dargs[1].clone();
      let n2 = pow2(n.clone(), int(2));
      // Mean = E^(m + n^2/2) Sqrt[Pi/2]
      let mean = times2(
        pow2(e(), plus2(m.clone(), div2(n2.clone(), int(2)))),
        sqrt(div2(pi(), int(2))),
      );
      // Variance = E^(2 m + n^2) (2 E^(n^2) - Pi/2)
      let var = times2(
        pow2(e(), plus2(times2(int(2), m), n2.clone())),
        minus2(times2(int(2), pow2(e(), n2)), div2(pi(), int(2))),
      );
      Ok((mean, var))
    }
    "PoissonConsulDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "PoissonConsulDistribution expects 2 arguments".into(),
        ));
      }
      let m = dargs[0].clone();
      let lam = dargs[1].clone();
      let one_minus_lam = minus2(int(1), lam);
      // Mean = m/(1 - lam), Variance = m/(1 - lam)^3.
      let mean = div2(m.clone(), one_minus_lam.clone());
      let var = div2(m, pow2(one_minus_lam, int(3)));
      Ok((mean, var))
    }
    "LogSeriesDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "LogSeriesDistribution expects 1 argument".into(),
        ));
      }
      let t = dargs[0].clone();
      let log_1mt = call1("Log", minus2(int(1), t.clone()));
      // Mean = -(t/((1 - t) Log[1 - t]))
      let mean = times2(
        int(-1),
        div2(
          t.clone(),
          times2(minus2(int(1), t.clone()), log_1mt.clone()),
        ),
      );
      // Var = -((t (t + Log[1 - t])) / ((-1 + t)^2 Log[1 - t]^2))
      let var = times2(
        int(-1),
        div2(
          times2(t.clone(), plus2(t.clone(), log_1mt.clone())),
          times2(pow2(plus2(int(-1), t), int(2)), pow2(log_1mt, int(2))),
        ),
      );
      Ok((mean, var))
    }
    "NakagamiDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "NakagamiDistribution expects 2 arguments".into(),
        ));
      }
      let m = dargs[0].clone();
      let w = dargs[1].clone();
      let poch = call(
        "Pochhammer",
        vec![m.clone(), call("Rational", vec![int(1), int(2)])],
      );
      // Mean = (Sqrt[w] Pochhammer[m, 1/2])/Sqrt[m]
      let mean = div2(times2(sqrt(w.clone()), poch.clone()), sqrt(m.clone()));
      // Var = w - (w Pochhammer[m, 1/2]^2)/m
      let var = minus2(w.clone(), div2(times2(w, pow2(poch, int(2))), m));
      Ok((mean, var))
    }
    "LogLogisticDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "LogLogisticDistribution expects 2 arguments".into(),
        ));
      }
      let g = dargs[0].clone();
      let s = dargs[1].clone();
      let csc = |arg: Expr| call1("Csc", arg);
      // Mean = Piecewise[{{(Pi s Csc[Pi/g])/g, g > 1}}, Indeterminate]
      let mean_val = div2(
        times2(times2(pi(), s.clone()), csc(div2(pi(), g.clone()))),
        g.clone(),
      );
      let mean = piecewise(
        vec![(
          mean_val,
          comparison(g.clone(), ComparisonOp::Greater, int(1)),
        )],
        indeterminate(),
      );
      // Var = Piecewise[{{(Pi s^2 (-(Pi Csc[Pi/g]^2) + 2 g Csc[(2 Pi)/g]))/g^2,
      //   g > 2}}, Indeterminate]
      let csc1 = csc(div2(pi(), g.clone()));
      let csc2 = csc(div2(times2(int(2), pi()), g.clone()));
      let inner = plus2(
        times2(int(-1), times2(pi(), pow2(csc1, int(2)))),
        times2(times2(int(2), g.clone()), csc2),
      );
      let var_val = div2(
        times2(times2(pi(), pow2(s, int(2))), inner),
        pow2(g.clone(), int(2)),
      );
      let var = piecewise(
        vec![(var_val, comparison(g, ComparisonOp::Greater, int(2)))],
        indeterminate(),
      );
      Ok((mean, var))
    }
    "CauchyDistribution" => {
      // Mean and Variance are both Indeterminate for Cauchy
      let indet = indeterminate();
      Ok((indet.clone(), indet))
    }
    "LaplaceDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "LaplaceDistribution expects 2 arguments".into(),
        ));
      }
      let mu = dargs[0].clone();
      let b = dargs[1].clone();
      // Mean = mu, Var = 2*b^2
      let var = times2(int(2), pow2(b, int(2)));
      Ok((mu, var))
    }
    "RayleighDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "RayleighDistribution expects 1 argument".into(),
        ));
      }
      let s = dargs[0].clone();
      // Mean = Sqrt[Pi/2] * s
      let mean = times2(sqrt(div2(pi(), int(2))), s.clone());
      // Var = (2 - Pi/2) * s^2
      let var = times2(minus2(int(2), div2(pi(), int(2))), pow2(s, int(2)));
      Ok((mean, var))
    }
    "LevyDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "LevyDistribution expects 2 arguments".into(),
        ));
      }
      // Heavy-tailed: both Mean and Variance diverge.
      let infinity = infinity();
      Ok((infinity.clone(), infinity))
    }
    "LindleyDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "LindleyDistribution expects 1 argument".into(),
        ));
      }
      let d = dargs[0].clone();
      // Mean = (2 + d) / (d (1 + d))
      let mean = div2(
        plus2(int(2), d.clone()),
        times2(d.clone(), plus2(int(1), d.clone())),
      );
      // Variance = 2/d^2 - (1 + d)^(-2)
      let var = minus2(
        div2(int(2), pow2(d.clone(), int(2))),
        pow2(plus2(int(1), d), int(-2)),
      );
      Ok((mean, var))
    }
    "BirnbaumSaundersDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "BirnbaumSaundersDistribution expects 2 arguments".into(),
        ));
      }
      let a = dargs[0].clone();
      let l = dargs[1].clone();
      // Mean = (2 + a^2) / (2 l)
      let mean = div2(
        plus2(int(2), pow2(a.clone(), int(2))),
        times2(int(2), l.clone()),
      );
      // Variance = (a^2 (4 + 5 a^2)) / (4 l^2)
      let var = div2(
        times2(
          pow2(a.clone(), int(2)),
          plus2(int(4), times2(int(5), pow2(a.clone(), int(2)))),
        ),
        times2(int(4), pow2(l, int(2))),
      );
      Ok((mean, var))
    }
    "DiscreteUniformDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "DiscreteUniformDistribution expects 1 argument".into(),
        ));
      }
      let (imin, imax) = match &dargs[0] {
        Expr::List(bounds) if bounds.len() == 2 => {
          (bounds[0].clone(), bounds[1].clone())
        }
        _ => {
          return Err(InterpreterError::EvaluationError(
            "DiscreteUniformDistribution expects a list {imin, imax}".into(),
          ));
        }
      };
      // Mean = (imin + imax) / 2
      let mean = div2(plus2(imin.clone(), imax.clone()), int(2));
      // Variance = ((imax - imin + 1)^2 - 1) / 12, i.e. (n^2 - 1)/12 for the
      // n = imax - imin + 1 equally-likely values (wolframscript's form).
      let n = plus2(int(1), minus2(imax, imin));
      let var = div2(minus2(pow2(n, int(2)), int(1)), int(12));
      Ok((mean, var))
    }
    "NegativeBinomialDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "NegativeBinomialDistribution expects 2 arguments".into(),
        ));
      }
      let n = dargs[0].clone();
      let p = dargs[1].clone();
      // Mean = n*(1-p)/p, Var = n*(1-p)/p^2
      // Express variance as Times[n, (1-p), p^(-2)] so Sqrt can extract p^(-1)
      let one_minus_p = minus2(int(1), p.clone());
      let mean = div2(times2(n.clone(), one_minus_p.clone()), p.clone());
      let var = times(vec![n, one_minus_p, pow2(p, int(-2))]);
      Ok((mean, var))
    }
    "PascalDistribution" => {
      if dargs.len() != 2 {
        return Err(InterpreterError::EvaluationError(
          "PascalDistribution expects 2 arguments".into(),
        ));
      }
      let n = dargs[0].clone();
      let p = dargs[1].clone();
      // Mean = n/p, Var = n*(1-p)/p^2
      let mean = div2(n.clone(), p.clone());
      let one_minus_p = minus2(int(1), p.clone());
      let var = times(vec![n, one_minus_p, pow2(p, int(-2))]);
      Ok((mean, var))
    }
    "DagumDistribution" => {
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "DagumDistribution expects 3 arguments".into(),
        ));
      }
      let p = dargs[0].clone();
      let a = dargs[1].clone();
      let b = dargs[2].clone();
      // Mean = b * Gamma[(-1 + a)/a] * Gamma[1/a + p] / Gamma[p]
      let mean = times2(
        times2(b.clone(), gamma(div2(minus2(a.clone(), int(1)), a.clone()))),
        div2(
          gamma(plus2(div2(int(1), a.clone()), p.clone())),
          gamma(p.clone()),
        ),
      );
      // Var = -Mean^2 + b^2 * Gamma[(-2+a)/a] * Gamma[2/a + p] / Gamma[p]
      let second_moment = times2(
        times2(
          pow2(b, int(2)),
          gamma(div2(minus2(a.clone(), int(2)), a.clone())),
        ),
        div2(gamma(plus2(div2(int(2), a), p.clone())), gamma(p)),
      );
      let var = minus2(second_moment, pow2(mean.clone(), int(2)));
      Ok((mean, var))
    }
    "SinghMaddalaDistribution" => singh_maddala_mean_variance(dargs),
    "NoncentralFRatioDistribution" => {
      if dargs.len() != 3 {
        return Err(InterpreterError::EvaluationError(
          "NoncentralFRatioDistribution expects 3 arguments".into(),
        ));
      }
      let n = dargs[0].clone();
      let m = dargs[1].clone();
      let l = dargs[2].clone();

      // Mean = Piecewise[{{m*(l+n)/((m-2)*n), m > 2}}, Indeterminate]
      let mean_expr = div2(
        times2(m.clone(), plus2(l.clone(), n.clone())),
        times2(plus2(int(-2), m.clone()), n.clone()),
      );
      let mean = piecewise(
        vec![(
          mean_expr,
          comparison(m.clone(), ComparisonOp::Greater, int(2)),
        )],
        indeterminate(),
      );

      // Variance = Piecewise[{{2*m^2*((l+n)^2 + (m-2)*(2*l+n)) / ((m-4)*(m-2)^2*n^2), m > 4}}, Indeterminate]
      let l_plus_n = plus2(l.clone(), n.clone());
      let var_num = times2(
        times2(int(2), pow2(m.clone(), int(2))),
        plus2(
          pow2(l_plus_n, int(2)),
          times2(
            plus2(int(-2), m.clone()),
            plus2(times2(int(2), l), n.clone()),
          ),
        ),
      );
      let var_den = times2(
        times2(
          plus2(int(-4), m.clone()),
          pow2(plus2(int(-2), m.clone()), int(2)),
        ),
        pow2(n, int(2)),
      );
      let var_expr = div2(var_num, var_den);
      let var = piecewise(
        vec![(var_expr, comparison(m, ComparisonOp::Greater, int(4)))],
        indeterminate(),
      );

      Ok((mean, var))
    }
    "HyperbolicDistribution" => {
      if dargs.len() != 4 {
        return Err(InterpreterError::EvaluationError(
          "HyperbolicDistribution expects 4 arguments".into(),
        ));
      }
      let a = dargs[0].clone();
      let b = dargs[1].clone();
      let d = dargs[2].clone();
      let m = dargs[3].clone();

      let besselk = |n: Expr, z: Expr| call("BesselK", vec![n, z]);

      let a2_minus_b2 =
        minus2(pow2(a.clone(), int(2)), pow2(b.clone(), int(2)));
      let sqrt_a2_minus_b2 = sqrt(a2_minus_b2.clone());
      let k_arg = times2(sqrt_a2_minus_b2.clone(), d.clone());
      let bk1 = besselk(int(1), k_arg.clone());
      let bk2 = besselk(int(2), k_arg.clone());
      let bk3 = besselk(int(3), k_arg);

      // Mean = m + b*d*BesselK[2, Sqrt[a^2-b^2]*d] / (Sqrt[a^2-b^2]*BesselK[1, Sqrt[a^2-b^2]*d])
      let mean = plus2(
        m,
        div2(
          times2(times2(b.clone(), d.clone()), bk2.clone()),
          times2(sqrt_a2_minus_b2, bk1.clone()),
        ),
      );

      // Variance = d*BesselK[2,z]/(sqrt_ab*BesselK[1,z])
      //          - b^2*d^2*BesselK[2,z]^2/((a^2-b^2)*BesselK[1,z]^2)
      //          + b^2*d^2*BesselK[3,z]/((a^2-b^2)*BesselK[1,z])
      let sqrt_ab = sqrt(a2_minus_b2.clone());
      let b2d2 = times2(pow2(b, int(2)), pow2(d.clone(), int(2)));
      let term1 = div2(times2(d, bk2.clone()), times2(sqrt_ab, bk1.clone()));
      let term2 = div2(
        times2(b2d2.clone(), pow2(bk2, int(2))),
        times2(a2_minus_b2.clone(), pow2(bk1.clone(), int(2))),
      );
      let term3 = div2(times2(b2d2, bk3), times2(a2_minus_b2, bk1));
      let var = plus2(minus2(term1, term2), term3);
      Ok((mean, var))
    }
    "JohnsonDistribution" => {
      if dargs.len() != 5 {
        return Err(InterpreterError::EvaluationError(
          "JohnsonDistribution expects 5 arguments".into(),
        ));
      }
      let type_str = match &dargs[0] {
        Expr::String(s) => s.clone(),
        _ => {
          return Err(InterpreterError::EvaluationError(
            "JohnsonDistribution: first argument must be a string type".into(),
          ));
        }
      };
      let gamma = dargs[1].clone();
      let delta = dargs[2].clone();
      let mu = dargs[3].clone();
      let sigma = dargs[4].clone();
      match type_str.as_str() {
        "SN" => {
          // Mean = (delta*mu - gamma*sigma)/delta
          let mean = div2(
            minus2(
              times2(delta.clone(), mu),
              times2(gamma.clone(), sigma.clone()),
            ),
            delta.clone(),
          );
          // Var = sigma^2/delta^2
          let var = div2(pow2(sigma, int(2)), pow2(delta, int(2)));
          Ok((mean, var))
        }
        "SL" => {
          // Mean = mu + E^((1 - 2*delta*gamma)/(2*delta^2)) * sigma
          let exp_arg = div2(
            minus2(
              int(1),
              times2(int(2), times2(delta.clone(), gamma.clone())),
            ),
            times2(int(2), pow2(delta.clone(), int(2))),
          );
          let mean = plus2(mu, times2(pow2(e(), exp_arg), sigma.clone()));
          // Var = E^((1 - 2*delta*gamma)/delta^2) * (-1 + E^(1/delta^2)) * sigma^2
          let exp_arg2 = div2(
            minus2(int(1), times2(int(2), times2(delta.clone(), gamma))),
            pow2(delta.clone(), int(2)),
          );
          let inv_delta_sq = div2(int(1), pow2(delta.clone(), int(2)));
          let var = times2(
            times2(
              pow2(e(), exp_arg2),
              minus2(pow2(e(), inv_delta_sq), int(1)),
            ),
            pow2(sigma, int(2)),
          );
          Ok((mean, var))
        }
        "SU" => {
          // Mean = mu - sigma * E^(1/(2*delta^2)) * Sinh[gamma/delta]
          // (Wolfram expands Sinh differently, so this is added to skip list)
          let delta_sq = pow2(delta.clone(), int(2));
          let exp_half =
            pow2(e(), div2(int(1), times2(int(2), delta_sq.clone())));
          let sinh_gd = call1("Sinh", div2(gamma.clone(), delta.clone()));
          let mean =
            minus2(mu, times2(sigma.clone(), times2(exp_half, sinh_gd)));
          // Var = (sigma^2/2) * (Exp[1/delta^2] - 1) * (Exp[1/delta^2]*Cosh[2*gamma/delta] + 1)
          let exp_full = pow2(e(), div2(int(1), delta_sq));
          let cosh_2gd = call1("Cosh", div2(times2(int(2), gamma), delta));
          let var = times2(
            div2(pow2(sigma, int(2)), int(2)),
            times2(
              minus2(exp_full.clone(), int(1)),
              plus2(times2(exp_full, cosh_2gd), int(1)),
            ),
          );
          Ok((mean, var))
        }
        "SB" => {
          // Mean for SB doesn't have a simple closed form
          Err(InterpreterError::EvaluationError(
            "JohnsonDistribution SB: no closed-form mean/variance".into(),
          ))
        }
        _ => Err(InterpreterError::EvaluationError(format!(
          "JohnsonDistribution: unknown type {type_str}"
        ))),
      }
    }
    "ArcSinDistribution" => {
      if dargs.len() != 1 {
        return Err(InterpreterError::EvaluationError(
          "ArcSinDistribution expects 1 argument (a list {a, b})".into(),
        ));
      }
      let (a, b) = match &dargs[0] {
        Expr::List(bounds) if bounds.len() == 2 => {
          (bounds[0].clone(), bounds[1].clone())
        }
        _ => {
          return Err(InterpreterError::EvaluationError(
            "ArcSinDistribution expects a list {a, b}".into(),
          ));
        }
      };
      // Mean = (a + b) / 2
      let mean = div2(plus2(a.clone(), b.clone()), int(2));
      // Variance = (b - a)^2 / 8
      let var = div2(pow2(minus2(b, a), int(2)), int(8));
      Ok((mean, var))
    }
    _ => Err(InterpreterError::EvaluationError(format!(
      "Expectation: unsupported distribution {dist_name}"
    ))),
  }
}

/// Check if expression is var^n
fn is_power_of_var(expr: &Expr, var: &str, n: i128) -> bool {
  match expr {
    Expr::BinaryOp { op, left, right } if *op == BinaryOperator::Power => {
      matches!(left.as_ref(), Expr::Identifier(v) if v == var)
        && matches!(right.as_ref(), Expr::Integer(k) if *k == n)
    }
    _ => false,
  }
}

/// Try to extract a linear expression a*x + b from expr.
/// Returns Some((a, b)) if expr is linear in var.
pub(super) fn extract_linear(expr: &Expr, var: &str) -> Option<(Expr, Expr)> {
  match expr {
    // Pure variable: x → (1, 0)
    Expr::Identifier(n) if n == var => Some((int(1), int(0))),
    // a * x
    Expr::BinaryOp { op, left, right } if *op == BinaryOperator::Times => {
      if matches!(right.as_ref(), Expr::Identifier(n) if n == var)
        && !contains_var(left, var)
      {
        Some((left.as_ref().clone(), int(0)))
      } else if matches!(left.as_ref(), Expr::Identifier(n) if n == var)
        && !contains_var(right, var)
      {
        Some((right.as_ref().clone(), int(0)))
      } else {
        None
      }
    }
    // a + b (try linear decomposition)
    Expr::BinaryOp { op, left, right } if *op == BinaryOperator::Plus => {
      // If left is linear in var and right is constant (or vice versa)
      if !contains_var(right, var)
        && let Some((a, b)) = extract_linear(left, var)
      {
        let new_b = plus2(b, right.as_ref().clone());
        return Some((a, new_b));
      }
      if !contains_var(left, var)
        && let Some((a, b)) = extract_linear(right, var)
      {
        let new_b = plus2(left.as_ref().clone(), b);
        return Some((a, new_b));
      }
      None
    }
    Expr::BinaryOp { op, left, right } if *op == BinaryOperator::Minus => {
      if !contains_var(right, var)
        && let Some((a, b)) = extract_linear(left, var)
      {
        let new_b = minus2(b, right.as_ref().clone());
        return Some((a, new_b));
      }
      None
    }
    // FunctionCall Times[...] form
    Expr::FunctionCall { name, args } if name == "Times" => {
      // Find which arg is the variable and which are constants
      let mut var_idx = None;
      for (i, arg) in args.iter().enumerate() {
        if contains_var(arg, var) {
          if var_idx.is_some() {
            return None; // multiple args contain var
          }
          var_idx = Some(i);
        }
      }
      if let Some(vi) = var_idx {
        if !matches!(&args[vi], Expr::Identifier(n) if n == var) {
          return None;
        }
        let mut coeff_parts: Vec<Expr> = Vec::new();
        for (i, arg) in args.iter().enumerate() {
          if i != vi {
            coeff_parts.push(arg.clone());
          }
        }
        let coeff = if coeff_parts.len() == 1 {
          coeff_parts.pop().unwrap()
        } else {
          times(coeff_parts)
        };
        Some((coeff, int(0)))
      } else {
        None
      }
    }
    // FunctionCall Plus[...] form
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut total_a = int(0);
      let mut total_b = int(0);
      for arg in args {
        if contains_var(arg, var) {
          if let Some((a, b)) = extract_linear(arg, var) {
            total_a = plus2(total_a, a);
            total_b = plus2(total_b, b);
          } else {
            return None;
          }
        } else {
          total_b = plus2(total_b, arg.clone());
        }
      }
      Some((total_a, total_b))
    }
    // Constant (no var)
    _ if !contains_var(expr, var) => None, // Not linear, it's constant - caller handles
    _ => None,
  }
}

fn contains_var(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Identifier(n) => n == var,
    Expr::Integer(_) | Expr::Real(_) | Expr::String(_) => false,
    Expr::BinaryOp { left, right, .. } => {
      contains_var(left, var) || contains_var(right, var)
    }
    Expr::UnaryOp { operand, .. } => contains_var(operand, var),
    Expr::FunctionCall { name, args } => {
      if name == "Rational" && args.len() == 2 {
        return false; // Rational[n, d] is a constant
      }
      args.iter().any(|a| contains_var(a, var))
    }
    Expr::List(items) => items.iter().any(|a| contains_var(a, var)),
    _ => true, // conservative
  }
}

/// One side of a `TruncatedDistribution[{a, b}, base]` domain, as a finite
/// `f64` usable as an integration bound. When `bound` is already a finite
/// number, that value is used directly. Otherwise (an infinite bound, e.g.
/// `{x0, Infinity}`) the base distribution's CDF is searched outward from
/// `seed` — expanding the step on each probe — until it has captured all
/// but `eps` of the tail on that side (`positive` selects which tail).
/// Returns `None` if `base`'s CDF can't be evaluated numerically.
fn truncated_side_bound(
  bound: &Expr,
  base: &Expr,
  seed: f64,
  positive: bool,
  eps: f64,
) -> Option<f64> {
  if let Some(v) = try_eval_to_f64(bound)
    && v.is_finite()
  {
    return Some(v);
  }
  let cdf_at = |x: f64| -> Option<f64> {
    try_eval_to_f64(&cdf_ast(&[base.clone(), Expr::Real(x)]).ok()?)
  };
  let mut x = seed;
  let mut step = 1.0_f64;
  for _ in 0..200 {
    x = if positive { x + step } else { x - step };
    let c = cdf_at(x)?;
    let reached = if positive { c > 1.0 - eps } else { c < eps };
    step *= 1.5;
    if reached {
      break;
    }
  }
  Some(x)
}

/// Numerical expectation via Monte Carlo or numerical integration.
fn expectation_numerical(
  expr: &Expr,
  var: &str,
  dist_name: &str,
  dargs: &[Expr],
) -> Expr {
  use crate::functions::plot::substitute_var;

  // Get integration range and PDF for quadrature
  let n_points = 1000;

  let unevaluated_result = || {
    call(
      "Expectation",
      vec![
        expr.clone(),
        call(
          "Distributed",
          vec![id_expr(var), unevaluated(dist_name, dargs)],
        ),
      ],
    )
  };
  // A distribution called with the wrong number of parameters
  // (`ExponentialDistribution[]`) is no distribution; its constructor
  // already said so.
  if let Some((min, max)) =
    crate::evaluator::dispatch::arg_count::get_arg_count_range(dist_name)
    && !(min..=max).contains(&dargs.len())
  {
    return unevaluated_result();
  }

  // Determine integration bounds based on distribution
  let (lo, hi): (f64, f64) = match dist_name {
    "TruncatedDistribution" if dargs.len() == 2 => {
      let Expr::List(bounds) = &dargs[0] else {
        return unevaluated_result();
      };
      if bounds.len() != 2 {
        return unevaluated_result();
      }
      let base = &dargs[1];
      let a_finite = try_eval_to_f64(&bounds[0]).filter(|v| v.is_finite());
      let b_finite = try_eval_to_f64(&bounds[1]).filter(|v| v.is_finite());
      let seed_lo = a_finite.unwrap_or_else(|| b_finite.unwrap_or(0.0) - 1.0);
      let seed_hi = b_finite.unwrap_or_else(|| a_finite.unwrap_or(0.0) + 1.0);
      let lo = truncated_side_bound(&bounds[0], base, seed_hi, false, 1e-12);
      let hi = truncated_side_bound(&bounds[1], base, seed_lo, true, 1e-12);
      match (lo, hi) {
        (Some(lo), Some(hi)) if hi > lo => (lo, hi),
        _ => return unevaluated_result(),
      }
    }
    "UniformDistribution" => {
      let (a, b) = match dargs.len() {
        0 => (0.0, 1.0),
        1 => {
          if let Expr::List(bounds) = &dargs[0] {
            if bounds.len() == 2 {
              let a = try_eval_to_f64(&bounds[0]).unwrap_or(0.0);
              let b = try_eval_to_f64(&bounds[1]).unwrap_or(1.0);
              (a, b)
            } else {
              (0.0, 1.0)
            }
          } else {
            (0.0, 1.0)
          }
        }
        _ => (0.0, 1.0),
      };
      (a, b)
    }
    "ExponentialDistribution" => {
      // Integrate from 0 to ~10/lambda
      let lambda = try_eval_to_f64(&dargs[0]).unwrap_or(1.0);
      (0.0, 10.0 / lambda)
    }
    "NormalDistribution" => {
      let (mu, sigma) = match dargs.len() {
        0 => (0.0, 1.0),
        2 => {
          let m = try_eval_to_f64(&dargs[0]).unwrap_or(0.0);
          let s = try_eval_to_f64(&dargs[1]).unwrap_or(1.0);
          (m, s)
        }
        _ => (0.0, 1.0),
      };
      (mu - 6.0 * sigma, mu + 6.0 * sigma)
    }
    // Return unevaluated for unsupported distributions
    _ => return unevaluated_result(),
  };

  // Numerical integration: E[f(x)] = integral f(x) * pdf(x) dx
  let dx = (hi - lo) / n_points as f64;
  let mut sum = 0.0;
  let dist_expr = unevaluated(dist_name, dargs);

  for i in 0..=n_points {
    let x = lo + i as f64 * dx;
    let x_expr = Expr::Real(x);

    // Evaluate f(x)
    let fx_sub = substitute_var(expr, var, &x_expr);
    // An integrand with no numeric value at a point (`f[x]`, `x > 1`)
    // has no expectation to compute.
    let Some(fx_val) = evaluate_expr_to_expr(&fx_sub)
      .ok()
      .and_then(|e| try_eval_to_f64(&e))
    else {
      return unevaluated_result();
    };

    // Evaluate pdf(x)
    let pdf_val = pdf_ast(&[dist_expr.clone(), x_expr])
      .ok()
      .and_then(|e| try_eval_to_f64(&e))
      .unwrap_or(0.0);

    let weight = if i == 0 || i == n_points { 0.5 } else { 1.0 };
    sum += weight * fx_val * pdf_val;
  }
  sum *= dx;

  // Round to reasonable precision
  let result = (sum * 1e10).round() / 1e10;
  if (result - result.round()).abs() < 1e-8 {
    Expr::Integer(result.round() as i128)
  } else {
    Expr::Real(result)
  }
}

/// PDF[BetaDistribution[a, b], x] = Piecewise[{{x^(a-1) * (1-x)^(b-1) / Beta[a,b], 0 < x < 1}}, 0]
fn pdf_beta(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "BetaDistribution expects 2 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();

  // x^(a-1)
  let x_part = pow2(x.clone(), minus2(a.clone(), int(1)));
  // (1-x)^(b-1)
  let one_minus_x_part =
    pow2(minus2(int(1), x.clone()), minus2(b.clone(), int(1)));
  // Beta[a, b]
  let beta_fn = call("Beta", vec![a, b]);
  let value = eval(&div2(times2(x_part, one_minus_x_part), beta_fn))?;
  let cond =
    comparison3(int(0), ComparisonOp::Less, x, ComparisonOp::Less, int(1));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// Extract ({a, b}, m, g) from PERTDistribution[{a, b}, m] (g defaults to
/// 4) or PERTDistribution[{a, b}, m, g]. Returns None for malformed specs.
fn pert_params(dargs: &[Expr]) -> Option<(Expr, Expr, Expr, Expr)> {
  if dargs.len() != 2 && dargs.len() != 3 {
    return None;
  }
  let Expr::List(minmax) = &dargs[0] else {
    return None;
  };
  if minmax.len() != 2 {
    return None;
  }
  let g = if dargs.len() == 3 {
    dargs[2].clone()
  } else {
    int(4)
  };
  Some((minmax[0].clone(), minmax[1].clone(), dargs[1].clone(), g))
}

/// PDF[PERTDistribution[{a, b}, m], x] — a Beta distribution rescaled to
/// (a, b) with shape exponents g (m - a)/(b - a) and g (b - m)/(b - a);
/// the default (PERT) shape parameter is g = 4. Machine-real arguments
/// numericize the result like wolframscript.
fn pdf_pert(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let Some((a, b, m, g)) = pert_params(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "PERTDistribution expects {min, max} and a mode".into(),
    ));
  };
  let real_arg = matches!(x, Expr::Real(_) | Expr::BigFloat(..));
  let width = minus2(b.clone(), a.clone());
  let e_low = div2(
    times2(g.clone(), minus2(m.clone(), a.clone())),
    width.clone(),
  );
  let e_high = div2(
    times2(g.clone(), minus2(b.clone(), m.clone())),
    width.clone(),
  );
  let beta_call = call(
    "Beta",
    vec![plus2(int(1), e_low.clone()), plus2(int(1), e_high.clone())],
  );
  let powers = times2(
    pow2(minus2(b.clone(), x.clone()), e_high),
    pow2(minus2(x.clone(), a.clone()), e_low),
  );
  // The 2-argument (g = 4) form divides by (b-a)^5; the modified form
  // keeps (b-a)^(-1-g) as a leading factor — matching wolframscript's
  // displayed shapes.
  let value = if dargs.len() == 2 {
    div2(powers, times2(pow2(width, int(5)), beta_call))
  } else {
    div2(
      times2(pow2(width, minus2(int(-1), g.clone()).clone()), powers),
      beta_call,
    )
  };
  let cond = comparison3(a, ComparisonOp::Less, x, ComparisonOp::Less, b);
  let result = eval(&piecewise(vec![(value, cond)], int(0)))?;
  if real_arg {
    return eval(&call1("N", result));
  }
  Ok(result)
}

/// CDF[PERTDistribution[{a, b}, m], x] =
///   Piecewise[{{BetaRegularized[(x-a)/(b-a), 1 + g(m-a)/(b-a),
///   1 + g(b-m)/(b-a)], a < x < b}, {1, x >= b}}, 0].
fn cdf_pert(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let Some((a, b, m, g)) = pert_params(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "PERTDistribution expects {min, max} and a mode".into(),
    ));
  };
  let real_arg = matches!(x, Expr::Real(_) | Expr::BigFloat(..));
  let width = minus2(b.clone(), a.clone());
  let e_low = div2(
    times2(g.clone(), minus2(m.clone(), a.clone())),
    width.clone(),
  );
  let e_high = div2(times2(g, minus2(b.clone(), m)), width.clone());
  let reg = call(
    "BetaRegularized",
    vec![
      div2(minus2(x.clone(), a.clone()), width),
      plus2(int(1), e_low),
      plus2(int(1), e_high),
    ],
  );
  let cond1 = comparison3(
    a,
    ComparisonOp::Less,
    x.clone(),
    ComparisonOp::Less,
    b.clone(),
  );
  let cond2 = comparison(x, ComparisonOp::GreaterEqual, b);
  let result = eval(&piecewise(vec![(reg, cond1), (int(1), cond2)], int(0)))?;
  if real_arg {
    return eval(&call1("N", result));
  }
  Ok(result)
}

/// PDF[PowerDistribution[k, a], x] =
///   Piecewise[{{a k^a x^(a-1), 0 < x <= 1/k}}, 0].
fn pdf_power(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "PowerDistribution expects 2 arguments".into(),
    ));
  }
  let (k, a) = (dargs[0].clone(), dargs[1].clone());
  // wolframscript's compiled numeric PDF evaluates a*k^a*x^(a-1) as
  // exp(log a + a log k + (a-1) log x), which rounds differently from the
  // top-level Power chains for machine reals — mirror it exactly.
  if let Expr::Real(xf) = x
    && let (Some(kf), Some(af)) = (try_eval_to_f64(&k), try_eval_to_f64(&a))
    && kf > 0.0
    && af > 0.0
  {
    let v = if xf > 0.0 && xf <= 1.0 / kf {
      (af.ln() + af * kf.ln() + (af - 1.0) * xf.ln()).exp()
    } else {
      0.0
    };
    return Ok(Expr::Real(v));
  }
  let value = times2(
    times2(a.clone(), pow2(k.clone(), a.clone())),
    pow2(x.clone(), minus2(a, int(1))),
  );
  let real_arg = matches!(x, Expr::Real(_) | Expr::BigFloat(..));
  let cond = comparison3(
    int(0),
    ComparisonOp::Less,
    x,
    ComparisonOp::LessEqual,
    pow2(k, int(-1)),
  );
  let result = eval(&piecewise(vec![(value, cond)], int(0)))?;
  // wolframscript numericizes the whole result for machine-real arguments
  // (0. and 1. outside the support), unlike most other distributions.
  if real_arg {
    return eval(&call1("N", result));
  }
  Ok(result)
}

/// CDF[PowerDistribution[k, a], x] =
///   Piecewise[{{(k x)^a, 0 < x <= 1/k}, {1, x > 1/k}}, 0].
fn cdf_power(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "PowerDistribution expects 2 arguments".into(),
    ));
  }
  let (k, a) = (dargs[0].clone(), dargs[1].clone());
  // As in pdf_power: wolframscript's compiled numeric CDF computes (k*x)^a
  // with libm pow, not the top-level Power multiplication chains.
  if let Expr::Real(xf) = x
    && let (Some(kf), Some(af)) = (try_eval_to_f64(&k), try_eval_to_f64(&a))
    && kf > 0.0
  {
    let v = if xf <= 0.0 {
      0.0
    } else if xf <= 1.0 / kf {
      (kf * xf).powf(af)
    } else {
      1.0
    };
    return Ok(Expr::Real(v));
  }
  let value = pow2(times2(k.clone(), x.clone()), a.clone());
  let cond1 = comparison3(
    int(0),
    ComparisonOp::Less,
    x.clone(),
    ComparisonOp::LessEqual,
    pow2(k.clone(), int(-1)),
  );
  let real_arg = matches!(x, Expr::Real(_) | Expr::BigFloat(..));
  let cond2 = comparison(x, ComparisonOp::Greater, pow2(k, int(-1)));
  let result = eval(&piecewise(vec![(value, cond1), (int(1), cond2)], int(0)))?;
  if real_arg {
    return eval(&call1("N", result));
  }
  Ok(result)
}

/// PDF[KumaraswamyDistribution[a, b], x] =
///   Piecewise[{{a b x^(a-1) (1 - x^a)^(b-1), 0 < x < 1}}, 0].
fn pdf_kumaraswamy(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "KumaraswamyDistribution expects 2 arguments".into(),
    ));
  }
  let (a, b) = (dargs[0].clone(), dargs[1].clone());
  let x_pow = pow2(x.clone(), minus2(a.clone(), int(1)));
  let one_minus = pow2(
    minus2(int(1), pow2(x.clone(), a.clone())),
    minus2(b.clone(), int(1)),
  );
  let value = times2(times2(a, b), times2(x_pow, one_minus));
  let cond =
    comparison3(int(0), ComparisonOp::Less, x, ComparisonOp::Less, int(1));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[KumaraswamyDistribution[a, b], x] =
///   Piecewise[{{1 - (1 - x^a)^b, 0 < x < 1}, {1, x >= 1}}, 0].
fn cdf_kumaraswamy(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "KumaraswamyDistribution expects 2 arguments".into(),
    ));
  }
  let (a, b) = (dargs[0].clone(), dargs[1].clone());
  let value = minus2(int(1), pow2(minus2(int(1), pow2(x.clone(), a)), b));
  let cond1 = comparison3(
    int(0),
    ComparisonOp::Less,
    x.clone(),
    ComparisonOp::Less,
    int(1),
  );
  let cond2 = comparison(x, ComparisonOp::GreaterEqual, int(1));
  eval(&piecewise(vec![(value, cond1), (int(1), cond2)], int(0)))
}

/// PDF[LogGammaDistribution[a, b, m], x] =
///   Piecewise[{{Log[1-m+x]^(a-1) / (b^a (1-m+x)^((1+b)/b) Gamma[a]), x >= m}}, 0].
fn pdf_loggamma(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "LogGammaDistribution expects 3 arguments".into(),
    ));
  }
  let (a, b, m) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  // 1 - m + x
  let shifted = plus2(plus2(int(1), times2(int(-1), m.clone())), x.clone());
  let num = pow2(call1("Log", shifted.clone()), minus2(a.clone(), int(1)));
  let den = times2(
    pow2(b.clone(), a.clone()),
    times2(pow2(shifted, div2(plus2(int(1), b.clone()), b)), gamma(a)),
  );
  let value = div2(num, den);
  let cond = comparison(x, ComparisonOp::GreaterEqual, m);
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[LogGammaDistribution[a, b, m], x] =
///   Piecewise[{{GammaRegularized[a, 0, Log[1-m+x]/b], x >= m}}, 0].
fn cdf_loggamma(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "LogGammaDistribution expects 3 arguments".into(),
    ));
  }
  let (a, b, m) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let shifted = plus2(plus2(int(1), times2(int(-1), m.clone())), x.clone());
  let reg = call(
    "GammaRegularized",
    vec![a, int(0), div2(call1("Log", shifted), b)],
  );
  let cond = comparison(x, ComparisonOp::GreaterEqual, m);
  eval(&piecewise(vec![(reg, cond)], int(0)))
}

/// CDF[ExpGammaDistribution[k, t, m], x] = GammaRegularized[k, 0, E^((x-m)/t)].
fn cdf_expgamma(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "ExpGammaDistribution expects 3 arguments".into(),
    ));
  }
  let (k, t, m) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let arg = pow2(e(), div2(minus2(x, m), t));
  eval(&call("GammaRegularized", vec![k, int(0), arg]))
}

/// CDF[BetaDistribution[a, b], x] = Piecewise[{{BetaRegularized[x, a, b], 0 < x < 1}, {1, x >= 1}}, 0]
fn cdf_beta(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "BetaDistribution expects 2 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();

  let value = call("BetaRegularized", vec![x.clone(), a, b]);
  let cond1 = comparison3(
    int(0),
    ComparisonOp::Less,
    x.clone(),
    ComparisonOp::Less,
    int(1),
  );
  let cond2 = comparison(x, ComparisonOp::GreaterEqual, int(1));
  eval(&piecewise(vec![(value, cond1), (int(1), cond2)], int(0)))
}

/// CDF[StudentTDistribution[nu], x] = Piecewise[
///   {{BetaRegularized[nu/(nu + x^2), nu/2, 1/2]/2, x <= 0}},
///   (1 + BetaRegularized[x^2/(nu + x^2), 1/2, nu/2])/2]
fn cdf_student_t(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  // Standard: numerator nu, x^2, threshold 0. Location-scale (3-arg, [m,s,nu]):
  // numerator s^2 nu, (x-m)^2, threshold m.
  let (nu, num_lead, x_sq, threshold) = match dargs.len() {
    1 => {
      let nu = dargs[0].clone();
      (nu.clone(), nu, pow2(x.clone(), int(2)), int(0))
    }
    3 => {
      let (m, s, nu) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
      let s2nu = times2(pow2(s, int(2)), nu.clone());
      (nu, s2nu, pow2(minus2(x.clone(), m.clone()), int(2)), m)
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "StudentTDistribution expects 1 or 3 arguments".into(),
      ));
    }
  };
  let half = div2(int(1), int(2));
  let nu_over_2 = div2(nu, int(2));
  let denom = plus2(num_lead.clone(), x_sq.clone());
  // Left branch: BetaRegularized[num_lead/denom, nu/2, 1/2] / 2
  let left_arg = div2(num_lead, denom.clone());
  let left_beta = call(
    "BetaRegularized",
    vec![left_arg, nu_over_2.clone(), half.clone()],
  );
  let left_value = div2(left_beta, int(2));
  // Right branch: (1 + BetaRegularized[x_sq/denom, 1/2, nu/2]) / 2
  let right_arg = div2(x_sq, denom);
  let right_beta = call("BetaRegularized", vec![right_arg, half, nu_over_2]);
  let right_value = div2(plus2(int(1), right_beta), int(2));
  let cond = comparison(x, ComparisonOp::LessEqual, threshold);
  eval(&piecewise(vec![(left_value, cond)], right_value))
}

/// PDF[StudentTDistribution[nu], x] = (1 + x^2/nu)^(-(1+nu)/2) / (Sqrt[nu] * Beta[nu/2, 1/2])
fn pdf_student_t(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  pdf_student_t_impl(dargs, x)
}

/// PDF[StudentTDistribution[nu], x] = (nu/(nu+x^2))^((1+nu)/2) / (Sqrt[nu] Beta[nu/2, 1/2]);
/// PDF[StudentTDistribution[m, s, nu], x] uses (x-m)^2/s^2 and an extra factor s.
fn pdf_student_t_impl(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let (loc_scale, nu) = match dargs.len() {
    1 => (None, dargs[0].clone()),
    3 => (Some((dargs[0].clone(), dargs[1].clone())), dargs[2].clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "StudentTDistribution expects 1 or 3 arguments".into(),
      ));
    }
  };
  // x_term = x^2 (standard) or (x-m)^2/s^2 (location-scale).
  let x_term = match &loc_scale {
    Some((m, s)) => {
      div2(pow2(minus2(x, m.clone()), int(2)), pow2(s.clone(), int(2)))
    }
    None => pow2(x, int(2)),
  };
  // (nu/(nu + x_term))^((1+nu)/2)
  let inner = div2(nu.clone(), plus2(nu.clone(), x_term));
  let exponent = div2(plus2(int(1), nu.clone()), int(2));
  let numerator = pow2(inner, exponent);
  let beta = call("Beta", vec![div2(nu.clone(), int(2)), div2(int(1), int(2))]);
  // Denominator: [s *] Sqrt[nu] * Beta[nu/2, 1/2].
  let denominator = match &loc_scale {
    Some((_, s)) => times2(s.clone(), times2(sqrt(nu.clone()), beta)),
    None => times2(sqrt(nu), beta),
  };
  eval(&div2(numerator, denominator))
}

/// PDF[LogNormalDistribution[mu, sigma], x] = Piecewise[{{1/(E^((Log[x]-mu)^2/(2*sigma^2))*Sqrt[2*Pi]*sigma*x), x > 0}}, 0]
fn pdf_lognormal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LogNormalDistribution expects 2 arguments".into(),
    ));
  }
  let mu = dargs[0].clone();
  let sigma = dargs[1].clone();

  // 1 / (E^((Log[x] - mu)^2 / (2*sigma^2)) * Sqrt[2*Pi] * sigma * x)
  let log_x = call1("Log", x.clone());
  let exponent = div2(
    pow2(minus2(log_x, mu), int(2)),
    times2(int(2), pow2(sigma.clone(), int(2))),
  );
  let denom = times2(
    times2(
      pow2(id_expr("E"), exponent),
      sqrt(times2(int(2), id_expr("Pi"))),
    ),
    times2(sigma, x.clone()),
  );
  let pdf_val = div2(int(1), denom);

  // Piecewise[{{pdf_val, x > 0}}, 0]
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// CDF[LogNormalDistribution[mu, sigma], x] = Piecewise[{{Erfc[-(Log[x]-mu)/(Sqrt[2]*sigma)]/2, x > 0}}, 0]
fn cdf_lognormal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LogNormalDistribution expects 2 arguments".into(),
    ));
  }
  let mu = dargs[0].clone();
  let sigma = dargs[1].clone();

  // Erfc[-(Log[x] - mu) / (Sqrt[2] * sigma)] / 2
  let log_x = call1("Log", x.clone());
  let arg = neg1(div2(minus2(log_x, mu), times2(sqrt(int(2)), sigma)));
  let cdf_val = div2(call1("Erfc", arg), int(2));

  // Piecewise[{{cdf_val, x > 0}}, 0]
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(cdf_val, cond)], int(0)))
}

/// PDF[ChiSquareDistribution[k], x] = Piecewise[{{x^(k/2-1) / (2^(k/2) * E^(x/2) * Gamma[k/2]), x > 0}}, 0]
fn pdf_chi_square(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ChiSquareDistribution expects 1 argument".into(),
    ));
  }
  let k = dargs[0].clone();

  // x^(k/2 - 1)
  let x_power = pow2(x.clone(), minus2(div2(k.clone(), int(2)), int(1)));
  // 2^(k/2)
  let two_power = pow2(int(2), div2(k.clone(), int(2)));
  // E^(x/2)
  let exp_part = pow2(e(), div2(x.clone(), int(2)));
  // Gamma[k/2]
  let gamma_part = gamma(div2(k, int(2)));
  let denom = times2(times2(two_power, exp_part), gamma_part);
  let pdf_val = div2(x_power, denom);

  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// PDF[FRatioDistribution[n, m], x] =
///   Piecewise[{{n^(n/2) m^(m/2) x^(n/2-1) / ((m + n x)^((n+m)/2) Beta[n/2, m/2]),
///               x > 0}}, 0].
/// The evaluator reduces the raw formula to wolframscript's printed form.
fn pdf_f_ratio(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "FRatioDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let m = dargs[1].clone();

  // n^(n/2) * m^(m/2) * x^(n/2 - 1)
  let numer = times2(
    times2(
      pow2(n.clone(), div2(n.clone(), int(2))),
      pow2(m.clone(), div2(m.clone(), int(2))),
    ),
    pow2(x.clone(), minus2(div2(n.clone(), int(2)), int(1))),
  );
  // (m + n*x)^((n+m)/2)
  let denom_power = pow2(
    plus2(m.clone(), times2(n.clone(), x.clone())),
    div2(plus2(n.clone(), m.clone()), int(2)),
  );
  // Beta[n/2, m/2]
  let beta = call("Beta", vec![div2(n, int(2)), div2(m, int(2))]);
  let pdf_val = div2(numer, times2(denom_power, beta));

  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// CDF[FRatioDistribution[n, m], x] =
///   Piecewise[{{BetaRegularized[n x / (n x + m), n/2, m/2], x > 0}}, 0].
fn cdf_f_ratio(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "FRatioDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let m = dargs[1].clone();

  // n x / (n x + m)
  let nx = times2(n.clone(), x.clone());
  let arg = div2(nx.clone(), plus2(nx, m.clone()));
  let reg = call(
    "BetaRegularized",
    vec![arg, div2(n, int(2)), div2(m, int(2))],
  );

  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(reg, cond)], int(0)))
}

/// PDF[WaringYuleDistribution[a, b], k] =
///   Piecewise[{{a Pochhammer[b, k] / Pochhammer[a + b, 1 + k], k >= 0}}, 0].
/// The one-argument Yule form is
///   PDF[WaringYuleDistribution[a], k] = Piecewise[{{a Beta[1 + a, 1 + k], k >= 0}}, 0].
/// PDF[BetaNegativeBinomialDistribution[a, b, n], k] =
///   Piecewise[{{Pochhammer[a, n] Pochhammer[b, k] Pochhammer[n, k]/
///     (k! Pochhammer[a + b, n] Pochhammer[a + b + n, k]), k >= 0}}, 0].
fn pdf_beta_negative_binomial(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let (a, b, n) = (&dargs[0], &dargs[1], &dargs[2]);
  let poch = |of: Expr, k: &Expr| call("Pochhammer", vec![of, k.clone()]);
  let ab = plus2(a.clone(), b.clone());
  let pmf = div2(
    times(vec![
      poch(a.clone(), n),
      poch(b.clone(), &x),
      poch(n.clone(), &x),
    ]),
    times(vec![
      call1("Factorial", x.clone()),
      poch(ab.clone(), n),
      poch(plus2(ab, n.clone()), &x),
    ]),
  );
  let within = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(pmf, within)], int(0)))
}

/// PDF[PolyaAeppliDistribution[m, p], k], a Poisson number of geometric
/// variables added up.
fn pdf_polya_aeppli(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let (m, p) = (&dargs[0], &dargs[1]);
  let rate = || times2(m.clone(), minus2(int(1), p.clone()));
  let none = pow(id_expr("E"), neg1(m.clone()));
  let some = times(vec![
    none.clone(),
    rate(),
    pow(p.clone(), plus2(int(-1), x.clone())),
    call(
      "Hypergeometric1F1",
      vec![
        minus2(int(1), x.clone()),
        int(2),
        neg1(div2(rate(), p.clone())),
      ],
    ),
  ]);
  let at_zero = comparison(x.clone(), ComparisonOp::Equal, int(0));
  let positive = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(none, at_zero), (some, positive)], int(0)))
}

fn pdf_waring_yule(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  // A negative *integer* point sits left of the support {0, 1, 2, ...}. Unlike a
  // non-integer point (which gives 0), Wolfram leaves the PDF unevaluated there,
  // e.g. PDF[WaringYuleDistribution[2], -1] stays symbolic.
  if let Expr::Integer(k) = &x
    && *k < 0
  {
    let dist = call("WaringYuleDistribution", dargs.to_vec());
    return Ok(unevaluated("PDF", &[dist, x]));
  }
  if dargs.len() == 1 {
    let a = dargs[0].clone();
    let pmf = times2(
      a.clone(),
      call("Beta", vec![plus2(int(1), a), plus2(int(1), x.clone())]),
    );
    let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
    return eval(&piecewise(vec![(pmf, cond)], int(0)));
  }
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "WaringYuleDistribution expects 1 or 2 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();

  let poch =
    |first: Expr, second: Expr| call("Pochhammer", vec![first, second]);
  // a * Pochhammer[b, k] / Pochhammer[a + b, 1 + k]
  let numer = times2(a.clone(), poch(b.clone(), x.clone()));
  let denom = poch(plus2(a, b), plus2(int(1), x.clone()));
  let pmf = div2(numer, denom);

  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(pmf, cond)], int(0)))
}

/// CDF[WaringYuleDistribution[a, b], k] =
///   Piecewise[{{1 - Pochhammer[b, 1 + Floor[k]] / Pochhammer[a + b, 1 + Floor[k]],
///               k >= 0}}, 0].
/// The one-argument Yule form is
///   CDF[WaringYuleDistribution[a], k] = Piecewise[{{1 - a Beta[a, 2 + Floor[k]], k >= 0}}, 0].
fn cdf_waring_yule(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() == 1 {
    let a = dargs[0].clone();
    let floor_k = call1("Floor", x.clone());
    let beta = call("Beta", vec![a.clone(), plus2(int(2), floor_k)]);
    let cdf = minus2(int(1), times2(a, beta));
    let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
    return eval(&piecewise(vec![(cdf, cond)], int(0)));
  }
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "WaringYuleDistribution expects 1 or 2 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();

  let floor_k = call1("Floor", x.clone());
  let idx = plus2(int(1), floor_k);
  let poch =
    |first: Expr, second: Expr| call("Pochhammer", vec![first, second]);
  // 1 - Pochhammer[b, 1 + Floor[k]] / Pochhammer[a + b, 1 + Floor[k]]
  let ratio = div2(poch(b.clone(), idx.clone()), poch(plus2(a, b), idx));
  let cdf = minus2(int(1), ratio);

  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(cdf, cond)], int(0)))
}

/// CDF[ChiSquareDistribution[k], x] = Piecewise[{{GammaRegularized[k/2, 0, x/2], x > 0}}, 0]
fn cdf_chi_square(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ChiSquareDistribution expects 1 argument".into(),
    ));
  }
  let k = dargs[0].clone();

  let cdf_val = call(
    "GammaRegularized",
    vec![div2(k, int(2)), int(0), div2(x.clone(), int(2))],
  );

  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(cdf_val, cond)], int(0)))
}

/// PDF[ParetoDistribution[k, a], x] = Piecewise[{{a*k^a*x^(-1-a), x >= k}}, 0]
fn pdf_pareto(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  // 3-argument (Type II / Lomax, scale k, location m) and 4-argument (extra
  // shape g) generalized forms.
  if dargs.len() == 3 || dargs.len() == 4 {
    let (k, a, m) = (dargs[0].clone(), dargs[1].clone(), {
      if dargs.len() == 3 {
        dargs[2].clone()
      } else {
        dargs[3].clone()
      }
    });
    let cond = comparison(x.clone(), ComparisonOp::GreaterEqual, m.clone());
    let body = if dargs.len() == 3 {
      // (a ((k - m + x)/k)^(-1 - a)) / k
      let inner =
        div2(plus2(minus2(k.clone(), m.clone()), x.clone()), k.clone());
      div2(times2(a.clone(), pow2(inner, minus2(int(-1), a))), k)
    } else {
      // (a (-m + x)^(-1 + 1/g) (1 + (k/(-m + x))^(-1/g))^(-1 - a)) / (g k^(1/g))
      let g = dargs[2].clone();
      let inv_g = div2(int(1), g.clone());
      let xm = minus2(x.clone(), m.clone());
      let factor1 = pow2(xm.clone(), plus2(int(-1), inv_g.clone()));
      let inner2 = pow2(div2(k.clone(), xm), times2(int(-1), inv_g.clone()));
      let factor2 = pow2(plus2(int(1), inner2), minus2(int(-1), a.clone()));
      let num = times2(a, times2(factor1, factor2));
      let den = times2(g, pow2(k, inv_g));
      div2(num, den)
    };
    return eval(&piecewise(vec![(body, cond)], int(0)));
  }
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ParetoDistribution expects 2 arguments".into(),
    ));
  }
  let k = dargs[0].clone();
  let a = dargs[1].clone();

  // a * k^a * x^(-1-a)
  let pdf_val = times2(
    times2(a.clone(), pow2(k.clone(), a.clone())),
    pow2(x.clone(), neg1(plus2(int(1), a))),
  );
  let cond = comparison(x, ComparisonOp::GreaterEqual, k);
  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// CDF[ParetoDistribution[k, a], x] = Piecewise[{{1 - (k/x)^a, x >= k}}, 0]
fn cdf_pareto(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() == 3 || dargs.len() == 4 {
    let (k, a, m) = (dargs[0].clone(), dargs[1].clone(), {
      if dargs.len() == 3 {
        dargs[2].clone()
      } else {
        dargs[3].clone()
      }
    });
    let cond = comparison(x.clone(), ComparisonOp::GreaterEqual, m.clone());
    let neg_a = times2(int(-1), a);
    let body = if dargs.len() == 3 {
      // 1 - (1 + (-m + x)/k)^(-a)
      minus2(
        int(1),
        pow2(plus2(int(1), div2(minus2(x.clone(), m), k)), neg_a),
      )
    } else {
      // 1 - (1 + ((-m + x)/k)^(1/g))^(-a)
      let g = dargs[2].clone();
      let ratio = pow2(div2(minus2(x.clone(), m), k), div2(int(1), g));
      minus2(int(1), pow2(plus2(int(1), ratio), neg_a))
    };
    return eval(&piecewise(vec![(body, cond)], int(0)));
  }
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ParetoDistribution expects 2 arguments".into(),
    ));
  }
  let k = dargs[0].clone();
  let a = dargs[1].clone();

  let cdf_val = minus2(int(1), pow2(div2(k.clone(), x.clone()), a));
  let cond = comparison(x, ComparisonOp::GreaterEqual, k);
  eval(&piecewise(vec![(cdf_val, cond)], int(0)))
}

/// PDF[WeibullDistribution[a, b], x] = Piecewise[{{a*(x/b)^(a-1) / (b * E^((x/b)^a)), x > 0}}, 0]
fn pdf_weibull(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 && dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "WeibullDistribution expects 2 or 3 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();
  // The 3-argument form shifts the support by the location m: the body uses
  // (x - m) and the condition becomes x > m (rather than x > 0).
  let (xv, cond) = if dargs.len() == 3 {
    let m = dargs[2].clone();
    (
      minus2(x.clone(), m.clone()),
      comparison(x, ComparisonOp::Greater, m),
    )
  } else {
    (x.clone(), comparison(x, ComparisonOp::Greater, int(0)))
  };

  // a * (xv/b)^(a-1) / (b * E^((xv/b)^a))
  let xb = div2(xv, b.clone());
  let numerator =
    times2(a.clone(), pow2(xb.clone(), minus2(a.clone(), int(1))));
  let denom = times2(b, pow2(e(), pow2(xb, a)));
  let pdf_val = div2(numerator, denom);

  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// CDF[WeibullDistribution[a, b], x] = Piecewise[{{1 - E^(-(x/b)^a), x > 0}}, 0]
fn cdf_weibull(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 && dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "WeibullDistribution expects 2 or 3 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();
  // The 3-argument form shifts the support by the location m.
  let (xv, cond) = if dargs.len() == 3 {
    let m = dargs[2].clone();
    (
      minus2(x.clone(), m.clone()),
      comparison(x, ComparisonOp::Greater, m),
    )
  } else {
    (x.clone(), comparison(x, ComparisonOp::Greater, int(0)))
  };

  let xb = div2(xv, b);
  let cdf_val = minus2(int(1), pow2(e(), neg1(pow2(xb, a))));

  eval(&piecewise(vec![(cdf_val, cond)], int(0)))
}

/// PDF[DiscreteUniformDistribution[{imin, imax}], x] = Piecewise[{{1/(imax-imin+1), imin <= x <= imax}}, 0]
fn pdf_discrete_uniform(
  dargs: &[Expr],
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "DiscreteUniformDistribution expects 1 argument".into(),
    ));
  }
  let (imin, imax) = match &dargs[0] {
    Expr::List(bounds) if bounds.len() == 2 => {
      (bounds[0].clone(), bounds[1].clone())
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "DiscreteUniformDistribution expects a list {imin, imax}".into(),
      ));
    }
  };
  let n = eval(&plus2(minus2(imax.clone(), imin.clone()), int(1)))?;
  let pdf_val = div2(int(1), n);
  let cond = comparison3(
    imin,
    ComparisonOp::LessEqual,
    x.clone(),
    ComparisonOp::LessEqual,
    imax,
  );
  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// CDF[DiscreteUniformDistribution[{imin, imax}], x]
fn cdf_discrete_uniform(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "DiscreteUniformDistribution expects 1 argument".into(),
    ));
  }
  let (imin, imax) = match &dargs[0] {
    Expr::List(bounds) if bounds.len() == 2 => {
      (bounds[0].clone(), bounds[1].clone())
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "DiscreteUniformDistribution expects a list {imin, imax}".into(),
      ));
    }
  };
  let n = eval(&plus2(minus2(imax.clone(), imin.clone()), int(1)))?;
  let floor_x = call1("Floor", x.clone());
  let cdf_val = div2(plus2(minus2(floor_x, imin.clone()), int(1)), n);
  let cond_low = comparison(x.clone(), ComparisonOp::Less, imin.clone());
  let cond_mid = comparison3(
    imin,
    ComparisonOp::LessEqual,
    x.clone(),
    ComparisonOp::Less,
    imax.clone(),
  );
  let cond_high = comparison(x, ComparisonOp::GreaterEqual, imax);
  eval(&piecewise(
    vec![(int(0), cond_low), (cdf_val, cond_mid), (int(1), cond_high)],
    int(0),
  ))
}

/// PDF[LaplaceDistribution[mu, b], x] = E^(-Abs[x-mu]/b) / (2*b)
fn pdf_laplace(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LaplaceDistribution expects 2 arguments".into(),
    ));
  }
  let mu = dargs[0].clone();
  let b = dargs[1].clone();
  let branch = |distance: Expr| {
    div2(
      pow2(e(), div2(distance, b.clone())),
      times2(int(2), b.clone()),
    )
  };
  let high = branch(minus2(mu.clone(), x.clone()));
  let low = branch(minus2(x.clone(), mu.clone()));
  let cond = comparison(x, ComparisonOp::GreaterEqual, mu);
  eval(&piecewise(vec![(high, cond)], low))
}

/// CDF[LaplaceDistribution[mu, b], x]
///   = Piecewise[{{1 - E^((mu-x)/b)/2, x >= mu}}, E^((x-mu)/b)/2]
fn cdf_laplace(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LaplaceDistribution expects 2 arguments".into(),
    ));
  }
  let mu = dargs[0].clone();
  let b = dargs[1].clone();
  let diff = minus2(x.clone(), mu.clone());
  let low_val = div2(pow2(e(), div2(diff, b.clone())), int(2));
  let high_val = minus2(
    int(1),
    div2(pow2(e(), div2(minus2(mu.clone(), x.clone()), b)), int(2)),
  );
  let cond = comparison(x, ComparisonOp::GreaterEqual, mu);
  eval(&piecewise(vec![(high_val, cond)], low_val))
}

/// PDF[RayleighDistribution[sigma], x] = (x/sigma^2) * E^(-x^2/(2*sigma^2)), x > 0
fn pdf_rayleigh(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RayleighDistribution expects 1 argument".into(),
    ));
  }
  let sigma = dargs[0].clone();
  let s2 = pow2(sigma, int(2));
  let pdf_val = times2(
    div2(x.clone(), s2.clone()),
    pow2(e(), neg1(div2(pow2(x.clone(), int(2)), times2(int(2), s2)))),
  );
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// CDF[RayleighDistribution[sigma], x] = 1 - E^(-x^2/(2*sigma^2)), x > 0
fn cdf_rayleigh(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RayleighDistribution expects 1 argument".into(),
    ));
  }
  let sigma = dargs[0].clone();
  let s2 = pow2(sigma, int(2));
  let cdf_val = minus2(
    int(1),
    pow2(e(), neg1(div2(pow2(x.clone(), int(2)), times2(int(2), s2)))),
  );
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(cdf_val, cond)], int(0)))
}

/// PDF[MultinomialDistribution[n, {p1, ..., pm}], {x1, ..., xm}]
/// = n! / (x1! * ... * xm!) * p1^x1 * ... * pm^xm when sum(xi) == n and all xi >= 0
/// = 0 otherwise
/// Expressed via products of Binomial coefficients:
/// Binomial[x1+x2, x2] * Binomial[x1+x2+x3, x3] * ... * p1^x1 * ... * pm^xm
fn pdf_multinomial(dargs: &[Expr], x: &Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "MultinomialDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let probs = match &dargs[1] {
    Expr::List(items) => items.clone(),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "MultinomialDistribution: second argument must be a list".into(),
      ));
    }
  };
  let xs = match &x {
    Expr::List(items) => items.clone(),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "PDF[MultinomialDistribution[...], x]: x must be a list".into(),
      ));
    }
  };
  let m = probs.len();
  if xs.len() != m {
    return Ok(call(
      "PDF",
      vec![unevaluated("MultinomialDistribution", dargs), x.clone()],
    ));
  }
  if any_concrete_non_integer(&xs) {
    return Ok(int(0));
  }

  // Build the multinomial coefficient as product of binomials:
  // Binomial[x1+x2, x2] * Binomial[x1+x2+x3, x3] * ...
  // which equals (x1+...+xm)! / (x1! * x2! * ... * xm!)
  let mut coeff: Expr = int(1);
  let mut partial_sum = xs[0].clone();
  for j in 1..m {
    partial_sum = plus2(partial_sum, xs[j].clone());
    let binom = call("Binomial", vec![partial_sum.clone(), xs[j].clone()]);
    coeff = times2(coeff, binom);
  }

  // Build product: p1^x1 * p2^x2 * ... * pm^xm
  let mut prob_product = pow2(probs[0].clone(), xs[0].clone());
  for j in 1..m {
    prob_product = times2(prob_product, pow2(probs[j].clone(), xs[j].clone()));
  }

  let pdf_val = times2(coeff, prob_product);

  // Conditions: sum(xi) == n and all xi >= 0
  let sum_xs = {
    let mut s = xs[0].clone();
    for j in 1..m {
      s = plus2(s, xs[j].clone());
    }
    s
  };
  let sum_eq_n = comparison(sum_xs, ComparisonOp::Equal, n);

  let mut conditions = vec![sum_eq_n];
  for xi in &xs {
    conditions.push(comparison(xi.clone(), ComparisonOp::GreaterEqual, int(0)));
  }

  // Combine conditions with And
  let combined_cond = if conditions.len() == 1 {
    conditions.remove(0)
  } else {
    call("And", conditions)
  };

  eval(&piecewise(vec![(pdf_val, combined_cond)], int(0)))
}

/// True if any component of a discrete multivariate point is a concrete
/// number that is not an exact integer. wolframscript's multivariate discrete
/// PDFs are 0 there — including at integer-valued Reals like `2.`.
fn any_concrete_non_integer(xs: &[Expr]) -> bool {
  xs.iter().any(|xi| {
    !matches!(xi, Expr::Integer(_) | Expr::BigInteger(_))
      && expr_to_num(xi).is_some()
  })
}

/// Simplify a positive-unate And/Or tree (integer leaves) by flattening
/// nested same-head nodes and applying idempotency (dropping structurally
/// duplicate children). A node that collapses to a single child returns that
/// child. This is reliability-preserving, so a tree whose only repeats are
/// idempotency-reducible (e.g. Or[1, 1] -> 1) becomes a distinct-leaf tree
/// on which the independence product rules are exact.
fn simplify_positive_boolean(e: &Expr) -> Expr {
  // Some(true) = And, Some(false) = Or, None = not a boolean junction.
  fn junction(e: &Expr) -> Option<bool> {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::And,
        ..
      } => Some(true),
      Expr::BinaryOp {
        op: BinaryOperator::Or,
        ..
      } => Some(false),
      Expr::FunctionCall { name, .. } if name == "And" => Some(true),
      Expr::FunctionCall { name, .. } if name == "Or" => Some(false),
      _ => None,
    }
  }
  fn children(e: &Expr) -> Vec<Expr> {
    match e {
      Expr::BinaryOp { left, right, .. } => {
        vec![left.as_ref().clone(), right.as_ref().clone()]
      }
      Expr::FunctionCall { args, .. } => args.iter().cloned().collect(),
      _ => vec![],
    }
  }
  let Some(is_and) = junction(e) else {
    return e.clone();
  };
  // Simplify children, flattening any of the same head.
  let mut kids: Vec<Expr> = Vec::new();
  for c in children(e) {
    let sc = simplify_positive_boolean(&c);
    if junction(&sc) == Some(is_and) {
      kids.extend(children(&sc));
    } else {
      kids.push(sc);
    }
  }
  // Idempotency: drop structurally duplicate children.
  let mut uniq: Vec<Expr> = Vec::new();
  for k in kids {
    if !uniq
      .iter()
      .any(|u| crate::evaluator::pattern_matching::expr_equal(u, &k))
    {
      uniq.push(k);
    }
  }
  if uniq.len() == 1 {
    return uniq.into_iter().next().unwrap();
  }
  call(if is_and { "And" } else { "Or" }, uniq)
}

/// Rewrite an index-leaf positive Boolean expression into an equivalent
/// read-once form via `BooleanMinimize`. The integer leaves are mapped to
/// fresh symbols (BooleanMinimize ignores bare integers), minimized, then
/// mapped back. Returns `None` if minimization fails or the result is not a
/// pure And/Or/index tree. The caller checks whether the result is actually
/// read-once.
fn failure_read_once_form(bexpr: &Expr) -> Option<Expr> {
  fn map_leaves(e: &Expr, f: &dyn Fn(&Expr) -> Option<Expr>) -> Expr {
    if let Some(r) = f(e) {
      return r;
    }
    match e {
      Expr::BinaryOp { op, left, right } => {
        binop(*op, map_leaves(left, f), map_leaves(right, f))
      }
      Expr::UnaryOp { op, operand } => Expr::UnaryOp {
        op: *op,
        operand: Box::new(map_leaves(operand, f)),
      },
      Expr::FunctionCall { name, args }
        if name == "And" || name == "Or" || name == "Not" =>
      {
        Expr::FunctionCall {
          name: name.clone(),
          args: args.iter().map(|a| map_leaves(a, f)).collect(),
        }
      }
      _ => e.clone(),
    }
  }
  const PREFIX: &str = "\u{1}fdvar";
  let to_symbol = map_leaves(bexpr, &|e| match e {
    Expr::Integer(i) => Some(Expr::Identifier(format!("{PREFIX}{i}"))),
    _ => None,
  });
  let minimized = eval(&call1("BooleanMinimize", to_symbol)).ok()?;
  Some(map_leaves(&minimized, &|e| match e {
    Expr::Identifier(s) => s
      .strip_prefix(PREFIX)
      .and_then(|n| n.parse::<i128>().ok())
      .map(Expr::Integer),
    _ => None,
  }))
}

/// The composed CDF value of a FailureDistribution boolean tree over
/// component CDFs (independent events, each used once): a leaf index maps
/// to its component CDF, And multiplies CDFs, Or complements the product
/// of complements. Returns (value, strict) where `strict` is true when
/// any component support condition was strict (t > 0).
///
/// Emits FailureDistribution::nonunate for negations; duplicated events
/// (which wolframscript resolves exactly) and non-And/Or structure return
/// None so the caller stays unevaluated.
fn failure_distribution_cdf_value(
  dargs: &[Expr],
  t: &Expr,
) -> Result<Option<(Expr, bool)>, InterpreterError> {
  let [bexpr, Expr::List(pairs)] = dargs else {
    return Ok(None);
  };
  // Component CDF value branches, keyed by index.
  let mut comp: Vec<Option<(Expr, bool)>> = vec![None; pairs.len() + 1];
  for p in pairs {
    let Expr::List(kv) = p else { return Ok(None) };
    let (Expr::Integer(idx), dist) = (&kv[0], &kv[1]) else {
      return Ok(None);
    };
    let idx = *idx as usize;
    if idx == 0 || idx >= comp.len() {
      return Ok(None);
    }
    let c = cdf_ast(&[dist.clone(), t.clone()])?;
    // Expect Piecewise[{{v, t >= 0 | t > 0}}, 0].
    let Expr::FunctionCall { name, args } = &c else {
      return Ok(None);
    };
    if name != "Piecewise" || args.len() != 2 {
      return Ok(None);
    }
    let Expr::List(cases) = &args[0] else {
      return Ok(None);
    };
    if cases.len() != 1 {
      return Ok(None);
    }
    let Expr::List(pair) = &cases[0] else {
      return Ok(None);
    };
    let strict = match &pair[1] {
      Expr::Comparison { operators, .. } if operators.len() == 1 => {
        matches!(operators[0], ComparisonOp::Greater)
      }
      _ => return Ok(None),
    };
    comp[idx] = Some((pair[0].clone(), strict));
  }

  // Negations are not positive unate.
  fn has_not(e: &Expr) -> bool {
    match e {
      Expr::UnaryOp { op, operand } => {
        matches!(op, UnaryOperator::Not) || has_not(operand)
      }
      Expr::FunctionCall { name, args } => {
        name == "Not" || args.iter().any(has_not)
      }
      Expr::BinaryOp { left, right, .. } => has_not(left) || has_not(right),
      _ => false,
    }
  }
  if has_not(bexpr) {
    crate::emit_message(&format!(
      "FailureDistribution::nonunate: The Boolean expression {} is not positive unate. Use UnateQ to test if a Boolean expression is unate.",
      expr_to_string(bexpr).trim()
    ));
    return Ok(None);
  }
  // Collapse idempotency-reducible repeats (Or[a, a] -> a, And[a, a] -> a,
  // plus flattening of nested same-head And/Or) so that duplicated events —
  // which wolframscript resolves exactly and the independence product rules
  // below would get wrong — reduce to a distinct-leaf tree where those rules
  // are exact. Genuine cross-term repeats (e.g. Or[And[1, 2], And[1, 3]])
  // survive the reduction and still bail out via the dedup check below.
  let simplified = simplify_positive_boolean(bexpr);
  // Each event may appear only once (the independence product rules below
  // treat the branches as independent). A leaf appearing more than once is a
  // shared event; the rules would double-count it.
  fn leaves(e: &Expr, out: &mut Vec<i128>) -> bool {
    match e {
      Expr::Integer(i) => {
        out.push(*i);
        true
      }
      Expr::BinaryOp {
        op: BinaryOperator::And | BinaryOperator::Or,
        left,
        right,
      } => leaves(left, out) && leaves(right, out),
      Expr::FunctionCall { name, args } if name == "And" || name == "Or" => {
        args.iter().all(|a| leaves(a, out))
      }
      _ => false,
    }
  }
  let read_once = |e: &Expr| -> bool {
    let mut seen = Vec::new();
    if !leaves(e, &mut seen) {
      return false;
    }
    let mut sorted = seen.clone();
    sorted.sort_unstable();
    sorted.dedup();
    sorted.len() == seen.len()
  };
  // If events repeat across the tree (e.g. Or[And[1, 2], And[1, 3]]) the
  // independence product rules would double-count the shared event.
  // wolframscript resolves such trees by rewriting them into an equivalent
  // read-once form — (1 || 2) && (1 || 3) becomes 1 || (2 && 3) — and then
  // applies independence. Reproduce that by minimizing the Boolean function;
  // if the minimized form is read-once, compose against it. Otherwise stay
  // unevaluated.
  let bexpr = if read_once(&simplified) {
    simplified
  } else if let Some(reduced) =
    failure_read_once_form(&simplified).filter(read_once)
  {
    reduced
  } else {
    return Ok(None);
  };
  let bexpr = &bexpr;

  fn compose(
    e: &Expr,
    comp: &[Option<(Expr, bool)>],
    strict: &mut bool,
  ) -> Option<Expr> {
    let product = |fs: Vec<Expr>| -> Expr {
      match fs.len() {
        1 => fs.into_iter().next().unwrap(),
        _ => times(fs),
      }
    };
    let complement = |f: Expr| -> Expr { plus(vec![int(1), neg(f)]) };
    let children = |e: &Expr| -> Option<(bool, Vec<Expr>)> {
      match e {
        Expr::BinaryOp {
          op: op @ (BinaryOperator::And | BinaryOperator::Or),
          left,
          right,
        } => Some((
          matches!(op, BinaryOperator::And),
          vec![left.as_ref().clone(), right.as_ref().clone()],
        )),
        Expr::FunctionCall { name, args } if name == "And" || name == "Or" => {
          Some((name == "And", args.iter().cloned().collect()))
        }
        _ => None,
      }
    };
    if let Expr::Integer(i) = e {
      let (v, s) = comp.get(*i as usize)?.clone()?;
      if s {
        *strict = true;
      }
      Some(v)
    } else {
      let (is_and, kids) = children(e)?;
      let parts: Option<Vec<Expr>> =
        kids.iter().map(|k| compose(k, comp, strict)).collect();
      let parts = parts?;
      if is_and {
        Some(product(parts))
      } else {
        Some(complement(product(
          parts.into_iter().map(complement).collect(),
        )))
      }
    }
  }
  let mut strict = false;
  match compose(bexpr, &comp, &mut strict) {
    Some(value) => Ok(Some((value, strict))),
    None => Ok(None),
  }
}

/// CDF[FailureDistribution[…], t] — Piecewise[{{composed, t >= 0}}, 0]
/// (strict t > 0 when any component support is strict).
fn cdf_failure_distribution(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("FailureDistribution", dargs), x],
    ))
  };
  // Compose against a symbolic variable (component CDFs keep their
  // Piecewise shape there), then substitute a concrete point at the end.
  let var = match &x {
    Expr::Identifier(_) => x.clone(),
    _ => id_expr("t"),
  };
  if failure_components_are_bad(dargs) {
    return unevaluated(x);
  }
  let Some((value, strict)) = failure_distribution_cdf_value(dargs, &var)?
  else {
    return unevaluated(x);
  };
  let op = if strict {
    ComparisonOp::Greater
  } else {
    ComparisonOp::GreaterEqual
  };
  let cond = comparison(var.clone(), op, int(0));
  let result = eval(&piecewise(vec![(value, cond)], int(0)))?;
  if matches!(&x, Expr::Identifier(_)) {
    Ok(result)
  } else {
    eval(&call("ReplaceAll", vec![result, rule_expr(var, x)]))
  }
}

/// Whether one of the events has a distribution with impossible parameters
/// (which is reported).
fn failure_components_are_bad(dargs: &[Expr]) -> bool {
  let [_, Expr::List(events)] = dargs else {
    return false;
  };
  let bad = |event: &Expr| {
    matches!(event, Expr::List(pair) if pair.len() == 2
    && super::distribution_parameters::reject_bad_distribution_params(
      &pair[1],
    ))
  };
  // (Reported twice.)
  events.iter().any(|event| bad(event) && bad(event))
}

/// PDF[FailureDistribution[…], t] — the derivative of the composed CDF,
/// on t > 0.
fn pdf_failure_distribution(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("FailureDistribution", dargs), x],
    ))
  };
  // The derivative needs a symbolic variable to differentiate against.
  let var = match &x {
    Expr::Identifier(_) => x.clone(),
    _ => id_expr("t"),
  };
  if failure_components_are_bad(dargs) {
    return unevaluated(x);
  }
  let Some((value, _)) = failure_distribution_cdf_value(dargs, &var)? else {
    return unevaluated(x);
  };
  let deriv = eval(&call("D", vec![value, var.clone()]))?;
  let cond = comparison(var.clone(), ComparisonOp::Greater, int(0));
  let result = eval(&piecewise(vec![(deriv, cond)], int(0)))?;
  if matches!(&x, Expr::Identifier(_)) {
    Ok(result)
  } else {
    // Numeric evaluation point: substitute after differentiating.
    eval(&call("ReplaceAll", vec![result, rule_expr(var, x)]))
  }
}

/// The time-slice distribution of a continuous random process:
/// WienerProcess[m, s][t] is NormalDistribution[m t, s Sqrt[t]] and
/// GeometricBrownianMotionProcess[m, s, x0][t] is
/// LogNormalDistribution[(m - s^2/2) t + Log[x0], s Sqrt[t]] — built in
/// exactly those shapes so the delegated moments and PDF match
/// wolframscript's displays.
pub fn process_slice_distribution(
  proc_name: &str,
  dargs: &[Expr],
  t: &Expr,
) -> Option<Expr> {
  let sqrt_t = call1("Sqrt", t.clone());
  match proc_name {
    "WienerProcess" if dargs.len() == 2 => Some(call(
      "NormalDistribution",
      vec![
        times2(dargs[0].clone(), t.clone()),
        times2(dargs[1].clone(), sqrt_t),
      ],
    )),
    // Counting and noise processes with directly parameterized slices.
    "PoissonProcess" if dargs.len() == 1 => Some(call(
      "PoissonDistribution",
      vec![times2(dargs[0].clone(), t.clone())],
    )),
    "BinomialProcess" if dargs.len() == 1 => Some(call(
      "BinomialDistribution",
      vec![t.clone(), dargs[0].clone()],
    )),
    // A Bernoulli process' slice does not depend on the time.
    "BernoulliProcess" if dargs.len() == 1 => {
      Some(call1("BernoulliDistribution", dargs[0].clone()))
    }
    // White noise is the underlying distribution at every time.
    "WhiteNoiseProcess"
      if dargs.len() == 1 && matches!(dargs[0], Expr::FunctionCall { .. }) =>
    {
      Some(dargs[0].clone())
    }
    // OrnsteinUhlenbeckProcess[m, s, th] starts in stationarity
    // (time-independent slice); the 4-argument form starts at x0.
    "OrnsteinUhlenbeckProcess" if dargs.len() == 3 => {
      let (m, sp, th) = (&dargs[0], &dargs[1], &dargs[2]);
      Some(call(
        "NormalDistribution",
        vec![
          m.clone(),
          div2(sp.clone(), call1("Sqrt", times2(int(2), th.clone()))),
        ],
      ))
    }
    "OrnsteinUhlenbeckProcess" if dargs.len() == 4 => {
      let (m, sp, th, x0) = (&dargs[0], &dargs[1], &dargs[2], &dargs[3]);
      let decay = pow2(e(), times2(times2(int(-1), th.clone()), t.clone()));
      let mu = plus2(
        m.clone(),
        times2(plus2(x0.clone(), times2(int(-1), m.clone())), decay),
      );
      let var = div2(
        times2(
          plus2(
            int(1),
            times2(
              int(-1),
              pow2(e(), times2(times2(int(-2), th.clone()), t.clone())),
            ),
          ),
          pow2(sp.clone(), int(2)),
        ),
        times2(int(2), th.clone()),
      );
      Some(call("NormalDistribution", vec![mu, call1("Sqrt", var)]))
    }
    // BrownianBridgeProcess[s, {t1, a}, {t2, b}] — the interpolating
    // Gaussian bridge.
    "BrownianBridgeProcess" if dargs.len() == 3 => {
      let sp = &dargs[0];
      let (Expr::List(p1), Expr::List(p2)) = (&dargs[1], &dargs[2]) else {
        return None;
      };
      if p1.len() != 2 || p2.len() != 2 {
        return None;
      }
      let (t1, a) = (&p1[0], &p1[1]);
      let (t2, b) = (&p2[0], &p2[1]);
      let span = plus2(t2.clone(), times2(int(-1), t1.clone()));
      let up = plus2(t.clone(), times2(int(-1), t1.clone()));
      let down = plus2(t2.clone(), times2(int(-1), t.clone()));
      let mu = plus2(
        div2(times2(a.clone(), down.clone()), span.clone()),
        div2(times2(b.clone(), up.clone()), span.clone()),
      );
      // The scale factor stays outside the radical, matching
      // wolframscript's SliceDistribution display
      // s*Sqrt[((t - t1)*(-t + t2))/(-t1 + t2)].
      let sigma =
        times2(sp.clone(), call1("Sqrt", div2(times2(up, down), span)));
      Some(call("NormalDistribution", vec![mu, sigma]))
    }
    "GeometricBrownianMotionProcess" if dargs.len() == 3 => {
      let (m, s, x0) = (&dargs[0], &dargs[1], &dargs[2]);
      let drift = plus2(
        m.clone(),
        times2(
          call("Rational", vec![int(-1), int(2)]),
          pow2(s.clone(), int(2)),
        ),
      );
      let mu = plus2(times2(drift, t.clone()), call1("Log", x0.clone()));
      Some(call(
        "LogNormalDistribution",
        vec![mu, times2(s.clone(), sqrt_t)],
      ))
    }
    _ => None,
  }
}

/// Parses FirstPassageTimeDistribution[DiscreteMarkovProcess[i0, m], j]
/// into (i0, transition rows, n, target j). Only the integer-initial-state
/// form is supported.
struct Fptd {
  i0: usize,
  rows: Vec<Vec<Expr>>,
  n: usize,
  target: usize,
}

fn fptd_parts(dargs: &[Expr]) -> Option<Fptd> {
  let [proc, Expr::Integer(j)] = dargs else {
    return None;
  };
  let Expr::FunctionCall { name, args } = proc else {
    return None;
  };
  if name != "DiscreteMarkovProcess" || args.len() != 2 {
    return None;
  }
  let Expr::Integer(i0) = &args[0] else {
    return None;
  };
  let Expr::List(rows) = &args[1] else {
    return None;
  };
  let n = rows.len();
  if n == 0 || *i0 < 1 || (*i0 as usize) > n || *j < 1 || (*j as usize) > n {
    return None;
  }
  let mut mat = Vec::with_capacity(n);
  for r in rows {
    let Expr::List(cells) = r else { return None };
    if cells.len() != n {
      return None;
    }
    mat.push(cells.iter().cloned().collect());
  }
  Some(Fptd {
    i0: *i0 as usize - 1,
    rows: mat,
    n,
    target: *j as usize - 1,
  })
}

/// The taboo pieces of a first-passage problem: the sub-matrix Q over the
/// non-target states, the jump-to-target column r, the start vector over
/// the non-target states (the initial unit vector for i0 != j, or the
/// target row's off-target part for the first-return case), and the
/// direct first-step probability f_1.
struct FptdTaboo {
  q: Vec<Vec<Expr>>,
  r: Vec<Expr>,
  start: Vec<Expr>,
  f1: Expr,
}

fn fptd_taboo(f: &Fptd) -> FptdTaboo {
  let others: Vec<usize> = (0..f.n).filter(|&k| k != f.target).collect();
  let q: Vec<Vec<Expr>> = others
    .iter()
    .map(|&a| others.iter().map(|&b| f.rows[a][b].clone()).collect())
    .collect();
  let r: Vec<Expr> = others
    .iter()
    .map(|&a| f.rows[a][f.target].clone())
    .collect();
  if f.i0 == f.target {
    // First return: one step from the target, then the taboo walk.
    FptdTaboo {
      q,
      r,
      start: others
        .iter()
        .map(|&b| f.rows[f.target][b].clone())
        .collect(),
      f1: f.rows[f.target][f.target].clone(),
    }
  } else {
    let pos = others.iter().position(|&k| k == f.i0).unwrap();
    let start: Vec<Expr> = (0..others.len())
      .map(|k| Expr::Integer(i128::from(k == pos)))
      .collect();
    FptdTaboo {
      f1: f.rows[f.i0][f.target].clone(),
      q,
      r,
      start,
    }
  }
}

/// f_k for k = 1..=count, exactly, via iterated vector-matrix products.
fn fptd_probs(f: &Fptd, count: usize) -> Result<Vec<Expr>, InterpreterError> {
  let taboo = fptd_taboo(f);
  let dot_vec =
    |v: &[Expr], m: &[Vec<Expr>]| -> Result<Vec<Expr>, InterpreterError> {
      let dim = v.len();
      (0..dim)
        .map(|b| {
          let terms: Vec<Expr> = (0..dim)
            .map(|a| times2(v[a].clone(), m[a][b].clone()))
            .collect();
          eval(&plus(terms))
        })
        .collect()
    };
  let inner = |v: &[Expr], r: &[Expr]| -> Result<Expr, InterpreterError> {
    let terms: Vec<Expr> = v
      .iter()
      .zip(r.iter())
      .map(|(a, b)| times2(a.clone(), b.clone()))
      .collect();
    eval(&plus(terms))
  };
  let mut out = Vec::with_capacity(count);
  if count == 0 {
    return Ok(out);
  }
  out.push(eval(&taboo.f1.clone())?);
  // For i0 != j: f_k = start.Q^(k-1).r; the start vector already encodes
  // one absorbed step in the return case (f_k = start.Q^(k-2).r there).
  let mut v = taboo.start.clone();
  for k in 2..=count {
    if f.i0 == f.target && k == 2 {
      // v is already the post-first-step distribution.
    } else {
      v = dot_vec(&v, &taboo.q)?;
    }
    out.push(inner(&v, &taboo.r)?);
  }
  Ok(out)
}

/// The exact hitting-time moments: (mean, variance) of the first passage
/// (or first return) time, via (I - Q) h = 1 and (I - Q) m2 = 1 + 2 Q h.
fn fptd_moments(f: &Fptd) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  let taboo = fptd_taboo(f);
  let dim = taboo.q.len();
  let i_minus_q: Vec<Expr> = (0..dim)
    .map(|a| {
      Expr::List(
        (0..dim)
          .map(|b| {
            let mut entry = times2(int(-1), taboo.q[a][b].clone());
            if a == b {
              entry = plus2(int(1), entry);
            }
            entry
          })
          .collect::<Vec<_>>()
          .into(),
      )
    })
    .collect();
  let solve = |rhs: Vec<Expr>| -> Result<Option<Vec<Expr>>, InterpreterError> {
    let solved = eval(&call(
      "LinearSolve",
      vec![Expr::List(i_minus_q.clone().into()), Expr::List(rhs.into())],
    ))?;
    match solved {
      Expr::List(ref v) if v.len() == dim => {
        Ok(Some(v.iter().cloned().collect()))
      }
      _ => Ok(None),
    }
  };
  let Some(h) = solve(vec![int(1); dim])? else {
    return Ok(None);
  };
  // rhs2 = 1 + 2 (Q h)
  let mut rhs2 = Vec::with_capacity(dim);
  for a in 0..dim {
    let qh: Vec<Expr> = (0..dim)
      .map(|b| times2(taboo.q[a][b].clone(), h[b].clone()))
      .collect();
    rhs2.push(eval(&plus2(int(1), times2(int(2), plus(qh))))?);
  }
  let Some(m2) = solve(rhs2)? else {
    return Ok(None);
  };
  let inner = |v: &[Expr], w: &[Expr]| -> Expr {
    plus(
      v.iter()
        .zip(w.iter())
        .map(|(a, b)| times2(a.clone(), b.clone()))
        .collect::<Vec<_>>(),
    )
  };
  let (mean, second) = if f.i0 == f.target {
    // E[T] = 1 + p.h; E[T^2] = 1 + 2 p.h + p.m2 (p = target row off j).
    let ph = inner(&taboo.start, &h);
    let pm2 = inner(&taboo.start, &m2);
    (
      eval(&plus2(int(1), ph.clone()))?,
      eval(&plus2(plus2(int(1), times2(int(2), ph)), pm2))?,
    )
  } else {
    let others: Vec<usize> = (0..f.n).filter(|&k| k != f.target).collect();
    let pos = others.iter().position(|&k| k == f.i0).unwrap();
    (h[pos].clone(), m2[pos].clone())
  };
  let variance =
    eval(&plus2(second, times2(int(-1), pow2(mean.clone(), int(2)))))?;
  Ok(Some((mean, variance)))
}

/// PDF[FirstPassageTimeDistribution[...], t] for a concrete t: f_t for
/// positive integers, 0 elsewhere. Symbolic t (wolframscript produces
/// eigendecomposition closed forms) stays unevaluated.
fn pdf_first_passage(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("FirstPassageTimeDistribution", dargs), x],
    ))
  };
  let Some(f) = fptd_parts(dargs) else {
    return unevaluated(x);
  };
  match try_eval_to_f64(&x) {
    Some(v) => {
      if v < 1.0 || v.fract() != 0.0 || v > 100_000.0 {
        return Ok(int(0));
      }
      let k = v as usize;
      let probs = fptd_probs(&f, k)?;
      Ok(probs.into_iter().next_back().unwrap_or(int(0)))
    }
    None => unevaluated(x),
  }
}

/// CDF[FirstPassageTimeDistribution[...], t] for a concrete t: the sum of
/// f_1..f_Floor[t].
fn cdf_first_passage(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("FirstPassageTimeDistribution", dargs), x],
    ))
  };
  let Some(f) = fptd_parts(dargs) else {
    return unevaluated(x);
  };
  match try_eval_to_f64(&x) {
    Some(v) => {
      if v < 1.0 {
        return Ok(int(0));
      }
      let k = (v.floor() as usize).min(100_000);
      let probs = fptd_probs(&f, k)?;
      eval(&plus(probs))
    }
    None => unevaluated(x),
  }
}

/// Mean/Variance accessors used by the statistics dispatch.
pub fn fptd_mean(dargs: &[Expr]) -> Result<Option<Expr>, InterpreterError> {
  match fptd_parts(dargs) {
    Some(f) => Ok(fptd_moments(&f)?.map(|(m, _)| m)),
    None => Ok(None),
  }
}

pub fn fptd_variance(dargs: &[Expr]) -> Result<Option<Expr>, InterpreterError> {
  match fptd_parts(dargs) {
    Some(f) => Ok(fptd_moments(&f)?.map(|(_, v)| v)),
    None => Ok(None),
  }
}

/// Parses DiscreteMarkovProcess[i0 | p0, m] into the initial probability
/// row vector and the (square, expression-valued) transition matrix.
pub fn dmp_parts(dargs: &[Expr]) -> Option<(Vec<Expr>, Expr, usize)> {
  if dargs.len() != 2 {
    return None;
  }
  let Expr::List(rows) = &dargs[1] else {
    return None;
  };
  let n = rows.len();
  if n == 0
    || rows
      .iter()
      .any(|r| !matches!(r, Expr::List(c) if c.len() == n))
  {
    return None;
  }
  let p0: Vec<Expr> = match &dargs[0] {
    Expr::Integer(i0) if *i0 >= 1 && (*i0 as usize) <= n => (1..=n)
      .map(|k| Expr::Integer(i128::from(k as i128 == *i0)))
      .collect(),
    Expr::List(probs) if probs.len() == n => probs.iter().cloned().collect(),
    _ => return None,
  };
  Some((p0, dargs[1].clone(), n))
}

/// Boole-sum Σ p_k Boole[lhs_k], skipping zero-probability terms.
fn boole_sum(probs: &[Expr], term_lhs: impl Fn(usize) -> (Expr, Expr)) -> Expr {
  let mut terms: Vec<Expr> = Vec::new();
  for (k, p) in probs.iter().enumerate() {
    if matches!(p, Expr::Integer(0)) {
      continue;
    }
    let (l, r) = term_lhs(k + 1);
    let boole = call("Boole", vec![comparison(l, ComparisonOp::Equal, r)]);
    terms.push(if matches!(p, Expr::Integer(1)) {
      boole
    } else {
      times2(p.clone(), boole)
    });
  }
  match terms.len() {
    0 => int(0),
    1 => terms.into_iter().next().unwrap(),
    _ => plus(terms),
  }
}

/// PDF[DiscreteMarkovProcess[...][t], x] = Σ (p0.m^t)_k Boole[k == x].
fn dmp_step_pdf(
  dargs: &[Expr],
  t: &Expr,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Some((p0, m, _)) = dmp_parts(dargs) else {
    return Ok(None);
  };
  let Expr::Integer(steps) = t else {
    return Ok(None);
  };
  if *steps < 0 {
    return Ok(None);
  }
  let probs_expr = if *steps == 0 {
    Expr::List(p0.into())
  } else {
    eval(&call(
      "Dot",
      vec![
        Expr::List(p0.into()),
        call("MatrixPower", vec![m, int(*steps)]),
      ],
    ))?
  };
  let Expr::List(probs) = &probs_expr else {
    return Ok(None);
  };
  let probs: Vec<Expr> = probs.iter().cloned().collect();
  // wolframscript writes these terms with the state first: Boole[1 == x].
  let sum = boole_sum(&probs, |k| (int(k as i128), x.clone()));
  Ok(Some(eval(&sum)?))
}

/// The stationary distribution π of a DiscreteMarkovProcess (πP = π,
/// Σπ = 1), solved exactly.
fn dmp_stationary(
  dargs: &[Expr],
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  let Some((_, m, n)) = dmp_parts(dargs) else {
    return Ok(None);
  };
  let Expr::List(rows) = &m else {
    return Ok(None);
  };
  // Equations: Σ_i π_i (P[i][j] − δ_ij) = 0 for j < n−1, plus Σ π_i = 1.
  let mut sys_rows: Vec<Expr> = Vec::with_capacity(n);
  for j in 0..n.saturating_sub(1) {
    let mut row: Vec<Expr> = Vec::with_capacity(n);
    for (i, r) in rows.iter().enumerate() {
      let Expr::List(cells) = r else {
        return Ok(None);
      };
      let mut entry = cells[j].clone();
      if i == j {
        entry = plus2(entry, int(-1));
      }
      row.push(eval(&entry)?);
    }
    sys_rows.push(Expr::List(row.into()));
  }
  sys_rows.push(Expr::List(vec![int(1); n].into()));
  let mut rhs: Vec<Expr> = vec![int(0); n];
  rhs[n - 1] = int(1);
  let solved = eval(&call(
    "LinearSolve",
    vec![Expr::List(sys_rows.into()), Expr::List(rhs.into())],
  ))?;
  match solved {
    Expr::List(ref pi) if pi.len() == n => {
      Ok(Some(pi.iter().cloned().collect()))
    }
    _ => Ok(None),
  }
}

/// PDF[StationaryDistribution[DiscreteMarkovProcess[...]], x]: a numeric
/// x gives π_x directly; a symbolic x gives wolframscript's
/// Piecewise[{{Σ π_k Boole[x == k], Inequality[1, LessEqual, x,
/// LessEqual, n]}}, 0] form (the terms here put x first).
fn dmp_stationary_pdf(
  dargs: &[Expr],
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Some(pi) = dmp_stationary(dargs)? else {
    return Ok(None);
  };
  let n = pi.len();
  let sum = boole_sum(&pi, |k| (x.clone(), int(k as i128)));
  let cond = call(
    "Inequality",
    vec![
      int(1),
      id_expr("LessEqual"),
      x.clone(),
      id_expr("LessEqual"),
      int(n as i128),
    ],
  );
  Ok(Some(eval(&piecewise(vec![(sum, cond)], int(0)))?))
}

/// Mean[StationaryDistribution[DiscreteMarkovProcess[...]]] = Σ k π_k.
pub fn dmp_stationary_mean(
  dargs: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let Some(pi) = dmp_stationary(dargs)? else {
    return Ok(None);
  };
  let terms: Vec<Expr> = pi
    .iter()
    .enumerate()
    .map(|(k, p)| times2(int(k as i128 + 1), p.clone()))
    .collect();
  Ok(Some(eval(&plus(terms))?))
}

/// The arguments of WakebyDistribution[α, β, γ, δ, μ], arity 5 (argrx).
fn wakeby_checked(dargs: &[Expr]) -> Option<()> {
  if dargs.len() != 5 {
    let word = if dargs.len() == 1 {
      "argument"
    } else {
      "arguments"
    };
    crate::emit_message(&format!(
      "WakebyDistribution::argrx: WakebyDistribution called with {} {}; 5 arguments are expected.",
      dargs.len(),
      word
    ));
    return None;
  }
  Some(())
}

/// The Wakeby quantile expression
/// m + a (1 - (1-q)^b)/b - g (1 - (1-q)^(-d))/d.
fn wakeby_quantile_body(dargs: &[Expr], q: &Expr) -> Expr {
  let (a, b, g, d, m) = (
    dargs[0].clone(),
    dargs[1].clone(),
    dargs[2].clone(),
    dargs[3].clone(),
    dargs[4].clone(),
  );
  let one_minus_q = plus2(int(1), times2(int(-1), q.clone()));
  let rise = |expo: Expr| {
    plus2(int(1), times2(int(-1), pow2(one_minus_q.clone(), expo)))
  };
  plus2(
    plus2(m, div2(times2(a, rise(b.clone())), b)),
    times2(
      int(-1),
      div2(times2(g, rise(times2(int(-1), d.clone()))), d),
    ),
  )
}

/// Quantile[WakebyDistribution[...], q]: the quantile-defined form,
/// wrapped in ConditionalExpression[Piecewise[...], 0 <= q <= 1] for
/// symbolic q; numeric q evaluates the applicable branch directly.
pub fn wakeby_quantile(
  dargs: &[Expr],
  q: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "Quantile",
      vec![unevaluated("WakebyDistribution", dargs), q.clone()],
    ))
  };
  let Some(()) = wakeby_checked(dargs) else {
    return unevaluated();
  };
  let inf = infinity();
  match try_eval_to_f64(q) {
    Some(qv) if qv > 0.0 && qv < 1.0 => eval(&wakeby_quantile_body(dargs, q)),
    Some(0.0) => eval(&dargs[4].clone()),
    Some(1.0) => Ok(inf),
    Some(_) => unevaluated(),
    None => {
      let body = wakeby_quantile_body(dargs, q);
      let pw = piecewise_with_default(
        vec![
          (
            eval(&body)?,
            comparison3(
              int(0),
              ComparisonOp::Less,
              q.clone(),
              ComparisonOp::Less,
              int(1),
            ),
          ),
          (
            eval(&dargs[4].clone())?,
            comparison(q.clone(), ComparisonOp::LessEqual, int(0)),
          ),
        ],
        inf,
      );
      Ok(call(
        "ConditionalExpression",
        vec![
          pw,
          comparison3(
            int(0),
            ComparisonOp::LessEqual,
            q.clone(),
            ComparisonOp::LessEqual,
            int(1),
          ),
        ],
      ))
    }
  }
}

/// Mean (d < 1) and Variance (d < 1/2) of WakebyDistribution, with
/// Indeterminate outside the existence regions.
fn wakeby_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some(()) = wakeby_checked(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "WakebyDistribution: invalid parameters".into(),
    ));
  };
  let (a, b, g, d, m) = (
    dargs[0].clone(),
    dargs[1].clone(),
    dargs[2].clone(),
    dargs[3].clone(),
    dargs[4].clone(),
  );
  let indet = indeterminate();
  let one_plus_b = plus2(int(1), b.clone());
  let mean_body = plus2(
    plus2(
      div2(a.clone(), one_plus_b.clone()),
      div2(g.clone(), plus2(int(1), times2(int(-1), d.clone()))),
    ),
    m,
  );
  let dm1 = plus2(int(-1), d.clone());
  let var_body = plus2(
    plus2(
      div2(
        pow2(a.clone(), int(2)),
        times2(
          pow2(one_plus_b.clone(), int(2)),
          plus2(int(1), times2(int(2), b.clone())),
        ),
      ),
      times2(
        int(-1),
        div2(
          times(vec![int(2), a, g.clone()]),
          times(vec![
            one_plus_b,
            plus2(plus2(int(1), b), times2(int(-1), d.clone())),
            dm1.clone(),
          ]),
        ),
      ),
    ),
    times2(
      int(-1),
      div2(
        pow2(g, int(2)),
        times2(pow2(dm1, int(2)), plus2(int(-1), times2(int(2), d.clone()))),
      ),
    ),
  );
  if let Some(dv) = try_eval_to_f64(&d) {
    let mean = if dv < 1.0 {
      eval(&mean_body)?
    } else {
      indet.clone()
    };
    let variance = if dv < 0.5 { eval(&var_body)? } else { indet };
    Ok((mean, variance))
  } else {
    let mean = eval(&piecewise_with_default(
      vec![(mean_body, comparison(d.clone(), ComparisonOp::Less, int(1)))],
      indet.clone(),
    ))?;
    let variance = eval(&piecewise_with_default(
      vec![(
        var_body,
        comparison(d, ComparisonOp::Less, div2(int(1), int(2))),
      )],
      indet,
    ))?;
    Ok((mean, variance))
  }
}

/// Mean and Variance of CompoundPoissonDistribution[λ, dist]:
/// λ E[X] and λ E[X²] = λ (Var[X] + E[X]²), delegating to the inner
/// distribution's moments. The PDF has no closed form and stays
/// unevaluated (as in wolframscript).
fn compound_poisson_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let bail = || {
    Err(InterpreterError::EvaluationError(
      "CompoundPoissonDistribution: invalid parameters".into(),
    ))
  };
  if dargs.len() != 2 {
    let word = if dargs.len() == 1 {
      "argument"
    } else {
      "arguments"
    };
    crate::emit_message(&format!(
      "CompoundPoissonDistribution::argr: CompoundPoissonDistribution called with {} {}; 2 arguments are expected.",
      dargs.len(),
      word
    ));
    return bail();
  }
  let num = try_eval_to_f64;
  let dist_call = unevaluated("CompoundPoissonDistribution", dargs);
  if num(&dargs[0]).is_some_and(|v| v <= 0.0) {
    emit_posprm(&unevaluated("CompoundPoissonDistribution", dargs), 1);
    return bail();
  }
  let Expr::FunctionCall {
    name: inner_name,
    args: inner_args,
  } = &dargs[1]
  else {
    // wolframscript's own message template is missing here; it prints
    // the raw fallback, which we replicate verbatim.
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "CompoundPoissonDistribution::univ: -- Message text not found -- ("
          .to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&dargs[1]),
      crate::syntax::MessagePiece::Text(") (".to_string()),
      crate::syntax::MessagePiece::Expr(&dargs[0]),
      crate::syntax::MessagePiece::Text(") (".to_string()),
      crate::syntax::MessagePiece::Expr(&dist_call),
      crate::syntax::MessagePiece::Text(")".to_string()),
    ]));
    return bail();
  };
  if !inner_name.ends_with("Distribution") {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "CompoundPoissonDistribution::univ: -- Message text not found -- ("
          .to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&dargs[1]),
      crate::syntax::MessagePiece::Text(") (".to_string()),
      crate::syntax::MessagePiece::Expr(&dargs[0]),
      crate::syntax::MessagePiece::Text(") (".to_string()),
      crate::syntax::MessagePiece::Expr(&dist_call),
      crate::syntax::MessagePiece::Text(")".to_string()),
    ]));
    return bail();
  }
  // Unknown inner distributions bail silently to an unevaluated echo.
  let (im, iv) = distribution_mean_variance(inner_name, inner_args)?;
  let lam = dargs[0].clone();
  let mean = eval(&times2(lam.clone(), im.clone()))?;
  let variance = eval(&times2(lam, plus2(iv, pow2(im, int(2)))))?;
  Ok((mean, variance))
}

/// The arguments of HoytDistribution[q, ω], arity 2 (argr).
fn hoyt_checked(dargs: &[Expr]) -> Option<()> {
  if dargs.len() != 2 {
    let word = if dargs.len() == 1 {
      "argument"
    } else {
      "arguments"
    };
    crate::emit_message(&format!(
      "HoytDistribution::argr: HoytDistribution called with {} {}; 2 arguments are expected.",
      dargs.len(),
      word
    ));
    return None;
  }
  Some(())
}

/// PDF[HoytDistribution[q, ω], x] =
/// (1+q²) x BesselI[0, (1-q⁴)x²/(4q²ω)] E^(-(1+q²)²x²/(4q²ω))/(q ω)
/// on x > 0.
fn hoyt_pdf(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated =
    |x: Expr| Ok(call("PDF", vec![unevaluated("HoytDistribution", dargs), x]));
  let Some(()) = hoyt_checked(dargs) else {
    return unevaluated(x);
  };
  let (q, w) = (dargs[0].clone(), dargs[1].clone());
  let q2 = pow2(q.clone(), int(2));
  let one_plus_q2 = plus2(int(1), q2.clone());
  let four_q2_w = times(vec![int(4), q2.clone(), w.clone()]);
  let x2 = pow2(x.clone(), int(2));
  let bessel = call(
    "BesselI",
    vec![
      int(0),
      div2(
        times2(
          plus2(int(1), times2(int(-1), pow2(q.clone(), int(4)))),
          x2.clone(),
        ),
        four_q2_w.clone(),
      ),
    ],
  );
  let gaussian = pow2(
    e(),
    times2(
      int(-1),
      div2(times2(pow2(one_plus_q2.clone(), int(2)), x2), four_q2_w),
    ),
  );
  let value = div2(
    times(vec![one_plus_q2, x.clone(), bessel, gaussian]),
    times2(q, w),
  );
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// Mean = Sqrt[2/π] Sqrt[ω/(1+q²)] EllipticE[1-q²] and
/// Variance = ω (1 - 2 EllipticE[1-q²]²/(π (1+q²))).
fn hoyt_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some(()) = hoyt_checked(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "HoytDistribution: invalid parameters".into(),
    ));
  };
  let (q, w) = (dargs[0].clone(), dargs[1].clone());
  let one_plus_q2 = plus2(int(1), pow2(q.clone(), int(2)));
  let elliptic = call(
    "EllipticE",
    vec![plus2(int(1), times2(int(-1), pow2(q, int(2))))],
  );
  let sqrt = |e: Expr| call1("Sqrt", e);
  let mean = times(vec![
    sqrt(div2(int(2), pi())),
    sqrt(div2(w.clone(), one_plus_q2.clone())),
    elliptic.clone(),
  ]);
  let variance = times2(
    w,
    plus2(
      int(1),
      times2(
        int(-1),
        div2(
          times2(int(2), pow2(elliptic, int(2))),
          times2(pi(), one_plus_q2),
        ),
      ),
    ),
  );
  Ok((eval(&mean)?, eval(&variance)?))
}

/// The arguments of VarianceGammaDistribution[λ, α, β, μ], arity 4 (argrx).
fn variance_gamma_checked(dargs: &[Expr]) -> Option<()> {
  if dargs.len() != 4 {
    let word = if dargs.len() == 1 {
      "argument"
    } else {
      "arguments"
    };
    crate::emit_message(&format!(
      "VarianceGammaDistribution::argrx: VarianceGammaDistribution called with {} {}; 4 arguments are expected.",
      dargs.len(),
      word
    ));
    return None;
  }
  Some(())
}

/// PDF[VarianceGammaDistribution[λ, α, β, μ], x]: three branches
/// (x > μ, x < μ, and the finite point value at x == μ for λ > 1/2)
/// with default Infinity; half-integer BesselK collapses for integer λ.
fn variance_gamma_pdf(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("VarianceGammaDistribution", dargs), x],
    ))
  };
  let Some(()) = variance_gamma_checked(dargs) else {
    return unevaluated(x);
  };
  let (l, a, b, m) = (
    dargs[0].clone(),
    dargs[1].clone(),
    dargs[2].clone(),
    dargs[3].clone(),
  );
  let sqrt_pi = call1("Sqrt", pi());
  let gamma_l = gamma(l.clone());
  let half_minus_l = plus2(div2(int(1), int(2)), times2(int(-1), l.clone()));
  let a2b2 = times2(
    plus2(a.clone(), times2(int(-1), b.clone())),
    plus2(a.clone(), b.clone()),
  );
  // Branch value for a signed distance d = ±(x - μ).
  let branch = |d: Expr| -> Expr {
    div2(
      times(vec![
        pow2(int(2), half_minus_l.clone()),
        pow2(a.clone(), half_minus_l.clone()),
        pow2(a2b2.clone(), l.clone()),
        pow2(
          e(),
          times2(b.clone(), plus2(times2(int(-1), m.clone()), x.clone())),
        ),
        pow2(d.clone(), plus2(div2(int(-1), int(2)), l.clone())),
        call(
          "BesselK",
          vec![
            plus2(div2(int(-1), int(2)), l.clone()),
            times2(a.clone(), d),
          ],
        ),
      ]),
      times2(sqrt_pi.clone(), gamma_l.clone()),
    )
  };
  let above = branch(plus2(times2(int(-1), m.clone()), x.clone()));
  let below = branch(plus2(m.clone(), times2(int(-1), x.clone())));
  let point = div2(
    times(vec![
      pow2(a.clone(), plus2(int(1), times2(int(-2), l.clone()))),
      pow2(a2b2, l.clone()),
      gamma(plus2(div2(int(-1), int(2)), l.clone())),
    ]),
    times2(times2(int(2), sqrt_pi), gamma_l),
  );
  let inf = infinity();
  let cond_above = comparison(x.clone(), ComparisonOp::Greater, m.clone());
  let cond_below = comparison(x.clone(), ComparisonOp::Less, m.clone());
  if let Some(lv) = try_eval_to_f64(&l) {
    // The point branch folds into the default when λ is numeric.
    let default = if lv > 0.5 { eval(&point)? } else { inf };
    eval(&piecewise_with_default(
      vec![(eval(&above)?, cond_above), (eval(&below)?, cond_below)],
      default,
    ))
  } else {
    let cond_point = binop(
      BinaryOperator::And,
      comparison(x.clone(), ComparisonOp::Equal, m),
      comparison(l, ComparisonOp::Greater, div2(int(1), int(2))),
    );
    eval(&piecewise_with_default(
      vec![
        (above, cond_above),
        (below, cond_below),
        (point, cond_point),
      ],
      inf,
    ))
  }
}

/// Mean = 2βλ/((α-β)(α+β)) + μ and
/// Variance = 2(α²+β²)λ/((α-β)²(α+β)²).
fn variance_gamma_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some(()) = variance_gamma_checked(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "VarianceGammaDistribution: invalid parameters".into(),
    ));
  };
  let (l, a, b, m) = (
    dargs[0].clone(),
    dargs[1].clone(),
    dargs[2].clone(),
    dargs[3].clone(),
  );
  let amb = plus2(a.clone(), times2(int(-1), b.clone()));
  let apb = plus2(a.clone(), b.clone());
  let mean = plus2(
    div2(
      times(vec![int(2), b.clone(), l.clone()]),
      times2(amb.clone(), apb.clone()),
    ),
    m,
  );
  let variance = div2(
    times(vec![int(2), plus2(pow2(a, int(2)), pow2(b, int(2))), l]),
    times2(pow2(amb, int(2)), pow2(apb, int(2))),
  );
  Ok((eval(&mean)?, eval(&variance)?))
}

/// The arguments of TsallisQGaussianDistribution[μ, β, q], arity 3 (argrx).
fn tsallis_checked(dargs: &[Expr]) -> Option<()> {
  if dargs.len() != 3 {
    let word = if dargs.len() == 1 {
      "argument"
    } else {
      "arguments"
    };
    crate::emit_message(&format!(
      "TsallisQGaussianDistribution::argrx: TsallisQGaussianDistribution called with {} {}; 3 arguments are expected.",
      dargs.len(),
      word
    ));
    return None;
  }
  Some(())
}

/// Shared subtrees of the Tsallis q-Gaussian closed forms.
struct TsallisParts {
  gaussian: Expr,
  branch_wide: Expr,
  branch_compact: Expr,
  compact_arg: Expr,
}

fn tsallis_parts(m: &Expr, b: &Expr, q: &Expr, x: &Expr) -> TsallisParts {
  let sqrt = |e: Expr| call1("Sqrt", e);
  let two_pi = times2(int(2), pi());
  let m_minus_x = plus2(m.clone(), times2(int(-1), x.clone()));
  let qm1 = plus2(int(-1), q.clone());
  let one_mq = plus2(int(1), times2(int(-1), q.clone()));
  // Gaussian branch: 1/(b E^((m-x)^2/(2 b^2)) Sqrt[2 Pi])
  let gaussian = pow2(
    times(vec![
      b.clone(),
      pow2(
        e(),
        div2(
          pow2(m_minus_x.clone(), int(2)),
          times2(int(2), pow2(b.clone(), int(2))),
        ),
      ),
      sqrt(two_pi.clone()),
    ]),
    int(-1),
  );
  // (1 + (-1+q)(m-x)^2/(2 b^2))^((1-q)^-1)
  let core = pow2(
    plus2(
      int(1),
      div2(
        times2(qm1.clone(), pow2(m_minus_x.clone(), int(2))),
        times2(int(2), pow2(b.clone(), int(2))),
      ),
    ),
    pow2(one_mq.clone(), int(-1)),
  );
  // 1 < q < 3 branch
  let branch_wide = div2(
    times(vec![
      sqrt(qm1.clone()),
      core.clone(),
      gamma(pow2(qm1.clone(), int(-1))),
    ]),
    times(vec![
      b.clone(),
      sqrt(two_pi.clone()),
      gamma(div2(
        plus2(int(3), times2(int(-1), q.clone())),
        times2(int(2), qm1.clone()),
      )),
    ]),
  );
  // q < 1 branch
  let branch_compact = div2(
    times(vec![
      sqrt(one_mq.clone()),
      core,
      gamma(plus2(div2(int(3), int(2)), pow2(one_mq.clone(), int(-1)))),
    ]),
    times(vec![
      b.clone(),
      sqrt(two_pi),
      gamma(plus2(int(1), pow2(one_mq.clone(), int(-1)))),
    ]),
  );
  // (Sqrt[(1-q)/b^2] (-m+x))/Sqrt[2]
  let compact_arg = div2(
    times2(
      sqrt(div2(one_mq, pow2(b.clone(), int(2)))),
      plus2(times2(int(-1), m.clone()), x.clone()),
    ),
    sqrt(int(2)),
  );
  TsallisParts {
    gaussian,
    branch_wide,
    branch_compact,
    compact_arg,
  }
}

/// PDF[TsallisQGaussianDistribution[μ, β, q], x]: numeric exact q picks
/// its branch (Gaussian at q == 1, full-support power law for 1 < q < 3,
/// compact support for q < 1); symbolic q keeps the three-branch
/// Piecewise. Float parameters stay unevaluated (wolframscript's float
/// artifacts are not reproducible).
fn tsallis_qgaussian_pdf(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("TsallisQGaussianDistribution", dargs), x],
    ))
  };
  let Some(()) = tsallis_checked(dargs) else {
    return unevaluated(x);
  };
  let (m, b, q) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let parts = tsallis_parts(&m, &b, &q, &x);
  match try_eval_to_f64(&q) {
    Some(1.0) => eval(&parts.gaussian),
    Some(qv) if qv > 1.0 => eval(&parts.branch_wide),
    Some(_) => {
      let cond = comparison3(
        int(-1),
        ComparisonOp::LessEqual,
        eval(&parts.compact_arg)?,
        ComparisonOp::LessEqual,
        int(1),
      );
      eval(&piecewise(
        vec![(eval(&parts.branch_compact)?, cond)],
        int(0),
      ))
    }
    None => {
      let q_eq_1 = comparison(q.clone(), ComparisonOp::Equal, int(1));
      let q_mid = comparison3(
        int(1),
        ComparisonOp::Less,
        q.clone(),
        ComparisonOp::Less,
        int(3),
      );
      let q_low = binop(
        BinaryOperator::And,
        comparison(q.clone(), ComparisonOp::Less, int(1)),
        comparison3(
          int(-1),
          ComparisonOp::LessEqual,
          parts.compact_arg,
          ComparisonOp::LessEqual,
          int(1),
        ),
      );
      eval(&piecewise(
        vec![
          (parts.gaussian, q_eq_1),
          (parts.branch_wide, q_mid),
          (parts.branch_compact, q_low),
        ],
        int(0),
      ))
    }
  }
}

/// CDF[TsallisQGaussianDistribution[μ, β, q], x]: q == 1 uses the Erf
/// closed form; symbolic q keeps the Hypergeometric2F1 template; other
/// numeric q stay unevaluated (wolframscript's per-q hypergeometric
/// collapses are not reproduced).
fn tsallis_qgaussian_cdf(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("TsallisQGaussianDistribution", dargs), x],
    ))
  };
  let Some(()) = tsallis_checked(dargs) else {
    return unevaluated(x);
  };
  let (m, b, q) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let erf_form = div2(
    plus2(
      int(1),
      call(
        "Erf",
        vec![div2(
          plus2(times2(int(-1), m.clone()), x.clone()),
          times2(call1("Sqrt", int(2)), b.clone()),
        )],
      ),
    ),
    int(2),
  );
  match try_eval_to_f64(&q) {
    Some(1.0) => eval(&erf_form),
    Some(_) => unevaluated(x),
    None => unevaluated(x),
  }
}

/// Mean and Variance of TsallisQGaussianDistribution: Mean = μ for
/// q < 2; Variance = 2β²/(5-3q) for q < 5/3, Infinity for
/// 5/3 <= q < 2, Indeterminate otherwise.
fn tsallis_qgaussian_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some(()) = tsallis_checked(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "TsallisQGaussianDistribution: invalid parameters".into(),
    ));
  };
  let (m, b, q) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let indet = indeterminate();
  let inf = infinity();
  let var_core = div2(
    times2(int(2), pow2(b.clone(), int(2))),
    plus2(int(5), times2(int(-3), q.clone())),
  );
  if let Some(qv) = try_eval_to_f64(&q) {
    let mean = if qv < 2.0 { eval(&m)? } else { indet.clone() };
    let variance = if qv < 5.0 / 3.0 {
      eval(&var_core)?
    } else if qv < 2.0 {
      inf
    } else {
      indet
    };
    Ok((mean, variance))
  } else {
    let mean = eval(&piecewise_with_default(
      vec![(m, comparison(q.clone(), ComparisonOp::Less, int(2)))],
      indet.clone(),
    ))?;
    let variance = eval(&piecewise_with_default(
      vec![
        (
          var_core,
          comparison(q.clone(), ComparisonOp::Less, div2(int(5), int(3))),
        ),
        (
          inf,
          comparison3(
            div2(int(5), int(3)),
            ComparisonOp::LessEqual,
            q,
            ComparisonOp::Less,
            int(2),
          ),
        ),
      ],
      indet,
    ))?;
    Ok((mean, variance))
  }
}

/// Arity check for TukeyLambdaDistribution (1 or 3 arguments).
fn tukey_lambda_checked(dargs: &[Expr]) -> Option<()> {
  if dargs.len() == 1 || dargs.len() == 3 {
    return Some(());
  }
  let word = if dargs.len() == 1 {
    "argument"
  } else {
    "arguments"
  };
  crate::emit_message(&format!(
    "TukeyLambdaDistribution::argt: TukeyLambdaDistribution called with {} {}; 1 or 3 arguments are expected.",
    dargs.len(),
    word
  ));
  None
}

/// PDF/CDF of TukeyLambdaDistribution for the λ values wolframscript
/// has closed forms for (0, 1/2, 1, 2, -1, exact or float). Other λ
/// (including the Root-object λ=3 case) stay unevaluated. The 3-arg
/// location-scale form substitutes (x-μ)/σ into the branch values and
/// conditions and divides the PDF Piecewise by σ, as wolframscript does.
fn tukey_lambda_pdf_cdf(
  dargs: &[Expr],
  x: Expr,
  want_pdf: bool,
) -> Result<Expr, InterpreterError> {
  let head = if want_pdf { "PDF" } else { "CDF" };
  let unevaluated = |x: Expr| {
    Ok(call(
      head,
      vec![unevaluated("TukeyLambdaDistribution", dargs), x],
    ))
  };
  let Some(()) = tukey_lambda_checked(dargs) else {
    return unevaluated(x);
  };
  let lam = dargs[0].clone();
  let Some(lv) = try_eval_to_f64(&lam) else {
    return unevaluated(x);
  };
  let scaled = dargs.len() == 3;
  // The variable the closed forms are written in: x or (x - μ)/σ.
  let y: Expr = if scaled {
    eval(&div2(
      plus2(times2(int(-1), dargs[1].clone()), x.clone()),
      dargs[2].clone(),
    ))?
  } else {
    x.clone()
  };
  let sq = |e: &Expr| pow2(e.clone(), int(2));
  let lam2y2 = |lam: &Expr, y: &Expr| times2(sq(lam), sq(y));
  // (value, condition) pairs plus default per λ; None = no closed form.
  let e_neg = |arg: Expr| pow2(e(), times2(int(-1), arg));
  let branches: Option<(Vec<(Expr, Expr)>, Expr)> = if lv == 0.0 {
    // Logistic: full support, no Piecewise.
    let value = if want_pdf {
      if scaled {
        // E^((μ-x)/σ)/(σ (1 + E^((μ-x)/σ))^2)
        let z = eval(&div2(
          plus2(dargs[1].clone(), times2(int(-1), x.clone())),
          dargs[2].clone(),
        ))?;
        div2(
          pow2(e(), z.clone()),
          times2(dargs[2].clone(), sq(&plus2(int(1), pow2(e(), z)))),
        )
      } else {
        times2(
          e_neg(y.clone()),
          pow2(plus2(int(1), e_neg(y.clone())), int(-2)),
        )
      }
    } else {
      pow2(plus2(int(1), e_neg(y.clone())), int(-1))
    };
    return eval(&value);
  } else if lv == 0.5 {
    let c = eval(&lam2y2(&lam, &y))?;
    let cond = comparison3(
      int(-2),
      ComparisonOp::LessEqual,
      y.clone(),
      ComparisonOp::LessEqual,
      int(2),
    );
    if want_pdf {
      let v = div2(
        plus2(int(1), times2(int(-1), c.clone())),
        times2(int(2), call1("Sqrt", plus2(int(2), times2(int(-1), c)))),
      );
      Some((vec![(v, cond)], int(0)))
    } else {
      let inner = plus2(
        int(4),
        times2(
          y.clone(),
          call1("Sqrt", plus2(int(8), times2(int(-1), sq(&y)))),
        ),
      );
      // Float λ folds the 1/8 into a 0.125 prefactor, like wolframscript.
      let v = if matches!(&lam, Expr::Real(_)) {
        times2(Expr::Real(0.125), inner)
      } else {
        div2(inner, int(8))
      };
      let below = comparison(y.clone(), ComparisonOp::Less, int(-2));
      Some((vec![(v, cond), (int(0), below)], int(1)))
    }
  } else if lv == 1.0 || lv == 2.0 {
    // Support bounds stay exact even for float λ (wolframscript shows
    // -1 <= x <= 1 for λ = 1.).
    let half_width = if lv == 1.0 {
      int(1)
    } else {
      div2(int(1), int(2))
    };
    let half_width = eval(&half_width)?;
    let lo = eval(&times2(int(-1), half_width.clone()))?;
    let cond = comparison3(
      lo.clone(),
      ComparisonOp::LessEqual,
      y.clone(),
      ComparisonOp::LessEqual,
      half_width,
    );
    if want_pdf {
      let v = eval(&div2(lam.clone(), int(2)))?;
      Some((vec![(v, cond)], int(0)))
    } else {
      let v = div2(plus2(int(1), times2(lam.clone(), y.clone())), int(2));
      let below = comparison(y.clone(), ComparisonOp::Less, lo);
      Some((vec![(v, cond), (int(0), below)], int(1)))
    }
  } else if lv == -1.0 {
    let cond = comparison(y.clone(), ComparisonOp::NotEqual, int(0));
    if want_pdf {
      let v = div2(
        plus2(
          int(1),
          times2(
            int(-1),
            pow2(call1("Sqrt", plus2(int(1), div2(sq(&y), int(4)))), int(-1)),
          ),
        ),
        sq(&y),
      );
      Some((vec![(v, cond)], div2(int(1), int(8))))
    } else {
      let v = div2(
        plus2(
          plus2(int(-2), y.clone()),
          call1("Sqrt", plus2(int(4), sq(&y))),
        ),
        times2(int(2), y.clone()),
      );
      Some((vec![(v, cond)], div2(int(1), int(2))))
    }
  } else {
    None
  };
  let Some((cases, default)) = branches else {
    return unevaluated(x);
  };
  // Branch values evaluate; conditions keep the substituted variable raw.
  let mut evaled: Vec<(Expr, Expr)> = Vec::new();
  for (v, c) in cases {
    evaled.push((eval(&v)?, c));
  }
  let pw = eval(&piecewise_with_default(
    evaled.into_iter().collect::<Vec<_>>(),
    eval(&default)?,
  ))?;
  if want_pdf && contains_inexact_real(&x) && try_eval_to_f64(&pw).is_some() {
    return crate::functions::math_ast::n_eval(&if scaled {
      div2(pw, dargs[2].clone())
    } else {
      pw
    });
  }
  if want_pdf && scaled {
    Ok(times2(pw, pow2(dargs[2].clone(), int(-1))))
  } else {
    Ok(pw)
  }
}

/// Mean and Variance of TukeyLambdaDistribution: Mean is 0 (or μ) for
/// λ > -1; Variance uses the factorial template
/// (-2 λ!² + 2 (2λ)!)/(λ² (1+2λ)!) for λ > -1/2.
fn tukey_lambda_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some(()) = tukey_lambda_checked(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "TukeyLambdaDistribution: invalid arity".into(),
    ));
  };
  let lam = dargs[0].clone();
  let indet = indeterminate();
  let num = try_eval_to_f64;
  let mu = if dargs.len() == 3 {
    dargs[1].clone()
  } else {
    int(0)
  };
  let var_core = div2(
    plus2(
      times2(int(-2), pow2(factorial(lam.clone()), int(2))),
      times2(int(2), factorial(times2(int(2), lam.clone()))),
    ),
    times2(
      pow2(lam.clone(), int(2)),
      factorial(plus2(int(1), times2(int(2), lam.clone()))),
    ),
  );
  let sigma2 = if dargs.len() == 3 {
    times2(pow2(dargs[2].clone(), int(2)), var_core.clone())
  } else {
    var_core.clone()
  };
  if let Some(lv) = num(&lam) {
    let mean = if lv > -1.0 { eval(&mu)? } else { indet.clone() };
    let variance = if lv == 0.0 {
      // Logistic limit: the factorial template divides by λ².
      let core = div2(pow2(pi(), int(2)), int(3));
      let scaled_core = if dargs.len() == 3 {
        times2(pow2(dargs[2].clone(), int(2)), core)
      } else {
        core
      };
      eval(&scaled_core)?
    } else if lv > -0.5 {
      eval(&sigma2)?
    } else {
      indet
    };
    Ok((mean, variance))
  } else {
    let mean = eval(&piecewise_with_default(
      vec![(mu, comparison(lam.clone(), ComparisonOp::Greater, int(-1)))],
      indet.clone(),
    ))?;
    let variance = eval(&piecewise_with_default(
      vec![(
        sigma2,
        comparison(lam, ComparisonOp::Greater, div2(int(-1), int(2))),
      )],
      indet,
    ))?;
    Ok((mean, variance))
  }
}

/// The arguments of HotellingTSquareDistribution[p, m]; a wrong arity emits
/// argr.
fn hotelling_checked(dargs: &[Expr]) -> Option<()> {
  if dargs.len() != 2 {
    let word = if dargs.len() == 1 {
      "argument"
    } else {
      "arguments"
    };
    crate::emit_message(&format!(
      "HotellingTSquareDistribution::argr: HotellingTSquareDistribution called with {} {}; 2 arguments are expected.",
      dargs.len(),
      word
    ));
    return None;
  }
  Some(())
}

/// PDF[HotellingTSquareDistribution[p, m], x]. Numeric parameters use
/// the collapsed C x^(p/2-1) ((m+x)^-1)^((1+m)/2) form wolframscript
/// produces; symbolic parameters keep the Beta template.
fn pdf_hotelling(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("HotellingTSquareDistribution", dargs), x],
    ))
  };
  let Some(()) = hotelling_checked(dargs) else {
    return unevaluated(x);
  };
  let (pp, m) = (dargs[0].clone(), dargs[1].clone());
  let num = try_eval_to_f64;
  let half = |e: Expr| div2(e, int(2));
  let beta = call(
    "Beta",
    vec![
      half(pp.clone()),
      half(plus2(plus2(int(1), m.clone()), times2(int(-1), pp.clone()))),
    ],
  );
  let value = if num(&pp).is_some() && num(&m).is_some() {
    // Integer-valued float parameters compute the coefficient exactly
    // and refloat it (5.^2/Beta[1., 2.] must be 50., not 50.00000...2).
    let exactify = |e: &Expr| -> Expr {
      match e {
        Expr::Real(r) if r.fract() == 0.0 && r.abs() < 1e15 => int(*r as i128),
        other => other.clone(),
      }
    };
    let any_float = matches!(&pp, Expr::Real(_)) || matches!(&m, Expr::Real(_));
    let (pe, me) = (exactify(&pp), exactify(&m));
    let coeff_expr = div2(
      pow2(
        me.clone(),
        half(plus2(
          plus2(int(1), me.clone()),
          times2(int(-1), pe.clone()),
        )),
      ),
      call(
        "Beta",
        vec![
          half(pe.clone()),
          half(plus2(plus2(int(1), me.clone()), times2(int(-1), pe))),
        ],
      ),
    );
    let coeff_exact = eval(&coeff_expr)?;
    let coeff = if any_float
      && !matches!(&coeff_exact, Expr::Real(_))
      && let Some(v) = num(&coeff_exact)
    {
      Expr::Real(v)
    } else if any_float {
      coeff_exact
    } else {
      eval(&div2(
        pow2(
          m.clone(),
          half(plus2(plus2(int(1), m.clone()), times2(int(-1), pp.clone()))),
        ),
        beta,
      ))?
    };
    let expo = eval(&plus2(half(pp.clone()), int(-1)))?;
    let tail = pow2(
      pow2(plus2(m.clone(), x.clone()), int(-1)),
      half(plus2(int(1), m.clone())),
    );
    let is_zero = num(&expo).is_some_and(|v| v == 0.0);
    if is_zero {
      times2(coeff, tail)
    } else {
      times(vec![coeff, pow2(x.clone(), expo), tail])
    }
  } else {
    div2(
      times2(
        pow2(div2(x.clone(), m.clone()), half(pp.clone())),
        pow2(
          div2(m.clone(), plus2(m.clone(), x.clone())),
          half(plus2(int(1), m.clone())),
        ),
      ),
      times2(x.clone(), beta),
    )
  };
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[HotellingTSquareDistribution[p, m], x] via the BetaRegularized
/// template (which expands itself for a == 1 or b == 1).
fn cdf_hotelling(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("HotellingTSquareDistribution", dargs), x],
    ))
  };
  let Some(()) = hotelling_checked(dargs) else {
    return unevaluated(x);
  };
  let (pp, m) = (dargs[0].clone(), dargs[1].clone());
  let half = |e: Expr| div2(e, int(2));
  let k = plus2(plus2(int(1), m.clone()), times2(int(-1), pp.clone()));
  let z = div2(
    times2(k.clone(), x.clone()),
    times2(
      m.clone(),
      plus2(k.clone(), div2(times2(k.clone(), x.clone()), m.clone())),
    ),
  );
  let value = call("BetaRegularized", vec![z, half(pp), half(k)]);
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// Mean and Variance of HotellingTSquareDistribution as conditional
/// Piecewise expressions (Indeterminate outside the existence region).
fn hotelling_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some(()) = hotelling_checked(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "HotellingTSquareDistribution: invalid parameters".into(),
    ));
  };
  let (pp, m) = (dargs[0].clone(), dargs[1].clone());
  let indet = indeterminate();
  let num = try_eval_to_f64;
  let numeric = num(&pp).zip(num(&m));
  // Mean: (m p)/(-1 + m - p) when -1 + m - p > 0. For numeric
  // parameters the condition is decided up front so a dead branch never
  // evaluates (avoiding spurious Power::infy at the boundary).
  let dof = plus2(plus2(int(-1), m.clone()), times2(int(-1), pp.clone()));
  let mean_value = div2(times2(m.clone(), pp.clone()), dof.clone());
  let mean = match numeric {
    Some((pv, mv)) => {
      if mv - pv - 1.0 > 0.0 {
        eval(&mean_value)?
      } else {
        indet.clone()
      }
    }
    None => eval(&piecewise_with_default(
      vec![(mean_value, comparison(dof, ComparisonOp::Greater, int(0)))],
      indet.clone(),
    ))?,
  };
  // Variance: 2 (-1+m) m^2 p / ((-3+m-p)(1-m+p)^2) when m > 3 + p.
  let var_num = times(vec![
    int(2),
    plus2(int(-1), m.clone()),
    pow2(m.clone(), int(2)),
    pp.clone(),
  ]);
  let var_den = times2(
    plus2(plus2(int(-3), m.clone()), times2(int(-1), pp.clone())),
    pow2(
      plus2(plus2(int(1), times2(int(-1), m.clone())), pp.clone()),
      int(2),
    ),
  );
  let var_value = div2(var_num, var_den);
  let variance = match numeric {
    Some((pv, mv)) => {
      if mv > 3.0 + pv {
        eval(&var_value)?
      } else {
        indet
      }
    }
    None => eval(&piecewise_with_default(
      vec![(
        var_value,
        comparison(m, ComparisonOp::Greater, plus2(int(3), pp)),
      )],
      indet,
    ))?,
  };
  Ok((mean, variance))
}

/// Piecewise with an explicit default value.
fn piecewise_with_default(cases: Vec<(Expr, Expr)>, default: Expr) -> Expr {
  let pairs: Vec<Expr> = cases
    .into_iter()
    .map(|(v, c)| Expr::List(vec![v, c].into()))
    .collect();
  call("Piecewise", vec![Expr::List(pairs.into()), default])
}

/// The arguments of BeniniDistribution[α, β, σ]; a wrong arity emits argrx.
fn benini_checked(dargs: &[Expr]) -> Option<()> {
  if dargs.len() != 3 {
    let word = if dargs.len() == 1 {
      "argument"
    } else {
      "arguments"
    };
    crate::emit_message(&format!(
      "BeniniDistribution::argrx: BeniniDistribution called with {} {}; 3 arguments are expected.",
      dargs.len(),
      word
    ));
    return None;
  }
  Some(())
}

/// Log[x/σ], the building block of the Benini closed forms.
fn benini_log(x: &Expr, sigma: &Expr) -> Expr {
  call1("Log", div2(x.clone(), sigma.clone()))
}

/// PDF[BeniniDistribution[α, β, σ], x]. Numeric α uses the split form
/// σ^α x^(-α) (2/x + ...) E^(-β Log²) wolframscript shows; symbolic α
/// keeps the whole exponential E^(-α Log - β Log²).
fn pdf_benini(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("BeniniDistribution", dargs), x],
    ))
  };
  let Some(()) = benini_checked(dargs) else {
    return unevaluated(x);
  };
  let (a, b, sg) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let lg = benini_log(&x, &sg);
  let hazard = plus2(
    times2(a.clone(), pow2(x.clone(), int(-1))),
    times2(
      times2(times2(int(2), b.clone()), lg.clone()),
      pow2(x.clone(), int(-1)),
    ),
  );
  let quad = pow2(
    e(),
    times2(times2(int(-1), b.clone()), pow2(lg.clone(), int(2))),
  );
  let value = if try_eval_to_f64(&a).is_some() {
    times(vec![
      pow2(sg.clone(), a.clone()),
      hazard,
      quad,
      pow2(x.clone(), times2(int(-1), a)),
    ])
  } else {
    times2(
      pow2(
        e(),
        plus2(
          times2(times2(int(-1), a), lg.clone()),
          times2(times2(int(-1), b), pow2(lg, int(2))),
        ),
      ),
      hazard,
    )
  };
  let cond = comparison(x, ComparisonOp::GreaterEqual, sg);
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[BeniniDistribution[α, β, σ], x] = 1 - σ^α x^(-α) E^(-β Log²)
/// (numeric α) or 1 - E^(-α Log - β Log²) (symbolic α).
fn cdf_benini(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("BeniniDistribution", dargs), x],
    ))
  };
  let Some(()) = benini_checked(dargs) else {
    return unevaluated(x);
  };
  let (a, b, sg) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let lg = benini_log(&x, &sg);
  let survival = if try_eval_to_f64(&a).is_some() {
    times(vec![
      pow2(sg.clone(), a.clone()),
      pow2(
        e(),
        times2(times2(int(-1), b.clone()), pow2(lg.clone(), int(2))),
      ),
      pow2(x.clone(), times2(int(-1), a)),
    ])
  } else {
    pow2(
      e(),
      plus2(
        times2(times2(int(-1), a), lg.clone()),
        times2(times2(int(-1), b), pow2(lg, int(2))),
      ),
    )
  };
  let value = plus2(int(1), times2(int(-1), survival));
  let cond = comparison(x, ComparisonOp::GreaterEqual, sg);
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// Mean and Variance of BeniniDistribution in wolframscript's Erfc
/// template shapes.
fn benini_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some(()) = benini_checked(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "BeniniDistribution: invalid parameters".into(),
    ));
  };
  let (a, b, sg) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let sqrt_pi = call1("Sqrt", pi());
  let sqrt_b = call1("Sqrt", b.clone());
  // Shared pieces for shift k: E^((-k+a)^2/(4β)) and Erfc[(-k+a)/(2√β)].
  let shifted = |k: i128, denom_scale: i128| -> (Expr, Expr) {
    let base = plus2(int(-k), a.clone());
    let expo = pow2(
      e(),
      div2(
        pow2(base.clone(), int(2)),
        times2(int(denom_scale), b.clone()),
      ),
    );
    let erfc = call("Erfc", vec![div2(base, times2(int(2), sqrt_b.clone()))]);
    (expo, erfc)
  };
  let (e1, erfc1) = shifted(1, 4);
  let mean = plus2(
    sg.clone(),
    div2(
      times(vec![e1.clone(), sqrt_pi.clone(), sg.clone(), erfc1.clone()]),
      times2(int(2), sqrt_b.clone()),
    ),
  );
  let (e2, erfc2) = shifted(2, 4);
  let (e1w, _) = shifted(1, 2);
  let t1 = times(vec![int(4), sqrt_b.clone(), e2, erfc2]);
  let t2 = times(vec![int(-4), sqrt_b, e1, erfc1.clone()]);
  let t3 = times(vec![int(-1), e1w, sqrt_pi.clone(), pow2(erfc1, int(2))]);
  let variance = div2(
    times(vec![sqrt_pi, pow2(sg, int(2)), plus(vec![t1, t2, t3])]),
    times2(int(4), b),
  );
  Ok((eval(&mean)?, eval(&variance)?))
}

/// Validation for VonMisesDistribution[μ, κ]: emits argr when the
/// argument count is off and nnegprm when κ is a negative number (all
/// from consuming functions; the constructor echoes silently).
fn vonmises_checked(dargs: &[Expr]) -> Option<()> {
  if dargs.len() != 2 {
    let word = if dargs.len() == 1 {
      "argument"
    } else {
      "arguments"
    };
    crate::emit_message(&format!(
      "VonMisesDistribution::argr: VonMisesDistribution called with {} {}; 2 arguments are expected.",
      dargs.len(),
      word
    ));
    return None;
  }
  let num = try_eval_to_f64;
  if num(&dargs[1]).is_some_and(|v| v < 0.0) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "VonMisesDistribution::nnegprm: Parameter ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&dargs[1]),
      crate::syntax::MessagePiece::Text(" at position 2 in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated(
        "VonMisesDistribution",
        dargs,
      )),
      crate::syntax::MessagePiece::Text(
        " is expected to be non-negative.".to_string(),
      ),
    ]));
    return None;
  }
  Some(())
}

/// PDF[VonMisesDistribution[μ, κ], x] =
/// Piecewise[{{E^(κ Cos[μ - x])/(2 π BesselI[0, κ]), μ-π <= x <= μ+π}}, 0].
/// CDF has no closed form and stays unevaluated, as in wolframscript.
fn pdf_vonmises(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("VonMisesDistribution", dargs), x],
    ))
  };
  let Some(()) = vonmises_checked(dargs) else {
    return unevaluated(x);
  };
  let (m, k) = (dargs[0].clone(), dargs[1].clone());
  let pi = pi();
  let cos = call1("Cos", plus2(m.clone(), times2(int(-1), x.clone())));
  let bessel = call("BesselI", vec![int(0), k.clone()]);
  let value = times2(
    pow2(e(), times2(k, cos)),
    pow2(times(vec![int(2), pi.clone(), bessel]), int(-1)),
  );
  let cond = comparison3(
    minus2(m.clone(), pi.clone()),
    ComparisonOp::LessEqual,
    x,
    ComparisonOp::LessEqual,
    plus2(m, pi),
  );
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// Validated HyperexponentialDistribution arguments (probs, rates).
/// Emits eqln / vprobprm / vrpos (in that order) and returns None on
/// failure; non-list shapes fail silently. The probability sum check
/// only applies when every weight is numeric, with a 1-ULP style
/// tolerance for floats (wolframscript accepts 0.3 + 0.7).
fn hyperexponential_checked(dargs: &[Expr]) -> Option<(Vec<Expr>, Vec<Expr>)> {
  let [Expr::List(probs), Expr::List(rates)] = dargs else {
    return None;
  };
  use crate::syntax::MessagePiece::{Expr as E, Text as T};
  let dist = unevaluated("HyperexponentialDistribution", dargs);
  let emit = |pieces: &[crate::syntax::MessagePiece]| {
    crate::emit_message(&crate::syntax::format_message_pieces(pieces));
  };
  if probs.len() != rates.len() {
    emit(&[
      T("HyperexponentialDistribution::eqln: The values ".into()),
      E(&dargs[0]),
      T(" and ".into()),
      E(&dargs[1]),
      T(" at positions 1 and 2 in ".into()),
      E(&dist),
      T(" are expected to have the same length.".into()),
    ]);
    return None;
  }
  let num = try_eval_to_f64;
  let vals: Vec<Option<f64>> = probs.iter().map(&num).collect();
  let negative = vals.iter().any(|v| v.is_some_and(|v| v < 0.0));
  let bad_sum = vals.iter().all(std::option::Option::is_some)
    && (vals.iter().map(|v| v.unwrap()).sum::<f64>() - 1.0).abs() > 1e-13;
  if negative || bad_sum {
    emit(&[
      T("HyperexponentialDistribution::vprobprm: The value ".into()),
      E(&dargs[0]),
      T(" at position 1 in ".into()),
      E(&dist),
      T(
        " is expected to be a list of non-negative numbers summing to 1."
          .into(),
      ),
    ]);
    return None;
  }
  if rates.iter().any(|r| {
    crate::functions::predicate_ast::is_numeric_q(r)
      && !num(r).is_some_and(|v| v > 0.0)
  }) {
    emit(&[
      T("HyperexponentialDistribution::vrpos: The value ".into()),
      E(&dargs[1]),
      T(" at position 2 in ".into()),
      E(&dist),
      T(" is expected to be a list of positive numbers.".into()),
    ]);
    return None;
  }
  Some((probs.to_vec(), rates.to_vec()))
}

/// Per-rate coefficient sums of the hyperexponential mixture when all
/// rates are numeric: groups repeated rates (coefficients merge) and
/// orders by descending rate. `scale_by_rate` selects PDF (p λ) vs
/// CDF (p) coefficients.
fn hyperexponential_numeric_terms(
  probs: &[Expr],
  rates: &[Expr],
  scale_by_rate: bool,
) -> Option<Vec<(Expr, Expr)>> {
  let num = try_eval_to_f64;
  let vals: Vec<f64> = rates.iter().map(num).collect::<Option<_>>()?;
  let mut groups: Vec<(f64, Expr, Vec<Expr>)> = Vec::new();
  for (i, v) in vals.iter().enumerate() {
    let coeff = if scale_by_rate {
      times2(probs[i].clone(), rates[i].clone())
    } else {
      probs[i].clone()
    };
    match groups.iter_mut().find(|(gv, ..)| gv == v) {
      Some((.., cs)) => cs.push(coeff),
      None => groups.push((*v, rates[i].clone(), vec![coeff])),
    }
  }
  groups.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
  groups
    .into_iter()
    .map(|(_, rate, cs)| {
      let sum = plus(cs);
      eval(&sum).ok().map(|c| (c, rate))
    })
    .collect()
}

/// PDF[HyperexponentialDistribution[{p...}, {λ...}], x]:
/// Piecewise[{{Σ p_i λ_i E^(-λ_i x), x >= 0}}, 0]. Numeric rates merge
/// and sort descending; symbolic rates keep the given order with the
/// (λ p) coefficient shape wolframscript uses.
fn pdf_hyperexponential(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("HyperexponentialDistribution", dargs), x],
    ))
  };
  let Some((probs, rates)) = hyperexponential_checked(dargs) else {
    return unevaluated(x);
  };
  let terms: Vec<Expr> =
    match hyperexponential_numeric_terms(&probs, &rates, true) {
      Some(groups) => groups
        .into_iter()
        .map(|(c, rate)| coxian_exp_term(c, None, &rate, &x))
        .collect(),
      None => probs
        .iter()
        .zip(rates.iter())
        .map(|(p, l)| {
          coxian_exp_term(times2(l.clone(), p.clone()), None, l, &x)
        })
        .collect(),
    };
  let value = plus(terms);
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[HyperexponentialDistribution[{p...}, {λ...}], x]:
/// Piecewise[{{1 - Σ p_i E^(-λ_i x), x >= 0}}, 0].
fn cdf_hyperexponential(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("HyperexponentialDistribution", dargs), x],
    ))
  };
  let Some((probs, rates)) = hyperexponential_checked(dargs) else {
    return unevaluated(x);
  };
  let mut terms: Vec<Expr> = vec![int(1)];
  match hyperexponential_numeric_terms(&probs, &rates, false) {
    Some(groups) => {
      for (c, rate) in groups {
        let neg = eval(&times2(int(-1), c))?;
        terms.push(coxian_exp_term(neg, None, &rate, &x));
      }
    }
    None => {
      for (p, l) in probs.iter().zip(rates.iter()) {
        terms.push(coxian_exp_term(times2(int(-1), p.clone()), None, l, &x));
      }
    }
  }
  let value = plus(terms);
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// Mean = Σ p_i/λ_i and Variance = 2 Σ p_i/λ_i² - Mean², in
/// wolframscript's symbolic shapes.
fn hyperexponential_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some((probs, rates)) = hyperexponential_checked(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "HyperexponentialDistribution: invalid parameters".into(),
    ));
  };
  let term =
    |p: &Expr, l: &Expr, k: i128| times2(p.clone(), pow2(l.clone(), int(k)));
  let mean = plus(
    probs
      .iter()
      .zip(rates.iter())
      .map(|(p, l)| term(p, l, -1))
      .collect::<Vec<_>>(),
  );
  let second = times2(
    int(2),
    plus(
      probs
        .iter()
        .zip(rates.iter())
        .map(|(p, l)| term(p, l, -2))
        .collect::<Vec<_>>(),
    ),
  );
  let variance = plus2(second, times2(int(-1), pow2(mean.clone(), int(2))));
  Ok((eval(&mean)?, eval(&variance)?))
}

/// Validated CoxianDistribution arguments: (alphas, rates) with
/// len(rates) == len(alphas) + 1. Emits wolframscript's eqln2 /
/// vprobprm2 / vrpos messages (in that order) and returns None when a
/// check fails; non-list shapes fail silently.
fn coxian_checked(dargs: &[Expr]) -> Option<(Vec<Expr>, Vec<Expr>)> {
  let [Expr::List(alphas), Expr::List(rates)] = dargs else {
    return None;
  };
  use crate::syntax::MessagePiece::{Expr as E, Text as T};
  let dist = unevaluated("CoxianDistribution", dargs);
  if rates.len() != alphas.len() + 1 {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      T("CoxianDistribution::eqln2: The length of ".to_string()),
      E(&dargs[1]),
      T(" at position 2 should be 1 more than the length of ".to_string()),
      E(&dargs[0]),
      T(" at position 1 in ".to_string()),
      E(&dist),
      T(".".to_string()),
    ]));
    return None;
  }
  let num = try_eval_to_f64;
  if alphas
    .iter()
    .any(|a| num(a).is_some_and(|v| !(0.0..=1.0).contains(&v)))
  {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      T("CoxianDistribution::vprobprm2: The value ".to_string()),
      E(&dargs[0]),
      T(" at position 1 in ".to_string()),
      E(&dist),
      T(
        " is expected to be a list of numbers between 0 and 1, inclusive."
          .to_string(),
      ),
    ]));
    return None;
  }
  if rates.iter().any(|r| {
    crate::functions::predicate_ast::is_numeric_q(r)
      && !num(r).is_some_and(|v| v > 0.0)
  }) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      T("CoxianDistribution::vrpos: The value ".to_string()),
      E(&dargs[1]),
      T(" at position 2 in ".to_string()),
      E(&dist),
      T(" is expected to be a list of positive numbers.".to_string()),
    ]));
    return None;
  }
  Some((alphas.to_vec(), rates.to_vec()))
}

/// Phase-exit weights of a Coxian distribution as unevaluated exprs:
/// w_k = α1···α_{k-1}(1-α_k) for k < m and w_m = α1···α_{m-1}, shaped
/// to reproduce wolframscript's symbolic moment forms.
fn coxian_weights(alphas: &[Expr]) -> Vec<Expr> {
  let m = alphas.len() + 1;
  let one_minus = |a: &Expr| plus2(int(1), times2(int(-1), a.clone()));
  let product = |fs: Vec<Expr>| -> Expr {
    match fs.len() {
      0 => int(1),
      1 => fs.into_iter().next().unwrap(),
      _ => times(fs),
    }
  };
  (1..=m)
    .map(|k| {
      let mut fs: Vec<Expr> = alphas[..k - 1].to_vec();
      if k < m {
        fs.push(one_minus(&alphas[k - 1]));
      }
      product(fs)
    })
    .collect()
}

/// Mean and variance of CoxianDistribution[{α...}, {λ...}] in
/// wolframscript's symbolic shapes: Mean = Σ w_k (1/λ1 + … + 1/λk) and
/// E[X²] uses 2 w_1/λ1² for the first phase.
fn coxian_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some((alphas, rates)) = coxian_checked(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "CoxianDistribution: invalid parameters".into(),
    ));
  };
  let weights = coxian_weights(&alphas);
  let inv_sum = |k: usize| -> Expr {
    if k == 1 {
      pow2(rates[0].clone(), int(-1))
    } else {
      plus(
        rates[..k]
          .iter()
          .map(|r| pow2(r.clone(), int(-1)))
          .collect::<Vec<_>>(),
      )
    }
  };
  let m = rates.len();
  let mean_terms: Vec<Expr> = (1..=m)
    .map(|k| times2(weights[k - 1].clone(), inv_sum(k)))
    .collect();
  let mean = plus(mean_terms.clone());
  let e2_terms: Vec<Expr> = (1..=m)
    .map(|k| {
      if k == 1 {
        times2(
          times2(int(2), weights[0].clone()),
          pow2(rates[0].clone(), int(-2)),
        )
      } else {
        let mut parts: Vec<Expr> = rates[..k]
          .iter()
          .map(|r| pow2(r.clone(), int(-2)))
          .collect();
        parts.push(pow2(inv_sum(k), int(2)));
        times2(weights[k - 1].clone(), plus(parts))
      }
    })
    .collect();
  let mut var_terms = e2_terms;
  var_terms.push(times2(int(-1), pow2(mean.clone(), int(2))));
  let variance = plus(var_terms);
  Ok((eval(&mean)?, eval(&variance)?))
}

/// True for expressions that evaluate to an exact number (no machine
/// reals anywhere) — the precondition for the Coxian closed forms.
fn coxian_exact(e: &Expr) -> bool {
  fn no_real(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(..) => false,
      Expr::List(items) => items.iter().all(no_real),
      Expr::FunctionCall { args, .. } => args.iter().all(no_real),
      Expr::BinaryOp { left, right, .. } => no_real(left) && no_real(right),
      Expr::UnaryOp { operand, .. } => no_real(operand),
      _ => true,
    }
  }
  no_real(e) && try_eval_to_f64(e).is_some()
}

/// Coxian rate layout for the closed forms: Some(true) if all rates are
/// exact and pairwise distinct, Some(false) if exact and all equal;
/// None otherwise (mixed repetition and symbolic/float rates stay
/// unevaluated like the hypoexponential Erlang gap).
fn coxian_rate_layout(alphas: &[Expr], rates: &[Expr]) -> Option<bool> {
  if !alphas.iter().all(coxian_exact) || !rates.iter().all(coxian_exact) {
    return None;
  }
  let vals: Vec<f64> =
    rates.iter().map(|r| try_eval_to_f64(r).unwrap()).collect();
  let distinct = vals
    .iter()
    .enumerate()
    .all(|(i, v)| vals[..i].iter().all(|w| w != v));
  let equal = vals.iter().all(|v| *v == vals[0]);
  if distinct {
    Some(true)
  } else if equal {
    Some(false)
  } else {
    None
  }
}

/// Per-exponential coefficients of the Coxian density/survival for
/// pairwise-distinct rates: pdf = Σ_i λi C_i e^(-λi x) and
/// 1 - CDF = Σ_i D_i e^(-λi x) with D_i = Σ_{k>i} w_k Π_{j≤k, j≠i}
/// λj/(λj - λi); C_i shares the sum but scaled by λi.
fn coxian_distinct_coefficients(
  alphas: &[Expr],
  rates: &[Expr],
) -> Result<Vec<Expr>, InterpreterError> {
  let weights = coxian_weights(alphas);
  let m = rates.len();
  let mut coeffs = Vec::with_capacity(m);
  for i in 0..m {
    let mut sum_terms: Vec<Expr> = Vec::new();
    for (k, w) in weights.iter().enumerate().skip(i) {
      // component k+1 uses rates[0..=k]
      let mut fs: Vec<Expr> = vec![w.clone()];
      for (j, r) in rates[..=k].iter().enumerate() {
        if j == i {
          continue;
        }
        fs.push(div2(r.clone(), minus2(r.clone(), rates[i].clone())));
      }
      sum_terms.push(times(fs));
    }
    coeffs.push(eval(&plus(sum_terms))?);
  }
  Ok(coeffs)
}

/// Exponential factor E^(-λ x) (optionally with an x power in front).
fn coxian_exp_term(
  coeff: Expr,
  xpow: Option<Expr>,
  rate: &Expr,
  x: &Expr,
) -> Expr {
  let e_part = pow2(e(), times2(times2(int(-1), rate.clone()), x.clone()));
  match xpow {
    Some(p) => times2(times2(coeff, p), e_part),
    None => times2(coeff, e_part),
  }
}

/// PDF[CoxianDistribution[...], x] for exact all-distinct or all-equal
/// rates; Piecewise[{{Σ terms, x >= 0}}, 0] with terms in descending
/// rate order (distinct) or ascending x power (equal rates).
fn pdf_coxian(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("CoxianDistribution", dargs), x],
    ))
  };
  let Some((alphas, rates)) = coxian_checked(dargs) else {
    return unevaluated(x);
  };
  let layout = coxian_rate_layout(&alphas, &rates);
  if layout.is_none()
    && alphas.iter().all(coxian_exact)
    && rates.iter().all(coxian_exact)
  {
    // Some rates are the same: the densities of the sums of the first ones,
    // weighted.
    let symbol = id_expr("System`Private`x");
    let terms = coxian_weights(&alphas)
      .into_iter()
      .enumerate()
      .map(|(k, weight)| {
        let density = repeated_rates_density(&rates[..=k], &symbol)?;
        eval(&times2(weight, density))
      })
      .collect::<Result<Vec<_>, InterpreterError>>()?;
    let value =
      crate::syntax::substitute_variable(&plus(terms), "System`Private`x", &x);
    let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
    return eval(&piecewise(vec![(value, cond)], int(0)));
  }
  let Some(distinct) = layout else {
    return unevaluated(x);
  };
  let terms: Vec<Expr> = if distinct {
    let coeffs = coxian_distinct_coefficients(&alphas, &rates)?;
    let mut order: Vec<usize> = (0..rates.len()).collect();
    let val = |i: usize| try_eval_to_f64(&rates[i]).unwrap();
    order.sort_by(|&a, &b| val(b).partial_cmp(&val(a)).unwrap());
    order
      .iter()
      .map(|&i| {
        let c = eval(&times2(coeffs[i].clone(), rates[i].clone()))?;
        Ok(coxian_exp_term(c, None, &rates[i], &x))
      })
      .collect::<Result<_, InterpreterError>>()?
  } else {
    // All-equal rates: Σ_k w_k λ^k x^(k-1) e^(-λ x)/(k-1)!.
    let weights = coxian_weights(&alphas);
    let lam = &rates[0];
    (1..=rates.len())
      .map(|k| {
        let mut fact = int(1);
        for j in 2..k {
          fact = times2(fact, int(j as i128));
        }
        let c = eval(&div2(
          times2(weights[k - 1].clone(), pow2(lam.clone(), int(k as i128))),
          fact,
        ))?;
        let xpow = if k == 1 {
          None
        } else if k == 2 {
          Some(x.clone())
        } else {
          Some(pow2(x.clone(), int((k - 1) as i128)))
        };
        Ok(coxian_exp_term(c, xpow, lam, &x))
      })
      .collect::<Result<_, InterpreterError>>()?
  };
  let value = plus(terms);
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

/// CDF[CoxianDistribution[...], x] for exact all-distinct or all-equal
/// rates. The all-equal form reproduces wolframscript's Piecewise
/// default of 1 (a WS quirk: CDF[..., -1] is 1 there).
fn cdf_coxian(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let uneval = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("CoxianDistribution", dargs), x],
    ))
  };
  let Some((alphas, rates)) = coxian_checked(dargs) else {
    return uneval(x);
  };
  let Some(distinct) = coxian_rate_layout(&alphas, &rates) else {
    return uneval(x);
  };
  let mut terms: Vec<Expr> = vec![int(1)];

  let default = if distinct {
    let coeffs = coxian_distinct_coefficients(&alphas, &rates)?;
    let mut order: Vec<usize> = (0..rates.len()).collect();
    let val = |i: usize| try_eval_to_f64(&rates[i]).unwrap();
    order.sort_by(|&a, &b| val(b).partial_cmp(&val(a)).unwrap());
    for &i in &order {
      let c = eval(&times2(int(-1), coeffs[i].clone()))?;
      terms.push(coxian_exp_term(c, None, &rates[i], &x));
    }
    int(0)
  } else {
    // Survival of the equal-rate mixture: Σ_j (Σ_{k>j} w_k) λ^j x^j
    // e^(-λ x)/j! subtracted from 1.
    let weights = coxian_weights(&alphas);
    let lam = &rates[0];
    let m = rates.len();
    for j in 0..m {
      let mut fact = int(1);
      for f in 2..=j {
        fact = times2(fact, int(f as i128));
      }
      let wsum = unevaluated("Plus", &weights[j..]);
      let c = eval(&times2(
        int(-1),
        div2(times2(wsum, pow2(lam.clone(), int(j as i128))), fact),
      ))?;
      let xpow = if j == 0 {
        None
      } else if j == 1 {
        Some(x.clone())
      } else {
        Some(pow2(x.clone(), int(j as i128)))
      };
      terms.push(coxian_exp_term(c, xpow, lam, &x));
    }
    int(1)
  };
  let value = plus(terms);
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(value, cond)], default))
}

/// The rates of a HypoexponentialDistribution[{λ1, …, λn}]: `None` unless
/// each two of them are known to be the same or known (or taken) to differ.
fn hypoexponential_rates(dargs: &[Expr]) -> Option<Vec<Expr>> {
  match dargs {
    [Expr::List(rates)]
      if !rates.is_empty()
        && rates.iter().all(|r| !matches!(r, Expr::List(_))) =>
    {
      Some(rates.to_vec())
    }
    _ => None,
  }
}

fn same_rate(a: &Expr, b: &Expr) -> bool {
  match (try_eval_to_f64(a), try_eval_to_f64(b)) {
    (Some(x), Some(y)) => x == y,
    _ => expr_to_string(a) == expr_to_string(b),
  }
}

/// The density of a sum of exponential variables of the given rates, some of
/// them the same: over each rate `λ` with multiplicity `r`,
/// `E^(-λ x)` times a polynomial of degree `r - 1`, the residue of
/// `E^(s x) Product[λi/(s + λi)]` at `-λ`.
fn repeated_rates_density(
  rates: &[Expr],
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  let mut groups: Vec<(Expr, usize)> = Vec::new();
  for rate in rates {
    match groups.iter_mut().find(|(r, _)| same_rate(r, rate)) {
      Some(group) => group.1 += 1,
      None => groups.push((rate.clone(), 1)),
    }
  }
  if let [(rate, count)] = groups.as_slice() {
    let k = *count as i128;
    return eval(&div2(
      times(vec![
        pow2(rate.clone(), int(k)),
        pow2(x.clone(), int(k - 1)),
      ]),
      times(vec![
        eval(&factorial(int(k - 1)))?,
        pow2(e(), times2(rate.clone(), x.clone())),
      ]),
    ));
  }
  let slowest = groups
    .iter()
    .map(|(r, _)| r.clone())
    .max_by(|a, b| {
      try_eval_to_f64(a)
        .partial_cmp(&try_eval_to_f64(b))
        .unwrap_or(std::cmp::Ordering::Equal)
    })
    .unwrap_or(int(0));
  let mut terms: Vec<Expr> = Vec::new();
  for (i, (rate, order)) in groups.iter().enumerate() {
    // The coefficients of `Product[(λj/(u + λj - λ))^rj]` in powers of `u`.
    let mut series: Vec<Expr> = vec![int(1)];
    series.resize(*order, int(0));
    for (j, (other, count)) in groups.iter().enumerate() {
      if i == j {
        continue;
      }
      let distance = minus2(other.clone(), rate.clone());
      for _ in 0..*count {
        // Divide by `(distance + u)/other`.
        let mut quotient: Vec<Expr> = Vec::with_capacity(*order);
        for c in &series {
          let scaled = times2(other.clone(), c.clone());
          let rest = match quotient.last() {
            Some(previous) => minus2(scaled, previous.clone()),
            None => scaled,
          };
          quotient.push(eval(&div2(rest, distance.clone()))?);
        }
        series = quotient;
      }
    }
    for (k, c) in series.into_iter().enumerate() {
      let power = (*order - 1 - k) as i128;
      terms.push(times(vec![
        c,
        pow2(rate.clone(), int(*order as i128)),
        div2(pow2(x.clone(), int(power)), factorial(int(power))),
        pow2(
          e(),
          times2(minus2(slowest.clone(), rate.clone()), x.clone()),
        ),
      ]));
    }
  }
  let combined = eval(&call1("Factor", plus(terms)))?;
  eval(&div2(combined, pow2(e(), times2(slowest, x.clone()))))
}

/// The distinct-rate mixture coefficients c_i = Π_{j≠i} λj/(λj − λi),
/// as exact expressions.
fn hypoexponential_coefficients(
  rates: &[Expr],
) -> Result<Vec<Expr>, InterpreterError> {
  let mut coeffs = Vec::with_capacity(rates.len());
  for i in 0..rates.len() {
    let mut num: Vec<Expr> = Vec::new();
    let mut den: Vec<Expr> = Vec::new();
    for j in 0..rates.len() {
      if j == i {
        continue;
      }
      num.push(rates[j].clone());
      den.push(minus2(rates[j].clone(), rates[i].clone()));
    }
    let product = |fs: Vec<Expr>| -> Expr {
      match fs.len() {
        0 => int(1),
        1 => fs.into_iter().next().unwrap(),
        _ => times(fs),
      }
    };
    // (The numbers among the differences go into the numerator, so that
    // their sign turns none of the others around.)
    let den = den
      .iter()
      .map(eval)
      .collect::<Result<Vec<Expr>, InterpreterError>>()?;
    let (numbers, differences): (Vec<Expr>, Vec<Expr>) = den
      .into_iter()
      .partition(crate::functions::predicate_ast::is_numeric_q);
    let above = eval(&div2(product(num), product(numbers)))?;
    coeffs.push(eval(&div2(above, product(differences)))?);
  }
  Ok(coeffs)
}

/// `Quantile[HypoexponentialDistribution[{n1, …}], q]` for distinct positive
/// integer rates: with `w = E^x` the survival function `Σ c_i w^-n_i` is
/// `1 - q`, whose root above 1 is the quantile's exponential.
pub(crate) fn hypoexponential_quantile(
  dargs: &[Expr],
  q: &Expr,
) -> Option<Expr> {
  if let Expr::Real(level) = q
    && *level > 0.0
    && *level < 1.0
  {
    let exact = eval(&call("Rationalize", vec![q.clone(), int(0)])).ok()?;
    return eval(&call1("N", hypoexponential_quantile(dargs, &exact)?)).ok();
  }
  let rates = hypoexponential_rates(dargs)?;
  let whole: Vec<i128> = rates
    .iter()
    .map(|r| match r {
      Expr::Integer(n @ 1..=64) => Some(*n),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let distinct: std::collections::HashSet<&i128> = whole.iter().collect();
  let inside = try_eval_to_f64(q).is_some_and(|q| q > 0.0 && q < 1.0);
  if distinct.len() != whole.len()
    || !inside
    || crate::functions::math_ast::expr_to_rational(q).is_none()
  {
    return None;
  }
  if let [rate] = &rates[..] {
    return eval(&div2(
      neg(call1("Log", minus2(int(1), q.clone()))),
      rate.clone(),
    ))
    .ok();
  }
  let highest = *whole.iter().max()?;
  let w = id_expr("Hypoexponential$w");
  let mut terms = vec![times2(
    minus2(int(1), q.clone()),
    pow2(w.clone(), int(highest)),
  )];
  for (c, n) in hypoexponential_coefficients(&rates)
    .ok()?
    .iter()
    .zip(&whole)
  {
    terms.push(times(vec![
      int(-1),
      c.clone(),
      pow2(w.clone(), int(highest - n)),
    ]));
  }
  let polynomial =
    eval(&call1("Numerator", call1("Together", plus(terms)))).ok()?;
  let equation = comparison(polynomial, ComparisonOp::Equal, int(0));
  let above = comparison(w.clone(), ComparisonOp::Greater, int(1));
  let found = crate::quietly(|| {
    eval(&call(
      "Solve",
      vec![call("And", vec![equation, above]), w, id_expr("Reals")],
    ))
  })
  .ok()?;
  let Expr::List(solutions) = &found else {
    return None;
  };
  let [Expr::List(rules)] = &solutions[..] else {
    return None;
  };
  let (_, root, _) = crate::functions::expr_form::rule_parts(rules.first()?)?;
  eval(&call1("Log", root.clone())).ok()
}

/// PDF[HypoexponentialDistribution[{λ1, …}], x]: for distinct rates
/// Piecewise[{{Σ c_i λ_i E^(-λ_i x), x > 0}}, 0].
fn pdf_hypoexponential(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let Some(rates) = hypoexponential_rates(dargs) else {
    return Ok(call(
      "PDF",
      vec![unevaluated("HypoexponentialDistribution", dargs), x],
    ));
  };
  let value = if has_repeated_rate(&rates) {
    let symbol = id_expr("System`Private`x");
    let density = repeated_rates_density(&rates, &symbol)?;
    crate::syntax::substitute_variable(&density, "System`Private`x", &x)
  } else {
    let coeffs = hypoexponential_coefficients(&rates)?;
    plus(
      rates
        .iter()
        .zip(coeffs.iter())
        .map(|(rate, c)| {
          times2(
            times2(c.clone(), rate.clone()),
            pow2(e(), times2(times2(int(-1), rate.clone()), x.clone())),
          )
        })
        .collect(),
    )
  };
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(value, cond)], int(0)))
}

fn has_repeated_rate(rates: &[Expr]) -> bool {
  rates
    .iter()
    .enumerate()
    .any(|(i, a)| rates[..i].iter().any(|b| same_rate(a, b)))
}

/// CDF[HypoexponentialDistribution[{λ1, …}], x]: for distinct rates
/// Piecewise[{{1 - Σ c_i E^(-λ_i x), x > 0}}, 0], and otherwise 1 less the
/// densities of the sums of the first variables, each over its last rate.
fn cdf_hypoexponential(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let Some(rates) = hypoexponential_rates(dargs) else {
    return Ok(call(
      "CDF",
      vec![unevaluated("HypoexponentialDistribution", dargs), x],
    ));
  };
  let mut terms: Vec<Expr> = vec![int(1)];
  if has_repeated_rate(&rates) {
    let symbol = id_expr("System`Private`x");
    for k in 1..=rates.len() {
      let density = repeated_rates_density(&rates[..k], &symbol)?;
      let term = eval(&div2(density, neg(rates[k - 1].clone())))?;
      terms.push(crate::syntax::substitute_variable(
        &term,
        "System`Private`x",
        &x,
      ));
    }
  } else {
    let coeffs = hypoexponential_coefficients(&rates)?;
    for (rate, c) in rates.iter().zip(coeffs.iter()) {
      terms.push(times2(
        times2(int(-1), c.clone()),
        pow2(e(), times2(times2(int(-1), rate.clone()), x.clone())),
      ));
    }
  }
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(plus(terms), cond)], int(0)))
}

/// Parses `NegativeMultinomialDistribution[n, {p1, …, pk}]` arguments into
/// `(n, probs)`.
fn negative_multinomial_params(
  dargs: &[Expr],
) -> Result<(Expr, crate::ExprList), InterpreterError> {
  match dargs {
    [n, Expr::List(probs)] if !probs.is_empty() => {
      Ok((n.clone(), probs.clone()))
    }
    _ => Err(InterpreterError::EvaluationError(
      "NegativeMultinomialDistribution expects a parameter n and a list of failure probabilities".into(),
    )),
  }
}

/// The complement `1 - p1 - … - pk` of the failure probabilities, grouped as
/// `1 - (p1 + … + pk)` so machine-precision parameters fold in
/// wolframscript's order (1 - (0.2 + 0.4) ≠ 1 - 0.2 - 0.4 in f64).
fn negative_multinomial_success(probs: &[Expr]) -> Expr {
  let mut sum = probs[0].clone();
  for p in probs.iter().skip(1) {
    sum = plus2(sum, p.clone());
  }
  minus2(int(1), sum)
}

/// PDF[NegativeMultinomialDistribution[n, {p1, ..., pk}], {x1, ..., xk}]
/// = (1 - p1 - ... - pk)^n * p1^x1 * ... * pk^xk
///   * Pochhammer[n, x1 + ... + xk] / (x1! * ... * xk!)
///     when all xi >= 0
///     = 0 otherwise
fn pdf_negative_multinomial(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("NegativeMultinomialDistribution", dargs), x],
    ))
  };
  let (n, probs) = negative_multinomial_params(dargs)?;
  let xs = match &x {
    Expr::List(items) if items.len() == probs.len() => items.clone(),
    _ => {
      // A point of the wrong shape stays unevaluated, as in wolframscript.
      return unevaluated(x);
    }
  };
  if any_concrete_non_integer(&xs) {
    return Ok(int(0));
  }

  // Numerator: (1 - Σp)^n * p1^x1 * ... * pk^xk * Pochhammer[n, Σx]
  let mut numer = pow2(negative_multinomial_success(&probs), n.clone());
  for (p, xi) in probs.iter().zip(xs.iter()) {
    numer = times2(numer, pow2(p.clone(), xi.clone()));
  }
  let mut sum_xs = xs[0].clone();
  for xi in xs.iter().skip(1) {
    sum_xs = plus2(sum_xs, xi.clone());
  }
  numer = times2(numer, call("Pochhammer", vec![n, sum_xs]));

  // Denominator: x1! * ... * xk!
  let mut denom = factorial(xs[0].clone());
  for xi in xs.iter().skip(1) {
    denom = times2(denom, factorial(xi.clone()));
  }
  let pdf_val = div2(numer, denom);

  // Support: all xi >= 0.
  let conditions: Vec<Expr> = xs
    .iter()
    .map(|xi| comparison(xi.clone(), ComparisonOp::GreaterEqual, int(0)))
    .collect();
  let combined_cond = if conditions.len() == 1 {
    conditions.into_iter().next().unwrap()
  } else {
    call("And", conditions)
  };

  eval(&piecewise(vec![(pdf_val, combined_cond)], int(0)))
}

/// CDF[NegativeMultinomialDistribution[n, {p1, ..., pk}], {x1, ..., xk}]
/// for a fully numeric distribution and point: the finite sum of the PDF
/// over the integer grid 0 <= i_j <= Floor[x_j]. Symbolic arguments stay
/// unevaluated (wolframscript's combined closed form for symbolic n is a
/// canonicalization rabbit hole).
fn cdf_negative_multinomial(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("NegativeMultinomialDistribution", dargs), x],
    ))
  };
  let Ok((n, probs)) = negative_multinomial_params(dargs) else {
    return unevaluated(x);
  };
  if expr_to_num(&n).is_none() || probs.iter().any(|p| expr_to_num(p).is_none())
  {
    return unevaluated(x);
  }
  let Expr::List(xs) = &x else {
    return unevaluated(x);
  };
  if xs.len() != probs.len() {
    return unevaluated(x);
  }
  let mut bounds: Vec<i64> = Vec::with_capacity(xs.len());
  for xi in xs {
    let Some(v) = expr_to_num(xi) else {
      return unevaluated(x.clone());
    };
    let f = v.floor();
    if f < 0.0 {
      return Ok(int(0));
    }
    bounds.push(f as i64);
  }

  // Row-major walk over the grid, accumulating PDF terms.
  let mut point = vec![0i64; bounds.len()];
  let mut total: Option<Expr> = None;
  loop {
    let point_expr =
      Expr::List(point.iter().map(|&i| Expr::Integer(i as i128)).collect());
    let term = pdf_negative_multinomial(dargs, point_expr)?;
    total = Some(match total {
      Some(acc) => plus2(acc, term),
      None => term,
    });
    // Advance the mixed-radix counter (last component fastest).
    let mut dim = point.len();
    let mut advanced = false;
    while dim > 0 {
      dim -= 1;
      if point[dim] < bounds[dim] {
        point[dim] += 1;
        advanced = true;
        break;
      }
      point[dim] = 0;
    }
    if !advanced {
      let total = eval(&total.expect("grid is never empty"))?;
      return if crate::syntax::contains_inexact(&x) {
        crate::functions::math_ast::n_eval(&total)
      } else {
        Ok(total)
      };
    }
  }
}

/// PDF[MultivariatePoissonDistribution[μ_0, {μ_1, μ_2}], {x, y}] for the
/// bivariate case. The closed form (Wolfram's choice):
///
///   (-μ_0)^x · μ_2^(y-x) · HypergeometricU[-x, 1-x+y, -μ_1·μ_2/μ_0]
///   ───────────────────────────────────────────────────────────────
///              E^(μ_0+μ_1+μ_2) · x! · y!
///
/// with support x ≥ 0 ∧ y ≥ 0; outside the support the PDF is 0.
fn pdf_multivariate_poisson(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "MultivariatePoissonDistribution expects 2 arguments".into(),
    ));
  }
  let mu0 = dargs[0].clone();
  let (mu1, mu2) = match &dargs[1] {
    Expr::List(items) if items.len() == 2 => {
      (items[0].clone(), items[1].clone())
    }
    // The closed form below is only for the bivariate case; defer
    // higher-dimensional inputs to the unevaluated form by erroring out
    // and letting `pdf_ast` swallow the error… simpler to short-circuit
    // here with an unchanged head.
    _ => {
      return Ok(call(
        "PDF",
        vec![unevaluated("MultivariatePoissonDistribution", dargs), x],
      ));
    }
  };
  let (xv, yv) = match &x {
    Expr::List(items) if items.len() == 2 => {
      (items[0].clone(), items[1].clone())
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "PDF[MultivariatePoissonDistribution[...], x]: x must be a 2-element list"
          .into(),
      ));
    }
  };

  // Pre-evaluate the numeric-parameter subexpressions so the final
  // Piecewise doesn't leak unsimplified literals (`E^(1 + 2 + 3)` etc).
  // The symbolic `x`, `y` are kept intact.
  let neg_mu0 = eval(&times2(int(-1), mu0.clone()))?;
  let neg_mu1_mu2_over_mu0 = eval(&times2(
    int(-1),
    div2(times2(mu1.clone(), mu2.clone()), mu0.clone()),
  ))?;
  let sum_mu_eval = eval(&plus2(plus2(mu0.clone(), mu1.clone()), mu2.clone()))?;

  // Numerator: (-μ_0)^x · μ_2^(y - x) · HypergeometricU[-x, 1 - x + y, -μ_1·μ_2/μ_0]
  let neg_mu0_pow_x = pow2(neg_mu0, xv.clone());
  // Canonicalize `y - x` to its Plus form (`-x + y`) so the final
  // Piecewise matches wolframscript's display.
  let y_minus_x_canon = eval(&minus2(yv.clone(), xv.clone()))?;
  let mu2_pow_y_minus_x = pow2(mu2.clone(), y_minus_x_canon);
  let neg_x = times2(int(-1), xv.clone());
  let one_minus_x_plus_y = plus2(minus2(int(1), xv.clone()), yv.clone());
  let hypergeometric_u = call(
    "HypergeometricU",
    vec![neg_x, one_minus_x_plus_y, neg_mu1_mu2_over_mu0],
  );
  let numerator =
    times2(times2(neg_mu0_pow_x, mu2_pow_y_minus_x), hypergeometric_u);

  // Denominator: E^(μ_0+μ_1+μ_2) · x! · y!
  let exp_sum = pow2(e(), sum_mu_eval);
  let x_fact = factorial(xv.clone());
  let y_fact = factorial(yv.clone());
  let denominator = times2(times2(exp_sum, x_fact), y_fact);

  let pdf_val = div2(numerator, denominator);

  // Condition: x >= 0 && y >= 0.
  let cond = call(
    "And",
    vec![
      comparison(xv, ComparisonOp::GreaterEqual, int(0)),
      comparison(yv, ComparisonOp::GreaterEqual, int(0)),
    ],
  );

  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// Location, scale matrix and degrees of freedom of a multivariate Student
/// distribution.
pub fn multivariate_t_parameters(
  dargs: &[Expr],
) -> Option<(Vec<Expr>, Expr, Expr)> {
  let (location, scale, freedom) = match dargs {
    [scale @ Expr::List(rows), freedom] => {
      (vec![int(0); rows.len()], scale, freedom)
    }
    [Expr::List(location), scale @ Expr::List(rows), freedom]
      if rows.len() == location.len() =>
    {
      (location.to_vec(), scale, freedom)
    }
    _ => return None,
  };
  let Expr::List(rows) = scale else {
    return None;
  };
  (!rows.is_empty()
    && rows
      .iter()
      .all(|r| matches!(r, Expr::List(row) if row.len() == rows.len())))
  .then(|| (location, scale.clone(), freedom.clone()))
}

/// `Gamma[(p + n)/2] (1 + y.S^-1.y/n)^(-(p + n)/2)/(Gamma[n/2] (n Pi)^(p/2)
/// Sqrt[Det[S]])` with `y` the distance from the location.
fn pdf_multivariate_t(
  dargs: &[Expr],
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    Ok(call(
      "PDF",
      vec![unevaluated("MultivariateTDistribution", dargs), x.clone()],
    ))
  };
  let (Some((location, scale, n)), Expr::List(point)) =
    (multivariate_t_parameters(dargs), x)
  else {
    return unevaluated();
  };
  let p = int(location.len() as i128);
  let half = |e: Expr| div2(e, int(2));
  let y = Expr::List(
    point
      .iter()
      .zip(location)
      .map(|(x, m)| eval(&minus2(x.clone(), m)))
      .collect::<Result<Vec<_>, _>>()?
      .into(),
  );
  let inverse = eval(&call1("Inverse", scale.clone()))?;
  let weighted = eval(&call("Dot", vec![inverse, y.clone()]))?;
  let square = eval(&call("Dot", vec![y, weighted]))?;
  let order = plus2(p.clone(), n.clone());
  eval(&times(vec![
    eval(&div2(
      call1("Gamma", half(order.clone())),
      times(vec![
        pow2(n.clone(), half(p.clone())),
        pow2(const_expr("Pi"), half(p)),
        call1("Gamma", half(n.clone())),
        call1("Sqrt", call1("Det", scale)),
      ]),
    ))?,
    pow2(plus2(int(1), div2(square, n)), half(neg1(order))),
  ]))
}

/// The product of `Binomial[mi, xi]` over `Binomial[M, n]` where the counts
/// add up to `n` and none is above its `mi`.
fn pdf_multivariate_hypergeometric(
  dargs: &[Expr],
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  let ([n, Expr::List(sizes)], Expr::List(counts)) = (dargs, x) else {
    return Ok(call(
      "PDF",
      vec![
        unevaluated("MultivariateHypergeometricDistribution", dargs),
        x.clone(),
      ],
    ));
  };
  if counts.iter().any(|c| {
    crate::functions::predicate_ast::is_numeric_q(c)
      && !matches!(c, Expr::Integer(0..))
  }) {
    return Ok(int(0));
  }
  let choose = |m: Expr, k: Expr| call("Binomial", vec![m, k]);
  let chain = |operands: Vec<Expr>, op: ComparisonOp| Expr::Comparison {
    operators: vec![op; operands.len() - 1],
    operands,
  };
  let mut conditions = vec![chain(
    vec![plus(counts.to_vec()), n.clone()],
    ComparisonOp::Equal,
  )];
  // (The least of two numbers is the one bound.)
  let known = |e: &Expr| match e {
    Expr::Integer(k) => Some(*k),
    _ => None,
  };
  let bounds: Option<Vec<i128>> = known(n)
    .and_then(|n| sizes.iter().map(|m| known(m).map(|m| m.min(n))).collect());
  for (i, count) in counts.iter().enumerate() {
    let upper = bounds.as_ref().map_or_else(|| n.clone(), |b| int(b[i]));
    conditions.push(chain(
      vec![int(0), count.clone(), upper],
      ComparisonOp::LessEqual,
    ));
  }
  if bounds.is_none() {
    for (count, size) in counts.iter().zip(sizes) {
      conditions.push(chain(
        vec![count.clone(), size.clone()],
        ComparisonOp::LessEqual,
      ));
    }
  }
  let ways = counts
    .iter()
    .zip(sizes)
    .map(|(x, m)| choose(m.clone(), x.clone()))
    .collect();
  let value =
    eval(&div2(times(ways), choose(plus(sizes.to_vec()), n.clone())))?;
  eval(&piecewise(vec![(value, call("And", conditions))], int(0)))
}

/// `(Mean, Variance)` of `MultivariateHypergeometricDistribution[n, {m1, …}]`
/// with M = Σ mi: the means n mi / M and the variances
/// n mi (M - mi) (M - n) / ((M - 1) M^2). `None` for a malformed spec.
pub fn multivariate_hypergeometric_mean_variance(
  dargs: &[Expr],
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  let [n, Expr::List(counts)] = dargs else {
    return Ok(None);
  };
  if counts.is_empty() {
    return Ok(None);
  }
  let total = plus(counts.to_vec());
  let mut means = Vec::with_capacity(counts.len());
  let mut variances = Vec::with_capacity(counts.len());
  for m in counts {
    means.push(eval(&div2(times2(n.clone(), m.clone()), total.clone()))?);
    let others = plus2(total.clone(), neg(m.clone()));
    variances.push(eval(&div2(
      times(vec![
        n.clone(),
        m.clone(),
        others,
        plus2(total.clone(), neg(n.clone())),
      ]),
      times2(plus2(int(-1), total.clone()), pow2(total.clone(), int(2))),
    ))?);
  }
  Ok(Some((
    Expr::List(means.into()),
    Expr::List(variances.into()),
  )))
}

/// Returns (Mean list, Variance list) for MultinomialDistribution
/// Mean_i = n * p_i, Variance_i = n * p_i * (1 - p_i)
pub fn multinomial_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "MultinomialDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let probs = match &dargs[1] {
    Expr::List(items) => items.clone(),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "MultinomialDistribution: second argument must be a list".into(),
      ));
    }
  };

  let mut means = Vec::new();
  let mut variances = Vec::new();
  for p in &probs {
    let mean_i = times2(n.clone(), p.clone());
    let var_i = times2(times2(n.clone(), p.clone()), minus2(int(1), p.clone()));
    means.push(eval(&mean_i)?);
    variances.push(eval(&var_i)?);
  }

  Ok((Expr::List(means.into()), Expr::List(variances.into())))
}

/// Returns (Mean list, Variance list) for
/// NegativeMultinomialDistribution[n, {p1, …, pk}] with q = 1 - p1 - … - pk:
/// Mean_i = n p_i / q, Variance_i = n p_i (1 - Σ_{j≠i} p_j) / q^2.
pub fn negative_multinomial_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let (n, probs) = negative_multinomial_params(dargs)?;
  let q = negative_multinomial_success(&probs);

  let mut means = Vec::with_capacity(probs.len());
  let mut variances = Vec::with_capacity(probs.len());
  for p in &probs {
    means.push(eval(&div2(times2(n.clone(), p.clone()), q.clone()))?);
    // The numerator factor 1 - Σ_{j≠i} p_j is built as q + p_i: symbolically
    // it cancels to wolframscript's subtracted form, and for machine floats
    // it reproduces wolframscript's fold order (1 - (0.2 + 0.4) + 0.2 differs
    // from 1 - 0.4 in the last bit).
    let others = plus2(q.clone(), p.clone());
    variances.push(eval(&div2(
      times2(times2(n.clone(), p.clone()), others),
      pow2(q.clone(), int(2)),
    ))?);
  }

  Ok((Expr::List(means.into()), Expr::List(variances.into())))
}

/// The skewness or kurtosis of each component of a (negative) multinomial
/// distribution: that of a binomial distribution with `p_i`, or of a negative
/// binomial one with `r_i = 1 - Σ_{j≠i} p_j`.
pub fn multinomial_shape(
  which: &str,
  distribution: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::FunctionCall { name, args } = distribution else {
    return None;
  };
  let [n, Expr::List(probs)] = &args[..] else {
    return None;
  };
  let negative = match name.as_str() {
    "NegativeMultinomialDistribution" => true,
    "MultinomialDistribution" => false,
    _ => return None,
  };
  let root = |e: Expr| call1("Sqrt", e);
  let component = |i: usize| {
    let p = probs[i].clone();
    if negative {
      let mut others = vec![int(1)];
      others.extend(
        probs
          .iter()
          .enumerate()
          .filter(|(j, _)| *j != i)
          .map(|(_, q)| neg(q.clone())),
      );
      let r = plus(others);
      if which == "Skewness" {
        div2(
          times2(r.clone(), plus2(r.clone(), p.clone())),
          root(times(vec![n.clone(), p, pow2(r, int(3))])),
        )
      } else {
        let sum = plus(vec![int(4), div2(p.clone(), r.clone()), div2(r, p)]);
        plus2(int(3), div2(sum, n.clone()))
      }
    } else {
      let q = minus2(int(1), p.clone());
      if which == "Skewness" {
        div2(
          minus2(int(1), times2(int(2), p.clone())),
          root(times(vec![n.clone(), q, p])),
        )
      } else {
        plus2(
          div2(times2(int(3), plus2(int(-2), n.clone())), n.clone()),
          div2(int(1), times(vec![n.clone(), q, p])),
        )
      }
    }
  };
  let parts = (0..probs.len())
    .map(|i| eval(&component(i)))
    .collect::<Result<Vec<_>, _>>();
  Some(parts.map(|p| Expr::List(p.into())))
}

/// Covariance[NegativeMultinomialDistribution[n, {p1, …, pk}]] is the k×k
/// matrix with diagonal n (p_i^2/q^2 + p_i/q) and off-diagonal n p_i p_j / q^2
/// where q = 1 - p1 - … - pk.
pub fn negative_multinomial_covariance(
  dargs: &[Expr],
) -> Result<Expr, InterpreterError> {
  let (n, probs) = negative_multinomial_params(dargs)?;
  let q = negative_multinomial_success(&probs);

  let mut rows = Vec::with_capacity(probs.len());
  for (i, pi) in probs.iter().enumerate() {
    let mut row = Vec::with_capacity(probs.len());
    for (j, pj) in probs.iter().enumerate() {
      let entry = if i == j {
        times2(
          n.clone(),
          plus2(
            div2(pow2(pi.clone(), int(2)), pow2(q.clone(), int(2))),
            div2(pi.clone(), q.clone()),
          ),
        )
      } else {
        div2(
          times2(times2(n.clone(), pi.clone()), pj.clone()),
          pow2(q.clone(), int(2)),
        )
      };
      row.push(eval(&entry)?);
    }
    rows.push(Expr::List(row.into()));
  }
  Ok(Expr::List(rows.into()))
}

/// Returns (Mean matrix, Variance matrix) for
/// WishartMatrixDistribution[ν, Σ]: Mean = ν Σ,
/// Variance_ij = ν (σ_ij^2 + σ_ii σ_jj).
///
/// Validation mirrors wolframscript's moment-time checks (the constructor
/// itself never validates): a non-numeric / non-symmetric /
/// non-positive-definite Σ emits `posdefprm`; then a non-numeric ν or
/// ν <= p - 1 emits `bprm`. On either failure returns Err so the caller
/// leaves the call unevaluated.
pub fn wishart_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let dist_call = unevaluated("WishartMatrixDistribution", dargs);
  let fail = |msg: String| -> Result<(Expr, Expr), InterpreterError> {
    crate::emit_message(&msg);
    Err(InterpreterError::EvaluationError(
      "invalid WishartMatrixDistribution parameters".into(),
    ))
  };
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "WishartMatrixDistribution expects 2 arguments".into(),
    ));
  }
  let (nu, sigma) = (&dargs[0], &dargs[1]);

  // Σ: square, numeric, symmetric, positive definite.
  let posdefprm = |s: &Expr| {
    crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "WishartMatrixDistribution::posdefprm: The value ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(s),
      crate::syntax::MessagePiece::Text(" at position 2 in ".to_string()),
      crate::syntax::MessagePiece::Expr(&dist_call),
      crate::syntax::MessagePiece::Text(
        " is expected to be a symmetric positive definite matrix.".to_string(),
      ),
    ])
  };
  let Expr::List(rows) = sigma else {
    return fail(posdefprm(sigma));
  };
  let p = rows.len();
  // Unlike MultinormalDistribution, Wishart validates at moment time and
  // treats a Σ it cannot verify numerically as invalid too.
  if matrix_symmetric_positive_definite(rows) != Some(true) {
    return fail(posdefprm(sigma));
  }
  let mut sig_exprs: Vec<Vec<Expr>> = Vec::with_capacity(p);
  for row in rows {
    let Expr::List(cells) = row else {
      return fail(posdefprm(sigma));
    };
    sig_exprs.push(cells.iter().cloned().collect());
  }

  // ν: numeric with ν > p - 1.
  let bprm = || {
    crate::syntax::format_message_with_expr(
      "WishartMatrixDistribution::bprm: The parameters of distribution ",
      &dist_call,
      " are not valid. Use DistributionParameterAssumptions to obtain the \
       parameter assumptions.",
    )
  };
  let Some(nu_f) = try_eval_to_f64(nu) else {
    return fail(bprm());
  };
  if nu_f <= (p as f64) - 1.0 {
    return fail(bprm());
  }

  let mut mean_rows = Vec::with_capacity(p);
  let mut var_rows = Vec::with_capacity(p);
  for i in 0..p {
    let mut mean_row = Vec::with_capacity(p);
    let mut var_row = Vec::with_capacity(p);
    for j in 0..p {
      mean_row.push(eval(&times2(nu.clone(), sig_exprs[i][j].clone()))?);
      // ν (σ_ij^2 + σ_ii σ_jj)
      var_row.push(eval(&times2(
        nu.clone(),
        plus2(
          pow2(sig_exprs[i][j].clone(), int(2)),
          times2(sig_exprs[i][i].clone(), sig_exprs[j][j].clone()),
        ),
      ))?);
    }
    mean_rows.push(Expr::List(mean_row.into()));
    var_rows.push(Expr::List(var_row.into()));
  }
  Ok((Expr::List(mean_rows.into()), Expr::List(var_rows.into())))
}

/// Mean and Variance for MultivariatePoissonDistribution[theta0, {theta1, ..., thetan}]
/// Mean = {theta0 + theta1, ..., theta0 + thetan}
/// Variance = {theta0 + theta1, ..., theta0 + thetan} (same as mean)
pub fn multivariate_poisson_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "MultivariatePoissonDistribution expects 2 arguments".into(),
    ));
  }
  let theta0 = dargs[0].clone();
  let thetas = match &dargs[1] {
    Expr::List(items) => items.clone(),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "MultivariatePoissonDistribution: second argument must be a list"
          .into(),
      ));
    }
  };

  let mut components = Vec::new();
  for theta_i in &thetas {
    let sum = plus(vec![theta0.clone(), theta_i.clone()]);
    components.push(eval(&sum)?);
  }

  // Variance equals Mean for Poisson marginals
  Ok((
    Expr::List(components.clone().into()),
    Expr::List(components.into()),
  ))
}

/// The shape parameters {α1, …, α(k+1)} of a
/// `DirichletDistribution[{α1, …, α(k+1)}]` (a k-dimensional Dirichlet needs
/// at least two parameters).
fn dirichlet_alphas(
  dargs: &[Expr],
) -> Result<crate::ExprList, InterpreterError> {
  match dargs {
    [Expr::List(alphas)] if alphas.len() >= 2 => Ok(alphas.clone()),
    _ => Err(InterpreterError::EvaluationError(
      "DirichletDistribution expects one list of at least 2 shape parameters"
        .into(),
    )),
  }
}

/// The Dirichlet normalizing total α0 = α1 + … + α(k+1), unevaluated.
fn dirichlet_total(alphas: &[Expr]) -> Expr {
  unevaluated("Plus", alphas)
}

/// The common denominator of the Dirichlet second moments,
/// α0^2 (1 + α0), as an unevaluated reciprocal `α0^-2 (1 + α0)^-1`.
fn dirichlet_moment_denominator(alphas: &[Expr]) -> Expr {
  let total = dirichlet_total(alphas);
  times2(
    pow2(total.clone(), int(-2)),
    pow2(plus2(int(1), total), int(-1)),
  )
}

/// Mean and Variance for `DirichletDistribution[{α1, …, α(k+1)}]`. Both are
/// k-vectors (the last component is determined by the others and dropped):
/// Mean_i = αi/α0 and Variance_i = αi (α0 - αi) / (α0² (1 + α0)), the
/// numerator spelled αi·(sum of the other parameters) as Wolfram displays it.
pub fn dirichlet_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let alphas = dirichlet_alphas(dargs)?;
  let total = dirichlet_total(&alphas);
  let denom = dirichlet_moment_denominator(&alphas);

  let mut means = Vec::with_capacity(alphas.len() - 1);
  let mut variances = Vec::with_capacity(alphas.len() - 1);
  for (i, alpha_i) in alphas.iter().enumerate().take(alphas.len() - 1) {
    means.push(eval(&times2(
      alpha_i.clone(),
      pow2(total.clone(), int(-1)),
    ))?);
    let others = plus(
      alphas
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != i)
        .map(|(_, a)| a.clone())
        .collect::<Vec<_>>(),
    );
    variances.push(eval(&times2(
      times2(alpha_i.clone(), others),
      denom.clone(),
    ))?);
  }
  Ok((Expr::List(means.into()), Expr::List(variances.into())))
}

/// Covariance matrix for `DirichletDistribution[{α1, …, α(k+1)}]`: the k×k
/// matrix with diagonal (αi α0 - αi²) / (α0² (1 + α0)) — spelled
/// `-αi² + αi·α0` as Wolfram displays it — and off-diagonal
/// -αi αj / (α0² (1 + α0)).
pub fn dirichlet_covariance(dargs: &[Expr]) -> Result<Expr, InterpreterError> {
  let alphas = dirichlet_alphas(dargs)?;
  let total = dirichlet_total(&alphas);
  let denom = dirichlet_moment_denominator(&alphas);
  let k = alphas.len() - 1;

  let mut rows = Vec::with_capacity(k);
  for i in 0..k {
    let mut row = Vec::with_capacity(k);
    for j in 0..k {
      let numer = if i == j {
        plus2(
          times2(int(-1), pow2(alphas[i].clone(), int(2))),
          times2(alphas[i].clone(), total.clone()),
        )
      } else {
        times2(int(-1), times2(alphas[i].clone(), alphas[j].clone()))
      };
      row.push(eval(&times2(numer, denom.clone()))?);
    }
    rows.push(Expr::List(row.into()));
  }
  Ok(Expr::List(rows.into()))
}

/// PDF[DirichletDistribution[{α1, …, α(k+1)}], {x1, …, xk}]
/// = Gamma[α0]/∏ Gamma[αi] · x1^(α1-1) ⋯ xk^(αk-1) (1-Σxi)^(α(k+1)-1)
///   on the open simplex x1 > 0 ∧ … ∧ xk > 0 ∧ 1 - Σxi > 0, and 0 outside.
fn pdf_dirichlet(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  // Anything that is not a k-component point stays unevaluated, as in
  // Wolfram (a scalar second argument just echoes back).
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("DirichletDistribution", dargs), x],
    ))
  };
  let alphas = dirichlet_alphas(dargs)?;
  let xs = match &x {
    Expr::List(items) => items.clone(),
    _ => return unevaluated(x),
  };
  if xs.len() != alphas.len() - 1 {
    return unevaluated(x);
  }

  // The last coordinate is determined by the simplex: 1 - x1 - … - xk.
  let mut last = int(1);
  for xi in &xs {
    last = minus2(last, xi.clone());
  }

  // x1^(α1-1) ⋯ xk^(αk-1) (1-Σxi)^(α(k+1)-1) · Gamma[α0] / ∏ Gamma[αi]
  let mut value = pow2(xs[0].clone(), minus2(alphas[0].clone(), int(1)));
  for (xi, alpha_i) in xs.iter().zip(alphas.iter()).skip(1) {
    value = times2(value, pow2(xi.clone(), minus2(alpha_i.clone(), int(1))));
  }
  value = times2(
    value,
    pow2(
      last.clone(),
      minus2(alphas[alphas.len() - 1].clone(), int(1)),
    ),
  );
  value = times2(value, gamma(dirichlet_total(&alphas)));
  for alpha_i in &alphas {
    value = times2(value, pow2(gamma(alpha_i.clone()), int(-1)));
  }

  // x1 > 0 && … && xk > 0 && 1 - Σxi > 0 (the open simplex).
  let mut conditions: Vec<Expr> = xs
    .iter()
    .map(|xi| comparison(xi.clone(), ComparisonOp::Greater, int(0)))
    .collect();
  conditions.push(comparison(last, ComparisonOp::Greater, int(0)));
  let combined = call("And", conditions);

  eval(&piecewise(vec![(eval(&value)?, combined)], int(0)))
}

/// PDF[NegativeBinomialDistribution[n, p], k]
/// = (1-p)^k * p^n * Binomial[k+n-1, n-1] for k >= 0
fn pdf_negative_binomial(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "NegativeBinomialDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let p = dargs[1].clone();
  // (1-p)^k * p^n * Binomial[-1+k+n, -1+n]
  let one_minus_p = minus2(int(1), p.clone());
  let n_minus_1 = plus2(int(-1), n.clone());
  let k_plus_n_minus_1 = plus(vec![int(-1), x.clone(), n.clone()]);
  let binom = call("Binomial", vec![k_plus_n_minus_1, n_minus_1]);
  let pdf_val = times2(times2(pow2(one_minus_p, x.clone()), pow2(p, n)), binom);
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(0));
  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// PDF[HalfNormalDistribution[t], x] = Piecewise[{{(2*t)/(E^((t^2*x^2)/Pi)*Pi), x > 0}}, 0]
fn pdf_half_normal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "HalfNormalDistribution expects 1 argument".into(),
    ));
  }
  let t = dargs[0].clone();
  // (2*t) / (E^((t^2 * x^2) / Pi) * Pi)
  let numerator = times2(int(2), t.clone());
  let exponent = div2(times2(pow2(t, int(2)), pow2(x.clone(), int(2))), pi());
  let denominator = times2(pow2(e(), exponent), pi());
  let pdf_val = div2(numerator, denominator);
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// CDF[HalfNormalDistribution[t], x] = Piecewise[{{Erf[(t*x)/Sqrt[Pi]], x > 0}}, 0]
fn cdf_half_normal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "HalfNormalDistribution expects 1 argument".into(),
    ));
  }
  let t = dargs[0].clone();
  let erf_arg = div2(times2(t, x.clone()), sqrt(pi()));
  let erf_val = call1("Erf", erf_arg);
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(erf_val, cond)], int(0)))
}

/// PDF[ChiDistribution[n], x] = Piecewise[{{2^(1-n/2) * x^(n-1) / (E^(x^2/2) * Gamma[n/2]), x > 0}}, 0]
fn pdf_chi(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ChiDistribution expects 1 argument".into(),
    ));
  }
  let n = dargs[0].clone();
  // 2^(1 - n/2)
  let exp2 = pow2(int(2), minus2(int(1), div2(n.clone(), int(2))));
  // x^(n-1)
  let x_pow = pow2(x.clone(), minus2(n.clone(), int(1)));
  // E^(x^2/2)
  let exp_part = pow2(e(), div2(pow2(x.clone(), int(2)), int(2)));
  // Gamma[n/2]
  let gamma_part = gamma(div2(n, int(2)));
  let pdf_val = eval(&div2(times2(exp2, x_pow), times2(exp_part, gamma_part)))?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(pdf_val, cond)], int(0)))
}

/// CDF[ChiDistribution[n], x] = Piecewise[{{GammaRegularized[n/2, 0, x^2/2], x > 0}}, 0]
fn cdf_chi(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ChiDistribution expects 1 argument".into(),
    ));
  }
  let n = dargs[0].clone();
  let gamma_reg = call(
    "GammaRegularized",
    vec![
      div2(n, int(2)),
      int(0),
      div2(pow2(x.clone(), int(2)), int(2)),
    ],
  );
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(gamma_reg, cond)], int(0)))
}

/// PDF[StableDistribution[alpha, beta, mu, sigma], x]
/// General case returns unevaluated. Special cases:
/// - alpha=1, beta=0: Cauchy(mu, sigma)
/// - alpha=2: Normal(mu, sigma*Sqrt[2])
fn pdf_stable(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "PDF",
      vec![unevaluated("StableDistribution", dargs), x],
    ))
  };
  let (alpha, beta, mu, sigma) = match dargs.len() {
    2 => (dargs[0].clone(), dargs[1].clone(), int(0), int(1)),
    4 => (
      dargs[0].clone(),
      dargs[1].clone(),
      dargs[2].clone(),
      dargs[3].clone(),
    ),
    // 5-param canonical form: StableDistribution[1, alpha, beta, mu, sigma]
    5 => (
      dargs[1].clone(),
      dargs[2].clone(),
      dargs[3].clone(),
      dargs[4].clone(),
    ),
    _ => {
      return unevaluated(x);
    }
  };

  // Evaluate parameters to check for special cases
  let alpha_eval = evaluate_expr_to_expr(&alpha)?;
  let beta_eval = evaluate_expr_to_expr(&beta)?;

  // alpha=1, beta=0: Cauchy distribution
  // Use expanded form: sigma / (Pi * (sigma^2 + (x - mu)^2))
  // to match Wolfram's canonical simplification
  if matches!(&alpha_eval, Expr::Integer(1))
    && matches!(&beta_eval, Expr::Integer(0))
  {
    let diff = minus2(x, mu);
    let numer = sigma.clone();
    let denom = times2(pi(), plus2(pow2(sigma, int(2)), pow2(diff, int(2))));
    return eval(&div2(numer, denom));
  }

  // alpha=2: Normal(mu, sigma*Sqrt[2])
  if matches!(&alpha_eval, Expr::Integer(2)) {
    let s = times2(sigma, sqrt(int(2)));
    let cauchy_args = vec![mu, s];
    return pdf_normal(&cauchy_args, x);
  }

  // General case: return unevaluated
  unevaluated(x)
}

/// CDF[StableDistribution[alpha, beta, mu, sigma], x]
fn cdf_stable(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |x: Expr| {
    Ok(call(
      "CDF",
      vec![unevaluated("StableDistribution", dargs), x],
    ))
  };
  let (alpha, beta, mu, sigma) = match dargs.len() {
    2 => (dargs[0].clone(), dargs[1].clone(), int(0), int(1)),
    4 => (
      dargs[0].clone(),
      dargs[1].clone(),
      dargs[2].clone(),
      dargs[3].clone(),
    ),
    // 5-param canonical form: StableDistribution[1, alpha, beta, mu, sigma]
    5 => (
      dargs[1].clone(),
      dargs[2].clone(),
      dargs[3].clone(),
      dargs[4].clone(),
    ),
    _ => {
      return unevaluated(x);
    }
  };

  let alpha_eval = evaluate_expr_to_expr(&alpha)?;
  let beta_eval = evaluate_expr_to_expr(&beta)?;

  // alpha=1, beta=0: Cauchy CDF = 1/2 + ArcTan[(x-mu)/sigma]/Pi
  if matches!(&alpha_eval, Expr::Integer(1))
    && matches!(&beta_eval, Expr::Integer(0))
  {
    let cauchy_args = vec![mu, sigma];
    return cdf_cauchy(&cauchy_args, x);
  }

  // alpha=2: Normal CDF
  if matches!(&alpha_eval, Expr::Integer(2)) {
    let s = times2(sigma, sqrt(int(2)));
    let normal_args = vec![mu, s];
    return cdf_normal(&normal_args, x);
  }

  // General case: return unevaluated
  unevaluated(x)
}

/// PDF[ArcSinDistribution[{a, b}], x]
/// = Piecewise[{{1/(Pi*Sqrt[(x - a)*(b - x)]), a < x < b}}, 0]
fn pdf_arcsin(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcSinDistribution expects 1 argument (a list {a, b})".into(),
    ));
  }
  let (a, b) = match &dargs[0] {
    Expr::List(bounds) if bounds.len() == 2 => {
      (bounds[0].clone(), bounds[1].clone())
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "ArcSinDistribution expects a list {a, b}".into(),
      ));
    }
  };

  // density = 1 / (Pi * Sqrt[(x - a) * (b - x)])
  let density = div2(
    int(1),
    times2(
      pi(),
      sqrt(times2(
        minus2(x.clone(), a.clone()),
        minus2(b.clone(), x.clone()),
      )),
    ),
  );

  // condition: a < x < b
  let cond = Expr::Comparison {
    operands: vec![a, x, b],
    operators: vec![ComparisonOp::Less, ComparisonOp::Less],
  };

  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[PascalDistribution[n, p], k]
/// = (1-p)^(k-n) * p^n * Binomial[k-1, n-1] for k >= n
fn pdf_pascal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "PascalDistribution expects 2 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let p = dargs[1].clone();

  // Binomial[k-1, n-1]
  let binom = call(
    "Binomial",
    vec![minus2(x.clone(), int(1)), minus2(n.clone(), int(1))],
  );
  // p^n
  let p_n = pow2(p.clone(), n.clone());
  // (1-p)^(k-n)
  let one_minus_p_k_n = pow2(minus2(int(1), p), minus2(x.clone(), n.clone()));

  let density = times2(times2(binom, p_n), one_minus_p_k_n);

  // k >= n
  let cond = call("GreaterEqual", vec![x, n]);

  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[DagumDistribution[p, a, b], x]
/// = (a*p/x) * ((x/b)^(a*p)) / (1 + (x/b)^a)^(p+1) for x > 0
fn pdf_dagum(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "DagumDistribution expects 3 arguments".into(),
    ));
  }
  let p = dargs[0].clone();
  let a = dargs[1].clone();
  let b = dargs[2].clone();

  // a*p * x^(a*p - 1) * (1 + (x/b)^a)^(-1-p) / b^(a*p)
  let ap = times2(a.clone(), p.clone());
  let x_to_ap_minus_1 = pow2(x.clone(), minus2(ap.clone(), int(1)));
  let x_over_b_to_a = pow2(div2(x.clone(), b.clone()), a.clone());
  let bracket = pow2(plus2(int(1), x_over_b_to_a), minus2(int(-1), p));
  let b_to_ap = pow2(b, ap.clone());
  let density = div2(times2(times2(ap, x_to_ap_minus_1), bracket), b_to_ap);

  // x > 0
  let cond = call("Greater", vec![x, int(0)]);

  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[HyperbolicDistribution[a, b, d, m], x]
/// = Sqrt[a^2 - b^2] * E^(b*(x-m) - a*Sqrt[d^2 + (x-m)^2]) / (2*a*d*BesselK[1, Sqrt[a^2-b^2]*d])
fn pdf_hyperbolic(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 4 {
    return Err(InterpreterError::EvaluationError(
      "HyperbolicDistribution expects 4 arguments".into(),
    ));
  }
  let a = dargs[0].clone();
  let b = dargs[1].clone();
  let d = dargs[2].clone();
  let m = dargs[3].clone();

  let besselk = |n: Expr, z: Expr| call("BesselK", vec![n, z]);

  let x_minus_m = minus2(x, m);
  let a2_minus_b2 = minus2(pow2(a.clone(), int(2)), pow2(b.clone(), int(2)));
  let sqrt_a2_minus_b2 = sqrt(a2_minus_b2);

  // numerator: Sqrt[a^2 - b^2] * E^(b*(x-m) - a*Sqrt[d^2 + (x-m)^2])
  let exponent = minus2(
    times2(b, x_minus_m.clone()),
    times2(
      a.clone(),
      sqrt(plus2(pow2(d.clone(), int(2)), pow2(x_minus_m, int(2)))),
    ),
  );
  let numerator = times2(sqrt_a2_minus_b2.clone(), pow2(e(), exponent));

  // denominator: 2*a*d*BesselK[1, Sqrt[a^2-b^2]*d]
  let denominator = times2(
    times2(int(2), times2(a, d.clone())),
    besselk(int(1), times2(sqrt_a2_minus_b2, d)),
  );

  eval(&div2(numerator, denominator))
}

/// PDF[NoncentralFRatioDistribution[n, m, l], x]
/// = m^(m/2)*n^(n/2)*x^((n-2)/2)*(m+n*x)^(-(m+n)/2)
///   *Hypergeometric1F1[(m+n)/2, n/2, l*n*x/(2*(m+n*x))]
///   / (E^(l/2)*Beta[n/2, m/2])
/// for x > 0, else 0
fn pdf_noncentral_f(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "NoncentralFRatioDistribution expects 3 arguments".into(),
    ));
  }
  let n = dargs[0].clone();
  let m = dargs[1].clone();
  let l = dargs[2].clone();

  let half = |e: Expr| div2(e, int(2));

  let beta = |a: Expr, b: Expr| call("Beta", vec![a, b]);

  let hyp1f1 =
    |a: Expr, b: Expr, z: Expr| call("Hypergeometric1F1", vec![a, b, z]);

  // numerator pieces
  let m_half = pow2(m.clone(), half(m.clone()));
  let n_half = pow2(n.clone(), half(n.clone()));
  let x_pow = pow2(x.clone(), half(plus2(int(-2), n.clone())));
  let bracket = pow2(
    plus2(m.clone(), times2(n.clone(), x.clone())),
    half(plus2(
      times2(int(-1), m.clone()),
      times2(int(-1), n.clone()),
    )),
  );
  let hyp = hyp1f1(
    half(plus2(m.clone(), n.clone())),
    half(n.clone()),
    div2(
      times2(times2(l.clone(), n), x.clone()),
      times2(
        int(2),
        plus2(m.clone(), times2(dargs[0].clone(), x.clone())),
      ),
    ),
  );

  let numerator =
    times2(times2(times2(m_half, n_half), times2(x_pow, bracket)), hyp);

  // denominator: E^(l/2) * Beta[n/2, m/2]
  let denominator =
    times2(pow2(e(), half(l)), beta(half(dargs[0].clone()), half(m)));

  let density = div2(numerator, denominator);

  let cond = comparison(x, ComparisonOp::Greater, int(0));

  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// PDF[JohnsonDistribution["type", gamma, delta, mu, sigma], x]
fn pdf_johnson(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 5 {
    return Err(InterpreterError::EvaluationError(
      "JohnsonDistribution expects 5 arguments".into(),
    ));
  }
  let type_str = match &dargs[0] {
    Expr::String(s) => s.clone(),
    _ => {
      return Ok(call(
        "PDF",
        vec![unevaluated("JohnsonDistribution", dargs), x],
      ));
    }
  };
  let gamma = dargs[1].clone();
  let delta = dargs[2].clone();
  let mu = dargs[3].clone();
  let sigma = dargs[4].clone();

  // (-mu + x): Wolfram canonical ordering
  let neg_mu_plus_x = plus2(neg1(mu.clone()), x.clone());

  match type_str.as_str() {
    "SN" => {
      // PDF = delta / (E^(z^2/2) * Sqrt[2*Pi] * sigma)
      // where z = gamma + delta*(-mu + x)/sigma
      let z = plus2(
        gamma,
        div2(times2(delta.clone(), neg_mu_plus_x), sigma.clone()),
      );
      let density = div2(
        delta,
        times2(
          times2(
            pow2(e(), div2(pow2(z, int(2)), int(2))),
            sqrt(times2(int(2), pi())),
          ),
          sigma,
        ),
      );
      eval(&density)
    }
    "SL" => {
      // PDF = delta / (E^(z^2/2) * Sqrt[2*Pi] * (-mu + x))
      // where z = gamma + delta*Log[(-mu + x)/sigma], for x > mu
      let log_t = call1("Log", div2(neg_mu_plus_x.clone(), sigma));
      let z = plus2(gamma, times2(delta.clone(), log_t));
      let density = div2(
        delta,
        times2(
          times2(
            pow2(e(), div2(pow2(z, int(2)), int(2))),
            sqrt(times2(int(2), pi())),
          ),
          neg_mu_plus_x,
        ),
      );
      let cond = comparison(x, ComparisonOp::Greater, mu);
      eval(&piecewise(vec![(density, cond)], int(0)))
    }
    "SU" => {
      // PDF = delta / (E^(z^2/2) * Sqrt[2*Pi] * Sqrt[sigma^2 + (-mu + x)^2])
      // where z = gamma + delta*ArcSinh[(-mu + x)/sigma]
      let arcsinh_t =
        call1("ArcSinh", div2(neg_mu_plus_x.clone(), sigma.clone()));
      let z = plus2(gamma, times2(delta.clone(), arcsinh_t));
      let density = div2(
        delta,
        times2(
          times2(
            pow2(e(), div2(pow2(z, int(2)), int(2))),
            sqrt(times2(int(2), pi())),
          ),
          sqrt(plus2(pow2(sigma, int(2)), pow2(neg_mu_plus_x, int(2)))),
        ),
      );
      eval(&density)
    }
    "SB" => {
      // PDF = (delta*sigma) / (E^(z^2/2) * Sqrt[2*Pi] * (mu+sigma-x) * (-mu+x))
      // where z = gamma + delta*Log[(-mu+x)/(mu+sigma-x)], for mu < x < mu+sigma
      let mu_plus_sigma_minus_x =
        plus2(plus2(mu.clone(), sigma.clone()), neg1(x.clone()));
      let log_arg = div2(neg_mu_plus_x.clone(), mu_plus_sigma_minus_x.clone());
      let log_t = call1("Log", log_arg);
      let z = plus2(gamma, times2(delta.clone(), log_t));
      let density = div2(
        times2(delta, sigma.clone()),
        times2(
          times2(
            pow2(e(), div2(pow2(z, int(2)), int(2))),
            sqrt(times2(int(2), pi())),
          ),
          times2(mu_plus_sigma_minus_x, neg_mu_plus_x),
        ),
      );
      let cond = comparison3(
        mu.clone(),
        ComparisonOp::Less,
        x.clone(),
        ComparisonOp::Less,
        plus2(mu, sigma),
      );
      // The density is built in Wolfram's canonical factor order
      // ((mu + sigma - x)*(-mu + x)), which Woxi's evaluator would
      // reorder; keep the raw form for a symbolic x and only evaluate
      // (to fold the branch) for concrete arguments.
      if matches!(&x, Expr::Identifier(_)) {
        Ok(piecewise(vec![(density, cond)], int(0)))
      } else {
        eval(&piecewise(vec![(density, cond)], int(0)))
      }
    }
    _ => Err(InterpreterError::EvaluationError(format!(
      "JohnsonDistribution: unknown type {type_str}"
    ))),
  }
}

/// CDF[JohnsonDistribution["type", gamma, delta, mu, sigma], x]
/// The survival function of a Johnson distribution, the normal one of
/// `(gamma + delta h(t))/Sqrt[2]`.
fn survival_johnson(
  dargs: &[Expr],
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let [Expr::String(kind), gamma, delta, mu, sigma] = dargs else {
    return Ok(None);
  };
  let offset = plus2(neg1(mu.clone()), x.clone());
  let end = plus2(mu.clone(), sigma.clone());
  let t = div2(offset.clone(), sigma.clone());
  let h = match kind.as_str() {
    "SN" => t,
    "SL" => call1("Log", t),
    "SU" => call1("ArcSinh", t),
    "SB" => call1("Log", div2(offset, plus2(end.clone(), neg1(x.clone())))),
    _ => return Ok(None),
  };
  let argument =
    div2(plus2(gamma.clone(), times2(delta.clone(), h)), sqrt(int(2)));
  let lower = div2(call1("Erfc", argument.clone()), int(2));
  let upper = div2(minus2(int(1), call1("Erf", argument)), int(2));
  let between =
    |from: Expr, op1, op2, to: Expr| comparison3(from, op1, x.clone(), op2, to);
  use ComparisonOp::{Greater, GreaterEqual, Less, LessEqual};
  let survival = match kind.as_str() {
    "SL" => piecewise(
      vec![
        (lower, between(mu.clone(), Less, LessEqual, end.clone())),
        (upper, comparison(x.clone(), Greater, end)),
      ],
      int(1),
    ),
    "SB" => {
      let middle = plus2(mu.clone(), div2(sigma.clone(), int(2)));
      piecewise(
        vec![
          (lower, between(mu.clone(), Less, Less, middle.clone())),
          (upper, between(middle, LessEqual, Less, end.clone())),
          (int(0), comparison(x.clone(), GreaterEqual, end)),
        ],
        int(1),
      )
    }
    _ => lower,
  };
  eval(&survival).map(Some)
}

fn cdf_johnson(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  if dargs.len() != 5 {
    return Err(InterpreterError::EvaluationError(
      "JohnsonDistribution expects 5 arguments".into(),
    ));
  }
  let type_str = match &dargs[0] {
    Expr::String(s) => s.clone(),
    _ => {
      return Ok(call(
        "CDF",
        vec![unevaluated("JohnsonDistribution", dargs), x],
      ));
    }
  };
  let gamma = dargs[1].clone();
  let delta = dargs[2].clone();
  let mu = dargs[3].clone();
  let sigma = dargs[4].clone();

  // t = (-mu + x) / sigma (canonical ordering)
  let neg_mu_plus_x = plus2(neg1(mu.clone()), x.clone());
  let t = div2(neg_mu_plus_x.clone(), sigma.clone());

  // CDF = Erfc[(-gamma - delta*h(t)) / Sqrt[2]] / 2
  // where h depends on type
  let h_of_t = match type_str.as_str() {
    "SN" => t.clone(),
    "SL" => call1("Log", t.clone()),
    "SU" => call1("ArcSinh", t.clone()),
    "SB" => {
      let mu_plus_sigma_minus_x =
        plus2(plus2(mu.clone(), sigma.clone()), neg1(x.clone()));
      call1("Log", div2(neg_mu_plus_x, mu_plus_sigma_minus_x))
    }
    _ => {
      return Err(InterpreterError::EvaluationError(format!(
        "JohnsonDistribution: unknown type {type_str}"
      )));
    }
  };

  // Distribute negative sign: (-gamma - delta*h) / Sqrt[2]
  let neg_gamma = neg1(gamma.clone());
  let neg_delta_h = neg1(times2(delta.clone(), h_of_t.clone()));
  let erfc_arg = div2(plus2(neg_gamma, neg_delta_h), sqrt(int(2)));
  let cdf_val = div2(call1("Erfc", erfc_arg), int(2));

  // Also build (1 + Erf[(gamma + delta*h) / Sqrt[2]]) / 2 form (used by Wolfram for some types)
  let erf_arg = div2(plus2(gamma, times2(delta, h_of_t)), sqrt(int(2)));
  let cdf_erf = div2(plus2(int(1), call1("Erf", erf_arg)), int(2));

  match type_str.as_str() {
    "SN" => eval(&cdf_val),
    "SU" => eval(&cdf_erf), // Wolfram uses Erf form for SU
    "SL" => {
      // Wolfram splits into two regions based on mu+sigma threshold
      let cond_lower = Expr::Comparison {
        operands: vec![mu.clone(), x.clone(), plus2(mu.clone(), sigma.clone())],
        operators: vec![ComparisonOp::Less, ComparisonOp::LessEqual],
      };
      let cond_upper = comparison(x, ComparisonOp::Greater, plus2(mu, sigma));
      eval(&piecewise(
        vec![(cdf_val, cond_lower), (cdf_erf, cond_upper)],
        int(0),
      ))
    }
    "SB" => {
      // Wolfram splits SB CDF into multiple regions
      let half_sigma = div2(sigma.clone(), int(2));
      let cond1 = comparison3(
        mu.clone(),
        ComparisonOp::Less,
        x.clone(),
        ComparisonOp::Less,
        plus2(mu.clone(), half_sigma.clone()),
      );
      let cond2 = Expr::Comparison {
        operands: vec![
          plus2(mu.clone(), half_sigma),
          x.clone(),
          plus2(mu.clone(), sigma.clone()),
        ],
        operators: vec![ComparisonOp::LessEqual, ComparisonOp::Less],
      };
      let cond3 = comparison(x, ComparisonOp::GreaterEqual, plus2(mu, sigma));
      eval(&piecewise(
        vec![(cdf_val, cond1), (cdf_erf, cond2), (int(1), cond3)],
        int(0),
      ))
    }
    _ => eval(&cdf_val),
  }
}

/// Return the per-variable marginal distribution for a known
/// multivariate distribution. Standard `BinormalDistribution[ρ]` and
/// `BinormalDistribution[{μ₁, μ₂}, {σ₁, σ₂}, ρ]` are supported (both
/// yield Normal marginals).
fn multivariate_marginals(
  dist_name: &str,
  dargs: &[Expr],
  vars: &[String],
) -> Option<Vec<Expr>> {
  let _ = vars; // matched only on dist shape currently
  match dist_name {
    "BinormalDistribution" => match dargs.len() {
      // BinormalDistribution[ρ]: standard normals with correlation ρ.
      1 => Some(vec![standard_normal(), standard_normal()]),
      // BinormalDistribution[{μ₁, μ₂}, {σ₁, σ₂}, ρ].
      3 => {
        let means = match &dargs[0] {
          Expr::List(items) if items.len() == 2 => items.clone(),
          _ => return None,
        };
        let sigmas = match &dargs[1] {
          Expr::List(items) if items.len() == 2 => items.clone(),
          _ => return None,
        };
        Some(vec![
          normal_distribution(&means[0], &sigmas[0]),
          normal_distribution(&means[1], &sigmas[1]),
        ])
      }
      _ => None,
    },
    _ => None,
  }
}

fn standard_normal() -> Expr {
  normal_distribution(&Expr::Integer(0), &Expr::Integer(1))
}

fn normal_distribution(mu: &Expr, sigma: &Expr) -> Expr {
  call("NormalDistribution", vec![mu.clone(), sigma.clone()])
}

/// Collect the additive terms of `expr` and dispatch each to a
/// univariate Expectation against its marginal. Returns `None` when
/// any term touches two or more distribution variables (since that
/// requires the joint pdf — not yet implemented).
fn try_separable_multivariate_expectation(
  expr: &Expr,
  vars: &[String],
  marginals: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let terms = additive_terms(expr);
  let mut acc: Vec<Expr> = Vec::new();
  for term in terms {
    let var_hits: Vec<usize> = vars
      .iter()
      .enumerate()
      .filter(|(_, v)| contains_variable(&term, v))
      .map(|(i, _)| i)
      .collect();
    if var_hits.len() > 1 {
      return Ok(None);
    }
    let contrib = if var_hits.is_empty() {
      term
    } else {
      let i = var_hits[0];
      let inner = expectation_ast(&[
        term,
        call(
          "Distributed",
          vec![Expr::Identifier(vars[i].clone()), marginals[i].clone()],
        ),
      ])?;
      // If the inner call returned unevaluated, the whole separable
      // path can't simplify cleanly — back out so the caller leaves
      // the outer Expectation symbolic.
      if matches!(
        &inner,
        Expr::FunctionCall { name, .. } if name == "Expectation"
      ) {
        return Ok(None);
      }
      inner
    };
    acc.push(contrib);
  }
  if acc.is_empty() {
    return Ok(Some(Expr::Integer(0)));
  }
  let summed = if acc.len() == 1 {
    acc.remove(0)
  } else {
    plus(acc)
  };
  crate::evaluator::evaluate_expr_to_expr(&summed).map(Some)
}

fn additive_terms(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let mut out = Vec::new();
      for arg in args {
        out.extend(additive_terms(arg));
      }
      out
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let mut out = additive_terms(left);
      out.extend(additive_terms(right));
      out
    }
    other => vec![other.clone()],
  }
}

fn contains_variable(expr: &Expr, var: &str) -> bool {
  match expr {
    Expr::Identifier(n) => n == var,
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| contains_variable(a, var))
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_variable(left, var) || contains_variable(right, var)
    }
    Expr::UnaryOp { operand, .. } => contains_variable(operand, var),
    Expr::List(items) => items.iter().any(|a| contains_variable(a, var)),
    Expr::Comparison { operands, .. } => {
      operands.iter().any(|a| contains_variable(a, var))
    }
    _ => false,
  }
}

// ─── LogLikelihood ───────────────────────────────────────────────────

/// Whether the AR polynomial `1 - phi_1 z - … - phi_p z^p` has all its roots
/// outside the unit circle: step it down through the Levinson-Durbin
/// recursion, every partial autocorrelation must lie strictly inside (-1, 1).
fn ar_is_stationary(phi: &[f64]) -> bool {
  let mut a = phi.to_vec();
  while let Some(&k) = a.last() {
    if !k.is_finite() || k.abs() >= 1.0 {
      return false;
    }
    let m = a.len();
    a = (0..m - 1)
      .map(|j| (a[j] + k * a[m - 2 - j]) / (1.0 - k * k))
      .collect();
  }
  true
}

/// Autocovariances gamma(0), …, gamma(n - 1) of the stationary ARMA(p, q)
/// process `X_t = phi_1 X_(t-1) + … + phi_p X_(t-p) + eps_t + theta_1
/// eps_(t-1) + … + theta_q eps_(t-q)` with `Var[eps] = sigma2`, or `None`
/// when they can't be determined (the AR part must be stationary, see
/// [`ar_is_stationary`]).
///
/// Brockwell & Davis' second method: with psi the MA(infinity) weights
/// (psi_0 = 1, psi_j = theta_j + sum_k phi_k psi_(j-k)), the first p + 1
/// autocovariances solve
///   gamma(k) - sum_i phi_i gamma(|k - i|) = sigma2 sum_(j >= k) theta_j psi_(j-k)
/// (theta_0 = 1), and every later one follows from the same recursion.
fn arma_autocovariance(
  phi: &[f64],
  theta: &[f64],
  sigma2: f64,
  n: usize,
) -> Option<Vec<f64>> {
  if !ar_is_stationary(phi) {
    return None;
  }
  let p = phi.len();
  let q = theta.len();
  let theta_at = |j: usize| -> f64 {
    match j {
      0 => 1.0,
      j if j <= q => theta[j - 1],
      _ => 0.0,
    }
  };
  let mut psi = vec![0.0f64; q + 1];
  for j in 0..=q {
    psi[j] = theta_at(j)
      + (1..=j.min(p)).map(|k| phi[k - 1] * psi[j - k]).sum::<f64>();
  }
  let rhs = |k: usize| -> f64 {
    sigma2 * (k..=q).map(|j| theta_at(j) * psi[j - k]).sum::<f64>()
  };
  // (p + 1) x (p + 1) system for gamma(0..=p).
  let size = p + 1;
  let mut m = vec![vec![0.0f64; size + 1]; size];
  for k in 0..size {
    m[k][k] += 1.0;
    for i in 1..=p {
      let lag = k.abs_diff(i);
      m[k][lag] -= phi[i - 1];
    }
    m[k][size] = rhs(k);
  }
  // Gaussian elimination with partial pivoting.
  for col in 0..size {
    let pivot = (col..size)
      .max_by(|&x, &y| m[x][col].abs().total_cmp(&m[y][col].abs()))?;
    if m[pivot][col].abs() < 1e-300 {
      return None;
    }
    m.swap(col, pivot);
    for row in 0..size {
      if row != col {
        let f = m[row][col] / m[col][col];
        if f != 0.0 {
          for c in col..=size {
            m[row][c] -= f * m[col][c];
          }
        }
      }
    }
  }
  let mut gamma: Vec<f64> = (0..size).map(|k| m[k][size] / m[k][k]).collect();
  for k in size..n {
    let next = (1..=p).map(|i| phi[i - 1] * gamma[k - i]).sum::<f64>()
      + if k <= q { rhs(k) } else { 0.0 };
    gamma.push(next);
  }
  gamma.truncate(n);
  if gamma.first().is_some_and(|g| *g <= 0.0) {
    return None;
  }
  Some(gamma)
}

/// The Gaussian log-likelihood of `x` (one joint observation) under
/// `Sigma[i, j] = gamma[|i - j|]` — a symmetric Toeplitz covariance matrix,
/// as a zero-mean stationary process's finite-dimensional distribution
/// always is. Factors `Sigma = L L^T` (Cholesky) to get both `log(det
/// Sigma) = 2 sum(log(L[i][i]))` and `x^T Sigma^-1 x = y . y` where `L y =
/// x` (forward substitution) — `L^-1` itself is never formed. `None` if
/// `Sigma` is not numerically positive definite (a diagonal pivot comes out
/// <= 0), which a caller should treat as "leave the call unevaluated"
/// rather than a hard error, since it can happen from ordinary floating
/// point roundoff right at the edge of the parameter space.
fn toeplitz_gaussian_log_likelihood(gamma: &[f64], x: &[f64]) -> Option<f64> {
  let n = x.len();
  if n == 0 || gamma.len() != n {
    return None;
  }
  let sigma = |i: usize, j: usize| gamma[i.abs_diff(j)];
  let mut l = vec![vec![0.0f64; n]; n];
  for i in 0..n {
    for j in 0..=i {
      let mut sum = sigma(i, j);
      for k in 0..j {
        sum -= l[i][k] * l[j][k];
      }
      if i == j {
        if sum.is_nan() || sum <= 0.0 {
          return None;
        }
        l[i][j] = sum.sqrt();
      } else {
        l[i][j] = sum / l[j][j];
      }
    }
  }
  let logdet: f64 = 2.0
    * l
      .iter()
      .enumerate()
      .map(|(i, row)| row[i].ln())
      .sum::<f64>();
  let mut y = vec![0.0f64; n];
  for i in 0..n {
    let mut sum = x[i];
    for (k, yk) in y.iter().enumerate().take(i) {
      sum -= l[i][k] * yk;
    }
    y[i] = sum / l[i][i];
  }
  let quad: f64 = y.iter().map(|v| v * v).sum();
  Some(-0.5 * (n as f64 * (2.0 * std::f64::consts::PI).ln() + logdet + quad))
}

/// LogLikelihood[dist, {x1, x2, ...}] — the sum of Log[PDF[dist, x_i]]
/// in wolframscript's per-distribution closed form. Supports numeric
/// observations for Exponential, Poisson, Bernoulli, and Normal
/// distributions; symbolic observations (which wolframscript wraps in
/// domain Piecewise conditions) stay unevaluated.
pub fn log_likelihood_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  log_likelihood(args)
}

fn sum_over(data: &[Expr], term: impl Fn(Expr) -> Expr) -> Expr {
  plus(data.iter().map(|x| term(x.clone())).collect())
}

/// The log-likelihood under a distribution on all the reals.
fn log_likelihood_on_line(
  distribution: &str,
  parameters: &[Expr],
  data: &[Expr],
) -> Option<Expr> {
  let log = |e: Expr| call1("Log", e);
  let e_to = |e: Expr| pow2(const_expr("E"), e);
  let n = int(data.len() as i128);
  if distribution == "StudentTDistribution"
    && let [degrees] = parameters
  {
    let half = |e: Expr| div2(e, int(2));
    return Some(plus2(
      half(times2(
        minus2(int(-1), degrees.clone()),
        sum_over(data, |x| log(plus2(degrees.clone(), pow2(x, int(2))))),
      )),
      times2(
        n,
        minus2(
          half(times2(degrees.clone(), log(degrees.clone()))),
          log(call(
            "Beta",
            vec![half(degrees.clone()), make_rational(1, 2)],
          )),
        ),
      ),
    ));
  }
  let (m, b) = match parameters {
    [] => (int(0), int(1)),
    [m, b] => (m.clone(), b.clone()),
    _ => return None,
  };
  let total = sum_over(data, |x| x);
  let scaled = |from: Expr, to: Expr| div2(minus2(from, to), b.clone());
  Some(match distribution {
    "LaplaceDistribution" => minus2(
      times2(neg(n), log(times2(int(2), b.clone()))),
      div2(
        sum_over(data, |x| {
          let distance = minus2(x, m.clone());
          times2(distance.clone(), call1("Sign", distance))
        }),
        b.clone(),
      ),
    ),
    "CauchyDistribution" => plus2(
      sum_over(data, |x| {
        log(pow2(
          plus2(int(1), pow2(scaled(x, m.clone()), int(2))),
          int(-1),
        ))
      }),
      times2(neg(n), plus2(log(b.clone()), log(pi()))),
    ),
    "LogisticDistribution" => plus(vec![
      neg(div2(total, b.clone())),
      times2(n, minus2(div2(m.clone(), b.clone()), log(b.clone()))),
      times2(
        int(-2),
        sum_over(data, |x| log(plus2(int(1), e_to(scaled(m.clone(), x))))),
      ),
    ]),
    "GumbelDistribution" => plus(vec![
      div2(total, b.clone()),
      neg(sum_over(data, |x| e_to(scaled(x, m.clone())))),
      times2(n, minus2(neg(div2(m.clone(), b.clone())), log(b.clone()))),
    ]),
    "ExtremeValueDistribution" => plus(vec![
      neg(div2(total, b.clone())),
      neg(sum_over(data, |x| e_to(scaled(m.clone(), x)))),
      times2(n, minus2(div2(m.clone(), b.clone()), log(b.clone()))),
    ]),
    _ => return None,
  })
}

/// The log-likelihood of positive numbers under a distribution on them.
fn log_likelihood_of_positive(
  distribution: &str,
  parameters: &[Expr],
  data: &[Expr],
) -> Option<Expr> {
  let log = |e: Expr| call1("Log", e);
  let square = |e: Expr| pow2(e, int(2));
  let half = |e: Expr| div2(e, int(2));
  let n = int(data.len() as i128);
  let logs = sum_over(data, log);
  let squares = sum_over(data, square);
  let less_one = |e: &Expr| plus2(int(-1), e.clone());
  Some(match (distribution, parameters) {
    ("MaxwellDistribution", [s]) => plus(vec![
      neg(div2(squares, times2(int(2), square(s.clone())))),
      times2(int(2), logs),
      times2(
        n,
        minus2(
          half(minus2(log(int(2)), log(pi()))),
          times2(int(3), log(s.clone())),
        ),
      ),
    ]),
    ("RayleighDistribution", [s]) => plus(vec![
      neg(div2(squares, times2(int(2), square(s.clone())))),
      logs,
      times(vec![int(-2), n, log(s.clone())]),
    ]),
    ("HalfNormalDistribution", [s]) => plus2(
      neg(div2(times2(squares, square(s.clone())), pi())),
      times2(n, plus(vec![log(int(2)), neg(log(pi())), log(s.clone())])),
    ),
    ("GammaDistribution", [a, b]) => plus(vec![
      neg(div2(sum_over(data, |x| x), b.clone())),
      times2(less_one(a), logs),
      times2(
        neg(n),
        plus2(
          times2(a.clone(), log(b.clone())),
          call1("LogGamma", a.clone()),
        ),
      ),
    ]),
    ("WeibullDistribution", [a, b]) => plus(vec![
      neg(div2(
        sum_over(data, |x| pow2(x, a.clone())),
        pow2(b.clone(), a.clone()),
      )),
      times2(less_one(a), logs),
      times2(n, log(div2(a.clone(), pow2(b.clone(), a.clone())))),
    ]),
    ("LogNormalDistribution", [a, b]) => plus(vec![
      neg(logs.clone()),
      neg(div2(
        plus(vec![
          times2(n.clone(), square(a.clone())),
          times(vec![int(-2), a.clone(), logs]),
          sum_over(data, |x| square(log(x))),
        ]),
        times2(int(2), square(b.clone())),
      )),
      times2(
        neg(n),
        plus2(log(b.clone()), half(plus2(log(int(2)), log(pi())))),
      ),
    ]),
    ("ChiSquareDistribution", [k]) => plus(vec![
      neg(half(sum_over(data, |x| x))),
      times2(less_one(&half(k.clone())), logs),
      times2(
        n,
        minus2(
          neg(half(times2(k.clone(), log(int(2))))),
          call1("LogGamma", half(k.clone())),
        ),
      ),
    ]),
    ("BetaDistribution", [a, b]) => plus(vec![
      times2(less_one(b), sum_over(data, |x| log(minus2(int(1), x)))),
      times2(less_one(a), logs),
      times2(neg(n), log(call("Beta", vec![a.clone(), b.clone()]))),
    ]),
    _ => return None,
  })
}

fn log_likelihood(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("LogLikelihood", args);
  if args.len() != 2 {
    return Ok(uneval());
  }
  let (dist_name, dargs) = match &args[0] {
    Expr::FunctionCall { name, args } => (name.as_str(), args.as_slice()),
    _ => return Ok(uneval()),
  };
  let data = match &args[1] {
    Expr::List(items) if !items.is_empty() => items,
    _ => return Ok(uneval()),
  };
  let is_numeric = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::Real(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let n = data.len() as i128;
  if let Some(value) = log_likelihood_on_line(dist_name, dargs, data) {
    return eval(&value);
  }
  // Symbolic data has to lie where the distribution does.
  if !data.iter().all(is_numeric) {
    let symbolic: Vec<&Expr> = data.iter().filter(|x| !is_numeric(x)).collect();
    let known: Vec<Expr> =
      data.iter().filter(|x| is_numeric(x)).cloned().collect();
    let total = eval(&unevaluated("Plus", data))?;
    let log = |e: Expr| call1("Log", e);
    if dist_name == "NormalDistribution" && matches!(dargs.len(), 0 | 2) {
      let (mean, deviation) = match dargs {
        [m, s] => (m.clone(), s.clone()),
        _ => (int(0), int(1)),
      };
      let squares = plus(
        data
          .iter()
          .map(|x| pow2(minus2(x.clone(), mean.clone()), int(2)))
          .collect(),
      );
      return eval(&minus2(
        times(vec![
          make_rational(-1, 2),
          squares,
          pow2(deviation.clone(), int(-2)),
        ]),
        times2(
          int(n),
          plus2(log(deviation), div2(plus2(log(int(2)), log(pi())), int(2))),
        ),
      ));
    }
    if dist_name == "UniformDistribution"
      && let [Expr::List(range)] = dargs
      && let [low, high] = &range[..]
      && known.is_empty()
    {
      let inside = symbolic
        .into_iter()
        .map(|x| call("LessEqual", vec![low.clone(), x.clone(), high.clone()]))
        .collect();
      let value = times2(int(-n), log(minus2(high.clone(), low.clone())));
      return eval(&call(
        "Piecewise",
        vec![
          Expr::List(
            vec![Expr::List(vec![value, call("And", inside)].into())].into(),
          ),
          neg(id_expr("Infinity")),
        ],
      ));
    }
    let (highest, value) = match (dist_name, dargs) {
      ("BernoulliDistribution", [p]) => (
        Some(int(1)),
        plus2(
          times2(
            minus2(int(n), total.clone()),
            log(minus2(int(1), p.clone())),
          ),
          times2(total, log(p.clone())),
        ),
      ),
      ("GeometricDistribution", [p]) => (
        None,
        plus2(
          times2(total, log(minus2(int(1), p.clone()))),
          times2(int(n), log(p.clone())),
        ),
      ),
      ("ExponentialDistribution", [a]) => (
        None,
        plus2(
          neg(times2(a.clone(), total)),
          times2(int(n), log(a.clone())),
        ),
      ),
      ("PoissonDistribution", [m]) => {
        let mut terms =
          vec![times2(int(-n), m.clone()), times2(total, log(m.clone()))];
        terms.push(neg(log(times(
          known.iter().map(|x| factorial(x.clone())).collect(),
        ))));
        terms
          .extend(symbolic.iter().map(|x| neg(log(factorial((*x).clone())))));
        (None, plus(terms))
      }
      ("BinomialDistribution", [m @ Expr::Integer(_), p]) => (
        Some(m.clone()),
        plus(vec![
          times2(
            minus2(times2(int(n), m.clone()), total.clone()),
            log(minus2(int(1), p.clone())),
          ),
          times2(total, log(p.clone())),
          log(times(
            data
              .iter()
              .map(|x| call("Binomial", vec![m.clone(), x.clone()]))
              .collect(),
          )),
        ]),
      ),
      _ => return Ok(uneval()),
    };
    if !known.is_empty() {
      let possible =
        log_likelihood_ast(&[args[0].clone(), Expr::List(known.into())])?;
      if expr_to_string(&possible) == "-Infinity" {
        return Ok(possible);
      }
    }
    let conditions = symbolic
      .into_iter()
      .map(|x| match &highest {
        Some(high) => call("LessEqual", vec![int(0), x.clone(), high.clone()]),
        None => call("GreaterEqual", vec![x.clone(), int(0)]),
      })
      .collect();
    return eval(&call(
      "Piecewise",
      vec![
        Expr::List(
          vec![Expr::List(vec![value, call("And", conditions)].into())].into(),
        ),
        neg(id_expr("Infinity")),
      ],
    ));
  }

  // A datum the distribution cannot produce makes the data impossible.
  let mut densities = Vec::with_capacity(data.len());
  if dist_name != "ARMAProcess" {
    for x in data {
      let density = pdf_ast(&[args[0].clone(), x.clone()])?;
      if matches!(&density, Expr::Integer(0))
        || INTEGER_DISTRIBUTIONS.contains(&dist_name)
          && !matches!(x, Expr::Integer(_))
        || matches!(&density, Expr::Real(v) if *v == 0.0)
      {
        return Ok(neg(id_expr("Infinity")));
      }
      densities.push(density);
    }
  }

  if let Some(value) = log_likelihood_of_positive(dist_name, dargs, data) {
    return eval(&value);
  }

  let log_of = |e: Expr| call1("Log", e);
  let sum_expr =
    || -> Result<Expr, InterpreterError> { eval(&unevaluated("Plus", data)) };

  match (dist_name, dargs) {
    // `LogLikelihood[ARMAProcess[{a1, …, ap}, {b1, …, bq}, variance],
    // data]` — unlike every other case here, `data` is not a list of i.i.d.
    // draws: it is one realization of the correlated process itself. Its
    // likelihood is the multivariate Normal density with the process's own
    // covariance matrix Sigma[i, j] = gamma(|i - j|), gamma being the
    // theoretical autocovariance (see `arma_autocovariance`). A non-numeric
    // coefficient or `variance`, or a non-stationary AR part, is left
    // unevaluated rather than guessed at.
    // Computed numerically (an f64 Cholesky factorization of Sigma, not
    // Woxi's exact/symbolic `LinearSolve`/`Det`): a dataset long enough to
    // fit an ARMA model to is long enough that O(n^3) exact rational
    // arithmetic on an n x n matrix would be far too slow to be usable.
    ("ARMAProcess", [Expr::List(ar), Expr::List(ma), var]) => {
      let coeffs = |items: &[Expr]| {
        items
          .iter()
          .map(try_eval_to_f64)
          .collect::<Option<Vec<f64>>>()
      };
      let (Some(phi), Some(theta), Some(sigma2)) =
        (coeffs(ar), coeffs(ma), try_eval_to_f64(var))
      else {
        return Ok(uneval());
      };
      if sigma2.is_nan() || sigma2 <= 0.0 {
        return Ok(uneval());
      }
      if !ar_is_stationary(&phi) {
        crate::emit_message(
          "ARMAProcess::nonwkst: The process is not weakly stationary.",
        );
        return Ok(uneval());
      }
      let Some(xs) = data
        .iter()
        .map(try_eval_to_f64)
        .collect::<Option<Vec<f64>>>()
      else {
        return Ok(uneval());
      };
      let Some(gamma) = arma_autocovariance(&phi, &theta, sigma2, xs.len())
      else {
        return Ok(uneval());
      };
      match toeplitz_gaussian_log_likelihood(&gamma, &xs) {
        Some(ll) => Ok(Expr::Real(ll)),
        None => Ok(uneval()),
      }
    }
    // n*Log[a] - a*Sum[x]
    ("ExponentialDistribution", [a]) => {
      let total = sum_expr()?;
      eval(&plus2(
        times2(int(-1), times2(total, a.clone())),
        times2(int(n), log_of(a.clone())),
      ))
    }
    // Constant densities: n*Log[density]
    ("UniformDistribution" | "DiscreteUniformDistribution", _)
      if densities.iter().all(is_numeric)
        && densities
          .iter()
          .all(|d| expr_to_string(d) == expr_to_string(&densities[0])) =>
    {
      eval(&times2(int(n), log_of(densities[0].clone())))
    }
    // Sum[x]*Log[1 - p] + n*Log[p]
    ("GeometricDistribution", [p]) => {
      let total = sum_expr()?;
      eval(&plus2(
        times2(total, log_of(minus2(int(1), p.clone()))),
        times2(int(n), log_of(p.clone())),
      ))
    }
    // Log[Product[Binomial[m, x]]] + (n*m - Sum[x])*Log[1 - p]
    //   + Sum[x]*Log[p]
    ("BinomialDistribution", [m @ Expr::Integer(_), p]) => {
      let total = sum_expr()?;
      let ways = times(
        data
          .iter()
          .map(|x| call("Binomial", vec![m.clone(), x.clone()]))
          .collect(),
      );
      eval(&plus(vec![
        log_of(ways),
        times2(
          minus2(times2(int(n), m.clone()), total.clone()),
          log_of(minus2(int(1), p.clone())),
        ),
        times2(total, log_of(p.clone())),
      ]))
    }
    // -n*m + Sum[x]*Log[m] - Sum[Log[x!]]
    ("PoissonDistribution", [m]) => {
      if !data
        .iter()
        .all(|e| matches!(e, Expr::Integer(v) if *v >= 0))
      {
        return Ok(uneval());
      }
      let total = sum_expr()?;
      let mut terms =
        vec![times2(int(-n), m.clone()), times2(total, log_of(m.clone()))];
      for x in data {
        let fact = eval(&factorial(x.clone()))?;
        if !matches!(fact, Expr::Integer(1)) {
          terms.push(times2(int(-1), log_of(fact)));
        }
      }
      eval(&plus(terms))
    }
    // zeros*Log[1 - p] + ones*Log[p] (raw: the evaluator would reorder
    // the Plus terms away from wolframscript's Log[1 - p] + 3*Log[p])
    ("BernoulliDistribution", [p]) => {
      let ones = data
        .iter()
        .filter(|e| matches!(e, Expr::Integer(1)))
        .count() as i128;
      let zeros = data
        .iter()
        .filter(|e| matches!(e, Expr::Integer(0)))
        .count() as i128;
      if ones + zeros != n {
        return Ok(uneval());
      }
      // Evaluate each term individually but keep the raw Plus order
      // (Log[1 - p] first): full evaluation reorders the sum away from
      // wolframscript's Log[1 - p] + 3*Log[p] / -Log[3/2] - 3*Log[3]
      let log_q = eval(&log_of(plus2(int(1), times2(int(-1), p.clone()))))?;
      let log_p = eval(&log_of(p.clone()))?;
      let term = |c: i128, l: Expr| -> Result<Expr, InterpreterError> {
        match c {
          1 => Ok(l),
          c => eval(&times2(int(c), l)),
        }
      };
      Ok(match (zeros, ones) {
        (0, o) => term(o, log_p)?,
        (z, 0) => term(z, log_q)?,
        (z, o) => plus2(term(z, log_q)?, term(o, log_p)?),
      })
    }
    // -1/2*(Sum[(x - m)^2] expanded)/s^2 - n*((Log[2] + Log[Pi])/2 + Log[s])
    ("NormalDistribution", params)
      if params.is_empty() || params.len() == 2 =>
    {
      let (m, s) = if params.is_empty() {
        (int(0), int(1))
      } else {
        (params[0].clone(), params[1].clone())
      };
      // Sum[(x_i - m)^2] expanded in ascending powers of m:
      // Sum[x^2] - 2*Sum[x]*m + n*m^2
      let sq_total = eval(&plus(
        data
          .iter()
          .map(|x| times2(x.clone(), x.clone()))
          .collect::<Vec<_>>(),
      ))?;
      let total = sum_expr()?;
      let poly = plus2(
        plus2(sq_total, times2(times2(int(-2), total), m.clone())),
        times2(int(n), times2(m.clone(), m.clone())),
      );
      let half_log_2pi = div2(plus2(log_of(int(2)), log_of(pi())), int(2));
      let result = plus2(
        times2(
          make_rational(-1, 2),
          div2(poly, times2(s.clone(), s.clone())),
        ),
        times2(int(-n), plus2(half_log_2pi, log_of(s.clone()))),
      );
      eval(&result)
    }
    _ => Ok(uneval()),
  }
}

// ─── Exact polynomial moments for Expectation ────────────────────────

/// Decompose `expr` as a polynomial in `var` with var-free coefficients:
/// returns (k, coeff) pairs. None when any term isn't c·var^k.
fn extract_polynomial_in_var(
  expr: &Expr,
  var: &str,
) -> Option<Vec<(i128, Expr)>> {
  let terms: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().cloned().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![(**left).clone(), (**right).clone()],
    _ => vec![expr.clone()],
  };
  let mut out: Vec<(i128, Expr)> = Vec::with_capacity(terms.len());
  for term in &terms {
    let (c, rest) = strip_constant_multiplier(term, var);
    let k = match &rest {
      Expr::Integer(1) => 0,
      Expr::Identifier(v) if v == var => 1,
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[0], Expr::Identifier(v) if v == var) =>
      {
        match &args[1] {
          Expr::Integer(k) if *k >= 1 => *k,
          _ => return None,
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(left.as_ref(), Expr::Identifier(v) if v == var) => {
        match right.as_ref() {
          Expr::Integer(k) if *k >= 1 => *k,
          _ => return None,
        }
      }
      _ if !contains_variable(&rest, var) => {
        // Fully constant term: fold rest into the coefficient
        out.push((0, times2(c, rest.clone())));
        continue;
      }
      _ => return None,
    };
    if !(0..=12).contains(&k) {
      return None;
    }
    out.push((k, c));
  }
  Some(out)
}

/// The k-th raw moment E[x^k] of a supported distribution, in
/// wolframscript's exact output form. Symbolic parameters return raw
/// (unevaluated) structures where evaluation would reshuffle the
/// factored shapes; numeric parameters evaluate.
fn distribution_raw_moment(
  dist_name: &str,
  dargs: &[Expr],
  k: i128,
) -> Option<Expr> {
  if k == 0 {
    return Some(int(1));
  }
  let numeric = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::Real(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };

  match dist_name {
    // E[x^k] = p for every k >= 1: the support is {0, 1}, so x^k = x.
    // (k == 0 is handled above, returning 1.)
    "BernoulliDistribution" if dargs.len() == 1 => Some(dargs[0].clone()),
    // E[x^k] = k!/lambda^k
    "ExponentialDistribution" if dargs.len() == 1 => {
      eval(&div2(int(fact(k)), pow2(dargs[0].clone(), int(k)))).ok()
    }
    // E[x^k] = (a^k + a^(k-1) b + ... + b^k)/(k + 1)
    "UniformDistribution" if dargs.len() == 1 => {
      let (a, b) = match &dargs[0] {
        Expr::List(bounds) if bounds.len() == 2 => {
          (bounds[0].clone(), bounds[1].clone())
        }
        _ => return None,
      };
      let term = |i: i128| -> Expr {
        // a^i * b^(k-i), omitting exponent-0/1 noise
        let pow_of = |base: &Expr, e: i128| match e {
          0 => None,
          1 => Some(base.clone()),
          e => Some(pow2(base.clone(), int(e))),
        };
        match (pow_of(&a, i), pow_of(&b, k - i)) {
          (Some(x), Some(y)) => times2(x, y),
          (Some(x), None) => x,
          (None, Some(y)) => y,
          (None, None) => int(1),
        }
      };
      let sum = plus((0..=k).rev().map(term).collect::<Vec<_>>());
      let result = div2(sum, int(k + 1));
      if numeric(&a) && numeric(&b) {
        eval(&result).ok()
      } else {
        Some(result)
      }
    }
    // E[x^k] = Sum[Binomial[k, j]*(j-1)!!*m^(k-j)*s^j, even j]
    "NormalDistribution" if dargs.is_empty() || dargs.len() == 2 => {
      let (m, s) = if dargs.is_empty() {
        (int(0), int(1))
      } else {
        (dargs[0].clone(), dargs[1].clone())
      };
      let all_numeric = numeric(&m) && numeric(&s);
      if !all_numeric {
        // Symbolic parameters: wolframscript's templates for k <= 4
        return match k {
          1 => Some(m),
          2 => {
            eval(&plus2(pow2(s.clone(), int(2)), pow2(m.clone(), int(2)))).ok()
          }
          // m*(m^2 + 3*s^2), kept raw so Times isn't distributed
          3 => Some(times2(
            m.clone(),
            plus2(
              pow2(m.clone(), int(2)),
              times2(int(3), pow2(s.clone(), int(2))),
            ),
          )),
          // m^4 + 6*m^2*s^2 + 3*s^4
          4 => Some(plus2(
            plus2(
              pow2(m.clone(), int(4)),
              times2(
                int(6),
                times2(pow2(m.clone(), int(2)), pow2(s.clone(), int(2))),
              ),
            ),
            times2(int(3), pow2(s.clone(), int(4))),
          )),
          // General order: E[X^k] = Σ_{j even} C(k,j) (j-1)!! m^(k-j) s^j.
          // wolframscript factors out m for odd k (every m-power is odd) and
          // leaves even k expanded, e.g.
          //   k=6 → m^6 + 15 m^4 s^2 + 45 m^2 s^4 + 15 s^6
          //   k=5 → m (m^4 + 10 m^2 s^2 + 15 s^4).
          _ => {
            let odd = k % 2 == 1;
            let mono = |c: i128, me: i128, se: i128| -> Expr {
              let mut factors: Vec<Expr> = Vec::new();
              if c != 1 {
                factors.push(int(c));
              }
              match me {
                0 => {}
                1 => factors.push(m.clone()),
                e => factors.push(pow2(m.clone(), int(e))),
              }
              match se {
                0 => {}
                1 => factors.push(s.clone()),
                e => factors.push(pow2(s.clone(), int(e))),
              }
              match factors.len() {
                0 => int(1),
                1 => factors.pop().unwrap(),
                _ => times(factors),
              }
            };
            let mut terms: Vec<Expr> = Vec::new();
            let mut c_kj = 1i128; // C(k, j)
            let mut fact2 = 1i128; // (j-1)!!, with (-1)!! = 1
            let mut j = 0i128;
            while j <= k {
              if j != 0 {
                c_kj = (c_kj * (k - j + 2)) / (j - 1);
                c_kj = (c_kj * (k - j + 1)) / j;
                fact2 *= j - 1;
              }
              let coeff = c_kj * fact2;
              let m_exp = if odd { k - 1 - j } else { k - j };
              terms.push(mono(coeff, m_exp, j));
              j += 2;
            }
            let inner = if terms.len() == 1 {
              terms.pop().unwrap()
            } else {
              plus(terms)
            };
            Some(if odd { times2(m.clone(), inner) } else { inner })
          }
        };
      }
      // Numeric parameters: exact binomial sum over central moments
      let pow_term = |base: &Expr, e: i128| -> Option<Expr> {
        // Omit unit factors — Power[0, 0] would be Indeterminate
        match e {
          0 => None,
          1 => Some(base.clone()),
          e => Some(pow2(base.clone(), int(e))),
        }
      };
      let mut terms: Vec<Expr> = Vec::new();
      let mut c_kj = 1i128; // binomial C(k,j)
      let mut fact2 = 1i128; // double factorial, (-1)! = 1
      for j in (0..=k).step_by(2) {
        if j != 0 {
          // C(k,j) = C(k,j-2) (k-j+2)/(j-1) (k-j+1)/j
          c_kj = (c_kj * (k - j + 2)) / (j - 1);
          c_kj = (c_kj * (k - j + 1)) / j;
          fact2 *= j - 1; // j = 2, 4, 6, ...
        }

        let c = c_kj * fact2;
        let mut factors = vec![int(c)];
        factors.extend(pow_term(&m, k - j));
        factors.extend(pow_term(&s, j));
        terms.push(times(factors));
      }
      eval(&plus(terms)).ok()
    }
    // E[x^k] = a*(1 + a)*...*(k - 1 + a)*b^k
    "GammaDistribution" if dargs.len() == 2 => {
      let (a, b) = (dargs[0].clone(), dargs[1].clone());
      let mut factors: Vec<Expr> = vec![a.clone()];
      for i in 1..k {
        factors.push(plus2(int(i), a.clone()));
      }
      factors.push(pow2(b.clone(), int(k)));
      let result = times(factors);
      if numeric(&a) && numeric(&b) {
        eval(&result).ok()
      } else {
        Some(result)
      }
    }
    // E[x^k] = E^(k m + k^2 s^2 / 2)
    "LogNormalDistribution" if dargs.len() == 2 => {
      let (m, s) = (dargs[0].clone(), dargs[1].clone());
      let exponent = plus2(
        times2(int(k), m),
        div2(times2(int(k * k), pow2(s, int(2))), int(2)),
      );
      eval(&pow2(e(), exponent)).ok()
    }
    // E[x^k] = b^k Gamma[1 + k/a]
    "WeibullDistribution" if dargs.len() == 2 => {
      let (a, b) = (dargs[0].clone(), dargs[1].clone());
      let result = times2(
        pow2(b.clone(), int(k)),
        gamma(plus2(int(1), div2(int(k), a.clone()))),
      );
      if numeric(&a) && numeric(&b) {
        eval(&result).ok()
      } else {
        Some(result)
      }
    }
    // E[x^k] = Pi^((k-1)/2) Gamma[(k+1)/2] / t^k. The Pi^((k-1)/2) prefactor
    // absorbs the Sqrt[Pi] from the Gamma, so the result is always a clean Pi
    // power (no residual square root).
    "HalfNormalDistribution" if dargs.len() == 1 => {
      let t = dargs[0].clone();
      let result = div2(
        times2(
          pow2(pi(), div2(int(k - 1), int(2))),
          gamma(div2(int(k + 1), int(2))),
        ),
        pow2(t, int(k)),
      );
      eval(&result).ok()
    }
    // E[x^k] = Sum[StirlingS2[k, j]*mu^j] (Touchard polynomial)
    "PoissonDistribution" if dargs.len() == 1 => {
      let mu = dargs[0].clone();
      // Stirling numbers of the second kind via the triangle recurrence
      let mut s2 = vec![vec![0i128; (k + 1) as usize]; (k + 1) as usize];
      s2[0][0] = 1;
      for n in 1..=(k as usize) {
        for j in 1..=n {
          s2[n][j] = s2[n - 1][j - 1] + (j as i128) * s2[n - 1][j];
        }
      }
      let terms: Vec<Expr> = (1..=(k as usize))
        .map(|j| {
          let c = s2[k as usize][j];
          let p = match j {
            1 => mu.clone(),
            j => pow2(mu.clone(), int(j as i128)),
          };
          if c == 1 { p } else { times2(int(c), p) }
        })
        .collect();
      eval(&plus(terms)).ok()
    }
    // ChiSquareDistribution[nu] = GammaDistribution[nu/2, 2], so
    // E[x^k] = 2^k*Pochhammer[nu/2, k] = Product_{i=0}^{k-1} (nu + 2 i).
    // wolframscript prints this as nu*(2 + nu)*(4 + nu)*...*(2(k-1) + nu).
    "ChiSquareDistribution" if dargs.len() == 1 => {
      let nu = dargs[0].clone();
      let mut factors: Vec<Expr> = Vec::with_capacity(k as usize);
      for i in 0..k {
        factors.push(if i == 0 {
          nu.clone()
        } else {
          plus2(int(2 * i), nu.clone())
        });
      }
      let result = times(factors);
      if numeric(&nu) {
        eval(&result).ok()
      } else {
        Some(result)
      }
    }
    _ => None,
  }
}

/// Exact expectation of a polynomial integrand: Sum[c_k * E[x^k]].
/// Single power terms with unit coefficient return the moment verbatim
/// (preserving raw factored templates); combinations evaluate.
fn polynomial_expectation(
  expr: &Expr,
  var: &str,
  dist_name: &str,
  dargs: &[Expr],
) -> Option<Expr> {
  let poly = extract_polynomial_in_var(expr, var)?;
  if poly.len() == 1 && matches!(&poly[0].1, Expr::Integer(1)) {
    return distribution_raw_moment(dist_name, dargs, poly[0].0);
  }
  let mut terms: Vec<Expr> = Vec::with_capacity(poly.len());
  for (k, c) in &poly {
    let moment = distribution_raw_moment(dist_name, dargs, *k)?;
    terms.push(times2(c.clone(), moment));
  }
  eval(&plus(terms)).ok()
}

// ─── TransformedDistribution ─────────────────────────────────────────

/// TransformedDistribution[a*x + b, x \[Distributed] dist] for numeric
/// rational a (nonzero) and b, folding linear transforms into the
/// distribution families wolframscript uses:
/// - NormalDistribution[m, s] -> NormalDistribution[b + a*m, |a|*s]
/// - UniformDistribution[{lo, hi}] -> sorted {a*lo + b, a*hi + b}
/// - ExponentialDistribution[l] (a > 0, b = 0) -> ExponentialDistribution[l/a]
/// - GammaDistribution[al, be] (a > 0, b = 0) -> GammaDistribution[al, a*be]
pub fn transformed_distribution_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    |args: &[Expr]| unevaluated("TransformedDistribution", args);
  if args.len() != 2 {
    return Ok(unevaluated(args));
  }
  let single = Expr::List(vec![args[1].clone()].into());
  if let Some(pairs) = super::derived_distributions::distributed_list(&args[1])
    .or_else(|| super::derived_distributions::distributed_list(&single))
    && !pairs.is_empty()
    && let Some(found) =
      super::derived_distributions::named_transform(&args[0], &pairs)
  {
    return Ok(found);
  }
  let (var, dist) = match &args[1] {
    Expr::FunctionCall { name, args: dargs }
      if name == "Distributed" && dargs.len() == 2 =>
    {
      match &dargs[0] {
        Expr::Identifier(v) => (v.clone(), dargs[1].clone()),
        _ => return Ok(unevaluated(args)),
      }
    }
    _ => return Ok(unevaluated(args)),
  };
  let (dist_name, dargs) = match &dist {
    Expr::FunctionCall { name, args: da } => (name.as_str(), da.as_slice()),
    _ => return Ok(unevaluated(args)),
  };

  // Linear transform a*x + b with exact numeric a (nonzero) and b.
  // extract_linear returns unevaluated Plus chains — fold them first.
  let (a, b) = match extract_linear(&args[0], &var) {
    Some((a, b)) => (eval(&a)?, eval(&b)?),
    None => return Ok(unevaluated(args)),
  };
  let as_frac = |e: &Expr| -> Option<(i128, i128)> {
    match e {
      Expr::Integer(n) => Some((*n, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          Some((*n, *d))
        } else {
          None
        }
      }
      _ => None,
    }
  };
  let (Some(af), Some(bf)) = (as_frac(&a), as_frac(&b)) else {
    return Ok(unevaluated(args));
  };
  if af.0 == 0 {
    return Ok(unevaluated(args));
  }
  let a_positive = af.0 > 0;

  let linear = |e: &Expr| -> Result<Expr, InterpreterError> {
    // a*e + b
    eval(&plus2(times2(a.clone(), e.clone()), b.clone()))
  };

  match (dist_name, dargs) {
    ("NormalDistribution", [m, s]) => {
      let new_m = linear(m)?;
      let abs_a = frac_to_rational_expr((af.0.abs(), af.1));
      let new_s = eval(&times2(abs_a, s.clone()))?;
      Ok(call("NormalDistribution", vec![new_m, new_s]))
    }
    ("NormalDistribution", []) => {
      let new_m = eval(&b.clone())?;
      let new_s = frac_to_rational_expr((af.0.abs(), af.1));
      Ok(call("NormalDistribution", vec![new_m, new_s]))
    }
    ("UniformDistribution", [Expr::List(bounds)]) if bounds.len() == 2 => {
      let p = linear(&bounds[0])?;
      let q = linear(&bounds[1])?;
      let (lo, hi) = if a_positive { (p, q) } else { (q, p) };
      Ok(call(
        "UniformDistribution",
        vec![Expr::List(vec![lo, hi].into())],
      ))
    }
    ("ExponentialDistribution", [l]) if a_positive && bf.0 == 0 => {
      let new_l = eval(&div2(l.clone(), a.clone()))?;
      Ok(call1("ExponentialDistribution", new_l))
    }
    ("GammaDistribution", [al, be]) if a_positive && bf.0 == 0 => {
      let new_be = eval(&times2(a.clone(), be.clone()))?;
      Ok(call("GammaDistribution", vec![al.clone(), new_be]))
    }
    _ => Ok(unevaluated(args)),
  }
}

fn frac_to_rational_expr(f: (i128, i128)) -> Expr {
  if f.1 == 1 {
    Expr::Integer(f.0)
  } else {
    make_rational(f.0, f.1)
  }
}

// ─── MultinormalDistribution ─────────────────────────────────────────

/// PDF[MultinormalDistribution[mu, sigma], {v...}] for diagonal
/// covariance matrices, in wolframscript's printed form. The exponent's
/// term styles are position-dependent (the first non-unit-variance term
/// prints as -1/q*v^2, later ones as -v^2/q), so the structure mirrors
/// what the parser builds for those strings.
fn pdf_multinormal(dargs: &[Expr], x: &Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    call(
      "PDF",
      vec![unevaluated("MultinormalDistribution", dargs), x.clone()],
    )
  };
  let [Expr::List(mu), Expr::List(sigma)] = dargs else {
    return Ok(unevaluated());
  };
  let vars = match &x {
    Expr::List(vars) if vars.len() == mu.len() => vars,
    _ => return Ok(unevaluated()),
  };
  let k = mu.len();
  if !(2..=3).contains(&k) || sigma.len() != k {
    return Ok(unevaluated());
  }

  // Diagonal covariance with positive integer variances
  let mut variances: Vec<i128> = Vec::with_capacity(k);
  for (i, row) in sigma.iter().enumerate() {
    let cols = match row {
      Expr::List(cols) if cols.len() == k => cols,
      _ => return Ok(unevaluated()),
    };
    for (j, e) in cols.iter().enumerate() {
      match e {
        Expr::Integer(v) if i == j && *v >= 1 => variances.push(*v),
        Expr::Integer(0) if i != j => {}
        _ => return Ok(unevaluated()),
      }
    }
  }

  let square = |e: Expr| pow2(e, int(2));

  // (v - mu): canonical (-mu + v), or just v for a zero mean
  let centered = |i: usize| -> Result<Expr, InterpreterError> {
    if matches!(&mu[i], Expr::Integer(0)) {
      Ok(vars[i].clone())
    } else {
      eval(&plus2(times2(int(-1), mu[i].clone()), vars[i].clone()))
    }
  };

  let mut terms: Vec<Expr> = Vec::with_capacity(k);
  let mut first_scaled_seen = false;
  for i in 0..k {
    let sq = square(centered(i)?);
    let term = if variances[i] == 1 {
      neg1(sq)
    } else if !first_scaled_seen {
      first_scaled_seen = true;
      times2(make_rational(-1, variances[i]), sq)
    } else {
      neg1(div2(sq, int(variances[i])))
    };
    terms.push(term);
  }
  let exponent = div2(plus(terms), int(2));
  let e_pow = pow2(id_expr("E"), exponent);

  // Normalizer: (2*Pi)^(k/2) * Sqrt[det]
  let det: i128 = variances.iter().product();
  let denominator = if k == 2 {
    // 2*Pi, 2*Sqrt[det]*Pi, or (2*sqrt)*Pi when det is a perfect square
    let sqrt_det = eval(&call1("Sqrt", int(det)))?;
    match &sqrt_det {
      Expr::Integer(s) => times2(int(2 * s), pi()),
      _ => times(vec![int(2), sqrt_det, pi()]),
    }
  } else {
    // k == 3: 2*Sqrt[2*det]*Pi^(3/2)
    let sqrt_part = eval(&call1("Sqrt", int(2 * det)))?;
    let pi_pow = pow2(pi(), make_rational(3, 2));
    match &sqrt_part {
      Expr::Integer(s) => times(vec![int(2 * s), pi_pow]),
      _ => times(vec![int(2), sqrt_part, pi_pow]),
    }
  };
  let result = div2(e_pow, denominator);

  // The form above is built to mirror wolframscript's printed PDF for a
  // symbolic point ({x, y} → E^((-x^2 - y^2)/2)/(2*Pi)). At a fully numeric
  // point it still contains unevaluated pieces such as 0^2 or 1^2, so reduce
  // it to a closed numeric value (e.g. {0, 0} → 1/(2*Pi)) to match WL.
  let point_is_numeric = vars.iter().all(|v| {
    matches!(
      v,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(v, Expr::FunctionCall { name, .. } if name == "Rational")
  });
  if point_is_numeric {
    return eval(&result);
  }
  Ok(result)
}

// ─── EmpiricalDistribution / DataDistribution ────────────────────────

fn as_exact_frac(e: &Expr) -> Option<(i128, i128)> {
  match e {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some((*n, *d))
      } else {
        None
      }
    }
    _ => None,
  }
}

fn frac_cmp(a: (i128, i128), b: (i128, i128)) -> std::cmp::Ordering {
  (a.0 * b.1).cmp(&(b.0 * a.1))
}

/// EmpiricalDistribution[{data}] / EmpiricalDistribution[{w…} -> {data…}]
/// — wolframscript's container
/// DataDistribution["Empirical", {weights, sorted values, False}, 1, n]:
/// equal values merge, their weights add up, and the weights are
/// normalized to sum to 1 (exactly for exact weights).
pub fn empirical_distribution_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("EmpiricalDistribution", args);
  if args.len() != 1 {
    return Ok(unevaluated(args));
  }
  let (weights, data): (Vec<Expr>, &[Expr]) = match &args[0] {
    Expr::List(items) if !items.is_empty() => {
      (vec![Expr::Integer(1); items.len()], items.as_slice())
    }
    Expr::Rule {
      pattern,
      replacement,
    } => match (pattern.as_ref(), replacement.as_ref()) {
      (Expr::List(w), Expr::List(d)) if !d.is_empty() && w.len() == d.len() => {
        (w.to_vec(), d.as_slice())
      }
      _ => return Ok(unevaluated(args)),
    },
    _ => return Ok(unevaluated(args)),
  };
  // Complex numbers and rows of different lengths are no data.
  let row = |v: &Expr| match v {
    Expr::List(items) => Some(items.len()),
    _ => None,
  };
  if data.iter().any(|v| {
    row(v) != row(&data[0])
      || (crate::functions::predicate_ast::is_numeric_q(v)
        && try_eval_to_f64(v).is_none())
  }) {
    let held = unevaluated(args);
    crate::emit_message(&crate::syntax::format_message_slots(
      "EmpiricalDistribution::invldgd: The input data {} should be a vector, \
       a matrix or a valid TemporalData object.",
      &[&held],
    ));
    return Ok(held);
  }
  let dimension = match row(&data[0]) {
    Some(n @ 1..) => n as i128,
    _ => 1,
  };
  // Outcomes that are no numbers stand in the canonical order.
  if data.iter().any(|v| try_eval_to_f64(v).is_none())
    && weights
      .iter()
      .all(|w| try_eval_to_f64(w).is_some_and(|w| w >= 0.0))
  {
    let mut entries: Vec<(Expr, Expr)> =
      data.iter().cloned().zip(weights).collect();
    crate::functions::list_helpers_ast::sort_by_tolerant(
      &mut entries,
      |a, b| {
        crate::functions::list_helpers_ast::sorting::canonical_cmp(&a.0, &b.0)
      },
    );
    let mut merged: Vec<(Expr, Expr)> = Vec::new();
    for (value, weight) in entries {
      match merged.last_mut() {
        Some((v, w)) if crate::evaluator::expr_equal(v, &value) => {
          *w = eval(&plus2(w.clone(), weight))?;
        }
        _ => merged.push((value, weight)),
      }
    }
    let total = eval(&call(
      "Plus",
      merged.iter().map(|(_, w)| w.clone()).collect(),
    ))?;
    let (values, shares): (Vec<Expr>, Vec<Expr>) = merged.into_iter().unzip();
    let shares = shares
      .into_iter()
      .map(|w| eval(&div2(w, total.clone())))
      .collect::<Result<Vec<_>, _>>()?;
    return Ok(call(
      "DataDistribution",
      vec![
        Expr::String("Empirical".to_string()),
        Expr::List(
          vec![
            Expr::List(shares.into()),
            Expr::List(values.into()),
            bool_expr(false),
          ]
          .into(),
        ),
        Expr::Integer(dimension),
        Expr::Integer(data.len() as i128),
      ],
    ));
  }
  // (numeric key for ordering, value as given, weight)
  let mut entries: Vec<(f64, Expr, Expr)> = Vec::with_capacity(data.len());
  for (value, weight) in data.iter().zip(weights) {
    let Some(key) = try_eval_to_f64(value) else {
      return Ok(unevaluated(args));
    };
    if try_eval_to_f64(&weight).is_none_or(|w| w < 0.0) {
      return Ok(unevaluated(args));
    }
    entries.push((key, value.clone(), weight));
  }
  entries
    .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
  let mut merged: Vec<(f64, Expr, Expr)> = Vec::new();
  for (key, value, weight) in entries {
    match merged.last_mut() {
      Some((k, _, w)) if *k == key => *w = eval(&plus2(w.clone(), weight))?,
      _ => merged.push((key, value, weight)),
    }
  }
  let total = eval(&Expr::FunctionCall {
    name: "Plus".to_string(),
    args: merged.iter().map(|(_, _, w)| w.clone()).collect(),
  })?;
  // Inexact data makes the weights machine numbers too.
  let inexact = merged
    .iter()
    .any(|(_, v, _)| crate::functions::math_ast::contains_inexact_real(v));
  let mut normalized = Vec::with_capacity(merged.len());
  for (_, _, w) in &merged {
    let weight = div2(w.clone(), total.clone());
    normalized.push(eval(&if inexact {
      call("N", vec![weight])
    } else {
      weight
    })?);
  }
  Ok(call(
    "DataDistribution",
    vec![
      str_expr("Empirical"),
      Expr::List(
        vec![
          Expr::List(normalized.into()),
          Expr::List(merged.into_iter().map(|(_, v, _)| v).collect()),
          bool_expr(false),
        ]
        .into(),
      ),
      Expr::Integer(1),
      Expr::Integer(data.len() as i128),
    ],
  ))
}

// ─── HistogramDistribution ────────────────────────────────────────────

fn frac_reduce(mut n: i128, mut d: i128) -> (i128, i128) {
  if d < 0 {
    n = -n;
    d = -d;
  }
  let mut a = n.abs().max(1);
  let mut b = d;
  while b != 0 {
    let t = b;
    b = a % b;
    a = t;
  }
  let g = a.max(1);
  (n / g, d / g)
}

fn frac_expr((n, d): (i128, i128)) -> Expr {
  if d == 1 {
    Expr::Integer(n)
  } else {
    make_rational(n, d)
  }
}

/// `HistogramDistribution[data]` / `HistogramDistribution[data, {w}]` —
/// wolframscript's container `DataDistribution["Histogram",
/// {densities, bin edges}, 1, n]`. The bins follow the same rules as
/// `HistogramList`: automatic binning (and an explicit width whose bins are
/// *centered* on commensurate data) reports machine-real densities and
/// edges, while an explicit exact width anchored at multiples of `w` stays
/// exact (`{{1/10, 3/10, 1/10}, {0, 2, 4, 6}}`). The densities are
/// count/(n·w), so empty interior bins carry weight `0.`.
pub fn histogram_distribution_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("HistogramDistribution", args));
  let (data, width_spec) = match args {
    [Expr::List(d)] if !d.is_empty() => (d, None),
    [Expr::List(d), Expr::List(spec)] if !d.is_empty() && spec.len() == 1 => {
      (d, Some(&spec[0]))
    }
    _ => return unevaluated(),
  };
  let Some(values) = data.iter().map(expr_to_f64).collect::<Option<Vec<f64>>>()
  else {
    // Multivariate (matrix) data is not implemented yet: stay silently
    // symbolic. Anything else — symbolic entries, non-numbers — is invalid
    // input and warns like wolframscript.
    if !data.iter().all(|d| matches!(d, Expr::List(_))) {
      let call = unevaluated()?;
      crate::emit_message_to_stdout(&format!(
        "HistogramDistribution::invldd: The input data {} should be a vector \
         or a matrix of real numbers or a valid TemporalData object.",
        crate::syntax::format_expr(&call, crate::syntax::ExprForm::Output)
      ));
    }
    return unevaluated();
  };
  let n = values.len() as i128;

  let data_distribution = |weights: Vec<Expr>, edges: Vec<Expr>| {
    Ok(call(
      "DataDistribution",
      vec![
        str_expr("Histogram"),
        Expr::List(
          vec![Expr::List(weights.into()), Expr::List(edges.into())].into(),
        ),
        Expr::Integer(1),
        Expr::Integer(n),
      ],
    ))
  };

  // Exact path: an explicit exact width over exact data whose bins anchor at
  // multiples of w (i.e. NOT the value-centered layout, which wolframscript
  // reports in machine reals like HistogramList does).
  if let Some(wexpr) = width_spec
    && let Some(w) = as_exact_frac(wexpr)
    && w.0 > 0
    && let Some(exact) = data
      .iter()
      .map(as_exact_frac)
      .collect::<Option<Vec<(i128, i128)>>>()
  {
    let spread = exact
      .iter()
      .any(|v| frac_cmp(*v, exact[0]) != std::cmp::Ordering::Equal);
    // v/w is an integer iff (vn·wd) divides evenly by (vd·wn).
    let centered =
      spread && exact.iter().all(|v| (v.0 * w.1) % (v.1 * w.0) == 0);
    if !centered {
      // Quotient v/w as a reduced fraction, and its floor.
      let quot = |v: (i128, i128)| frac_reduce(v.0 * w.1, v.1 * w.0);
      let floor_div = |(qn, qd): (i128, i128)| qn.div_euclid(qd);
      let mn = *exact
        .iter()
        .min_by(|a, b| frac_cmp(**a, **b))
        .expect("nonempty");
      let mx = *exact
        .iter()
        .max_by(|a, b| frac_cmp(**a, **b))
        .expect("nonempty");
      let k_lo = floor_div(quot(mn));
      let (qn, qd) = quot(mx);
      // ceil(mx/w), bumped one bin when mx lands exactly on an edge so the
      // maximum stays strictly inside the last bin.
      let k_hi = if qd == 1 {
        qn + 1
      } else {
        qn.div_euclid(qd) + 1
      };
      let num_bins = (k_hi - k_lo).max(1) as usize;
      let mut counts = vec![0i128; num_bins];
      for v in &exact {
        let idx = floor_div(quot(*v)) - k_lo;
        if (0..num_bins as i128).contains(&idx) {
          counts[idx as usize] += 1;
        }
      }
      // Density = count / (n·w); edge_i = (k_lo + i)·w.
      let weights: Vec<Expr> = counts
        .iter()
        .map(|c| frac_expr(frac_reduce(c * w.1, n * w.0)))
        .collect();
      let edges: Vec<Expr> = (0..=num_bins as i128)
        .map(|i| frac_expr(frac_reduce((k_lo + i) * w.0, w.1)))
        .collect();
      return data_distribution(weights, edges);
    }
  }

  // Machine-real path: automatic binning, a non-exact width, or the
  // value-centered layout.
  let dx_opt = match width_spec.map(|e| expr_to_f64(e).filter(|v| *v > 0.0)) {
    None => None,
    Some(Some(dx)) => Some(dx),
    Some(None) => return unevaluated(),
  };
  let (min_val, max_val, dx, _) =
    crate::functions::list_helpers_ast::wl_bin_spec(&values, dx_opt);
  let num_bins = ((max_val - min_val) / dx + 1e-9).floor().max(1.0) as usize;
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
  let weights: Vec<Expr> = counts
    .iter()
    .map(|c| Expr::Real(*c as f64 / (n as f64 * dx)))
    .collect();
  let edges: Vec<Expr> = (0..=num_bins)
    .map(|i| Expr::Real(min_val + i as f64 * dx))
    .collect();
  data_distribution(weights, edges)
}

/// Extract (densities, bin edges) from a histogram DataDistribution
/// (`dargs = ["Histogram", {weights, edges}, 1, n]`).
fn histogram_parts(
  dargs: &[Expr],
) -> Option<(crate::ExprList, crate::ExprList)> {
  if dargs.len() != 4 {
    return None;
  }
  match &dargs[0] {
    Expr::String(s) | Expr::Identifier(s) if s == "Histogram" => {}
    _ => return None,
  }
  let inner = match &dargs[1] {
    Expr::List(items) if items.len() == 2 => items,
    _ => return None,
  };
  match (&inner[0], &inner[1]) {
    (Expr::List(w), Expr::List(e))
      if !w.is_empty() && e.len() == w.len() + 1 =>
    {
      Some((w.clone(), e.clone()))
    }
    _ => None,
  }
}

/// PDF (density sum) or CDF (per-bin ramp sum) of a histogram
/// DataDistribution, in wolframscript's Boole form:
///
/// PDF: Σ wᵢ·Boole[loᵢ ≤ x < hiᵢ]
/// CDF: Boole[x ≥ last] + Σ (cumᵢ + wᵢ·(x − loᵢ))·Boole[loᵢ ≤ x < hiᵢ]
///
/// where cumᵢ accumulates wᵢ·widthᵢ in the stored arithmetic (machine reals
/// or exact rationals). A numeric point collapses to its value through
/// ordinary evaluation.
fn histogram_pdf_cdf(
  dargs: &[Expr],
  x: &Expr,
  cumulative: bool,
) -> Option<Result<Expr, InterpreterError>> {
  let (weights, edges) = histogram_parts(dargs)?;
  let boole = |cond: Expr| call1("Boole", cond);
  // At a numeric point the sum is evaluated down to its value; at a symbolic
  // point the built form is returned as-is, preserving wolframscript's term
  // order (CDF leads with Boole[x >= last] and the bins follow ascending),
  // which ordinary Plus canonicalization would reshuffle.
  let numeric_point = expr_to_f64(x);
  // PDF at a numeric point is a direct bin lookup: the stored density inside
  // a bin, and the *exact* integer 0 outside the support (wolframscript
  // returns 0, not 0., even for a real point).
  if let Some(xf) = numeric_point
    && !cumulative
  {
    let ef = |e: &Expr| expr_to_f64(e);
    for (i, w) in weights.iter().enumerate() {
      let (Some(lo), Some(hi)) = (ef(&edges[i]), ef(&edges[i + 1])) else {
        return Some(Ok(Expr::Integer(0)));
      };
      if lo <= xf && xf < hi {
        return Some(Ok(w.clone()));
      }
    }
    return Some(Ok(Expr::Integer(0)));
  }
  // Flat Times/Plus FunctionCalls: the display of the raw (uncanonicalized)
  // tree matches wolframscript's, e.g. `(3*(-2 + x))/10` and `(x*Boole[…])/10`.
  let build = || -> Result<Expr, InterpreterError> {
    let mut terms: Vec<Expr> = Vec::new();
    if cumulative {
      terms.push(boole(comparison(
        x.clone(),
        ComparisonOp::GreaterEqual,
        edges[edges.len() - 1].clone(),
      )));
    }
    let mut cum: Expr = int(0);
    for (i, w) in weights.iter().enumerate() {
      let (lo, hi) = (edges[i].clone(), edges[i + 1].clone());
      let cond = comparison3(
        lo.clone(),
        ComparisonOp::LessEqual,
        x.clone(),
        ComparisonOp::Less,
        hi.clone(),
      );
      if cumulative {
        let is_zero = |e: &Expr| {
          matches!(e, Expr::Integer(0))
            || matches!(e, Expr::Real(r) if *r == 0.0)
        };
        // w·(x - lo), displayed `w*(-lo + x)` (bare `w*x` when lo is 0).
        let ramp_offset = if is_zero(&lo) {
          x.clone()
        } else {
          plus(vec![eval(&times2(int(-1), lo.clone()))?, x.clone()])
        };
        // (cum + w·(x - lo))·Boole[…]; the first bin has no accumulated mass.
        terms.push(if is_zero(&cum) {
          times(vec![w.clone(), ramp_offset, boole(cond)])
        } else {
          times(vec![
            plus(vec![cum.clone(), times(vec![w.clone(), ramp_offset])]),
            boole(cond),
          ])
        });
        cum = eval(&plus2(cum, times2(w.clone(), minus2(hi, lo))))?;
      } else {
        terms.push(times(vec![w.clone(), boole(cond)]));
      }
    }
    let sum = plus(terms);
    if numeric_point.is_some() {
      // The bins outside the point contribute `w*0` with an approximate
      // weight `w`; the result stays an approximate number even when every
      // such term collapses against the exact `Boole` zeros.
      let value = eval(&sum)?;
      let approximate = weights.iter().any(|w| matches!(w, Expr::Real(_)));
      Ok(match value {
        Expr::Integer(n) if approximate => Expr::Real(n as f64),
        other => other,
      })
    } else {
      Ok(sum)
    }
  };
  Some(build())
}

/// Mean (k = 1) or raw second moment (k = 2) of a histogram
/// DataDistribution: Σ probᵢ·midᵢ and Σ probᵢ·(midᵢ² + widthᵢ²/12) with
/// probᵢ = wᵢ·widthᵢ, accumulated left-to-right in the stored arithmetic so
/// machine-real results match wolframscript bit-for-bit.
fn histogram_moment(dargs: &[Expr], k: u32) -> Option<Expr> {
  let (weights, edges) = histogram_parts(dargs)?;
  // Exact path when every stored part is an integer/rational.
  let exact_w: Option<Vec<(i128, i128)>> =
    weights.iter().map(as_exact_frac).collect();
  let exact_e: Option<Vec<(i128, i128)>> =
    edges.iter().map(as_exact_frac).collect();
  if let (Some(ws), Some(es)) = (exact_w, exact_e) {
    let mul = |a: (i128, i128), b: (i128, i128)| -> Option<(i128, i128)> {
      Some(frac_reduce(a.0.checked_mul(b.0)?, a.1.checked_mul(b.1)?))
    };
    let add = |a: (i128, i128), b: (i128, i128)| -> Option<(i128, i128)> {
      Some(frac_reduce(
        a.0.checked_mul(b.1)?.checked_add(b.0.checked_mul(a.1)?)?,
        a.1.checked_mul(b.1)?,
      ))
    };
    let mut m = (0i128, 1i128);
    for (i, w) in ws.iter().enumerate() {
      let width = add(es[i + 1], (-es[i].0, es[i].1))?;
      let prob = mul(*w, width)?;
      let mid = mul(add(es[i], es[i + 1])?, (1, 2))?;
      let term = match k {
        1 => mul(prob, mid)?,
        2 => mul(
          prob,
          add(mul(mid, mid)?, mul(mul(width, width)?, (1, 12))?)?,
        )?,
        _ => return None,
      };
      m = add(m, term)?;
    }
    return Some(frac_expr(m));
  }
  // Machine-real path, accumulated left-to-right.
  let to_f64 = expr_to_f64;
  let ws: Option<Vec<f64>> = weights.iter().map(to_f64).collect();
  let es: Option<Vec<f64>> = edges.iter().map(to_f64).collect();
  let (ws, es) = (ws?, es?);
  let mut m = 0.0;
  for (i, w) in ws.iter().enumerate() {
    let width = es[i + 1] - es[i];
    let prob = w * width;
    let mid = f64::midpoint(es[i], es[i + 1]);
    m += match k {
      1 => prob * mid,
      2 => prob * (mid * mid + width * width / 12.0),
      _ => return None,
    };
  }
  Some(Expr::Real(m))
}

/// Extract (weights, values) from an empirical DataDistribution.
fn data_distribution_parts(
  dargs: &[Expr],
) -> Option<(Vec<(i128, i128)>, Vec<(i128, i128)>)> {
  if dargs.len() != 4 {
    return None;
  }
  match &dargs[0] {
    Expr::String(s) if s == "Empirical" => {}
    _ => return None,
  }
  let inner = match &dargs[1] {
    Expr::List(items) if items.len() == 3 => items,
    _ => return None,
  };
  let (w_list, v_list) = match (&inner[0], &inner[1]) {
    (Expr::List(w), Expr::List(v)) if w.len() == v.len() => (w, v),
    _ => return None,
  };
  let mut weights = Vec::with_capacity(w_list.len());
  let mut values = Vec::with_capacity(v_list.len());
  for (w, v) in w_list.iter().zip(v_list.iter()) {
    weights.push(as_exact_frac(w)?);
    values.push(as_exact_frac(v)?);
  }
  Some((weights, values))
}

/// Mean (k = 1) or raw second moment (k = 2) of an empirical
/// distribution, exactly.
pub fn data_distribution_moment(dargs: &[Expr], k: u32) -> Option<Expr> {
  // A histogram DataDistribution has its own (continuous, per-bin) moments.
  if let Some(m) = histogram_moment(dargs, k) {
    return Some(m);
  }
  let (weights, values) = empirical_points(dargs)?;
  let terms: Vec<Expr> = weights
    .into_iter()
    .zip(values)
    .map(|(w, v)| times2(w, pow2(v, Expr::Integer(k as i128))))
    .collect();
  eval(&Expr::FunctionCall {
    name: "Plus".to_string(),
    args: terms.into(),
  })
  .ok()
}

/// The (weights, values) of an empirical DataDistribution as given —
/// exact or machine numbers alike.
pub(crate) fn empirical_points(
  dargs: &[Expr],
) -> Option<(Vec<Expr>, Vec<Expr>)> {
  if dargs.len() != 4
    || !matches!(&dargs[0], Expr::String(s) if s == "Empirical")
  {
    return None;
  }
  let Expr::List(inner) = &dargs[1] else {
    return None;
  };
  match inner.as_slice() {
    [Expr::List(w), Expr::List(v), _] if w.len() == v.len() => {
      Some((w.to_vec(), v.to_vec()))
    }
    _ => None,
  }
}

/// PDF (point mass) and CDF (left-closed step sum) at a numeric point.
fn data_distribution_pdf_cdf(
  dargs: &[Expr],
  x: &Expr,
  cumulative: bool,
) -> Option<Expr> {
  // Up to a symbol: the weights of the values that turn out not to be above.
  if cumulative
    && !crate::functions::predicate_ast::is_numeric_q(x)
    && !matches!(x, Expr::List(_))
  {
    let (weights, values) = empirical_points(dargs)?;
    let terms = weights
      .into_iter()
      .zip(values)
      .map(|(w, v)| {
        times2(
          w,
          call1("Boole", comparison(v, ComparisonOp::LessEqual, x.clone())),
        )
      })
      .collect();
    return eval(&plus(terms)).ok();
  }
  // Exact data gives an exact probability, also at a machine point.
  let Some((weights, values)) = data_distribution_parts(dargs) else {
    return data_distribution_pdf_cdf_numeric(dargs, x, cumulative);
  };
  let exact_x = as_exact_frac(x);
  let machine_x = if exact_x.is_none() {
    Some(try_eval_to_f64(x)?)
  } else {
    None
  };
  let mut num: i128 = 0;
  let mut den: i128 = 1;
  for (w, v) in weights.iter().zip(values.iter()) {
    let ordering = match (exact_x, machine_x) {
      (Some(xf), _) => frac_cmp(*v, xf),
      (None, Some(xf)) => (v.0 as f64 / v.1 as f64)
        .partial_cmp(&xf)
        .unwrap_or(std::cmp::Ordering::Greater),
      _ => return None,
    };
    let include = if cumulative {
      ordering != std::cmp::Ordering::Greater
    } else {
      ordering == std::cmp::Ordering::Equal
    };
    if include {
      num = num * w.1 + w.0 * den;
      den *= w.1;
    }
  }
  let g = {
    let (mut a, mut b) = (num.abs().max(1), den.abs());
    while b != 0 {
      let t = b;
      b = a % b;
      a = t;
    }
    a.max(1)
  };
  let (num, den) = (num / g, den / g);
  Some(if den == 1 {
    Expr::Integer(num)
  } else {
    make_rational(num, den)
  })
}

/// PDF / CDF of an empirical distribution with machine-number values or
/// at a machine-number point: the weights of the matching values, summed
/// to a machine number.
fn data_distribution_pdf_cdf_numeric(
  dargs: &[Expr],
  x: &Expr,
  cumulative: bool,
) -> Option<Expr> {
  let (weights, values) = empirical_points(dargs)?;
  let xf = try_eval_to_f64(x)?;
  let mut total = 0.0;
  let mut included = 0;
  for (w, v) in weights.iter().zip(values.iter()) {
    let (w, v) = (try_eval_to_f64(w)?, try_eval_to_f64(v)?);
    if (cumulative && v <= xf) || (!cumulative && v == xf) {
      total += w;
      included += 1;
    }
  }
  // No mass is the exact 0, and the CDF from the largest value on the
  // exact 1.
  Some(if included == 0 {
    Expr::Integer(0)
  } else if cumulative && included == values.len() {
    Expr::Integer(1)
  } else {
    Expr::Real(total)
  })
}

// ─── ProductDistribution ─────────────────────────────────────────────

/// `PDF[ProductDistribution[d1, …], {x1, …}]` for components whose density
/// is a plain expression or a single `Piecewise` piece over a default of 0:
/// the product of the densities, held to the conjunction of their supports.
/// A `{d, n}` component stands for `n` copies of `d`.
fn pdf_product_general(dargs: &[Expr], x: &Expr) -> Expr {
  let unevaluated_call = || {
    call(
      "PDF",
      vec![unevaluated("ProductDistribution", dargs), x.clone()],
    )
  };
  let mut comps: Vec<Expr> = Vec::new();
  for d in dargs {
    match d {
      Expr::List(spec) if spec.len() == 2 => match &spec[1] {
        Expr::Integer(n) if *n >= 1 && *n <= 64 => {
          comps.extend(std::iter::repeat_n(spec[0].clone(), *n as usize));
        }
        _ => return unevaluated_call(),
      },
      _ => comps.push(d.clone()),
    }
  }
  let Expr::List(vars) = x else {
    return unevaluated_call();
  };
  if vars.len() != comps.len() {
    return unevaluated_call();
  }
  let mut values = Vec::new();
  let mut conds = Vec::new();
  // Densities with a branch on either side of a point.
  let mut two_sided: Vec<[Expr; 3]> = Vec::new();
  for (comp, v) in comps.iter().zip(vars.iter()) {
    if distribution_kind(comp).is_none() {
      return unevaluated_call();
    }
    let Ok(density) = pdf_ast(&[comp.clone(), v.clone()]) else {
      return unevaluated_call();
    };
    match &density {
      Expr::FunctionCall { name, .. } if name == "PDF" => {
        return unevaluated_call();
      }
      Expr::FunctionCall { name, args }
        if name == "Piecewise" && args.len() == 2 =>
      {
        let Expr::List(pieces) = &args[0] else {
          return unevaluated_call();
        };
        let [Expr::List(piece)] = pieces.as_slice() else {
          return unevaluated_call();
        };
        if piece.len() != 2 {
          return unevaluated_call();
        }
        if !matches!(&args[1], Expr::Integer(0)) {
          two_sided.push([piece[0].clone(), args[1].clone(), piece[1].clone()]);
          continue;
        }
        values.push(piece[0].clone());
        conds.push(piece[1].clone());
      }
      _ => values.push(density),
    }
  }
  if !two_sided.is_empty() {
    if !conds.is_empty() || two_sided.len() > 4 {
      return unevaluated_call();
    }
    // Every choice of sides, the first component changing fastest; all on
    // the other side is what is left.
    let last = (1usize << two_sided.len()) - 1;
    let mut pieces = Vec::with_capacity(last);
    let mut default = int(0);
    for choice in 0..=last {
      let mut product = values.clone();
      let mut held = Vec::with_capacity(two_sided.len());
      for (i, [on, off, cond]) in two_sided.iter().enumerate() {
        if choice >> i & 1 == 0 {
          product.push(on.clone());
          held.push(cond.clone());
        } else {
          product.push(off.clone());
          held.push(call1("Not", cond.clone()));
        }
      }
      let product = times(product);
      if choice == last {
        default = product;
      } else if held.len() == 1 {
        pieces.push((product, held.remove(0)));
      } else {
        pieces.push((product, call("And", held)));
      }
    }
    return crate::evaluator::evaluate_expr_to_expr(&piecewise(
      pieces, default,
    ))
    .unwrap_or_else(|_| unevaluated_call());
  }
  let Ok(value) = crate::evaluator::evaluate_expr_to_expr(&times(values))
  else {
    return unevaluated_call();
  };
  if conds.is_empty() {
    return value;
  }
  let cond = if conds.len() == 1 {
    conds.remove(0)
  } else {
    call("And", conds)
  };
  crate::evaluator::evaluate_expr_to_expr(&piecewise(
    vec![(value, cond)],
    int(0),
  ))
  .unwrap_or_else(|_| unevaluated_call())
}

/// The density of a product of two distributions where one coordinate is a
/// machine number: its factor is a number `c` times the density of the other
/// one, whose support `y >= 0` then becomes the exception,
/// `Piecewise[{{0., y < 0}}, c*2/E^(2*y)]`.
fn product_density_at_reals(
  dargs: &[Expr],
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let (Expr::List(point), [_, _]) = (x, dargs) else {
    return Ok(None);
  };
  let [a, b] = &point[..] else {
    return Ok(None);
  };
  let (number, other) = match (a, b) {
    (Expr::Real(_), b) if try_eval_to_f64(b).is_none() => (0, 1),
    (a, Expr::Real(_)) if try_eval_to_f64(a).is_none() => (1, 0),
    _ => return Ok(None),
  };
  let density = |i: usize| pdf_ast(&[dargs[i].clone(), point[i].clone()]);
  let factor = density(number)?;
  if !matches!(factor, Expr::Real(_)) {
    return Ok(None);
  }
  let rest = density(other)?;
  let Expr::FunctionCall { name, args } = &rest else {
    return eval(&times2(factor, rest)).map(Some);
  };
  if name != "Piecewise" {
    return eval(&times2(factor, rest.clone())).map(Some);
  }
  let [Expr::List(cases), Expr::Integer(0)] = args.as_slice() else {
    return Ok(None);
  };
  let [Expr::List(case)] = &cases[..] else {
    return Ok(None);
  };
  let [
    value,
    Expr::Comparison {
      operands,
      operators,
    },
  ] = &case[..]
  else {
    return Ok(None);
  };
  let outside = match operators[..] {
    [ComparisonOp::GreaterEqual] => ComparisonOp::Less,
    [ComparisonOp::Greater] => ComparisonOp::LessEqual,
    _ => return Ok(None),
  };
  let outside = Expr::Comparison {
    operands: operands.clone(),
    operators: vec![outside],
  };
  let inside = eval(&times2(factor, value.clone()))?;
  Ok(Some(piecewise(vec![(Expr::Real(0.0), outside)], inside)))
}

/// PDF[ProductDistribution[d1, d2], {x, y}] for pairs of standard
/// normals and integer-rate exponentials, in wolframscript's merged
/// form: one E-power with position-styled exponent terms, And-ed
/// support conditions, and the coefficient quirks (6*E^...,
/// E^.../Sqrt[2*Pi], (3*E^...)/Sqrt[2*Pi], and the lambda = 2 special
/// case E^...*Sqrt[2/Pi]).
fn pdf_product_distribution(dargs: &[Expr], x: &Expr) -> Expr {
  let unevaluated = || pdf_product_general(dargs, x);
  let vars = match &x {
    Expr::List(vars) if vars.len() == dargs.len() => vars,
    _ => return unevaluated(),
  };
  if dargs.len() != 2 {
    return unevaluated();
  }

  enum Comp {
    StdNormal,
    Exponential(i128),
  }
  let mut comps: Vec<Comp> = Vec::with_capacity(2);
  for d in dargs {
    match d {
      Expr::FunctionCall { name, args } if name == "NormalDistribution" => {
        let standard = args.is_empty()
          || (args.len() == 2
            && matches!(&args[0], Expr::Integer(0))
            && matches!(&args[1], Expr::Integer(1)));
        if !standard {
          return unevaluated();
        }
        comps.push(Comp::StdNormal);
      }
      Expr::FunctionCall { name, args }
        if name == "ExponentialDistribution" && args.len() == 1 =>
      {
        match &args[0] {
          Expr::Integer(l) if *l >= 1 => comps.push(Comp::Exponential(*l)),
          _ => return unevaluated(),
        }
      }
      _ => return unevaluated(),
    }
  }

  let square = |e: Expr| pow2(e, int(2));

  // Exponent terms (position-styled for normals, like the multinormal
  // diagonal PDF)
  let mut terms: Vec<Expr> = Vec::with_capacity(2);
  let mut conds: Vec<Expr> = Vec::new();
  let mut normal_count = 0usize;
  let mut rate_product: i128 = 1;
  let mut first_scaled_seen = false;
  for (i, comp) in comps.iter().enumerate() {
    let v = vars[i].clone();
    match comp {
      Comp::StdNormal => {
        normal_count += 1;
        let sq = square(v);
        terms.push(if first_scaled_seen {
          neg1(div2(sq, int(2)))
        } else {
          first_scaled_seen = true;
          times2(make_rational(-1, 2), sq)
        });
      }
      Comp::Exponential(l) => {
        rate_product *= l;
        terms.push(if *l == 1 {
          neg1(v.clone())
        } else {
          times2(int(-l), v.clone())
        });
        conds.push(Expr::Comparison {
          operands: vec![v, int(0)],
          operators: vec![ComparisonOp::GreaterEqual],
        });
      }
    }
  }
  let e_pow = pow2(id_expr("E"), plus(terms));
  let sqrt = |e: Expr| call1("Sqrt", e);

  // Assemble the density with wolframscript's coefficient shapes
  let value = match normal_count {
    0 => {
      if rate_product == 1 {
        e_pow
      } else {
        times2(int(rate_product), e_pow)
      }
    }
    1 => {
      if rate_product == 2 {
        // 2/Sqrt[2*Pi] folds to Sqrt[2/Pi], printed as a postfix factor
        times(vec![e_pow, sqrt(div2(int(2), pi()))])
      } else if rate_product == 1 {
        div2(e_pow, sqrt(times2(int(2), pi())))
      } else {
        div2(times2(int(rate_product), e_pow), sqrt(times2(int(2), pi())))
      }
    }
    _ => div2(e_pow, times2(int(2), pi())),
  };

  if conds.is_empty() {
    return value;
  }
  let cond = if conds.len() == 1 {
    conds.remove(0)
  } else {
    call("And", conds)
  };
  call(
    "Piecewise",
    vec![
      Expr::List(vec![Expr::List(vec![value, cond].into())].into()),
      int(0),
    ],
  )
}

/// Shared pieces for UniformSumDistribution (Irwin-Hall): wolframscript
/// prints the inclusion-exclusion sum ascending up to the midpoint and
/// the x -> n-x reflection past it, with the CDF middles expanded.
fn uniform_sum_n(dargs: &[Expr]) -> Option<i128> {
  match dargs {
    [Expr::Integer(n)] if *n >= 1 && *n <= 25 => Some(*n),
    // The default range written out.
    [n, Expr::List(range)]
      if matches!(range[..], [Expr::Integer(0), Expr::Integer(1)]) =>
    {
      uniform_sum_n(std::slice::from_ref(n))
    }
    _ => None,
  }
}

fn fact(n: i128) -> i128 {
  let mut result = 1i128;
  for i in 2..=n {
    result *= i;
  }
  result
}

/// (x - k)^p as the raw print form (-k + x)^p, or (n - k - x)^p when
/// reflected; p == 1 collapses to the bare base.
fn shifted_power(k: i128, x: &Expr, p: i128, reflect_n: Option<i128>) -> Expr {
  let base = match reflect_n {
    None if k == 0 => x.clone(),
    None => plus(vec![int(-k), x.clone()]),
    Some(n) => plus(vec![int(n - k), neg(x.clone())]),
  };
  if p == 1 { base } else { pow2(base, int(p)) }
}

/// Sum_{k=0..j} (-1)^k C(n,k) (x-k)^p / denom in raw print form,
/// terms ordered k descending (the canonical Plus order).
fn inclusion_exclusion_piece(
  n: i128,
  j: i128,
  p: i128,
  denom: i128,
  x: &Expr,
  reflect: bool,
) -> Expr {
  let reflect_n = if reflect { Some(n) } else { None };
  let mut terms: Vec<Expr> = Vec::new();
  let mut c_nk = crate::functions::binomial_coeff(n, j);
  for k in (1..=j).rev() {
    if k != j {
      // C(n,k) = C(n,k+1) (k+1)/(n-k)
      c_nk = (c_nk * (k + 1)) / (n - k);
    }
    let coeff = if k % 2 == 0 { c_nk } else { -c_nk };
    terms.push(times(vec![int(coeff), shifted_power(k, x, p, reflect_n)]));
  }
  terms.push(shifted_power(0, x, p, reflect_n));
  let sum = if terms.len() == 1 {
    terms.pop().unwrap()
  } else {
    plus(terms)
  };
  if denom == 1 {
    sum
  } else {
    div2(sum, int(denom))
  }
}

/// Exact coefficients (as i128 fractions over fact(n)) of the expanded
/// CDF middle polynomial sum_{k<=j} (-1)^k C(n,k) (x-k)^n / n!.
/// Returns c[i] as (num, den) reduced.
fn cdf_expanded_coeffs(n: i128, j: i128) -> Vec<(i128, i128)> {
  let nf = fact(n);
  let mut coeffs = vec![0i128; (n + 1) as usize];
  let mut c_nk = 1i128; // C(n,k)
  // (-1)^0 C(n,0) (x-0)^n = x^n
  coeffs[n as usize] = 1;
  for k in 1..=j {
    // (x - k)^n = sum_i C(n,i) x^i (-k)^(n-i)
    let sign = if k % 2 == 0 { 1 } else { -1 };
    c_nk = (c_nk * (n - k + 1)) / k; // C(n,k)
    let mut c_ni = 1i128; // C(n,i)
    let mut mk_ni = 1i128; // (-k)^(n-i)
    for _ in 0..n {
      mk_ni *= -k;
    }
    for i in 0..=n {
      if i > 0 {
        c_ni = (c_ni * (n - i + 1)) / i; // C(n,i)
        mk_ni /= -k; // (-k)^(n-i)
      }
      let term = sign * c_nk * c_ni * mk_ni;
      coeffs[i as usize] += term;
    }
  }
  coeffs
    .into_iter()
    .map(|c| {
      let g = {
        let (mut a, mut b) = (c.abs(), nf);
        while b != 0 {
          (a, b) = (b, a % b);
        }
        a.max(1)
      };
      (c / g, nf / g)
    })
    .collect()
}

/// Raw term coeff * base^i for the expanded CDF pieces; i == 0 gives
/// the bare rational and unit coefficients collapse.
fn coeff_power_term(num: i128, den: i128, base: &Expr, i: i128) -> Expr {
  let rational = |num: i128, den: i128| -> Expr {
    if den == 1 {
      int(num)
    } else {
      call("Rational", vec![int(num), int(den)])
    }
  };
  let pow = |i: i128| -> Expr {
    if i == 1 {
      base.clone()
    } else {
      pow2(base.clone(), int(i))
    }
  };
  if i == 0 {
    return rational(num, den);
  }
  // Pull the sign out so Plus prints "- (3*x)/2" instead of "+ (-3*x)/2"
  if num < 0 {
    return neg1(coeff_power_term(-num, den, base, i));
  }
  if num == 1 && den == 1 {
    pow(i)
  } else if den == 1 {
    times(vec![int(num), pow(i)])
  } else {
    // (num * base^i) / den prints as (num*base^i)/den; num == 1 drops
    // the explicit factor
    let numerator = if num == 1 {
      pow(i)
    } else {
      times(vec![int(num), pow(i)])
    };
    div2(numerator, int(den))
  }
}

fn pdf_uniform_sum(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("UniformSumDistribution", dargs), x])
  };
  let Some(n) = uniform_sum_n(dargs) else {
    return Ok(unevaluated(dargs, x));
  };

  // Numeric point: evaluate the inclusion-exclusion sum directly
  if let Some(j) = numeric_floor(&x) {
    if j < 0 || j >= n {
      return eval(&times2(int(0), x)); // 0 or 0. matching x's exactness
    }
    let piece = inclusion_exclusion_piece(n, j, n - 1, fact(n - 1), &x, false);
    return eval(&piece);
  }

  if n == 1 {
    // No leading zero piece, matching wolframscript
    return Ok(piecewise(
      vec![(
        int(1),
        comparison3(
          int(0),
          ComparisonOp::LessEqual,
          x,
          ComparisonOp::LessEqual,
          int(1),
        ),
      )],
      int(0),
    ));
  }

  let mut pairs: Vec<(Expr, Expr)> =
    vec![(int(0), comparison(x.clone(), ComparisonOp::Less, int(0)))];
  for j in 0..n {
    let reflect = 2 * j > n - 1;
    let piece = if reflect {
      inclusion_exclusion_piece(n, n - 1 - j, n - 1, fact(n - 1), &x, true)
    } else {
      inclusion_exclusion_piece(n, j, n - 1, fact(n - 1), &x, false)
    };
    let cond = if j == n - 1 {
      comparison3(
        int(j),
        ComparisonOp::LessEqual,
        x.clone(),
        ComparisonOp::LessEqual,
        int(j + 1),
      )
    } else {
      comparison3(
        int(j),
        ComparisonOp::LessEqual,
        x.clone(),
        ComparisonOp::Less,
        int(j + 1),
      )
    };
    pairs.push((piece, cond));
  }
  Ok(piecewise(pairs, int(0)))
}

fn cdf_uniform_sum(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("UniformSumDistribution", dargs), x])
  };
  let Some(n) = uniform_sum_n(dargs) else {
    return Ok(unevaluated(dargs, x));
  };

  if let Some(j) = numeric_floor(&x) {
    if j < 0 {
      return eval(&times2(int(0), x));
    }
    if j >= n {
      return eval(&plus2(int(1), times2(int(0), x)));
    }
    let piece = inclusion_exclusion_piece(n, j, n, fact(n), &x, false);
    return eval(&piece);
  }

  let mut pairs: Vec<(Expr, Expr)> =
    vec![(int(0), comparison(x.clone(), ComparisonOp::Less, int(0)))];
  for j in 0..n {
    let piece = if j == 0 {
      inclusion_exclusion_piece(n, 0, n, fact(n), &x, false)
    } else if j == n - 1 {
      // 1 - (n - x)^n / n!
      plus(vec![
        int(1),
        times(vec![
          int(-1),
          inclusion_exclusion_piece(n, 0, n, fact(n), &x, true),
        ]),
      ])
    } else if 2 * j < n {
      // Expanded ascending polynomial in x
      let coeffs = cdf_expanded_coeffs(n, j);
      let terms: Vec<Expr> = coeffs
        .iter()
        .enumerate()
        .filter(|(_, f)| f.0 != 0)
        .map(|(i, &(num, den))| coeff_power_term(num, den, &x, i as i128))
        .collect();
      plus(terms)
    } else {
      // 1 - mirror(j') at u = n - x, expanded in powers of u
      let coeffs = cdf_expanded_coeffs(n, n - 1 - j);
      let u = plus(vec![int(n), neg(x.clone())]);
      let terms: Vec<Expr> = coeffs
        .iter()
        .enumerate()
        .filter_map(|(i, &(num, den))| {
          let (num, den) = if i == 0 {
            // 1 - c_0
            (den - num, den)
          } else {
            (-num, den)
          };
          if num == 0 {
            return None;
          }
          let g = {
            let (mut a, mut b) = (num.abs(), den);
            while b != 0 {
              (a, b) = (b, a % b);
            }
            a.max(1)
          };
          Some(coeff_power_term(num / g, den / g, &u, i as i128))
        })
        .collect();
      plus(terms)
    };
    let cond = if j == n - 1 {
      comparison3(
        int(j),
        ComparisonOp::LessEqual,
        x.clone(),
        ComparisonOp::LessEqual,
        int(j + 1),
      )
    } else {
      comparison3(
        int(j),
        ComparisonOp::LessEqual,
        x.clone(),
        ComparisonOp::Less,
        int(j + 1),
      )
    };
    pairs.push((piece, cond));
  }
  Ok(piecewise(pairs, int(1)))
}

/// Floor of an exact or machine numeric Expr, None for symbolic input.
fn numeric_floor(x: &Expr) -> Option<i128> {
  match x {
    Expr::Integer(v) => Some(*v),
    Expr::Real(v) => Some(v.floor() as i128),
    Expr::FunctionCall { name, args } if name == "Rational" => {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) if *q != 0 => {
          Some(p.div_euclid(*q))
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// PDF[BetaBinomialDistribution[a, b, n], k] in wolframscript's form:
/// Binomial[n,k] Pochhammer[a,k] Pochhammer[b,n-k] / Pochhammer[a+b,n]
/// wrapped in Piecewise over 0 <= k <= n (the denominator evaluates
/// when the parameters are numeric). Numeric k gives the exact value;
/// non-integers and out-of-range points give 0.
fn pdf_beta_binomial(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "PDF",
      vec![unevaluated("BetaBinomialDistribution", dargs), x],
    )
  };
  if dargs.len() != 3 {
    return Ok(unevaluated(dargs, x));
  }
  let (a, b, n) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let pmf = |k: Expr| -> Expr {
    // Wolfram prints "10 - k" for numeric n but "-k + n" symbolically
    let neg_k = neg(k.clone());
    let n_minus_k = if matches!(&n, Expr::Integer(_)) {
      plus(vec![n.clone(), neg_k])
    } else {
      plus(vec![neg_k, n.clone()])
    };
    let numerator = times(vec![
      call("Binomial", vec![n.clone(), k.clone()]),
      call("Pochhammer", vec![a.clone(), k.clone()]),
      call("Pochhammer", vec![b.clone(), n_minus_k]),
    ]);
    let denominator = call(
      "Pochhammer",
      vec![plus(vec![a.clone(), b.clone()]), n.clone()],
    );
    div2(numerator, denominator)
  };

  // Numeric point: exact value or 0
  if let Some(int_n) = match &n {
    Expr::Integer(v) => Some(*v),
    _ => None,
  } {
    let integer_x = match &x {
      Expr::Integer(v) => Some(*v),
      Expr::Real(v) if v.fract() == 0.0 => Some(*v as i128),
      Expr::FunctionCall { name, .. } if name == "Rational" => {
        return Ok(int(0));
      }
      Expr::Real(_) => return Ok(int(0)),
      _ => None,
    };
    if let Some(k) = integer_x {
      if k < 0 || k > int_n {
        return Ok(int(0));
      }
      return eval(&pmf(int(k)));
    }
  }

  // Symbolic point: Piecewise with the denominator pre-evaluated
  match &x {
    Expr::Identifier(_) => {
      let body = pmf(x.clone());
      let body = match &body {
        Expr::BinaryOp { op, left, right } => {
          binop(*op, *left.clone(), eval(&(**right).clone())?)
        }
        other => other.clone(),
      };
      let cond = comparison3(
        int(0),
        ComparisonOp::LessEqual,
        x,
        ComparisonOp::LessEqual,
        n,
      );
      Ok(piecewise(vec![(body, cond)], int(0)))
    }
    _ => Ok(unevaluated(dargs, x)),
  }
}

/// CDF[BetaBinomialDistribution[a, b, n], x] for numeric x: partial
/// PMF sums (the symbolic form uses HypergeometricPFQ internals that
/// stay unevaluated here).
fn cdf_beta_binomial(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "CDF",
      vec![unevaluated("BetaBinomialDistribution", dargs), x],
    )
  };
  if dargs.len() != 3 {
    return Ok(unevaluated(dargs, x));
  }
  let int_n = match &dargs[2] {
    Expr::Integer(v) => *v,
    _ => return Ok(unevaluated(dargs, x)),
  };
  let Some(floor_x) = numeric_floor(&x) else {
    return Ok(unevaluated(dargs, x));
  };
  if floor_x < 0 {
    return Ok(int(0));
  }
  if floor_x >= int_n {
    return Ok(int(1));
  }
  let mut acc = int(0);
  for k in 0..=floor_x {
    let term = pdf_beta_binomial(dargs, int(k))?;
    acc = eval(&plus2(acc, term))?;
  }
  Ok(acc)
}

/// PDF[BetaPrimeDistribution[p, q], x] =
/// Piecewise[{{x^(p-1) (1+x)^(-p-q) / Beta[p,q], x > 0}}, 0].
/// Numeric parameters evaluate the density (with 1/Beta pre-divided so
/// rationals hoist into the numerator); symbolic parameters keep the
/// raw Beta quotient form.
/// Density of the generalized BetaPrimeDistribution with power `w` and scale
/// `s`: w (x/s)^(w p - 1) (1 + (x/s)^w)^(-p - q) / (s Beta[p, q]).
fn beta_prime_general_body(
  p: &Expr,
  q: &Expr,
  w: &Expr,
  s: &Expr,
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  let xs = div2(x.clone(), s.clone());
  let x_pow = pow2(xs.clone(), plus2(int(-1), times2(w.clone(), p.clone())));
  let neg_pq = plus2(times2(int(-1), p.clone()), times2(int(-1), q.clone()));
  let bracket = pow2(plus2(int(1), pow2(xs, w.clone())), neg_pq);
  let num = times2(w.clone(), times2(x_pow, bracket));
  let den = times2(s.clone(), call("Beta", vec![p.clone(), q.clone()]));
  eval(&div2(num, den))
}

fn pdf_beta_prime(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("BetaPrimeDistribution", dargs), x])
  };
  // Generalized forms: BetaPrimeDistribution[p, q, s] (power 1, scale s) and
  // BetaPrimeDistribution[p, q, b, a] (power b, scale a).
  if dargs.len() == 3 || dargs.len() == 4 {
    let (p, q, w, s) = if dargs.len() == 3 {
      (dargs[0].clone(), dargs[1].clone(), int(1), dargs[2].clone())
    } else {
      (
        dargs[0].clone(),
        dargs[1].clone(),
        dargs[2].clone(),
        dargs[3].clone(),
      )
    };
    let body = beta_prime_general_body(&p, &q, &w, &s, &x)?;
    if let Some(xv) = ms_numeric(&x) {
      if xv <= 0.0 {
        return Ok(int(0));
      }
      return Ok(body);
    }
    if !matches!(&x, Expr::Identifier(_)) {
      return Ok(unevaluated(dargs, x));
    }
    return Ok(piecewise(
      vec![(body, comparison(x, ComparisonOp::Greater, int(0)))],
      int(0),
    ));
  }
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let (p, q) = (dargs[0].clone(), dargs[1].clone());
  let is_exact_number = |e: &Expr| -> bool {
    matches!(e, Expr::Integer(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };

  // Numeric point: 0 outside the support, exact density inside
  let numeric_x = matches!(&x, Expr::Integer(_) | Expr::Real(_))
    || matches!(&x, Expr::FunctionCall { name, .. } if name == "Rational");
  let density_at = |x: &Expr| -> Result<Expr, InterpreterError> {
    let coeff = eval(&div2(int(1), call("Beta", vec![p.clone(), q.clone()])))?;
    eval(&times(vec![
      coeff,
      pow(x.clone(), plus2(int(-1), p.clone())),
      pow(
        plus2(int(1), x.clone()),
        plus(vec![neg(p.clone()), neg(q.clone())]),
      ),
    ]))
  };
  if numeric_x {
    let positive = match &x {
      Expr::Integer(v) => *v > 0,
      Expr::Real(v) => *v > 0.0,
      Expr::FunctionCall { name, args } if name == "Rational" => {
        matches!((&args[0], &args[1]), (Expr::Integer(p), Expr::Integer(q)) if p.signum() * q.signum() > 0)
      }
      _ => false,
    };
    if !positive {
      return Ok(int(0));
    }
    return density_at(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }

  let cond = comparison(x.clone(), ComparisonOp::Greater, int(0));
  if is_exact_number(&p) && is_exact_number(&q) {
    let density = density_at(&x)?;
    return Ok(piecewise(vec![(density, cond)], int(0)));
  }
  // Symbolic parameters: raw x^(-1 + p) (1 + x)^(-p - q) / Beta[p, q]
  let density = div2(
    times(vec![
      pow2(x.clone(), plus(vec![int(-1), p.clone()])),
      pow2(
        plus(vec![int(1), x.clone()]),
        plus(vec![neg(p.clone()), neg(q.clone())]),
      ),
    ]),
    call("Beta", vec![p, q]),
  );
  Ok(piecewise(vec![(density, cond)], int(0)))
}

/// CDF[BetaPrimeDistribution[p, q], x] =
/// Piecewise[{{BetaRegularized[x/(1+x), p, q], x > 0}}, 0].
fn cdf_beta_prime(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("BetaPrimeDistribution", dargs), x])
  };
  // Generalized forms: CDF = BetaRegularized[x^w/(s^w + x^w), p, q] with power
  // w and scale s (w = 1 for the 3-argument form).
  if dargs.len() == 3 || dargs.len() == 4 {
    let (p, q, w, s) = if dargs.len() == 3 {
      (dargs[0].clone(), dargs[1].clone(), int(1), dargs[2].clone())
    } else {
      (
        dargs[0].clone(),
        dargs[1].clone(),
        dargs[2].clone(),
        dargs[3].clone(),
      )
    };
    let xw = pow2(x.clone(), w.clone());
    let ratio = eval(&div2(xw.clone(), plus2(pow2(s, w.clone()), xw)))?;
    let body = call("BetaRegularized", vec![ratio, p, q]);
    if let Some(xv) = ms_numeric(&x) {
      if xv <= 0.0 {
        return Ok(int(0));
      }
      return eval(&body);
    }
    if !matches!(&x, Expr::Identifier(_)) {
      return Ok(unevaluated(dargs, x));
    }
    return Ok(piecewise(
      vec![(body, comparison(x, ComparisonOp::Greater, int(0)))],
      int(0),
    ));
  }
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let (p, q) = (dargs[0].clone(), dargs[1].clone());
  let ratio = eval(&div2(x.clone(), plus2(int(1), x.clone())))?;
  let regularized = call("BetaRegularized", vec![ratio, p, q]);

  let numeric_x = matches!(&x, Expr::Integer(_) | Expr::Real(_))
    || matches!(&x, Expr::FunctionCall { name, .. } if name == "Rational");
  if numeric_x {
    let positive = match &x {
      Expr::Integer(v) => *v > 0,
      Expr::Real(v) => *v > 0.0,
      Expr::FunctionCall { name, args } if name == "Rational" => {
        matches!((&args[0], &args[1]), (Expr::Integer(p), Expr::Integer(q)) if p.signum() * q.signum() > 0)
      }
      _ => false,
    };
    if !positive {
      return Ok(int(0));
    }
    return eval(&regularized);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(regularized, cond)], int(0)))
}

/// PDF[NoncentralChiSquareDistribution[v, l], x] in wolframscript's
/// per-case forms: the general Hypergeometric0F1Regularized skeleton
/// for symbolic parameters, evaluated skeletons for even integer v,
/// the Cosh/Sinh collapses for v = 1 and v = 3, and the chi-square
/// forms for l = 0. Odd v >= 5 with l != 0 stays unevaluated (Wolfram
/// collapses those into growing Bessel polynomials), as do points for
/// odd v (Wolfram switches to BesselI forms there).
fn pdf_noncentral_chi_square(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "PDF",
      vec![unevaluated("NoncentralChiSquareDistribution", dargs), x],
    )
  };
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let (nu, lam) = (dargs[0].clone(), dargs[1].clone());
  let raw_div = |a: Expr, b: Expr| div2(a, b);
  let sqrt = |e: Expr| call1("Sqrt", e);
  let int_of = |e: &Expr| -> Option<i128> {
    match e {
      Expr::Integer(v) => Some(*v),
      _ => None,
    }
  };
  let numeric_lam = matches!(&lam, Expr::Integer(_) | Expr::Real(_))
    || matches!(&lam, Expr::FunctionCall { name, .. } if name == "Rational");

  // E^((-l - x)/2)
  let e_part = |at: &Expr| -> Result<Expr, InterpreterError> {
    let inner = eval(&div2(
      plus2(times2(int(-1), lam.clone()), times2(int(-1), at.clone())),
      int(2),
    ))?;
    Ok(pow2(e(), inner))
  };

  let body_at = |at: &Expr| -> Result<Option<Expr>, InterpreterError> {
    // l = 0: central chi-square print forms
    let lam_is_zero = matches!(&lam, Expr::Integer(0));
    if lam_is_zero && let Some(v) = int_of(&nu) {
      if v < 1 {
        return Ok(None);
      }
      let e_pow = pow2(e(), raw_div(at.clone(), int(2)));
      if v % 2 == 0 {
        // x^(v/2 - 1) / (2^(v/2) (v/2 - 1)! E^(x/2))
        let coef =
          (1..(v / 2)).product::<i128>().max(1) * 2i128.pow((v / 2) as u32);
        let num = match v / 2 - 1 {
          0 => int(1),
          1 => at.clone(),
          p => pow2(at.clone(), int(p)),
        };
        return Ok(Some(raw_div(num, times(vec![int(coef), e_pow]))));
      }
      // odd: x^((v-2)/2) / ((v-2)!! Sqrt[2 Pi] E^(x/2)), negative
      // powers of x move into the denominator
      let vm2_fact2 = (1..=(v - 2)).step_by(2).product::<i128>().max(1);
      let sqrt_2pi = sqrt(times(vec![int(2), pi()]));
      let mut den_factors: Vec<Expr> = Vec::new();
      if vm2_fact2 > 1 {
        den_factors.push(int(vm2_fact2));
      }
      den_factors.push(e_pow);
      den_factors.push(sqrt_2pi);
      let num = match v {
        1 => {
          den_factors.push(sqrt(at.clone()));
          int(1)
        }
        3 => sqrt(at.clone()),
        _ => pow2(at.clone(), call("Rational", vec![int(v - 2), int(2)])),
      };
      return Ok(Some(raw_div(num, times(den_factors))));
    }

    match int_of(&nu) {
      Some(v) if v >= 2 && v % 2 == 0 && numeric_lam => {
        // Even v: evaluated 0F1Regularized skeleton
        let mut factors = vec![e_part(at)?];
        match v / 2 - 1 {
          0 => {}
          1 => factors.push(at.clone()),
          p => factors.push(pow2(at.clone(), int(p))),
        }
        factors.push(call(
          "Hypergeometric0F1Regularized",
          vec![
            int(v / 2),
            eval(&div2(times2(lam.clone(), at.clone()), int(4)))?,
          ],
        ));
        Ok(Some(raw_div(
          times(factors),
          int(2i128.pow((v / 2) as u32)),
        )))
      }
      Some(1) if numeric_lam => {
        // Cosh[Sqrt[l] Sqrt[x]] / (Sqrt[2 Pi] Sqrt[x])
        let arg = eval(&times2(sqrt(lam.clone()), sqrt(at.clone())))?;
        Ok(Some(raw_div(
          times(vec![e_part(at)?, call1("Cosh", arg)]),
          times(vec![sqrt(times(vec![int(2), pi()])), sqrt(at.clone())]),
        )))
      }
      Some(3) if numeric_lam => {
        // Sinh[Sqrt[l] Sqrt[x]] / Sqrt[2 l Pi]
        let arg = eval(&times2(sqrt(lam.clone()), sqrt(at.clone())))?;
        let den = eval(&sqrt(times2(times2(int(2), lam.clone()), pi())))?;
        Ok(Some(raw_div(
          times(vec![e_part(at)?, call1("Sinh", arg)]),
          den,
        )))
      }
      Some(_) => Ok(None),
      None if !numeric_lam || matches!(&nu, Expr::Identifier(_)) => {
        // Fully or partially symbolic: the general skeleton
        let half_nu = raw_div(nu.clone(), int(2));
        Ok(Some(raw_div(
          times(vec![
            e_part(at)?,
            pow2(at.clone(), plus(vec![int(-1), half_nu.clone()])),
            call(
              "Hypergeometric0F1Regularized",
              vec![
                half_nu.clone(),
                raw_div(times2(lam.clone(), at.clone()), int(4)),
              ],
            ),
          ]),
          pow2(int(2), half_nu),
        )))
      }
      None => Ok(None),
    }
  };

  // Numeric point
  let numeric_x = matches!(&x, Expr::Integer(_) | Expr::Real(_))
    || matches!(&x, Expr::FunctionCall { name, .. } if name == "Rational");
  if numeric_x {
    let positive = match &x {
      Expr::Integer(v) => *v > 0,
      Expr::Real(v) => *v > 0.0,
      Expr::FunctionCall { name, args } if name == "Rational" => matches!(
        (&args[0], &args[1]),
        (Expr::Integer(p), Expr::Integer(q)) if p.signum() * q.signum() > 0
      ),
      _ => false,
    };
    if !positive {
      return Ok(int(0));
    }
    // Points keep the even-v / l = 0 forms; for odd v the density is
    // E^(-(x + l)/2) (x/l)^(v/4 - 1/2) BesselI[v/2 - 1, Sqrt[l x]]/2.
    let odd_v = matches!(int_of(&nu), Some(v) if v % 2 == 1)
      && !matches!(&lam, Expr::Integer(0));
    if odd_v {
      let quarter = |k: i128, n: i128| {
        plus2(div2(nu.clone(), int(k)), div2(int(-1), int(n)))
      };
      return eval(&times(vec![
        div2(int(1), int(2)),
        e_part(&x)?,
        pow2(div2(x.clone(), lam.clone()), quarter(4, 2)),
        call(
          "BesselI",
          vec![quarter(2, 1), sqrt(times2(lam.clone(), x.clone()))],
        ),
      ]));
    }
    return match body_at(&x)? {
      Some(body) => eval(&body),
      None => Ok(unevaluated(dargs, x)),
    };
  }
  match body_at(&x)? {
    Some(body) => {
      let body = if matches!(&x, Expr::Identifier(_)) {
        body
      } else {
        eval(&body)?
      };
      let cond = comparison(x, ComparisonOp::Greater, int(0));
      Ok(piecewise(vec![(body, cond)], int(0)))
    }
    None => Ok(unevaluated(dargs, x)),
  }
}

/// CDF[NoncentralChiSquareDistribution[v, l], x] =
/// Piecewise[{{MarcumQ[v/2, Sqrt[l], 0, Sqrt[x]], x > 0}}, 0], with
/// the four-argument MarcumQ evaluating numerically for machine reals.
fn cdf_noncentral_chi_square(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "CDF",
      vec![unevaluated("NoncentralChiSquareDistribution", dargs), x],
    )
  };
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let (nu, lam) = (dargs[0].clone(), dargs[1].clone());
  let marcum = |at: &Expr| -> Result<Expr, InterpreterError> {
    Ok(call(
      "MarcumQ",
      vec![
        eval(&div2(nu.clone(), int(2)))?,
        eval(&call1("Sqrt", lam.clone()))?,
        int(0),
        call1("Sqrt", at.clone()),
      ],
    ))
  };

  let numeric_x = matches!(&x, Expr::Integer(_) | Expr::Real(_))
    || matches!(&x, Expr::FunctionCall { name, .. } if name == "Rational");
  if numeric_x {
    let positive = match &x {
      Expr::Integer(v) => *v > 0,
      Expr::Real(v) => *v > 0.0,
      Expr::FunctionCall { name, args } if name == "Rational" => matches!(
        (&args[0], &args[1]),
        (Expr::Integer(p), Expr::Integer(q)) if p.signum() * q.signum() > 0
      ),
      _ => false,
    };
    if !positive {
      return Ok(int(0));
    }
    return eval(&marcum(&x)?);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let body = marcum(&x)?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(body, cond)], int(0)))
}

/// PDF[ExponentialPowerDistribution[k, m, s], x]: two mirrored
/// branches 1/(2 E^(((+-(x-m))/s)^k/k) k^(1/k) s Gamma[1 + 1/k]) split
/// at x >= m. For k = 2 the coefficient merges into s Sqrt[2 Pi], and
/// when both branches canonicalize identically (k = 2 with m = 0) the
/// Piecewise collapses to the single expression, as in wolframscript.
fn pdf_exponential_power(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "PDF",
      vec![unevaluated("ExponentialPowerDistribution", dargs), x],
    )
  };
  if dargs.len() != 3 || !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let (k, m, s) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let k_is_numeric = matches!(&k, Expr::Integer(_))
    || matches!(&k, Expr::FunctionCall { name, .. } if name == "Rational");

  // 2 k^(1/k) s Gamma[1 + 1/k], with the k = 2 Sqrt[2 Pi] merge
  let coef: Vec<Expr> = if matches!(&k, Expr::Integer(2)) {
    vec![s.clone(), call1("Sqrt", times(vec![int(2), pi()]))]
  } else {
    vec![
      int(2),
      pow2(k.clone(), pow2(k.clone(), int(-1))),
      s.clone(),
      gamma(plus2(int(1), pow2(k.clone(), int(-1)))),
    ]
  };
  let branch = |diff: Expr| -> Result<Expr, InterpreterError> {
    let exponent = div2(pow2(div2(diff, s.clone()), k.clone()), k.clone());
    let mut den = coef.clone();
    den.push(pow2(e(), exponent));
    eval(&div2(int(1), times(den)))
  };
  let diff_plus = plus(vec![neg(m.clone()), x.clone()]);
  let diff_minus = plus(vec![m.clone(), neg(x.clone())]);
  let (b_plus, b_minus) = if k_is_numeric || matches!(&k, Expr::Identifier(_)) {
    (branch(diff_plus)?, branch(diff_minus)?)
  } else {
    return Ok(unevaluated(dargs, x));
  };
  if expr_to_string(&b_plus) == expr_to_string(&b_minus) {
    return Ok(b_plus);
  }
  let cond = comparison(x, ComparisonOp::GreaterEqual, m);
  Ok(piecewise(vec![(b_plus, cond)], b_minus))
}

/// CDF[ExponentialPowerDistribution[k, m, s], x] =
/// Piecewise[{{GammaRegularized[1/k, ((m-x)/s)^k/k]/2, x < m}},
///           1 - GammaRegularized[1/k, ((-m+x)/s)^k/k]/2].
fn cdf_exponential_power(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "CDF",
      vec![unevaluated("ExponentialPowerDistribution", dargs), x],
    )
  };
  let below = match (try_eval_to_f64(&x), dargs.get(1)) {
    (Some(point), Some(m)) => try_eval_to_f64(m).map(|m| point < m),
    _ => None,
  };
  if dargs.len() != 3 || !matches!(&x, Expr::Identifier(_)) && below.is_none() {
    return Ok(unevaluated(dargs, x));
  }
  let (k, m, s) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let half_reg = |diff: Expr| -> Result<Expr, InterpreterError> {
    let arg = div2(pow2(div2(diff, s.clone()), k.clone()), k.clone());
    eval(&div2(
      call("GammaRegularized", vec![pow2(k.clone(), int(-1)), arg]),
      int(2),
    ))
  };
  let diff_plus = plus(vec![neg(m.clone()), x.clone()]);
  let diff_minus = plus(vec![m.clone(), neg(x.clone())]);
  if below == Some(true) {
    return half_reg(diff_minus);
  }
  let default = eval(&plus2(int(1), times2(int(-1), half_reg(diff_plus)?)))?;
  if below == Some(false) {
    return Ok(default);
  }
  let piece = half_reg(diff_minus)?;
  let cond = comparison(x, ComparisonOp::Less, m);
  Ok(piecewise(vec![(piece, cond)], default))
}

/// Helper: numeric value when the Expr is an exact or machine number.
fn rice_numeric(e: &Expr) -> Option<f64> {
  match e {
    Expr::Integer(v) => Some(*v as f64),
    Expr::Real(v) => Some(*v),
    Expr::FunctionCall { name, args } if name == "Rational" => {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) if *q != 0 => {
          Some(*p as f64 / *q as f64)
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// PDF[RiceDistribution[a, b], x] =
/// Piecewise[{{E^((-a^2 - x^2)/(2 b^2)) x BesselI[0, a x/b^2]/b^2,
/// x > 0}}, 0], evaluated so numeric parameters collapse the way
/// wolframscript prints them.
fn pdf_rice(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("RiceDistribution", dargs), x])
  };
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let (a, b) = (dargs[0].clone(), dargs[1].clone());
  let square = |e: &Expr| pow2(e.clone(), int(2));
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let exponent = div2(
      plus(vec![neg(square(&a)), neg(square(at))]),
      times(vec![int(2), square(&b)]),
    );
    let bessel_arg = eval(&div2(times2(a.clone(), at.clone()), square(&b)))?;
    eval(&div2(
      times(vec![
        pow2(e(), eval(&exponent)?),
        at.clone(),
        call("BesselI", vec![int(0), bessel_arg]),
      ]),
      square(&b),
    ))
  };

  let numeric_x = rice_numeric(&x).is_some();
  if numeric_x {
    if rice_numeric(&x).is_some_and(|v| v <= 0.0) {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = body(&x)?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// CDF[RiceDistribution[a, b], x] =
/// Piecewise[{{MarcumQ[1, a/b, 0, x/b], x > 0}}, 0].
fn cdf_rice(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("RiceDistribution", dargs), x])
  };
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let (a, b) = (dargs[0].clone(), dargs[1].clone());
  let marcum = |at: &Expr| -> Result<Expr, InterpreterError> {
    Ok(call(
      "MarcumQ",
      vec![
        int(1),
        eval(&div2(a.clone(), b.clone()))?,
        int(0),
        eval(&div2(at.clone(), b.clone()))?,
      ],
    ))
  };
  if rice_numeric(&x).is_some() {
    if rice_numeric(&x).is_some_and(|v| v <= 0.0) {
      return Ok(int(0));
    }
    return eval(&marcum(&x)?);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = marcum(&x)?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// Mean and variance expressions for RiceDistribution: BesselI
/// combinations for numeric parameters (via the Laguerre identity
/// L_{1/2}(-k) = e^{-k/2}((1+k) I_0(k/2) + k I_1(k/2))), the inert
/// LaguerreL[1/2, ...] forms otherwise.
pub fn rice_mean_variance(
  a: &Expr,
  b: &Expr,
) -> Result<(Expr, Expr), InterpreterError> {
  let square = |e: &Expr| pow2(e.clone(), int(2));
  let sqrt_half_pi = call1("Sqrt", div2(pi(), int(2)));
  let numeric_params = rice_numeric(a).is_some() && rice_numeric(b).is_some();
  if numeric_params {
    // k = a^2/(2 b^2) as an exact fraction p/q; wolframscript pulls
    // the common denominator out of the Bessel sum:
    // sum = (q + p) I_0(k/2) + p I_1(k/2), all integer coefficients
    let k = eval(&div2(square(a), times2(int(2), square(b))))?;
    let (pn, qd) = match &k {
      Expr::Integer(v) => (*v, 1i128),
      Expr::FunctionCall { name, args } if name == "Rational" => {
        match (&args[0], &args[1]) {
          (Expr::Integer(p), Expr::Integer(q)) => (*p, *q),
          _ => {
            return Err(InterpreterError::EvaluationError(
              "RiceDistribution: unexpected parameter form".into(),
            ));
          }
        }
      }
      _ => {
        // Real parameters: evaluate everything numerically
        let half_k = eval(&div2(k.clone(), int(2)))?;
        let laguerre = times(vec![
          pow2(e(), eval(&times2(int(-1), half_k.clone()))?),
          plus(vec![
            times(vec![
              eval(&plus2(int(1), k.clone()))?,
              call("BesselI", vec![int(0), half_k.clone()]),
            ]),
            times(vec![k.clone(), call("BesselI", vec![int(1), half_k])]),
          ]),
        ]);
        let mean = eval(&times(vec![
          b.clone(),
          sqrt_half_pi.clone(),
          laguerre.clone(),
        ]))?;
        let var = eval(&plus(vec![
          eval(&plus2(square(a), times2(int(2), square(b))))?,
          times(vec![
            int(-1),
            div2(times(vec![pi(), square(b), pow2(laguerre, int(2))]), int(2)),
          ]),
        ]))?;
        return Ok((mean, var));
      }
    };
    if pn == 0 {
      // Rayleigh case: mean = b Sqrt[Pi/2], var = 2 b^2 - pi b^2/2
      let mean = eval(&times2(b.clone(), sqrt_half_pi.clone()))?;
      let var = eval(&plus(vec![
        times2(int(2), square(b)),
        times(vec![int(-1), div2(times(vec![pi(), square(b)]), int(2))]),
      ]))?;
      return Ok((mean, var));
    }
    let half_k = eval(&div2(k.clone(), int(2)))?;
    let sum_term = |coef: i128, order: i128| -> Expr {
      let bessel = call("BesselI", vec![int(order), half_k.clone()]);
      if coef == 1 {
        bessel
      } else {
        times(vec![int(coef), bessel])
      }
    };
    let sum = plus(vec![sum_term(qd + pn, 0), sum_term(pn, 1)]);
    // Mean = (b/q) Sqrt[Pi/2] sum / e^(k/2)
    let r = eval(&div2(b.clone(), int(qd)))?;
    let (rn, rd) = match &r {
      Expr::Integer(v) => (*v, 1i128),
      Expr::FunctionCall { name, args } if name == "Rational" => {
        match (&args[0], &args[1]) {
          (Expr::Integer(p), Expr::Integer(q)) => (*p, *q),
          _ => (1, 1),
        }
      }
      _ => (1, 1),
    };
    let mut num_factors: Vec<Expr> = Vec::new();
    if rn != 1 {
      num_factors.push(int(rn));
    }
    num_factors.push(sqrt_half_pi.clone());
    num_factors.push(sum.clone());
    let numerator = times(num_factors);
    let e_half = pow2(e(), half_k.clone());
    let denominator = if rd == 1 {
      eval(&e_half)?
    } else {
      eval(&times2(int(rd), e_half))?
    };
    let mean = eval(&div2(numerator, denominator))?;
    // Var = base - Pi sum^2 / (q^2 2 e^k / b^2)
    let base = eval(&plus2(square(a), times2(int(2), square(b))))?;
    let denom = eval(&div2(
      times2(int(2 * qd * qd), pow2(e(), k.clone())),
      square(b),
    ))?;
    let var = eval(&minus2(
      base,
      div2(times2(const_expr("Pi"), pow2(sum, int(2))), denom),
    ))?;
    return Ok((mean, var));
  }
  // Symbolic: LaguerreL[1/2, -a^2/(2 b^2)]
  let laguerre = call(
    "LaguerreL",
    vec![
      call("Rational", vec![int(1), int(2)]),
      times(vec![
        call("Rational", vec![int(-1), int(2)]),
        square(a),
        pow2(b.clone(), int(-2)),
      ]),
    ],
  );
  let mean = eval(&times(vec![b.clone(), sqrt_half_pi, laguerre.clone()]))?;
  let var = eval(&plus(vec![
    square(a),
    times2(int(2), square(b)),
    times(vec![
      int(-1),
      div2(times(vec![square(b), pi(), pow2(laguerre, int(2))]), int(2)),
    ]),
  ]))?;
  Ok((mean, var))
}

/// Numeric value of an exact or machine number Expr (for the
/// MinStable parameter branches).
fn ms_numeric(e: &Expr) -> Option<f64> {
  rice_numeric(e)
}

/// Shared raw pieces for MinStableDistribution[a, b, g]: u(x) =
/// 1 + g (a - x)/b and the (-a + x)/b argument of the Gumbel branch.
/// `-e` with the sign of a number folded in (`2`, not `-(-2)`).
fn negated(e: &Expr) -> Expr {
  let negative = neg(e.clone());
  if ms_numeric(e).is_some() {
    eval(&negative).unwrap_or(negative)
  } else {
    negative
  }
}

fn ms_u(a: &Expr, b: &Expr, g: &Expr, x: &Expr) -> Expr {
  // For numeric negative g wolframscript folds the sign into the
  // difference: 1 + |g| (x - a)/b prints "1 + (-1 + x)/4" rather than
  // "1 - (1 - x)/4"
  let (coef, diff) = if ms_numeric(g).is_some_and(|v| v < 0.0) {
    (neg(g.clone()), plus(vec![negated(a), x.clone()]))
  } else {
    (g.clone(), plus(vec![a.clone(), neg(x.clone())]))
  };
  plus2(int(1), div2(times(vec![coef, diff]), b.clone()))
}

fn ms_z(a: &Expr, b: &Expr, x: &Expr) -> Expr {
  div2(plus(vec![negated(a), x.clone()]), b.clone())
}

/// PDF[MinStableDistribution[a, b, g], x] in wolframscript's forms:
/// the Gumbel branch for g == 0 (full real support) and the
/// generalized branch with support u > 0 otherwise; symbolic g keeps
/// both pieces.
fn pdf_min_stable(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("MinStableDistribution", dargs), x])
  };
  if dargs.len() != 3 {
    return Ok(unevaluated(dargs, x));
  }
  let (a, b, g) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let gumbel = |at: &Expr| -> Expr {
    // E^(-E^((-a + x)/b) - (a - x)/b)/b
    let z = ms_z(&a, &b, at);
    let neg_az = div2(plus(vec![a.clone(), neg(at.clone())]), b.clone());
    div2(
      pow2(
        e(),
        plus(vec![times(vec![int(-1), pow2(e(), z)]), neg(neg_az)]),
      ),
      b.clone(),
    )
  };
  let general = |at: &Expr| -> Expr {
    // u^(-1 - 1/g) / (b E^(u^(-1/g)))
    let u = ms_u(&a, &b, &g, at);
    let inv_g = pow2(g.clone(), int(-1));
    div2(
      pow2(u.clone(), plus(vec![int(-1), neg(inv_g.clone())])),
      times(vec![b.clone(), pow2(e(), pow2(u, neg(inv_g)))]),
    )
  };

  let g_num = ms_numeric(&g);
  let numeric_x = ms_numeric(&x).is_some();
  match g_num {
    Some(0.0) => {
      if numeric_x {
        return eval(&gumbel(&x));
      }
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      // Raw assembly with evaluated subparts keeps the exponent in
      // wolframscript's -E^x + x order
      let z = eval(&ms_z(&a, &b, &x))?;
      let neg_az = eval(&times(vec![
        int(-1),
        div2(plus(vec![a.clone(), neg(x.clone())]), b.clone()),
      ]))?;
      let exponent =
        eval(&plus(vec![times(vec![int(-1), pow2(e(), z)]), neg_az]))?;
      let body = pow2(e(), exponent);
      let b_is_one = matches!(&b, Expr::Integer(1));
      Ok(if b_is_one {
        body
      } else {
        div2(body, b.clone())
      })
    }
    Some(_) => {
      if numeric_x {
        // Inside the support?
        let u_val = eval(&ms_u(&a, &b, &g, &x))?;
        if ms_numeric(&u_val).is_some_and(|v| v <= 0.0) {
          return Ok(int(0));
        }
        return eval(&general(&x));
      }
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      let cond =
        comparison(eval(&ms_u(&a, &b, &g, &x))?, ComparisonOp::Greater, int(0));
      Ok(piecewise(vec![(eval(&general(&x))?, cond)], int(0)))
    }
    None => {
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      let p1 = (
        gumbel(&x),
        comparison(g.clone(), ComparisonOp::Equal, int(0)),
      );
      let p2 = (
        general(&x),
        call(
          "And",
          vec![
            comparison(g.clone(), ComparisonOp::NotEqual, int(0)),
            comparison(ms_u(&a, &b, &g, &x), ComparisonOp::Greater, int(0)),
          ],
        ),
      );
      Ok(piecewise(vec![p1, p2], int(0)))
    }
  }
}

/// CDF[MinStableDistribution[a, b, g], x]: 1 - E^(-E^((-a+x)/b)) for
/// g == 0; 1 - E^(-u^(-1/g)) on u > 0 otherwise, with default 1 above
/// the support for g > 0 and 0 below it for g < 0.
fn cdf_min_stable(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("MinStableDistribution", dargs), x])
  };
  if dargs.len() != 3 {
    return Ok(unevaluated(dargs, x));
  }
  let (a, b, g) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let one_minus = |inner: Expr| -> Expr { plus(vec![int(1), neg(inner)]) };
  let gumbel = |at: &Expr| -> Expr {
    one_minus(pow2(e(), times(vec![int(-1), pow2(e(), ms_z(&a, &b, at))])))
  };
  let general = |at: &Expr| -> Expr {
    // Exponent built as UnaryOp Minus so the printer keeps
    // u^(-g^(-1)) instead of hoisting the negative power
    let u = ms_u(&a, &b, &g, at);
    one_minus(pow2(
      e(),
      neg1(pow2(u, times(vec![int(-1), pow2(g.clone(), int(-1))]))),
    ))
  };

  let g_num = ms_numeric(&g);
  let numeric_x = ms_numeric(&x).is_some();
  match g_num {
    Some(0.0) => {
      if numeric_x || matches!(&x, Expr::Identifier(_)) {
        eval(&gumbel(&x))
      } else {
        Ok(unevaluated(dargs, x))
      }
    }
    Some(gv) => {
      if numeric_x {
        let u_val = eval(&ms_u(&a, &b, &g, &x))?;
        if ms_numeric(&u_val).is_some_and(|v| v <= 0.0) {
          return Ok(if gv > 0.0 { int(1) } else { int(0) });
        }
        return eval(&general(&x));
      }
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      let cond =
        comparison(eval(&ms_u(&a, &b, &g, &x))?, ComparisonOp::Greater, int(0));
      Ok(piecewise(
        vec![(eval(&general(&x))?, cond)],
        if gv > 0.0 { int(1) } else { int(0) },
      ))
    }
    None => {
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      let u = ms_u(&a, &b, &g, &x);
      let p1 = (
        gumbel(&x),
        comparison(g.clone(), ComparisonOp::Equal, int(0)),
      );
      let p2 = (
        general(&x),
        call(
          "And",
          vec![
            comparison(g.clone(), ComparisonOp::NotEqual, int(0)),
            comparison(u.clone(), ComparisonOp::Greater, int(0)),
          ],
        ),
      );
      let p3 = (
        int(1),
        call(
          "And",
          vec![
            comparison(g.clone(), ComparisonOp::Greater, int(0)),
            comparison(u, ComparisonOp::LessEqual, int(0)),
          ],
        ),
      );
      Ok(piecewise(vec![p1, p2, p3], int(0)))
    }
  }
}

/// Mean and variance for MinStableDistribution: Gumbel constants at
/// g == 0, Gamma-function forms below the existence thresholds (g < 1
/// for the mean, 2 g < 1 for the variance), Indeterminate beyond.
fn min_stable_mean_variance(
  a: &Expr,
  b: &Expr,
  g: &Expr,
) -> Result<(Expr, Expr), InterpreterError> {
  let euler_gamma = id_expr("EulerGamma");
  let mean_gumbel = || {
    plus2(
      a.clone(),
      times2(int(-1), times2(b.clone(), euler_gamma.clone())),
    )
  };
  let var_gumbel = || {
    div2(
      times(vec![pow2(b.clone(), int(2)), pow2(pi(), int(2))]),
      int(6),
    )
  };
  let one_minus_g = plus(vec![int(1), neg(g.clone())]);
  // (b + a g - b Gamma[1 - g])/g
  let mean_general = div2(
    plus(vec![
      b.clone(),
      times(vec![a.clone(), g.clone()]),
      times(vec![int(-1), b.clone(), gamma(one_minus_g.clone())]),
    ]),
    g.clone(),
  );
  // b^2 (Gamma[1 - 2g] - Gamma[1 - g]^2)/g^2
  let one_minus_2g = plus(vec![int(1), times(vec![int(-2), g.clone()])]);
  let var_general = div2(
    times(vec![
      pow2(b.clone(), int(2)),
      plus(vec![
        gamma(one_minus_2g),
        times(vec![int(-1), pow2(gamma(one_minus_g), int(2))]),
      ]),
    ]),
    pow2(g.clone(), int(2)),
  );

  match ms_numeric(g) {
    Some(0.0) => Ok((eval(&mean_gumbel())?, eval(&var_gumbel())?)),
    Some(gv) => {
      let mean = if gv < 1.0 {
        eval(&mean_general)?
      } else {
        indeterminate()
      };
      let var = if 2.0 * gv < 1.0 {
        eval(&var_general)?
      } else {
        indeterminate()
      };
      Ok((mean, var))
    }
    None => {
      let mean = piecewise(
        vec![
          (
            mean_gumbel(),
            comparison(g.clone(), ComparisonOp::Equal, int(0)),
          ),
          (
            mean_general,
            call(
              "And",
              vec![
                comparison(g.clone(), ComparisonOp::NotEqual, int(0)),
                comparison(g.clone(), ComparisonOp::Less, int(1)),
              ],
            ),
          ),
        ],
        indeterminate(),
      );
      let var = piecewise(
        vec![
          (
            var_gumbel(),
            comparison(g.clone(), ComparisonOp::Equal, int(0)),
          ),
          (
            var_general,
            call(
              "And",
              vec![
                comparison(g.clone(), ComparisonOp::NotEqual, int(0)),
                comparison(
                  times2(int(2), g.clone()),
                  ComparisonOp::Less,
                  int(1),
                ),
              ],
            ),
          ),
        ],
        indeterminate(),
      );
      Ok((mean, var))
    }
  }
}

/// Mirror helpers for MaxStableDistribution: u(x) = 1 + g (-a + x)/b
/// (negative numeric g folds the sign into (a - x)) and the (a - x)/b
/// Gumbel argument.
fn msx_u(a: &Expr, b: &Expr, g: &Expr, x: &Expr) -> Expr {
  let (coef, diff) = if ms_numeric(g).is_some_and(|v| v < 0.0) {
    (neg(g.clone()), plus(vec![a.clone(), neg(x.clone())]))
  } else {
    (g.clone(), plus(vec![negated(a), x.clone()]))
  };
  plus2(int(1), div2(times(vec![coef, diff]), b.clone()))
}

fn msx_z(a: &Expr, b: &Expr, x: &Expr) -> Expr {
  div2(plus(vec![a.clone(), neg(x.clone())]), b.clone())
}

/// PDF[MaxStableDistribution[a, b, g], x] — mirror of MinStable.
fn pdf_max_stable(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("MaxStableDistribution", dargs), x])
  };
  if dargs.len() != 3 {
    return Ok(unevaluated(dargs, x));
  }
  let (a, b, g) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let gumbel = |at: &Expr| -> Expr {
    // E^(-E^((a - x)/b) - (-a + x)/b)/b
    let z = msx_z(&a, &b, at);
    let neg_za = div2(plus(vec![negated(&a), at.clone()]), b.clone());
    div2(
      pow2(e(), plus(vec![neg1(pow2(e(), z)), neg(neg_za)])),
      b.clone(),
    )
  };
  let general = |at: &Expr| -> Expr {
    let u = msx_u(&a, &b, &g, at);
    let inv_g = pow2(g.clone(), int(-1));
    div2(
      pow2(u.clone(), plus(vec![int(-1), neg(inv_g.clone())])),
      times(vec![b.clone(), pow2(e(), pow2(u, neg(inv_g)))]),
    )
  };

  let g_num = ms_numeric(&g);
  let numeric_x = ms_numeric(&x).is_some();
  match g_num {
    Some(0.0) => {
      if numeric_x {
        return eval(&gumbel(&x));
      }
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      // Exponent -E^z + z with z = (a - x)/b shared between both
      // terms, matching wolframscript's folded print
      let z = eval(&msx_z(&a, &b, &x))?;
      let exponent = eval(&plus(vec![neg1(pow2(e(), z.clone())), z]))?;
      let body = pow2(e(), exponent);
      let b_is_one = matches!(&b, Expr::Integer(1));
      Ok(if b_is_one {
        body
      } else {
        div2(body, b.clone())
      })
    }
    Some(_) => {
      if numeric_x {
        let u_val = eval(&msx_u(&a, &b, &g, &x))?;
        if ms_numeric(&u_val).is_some_and(|v| v <= 0.0) {
          return Ok(int(0));
        }
        return eval(&general(&x));
      }
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      let cond = comparison(
        eval(&msx_u(&a, &b, &g, &x))?,
        ComparisonOp::Greater,
        int(0),
      );
      Ok(piecewise(vec![(eval(&general(&x))?, cond)], int(0)))
    }
    None => {
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      let p1 = (
        gumbel(&x),
        comparison(g.clone(), ComparisonOp::Equal, int(0)),
      );
      let p2 = (
        general(&x),
        call(
          "And",
          vec![
            comparison(g.clone(), ComparisonOp::NotEqual, int(0)),
            comparison(msx_u(&a, &b, &g, &x), ComparisonOp::Greater, int(0)),
          ],
        ),
      );
      Ok(piecewise(vec![p1, p2], int(0)))
    }
  }
}

/// CDF[MaxStableDistribution[a, b, g], x] = E^(-u^(-1/g)) on u > 0,
/// with 0 below the support for g > 0 and 1 above it for g < 0.
fn cdf_max_stable(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("MaxStableDistribution", dargs), x])
  };
  if dargs.len() != 3 {
    return Ok(unevaluated(dargs, x));
  }
  let (a, b, g) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let gumbel =
    |at: &Expr| -> Expr { pow2(e(), neg1(pow2(e(), msx_z(&a, &b, at)))) };
  let general = |at: &Expr| -> Expr {
    let u = msx_u(&a, &b, &g, at);
    pow2(
      e(),
      neg1(pow2(u, times(vec![int(-1), pow2(g.clone(), int(-1))]))),
    )
  };

  let g_num = ms_numeric(&g);
  let numeric_x = ms_numeric(&x).is_some();
  match g_num {
    Some(0.0) => {
      if numeric_x {
        return eval(&gumbel(&x));
      }
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      // Raw with the inner argument evaluated; an outer eval would
      // hoist E^(-x) into 1/E^x
      let z = eval(&msx_z(&a, &b, &x))?;
      Ok(pow2(e(), neg1(pow2(e(), z))))
    }
    Some(gv) => {
      if numeric_x {
        let u_val = eval(&msx_u(&a, &b, &g, &x))?;
        if ms_numeric(&u_val).is_some_and(|v| v <= 0.0) {
          return Ok(if gv > 0.0 { int(0) } else { int(1) });
        }
        return eval(&general(&x));
      }
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      let cond = comparison(
        eval(&msx_u(&a, &b, &g, &x))?,
        ComparisonOp::Greater,
        int(0),
      );
      Ok(piecewise(
        vec![(eval(&general(&x))?, cond)],
        if gv > 0.0 { int(0) } else { int(1) },
      ))
    }
    None => {
      if !matches!(&x, Expr::Identifier(_)) {
        return Ok(unevaluated(dargs, x));
      }
      let u = msx_u(&a, &b, &g, &x);
      let p1 = (
        gumbel(&x),
        comparison(g.clone(), ComparisonOp::Equal, int(0)),
      );
      let p2 = (
        general(&x),
        call(
          "And",
          vec![
            comparison(g.clone(), ComparisonOp::NotEqual, int(0)),
            comparison(u.clone(), ComparisonOp::Greater, int(0)),
          ],
        ),
      );
      let p3 = (
        int(0),
        call(
          "And",
          vec![
            comparison(g.clone(), ComparisonOp::Greater, int(0)),
            comparison(u, ComparisonOp::LessEqual, int(0)),
          ],
        ),
      );
      Ok(piecewise(vec![p1, p2, p3], int(1)))
    }
  }
}

/// Mean and variance for MaxStableDistribution (the variance matches
/// MinStable; the mean mirrors its sign structure).
fn max_stable_mean_variance(
  a: &Expr,
  b: &Expr,
  g: &Expr,
) -> Result<(Expr, Expr), InterpreterError> {
  let euler_gamma = id_expr("EulerGamma");
  let mean_gumbel = || plus2(a.clone(), times2(b.clone(), euler_gamma.clone()));
  let one_minus_g = plus(vec![int(1), neg(g.clone())]);
  // (-b + a g + b Gamma[1 - g])/g
  let mean_general = div2(
    plus(vec![
      neg(b.clone()),
      times(vec![a.clone(), g.clone()]),
      times(vec![b.clone(), gamma(one_minus_g.clone())]),
    ]),
    g.clone(),
  );
  // Variance is identical to MinStable's
  let (_, var) = min_stable_mean_variance(a, b, g)?;
  match ms_numeric(g) {
    Some(0.0) => Ok((eval(&mean_gumbel())?, var)),
    Some(gv) => {
      let mean = if gv < 1.0 {
        eval(&mean_general)?
      } else {
        indeterminate()
      };
      Ok((mean, var))
    }
    None => {
      let mean = piecewise(
        vec![
          (
            mean_gumbel(),
            comparison(g.clone(), ComparisonOp::Equal, int(0)),
          ),
          (
            mean_general,
            call(
              "And",
              vec![
                comparison(g.clone(), ComparisonOp::NotEqual, int(0)),
                comparison(g.clone(), ComparisonOp::Less, int(1)),
              ],
            ),
          ),
        ],
        indeterminate(),
      );
      Ok((mean, var))
    }
  }
}

/// Parse TriangularDistribution arguments: {a, b} with optional mode c
/// (default (a + b)/2; no arguments means {0, 1}).
fn triangular_params(
  dargs: &[Expr],
) -> Result<Option<(Expr, Expr, Expr)>, InterpreterError> {
  let (a, b, c) = match dargs {
    [] => (int(0), int(1), None),
    [Expr::List(bounds)] if bounds.len() == 2 => {
      (bounds[0].clone(), bounds[1].clone(), None)
    }
    [Expr::List(bounds), c] if bounds.len() == 2 => {
      (bounds[0].clone(), bounds[1].clone(), Some(c.clone()))
    }
    _ => return Ok(None),
  };
  let c = match c {
    Some(c) => c,
    None => eval(&div2(plus2(a.clone(), b.clone()), int(2)))?,
  };
  Ok(Some((a, b, c)))
}

/// Where the peak `c` of a triangle over `a` to `b` is: at its lower end
/// (`Less`), at its upper end (`Greater`) or in between.
fn triangular_peak(a: &Expr, b: &Expr, c: &Expr) -> std::cmp::Ordering {
  use crate::evaluator::pattern_matching::expr_equal;
  if expr_equal(a, c) {
    std::cmp::Ordering::Less
  } else if expr_equal(b, c) {
    std::cmp::Ordering::Greater
  } else {
    std::cmp::Ordering::Equal
  }
}

/// The scale `num/den` of a side of a triangle, 0 for a side without width.
fn triangular_scale(num: Expr, den: &Expr) -> Result<Expr, InterpreterError> {
  if matches!(eval(den)?, Expr::Integer(0)) {
    return Ok(int(0));
  }
  eval(&div2(num, den.clone()))
}

/// PDF[TriangularDistribution[{a, b}, c], x]: rising piece
/// 2(x-a)/((b-a)(c-a)) on a <= x <= c and falling piece
/// 2(b-x)/((b-a)(b-c)) on c < x <= b, with the numeric coefficient
/// evaluated but the (b - x) factor kept unexpanded, as wolframscript
/// prints it.
fn pdf_triangular(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("TriangularDistribution", dargs), x])
  };
  let Some((a, b, c)) = triangular_params(dargs)? else {
    return Ok(unevaluated(dargs, x));
  };
  let diff_xa = plus(vec![neg(a.clone()), x.clone()]);
  let diff_bx = plus(vec![b.clone(), neg(x.clone())]);
  let numeric = ms_numeric(&a).is_some()
    && ms_numeric(&b).is_some()
    && ms_numeric(&c).is_some();
  let (p1, p2) = if numeric {
    // Times[coef, factor] keeps the linear factor unexpanded
    let coef1 = triangular_scale(
      int(2),
      &times2(
        plus2(b.clone(), times2(int(-1), a.clone())),
        plus2(c.clone(), times2(int(-1), a.clone())),
      ),
    )?;
    let coef2 = triangular_scale(
      int(2),
      &times2(
        plus2(b.clone(), times2(int(-1), a.clone())),
        plus2(b.clone(), times2(int(-1), c.clone())),
      ),
    )?;
    (
      eval(&times(vec![coef1, diff_xa]))?,
      eval(&times(vec![coef2, diff_bx]))?,
    )
  } else {
    let den1 = times(vec![
      plus(vec![neg(a.clone()), b.clone()]),
      plus(vec![neg(a.clone()), c.clone()]),
    ]);
    let den2 = times(vec![
      plus(vec![neg(a.clone()), b.clone()]),
      plus(vec![b.clone(), neg(c.clone())]),
    ]);
    (
      div2(times(vec![int(2), diff_xa]), den1),
      div2(times(vec![int(2), diff_bx]), den2),
    )
  };

  if ms_numeric(&x).is_some() {
    // Pointwise: pick the piece by comparing against a, c, b
    let (xv, av, bv, cv) = (
      ms_numeric(&x).unwrap(),
      ms_numeric(&a).unwrap_or(f64::NAN),
      ms_numeric(&b).unwrap_or(f64::NAN),
      ms_numeric(&c).unwrap_or(f64::NAN),
    );
    if !numeric {
      return Ok(unevaluated(dargs, x));
    }
    if xv >= av && xv <= cv && cv > av {
      return eval(&p1);
    }
    if xv >= cv && xv <= bv {
      return eval(&p2);
    }
    return Ok(int(0));
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let within = |low: &Expr, from, high: &Expr| {
    comparison3(
      low.clone(),
      from,
      x.clone(),
      ComparisonOp::LessEqual,
      high.clone(),
    )
  };
  let pieces = match triangular_peak(&a, &b, &c) {
    std::cmp::Ordering::Less => {
      vec![(p2, within(&a, ComparisonOp::LessEqual, &b))]
    }
    std::cmp::Ordering::Greater => {
      vec![(p1, within(&a, ComparisonOp::LessEqual, &b))]
    }
    std::cmp::Ordering::Equal => vec![
      (p1, within(&a, ComparisonOp::LessEqual, &c)),
      (p2, within(&c, ComparisonOp::Less, &b)),
    ],
  };
  Ok(piecewise(pieces, int(0)))
}

/// CDF[TriangularDistribution[{a, b}, c], x] with the quadratic pieces
/// and a third {1, x > b} piece.
fn cdf_triangular(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("TriangularDistribution", dargs), x])
  };
  let Some((a, b, c)) = triangular_params(dargs)? else {
    return Ok(unevaluated(dargs, x));
  };
  let sq_xa = pow2(plus(vec![neg(a.clone()), x.clone()]), int(2));
  let sq_bx = pow2(plus(vec![b.clone(), neg(x.clone())]), int(2));
  let numeric = ms_numeric(&a).is_some()
    && ms_numeric(&b).is_some()
    && ms_numeric(&c).is_some();
  let (p1, p2) = if numeric {
    let coef1 = triangular_scale(
      int(1),
      &times2(
        plus2(b.clone(), times2(int(-1), a.clone())),
        plus2(c.clone(), times2(int(-1), a.clone())),
      ),
    )?;
    let coef2 = triangular_scale(
      int(1),
      &times2(
        plus2(b.clone(), times2(int(-1), a.clone())),
        plus2(b.clone(), times2(int(-1), c.clone())),
      ),
    )?;
    (
      eval(&times(vec![coef1, sq_xa]))?,
      plus(vec![
        int(1),
        times(vec![int(-1), eval(&times(vec![coef2, sq_bx]))?]),
      ]),
    )
  } else {
    let den1 = times(vec![
      plus(vec![neg(a.clone()), b.clone()]),
      plus(vec![neg(a.clone()), c.clone()]),
    ]);
    let den2 = times(vec![
      plus(vec![neg(a.clone()), b.clone()]),
      plus(vec![b.clone(), neg(c.clone())]),
    ]);
    (
      div2(sq_xa, den1),
      plus(vec![int(1), times(vec![int(-1), div2(sq_bx, den2)])]),
    )
  };

  if ms_numeric(&x).is_some() {
    if !numeric {
      return Ok(unevaluated(dargs, x));
    }
    let (xv, av, bv, cv) = (
      ms_numeric(&x).unwrap(),
      ms_numeric(&a).unwrap(),
      ms_numeric(&b).unwrap(),
      ms_numeric(&c).unwrap(),
    );
    if xv < av {
      return Ok(int(0));
    }
    if xv > bv {
      return Ok(int(1));
    }
    if xv <= cv && cv > av {
      return eval(&p1);
    }
    return eval(&p2);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let within = |low: &Expr, from, high: &Expr| {
    comparison3(
      low.clone(),
      from,
      x.clone(),
      ComparisonOp::LessEqual,
      high.clone(),
    )
  };
  let mut pieces = match triangular_peak(&a, &b, &c) {
    std::cmp::Ordering::Less => {
      vec![(p2, within(&a, ComparisonOp::LessEqual, &b))]
    }
    std::cmp::Ordering::Greater => {
      vec![(p1, within(&a, ComparisonOp::LessEqual, &b))]
    }
    std::cmp::Ordering::Equal => vec![
      (p1, within(&a, ComparisonOp::LessEqual, &c)),
      (p2, within(&c, ComparisonOp::Less, &b)),
    ],
  };
  pieces.push((int(1), comparison(x, ComparisonOp::Greater, b)));
  Ok(piecewise(pieces, int(0)))
}

/// Mean (a + b + c)/3 and variance
/// (a^2 - a b + b^2 - a c - b c + c^2)/18 for TriangularDistribution.
fn triangular_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some((a, b, c)) = triangular_params(dargs)? else {
    return Err(InterpreterError::EvaluationError(
      "TriangularDistribution expects {min, max} and an optional mode".into(),
    ));
  };
  // The symmetric 2-argument form TriangularDistribution[{a, b}] (mode
  // c = (a+b)/2) has wolframscript's closed forms Mean (a+b)/2 and
  // Variance (b-a)^2/24 — written directly, since Simplify of the general
  // formula picks the (a - b)^2 orientation.
  if dargs.len() == 1 {
    let mean = eval(&div2(plus2(a.clone(), b.clone()), int(2)))?;
    let var = eval(&div2(pow2(plus2(b, times2(int(-1), a)), int(2)), int(24)))?;
    return Ok((mean, var));
  }
  // The general (3-parameter) formulas, simplified.
  let mean = eval(&call1(
    "Simplify",
    div2(plus2(plus2(a.clone(), b.clone()), c.clone()), int(3)),
  ))?;
  let var = eval(&call1(
    "Simplify",
    div2(
      plus(vec![
        pow2(a.clone(), int(2)),
        times2(int(-1), times2(a.clone(), b.clone())),
        pow2(b.clone(), int(2)),
        times2(int(-1), times2(a.clone(), c.clone())),
        times2(int(-1), times2(b.clone(), c.clone())),
        pow2(c, int(2)),
      ]),
      int(18),
    ),
  ))?;
  Ok((mean, var))
}

/// Coefficient r*Sqrt[2/Pi]*num/E-part in wolframscript's canonical
/// radical form: powers of two in r's denominator merge into a
/// Sqrt[2*Pi] denominator (1/8 -> 1/(4 Sqrt[2 Pi])); everything else
/// keeps the Sqrt[2/Pi] factor.
fn maxwell_term(
  r_num: i128,
  r_den: i128,
  numerator: Expr,
  e_part: Expr,
) -> Expr {
  let mut k = 0;
  let mut m = r_den;
  while m % 2 == 0 {
    m /= 2;
    k += 1;
  }
  if k >= 1 {
    // p num / (m 2^(k-1) Sqrt[2 Pi] E-part)
    let c = m * (1 << (k - 1));
    let num_expr = if r_num == 1 {
      numerator
    } else {
      times(vec![int(r_num), numerator])
    };
    let mut den_factors: Vec<Expr> = Vec::new();
    if c > 1 {
      den_factors.push(int(c));
    }
    den_factors.push(e_part);
    den_factors.push(call1("Sqrt", times2(int(2), pi())));
    div2(num_expr, times(den_factors))
  } else {
    // (p Sqrt[2/Pi] num)/(m E-part)
    let mut num_factors: Vec<Expr> = Vec::new();
    if r_num != 1 {
      num_factors.push(int(r_num));
    }
    num_factors.push(call1("Sqrt", div2(int(2), pi())));
    num_factors.push(numerator);
    let den = if m > 1 {
      times(vec![int(m), e_part])
    } else {
      e_part
    };
    div2(times(num_factors), den)
  }
}

/// Exact rational (p, q > 0) of an Integer/Rational Expr.
fn maxwell_rational(e: &Expr) -> Option<(i128, i128)> {
  match e {
    Expr::Integer(v) => Some((*v, 1)),
    Expr::FunctionCall { name, args } if name == "Rational" => {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) if *q > 0 => Some((*p, *q)),
        _ => None,
      }
    }
    _ => None,
  }
}

/// PDF[MaxwellDistribution[s], x] =
/// Piecewise[{{Sqrt[2/Pi] x^2 E^(-x^2/(2 s^2))/s^3, x > 0}}, 0].
fn pdf_maxwell(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("MaxwellDistribution", dargs), x])
  };
  if dargs.len() != 1 {
    return Ok(unevaluated(dargs, x));
  }
  let s = dargs[0].clone();
  let sqrt_2_pi = call1("Sqrt", div2(int(2), pi()));
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let e_part = pow2(
      e(),
      eval(&div2(
        pow2(at.clone(), int(2)),
        times2(int(2), pow2(s.clone(), int(2))),
      ))?,
    );
    // Exact rational scale: 1/s^3 in wolframscript's canonical
    // radical form; symbolic or real s falls back to plain evaluation
    if ms_numeric(at).is_none()
      && let Some((sp, sq)) = maxwell_rational(&s)
    {
      // r = 1/s^3 = sq^3/sp^3 (sign of s is positive for a scale)
      return Ok(maxwell_term(
        sq * sq * sq,
        sp * sp * sp,
        pow2(at.clone(), int(2)),
        e_part,
      ));
    }
    eval(&div2(
      times(vec![sqrt_2_pi.clone(), pow2(at.clone(), int(2))]),
      times(vec![
        pow2(
          e(),
          div2(
            pow2(at.clone(), int(2)),
            times2(int(2), pow2(s.clone(), int(2))),
          ),
        ),
        pow2(s.clone(), int(3)),
      ]),
    ))
  };
  if ms_numeric(&x).is_some() {
    if ms_numeric(&x).is_some_and(|v| v <= 0.0) {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = body(&x)?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// CDF[MaxwellDistribution[s], x] =
/// Piecewise[{{-Sqrt[2/Pi] x E^(-x^2/(2 s^2))/s + Erf[x/(Sqrt[2] s)],
/// x > 0}}, 0].
fn cdf_maxwell(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("MaxwellDistribution", dargs), x])
  };
  if dargs.len() != 1 {
    return Ok(unevaluated(dargs, x));
  }
  let s = dargs[0].clone();
  let sqrt_2_pi = call1("Sqrt", div2(int(2), pi()));
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    if ms_numeric(at).is_none()
      && let Some((sp, sq)) = maxwell_rational(&s)
      && (sp, sq) != (1, 1)
    {
      let e_part = pow2(
        e(),
        eval(&div2(
          pow2(at.clone(), int(2)),
          times2(int(2), pow2(s.clone(), int(2))),
        ))?,
      );
      // (`-1/7` stays together.)
      let term1 = if sp % 2 == 1 {
        eval(&times(vec![
          make_rational(-sq, sp),
          sqrt_2_pi.clone(),
          at.clone(),
          pow2(e_part, int(-1)),
        ]))?
      } else {
        neg1(maxwell_term(sq, sp, at.clone(), e_part))
      };
      let erf = call(
        "Erf",
        vec![eval(&div2(
          at.clone(),
          times(vec![call1("Sqrt", int(2)), s.clone()]),
        ))?],
      );
      return Ok(plus(vec![term1, erf]));
    }
    eval(&plus(vec![
      times(vec![
        int(-1),
        div2(
          times(vec![sqrt_2_pi.clone(), at.clone()]),
          times(vec![
            pow2(
              e(),
              div2(
                pow2(at.clone(), int(2)),
                times2(int(2), pow2(s.clone(), int(2))),
              ),
            ),
            s.clone(),
          ]),
        ),
      ]),
      call(
        "Erf",
        vec![div2(
          at.clone(),
          times(vec![call1("Sqrt", int(2)), s.clone()]),
        )],
      ),
    ]))
  };
  if ms_numeric(&x).is_some() {
    if ms_numeric(&x).is_some_and(|v| v <= 0.0) {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = body(&x)?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// PDF[BirnbaumSaundersDistribution[a, l], x] =
/// Piecewise[{{(1 + l x)/(2 a E^((-1 + l x)^2/(2 a^2 l x)) Sqrt[2 Pi]
/// Sqrt[l x^3]), x > 0}}, 0].
fn pdf_birnbaum_saunders(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "PDF",
      vec![unevaluated("BirnbaumSaundersDistribution", dargs), x],
    )
  };
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let a = dargs[0].clone();
  let l = dargs[1].clone();
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    // exponent (-1 + l at)^2 / (2 a^2 l at)
    let exponent = div2(
      pow2(plus2(int(-1), times2(l.clone(), at.clone())), int(2)),
      times2(
        times2(int(2), pow2(a.clone(), int(2))),
        times2(l.clone(), at.clone()),
      ),
    );
    let denom = times2(
      times2(int(2), a.clone()),
      times2(
        times2(pow2(e(), exponent), call1("Sqrt", times2(int(2), pi()))),
        call1("Sqrt", times2(l.clone(), pow2(at.clone(), int(3)))),
      ),
    );
    eval(&div2(plus2(int(1), times2(l.clone(), at.clone())), denom))
  };
  if ms_numeric(&x).is_some() {
    if ms_numeric(&x).is_some_and(|v| v <= 0.0) {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = body(&x)?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// CDF[BirnbaumSaundersDistribution[a, l], x] =
/// Piecewise[{{(1 + Erf[(-1 + l x)/(Sqrt[2] a Sqrt[l x])])/2, x > 0}}, 0].
fn cdf_birnbaum_saunders(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "CDF",
      vec![unevaluated("BirnbaumSaundersDistribution", dargs), x],
    )
  };
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let a = dargs[0].clone();
  let l = dargs[1].clone();
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    // Erf[(-1 + l at)/(Sqrt[2] a Sqrt[l at])]
    let erf_arg = div2(
      plus2(int(-1), times2(l.clone(), at.clone())),
      times2(
        times2(call1("Sqrt", int(2)), a.clone()),
        call1("Sqrt", times2(l.clone(), at.clone())),
      ),
    );
    eval(&div2(plus2(int(1), call1("Erf", erf_arg)), int(2)))
  };
  if ms_numeric(&x).is_some() {
    if ms_numeric(&x).is_some_and(|v| v <= 0.0) {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = body(&x)?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// PDF[LevyDistribution[m, s], x] =
/// Piecewise[{{(s/(-m + x))^(3/2)/(E^(s/(2 (-m + x))) Sqrt[2 Pi] s),
/// -m + x > 0}}, 0].
fn pdf_levy(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("LevyDistribution", dargs), x])
  };
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let m = dargs[0].clone();
  let s = dargs[1].clone();
  let shift = |at: &Expr| plus2(times2(int(-1), m.clone()), at.clone());
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let sh = shift(at);
    let num = pow2(div2(s.clone(), sh.clone()), div2(int(3), int(2)));
    let denom = times2(
      times2(
        pow2(e(), div2(s.clone(), times2(int(2), sh))),
        call1("Sqrt", times2(int(2), pi())),
      ),
      s.clone(),
    );
    eval(&div2(num, denom))
  };
  // Decide the support only when both location and point are numeric.
  if let (Some(mv), Some(xv)) = (ms_numeric(&m), ms_numeric(&x)) {
    if xv <= mv {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = body(&x)?;
  let cond = comparison(shift(&x), ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// CDF[LevyDistribution[m, s], x] =
/// Piecewise[{{Erfc[Sqrt[s/(-m + x)]/Sqrt[2]], -m + x > 0}}, 0].
fn cdf_levy(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("LevyDistribution", dargs), x])
  };
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let m = dargs[0].clone();
  let s = dargs[1].clone();
  let shift = |at: &Expr| plus2(times2(int(-1), m.clone()), at.clone());
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let erfc_arg = div2(
      call1("Sqrt", div2(s.clone(), shift(at))),
      call1("Sqrt", int(2)),
    );
    eval(&call1("Erfc", erfc_arg))
  };
  if let (Some(mv), Some(xv)) = (ms_numeric(&m), ms_numeric(&x)) {
    if xv <= mv {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = body(&x)?;
  let cond = comparison(shift(&x), ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// PDF[LindleyDistribution[d], x] =
/// Piecewise[{{(d^2 (1 + x))/((1 + d) E^(d x)), x > 0}}, 0].
fn pdf_lindley(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("LindleyDistribution", dargs), x])
  };
  if dargs.len() != 1 {
    return Ok(unevaluated(dargs, x));
  }
  let d = dargs[0].clone();
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let num = times2(pow2(d.clone(), int(2)), plus2(int(1), at.clone()));
    let denom = times2(
      plus2(int(1), d.clone()),
      pow2(e(), times2(d.clone(), at.clone())),
    );
    eval(&div2(num, denom))
  };
  if ms_numeric(&x).is_some() {
    if ms_numeric(&x).is_some_and(|v| v <= 0.0) {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = body(&x)?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// CDF[LindleyDistribution[d], x] =
/// Piecewise[{{1 - (1 + d + d x)/((1 + d) E^(d x)), x > 0}}, 0].
fn cdf_lindley(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("LindleyDistribution", dargs), x])
  };
  if dargs.len() != 1 {
    return Ok(unevaluated(dargs, x));
  }
  let d = dargs[0].clone();
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    // 1 - (1 + d + d x)/((1 + d) E^(d x))
    let num = plus2(plus2(int(1), d.clone()), times2(d.clone(), at.clone()));
    let denom = times2(
      plus2(int(1), d.clone()),
      pow2(e(), times2(d.clone(), at.clone())),
    );
    eval(&minus2(int(1), div2(num, denom)))
  };
  if ms_numeric(&x).is_some() {
    if ms_numeric(&x).is_some_and(|v| v <= 0.0) {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let piece = body(&x)?;
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  Ok(piecewise(vec![(piece, cond)], int(0)))
}

/// Mean 2 Sqrt[2/Pi] s and variance (3 Pi - 8) s^2/Pi for
/// MaxwellDistribution.
pub fn maxwell_mean_variance(
  s: &Expr,
) -> Result<(Expr, Expr), InterpreterError> {
  let mean = eval(&times(vec![
    int(2),
    call1("Sqrt", div2(int(2), pi())),
    s.clone(),
  ]))?;
  let var = if ms_numeric(s).is_some() {
    eval(&div2(
      times(vec![
        plus(vec![int(-8), times(vec![int(3), pi()])]),
        pow2(s.clone(), int(2)),
      ]),
      pi(),
    ))?
  } else {
    // wolframscript puts the Pi-sum factor first; assembled raw since
    // evaluation would reorder it
    Expr::Raw(format!(
      "((-8 + 3*Pi)*{})/Pi",
      expr_to_string(&pow2(s.clone(), int(2)))
    ))
  };
  Ok((mean, var))
}

/// The antiderivative of the density of [`pdf_marchenko_pastur`] with the
/// atom of weight `1 - 1/l` at 0 that the distribution has for `l > 1`.
fn cdf_marchenko_pastur(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let stays = |x: Expr| {
    call(
      "CDF",
      vec![unevaluated("MarchenkoPasturDistribution", dargs), x],
    )
  };
  let (l, sigma) = match dargs {
    [l] => (l.clone(), int(1)),
    [l, s] => (l.clone(), s.clone()),
    _ => return Ok(stays(x)),
  };
  let (Some(lv), Some(sv)) = (try_eval_to_f64(&l), try_eval_to_f64(&sigma))
  else {
    return Ok(stays(x));
  };
  let numeric_point = try_eval_to_f64(&x);
  if lv <= 0.0
    || sv <= 0.0
    || !matches!(&x, Expr::Identifier(_)) && numeric_point.is_none()
  {
    return Ok(stays(x));
  }
  let y = eval(&div2(x, pow2(sigma, int(2))))?;
  let sum = |a: &Expr, b: Expr| plus2(a.clone(), b);
  let product = |a: Expr, b: Expr| times2(a, b);
  let root = call1("Sqrt", l.clone());
  let edge = |sign: i128| {
    eval(&pow2(
      sum(&int(1), product(int(sign), root.clone())),
      int(2),
    ))
  };
  let (low, high) = (edge(-1)?, edge(1)?);
  let at_one = lv == 1.0;
  let center = sum(&int(1), l.clone());
  let radical = call1(
    "Sqrt",
    if at_one {
      product(minus2(int(4), y.clone()), y.clone())
    } else {
      minus2(
        product(int(4), l.clone()),
        pow2(minus2(y.clone(), center.clone()), int(2)),
      )
    },
  );
  let arc = |numerator: Expr, scale: Expr| {
    call1("ArcTan", div2(numerator, product(scale, radical.clone())))
  };
  let first = product(
    center.clone(),
    arc(minus2(center.clone(), y.clone()), int(1)),
  );
  let denominator = times(vec![int(2), l.clone(), pi()]);
  let value = if at_one {
    div2(plus(vec![pi(), radical.clone(), neg(first)]), denominator)
  } else {
    let gap = if lv < 1.0 {
      minus2(int(1), l.clone())
    } else {
      minus2(l.clone(), int(1))
    };
    let second = product(
      gap.clone(),
      arc(
        minus2(
          product(center, y.clone()),
          pow2(minus2(l.clone(), int(1)), int(2)),
        ),
        gap,
      ),
    );
    let start = if lv < 1.0 {
      product(l.clone(), pi())
    } else {
      neg(pi())
    };
    let inner = div2(
      plus(vec![start, radical.clone(), neg(first), neg(second)]),
      denominator,
    );
    if lv < 1.0 { inner } else { sum(&int(1), inner) }
  };
  let value = eval(&value)?;
  let atom = eval(&minus2(int(1), pow2(l, int(-1))))?;
  if let (Some(yv), Some(a), Some(b)) = (
    try_eval_to_f64(&y),
    try_eval_to_f64(&low),
    try_eval_to_f64(&high),
  ) {
    return Ok(if yv >= b {
      int(1)
    } else if yv > a {
      value
    } else if lv > 1.0 && yv >= 0.0 {
      atom
    } else {
      int(0)
    });
  }
  let mut pieces = vec![(
    value,
    comparison3(
      low.clone(),
      ComparisonOp::Less,
      y.clone(),
      ComparisonOp::Less,
      high.clone(),
    ),
  )];
  if lv > 1.0 {
    pieces.push((
      atom,
      comparison3(
        int(0),
        ComparisonOp::LessEqual,
        y.clone(),
        ComparisonOp::LessEqual,
        low,
      ),
    ));
  }
  pieces.push((int(1), comparison(y, ComparisonOp::GreaterEqual, high)));
  Ok(piecewise(pieces, int(0)))
}

/// PDF[MarchenkoPasturDistribution[l], x] for 0 < l <= 1 =
/// Piecewise[{{Sqrt[4 l - (x - (1 + l))^2]/(2 Pi l x), a <= x <= b}}, 0]
/// with a = (1 - Sqrt[l])^2 and b = (1 + Sqrt[l])^2 — the semicircle form
/// wolframscript writes. A scale s is applied as PDF[…[l], x/s^2]/s^2, left
/// in that shape. For l > 1 the distribution has an atom at 0, which is left
/// unevaluated.
fn pdf_marchenko_pastur(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "PDF",
      vec![unevaluated("MarchenkoPasturDistribution", dargs), x],
    )
  };
  let (lambda, sigma) = match dargs {
    [l] => (l.clone(), int(1)),
    [l, s] => (l.clone(), s.clone()),
    _ => return Ok(unevaluated(dargs, x)),
  };
  let (Some(lv), Some(sv)) = (ms_numeric(&lambda), ms_numeric(&sigma)) else {
    return Ok(unevaluated(dargs, x));
  };
  if !(lv > 0.0 && lv <= 1.0 && sv > 0.0) {
    return Ok(unevaluated(dargs, x));
  }
  if !matches!(&x, Expr::Identifier(_)) && ms_numeric(&x).is_none() {
    return Ok(unevaluated(dargs, x));
  }
  let unit_scale = matches!(&sigma, Expr::Integer(1));
  let sigma2 = eval(&pow2(sigma.clone(), int(2)))?;
  // The unit-scale density at `y` (x itself, or x/s^2).
  let y = if unit_scale {
    x.clone()
  } else {
    eval(&div2(x.clone(), sigma2.clone()))?
  };
  let root = call1("Sqrt", lambda.clone());
  let edge = |sign: i128| -> Result<Expr, InterpreterError> {
    eval(&pow2(
      plus(vec![int(1), times(vec![int(sign), root.clone()])]),
      int(2),
    ))
  };
  let (lo, hi) = (edge(-1)?, edge(1)?);
  let center = eval(&plus(vec![int(1), lambda.clone()]))?;
  let body = eval(&div2(
    call1(
      "Sqrt",
      plus(vec![
        times(vec![int(4), lambda.clone()]),
        neg(pow2(plus(vec![y.clone(), neg(center)]), int(2))),
      ]),
    ),
    times(vec![int(2), pi(), lambda.clone(), y.clone()]),
  ))?;
  let density = if let Some(yv) = ms_numeric(&y) {
    match (try_eval_to_f64(&lo), try_eval_to_f64(&hi)) {
      (Some(a), Some(b)) if yv < a || yv > b => int(0),
      _ => body,
    }
  } else {
    let cond =
      comparison3(lo, ComparisonOp::LessEqual, y, ComparisonOp::LessEqual, hi);
    piecewise(vec![(body, cond)], int(0))
  };
  if unit_scale {
    Ok(density)
  } else {
    eval(&div2(density, sigma2))
  }
}

/// Parse WignerSemicircleDistribution arguments: [r] or [a, r].
fn wigner_params(dargs: &[Expr]) -> Option<(Expr, Expr)> {
  match dargs {
    [r] => Some((int(0), r.clone())),
    [a, r] => Some((a.clone(), r.clone())),
    _ => None,
  }
}

/// PDF[WignerSemicircleDistribution[a, r], x] =
/// Piecewise[{{2 Sqrt[1 - (x-a)^2/r^2]/(Pi r), a - r < x < a + r}}, 0].
fn pdf_wigner_semicircle(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "PDF",
      vec![unevaluated("WignerSemicircleDistribution", dargs), x],
    )
  };
  let Some((a, r)) = wigner_params(dargs) else {
    return Ok(unevaluated(dargs, x));
  };
  let diff = |at: &Expr| -> Expr {
    if matches!(&a, Expr::Integer(0)) {
      at.clone()
    } else {
      plus(vec![neg(a.clone()), at.clone()])
    }
  };
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let inner = plus(vec![
      int(1),
      times(vec![
        int(-1),
        div2(pow2(diff(at), int(2)), pow2(r.clone(), int(2))),
      ]),
    ]);
    eval(&div2(
      times(vec![int(2), call1("Sqrt", inner)]),
      times(vec![pi(), r.clone()]),
    ))
  };
  let numeric_params = ms_numeric(&a).is_some() && ms_numeric(&r).is_some();
  if ms_numeric(&x).is_some() {
    if !numeric_params {
      return Ok(unevaluated(dargs, x));
    }
    let (xv, av, rv) = (
      ms_numeric(&x).unwrap(),
      ms_numeric(&a).unwrap(),
      ms_numeric(&r).unwrap(),
    );
    if (xv - av).abs() >= rv {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let lo = eval(&plus2(a.clone(), times2(int(-1), r.clone())))?;
  let hi = eval(&plus2(a.clone(), r.clone()))?;
  let cond =
    comparison3(lo, ComparisonOp::Less, x.clone(), ComparisonOp::Less, hi);
  Ok(piecewise(vec![(body(&x)?, cond)], int(0)))
}

/// CDF[WignerSemicircleDistribution[a, r], x] =
/// 1/2 + (x-a) Sqrt[1 - (x-a)^2/r^2]/(Pi r) + ArcSin[(x-a)/r]/Pi
/// inside the support, 1 at and above a + r.
fn cdf_wigner_semicircle(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "CDF",
      vec![unevaluated("WignerSemicircleDistribution", dargs), x],
    )
  };
  let Some((a, r)) = wigner_params(dargs) else {
    return Ok(unevaluated(dargs, x));
  };
  let diff = |at: &Expr| -> Expr {
    if matches!(&a, Expr::Integer(0)) {
      at.clone()
    } else {
      let shifted = plus(vec![neg(a.clone()), at.clone()]);
      eval(&shifted).unwrap_or(shifted)
    }
  };
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let d = diff(at);
    let inner = plus(vec![
      int(1),
      times(vec![
        int(-1),
        div2(pow2(d.clone(), int(2)), pow2(r.clone(), int(2))),
      ]),
    ]);
    // The x-before-Sqrt factor order matches wolframscript, so the
    // middle term stays raw with evaluated subparts
    let sqrt_part = call1("Sqrt", eval(&inner)?);
    let denom = eval(&times(vec![pi(), r.clone()]))?;
    let arcsin_arg = eval(&div2(d.clone(), r.clone()))?;
    Ok(plus(vec![
      call("Rational", vec![int(1), int(2)]),
      div2(
        // Wolfram puts the Sqrt factor first when the shifted
        // variable leads with a number ((-3 + x)), and last when it
        // is bare x or leads with a symbol ((-a + x))
        if ms_numeric(&a).is_some_and(|v| v > 0.0) {
          times(vec![sqrt_part, d])
        } else {
          times(vec![d, sqrt_part])
        },
        denom,
      ),
      div2(call1("ArcSin", arcsin_arg), pi()),
    ]))
  };
  let numeric_params = ms_numeric(&a).is_some() && ms_numeric(&r).is_some();
  if ms_numeric(&x).is_some() {
    if !numeric_params {
      return Ok(unevaluated(dargs, x));
    }
    let (xv, av, rv) = (
      ms_numeric(&x).unwrap(),
      ms_numeric(&a).unwrap(),
      ms_numeric(&r).unwrap(),
    );
    if xv <= av - rv {
      return Ok(int(0));
    }
    if xv >= av + rv {
      return Ok(int(1));
    }
    return eval(&body(&x)?);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let lo = eval(&plus2(a.clone(), times2(int(-1), r.clone())))?;
  let hi = eval(&plus2(a.clone(), r.clone()))?;
  let cond_in = comparison3(
    lo,
    ComparisonOp::Less,
    x.clone(),
    ComparisonOp::Less,
    hi.clone(),
  );
  let cond_ge = comparison(x.clone(), ComparisonOp::GreaterEqual, hi);
  Ok(piecewise(
    vec![(body(&x)?, cond_in), (int(1), cond_ge)],
    int(0),
  ))
}

/// Mean a and variance r^2/4 for WignerSemicircleDistribution.
fn wigner_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some((a, r)) = wigner_params(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "WignerSemicircleDistribution expects [r] or [a, r]".into(),
    ));
  };
  let var = eval(&div2(pow2(r, int(2)), int(4)))?;
  Ok((a, var))
}

/// Parse SechDistribution arguments: [] is (0, 1), otherwise [m, s].
fn sech_params(dargs: &[Expr]) -> Option<(Expr, Expr)> {
  match dargs {
    [] => Some((int(0), int(1))),
    [m, s] => Some((m.clone(), s.clone())),
    _ => None,
  }
}

/// The Pi (x - m)/(2 s) argument shared by the Sech PDF and CDF.
fn sech_arg(m: &Expr, s: &Expr, x: &Expr) -> Result<Expr, InterpreterError> {
  let diff = if matches!(m, Expr::Integer(0)) {
    x.clone()
  } else {
    plus(vec![neg(m.clone()), x.clone()])
  };
  eval(&div2(times(vec![pi(), diff]), times2(int(2), s.clone())))
}

/// PDF[SechDistribution[m, s], x] = Sech[Pi (x - m)/(2 s)]/(2 s).
fn pdf_sech(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("SechDistribution", dargs), x])
  };
  let Some((m, s)) = sech_params(dargs) else {
    return Ok(unevaluated(dargs, x));
  };
  if !matches!(&x, Expr::Identifier(_)) && ms_numeric(&x).is_none() {
    return Ok(unevaluated(dargs, x));
  }
  let arg = sech_arg(&m, &s, &x)?;
  eval(&div2(call1("Sech", arg), times2(int(2), s)))
}

/// CDF[SechDistribution[m, s], x] =
/// 2 ArcTan[E^(Pi (x - m)/(2 s))]/Pi.
fn cdf_sech(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("SechDistribution", dargs), x])
  };
  let Some((m, s)) = sech_params(dargs) else {
    return Ok(unevaluated(dargs, x));
  };
  if !matches!(&x, Expr::Identifier(_)) && ms_numeric(&x).is_none() {
    return Ok(unevaluated(dargs, x));
  }
  let arg = sech_arg(&m, &s, &x)?;
  eval(&div2(
    times(vec![int(2), call1("ArcTan", pow2(e(), arg))]),
    pi(),
  ))
}

/// Mean m and variance s^2 for SechDistribution.
fn sech_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let Some((m, s)) = sech_params(dargs) else {
    return Err(InterpreterError::EvaluationError(
      "SechDistribution expects no arguments or [m, s]".into(),
    ));
  };
  Ok((m, eval(&pow2(s, int(2)))?))
}

/// PDF[MoyalDistribution[m, s], x] =
/// E^(-(1/2) E^(-(x-m)/s) - (x-m)/(2 s))/(Sqrt[2 Pi] s), printed with
/// wolframscript's sign folding: a numeric s keeps the (m - x)/s exponent
/// of a nonzero m, a symbolic s and m = 0 flip into the 1/E^((-m + x)/s)
/// reciprocal.
fn pdf_moyal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("MoyalDistribution", dargs), x])
  };
  let (m, s) = match dargs {
    [] => (int(0), int(1)),
    [m, s] => (m.clone(), s.clone()),
    _ => return Ok(unevaluated(dargs, x)),
  };
  let half = || call("Rational", vec![int(-1), int(2)]);
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let folded = !matches!(&m, Expr::Integer(0)) && ms_numeric(&s).is_some();
    let exponent = if folded {
      // -1/2 E^((m - x)/s) + (m - x)/(2 s)
      let neg_z =
        eval(&div2(plus(vec![m.clone(), neg(at.clone())]), s.clone()))?;
      let half_neg_z = eval(&div2(
        plus(vec![m.clone(), neg(at.clone())]),
        times2(int(2), s.clone()),
      ))?;
      plus(vec![times(vec![half(), pow2(e(), neg_z)]), half_neg_z])
    } else {
      // -1/2 1/E^((-m + x)/s) - (-m + x)/(2 s)
      let diff = if matches!(&m, Expr::Integer(0)) {
        at.clone()
      } else {
        plus(vec![neg(m.clone()), at.clone()])
      };
      let z = eval(&div2(diff.clone(), s.clone()))?;
      let z_half = eval(&div2(diff, times2(int(2), s.clone())))?;
      plus(vec![
        times(vec![half(), div2(int(1), pow2(e(), z))]),
        neg(z_half),
      ])
    };
    let mut den_factors: Vec<Expr> = Vec::new();
    if let Some(sv) = ms_numeric(&s) {
      if sv != 1.0 {
        den_factors.push(s.clone());
      }
    } else {
      den_factors.push(s.clone());
    }
    // wolframscript orders the numeric scale before Sqrt[2 Pi] but a
    // symbolic one after it
    let sqrt_2pi = call1("Sqrt", times2(int(2), pi()));
    let den = if den_factors.is_empty() {
      sqrt_2pi
    } else if ms_numeric(&s).is_some() {
      times(vec![den_factors.remove(0), sqrt_2pi])
    } else {
      eval(&times(vec![sqrt_2pi, den_factors.remove(0)]))?
    };
    Ok(div2(pow2(e(), exponent), den))
  };
  if ms_numeric(&x).is_some() {
    return eval(&body(&x)?);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  body(&x)
}

/// CDF[MoyalDistribution[m, s], x] = Erfc[E^(-(x-m)/(2 s))/Sqrt[2]].
fn cdf_moyal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("MoyalDistribution", dargs), x])
  };
  let (m, s) = match dargs {
    [] => (int(0), int(1)),
    [m, s] => (m.clone(), s.clone()),
    _ => return Ok(unevaluated(dargs, x)),
  };
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    if !matches!(&m, Expr::Integer(0)) && try_eval_to_f64(&s).is_some() {
      let fall = div2(
        minus2(m.clone(), at.clone()),
        eval(&times2(int(2), s.clone()))?,
      );
      return Ok(call1("Erfc", div2(pow2(e(), fall), call1("Sqrt", int(2)))));
    }
    let diff = if matches!(&m, Expr::Integer(0)) {
      at.clone()
    } else {
      plus(vec![neg(m.clone()), at.clone()])
    };
    let z_half = eval(&div2(diff, times2(int(2), s.clone())))?;
    Ok(call(
      "Erfc",
      vec![div2(
        int(1),
        times(vec![call1("Sqrt", int(2)), pow2(e(), z_half)]),
      )],
    ))
  };
  if ms_numeric(&x).is_some() {
    return eval(&body(&x)?);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  body(&x)
}

/// Mean m + s (EulerGamma + Log[2]) and variance Pi^2 s^2/2 for
/// MoyalDistribution (the mean is returned raw to keep wolframscript's
/// s-before-sum factor order).
pub fn moyal_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let (m, s) = match dargs {
    [] => (int(0), int(1)),
    [m, s] => (m.clone(), s.clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "MoyalDistribution expects no arguments or [m, s]".into(),
      ));
    }
  };
  let sum = plus(vec![id_expr("EulerGamma"), call1("Log", int(2))]);
  let mean = if matches!(&m, Expr::Integer(0)) && matches!(&s, Expr::Integer(1))
  {
    eval(&sum)?
  } else {
    plus(vec![m.clone(), times(vec![s.clone(), sum])])
  };
  let var = eval(&div2(
    times(vec![pow2(pi(), int(2)), pow2(s, int(2))]),
    int(2),
  ))?;
  Ok((mean, var))
}

/// PDF[BorelTannerDistribution[a, n], x] =
/// Piecewise[{{a^(x-n) n x^(x-n-1)/(E^(a x) (x-n)!), x >= n}}, 0].
/// For rational a = p/q wolframscript splits the power into
/// p^(x-n) q^(n-x) and merges any matching prime-power part of n into
/// the bases (n = 2, a = 1/2 gives 2^(3-x)).
fn pdf_borel_tanner(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "PDF",
      vec![unevaluated("BorelTannerDistribution", dargs), x],
    )
  };
  if dargs.len() != 2 {
    return Ok(unevaluated(dargs, x));
  }
  let (a, n) = (dargs[0].clone(), dargs[1].clone());

  // Numeric point: exact value or 0
  if ms_numeric(&x).is_some() {
    let (Some(xv), Some(nv)) = (ms_numeric(&x), ms_numeric(&n)) else {
      return Ok(unevaluated(dargs, x));
    };
    if xv < nv || xv.fract() != 0.0 {
      return Ok(int(0));
    }
    // a^(x-n) n x^(x-n-1) / (E^(a x) (x-n)!)
    return eval(&div2(
      times(vec![
        pow2(a.clone(), plus2(x.clone(), times2(int(-1), n.clone()))),
        n.clone(),
        pow2(
          x.clone(),
          plus2(plus2(x.clone(), times2(int(-1), n.clone())), int(-1)),
        ),
      ]),
      times(vec![
        pow2(e(), times2(a.clone(), x.clone())),
        factorial(plus2(x.clone(), times2(int(-1), n.clone()))),
      ]),
    ));
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }

  // Numerator factors in wolframscript's order
  let mut factors: Vec<Expr> = Vec::new();
  let n_int = match &n {
    Expr::Integer(v) if *v >= 1 => Some(*v),
    _ => None,
  };
  match (maxwell_rational(&a), n_int) {
    (Some((p, q)), Some(nv)) if p >= 1 && q > p => {
      // Extract the p- and q-parts of n
      let extract = |mut m: i128, base: i128| -> (i128, i128) {
        if base <= 1 {
          return (0, m);
        }
        let mut k = 0;
        while m % base == 0 {
          m /= base;
          k += 1;
        }
        (k, m)
      };
      let (i, rest) = extract(nv, p);
      let (j, m) = extract(rest, q);
      if m > 1 {
        factors.push(int(m));
      }
      if p > 1 {
        // p^(x - n + i)
        factors.push(pow2(int(p), plus(vec![int(i - nv), x.clone()])));
      }
      // q^(n - x + j)
      factors.push(pow2(int(q), plus(vec![int(nv + j), neg(x.clone())])));
      // x^(x - n - 1)
      factors.push(pow2(x.clone(), plus(vec![int(-1 - nv), x.clone()])));
    }
    _ => {
      // Symbolic forms: a^(-n + x) n x^(-1 - n + x) or with numeric n
      let neg_n = || -> Expr {
        match n_int {
          Some(nv) => int(-nv),
          None => neg(n.clone()),
        }
      };
      if let Some(nv) = n_int {
        factors.push(int(nv));
        factors.push(pow2(a.clone(), plus(vec![int(-nv), x.clone()])));
        factors.push(pow2(x.clone(), plus(vec![int(-1 - nv), x.clone()])));
      } else {
        factors.push(pow2(a.clone(), plus(vec![neg_n(), x.clone()])));
        factors.push(n.clone());
        factors.push(pow2(x.clone(), plus(vec![int(-1), neg_n(), x.clone()])));
      }
    }
  }
  let neg_n_expr = match n_int {
    Some(nv) => int(-nv),
    None => neg(n.clone()),
  };
  let numerator = times(factors);
  let body = div2(
    if n_int.is_none() {
      eval(&numerator)?
    } else {
      numerator
    },
    times(vec![
      pow2(e(), eval(&times2(a.clone(), x.clone()))?),
      factorial(eval(&plus(vec![neg_n_expr, x.clone()]))?),
    ]),
  );
  let cond = comparison(x, ComparisonOp::GreaterEqual, n);
  Ok(piecewise(vec![(body, cond)], int(0)))
}

/// Mean n/(1 - a) and variance a n/(1 - a)^3 for
/// BorelTannerDistribution.
fn borel_tanner_mean_variance(
  a: &Expr,
  n: &Expr,
) -> Result<(Expr, Expr), InterpreterError> {
  let one_minus_a = plus2(int(1), times2(int(-1), a.clone()));
  let mean = eval(&div2(n.clone(), one_minus_a.clone()))?;
  let var = eval(&div2(
    times2(a.clone(), n.clone()),
    pow2(one_minus_a, int(3)),
  ))?;
  Ok((mean, var))
}

/// Validate BenktanderGibratDistribution parameters: numeric b must
/// satisfy b <= a (a + 1)/2, emitting ::lsseq otherwise.
fn benktander_valid(
  a: &Expr,
  b: &Expr,
  context: &Expr,
) -> Result<bool, InterpreterError> {
  if let (Some(av), Some(bv)) = (ms_numeric(a), ms_numeric(b)) {
    let bound = av * (av + 1.0) / 2.0;
    if bv > bound {
      let bound_expr =
        eval(&div2(times2(a.clone(), plus2(a.clone(), int(1))), int(2)))?;
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "BenktanderGibratDistribution::lsseq: Parameter ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(b),
        crate::syntax::MessagePiece::Text(" at position 2 in ".to_string()),
        crate::syntax::MessagePiece::Expr(context),
        crate::syntax::MessagePiece::Text(
          " is expected to be less than or equal to ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&bound_expr),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
      return Ok(false);
    }
  }
  Ok(true)
}

/// PDF[BenktanderGibratDistribution[a, b], x] on x >= 1.
fn pdf_benktander_gibrat(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let uneval = |dargs: &[Expr], x: Expr| {
    call(
      "PDF",
      vec![unevaluated("BenktanderGibratDistribution", dargs), x],
    )
  };
  if dargs.len() != 2 {
    return Ok(uneval(dargs, x));
  }
  let (a, b) = (dargs[0].clone(), dargs[1].clone());
  let dist = unevaluated("BenktanderGibratDistribution", dargs);
  if !benktander_valid(&a, &b, &dist)? {
    return Ok(uneval(dargs, x));
  }
  let log_x = |at: &Expr| call1("Log", at.clone());
  let numeric = ms_numeric(&a).is_some() && ms_numeric(&b).is_some();

  if ms_numeric(&x).is_some() {
    if !numeric {
      return Ok(uneval(dargs, x));
    }
    if ms_numeric(&x).is_some_and(|v| v < 1.0) {
      return Ok(int(0));
    }
    // Evaluate the closed form at the point
    return eval(&div2(
      times(vec![
        pow2(
          x.clone(),
          eval(&plus2(int(-2), times2(int(-1), a.clone())))?,
        ),
        plus(vec![
          div2(times2(int(-2), b.clone()), a.clone()),
          times(vec![
            plus2(
              plus2(int(1), a.clone()),
              times2(times2(int(2), b.clone()), log_x(&x)),
            ),
            plus2(
              int(1),
              div2(times2(times2(int(2), b.clone()), log_x(&x)), a.clone()),
            ),
          ]),
        ]),
      ]),
      pow2(e(), times2(b.clone(), pow2(log_x(&x), int(2)))),
    ));
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(uneval(dargs, x));
  }

  // t1 = -2 b/a; f1 = 1 + a + 2 b Log[x]; f2 = 1 + 2 b Log[x]/a
  let t1 = eval(&div2(times(vec![int(-2), b.clone()]), a.clone()))?;
  let f1 = eval(&plus(vec![
    int(1),
    a.clone(),
    times(vec![int(2), b.clone(), log_x(&x)]),
  ]))?;
  let f2 = eval(&plus(vec![
    int(1),
    div2(times(vec![int(2), b.clone(), log_x(&x)]), a.clone()),
  ]))?;
  // Numeric parameters order f2 f1, symbolic f1 f2
  let product = if numeric {
    times(vec![f2, f1])
  } else {
    times(vec![f1, f2])
  };
  let bracket = plus(vec![t1, product]);
  let e_part = pow2(e(), eval(&times2(b.clone(), pow2(log_x(&x), int(2))))?);
  let body = if numeric {
    // (...)/(E^(b Log[x]^2) x^(2 + a))
    div2(
      bracket,
      times(vec![
        e_part,
        pow2(x.clone(), eval(&plus2(int(2), a.clone()))?),
      ]),
    )
  } else {
    // (x^(-2 - a) (...))/E^(b Log[x]^2)
    div2(
      times(vec![
        pow2(x.clone(), plus(vec![int(-2), neg(a.clone())])),
        bracket,
      ]),
      e_part,
    )
  };
  let cond = comparison(x, ComparisonOp::GreaterEqual, int(1));
  Ok(piecewise(vec![(body, cond)], int(0)))
}

/// CDF[BenktanderGibratDistribution[a, b], x] =
/// 1 - x^(-1 - a)(1 + 2 b Log[x]/a)/E^(b Log[x]^2) on x >= 1.
fn cdf_benktander_gibrat(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let uneval = |dargs: &[Expr], x: Expr| {
    call(
      "CDF",
      vec![unevaluated("BenktanderGibratDistribution", dargs), x],
    )
  };
  if dargs.len() != 2 {
    return Ok(uneval(dargs, x));
  }
  let (a, b) = (dargs[0].clone(), dargs[1].clone());
  let dist = unevaluated("BenktanderGibratDistribution", dargs);
  if !benktander_valid(&a, &b, &dist)? {
    return Ok(uneval(dargs, x));
  }
  let log_x = |at: &Expr| call1("Log", at.clone());
  let numeric = ms_numeric(&a).is_some() && ms_numeric(&b).is_some();
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let f2 = eval(&plus(vec![
      int(1),
      div2(times(vec![int(2), b.clone(), log_x(at)]), a.clone()),
    ]))?;
    let e_part = pow2(e(), eval(&times2(b.clone(), pow2(log_x(at), int(2))))?);
    let fraction = if numeric {
      div2(
        f2,
        times(vec![
          e_part,
          pow2(at.clone(), eval(&plus2(int(1), a.clone()))?),
        ]),
      )
    } else {
      div2(
        times(vec![
          pow2(at.clone(), plus(vec![int(-1), neg(a.clone())])),
          f2,
        ]),
        e_part,
      )
    };
    Ok(plus(vec![int(1), neg(fraction)]))
  };
  if ms_numeric(&x).is_some() {
    if !numeric {
      return Ok(uneval(dargs, x));
    }
    if ms_numeric(&x).is_some_and(|v| v < 1.0) {
      return Ok(int(0));
    }
    return eval(&body(&x)?);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(uneval(dargs, x));
  }
  let cond = comparison(x.clone(), ComparisonOp::GreaterEqual, int(1));
  Ok(piecewise(vec![(body(&x)?, cond)], int(0)))
}

/// Mean 1 + 1/a and the Erfc-based variance for
/// BenktanderGibratDistribution.
fn benktander_gibrat_mean_variance(
  a: &Expr,
  b: &Expr,
) -> Result<(Expr, Expr), InterpreterError> {
  let dist = call("BenktanderGibratDistribution", vec![a.clone(), b.clone()]);
  if !benktander_valid(a, b, &dist)? {
    return Err(InterpreterError::EvaluationError(
      "BenktanderGibratDistribution: invalid parameters".into(),
    ));
  }
  let mean = eval(&plus2(int(1), pow2(a.clone(), int(-1))))?;
  let a_minus_1 = plus(vec![int(-1), a.clone()]);
  let numeric = ms_numeric(a).is_some() && ms_numeric(b).is_some();
  let erfc = call(
    "Erfc",
    vec![eval(&div2(
      a_minus_1.clone(),
      times(vec![int(2), call1("Sqrt", b.clone())]),
    ))?],
  );
  let e_part = pow2(
    e(),
    eval(&div2(pow2(a_minus_1, int(2)), times2(int(4), b.clone())))?,
  );
  let var = if numeric {
    // Sqrt[Pi/b] merges for numeric b
    eval(&div2(
      plus(vec![
        int(-1),
        times(vec![
          a.clone(),
          e_part,
          call1("Sqrt", eval(&div2(pi(), b.clone()))?),
          erfc,
        ]),
      ]),
      pow2(a.clone(), int(2)),
    ))?
  } else {
    // (-1 + (a E^((a-1)^2/(4 b)) Sqrt[Pi] Erfc[...])/Sqrt[b])/a^2
    div2(
      plus(vec![
        int(-1),
        div2(
          times(vec![a.clone(), e_part, call1("Sqrt", pi()), erfc]),
          call1("Sqrt", b.clone()),
        ),
      ]),
      pow2(a.clone(), int(2)),
    )
  };
  Ok((mean, var))
}

/// PDF[GumbelDistribution[a, b], x] = E^(-E^z + z)/b with
/// z = (x - a)/b (the minimum-extreme-value Gumbel; [] is (0, 1)).
fn pdf_gumbel(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let uneval = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("GumbelDistribution", dargs), x])
  };
  let (a, b) = match dargs {
    [] => (int(0), int(1)),
    [a, b] => (a.clone(), b.clone()),
    _ => return Ok(uneval(dargs, x)),
  };
  let z_of = |at: &Expr| -> Result<Expr, InterpreterError> {
    let diff = if matches!(&a, Expr::Integer(0)) {
      at.clone()
    } else {
      plus(vec![neg(a.clone()), at.clone()])
    };
    eval(&div2(diff, b.clone()))
  };
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let z = z_of(at)?;
    let exponent = eval(&plus(vec![neg1(pow2(e(), z.clone())), z]))?;
    let body = pow2(e(), exponent);
    Ok(if matches!(&b, Expr::Integer(1)) {
      body
    } else {
      div2(body, b.clone())
    })
  };
  if ms_numeric(&x).is_some() {
    return eval(&body(&x)?);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(uneval(dargs, x));
  }
  body(&x)
}

/// CDF[GumbelDistribution[a, b], x] = 1 - E^(-E^((x - a)/b)).
fn cdf_gumbel(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("GumbelDistribution", dargs), x])
  };
  let (a, b) = match dargs {
    [] => (int(0), int(1)),
    [a, b] => (a.clone(), b.clone()),
    _ => return Ok(unevaluated(dargs, x)),
  };
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let diff = if matches!(&a, Expr::Integer(0)) {
      at.clone()
    } else {
      plus(vec![neg(a.clone()), at.clone()])
    };
    let z = eval(&div2(diff, b.clone()))?;
    Ok(plus(vec![
      int(1),
      times(vec![int(-1), pow2(e(), neg1(pow2(e(), z)))]),
    ]))
  };
  if ms_numeric(&x).is_some() {
    return eval(&body(&x)?);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  body(&x)
}

/// Mean a - b EulerGamma and variance b^2 Pi^2/6 for
/// GumbelDistribution.
fn gumbel_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let (a, b) = match dargs {
    [] => (int(0), int(1)),
    [a, b] => (a.clone(), b.clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "GumbelDistribution expects no arguments or [a, b]".into(),
      ));
    }
  };
  let mean = eval(&plus2(
    a,
    times2(int(-1), times2(b.clone(), id_expr("EulerGamma"))),
  ))?;
  let var = eval(&div2(
    times(vec![pow2(b, int(2)), pow2(pi(), int(2))]),
    int(6),
  ))?;
  Ok((mean, var))
}

/// PDF[SkewNormalDistribution[m, s, a], x] =
///   Erfc[-(a (x - m)/(Sqrt[2] s))] / (E^((x - m)^2/(2 s^2)) Sqrt[2 Pi] s),
/// i.e. 2/s φ((x - m)/s) Φ(a (x - m)/s) written with Erfc. For a = 0 this
/// reduces to the Normal PDF because Erfc[0] = 1.
fn pdf_skew_normal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let uneval = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("SkewNormalDistribution", dargs), x])
  };
  let (m, s, a) = match dargs {
    [m, s, a] => (m.clone(), s.clone(), a.clone()),
    _ => return Ok(uneval(dargs, x)),
  };
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let xm = plus2(neg1(m.clone()), at.clone());
    let sqrt2 = sqrt(int(2));
    let erfc_arg = neg1(div2(
      times2(a.clone(), xm.clone()),
      times2(sqrt2, s.clone()),
    ));
    let num = call1("Erfc", erfc_arg);
    let gauss = pow2(
      e(),
      div2(pow2(xm, int(2)), times2(int(2), pow2(s.clone(), int(2)))),
    );
    let denom = times2(times2(gauss, sqrt(times2(int(2), pi()))), s.clone());
    eval(&div2(num, denom))
  };
  if ms_numeric(&x).is_some() {
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(uneval(dargs, x));
  }
  body(&x)
}

/// CDF[SkewNormalDistribution[m, s, a], x] =
///   Erfc[(m - x)/(Sqrt[2] s)]/2 - 2 OwenT[(x - m)/s, a].
/// For a = 0, OwenT[z, 0] = 0 and this reduces to the Normal CDF.
fn cdf_skew_normal(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let uneval = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("SkewNormalDistribution", dargs), x])
  };
  let (m, s, a) = match dargs {
    [m, s, a] => (m.clone(), s.clone(), a.clone()),
    _ => return Ok(uneval(dargs, x)),
  };
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    let phi = div2(
      call(
        "Erfc",
        vec![div2(
          minus2(m.clone(), at.clone()),
          times2(sqrt(int(2)), s.clone()),
        )],
      ),
      int(2),
    );
    // `T(z, 1)` is a product of normal distribution functions, which makes a
    // square of the whole; mirrored for -1.
    match &a {
      Expr::Integer(1) => return eval(&pow2(phi, int(2))),
      Expr::Integer(-1) => {
        return eval(&minus2(int(1), pow2(minus2(int(1), phi), int(2))));
      }
      _ => {}
    }
    let owen = call(
      "OwenT",
      vec![div2(minus2(at.clone(), m.clone()), s.clone()), a.clone()],
    );
    eval(&minus2(phi, times2(int(2), owen)))
  };
  if ms_numeric(&x).is_some() {
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(uneval(dargs, x));
  }
  body(&x)
}

/// Mean = m + a Sqrt[2/Pi] s / Sqrt[1 + a^2] and
/// Variance = (1 - 2 a^2/((1 + a^2) Pi)) s^2 for SkewNormalDistribution.
fn skew_normal_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let (m, s, a) = match dargs {
    [m, s, a] => (m.clone(), s.clone(), a.clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "SkewNormalDistribution expects [m, s, a]".into(),
      ));
    }
  };
  let a2 = pow2(a.clone(), int(2));
  let mean = eval(&plus2(
    m,
    div2(
      times2(times2(a, sqrt(div2(int(2), pi()))), s.clone()),
      sqrt(plus2(int(1), a2.clone())),
    ),
  ))?;
  let var = eval(&times2(
    minus2(
      int(1),
      div2(times2(int(2), a2.clone()), times2(plus2(int(1), a2), pi())),
    ),
    pow2(s, int(2)),
  ))?;
  Ok((mean, var))
}

/// PDF[ZipfDistribution[r], x] = x^(-1-r)/Zeta[1+r] on x >= 1;
/// PDF[ZipfDistribution[n, r], x] uses HarmonicNumber[n, 1+r] on
/// 1 <= x <= n.
fn pdf_zipf(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("ZipfDistribution", dargs), x])
  };
  let (n, r) = match dargs {
    [r] => (None, r.clone()),
    [n, r] => (Some(n.clone()), r.clone()),
    _ => return Ok(unevaluated(dargs, x)),
  };
  let norm = match &n {
    None => call("Zeta", vec![eval(&plus2(int(1), r.clone()))?]),
    Some(n) => call(
      "HarmonicNumber",
      vec![n.clone(), eval(&plus2(int(1), r.clone()))?],
    ),
  };
  let body = |at: &Expr| -> Result<Expr, InterpreterError> {
    // Pre-dividing 1/norm hoists rationals out of evaluated Zeta
    // values (Zeta[2] = Pi^2/6 prints as 6/(Pi^2 x^2), not nested)
    let coeff = eval(&div2(int(1), norm.clone()))?;
    eval(&times(vec![
      coeff,
      pow2(
        at.clone(),
        eval(&plus2(int(-1), times2(int(-1), r.clone())))?,
      ),
    ]))
  };
  if ms_numeric(&x).is_some() {
    let xv = ms_numeric(&x).unwrap();
    let in_support = xv >= 1.0
      && xv.fract() == 0.0
      && n.as_ref().and_then(ms_numeric).is_none_or(|nv| xv <= nv);
    if !in_support {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let cond = match &n {
    None => comparison(x.clone(), ComparisonOp::GreaterEqual, int(1)),
    Some(n) => comparison3(
      int(1),
      ComparisonOp::LessEqual,
      x.clone(),
      ComparisonOp::LessEqual,
      n.clone(),
    ),
  };
  Ok(piecewise(vec![(body(&x)?, cond)], int(0)))
}

/// CDF[ZipfDistribution[r], k] = HarmonicNumber[Floor[k], 1 + r]/Zeta[1 + r] on
/// k >= 1; CDF[ZipfDistribution[n, r], k] uses HarmonicNumber[n, 1 + r] as the
/// normalizer on 1 <= k <= n and saturates to 1 for k > n.
fn cdf_zipf(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("ZipfDistribution", dargs), x])
  };
  let (n, r) = match dargs {
    [r] => (None, r.clone()),
    [n, r] => (Some(n.clone()), r.clone()),
    _ => return Ok(unevaluated(dargs, x)),
  };
  let s1 = eval(&plus2(int(1), r.clone()))?; // 1 + r
  let norm = match &n {
    None => call1("Zeta", s1.clone()),
    Some(n) => call("HarmonicNumber", vec![n.clone(), s1.clone()]),
  };
  let hn = |at: Expr| -> Result<Expr, InterpreterError> {
    let harmonic = call("HarmonicNumber", vec![call1("Floor", at), s1.clone()]);
    eval(&div2(harmonic, norm.clone()))
  };
  // Numeric argument: the support is the positive integers (bounded above by n
  // in the two-parameter form).
  if let Some(xv) = try_eval_to_f64(&x) {
    if xv < 1.0 {
      return Ok(int(0));
    }
    // The steps are counted exactly at any numeric point.
    let x = if matches!(&x, Expr::Integer(_) | Expr::Real(_)) {
      x
    } else {
      eval(&call1("Floor", x))?
    };
    if let Some(nv) = n.as_ref().and_then(ms_numeric)
      && xv >= nv
    {
      return Ok(int(1));
    }
    return hn(x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  // Symbolic argument → Piecewise.
  match &n {
    None => {
      let cond = comparison(x.clone(), ComparisonOp::GreaterEqual, int(1));
      Ok(piecewise(vec![(hn(x.clone())?, cond)], int(0)))
    }
    Some(n) => {
      let cond1 = comparison3(
        int(1),
        ComparisonOp::LessEqual,
        x.clone(),
        ComparisonOp::LessEqual,
        n.clone(),
      );
      let cond2 = comparison(x.clone(), ComparisonOp::Greater, n.clone());
      Ok(piecewise(
        vec![(hn(x.clone())?, cond1), (int(1), cond2)],
        int(0),
      ))
    }
  }
}

/// Mean and variance for ZipfDistribution: Zeta ratios with existence
/// thresholds (r > 1, r > 2) for the infinite form, HarmonicNumber
/// ratios for the bounded form.
/// Mean[WaringYuleDistribution[a]] = Piecewise[{{1/(a-1), a > 1}}, Indeterminate];
/// the two-parameter form is Piecewise[{{b/(a-1), a > 1}}, Indeterminate].
/// Variance stays unevaluated (its closed form uses Hypergeometric2F1), so the
/// distribution is registered for Mean only and the variance slot is
/// Indeterminate.
fn waring_yule_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let (a, b) = match dargs {
    [a] => (a.clone(), int(1)),
    [a, b] => (a.clone(), b.clone()),
    _ => {
      return Err(InterpreterError::EvaluationError(
        "WaringYuleDistribution expects 1 or 2 arguments".into(),
      ));
    }
  };
  let mean_value = div2(b, minus2(a.clone(), int(1)));
  let mean = match ms_numeric(&a) {
    Some(av) => {
      if av > 1.0 {
        eval(&mean_value)?
      } else {
        indeterminate()
      }
    }
    None => piecewise(
      vec![(
        mean_value,
        comparison(a.clone(), ComparisonOp::Greater, int(1)),
      )],
      indeterminate(),
    ),
  };
  let variance = if ms_numeric(&a).is_some() {
    "Piecewise[{{a$ b$ (a$ + b$ - 1)/((a$ - 1)^2 (a$ - 2)), a$ > 2}}, \
     Indeterminate]"
  } else if dargs.len() == 1 {
    "Piecewise[{{-(a$ - 1)^(-2) + (a$ Hypergeometric2F1[2, 2, 3 + a$, 1])/\
     ((a$ - 2) (1 + a$)), a$ > 2}}, Indeterminate]"
  } else {
    "Piecewise[{{b$ (-(b$/(a$ - 1)^2) + (a$ (a$ + 2 b$) Gamma[a$ + b$] \
     Hypergeometric2F1Regularized[2, 1 + b$, 2 + a$ + b$, 1])/(a$ - 2)), \
     a$ > 2}}, Indeterminate]"
  };
  let variance = crate::functions::primitive_rules::form(
    variance,
    &[("a$", &a), ("b$", dargs.get(1).unwrap_or(&int(1)))],
  );
  Ok((mean, variance))
}

fn zipf_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  match dargs {
    [r] => {
      let zeta = |offset: i128| -> Result<Expr, InterpreterError> {
        Ok(call("Zeta", vec![eval(&plus2(int(offset), r.clone()))?]))
      };
      let mean_value = div2(zeta(0)?, zeta(1)?);
      let var_value = plus(vec![
        times(vec![
          int(-1),
          div2(pow2(zeta(0)?, int(2)), pow2(zeta(1)?, int(2))),
        ]),
        div2(zeta(-1)?, zeta(1)?),
      ]);
      match ms_numeric(r) {
        Some(rv) => Ok((
          if rv > 1.0 {
            eval(&mean_value)?
          } else {
            infinity()
          },
          if rv > 2.0 {
            eval(&var_value)?
          } else {
            infinity()
          },
        )),
        None => Ok((
          piecewise(
            vec![(
              mean_value,
              comparison(r.clone(), ComparisonOp::Greater, int(1)),
            )],
            infinity(),
          ),
          piecewise(
            vec![(
              var_value,
              comparison(r.clone(), ComparisonOp::Greater, int(2)),
            )],
            infinity(),
          ),
        )),
      }
    }
    [n, r] => {
      let h = |offset: i128| -> Result<Expr, InterpreterError> {
        Ok(call(
          "HarmonicNumber",
          vec![n.clone(), eval(&plus2(int(offset), r.clone()))?],
        ))
      };
      let mean = eval(&div2(h(0)?, h(1)?))?;
      let var = eval(&plus(vec![
        div2(h(-1)?, h(1)?),
        times(vec![int(-1), pow2(div2(h(0)?, h(1)?), int(2))]),
      ]))?;
      Ok((mean, var))
    }
    _ => Err(InterpreterError::EvaluationError(
      "ZipfDistribution expects 1 or 2 arguments".into(),
    )),
  }
}

/// PDF for BenfordDistribution[b] (Benford's law, base b): the probability of
/// leading digit d is Log[1 + 1/d]/Log[b] for d = 1 … b-1, and 0 otherwise.
/// Only an integer base b >= 2 is handled.
/// The point of a Benford distribution as a machine number, also when it is
/// a constant like `Pi`.
fn benford_point(x: &Expr) -> Option<f64> {
  ms_numeric(x).or_else(|| {
    crate::functions::predicate_ast::is_numeric_q(x)
      .then(|| try_eval_to_f64(x))
      .flatten()
  })
}

fn pdf_benford(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("PDF", vec![unevaluated("BenfordDistribution", dargs), x])
  };
  let [b] = dargs else {
    return Ok(unevaluated(dargs, x));
  };
  let at = benford_point(&x);
  if at.is_some_and(|v| v < 1.0 || v.fract() != 0.0) {
    return Ok(int(0));
  }
  let Some(bv) = ms_numeric(b) else {
    return Ok(unevaluated(dargs, x));
  };
  if bv < 2.0 || bv.fract() != 0.0 {
    return Ok(unevaluated(dargs, x));
  }
  // Log[1 + 1/d] / Log[b].
  let body = |d: &Expr| -> Result<Expr, InterpreterError> {
    let inner = eval(&plus2(int(1), div2(int(1), d.clone())))?;
    eval(&div2(call1("Log", inner), call1("Log", b.clone())))
  };
  if let Some(xv) = at {
    let in_support = xv >= 1.0 && xv.fract() == 0.0 && xv <= bv - 1.0;
    if !in_support {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let cond = comparison3(
    int(1),
    ComparisonOp::LessEqual,
    x.clone(),
    ComparisonOp::Less,
    b.clone(),
  );
  Ok(piecewise(vec![(body(&x)?, cond)], int(0)))
}

/// CDF for BenfordDistribution[b]: the leading-digit probabilities telescope to
/// Log[1 + Floor[x]]/Log[b] on 1 <= x < b, with 0 below 1 and 1 at or above b.
fn cdf_benford(dargs: &[Expr], x: Expr) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call("CDF", vec![unevaluated("BenfordDistribution", dargs), x])
  };
  let [b] = dargs else {
    return Ok(unevaluated(dargs, x));
  };
  let at = benford_point(&x);
  if at.is_some_and(|v| v < 1.0) {
    return Ok(int(0));
  }
  let Some(bv) = ms_numeric(b) else {
    return Ok(unevaluated(dargs, x));
  };
  if bv < 2.0 || bv.fract() != 0.0 {
    return Ok(unevaluated(dargs, x));
  }
  // Log[1 + Floor[x]] / Log[b] at the given point.
  let body = |floor_plus_one: Expr| -> Result<Expr, InterpreterError> {
    eval(&div2(call1("Log", floor_plus_one), call1("Log", b.clone())))
  };
  if let Some(xv) = at {
    if xv >= bv {
      return Ok(int(1));
    }
    let fl = xv.floor() as i128;
    return body(int(fl + 1));
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  let floor_x = call1("Floor", x.clone());
  let main = body(eval(&plus2(int(1), floor_x))?)?;
  Ok(piecewise(
    vec![
      (
        main,
        comparison3(
          int(1),
          ComparisonOp::LessEqual,
          x.clone(),
          ComparisonOp::Less,
          b.clone(),
        ),
      ),
      (int(0), comparison(x.clone(), ComparisonOp::Less, int(1))),
    ],
    int(1),
  ))
}

/// Mean and variance for BenfordDistribution[b] (integer base). The mean has
/// the closed form b - Log[b!]/Log[b]; the variance is the exact second-moment
/// sum minus the squared mean (its symbolic form may differ from wolframscript
/// while remaining value-correct).
fn benford_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let [b] = dargs else {
    return Err(InterpreterError::EvaluationError(
      "BenfordDistribution expects 1 argument".into(),
    ));
  };
  let Some(bv) = ms_numeric(b) else {
    return Err(InterpreterError::EvaluationError(
      "BenfordDistribution base must be an integer".into(),
    ));
  };
  if bv < 2.0 || bv.fract() != 0.0 {
    return Err(InterpreterError::EvaluationError(
      "BenfordDistribution base must be an integer >= 2".into(),
    ));
  }
  let b_int = bv as i128;
  let log_b = call1("Log", b.clone());
  // Mean = b - Log[b!]/Log[b].
  let factorial = eval(&factorial(b.clone()))?;
  let mean = eval(&plus2(
    b.clone(),
    times2(int(-1), div2(call1("Log", factorial), log_b.clone())),
  ))?;
  // Variance = Sum[d^2 Log[1 + 1/d]/Log[b], {d, 1, b-1}] - Mean^2.
  let mut terms: Vec<Expr> = Vec::new();
  for d in 1..b_int {
    let inner = eval(&plus2(int(1), div2(int(1), int(d))))?;
    terms.push(times2(
      pow2(int(d), int(2)),
      div2(call1("Log", inner), log_b.clone()),
    ));
  }
  let second_moment = eval(&plus(terms))?;
  let variance = eval(&plus2(
    second_moment,
    times2(int(-1), pow2(mean.clone(), int(2))),
  ))?;
  Ok((mean, variance))
}

/// Whether BenktanderWeibullDistribution[a, b] has valid parameters: a > 0 and
/// 0 < b <= 1. Symbolic parameters are treated as valid (computed symbolically).
fn benktander_weibull_valid(a: &Expr, b: &Expr) -> bool {
  let a_ok = ms_numeric(a).is_none_or(|v| v > 0.0);
  let b_ok = ms_numeric(b).is_none_or(|v| v > 0.0 && v <= 1.0);
  a_ok && b_ok
}

/// PDF for BenktanderWeibullDistribution[a, b] on x >= 1:
/// E^((a (1 - x^b))/b) x^(b-2) (1 - b + a x^b).
fn pdf_benktander_weibull(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "PDF",
      vec![unevaluated("BenktanderWeibullDistribution", dargs), x],
    )
  };
  let [a, b] = dargs else {
    return Ok(unevaluated(dargs, x));
  };
  if !benktander_weibull_valid(a, b) {
    return Ok(unevaluated(dargs, x));
  }
  let e = || id_expr("E");
  // E^((a (1 - x^b))/b) x^(b-2) (1 - b + a x^b).
  let body = |t: &Expr| -> Result<Expr, InterpreterError> {
    let exponent = div2(
      times2(
        a.clone(),
        plus2(int(1), times2(int(-1), pow2(t.clone(), b.clone()))),
      ),
      b.clone(),
    );
    let e_factor = pow2(e(), exponent);
    let x_factor = pow2(t.clone(), plus2(int(-2), b.clone()));
    let poly = plus2(
      plus2(int(1), times2(int(-1), b.clone())),
      times2(a.clone(), pow2(t.clone(), b.clone())),
    );
    eval(&times2(e_factor, times2(x_factor, poly)))
  };
  if let Some(xv) = ms_numeric(&x) {
    if xv < 1.0 {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  Ok(piecewise(
    vec![(
      body(&x)?,
      comparison(x.clone(), ComparisonOp::GreaterEqual, int(1)),
    )],
    int(0),
  ))
}

/// CDF for BenktanderWeibullDistribution[a, b] on x >= 1:
/// 1 - E^((a (1 - x^b))/b) x^(b-1).
fn cdf_benktander_weibull(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = |dargs: &[Expr], x: Expr| {
    call(
      "CDF",
      vec![unevaluated("BenktanderWeibullDistribution", dargs), x],
    )
  };
  let [a, b] = dargs else {
    return Ok(unevaluated(dargs, x));
  };
  if !benktander_weibull_valid(a, b) {
    return Ok(unevaluated(dargs, x));
  }
  let e = || id_expr("E");
  // 1 - E^((a (1 - x^b))/b) x^(b-1).
  let body = |t: &Expr| -> Result<Expr, InterpreterError> {
    let exponent = div2(
      times2(
        a.clone(),
        plus2(int(1), times2(int(-1), pow2(t.clone(), b.clone()))),
      ),
      b.clone(),
    );
    let e_factor = pow2(e(), exponent);
    let x_factor = pow2(t.clone(), plus2(int(-1), b.clone()));
    eval(&plus2(int(1), times2(int(-1), times2(e_factor, x_factor))))
  };
  if let Some(xv) = ms_numeric(&x) {
    if xv < 1.0 {
      return Ok(int(0));
    }
    return body(&x);
  }
  if !matches!(&x, Expr::Identifier(_)) {
    return Ok(unevaluated(dargs, x));
  }
  Ok(piecewise(
    vec![(
      body(&x)?,
      comparison(x.clone(), ComparisonOp::GreaterEqual, int(1)),
    )],
    int(0),
  ))
}

/// Mean and variance for BenktanderWeibullDistribution[a, b]:
/// Mean = 1 + 1/a; Variance = (-1 + 2 a E^(a/b) ExpIntegralE[1 - 1/b, a/b]/b)/a^2.
fn benktander_weibull_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  let [a, b] = dargs else {
    return Err(InterpreterError::EvaluationError(
      "BenktanderWeibullDistribution expects 2 arguments".into(),
    ));
  };
  let e = || id_expr("E");
  let mean = eval(&plus2(int(1), div2(int(1), a.clone())))?;
  // (-1 + (2 a E^(a/b) ExpIntegralE[1 - 1/b, a/b]) / b) / a^2.
  let exp_int = call(
    "ExpIntegralE",
    vec![
      plus2(int(1), times2(int(-1), div2(int(1), b.clone()))),
      div2(a.clone(), b.clone()),
    ],
  );
  let numer = plus2(
    int(-1),
    div2(
      times2(
        times2(int(2), a.clone()),
        times2(pow2(e(), div2(a.clone(), b.clone())), exp_int),
      ),
      b.clone(),
    ),
  );
  let variance = eval(&div2(numer, pow2(a.clone(), int(2))))?;
  Ok((mean, variance))
}

/// PDF for SinghMaddalaDistribution[q, a, b] (Burr XII) on x > 0:
/// a q x^(a-1) (1 + (x/b)^a)^(-1-q) / b^a.
fn pdf_singh_maddala(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "SinghMaddalaDistribution expects 3 arguments".into(),
    ));
  }
  let (q, a, b) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let aq = times2(a.clone(), q.clone());
  let x_pow = pow2(x.clone(), minus2(a.clone(), int(1)));
  let x_over_b_to_a = pow2(div2(x.clone(), b.clone()), a.clone());
  let bracket = pow2(plus2(int(1), x_over_b_to_a), minus2(int(-1), q));
  let b_to_a = pow2(b, a);
  let density = div2(times2(times2(aq, x_pow), bracket), b_to_a);
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(density, cond)], int(0)))
}

/// CDF for SinghMaddalaDistribution[q, a, b] on x > 0:
/// 1 - (1 + (x/b)^a)^(-q).
fn cdf_singh_maddala(
  dargs: &[Expr],
  x: Expr,
) -> Result<Expr, InterpreterError> {
  if dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "SinghMaddalaDistribution expects 3 arguments".into(),
    ));
  }
  let (q, a, b) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let x_over_b_to_a = pow2(div2(x.clone(), b), a);
  let body = minus2(
    int(1),
    pow2(plus2(int(1), x_over_b_to_a), times2(int(-1), q)),
  );
  let cond = comparison(x, ComparisonOp::Greater, int(0));
  eval(&piecewise(vec![(body, cond)], int(0)))
}

/// Mean and variance for SinghMaddalaDistribution[q, a, b], each valid only
/// above a moment threshold (a q > 1 for the mean, a q > 2 for the variance)
/// and Indeterminate otherwise.
fn singh_maddala_mean_variance(
  dargs: &[Expr],
) -> Result<(Expr, Expr), InterpreterError> {
  if dargs.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "SinghMaddalaDistribution expects 3 arguments".into(),
    ));
  }
  let (q, a, b) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  let aq = times2(a.clone(), q.clone());
  let inv_a = div2(int(1), a.clone());
  let two_a = div2(int(2), a.clone());
  let g_q = gamma(q.clone());
  let g_1_inv_a = gamma(plus2(int(1), inv_a.clone()));
  let g_q_inv_a = gamma(plus2(times2(int(-1), inv_a), q.clone()));

  // Mean = b Gamma[1 + 1/a] Gamma[-1/a + q] / Gamma[q], for a q > 1.
  let mean_expr = div2(
    times2(times2(b.clone(), g_1_inv_a.clone()), g_q_inv_a.clone()),
    g_q.clone(),
  );
  let mean = piecewise(
    vec![(
      mean_expr,
      comparison(aq.clone(), ComparisonOp::Greater, int(1)),
    )],
    indeterminate(),
  );

  // Variance = b^2 (Gamma[1 + 2/a] Gamma[q] Gamma[-2/a + q]
  //   - Gamma[1 + 1/a]^2 Gamma[-1/a + q]^2) / Gamma[q]^2, for a q > 2.
  let g_2_a = gamma(plus2(int(1), two_a.clone()));
  let g_q_2a = gamma(plus2(times2(int(-1), two_a), q.clone()));
  let term1 = times2(times2(g_2_a, g_q.clone()), g_q_2a);
  let term2 = times2(pow2(g_1_inv_a, int(2)), pow2(g_q_inv_a, int(2)));
  let var_expr = div2(
    times2(pow2(b, int(2)), minus2(term1, term2)),
    pow2(g_q, int(2)),
  );
  let variance = piecewise(
    vec![(var_expr, comparison(aq, ComparisonOp::Greater, int(2)))],
    indeterminate(),
  );

  Ok((mean, variance))
}

/// Mean and variance for the 4-argument BetaPrimeDistribution[p, q, b, a]
/// (power b, scale a), each existing only above a moment threshold in b*q.
fn beta_prime4_mean_variance(dargs: &[Expr]) -> (Expr, Expr) {
  let (p, q, b, a) = (
    dargs[0].clone(),
    dargs[1].clone(),
    dargs[2].clone(),
    dargs[3].clone(),
  );
  let inv_b = div2(int(1), b.clone());
  let two_b = div2(int(2), b.clone());
  let bq = times2(b.clone(), q.clone());
  let g_p = gamma(p.clone());
  let g_q = gamma(q.clone());
  let g_1b_p = gamma(plus2(inv_b.clone(), p.clone()));
  let g_1b_q = gamma(plus2(times2(int(-1), inv_b), q.clone()));

  // Mean = a Gamma[1/b + p] Gamma[-1/b + q] / (Gamma[p] Gamma[q]), for 1 < b q.
  let mean_val = div2(
    times2(times2(a.clone(), g_1b_p.clone()), g_1b_q.clone()),
    times2(g_p.clone(), g_q.clone()),
  );
  let mean = piecewise(
    vec![(mean_val, comparison(int(1), ComparisonOp::Less, bq.clone()))],
    infinity(),
  );

  // Variance = a^2 (Gamma[p] Gamma[2/b + p] Gamma[q] Gamma[-2/b + q]
  //   - Gamma[1/b + p]^2 Gamma[-1/b + q]^2) / (Gamma[p]^2 Gamma[q]^2), b q > 2.
  let g_2b_p = gamma(plus2(two_b.clone(), p.clone()));
  let g_2b_q = gamma(plus2(times2(int(-1), two_b), q.clone()));
  let term1 = times2(times2(times2(g_p.clone(), g_2b_p), g_q.clone()), g_2b_q);
  let term2 = times2(pow2(g_1b_p, int(2)), pow2(g_1b_q, int(2)));
  let var_val = div2(
    times2(pow2(a, int(2)), minus2(term1, term2)),
    times2(pow2(g_p, int(2)), pow2(g_q, int(2))),
  );
  let variance = piecewise(
    vec![(var_val, comparison(bq, ComparisonOp::Greater, int(2)))],
    indeterminate(),
  );

  (mean, variance)
}

/// Mean and variance for the 3-argument ParetoDistribution[k, a, m]
/// (Type II / Lomax, scale k, location m).
fn pareto3_mean_variance(dargs: &[Expr]) -> (Expr, Expr) {
  let (k, a, m) = (dargs[0].clone(), dargs[1].clone(), dargs[2].clone());
  // Mean = k/(a - 1) + m, for a > 1.
  let mean = piecewise(
    vec![(
      plus2(div2(k.clone(), plus2(int(-1), a.clone())), m),
      comparison(a.clone(), ComparisonOp::Greater, int(1)),
    )],
    indeterminate(),
  );
  // Variance = a k^2 / ((a - 2)(a - 1)^2), for a > 2.
  let variance = piecewise(
    vec![(
      div2(
        times2(a.clone(), pow2(k, int(2))),
        times2(
          plus2(int(-2), a.clone()),
          pow2(plus2(int(-1), a.clone()), int(2)),
        ),
      ),
      comparison(a, ComparisonOp::Greater, int(2)),
    )],
    indeterminate(),
  );
  (mean, variance)
}

/// Mean and variance for the 4-argument ParetoDistribution[k, a, g, m]
/// (extra shape g), each existing only above a threshold in a/g.
fn pareto4_mean_variance(dargs: &[Expr]) -> (Expr, Expr) {
  let (k, a, g, m) = (
    dargs[0].clone(),
    dargs[1].clone(),
    dargs[2].clone(),
    dargs[3].clone(),
  );
  let g_a = gamma(a.clone());
  let g_amg = gamma(minus2(a.clone(), g.clone())); // Gamma[a - g]
  let g_1pg = gamma(plus2(int(1), g.clone())); // Gamma[1 + g]
  // Mean = m + k Gamma[a - g] Gamma[1 + g] / Gamma[a], for a > g.
  let mean = piecewise(
    vec![(
      plus2(
        m,
        div2(
          times2(times2(k.clone(), g_amg.clone()), g_1pg.clone()),
          g_a.clone(),
        ),
      ),
      comparison(a.clone(), ComparisonOp::Greater, g.clone()),
    )],
    indeterminate(),
  );
  // Variance = k^2 (-(Gamma[a-g]^2 Gamma[1+g]^2) + Gamma[a] Gamma[a-2g] Gamma[1+2g])
  //   / Gamma[a]^2, for a > 2 g.
  let g_am2g = gamma(minus2(a.clone(), times2(int(2), g.clone()))); // Gamma[a - 2 g]
  let g_1p2g = gamma(plus2(int(1), times2(int(2), g.clone()))); // Gamma[1 + 2 g]
  let term_neg = times2(pow2(g_amg, int(2)), pow2(g_1pg, int(2)));
  let term_pos = times2(times2(g_a.clone(), g_am2g), g_1p2g);
  let var_num =
    times2(pow2(k, int(2)), plus2(times2(int(-1), term_neg), term_pos));
  let variance = piecewise(
    vec![(
      div2(var_num, pow2(g_a, int(2))),
      comparison(a, ComparisonOp::Greater, times2(int(2), g)),
    )],
    indeterminate(),
  );
  (mean, variance)
}

/// The `{lo, hi}` bounds and base distribution of a
/// `TruncatedDistribution[{lo, hi}, dist]`.
fn truncated_parts(dist: &Expr) -> Option<(Expr, Expr, Expr)> {
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  if name != "TruncatedDistribution" || args.len() != 2 {
    return None;
  }
  let Expr::List(bounds) = &args[0] else {
    return None;
  };
  (bounds.len() == 2)
    .then(|| (bounds[0].clone(), bounds[1].clone(), args[1].clone()))
}

/// The probability mass the truncation keeps: `CDF[base, hi] - CDF[base, lo]`.
fn truncated_normalization(
  lo: &Expr,
  hi: &Expr,
  base: &Expr,
) -> Result<Expr, InterpreterError> {
  // The tail of a distribution keeps its digits.
  if is_infinite_bound(hi, true)
    && matches!(base, Expr::FunctionCall { name, .. }
      if name == "NormalDistribution")
  {
    return survival_function_ast(&[base.clone(), lo.clone()]);
  }
  let at = |x: &Expr| -> Result<Expr, InterpreterError> {
    if is_infinite_bound(x, true) {
      return Ok(int(1));
    }
    if is_infinite_bound(x, false) {
      return Ok(int(0));
    }
    cdf_ast(&[base.clone(), x.clone()])
  };
  crate::evaluator::evaluate_expr_to_expr(&call(
    "Subtract",
    vec![at(hi)?, at(lo)?],
  ))
}

/// `Mean`/`Variance` of a truncated distribution, by integrating the
/// renormalized density over the kept interval. Returns `None` when the
/// integral does not close.
pub fn truncated_mean_variance(
  dist: &Expr,
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  let Some((lo, hi, base)) = truncated_parts(dist) else {
    return Ok(None);
  };
  let z = truncated_normalization(&lo, &hi, &base)?;
  let x = id_expr("Global`truncx");
  // Integrate[x^k PDF[base, x], {x, lo, hi}] / z gives the k-th raw moment.
  let moment = |k: i128| -> Result<Option<Expr>, InterpreterError> {
    let density = pdf_ast(&[base.clone(), x.clone()])?;
    if matches!(&density, Expr::FunctionCall { name, .. } if name == "PDF") {
      return Ok(None);
    }
    let integrand = times(vec![pow(x.clone(), Expr::Integer(k)), density]);
    let integral = crate::evaluator::evaluate_expr_to_expr(&call(
      "Integrate",
      vec![
        integrand,
        Expr::List(vec![x.clone(), lo.clone(), hi.clone()].into()),
        rule_expr(
          id_expr("Assumptions"),
          call1("DistributionParameterAssumptions", base.clone()),
        ),
      ],
    ))?;
    if matches!(&integral, Expr::FunctionCall { name, .. } if name == "Integrate")
    {
      return Ok(None);
    }
    Ok(Some(crate::evaluator::evaluate_expr_to_expr(&div(
      integral,
      z.clone(),
    ))?))
  };

  let (Some(m1), Some(m2)) = (moment(1)?, moment(2)?) else {
    return Ok(None);
  };
  let variance = crate::evaluator::evaluate_expr_to_expr(&call(
    "Subtract",
    vec![m2, pow(m1.clone(), Expr::Integer(2))],
  ))?;
  Ok(Some((simplest(m1)?, simplest(variance)?)))
}

/// An exact moment in its simplest form.
fn simplest(moment: Expr) -> Result<Expr, InterpreterError> {
  if contains_inexact_real(&moment) {
    return Ok(moment);
  }
  eval(&call1("Simplify", moment))
}

/// `PDF`/`CDF`/`Quantile` of a truncated distribution, each expressed through
/// the base distribution and the kept probability mass. Returns `None` when
/// the argument is not a TruncatedDistribution.
pub fn truncated_distribution_value(
  head: &str,
  dist: &Expr,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Some((lo, hi, base)) = truncated_parts(dist) else {
    return Ok(None);
  };
  let z = truncated_normalization(&lo, &hi, &base)?;
  let eval = |name: &str, args: Vec<Expr>| -> Result<Expr, InterpreterError> {
    crate::evaluator::evaluate_expr_to_expr(&call(name, args))
  };
  // Whether x lies in the kept interval, when that is decidable.
  let inside = |x: &Expr| -> Option<bool> {
    let cmp = eval(
      "And",
      vec![
        Expr::Comparison {
          operands: vec![lo.clone(), x.clone()],
          operators: vec![ComparisonOp::LessEqual],
        },
        Expr::Comparison {
          operands: vec![x.clone(), hi.clone()],
          operators: vec![ComparisonOp::LessEqual],
        },
      ],
    )
    .ok()?;
    match cmp {
      Expr::Identifier(ref b) if b == "True" => Some(true),
      Expr::Identifier(ref b) if b == "False" => Some(false),
      _ => None,
    }
  };

  match head {
    "PDF" => match inside(x) {
      Some(true) => {
        Ok(Some(eval("Divide", vec![pdf_ast(&[base, x.clone()])?, z])?))
      }
      Some(false) => Ok(Some(Expr::Integer(0))),
      None => Ok(super::derived_distributions::truncated_density(
        &lo, &hi, &base, x,
      )),
    },
    "CDF" => match inside(x) {
      Some(true) => Ok(Some(eval(
        "Divide",
        vec![
          eval(
            "Subtract",
            vec![cdf_ast(&[base.clone(), x.clone()])?, cdf_ast(&[base, lo])?],
          )?,
          z,
        ],
      )?)),
      // Below the interval nothing has accumulated; above it, everything has.
      Some(false) => {
        let below = eval("Less", vec![x.clone(), lo.clone()])
          .is_ok_and(|r| matches!(&r, Expr::Identifier(b) if b == "True"));
        Ok(Some(Expr::Integer(i128::from(!below))))
      }
      None => Ok(None),
    },
    "Quantile" if let Expr::List(items) = x => {
      quantiles_of_list(dist, items).map(Some)
    }
    "Quantile" if is_no_probability(x) => {
      Ok(Some(unevaluated("Quantile", &[dist.clone(), x.clone()])))
    }
    // Map the requested quantile onto the base distribution's scale.
    "Quantile" => {
      let base_q = eval(
        "Plus",
        vec![
          cdf_ast(&[base.clone(), lo])?,
          eval("Times", vec![x.clone(), z])?,
        ],
      )?;
      Ok(Some(quantile_ast(&[base, base_q])?))
    }
    _ => Ok(None),
  }
}

/// Whether `x` is a number outside the range of a probability.
fn is_no_probability(x: &Expr) -> bool {
  is_infinite_bound(x, true)
    || is_infinite_bound(x, false)
    || matches!(x, Expr::Identifier(s) if s == "ComplexInfinity")
    || crate::functions::math_ast::try_eval_to_f64(x)
      .is_some_and(|p| !(0.0..=1.0).contains(&p))
}

fn quantiles_of_list(
  dist: &Expr,
  items: &[Expr],
) -> Result<Expr, InterpreterError> {
  items
    .iter()
    .map(|q| quantile_ast(&[dist.clone(), q.clone()]))
    .collect::<Result<_, _>>()
    .map(Expr::List)
}

/// The `{lo, hi}` bounds and base distribution of a
/// `CensoredDistribution[{lo, hi}, dist]`.
fn censored_parts(dist: &Expr) -> Option<(Expr, Expr, Expr)> {
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  if name != "CensoredDistribution" || args.len() != 2 {
    return None;
  }
  let Expr::List(bounds) = &args[0] else {
    return None;
  };
  (bounds.len() == 2)
    .then(|| (bounds[0].clone(), bounds[1].clone(), args[1].clone()))
}

fn is_infinite_bound(e: &Expr, positive: bool) -> bool {
  let rendered = expr_to_string(e);
  rendered == if positive { "Infinity" } else { "-Infinity" }
}

/// `CDF`/`Quantile` of a censored distribution. Censoring clamps values to
/// the interval rather than discarding them, so the CDF is the base CDF held
/// at 0 below the range and at 1 from the top of the range on, and a quantile
/// is the base quantile clamped. `PDF` is deliberately absent: the clamped
/// variable has atoms at the endpoints, and wolframscript leaves it
/// unevaluated too.
pub fn censored_distribution_value(
  head: &str,
  dist: &Expr,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Some((lo, hi, base)) = censored_parts(dist) else {
    return Ok(None);
  };
  let eval = |name: &str, args: Vec<Expr>| -> Result<Expr, InterpreterError> {
    crate::evaluator::evaluate_expr_to_expr(&call(name, args))
  };
  let decides = |a: &Expr, op: ComparisonOp, b: &Expr| -> Option<bool> {
    let r = crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
      operands: vec![a.clone(), b.clone()],
      operators: vec![op],
    })
    .ok()?;
    match r {
      Expr::Identifier(ref t) if t == "True" => Some(true),
      Expr::Identifier(ref t) if t == "False" => Some(false),
      _ => None,
    }
  };

  match head {
    "CDF" => {
      use ComparisonOp as C;
      if decides(x, C::Less, &lo) == Some(true) {
        return Ok(Some(Expr::Integer(0)));
      }
      if decides(x, C::GreaterEqual, &hi) == Some(true) {
        return Ok(Some(Expr::Integer(1)));
      }
      // Inside the range the base CDF is unchanged.
      match decides(x, C::Less, &hi) {
        Some(true) => Ok(Some(cdf_ast(&[base, x.clone()])?)),
        Some(false) => Ok(None),
        None => censored_symbolic_cdf(&lo, &hi, &base, x),
      }
    }
    "Quantile" if let Expr::List(items) = x => {
      quantiles_of_list(dist, items).map(Some)
    }
    "Quantile" if is_no_probability(x) => {
      Ok(Some(unevaluated("Quantile", &[dist.clone(), x.clone()])))
    }
    "Quantile" => {
      let q = quantile_ast(&[base, x.clone()])?;
      let clamped = eval("Max", vec![lo, eval("Min", vec![q, hi])?])?;
      Ok(Some(clamped))
    }
    _ => Ok(None),
  }
}

/// The CDF of `CensoredDistribution[{lo, hi}, base]` at a symbolic `x`, as
/// a `Piecewise` that is 0 below `lo`, for the shapes whose wolframscript
/// form is known: a range open above (`{-1, ∞}`: the base CDF from `lo` on)
/// and a degenerate range (`{2, 2}`: a unit step at `hi`).
fn censored_symbolic_cdf(
  lo: &Expr,
  hi: &Expr,
  base: &Expr,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let cmp = |a: &Expr, op: ComparisonOp, b: &Expr| Expr::Comparison {
    operands: vec![a.clone(), b.clone()],
    operators: vec![op],
  };
  if is_infinite_bound(lo, false) {
    return Ok(None);
  }
  if is_infinite_bound(hi, true) {
    let value = cdf_ast(&[base.clone(), x.clone()])?;
    let opaque = |e: &Expr| {
      matches!(e, Expr::FunctionCall { name, .. }
        if name == "CDF" || name == "Piecewise")
    };
    if opaque(&value) {
      return Ok(None);
    }
    let cond = cmp(x, ComparisonOp::GreaterEqual, lo);
    return Ok(Some(eval(&piecewise(vec![(value, cond)], int(0)))?));
  }
  if expr_to_string(lo) == expr_to_string(hi) {
    let cond = cmp(x, ComparisonOp::GreaterEqual, hi);
    return Ok(Some(eval(&piecewise(vec![(int(1), cond)], int(0)))?));
  }
  Ok(None)
}

/// `Mean`/`Variance` of a censored distribution. The clamped variable puts the
/// mass below the range onto `lo` and the mass above it onto `hi`, so each raw
/// moment is those two atoms plus the base integral over the range. Returns
/// `None` when the integral does not close (a discrete base, for instance).
pub fn censored_mean_variance(
  dist: &Expr,
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  let Some((lo, hi, base)) = censored_parts(dist) else {
    return Ok(None);
  };
  let x = id_expr("Global`censx");
  let eval = |name: &str, args: Vec<Expr>| -> Result<Expr, InterpreterError> {
    crate::evaluator::evaluate_expr_to_expr(&call(name, args))
  };

  let moment = |k: i128| -> Result<Option<Expr>, InterpreterError> {
    let density = pdf_ast(&[base.clone(), x.clone()])?;
    if matches!(&density, Expr::FunctionCall { name, .. } if name == "PDF") {
      return Ok(None);
    }
    let power = |base_expr: &Expr| pow(base_expr.clone(), Expr::Integer(k));
    let integral = eval(
      "Integrate",
      vec![
        eval("Times", vec![power(&x), density])?,
        Expr::List(vec![x.clone(), lo.clone(), hi.clone()].into()),
      ],
    )?;
    if matches!(&integral, Expr::FunctionCall { name, .. } if name == "Integrate")
    {
      return Ok(None);
    }
    let mut total = integral;
    // An infinite endpoint carries no mass, so it contributes no atom.
    if !is_infinite_bound(&lo, false) {
      let below = cdf_ast(&[base.clone(), lo.clone()])?;
      total =
        eval("Plus", vec![total, eval("Times", vec![power(&lo), below])?])?;
    }
    if !is_infinite_bound(&hi, true) {
      let above = eval(
        "Subtract",
        vec![Expr::Integer(1), cdf_ast(&[base.clone(), hi.clone()])?],
      )?;
      total =
        eval("Plus", vec![total, eval("Times", vec![power(&hi), above])?])?;
    }
    Ok(Some(total))
  };

  let (Some(m1), Some(m2)) = (moment(1)?, moment(2)?) else {
    return Ok(None);
  };
  let variance = eval("Subtract", vec![m2, pow(m1.clone(), Expr::Integer(2))])?;
  Ok(Some((m1, variance)))
}

/// Numeric parameters `(nu, delta)` and point of a
/// `NoncentralStudentTDistribution[nu, delta]` evaluation. `None` when any
/// of them is symbolic or `nu` is not positive, in which case the caller
/// leaves the call unevaluated.
fn noncentral_student_t_numeric(
  dargs: &[Expr],
  x: &Expr,
) -> Option<(f64, f64, f64)> {
  if dargs.len() != 2 {
    return None;
  }
  let nu = crate::functions::math_ast::try_eval_to_f64(&dargs[0])?;
  let delta = crate::functions::math_ast::try_eval_to_f64(&dargs[1])?;
  let xv = crate::functions::math_ast::try_eval_to_f64(x)?;
  (nu > 0.0).then_some((nu, delta, xv))
}

/// Distribution function of the noncentral t distribution (Lenth's
/// algorithm AS 243: Poisson-weighted series of incomplete beta terms).
fn noncentral_student_t_cdf_f64(t: f64, nu: f64, delta: f64) -> f64 {
  if delta == 0.0 {
    let x = nu / (nu + t * t);
    let tail = 0.5
      * crate::functions::math_ast::gamma::beta_regularized_numeric(
        x,
        nu / 2.0,
        0.5,
      );
    return if t > 0.0 { 1.0 - tail } else { tail };
  }
  let (tt, del, negdel) = if t >= 0.0 {
    (t, delta, false)
  } else {
    (-t, -delta, true)
  };
  let x = tt * tt / (tt * tt + nu);
  let mut tnc = 0.0;
  if x > 0.0 {
    let lambda = del * del;
    let mut p = 0.5 * (-0.5 * lambda).exp();
    let mut q = (2.0 / std::f64::consts::PI).sqrt() * p * del;
    let mut s = 0.5 - p;
    let mut a = 0.5;
    let b = 0.5 * nu;
    let rxb = (1.0 - x).powf(b);
    let albeta = 0.5 * std::f64::consts::PI.ln()
      + crate::functions::math_ast::gamma::lgamma(b)
      - crate::functions::math_ast::gamma::lgamma(0.5 + b);
    let mut xodd =
      crate::functions::math_ast::gamma::beta_regularized_numeric(x, a, b);
    let mut godd = 2.0 * rxb * (a * x.ln() - albeta).exp();
    let mut xeven = 1.0 - rxb;
    let mut geven = b * x * rxb;
    tnc = p * xodd + q * xeven;
    for it in 1..5000 {
      let itf = it as f64;
      a += 1.0;
      xodd -= godd;
      xeven -= geven;
      godd *= x * (a + b - 1.0) / a;
      geven *= x * (a + b - 0.5) / (a + 0.5);
      p *= lambda / (2.0 * itf);
      q *= lambda / (2.0 * itf + 1.0);
      tnc += p * xodd + q * xeven;
      s -= p;
      if s < -1e-10 || 2.0 * s * (xodd - godd) < 1e-13 {
        break;
      }
    }
  }
  tnc += std_normal_cdf(-del);
  let r = if negdel { 1.0 - tnc } else { tnc };
  r.clamp(0.0, 1.0)
}

/// CDF[NoncentralStudentTDistribution[nu, delta], x] for numeric arguments.
fn cdf_noncentral_student_t(dargs: &[Expr], x: Expr) -> Expr {
  match noncentral_student_t_numeric(dargs, &x) {
    Some((nu, delta, xv)) => {
      Expr::Real(noncentral_student_t_cdf_f64(xv, nu, delta))
    }
    None => call(
      "CDF",
      vec![unevaluated("NoncentralStudentTDistribution", dargs), x],
    ),
  }
}

/// PDF[NoncentralStudentTDistribution[nu, delta], x] for numeric arguments,
/// from the identity f(x) = nu/x (F_{nu+2}(x Sqrt[1 + 2/nu]) - F_nu(x)).
fn pdf_noncentral_student_t(dargs: &[Expr], x: Expr) -> Expr {
  match noncentral_student_t_numeric(dargs, &x) {
    Some((nu, delta, xv)) => {
      let pdf = if xv == 0.0 {
        // Limit x -> 0 of the density.
        (-0.5 * delta * delta).exp()
          * crate::functions::math_ast::gamma::lgamma(f64::midpoint(nu, 1.0))
            .exp()
          / ((std::f64::consts::PI * nu).sqrt()
            * crate::functions::math_ast::gamma::lgamma(nu / 2.0).exp())
      } else {
        let hi = noncentral_student_t_cdf_f64(
          xv * (1.0 + 2.0 / nu).sqrt(),
          nu + 2.0,
          delta,
        );
        let lo = noncentral_student_t_cdf_f64(xv, nu, delta);
        nu / xv * (hi - lo)
      };
      Expr::Real(pdf)
    }
    None => call(
      "PDF",
      vec![unevaluated("NoncentralStudentTDistribution", dargs), x],
    ),
  }
}

// ─── SmoothKernelDistribution ───────────────────────────────────────

/// The kernels of `SmoothKernelDistribution`. The Gaussian and
/// Epanechnikov ones have unit variance (the bandwidth is their standard
/// deviation), the others are the textbook kernels on [-1, 1], as Wolfram
/// does.
#[derive(Clone, Copy)]
enum SmoothKernel {
  Gaussian,
  Epanechnikov,
  Rectangular,
  Triangular,
  Biweight,
  Cosine,
}

impl SmoothKernel {
  fn density(self, u: f64) -> f64 {
    match self {
      Self::Gaussian => {
        (-u * u / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt()
      }
      Self::Epanechnikov => {
        let r = 5f64.sqrt();
        if u.abs() < r {
          3.0 / (4.0 * r) * (1.0 - u * u / 5.0)
        } else {
          0.0
        }
      }
      Self::Rectangular => {
        let r = 3f64.sqrt();
        if u.abs() < r { 1.0 / (2.0 * r) } else { 0.0 }
      }
      // wolframscript scales only the Epanechnikov kernel to unit
      // variance; the triangular, biweight and cosine kernels live on
      // [-1, 1] (decoded from its stored density grids).
      Self::Triangular => {
        if u.abs() < 1.0 {
          1.0 - u.abs()
        } else {
          0.0
        }
      }
      Self::Biweight => {
        if u.abs() < 1.0 {
          15.0 / 16.0 * (1.0 - u * u).powi(2)
        } else {
          0.0
        }
      }
      Self::Cosine => {
        if u.abs() < 1.0 {
          std::f64::consts::FRAC_PI_4 * (std::f64::consts::FRAC_PI_2 * u).cos()
        } else {
          0.0
        }
      }
    }
  }
}

fn erfc_f64(x: f64) -> f64 {
  let v =
    crate::evaluator::evaluate_function_call_ast("Erfc", &[Expr::Real(x)]);
  match v {
    Ok(Expr::Real(r)) => r,
    _ => f64::NAN,
  }
}

/// The data, bandwidth and kernel of `SmoothKernelDistribution[data, bw,
/// kernel]`. A bandwidth of `Automatic` or `"Silverman"` follows
/// Silverman's rule, `0.9 Min[σ, IQR/1.34] n^(-1/5)`, with the sample
/// standard deviation and Wolfram's default interquartile range.
fn smooth_kernel_parts(
  dargs: &[Expr],
) -> Option<(Vec<f64>, f64, SmoothKernel)> {
  if dargs.is_empty() || dargs.len() > 3 {
    return None;
  }
  let Expr::List(items) = &dargs[0] else {
    return None;
  };
  let data: Vec<f64> =
    items.iter().map(try_eval_to_f64).collect::<Option<_>>()?;
  if data.len() < 2 {
    return None;
  }
  let bandwidth = match dargs.get(1) {
    None => None,
    Some(Expr::Identifier(s)) if s == "Automatic" => None,
    Some(Expr::String(s)) if s == "Silverman" => None,
    Some(other) => Some(try_eval_to_f64(other).filter(|h| *h > 0.0)?),
  };
  let bandwidth = bandwidth.unwrap_or_else(|| silverman_bandwidth(&data));
  let kernel = match dargs.get(2) {
    None => SmoothKernel::Gaussian,
    Some(Expr::String(s)) => match s.as_str() {
      "Gaussian" => SmoothKernel::Gaussian,
      "Epanechnikov" => SmoothKernel::Epanechnikov,
      "Rectangular" => SmoothKernel::Rectangular,
      "Triangular" => SmoothKernel::Triangular,
      "Biweight" => SmoothKernel::Biweight,
      "Cosine" => SmoothKernel::Cosine,
      _ => return None,
    },
    Some(_) => return None,
  };
  (bandwidth > 0.0 && bandwidth.is_finite())
    .then_some((data, bandwidth, kernel))
}

/// Silverman's rule of thumb, `0.9 Min[σ, IQR/1.34] n^(-1/5)`, with the
/// sample standard deviation and Wolfram's default interquartile range.
pub(crate) fn silverman_bandwidth(data: &[f64]) -> f64 {
  let n = data.len() as f64;
  let mean = data.iter().sum::<f64>() / n;
  let sd =
    (data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
  let mut sorted = data.to_vec();
  sorted.sort_by(f64::total_cmp);
  let quantile =
    |p: f64| sorted[((n * p).ceil() as usize).clamp(1, sorted.len()) - 1];
  let iqr = quantile(0.75) - quantile(0.25);
  let spread = if iqr > 0.0 { sd.min(iqr / 1.34) } else { sd };
  0.9 * spread * n.powf(-0.2)
}

/// The density of a `SmoothKernelDistribution` the way wolframscript
/// stores it: 512 values on an even grid from `min - 5 h` to `max + 5 h`,
/// computed from the data linearly binned onto that grid, convolved with
/// the kernel (cut off beyond `5 h`) and scaled so the trapezoid rule
/// integrates to 1. Between grid points the density is linear. Decoded
/// against wolframscript's `DataDistribution["SmoothKernel", …]`: the grid
/// values agree to the last bit.
struct SmoothKernelGrid {
  lo: f64,
  delta: f64,
  values: Vec<f64>,
}

const SMOOTH_KERNEL_POINTS: usize = 512;

thread_local! {
  /// The last grid built (plots evaluate the same distribution many times).
  static SMOOTH_KERNEL_CACHE: std::cell::RefCell<Option<(Vec<u64>, std::rc::Rc<SmoothKernelGrid>)>> =
    const { std::cell::RefCell::new(None) };
}

fn smooth_kernel_grid(
  data: &[f64],
  h: f64,
  kernel: SmoothKernel,
) -> std::rc::Rc<SmoothKernelGrid> {
  let mut key: Vec<u64> = data.iter().map(|x| x.to_bits()).collect();
  key.push(h.to_bits());
  key.push(kernel as u64);
  if let Some(grid) = SMOOTH_KERNEL_CACHE.with(|c| {
    c.borrow()
      .as_ref()
      .filter(|(k, _)| *k == key)
      .map(|(_, g)| g.clone())
  }) {
    return grid;
  }
  let m = SMOOTH_KERNEL_POINTS;
  let min = data.iter().copied().fold(f64::INFINITY, f64::min);
  let max = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
  let (lo, hi) = (min - 5.0 * h, max + 5.0 * h);
  let delta = (hi - lo) / (m - 1) as f64;
  let node = |i: usize| lo + i as f64 * delta;
  // Linear binning: each point splits its unit weight between the two grid
  // points around it.
  let mut weights = vec![0.0; m];
  for x in data {
    let pos = (x - lo) / delta;
    let j = (pos.floor() as usize).min(m - 1);
    let frac = pos - j as f64;
    weights[j] += 1.0 - frac;
    if j + 1 < m {
      weights[j + 1] += frac;
    }
  }
  let occupied: Vec<usize> = (0..m).filter(|&j| weights[j] != 0.0).collect();
  let reach = (5.0 * h / delta).floor() as usize;
  let mut values: Vec<f64> = (0..m)
    .map(|i| {
      occupied
        .iter()
        .filter(|&&j| i.abs_diff(j) <= reach)
        .map(|&j| weights[j] * kernel.density((node(i) - node(j)) / h))
        .sum()
    })
    .collect();
  let total = (values.iter().sum::<f64>()
    - f64::midpoint(values[0], values[m - 1]))
    * delta;
  for v in &mut values {
    *v /= total;
  }
  let grid = std::rc::Rc::new(SmoothKernelGrid { lo, delta, values });
  SMOOTH_KERNEL_CACHE.with(|c| *c.borrow_mut() = Some((key, grid.clone())));
  grid
}

impl SmoothKernelGrid {
  fn hi(&self) -> f64 {
    self.lo + (self.values.len() - 1) as f64 * self.delta
  }

  /// The grid cell holding `x` and the fraction of the way across it.
  fn cell(&self, x: f64) -> (usize, f64) {
    let pos = (x - self.lo) / self.delta;
    let i = (pos.floor().max(0.0) as usize).min(self.values.len() - 2);
    (i, pos - i as f64)
  }

  fn pdf(&self, x: f64) -> f64 {
    if !(self.lo..=self.hi()).contains(&x) {
      return 0.0;
    }
    let (i, t) = self.cell(x);
    self.values[i] + t * (self.values[i + 1] - self.values[i])
  }

  fn cdf(&self, x: f64) -> f64 {
    if x <= self.lo {
      return 0.0;
    }
    if x >= self.hi() {
      return 1.0;
    }
    let (i, t) = self.cell(x);
    let full: f64 = (0..i)
      .map(|k| f64::midpoint(self.values[k], self.values[k + 1]) * self.delta)
      .sum();
    let at_x = self.values[i] + t * (self.values[i + 1] - self.values[i]);
    full + f64::midpoint(self.values[i], at_x) * t * self.delta
  }

  /// Mean and variance by the trapezoid rule on the grid; the variance gets
  /// `δ^2/3` on top, as wolframscript's does.
  fn mean_variance(&self) -> (f64, f64) {
    let m = self.values.len();
    let weight = |i: usize| {
      if i == 0 || i == m - 1 {
        self.delta / 2.0
      } else {
        self.delta
      }
    };
    let node = |i: usize| self.lo + i as f64 * self.delta;
    let mean: f64 = (0..m).map(|i| weight(i) * node(i) * self.values[i]).sum();
    let var: f64 = (0..m)
      .map(|i| weight(i) * (node(i) - mean).powi(2) * self.values[i])
      .sum::<f64>()
      + self.delta * self.delta / 3.0;
    (mean, var)
  }
}

/// PDF or CDF of a `SmoothKernelDistribution` at a numeric point, from its
/// grid density (see `smooth_kernel_grid`). `None` for a symbolic point or
/// an unsupported specification.
pub(crate) fn smooth_kernel_value(
  dargs: &[Expr],
  x: &Expr,
  cumulative: bool,
) -> Option<Expr> {
  let (data, h, kernel) = smooth_kernel_parts(dargs)?;
  let x = try_eval_to_f64(x)?;
  let grid = smooth_kernel_grid(&data, h, kernel);
  Some(Expr::Real(if cumulative {
    grid.cdf(x)
  } else {
    grid.pdf(x)
  }))
}

/// Mean and variance of a `SmoothKernelDistribution`, from its grid density.
fn smooth_kernel_mean_variance(dargs: &[Expr]) -> Option<(Expr, Expr)> {
  let (data, h, kernel) = smooth_kernel_parts(dargs)?;
  let (mean, var) = smooth_kernel_grid(&data, h, kernel).mean_variance();
  Some((Expr::Real(mean), Expr::Real(var)))
}

/// The automatic bandwidth of `KernelMixtureDistribution[data]` and its
/// square, both exact for exact data: Silverman's rule
/// `0.9 Min[σ, IQR/1.34] n^(-1/5)` (σ alone when the IQR vanishes, 1 when σ
/// does too), but never below half the smallest gap between distinct data
/// values. The square is the rule's own `0.81 spread^2 n^(-2/5)`, which is
/// the form wolframscript's `Variance` carries.
fn kernel_mixture_bandwidth(sorted: &[Expr]) -> Option<(Expr, Expr)> {
  let n = sorted.len();
  let values: Vec<f64> =
    sorted.iter().map(try_eval_to_f64).collect::<Option<_>>()?;
  let int = |k: i128| Expr::Integer(k);
  let list = Expr::List(sorted.to_vec().into());
  let quantile =
    |p: f64| sorted[((n as f64 * p).ceil() as usize).clamp(1, n) - 1].clone();
  let iqr = eval(&minus2(quantile(0.75), quantile(0.25))).ok()?;
  let variance = eval(&call1("Variance", list)).ok()?;
  // spread^2: the sample variance, or (IQR/1.34)^2 when that is smaller.
  let iqr_spread_squared =
    eval(&pow2(times2(iqr.clone(), make_rational(50, 67)), int(2))).ok()?;
  let spread_squared = match (try_eval_to_f64(&iqr), try_eval_to_f64(&variance))
  {
    (Some(q), Some(v)) if q > 0.0 && (q * 50.0 / 67.0).powi(2) < v => {
      iqr_spread_squared
    }
    (_, Some(v)) if v > 0.0 => variance.clone(),
    _ => int(1),
  };
  if sorted
    .iter()
    .any(crate::functions::math_ast::contains_inexact_real)
  {
    // Machine data: wolframscript's machine product, spread n^(-1/5) 0.9.
    let spread = try_eval_to_f64(&spread_squared)?.sqrt();
    let spread = match (try_eval_to_f64(&iqr), try_eval_to_f64(&variance)) {
      (Some(q), Some(v)) if q > 0.0 && (q * 50.0 / 67.0).powi(2) < v => {
        q * (50.0 / 67.0)
      }
      _ => spread,
    };
    let h = spread * (n as f64).powf(-0.2) * 0.9;
    let min_gap = values
      .windows(2)
      .map(|w| w[1] - w[0])
      .filter(|d| *d > 0.0)
      .fold(f64::INFINITY, f64::min);
    let h = if min_gap.is_finite() {
      h.max(min_gap / 2.0)
    } else {
      h
    };
    return Some((Expr::Real(h), Expr::Real(h * h)));
  }
  let rule = |power: i128| -> Option<Expr> {
    // (9/10)^power spread^power n^(-power/5)
    eval(&Expr::FunctionCall {
      name: "Times".to_string(),
      args: vec![
        make_rational(9i128.pow(power as u32), 10i128.pow(power as u32)),
        pow2(spread_squared.clone(), make_rational(power, 2)),
        pow2(int(n as i128), make_rational(-power, 5)),
      ]
      .into(),
    })
    .ok()
  };
  let (h, h2) = (rule(1)?, rule(2)?);
  let min_gap = values
    .windows(2)
    .map(|w| w[1] - w[0])
    .filter(|d| *d > 0.0)
    .fold(f64::INFINITY, f64::min);
  if min_gap.is_finite() && try_eval_to_f64(&h)? < min_gap / 2.0 {
    let gaps = sorted.windows(2).find(|w| {
      try_eval_to_f64(&w[1])
        .zip(try_eval_to_f64(&w[0]))
        .is_some_and(|(b, a)| b - a == min_gap)
    })?;
    let half_gap = eval(&times2(
      minus2(gaps[1].clone(), gaps[0].clone()),
      make_rational(1, 2),
    ))
    .ok()?;
    let squared = eval(&pow2(half_gap.clone(), int(2))).ok()?;
    return Some((half_gap, squared));
  }
  Some((h, h2))
}

/// `KernelMixtureDistribution[data]` / `KernelMixtureDistribution[data, h]`
/// with the (default) Gaussian kernel — wolframscript's container
/// `DataDistribution["KernelMixture", {1/n, "Gaussian", sorted data, h}, 1,
/// n]`, the equal-weight mixture of normal kernels of width `h` centered on
/// the data.
pub fn kernel_mixture_distribution_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("KernelMixtureDistribution", args));
  if args.is_empty() || args.len() > 3 {
    return unevaluated();
  }
  let Expr::List(items) = &args[0] else {
    return unevaluated();
  };
  if items.len() < 2 {
    return unevaluated();
  }
  let mut keyed: Vec<(f64, Expr)> = Vec::with_capacity(items.len());
  for item in items {
    match try_eval_to_f64(item) {
      Some(v) if v.is_finite() => keyed.push((v, item.clone())),
      _ => return unevaluated(),
    }
  }
  if !matches!(args.get(2), None | Some(Expr::String(_)))
    || matches!(args.get(2), Some(Expr::String(k)) if k != "Gaussian")
  {
    return unevaluated();
  }
  keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
  let sorted: Vec<Expr> = keyed.into_iter().map(|(_, e)| e).collect();
  let h = match args.get(1) {
    None => None,
    Some(Expr::Identifier(s)) if s == "Automatic" => None,
    Some(Expr::String(s)) if s == "Silverman" => None,
    Some(h) if try_eval_to_f64(h).is_some_and(|v| v > 0.0) => Some(h.clone()),
    Some(_) => return unevaluated(),
  };
  let h = match h {
    Some(h) => h,
    None => match kernel_mixture_bandwidth(&sorted) {
      Some((h, _)) => h,
      None => return unevaluated(),
    },
  };
  let n = sorted.len() as i128;
  let inexact = sorted
    .iter()
    .any(crate::functions::math_ast::contains_inexact_real);

  let weight = if inexact {
    Expr::Real(1.0 / n as f64)
  } else {
    make_rational(1, n)
  };
  Ok(call(
    "DataDistribution",
    vec![
      str_expr("KernelMixture"),
      Expr::List(
        vec![weight, str_expr("Gaussian"), Expr::List(sorted.into()), h].into(),
      ),
      Expr::Integer(1),
      Expr::Integer(n),
    ],
  ))
}

/// The weight, sorted data and bandwidth of a Gaussian
/// `DataDistribution["KernelMixture", …]`.
fn kernel_mixture_parts(dargs: &[Expr]) -> Option<(&Expr, &[Expr], &Expr)> {
  if dargs.len() != 4
    || !matches!(&dargs[0], Expr::String(s) if s == "KernelMixture")
  {
    return None;
  }
  let Expr::List(inner) = &dargs[1] else {
    return None;
  };
  match inner.as_slice() {
    [w, Expr::String(k), Expr::List(data), h] if k == "Gaussian" => {
      Some((w, data.as_slice(), h))
    }
    _ => None,
  }
}

/// The distinct data values with their multiplicities, in data order.
fn kernel_mixture_atoms(data: &[Expr]) -> Vec<(Expr, i128)> {
  let mut atoms: Vec<(Expr, i128)> = Vec::new();
  for v in data {
    match atoms.last_mut() {
      Some((last, count))
        if crate::evaluator::pattern_matching::expr_equal(last, v) =>
      {
        *count += 1;
      }
      _ => atoms.push((v.clone(), 1)),
    }
  }
  atoms
}

/// PDF or CDF of a Gaussian kernel mixture:
/// `w/h Σ c_i φ((x - v_i)/h)` and `w Σ c_i Erfc[-(x - v_i)/(√2 h)]/2`.
pub(crate) fn kernel_mixture_pdf_cdf(
  dargs: &[Expr],
  x: &Expr,
  cumulative: bool,
) -> Option<Result<Expr, InterpreterError>> {
  let (w, data, h) = kernel_mixture_parts(dargs)?;
  let int = Expr::Integer;
  let terms: Vec<Expr> = kernel_mixture_atoms(data)
    .into_iter()
    .map(|(v, c)| {
      let offset = plus(vec![x.clone(), times2(int(-1), v)]);
      let kernel = if cumulative {
        times2(
          make_rational(1, 2),
          call1(
            "Erfc",
            times2(
              times2(
                int(-1),
                pow2(times2(call1("Sqrt", int(2)), h.clone()), int(-1)),
              ),
              offset,
            ),
          ),
        )
      } else {
        times2(
          pow2(call1("Sqrt", times2(int(2), id_expr("Pi"))), int(-1)),
          call1(
            "Exp",
            times2(
              times2(
                int(-1),
                pow2(times2(int(2), pow2(h.clone(), int(2))), int(-1)),
              ),
              pow2(offset, int(2)),
            ),
          ),
        )
      };
      times2(int(c), kernel)
    })
    .collect();
  let scale = if cumulative {
    w.clone()
  } else {
    times2(w.clone(), pow2(h.clone(), int(-1)))
  };
  Some(eval(&times2(scale, plus(terms))))
}

/// Mean and variance of a Gaussian kernel mixture: the data's mean, and its
/// population variance plus the bandwidth squared (the bandwidth rule's own
/// square for an automatic bandwidth).
pub(crate) fn kernel_mixture_mean_variance(
  dargs: &[Expr],
) -> Option<Result<(Expr, Expr), InterpreterError>> {
  let (w, data, h) = kernel_mixture_parts(dargs)?;
  Some((|| {
    let int = Expr::Integer;
    let _ = w;
    let n = int(data.len() as i128);
    let mean = eval(&call("Divide", vec![plus(data.to_vec()), n.clone()]))?;
    // The population variance, as the sample variance's (n - 1)/n.
    let count = data.len() as i128;
    let _ = n;
    let population_variance = eval(&times2(
      call1("Variance", Expr::List(data.to_vec().into())),
      make_rational(count - 1, count),
    ))?;
    let h2 = match kernel_mixture_bandwidth(data) {
      Some((rule_h, rule_h2))
        if crate::evaluator::pattern_matching::expr_equal(&rule_h, h) =>
      {
        rule_h2
      }
      _ => eval(&pow2(h.clone(), int(2)))?,
    };
    let variance =
      eval(&call1("Together", plus(vec![population_variance, h2])))?;
    Ok((mean, variance))
  })())
}

/// Quantile of a Gaussian kernel mixture at a machine probability: the
/// point where the (increasing) CDF reaches `q`, bisected to the last bit.
pub(crate) fn kernel_mixture_quantile(dargs: &[Expr], q: f64) -> Option<Expr> {
  let (_, data, h) = kernel_mixture_parts(dargs)?;
  if !(0.0..=1.0).contains(&q) {
    return None;
  }
  let values: Vec<f64> =
    data.iter().map(try_eval_to_f64).collect::<Option<_>>()?;
  let h = try_eval_to_f64(h)?;
  if q == 0.0 {
    return Some(times2(Expr::Integer(-1), id_expr("Infinity")));
  }
  if q == 1.0 {
    return Some(id_expr("Infinity"));
  }
  let n = values.len() as f64;
  let cdf = |x: f64| {
    values
      .iter()
      .map(|v| 0.5 * erfc_f64(-(x - v) / (2f64.sqrt() * h)))
      .sum::<f64>()
      / n
  };
  let (mut lo, mut hi) = (values[0] - h, values[values.len() - 1] + h);
  while cdf(lo) > q {
    lo -= 2.0 * (hi - lo);
  }
  while cdf(hi) < q {
    hi += 2.0 * (hi - lo);
  }
  for _ in 0..200 {
    let mid = f64::midpoint(lo, hi);
    if mid <= lo || mid >= hi {
      break;
    }
    if cdf(mid) < q {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  Some(Expr::Real(f64::midpoint(lo, hi)))
}

/// The positive integer `n` and the interval `{a, c}` of a
/// `BatesDistribution[n]` / `BatesDistribution[n, {a, c}]` whose `n` is an
/// explicit integer, the case its piecewise PDF and CDF are written for.
fn bates_parts(dargs: &[Expr]) -> Option<(i128, Expr, Expr)> {
  let n = match dargs.first()? {
    Expr::Integer(n) if *n >= 1 && *n <= 40 => *n,
    _ => return None,
  };
  match dargs.get(1) {
    None => Some((n, int(0), int(1))),
    Some(Expr::List(ac)) if ac.len() == 2 => {
      crate::functions::math_ast::try_eval_to_f64(&ac[0])?;
      crate::functions::math_ast::try_eval_to_f64(&ac[1])?;
      Some((n, ac[0].clone(), ac[1].clone()))
    }
    _ => None,
  }
}

/// PDF (`cdf == false`) or CDF of a Bates distribution: the scaled
/// Irwin–Hall pieces on the n subintervals of [a, c]. The lower half
/// (subinterval k < n/2) is written in `x - b_j`, the upper half in
/// `t_j - x`, as wolframscript gives them; the CDF pieces are expanded in
/// `x` below the middle and in `1 - x` above it.
fn bates_piecewise(dargs: &[Expr], x: &Expr, cdf: bool) -> Option<Expr> {
  let (n, a, c) = bates_parts(dargs)?;
  let ev = |e: Expr| eval(&e).ok();
  let width = ev(minus2(c.clone(), a.clone()))?;
  // Breakpoints a + j (c - a)/n.
  let point =
    |j: i128| ev(plus2(a.clone(), times2(make_rational(j, n), width.clone())));
  let binomial = |j: i128| call("Binomial", vec![int(n), int(j)]);
  let sign = |j: i128| if j % 2 == 0 { int(1) } else { int(-1) };
  let power = if cdf { n } else { n - 1 };
  let factorial_term = call("Factorial", vec![int(power)]);
  let coefficient = ev(times2(
    pow2(int(n), int(n)),
    pow2(times2(factorial_term, pow2(width.clone(), int(n))), int(-1)),
  ))?;
  let inequality = |lo: Expr, hi: Expr| {
    call(
      "Inequality",
      vec![
        lo,
        Expr::Identifier("LessEqual".into()),
        x.clone(),
        Expr::Identifier("Less".into()),
        hi,
      ],
    )
  };
  if n == 1 {
    let cond = comparison3(
      a.clone(),
      ComparisonOp::LessEqual,
      x.clone(),
      ComparisonOp::LessEqual,
      c.clone(),
    );
    return ev(if cdf {
      piecewise(
        vec![
          (int(0), comparison(x.clone(), ComparisonOp::Less, a.clone())),
          (
            call(
              "Expand",
              vec![times2(minus2(x.clone(), a.clone()), pow2(width, int(-1)))],
            ),
            cond,
          ),
        ],
        int(1),
      )
    } else {
      piecewise(vec![(pow2(width, int(-1)), cond)], int(0))
    });
  }
  let u = id("Woxi`BatesU");
  let mut pieces =
    vec![(int(0), comparison(x.clone(), ComparisonOp::Less, a.clone()))];
  for k in 0..n {
    let lower = 2 * k < n;
    let terms: Vec<Expr> = if lower {
      (0..=k)
        .map(|j| {
          Some(times2(
            times2(sign(j), binomial(j)),
            pow2(minus2(x.clone(), point(j)?), int(power)),
          ))
        })
        .collect::<Option<_>>()?
    } else {
      (0..n - k)
        .map(|j| {
          Some(times2(
            times2(sign(j), binomial(j)),
            pow2(minus2(point(n - j)?, x.clone()), int(power)),
          ))
        })
        .collect::<Option<_>>()?
    };
    let sum = call("Plus", terms);
    let value = if !cdf {
      times2(coefficient.clone(), sum)
    } else if lower {
      call("Expand", vec![times2(coefficient.clone(), sum)])
    } else {
      // 1 - (the sum), as a polynomial in 1 - x.
      let poly = ev(call(
        "Expand",
        vec![minus2(int(1), times2(coefficient.clone(), sum))],
      ))?;
      let in_u = ev(call(
        "CoefficientList",
        vec![
          crate::functions::polynomial_ast::solve::substitute_expr(
            &poly,
            x,
            &minus2(int(1), u.clone()),
          ),
          u.clone(),
        ],
      ))?;
      let Expr::List(cs) = &in_u else { return None };
      // c0 + c1 (1 - x) + c2 (1 - x)^2 + …, the linear term written
      // -c1 (-1 + x) as wolframscript has it.
      let terms: Vec<Expr> = cs
        .iter()
        .enumerate()
        .map(|(k, ck)| match k {
          0 => ck.clone(),
          1 => times2(times2(int(-1), ck.clone()), plus2(int(-1), x.clone())),
          _ => {
            times2(ck.clone(), pow2(minus2(int(1), x.clone()), int(k as i128)))
          }
        })
        .collect();
      ev(call("Plus", terms))?
    };
    let cond = if k == n - 1 {
      comparison3(
        point(k)?,
        ComparisonOp::LessEqual,
        x.clone(),
        ComparisonOp::LessEqual,
        c.clone(),
      )
    } else {
      inequality(point(k)?, point(k + 1)?)
    };
    pieces.push((value, cond));
  }
  ev(piecewise(pieces, int(i128::from(cdf))))
}

fn id(name: &str) -> Expr {
  Expr::Identifier(name.to_string())
}

/// Mean and Variance of BatesDistribution[n] / [n, {a, c}]:
/// (a + c)/2 and (a - c)^2/(12 n).
fn bates_mean_variance(dargs: &[Expr]) -> Option<(Expr, Expr)> {
  let n = dargs.first()?.clone();
  let (a, c) = match dargs.get(1) {
    None => (int(0), int(1)),
    Some(Expr::List(ac)) if ac.len() == 2 => (ac[0].clone(), ac[1].clone()),
    _ => return None,
  };
  let mean =
    eval(&times2(make_rational(1, 2), plus2(a.clone(), c.clone()))).ok()?;
  let var = eval(&times2(
    pow2(minus2(a, c), int(2)),
    pow2(times2(int(12), n), int(-1)),
  ))
  .ok()?;
  Some((mean, var))
}

/// KDistribution[v, w]: PDF 4 (v/w)^((1+v)/2) x^v BesselK[v-1, 2 Sqrt[v/w] x]
/// / Gamma[v] and CDF 1 - 2 (v/w)^(v/2) x^v BesselK[v, 2 Sqrt[v/w] x]
/// / Gamma[v] on x > 0; Mean Sqrt[Pi] Sqrt[w/v] Pochhammer[v, 1/2]/2 and
/// Variance w (1 - Pi Pochhammer[v, 1/2]^2/(4 v)).
fn k_distribution(dargs: &[Expr], x: Option<Expr>, cdf: bool) -> Option<Expr> {
  let [v, w] = dargs else { return None };
  let ratio = times2(v.clone(), pow2(w.clone(), int(-1)));
  let x = x?;
  let argument = times2(times2(int(2), sqrt(ratio.clone())), x.clone());
  let value = if cdf {
    minus2(
      int(1),
      times2(
        times2(
          times2(
            int(2),
            pow2(ratio.clone(), times2(make_rational(1, 2), v.clone())),
          ),
          pow2(x.clone(), v.clone()),
        ),
        times2(
          call("BesselK", vec![v.clone(), argument]),
          pow2(gamma(v.clone()), int(-1)),
        ),
      ),
    )
  } else {
    times2(
      times2(
        times2(
          int(4),
          pow2(ratio, times2(make_rational(1, 2), plus2(int(1), v.clone()))),
        ),
        pow2(x.clone(), v.clone()),
      ),
      times2(
        call("BesselK", vec![plus2(int(-1), v.clone()), argument]),
        pow2(gamma(v.clone()), int(-1)),
      ),
    )
  };
  eval(&piecewise(
    vec![(value, comparison(x, ComparisonOp::Greater, int(0)))],
    int(0),
  ))
  .ok()
}

fn k_mean_variance(dargs: &[Expr]) -> Option<(Expr, Expr)> {
  let [v, w] = dargs else { return None };
  let poch = call("Pochhammer", vec![v.clone(), make_rational(1, 2)]);
  let mean = times2(
    make_rational(1, 2),
    times2(
      times2(
        sqrt(pi()),
        sqrt(times2(w.clone(), pow2(v.clone(), int(-1)))),
      ),
      poch.clone(),
    ),
  );
  let var = times2(
    w.clone(),
    minus2(
      int(1),
      times2(
        times2(pi(), pow2(poch, int(2))),
        pow2(times2(int(4), v.clone()), int(-1)),
      ),
    ),
  );
  Some((eval(&mean).ok()?, eval(&var).ok()?))
}

/// DavisDistribution[b, n, m]: PDF b^n (x - m)^(-1-n) / ((E^(b/(x-m)) - 1)
/// Gamma[n] Zeta[n]) on x > m; Mean m + b Zeta[n-1]/((n-1) Zeta[n]) for
/// n > 2 and the Variance for n > 3, Indeterminate otherwise.
fn davis_pdf(dargs: &[Expr], x: Expr) -> Option<Expr> {
  let [b, n, m] = dargs else { return None };
  let shifted = minus2(x.clone(), m.clone());
  let value = times2(
    times2(
      pow2(b.clone(), n.clone()),
      pow2(shifted.clone(), minus2(int(-1), n.clone())),
    ),
    pow2(
      times2(
        times2(
          plus2(
            int(-1),
            pow2(e(), times2(b.clone(), pow2(shifted, int(-1)))),
          ),
          gamma(n.clone()),
        ),
        call("Zeta", vec![n.clone()]),
      ),
      int(-1),
    ),
  );
  eval(&piecewise(
    vec![(value, comparison(x, ComparisonOp::Greater, m.clone()))],
    int(0),
  ))
  .ok()
}

fn davis_mean_variance(dargs: &[Expr]) -> Option<(Expr, Expr)> {
  let [b, n, m] = dargs else { return None };
  let zeta = |k: i128| call("Zeta", vec![plus2(int(k), n.clone())]);
  let mean = plus2(
    m.clone(),
    times2(
      times2(b.clone(), zeta(-1)),
      pow2(times2(plus2(int(-1), n.clone()), zeta(0)), int(-1)),
    ),
  );
  let var = times2(
    times2(
      pow2(b.clone(), int(2)),
      plus2(
        times2(minus2(int(2), n.clone()), pow2(zeta(-1), int(2))),
        times2(times2(plus2(int(-1), n.clone()), zeta(-2)), zeta(0)),
      ),
    ),
    pow2(
      times2(
        times2(
          plus2(int(-2), n.clone()),
          pow2(plus2(int(-1), n.clone()), int(2)),
        ),
        pow2(zeta(0), int(2)),
      ),
      int(-1),
    ),
  );
  let guarded = |value: Expr, bound: i128| {
    eval(&piecewise(
      vec![(
        value,
        comparison(n.clone(), ComparisonOp::Greater, int(bound)),
      )],
      indeterminate(),
    ))
  };
  Some((guarded(mean, 2).ok()?, guarded(var, 3).ok()?))
}

/// FisherZDistribution[n, m]: PDF 2 E^(n x) m^(m/2) n^(n/2)
/// (m + E^(2x) n)^(-(m+n)/2) / Beta[n/2, m/2] and CDF BetaRegularized[
/// E^(2x) n/(m + E^(2x) n), n/2, m/2].
fn fisher_z(dargs: &[Expr], x: Expr, cdf: bool) -> Option<Expr> {
  let [n, m] = dargs else { return None };
  let half = |e: &Expr| times2(make_rational(1, 2), e.clone());
  let grown = times2(pow2(e(), times2(int(2), x.clone())), n.clone());
  let value = if cdf {
    call(
      "BetaRegularized",
      vec![
        times2(grown.clone(), pow2(plus2(m.clone(), grown), int(-1))),
        half(n),
        half(m),
      ],
    )
  } else {
    times2(
      times2(
        times2(int(2), pow2(e(), times2(n.clone(), x))),
        times2(pow2(m.clone(), half(m)), pow2(n.clone(), half(n))),
      ),
      times2(
        pow2(
          plus2(m.clone(), grown),
          times2(make_rational(-1, 2), plus2(m.clone(), n.clone())),
        ),
        pow2(call("Beta", vec![half(n), half(m)]), int(-1)),
      ),
    )
  };
  eval(&value).ok()
}

fn make_rational(n: i128, d: i128) -> Expr {
  eval(&call("Rational", vec![int(n), int(d)]))
    .unwrap_or_else(|_| call("Rational", vec![int(n), int(d)]))
}

/// Mean and Variance of FisherZDistribution[n, m] in wolframscript's
/// hypergeometric form.
fn fisher_z_mean_variance(dargs: &[Expr]) -> Option<(Expr, Expr)> {
  let [n, m] = dargs else { return None };
  let half = |e: &Expr| times2(make_rational(1, 2), e.clone());
  let hyp = |a: Vec<Expr>, b: Vec<Expr>, z: Expr| {
    call(
      "HypergeometricPFQ",
      vec![Expr::List(a.into()), Expr::List(b.into()), z],
    )
  };
  let (hn, hm) = (half(n), half(m));
  let one_plus = |e: &Expr| plus2(int(1), e.clone());
  let sum_half = plus2(hm.clone(), hn.clone());
  let m_over_n = times2(m.clone(), pow2(n.clone(), int(-1)));
  let n_over_m = times2(n.clone(), pow2(m.clone(), int(-1)));
  let beta = call("Beta", vec![hn.clone(), hm.clone()]);
  // A = 2 (m/n)^(m/2) 3F2[{m/2, m/2, (m+n)/2}, {1+m/2, 1+m/2}, -m/n] / m^2
  //   - 2 3F2[{(m+n)/2, n/2, n/2}, {1+n/2, 1+n/2}, -n/m] / ((m/n)^(n/2) n^2)
  let first = times2(
    times2(int(2), pow2(m_over_n.clone(), hm.clone())),
    times2(
      hyp(
        vec![hm.clone(), hm.clone(), sum_half.clone()],
        vec![one_plus(&hm), one_plus(&hm)],
        times2(int(-1), m_over_n.clone()),
      ),
      pow2(m.clone(), int(-2)),
    ),
  );
  let second = times2(
    int(-2),
    times2(
      hyp(
        vec![sum_half.clone(), hn.clone(), hn.clone()],
        vec![one_plus(&hn), one_plus(&hn)],
        times2(int(-1), n_over_m.clone()),
      ),
      pow2(
        times2(pow2(m_over_n.clone(), hn.clone()), pow2(n.clone(), int(2))),
        int(-1),
      ),
    ),
  );
  let a = plus2(first, second);
  let mean = times2(a.clone(), pow2(beta.clone(), int(-1)));
  // Raw second moment: 4 m^(m/2) n^(n/2) (n^(-(m+n)/2) 4F3[…, -m/n]/m^3
  //   + m^(-(m+n)/2) 4F3[…, -n/m]/n^3) / Beta.
  let neg_sum = times2(make_rational(-1, 2), plus2(m.clone(), n.clone()));
  let raw2 = times2(
    times2(
      times2(int(4), pow2(m.clone(), hm.clone())),
      pow2(n.clone(), hn.clone()),
    ),
    times2(
      plus2(
        times2(
          times2(
            pow2(n.clone(), neg_sum.clone()),
            hyp(
              vec![hm.clone(), hm.clone(), hm.clone(), sum_half.clone()],
              vec![one_plus(&hm), one_plus(&hm), one_plus(&hm)],
              times2(int(-1), m_over_n),
            ),
          ),
          pow2(m.clone(), int(-3)),
        ),
        times2(
          times2(
            pow2(m.clone(), neg_sum),
            hyp(
              vec![sum_half, hn.clone(), hn.clone(), hn.clone()],
              vec![one_plus(&hn), one_plus(&hn), one_plus(&hn)],
              times2(int(-1), n_over_m),
            ),
          ),
          pow2(n.clone(), int(-3)),
        ),
      ),
      pow2(beta.clone(), int(-1)),
    ),
  );
  let var = plus2(
    times2(int(-1), times2(pow2(a, int(2)), pow2(beta, int(-2)))),
    raw2,
  );
  Some((eval(&mean).ok()?, eval(&var).ok()?))
}

/// E[g(x)] for an integrand built from `Boole` or `Piecewise`: the sum of
/// `g PDF` over the support of a discrete distribution, or its integral over
/// the real line for a continuous one; `None` if that does not evaluate.
fn indicator_expectation(
  expr: &Expr,
  var: &str,
  dist: &Expr,
  dist_name: &str,
  dargs: &[Expr],
) -> Option<Expr> {
  let x = id_expr(var);
  let density = eval(&call("PDF", vec![dist.clone(), x.clone()])).ok()?;
  if expr_contains_head(&density, "PDF") {
    return None;
  }
  if let Some((lo, _)) = discrete_support(dist_name, dargs)
    && let Some(result) = discrete_indicator_expectation(expr, var, dist, lo)
  {
    return Some(result);
  }
  let summand = times2(expr.clone(), density);
  let result = if let Some((lo, hi)) = discrete_support(dist_name, dargs) {
    let hi = hi.map_or(id_expr("Infinity"), int);
    eval(&call(
      "Sum",
      vec![summand, Expr::List(vec![x, int(lo), hi].into())],
    ))
    .ok()?
  } else if CONTINUOUS_DISTRIBUTIONS.contains(&dist_name) {
    eval(&call(
      "Integrate",
      vec![
        summand,
        Expr::List(
          vec![x, neg(id_expr("Infinity")), id_expr("Infinity")].into(),
        ),
      ],
    ))
    .ok()?
  } else {
    return None;
  };
  if expr_contains_head(&result, "Integrate")
    || expr_contains_head(&result, "Sum")
  {
    return None;
  }
  Some(result)
}

/// Univariate distributions with a density on the real line.
const CONTINUOUS_DISTRIBUTIONS: &[&str] = &[
  "ArcSinDistribution",
  "BetaDistribution",
  "CauchyDistribution",
  "ChiDistribution",
  "ChiSquareDistribution",
  "ErlangDistribution",
  "ExponentialDistribution",
  "ExtremeValueDistribution",
  "FRatioDistribution",
  "FrechetDistribution",
  "GammaDistribution",
  "GumbelDistribution",
  "HalfNormalDistribution",
  "InverseGammaDistribution",
  "InverseGaussianDistribution",
  "LaplaceDistribution",
  "LevyDistribution",
  "LogNormalDistribution",
  "LogisticDistribution",
  "MaxwellDistribution",
  "NakagamiDistribution",
  "NormalDistribution",
  "ParetoDistribution",
  "RayleighDistribution",
  "StudentTDistribution",
  "TriangularDistribution",
  "UniformDistribution",
  "WeibullDistribution",
];

/// E[g Boole[c]] over a discrete distribution whose support starts at `lo`,
/// when `c` compares the variable with constants: past its last cut the
/// condition no longer changes, so only finitely many support points differ
/// from E[g] (or, if the condition fails there, contribute at all).
fn discrete_indicator_expectation(
  expr: &Expr,
  var: &str,
  dist: &Expr,
  lo: i128,
) -> Option<Expr> {
  let factors: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    other => vec![other.clone()],
  };
  let is_indicator = |f: &Expr| {
    matches!(f, Expr::FunctionCall { name, args }
      if name == "Boole" && args.len() == 1)
  };
  let (indicators, rest): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(is_indicator);
  let [Expr::FunctionCall { args: cond, .. }] = indicators.as_slice() else {
    return None;
  };
  let cond = &cond[0];
  let mut cuts = Vec::new();
  if !crate::functions::calculus_ast::piecewise_condition_cuts(
    cond, var, &mut cuts,
  ) {
    return None;
  }
  let mut last = lo;
  for c in &cuts {
    let v = crate::functions::math_ast::try_eval_to_f64(c)?;
    if !v.is_finite() {
      return None;
    }
    last = last.max(v.ceil() as i128 + 1);
  }
  let g = match rest.len() {
    0 => int(1),
    1 => rest[0].clone(),
    _ => times(rest),
  };
  let holds_at = |k: i128| -> Option<bool> {
    match &eval(&crate::syntax::substitute_variable(cond, var, &int(k))).ok()? {
      Expr::Identifier(t) if t == "True" => Some(true),
      Expr::Identifier(f) if f == "False" => Some(false),
      _ => None,
    }
  };
  let tail_holds = holds_at(last + 1)?;
  // The support points up to `last` where the condition differs from the
  // tail, weighted by g and the mass there.
  let mut terms: Vec<Expr> = Vec::new();
  for k in lo..=last {
    if holds_at(k)? != tail_holds {
      let point =
        |e: &Expr| crate::syntax::substitute_variable(e, var, &int(k));
      let mass = call("PDF", vec![dist.clone(), int(k)]);
      terms.push(times2(point(&g), mass));
    }
  }
  let finite = eval(&call("Plus", terms)).ok()?;
  let result = if tail_holds {
    let whole = eval(&call(
      "Expectation",
      vec![g, call("Distributed", vec![id_expr(var), dist.clone()])],
    ))
    .ok()?;
    if expr_contains_head(&whole, "Expectation") {
      return None;
    }
    eval(&minus2(whole, finite)).ok()?
  } else {
    finite
  };
  eval(&call1("Together", result)).ok()
}
