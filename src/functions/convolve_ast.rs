//! Convolve[f, g, x, y] — symbolic convolution over the real line for a
//! recognized family of integrands:
//!
//! - DiracDelta[x] ⊛ g  →  g with x → y
//! - UnitBox[x] ⊛ UnitBox[x]  →  UnitTriangle[y]
//! - UnitStep[x] ⊛ UnitStep[x]  →  y*UnitStep[y]
//! - K·E^(-a(x-p)²) ⊛ K'·E^(-a'(x-p')²)
//!   →  K K' Sqrt[Pi/(a + a')] · E^(-(a a'/(a + a')) (y-p-p')²)
//!   Recognized via `Log`/`PowerExpand`/`Expand`, so any algebraic packaging
//!   of a (possibly shifted, possibly scaled) Gaussian matches — a bare
//!   `E^(-a x^2)`, `PDF[NormalDistribution[mu, sigma], x]`, etc.
//! - E^(-a x) UnitStep[x] ⊛ E^(-a x) UnitStep[x]  →  y E^(-a y) UnitStep[y]
//! - c UnitBox[m x + s] ⊛ h(x) UnitStep[x - a]  →  a Piecewise over the step
//! - UnitBox[x] ⊛ g  →  Integrate[g(y - x), {x, -1/2, 1/2}] for a smooth `g`
//!   whose integral has a closed form (e.g. a Gaussian or a Fresnel phase)
//!
//! Options (`Assumptions -> …`, `GenerateConditions -> …`) after the four
//! positional arguments are passed on to that `Integrate`.
//!
//! Results are constructed to match wolframscript's printed forms
//! (e.g. Sqrt[Pi/2]/E^(y^2/2), (y*UnitStep[y])/E^(2*y)).

#[allow(unused_imports)]
use super::*;
use crate::functions::math_ast::rat_reduce;

type Frac = (i128, i128);

fn frac(n: i128, d: i128) -> Frac {
  rat_reduce(n, d)
}

fn frac_to_expr(f: Frac) -> Expr {
  if f.1 == 1 {
    Expr::Integer(f.0)
  } else {
    call("Rational", vec![Expr::Integer(f.0), Expr::Integer(f.1)])
  }
}

/// `Convolve[f, g, x, y]`; what has no closed form of its own is taken apart
/// term by term.
pub fn convolve_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() >= 4 && args[..2].iter().any(|f| matches!(f, Expr::Integer(0)))
  {
    return Ok(Expr::Integer(0));
  }
  // At a point or an expression, the function is found first.
  if args.len() >= 4
    && matches!(args[2], Expr::Identifier(_))
    && !matches!(args[3], Expr::Identifier(_) | Expr::List(_))
    && !crate::syntax::is_rule_expr(&args[3])
  {
    const POINT: &str = "Convolve$y";
    let mut general = args.to_vec();
    general[3] = Expr::Identifier(POINT.into());
    let value = convolve_ast(&general)?;
    if crate::functions::dsolve_tools::mentions_head(&value, "Convolve") {
      return Ok(unevaluated("Convolve", args));
    }
    return crate::evaluator::evaluate_expr_to_expr(
      &crate::syntax::substitute_variable(&value, POINT, &args[3]),
    );
  }
  let result = convolve_whole(args)?;
  if args.len() < 4
    || !matches!(&result, Expr::FunctionCall { name, .. } if name == "Convolve")
  {
    return Ok(result);
  }
  for i in 0..2 {
    let terms =
      crate::functions::polynomial_ast::collect_additive_terms(&args[i]);
    if terms.len() < 2 {
      continue;
    }
    let parts = terms
      .into_iter()
      .map(|term| {
        let mut part = args.to_vec();
        part[i] = term;
        crate::evaluator::evaluate_function_call_ast("Convolve", &part)
      })
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_function_call_ast("Plus", &parts);
  }
  Ok(result)
}

fn convolve_whole(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("Convolve", args);
  if args.len() < 4 {
    return Ok(unevaluated(args));
  }
  let options = &args[4..];
  if !options.iter().all(|o| {
    matches!(o, Expr::Rule { .. } | Expr::RuleDelayed { .. })
      || matches!(o, Expr::FunctionCall { name, .. }
        if name == "Rule" || name == "RuleDelayed")
  }) {
    return Ok(unevaluated(args));
  }
  let full_args = args;
  let args = &args[..4];
  let x_var = match &args[2] {
    Expr::Identifier(v) => v.clone(),
    _ => return Ok(unevaluated(full_args)),
  };
  let y = match &args[3] {
    y @ Expr::Identifier(_) => y.clone(),
    _ => return Ok(unevaluated(full_args)),
  };

  let is_call_on_x = |e: &Expr, head: &str| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == head
        && args.len() == 1
        && matches!(&args[0], Expr::Identifier(v) if *v == x_var))
  };

  // A constant leaves the integral of the other function.
  for (f, g) in [(&args[0], &args[1]), (&args[1], &args[0])] {
    if crate::functions::calculus_ast::is_constant_wrt(f, &x_var)
      && !crate::functions::calculus_ast::is_constant_wrt(g, &x_var)
    {
      let range = Expr::List(
        vec![
          args[2].clone(),
          neg(id_expr("Infinity")),
          id_expr("Infinity"),
        ]
        .into(),
      );
      let whole = crate::evaluator::evaluate_function_call_ast(
        "Integrate",
        &[g.clone(), range],
      )?;
      if crate::functions::dsolve_tools::mentions_head(&whole, "Integrate") {
        break;
      }
      return crate::evaluator::evaluate_expr_to_expr(&times2(
        f.clone(),
        whole,
      ));
    }
  }

  // Factors free of the variable come out.
  let mut constants = Vec::new();
  let mut kept = Vec::new();
  for f in &args[..2] {
    let (free, rest): (Vec<Expr>, Vec<Expr>) =
      crate::functions::polynomial_ast::collect_multiplicative_factors(f)
        .into_iter()
        .partition(|e| {
          crate::functions::calculus_ast::is_constant_wrt(e, &x_var)
        });
    let free: Vec<Expr> = free
      .into_iter()
      .filter(|e| !matches!(e, Expr::Integer(1)))
      .collect();
    kept.push(if free.is_empty() {
      f.clone()
    } else {
      times(rest)
    });
    constants.extend(free);
  }
  // (The constants of two normal densities join the root of the result.)
  let of_densities = !constants.is_empty() && {
    let mut scaled = constants.clone();
    scaled.push(const_expr("Pi"));
    let scaled = crate::evaluator::evaluate_expr_to_expr(&times(scaled))?;
    crate::functions::math_ast::expr_to_rational(&scaled)
      .is_some_and(|(n, _)| n > 0)
      && args[..2]
        .iter()
        .all(|f| gaussian_shape(f, &x_var).is_some())
  };
  if !constants.is_empty()
    && !of_densities
    && !kept
      .iter()
      .any(|f| crate::functions::calculus_ast::is_constant_wrt(f, &x_var))
  {
    let mut inner = kept
      .iter()
      .map(crate::evaluator::evaluate_expr_to_expr)
      .collect::<Result<Vec<_>, _>>()?;
    inner.extend(full_args[2..].iter().cloned());
    constants.push(convolve_ast(&inner)?);
    return crate::evaluator::evaluate_expr_to_expr(&times(constants));
  }

  // DiracDelta[x] ⊛ g → g(y) (convolution is commutative; try both sides)
  for (f, g) in [(&args[0], &args[1]), (&args[1], &args[0])] {
    if is_call_on_x(f, "DiracDelta") {
      let substituted = crate::syntax::substitute_variable(g, &x_var, &y);
      return crate::evaluator::evaluate_expr_to_expr(&substituted);
    }
  }

  // DiracDelta[x - a] ⊛ g → g(y - a)
  for (f, g) in [(&args[0], &args[1]), (&args[1], &args[0])] {
    if let Expr::FunctionCall { name, args: at } = f
      && name == "DiracDelta"
      && let [at] = &at[..]
    {
      let shift = crate::evaluator::evaluate_expr_to_expr(&minus2(
        at.clone(),
        id_expr(&x_var),
      ))?;
      if crate::functions::polynomial_ast::contains_var(&shift, &x_var) {
        continue;
      }
      let point =
        crate::evaluator::evaluate_expr_to_expr(&plus2(y.clone(), shift))?;
      return crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_variable(g, &x_var, &point),
      );
    }
  }

  // UnitBox[x] ⊛ UnitBox[x] → UnitTriangle[y]
  if is_call_on_x(&args[0], "UnitBox") && is_call_on_x(&args[1], "UnitBox") {
    return Ok(call1("UnitTriangle", y));
  }

  let unit_step_y = || call1("UnitStep", y.clone());
  let e_sym = || id_expr("E");

  // UnitStep[x] ⊛ UnitStep[x] → y*UnitStep[y]
  if is_call_on_x(&args[0], "UnitStep") && is_call_on_x(&args[1], "UnitStep") {
    return Ok(times(vec![y.clone(), unit_step_y()]));
  }

  // K·E^(-a(x-p)²) ⊛ K'·E^(-a'(x-p')²) → see `gaussian_shape` doc comment.
  if let (Some((a, shift_f, k_f)), Some((b, shift_g, k_g))) = (
    gaussian_shape(&args[0], &x_var),
    gaussian_shape(&args[1], &x_var),
  ) {
    let s = frac(a.0 * b.1 + b.0 * a.1, a.1 * b.1); // a + b
    let q = frac(a.0 * b.0 * s.1, a.1 * b.1 * s.0); // a*b/(a + b)
    let sqrt_part = call1("Sqrt", div2(const_expr("Pi"), frac_to_expr(s)));
    let shift = plus(vec![shift_f, shift_g]);
    let y_shifted = simplest_signed_difference(&y, &shift);
    let y_sq = pow2(y_shifted, Expr::Integer(2));
    let exponent = match q {
      (1, 1) => y_sq,
      (1, r) => div2(y_sq, Expr::Integer(r)),
      (p, 1) => times(vec![Expr::Integer(p), y_sq]),
      (p, r) => div2(times(vec![Expr::Integer(p), y_sq]), Expr::Integer(r)),
    };
    // Normalized densities have the common root below: `1/Sqrt[52 Pi]`.
    let constant = crate::evaluator::evaluate_expr_to_expr(&times(vec![
      k_f.clone(),
      k_g.clone(),
      const_expr("Pi"),
    ]))?;
    if let Some((n, d)) =
      crate::functions::math_ast::expr_to_rational(&constant)
      && n > 0
    {
      let square = frac(n * n * s.1, d * d * s.0);
      let root = call1(
        "Sqrt",
        times(vec![
          frac_to_expr(frac(square.1, square.0)),
          const_expr("Pi"),
        ]),
      );
      return crate::evaluator::evaluate_expr_to_expr(&div2(
        Expr::Integer(1),
        times2(pow2(e_sym(), exponent), root),
      ));
    }
    let gaussian_part = div2(sqrt_part, pow2(e_sym(), exponent));
    let result = times(vec![k_f, k_g, gaussian_part]);
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }

  // E^(-a x) UnitStep[x] ⊛ (same a) → (y*UnitStep[y])/E^(a y)
  if let (Some(a), Some(b)) = (
    exp_step_rate(&args[0], &x_var),
    exp_step_rate(&args[1], &x_var),
  ) && a == b
  {
    let rate_term = match a {
      (1, 1) => y.clone(),
      (p, 1) => times(vec![Expr::Integer(p), y.clone()]),
      (p, r) => {
        div2(times(vec![Expr::Integer(p), y.clone()]), Expr::Integer(r))
      }
    };
    return Ok(div2(
      times(vec![y.clone(), unit_step_y()]),
      pow2(e_sym(), rate_term),
    ));
  }

  if let Some(value) = crate::functions::integral_operators::causal_convolution(
    &args[0], &args[1], &x_var, &y,
  )
  .or_else(|| {
    crate::functions::integral_operators::step_convolution(
      &args[0], &args[1], &x_var, &y,
    )
  }) {
    return Ok(value);
  }

  // A box ⊛ a function that starts at a point.
  for (f, g) in [(&args[0], &args[1]), (&args[1], &args[0])] {
    if let Some(value) = box_with_step(f, g, &x_var, &y) {
      return Ok(value);
    }
  }

  if let Some(value) = reciprocal_quadratics(&args[0], &args[1], &x_var, &y) {
    return Ok(value);
  }

  // UnitBox[x] ⊛ g → ∫_{-1/2}^{1/2} g(y - x) dx for a smooth g.
  for (f, g) in [(&args[0], &args[1]), (&args[1], &args[0])] {
    if !is_call_on_x(f, "UnitBox") {
      continue;
    }
    const NON_SMOOTH: [&str; 9] = [
      "UnitBox",
      "UnitStep",
      "HeavisideTheta",
      "DiracDelta",
      "Piecewise",
      "UnitTriangle",
      "Abs",
      "Sign",
      "Integrate",
    ];
    if NON_SMOOTH.iter().any(|h| {
      crate::functions::math_ast::numeric_utils::expr_contains_head(g, h)
    }) {
      continue;
    }
    let shifted = crate::syntax::substitute_variable(
      g,
      &x_var,
      &plus(vec![
        y.clone(),
        times(vec![Expr::Integer(-1), id_expr(&x_var)]),
      ]),
    );
    let half = frac_to_expr((1, 2));
    let mut integrate_args = vec![
      shifted,
      Expr::List(vec![id_expr(&x_var), frac_to_expr((-1, 2)), half].into()),
    ];
    integrate_args.extend(options.iter().cloned());
    let result = crate::evaluator::evaluate_expr_to_expr(&call(
      "Integrate",
      integrate_args,
    ))?;
    if crate::functions::math_ast::numeric_utils::expr_contains_head(
      &result,
      "Integrate",
    ) {
      break;
    }
    return Ok(result);
  }

  Ok(unevaluated(full_args))
}

/// `1/(k ((x - p)^2 + a^2)) ⊛ 1/(l ((x - q)^2 + b^2))` is
/// `Pi (a + b)/(k l a b ((y - p - q)^2 + (a + b)^2))`.
fn reciprocal_quadratics(
  f: &Expr,
  g: &Expr,
  x: &str,
  y: &Expr,
) -> Option<Expr> {
  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let parts = |e: &Expr| -> Option<(Expr, Expr, Expr)> {
    let below = ev(call1("Expand", pow2(e.clone(), Expr::Integer(-1))))?;
    let coefficients =
      crate::functions::coefficient_list_quiet(&[below, id_expr(x)]).ok()?;
    let Expr::List(ref c) = coefficients else {
      return None;
    };
    let [c0, c1, c2] = c.as_slice() else {
      return None;
    };
    let rational = crate::functions::math_ast::expr_to_rational;
    (rational(c2)?.0 > 0).then_some(())?;
    rational(c1)?;
    rational(c0)?;
    let center = ev(div2(c1.clone(), times2(Expr::Integer(-2), c2.clone())))?;
    let square = ev(minus2(
      div2(c0.clone(), c2.clone()),
      pow2(center.clone(), Expr::Integer(2)),
    ))?;
    let width = ev(call1("Sqrt", square))?;
    (rational(&width)?.0 > 0).then_some(())?;
    Some((c2.clone(), center, width))
  };
  let ((k, p, a), (l, q, b)) = (parts(f)?, parts(g)?);
  let width = ev(plus2(a.clone(), b.clone()))?;
  let below = ev(call1(
    "Expand",
    plus2(
      pow2(minus2(y.clone(), plus2(p, q)), Expr::Integer(2)),
      pow2(width.clone(), Expr::Integer(2)),
    ),
  ))?;
  ev(call1(
    "Together",
    div2(
      times2(const_expr("Pi"), width),
      times(vec![k, l, a, b, below]),
    ),
  ))
}

/// `c UnitBox[m x + s] ⊛ h(x) UnitStep[x - a]` for a smooth `h`: while the
/// box slides over the step at `a` the integral of `h` runs from `a`, after
/// that over the whole box.
fn box_with_step(f: &Expr, g: &Expr, x: &str, y: &Expr) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    collect_multiplicative_factors, contains_var,
  };
  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  // `c head[m x + s]` as (c, m, s).
  let linear_call = |e: &Expr, head: &str| -> Option<(Vec<Expr>, Frac, Frac)> {
    let mut rest = collect_multiplicative_factors(e);
    let at = rest.iter().position(|factor| {
      matches!(factor, Expr::FunctionCall { name, args }
        if name == head && args.len() == 1)
    })?;
    let found = rest.remove(at);
    let Expr::FunctionCall { args, .. } = &found else {
      return None;
    };
    let coefficients =
      ev(call("CoefficientList", vec![args[0].clone(), id_expr(x)]))?;
    let Expr::List(coefficients) = &coefficients else {
      return None;
    };
    let [s, m] = &coefficients[..] else {
      return None;
    };
    let rational = crate::functions::math_ast::expr_to_rational;
    Some((rest, rational(m)?, rational(s)?))
  };
  let (outer, m, s) = linear_call(f, "UnitBox")?;
  if outer.iter().any(|c| contains_var(c, x)) {
    return None;
  }
  let (parts, step_m, step_s) = linear_call(g, "UnitStep")?;
  if step_m.0 <= 0 {
    return None;
  }
  const NON_SMOOTH: [&str; 8] = [
    "UnitBox",
    "UnitStep",
    "HeavisideTheta",
    "DiracDelta",
    "Piecewise",
    "UnitTriangle",
    "Abs",
    "Sign",
  ];
  let (constants, density): (Vec<Expr>, Vec<Expr>) =
    parts.into_iter().partition(|p| !contains_var(p, x));
  if density.iter().any(|p| {
    NON_SMOOTH.iter().any(|h| {
      crate::functions::math_ast::numeric_utils::expr_contains_head(p, h)
    })
  }) {
    return None;
  }
  let quotient = |n: Expr, d: Frac| ev(div2(n, frac_to_expr(d)));
  let half =
    |sign: i128| quotient(minus2(frac_to_expr((sign, 2)), frac_to_expr(s)), m);
  let (low, high) = if m.0 > 0 {
    (half(-1)?, half(1)?)
  } else {
    (half(1)?, half(-1)?)
  };
  let start = quotient(neg1(frac_to_expr(step_s)), step_m)?;
  let primitive =
    crate::quietly(|| ev(call("Integrate", vec![times(density), id_expr(x)])))?;
  if crate::functions::math_ast::numeric_utils::expr_contains_head(
    &primitive,
    "Integrate",
  ) {
    return None;
  }
  let at =
    |point: Expr| crate::syntax::substitute_variable(&primitive, x, &point);
  let entered = at(ev(minus2(y.clone(), low.clone()))?);
  let left = at(ev(minus2(y.clone(), high.clone()))?);
  let simplified = |e: Expr| ev(call1("Simplify", e));
  let inside = simplified(minus2(entered.clone(), at(start.clone())))?;
  let past = simplified(minus2(entered, left))?;
  let from = ev(plus2(low, start.clone()))?;
  let to = ev(plus2(high, start))?;
  // `2*y > 1`: the bound without its denominator.
  let (num, den) = crate::functions::math_ast::expr_to_rational(&to)?;
  let beyond = Expr::Comparison {
    operands: vec![
      ev(times2(Expr::Integer(den), y.clone()))?,
      Expr::Integer(num),
    ],
    operators: vec![crate::syntax::ComparisonOp::Greater],
  };
  let within = call(
    "Inequality",
    vec![from, id_expr("Less"), y.clone(), id_expr("LessEqual"), to],
  );
  let branches = Expr::List(
    vec![
      Expr::List(vec![past, beyond].into()),
      Expr::List(vec![inside, within].into()),
    ]
    .into(),
  );
  let mut factors = outer;
  factors.extend(constants);
  factors.push(call("Piecewise", vec![branches, Expr::Integer(0)]));
  ev(times(factors))
}

/// `a - b` in whichever of its two signs wolframscript prints where the sign
/// cannot matter — as under the even power this builds.
///
/// `(y - p)^2` and `(p - y)^2` are the same number, and wolframscript reports
/// the one whose base has the smaller `LeafCount`, because its result has been
/// through `Simplify`: `Simplify[(-s - t + y)^2]` answers `(s + t - y)^2`
/// (base 6 nodes against 8, each negated term costing a `Times[-1, …]`),
/// while `(-3 + y)^2` stays as written (base 3 nodes against the 5 of
/// `3 - y`).
///
/// Equal counts — `(-t + y)^2` against `(t - y)^2`, five nodes either way —
/// are broken in favor of the form that does not open with a minus sign,
/// which is the one wolframscript prints (`Simplify[(-t + y)^2]` answers
/// `(t - y)^2`).
fn simplest_signed_difference(a: &Expr, b: &Expr) -> Expr {
  let evaluate =
    |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e);
  let leaves = |e: &Expr| match crate::evaluator::evaluate_expr_to_expr(&call1(
    "LeafCount",
    e.clone(),
  )) {
    Ok(Expr::Integer(n)) => Some(n),
    _ => None,
  };
  let opens_with_minus = |e: &Expr| {
    crate::syntax::format_expr(e, crate::syntax::ExprForm::Input)
      .starts_with('-')
  };
  let forward = evaluate(minus2(a.clone(), b.clone()));
  let reversed = evaluate(minus2(b.clone(), a.clone()));
  match (leaves(&forward), leaves(&reversed)) {
    (Some(f), Some(r)) if r < f => reversed,
    (Some(f), Some(r))
      if r == f
        && opens_with_minus(&forward)
        && !opens_with_minus(&reversed) =>
    {
      reversed
    }
    _ => forward,
  }
}

/// Recognize `expr` (a function of `x_var`) as `K·E^(-a·(x_var-shift)²)` for
/// a literal positive rational `a`, returning `(a, shift, K)`.
///
/// Works by expanding `Log[expr]` into a polynomial in `x_var` (via
/// `PowerExpand` then `Expand`) and reading off its quadratic, linear and
/// constant coefficients: `Log[K·E^(-a(x-p)²)] = -a·x² + 2ap·x + (Log[K] -
/// a·p²)`. This is agnostic to how the Gaussian is algebraically packaged
/// (a bare `E^(-a x^2)`, a reciprocal product such as
/// `PDF[NormalDistribution[mu, sigma], x]`, shifted or not), unlike matching
/// the `Power[E, …]` shape directly.
fn gaussian_shape(expr: &Expr, x_var: &str) -> Option<(Frac, Expr, Expr)> {
  let log_expr = call1("PowerExpand$Inner", call1("Log", expr.clone()));
  let expanded =
    crate::evaluator::evaluate_expr_to_expr(&call1("Expand", log_expr)).ok()?;

  let mut coeff2_terms = Vec::new();
  let mut coeff1_terms = Vec::new();
  let mut coeff0_terms = Vec::new();
  for term in collect_additive_terms(&expanded) {
    let (power, coeff) = term_var_power_and_coeff(&term, x_var);
    match power {
      2 => coeff2_terms.push(coeff),
      1 => coeff1_terms.push(coeff),
      0 => coeff0_terms.push(coeff),
      _ => return None,
    }
  }
  if coeff2_terms.is_empty() {
    return None;
  }
  let coeff2 =
    crate::evaluator::evaluate_expr_to_expr(&plus(coeff2_terms)).ok()?;
  let a = negative_frac(&coeff2)?;

  let coeff1 = if coeff1_terms.is_empty() {
    Expr::Integer(0)
  } else {
    plus(coeff1_terms)
  };
  let coeff0 = if coeff0_terms.is_empty() {
    Expr::Integer(0)
  } else {
    plus(coeff0_terms)
  };

  // shift = coeff1 / (2a)
  let two_a = frac_to_expr(frac(2 * a.0, a.1));
  let shift =
    crate::evaluator::evaluate_expr_to_expr(&div2(coeff1, two_a)).ok()?;

  // K = E^(coeff0 + a·shift²) — the x-independent remainder of Log[expr],
  // with the shift's own quadratic contribution (-a·shift²) added back in.
  // `Expand` first: `coeff0` was read off an expanded polynomial, so its
  // share of `-a·shift²` arrives term by term (`-2 s^2 - 6 s t - 9 t^2/2`)
  // while `correction` is still the folded `(2 s + 3 t)^2/2`. Unexpanded the
  // two never meet and a compound shift leaves its whole square behind in
  // the exponent instead of canceling to the plain normalization constant.
  let correction =
    times2(frac_to_expr(a), pow2(shift.clone(), Expr::Integer(2)));
  let log_k = crate::evaluator::evaluate_expr_to_expr(&call1(
    "Expand",
    plus(vec![coeff0, correction]),
  ))
  .ok()?;
  let k =
    crate::evaluator::evaluate_expr_to_expr(&pow2(id_expr("E"), log_k)).ok()?;

  Some((a, shift, k))
}

/// Match E^(-a·x)·UnitStep[x] (factors in any order) and return a.
fn exp_step_rate(expr: &Expr, x_var: &str) -> Option<Frac> {
  let factors: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      args.iter().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left, right],
    _ => return None,
  };
  let mut rate: Option<Frac> = None;
  let mut has_step = false;
  for f in factors {
    if matches!(f, Expr::FunctionCall { name, args }
      if name == "UnitStep"
        && args.len() == 1
        && matches!(&args[0], Expr::Identifier(v) if v == x_var))
    {
      has_step = true;
    } else {
      rate = neg_coeff_of(&exp_exponent(f)?, x_var, 1);
    }
  }
  if has_step { rate } else { None }
}

/// If expr is E^exponent, return the exponent.
fn exp_exponent(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_e(&args[0]).then(|| args[1].clone())
    }
    Expr::FunctionCall { name, args } if name == "Exp" && args.len() == 1 => {
      Some(args[0].clone())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_e(left).then(|| (**right).clone()),
    _ => None,
  }
}

fn is_e(expr: &Expr) -> bool {
  matches!(expr, Expr::Identifier(n) | Expr::Constant(n) if n == "E")
}

/// Match exponent == -c·x^deg with positive rational c.
fn neg_coeff_of(exponent: &Expr, x_var: &str, deg: i128) -> Option<Frac> {
  let x_pow_matches = |e: &Expr| -> bool {
    if deg == 1 {
      matches!(e, Expr::Identifier(v) if v == x_var)
    } else {
      match e {
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          matches!(&args[0], Expr::Identifier(v) if v == x_var)
            && matches!(&args[1], Expr::Integer(d) if *d == deg)
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => {
          matches!(left.as_ref(), Expr::Identifier(v) if v == x_var)
            && matches!(right.as_ref(), Expr::Integer(d) if *d == deg)
        }
        _ => false,
      }
    }
  };
  match exponent {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      if x_pow_matches(operand) {
        return Some((1, 1));
      }
      // -(c·x^deg) with positive c
      if let Expr::FunctionCall { name, args } = operand.as_ref()
        && name == "Times"
        && args.len() == 2
        && x_pow_matches(&args[1])
      {
        return positive_frac(&args[0]);
      }
      None
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      if !x_pow_matches(&args[1]) {
        return None;
      }
      negative_frac(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if !x_pow_matches(right) {
        return None;
      }
      negative_frac(left)
    }
    _ => None,
  }
}

fn positive_frac(e: &Expr) -> Option<Frac> {
  match e {
    Expr::Integer(n) if *n > 0 => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1])
        && *n > 0
        && *d > 0
      {
        Some(frac(*n, *d))
      } else {
        None
      }
    }
    _ => None,
  }
}

fn negative_frac(e: &Expr) -> Option<Frac> {
  match e {
    Expr::Integer(n) if *n < 0 => Some((-n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1])
        && *n < 0
        && *d > 0
      {
        Some(frac(-n, *d))
      } else {
        None
      }
    }
    _ => None,
  }
}
