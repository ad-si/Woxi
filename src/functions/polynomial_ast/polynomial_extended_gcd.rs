use super::*;

/// The one variable two polynomials are written in (any symbol for two
/// numbers), or `None` when they hold several.
pub fn common_variable(p: &Expr, q: &Expr) -> Option<Expr> {
  let vars = crate::functions::math_ast::variables_ast(&[Expr::List(
    vec![p.clone(), q.clone()].into(),
  )]);
  match vars {
    Ok(Expr::List(ref vars)) => match vars.as_slice() {
      // `Variables` leaves strings out.
      _ if [p, q].iter().any(|e| matches!(e, Expr::String(_))) => None,
      [] => Some(id_expr("variable$0")),
      [Expr::FunctionCall { name, args }] if name == "Power" => {
        args.first().cloned()
      }
      [var] => Some(var.clone()),
      _ => None,
    },
    _ => None,
  }
}

/// PolynomialExtendedGCD[p, q, x] - extended GCD of two polynomials.
///
/// Returns `{g, {s, t}}` where `g` is the (monic) GCD of `p` and `q` in the
/// variable `x`, and `s`, `t` are polynomials satisfying
/// `s*p + t*q == g`.
pub fn polynomial_extended_gcd_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // Without a variable, the polynomials' own.
  if let [p, q, options @ ..] = args
    && options.iter().all(|o| matches!(o, Expr::Rule { .. }))
  {
    let Some(var) = common_variable(p, q) else {
      return Ok(unevaluated("PolynomialExtendedGCD", args));
    };
    let mut with_variable = vec![p.clone(), q.clone(), var];
    with_variable.extend(options.iter().cloned());
    let result = crate::evaluator::evaluate_function_call_ast(
      "PolynomialExtendedGCD",
      &with_variable,
    )?;
    return Ok(match &result {
      Expr::FunctionCall { name, .. } if name == "PolynomialExtendedGCD" => {
        unevaluated("PolynomialExtendedGCD", args)
      }
      _ => result,
    });
  }
  // `Method` names one of the algorithms (all give the same result);
  // anything else is `method`.
  let mut rest: Vec<Expr> = Vec::with_capacity(args.len());
  for (i, a) in args.iter().enumerate() {
    let options: Vec<&Expr> = match a {
      Expr::List(items)
        if i >= 3
          && !items.is_empty()
          && items.iter().all(|r| matches!(r, Expr::Rule { .. })) =>
      {
        items.iter().collect()
      }
      _ => vec![a],
    };
    for option in options {
      if i >= 3
        && let Expr::Rule {
          pattern,
          replacement,
        } = option
        && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Method")
      {
        let valid = matches!(replacement.as_ref(),
          Expr::Identifier(m) if matches!(m.as_str(), "Automatic" | "GroebnerBasis" | "Subresultants"))
          || matches!(replacement.as_ref(), Expr::String(m) if m == "Euclidean");
        if !valid {
          use crate::syntax::MessagePiece;
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            MessagePiece::Text(
              "PolynomialExtendedGCD::method: The value of the option ".into(),
            ),
            MessagePiece::Expr(option),
            MessagePiece::Text(
              " should be Automatic, GroebnerBasis, Subresultants or \
               \"Euclidean\"."
                .into(),
            ),
          ]));
          return Ok(unevaluated("PolynomialExtendedGCD", args));
        }
        continue;
      }
      rest.push(option.clone());
    }
  }
  // An optional `Modulus -> n` (other options are `optx`).
  let (pos, modulus) = match super::polynomial_division::split_modulus(
    "PolynomialExtendedGCD",
    &rest,
  ) {
    Ok(split) => split,
    Err(unevaluated) => return Ok(unevaluated),
  };

  let refuse = |tag: &str, e: &Expr, what: &str| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("PolynomialExtendedGCD::{tag}: "),
      e,
      what,
    ));
    Ok(unevaluated("PolynomialExtendedGCD", args))
  };
  let var = match &pos[2] {
    Expr::Identifier(name) => name.clone(),
    v => return refuse("ivar", v, " is not a valid variable."),
  };

  let p = crate::evaluator::evaluate_expr_to_expr(&pos[0])?;
  let q = crate::evaluator::evaluate_expr_to_expr(&pos[1])?;
  for e in [&p, &q] {
    if !super::polynomial_division::is_polynomial_in(e, &var)? {
      return refuse("poly", e, " is not a polynomial.");
    }
  }

  // Modular extended GCD over GF(m).
  if let Some(m) = modulus {
    let (Ok(pc), Ok(qc)) = (
      poly_to_coeffs_mod(&p, &var, m),
      poly_to_coeffs_mod(&q, &var, m),
    ) else {
      return Ok(
        parametric_extended_gcd_mod(&p, &q, &pos[2], m)?
          .unwrap_or_else(|| unevaluated("PolynomialExtendedGCD", args)),
      );
    };
    let (g, s, t) = poly_extended_gcd_mod(&pc, &qc, m);
    return Ok(Expr::List(
      vec![
        coeffs_to_poly(&g, &var, m),
        Expr::List(
          vec![coeffs_to_poly(&s, &var, m), coeffs_to_poly(&t, &var, m)].into(),
        ),
      ]
      .into(),
    ));
  }

  // Both arguments constant in `var`: over a field they are units, so the GCD
  // is 1 with `s = 1/p`, `t = 0` (matching wolframscript's choice).
  let p_deg = max_power_int(&expand_and_combine(&p), &var).unwrap_or(0);
  let q_deg = max_power_int(&expand_and_combine(&q), &var).unwrap_or(0);
  if p_deg == 0 && q_deg == 0 {
    let p_zero = expr_to_string(&p) == "0";
    let q_zero = expr_to_string(&q) == "0";
    if p_zero && q_zero {
      return Ok(Expr::List(
        vec![
          Expr::Integer(0),
          Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()),
        ]
        .into(),
      ));
    }
    // Prefer the first non-zero argument as the inverted coefficient.
    let (s, t) = if p_zero {
      (
        Expr::Integer(0),
        poly_divide_by_const(&Expr::Integer(1), &q, &var)?,
      )
    } else {
      (
        poly_divide_by_const(&Expr::Integer(1), &p, &var)?,
        Expr::Integer(0),
      )
    };
    return Ok(Expr::List(
      vec![Expr::Integer(1), Expr::List(vec![s, t].into())].into(),
    ));
  }

  // A number other than zero is a unit; the other polynomial does not count.
  let nonzero_number = |e: &Expr| {
    crate::functions::math_ast::try_eval_to_f64(e).is_some_and(|v| v != 0.0)
  };
  if nonzero_number(&p) || nonzero_number(&q) {
    let first = nonzero_number(&p);
    let inverse = poly_divide_by_const(
      &Expr::Integer(1),
      if first { &p } else { &q },
      &var,
    )?;
    let cofactors = if first {
      vec![inverse, Expr::Integer(0)]
    } else {
      vec![Expr::Integer(0), inverse]
    };
    return Ok(Expr::List(
      vec![Expr::Integer(1), Expr::List(cofactors.into())].into(),
    ));
  }

  // Extended Euclidean algorithm over the field of rational coefficients.
  // Invariant: old_s*p + old_t*q == old_r  and  s*p + t*q == r.
  let mut old_r = expand_and_combine(&p);
  let mut r = expand_and_combine(&q);
  let mut old_s = Expr::Integer(1);
  let mut s = Expr::Integer(0);
  let mut old_t = Expr::Integer(0);
  let mut t = Expr::Integer(1);

  // Guard against runaway loops; well-formed inputs terminate quickly.
  for _ in 0..1000 {
    if expr_to_string(&crate::evaluator::evaluate_expr_to_expr(&r)?) == "0" {
      break;
    }

    let (quot, _rem) = poly_divide_symbolic(&old_r, &r, &var)?;
    let quot = crate::evaluator::evaluate_expr_to_expr(&quot)?;

    // new_r = old_r - quot*r  (use exact polynomial remainder to avoid
    // accumulated rounding when the division is not exact)
    let new_r = poly_sub_mul(&old_r, &quot, &r, &var)?;
    let new_s = poly_sub_mul(&old_s, &quot, &s, &var)?;
    let new_t = poly_sub_mul(&old_t, &quot, &t, &var)?;
    // A remainder whose degree did not drop means its leading coefficient
    // is a symbolic zero that was not recognized; carrying on would only
    // grow the expressions for the remaining iterations.
    let degree = |e: &Expr| max_power_int(&expand_and_combine(e), &var);
    if !is_zero_poly(&new_r)? && degree(&new_r) >= degree(&r) {
      return Ok(unevaluated("PolynomialExtendedGCD", args));
    }

    old_r = r;
    r = new_r;
    old_s = s;
    s = new_s;
    old_t = t;
    t = new_t;
  }

  // old_r is now the GCD (up to a constant factor). Normalize so it is monic
  // in `var`: divide g, s, t by the leading coefficient of g.
  let g = crate::evaluator::evaluate_expr_to_expr(&old_r)?;
  let g_deg = max_power_int(&expand_and_combine(&g), &var).unwrap_or(0);
  let lead = coefficient_ast(&[
    g.clone(),
    Expr::Identifier(var.clone()),
    Expr::Integer(g_deg),
  ])?;
  let lead = crate::evaluator::evaluate_expr_to_expr(&lead)?;

  let g_norm = poly_divide_by_const(&g, &lead, &var)?;
  let s_norm = poly_divide_by_const(&old_s, &lead, &var)?;
  let t_norm = poly_divide_by_const(&old_t, &lead, &var)?;

  if let Some((g, s, t)) =
    over_resultant(&p, &q, &g_norm, &s_norm, &t_norm, &var)
  {
    return Ok(Expr::List(vec![g, Expr::List(vec![s, t].into())].into()));
  }

  // wolframscript collapses common rational denominators into a single factor,
  // e.g. `1/2 - x/2` is displayed as `(1 - x)/2`. `Together` reproduces this.
  let g_norm = together(&g_norm)?;
  let s_norm = together(&s_norm)?;
  let t_norm = together(&t_norm)?;

  Ok(Expr::List(
    vec![g_norm, Expr::List(vec![s_norm, t_norm].into())].into(),
  ))
}

/// The greatest common divisor and the cofactors of polynomials with rational
/// coefficients the way the subresultant algorithm leaves them: the divisor
/// primitive, and integer polynomials over the resultant of what is left of
/// `p` and `q`, `(2 + 2 x)/20`, not reduced any further.
fn over_resultant(
  p: &Expr,
  q: &Expr,
  g: &Expr,
  s: &Expr,
  t: &Expr,
  var: &str,
) -> Option<(Expr, Expr, Expr)> {
  use crate::functions::math_ast::{expr_to_rational, make_rational};
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let coefficients = |e: &Expr| -> Option<Vec<(i128, i128)>> {
    let list = coefficient_list_quiet(&[e.clone(), id_expr(var)]).ok()?;
    let Expr::List(ref items) = list else {
      return None;
    };
    items.iter().map(expr_to_rational).collect()
  };
  for e in [p, q, g, s, t] {
    coefficients(e)?;
  }
  // The content and the primitive part.
  let split = |e: &Expr| -> Option<(Expr, Expr)> {
    let list = eval(call1("FactorTermsList", e.clone()))?;
    match list {
      Expr::List(ref parts) => match parts.as_slice() {
        [content, primitive] => Some((content.clone(), primitive.clone())),
        _ => None,
      },
      _ => None,
    }
  };
  let ((of_p, p), (of_q, q), (_, g)) = (split(p)?, split(q)?, split(g)?);
  let rest = |e: &Expr| {
    eval(call(
      "PolynomialQuotient",
      vec![e.clone(), g.clone(), id_expr(var)],
    ))
  };
  let (p, q) = (rest(&p)?, rest(&q)?);
  let degree = |c: &[(i128, i128)]| c.len() as i128 - 1;
  let (dp, dq) = (degree(&coefficients(&p)?), degree(&coefficients(&q)?));
  if dp < 1 || dq < 1 {
    return None;
  }
  let lead = coefficients(&g)?.last()?.0;
  let resultant =
    eval(call("Resultant", vec![p.clone(), q.clone(), id_expr(var)]))?;
  let (resultant, 1) = expr_to_rational(&resultant)? else {
    return None;
  };
  let below = lead
    .checked_pow(u32::try_from(dp + dq - 1).ok()?)?
    .checked_mul(resultant)?
    .checked_abs()?;
  if below == 0 {
    return None;
  }
  let cofactor = |s: &Expr, content: &Expr| -> Option<Expr> {
    let whole = eval(call1(
      "Expand",
      times(vec![
        Expr::Integer(below),
        Expr::Integer(lead),
        content.clone(),
        s.clone(),
      ]),
    ))?;
    if coefficients(&whole)?.iter().any(|(_, d)| *d != 1) {
      return None;
    }
    let (n, d) = expr_to_rational(content)?;
    let (n, d) = if n < 0 { (-n, -d) } else { (n, d) };
    eval(times2(make_rational(d, n.checked_mul(below)?), whole))
  };
  Some((g.clone(), cofactor(s, &of_p)?, cofactor(t, &of_q)?))
}

/// The extended divisor modulo the prime `m` of polynomials with other symbols
/// in their coefficients: that over the rational functions with the numbers
/// of numerators and denominators taken modulo `m`, and the lowest term of a
/// denominator with the coefficient 1.
fn parametric_extended_gcd_mod(
  p: &Expr,
  q: &Expr,
  var: &Expr,
  m: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let reduced = |e: Expr| {
    eval(call(
      "PolynomialMod",
      vec![call1("Expand", e), Expr::Integer(m)],
    ))
  };
  let whole = polynomial_extended_gcd_ast(&[
    reduced(p.clone())?,
    reduced(q.clone())?,
    var.clone(),
  ])?;
  let Expr::List(ref parts) = whole else {
    return Ok(None);
  };
  let [divisor, Expr::List(cofactors)] = parts.as_slice() else {
    return Ok(None);
  };
  let modulo = |e: &Expr| -> Result<Option<Expr>, InterpreterError> {
    let fraction = eval(call1("Together", e.clone()))?;
    let below = reduced(call1("Denominator", fraction.clone()))?;
    let above = call1("Numerator", fraction);
    if is_zero_poly(&below)? {
      return Ok(None);
    }
    let rules = eval(call1("CoefficientRules", below.clone()))?;
    let lowest = match &rules {
      Expr::List(rules) => match rules.last() {
        Some(Expr::Rule { replacement, .. }) => replacement.as_ref().clone(),
        _ => return Ok(None),
      },
      _ => return Ok(None),
    };
    let inverse = eval(call(
      "PowerMod",
      vec![lowest, Expr::Integer(-1), Expr::Integer(m)],
    ))?;
    if !matches!(inverse, Expr::Integer(_)) {
      return Ok(None);
    }
    let scaled = |e: Expr| reduced(build_mul(&inverse, &eval(e)?));
    eval(div2(scaled(above)?, scaled(below)?)).map(Some)
  };
  let (Some(divisor), [s, t]) = (modulo(divisor)?, cofactors.as_slice()) else {
    return Ok(None);
  };
  let (Some(s), Some(t)) = (modulo(s)?, modulo(t)?) else {
    return Ok(None);
  };
  Ok(Some(Expr::List(
    vec![divisor, Expr::List(vec![s, t].into())].into(),
  )))
}

/// Apply `Together` to collapse common rational denominators.
fn together(expr: &Expr) -> Result<Expr, InterpreterError> {
  crate::functions::polynomial_ast::together_ast(std::slice::from_ref(expr))
}

fn is_zero_poly(e: &Expr) -> Result<bool, InterpreterError> {
  Ok(expr_to_string(&crate::evaluator::evaluate_expr_to_expr(e)?) == "0")
}

/// Compute `a - quot*b` as a polynomial in `var` whose coefficients are each
/// brought over a common denominator and canceled. With symbolic
/// coefficients (`PolynomialExtendedGCD[a x^3 + 1, x^2 + 1, x]`) the plain
/// expanded form keeps uncanceled rational functions such as
/// `1 - a^2/a^2`, so a zero remainder was never recognized and the loop ran
/// on with ever larger expressions.
fn poly_sub_mul(
  a: &Expr,
  quot: &Expr,
  b: &Expr,
  var: &str,
) -> Result<Expr, InterpreterError> {
  let prod = build_mul(quot, b);
  let expr = build_sub(a, &prod);
  let result = crate::evaluator::evaluate_expr_to_expr(&expr)?;
  let expanded =
    crate::evaluator::evaluate_expr_to_expr(&expand_and_combine(&result))?;
  let Some(degree) = max_power_int(&expanded, var) else {
    return Ok(expanded);
  };
  let mut terms = Vec::new();
  for k in 0..=degree {
    let coeff = coefficient_ast(&[
      expanded.clone(),
      Expr::Identifier(var.to_string()),
      Expr::Integer(k),
    ])?;
    let coeff = crate::functions::polynomial_ast::cancel_ast(&[together(
      &crate::evaluator::evaluate_expr_to_expr(&coeff)?,
    )?])?;
    if expr_to_string(&coeff) == "0" {
      continue;
    }
    terms.push(build_mul(
      &coeff,
      &pow(Expr::Identifier(var.to_string()), Expr::Integer(k)),
    ));
  }
  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(terms))
}

/// Divide a polynomial by a (nonzero) constant and expand the result.
fn poly_divide_by_const(
  poly: &Expr,
  c: &Expr,
  _var: &str,
) -> Result<Expr, InterpreterError> {
  if expr_to_string(c) == "1" {
    return crate::evaluator::evaluate_expr_to_expr(&expand_and_combine(poly));
  }
  let inv = pow(c.clone(), Expr::Integer(-1));
  let prod = build_mul(&inv, poly);
  let result = crate::evaluator::evaluate_expr_to_expr(&prod)?;
  crate::evaluator::evaluate_expr_to_expr(&expand_and_combine(&result))
}
