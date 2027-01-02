use super::*;
use crate::functions::calculus_ast::simplify;
use crate::functions::math_ast::times_ast;
use crate::functions::polynomial_ast::expand::is_sum;

/// Whether a factor of `term` is a negative integer power of a sum in `var`.
fn has_sum_denominator(term: &Expr, var: &str) -> bool {
  collect_multiplicative_factors(term).iter().any(|factor| {
    power_parts(factor).is_some_and(|(base, exponent)| {
      matches!(exponent, Expr::Integer(n) if *n < 0)
        && is_sum(base)
        && contains_var(base, var)
    })
  })
}

/// The common denominator of the rational exponents of `var` in `e`; `None`
/// when one is too large.
fn common_root_of(e: &Expr, var: &str) -> Option<i128> {
  if let Some((Expr::Identifier(ref base), ref exponent)) =
    crate::functions::symbolic_sums::as_power(e)
    && base == var
  {
    let (_, q) =
      crate::functions::math_ast::expr_to_rational(exponent).unwrap_or((1, 1));
    return (q <= 1000).then_some(q);
  }
  let mut root = 1i128;
  let too_large =
    crate::syntax::any_child(e, |c| match common_root_of(c, var) {
      Some(q) => {
        root = root / gcd_i128(root, q) * q;
        root > 1000
      }
      None => true,
    });
  (!too_large).then_some(root)
}

/// `e` with `var` as the power `root` of `new`.
fn in_powers_of_root(e: &Expr, var: &str, root: i128, new: &Expr) -> Expr {
  if matches!(e, Expr::Identifier(name) if name == var) {
    return pow2(new.clone(), Expr::Integer(root));
  }
  if let Some((Expr::Identifier(ref base), ref exponent)) =
    crate::functions::symbolic_sums::as_power(e)
    && base == var
    && let Some((p, q)) = crate::functions::math_ast::expr_to_rational(exponent)
  {
    return pow2(new.clone(), Expr::Integer(p * (root / q)));
  }
  crate::syntax::map_children(e, &|c| in_powers_of_root(c, var, root, new))
}

/// The inverse of `in_powers_of_root`.
fn out_of_powers_of_root(e: &Expr, name: &str, root: i128, var: &Expr) -> Expr {
  let back = |k: i128| {
    let (p, q) = (k / gcd_i128(k, root), root / gcd_i128(k, root));
    pow2(var.clone(), crate::functions::math_ast::make_rational(p, q))
  };
  if matches!(e, Expr::Identifier(n) if n == name) {
    return back(1);
  }
  if let Some((Expr::Identifier(ref base), Expr::Integer(k))) =
    crate::functions::symbolic_sums::as_power(e)
    && base == name
  {
    return back(k);
  }
  crate::syntax::map_children(e, &|c| out_of_powers_of_root(c, name, root, var))
}

// ─── Collect ────────────────────────────────────────────────────────

/// Collect[expr, x] - Collects terms by powers of x
pub fn collect_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Collect expects 2 or 3 arguments".into(),
    ));
  }

  // A list is collected element by element (wolframscript:
  // `Collect[{1 + 2 t, 3 t^2}, t]` is `{1 + 2 t, 3 t^2}`).
  if let Expr::List(items) = &args[0] {
    let collected = items
      .iter()
      .map(|item| {
        let mut call = args.to_vec();
        call[0] = item.clone();
        collect_ast(&call)
      })
      .collect::<Result<Vec<_>, _>>()?;
    return Ok(Expr::List(collected.into()));
  }

  // Nothing is collected in a number that is not real.
  if args.len() == 2
    && crate::functions::predicate_ast::is_complex_number(&args[1])
  {
    return Ok(args[0].clone());
  }

  // Extract optional head function (3rd argument)
  let head = if args.len() == 3 {
    Some(&args[2])
  } else {
    None
  };

  // Handle list of variables: Collect[expr, {x, y, ...}]
  // Collects by first variable, then recursively collects each coefficient by remaining.
  if let Expr::List(vars) = &args[1] {
    if vars.is_empty() {
      return Ok(args[0].clone());
    }
    if vars.len() == 1 {
      let mut call = vec![args[0].clone(), vars[0].clone()];
      if let Some(h) = head {
        call.push(h.clone());
      }
      return collect_ast(&call);
    }
    // Compound targets (`q[x]`, `E^z`, `1/u`) are replaced by placeholder
    // symbols, collected over, and restored.
    if vars.iter().any(|v| {
      !matches!(v, Expr::Identifier(_))
        && (power_parts(v).is_some()
          || matches!(v, Expr::FunctionCall { .. } | Expr::CurriedCall { .. }))
    }) {
      let mut substituted = args[0].clone();
      let mut placeholders = Vec::new();
      let mut targets = Vec::new();
      for (i, v) in vars.iter().enumerate() {
        if matches!(v, Expr::Identifier(_)) {
          placeholders.push(v.clone());
          continue;
        }
        let placeholder = id_expr(&format!("__collect_target_{i}__"));
        substituted = match power_parts(v) {
          Some((base, exponent)) => {
            substitute_power_target(&substituted, base, exponent, &placeholder)
          }
          None => substitute_expr_local(&substituted, v, &placeholder),
        };
        placeholders.push(placeholder.clone());
        targets.push((placeholder, v.clone()));
      }
      let mut call = vec![substituted, Expr::List(placeholders.into())];
      if let Some(h) = head {
        call.push(h.clone());
      }
      let mut result = collect_ast(&call)?;
      if matches!(&result, Expr::FunctionCall { name, .. } if name == "Collect")
      {
        return Ok(unevaluated("Collect", args));
      }
      for (placeholder, target) in &targets {
        result = substitute_expr_local(&result, placeholder, target);
      }
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    // Roots of a variable are powers of the lowest one of them.
    if let Some((at, name, root)) =
      vars.iter().enumerate().find_map(|(i, v)| match v {
        Expr::Identifier(name) => common_root_of(&args[0], name)
          .filter(|root| *root > 1)
          .map(|root| (i, name, root)),
        _ => None,
      })
    {
      let placeholder = id_expr(&format!("__collect_root_{at}__"));
      let mut names = vars.to_vec();
      names[at] = placeholder.clone();
      let mut inner = args.to_vec();
      inner[0] = in_powers_of_root(&args[0], name, root, &placeholder);
      inner[1] = Expr::List(names.into());
      let collected = collect_ast(&inner)?;
      return crate::evaluator::evaluate_expr_to_expr(&out_of_powers_of_root(
        &collected,
        &format!("__collect_root_{at}__"),
        root,
        &vars[at],
      ));
    }
    // Collect by first variable, then recursively by remaining
    // For multi-variable collect with head, apply head at the innermost level
    let first_call = vec![args[0].clone(), vars[0].clone()];
    let first_collected = collect_ast(&first_call)?;
    let remaining = Expr::List(vars[1..].to_vec().into());
    // Pass head to the inner collect via collect_in_coefficients
    if let Some(h) = head {
      return collect_in_coefficients_with_head(
        &first_collected,
        &vars[0],
        &remaining,
        h,
      );
    }
    return collect_in_coefficients(&first_collected, &vars[0], &remaining);
  }
  // A power target `b^e` (`E^(I k x)`, `1/u`) collects every power of
  // `b` whose exponent is an integer multiple of `e`, as powers of the
  // target (wolframscript: `Collect[a E^z + c E^-z + d E^-z, E^z]` is
  // `(c + d)/E^z + a E^z`).
  if let Some((ref base, ref exponent)) =
    crate::functions::symbolic_sums::as_power(&args[1])
    && !matches!(base, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
  {
    let placeholder_id = id_expr("__collect_power_target__");
    let substituted =
      substitute_power_target(&args[0], base, exponent, &placeholder_id);
    let mut sub_call = vec![substituted, placeholder_id.clone()];
    if let Some(h) = head {
      sub_call.push(h.clone());
    }
    let result = collect_ast(&sub_call)?;
    if matches!(&result, Expr::FunctionCall { name, .. } if name == "Collect") {
      return Ok(unevaluated("Collect", args));
    }
    let restored = substitute_expr_local(&result, &placeholder_id, &args[1]);
    return crate::evaluator::evaluate_expr_to_expr(&restored);
  }
  let var = match &args[1] {
    Expr::Identifier(name) => name.as_str(),
    Expr::FunctionCall { .. } | Expr::CurriedCall { .. } => {
      // Compound target like q[x], q[0, x] or f'[x]: replace it with a fresh
      // identifier, collect over the identifier, then substitute back.
      let placeholder = "__collect_target__";
      let placeholder_id = id_expr(placeholder);
      let substituted =
        substitute_expr_local(&args[0], &args[1], &placeholder_id);
      let mut sub_call = vec![substituted, placeholder_id.clone()];
      if let Some(h) = head {
        sub_call.push(h.clone());
      }
      let result = collect_ast(&sub_call)?;
      if matches!(&result, Expr::FunctionCall { name, .. } if name == "Collect")
      {
        return Ok(unevaluated("Collect", args));
      }
      // Restored, the target sorts among the factors as itself, not as
      // the placeholder did.
      let restored = substitute_expr_local(&result, &placeholder_id, &args[1]);
      return crate::evaluator::evaluate_expr_to_expr(&restored);
    }
    _ => {
      // Collecting with respect to a bare number is a no-op: wolframscript
      // returns the expression unchanged (Collect[x^2, 5] = x^2) rather than
      // staying unevaluated.
      if matches!(
        &args[1],
        Expr::Integer(_)
          | Expr::Real(_)
          | Expr::BigInteger(_)
          | Expr::BigFloat(_, _)
      ) {
        return Ok(args[0].clone());
      }
      return Ok(unevaluated("Collect", args));
    }
  };

  // Roots of the variable are powers of the lowest one of them.
  if let Some(root) = common_root_of(&args[0], var)
    && root > 1
  {
    let placeholder = id_expr("__collect_root__");
    let mut sub_call = args.to_vec();
    sub_call[0] = in_powers_of_root(&args[0], var, root, &placeholder);
    sub_call[1] = placeholder.clone();
    let collected = collect_ast(&sub_call)?;
    return crate::evaluator::evaluate_expr_to_expr(&out_of_powers_of_root(
      &collected,
      "__collect_root__",
      root,
      &args[1],
    ));
  }

  // If the input is `Times[outer1, outer2, …, Plus[…]]` with all the
  // `outer_i` independent of `var`, factor those outer multipliers out
  // and collect the Plus inside, keeping each var-power's coefficient
  // as a single sub-Plus. This reproduces wolframscript's
  // `Collect[2*Sin[x*z]*(x + 2*y^2 + Sin[y]*x), y]` shape, where the
  // outer `2*Sin[x*z]` stays factored over `(x + x*Sin[y])` instead of
  // distributing through the Plus.
  if head.is_none()
    && let Some((outer_factors, inner)) =
      extract_var_free_outer_factors(&args[0], var)
    && let Some(inner_plus_terms) = as_plus_terms(&inner)
    && inner_plus_terms.len() >= 2
  {
    // Group inner-Plus terms by var-power, summing coefficients but
    // keeping each bucket's sum as a Plus when it has more than one
    // contribution.
    let mut buckets: Vec<(i128, Vec<Expr>)> = Vec::new();
    for t in &inner_plus_terms {
      let (p, c) = term_var_power_and_coeff(t, var);
      if is_non_power(p) {
        buckets.push((NON_POWER, vec![t.clone()]));
        continue;
      }
      if let Some(entry) = buckets.iter_mut().find(|(bp, _)| *bp == p) {
        entry.1.push(c);
      } else {
        buckets.push((p, vec![c]));
      }
    }
    let mut result_terms: Vec<Expr> = Vec::new();
    for (power, coeffs) in buckets {
      let coeff = if coeffs.len() == 1 {
        coeffs.into_iter().next().unwrap()
      } else {
        plus(coeffs)
      };
      // Build the var^power part.
      let var_part = if power == 0 || is_non_power(power) {
        None
      } else if power == 1 {
        Some(id_expr(var))
      } else {
        Some(pow2(id_expr(var), Expr::Integer(power)))
      };
      // Assemble outer * coeff * var_part as a Times list, then sort
      // canonically via times_ast. Use `Plus[…]` for the coefficient
      // (when it has >1 term) so it stays grouped under the Times.
      let mut factors: Vec<Expr> = outer_factors.clone();
      // Skip a `1` coefficient in the product.
      if !matches!(&coeff, Expr::Integer(1)) {
        factors.push(coeff);
      }
      if let Some(v) = var_part {
        factors.push(v);
      }
      let term = if factors.is_empty() {
        Expr::Integer(1)
      } else if factors.len() == 1 {
        factors.into_iter().next().unwrap()
      } else {
        times_ast(&factors).unwrap_or_else(|_| times(factors))
      };
      result_terms.push(term);
    }
    // The collected terms stand in canonical order:
    // `2*Sqrt[x]*Sin[z] + 2*x*(1 + y)*Sin[z]`.
    return crate::functions::math_ast::plus_ast(&result_terms);
  }
  // Expand and collect terms by power of var
  let expanded = expand_and_combine(&args[0]);
  let terms = collect_additive_terms(&expanded);

  // A sum over a denominator that depends on `var` is no polynomial to
  // collect: `1/(1 + x) + x + a x` is only expanded.
  if head.is_none()
    && terms.len() > 1
    && terms.iter().any(|t| has_sum_denominator(t, var))
  {
    return crate::evaluator::evaluate_expr_to_expr(&expanded);
  }

  // Group terms by power of var
  let mut power_groups: Vec<(i128, Vec<Expr>)> = Vec::new();

  for term in &terms {
    let (power, coeff) = term_var_power_and_coeff(term, var);
    if is_non_power(power) {
      // The whole term is kept: its coefficient alone drops the power of
      // `var` beside the non-polynomial factor (`x^2/(2 + x)` lost its
      // `x^2`). Expansion leaves it in internal form (`(1 + x)^-1`):
      // evaluated, it reads as itself (`1/(1 + x)`).
      let term = crate::evaluator::evaluate_expr_to_expr(term)
        .unwrap_or_else(|_| term.clone());
      power_groups.push((NON_POWER, vec![term]));
      continue;
    }
    if let Some(entry) = power_groups.iter_mut().find(|(p, _)| *p == power) {
      entry.1.push(coeff);
    } else {
      power_groups.push((power, vec![coeff]));
    }
  }

  // Sort by power ascending
  power_groups.sort_by_key(|(p, _)| *p);

  // Build result: sum of (combined_coeff * var^power), tracking each term's
  // var-power so the constant (power 0) can be placed canonically afterwards.
  let mut result_terms: Vec<(i128, Expr)> = Vec::new();
  for (power, coeffs) in power_groups {
    // Sum the coefficients
    let combined_coeff = if coeffs.len() == 1 {
      simplify(coeffs[0].clone())
    } else {
      let sum = coeffs
        .into_iter()
        .reduce(|a, b| add_exprs(&a, &b))
        .unwrap_or(Expr::Integer(0));
      simplify(sum)
    };

    if matches!(&combined_coeff, Expr::Integer(0)) {
      continue;
    }

    // Apply head function to coefficient if provided
    let combined_coeff = if let Some(h) = head {
      let wrapped = Expr::FunctionCall {
        name: if let Expr::Identifier(n) = h {
          n.clone()
        } else {
          expr_to_string(h)
        },
        args: vec![combined_coeff].into(),
      };
      crate::evaluator::evaluate_expr_to_expr(&wrapped).unwrap_or(wrapped)
    } else {
      combined_coeff
    };

    let var_part = if power == 0 || is_non_power(power) {
      None
    } else if power == 1 {
      Some(id_expr(var))
    } else {
      Some(pow2(id_expr(var), Expr::Integer(power)))
    };

    let term = match (combined_coeff.clone(), var_part) {
      (c, None) => c,
      (Expr::Integer(1), Some(v)) => v,
      (c, Some(v)) if matches!(&c, Expr::Integer(-1)) => negate_term(&v),
      (c, Some(v)) => {
        // If the coefficient is a sum, keep it grouped.
        // Wolfram ordering: if the coefficient contains a variable
        // that sorts after the collect variable, put var first.
        if is_sum(&c) {
          let mut coeff_vars = std::collections::HashSet::new();
          collect_variables(&c, &mut coeff_vars);
          if coeff_vars.iter().any(|cv| cv.as_str() > var) {
            multiply_exprs(&v, &c)
          } else {
            multiply_exprs(&c, &v)
          }
        } else {
          // Flatten coefficient and variable into a single product,
          // then use times_ast for Wolfram canonical ordering.
          let mut factors = Vec::new();
          flatten_product_factors_collect(&c, &mut factors);
          flatten_product_factors_collect(&v, &mut factors);
          times_ast(&factors).unwrap_or_else(|_| multiply_exprs(&c, &v))
        }
      }
    };
    result_terms.push((power, term));
  }

  if result_terms.is_empty() {
    Ok(Expr::Integer(0))
  } else {
    // Order the collected terms with Wolfram's canonical Plus ordering.
    // Routing through plus_ast — which keeps a Times-grouped coefficient like
    // `(a + c)*x^2` atomic while flattening a bare-Plus constant term into its
    // individual monomials — reproduces wolframscript's order for every case,
    // including where the constant leads (`y + x*(y + z)`, `e + (c + d)*x`)
    // and where it trails (`x + x^3 + y`). The var-power terms were built
    // coefficient-grouped above, so plus_ast never distributes them.
    Ok(plus_ast_canonical(
      result_terms.into_iter().map(|(_, t)| t).collect(),
    ))
  }
}

/// Whether a term's power of the variable is the `NON_POWER` marker
/// (`Sqrt[x]`, `x^y`, `1/(1 + x)`): such a term is no `coefficient * x^k`,
/// so Collect keeps it as it is. Building `x^NON_POWER` from it gave
/// `3/x^(85070591730234615865843651857942052863/2)` for `3 Sqrt[x]`.
fn is_non_power(power: i128) -> bool {
  power <= NON_POWER / 2
}

/// If `expr` is a Times whose factors split cleanly into a non-empty
/// set independent of `var` and at least one factor that depends on
/// `var`, return `(outer_factors, inner)` where `inner` is the
/// reassembled var-dependent factor (or the single var-dependent
/// factor if there's only one). Returns `None` otherwise.
fn extract_var_free_outer_factors(
  expr: &Expr,
  var: &str,
) -> Option<(Vec<Expr>, Expr)> {
  use crate::functions::calculus_ast::is_constant_wrt;
  let factors: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![*left.clone(), *right.clone()],
    _ => return None,
  };
  let mut outer: Vec<Expr> = Vec::new();
  let mut inner: Vec<Expr> = Vec::new();
  for f in factors {
    if is_constant_wrt(&f, var) {
      outer.push(f);
    } else {
      inner.push(f);
    }
  }
  if outer.is_empty() || inner.is_empty() {
    return None;
  }
  let inner_expr = if inner.len() == 1 {
    inner.remove(0)
  } else {
    times(inner)
  };
  Some((outer, inner_expr))
}

/// Extract the args of a Plus expression, or return None if `expr` is
/// not a Plus. Used to identify whether the var-containing inner of a
/// Times[..., Plus] structure is itself a Plus that we can recurse on.
fn as_plus_terms(expr: &Expr) -> Option<Vec<Expr>> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => Some(args.to_vec()),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => Some(vec![*left.clone(), *right.clone()]),
    _ => None,
  }
}

/// Order `terms` with Wolfram's canonical Plus ordering by re-evaluating them
/// as a `Plus[…]` expression — the same path a parsed sum takes. Full
/// evaluation (rather than a bare `plus_ast` call) canonicalizes each term's
/// internal structure first, so a Collect-built product like `(a + c)*x^2`
/// sorts identically to the parsed form. Plus does not distribute a Times over
/// a Plus, so grouped coefficients stay intact. Falls back to a plain Plus
/// chain if evaluation fails.
fn plus_ast_canonical(terms: Vec<Expr>) -> Expr {
  let sum = plus(terms.clone());
  crate::evaluator::evaluate_expr_to_expr(&sum).unwrap_or_else(|_| {
    crate::functions::math_ast::plus_ast(&terms)
      .unwrap_or_else(|_| build_sum(terms))
  })
}

/// After collecting by `collected_var`, walk the result sum and apply
/// Collect[coeff, remaining_vars] to each grouped coefficient.
fn collect_in_coefficients(
  expr: &Expr,
  collected_var: &Expr,
  remaining_vars: &Expr,
) -> Result<Expr, InterpreterError> {
  let var_str = match collected_var {
    Expr::Identifier(s) => s.as_str(),
    _ => return Ok(expr.clone()),
  };

  // Re-expand to get individual terms for grouping
  let expanded = expand_and_combine(expr);
  let terms = collect_additive_terms(&expanded);

  // Group terms by power of the collected variable
  let mut power_groups: Vec<(i128, Vec<Expr>)> = Vec::new();
  for term in &terms {
    let (power, coeff) = term_var_power_and_coeff(term, var_str);
    // (A term that is no power of the variable is a coefficient as it is.)
    let (power, coeff) = if is_non_power(power) {
      (0, term.clone())
    } else {
      (power, coeff)
    };
    if let Some(entry) = power_groups.iter_mut().find(|(p, _)| *p == power) {
      entry.1.push(coeff);
    } else {
      power_groups.push((power, vec![coeff]));
    }
  }

  // Sort by power ascending. The final canonical Plus order is applied
  // to `result_terms` below via `sort_collect_terms`, so the insertion
  // order here only determines tie-breaks when the monomial signatures
  // are equal.
  power_groups.sort_by_key(|(p, _)| *p);

  let mut result_terms = Vec::new();
  for (power, coeffs) in power_groups {
    // Sum the coefficients for this power
    let combined = if coeffs.len() == 1 {
      coeffs.into_iter().next().unwrap()
    } else {
      coeffs
        .into_iter()
        .reduce(|a, b| add_exprs(&a, &b))
        .unwrap_or(Expr::Integer(0))
    };

    // Recursively collect the combined coefficient by remaining variables
    let collected_coeff = collect_ast(&[combined, remaining_vars.clone()])?;

    if matches!(&collected_coeff, Expr::Integer(0)) {
      continue;
    }

    let var_part = if power == 0 {
      None
    } else if power == 1 {
      Some(collected_var.clone())
    } else {
      Some(pow2(collected_var.clone(), Expr::Integer(power)))
    };

    let rebuilt = match (collected_coeff, var_part) {
      (c, None) => c,
      (Expr::Integer(1), Some(v)) => v,
      (c, Some(v)) if matches!(&c, Expr::Integer(-1)) => negate_term(&v),
      (c, Some(v)) => {
        if is_sum(&c) {
          let mut coeff_vars = std::collections::HashSet::new();
          collect_variables(&c, &mut coeff_vars);
          if coeff_vars.iter().any(|cv| cv.as_str() > var_str) {
            multiply_exprs(&v, &c)
          } else {
            multiply_exprs(&c, &v)
          }
        } else if let Some((plus_factor, other_factors)) = split_plus_factor(&c)
        {
          // Coefficient is a Times containing a Plus (e.g. `(a+b)*y`).
          // Preserve the Plus-first display order that Collect wants:
          //   Plus * x^power * other_factors.
          let mut factors = vec![plus_factor];
          factors.push(v);
          factors.extend(other_factors);
          build_times_chain(&factors)
        } else {
          let mut factors = Vec::new();
          flatten_product_factors_collect(&c, &mut factors);
          flatten_product_factors_collect(&v, &mut factors);
          times_ast(&factors).unwrap_or_else(|_| multiply_exprs(&c, &v))
        }
      }
    };
    result_terms.push(rebuilt);
  }

  if result_terms.is_empty() {
    Ok(Expr::Integer(0))
  } else {
    // Flatten any nested Plus (e.g. a coefficient that was itself a sum
    // from the recursive collect pass) so every leaf term gets its own
    // monomial signature and participates in the canonical Plus ordering.
    let mut flat_terms: Vec<Expr> = Vec::new();
    for t in &result_terms {
      flatten_plus_terms(t, &mut flat_terms);
    }
    if flat_terms.len() == 1 {
      Ok(flat_terms.into_iter().next().unwrap())
    } else {
      sort_collect_terms(&mut flat_terms);
      Ok(build_sum(flat_terms))
    }
  }
}

/// Recursively flatten Plus terms (both `BinaryOp::Plus` chains and
/// `FunctionCall["Plus"]`) into a flat vector of addends.
fn flatten_plus_terms(e: &Expr, out: &mut Vec<Expr>) {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      flatten_plus_terms(left, out);
      flatten_plus_terms(right, out);
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      for a in args {
        flatten_plus_terms(a, out);
      }
    }
    _ => out.push(e.clone()),
  }
}

/// Sort Collect's result terms using Wolfram's canonical Plus ordering
/// over their monomial signatures.
///
/// Each term has the form `coeff * monomial` where `coeff` may be a numeric
/// factor or a `Plus[...]` (the collected coefficient) and `monomial` is a
/// product of the collect variables and possibly other identifiers. We sort
/// by a monomial signature — a sorted list of `(variable, exponent)` pairs
/// extracted from the non-`Plus`, non-numeric factors — comparing the
/// entries from the last (largest) variable backwards. Terms with shorter
/// signatures come first when all compared entries match.
fn sort_collect_terms(terms: &mut [Expr]) {
  crate::functions::list_helpers_ast::sort_by_tolerant(terms, |a, b| {
    let sig_a = monomial_signature(a);
    let sig_b = monomial_signature(b);
    compare_monomial_signatures(&sig_a, &sig_b)
  });
}

/// Return the monomial signature (sorted by variable name) for a Collect term.
fn monomial_signature(term: &Expr) -> Vec<(String, i128)> {
  let mut pairs: Vec<(String, i128)> = Vec::new();
  collect_monomial_factors(term, &mut pairs);
  pairs.sort_by(|(a, _), (b, _)| a.cmp(b));
  pairs
}

fn collect_monomial_factors(e: &Expr, out: &mut Vec<(String, i128)>) {
  match e {
    Expr::Identifier(name) => out.push((name.clone(), 1)),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      collect_monomial_factors(left, out);
      collect_monomial_factors(right, out);
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        collect_monomial_factors(a, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let (Expr::Identifier(name), Expr::Integer(exp)) =
        (left.as_ref(), right.as_ref())
      {
        out.push((name.clone(), *exp));
      }
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let (Expr::Identifier(var), Expr::Integer(exp)) = (&args[0], &args[1])
      {
        out.push((var.clone(), *exp));
      }
    }
    // Plus coefficients, numbers, and other compound exprs contribute nothing.
    _ => {}
  }
}

/// Compare monomial signatures by Wolfram's canonical Plus order: walk
/// the entries from the end (largest variable) inward. When one signature
/// is a strict prefix of the other (after matching the largest entries),
/// the shorter one sorts first.
fn compare_monomial_signatures(
  a: &[(String, i128)],
  b: &[(String, i128)],
) -> std::cmp::Ordering {
  let mut ia = a.iter().rev();
  let mut ib = b.iter().rev();
  loop {
    match (ia.next(), ib.next()) {
      (Some((va, ea)), Some((vb, eb))) => {
        let name_cmp = va.cmp(vb);
        if name_cmp != std::cmp::Ordering::Equal {
          return name_cmp;
        }
        let exp_cmp = ea.cmp(eb);
        if exp_cmp != std::cmp::Ordering::Equal {
          return exp_cmp;
        }
      }
      (None, Some(_)) => return std::cmp::Ordering::Less,
      (Some(_), None) => return std::cmp::Ordering::Greater,
      (None, None) => return std::cmp::Ordering::Equal,
    }
  }
}

/// If `expr` is a Times expression with exactly one `Plus` factor, return
/// the Plus factor and the remaining (non-Plus) factors in their original
/// order. Otherwise return `None`.
fn split_plus_factor(expr: &Expr) -> Option<(Expr, Vec<Expr>)> {
  let mut factors = Vec::new();
  flatten_product_factors_collect(expr, &mut factors);
  let mut plus: Option<Expr> = None;
  let mut rest: Vec<Expr> = Vec::new();
  for f in factors {
    if is_sum(&f) {
      if plus.is_some() {
        return None; // more than one Plus factor — caller can fall back
      }
      plus = Some(f);
    } else {
      rest.push(f);
    }
  }
  plus.map(|p| (p, rest))
}

/// Build a Times expression by chaining the given factors with
/// `BinaryOp::Times`, preserving their order (so the caller controls the
/// display ordering). For a single factor, returns it directly.
fn build_times_chain(factors: &[Expr]) -> Expr {
  if factors.is_empty() {
    return Expr::Integer(1);
  }
  if factors.len() == 1 {
    return factors[0].clone();
  }
  let mut iter = factors.iter();
  let mut result = iter.next().unwrap().clone();
  for f in iter {
    result = times2(result, f.clone());
  }
  result
}

/// Recursively replace every occurrence of `from` with `to` in `expr`,
/// using structural equality (via pretty-printed form).
/// `(base, exponent)` of a power `b^e`, in either representation.
fn power_parts(expr: &Expr) -> Option<(&Expr, &Expr)> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left, right)),
    _ => None,
  }
}

/// Replaces every power `base^f` of `expr` whose exponent is an integer
/// multiple `k` of `exponent` (the bare `base` counting as `f = 1`) with
/// `placeholder^k`.
fn substitute_power_target(
  expr: &Expr,
  base: &Expr,
  exponent: &Expr,
  placeholder: &Expr,
) -> Expr {
  let base_key = expr_to_string(base);
  let multiple = |f: &Expr| -> Option<i128> {
    let ratio = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Cancel",
      times2(f.clone(), pow2(exponent.clone(), Expr::Integer(-1))),
    ))
    .ok()?;
    match ratio {
      Expr::Integer(k) if k != 0 => Some(k),
      _ => None,
    }
  };
  let as_power = |k: i128| {
    if k == 1 {
      placeholder.clone()
    } else {
      Expr::FunctionCall {
        name: "Power".into(),
        args: vec![placeholder.clone(), Expr::Integer(k)].into(),
      }
    }
  };
  if expr_to_string(expr) == base_key
    && let Some(k) = multiple(&Expr::Integer(1))
  {
    return as_power(k);
  }
  if let Some((ref b, ref f)) = crate::functions::symbolic_sums::as_power(expr)
    && expr_to_string(b) == base_key
    && let Some(k) = multiple(f)
  {
    return as_power(k);
  }
  let recurse =
    |e: &Expr| substitute_power_target(e, base, exponent, placeholder);
  match expr {
    Expr::List(items) => Expr::List(items.iter().map(recurse).collect()),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(recurse).collect(),
    },
    Expr::BinaryOp { op, left, right } => {
      binop(*op, recurse(left), recurse(right))
    }
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(recurse(operand)),
    },
    _ => expr.clone(),
  }
}

fn substitute_expr_local(expr: &Expr, from: &Expr, to: &Expr) -> Expr {
  if expr_to_string(expr) == expr_to_string(from) {
    return to.clone();
  }
  match expr {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| substitute_expr_local(e, from, to))
        .collect(),
    ),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|e| substitute_expr_local(e, from, to))
        .collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_expr_local(left, from, to),
      substitute_expr_local(right, from, to),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_expr_local(operand, from, to)),
    },
    _ => expr.clone(),
  }
}

/// Flatten a Times expression into its factors.
fn flatten_product_factors_collect(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      flatten_product_factors_collect(left, out);
      flatten_product_factors_collect(right, out);
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        flatten_product_factors_collect(a, out);
      }
    }
    _ => out.push(expr.clone()),
  }
}

/// Like collect_in_coefficients but passes a head function to the inner collect calls
fn collect_in_coefficients_with_head(
  expr: &Expr,
  collected_var: &Expr,
  remaining_vars: &Expr,
  head: &Expr,
) -> Result<Expr, InterpreterError> {
  let var_str = match collected_var {
    Expr::Identifier(s) => s.as_str(),
    _ => return Ok(expr.clone()),
  };

  let expanded = expand_and_combine(expr);
  let terms = collect_additive_terms(&expanded);

  let mut power_groups: Vec<(i128, Vec<Expr>)> = Vec::new();
  for term in &terms {
    let (power, coeff) = term_var_power_and_coeff(term, var_str);
    // (A term that is no power of the variable is a coefficient as it is.)
    let (power, coeff) = if is_non_power(power) {
      (0, term.clone())
    } else {
      (power, coeff)
    };
    if let Some(entry) = power_groups.iter_mut().find(|(p, _)| *p == power) {
      entry.1.push(coeff);
    } else {
      power_groups.push((power, vec![coeff]));
    }
  }

  power_groups.sort_by_key(|(p, _)| *p);

  let mut result_terms = Vec::new();
  for (power, coeffs) in power_groups {
    let combined = if coeffs.len() == 1 {
      coeffs.into_iter().next().unwrap()
    } else {
      coeffs
        .into_iter()
        .reduce(|a, b| add_exprs(&a, &b))
        .unwrap_or(Expr::Integer(0))
    };

    // Recursively collect with head
    let collected_coeff =
      collect_ast(&[combined, remaining_vars.clone(), head.clone()])?;

    if matches!(&collected_coeff, Expr::Integer(0)) {
      continue;
    }

    let var_part = if power == 0 {
      None
    } else if power == 1 {
      Some(collected_var.clone())
    } else {
      Some(pow2(collected_var.clone(), Expr::Integer(power)))
    };

    let rebuilt = match (collected_coeff, var_part) {
      (c, None) => c,
      (Expr::Integer(1), Some(v)) => v,
      (c, Some(v)) => multiply_exprs(&c, &v),
    };
    result_terms.push(rebuilt);
  }

  if result_terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  if result_terms.len() == 1 {
    return Ok(result_terms.into_iter().next().unwrap());
  }
  let result = result_terms
    .into_iter()
    .reduce(|a, b| add_exprs(&a, &b))
    .unwrap();
  Ok(result)
}
