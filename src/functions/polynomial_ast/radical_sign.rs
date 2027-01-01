use super::*;

/// The irrational numbers of a product as generators with their exponents:
/// roots of integers over their prime factors, and named constants. `None`
/// when there is an irrational number of another kind.
fn generators(factors: &[Expr]) -> Option<Vec<((u8, String, i128), f64)>> {
  let mut found: Vec<((u8, String, i128), f64)> = Vec::new();
  for factor in factors {
    if !crate::functions::predicate_ast::is_numeric_q(factor)
      || crate::functions::math_ast::expr_to_rational(factor).is_some()
    {
      continue;
    }
    match factor {
      Expr::Constant(s) | Expr::Identifier(s) if s != "I" => {
        found.push(((1, s.clone(), 0), 1.0));
      }
      Expr::FunctionCall { name, args }
        if args.len() == 1
          && !matches!(name.as_str(), "Plus" | "Times" | "Sqrt") =>
      {
        found.push(((2, expr_to_string(factor), 0), 1.0));
      }
      _ => {
        let (base, exponent) =
          crate::functions::symbolic_sums::as_power(factor)?;
        let exponent = crate::functions::math_ast::expr_to_rational(&exponent)?;
        let Expr::Integer(n @ 2..) = base else {
          return None;
        };
        let primes =
          crate::functions::math_ast::prime_factorization_u128(n as u128)?;
        for (p, power) in primes {
          found.push((
            (0, String::new(), p as i128),
            f64::from(power) * exponent.0 as f64 / exponent.1 as f64,
          ));
        }
      }
    }
  }
  found.sort_by(|a, b| a.0.cmp(&b.0));
  Some(found)
}

/// Whether the leading term of a sum with irrational coefficients is
/// negative. The irrational numbers come before the variables:
/// `a - Sqrt[2]` leads with `-Sqrt[2]`.
fn leads_negative(sum: &Expr) -> Option<bool> {
  let terms = super::coefficient::collect_additive_terms(sum);
  let mut lead: Option<(Vec<((u8, String, i128), f64)>, Vec<&Expr>)> = None;
  for term in &terms {
    let own = generators(&super::collect_multiplicative_factors(term))?;
    // The exponents of the first generator that differs decide.
    let order = lead.as_ref().map(|(best, _)| {
      let mut keys: Vec<_> = own.iter().chain(best).map(|g| &g.0).collect();
      keys.sort();
      let at = |list: &[((u8, String, i128), f64)], key| {
        list.iter().find(|g| &g.0 == key).map_or(0.0, |g| g.1)
      };
      keys
        .into_iter()
        .map(|key| at(&own, key).total_cmp(&at(best, key)))
        .find(|o| o.is_ne())
        .unwrap_or(std::cmp::Ordering::Equal)
    });
    match order {
      None | Some(std::cmp::Ordering::Greater) => {
        lead = Some((own, vec![term]));
      }
      Some(std::cmp::Ordering::Equal) => lead.as_mut()?.1.push(term),
      Some(std::cmp::Ordering::Less) => {}
    }
  }
  let (found, leading) = lead?;
  if found.is_empty() {
    return None;
  }
  let numeric = crate::functions::predicate_ast::is_numeric_q;
  // (`a - Sqrt[2] b` stays.)
  if leading.iter().any(|t| !numeric(t))
    && terms
      .iter()
      .any(|t| !numeric(t) && !leading.iter().any(|l| std::ptr::eq(*l, t)))
  {
    return None;
  }
  // (Of several terms the first one with a variable leads.)
  let term = leading
    .iter()
    .find(|t| !numeric(t))
    .or_else(|| leading.first())?;
  let coefficient: f64 = super::collect_multiplicative_factors(term)
    .iter()
    .filter(|f| numeric(f))
    .map(crate::functions::math_ast::try_eval_to_f64)
    .collect::<Option<Vec<_>>>()?
    .iter()
    .product();
  Some(coefficient < 0.0)
}

/// A quotient whose denominator has sums with irrational coefficients, with
/// a positive leading term in each of them: `x/(7 - Sqrt[2])` is
/// `-(x/(-7 + Sqrt[2]))`. `None` when they have one already.
pub(crate) fn with_positive_irrational_lead(e: &Expr) -> Option<Expr> {
  let (num, den) = super::together::extract_num_den(e);
  if matches!(den, Expr::Integer(1)) || crate::syntax::contains_inexact(e) {
    return None;
  }
  let is_sum =
    |e: &Expr| super::coefficient::collect_additive_terms(e).len() > 1;
  let numeric = crate::functions::predicate_ast::is_numeric_q;
  let above = super::collect_multiplicative_factors(&num);
  // (A number over functions of numbers is left as it is.)
  if numeric(&num)
    && numeric(&den)
    && crate::syntax::expr_children(&den)
      .iter()
      .any(|t| mentions_call(t))
  {
    return None;
  }
  // Against a polynomial in one variable of the denominator that variable
  // leads: `x/(x - Sqrt[2])` stays.
  let shared: Vec<String> = above
    .iter()
    .filter_map(|factor| {
      let mut own = std::collections::HashSet::new();
      super::collect_variables(factor, &mut own);
      let free_of_roots = super::coefficient::collect_additive_terms(factor)
        .iter()
        .all(|t| {
          generators(&super::collect_multiplicative_factors(t))
            .is_some_and(|g| g.is_empty())
        });
      (own.len() == 1 && free_of_roots)
        .then(|| own.into_iter().next())
        .flatten()
    })
    .collect();
  let leads_negative = |sum: &Expr| -> Option<bool> {
    let Some(v) = shared.iter().find(|v| super::contains_var(sum, v)) else {
      return leads_negative(sum);
    };
    let expanded = super::expand_and_combine(sum);
    // (Numbers such as Pi lead all the same.)
    if super::coefficient::collect_additive_terms(&expanded)
      .iter()
      .any(|t| {
        generators(&super::collect_multiplicative_factors(t))
          .is_some_and(|g| g.iter().any(|(key, _)| key.0 > 0))
      })
    {
      return leads_negative(sum);
    }
    let degree = super::exponent::max_power_int(&expanded, v)?;
    let leading: Vec<Expr> =
      super::coefficient::collect_additive_terms(&expanded)
        .into_iter()
        .filter(|t| super::exponent::max_power_int(t, v) == Some(degree))
        .collect();
    leads_negative(&plus(leading))
  };
  let mut negative = false;
  let mut changed = false;
  let mut below = Vec::new();
  for factor in super::collect_multiplicative_factors(&den) {
    let (base, power) = match crate::functions::symbolic_sums::as_power(&factor)
    {
      Some((base, Expr::Integer(p @ 1..))) => (base, p),
      _ => (factor.clone(), 1),
    };
    if is_sum(&base) && leads_negative(&base) == Some(true) {
      changed = true;
      negative ^= power % 2 != 0;
      let flipped = super::expand_and_combine(&neg(base));
      below.push(if power == 1 {
        flipped
      } else {
        pow2(flipped, Expr::Integer(power))
      });
    } else {
      below.push(factor);
    }
  }
  if !changed {
    return None;
  }
  let above = if negative {
    let factors = super::collect_multiplicative_factors(&num);
    // The sign goes into a sum: one that leads negative itself, or the only
    // factor.
    let at = factors
      .iter()
      .position(|f| is_sum(f) && leads_negative(f) == Some(true))
      .or_else(|| (factors.len() == 1 && is_sum(&factors[0])).then_some(0));
    match at {
      Some(at) => {
        let mut factors = factors;
        factors[at] = super::expand_and_combine(&neg(factors[at].clone()));
        times(factors)
      }
      None => neg(num),
    }
  } else {
    num
  };
  crate::evaluator::evaluate_expr_to_expr(&div2(above, times(below))).ok()
}

/// The sums under fractional powers multiplied out, where they hold no
/// fractions: `Sqrt[x^2 + (1 + x) y]` is `Sqrt[x^2 + y + x y]`. `None` when
/// nothing changes.
pub(crate) fn with_expanded_radicands(e: &Expr) -> Option<Expr> {
  // (Machine numbers under a root are kept as they are written.)
  if crate::syntax::contains_inexact(e) {
    return None;
  }
  if let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(e)
    && matches!(crate::functions::math_ast::expr_to_rational(&exponent),
      Some((_, d)) if d != 1)
  {
    let mut changed = false;
    let factors: Vec<Expr> = super::collect_multiplicative_factors(&base)
      .into_iter()
      .map(|factor| {
        if let Some((sum, Expr::Integer(p @ 2..))) =
          crate::functions::symbolic_sums::as_power(&factor)
          && super::coefficient::collect_additive_terms(&sum).len() > 1
          && !super::cancel::contains_inner_fraction(&sum)
        {
          let expanded = super::expand_and_combine(&sum);
          if expr_to_string(&expanded) == expr_to_string(&sum) {
            return factor;
          }
          changed = true;
          return pow2(expanded, Expr::Integer(p));
        }
        if super::coefficient::collect_additive_terms(&factor).len() < 2
          || super::cancel::contains_inner_fraction(&factor)
        {
          return factor;
        }
        let expanded = super::expand_and_combine(&factor);
        if expr_to_string(&expanded) == expr_to_string(&factor) {
          return factor;
        }
        changed = true;
        expanded
      })
      .collect();
    return changed.then(|| pow2(times(factors), exponent));
  }
  // (Only the arithmetic around the roots is looked through.)
  let arithmetic = match e {
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => true,
    Expr::FunctionCall { name, .. } => {
      matches!(name.as_str(), "Plus" | "Times" | "Power")
    }
    _ => false,
  };
  if !arithmetic {
    return None;
  }
  let changed = std::cell::Cell::new(false);
  let result =
    crate::syntax::map_children(
      e,
      &|child: &Expr| match with_expanded_radicands(child) {
        Some(new) => {
          changed.set(true);
          new
        }
        None => child.clone(),
      },
    );
  changed.get().then_some(result)
}

/// Whether a function of numbers other than a power occurs in `e`.
fn mentions_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. }
    if !matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational" | "Sqrt"))
    || crate::syntax::expr_children(e)
      .iter()
      .any(|c| mentions_call(c))
}
