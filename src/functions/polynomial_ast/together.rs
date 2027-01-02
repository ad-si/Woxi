use super::*;

// ─── Together ───────────────────────────────────────────────────────

/// Together[expr] - Combines fractions over a common denominator
/// Together[expr, Modulus -> p] - Combines and cancels over GF(p)
/// Threads over List.
pub fn together_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let combined = together_over_rationals(args)?;
  // With a complex number the common factors are those over the Gaussian
  // integers.
  if let [e] = args
    && super::gaussian_factor::has_complex_number(e)
    && !matches!(combined, Expr::List(_))
  {
    let (num, den) = extract_num_den(&combined);
    if !matches!(den, Expr::Integer(1))
      && let Some((num, den)) =
        super::gaussian_factor::cancel_gaussian(&num, &den, true)
    {
      return crate::evaluator::evaluate_expr_to_expr(&div2(num, den));
    }
  }
  Ok(super::cancel::cancel_exponentials(&combined).unwrap_or(combined))
}

/// `e` without the terms `0.`: a machine zero is none to `Together` and
/// `Cancel` (`0. + x` is `x`).
pub(crate) fn without_machine_zeros(e: &Expr) -> Option<Expr> {
  if let Expr::List(items) = e {
    return items
      .iter()
      .any(|e| without_machine_zeros(e).is_some())
      .then(|| {
        Expr::List(
          items
            .iter()
            .map(|e| without_machine_zeros(e).unwrap_or_else(|| e.clone()))
            .collect(),
        )
      });
  }
  let zero = |t: &Expr| matches!(t, Expr::Real(f) if *f == 0.0);
  if zero(e) {
    return Some(Expr::Integer(0));
  }
  let is_sum = matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        ..
      }
    );
  if !is_sum {
    return None;
  }
  let terms = super::collect_additive_terms(e);
  let kept: Vec<Expr> = terms.iter().filter(|t| !zero(t)).cloned().collect();
  (kept.len() < terms.len()).then(|| match &kept[..] {
    [] => Expr::Integer(0),
    [term] => term.clone(),
    _ => crate::helpers::plus(kept),
  })
}

fn together_over_rationals(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let _allow_split =
    AllowSplitGuard(ALLOW_SPLIT_OFFSET_EXPONENTS.with(|f| f.replace(true)));
  if args.len() == 2 {
    let unevaluated = || call("Together", args.to_vec());
    let Some(p) = super::polynomial_gcd::extract_modulus_option(&args[1])
    else {
      return Ok(unevaluated());
    };
    if let Expr::List(items) = &args[0] {
      let results = items
        .iter()
        .map(|e| together_ast(&[e.clone(), args[1].clone()]))
        .collect::<Result<Vec<_>, _>>()?;
      return Ok(Expr::List(results.into()));
    }
    return Ok(
      super::together_modulus(&args[0], p)?.unwrap_or_else(unevaluated),
    );
  }
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Together expects 1 or 2 arguments".into(),
    ));
  }
  if let Some(combined) =
    super::real_powers::with_real_powers_as_symbols(&args[0], |e| {
      together_ast(std::slice::from_ref(e))
    })
  {
    return combined;
  }
  if !matches!(args[0], Expr::List(_))
    && let Some(combined) =
      super::reciprocal_functions::with_reciprocals_as_powers(&args[0], |e| {
        together_ast(std::slice::from_ref(e))
      })
  {
    return combined;
  }
  if let Some(product) =
    super::machine_fractions::machine_sum_of_fractions(&args[0])
  {
    return Ok(product);
  }
  if let Some(threaded) = super::through_statements(&args[0], &|e| {
    together_ast(std::slice::from_ref(e))
  }) {
    return crate::evaluator::evaluate_expr_to_expr(&threaded?);
  }
  // Thread over List
  if let Expr::List(items) = &args[0]
    && items.iter().any(|e| matches!(e, Expr::Rule { .. }))
  {
    return items
      .iter()
      .map(|e| together_ast(std::slice::from_ref(e)))
      .collect::<Result<Vec<_>, _>>()
      .map(|items| Expr::List(items.into()));
  }
  if let Expr::List(items) = &args[0] {
    let results: Vec<Expr> = items
      .iter()
      .map(|e| {
        order_numerator_factors(&canonicalize_together_result(
          &together_expr(e),
          &appearance_order(e),
          collect_additive_terms(e).len() > 1,
        ))
      })
      .collect();
    return Ok(Expr::List(results.into()));
  }
  // An argument that evaluates to a plain number is left as that number.
  // In particular wolframscript keeps Together[1/3 + I/3] as the complex
  // scalar 1/3 + I/3 rather than the rebuilt quotient (1 + I)/3 (which is
  // also what the fraction-combining path spun into an infinite
  // Together/Cancel/Factor recursion on). Constant expressions that are
  // not number atoms still combine: Together[1 - E^(-2)] = (-1 + E^2)/E^2.
  {
    let mut vars = std::collections::HashSet::new();
    super::simplify::collect_variables(&args[0], &mut vars);
    vars.remove("I");
    // (The argument is evaluated already.)
    if vars.is_empty()
      && let value = args[0].clone()
      && (matches!(
        &value,
        Expr::Integer(_)
          | Expr::Real(_)
          | Expr::BigInteger(_)
          | Expr::BigFloat(_, _)
      ) || matches!(&value, Expr::FunctionCall { name, .. } if name == "Rational")
        || crate::functions::predicate_ast::is_complex_number(&value))
    {
      return Ok(value);
    }
  }
  let combined = order_numerator_factors(&canonicalize_together_result(
    &together_expr(&args[0]),
    &appearance_order(&args[0]),
    collect_additive_terms(&args[0]).len() > 1,
  ));
  let combined = multiplied_out(&combined).unwrap_or(combined);
  let combined =
    with_denominator_powers(&args[0], &combined).unwrap_or(combined);
  Ok(pull_common_exponential(&combined).unwrap_or(combined))
}

/// Whether no factor of `e` is a sum or a power of one.
pub(crate) fn has_only_monomial_factors(e: &Expr) -> bool {
  let (num, den) = extract_num_den(e);
  flatten_times_args(&[num, den]).iter().all(|f| {
    !is_sum(f)
      && crate::functions::symbolic_sums::as_power(f)
        .is_none_or(|(base, _)| !is_sum(&base))
  })
}

/// The powers of sums in the denominators of `input` that a cancellation
/// multiplied out are written as powers again: `(x^2 - 1)/(x - 1)^8` is
/// `(1 + x)/(-1 + x)^7`. `None` when there is nothing to factor.
fn with_denominator_powers(input: &Expr, combined: &Expr) -> Option<Expr> {
  fn has_denominator_power(e: &Expr) -> bool {
    if let Some((base, Expr::Integer(n))) =
      crate::functions::symbolic_sums::as_power(e).as_ref()
      && *n <= -2
      && is_sum(base)
    {
      return true;
    }
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        has_denominator_power(left)
          || flatten_times_args(std::slice::from_ref(right))
            .iter()
            .any(|f| {
              matches!(
                crate::functions::symbolic_sums::as_power(f).as_ref(),
                Some((base, Expr::Integer(2..))) if is_sum(base)
              )
            })
      }
      Expr::BinaryOp { left, right, .. } => {
        has_denominator_power(left) || has_denominator_power(right)
      }
      Expr::FunctionCall { name, args }
        if name == "Plus" || name == "Times" =>
      {
        args.iter().any(has_denominator_power)
      }
      _ => false,
    }
  }
  if !has_denominator_power(input) || contains_inexact_number(input) {
    return None;
  }
  let (num, den) = extract_num_den(combined);
  let mut changed = false;
  let mut factors = Vec::new();
  for factor in flatten_times_args(std::slice::from_ref(&den)) {
    if !is_sum(&factor) {
      factors.push(factor);
      continue;
    }
    let factored =
      super::factor::factor_ast(std::slice::from_ref(&factor)).ok()?;
    let parts = flatten_times_args(std::slice::from_ref(&factored));
    if parts.iter().any(|p| {
      crate::functions::symbolic_sums::as_power(p)
        .is_some_and(|(base, _)| is_sum(&base))
    }) {
      changed = true;
      factors.extend(parts);
    } else {
      factors.push(factor);
    }
  }
  if !changed {
    return None;
  }
  crate::evaluator::evaluate_expr_to_expr(&div2(num, times(factors))).ok()
}

/// A sum without denominators is multiplied out: `x + 3*(2 - x)` is
/// `-2*(-3 + x)` and `1 + (1 + x)^2` is `2 + 2*x + x^2`. `None` when there is
/// nothing to multiply.
fn multiplied_out(expr: &Expr) -> Option<Expr> {
  let unfinished = |term: &Expr| {
    flatten_times_args(std::slice::from_ref(term))
      .iter()
      .any(|factor| {
        let base = match factor {
          Expr::FunctionCall { name, args }
            if name == "Power"
              && args.len() == 2
              && matches!(args[1], Expr::Integer(n) if n > 1) =>
          {
            &args[0]
          }
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } if matches!(**right, Expr::Integer(n) if n > 1) => left,
          other => other,
        };
        is_sum(base)
      })
  };
  if !is_sum(expr) || !collect_additive_terms(expr).iter().any(unfinished) {
    return None;
  }
  let expanded = crate::evaluator::evaluate_function_call_ast(
    "Expand",
    std::slice::from_ref(expr),
  )
  .ok()?;
  if !is_sum(&expanded) || contains_inexact_number(&expanded) {
    return Some(expanded);
  }
  // The numeric content stands in front, signed by the highest term.
  if let Ok(Expr::List(parts)) = crate::evaluator::evaluate_function_call_ast(
    "FactorTermsList",
    std::slice::from_ref(&expanded),
  )
  .as_ref()
    && let [content, rest] = parts.as_slice()
    && !matches!(content, Expr::Integer(1 | -1))
  {
    return crate::evaluator::evaluate_expr_to_expr(&times(vec![
      content.clone(),
      rest.clone(),
    ]))
    .ok();
  }
  Some(expanded)
}

/// The largest power `b^e` with a symbolic exponent that divides every term:
/// `E^x` of `E^x + E^(2 x)`, `x^n` of `x^n + x^(2 n)`. The exponents share
/// the parts that occur in all of them with positive integer coefficients.
fn common_symbolic_power(terms: &[Expr]) -> Option<Expr> {
  use crate::evaluator::expr_equal;
  // The exponent as integers times symbolic parts.
  let parts = |e: &Expr| -> Option<Vec<(i128, Expr)>> {
    collect_additive_terms(e)
      .iter()
      .map(|part| {
        let factors = flatten_times_args(std::slice::from_ref(part));
        match factors.split_first() {
          Some((Expr::Integer(n), rest)) if !rest.is_empty() => {
            Some((*n, times(rest.to_vec())))
          }
          Some((Expr::FunctionCall { name, .. }, _)) if name == "Rational" => {
            None
          }
          _ => Some((1, times(factors))),
        }
      })
      .collect()
  };
  let powers = |t: &Expr| -> Vec<(Expr, Expr)> {
    flatten_times_args(std::slice::from_ref(t))
      .iter()
      .filter_map(crate::functions::symbolic_sums::as_power)
      .filter(|(_, e)| !crate::functions::predicate_ast::is_numeric_q(e))
      .map(|(base, e)| match base {
        // `4^x` is `2^(2 x)`.
        Expr::Integer(b) => {
          match super::minimal_polynomial::perfect_power_root(b) {
            Some((root, k)) => {
              let scaled = crate::evaluator::evaluate_expr_to_expr(&times2(
                Expr::Integer(k),
                e.clone(),
              ));
              (Expr::Integer(root), scaled.unwrap_or(e))
            }
            None => (base, e),
          }
        }
        _ => (base, e),
      })
      .collect()
  };
  powers(terms.first()?)
    .into_iter()
    .find_map(|(base, exponent)| {
      let of_base = |t: &Expr| {
        powers(t)
          .into_iter()
          .find(|(b, _)| expr_equal(b, &base))
          .map(|(_, e)| e)
      };
      let exponents = terms.iter().map(of_base).collect::<Option<Vec<_>>>()?;
      if exponents.iter().all(|e| expr_equal(e, &exponent)) {
        return Some(pow(base, exponent));
      }
      let mut shared = parts(&exponent)?;
      for e in &exponents[1..] {
        let other = parts(e)?;
        shared.retain_mut(|(n, part)| {
          let found = other.iter().find(|(_, q)| {
            crate::syntax::expr_to_string(q)
              == crate::syntax::expr_to_string(part)
          });
          match found {
            Some((m, _)) if *m > 0 && *n > 0 => {
              *n = (*n).min(*m);
              true
            }
            _ => false,
          }
        });
      }
      if shared.is_empty() {
        return None;
      }
      let sum = shared
        .into_iter()
        .map(|(n, part)| times2(Expr::Integer(n), part))
        .collect();
      crate::evaluator::evaluate_expr_to_expr(&pow(base, plus(sum))).ok()
    })
}

/// A numerator whose terms all carry the same exponential `E^g` has it
/// taken out, as wolframscript's Together does:
/// `Together[E^x Cos[x]^2/2 + E^x Sin[x]^2/2]` is
/// `(E^x*(Cos[x]^2 + Sin[x]^2))/2`, `Together[a E^x + b E^x]` is
/// `(a + b)*E^x`. `None` when there is no such shared factor.
fn pull_common_exponential(expr: &Expr) -> Option<Expr> {
  let (num, den) = extract_num_den(expr);
  // (A number may have been taken out of the numerator already.)
  let parts = flatten_times_args(std::slice::from_ref(&num));
  let (numbers, sums): (Vec<Expr>, Vec<Expr>) = parts
    .into_iter()
    .partition(crate::functions::predicate_ast::is_numeric_q);
  let [sum] = &sums[..] else {
    return None;
  };
  let terms = &collect_additive_terms(sum)[..];
  if terms.len() < 2 || !is_sum(sum) {
    return None;
  }
  let shared = common_symbolic_power(terms)?;
  let inner: Vec<Expr> = terms
    .iter()
    .map(|t| {
      crate::evaluator::evaluate_expr_to_expr(&times(vec![
        t.clone(),
        pow(shared.clone(), Expr::Integer(-1)),
      ]))
    })
    .collect::<Result<_, _>>()
    .ok()?;
  let inner = crate::evaluator::evaluate_expr_to_expr(&plus(inner)).ok()?;
  // What is left may have a symbol in common, too: `E^x*x*(1 + E^x*x)`.
  let mut factors = numbers;
  factors.push(shared);
  // The higher power leads with a positive sign: `-(E^x*(-1 + E^x))`.
  let inner = match &collect_additive_terms(&inner)[..] {
    [low, high]
      if crate::functions::predicate_ast::is_numeric_q(low)
        && !crate::functions::math_ast::term_is_negative(low)
        && crate::functions::math_ast::term_is_negative(high) =>
    {
      factors.push(Expr::Integer(-1));
      let negated = plus2(neg(low.clone()), neg(high.clone()));
      crate::evaluator::evaluate_expr_to_expr(&negated).ok()?
    }
    _ => inner,
  };
  let left = collect_additive_terms(&inner);
  let symbols: Vec<Expr> = match left.first() {
    Some(first) if left.len() > 1 => {
      flatten_times_args(std::slice::from_ref(first))
        .into_iter()
        .filter(|f| {
          matches!(f, Expr::Identifier(s) if s != "I")
            && left.iter().all(|t| {
              flatten_times_args(std::slice::from_ref(t)).iter().any(|g| {
                let base = crate::functions::symbolic_sums::as_power(g)
                  .filter(|(_, e)| matches!(e, Expr::Integer(1..)))
                  .map_or_else(|| g.clone(), |(b, _)| b);
                crate::evaluator::expr_equal(&base, f)
              })
            })
        })
        .collect()
    }
    _ => Vec::new(),
  };
  if symbols.is_empty() {
    factors.push(inner);
  } else {
    let inverse = pow(times(symbols.clone()), Expr::Integer(-1));
    let divided = left
      .iter()
      .map(|t| {
        crate::evaluator::evaluate_expr_to_expr(&times(vec![
          t.clone(),
          inverse.clone(),
        ]))
      })
      .collect::<Result<Vec<_>, _>>()
      .ok()?;
    factors.extend(symbols);
    factors.push(plus(divided));
  }
  if !matches!(den, Expr::Integer(1)) {
    factors.push(pow(den, Expr::Integer(-1)));
  }
  crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()
}

/// A combined numerator is assembled from raw products, so its terms can
/// carry factors out of canonical order (`b*Sqrt[3]` for `Sqrt[3]*b`).
/// Evaluating a sum numerator on its own reorders them without touching the
/// quotient shape (evaluating the whole quotient would split it again).
fn order_numerator_factors(expr: &Expr) -> Expr {
  let (num, den) = extract_num_den(expr);
  if matches!(&den, Expr::Integer(1)) {
    return expr.clone();
  }
  let is_sum = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      )
  };
  if !is_sum(&num) {
    return expr.clone();
  }
  match crate::evaluator::evaluate_expr_to_expr(&num) {
    // Over a plain integer the quotient is canonically the rational
    // coefficient times the sum, `Times[1/2, 1 - w^2]` (which still reads
    // `(1 - w^2)/2`): built raw it would sort and compare unlike the same
    // expression typed in.
    Ok(ordered)
      if is_sum(&ordered) && matches!(&den, Expr::Integer(d) if *d > 1) =>
    {
      let Expr::Integer(d) = den else {
        unreachable!()
      };
      crate::functions::math_ast::times_ast(&[
        call("Rational", vec![Expr::Integer(1), Expr::Integer(d)]),
        ordered,
      ])
      .unwrap_or_else(|_| expr.clone())
    }
    Ok(ordered) if is_sum(&ordered) => div2(ordered, den),
    _ => expr.clone(),
  }
}

/// Apply the wolframscript quotient-sign canonicalization to a Together
/// result. Only the user-facing `together_ast` does this — internal callers
/// (e.g. the Simplify pipeline, whose flip rule is weaker) keep the raw
/// quotient sign from `together_expr`.
fn canonicalize_together_result(
  expr: &Expr,
  order: &[String],
  combined_terms: bool,
) -> Expr {
  // A complex-rational scalar is an atom: wolframscript's Together leaves
  // 1/3 + I/3 as-is rather than rebuilding it as the quotient (1 + I)/3
  // (extract_num_den would read the rational parts as a denominator).
  if matches!(expr, Expr::FunctionCall { name, .. } if name == "Complex") {
    return expr.clone();
  }
  // A fraction that canceled to a numeric scalar can come back
  // unevaluated (Times[-1, Power[2, -1]] renders -(1/2)); wolframscript
  // shows the plain rational -1/2 (differential fuzzer, seed
  // 6342268670418763375). Symbolic constants (E, Pi) don't evaluate to a
  // number literal, so quotients like (-1 + E^2)/E^2 pass through.
  {
    let mut vars = std::collections::HashSet::new();
    super::simplify::collect_variables(expr, &mut vars);
    vars.remove("I");
    // (A probe: what the evaluation says is no message of Together.)
    if vars.is_empty()
      && let Ok(value) =
        crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(expr))
      && (matches!(
        &value,
        Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_)
      ) || matches!(&value, Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2)
        || crate::functions::predicate_ast::is_complex_number(&value))
    {
      return value;
    }
  }
  let (num, den) = extract_num_den(expr);
  if matches!(&den, Expr::Integer(1)) {
    let oriented = normalize_numerator_power_signs(
      &orient_product_sum_factors(expr).unwrap_or_else(|| expr.clone()),
    );
    return oriented;
  }
  let oriented = orient_product_sum_factors(&num);
  // An oriented numerator is a canonical product: the quotient is the
  // evaluated Times, so its sign and the denominator's content merge
  // (`-1/2*(x*(-3 + 4*x))/(2 + y)`, wolframscript-verified).
  let finish = |e: Expr| -> Expr {
    crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e)
  };
  let original_num = num.clone();
  let num = oriented.clone().unwrap_or(num);
  let normalized_num = normalize_numerator_power_signs(&num);
  let unchanged =
    expr_to_string(&normalized_num) == expr_to_string(&original_num);
  let num = normalized_num;
  if combined_terms && let Some(result) = minus_left_outside(&num, &den, order)
  {
    return finish(result);
  }
  let result = canonicalize_quotient_sign(&num, &den, order, false)
    .unwrap_or_else(|| {
      if unchanged {
        expr.clone()
      } else {
        div2(num, den)
      }
    });
  // wolframscript presents Together denominators with their content
  // hoisted: Together[1/(x + x^2 + 4*x^3)] → 1/(x*(1 + x + 4*x^2)),
  // Together[1/(2 + 2*x)] → 1/(2*(1 + x)) (wolframscript-verified;
  // differential fuzzer, seed 12223212876560045487).
  let result = hoist_result_denominator_content(&result);
  // Shared numeric content between numerator and denominator cancels:
  // Together[(4+2x)/(6x)] → (2+x)/(3x), (4+2x)/6 → (2+x)/3
  // (wolframscript-verified; differential fuzzer, seed
  // 1783631489573774000).
  let (rnum, rden) = extract_num_den(&result);
  if matches!(&rden, Expr::Integer(1)) {
    return finish(result);
  }
  if let Some((rn, rd)) = reduce_shared_integer_content(&rnum, &rden) {
    if matches!(&rd, Expr::Integer(1)) {
      return finish(rn);
    }
    // A bare integer over the rest is already in lowest terms; evaluating
    // the quotient gives the canonical `Times[-1, Power[…, -1]]`.
    if matches!(&rn, Expr::Integer(_)) {
      let q = div2(rn, rd);
      return crate::evaluator::evaluate_expr_to_expr(&q).unwrap_or(q);
    }
    return finish(hoist_numerator_content(
      &distribute_unit_negative_numerator(&div2(rn, rd)),
    ));
  }
  finish(hoist_numerator_content(
    &distribute_unit_negative_numerator(&result),
  ))
}

/// The terms of a sum are oriented before they are combined, and the combined
/// denominator is oriented once more. A minus sign the second pass takes back
/// from a denominator stays in front of the quotient:
/// `Together[1/b + d/(c - a*d)]` is `-((-c + a*d - b*d)/(b*(c - a*d)))`.
fn minus_left_outside(
  num: &Expr,
  den: &Expr,
  order: &[String],
) -> Option<Expr> {
  let factors = flatten_times_args(std::slice::from_ref(den));
  if factors.len() < 2 || !is_sum(num) {
    return None;
  }
  let own_order = appearance_order(&div2(Expr::Integer(1), den.clone()));
  let mut opposite = false;
  for factor in &factors {
    if is_sum(factor)
      && !super::reduce::contains_imaginary(factor)
      && !contains_inexact_number(factor)
    {
      let sign = additive_content_sign(factor, &own_order)?;
      if sign < 0 {
        return None;
      }
      opposite ^= additive_content_sign(factor, order)? < 0;
    }
  }
  opposite
    .then(|| neg1(div2(expand_and_combine(&neg1(num.clone())), den.clone())))
}

/// In a product, every bare sum factor is expanded and split into its
/// FactorTerms content and an oriented primitive (the sign of the
/// lex-leading term goes to the content), as wolframscript's Together does:
/// `Together[x (3 - 4 x)/(1 + y)]` → `-((x*(-3 + 4*x))/(1 + y))`,
/// `Together[(1/2 - x) y/z]` → `-1/2*((-1 + 2*x)*y)/z`,
/// `Together[(1 - x)(2 - x)]` → `(-2 + x)*(-1 + x)`. A lone sum is not a
/// product and keeps its form (`Together[(3 - 4 x)/(1 + y)]`), and sums
/// with complex or inexact coefficients are left alone. `None` when nothing
/// changed.
fn orient_product_sum_factors(expr: &Expr) -> Option<Expr> {
  let factors = flatten_times_args(std::slice::from_ref(expr));
  if factors.len() < 2 {
    return None;
  }
  let mut changed = false;
  let mut out: Vec<Expr> = Vec::with_capacity(factors.len() + 1);
  for factor in factors {
    if !is_sum(&factor)
      || super::reduce::contains_imaginary(&factor)
      || contains_inexact_number(&factor)
    {
      out.push(factor);
      continue;
    }
    let expanded = expand_and_combine(&factor);
    let terms = collect_additive_terms(&expanded);
    let mut vars = std::collections::HashSet::new();
    super::simplify::collect_variables(&expanded, &mut vars);
    let Some((n, d, coeffs)) = (terms.len() >= 2 && !vars.is_empty())
      .then(|| super::factor::rational_content(&terms))
      .flatten()
    else {
      out.push(factor);
      continue;
    };
    let primitive = if n == 1 && d == 1 {
      expanded
    } else {
      plus(super::factor::divide_terms_by(&terms, &coeffs, n, d))
    };
    if expr_to_string(&primitive) == expr_to_string(&factor) {
      out.push(factor);
      continue;
    }
    changed = true;
    if n != 1 || d != 1 {
      out.push(if d == 1 {
        Expr::Integer(n)
      } else {
        call("Rational", vec![Expr::Integer(n), Expr::Integer(d)])
      });
    }
    out.push(primitive);
  }
  if !changed {
    return None;
  }
  let product = build_product(out);
  Some(crate::evaluator::evaluate_expr_to_expr(&product).unwrap_or(product))
}

/// A product (two or more factors) with at least one bare sum factor.
fn has_sum_factor(e: &Expr) -> bool {
  let factors = flatten_times_args(std::slice::from_ref(e));
  factors.len() >= 2 && factors.iter().any(is_sum)
}

fn contains_inexact_number(e: &Expr) -> bool {
  match e {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::BinaryOp { left, right, .. } => {
      contains_inexact_number(left) || contains_inexact_number(right)
    }
    Expr::UnaryOp { operand, .. } => contains_inexact_number(operand),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(contains_inexact_number)
    }
    _ => false,
  }
}

/// Orient existing powers of sums without factoring a previously expanded
/// numerator. Odd powers transfer their sign to the surrounding product.
pub(super) fn normalize_numerator_power_signs(num: &Expr) -> Expr {
  let mut changed = false;
  let factors = flatten_times_args(std::slice::from_ref(num))
    .into_iter()
    .map(|factor| {
      if let Some((base, exponent)) = super::expand::sum_power_exponent(&factor)
        && additive_content_sign(&base, &appearance_order(&base)) == Some(-1)
      {
        changed = true;
        let power =
          pow2(expand_and_combine(&neg1(base)), Expr::Integer(exponent));
        if exponent % 2 == 0 {
          power
        } else {
          neg1(power)
        }
      } else {
        factor
      }
    })
    .collect();
  if changed {
    let product = build_product(factors);
    crate::evaluator::evaluate_expr_to_expr(&product).unwrap_or(product)
  } else {
    num.clone()
  }
}

/// A combined quotient presents its numerator with the integer content
/// extracted (FactorTerms sign rule): Together[-4/5 - 2/(5*x)] →
/// (-2*(1 + 2*x))/(5*x) and Together[-2/5 - 2/(5*x)] →
/// (-2*(1 + x))/(5*x). Direct quotient inputs already factor through the
/// cancel path; this covers the sum-combine path
/// (wolframscript-verified).
fn hoist_numerator_content(expr: &Expr) -> Expr {
  let (num, den) = extract_num_den(expr);
  if matches!(&den, Expr::Integer(1)) {
    return expr.clone();
  }
  if !super::simplify::polynomial_like(&num) {
    return expr.clone();
  }
  let terms = collect_additive_terms(&num);
  if terms.len() < 2 {
    return expr.clone();
  }
  let Some((content, content_den, _)) = super::factor::rational_content(&terms)
  else {
    return expr.clone();
  };
  if content_den != 1 || content.abs() <= 1 {
    return expr.clone();
  }
  let divided: Result<Vec<Expr>, _> = terms
    .iter()
    .map(|t| {
      crate::evaluator::evaluate_expr_to_expr(&div2(
        t.clone(),
        Expr::Integer(content),
      ))
    })
    .collect();
  let Ok(divided) = divided else {
    return expr.clone();
  };
  let prim = plus(divided);
  div2(times(vec![Expr::Integer(content), prim]), den)
}

/// A unit-negative numerator coefficient distributes into a single sum
/// factor: Together[(2 + 5*x)/(-2*x)] → (-2 - 5*x)/(2*x) and
/// Together[(2 + 5*x)/(-x)] → (-2 - 5*x)/x, never the scalar-prefactor
/// form -1/2*(2 + 5*x)/x. Larger coefficients stay factored
/// ((3*(2 + 5*x))/(-2*x) → (-3*(2 + 5*x))/(2*x)) and a numerator with
/// several sum factors keeps its prefactor
/// (((1 + x)*(2 + x))/(-2*x) → -1/2*((1 + x)*(2 + x))/x); all
/// wolframscript-verified (differential fuzzer, seed
/// 1067626979549797460).
pub(super) fn distribute_unit_negative_numerator(expr: &Expr) -> Expr {
  let (num, den) = extract_num_den(expr);
  if matches!(&den, Expr::Integer(1)) {
    return expr.clone();
  }
  let factors = flatten_times_args(std::slice::from_ref(&num));
  if factors.len() != 2 {
    return expr.clone();
  }
  let is_sum = |e: &Expr| {
    matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        ..
      }
    ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
  };
  let sum = if matches!(&factors[0], Expr::Integer(-1)) && is_sum(&factors[1]) {
    &factors[1]
  } else if matches!(&factors[1], Expr::Integer(-1)) && is_sum(&factors[0]) {
    &factors[0]
  } else {
    return expr.clone();
  };
  let negated = expand_and_combine(&times2(Expr::Integer(-1), (*sum).clone()));
  div2(negated, den)
}

/// Rewrite every denominator position of a Together result so each bare
/// Plus factor gets its content hoisted (see [`hoist_denominator_content`]).
/// Rewrites Divide right-hand sides and `Power[base, -1]` factors in place,
/// preserving the surrounding quotient shape (e.g. the `-1/2*1/(...)` form
/// produced by the sign canonicalization).
pub(super) fn hoist_result_denominator_content(expr: &Expr) -> Expr {
  // A bare reciprocal of a single factor displays as den^(-1)
  // ((1 + x + x^2)^(-1)), but the reciprocal of a PRODUCT — whether the
  // content hoist created it or it arrived factored — displays as a
  // fraction: Together[1/(2 + 2*x)] → 1/(2*(1 + x)), Together of a
  // fraction canceling to 1/(4*x) → 1/(4*x), never (4*x)^(-1)
  // (wolframscript-verified).
  if let Some(base) = reciprocal_base(expr) {
    let new_den = hoist_denominator_content(base);
    let den = new_den.as_ref().unwrap_or(base);
    if flatten_times_args(std::slice::from_ref(den)).len() >= 2 {
      return div2(Expr::Integer(1), den.clone());
    }
    return expr.clone();
  }
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => match hoist_denominator_content(right) {
      Some(new_den) => div2(*left.clone(), new_den),
      None => expr.clone(),
    },
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => times2(hoist_product_factor(left), hoist_product_factor(right)),
    Expr::FunctionCall { name, args } if name == "Times" => {
      times(args.iter().map(hoist_product_factor).collect())
    }
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(hoist_result_denominator_content(operand)),
    },
    _ => expr.clone(),
  }
}

/// The base of a `Power[base, -1]` reciprocal (either Expr shape).
fn reciprocal_base(e: &Expr) -> Option<&Expr> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(-1)) => Some(left),
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(-1)) =>
    {
      Some(&args[0])
    }
    _ => None,
  }
}

/// Hoist denominator content inside one factor of a product. A reciprocal
/// factor keeps its Power shape (inside a product — e.g. the -1/2*1/(...)
/// sign-canonicalized form — it already renders as 1/(...)).
fn hoist_product_factor(f: &Expr) -> Expr {
  match reciprocal_base(f) {
    Some(base) => match hoist_denominator_content(base) {
      Some(new_base) => pow(new_base, Expr::Integer(-1)),
      None => f.clone(),
    },
    None => hoist_result_denominator_content(f),
  }
}

/// Hoist the content out of a denominator's bare Plus factors: the largest
/// common monomial and the positive integer content move in front of the
/// primitive polynomial, matching wolframscript —
/// `x + x^2 + 4*x^3` → `x*(1 + x + 4*x^2)`, `2 + 2*x` → `2*(1 + x)`,
/// `x^2*y + x*y^2` → `x*y*(x + y)` (all wolframscript-verified). Factors
/// that are already primitive, carry inexact coefficients, or would hoist a
/// negative/rational content are left untouched. Returns None when nothing
/// changed.
fn hoist_denominator_content(den: &Expr) -> Option<Expr> {
  fn contains_inexact(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(_, _) => true,
      Expr::BinaryOp { left, right, .. } => {
        contains_inexact(left) || contains_inexact(right)
      }
      Expr::UnaryOp { operand, .. } => contains_inexact(operand),
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        args.iter().any(contains_inexact)
      }
      _ => false,
    }
  }

  // A sum in canonical FunctionCall-Plus shape, with unary-minus terms
  // rewritten as Times[-1, …] so the monomial hoist sees shared bases in
  // e.g. -x + 2*x^2.
  fn canonical_sum(terms: &[Expr]) -> Expr {
    let rebuilt: Vec<Expr> = terms
      .iter()
      .map(|t| match t {
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } => neg((**operand).clone()),
        other => other.clone(),
      })
      .collect();
    if rebuilt.len() == 1 {
      rebuilt.into_iter().next().unwrap()
    } else {
      plus(rebuilt)
    }
  }

  let factors = flatten_times_args(std::slice::from_ref(den));
  let mut int_content: i128 = 1;
  let mut symbolic: Vec<Expr> = Vec::new();
  let mut changed = false;
  for f in factors {
    if let Expr::Integer(n) = &f {
      int_content = int_content.checked_mul(*n)?;
      continue;
    }
    let terms = collect_additive_terms(&f);
    if terms.len() < 2 || contains_inexact(&f) {
      symbolic.push(f);
      continue;
    }
    // Largest common monomial: x + x^2 → x*(1 + x).
    let normalized = canonical_sum(&terms);
    let hoisted = factor_common_monomial_from_terms(&normalized);
    if expr_to_string(&hoisted) != expr_to_string(&normalized) {
      changed = true;
    }
    // Positive integer content of each residual sum: 2 + 2*x → 2*(1 + x).
    for p in flatten_times_args(std::slice::from_ref(&hoisted)) {
      let pterms = collect_additive_terms(&p);
      if pterms.len() < 2 {
        symbolic.push(p);
        continue;
      }
      match super::factor::factor_terms_numeric(&p, &pterms) {
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          ref left,
          ref right,
        } if matches!(left.as_ref(), Expr::Integer(n) if *n > 1) => {
          if let Expr::Integer(n) = left.as_ref() {
            int_content = int_content.checked_mul(*n)?;
          }
          changed = true;
          symbolic.push(canonical_sum(&collect_additive_terms(right)));
        }
        _ => symbolic.push(canonical_sum(&pterms)),
      }
    }
  }
  if !changed {
    return None;
  }
  crate::functions::math_ast::sort_symbolic_factors(&mut symbolic);
  if int_content != 1 {
    symbolic.insert(0, Expr::Integer(int_content));
  }
  Some(match symbolic.len() {
    0 => Expr::Integer(1),
    1 => symbolic.remove(0),
    _ => build_product(symbolic),
  })
}

/// Cancel the gcd of a sum (or content-wrapped) numerator's integer
/// content with the denominator's integer factor: (4+2x)/(6x) →
/// (2+x)/(3x), (4+2x)/6 → (2+x)/3 (wolframscript Together/Cancel both
/// reduce). Returns None when nothing cancels.
pub(super) fn reduce_shared_integer_content(
  num: &Expr,
  den: &Expr,
) -> Option<(Expr, Expr)> {
  let mut den_factors = flatten_times_args(std::slice::from_ref(den));
  let (den_idx, den_int) =
    den_factors.iter().enumerate().find_map(|(i, f)| match f {
      Expr::Integer(k) if *k > 1 => Some((i, *k)),
      _ => None,
    })?;
  // A content-wrapped numerator (Times[c, …] from an earlier hoist), or a
  // bare integer one (`2/(2*(-1 + 2*x^2))`), cancels its coefficient
  // against the denominator's integer factor.
  let num_factors = flatten_times_args(std::slice::from_ref(num));
  if (num_factors.len() >= 2 || matches!(num, Expr::Integer(_)))
    && let Some(c) = num_factors.iter().find_map(|f| match f {
      Expr::Integer(c) if c.abs() > 1 => Some(*c),
      _ => None,
    })
  {
    let g = gcd_i128(c, den_int);
    if g <= 1 {
      return None;
    }
    let mut new_num_factors: Vec<Expr> = Vec::new();
    let mut used = false;
    for f in num_factors {
      match f {
        Expr::Integer(cf) if cf == c && !used => {
          used = true;
          if c / g != 1 {
            new_num_factors.push(Expr::Integer(c / g));
          }
        }
        // extract_num_den can leave a stray unit factor behind
        Expr::Integer(1) => {}
        other => new_num_factors.push(other),
      }
    }
    let new_num = match new_num_factors.len() {
      0 => Expr::Integer(1),
      1 => new_num_factors.remove(0),
      _ => build_product(new_num_factors),
    };
    if den_int / g == 1 {
      den_factors.remove(den_idx);
    } else {
      den_factors[den_idx] = Expr::Integer(den_int / g);
    }
    let new_den = match den_factors.len() {
      0 => Expr::Integer(1),
      1 => den_factors.remove(0),
      _ => build_product(den_factors),
    };
    return Some((new_num, new_den));
  }
  // A sum numerator divides its integer content termwise.
  let num_terms = collect_additive_terms(num);
  if num_terms.len() < 2 {
    return None;
  }
  let (n, d, _) = super::factor::rational_content(&num_terms)?;
  if d != 1 || n.abs() <= 1 {
    return None;
  }
  let g = gcd_i128(n, den_int);
  if g <= 1 {
    return None;
  }
  let divided: Result<Vec<Expr>, _> = num_terms
    .iter()
    .map(|t| {
      crate::evaluator::evaluate_expr_to_expr(&div2(
        t.clone(),
        Expr::Integer(g),
      ))
    })
    .collect();
  let mut divided = divided.ok()?;
  let new_num = if divided.len() == 1 {
    divided.remove(0)
  } else {
    plus(divided)
  };
  if den_int / g == 1 {
    den_factors.remove(den_idx);
  } else {
    den_factors[den_idx] = Expr::Integer(den_int / g);
  }
  let new_den = match den_factors.len() {
    0 => Expr::Integer(1),
    1 => den_factors.remove(0),
    _ => build_product(den_factors),
  };
  Some((new_num, new_den))
}

/// Extract numerator and denominator from an expression.
/// Handles BinaryOp::Divide, Rational, Power[..., -1], and
/// Times[..., Power[..., -1]] forms.
pub fn extract_num_den(expr: &Expr) -> (Expr, Expr) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => (*left.clone(), *right.clone()),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      (args[0].clone(), args[1].clone())
    }
    // Power[base, -n] => 1/base^n (FunctionCall form) — handles integer and rational exponents
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let Some(flipped) = quotient_base_flip(&args[0], &args[1]) {
        return flipped;
      }
      if let Some(split) = split_integer_offset_exponent(&args[0], &args[1]) {
        return split;
      }
      if let Some(pos_exp) = get_negative_exponent(&args[1]) {
        if matches!(&pos_exp, Expr::Integer(1)) {
          (Expr::Integer(1), args[0].clone())
        } else {
          (Expr::Integer(1), pow(args[0].clone(), pos_exp))
        }
      } else {
        (expr.clone(), Expr::Integer(1))
      }
    }
    // Times[factors...] — split into numerator factors and denominator factors
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      // Flatten nested Times first
      let flat_args = flatten_times_args(args);
      let mut num_factors = Vec::new();
      let mut den_factors = Vec::new();
      for arg in &flat_args {
        match arg {
          Expr::FunctionCall {
            name: pname,
            args: pargs,
          } if pname == "Power" && pargs.len() == 2 => {
            if let Some((fnum, fden)) = quotient_base_flip(&pargs[0], &pargs[1])
              .or_else(|| split_integer_offset_exponent(&pargs[0], &pargs[1]))
            {
              num_factors.push(fnum);
              den_factors.push(fden);
            } else if let Some(pos_exp) = get_negative_exponent(&pargs[1]) {
              if matches!(&pos_exp, Expr::Integer(1)) {
                den_factors.push(pargs[0].clone());
              } else {
                den_factors.push(pow(pargs[0].clone(), pos_exp));
              }
            } else {
              // Power[fraction, n] → split base into num/den.
              let (base_num, base_den) =
                power_base_num_den(&pargs[0], &pargs[1]);
              if matches!(&base_den, Expr::Integer(1)) {
                num_factors.push(arg.clone());
              } else {
                num_factors.push(pow(base_num, pargs[1].clone()));
                den_factors.push(pow(base_den, pargs[1].clone()));
              }
            }
          }
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } => {
            if let Some((fnum, fden)) = quotient_base_flip(left, right)
              .or_else(|| split_integer_offset_exponent(left, right))
            {
              num_factors.push(fnum);
              den_factors.push(fden);
            } else if let Some(pos_exp) = get_negative_exponent(right) {
              if matches!(&pos_exp, Expr::Integer(1)) {
                den_factors.push(*left.clone());
              } else {
                den_factors.push(pow(*left.clone(), pos_exp));
              }
            } else {
              // Power[fraction, n] → split base into num/den.
              let (base_num, base_den) = power_base_num_den(left, right);
              if matches!(&base_den, Expr::Integer(1)) {
                num_factors.push(arg.clone());
              } else {
                num_factors.push(pow2(base_num, *right.clone()));
                den_factors.push(pow2(base_den, *right.clone()));
              }
            }
          }
          // BinaryOp::Divide inside Times: split into num/den
          Expr::BinaryOp {
            op: BinaryOperator::Divide,
            left,
            right,
          } => {
            num_factors.push(*left.clone());
            den_factors.push(*right.clone());
          }
          // Rational[n,d] inside Times: split numerator n and denominator d
          Expr::FunctionCall {
            name: rname,
            args: rargs,
          } if rname == "Rational" && rargs.len() == 2 => {
            // Denominator is always positive after make_rational normalization
            num_factors.push(rargs[0].clone());
            den_factors.push(rargs[1].clone());
          }
          _ => num_factors.push(arg.clone()),
        }
      }
      if den_factors.is_empty() {
        (expr.clone(), Expr::Integer(1))
      } else {
        let num = build_product(num_factors);
        let den = build_product(den_factors);
        (num, den)
      }
    }
    // BinaryOp::Power — handle negative exponents and Power[fraction, n]
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Some(flipped) = quotient_base_flip(left, right) {
        return flipped;
      }
      if let Some(split) = split_integer_offset_exponent(left, right) {
        return split;
      }
      if let Some(pos_exp) = get_negative_exponent(right) {
        if matches!(&pos_exp, Expr::Integer(1)) {
          (Expr::Integer(1), *left.clone())
        } else {
          (Expr::Integer(1), pow2(*left.clone(), pos_exp))
        }
      } else {
        // Power[num/den, n] → (num^n, den^n)
        let (base_num, base_den) = power_base_num_den(left, right);
        if matches!(&base_den, Expr::Integer(1)) {
          (expr.clone(), Expr::Integer(1))
        } else {
          let num = pow2(base_num, *right.clone());
          let den = pow2(base_den, *right.clone());
          (num, den)
        }
      }
    }
    // BinaryOp::Times — split into numerator and denominator factors
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      // Flatten into a Times FunctionCall and recurse
      let flat = times(vec![*left.clone(), *right.clone()]);
      extract_num_den(&flat)
    }
    // UnaryOp::Minus — negate the numerator
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (num, den) = extract_num_den(operand);
      (negate_expr(&num), den)
    }
    _ => (expr.clone(), Expr::Integer(1)),
  }
}

/// The numerator and denominator of the base of `base^exp` that the power
/// is split over. A radical of a quotient with a symbolic denominator stays
/// whole, as in Wolfram: `Cancel[Sqrt[m/h]]` is itself, while
/// `Cancel[(m/2)^(1/4)]` is `m^(1/4)/2^(1/4)` and an integer power always
/// splits.
fn power_base_num_den(base: &Expr, exp: &Expr) -> (Expr, Expr) {
  let (num, den) = extract_num_den(base);
  if matches!(exp, Expr::Integer(_))
    || crate::functions::predicate_ast::is_numeric_q(&den)
  {
    (num, den)
  } else {
    (base.clone(), Expr::Integer(1))
  }
}

/// Flatten nested Times args: Times[a, Times[b, c]] → [a, b, c]
pub fn flatten_times_args(args: &[Expr]) -> Vec<Expr> {
  let mut flat = Vec::new();
  for arg in args {
    match arg {
      Expr::FunctionCall { name, args: inner } if name == "Times" => {
        flat.extend(flatten_times_args(inner));
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        flat.extend(flatten_times_args(&[*left.clone(), *right.clone()]));
      }
      _ => flat.push(arg.clone()),
    }
  }
  flat
}

thread_local! {
  /// Set while [`together_expr`] combines the terms of a sum; see
  /// [`split_integer_offset_exponent`].
  static SPLIT_OFFSET_EXPONENTS: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
  /// Set while a user-level `Together[…]` runs. The solvers that call
  /// [`together_expr`] to clear denominators keep `2^(-2 + x)` whole, which
  /// is what makes `Solve[2^x/12 == 5, x]` read `x == 2 + Log[15]/Log[2]`.
  static ALLOW_SPLIT_OFFSET_EXPONENTS: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// Restores [`ALLOW_SPLIT_OFFSET_EXPONENTS`] when `Together[…]` returns.
struct AllowSplitGuard(bool);

impl Drop for AllowSplitGuard {
  fn drop(&mut self) {
    ALLOW_SPLIT_OFFSET_EXPONENTS.with(|f| f.set(self.0));
  }
}

/// Restores [`SPLIT_OFFSET_EXPONENTS`] when a sum's combination finishes.
struct SplitOffsetGuard(bool);

impl Drop for SplitOffsetGuard {
  fn drop(&mut self) {
    SPLIT_OFFSET_EXPONENTS.with(|f| f.set(self.0));
  }
}

/// `b^(p - q)`, an exponent sum with negative terms `-q`, as the fraction
/// `b^p/b^q`, the way wolframscript's `Together` reads it: `c^(-1 + n)` is
/// `c^n/c`, `E^(2 - x)` is `E^2/E^x`, `E^(x - y)` is `E^x/E^y`, so
/// `Together[5 c^(-1 + n) + d]` comes over the denominator `c`.
fn split_integer_offset_exponent(
  base: &Expr,
  exp: &Expr,
) -> Option<(Expr, Expr)> {
  // Only while the terms of a sum are put over one denominator: a lone
  // power or product keeps its exponent (`Together[x^(-1 + a)]` is itself)
  if !SPLIT_OFFSET_EXPONENTS.with(std::cell::Cell::get) {
    return None;
  }
  exponent_sum_as_fraction(base, exp)
}

/// `b^(p - q)` as `(b^p, b^q)`, for an exponent that is a sum with terms of
/// either sign.
pub(crate) fn exponent_sum_as_fraction(
  base: &Expr,
  exp: &Expr,
) -> Option<(Expr, Expr)> {
  let terms: Vec<Expr> = match exp {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![*left.clone(), *right.clone()],
    _ => return None,
  };
  // A term with a negative literal coefficient, as its negation.
  let negative_literal = |e: Option<&Expr>| match e {
    Some(Expr::Integer(k)) => *k < 0,
    Some(Expr::FunctionCall { name, args }) if name == "Rational" => {
      matches!(args.first(), Some(Expr::Integer(k)) if *k < 0)
    }
    _ => false,
  };
  let negated = |t: &Expr| -> Option<Expr> {
    let negative = match t {
      Expr::FunctionCall { name, args } if name == "Times" => {
        negative_literal(args.first())
      }
      other => negative_literal(Some(other)),
    };
    negative.then(|| {
      let flipped = times(vec![Expr::Integer(-1), t.clone()]);
      crate::evaluator::evaluate_expr_to_expr(&flipped).unwrap_or(flipped)
    })
  };
  let mut positive = Vec::new();
  let mut negative = Vec::new();
  for t in terms {
    match negated(&t) {
      Some(n) => negative.push(n),
      None => positive.push(t),
    }
  }
  if positive.is_empty() || negative.is_empty() {
    return None;
  }
  let join = |ts: Vec<Expr>| {
    if ts.len() == 1 {
      ts.into_iter().next().unwrap()
    } else {
      call("Plus", ts)
    }
  };
  let den_exp = join(negative);
  let den = if matches!(den_exp, Expr::Integer(1)) {
    base.clone()
  } else {
    pow(base.clone(), den_exp)
  };
  Some((pow(base.clone(), join(positive)), den))
}

/// Check if an expression is a negative integer and return its absolute
/// value, exactly (an exponent like `-2^63` or `-10^20` must not wrap).
fn get_negative_integer(expr: &Expr) -> Option<Expr> {
  use num_traits::Signed;
  let magnitude = |n: &Expr| match n {
    Expr::Integer(n) => Some(crate::functions::math_ast::bigint_to_expr(
      -BigInt::from(*n),
    )),
    Expr::BigInteger(n) => {
      Some(crate::functions::math_ast::bigint_to_expr(-n.clone()))
    }
    _ => None,
  };
  match expr {
    Expr::Integer(n) if *n < 0 => magnitude(expr),
    Expr::BigInteger(n) if n.is_negative() => magnitude(expr),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => match operand.as_ref() {
      Expr::Integer(n) if *n > 0 => Some(operand.as_ref().clone()),
      Expr::BigInteger(n) if n.is_positive() => Some(operand.as_ref().clone()),
      _ => None,
    },
    _ => None,
  }
}

/// Check if an expression is a negative exponent (integer or rational)
/// and return the negated (positive) exponent.
fn get_negative_exponent(expr: &Expr) -> Option<Expr> {
  // Try integer first
  if let Some(neg) = get_negative_integer(expr) {
    return Some(neg);
  }
  // Try Rational[-n, d]
  if let Expr::FunctionCall { name, args } = expr
    && name == "Rational"
    && args.len() == 2
    && let Expr::Integer(n) = &args[0]
    && *n < 0
  {
    return Some(call("Rational", vec![Expr::Integer(-*n), args[1].clone()]));
  }
  // Try Times[-1, Rational[p, q]] → negative rational
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
    && args.len() == 2
    && matches!(&args[0], Expr::Integer(-1))
    && let Expr::FunctionCall { name: rn, args: ra } = &args[1]
    && rn == "Rational"
    && ra.len() == 2
    && let Expr::Integer(n) = &ra[0]
    && *n > 0
  {
    return Some(call("Rational", vec![Expr::Integer(*n), ra[1].clone()]));
  }
  // A *symbolic* negative exponent is a denominator too, exactly as for
  // Denominator: `E^(-t)` is `1/E^t`, so Together[E^(-t) + E^t] combines to
  // `(1 + E^(2*t))/E^t` (wolframscript-verified).
  symbolic_negative_exponent(expr)
}

/// The positive counterpart of a *symbolic* negative exponent — `-t` → `t`,
/// `-2*t` → `2*t`. Kept apart from the numeric cases above because a
/// symbolic exponent over a quotient base flips the quotient (see
/// [`quotient_base_flip`]) where a numeric one keeps its older, narrower
/// handling.
fn symbolic_negative_exponent(expr: &Expr) -> Option<Expr> {
  if matches!(expr, Expr::Integer(_) | Expr::Real(_))
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "Rational")
  {
    return None;
  }
  crate::functions::math_ast::complex::negate_if_negative(expr)
}

/// `(p/q)^(-a)` as the quotient `q^a/p^a`. Only a symbolic negative
/// exponent is flipped: a numeric one keeps the narrower handling the
/// surrounding code has always had (`(1/2)^-2` stays `1/(1/2)^2`).
fn quotient_base_flip(base: &Expr, exp: &Expr) -> Option<(Expr, Expr)> {
  let positive = symbolic_negative_exponent(exp)?;
  let (base_num, base_den) = extract_num_den(base);
  if matches!(&base_den, Expr::Integer(1)) {
    return None;
  }
  let raise = |b: &Expr| {
    if matches!(b, Expr::Integer(1)) {
      Expr::Integer(1)
    } else {
      pow(b.clone(), positive.clone())
    }
  };
  Some((raise(&base_den), raise(&base_num)))
}

/// Negate an expression
pub(super) fn negate_expr(expr: &Expr) -> Expr {
  match expr {
    Expr::Integer(n) => Expr::Integer(-n),
    Expr::Real(f) => Expr::Real(-f),
    // Rational[a, b] is stored as a FunctionCall — negate the numerator
    // so `-Rational[-49, 8]` collapses to `Rational[49, 8]` rather than
    // surfacing a stale `Minus` wrapper that displays as `--49/8`.
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let Expr::Integer(num) = &args[0] {
        return call("Rational", vec![Expr::Integer(-num), args[1].clone()]);
      }
      neg1(expr.clone())
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => *operand.clone(),
    _ => neg1(expr.clone()),
  }
}

/// The sign a quotient canonicalization reads off an additive expression:
/// that of its lexicographically leading term, the variables ranked by
/// `order` (see `appearance_order`). So
/// `Together[x/(b - a*c)]` keeps its denominator, while `a/(b - a*c)` is
/// `-(a/(-b + a*c))`. None when a coefficient is non-rational.
fn additive_content_sign(expr: &Expr, order: &[String]) -> Option<i128> {
  super::factor::rational_content_with_priority(
    &collect_additive_terms(expr),
    order,
  )
  .map(|(n, _, _)| if n < 0 { -1 } else { 1 })
}

/// Whether the leading term of a sum has a real coefficient: negating the
/// imaginary terms leaves its sign as it is.
fn leads_with_real(expr: &Expr, order: &[String]) -> bool {
  let terms = collect_additive_terms(expr);
  let sign = |terms: &[Expr]| {
    super::factor::rational_content_with_priority(terms, order)
      .map(|(n, _, _)| n < 0)
  };
  let conjugate: Vec<Expr> = terms
    .iter()
    .map(|t| {
      if super::reduce::contains_imaginary(t) {
        expand_and_combine(&neg1(t.clone()))
      } else {
        t.clone()
      }
    })
    .collect();
  let given = sign(&terms);
  given.is_some() && given == sign(&conjugate)
}

/// The variables (and other nonnumeric factors) of `expr` in the order they
/// first appear, as `Variables` lists them. The factors of a product stand in
/// canonical order, those of its denominator as reciprocals: the denominator
/// of `y/(x - y)` comes before the numerator, that of `x/(a - x*y)` after it.
pub(super) fn appearance_order(expr: &Expr) -> Vec<String> {
  use crate::functions::list_helpers_ast::{canonical_cmp, stable_sort_by};
  fn factors_of(e: &Expr, inverted: bool, out: &mut Vec<Expr>) {
    match e {
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        factors_of(left, inverted, out);
        factors_of(right, !inverted, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        factors_of(left, inverted, out);
        factors_of(right, inverted, out);
      }
      Expr::FunctionCall { name, args } if name == "Times" => {
        for arg in args {
          factors_of(arg, inverted, out);
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => factors_of(operand, inverted, out),
      _ if inverted => {
        out.push(match super::expand::sum_power_exponent(e) {
          Some((base, exponent)) => pow2(base, Expr::Integer(-exponent)),
          None => pow2(e.clone(), Expr::Integer(-1)),
        });
      }
      _ => out.push(e.clone()),
    }
  }
  fn visit(e: &Expr, out: &mut Vec<String>) {
    let terms = collect_additive_terms(e);
    if terms.len() > 1 {
      for term in &terms {
        visit(term, out);
      }
      return;
    }
    let mut factors = Vec::new();
    factors_of(e, false, &mut factors);
    stable_sort_by(&mut factors, canonical_cmp);
    for factor in &factors {
      let base = match factor {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          ..
        } => left.as_ref(),
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          &args[0]
        }
        other => other,
      };
      if collect_additive_terms(base).len() > 1
        || flatten_times_args(std::slice::from_ref(base)).len() > 1
      {
        visit(base, out);
      } else if !crate::functions::predicate_ast::is_numeric_q(base) {
        let key = expr_to_string(base);
        if !out.contains(&key) {
          out.push(key);
        }
      }
    }
  }
  let mut out = Vec::new();
  visit(expr, &mut out);
  out
}

/// wolframscript canonicalizes the sign of evaluated quotients: every
/// variable-bearing sum factor of the denominator gets a positive content
/// sign — Together[x/((1-x)*(2+x))] → -(x/((-1+x)*(2+x))), including Power
/// bases (Together[1/(1-x) + 1/(1-x)^2] → (2-x)/(-1+x)^2) — and the
/// numerator absorbs the accumulated sign. A numerator of literal 1 cannot
/// absorb an odd flip: Cancel[2/(2-2x)] stays (1-x)^(-1).
///
/// With `require_negative_numerator` (Simplify's weaker rule) the flip only
/// happens when the numerator is constant or its own content sign is
/// negative: Simplify[(-1-5x)/(3-x)] → (1+5x)/(-3+x) and Simplify[3/(1-x)]
/// → -3/(-1+x), but Simplify[(1+x)/(1-x)] keeps its form.
///
/// `order` ranks the variables: those of the expression that was combined
/// (see `appearance_order`).
///
/// Returns None when nothing changes.
pub(super) fn canonicalize_quotient_sign(
  num: &Expr,
  den: &Expr,
  order: &[String],
  require_negative_numerator: bool,
) -> Option<Expr> {
  // Slot-bearing quotients (e.g. the Möbius inverse (-b + #1*d)/(a - #1*c)
  // built by InverseFunction) keep the form their construction produced.
  fn contains_slot(e: &Expr) -> bool {
    match e {
      Expr::Slot(_) | Expr::SlotSequence(_) => true,
      Expr::FunctionCall { args, .. } => args.iter().any(contains_slot),
      Expr::List(items) => items.iter().any(contains_slot),
      Expr::BinaryOp { left, right, .. } => {
        contains_slot(left) || contains_slot(right)
      }
      Expr::UnaryOp { operand, .. } => contains_slot(operand),
      _ => false,
    }
  }
  if contains_slot(num) || contains_slot(den) {
    return None;
  }
  let negate =
    |e: &Expr| expand_and_combine(&times2(Expr::Integer(-1), e.clone()));

  let factors = flatten_times_args(std::slice::from_ref(den));
  // Together/Cancel split powered PRODUCT factors so numeric content can
  // hoist through the power: x/(-2+2x)^2 has den (2*(-1+x))^2 → 4,
  // (-1+x)^2 (wolframscript: x/(4*(-1+x)^2)); an odd power of a negative
  // numeric ((-2)^3 → -8) feeds the numeric flip below.
  let mut presplit_changed = false;
  let factors = if require_negative_numerator {
    factors
  } else {
    let mut split: Vec<Expr> = Vec::new();
    for f in factors {
      let (b, e) = match &f {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => {
          if let Expr::Integer(e) = right.as_ref() {
            ((**left).clone(), *e)
          } else {
            split.push(f);
            continue;
          }
        }
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          if let Expr::Integer(e) = &args[1] {
            (args[0].clone(), *e)
          } else {
            split.push(f);
            continue;
          }
        }
        _ => {
          split.push(f);
          continue;
        }
      };
      let subs = flatten_times_args(std::slice::from_ref(&b));
      if subs.len() < 2 || !(1..=40).contains(&e) {
        split.push(f);
        continue;
      }
      presplit_changed = true;
      for sub in subs {
        match &sub {
          Expr::Integer(n) => match n.checked_pow(e as u32) {
            Some(p) => split.push(Expr::Integer(p)),
            None => split.push(pow2(sub.clone(), Expr::Integer(e))),
          },
          _ => {
            if e == 1 {
              split.push(sub);
            } else {
              split.push(pow2(sub, Expr::Integer(e)));
            }
          }
        }
      }
    }
    split
  };
  // Several symbolic factors rank the variables by themselves:
  // `a/(b - a*c)` flips its denominator, `a/((b - a*c)*x)` does not, and
  // `z/(c*(b - a*c))` does.
  let several_factors = factors
    .iter()
    .filter(|f| !crate::functions::predicate_ast::is_numeric_q(f))
    .count()
    > 1;
  let own_order;
  let order = if several_factors && !require_negative_numerator {
    own_order = appearance_order(&div2(Expr::Integer(1), den.clone()));
    &own_order
  } else {
    order
  };
  let mut sign: i128 = 1;
  let mut flipped_any = false;
  // Structural denominator change without a sign flip (Together/Cancel
  // content hoist: x/(5+5x) → x/(5*(1+x))).
  let mut den_changed = presplit_changed;
  let mut any_flipped_content_one = false;
  // Positive magnitude of numeric denominator factors whose sign was
  // absorbed (Together pre-factors 2 - 2x into -2*(-1 + x); the -2 must
  // not stay in the denominator).
  let mut numeric_flip_content: i128 = 1;
  let mut new_factors: Vec<Expr> = Vec::new();
  for f in &factors {
    // A negative numeric factor flips outright: Together[(3-5x)/(2-2x)]
    // is (-3+5x)/(2*(-1+x)) in wolframscript, never (3-5x)/(-2*(-1+x)).
    // The Simplify caller (require_negative_numerator) keeps its own
    // decoded rules and is left untouched.
    if !require_negative_numerator
      && let Expr::Integer(n) = f
      && *n < 0
    {
      sign = -sign;
      flipped_any = true;
      numeric_flip_content = numeric_flip_content.saturating_mul(-n);
      if *n != -1 {
        new_factors.push(Expr::Integer(-n));
      }
      continue;
    }
    let (base, exp) = match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        if let Expr::Integer(e) = right.as_ref() {
          ((**left).clone(), *e)
        } else {
          new_factors.push(f.clone());
          continue;
        }
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        if let Expr::Integer(e) = &args[1] {
          (args[0].clone(), *e)
        } else {
          new_factors.push(f.clone());
          continue;
        }
      }
      other => (other.clone(), 1),
    };
    // Complex-coefficient sums are only flipped for a real leading
    // coefficient, and never by Simplify: rational_content would read
    // `1 - I*x` as negative content (the -I coefficient), but wolframscript
    // keeps Simplify[1/(1-I x) + 1/(1+I x)] → 2/(1+x^2).
    let flippable_sum = collect_additive_terms(&base).len() >= 2
      && (!super::reduce::contains_imaginary(&base)
        || !require_negative_numerator && leads_with_real(&base, order))
      && {
        let mut vars = std::collections::HashSet::new();
        super::simplify::collect_variables(&base, &mut vars);
        !vars.is_empty()
      };
    if flippable_sum && additive_content_sign(&base, order) == Some(-1) {
      flipped_any = true;
      if exp % 2 != 0 {
        sign = -sign;
      }
      let base_content =
        super::factor::rational_content(&collect_additive_terms(&base))
          .map_or((1, 1), |(n, d, _)| (n.abs(), d));
      if base_content == (1, 1) {
        any_flipped_content_one = true;
      }
      let mut neg_base = negate(&base);
      // A flipped denominator factor leaves its integer content behind as
      // a plain numeric factor, raised to the factor's power (term-wise
      // division; the whole-sum quotient would stay an unreduced Divide):
      // Simplify[(2-x)/(5-5x)] → (-2+x)/(5*(-1+x)), Cancel[x/(2-2x)] →
      // -1/2*x/(-1+x), Cancel[x/(2-2x)^2] → x/(4*(-1+x)^2); all
      // wolframscript-verified.
      if base_content.1 == 1
        && base_content.0 > 1
        && exp >= 1
        && let Ok(exp_u32) = u32::try_from(exp)
        && let Some(content_pow) = base_content.0.checked_pow(exp_u32)
      {
        let divided: Result<Vec<Expr>, _> = collect_additive_terms(&neg_base)
          .iter()
          .map(|t| {
            crate::evaluator::evaluate_expr_to_expr(&div2(
              t.clone(),
              Expr::Integer(base_content.0),
            ))
          })
          .collect();
        if let Ok(terms) = divided {
          neg_base = plus(terms);
          new_factors.push(Expr::Integer(content_pow));
        }
      }
      new_factors.push(if exp == 1 {
        neg_base
      } else {
        pow2(neg_base, Expr::Integer(exp))
      });
    } else if !require_negative_numerator
      && flippable_sum
      && (1..=40).contains(&exp)
      && let Some((n, 1, _)) =
        super::factor::rational_content(&collect_additive_terms(&base))
      && n > 1
      && let Some(content_pow) = n.checked_pow(exp as u32)
    {
      // Positive-content hoist without a flip: Together/Cancel display
      // x/(5+5x) as x/(5*(1+x)) (wolframscript-verified, incl. powers
      // and multivariate sums: (2+x*y)/(4+4x*y) → (2+x*y)/(4*(1+x*y))).
      let divided: Result<Vec<Expr>, _> = collect_additive_terms(&base)
        .iter()
        .map(|t| {
          crate::evaluator::evaluate_expr_to_expr(&div2(
            t.clone(),
            Expr::Integer(n),
          ))
        })
        .collect();
      match divided {
        Ok(terms) => {
          den_changed = true;
          let prim = plus(terms);
          new_factors.push(Expr::Integer(content_pow));
          new_factors.push(if exp == 1 {
            prim
          } else {
            pow2(prim, Expr::Integer(exp))
          });
        }
        Err(_) => new_factors.push(f.clone()),
      }
    } else {
      new_factors.push(f.clone());
    }
  }
  if !flipped_any {
    // Cancel and Together fold a bare unit-negative reciprocal into its
    // base: -1/(1+x) → (-1-x)^(-1) and -1/(-1+x) → (1-x)^(-1). (Simplify
    // keeps -(1+x)^(-1), so this is gated to the non-Simplify callers.)
    // Only fires when the numerator is exactly -1 and the denominator is a
    // single sum: a product denominator keeps a rational coefficient
    // (-1/(2+2x) → -1/2*1/(1+x)), and a negative-content sum was already
    // handled by the flip above.
    let den_is_bare_sum = matches!(
      den,
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        ..
      }
    ) || matches!(den, Expr::FunctionCall { name, .. } if name == "Plus");
    if !require_negative_numerator
      && matches!(num, Expr::Integer(-1))
      && den_is_bare_sum
    {
      return Some(pow2(negate(den), Expr::Integer(-1)));
    }
    // No sign flip, but the denominator's structure changed (content
    // hoist / powered-product split): rebuild the quotient.
    if den_changed {
      let new_den = if new_factors.len() == 1 {
        new_factors.remove(0)
      } else {
        crate::functions::math_ast::sort_symbolic_factors(&mut new_factors);
        build_product(new_factors)
      };
      return Some(div2(num.clone(), new_den));
    }
    return None;
  }
  // A flipped numeric content with a numerator that can't absorb the sign
  // termwise becomes a rational prefactor, with the content leaving the
  // denominator: Together[1/(2-2x)] → -1/2*1/(-1+x) and
  // Together[x/(6-3x)] → -1/3*x/(-2+x), matching wolframscript.
  let prefactor_form =
    |num_factor: Option<Expr>, factors: &[Expr], content: i128| -> Expr {
      let rest: Vec<Expr> = factors
        .iter()
        .filter(|f| !matches!(f, Expr::Integer(n) if *n == content))
        .cloned()
        .collect();
      let rest_den = if rest.len() == 1 {
        rest.into_iter().next().unwrap()
      } else {
        build_product(rest)
      };
      let mut parts: Vec<Expr> =
        vec![crate::functions::math_ast::make_rational(-1, content)];
      if let Some(nf) = num_factor {
        parts.push(nf);
      }
      parts.push(pow2(rest_den, Expr::Integer(-1)));
      times(parts)
    };
  if sign < 0
    && matches!(num, Expr::Integer(1))
    && !(several_factors
      && !require_negative_numerator
      && numeric_flip_content == 1)
  {
    if numeric_flip_content > 1 {
      return Some(prefactor_form(None, &new_factors, numeric_flip_content));
    }
    return None;
  }
  if require_negative_numerator {
    let constant_num = {
      let mut vars = std::collections::HashSet::new();
      super::simplify::collect_variables(num, &mut vars);
      vars.is_empty()
    };
    // The numerator must be able to absorb the flip: a constant, a sum
    // whose every term is nonpositive, or — for a mixed-sign numerator
    // with a negative leading coefficient — only when the flip is
    // "free": the flipped denominator factor has integer content 1, or
    // the numerator carries a bare unit-negative monomial (-x) whose
    // sign disappears. Simplify[(2-x)/(1-x)] → (-2+x)/(-1+x) and
    // Simplify[(2-x)/(5-5x)] → (-2+x)/(5*(-1+x)) flip, but
    // Simplify[(5-4x-3x^2)/(5-5x)] and Simplify[(5-4x)/(5-5x)] keep
    // their form (differential fuzzer, seed 1783537668073123846; all
    // wolframscript-verified).
    let num_terms = collect_additive_terms(num);
    let all_nonpositive_num = num_terms.iter().all(|t| {
      super::factor::rational_content(std::slice::from_ref(t))
        .is_some_and(|(n, _, _)| n <= 0)
    });
    let mixed_leading_neg = additive_content_sign(num, order) == Some(-1);
    let has_unit_neg_term = num_terms.iter().any(|t| {
      let mut vars = std::collections::HashSet::new();
      super::simplify::collect_variables(t, &mut vars);
      !vars.is_empty()
        && super::factor::rational_content(std::slice::from_ref(t))
          .is_some_and(|(_, _, coeffs)| coeffs.first() == Some(&(-1, 1)))
    });
    let mixed_flip_is_free =
      mixed_leading_neg && (any_flipped_content_one || has_unit_neg_term);
    if sign >= 0
      || (!constant_num && !all_nonpositive_num && !mixed_flip_is_free)
    {
      return None;
    }
  }

  let new_den = if new_factors.len() == 1 {
    new_factors.remove(0)
  } else {
    crate::functions::math_ast::sort_symbolic_factors(&mut new_factors);
    build_product(new_factors)
  };

  let factored_with_sum = has_sum_factor(num);
  let new_num = if sign >= 0 {
    num.clone()
  } else if !require_negative_numerator
    && factored_with_sum
    && additive_content_sign(num, order) == Some(-1)
  {
    // A product numerator with a sum factor absorbs the flip in its
    // coefficient instead of being expanded:
    // Together[x (3 - 4 x)/(y (1 - y))] → (x*(-3 + 4*x))/((-1 + y)*y)
    // (wolframscript-verified).
    let product = times2(Expr::Integer(-1), num.clone());
    crate::evaluator::evaluate_expr_to_expr(&product).unwrap_or(product)
  } else if collect_additive_terms(num).len() >= 2
    || matches!(num, Expr::Integer(_) | Expr::Real(_) | Expr::UnaryOp { .. })
    || matches!(num, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2)
    || additive_content_sign(num, order) == Some(-1)
  {
    negate(num)
  } else {
    // A monomial numerator with an integer coefficient absorbs the flip
    // into that coefficient, and any numeric denominator content stays
    // put: Together[(5*x)/(1-5*x)] → (-5*x)/(-1+5*x) and
    // Together[(3*x)/(2-2*x)] → (-3*x)/(2*(-1+x)), matching
    // wolframscript (differential fuzzer, seed 8887).
    let num_factors = flatten_times_args(std::slice::from_ref(num));
    if num_factors
      .iter()
      .any(|f| matches!(f, Expr::Integer(n) if n.abs() > 1))
    {
      // Negate the integer factor in place — expanding the negation
      // would distribute over Plus factors, but wolframscript keeps
      // Together[(5*(1+x))/((1-x)*(2+x))] → (-5*(1+x))/((-1+x)*(2+x)).
      let mut negated = false;
      let neg_factors: Vec<Expr> = num_factors
        .iter()
        .map(|f| match f {
          Expr::Integer(n) if !negated && n.abs() > 1 => {
            negated = true;
            Expr::Integer(-n)
          }
          other => other.clone(),
        })
        .collect();
      return Some(div2(build_product(neg_factors), new_den));
    }
    // A unit monomial can't absorb the flip. With flipped numeric
    // content, the sign and content become a rational prefactor
    // (-1/3*x/(-2+x)); remaining numeric denominator content hoists the
    // same way (Together[(x/2)/(1-x)] → -1/2*x/(-1+x)); only a
    // content-free denominator pulls the sign out of the whole
    // quotient: -(x/((-1+x)*(2+x))) and -((x*y)/(-1+x)).
    if numeric_flip_content > 1 {
      let factors = flatten_times_args(std::slice::from_ref(&new_den));
      return Some(prefactor_form(
        Some(num.clone()),
        &factors,
        numeric_flip_content,
      ));
    }
    let den_factors = flatten_times_args(std::slice::from_ref(&new_den));
    if let Some(k) = den_factors.iter().find_map(|f| match f {
      Expr::Integer(n) if *n > 1 => Some(*n),
      _ => None,
    }) {
      let stripped: Vec<Expr> = num_factors
        .iter()
        .filter(|f| !matches!(f, Expr::Integer(1)))
        .cloned()
        .collect();
      let num_clean = if stripped.is_empty() {
        Expr::Integer(1)
      } else if stripped.len() == 1 {
        stripped.into_iter().next().unwrap()
      } else {
        build_product(stripped)
      };
      return Some(prefactor_form(Some(num_clean), &den_factors, k));
    }
    return Some(neg1(div2(num.clone(), new_den)));
  };
  // A numerator flipped to exactly 1 displays as a reciprocal power:
  // Simplify[-1/(1-x)] → (-1+x)^(-1). A product denominator stays a
  // quotient (1/(2*(-1+2*x)), never (2*(-1+2*x))^(-1)) — the numeric
  // content must show as a rational coefficient, so exclude a Times
  // denominator in either representation (BinaryOp or FunctionCall).
  let den_is_product = matches!(
    &new_den,
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    }
  ) || matches!(&new_den, Expr::FunctionCall { name, .. } if name == "Times");
  if matches!(&new_num, Expr::Integer(1)) && !den_is_product {
    return Some(pow2(new_den, Expr::Integer(-1)));
  }
  Some(div2(new_num, new_den))
}

/// Wolfram's Simplify pulls a `-1` out in front of a quotient when the
/// numerator's content sign is negative (its highest-degree coefficient
/// for a univariate sum): Simplify[(-2-3x)/(4x+3x²)] →
/// -((2+3x)/(4x+3x²)) and Simplify[(1-5x-3x²-x³)/(-1-2x+4x²)] →
/// -((-1+5x+3x²+x³)/(-1-2x+4x²)). An entirely-nonpositive denominator
/// flips too — Simplify[(2+3x)/(-4x-3x²)] → -((2+3x)/(4x+3x²)) — while
/// a mixed-sign denominator like 1-x stays put (Simplify[x/(1-x)] keeps
/// its form; that case is canonicalize_quotient_sign's). Two flips
/// cancel. Returns None when nothing changes.
pub(super) fn extract_quotient_minus(num: &Expr, den: &Expr) -> Option<Expr> {
  let negate =
    |e: &Expr| expand_and_combine(&times2(Expr::Integer(-1), e.clone()));
  // Only UNIVARIATE polynomial sums participate: wolframscript keeps
  // (-b + d*y)/(a - c*y) and (1 - Cos[2x])/2 exactly as they are.
  let is_variable_sum = |e: &Expr| {
    collect_additive_terms(e).len() >= 2
      && !super::reduce::contains_imaginary(e)
      && super::simplify::polynomial_like(e)
      && {
        let mut vars = std::collections::HashSet::new();
        super::simplify::collect_variables(e, &mut vars);
        vars.len() == 1
      }
  };
  let all_terms_nonpositive = |e: &Expr| {
    collect_additive_terms(e).iter().all(|t| {
      super::factor::rational_content(std::slice::from_ref(t))
        .is_some_and(|(n, _, _)| n <= 0)
    })
  };

  // A numerator flip needs the denominator already in canonical
  // (positive-leading) form: Simplify[(1-5x-3x²-x³)/(-1-2x+4x²)] pulls
  // the minus out, but Simplify[(5-4x-3x²)/(5-5x)] keeps its form.
  let variables = |e: &Expr| {
    let mut vars = std::collections::HashSet::new();
    super::simplify::collect_variables(e, &mut vars);
    vars
  };
  let num_flip = is_variable_sum(num)
    && variables(num) == variables(den)
    && additive_content_sign(num, &[]) == Some(-1)
    && additive_content_sign(den, &[]) == Some(1);
  let den_flip = is_variable_sum(den) && all_terms_nonpositive(den);
  if !num_flip && !den_flip {
    return None;
  }
  let new_num = if num_flip { negate(num) } else { num.clone() };
  let new_den = if den_flip { negate(den) } else { den.clone() };
  let quotient = div2(new_num, new_den);
  if num_flip == den_flip {
    Some(quotient)
  } else {
    Some(neg1(quotient))
  }
}

/// A factored quotient with the signs of its sums in front: every sum of the
/// numerator and denominator gets a positive leading coefficient
/// (`Factor[(1 - a)/c]` is `-((-1 + a)/c)`).
pub(super) fn signs_before_quotient(
  expr: &Expr,
  order: &[String],
) -> Option<Expr> {
  let (num, den) = extract_num_den(expr);
  if matches!(&den, Expr::Integer(_)) || super::reduce::contains_imaginary(expr)
  {
    return None;
  }
  let mut negative = false;
  let mut changed = false;
  let mut turned = |e: &Expr| -> Vec<Expr> {
    flatten_times_args(std::slice::from_ref(e))
      .into_iter()
      .map(|f| {
        if collect_additive_terms(&f).len() < 2
          || additive_content_sign(&f, order) != Some(-1)
        {
          return f;
        }
        changed = true;
        negative = !negative;
        expand_and_combine(&times2(Expr::Integer(-1), f))
      })
      .collect()
  };
  let (num, den) = (turned(&num), turned(&den));
  if !changed {
    return None;
  }
  // (A number of the denominator joins the sign: `-1/2*(a + b)/c`.)
  let numeric = den.iter().any(|f| matches!(f, Expr::Integer(_)));
  let quotient = div2(build_product(num), build_product(den));
  let signed = if negative { neg1(quotient) } else { quotient };
  if numeric {
    return crate::evaluator::evaluate_expr_to_expr(&signed).ok();
  }
  Some(signed)
}

/// Recursively run `together_expr` on sub-expressions so that nested fractions
/// inside Power bases, Divide operands, and Times factors are combined first.
/// Also rewrites `1 / (a/b)` → `b/a` (Power[Divide[a,b], -1]) so the outer
/// Together pass sees a clean rational form.
fn together_expr_preprocess(expr: &Expr) -> Expr {
  match expr {
    // Leaf
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Constant(_)
    | Expr::Identifier(_) => expr.clone(),

    // a/b: Together each operand, then return as division — the outer
    // together_expr will see it as a single fraction via extract_num_den.
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let num = together_expr(left);
      let den = together_expr(right);
      // If the denominator itself is now a fraction p/q, flip: a / (p/q) → a*q/p
      let (d_num, d_den) = extract_num_den(&den);
      if !matches!(&d_den, Expr::Integer(1)) {
        let new_num = multiply_exprs(&num, &d_den);
        let new_den = d_num;
        return make_fraction(new_num, new_den);
      }
      div2(num, den)
    }

    // a^b: Together the base; for negative integer exponents, flip if base is a fraction
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let base = together_expr(left);
      let exp = together_expr_preprocess(right);
      if let Some(fraction) = integer_power_of_fraction(&base, &exp) {
        return fraction;
      }
      split_radical_content(&base, &exp).unwrap_or_else(|| pow2(base, exp))
    }

    // Power[base, exp] as FunctionCall form
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      let base = together_expr(&args[0]);
      let exp = together_expr_preprocess(&args[1]);
      if let Some(fraction) = integer_power_of_fraction(&base, &exp) {
        return fraction;
      }
      split_radical_content(&base, &exp).unwrap_or_else(|| pow(base, exp))
    }

    // Times (binary): each factor must be fully combined so that a Plus
    // factor like `(1/x + 1/y)` becomes a single fraction before the product
    // is taken. Otherwise `Together[3 (1/x + 1/y)]` leaves the inner sum
    // uncombined (the outer together_expr sees the whole product as one
    // additive term and returns it untouched).
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => merge_numeric_factors(&[together_expr(left), together_expr(right)]),

    // Binary plus/minus: recurse into each side. together_expr itself will
    // combine additive terms after preprocessing.
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      together_expr_preprocess(left),
      together_expr_preprocess(right),
    ),

    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(together_expr_preprocess(operand)),
    },

    // Plus as FunctionCall: recurse into each argument; the outer
    // together_expr combines the additive terms afterwards.
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let new_args: Vec<Expr> =
        args.iter().map(together_expr_preprocess).collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }

    // Times as FunctionCall: fully combine each factor (see the binary Times
    // case above) so a Plus factor becomes a single fraction.
    Expr::FunctionCall { name, args } if name == "Times" => {
      let new_args: Vec<Expr> = args.iter().map(together_expr).collect();
      merge_numeric_factors(&new_args)
    }

    // Other function calls — do not descend (e.g. Sin[...], f[x]); leave as-is.
    _ => expr.clone(),
  }
}

/// Whether a summand of the sum `expr` is itself a sum, possibly negated
/// or under a numeric coefficient (`-(1 + x) + (1 + x)`), as preprocessing
/// leaves it when a fraction cancels down to a polynomial.
fn has_nested_sum_term(expr: &Expr) -> bool {
  let summands: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().collect()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return false,
  };
  let is_bare_sum = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus | BinaryOperator::Minus,
          ..
        }
      )
  };
  summands.into_iter().any(|t| {
    if is_bare_sum(t) {
      return true;
    }
    if let Expr::UnaryOp { operand, .. } = t {
      return is_bare_sum(operand);
    }
    let factors = flatten_times_args(std::slice::from_ref(t));
    factors.len() == 2
      && factors.iter().any(|f| {
        matches!(f, Expr::Integer(_))
          || matches!(f, Expr::FunctionCall { name, .. } if name == "Rational")
      })
      && factors.iter().any(is_bare_sum)
  })
}

/// `(p/q)^n` for an integer `n` and a base Together combined into the
/// fraction `p/q`, as the single fraction `p^n/q^n` (`q^|n|/p^|n|` for a
/// negative `n`), so that the surrounding sum sees its denominator:
/// `Together[x/(-9 + (35*x^2)/(2 + 3*x^2))^2 + 1]` is one fraction.
fn integer_power_of_fraction(base: &Expr, exp: &Expr) -> Option<Expr> {
  let Expr::Integer(n) = exp else {
    return None;
  };
  let (b_num, b_den) = extract_num_den(base);
  if matches!(&b_den, Expr::Integer(1)) || *n == 0 {
    return None;
  }
  let power =
    |e: Expr, k: i128| if k == 1 { e } else { pow(e, Expr::Integer(k)) };
  Some(if *n > 0 {
    make_fraction(power(b_num, *n), power(b_den, *n))
  } else {
    make_fraction(power(b_den, -n), power(b_num, -n))
  })
}

/// A fractional power of a base whose numeric content Together hoisted
/// (`(4*(1 + c))^(1/2)`) with that content taken out of the radical, as the
/// evaluator does for any product with a positive number in it:
/// `2*Sqrt[1 + c]`. Left as it was, the radical is neither the `Sqrt[4 + 4*c]`
/// it came from nor the `Sqrt[1 + c]` beside it, and a sum over both never
/// finds its common denominator.
fn split_radical_content(base: &Expr, exp: &Expr) -> Option<Expr> {
  let is_fraction = matches!(
    exp,
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && matches!(args.as_slice(), [Expr::Integer(_), Expr::Integer(d)] if *d > 1)
  );
  if !is_fraction {
    return None;
  }
  let factors = flatten_times_args(std::slice::from_ref(base));
  let (content, mut rest): (Vec<Expr>, Vec<Expr>) = factors
    .into_iter()
    .partition(|f| matches!(f, Expr::Integer(n) if *n > 0));
  if content.is_empty() || rest.is_empty() {
    return None;
  }
  let content = match content.len() {
    1 => content.into_iter().next()?,
    _ => build_product(content),
  };
  let outside =
    crate::evaluator::evaluate_expr_to_expr(&pow(content, exp.clone())).ok()?;
  let inside = match rest.len() {
    1 => rest.remove(0),
    _ => build_product(rest),
  };
  Some(times2(outside, pow(inside, exp.clone())))
}

/// The product of `factors` with its numeric factors multiplied into one,
/// so that content a factor gave up merges with the rest: `2 (6 + 3 x)` is
/// `6 (2 + x)`, not `2*3*(2 + x)`. The other factors stay as they are.
fn merge_numeric_factors(factors: &[Expr]) -> Expr {
  let flat = flatten_times_args(factors);
  let is_number = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::Real(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  // A lone factor is the product itself: `Times[1 + x]` would be a
  // one-argument product that the surrounding sum never combines with
  // `-(1 + x)` (`Together[(2 + 2 x)/2 - (1 + x)]` must be 0).
  let product_of = |mut factors: Vec<Expr>| {
    if factors.len() == 1 {
      factors.remove(0)
    } else {
      times(factors)
    }
  };
  let (numbers, rest): (Vec<Expr>, Vec<Expr>) =
    flat.into_iter().partition(is_number);
  if numbers.len() < 2 {
    return product_of(numbers.into_iter().chain(rest).collect());
  }
  let product =
    crate::evaluator::evaluate_expr_to_expr(&times(numbers.clone()))
      .unwrap_or_else(|_| times(numbers));
  if matches!(&product, Expr::Integer(1)) && !rest.is_empty() {
    return product_of(rest);
  }
  product_of(std::iter::once(product).chain(rest).collect())
}

/// Build a Divide expression, collapsing trivial cases.
fn make_fraction(num: Expr, den: Expr) -> Expr {
  if matches!(&den, Expr::Integer(1)) {
    num
  } else if matches!(&num, Expr::Integer(0)) {
    Expr::Integer(0)
  } else {
    div2(num, den)
  }
}

/// wolframscript's Together pulls the numeric content out of a polynomial
/// result (e.g. 2 + 2 x -> 2 (1 + x)), matching FactorTerms. Applied only to
/// the fully-canceled polynomial output of a fraction.
fn factor_numeric_content(poly: &Expr) -> Expr {
  crate::evaluator::evaluate_function_call_ast(
    "FactorTerms",
    std::slice::from_ref(poly),
  )
  .unwrap_or_else(|_| poly.clone())
}

/// Count the leaf nodes (atoms) of an expression, used to bound work.
fn leaf_count(e: &Expr) -> usize {
  match e {
    Expr::BinaryOp { left, right, .. } => leaf_count(left) + leaf_count(right),
    Expr::UnaryOp { operand, .. } => leaf_count(operand),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      1 + args.iter().map(leaf_count).sum::<usize>()
    }
    _ => 1,
  }
}

/// If the fraction `num/den` reduces to a polynomial (denominator divides the
/// numerator exactly), return that polynomial with its numeric content pulled
/// out (matching wolframscript's Together); otherwise None.
///
/// Guarded to small, few-variable fractions so the polynomial-GCD cancellation
/// never runs on the large multivariate intermediates that Solve /
/// InverseFunction route through Together (which would blow up).
fn try_reduce_to_polynomial(num: &Expr, den: &Expr) -> Option<Expr> {
  let frac = div2(num.clone(), den.clone());
  if leaf_count(&frac) > 40 {
    return None;
  }
  let mut vars = std::collections::HashSet::new();
  super::simplify::collect_variables(&frac, &mut vars);
  // The imaginary unit is not a polynomial variable.
  vars.remove("I");
  // A purely numeric fraction (e.g. Complex[1, 1]/3 from Together on a
  // complex-rational scalar) has nothing polynomial to reduce — and
  // running it through Cancel/Factor recurses forever: Factor calls
  // Together, which rebuilds the same fraction and calls back into Cancel.
  if vars.is_empty() {
    return None;
  }
  if vars.len() > 2 {
    return None;
  }
  let canceled = cancel_expr_keep_quotient_sign(&frac);
  if matches!(extract_num_den(&canceled).1, Expr::Integer(1)) {
    Some(factor_numeric_content(&canceled))
  } else {
    None
  }
}

/// Whether folding a single fraction can actually cancel something: a
/// numerator factor and a denominator factor share an integer content or
/// an identical symbolic base. wolframscript folds x*(x+y)/(x*y) → (x+y)/y
/// and cancels the 2 in (2*x)/((2-2*x)*(2+x)), but keeps
/// (5*x)/((1-x)*(2+x)) and (5*x*(1+x))/((1-x)*(2+x)) factored
/// (differential fuzzer, seed 8887; all wolframscript-verified).
fn shares_cancelable_factor(num: &Expr, den: &Expr) -> bool {
  fn strip_power(f: &Expr) -> Expr {
    match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(_)) => (**left).clone(),
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(_)) =>
      {
        args[0].clone()
      }
      other => other.clone(),
    }
  }
  // (integer content, symbolic factor bases) of a product.
  let side = |e: &Expr| -> (i128, Vec<String>) {
    let mut content: i128 = 1;
    let mut bases = Vec::new();
    for f in flatten_times_args(std::slice::from_ref(e)) {
      let b = strip_power(&f);
      if let Expr::Integer(n) = &b {
        content = content.saturating_mul(n.abs().max(1));
      } else {
        let terms = collect_additive_terms(&b);
        if terms.len() >= 2
          && let Some((n, _, _)) = super::factor::rational_content(&terms)
        {
          content = content.saturating_mul(n.abs().max(1));
        }
        bases.push(expr_to_string(&b));
      }
    }
    (content, bases)
  };
  let (num_content, num_bases) = side(num);
  let (den_content, den_bases) = side(den);
  if gcd_i128(num_content, den_content) > 1 {
    return true;
  }
  num_bases.iter().any(|b| den_bases.contains(b))
}

/// When terms are combined, a numeric radical in a denominator is made
/// rational first, as wolframscript does: a + b/Sqrt[2] → (2 a + Sqrt[2] b)/2,
/// a + b/3^(1/3) → (3 a + 3^(2/3) b)/3. Each factor n^(p/q) (integer n > 1,
/// non-integer p/q > 0) becomes n^Ceiling[p/q], the numerator taking the
/// complementary n^(Ceiling[p/q] - p/q).
fn rationalize_numeric_radical_denominator(
  (num, den): (Expr, Expr),
) -> (Expr, Expr) {
  let radical = |f: &Expr| -> Option<(i128, i128, i128)> {
    let (base, exp) = match f {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (left.as_ref(), right.as_ref()),
      _ => return None,
    };
    let (Expr::Integer(n), Expr::FunctionCall { name, args }) = (base, exp)
    else {
      return None;
    };
    if *n <= 1 || name != "Rational" || args.len() != 2 {
      return None;
    }
    match (&args[0], &args[1]) {
      (Expr::Integer(p), Expr::Integer(q)) if *p > 0 && *q > 1 => {
        Some((*n, *p, *q))
      }
      _ => None,
    }
  };
  let factors = flatten_times_args(std::slice::from_ref(&den));
  if !factors.iter().any(|f| radical(f).is_some()) {
    return (num, den);
  }
  let mut new_den: Vec<Expr> = Vec::new();
  let mut extra: Vec<Expr> = Vec::new();
  for f in factors {
    match radical(&f) {
      Some((n, p, q)) => {
        let k = (p + q - 1) / q;
        match n.checked_pow(k as u32) {
          Some(nk) => new_den.push(Expr::Integer(nk)),
          None => return (num, den),
        }
        extra.push(pow(Expr::Integer(n), make_rational(k * q - p, q)));
      }
      None => new_den.push(f),
    }
  }
  extra.insert(0, num.clone());
  let num =
    crate::evaluator::evaluate_expr_to_expr(&times(extra)).unwrap_or(num);
  let den =
    crate::evaluator::evaluate_expr_to_expr(&times(new_den)).unwrap_or(den);
  (num, den)
}

pub fn together_expr(expr: &Expr) -> Expr {
  if crate::evaluator::limit_reached() {
    return expr.clone();
  }
  if let Some(Ok(combined)) =
    super::real_powers::with_real_powers_as_symbols(expr, |e| {
      Ok(together_expr(e))
    })
  {
    return combined;
  }
  // First recursively apply Together to sub-expressions so that nested
  // fractions (e.g. `1/(1 + 1/x)` or continued-fraction-like forms) get
  // combined bottom-up. `together_expr_preprocess` leaves polynomial-shaped
  // expressions alone but pushes Together into Power bases, Divide operands,
  // and Times factors.
  let expr_rec = together_expr_preprocess(expr);

  // Collect additive terms and put them over a common denominator
  let terms = collect_additive_terms(&expr_rec);
  let _split_guard = (terms.len() > 1
    && ALLOW_SPLIT_OFFSET_EXPONENTS.with(std::cell::Cell::get))
  .then(|| SplitOffsetGuard(SPLIT_OFFSET_EXPONENTS.with(|f| f.replace(true))));
  if terms.len() <= 1 {
    // A single additive term with no denominator has nothing to combine —
    // return the (preprocessed) form. A single term that carries a
    // *variable* denominator must still flow through the num/den logic below:
    // distributing a scalar into a combined fraction yields a single term
    // like `3 * (2 a)/((a-I x)(a+I x))` whose numerator needs folding to
    // `6 a`, and `x * (x+y)/(x y)` needs its common `x` canceled.
    //
    // A purely *constant* denominator (e.g. `(-4 (-3+2 x))/13`) is left
    // alone: re-combining would expand the numerator, but wolframscript keeps
    // the common numeric content factored out (`-4 (-3+2 x)`), so don't touch
    // those.
    //
    // Only a genuine *product involving a combined fraction* is folded —
    // e.g. a scalar distributed onto a fraction (`3 * (2 a)/denom`,
    // `1/2 * (2 a)/denom`) or `x * (x+y)/(x y)`. These carry a `Divide` node
    // (produced when together_expr combined the inner sum) alongside at least
    // one other factor, or have two distinct numerator-contributing factors.
    //
    // A bare single fraction is left alone. In particular `(-m+x) * (1/s) *
    // (1/Sqrt[2])` is structurally a Times but is already a single fraction
    // (only inverse Power factors, one numerator factor); re-combining it
    // would only reorder its denominator (`Sqrt[2]*s` → `s*Sqrt[2]`). And a
    // purely constant denominator (`(-4 (-3+2 x))/13`) is left factored.
    let is_foldable_product = terms.first().is_some_and(|t| {
      let den = extract_num_den(t).1;
      if matches!(den, Expr::Integer(1)) {
        return false;
      }
      let mut vars = std::collections::HashSet::new();
      super::simplify::collect_variables(&den, &mut vars);
      if vars.is_empty() {
        return false;
      }
      let factors = flatten_times_args(std::slice::from_ref(t));
      if factors.len() < 2 {
        return false;
      }
      let has_divide_node = factors.iter().any(|f| {
        matches!(
          f,
          Expr::BinaryOp {
            op: BinaryOperator::Divide,
            ..
          }
        ) || matches!(f, Expr::FunctionCall { name, .. } if name == "Divide")
      });
      let num_contributors = factors
        .iter()
        .filter(|f| !matches!(extract_num_den(f).0, Expr::Integer(1)))
        .count();
      // Multiple numerator factors alone don't justify combining:
      // wolframscript keeps (5*x*(1+x))/((1-x)*(2+x)) factored, so
      // only fold when something actually cancels.
      has_divide_node
        || (num_contributors >= 2 && {
          let (n, d) = extract_num_den(t);
          shares_cancelable_factor(&n, &d)
        })
    });
    if !is_foldable_product {
      // A lone fraction is still GCD-canceled when it reduces to a polynomial
      // (Together[(x^2-1)/(x-1)] -> 1 + x). Only commit when a denominator was
      // present and fully divided out; otherwise keep the form unchanged so
      // factored/constant denominators are preserved.
      let (en, ed) = extract_num_den(&expr_rec);
      if !matches!(&ed, Expr::Integer(1))
        && let Some(reduced) = try_reduce_to_polynomial(&en, &ed)
      {
        return reduced;
      }
      // A lone fraction over a bare polynomial denominator may still share a
      // polynomial factor (e.g. (x^2+x)/(x^2-1) -> x/(x-1)); cancel the GCD.
      // A factored numerator with nothing to cancel keeps its factors:
      // Together[x (3 - 4 x)/(1 + x)] → -((x*(-3 + 4*x))/(1 + x)), not the
      // expanded (3*x - 4*x^2)/(1 + x) the GCD pass would rebuild
      // (wolframscript-verified).
      let factored_without_gcd =
        || has_sum_factor(&en) && !fraction_has_polynomial_gcd(&en, &ed);
      if is_plus_polynomial(&ed)
        && single_variable_fraction(&en, &ed)
        && !factored_without_gcd()
      {
        let canceled = super::cancel::cancel_expr_keep_quotient_sign(&expr_rec);
        if expr_to_string(&canceled) != expr_to_string(&expr_rec) {
          return canceled;
        }
      }
      // A FACTORED denominator (e.g. the preprocessed -2*(-x + x^3), or
      // x*(-1 + x^2)) can still share a polynomial factor with the
      // numerator that string-level factor matching can't see —
      // (1+x)*(1+3x) over 2x - 2x^3 shares 1+x. wolframscript's Together
      // always divides out the polynomial GCD:
      // Together[((1+x)*(1+3x))/(2x - 2x^3)] → (-1 - 3*x)/(2*(-1 + x)*x).
      // Only a non-trivial (degree ≥ 1) GCD triggers the rewrite, so
      // factored quotients with nothing to cancel keep their form
      // ((5*x*(1+x))/((1-x)*(2+x)) stays put).
      if !is_plus_polynomial(&ed)
        && single_variable_fraction(&en, &ed)
        && fraction_has_polynomial_gcd(&en, &ed)
      {
        let frac = div2(
          en.clone(),
          crate::functions::polynomial_ast::expand::expand_and_combine(&ed),
        );
        let canceled = super::cancel::cancel_expr_keep_quotient_sign(&frac);
        if expr_to_string(&canceled) != expr_to_string(&frac) {
          return canceled;
        }
      }
      // A numeric-content wrapper on the denominator (x/(4*(x^2 + x^3)),
      // the canonical form of x/(4*x^2 + 4*x^3)) hides the polynomial from
      // the GCD cancellation above. Expand the content back through and
      // cancel: wolframscript gives Together[x/(4*x^2 + 4*x^3)] =
      // 1/(4*x*(1 + x)) and Together[(x + x^2)/(4*x^2 + 4*x^3)] = 1/(4*x).
      if let Some(ed_bare) = expand_numeric_content_denominator(&ed)
        && single_variable_fraction(&en, &ed_bare)
        && (!has_sum_factor(&en) || fraction_has_polynomial_gcd(&en, &ed_bare))
      {
        let frac = div2(en.clone(), ed_bare.clone());
        let canceled = super::cancel::cancel_expr_keep_quotient_sign(&frac);
        if expr_to_string(&canceled) != expr_to_string(&frac) {
          return canceled;
        }
      }
      // In several variables the polynomial gcd is divided out as well:
      // Together[(a x + a y)/a] is x + y, Together[(x^2 - y^2)/((x - y) z)]
      // is (x + y)/z. Only a gcd that is no number triggers it.
      if !matches!(&ed, Expr::Integer(_))
        && !single_variable_fraction(&en, &ed)
        && super::mfactor::cancel_polynomial_gcd(
          &crate::functions::polynomial_ast::expand::expand_and_combine(&en),
          &crate::functions::polynomial_ast::expand::expand_and_combine(&ed),
        )
        .is_some()
      {
        let canceled = super::cancel::cancel_expr_keep_quotient_sign(&expr_rec);
        if expr_to_string(&canceled) != expr_to_string(&expr_rec) {
          return canceled;
        }
      }
      // A nested purely numeric denominator folds to a single number:
      // wolframscript shows Together[(a + b/6)/2] as (6*a + b)/12,
      // never (6*a + b)/(2*6).
      if !matches!(&ed, Expr::Integer(1)) {
        let mut den_vars = std::collections::HashSet::new();
        super::simplify::collect_variables(&ed, &mut den_vars);
        den_vars.remove("I");
        if den_vars.is_empty()
          && let Ok(folded) = crate::evaluator::evaluate_expr_to_expr(&ed)
          && expr_to_string(&folded) != expr_to_string(&ed)
        {
          let mut num_factors: Vec<Expr> =
            flatten_times_args(std::slice::from_ref(&en))
              .into_iter()
              .filter(|f| !matches!(f, Expr::Integer(1)))
              .collect();
          let en = match num_factors.len() {
            0 => Expr::Integer(1),
            1 => num_factors.remove(0),
            _ => build_product(num_factors),
          };
          if matches!(&folded, Expr::Integer(1)) {
            return en;
          }
          return div2(en, folded);
        }
      }
      return expr_rec;
    }
  }

  // Extract numerator and denominator for each term
  let mut fractions: Vec<(Expr, Expr)> = Vec::new();
  for term in &terms {
    fractions.push(rationalize_numeric_radical_denominator(extract_num_den(
      term,
    )));
  }

  // A denominator factor that is another one negated (`1 - y` against
  // `-1 + y`) is the same factor: spell it the way it was first met and
  // carry the sign into the numerator, so the two share one place in the
  // common denominator instead of multiplying into it twice.
  {
    let mut seen: Vec<String> = Vec::new();
    for (num, den) in &mut fractions {
      if matches!(den, Expr::Integer(1)) {
        continue;
      }
      let mut changed = false;
      let mut flip = false;
      let mut factors: Vec<(Expr, Rat)> = Vec::new();
      for (base, exp) in extract_den_factors(den) {
        let is_sum = matches!(&base, Expr::FunctionCall { name, .. } if name == "Plus")
          || matches!(
            &base,
            Expr::BinaryOp {
              op: BinaryOperator::Plus | BinaryOperator::Minus,
              ..
            }
          );
        let key = expr_to_string(&expand_and_combine(&base));
        if is_sum && exp.1 == 1 && !seen.contains(&key) {
          let negated = expand_and_combine(&negate_expr(&base));
          if seen.contains(&expr_to_string(&negated)) {
            if exp.0 % 2 != 0 {
              flip = !flip;
            }
            factors.push((negated, exp));
            changed = true;
            continue;
          }
        }
        if !seen.contains(&key) {
          seen.push(key);
        }
        factors.push((base, exp));
      }
      if changed {
        let rebuilt: Vec<Expr> =
          factors.iter().map(|(b, e)| rebuild_power(b, *e)).collect();
        *den = if rebuilt.len() == 1 {
          rebuilt.into_iter().next().unwrap()
        } else {
          build_product(rebuilt)
        };
        if flip {
          *num = negate_expr(num);
        }
      }
    }
  }

  // Compute the common denominator (LCM of all denominators)
  // Decompose each denominator into base^exp pairs and take max exp for each base
  let mut base_exp_map: Vec<(String, Expr, Rat)> = Vec::new();
  let mut fractional_int_exponent = false;
  for (_, den) in &fractions {
    if matches!(den, Expr::Integer(1)) {
      continue;
    }
    // Factors of one denominator that share a base multiply (2 * 2^(1/2) is
    // 2^(3/2)); only across denominators does the larger exponent win.
    let mut den_factors: Vec<(Expr, Rat)> = Vec::new();
    for (base, exp) in extract_den_factors(den) {
      let key = expr_to_string(&base);
      if let Some(entry) = den_factors
        .iter_mut()
        .find(|(b, _)| expr_to_string(b) == key)
      {
        entry.1 =
          rat_reduce(entry.1.0 * exp.1 + exp.0 * entry.1.1, entry.1.1 * exp.1);
      } else {
        den_factors.push((base, exp));
      }
    }
    for (base, exp) in &den_factors {
      if matches!(base, Expr::Integer(_)) && exp.1 != 1 {
        fractional_int_exponent = true;
      }
      let key = expr_to_string(base);
      if let Some(entry) = base_exp_map.iter_mut().find(|(k, _, _)| *k == key) {
        entry.2 = rat_max(entry.2, *exp); // Take max exponent (LCM)
      } else {
        base_exp_map.push((key, base.clone(), *exp));
      }
    }
  }

  // Integer denominators combine by their integer LCM, not by product:
  // Together[a/2 + b/6] is (3*a + b)/6, never (2*(3*a + b))/12. Skipped
  // entirely when any integer base occurred with a fractional exponent
  // (a rationalized radical like 3/2^(1/2) alongside 3/2): the merged
  // entry would bypass the exponent arithmetic that produces the
  // fractional missing factor 2^(1/2).
  if !fractional_int_exponent {
    // In big integers: the LCM of denominators that each fit a machine
    // integer can exceed one, and a denominator left out of the merge
    // would be multiplied in whole, dropping the factors it shares.
    let mut int_lcm = BigInt::from(1);
    let mut merged = 0usize;
    base_exp_map.retain(|(_, base, exp)| {
      if let Some(n) = positive_big_integer(base)
        && n > BigInt::from(1)
        && exp.1 == 1
        && exp.0 > 0
        && let Ok(e) = u32::try_from(exp.0)
      {
        let p = num_traits::Pow::pow(&n, e);
        let g = big_gcd(&int_lcm, &p);
        int_lcm = &int_lcm / g * p;
        merged += 1;
        return false;
      }
      true
    });
    if merged > 0 && int_lcm > BigInt::from(1) {
      let lcm = big_integer_expr(int_lcm);
      base_exp_map.insert(0, (expr_to_string(&lcm), lcm, (1, 1)));
    }
  }

  if base_exp_map.is_empty() {
    // No fractions to combine — but wolframscript still pulls the numeric
    // content out of a plain sum: Together[2 - 4x - 4x^2] →
    // -2*(-1 + 2x + 2x^2), Together[2 Sin[x] + 4 Sin[y]] →
    // 2*(Sin[x] + 2*Sin[y]).
    //
    // A summand that canceled down to a bare sum (`(2 + 2 x)/2` is
    // `1 + x`) leaves the sum nested; it flattens and its terms combine
    // like any other: Together[(-2 - 2 x)/2 + (2 + 2 x)/2] is 0.
    if has_nested_sum_term(&expr_rec)
      && let Ok(flat) = crate::evaluator::evaluate_expr_to_expr(&expr_rec)
    {
      let flat_terms = collect_additive_terms(&flat);
      return super::factor::factor_terms_numeric(&flat, &flat_terms);
    }
    return super::factor::factor_terms_numeric(&expr_rec, &terms);
  }

  // Build numerator: for each term, multiply by (common_den / den_i)
  let mut new_num_terms = Vec::new();
  for (num, den) in &fractions {
    let missing_factor = compute_missing_factor(den, &base_exp_map);
    new_num_terms.push(multiply_exprs(num, &missing_factor));
  }

  let combined_num = if new_num_terms.len() == 1 {
    let single = new_num_terms.remove(0);
    // A lone fraction's factored numerator stays factored (its sum factors
    // are oriented later): Together[(1/2 - x) y/z] is
    // -1/2*((-1 + 2*x)*y)/z, not (y - 2*x*y)/(2*z) (wolframscript-verified).
    if terms.len() == 1
      && has_sum_factor(&single)
      && fractions
        .first()
        .is_some_and(|(_, den)| !shares_cancelable_factor(&single, den))
    {
      crate::evaluator::evaluate_expr_to_expr(&single)
        .unwrap_or_else(|_| expand_and_combine(&single))
    } else {
      expand_and_combine(&single)
    }
  } else {
    expand_and_combine(&build_sum(new_num_terms))
  };
  // Keep denominator in factored form (Wolfram behavior). For exponent 1
  // a base like `(y+1)` stays as `1 + y`; for exponent ≥ 2 we keep the
  // power literal `(1 + y)^2` rather than expanding, so e.g.
  // `Together[x/(y+1) + x/(y+1)^2]` lands on `(x*(2+y))/(1+y)^2`.
  let combined_den = {
    let mut canonical_dens: Vec<Expr> = base_exp_map
      .iter()
      .map(|(_, base, exp)| {
        let power = rebuild_power(&expand_and_combine(base), *exp);
        // 2^(3/2) is written 2 Sqrt[2].
        if matches!(base, Expr::Integer(_)) && exp.1 != 1 {
          crate::evaluator::evaluate_expr_to_expr(&power).unwrap_or(power)
        } else {
          power
        }
      })
      .collect();
    // Fold integer factors together so the numeric part of the common
    // denominator is a single number: Together[x/2 + y/3] → (3x + 2y)/6,
    // not (3x + 2y)/(2*3), and Together[x/2 + y/(3 z)] → (2y + 3xz)/(6z).
    // Accumulate in a BigInt: pathological intermediates (e.g. Simplify
    // iterating on complex-radical quotients) can carry integer factors
    // whose product overflows i128, which previously panicked here.
    let mut int_prod = BigInt::from(1);
    let mut split_dens: Vec<Expr> = Vec::new();
    for f in canonical_dens.drain(..) {
      match f {
        Expr::Integer(n) => int_prod *= n,
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          ..
        }
        | Expr::FunctionCall { .. }
          if matches!(&f, Expr::FunctionCall { name, .. } if name == "Times")
            || matches!(
              &f,
              Expr::BinaryOp {
                op: BinaryOperator::Times,
                ..
              }
            ) =>
        {
          // Pull integer factors out of a composite Times base.
          let mut rest: Vec<Expr> = Vec::new();
          for sub in flatten_times_args(std::slice::from_ref(&f)) {
            if let Expr::Integer(n) = sub {
              int_prod *= n;
            } else {
              rest.push(sub);
            }
          }
          match rest.len() {
            0 => {}
            1 => split_dens.push(rest.remove(0)),
            _ => split_dens.push(build_product(rest)),
          }
        }
        other => split_dens.push(other),
      }
    }
    canonical_dens = split_dens;
    crate::functions::math_ast::sort_symbolic_factors(&mut canonical_dens);
    if int_prod != BigInt::from(1) {
      let folded = match i128::try_from(&int_prod) {
        Ok(n) => Expr::Integer(n),
        Err(_) => Expr::BigInteger(int_prod),
      };
      canonical_dens.insert(0, folded);
    }
    if canonical_dens.len() == 1 {
      canonical_dens.remove(0)
    } else {
      build_product(canonical_dens)
    }
  };

  if matches!(&combined_num, Expr::Integer(0)) {
    Expr::Integer(0)
  } else if matches!(&combined_den, Expr::Integer(1)) {
    combined_num
  } else {
    // wolframscript's Together cancels the numerator/denominator GCD. When the
    // fraction reduces to a polynomial (the denominator divides the numerator
    // exactly), return that polynomial, e.g. Together[(x^2-1)/(x-1)] -> 1 + x.
    // If a denominator survives, keep the factored form below rather than the
    // expanded denominator that Cancel produces.
    if let Some(reduced) =
      try_reduce_to_polynomial(&combined_num, &combined_den)
    {
      return reduced;
    }
    // A common polynomial factor in several variables (`(a c - b c)/(a - b)`)
    // cancels too.
    if let Ok(gcd) = crate::evaluator::evaluate_function_call_ast(
      "PolynomialGCD",
      &[combined_num.clone(), expand_and_combine(&combined_den)],
    ) && !crate::functions::predicate_ast::is_numeric_q(&gcd)
      && matches!(&gcd, Expr::FunctionCall { name, .. } if name == "Plus")
    {
      let canceled = super::cancel::cancel_expr_keep_quotient_sign(&div2(
        combined_num.clone(),
        combined_den.clone(),
      ));
      if expr_to_string(&canceled)
        != expr_to_string(&div2(combined_num.clone(), combined_den.clone()))
      {
        return canceled;
      }
    }
    // Try to cancel common monomial factors between numerator and denominator
    // without re-expanding the denominator (preserves factored form).
    let (mut simplified_num, simplified_den) =
      cancel_common_monomial_factors(&combined_num, &combined_den);
    // A factor all the fractions have in their numerators stays in front of
    // what they add up to.
    let untouched =
      expr_to_string(&simplified_num) == expr_to_string(&combined_num);
    // A single (unfactored) polynomial denominator may still share a polynomial
    // factor with the numerator — e.g. (x^2+x)/(x^2-1) reduces to x/(x-1).
    // Monomial cancellation above misses this, so fall back to the full GCD
    // cancellation (Cancel) when the denominator is a bare Plus polynomial.
    // Factored (Times/Power) denominators are left to the logic above so their
    // form is preserved, matching wolframscript.
    if is_plus_polynomial(&simplified_den)
      && single_variable_fraction(&simplified_num, &simplified_den)
    {
      let frac = div2(simplified_num.clone(), simplified_den.clone());
      let canceled = super::cancel::cancel_expr_keep_quotient_sign(&frac);
      if expr_to_string(&canceled) != expr_to_string(&frac) {
        return canceled;
      }
    }
    // A FACTORED single-variable denominator can still share a polynomial
    // factor with the numerator ((1+x)*(1+3x) over 2*x*(-1+x^2) shares
    // 1+x — string-level factor matching can't see it). wolframscript's
    // Together always divides out the polynomial GCD:
    // Together[((1+x)*(1+3x))/(2x - 2x^3)] → (-1 - 3*x)/(2*(-1 + x)*x).
    // Only a non-trivial (degree ≥ 1) GCD triggers the rewrite, so
    // factored quotients with nothing to cancel keep their form
    // ((5*x*(1+x))/((1-x)*(2+x)) stays put).
    if !is_plus_polynomial(&simplified_den)
      && single_variable_fraction(&simplified_num, &simplified_den)
      && fraction_has_polynomial_gcd(&simplified_num, &simplified_den)
    {
      let frac = div2(simplified_num.clone(), simplified_den.clone());
      let canceled = super::cancel::cancel_expr_keep_quotient_sign(&frac);
      if expr_to_string(&canceled) != expr_to_string(&frac) {
        return canceled;
      }
    }
    if matches!(&simplified_den, Expr::Integer(1)) {
      simplified_num
    } else if untouched
      && let Some(product) = shared_numerator_factor(&fractions, &base_exp_map)
    {
      div2(product, simplified_den)
    } else {
      // Over a pure integer denominator wolframscript factors the numeric
      // content out of the numerator: Together[3/2 - 3x/2] → (-3*(-1+x))/2,
      // Together[2/3 + 4x/3] → (2*(1 + 2*x))/3.
      if matches!(&simplified_den, Expr::Integer(_)) {
        let num_terms = collect_additive_terms(&simplified_num);
        if num_terms.len() > 1 {
          simplified_num =
            super::factor::factor_terms_numeric(&simplified_num, &num_terms);
        }
      }
      div2(simplified_num, simplified_den)
    }
  }
}

/// If `den` is a product of positive integer factors and exactly one Plus
/// polynomial (the canonical numeric-content form, e.g. `4*(x^2 + x^3)`),
/// multiply the content back through and return the bare expanded Plus so
/// the polynomial GCD cancellation can see it. Returns None for any other
/// shape.
fn expand_numeric_content_denominator(den: &Expr) -> Option<Expr> {
  let factors = flatten_times_args(std::slice::from_ref(den));
  if factors.len() < 2 {
    return None;
  }
  let mut int_content: i128 = 1;
  let mut plus: Option<Expr> = None;
  for f in factors {
    match f {
      Expr::Integer(n) if n > 0 => int_content = int_content.checked_mul(n)?,
      other if is_plus_polynomial(&other) && plus.is_none() => {
        plus = Some(other);
      }
      _ => return None,
    }
  }
  let plus = plus?;
  if int_content == 1 {
    return Some(plus);
  }
  Some(expand_and_combine(&build_product(vec![
    Expr::Integer(int_content),
    plus,
  ])))
}

/// True when expanded `num` and `den` are univariate integer-coefficient
/// polynomials in the same variable with a non-trivial (degree ≥ 1)
/// polynomial GCD — the cases where wolframscript's Together cancels even
/// a factored denominator. Integer-content-only GCDs don't count (they
/// are handled by the content reductions).
fn fraction_has_polynomial_gcd(num: &Expr, den: &Expr) -> bool {
  let Some(var) = super::cancel::find_single_variable_both(num, den) else {
    return false;
  };
  let n = crate::functions::polynomial_ast::expand::expand_and_combine(num);
  let d = crate::functions::polynomial_ast::expand::expand_and_combine(den);
  let small_gcd = match (
    super::simplify::extract_poly_coeffs(&n, &var),
    super::simplify::extract_poly_coeffs(&d, &var),
  ) {
    (Some(cn), Some(cd)) => super::cancel::poly_gcd(&cn, &cd),
    _ => None,
  };
  match small_gcd {
    Some(g) => g.iter().rposition(|&c| c != 0).unwrap_or(0) >= 1,
    // Coefficients (or remainders) beyond `i128`: the big-integer gcd.
    None => super::mfactor::cancel_polynomial_gcd(&n, &d).is_some(),
  }
}

/// True when `num`/`den` together involve exactly one symbolic variable, the
/// only case the univariate GCD cancellation in `cancel_expr` can reduce.
/// Restricting to this keeps the fallback cheap (multivariate / Slot-bearing
/// rationals — e.g. a Möbius inverse `(-b+#1 d)/(a-#1 c)` — are skipped).
fn single_variable_fraction(num: &Expr, den: &Expr) -> bool {
  let mut vars = std::collections::HashSet::new();
  super::simplify::collect_variables(num, &mut vars);
  super::simplify::collect_variables(den, &mut vars);
  vars.len() == 1
}

/// Returns `true` when `expr` is a bare additive polynomial (a Plus / Minus),
/// as opposed to a factored product or power denominator.
fn is_plus_polynomial(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    )
}

/// The numerator over `base_exp_map`, the common denominator, as a product
/// when the numerator of one fraction is a single factor (up to a number)
/// that all the others contain as well: `x/b + x y` is `x (1 + b y)/b`.
/// Fractions over the same denominator are one. The powers of a symbol are
/// different factors, those of a sum are not.
fn shared_numerator_factor(
  fractions: &[(Expr, Expr)],
  base_exp_map: &[(String, Expr, Rat)],
) -> Option<Expr> {
  let mut groups: Vec<(String, Expr, Vec<Expr>)> = Vec::new();
  for (num, den) in fractions {
    let key = expr_to_string(den);
    match groups.iter_mut().find(|(k, ..)| *k == key) {
      Some((.., nums)) => nums.push(num.clone()),
      None => groups.push((key, den.clone(), vec![num.clone()])),
    }
  }
  if groups.len() < 2 {
    return None;
  }
  let is_number = crate::functions::predicate_ast::is_numeric_q;
  // Each numerator as its number and its other factors with their powers.
  let split = |num: &Expr| -> (Vec<Expr>, Vec<(Expr, i128)>) {
    let mut numbers = Vec::new();
    let mut others: Vec<(Expr, i128)> = Vec::new();
    for factor in flatten_times_args(std::slice::from_ref(num)) {
      if is_number(&factor) {
        numbers.push(factor);
        continue;
      }
      let (base, power) = match &factor {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } if is_plus_polynomial(left) => match right.as_ref() {
          Expr::Integer(n) if *n > 0 => (left.as_ref().clone(), *n),
          _ => (factor.clone(), 1),
        },
        _ => (factor.clone(), 1),
      };
      others.push((base, power));
    }
    (numbers, others)
  };
  let mut parts = Vec::with_capacity(groups.len());
  for (_, den, nums) in &groups {
    let num = if let [one] = nums.as_slice() {
      one.clone()
    } else {
      expand_and_combine(&build_sum(nums.clone()))
    };
    parts.push((den.clone(), split(&num)));
  }
  let shared = parts.iter().find_map(|(_, (_, others))| {
    let [(base, power)] = others.as_slice() else {
      return None;
    };
    let key = expr_to_string(base);
    parts
      .iter()
      .all(|(_, (_, others))| {
        others
          .iter()
          .any(|(b, p)| expr_to_string(b) == key && p >= power)
      })
      .then(|| (base.clone(), *power, key))
  })?;
  let (base, power, key) = shared;
  let mut terms = Vec::with_capacity(parts.len());
  for (den, (mut numbers, others)) in parts {
    for (b, p) in others {
      let left = if expr_to_string(&b) == key {
        p - power
      } else {
        p
      };
      match left {
        0 => {}
        1 => numbers.push(b),
        _ => numbers.push(pow2(b, Expr::Integer(left))),
      }
    }
    let quotient = match numbers.len() {
      0 => Expr::Integer(1),
      1 => numbers.remove(0),
      _ => build_product(numbers),
    };
    terms.push(multiply_exprs(
      &quotient,
      &compute_missing_factor(&den, base_exp_map),
    ));
  }
  let rest = expand_and_combine(&build_sum(terms));
  let summands = collect_additive_terms(&rest);
  if summands.len() < 2 {
    return None;
  }
  let rest = super::factor::factor_terms_numeric(&rest, &summands);
  let mut factors = flatten_times_args(std::slice::from_ref(&rest));
  // The sum starts with a positive leading term, as `Factor` writes it.
  let sum = factors.iter().position(is_plus_polynomial)?;
  if super::factor::factors_with_minus(&factors[sum]) {
    factors[sum] = negate_expr(&factors[sum]);
    factors.insert(0, Expr::Integer(-1));
  }
  factors.push(if power == 1 {
    base
  } else {
    pow2(base, Expr::Integer(power))
  });
  crate::evaluator::evaluate_expr_to_expr(&build_product(factors)).ok()
}

/// Factor the largest common monomial out of a sum-of-products numerator.
/// E.g. `x*y + 2*x` → `x*(2 + y)`. Returns the input unchanged when no
/// non-trivial common factor exists. The cofactor is left expanded (matches
/// wolframscript's surface form for the rare cases this is invoked).
fn factor_common_monomial_from_terms(num: &Expr) -> Expr {
  let terms = collect_additive_terms(num);
  if terms.len() < 2 {
    return num.clone();
  }

  fn term_factors(term: &Expr) -> Vec<(String, Expr, i128)> {
    let factors = flatten_times_args(std::slice::from_ref(term));
    let mut map: Vec<(String, Expr, i128)> = Vec::new();
    for f in &factors {
      let (key, base, exp) = match f {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => match right.as_ref() {
          Expr::Integer(n) if *n > 0 => {
            (expr_to_string(left), *left.clone(), *n)
          }
          _ => continue,
        },
        Expr::FunctionCall {
          name: pname,
          args: pargs,
        } if pname == "Power" && pargs.len() == 2 => match &pargs[1] {
          Expr::Integer(n) if *n > 0 => {
            (expr_to_string(&pargs[0]), pargs[0].clone(), *n)
          }
          _ => continue,
        },
        Expr::Integer(_) => continue,
        _ => (expr_to_string(f), f.clone(), 1),
      };
      if let Some(entry) = map.iter_mut().find(|(k, _, _)| *k == key) {
        entry.2 += exp;
      } else {
        map.push((key, base, exp));
      }
    }
    map
  }

  let mut common = term_factors(&terms[0]);
  for term in &terms[1..] {
    let tmap = term_factors(term);
    common.retain_mut(|(key, _, exp)| {
      if let Some(entry) = tmap.iter().find(|(k, _, _)| k == key) {
        *exp = (*exp).min(entry.2);
        *exp > 0
      } else {
        false
      }
    });
    if common.is_empty() {
      break;
    }
  }
  if common.is_empty() {
    return num.clone();
  }

  // Build cofactor: divide each term by the common monomial.
  let mut new_terms: Vec<Expr> = Vec::new();
  for term in &terms {
    let mut t_factors: Vec<Expr> =
      flatten_times_args(std::slice::from_ref(term));
    for (cancel_key, cancel_exp) in common
      .iter()
      .map(|(k, _, e)| (k.clone(), *e))
      .collect::<Vec<_>>()
    {
      let mut remaining = cancel_exp;
      let mut new_factors = Vec::new();
      for f in t_factors {
        if remaining <= 0 {
          new_factors.push(f);
          continue;
        }
        let (key, base, exp) = match &f {
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } => match right.as_ref() {
            Expr::Integer(n) if *n > 0 => {
              (expr_to_string(left), *left.clone(), *n)
            }
            _ => {
              new_factors.push(f);
              continue;
            }
          },
          Expr::FunctionCall {
            name: pname,
            args: pargs,
          } if pname == "Power" && pargs.len() == 2 => match &pargs[1] {
            Expr::Integer(n) if *n > 0 => {
              (expr_to_string(&pargs[0]), pargs[0].clone(), *n)
            }
            _ => {
              new_factors.push(f);
              continue;
            }
          },
          Expr::Integer(_) => {
            new_factors.push(f);
            continue;
          }
          _ => (expr_to_string(&f), f.clone(), 1),
        };
        if key == cancel_key {
          let reduce = remaining.min(exp);
          remaining -= reduce;
          let new_exp = exp - reduce;
          if new_exp > 1 {
            new_factors.push(pow2(base, Expr::Integer(new_exp)));
          } else if new_exp == 1 {
            new_factors.push(base);
          }
        } else {
          new_factors.push(f);
        }
      }
      t_factors = new_factors;
    }
    new_terms.push(if t_factors.is_empty() {
      Expr::Integer(1)
    } else {
      build_product(t_factors)
    });
  }

  // Build the common monomial expression.
  let mut common_factors: Vec<Expr> = common
    .into_iter()
    .map(|(_, base, exp)| {
      if exp == 1 {
        base
      } else {
        pow2(base, Expr::Integer(exp))
      }
    })
    .collect();
  let cofactor = if new_terms.len() == 1 {
    new_terms.into_iter().next().unwrap()
  } else {
    build_sum(new_terms)
  };
  common_factors.push(cofactor);
  build_product(common_factors)
}

/// A rational exponent represented as (numerator, denominator) with denominator > 0.
type Rat = (i128, i128);

fn rat_exp_from_expr(exp: &Expr) -> Rat {
  match exp {
    Expr::Integer(n) => (*n, 1),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        (*n, *d)
      } else {
        (1, 1)
      }
    }
    _ => (1, 1),
  }
}

fn rat_exp_to_expr((n, d): Rat) -> Expr {
  if d == 1 {
    Expr::Integer(n)
  } else {
    call("Rational", vec![Expr::Integer(n), Expr::Integer(d)])
  }
}

/// Compare two rational exponents: returns a > b
fn rat_gt(a: Rat, b: Rat) -> bool {
  a.0 * b.1 > b.0 * a.1
}

/// Compute max of two rational exponents
fn rat_max(a: Rat, b: Rat) -> Rat {
  if rat_gt(a, b) { a } else { b }
}

/// Subtract two rational exponents: a - b
fn rat_sub(a: Rat, b: Rat) -> Rat {
  rat_reduce(a.0 * b.1 - b.0 * a.1, a.1 * b.1)
}

/// Split a denominator power into the (base, rational exponent) pair the
/// common-denominator arithmetic works with. A *symbolic* exponent has its
/// rational coefficient peeled off and the rest folded into the base, so
/// denominators that share a symbolic exponent still combine by LCM rather
/// than by product: `x^t` is `(x^t)^1` and `x^(2*t)` is `(x^t)^2`, whose
/// common denominator is `x^(2*t)`, not `x^(3*t)`.
fn split_power_exponent(base: &Expr, exp: &Expr) -> (Expr, Rat) {
  match exp {
    Expr::Integer(_) => (base.clone(), rat_exp_from_expr(exp)),
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(
          (&args[0], &args[1]),
          (Expr::Integer(_), Expr::Integer(_))
        ) =>
    {
      (base.clone(), rat_exp_from_expr(exp))
    }
    _ => {
      let (coefficient, core) = split_exponent_coefficient(exp);
      (pow2(base.clone(), core), coefficient)
    }
  }
}

/// A symbolic exponent as `rational × rest`: `2*t` → `(2, t)`, `-t/2` →
/// `(-1/2, t)`, `a + b` → `(1, a + b)`. The exponent is canonicalized
/// first, since an exponent reaching here can still carry the parser's
/// operator shapes (`t/2` as `Divide[t, 2]`).
fn split_exponent_coefficient(exp: &Expr) -> (Rat, Expr) {
  let evaluated;
  let exp = match crate::evaluator::evaluate_expr_to_expr(exp) {
    Ok(e) => {
      evaluated = e;
      &evaluated
    }
    Err(_) => exp,
  };
  let rest = |args: &[Expr]| {
    if args.len() == 1 {
      args[0].clone()
    } else {
      times(args.to_vec())
    }
  };
  match exp {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => ((-1, 1), operand.as_ref().clone()),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      match &args[0] {
        Expr::Integer(n) => ((*n, 1), rest(&args[1..])),
        Expr::FunctionCall { name: rn, args: ra }
          if rn == "Rational" && ra.len() == 2 =>
        {
          match (&ra[0], &ra[1]) {
            (Expr::Integer(n), Expr::Integer(d)) => {
              ((*n, *d), rest(&args[1..]))
            }
            _ => ((1, 1), exp.clone()),
          }
        }
        _ => ((1, 1), exp.clone()),
      }
    }
    _ => ((1, 1), exp.clone()),
  }
}

/// Rebuild `base^exp` from a (base, rational exponent) pair, folding the
/// exponent back into a symbolic one where [`split_power_exponent`] peeled
/// it off: the base `x^t` with exponent 2 is `x^(2*t)`, not `(x^t)^2`.
fn rebuild_power(base: &Expr, exp: Rat) -> Expr {
  if exp == (1, 1) {
    return base.clone();
  }
  let (inner_base, inner_exp) = match base {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (Some(left.as_ref()), Some(right.as_ref())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (Some(&args[0]), Some(&args[1]))
    }
    _ => (None, None),
  };
  if let (Some(inner_base), Some(inner_exp)) = (inner_base, inner_exp)
    && !matches!(inner_exp, Expr::Integer(_) | Expr::Real(_))
    && !matches!(inner_exp, Expr::FunctionCall { name, .. } if name == "Rational")
  {
    let folded = times(vec![rat_exp_to_expr(exp), inner_exp.clone()]);
    let folded = crate::evaluator::evaluate_expr_to_expr(&folded)
      .unwrap_or_else(|_| folded.clone());
    return pow2(inner_base.clone(), folded);
  }
  pow2(base.clone(), rat_exp_to_expr(exp))
}

/// Extract base and exponent from a denominator expression.
/// Returns (base, exponent) pairs with rational exponents.
fn extract_den_factors(den: &Expr) -> Vec<(Expr, Rat)> {
  match den {
    Expr::Integer(1) => vec![],
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => power_den_factors(left, right),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      power_den_factors(&args[0], &args[1])
    }
    // Times[a, b, ...] in denominator — split into factors
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      let mut result = Vec::new();
      for arg in args {
        result.extend(extract_den_factors(arg));
      }
      merge_integer_den_factors(result)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let mut result = extract_den_factors(left);
      result.extend(extract_den_factors(right));
      merge_integer_den_factors(result)
    }
    _ => vec![(den.clone(), (1, 1))],
  }
}

/// The integer factors of one denominator multiply into a single number
/// (`2 * 144` is `288`): the common denominator later takes the LCM of the
/// integer parts *across* denominators, which must not see two factors of
/// one denominator as alternatives.
fn merge_integer_den_factors(factors: Vec<(Expr, Rat)>) -> Vec<(Expr, Rat)> {
  let mut product = BigInt::from(1);
  let mut merged = 0usize;
  let mut rest = Vec::with_capacity(factors.len());
  for (base, exp) in factors {
    if let Some(n) = positive_big_integer(&base)
      && n > BigInt::from(1)
      && exp.1 == 1
      && exp.0 > 0
      && let Ok(e) = u32::try_from(exp.0)
    {
      product *= num_traits::Pow::pow(&n, e);
      merged += 1;
      continue;
    }
    rest.push((base, exp));
  }
  if merged > 0 {
    rest.insert(0, (big_integer_expr(product), (1, 1)));
  }
  rest
}

/// A positive integer, machine-sized or big, as a `BigInt`.
fn positive_big_integer(e: &Expr) -> Option<BigInt> {
  match e {
    Expr::Integer(n) if *n > 0 => Some(BigInt::from(*n)),
    Expr::BigInteger(n) if *n > BigInt::from(0) => Some(n.clone()),
    _ => None,
  }
}

/// The greatest common divisor of two positive big integers.
fn big_gcd(a: &BigInt, b: &BigInt) -> BigInt {
  let (mut a, mut b) = (a.clone(), b.clone());
  while b != BigInt::from(0) {
    let r = &a % &b;
    a = b;
    b = r;
  }
  a
}

/// An integer as a machine `Integer` when it fits, else a `BigInteger`.
fn big_integer_expr(n: BigInt) -> Expr {
  match i128::try_from(&n) {
    Ok(n) => Expr::Integer(n),
    Err(_) => Expr::BigInteger(n),
  }
}

/// The factors of `base^exp` in a denominator. A product raised to an
/// integer power contributes each of its factors separately, so that
/// `(e (1 + p))^1` and `e (2 + p)` share the base `e` in the common
/// denominator instead of contributing it twice.
fn power_den_factors(base: &Expr, exp: &Expr) -> Vec<(Expr, Rat)> {
  let is_product = matches!(base, Expr::FunctionCall { name, .. } if name == "Times")
    || matches!(
      base,
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    );
  if is_product && let Expr::Integer(k) = exp {
    return extract_den_factors(base)
      .into_iter()
      .map(|(b, (n, d))| (b, rat_reduce(n * *k, d)))
      .collect();
  }
  vec![split_power_exponent(base, exp)]
}

/// Compute the "missing factor" needed to bring a fraction's denominator up to the common
/// denominator. For each base in the LCM, compute base^(lcm_exp - den_exp).
fn compute_missing_factor(
  den: &Expr,
  base_exp_map: &[(String, Expr, Rat)],
) -> Expr {
  let den_factors = extract_den_factors(den);
  let mut den_map: Vec<(String, Rat)> = Vec::new();
  for (base, exp) in &den_factors {
    let key = expr_to_string(base);
    if let Some(entry) = den_map.iter_mut().find(|(k, _)| *k == key) {
      // Add exponents for same base
      entry.1 = (entry.1.0 * exp.1 + exp.0 * entry.1.1, entry.1.1 * exp.1);
      entry.1 = rat_reduce(entry.1.0, entry.1.1);
    } else {
      den_map.push((key, *exp));
    }
  }

  // This fraction's integer denominator content, for dividing out of the
  // map's merged integer-LCM entry (a/2 against an LCM of 6 needs 3).
  let den_int: BigInt =
    den_factors
      .iter()
      .fold(BigInt::from(1), |acc, (base, exp)| match (base, exp) {
        (base, (e, 1)) if *e > 0 => match positive_big_integer(base) {
          Some(n) if n > BigInt::from(1) => match u32::try_from(*e) {
            Ok(e) => acc * num_traits::Pow::pow(&n, e),
            Err(_) => BigInt::from(0),
          },
          _ => acc,
        },
        _ => acc,
      });
  // A fractional exponent on an integer base (2^(1/2) from a rationalized
  // radical) needs the generic exponent arithmetic — the fast integer
  // branch would produce a whole missing factor 2 instead of 2^(1/2).
  let den_has_frac_int = den_factors
    .iter()
    .any(|(base, exp)| matches!(base, Expr::Integer(_)) && exp.1 != 1);

  let mut missing_factors: Vec<Expr> = Vec::new();
  for (key, base, lcm_exp) in base_exp_map {
    if let Some(l) = positive_big_integer(base)
      && l > BigInt::from(1)
      && *lcm_exp == (1, 1)
      && !den_has_frac_int
      && den_int > BigInt::from(0)
      && (&l % &den_int) == BigInt::from(0)
    {
      let quotient = &l / &den_int;
      if quotient > BigInt::from(1) {
        missing_factors.push(big_integer_expr(quotient));
      }
      continue;
    }
    let den_exp = den_map
      .iter()
      .find(|(k, _)| k == key)
      .map_or((0, 1), |(_, e)| *e);
    let diff = rat_sub(*lcm_exp, den_exp);
    if rat_gt(diff, (0, 1)) {
      missing_factors.push(rebuild_power(base, diff));
    }
  }

  if missing_factors.is_empty() {
    Expr::Integer(1)
  } else {
    build_product(missing_factors)
  }
}

/// Cancel common monomial factors between a numerator (sum of terms) and a denominator (product).
/// E.g. (a^2*x + a*x^2) / a^2 → (a*x + x^2) / a
/// Does not expand the denominator, preserving its factored form.
fn cancel_common_monomial_factors(num: &Expr, den: &Expr) -> (Expr, Expr) {
  // `-(a*c)` has the factors of `a*c`.
  let terms: Vec<Expr> = collect_additive_terms(num)
    .into_iter()
    .map(|term| match term {
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        ref operand,
      } => times2(Expr::Integer(-1), (**operand).clone()),
      other => other,
    })
    .collect();
  if terms.len() < 2 {
    return (num.clone(), den.clone());
  }

  // For each term, extract base→exp map of its multiplicative factors (ignoring integers)
  fn term_base_exp(term: &Expr) -> Vec<(String, Expr, i128)> {
    let factors = flatten_times_args(std::slice::from_ref(term));
    let mut map: Vec<(String, Expr, i128)> = Vec::new();
    for f in &factors {
      let (base_str, base, exp) = match f {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => {
          if let Expr::Integer(n) = right.as_ref() {
            if *n > 0 {
              (expr_to_string(left), *left.clone(), *n)
            } else {
              continue;
            }
          } else {
            // A radical or symbolic power is one indivisible factor.
            (expr_to_string(f), f.clone(), 1)
          }
        }
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          if let Expr::Integer(n) = &args[1] {
            if *n > 0 {
              (expr_to_string(&args[0]), args[0].clone(), *n)
            } else {
              continue;
            }
          } else {
            (expr_to_string(f), f.clone(), 1)
          }
        }
        Expr::Integer(_) => continue,
        _ => (expr_to_string(f), f.clone(), 1),
      };
      if let Some(entry) = map.iter_mut().find(|(k, _, _)| *k == base_str) {
        entry.2 += exp;
      } else {
        map.push((base_str, base, exp));
      }
    }
    map
  }

  // Find common base^exp across all terms (min exponent for each base)
  let mut common = term_base_exp(&terms[0]);
  for term in &terms[1..] {
    let tmap = term_base_exp(term);
    common.retain_mut(|(key, _, exp)| {
      if let Some(entry) = tmap.iter().find(|(k, _, _)| k == key) {
        *exp = (*exp).min(entry.2);
        *exp > 0
      } else {
        false
      }
    });
  }

  if common.is_empty() {
    return (num.clone(), den.clone());
  }

  // Check which common factors also appear in the denominator and can be canceled
  let den_factors = flatten_times_args(std::slice::from_ref(den));
  let mut den_map: Vec<(String, Expr, i128)> = Vec::new();
  for f in &den_factors {
    let (base_str, base, exp) = match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        if let Expr::Integer(n) = right.as_ref() {
          (expr_to_string(left), *left.clone(), *n)
        } else {
          (expr_to_string(f), f.clone(), 1)
        }
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        if let Expr::Integer(n) = &args[1] {
          (expr_to_string(&args[0]), args[0].clone(), *n)
        } else {
          (expr_to_string(f), f.clone(), 1)
        }
      }
      Expr::Integer(_) => continue,
      _ => (expr_to_string(f), f.clone(), 1),
    };
    if let Some(entry) = den_map.iter_mut().find(|(k, _, _)| *k == base_str) {
      entry.2 += exp;
    } else {
      den_map.push((base_str, base, exp));
    }
  }

  // Determine how much of each common factor can be canceled with the denominator
  let mut cancel_map: Vec<(String, i128)> = Vec::new();
  for (key, _, num_exp) in &common {
    if let Some((_, _, den_exp)) = den_map.iter().find(|(k, _, _)| k == key) {
      let cancel_exp = (*num_exp).min(*den_exp);
      if cancel_exp > 0 {
        cancel_map.push((key.clone(), cancel_exp));
      }
    }
  }

  if cancel_map.is_empty() {
    return (num.clone(), den.clone());
  }

  // Divide each numerator term by the canceled factors
  let mut new_terms = Vec::new();
  for term in &terms {
    let mut t_factors: Vec<Expr> =
      flatten_times_args(std::slice::from_ref(term));
    for (cancel_key, cancel_exp) in &cancel_map {
      let mut remaining = *cancel_exp;
      let mut new_factors = Vec::new();
      for f in t_factors {
        if remaining <= 0 {
          new_factors.push(f);
          continue;
        }
        let (base_str, base, exp) = match &f {
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } => {
            if let Expr::Integer(n) = right.as_ref() {
              (expr_to_string(left), *left.clone(), *n)
            } else {
              (expr_to_string(&f), f.clone(), 1)
            }
          }
          Expr::FunctionCall { name, args }
            if name == "Power" && args.len() == 2 =>
          {
            if let Expr::Integer(n) = &args[1] {
              (expr_to_string(&args[0]), args[0].clone(), *n)
            } else {
              (expr_to_string(&f), f.clone(), 1)
            }
          }
          Expr::Integer(_) => {
            new_factors.push(f);
            continue;
          }
          _ => (expr_to_string(&f), f.clone(), 1),
        };
        if base_str == *cancel_key {
          let reduce = remaining.min(exp);
          remaining -= reduce;
          let new_exp = exp - reduce;
          if new_exp > 1 {
            new_factors.push(pow2(base, Expr::Integer(new_exp)));
          } else if new_exp == 1 {
            new_factors.push(base);
          }
          // new_exp == 0: factor removed
        } else {
          new_factors.push(f);
        }
      }
      t_factors = new_factors;
    }
    if t_factors.is_empty() {
      new_terms.push(Expr::Integer(1));
    } else {
      new_terms.push(build_product(t_factors));
    }
  }

  // Build new numerator
  let new_num = if new_terms.len() == 1 {
    expand_and_combine(&new_terms[0])
  } else {
    expand_and_combine(&build_sum(new_terms))
  };

  // Build new denominator: reduce exponents of canceled factors
  let mut new_den_factors: Vec<Expr> = Vec::new();
  // Keep integer factors
  for f in &den_factors {
    if let Expr::Integer(n) = f {
      new_den_factors.push(Expr::Integer(*n));
    }
  }
  let mut den_map_remaining = den_map.clone();
  for (cancel_key, cancel_exp) in &cancel_map {
    if let Some(entry) = den_map_remaining
      .iter_mut()
      .find(|(k, _, _)| k == cancel_key)
    {
      entry.2 -= cancel_exp;
    }
  }
  for (_, base, exp) in &den_map_remaining {
    if *exp > 1 {
      new_den_factors.push(pow2(base.clone(), Expr::Integer(*exp)));
    } else if *exp == 1 {
      new_den_factors.push(base.clone());
    }
  }
  // Sort non-numeric factors to match Wolfram canonical order
  let numeric_end = new_den_factors
    .iter()
    .position(|f| !matches!(f, Expr::Integer(_)))
    .unwrap_or(new_den_factors.len());
  crate::functions::math_ast::sort_symbolic_factors(
    &mut new_den_factors[numeric_end..],
  );
  let new_den = if new_den_factors.is_empty() {
    Expr::Integer(1)
  } else {
    build_product(new_den_factors)
  };

  (new_num, new_den)
}
