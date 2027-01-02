#[allow(unused_imports)]
use super::*;
use crate::functions::math_ast::make_divide;

// ─── Cancel ─────────────────────────────────────────────────────────

/// Cancel[expr] - Cancels common factors between numerator and denominator
pub fn cancel_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let canceled = cancel_as_written(args)?;
  Ok(cancel_exponentials(&canceled).unwrap_or(canceled))
}

/// `Cancel` of a quotient with the powers of one exponential as those of a
/// variable: `(1 + E^x)/(-1 + E^(2 x))` is `(-1 + E^x)^(-1)`. `None` where
/// that gets nothing smaller.
pub(super) fn cancel_exponentials(e: &Expr) -> Option<Expr> {
  fn collect(e: &Expr, out: &mut Vec<(Expr, Expr)>) {
    if let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(e)
      && crate::functions::predicate_ast::is_numeric_q(&base)
      && !crate::functions::predicate_ast::is_numeric_q(&exponent)
    {
      if !out.iter().any(|(b, x)| {
        crate::evaluator::expr_equal(b, &base)
          && crate::evaluator::expr_equal(x, &exponent)
      }) {
        out.push((base, exponent));
      }
      return;
    }
    for child in crate::syntax::expr_children(e) {
      collect(child, out);
    }
  }
  let (_, den) = super::together::extract_num_den(e);
  if matches!(e, Expr::List(_))
    || !collect_multiplicative_factors(&den)
      .iter()
      .any(|f| collect_additive_terms(f).len() > 1)
  {
    return None;
  }
  let mut powers = Vec::new();
  collect(e, &mut powers);
  let complex = super::gaussian_factor::has_complex_number(e);
  let (base, first) = powers.first().cloned()?;
  if powers.len() < 2 && !complex {
    return None;
  }
  let evaluate = crate::evaluator::evaluate_expr_to_expr;
  // The exponents as multiples of the first one.
  let mut multiples = Vec::new();
  for (b, x) in &powers {
    if !crate::evaluator::expr_equal(b, &base) {
      return None;
    }
    let ratio =
      cancel_as_written(&[evaluate(&div2(x.clone(), first.clone())).ok()?])
        .ok()?;
    let (p, q) = crate::functions::math_ast::expr_to_rational(&ratio)?;
    if p <= 0 {
      return None;
    }
    multiples.push((p, q));
  }
  let common = multiples.iter().fold(1, |l, (_, q)| lcm_i128(l, *q));
  let whole: Vec<i128> =
    multiples.iter().map(|(p, q)| p * (common / q)).collect();
  let unit = whole.iter().copied().fold(0, gcd_i128);
  let symbol = "Woxi$exponential";
  let mut abstracted = e.clone();
  // (The largest exponent first, as the others occur in it.)
  let mut order: Vec<usize> = (0..powers.len()).collect();
  order.sort_by_key(|&i| std::cmp::Reverse(whole[i]));
  for i in order {
    abstracted = super::solve::substitute_expr(
      &abstracted,
      &pow2(powers[i].0.clone(), powers[i].1.clone()),
      &pow2(
        Expr::Identifier(symbol.into()),
        Expr::Integer(whole[i] / unit),
      ),
    );
  }
  let abstracted = evaluate(&abstracted).ok()?;
  let canceled = if complex {
    crate::evaluator::evaluate_function_call_ast("Together", &[abstracted])
      .ok()?
  } else {
    cancel_as_written(&[abstracted]).ok()?
  };
  let root = evaluate(&pow2(
    base,
    times2(
      crate::functions::math_ast::make_rational(unit, common),
      first,
    ),
  ))
  .ok()?;
  let restored = evaluate(&crate::syntax::substitute_variable(
    &canceled, symbol, &root,
  ))
  .ok()?;
  // (A complex factor of the numerator moves out at the same size.)
  let (now, before) = (
    super::simplify::leaf_count(&restored),
    super::simplify::leaf_count(e),
  );
  (now < before || complex && now == before).then_some(restored)
}

fn cancel_as_written(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Cancel expects exactly 1 argument".into(),
    ));
  }
  // A sum is canceled term by term, as in Wolfram:
  // Cancel[(x^2 - 1)/(x - 1) + 1/y] is 1 + x + 1/y.
  if let Expr::FunctionCall { name, args: terms } = &args[0]
    && name == "Plus"
  {
    let canceled = terms
      .iter()
      .map(|t| cancel_as_written(std::slice::from_ref(t)))
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_function_call_ast("Plus", &canceled);
  }
  {
    let (num, den) = super::together::extract_num_den(&args[0]);
    if !matches!(den, Expr::Integer(1))
      && let Some((num, den)) =
        super::gaussian_factor::cancel_gaussian(&num, &den, false)
    {
      return crate::evaluator::evaluate_expr_to_expr(&div2(num, den));
    }
  }
  // A unit numerator has nothing to cancel: wolframscript returns the
  // fraction unchanged — Cancel[1/(2 - 2*x)] stays (2 - 2*x)^(-1) and
  // Cancel[1/((x-1)(x+1))] keeps the factored denominator. A denominator
  // that itself contains a fraction (1/(x + 1/x)) still needs the full
  // combine-and-cancel machinery.
  {
    let (num, den) = super::together::extract_num_den(&args[0]);
    if matches!(num, Expr::Integer(1))
      && !matches!(den, Expr::Integer(1))
      && !contains_inner_fraction(&den)
    {
      return Ok(args[0].clone());
    }
  }
  // Fractions inside of a sum in the numerator are put over a common
  // denominator first: Cancel[x (1/x + 1/y)] is (x + y)/y.
  {
    let base_of = |f: &Expr| match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(1..)) => {
        (left.as_ref().clone(), Some(right.as_ref().clone()))
      }
      Expr::FunctionCall { name, args }
        if name == "Power"
          && args.len() == 2
          && matches!(args[1], Expr::Integer(1..)) =>
      {
        (args[0].clone(), Some(args[1].clone()))
      }
      _ => (f.clone(), None),
    };
    let factors =
      super::together::flatten_times_args(std::slice::from_ref(&args[0]));
    let mut changed = false;
    let mut combined = Vec::with_capacity(factors.len());
    for f in &factors {
      let (base, power) = base_of(f);
      if factors.len() > 1
        && super::coefficient::collect_additive_terms(&base).len() > 1
        && contains_inner_fraction(&base)
      {
        let whole = crate::evaluator::evaluate_function_call_ast(
          "Together",
          std::slice::from_ref(&base),
        )?;
        // (`x^4/(x^(-2))^(1/2) + 1/x` keeps a fraction inside of a root: what
        // still holds one is not combined over and over.)
        if expr_to_string(&whole) != expr_to_string(&base)
          && !contains_inner_fraction(
            &super::together::extract_num_den(&whole).0,
          )
        {
          changed = true;
          combined.push(match power {
            Some(p) => pow2(whole, p),
            None => whole,
          });
          continue;
        }
      }
      combined.push(f.clone());
    }
    if changed {
      let product = crate::evaluator::evaluate_expr_to_expr(&times(combined))?;
      return cancel_ast(&[product]);
    }
  }
  if let Some(result) = cancel_factorwise(&args[0])? {
    return hoist_quotient_content(&args[0], result);
  }
  let result = cancel_expr(&args[0]);
  // wolframscript presents Cancel results with the denominator content
  // hoisted — Cancel[(x+1)/(4*x+5*x^2)] → (1+x)/(x*(4+5*x)) — and when
  // nothing actually canceled it preserves the input's factored
  // denominator shape: Cancel[(x+1)/((x-1)(x+2))] keeps the product
  // (differential fuzzer, seed 7037214829039037119; wolframscript-verified).
  let (rn, rd) = super::together::extract_num_den(&result);
  let (input_n, input_d) = super::together::extract_num_den(&args[0]);
  // Only a PRODUCT denominator is worth preserving — a single Plus (or a
  // power of one) keeps cancel_expr's own normalization, so the sign
  // canonicalization Cancel[2/(1-2*x)^2] → 2/(-1+2*x)^2 survives.
  let unchanged = !matches!(&rd, Expr::Integer(1))
    && super::together::flatten_times_args(std::slice::from_ref(&input_d))
      .len()
      >= 2
    && expr_to_string(&expand_and_combine(&rn))
      == expr_to_string(&expand_and_combine(&input_n))
    && expr_to_string(&expand_and_combine(&rd))
      == expr_to_string(&expand_and_combine(&input_d));
  let base = if unchanged {
    // Preserve only the denominator's grouping. The numerator still needs
    // Cancel's canonical content and sign, even when no factor canceled.
    div2(rn, input_d)
  } else {
    result
  };
  let (numerator, denominator) = super::together::extract_num_den(&base);
  let terms =
    super::coefficient::collect_additive_terms(&expand_and_combine(&numerator));
  let base = if (!matches!(denominator, Expr::Integer(1))
    || has_symbolic_denominator(&args[0]))
    && super::factor::rational_content(&terms)
      .is_some_and(|(n, d, _)| n.abs() > 1 || d > 1)
  {
    match super::factor_terms_ast(std::slice::from_ref(&numerator)) {
      Ok(numerator) => div2(numerator, denominator),
      Err(_) => base,
    }
  } else {
    base
  };
  // Evaluated like any result, so no product nested in a product
  // (`Times[-1, Times[a, Power[b, -1]]]`) is left behind for a later
  // Cancel or Expand to misread.
  crate::evaluator::evaluate_expr_to_expr(
    &super::together::distribute_unit_negative_numerator(
      &super::together::hoist_result_denominator_content(&base),
    ),
  )
}

/// `Cancel` of a quotient whose numerator or denominator is a product (or a
/// power of a sum), done factor by factor as Wolfram does: each sum factor
/// gives up its numeric content, and the polynomial gcd of a numerator and
/// a denominator sum splits both, `b^k` becoming `g^k (b/g)^k`, before the
/// common powers cancel. Factors with nothing to cancel stay as written:
/// `Cancel[(x + 2) (x^2 - 1)/(x - 1)]` is `(1 + x)*(2 + x)`,
/// `Cancel[(x^2 - 1)^2/(x - 1)]` is `(-1 + x)*(1 + x)^2` and
/// `Cancel[a (x^2 - 1)/(x + 2)]` is `(a*(-1 + x^2))/(2 + x)`.
fn cancel_factorwise(expr: &Expr) -> Result<Option<Expr>, InterpreterError> {
  let (num, den) = super::together::extract_num_den(expr);
  let is_number = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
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
  // (numeric factors, other factors as base and positive integer power)
  let split = |e: &Expr| -> (Vec<Expr>, Vec<(Expr, i128)>) {
    let mut numbers = Vec::new();
    let mut factors = Vec::new();
    for f in super::together::flatten_times_args(std::slice::from_ref(e)) {
      if is_number(&f) {
        numbers.push(f);
        continue;
      }
      let power = match &f {
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          Some((&args[0], &args[1]))
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => Some((left.as_ref(), right.as_ref())),
        _ => None,
      };
      match power {
        Some((base, Expr::Integer(k))) if *k >= 1 && is_sum(base) => {
          factors.push((base.clone(), *k));
        }
        _ => factors.push((f.clone(), 1)),
      }
    }
    (numbers, factors)
  };
  let (num_numbers, mut num_factors) = split(&num);
  let (den_numbers, mut den_factors) = split(&den);
  let multi = |factors: &[(Expr, i128)]| {
    factors.len() >= 2 || factors.iter().any(|(b, k)| *k >= 2 && is_sum(b))
  };
  // A number times a sum counts as a product: `Cancel[2 (x^2 - 1)/(x - 1)]`
  // is `2*(1 + x)`.
  let scaled_sum = |numbers: &[Expr], factors: &[(Expr, i128)]| {
    !numbers.is_empty() && factors.iter().any(|(b, _)| is_sum(b))
  };
  let product = multi(&num_factors) || multi(&den_factors);
  if !(product
    || scaled_sum(&num_numbers, &num_factors)
    || scaled_sum(&den_numbers, &den_factors))
    || !num_factors
      .iter()
      .chain(&den_factors)
      .any(|(b, _)| is_sum(b))
  {
    return Ok(None);
  }
  let eval = |name: &str, args: Vec<Expr>| {
    crate::evaluator::evaluate_function_call_ast(name, &args)
  };
  let mut coefficient = eval(
    "Times",
    num_numbers
      .into_iter()
      .chain(den_numbers.into_iter().map(|n| pow2(n, Expr::Integer(-1))))
      .collect(),
  )?;
  let mut changed = false;
  // Each sum factor gives up its numeric content.
  let pull_content = |factors: &mut Vec<(Expr, i128)>,
                      sign: i128,
                      coefficient: &mut Expr,
                      changed: &mut bool|
   -> Result<(), InterpreterError> {
    for (base, k) in factors.iter_mut() {
      if !is_sum(base) {
        continue;
      }
      let listed = eval("FactorTermsList", vec![base.clone()])?;
      if let Expr::List(parts) = &listed
        && parts.len() == 2
        && !matches!(parts[0], Expr::Integer(1))
        && is_number(&parts[0])
      {
        *coefficient = eval(
          "Times",
          vec![
            coefficient.clone(),
            pow2(parts[0].clone(), Expr::Integer(*k * sign)),
          ],
        )?;
        *base = parts[1].clone();
        *changed = true;
      }
    }
    Ok(())
  };
  pull_content(&mut num_factors, 1, &mut coefficient, &mut changed)?;
  pull_content(&mut den_factors, -1, &mut coefficient, &mut changed)?;
  // Split numerator and denominator sums by their polynomial gcds.
  let mut progress = true;
  while progress {
    progress = false;
    'pairs: for i in 0..num_factors.len() {
      for j in 0..den_factors.len() {
        let (b, k) = num_factors[i].clone();
        let (d, m) = den_factors[j].clone();
        // A sum against a sum, or against a monomial factor of the other
        // side: `(a^2 x + a^3 y)/(a^2 x)` shares `a^2` and `x`.
        if !is_sum(&b) && !is_sum(&d) {
          continue;
        }
        if super::mfactor::cancel_polynomial_gcd(
          &expand_and_combine(&b),
          &expand_and_combine(&d),
        )
        .is_none()
        {
          continue;
        }
        let g = eval("PolynomialGCD", vec![b.clone(), d.clone()])?;
        if is_number(&g) {
          continue;
        }
        // The cofactors b/g and d/g; a number among them joins the
        // coefficient.
        let bq = eval("Cancel", vec![div2(b.clone(), g.clone())])?;
        let dq = eval("Cancel", vec![div2(d.clone(), g.clone())])?;
        let common = k.min(m);
        num_factors.remove(i);
        den_factors.remove(j);
        for (q, e, list, sign) in
          [(bq, k, &mut num_factors, 1), (dq, m, &mut den_factors, -1)]
        {
          if is_number(&q) {
            coefficient = eval(
              "Times",
              vec![coefficient.clone(), pow2(q, Expr::Integer(e * sign))],
            )?;
          } else {
            list.push((q, e));
          }
        }
        if k > common {
          num_factors.push((g.clone(), k - common));
        }
        if m > common {
          den_factors.push((g, m - common));
        }
        progress = true;
        changed = true;
        break 'pairs;
      }
    }
    if progress {
      pull_content(&mut num_factors, 1, &mut coefficient, &mut changed)?;
      pull_content(&mut den_factors, -1, &mut coefficient, &mut changed)?;
    }
  }
  if !changed {
    // A product with nothing to cancel stays as written.
    return Ok(product.then(|| expr.clone()));
  }
  let mut factors = vec![coefficient];
  for (b, k) in num_factors {
    factors.push(if k == 1 { b } else { pow2(b, Expr::Integer(k)) });
  }
  for (d, m) in den_factors {
    factors.push(pow2(d, Expr::Integer(-m)));
  }
  let result =
    crate::evaluator::evaluate_expr_to_expr(&call("Times", factors))?;
  Ok(Some(super::together::distribute_unit_negative_numerator(
    &result,
  )))
}

/// The base of `Power[base, n]` with an integer exponent n ≥ 2 (either
/// Expr shape), where the base is a sum.
fn int_power_base(e: &Expr) -> Option<&Expr> {
  let (base, n) = match e {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      match &args[1] {
        Expr::Integer(n) => (&args[0], *n),
        _ => return None,
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => match right.as_ref() {
      Expr::Integer(n) => (left.as_ref(), *n),
      _ => return None,
    },
    _ => return None,
  };
  if n >= 2 && super::expand::is_sum(base) {
    Some(base)
  } else {
    None
  }
}

/// True when the expression contains a division or negative power anywhere
/// — i.e. a nested fraction that Cancel must still combine.
pub(super) fn contains_inner_fraction(e: &Expr) -> bool {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      ..
    } => true,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      matches!(right.as_ref(), Expr::Integer(n) if *n < 0)
        || contains_inner_fraction(left)
        || contains_inner_fraction(right)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      matches!(&args[1], Expr::Integer(n) if *n < 0)
        || args.iter().any(contains_inner_fraction)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_inner_fraction(left) || contains_inner_fraction(right)
    }
    Expr::UnaryOp { operand, .. } => contains_inner_fraction(operand),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(contains_inner_fraction)
    }
    _ => false,
  }
}

fn cancel_expr(expr: &Expr) -> Expr {
  cancel_expr_with_opaque_fallback(expr, true)
}

/// Like `cancel_expr` but without the wolframscript Cancel quotient-sign
/// canonicalization, for callers whose WL counterpart keeps the raw
/// quotient sign (D[ArcCoth[x^2], x] stays (2*x)/(1 - x^4)).
pub fn cancel_expr_keep_quotient_sign(expr: &Expr) -> Expr {
  cancel_expr_with_opaque_fallback(expr, false)
}

/// The direct cancellation, falling back to the opaque-atom abstraction
/// (see [`cancel_via_opaque_atoms`]) only for a quotient the direct path
/// leaves exactly as it found it, and only when the fallback genuinely
/// cancels something.
///
/// "Genuinely" is measured by leaf count: the stand-in symbols do not sort
/// where the subexpressions they replace do, so an abstracted round trip
/// that cancels *nothing* still comes back with its factors reordered
/// (`2 a x Hypergeometric1F1[…]` as `2 a Hypergeometric1F1[…] x`). Requiring
/// the result to be smaller keeps those round trips out.
fn cancel_expr_with_opaque_fallback(
  expr: &Expr,
  canonicalize_sign: bool,
) -> Expr {
  if canonicalize_sign {
    if let Some(Ok(canceled)) =
      super::real_powers::with_real_powers_as_symbols(expr, |e| {
        Ok(cancel_expr_with_opaque_fallback(e, true))
      })
    {
      return canceled;
    }
    // A sum with fractions in the denominator is combined first.
    let (num, den) = super::together::extract_num_den(expr);
    let terms = collect_additive_terms(&den);
    if terms.len() > 1
      && !crate::functions::predicate_ast::is_numeric_q(&num)
      && terms.iter().any(|t| {
        let (_, d) = super::together::extract_num_den(t);
        !crate::functions::predicate_ast::is_numeric_q(&d)
      })
      && let combined = super::together::together_expr(&den)
      && collect_additive_terms(&combined).len() == 1
      && let Ok(quotient) =
        crate::evaluator::evaluate_expr_to_expr(&div2(num, combined))
      && let (_, den) = super::together::extract_num_den(&quotient)
      && collect_multiplicative_factors(&den).iter().all(|f| {
        collect_additive_terms(f).iter().all(|t| {
          let (_, d) = super::together::extract_num_den(t);
          crate::functions::predicate_ast::is_numeric_q(&d)
        })
      })
    {
      return cancel_expr_with_opaque_fallback(&quotient, true);
    }
  }
  // The direct path may reshape a quotient without canceling anything
  // (reordering a numerator it could not factor), so the opaque-atom
  // attempt is always made and the smaller result wins.
  let direct = cancel_expr_impl(expr, canonicalize_sign);
  let best = match cancel_via_opaque_atoms(expr, canonicalize_sign) {
    Some(alt)
      if super::simplify::leaf_count(&alt)
        < super::simplify::leaf_count(&direct) =>
    {
      alt
    }
    _ => direct,
  };
  match cancel_via_radical_variables(expr, canonicalize_sign) {
    Some(alt)
      if super::simplify::leaf_count(&alt)
        < super::simplify::leaf_count(&best) =>
    {
      alt
    }
    _ => best,
  }
}

/// Cancel a quotient over radicals of one symbolic base — `r^(7/4)`,
/// `r^(3/4)` — by reading them as powers of one new variable `u = r^(1/4)`:
/// `(a r^(7/4) + b r^(11/4))/(c r^(3/4))` has the common factor `u^3`. The
/// radicals are put back afterwards (`u^4` is `r` again) and the quotient
/// canceled once more over the original symbols.
pub(super) fn cancel_via_radical_variables(
  expr: &Expr,
  canonicalize_sign: bool,
) -> Option<Expr> {
  // Each symbolic base raised to a non-integer rational power, with the
  // lcm of those exponents' denominators.
  fn collect(e: &Expr, out: &mut Vec<(Expr, String, i128)>) {
    if let Some((base, p, q)) = radical_parts(e) {
      let _ = p;
      let key = expr_to_string(base);
      match out.iter_mut().find(|(_, k, _)| *k == key) {
        Some(entry) => entry.2 = lcm_i128(entry.2, q),
        None => out.push((base.clone(), key, q)),
      }
      return;
    }
    for child in crate::syntax::expr_children(e) {
      collect(child, out);
    }
  }
  fn radical_parts(e: &Expr) -> Option<(&Expr, i128, i128)> {
    let (base, exp) = match e {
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
    let Expr::FunctionCall { name, args } = exp else {
      return None;
    };
    if name != "Rational" || args.len() != 2 {
      return None;
    }
    let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) else {
      return None;
    };
    if crate::functions::predicate_ast::is_numeric_q(base) {
      return None;
    }
    Some((base, *p, *q))
  }
  fn lcm_i128(a: i128, b: i128) -> i128 {
    a / gcd_i128(a, b) * b
  }
  let (num, den) = super::together::extract_num_den(expr);
  if matches!(den, Expr::Integer(1)) {
    return None;
  }
  let mut bases = Vec::new();
  collect(expr, &mut bases);
  // Only a base present — as a radical or itself — on both sides of the
  // quotient can cancel.
  fn occurs(e: &Expr, key: &str) -> bool {
    if radical_parts(e).is_some_and(|(b, _, _)| expr_to_string(b) == key)
      || expr_to_string(e) == key
    {
      return true;
    }
    crate::syntax::expr_children(e)
      .into_iter()
      .any(|c| occurs(c, key))
  }
  if !bases
    .iter()
    .any(|(_, key, _)| occurs(&num, key) && occurs(&den, key))
  {
    return None;
  }
  let names: Vec<Expr> = (0..bases.len())
    .map(|i| Expr::Identifier(format!("Woxi$radical${i}")))
    .collect();
  // r^(p/q) → u^(p L/q) for u = r^(1/L).
  fn replace(e: &Expr, bases: &[(Expr, String, i128)], names: &[Expr]) -> Expr {
    if let Some((base, p, q)) = radical_parts(e) {
      let key = expr_to_string(base);
      if let Some(i) = bases.iter().position(|(_, k, _)| *k == key) {
        let l = bases[i].2;
        return Expr::FunctionCall {
          name: "Power".to_string(),
          args: vec![names[i].clone(), Expr::Integer(p * l / q)].into(),
        };
      }
    }
    // The base itself is u^L too (`(Sqrt[r] + r)/Sqrt[r]`).
    let key = expr_to_string(e);
    if let Some(i) = bases.iter().position(|(_, k, _)| *k == key) {
      return Expr::FunctionCall {
        name: "Power".to_string(),
        args: vec![names[i].clone(), Expr::Integer(bases[i].2)].into(),
      };
    }
    crate::syntax::map_children(e, &|c| replace(c, bases, names))
  }
  let abstracted =
    crate::evaluator::evaluate_expr_to_expr(&replace(expr, &bases, &names))
      .ok()?;
  let canceled = cancel_expr_impl(&abstracted, canonicalize_sign);
  if expr_to_string(&canceled) == expr_to_string(&abstracted) {
    return None;
  }
  let mut restored = canceled;
  for ((base, _, l), name) in bases.iter().zip(&names) {
    let root = Expr::FunctionCall {
      name: "Power".to_string(),
      args: vec![
        base.clone(),
        crate::functions::math_ast::make_rational(1, *l),
      ]
      .into(),
    };
    restored = super::solve::substitute_expr(&restored, name, &root);
  }
  let restored = crate::evaluator::evaluate_expr_to_expr(&restored).ok()?;
  Some(cancel_expr_impl(&restored, canonicalize_sign))
}

/// Cancel a quotient whose "variables" are opaque subexpressions the
/// polynomial engine cannot take directly (`f[1]`, `q[[1]]`, `Sin[a]`, …),
/// by abstracting each into a fresh symbol, canceling that, and putting
/// them back. `(f[1] f[2] - f[2]^2)/(f[1] - f[2])` cancels to `f[2]` the
/// same way `(a b - b^2)/(a - b)` cancels to `b`.
///
/// `None` when there is nothing to abstract or the abstracted attempt
/// changed nothing, so this is purely a fallback for quotients the direct
/// path leaves untouched.
fn cancel_via_opaque_atoms(
  expr: &Expr,
  canonicalize_sign: bool,
) -> Option<Expr> {
  // An opaque atom on one side only is still a coefficient the polynomial
  // engine must not choke on: `(-1 + f[a] + z - 2 f[a] z + f[a] z^2)/((z-1) z)`
  // cancels its `z - 1` just like the version with a plain symbol `a`.
  let mut atoms = Vec::new();
  opaque_atoms(expr, &mut atoms);
  if atoms.is_empty() {
    return None;
  }
  // `$` is not valid in a user-written symbol read from Wolfram source, so
  // these names cannot collide with anything already in the expression.
  let names: Vec<Expr> = (0..atoms.len())
    .map(|i| Expr::Identifier(format!("Woxi$cancel${i}")))
    .collect();
  let mut abstracted = expr.clone();
  for (atom, name) in atoms.iter().zip(&names) {
    abstracted = super::solve::substitute_expr(&abstracted, atom, name);
  }
  let canceled = cancel_expr_impl(&abstracted, canonicalize_sign);
  if expr_to_string(&canceled) == expr_to_string(&abstracted) {
    return None;
  }
  let mut restored = canceled;
  for (atom, name) in atoms.iter().zip(&names) {
    restored = super::solve::substitute_expr(&restored, name, atom);
  }
  // Re-evaluate so the products are in canonical order again (`z*f[a]`,
  // not the `f[a]*z` the placeholder name sorted into).
  Some(crate::evaluator::evaluate_expr_to_expr(&restored).unwrap_or(restored))
}

fn cancel_expr_impl(expr: &Expr, canonicalize_sign: bool) -> Expr {
  if crate::evaluator::limit_reached() {
    return expr.clone();
  }
  // Rationals are already in simplest form
  if matches!(expr, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2)
  {
    return expr.clone();
  }
  // Look for division (handles both BinaryOp::Divide and Times[..., Power[..., -1]])
  let (raw_num, raw_den) = super::together::extract_num_den(expr);
  if !matches!(&raw_den, Expr::Integer(1)) {
    // A keep-sign caller (D) with a POWER-of-sum denominator keeps the
    // composed chain-rule shape when only integer content would cancel:
    // wolframscript's D[3/(2+4x-4x^2), x] stays
    // (-3*(4 - 8*x))/(2 + 4*x - 4*x^2)^2, never dividing the shared 4
    // through the squared denominator (differential fuzzer, seed
    // 15005068122302321648). A genuine polynomial gcd (D[Log[x^2], x] →
    // 2/x, (x^2+2x+1)/(x+1)^2 → 1) still cancels.
    if !canonicalize_sign
      && let Some(pow_base) = int_power_base(&raw_den)
      && let num_exp = expand_and_combine(&raw_num)
      && let Some(var) = find_single_variable_both(&num_exp, pow_base)
      && let (Some(nc), Some(bc)) = (
        extract_poly_coeffs(&num_exp, &var),
        extract_poly_coeffs(pow_base, &var),
      )
      && poly_gcd(&nc, &bc).is_some_and(|g| g.len() <= 1)
    {
      return expr.clone();
    }
    {
      let num = expand_and_combine(&raw_num);
      let den = expand_and_combine(&raw_den);

      // Try polynomial division
      if let Some(var) = find_single_variable_both(&num, &den)
        && let (Some(num_coeffs), Some(den_coeffs)) = (
          extract_poly_coeffs(&num, &var),
          extract_poly_coeffs(&den, &var),
        )
      {
        // Find the GCD of the two polynomials
        if let Some(gcd_coeffs) = poly_gcd(&num_coeffs, &den_coeffs)
          && (gcd_coeffs.len() > 1
            || (gcd_coeffs.len() == 1 && gcd_coeffs[0] != 1))
        {
          // Divide both by GCD
          if let (Some(mut new_num), Some(mut new_den)) = (
            poly_exact_divide(&num_coeffs, &gcd_coeffs),
            poly_exact_divide(&den_coeffs, &gcd_coeffs),
          ) {
            // Also cancel numeric content GCD (poly_gcd normalizes to
            // primitive, so numeric factors like gcd(2,4)=2 may remain)
            let num_content = new_num
              .iter()
              .copied()
              .filter(|&c| c != 0)
              .fold(0i128, gcd_i128);
            let den_content = new_den
              .iter()
              .copied()
              .filter(|&c| c != 0)
              .fold(0i128, gcd_i128);
            if num_content > 1 && den_content > 1 {
              let content_gcd = gcd_i128(num_content, den_content);
              if content_gcd > 1 {
                new_num = new_num.iter().map(|c| c / content_gcd).collect();
                new_den = new_den.iter().map(|c| c / content_gcd).collect();
              }
            }
            // Normalize sign: keep denominator positive
            if new_den.last().is_some_and(|&c| c < 0) {
              new_num = new_num.iter().map(|c| -c).collect();
              new_den = new_den.iter().map(|c| -c).collect();
            }
            let num_expr = coeffs_to_expr(&new_num, &var);
            let den_expr = coeffs_to_expr(&new_den, &var);
            // If denominator is 1, just return numerator
            if new_den == [1] {
              return num_expr;
            }
            return make_divide(num_expr, den_expr);
          }
        }

        // No usable polynomial GCD — still cancel the positive integer
        // content shared by numerator and denominator: wolframscript gives
        // Cancel[(2-4x)/(2+2x)] → (1-2x)/(1+x) and Cancel[(2-4x)/(-2+2x)]
        // → (1-2x)/(-1+x). The reduced quotient is then normalized so the
        // denominator's leading coefficient is positive — except for bare
        // reciprocals: Cancel[(2-4x)/(2-2x)] → (-1+2x)/(-1+x) but
        // Cancel[2/(2-2x)] → (1-x)^(-1).
        let num_content = num_coeffs
          .iter()
          .copied()
          .filter(|&c| c != 0)
          .fold(0i128, gcd_i128);
        let den_content = den_coeffs
          .iter()
          .copied()
          .filter(|&c| c != 0)
          .fold(0i128, gcd_i128);
        let g = gcd_i128(num_content, den_content);
        if g > 1 {
          let mut new_num: Vec<i128> =
            num_coeffs.iter().map(|c| c / g).collect();
          let mut new_den: Vec<i128> =
            den_coeffs.iter().map(|c| c / g).collect();
          if canonicalize_sign
            && new_den.last().is_some_and(|&c| c < 0)
            && new_num != [1]
          {
            new_num = new_num.iter().map(|c| -c).collect();
            new_den = new_den.iter().map(|c| -c).collect();
          }
          let num_expr = coeffs_to_expr(&new_num, &var);
          if new_den == [1] {
            return num_expr;
          }
          return make_divide(num_expr, coeffs_to_expr(&new_den, &var));
        }

        // A bare negative-constant denominator absorbs its sign into the
        // expanded numerator: Cancel[(x + x^2)/(-3)] → (-x - x^2)/3, not
        // -1/3*x*(1+x) (differential fuzzer, seed 1783537668073123846).
        if canonicalize_sign
          && den_coeffs.len() == 1
          && den_coeffs[0] < 0
          && num_coeffs.len() > 1
        {
          let neg_num: Vec<i128> = num_coeffs.iter().map(|c| -c).collect();
          return make_divide(
            coeffs_to_expr(&neg_num, &var),
            Expr::Integer(-den_coeffs[0]),
          );
        }
      }

      // Several variables, or one with coefficients too large for the
      // `i128` route above: divide out the polynomial gcd of numerator and
      // denominator, e.g. (a x^2 - a y^2)/(x + y) → a (x - y).
      if let Some((new_num, new_den)) =
        super::mfactor::cancel_polynomial_gcd(&num, &den)
      {
        let new_num = expand_and_combine(&new_num);
        let new_den = expand_and_combine(&new_den);
        if matches!(&new_den, Expr::Integer(1)) {
          return new_num;
        }
        return cancel_expr_impl(
          &make_divide(new_num, new_den),
          canonicalize_sign,
        );
      }

      // Try multivariate cancellation: extract common monomial factors from
      // additive terms in the numerator, then cancel with the denominator.
      // E.g. (a^2*x + a*x^2) / a^2 → factor out a from numerator → a*(a*x + x^2) / a^2 → (a*x + x^2)/a
      {
        use super::coefficient::collect_additive_terms;
        use super::expand::{build_product, collect_multiplicative_factors};

        let terms = collect_additive_terms(&num);
        if terms.len() >= 2 {
          // For each term, extract base→exp map of its multiplicative factors
          type BaseExpMap = Vec<(String, Expr, i128)>;
          fn term_base_exp(term: &Expr) -> BaseExpMap {
            let factors = collect_multiplicative_factors(term);
            let mut map: BaseExpMap = Vec::new();
            for f in &factors {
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
              if let Some(entry) =
                map.iter_mut().find(|(k, _, _)| *k == base_str)
              {
                entry.2 += exp;
              } else {
                map.push((base_str, base, exp));
              }
            }
            map
          }

          // Find common base^exp across all terms (min exponent for each base)
          let first_map = term_base_exp(&terms[0]);
          let mut common: BaseExpMap = first_map;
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

          if !common.is_empty() {
            // Build the common factor
            let common_factors: Vec<Expr> = common
              .iter()
              .map(|(_, base, exp)| {
                if *exp == 1 {
                  base.clone()
                } else {
                  pow2(base.clone(), Expr::Integer(*exp))
                }
              })
              .collect();
            let common_factor = build_product(common_factors);

            // Now cancel common_factor with the denominator using symbolic factor cancellation
            let den_factors = collect_multiplicative_factors(&den);
            let cf_factors = collect_multiplicative_factors(&common_factor);

            // Build base→exp maps for common factor and denominator
            fn factor_base_exp(factors: &[Expr]) -> Vec<(String, Expr, i128)> {
              let mut map: Vec<(String, Expr, i128)> = Vec::new();
              for f in factors {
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
                if let Some(entry) =
                  map.iter_mut().find(|(k, _, _)| *k == base_str)
                {
                  entry.2 += exp;
                } else {
                  map.push((base_str, base, exp));
                }
              }
              map
            }

            let cf_map = factor_base_exp(&cf_factors);
            let mut den_map = factor_base_exp(&den_factors);

            // Cancel: subtract common factor exponents from denominator
            let mut canceled_from_num: Vec<(String, i128)> = Vec::new();
            for (key, _, cf_exp) in &cf_map {
              if let Some(den_entry) =
                den_map.iter_mut().find(|(k, _, _)| k == key)
              {
                let cancel_exp = (*cf_exp).min(den_entry.2);
                if cancel_exp > 0 {
                  den_entry.2 -= cancel_exp;
                  canceled_from_num.push((key.clone(), cancel_exp));
                }
              }
            }

            if !canceled_from_num.is_empty() {
              // Rebuild numerator: divide each term by canceled factors
              let mut new_terms = Vec::new();
              for term in &terms {
                let mut t_factors = collect_multiplicative_factors(term);
                for (cancel_key, cancel_exp) in &canceled_from_num {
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
                      // new_exp == 0: factor is gone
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

              // Build new numerator as sum
              let new_num_expr = if new_terms.len() == 1 {
                expand_and_combine(&new_terms[0])
              } else {
                let sum = super::expand::build_sum(new_terms);
                expand_and_combine(&sum)
              };

              // Rebuild denominator
              let mut new_den_factors: Vec<Expr> = Vec::new();
              // Collect integer factors from original denominator
              for f in &den_factors {
                if let Expr::Integer(n) = f {
                  new_den_factors.push(Expr::Integer(*n));
                }
              }
              for (_, base, exp) in &den_map {
                if *exp > 1 {
                  new_den_factors.push(pow2(base.clone(), Expr::Integer(*exp)));
                } else if *exp == 1 {
                  new_den_factors.push(base.clone());
                }
              }
              let new_den_expr = if new_den_factors.is_empty() {
                Expr::Integer(1)
              } else {
                build_product(new_den_factors)
              };

              if matches!(&new_den_expr, Expr::Integer(1)) {
                return new_num_expr;
              }
              // Recursively cancel in case more simplification is possible
              return cancel_expr_impl(
                &make_divide(new_num_expr, new_den_expr),
                canonicalize_sign,
              );
            }
          }
        }
      }

      // Try symbolic factor cancellation for products (e.g. (a*b)/(a*c) → b/c)
      let result = cancel_symbolic_factors(&num, &den);
      let (res_num, res_den) = super::together::extract_num_den(&result);
      if matches!(&res_den, Expr::Integer(1)) {
        // Fully canceled (not a fraction anymore)
        return result;
      }
      // Still a fraction — only accept if something actually changed
      if expr_to_string(&res_num) != expr_to_string(&num)
        || expr_to_string(&res_den) != expr_to_string(&den)
      {
        return result;
      }

      // Fall back to simplify_division; wolframscript's Cancel still
      // canonicalizes an untouched quotient's denominator sign:
      // Cancel[(-4-3x^2)/(4+x-4x^2)] → (4+3x^2)/(-4-x+4x^2).
      // Cancel keeps a negative-content numerator inline —
      // Cancel[(-5-2x-4x^2)/(3+2x^2+5x^3)] stays put in wolframscript
      // where Simplify would pull -(...) out front — so the quotient
      // minus-extraction is disabled here (differential fuzzer, seed
      // 8887).
      let mut fallback = super::simplify::simplify_division_impl(
        &num,
        &den,
        canonicalize_sign,
        false,
        false,
      );
      // The shared simplifier may collapse an expanded numerator into a
      // perfect power. Cancel (and Together through this path) preserves
      // the expanded numerator, extracting numeric content only, while
      // a power already present in the input keeps its factored form.
      let has_sum_power = |e: &Expr| {
        super::together::flatten_times_args(std::slice::from_ref(e))
          .iter()
          .any(|factor| super::expand::sum_power_exponent(factor).is_some())
      };
      let (fallback_num, fallback_den) =
        super::together::extract_num_den(&fallback);
      if !has_sum_power(&raw_num) && has_sum_power(&fallback_num) {
        let expanded_num = expand_and_combine(&fallback_num);
        if expr_to_string(&expanded_num) == expr_to_string(&num)
          || expr_to_string(&expanded_num)
            == expr_to_string(&expand_and_combine(&neg1(num.clone())))
        {
          let terms = collect_additive_terms(&expanded_num);
          let content_num =
            super::factor::factor_terms_numeric(&expanded_num, &terms);
          fallback = make_divide(content_num, fallback_den);
        }
      } else if has_sum_power(&raw_num) && !has_sum_power(&fallback_num) {
        let expanded_num = expand_and_combine(&fallback_num);
        let same = expr_to_string(&expanded_num) == expr_to_string(&num);
        let opposite = expr_to_string(&expanded_num)
          == expr_to_string(&expand_and_combine(&neg1(num.clone())));
        if same || opposite {
          let factored_input =
            super::together::normalize_numerator_power_signs(&raw_num);
          fallback = make_divide(
            if opposite {
              neg1(factored_input)
            } else {
              factored_input
            },
            fallback_den,
          );
        }
      }
      if canonicalize_sign {
        let (fnum, fden) = super::together::extract_num_den(&fallback);
        if !matches!(&fden, Expr::Integer(1))
          && let Some(canon) = super::together::canonicalize_quotient_sign(
            &fnum,
            &fden,
            &super::together::appearance_order(expr),
            false,
          )
        {
          return canon;
        }
        return fallback;
      }
      // Keep-sign callers (D) keep the input's factored shape when an
      // integer-coefficient polynomial quotient didn't actually cancel:
      // simplify_division re-FACTORS the expanded quotient into canonical
      // factors, which would silently flip 2/(1-2x)^2 into 2/(-1+2x)^2 —
      // a sign wolframscript's D preserves. Radical/transcendental
      // quotients keep the fallback's display normalization
      // (-(1/Sqrt[1-x^2]) etc.), where no re-factoring occurs.
      let is_int_poly_quotient = find_single_variable_both(&num, &den)
        .is_some_and(|v| {
          extract_poly_coeffs(&num, &v).is_some()
            && extract_poly_coeffs(&den, &v).is_some()
        });
      // …and only when the input was already in expanded shape (a power's
      // base counts): 1/(1+2*(1+n)) must still normalize to (3+2*n)^(-1).
      fn already_expanded(e: &Expr) -> bool {
        let base = match e {
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } if matches!(right.as_ref(), Expr::Integer(n) if *n > 0) => {
            left.as_ref()
          }
          Expr::FunctionCall { name, args }
            if name == "Power"
              && args.len() == 2
              && matches!(&args[1], Expr::Integer(n) if *n > 0) =>
          {
            &args[0]
          }
          other => other,
        };
        expr_to_string(&expand_and_combine(base)) == expr_to_string(base)
      }
      if is_int_poly_quotient
        && already_expanded(&raw_num)
        && already_expanded(&raw_den)
      {
        let (fnum, fden) = super::together::extract_num_den(&fallback);
        if expr_to_string(&expand_and_combine(&fnum)) == expr_to_string(&num)
          && expr_to_string(&expand_and_combine(&fden)) == expr_to_string(&den)
        {
          return expr.clone();
        }
      }
      return fallback;
    }
  }
  expand_and_combine(expr)
}

/// Cancel common symbolic factors between numerator and denominator.
/// E.g. (a*b)/(a*c) → b/c, (a^2*b)/(a*b^2) → a/b
/// Supports rational exponents: a^(3/2)/a^(1/2) → a
pub fn cancel_symbolic_factors(num: &Expr, den: &Expr) -> Expr {
  // Rational exponent as (numerator, denominator) pair
  type Rat = (i128, i128);

  // Extract base string and rational exponent from a factor
  fn base_and_exp(f: &Expr) -> (String, Rat) {
    match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right: exp,
      } => {
        let base_str = expr_to_string(left);
        match exp.as_ref() {
          Expr::Integer(n) => (base_str, (*n, 1)),
          Expr::FunctionCall { name, args }
            if name == "Rational" && args.len() == 2 =>
          {
            if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
              (base_str, (*n, *d))
            } else {
              (expr_to_string(f), (1, 1))
            }
          }
          Expr::BinaryOp {
            op: BinaryOperator::Divide,
            left: n,
            right: d,
          } => {
            if let (Expr::Integer(nv), Expr::Integer(dv)) =
              (n.as_ref(), d.as_ref())
            {
              (base_str, (*nv, *dv))
            } else {
              (expr_to_string(f), (1, 1))
            }
          }
          _ => (expr_to_string(f), (1, 1)),
        }
      }
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        let base_str = expr_to_string(&args[0]);
        match &args[1] {
          Expr::Integer(n) => (base_str, (*n, 1)),
          Expr::FunctionCall {
            name: rname,
            args: rargs,
          } if rname == "Rational" && rargs.len() == 2 => {
            if let (Expr::Integer(n), Expr::Integer(d)) = (&rargs[0], &rargs[1])
            {
              (base_str, (*n, *d))
            } else {
              (expr_to_string(f), (1, 1))
            }
          }
          _ => (expr_to_string(f), (1, 1)),
        }
      }
      // Sqrt[x] → base=x, exp=1/2
      expr if is_sqrt(expr).is_some() => {
        let sqrt_arg = is_sqrt(expr).unwrap();
        (expr_to_string(sqrt_arg), (1, 2))
      }
      _ => (expr_to_string(f), (1, 1)),
    }
  }

  // Extract the base expression (without exponent) from a factor
  fn base_expr(f: &Expr) -> Expr {
    match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => match right.as_ref() {
        Expr::Integer(_) => left.as_ref().clone(),
        Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2 =>
        {
          left.as_ref().clone()
        }
        Expr::BinaryOp {
          op: BinaryOperator::Divide,
          left: n,
          right: d,
        } if matches!(n.as_ref(), Expr::Integer(_))
          && matches!(d.as_ref(), Expr::Integer(_)) =>
        {
          left.as_ref().clone()
        }
        _ => f.clone(),
      },
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        match &args[1] {
          Expr::Integer(_) => args[0].clone(),
          Expr::FunctionCall {
            name: rname,
            args: rargs,
          } if rname == "Rational" && rargs.len() == 2 => args[0].clone(),
          _ => f.clone(),
        }
      }
      expr if is_sqrt(expr).is_some() => is_sqrt(expr).unwrap().clone(),
      _ => f.clone(),
    }
  }

  // Reconstruct a factor from base expr and rational exponent
  fn make_factor(base: &Expr, exp: Rat) -> Option<Expr> {
    let (n, d) = exp;
    if n == 0 {
      None
    } else if d == 1 && n == 1 {
      Some(base.clone())
    } else if d == 1 {
      Some(pow2(base.clone(), Expr::Integer(n)))
    } else if n == 1 && d == 2 {
      // exp = 1/2: use Sqrt[base]
      Some(make_sqrt(base.clone()))
    } else {
      // Rational exponent: base^Rational[n, d]
      Some(pow2(
        base.clone(),
        call("Rational", vec![Expr::Integer(n), Expr::Integer(d)]),
      ))
    }
  }

  // Subtract two rational exponents: (a/b) - (c/d)
  fn rat_sub(a: Rat, b: Rat) -> Rat {
    rat_reduce(a.0 * b.1 - b.0 * a.1, a.1 * b.1)
  }

  // Check if rational exponent is positive
  fn rat_positive(r: Rat) -> bool {
    (r.0 > 0 && r.1 > 0) || (r.0 < 0 && r.1 < 0)
  }

  // Minimum of two positive rational exponents
  fn rat_min(a: Rat, b: Rat) -> Rat {
    // Compare a/b with c/d: a*d vs c*b
    let lhs = a.0 * b.1;
    let rhs = b.0 * a.1;
    if lhs <= rhs { a } else { b }
  }

  let mut num_factors = collect_multiplicative_factors(num);
  let mut den_factors = collect_multiplicative_factors(den);

  // Separate numeric coefficients from symbolic factors
  let mut num_coeff: i128 = 1;
  let mut den_coeff: i128 = 1;
  num_factors.retain(|f| {
    if let Expr::Integer(n) = f {
      num_coeff *= n;
      false
    } else {
      true
    }
  });
  den_factors.retain(|f| {
    if let Expr::Integer(n) = f {
      den_coeff *= n;
      false
    } else {
      true
    }
  });

  // Cancel numeric GCD
  let mut numeric_changed = false;
  if num_coeff != 0 && den_coeff != 0 {
    let (n, d) = rat_reduce(num_coeff, den_coeff);
    if n != num_coeff {
      numeric_changed = true;
      (num_coeff, den_coeff) = (n, d);
    }
  }

  // Build maps of base → (original_expr, base_str, exponent) for numerator and denominator
  let mut num_map: Vec<(Expr, String, Rat)> = num_factors
    .iter()
    .map(|f| {
      let (base_str, exp) = base_and_exp(f);
      let be = base_expr(f);
      (be, base_str, exp)
    })
    .collect();

  let mut den_map: Vec<(Expr, String, Rat)> = den_factors
    .iter()
    .map(|f| {
      let (base_str, exp) = base_and_exp(f);
      let be = base_expr(f);
      (be, base_str, exp)
    })
    .collect();

  // Cancel common factors
  let mut changed = false;
  for (_, num_base_str, num_exp) in &mut num_map {
    for (_, den_base_str, den_exp) in &mut den_map {
      if *num_base_str == *den_base_str
        && rat_positive(*num_exp)
        && rat_positive(*den_exp)
      {
        let common = rat_min(*num_exp, *den_exp);
        *num_exp = rat_sub(*num_exp, common);
        *den_exp = rat_sub(*den_exp, common);
        changed = true;
      }
    }
  }

  if !changed && !numeric_changed {
    // Nothing was canceled, return original
    return make_divide(num.clone(), den.clone());
  }

  // Rebuild numerator and denominator
  let mut new_num_factors: Vec<Expr> = Vec::new();
  if num_coeff != 1 || (num_map.iter().all(|(_, _, e)| e.0 == 0)) {
    new_num_factors.push(Expr::Integer(num_coeff));
  }
  for (be, _, exp) in &num_map {
    if let Some(f) = make_factor(be, *exp) {
      new_num_factors.push(f);
    }
  }

  let mut new_den_factors: Vec<Expr> = Vec::new();
  if den_coeff != 1 || (den_map.iter().all(|(_, _, e)| e.0 == 0)) {
    new_den_factors.push(Expr::Integer(den_coeff));
  }
  for (be, _, exp) in &den_map {
    if let Some(f) = make_factor(be, *exp) {
      new_den_factors.push(f);
    }
  }

  let new_num = build_product(new_num_factors);
  let new_den = build_product(new_den_factors);

  if let Expr::Integer(1) = &new_den {
    new_num
  } else {
    make_divide(new_num, new_den)
  }
}

/// Find the single variable that appears in either or both expressions
pub(super) fn find_single_variable_both(a: &Expr, b: &Expr) -> Option<String> {
  let mut vars = std::collections::HashSet::new();
  collect_variables(a, &mut vars);
  collect_variables(b, &mut vars);
  if vars.len() == 1 {
    vars.into_iter().next()
  } else {
    None
  }
}

/// Compute GCD of two integer polynomials using Euclidean algorithm
pub fn poly_gcd(a: &[i128], b: &[i128]) -> Option<Vec<i128>> {
  if b.iter().all(|&c| c == 0) {
    return Some(a.to_vec());
  }
  if a.iter().all(|&c| c == 0) {
    return Some(b.to_vec());
  }

  let mut r0 = a.to_vec();
  let mut r1 = b.to_vec();

  // Trim trailing zeros
  while r0.last() == Some(&0) && r0.len() > 1 {
    r0.pop();
  }
  while r1.last() == Some(&0) && r1.len() > 1 {
    r1.pop();
  }

  // Exact over big integers: the pseudo-remainder sequence below keeps
  // every content, so its coefficients overflow i128 from about degree 27
  // (`5 + 5 x + 3 x^27` against its derivative).
  if let Some(g) = super::mfactor::univariate_integer_gcd(&r0, &r1) {
    return Some(g);
  }
  // Euclidean algorithm for polynomials
  for _ in 0..100 {
    if r1.iter().all(|&c| c == 0) || r1.is_empty() {
      // Normalize: make leading coefficient positive and divide by GCD of coefficients
      let g = r0.iter().copied().filter(|&c| c != 0).fold(0i128, gcd_i128);
      if g > 0 {
        let result: Vec<i128> = r0.iter().map(|c| c / g).collect();
        if result.last().is_some_and(|&c| c < 0) {
          return Some(result.iter().map(|c| -c).collect());
        }
        return Some(result);
      }
      return Some(r0);
    }
    if r0.len() < r1.len() {
      std::mem::swap(&mut r0, &mut r1);
    }
    // Pseudo-remainder
    let remainder = poly_pseudo_remainder(&r0, &r1)?;
    r0 = r1;
    r1 = remainder;
  }
  None
}

/// Compute pseudo-remainder of polynomial division
fn poly_pseudo_remainder(a: &[i128], b: &[i128]) -> Option<Vec<i128>> {
  if b.is_empty() || b.iter().all(|&c| c == 0) {
    return None;
  }
  let mut rem = a.to_vec();
  let b_lead = *b.last()?;
  let b_deg = b.len() - 1;

  while rem.len() > b.len()
    || (rem.len() == b.len() && !rem.iter().all(|&c| c == 0))
  {
    while rem.last() == Some(&0) && rem.len() > 1 {
      rem.pop();
    }
    if rem.len() < b.len() {
      break;
    }
    let rem_lead = *rem.last()?;
    let rem_deg = rem.len() - 1;
    if rem_deg < b_deg {
      break;
    }
    let shift = rem_deg - b_deg;
    // Multiply remainder by b_lead and subtract rem_lead * shifted b.
    // Use checked arithmetic so pathological inputs fall back to "no
    // pseudo-remainder found" instead of crashing in debug builds.
    for c in &mut rem {
      *c = c.checked_mul(b_lead)?;
    }
    for (i, &bc) in b.iter().enumerate() {
      let prod = rem_lead.checked_mul(bc)?;
      rem[i + shift] = rem[i + shift].checked_sub(prod)?;
    }
    // Trim trailing zeros
    while rem.last() == Some(&0) && rem.len() > 1 {
      rem.pop();
    }
  }

  // Simplify by GCD of coefficients
  let g = rem
    .iter()
    .copied()
    .filter(|&c| c != 0)
    .fold(0i128, gcd_i128);
  if g > 1 {
    rem = rem.iter().map(|c| c / g).collect();
  }
  Some(rem)
}

/// Exact polynomial division: returns quotient if a is divisible by b
pub fn poly_exact_divide(a: &[i128], b: &[i128]) -> Option<Vec<i128>> {
  if b.is_empty() || b.iter().all(|&c| c == 0) {
    return None;
  }
  let a_deg = a.len() as i128 - 1;
  let b_deg = b.len() as i128 - 1;
  if a_deg < b_deg {
    return None;
  }
  let mut remainder = a.to_vec();
  let mut quotient = vec![0i128; (a_deg - b_deg + 1) as usize];
  let lead_b = *b.last()?;
  if lead_b == 0 {
    return None;
  }

  for i in (0..quotient.len()).rev() {
    let rem_idx = i + b.len() - 1;
    if rem_idx >= remainder.len() {
      continue;
    }
    if remainder[rem_idx] % lead_b != 0 {
      return None;
    }
    let q = remainder[rem_idx] / lead_b;
    quotient[i] = q;
    for j in 0..b.len() {
      remainder[i + j] -= q * b[j];
    }
  }

  if remainder.iter().any(|&c| c != 0) {
    return None;
  }
  Some(quotient)
}

/// Whether `e` is a quotient by more than a number.
fn has_symbolic_denominator(e: &Expr) -> bool {
  let (_, denominator) = super::together::extract_num_den(e);
  !crate::functions::predicate_ast::is_numeric_q(&denominator)
}

/// The polynomial left when `input` lost its denominator has its numeric
/// content in front: `Cancel[(2 x^2 - 2)/(x - 1)]` is `2 (1 + x)`.
fn hoist_quotient_content(
  input: &Expr,
  result: Expr,
) -> Result<Expr, InterpreterError> {
  let terms = super::coefficient::collect_additive_terms(&result);
  let content = super::factor::rational_content(&terms);
  if terms.len() > 1
    && has_symbolic_denominator(input)
    && !has_symbolic_denominator(&result)
    && content.is_some_and(|(n, d, _)| n.abs() > 1 || d > 1)
  {
    super::factor_terms_ast(&[result])
  } else {
    Ok(result)
  }
}
