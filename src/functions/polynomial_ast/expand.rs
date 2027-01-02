use super::*;
use crate::functions::calculus_ast::simplify;

// ─── Expand ─────────────────────────────────────────────────────────

/// `expand` of an expression with infinities in it, which are single factors:
/// `(1 + x) (-Infinity)` is `-Infinity + x (-Infinity)`. `None` without any.
fn around_infinities(
  args: &[Expr],
  expand: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  fn named(e: &Expr, infinities: &std::cell::RefCell<Vec<Expr>>) -> Expr {
    if crate::functions::math_ast::infinity_direction(e).is_none() {
      return crate::syntax::map_children(e, &|c| named(c, infinities));
    }
    let mut known = infinities.borrow_mut();
    let at = known
      .iter()
      .position(|k| expr_to_string(k) == expr_to_string(e))
      .unwrap_or_else(|| {
        known.push(e.clone());
        known.len() - 1
      });
    id_expr(&format!("Expand`infinity{at}"))
  }
  let (first, rest) = args.split_first()?;
  if !["Infinity", "ComplexInfinity"].iter().any(|infinity| {
    crate::functions::polynomial_ast::expr_mentions_symbol(first, infinity)
  }) && !crate::functions::math_ast::expr_contains_head(
    first,
    "DirectedInfinity",
  ) {
    return None;
  }
  let infinities = std::cell::RefCell::default();
  let mut inner = vec![named(first, &infinities)];
  inner.extend(rest.iter().cloned());
  Some(expand(&inner).and_then(|expanded| {
    let back = infinities.borrow().iter().enumerate().fold(
      expanded,
      |e, (at, infinity)| {
        crate::syntax::substitute_variable(
          &e,
          &format!("Expand`infinity{at}"),
          infinity,
        )
      },
    );
    crate::evaluator::evaluate_expr_to_expr(&back)
  }))
}

/// Whether a factor or term of `e` is a sum to a power of 2^20 or more, which
/// wolframscript's `Expand` refuses.
pub(crate) fn has_boundless_power(e: &Expr) -> bool {
  let boundless = |n: &Expr| match n {
    Expr::Integer(n) => *n >= 1 << 20,
    Expr::BigInteger(n) => n.sign() == num_bigint::Sign::Plus,
    _ => false,
  };
  let terms = super::collect_additive_terms(e);
  if terms.len() > 1 {
    return terms.iter().any(has_boundless_power);
  }
  let factors = super::collect_multiplicative_factors(e);
  let sum = |e: &Expr| super::collect_additive_terms(e).len() > 1;
  factors.iter().any(|factor| {
    match crate::functions::symbolic_sums::as_power(factor) {
      Some((base, exponent)) => boundless(&exponent) && sum(&base),
      None => factors.len() > 1 && sum(factor) && has_boundless_power(factor),
    }
  })
}

pub(crate) fn report_boundless_power() {
  crate::emit_message(
    "Expand::lrgexp: Exponent is out of bounds for function Expand.",
  );
}

/// Expand[expr] - Expands products and positive integer powers
/// Expand[expr, Modulus -> n] - Expands and reduces coefficients modulo n
pub fn expand_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(e) = args.first()
    && has_boundless_power(e)
  {
    report_boundless_power();
    return Ok(unevaluated("Expand", args));
  }
  if let Some(expanded) = around_infinities(args, expand_ast) {
    return expanded;
  }
  if let [e] = args
    && !matches!(e, Expr::Rule { .. })
    && let Some(threaded) =
      super::through_statements(e, &|e| expand_ast(std::slice::from_ref(e)))
  {
    return crate::evaluator::evaluate_expr_to_expr(&threaded?);
  }
  expand_ast_inner(args).map(|e| match e {
    Expr::List(ref items) => Expr::List(
      items
        .iter()
        .map(|item| merge_integer_radical_terms(item.clone()))
        .collect(),
    ),
    e => merge_integer_radical_terms(e),
  })
}

/// A radical of an integer: `b^(p/q)` with `b > 1`, or `Sqrt[b]`.
fn is_integer_radical(f: &Expr) -> bool {
  let is_base = |b: &Expr| matches!(b, Expr::Integer(b) if *b > 1);
  match f {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      is_base(&args[0])
        && matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Rational")
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      is_base(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      is_base(left)
        && matches!(&**right, Expr::FunctionCall { name, .. } if name == "Rational")
    }
    _ => false,
  }
}

fn expand_ast_inner(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Expand expects 1 or 2 arguments".into(),
    ));
  }

  // A list of options is one of them each; anything else in it is a pattern.
  if let [e, spec @ Expr::List(items)] = args {
    let flat: Vec<&Expr> = items
      .iter()
      .flat_map(|item| match item {
        Expr::List(inner) => inner.iter().collect::<Vec<_>>(),
        other => vec![other],
      })
      .collect();
    let option_name = |rule: &Expr| match rule {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        Some(pattern.as_ref().clone())
      }
      _ => None,
    };
    let nested = items.iter().all(|item| matches!(item, Expr::List(_)));
    if !flat.is_empty() && flat.iter().all(|o| option_name(o).is_some()) {
      let unknown = flat.iter().filter_map(|o| option_name(o)).find(|o| {
        !matches!(o, Expr::Identifier(o)
          if o == "Modulus" || o == "Trig")
      });
      match unknown {
        None
          if flat.len() == 1
            && matches!(option_name(flat[0]), Some(Expr::Identifier(ref o))
              if o == "Modulus") =>
        {
          return expand_ast(&[e.clone(), flat[0].clone()]);
        }
        Some(unknown) if nested => {
          let shown = match e {
            Expr::List(parts) if !parts.is_empty() => &parts[0],
            e => e,
          };
          crate::emit_message(&crate::syntax::format_message_slots(
            "Expand::optx: Unknown option {} in {}.",
            &[
              &unknown,
              &unevaluated("Expand", &[shown.clone(), spec.clone()]),
            ],
          ));
          return Ok(unevaluated("Expand", args));
        }
        _ => return Ok(e.clone()),
      }
    }
  }

  // Parse options from second argument
  let modulus = if args.len() == 2 {
    super::polynomial_gcd::extract_modulus_option(&args[1])
  } else {
    None
  };
  let trig = args.len() == 2 && extract_trig_option(&args[1]);
  // Two-arg `Expand[expr, pattern]` (where the second arg is not an
  // option rule like `Modulus -> n` or `Trig -> True`) expands only
  // sub-expressions containing `pattern` and groups the resulting
  // Plus terms by ascending power of the pattern variable.
  // wolframscript:
  //   Expand[(x+a)^2 + (y+a)^2 + (x+y)*(x+a), y]
  //     → a^2 + x*(a + x) + (a + x)^2 + 2*a*y + (a + x)*y + y^2
  if args.len() == 2 && modulus.is_none() && !trig && is_pattern_arg(&args[1]) {
    return expand_with_pattern(&args[0], &args[1]);
  }

  // Thread over Lists
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        if modulus.is_some() {
          expand_ast(&[item.clone(), args[1].clone()])
        } else {
          expand_ast(std::slice::from_ref(item))
        }
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // Thread over Rules
  if let Expr::Rule {
    pattern,
    replacement,
  } = &args[0]
  {
    let expanded_pattern = expand_and_combine(pattern);
    let expanded_replacement = expand_and_combine(replacement);
    let result = rule_expr(expanded_pattern, expanded_replacement);
    if let Some(m) = modulus {
      return Ok(reduce_coefficients_mod(&result, m));
    }
    return Ok(result);
  }

  if let Some(m) = modulus
    && let Some(expanded) = expand_over_sums_modulo(&args[0], m)?
  {
    return Ok(expanded);
  }

  // Calls of undefined functions are opaque generators too, unless the
  // result is reduced modulo n below without being evaluated again.
  if modulus.is_none()
    && !trig
    && let Some(expanded) =
      super::poly_expand::expand_polynomial_with_kernels(&args[0])
  {
    return Ok(expanded);
  }
  let polynomial = super::poly_expand::expand_polynomial(&args[0]);
  // The fast path also gives up when a TimeConstrained / MemoryConstrained
  // limit runs out; the evaluation then unwinds instead of starting over.
  crate::evaluator::check_limits()?;
  let mut expanded = match polynomial {
    // Exact rational coefficients only: no radicals or numeric factors to fold.
    Some(polynomial) => polynomial,
    None => fold_term_numerics(&splitting_fractional_powers(|| {
      expand_and_combine(&args[0])
    })),
  };
  if trig {
    // Apply trig expansion: Sin[a+b] → Sin[a]Cos[b] + Cos[a]Sin[b], etc.
    expanded = crate::functions::math_ast::trig_expand_ast(&[expanded])
      .unwrap_or_else(|_| args[0].clone());
    // Re-expand after trig expansion to distribute products
    expanded = expand_and_combine(&expanded);
  }
  if let Some(m) = modulus {
    let expanded = super::polynomial_mod::without_fractions(&expanded, m)
      .unwrap_or(expanded);
    Ok(reduce_coefficients_mod(&expanded, m))
  } else {
    // The distributed terms are assembled in multiplication order; one
    // evaluation pass puts every product and the sum in canonical order:
    // `c*Sin[2*x] + Sin[x]*Sin[2*x]`, not `… + Sin[2*x]*Sin[x]`.
    Ok(crate::evaluator::evaluate_expr_to_expr(&expanded).unwrap_or(expanded))
  }
}

/// Fractions over sums are not split modulo `m`: those with the same
/// denominator are added, and both sides are expanded.
fn expand_over_sums_modulo(
  e: &Expr,
  m: i128,
) -> Result<Option<Expr>, InterpreterError> {
  let is_sum = |f: &Expr| {
    let base = crate::functions::symbolic_sums::as_power(f)
      .map_or_else(|| f.clone(), |(base, _)| base);
    collect_additive_terms(&base).len() > 1
  };
  let modulus =
    || rule_expr(Expr::Identifier("Modulus".to_string()), Expr::Integer(m));
  let reduced = |e: Expr| expand_ast(&[e, modulus()]);
  let mut rest = Vec::new();
  let mut fractions: Vec<(Expr, Vec<Expr>)> = Vec::new();
  for term in collect_additive_terms(e) {
    let (num, den) = super::together::extract_num_den(&term);
    if !collect_multiplicative_factors(&den).iter().any(is_sum) {
      rest.push(term);
      continue;
    }
    let same = fractions
      .iter_mut()
      .find(|(d, _)| crate::evaluator::expr_equal(d, &den));
    match same {
      Some((_, numerators)) => numerators.push(num),
      None => fractions.push((den, vec![num])),
    }
  }
  if fractions.is_empty() {
    return Ok(None);
  }
  let mut terms = Vec::new();
  if !rest.is_empty() {
    terms.push(reduced(plus(rest))?);
  }
  for (den, numerators) in fractions {
    let den = reduced(den)?;
    if is_zero_expr(&den) {
      return Ok(None);
    }
    terms.push(div2(reduced(plus(numerators))?, den));
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(terms)).map(Some)
}

/// Terms equal but for a radical of one integer, `b^r` against `b^s` with
/// `r - s` an integer, are like terms to Expand: they combine over the
/// smaller power (`a/Sqrt[3] + a Sqrt[3]` is `(4 a)/Sqrt[3]`,
/// `2^(1/3) + 2^(4/3)` is `3*2^(1/3)`). Plain Plus leaves them apart.
fn merge_integer_radical_terms(expr: Expr) -> Expr {
  let Expr::FunctionCall { name, args: terms } = &expr else {
    return expr;
  };
  if name != "Plus" {
    return expr;
  }
  // Only terms holding such a radical can merge, and it takes two of them:
  // look for those before taking every term of a long sum apart.
  let has_radical = |t: &Expr| match t {
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(is_integer_radical)
    }
    other => is_integer_radical(other),
  };
  if terms.iter().filter(|t| has_radical(t)).take(2).count() < 2 {
    return expr;
  }
  // A term as (numeric coefficient, other factors, b, p/q) when it holds
  // exactly one radical of a positive integer.
  let split = |t: &Expr| -> Option<(Expr, Vec<Expr>, i128, (i128, i128))> {
    let factors: Vec<Expr> = match t {
      Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
      other => vec![other.clone()],
    };
    let mut coeff = Expr::Integer(1);
    let mut rest = Vec::new();
    let mut radical = None;
    for f in factors {
      let pow = match &f {
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          Some((args[0].clone(), args[1].clone()))
        }
        Expr::FunctionCall { name, args }
          if name == "Sqrt" && args.len() == 1 =>
        {
          Some((
            args[0].clone(),
            crate::functions::math_ast::make_rational(1, 2),
          ))
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => Some(((**left).clone(), (**right).clone())),
        _ => None,
      };
      if let Some((Expr::Integer(b), Expr::FunctionCall { name: rn, args: ra })) =
        &pow
        && *b > 1
        && rn == "Rational"
        && let [Expr::Integer(p), Expr::Integer(q)] = ra.as_slice()
      {
        if radical.is_some() {
          return None;
        }
        radical = Some((*b, (*p, *q)));
        continue;
      }
      if crate::functions::predicate_ast::is_numeric_q(&f)
        && crate::functions::math_ast::expr_to_rational(&f).is_some()
        || matches!(f, Expr::Integer(_))
      {
        coeff = call("Times", vec![coeff, f]);
        continue;
      }
      rest.push(f);
    }
    let (b, e) = radical?;
    Some((coeff, rest, b, e))
  };
  // Group by (other factors, base, fractional part of the exponent).
  let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
  let mut parts = Vec::with_capacity(terms.len());
  for (i, t) in terms.iter().enumerate() {
    let part = split(t);
    if let Some((_, rest, b, (p, q))) = &part {
      let key = format!(
        "{}|{b}|{}/{q}",
        rest
          .iter()
          .map(expr_to_string)
          .collect::<Vec<_>>()
          .join("*"),
        p.rem_euclid(*q)
      );
      match groups.iter_mut().find(|(k, _)| *k == key) {
        Some((_, members)) => members.push(i),
        None => groups.push((key, vec![i])),
      }
    }
    parts.push(part);
  }
  if groups.iter().all(|(_, m)| m.len() < 2) {
    return expr;
  }
  let mut merged_into: Vec<Option<usize>> = vec![None; terms.len()];
  let mut new_terms: Vec<Expr> = Vec::new();
  for (_, members) in groups.iter().filter(|(_, m)| m.len() >= 2) {
    let (_, rest, b, _) = parts[members[0]].clone().unwrap();
    // The smallest exponent p/q of the group.
    let (pm, qm) = members
      .iter()
      .map(|&i| parts[i].as_ref().unwrap().3)
      .min_by(|(p1, q1), (p2, q2)| (p1 * q2).cmp(&(p2 * q1)))
      .unwrap();
    let coeff_sum: Vec<Expr> = members
      .iter()
      .map(|&i| {
        let (c, _, _, (p, q)) = parts[i].clone().unwrap();
        // b^(p/q - pm/qm) is an integer power of b.
        let k = (p * qm - pm * q) / (q * qm);
        call(
          "Times",
          vec![c, call("Power", vec![Expr::Integer(b), Expr::Integer(k)])],
        )
      })
      .collect();
    let mut factors = vec![call("Plus", coeff_sum)];
    factors.extend(rest);
    factors.push(call(
      "Power",
      vec![
        Expr::Integer(b),
        crate::functions::math_ast::make_rational(pm, qm),
      ],
    ));
    for &i in members {
      merged_into[i] = Some(new_terms.len());
    }
    new_terms.push(call("Times", factors));
  }
  let mut all: Vec<Expr> = terms
    .iter()
    .zip(&merged_into)
    .filter(|(_, m)| m.is_none())
    .map(|(t, _)| t.clone())
    .collect();
  all.extend(new_terms);
  crate::evaluator::evaluate_expr_to_expr(&call("Plus", all)).unwrap_or(expr)
}

/// True when the 2nd argument to `Expand[expr, …]` is a value to match
/// against (a pattern), not an option rule like `Modulus -> n` or
/// `Trig -> True`.
fn is_pattern_arg(e: &Expr) -> bool {
  if matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. }) {
    return false;
  }
  if let Expr::FunctionCall { name, .. } = e
    && (name == "Rule" || name == "RuleDelayed")
  {
    return false;
  }
  true
}

/// True when a sub-expression of `expr` matches `pat` (`x`, `_Symbol`,
/// `x | a`), as `!FreeQ[expr, pat]`. Used to decide whether
/// `Expand[expr, pat]` should distribute a Times/Power over an inner
/// Plus.
fn contains_pattern(expr: &Expr, pat: &Expr) -> bool {
  if crate::evaluator::pattern_matching::match_pattern(expr, pat).is_some() {
    return true;
  }
  match expr {
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| contains_pattern(a, pat))
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_pattern(left, pat) || contains_pattern(right, pat)
    }
    Expr::UnaryOp { operand, .. } => contains_pattern(operand, pat),
    Expr::List(items) => items.iter().any(|a| contains_pattern(a, pat)),
    _ => false,
  }
}

/// `Expand[expr, pat]`: the parts of `expr` free of `pat` are kept as they
/// are, every other part is expanded. Each largest compound part free of
/// `pat` is held as a fresh symbol while `Expand` runs:
/// `Expand[(1 + x)^2 (1 + y)^2, y]` is
/// `(1 + x)^2 + 2 (1 + x)^2 y + (1 + x)^2 y^2`.
fn expand_with_pattern(
  expr: &Expr,
  pat: &Expr,
) -> Result<Expr, InterpreterError> {
  let context = expr_to_string(expr);
  let mut frozen: Vec<(Expr, Expr)> = Vec::new();
  let held = freeze_free_parts(expr, pat, &context, &mut frozen);
  let expanded = expand_ast(&[held])?;
  let restored = frozen.iter().fold(expanded, |e, (symbol, part)| {
    super::substitute_expr(&e, symbol, part)
  });
  crate::evaluator::evaluate_expr_to_expr(&restored)
}

/// Replace each largest compound part of `e` free of `pat` by a fresh
/// symbol, recording the pairs in `frozen`.
fn freeze_free_parts(
  e: &Expr,
  pat: &Expr,
  context: &str,
  frozen: &mut Vec<(Expr, Expr)>,
) -> Expr {
  let atom = matches!(
    e,
    Expr::Identifier(_)
      | Expr::Constant(_)
      | Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
  ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational");
  if atom {
    return e.clone();
  }
  if !contains_pattern(e, pat) {
    if let Some((symbol, _)) = frozen
      .iter()
      .find(|(_, part)| crate::evaluator::pattern_matching::expr_equal(part, e))
    {
      return symbol.clone();
    }
    let mut k = frozen.len();
    let mut name = format!("WoxiExpandHeld{k}");
    while context.contains(&name) {
      k += 1000;
      name = format!("WoxiExpandHeld{k}");
    }
    let symbol = Expr::Identifier(name);
    frozen.push((symbol.clone(), e.clone()));
    return symbol;
  }
  let frozen_cell = std::cell::RefCell::new(std::mem::take(frozen));
  let mapped = crate::syntax::map_children(e, &|c| {
    freeze_free_parts(c, pat, context, &mut frozen_cell.borrow_mut())
  });
  *frozen = frozen_cell.into_inner();
  mapped
}

/// Extract Trig -> True from an option argument
fn extract_trig_option(opt: &Expr) -> bool {
  if let Expr::Rule {
    pattern,
    replacement,
  } = opt
    && let Expr::Identifier(s) = pattern.as_ref()
    && s == "Trig"
  {
    return matches!(replacement.as_ref(), Expr::Identifier(v) if v == "True");
  }
  if let Expr::FunctionCall { name, args } = opt
    && (name == "Rule" || name == "RuleDelayed")
    && args.len() == 2
    && let Expr::Identifier(s) = &args[0]
    && s == "Trig"
  {
    return matches!(&args[1], Expr::Identifier(v) if v == "True");
  }
  false
}

/// Reduce all integer coefficients in an expression modulo m,
/// dropping terms where coefficient becomes 0. Recurses into Times and Power
/// arguments so `Modulus -> m` also applies to denominator coefficients
/// (e.g. `ExpandAll[(1+a)^6 / (x+y)^3, Modulus->3]`).
fn reduce_coefficients_mod(expr: &Expr, m: i128) -> Expr {
  match expr {
    Expr::Integer(n) => {
      let r = n.rem_euclid(m);
      Expr::Integer(r)
    }
    // a + b + ... → reduce each term, drop zeros
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left: _,
      right: _,
    } => {
      // Collect all additive terms
      let terms = collect_additive_terms(expr);
      let reduced: Vec<Expr> = terms
        .into_iter()
        .map(|t| reduce_term_mod(&t, m))
        .filter(|t| !is_zero_expr(t))
        .collect();
      if reduced.is_empty() {
        return Expr::Integer(0);
      }
      build_mod_sum(reduced)
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let reduced: Vec<Expr> = args
        .iter()
        .map(|t| reduce_term_mod(t, m))
        .filter(|t| !is_zero_expr(t))
        .collect();
      if reduced.is_empty() {
        return Expr::Integer(0);
      }
      build_mod_sum(reduced)
    }
    // Times: recurse into each factor so nested Plus subexpressions
    // (e.g. `(x+y)^3` in a denominator) also get mod-reduced. Collapse to
    // 0 if any factor reduces to 0.
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let l = reduce_coefficients_mod(left, m);
      let r = reduce_coefficients_mod(right, m);
      if is_zero_expr(&l) || is_zero_expr(&r) {
        return Expr::Integer(0);
      }
      times2(l, r)
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let reduced: Vec<Expr> =
        args.iter().map(|a| reduce_coefficients_mod(a, m)).collect();
      if reduced.iter().any(is_zero_expr) {
        return Expr::Integer(0);
      }
      times(reduced)
    }
    // Power: only reduce the base (the exponent is a structural integer).
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => pow2(reduce_coefficients_mod(left, m), *right.clone()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      pow(reduce_coefficients_mod(&args[0], m), args[1].clone())
    }
    _ => reduce_term_mod(expr, m),
  }
}

/// Reduce a single term's coefficient mod m
fn reduce_term_mod(term: &Expr, m: i128) -> Expr {
  match term {
    Expr::Integer(n) => {
      let r = n.rem_euclid(m);
      Expr::Integer(r)
    }
    // c * rest → (c mod m) * (rest with mod reduction applied recursively).
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if let Expr::Integer(c) = left.as_ref() {
        let r = c.rem_euclid(m);
        if r == 0 {
          return Expr::Integer(0);
        }
        let right_reduced = reduce_coefficients_mod(right, m);
        if is_zero_expr(&right_reduced) {
          return Expr::Integer(0);
        }
        if r == 1 {
          return right_reduced;
        }
        return times2(Expr::Integer(r), right_reduced);
      }
      // Non-Integer leading factor: just recurse into both sides.
      let l = reduce_coefficients_mod(left, m);
      let r = reduce_coefficients_mod(right, m);
      if is_zero_expr(&l) || is_zero_expr(&r) {
        return Expr::Integer(0);
      }
      times2(l, r)
    }
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      if let Expr::Integer(c) = &args[0] {
        let r = c.rem_euclid(m);
        if r == 0 {
          return Expr::Integer(0);
        }
        let mut new_args: Vec<Expr> = args[1..]
          .iter()
          .map(|a| reduce_coefficients_mod(a, m))
          .collect();
        if new_args.iter().any(is_zero_expr) {
          return Expr::Integer(0);
        }
        if r == 1 {
          if new_args.len() == 1 {
            return new_args.into_iter().next().unwrap();
          }
          return times(new_args);
        }
        new_args.insert(0, Expr::Integer(r));
        return times(new_args);
      }
      // Non-Integer leading factor: recurse into each arg.
      let reduced: Vec<Expr> =
        args.iter().map(|a| reduce_coefficients_mod(a, m)).collect();
      if reduced.iter().any(is_zero_expr) {
        return Expr::Integer(0);
      }
      times(reduced)
    }
    // Plus or Power (which can contain integer coefficients in a subtree)
    // → defer to the recursive mod reducer.
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Power,
      ..
    } => reduce_coefficients_mod(term, m),
    Expr::FunctionCall { name, .. } if name == "Plus" || name == "Power" => {
      reduce_coefficients_mod(term, m)
    }
    // Atoms and other expression kinds → return unchanged.
    _ => term.clone(),
  }
}

fn is_zero_expr(expr: &Expr) -> bool {
  matches!(expr, Expr::Integer(0))
}

fn build_mod_sum(terms: Vec<Expr>) -> Expr {
  if terms.is_empty() {
    return Expr::Integer(0);
  }
  if terms.len() == 1 {
    return terms.into_iter().next().unwrap();
  }
  let mut iter = terms.into_iter();
  let first = iter.next().unwrap();
  iter.fold(first, plus2)
}

/// Expand an expression and combine like terms.
pub fn expand_and_combine(expr: &Expr) -> Expr {
  if let Some(result) = super::poly_expand::expand_polynomial(expr) {
    return result;
  }
  let expanded = expand_expr(expr);
  let terms = collect_additive_terms(&expanded);
  let combined = combine_and_build(&terms);
  // Multiplying out can leave a sum as a coefficient factor: squaring
  // `Sqrt[a + b] x` evaluates to `(a + b) x^2`. Distribute it once more so
  // it merges with the other `x^2` terms.
  if collect_additive_terms(&combined)
    .iter()
    .any(|term| collect_multiplicative_factors(term).iter().any(is_sum))
  {
    let terms = collect_additive_terms(&expand_expr(&combined));
    return combine_and_build(&terms);
  }
  combined
}

/// Build a sum from distributed terms, collapsing like ones first — but only
/// once there are enough of them for that to pay for itself.
///
/// `distribute_product` multiplies out a product of sums, so a *nested*
/// product multiplies the term count at every level. Combining only at the
/// top (in `expand_and_combine`) therefore materializes the product of every
/// level's term count even when almost all of it cancels immediately after.
/// Expanding the Newton form `a0 + (x-x0)(a1 + (x-x1)(a2 + …))` that
/// `InterpolatingPolynomial` returns is the worst case: at degree 10, with a
/// single symbolic ordinate, it built ~130000 terms for a result with 21 —
/// 68s, against 11s at degree 9 and 0.8s at 8. Combining after each
/// multiplication bounds the intermediate by the number of *distinct
/// monomials* instead, which takes the same expansion to 0.2s.
///
/// The threshold keeps small products on the old path verbatim. Combining is
/// idempotent with the `combine_and_build` the caller already ends with, so
/// it cannot change the final form, but it does canonically reorder an
/// intermediate — and for a handful of terms that costs more than the blowup
/// it avoids.
fn combine_like_terms(terms: Vec<Expr>) -> Expr {
  const COMBINE_THRESHOLD: usize = 16;
  if terms.len() < COMBINE_THRESHOLD {
    return build_sum(terms);
  }
  combine_unordered(&terms)
}

/// Recursively expand an expression.
pub fn expand_expr(expr: &Expr) -> Expr {
  // Under a limit that ran out nothing merges any more: give the input
  // back instead of multiplying out ever more terms.
  if crate::evaluator::limit_reached() {
    return expr.clone();
  }
  match expr {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Constant(_)
    | Expr::Identifier(_)
    | Expr::Slot(_) => expr.clone(),

    // `n/(sum)^k` becomes the canonical `n * (sum)^-k` with the base intact,
    // instead of a quotient over the EXPANDED power. Expanding the denominator
    // destroys the shared base `Together` needs to take the LCM of a sum's
    // denominators: `n1/(x^2+y^2+z^2)^5 + … + n5/(x^2+y^2+z^2)^9` turned into
    // five *coprime-looking* polynomials, so Together combined over their
    // PRODUCT (degree 70) instead of their LCM (degree 18) and the numerator
    // expansion overflowed even the 512 MB interpreter stack (issue #426).
    // wolframscript leaves the denominator alone as well:
    // `Expand[(a+b)/(x+y)^2]` is `a/(x+y)^2 + b/(x+y)^2`.
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let num_exp = expand_expr(left);
      match sum_power_exponent(right) {
        Some((base, n)) => {
          distribute_product(&num_exp, &pow2(base, Expr::Integer(-n)))
        }
        // Expand leaves a denominator as written: `Expand[x/(2 (a + b) +
        // c)]` is `x/(2*(a + b) + c)` (ExpandDenominator expands it).
        None => div2(num_exp, *right.clone()),
      }
    }

    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if let Some(expanded) = expand_fractional_power(left, right) => expanded,

    // Any other power with a non-integer exponent is no product to multiply out:
    // its base stays as written (`((1 - p)/p)^n`, `Sqrt[a (b + c)]`), and
    // nor is a denominator, a negative power (`(2 (a + b) + c)^-2`).
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      right,
      ..
    } if !matches!(right.as_ref(), Expr::Integer(n) if *n >= 0) => expr.clone(),
    Expr::BinaryOp { op, left, right } => {
      let left_exp = expand_expr(left);
      let right_exp = expand_expr(right);
      match op {
        BinaryOperator::Plus => plus2(left_exp, right_exp),
        BinaryOperator::Minus => minus2(left_exp, right_exp),
        BinaryOperator::Times => distribute_product(&left_exp, &right_exp),
        BinaryOperator::Power => {
          // (sum)^n where n is positive integer
          if let Expr::Integer(n) = &right_exp
            && *n >= 2
            && is_sum(&left_exp)
          {
            return expand_power(&left_exp, *n);
          }
          // (num/den)^n → expand(num^n) / den^n
          if let Expr::Integer(n) = &right_exp
            && *n >= 2
            && let Expr::BinaryOp {
              op: BinaryOperator::Divide,
              left: num,
              right: den,
            } = &left_exp
          {
            let num_expanded =
              expand_and_combine(&pow2(*num.clone(), Expr::Integer(*n)));
            let den_power =
              expand_and_combine(&pow2(*den.clone(), Expr::Integer(*n)));
            return distribute_product(
              &num_expanded,
              &pow2(den_power, Expr::Integer(-1)),
            );
          }
          // (product)^n → distribute power to each factor: (a*b)^n → a^n * b^n
          if let Expr::Integer(n) = &right_exp
            && *n >= 2
            && is_product(&left_exp)
          {
            let factors = collect_multiplicative_factors(&left_exp);
            let powered: Vec<Expr> = factors
              .into_iter()
              .map(|f| expand_and_combine(&pow2(f, Expr::Integer(*n))))
              .collect();
            let mut result = powered[0].clone();
            for f in &powered[1..] {
              result = distribute_product(&result, f);
            }
            return result;
          }
          // Try to simplify Power (e.g. I^2 → -1, Sqrt[x]^2 → x)
          if let Ok(simplified) = crate::functions::math_ast::power_ast(&[
            left_exp.clone(),
            right_exp.clone(),
          ]) {
            // Only use simplified result if it actually simplified
            if !matches!(
              &simplified,
              Expr::BinaryOp {
                op: BinaryOperator::Power,
                ..
              }
            ) {
              return simplified;
            }
          }
          pow2(left_exp, right_exp)
        }
        _ => binop(*op, left_exp, right_exp),
      }
    }

    Expr::UnaryOp { op, operand } => {
      let operand_exp = expand_expr(operand);
      match op {
        UnaryOperator::Minus => {
          // Distribute minus over sums
          let terms = collect_additive_terms(&operand_exp);
          let negated: Vec<Expr> =
            terms.into_iter().map(|t| negate_term(&t)).collect();
          build_sum(negated)
        }
        UnaryOperator::Not => Expr::UnaryOp {
          op: *op,
          operand: Box::new(operand_exp),
        },
      }
    }

    Expr::Comparison {
      operands,
      operators,
    } => {
      let expanded_operands: Vec<Expr> =
        operands.iter().map(expand_and_combine).collect();
      Expr::Comparison {
        operands: expanded_operands,
        operators: operators.clone(),
      }
    }

    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" => {
        let expanded_args: Vec<Expr> = args.iter().map(expand_expr).collect();
        let mut all_terms = Vec::new();
        for a in &expanded_args {
          all_terms.extend(collect_additive_terms(a));
        }
        build_sum(all_terms)
      }
      "Times" => {
        let expanded_args: Vec<Expr> = args.iter().map(expand_expr).collect();
        if expanded_args.is_empty() {
          return Expr::Integer(1);
        }
        let mut result = expanded_args[0].clone();
        for a in &expanded_args[1..] {
          result = distribute_product(&result, a);
        }
        result
      }
      "Power"
        if args.len() == 2
          && let Some(expanded) =
            expand_fractional_power(&args[0], &args[1]) =>
      {
        expanded
      }
      "Power"
        if args.len() == 2
          && !matches!(args[1], Expr::Integer(n) if n >= 0) =>
      {
        expr.clone()
      }
      "Power" if args.len() == 2 => {
        let base = expand_expr(&args[0]);
        let exp = expand_expr(&args[1]);
        if let Expr::Integer(n) = &exp
          && *n >= 2
          && is_sum(&base)
        {
          return expand_power(&base, *n);
        }
        // (num/den)^n → expand(num^n) / den^n
        if let Expr::Integer(n) = &exp
          && *n >= 2
          && let Expr::BinaryOp {
            op: BinaryOperator::Divide,
            left: num,
            right: den,
          } = &base
        {
          let num_expanded =
            expand_and_combine(&pow2(*num.clone(), Expr::Integer(*n)));
          let den_power =
            expand_and_combine(&pow2(*den.clone(), Expr::Integer(*n)));
          return distribute_product(
            &num_expanded,
            &pow2(den_power, Expr::Integer(-1)),
          );
        }
        // (product)^n → distribute power to each factor: (a*b)^n → a^n * b^n
        if let Expr::Integer(n) = &exp
          && *n >= 2
          && is_product(&base)
        {
          let factors = collect_multiplicative_factors(&base);
          let powered: Vec<Expr> = factors
            .into_iter()
            .map(|f| expand_and_combine(&pow2(f, Expr::Integer(*n))))
            .collect();
          let mut result = powered[0].clone();
          for f in &powered[1..] {
            result = distribute_product(&result, f);
          }
          return result;
        }
        pow(base, exp)
      }
      _ => expr.clone(),
    },

    _ => expr.clone(),
  }
}

/// Check if an expression is a product (Times) with multiple factors.
fn is_product(expr: &Expr) -> bool {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => true,
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      true
    }
    _ => false,
  }
}

/// `(sum)^n` with an explicit integer exponent `n >= 2` → `(sum, n)`. This is
/// the denominator shape whose base must survive expansion (see the `Divide`
/// arm of `expand_expr`).
pub(crate) fn sum_power_exponent(expr: &Expr) -> Option<(Expr, i128)> {
  let (base, exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (args.first()?, args.get(1)?)
    }
    _ => return None,
  };
  match exp {
    Expr::Integer(n) if *n >= 2 && is_sum(base) => Some((base.clone(), *n)),
    _ => None,
  }
}

/// Check if an expression is a sum (Plus).
pub fn is_sum(expr: &Expr) -> bool {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    } => true,
    Expr::FunctionCall { name, .. } if name == "Plus" => true,
    _ => false,
  }
}

/// Distribute the product of two expanded expressions.
/// If either is a sum, produce all cross-products.
fn distribute_product(left: &Expr, right: &Expr) -> Expr {
  if crate::evaluator::limit_reached() {
    return times2(left.clone(), right.clone());
  }
  let left_terms = collect_additive_terms(left);
  let right_terms = collect_additive_terms(right);

  if left_terms.len() == 1 && right_terms.len() == 1 {
    // Neither is a sum — just multiply
    return multiply_terms(&left_terms[0], &right_terms[0]);
  }

  let mut result_terms = Vec::new();
  for l in &left_terms {
    for r in &right_terms {
      result_terms.push(multiply_terms(l, r));
    }
  }
  combine_like_terms(result_terms)
}

/// Multiply two non-sum terms (individual monomials).
fn multiply_terms(a: &Expr, b: &Expr) -> Expr {
  // Handle negation
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = a
  {
    return negate_term(&multiply_terms(operand, b));
  }
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = b
  {
    return negate_term(&multiply_terms(a, operand));
  }

  match (a, b) {
    (Expr::Integer(1), _) => b.clone(),
    (_, Expr::Integer(1)) => a.clone(),
    (Expr::Integer(0), _) | (_, Expr::Integer(0)) => Expr::Integer(0),
    // Promote to BigInteger on i128 overflow instead of panicking.
    (Expr::Integer(x), Expr::Integer(y)) => match x.checked_mul(*y) {
      Some(p) => Expr::Integer(p),
      None => Expr::BigInteger(BigInt::from(*x) * BigInt::from(*y)),
    },
    (Expr::Real(x), Expr::Real(y)) => Expr::Real(x * y),
    (Expr::Integer(x), Expr::Real(y)) | (Expr::Real(y), Expr::Integer(x)) => {
      Expr::Real(*x as f64 * y)
    }
    _ => {
      // Combine like bases: x * x → x^2, x^a * x^b → x^(a+b)
      let mut a_factors = collect_multiplicative_factors(a);
      let b_factors = collect_multiplicative_factors(b);
      a_factors.extend(b_factors);
      combine_product_factors(&a_factors)
    }
  }
}

/// Combine multiplicative factors, merging like bases into powers.
/// [x, x, y] → x^2 * y
/// True for an exact/inexact numeric scalar (Integer, BigInteger, Real, or a
/// literal Rational).
fn is_numeric_scalar(e: &Expr) -> bool {
  match e {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!(args[0], Expr::Integer(_) | Expr::BigInteger(_))
        && matches!(args[1], Expr::Integer(_) | Expr::BigInteger(_))
    }
    // A quotient of numeric literals is a number too: expansion builds
    // `Divide` nodes (e.g. the leading-coefficient ratio in
    // PolynomialReduce) that never went through the evaluator's
    // Rational normalization.
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => is_numeric_scalar(left) && is_numeric_scalar(right),
    _ => false,
  }
}

/// Post-process an expanded result: inside each additive term, fold all
/// numeric scalar factors (Integer/Real/Rational) into one coefficient, so a
/// value-correct-but-unnormalized monomial like `Times[-2, 15/4, x]` becomes
/// `-15/2 x`. Only terms with two or more numeric factors are rewritten;
/// every other term is returned byte-identical, so the canonical forms that
/// existing Expand output relies on are preserved. This runs ONLY on Expand's
/// own output, leaving the shared `combine_product_factors` (used by Simplify)
/// untouched.
fn fold_term_numerics(expr: &Expr) -> Expr {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let folded = plus2(fold_term_numerics(left), fold_term_numerics(right));
      resort_radical_sum(&folded)
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let folded = plus(args.iter().map(fold_term_numerics).collect());
      resort_radical_sum(&folded)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => negate_term(&fold_term_numerics(operand)),
    _ if is_product(expr) => {
      let factors = collect_multiplicative_factors(expr);
      // A term carrying numeric radicals re-runs through the Times
      // evaluator: two radicals merge into one canonical radical
      // (Sqrt[26]*Sqrt[7] → Sqrt[182]; differential fuzzer, seed
      // 6493139821400918028), and a radical coefficient takes its
      // canonical place before symbols (3*Sqrt[2]*x, not 3*x*Sqrt[2]) —
      // all wolframscript-verified.
      let radicals = factors.iter().filter(|f| is_numeric_radical(f)).count();
      if (radicals >= 2 || (radicals == 1 && factors.len() >= 2))
        && let Ok(merged) =
          crate::evaluator::evaluate_function_call_ast("Times", &factors)
      {
        return merged;
      }
      if factors.iter().filter(|f| is_numeric_scalar(f)).count() < 2 {
        return expr.clone();
      }
      let mut coeff = Expr::Integer(1);
      let mut rest: Vec<Expr> = Vec::new();
      for f in &factors {
        if is_numeric_scalar(f) {
          coeff = multiply_numeric_coeff(&coeff, f);
        } else {
          rest.push(f.clone());
        }
      }
      let mut out: Vec<Expr> = Vec::new();
      if !matches!(coeff, Expr::Integer(1)) {
        out.push(coeff);
      }
      out.extend(rest);
      build_product(out)
    }
    _ => expr.clone(),
  }
}

/// Re-sort a sum through the Plus evaluator when any term carries a
/// numeric radical: Expand's exponent-map term sort doesn't know the
/// canonical radical order, so Sqrt[2]*(Sqrt[5]+Sqrt[7]) + Sqrt[3]*(…)
/// would come out as Sqrt[10] + Sqrt[15] + Sqrt[14] + Sqrt[21]
/// (wolframscript: Sqrt[10] + Sqrt[14] + Sqrt[15] + Sqrt[21]). Sums
/// without radicals are returned byte-identical.
fn resort_radical_sum(sum: &Expr) -> Expr {
  let has_radical = |term: &Expr| {
    is_numeric_radical(term)
      || collect_multiplicative_factors(term)
        .iter()
        .any(is_numeric_radical)
  };
  let terms = collect_additive_terms(sum);
  if terms.len() < 2 || !terms.iter().any(has_radical) {
    return sum.clone();
  }
  crate::evaluator::evaluate_function_call_ast("Plus", &terms)
    .unwrap_or_else(|_| sum.clone())
}

/// A radical over an exact numeric radicand — Sqrt[26], 26^(1/2),
/// (2/15)^(3/2) — whose product with another such radical merges into one
/// canonical radical.
fn is_numeric_radical(e: &Expr) -> bool {
  let exact_numeric = |x: &Expr| {
    matches!(x, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(x, Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2)
  };
  let rational_exp = |x: &Expr| {
    matches!(x, Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2)
  };
  match e {
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      exact_numeric(&args[0])
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      exact_numeric(&args[0]) && rational_exp(&args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => exact_numeric(left) && rational_exp(right),
    _ => false,
  }
}

fn combine_product_factors(factors: &[Expr]) -> Expr {
  // Group factors by base, sum exponents
  let mut base_exps: Vec<(String, Expr, Expr)> = Vec::new(); // (sort_key, base, exponent)
  let mut numeric_coeff = Expr::Integer(1);

  for f in factors {
    match f {
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => {
        numeric_coeff = multiply_exprs(&numeric_coeff, f);
      }
      _ => {
        let (base, exp) = extract_base_and_exp(f);
        let key = expr_to_string(&base);
        if let Some(entry) = base_exps.iter_mut().find(|(k, _, _)| *k == key) {
          entry.2 = add_exprs(&entry.2, &exp);
        } else {
          base_exps.push((key, base, exp));
        }
      }
    }
  }

  // Build result
  let mut result_factors: Vec<Expr> = Vec::new();
  if !matches!(&numeric_coeff, Expr::Integer(1)) {
    result_factors.push(numeric_coeff);
  }

  for (_, base, exp) in base_exps {
    let exp = simplify(exp);
    if matches!(&exp, Expr::Integer(0)) {
      continue; // x^0 = 1, skip
    }
    if matches!(&exp, Expr::Integer(1)) {
      result_factors.push(base);
    } else {
      // Try to evaluate the power (e.g. I^2 → -1)
      if let Ok(simplified) =
        crate::functions::math_ast::power_ast(&[base.clone(), exp.clone()])
      {
        result_factors.push(simplified);
      } else {
        result_factors.push(pow2(base, exp));
      }
    }
  }

  if result_factors.is_empty() {
    Expr::Integer(1)
  } else {
    build_product(result_factors)
  }
}

/// Extract base and exponent from a factor.
pub fn extract_base_and_exp(expr: &Expr) -> (Expr, Expr) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (*left.clone(), *right.clone()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (args[0].clone(), args[1].clone())
    }
    _ => (expr.clone(), Expr::Integer(1)),
  }
}

/// Negate a term.
pub fn negate_term(t: &Expr) -> Expr {
  match t {
    Expr::Integer(n) => Expr::Integer(-n),
    Expr::Real(f) => Expr::Real(-f),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => *operand.clone(),
    _ => neg1(t.clone()),
  }
}

/// Claim the memory of the n-th power of a sum before multiplying it out:
/// the result holds at least n + 1 terms, so `(x - 1)^2^40` cannot be
/// expanded and fails with `General::nomem` instead of running forever.
/// False when the claim failed (the evaluation is being aborted).
pub(super) fn claim_power_expansion(n: u128) -> bool {
  crate::evaluator::reserve_memory(
    n.saturating_add(1)
      .saturating_mul(std::mem::size_of::<Expr>() as u128),
  )
  .is_ok()
}

thread_local! {
  /// Whether [`expand_fractional_power`] applies: only `Expand` itself takes
  /// fractional powers apart, not the functions that collect terms by it.
  static SPLIT_FRACTIONAL_POWERS: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

fn splitting_fractional_powers<T>(expand: impl FnOnce() -> T) -> T {
  let before = SPLIT_FRACTIONAL_POWERS.with(|s| s.replace(true));
  let result = expand();
  SPLIT_FRACTIONAL_POWERS.with(|s| s.set(before));
  result
}

/// `(1 + s)^(9/4)` as `(1 + s)^2 (1 + s)^(1/4)`, multiplied out: the whole
/// part of a fractional exponent beyond 1 of a sum, or that of a product or
/// power, `(x^2)^(-3/2)` as `x^-4 Sqrt[x^2]`.
fn expand_fractional_power(base: &Expr, exponent: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = exponent else {
    return None;
  };
  let ("Rational", [Expr::Integer(p), Expr::Integer(q)]) =
    (name.as_str(), args.as_slice())
  else {
    return None;
  };
  if p.abs() <= *q || !SPLIT_FRACTIONAL_POWERS.with(std::cell::Cell::get) {
    return None;
  }
  let root = crate::evaluator::evaluate_expr_to_expr(&pow2(
    base.clone(),
    crate::functions::math_ast::make_rational(p.rem_euclid(*q), *q),
  ))
  .ok()?;
  let expanded = expand_expr(base);
  if is_sum(&expanded) {
    return (*p > 0)
      .then(|| distribute_product(&expand_power(&expanded, p / q), &root))
      .map(|e| crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e));
  }
  let whole_powers = collect_multiplicative_factors(base).iter().all(|f| {
    !matches!(f, Expr::FunctionCall { name, args }
      if name == "Power"
        && matches!(args[1], Expr::Integer(..=0)))
      && !matches!(
        f,
        Expr::BinaryOp {
          op: BinaryOperator::Divide,
          ..
        }
      )
      && !matches!(f, Expr::BinaryOp { op: BinaryOperator::Power, right, .. }
        if matches!(right.as_ref(), Expr::Integer(..=0)))
  });
  let compound = collect_multiplicative_factors(base).len() > 1
    || crate::functions::symbolic_sums::as_power(base).is_some();
  if !compound
    || !whole_powers
    || crate::functions::predicate_ast::is_numeric_q(base)
  {
    return None;
  }
  let whole = crate::evaluator::evaluate_expr_to_expr(&pow2(
    base.clone(),
    Expr::Integer(p.div_euclid(*q)),
  ))
  .ok()?;
  crate::evaluator::evaluate_expr_to_expr(&times2(whole, root)).ok()
}

/// Expand (sum)^n by repeated distribution.
fn expand_power(base: &Expr, n: i128) -> Expr {
  if n == 0 {
    return Expr::Integer(1);
  }
  if n == 1 {
    return base.clone();
  }
  if !claim_power_expansion(n as u128) {
    return pow2(base.clone(), Expr::Integer(n));
  }
  if let Some(result) =
    super::poly_expand::expand_polynomial(&pow2(base.clone(), Expr::Integer(n)))
  {
    return result;
  }
  // Repeated multiplication, combining like terms after each step to keep
  // the expression manageable; only the result is put in canonical order.
  let mut result = base.clone();
  for _ in 1..n {
    // A resource limit that ran out leaves a partial result, which the
    // aborting constrained call discards.
    if crate::evaluator::limit_reached() {
      break;
    }
    result = distribute_product(&result, base);
    let terms = collect_additive_terms(&result);
    result = combine_unordered(&terms);
  }
  combine_and_build(&collect_additive_terms(&result))
}

/// Build a sum (BinaryOp::Plus chain) from terms.
pub fn build_sum(terms: Vec<Expr>) -> Expr {
  if terms.is_empty() {
    return Expr::Integer(0);
  }
  let mut iter = terms.into_iter();
  let mut result = iter.next().unwrap();
  for t in iter {
    // Handle negative terms: a + (-b) stays as BinaryOp::Plus with UnaryOp::Minus
    result = plus2(result, t);
  }
  result
}

/// Like terms merged: `(variable key, variable factors, summed coefficient)`
/// in first-seen order.
type MergedTerms = Vec<(String, Vec<Expr>, Expr)>;

fn merge_like_terms(terms: &[Expr]) -> MergedTerms {
  // Represent each term as (key, coefficient) where key identifies the "variable part"
  let mut term_map: MergedTerms = Vec::new(); // (sort_key, var_factors, coeff)
  // Side index from sort key to its slot in `term_map`. `term_map` stays a Vec
  // so first-seen order is preserved for the (stable) sort below; the index
  // only replaces the linear `find`, which made combining a dense expansion
  // quadratic — the multi-thousand-monomial intermediates of a `Together` over
  // high powers spent minutes here.
  let mut index: std::collections::HashMap<String, usize> =
    std::collections::HashMap::new();

  for term in terms {
    let (coeff, var_key, var_factors) = decompose_term(term);
    if let Some(&i) = index.get(&var_key) {
      term_map[i].2 = add_exprs(&term_map[i].2, &coeff);
    } else {
      index.insert(var_key.clone(), term_map.len());
      term_map.push((var_key, var_factors, coeff));
    }
  }
  term_map
}

/// The terms of merged like terms, zero ones dropped.
fn merged_term_exprs(term_map: MergedTerms) -> Vec<Expr> {
  let mut result_terms: Vec<Expr> = Vec::new();
  for (_, var_factors, coeff) in term_map {
    let mut coeff = simplify(coeff);
    // A merged coefficient is numeric; one still written as a sum of
    // radicals (`Sqrt[3]/3 - 1/Sqrt[3]`) is evaluated, so that terms which
    // cancel (or combine) are recognized — the structural simplification
    // above folds rationals only.
    if is_coefficient_sum(&coeff)
      && let Ok(evaluated) = crate::evaluator::evaluate_expr_to_expr(&coeff)
    {
      coeff = evaluated;
    }
    if matches!(&coeff, Expr::Integer(0)) {
      continue; // skip zero terms
    }
    if var_factors.is_empty() {
      // Constant term
      result_terms.push(coeff);
    } else if matches!(&coeff, Expr::Integer(1)) {
      // Coefficient is 1, just use the variable part
      let var_expr = build_product(var_factors);
      result_terms.push(var_expr);
    } else if matches!(&coeff, Expr::Integer(-1)) {
      let var_expr = build_product(var_factors);
      result_terms.push(negate_term(&var_expr));
    } else {
      let var_expr = build_product(var_factors);
      result_terms.push(multiply_exprs(&coeff, &var_expr));
    }
  }
  result_terms
}

/// Whether a merged coefficient is a sum (as `add_exprs` builds it).
fn is_coefficient_sum(coeff: &Expr) -> bool {
  matches!(
    coeff,
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    }
  ) || matches!(coeff, Expr::FunctionCall { name, .. } if name == "Plus")
}

/// Like terms merged, in no particular order: an intermediate of an
/// expansion, which `combine_and_build` puts in canonical order at the end.
/// Ordering every intermediate canonically (a `Plus` evaluation per
/// product) was most of the cost of expanding a product of large sums.
fn combine_unordered(terms: &[Expr]) -> Expr {
  build_sum(merged_term_exprs(merge_like_terms(terms)))
}

/// Combine like terms and sort, then build the final expression.
pub fn combine_and_build(terms: &[Expr]) -> Expr {
  let term_map = merge_like_terms(terms);

  // Sort terms using Wolfram's canonical ordering:
  // Reverse-variable lexicographic ascending — sort by last variable ascending,
  // then next-to-last ascending, etc. Constants come first naturally (all exponents 0).
  // Each term's exponents are worked out once, as (variable, exponent) pairs
  // in variable order, rather than for every comparison.
  let exponents: Vec<Vec<(String, i128)>> = term_map
    .iter()
    .map(|(_, va, _)| {
      let mut e: Vec<(String, i128)> =
        extract_exponent_map(va).into_iter().collect();
      e.sort();
      e
    })
    .collect();
  let mut order: Vec<usize> = (0..term_map.len()).collect();
  order.sort_by(|&i, &j| {
    let (ka, kb) = (&term_map[i].0, &term_map[j].0);
    // Constants first
    match (ka.is_empty(), kb.is_empty()) {
      (true, true) => return std::cmp::Ordering::Equal,
      (true, false) => return std::cmp::Ordering::Less,
      (false, true) => return std::cmp::Ordering::Greater,
      _ => {}
    }
    // Compare from the LAST variable (of the two terms' together) ascending,
    // then next-to-last ascending, etc.
    let (ea, eb) = (&exponents[i], &exponents[j]);
    let (mut x, mut y) = (ea.len(), eb.len());
    while x > 0 || y > 0 {
      let (pa, pb) = match (x.checked_sub(1), y.checked_sub(1)) {
        (Some(p), Some(q)) => match ea[p].0.cmp(&eb[q].0) {
          std::cmp::Ordering::Equal => {
            x -= 1;
            y -= 1;
            (ea[p].1, eb[q].1)
          }
          std::cmp::Ordering::Greater => {
            x -= 1;
            (ea[p].1, 0)
          }
          std::cmp::Ordering::Less => {
            y -= 1;
            (0, eb[q].1)
          }
        },
        (Some(p), None) => {
          x -= 1;
          (ea[p].1, 0)
        }
        (None, Some(q)) => {
          y -= 1;
          (0, eb[q].1)
        }
        (None, None) => break,
      };
      if pa != pb {
        return pa.cmp(&pb); // ascending
      }
    }
    std::cmp::Ordering::Equal
  });
  let mut slots: Vec<Option<(String, Vec<Expr>, Expr)>> =
    term_map.into_iter().map(Some).collect();
  let term_map: MergedTerms =
    order.into_iter().filter_map(|i| slots[i].take()).collect();

  // Build result terms
  let result_terms = merged_term_exprs(term_map);

  if result_terms.is_empty() {
    Expr::Integer(0)
  } else {
    // Use plus_ast for canonical Plus ordering (handles non-polynomial terms correctly)
    crate::functions::math_ast::plus_ast(&result_terms)
      .unwrap_or_else(|_| build_sum(result_terms))
  }
}

/// Sort variable factors using Wolfram canonical Times ordering:
/// atomic algebraic terms (identifiers, polynomial powers) come before
/// transcendental function calls (Sin, Cos, etc.). Within each priority
/// bucket, sort by `expr_to_string` for canonical ordering.
fn sort_var_factors_canonical(factors: &mut [Expr]) {
  // Wolfram's canonical Times ordering puts atoms (Identifier, Constant)
  // before compound function calls within the same priority bucket — so
  // `x*Derivative[1,1,1][f][…]` rather than `Derivative[…]*x`.
  fn factor_subpriority(e: &Expr) -> i32 {
    match e {
      Expr::Identifier(_) | Expr::Constant(_) => 0,
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        ..
      } => factor_subpriority(left),
      Expr::FunctionCall { name, args }
        if name == "Power" && !args.is_empty() =>
      {
        factor_subpriority(&args[0])
      }
      _ => 1,
    }
  }
  // Keyed once per factor: formatting each factor anew for every
  // comparison dominated the expansion of large products.
  factors.sort_by_cached_key(|e| {
    (
      crate::functions::math_ast::term_priority(e),
      factor_subpriority(e),
      expr_to_string(e),
    )
  });
}

/// Multiply two numeric coefficients, keeping rationals in normal form.
/// `multiply_exprs` only folds integers, so `2 * 1/2` would stay an
/// unevaluated `Times` and two terms that differ only in how their rational
/// coefficient is spelled would never combine.
fn multiply_numeric_coeff(a: &Expr, b: &Expr) -> Expr {
  if matches!(a, Expr::Integer(1)) {
    return b.clone();
  }
  if matches!(b, Expr::Integer(1)) {
    return a.clone();
  }
  crate::evaluator::evaluate_function_call_ast("Times", &[a.clone(), b.clone()])
    .unwrap_or_else(|_| multiply_exprs(a, b))
}

/// Decompose a term into (numeric_coefficient, sort_key, variable_factors).
/// E.g. 3*x^2*y → (3, "x^2*y", [x^2, y])
///      -x → (-1, "x^1", [x])
///      5 → (5, "", [])
pub(super) fn decompose_term(term: &Expr) -> (Expr, String, Vec<Expr>) {
  // A bare number — including a Rational or a quotient of numeric literals —
  // is a pure coefficient with an empty variable part, so `1/2` and `-1/2`
  // land in the same bucket as any other constant.
  if is_numeric_scalar(term) {
    return (term.clone(), String::new(), vec![]);
  }
  match term {
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => {
      (term.clone(), String::new(), vec![])
    }
    Expr::Identifier(_) => {
      (Expr::Integer(1), expr_to_string(term), vec![term.clone()])
    }
    Expr::Constant(_) => {
      (Expr::Integer(1), expr_to_string(term), vec![term.clone()])
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (c, k, v) = decompose_term(operand);
      (negate_term(&c), k, v)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => {
      let factors = collect_multiplicative_factors(term);
      let mut numeric_coeff = Expr::Integer(1);
      let mut var_factors: Vec<Expr> = Vec::new();

      for f in &factors {
        match f {
          _ if is_numeric_scalar(f) => {
            numeric_coeff = multiply_numeric_coeff(&numeric_coeff, f);
          }
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } => {
            numeric_coeff = negate_term(&numeric_coeff);
            if is_numeric_scalar(operand) {
              numeric_coeff = multiply_numeric_coeff(&numeric_coeff, operand);
            } else {
              var_factors.push(*operand.clone());
            }
          }
          _ => var_factors.push(f.clone()),
        }
      }

      // Sort variable factors using Wolfram canonical Times ordering:
      // atomic identifiers come before transcendental function calls.
      sort_var_factors_canonical(&mut var_factors);
      let key = var_factors
        .iter()
        .map(expr_to_string)
        .collect::<Vec<_>>()
        .join("*");
      (numeric_coeff, key, var_factors)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      ..
    } => (Expr::Integer(1), expr_to_string(term), vec![term.clone()]),
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut numeric_coeff = Expr::Integer(1);
      let mut var_factors: Vec<Expr> = Vec::new();

      for f in args {
        if is_numeric_scalar(f) {
          numeric_coeff = multiply_numeric_coeff(&numeric_coeff, f);
        } else {
          var_factors.push(f.clone());
        }
      }

      sort_var_factors_canonical(&mut var_factors);
      let key = var_factors
        .iter()
        .map(expr_to_string)
        .collect::<Vec<_>>()
        .join("*");
      (numeric_coeff, key, var_factors)
    }
    _ => (Expr::Integer(1), expr_to_string(term), vec![term.clone()]),
  }
}

/// Collect multiplicative factors from nested Times.
pub fn collect_multiplicative_factors(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let mut factors = collect_multiplicative_factors(left);
      factors.extend(collect_multiplicative_factors(right));
      factors
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut factors = Vec::new();
      for a in args {
        factors.extend(collect_multiplicative_factors(a));
      }
      factors
    }
    // A negation is the product with -1: `-Cos[x]^3` has the factor
    // `Cos[x]^3`.
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Minus,
      operand,
    } => {
      let mut factors = vec![Expr::Integer(-1)];
      factors.extend(collect_multiplicative_factors(operand));
      factors
    }
    _ => vec![expr.clone()],
  }
}

/// Build a product from factors.
pub fn build_product(factors: Vec<Expr>) -> Expr {
  // Drop unit factors: Times[1, x] is just x. Keeping the literal 1 leaks
  // into display forms (e.g. `(1+x)/10` rendering as `1 (1+x)` over 10).
  let factors: Vec<Expr> = factors
    .into_iter()
    .filter(|f| !matches!(f, Expr::Integer(1)))
    .collect();
  if factors.is_empty() {
    return Expr::Integer(1);
  }
  // When any factor is the imaginary unit `I` (Identifier or
  // Complex[0, _]), pull it to the front so the result respects Wolfram's
  // canonical Times ordering for I-bearing products: `I*Cos[x]*Sinh[y]`
  // rather than `Cos[x]*I*Sinh[y]`. Other factors keep their relative
  // order — Expand callers rely on the variable-position ordering. A
  // leading real coefficient stays in front of it: `-1*I/y` is `-I/y`, not
  // `I*-1/y`.
  let i_pos = factors.iter().position(|f| {
    matches!(f, Expr::Identifier(s) if s == "I")
      || matches!(f, Expr::FunctionCall { name, args }
        if name == "Complex" && args.len() == 2
          && (matches!(&args[0], Expr::Integer(0))
              || matches!(&args[0], Expr::Real(v) if *v == 0.0)))
  });
  let leading_reals = factors
    .iter()
    .take_while(|f| {
      matches!(f, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
        || matches!(f, Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2)
    })
    .count();
  let factors: Vec<Expr> = if let Some(idx) = i_pos
    && idx > leading_reals
  {
    let mut v = factors;
    let i_factor = v.remove(idx);
    v.insert(leading_reals, i_factor);
    v
  } else {
    factors
  };
  let mut iter = factors.into_iter();
  let mut result = iter.next().unwrap();
  for f in iter {
    result = times2(result, f);
  }
  result
}

// ─── ExpandAll ──────────────────────────────────────────────────────

/// ExpandAll[expr] - Recursively expands all subexpressions
/// ExpandAll[expr, Modulus -> n] - Expands and reduces integer coefficients
/// modulo n, like Expand's Modulus option.
pub fn expand_all_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(expanded) = around_infinities(args, expand_all_ast) {
    return expanded;
  }
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "ExpandAll expects 1 or 2 arguments".into(),
    ));
  }
  let modulus = if args.len() == 2 {
    super::polynomial_gcd::extract_modulus_option(&args[1])
  } else {
    None
  };
  let trig = args.len() == 2 && extract_trig_option(&args[1]);
  // `ExpandAll[expr, patt]` leaves the parts free of `patt` unexpanded.
  let pattern =
    (args.len() == 2 && modulus.is_none() && !trig && is_pattern_arg(&args[1]))
      .then(|| &args[1]);
  let mut expanded =
    splitting_fractional_powers(|| expand_all_recursive(&args[0], pattern));
  if trig {
    // After the recursive Power/Times expansion, apply trig identities
    // to every Sin/Cos/Tan etc. that survives. Re-expand the result so
    // any new Sum*Sum products from the addition formulas distribute.
    expanded = crate::functions::math_ast::trig_expand_ast(&[expanded])
      .unwrap_or_else(|_| args[0].clone());
    expanded = expand_all_recursive(&expanded, None);
  }
  if let Some(m) = modulus {
    // wolframscript keeps the fraction `(num)/(den)` together when a
    // Modulus is supplied even though the default ExpandAll distributes
    // each numerator term over the denominator. Recombine via Together
    // after the modular reduction so the shape matches.
    let reduced = reduce_coefficients_mod(&expanded, m);
    Ok(super::together::together_expr(&reduced))
  } else {
    Ok(expanded)
  }
}

/// Recursively expand all subexpressions, then expand at the top level
fn expand_all_recursive(expr: &Expr, pat: Option<&Expr>) -> Expr {
  if let Some(p) = pat
    && !contains_pattern(expr, p)
  {
    return expr.clone();
  }
  if crate::functions::math_ast::is_neg_infinity(expr) {
    return expr.clone();
  }
  match expr {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Constant(_)
    | Expr::Identifier(_)
    | Expr::Slot(_) => expr.clone(),

    Expr::BinaryOp { op, left, right } => {
      let left_exp = expand_all_recursive(left, pat);
      let right_exp = expand_all_recursive(right, pat);
      // Power[sum, -|n|] with n >= 2: ExpandAll expands denominators too,
      // so expand sum^|n| and wrap in Power[..., -1]. Regular Expand does
      // not do this; it's specifically an ExpandAll feature.
      if matches!(op, BinaryOperator::Power)
        && matches!(&right_exp, Expr::Integer(n) if *n <= -2)
        && is_sum(&left_exp)
      {
        let pos_exp = match &right_exp {
          Expr::Integer(n) => -n,
          _ => unreachable!(),
        };
        let expanded = expand_power(&left_exp, pos_exp);
        return pow(expanded, Expr::Integer(-1));
      }
      // After recursively expanding sub-expressions, expand at this level
      expand_all_level(&binop(*op, left_exp, right_exp), pat)
    }

    Expr::UnaryOp { op, operand } => {
      let operand_exp = expand_all_recursive(operand, pat);
      expand_and_combine(&Expr::UnaryOp {
        op: *op,
        operand: Box::new(operand_exp),
      })
    }

    Expr::Comparison {
      operands,
      operators,
    } => {
      let expanded_operands: Vec<Expr> = operands
        .iter()
        .map(|op| {
          let expanded = expand_all_recursive(op, pat);
          expand_and_combine(&expanded)
        })
        .collect();
      Expr::Comparison {
        operands: expanded_operands,
        operators: operators.clone(),
      }
    }

    Expr::CurriedCall { func, args } => {
      // ExpandAll[(expr1)[expr2]] expands inside both the head expression
      // and each curried argument (matches Wolfram, where
      // `ExpandAll[((1+x)(1+y))[x]]` produces `(1 + x + y + x*y)[x]`).
      let func_exp = expand_all_recursive(func, pat);
      let args_exp: Vec<Expr> =
        args.iter().map(|e| expand_all_recursive(e, pat)).collect();
      Expr::CurriedCall {
        func: Box::new(func_exp),
        args: args_exp,
      }
    }

    Expr::List(items) => {
      Expr::List(items.iter().map(|e| expand_all_recursive(e, pat)).collect())
    }

    Expr::FunctionCall { name, args } => {
      let expanded_args: Vec<Expr> =
        args.iter().map(|e| expand_all_recursive(e, pat)).collect();
      // After expanding sub-expressions, expand at this level for Plus/Times/Power
      match name.as_str() {
        // Power[sum, -|n|] with n >= 1: ExpandAll expands denominators too,
        // so expand sum^|n| and wrap the result in Power[..., -1]. The
        // regular Expand never does this. Needed for ExpandAll output like
        // `(a+b)^2 / (c+d)^2` → `a^2/(c^2+2cd+d^2) + …`.
        "Power"
          if expanded_args.len() == 2
            && matches!(&expanded_args[1], Expr::Integer(n) if *n <= -2)
            && is_sum(&expanded_args[0]) =>
        {
          let pos_exp = match &expanded_args[1] {
            Expr::Integer(n) => -n,
            _ => unreachable!(),
          };
          let expanded = expand_power(&expanded_args[0], pos_exp);
          pow(expanded, Expr::Integer(-1))
        }
        "Plus" | "Times" | "Power" => expand_all_level(
          &Expr::FunctionCall {
            name: name.clone(),
            args: expanded_args.into(),
          },
          pat,
        ),
        _ => Expr::FunctionCall {
          name: name.clone(),
          args: expanded_args.into(),
        },
      }
    }

    _ => expr.clone(),
  }
}

/// One level of `ExpandAll`: `Expand`, and the denominators of the terms
/// expanded as well (`ExpandAll[1/(x (1 + x))]` is `(x + x^2)^(-1)`,
/// which `Expand` leaves alone).
fn expand_all_level(expr: &Expr, pat: Option<&Expr>) -> Expr {
  if let Some(p) = pat {
    return expand_all_level_with_pattern(expr, p);
  }
  let expanded = expand_and_combine(expr);
  // The expansion comes back as raw operator nodes: the check reads the
  // canonical `Times`/`Power` calls.
  let Ok(canonical) = crate::evaluator::evaluate_expr_to_expr(&expanded) else {
    return expanded;
  };
  if !has_compound_denominator(&canonical) {
    return expanded;
  }
  let with_denominators = expand_denominator_recursive(&canonical);
  crate::evaluator::evaluate_expr_to_expr(&with_denominators)
    .unwrap_or(with_denominators)
}

/// One level of `ExpandAll[expr, patt]`: `Expand[expr, patt]`, and the
/// denominators that contain `patt` expanded the same way
/// (`ExpandAll[1/((1 + y) (1 - x)), x]` is `(1 + y - x (1 + y))^(-1)`).
fn expand_all_level_with_pattern(expr: &Expr, pat: &Expr) -> Expr {
  let eval = |e: &Expr| {
    crate::evaluator::evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone())
  };
  let expanded = eval(
    &expand_ast(&[expr.clone(), pat.clone()]).unwrap_or_else(|_| expr.clone()),
  );
  let terms: Vec<Expr> = match &expanded {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    other => vec![other.clone()],
  };
  let rebuilt: Vec<Expr> = terms
    .iter()
    .map(|term| {
      let denominator = eval(&call("Denominator", vec![term.clone()]));
      if matches!(denominator, Expr::Integer(1))
        || !contains_pattern(&denominator, pat)
      {
        return term.clone();
      }
      let numerator = eval(&call("Numerator", vec![term.clone()]));
      let denominator = eval(
        &expand_ast(&[denominator.clone(), pat.clone()]).unwrap_or(denominator),
      );
      eval(&times(vec![numerator, pow(denominator, Expr::Integer(-1))]))
    })
    .collect();
  eval(&plus(rebuilt))
}

/// Whether a term of `expr` divides by a product or a sum.
fn has_compound_denominator(expr: &Expr) -> bool {
  // The base of a reciprocal power, in either spelling.
  fn reciprocal_base(e: &Expr) -> Option<&Expr> {
    let (base, exponent) = match e {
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
    let negative = matches!(exponent, Expr::Integer(n) if *n < 0)
      || matches!(exponent, Expr::FunctionCall { name, args }
        if name == "Rational"
          && matches!(args.first(), Some(Expr::Integer(n)) if *n < 0));
    negative.then_some(base)
  }
  fn is_product(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall { name, .. } if name == "Times")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          ..
        }
      )
  }
  let terms: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().collect()
    }
    other => vec![other],
  };
  terms.into_iter().any(|term| {
    let factors: Vec<&Expr> = match term {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().collect()
      }
      other => vec![other],
    };
    let bases: Vec<&Expr> =
      factors.iter().filter_map(|f| reciprocal_base(f)).collect();
    bases.len() > 1 || bases.iter().any(|b| is_sum(b) || is_product(b))
  })
}

// ─── ExpandNumerator ───────────────────────────────────────────────

/// ExpandNumerator[expr] - Expands the numerator of a rational expression
/// while leaving the denominator unchanged.
pub fn expand_numerator_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ExpandNumerator expects exactly 1 argument".into(),
    ));
  }
  // Thread over Lists
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| expand_numerator_ast(std::slice::from_ref(item)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  Ok(expand_numerator_recursive(&args[0]))
}

/// Recursively expand numerators in an expression.
fn expand_numerator_recursive(expr: &Expr) -> Expr {
  match expr {
    // a + b : expand numerator in each summand
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => plus2(
      expand_numerator_recursive(left),
      expand_numerator_recursive(right),
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => minus2(
      expand_numerator_recursive(left),
      expand_numerator_recursive(right),
    ),
    Expr::FunctionCall { name, args } if name == "Plus" => {
      plus(args.iter().map(expand_numerator_recursive).collect())
    }

    // a / b : expand the numerator a
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let expanded_num = expand_and_combine(left);
      div2(expanded_num, *right.clone())
    }

    // a * b : multiply out what is above the fraction bar
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => expand_numerator_of_product(expr),
    Expr::FunctionCall { name, .. } if name == "Times" => {
      expand_numerator_of_product(expr)
    }

    // base^n where n > 0: expand
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: _base,
      right: exp,
    } if matches!(exp.as_ref(), Expr::Integer(n) if *n > 0) => {
      expand_and_combine(expr)
    }

    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(n) if *n > 0) =>
    {
      expand_and_combine(expr)
    }

    _ => expr.clone(),
  }
}

/// The factors of a product that are no reciprocals multiplied out together:
/// `(-1 + a) x/(1 + a)` is `(-x + a x)/(1 + a)`.
fn expand_numerator_of_product(product: &Expr) -> Expr {
  let mut above = Vec::new();
  let mut below = Vec::new();
  for factor in super::collect_multiplicative_factors(product) {
    if let Some((n, d)) = crate::functions::math_ast::expr_to_rational(&factor)
    {
      above.push(Expr::Integer(n));
      if d != 1 {
        below.push(crate::functions::math_ast::make_rational(1, d));
      }
      continue;
    }
    let negative = crate::functions::symbolic_sums::as_power(&factor)
      .is_some_and(|(_, e)| {
        crate::functions::math_ast::negate_if_negative(&e).is_some()
      });
    if negative {
      below.push(factor);
    } else if let Some((n, d)) =
      crate::functions::math_ast::split_exponent_sum(&factor)
    {
      if matches!(n, Expr::Integer(1)) {
        below.push(factor);
      } else {
        above.push(n);
        below.push(pow2(d, Expr::Integer(-1)));
      }
    } else {
      above.push(factor);
    }
  }
  if below.is_empty() {
    return expand_and_combine(product);
  }
  below.insert(0, expand_and_combine(&times(above)));
  times(below)
}

// ─── ExpandDenominator ─────────────────────────────────────────────

/// ExpandDenominator[expr] - Expands the denominator of a rational expression
/// while leaving the numerator unchanged.
pub fn expand_denominator_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ExpandDenominator expects exactly 1 argument".into(),
    ));
  }
  // Thread over Lists
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| expand_denominator_ast(std::slice::from_ref(item)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  Ok(expand_denominator_recursive(&args[0]))
}

/// Recursively expand denominators in an expression.
fn expand_denominator_recursive(expr: &Expr) -> Expr {
  match expr {
    // a + b + ... : expand denominator in each summand
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => plus2(
      expand_denominator_recursive(left),
      expand_denominator_recursive(right),
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => minus2(
      expand_denominator_recursive(left),
      expand_denominator_recursive(right),
    ),
    Expr::FunctionCall { name, args } if name == "Plus" => {
      plus(args.iter().map(expand_denominator_recursive).collect())
    }

    // a / b : expand the denominator b
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let expanded_den = expand_and_combine(right);
      div2(*left.clone(), expanded_den)
    }

    // Times: split into numerator/denominator, expand the combined
    // denominator, and rebuild — so that multi-factor denominators like
    // `(c+d)^2 * (e+f)` fully distribute, matching wolframscript.
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => expand_denominator_via_split(expr),

    Expr::FunctionCall { name, .. } if name == "Times" => {
      expand_denominator_via_split(expr)
    }

    // base^(-n) where n > 0: expand base^n, then take reciprocal
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } if is_negative_integer(exp) => {
      let pos_exp = negate_expr(exp);
      let expanded = expand_and_combine(&pow2(*base.clone(), pos_exp));
      // The expansion absorbs the positive exponent, so always use -1
      pow(expanded, Expr::Integer(-1))
    }

    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && is_negative_integer(&args[1]) =>
    {
      let pos_exp = negate_expr(&args[1]);
      let expanded = expand_and_combine(&pow(args[0].clone(), pos_exp));
      // The expansion absorbs the positive exponent, so always use -1
      pow(expanded, Expr::Integer(-1))
    }

    _ => expr.clone(),
  }
}

/// Extract the denominator of a product (via num/den splitting) and expand
/// it fully. The numerator is kept unchanged.
fn expand_denominator_via_split(expr: &Expr) -> Expr {
  let (num, den) = super::together::extract_num_den(expr);
  if matches!(&den, Expr::Integer(1)) {
    return expr.clone();
  }
  let expanded_den = expand_and_combine(&den);
  div2(num, expanded_den)
}

fn is_negative_integer(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(n) => *n < 0,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => matches!(operand.as_ref(), Expr::Integer(n) if *n > 0),
    _ => false,
  }
}

fn negate_expr(expr: &Expr) -> Expr {
  match expr {
    Expr::Integer(n) => Expr::Integer(-n),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => operand.as_ref().clone(),
    _ => neg1(expr.clone()),
  }
}
