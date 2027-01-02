use super::*;

/// Try to express a symbolic expression as a rational multiple of Pi: k*Pi/n.
/// Returns Some((k, n)) in lowest terms, None if not recognized.
/// Handles patterns: Pi, n*Pi, Pi/d, n*Pi/d, n*Degree, Degree, and FunctionCall variants.
fn try_symbolic_pi_fraction(expr: &Expr) -> Option<(i64, i64)> {
  let (k, n) = pi_fraction_wide(expr)?;
  // The exact-value tables work in i64 and double n, so n has to stay well
  // inside it; nothing past that has a closed form anyway (`Sin[Pi/2^63]`
  // stays unevaluated). Every caller is 2π-periodic or bounded, so a large
  // k is reduced mod 2n rather than truncated.
  const LIMIT: i128 = (i64::MAX / 4) as i128;
  if n.abs() > LIMIT {
    return None;
  }
  let k = if k.abs() > LIMIT {
    k.rem_euclid(2 * n.abs())
  } else {
    k
  };
  Some((k as i64, n as i64))
}

/// `try_symbolic_pi_fraction` before its narrowing to i64.
fn pi_fraction_wide(expr: &Expr) -> Option<(i128, i128)> {
  // Helper to extract an integer value; the i128 range is quartered so
  // reducing and scaling by 180 (Degree) cannot overflow.
  fn as_int(e: &Expr) -> Option<i128> {
    match e {
      Expr::Integer(n) if n.unsigned_abs() <= i128::MAX as u128 / 1024 => {
        Some(*n)
      }
      _ => None,
    }
  }

  // Helper to extract a rational value (k, n) from Rational[k, n]
  fn as_rational(e: &Expr) -> Option<(i128, i128)> {
    if let Expr::FunctionCall { name, args } = e
      && name == "Rational"
      && args.len() == 2
      && let (Some(k), Some(n)) = (as_int(&args[0]), as_int(&args[1]))
    {
      Some((k, n))
    } else {
      None
    }
  }

  // Helper to check if expr is Pi
  fn is_pi(e: &Expr) -> bool {
    matches!(e, Expr::Constant(name) | Expr::Identifier(name) if name == "Pi")
  }

  // Helper to check if expr is Degree
  fn is_degree(e: &Expr) -> bool {
    matches!(e, Expr::Constant(name) | Expr::Identifier(name) if name == "Degree")
  }

  // Helper to reduce fraction
  fn reduce(k: i128, n: i128) -> (i128, i128) {
    if k == 0 {
      return (0, 1);
    }
    rat_reduce(k, n)
  }

  match expr {
    // Pi => (1, 1)
    _ if is_pi(expr) => Some((1, 1)),
    // -Pi => (-1, 1)
    Expr::Constant(name) if name == "-Pi" => Some((-1, 1)),
    // Degree => (1, 180)
    _ if is_degree(expr) => Some((1, 180)),
    // -Degree => (-1, 180)
    Expr::Constant(name) if name == "-Degree" => Some((-1, 180)),
    // Integer(0) => (0, 1) — sin(0) etc.
    Expr::Integer(0) => Some((0, 1)),

    // n * Pi or Pi * n
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if is_pi(right)
        && let Some(n) = as_int(left)
      {
        return Some(reduce(n, 1));
      }
      if is_pi(left)
        && let Some(n) = as_int(right)
      {
        return Some(reduce(n, 1));
      }
      // n * Degree or Degree * n
      if is_degree(right)
        && let Some(n) = as_int(left)
      {
        return Some(reduce(n, 180));
      }
      if is_degree(left)
        && let Some(n) = as_int(right)
      {
        return Some(reduce(n, 180));
      }
      // n * (Pi / d) or (Pi / d) * n
      if let Some(n) = as_int(left)
        && let Expr::BinaryOp {
          op: BinaryOperator::Divide,
          left: num,
          right: den,
        } = right.as_ref()
        && is_pi(num)
        && let Some(d) = as_int(den)
      {
        return Some(reduce(n, d));
      }
      if let Some(n) = as_int(right)
        && let Expr::BinaryOp {
          op: BinaryOperator::Divide,
          left: num,
          right: den,
        } = left.as_ref()
        && is_pi(num)
        && let Some(d) = as_int(den)
      {
        return Some(reduce(n, d));
      }
      // Rational[k, d] * Pi or Pi * Rational[k, d]
      if is_pi(right)
        && let Some((k, d)) = as_rational(left)
      {
        return Some(reduce(k, d));
      }
      if is_pi(left)
        && let Some((k, d)) = as_rational(right)
      {
        return Some(reduce(k, d));
      }
      None
    }

    // Pi / d
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      if is_pi(left)
        && let Some(d) = as_int(right)
      {
        return Some(reduce(1, d));
      }
      // (n * Pi) / d
      if let Expr::BinaryOp {
        op: BinaryOperator::Times,
        left: tl,
        right: tr,
      } = left.as_ref()
      {
        if is_pi(tr)
          && let (Some(n), Some(d)) = (as_int(tl), as_int(right))
        {
          return Some(reduce(n, d));
        }
        if is_pi(tl)
          && let (Some(n), Some(d)) = (as_int(tr), as_int(right))
        {
          return Some(reduce(n, d));
        }
      }
      None
    }

    // FunctionCall("Times", [n, Pi]) or FunctionCall("Times", [n, Degree])
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      if is_pi(&args[1])
        && let Some(n) = as_int(&args[0])
      {
        return Some(reduce(n, 1));
      }
      if is_pi(&args[0])
        && let Some(n) = as_int(&args[1])
      {
        return Some(reduce(n, 1));
      }
      if is_degree(&args[1])
        && let Some(n) = as_int(&args[0])
      {
        return Some(reduce(n, 180));
      }
      if is_degree(&args[0])
        && let Some(n) = as_int(&args[1])
      {
        return Some(reduce(n, 180));
      }
      // Times[Rational[k, n], Pi]
      if let Expr::FunctionCall {
        name: rn,
        args: rargs,
      } = &args[0]
        && rn == "Rational"
        && rargs.len() == 2
        && is_pi(&args[1])
        && let (Some(k), Some(n)) = (as_int(&rargs[0]), as_int(&rargs[1]))
      {
        return Some(reduce(k, n));
      }
      // Times[n, BinaryOp::Divide(Pi, d)] or Times[n, BinaryOp::Divide(n2*Pi, d)]
      if let Some(n) = as_int(&args[0])
        && let Expr::BinaryOp {
          op: BinaryOperator::Divide,
          left: num,
          right: den,
        } = &args[1]
        && is_pi(num)
        && let Some(d) = as_int(den)
      {
        return Some(reduce(n, d));
      }
      None
    }

    // A sum of such multiples, which stays unevaluated when it mixes `Pi`
    // and `Degree`: `90 Degree - 3 Pi/4` is -Pi/4.
    Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty() => {
      // (Other angles of the two kinds are not added: `45 Degree + Pi/4`.)
      if mixes_degrees_and_pi(args) {
        return None;
      }
      let mut total: (i128, i128) = (0, 1);
      for a in args {
        let (k, n) = pi_fraction_wide(a)?;
        let num = total
          .0
          .checked_mul(n)?
          .checked_add(k.checked_mul(total.1)?)?;
        let den = total.1.checked_mul(n)?;
        total = reduce(num, den);
        if total.0.unsigned_abs() > i128::MAX as u128 / 1024
          || total.1.unsigned_abs() > i128::MAX as u128 / 1024
        {
          return None;
        }
      }
      Some(total)
    }

    // FunctionCall("Rational", [k, n]) as a standalone — not a Pi fraction
    _ => None,
  }
}

/// Whether `term` is a multiple of `Degree`.
fn in_degrees(term: &Expr) -> bool {
  crate::functions::collect_multiplicative_factors(term)
    .iter()
    .any(
      |f| matches!(f, Expr::Constant(s) | Expr::Identifier(s) if s == "Degree"),
    )
}

/// Whether the terms hold both an angle in degrees and one in radians with
/// neither of them a multiple of a right angle.
fn mixes_degrees_and_pi(terms: &[Expr]) -> bool {
  let oblique = |degrees: bool| {
    terms.iter().any(|t| {
      in_degrees(t) == degrees
        && pi_fraction_wide(t).is_some_and(|(k, n)| (2 * k) % n != 0)
    })
  };
  oblique(true) && oblique(false)
}

/// Collect the additive terms of a sum, handling both the `Plus[...]` and the
/// `BinaryOp` Plus/Minus representations.
fn collect_plus_terms(e: &Expr, out: &mut Vec<Expr>) {
  match e {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      for a in args {
        collect_plus_terms(a, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      collect_plus_terms(left, out);
      collect_plus_terms(right, out);
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      collect_plus_terms(left, out);
      out.push(negate_expr((**right).clone()));
    }
    _ => out.push(e.clone()),
  }
}

/// Whether a canonical Plus term carries a negative leading sign
/// (a negative number, `-x`, or a product with a negative coefficient).
/// A sum whose leading canonical term is negative, negated term by term:
/// `-1 + x^2` gives `1 - x^2` and `-a + b` gives `a - b`. An odd or even
/// function takes the sign out of such an argument the way it does out of
/// `-x` (`Erf[-1 + x^2]` is `-Erf[1 - x^2]`, `Sin[a - b]` stays).
pub(crate) fn negated_leading_negative_sum(e: &Expr) -> Option<Expr> {
  let is_sum = matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    );
  if !is_sum {
    return None;
  }
  let mut terms = Vec::new();
  collect_plus_terms(e, &mut terms);
  if !terms.first().is_some_and(term_is_negative)
    || negation_leads_negative(&terms)
  {
    return None;
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(
    terms.into_iter().map(negate_expr).collect(),
  ))
  .ok()
}

/// Whether the sum of `terms`, negated term by term and put back in
/// canonical order, still leads with a negative term. Flipping the sign of
/// such a sum would only flip it back again (`-2 (1 - t) + I (-a - b)`
/// negates to `-I (-a - b) + 2 (1 - t)`), so the sign stays inside.
fn negation_leads_negative(terms: &[Expr]) -> bool {
  let negated = plus(terms.iter().cloned().map(negate_expr).collect());
  let Ok(negated) = crate::evaluator::evaluate_expr_to_expr(&negated) else {
    return false;
  };
  let mut flipped = Vec::new();
  collect_plus_terms(&negated, &mut flipped);
  flipped.len() > 1 && flipped.first().is_some_and(term_is_negative)
}

pub(crate) fn term_is_negative(e: &Expr) -> bool {
  match e {
    Expr::Integer(n) => *n < 0,
    Expr::Real(v) => *v < 0.0,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!(&args[0], Expr::Integer(n) if *n < 0)
    }
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      term_is_negative(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      left,
      ..
    } => term_is_negative(left),
    _ => None::<()>.is_some(),
  }
}

/// Decompose a trig argument `rest + r*Pi` (rational `r`, non-empty Pi-free
/// `rest`) the way Wolfram canonicalizes trig arguments:
///   * `rest` is sign-normalized — a negative leading term flips the whole
///     sum (`Sin[b - a] -> -Sin[a - b]`, `Sin[Pi/3 - a] -> Cos[a + Pi/6]`);
///   * the phase is reduced into `[-Pi/4, Pi/4]` by quarter-turn (`Pi/2`)
///     steps; the step count `k` rounds half-to-even, so `Sin[a + Pi/4]`
///     stays while `Sin[a + 3*Pi/4]` becomes `-Sin[a - Pi/4]`.
///     Returns `(k mod 4, flip, (pn, pd), rest_terms)` with the residual phase
///     `pn/pd * Pi`, or None when the argument is already canonical.
fn extract_pi_phase(arg: &Expr) -> Option<(i64, bool, (i64, i64), Vec<Expr>)> {
  let is_sum = matches!(arg, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      arg,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    );
  if !is_sum {
    return None;
  }
  let mut terms = Vec::new();
  collect_plus_terms(arg, &mut terms);
  // The terms are in canonical order: does the phase lead?
  let pi_leads = terms
    .first()
    .and_then(try_symbolic_pi_fraction)
    .is_some_and(|(a, _)| a != 0);
  // Sum all rational-multiple-of-Pi terms into pn/pd; keep the others.
  // Angles in degrees next to such in radians lose their own quarter turns.
  let (mut pn, mut pd): (i64, i64) = (0, 1);
  let mut rest: Vec<Expr> = Vec::new();
  let mut degree_turns = 0;
  let mixed = mixes_degrees_and_pi(&terms);
  let pi_leads = pi_leads && !mixed;
  for t in terms {
    if mixed && in_degrees(&t) {
      let (a, b) = try_symbolic_pi_fraction(&t)?;
      degree_turns = quarter_turns(a, b);
      rest.push(
        crate::evaluator::evaluate_expr_to_expr(&minus2(
          t,
          times2(
            Expr::Integer(90 * degree_turns as i128),
            const_expr("Degree"),
          ),
        ))
        .ok()?,
      );
      continue;
    }
    match try_symbolic_pi_fraction(&t) {
      Some((a, b)) if a != 0 => {
        pn = pn.checked_mul(b)?.checked_add(a.checked_mul(pd)?)?;
        pd = pd.checked_mul(b)?;
        let g = gcd_i128(pn as i128, pd as i128).max(1) as i64;
        pn /= g;
        pd /= g;
      }
      _ => rest.push(t),
    }
  }
  if rest.is_empty() {
    return None;
  }
  // Sign-normalize: Wolfram flips the whole argument when the leading term
  // of the WL-canonical sum is negative (`Sin[x - Pi/8] -> -Sin[Pi/8 - x]`
  // but `Sin[a - Pi/4]` stays).
  let flip = if pi_leads && pn != 0 {
    pn < 0
  } else {
    // (Quarter turns go first.)
    degree_turns == 0
      && term_is_negative(&rest[0])
      && !negation_leads_negative(&rest)
  };
  if flip {
    for t in &mut rest {
      *t = negate_expr(t.clone());
    }
    pn = -pn;
  }
  let k = quarter_turns(pn, pd);
  if k == 0 && degree_turns == 0 && !flip {
    return None;
  }
  // Residual phase r' = pn/pd - k/2 = (2*pn - k*pd) / (2*pd).
  let mut rpn = 2 * pn - k * pd;
  let mut rpd = 2 * pd;
  if rpn != 0 {
    let g = gcd_i128(rpn as i128, rpd as i128) as i64;
    rpn /= g;
    rpd /= g;
  }
  Some(((k + degree_turns).rem_euclid(4), flip, (rpn, rpd), rest))
}

/// The quarter turns in the angle `pn/pd Pi`, rounded half to even.
fn quarter_turns(pn: i64, pd: i64) -> i64 {
  let num = 2 * pn;
  let div = num.div_euclid(pd);
  let rem = num.rem_euclid(pd);
  // Round up above the halfway point, and at exactly half only when that
  // lands on an even step (round-half-to-even).
  if 2 * rem > pd || (2 * rem == pd && div % 2 != 0) {
    div + 1
  } else {
    div
  }
}

/// `-x` for a sum `x` whose leading term is negative, or a negated product:
/// what an even function is taken of instead.
pub(crate) fn turned_around(x: &Expr) -> Option<Expr> {
  if let Some(negated) = try_extract_negated(x) {
    return Some(negated);
  }
  let (_, flip, _, _) = extract_pi_phase(x)?;
  flip
    .then(|| {
      crate::evaluator::evaluate_function_call_ast("Expand", &[neg(x.clone())])
        .ok()
    })
    .flatten()
}

/// Apply Wolfram's trig-argument canonicalization: quarter-turn phase
/// shifts (`Sin[x + Pi/2] -> Cos[x]`, `Sin[a + Pi/3] -> Cos[a - Pi/6]`,
/// `Tan[x + Pi/2] -> -Cot[x]`) and leading-sign normalization
/// (`Sin[b - a] -> -Sin[a - b]`). Returns None for an unrecognized head or
/// an already-canonical argument.
fn try_trig_pi_phase(
  head: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let (k, flip, (pn, pd), mut rest) = extract_pi_phase(arg)?;
  let (new_head, neg): (&str, bool) = match (head, k) {
    ("Sin", 0) => ("Sin", false),
    ("Sin", 1) => ("Cos", false),
    ("Sin", 2) => ("Sin", true),
    ("Sin", 3) => ("Cos", true),
    ("Cos", 0) => ("Cos", false),
    ("Cos", 1) => ("Sin", true),
    ("Cos", 2) => ("Cos", true),
    ("Cos", 3) => ("Sin", false),
    ("Tan", 0 | 2) => ("Tan", false),
    ("Tan", 1 | 3) => ("Cot", true),
    ("Cot", 0 | 2) => ("Cot", false),
    ("Cot", 1 | 3) => ("Tan", true),
    ("Sec", 0) => ("Sec", false),
    ("Sec", 1) => ("Csc", true),
    ("Sec", 2) => ("Sec", true),
    ("Sec", 3) => ("Csc", false),
    ("Csc", 0) => ("Csc", false),
    ("Csc", 1) => ("Sec", false),
    ("Csc", 2) => ("Csc", true),
    ("Csc", 3) => ("Sec", true),
    _ => return None,
  };
  // Odd functions pick up a sign from the leading-term flip.
  let neg = neg ^ (flip && matches!(head, "Sin" | "Tan" | "Cot" | "Csc"));
  if pn != 0 {
    rest.push(lit(&format!("({pn}*Pi)/{pd}")));
  }
  let rest_expr = if rest.len() == 1 {
    rest.pop().unwrap()
  } else {
    plus(rest)
  };
  // Re-evaluate the rebuilt argument so the sum re-canonicalizes before
  // the (possibly different) trig head sees it.
  let rest_expr = match crate::evaluator::evaluate_expr_to_expr(&rest_expr) {
    Ok(e) => e,
    Err(err) => return Some(Err(err)),
  };
  let inner =
    crate::evaluator::evaluate_function_call_ast(new_head, &[rest_expr]);
  Some(inner.map(|e| if neg { negate_expr(e) } else { e }))
}

/// Exact Sin value for k*Pi/n. Returns None if no simple exact form.
/// Parse a fixed trig closed-form literal into an `Expr`. The argument is a
/// constant Wolfram expression, so parsing never fails at runtime.
/// Parsed once per spelling: a plot of `Sin[k Pi/n]` values asked for the
/// same few literals at every sample.
fn lit(s: &str) -> Expr {
  thread_local! {
    static PARSED: std::cell::RefCell<std::collections::HashMap<String, Expr>> =
      std::cell::RefCell::new(std::collections::HashMap::new());
  }
  if let Some(e) = PARSED.with(|m| m.borrow().get(s).cloned()) {
    return e;
  }
  let e = crate::syntax::string_to_expr(s).expect("valid trig literal");
  PARSED.with(|m| {
    let mut m = m.borrow_mut();
    if m.len() < 4096 {
      m.insert(s.to_string(), e.clone());
    }
  });
  e
}

/// Build `head[m*Pi/d]` (e.g. `Cos[Pi/14]`, `Sin[(3*Pi)/16]`).
fn build_trig_angle_call(head: &str, m: i64, d: i64) -> Expr {
  // Built directly as head[Times[m/d, Pi]] rather than parsed from text:
  // this runs for every exact angle beyond the first octant, and parsing
  // made e.g. Array[Sin[2 Pi 1200 #] &, 44100, {0, 1}] take ~25 s.
  Expr::FunctionCall {
    name: head.to_string(),
    args: vec![make_rational_times_pi(m as i128, d as i128)].into(),
  }
}

/// Canonical first-octant fallback for a trig function of `k*Pi/n` when there
/// is no exact radical value. `self_head`/`cofunc_head` are the function and
/// its co-function (Sin/Cos, Tan/Cot, Sec/Csc). `(kr, nr)` is the
/// first-quadrant reference angle in `[0, Pi/2]` with sign `sign`; `k_orig`/`n`
/// is the original coprime input used to detect the already-canonical case.
///
/// Wolfram canonicalizes any such angle to the first octant `[0, Pi/4]`:
/// angles above `Pi/4` fold to the co-function of their complement
/// (`Sin[x] = Cos[Pi/2 - x]`, `Tan[x] = Cot[Pi/2 - x]`, …). Returns `None` only
/// when the input is already the canonical form, so the caller leaves it
/// unevaluated (and no re-evaluation loop occurs).
fn octant_fallback(
  self_head: &str,
  cofunc_head: &str,
  kr: i64,
  nr: i64,
  sign: i64,
  k_orig: i64,
  n: i64,
) -> Option<Expr> {
  // Already canonical: the original angle is in [0, Pi/4] and positive.
  if sign == 1 && k_orig >= 0 && 4 * k_orig <= n {
    return None;
  }
  let result = if 4 * kr > nr {
    // Reference angle exceeds Pi/4 → co-function of the complement.
    let cm = nr - 2 * kr;
    let cd = 2 * nr;
    let g = gcd_i128(cm as i128, cd as i128) as i64;
    build_trig_angle_call(cofunc_head, cm / g, cd / g)
  } else {
    build_trig_angle_call(self_head, kr, nr)
  };
  Some(if sign == -1 {
    negate_expr(result)
  } else {
    result
  })
}

fn exact_sin(k: i64, n: i64) -> Option<Expr> {
  let k_orig = k;
  // Normalize to [0, 2*Pi) i.e., k mod 2n, with k in [0, 2n)
  let period = 2 * n;
  let k = ((k % period) + period) % period;
  // Use symmetry: sin is periodic with period 2*Pi
  // Map to first quadrant and track sign
  let (k_ref, sign) = if k <= n / 2 {
    // First quadrant: [0, Pi/2]
    // k/n is in [0, 1/2], angle is in [0, Pi/2]
    // But we need to check: k*Pi/n in [0, Pi/2] means k/n <= 1/2
    (k, 1i64)
  } else if k <= n {
    // Second quadrant: (Pi/2, Pi]
    // sin(Pi - x) = sin(x)
    (n - k, 1)
  } else if k < 2 * n {
    // Third and fourth quadrants: (Pi, 2*Pi)
    // sin(Pi + x) = -sin(x)
    if k <= 3 * n / 2 {
      (k - n, -1)
    } else {
      (2 * n - k, -1)
    }
  } else {
    (0, 1) // k == 2n, sin(2*Pi) = 0
  };

  // Reduce k_ref/n to lowest terms for table lookup
  let g = gcd_i128(k_ref as i128, n as i128) as i64;
  let (kr, nr) = (k_ref / g, n / g);
  // Now compute sin(kr * Pi / nr) for first quadrant reference angle
  let val = match (kr, nr) {
    (0, _) => Expr::Integer(0),
    // sin(Pi/12) = (-1 + Sqrt[3]) / (2*Sqrt[2])
    (1, 12) => div2(
      plus2(Expr::Integer(-1), make_sqrt(Expr::Integer(3))),
      times2(Expr::Integer(2), make_sqrt(Expr::Integer(2))),
    ),
    // sin(Pi/6) = 1/2
    (1, 6) => make_rational(1, 2),
    // sin(Pi/4) = 1/Sqrt[2]
    (1, 4) => div2(Expr::Integer(1), make_sqrt(Expr::Integer(2))),
    // sin(Pi/3) = Sqrt[3]/2
    (1, 3) => div2(make_sqrt(Expr::Integer(3)), Expr::Integer(2)),
    // sin(5*Pi/12) = (1 + Sqrt[3]) / (2*Sqrt[2])
    (5, 12) => div2(
      plus2(Expr::Integer(1), make_sqrt(Expr::Integer(3))),
      times2(Expr::Integer(2), make_sqrt(Expr::Integer(2))),
    ),
    // sin(Pi/5) = Sqrt[5/8 - Sqrt[5]/8]
    (1, 5) => lit("Sqrt[5/8 - Sqrt[5]/8]"),
    // sin(2*Pi/5) = Sqrt[5/8 + Sqrt[5]/8]
    (2, 5) => lit("Sqrt[5/8 + Sqrt[5]/8]"),
    // sin(Pi/10) = (-1 + Sqrt[5])/4
    (1, 10) => lit("(-1 + Sqrt[5])/4"),
    // sin(3*Pi/10) = (1 + Sqrt[5])/4
    (3, 10) => lit("(1 + Sqrt[5])/4"),
    // sin(Pi/2) = 1
    (1, 2) => Expr::Integer(1),
    // No radical form: fold to the canonical first-octant Sin/Cos.
    _ => return octant_fallback("Sin", "Cos", kr, nr, sign, k_orig, n),
  };

  if sign == -1 {
    if matches!(val, Expr::Integer(0)) {
      Some(Expr::Integer(0))
    } else {
      Some(negate_expr(val))
    }
  } else {
    Some(val)
  }
}

/// Exact Cos value for k*Pi/n. Uses cos(x) = sin(Pi/2 - x).
fn exact_cos(k: i64, n: i64) -> Option<Expr> {
  let k_orig = k;
  // cos(k*Pi/n) = sin(Pi/2 - k*Pi/n) = sin((n - 2k)*Pi/(2n))
  // Simplify: cos(k*Pi/n) = sin((n/2 - k)*Pi/n) -- only works if n is even
  // Better: use direct table
  let period = 2 * n;
  let k = ((k % period) + period) % period;
  // Map to first quadrant
  let (k_ref, sign) = if k <= n / 2 {
    (k, 1i64)
  } else if k <= n {
    (n - k, -1)
  } else if k <= 3 * n / 2 {
    (k - n, -1)
  } else {
    (2 * n - k, 1)
  };

  // Reduce k_ref/n to lowest terms for table lookup
  let g = gcd_i128(k_ref as i128, n as i128) as i64;
  let (kr, nr) = (k_ref / g, n / g);
  let val = match (kr, nr) {
    (0, _) => Expr::Integer(1),
    // cos(Pi/12) = (1 + Sqrt[3]) / (2*Sqrt[2])
    (1, 12) => div2(
      plus2(Expr::Integer(1), make_sqrt(Expr::Integer(3))),
      times2(Expr::Integer(2), make_sqrt(Expr::Integer(2))),
    ),
    // cos(Pi/6) = Sqrt[3]/2
    (1, 6) => div2(make_sqrt(Expr::Integer(3)), Expr::Integer(2)),
    // cos(Pi/4) = 1/Sqrt[2]
    (1, 4) => div2(Expr::Integer(1), make_sqrt(Expr::Integer(2))),
    // cos(Pi/3) = 1/2
    (1, 3) => make_rational(1, 2),
    // cos(5*Pi/12) = (-1 + Sqrt[3]) / (2*Sqrt[2])
    (5, 12) => div2(
      plus2(Expr::Integer(-1), make_sqrt(Expr::Integer(3))),
      times2(Expr::Integer(2), make_sqrt(Expr::Integer(2))),
    ),
    // cos(Pi/5) = (1 + Sqrt[5])/4
    (1, 5) => lit("(1 + Sqrt[5])/4"),
    // cos(2*Pi/5) = (-1 + Sqrt[5])/4
    (2, 5) => lit("(-1 + Sqrt[5])/4"),
    // cos(Pi/10) = Sqrt[5/8 + Sqrt[5]/8]
    (1, 10) => lit("Sqrt[5/8 + Sqrt[5]/8]"),
    // cos(3*Pi/10) = Sqrt[5/8 - Sqrt[5]/8]
    (3, 10) => lit("Sqrt[5/8 - Sqrt[5]/8]"),
    // cos(Pi/2) = 0
    (1, 2) => Expr::Integer(0),
    // No radical form: fold to the canonical first-octant Sin/Cos.
    _ => return octant_fallback("Cos", "Sin", kr, nr, sign, k_orig, n),
  };

  if sign == -1 {
    if matches!(val, Expr::Integer(0)) {
      Some(Expr::Integer(0))
    } else {
      Some(negate_expr(val))
    }
  } else {
    Some(val)
  }
}

/// Exact Tan value for k*Pi/n.
/// Tan has period Pi, so normalize k mod n. Undefined when cos = 0.
fn exact_tan(k: i64, n: i64) -> Option<Expr> {
  let k_orig = k;
  // Tan has period Pi, so reduce k*Pi/n mod Pi => (k mod n)*Pi/n
  let k_mod = ((k % n) + n) % n; // in [0, n)
  // Use symmetry: tan(-x) = -tan(x), tan(Pi - x) = -tan(x)
  // Normalize to [0, Pi/2) i.e., k_mod/n in [0, 1/2)
  // Check for Pi/2: k_mod*2 == n means angle is Pi/2 → ComplexInfinity
  if k_mod * 2 == n {
    return Some(id_expr("ComplexInfinity"));
  }
  let (k_ref, n_ref, sign) = if k_mod * 2 < n {
    // First half [0, Pi/2): positive
    (k_mod, n, 1i64)
  } else {
    // Second half (Pi/2, Pi): tan(Pi - x) = -tan(x)
    (n - k_mod, n, -1)
  };
  // Reduce fraction k_ref/n_ref
  let g = gcd_i128(k_ref as i128, n_ref as i128) as i64;
  let (kr, nr) = (k_ref / g, n_ref / g);

  let val = match (kr, nr) {
    (0, _) => Expr::Integer(0),
    // tan(Pi/12) = 2 - Sqrt[3]
    (1, 12) => minus2(Expr::Integer(2), make_sqrt(Expr::Integer(3))),
    // tan(Pi/6) = 1/Sqrt[3]
    (1, 6) => div2(Expr::Integer(1), make_sqrt(Expr::Integer(3))),
    // tan(Pi/4) = 1
    (1, 4) => Expr::Integer(1),
    // tan(Pi/3) = Sqrt[3]
    (1, 3) => make_sqrt(Expr::Integer(3)),
    // tan(5*Pi/12) = 2 + Sqrt[3]
    (5, 12) => plus2(Expr::Integer(2), make_sqrt(Expr::Integer(3))),
    // tan(Pi/5) = Sqrt[5 - 2*Sqrt[5]]
    (1, 5) => lit("Sqrt[5 - 2*Sqrt[5]]"),
    // tan(2*Pi/5) = Sqrt[5 + 2*Sqrt[5]]
    (2, 5) => lit("Sqrt[5 + 2*Sqrt[5]]"),
    // tan(Pi/10) = Sqrt[1 - 2/Sqrt[5]]
    (1, 10) => lit("Sqrt[1 - 2/Sqrt[5]]"),
    // tan(3*Pi/10) = Sqrt[1 + 2/Sqrt[5]]
    (3, 10) => lit("Sqrt[1 + 2/Sqrt[5]]"),
    // No radical form: fold to the canonical first-octant Tan/Cot.
    _ => return octant_fallback("Tan", "Cot", kr, nr, sign, k_orig, n),
  };

  if sign == -1 {
    if matches!(val, Expr::Integer(0)) {
      Some(Expr::Integer(0))
    } else {
      Some(negate_expr(val))
    }
  } else {
    Some(val)
  }
}

/// Wolfram's forms of `Sec[11 Pi/12]` and `Sec[23 Pi/12]`: the same values
/// as `-Sec[Pi/12]` and `Sec[Pi/12]`, written as `Sqrt[2]*(1 - Sqrt[3])`
/// (negated for the second). `m` is the angle in twelfths of Pi, reduced
/// to [0, 24). `Csc[x]` takes them through `Sec[Pi/2 - x]`.
fn sec_twelfth_special(m: i64) -> Option<Expr> {
  match m {
    11 => Some(lit("Sqrt[2]*(1 - Sqrt[3])")),
    23 => Some(lit("-(Sqrt[2]*(1 - Sqrt[3]))")),
    _ => None,
  }
}

/// `k Pi/n` (with `k` already reduced to [0, 2n)) in twelfths of Pi.
fn in_twelfths(k_mod: i64, n: i64) -> Option<i64> {
  (12 * k_mod % n == 0).then(|| 12 * k_mod / n)
}

fn exact_sec(k: i64, n: i64) -> Option<Expr> {
  let k_orig = k;
  // Sec has period 2*Pi, and Sec(-x) = Sec(x), Sec(Pi-x) = -Sec(x)
  // Reduce to [0, 2*Pi)
  let k_mod = ((k % (2 * n)) + 2 * n) % (2 * n);
  if let Some(special) = in_twelfths(k_mod, n).and_then(sec_twelfth_special) {
    return Some(special);
  }
  // Use Sec(x) = Sec(2*Pi - x) symmetry to reduce to [0, Pi]
  let k2 = if k_mod > n { 2 * n - k_mod } else { k_mod };
  // In [0, Pi]: Sec(Pi - x) = -Sec(x), so reduce to [0, Pi/2]
  let (k_ref, sign) = if k2 * 2 > n {
    (n - k2, -1i64) // Pi - angle
  } else {
    (k2, 1)
  };
  // Check for Pi/2: k_ref*2 == n means Sec(Pi/2) = ComplexInfinity
  if k_ref * 2 == n {
    return Some(id_expr("ComplexInfinity"));
  }
  let g = gcd_i128(k_ref as i128, n as i128) as i64;
  let (kr, nr) = (k_ref / g, n / g);

  let val = match (kr, nr) {
    (0, _) => Expr::Integer(1),
    // Sec(Pi/6) = 2/Sqrt[3]
    (1, 6) => div2(Expr::Integer(2), make_sqrt(Expr::Integer(3))),
    // Sec(Pi/4) = Sqrt[2]
    (1, 4) => make_sqrt(Expr::Integer(2)),
    // Sec(Pi/3) = 2
    (1, 3) => Expr::Integer(2),
    // Sec(Pi/5) = -1 + Sqrt[5]
    (1, 5) => lit("-1 + Sqrt[5]"),
    // Sec(2*Pi/5) = 1 + Sqrt[5]
    (2, 5) => lit("1 + Sqrt[5]"),
    // Sec(Pi/12) = Sqrt[2]*(-1 + Sqrt[3])
    (1, 12) => lit("Sqrt[2]*(-1 + Sqrt[3])"),
    // Sec(5*Pi/12) = Sqrt[2]*(1 + Sqrt[3])
    (5, 12) => lit("Sqrt[2]*(1 + Sqrt[3])"),
    // Sec(Pi/10) = 1/Sqrt[5/8 + Sqrt[5]/8]
    (1, 10) => lit("1/Sqrt[5/8 + Sqrt[5]/8]"),
    // Sec(3*Pi/10) = 1/Sqrt[5/8 - Sqrt[5]/8]
    (3, 10) => lit("1/Sqrt[5/8 - Sqrt[5]/8]"),
    // No radical form: fold to the canonical first-octant Sec/Csc.
    _ => return octant_fallback("Sec", "Csc", kr, nr, sign, k_orig, n),
  };

  if sign == -1 {
    Some(negate_expr(val))
  } else {
    Some(val)
  }
}

fn exact_csc(k: i64, n: i64) -> Option<Expr> {
  let k_orig = k;
  // Csc has period 2*Pi, Csc(-x) = -Csc(x), Csc(Pi-x) = Csc(x)
  // Reduce to [0, 2*Pi)
  let k_mod = ((k % (2 * n)) + 2 * n) % (2 * n);
  // Csc(0) and Csc(Pi) are ComplexInfinity
  if k_mod == 0 || k_mod == n {
    return Some(id_expr("ComplexInfinity"));
  }
  if let Some(special) = in_twelfths(k_mod, n)
    .and_then(|m| sec_twelfth_special((6 - m).rem_euclid(24)))
  {
    return Some(special);
  }
  // Use Csc(2*Pi - x) = -Csc(x) to reduce to [0, Pi]
  let (k2, sign1) = if k_mod > n {
    (2 * n - k_mod, -1i64)
  } else {
    (k_mod, 1)
  };
  // In (0, Pi): Csc(Pi - x) = Csc(x), so reduce to (0, Pi/2]
  let k_ref = if k2 * 2 > n { n - k2 } else { k2 };

  let g = gcd_i128(k_ref as i128, n as i128) as i64;
  let (kr, nr) = (k_ref / g, n / g);

  let val = match (kr, nr) {
    // Csc(Pi/2) = 1
    (1, 2) => Expr::Integer(1),
    // Csc(Pi/6) = 2
    (1, 6) => Expr::Integer(2),
    // Csc(Pi/4) = Sqrt[2]
    (1, 4) => make_sqrt(Expr::Integer(2)),
    // Csc(Pi/3) = 2/Sqrt[3]
    (1, 3) => div2(Expr::Integer(2), make_sqrt(Expr::Integer(3))),
    // Csc(Pi/5) = 1/Sqrt[5/8 - Sqrt[5]/8]
    (1, 5) => lit("1/Sqrt[5/8 - Sqrt[5]/8]"),
    // Csc(2*Pi/5) = 1/Sqrt[5/8 + Sqrt[5]/8]
    (2, 5) => lit("1/Sqrt[5/8 + Sqrt[5]/8]"),
    // Csc(Pi/12) = Sqrt[2]*(1 + Sqrt[3])
    (1, 12) => lit("Sqrt[2]*(1 + Sqrt[3])"),
    // Csc(5*Pi/12) = Sqrt[2]*(-1 + Sqrt[3])
    (5, 12) => lit("Sqrt[2]*(-1 + Sqrt[3])"),
    // Csc(Pi/10) = 1 + Sqrt[5]
    (1, 10) => lit("1 + Sqrt[5]"),
    // Csc(3*Pi/10) = -1 + Sqrt[5]
    (3, 10) => lit("-1 + Sqrt[5]"),
    // No radical form: fold to the canonical first-octant Csc/Sec.
    _ => return octant_fallback("Csc", "Sec", kr, nr, sign1, k_orig, n),
  };

  if sign1 == -1 {
    Some(negate_expr(val))
  } else {
    Some(val)
  }
}

fn exact_cot(k: i64, n: i64) -> Option<Expr> {
  let k_orig = k;
  // Cot has period Pi, Cot(-x) = -Cot(x)
  // Reduce k*Pi/n mod Pi => (k mod n)*Pi/n
  let k_mod = ((k % n) + n) % n;
  // Cot(0) = ComplexInfinity
  if k_mod == 0 {
    return Some(id_expr("ComplexInfinity"));
  }
  // Cot(Pi/2) = 0
  if k_mod * 2 == n {
    return Some(Expr::Integer(0));
  }
  // Use Cot(Pi - x) = -Cot(x) to reduce to (0, Pi/2)
  let (k_ref, sign) = if k_mod * 2 > n {
    (n - k_mod, -1i64)
  } else {
    (k_mod, 1)
  };

  let g = gcd_i128(k_ref as i128, n as i128) as i64;
  let (kr, nr) = (k_ref / g, n / g);

  let val = match (kr, nr) {
    // Cot(Pi/12) = 2 + Sqrt[3]
    (1, 12) => plus2(Expr::Integer(2), make_sqrt(Expr::Integer(3))),
    // Cot(Pi/6) = Sqrt[3]
    (1, 6) => make_sqrt(Expr::Integer(3)),
    // Cot(Pi/4) = 1
    (1, 4) => Expr::Integer(1),
    // Cot(Pi/3) = 1/Sqrt[3]
    (1, 3) => div2(Expr::Integer(1), make_sqrt(Expr::Integer(3))),
    // Cot(5*Pi/12) = 2 - Sqrt[3]
    (5, 12) => minus2(Expr::Integer(2), make_sqrt(Expr::Integer(3))),
    // Cot(Pi/5) = Sqrt[1 + 2/Sqrt[5]]
    (1, 5) => lit("Sqrt[1 + 2/Sqrt[5]]"),
    // Cot(2*Pi/5) = Sqrt[1 - 2/Sqrt[5]]
    (2, 5) => lit("Sqrt[1 - 2/Sqrt[5]]"),
    // Cot(Pi/10) = Sqrt[5 + 2*Sqrt[5]]
    (1, 10) => lit("Sqrt[5 + 2*Sqrt[5]]"),
    // Cot(3*Pi/10) = Sqrt[5 - 2*Sqrt[5]]
    (3, 10) => lit("Sqrt[5 - 2*Sqrt[5]]"),
    // No radical form: fold to the canonical first-octant Cot/Tan.
    _ => return octant_fallback("Cot", "Tan", kr, nr, sign, k_orig, n),
  };

  if sign == -1 {
    if matches!(val, Expr::Integer(0)) {
      Some(Expr::Integer(0))
    } else {
      Some(negate_expr(val))
    }
  } else {
    Some(val)
  }
}

/// Canonicalize an exact-value table result with one evaluation pass. The
/// tables build raw BinaryOp trees (e.g. Divide[1, Sqrt[2]]) that would
/// otherwise nest instead of simplifying in downstream arithmetic like
/// 2/Sin[Pi/4]. A negated sum distributes its sign first, so Cot[-Pi/12]
/// keeps wolframscript's "-2 - Sqrt[3]" form rather than "-(2 + Sqrt[3])".
fn canonicalize_exact_trig_value(
  exact: &Expr,
) -> Result<Expr, InterpreterError> {
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = &exact
    && let Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } = operand.as_ref()
  {
    let distributed = plus2(
      negate_expr((**left).clone()),
      negate_expr((**right).clone()),
    );
    return crate::evaluator::evaluate_expr_to_expr(&distributed);
  }
  crate::evaluator::evaluate_expr_to_expr(exact)
}

pub fn negate_expr(mut expr: Expr) -> Expr {
  match &mut expr {
    Expr::Identifier(name) if name == "ComplexInfinity" => return expr,
    Expr::Integer(n) => return Expr::Integer(-*n),
    Expr::Real(f) => return Expr::Real(-*f),
    // --x => x (collapse instead of stacking another wrapper)
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      return *std::mem::replace(operand, Box::new(Expr::Integer(0)));
    }
    // Times with a leading numeric coefficient: negate the coefficient,
    // collapsing Times[-1, x] => x.
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() >= 2
        && matches!(&args[0], Expr::Integer(_))
        && !matches!(&args[0], Expr::Integer(0)) =>
    {
      let Expr::Integer(n) = args[0] else {
        unreachable!()
      };
      if n == -1 && args.len() == 2 {
        return args[1].clone();
      }
      if n == -1 {
        let rest: Vec<Expr> = args[1..].to_vec();
        return times(rest);
      }
      let mut new_args = std::mem::take(args);
      new_args[0] = Expr::Integer(-n);
      return Expr::FunctionCall {
        name: "Times".to_string(),
        args: new_args,
      };
    }
    // Times with a leading machine-real coefficient: negate it in place
    // (-(-2. a) => 2. a) instead of stacking a -1 that turns the term back
    // into a negative one for callers that flip signs term by term.
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() >= 2
        && matches!(&args[0], Expr::Real(_)) =>
    {
      let mut new_args = std::mem::take(args);
      new_args[0] = negate_expr(new_args[0].clone());
      return Expr::FunctionCall {
        name: "Times".to_string(),
        args: new_args,
      };
    }
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() >= 2
        && matches!(&args[0], Expr::FunctionCall { name: rn, args: ra }
          if rn == "Rational" && ra.len() == 2 && matches!(&ra[0], Expr::Integer(_))) =>
    {
      let mut new_args = std::mem::take(args);
      new_args[0] = negate_expr(new_args[0].clone());
      return Expr::FunctionCall {
        name: "Times".to_string(),
        args: new_args,
      };
    }
    Expr::BinaryOp { op, left, right }
      if *op == BinaryOperator::Times
        && matches!(left.as_ref(), Expr::Integer(n) if *n != 0) =>
    {
      let Expr::Integer(n) = **left else {
        unreachable!()
      };
      if n == -1 {
        return *std::mem::replace(right, Box::new(Expr::Integer(0)));
      }
      let right = std::mem::replace(right, Box::new(Expr::Integer(0)));
      return Expr::BinaryOp {
        op: BinaryOperator::Times,
        left: Box::new(Expr::Integer(-n)),
        right,
      };
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let Expr::Integer(n) = &args[0] {
        return call("Rational", vec![Expr::Integer(-n), args[1].clone()]);
      }
      let name = std::mem::take(name);
      let args = std::mem::take(args);
      return times(vec![Expr::Integer(-1), Expr::FunctionCall { name, args }]);
    }
    // Canonical (evaluated) sums distribute the sign over every term, just
    // like the BinaryOp arm below, so -Plus[2, Sqrt[3]] stays the additive
    // "-2 - Sqrt[3]" instead of the factored "-(2 + Sqrt[3])".
    Expr::FunctionCall { name, args } if name == "Plus" => {
      let args = std::mem::take(args);
      return plus(args.iter().map(|a| negate_expr(a.clone())).collect());
    }
    // -(a + b) => (-a) + (-b): distribute over a sum so the result keeps the
    // flattened additive form Wolfram displays (e.g. -(-1 + Sqrt[5]) => 1 - Sqrt[5]).
    Expr::BinaryOp { op, left, right } if *op == BinaryOperator::Plus => {
      let left = std::mem::replace(left, Box::new(Expr::Integer(0)));
      let right = std::mem::replace(right, Box::new(Expr::Integer(0)));
      return plus2(negate_expr(*left), negate_expr(*right));
    }
    // -(a - b) => (-a) + b: likewise distribute over a difference so the
    // result keeps the additive form (e.g. -(2 - Sqrt[3]) => -2 + Sqrt[3]).
    Expr::BinaryOp { op, left, right } if *op == BinaryOperator::Minus => {
      let left = std::mem::replace(left, Box::new(Expr::Integer(0)));
      let right = std::mem::replace(right, Box::new(Expr::Integer(0)));
      return plus2(negate_expr(*left), *right);
    }
    // -(a/b) => Times[-1, a/b] to match Wolfram output style
    Expr::BinaryOp { op, left, right } if *op == BinaryOperator::Divide => {
      // If numerator is an integer, negate it directly: -(n/b) => (-n)/b
      if let Expr::Integer(n) = &**left
        && *n > 1
      {
        let neg_left = Box::new(Expr::Integer(-*n));
        let right = std::mem::replace(right, Box::new(Expr::Integer(0)));
        return Expr::BinaryOp {
          op: BinaryOperator::Divide,
          left: neg_left,
          right,
        };
      }
      // Otherwise pull the denominator's integer factor into a -1/k
      // coefficient, matching Wolfram: -(Sqrt[3]/2) => -1/2*Sqrt[3] and
      // -((-1 + Sqrt[3])/(2 Sqrt[2])) => -1/2*(-1 + Sqrt[3])/Sqrt[2].
      if let Some((k, rest)) = denom_integer_factor(right) {
        let mut factors = vec![make_rational(-1, k), (**left).clone()];
        if let Some(rest) = rest {
          factors.push(pow2(rest, Expr::Integer(-1)));
        }
        return times(factors);
      }
      // fall through to default
    }
    _ => {}
  }
  // Default: wrap in Times[-1, expr]
  neg(expr)
}

/// Split a denominator into `(k, rest)` where `k > 1` is its leading positive
/// integer factor and `rest` is the remaining (non-integer) part, or `None`
/// when there is no such integer factor. `2` → `(2, None)`,
/// `2*Sqrt[2]` → `(2, Some(Sqrt[2]))`.
fn denom_integer_factor(denom: &Expr) -> Option<(i128, Option<Expr>)> {
  match denom {
    Expr::Integer(n) if *n > 1 => Some((*n, None)),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      if let Expr::Integer(n) = &args[0]
        && *n > 1
      {
        let rest: Vec<Expr> = args[1..].to_vec();
        let rest_expr = if rest.len() == 1 {
          rest.into_iter().next().unwrap()
        } else {
          times(rest)
        };
        Some((*n, Some(rest_expr)))
      } else {
        None
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if let Expr::Integer(n) = left.as_ref()
        && *n > 1
      {
        Some((*n, Some((**right).clone())))
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Build a Complex float result expression from real and imaginary parts.
fn build_complex_float_result(
  re: f64,
  im: f64,
) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_function_call_ast(
    "Complex",
    &[Expr::Real(re), Expr::Real(im)],
  )
}

/// Correctly rounded `atanh` of a machine real in (-1, 1), so that
/// `N[ArcTanh[1/2]]` and `ArcTanh[0.5]` agree on every platform.
pub(crate) fn atanh_f64(x: f64) -> f64 {
  cr::atanh(x)
}

/// Correctly rounded `sin`/`cos`/`sinh`/`cosh` (and the inverse `atan`,
/// `asin`, `atan`, `atanh` and `acosh`) of a machine real. The
/// platform libm's versions differ by ULPs between macOS, glibc and MSVC, which
/// would move the last digit of the complex machine values built from them.
mod cr {
  use astro_float::{BigFloat, Consts, RoundingMode};

  fn eval(
    x: f64,
    f: impl Fn(&BigFloat, &mut Consts) -> BigFloat,
    fallback: fn(f64) -> f64,
  ) -> f64 {
    const BITS: usize = 192;
    let Ok(mut cc) = crate::functions::math_ast::numerical::astro_consts()
    else {
      return fallback(x);
    };
    let r = f(
      &crate::functions::math_ast::numerical::bigfloat_from_f64(x, BITS),
      &mut cc,
    );
    super::super::numerical::bigfloat_to_f64_approx(&r).unwrap_or(fallback(x))
  }

  pub(super) fn sin(x: f64) -> f64 {
    eval(x, |v, cc| v.sin(192, RoundingMode::ToEven, cc), f64::sin)
  }
  pub(super) fn sinc(x: f64) -> f64 {
    eval(
      x,
      |v, cc| {
        v.sin(192, RoundingMode::ToEven, cc)
          .div(v, 192, RoundingMode::ToEven)
      },
      |v| v.sin() / v,
    )
  }
  pub(super) fn cos(x: f64) -> f64 {
    eval(x, |v, cc| v.cos(192, RoundingMode::ToEven, cc), f64::cos)
  }
  pub(super) fn sinh(x: f64) -> f64 {
    eval(x, |v, cc| v.sinh(192, RoundingMode::ToEven, cc), f64::sinh)
  }
  pub(super) fn asin(x: f64) -> f64 {
    eval(x, |v, cc| v.asin(192, RoundingMode::ToEven, cc), f64::asin)
  }
  pub(super) fn atan(x: f64) -> f64 {
    eval(x, |v, cc| v.atan(192, RoundingMode::ToEven, cc), f64::atan)
  }
  pub(super) fn atanh(x: f64) -> f64 {
    eval(
      x,
      |v, cc| v.atanh(192, RoundingMode::ToEven, cc),
      f64::atanh,
    )
  }
  pub(super) fn cosh(x: f64) -> f64 {
    eval(x, |v, cc| v.cosh(192, RoundingMode::ToEven, cc), f64::cosh)
  }
  pub(super) fn acosh(x: f64) -> f64 {
    eval(
      x,
      |v, cc| v.acosh(192, RoundingMode::ToEven, cc),
      f64::acosh,
    )
  }
}

/// Evaluate the whole sinc quotient before rounding to machine precision.
pub fn sinc_machine(x: f64) -> f64 {
  if x == 0.0 { 1.0 } else { cr::sinc(x) }
}

/// Evaluate one of the circular/hyperbolic functions at a complex float
/// `re + im*I` by combining the complex sine/cosine (or sinh/cosh).
/// Returns `None` for a pure real argument or an unknown name.
fn complex_float_trig(
  name: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if !contains_float(arg) {
    return None;
  }
  let (a, b) = try_extract_complex_float(arg)?;
  if b == 0.0 && !has_inexact_imag_term(arg) {
    return None;
  }
  let recip = |(re, im): (f64, f64)| {
    let den = re * re + im * im;
    (re / den, -im / den)
  };
  // Tanh and Tan take the double-angle forms, and Coth and Cot their
  // reciprocals: those are the roundings wolframscript's machine values have, to
  // the last bit, where a quotient of the complex sinh/cosh drifts by one.
  let tanh = || {
    let d = cr::cosh(2.0 * a) + cr::cos(2.0 * b);
    (cr::sinh(2.0 * a) / d, cr::sin(2.0 * b) / d)
  };
  match name {
    "Tanh" => return Some(build_complex_float_result(tanh().0, tanh().1)),
    "Coth" => {
      let r = recip(tanh());
      return Some(build_complex_float_result(r.0, r.1));
    }
    "Tan" | "Cot" => {
      let d = cr::cos(2.0 * a) + cr::cosh(2.0 * b);
      let tan = (cr::sin(2.0 * a) / d, cr::sinh(2.0 * b) / d);
      let r = if name == "Tan" { tan } else { recip(tan) };
      return Some(build_complex_float_result(r.0, r.1));
    }
    _ => {}
  }
  let (s, c) = match name {
    "Tanh" | "Coth" | "Sech" | "Csch" => (
      (cr::sinh(a) * cr::cos(b), cr::cosh(a) * cr::sin(b)),
      (cr::cosh(a) * cr::cos(b), cr::sinh(a) * cr::sin(b)),
    ),
    "Cot" | "Sec" | "Csc" => (
      (cr::sin(a) * cr::cosh(b), cr::cos(a) * cr::sinh(b)),
      (cr::cos(a) * cr::cosh(b), -(cr::sin(a) * cr::sinh(b))),
    ),
    _ => return None,
  };
  let div = |n: (f64, f64), d: (f64, f64)| {
    let den = d.0 * d.0 + d.1 * d.1;
    ((n.0 * d.0 + n.1 * d.1) / den, (n.1 * d.0 - n.0 * d.1) / den)
  };
  let r = match name {
    "Sech" | "Sec" => div((1.0, 0.0), c),
    _ => div((1.0, 0.0), s),
  };
  Some(build_complex_float_result(r.0, r.1))
}

/// Check if an argument is Indeterminate or ComplexInfinity.
/// For periodic/trig functions, both should return Indeterminate.
fn is_indeterminate_or_complex_infinity(expr: &Expr) -> bool {
  matches!(expr, Expr::Identifier(s) if s == "Indeterminate" || s == "ComplexInfinity")
}

/// If `arg` has the imaginary unit `I` as a factor, return the product of the
/// remaining factors `z` (so `arg == I*z`). Handles `I` alone (z = 1) and the
/// `Times` form (`I x`, `2 I x`, `-I x`, …).
/// If `term` is `c Pi I` for a rational `c` (times `Pi` times the imaginary
/// unit), return `c` as `(num, den)` in lowest terms with `den > 0`. The
/// imaginary unit may appear as the identifier `I` or as the pure-imaginary
/// `Complex[0, c]`; integer and rational scalar factors are folded in. Any other
/// factor makes this return None.
fn imaginary_pi_coeff(term: &Expr) -> Option<(i128, i128)> {
  // Flatten nested products: `3 Pi I / 2` parses as
  // `Times[Rational[3,2], Times[I, Pi]]`, so gather all leaf factors first.
  fn flatten(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          flatten(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        flatten(left, out);
        flatten(right, out);
      }
      _ => out.push(e.clone()),
    }
  }
  let is_product = matches!(term, Expr::FunctionCall { name, .. } if name == "Times")
    || matches!(
      term,
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    );
  if !is_product {
    return None;
  }
  let mut factors = Vec::new();
  flatten(term, &mut factors);
  let rational_parts = |e: &Expr| -> Option<(i128, i128)> {
    match e {
      Expr::Integer(n) => Some((*n, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(a), Expr::Integer(b)) => Some((*a, *b)),
          _ => None,
        }
      }
      _ => None,
    }
  };
  let (mut num, mut den): (i128, i128) = (1, 1);
  let mut has_pi = false;
  let mut has_imag = false;
  for f in &factors {
    match f {
      Expr::Constant(s) | Expr::Identifier(s) if s == "Pi" => {
        if has_pi {
          return None;
        }
        has_pi = true;
      }
      Expr::Identifier(s) if s == "I" => {
        if has_imag {
          return None;
        }
        has_imag = true;
      }
      // Complex[0, c] = c*I (a pure-imaginary integer/rational coefficient).
      Expr::FunctionCall { name: cn, args: ca }
        if cn == "Complex" && ca.len() == 2 =>
      {
        if has_imag || !matches!(&ca[0], Expr::Integer(0)) {
          return None;
        }
        has_imag = true;
        let (a, b) = rational_parts(&ca[1])?;
        num = num.checked_mul(a)?;
        den = den.checked_mul(b)?;
      }
      // Any remaining factor must be an integer or rational scalar.
      _ => {
        let (a, b) = rational_parts(f)?;
        num = num.checked_mul(a)?;
        den = den.checked_mul(b)?;
      }
    }
  }
  if !(has_pi && has_imag) {
    return None;
  }
  Some(rat_reduce(num, den))
}

fn is_sum(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    )
}

/// Split a sum `rest + c Pi I` into the reduced rational `c` (numerator,
/// positive denominator) and the remaining terms. Returns `None` when `arg` is
/// not a sum, has no rational imaginary-`Pi` term, or consists of nothing but
/// such terms.
fn extract_imaginary_pi_shift(arg: &Expr) -> Option<((i128, i128), Expr)> {
  let is_sum = matches!(arg, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      arg,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    );
  if !is_sum {
    return None;
  }
  let mut terms = Vec::new();
  collect_plus_terms(arg, &mut terms);
  let (mut num, mut den): (i128, i128) = (0, 1);
  let mut rest: Vec<Expr> = Vec::new();
  let mut saw_pi_term = false;
  for t in terms {
    match imaginary_pi_coeff(&t) {
      Some((n, d)) => {
        saw_pi_term = true;
        num = num.checked_mul(d)?.checked_add(n.checked_mul(den)?)?;
        den = den.checked_mul(d)?;
      }
      None => rest.push(t),
    }
  }
  if rest.is_empty() || !saw_pi_term || den == 0 {
    return None;
  }
  if den < 0 {
    num = -num;
    den = -den;
  }
  let (num, den) = rat_reduce(num, den);
  let rest_expr = if rest.len() == 1 {
    rest.into_iter().next().unwrap()
  } else {
    plus(rest)
  };
  Some(((num, den), rest_expr))
}

/// Quarter-turn table for `func[z + k Pi I/2]`: the reduced head and a phase
/// factor encoded as 0 = 1, 1 = -1, 2 = I, 3 = -I.
fn hyperbolic_quarter_turn(func: &str, k: i64) -> Option<(&'static str, u8)> {
  let m4 = k.rem_euclid(4) as usize;
  let m2 = k.rem_euclid(2) as usize;
  Some(match func {
    // Period 2 Pi I (4 quarter turns), with a Cosh <-> Sinh swap each turn.
    "Cosh" => [("Cosh", 0), ("Sinh", 2), ("Cosh", 1), ("Sinh", 3)][m4],
    "Sinh" => [("Sinh", 0), ("Cosh", 2), ("Sinh", 1), ("Cosh", 3)][m4],
    "Sech" => [("Sech", 0), ("Csch", 3), ("Sech", 1), ("Csch", 2)][m4],
    "Csch" => [("Csch", 0), ("Sech", 3), ("Csch", 1), ("Sech", 2)][m4],
    // Period Pi I (2 quarter turns): a Tanh <-> Coth swap, no phase factor.
    "Tanh" => [("Tanh", 0), ("Coth", 0)][m2],
    "Coth" => [("Coth", 0), ("Tanh", 0)][m2],
    _ => return None,
  })
}

/// `func[z + c Pi I]` for a rational `c` outside of [-1/4, 1/4], reduced into
/// this range by quarter turns (an even number of them where two would do):
/// `Cosh[a + Pi I/3]` is `I Sinh[a - Pi I/6]` and `Cosh[a + 3 Pi I/4]` is
/// `-Cosh[a - Pi I/4]`, and `Tanh[z + Pi I/2]` is `Coth[z]`. (Sums that lead with the shift are functions of
/// `Pi c - I z`, see `imaginary_arg_reduction`.)
fn hyperbolic_rational_pi_shift(
  func: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let ((num, den), rest) = extract_imaginary_pi_shift(arg)?;
  let twice = num.checked_mul(2)?;
  let (div, rem) = (twice.div_euclid(den), twice.rem_euclid(den));
  let up = 2 * rem > den || (2 * rem == den && div % 2 != 0);
  let turns = div + i128::from(up);
  if turns == 0 {
    return None;
  }
  let (target, phase) =
    hyperbolic_quarter_turn(func, i64::try_from(turns).ok()?)?;
  let residue = twice - turns * den;
  let inner = if residue == 0 {
    rest
  } else {
    let shift = make_rational(residue, 2 * den);
    plus(vec![rest, times(vec![shift, id_expr("I"), id_expr("Pi")])])
  };
  let reduced = crate::evaluator::evaluate_expr_to_expr(&inner)
    .and_then(|z| crate::evaluator::evaluate_function_call_ast(target, &[z]));
  Some(reduced.and_then(|value| {
    crate::evaluator::evaluate_expr_to_expr(&match phase {
      0 => value,
      1 => negate_expr(value),
      2 => times(vec![id_expr("I"), value]),
      _ => times(vec![Expr::Integer(-1), id_expr("I"), value]),
    })
  }))
}

/// `Times[factors…]`, collapsing the single-factor case.
fn mk_times(factors: Vec<Expr>) -> Expr {
  if factors.len() == 1 {
    factors.into_iter().next().unwrap()
  } else {
    times(factors)
  }
}

fn extract_imaginary_factor(arg: &Expr) -> Option<Expr> {
  if matches!(arg, Expr::Identifier(s) if s == "I") {
    return Some(Expr::Integer(1));
  }
  // An exact imaginary number: `2 I`, `-I/2`.
  if let Some(((0, _), (im_num, im_den))) = try_extract_complex_exact(arg)
    && im_num != 0
  {
    return Some(make_rational(im_num, im_den));
  }
  if let Expr::FunctionCall { name, args } = arg
    && name == "Times"
  {
    let mut i_count = 0;
    let mut other: Vec<Expr> = Vec::new();
    for a in args {
      if matches!(a, Expr::Identifier(s) if s == "I") {
        i_count += 1;
      } else {
        other.push(a.clone());
      }
    }
    if i_count == 1 {
      return Some(match other.len() {
        0 => Expr::Integer(1),
        1 => other.into_iter().next().unwrap(),
        _ => times(other),
      });
    }
  }
  None
}

/// A (hyperbolic) trig function of an argument that rewrites it as a whole:
/// an imaginary one, or a call of an inverse function.
fn argument_reduction(
  func: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  imaginary_arg_reduction(func, arg)
    .or_else(|| at_shifted_imaginary_angle(func, arg))
    .or_else(|| of_degrees(func, arg))
    .or_else(|| of_reciprocal_inverse(func, arg).map(Ok))
}

/// `f[(a + b I) Pi]` for a half-integer `a` (half-integer `b` for a
/// hyperbolic function): the quarter turns go away, `Sin[(1 + I) Pi]` is
/// `-I Sinh[Pi]`.
fn at_shifted_imaginary_angle(
  func: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let mut factors = crate::functions::collect_multiplicative_factors(arg);
  let pi = factors.iter().position(
    |e| matches!(e, Expr::Constant(s) | Expr::Identifier(s) if s == "Pi"),
  )?;
  factors.remove(pi);
  let (mut re, mut im) = crate::functions::math_ast::try_extract_complex_exact(
    &if factors.len() == 1 {
      factors.remove(0)
    } else {
      times(factors)
    },
  )?;
  if re.0 == 0 || im.0 == 0 {
    return None;
  }
  // `Sinh[z]` is `-I Sin[I z]` and `Cosh[z]` is `Cos[I z]`.
  let (circular, mut turns) = match func {
    "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" => (func, 0),
    "Sinh" => ("Sin", 3),
    "Cosh" => ("Cos", 0),
    "Tanh" => ("Tan", 3),
    "Coth" => ("Cot", 1),
    "Sech" => ("Sec", 0),
    "Csch" => ("Csc", 1),
    _ => return None,
  };
  if circular != func {
    (re, im) = ((im.0.checked_neg()?, im.1), re);
  }
  // The quarter turns of the real part.
  let (p, q) = re;
  if q != 1 && q != 2 {
    return None;
  }
  let quarters = if q == 1 { p.checked_mul(2)? } else { p };
  let odd = quarters % 2 != 0;
  let flips = i32::from(quarters.rem_euclid(4) >= 2);
  // (`turns` counts factors of I: Sin is I Sinh, Cos is Cosh of the rest.)
  let (target, own) = match (circular, odd) {
    ("Sin", false) => ("Sinh", 1 + 2 * flips),
    ("Sin", true) => ("Cosh", 2 * flips),
    ("Cos", false) => ("Cosh", 2 * flips),
    ("Cos", true) => ("Sinh", 3 + 2 * flips),
    ("Tan", false) => ("Tanh", 1),
    ("Tan", true) => ("Coth", 1),
    ("Cot", false) => ("Coth", 3),
    ("Cot", true) => ("Tanh", 3),
    ("Sec", false) => ("Sech", 2 * flips),
    ("Sec", true) => ("Csch", 1 + 2 * flips),
    ("Csc", false) => ("Csch", 3 + 2 * flips),
    _ => ("Sech", 2 * flips),
  };
  turns += own;
  let value =
    call1(target, times2(make_rational(im.0, im.1), const_expr("Pi")));
  let unit = match turns.rem_euclid(4) {
    0 => vec![],
    1 => vec![id_expr("I")],
    2 => vec![Expr::Integer(-1)],
    _ => vec![Expr::Integer(-1), id_expr("I")],
  };
  let result = unit.into_iter().fold(value, |e, f| times2(f, e));
  Some(crate::evaluator::evaluate_expr_to_expr(&result))
}

/// `f[r Degree]` for a rational `r`: what `f` is of the angle in radians,
/// with the angles that are left written in degrees again (`Cos[182 Degree]`
/// is `-Cos[2*Degree]`). `None` when the angle is reduced already.
fn of_degrees(
  func: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if !matches!(func, "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc") {
    return None;
  }
  // (`10 Degree + Pi` is in degrees too.)
  if !crate::functions::polynomial_ast::collect_additive_terms(arg)
    .iter()
    .any(in_degrees)
  {
    return None;
  }
  let (k, n) = try_symbolic_pi_fraction(arg)?;
  let angle = make_rational_times_pi(k as i128, n as i128);
  let value = match crate::evaluator::evaluate_function_call_ast(func, &[angle])
  {
    Ok(value) => value,
    Err(e) => return Some(Err(e)),
  };
  fn written_in_degrees(e: &Expr) -> Expr {
    if let Expr::FunctionCall { name, args } = e
      && matches!(name.as_str(), "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc")
      && let [angle] = &args[..]
      && let Some((k, n)) = pi_fraction_wide(angle)
    {
      let degrees = times2(make_rational(180 * k, n), const_expr("Degree"));
      return call1(
        name,
        crate::evaluator::evaluate_expr_to_expr(&degrees).unwrap_or(degrees),
      );
    }
    crate::syntax::map_children(e, &written_in_degrees)
  }
  let value = written_in_degrees(&value);
  let given = call1(func, arg.clone());
  (!crate::evaluator::expr_equal(&value, &given)).then_some(Ok(value))
}

/// A (hyperbolic) trig function of `ArcCot`, `ArcSec`, `ArcCsc` (and the
/// hyperbolic duals) as the algebraic function that it is, through the
/// inverse function of the reciprocal: `Cos[ArcCot[x]]` is
/// `Cos[ArcTan[1/x]]`, `1/Sqrt[1 + x^(-2)]`. `Coth`, `Sech` and `Csch` of any
/// inverse hyperbolic function are the reciprocals of `Tanh`, `Cosh` and
/// `Sinh` of it.
fn of_reciprocal_inverse(func: &str, arg: &Expr) -> Option<Expr> {
  use crate::functions::primitive_rules::form;
  let Expr::FunctionCall {
    name: inverse,
    args,
  } = arg
  else {
    return None;
  };
  let [x] = &args[..] else { return None };
  if inverse.strip_prefix("Arc") == Some(func) {
    return Some(x.clone());
  }
  let hyperbolic = func.ends_with('h');
  if hyperbolic != inverse.ends_with('h') {
    return None;
  }
  let through = match inverse.as_str() {
    "ArcCot" => "ArcTan",
    "ArcSec" => "ArcCos",
    "ArcCsc" => "ArcSin",
    "ArcCoth" => "ArcTanh",
    "ArcCsch" => "ArcSinh",
    // (`Sqrt[(1 - x)/(1 + x)]` has the fractions of `1/x` cleared.)
    "ArcSech" => {
      let template = match func {
        "Sinh" => "Sqrt[(1 - x$)/(1 + x$)] (1 + x$)/x$",
        "Cosh" => "1/x$",
        "Tanh" => "Sqrt[(1 - x$)/(1 + x$)] (1 + x$)",
        "Coth" => "1/(Sqrt[(1 - x$)/(1 + x$)] (1 + x$))",
        "Csch" => "x$/(Sqrt[(1 - x$)/(1 + x$)] (1 + x$))",
        _ => return None,
      };
      return Some(form(template, &[("x$", x)]));
    }
    "ArcTanh" | "ArcCosh" | "ArcSinh" => {
      let reciprocal = match func {
        "Coth" => "Tanh",
        "Sech" => "Cosh",
        "Csch" => "Sinh",
        _ => return None,
      };
      let value = crate::evaluator::evaluate_function_call_ast(
        reciprocal,
        std::slice::from_ref(arg),
      )
      .ok()?;
      return Some(form("1/v$", &[("v$", &value)]));
    }
    _ => return None,
  };
  let reciprocal = form("1/x$", &[("x$", x)]);
  crate::evaluator::evaluate_expr_to_expr(&call1(
    func,
    call1(through, reciprocal),
  ))
  .ok()
}

/// Reduce a (hyperbolic) trig function of an imaginary argument `I*z` to its
/// counterpart, matching wolframscript:
///   Cos[I z]=Cosh[z], Sin[I z]=I Sinh[z], Tan[I z]=I Tanh[z],
///   Cot[I z]=-I Coth[z], Sec[I z]=Sech[z], Csc[I z]=-I Csch[z], and the
///   hyperbolic duals Cosh[I z]=Cos[z], Sinh[I z]=I Sin[z], etc.
/// A sum is of the form `I*z` when its leading term is, `Cosh[I + x]` being
/// `Cos[1 - I x]`. Returns None for any other argument.
fn imaginary_arg_reduction(
  func: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let z = match extract_imaginary_factor(arg) {
    Some(z) => z,
    None if is_sum(arg) => imaginary_cofactor(arg).ok()??,
    None => return None,
  };
  // (counterpart, leading factor): 0 = none, 1 = I, -1 = -I.
  let (target, factor): (&str, i8) = match func {
    "Cos" => ("Cosh", 0),
    "Sin" => ("Sinh", 1),
    "Tan" => ("Tanh", 1),
    "Cot" => ("Coth", -1),
    "Sec" => ("Sech", 0),
    "Csc" => ("Csch", -1),
    "Cosh" => ("Cos", 0),
    "Sinh" => ("Sin", 1),
    "Tanh" => ("Tan", 1),
    "Coth" => ("Cot", -1),
    "Sech" => ("Sec", 0),
    "Csch" => ("Csc", -1),
    _ => return None,
  };
  let inner = match crate::evaluator::evaluate_function_call_ast(target, &[z]) {
    Ok(v) => v,
    Err(e) => return Some(Err(e)),
  };
  let result = match factor {
    0 => inner,
    1 => times(vec![id_expr("I"), inner]),
    _ => times(vec![Expr::Integer(-1), id_expr("I"), inner]),
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&result))
}

/// An inverse (hyperbolic) trig function of an imaginary argument `I*z`
/// reduced to its counterpart, as wolframscript does:
///   ArcSin[I z] = I ArcSinh[z], ArcTan[I z] = I ArcTanh[z],
///   ArcCot[I z] = -I ArcCoth[z], ArcCsc[I z] = -I ArcCsch[z],
/// and the hyperbolic duals (ArcSinh[I z] = I ArcSin[z], …). `z` is any
/// expression free of the imaginary unit: `ArcSin[(2*I)*x]` is
/// `I*ArcSinh[2*x]`, while `ArcSin[(1 + I)*x]` and `ArcSin[1 + I*x]` stay.
fn imaginary_inverse_reduction(
  func: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  fn has_imaginary(e: &Expr) -> bool {
    match e {
      Expr::Identifier(name) | Expr::Constant(name) => name == "I",
      Expr::FunctionCall { name, args } => {
        name == "Complex" || args.iter().any(has_imaginary)
      }
      Expr::BinaryOp { left, right, .. } => {
        has_imaginary(left) || has_imaginary(right)
      }
      Expr::UnaryOp { operand, .. } => has_imaginary(operand),
      Expr::List(items) => items.iter().any(has_imaginary),
      _ => false,
    }
  }
  let (target, factor): (&str, i128) = match func {
    "ArcSin" => ("ArcSinh", 1),
    "ArcTan" => ("ArcTanh", 1),
    "ArcCot" => ("ArcCoth", -1),
    "ArcCsc" => ("ArcCsch", -1),
    "ArcSinh" => ("ArcSin", 1),
    "ArcTanh" => ("ArcTan", 1),
    "ArcCoth" => ("ArcCot", -1),
    "ArcCsch" => ("ArcCsc", -1),
    _ => return None,
  };
  // Exact arguments only; a machine or arbitrary-precision number takes
  // the numeric path.
  fn has_inexact(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(..) => true,
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        args.iter().any(has_inexact)
      }
      Expr::BinaryOp { left, right, .. } => {
        has_inexact(left) || has_inexact(right)
      }
      Expr::UnaryOp { operand, .. } => has_inexact(operand),
      _ => false,
    }
  }
  if !has_imaginary(arg) || has_inexact(arg) {
    return None;
  }
  let z = crate::evaluator::evaluate_expr_to_expr(&times(vec![
    Expr::Integer(-1),
    id_expr("I"),
    arg.clone(),
  ]))
  .ok()?;
  if has_imaginary(&z) {
    return None;
  }
  let inner = match crate::evaluator::evaluate_function_call_ast(target, &[z]) {
    Ok(v) => v,
    Err(e) => return Some(Err(e)),
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&times(vec![
    Expr::Integer(factor),
    id_expr("I"),
    inner,
  ])))
}

/// Sin, Cos, Tan - Trigonometric functions (fully symbolic)
/// Only evaluate to float for Real arguments. For integer/symbolic args,
/// `Sqrt[1 +- x^2]` with the inner `1 +- x^2` evaluated so that a compound
/// argument's square expands (e.g. `(2 y)^2 -> 4 y^2`), matching wolframscript.
fn sqrt_one_pm_sq(x: &Expr, plus: bool) -> Expr {
  let x_sq = pow2(x.clone(), Expr::Integer(2));
  let join_op = if plus {
    BinaryOperator::Plus
  } else {
    BinaryOperator::Minus
  };
  let inner = binop(join_op, Expr::Integer(1), x_sq);
  let inner = crate::evaluator::evaluate_expr_to_expr(&inner).unwrap_or(inner);
  // Evaluate the Sqrt too, so a rational radicand collapses (e.g.
  // Cos[ArcSin[3/5]] = Sqrt[16/25] -> 4/5). A symbolic radicand such as
  // 1 - x^2 stays as Sqrt[1 - x^2].
  let sqrt = call1("Sqrt", inner);
  crate::evaluator::evaluate_expr_to_expr(&sqrt).unwrap_or(sqrt)
}

/// `Sqrt[1 - x^2]` (used for trig-of-inverse-trig identities).
fn sqrt_one_minus_sq(x: &Expr) -> Expr {
  sqrt_one_pm_sq(x, false)
}

/// `Sqrt[1 + x^2]`.
fn sqrt_one_plus_sq(x: &Expr) -> Expr {
  sqrt_one_pm_sq(x, true)
}

fn divide(num: Expr, den: Expr) -> Expr {
  let quotient = div2(num, den);
  // Evaluate so a rational numerator/denominator collapses, e.g.
  // Tan[ArcSin[3/5]] = (3/5)/(4/5) -> 3/4; a symbolic quotient such as
  // x/Sqrt[1 - x^2] is left in its canonical printed form.
  crate::evaluator::evaluate_expr_to_expr(&quotient).unwrap_or(quotient)
}

/// The bare reciprocal `1/x`, canonicalized the way wolframscript prints it:
/// `x^(-1)` for an atom, `1/(2 x)` for a product, `x^(-2)` for `x^2`, …
fn power_neg_one(x: &Expr) -> Expr {
  let p = pow(x.clone(), Expr::Integer(-1));
  crate::evaluator::evaluate_expr_to_expr(&p).unwrap_or(p)
}

/// Reciprocal trig (Sec/Csc/Cot) of an inverse-trig function, collapsed to its
/// algebraic form (the reciprocals of the Sin/Cos/Tan identities). Returns
/// `None` when the argument is not `ArcSin`/`ArcCos`/`ArcTan` of one argument.
fn reciprocal_trig_of_inverse(outer: &str, inner: &Expr) -> Option<Expr> {
  if let Some(result) = trig_of_point_angle(outer, inner) {
    return Some(result);
  }
  let (name, x) = match inner {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      (name.as_str(), &args[0])
    }
    _ => return None,
  };
  let result = match (outer, name) {
    // Inverse-function identities: F[ArcF[x]] = x.
    ("Sec", "ArcSec") => x.clone(),
    ("Csc", "ArcCsc") => x.clone(),
    ("Cot", "ArcCot") => x.clone(),
    ("Sec", "ArcSin") => divide(Expr::Integer(1), sqrt_one_minus_sq(x)),
    ("Sec", "ArcCos") => power_neg_one(x),
    ("Sec", "ArcTan") => sqrt_one_plus_sq(x),
    ("Csc", "ArcSin") => power_neg_one(x),
    ("Csc", "ArcCos") => divide(Expr::Integer(1), sqrt_one_minus_sq(x)),
    ("Csc", "ArcTan") => divide(sqrt_one_plus_sq(x), x.clone()),
    ("Cot", "ArcSin") => divide(sqrt_one_minus_sq(x), x.clone()),
    ("Cot", "ArcCos") => divide(x.clone(), sqrt_one_minus_sq(x)),
    ("Cot", "ArcTan") => power_neg_one(x),
    _ => return None,
  };
  Some(result)
}

/// A trigonometric function of `ArcTan[x, y]`, the angle of the point
/// `{x, y}`: `Cos[ArcTan[x, y]]` is `x/Sqrt[x^2 + y^2]`.
fn trig_of_point_angle(outer: &str, angle: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = angle else {
    return None;
  };
  let [x, y] = args.as_slice() else {
    return None;
  };
  if name != "ArcTan" {
    return None;
  }
  let radius = || {
    let square = |e: &Expr| pow(e.clone(), Expr::Integer(2));
    call1("Sqrt", plus2(square(x), square(y)))
  };
  let ratio = match outer {
    "Sin" => div2(y.clone(), radius()),
    "Cos" => div2(x.clone(), radius()),
    "Tan" => div2(y.clone(), x.clone()),
    "Cot" => div2(x.clone(), y.clone()),
    "Sec" => div2(radius(), x.clone()),
    "Csc" => div2(radius(), y.clone()),
    _ => return None,
  };
  crate::evaluator::evaluate_expr_to_expr(&ratio).ok()
}

/// `Sqrt[(-1 + x)/(1 + x)] * (1 + x)` — wolframscript's branch-cut form for
/// the hyperbolic-of-ArcCosh identities.
fn arccosh_branch_form(x: &Expr) -> Expr {
  let one_plus = plus2(Expr::Integer(1), x.clone());
  let minus_one_plus = plus2(Expr::Integer(-1), x.clone());
  let sqrt = call1("Sqrt", div2(minus_one_plus, one_plus.clone()));
  times(vec![sqrt, one_plus])
}

/// Hyperbolic (Sinh/Cosh/Tanh) of an inverse-hyperbolic function, collapsed to
/// its algebraic form. Returns `None` unless the argument is `ArcSinh`/
/// `ArcCosh`/`ArcTanh` of one argument.
fn hyperbolic_of_inverse(outer: &str, inner: &Expr) -> Option<Expr> {
  let (name, x) = match inner {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      (name.as_str(), &args[0])
    }
    _ => return None,
  };
  let result = match (outer, name) {
    // On the imaginary axis the root is one number: `I Sqrt[1 + y^2]`.
    ("Sinh", "ArcCosh")
      if crate::functions::predicate_ast::is_complex_number(x)
        && let Ok(y) = crate::evaluator::evaluate_expr_to_expr(&div2(
          x.clone(),
          const_expr("I"),
        ))
        && let Some((im, n)) = expr_to_rational(&y)
        && (im.abs(), n) != (1, 1) =>
    {
      times(vec![
        Expr::Integer(im.signum()),
        const_expr("I"),
        sqrt_one_plus_sq(&make_rational(im, n)),
      ])
    }
    ("Sinh", "ArcCosh") => arccosh_branch_form(x),
    ("Sinh", "ArcTanh") => divide(x.clone(), sqrt_one_minus_sq(x)),
    ("Cosh", "ArcSinh") => sqrt_one_plus_sq(x),
    ("Cosh", "ArcTanh") => divide(Expr::Integer(1), sqrt_one_minus_sq(x)),
    ("Tanh", "ArcSinh") => divide(x.clone(), sqrt_one_plus_sq(x)),
    ("Tanh", "ArcCosh") => divide(arccosh_branch_form(x), x.clone()),
    _ => return None,
  };
  Some(result)
}

/// try exact Pi-fraction lookup, otherwise return unevaluated.
/// Sin or Cos of a nonzero arbitrary-precision number, evaluated at its
/// precision. The error is that of the argument, `δ = |x| 10^-p`, through
/// the derivative, or the second-order `δ²/2` where that is larger (the
/// derivative vanishes: `Cos[N[Pi, 20]]` has precision 39.3); a value
/// below the error is a zero of that accuracy (`Cos[0.5`20 Pi]` is
/// `0``19.8`). Derivative and value are taken at full precision, as a
/// machine `Tan[x]` near a pole is all rounding error.
fn sin_cos_bigfloat(
  name: &str,
  x: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::BigFloat(digits, prec) = x else {
    return None;
  };
  let x_f64 = digits.parse::<f64>().ok()?;
  if !x_f64.is_finite() {
    return None;
  }
  // A zero of accuracy `a` (`0``a`, whose tag is that accuracy): Sin keeps
  // it, Cos is 1 to the second-order error `δ²/2`, `δ = 10^-a`.
  if x_f64 == 0.0 {
    if name == "Sin" {
      return Some(Ok(x.clone()));
    }
    let precision = 2.0 * prec + 2f64.log10();
    return Some(crate::evaluator::evaluate_function_call_ast(
      "SetPrecision",
      &[Expr::Integer(1), Expr::Real(precision)],
    ));
  }
  let p_in = prec.max(1.0);
  let derivative = if name == "Sin" { "Cos" } else { "Sin" };
  let value =
    match n_eval_arbitrary(&unevaluated(name, std::slice::from_ref(x)), p_in) {
      Ok(v) => v,
      Err(e) => return Some(Err(e)),
    };
  let slope = match n_eval_arbitrary(
    &unevaluated(derivative, std::slice::from_ref(x)),
    p_in,
  ) {
    Ok(v) => v,
    Err(e) => return Some(Err(e)),
  };
  let (Expr::BigFloat(out_digits, _), Expr::BigFloat(slope_digits, _)) =
    (&value, &slope)
  else {
    return Some(Ok(value));
  };
  let v = out_digits.parse::<f64>().unwrap_or(0.0).abs();
  let d = slope_digits.parse::<f64>().unwrap_or(0.0).abs();
  let delta = x_f64.abs() * 10f64.powf(-prec);
  // The kernel's Sin at a maximum the argument cannot tell from the exact
  // point keeps the argument's accuracy (`Sin[N[Pi/2, 20]]` has precision
  // 19.8, not 39.9; its Cos at a minimum does not, see conformance_gaps.md).
  let err = if name == "Sin" && d < delta {
    delta
  } else {
    (d * delta).max(delta * delta / 2.0)
  };
  if err.is_nan() || err <= 0.0 {
    return Some(Ok(Expr::BigFloat(out_digits.clone(), *prec)));
  }
  if v <= err {
    return Some(Ok(Expr::BigFloat("0".to_string(), -err.log10())));
  }
  Some(Ok(Expr::BigFloat(out_digits.clone(), (v / err).log10())))
}

pub fn sin_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Sin expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Sin", &args[0]) {
    return r;
  }
  // Sin[Interval[...]] → range over the interval.
  if let Some(r) =
    crate::functions::interval_ast::trig_interval("Sin", &args[0])
  {
    return Ok(r);
  }
  // Sin[±Infinity] → Interval[{-1, 1}]
  if let Some(r) = circular_at_infinity("Sin", &args[0]) {
    return r;
  }
  // Sin[-x] → -Sin[x] (odd function)
  if let Some(neg) = try_extract_negated(&args[0]) {
    let inner = crate::evaluator::evaluate_function_call_ast("Sin", &[neg])?;
    return Ok(negate_expr(inner));
  }
  if let Some(result) = trig_of_point_angle("Sin", &args[0]) {
    return Ok(result);
  }
  // Sin[ArcSin[x]] = x (inverse function identity)
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcSin"
    && ia.len() == 1
  {
    return Ok(ia[0].clone());
  }
  // Sin[ArcCos[x]] = Sqrt[1 - x^2]
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcCos"
    && ia.len() == 1
  {
    return Ok(sqrt_one_minus_sq(&ia[0]));
  }
  // Sin[ArcTan[x]] = x / Sqrt[1 + x^2]
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcTan"
    && ia.len() == 1
  {
    return Ok(divide(ia[0].clone(), sqrt_one_plus_sq(&ia[0])));
  }
  if is_indeterminate_or_complex_infinity(&args[0]) {
    return Ok(id_expr("Indeterminate"));
  }
  // Real args: evaluate numerically
  if let Expr::Real(f) = &args[0] {
    // An inexact argument gives an inexact result: Sin[0.] is 0., not 0.
    // (num_to_expr would collapse a whole-number value to an exact Integer).
    return Ok(Expr::Real(f.sin()));
  }
  if let Some(result) = sin_cos_bigfloat("Sin", &args[0]) {
    return result;
  }
  // Exact complex: sin(a+bi) = sin(a)*cosh(b) + i*cos(a)*sinh(b)
  if let Some(((re_num, re_den), (im_num, im_den))) =
    try_extract_complex_exact(&args[0])
    && im_num != 0
  {
    // General complex with exact Pi-fraction real part:
    // sin(a+bi) = sin(a)*cosh(b) + i*cos(a)*sinh(b)
    let re_expr = make_rational(re_num, re_den);
    if let Some((k, n)) = try_symbolic_pi_fraction(&re_expr)
      && let (Some(sin_a), Some(cos_a)) = (exact_sin(k, n), exact_cos(k, n))
    {
      let im_expr = make_rational(im_num, im_den);
      let cosh_b = crate::evaluator::evaluate_function_call_ast(
        "Cosh",
        std::slice::from_ref(&im_expr),
      )?;
      let sinh_b =
        crate::evaluator::evaluate_function_call_ast("Sinh", &[im_expr])?;
      // sin(a)*cosh(b)
      let real_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[sin_a, cosh_b],
      )?;
      // cos(a)*sinh(b)
      let im_coeff = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[cos_a, sinh_b],
      )?;
      // I * im_coeff
      let im_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[id_expr("I"), im_coeff],
      )?;
      // real_term + im_term
      return crate::evaluator::evaluate_function_call_ast(
        "Plus",
        &[real_term, im_term],
      );
    }
    // Non-Pi-fraction real part: leave unevaluated (matches Wolfram)
    return Ok(unevaluated("Sin", args));
  }
  // General complex with non-float components: try splitting into
  // real_part + im*I where real_part can be any expression (e.g., Pi, Pi/6)
  if !contains_float(&args[0])
    && let Some((real_part, (im_num, im_den))) = try_split_real_imag(&args[0])
    && im_num != 0
  {
    if matches!(&real_part, Expr::Integer(0)) {
      // Pure imaginary (shouldn't reach here normally, but handle it)
      let im_expr = make_rational(im_num, im_den);
      let sinh_val =
        crate::evaluator::evaluate_function_call_ast("Sinh", &[im_expr])?;
      return crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[id_expr("I"), sinh_val],
      );
    }
    // Check if the real part is a Pi-fraction
    if let Some((k, n)) = try_symbolic_pi_fraction(&real_part)
      && let (Some(sin_a), Some(cos_a)) = (exact_sin(k, n), exact_cos(k, n))
    {
      let im_expr = make_rational(im_num, im_den);
      let cosh_b = crate::evaluator::evaluate_function_call_ast(
        "Cosh",
        std::slice::from_ref(&im_expr),
      )?;
      let sinh_b =
        crate::evaluator::evaluate_function_call_ast("Sinh", &[im_expr])?;
      let real_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[sin_a, cosh_b],
      )?;
      let im_coeff = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[cos_a, sinh_b],
      )?;
      let im_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[id_expr("I"), im_coeff],
      )?;
      return crate::evaluator::evaluate_function_call_ast(
        "Plus",
        &[real_term, im_term],
      );
    }
    // Non-Pi-fraction real part: leave unevaluated
    return Ok(unevaluated("Sin", args));
  }
  // Complex float: sin(a+bi) = sin(a)cosh(b) + i*cos(a)sinh(b)
  // Only use float path when the argument actually contains a float value
  if contains_float(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && (im != 0.0 || has_inexact_imag_term(&args[0]))
  {
    let sin_re = re.sin() * im.cosh();
    let cos_re = re.cos() * im.sinh();
    return build_complex_float_result(sin_re, cos_re);
  }
  // Try symbolic Pi-fraction: Sin[k*Pi/n]
  if let Some((k, n)) = try_symbolic_pi_fraction(&args[0])
    && let Some(exact) = exact_sin(k, n)
  {
    return canonicalize_exact_trig_value(&exact);
  }
  // Pi/2 shift: Sin[rest + k*Pi/2] -> +/-Sin/Cos[rest].
  if let Some(r) = try_trig_pi_phase("Sin", &args[0]) {
    return r;
  }
  // Return unevaluated
  Ok(unevaluated("Sin", args))
}

pub fn cos_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Cos expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Cos", &args[0]) {
    return r;
  }
  // Cos[Interval[...]] → range over the interval.
  if let Some(r) =
    crate::functions::interval_ast::trig_interval("Cos", &args[0])
  {
    return Ok(r);
  }
  // Cos[±Infinity] → Interval[{-1, 1}]
  if let Some(r) = circular_at_infinity("Cos", &args[0]) {
    return r;
  }
  // Cos[-x] → Cos[x] (even function)
  if let Some(neg) = try_extract_negated(&args[0]) {
    return crate::evaluator::evaluate_function_call_ast("Cos", &[neg]);
  }
  if let Some(result) = trig_of_point_angle("Cos", &args[0]) {
    return Ok(result);
  }
  // Cos[ArcCos[x]] = x (inverse function identity)
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcCos"
    && ia.len() == 1
  {
    return Ok(ia[0].clone());
  }
  // Cos[ArcSin[x]] = Sqrt[1 - x^2]
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcSin"
    && ia.len() == 1
  {
    return Ok(sqrt_one_minus_sq(&ia[0]));
  }
  // Cos[ArcTan[x]] = 1 / Sqrt[1 + x^2]
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcTan"
    && ia.len() == 1
  {
    return Ok(divide(Expr::Integer(1), sqrt_one_plus_sq(&ia[0])));
  }
  if is_indeterminate_or_complex_infinity(&args[0]) {
    return Ok(id_expr("Indeterminate"));
  }
  if let Expr::Real(f) = &args[0] {
    // An inexact argument gives an inexact result: Cos[0.] is 1., not 1.
    return Ok(Expr::Real(f.cos()));
  }
  if let Some(result) = sin_cos_bigfloat("Cos", &args[0]) {
    return result;
  }
  // Exact complex: cos(a+bi) = cos(a)*cosh(b) - i*sin(a)*sinh(b)
  if let Some(((re_num, re_den), (im_num, im_den))) =
    try_extract_complex_exact(&args[0])
    && im_num != 0
  {
    // General complex with exact Pi-fraction real part:
    // cos(a+bi) = cos(a)*cosh(b) - i*sin(a)*sinh(b)
    let re_expr = make_rational(re_num, re_den);
    if let Some((k, n)) = try_symbolic_pi_fraction(&re_expr)
      && let (Some(sin_a), Some(cos_a)) = (exact_sin(k, n), exact_cos(k, n))
    {
      let im_expr = make_rational(im_num, im_den);
      let cosh_b = crate::evaluator::evaluate_function_call_ast(
        "Cosh",
        std::slice::from_ref(&im_expr),
      )?;
      let sinh_b =
        crate::evaluator::evaluate_function_call_ast("Sinh", &[im_expr])?;
      // cos(a)*cosh(b)
      let real_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[cos_a, cosh_b],
      )?;
      // -sin(a)*sinh(b) (note the minus sign)
      let im_coeff = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[negate_expr(sin_a), sinh_b],
      )?;
      // I * im_coeff
      let im_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[id_expr("I"), im_coeff],
      )?;
      // real_term + im_term
      return crate::evaluator::evaluate_function_call_ast(
        "Plus",
        &[real_term, im_term],
      );
    }
    // Non-Pi-fraction real part: leave unevaluated
    return Ok(unevaluated("Cos", args));
  }
  // General complex with non-float components: try splitting into
  // real_part + im*I
  if !contains_float(&args[0])
    && let Some((real_part, (im_num, im_den))) = try_split_real_imag(&args[0])
    && im_num != 0
  {
    if matches!(&real_part, Expr::Integer(0)) {
      let im_expr = make_rational(im_num, im_den);
      return crate::evaluator::evaluate_function_call_ast("Cosh", &[im_expr]);
    }
    if let Some((k, n)) = try_symbolic_pi_fraction(&real_part)
      && let (Some(sin_a), Some(cos_a)) = (exact_sin(k, n), exact_cos(k, n))
    {
      let im_expr = make_rational(im_num, im_den);
      let cosh_b = crate::evaluator::evaluate_function_call_ast(
        "Cosh",
        std::slice::from_ref(&im_expr),
      )?;
      let sinh_b =
        crate::evaluator::evaluate_function_call_ast("Sinh", &[im_expr])?;
      let real_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[cos_a, cosh_b],
      )?;
      let im_coeff = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[negate_expr(sin_a), sinh_b],
      )?;
      let im_term = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[id_expr("I"), im_coeff],
      )?;
      return crate::evaluator::evaluate_function_call_ast(
        "Plus",
        &[real_term, im_term],
      );
    }
    return Ok(unevaluated("Cos", args));
  }
  // Complex float: cos(a+bi) = cos(a)cosh(b) - i*sin(a)sinh(b)
  if contains_float(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && (im != 0.0 || has_inexact_imag_term(&args[0]))
  {
    let cos_re = re.cos() * im.cosh();
    let sin_re = -(re.sin() * im.sinh());
    return build_complex_float_result(cos_re, sin_re);
  }
  if let Some((k, n)) = try_symbolic_pi_fraction(&args[0])
    && let Some(exact) = exact_cos(k, n)
  {
    return canonicalize_exact_trig_value(&exact);
  }
  if let Some(r) = try_trig_pi_phase("Cos", &args[0]) {
    return r;
  }
  Ok(unevaluated("Cos", args))
}

/// Evaluate `f[x]` at an arbitrary-precision `x`, propagating the precision
/// tag through the *relative condition number*
/// `cond = |x f'(x) / f(x)| = |d log f / d log x|`: a function that
/// amplifies a relative perturbation by `cond` costs `log10(cond)` digits of
/// precision, so `prec_out = prec_in - log10(cond)`. This is the same rule
/// `Sin`/`Cos` apply inline; `cond` comes from the caller as a closure on the
/// f64 value of `x`, since it is a different expression for every function.
///
/// `None` when `x` is not a `BigFloat`, so the caller can fall through to its
/// other cases.
fn bigfloat_unary(
  name: &str,
  x: &Expr,
  cond: impl Fn(f64) -> f64,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::BigFloat(digits, prec) = x else {
    return None;
  };
  // A value the arbitrary-precision evaluator cannot reach (`ArcCosh[0.`39.]`
  // leaves the real branch) falls through to the function's own handling
  // rather than turning into an error, or into re-entering this function
  // through `N`'s argument-by-argument fallback.
  let call = unevaluated(name, std::slice::from_ref(x));
  {
    use astro_float::RoundingMode;
    let bits = nominal_bits(prec.max(1.0).ceil() as usize) + 64;
    let mut cc = crate::functions::math_ast::numerical::astro_consts().ok()?;
    if expr_to_bigfloat(&call, bits, RoundingMode::ToEven, &mut cc)
      .is_ok_and(|v| v.is_nan())
    {
      return None;
    }
  }
  let result = n_eval_arbitrary(&call, prec.max(1.0)).ok()?;
  // A complex (or otherwise non-real) result carries its own per-component
  // markers from `n_eval_arbitrary`; only a plain real one is re-tagged here.
  let Expr::BigFloat(out_digits, _) = &result else {
    return Some(Ok(result));
  };
  let c = cond(digits.parse::<f64>().unwrap_or(0.0)).abs();
  let prec_out = if c > 0.0 && c.is_finite() {
    prec - c.log10()
  } else {
    *prec
  };
  Some(Ok(Expr::BigFloat(out_digits.clone(), prec_out)))
}

/// The relative condition number `|x f'(x) / f(x)|` of each unary function
/// that has no arbitrary-precision path of its own, evaluated in f64.
/// Grouped so the whole family stays in one place rather than each function
/// growing its own copy of the rule — and so a reciprocal pair
/// (`Tanh`/`Coth`, `Sinh`/`Csch`, `Cosh`/`Sech`) visibly shares one
/// expression, which it must: `f` and `1/f` have the same condition number.
fn unary_condition_number(name: &str, x: f64) -> Option<f64> {
  use crate::functions::math_ast::misc_special::lambert_w0;
  use crate::functions::math_ast::number_theory::digamma;
  use crate::functions::math_ast::numeric_utils::{erf_f64, ln_gamma};
  // 2/Sqrt[Pi], the derivative constant of Erf/Erfc.
  const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
  let c = match name {
    // Sinh' = Cosh, so cond = x*Cosh/Sinh = x/Tanh[x]. Csch = 1/Sinh shares it.
    "Sinh" | "Csch" => x / x.tanh(),
    // Cosh' = Sinh, so cond = x*Tanh[x]. Sech = 1/Cosh shares it.
    "Cosh" | "Sech" => x * x.tanh(),
    // Tanh' = Sech^2, so cond = x/(Sinh[x] Cosh[x]) = 2x/Sinh[2x].
    // Coth = 1/Tanh shares it.
    // Below |x| = 1 wolframscript's error bound is 2x/Tanh[2x] instead
    // (Tanh[0.75`50] has precision 49.78, not 50.15).
    "Tanh" | "Coth" if x.abs() < 1.0 => 2.0 * x / (2.0 * x).tanh(),
    "Tanh" | "Coth" => 2.0 * x / (2.0 * x).sinh(),
    "ArcSin" => x / ((1.0 - x * x).sqrt() * x.asin()),
    "ArcCos" => x / ((1.0 - x * x).sqrt() * x.acos()),
    "ArcTan" => x / ((1.0 + x * x) * x.atan()),
    "ArcCot" => x / ((1.0 + x * x) * (1.0 / x).atan()),
    "ArcSinh" => x / ((1.0 + x * x).sqrt() * x.asinh()),
    "ArcCosh" => x / ((x * x - 1.0).sqrt() * x.acosh()),
    // wolframscript loses log10(1 + 2|x|) more digits for a negative
    // argument (ArcTanh[-0.5`20] has precision 19.61, ArcTanh[0.5`20]
    // 19.92), and ArcCoth[x] = ArcTanh[1/x] likewise.
    "ArcTanh" => {
      x / ((1.0 - x * x) * x.atanh())
        * if x < 0.0 { 1.0 + 2.0 * x.abs() } else { 1.0 }
    }
    "ArcCoth" => {
      x / ((1.0 - x * x) * (1.0 / x).atanh())
        * if x < 0.0 { 1.0 + 2.0 / x.abs() } else { 1.0 }
    }
    // ArcSec[x] = ArcCos[1/x], ArcCsc[x] = ArcSin[1/x]: the |x| in the
    // derivative cancels the x of the condition number.
    "ArcSec" => 1.0 / ((x * x - 1.0).sqrt() * (1.0 / x).acos()),
    "ArcCsc" => 1.0 / ((x * x - 1.0).sqrt() * (1.0 / x).asin()),
    "ArcSech" => 1.0 / ((1.0 - x * x).sqrt() * (1.0 / x).acosh()),
    "ArcCsch" => 1.0 / ((1.0 + x * x).sqrt() * (1.0 / x).asinh()),
    // Gamma'/Gamma is the digamma function.
    "Gamma" => x * digamma(x),
    "LogGamma" => x * digamma(x) / ln_gamma(x),
    "Erf" => x * TWO_OVER_SQRT_PI * (-x * x).exp() / erf_f64(x),
    "Erfc" => x * TWO_OVER_SQRT_PI * (-x * x).exp() / erfc_f64(x),
    "Erfi" => {
      x * TWO_OVER_SQRT_PI * (x * x).exp()
        / crate::functions::math_ast::numeric_utils::erfi_f64(x)
    }
    // W'(x) = W/(x (1 + W)).
    "ProductLog" => 1.0 / (1.0 + lambert_w0(x)),
    _ => return None,
  };
  Some(c)
}

/// Arbitrary-precision evaluation for the unary functions whose own `_ast`
/// paths only cover exact and machine-real arguments — the hyperbolics, the
/// inverse circular/hyperbolic family, and `Gamma`/`LogGamma`/`Erf`/`Erfc`.
/// Without this `Tanh[1.`20.]` stays unevaluated, which is what made
/// `SetPrecision[Tanh[1], 3]` print as `Tanh[1.00]`.
pub fn bigfloat_unary_dispatch(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if args.len() != 1 || !matches!(&args[0], Expr::BigFloat(..)) {
    return None;
  }
  // Membership in the table is the gate; `1.0` is just a probe value.
  unary_condition_number(name, 1.0)?;
  if let Some(result) = bigfloat_inverse_at_unit(name, &args[0]) {
    return Some(result);
  }
  bigfloat_unary(name, &args[0], |x| {
    unary_condition_number(name, x).unwrap_or(1.0)
  })
}

/// An inverse function at `±1.`p`, where its derivative is infinite or
/// zero, as wolframscript evaluates it: `ArcSin` and `ArcCsc` give `±Pi/2`
/// as accurate as the argument; `ArcCos`, `ArcSec`, `ArcCosh` and `ArcSech`
/// a value off by `Sqrt[2 e]` for an argument off by `e` (`ArcCos[1.`20]` is
/// `0``9.85`, `ArcCos[-1.`20]` is `Pi` to accuracy 9.85, times `I` for the
/// hyperbolic ones); `ArcTanh` and `ArcCoth` are `Indeterminate`.
fn bigfloat_inverse_at_unit(
  name: &str,
  x: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  use astro_float::{BigFloat, RoundingMode};
  let Expr::BigFloat(digits, prec) = x else {
    return None;
  };
  let abs = digits.strip_prefix('-').unwrap_or(digits);
  let is_unit = abs.strip_prefix('1').is_some_and(|rest| {
    rest
      .strip_prefix('.')
      .map_or(rest.is_empty(), |frac| frac.bytes().all(|b| b == b'0'))
  });
  if !is_unit || *prec <= 0.0 {
    return None;
  }
  let negative = digits.starts_with('-');
  if matches!(name, "ArcTanh" | "ArcCoth") {
    return Some(Ok(Expr::Identifier("Indeterminate".to_string())));
  }
  let rm = RoundingMode::ToEven;
  let mut cc = crate::functions::math_ast::numerical::astro_consts().ok()?;
  let bits = nominal_bits(prec.ceil() as usize + 20) + 128;
  let pi = cc.pi(bits, rm);
  let zero = BigFloat::from_i32(0, bits);
  let root_accuracy = prec / 2.0 - 0.5 * std::f64::consts::LOG10_2;
  let (value, accuracy, imaginary) = match name {
    "ArcSin" | "ArcCsc" => {
      let half_pi = pi.div(&BigFloat::from_i32(2, bits), bits, rm);
      (if negative { half_pi.neg() } else { half_pi }, *prec, false)
    }
    "ArcCos" | "ArcSec" => (
      if negative { pi } else { zero.clone() },
      root_accuracy,
      false,
    ),
    "ArcCosh" | "ArcSech" => (
      if negative { pi } else { zero.clone() },
      root_accuracy,
      negative,
    ),
    _ => return None,
  };
  let (u, v, acc_u, acc_v) = if imaginary {
    (zero, value, f64::INFINITY, accuracy)
  } else {
    (value, zero, accuracy, f64::INFINITY)
  };
  Some(
    crate::functions::math_ast::numerical::complex_bigfloat_with_accuracies(
      &u, &v, acc_u, acc_v, &mut cc,
    ),
  )
}

/// Evaluate a circular function ratio at an arbitrary-precision argument, e.g.
/// Tan[x] = Sin[x]/Cos[x] or Sec[x] = 1/Cos[x]. `num = None` means a constant 1
/// numerator (for Sec/Csc). Both Sin/Cos have BigFloat paths and the division
/// propagates the precision tag, matching wolframscript.
fn bigfloat_trig_ratio(
  x: &Expr,
  num: Option<&str>,
  den: &str,
) -> Result<Expr, InterpreterError> {
  let numerator = match num {
    Some(head) => crate::evaluator::evaluate_function_call_ast(
      head,
      std::slice::from_ref(x),
    )?,
    None => Expr::Integer(1),
  };
  let denominator =
    crate::evaluator::evaluate_function_call_ast(den, std::slice::from_ref(x))?;
  crate::evaluator::evaluate_function_call_ast(
    "Divide",
    &[numerator, denominator],
  )
}

pub fn tan_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Tan expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Tan", &args[0]) {
    return r;
  }
  // Tan[Interval[...]] — range over each span, accounting for poles.
  if let Some(r) =
    crate::functions::interval_ast::tan_cot_interval("Tan", &args[0])
  {
    return Ok(r);
  }
  // Tan[±Infinity] → Interval[{-Infinity, Infinity}]
  if let Some(r) = circular_at_infinity("Tan", &args[0]) {
    return r;
  }
  // Tan[-x] → -Tan[x] (odd function)
  if let Some(neg) = try_extract_negated(&args[0]) {
    let inner = crate::evaluator::evaluate_function_call_ast("Tan", &[neg])?;
    return Ok(negate_expr(inner));
  }
  if let Some(result) = trig_of_point_angle("Tan", &args[0]) {
    return Ok(result);
  }
  // Tan[ArcTan[x]] = x (inverse function identity)
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcTan"
    && ia.len() == 1
  {
    return Ok(ia[0].clone());
  }
  // Tan[ArcSin[x]] = x / Sqrt[1 - x^2]
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcSin"
    && ia.len() == 1
  {
    return Ok(divide(ia[0].clone(), sqrt_one_minus_sq(&ia[0])));
  }
  // Tan[ArcCos[x]] = Sqrt[1 - x^2] / x
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcCos"
    && ia.len() == 1
  {
    return Ok(divide(sqrt_one_minus_sq(&ia[0]), ia[0].clone()));
  }
  if is_indeterminate_or_complex_infinity(&args[0]) {
    return Ok(id_expr("Indeterminate"));
  }
  if let Expr::Real(f) = &args[0] {
    // Tan of a Real always returns a Real, even if the numeric value
    // happens to be a whole number (matching wolframscript).
    return Ok(Expr::Real(f.tan()));
  }
  // Tan of a BigFloat: Tan[x] = Sin[x]/Cos[x]. Both have arbitrary-precision
  // paths, and the division propagates the precision tag (matching WS),
  // instead of leaving `Tan[1.`30.]` unevaluated.
  if matches!(&args[0], Expr::BigFloat(_, _)) {
    return bigfloat_trig_ratio(&args[0], Some("Sin"), "Cos");
  }
  if let Some(r) = complex_float_trig("Tan", &args[0]) {
    return r;
  }
  // An exact complex number with a non-zero real part stays unevaluated
  // (an imaginary one was reduced to Tanh above).
  if let Some((_, (im_num, _))) = try_extract_complex_exact(&args[0])
    && im_num != 0
  {
    return Ok(unevaluated("Tan", args));
  }
  // Complex float: tan(z) = sin(z)/cos(z)
  if contains_float(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im != 0.0
  {
    // sin(a+bi)
    let sin_re = re.sin() * im.cosh();
    let sin_im = re.cos() * im.sinh();
    // cos(a+bi)
    let cos_re = re.cos() * im.cosh();
    let cos_im = -(re.sin() * im.sinh());
    // (sin_re + sin_im*i) / (cos_re + cos_im*i)
    let denom = cos_re * cos_re + cos_im * cos_im;
    let res_re = (sin_re * cos_re + sin_im * cos_im) / denom;
    let res_im = (sin_im * cos_re - sin_re * cos_im) / denom;
    return build_complex_float_result(res_re, res_im);
  }
  if let Some((k, n)) = try_symbolic_pi_fraction(&args[0])
    && let Some(exact) = exact_tan(k, n)
  {
    return canonicalize_exact_trig_value(&exact);
  }
  if let Some(r) = try_trig_pi_phase("Tan", &args[0]) {
    return r;
  }
  Ok(unevaluated("Tan", args))
}

pub fn sec_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Sec expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Sec", &args[0]) {
    return r;
  }
  // Sec[Interval[...]] — range over each span, accounting for poles and extrema.
  if let Some(r) =
    crate::functions::interval_ast::sec_csc_interval("Sec", &args[0])
  {
    return Ok(r);
  }
  // Sec[±Infinity] → Interval[{-Infinity, -1}, {1, Infinity}]
  if let Some(r) = circular_at_infinity("Sec", &args[0]) {
    return r;
  }
  // Wolfram reduces a multiple of Pi/12 modulo 2 Pi rather than folding
  // its sign away first: `Sec[-Pi/12]` takes the form of `Sec[23 Pi/12]`,
  // `-(Sqrt[2]*(1 - Sqrt[3]))`.
  if let Some((k, n)) = try_symbolic_pi_fraction(&args[0])
    && in_twelfths(k.rem_euclid(2 * n), n).is_some()
    && let Some(exact) = exact_sec(k, n)
  {
    return canonicalize_exact_trig_value(&exact);
  }
  // Sec[-x] → Sec[x] (even function)
  if let Some(neg) = try_extract_negated(&args[0]) {
    return crate::evaluator::evaluate_function_call_ast("Sec", &[neg]);
  }
  // Sec of an inverse trig function → algebraic form.
  if let Some(r) = reciprocal_trig_of_inverse("Sec", &args[0]) {
    return Ok(r);
  }
  if is_indeterminate_or_complex_infinity(&args[0]) {
    return Ok(id_expr("Indeterminate"));
  }
  if let Expr::Real(f) = &args[0] {
    let c = f.cos();
    if c == 0.0 {
      return Ok(id_expr("ComplexInfinity"));
    }
    return Ok(Expr::Real(1.0 / c));
  }
  // Sec of a BigFloat: 1/Cos[x] at arbitrary precision.
  if matches!(&args[0], Expr::BigFloat(_, _)) {
    return bigfloat_trig_ratio(&args[0], None, "Cos");
  }
  if let Some(r) = complex_float_trig("Sec", &args[0]) {
    return r;
  }
  if let Some((k, n)) = try_symbolic_pi_fraction(&args[0])
    && let Some(exact) = exact_sec(k, n)
  {
    return canonicalize_exact_trig_value(&exact);
  }
  if let Some(r) = try_trig_pi_phase("Sec", &args[0]) {
    return r;
  }
  Ok(unevaluated("Sec", args))
}

pub fn csc_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Csc expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Csc", &args[0]) {
    return r;
  }
  // Csc[Interval[...]] — range over each span, accounting for poles and extrema.
  if let Some(r) =
    crate::functions::interval_ast::sec_csc_interval("Csc", &args[0])
  {
    return Ok(r);
  }
  // Csc[±Infinity] → Interval[{-Infinity, -1}, {1, Infinity}]
  if let Some(r) = circular_at_infinity("Csc", &args[0]) {
    return r;
  }
  // As for Sec: a multiple of Pi/12 is reduced modulo 2 Pi first.
  if let Some((k, n)) = try_symbolic_pi_fraction(&args[0])
    && in_twelfths(k.rem_euclid(2 * n), n).is_some()
    && let Some(exact) = exact_csc(k, n)
  {
    return canonicalize_exact_trig_value(&exact);
  }
  // Csc[-x] → -Csc[x] (odd function)
  if let Some(neg) = try_extract_negated(&args[0]) {
    let inner = crate::evaluator::evaluate_function_call_ast("Csc", &[neg])?;
    return Ok(negate_expr(inner));
  }
  // Csc of an inverse trig function → algebraic form.
  if let Some(r) = reciprocal_trig_of_inverse("Csc", &args[0]) {
    return Ok(r);
  }
  if is_indeterminate_or_complex_infinity(&args[0]) {
    return Ok(id_expr("Indeterminate"));
  }
  if let Expr::Real(f) = &args[0] {
    let s = f.sin();
    if s == 0.0 {
      return Ok(id_expr("ComplexInfinity"));
    }
    return Ok(Expr::Real(1.0 / s));
  }
  // Csc of a BigFloat: 1/Sin[x] at arbitrary precision.
  if matches!(&args[0], Expr::BigFloat(_, _)) {
    return bigfloat_trig_ratio(&args[0], None, "Sin");
  }
  if let Some(r) = complex_float_trig("Csc", &args[0]) {
    return r;
  }
  if let Some((k, n)) = try_symbolic_pi_fraction(&args[0])
    && let Some(exact) = exact_csc(k, n)
  {
    return canonicalize_exact_trig_value(&exact);
  }
  if let Some(r) = try_trig_pi_phase("Csc", &args[0]) {
    return r;
  }
  Ok(unevaluated("Csc", args))
}

pub fn cot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Cot expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Cot", &args[0]) {
    return r;
  }
  // Cot[Interval[...]] — range over each span, accounting for poles.
  if let Some(r) =
    crate::functions::interval_ast::tan_cot_interval("Cot", &args[0])
  {
    return Ok(r);
  }
  // Cot[±Infinity] → Interval[{-Infinity, Infinity}]
  if let Some(r) = circular_at_infinity("Cot", &args[0]) {
    return r;
  }
  // Cot[-x] → -Cot[x] (odd function)
  if let Some(neg) = try_extract_negated(&args[0]) {
    let inner = crate::evaluator::evaluate_function_call_ast("Cot", &[neg])?;
    return Ok(negate_expr(inner));
  }
  // Cot of an inverse trig function → algebraic form.
  if let Some(r) = reciprocal_trig_of_inverse("Cot", &args[0]) {
    return Ok(r);
  }
  if is_indeterminate_or_complex_infinity(&args[0]) {
    return Ok(id_expr("Indeterminate"));
  }
  if let Expr::Real(f) = &args[0] {
    if f.sin() == 0.0 {
      return Ok(id_expr("ComplexInfinity"));
    }
    // `1/Tan[x]`, not `Cos[x]/Sin[x]`: the two differ in the last bit for
    // some arguments (`Cot[0.8]`, `Cot[0.3]`) and wolframscript takes the
    // reciprocal of the tangent. Csc, Sec, Coth, Csch and Sech already do.
    return Ok(Expr::Real(1.0 / f.tan()));
  }
  // Cot of a BigFloat: Cos[x]/Sin[x] at arbitrary precision.
  if matches!(&args[0], Expr::BigFloat(_, _)) {
    return bigfloat_trig_ratio(&args[0], Some("Cos"), "Sin");
  }
  if let Some(r) = complex_float_trig("Cot", &args[0]) {
    return r;
  }
  if let Some((k, n)) = try_symbolic_pi_fraction(&args[0])
    && let Some(exact) = exact_cot(k, n)
  {
    return canonicalize_exact_trig_value(&exact);
  }
  if let Some(r) = try_trig_pi_phase("Cot", &args[0]) {
    return r;
  }
  Ok(unevaluated("Cot", args))
}

const MACHINE_PRECISION: f64 = 15.954589770191003;

/// `General::munfl` for a machine computation `expr` whose result fell
/// below `$MinMachineNumber`.
pub(crate) fn emit_machine_underflow(expr: &Expr) {
  if crate::machine_underflow_is_silent() {
    return;
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "General::munfl: ",
    expr,
    " is too small to represent as a normalized machine \
     number; precision may be lost.",
  ));
}

pub fn exp_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Exp expects 1 argument".into(),
    ));
  }
  // Exp is monotonic increasing on ℝ: map it over each interval span.
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("Exp", &args[0])
  {
    return Ok(r);
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  match &args[0] {
    Expr::Integer(0) => Ok(Expr::Integer(1)),
    Expr::Integer(1) => Ok(const_expr("E")),
    Expr::Real(f) => {
      // Wolfram only emits General::ovfl + Overflow[] for *truly* huge
      // arguments (around |x| >= 10^15) — its big-exponent reals can
      // represent things like Exp[10^10] just fine. Inside that band
      // we let f64 do its thing (returns Infinity past x ≈ 709), so
      // downstream formulas like 1/(1+Exp[x]) — common in logistic
      // models — still collapse to 0 instead of breaking on Overflow[].
      if *f <= -1.0e15 {
        emit_machine_underflow(&call1("Exp", args[0].clone()));
        return Ok(Expr::Real(0.0));
      }
      if f.abs() >= 1.0e15 {
        crate::emit_message("General::ovfl: Overflow occurred in computation.");
        return Ok(call0("Overflow"));
      }
      let r = f.exp();
      // A result past the machine range is promoted to an arbitrary-
      // precision number (`Exp[1000.]` is `1.97…*^434`) rather than
      // collapsing to `Infinity` (up to MAX_PROMOTED_DECIMAL_EXPONENT, the
      // range of the arbitrary-precision type).
      if r.is_infinite()
        && f.abs() * std::f64::consts::LOG10_E
          <= super::numerical::MAX_PROMOTED_DECIMAL_EXPONENT
        && let Some(result) =
          super::numerical::bigfloat_exp(&format!("{f}"), MACHINE_PRECISION)
      {
        return result;
      }
      // Below the normalized machine range the result keeps the machine
      // value (a subnormal or 0.), with wolframscript's General::munfl.
      if r.abs() < f64::MIN_POSITIVE {
        emit_machine_underflow(&call1("Exp", args[0].clone()));
      }
      Ok(Expr::Real(r))
    }
    // Arbitrary-precision argument: compute e^x at the tracked precision
    // instead of leaving `E^1.`30.` unevaluated.
    Expr::BigFloat(digits, prec) => {
      if let Some(result) = bigfloat_exp(digits, *prec) {
        return result;
      }
      power_two(&const_expr("E"), &args[0])
    }
    _ => power_two(&const_expr("E"), &args[0]),
  }
}

/// Erf of a complex machine number. Where |Re z| < 2 the Maclaurin series
/// is summed: its cancellation only grows like e^(2 Re(z)^2), so at most
/// about 3.5 digits are lost however large Im z is. Farther out the
/// continued fraction for Erfc (Lentz's method) converges quickly, and odd
/// symmetry covers Re z < 0.
pub fn erf_complex(z: (f64, f64)) -> (f64, f64) {
  // On the imaginary axis Erf[I y] is I Erfi[y].
  if z.0 == 0.0 {
    return (0.0, super::numeric_utils::erfi_f64(z.1));
  }
  if z.0 >= 2.0 {
    let c = erfc_complex_cf(z);
    return (1.0 - c.0, -c.1);
  }
  if z.0 <= -2.0 {
    let c = erfc_complex_cf((-z.0, -z.1));
    return (c.0 - 1.0, c.1);
  }
  let mul = |a: (f64, f64), b: (f64, f64)| {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
  };
  let neg_z2 = {
    let z2 = mul(z, z);
    (-z2.0, -z2.1)
  };
  let mut term = z; // (-z^2)^n z / n!
  let mut sum = z;
  let mag2 = z.0 * z.0 + z.1 * z.1;
  for n in 1..10_000 {
    let nf = n as f64;
    term = mul(term, neg_z2);
    term = (term.0 / nf, term.1 / nf);
    let add = (term.0 / (2.0 * nf + 1.0), term.1 / (2.0 * nf + 1.0));
    sum = (sum.0 + add.0, sum.1 + add.1);
    if nf > mag2 && add.0.hypot(add.1) <= 1e-17 * sum.0.hypot(sum.1) {
      break;
    }
  }
  let k = 2.0 / std::f64::consts::PI.sqrt();
  (k * sum.0, k * sum.1)
}

/// Erfc of a complex machine number with Re z >= 2, by the continued
/// fraction Erfc(z) = Exp(-z^2)/Sqrt(Pi) / (z + (1/2)/(z + 1/(z + (3/2)/(z + …)))).
fn erfc_complex_cf(z: (f64, f64)) -> (f64, f64) {
  let mul = |a: (f64, f64), b: (f64, f64)| {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
  };
  let inv = |a: (f64, f64)| {
    let d = a.0 * a.0 + a.1 * a.1;
    (a.0 / d, -a.1 / d)
  };
  let tiny = 1e-300;
  let mut f = z;
  let mut c = z;
  let mut d = (0.0, 0.0);
  for n in 1..5000 {
    let a = n as f64 / 2.0;
    d = (z.0 + a * d.0, z.1 + a * d.1);
    if d.0.hypot(d.1) < tiny {
      d = (tiny, 0.0);
    }
    d = inv(d);
    let ac = mul((a, 0.0), inv(c));
    c = (z.0 + ac.0, z.1 + ac.1);
    if c.0.hypot(c.1) < tiny {
      c = (tiny, 0.0);
    }
    let delta = mul(c, d);
    f = mul(f, delta);
    if (delta.0 - 1.0).hypot(delta.1) < 1e-16 {
      break;
    }
  }
  let z2 = mul(z, z);
  let e = (-z2.0).exp();
  let pref = (e * (-z2.1).cos(), e * (-z2.1).sin());
  let k = 1.0 / std::f64::consts::PI.sqrt();
  let r = mul(pref, inv(f));
  (k * r.0, k * r.1)
}

/// Erfc of a complex machine number.
pub fn erfc_complex(z: (f64, f64)) -> (f64, f64) {
  if z.0 >= 2.0 {
    return erfc_complex_cf(z);
  }
  if z.0 <= -2.0 {
    let c = erfc_complex_cf((-z.0, -z.1));
    return (2.0 - c.0, -c.1);
  }
  let e = erf_complex(z);
  (1.0 - e.0, -e.1)
}

/// The machine complex argument of an error function, when it is one with
/// a nonzero imaginary part (real arguments keep their real-valued paths).
fn inexact_complex_argument(arg: &Expr) -> Option<(f64, f64)> {
  if !contains_inexact_real(arg) {
    return None;
  }
  machine_complex_parts(arg)
}

/// `c` for an argument `I c` whose leading term has a purely imaginary
/// coefficient (`I`, `2 I`, `I x`, `I Sqrt[2]`, `I + x`, but not `x + I y`
/// or the complex number `1 + 2 I`), the way `Erf` and `Erfi` trade places:
/// the argument over `I`, distributed over a sum (`1 - I x` for `I + x`).
/// Inexact arguments are left to the numeric paths.
fn imaginary_cofactor(arg: &Expr) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::list_helpers_ast::sorting::mentions_imaginary_unit;
  if !mentions_imaginary_unit(arg) || contains_inexact_real(arg) {
    return Ok(None);
  }
  let over_i = |e: &Expr| {
    crate::evaluator::evaluate_expr_to_expr(&times(vec![
      neg1(Expr::Identifier("I".to_string())),
      e.clone(),
    ]))
  };
  let terms: Vec<Expr> = match arg {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    _ => vec![arg.clone()],
  };
  let Some(leading) = terms.first() else {
    return Ok(None);
  };
  // A complex number is no multiple of `I` unless it is purely imaginary.
  if terms.len() > 1
    && terms
      .iter()
      .all(crate::functions::predicate_ast::is_numeric_expr)
  {
    return Ok(None);
  }
  if !mentions_imaginary_unit(leading)
    || mentions_imaginary_unit(&over_i(leading)?)
  {
    return Ok(None);
  }
  let parts = terms.iter().map(over_i).collect::<Result<Vec<_>, _>>()?;
  if parts.len() == 1 {
    return Ok(parts.into_iter().next());
  }
  let term_count = |e: &Expr| {
    let mut terms = Vec::new();
    collect_plus_terms(e, &mut terms);
    terms.len()
  };
  let separate: usize = parts.iter().map(term_count).sum();
  let sum = crate::evaluator::evaluate_function_call_ast("Plus", &parts)?;
  // (An argument whose terms would merge is left alone.)
  Ok((term_count(&sum) == separate).then_some(sum))
}

pub fn erf_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Erf expects 1 or 2 arguments".into(),
    ));
  }

  // Two-argument generalized form Erf[z0, z1] = Erf[z1] - Erf[z0]. Wolfram
  // keeps this symbolic as `Erf[z0, z1]`; it does NOT auto-expand to a
  // difference of one-argument Erfs. Only a few special cases reduce.
  if args.len() == 2 {
    // Erf[0, z] = Erf[z]
    if matches!(&args[0], Expr::Integer(0)) {
      return erf_ast(&args[1..]);
    }
    // Erf[z, 0] = -Erf[z]
    if matches!(&args[1], Expr::Integer(0)) {
      let erf_z0 = erf_ast(&args[..1])?;
      return crate::evaluator::evaluate_expr_to_expr(&neg1(erf_z0));
    }
    // Erf[z, z] = 0
    if expr_to_string(&args[0]) == expr_to_string(&args[1]) {
      return Ok(Expr::Integer(0));
    }
    // Numeric: as soon as either argument is inexact, wolframscript
    // numericizes the whole form (Erf[1, 2.] = Erf[2.] - Erf[1.]), so evaluate
    // both to f64. Use the exact identity Erf[b] - Erf[a] = Erfc[a] - Erfc[b];
    // when both arguments are large and same-signed, Erf is near +/-1 there, so
    // the direct difference loses precision to cancellation — the complementary
    // form avoids it.
    let any_inexact =
      contains_inexact_real(&args[0]) || contains_inexact_real(&args[1]);
    if any_inexact
      && let (Some(a), Some(b)) =
        (try_eval_to_f64(&args[0]), try_eval_to_f64(&args[1]))
    {
      let result = if a >= 0.0 && b >= 0.0 {
        erfc_f64(a) - erfc_f64(b)
      } else if a <= 0.0 && b <= 0.0 {
        // Erf[b] - Erf[a] = Erf[-a] - Erf[-b] = Erfc[-b] - Erfc[-a].
        erfc_f64(-b) - erfc_f64(-a)
      } else {
        erf_f64(b) - erf_f64(a)
      };
      return Ok(Expr::Real(result));
    }
    // Otherwise keep the symbolic two-argument form.
    return Ok(unevaluated("Erf", args));
  }
  if let Some(z) = inexact_complex_argument(&args[0]) {
    let (re, im) = erf_complex(z);
    return Ok(build_complex_float_expr(re, im));
  }
  // Erf is odd: Erf[-x] = -Erf[x]. Fold every negated argument form (including
  // negative rational coefficients, e.g. Erf[-x/2]) via the shared helper;
  // recursion evaluates special values such as Erf[-Infinity] = -1.
  if let Some(pos) = strip_negation(&args[0]) {
    let inner = erf_ast(&[pos])?;
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), inner],
    );
  }
  // Erf[I c] = I Erfi[c].
  if let Some(c) = imaginary_cofactor(&args[0])? {
    return crate::evaluator::evaluate_expr_to_expr(&times(vec![
      Expr::Identifier("I".to_string()),
      call1("Erfi", c),
    ]));
  }
  // Helper: negate the Erf of the positive part
  let negate_erf = |inner: Expr| -> Expr { neg1(call1("Erf", inner)) };
  match &args[0] {
    // Erf[0] = 0
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    // Erf[Infinity] = 1, Erf[-Infinity] = -1
    Expr::Identifier(s) if s == "Infinity" => Ok(Expr::Integer(1)),
    Expr::FunctionCall { name, args: dargs }
      if name == "DirectedInfinity" && dargs.len() == 1 =>
    {
      match &dargs[0] {
        Expr::Integer(1) => Ok(Expr::Integer(1)),
        Expr::Integer(-1) => Ok(Expr::Integer(-1)),
        _ => Ok(unevaluated("Erf", args)),
      }
    }
    // Erf[-Infinity] = -1 (UnaryOp form)
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "Infinity") => {
      Ok(Expr::Integer(-1))
    }
    // Erf[-x] = -Erf[x] (UnaryOp form)
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Ok(negate_erf(*operand.clone())),
    // Erf[Times[-1, x]] = -Erf[x] (evaluated form of -x)
    Expr::FunctionCall { name, args: fargs }
      if name == "Times" && fargs.len() == 2 =>
    {
      if matches!(&fargs[0], Expr::Integer(-1)) {
        return Ok(negate_erf(fargs[1].clone()));
      }
      if matches!(&fargs[1], Expr::Integer(-1)) {
        return Ok(negate_erf(fargs[0].clone()));
      }
      // Negative integer coefficient: Times[-n, x] -> -Erf[Times[n, x]]
      if let Expr::Integer(n) = &fargs[0]
        && *n < 0
      {
        let pos_arg = times(vec![Expr::Integer(-*n), fargs[1].clone()]);
        return Ok(negate_erf(pos_arg));
      }
      Ok(unevaluated("Erf", args))
    }
    // BinaryOp::Times form: -1 * x
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if matches!(left.as_ref(), Expr::Integer(-1)) {
        return Ok(negate_erf(*right.clone()));
      }
      if matches!(right.as_ref(), Expr::Integer(-1)) {
        return Ok(negate_erf(*left.clone()));
      }
      if let Expr::Integer(n) = left.as_ref()
        && *n < 0
      {
        let pos_arg = times2(Expr::Integer(-*n), *right.clone());
        return Ok(negate_erf(pos_arg));
      }
      Ok(unevaluated("Erf", args))
    }
    // Erf[-n] for negative integer
    Expr::Integer(n) if *n < 0 => Ok(negate_erf(Expr::Integer(-*n))),
    // Numeric evaluation for Real arguments
    Expr::Real(f) => Ok(Expr::Real(erf_f64(*f))),
    // Otherwise symbolic
    _ => Ok(unevaluated("Erf", args)),
  }
}

pub fn erfc_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Erfc expects 1 argument".into(),
    ));
  }
  if let Some(z) = inexact_complex_argument(&args[0]) {
    let (re, im) = erfc_complex(z);
    return Ok(build_complex_float_expr(re, im));
  }
  match &args[0] {
    // Erfc[0] = 1
    Expr::Integer(0) => Ok(Expr::Integer(1)),
    // Erfc[Infinity] = 0, Erfc[-Infinity] = 2
    Expr::Identifier(s) if s == "Infinity" => Ok(Expr::Integer(0)),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "Infinity") => {
      Ok(Expr::Integer(2))
    }
    Expr::FunctionCall { name, args: dargs }
      if name == "DirectedInfinity" && dargs.len() == 1 =>
    {
      match &dargs[0] {
        Expr::Integer(1) => Ok(Expr::Integer(0)),
        Expr::Integer(-1) => Ok(Expr::Integer(2)),
        _ => Ok(unevaluated("Erfc", args)),
      }
    }
    // Numeric evaluation for Real arguments
    // (Wolfram keeps Erfc[-x] and Erfc[-n] unevaluated — no symbolic
    // 2 - Erfc[x] rewrite.)
    // `1 - Erf[x]` cancels to 0 for x > ~6, so use the tail expansion.
    Expr::Real(f) => Ok(Expr::Real(if *f >= 0.0 {
      erfc_f64(*f)
    } else {
      2.0 - erfc_f64(-*f)
    })),
    // Otherwise symbolic
    _ => Ok(unevaluated("Erfc", args)),
  }
}

pub fn erfi_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Erfi expects 1 argument".into(),
    ));
  }
  // Erfi(z) = -I Erf(I z).
  if let Some((x, y)) = inexact_complex_argument(&args[0]) {
    let (re, im) = erf_complex((-y, x));
    return Ok(build_complex_float_expr(im, -re));
  }
  // Erfi is odd: Erfi[-x] = -Erfi[x]. Fold every negated argument form
  // (including negative rational coefficients, e.g. Erfi[-x/2]) via the shared
  // helper; recursion evaluates special values such as Erfi[-Infinity].
  if let Some(pos) = strip_negation(&args[0]) {
    let inner = erfi_ast(&[pos])?;
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), inner],
    );
  }
  // Erfi[I c] = I Erf[c].
  if let Some(c) = imaginary_cofactor(&args[0])? {
    return crate::evaluator::evaluate_expr_to_expr(&times(vec![
      Expr::Identifier("I".to_string()),
      call1("Erf", c),
    ]));
  }
  // Helper: compute -Erfi[inner] by evaluating Erfi[inner] first, then negating
  let negate_erfi = |inner: Expr| -> Result<Expr, InterpreterError> {
    let inner_result = erfi_ast(&[inner])?;
    Ok(neg1(inner_result))
  };
  match &args[0] {
    // Erfi[0] = 0
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    // Erfi[Infinity] = Infinity
    Expr::Identifier(s) if s == "Infinity" => Ok(id_expr("Infinity")),
    // Erfi[-x] = -Erfi[x] (UnaryOp form)
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => negate_erfi(*operand.clone()),
    // Erfi[Times[-1, x]] = -Erfi[x] (evaluated form of -x)
    Expr::FunctionCall { name, args: fargs }
      if name == "Times" && fargs.len() == 2 =>
    {
      if matches!(&fargs[0], Expr::Integer(-1)) {
        return negate_erfi(fargs[1].clone());
      }
      if matches!(&fargs[1], Expr::Integer(-1)) {
        return negate_erfi(fargs[0].clone());
      }
      // Negative integer coefficient: Times[-n, x] -> -Erfi[Times[n, x]]
      if let Expr::Integer(n) = &fargs[0]
        && *n < 0
      {
        let pos_arg = times(vec![Expr::Integer(-*n), fargs[1].clone()]);
        return negate_erfi(pos_arg);
      }
      Ok(unevaluated("Erfi", args))
    }
    // BinaryOp::Times form: -1 * x
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if matches!(left.as_ref(), Expr::Integer(-1)) {
        return negate_erfi(*right.clone());
      }
      if matches!(right.as_ref(), Expr::Integer(-1)) {
        return negate_erfi(*left.clone());
      }
      if let Expr::Integer(n) = left.as_ref()
        && *n < 0
      {
        let pos_arg = times2(Expr::Integer(-*n), *right.clone());
        return negate_erfi(pos_arg);
      }
      Ok(unevaluated("Erfi", args))
    }
    // Erfi[-n] for negative integer
    Expr::Integer(n) if *n < 0 => negate_erfi(Expr::Integer(-*n)),
    // Numeric evaluation for Real arguments
    Expr::Real(f) => Ok(Expr::Real(erfi_f64(*f))),
    // Otherwise symbolic
    _ => Ok(unevaluated("Erfi", args)),
  }
}

/// DawsonF[x] = exp(-x^2) * integral_0^x exp(t^2) dt
/// = (sqrt(pi)/2) exp(-x^2) erfi(x). Odd function; DawsonF[0] = 0,
/// DawsonF[Infinity] = 0.
pub fn dawson_f_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "DawsonF expects 1 argument".into(),
    ));
  }
  // Helper: compute -DawsonF[inner] by evaluating then negating.
  let negate = |inner: Expr| -> Result<Expr, InterpreterError> {
    let inner_result = dawson_f_ast(&[inner])?;
    Ok(neg1(inner_result))
  };
  match &args[0] {
    // DawsonF[0] = 0
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    // DawsonF[Infinity] = 0
    Expr::Identifier(s) if s == "Infinity" => Ok(Expr::Integer(0)),
    // DawsonF[-x] = -DawsonF[x] (UnaryOp form)
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => negate(*operand.clone()),
    // DawsonF[Times[-1, x]] = -DawsonF[x]
    Expr::FunctionCall { name, args: fargs }
      if name == "Times" && fargs.len() == 2 =>
    {
      if matches!(&fargs[0], Expr::Integer(-1)) {
        return negate(fargs[1].clone());
      }
      if matches!(&fargs[1], Expr::Integer(-1)) {
        return negate(fargs[0].clone());
      }
      if let Expr::Integer(n) = &fargs[0]
        && *n < 0
      {
        let pos_arg = times(vec![Expr::Integer(-*n), fargs[1].clone()]);
        return negate(pos_arg);
      }
      Ok(unevaluated("DawsonF", args))
    }
    // BinaryOp::Times form: -1 * x
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if matches!(left.as_ref(), Expr::Integer(-1)) {
        return negate(*right.clone());
      }
      if matches!(right.as_ref(), Expr::Integer(-1)) {
        return negate(*left.clone());
      }
      if let Expr::Integer(n) = left.as_ref()
        && *n < 0
      {
        let pos_arg = times2(Expr::Integer(-*n), *right.clone());
        return negate(pos_arg);
      }
      Ok(unevaluated("DawsonF", args))
    }
    // DawsonF[-n] for negative integer
    Expr::Integer(n) if *n < 0 => negate(Expr::Integer(-*n)),
    // Numeric evaluation for Real arguments
    Expr::Real(f) => Ok(Expr::Real(dawson_f64(*f))),
    // Otherwise symbolic
    _ => Ok(unevaluated("DawsonF", args)),
  }
}

/// Whether `args` is a single exact real number.
fn is_exact_real_number(args: &[Expr]) -> bool {
  matches!(args, [x] if !crate::syntax::contains_inexact(x)
    && crate::functions::predicate_ast::is_numeric_q(x)
    && try_eval_to_f64(x).is_some())
}

pub fn inverse_erf_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "InverseErf expects 1 argument".into(),
    ));
  }
  match &args[0] {
    // The inverse undoes Erf at real numbers.
    Expr::FunctionCall { name, args: at }
      if name == "Erf" && is_exact_real_number(at) =>
    {
      Ok(at[0].clone())
    }
    // InverseErf[0] = 0
    Expr::Integer(0) => Ok(Expr::Integer(0)),
    // InverseErf[1] = Infinity
    Expr::Integer(1) => Ok(id_expr("Infinity")),
    // InverseErf[-1] = -Infinity
    Expr::Integer(-1) => Ok(neg1(id_expr("Infinity"))),
    // Odd on its domain: a negative rational in (-1, 0) pulls the sign out
    // (InverseErf[-1/6] is -InverseErf[1/6]); outside the domain, and for
    // symbolic arguments, it stays (wolframscript-verified).
    Expr::FunctionCall { name, args: r }
      if name == "Rational"
        && matches!((&r[0], &r[1]), (Expr::Integer(p), Expr::Integer(q))
          if *p < 0 && -*p < *q) =>
    {
      let (Expr::Integer(p), Expr::Integer(q)) = (&r[0], &r[1]) else {
        unreachable!()
      };
      Ok(neg1(unevaluated("InverseErf", &[make_rational(-p, *q)])))
    }
    // Numeric evaluation for Real arguments
    Expr::Real(f) => {
      // wolframscript's machine InverseErf saturates to ±Infinity once
      // 1 - |x| is below 2^-46 (64 ulps of 1): InverseErf[1 - 2.^-46] is
      // 5.4408 but InverseErf[1 - 1.3*^-14] is Infinity.
      if *f > -1.0 && *f < 1.0 && 1.0 - f.abs() < 2f64.powi(-46) {
        Ok(if *f > 0.0 {
          id_expr("Infinity")
        } else {
          neg1(id_expr("Infinity"))
        })
      } else if *f > -1.0 && *f < 1.0 {
        Ok(Expr::Real(inverse_erf_f64(*f)))
      } else if *f == 1.0 {
        Ok(id_expr("Infinity"))
      } else if *f == -1.0 {
        Ok(neg1(id_expr("Infinity")))
      } else {
        Ok(unevaluated("InverseErf", args))
      }
    }
    // Arbitrary precision: Newton's method on Erf.
    Expr::BigFloat(_, prec) => Ok(
      inverse_erf_bigfloat("Erf", &args[0], *prec, |f| {
        (f > -1.0 && f < 1.0).then(|| inverse_erf_f64(f))
      })?
      .unwrap_or_else(|| unevaluated("InverseErf", args)),
    ),
    // Otherwise symbolic — return unevaluated
    _ => Ok(unevaluated("InverseErf", args)),
  }
}

/// InverseErf / InverseErfc of an arbitrary-precision number `s`: Newton's
/// iteration x -> x -+ (F[x] - s) Sqrt[Pi]/2 E^(x^2) on F = Erf or Erfc,
/// started from the machine value `start(s)` and carried out with guard
/// digits, then rounded to the precision of `s`.
fn inverse_erf_bigfloat(
  f: &str,
  s: &Expr,
  prec: f64,
  start: impl Fn(f64) -> Option<f64>,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::helpers::{call, call1};
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let Some(x0) = try_eval_to_f64(s).and_then(start) else {
    return Ok(None);
  };
  if !x0.is_finite() {
    return Ok(None);
  }
  let work = Expr::Real((prec + 10.0).ceil());
  let mut x = ev(&call("SetPrecision", vec![Expr::Real(x0), work.clone()]))?;
  let target = ev(&call("SetPrecision", vec![s.clone(), work]))?;
  // Erfc decreases where Erf increases.
  let sign = if f == "Erf" { -1 } else { 1 };
  // Quadratic convergence from ~15 correct digits.
  let steps = ((prec / 15.0).log2().ceil().max(0.0) as usize) + 2;
  for _ in 0..steps {
    let residual = call("Subtract", vec![call1(f, x.clone()), target.clone()]);
    let step = call(
      "Times",
      vec![
        Expr::Integer(sign),
        residual,
        call(
          "Divide",
          vec![call1("Sqrt", Expr::Constant("Pi".into())), Expr::Integer(2)],
        ),
        call1("Exp", call("Power", vec![x.clone(), Expr::Integer(2)])),
      ],
    );
    x = ev(&call("Plus", vec![x, step]))?;
  }
  Ok(Some(ev(&call("N", vec![x, Expr::Real(prec)]))?))
}

/// InverseErfc[x] — inverse complementary error function
/// InverseErfc[x] = InverseErf[1 - x]
pub fn inverse_erfc_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "InverseErfc expects 1 argument".into(),
    ));
  }
  match &args[0] {
    // The inverse undoes Erfc at real numbers.
    Expr::FunctionCall { name, args: at }
      if name == "Erfc" && is_exact_real_number(at) =>
    {
      Ok(at[0].clone())
    }
    // InverseErfc[0] = Infinity
    Expr::Integer(0) => Ok(id_expr("Infinity")),
    // InverseErfc[1] = 0
    Expr::Integer(1) => Ok(Expr::Integer(0)),
    // InverseErfc[2] = -Infinity
    Expr::Integer(2) => Ok(neg1(id_expr("Infinity"))),
    // Reflection for an exact rational z with 1 < z < 2:
    // InverseErfc[z] = -InverseErfc[2 - z]  (keeps the argument in (0, 1)).
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational"
        && rargs.len() == 2
        && matches!((&rargs[0], &rargs[1]),
          (Expr::Integer(p), Expr::Integer(q))
            if *q > 0 && *p > *q && *p < 2 * *q) =>
    {
      let (Expr::Integer(p), Expr::Integer(q)) = (&rargs[0], &rargs[1]) else {
        unreachable!()
      };
      let inner = inverse_erfc_ast(&[make_rational(2 * q - p, *q)])?;
      Ok(neg1(inner))
    }
    // Numeric evaluation for Real arguments
    Expr::BigFloat(_, prec) => Ok(
      inverse_erf_bigfloat("Erfc", &args[0], *prec, |f| {
        (f > 0.0 && f < 2.0).then(|| inverse_erfc_f64(f))
      })?
      .unwrap_or_else(|| unevaluated("InverseErfc", args)),
    ),
    Expr::Real(f) => {
      if *f > 0.0 && *f < 2.0 {
        Ok(Expr::Real(inverse_erfc_f64(*f)))
      } else if *f == 0.0 {
        Ok(id_expr("Infinity"))
      } else if *f == 2.0 {
        Ok(neg1(id_expr("Infinity")))
      } else {
        Ok(unevaluated("InverseErfc", args))
      }
    }
    _ => Ok(unevaluated("InverseErfc", args)),
  }
}

/// Largest `e >= 0` with `g^e == n`, or `None` when `n` is not an exact power
/// of `g`. Requires `g >= 2` and `n >= 1`.
fn exact_integer_log(n: i128, g: i128) -> Option<i128> {
  if n < 1 || g < 2 {
    return None;
  }
  let mut val = n;
  let mut e = 0i128;
  while val % g == 0 {
    val /= g;
    e += 1;
  }
  if val == 1 { Some(e) } else { None }
}

/// Primitive root `(g, s)` of `base`: the unique `g >= 2` that is not itself a
/// perfect power, with `base == g^s` and `s` maximal. E.g. 64 -> (2, 6),
/// 4 -> (2, 2), 10 -> (10, 1).
fn primitive_root(base: i128) -> (i128, i128) {
  // base <= g^s with g >= 2 implies s <= log2(base); try the largest s first.
  let max_s = ((base as f64).log2().floor() as i128).max(1);
  let mut s = max_s;
  while s >= 1 {
    let g = (base as f64).powf(1.0 / s as f64).round() as i128;
    if g >= 2 && g.checked_pow(s as u32) == Some(base) {
      return (g, s);
    }
    s -= 1;
  }
  (base, 1)
}

/// `Log[base, p/q]` as an exact rational when both `p` and `q` are integer
/// powers of `base`'s primitive root; otherwise `None`. Covers `Log[2, 8] = 3`,
/// `Log[2, 1/8] = -3`, and `Log[4, 1/2] = -1/2`.
fn log_base_exact(base: i128, p: i128, q: i128) -> Option<Expr> {
  let (g, s) = primitive_root(base);
  let a = exact_integer_log(p, g)?;
  let c = exact_integer_log(q, g)?;
  // base^k = g^(a - c) and base = g^s, so k = (a - c) / s.
  Some(make_rational(a - c, s))
}

/// `Log[pb/qb, p/q]` for a fractional base when it is a rational number.
fn rational_log(pb: i128, qb: i128, p: i128, q: i128) -> Option<Expr> {
  use num_bigint::BigInt;
  if pb <= 0 || qb <= 0 || p <= 0 || q <= 0 || p == q {
    return None;
  }
  let ln = |n: i128, d: i128| (n as f64).ln() - (d as f64).ln();
  let ratio = ln(p, q) / ln(pb, qb);
  // A fraction of machine integers is no higher power than the 126th.
  let (num, den) = (1..=126u32).find_map(|den| {
    let num = (ratio * f64::from(den)).round();
    ((ratio * f64::from(den) - num).abs() < 1e-9 && num.abs() <= 126.0)
      .then_some((num as i128, den))
  })?;
  let (up, down) = if num < 0 { (qb, pb) } else { (pb, qb) };
  let e = num.unsigned_abs() as u32;
  let equal = BigInt::from(up).pow(e) * BigInt::from(q).pow(den)
    == BigInt::from(p).pow(den) * BigInt::from(down).pow(e);
  equal.then(|| make_rational(num, i128::from(den)))
}

/// `0``5` or `0``5 + 0``5 I`.
fn only_inexact_zeros(e: &Expr) -> bool {
  let zero = |e: &Expr| {
    matches!(e, Expr::BigFloat(digits, _)
      if crate::functions::math_ast::bigfloat_digits_are_zero(digits))
  };
  zero(e)
    || crate::functions::predicate_ast::is_numeric_q(e)
      && crate::syntax::contains_inexact(e)
      && crate::functions::polynomial_ast::collect_additive_terms(e)
        .iter()
        .all(|term| {
          crate::functions::polynomial_ast::collect_multiplicative_factors(term)
            .iter()
            .any(zero)
        })
}

pub fn log_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if !args.is_empty()
    && matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate")
  {
    return Ok(id_expr("Indeterminate"));
  }
  // Nothing is known about the size of an inexact zero.
  if args.iter().any(only_inexact_zeros) {
    return Ok(id_expr("Indeterminate"));
  }
  // Nothing inexact has a base 0.
  if let [Expr::Integer(0), value] = args
    && crate::syntax::contains_inexact(value)
    && crate::functions::predicate_ast::is_numeric_q(value)
  {
    return Ok(id_expr("Indeterminate"));
  }
  if matches!(args, [Expr::Integer(0), Expr::Integer(0)]) {
    return Ok(id_expr("Indeterminate"));
  }
  if matches!(args, [Expr::Integer(1), Expr::Integer(1)]) {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Divide::indet: Indeterminate expression {} encountered.",
      &[&Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left: Box::new(Expr::Integer(0)),
        right: Box::new(Expr::Integer(0)),
      }],
    ));
    return Ok(id_expr("Indeterminate"));
  }
  // A quotient of intervals does not complain about its ends.
  if let [base, value] = args
    && [base, value].iter().any(
      |e| matches!(e, Expr::FunctionCall { name, .. } if name == "Interval"),
    )
  {
    let quotient =
      div2(call1("Log", value.clone()), call1("Log", base.clone()));
    return crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&quotient)
    });
  }
  // Log is monotonic increasing on (0, ∞): map it over each interval span.
  if args.len() == 1
    && let Some(r) =
      crate::functions::interval_ast::map_monotonic_interval("Log", &args[0])
  {
    return Ok(r);
  }
  // Log[Overflow[]] = Overflow[] (matches wolframscript)
  if !args.is_empty()
    && matches!(&args[0], Expr::FunctionCall { name, args } if name == "Overflow" && args.is_empty())
  {
    return Ok(call0("Overflow"));
  }
  match args.len() {
    1 => {
      // Log[0] = -Infinity
      if matches!(&args[0], Expr::Integer(0)) {
        return Ok(neg1(id_expr("Infinity")));
      }
      // Log[1] = 0
      if matches!(&args[0], Expr::Integer(1)) {
        return Ok(Expr::Integer(0));
      }
      // Log[E] = 1
      if matches!(&args[0], Expr::Constant(c) if c == "E") {
        return Ok(Expr::Integer(1));
      }
      // Log[E^x] = x only when x is a known numeric constant (not symbolic)
      // Wolfram does not simplify Log[E^x] or Log[E^n] for symbolic arguments
      {
        let is_numeric_exponent = |e: &Expr| -> bool {
          matches!(
            e,
            Expr::Integer(_)
              | Expr::Real(_)
              | Expr::BigInteger(_)
              | Expr::Constant(_)
          ) || matches!(
            e,
            Expr::FunctionCall { name, .. }
            if name == "Rational"
          )
        };
        if let Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } = &args[0]
          && matches!(left.as_ref(), Expr::Constant(c) if c == "E")
          && is_numeric_exponent(right)
        {
          return Ok(*right.clone());
        }
        if let Expr::FunctionCall {
          name,
          args: pow_args,
        } = &args[0]
          && name == "Power"
          && pow_args.len() == 2
          && matches!(&pow_args[0], Expr::Constant(c) if c == "E")
          && is_numeric_exponent(&pow_args[1])
        {
          return Ok(pow_args[1].clone());
        }
      }
      // Log[E^z] for a numeric complex exponent z: the result is z with its
      // imaginary part reduced into (-Pi, Pi]. Both Re[z] and Im[z] must be
      // concrete reals — a symbolic real part means E^Re need not be a positive
      // real, so the principal-branch identity can't be applied (wolframscript
      // leaves Log[E^(a + 3 I)] unevaluated, but reduces Log[E^(2 + 4 I)] to
      // (2 + 4 I) - 2 I Pi and Log[E^(3 I)] to 3 I).
      {
        let e_exp: Option<&Expr> = match &args[0] {
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } if matches!(left.as_ref(), Expr::Constant(c) if c == "E") => {
            Some(right.as_ref())
          }
          Expr::FunctionCall { name, args: pa }
            if name == "Power"
              && pa.len() == 2
              && matches!(&pa[0], Expr::Constant(c) if c == "E") =>
          {
            Some(&pa[1])
          }
          _ => None,
        };
        if let Some(z) = e_exp {
          let imz = crate::evaluator::evaluate_function_call_ast(
            "Im",
            std::slice::from_ref(z),
          )?;
          let rez = crate::evaluator::evaluate_function_call_ast(
            "Re",
            std::slice::from_ref(z),
          )?;
          if let (Some(im_f), Some(_re_f)) =
            (try_eval_to_f64(&imz), try_eval_to_f64(&rez))
          {
            use std::f64::consts::PI;
            let two_pi = 2.0 * PI;
            // k brings im into (-Pi, Pi]: im - 2*k*Pi ∈ (-Pi, Pi].
            let k = ((im_f - PI) / two_pi - 1e-9).ceil() as i128;
            if k == 0 {
              return Ok(z.clone());
            }
            let correction = times(vec![
              Expr::Integer(-2 * k),
              const_expr("Pi"),
              id_expr("I"),
            ]);
            let result = plus(vec![z.clone(), correction]);
            return crate::evaluator::evaluate_expr_to_expr(&result);
          }
        }
      }
      // Log[base^exp] = exp*Log[base] when base is a positive real (integer >= 2
      // or a positive real constant) and exp is a non-integer rational.
      // Matches wolframscript: Log[Sqrt[2]] -> Log[2]/2, Log[3^(2/5)] ->
      // (2 Log[3])/5, Log[5^(-1/2)] -> -1/2 Log[5], Log[Pi^(1/2)] -> Log[Pi]/2.
      // Integer bases with |exp| > 1 are pre-reduced to a product (e.g.
      // 2^(3/2) -> 2 Sqrt[2]), so they never reach Log as a pure Power.
      {
        let power_parts: Option<(&Expr, &Expr)> = match &args[0] {
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } => Some((left.as_ref(), right.as_ref())),
          Expr::FunctionCall { name, args: pa }
            if name == "Power" && pa.len() == 2 =>
          {
            Some((&pa[0], &pa[1]))
          }
          _ => None,
        };
        if let Some((base, exp)) = power_parts {
          let base_is_positive_real = match base {
            Expr::Integer(n) => *n >= 2,
            Expr::Constant(c) | Expr::Identifier(c) => matches!(
              c.as_str(),
              "Pi" | "E" | "EulerGamma" | "GoldenRatio" | "Catalan" | "Degree"
            ),
            _ => false,
          };
          let exp_is_noninteger_rational = matches!(
            exp,
            Expr::FunctionCall { name, args: ra }
              if name == "Rational" && ra.len() == 2
          );
          // An exact complex exponent comes out as long as that stays on the
          // principal branch.
          let on_principal_branch = || {
            let base = try_eval_to_f64(base).filter(|b| *b > 0.0);
            let turn = numeric_complex_value(exp).map(|(_, im)| im);
            !crate::syntax::contains_inexact(&args[0])
              && base.zip(turn).is_some_and(|(b, im)| {
                im != 0.0 && (im * b.ln()).abs() < std::f64::consts::PI
              })
          };
          // So does a real one of any positive number: `Log[Pi^2]` is
          // `2 Log[Pi]`. A power of a negative number stays as it is.
          let exact_real = |e: &Expr| {
            crate::functions::predicate_ast::is_numeric_q(e)
              && !crate::syntax::contains_inexact(e)
          };
          let real_power = (exact_real(base) && exact_real(exp))
            .then(|| try_eval_to_f64(base).zip(try_eval_to_f64(exp)))
            .flatten();
          if real_power.is_some_and(|(b, _)| b < 0.0)
            && matches!(exp, Expr::Integer(_) | Expr::BigInteger(_))
          {
            return Ok(unevaluated("Log", args));
          }
          if base_is_positive_real && exp_is_noninteger_rational
            || on_principal_branch()
            || real_power.is_some_and(|(b, _)| b > 0.0)
          {
            // `Log[(1/2)^I]` counts in `Log[2]`.
            let unit = match crate::functions::math_ast::expr_to_rational(base)
            {
              Some((1, q)) if q > 1 && !exp_is_noninteger_rational => Some(q),
              _ => None,
            };
            if let Some(q) = unit {
              return crate::evaluator::evaluate_expr_to_expr(&times(vec![
                Expr::Integer(-1),
                exp.clone(),
                call1("Log", Expr::Integer(q)),
              ]));
            }
            let log_base = call1("Log", base.clone());
            return crate::evaluator::evaluate_function_call_ast(
              "Times",
              &[exp.clone(), log_base],
            );
          }
        }
      }
      // Log[I] = I*Pi/2
      if matches!(&args[0], Expr::Identifier(s) if s == "I") {
        return crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[id_expr("I"), make_rational(1, 2), const_expr("Pi")],
        );
      }
      // Log[-I] = -I*Pi/2
      {
        let is_neg_i = match &args[0] {
          Expr::FunctionCall { name, args: targs }
            if name == "Times"
              && targs.len() == 2
              && matches!(&targs[0], Expr::Integer(-1))
              && matches!(&targs[1], Expr::Identifier(s) if s == "I") =>
          {
            true
          }
          Expr::UnaryOp {
            op: UnaryOperator::Minus,
            operand,
          } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "I") => {
            true
          }
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            left,
            right,
          } if matches!(left.as_ref(), Expr::Integer(-1))
            && matches!(right.as_ref(), Expr::Identifier(s) if s == "I") =>
          {
            true
          }
          _ => false,
        };
        if is_neg_i {
          return crate::evaluator::evaluate_function_call_ast(
            "Times",
            &[
              Expr::Integer(-1),
              id_expr("I"),
              make_rational(1, 2),
              const_expr("Pi"),
            ],
          );
        }
      }
      // Log[c*I] for an exact (integer/rational) real coefficient c:
      //   = Log[Abs[c]] + Sign[c]*I*Pi/2.
      // Real coefficients (e.g. 2.5 I) are handled by the numeric complex
      // path below; symbolic-real ones (Pi I, Sqrt[2] I) stay unevaluated,
      // matching wolframscript.
      if let Some(coeff) = extract_i_times_real(&args[0]) {
        let is_exact_real = matches!(&coeff, Expr::Integer(_))
          || matches!(&coeff, Expr::FunctionCall { name, .. } if name == "Rational");
        if is_exact_real {
          // Log[Abs[c]] + Sign[c]*I*Pi/2, evaluated as a whole so Abs/Sign/Log
          // and the product all reduce (e.g. Log[1/2] → -Log[2], 1*… → …).
          let result = plus(vec![
            call1("Log", call1("Abs", coeff.clone())),
            times(vec![
              call1("Sign", coeff.clone()),
              make_rational(1, 2),
              id_expr("I"),
              const_expr("Pi"),
            ]),
          ]);
          return crate::evaluator::evaluate_expr_to_expr(&result);
        }
      }
      // Log[-r] for a negative rational r: = I*Pi + Log[-r].
      if let Expr::FunctionCall { name, args: ra } = &args[0]
        && name == "Rational"
        && ra.len() == 2
        && let (Expr::Integer(p), Expr::Integer(q)) = (&ra[0], &ra[1])
        && (*p < 0) ^ (*q < 0)
      {
        let result = plus(vec![
          times2(id_expr("I"), const_expr("Pi")),
          call1("Log", make_rational(p.abs(), q.abs())),
        ]);
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
      // Log[-n] for negative integers: Log[-1] = I*Pi, Log[-n] = I*Pi + Log[n]
      if let Expr::Integer(n) = &args[0]
        && *n < 0
      {
        let abs_n = -*n;
        // I*Pi
        let i_pi = times2(id_expr("I"), const_expr("Pi"));
        if abs_n == 1 {
          return Ok(i_pi);
        }
        // I*Pi + Log[abs_n]
        let log_n = call1("Log", Expr::Integer(abs_n));
        return crate::evaluator::evaluate_function_call_ast(
          "Plus",
          &[i_pi, log_n],
        );
      }
      // Log[x] → I Pi + Log[-x] for an exact numeric x on the negative real
      // axis, the principal branch: `Log[-Sqrt[2]]`, `Log[1 - Sqrt[5]]`
      // (`I Pi + Log[-1 + Sqrt[5]]`), a negative `Root`. Symbolic arguments
      // stay put — `Log[-x]` and `Log[-x^2]` are `Log[-x]` and `Log[-x^2]`
      // in wolframscript, since nothing says `x` is positive.
      if crate::functions::predicate_ast::is_numeric_q(&args[0])
        && !crate::functions::math_ast::contains_inexact_real(&args[0])
        && matches!(
          crate::evaluator::evaluate_function_call_ast("N", std::slice::from_ref(&args[0])),
          Ok(Expr::Real(v)) if v < 0.0
        )
      {
        let negated = crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[Expr::Integer(-1), args[0].clone()],
        )?;
        let i_pi = times2(id_expr("I"), const_expr("Pi"));
        let log_x =
          crate::evaluator::evaluate_function_call_ast("Log", &[negated])?;
        return crate::evaluator::evaluate_function_call_ast(
          "Plus",
          &[i_pi, log_x],
        );
      }
      // Log[Infinity] = Infinity
      if matches!(&args[0], Expr::Identifier(s) if s == "Infinity") {
        return Ok(id_expr("Infinity"));
      }
      // Log[ComplexInfinity] = Infinity
      if matches!(&args[0], Expr::Identifier(s) if s == "ComplexInfinity") {
        return Ok(id_expr("Infinity"));
      }
      // Log[-Infinity] = Infinity (principal value)
      if is_neg_infinity(&args[0]) {
        return Ok(id_expr("Infinity"));
      }
      // Log[p/q] where 0 < p < q: return -Log[q/p]
      if let Expr::FunctionCall {
        name,
        args: rat_args,
      } = &args[0]
        && name == "Rational"
        && rat_args.len() == 2
        && matches!((&rat_args[0], &rat_args[1]), (Expr::Integer(p), Expr::Integer(q)) if *p > 0 && *q > 0 && *p < *q)
        && let (Expr::Integer(p), Expr::Integer(q)) =
          (&rat_args[0], &rat_args[1])
      {
        let inverted = make_rational(*q, *p);
        let log_inv = call1("Log", inverted);
        return Ok(times2(Expr::Integer(-1), log_inv));
      }
      // Arbitrary-precision argument: compute ln(x) at the tracked precision
      // instead of leaving `Log[2.`30.]` unevaluated.
      if let Expr::BigFloat(digits, prec) = &args[0]
        && let Some(result) = bigfloat_log(digits, *prec)
      {
        return result;
      }
      if let Expr::Real(f) = &args[0] {
        if *f > 0.0 {
          return Ok(Expr::Real(f.ln()));
        } else if *f == 0.0 {
          return Ok(id_expr("Indeterminate"));
        }
        // Log of negative real: return complex result
        let re = f.abs().ln();
        let im = std::f64::consts::PI;
        return crate::evaluator::evaluate_function_call_ast(
          "Complex",
          &[Expr::Real(re), Expr::Real(im)],
        );
      }
      // Log of a complex floating-point number: principal value
      // = 0.5*Log[a^2 + b^2] + I*atan2(b, a)
      if let Some((a, b)) = try_extract_complex_float(&args[0])
        && b != 0.0
        && contains_inexact_real_log(&args[0])
      {
        let re = a.hypot(b).ln();
        let im = b.atan2(a);
        return Ok(build_complex_float_expr(re, im));
      }
      // A machine complex number with a zero imaginary part
      // (`Complex[-1., 0.]`) gives a machine complex logarithm.
      if let Some((a, b)) = machine_complex_parts(&args[0]) {
        // `Log[0. + 0.*I]` has no direction to take: Indeterminate.
        if a == 0.0 && b == 0.0 {
          return Ok(id_expr("Indeterminate"));
        }
        let re = a.hypot(b).ln();
        return Ok(build_complex_float_expr_keep_real(re, b.atan2(a)));
      }
      Ok(unevaluated("Log", args))
    }
    2 => {
      // Log[base, x] — integer base and a positive rational argument x = p/q.
      // Collapses to a rational exponent when both are exact powers of a common
      // primitive root (Log[2, 8] = 3, Log[2, 1/8] = -3, Log[4, 1/2] = -1/2).
      // Non-power arguments fall through to the Log[x]/Log[base] canonical form.
      // No number but 1 is a power of 1: the quotient `Log[x]/0`.
      if matches!(&args[0], Expr::Integer(1) | Expr::Real(1.0))
        && args.iter().any(crate::syntax::contains_inexact)
        && crate::functions::predicate_ast::is_numeric_q(&args[1])
      {
        let logarithms = [&args[1], &args[0]]
          .into_iter()
          .map(|e| {
            crate::evaluator::evaluate_function_call_ast(
              "Log",
              std::slice::from_ref(e),
            )
          })
          .collect::<Result<Vec<_>, _>>()?;
        if matches!(&logarithms[0], Expr::Identifier(_)) {
          return Ok(logarithms[0].clone());
        }
        return crate::evaluator::evaluate_function_call_ast(
          "Divide",
          &logarithms,
        );
      }
      if let (Some(base), Some((p, q))) =
        (expr_to_i128(&args[0]), expr_to_rational(&args[1]))
        && base > 1
        && p > 0
        && q > 0
        && let Some(result) = log_base_exact(base, p, q)
      {
        return Ok(result);
      }
      if let (Some((pb, qb)), Some((p, q))) =
        (expr_to_rational(&args[0]), expr_to_rational(&args[1]))
        && qb > 1
        && let Some(result) = rational_log(pb, qb, p, q)
      {
        return Ok(result);
      }
      // Log[base, x] — numeric result whenever at least one operand is an
      // inexact (machine Real) plain number. Wolfram's two-argument Log is a
      // dedicated primitive that evaluates as the *direct* division
      // Log[x]/Log[base]; unlike a user-level Divide it does NOT round through
      // multiply-by-reciprocal, so Log[10, 100.0] == 2. exactly (whereas
      // Log[100.0]/Log[10] == 1.9999999999999998). Handle any positive plain
      // numeric base/argument here so the value never falls through to the
      // generic reciprocal-multiply division below.
      fn is_plain_number(e: &Expr) -> bool {
        matches!(e, Expr::Integer(_) | Expr::Real(_))
          || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
      }
      if (matches!(&args[0], Expr::Real(_))
        || matches!(&args[1], Expr::Real(_)))
        && is_plain_number(&args[0])
        && is_plain_number(&args[1])
        && let (Some(base), Some(x)) =
          (try_eval_to_f64(&args[0]), try_eval_to_f64(&args[1]))
        && base > 0.0
        && base != 1.0
        && x > 0.0
      {
        return Ok(Expr::Real(x.ln() / base.ln()));
      }
      // Log[base, x] with an inexact negative real argument gives the numeric
      // complex value Log[x]/Log[base] = (Log|x| + Pi I)/Log[base]. The base
      // may be exact (e.g. Log[10, -5.]) as long as it is a positive number;
      // without this the result kept an unevaluated Log[base] denominator.
      if let Expr::Real(x) = &args[1]
        && *x < 0.0
        && let Some(base_f) = try_eval_to_f64(&args[0])
        && base_f > 0.0
        && base_f != 1.0
      {
        let base_ln = base_f.ln();
        return build_complex_float_result(
          x.abs().ln() / base_ln,
          std::f64::consts::PI / base_ln,
        );
      }
      // Log[base, z] of a machine-complex z (the elements of a complex
      // matrix) with a positive integer or machine base, or a machine-complex
      // base: Wolfram's primitive divides the two complex logarithms by the
      // textbook formula `(a + b I)/(c + d I) = ((a c + b d) + (b c - a d) I)
      // /(c^2 + d^2)`, without the reciprocal the canonical quotient below
      // multiplies by, so the last digit differs from `Log[z]/Log[base]`
      // (`Log[2, 1. + 2. I]` ends in ...088, the quotient in ...086).
      let base_log = match &args[0] {
        Expr::Real(b) if *b > 0.0 && *b != 1.0 && b.is_finite() => {
          Some((b.ln(), 0.0))
        }
        Expr::Integer(n) if *n >= 2 && *n < (1i128 << 53) => {
          Some(((*n as f64).ln(), 0.0))
        }
        other => crate::functions::math_ast::machine_complex_shape(other)
          .filter(|(c, d)| c.is_finite() && d.is_finite() && *d != 0.0)
          .map(|(c, d)| (c.hypot(d).ln(), d.atan2(c))),
      };
      if let Some((c, d)) = base_log
        && let Some((x, y)) =
          crate::functions::math_ast::machine_complex_shape(&args[1])
        && x.is_finite()
        && y.is_finite()
        && !(y == 0.0 && y.is_sign_negative())
      {
        let (a, b) = (x.hypot(y).ln(), y.atan2(x));
        let norm = c * c + d * d;
        let re = (a * c + b * d) / norm;
        let im = (b * c - a * d) / norm;
        if re != 0.0 && re.is_finite() && im.is_finite() {
          return Ok(crate::functions::math_ast::machine_complex_result(
            re, im,
          ));
        }
      }
      // Canonicalize Log[base, x] → Log[x]/Log[base] (evaluated so
      // sub-expressions like Log[0] collapse to -Infinity).
      let result =
        div2(call1("Log", args[1].clone()), call1("Log", args[0].clone()));
      crate::evaluator::evaluate_expr_to_expr(&result)
    }
    _ => Err(InterpreterError::EvaluationError(
      "Log expects 1 or 2 arguments".into(),
    )),
  }
}

/// Log10[x] - Base-10 logarithm
pub fn log10_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Log10 expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Integer(n) if *n > 0 => {
      // Check if n is an exact power of 10
      let mut val = *n;
      let mut exp = 0i128;
      while val > 1 && val % 10 == 0 {
        val /= 10;
        exp += 1;
      }
      if val == 1 {
        return Ok(Expr::Integer(exp));
      }
    }
    Expr::Real(f) if *f > 0.0 => {
      return Ok(Expr::Real(f.log10()));
    }
    // Negative real: Log10[x] = (Log|x| + Pi I)/Log[10] (numeric complex).
    Expr::Real(f) if *f < 0.0 => {
      let base_ln = 10f64.ln();
      return build_complex_float_result(
        f.abs().ln() / base_ln,
        std::f64::consts::PI / base_ln,
      );
    }
    _ => {}
  }
  // Symbolic fallback: Log10[x] = Log[x] / Log[10]
  let expr = div2(unevaluated("Log", args), call1("Log", Expr::Integer(10)));
  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// Log2[x] - Base-2 logarithm
pub fn log2_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Log2 expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Integer(n) if *n > 0 => {
      // Check if n is an exact power of 2
      let val = *n as u128;
      if val.is_power_of_two() {
        return Ok(Expr::Integer(val.trailing_zeros() as i128));
      }
    }
    Expr::Real(f) if *f > 0.0 => {
      return Ok(Expr::Real(f.log2()));
    }
    // Negative real: Log2[x] = (Log|x| + Pi I)/Log[2] (numeric complex).
    Expr::Real(f) if *f < 0.0 => {
      let base_ln = 2f64.ln();
      return build_complex_float_result(
        f.abs().ln() / base_ln,
        std::f64::consts::PI / base_ln,
      );
    }
    _ => {}
  }
  // Symbolic fallback: Log2[x] = Log[x] / Log[2]
  let expr = div2(unevaluated("Log", args), call1("Log", Expr::Integer(2)));
  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// ArcSin[x] - Inverse sine (symbolic)
/// Numeric evaluation of an inverse trig / hyperbolic function at a complex
/// float argument, via its principal-branch closed form. Returns `None` for
/// non-complex or exact arguments (which stay symbolic, matching wolframscript).
fn try_complex_inverse_trig(
  name: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if !contains_inexact_real(arg) {
    return None;
  }
  let (x, y) = try_extract_complex_float(arg)?;
  if y == 0.0 && !has_inexact_imag_term(arg) {
    return None;
  }
  let cmul = |a: (f64, f64), b: (f64, f64)| {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
  };
  // Principal complex square root and logarithm.
  let csqrt = |a: f64, b: f64| {
    let r = a.hypot(b);
    let re = f64::midpoint(r, a).sqrt();
    let im = ((r - a) / 2.0).sqrt() * if b < 0.0 { -1.0 } else { 1.0 };
    (re, im)
  };
  let cln = |a: f64, b: f64| (a.hypot(b).ln(), b.atan2(a));
  // On the real segment where the function is real, the imaginary part is
  // exactly zero; the general formula leaves rounding noise there instead
  // (`Log[Abs[…]]` of a modulus that is 1 up to the last ULP).
  if y == 0.0 {
    let real = match name {
      "ArcSin" if x.abs() <= 1.0 => Some(x.asin()),
      "ArcCos" if x.abs() <= 1.0 => Some(x.acos()),
      "ArcTan" => Some(x.atan()),
      "ArcSinh" => Some(x.asinh()),
      _ => None,
    };
    if let Some(re) = real {
      return Some(build_complex_float_result(re, 0.0));
    }
    // Likewise ArcCosh on [-1, 1] is purely imaginary: the modulus of
    // `x + Sqrt[x + 1] Sqrt[x - 1]` is exactly 1 there, and its rounded
    // logarithm (±1.1*^-16, depending on the platform's `hypot`) is noise.
    // The angle is the formula's, which is wolframscript's value.
    if name == "ArcCosh" && x.abs() <= 1.0 {
      let p = cmul(csqrt(x + 1.0, 0.0), csqrt(x - 1.0, 0.0));
      return Some(build_complex_float_result(0.0, p.1.atan2(x + p.0)));
    }
  }
  let (rr, ri) = match name {
    // ArcSin[z] = -I Log[I z + Sqrt[1 - z^2]]
    "ArcSin" => {
      let z2 = cmul((x, y), (x, y));
      let s = csqrt(1.0 - z2.0, -z2.1);
      let l = cln(-y + s.0, x + s.1);
      (l.1, -l.0)
    }
    // ArcCos[z] = Pi/2 - ArcSin[z]
    "ArcCos" => {
      let z2 = cmul((x, y), (x, y));
      let s = csqrt(1.0 - z2.0, -z2.1);
      let l = cln(-y + s.0, x + s.1);
      (std::f64::consts::FRAC_PI_2 - l.1, l.0)
    }
    // ArcTan[z] = (I/2) (Log[1 - I z] - Log[1 + I z])
    // Off the imaginary axis: ArcTan[z] = -I ArcTanh[I z], whose kernel is
    // accurate near the branch points.
    "ArcTan" if x != 0.0 => {
      let (u, v) = arctanh_complex_f64(-y, x);
      (v, -u)
    }
    // On the axis the cuts belong to the half planes they border clockwise:
    // `ArcTan[-2. I]` is `-Pi/2 - …I`, whatever the sign of its real zero.
    "ArcTan" if y.abs() > 1.0 => {
      (std::f64::consts::FRAC_PI_2.copysign(y), cr::atanh(1.0 / y))
    }
    "ArcTan" => (0.0, cr::atanh(y)),
    // ArcSinh[z] = Log[z + Sqrt[z^2 + 1]]
    "ArcSinh" => {
      let z2 = cmul((x, y), (x, y));
      let s = csqrt(z2.0 + 1.0, z2.1);
      cln(x + s.0, y + s.1)
    }
    // ArcCosh[z] = Log[z + Sqrt[z + 1] Sqrt[z - 1]], the principal branch
    // (the product of the two roots, not Sqrt[z^2 - 1]).
    "ArcCosh" => {
      let p = cmul(csqrt(x + 1.0, y), csqrt(x - 1.0, y));
      cln(x + p.0, y + p.1)
    }
    _ => return None,
  };
  // A non-finite component means the argument hit a pole (e.g. ArcTan[±I]);
  // wolframscript returns Indeterminate there.
  if !rr.is_finite() || !ri.is_finite() {
    return Some(Ok(id_expr("Indeterminate")));
  }
  Some(build_complex_float_result(rr, ri))
}

/// ArcCos of a machine real `y` in `(-1, 1)` the way wolframscript
/// computes it for `ArcSech`: `Pi/2 - ArcSin[y]` for `|y| <= 1/2` and the
/// half-angle `2 ArcTan[Sqrt[(1 - y)/(1 + y)]]` beyond, each from correctly
/// rounded parts. This matches wolframscript's last digit where the
/// platform's `acos` does not (`ArcSech[2.]` ends in …976, `acos(0.5)` in
/// …979; `ArcSech[-2.]` in …957, the half-angle form in …953).
fn machine_arccos(y: f64) -> f64 {
  if y.abs() <= 0.5 {
    std::f64::consts::FRAC_PI_2 - cr::asin(y)
  } else {
    2.0 * cr::atan(((1.0 - y) / (1.0 + y)).sqrt())
  }
}

/// `ArcCosh[x] = I ArcCos[x]` for a machine real `x` in `[-1, 1]`: the
/// angle, taken the way the complex formula `Log[x + Sqrt[x + 1] Sqrt[x -
/// 1]]` takes it (as the argument of `x + I Sqrt[1 - x^2]`), so
/// `ArcCosh[0.5]`, `ArcCosh[Complex[0.5, 0.]]` and `ArcSech[2.]` agree with
/// wolframscript to the last digit. (The platform's `acos` is off by an ULP
/// at `0.5` on some platforms.)
fn arccosh_unit_angle(x: f64) -> f64 {
  ((1.0 + x).sqrt() * (1.0 - x).sqrt()).atan2(x)
}

/// Fold an inverse trig function applied to its own forward function at an
/// exact real argument: `ArcSin[Sin[u]]`, `ArcCos[Cos[u]]`, `ArcTan[Tan[u]]`,
/// `ArcCot[Cot[u]]`, `ArcSec[Sec[u]]` and `ArcCsc[Csc[u]]`.
///
/// The round trip is not the identity — it lands on the one value in the
/// inverse function's principal range that shares the forward value, so
/// `ArcSin[Sin[2]]` is `Pi - 2` and `ArcSin[Sin[7]]` is `7 - 2 Pi`. Wolfram
/// performs this range reduction automatically for every exact real
/// argument; the exact result is always `±u` shifted by an integer multiple
/// of `Pi`, so it is built symbolically from `u` itself rather than
/// numerically.
///
/// `None` for a symbolic argument (no branch to pick), for an inexact one
/// (the forward call already collapsed to a machine number), and for a
/// complex one (the reduction is a real-line argument): in each case the
/// half-turn count below fails to come out an integer, which is the test.
fn fold_inverse_of_forward(name: &str, arg: &Expr) -> Option<Expr> {
  // Which forward function inverts, and which principal range the result
  // is reduced into: `Csc`/`Sec` share the range of `Sin`/`Cos` because
  // they are their reciprocals.
  let (forward, range) = match name {
    "ArcSin" => ("Sin", 'S'),
    "ArcCsc" => ("Csc", 'S'),
    "ArcCos" => ("Cos", 'C'),
    "ArcSec" => ("Sec", 'C'),
    "ArcTan" => ("Tan", 'T'),
    "ArcCot" => ("Cot", 'O'),
    _ => return None,
  };
  let Expr::FunctionCall { name: inner, args } = arg else {
    return None;
  };
  if args.len() != 1 || contains_inexact_real(&args[0]) {
    return None;
  }
  let pi = || const_expr("Pi");
  let half = || call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
  let cofunction = match forward {
    "Sin" => "Cos",
    "Cos" => "Sin",
    "Tan" => "Cot",
    "Cot" => "Tan",
    "Sec" => "Csc",
    _ => "Sec",
  };
  let complementary;
  let u = if inner == forward {
    &args[0]
  } else if inner == cofunction {
    // `Sin[u]` is `Cos[Pi/2 - u]`, and so for the other pairs.
    complementary = crate::evaluator::evaluate_expr_to_expr(&minus2(
      times2(half(), pi()),
      args[0].clone(),
    ))
    .ok()?;
    &complementary
  } else {
    return None;
  };

  // How many half turns to take off `u`, as an exact integer. Each range
  // wants its own half-open period:
  //   `[-Pi/2, Pi/2)` for Sin/Tan — `Floor[u/Pi + 1/2]`
  //   `[0, Pi)`       for Cos     — `Floor[u/Pi]`
  //   `(-Pi/2, Pi/2]` for Cot     — `Ceiling[u/Pi - 1/2]`, half-open the
  //                                 other way, which is what makes
  //                                 `ArcCot[Cot[Pi/2]]` come back `Pi/2`
  // Computing it through `Floor`/`Ceiling` rather than in f64 keeps the
  // reduction exact however many turns out the argument is.
  // (The real part of a complex number decides.)
  let real_part = if crate::functions::predicate_ast::is_complex_number(u) {
    crate::evaluator::evaluate_expr_to_expr(&call1("Re", u.clone())).ok()?
  } else {
    u.clone()
  };
  let ratio = div2(real_part, pi());
  let (rounder, shifted_ratio) = match range {
    'C' => ("Floor", ratio),
    'O' => ("Ceiling", minus2(ratio, half())),
    _ => ("Floor", plus2(ratio, half())),
  };
  let k =
    crate::evaluator::evaluate_expr_to_expr(&call1(rounder, shifted_ratio))
      .ok()?;
  // Anything that is not an exact integer here — a symbol, a complex
  // number, an unevaluated `Floor` — has no branch to land on.
  let k_is_even = match &k {
    Expr::Integer(n) => n.rem_euclid(2) == 0,
    Expr::BigInteger(n) => !n.bit(0),
    _ => return None,
  };
  let k_is_zero = matches!(&k, Expr::Integer(0));

  // `u - k Pi`, its reflection `k Pi - u`, and `(k + 1) Pi - u`.
  let k_pi = times2(k.clone(), pi());
  let reduced = if k_is_zero {
    u.clone()
  } else {
    minus2(u.clone(), k_pi.clone())
  };
  let reflected = minus2(k_pi.clone(), u.clone());
  let complement = minus2(plus2(k_pi, pi()), u.clone());

  let result = match range {
    // Sin[u - k Pi] = (-1)^k Sin[u], so an odd number of half turns flips
    // the sign and the answer reflects to `k Pi - u`.
    'S' if k_is_even => reduced,
    'S' => reflected,
    // With `w = u - k Pi` in `[0, Pi)`, Cos[u] = (-1)^k Cos[w], and the
    // value in `[0, Pi]` sharing it is `w` for an even `k`, `Pi - w` — that
    // is, `(k + 1) Pi - u` — for an odd one.
    'C' if k_is_even => reduced,
    'C' => complement,
    // Tan and Cot have period Pi, so the shift alone is the answer.
    _ => reduced,
  };
  crate::evaluator::evaluate_expr_to_expr(&result).ok()
}

/// An inverse hyperbolic function of its forward function at an exact real
/// `u`: `ArcSinh[Sinh[u]]` is `u` (and so for `Tanh`, `Coth`, `Csch`, which
/// are one-to-one), `ArcCosh[Cosh[u]]` and `ArcSech[Sech[u]]` are `Abs[u]`.
/// Beyond the range of the real inverse, `ArcCos[Cosh[u]]` is `I Abs[u]`, a
/// negated argument reflects at `Pi` (`ArcCos[-Cosh[u]]`) or shifts by `I Pi`
/// (`ArcCosh[-Cosh[u]]`), and `ArcCosh[Cos[u]]` is `I ArcCos[Cos[u]]`. `None`
/// for a symbolic, inexact or complex argument.
fn fold_inverse_of_hyperbolic(name: &str, arg: &Expr) -> Option<Expr> {
  use crate::functions::primitive_rules::form;
  let (negated, inner) = match try_extract_negated(arg) {
    Some(inner) => (true, inner),
    None => (false, arg.clone()),
  };
  let Expr::FunctionCall {
    name: ref forward,
    ref args,
  } = inner
  else {
    return None;
  };
  let [u] = &args[..] else { return None };
  if !negated && crate::functions::predicate_ast::is_complex_number(u) {
    return fold_inverse_of_complex_hyperbolic(name, forward, u);
  }
  let template = match (name, forward.as_str(), negated) {
    ("ArcSinh", "Sinh", false)
    | ("ArcTanh", "Tanh", false)
    | ("ArcCoth", "Coth", false)
    | ("ArcCsch", "Csch", false) => "u$",
    ("ArcCosh", "Cosh", false) | ("ArcSech", "Sech", false) => "Abs[u$]",
    ("ArcCosh", "Cosh", true) | ("ArcSech", "Sech", true) => "Abs[u$] + I Pi",
    ("ArcCos", "Cosh", false) | ("ArcSec", "Sech", false) => "I Abs[u$]",
    ("ArcCos", "Cosh", true) | ("ArcSec", "Sech", true) => "Pi - I Abs[u$]",
    ("ArcCosh", "Cos", false) => "Expand[I ArcCos[Cos[u$]]]",
    ("ArcSech", "Sec", false) => "Expand[I ArcSec[Sec[u$]]]",
    _ => return None,
  };
  if contains_inexact_real(u) || !try_eval_to_f64(u)?.is_finite() {
    return None;
  }
  Some(form(template, &[("u$", u)]))
}

/// `ArcSinh[Sinh[u]]` and its like at an exact complex `u`, whose imaginary
/// part is reduced by multiples of `Pi`.
fn fold_inverse_of_complex_hyperbolic(
  name: &str,
  forward: &str,
  u: &Expr,
) -> Option<Expr> {
  if contains_inexact_real(u) {
    return None;
  }
  let (re, im) = (
    try_eval_to_f64(&call1("Re", u.clone()))?,
    try_eval_to_f64(&call1("Im", u.clone()))?,
  );
  let pi = std::f64::consts::PI;
  let half_turns = (im / pi + 0.5).floor() as i128;
  let (turns, reflected) = match (name, forward) {
    ("ArcSinh", "Sinh") | ("ArcCsch", "Csch") => {
      (half_turns, half_turns % 2 != 0)
    }
    ("ArcTanh", "Tanh") | ("ArcCoth", "Coth") => (half_turns, false),
    ("ArcCosh", "Cosh") | ("ArcSech", "Sech") if re != 0.0 => {
      (2 * (im / (2.0 * pi) + 0.5).floor() as i128, re < 0.0)
    }
    _ => return None,
  };
  let shift = times(vec![id_expr("I"), Expr::Integer(turns), const_expr("Pi")]);
  crate::evaluator::evaluate_expr_to_expr(&if reflected {
    minus2(shift, u.clone())
  } else {
    minus2(u.clone(), shift)
  })
  .ok()
}

pub fn arcsin_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcSin expects exactly 1 argument".into(),
    ));
  }
  if let Some(r) = imaginary_inverse_reduction("ArcSin", &args[0]) {
    return r;
  }
  // `ArcSin[Sin[u]]` and friends reduce into the principal range.
  if let Some(folded) = fold_inverse_of_forward("ArcSin", &args[0]) {
    return Ok(folded);
  }
  if let Some(r) = try_complex_inverse_trig("ArcSin", &args[0]) {
    return r;
  }
  // ArcSin is monotonic increasing on [-1, 1]: map over interval spans.
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("ArcSin", &args[0])
  {
    return Ok(r);
  }
  // ArcSin[-x] → -ArcSin[x] (odd function), for exact numbers too:
  // ArcSin[-1/3] is -ArcSin[1/3] and ArcSin[-1/2] is -Pi/6. Inexact
  // arguments evaluate numerically below.
  if !matches!(&args[0], Expr::Real(_) | Expr::BigFloat(_, _))
    && !matches!(&args[0], Expr::Integer(-1))
    && let Some(neg) = try_extract_negated(&args[0])
  {
    let inner = crate::evaluator::evaluate_function_call_ast("ArcSin", &[neg])?;
    // Build -inner and let the evaluator simplify
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), inner],
    );
  }
  // Exact values: ArcSin[0] = 0, ArcSin[1] = Pi/2, ArcSin[-1] = -Pi/2
  // ArcSin[1/2] = Pi/6, ArcSin[-1/2] = -Pi/6
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Integer(1) => {
      return Ok(div2(const_expr("Pi"), Expr::Integer(2)));
    }
    Expr::Integer(-1) => {
      // -1/2*Pi = Times[Rational[-1, 2], Pi]
      return Ok(times2(
        call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
        const_expr("Pi"),
      ));
    }
    Expr::Real(f) if (-1.0..=1.0).contains(f) => {
      return Ok(Expr::Real(f.asin()));
    }
    // Outside [-1, 1] the (inexact) real argument gives a complex result:
    // ArcSin[x] = sign(x)*Pi/2 - sign(x)*ArcCosh[|x|].
    Expr::Real(f) if f.abs() > 1.0 => {
      use std::f64::consts::PI;
      let x = *f;
      let s = x.signum();
      let arccosh = (x.abs() + (x * x - 1.0).sqrt()).ln();
      return build_complex_float_result(s * PI / 2.0, -s * arccosh);
    }
    _ => {}
  }
  // Check for special rational/irrational values via numeric comparison
  if let Some(v) = try_eval_to_f64(&args[0])
    && let Some(result) = arcsin_special_value(v)
  {
    return Ok(result);
  }
  Ok(unevaluated("ArcSin", args))
}

/// ArcCos[x] - Inverse cosine (symbolic)
/// Detect an expression of the form `±I·Infinity` (in either factor order,
/// with an optional leading `-` or a `Times[-1, …]` wrapper). Returns
/// `Some(+1)` for `I·Infinity`, `Some(-1)` for `-I·Infinity`, else `None`.
fn imaginary_infinity_sign(expr: &Expr) -> Option<i8> {
  let is_infinity =
    |e: &Expr| matches!(e, Expr::Identifier(s) if s == "Infinity");
  let is_i = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "I");
  let match_pair = |a: &Expr, b: &Expr| -> bool {
    (is_i(a) && is_infinity(b)) || (is_infinity(a) && is_i(b))
  };
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if match_pair(left, right) => Some(1),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => imaginary_infinity_sign(operand).map(|s| -s),
    Expr::FunctionCall { name, args } if name == "Times" => {
      let mut sign: i8 = 1;
      let mut has_i = false;
      let mut has_inf = false;
      for a in args {
        if is_i(a) {
          has_i = true;
        } else if is_infinity(a) {
          has_inf = true;
        } else if matches!(a, Expr::Integer(-1)) {
          sign = -sign;
        } else if let Expr::FunctionCall {
          name: dn,
          args: dargs,
        } = a
          && dn == "DirectedInfinity"
          && dargs.len() == 1
        {
          // `Times[-1, DirectedInfinity[I]]` ≡ -I·Infinity. Treat
          // `DirectedInfinity[±I]` as the combined I·Infinity factor.
          match &dargs[0] {
            Expr::Identifier(s) if s == "I" => {
              has_i = true;
              has_inf = true;
            }
            Expr::UnaryOp {
              op: UnaryOperator::Minus,
              operand,
            } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "I") => {
              has_i = true;
              has_inf = true;
              sign = -sign;
            }
            _ => return None,
          }
        } else {
          return None;
        }
      }
      if has_i && has_inf { Some(sign) } else { None }
    }
    // After Times canonicalization, `I·Infinity` collapses to
    // `DirectedInfinity[I]` (and `-I·Infinity` to `DirectedInfinity[-I]`).
    // Recognize both forms here so trig handlers downstream still match.
    Expr::FunctionCall { name, args }
      if name == "DirectedInfinity" && args.len() == 1 =>
    {
      match &args[0] {
        Expr::Identifier(s) if s == "I" => Some(1),
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "I") => {
          Some(-1)
        }
        _ => None,
      }
    }
    _ => None,
  }
}

pub fn arccos_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcCos expects exactly 1 argument".into(),
    ));
  }
  if let Some(folded) = fold_inverse_of_hyperbolic("ArcCos", &args[0]) {
    return Ok(folded);
  }
  if let Some(folded) = fold_inverse_of_forward("ArcCos", &args[0]) {
    return Ok(folded);
  }
  if let Some(r) = try_complex_inverse_trig("ArcCos", &args[0]) {
    return r;
  }
  // ArcCos is monotonic decreasing on [-1, 1]: map over interval spans
  // (normalization re-sorts the swapped endpoints).
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("ArcCos", &args[0])
  {
    return Ok(r);
  }
  // Exact values: ArcCos[0] = Pi/2, ArcCos[1] = 0, ArcCos[-1] = Pi
  match &args[0] {
    Expr::Integer(1) => return Ok(Expr::Integer(0)),
    Expr::Integer(0) => {
      return Ok(div2(const_expr("Pi"), Expr::Integer(2)));
    }
    Expr::Integer(-1) => return Ok(const_expr("Pi")),
    Expr::Real(f) if (-1.0..=1.0).contains(f) => {
      return Ok(Expr::Real(f.acos()));
    }
    // Outside [-1, 1] the (inexact) real argument gives a complex result:
    // ArcCos[x] = Pi/2 - ArcSin[x] = (Pi/2 - sign(x)*Pi/2) + sign(x)*ArcCosh[|x|] I.
    Expr::Real(f) if f.abs() > 1.0 => {
      use std::f64::consts::PI;
      let x = *f;
      let s = x.signum();
      let arccosh = (x.abs() + (x * x - 1.0).sqrt()).ln();
      return build_complex_float_result(PI / 2.0 - s * PI / 2.0, s * arccosh);
    }
    _ => {}
  }
  // ArcCos[±I * Infinity] → DirectedInfinity[∓I]
  // (As z → ±I·∞, ArcSin[z] → ±I·∞, and ArcCos = π/2 − ArcSin diverges
  // with the opposite imaginary sign.)
  if let Some(sign) = imaginary_infinity_sign(&args[0]) {
    let direction = if sign > 0 {
      // Negate I: Times[-1, I]
      times2(Expr::Integer(-1), id_expr("I"))
    } else {
      id_expr("I")
    };
    return Ok(call1("DirectedInfinity", direction));
  }
  // Numeric comparison selects candidates; exact inputs must also satisfy
  // the forward identity symbolically, without a tolerance.
  if let Some(v) = try_eval_to_f64(&args[0])
    && let Some(result) = arccos_special_value(v)
  {
    let value = crate::evaluator::evaluate_function_call_ast(
      "Cos",
      std::slice::from_ref(&result),
    )?;
    if contains_inexact_real(&args[0])
      || crate::evaluator::pattern_matching::expr_equal(&value, &args[0])
    {
      return Ok(result);
    }
  }
  Ok(unevaluated("ArcCos", args))
}

/// Check if a float value matches a known ArcCos special angle
fn arccos_special_value(v: f64) -> Option<Expr> {
  let eps = 1e-12;

  // Helper to build n*Pi/d
  let pi_frac = |num: i128, den: i128| -> Expr {
    if den == 1 {
      if num == 1 {
        const_expr("Pi")
      } else {
        times2(Expr::Integer(num), const_expr("Pi"))
      }
    } else {
      let numerator = if num == 1 {
        const_expr("Pi")
      } else {
        times2(Expr::Integer(num), const_expr("Pi"))
      };
      div2(numerator, Expr::Integer(den))
    }
  };

  // ArcCos special values (value -> result as n*Pi/d)
  let table: &[(f64, i128, i128)] = &[
    (0.5, 1, 3),                              // ArcCos[1/2] = Pi/3
    (-0.5, 2, 3),                             // ArcCos[-1/2] = 2*Pi/3
    (std::f64::consts::FRAC_1_SQRT_2, 1, 4),  // ArcCos[Sqrt[2]/2] = Pi/4
    (-std::f64::consts::FRAC_1_SQRT_2, 3, 4), // ArcCos[-Sqrt[2]/2] = 3*Pi/4
    (0.8660254037844386, 1, 6),               // ArcCos[Sqrt[3]/2] = Pi/6
    (-0.8660254037844386, 5, 6),              // ArcCos[-Sqrt[3]/2] = 5*Pi/6
    (0.9659258262890682, 1, 12), // ArcCos[(1+Sqrt[3])/(2*Sqrt[2])] = Pi/12
    (-0.9659258262890682, 11, 12), // ArcCos[-(1+Sqrt[3])/(2*Sqrt[2])] = 11*Pi/12
    (0.25881904510252074, 5, 12),
    (-0.25881904510252074, 7, 12),
    (0.9510565162951535, 1, 10), // ArcCos[Sqrt[5/8 + Sqrt[5]/8]] = Pi/10
    (-0.9510565162951535, 9, 10),
    (0.5877852522924731, 3, 10), // ArcCos[Sqrt[5/8 - Sqrt[5]/8]] = 3*Pi/10
    (-0.5877852522924731, 7, 10),
  ];

  for &(val, num, den) in table {
    if (v - val).abs() < eps {
      return Some(pi_frac(num, den));
    }
  }
  None
}

/// Check if a float value matches a known ArcSin special angle
fn arcsin_special_value(v: f64) -> Option<Expr> {
  let eps = 1e-12;

  // ArcSin special values (|value| -> Pi/d)
  let twice: &[(f64, i128, i128)] = &[
    (0.9510565162951535, 2, 5), // ArcSin[Sqrt[5/8 + Sqrt[5]/8]] = 2*Pi/5
    (0.9659258262890682, 5, 12), // ArcSin[(1+Sqrt[3])/(2*Sqrt[2])] = 5*Pi/12
  ];
  for &(value, numerator, denominator) in twice {
    if (v.abs() - value).abs() < eps {
      return Some(angle_fraction(
        if v < 0.0 { -numerator } else { numerator },
        denominator,
      ));
    }
  }
  let table: &[(f64, i128)] = &[
    (0.5877852522924731, 5), // ArcSin[Sqrt[5/8 - Sqrt[5]/8]] = Pi/5
    (0.25881904510252074, 12), // ArcSin[(-1+Sqrt[3])/(2*Sqrt[2])] = Pi/12
    (0.5, 6),                // ArcSin[1/2] = Pi/6
    (std::f64::consts::FRAC_1_SQRT_2, 4), // ArcSin[Sqrt[2]/2] = Pi/4
    (0.8660254037844386, 3), // ArcSin[Sqrt[3]/2] = Pi/3
  ];

  for &(val, den) in table {
    if (v.abs() - val).abs() < eps {
      if v < 0.0 {
        // Negative: build Times[Rational[-1, den], Pi] to display as -1/den*Pi
        return Some(times2(
          call("Rational", vec![Expr::Integer(-1), Expr::Integer(den)]),
          const_expr("Pi"),
        ));
      } else if den == 1 {
        return Some(const_expr("Pi"));
      }
      return Some(div2(const_expr("Pi"), Expr::Integer(den)));
    }
  }
  None
}

/// `numerator Pi/denominator`.
fn angle_fraction(numerator: i128, denominator: i128) -> Expr {
  times2(
    crate::functions::math_ast::make_rational(numerator, denominator),
    const_expr("Pi"),
  )
}

/// That in lowest terms.
fn evaluate_angle_fraction(
  numerator: i128,
  denominator: i128,
) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(&angle_fraction(
    numerator,
    denominator,
  ))
}

/// The multiple of `Pi` that is `ArcSec[x]` for `x = 1 + Sqrt[5]` and its
/// relatives, whose reciprocals `ArcCos` and `ArcSin` keep.
fn golden_arcsec(x: &Expr) -> Option<(i128, i128)> {
  if contains_inexact_real(x) {
    return None;
  }
  let v = try_eval_to_f64(x)?;
  let root = 5.0_f64.sqrt();
  [
    (root - 1.0, 1),
    (1.0 + root, 2),
    (-1.0 - root, 3),
    (1.0 - root, 4),
  ]
  .into_iter()
  .find(|(value, _)| (v - value).abs() < 1e-12)
  .map(|(_, fifths)| (fifths, 5))
}

/// ArcTan[x] - Inverse tangent (symbolic)
pub fn arctan_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcTan expects exactly 1 argument".into(),
    ));
  }
  if let Some(r) = imaginary_inverse_reduction("ArcTan", &args[0]) {
    return r;
  }
  if let Some(folded) = fold_inverse_of_forward("ArcTan", &args[0]) {
    return Ok(folded);
  }
  if let Some(r) = try_complex_inverse_trig("ArcTan", &args[0]) {
    return r;
  }
  // ArcTan is monotonic increasing on ℝ: map over interval spans.
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("ArcTan", &args[0])
  {
    return Ok(r);
  }
  // ArcTan[ComplexInfinity] = Indeterminate; ArcTan[Indeterminate] = Indeterminate
  if matches!(&args[0], Expr::Identifier(s) if s == "ComplexInfinity" || s == "Indeterminate")
  {
    return Ok(id_expr("Indeterminate"));
  }
  // ArcTan[-x] → -ArcTan[x] (odd function). Reals/BigFloats are excluded —
  // they evaluate to a numeric atan directly below — but negative integers
  // and rationals reduce to -ArcTan[|x|] (e.g. ArcTan[-4/3] = -ArcTan[4/3]).
  if !matches!(&args[0], Expr::Real(_) | Expr::BigFloat(_, _))
    && let Some(neg) = try_extract_negated(&args[0])
  {
    let inner = crate::evaluator::evaluate_function_call_ast("ArcTan", &[neg])?;
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), inner],
    );
  }
  // Exact values: ArcTan[0] = 0, ArcTan[1] = Pi/4, ArcTan[-1] = -Pi/4
  // ArcTan[Infinity] = Pi/2, ArcTan[-Infinity] = -Pi/2
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Integer(1) => {
      return Ok(div2(const_expr("Pi"), Expr::Integer(4)));
    }
    Expr::Integer(-1) => {
      // -1/4*Pi = Times[Rational[-1, 4], Pi]
      return Ok(times2(
        call("Rational", vec![Expr::Integer(-1), Expr::Integer(4)]),
        const_expr("Pi"),
      ));
    }
    Expr::Identifier(s) if s == "Infinity" => {
      // ArcTan[Infinity] = Pi/2
      return Ok(div2(const_expr("Pi"), Expr::Integer(2)));
    }
    Expr::Real(f) => return Ok(Expr::Real(f.atan())),
    _ => {}
  }
  // ArcTan[-Infinity] = -Pi/2
  if is_neg_infinity(&args[0]) {
    return Ok(times(vec![
      call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
      const_expr("Pi"),
    ]));
  }

  // Additional exact values: ArcTan[Sqrt[3]] = Pi/3, ArcTan[1/Sqrt[3]] = Pi/6
  // Use numerical comparison to detect these values robustly regardless of internal form.
  if let Some(val) = try_eval_to_f64(&args[0]) {
    let sqrt3 = 3.0_f64.sqrt();
    let eps = 1e-12;
    if (val - sqrt3).abs() < eps {
      // ArcTan[Sqrt[3]] = Pi/3
      return Ok(div2(const_expr("Pi"), Expr::Integer(3)));
    }
    if (val + sqrt3).abs() < eps {
      // ArcTan[-Sqrt[3]] = -Pi/3
      return Ok(times(vec![
        call("Rational", vec![Expr::Integer(-1), Expr::Integer(3)]),
        const_expr("Pi"),
      ]));
    }
    let inv_sqrt3 = 1.0 / sqrt3;
    if (val - inv_sqrt3).abs() < eps {
      // ArcTan[1/Sqrt[3]] = Pi/6
      return Ok(div2(const_expr("Pi"), Expr::Integer(6)));
    }
    if (val + inv_sqrt3).abs() < eps {
      // ArcTan[-1/Sqrt[3]] = -Pi/6
      return Ok(times(vec![
        call("Rational", vec![Expr::Integer(-1), Expr::Integer(6)]),
        const_expr("Pi"),
      ]));
    }
    // Twelfth-angle values (inverse of Tan[Pi/12] = 2 - Sqrt[3] and
    // Tan[5 Pi/12] = 2 + Sqrt[3]). `k_over_12_pi(k)` builds k*Pi/12.
    let k_over_12_pi = |k: i128| -> Expr {
      if k == 1 {
        div2(const_expr("Pi"), Expr::Integer(12))
      } else {
        times(vec![
          call("Rational", vec![Expr::Integer(k), Expr::Integer(12)]),
          const_expr("Pi"),
        ])
      }
    };
    // The tenths: `Tan[Pi/5] = Sqrt[5 - 2 Sqrt[5]]` and its relatives.
    if !contains_inexact_real(&args[0]) {
      let root = 5.0_f64.sqrt();
      let tenths = [
        ((1.0 - 2.0 / root).sqrt(), 1),
        ((5.0 - 2.0 * root).sqrt(), 2),
        ((1.0 + 2.0 / root).sqrt(), 3),
        ((5.0 + 2.0 * root).sqrt(), 4),
      ];
      if let Some((_, k)) = tenths
        .into_iter()
        .find(|(value, _)| (val.abs() - value).abs() < eps)
      {
        return evaluate_angle_fraction(if val < 0.0 { -k } else { k }, 10);
      }
    }
    let two_minus = 2.0 - sqrt3;
    let two_plus = 2.0 + sqrt3;
    if (val - two_minus).abs() < eps {
      return Ok(k_over_12_pi(1)); // ArcTan[2 - Sqrt[3]] = Pi/12
    }
    if (val + two_minus).abs() < eps {
      return Ok(k_over_12_pi(-1)); // ArcTan[-(2 - Sqrt[3])] = -Pi/12
    }
    if (val - two_plus).abs() < eps {
      return Ok(k_over_12_pi(5)); // ArcTan[2 + Sqrt[3]] = 5 Pi/12
    }
    if (val + two_plus).abs() < eps {
      return Ok(k_over_12_pi(-5)); // ArcTan[-(2 + Sqrt[3])] = -5 Pi/12
    }
  }

  Ok(unevaluated("ArcTan", args))
}

/// Machine `ArcTan[x, y]`. Wolfram has no negative zero, so `-0.` is `0.`
/// here: IEEE `atan2` would put `ArcTan[-1., -0.]` at `-Pi`, across the
/// branch cut.
pub(crate) fn arctan2_f64(x: f64, y: f64) -> f64 {
  (y + 0.0).atan2(x + 0.0)
}

/// ArcTan[x, y] - Two-argument arctangent (atan2)
/// Returns the angle in radians of the point (x, y).
/// ArcTan[x, y] = ArcTan[y/x] with quadrant adjustment.
pub fn arctan2_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ArcTan expects exactly 2 arguments".into(),
    ));
  }
  let x = &args[0];
  let y = &args[1];

  // If either argument is an inexact machine real, ArcTan[x, y] is computed
  // numerically (atan2), matching wolframscript: ArcTan[0, 2.] is 1.5707…
  // (not Pi/2) and ArcTan[0, 0.] is 0. (not Indeterminate).
  fn has_real(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(_, _) => true,
      Expr::BinaryOp { left, right, .. } => has_real(left) || has_real(right),
      Expr::UnaryOp { operand, .. } => has_real(operand),
      Expr::FunctionCall { args, .. } => args.iter().any(has_real),
      _ => false,
    }
  }
  if (has_real(x) || has_real(y))
    && let (Some(fx), Some(fy)) = (try_eval_to_f64(x), try_eval_to_f64(y))
  {
    return Ok(Expr::Real(arctan2_f64(fx, fy)));
  }
  // A machine complex argument: ArcTan[x, y] = -I Log[(x + I y)/Sqrt[x^2 + y^2]].
  if (machine_complex_parts(x).is_some()
    || machine_complex_parts(y).is_some()
    || has_real(x)
    || has_real(y))
    && let (Some((xr, xi)), Some((yr, yi))) =
      (try_extract_complex_float(x), try_extract_complex_float(y))
  {
    let (zr, zi) = (xr - yi, xi + yr);
    let (wr, wi) = (
      xr * xr - xi * xi + yr * yr - yi * yi,
      2.0 * (xr * xi + yr * yi),
    );
    // Principal square root of w.
    let modulus = wr.hypot(wi);
    let sr = f64::midpoint(modulus, wr).sqrt();
    let si = ((modulus - wr) / 2.0).sqrt().copysign(wi);
    let denominator = sr * sr + si * si;
    let (qr, qi) = (
      (zr * sr + zi * si) / denominator,
      (zi * sr - zr * si) / denominator,
    );
    return Ok(machine_complex_result(qi.atan2(qr), -qr.hypot(qi).ln()));
  }

  // ArcTan[0, 0] = Indeterminate, with the ArcTan::indet message (matching
  // wolframscript). The inexact case ArcTan[0., 0.] above returns 0. instead.
  if matches!((x, y), (Expr::Integer(0), Expr::Integer(0))) {
    crate::emit_message(
      "ArcTan::indet: Indeterminate expression ArcTan[0, 0] encountered.",
    );
    return Ok(id_expr("Indeterminate"));
  }

  // Helper to build rational * Pi
  let rational_pi = |num: i128, den: i128| -> Expr {
    if den == 1 {
      if num == 1 {
        const_expr("Pi")
      } else {
        times2(Expr::Integer(num), const_expr("Pi"))
      }
    } else {
      times2(
        call("Rational", vec![Expr::Integer(num), Expr::Integer(den)]),
        const_expr("Pi"),
      )
    }
  };

  // Exact special values for common angles — nicer closed forms than the
  // general ArcTan[y/x] reduction below.
  if let (Some(xn), Some(yn)) = (expr_to_i128(x), expr_to_i128(y)) {
    let special = match (xn, yn) {
      (_, 0) if xn > 0 => Some(Expr::Integer(0)), // ArcTan[+x, 0] = 0
      (_, 0) if xn < 0 => Some(rational_pi(1, 1)), // ArcTan[-x, 0] = Pi
      (0, _) if yn > 0 => Some(rational_pi(1, 2)), // ArcTan[0, +y] = Pi/2
      (0, _) if yn < 0 => Some(rational_pi(-1, 2)), // ArcTan[0, -y] = -Pi/2
      _ if xn > 0 && yn == xn => Some(rational_pi(1, 4)), // Pi/4
      _ if xn > 0 && yn == -xn => Some(rational_pi(-1, 4)), // -Pi/4
      _ if xn < 0 && yn == -xn => Some(rational_pi(3, 4)), // 3*Pi/4
      _ if xn < 0 && yn == xn => Some(rational_pi(-3, 4)), // -3*Pi/4
      _ => None,
    };
    if let Some(v) = special {
      return Ok(v);
    }
  }

  // General numeric reduction: ArcTan[x, y] = ArcTan[y/x] adjusted by the
  // quadrant of (x, y). Wolfram keeps the single-argument ArcTan[y/x] even
  // when it does not simplify further, e.g. ArcTan[3, 4] = ArcTan[4/3] and
  // ArcTan[-3, 4] = Pi - ArcTan[4/3].
  if let (Some(xf), Some(yf)) = (try_eval_to_f64(x), try_eval_to_f64(y)) {
    if xf == 0.0 {
      return Ok(if yf > 0.0 {
        rational_pi(1, 2)
      } else if yf < 0.0 {
        rational_pi(-1, 2)
      } else {
        id_expr("Indeterminate")
      });
    }
    let y_over_x = crate::evaluator::evaluate_function_call_ast(
      "Divide",
      &[y.clone(), x.clone()],
    )?;
    let at =
      crate::evaluator::evaluate_function_call_ast("ArcTan", &[y_over_x])?;
    if xf > 0.0 {
      return Ok(at);
    }
    // x < 0: shift by +Pi (y >= 0) or -Pi (y < 0).
    let pi_term = if yf >= 0.0 {
      const_expr("Pi")
    } else {
      times2(Expr::Integer(-1), const_expr("Pi"))
    };
    return crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[pi_term, at],
    );
  }

  // Return unevaluated for symbolic args
  Ok(unevaluated("ArcTan", args))
}

/// Try to split an expression into real part and exact imaginary coefficient.
/// Returns Some((real_part_expr, (im_num, im_den))) if the expression
/// has the form `real_part + (im_num/im_den)*I` where the imaginary
/// coefficient is exact (integer or rational).
/// This is more general than try_extract_complex_exact since real_part
/// can be any expression (e.g., Pi, Pi/6, symbolic).
fn try_split_real_imag(expr: &Expr) -> Option<(Expr, (i128, i128))> {
  // Helper: check if expr is purely I*rational (no real part)
  fn as_imag_only(e: &Expr) -> Option<(i128, i128)> {
    match e {
      Expr::Identifier(name) if name == "I" => Some((1, 1)),
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        let (n, d) = as_imag_only(operand)?;
        Some((-n, d))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        if matches!(&**right, Expr::Identifier(s) if s == "I")
          && let Some((n, d)) = expr_to_rational(left)
        {
          return Some((n, d));
        }
        if matches!(&**left, Expr::Identifier(s) if s == "I")
          && let Some((n, d)) = expr_to_rational(right)
        {
          return Some((n, d));
        }
        None
      }
      Expr::FunctionCall { name, args }
        if name == "Times" && args.len() >= 2 =>
      {
        // Check if I is one of the args
        let mut i_idx = None;
        for (idx, arg) in args.iter().enumerate() {
          if matches!(arg, Expr::Identifier(s) if s == "I") {
            i_idx = Some(idx);
            break;
          }
        }
        let i_idx = i_idx?;
        // Remaining args should form a rational
        let remaining: Vec<&Expr> = args
          .iter()
          .enumerate()
          .filter(|(i, _)| *i != i_idx)
          .map(|(_, a)| a)
          .collect();
        if remaining.len() == 1
          && let Some((n, d)) = expr_to_rational(remaining[0])
        {
          return Some((n, d));
        }
        None
      }
      _ => None,
    }
  }

  // Pure imaginary
  if let Some(im) = as_imag_only(expr) {
    return Some((Expr::Integer(0), im));
  }

  // a + b*I or a - b*I
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      if let Some(im) = as_imag_only(right) {
        return Some((*left.clone(), im));
      }
      if let Some(im) = as_imag_only(left) {
        return Some((*right.clone(), im));
      }
      None
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      if let Some((n, d)) = as_imag_only(right) {
        return Some((*left.clone(), (-n, d)));
      }
      None
    }
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      // Check if one of the args is purely imaginary
      for (idx, arg) in args.iter().enumerate() {
        if let Some(im) = as_imag_only(arg) {
          let remaining: Vec<Expr> = args
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != idx)
            .map(|(_, a)| a.clone())
            .collect();
          let real_part = if remaining.len() == 1 {
            remaining.into_iter().next().unwrap()
          } else {
            plus(remaining)
          };
          return Some((real_part, im));
        }
      }
      None
    }
    _ => None,
  }
}

// ─── Hyperbolic Trig Functions ────────────────────────────────────

/// Try to extract a "negated" form of an expression.
/// Returns Some(positive_expr) if the expression looks negative
/// (negative integer, negative rational, unary minus, Times[-1, x]).
pub(crate) fn try_extract_negated(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-n)),
    Expr::Real(f) if *f < 0.0 => Some(Expr::Real(-f)),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some((**operand).clone()),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        if *n < 0 {
          Some(make_rational(n.abs(), *d))
        } else {
          None
        }
      } else {
        None
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if let Some(negated) = try_extract_negated(left) {
        if matches!(&negated, Expr::Integer(1)) {
          Some((**right).clone())
        } else {
          Some(times2(negated, *right.clone()))
        }
      } else {
        None
      }
    }
    // Handle evaluated Times[-1, x, ...] function call form
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      if let Some(negated_first) = try_extract_negated(&args[0]) {
        if args.len() == 1 {
          return Some(negated_first);
        }
        if matches!(&negated_first, Expr::Integer(1)) {
          if args.len() == 2 {
            return Some(args[1].clone());
          }
          return Some(unevaluated("Times", &args[1..]));
        }
        let mut new_args = vec![negated_first];
        new_args.extend_from_slice(&args[1..]);
        Some(times(new_args))
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Sinh[x] - Hyperbolic sine
/// Hyperbolic functions of a natural logarithm reduce to rational
/// functions of the logarithm's argument, since `Log[u]` makes
/// `E^Log[u] = u`. wolframscript:
///   Sinh[Log[u]] = (u^2 - 1)/(2 u)   Cosh[Log[u]] = (u^2 + 1)/(2 u)
///   Tanh[Log[u]] = (u^2 - 1)/(u^2 + 1)  Coth[Log[u]] = (u^2 + 1)/(u^2 - 1)
///   Sech[Log[u]] = (2 u)/(u^2 + 1)      Csch[Log[u]] = (2 u)/(u^2 - 1)
/// Only a bare single-argument `Log[u]` triggers this (matching
/// wolframscript, which leaves e.g. `Sinh[2 Log[2]]` unevaluated).
/// Returns the evaluated rational form, or `None` when the argument is
/// not a single-argument `Log`.
fn hyperbolic_of_log(
  name: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  use BinaryOperator as B;
  let u = match arg {
    Expr::FunctionCall { name: n, args } if n == "Log" && args.len() == 1 => {
      &args[0]
    }
    _ => return None,
  };
  // When `u` is a power of a number with a non-integer exponent (e.g. Sqrt[2] =
  // 2^(1/2)), wolframscript first rewrites Log[u] = exponent*Log[base]
  // (so Sinh[Log[Sqrt[2]]] stays as Sinh[Log[2]/2]). Woxi does not perform
  // that Log-of-power extraction, so firing here would yield a value-correct
  // but differently-shaped result; leave such arguments unevaluated instead.
  let exponent = match u {
    Expr::BinaryOp {
      op: B::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    Expr::FunctionCall { name: n, args } if n == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    _ => None,
  };
  if let Some((base, exponent)) = exponent
    && !matches!(exponent, Expr::Integer(_))
    && crate::functions::predicate_ast::is_numeric_q(base)
  {
    return None;
  }
  let u2 = pow2(u.clone(), Expr::Integer(2));
  let u2_minus_1 = minus2(u2.clone(), Expr::Integer(1));
  let u2_plus_1 = plus2(u2, Expr::Integer(1));
  let two_u = times2(Expr::Integer(2), u.clone());
  let result = match name {
    "Sinh" => div2(u2_minus_1, two_u),
    "Cosh" => div2(u2_plus_1, two_u),
    "Tanh" => div2(u2_minus_1, u2_plus_1),
    "Coth" => div2(u2_plus_1, u2_minus_1),
    "Sech" => div2(two_u, u2_plus_1),
    "Csch" => div2(two_u, u2_minus_1),
    _ => return None,
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&result))
}

/// Special values of the six hyperbolic functions at (Complex)Infinity.
/// Handles positive real `Infinity` and `ComplexInfinity`; `-Infinity` flows
/// through each function's own odd/even reflection arm (e.g. `Tanh[-Infinity]`
/// → `-Tanh[Infinity]` → `-1`).
fn hyperbolic_at_infinity(name: &str, arg: &Expr) -> Option<Expr> {
  // Along the imaginary axis the functions are circular ones.
  if let Some((re, _)) = direction_of_infinity(arg) {
    if re != 0.0 {
      return matches!(name, "Sinh" | "Cosh")
        .then(|| id_expr("ComplexInfinity"));
    }
    let circular = match name {
      "Sinh" => "Sin",
      "Cosh" => "Cos",
      "Tanh" => "Tan",
      "Sech" => "Sec",
      _ => return None,
    };
    let range = circular_at_infinity(circular, &id_expr("Infinity"))?.ok()?;
    let value = if matches!(name, "Sinh" | "Tanh") {
      times2(id_expr("I"), range)
    } else {
      range
    };
    return crate::evaluator::evaluate_expr_to_expr(&value).ok();
  }
  let Expr::Identifier(id) = arg else {
    return None;
  };
  match id.as_str() {
    "Infinity" => match name {
      "Sinh" | "Cosh" => Some(id_expr("Infinity")),
      "Tanh" | "Coth" => Some(Expr::Integer(1)),
      "Sech" | "Csch" => Some(Expr::Integer(0)),
      _ => None,
    },
    "ComplexInfinity" => Some(id_expr("Indeterminate")),
    _ => None,
  }
}

/// The direction of a `DirectedInfinity[z]` off the real axis.
fn direction_of_infinity(arg: &Expr) -> Option<(f64, f64)> {
  match arg {
    Expr::FunctionCall { name, args }
      if name == "DirectedInfinity" && args.len() == 1 =>
    {
      try_extract_complex_float(&args[0]).filter(|(_, im)| *im != 0.0)
    }
    _ => None,
  }
}

/// Special values of the six circular trig functions at real ±Infinity.
/// As `x → ±∞` along the real axis the value oscillates without limit, so
/// wolframscript returns the range as an `Interval`:
///   Sin, Cos → Interval[{-1, 1}]
///   Tan, Cot → Interval[{-Infinity, Infinity}]
///   Sec, Csc → Interval[{-Infinity, -1}, {1, Infinity}]
/// Every result is symmetric about 0, so `Infinity` and `-Infinity`
/// (`Times[-1, Infinity]`) map to the same interval. `ComplexInfinity` is left
/// for the caller (it yields Indeterminate).
fn circular_at_infinity(
  name: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  // Along the imaginary axis the functions are hyperbolic ones; in any other
  // direction off the real axis Sin and Cos have no direction either.
  if let Some((re, im)) = direction_of_infinity(arg) {
    let sign = Expr::Integer(if im > 0.0 { 1 } else { -1 });
    let imaginary = |sign: Expr| times2(sign, id_expr("I"));
    let result = match name {
      "Sin" | "Cos" if re != 0.0 => id_expr("ComplexInfinity"),
      "Sin" => call1("DirectedInfinity", imaginary(sign)),
      "Cos" => id_expr("Infinity"),
      "Tan" => imaginary(sign),
      "Cot" => neg(imaginary(sign)),
      _ => Expr::Integer(0),
    };
    return Some(crate::evaluator::evaluate_expr_to_expr(&result));
  }
  let is_real_infinity = matches!(arg, Expr::Identifier(id) if id == "Infinity")
    || matches!(
      try_extract_negated(arg),
      Some(Expr::Identifier(ref id)) if id == "Infinity"
    );
  if !is_real_infinity {
    return None;
  }
  let inf = || id_expr("Infinity");
  let neg_inf = || times2(Expr::Integer(-1), id_expr("Infinity"));
  let span = |lo: Expr, hi: Expr| Expr::List(vec![lo, hi].into());
  let interval = |spans: Vec<Expr>| call("Interval", spans);
  let result = match name {
    "Sin" | "Cos" => interval(vec![span(Expr::Integer(-1), Expr::Integer(1))]),
    "Tan" | "Cot" => interval(vec![span(neg_inf(), inf())]),
    "Sec" | "Csc" => interval(vec![
      span(neg_inf(), Expr::Integer(-1)),
      span(Expr::Integer(1), inf()),
    ]),
    _ => return None,
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&result))
}

fn try_extract_hyperbolic_negated(expr: &Expr) -> Option<Expr> {
  if let Some(positive) = try_extract_negated(expr) {
    return Some(positive);
  }
  let mut terms = Vec::new();
  collect_plus_terms(expr, &mut terms);
  if terms.len() > 1
    && term_is_negative(&terms[0])
    && !negation_leads_negative(&terms)
  {
    Some(plus(terms.into_iter().map(negate_expr).collect()))
  } else {
    None
  }
}

pub fn sinh_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Sinh expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Sinh", &args[0]) {
    return r;
  }
  if let Some(r) = hyperbolic_rational_pi_shift("Sinh", &args[0]) {
    return r;
  }
  // Sinh is monotonic increasing on ℝ: map over interval spans.
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("Sinh", &args[0])
  {
    return Ok(r);
  }
  // Sinh[ArcSinh[x]] = x
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcSinh"
    && ia.len() == 1
  {
    return Ok(ia[0].clone());
  }
  // Sinh of an inverse hyperbolic function → algebraic form.
  if let Some(r) = hyperbolic_of_inverse("Sinh", &args[0]) {
    return Ok(r);
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  if let Some(r) = hyperbolic_at_infinity("Sinh", &args[0]) {
    return Ok(r);
  }
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Real(f) => {
      if let Some(r) = hyperbolic_machine_overflow(*f, true) {
        return r;
      }
      return Ok(Expr::Real(f.sinh()));
    }
    _ => {}
  }
  // Complex float: sinh(a+bi) = sinh(a)*cos(b) + i*cosh(a)*sin(b)
  if contains_float(&args[0])
    && let Some((re, im)) = machine_complex_parts(&args[0])
  {
    let sinh_re = re.sinh() * im.cos();
    let cosh_re = re.cosh() * im.sin();
    return build_complex_float_result(sinh_re, cosh_re);
  }
  // Sinh[Log[u]] = (u^2 - 1)/(2 u)
  if let Some(res) = hyperbolic_of_log("Sinh", &args[0]) {
    return res;
  }
  // Odd function: Sinh[-x] → -Sinh[x]
  if let Some(pos) = try_extract_hyperbolic_negated(&args[0]) {
    let inner = crate::evaluator::evaluate_function_call_ast("Sinh", &[pos])?;
    return Ok(negate_expr(inner));
  }
  Ok(unevaluated("Sinh", args))
}

/// `Sinh[x]` (`odd`) or `Cosh[x]` of a machine real past the machine
/// range: `±Exp[Abs[x]]/2`, an arbitrary-precision number like the `Exp` it
/// is (`Cosh[750.]` is `2.6292…*^325`), instead of `Infinity`.
fn hyperbolic_machine_overflow(
  x: f64,
  odd: bool,
) -> Option<Result<Expr, InterpreterError>> {
  if x.cosh().is_finite() {
    return None;
  }
  let Ok(half_exp @ Expr::BigFloat(..)) = exp_ast(&[Expr::Real(x.abs())])
  else {
    return None;
  };
  let sign = if odd && x < 0.0 { -1 } else { 1 };
  Some(crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[
      Expr::FunctionCall {
        name: "Rational".to_string(),
        args: vec![Expr::Integer(sign), Expr::Integer(2)].into(),
      },
      half_exp,
    ],
  ))
}

/// Cosh[x] - Hyperbolic cosine
pub fn cosh_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Cosh expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Cosh", &args[0]) {
    return r;
  }
  if let Some(r) = hyperbolic_rational_pi_shift("Cosh", &args[0]) {
    return r;
  }
  // Cosh[Interval[...]] — U-shaped (even, minimum Cosh[0] = 1 at the origin),
  // so a span containing 0 bottoms out at 1; otherwise it is monotonic.
  if let Some(r) = crate::functions::interval_ast::cosh_interval(&args[0]) {
    return Ok(r);
  }
  // Cosh[ArcCosh[x]] = x
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcCosh"
    && ia.len() == 1
  {
    return Ok(ia[0].clone());
  }
  // Cosh of an inverse hyperbolic function → algebraic form.
  if let Some(r) = hyperbolic_of_inverse("Cosh", &args[0]) {
    return Ok(r);
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  if let Some(r) = hyperbolic_at_infinity("Cosh", &args[0]) {
    return Ok(r);
  }
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(1)),
    Expr::Real(f) => {
      if let Some(r) = hyperbolic_machine_overflow(*f, false) {
        return r;
      }
      return Ok(Expr::Real(f.cosh()));
    }
    _ => {}
  }
  // Complex float: cosh(a+bi) = cosh(a)*cos(b) + i*sinh(a)*sin(b)
  if contains_float(&args[0])
    && let Some((re, im)) = machine_complex_parts(&args[0])
  {
    let cosh_re = re.cosh() * im.cos();
    let sinh_re = re.sinh() * im.sin();
    return build_complex_float_result(cosh_re, sinh_re);
  }
  // Cosh[Log[u]] = (u^2 + 1)/(2 u)
  if let Some(res) = hyperbolic_of_log("Cosh", &args[0]) {
    return res;
  }
  // Even function: Cosh[-x] → Cosh[x]
  if let Some(pos) = try_extract_hyperbolic_negated(&args[0]) {
    return crate::evaluator::evaluate_function_call_ast("Cosh", &[pos]);
  }
  Ok(unevaluated("Cosh", args))
}

/// Tanh[x] - Hyperbolic tangent
pub fn tanh_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Tanh expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Tanh", &args[0]) {
    return r;
  }
  if let Some(r) = hyperbolic_rational_pi_shift("Tanh", &args[0]) {
    return r;
  }
  // Tanh is monotonic increasing on ℝ: map over interval spans.
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("Tanh", &args[0])
  {
    return Ok(r);
  }
  // Tanh[ArcTanh[x]] = x
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcTanh"
    && ia.len() == 1
  {
    return Ok(ia[0].clone());
  }
  // Tanh of an inverse hyperbolic function → algebraic form.
  if let Some(r) = hyperbolic_of_inverse("Tanh", &args[0]) {
    return Ok(r);
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  if let Some(r) = hyperbolic_at_infinity("Tanh", &args[0]) {
    return Ok(r);
  }
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Real(f) => return Ok(Expr::Real(f.tanh())),
    _ => {}
  }
  if let Some(r) = complex_float_trig("Tanh", &args[0]) {
    return r;
  }
  // Tanh[Log[u]] = (u^2 - 1)/(u^2 + 1)
  if let Some(res) = hyperbolic_of_log("Tanh", &args[0]) {
    return res;
  }
  // Odd function: Tanh[-x] → -Tanh[x]
  if let Some(pos) = try_extract_hyperbolic_negated(&args[0]) {
    let inner = crate::evaluator::evaluate_function_call_ast("Tanh", &[pos])?;
    return Ok(negate_expr(inner));
  }
  Ok(unevaluated("Tanh", args))
}

/// Coth[x] - Hyperbolic cotangent
pub fn coth_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Coth expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Coth", &args[0]) {
    return r;
  }
  if let Some(r) = hyperbolic_rational_pi_shift("Coth", &args[0]) {
    return r;
  }
  // Coth[Interval[...]] — range over each span (single pole at 0, decreasing).
  if let Some(r) =
    crate::functions::interval_ast::coth_csch_interval("Coth", &args[0])
  {
    return Ok(r);
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  if let Some(r) = hyperbolic_at_infinity("Coth", &args[0]) {
    return Ok(r);
  }
  // Coth[ArcCoth[x]] = x (inverse function identity)
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcCoth"
    && ia.len() == 1
  {
    return Ok(ia[0].clone());
  }
  match &args[0] {
    Expr::Integer(0) => {
      return Ok(id_expr("ComplexInfinity"));
    }
    Expr::Real(f) => {
      let t = f.tanh();
      if t == 0.0 {
        return Ok(id_expr("ComplexInfinity"));
      }
      return Ok(Expr::Real(1.0 / t));
    }
    _ => {}
  }
  if let Some(r) = complex_float_trig("Coth", &args[0]) {
    return r;
  }
  // Coth[Log[u]] = (u^2 + 1)/(u^2 - 1)
  if let Some(res) = hyperbolic_of_log("Coth", &args[0]) {
    return res;
  }
  // Odd function: Coth[-x] → -Coth[x]
  if let Some(pos) = try_extract_hyperbolic_negated(&args[0]) {
    let inner = crate::evaluator::evaluate_function_call_ast("Coth", &[pos])?;
    return Ok(negate_expr(inner));
  }
  Ok(unevaluated("Coth", args))
}

/// Sech[x] - Hyperbolic secant
pub fn sech_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Sech expects 1 argument".into(),
    ));
  }
  if let Some(r) = argument_reduction("Sech", &args[0]) {
    return r;
  }
  if let Some(r) = hyperbolic_rational_pi_shift("Sech", &args[0]) {
    return r;
  }
  // Sech[Interval[...]] — even, max 1 at 0, no poles.
  if let Some(r) = crate::functions::interval_ast::sech_interval(&args[0]) {
    return Ok(r);
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  if let Some(r) = hyperbolic_at_infinity("Sech", &args[0]) {
    return Ok(r);
  }
  // Sech[ArcSech[x]] = x (inverse function identity)
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcSech"
    && ia.len() == 1
  {
    return Ok(ia[0].clone());
  }
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(1)),
    Expr::Real(f) => {
      let value = 1.0 / f.cosh();
      if value == 0.0 {
        emit_machine_underflow(&unevaluated("Sech", args));
      }
      return Ok(Expr::Real(value));
    }
    _ => {}
  }
  if let Some(r) = complex_float_trig("Sech", &args[0]) {
    return r;
  }
  // Sech[Log[u]] = (2 u)/(u^2 + 1)
  if let Some(res) = hyperbolic_of_log("Sech", &args[0]) {
    return res;
  }
  // Even function: Sech[-x] → Sech[x]
  if let Some(pos) = try_extract_hyperbolic_negated(&args[0]) {
    return crate::evaluator::evaluate_function_call_ast("Sech", &[pos]);
  }
  Ok(unevaluated("Sech", args))
}

/// Csch[x] - Hyperbolic cosecant
pub fn csch_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Csch expects 1 argument".into(),
    ));
  }
  // Csch[0] = ComplexInfinity (Sinh[0] = 0, so 1/Sinh[0] diverges).
  if matches!(&args[0], Expr::Integer(0)) {
    return Ok(id_expr("ComplexInfinity"));
  }
  if let Some(r) = argument_reduction("Csch", &args[0]) {
    return r;
  }
  if let Some(r) = hyperbolic_rational_pi_shift("Csch", &args[0]) {
    return r;
  }
  // Csch[Interval[...]] — range over each span (single pole at 0, decreasing).
  if let Some(r) =
    crate::functions::interval_ast::coth_csch_interval("Csch", &args[0])
  {
    return Ok(r);
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  if let Some(r) = hyperbolic_at_infinity("Csch", &args[0]) {
    return Ok(r);
  }
  // Csch[ArcCsch[x]] = x (inverse function identity)
  if let Expr::FunctionCall { name, args: ia } = &args[0]
    && name == "ArcCsch"
    && ia.len() == 1
  {
    return Ok(ia[0].clone());
  }
  if let Expr::Real(f) = &args[0] {
    let s = f.sinh();
    if s == 0.0 {
      // Csch has a pole at 0 (Sinh[0] = 0): Csch[0.] = ComplexInfinity, like
      // the exact Csch[0], rather than raising an error.
      return Ok(id_expr("ComplexInfinity"));
    }
    let value = 1.0 / s;
    if value == 0.0 {
      emit_machine_underflow(&unevaluated("Csch", args));
      return Ok(Expr::Real(0.0));
    }
    return Ok(Expr::Real(value));
  }
  if let Some(r) = complex_float_trig("Csch", &args[0]) {
    return r;
  }
  // Csch[Log[u]] = (2 u)/(u^2 - 1)
  if let Some(res) = hyperbolic_of_log("Csch", &args[0]) {
    return res;
  }
  // Odd function: Csch[-x] → -Csch[x]
  if let Some(pos) = try_extract_hyperbolic_negated(&args[0]) {
    let inner = crate::evaluator::evaluate_function_call_ast("Csch", &[pos])?;
    return Ok(negate_expr(inner));
  }
  Ok(unevaluated("Csch", args))
}

/// ArcSinh[x] - Inverse hyperbolic sine
pub fn arcsinh_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcSinh expects 1 argument".into(),
    ));
  }
  if let Some(r) = imaginary_inverse_reduction("ArcSinh", &args[0]) {
    return r;
  }
  if let Some(folded) = fold_inverse_of_hyperbolic("ArcSinh", &args[0]) {
    return Ok(folded);
  }
  if let Some(r) = try_complex_inverse_trig("ArcSinh", &args[0]) {
    return r;
  }
  // ArcSinh is monotonic increasing on ℝ: map over interval spans.
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("ArcSinh", &args[0])
  {
    return Ok(r);
  }
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Real(f) => return Ok(Expr::Real(f.asinh())),
    // ArcSinh is odd and unbounded: ArcSinh[±Infinity] = ±Infinity. An
    // undirected ComplexInfinity maps to ComplexInfinity.
    Expr::Identifier(s) if s == "Infinity" => {
      return Ok(id_expr("Infinity"));
    }
    Expr::Identifier(s) if s == "ComplexInfinity" => {
      return Ok(id_expr("ComplexInfinity"));
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "Infinity") => {
      return Ok(neg1(id_expr("Infinity")));
    }
    _ => {}
  }
  // Odd function: ArcSinh[-x] → -ArcSinh[x] (negative integers, rationals, and
  // negated symbolic arguments; reals are handled numerically above).
  if let Some(neg) = try_extract_negated(&args[0]) {
    let inner =
      crate::evaluator::evaluate_function_call_ast("ArcSinh", &[neg])?;
    return Ok(negate_expr(inner));
  }
  Ok(unevaluated("ArcSinh", args))
}

/// ArcCosh[x] - Inverse hyperbolic cosine
pub fn arccosh_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcCosh expects 1 argument".into(),
    ));
  }
  if let Some(folded) = fold_inverse_of_hyperbolic("ArcCosh", &args[0]) {
    return Ok(folded);
  }
  if let Some(r) = try_complex_inverse_trig("ArcCosh", &args[0]) {
    return r;
  }
  // ArcCosh is monotonic increasing on [1, ∞): map over interval spans.
  // (Out-of-domain endpoints give complex images and leave it unevaluated.)
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("ArcCosh", &args[0])
  {
    return Ok(r);
  }
  // On the real unit interval ArcCosh[x] = I ArcCos[x]. Reuse the shared
  // exact-angle reductions rather than maintaining another table.
  if !contains_inexact_real(&args[0])
    && crate::functions::predicate_ast::is_numeric_q(&args[0])
  {
    let angle = arccos_ast(args)?;
    if let Some((numerator, denominator)) = try_symbolic_pi_fraction(&angle)
      && numerator >= 0
      && numerator <= denominator
    {
      return crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[id_expr("I"), angle],
      );
    }
  }
  match &args[0] {
    Expr::Integer(1) => return Ok(Expr::Integer(0)),
    Expr::Real(f) => {
      let x = *f;
      if x >= 1.0 {
        return Ok(Expr::Real(cr::acosh(x)));
      } else if x >= -1.0 {
        // ArcCosh[x] = Log[x + Sqrt[x + 1] Sqrt[x - 1]] is purely imaginary
        // for real x in [-1, 1]: the angle of `x + I Sqrt[1 - x^2]`. Taking
        // it as that angle (rather than `ArcCos[x]`, the same number in exact
        // arithmetic) gives the last digit wolframscript and the complex
        // argument `ArcCosh[Complex[x, 0.]]` give, e.g. `ArcSech[2.]`.
        return build_complex_float_result(0.0, arccosh_unit_angle(x));
      }
      // x < -1: ArcCosh[x] = ArcCosh[|x|] + I*Pi. (x.acos() would be NaN.)
      return build_complex_float_result(cr::acosh(-x), std::f64::consts::PI);
    }
    // ArcCosh[0``α] = (Pi/2 at α-digit accuracy) * I
    Expr::BigFloat(s, prec) if s == "0" => {
      let pi_half = crate::evaluator::evaluate_function_call_ast(
        "N",
        &[
          times(vec![
            call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
            const_expr("Pi"),
          ]),
          Expr::Real(*prec),
        ],
      )?;
      return crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[pi_half, id_expr("I")],
      );
    }
    // ArcCosh grows without bound in magnitude, so every infinite argument —
    // Infinity, -Infinity, and the undirected ComplexInfinity — maps to
    // Infinity (matching wolframscript).
    Expr::Identifier(s) if s == "Infinity" || s == "ComplexInfinity" => {
      return Ok(id_expr("Infinity"));
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "Infinity") => {
      return Ok(id_expr("Infinity"));
    }
    _ => {}
  }
  Ok(unevaluated("ArcCosh", args))
}

/// ArcTanh[x] - Inverse hyperbolic tangent
/// ArcTanh[x + I y] at machine precision, accurate near the branch points
/// `±1` and near `0`:
///   Re = sign(x) (1/4) log1p(4 |x| / ((1 - |x|)^2 + y^2))
///   Im = (1/2) atan2(2 y, 1 - x^2 - y^2)
/// The real part is odd in `x`, so it is evaluated at `|x|`: for `x` near
/// `-1` the log1p argument would otherwise approach `-1` and lose all its
/// digits. `1 - x^2 - y^2` cancels near the unit circle, so it is summed
/// from exact (FMA-split) squares. ArcTan delegates here via
/// `ArcTan[z] = -I ArcTanh[I z]`.
pub(crate) fn arctanh_complex_f64(x: f64, y: f64) -> (f64, f64) {
  let ax = x.abs();
  let denom = (1.0 - ax) * (1.0 - ax) + y * y;
  let re = (0.25 * (4.0 * ax / denom).ln_1p()).copysign(x);
  let two_sum = |a: f64, b: f64| {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
  };
  let x2h = x * x;
  let x2l = x.mul_add(x, -x2h);
  let y2h = y * y;
  let y2l = y.mul_add(y, -y2h);
  let (sh, sl) = two_sum(1.0, -x2h);
  let (th, tl) = two_sum(sh, -y2h);
  let d = th + (((tl + sl) - x2l) - y2l);
  let im = 0.5 * (2.0 * y).atan2(d);
  (re, im)
}

pub fn arctanh_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcTanh expects 1 argument".into(),
    ));
  }
  if let Some(r) = on_real_axis_as_complex("ArcTanh", &args[0]) {
    return r;
  }
  if let Some(r) = imaginary_inverse_reduction("ArcTanh", &args[0]) {
    return r;
  }
  if let Some(folded) = fold_inverse_of_hyperbolic("ArcTanh", &args[0]) {
    return Ok(folded);
  }
  // ArcTanh is monotonic increasing on (-1, 1): map over interval spans.
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("ArcTanh", &args[0])
  {
    return Ok(r);
  }
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Integer(1) => return Ok(id_expr("Infinity")),
    Expr::Integer(-1) => {
      return Ok(neg1(id_expr("Infinity")));
    }
    // A complex infinity has no single limiting value.
    Expr::Identifier(s) if s == "ComplexInfinity" => {
      return Ok(id_expr("Indeterminate"));
    }
    Expr::Real(f) if f.abs() == 1.0 => return Ok(id_expr("Indeterminate")),
    Expr::Real(f) if f.abs() < 1.0 => return Ok(Expr::Real(cr::atanh(*f))),
    // Outside (-1, 1) the (inexact) real argument gives a complex result:
    // ArcTanh[x] = (1/2) Log|(1+x)/(1-x)| - sign(x)*Pi/2 I.
    Expr::Real(f) if f.abs() > 1.0 => {
      use std::f64::consts::PI;
      let x = *f;
      let re = 0.5 * ((1.0 + x).abs().ln() - (1.0 - x).abs().ln());
      return build_complex_float_result(re, -x.signum() * PI / 2.0);
    }
    _ => {}
  }
  // Complex float input. Only fire for inexact inputs — wolframscript keeps
  // purely exact arguments like ArcTanh[2 + I] symbolic.
  if contains_inexact_real(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im != 0.0
  {
    let (result_re, result_im) = arctanh_complex_f64(re, im);
    return Ok(plus(vec![
      Expr::Real(result_re),
      times(vec![Expr::Real(result_im), id_expr("I")]),
    ]));
  }
  // Odd function: ArcTanh[-x] → -ArcTanh[x] (negative integers/rationals and
  // negated symbolic arguments; reals are handled numerically above).
  if !matches!(&args[0], Expr::Real(_))
    && let Some(neg) = try_extract_negated(&args[0])
  {
    let inner =
      crate::evaluator::evaluate_function_call_ast("ArcTanh", &[neg])?;
    return Ok(negate_expr(inner));
  }
  Ok(unevaluated("ArcTanh", args))
}

/// ArcCoth[x] - Inverse hyperbolic cotangent
/// `inverse[z]` for a machine complex `z` (nonzero imaginary part) is
/// `forward[1/z]`: ArcCot[z] = ArcTan[1/z], ArcCoth[z] = ArcTanh[1/z],
/// ArcSech[z] = ArcCosh[1/z] and ArcCsch[z] = ArcSinh[1/z].
fn inexact_complex_via_reciprocal(
  forward: &str,
  z: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let (re, im) = inexact_complex_argument(z)?;
  if im == 0.0 {
    return None;
  }
  let norm = re * re + im * im;
  Some(
    crate::evaluator::evaluate_function_call_ast(
      "Complex",
      &[Expr::Real(re / norm), Expr::Real(-im / norm)],
    )
    .and_then(|w| crate::evaluator::evaluate_function_call_ast(forward, &[w])),
  )
}

/// `head[Complex[x, 0.]]` for a machine complex argument on the real axis:
/// the value at the real `x`, kept complex (`0.5493… + 0.*I`), as
/// wolframscript gives it. `Indeterminate` and `ComplexInfinity` stay.
fn on_real_axis_as_complex(
  head: &str,
  z: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if matches!(z, Expr::Real(_)) {
    return None;
  }
  let (re, im) = inexact_complex_argument(z)?;
  if im != 0.0 {
    return None;
  }
  Some(
    crate::evaluator::evaluate_function_call_ast(head, &[Expr::Real(re)])
      .and_then(|value| match value {
        Expr::Real(v) => build_complex_float_result(v, 0.0),
        other => Ok(other),
      }),
  )
}

/// `head[Complex[x, 0.]]` for a reciprocal inverse function `head` (whose
/// value is `forward[1/z]`) at a nonzero machine `x` on the real axis:
/// `forward[Complex[1/x, 0.]]`, as wolframscript computes it. Going
/// through the real `head[x]` instead lands on a different last bit
/// (`ArcSech[2. + 0.*I]` as `I*1.0471975511965979` rather than
/// `I*1.0471975511965976`), and one that varies with the platform's libm.
/// A zero `x` keeps the value at the real number.
fn on_real_axis_via_reciprocal(
  head: &str,
  forward: &str,
  z: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if matches!(z, Expr::Real(_)) {
    return None;
  }
  let (re, im) = inexact_complex_argument(z)?;
  if im != 0.0 {
    return None;
  }
  if re == 0.0 || !re.is_finite() {
    return on_real_axis_as_complex(head, z);
  }
  Some(
    crate::evaluator::evaluate_function_call_ast(
      "Complex",
      &[Expr::Real(1.0 / re), Expr::Real(0.0)],
    )
    .and_then(|w| crate::evaluator::evaluate_function_call_ast(forward, &[w])),
  )
}

pub fn arccoth_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcCoth expects 1 argument".into(),
    ));
  }
  if let Some(folded) = fold_inverse_of_hyperbolic("ArcCoth", &args[0]) {
    return Ok(folded);
  }
  if let Some(r) = on_real_axis_via_reciprocal("ArcCoth", "ArcTanh", &args[0]) {
    return r;
  }
  if let Some(r) = imaginary_inverse_reduction("ArcCoth", &args[0]) {
    return r;
  }
  if let Some(r) = inexact_complex_via_reciprocal("ArcTanh", &args[0]) {
    return r;
  }
  // ArcCoth[±Infinity] = 0.
  if matches!(&args[0], Expr::Identifier(s) if s == "Infinity")
    || is_neg_infinity(&args[0])
  {
    return Ok(Expr::Integer(0));
  }
  match &args[0] {
    Expr::Integer(0) => {
      // ArcCoth[0] = (I/2)*Pi
      return crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[
          call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
          id_expr("I"),
          const_expr("Pi"),
        ],
      );
    }
    Expr::Integer(1) => return Ok(id_expr("Infinity")),
    Expr::Integer(-1) => {
      return Ok(neg1(id_expr("Infinity")));
    }
    Expr::Real(f) => {
      // ArcCoth[x] = ArcTanh[1/x]
      // For |x| > 1: real result
      // For |x| < 1: complex result
      // For x == 0: I*Pi/2
      // For x == ±1: a singularity — Indeterminate.
      let x = *f;
      if x.abs() == 1.0 {
        return Ok(id_expr("Indeterminate"));
      }
      if x.abs() > 1.0 {
        // Through ArcTanh itself, so both give the same digits (the
        // platform's `atanh` can be an ulp off them).
        return crate::evaluator::evaluate_function_call_ast(
          "ArcTanh",
          &[Expr::Real(1.0 / x)],
        );
      } else if x == 0.0 {
        return crate::evaluator::evaluate_function_call_ast(
          "Complex",
          &[Expr::Real(0.0), Expr::Real(std::f64::consts::FRAC_PI_2)],
        );
      }
      // |x| <= 1 and x != 0: complex result
      // ArcCoth[x] = (1/2) * ln((x+1)/(x-1))
      // For |x| < 1: real part = (1/2)*ln(|(x+1)/(x-1)|), imag part = ±Pi/2
      let re = 0.5 * ((x + 1.0) / (x - 1.0)).abs().ln();
      let im = if x > 0.0 {
        -std::f64::consts::FRAC_PI_2
      } else {
        std::f64::consts::FRAC_PI_2
      };
      return crate::evaluator::evaluate_function_call_ast(
        "Complex",
        &[Expr::Real(re), Expr::Real(im)],
      );
    }
    // ArcCoth[0``α] = (Pi/2 at α-digit accuracy) * I
    Expr::BigFloat(s, prec) if s == "0" => {
      let pi_half = crate::evaluator::evaluate_function_call_ast(
        "N",
        &[
          times(vec![
            call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
            const_expr("Pi"),
          ]),
          Expr::Real(*prec),
        ],
      )?;
      return crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[pi_half, id_expr("I")],
      );
    }
    // Inside (-1, 1) ArcCoth[x] = ArcTanh[x] ∓ I Pi/2 (- for x > 0), at the
    // precision of x — as for machine numbers above.
    Expr::BigFloat(s, prec) => {
      if let Ok(x) = s.parse::<f64>()
        && x != 0.0
        && x.abs() < 1.0
      {
        let half_pi = crate::evaluator::evaluate_function_call_ast(
          "N",
          &[
            times(vec![
              call(
                "Rational",
                vec![
                  Expr::Integer(if x > 0.0 { -1 } else { 1 }),
                  Expr::Integer(2),
                ],
              ),
              const_expr("Pi"),
            ]),
            Expr::Real(*prec),
          ],
        )?;
        let arctanh = crate::evaluator::evaluate_function_call_ast(
          "ArcTanh",
          &[args[0].clone()],
        )?;
        return crate::evaluator::evaluate_function_call_ast(
          "Plus",
          &[arctanh, times(vec![half_pi, id_expr("I")])],
        );
      }
    }
    _ => {}
  }
  // Odd function: ArcCoth[-x] = -ArcCoth[x] (exact negatives not handled
  // above, e.g. ArcCoth[-2] = -ArcCoth[2]).
  if let Some(neg) = try_extract_negated(&args[0]) {
    let inner =
      crate::evaluator::evaluate_function_call_ast("ArcCoth", &[neg])?;
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), inner],
    );
  }
  Ok(unevaluated("ArcCoth", args))
}

/// ArcSech[x] - Inverse hyperbolic secant
pub fn arcsech_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcSech expects 1 argument".into(),
    ));
  }
  if let Some(folded) = fold_inverse_of_hyperbolic("ArcSech", &args[0]) {
    return Ok(folded);
  }
  if let Some(r) = on_real_axis_via_reciprocal("ArcSech", "ArcCosh", &args[0]) {
    return r;
  }
  if let Some(r) = inexact_complex_via_reciprocal("ArcCosh", &args[0]) {
    return r;
  }
  if let Some((numerator, denominator)) = golden_arcsec(&args[0]) {
    return crate::evaluator::evaluate_expr_to_expr(&times2(
      id_expr("I"),
      angle_fraction(numerator, denominator),
    ));
  }
  // An exact number has the value of ArcCosh at its reciprocal, where that
  // has one.
  let infinite = is_neg_infinity(&args[0])
    || matches!(&args[0], Expr::Identifier(s) if s == "Infinity");
  if infinite
    || !matches!(&args[0], Expr::Integer(0))
      && !contains_inexact_real(&args[0])
      && crate::functions::predicate_ast::is_numeric_q(&args[0])
  {
    let reciprocal = crate::evaluator::evaluate_expr_to_expr(&call(
      "RootReduce",
      vec![pow2(args[0].clone(), Expr::Integer(-1))],
    ))?;
    let value = crate::evaluator::evaluate_function_call_ast(
      "ArcCosh",
      &[if infinite {
        Expr::Integer(0)
      } else {
        reciprocal
      }],
    )?;
    if !crate::functions::dsolve_tools::mentions_head(&value, "ArcCosh") {
      return Ok(value);
    }
  }
  match &args[0] {
    Expr::Identifier(s) if s == "ComplexInfinity" => {
      return Ok(id_expr("Indeterminate"));
    }
    Expr::Integer(0) => return Ok(id_expr("Infinity")),
    Expr::Integer(1) => return Ok(Expr::Integer(0)),
    Expr::Real(f) => {
      // ArcSech[x] = ArcCosh[1/x].
      let x = *f;
      if x == 0.0 {
        // 1/0. is indeterminate for an inexact zero (ArcSech[0] exact stays
        // Infinity, handled above).
        return Ok(id_expr("Indeterminate"));
      }
      if x > 0.0 && x <= 1.0 {
        return Ok(Expr::Real(cr::acosh(1.0 / x)));
      }
      // |x| > 1: 1/x lies in (-1, 1), where ArcCosh is purely imaginary,
      // I ArcCos[1/x] with the machine 1/x, as ArcCos computes it and as
      // wolframscript does: ArcSech[1.0000001] is
      // I 0.0004472135770144862 and ArcSech[1.3] I 0.6931599075767539,
      // not the accurate ArcTan[Sqrt[x^2 - 1]] (…661603, …538). The real
      // part is exactly 0. The angle is taken as `machine_arccos` takes it,
      // to wolframscript's last digit on every platform.
      let y = 1.0 / x;
      if y.abs() < 1.0 {
        return build_complex_float_result(0.0, machine_arccos(y));
      }
      // -1 <= x < 0: delegate for the complex result.
      return crate::evaluator::evaluate_function_call_ast(
        "ArcCosh",
        &[Expr::Real(y)],
      );
    }
    _ => {}
  }
  Ok(unevaluated("ArcSech", args))
}

pub fn arccot_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcCot expects 1 argument".into(),
    ));
  }
  if let Some(r) = on_real_axis_via_reciprocal("ArcCot", "ArcTan", &args[0]) {
    return r;
  }
  if let Some(r) = imaginary_inverse_reduction("ArcCot", &args[0]) {
    return r;
  }
  if let Some(r) = inexact_complex_via_reciprocal("ArcTan", &args[0]) {
    return r;
  }
  if let Some(folded) = fold_inverse_of_forward("ArcCot", &args[0]) {
    return Ok(folded);
  }
  let x = &args[0];
  let unevaluated = || Ok(unevaluated("ArcCot", args));

  // ArcCot[±Infinity] = 0; ArcCot[0] = Pi/2.
  if matches!(x, Expr::Identifier(s) if s == "Infinity") || is_neg_infinity(x) {
    return Ok(Expr::Integer(0));
  }
  if matches!(x, Expr::Integer(0)) {
    return Ok(pi_over_n(2));
  }
  // Only inexact arguments evaluate numerically; exact ones stay symbolic
  // unless they reduce to a closed form below (e.g. ArcCot[2] = ArcCot[2]).
  if let Expr::Real(f) = x {
    // 1/-0. is -Infinity, but ArcCot[-0.] is Pi/2 like ArcCot[0.].
    if *f == 0.0 {
      return Ok(Expr::Real(std::f64::consts::FRAC_PI_2));
    }
    return Ok(Expr::Real((1.0 / f).atan()));
  }
  // Odd function: ArcCot[-x] = -ArcCot[x].
  if let Some(neg) = try_extract_negated(x) {
    let inner = crate::evaluator::evaluate_function_call_ast("ArcCot", &[neg])?;
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), inner],
    );
  }
  // For positive exact x, ArcCot[x] = ArcTan[1/x]; keep that only when it
  // reduces to a closed form (Pi/4, Pi/6, …). Otherwise stay ArcCot[x],
  // matching Wolfram (which keeps ArcCot[2], not ArcTan[1/2]).
  if matches!(try_eval_to_f64(x), Some(v) if v > 0.0) {
    let recip = crate::evaluator::evaluate_function_call_ast(
      "Divide",
      &[Expr::Integer(1), x.clone()],
    )?;
    let at = crate::evaluator::evaluate_function_call_ast("ArcTan", &[recip])?;
    if !matches!(&at, Expr::FunctionCall { name, .. } if name == "ArcTan") {
      return Ok(at);
    }
  }
  unevaluated()
}

pub fn arccsc_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcCsc expects 1 argument".into(),
    ));
  }
  if let Some(r) = interval_via_reciprocal("ArcSin", &args[0]) {
    return r;
  }
  if let Some(r) = imaginary_inverse_reduction("ArcCsc", &args[0]) {
    return r;
  }
  if let Some(folded) = fold_inverse_of_forward("ArcCsc", &args[0]) {
    return Ok(folded);
  }
  if let Some((fifths, _)) = golden_arcsec(&args[0]) {
    return evaluate_angle_fraction(5 - 2 * fifths, 10);
  }
  // ArcCsc is odd: ArcCsc[-x] → -ArcCsc[x] (ArcCsc[-5] is -ArcCsc[5],
  // ArcCsc[-2] is -Pi/6). Inexact arguments evaluate numerically below.
  if !matches!(&args[0], Expr::Real(_) | Expr::BigFloat(_, _))
    && !matches!(&args[0], Expr::Integer(-1))
    && let Some(neg) = try_extract_negated(&args[0])
  {
    let inner = crate::evaluator::evaluate_function_call_ast("ArcCsc", &[neg])?;
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), inner],
    );
  }
  match &args[0] {
    // ArcCsc[0] = ArcSin[1/0] = ComplexInfinity.
    Expr::Integer(0) => {
      return Ok(id_expr("ComplexInfinity"));
    }
    Expr::Integer(1) => return Ok(pi_over_n(2)), // Pi/2
    Expr::Integer(-1) => return Ok(negative_pi_over_2()), // -Pi/2
    _ => {}
  }
  // For exact (non-Real) numeric args, compute ArcSin[1/x]
  if !matches!(&args[0], Expr::Real(_)) {
    let reciprocal = crate::evaluator::evaluate_function_call_ast(
      "Power",
      &[args[0].clone(), Expr::Integer(-1)],
    )?;
    let result =
      crate::evaluator::evaluate_function_call_ast("ArcSin", &[reciprocal])?;
    // Only a closed form is kept; an ArcSin that stayed symbolic leaves
    // ArcCsc unevaluated.
    if !expr_contains_head(&result, "ArcSin") {
      return Ok(result);
    }
  }
  // Inexact real argument: ArcCsc[x] = ArcSin[1/x]. Delegating covers the
  // in-domain (|x| >= 1, real) and out-of-domain (|x| < 1, complex) cases;
  // an exact argument that did not reduce above stays symbolic (not
  // numericized), matching wolframscript.
  if let Expr::Real(f) = &args[0] {
    if *f == 0.0 {
      return Ok(id_expr("ComplexInfinity"));
    }
    return crate::evaluator::evaluate_function_call_ast(
      "ArcSin",
      &[Expr::Real(1.0 / *f)],
    );
  }
  Ok(unevaluated("ArcCsc", args))
}

pub fn arcsec_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcSec expects 1 argument".into(),
    ));
  }
  if let Some(r) = interval_via_reciprocal("ArcCos", &args[0]) {
    return r;
  }
  if let Some(folded) = fold_inverse_of_hyperbolic("ArcSec", &args[0]) {
    return Ok(folded);
  }
  if let Some(folded) = fold_inverse_of_forward("ArcSec", &args[0]) {
    return Ok(folded);
  }
  if let Some((numerator, denominator)) = golden_arcsec(&args[0]) {
    return evaluate_angle_fraction(numerator, denominator);
  }
  match &args[0] {
    // ArcSec[0] = ArcCos[1/0] = ComplexInfinity.
    Expr::Integer(0) => {
      return Ok(id_expr("ComplexInfinity"));
    }
    Expr::Integer(1) => return Ok(Expr::Integer(0)),
    Expr::Integer(-1) => return Ok(id_expr("Pi")),
    _ => {}
  }
  // For exact (non-Real) numeric args, compute ArcCos[1/x]. A symbolic
  // argument is *not* routed through `ArcCos`: wolframscript leaves
  // `ArcSec[y]` alone, and consulting `ArcCos` for it would apply whatever
  // rules that symbol carries — `ArcCos[1/u_] := ArcSec[u]` then turns the
  // detour into an endless `ArcSec[y]` ⇄ `ArcCos[1/y]` cycle (issue #99).
  if !matches!(&args[0], Expr::Real(_))
    && crate::functions::predicate_ast::is_numeric_q(&args[0])
  {
    let reciprocal = crate::evaluator::evaluate_function_call_ast(
      "Power",
      &[args[0].clone(), Expr::Integer(-1)],
    )?;
    let result =
      crate::evaluator::evaluate_function_call_ast("ArcCos", &[reciprocal])?;
    // If ArcCos returned an exact result (not unevaluated), return it
    if !matches!(&result, Expr::FunctionCall { name, .. } if name == "ArcCos") {
      return Ok(result);
    }
  }
  // Inexact real argument: ArcSec[x] = ArcCos[1/x]. Delegating covers the
  // in-domain (|x| >= 1, real) and out-of-domain (|x| < 1, complex) cases;
  // an exact argument that did not reduce above stays symbolic (not
  // numericized), matching wolframscript.
  if let Expr::Real(f) = &args[0] {
    if *f == 0.0 {
      return Ok(id_expr("ComplexInfinity"));
    }
    return crate::evaluator::evaluate_function_call_ast(
      "ArcCos",
      &[Expr::Real(1.0 / *f)],
    );
  }
  Ok(unevaluated("ArcSec", args))
}

pub fn arccsch_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ArcCsch expects 1 argument".into(),
    ));
  }
  if let Some(folded) = fold_inverse_of_hyperbolic("ArcCsch", &args[0]) {
    return Ok(folded);
  }
  if let Some(r) = on_real_axis_via_reciprocal("ArcCsch", "ArcSinh", &args[0]) {
    return r;
  }
  if let Some(r) = imaginary_inverse_reduction("ArcCsch", &args[0]) {
    return r;
  }
  if let Some(r) = inexact_complex_via_reciprocal("ArcSinh", &args[0]) {
    return r;
  }
  let x = &args[0];
  if let Expr::Integer(0) = x {
    return Ok(id_expr("ComplexInfinity"));
  }
  // ArcCsch[±Infinity] = 0.
  if matches!(x, Expr::Identifier(s) if s == "Infinity") || is_neg_infinity(x) {
    return Ok(Expr::Integer(0));
  }
  // Only inexact arguments evaluate numerically; exact ones (e.g. ArcCsch[2])
  // stay symbolic, matching Wolfram.
  if let Expr::Real(f) = x {
    if *f == 0.0 {
      // ArcCsch[0.] = ArcSinh[1/0.] diverges (like the exact ArcCsch[0]).
      return Ok(id_expr("ComplexInfinity"));
    }
    return Ok(Expr::Real((1.0 / f).asinh()));
  }
  // Odd function: ArcCsch[-x] = -ArcCsch[x].
  if let Some(neg) = try_extract_negated(x) {
    let inner =
      crate::evaluator::evaluate_function_call_ast("ArcCsch", &[neg])?;
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[Expr::Integer(-1), inner],
    );
  }
  Ok(unevaluated("ArcCsch", args))
}

/// Helper to construct -Pi/2 matching wolframscript output format
/// Construct Pi/n as an AST expression
fn pi_over_n(n: i128) -> Expr {
  div2(const_expr("Pi"), Expr::Integer(n))
}

fn negative_pi_over_2() -> Expr {
  times2(div2(Expr::Integer(-1), Expr::Integer(2)), const_expr("Pi"))
}

/// Gudermannian[x] - the Gudermannian function: 2 ArcTan[Tanh[x/2]]
/// Gudermannian[0] = 0, Gudermannian[Infinity] = Pi/2, Gudermannian[-Infinity] = -Pi/2
/// If `e` is `Times[…]` whose flat factors are exactly:
/// a single Rational(k, 2) (k odd integer) together with one `I` and
/// one `Pi`, return `k`. Used by `gudermannian_ast` to detect arguments
/// at the simple poles `(2n+1) π i / 2`. Times trees may be nested
/// (e.g. `Times[Rational(5,2), Times[I, Pi]]`), so we flatten first.
fn extract_half_odd_pi_i_coefficient(e: &Expr) -> Option<i128> {
  fn flatten<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        for a in args {
          flatten(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        flatten(left, out);
        flatten(right, out);
      }
      _ => out.push(e),
    }
  }
  let mut factors: Vec<&Expr> = Vec::new();
  flatten(e, &mut factors);
  if factors.len() < 3 {
    return None;
  }
  let mut k: Option<i128> = None;
  let mut has_i = false;
  let mut has_pi = false;
  for f in factors {
    match f {
      Expr::FunctionCall { name, args }
        if name == "Rational"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(2)) =>
      {
        if let Expr::Integer(n) = &args[0]
          && n % 2 != 0
        {
          if k.is_some() {
            return None;
          }
          k = Some(*n);
        } else {
          return None;
        }
      }
      Expr::Identifier(s) if s == "I" => {
        if has_i {
          return None;
        }
        has_i = true;
      }
      Expr::Constant(s) | Expr::Identifier(s) if s == "Pi" => {
        if has_pi {
          return None;
        }
        has_pi = true;
      }
      _ => return None,
    }
  }
  if has_i && has_pi { k } else { None }
}

/// If `c` is a negative integer or negative `Rational`, return its positive
/// counterpart, else `None`.
fn negate_negative_coeff(c: &Expr) -> Option<Expr> {
  match c {
    Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-n)),
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(p) if *p < 0) =>
    {
      let Expr::Integer(p) = &args[0] else {
        unreachable!()
      };
      Some(call("Rational", vec![Expr::Integer(-p), args[1].clone()]))
    }
    _ => None,
  }
}

/// [`negate_negative_coeff`] for a factor of a product, which may be a
/// machine number.
fn negate_negative_factor(c: &Expr) -> Option<Expr> {
  match c {
    Expr::Real(v) if *v < 0.0 => Some(Expr::Real(-v)),
    _ => negate_negative_coeff(c),
  }
}

/// If `e` is a negation of some subexpression — a negative number, `-x`,
/// `Times[-1, x]`, or `Times[c, x]` with a negative numeric coefficient `c` —
/// return the corresponding positive expression. Used for odd/even parity
/// reductions `f[-x] = ±f[x]`. Bare machine reals are excluded (their
/// numeric paths are already sign-correct).
pub fn strip_negation(e: &Expr) -> Option<Expr> {
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some((**operand).clone()),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if matches!(left.as_ref(), Expr::Integer(-1)) {
        return Some((**right).clone());
      }
      let pos = negate_negative_factor(left)?;
      Some(times2(pos, *right.clone()))
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      if matches!(&args[0], Expr::Integer(-1)) {
        return Some(if args.len() == 2 {
          args[1].clone()
        } else {
          times(args[1..].to_vec())
        });
      }
      let pos = negate_negative_factor(&args[0])?;
      let mut new_args = args.to_vec();
      new_args[0] = pos;
      Some(times(new_args))
    }
    _ => negate_negative_coeff(e),
  }
}

/// [`strip_negation`] for the functions that take an exact complex
/// coefficient to the upper half plane: `SinIntegral[4 - 3 I]` is
/// `-SinIntegral[-4 + 3 I]`, and `SinIntegral[-4 + 3 I]` stays.
pub fn strip_negation_to_upper_half(e: &Expr) -> Option<Expr> {
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(e);
  let Some((_, im)) = factors.iter().find_map(|f| {
    try_extract_complex_f64(f).filter(|(re, im)| *re != 0.0 && *im != 0.0)
  }) else {
    return strip_negation(e);
  };
  if im > 0.0 || contains_inexact_real(e) {
    return None;
  }
  crate::evaluator::evaluate_expr_to_expr(&times2(Expr::Integer(-1), e.clone()))
    .ok()
}

pub fn gudermannian_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Gudermannian expects 1 argument".into(),
    ));
  }
  // Gudermannian has simple poles at z = (2n+1) π i / 2 with values
  // alternating between DirectedInfinity[I] and DirectedInfinity[-I].
  // Detect `Times[Rational(k, 2), I, Pi]` with odd `k`.
  if let Some(k) = extract_half_odd_pi_i_coefficient(&args[0]) {
    // k odd: k mod 4 ∈ {1, 3} (or {-1, -3}). +I for k ≡ 1 (mod 4),
    // -I for k ≡ -1 (mod 4).
    let m = ((k % 4) + 4) % 4;
    let direction = if m == 1 {
      id_expr("I")
    } else {
      neg1(id_expr("I"))
    };
    return Ok(call1("DirectedInfinity", direction));
  }
  // The period 2 Pi I of a multiple of Pi I.
  if let Ok(turns) = crate::evaluator::evaluate_expr_to_expr(&div2(
    args[0].clone(),
    times2(id_expr("I"), const_expr("Pi")),
  )) && let Some((p, q)) =
    crate::functions::math_ast::expr_to_rational(&turns)
    && p > 2 * q
    && p % (2 * q) != 0
  {
    return crate::evaluator::evaluate_expr_to_expr(&call1(
      "Gudermannian",
      times(vec![
        make_rational(p % (2 * q), q),
        id_expr("I"),
        const_expr("Pi"),
      ]),
    ));
  }
  // A real arbitrary-precision argument: at its precision.
  if let Expr::BigFloat(_, p) = &args[0]
    && let Some(v) =
      bigfloat_function_value(&call1("Gudermannian", args[0].clone()), *p)
  {
    return Ok(v);
  }
  // Inexact (machine, arbitrary-precision or complex) arguments:
  // Gudermannian[z] = 2 ArcTan[Tanh[z/2]], through the canonical ArcTan
  // and Tanh numerics.
  if super::elliptic::expr_is_inexact(&args[0])
    && try_extract_complex_float(&args[0]).is_some()
  {
    return crate::evaluator::evaluate_expr_to_expr(&times(vec![
      Expr::Integer(2),
      call1(
        "ArcTan",
        call1("Tanh", div2(args[0].clone(), Expr::Integer(2))),
      ),
    ]));
  }
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Identifier(name) if name == "Infinity" => {
      // Gudermannian[Infinity] = Pi/2
      return Ok(div2(const_expr("Pi"), Expr::Integer(2)));
    }
    Expr::Identifier(name) if name == "ComplexInfinity" => {
      // Gudermannian[ComplexInfinity] is unevaluated in Wolfram
      return Ok(unevaluated("Gudermannian", args));
    }
    Expr::Identifier(name) if name == "Undefined" => {
      return Ok(id_expr("Undefined"));
    }
    Expr::Identifier(name) if name == "Indeterminate" => {
      return Ok(id_expr("Indeterminate"));
    }
    // -Infinity (as UnaryOp)
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if matches!(operand.as_ref(), Expr::Identifier(n) if n == "Infinity") => {
      return Ok(negative_pi_over_2());
    }
    // -Infinity (as BinaryOp)
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(-1))
      && matches!(right.as_ref(), Expr::Identifier(n) if n == "Infinity") =>
    {
      return Ok(negative_pi_over_2());
    }
    // -Infinity (as FunctionCall)
    Expr::FunctionCall { name, args: fargs }
      if name == "Times"
        && fargs.len() == 2
        && matches!(fargs[0], Expr::Integer(-1))
        && matches!(&fargs[1], Expr::Identifier(n) if n == "Infinity") =>
    {
      return Ok(negative_pi_over_2());
    }
    _ => {}
  }
  // Gudermannian is odd: Gudermannian[-x] = -Gudermannian[x].
  if let Some(pos) = strip_negation(&args[0]) {
    let inner = gudermannian_ast(&[pos])?;
    return Ok(neg1(inner));
  }
  // Symbolic: return unevaluated (matching wolframscript behavior)
  Ok(unevaluated("Gudermannian", args))
}

/// InverseGudermannian[x] - the inverse Gudermannian function
pub fn inverse_gudermannian_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "InverseGudermannian expects 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Integer(0) => return Ok(Expr::Integer(0)),
    Expr::Real(f) if *f == 0.0 => return Ok(Expr::Real(0.0)),
    // Within (-Pi/2, Pi/2) the value is real; beyond, the complex branch
    // below applies.
    Expr::Real(f) if f.abs() < std::f64::consts::FRAC_PI_2 => {
      // InverseGudermannian[x] = 2 * atanh(tan(x/2)).
      // f64 atanh is not exactly odd around 0, so the direct formula
      // yields slightly different bit patterns for +x and -x. Force
      // odd-symmetric output by always computing on the absolute value
      // and re-applying the sign.
      let abs_f = f.abs();
      let pos = 2.0 * (abs_f / 2.0).tan().atanh();
      let result = if *f < 0.0 { -pos } else { pos };
      return Ok(Expr::Real(result));
    }
    // Arbitrary-precision and complex numbers through the definition
    // Log[Tan[z/2 + Pi/4]].
    z if crate::syntax::contains_inexact(z)
      && crate::functions::math_ast::try_extract_complex_float(z).is_some() =>
    {
      use crate::helpers::{call, call1};
      let ev = crate::evaluator::evaluate_expr_to_expr;
      // An arbitrary-precision argument is worked with guard digits.
      let prec = match z {
        Expr::BigFloat(_, p) => Some(*p),
        _ => None,
      };
      let z = match prec {
        Some(p) => {
          ev(&call("SetPrecision", vec![z.clone(), Expr::Real(p + 10.0)]))?
        }
        None => z.clone(),
      };
      let arg = call(
        "Plus",
        vec![
          call("Divide", vec![z, Expr::Integer(2)]),
          call(
            "Divide",
            vec![Expr::Constant("Pi".into()), Expr::Integer(4)],
          ),
        ],
      );
      let value = ev(&call1("Log", call1("Tan", arg)))?;
      return match prec {
        Some(p) => ev(&call("N", vec![value, Expr::Real(p)])),
        None => Ok(value),
      };
    }
    _ => {}
  }
  Ok(unevaluated("InverseGudermannian", args))
}

/// LogisticSigmoid[x] = 1 / (1 + Exp[-x])
pub fn logistic_sigmoid_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "LogisticSigmoid expects 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Integer(0) => {
      // LogisticSigmoid[0] = 1/2
      return Ok(call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]));
    }
    Expr::Real(f) => {
      let result = 1.0 / (1.0 + (-f).exp());
      return Ok(Expr::Real(result));
    }
    // ±Infinity limits: LogisticSigmoid[Infinity] = 1,
    // LogisticSigmoid[-Infinity] = 0. Exact non-zero integers (and other
    // exact values like 1/2 or I) stay symbolic, matching wolframscript —
    // they are NOT numericized.
    Expr::Identifier(s) if s == "Infinity" => return Ok(Expr::Integer(1)),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if matches!(operand.as_ref(), Expr::Identifier(s) if s == "Infinity") => {
      return Ok(Expr::Integer(0));
    }
    Expr::FunctionCall { name, args: dargs }
      if name == "DirectedInfinity" && dargs.len() == 1 =>
    {
      match &dargs[0] {
        Expr::Integer(1) => return Ok(Expr::Integer(1)),
        Expr::Integer(-1) => return Ok(Expr::Integer(0)),
        _ => {}
      }
    }
    _ => {}
  }
  // Complex float input: 1 / (1 + exp(-z)) using complex arithmetic. Only
  // fires for an inexact argument so an exact complex like I stays symbolic.
  if contains_inexact_real(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im != 0.0
  {
    // exp(-z) = exp(-re) * (cos(-im) + I*sin(-im))
    let exp_neg_re = (-re).exp();
    let (neg_im_sin, neg_im_cos) = (-im).sin_cos();
    let ex_re = exp_neg_re * neg_im_cos;
    let ex_im = exp_neg_re * neg_im_sin;
    // 1 + exp(-z)
    let denom_re = 1.0 + ex_re;
    let denom_im = ex_im;
    // 1 / (denom_re + I*denom_im) = (denom_re - I*denom_im) / (denom_re^2 + denom_im^2)
    let mag2 = denom_re * denom_re + denom_im * denom_im;
    let result_re = denom_re / mag2;
    let result_im = -denom_im / mag2;
    return Ok(plus(vec![
      Expr::Real(result_re),
      times(vec![Expr::Real(result_im), id_expr("I")]),
    ]));
  }
  Ok(unevaluated("LogisticSigmoid", args))
}

// ─── Degree Trig Functions ──────────────────────────────────────────────

/// `f[x Degree]` for the degree-argument trig function `degrees_name`
/// (`func_name` its radian counterpart). Values the radian function finds
/// (exact special angles, numbers) are returned as they are; a symbolic
/// result is written back in degree form, so `SinDegrees[-x]` is
/// `-SinDegrees[x]` and `CosDegrees[-x]` is `CosDegrees[x]`.
fn trig_degrees_ast(
  func_name: &str,
  degrees_name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(format!(
      "{degrees_name} expects 1 argument"
    )));
  }
  // A machine complex argument: scale it to radians numerically (a symbolic
  // `Degree` factor would keep the product from numericizing).
  if contains_inexact_real(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im != 0.0
  {
    let k = std::f64::consts::PI / 180.0;
    return crate::evaluator::evaluate_function_call_ast(
      func_name,
      &[build_complex_float_expr(re * k, im * k)],
    );
  }
  if let Expr::List(items) = &args[0] {
    return map_over_items(degrees_name, items);
  }
  // Convert degrees to radians: x * Degree
  let radians = crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[args[0].clone(), const_expr("Degree")],
  )?;
  let result =
    crate::evaluator::evaluate_function_call_ast(func_name, &[radians])?;
  // If the result is still unevaluated (symbolic), return unevaluated degree form
  if let Expr::FunctionCall { name, .. } = &result
    && name == func_name
    && strip_degree_factor(&result).is_none()
  {
    return Ok(unevaluated(degrees_name, args));
  }
  // A hyperbolic function of an imaginary number of degrees takes radians.
  let result = to_degree_form(&result);
  if ["Sinh", "Cosh", "Tanh", "Coth", "Sech", "Csch"]
    .iter()
    .any(|h| super::numeric_utils::expr_contains_head(&result, h))
  {
    return crate::evaluator::evaluate_expr_to_expr(&replace_degree(&result));
  }
  Ok(result)
}

/// `{name[e1], name[e2], …}`: the degree functions have no `Listable`
/// attribute and map over a list all the same.
fn map_over_items(
  name: &str,
  items: &[Expr],
) -> Result<Expr, InterpreterError> {
  let values: Result<Vec<Expr>, InterpreterError> = items
    .iter()
    .map(|item| {
      crate::evaluator::evaluate_function_call_ast(
        name,
        std::slice::from_ref(item),
      )
    })
    .collect();
  Ok(Expr::List(values?.into()))
}

/// `u` for a product `u Degree` (`Times[Degree, u…]`).
fn strip_degree_factor(call: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { args, .. } = call else {
    return None;
  };
  let [arg] = args.as_slice() else {
    return None;
  };
  let is_degree = |e: &Expr| matches!(e, Expr::Constant(s) | Expr::Identifier(s) if s == "Degree");
  let factors: Vec<Expr> = match arg {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left.as_ref().clone(), right.as_ref().clone()],
    _ => return None,
  };
  let pos = factors.iter().position(is_degree)?;
  let mut rest = factors;
  rest.remove(pos);
  Some(match rest.len() {
    1 => rest.pop().unwrap(),
    _ => times(rest),
  })
}

/// An expression computed from the radian form of degree-trig functions
/// (e.g. a derivative of `Sin[x Degree]`) written back in degree form:
/// `f[u Degree]` becomes `fDegrees[u]` and a remaining `Degree` factor
/// `Pi/180`, as wolframscript writes `D[SinDegrees[x], x]`.
pub(crate) fn from_radian_form(e: &Expr) -> Result<Expr, InterpreterError> {
  let e = crate::evaluator::evaluate_expr_to_expr(e)?;
  crate::evaluator::evaluate_expr_to_expr(&replace_degree(&to_degree_form(&e)))
}

/// Writes `Pi/180` for every `Degree` outside the degree functions.
fn replace_degree(e: &Expr) -> Expr {
  match e {
    Expr::Constant(s) | Expr::Identifier(s) if s == "Degree" => times(vec![
      div2(Expr::Integer(1), Expr::Integer(180)),
      const_expr("Pi"),
    ]),
    Expr::FunctionCall { name, args } if !name.ends_with("Degrees") => {
      Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(replace_degree).collect::<Vec<_>>().into(),
      }
    }
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(replace_degree(left)),
      right: Box::new(replace_degree(right)),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(replace_degree(operand)),
    },
    _ => e.clone(),
  }
}

/// Writes `f[u Degree]` for every degree function `fDegrees[u]` in `e`;
/// `None` when there is none.
pub(crate) fn to_radian_form(e: &Expr) -> Option<Expr> {
  fn rewrite(e: &Expr, found: &std::cell::Cell<bool>) -> Expr {
    if let Expr::FunctionCall { name, args } = e
      && matches!(
        name.as_str(),
        "SinDegrees"
          | "CosDegrees"
          | "TanDegrees"
          | "CotDegrees"
          | "SecDegrees"
          | "CscDegrees"
      )
      && let [u] = &args[..]
    {
      found.set(true);
      return call1(
        name.trim_end_matches("Degrees"),
        times2(u.clone(), const_expr("Degree")),
      );
    }
    crate::syntax::map_children(e, &|c| rewrite(c, found))
  }
  let found = std::cell::Cell::new(false);
  let radians = rewrite(e, &found);
  found.get().then_some(radians)
}

/// Rewrites every `f[u Degree]` (f a circular function) in `e` as
/// `fDegrees[u]`.
fn to_degree_form(e: &Expr) -> Expr {
  match e {
    Expr::FunctionCall { name, args } => {
      if matches!(name.as_str(), "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc")
        && let Some(u) = strip_degree_factor(e)
      {
        return call1(&format!("{name}Degrees"), u);
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(to_degree_form).collect::<Vec<_>>().into(),
      }
    }
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(to_degree_form(left)),
      right: Box::new(to_degree_form(right)),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(to_degree_form(operand)),
    },
    _ => e.clone(),
  }
}

/// Helper: evaluate inverse trig function and convert result from radians to degrees
fn arc_trig_degrees_ast(
  func_name: &str,
  degrees_name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(format!(
      "{degrees_name} expects 1 argument"
    )));
  }
  if let Expr::List(items) = &args[0] {
    return map_over_items(degrees_name, items);
  }
  let radians = crate::evaluator::evaluate_function_call_ast(
    func_name,
    &[args[0].clone()],
  )?;
  // If the result is still unevaluated (symbolic), return unevaluated
  if let Expr::FunctionCall { name, .. } = &radians
    && name == func_name
  {
    return Ok(unevaluated(degrees_name, args));
  }
  // For numeric results, convert radians to degrees (keep as Real)
  if let Expr::Real(f) = &radians {
    return Ok(Expr::Real(f.to_degrees()));
  }
  // For exact results, multiply by 180/Pi
  crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[
      radians,
      call("Rational", vec![Expr::Integer(180), Expr::Integer(1)]),
      pow(const_expr("Pi"), Expr::Integer(-1)),
    ],
  )
}

pub fn sin_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  trig_degrees_ast("Sin", "SinDegrees", args)
}

pub fn cos_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  trig_degrees_ast("Cos", "CosDegrees", args)
}

pub fn tan_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  trig_degrees_ast("Tan", "TanDegrees", args)
}

pub fn cot_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  trig_degrees_ast("Cot", "CotDegrees", args)
}

pub fn sec_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  trig_degrees_ast("Sec", "SecDegrees", args)
}

pub fn csc_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  trig_degrees_ast("Csc", "CscDegrees", args)
}

pub fn arcsin_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  arc_trig_degrees_ast("ArcSin", "ArcSinDegrees", args)
}

pub fn arccos_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  arc_trig_degrees_ast("ArcCos", "ArcCosDegrees", args)
}

pub fn arctan_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  arc_trig_degrees_ast("ArcTan", "ArcTanDegrees", args)
}

pub fn arccot_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  arc_trig_degrees_ast("ArcCot", "ArcCotDegrees", args)
}

pub fn arcsec_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  arc_trig_degrees_ast("ArcSec", "ArcSecDegrees", args)
}

pub fn arccsc_degrees_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  arc_trig_degrees_ast("ArcCsc", "ArcCscDegrees", args)
}

// ─── TrigExpand ─────────────────────────────────────────────────────────

/// TrigExpand[expr] — expand trig functions of sums and integer multiples.
pub fn trig_expand_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  trig_expand(args, false)
}

/// The value of `TrigExpand[e]`, where hyperbolic functions of rational
/// numbers are exponentials: `TrigExpand[Sinh[2]]` is
/// `-1/2*1/E^2 + E^2/2`. (Not next to circular functions of numbers.)
pub fn trig_expand_with_numbers(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  fn number(e: &Expr) -> bool {
    !matches!(e, Expr::Integer(0))
      && crate::functions::math_ast::expr_to_rational(e).is_some()
  }
  fn mentions(e: &Expr, heads: &[&str]) -> bool {
    matches!(e, Expr::FunctionCall { name, args }
      if heads.contains(&name.as_str()) && args.len() == 1 && number(&args[0]))
      || crate::syntax::any_child(e, |c| mentions(c, heads))
  }
  fn exponentials(e: &Expr) -> Expr {
    let Expr::FunctionCall { name, args } = e else {
      return crate::syntax::map_children(e, &exponentials);
    };
    let [x] = &args[..] else {
      return crate::syntax::map_children(e, &exponentials);
    };
    if !number(x) {
      return crate::syntax::map_children(e, &exponentials);
    }
    let sum = |sign: i128| {
      let half = |sign: i128, x: Expr| {
        times2(
          crate::functions::math_ast::make_rational(sign, 2),
          pow2(const_expr("E"), x),
        )
      };
      plus2(half(sign, neg(x.clone())), half(1, x.clone()))
    };
    match name.as_str() {
      "Sinh" => sum(-1),
      "Cosh" => sum(1),
      "Tanh" => div2(sum(-1), sum(1)),
      "Coth" => div2(sum(1), sum(-1)),
      "Sech" => pow2(sum(1), Expr::Integer(-1)),
      "Csch" => pow2(sum(-1), Expr::Integer(-1)),
      _ => crate::syntax::map_children(e, &exponentials),
    }
  }
  let expanded = trig_expand_ast(args)?;
  const CIRCULAR: &[&str] = &["Sin", "Cos", "Tan", "Cot", "Sec", "Csc"];
  const HYPERBOLIC: &[&str] = &["Sinh", "Cosh", "Tanh", "Coth", "Sech", "Csch"];
  let source = args.first().unwrap_or(&expanded);
  if !mentions(&expanded, HYPERBOLIC) && !mentions(source, HYPERBOLIC)
    || mentions(source, CIRCULAR)
  {
    return Ok(expanded);
  }
  // (The functions themselves, not a multiple angle of them.)
  let from = if mentions(source, HYPERBOLIC) {
    source
  } else {
    &expanded
  };
  crate::evaluator::evaluate_expr_to_expr(&call1("Expand", exponentials(from)))
}

/// TrigExpand for Simplify, which transforms subexpressions too: also expands
/// inside the arguments of functions other than trig ones (`Log[Sin[2 x]]`).
pub fn trig_expand_subexpressions(
  expr: &Expr,
) -> Result<Expr, InterpreterError> {
  trig_expand(std::slice::from_ref(expr), true)
}

fn trig_expand(
  args: &[Expr],
  inside_calls: bool,
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("TrigExpand", args));
  }
  if let Expr::List(items) = &args[0] {
    return Ok(Expr::List(
      items
        .iter()
        .map(|item| trig_expand(std::slice::from_ref(item), inside_calls))
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    ));
  }
  // A multiple angle n·x expands to a polynomial of degree n, so an n past
  // the machine integers is out of bounds, as an exponent is for Expand.
  fn has_huge_multiple_angle(expr: &Expr) -> bool {
    if let Expr::FunctionCall { name, args } = expr
      && args.len() == 1
      && matches!(
        name.as_str(),
        "Sin"
          | "Cos"
          | "Tan"
          | "Cot"
          | "Sec"
          | "Csc"
          | "Sinh"
          | "Cosh"
          | "Tanh"
          | "Coth"
          | "Sech"
          | "Csch"
      )
      && crate::functions::collect_multiplicative_factors(&args[0])
        .iter()
        .any(|f| match f {
          Expr::Integer(n) => i64::try_from(*n).is_err(),
          Expr::BigInteger(_) => true,
          _ => false,
        })
    {
      return true;
    }
    crate::syntax::expr_children(expr)
      .into_iter()
      .any(has_huge_multiple_angle)
  }
  if has_huge_multiple_angle(&args[0]) {
    crate::emit_message(
      "Expand::lrgexp: Exponent is out of bounds for function Expand.",
    );
    return Ok(unevaluated("TrigExpand", args));
  }
  // The expression is linearized first (TrigReduce) when more than one of
  // its expanded terms holds a trig factor: `Sin[x]^3 + Cos[x]^2` and
  // `y Sin[x]^2 + z Cos[x]` reduce. A lone monomial of one plain angle
  // keeps its polynomial form (`Sin[x]^2 Cos[x] + y`), while one mixing
  // angles, mixing circular with hyperbolic functions or holding an
  // expandable angle in more than one factor is reduced (`Sin[x]^2 Sin[y]`,
  // `Sin[2 x] Tan[2 x]`). Trig inside other factors, such as a denominator
  // `1 + Tan[x]`, is left to the angle expansion.
  fn expandable_angle(arg: &Expr) -> bool {
    collect_additive_terms(arg).len() > 1
      || extract_integer_factor(arg).0.unsigned_abs() > 1
  }
  fn trig_factor(factor: &Expr) -> Option<(&str, Expr, i128)> {
    if let Some((head, arg)) = extract_trig(factor) {
      return Some((head, arg, 1));
    }
    match factor {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (base, Expr::Integer(n)) => {
            extract_trig(base).map(|(head, arg)| (head, arg, *n))
          }
          _ => None,
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => match right.as_ref() {
        Expr::Integer(n) => {
          extract_trig(left).map(|(head, arg)| (head, arg, *n))
        }
        _ => None,
      },
      _ => None,
    }
  }
  fn monomial_needs_reduction(trig: &[(&str, Expr, i128)]) -> bool {
    let hyperbolic = |head: &str| head.ends_with('h');
    let occurrences: i128 = trig.iter().map(|(_, _, n)| n.abs()).sum();
    if occurrences < 2 {
      return false;
    }
    let first = expr_to_string(&trig[0].1);
    trig.iter().any(|(head, arg, _)| {
      expr_to_string(arg) != first
        || hyperbolic(head) != hyperbolic(trig[0].0)
        || expandable_angle(arg)
    })
  }
  fn needs_reduction(terms: &[Expr]) -> bool {
    let mut trig_monomials = terms
      .iter()
      .map(crate::functions::collect_multiplicative_factors)
      .filter(|factors| factors.iter().any(|f| trig_factor(f).is_some()));
    match (trig_monomials.next(), trig_monomials.next()) {
      (Some(factors), None) => {
        // Trig inside the other factors, such as a denominator, takes part
        // in the angle comparison: Sin[x]^2/(1 + Sin[2 x]) reduces.
        fn nested_trig<'a>(e: &'a Expr, out: &mut Vec<(&'a str, Expr, i128)>) {
          if let Some((head, arg)) = extract_trig(e) {
            out.push((head, arg, 1));
            return;
          }
          for child in crate::syntax::expr_children(e) {
            nested_trig(child, out);
          }
        }
        let mut trig = Vec::new();
        for factor in &factors {
          match trig_factor(factor) {
            Some(t) => trig.push(t),
            None => nested_trig(factor, &mut trig),
          }
        }
        monomial_needs_reduction(&trig)
      }
      (first, second) => first.is_some() && second.is_some(),
    }
  }
  // A nontrigonometric term sharing an angle variable also triggers the
  // reduction pass: x + Sin[x]^3 and f[x] + Sin[x]^3 do, but y + Sin[x]^3
  // does not. In a factor of a trig monomial, symbols inside other
  // functions or exponents do not count: x Sin[x]^2 Cos[x] reduces, while
  // f[x] Sin[x]^2 Cos[x] and E^x Sin[x]^2 stay.
  #[derive(Clone, Copy, PartialEq)]
  enum Place {
    Outside,
    Angle,
    Opaque,
  }
  fn angle_and_other_symbols(
    expr: &Expr,
    place: Place,
    angles: &mut std::collections::HashSet<String>,
    others: &mut std::collections::HashSet<String>,
  ) {
    if let Some((_, arg)) = extract_trig(expr) {
      angle_and_other_symbols(&arg, Place::Angle, angles, others);
      return;
    }
    match expr {
      Expr::Identifier(name) => match place {
        Place::Angle => {
          angles.insert(name.clone());
        }
        Place::Outside => {
          others.insert(name.clone());
        }
        Place::Opaque => {}
      },
      Expr::FunctionCall { name, args } => {
        let arithmetic =
          matches!(name.as_str(), "Plus" | "Times" | "Power" | "List");
        for (i, arg) in args.iter().enumerate() {
          // Symbols in a function argument or an exponent (`E^x`) do not
          // count; those of a base do.
          let inner = if place == Place::Outside
            && (!arithmetic || (name == "Power" && i == 1))
          {
            Place::Opaque
          } else {
            place
          };
          angle_and_other_symbols(arg, inner, angles, others);
        }
      }
      Expr::BinaryOp { op, left, right } => {
        let exponent =
          if place == Place::Outside && matches!(op, BinaryOperator::Power) {
            Place::Opaque
          } else {
            place
          };
        angle_and_other_symbols(left, place, angles, others);
        angle_and_other_symbols(right, exponent, angles, others);
      }
      Expr::UnaryOp { operand, .. } => {
        angle_and_other_symbols(operand, place, angles, others);
      }
      _ => {}
    }
  }
  fn all_symbols(expr: &Expr, out: &mut std::collections::HashSet<String>) {
    if let Expr::Identifier(name) = expr {
      out.insert(name.clone());
    }
    for child in crate::syntax::expr_children(expr) {
      all_symbols(child, out);
    }
  }
  let terms =
    collect_additive_terms(&crate::functions::expand_and_combine(&args[0]));
  let mut angles = std::collections::HashSet::new();
  let mut others = std::collections::HashSet::new();
  for term in &terms {
    let mut term_angles = std::collections::HashSet::new();
    angle_and_other_symbols(
      term,
      Place::Outside,
      &mut term_angles,
      &mut others,
    );
    if term_angles.is_empty() {
      all_symbols(term, &mut others);
    }
    angles.extend(term_angles);
  }
  let prepared = if needs_reduction(&terms) || !angles.is_disjoint(&others) {
    trig_reduce(&args[0], false)?
  } else {
    args[0].clone()
  };
  let mut denominator_powers = Vec::new();
  collect_trig_denominator_powers(&args[0], &mut denominator_powers);
  let result =
    trig_expand_recursive(&prepared, &denominator_powers, inside_calls);
  // TrigExpand distributes products over sums (and expands powers).
  let expanded = crate::functions::expand_and_combine(&result);
  crate::evaluator::evaluate_expr_to_expr(&expanded)
}

/// Apply TrigExpand through the arithmetic, list and logical structure of an
/// expression, and inside other functions when `inside_calls` is set. The
/// arguments of trig functions are always opaque, and by default those of
/// every other function are too: `Sin[Cos[2 x]]`, `Log[Sin[2 x]]` and
/// `Sqrt[Sin[2 x]]` stay as they are. (Expanding `Cos[8 x]` inside a `Sin`
/// would also turn its binomial coefficients into multiple angles.)
fn trig_expand_recursive(
  expr: &Expr,
  powers: &[(Expr, i128)],
  inside_calls: bool,
) -> Expr {
  if let Some(result) = trig_expand_half_angle_denominator(expr, powers) {
    return result;
  }
  let expand_all = |items: &[Expr]| {
    items
      .iter()
      .map(|item| trig_expand_recursive(item, powers, inside_calls))
      .collect()
  };
  match expr {
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      (
        "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" | "Sinh" | "Cosh"
        | "Tanh" | "Coth" | "Sech" | "Csch",
        [arg],
      ) => expand_trig_function(name, arg),
      ("Power", [base, exponent @ Expr::Integer(_)]) => pow(
        trig_expand_recursive(base, powers, inside_calls),
        exponent.clone(),
      ),
      (head, _)
        if inside_calls
          || matches!(head, "Plus" | "Times" | "And" | "Or" | "Not") =>
      {
        Expr::FunctionCall {
          name: name.clone(),
          args: expand_all(args),
        }
      }
      _ => expr.clone(),
    },
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      right,
      ..
    } if !inside_calls && !matches!(right.as_ref(), Expr::Integer(_)) => {
      expr.clone()
    }
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      trig_expand_recursive(left, powers, inside_calls),
      trig_expand_recursive(right, powers, inside_calls),
    ),
    Expr::List(items) => Expr::List(expand_all(items)),
    _ => expr.clone(),
  }
}

/// Preserve the square supplied by a half-angle identity in a denominator.
/// Expanding 1 + Cos[2 a] first loses the simpler 2 Cos[a]^2 form.
fn trig_expand_half_angle_denominator(
  expr: &Expr,
  powers: &[(Expr, i128)],
) -> Option<Expr> {
  let (base, exponent) = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return None,
  };
  let Expr::Integer(n) = exponent else {
    return None;
  };
  if *n >= 0 {
    return None;
  }
  if let Some(power) = trig_expand_reduced_power_denominator(base, *n, powers) {
    return Some(power);
  }
  let doubled = n.checked_mul(2)?;
  let terms = collect_additive_terms(base);
  if terms.len() != 2 {
    return None;
  }
  let (constant, term) = match (&terms[0], &terms[1]) {
    (Expr::Integer(c @ (1 | -1)), term)
    | (term, Expr::Integer(c @ (1 | -1))) => (*c, term),
    _ => return None,
  };
  let (coefficient, trig) = extract_integer_factor(term);
  if coefficient.unsigned_abs() != 1 {
    return None;
  }
  let (name, angle) = extract_trig(&trig)?;
  if !matches!(name, "Cos" | "Cosh") {
    return None;
  }
  let mut halves = Vec::new();
  for term in collect_additive_terms(&angle) {
    let (multiple, rest) = extract_integer_factor(&term);
    if multiple % 2 != 0 {
      return None;
    }
    halves.push(mk_times(vec![Expr::Integer(multiple / 2), rest]));
  }
  let half = crate::evaluator::evaluate_expr_to_expr(&plus(halves)).ok()?;
  let same_sign = constant == coefficient;
  let (function, scale) = match (name, same_sign) {
    ("Cos", true) => ("Cos", 2 * constant),
    ("Cos", false) => ("Sin", 2 * constant),
    ("Cosh", true) => ("Cosh", 2 * constant),
    ("Cosh", false) => ("Sinh", 2 * coefficient),
    _ => return None,
  };
  Some(mk_times(vec![
    pow(Expr::Integer(scale), Expr::Integer(*n)),
    pow(
      expand_trig_function(function, &half),
      Expr::Integer(doubled),
    ),
  ]))
}

/// Record denominator powers from the input before linearization removes them.
fn collect_trig_denominator_powers(expr: &Expr, out: &mut Vec<(Expr, i128)>) {
  let power = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    _ => None,
  };
  if let Some((base, Expr::Integer(n))) = power
    && (3..127).contains(n)
    && let Some((function, angle)) = extract_trig(base)
    && let Some((_, denominator, _)) = trig_quotient_parts(function)
  {
    out.push((call1(denominator, angle), *n));
  }
  match expr {
    Expr::FunctionCall { args, .. } => {
      for arg in args {
        collect_trig_denominator_powers(arg, out);
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      collect_trig_denominator_powers(left, out);
      collect_trig_denominator_powers(right, out);
    }
    Expr::UnaryOp { operand, .. } => {
      collect_trig_denominator_powers(operand, out);
    }
    _ => {}
  }
}

/// Undo a verified power-reduction identity supplied by an input quotient.
/// Reusing reduce_trig_power avoids a separate set of inverse identities.
fn trig_expand_reduced_power_denominator(
  base: &Expr,
  exponent: i128,
  powers: &[(Expr, i128)],
) -> Option<Expr> {
  let terms = collect_additive_terms(base);
  if terms.len() < 2 || powers.is_empty() {
    return None;
  }
  let term_parts = |term: &Expr| match term {
    Expr::Integer(c) => (*c, Expr::Integer(1)),
    _ => extract_integer_factor(term),
  };
  let (source_coefficient, source_term) = term_parts(&terms[0]);
  for (root, degree) in powers {
    let reduced = reduce_trig_power(root, *degree)?;
    let (numerator, denominator) =
      crate::functions::polynomial_ast::together::extract_num_den(&reduced);
    let numerator = crate::evaluator::evaluate_expr_to_expr(
      &normalize_trig_arguments(&numerator),
    )
    .ok()?;
    let matching_coefficient =
      collect_additive_terms(&numerator).iter().find_map(|term| {
        let (coefficient, rest) = term_parts(term);
        crate::evaluator::pattern_matching::expr_equal(&rest, &source_term)
          .then_some(coefficient)
      });
    let Some(coefficient) = matching_coefficient else {
      continue;
    };
    let scale = make_rational(source_coefficient, coefficient);
    let difference = crate::functions::expand_and_combine(&minus2(
      base.clone(),
      mk_times(vec![scale.clone(), numerator]),
    ));
    if !matches!(difference, Expr::Integer(0)) {
      continue;
    }
    let (function, angle) = extract_trig(root)?;
    return Some(mk_times(vec![
      pow(mk_times(vec![scale, denominator]), Expr::Integer(exponent)),
      pow(
        expand_trig_function(function, &angle),
        Expr::Integer(degree.checked_mul(exponent)?),
      ),
    ]));
  }
  None
}

/// Expand a single trig function application.
fn expand_trig_function(name: &str, arg: &Expr) -> Expr {
  // Try to decompose the argument as a sum of terms
  let terms = collect_additive_terms(arg);

  if terms.len() >= 2 {
    // It's a sum — apply addition formulas
    match name {
      "Sin" => expand_sin_sum(&terms),
      "Cos" => expand_cos_sum(&terms),
      "Tan" => {
        let sin_exp = expand_sin_sum(&terms);
        let cos_exp = expand_cos_sum(&terms);
        make_divide(&sin_exp, &cos_exp)
      }
      "Cot" => {
        let sin_exp = expand_sin_sum(&terms);
        let cos_exp = expand_cos_sum(&terms);
        make_divide(&cos_exp, &sin_exp)
      }
      "Sec" => {
        let cos_exp = expand_cos_sum(&terms);
        make_divide(&Expr::Integer(1), &cos_exp)
      }
      "Csc" => {
        let sin_exp = expand_sin_sum(&terms);
        make_divide(&Expr::Integer(1), &sin_exp)
      }
      "Sinh" => expand_sinh_sum(&terms),
      "Cosh" => expand_cosh_sum(&terms),
      "Tanh" => {
        let s = expand_sinh_sum(&terms);
        let c = expand_cosh_sum(&terms);
        make_divide(&s, &c)
      }
      "Coth" => {
        let s = expand_sinh_sum(&terms);
        let c = expand_cosh_sum(&terms);
        make_divide(&c, &s)
      }
      "Sech" => {
        let c = expand_cosh_sum(&terms);
        make_divide(&Expr::Integer(1), &c)
      }
      "Csch" => {
        let s = expand_sinh_sum(&terms);
        make_divide(&Expr::Integer(1), &s)
      }
      _ => make_fn(name, std::slice::from_ref(arg)),
    }
  } else {
    // Single term — check for integer multiple
    let (coeff, base) = extract_integer_factor(arg);
    if coeff <= -2
      && let Some(positive) = coeff.checked_neg()
    {
      let expanded =
        expand_trig_function(name, &times2(Expr::Integer(positive), base));
      return if matches!(
        name,
        "Sin" | "Tan" | "Cot" | "Csc" | "Sinh" | "Tanh" | "Coth" | "Csch"
      ) {
        negate_expr(expanded)
      } else {
        expanded
      };
    }
    if coeff >= 2 {
      match name {
        "Sin" => expand_sin_multiple(coeff as usize, &base),
        "Cos" => expand_cos_multiple(coeff as usize, &base),
        "Tan" => {
          let s = expand_sin_multiple(coeff as usize, &base);
          let c = expand_cos_multiple(coeff as usize, &base);
          make_divide(&s, &c)
        }
        "Cot" => {
          let s = expand_sin_multiple(coeff as usize, &base);
          let c = expand_cos_multiple(coeff as usize, &base);
          make_divide(&c, &s)
        }
        "Sec" => {
          let c = expand_cos_multiple(coeff as usize, &base);
          make_divide(&Expr::Integer(1), &c)
        }
        "Csc" => {
          let s = expand_sin_multiple(coeff as usize, &base);
          make_divide(&Expr::Integer(1), &s)
        }
        "Sinh" => expand_sinh_multiple(coeff as usize, &base),
        "Cosh" => expand_cosh_multiple(coeff as usize, &base),
        "Tanh" => {
          let s = expand_sinh_multiple(coeff as usize, &base);
          let c = expand_cosh_multiple(coeff as usize, &base);
          make_divide(&s, &c)
        }
        "Coth" => {
          let s = expand_sinh_multiple(coeff as usize, &base);
          let c = expand_cosh_multiple(coeff as usize, &base);
          make_divide(&c, &s)
        }
        "Sech" => {
          let c = expand_cosh_multiple(coeff as usize, &base);
          make_divide(&Expr::Integer(1), &c)
        }
        "Csch" => {
          let s = expand_sinh_multiple(coeff as usize, &base);
          make_divide(&Expr::Integer(1), &s)
        }
        _ => make_fn(name, std::slice::from_ref(arg)),
      }
    } else {
      // Nothing to expand
      make_fn(name, std::slice::from_ref(arg))
    }
  }
}

/// Collect additive terms from a Plus/Minus expression.
fn collect_additive_terms(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let mut terms = collect_additive_terms(left);
      terms.extend(collect_additive_terms(right));
      terms
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      let mut terms = collect_additive_terms(left);
      // Negate the right side
      let neg = make_times(&Expr::Integer(-1), right);
      terms.push(neg);
      terms
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().flat_map(collect_additive_terms).collect()
    }
    _ => vec![expr.clone()],
  }
}

/// Extract integer factor from n*x. Returns (n, x).
fn extract_integer_factor(expr: &Expr) -> (i128, Expr) {
  let factors = crate::functions::collect_multiplicative_factors(expr);
  let mut coefficient = 1i128;
  let mut rest = Vec::new();
  for factor in factors {
    if let Expr::Integer(n) = factor {
      let Some(product) = coefficient.checked_mul(n) else {
        return (1, expr.clone());
      };
      coefficient = product;
    } else {
      rest.push(factor);
    }
  }
  if rest.is_empty() {
    (1, expr.clone())
  } else {
    (coefficient, mk_times(rest))
  }
}

// ─── Sin/Cos expansion helpers ──────────────────────────────────────

/// Expand Sin[a + b + ...] using recursive addition formula. Each
/// per-term `Sin[a]` / `Cos[a]` is built via `expand_trig_function` so
/// integer-multiple terms like `Sin[2 x y]` are themselves expanded
/// (matching wolframscript's full TrigExpand which decomposes both the
/// sum and any embedded multiple-angle subterms).
fn expand_sin_sum(terms: &[Expr]) -> Expr {
  if terms.len() == 1 {
    return expand_trig_function("Sin", &terms[0]);
  }
  // Sin[a + rest] = Sin[a]*Cos[rest] + Cos[a]*Sin[rest]
  let a = &terms[0];
  let rest = &terms[1..];
  let sin_a = expand_trig_function("Sin", a);
  let cos_a = expand_trig_function("Cos", a);
  let sin_rest = expand_sin_sum(rest);
  let cos_rest = expand_cos_sum(rest);
  make_plus(
    &make_times(&sin_a, &cos_rest),
    &make_times(&cos_a, &sin_rest),
  )
}

/// Expand Cos[a + b + ...] using recursive addition formula.
fn expand_cos_sum(terms: &[Expr]) -> Expr {
  if terms.len() == 1 {
    return expand_trig_function("Cos", &terms[0]);
  }
  // Cos[a + rest] = Cos[a]*Cos[rest] - Sin[a]*Sin[rest]
  let a = &terms[0];
  let rest = &terms[1..];
  let sin_a = expand_trig_function("Sin", a);
  let cos_a = expand_trig_function("Cos", a);
  let sin_rest = expand_sin_sum(rest);
  let cos_rest = expand_cos_sum(rest);
  make_minus(
    &make_times(&cos_a, &cos_rest),
    &make_times(&sin_a, &sin_rest),
  )
}

/// Expand Sin[n*x] using Chebyshev-like formula:
/// Sin[n*x] = Sum_{k} (-1)^k * C(n, 2k+1) * cos(x)^(n-2k-1) * sin(x)^(2k+1)
pub(crate) fn expand_sin_multiple(n: usize, x: &Expr) -> Expr {
  let sin_x = make_fn("Sin", std::slice::from_ref(x));
  let cos_x = make_fn("Cos", std::slice::from_ref(x));
  let mut terms = Vec::new();

  for k in 0..=(n - 1) / 2 {
    let binom =
      crate::functions::binomial_coeff_big(n as i128, (2 * k + 1) as i128);
    let coeff = if k % 2 == 0 { binom } else { -binom };
    let cos_pow = n - 2 * k - 1;
    let sin_pow = 2 * k + 1;

    let mut term = crate::functions::math_ast::bigint_to_expr(coeff);
    if cos_pow > 0 {
      term = make_times(&term, &make_power(&cos_x, cos_pow as i128));
    }
    if sin_pow > 0 {
      term = make_times(&term, &make_power(&sin_x, sin_pow as i128));
    }
    terms.push(term);
  }

  build_sum(&terms)
}

/// Expand Cos[n*x] using Chebyshev-like formula:
/// Cos[n*x] = Sum_{k} (-1)^k * C(n, 2k) * cos(x)^(n-2k) * sin(x)^(2k)
fn expand_cos_multiple(n: usize, x: &Expr) -> Expr {
  let sin_x = make_fn("Sin", std::slice::from_ref(x));
  let cos_x = make_fn("Cos", std::slice::from_ref(x));
  let mut terms = Vec::new();

  for k in 0..=n / 2 {
    let binom =
      crate::functions::binomial_coeff_big(n as i128, (2 * k) as i128);
    let coeff = if k % 2 == 0 { binom } else { -binom };
    let cos_pow = n - 2 * k;
    let sin_pow = 2 * k;

    let mut term = crate::functions::math_ast::bigint_to_expr(coeff);
    if cos_pow > 0 {
      term = make_times(&term, &make_power(&cos_x, cos_pow as i128));
    }
    if sin_pow > 0 {
      term = make_times(&term, &make_power(&sin_x, sin_pow as i128));
    }
    terms.push(term);
  }

  build_sum(&terms)
}

// ─── Hyperbolic expansion helpers ───────────────────────────────────

/// Expand Sinh[a + b + ...] recursively.
fn expand_sinh_sum(terms: &[Expr]) -> Expr {
  if terms.len() == 1 {
    return expand_trig_function("Sinh", &terms[0]);
  }
  let a = &terms[0];
  let rest = &terms[1..];
  // Sinh[a + rest] = Sinh[a]*Cosh[rest] + Cosh[a]*Sinh[rest]
  make_plus(
    &make_times(&expand_trig_function("Sinh", a), &expand_cosh_sum(rest)),
    &make_times(&expand_trig_function("Cosh", a), &expand_sinh_sum(rest)),
  )
}

/// Expand Cosh[a + b + ...] recursively.
fn expand_cosh_sum(terms: &[Expr]) -> Expr {
  if terms.len() == 1 {
    return expand_trig_function("Cosh", &terms[0]);
  }
  let a = &terms[0];
  let rest = &terms[1..];
  // Cosh[a + rest] = Cosh[a]*Cosh[rest] + Sinh[a]*Sinh[rest]
  make_plus(
    &make_times(&expand_trig_function("Cosh", a), &expand_cosh_sum(rest)),
    &make_times(&expand_trig_function("Sinh", a), &expand_sinh_sum(rest)),
  )
}

/// Expand Sinh[n*x] using the multiple-angle formula.
pub(crate) fn expand_sinh_multiple(n: usize, x: &Expr) -> Expr {
  let sinh_x = make_fn("Sinh", std::slice::from_ref(x));
  let cosh_x = make_fn("Cosh", std::slice::from_ref(x));
  let mut terms = Vec::new();

  // Sinh[n*x] = Sum_{k} C(n, 2k+1) * cosh(x)^(n-2k-1) * sinh(x)^(2k+1)
  // (same as sin but without (-1)^k)
  for k in 0..=(n - 1) / 2 {
    let binom =
      crate::functions::binomial_coeff_big(n as i128, (2 * k + 1) as i128);
    let cosh_pow = n - 2 * k - 1;
    let sinh_pow = 2 * k + 1;

    let mut term = crate::functions::math_ast::bigint_to_expr(binom);
    if cosh_pow > 0 {
      term = make_times(&term, &make_power(&cosh_x, cosh_pow as i128));
    }
    if sinh_pow > 0 {
      term = make_times(&term, &make_power(&sinh_x, sinh_pow as i128));
    }
    terms.push(term);
  }

  build_sum(&terms)
}

/// Expand Cosh[n*x] using the multiple-angle formula.
fn expand_cosh_multiple(n: usize, x: &Expr) -> Expr {
  let sinh_x = make_fn("Sinh", std::slice::from_ref(x));
  let cosh_x = make_fn("Cosh", std::slice::from_ref(x));
  let mut terms = Vec::new();

  // Cosh[n*x] = Sum_{k} C(n, 2k) * cosh(x)^(n-2k) * sinh(x)^(2k)
  // (same as cos but without (-1)^k)
  for k in 0..=n / 2 {
    let binom =
      crate::functions::binomial_coeff_big(n as i128, (2 * k) as i128);
    let cosh_pow = n - 2 * k;
    let sinh_pow = 2 * k;

    let mut term = crate::functions::math_ast::bigint_to_expr(binom);
    if cosh_pow > 0 {
      term = make_times(&term, &make_power(&cosh_x, cosh_pow as i128));
    }
    if sinh_pow > 0 {
      term = make_times(&term, &make_power(&sinh_x, sinh_pow as i128));
    }
    terms.push(term);
  }

  build_sum(&terms)
}

// ─── AST building helpers ───────────────────────────────────────────

fn make_fn(name: &str, args: &[Expr]) -> Expr {
  unevaluated(name, args)
}

fn make_times(a: &Expr, b: &Expr) -> Expr {
  times(vec![a.clone(), b.clone()])
}

fn make_plus(a: &Expr, b: &Expr) -> Expr {
  plus(vec![a.clone(), b.clone()])
}

fn make_minus(a: &Expr, b: &Expr) -> Expr {
  plus(vec![a.clone(), neg(b.clone())])
}

fn make_divide(a: &Expr, b: &Expr) -> Expr {
  times(vec![a.clone(), pow(b.clone(), Expr::Integer(-1))])
}

fn make_power(base: &Expr, exp: i128) -> Expr {
  if exp == 1 {
    base.clone()
  } else {
    pow(base.clone(), Expr::Integer(exp))
  }
}

fn build_sum(terms: &[Expr]) -> Expr {
  if terms.is_empty() {
    return Expr::Integer(0);
  }
  if terms.len() == 1 {
    return terms[0].clone();
  }
  unevaluated("Plus", terms)
}

// ─── TrigReduce ─────────────────────────────────────────────────────────

/// TrigReduce[expr] — rewrite products and powers of trig functions as
/// sums of trig functions with linear arguments.
/// Hyperbolic functions of rational numbers become powers of `E` in
/// `TrigReduce`: `TrigReduce[Tanh[4]]` is `(-1 + E^8)/(1 + E^8)`. With
/// functions of other arguments too, that is so if `among_others`.
fn trig_reduce_hyperbolic_numbers(
  e: &Expr,
  among_others: bool,
) -> Result<Option<Expr>, InterpreterError> {
  /// Finds such functions (`found`) and whether there are only those.
  fn scan(e: &Expr, found: &mut bool) -> bool {
    if let Expr::FunctionCall { name, args } = e
      && let [x] = args.as_slice()
    {
      match name.as_str() {
        "Sinh" | "Cosh" | "Tanh" | "Coth" | "Sech" | "Csch" => {
          let number = expr_to_rational(x).is_some();
          *found |= number;
          return number;
        }
        "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" => return false,
        _ => {}
      }
    }
    // (Each child is looked at, also after one that decides.)
    let mut only = true;
    for c in crate::syntax::expr_children(e) {
      only &= scan(c, found);
    }
    only
  }
  let mut found = false;
  let only = scan(e, &mut found);
  if !found || !only && !among_others {
    return Ok(None);
  }
  fn exponential(e: &Expr) -> Expr {
    if let Expr::FunctionCall { name, args } = e
      && let [x] = args.as_slice()
      && matches!(
        name.as_str(),
        "Sinh" | "Cosh" | "Tanh" | "Coth" | "Sech" | "Csch"
      )
      && expr_to_rational(x).is_some()
    {
      let twice = pow2(const_expr("E"), times2(Expr::Integer(2), x.clone()));
      let once = times2(Expr::Integer(2), pow2(const_expr("E"), x.clone()));
      let below = plus2(Expr::Integer(-1), twice.clone());
      let above = plus2(Expr::Integer(1), twice);
      return match name.as_str() {
        "Sinh" => div2(below, once),
        "Cosh" => div2(above, once),
        "Tanh" => div2(below, above),
        "Coth" => div2(above, below),
        "Sech" => div2(once, above),
        _ => div2(once, below),
      };
    }
    crate::syntax::map_children(e, &exponential)
  }
  let over_one_denominator = |e: Expr| {
    crate::evaluator::evaluate_expr_to_expr(&call1(
      "ExpandNumerator",
      call1("Together", e),
    ))
  };
  if only {
    return over_one_denominator(exponential(e)).map(Some);
  }
  // The functions of the variables are reduced after that.
  let numbers =
    crate::evaluator::evaluate_expr_to_expr(&call1("Expand", exponential(e)))?;
  over_one_denominator(trig_reduce_ast(&[numbers])?).map(Some)
}

pub fn trig_reduce_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("TrigReduce", args));
  }
  trig_reduce(&args[0], true)
}

/// `TrigReduce[expr]`, where hyperbolic functions of numbers next to other
/// ones are written with `E` if `numbers`.
fn trig_reduce(expr: &Expr, numbers: bool) -> Result<Expr, InterpreterError> {
  let args = std::slice::from_ref(expr);
  if let Expr::List(items) = &args[0] {
    return Ok(Expr::List(
      items
        .iter()
        .map(|item| trig_reduce(item, numbers))
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    ));
  }
  let circular = [
    "Sin",
    "Cos",
    "Tan",
    "Cot",
    "Sec",
    "Csc",
    "Sinh",
    "Cosh",
    "Tanh",
    "Coth",
    "Sech",
    "Csch",
    "Haversine",
    "SinDegrees",
    "CosDegrees",
    "TanDegrees",
    "CotDegrees",
    "SecDegrees",
    "CscDegrees",
    "Sinc",
  ];
  if !circular
    .iter()
    .any(|head| crate::functions::dsolve_tools::mentions_head(&args[0], head))
  {
    return combine_without_circular(&args[0]);
  }
  if let Some(result) = trig_reduce_hyperbolic_numbers(&args[0], numbers)? {
    return Ok(result);
  }
  if let Some(result) = trig_reduce_reciprocal_quotient(&args[0])? {
    return Ok(result);
  }
  // A single reduction pass can leave a residual product of trig functions:
  // reducing Cos[x]^2 to (1 + Cos[2x])/2 and distributing over Sin[x] yields
  // (Sin[x] + Cos[2x] Sin[x])/2, whose Cos[2x] Sin[x] must be reduced again.
  // Iterate to a fixed point so the result is fully linearized, e.g.
  // (Sin[x] + Sin[3x])/4.
  let mut current = args[0].clone();
  for _ in 0..8 {
    let reduced = trig_reduce_recursive(&current);
    let evaluated = crate::evaluator::evaluate_expr_to_expr(&reduced)?;
    // Expand so any product left factored by a power reduction — e.g.
    // (1 + Cos[2x])/2 * Sin[x] — is distributed into Cos[2x] Sin[x] + …, then
    // recombine into a single fraction whose numerator carries the product as
    // a clean term. The next pass's recursion reduces that Cos[2x] Sin[x].
    let expanded =
      crate::evaluator::evaluate_function_call_ast("Expand", &[evaluated])?;
    let combined =
      crate::evaluator::evaluate_function_call_ast("Together", &[expanded])?;
    if expr_to_string(&combined) == expr_to_string(&current) {
      break;
    }
    current = combined;
  }
  // Combine the per-term reductions: a sum like Sin[x]^2 + Cos[x]^2 reduces to
  // (1 + Cos[2x])/2 + (1 - Cos[2x])/2, which should collapse to 1. Together
  // merges the fractions and Cancel reduces the result, while an
  // already-combined single fraction (e.g. (Cos[x-y] - Cos[x+y])/2) is left
  // intact.
  let combined =
    crate::evaluator::evaluate_function_call_ast("Together", &[current])?;
  let canceled =
    crate::evaluator::evaluate_function_call_ast("Cancel", &[combined])?;
  let factored = factor_reduced_reciprocals(canceled)?;
  let factored = factor_reduced_numeric_content(factored)?;
  // Together/Cancel may factor scalar multiples inside arguments again,
  // so normalize the arguments after those algebraic passes.

  crate::evaluator::evaluate_expr_to_expr(&normalize_trig_arguments(&factored))
}

/// Without circular functions there is nothing to reduce. wolframscript
/// still multiplies out and combines what mentions a symbol `x` (of any
/// context, and only that name: `x + 1/x` is `(1 + x^2)/x`, `t + 1/t` stays),
/// though no sums with exponentials.
fn combine_without_circular(expr: &Expr) -> Result<Expr, InterpreterError> {
  fn names_x(e: &Expr) -> bool {
    matches!(e, Expr::Identifier(s) if s.rsplit('`').next() == Some("x"))
      || matches!(e, Expr::FunctionCall { name, .. }
        if name.rsplit('`').next() == Some("x"))
      || crate::syntax::any_child(e, names_x)
  }
  if !names_x(expr) {
    return Ok(expr.clone());
  }
  if let Expr::Comparison {
    operands,
    operators,
  } = expr
  {
    return Ok(Expr::Comparison {
      operands: operands
        .iter()
        .map(combine_without_circular)
        .collect::<Result<_, _>>()?,
      operators: operators.clone(),
    });
  }
  let combined = crate::evaluator::evaluate_function_call_ast(
    "Together",
    std::slice::from_ref(expr),
  )?;
  let (num, den) =
    crate::functions::polynomial_ast::together::extract_num_den(&combined);
  fn exponential(e: &Expr) -> bool {
    crate::functions::symbolic_sums::as_power(e).is_some_and(|(b, n)| {
      crate::functions::predicate_ast::is_numeric_q(&b)
        && !crate::functions::predicate_ast::is_numeric_q(&n)
    }) || crate::syntax::any_child(e, exponential)
  }
  if exponential(&num) {
    return Ok(combined);
  }
  // (A number stays in front of what is multiplied out.)
  let (mut numbers, rest): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&num)
      .into_iter()
      .partition(crate::functions::predicate_ast::is_numeric_q);
  numbers.push(crate::evaluator::evaluate_function_call_ast(
    "Expand",
    &[times(rest)],
  )?);
  crate::evaluator::evaluate_expr_to_expr(&div2(times(numbers), den))
}

/// TrigReduce of a single product with reciprocal trig factors
/// (`Sec[x]^2`, `Csc[x] Sec[x]`, `Sin[x]^2 Sec[x]^3`): the numerator and the
/// denominator are reduced on their own. A denominator that reduces to one
/// trig function goes back into the numerator as its reciprocal
/// (`2 Csc[2 x]`); `Sec[x]` alone stays as it is.
fn trig_reduce_reciprocal_quotient(
  expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let reciprocal_of = |name: &str| match name {
    "Sec" => Some("Cos"),
    "Csc" => Some("Sin"),
    "Sech" => Some("Cosh"),
    "Csch" => Some("Sinh"),
    _ => None,
  };
  let factors: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    Expr::FunctionCall { name, .. } if name == "Plus" || name == "List" => {
      return Ok(None);
    }
    Expr::FunctionCall { .. } | Expr::BinaryOp { .. } => {
      match crate::functions::list_helpers_ast::expr_to_head_args(expr) {
        Some((head, args)) if head == "Times" => args,
        Some((head, _)) if head == "Plus" => return Ok(None),
        _ => vec![expr.clone()],
      }
    }
    _ => return Ok(None),
  };
  // (base, exponent) of a factor.
  let power_parts = |e: &Expr| -> (Expr, Expr) {
    match crate::functions::list_helpers_ast::expr_to_head_args(e) {
      Some((head, args)) if head == "Power" && args.len() == 2 => {
        (args[0].clone(), args[1].clone())
      }
      _ => (e.clone(), Expr::Integer(1)),
    }
  };
  let mut numerator = Vec::new();
  let mut denominator = Vec::new();
  let mut has_reciprocal = false;
  for factor in &factors {
    let (base, exponent) = power_parts(factor);
    let positive_int = matches!(exponent, Expr::Integer(n) if n >= 1);
    match &base {
      Expr::FunctionCall { name, args }
        if args.len() == 1 && positive_int && reciprocal_of(name).is_some() =>
      {
        has_reciprocal = true;
        denominator.push(pow2(
          call1(reciprocal_of(name).unwrap(), args[0].clone()),
          exponent,
        ));
      }
      Expr::FunctionCall { name, args }
        if args.len() == 1
          && positive_int
          && trig_quotient_parts(name).is_some() =>
      {
        let (num, den, _) = trig_quotient_parts(name).unwrap();
        numerator.push(pow2(call1(num, args[0].clone()), exponent.clone()));
        denominator.push(pow2(call1(den, args[0].clone()), exponent));
      }
      _ => numerator.push(factor.clone()),
    }
  }
  // A lone reciprocal has nothing to reduce.
  if !has_reciprocal
    || (factors.len() == 1
      && matches!(power_parts(&factors[0]).1, Expr::Integer(1)))
  {
    return Ok(None);
  }
  let product = |items: Vec<Expr>| -> Result<Expr, InterpreterError> {
    crate::evaluator::evaluate_expr_to_expr(&times(items))
  };
  let num = trig_reduce_ast(&[product(numerator)?])?;
  let den = trig_reduce_ast(&[product(denominator)?])?;
  // A denominator `c Trig[a]` becomes `Rec[a]/c` in the numerator.
  let single = match &den {
    Expr::FunctionCall { name, args } if name == "Times" => {
      let (consts, rest): (Vec<_>, Vec<_>) = args
        .iter()
        .cloned()
        .partition(crate::functions::predicate_ast::is_numeric_q);
      match rest.as_slice() {
        [t] => Some((times(consts), t.clone())),
        _ => None,
      }
    }
    other => Some((Expr::Integer(1), other.clone())),
  }
  .and_then(|(c, t)| match &t {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      let rec = match name.as_str() {
        "Cos" => "Sec",
        "Sin" => "Csc",
        "Cosh" => "Sech",
        "Sinh" => "Csch",
        _ => return None,
      };
      Some((c, call1(rec, args[0].clone())))
    }
    _ => None,
  });
  if let Some((c, rec)) = single {
    let result =
      crate::evaluator::evaluate_expr_to_expr(&div2(times(vec![num, rec]), c))?;
    return Ok(Some(result));
  }
  let quotient = crate::evaluator::evaluate_expr_to_expr(&div2(num, den))?;
  let combined =
    crate::evaluator::evaluate_function_call_ast("Together", &[quotient])?;
  Ok(Some(factor_reduced_numeric_content(combined)?))
}

fn normalize_trig_arguments(expr: &Expr) -> Expr {
  let mapped = crate::syntax::map_children(expr, &normalize_trig_arguments);
  if let Some((name, arg)) = extract_trig(&mapped) {
    call1(name, distribute_trig_argument(&arg))
  } else {
    mapped
  }
}

fn contains_reciprocal_trig(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      matches!(name.as_str(), "Sec" | "Csc" | "Sech" | "Csch")
        || args.iter().any(contains_reciprocal_trig)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_reciprocal_trig(left) || contains_reciprocal_trig(right)
    }
    Expr::UnaryOp { operand, .. } => contains_reciprocal_trig(operand),
    Expr::List(items) => items.iter().any(contains_reciprocal_trig),
    _ => false,
  }
}

/// Keep a common reciprocal factor outside a linearized trig sum. Mixed
/// reciprocal powers remain expanded, as they do in Wolfram's result.
fn factor_reduced_reciprocals(expr: Expr) -> Result<Expr, InterpreterError> {
  if let Expr::List(items) = &expr {
    return Ok(Expr::List(
      items
        .iter()
        .cloned()
        .map(factor_reduced_reciprocals)
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    ));
  }
  if !contains_reciprocal_trig(&expr) {
    return Ok(expr);
  }
  let factored = crate::evaluator::evaluate_function_call_ast(
    "Factor",
    std::slice::from_ref(&expr),
  )?;

  match normalize_reduced_factored_sum(&factored, true) {
    Some(normalized) => crate::evaluator::evaluate_expr_to_expr(&normalized),
    None => Ok(expr),
  }
}

fn normalize_reduced_factored_sum(
  expr: &Expr,
  require_reciprocal: bool,
) -> Option<Expr> {
  if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left,
    right,
  } = expr
  {
    return Some(div2(
      normalize_reduced_factored_sum(left, require_reciprocal)?,
      (**right).clone(),
    ));
  }
  let mut factors = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![(**left).clone(), (**right).clone()],
    _ => return None,
  };
  if require_reciprocal && !factors.iter().any(contains_reciprocal_trig) {
    return None;
  }
  let index = factors.iter().position(|factor| {
    matches!(factor, Expr::FunctionCall { name, .. } if name == "Plus")
      && !contains_reciprocal_trig(factor)
  })?;
  let mut terms = Vec::new();
  collect_plus_terms(&factors[index], &mut terms);
  // Constants do not determine the sign of the trigonometric numerator.
  let leading = terms
    .iter()
    .find(|term| !matches!(term, Expr::Integer(_) | Expr::Real(_)))?;
  if term_is_negative(leading) {
    factors[index] = plus(terms.into_iter().map(negate_expr).collect());
    factors.push(Expr::Integer(-1));
  }
  Some(times(factors))
}

fn factor_reduced_numeric_content(
  expr: Expr,
) -> Result<Expr, InterpreterError> {
  if let Expr::List(items) = &expr {
    return Ok(Expr::List(
      items
        .iter()
        .cloned()
        .map(factor_reduced_numeric_content)
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    ));
  }
  let (mut num, mut den) =
    crate::functions::polynomial_ast::together::extract_num_den(&expr);
  let mut den_terms = Vec::new();
  collect_plus_terms(&den, &mut den_terms);
  let flip_den = den_terms
    .iter()
    .find(|term| !matches!(term, Expr::Integer(_) | Expr::Real(_)))
    .is_some_and(term_is_negative);
  if flip_den {
    num = crate::evaluator::evaluate_expr_to_expr(&negate_expr(num))?;
    den = crate::evaluator::evaluate_expr_to_expr(&plus(
      den_terms.into_iter().map(negate_expr).collect(),
    ))?;
  }
  let factored = crate::evaluator::evaluate_function_call_ast(
    "FactorTerms",
    &[num.clone()],
  )?;
  let factored = crate::evaluator::evaluate_expr_to_expr(&factored)?;
  let Some(normalized) = normalize_reduced_factored_sum(&factored, false)
  else {
    return if flip_den {
      crate::evaluator::evaluate_expr_to_expr(&div2(num, den))
    } else {
      Ok(expr)
    };
  };
  crate::evaluator::evaluate_expr_to_expr(&div2(normalized, den))
}

/// Recursively apply TrigReduce.
fn trig_reduce_recursive(expr: &Expr) -> Expr {
  match expr {
    // Handle Times[...] — look for products of trig functions
    Expr::FunctionCall { name, args } if name == "Times" => {
      trig_reduce_product(args)
    }
    // Handle BinaryOp Times — two-factor product
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let l = trig_reduce_recursive(left);
      let r = trig_reduce_recursive(right);
      reduce_two_factor_product(&l, &r)
    }
    // Handle Power[Sin[x], n] or Power[Cos[x], n]
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      let base = trig_reduce_recursive(left);
      if let Expr::Integer(n) = right.as_ref()
        && *n >= 2
        && let Some(result) = reduce_trig_power(&base, *n)
      {
        return result;
      }
      pow2(base, trig_reduce_recursive(right))
    }
    // Recurse into other structures
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(trig_reduce_recursive).collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      trig_reduce_recursive(left),
      trig_reduce_recursive(right),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(trig_reduce_recursive(operand)),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(trig_reduce_recursive).collect())
    }
    _ => expr.clone(),
  }
}

/// Distribute rational multiples of sums in trig arguments, preserving
/// symbolic products and powers. Delegate the distribution to Distribute.
fn distribute_trig_argument(expr: &Expr) -> Expr {
  let (head, args) = match expr {
    Expr::FunctionCall { name, args } => (name.clone(), args.to_vec()),
    _ => match crate::functions::list_helpers_ast::expr_to_head_args(expr) {
      Some(parts) => parts,
      None => return expr.clone(),
    },
  };
  if head == "Plus" {
    return plus(args.iter().map(distribute_trig_argument).collect());
  }
  if head != "Times" {
    return expr.clone();
  }
  let mut sums = 0;
  for arg in &args {
    if crate::functions::list_helpers_ast::get_expr_head_str(arg) == "Plus" {
      sums += 1;
    } else {
      let Ok(value) = crate::evaluator::evaluate_expr_to_expr(arg) else {
        return expr.clone();
      };
      if !matches!(value, Expr::Integer(_) | Expr::BigInteger(_))
        && !matches!(&value, Expr::FunctionCall { name, .. } if name == "Rational")
      {
        return expr.clone();
      }
    }
  }
  if sums != 1 {
    return expr.clone();
  }
  call(
    "Distribute",
    vec![expr.clone(), id_expr("Plus"), id_expr("Times")],
  )
}

/// Handle Times[a1, a2, ...] — find pairs of trig functions to reduce.
fn trig_reduce_product(factors: &[Expr]) -> Expr {
  let mut reduced: Vec<Expr> =
    factors.iter().map(trig_reduce_recursive).collect();

  // Repeatedly try to find and reduce pairs of trig functions
  let mut changed = true;
  while changed {
    changed = false;
    for i in 0..reduced.len() {
      for j in (i + 1)..reduced.len() {
        if let Some(result) = try_reduce_trig_pair(&reduced[i], &reduced[j]) {
          // Replace i with the result, remove j
          let mut new_factors = Vec::new();
          for (k, f) in reduced.iter().enumerate() {
            if k == i {
              new_factors.push(result.clone());
            } else if k != j {
              new_factors.push(f.clone());
            }
          }
          reduced = new_factors;
          changed = true;
          break;
        }
      }
      if changed {
        break;
      }
    }
  }

  if reduced.len() == 1 {
    reduced.pop().unwrap()
  } else {
    times(reduced)
  }
}

/// Try to reduce product of two terms using product-to-sum identities.
fn reduce_two_factor_product(a: &Expr, b: &Expr) -> Expr {
  if let Some(result) = try_reduce_trig_pair(a, b) {
    return result;
  }
  // Check if either factor is a trig power
  if let Some(result) = try_reduce_with_power(a, b) {
    return result;
  }
  if let Some(result) = try_reduce_with_power(b, a) {
    return result;
  }
  times2(a.clone(), b.clone())
}

fn trig_quotient_parts(
  name: &str,
) -> Option<(&'static str, &'static str, &'static str)> {
  match name {
    "Tan" => Some(("Sin", "Cos", "Sec")),
    "Cot" => Some(("Cos", "Sin", "Csc")),
    "Tanh" => Some(("Sinh", "Cosh", "Sech")),
    "Coth" => Some(("Cosh", "Sinh", "Csch")),
    _ => None,
  }
}

/// Try product-to-sum for Sin[a]*Cos[b], Sin[a]*Sin[b], Cos[a]*Cos[b].
fn try_reduce_trig_pair(a: &Expr, b: &Expr) -> Option<Expr> {
  let (a_name, a_arg) = extract_trig(a)?;
  let (b_name, b_arg) = extract_trig(b)?;

  // Reduce quotient functions through the same numerator identities as
  // Sin/Cos and Sinh/Cosh. With two quotients, reduce the denominator pair
  // as well; with one, preserve its reciprocal function (Sec, Csc, ...).
  let aq = trig_quotient_parts(a_name);
  let bq = trig_quotient_parts(b_name);
  if aq.is_some() || bq.is_some() {
    let an = call1(aq.map_or(a_name, |q| q.0), a_arg.clone());
    let bn = call1(bq.map_or(b_name, |q| q.0), b_arg.clone());
    let numerator = try_reduce_trig_pair(&an, &bn)?;
    return Some(match (aq, bq) {
      (Some((_, ad, _)), Some((_, bd, _))) => {
        let denominator =
          try_reduce_trig_pair(&call1(ad, a_arg), &call1(bd, b_arg))?;
        div2(numerator, denominator)
      }
      (Some((_, _, reciprocal)), None) => {
        times2(numerator, call1(reciprocal, a_arg))
      }
      (None, Some((_, _, reciprocal))) => {
        times2(numerator, call1(reciprocal, b_arg))
      }
      (None, None) => unreachable!(),
    });
  }

  let sum = plus2(a_arg.clone(), b_arg.clone());
  let diff = minus2(a_arg.clone(), b_arg.clone());

  let half = |e: Expr| -> Expr { div2(e, Expr::Integer(2)) };

  let sin = |e: Expr| -> Expr { call1("Sin", e) };
  let cos = |e: Expr| -> Expr { call1("Cos", e) };
  let sinh = |e: Expr| -> Expr { call1("Sinh", e) };
  let cosh = |e: Expr| -> Expr { call1("Cosh", e) };

  match (a_name, b_name) {
    // Sin[a]*Cos[b] = (Sin[a+b] + Sin[a-b])/2
    ("Sin", "Cos") | ("Cos", "Sin") => {
      let (sin_arg, cos_arg) = if a_name == "Sin" {
        (a_arg, b_arg)
      } else {
        (b_arg, a_arg)
      };
      let s = plus2(sin_arg.clone(), cos_arg.clone());
      let d = minus2(sin_arg, cos_arg);
      let result = plus2(sin(s), sin(d));
      Some(half(result))
    }
    // Cos[a]*Cos[b] = (Cos[a-b] + Cos[a+b])/2
    ("Cos", "Cos") => {
      let result = plus2(cos(diff), cos(sum));
      Some(half(result))
    }
    // Sin[a]*Sin[b] = (Cos[a-b] - Cos[a+b])/2
    ("Sin", "Sin") => {
      let result = minus2(cos(diff), cos(sum));
      Some(half(result))
    }
    // Sinh[a]*Cosh[b] = (Sinh[a+b] + Sinh[a-b])/2
    ("Sinh", "Cosh") | ("Cosh", "Sinh") => {
      let (sinh_arg, cosh_arg) = if a_name == "Sinh" {
        (a_arg, b_arg)
      } else {
        (b_arg, a_arg)
      };
      let s = plus2(sinh_arg.clone(), cosh_arg.clone());
      let d = minus2(sinh_arg, cosh_arg);
      let result = plus2(sinh(s), sinh(d));
      Some(half(result))
    }
    // Cosh[a]*Cosh[b] = (Cosh[a-b] + Cosh[a+b])/2
    ("Cosh", "Cosh") => {
      let result = plus2(cosh(diff), cosh(sum));
      Some(half(result))
    }
    // Sinh[a]*Sinh[b] = (Cosh[a+b] - Cosh[a-b])/2
    ("Sinh", "Sinh") => {
      let result = minus2(cosh(sum), cosh(diff));
      Some(half(result))
    }
    _ => None,
  }
}

/// Reduce trig power: Sin[x]^n, Cos[x]^n and the hyperbolic Sinh/Cosh forms.
fn reduce_trig_power(base: &Expr, n: i128) -> Option<Expr> {
  let (trig_name, arg) = extract_trig(base)?;
  if let Some((numerator, denominator, _)) = trig_quotient_parts(trig_name) {
    return Some(div2(
      reduce_trig_power(&call1(numerator, arg.clone()), n)?,
      reduce_trig_power(&call1(denominator, arg), n)?,
    ));
  }
  if !matches!(trig_name, "Sin" | "Cos" | "Sinh" | "Cosh") {
    return None;
  }

  // Use the power-reduction formulas directly. The circular forms:
  // For even n:
  //   cos^n(x) = 1/2^n * C(n,n/2) + 2/2^n * sum_{k=0}^{n/2-1} C(n,k) cos((n-2k)x)
  //   sin^n(x) = 1/2^n * C(n,n/2) + 2/2^n * sum_{k=0}^{n/2-1} (-1)^(n/2-k) C(n,k) cos((n-2k)x)
  // For odd n:
  //   cos^n(x) = 2/2^n * sum_{k=0}^{(n-1)/2} C(n,k) cos((n-2k)x)
  //   sin^n(x) = 2/2^n * sum_{k=0}^{(n-1)/2} (-1)^((n-1)/2-k) C(n,k) sin((n-2k)x)
  // The hyperbolic forms mirror these with cosh/sinh, all cosh coefficients
  // positive; sinh^n carries a (-1)^k weight per term and a (-1)^(n/2) constant.

  use num_bigint::BigInt;
  use num_traits::{One, Signed};
  // The coefficients are binomials over 2^n, far past machine integers for
  // large n; past this the expansion is too long to be of use.
  if !(0..=100_000).contains(&n) {
    return None;
  }
  let is_cos = matches!(trig_name, "Cos" | "Cosh");
  let hyperbolic = matches!(trig_name, "Sinh" | "Cosh");
  let nu = n as usize;
  let denom = BigInt::one() << nu; // 2^n

  let make_int_times_arg = |coeff: i128, m: i128| -> Expr {
    if m == 1 {
      arg.clone()
    } else {
      times2(Expr::Integer(coeff), arg.clone())
    }
  };

  // Collect (numerator_coeff, trig_expr_or_None_for_constant) pairs
  let mut num_terms: Vec<(BigInt, Option<Expr>)> = Vec::new();

  let half_n = nu / 2;
  let trig_fn = if nu.is_multiple_of(2) {
    // Even power. Constant term: C(n, n/2), negated for sinh^n when n/2 is odd.
    let binom = binomial_coeff_big(n, half_n as i128);
    let const_sign = if !is_cos && hyperbolic && !half_n.is_multiple_of(2) {
      -1
    } else {
      1
    };
    num_terms.push((const_sign * binom, None));
    if hyperbolic { "Cosh" } else { "Cos" }
  } else {
    // Odd power — the base function is preserved.
    trig_name
  };

  for k in 0..nu - half_n {
    let m = n - 2 * k as i128;
    let binom_val = binomial_coeff_big(n, k as i128);
    let coeff = 2 * binom_val;
    // cos/cosh terms are all positive; sin uses (-1)^(n/2 - k) while sinh uses
    // (-1)^k.
    let sign = if is_cos {
      1
    } else if hyperbolic {
      if k.is_multiple_of(2) { 1 } else { -1 }
    } else if (half_n - k).is_multiple_of(2) {
      1
    } else {
      -1
    };
    let trig_arg = make_int_times_arg(m, m);
    let trig_call = call1(trig_fn, trig_arg);
    num_terms.push((sign * coeff, Some(trig_call)));
  }

  // Compute GCD of all numerator coefficients and denom to simplify the fraction
  // The denominator is a power of two, so the GCD is the smallest power of
  // two among the coefficients' factors.
  let shift = num_terms
    .iter()
    .filter_map(|(c, _)| c.trailing_zeros())
    .fold(nu as u64, u64::min);
  let g = BigInt::one() << shift;
  let reduced_denom = &denom / &g;

  // Build numerator terms with reduced coefficients
  let mut terms: Vec<Expr> = Vec::new();
  for (c, trig_opt) in num_terms {
    let reduced_c = c / &g;
    match trig_opt {
      None => {
        // Constant term
        terms.push(bigint_to_expr(reduced_c));
      }
      Some(trig_call) => {
        if reduced_c.is_one() {
          terms.push(trig_call);
        } else if reduced_c.is_negative() && (-&reduced_c).is_one() {
          terms.push(times2(Expr::Integer(-1), trig_call));
        } else {
          terms.push(times2(bigint_to_expr(reduced_c), trig_call));
        }
      }
    }
  }

  let numerator = if terms.len() == 1 {
    terms.pop().unwrap()
  } else {
    plus(terms)
  };

  if reduced_denom.is_one() {
    Some(numerator)
  } else {
    Some(div2(numerator, bigint_to_expr(reduced_denom)))
  }
}

fn try_reduce_with_power(a: &Expr, b: &Expr) -> Option<Expr> {
  // Check if a is Sin[x]^n or Cos[x]^n
  if let Expr::BinaryOp {
    op: BinaryOperator::Power,
    left,
    right,
  } = a
    && let Expr::Integer(n) = right.as_ref()
    && *n >= 2
    && let Some(reduced_power) = reduce_trig_power(left, *n)
  {
    return Some(reduce_two_factor_product(&reduced_power, b));
  }
  None
}

/// Extract trig function name and argument.
fn extract_trig(expr: &Expr) -> Option<(&str, Expr)> {
  match expr {
    Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(
          name.as_str(),
          "Sin"
            | "Cos"
            | "Tan"
            | "Cot"
            | "Sec"
            | "Csc"
            | "Sinh"
            | "Cosh"
            | "Tanh"
            | "Coth"
            | "Sech"
            | "Csch"
        ) =>
    {
      Some((name.as_str(), args[0].clone()))
    }
    _ => None,
  }
}

/// Returns true if the expression contains a Real (machine-precision)
/// number anywhere in the tree. Used to distinguish exact symbolic
/// arguments from inexact ones that should evaluate numerically.
fn contains_inexact_real_log(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::UnaryOp { operand, .. } => contains_inexact_real_log(operand),
    Expr::BinaryOp { left, right, .. } => {
      contains_inexact_real_log(left) || contains_inexact_real_log(right)
    }
    Expr::FunctionCall { args, .. } => {
      args.iter().any(contains_inexact_real_log)
    }
    _ => false,
  }
}

/// Values of the inverse circular/hyperbolic functions and of the complex
/// component functions at the infinities (`ArcSin[Infinity]` is
/// `-I Infinity`, `Re[ComplexInfinity]` is `Indeterminate`, …), and of the
/// two-argument `ArcTan` with one infinite coordinate.
pub fn infinite_argument_value(name: &str, args: &[Expr]) -> Option<Expr> {
  if !matches!(
    name,
    "ArcTan"
      | "ArcSin"
      | "ArcCos"
      | "ArcSec"
      | "ArcCsc"
      | "ArcCot"
      | "ArcCoth"
      | "ArcCsch"
      | "ArcTanh"
      | "Arg"
      | "Re"
      | "Im"
      | "Conjugate"
  ) {
    return None;
  }
  #[derive(PartialEq)]
  enum Inf {
    Pos,
    Neg,
    Complex,
  }
  // Recognized structurally: rendering a large argument to text only to
  // compare it with "Infinity" dominated Re/Im of big expressions.
  fn classify(e: &Expr) -> Option<Inf> {
    let negate = |inf: Inf| match inf {
      Inf::Pos => Inf::Neg,
      Inf::Neg => Inf::Pos,
      Inf::Complex => Inf::Complex,
    };
    match e {
      Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
        Some(Inf::Pos)
      }
      Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity" => {
        Some(Inf::Complex)
      }
      Expr::FunctionCall { name, args } if name == "DirectedInfinity" => {
        match args.as_slice() {
          [] => Some(Inf::Complex),
          [Expr::Integer(1)] => Some(Inf::Pos),
          [Expr::Integer(-1)] => Some(Inf::Neg),
          _ => None,
        }
      }
      // -Infinity in its other stored forms (Times[-1, Infinity], …).
      Expr::FunctionCall { name, args } if name == "Times" => {
        match args.as_slice() {
          [Expr::Integer(-1), x] | [x, Expr::Integer(-1)] => {
            classify(x).map(negate)
          }
          _ => None,
        }
      }
      Expr::BinaryOp {
        op: crate::syntax::BinaryOperator::Times,
        left,
        right,
      } => match (left.as_ref(), right.as_ref()) {
        (Expr::Integer(-1), x) | (x, Expr::Integer(-1)) => {
          classify(x).map(negate)
        }
        _ => None,
      },
      Expr::UnaryOp {
        op: crate::syntax::UnaryOperator::Minus,
        operand,
      } => classify(operand).map(negate),
      _ => None,
    }
  }
  let value = |s: &str| {
    crate::syntax::string_to_expr(s)
      .and_then(|e| crate::evaluator::evaluate_expr_to_expr(&e))
      .ok()
  };
  if name == "ArcTan" && args.len() == 2 {
    // ArcTan[x, y] with exactly one infinite real coordinate.
    let real_sign = |e: &Expr| {
      crate::functions::math_ast::try_eval_to_f64(e)
        .filter(|v| v.is_finite())
        .map(|v| v.partial_cmp(&0.0))
    };
    return match (classify(&args[0]), classify(&args[1])) {
      (Some(Inf::Pos), None) => real_sign(&args[1]).map(|_| Expr::Integer(0)),
      (Some(Inf::Neg), None) => match real_sign(&args[1])? {
        Some(std::cmp::Ordering::Less) => value("-Pi"),
        Some(_) => value("Pi"),
        None => None,
      },
      (None, Some(Inf::Pos)) => real_sign(&args[0]).and_then(|_| value("Pi/2")),
      (None, Some(Inf::Neg)) => {
        real_sign(&args[0]).and_then(|_| value("-Pi/2"))
      }
      _ => None,
    };
  }
  if args.len() != 1 {
    return None;
  }
  let inf = classify(&args[0])?;
  let result = match (name, inf) {
    ("ArcSin", Inf::Pos) | ("ArcCos", Inf::Neg) => "-I Infinity",
    ("ArcSin", Inf::Neg) | ("ArcCos", Inf::Pos) => "I Infinity",
    ("ArcSin" | "ArcCos", Inf::Complex) => "ComplexInfinity",
    ("ArcSec", _) => "Pi/2",
    ("ArcCsc" | "ArcCot" | "ArcCoth" | "ArcCsch", Inf::Complex) => "0",
    ("ArcTanh", Inf::Pos) => "-I Pi/2",
    ("ArcTanh", Inf::Neg) => "I Pi/2",
    ("Arg", Inf::Pos) => "0",
    ("Arg", Inf::Neg) => "Pi",
    ("Re" | "Im", Inf::Complex) => "Indeterminate",
    ("Conjugate", Inf::Complex) => "ComplexInfinity",
    _ => return None,
  };
  value(result)
}

/// `ArcSec` and `ArcCsc` of an interval that reaches into (-1, 1), where they
/// have no real values: `inverse` (`ArcCos` or `ArcSin`) of its reciprocal,
/// left as it is.
fn interval_via_reciprocal(
  inverse: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::FunctionCall { name, args: spans } = arg else {
    return None;
  };
  let reaches_inside = name == "Interval"
    && spans.iter().any(|span| {
      matches!(span, Expr::List(ends) if ends.len() == 2
      && ends.iter().any(|e| {
        try_eval_to_f64(e).is_some_and(|v| v.abs() < 1.0)
      }))
    });
  reaches_inside.then(|| {
    crate::evaluator::evaluate_function_call_ast(
      "Power",
      &[arg.clone(), Expr::Integer(-1)],
    )
    .map(|reciprocal| call1(inverse, reciprocal))
  })
}
