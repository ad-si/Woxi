use super::*;
use crate::functions::math_ast::{
  expr_to_f64, expr_to_i128, expr_to_rational, gcd_bigint,
};

/// MinimalPolynomial[α, x] - Computes the minimal polynomial of an algebraic number α
/// in the variable x.
pub fn minimal_polynomial_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let result = minimal_polynomial_core(args)?;
  // Only a number that is not explicitly algebraic is reported; one this
  // implementation merely cannot reduce (Sin[Pi/7]) stays quiet.
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "MinimalPolynomial")
    && !is_explicit_algebraic(&args[0])
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "MinimalPolynomial::nalg: ",
      &args[0],
      " is not an explicit algebraic number.",
    ));
  }
  Ok(result)
}

/// [`minimal_polynomial_ast`] without the `::nalg` report, for callers that
/// only probe whether a number is algebraic (`AlgebraicIntegerQ`,
/// `NumberFieldDiscriminant`, which reports under its own name).
pub fn minimal_polynomial_core(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "MinimalPolynomial expects exactly 2 arguments".into(),
    ));
  }

  let alpha = &args[0];
  // The polynomial is built in a symbol; any other second argument (a
  // number, a compound expression, even an algebraic number) is plugged
  // into the polynomial afterward, like `MinimalPolynomial[α][x]`.
  const PLACEHOLDER: &str = "MinimalPolynomial`x$";
  let (var, substitute) = match &args[1] {
    Expr::Identifier(name) => (name.clone(), None),
    other => (PLACEHOLDER.to_string(), Some(other)),
  };

  if let Some(poly) = radical_minimal_polynomial(alpha, &var)? {
    return match substitute {
      Some(value) => crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_variable(&poly, &var, value),
      ),
      None => Ok(poly),
    };
  }

  // Try to compute the minimal polynomial coefficients
  match compute_minpoly_coeffs(alpha)? {
    Some(coeffs) => {
      // A minimal polynomial is always square-free. The resultant-based
      // construction can return a perfect power (e.g. (x^2+2)^2 for the
      // complex product I*Sqrt[2], where no real numeric value was available
      // to pick the irreducible factor); reduce it to the square-free part.
      // The pairwise resultant composition can also return a reducible
      // annihilating polynomial (degree 8 for Sqrt[2] + Sqrt[3] +
      // 3 (1 + Sqrt[2]), whose minimal polynomial has degree 4); keep the
      // irreducible factor alpha satisfies.
      let coeffs = refine_minimal_coeffs(alpha, &make_square_free(&coeffs));
      let mut poly = coeffs_to_expr(&coeffs, &var);
      if let Some(value) = substitute {
        poly = crate::syntax::substitute_variable(&poly, &var, value);
      }
      let simplified = crate::evaluator::evaluate_expr_to_expr(&poly)?;
      Ok(simplified)
    }
    None => Ok(unevaluated("MinimalPolynomial", args)),
  }
}

/// The minimal polynomial of `r + c y` for rationals `r` and `c` and a
/// product `y` of rational powers of positive rationals: `y^n` is rational
/// for the common denominator `n` of the exponents of the primes in `y`, and
/// for no smaller power, so `x^n - y^n` has no factors. A single root of a
/// negative number is treated the same way where that holds. Only a large
/// `n` is left to this; the others have the general way.
fn radical_minimal_polynomial(
  alpha: &Expr,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::math_ast::{expr_to_rational, make_rational};
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let (rationals, others): (Vec<Expr>, Vec<Expr>) =
    super::collect_additive_terms(alpha)
      .into_iter()
      .partition(|t| expr_to_rational(t).is_some());
  let [radical] = others.as_slice() else {
    return Ok(None);
  };
  let mut scale: Vec<Expr> = Vec::new();
  // The exponents of the primes, as fractions.
  let mut primes: std::collections::BTreeMap<u128, (i128, i128)> =
    std::collections::BTreeMap::new();
  let mut of_negative = None;
  let mut roots = 0;
  for factor in super::collect_multiplicative_factors(radical) {
    if expr_to_rational(&factor).is_some() {
      scale.push(factor);
      continue;
    }
    let Some((base, exponent)) =
      crate::functions::symbolic_sums::as_power(&factor)
    else {
      return Ok(None);
    };
    let (Some((n, d)), Some((p, q))) =
      (expr_to_rational(&base), expr_to_rational(&exponent))
    else {
      return Ok(None);
    };
    roots += 1;
    if n < 0 {
      of_negative = Some((p, q));
    }
    for (number, sign) in [(n.unsigned_abs(), 1), (d.unsigned_abs(), -1)] {
      let Some(factors) =
        crate::functions::math_ast::prime_factorization_u128(number)
      else {
        return Ok(None);
      };
      for (prime, count) in factors {
        let (a, b) = primes.get(&prime).copied().unwrap_or((0, 1));
        let Some(top) = p.checked_mul(sign * i128::from(count)) else {
          return Ok(None);
        };
        let sum = (|| {
          rat_reduce_checked(
            a.checked_mul(q)?.checked_add(top.checked_mul(b)?)?,
            b.checked_mul(q)?,
          )
        })();
        let Some(sum) = sum else {
          return Ok(None);
        };
        primes.insert(prime, sum);
      }
    }
  }
  let mut degree: i128 = 1;
  for (_, b) in primes.values() {
    let Some(next) = (degree / gcd_i128(degree, *b)).checked_mul(*b) else {
      return Ok(None);
    };
    degree = next;
  }
  if degree <= RAD_MAX_DEGREE as i128 || degree > 2000 {
    return Ok(None);
  }
  if let Some((_, q)) = of_negative
    && (roots > 1 || q != degree || degree % 4 == 0)
  {
    return Ok(None);
  }
  let power = if of_negative.is_some_and(|(p, _)| p % 2 != 0) {
    Expr::Integer(-1)
  } else {
    Expr::Integer(1)
  };
  let mut value = vec![power];
  for (prime, (a, b)) in &primes {
    let Ok(prime) = i128::try_from(*prime) else {
      return Ok(None);
    };
    value.push(pow(
      Expr::Integer(prime),
      make_rational(a * (degree / b), 1),
    ));
  }
  // (x - r)^n - c^n y^n, without denominators.
  let n = Expr::Integer(degree);
  let shifted = plus2(id_expr(var), neg1(plus(rationals)));
  let polynomial = eval(call1(
    "Expand",
    minus2(
      pow(shifted, n.clone()),
      times2(pow(times(scale), n), times(value)),
    ),
  ))?;
  let whole = eval(call1("Numerator", call1("Together", polynomial)))?;
  eval(call1("Expand", whole)).map(Some)
}

fn rat_reduce_checked(n: i128, d: i128) -> Option<(i128, i128)> {
  let g = gcd_i128(n, d);
  (g != 0).then(|| (n / g, d / g))
}

/// Whether `e` is built from rationals, `I`, rational powers, `Root` /
/// `AlgebraicNumber` objects and trigonometric values at rational multiples
/// of Pi — WL's explicit algebraic numbers. Symbols, transcendental
/// constants (Pi, E), machine reals, infinities and other functions are not.
fn is_explicit_algebraic(e: &Expr) -> bool {
  let is_rational = |x: &Expr| {
    matches!(x, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(x, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let rational_multiple_of_pi = |x: &Expr| {
    matches!(
      crate::evaluator::evaluate_expr_to_expr(&div2(
        x.clone(),
        const_expr("Pi")
      )),
      Ok(ref r) if is_rational(r)
    )
  };
  match e {
    _ if is_rational(e) => true,
    Expr::Identifier(s) | Expr::Constant(s) => s == "I",
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" | "Times" | "Complex" => args.iter().all(is_explicit_algebraic),
      "Power" if args.len() == 2 => {
        is_explicit_algebraic(&args[0]) && is_rational(&args[1])
      }
      "Sqrt" | "CubeRoot" if args.len() == 1 => is_explicit_algebraic(&args[0]),
      "Surd" if args.len() == 2 => {
        is_explicit_algebraic(&args[0]) && is_rational(&args[1])
      }
      "Root" | "AlgebraicNumber" => true,
      "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" if args.len() == 1 => {
        rational_multiple_of_pi(&args[0])
      }
      _ => false,
    },
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_explicit_algebraic(left) && is_rational(right),
    Expr::BinaryOp { left, right, .. } => {
      is_explicit_algebraic(left) && is_explicit_algebraic(right)
    }
    Expr::UnaryOp { operand, .. } => is_explicit_algebraic(operand),
    _ => false,
  }
}

/// MinimalPolynomial[α] — the minimal polynomial returned as a pure function
/// of `#1`, e.g. `MinimalPolynomial[Sqrt[2]]` → `-2 + #1^2 &`. Computed via the
/// two-argument form in a private dummy variable, then rewritten to `Slot[1]`.
pub fn minimal_polynomial_pure_ast(
  alpha: &Expr,
) -> Result<Expr, InterpreterError> {
  let dummy = "WoxiMinimalPolynomialDummyVar";
  let poly = minimal_polynomial_ast(&[alpha.clone(), id_expr(dummy)])?;
  // If the two-argument form could not reduce α, keep the call unevaluated.
  if matches!(&poly, Expr::FunctionCall { name, .. } if name == "MinimalPolynomial")
  {
    return Ok(unevaluated(
      "MinimalPolynomial",
      std::slice::from_ref(alpha),
    ));
  }
  Ok(Expr::Function {
    body: Box::new(replace_identifier_with_slot1(&poly, dummy)),
  })
}

/// RootReduce[α] — reduce an algebraic number to canonical form. Rationals
/// stay rational, degree-2 numbers are returned as a simplified radical, and
/// higher-degree numbers become a `Root[minpoly &, k, 0]` object (matching
/// wolframscript, which only uses radicals up to quadratics).
pub fn root_reduce_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("RootReduce", args));
  }
  let alpha = &args[0];

  // A list, or any expression that is not itself a number, has its parts
  // reduced: RootReduce[{3/2 + Sqrt[13]/2}] is {(3 + Sqrt[13])/2}.
  let is_numeric = |e: &Expr| {
    matches!(
      crate::evaluator::evaluate_function_call_ast("NumericQ", std::slice::from_ref(e)),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  };
  match alpha {
    Expr::List(items) => {
      return Ok(Expr::List(
        items
          .iter()
          .map(|i| root_reduce_ast(std::slice::from_ref(i)))
          .collect::<Result<Vec<_>, _>>()?
          .into(),
      ));
    }
    Expr::FunctionCall { name, args: inner }
      if !is_numeric(alpha) && name != "Root" && !inner.is_empty() =>
    {
      let reduced = inner
        .iter()
        .map(|i| root_reduce_ast(std::slice::from_ref(i)))
        .collect::<Result<Vec<_>, _>>()?;
      // The call was evaluated already: its messages are not repeated.
      return crate::quietly(|| {
        crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
          name: name.clone(),
          args: reduced.into(),
        })
      });
    }
    _ => {}
  }

  // Rationals reduce to themselves; an existing Root object is already reduced.
  match alpha {
    Expr::Integer(_) | Expr::BigInteger(_) => return Ok(alpha.clone()),
    Expr::FunctionCall { name, .. } if name == "Rational" || name == "Root" => {
      return Ok(alpha.clone());
    }
    _ => {}
  }

  // The minimal polynomial gives the degree and the annihilating polynomial.
  // compute_minpoly_coeffs can return a reducible (square-free) annihilating
  // polynomial for nested radicals — e.g. x^4 - 6 x^2 + 1 for Sqrt[3+2Sqrt[2]],
  // which factors as (x^2-2x-1)(x^2+2x-1). Factor it and keep only the
  // irreducible factor α actually satisfies, so the true minimal degree is used.
  // A non-algebraic argument (Pi, Sin[1], a free symbol, …) is returned
  // unchanged, matching wolframscript.
  let coeffs = match compute_minpoly_coeffs(alpha)? {
    Some(c) => refine_minimal_coeffs(alpha, &make_square_free(&c)),
    None => return Ok(alpha.clone()),
  };
  let degree = coeffs.len().saturating_sub(1);
  let target = root_reduce_numeric(alpha);

  // Degree 1 → the rational root -c0/c1. Verify it numerically matches α; a
  // mismatch means the annihilating polynomial did not capture α (e.g. an
  // odd root of a negative number), so leave α unchanged rather than emit a
  // wrong value.
  if degree <= 1 {
    if coeffs.len() < 2 || coeffs[1] == 0 {
      return Ok(alpha.clone());
    }
    let val = crate::evaluator::evaluate_expr_to_expr(&call(
      "Rational",
      vec![Expr::Integer(-coeffs[0]), Expr::Integer(coeffs[1])],
    ))?;
    match (target, root_reduce_numeric(&val)) {
      (Some(t), Some(v)) if !complex_close(t, v) => return Ok(alpha.clone()),
      _ => {}
    }
    return Ok(val);
  }

  // Degree 2 → a simplified radical (-c1 ± Sqrt[c1^2 - 4 c0 c2]) / (2 c2),
  // choosing the sign whose value matches α numerically.
  if degree == 2 {
    let (c0, c1, c2) = (coeffs[0], coeffs[1], coeffs[2]);
    let disc = c1 * c1 - 4 * c0 * c2;
    // The root (p + q Sqrt[d])/r in lowest terms, its numerator expanded:
    // `RootReduce[6 + 2 Sqrt[5]]` is `6 + 2*Sqrt[5]`,
    // `RootReduce[3/(1 + Sqrt[5])]` is `(-3 + 3*Sqrt[5])/4`.
    if let Some((k, d)) = square_part(disc.unsigned_abs()) {
      for sign in [1i128, -1] {
        let (mut p, mut q, mut r) = (-c1, sign * k as i128, 2 * c2);
        if r < 0 {
          (p, q, r) = (-p, -q, -r);
        }
        let g = gcd_i128(gcd_i128(p.abs(), q.abs()), r);
        if g > 1 {
          (p, q, r) = (p / g, q / g, r / g);
        }
        let radicand = if disc < 0 { -(d as i128) } else { d as i128 };
        let numerator = plus2(
          Expr::Integer(p),
          times2(Expr::Integer(q), call1("Sqrt", Expr::Integer(radicand))),
        );
        let candidate = crate::evaluator::evaluate_expr_to_expr(&times2(
          call("Rational", vec![Expr::Integer(1), Expr::Integer(r)]),
          numerator,
        ))?;
        match (target, root_reduce_numeric(&candidate)) {
          (Some(t), Some(v)) if complex_close(t, v) => return Ok(candidate),
          (None, _) if sign == 1 => return Ok(candidate),
          _ => {}
        }
      }
      return Ok(alpha.clone());
    }
    for sign in [1i128, -1] {
      let sqrt_disc = call1("Sqrt", Expr::Integer(disc));
      let signed = if sign == 1 {
        sqrt_disc
      } else {
        times2(Expr::Integer(-1), sqrt_disc)
      };
      let numerator = plus2(Expr::Integer(-c1), signed);
      let candidate = div2(numerator, Expr::Integer(2 * c2));
      let simplified =
        crate::evaluator::evaluate_expr_to_expr(&call1("Simplify", candidate))?;
      match (target, root_reduce_numeric(&simplified)) {
        (Some(t), Some(v)) if complex_close(t, v) => return Ok(simplified),
        // With no numeric handle fall back to the principal (+) root.
        (None, _) if sign == 1 => return Ok(simplified),
        _ => {}
      }
    }
    return Ok(alpha.clone());
  }

  // Degree >= 3 → Root[minpoly &, k, 0] with k the index of the root equal to α.
  // Build the pure function from the refined coefficients (not via
  // MinimalPolynomial, whose annihilating polynomial may be reducible).
  let dummy = "WoxiRootReducePureVar";
  let poly =
    crate::evaluator::evaluate_expr_to_expr(&coeffs_to_expr(&coeffs, dummy))?;
  let pure = Expr::Function {
    body: Box::new(replace_identifier_with_slot1(&poly, dummy)),
  };
  if let Some(target) = target {
    for k in 1..=degree {
      let root_k = call("Root", vec![pure.clone(), Expr::Integer(k as i128)]);
      if let Some(v) = root_reduce_numeric(&root_k)
        && complex_close(target, v)
      {
        return Ok(call(
          "Root",
          vec![pure, Expr::Integer(k as i128), Expr::Integer(0)],
        ));
      }
    }
  }
  Ok(alpha.clone())
}

/// Numerically evaluate `expr` to a complex `(re, im)` pair via `N`, or `None`
/// when it does not reduce to a number.
fn root_reduce_numeric(expr: &Expr) -> Option<(f64, f64)> {
  let n = call1("N", expr.clone());
  let ev = crate::evaluator::evaluate_expr_to_expr(&n).ok()?;
  if let Some(r) = crate::functions::math_ast::try_eval_to_f64(&ev) {
    return Some((r, 0.0));
  }
  crate::functions::math_ast::try_extract_complex_float(&ev)
}

/// Whether two complex numbers agree to a tight relative tolerance.
fn complex_close(a: (f64, f64), b: (f64, f64)) -> bool {
  let scale = 1.0 + a.0.abs() + a.1.abs() + b.0.abs() + b.1.abs();
  (a.0 - b.0).abs() < 1e-9 * scale && (a.1 - b.1).abs() < 1e-9 * scale
}

/// Reduce an (already square-free) annihilating polynomial to the irreducible
/// factor that `alpha` actually satisfies, returning its integer coefficients
/// in ascending order. Falls back to the input coefficients when factoring or
/// factor selection is inconclusive.
fn refine_minimal_coeffs(alpha: &Expr, coeffs: &[i128]) -> Vec<i128> {
  if coeffs.len() <= 2 {
    return coeffs.to_vec();
  }
  let var = "WoxiRootReduceFactorVar";
  let poly = coeffs_to_expr(coeffs, var);
  let Ok(factored) =
    crate::evaluator::evaluate_expr_to_expr(&call1("Factor", poly))
  else {
    return coeffs.to_vec();
  };
  let factors = collect_poly_factors(&factored, var);
  if factors.len() <= 1 {
    return coeffs.to_vec();
  }
  let Some((re, im)) = root_reduce_numeric(alpha) else {
    return coeffs.to_vec();
  };
  // The factor that vanishes at `alpha`. What rounding leaves of it is small
  // next to its terms, however large they are.
  let mut best: Option<(f64, Vec<i128>)> = None;
  for f in &factors {
    let Some(c) = factor_int_coeffs(f, var).filter(|c| c.len() >= 2) else {
      continue;
    };
    let size = re.hypot(im);
    let (mut value, mut scale) = ((0.0, 0.0), 0.0);
    for k in c.iter().rev() {
      let k = *k as f64;
      value = (value.0 * re - value.1 * im + k, value.0 * im + value.1 * re);
      scale = scale * size + k.abs();
    }
    let rest = f64::hypot(value.0, value.1) / scale;
    if rest < 1e-9 && best.as_ref().is_none_or(|(b, _)| rest < *b) {
      best = Some((rest, c));
    }
  }
  best.map_or_else(|| coeffs.to_vec(), |(_, c)| c)
}

/// Collect the multiplicative factors of `expr` that involve `var` (unwrapping
/// `Power[base, k]` to its base and ignoring constant factors). Reuses the
/// module's `collect_times_factors` / `expr_contains_identifier` helpers.
fn collect_poly_factors(expr: &Expr, var: &str) -> Vec<Expr> {
  collect_times_factors(expr)
    .iter()
    .map(|f| match f {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        args[0].clone()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        ..
      } => (**left).clone(),
      other => (*other).clone(),
    })
    .filter(|f| rr_contains_identifier(f, var))
    .collect()
}

/// Whether `expr` contains the identifier `name` anywhere.
fn rr_contains_identifier(expr: &Expr, name: &str) -> bool {
  match expr {
    Expr::Identifier(n) => n == name,
    Expr::BinaryOp { left, right, .. } => {
      rr_contains_identifier(left, name) || rr_contains_identifier(right, name)
    }
    Expr::UnaryOp { operand, .. } => rr_contains_identifier(operand, name),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| rr_contains_identifier(a, name))
    }
    Expr::List(items) => items.iter().any(|a| rr_contains_identifier(a, name)),
    _ => false,
  }
}

/// Extract the integer coefficients (ascending order) of a polynomial factor
/// via `CoefficientList`, normalized to a positive leading coefficient with
/// content 1. Returns None when any coefficient is not an integer.
fn factor_int_coeffs(factor: &Expr, var: &str) -> Option<Vec<i128>> {
  let clist = crate::evaluator::evaluate_expr_to_expr(&call(
    "CoefficientList",
    vec![factor.clone(), id_expr(var)],
  ))
  .ok()?;
  let Expr::List(ref items) = clist else {
    return None;
  };
  let mut coeffs: Vec<i128> = Vec::with_capacity(items.len());
  for it in items {
    coeffs.push(expr_to_i128(it)?);
  }
  while coeffs.len() > 1 && *coeffs.last().unwrap() == 0 {
    coeffs.pop();
  }
  if coeffs.is_empty() {
    return None;
  }
  if *coeffs.last().unwrap() < 0 {
    for c in &mut coeffs {
      *c = -*c;
    }
  }
  let mut g = 0i128;
  for &c in &coeffs {
    g = gcd_i128(g, c);
  }
  if g > 1 {
    for c in &mut coeffs {
      *c /= g;
    }
  }
  Some(coeffs)
}

/// Recursively replace every `Identifier(name)` with `Slot(1)`.
fn replace_identifier_with_slot1(expr: &Expr, name: &str) -> Expr {
  match expr {
    Expr::Identifier(n) if n == name => Expr::Slot(1),
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      replace_identifier_with_slot1(left, name),
      replace_identifier_with_slot1(right, name),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(replace_identifier_with_slot1(operand, name)),
    },
    Expr::FunctionCall { name: fname, args } => call(
      fname.as_str(),
      args
        .iter()
        .map(|a| replace_identifier_with_slot1(a, name))
        .collect(),
    ),
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| replace_identifier_with_slot1(a, name))
        .collect(),
    ),
    other => other.clone(),
  }
}

/// Compute the minimal polynomial coefficients [c0, c1, ..., cn] where
/// c0 + c1*x + c2*x^2 + ... + cn*x^n = 0 and the polynomial is irreducible.
/// Returns coefficients in ascending degree order.
/// The minimal polynomial of a trigonometric function at `p Pi/q`: a factor
/// of `T_q(x) - (-1)^p` for the cosine, and of the imaginary part of
/// `(1 + I x)^q` for the tangent. `None` beyond machine integers.
fn trig_minpoly(name: &str, p: i128, q: i128) -> Option<Vec<i128>> {
  let angle = std::f64::consts::PI * (p as f64) / (q as f64);
  let (coeffs, value) = match name {
    // Sin[a] is Cos[Pi/2 - a], and the reciprocals reverse the polynomial.
    "Sin" | "Csc" => {
      let (num, den) = (q - 2 * p, 2 * q);
      let g = gcd_i128(num, den);
      return trig_minpoly(
        if name == "Sin" { "Cos" } else { "Sec" },
        num / g,
        den / g,
      );
    }
    "Sec" | "Cot" => {
      let mut c =
        trig_minpoly(if name == "Sec" { "Cos" } else { "Tan" }, p, q)?;
      if c.first() == Some(&0) {
        return None;
      }
      c.reverse();
      if c.last().is_some_and(|l| *l < 0) {
        for x in &mut c {
          *x = -*x;
        }
      }
      return Some(c);
    }
    "Cos" => {
      let (mut before, mut t) = (vec![1i128], vec![0i128, 1]);
      for _ in 1..q {
        let mut next = vec![0i128; t.len() + 1];
        for (i, c) in t.iter().enumerate() {
          next[i + 1] = c.checked_mul(2)?;
        }
        for (i, c) in before.iter().enumerate() {
          next[i] = next[i].checked_sub(*c)?;
        }
        before = std::mem::replace(&mut t, next);
      }
      t[0] -= if p % 2 == 0 { 1 } else { -1 };
      (t, angle.cos())
    }
    _ => {
      let mut binomial = 1i128;
      let mut c = Vec::new();
      for k in 0..=q {
        c.push(match k % 4 {
          1 => binomial,
          3 => -binomial,
          _ => 0,
        });
        binomial = binomial.checked_mul(q - k)? / (k + 1);
      }
      while c.last() == Some(&0) {
        c.pop();
      }
      (c, angle.tan())
    }
  };
  let refined =
    refine_minimal_coeffs(&Expr::Real(value), &make_square_free(&coeffs));
  Some(refined)
}

fn compute_minpoly_coeffs(
  expr: &Expr,
) -> Result<Option<Vec<i128>>, InterpreterError> {
  // Expressions that are rational polynomials in a single radical m^(1/q)
  // (e.g. 2^(1/3) + 4^(1/3), where 4^(1/3) = (2^(1/3))^2) get an exact
  // treatment inside Q(m^(1/q)); the pairwise resultant composition below
  // would return a reducible degree-q^2 annihilating polynomial instead.
  if let Some(coeffs) = single_radical_minpoly(expr)? {
    return Ok(Some(coeffs));
  }
  // The same idea one step further: a rational polynomial in *any* single
  // algebraic generator (a `Root` object, say) is a vector in that
  // generator's field, so its minimal polynomial has that field's degree
  // rather than the product of the degrees the pairwise composition below
  // would work through.
  if let Some(coeffs) = single_generator_minpoly(expr)? {
    return Ok(Some(coeffs));
  }
  match expr {
    // Integer n → x - n
    Expr::Integer(n) => Ok(Some(vec![-*n, 1])),

    // Rational p/q → q*x - p
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
        Ok(Some(vec![-*p, *q]))
      } else {
        Ok(None)
      }
    }

    // Known constants
    Expr::Identifier(name) => match name.as_str() {
      "GoldenRatio" => Ok(Some(vec![-1, -1, 1])), // x^2 - x - 1
      "I" => Ok(Some(vec![1, 0, 1])),             // x^2 + 1
      _ => Ok(None),
    },

    // Trigonometric functions of a rational multiple of Pi
    Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(
          name.as_str(),
          "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc"
        ) =>
    {
      let turns = crate::evaluator::evaluate_expr_to_expr(&div2(
        args[0].clone(),
        const_expr("Pi"),
      ))?;
      Ok(
        crate::functions::math_ast::expr_to_rational(&turns)
          .and_then(|(p, q)| trig_minpoly(name, p, q).filter(|c| c.len() > 1)),
      )
    }

    // Complex I → x^2 + 1
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      if let (Expr::Integer(re), Expr::Integer(im)) = (&args[0], &args[1]) {
        if *re == 0 && *im == 1 {
          // I → x^2 + 1
          return Ok(Some(vec![1, 0, 1]));
        }
        if *re == 0 && *im == -1 {
          // -I → x^2 + 1
          return Ok(Some(vec![1, 0, 1]));
        }
        // a + b*I: minpoly of a+b*I over Q is (x-a)^2 + b^2 = x^2 - 2a*x + a^2 + b^2
        return Ok(Some(vec![re * re + im * im, -2 * re, 1]));
      }
      // General Complex[a, b] where a,b might be algebraic
      handle_complex_algebraic(&args[0], &args[1])
    }

    // Power expressions
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => handle_power(left, right),

    // Times expressions (products)
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => handle_times(expr),

    // Divide: a / b = a * b^(-1). Some evaluators (e.g. Cos[Pi/5] →
    // (1 + Sqrt[5])/4) leave the quotient as a Divide BinaryOp rather than
    // normalizing it to Times[Rational[…], …]; rewrite it so handle_times
    // can take the product of the minimal polynomials.
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let recip = pow2((**right).clone(), Expr::Integer(-1));
      let product = times2((**left).clone(), recip);
      compute_minpoly_coeffs(&product)
    }

    // Plus expressions (sums)
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let pa = compute_minpoly_coeffs(left)?;
      let pb = compute_minpoly_coeffs(right)?;
      match (pa, pb) {
        (Some(a), Some(b)) => {
          let numeric_val = expr_to_f64(expr);
          Ok(minpoly_of_sum(&a, &b, numeric_val))
        }
        _ => Ok(None),
      }
    }

    Expr::FunctionCall { name, args } if name == "Plus" => handle_plus(args),

    // Sqrt[n] → Power[n, 1/2]
    expr if is_sqrt(expr).is_some() => {
      let sqrt_arg = is_sqrt(expr).unwrap();
      let power_expr = pow2(
        sqrt_arg.clone(),
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      );
      compute_minpoly_coeffs(&power_expr)
    }

    // Unary minus
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      // minpoly(-α) = minpoly(α) with x replaced by -x
      let coeffs = compute_minpoly_coeffs(operand)?;
      Ok(coeffs.map(|c| negate_var_in_poly(&c)))
    }

    // FunctionCall Times/Power that weren't caught by BinaryOp
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      handle_power(&args[0], &args[1])
    }

    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      handle_times(expr)
    }

    // Root objects: the defining polynomial of a canonical Root object
    // vanishes at the root, so its irreducible factor at the root's
    // numeric value is the minimal polynomial. (wolframscript keeps only
    // irreducible Root polynomials, but Woxi-built Root objects may carry
    // a reducible one.)
    Expr::FunctionCall { name, args }
      if name == "Root"
        && (args.len() == 2 || args.len() == 3)
        && matches!(&args[0], Expr::Function { .. }) =>
    {
      let Expr::Function { body } = &args[0] else {
        return Ok(None);
      };
      let var = "\u{2620}mp\u{2620}";
      let poly = crate::syntax::substitute_slots(body, &[id_expr(var)]);
      let expanded = crate::evaluator::evaluate_expr_to_expr(&poly)?;
      match crate::functions::polynomial_ast::extract_poly_coeffs(
        &expanded, var,
      ) {
        Some(c) if c.len() >= 2 => {
          let primitive = make_primitive_monic(&c);
          let nval = numeric_value_of(expr);
          Ok(Some(match nval {
            Some(val) => pick_irreducible_factor(&primitive, val),
            None => primitive,
          }))
        }
        _ => Ok(None),
      }
    }

    // BinaryOp Minus
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      // a - b = a + (-b)
      let neg_right = neg1((**right).clone());
      let sum_expr = plus2((**left).clone(), neg_right);
      compute_minpoly_coeffs(&sum_expr)
    }

    _ => Ok(None),
  }
}

/// Handle Power[base, exp] for minimal polynomial computation
fn handle_power(
  base: &Expr,
  exp: &Expr,
) -> Result<Option<Vec<i128>>, InterpreterError> {
  // Case: E^(I Pi p/q), a primitive root of unity of order
  // 2q / gcd(p, 2q), whose minimal polynomial is that cyclotomic polynomial.
  if matches!(base, Expr::Constant(c) if c == "E")
    || matches!(base, Expr::Identifier(c) if c == "E")
  {
    let ratio = crate::evaluator::evaluate_expr_to_expr(&div2(
      exp.clone(),
      times2(Expr::Identifier("I".into()), Expr::Constant("Pi".into())),
    ))?;
    if let Some((p, q)) = expr_to_rational(&ratio)
      && q > 0
      && q <= 1000
    {
      let two_q = 2 * q;
      let order = two_q / crate::functions::math_ast::gcd_i128(p.abs(), two_q);
      return Ok(Some(
        crate::functions::polynomial_ast::cyclotomic::cyclotomic_coeffs(
          order as usize,
        ),
      ));
    }
    return Ok(None);
  }
  // Case: a^(p/q) where a is rational
  if let Some((a_num, a_den)) = expr_to_rational(base)
    && let Some((p, q)) = expr_to_rational(exp)
  {
    // α = (a_num/a_den)^(p/q)
    // α^q = (a_num/a_den)^p
    if q > 0 && q <= 20 && p.abs() <= 20 {
      // The factor that vanishes at the principal root, which for a negative
      // base need not be the one with the real root: `(-1)^(2/5)` is no root
      // of `x - 1`.
      let irreducible = |coeffs: &[i128]| {
        if a_num < 0 {
          refine_minimal_coeffs(
            &pow2(base.clone(), exp.clone()),
            &make_square_free(coeffs),
          )
        } else {
          make_primitive_and_irreducible(coeffs)
        }
      };
      let q_us = q as u32;
      let p_abs = p.unsigned_abs() as u32;
      if p > 0 {
        // α^q = a_num^p / a_den^p → a_den^p * x^q - a_num^p = 0
        let num_pow = a_num.pow(p_abs);
        let den_pow = a_den.pow(p_abs);
        let mut coeffs = vec![0i128; q_us as usize + 1];
        coeffs[0] = -num_pow;
        coeffs[q_us as usize] = den_pow;
        return Ok(Some(irreducible(&coeffs)));
      }
      // α = (a_num/a_den)^(-|p|/q) = (a_den/a_num)^(|p|/q)
      let num_pow = a_den.pow(p_abs);
      let den_pow = a_num.pow(p_abs);
      let mut coeffs = vec![0i128; q_us as usize + 1];
      coeffs[0] = -num_pow;
      coeffs[q_us as usize] = den_pow;
      return Ok(Some(irreducible(&coeffs)));
    }
  }

  // Case: algebraic^integer
  if let Some(n) = expr_to_i128(exp)
    && (2..=10).contains(&n)
  {
    let base_poly = compute_minpoly_coeffs(base)?;
    if let Some(bp) = base_poly {
      // minpoly(α^n): substitute x^(1/n) for x in p(x), then compute resultant
      // Actually: if p(α) = 0, then q(β) = Res_y(p(y), y^n - x) evaluated properly
      // Simpler: compose p with x^n replacement
      // If minpoly of α is p(x), then α^n is a root of p(x^(1/n))...
      // Better: use resultant approach
      // Res_t(p(t), t^n - x) gives a polynomial in x whose roots include α^n
      let numeric_val =
        expr_to_f64(exp).and_then(|ne| expr_to_f64(base).map(|be| be.powf(ne)));
      return Ok(minpoly_of_power(&bp, n, numeric_val));
    }
  }

  // Case: algebraic ^ negative integer (-n) → reciprocal of algebraic^n.
  // (The rational-base case above already handled rational^(negative).)
  // minpoly(1/β) is the coefficient-reversed (reciprocal) polynomial of
  // minpoly(β): e.g. Cos[Pi/4] = Sqrt[2]^(-1), minpoly(Sqrt[2]) = x^2-2,
  // reversed → 2*x^2-1.
  if let Some(n) = expr_to_i128(exp)
    && n < 0
    && -n <= 10
  {
    let k = (-n) as usize;
    let beta_poly = if k == 1 {
      compute_minpoly_coeffs(base)?
    } else {
      match compute_minpoly_coeffs(base)? {
        Some(bp) => {
          let nv = expr_to_f64(base).map(|b| b.powi(k as i32));
          minpoly_of_power(&bp, k as i128, nv)
        }
        None => None,
      }
    };
    if let Some(p) = beta_poly
      && p.first().is_some_and(|&c| c != 0)
    {
      let rev: Vec<i128> = p.iter().rev().copied().collect();
      return Ok(Some(make_primitive_monic(&rev)));
    }
  }

  // Case: algebraic ^ (1/q) — a q-th root of an algebraic number.
  // If p(t) is the minpoly of base, then α = base^(1/q) satisfies p(α^q) = 0,
  // so x^q substituted into p(t) gives a polynomial vanishing at α.
  if let Some((p, q)) = expr_to_rational(exp)
    && p == 1
    && (2..=10).contains(&q)
  {
    let base_poly = compute_minpoly_coeffs(base)?;
    if let Some(bp) = base_poly {
      let numeric_val =
        expr_to_f64(exp).and_then(|ne| expr_to_f64(base).map(|be| be.powf(ne)));
      let composed = compose_with_x_power(&bp, q as usize);
      let primitive = make_primitive_monic(&composed);
      let result = if let Some(val) = numeric_val {
        pick_irreducible_factor(&primitive, val)
      } else {
        primitive
      };
      return Ok(Some(result));
    }
  }

  Ok(None)
}

/// Substitute x^k for the variable in a polynomial coefficient list.
/// `coeffs[i]` is the coefficient of t^i; the result has coeffs[i] at index i*k.
fn compose_with_x_power(coeffs: &[i128], k: usize) -> Vec<i128> {
  if coeffs.is_empty() {
    return vec![0];
  }
  let new_len = (coeffs.len() - 1) * k + 1;
  let mut out = vec![0i128; new_len];
  for (i, &c) in coeffs.iter().enumerate() {
    out[i * k] = c;
  }
  out
}

/// Handle Times expressions
fn handle_times(expr: &Expr) -> Result<Option<Vec<i128>>, InterpreterError> {
  let factors = collect_times_factors(expr);
  if factors.len() < 2 {
    return Ok(None);
  }

  // Start with first factor
  let Some(mut result) = compute_minpoly_coeffs(&factors[0])? else {
    return Ok(None);
  };

  let mut numeric_product = expr_to_f64(&factors[0]);

  for factor in &factors[1..] {
    let Some(fc) = compute_minpoly_coeffs(factor)? else {
      return Ok(None);
    };
    let factor_val = expr_to_f64(factor);
    numeric_product = numeric_product.and_then(|a| factor_val.map(|b| a * b));
    result = match minpoly_of_product(&result, &fc, numeric_product) {
      Some(r) => r,
      None => return Ok(None),
    };
  }

  Ok(Some(result))
}

/// Handle Plus[args...] for minimal polynomial
fn handle_plus(args: &[Expr]) -> Result<Option<Vec<i128>>, InterpreterError> {
  if args.len() < 2 {
    if args.len() == 1 {
      return compute_minpoly_coeffs(&args[0]);
    }
    return Ok(None);
  }

  let Some(mut result) = compute_minpoly_coeffs(&args[0])? else {
    return Ok(None);
  };

  let mut numeric_sum = expr_to_f64(&args[0]);

  for arg in &args[1..] {
    let Some(ac) = compute_minpoly_coeffs(arg)? else {
      return Ok(None);
    };
    let arg_val = expr_to_f64(arg);
    numeric_sum = numeric_sum.and_then(|a| arg_val.map(|b| a + b));
    result = match minpoly_of_sum(&result, &ac, numeric_sum) {
      Some(r) => r,
      None => return Ok(None),
    };
  }

  Ok(Some(result))
}

/// Handle Complex[a, b] where a or b might be algebraic
fn handle_complex_algebraic(
  re: &Expr,
  im: &Expr,
) -> Result<Option<Vec<i128>>, InterpreterError> {
  // a + b*I: first get minpoly of a and b*I separately, then combine
  let re_poly = compute_minpoly_coeffs(re)?;

  // b*I has minpoly: if b is rational p/q, then (x/b)^2 + 1 = 0 → q^2*x^2 + p^2 = 0... no
  // Actually b*I: (α/(b))^2 = -1 → α^2 = -b^2 → α^2 + b^2 = 0
  // If b = p/q: q^2*x^2 + p^2 = 0
  if let (Some(re_c), Some((p, q))) = (re_poly, expr_to_rational(im)) {
    // minpoly of b*I is q^2*x^2 + p^2
    let im_poly = vec![p * p, 0, q * q];
    let numeric_val =
      expr_to_f64(re).and_then(|r| expr_to_f64(im).map(|i| r + i)); // approximate
    return Ok(minpoly_of_sum(&re_c, &im_poly, numeric_val));
  }

  Ok(None)
}

/// Compute minimal polynomial of α + β given minpolys of α and β.
/// Uses resultant: Res_y(p(x - y), q(y))
fn minpoly_of_sum(
  pa: &[i128],
  pb: &[i128],
  numeric_val: Option<f64>,
) -> Option<Vec<i128>> {
  let deg_a = pa.len() - 1;
  let deg_b = pb.len() - 1;
  let result_deg = deg_a * deg_b;

  if result_deg > 30 {
    return None; // Too large
  }

  // Build p(x - y) as a polynomial in y with coefficients that are polynomials in x
  // p(x - y) = sum_{k=0}^{deg_a} pa[k] * (x - y)^k
  // We need the Sylvester resultant Res_y(p(x-y), q(y))

  // Represent p(x-y) and q(y) as polynomials in y with i128 polynomial-in-x coefficients
  // p(x-y) coefficients in y: coeff of y^j in p(x-y)
  // (x-y)^k = sum_{j=0}^{k} C(k,j) * x^(k-j) * (-y)^j = sum_j C(k,j)*(-1)^j * x^(k-j) * y^j

  // Use Sylvester matrix approach with polynomial coefficients
  // Actually, let's use the integer resultant approach:
  // Build Sylvester matrix where entries are polynomials in x (as coefficient vectors)

  // Coefficients of p(x-y) as polynomial in y:
  // coeff_y_j = sum_{k>=j} pa[k] * C(k,j) * (-1)^j * x^(k-j)
  let mut p_xy_coeffs: Vec<Vec<i128>> = vec![vec![]; deg_a + 1]; // p_xy_coeffs[j] = polynomial in x for coeff of y^j

  for k in 0..=deg_a {
    for j in 0..=k {
      let binom = crate::functions::binomial_coeff(k as i128, j as i128);
      let sign = if j % 2 == 0 { 1i128 } else { -1i128 };
      let x_power = k - j;
      // Add pa[k] * binom * sign to coefficient of x^(x_power) in p_xy_coeffs[j]
      while p_xy_coeffs[j].len() <= x_power {
        p_xy_coeffs[j].push(0);
      }
      p_xy_coeffs[j][x_power] += pa[k] * binom * sign;
    }
  }

  // q(y) coefficients: q_coeffs[j] = pb[j] (constant polynomials in x)
  let q_coeffs: Vec<Vec<i128>> = pb.iter().map(|&c| vec![c]).collect();

  // Build Sylvester matrix and compute determinant
  // Matrix is (deg_a + deg_b) × (deg_a + deg_b)
  // First deg_b rows: shifted copies of p_xy_coeffs
  // Last deg_a rows: shifted copies of q_coeffs
  let size = deg_a + deg_b;
  if size == 0 {
    return Some(vec![1]);
  }

  let mut matrix: Vec<Vec<Vec<i128>>> = vec![vec![vec![0]; size]; size];

  // First deg_b rows: p(x-y) coefficients
  for i in 0..deg_b {
    for j in 0..=deg_a {
      let col = i + deg_a - j;
      if col < size {
        matrix[i][col].clone_from(&p_xy_coeffs[j]);
      }
    }
  }

  // Last deg_a rows: q(y) coefficients
  for i in 0..deg_a {
    for j in 0..=deg_b {
      let col = i + deg_b - j;
      if col < size {
        matrix[deg_b + i][col].clone_from(&q_coeffs[j]);
      }
    }
  }

  // Compute determinant of this polynomial matrix using expansion
  let det = poly_matrix_determinant(&matrix);
  let det = det?;

  // Make monic and primitive
  let result = make_primitive_monic(&det);

  // If the result is reducible, find the factor that vanishes at numeric_val
  if let Some(val) = numeric_val {
    return Some(pick_irreducible_factor(&result, val));
  }

  Some(result)
}

/// Compute minimal polynomial of α * β given minpolys of α and β.
/// Uses resultant: Res_y(y^n * p(x/y), q(y))
fn minpoly_of_product(
  pa: &[i128],
  pb: &[i128],
  numeric_val: Option<f64>,
) -> Option<Vec<i128>> {
  let deg_a = pa.len() - 1;
  let deg_b = pb.len() - 1;
  let result_deg = deg_a * deg_b;

  if result_deg > 30 {
    return None;
  }

  // y^deg_a * p(x/y) = sum_{k=0}^{deg_a} pa[k] * x^k * y^(deg_a - k)
  // As polynomial in y: coeff of y^j = pa[deg_a - j] * x^(deg_a - j) for j=0..deg_a
  let mut p_xy_coeffs: Vec<Vec<i128>> = vec![vec![]; deg_a + 1];
  for j in 0..=deg_a {
    let k = deg_a - j;
    let mut poly_x = vec![0i128; k + 1];
    poly_x[k] = pa[k];
    p_xy_coeffs[j] = poly_x;
  }

  let q_coeffs: Vec<Vec<i128>> = pb.iter().map(|&c| vec![c]).collect();

  let size = deg_a + deg_b;
  if size == 0 {
    return Some(vec![1]);
  }

  let mut matrix: Vec<Vec<Vec<i128>>> = vec![vec![vec![0]; size]; size];

  for i in 0..deg_b {
    for j in 0..=deg_a {
      let col = i + deg_a - j;
      if col < size {
        matrix[i][col].clone_from(&p_xy_coeffs[j]);
      }
    }
  }

  for i in 0..deg_a {
    for j in 0..=deg_b {
      let col = i + deg_b - j;
      if col < size {
        matrix[deg_b + i][col].clone_from(&q_coeffs[j]);
      }
    }
  }

  let det = poly_matrix_determinant(&matrix)?;
  let result = make_primitive_monic(&det);

  if let Some(val) = numeric_val {
    return Some(pick_irreducible_factor(&result, val));
  }

  Some(result)
}

/// Compute minimal polynomial of α^n given minpoly of α.
fn minpoly_of_power(
  pa: &[i128],
  n: i128,
  numeric_val: Option<f64>,
) -> Option<Vec<i128>> {
  // α^n: use Res_y(p(y), y^n - x) where p is minpoly of α
  // This gives polynomial in x whose roots include α^n
  let deg_a = pa.len() - 1;
  let n_us = n as usize;
  let result_deg = deg_a * n_us;

  if result_deg > 30 {
    return None;
  }

  // p(y) as poly in y: coefficients pa[j] (constants in x)
  let p_coeffs: Vec<Vec<i128>> = pa.iter().map(|&c| vec![c]).collect();

  // y^n - x as poly in y: coeff of y^n = 1, coeff of y^0 = -x
  let mut q_coeffs: Vec<Vec<i128>> = vec![vec![0]; n_us + 1];
  q_coeffs[0] = vec![0, -1]; // -x
  q_coeffs[n_us] = vec![1]; // 1

  let size = deg_a + n_us;
  if size == 0 {
    return Some(vec![1]);
  }

  // Sylvester matrix
  let mut matrix: Vec<Vec<Vec<i128>>> = vec![vec![vec![0]; size]; size];

  // First n rows: p(y) coefficients
  for i in 0..n_us {
    for j in 0..=deg_a {
      let col = i + deg_a - j;
      if col < size {
        matrix[i][col].clone_from(&p_coeffs[j]);
      }
    }
  }

  // Last deg_a rows: q(y) = y^n - x
  for i in 0..deg_a {
    for j in 0..=n_us {
      let col = i + n_us - j;
      if col < size {
        matrix[n_us + i][col].clone_from(&q_coeffs[j]);
      }
    }
  }

  let det = poly_matrix_determinant(&matrix)?;
  let result = make_primitive_monic(&det);

  if let Some(val) = numeric_val {
    return Some(pick_irreducible_factor(&result, val));
  }

  Some(result)
}

/// Compute determinant of a matrix whose entries are polynomials (Vec<i128>).
///
/// The determinant itself is computed over `BigInt`: a Sylvester matrix of
/// two minimal polynomials multiplies its way well past `i128` long before
/// the *resultant* does. The minimal polynomial of an algebraic number whose
/// coordinates are rationals with four-digit denominators (a Demonstration's
/// coordinate table stated in a number field) reaches only ~10^21, while the
/// 9×9 cofactor expansion producing it runs through ~10^189 — which used to
/// overflow, panicking in a debug build and silently wrapping to a wrong
/// polynomial in a release one. Only the finished, made-primitive result is
/// brought back to `i128`; if even that does not fit, the caller gets `None`
/// and leaves the expression unevaluated rather than reporting a wrong root.
fn poly_matrix_determinant(matrix: &[Vec<Vec<i128>>]) -> Option<Vec<i128>> {
  let big: Vec<Vec<Vec<BigInt>>> = matrix
    .iter()
    .map(|row| {
      row
        .iter()
        .map(|poly| poly.iter().map(|&c| BigInt::from(c)).collect())
        .collect()
    })
    .collect();
  let det = poly_matrix_determinant_big(&big);
  // Strip the content before narrowing: the resultant carries a large common
  // factor that `make_primitive_monic` would divide out anyway, and dropping
  // it here is often what makes the coefficients fit at all.
  let det = poly_primitive_big(&det);
  det.iter().map(|c| i128::try_from(c).ok()).collect()
}

/// [`poly_matrix_determinant`] over `BigInt`, **up to a positive constant
/// factor** (every caller makes the result primitive, so the factor drops
/// out).
///
/// The determinant is recovered from sample points rather than expanded
/// symbolically: cofactor expansion of an n×n matrix of polynomials costs n!
/// polynomial multiplications, which for the 9×9 Sylvester matrix of a pair
/// of cubics is several hundred thousand big-integer convolutions — minutes
/// of work for one number. Instead the entries are evaluated at
/// `0, 1, …, deg`, each sample determinant is taken over the integers by
/// fraction-free (Bareiss) elimination, and the polynomial is interpolated
/// back through those points: `deg + 1` cubic-time integer determinants
/// instead of a factorial number of polynomial ones.
fn poly_matrix_determinant_big(matrix: &[Vec<Vec<BigInt>>]) -> Vec<BigInt> {
  let n = matrix.len();
  if n == 0 {
    return vec![BigInt::from(1)];
  }
  if n == 1 {
    return matrix[0][0].clone();
  }
  // Every term of the permutation expansion takes one entry per row, so the
  // determinant's degree is at most the sum of the per-row maxima.
  let degree_bound: usize = matrix
    .iter()
    .map(|row| row.iter().map(|p| poly_degree_big(p)).max().unwrap_or(0))
    .sum();
  let samples: Vec<BigInt> = (0..=degree_bound)
    .map(|x| {
      let point = BigInt::from(x);
      let evaluated: Vec<Vec<BigInt>> = matrix
        .iter()
        .map(|row| row.iter().map(|p| poly_eval_big(p, &point)).collect())
        .collect();
      integer_matrix_determinant_big(evaluated)
    })
    .collect();
  interpolate_at_integers_big(&samples)
}

/// Index of the highest non-zero coefficient (`0` for the zero polynomial).
fn poly_degree_big(coeffs: &[BigInt]) -> usize {
  let zero = BigInt::from(0);
  coeffs.iter().rposition(|c| *c != zero).unwrap_or(0)
}

/// Horner evaluation of a `BigInt` polynomial.
fn poly_eval_big(coeffs: &[BigInt], x: &BigInt) -> BigInt {
  let mut acc = BigInt::from(0);
  for c in coeffs.iter().rev() {
    acc = acc * x + c;
  }
  acc
}

/// Exact determinant of an integer matrix by fraction-free (Bareiss)
/// elimination: every division in the sweep is exact, so the whole
/// computation stays in the integers.
fn integer_matrix_determinant_big(mut a: Vec<Vec<BigInt>>) -> BigInt {
  let n = a.len();
  let zero = BigInt::from(0);
  let mut previous_pivot = BigInt::from(1);
  let mut negated = false;
  for k in 0..n.saturating_sub(1) {
    if a[k][k] == zero {
      let Some(swap_with) = (k + 1..n).find(|&i| a[i][k] != zero) else {
        return zero;
      };
      a.swap(k, swap_with);
      negated = !negated;
    }
    for i in k + 1..n {
      for j in k + 1..n {
        let updated =
          (&a[i][j] * &a[k][k] - &a[i][k] * &a[k][j]) / &previous_pivot;
        a[i][j] = updated;
      }
    }
    previous_pivot.clone_from(&a[k][k]);
  }
  let det = a[n - 1][n - 1].clone();
  if negated { -det } else { det }
}

/// Interpolate the polynomial running through `samples[k] = p(k)`, scaled by
/// `(samples.len() - 1)!` so the whole reconstruction stays in the integers.
/// Callers only use the result up to a positive constant factor.
fn interpolate_at_integers_big(samples: &[BigInt]) -> Vec<BigInt> {
  let zero = BigInt::from(0);
  let degree = samples.len().saturating_sub(1);
  // Forward differences: Δ^k p(0) for k = 0..=degree.
  let mut differences = Vec::with_capacity(degree + 1);
  let mut level = samples.to_vec();
  differences.push(level.first().cloned().unwrap_or_else(|| zero.clone()));
  for _ in 0..degree {
    level = level.windows(2).map(|w| &w[1] - &w[0]).collect();
    differences.push(level.first().cloned().unwrap_or_else(|| zero.clone()));
  }
  // p(x) = Σ_k (Δ^k p(0) / k!) · x(x-1)…(x-k+1); multiplying through by
  // `degree!` turns every coefficient into an integer.
  let mut degree_factorial = BigInt::from(1);
  for i in 1..=degree {
    degree_factorial *= BigInt::from(i);
  }
  let mut result = vec![zero.clone(); degree + 1];
  let mut falling_factorial = vec![BigInt::from(1)];
  let mut k_factorial = BigInt::from(1);
  for (k, difference) in differences.iter().enumerate() {
    if k > 0 {
      k_factorial *= BigInt::from(k);
      falling_factorial = poly_mul_big(
        &falling_factorial,
        &[BigInt::from(-((k as i64) - 1)), BigInt::from(1)],
      );
    }
    if *difference == zero {
      continue;
    }
    let scale = &degree_factorial / &k_factorial * difference;
    for (i, c) in falling_factorial.iter().enumerate() {
      result[i] += &scale * c;
    }
  }
  while result.len() > 1 && result.last() == Some(&zero) {
    result.pop();
  }
  result
}

/// Polynomial multiplication for `BigInt` coefficients
fn poly_mul_big(a: &[BigInt], b: &[BigInt]) -> Vec<BigInt> {
  let zero = BigInt::from(0);
  if a.is_empty() || b.is_empty() {
    return vec![zero];
  }
  if a.iter().all(|c| *c == zero) || b.iter().all(|c| *c == zero) {
    return vec![zero];
  }
  let mut result = vec![zero.clone(); a.len() + b.len() - 1];
  for (i, ai) in a.iter().enumerate() {
    if *ai == zero {
      continue;
    }
    for (j, bj) in b.iter().enumerate() {
      result[i + j] += ai * bj;
    }
  }
  result
}

/// Divide a `BigInt` polynomial by the GCD of its coefficients, so the
/// narrowing back to `i128` sees the smallest equivalent polynomial.
fn poly_primitive_big(coeffs: &[BigInt]) -> Vec<BigInt> {
  let zero = BigInt::from(0);
  let mut content = zero.clone();
  for c in coeffs {
    content = gcd_bigint(&content, c);
  }
  if content <= BigInt::from(1) {
    return coeffs.to_vec();
  }
  coeffs.iter().map(|c| c / &content).collect()
}

// ---- minimal polynomials inside a single radical extension Q(m^(1/q)) ----

/// Exact rational as a normalized (numerator, positive denominator) pair.
type Rat = (i128, i128);

fn rat_add(a: Rat, b: Rat) -> Rat {
  rat_reduce(a.0 * b.1 + b.0 * a.1, a.1 * b.1)
}

fn rat_mul(a: Rat, b: Rat) -> Rat {
  rat_reduce(a.0 * b.0, a.1 * b.1)
}

/// A rational polynomial in r = base^(1/q); `base: None` means no radical
/// has appeared yet (a plain rational constant with q = 1).
#[derive(Clone)]
struct RadPoly {
  base: Option<i128>,
  q: usize,
  coeffs: Vec<Rat>,
}

fn rad_const(c: Rat) -> RadPoly {
  RadPoly {
    base: None,
    q: 1,
    coeffs: vec![c],
  }
}

const RAD_MAX_DEGREE: usize = 24;

/// Common (base, q) for two polynomials, or None when their radicals live
/// in visibly different extensions.
fn rad_unify(a: &RadPoly, b: &RadPoly) -> Option<(Option<i128>, usize)> {
  let base = match (a.base, b.base) {
    (Some(x), Some(y)) if x != y => return None,
    (Some(x), _) => Some(x),
    (_, y) => y,
  };
  let g = gcd_i128(a.q as i128, b.q as i128) as usize;
  let l = a.q / g * b.q;
  if l > RAD_MAX_DEGREE {
    return None;
  }
  Some((base, l))
}

fn rad_reindex(p: &RadPoly, base: Option<i128>, q: usize) -> RadPoly {
  let f = q / p.q;
  let mut coeffs = vec![(0, 1); q];
  for (j, c) in p.coeffs.iter().enumerate() {
    coeffs[j * f] = *c;
  }
  RadPoly { base, q, coeffs }
}

fn rad_add_polys(a: &RadPoly, b: &RadPoly) -> Option<RadPoly> {
  let (base, q) = rad_unify(a, b)?;
  let a = rad_reindex(a, base, q);
  let b = rad_reindex(b, base, q);
  let coeffs = a
    .coeffs
    .iter()
    .zip(b.coeffs.iter())
    .map(|(&x, &y)| rat_add(x, y))
    .collect();
  Some(RadPoly { base, q, coeffs })
}

fn rad_mul_polys(a: &RadPoly, b: &RadPoly) -> Option<RadPoly> {
  let (base, q) = rad_unify(a, b)?;
  let a = rad_reindex(a, base, q);
  let b = rad_reindex(b, base, q);
  let m = base.unwrap_or(1);
  let mut coeffs: Vec<Rat> = vec![(0, 1); q];
  for (i, &ai) in a.coeffs.iter().enumerate() {
    if ai.0 == 0 {
      continue;
    }
    for (j, &bj) in b.coeffs.iter().enumerate() {
      if bj.0 == 0 {
        continue;
      }
      let idx = i + j;
      let mut term = rat_mul(ai, bj);
      for _ in 0..(idx / q) {
        term = rat_mul(term, (m, 1));
      }
      coeffs[idx % q] = rat_add(coeffs[idx % q], term);
    }
  }
  Some(RadPoly { base, q, coeffs })
}

fn rad_scale(p: &RadPoly, c: Rat) -> RadPoly {
  RadPoly {
    base: p.base,
    q: p.q,
    coeffs: p.coeffs.iter().map(|&x| rat_mul(x, c)).collect(),
  }
}

/// Write b = m^k with k maximal, via complete trial-division factorization.
/// None when b cannot be fully factored quickly (then the radical is left
/// to the generic machinery — a partially reduced base could make x^q - m
/// reducible and the characteristic polynomial no longer a pure power).
pub(super) fn perfect_power_root(b: i128) -> Option<(i128, i128)> {
  let mut n = b;
  let mut factors: Vec<(i128, i128)> = Vec::new();
  let mut d = 2i128;
  while d * d <= n && d <= 1_000_000 {
    if n % d == 0 {
      let mut e = 0;
      while n % d == 0 {
        n /= d;
        e += 1;
      }
      factors.push((d, e));
    }
    d += 1;
  }
  if n > 1 {
    if d * d > n {
      factors.push((n, 1));
    } else {
      return None;
    }
  }
  let mut g = 0i128;
  for &(_, e) in &factors {
    g = gcd_i128(g, e);
  }
  let mut m = 1i128;
  for &(p, e) in &factors {
    for _ in 0..(e / g) {
      m = m.checked_mul(p)?;
    }
  }
  Some((m, g))
}

/// b^(p/q) as a RadPoly over the maximally reduced base m (so x^q - m is
/// irreducible and Q(m^(1/q)) is a field).
fn rad_radical(b: i128, p: i128, q: i128) -> Option<RadPoly> {
  if b < 2 || p < 1 || q < 2 {
    return None;
  }
  let (m, k) = perfect_power_root(b)?;
  let num = k.checked_mul(p)?;
  let g = gcd_i128(num, q).max(1);
  let (num, den) = (num / g, q / g);
  if num > 64 {
    return None;
  }
  let mut whole: Rat = (1, 1);
  for _ in 0..(num / den) {
    whole = rat_mul(whole, (m, 1));
    if whole.0 > i64::MAX as i128 {
      return None;
    }
  }
  if den == 1 {
    return Some(rad_const(whole));
  }
  if den as usize > RAD_MAX_DEGREE {
    return None;
  }
  let mut coeffs: Vec<Rat> = vec![(0, 1); den as usize];
  coeffs[(num % den) as usize] = whole;
  Some(RadPoly {
    base: Some(m),
    q: den as usize,
    coeffs,
  })
}

/// Recognize `expr` as a rational polynomial in a single radical.
fn collect_rad_poly(expr: &Expr, depth: usize) -> Option<RadPoly> {
  if depth > 32 {
    return None;
  }
  let power = |base: &Expr, exp: &Expr| -> Option<RadPoly> {
    let b = match base {
      Expr::Integer(b) => *b,
      _ => return None,
    };
    match exp {
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
          rad_radical(b, *p, *q)
        } else {
          None
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        if let (Expr::Integer(p), Expr::Integer(q)) = (&**left, &**right) {
          rad_radical(b, *p, *q)
        } else {
          None
        }
      }
      _ => None,
    }
  };
  match expr {
    Expr::Integer(n) => Some(rad_const((*n, 1))),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
        Some(rad_const(rat_reduce(*p, *q)))
      } else {
        None
      }
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      match &args[0] {
        Expr::Integer(b) => rad_radical(*b, 1, 2),
        _ => None,
      }
    }
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      let mut acc = collect_rad_poly(&args[0], depth + 1)?;
      for a in &args[1..] {
        acc = rad_add_polys(&acc, &collect_rad_poly(a, depth + 1)?)?;
      }
      Some(acc)
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      let mut acc = collect_rad_poly(&args[0], depth + 1)?;
      for a in &args[1..] {
        acc = rad_mul_polys(&acc, &collect_rad_poly(a, depth + 1)?)?;
      }
      Some(acc)
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      power(&args[0], &args[1])
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(rad_scale(&collect_rad_poly(operand, depth + 1)?, (-1, 1))),
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus => rad_add_polys(
        &collect_rad_poly(left, depth + 1)?,
        &collect_rad_poly(right, depth + 1)?,
      ),
      BinaryOperator::Minus => rad_add_polys(
        &collect_rad_poly(left, depth + 1)?,
        &rad_scale(&collect_rad_poly(right, depth + 1)?, (-1, 1)),
      ),
      BinaryOperator::Times => rad_mul_polys(
        &collect_rad_poly(left, depth + 1)?,
        &collect_rad_poly(right, depth + 1)?,
      ),
      BinaryOperator::Divide => {
        let den = collect_rad_poly(right, depth + 1)?;
        // Only division by a radical-free rational is a polynomial op.
        if den.base.is_some() || den.coeffs[0].0 == 0 {
          return None;
        }
        let inv = (den.coeffs[0].1, den.coeffs[0].0);
        Some(rad_scale(&collect_rad_poly(left, depth + 1)?, inv))
      }
      BinaryOperator::Power => power(left, right),
      _ => None,
    },
    _ => None,
  }
}

/// Minimal polynomial of a rational polynomial in one radical m^(1/q): the
/// characteristic polynomial of multiplication by the value on the basis
/// {1, r, ..., r^(q-1)} of the field Q(r) is minpoly^(q/deg), so its
/// square-free part is exactly the minimal polynomial.
fn single_radical_minpoly(
  expr: &Expr,
) -> Result<Option<Vec<i128>>, InterpreterError> {
  let Some(p) = collect_rad_poly(expr, 0) else {
    return Ok(None);
  };
  let (Some(m), q) = (p.base, p.q) else {
    return Ok(None);
  };
  if q < 2 {
    return Ok(None);
  }

  // Multiplication matrix: column i holds the coefficients of value * r^i.
  let mut mat = vec![vec![(0i128, 1i128); q]; q];
  for i in 0..q {
    for (j, &c) in p.coeffs.iter().enumerate() {
      if c.0 == 0 {
        continue;
      }
      let idx = i + j;
      let mut term = c;
      for _ in 0..(idx / q) {
        term = rat_mul(term, (m, 1));
      }
      mat[idx % q][i] = rat_add(mat[idx % q][i], term);
    }
  }

  char_poly_of_rational_matrix(&mat)
}

/// The characteristic polynomial `det(x I - M)` of a square rational matrix,
/// as a primitive square-free integer polynomial in ascending degree order.
///
/// This is the multiplication-matrix step both single-generator paths share:
/// for multiplication by an element of a degree-n field, `det(x I - M)` is a
/// power of that element's minimal polynomial, so the square-free part is the
/// minimal polynomial itself.
fn char_poly_of_rational_matrix(
  mat: &[Vec<Rat>],
) -> Result<Option<Vec<i128>>, InterpreterError> {
  let n = mat.len();
  // Build the symbolic matrix and let the evaluator take the determinant, so
  // the arithmetic stays exact.
  let var = id_expr("MinimalPolynomial$r");
  let rat_expr = |r: Rat| {
    if r.1 == 1 {
      Expr::Integer(r.0)
    } else {
      div2(Expr::Integer(r.0), Expr::Integer(r.1))
    }
  };
  let mut rows = Vec::with_capacity(n);
  for (i, mat_row) in mat.iter().enumerate() {
    let mut row = Vec::with_capacity(n);
    for (j, &entry) in mat_row.iter().enumerate() {
      row.push(if i == j {
        minus2(var.clone(), rat_expr(entry))
      } else {
        rat_expr(rat_mul(entry, (-1, 1)))
      });
    }
    rows.push(Expr::List(row.into()));
  }
  let det = crate::evaluator::evaluate_expr_to_expr(&call1(
    "Det",
    Expr::List(rows.into()),
  ))?;
  let coeff_list = crate::evaluator::evaluate_expr_to_expr(&call(
    "CoefficientList",
    vec![det, var],
  ))?;
  let Expr::List(ref items) = coeff_list else {
    return Ok(None);
  };
  let mut rats: Vec<Rat> = Vec::with_capacity(items.len());
  for it in items {
    match it {
      Expr::Integer(n) => rats.push((*n, 1)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          rats.push(rat_reduce(*n, *d));
        } else {
          return Ok(None);
        }
      }
      _ => return Ok(None),
    }
  }
  if rats.len() != n + 1 {
    return Ok(None);
  }
  let mut den_lcm = 1i128;
  for &(_, d) in &rats {
    den_lcm = den_lcm / gcd_i128(den_lcm, d).max(1) * d;
  }
  let ints: Vec<i128> = rats.iter().map(|&(n, d)| n * (den_lcm / d)).collect();
  Ok(Some(make_square_free(&make_primitive_monic(&ints))))
}

/// A rational polynomial in a single algebraic generator α; `generator:
/// None` means nothing but rational constants have been seen yet.
#[derive(Clone)]
struct GenPoly {
  generator: Option<Expr>,
  coeffs: Vec<Rat>,
}

/// Overflow-checked rational arithmetic. The collected coefficients come
/// from arbitrary user input, so a product that leaves `i128` abandons the
/// fast path instead of panicking (or, in a release build, wrapping to a
/// wrong minimal polynomial).
fn rat_try_mul(a: Rat, b: Rat) -> Option<Rat> {
  Some(rat_reduce(a.0.checked_mul(b.0)?, a.1.checked_mul(b.1)?))
}

fn rat_try_add(a: Rat, b: Rat) -> Option<Rat> {
  let n = a.0.checked_mul(b.1)?.checked_add(b.0.checked_mul(a.1)?)?;
  Some(rat_reduce(n, a.1.checked_mul(b.1)?))
}

/// Collect `expr` as a rational polynomial in one algebraic generator.
///
/// Anything that is not built from rationals by `+`, `-`, `*` and
/// non-negative integer powers is taken to *be* the generator; a second,
/// different generator abandons the collection (the pairwise-resultant path
/// handles genuinely multi-generator expressions).
fn collect_gen_poly(expr: &Expr, depth: usize) -> Option<GenPoly> {
  if depth > 32 {
    return None;
  }
  let constant = |r: Rat| GenPoly {
    generator: None,
    coeffs: vec![r],
  };
  let atom = |e: &Expr| GenPoly {
    generator: Some(e.clone()),
    coeffs: vec![(0, 1), (1, 1)],
  };
  match expr {
    Expr::Integer(n) => Some(constant((*n, 1))),
    Expr::Real(_) => None,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
          Some(constant(rat_reduce(*n, *d)))
        }
        _ => None,
      }
    }
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      let mut acc = collect_gen_poly(&args[0], depth + 1)?;
      for a in &args[1..] {
        acc = gen_add(&acc, &collect_gen_poly(a, depth + 1)?)?;
      }
      Some(acc)
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      let mut acc = collect_gen_poly(&args[0], depth + 1)?;
      for a in &args[1..] {
        acc = gen_mul(&acc, &collect_gen_poly(a, depth + 1)?)?;
      }
      Some(acc)
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => gen_mul(&collect_gen_poly(operand, depth + 1)?, &constant((-1, 1))),
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus => gen_add(
        &collect_gen_poly(left, depth + 1)?,
        &collect_gen_poly(right, depth + 1)?,
      ),
      BinaryOperator::Minus => gen_add(
        &collect_gen_poly(left, depth + 1)?,
        &gen_mul(&collect_gen_poly(right, depth + 1)?, &constant((-1, 1)))?,
      ),
      BinaryOperator::Times => gen_mul(
        &collect_gen_poly(left, depth + 1)?,
        &collect_gen_poly(right, depth + 1)?,
      ),
      BinaryOperator::Divide => {
        let divisor = collect_gen_poly(right, depth + 1)?;
        // Only division by a rational stays inside this representation;
        // inverting a field element would need the extended Euclid step.
        if divisor.generator.is_some() || divisor.coeffs.len() != 1 {
          return None;
        }
        let (n, d) = divisor.coeffs[0];
        if n == 0 {
          return None;
        }
        gen_mul(
          &collect_gen_poly(left, depth + 1)?,
          &constant(rat_reduce(d, n)),
        )
      }
      BinaryOperator::Power => gen_power(left, right, depth, expr),
      _ => Some(atom(expr)),
    },
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      gen_power(&args[0], &args[1], depth, expr)
    }
    _ => Some(atom(expr)),
  }
}

/// `base^exponent` inside [`collect_gen_poly`]. A non-negative integer
/// exponent raises the collected polynomial; anything else (a radical, a
/// negative power) makes the whole power the generator.
fn gen_power(
  base: &Expr,
  exponent: &Expr,
  depth: usize,
  whole: &Expr,
) -> Option<GenPoly> {
  let Some(Expr::Integer(n)) = (match exponent {
    Expr::Integer(n) => Some(Expr::Integer(*n)),
    _ => None,
  }) else {
    return Some(GenPoly {
      generator: Some(whole.clone()),
      coeffs: vec![(0, 1), (1, 1)],
    });
  };
  if !(0..=32).contains(&n) {
    return Some(GenPoly {
      generator: Some(whole.clone()),
      coeffs: vec![(0, 1), (1, 1)],
    });
  }
  let factor = collect_gen_poly(base, depth + 1)?;
  let mut acc = GenPoly {
    generator: factor.generator.clone(),
    coeffs: vec![(1, 1)],
  };
  for _ in 0..n {
    acc = gen_mul(&acc, &factor)?;
  }
  Some(acc)
}

/// The generator shared by two collected polynomials, or `None` when they
/// disagree (which abandons the fast path).
fn gen_shared_generator(a: &GenPoly, b: &GenPoly) -> Option<Option<Expr>> {
  match (&a.generator, &b.generator) {
    (Some(x), Some(y))
      if crate::evaluator::pattern_matching::expr_equal(x, y) =>
    {
      Some(Some(x.clone()))
    }
    (Some(_), Some(_)) => None,
    (Some(x), None) => Some(Some(x.clone())),
    (None, Some(y)) => Some(Some(y.clone())),
    (None, None) => Some(None),
  }
}

fn gen_add(a: &GenPoly, b: &GenPoly) -> Option<GenPoly> {
  let generator = gen_shared_generator(a, b)?;
  let mut coeffs = vec![(0i128, 1i128); a.coeffs.len().max(b.coeffs.len())];
  for (i, &c) in a.coeffs.iter().enumerate() {
    coeffs[i] = rat_try_add(coeffs[i], c)?;
  }
  for (i, &c) in b.coeffs.iter().enumerate() {
    coeffs[i] = rat_try_add(coeffs[i], c)?;
  }
  Some(GenPoly { generator, coeffs })
}

fn gen_mul(a: &GenPoly, b: &GenPoly) -> Option<GenPoly> {
  let generator = gen_shared_generator(a, b)?;
  let mut coeffs = vec![(0i128, 1i128); a.coeffs.len() + b.coeffs.len() - 1];
  for (i, &x) in a.coeffs.iter().enumerate() {
    if x.0 == 0 {
      continue;
    }
    for (j, &y) in b.coeffs.iter().enumerate() {
      if y.0 == 0 {
        continue;
      }
      coeffs[i + j] = rat_try_add(coeffs[i + j], rat_try_mul(x, y)?)?;
    }
  }
  Some(GenPoly { generator, coeffs })
}

/// Reduce a rational polynomial modulo the integer polynomial `modulus`,
/// returning exactly `deg(modulus)` coefficients.
fn reduce_rational_poly(coeffs: &[Rat], modulus: &[i128]) -> Option<Vec<Rat>> {
  let degree = modulus.len().checked_sub(1)?;
  if degree == 0 {
    return None;
  }
  let leading = (*modulus.last()?, 1i128);
  let mut rest = coeffs.to_vec();
  while rest.len() > degree {
    let top = rest.len() - 1;
    let factor = rat_try_mul(rest[top], (leading.1, leading.0))?;
    if factor.0 != 0 {
      for (j, &m) in modulus.iter().enumerate() {
        let term = rat_try_mul(factor, (-m, 1))?;
        let slot = top - degree + j;
        rest[slot] = rat_try_add(rest[slot], term)?;
      }
    }
    rest.pop();
  }
  rest.resize(degree, (0, 1));
  Some(rest)
}

/// Minimal polynomial of a rational polynomial in one algebraic generator α
/// — a Demonstration's coordinate table stated in a number field is written
/// exactly this way (`1/144 + α/18 + 5 α^2/288` for a cubic α).
///
/// Composing such a sum with pairwise resultants multiplies the degrees
/// together (3 · 3 · 3 = 27 for a three-term sum over a cubic) and then has
/// to factor a degree-27 integer polynomial with enormous coefficients just
/// to recover the cubic answer — minutes of work per coordinate. Inside
/// Q(α) the element is a vector, and the characteristic polynomial of
/// multiplication by it has the field's own degree, so the answer comes out
/// of a 3×3 determinant instead.
fn single_generator_minpoly(
  expr: &Expr,
) -> Result<Option<Vec<i128>>, InterpreterError> {
  let Some(collected) = collect_gen_poly(expr, 0) else {
    return Ok(None);
  };
  let Some(generator) = collected.generator else {
    return Ok(None);
  };
  // The generator alone is the caller's own job (and recursing on it here
  // would not terminate); this path is for genuine combinations.
  if crate::evaluator::pattern_matching::expr_equal(&generator, expr) {
    return Ok(None);
  }
  let Some(modulus) = compute_minpoly_coeffs(&generator)? else {
    return Ok(None);
  };
  let degree = modulus.len() - 1;
  if !(2..=8).contains(&degree) {
    return Ok(None);
  }
  let Some(value) = reduce_rational_poly(&collected.coeffs, &modulus) else {
    return Ok(None);
  };

  // Multiplication matrix: column i holds the coefficients of value · α^i.
  let mut mat = vec![vec![(0i128, 1i128); degree]; degree];
  for i in 0..degree {
    let mut shifted = vec![(0i128, 1i128); i];
    shifted.extend_from_slice(&value);
    let Some(column) = reduce_rational_poly(&shifted, &modulus) else {
      return Ok(None);
    };
    for (row, &entry) in column.iter().enumerate() {
      mat[row][i] = entry;
    }
  }

  let Some(candidate) = char_poly_of_rational_matrix(&mat)? else {
    return Ok(None);
  };
  // An element may generate only a subfield (α + α^2 can land in a
  // quadratic subfield of a quartic), leaving the characteristic polynomial
  // reducible; keep the factor that actually vanishes at the value.
  Ok(Some(match numeric_value_of(expr) {
    Some(val) => pick_irreducible_factor(&candidate, val),
    None => candidate,
  }))
}

/// Reduce a polynomial to its square-free part (remove repeated factors).
/// A minimal polynomial is always square-free, so this corrects a candidate
/// like `(x^2+2)^2` to `x^2+2`. For a square-free input, gcd(p, p') is a
/// constant and the polynomial is returned unchanged.
fn make_square_free(coeffs: &[i128]) -> Vec<i128> {
  if coeffs.len() <= 2 {
    return make_primitive_monic(coeffs);
  }
  let deriv = poly_derivative_i128(coeffs);
  if deriv.iter().all(|&c| c == 0) {
    return make_primitive_monic(coeffs);
  }
  if let Some(g) = poly_gcd(coeffs, &deriv)
    && g.len() > 1
    && let Some(q) = poly_exact_divide(coeffs, &g)
  {
    return make_primitive_monic(&q);
  }
  make_primitive_monic(coeffs)
}

/// Make polynomial primitive (divide by GCD of coefficients) and monic
fn make_primitive_monic(coeffs: &[i128]) -> Vec<i128> {
  if coeffs.is_empty() || coeffs.iter().all(|&c| c == 0) {
    return vec![0];
  }
  let mut result = coeffs.to_vec();
  // Trim trailing zeros
  while result.len() > 1 && result.last() == Some(&0) {
    result.pop();
  }
  // Divide by GCD of coefficients
  let g = result
    .iter()
    .copied()
    .filter(|&c| c != 0)
    .fold(0i128, gcd_i128);
  if g > 1 {
    for c in &mut result {
      *c /= g;
    }
  }
  // Make leading coefficient positive (monic convention)
  if let Some(&lc) = result.last()
    && lc < 0
  {
    for c in &mut result {
      *c = -*c;
    }
  }
  result
}

/// Make primitive and check irreducibility, return Some if valid
fn make_primitive_and_irreducible(coeffs: &[i128]) -> std::vec::Vec<i128> {
  let result = make_primitive_monic(coeffs);
  // For simple cases like x^n - a, check if this is already irreducible
  // by trying to factor
  let factors = try_factor_integer_poly(&result);
  if factors.len() == 1 {
    factors[0].clone()
  } else {
    // Return the factor of smallest degree > 0
    let mut best = result;
    for f in &factors {
      if f.len() > 1 && f.len() < best.len() {
        best.clone_from(f);
      }
    }
    make_primitive_monic(&best)
  }
}

/// Try to factor an integer polynomial, return list of irreducible factors
fn try_factor_integer_poly(coeffs: &[i128]) -> Vec<Vec<i128>> {
  if coeffs.len() <= 2 {
    return vec![coeffs.to_vec()];
  }

  // Try rational roots first (Rational Root Theorem)
  let a0 = coeffs[0].abs();
  let an = coeffs.last().copied().unwrap_or(1).abs();
  if a0 == 0 {
    // x divides the polynomial
    let reduced: Vec<i128> = coeffs[1..].to_vec();
    let mut factors = vec![vec![0, 1]]; // x
    let rest = try_factor_integer_poly(&reduced);
    factors.extend(rest);
    return factors;
  }

  // Find divisors of a0 and an
  let divs_a0 = small_divisors(a0);
  let divs_an = small_divisors(an);

  let mut remaining = coeffs.to_vec();
  let mut factors = Vec::new();

  'outer: loop {
    if remaining.len() <= 2 {
      factors.push(remaining);
      return factors;
    }

    for &p in &divs_a0 {
      for &q in &divs_an {
        for &sign in &[1i128, -1] {
          let root_num = sign * p;
          let root_den = q;
          // Check if root_num/root_den is a root
          if eval_poly_rational(&remaining, root_num, root_den)
            == num_bigint::BigInt::from(0)
          {
            // Divide by (root_den * x - root_num)
            let divisor = vec![-root_num, root_den];
            if let Some(quotient) = poly_exact_divide(&remaining, &divisor) {
              factors.push(make_primitive_monic(&divisor));
              remaining = make_primitive_monic(&quotient);
              continue 'outer;
            }
          }
        }
      }
    }
    // No more rational roots found
    break;
  }

  // Beyond rational roots, hand the rest to the same Zassenhaus engine
  // `Factor` uses, so a candidate that splits into two irreducible cubics
  // (the shape a square root taken inside a cubic field produces) is
  // recognized here too rather than being reported as one Root object of
  // twice the true degree.
  if remaining.len() > 3
    && let Some(split) = super::zassenhaus::zassenhaus_int_factors(&remaining)
  {
    let split: Vec<Vec<i128>> =
      split.into_iter().filter(|f| f.len() > 1).collect();
    if split.len() > 1 {
      factors.extend(split);
      return factors;
    }
  }

  // Try to factor what's left using poly_gcd with derivative
  if remaining.len() > 2 {
    // Check if it has repeated factors
    let deriv = poly_derivative_i128(&remaining);
    if let Some(g) = poly_gcd(&remaining, &deriv)
      && g.len() > 1
    {
      // Has repeated factors
      if let Some(q) = poly_exact_divide(&remaining, &g) {
        let sq_free = make_primitive_monic(&q);
        if sq_free.len() > 1 && sq_free.len() < remaining.len() {
          factors.push(sq_free);
          return factors;
        }
      }
    }
  }

  factors.push(remaining);
  factors
}

/// Pick the irreducible factor of a polynomial that vanishes at the given numeric value
fn pick_irreducible_factor(coeffs: &[i128], val: f64) -> std::vec::Vec<i128> {
  if coeffs.len() <= 2 {
    return coeffs.to_vec();
  }

  let factors = try_factor_integer_poly(coeffs);
  if factors.len() <= 1 {
    return coeffs.to_vec();
  }

  // Find the factor closest to zero at val
  let mut best = coeffs.to_vec();
  let mut best_eval = eval_poly_f64(coeffs, val).abs();

  for f in &factors {
    if f.len() <= 1 {
      continue;
    }
    let ev = eval_poly_f64(f, val).abs();
    if ev < best_eval || (ev == best_eval && f.len() < best.len()) {
      best.clone_from(f);
      best_eval = ev;
    }
  }

  make_primitive_monic(&best)
}

/// Evaluate polynomial at f64 value
fn eval_poly_f64(coeffs: &[i128], x: f64) -> f64 {
  let mut result = 0.0f64;
  let mut xpow = 1.0f64;
  for &c in coeffs {
    result += c as f64 * xpow;
    xpow *= x;
  }
  result
}

/// Evaluate polynomial with rational root: p(num/den) * den^degree
/// (In big integers: the powers outgrow i128 for high degrees.)
fn eval_poly_rational(
  coeffs: &[i128],
  num: i128,
  den: i128,
) -> num_bigint::BigInt {
  use num_bigint::BigInt;
  let n = coeffs.len() - 1;
  let (num, den) = (BigInt::from(num), BigInt::from(den));
  let mut result = BigInt::from(0);
  let mut num_pow = BigInt::from(1);
  let mut den_pow = num_traits::pow(den.clone(), n);
  for &c in coeffs {
    result += BigInt::from(c) * &num_pow * &den_pow;
    num_pow *= &num;
    if den_pow != BigInt::from(0) {
      den_pow /= &den;
    }
  }
  result
}

/// Polynomial derivative
fn poly_derivative_i128(coeffs: &[i128]) -> Vec<i128> {
  if coeffs.len() <= 1 {
    return vec![0];
  }
  coeffs
    .iter()
    .enumerate()
    .skip(1)
    .map(|(i, &c)| c * i as i128)
    .collect()
}

/// Replace x with -x in polynomial: negate odd-degree coefficients
fn negate_var_in_poly(coeffs: &[i128]) -> Vec<i128> {
  coeffs
    .iter()
    .enumerate()
    .map(|(i, &c)| if i % 2 == 1 { -c } else { c })
    .collect()
}

/// Collect factors from a Times expression
fn collect_times_factors(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let mut factors = collect_times_factors(left);
      factors.extend(collect_times_factors(right));
      factors
    }
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    _ => vec![expr.clone()],
  }
}

/// Small divisors of a positive integer (for root-finding)
fn small_divisors(n: i128) -> Vec<i128> {
  if n == 0 {
    return vec![1];
  }
  let n = n.abs();
  let mut divs = Vec::new();
  let limit = (n as f64).sqrt() as i128 + 1;
  for d in 1..=limit.min(1000) {
    if n % d == 0 {
      divs.push(d);
      if d != n / d {
        divs.push(n / d);
      }
    }
  }
  divs.sort_unstable();
  divs
}

/// Numeric value of an expression via `N[...]`, used to pick the right
/// irreducible factor for Root objects (whose value `expr_to_f64` cannot
/// see directly).
fn numeric_value_of(expr: &Expr) -> Option<f64> {
  if let Some(v) = expr_to_f64(expr) {
    return Some(v);
  }
  match crate::evaluator::evaluate_expr_to_expr(&call1("N", expr.clone())) {
    Ok(Expr::Real(v)) => Some(v),
    Ok(Expr::Integer(n)) => Some(n as f64),
    _ => None,
  }
}

/// NumberFieldSignature[a] — the signature {r1, r2} of the number field
/// Q(a): its minimal polynomial has r1 real roots and r2 complex-conjugate
/// pairs. Extra arguments are interpreted as a Root specification
/// (`NumberFieldSignature[f, k]` ≡ `NumberFieldSignature[Root[f, k]]`),
/// and non-algebraic arguments emit `nalg` and stay unevaluated — both
/// matching wolframscript.
pub fn number_field_signature_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let alpha = if args.len() == 1 {
    args[0].clone()
  } else if let [Expr::Function { body }, index @ Expr::Integer(k)] = args
    && let Ok(degree) = crate::evaluator::evaluate_expr_to_expr(&call(
      "Exponent",
      vec![
        crate::syntax::substitute_slots(body, &[id_expr("x$Signature")]),
        id_expr("x$Signature"),
      ],
    ))
    && let Expr::Integer(degree) = degree
    && !(1..=degree).contains(k)
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "NumberFieldSignature::rnum: {} is not a valid root number.",
      &[index],
    ));
    return Ok(unevaluated("NumberFieldSignature", args));
  } else {
    // The `Root` these arguments name; its own complaints (`Root::nup`) are
    // not this call's, which reports `nalg` for it.
    let snapshot = crate::snapshot_warnings();
    crate::push_quiet();
    let root =
      crate::evaluator::evaluate_expr_to_expr(&unevaluated("Root", args));
    crate::pop_quiet();
    crate::restore_warnings(snapshot);
    root?
  };
  let no_root = matches!(&alpha, Expr::FunctionCall { name, args }
    if name == "Root" && matches!(args.get(1), Some(Expr::Integer(..=0))));
  if !no_root && let Some(coeffs) = compute_minpoly_coeffs(&alpha)? {
    let coeffs = make_square_free(&coeffs);
    let deg = coeffs.len() - 1;
    if deg >= 1 {
      let r1 = sturm_real_root_count(&coeffs);
      return Ok(Expr::List(
        vec![
          Expr::Integer(r1 as i128),
          Expr::Integer(((deg - r1) / 2) as i128),
        ]
        .into(),
      ));
    }
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "NumberFieldSignature::nalg: ",
    &alpha,
    " is not an explicit algebraic number.",
  ));
  Ok(unevaluated("NumberFieldSignature", args))
}

/// Minimal-polynomial coefficients (ascending, primitive, positive leading
/// coefficient) of an explicit algebraic number, or None.
fn algebraic_minpoly(
  expr: &Expr,
) -> Result<Option<Vec<i128>>, InterpreterError> {
  if let Some(coeffs) = compute_minpoly_coeffs(expr)? {
    let coeffs = refine_minimal_coeffs(expr, &make_square_free(&coeffs));
    if coeffs.len() >= 2 {
      return Ok(Some(coeffs));
    }
  }
  Ok(None)
}

/// Emit `<head>::nalg` and return the unevaluated call, the shared failure
/// path of the AlgebraicNumber* functions (AlgebraicUnitQ instead returns
/// False without a message).
fn nalg_unevaluated(head: &str, args: &[Expr]) -> Expr {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{head}::nalg: "),
    &args[0],
    " is not an explicit algebraic number.",
  ));
  unevaluated(head, args)
}

/// AlgebraicUnitQ[a] — True iff a is an algebraic integer whose reciprocal
/// is also an algebraic integer: the minimal polynomial is monic with
/// constant term ±1. Non-algebraic input gives False without a message.
pub fn algebraic_unit_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let is_unit = match algebraic_minpoly(&args[0])? {
    Some(c) => *c.last().unwrap() == 1 && c[0].abs() == 1,
    None => false,
  };
  Ok(bool_expr(is_unit))
}

/// AlgebraicNumberNorm[a] — the product of all conjugates of a over Q:
/// (-1)^n * c_0/c_n for the degree-n minimal polynomial.
pub fn algebraic_number_norm_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Some(c) = algebraic_minpoly(&args[0])? else {
    return Ok(nalg_unevaluated("AlgebraicNumberNorm", args));
  };
  let n = c.len() - 1;
  let sign = if n % 2 == 0 { 1 } else { -1 };
  crate::evaluator::evaluate_expr_to_expr(&div2(
    Expr::Integer(sign * c[0]),
    Expr::Integer(*c.last().unwrap()),
  ))
}

/// AlgebraicNumberTrace[a] — the sum of all conjugates of a over Q:
/// -c_(n-1)/c_n for the degree-n minimal polynomial.
pub fn algebraic_number_trace_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Some(c) = algebraic_minpoly(&args[0])? else {
    return Ok(nalg_unevaluated("AlgebraicNumberTrace", args));
  };
  let n = c.len() - 1;
  crate::evaluator::evaluate_expr_to_expr(&div2(
    Expr::Integer(-c[n - 1]),
    Expr::Integer(c[n]),
  ))
}

/// AlgebraicNumberTrace / AlgebraicNumberNorm [a, Extension -> θ]: the
/// trace or norm of a over the field K = Q(θ), which is the one over Q(a)
/// taken [K : Q(a)] times (summed or multiplied). Requires a ∈ K.
pub fn algebraic_number_trace_norm_in_field(
  head: &str,
  args: &[Expr],
  theta: &Expr,
) -> Result<Expr, InterpreterError> {
  let (ca, ct) = (algebraic_minpoly(&args[0])?, algebraic_minpoly(theta)?);
  if ct.is_none() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::nalg: "),
      theta,
      " is not an explicit algebraic number.",
    ));
  }
  let (Some(ca), Some(ct)) = (ca, ct) else {
    return Ok(unevaluated(head, args));
  };
  let (deg_a, deg_k) = (ca.len() - 1, ct.len() - 1);
  let outside = || {
    crate::emit_message(&crate::syntax::format_message_slots(
      "ToNumberField::nnfel: {} does not belong to the algebraic number \
       field generated by {}.",
      &[&args[0], &root_of_unity_as_power(theta)],
    ));
    Ok(unevaluated(head, args))
  };
  if deg_k % deg_a != 0 {
    return outside();
  }
  // a ∈ Q(θ) exactly when θ + c a generates no larger field (checked for a
  // few c, which avoids an accidental drop in degree).
  if deg_a > 1 {
    for c in 1..=3 {
      let sum = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
        theta.clone(),
        times(vec![Expr::Integer(c), args[0].clone()]),
      ]))?;
      match algebraic_minpoly(&sum)? {
        Some(cs) if cs.len() - 1 <= deg_k => {}
        _ => return outside(),
      }
    }
  }
  let m = (deg_k / deg_a) as i128;
  let base = if head == "AlgebraicNumberTrace" {
    algebraic_number_trace_ast(&args[..1])?
  } else {
    algebraic_number_norm_ast(&args[..1])?
  };
  crate::evaluator::evaluate_expr_to_expr(&if head == "AlgebraicNumberTrace" {
    times(vec![Expr::Integer(m), base])
  } else {
    pow(base, Expr::Integer(m))
  })
}

/// `(-1)^r` for `E^(I r Pi)`.
fn root_of_unity_as_power(e: &Expr) -> Expr {
  let power = || {
    let (base, exponent) = extract_base_and_exp(e);
    if !matches!(base, Expr::Constant(ref c) | Expr::Identifier(ref c)
      if c == "E")
    {
      return None;
    }
    let turns = crate::evaluator::evaluate_expr_to_expr(&div2(
      exponent,
      times(vec![const_expr("I"), const_expr("Pi")]),
    ))
    .ok()?;
    crate::functions::math_ast::expr_to_rational(&turns)?;
    crate::evaluator::evaluate_expr_to_expr(&pow(Expr::Integer(-1), turns)).ok()
  };
  power().unwrap_or_else(|| e.clone())
}

/// AlgebraicNumberDenominator[a] — the smallest positive integer d such
/// that d*a is an algebraic integer: the minimal polynomial of d*a is
/// (up to content) sum c_k d^(n-k) x^k, which is monic exactly when
/// c_n divides every c_k d^(n-k).
pub fn algebraic_number_denominator_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Some(c) = algebraic_minpoly(&args[0])? else {
    return Ok(nalg_unevaluated("AlgebraicNumberDenominator", args));
  };
  // The least d with lc | c[k] * d^(n - k) for every k < n (that makes
  // d * alpha a root of a monic integer polynomial). Prime by prime of lc:
  // with p^e || lc, d needs v_p(d) >= (e - v_p(c[k])) / (n - k), rounded
  // up, for each nonzero c[k]. A search over d = 1, 2, ... lc took 10^30
  // steps for AlgebraicNumberDenominator[10^-30].
  let n = c.len() - 1;
  let lc = c[n].unsigned_abs();
  let Some(primes) = crate::functions::math_ast::prime_factorization_u128(lc)
  else {
    return Ok(nalg_unevaluated("AlgebraicNumberDenominator", args));
  };
  let valuation = |mut x: u128, p: u128| -> u32 {
    let mut v = 0;
    while x.is_multiple_of(p) {
      x /= p;
      v += 1;
    }
    v
  };
  let mut d = BigInt::from(1);
  for (p, e) in primes {
    let needed = (0..n)
      .filter(|&k| c[k] != 0)
      .map(|k| {
        let short = e.saturating_sub(valuation(c[k].unsigned_abs(), p));
        short.div_ceil((n - k) as u32)
      })
      .max()
      .unwrap_or(0);
    d *= BigInt::from(p).pow(needed);
  }
  Ok(crate::functions::math_ast::bigint_to_expr(d))
}

/// Count the real roots of a square-free integer polynomial with a Sturm
/// chain over exact big-integer arithmetic (pseudo-remainders scaled by
/// positive constants so the sign structure is preserved).
fn sturm_real_root_count(coeffs: &[i128]) -> usize {
  use num_traits::{Signed, Zero};

  fn trim(mut v: Vec<BigInt>) -> Vec<BigInt> {
    while v.len() > 1 && v.last().is_some_and(num_traits::Zero::is_zero) {
      v.pop();
    }
    v
  }

  fn content_reduce(v: &[BigInt]) -> Vec<BigInt> {
    let mut g = BigInt::ZERO;
    for c in v {
      g = gcd_bigint(&g, c);
    }
    if g > BigInt::from(1) {
      v.iter().map(|c| c / &g).collect()
    } else {
      v.to_vec()
    }
  }

  // Pseudo-remainder of a by b, scaled by the positive constant
  // |lc(b)|^(deg a - deg b + 1) so integer division stays exact and the
  // sign of the true remainder is preserved.
  fn pseudo_rem(a: &[BigInt], b: &[BigInt]) -> Vec<BigInt> {
    let lc = b.last().unwrap().clone();
    let delta = a.len() - b.len();
    let scale = lc.abs().pow(delta as u32 + 1);
    let mut r: Vec<BigInt> = a.iter().map(|c| c * &scale).collect();
    while r.len() >= b.len() && !(r.len() == 1 && r[0].is_zero()) {
      let q = r.last().unwrap() / &lc;
      let shift = r.len() - b.len();
      for (i, bc) in b.iter().enumerate() {
        let idx = shift + i;
        let sub = bc * &q;
        r[idx] -= sub;
      }
      r = trim(r);
      if r.len() < b.len() {
        break;
      }
    }
    r
  }

  let p0 = trim(coeffs.iter().map(|&c| BigInt::from(c)).collect());
  if p0.len() <= 1 {
    return 0;
  }
  let p1: Vec<BigInt> = p0
    .iter()
    .enumerate()
    .skip(1)
    .map(|(i, c)| c * BigInt::from(i as i64))
    .collect();
  let mut chain = vec![p0, trim(p1)];
  loop {
    let b = chain.last().unwrap();
    if b.len() <= 1 && b[0].is_zero() {
      chain.pop();
      break;
    }
    if b.len() == 1 {
      break;
    }
    let a = &chain[chain.len() - 2];
    let r = trim(pseudo_rem(a, b));
    if r.iter().all(num_traits::Zero::is_zero) {
      break;
    }
    let neg: Vec<BigInt> = content_reduce(&r).iter().map(|c| -c).collect();
    chain.push(neg);
  }

  let variations = |at_neg_inf: bool| -> usize {
    let mut count = 0usize;
    let mut prev = 0i8;
    for p in &chain {
      let lc = p.last().unwrap();
      let mut s: i8 = if lc.is_zero() {
        0
      } else if lc.is_positive() {
        1
      } else {
        -1
      };
      if at_neg_inf && (p.len() - 1) % 2 == 1 {
        s = -s;
      }
      if s != 0 {
        if prev != 0 && s != prev {
          count += 1;
        }
        prev = s;
      }
    }
    count
  };

  variations(true) - variations(false)
}

/// NumberFieldDiscriminant[a] — the discriminant of the number field
/// Q(a). Rationals give 1; quadratic fields give the fundamental
/// discriminant of b^2 - 4 a c; for degree >= 3 with a monic minimal
/// polynomial the polynomial discriminant is returned when Z[a] is
/// p-maximal (Dedekind's criterion) at every prime whose square divides
/// it, and the call stays unevaluated otherwise (wolframscript computes
/// the full conductor there). Non-algebraic input emits nalg.
pub fn number_field_discriminant_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("NumberFieldDiscriminant", args));
  if args.len() != 1 {
    return unevaluated();
  }
  let ev = crate::evaluator::evaluate_expr_to_expr;
  // The powers of a root lie in the field of the root itself.
  if let Some((base @ Expr::Integer(_), exponent)) =
    crate::functions::symbolic_sums::as_power(&args[0])
    && let Some((p, q)) =
      crate::functions::math_ast::expr_to_rational(&exponent)
    && p != 1
    && q > 2
  {
    let root = pow2(base, crate::functions::math_ast::make_rational(1, q));
    let value = number_field_discriminant_ast(&[ev(&root)?])?;
    return if matches!(value, Expr::FunctionCall { .. }) {
      unevaluated()
    } else {
      Ok(value)
    };
  }
  let var = id_expr("NumberFieldDiscriminant$x");
  let mp = minimal_polynomial_core(&[args[0].clone(), var.clone()])?;
  if matches!(&mp, Expr::FunctionCall { name, .. } if name == "MinimalPolynomial")
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "NumberFieldDiscriminant::nalg: ",
      &args[0],
      " is not an explicit algebraic number.",
    ));
    return unevaluated();
  }
  // Integer coefficient list, constant first.
  let coeff_expr = ev(&call("CoefficientList", vec![mp.clone(), var.clone()]))?;
  let coeffs: Vec<i128> = match &coeff_expr {
    Expr::List(items) => {
      let cs: Option<Vec<i128>> = items
        .iter()
        .map(|e| match e {
          Expr::Integer(n) => Some(*n),
          _ => None,
        })
        .collect();
      match cs {
        Some(cs) if cs.len() >= 2 => cs,
        // Degree 0 (rational input never reaches here — its minimal
        // polynomial is linear) or non-integer coefficients.
        Some(_) => return Ok(Expr::Integer(1)),
        None => return unevaluated(),
      }
    }
    _ => return unevaluated(),
  };
  let degree = coeffs.len() - 1;
  if degree <= 1 {
    return Ok(Expr::Integer(1));
  }
  if degree == 2 {
    let (c, b, a) = (coeffs[0], coeffs[1], coeffs[2]);
    let d = b.checked_mul(b).and_then(|b2| {
      a.checked_mul(c)
        .and_then(|ac| ac.checked_mul(4))
        .and_then(|f| b2.checked_sub(f))
    });
    let Some(d) = d else { return unevaluated() };
    let Some(d0) = squarefree_part(d) else {
      return unevaluated();
    };
    let fundamental = if d0.rem_euclid(4) == 1 { d0 } else { 4 * d0 };
    return Ok(Expr::Integer(fundamental));
  }
  // Degree >= 3: only the monic (algebraic-integer) case.
  if coeffs[degree] != 1 {
    return unevaluated();
  }
  let disc = ev(&call("Discriminant", vec![mp, var]))?;
  let Expr::Integer(disc) = disc else {
    return unevaluated();
  };
  if disc == 0 {
    return unevaluated();
  }
  let Some(square_primes) = primes_with_square_dividing(disc) else {
    return unevaluated();
  };
  for p in square_primes {
    match dedekind_p_maximal(&coeffs, p) {
      Some(true) => {}
      _ => return unevaluated(),
    }
  }
  Ok(Expr::Integer(disc))
}

/// The squarefree part of n (with n's sign), or None when the unfactored
/// remainder is too large to classify.
fn squarefree_part(n: i128) -> Option<i128> {
  if n == 0 {
    return None;
  }
  let sign = n.signum();
  let mut m = n.abs();
  let mut part: i128 = 1;
  let mut p: i128 = 2;
  while p * p <= m && p < 1_000_000 {
    let mut count = 0;
    while m % p == 0 {
      m /= p;
      count += 1;
    }
    if count % 2 == 1 {
      part *= p;
    }
    p += 1;
  }
  // The remainder is prime, 1, or a square of a prime > bound; larger
  // composites cannot be classified here.
  if m == 1 {
    Some(sign * part)
  } else {
    let root = (m as f64).sqrt().round() as i128;
    if root * root == m {
      Some(sign * part)
    } else if is_probable_prime(m) {
      Some(sign * part * m)
    } else {
      None
    }
  }
}

fn is_probable_prime(n: i128) -> bool {
  if n < 2 {
    return false;
  }
  for p in [2i128, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
    if n == p {
      return true;
    }
    if n % p == 0 {
      return false;
    }
  }
  // Deterministic Miller-Rabin for < 3.3e24 with these bases.
  let d = n - 1;
  let s = d.trailing_zeros();
  let d = d >> s;
  'witness: for a in [2i128, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
    let mut x = mod_pow(a, d, n);
    if x == 1 || x == n - 1 {
      continue;
    }
    for _ in 1..s {
      x = mod_mul(x, x, n);
      if x == n - 1 {
        continue 'witness;
      }
    }
    return false;
  }
  true
}

fn mod_mul(a: i128, b: i128, m: i128) -> i128 {
  // i128 multiplication can overflow for very large moduli; the values
  // here come from discriminants that already fit comfortably.
  ((a as u128).wrapping_mul(b as u128) % (m as u128)) as i128
}

fn mod_pow(mut base: i128, mut exp: i128, m: i128) -> i128 {
  let mut acc: i128 = 1;
  base %= m;
  while exp > 0 {
    if exp & 1 == 1 {
      acc = mod_mul(acc, base, m);
    }
    base = mod_mul(base, base, m);
    exp >>= 1;
  }
  acc
}

/// The primes whose square divides n, or None when n cannot be fully
/// classified by trial division.
fn primes_with_square_dividing(n: i128) -> Option<Vec<i128>> {
  let mut m = n.abs();
  let mut out = Vec::new();
  let mut p: i128 = 2;
  while p * p <= m && p < 1_000_000 {
    if m % p == 0 {
      let mut count = 0;
      while m % p == 0 {
        m /= p;
        count += 1;
      }
      if count >= 2 {
        out.push(p);
      }
    }
    p += 1;
  }
  if m == 1 {
    return Some(out);
  }
  let root = (m as f64).sqrt().round() as i128;
  if root * root == m && is_probable_prime(root) {
    out.push(root);
    Some(out)
  } else if is_probable_prime(m) {
    Some(out)
  } else {
    None
  }
}

/// Dedekind's criterion: is Z[a] p-maximal for the monic minimal
/// polynomial f (coefficients constant-first)? With f-bar = g-bar h-bar
/// (g-bar the radical of f mod p) and F = (g h - f)/p, the order is
/// p-maximal iff gcd(F-bar, g-bar, h-bar) == 1 in F_p[x].
fn dedekind_p_maximal(coeffs: &[i128], p: i128) -> Option<bool> {
  // F_p[x] helpers on constant-first coefficient vectors.
  let norm = |v: &mut Vec<i128>| {
    while v.len() > 1 && *v.last()? == 0 {
      v.pop();
    }
    Some(())
  };
  let reduce = |v: &[i128]| -> Vec<i128> {
    let mut out: Vec<i128> = v.iter().map(|c| c.rem_euclid(p)).collect();
    while out.len() > 1 && *out.last().unwrap() == 0 {
      out.pop();
    }
    out
  };
  let inv = |a: i128| -> i128 { mod_pow(a.rem_euclid(p), p - 2, p) };
  let divmod = |num: &[i128], den: &[i128]| -> (Vec<i128>, Vec<i128>) {
    let mut rem = num.to_vec();
    let dl = den.len();
    if rem.len() < dl {
      return (vec![0], rem);
    }
    let mut quo = vec![0i128; rem.len() - dl + 1];
    let lead_inv = inv(den[dl - 1]);
    for i in (0..quo.len()).rev() {
      let c = mod_mul(rem[i + dl - 1], lead_inv, p);
      quo[i] = c;
      if c != 0 {
        for (j, d) in den.iter().enumerate() {
          rem[i + j] = (rem[i + j] - mod_mul(c, *d, p)).rem_euclid(p);
        }
      }
    }
    let mut r = rem;
    r.truncate(dl - 1);
    if r.is_empty() {
      r.push(0);
    }
    while r.len() > 1 && *r.last().unwrap() == 0 {
      r.pop();
    }
    (quo, r)
  };
  let is_zero = |v: &[i128]| v.len() == 1 && v[0] == 0;
  let gcd = |a: &[i128], b: &[i128]| -> Vec<i128> {
    let (mut x, mut y) = (reduce(a), reduce(b));
    while !is_zero(&y) {
      let (_, r) = divmod(&x, &y);
      x = y;
      y = r;
    }
    // Monicize.
    if !is_zero(&x) {
      let li = inv(*x.last().unwrap());
      for c in &mut x {
        *c = mod_mul(*c, li, p);
      }
    }
    x
  };
  let derivative = |v: &[i128]| -> Vec<i128> {
    if v.len() <= 1 {
      return vec![0];
    }
    reduce(
      &v[1..]
        .iter()
        .enumerate()
        .map(|(i, c)| c.checked_mul(i as i128 + 1).unwrap_or(0))
        .collect::<Vec<_>>(),
    )
  };
  let mul = |a: &[i128], b: &[i128]| -> Vec<i128> {
    let mut out = vec![0i128; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
      for (j, y) in b.iter().enumerate() {
        out[i + j] = (out[i + j] + mod_mul(*x, *y, p)).rem_euclid(p);
      }
    }
    out
  };

  let f_bar = reduce(coeffs);
  // g-bar: the radical (product of distinct irreducible factors) of
  // f mod p. When the derivative vanishes, f is a p-th power u(x)^p and
  // rad(f) = rad(u); in F_p the p-th root just contracts exponents
  // (Frobenius fixes the coefficients).
  fn radical(
    f: &[i128],
    p: i128,
    gcd: &dyn Fn(&[i128], &[i128]) -> Vec<i128>,
    divmod: &dyn Fn(&[i128], &[i128]) -> (Vec<i128>, Vec<i128>),
    derivative: &dyn Fn(&[i128]) -> Vec<i128>,
  ) -> Option<Vec<i128>> {
    let is_zero = |v: &[i128]| v.len() == 1 && v[0] == 0;
    if f.len() <= 1 {
      return Some(vec![1]);
    }
    let d = derivative(f);
    if is_zero(&d) {
      // p-th root: keep the coefficients at exponents divisible by p.
      let mut u = Vec::new();
      for (i, c) in f.iter().enumerate() {
        if (i as i128) % p == 0 {
          u.push(*c);
        } else if *c != 0 {
          return None;
        }
      }
      return radical(&u, p, gcd, divmod, derivative);
    }
    let g = gcd(f, &d);
    // w: each factor with multiplicity not divisible by p, once.
    let (w, r) = divmod(f, &g);
    if !is_zero(&r) {
      return None;
    }
    // m: the p-th-power part — g with all w-factors stripped.
    let mut m = g;
    loop {
      let c = gcd(&m, &w);
      if c.len() <= 1 {
        break;
      }
      let (q, r) = divmod(&m, &c);
      if !is_zero(&r) {
        return None;
      }
      m = q;
    }
    let r2 = radical(&m, p, gcd, divmod, derivative)?;
    // Combine, dividing out any overlap.
    let overlap = gcd(&w, &r2);
    let (extra, r) = divmod(&r2, &overlap);
    if !is_zero(&r) {
      return None;
    }
    let mut out = vec![0i128; w.len() + extra.len() - 1];
    for (i, x) in w.iter().enumerate() {
      for (j, y) in extra.iter().enumerate() {
        out[i + j] = (out[i + j] + x * y).rem_euclid(p);
      }
    }
    while out.len() > 1 && *out.last().unwrap() == 0 {
      out.pop();
    }
    Some(out)
  }
  let g_bar = radical(&f_bar, p, &gcd, &divmod, &derivative)?;
  let (h_bar, hr) = divmod(&f_bar, &g_bar);
  if !is_zero(&hr) {
    return None;
  }
  // Lift g, h to Z[x] with coefficients in 0..p, F = (g h - f)/p.
  let gh = {
    let mut out = vec![0i128; g_bar.len() + h_bar.len() - 1];
    for (i, x) in g_bar.iter().enumerate() {
      for (j, y) in h_bar.iter().enumerate() {
        out[i + j] = out[i + j].checked_add(x.checked_mul(*y)?)?;
      }
    }
    out
  };
  let mut big_f = vec![0i128; gh.len().max(coeffs.len())];
  for (i, c) in gh.iter().enumerate() {
    big_f[i] = *c;
  }
  for (i, c) in coeffs.iter().enumerate() {
    big_f[i] = big_f[i].checked_sub(*c)?;
  }
  if big_f.iter().any(|c| c % p != 0) {
    return None;
  }
  let f_over_p: Vec<i128> = big_f.iter().map(|c| c / p).collect();
  let f_over_p_bar = reduce(&f_over_p);
  let mut acc = gcd(&f_over_p_bar, &g_bar);
  acc = gcd(&acc, &h_bar);
  // Suppress the unused-mul warning path.
  let _ = mul;
  norm(&mut acc)?;
  Some(acc.len() == 1 && acc[0] != 0)
}

/// NumberFieldClassNumber[a] — the class number of Q(a). Rational numbers
/// give 1; quadratic fields are counted with reduced binary quadratic forms
/// of the field discriminant. Higher degrees stay unevaluated.
pub fn number_field_class_number_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("NumberFieldClassNumber", args));
  if args.len() != 1 {
    return unevaluated();
  }
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let var = id_expr("NumberFieldClassNumber$x");
  let mp = minimal_polynomial_core(&[args[0].clone(), var.clone()])?;
  if matches!(&mp, Expr::FunctionCall { name, .. } if name == "MinimalPolynomial")
  {
    return unevaluated();
  }
  let degree = ev(&call("Exponent", vec![mp, var]))?;
  match degree {
    Expr::Integer(1) => Ok(Expr::Integer(1)),
    Expr::Integer(2) => {
      let disc = number_field_discriminant_ast(args)?;
      match disc {
        Expr::Integer(d) if d.abs() < 1 << 40 => {
          Ok(Expr::Integer(quadratic_class_number(d)))
        }
        _ => unevaluated(),
      }
    }
    _ => unevaluated(),
  }
}

fn gcd_i128(a: i128, b: i128) -> i128 {
  if b == 0 { a.abs() } else { gcd_i128(b, a % b) }
}

/// Class number of the quadratic field with fundamental discriminant `d`.
/// Imaginary fields count reduced positive definite forms; real fields count
/// cycles of reduced indefinite forms (the narrow class number) and halve it
/// when the fundamental unit has norm +1.
fn quadratic_class_number(d: i128) -> i128 {
  if d < 0 {
    let mut h = 0;
    let mut a: i128 = 1;
    while 3 * a * a <= -d {
      for b in -a + 1..=a {
        if (b * b - d) % (4 * a) != 0 {
          continue;
        }
        let c = (b * b - d) / (4 * a);
        if c < a || (c == a && b < 0) {
          continue;
        }
        if gcd_i128(gcd_i128(a, b), c) == 1 {
          h += 1;
        }
      }
      a += 1;
    }
    return h;
  }
  let sqrt_d = (d as f64).sqrt();
  let isqrt = {
    let mut r = sqrt_d as i128;
    while r * r > d {
      r -= 1;
    }
    while (r + 1) * (r + 1) <= d {
      r += 1;
    }
    r
  };
  // Reduced forms (a, b, c): 0 < b < √d and √d - b < 2|a| < √d + b.
  let mut forms: Vec<(i128, i128, i128)> = Vec::new();
  for b in 1..=isqrt {
    if (b * b - d) % 4 != 0 || b * b == d {
      continue;
    }
    let ac = (b * b - d) / 4; // negative
    for a_abs in 1..=(-ac) {
      if ac % a_abs != 0 {
        continue;
      }
      let two_a = (2 * a_abs) as f64;
      if !(sqrt_d - (b as f64) < two_a && two_a < sqrt_d + b as f64) {
        continue;
      }
      for a in [a_abs, -a_abs] {
        let c = ac / a;
        if gcd_i128(gcd_i128(a, b), c) == 1 {
          forms.push((a, b, c));
        }
      }
    }
  }
  // ρ(a, b, c) = (c, b', (b'² - d) / 4c) with b' ≡ -b (mod 2c) and
  // √d - 2|c| < b' < √d.
  let rho = |(_, b, c): (i128, i128, i128)| {
    let m = 2 * c.abs();
    let mut b2 = (-b).rem_euclid(m);
    // Largest b2 ≡ -b (mod m) below √d.
    let top = if isqrt * isqrt == d { isqrt - 1 } else { isqrt };
    b2 += ((top - b2).div_euclid(m)) * m;
    (c, b2, (b2 * b2 - d) / (4 * c))
  };
  let mut seen = std::collections::HashSet::new();
  let mut cycles = 0;
  let mut unit_norm_minus_one = false;
  for &f in &forms {
    if seen.contains(&f) {
      continue;
    }
    cycles += 1;
    let mut g = f;
    let mut cycle = Vec::new();
    for _ in 0..=forms.len() {
      if !seen.insert(g) {
        break;
      }
      cycle.push(g);
      g = rho(g);
    }
    if cycle.iter().any(|&(a, _, _)| a == 1)
      && cycle.iter().any(|&(a, _, _)| a == -1)
    {
      unit_norm_minus_one = true;
    }
  }
  if unit_norm_minus_one {
    cycles
  } else {
    cycles / 2
  }
}

/// NumberFieldFundamentalUnits[a] — the fundamental units of the ring of
/// integers of Q(a), each as `AlgebraicNumber[a, {c0, c1, …}]`. A rational
/// `a` or an imaginary quadratic field has none (`{}`); a real quadratic
/// field has one, the smallest unit greater than 1 for the root of `a`'s
/// minimal polynomial with +Sqrt[D]. Higher degrees stay unevaluated.
pub fn number_field_fundamental_units_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let held = || Ok(unevaluated("NumberFieldFundamentalUnits", args));
  let [a] = args else {
    return held();
  };
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let var = id_expr("NumberFieldFundamentalUnits$x");
  let mp = minimal_polynomial_core(&[a.clone(), var.clone()])?;
  if matches!(&mp, Expr::FunctionCall { name, .. } if name == "MinimalPolynomial")
  {
    return held();
  }
  let coefficients = ev(&call("CoefficientList", vec![mp, var]))?;
  let Expr::List(cs) = &coefficients else {
    return held();
  };
  let rat = |e: &Expr| -> Option<(BigInt, BigInt)> {
    match e {
      Expr::Integer(n) => Some((BigInt::from(*n), BigInt::from(1))),
      Expr::BigInteger(n) => Some((n.clone(), BigInt::from(1))),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        let part = |x: &Expr| match x {
          Expr::Integer(n) => Some(BigInt::from(*n)),
          Expr::BigInteger(n) => Some(n.clone()),
          _ => None,
        };
        Some((part(&args[0])?, part(&args[1])?))
      }
      _ => None,
    }
  };
  match cs.len() {
    2 => return Ok(Expr::List(Vec::new().into())),
    3 => {}
    _ => return held(),
  }
  // a is a root of c2 x^2 + c1 x + c0: a = r + s Sqrt[D], D squarefree.
  let (Some(c0), Some(c1), Some(c2)) = (rat(&cs[0]), rat(&cs[1]), rat(&cs[2]))
  else {
    return held();
  };
  // As fractions over a common denominator: the discriminant
  // c1^2 - 4 c2 c0 and r = -c1/(2 c2).
  let to_rational = |n: BigInt, d: BigInt| -> Result<Expr, InterpreterError> {
    ev(&call(
      "Rational",
      vec![
        crate::functions::math_ast::bigint_to_expr(n),
        crate::functions::math_ast::bigint_to_expr(d),
      ],
    ))
  };
  let c1q = to_rational(c1.0.clone(), c1.1.clone())?;
  let c2q = to_rational(c2.0.clone(), c2.1.clone())?;
  let c0q = to_rational(c0.0.clone(), c0.1.clone())?;
  let disc = ev(&call(
    "Plus",
    vec![
      call("Power", vec![c1q.clone(), Expr::Integer(2)]),
      call("Times", vec![Expr::Integer(-4), c2q.clone(), c0q]),
    ],
  ))?;
  let Some((dn, dd)) = rat(&disc) else {
    return held();
  };
  // disc = dn/dd = (dn dd)/dd^2; D is the squarefree part of dn dd.
  let Some(product) = i128::try_from(&dn * &dd).ok() else {
    return held();
  };
  if product < 0 {
    return Ok(Expr::List(Vec::new().into()));
  }
  let squarefree = {
    let mut n = product;
    let mut d: i128 = 1;
    let mut p: i128 = 2;
    while p * p <= n {
      let mut count = 0;
      while n % p == 0 {
        n /= p;
        count += 1;
      }
      if count % 2 == 1 {
        d *= p;
      }
      p += 1;
    }
    d * n
  };
  let Some(unit) = real_quadratic_fundamental_unit(squarefree) else {
    return held();
  };
  // r and |s| from the minimal polynomial; the sign of s from a's value.
  let r = ev(&call(
    "Times",
    vec![
      Expr::Integer(-1),
      c1q,
      call(
        "Power",
        vec![
          call("Times", vec![Expr::Integer(2), c2q.clone()]),
          Expr::Integer(-1),
        ],
      ),
    ],
  ))?;
  let s_abs = ev(&call(
    "Sqrt",
    vec![call(
      "Times",
      vec![
        disc,
        call(
          "Power",
          vec![
            call(
              "Times",
              vec![
                Expr::Integer(4),
                Expr::Integer(squarefree),
                call("Power", vec![c2q, Expr::Integer(2)]),
              ],
            ),
            Expr::Integer(-1),
          ],
        ),
      ],
    )],
  ))?;
  // wolframscript reads the coefficients against the root with +Sqrt[D]
  // whichever root `a` is: the unit of (1 - Sqrt[21])/3 comes out as the
  // conjugate (5 - Sqrt[21])/2.
  let s = s_abs;
  // u = A + B Sqrt[D] = (A - B r/s) + (B/s) a.
  let (ua, ub) = (
    to_rational(unit.0.0, unit.0.1)?,
    to_rational(unit.1.0, unit.1.1)?,
  );
  let c1_out = ev(&call(
    "Times",
    vec![
      ub.clone(),
      call("Power", vec![s.clone(), Expr::Integer(-1)]),
    ],
  ))?;
  let c0_out = ev(&call(
    "Plus",
    vec![
      ua,
      call("Times", vec![Expr::Integer(-1), c1_out.clone(), r.clone()]),
    ],
  ))?;
  // The generator is taken to its smallest integer multiple k a that is an
  // algebraic integer (trace 2 k r and norm k^2 (r^2 - D s^2) integral), as
  // wolframscript writes it: (1 - Sqrt[21])/3 becomes 1 - Sqrt[21].
  let is_integer =
    |e: &Expr| matches!(e, Expr::Integer(_) | Expr::BigInteger(_));
  let mut k: i128 = 1;
  while k < 10_000 {
    let trace = ev(&call("Times", vec![Expr::Integer(2 * k), r.clone()]))?;
    let norm = ev(&call(
      "Times",
      vec![
        Expr::Integer(k * k),
        call(
          "Plus",
          vec![
            call("Power", vec![r.clone(), Expr::Integer(2)]),
            call(
              "Times",
              vec![
                Expr::Integer(-squarefree),
                call("Power", vec![s.clone(), Expr::Integer(2)]),
              ],
            ),
          ],
        ),
      ],
    ))?;
    if is_integer(&trace) && is_integer(&norm) {
      break;
    }
    k += 1;
  }
  let generator = ev(&call("Times", vec![Expr::Integer(k), a.clone()]))?;
  let c1_out = ev(&call(
    "Times",
    vec![
      c1_out,
      call("Rational", vec![Expr::Integer(1), Expr::Integer(k)]),
    ],
  ))?;
  Ok(Expr::List(
    vec![call(
      "AlgebraicNumber",
      vec![generator, Expr::List(vec![c0_out, c1_out].into())],
    )]
    .into(),
  ))
}

/// The fundamental unit `A + B Sqrt[d]` (A, B > 0 rationals, as numerator
/// and denominator) of the real quadratic field Q(Sqrt[d]), d squarefree:
/// the least solution of the Pell equation x^2 - d y^2 = ±1 from the
/// continued fraction of Sqrt[d], or, when d = 1 (mod 4) and that unit is
/// the cube of a half-integral one, its cube root (a + b Sqrt[d])/2.
#[allow(clippy::type_complexity)]
fn real_quadratic_fundamental_unit(
  d: i128,
) -> Option<((BigInt, BigInt), (BigInt, BigInt))> {
  use num_traits::{One, Signed, Zero};
  if d < 2 {
    return None;
  }
  let a0 = {
    let mut r = (d as f64).sqrt() as i128;
    while r * r > d {
      r -= 1;
    }
    while (r + 1) * (r + 1) <= d {
      r += 1;
    }
    r
  };
  let big_d = BigInt::from(d);
  let (mut m, mut den, mut a) = (0i128, 1i128, a0);
  let (mut p_prev, mut p) = (BigInt::one(), BigInt::from(a0));
  let (mut q_prev, mut q) = (BigInt::zero(), BigInt::one());
  let mut steps = 0;
  while (&p * &p - &big_d * &q * &q).abs() != BigInt::one() {
    m = den * a - m;
    den = (d - m * m) / den;
    a = (a0 + m) / den;
    let p_next = BigInt::from(a) * &p + &p_prev;
    let q_next = BigInt::from(a) * &q + &q_prev;
    (p_prev, p, q_prev, q) = (p, p_next, q, q_next);
    steps += 1;
    if steps > 100_000 {
      return None;
    }
  }
  let one = BigInt::one();
  if d % 4 == 1 {
    // A unit (a + b Sqrt[d])/2 whose cube is p + q Sqrt[d] has trace a with
    // a^3 - 3 n a = 2 p, n = p^2 - d q^2 its norm.
    let n = &p * &p - &big_d * &q * &q;
    let trace = BigInt::from(2) * &p;
    let mut root = trace.cbrt();
    for _ in 0..3 {
      let f = &root * &root * &root - BigInt::from(3) * &n * &root - &trace;
      if f.is_zero() {
        break;
      }
      root += if f.is_negative() {
        one.clone()
      } else {
        -one.clone()
      };
    }
    let f = &root * &root * &root - BigInt::from(3) * &n * &root - &trace;
    if f.is_zero() && root.is_positive() {
      let b2 = &root * &root - BigInt::from(4) * &n;
      if (&b2 % &big_d).is_zero() {
        let b2 = b2 / &big_d;
        let b = b2.sqrt();
        if &b * &b == b2 && b.is_positive() && (&root % 2) != BigInt::zero() {
          let two = BigInt::from(2);
          return Some(((root, two.clone()), (b, two)));
        }
      }
    }
  }
  Some(((p, one.clone()), (q, one)))
}

/// `AlgebraicNumber[θ, {c0, c1, …}]` in its normal form: θ is an algebraic
/// integer, as `RootReduce` writes it, with as many coefficients as its
/// degree. A rational number, one with coefficients that are not rational or
/// a θ that is not algebraic is the plain value `c0 + c1 θ + …`.
pub fn algebraic_number_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unchanged = || Ok(unevaluated("AlgebraicNumber", args));
  let (theta, Expr::List(coefficients)) = (&args[0], &args[1]) else {
    return unchanged();
  };
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let value = || {
    Ok(
      algebraic_number_value(&unevaluated("AlgebraicNumber", args))
        .unwrap_or_else(|| unevaluated("AlgebraicNumber", args)),
    )
  };
  let rational = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let golden = matches!(theta, Expr::Identifier(s) | Expr::Constant(s) if s == "GoldenRatio");
  let theta = &if golden {
    crate::functions::polynomial_ast::root_reduce_ast(&[ev(&call1(
      "FunctionExpand",
      theta.clone(),
    ))?])?
  } else {
    theta.clone()
  };
  if !coefficients.iter().all(rational)
    || rational(theta)
    || !is_explicit_algebraic(theta)
    || crate::functions::math_ast::contains_inexact_real(theta)
  {
    return value();
  }
  let x = id_expr("generator$0");
  let minimal =
    crate::quietly(|| minimal_polynomial_core(&[theta.clone(), x.clone()]))?;
  let list = |e: Expr| -> Result<Vec<Expr>, InterpreterError> {
    Ok(match ev(&call("CoefficientList", vec![e, x.clone()]))? {
      Expr::List(ref items) => items.to_vec(),
      _ => Vec::new(),
    })
  };
  let minimal_list = list(minimal.clone())?;
  let degree = minimal_list.len().saturating_sub(1);
  let Some(leading) = minimal_list.last().filter(|c| rational(c)) else {
    return unchanged();
  };
  if degree < 2 {
    return unchanged();
  }
  let powers = coefficients
    .iter()
    .enumerate()
    .map(|(i, c)| times2(c.clone(), pow2(x.clone(), Expr::Integer(i as i128))))
    .collect();
  let mut reduced = list(call(
    "PolynomialRemainder",
    vec![plus(powers), minimal, x.clone()],
  ))?;
  while reduced.len() > 1 && matches!(reduced.last(), Some(Expr::Integer(0))) {
    reduced.pop();
  }
  if reduced.len() <= 1 {
    return Ok(reduced.pop().unwrap_or(Expr::Integer(0)));
  }
  // The least multiple of θ that is an algebraic integer: k θ is a root of
  // the monic polynomial with the coefficients c_i/c_n k^(n - i).
  let leading = {
    let integral = |k: i128| {
      minimal_list.iter().enumerate().all(|(i, c)| {
        ev(&div2(
          times2(
            c.clone(),
            pow2(Expr::Integer(k), Expr::Integer((degree - i) as i128)),
          ),
          leading.clone(),
        ))
        .is_ok_and(|q| matches!(q, Expr::Integer(_) | Expr::BigInteger(_)))
      })
    };
    match leading {
      Expr::Integer(n) => (1..n.abs().min(1000))
        .find(|k| n % k == 0 && integral(*k))
        .map_or_else(|| leading.clone(), Expr::Integer),
      _ => leading.clone(),
    }
  };
  let theta = ev(&call1("RootReduce", times2(leading.clone(), theta.clone())))?;
  let mut scaled = reduced
    .into_iter()
    .enumerate()
    .map(|(i, c)| ev(&div2(c, pow2(leading.clone(), Expr::Integer(i as i128)))))
    .collect::<Result<Vec<_>, _>>()?;
  scaled.resize(degree, Expr::Integer(0));
  Ok(call(
    "AlgebraicNumber",
    vec![theta, Expr::List(scaled.into())],
  ))
}

/// `ToNumberField[a, θ]`: `a` as an element of the field that θ generates.
/// `ToNumberField[a]` and `ToNumberField[a, All]` find a generator, for the
/// numbers of a list one for all.
pub fn to_number_field_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unchanged = || Ok(unevaluated("ToNumberField", args));
  // `ToNumberField[a, f, k]` is in the field of `Root[f, k]`.
  if let [a, function, index] = args {
    let root = crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&call(
        "Root",
        vec![function.clone(), index.clone()],
      ))
    })?;
    let converted = to_number_field_ast(&[a.clone(), root])?;
    return if matches!(&converted, Expr::FunctionCall { name, .. }
      if name == "ToNumberField")
    {
      unchanged()
    } else {
      Ok(converted)
    };
  }
  let mut numbers = Vec::new();
  fn leaves(e: &Expr, out: &mut Vec<Expr>) {
    match e {
      Expr::List(items) => items.iter().for_each(|i| leaves(i, out)),
      other => out.push(other.clone()),
    }
  }
  leaves(&args[0], &mut numbers);
  let given = args
    .get(1)
    .filter(|t| !matches!(t, Expr::Identifier(s) if s == "All"));
  for e in numbers.iter().chain(given) {
    if crate::functions::math_ast::contains_inexact_real(e)
      || matches!(e, Expr::List(_))
      || !is_explicit_algebraic(&radical_form(e))
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ToNumberField::nalg: ",
        e,
        " is not an explicit algebraic number.",
      ));
      return unchanged();
    }
  }
  let theta = match given {
    Some(theta) => radical_form(theta),
    None => match common_generator(&numbers)? {
      Some(theta) => theta,
      None => return unchanged(),
    },
  };
  fn converted(
    e: &Expr,
    theta: &Expr,
  ) -> Result<Option<Expr>, InterpreterError> {
    if let Expr::List(items) = e {
      let items: Option<Vec<Expr>> = items
        .iter()
        .map(|i| converted(i, theta))
        .collect::<Result<_, _>>()?;
      return Ok(items.map(|i| Expr::List(i.into())));
    }
    if crate::functions::math_ast::expr_to_rational(e).is_some() {
      return Ok(Some(e.clone()));
    }
    Ok(match coordinates_in_field(&radical_form(e), theta)? {
      Coordinates::Of(list) => Some(algebraic_number_ast(&[
        theta.clone(),
        Expr::List(list.into()),
      ])?),
      Coordinates::Outside => {
        crate::emit_message(&crate::syntax::format_message_slots(
          "ToNumberField::nnfel: {} does not belong to the algebraic number \
           field generated by {}.",
          &[e, &root_of_unity_as_power(theta)],
        ));
        None
      }
      Coordinates::Unknown => None,
    })
  }
  Ok(
    converted(&args[0], &theta)?
      .unwrap_or_else(|| unevaluated("ToNumberField", args)),
  )
}

/// `e` with the golden ratio and roots of unity as radicals.
fn radical_form(e: &Expr) -> Expr {
  if matches!(e, Expr::Identifier(c) | Expr::Constant(c) if c == "GoldenRatio")
  {
    return times(vec![
      crate::functions::math_ast::make_rational(1, 2),
      plus(vec![Expr::Integer(1), call1("Sqrt", Expr::Integer(5))]),
    ]);
  }
  let power = root_of_unity_as_power(e);
  if !crate::evaluator::expr_equal(&power, e) {
    return power;
  }
  crate::syntax::map_children(e, &radical_form)
}

/// The place of a number in the field of another.
enum Coordinates {
  /// The coefficients of the powers of the generator.
  Of(Vec<Expr>),
  Outside,
  Unknown,
}

/// The rationals `c_i` with `a == Sum[c_i θ^i]`: they solve the linear
/// system `Sum[c_i Tr[θ^(i + j)], i] == Tr[a θ^j]` of traces.
fn coordinates_in_field(
  a: &Expr,
  theta: &Expr,
) -> Result<Coordinates, InterpreterError> {
  const LARGEST_DEGREE: usize = 12;
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let a = algebraic_number_value(a).unwrap_or_else(|| a.clone());
  let theta = algebraic_number_value(theta).unwrap_or_else(|| theta.clone());
  let (Some(ca), Some(ct)) =
    (algebraic_minpoly(&a)?, algebraic_minpoly(&theta)?)
  else {
    return Ok(Coordinates::Unknown);
  };
  let n = ct.len() - 1;
  if n % (ca.len() - 1) != 0 {
    return Ok(Coordinates::Outside);
  }
  if n > LARGEST_DEGREE {
    return Ok(Coordinates::Unknown);
  }
  // The trace of `e` over the field, whose degree is a multiple of that of
  // `e`.
  let trace = |e: &Expr| -> Result<Option<Expr>, InterpreterError> {
    let e = ev(&call1("Expand", e.clone()))?;
    let Some(c) = algebraic_minpoly(&e)? else {
      return Ok(None);
    };
    let degree = c.len() - 1;
    if n % degree != 0 {
      return Ok(None);
    }
    Ok(Some(crate::functions::math_ast::make_rational(
      -c[degree - 1] * (n / degree) as i128,
      c[degree],
    )))
  };
  let power = |i: usize| pow2(theta.clone(), Expr::Integer(i as i128));
  let mut of_powers = vec![Expr::Integer(n as i128)];
  for i in 1..2 * n - 1 {
    match trace(&power(i))? {
      Some(t) => of_powers.push(t),
      None => return Ok(Coordinates::Unknown),
    }
  }
  let mut right = Vec::new();
  for j in 0..n {
    match trace(&times(vec![a.clone(), power(j)]))? {
      Some(t) => right.push(t),
      None => return Ok(Coordinates::Outside),
    }
  }
  let rows = (0..n)
    .map(|j| Expr::List(of_powers[j..j + n].to_vec().into()))
    .collect::<Vec<_>>();
  let solved = ev(&call(
    "LinearSolve",
    vec![Expr::List(rows.into()), Expr::List(right.into())],
  ))?;
  let Expr::List(ref coefficients) = solved else {
    return Ok(Coordinates::Unknown);
  };
  // What the traces give is the projection of `a` into the field.
  let projection = plus(
    coefficients
      .iter()
      .enumerate()
      .map(|(i, c)| times(vec![c.clone(), power(i)]))
      .collect(),
  );
  let zero = |e: Expr| -> Result<bool, InterpreterError> {
    let Ok(value) = crate::functions::math_ast::n_eval_arbitrary(&e, 40.0)
    else {
      return Ok(false);
    };
    let size = crate::evaluator::evaluate_expr_to_expr(&call1("Abs", value))?;
    Ok(
      crate::functions::math_ast::try_eval_to_f64(&size)
        .is_some_and(|v| v < 1e-20),
    )
  };
  Ok(if zero(plus(vec![a.clone(), neg(projection)]))? {
    Coordinates::Of(coefficients.to_vec())
  } else {
    Coordinates::Outside
  })
}

/// A generator of the field of all `numbers`: from the roots that they are
/// written with, `Sqrt[2] + Sqrt[3]` for `{Sqrt[2], 1 + Sqrt[3]}`.
fn common_generator(
  numbers: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  // The degree of the root of each integer, and the other roots.
  fn roots(
    e: &Expr,
    integers: &mut Vec<(Expr, i128)>,
    others: &mut Vec<Expr>,
  ) -> Option<()> {
    if crate::functions::math_ast::expr_to_rational(e).is_some() {
      return Some(());
    }
    // `p + q Sqrt[d]` for a squarefree d, whatever way it is written.
    if let Ok(Some(c)) = algebraic_minpoly(e)
      && let [c0, c1, c2] = c[..]
    {
      let discriminant = c1 * c1 - 4 * c0 * c2;
      let (_, d) = crate::functions::math_ast::extract_square_factor_i128(
        discriminant.abs(),
      );
      let d = Expr::Integer(d * discriminant.signum());
      if !integers
        .iter()
        .any(|(b, k)| k % 2 == 0 && crate::evaluator::expr_equal(b, &d))
      {
        integers.retain(|(b, _)| !crate::evaluator::expr_equal(b, &d));
        integers.push((d, 2));
      }
      return Some(());
    }
    let mut root = |base: Expr, degree: i128| match integers
      .iter_mut()
      .find(|(b, _)| crate::evaluator::expr_equal(b, &base))
    {
      Some((_, d)) => {
        *d = *d / crate::functions::math_ast::gcd_i128(*d, degree) * degree;
      }
      None => integers.push((base, degree)),
    };
    match e {
      Expr::Identifier(c) | Expr::Constant(c) if c == "I" => {
        root(Expr::Integer(-1), 2);
        return Some(());
      }
      Expr::Identifier(c) | Expr::Constant(c) if c == "GoldenRatio" => {
        root(Expr::Integer(5), 2);
        return Some(());
      }
      Expr::FunctionCall { name, args } if name == "Complex" => {
        root(Expr::Integer(-1), 2);
        return args
          .iter()
          .all(|a| crate::functions::math_ast::expr_to_rational(a).is_some())
          .then_some(());
      }
      Expr::FunctionCall { name, .. } if name == "Root" => {
        others.push(e.clone());
        return Some(());
      }
      Expr::FunctionCall { name, args } if name == "AlgebraicNumber" => {
        return roots(args.first()?, integers, others);
      }
      _ => {}
    }
    let written = radical_form(e);
    let (base, exponent) = extract_base_and_exp(&written);
    if !matches!(exponent, Expr::Integer(1)) {
      let (_, degree) =
        crate::functions::math_ast::expr_to_rational(&exponent)?;
      if degree == 1 {
        return roots(&base, integers, others);
      }
      match crate::functions::math_ast::expr_to_rational(&base) {
        Some((n, 1)) => root(Expr::Integer(n), degree),
        Some(_) => return None,
        None => others.push(
          crate::evaluator::evaluate_expr_to_expr(&pow2(
            base,
            crate::functions::math_ast::make_rational(1, degree),
          ))
          .ok()?,
        ),
      }
      return Some(());
    }
    let mut parts = collect_additive_terms(&written);
    if parts.len() < 2 {
      parts = collect_multiplicative_factors(&written);
    }
    if parts.len() < 2 {
      return None;
    }
    parts.iter().try_for_each(|p| roots(p, integers, others))
  }
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let (mut integers, mut others) = (Vec::new(), Vec::new());
  if numbers
    .iter()
    .try_for_each(|n| roots(n, &mut integers, &mut others))
    .is_none()
  {
    return Ok(None);
  }
  let mut generator: Option<Expr> = None;
  let integers = integers.into_iter().map(|(base, degree)| {
    pow2(base, crate::functions::math_ast::make_rational(1, degree))
  });
  for next in integers.chain(others) {
    let next = ev(&next)?;
    let Some(known) = &generator else {
      generator = Some(next);
      continue;
    };
    if matches!(coordinates_in_field(&next, known)?, Coordinates::Of(_)) {
      continue;
    }
    if matches!(coordinates_in_field(known, &next)?, Coordinates::Of(_)) {
      generator = Some(next);
      continue;
    }
    let sum = ev(&plus(vec![known.clone(), next.clone()]))?;
    if !matches!(coordinates_in_field(&next, &sum)?, Coordinates::Of(_)) {
      return Ok(None);
    }
    generator = Some(sum);
  }
  Ok(Some(generator.unwrap_or(Expr::Integer(1))))
}

/// The number `AlgebraicNumber[θ, {c0, c1, …}]` stands for, `c0 + c1 θ +
/// …`, or None for anything else.
pub fn algebraic_number_value(e: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "AlgebraicNumber" || args.len() != 2 {
    return None;
  }
  let Expr::List(cs) = &args[1] else {
    return None;
  };
  let terms: Vec<Expr> = cs
    .iter()
    .enumerate()
    .map(|(i, c)| {
      call(
        "Times",
        vec![
          c.clone(),
          call("Power", vec![args[0].clone(), Expr::Integer(i as i128)]),
        ],
      )
    })
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&call("Plus", terms)).ok()
}

/// `e` with every `AlgebraicNumber` inside it replaced by the number it
/// stands for, or None when it holds none.
pub fn expand_algebraic_numbers(e: &Expr) -> Option<Expr> {
  if let Some(v) = algebraic_number_value(e) {
    return Some(v);
  }
  match e {
    Expr::List(items) => {
      let mapped: Vec<Option<Expr>> =
        items.iter().map(expand_algebraic_numbers).collect();
      mapped.iter().any(Option::is_some).then(|| {
        Expr::List(
          mapped
            .into_iter()
            .zip(items.iter())
            .map(|(m, orig)| m.unwrap_or_else(|| orig.clone()))
            .collect(),
        )
      })
    }
    Expr::FunctionCall { name, args } => {
      let mapped: Vec<Option<Expr>> =
        args.iter().map(expand_algebraic_numbers).collect();
      mapped
        .iter()
        .any(Option::is_some)
        .then(|| Expr::FunctionCall {
          name: name.clone(),
          args: mapped
            .into_iter()
            .zip(args.iter())
            .map(|(m, orig)| m.unwrap_or_else(|| orig.clone()))
            .collect(),
        })
    }
    _ => None,
  }
}

/// `n` as `k^2 d` with `d` square-free, by trial division (`None` past
/// 10^14, where that is too slow).
fn square_part(n: u128) -> Option<(u128, u128)> {
  if n == 0 || n > 100_000_000_000_000 {
    return None;
  }
  let (mut k, mut d, mut rest, mut f) = (1u128, 1u128, n, 2u128);
  while f * f <= rest {
    let mut e = 0;
    while rest % f == 0 {
      rest /= f;
      e += 1;
    }
    k *= f.pow(e / 2);
    if e % 2 == 1 {
      d *= f;
    }
    f += 1;
  }
  Some((k, d * rest))
}

#[cfg(test)]
mod eval_poly_rational_tests {
  use super::*;

  #[test]
  fn polynomial_determinant_handles_empty_scalar_and_singular_matrices() {
    assert_eq!(poly_matrix_determinant_big(&[]), vec![BigInt::from(1)]);
    for constant in -3..=3 {
      let p = vec![BigInt::from(constant), BigInt::from(1)];
      assert_eq!(poly_matrix_determinant_big(&[vec![p.clone()]]), p);
      let row = vec![p.clone(), p];
      let det = poly_matrix_determinant_big(&[row.clone(), row]);
      assert!(det.iter().all(|c| *c == BigInt::from(0)));
    }
  }

  // A high-degree candidate root no longer overflows i128.
  #[test]
  fn high_degree_does_not_overflow() {
    let coeffs = vec![1i128; 61];
    assert_ne!(
      eval_poly_rational(&coeffs, 7, 3),
      num_bigint::BigInt::from(0)
    );
    // x - 1/2 at 1/2 is a root.
    assert_eq!(
      eval_poly_rational(&[-1, 2], 1, 2),
      num_bigint::BigInt::from(0)
    );
  }
}
