use super::*;

/// FunctionExpand[expr] — expand special mathematical functions into simpler forms.
/// `PolyGamma[m, r]` at a rational place where it is elementary or a zeta
/// value.
fn polygamma_at_rational(args: &[Expr]) -> Option<Expr> {
  let [Expr::Integer(order), at] = args else {
    return None;
  };
  let order = *order;
  let (p, q) = crate::functions::math_ast::expr_to_rational(at)?;
  let factorial = || call1("Factorial", Expr::Integer(order));
  let value = match (order, p, q) {
    (0, _, 2..) => {
      let (whole, r) = (p.div_euclid(q), p.rem_euclid(q));
      if whole.abs() > 100 {
        return None;
      }
      // `PolyGamma[0, x + 1]` is `PolyGamma[0, x] + 1/x`.
      let steps = if whole >= 0 {
        (0..whole).map(|j| (q, r + j * q)).collect::<Vec<_>>()
      } else {
        (whole..0).map(|j| (-q, r + j * q)).collect()
      };
      let shift = plus(
        steps
          .into_iter()
          .map(|(n, d)| crate::functions::math_ast::make_rational(n, d))
          .collect(),
      );
      plus2(shift, crate::functions::symbolic_sums::digamma_at(r, q)?)
    }
    (2.., 1..=100, 1) if order % 2 == 0 => {
      let zeta = call1("Zeta", Expr::Integer(order + 1));
      if p == 1 {
        neg1(times2(factorial(), zeta))
      } else {
        let head = call(
          "HarmonicNumber",
          vec![Expr::Integer(p - 1), Expr::Integer(order + 1)],
        );
        times2(factorial(), plus2(head, neg1(zeta)))
      }
    }
    (2.., 1, 2) if order % 2 == 0 => neg1(times(vec![
      factorial(),
      plus2(
        pow2(Expr::Integer(2), Expr::Integer(order + 1)),
        Expr::Integer(-1),
      ),
      call1("Zeta", Expr::Integer(order + 1)),
    ])),
    (1, 1 | 3, 4) => plus2(
      pow2(const_expr("Pi"), Expr::Integer(2)),
      times2(
        Expr::Integer(if p == 1 { 8 } else { -8 }),
        id_expr("Catalan"),
      ),
    ),
    _ => return None,
  };
  let value = crate::evaluator::evaluate_expr_to_expr(&value).ok()?;
  Some(super::simplify::merge_integer_logarithms(&value))
}

pub fn function_expand_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "FunctionExpand expects 1 argument".into(),
    ));
  }
  let expr = &args[0];
  let result = function_expand_inner(expr)?;
  // Evaluate the result to simplify
  let expanded = crate::evaluator::evaluate_expr_to_expr(&result)?;
  // FunctionExpand[expr, assum]: refine the expansion under the assumptions.
  match args.get(1) {
    // (An expression that says nothing assumes nothing.)
    Some(assum) if !is_statement(assum) => Ok(expanded),
    Some(assum) => crate::evaluator::evaluate_expr_to_expr(&call(
      "Refine",
      vec![expanded, assum.clone()],
    )),
    None => Ok(expanded),
  }
}

/// Whether `e` can be an assumption: a relation, a truth value, a membership
/// or a combination of those.
fn is_statement(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().any(is_statement),
    Expr::Comparison { .. } => true,
    Expr::Identifier(t) => t == "True" || t == "False",
    Expr::BinaryOp { left, right, .. } => {
      is_statement(left) || is_statement(right)
    }
    Expr::UnaryOp { operand, .. } => is_statement(operand),
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Element"
          | "NotElement"
          | "Equal"
          | "Unequal"
          | "Less"
          | "LessEqual"
          | "Greater"
          | "GreaterEqual"
          | "Inequality"
          | "Alternatives"
          | "Divisible"
          | "PrimeQ"
      ) || args.iter().any(is_statement)
    }
    _ => false,
  }
}

/// A q-factorial or q-binomial of whole numbers as a product of cyclotomic
/// polynomials, or a finite q-Pochhammer symbol as the product it stands for.
fn q_product(name: &str, args: &[Expr]) -> Option<Expr> {
  const LONGEST: i128 = 200;
  let (count, q): (Box<dyn Fn(i128) -> i128>, &Expr) = match (name, args) {
    ("QFactorial", [Expr::Integer(n @ 2..=LONGEST), q]) => {
      let n = *n;
      (Box::new(move |d| n / d), q)
    }
    ("QBinomial", [Expr::Integer(n @ 2..=LONGEST), Expr::Integer(k), q])
      if (1..*n).contains(k) =>
    {
      let (n, k) = (*n, *k);
      (Box::new(move |d| n / d - k / d - (n - k) / d), q)
    }
    ("QPochhammer", [a, q, Expr::Integer(n @ 1..=LONGEST)]) => {
      let factors = (0..*n)
        .map(|k| {
          minus2(
            Expr::Integer(1),
            times2(a.clone(), pow2(q.clone(), Expr::Integer(k))),
          )
        })
        .collect();
      return crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok();
    }
    _ => return None,
  };
  let Expr::Integer(n) = &args[0] else {
    return None;
  };
  let factors = (2..=*n)
    .filter(|d| count(*d) > 0)
    .map(|d| {
      let cyclotomic = call("Cyclotomic", vec![Expr::Integer(d), q.clone()]);
      pow2(cyclotomic, Expr::Integer(count(d)))
    })
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()
}

/// The finite q-products in `expr` multiplied out, or `None` without any.
pub(crate) fn expand_q_products(expr: &Expr) -> Option<Expr> {
  if !["QFactorial", "QBinomial", "QPochhammer"]
    .iter()
    .any(|h| crate::functions::dsolve_tools::mentions_head(expr, h))
  {
    return None;
  }
  let found = std::cell::Cell::new(false);
  fn visit(e: &Expr, found: &std::cell::Cell<bool>) -> Expr {
    if let Expr::FunctionCall { name, args } = e
      && let Some(product) = q_product(name, args)
    {
      found.set(true);
      return call1("Expand", product);
    }
    crate::syntax::map_children(e, &|c| visit(c, found))
  }
  let written = visit(expr, &found);
  found
    .get()
    .then(|| crate::evaluator::evaluate_expr_to_expr(&written).ok())
    .flatten()
}

fn function_expand_inner(expr: &Expr) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::FunctionCall { name, args } => {
      // First recursively expand arguments
      let expanded_args: Vec<Expr> = args
        .iter()
        .map(function_expand_inner)
        .collect::<Result<Vec<_>, _>>()?;

      // Then try to expand this function call
      if let Some(expanded) = try_expand_function(name, &expanded_args) {
        return Ok(expanded);
      }

      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: expanded_args.into(),
      })
    }
    Expr::List(items) => {
      let expanded: Vec<Expr> = items
        .iter()
        .map(function_expand_inner)
        .collect::<Result<Vec<_>, _>>()?;
      Ok(Expr::List(expanded.into()))
    }
    Expr::BinaryOp { op, left, right } => {
      let l = function_expand_inner(left)?;
      let r = function_expand_inner(right)?;
      // A `base^exp` written with the Power operator is routed through the
      // same expansion rules as the Power[...] head (e.g. Abs[z]^2).
      if matches!(op, BinaryOperator::Power)
        && let Some(expanded) =
          try_expand_function("Power", &[l.clone(), r.clone()])
      {
        return Ok(expanded);
      }
      Ok(binop(*op, l, r))
    }
    Expr::UnaryOp { op, operand } => {
      let o = function_expand_inner(operand)?;
      Ok(Expr::UnaryOp {
        op: *op,
        operand: Box::new(o),
      })
    }
    _ => Ok(expr.clone()),
  }
}

/// The numerator of `e` when it is a half-integer — `Rational[p, 2]` with an
/// odd `p` — and None otherwise.
fn half_integer_numerator(e: &Expr) -> Option<i128> {
  match e {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(2)) => Some(*p),
        _ => None,
      }
    }
    _ => None,
  }
}

/// `Gamma[0, z]` written out: the exponential integral `E1[z]`, as
/// `-Ei[-z] - Log[z] + (Log[-z] - Log[-1/z])/2`. The halved logarithm
/// difference is the branch-cut correction that makes the identity hold off
/// the positive real axis; on it the logarithms cancel, leaving
/// `FunctionExpand[Gamma[0, 2]]` as the bare `-ExpIntegralEi[-2]`.
fn incomplete_gamma_zero(z: &Expr) -> Expr {
  let minus_z = mk_times(mk_int(-1), z.clone());
  plus(vec![
    mk_times(mk_int(-1), call1("ExpIntegralEi", minus_z.clone())),
    mk_div(
      plus(vec![
        mk_times(
          mk_int(-1),
          call1("Log", mk_times(mk_int(-1), pow(z.clone(), mk_int(-1)))),
        ),
        call1("Log", minus_z),
      ]),
      mk_int(2),
    ),
    mk_times(mk_int(-1), call1("Log", z.clone())),
  ])
}

fn mk_plus(a: Expr, b: Expr) -> Expr {
  plus(vec![a, b])
}

/// The additive terms of `e` if its head is `Plus` (either the `Plus[…]` call
/// form or the `+` binary-operator form); otherwise None.
fn as_plus_terms(e: &Expr) -> Option<Vec<Expr>> {
  match e {
    Expr::FunctionCall { name, args } if name == "Plus" => Some(args.to_vec()),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => Some(vec![(**left).clone(), (**right).clone()]),
    // `a - b` is the same sum with the second term negated.
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => Some(vec![
      (**left).clone(),
      mk_times(mk_int(-1), (**right).clone()),
    ]),
    _ => None,
  }
}

fn mk_div(a: Expr, b: Expr) -> Expr {
  mk_times(a, pow(b, mk_int(-1)))
}

/// Whether `e` is `ArcSin[x]` / `ArcCos[x]` / … applied to a single argument.
fn is_inverse_trig_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
  if args.len() == 1
    && matches!(
      name.as_str(),
      "ArcSin" | "ArcCos" | "ArcTan" | "ArcCot" | "ArcSec" | "ArcCsc"
    ))
}

/// Whether `arg` is an inverse-trig call, optionally with an integer multiplier
/// (`ArcSin[x]`, `2 ArcSin[x]`, `3 ArcCos[x]`, …).
fn is_multiple_of_inverse_trig(arg: &Expr) -> bool {
  if is_inverse_trig_call(arg) {
    return true;
  }
  let is_int_times = |a: &Expr, b: &Expr| {
    (matches!(a, Expr::Integer(_)) && is_inverse_trig_call(b))
      || (matches!(b, Expr::Integer(_)) && is_inverse_trig_call(a))
  };
  match arg {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => is_int_times(left, right),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      is_int_times(&args[0], &args[1])
    }
    _ => false,
  }
}

/// `Sin`, `Cos` and so on of `n ArcTan[z]` or `n ArcCot[z]`, from the real
/// and the imaginary part of `(1 + I z)^n/(1 + z^2)^(n/2)`. An odd multiple
/// of `ArcCot[z]` would need the sign of `z`.
fn trig_of_multiple_arctan(name: &str, arg: &Expr) -> Option<Expr> {
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(arg);
  let (n, inverse) = match factors.as_slice() {
    [Expr::Integer(n), inverse] if (2..=64).contains(n) => (*n, inverse),
    _ => return None,
  };
  let Expr::FunctionCall {
    name: head,
    args: point,
  } = inverse
  else {
    return None;
  };
  let run = |head: &str, e: Expr| {
    crate::evaluator::evaluate_function_call_ast(head, &[e]).ok()
  };
  let z = match (head.as_str(), point.as_slice()) {
    ("ArcTan", [z]) => z.clone(),
    ("ArcCot", [z]) if n % 2 == 0 => mk_div(mk_int(1), z.clone()),
    ("ArcSec", [z]) if n % 2 == 0 && name == "Cos" => {
      let polynomial = crate::evaluator::evaluate_function_call_ast(
        "ChebyshevT",
        &[mk_int(n), mk_div(mk_int(1), z.clone())],
      )
      .ok()?;
      return run("Together", polynomial);
    }
    _ => return None,
  };
  // The binomial terms of even and odd powers of `I z`.
  let part = |odd: i128| {
    let mut terms = Vec::new();
    let mut binomial: i128 = 1;
    for k in 0..=n {
      if k % 2 == odd {
        let sign = if (k / 2) % 2 == 0 { 1 } else { -1 };
        terms
          .push(mk_times(mk_int(sign * binomial), pow(z.clone(), mk_int(k))));
      }
      binomial = binomial.checked_mul(n - k)? / (k + 1);
    }
    Some(plus(terms))
  };
  let (re, im) = (part(0)?, part(1)?);
  let square = plus(vec![mk_int(1), pow(z.clone(), mk_int(2))]);
  let norm = pow(square.clone(), mk_ratio(n, 2));
  let quotient = match name {
    "Sin" => (im, norm),
    "Cos" => (re, norm),
    "Tan" => (im, re),
    "Cot" => (re, im),
    "Sec" => (norm, re),
    _ => (norm, im),
  };
  if n % 2 == 0 || matches!(name, "Tan" | "Cot") {
    return run("Together", mk_div(quotient.0, quotient.1));
  }
  if !matches!(name, "Sin" | "Cos") || !is_clean_polynomial(&z) {
    return None;
  }
  crate::evaluator::evaluate_expr_to_expr(&mk_div(quotient.0, quotient.1)).ok()
}

/// `Sin`, `Cos` and so on of `n ArcSec[x]` or `n ArcCsc[x]` for a symbol
/// `x`. One of the sine and the cosine of the angle is `1/x`, the other one
/// `Sqrt[(-1 + x) (1 + x)]/Sqrt[x^2]`.
fn trig_of_multiple_arcsec(name: &str, arg: &Expr) -> Option<Expr> {
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(arg);
  let (n, inverse) = match factors.as_slice() {
    [inverse] => (1, inverse),
    [Expr::Integer(n), inverse] if (2..=64).contains(n) => (*n, inverse),
    _ => return None,
  };
  let Expr::FunctionCall { name: head, args } = inverse else {
    return None;
  };
  let secant = head == "ArcSec";
  let [x @ Expr::Identifier(_)] = &args[..] else {
    return None;
  };
  if !secant && head != "ArcCsc" {
    return None;
  }
  let run = |head: &str, args: Vec<Expr>| {
    crate::evaluator::evaluate_function_call_ast(head, &args).ok()
  };
  let reciprocal = mk_div(mk_int(1), x.clone());
  let chebyshev =
    |kind: &str, n: i128| run(kind, vec![mk_int(n), reciprocal.clone()]);
  // Each of sine and cosine as a rational function of `x`, times the root
  // when the flag is set. (`ArcCsc[x]` is a quarter turn less `ArcSec[x]`.)
  let sign = |k: i128| mk_int(if k % 2 == 0 { 1 } else { -1 });
  let sine = (chebyshev("ChebyshevU", n - 1)?, true);
  let cosine = (chebyshev("ChebyshevT", n)?, false);
  let (sine, cosine) = match (secant, n % 2 == 0) {
    (true, _) => (sine, cosine),
    (false, true) => (
      (mk_times(sign(n / 2 + 1), sine.0), true),
      (mk_times(sign(n / 2), cosine.0), false),
    ),
    (false, false) => (
      (mk_times(sign(n / 2), cosine.0), false),
      (mk_times(sign(n / 2), sine.0), true),
    ),
  };
  let one = (mk_int(1), false);
  let (above, below) = match name {
    "Sin" => (sine, one),
    "Cos" => (cosine, one),
    "Tan" => (sine, cosine),
    "Cot" => (cosine, sine),
    "Sec" => (one, cosine),
    _ => (one, sine),
  };
  let rational = run("Together", vec![mk_div(above.0, below.0)])?;
  let root = mk_div(
    pow(
      mk_times(
        plus(vec![mk_int(-1), x.clone()]),
        plus(vec![mk_int(1), x.clone()]),
      ),
      mk_ratio(1, 2),
    ),
    pow(pow(x.clone(), mk_int(2)), mk_ratio(1, 2)),
  );
  if above.1 != below.1 {
    // Beside the root the powers of `x` and a negative sign stand apart.
    let (num, den) =
      crate::functions::polynomial_ast::together::extract_num_den(&rational);
    let apart = |e: Expr| -> Option<Vec<Expr>> {
      let Expr::List(ref coefficients) =
        run("CoefficientList", vec![e.clone(), x.clone()])?
      else {
        return None;
      };
      let low = coefficients
        .iter()
        .position(|c| !matches!(c, Expr::Integer(0)))?;
      let negative =
        matches!(coefficients.last(), Some(Expr::Integer(c)) if *c < 0);
      let outside = pow(x.clone(), mk_int(low as i128));
      let sign = mk_int(if negative { -1 } else { 1 });
      let inside = run(
        "Expand",
        vec![mk_times(sign.clone(), mk_div(e, outside.clone()))],
      )?;
      let mut factors = vec![sign, outside];
      factors.extend(crate::functions::collect_multiplicative_factors(&run(
        "FactorTerms",
        vec![inside],
      )?));
      Some(factors)
    };
    let mut factors = apart(num)?;
    factors.extend(apart(den)?.into_iter().map(|f| pow(f, mk_int(-1))));
    factors.push(pow(root, mk_int(if above.1 { 1 } else { -1 })));
    return crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok();
  }
  crate::evaluator::evaluate_expr_to_expr(&rational).ok()
}

/// Whether `e` is a polynomial with non-negative integer powers and numeric
/// coefficients — i.e. free of Sqrt, negative/fractional powers, division, and
/// any residual (inverse-)trig heads.
fn is_clean_polynomial(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::Identifier(_) => true,
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times => {
        is_clean_polynomial(left) && is_clean_polynomial(right)
      }
      BinaryOperator::Power => {
        is_clean_polynomial(left)
          && matches!(right.as_ref(), Expr::Integer(n) if *n >= 0)
      }
      _ => false,
    },
    Expr::UnaryOp { operand, .. } => is_clean_polynomial(operand),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" | "Times" => args.iter().all(is_clean_polynomial),
      "Rational" => true,
      "Power" if args.len() == 2 => {
        is_clean_polynomial(&args[0])
          && matches!(&args[1], Expr::Integer(n) if *n >= 0)
      }
      _ => false,
    },
    _ => false,
  }
}

/// The negation of `t` when `t` is a negative term — a unary minus, or a
/// product with a negative numeric leading (or trailing) coefficient. Returns
/// None for a term that is not negative. Both the `Times[…]` call form and the
/// `*` binary-operator form are recognized, since `Expand` produces either.
fn negate_if_negative(t: &Expr) -> Option<Expr> {
  // `Rational[-p, q]` → `Rational[p, q]`, the coefficient form `-x^2/2` takes.
  let negate_ratio = |e: &Expr| -> Option<Expr> {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(p), Expr::Integer(q)) if *p < 0 => {
            Some(mk_ratio(-p, *q))
          }
          _ => None,
        }
      }
      _ => None,
    }
  };
  let strip_neg_coeff = |coeff: &Expr, rest: Vec<Expr>| -> Option<Expr> {
    let positive = match coeff {
      Expr::Integer(-1) => None,
      Expr::Integer(n) if *n < 0 => Some(mk_int(-n)),
      Expr::Real(r) if *r < 0.0 => Some(Expr::Real(-r)),
      _ => Some(negate_ratio(coeff)?),
    };
    let mut factors: Vec<Expr> = positive.into_iter().collect();
    factors.extend(rest);
    Some(match factors.len() {
      0 => mk_int(1),
      1 => factors.into_iter().next().unwrap(),
      _ => times(factors),
    })
  };
  match t {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some((**operand).clone()),
    Expr::Integer(n) if *n < 0 => Some(mk_int(-n)),
    Expr::Real(r) if *r < 0.0 => Some(Expr::Real(-r)),
    Expr::FunctionCall { name, .. } if name == "Rational" => negate_ratio(t),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      strip_neg_coeff(&args[0], args[1..].to_vec()).or_else(|| {
        strip_neg_coeff(&args[args.len() - 1], args[..args.len() - 1].to_vec())
      })
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => strip_neg_coeff(left, vec![(**right).clone()])
      .or_else(|| strip_neg_coeff(right, vec![(**left).clone()])),
    _ => None,
  }
}

/// A positive rational as a normalized `(numerator, denominator)` pair.
type Rat = (i128, i128);

fn rat_mul(a: Rat, b: Rat) -> Rat {
  rat_reduce(a.0 * b.0, a.1 * b.1)
}

fn rat_div(a: Rat, b: Rat) -> Rat {
  rat_reduce(a.0 * b.1, a.1 * b.0)
}

/// The exact square root of a non-negative integer, if it has one.
fn integer_sqrt(n: i128) -> Option<i128> {
  if n < 0 {
    return None;
  }
  let mut r = (n as f64).sqrt().round() as i128;
  // The float round-trip can be off by one for large inputs.
  while r > 0 && r * r > n {
    r -= 1;
  }
  while (r + 1) * (r + 1) <= n {
    r += 1;
  }
  (r * r == n).then_some(r)
}

/// The exact square root of a positive rational, if it has one.
fn rat_sqrt(r: Rat) -> Option<Rat> {
  Some((integer_sqrt(r.0)?, integer_sqrt(r.1)?))
}

/// The squarefree kernel of a positive integer: the smallest `k` with `n * k`
/// a perfect square.
fn squarefree_kernel(mut n: i128) -> i128 {
  let mut kernel = 1;
  let mut factor = 2;
  while factor * factor <= n {
    let mut multiplicity = 0;
    while n % factor == 0 {
      n /= factor;
      multiplicity += 1;
    }
    if multiplicity % 2 == 1 {
      kernel *= factor;
    }
    factor += 1;
  }
  kernel * n
}

/// The positive rational value of `e`, when it is one written exactly.
fn as_positive_ratio(e: &Expr) -> Option<Rat> {
  match e {
    Expr::Integer(n) if *n > 0 => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) if *p > 0 && *q > 0 => {
          Some(rat_reduce(*p, *q))
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// The multiplicative factors of `e`, flattening `Times[…]` and `a * b`.
fn as_times_factors(e: &Expr) -> Vec<Expr> {
  match e {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![(**left).clone(), (**right).clone()],
    _ => vec![e.clone()],
  }
}

/// `u^2` or `u^4` (whichever it is), as `(exponent, u)`.
fn as_even_power(e: &Expr) -> Option<(i128, Expr)> {
  let (base, exponent) = match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => ((**left).clone(), (**right).clone()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (args[0].clone(), args[1].clone())
    }
    _ => return None,
  };
  match exponent {
    // wolframscript only splits the radicand of a quadratic or a quartic;
    // `Sqrt[1 - x^6]` and higher stay as written.
    Expr::Integer(n @ (2 | 4)) => Some((n, base)),
    _ => None,
  }
}

/// A negated term of the form `c u^2` or `c u^4`, split into the positive
/// rational `c` and the square root `u` (or `u^2`) of the power.
fn as_scaled_square(e: &Expr) -> Option<(Rat, Expr)> {
  let mut coefficient: Rat = (1, 1);
  let mut power: Option<(i128, Expr)> = None;
  for factor in as_times_factors(e) {
    if let Some(r) = as_positive_ratio(&factor) {
      coefficient = rat_mul(coefficient, r);
    } else if power.is_none() {
      power = Some(as_even_power(&factor)?);
    } else {
      // More than one symbolic factor (`x^2 y^2`): not a form wolframscript
      // splits.
      return None;
    }
  }
  let (exponent, base) = power?;
  let root = if exponent == 2 {
    base
  } else {
    pow(base, mk_int(exponent / 2))
  };
  Some((coefficient, root))
}

/// Whether `e` is an exact positive constant — a rational, `Pi`, `Sqrt[2]`, …
/// The `a^2` side of the split has to be one: wolframscript leaves
/// `Sqrt[x^2 - 1]` and `Sqrt[x^2 - y^2]` alone, where the sign of the leading
/// term is unknown.
fn is_exact_positive_constant(e: &Expr) -> bool {
  if !crate::functions::predicate_ast::is_numeric_q(e) || contains_real(e) {
    return false;
  }
  let value = call1("N", e.clone());
  matches!(
    crate::evaluator::evaluate_expr_to_expr(&value),
    Ok(Expr::Real(r)) if r > 0.0
  )
}

/// Whether `e` contains a machine or arbitrary-precision real anywhere.
fn contains_real(e: &Expr) -> bool {
  match e {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::FunctionCall { args, .. } => args.iter().any(contains_real),
    Expr::BinaryOp { left, right, .. } => {
      contains_real(left) || contains_real(right)
    }
    Expr::UnaryOp { operand, .. } => contains_real(operand),
    _ => false,
  }
}

/// `Sqrt[a - c u^2]` → `Sqrt[a'] (Sqrt[a'' - b] Sqrt[a'' + b])`, applied
/// recursively to the first factor so `Sqrt[1 - x^4]` becomes
/// `Sqrt[1-x] Sqrt[1+x] Sqrt[1+x^2]`. This is the form `FunctionExpand`
/// produces, since it assumes nothing about the sign of the parts.
///
/// The positive term must be an exact positive constant and the negated one a
/// rational multiple of a square or fourth power. When neither coefficient is
/// a perfect square the radicand is scaled by the squarefree kernel of the
/// negated coefficient so that one becomes a square, and the compensating
/// factor stays outside — `Sqrt[1 - 2 x^2]` gives
/// `Sqrt[Sqrt[2] - 2 x] Sqrt[Sqrt[2] + 2 x] / Sqrt[2]`, as wolframscript
/// prints it. Returns None for a radicand of any other shape.
fn split_sqrt_of_square_difference(radicand: &Expr) -> Option<Expr> {
  let terms = as_plus_terms(radicand)?;
  if terms.len() != 2 {
    return None;
  }
  // Exactly one term must be negated; it supplies b^2, the other a^2.
  let negated = |t: &Expr| -> Option<Expr> { negate_if_negative(t) };
  let (a_sq, b_sq) = match (negated(&terms[0]), negated(&terms[1])) {
    (None, Some(b)) => (terms[0].clone(), b),
    (Some(b), None) => (terms[1].clone(), b),
    _ => return None,
  };
  if !is_exact_positive_constant(&a_sq) {
    return None;
  }
  let (cb, base) = as_scaled_square(&b_sq)?;
  let ca = as_positive_ratio(&a_sq);

  // `prefactor` is pulled out of the radical as `Sqrt[prefactor]`; `a` and
  // `b` are the two sides of the rescaled difference of squares.
  let (prefactor, a, b): (Rat, Expr, Expr) = if let Some(ca) = ca
    && ca != (1, 1)
    && rat_div(cb, ca).1 == 1
    && integer_sqrt(rat_div(cb, ca).0).is_some()
  {
    // The whole constant divides out and leaves a perfect square behind:
    // `Sqrt[3 - 12 x^2]` → `Sqrt[3] Sqrt[1 - 2 x] Sqrt[1 + 2 x]`.
    let scale = integer_sqrt(rat_div(cb, ca).0)?;
    (ca, mk_int(1), mk_times(mk_int(scale), base))
  } else if let Some(ca) = ca
    && let (Some(ra), Some(rb)) = (rat_sqrt(ca), rat_sqrt(cb))
  {
    // Both coefficients are already squares: `Sqrt[4 - 9 x^2]` →
    // `Sqrt[2 - 3 x] Sqrt[2 + 3 x]`.
    (
      (1, 1),
      mk_exact_ratio(ra),
      mk_times(mk_exact_ratio(rb), base),
    )
  } else {
    // Scale the radicand so the negated coefficient becomes a square, and
    // divide the result by the square root of that scale.
    let scale = squarefree_kernel(cb.0 * cb.1);
    let scaled_b = rat_sqrt(rat_mul(cb, (scale, 1)))?;
    let scaled_a = match ca {
      Some(ca) => call1("Sqrt", mk_exact_ratio(rat_mul(ca, (scale, 1)))),
      None if scale == 1 => call1("Sqrt", a_sq.clone()),
      None => call1("Sqrt", mk_times(mk_int(scale), a_sq.clone())),
    };
    (
      (1, scale),
      scaled_a,
      mk_times(mk_exact_ratio(scaled_b), base),
    )
  };

  let minus = mk_plus(a.clone(), mk_times(mk_int(-1), b.clone()));
  let plus = mk_plus(a, b);
  // Each side is expanded, so `Sqrt[9 - 4 (x + 1)^2]` prints as
  // `Sqrt[1 - 2 x] Sqrt[5 + 2 x]` rather than keeping the shifted square.
  let first = split_sqrt_of_square_difference(&minus)
    .unwrap_or_else(|| call1("Sqrt", call1("Expand", minus)));
  let split = mk_times(first, call1("Sqrt", call1("Expand", plus)));
  Some(if prefactor == (1, 1) {
    split
  } else {
    mk_times(call1("Sqrt", mk_exact_ratio(prefactor)), split)
  })
}

/// A positive rational as an `Integer` or `Rational[…]` expression.
fn mk_exact_ratio(r: Rat) -> Expr {
  if r.1 == 1 {
    mk_int(r.0)
  } else {
    mk_ratio(r.0, r.1)
  }
}

/// The radicand of `e` when `e` is `Sqrt[r]` or `r^(1/2)`.
fn as_sqrt_radicand(e: &Expr) -> Option<&Expr> {
  let is_half = |x: &Expr| {
    matches!(x, Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(1))
        && matches!(&args[1], Expr::Integer(2)))
  };
  match e {
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some(&args[0])
    }
    Expr::FunctionCall { name, args }
      if name == "Power" && args.len() == 2 && is_half(&args[1]) =>
    {
      Some(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if is_half(right) => Some(left.as_ref()),
    _ => None,
  }
}

/// Try to expand a specific function call. Returns None if no expansion applies.
fn try_expand_function(name: &str, args: &[Expr]) -> Option<Expr> {
  if let Some(product) = q_product(name, args) {
    return Some(product);
  }
  // A Bessel function of half-integer order is elementary. It evaluates to
  // that form by itself unless its argument is a number.
  if matches!(name, "BesselJ" | "BesselY" | "BesselI" | "BesselK")
    && let [order, z] = args
    && matches!(
      crate::functions::math_ast::expr_to_rational(order),
      Some((_, 2))
    )
  {
    let symbol = "$__BesselArgument__";
    let form = crate::evaluator::evaluate_expr_to_expr(&call(
      name,
      vec![order.clone(), Expr::Identifier(symbol.to_string())],
    ))
    .ok()?;
    if !matches!(&form, Expr::FunctionCall { name: head, .. } if head == name) {
      return crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_variable(&form, symbol, z),
      )
      .ok();
    }
  }

  // Trig of an integer multiple of an inverse trig function (e.g.
  // Cos[2 ArcSin[x]] = 1 - 2 x^2) expands via multiple-angle identities.
  // Route through TrigExpand + Expand; a clean polynomial is the answer, and
  // otherwise the residual `Sqrt[1 - x^2]` radicals are split the way Wolfram
  // does (Sin[2 ArcSin[x]] = 2 Sqrt[1 - x] x Sqrt[1 + x]).
  if matches!(name, "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc")
    && args.len() == 1
    && is_multiple_of_inverse_trig(&args[0])
  {
    if let Some(value) = trig_of_multiple_arctan(name, &args[0])
      .or_else(|| trig_of_multiple_arcsec(name, &args[0]))
    {
      return Some(value);
    }
    let trig = call1("TrigExpand", call1(name, args[0].clone()));
    let expanded = call1("Expand", trig);
    if let Ok(mut result) = crate::evaluator::evaluate_expr_to_expr(&expanded) {
      if is_clean_polynomial(&result) {
        return Some(result);
      }
      // Higher powers of the radical are a polynomial times the radical,
      // and the numeric content comes to the front.
      if matches!(name, "Sin" | "Cos") {
        result = crate::functions::primitive_rules::form(
          "FactorTerms[Expand[e$ /. Power[b_, r_Rational] :>
            root$[b] Expand[b^(r - 1/2)]]] /. root$ -> Sqrt",
          &[("e$", &result)],
        );
      }
      if let Ok(split) = function_expand_inner(&result)
        && expr_to_string(&split) != expr_to_string(&result)
        && let Ok(v) = crate::evaluator::evaluate_expr_to_expr(&split)
      {
        return Some(v);
      }
    }
  }

  // FunctionExpand[Sqrt[a^2 - b^2]] = Sqrt[a - b] Sqrt[a + b].
  {
    let call = call(name, args.to_vec());
    if let Some(radicand) = as_sqrt_radicand(&call)
      && let Some(split) = split_sqrt_of_square_difference(radicand)
    {
      return Some(split);
    }
  }

  if name.ends_with("Window")
    && let Some(pw) =
      crate::functions::window_expand::window_piecewise(name, args)
  {
    return Some(pw);
  }

  // Closed forms written out as Wolfram Language templates in `x`, `k`, `m`.
  let template = |src: &str, vars: &[&str]| -> Option<Expr> {
    let parsed = crate::syntax::string_to_expr(src).ok()?;
    let rules: Vec<Expr> = vars
      .iter()
      .zip(args.iter())
      .map(|(v, a)| Expr::Rule {
        pattern: Box::new(Expr::Identifier((*v).to_string())),
        replacement: Box::new(a.clone()),
      })
      .collect();
    Some(call("ReplaceAll", vec![parsed, Expr::List(rules.into())]))
  };

  match name {
    // Erfc[x] → 1 - Erf[x]
    "Erfc" if args.len() == 1 => template("1 - Erf[fX]", &["fX"]),
    // Quotient[m, n] → Floor[m/n]
    "Quotient" if args.len() == 2 => template("Floor[fM/fN]", &["fM", "fN"]),
    // The unit box and triangle as differences of Heaviside steps.
    "HeavisidePi" if args.len() == 1 => template(
      "-HeavisideTheta[-1/2 + fX] + HeavisideTheta[1/2 + fX]",
      &["fX"],
    ),
    "HeavisideLambda" if args.len() == 1 => template(
      "-HeavisideTheta[-1 + fX] + fX HeavisideTheta[-1 + fX] - 2 fX HeavisideTheta[fX] + HeavisideTheta[1 + fX] + fX HeavisideTheta[1 + fX]",
      &["fX"],
    ),
    // DiracComb[x, y, …] is the product of the one-dimensional combs.
    "DiracComb" if args.len() >= 2 => Some(call(
      "Times",
      args.iter().map(|a| call1("DiracComb", a.clone())).collect(),
    )),
    // The Whittaker functions through the confluent hypergeometric ones.
    "WhittakerM" if args.len() == 3 => template(
      "E^(-fX/2) fX^(1/2 + fM) Hypergeometric1F1[1/2 - fK + fM, 1 + 2 fM, fX]",
      &["fK", "fM", "fX"],
    ),
    "WhittakerW" if args.len() == 3 => template(
      "E^(-fX/2) fX^(1/2 + fM) HypergeometricU[1/2 - fK + fM, 1 + 2 fM, fX]",
      &["fK", "fM", "fX"],
    ),
    "PolyGamma" if args.len() == 2 => polygamma_at_rational(args),
    // `Zeta[m, p/q]` by the same polygamma function.
    "Zeta" if args.len() == 2 => {
      let order = match &args[0] {
        Expr::Integer(m) if *m >= 2 => *m,
        _ => return None,
      };
      crate::functions::math_ast::expr_to_rational(&args[1])
        .filter(|(_, q)| *q > 1)?;
      let polygamma = vec![mk_int(order - 1), args[1].clone()];
      Some(mk_times(
        mk_div(
          mk_int(if order % 2 == 0 { 1 } else { -1 }),
          call1("Factorial", mk_int(order - 1)),
        ),
        polygamma_at_rational(&polygamma)
          .unwrap_or_else(|| call("PolyGamma", polygamma)),
      ))
    }
    // HurwitzZeta[m, a] with an integer m >= 2 → (-1)^m/(m-1)! PolyGamma[m-1, a].
    "HurwitzZeta" if args.len() == 2 => {
      if let Expr::Integer(m) = &args[0]
        && *m >= 2
      {
        let coeff = mk_div(
          pow(mk_int(-1), mk_int(*m)),
          call1("Factorial", mk_int(*m - 1)),
        );
        Some(mk_times(
          coeff,
          call("PolyGamma", vec![mk_int(*m - 1), args[1].clone()]),
        ))
      } else {
        None
      }
    }

    // ExpIntegralE[n, z] is `z^(n-1) Gamma[1 - n, z]`. An integer order goes
    // on to expand that incomplete Gamma — `E_0` is the elementary `E^-z/z`,
    // `E_1` the order-zero exponential integral, and the higher orders its
    // negative-order recurrence. A symbolic order stops at the Gamma.
    "ExpIntegralE" if args.len() == 2 => {
      let (n, z) = (&args[0], &args[1]);
      // `E_n = (E^-z - z E_(n-1))/(n - 1)` from the second order on.
      if let Expr::Integer(k) = n
        && (2..=64).contains(k)
        && !crate::functions::predicate_ast::is_numeric_q(z)
      {
        let first =
          try_expand_function("ExpIntegralE", &[mk_int(1), z.clone()])?;
        // The elementary terms, and the factor of `E_1`.
        let mut terms: Vec<Expr> = Vec::new();
        let mut factor = mk_int(1);
        for order in (1..*k).rev() {
          let share = mk_times(factor, mk_ratio(1, order));
          terms.push(mk_times(
            share.clone(),
            pow(id_expr("E"), mk_times(mk_int(-1), z.clone())),
          ));
          factor = mk_times(mk_int(-1), mk_times(z.clone(), share));
        }
        terms.push(mk_times(factor, first));
        return Some(plus(terms));
      }
      let (gamma_order, power_exp) = match n {
        Expr::Integer(k) => (mk_int(1 - *k), mk_int(*k - 1)),
        _ => match half_integer_numerator(n) {
          Some(p) => (mk_ratio(2 - p, 2), mk_ratio(p - 2, 2)),
          None => (
            mk_plus(mk_int(1), mk_times(mk_int(-1), n.clone())),
            mk_plus(mk_int(-1), n.clone()),
          ),
        },
      };
      let gamma =
        match try_expand_function("Gamma", &[gamma_order.clone(), z.clone()]) {
          Some(expanded) => expanded,
          // An integer order the incomplete Gamma cannot expand leaves the
          // whole call alone rather than rewriting it into a Gamma; a
          // symbolic one has nowhere further to go, and `z^(n-1) Gamma[1 -
          // n, z]` is what wolframscript gives.
          None if matches!(n, Expr::Integer(_)) => return None,
          None => call("Gamma", vec![gamma_order, z.clone()]),
        };
      Some(if matches!(n, Expr::Integer(1)) {
        gamma
      } else {
        mk_times(pow(z.clone(), power_exp), gamma)
      })
    }

    // Gamma[n, z] with a positive integer n is elementary:
    // `(n-1)! E^-z Sum[z^k/k!, {k, 0, n-1}]`. Wolfram writes that with the
    // sum over its common denominator — `Gamma[3, z]` is
    // `(2 z + 2 z^2 + z^3)/(E^z z)` — so build the same shape rather than
    // the mathematically equal factored one. Rubi's exponential rules lean
    // on this: `Int[x E^x, x]` comes back as `Simplify[FunctionExpand[
    // Gamma[2, -x]]]`, which is `E^x (x - 1)` only once the Gamma is gone.
    // (At half-integers wolframscript writes error functions instead.)
    "GammaRegularized"
      if args.len() == 2 && half_integer_numerator(&args[0]).is_none() =>
    {
      Some(div2(
        call("Gamma", args.to_vec()),
        call1("Gamma", args[0].clone()),
      ))
    }
    "Gamma" if args.len() == 2 => {
      let Expr::Integer(n) = &args[0] else {
        // A half-integer order is the complementary error function rather
        // than the exponential integral: `Gamma[1/2, z]` is
        // `Sqrt[Pi] Erfc[Sqrt[z]]`, which Wolfram writes out as
        // `Sqrt[Pi] (1 - Erf[Sqrt[z]])`. The same recurrence walks from
        // there to every other half-integer, one `z^a E^-z` term per step.
        let p = half_integer_numerator(&args[0])?;
        if p.abs() > 64 {
          return None;
        }
        let z = &args[1];
        let exp_neg_z = pow(id_expr("E"), mk_times(mk_int(-1), z.clone()));
        let elementary =
          |a: i128| mk_times(pow(z.clone(), mk_ratio(a, 2)), exp_neg_z.clone());
        let mut acc = mk_times(
          call1("Sqrt", id_expr("Pi")),
          mk_plus(
            mk_int(1),
            mk_times(mk_int(-1), call1("Erf", call1("Sqrt", z.clone()))),
          ),
        );
        // Upwards: Gamma[a + 1, z] = a Gamma[a, z] + z^a E^-z.
        let mut a = 1i128;
        while a < p {
          acc = plus(vec![mk_times(mk_ratio(a, 2), acc), elementary(a)]);
          a += 2;
        }
        // Downwards: Gamma[a, z] = (Gamma[a + 1, z] - z^a E^-z)/a.
        let mut a = -1i128;
        while a >= p {
          acc = mk_div(
            plus(vec![acc, mk_times(mk_int(-1), elementary(a))]),
            mk_ratio(a, 2),
          );
          a -= 2;
        }
        return if p < 0 {
          // One term each: the elementary part, and the error function.
          // (The elementary part as `-(polynomial) E^-z z^(p/2 - 1)`.)
          let polynomial = (0..(1 - p) / 2).fold(mk_int(0), |acc, k| {
            let a = -1 - 2 * k;
            let power = pow(z.clone(), mk_int((a - p) / 2 + 1));
            mk_div(mk_plus(acc, power), mk_ratio(a, 2))
          });
          let share = (0..(1 - p) / 2)
            .fold(mk_int(1), |acc, k| mk_div(acc, mk_ratio(-1 - 2 * k, 2)));
          let complement = mk_times(
            call1("Sqrt", id_expr("Pi")),
            mk_plus(
              mk_int(1),
              mk_times(mk_int(-1), call1("Erf", call1("Sqrt", z.clone()))),
            ),
          );
          let expanded = crate::evaluator::evaluate_function_call_ast(
            "Expand",
            &[polynomial],
          )
          .ok()?;
          let elementary_part = times(vec![
            mk_int(-1),
            expanded,
            exp_neg_z,
            pow(z.clone(), mk_ratio(p - 2, 2)),
          ]);
          Some(mk_plus(elementary_part, mk_times(share, complement)))
        } else if p <= 3 {
          Some(acc)
        } else {
          // One term each here too: the elementary part as `(polynomial)
          // E^-z z^(-1/2)`.
          let mut polynomial = vec![pow(z.clone(), mk_ratio(p - 1, 2))];
          let mut share = mk_int(1);
          for a in (1..p - 1).rev().step_by(2) {
            share = mk_times(share, mk_ratio(a, 2));
            if a > 1 {
              polynomial.push(mk_times(
                share.clone(),
                pow(z.clone(), mk_ratio(a - 1, 2)),
              ));
            }
          }
          let share = crate::evaluator::evaluate_expr_to_expr(&share).ok()?;
          let elementary_part = times(vec![
            plus(polynomial),
            exp_neg_z,
            pow(z.clone(), mk_ratio(-1, 2)),
          ]);
          let complement = mk_times(
            call1("Sqrt", id_expr("Pi")),
            mk_plus(
              mk_int(1),
              mk_times(mk_int(-1), call1("Erf", call1("Sqrt", z.clone()))),
            ),
          );
          Some(mk_plus(elementary_part, mk_times(share, complement)))
        };
      };
      // Order zero is the exponential integral rather than a polynomial:
      // `Gamma[0, z]` is `E1[z] = -Ei[-z] - Log[z] + (Log[-z] - Log[-1/z])/2`,
      // where the halved logarithm difference is the branch-cut correction
      // that makes the identity hold off the positive real axis (it cancels
      // to 0 on it, leaving `Gamma[0, 2]` as plain `-ExpIntegralEi[-2]`).
      // Each negative order follows from it through the recurrence
      // `Gamma[a, z] = (Gamma[a + 1, z] - z^a E^-z)/a`, so `Gamma[-1, z]` is
      // `E^-z/z - Gamma[0, z]` and each further step divides by the next
      // order down.
      if *n <= 0 {
        if *n < -64 {
          return None;
        }
        let z = &args[1];
        // From order -2 on all at once:
        // `(-1)^n/n! (Gamma[0, z] - E^-z Sum[(-1)^j j!/z^(j + 1)])`.
        if *n <= -2 {
          let n = -*n;
          let head = try_expand_function("Gamma", &[mk_int(0), z.clone()])?;
          let sign = if n % 2 == 0 { 1 } else { -1 };
          let factorial = call1("Factorial", mk_int(n));
          let share =
            |k: i128| mk_div(call1("Factorial", mk_int(k)), factorial.clone());
          let decay = pow(id_expr("E"), mk_times(mk_int(-1), z.clone()));
          let terms = plus(
            (0..n)
              .map(|j| {
                times(vec![
                  mk_int(if (n + j) % 2 == 0 { 1 } else { -1 }),
                  share(j),
                  pow(z.clone(), mk_int(n - j)),
                ])
              })
              .collect(),
          );
          let polynomial = times(vec![
            mk_int(-1),
            crate::evaluator::evaluate_expr_to_expr(&terms).ok()?,
            decay,
            pow(z.clone(), mk_int(-n - 1)),
          ]);
          let head = crate::evaluator::evaluate_expr_to_expr(&head).ok()?;
          let head = match as_plus_terms(&head) {
            Some(terms) if sign < 0 => {
              plus(terms.into_iter().map(|t| mk_times(mk_int(-1), t)).collect())
            }
            _ => mk_times(mk_int(sign), head),
          };
          let rest = mk_div(head, factorial);
          return Some(mk_plus(polynomial, rest));
        }
        let mut acc = incomplete_gamma_zero(z);
        for a in (*n..0).rev() {
          acc = mk_div(
            plus(vec![
              acc,
              mk_times(
                mk_int(-1),
                mk_times(
                  pow(z.clone(), mk_int(a)),
                  pow(id_expr("E"), mk_times(mk_int(-1), z.clone())),
                ),
              ),
            ]),
            mk_int(a),
          );
        }
        return Some(acc);
      }
      // A non-integer order brings in Erf, which is not covered here.
      if *n > 256 {
        return None;
      }
      let z = &args[1];
      // Coefficient of z^k is (n-1)!/(k-1)!, which stays exact well past
      // what a machine integer holds.
      let mut coeff = BigInt::from(1u8);
      for i in 1..*n {
        coeff *= BigInt::from(i);
      }
      let mut terms: Vec<Expr> = Vec::with_capacity(*n as usize);
      for k in 1..=*n {
        if k > 1 {
          coeff /= BigInt::from(k - 1);
        }
        let power = if k == 1 {
          z.clone()
        } else {
          pow(z.clone(), mk_int(k))
        };
        terms.push(if coeff == BigInt::from(1u8) {
          power
        } else {
          mk_times(
            crate::functions::math_ast::bigint_to_expr(coeff.clone()),
            power,
          )
        });
      }
      Some(mk_div(
        plus(terms),
        mk_times(pow(id_expr("E"), z.clone()), z.clone()),
      ))
    }

    // Pochhammer[a, n] → Gamma[a + n] / Gamma[a]
    "Pochhammer" if args.len() == 2 => {
      let a = &args[0];
      let n = &args[1];
      Some(mk_div(
        call1("Gamma", mk_plus(a.clone(), n.clone())),
        call1("Gamma", a.clone()),
      ))
    }

    // FactorialPower[x, n] = x (x-1) … (x-n+1); the step-h form
    // FactorialPower[x, n, h] = x (x-h) … (x-(n-1)h). A non-negative integer n
    // expands to the explicit product; a symbolic n gives the Gamma ratio
    // Gamma[1+x]/Gamma[1-n+x].
    "FactorialPower" if args.len() == 2 || args.len() == 3 => {
      let x = &args[0];
      let n = &args[1];
      let h = if args.len() == 3 {
        Some(&args[2])
      } else {
        None
      };
      match n {
        // Product_{k=0}^{n-1} (x - k h), with h defaulting to 1. Only handled
        // for a numeric (or absent) step h; a symbolic step is left to the
        // caller since wolframscript's factored form uses a different Times
        // ordering that Woxi's canonicalizer does not reproduce.
        Expr::Integer(nn)
          if *nn >= 0
            && h.is_none_or(|e| {
              crate::functions::predicate_ast::is_numeric_q(e)
            }) =>
        {
          let nn = *nn as usize;
          if nn == 0 {
            return Some(mk_int(1));
          }
          let hexpr = h.cloned().unwrap_or_else(|| mk_int(1));
          let factors: Vec<Expr> = (0..nn)
            .map(|k| {
              if k == 0 {
                x.clone()
              } else {
                mk_plus(
                  x.clone(),
                  mk_times(mk_int(-(k as i128)), hexpr.clone()),
                )
              }
            })
            .collect();
          Some(factors.into_iter().reduce(mk_times).unwrap_or(mk_int(1)))
        }
        // Symbolic n (2-argument form only): the Gamma-function ratio.
        // With a step h: h^n Gamma[1 + x/h]/Gamma[1 - n + x/h], the power
        // being x^n/(x/h)^n unless h is a positive number.
        _ if let Some(h) = h
          && !matches!(n, Expr::Integer(_)) =>
        {
          let ratio = || div2(x.clone(), h.clone());
          let positive = crate::functions::math_ast::try_eval_to_f64(h)
            .is_some_and(|v| v > 0.0);
          let power = if positive {
            pow(h.clone(), n.clone())
          } else {
            mk_div(pow(x.clone(), n.clone()), pow(ratio(), n.clone()))
          };
          Some(mk_div(
            mk_times(power, call1("Gamma", mk_plus(mk_int(1), ratio()))),
            call1(
              "Gamma",
              plus(vec![mk_int(1), mk_times(mk_int(-1), n.clone()), ratio()]),
            ),
          ))
        }
        _ if h.is_none() => Some(mk_div(
          call1("Gamma", mk_plus(mk_int(1), x.clone())),
          call1(
            "Gamma",
            plus(vec![mk_int(1), mk_times(mk_int(-1), n.clone()), x.clone()]),
          ),
        )),
        _ => None,
      }
    }

    // Beta[a, b] → Gamma[a] * Gamma[b] / Gamma[a + b]
    "Beta" if args.len() == 2 => {
      let a = &args[0];
      let b = &args[1];
      Some(mk_div(
        mk_times(call1("Gamma", a.clone()), call1("Gamma", b.clone())),
        call1("Gamma", mk_plus(a.clone(), b.clone())),
      ))
    }

    // Factorial[n] (i.e. n!) → Gamma[1 + n]
    "Factorial" if args.len() == 1 => {
      Some(call1("Gamma", mk_plus(mk_int(1), args[0].clone())))
    }

    // Abs[z]^(2m) → (Re[z]^2 + Im[z]^2)^m (the squared-modulus identity). Only
    // even integer exponents expand; odd powers keep the Abs.
    "Power"
      if args.len() == 2
        && matches!(&args[0], Expr::FunctionCall { name, args: a }
          if name == "Abs" && a.len() == 1)
        && matches!(&args[1], Expr::Integer(e) if *e > 0 && *e % 2 == 0) =>
    {
      let Expr::FunctionCall { args: a, .. } = &args[0] else {
        unreachable!("guarded above");
      };
      let Expr::Integer(e) = &args[1] else {
        unreachable!("guarded above");
      };
      let z = &a[0];
      let sq_sum = mk_plus(
        pow(call1("Re", z.clone()), mk_int(2)),
        pow(call1("Im", z.clone()), mk_int(2)),
      );
      let m = e / 2;
      let result = if m == 1 {
        sq_sum
      } else {
        pow(sq_sum, mk_int(m))
      };
      // Re[z]/Im[z] of a sum distribute, so expand the freshly built form.
      Some(function_expand_inner(&result).unwrap_or(result))
    }

    // Re[z] / Im[z] distribute over a sum: Re[a + b] → Re[a] + Re[b].
    "Re" | "Im" if args.len() == 1 => {
      let terms = as_plus_terms(&args[0])?;
      Some(plus(terms.into_iter().map(|t| call1(name, t)).collect()))
    }

    // Multinomial[a1, …, ak] = (a1 + … + ak)! / (a1! ⋯ ak!) →
    //   Gamma[1 + a1 + … + ak] / (Gamma[1 + a1] ⋯ Gamma[1 + ak]).
    "Multinomial" if !args.is_empty() => {
      let sum = plus(args.to_vec());
      let numerator = call1("Gamma", mk_plus(mk_int(1), sum));
      let denominator = args
        .iter()
        .map(|a| call1("Gamma", mk_plus(mk_int(1), a.clone())))
        .reduce(mk_times)
        .unwrap_or_else(|| mk_int(1));
      Some(mk_div(numerator, denominator))
    }

    // Binomial[n, k]: a specific integer k expands to a polynomial; an
    // otherwise symbolic k expands to the Gamma-function form
    //   Gamma[1 + n] / (Gamma[1 + k] * Gamma[1 - k + n]).
    "Binomial" if args.len() == 2 => {
      if let Expr::Integer(k) = &args[1] {
        expand_binomial_integer_k(&args[0], *k)
      } else {
        let n = &args[0];
        let k = &args[1];
        Some(mk_div(
          call1("Gamma", mk_plus(mk_int(1), n.clone())),
          mk_times(
            call1("Gamma", mk_plus(mk_int(1), k.clone())),
            call1(
              "Gamma",
              plus(vec![mk_int(1), mk_times(mk_int(-1), k.clone()), n.clone()]),
            ),
          ),
        ))
      }
    }

    // CatalanNumber[n] → (2^(2 n) Gamma[1/2 + n]) / (Sqrt[Pi] Gamma[2 + n])
    "CatalanNumber" if args.len() == 1 => {
      let n = &args[0];
      Some(mk_div(
        mk_times(
          pow(mk_int(2), mk_times(mk_int(2), n.clone())),
          call1("Gamma", mk_plus(mk_ratio(1, 2), n.clone())),
        ),
        mk_times(
          call1("Sqrt", id_expr("Pi")),
          call1("Gamma", mk_plus(mk_int(2), n.clone())),
        ),
      ))
    }

    // Subfactorial[n] → Gamma[1 + n, -1] / E
    "Subfactorial" if args.len() == 1 => {
      let n = &args[0];
      Some(mk_div(
        call("Gamma", vec![mk_plus(mk_int(1), n.clone()), mk_int(-1)]),
        id_expr("E"),
      ))
    }

    // Haversine[x] → (1 - Cos[x]) / 2
    "Haversine" if args.len() == 1 => Some(mk_times(
      mk_ratio(1, 2),
      mk_plus(
        mk_int(1),
        mk_times(mk_int(-1), call1("Cos", args[0].clone())),
      ),
    )),

    // InverseHaversine[x] → 2 * ArcSin[Sqrt[x]]
    "InverseHaversine" if args.len() == 1 => Some(mk_times(
      mk_int(2),
      call1("ArcSin", call1("Sqrt", args[0].clone())),
    )),

    // InverseGudermannian[x] → Log[Tan[Pi/4 + x/2]]
    "InverseGudermannian" if args.len() == 1 => Some(call(
      "Log",
      vec![call(
        "Tan",
        vec![mk_plus(
          mk_times(mk_ratio(1, 4), id_expr("Pi")),
          mk_times(mk_ratio(1, 2), args[0].clone()),
        )],
      )],
    )),

    // Sinc[x] → Sin[x] / x
    "Sinc" if args.len() == 1 => {
      Some(mk_div(call1("Sin", args[0].clone()), args[0].clone()))
    }

    // LogisticSigmoid[x] → 1/(1 + E^(-x)), i.e. (1 + E^(-x))^(-1).
    "LogisticSigmoid" if args.len() == 1 => Some(pow(
      mk_plus(
        mk_int(1),
        pow(id_expr("E"), mk_times(mk_int(-1), args[0].clone())),
      ),
      mk_int(-1),
    )),

    // ChebyshevT[n, x] → Cos[n * ArcCos[x]]
    "ChebyshevT" if args.len() == 2 => Some(call(
      "Cos",
      vec![mk_times(args[0].clone(), call1("ArcCos", args[1].clone()))],
    )),

    // ChebyshevU[n, x] → Sin[(1 + n) * ArcCos[x]] / (Sqrt[1 - x] * Sqrt[1 + x])
    "ChebyshevU" if args.len() == 2 => {
      let n = &args[0];
      let x = &args[1];
      Some(mk_div(
        call(
          "Sin",
          vec![mk_times(
            mk_plus(mk_int(1), n.clone()),
            call1("ArcCos", x.clone()),
          )],
        ),
        mk_times(
          call1("Sqrt", mk_plus(mk_int(1), mk_times(mk_int(-1), x.clone()))),
          call1("Sqrt", mk_plus(mk_int(1), x.clone())),
        ),
      ))
    }

    // Fibonacci[n] → (GoldenRatio^n - (-1/GoldenRatio)^n * Cos[n*Pi]) / Sqrt[5]
    // where GoldenRatio = (1 + Sqrt[5]) / 2
    "Fibonacci" if args.len() == 1 => {
      let n = &args[0];
      let sqrt5 = call1("Sqrt", mk_int(5));
      let golden = mk_times(mk_ratio(1, 2), mk_plus(mk_int(1), sqrt5.clone()));
      let inv_golden = mk_times(
        mk_int(2),
        pow(mk_plus(mk_int(1), sqrt5.clone()), mk_int(-1)),
      );
      Some(mk_div(
        mk_plus(
          pow(golden, n.clone()),
          mk_times(
            mk_int(-1),
            mk_times(
              pow(inv_golden, n.clone()),
              call1("Cos", mk_times(n.clone(), id_expr("Pi"))),
            ),
          ),
        ),
        sqrt5,
      ))
    }

    // LucasL[n] → GoldenRatio^n + (-1/GoldenRatio)^n * Cos[n*Pi]
    "LucasL" if args.len() == 1 => {
      let n = &args[0];
      let sqrt5 = call1("Sqrt", mk_int(5));
      let golden = mk_times(mk_ratio(1, 2), mk_plus(mk_int(1), sqrt5.clone()));
      let inv_golden =
        mk_times(mk_int(2), pow(mk_plus(mk_int(1), sqrt5), mk_int(-1)));
      Some(mk_plus(
        pow(golden, n.clone()),
        mk_times(
          pow(inv_golden, n.clone()),
          call1("Cos", mk_times(n.clone(), id_expr("Pi"))),
        ),
      ))
    }

    // Gamma[1/2] → Sqrt[Pi]
    "Gamma" if args.len() == 1 => {
      if let Expr::FunctionCall { name: rn, args: ra } = &args[0]
        && rn == "Rational"
        && ra.len() == 2
        && let (Expr::Integer(1), Expr::Integer(2)) = (&ra[0], &ra[1])
      {
        return Some(call1("Sqrt", id_expr("Pi")));
      }
      None
    }

    // HarmonicNumber[n] -> EulerGamma + PolyGamma[0, 1 + n].
    "HarmonicNumber" if args.len() == 1 => Some(mk_plus(
      id_expr("EulerGamma"),
      call(
        "PolyGamma",
        vec![mk_int(0), mk_plus(mk_int(1), args[0].clone())],
      ),
    )),

    // HarmonicNumber[n, r] -> Zeta[r] - HurwitzZeta[r, 1 + n]. For an integer
    // order r >= 2 the HurwitzZeta is itself reduced to a PolyGamma (reusing the
    // HurwitzZeta rule above), giving e.g. Pi^2/6 - PolyGamma[1, 1 + n].
    // A whole n gives the sum itself: 1 + 2^(-r) + 3^(-r) + ….
    "HarmonicNumber"
      if args.len() == 2
        && let Expr::Integer(n @ 1..=100) = &args[0]
        && matches!(&args[1], Expr::Identifier(_)) =>
    {
      let terms: Vec<Expr> = (1..=*n)
        .map(|k| {
          if k == 1 {
            Expr::Integer(1)
          } else {
            crate::helpers::pow2(
              Expr::Integer(k),
              crate::helpers::neg(args[1].clone()),
            )
          }
        })
        .collect();
      Some(crate::helpers::plus(terms))
    }
    "HarmonicNumber" if args.len() == 2 => {
      let r = &args[1];
      let arg = mk_plus(mk_int(1), args[0].clone());
      let hurwitz =
        try_expand_function("HurwitzZeta", &[r.clone(), arg.clone()])
          .unwrap_or_else(|| call("HurwitzZeta", vec![r.clone(), arg]));
      Some(mk_plus(
        call1("Zeta", r.clone()),
        mk_times(mk_int(-1), hurwitz),
      ))
    }

    // Gamma[A]/Gamma[B] with A - B a positive integer expands to the rising
    // factorial Pochhammer[B, A - B] (e.g. Gamma[n+2]/Gamma[n] -> n*(1 + n)).
    "Times" => try_gamma_ratio_in_times(args),

    _ => None,
  }
}

/// If `f` is `Gamma[B]^(-1)` (in either the FunctionCall or BinaryOp Power
/// spelling), return the argument `B`.
fn reciprocal_gamma_arg(f: &Expr) -> Option<Expr> {
  let (base, exp) = match f {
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
  if !matches!(exp, Expr::Integer(-1)) {
    return None;
  }
  match base {
    Expr::FunctionCall { name, args } if name == "Gamma" && args.len() == 1 => {
      Some(args[0].clone())
    }
    _ => None,
  }
}

/// In a product of `factors`, cancel a `Gamma[A] * Gamma[B]^(-1)` pair whose
/// arguments differ by a positive integer `k = A - B`, replacing it with
/// `Pochhammer[B, k]` (which evaluates to the product B (B+1) ... (B+k-1)).
fn try_gamma_ratio_in_times(factors: &[Expr]) -> Option<Expr> {
  let mut num: Option<(usize, Expr)> = None;
  let mut den: Option<(usize, Expr)> = None;
  for (i, f) in factors.iter().enumerate() {
    if num.is_none()
      && let Expr::FunctionCall { name, args } = f
      && name == "Gamma"
      && args.len() == 1
    {
      num = Some((i, args[0].clone()));
    } else if den.is_none()
      && let Some(b) = reciprocal_gamma_arg(f)
    {
      den = Some((i, b));
    }
  }
  let (ni, a) = num?;
  let (di, b) = den?;
  // k = A - B must be an integer.
  let diff = crate::evaluator::evaluate_expr_to_expr(&mk_plus(
    a.clone(),
    mk_times(mk_int(-1), b.clone()),
  ))
  .ok()?;
  let Expr::Integer(k) = diff else { return None };
  // Gamma[A]/Gamma[B] = Pochhammer[B, k] for k > 0, 1/Pochhammer[A, -k] for
  // k < 0, and 1 for k == 0.
  let poch = match k.cmp(&0) {
    std::cmp::Ordering::Greater => call("Pochhammer", vec![b, mk_int(k)]),
    std::cmp::Ordering::Less => {
      pow(call("Pochhammer", vec![a, mk_int(-k)]), mk_int(-1))
    }
    std::cmp::Ordering::Equal => mk_int(1),
  };
  let mut rest: Vec<Expr> = factors
    .iter()
    .enumerate()
    .filter(|(i, _)| *i != ni && *i != di)
    .map(|(_, f)| f.clone())
    .collect();
  rest.push(poch);
  Some(if rest.len() == 1 {
    rest.remove(0)
  } else {
    times(rest)
  })
}

/// Expand Binomial[n, k] for specific small integer k values.
fn expand_binomial_integer_k(n: &Expr, k: i128) -> Option<Expr> {
  match k {
    0 => Some(mk_int(1)),
    1 => Some(n.clone()),
    2 => {
      // n*(n-1)/2
      Some(mk_times(
        mk_ratio(1, 2),
        mk_times(n.clone(), mk_plus(mk_int(-1), n.clone())),
      ))
    }
    3 => {
      // n*(n-1)*(n-2)/6
      Some(mk_times(
        mk_ratio(1, 6),
        mk_times(
          n.clone(),
          mk_times(
            mk_plus(mk_int(-1), n.clone()),
            mk_plus(mk_int(-2), n.clone()),
          ),
        ),
      ))
    }
    _ => None,
  }
}
