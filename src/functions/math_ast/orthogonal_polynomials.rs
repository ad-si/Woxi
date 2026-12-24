#[allow(unused_imports)]
use super::*;
use crate::evaluator::dispatch::polynomial_functions::contains_machine_real;
use num_traits::{One, Zero};

/// The integer polynomials (coefficients from the constant term up) of a
/// three-term recurrence P_{m+1} = a_m x P_m - c_m P_{m-1}, from P_0 = 1 and
/// the given P_1, to degree n. `step(m)` gives (a_m, c_m). Big integers
/// throughout: the i128 versions overflowed (and gave up) from around
/// degree 30 to 60.
fn integer_three_term(
  n: usize,
  p1: Vec<BigInt>,
  step: impl Fn(usize) -> (BigInt, BigInt),
) -> Vec<BigInt> {
  if n == 0 {
    return vec![BigInt::from(1)];
  }
  let mut prev = vec![BigInt::from(1)];
  let mut curr = p1;
  for m in 1..n {
    let (a, c) = step(m);
    let mut next = vec![BigInt::from(0); curr.len() + 1];
    for (j, v) in curr.iter().enumerate() {
      next[j + 1] += &a * v;
    }
    for (j, v) in prev.iter().enumerate() {
      next[j] -= &c * v;
    }
    prev = curr;
    curr = next;
  }
  curr
}

/// The value at p/q of the same recurrence, as an integer K_n with
/// P_n(p/q) = K_n / q^n: K_{m+1} = a_m p K_m - c_m q^2 K_{m-1}. One
/// reduction at the end instead of a fraction reduced at every step,
/// which made large degrees cubic.
fn integer_three_term_at(
  n: usize,
  p1_at: BigInt,
  step: impl Fn(usize) -> (BigInt, BigInt),
  x: &(BigInt, BigInt),
) -> BigInt {
  let (p, q) = x;
  if n == 0 {
    return BigInt::from(1);
  }
  let q2 = q * q;
  let mut prev = BigInt::from(1);
  let mut curr = p1_at;
  for m in 1..n {
    let (a, c) = step(m);
    let next = &a * p * &curr - &c * &q2 * &prev;
    prev = curr;
    curr = next;
  }
  curr
}

/// The nonzero terms c_k x^k of an integer polynomial, in ascending order:
/// a bare power for c = 1, its negation for c = -1.
fn integer_coefficient_terms(coeffs: &[BigInt], x: &Expr) -> Vec<Expr> {
  let mut terms = Vec::new();
  for (k, c) in coeffs.iter().enumerate() {
    if c.is_zero() {
      continue;
    }
    let x_power = match k {
      0 => None,
      1 => Some(x.clone()),
      _ => Some(pow2(x.clone(), Expr::Integer(k as i128))),
    };
    terms.push(match x_power {
      None => bigint_to_expr(c.clone()),
      Some(xp) if c.is_one() => xp,
      Some(xp) if (-c).is_one() => neg(xp),
      Some(xp) => times2(bigint_to_expr(c.clone()), xp),
    });
  }
  terms
}

/// n! as a big integer.
fn factorial_big_usize(n: usize) -> BigInt {
  (2..=n).fold(BigInt::from(1), |acc, k| acc * k)
}

/// Visit every additive term of a polynomial expression, flattening nested and
/// n-ary `Plus`. Anything that is not a `Plus` is a single term.
fn for_each_plus_term(e: &Expr, f: &mut impl FnMut(&Expr)) {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      for_each_plus_term(left, f);
      for_each_plus_term(right, f);
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      for a in args {
        for_each_plus_term(a, f);
      }
    }
    _ => f(e),
  }
}

/// The integer coefficient of a single monomial term, or `None` if the term has
/// a non-integer (e.g. Rational) numeric coefficient — in which case the caller
/// declines to reduce. A bare power/symbol has coefficient 1.
fn integer_coeff_of_term(t: &Expr) -> Option<BigInt> {
  match t {
    Expr::Integer(c) => Some(BigInt::from(*c)),
    Expr::BigInteger(c) => Some(c.clone()),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => integer_coeff_of_term(operand).map(|c| -c),
    Expr::FunctionCall { name, .. } if name == "Rational" => None,
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => match (left.as_ref(), right.as_ref()) {
      (Expr::Integer(c), _) | (_, Expr::Integer(c)) => Some(BigInt::from(*c)),
      (Expr::BigInteger(c), _) | (_, Expr::BigInteger(c)) => Some(c.clone()),
      // A Rational numeric factor means the term is not integer-content; bail.
      (Expr::FunctionCall { name, .. }, _)
      | (_, Expr::FunctionCall { name, .. })
        if name == "Rational" =>
      {
        None
      }
      _ => Some(BigInt::from(1)),
    },
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        match a {
          Expr::Integer(c) => return Some(BigInt::from(*c)),
          Expr::BigInteger(c) => return Some(c.clone()),
          Expr::FunctionCall { name, .. } if name == "Rational" => return None,
          _ => {}
        }
      }
      Some(BigInt::from(1))
    }
    _ => Some(BigInt::from(1)),
  }
}

/// If `expr` is `poly / Integer(d)`, reduce by the gcd of the polynomial's
/// integer content and `d`, matching wolframscript's canonical `poly / n!`
/// form. E.g. LaguerreL[3, 2 x] builds (6 - 36 x + 36 x^2 - 8 x^3)/6 after
/// distributing the monomial argument; this reduces it to the wolframscript
/// form (3 - 18 x + 18 x^2 - 4 x^3)/3. A no-op for non-fraction results or when
/// any term carries a non-integer coefficient.
/// Put a `LegendreP` result into the shape wolframscript returns.
///
/// With a free symbol in the argument the polynomial is collected over its
/// common denominator, numerator expanded: `LegendreP[2, x + 1]` is
/// `(2 + 6*x + 3*x^2)/2`, not `(-1 + 3*(1 + x)^2)/2`. Without one it is a
/// plain sum of rational-coefficient terms instead: `LegendreP[2, E]` is
/// `-1/2 + (3*E^2)/2`, not `(-1 + 3*E^2)/2`. Both shapes are stable in
/// wolframscript — neither `Plus` nor `Times` rewrites into the other — so
/// the split has to be made here, where the result is built.
fn collect_or_distribute(
  expr: Expr,
  argument: &Expr,
) -> Result<Expr, InterpreterError> {
  if mentions_a_variable(argument) {
    return expand_numerator(expr);
  }
  crate::evaluator::evaluate_function_call_ast("Expand", &[expr])
}

/// Expand the numerator of a `poly / d` result, leaving the denominator
/// alone; anything else is expanded whole.
///
/// `Together[Expand[…]]` would produce the same shape, but it mis-reduces
/// once the denominator exceeds `i128` — and the denominators here are
/// factorials, which reach that at `35!`. `LaguerreL[35, x] /. x -> 2` came
/// out as a large positive rational instead of `LaguerreL[35, 2]`.
fn expand_numerator(expr: Expr) -> Result<Expr, InterpreterError> {
  let Some((poly, d)) = split_poly_over_integer(&expr) else {
    return crate::evaluator::evaluate_function_call_ast("Expand", &[expr]);
  };
  let expanded =
    crate::evaluator::evaluate_function_call_ast("Expand", &[poly])?;
  Ok(div2(expanded, bigint_to_expr(d)))
}

/// Whether `expr` mentions a symbol the result could be a polynomial *in*.
///
/// Unlike `has_free_symbols`, a function head does not count: `Log[2]` is as
/// constant as `Pi` here, and wolframscript distributes `LegendreP[2, …]`
/// for both.
fn mentions_a_variable(expr: &Expr) -> bool {
  if matches!(expr, Expr::Identifier(_)) {
    return crate::evaluator::has_free_symbols(expr);
  }
  crate::syntax::expr_children(expr)
    .into_iter()
    .any(mentions_a_variable)
}

/// Split `poly / d` into its parts, from either the `poly / d` (BinaryOp
/// Divide) form or the post-evaluation `(1/d) * poly` form (Times of a
/// `Rational[1, d]` coefficient and a Plus). Returns None otherwise. The
/// denominator can be an `Integer` or, for large `n!`, a `BigInteger`.
fn split_poly_over_integer(expr: &Expr) -> Option<(Expr, BigInt)> {
  let as_int_denom = |e: &Expr| -> Option<BigInt> {
    match e {
      Expr::Integer(d) if *d != 0 => Some(BigInt::from(*d)),
      Expr::BigInteger(d) if *d != BigInt::from(0) => Some(d.clone()),
      _ => None,
    }
  };
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => as_int_denom(right).map(|d| ((**left).clone(), d)),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      // A `1/d` factor appears either as `Rational[1, d]` or, when `d` was a
      // BigInteger, as the unfolded reciprocal `Power[d, -1]`.
      let rat_denom = |e: &Expr| -> Option<BigInt> {
        match e {
          Expr::FunctionCall { name, args }
            if name == "Rational"
              && args.len() == 2
              && matches!(&args[0], Expr::Integer(1)) =>
          {
            as_int_denom(&args[1])
          }
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left,
            right,
          } if matches!(right.as_ref(), Expr::Integer(-1)) => {
            as_int_denom(left)
          }
          _ => None,
        }
      };
      if let Some(d) = rat_denom(&args[0]) {
        Some((args[1].clone(), d))
      } else {
        rat_denom(&args[1]).map(|d| (args[0].clone(), d))
      }
    }
    _ => None,
  }
}

fn reduce_poly_over_integer(expr: Expr) -> Result<Expr, InterpreterError> {
  let Some((poly, d)) = split_poly_over_integer(&expr) else {
    return Ok(expr);
  };
  let mut content = BigInt::from(0);
  let mut bail = false;
  for_each_plus_term(&poly, &mut |t| match integer_coeff_of_term(t) {
    Some(c) => content = gcd_bigint(&content, &c),
    None => bail = true,
  });
  if bail {
    return Ok(expr);
  }
  let g = gcd_bigint(&content, &d);
  if g <= BigInt::from(1) {
    return Ok(expr);
  }
  // reduced numerator = Expand[(1/g) * numerator]
  let scaled = times2(make_rational_expr(&BigInt::from(1), &g.clone()), poly);
  let reduced_num =
    crate::evaluator::evaluate_function_call_ast("Expand", &[scaled])?;
  let new_d = &d / &g;
  if new_d == BigInt::from(1) {
    return Ok(reduced_num);
  }
  Ok(div2(reduced_num, bigint_to_expr(new_d)))
}

/// Pull the integer content of a top-level `Plus` factor out in front, so
/// `(-3 + 15*x^2)/2` becomes `(3*(-1 + 5*x^2))/2`. Wolfram's `D` leaves the
/// content inside the sum, but `LegendreP[n, m, x]` presents the polynomial
/// part of the associated Legendre function content-free, so the extraction
/// happens here rather than in the shared derivative pipeline.
fn hoist_plus_integer_content(expr: Expr) -> Result<Expr, InterpreterError> {
  let (num, den) =
    crate::functions::polynomial_ast::together::extract_num_den(&expr);
  let mut factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(&num);
  let plus_idx = factors.iter().position(
    |f| matches!(f, Expr::FunctionCall { name, .. } if name == "Plus"),
  );
  let Some(plus_idx) = plus_idx else {
    return Ok(expr);
  };
  let mut content = BigInt::from(0);
  let mut bail = false;
  for_each_plus_term(
    &factors[plus_idx],
    &mut |t| match integer_coeff_of_term(t) {
      Some(c) => content = gcd_bigint(&content, &c),
      None => bail = true,
    },
  );
  let g = if content < BigInt::from(0) {
    -content
  } else {
    content
  };
  if bail || g <= BigInt::from(1) {
    return Ok(expr);
  }
  // reduced Plus = Expand[(1/g) * Plus]
  let scaled = times2(
    make_rational_expr(&BigInt::from(1), &g.clone()),
    factors[plus_idx].clone(),
  );
  let reduced =
    crate::evaluator::evaluate_function_call_ast("Expand", &[scaled])?;
  factors[plus_idx] = reduced;
  factors.insert(0, bigint_to_expr(g));
  let new_num = crate::functions::polynomial_ast::build_product(factors);
  if matches!(&den, Expr::Integer(1)) {
    Ok(new_num)
  } else {
    Ok(div2(new_num, den))
  }
}

/// True for an exact numeric value (no free symbols), so the Jacobi series can
/// be collapsed to a closed number rather than kept in the `(x-1)` form.
fn jacobi_x_is_exact_numeric(x: &Expr) -> bool {
  match x {
    Expr::Integer(_) => true,
    Expr::FunctionCall { name, .. }
      if name == "Rational" || name == "Complex" =>
    {
      true
    }
    _ => false,
  }
}

/// JacobiP[n, a, b, x] for non-negative integer n, a, b. Reproduces Wolfram's
/// display form: the Legendre polynomial expanded in x when a == b == 0,
/// otherwise the Taylor sum about x = 1,
///   P_n^{(a,b)}(x) = Sum_{k=0}^n C(n+a, n-k) (n+a+b+1)_k / (2^k k!) (x-1)^k
/// kept unexpanded for symbolic x and evaluated for exact-numeric x.
fn jacobi_p_integer_ab(
  n: usize,
  a: i128,
  b: i128,
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  // a == b == 0 is the Legendre polynomial; Wolfram displays it expanded in x.
  if a == 0 && b == 0 {
    let leg = call("LegendreP", vec![Expr::Integer(n as i128), x.clone()]);
    return crate::evaluator::evaluate_expr_to_expr(&leg);
  }

  // Wolfram keeps n = 0, 1 in their low-degree closed forms (1 and the linear
  // (a - b + (2+a+b) x)/2) rather than the (x-1) sum used for n >= 2.
  if n == 0 {
    return Ok(Expr::Integer(1));
  }
  if n == 1 {
    let a_e = Expr::Integer(a);
    let b_e = Expr::Integer(b);
    let two_plus_ab = plus_ast(&[Expr::Integer(2), a_e.clone(), b_e.clone()])?;
    let coeff_x = times_ast(&[two_plus_ab, x.clone()])?;
    let neg_b = times_ast(&[Expr::Integer(-1), b_e])?;
    let numer = plus_ast(&[a_e, neg_b, coeff_x])?;
    let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
    return times_ast(&[half, numer]);
  }

  let ni = n as i128;
  // (x - 1) as Plus[-1, x] so it prints as `(-1 + x)`.
  let x_minus_1 = plus2(Expr::Integer(-1), x.clone());

  // Coefficients are BigInt: binomial(n+a, n-k) and the rising factorial
  // (n+a+b+1)_k overflow i128 around n = 30 (JacobiP[30, 1, 1, 10] panicked).
  let mut terms: Vec<Expr> = Vec::new();
  for k in 0..=ni {
    let binom = crate::functions::binomial_coeff_big(ni + a, ni - k);
    // (n+a+b+1)_k = prod_{i=0}^{k-1} (n+a+b+1+i)
    let mut poch = BigInt::from(1);
    for i in 0..k {
      poch *= BigInt::from(ni + a + b + 1 + i);
    }
    // 2^k * k!
    let mut denom = BigInt::from(1);
    for _ in 0..k {
      denom *= 2;
    }
    for i in 1..=k {
      denom *= BigInt::from(i);
    }
    let num = binom * poch;
    if num == BigInt::from(0) {
      continue;
    }
    let coeff = make_rational_expr(&num, &denom);
    let coeff_is_one = matches!(&coeff, Expr::Integer(1));
    let term = if k == 0 {
      coeff
    } else {
      let power = if k == 1 {
        x_minus_1.clone()
      } else {
        pow2(x_minus_1.clone(), Expr::Integer(k))
      };
      if coeff_is_one {
        power
      } else {
        times2(coeff, power)
      }
    };
    terms.push(term);
  }

  // Build the sum keeping k-ascending order (matches Wolfram's display).
  let sum = match terms.len() {
    0 => Expr::Integer(0),
    1 => terms.into_iter().next().unwrap(),
    _ => plus(terms),
  };

  if jacobi_x_is_exact_numeric(x) {
    crate::evaluator::evaluate_expr_to_expr(&sum)
  } else {
    Ok(sum)
  }
}

/// JacobiP[n, a, b, x] - Jacobi polynomial P_n^{(a,b)}(x)
/// Uses the three-term recurrence relation for numerical evaluation.
pub fn jacobi_p_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 4 {
    return Err(InterpreterError::EvaluationError(
      "JacobiP expects exactly 4 arguments".into(),
    ));
  }

  // Complex/inexact path via the hypergeometric representation:
  //   P_n^{(a,b)}(z) = ((a+1)_n / n!) · 2F1[-n, n+a+b+1, a+1, (1-z)/2]
  // Only used when n itself is non-integer or complex; for non-negative
  // integer n the recurrence below gives an exact answer to higher
  // precision (the Gamma path here introduces ~1e-14 rounding).
  let n_is_nonneg_integer = matches!(&args[0], Expr::Integer(n) if *n >= 0);
  let any_inexact = args.iter().any(|a| {
    matches!(a, Expr::Real(_) | Expr::BigFloat(_, _))
      || try_extract_complex_float(a).is_some_and(|(_, im)| im != 0.0)
  });
  if !n_is_nonneg_integer
    && any_inexact
    && let (Some(n_c), Some(a_c), Some(b_c), Some(z_c)) = (
      try_extract_complex_float(&args[0]),
      try_extract_complex_float(&args[1]),
      try_extract_complex_float(&args[2]),
      try_extract_complex_float(&args[3]),
    )
  {
    let (re, im) = jacobi_p_complex(n_c, a_c, b_c, z_c);
    return Ok(build_complex_float_expr(re, im));
  }

  let n = match &args[0] {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    _ => {
      return Ok(unevaluated("JacobiP", args));
    }
  };

  // Exact closed form for non-negative integer a, b and exact-or-symbolic x.
  // Keeps results exact (e.g. JacobiP[2,1,1,1/2] -> 3/16, not 0.1875) and
  // produces Wolfram's (x-1) display form for symbolic x. Inexact x (Real)
  // falls through to the float recurrence below.
  if let (Expr::Integer(ai), Expr::Integer(bi)) = (&args[1], &args[2])
    && *ai >= 0
    && *bi >= 0
    && !matches!(&args[3], Expr::Real(_) | Expr::BigFloat(_, _))
  {
    return jacobi_p_integer_ab(n, *ai, *bi, &args[3]);
  }

  // Numerical evaluation only when a, b or x is an inexact machine number.
  // Exact rational a, b with an exact x keeps the closed form below
  // (JacobiP[3, 1/2, 1/2, 1/3] = -245/432, not the float -0.5671…).
  let is_inexact = |e: &Expr| {
    matches!(e, Expr::Real(_) | Expr::BigFloat(_, _))
      || try_extract_complex_float(e).is_some_and(|(_, im)| im != 0.0)
  };
  let args_inexact =
    is_inexact(&args[1]) || is_inexact(&args[2]) || is_inexact(&args[3]);
  let a_f = try_eval_to_f64(&args[1]);
  let b_f = try_eval_to_f64(&args[2]);
  let x_f = try_eval_to_f64(&args[3]);

  if args_inexact && let (Some(a), Some(b), Some(x)) = (a_f, b_f, x_f) {
    let result = jacobi_p_eval_f64(n, a, b, x);
    return Ok(Expr::Real(result));
  }

  // Symbolic closed forms for the small-n cases that Wolfram simplifies
  // even when a/b/x are themselves symbolic:
  //   P_0^{(a,b)}(x) = 1
  //   P_1^{(a,b)}(x) = (a - b + (2 + a + b)*x) / 2
  if n == 0 {
    return Ok(Expr::Integer(1));
  }
  if n == 1 {
    let a = args[1].clone();
    let b = args[2].clone();
    let x = args[3].clone();
    let two_plus_ab = plus_ast(&[Expr::Integer(2), a.clone(), b.clone()])?;
    let coeff_x = times_ast(&[two_plus_ab, x])?;
    let neg_b = times_ast(&[Expr::Integer(-1), b])?;
    let numer = plus_ast(&[a, neg_b, coeff_x])?;
    let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
    return times_ast(&[half, numer]);
  }

  // n >= 2 with rational (non-integer) a, b and a non-numeric x: build the
  // (x - 1) expansion the way wolframscript prints it. Restricted to exact
  // rational a, b because with those the Pochhammer coefficients collapse to
  // numbers, so the sum keeps wolframscript's term/factor order; a fully
  // symbolic a/b would reorder under Woxi's Times/Plus canonicalization.
  let is_exact_rational = |e: &Expr| {
    matches!(e, Expr::Integer(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  if is_exact_rational(&args[1]) && is_exact_rational(&args[2]) {
    return jacobi_p_rational_ab(n, &args[1], &args[2], &args[3]);
  }
  Ok(unevaluated("JacobiP", args))
}

/// P_n^{(a,b)}(x) for n >= 2 and exact rational order parameters, in
/// wolframscript's factored (x - 1) form:
///   P_n^{(a,b)}(x) = Σ_{s=0}^{n} c_s (x - 1)^s,
///   c_s = Pochhammer[1+a+s, n-s] · Pochhammer[1+a+b+n, s] / (2^s s! (n-s)!).
fn jacobi_p_rational_ab(
  n: usize,
  a: &Expr,
  b: &Expr,
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  // const + a, and const + a + b.
  let plus_a = |c: i128| plus(vec![Expr::Integer(c), a.clone()]);
  let plus_ab = |c: i128| plus(vec![Expr::Integer(c), a.clone(), b.clone()]);
  let x_minus_1 = plus(vec![Expr::Integer(-1), x.clone()]);

  let mut terms: Vec<Expr> = Vec::with_capacity(n + 1);
  for s in 0..=n {
    // Denominator 2^s · s! · (n-s)!.
    let den = (BigInt::from(1) << s)
      * factorial_big_usize(s)
      * factorial_big_usize(n - s);

    let mut factors: Vec<Expr> = Vec::new();
    factors.push(make_rational_expr(&BigInt::from(1), &den));
    // Pochhammer[1+a+s, n-s] = (1+s+a)(2+s+a)…(n+a).
    for j in 0..(n - s) {
      factors.push(plus_a((1 + s + j) as i128));
    }
    // Pochhammer[1+a+b+n, s] = (1+n+a+b)(2+n+a+b)…(s+n+a+b).
    for i in 0..s {
      factors.push(plus_ab((1 + n + i) as i128));
    }
    // (x - 1)^s.
    match s {
      0 => {}
      1 => factors.push(x_minus_1.clone()),
      p => factors.push(pow(x_minus_1.clone(), Expr::Integer(p as i128))),
    }
    terms.push(times(factors));
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(terms))
}

/// Evaluate the Jacobi polynomial P_n^{(a,b)}(x) numerically using
/// the three-term recurrence relation.
fn jacobi_p_eval_f64(n: usize, a: f64, b: f64, x: f64) -> f64 {
  if n == 0 {
    return 1.0;
  }
  // P_1^{(a,b)}(x) = (a - b)/2 + (a + b + 2)*x/2
  let p1 = (a - b) / 2.0 + (a + b + 2.0) * x / 2.0;
  if n == 1 {
    return p1;
  }

  let mut prev = 1.0; // P_0
  let mut curr = p1; // P_1

  for k in 1..n {
    let k_f = k as f64;
    let n_f = k_f + 1.0; // n in recurrence (computing P_{k+1})
    let ab = a + b;
    let two_n = 2.0 * n_f;
    let denom = 2.0 * n_f * (n_f + ab) * (two_n + ab - 2.0);
    if denom.abs() < 1e-300 {
      break;
    }
    let a1 = (two_n + ab - 1.0)
      * ((two_n + ab) * (two_n + ab - 2.0) * x + a * a - b * b);
    let a2 = 2.0 * (n_f + a - 1.0) * (n_f + b - 1.0) * (two_n + ab);
    let next = (a1 * curr - a2 * prev) / denom;
    prev = curr;
    curr = next;
  }
  curr
}

/// LegendreP[n, x] - Legendre polynomial of degree n
pub fn legendre_p_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "LegendreP expects 2 or 3 arguments".into(),
    ));
  }

  // 3-argument form: LegendreP[n, m, x] — associated Legendre polynomial
  if args.len() == 3 {
    return associated_legendre_p_ast(&args[0], &args[1], &args[2]);
  }

  let n = match &args[0] {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    _ => {
      if let Some(v) = legendre_p_singular(&args[0], None, &args[1])? {
        return Ok(v);
      }
      if let Some(v) =
        super::complex_special::inexact_special_value("LegendreP", args)
      {
        return Ok(v);
      }
      return Ok(unevaluated("LegendreP", args));
    }
  };

  match &args[1] {
    Expr::Integer(x) => {
      // Evaluate at integer x using recurrence with rationals
      let (num, den) =
        legendre_eval_rational(n, (BigInt::from(*x), BigInt::from(1)));
      Ok(make_rational_expr(&num, &den))
    }
    Expr::FunctionCall {
      name,
      args: rat_args,
    } if name == "Rational" && rat_args.len() == 2 => {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&rat_args[0], &rat_args[1])
      {
        let (num, den) =
          legendre_eval_rational(n, (BigInt::from(*p), BigInt::from(*q)));
        Ok(make_rational_expr(&num, &den))
      } else {
        Ok(unevaluated("LegendreP", args))
      }
    }
    Expr::Real(f) => {
      // Numeric evaluation using recurrence
      Ok(Expr::Real(legendre_eval_f64(n, *f)))
    }
    _ => {
      // Symbolic: build the polynomial expression
      let expr = legendre_polynomial_symbolic(n, &args[1]);
      // Evaluate so a monomial argument like `2 x` distributes `(2 x)^k`
      // to `2^k x^k` (matching wolframscript); sum arguments stay factored.
      // Then reduce the polynomial-over-factorial fraction to lowest terms.
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&expr)?;
      let reduced = reduce_poly_over_integer(evaluated)?;
      collect_or_distribute(reduced, &args[1])
    }
  }
}

/// `LegendreP[nu, x]` (`m` absent) or `LegendreP[nu, m, x]` at `x = ±1`,
/// for a degree that is not a nonnegative integer: 1, 0 or a pole at `x = 1`
/// by the order, and a logarithmic or power singularity at `x = -1`.
fn legendre_p_singular(
  nu: &Expr,
  m: Option<&Expr>,
  x: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let (Some(degree), Some((at, 0.0))) =
    (try_extract_complex_float(nu), try_extract_complex_float(x))
  else {
    return Ok(None);
  };
  let order = match m.map(try_extract_complex_float) {
    None => (0.0, 0.0),
    Some(Some(order)) => order,
    Some(None) => return Ok(None),
  };
  let inexact = contains_inexact_real(nu)
    || contains_inexact_real(x)
    || m.is_some_and(contains_inexact_real);
  let exactly = |v: i128| {
    Ok(Some(if inexact {
      Expr::Real(v as f64)
    } else {
      Expr::Integer(v)
    }))
  };
  let pole = || Ok(Some(Expr::Identifier("ComplexInfinity".into())));
  if at == 1.0 {
    let positive_integer =
      order.1 == 0.0 && order.0 > 0.0 && order.0.fract() == 0.0;
    return if order == (0.0, 0.0) {
      exactly(1)
    } else if positive_integer || order.0 < 0.0 {
      exactly(0)
    } else {
      pole()
    };
  }
  if at != -1.0 || (degree.1 == 0.0 && degree.0.fract() == 0.0) {
    return Ok(None);
  }
  if order != (0.0, 0.0) {
    return pole();
  }
  // P[nu, x] ~ Sin[nu Pi]/Pi Log[(1 + x)/2].
  let direction = call(
    "Times",
    vec![
      Expr::Integer(-1),
      call1(
        "Sin",
        times(vec![nu.clone(), Expr::Identifier("Pi".into())]),
      ),
    ],
  );
  crate::evaluator::evaluate_expr_to_expr(&call1(
    "DirectedInfinity",
    call1("Sign", direction),
  ))
  .map(Some)
}

/// LegendreP[n, m, x] — associated Legendre polynomial P_n^m(x)
/// P_n^m(x) = (-1)^m * (1 - x^2)^(m/2) * d^m/dx^m P_n(x)
fn associated_legendre_p_ast(
  n_expr: &Expr,
  m_expr: &Expr,
  x_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  // Non-integer n or m → use the closed-form
  // `((1+z)/(1-z))^(m/2) * 2F1[-n, n+1, 1-m, (1-z)/2] / Gamma[1-m]`.
  // The integer paths below stick to the differentiation-based form
  // since it produces exact polynomial output for integer n.
  let n_is_nonneg_int = matches!(n_expr, Expr::Integer(k) if *k >= 0);
  let m_is_neg_int = matches!(m_expr, Expr::Integer(k) if *k < 0);

  // Negative integer order, non-negative integer degree, within the
  // standard finite range (|m| <= n), and a non-numeric x: reflect onto
  // the m >= 0 formula below via
  //   P_n^{-m}(x) = (-1)^m * (n-m)!/(n+m)! * P_n^m(x),
  // so a symbolic `Cos[θ]` simplifies the same way a positive order does,
  // instead of falling back to an unevaluated `LegendreP[n, -m, x]`.
  // Outside that range (|m| > n, an indeterminate 0·∞ rather than 0 —
  // e.g. `LegendreP[2, -3, 0] = 1/15`) or for a numeric x (where `|x| > 1`
  // needs the complex-valued continuation), this falls through to the
  // general hypergeometric path below unchanged.
  if n_is_nonneg_int
    && m_is_neg_int
    && try_eval_to_f64(x_expr).is_none()
    && let (Expr::Integer(n), Expr::Integer(m)) = (n_expr, m_expr)
    && (-*m) <= *n
  {
    let m_abs = -*m;
    let base =
      associated_legendre_p_ast(n_expr, &Expr::Integer(m_abs), x_expr)?;
    let sign = if m_abs % 2 == 0 {
      BigInt::from(1)
    } else {
      BigInt::from(-1)
    };
    let mut ratio_den = BigInt::from(1);
    for i in (*n - m_abs + 1)..=(*n + m_abs) {
      ratio_den *= BigInt::from(i);
    }
    let factor = make_rational_expr(&sign, &ratio_den);
    return crate::evaluator::evaluate_expr_to_expr(&times2(factor, base));
  }

  let m_is_nonneg_int = matches!(m_expr, Expr::Integer(k) if *k >= 0);
  if !n_is_nonneg_int || !m_is_nonneg_int {
    // An integral machine degree below the order gives an exact 0.
    if let (Expr::Real(n), Expr::Integer(m)) = (n_expr, m_expr)
      && *n >= 0.0
      && n.fract() == 0.0
      && *m as f64 > *n
    {
      return Ok(Expr::Integer(0));
    }
    if !n_is_nonneg_int
      && let Some(v) = legendre_p_singular(n_expr, Some(m_expr), x_expr)?
    {
      return Ok(v);
    }
    if let Some(v) = super::complex_special::inexact_special_value(
      "LegendreP",
      &[n_expr.clone(), m_expr.clone(), x_expr.clone()],
    ) {
      return Ok(v);
    }
    if matches!(m_expr, Expr::Integer(0)) {
      return legendre_p_ast(&[n_expr.clone(), x_expr.clone()]);
    }
    return Ok(call(
      "LegendreP",
      vec![n_expr.clone(), m_expr.clone(), x_expr.clone()],
    ));
  }

  let n = match n_expr {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    _ => unreachable!(),
  };

  let m = match m_expr {
    Expr::Integer(m) if *m >= 0 => *m as usize,
    _ => unreachable!(),
  };

  if m > n {
    return Ok(Expr::Integer(0));
  }

  // m == 0 case: just regular LegendreP
  if m == 0 {
    return legendre_p_ast(&[n_expr.clone(), x_expr.clone()]);
  }

  // Build P_n^m(x) = (-1)^m * (1 - x^2)^(m/2) * D^m[P_n(x), x]
  // For a compound x_expr (e.g. Cos[θ]) we substitute a fresh placeholder
  // so D[…, var] sees an Identifier, then substitute it back at the end.
  let (var_name, working_x, needs_back_sub) =
    if let Expr::Identifier(s) = x_expr {
      (s.clone(), x_expr.clone(), false)
    } else {
      // Numeric fallback only for an inexact machine number. An exact numeric
      // x (0, 1/2, Cos[Pi/2]) substitutes into the symbolic polynomial so the
      // result stays exact, matching wolframscript (LegendreP[1, 1, 0] = -1,
      // LegendreP[2, 1, 1/2] = -3 Sqrt[3]/4 — not floats).
      if expr_has_inexact_real(x_expr)
        && let Some(xf) = try_eval_to_f64(x_expr)
      {
        return Ok(Expr::Real(associated_legendre_eval_f64(
          n as i64, m as i64, xf,
        )));
      }
      let placeholder = "$LegendrePAssocDummy$".to_string();
      (placeholder.clone(), Expr::Identifier(placeholder), true)
    };

  // First compute P_n(working_x) symbolically
  let pn = legendre_p_ast(&[Expr::Integer(n as i128), working_x.clone()])?;

  // Differentiate m times w.r.t. var_name
  let mut deriv = pn;
  for _ in 0..m {
    let d_expr = call("D", vec![deriv, Expr::Identifier(var_name.clone())]);
    deriv = crate::evaluator::evaluate_expr_to_expr(&d_expr)?;
  }
  if needs_back_sub {
    deriv = crate::syntax::substitute_variable(&deriv, &var_name, x_expr);
    deriv = crate::evaluator::evaluate_expr_to_expr(&deriv)?;
  }
  // Wolfram presents the polynomial part content-free, e.g.
  // LegendreP[3, 1, x] = (-3*Sqrt[1 - x^2]*(-1 + 5*x^2))/2 rather than
  // keeping D's (-3 + 15*x^2)/2 derivative form.
  deriv = hoist_plus_integer_content(deriv)?;

  // Multiply by (-1)^m * (1 - x^2)^(m/2)
  let sign = if m % 2 == 0 { 1i128 } else { -1i128 };

  let factor = if m % 2 == 0 {
    // (1 - x^2)^(m/2) — integer power
    let half_m = m / 2;
    pow(
      minus2(Expr::Integer(1), pow2(x_expr.clone(), Expr::Integer(2))),
      Expr::Integer(half_m as i128),
    )
  } else {
    // (1 - x^2)^(m/2) with m odd → (1 - x^2)^((m-1)/2) * Sqrt[1 - x^2]
    let half_m = (m - 1) / 2;
    let sqrt_part = pow(
      minus2(Expr::Integer(1), pow2(x_expr.clone(), Expr::Integer(2))),
      call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
    );
    if half_m == 0 {
      sqrt_part
    } else {
      times2(
        pow(
          minus2(Expr::Integer(1), pow2(x_expr.clone(), Expr::Integer(2))),
          Expr::Integer(half_m as i128),
        ),
        sqrt_part,
      )
    }
  };

  // Build: sign * factor * deriv
  let result = times2(Expr::Integer(sign), times2(factor, deriv));

  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// Evaluate P_n(p/q) as a rational number using the recurrence
fn legendre_eval_rational(n: usize, x: (BigInt, BigInt)) -> (BigInt, BigInt) {
  // P_n has integer coefficients over 2^n, so at x = p/q the value
  // B_n = 2^n q^n P_n(p/q) is an integer, and the three-term recurrence
  // (m+1) P_{m+1} = (2m+1) x P_m - m P_{m-1} becomes
  //   B_{m+1} = (2 (2m+1) p B_m - 4 m q^2 B_{m-1}) / (m+1),
  // an exact division. Reducing a fraction at every step instead made the
  // whole computation cubic in n (LegendreP[10000, 1/2] took minutes).
  let (p, q) = x;
  if n == 0 {
    return (BigInt::from(1), BigInt::from(1));
  }
  if n == 1 {
    return (p, q);
  }
  let q2_4 = &q * &q * 4;
  let mut prev = BigInt::from(1); // B_0
  let mut curr = &p * 2; // B_1 = 2 p
  for m in 1..n {
    let next = (&curr * &p * (2 * (2 * m + 1)) - &prev * &q2_4 * m) / (m + 1);
    prev = curr;
    curr = next;
  }
  let den = (BigInt::from(1) << n) * num_traits::pow::pow(q, n);
  (curr, den)
}

/// Evaluate P_n(x) numerically using the recurrence
fn legendre_eval_f64(n: usize, x: f64) -> f64 {
  if n == 0 {
    return 1.0;
  }
  if n == 1 {
    return x;
  }

  let mut prev = 1.0;
  let mut curr = x;
  for m in 1..n {
    let next =
      ((2 * m + 1) as f64 * x * curr - m as f64 * prev) / (m + 1) as f64;
    prev = curr;
    curr = next;
  }
  curr
}

/// Compute the associated Legendre polynomial P_l^m(x) numerically.
/// Uses the recurrence relation starting from P_m^m and P_{m+1}^m.
fn associated_legendre_eval_f64(l: i64, m: i64, x: f64) -> f64 {
  let m_abs = m.unsigned_abs() as usize;
  let l = l as usize;

  if m_abs > l {
    return 0.0;
  }

  // Compute P_m^m(x) = (-1)^m * (2m-1)!! * (1-x^2)^(m/2)
  let sin_theta = (1.0 - x * x).max(0.0).sqrt();
  let mut pmm = 1.0;
  for i in 1..=m_abs {
    pmm *= -(2.0 * i as f64 - 1.0) * sin_theta;
  }

  if l == m_abs {
    if m < 0 {
      // P_l^{-m}(x) = (-1)^m * (l-m)!/(l+m)! * P_l^m(x)
      let sign = if m_abs.is_multiple_of(2) { 1.0 } else { -1.0 };
      let mut ratio = 1.0;
      for i in (l - m_abs + 1)..=(l + m_abs) {
        ratio *= i as f64;
      }
      return sign * pmm / ratio;
    }
    return pmm;
  }

  // Compute P_{m+1}^m(x) = x * (2m+1) * P_m^m(x)
  let mut pmm1 = x * (2.0 * m_abs as f64 + 1.0) * pmm;

  if l == m_abs + 1 {
    if m < 0 {
      let sign = if m_abs.is_multiple_of(2) { 1.0 } else { -1.0 };
      let mut ratio = 1.0;
      for i in (l - m_abs + 1)..=(l + m_abs) {
        ratio *= i as f64;
      }
      return sign * pmm1 / ratio;
    }
    return pmm1;
  }

  // Recurrence: (l-m)*P_l^m = x*(2l-1)*P_{l-1}^m - (l+m-1)*P_{l-2}^m
  let mut result = 0.0;
  for ll in (m_abs + 2)..=l {
    result = (x * (2.0 * ll as f64 - 1.0) * pmm1
      - (ll + m_abs - 1) as f64 * pmm)
      / (ll - m_abs) as f64;
    pmm = pmm1;
    pmm1 = result;
  }

  if m < 0 {
    let sign = if m_abs.is_multiple_of(2) { 1.0 } else { -1.0 };
    let mut ratio = 1.0;
    for i in (l - m_abs + 1)..=(l + m_abs) {
      ratio *= i as f64;
    }
    result * sign / ratio
  } else {
    result
  }
}

/// SphericalHarmonicY[l, m, theta, phi] - Spherical harmonic function
/// True when an expression carries an inexact (machine-precision) real, so a
/// closed-form special function should numericize. Exact arguments (integers,
/// rationals, Pi, …) stay symbolic to match wolframscript.
fn expr_has_inexact_real(e: &Expr) -> bool {
  match e {
    Expr::Real(_) => true,
    Expr::FunctionCall { args, .. } => args.iter().any(expr_has_inexact_real),
    Expr::BinaryOp { left, right, .. } => {
      expr_has_inexact_real(left) || expr_has_inexact_real(right)
    }
    Expr::UnaryOp { operand, .. } => expr_has_inexact_real(operand),
    _ => false,
  }
}

pub fn spherical_harmonic_y_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 4 {
    return Err(InterpreterError::EvaluationError(
      "SphericalHarmonicY expects exactly 4 arguments".into(),
    ));
  }

  // Try to get integer values for l and m
  let l_val = match &args[0] {
    Expr::Integer(n) => Some(*n),
    _ => None,
  };
  let m_val = match &args[1] {
    Expr::Integer(n) => Some(*n),
    _ => None,
  };

  let (Some(l), Some(m)) = (l_val, m_val) else {
    // Non-integer ℓ or m: route through the formula
    //   Y[ℓ, m, θ, φ] =
    //     Sqrt[(2ℓ+1)/(4π) · Γ(ℓ−m+1)/Γ(ℓ+m+1)]
    //     · LegendreP[ℓ, m, Cos[θ]] · E^(I m φ)
    // when all four arguments are real-valued floats.
    if let (Some(lf), Some(mf), Some(theta), Some(phi)) = (
      try_eval_to_f64(&args[0]),
      try_eval_to_f64(&args[1]),
      try_eval_to_f64(&args[2]),
      try_eval_to_f64(&args[3]),
    ) {
      let cos_theta = theta.cos();
      let leg_call = call(
        "LegendreP",
        vec![Expr::Real(lf), Expr::Real(mf), Expr::Real(cos_theta)],
      );
      let Ok(Expr::Real(leg_val)) =
        crate::evaluator::evaluate_expr_to_expr(&leg_call)
      else {
        return Ok(unevaluated("SphericalHarmonicY", args));
      };
      // Normalization: Sqrt[(2ℓ+1)/(4π) · Γ(ℓ−m+1)/Γ(ℓ+m+1)]
      let g_num_call = call1("Gamma", Expr::Real(lf - mf + 1.0));
      let g_den_call = call1("Gamma", Expr::Real(lf + mf + 1.0));
      let Ok(Expr::Real(g_num)) =
        crate::evaluator::evaluate_expr_to_expr(&g_num_call)
      else {
        return Ok(unevaluated("SphericalHarmonicY", args));
      };
      let Ok(Expr::Real(g_den)) =
        crate::evaluator::evaluate_expr_to_expr(&g_den_call)
      else {
        return Ok(unevaluated("SphericalHarmonicY", args));
      };
      let norm = ((2.0 * lf + 1.0) / (4.0 * std::f64::consts::PI) * g_num
        / g_den)
        .sqrt();
      let phase_re = (mf * phi).cos();
      let phase_im = (mf * phi).sin();
      let amplitude = norm * leg_val;
      let re = amplitude * phase_re;
      let im = amplitude * phase_im;
      if im.abs() < 1e-15 {
        return Ok(Expr::Real(re));
      }
      return Ok(build_complex_float_expr(re, im));
    }
    return Ok(unevaluated("SphericalHarmonicY", args));
  };

  // |m| > l → 0
  if m.unsigned_abs() > l.unsigned_abs() {
    return Ok(Expr::Integer(0));
  }

  // l < 0 → undefined, return unevaluated
  if l < 0 {
    return Ok(unevaluated("SphericalHarmonicY", args));
  }

  // Try numerical evaluation
  let theta_f = try_eval_to_f64(&args[2]);
  let phi_f = try_eval_to_f64(&args[3]);

  if let (Some(theta), Some(phi)) = (theta_f, phi_f) {
    let cos_theta = theta.cos();
    let m_abs = m.unsigned_abs() as usize;
    let l_u = l as usize;

    // Normalization factor: sqrt((2l+1)/(4π) * (l-m)!/(l+m)!) using the
    // *signed* order m — for m < 0 that ratio is (l+|m|)!/(l-|m|)!, the
    // reciprocal of what a |m|-based ratio would give, which is why the
    // factor below is multiplied in rather than divided by when m < 0.
    let mut fact_ratio = 1.0_f64;
    for i in (l_u - m_abs + 1)..=(l_u + m_abs) {
      fact_ratio *= i as f64;
    }
    let base = (2.0 * l as f64 + 1.0) / (4.0 * std::f64::consts::PI);
    let norm = if m < 0 {
      (base * fact_ratio).sqrt()
    } else {
      (base / fact_ratio).sqrt()
    };

    // Associated Legendre polynomial P_l^m(cos θ). Our P_l^m already
    // includes the Condon–Shortley (−1)^m phase, so no extra sign here.
    let plm = associated_legendre_eval_f64(l as i64, m as i64, cos_theta);

    // Y_l^m = norm * P_l^m(cos θ) * e^(imφ)
    let re = norm * plm * (m as f64 * phi).cos();
    let im = norm * plm * (m as f64 * phi).sin();

    if im.abs() < 1e-15 {
      return Ok(Expr::Real(re));
    }
    return Ok(build_complex_float_expr(re, im));
  }

  // Symbolic evaluation: build
  //   norm * P_l^m(Cos[θ]) * E^(I*m*φ)
  // where norm = Sqrt[(2l+1)/(4π) · (l-m)!/(l+m)!] using the *signed* order
  // m. The Condon-Shortley phase is already absorbed into P_l^m.
  let m_abs = m.unsigned_abs();
  // (l - |m|)! / (l + |m|)! as a Rational[1, prod] where prod runs from
  // (l - |m| + 1) to (l + |m|). For m < 0, (l-m)!/(l+m)! is the reciprocal
  // of this — (l+|m|)!/(l-|m|)! — so `prod` is multiplied in below instead
  // of dividing.
  // In big integers: the product passes i128 already for l + |m| around 34.
  let l_u = l.unsigned_abs() as i128;
  let m_u = m_abs as i128;
  let mut fact_ratio_den = BigInt::from(1);
  for i in (l_u - m_u + 1)..=(l_u + m_u) {
    fact_ratio_den *= i;
  }
  // norm = Sqrt[(2l+1) / (4 * Pi * fact_ratio_den)]
  //      = Sqrt[(2l+1) / (Pi * fact_ratio_den)] / 2
  // Pulling out the 4 factor matches Wolfram's canonical Sqrt-based form.
  let two_l_plus_1 = BigInt::from(2 * l_u + 1);
  let norm_inner = if m < 0 {
    bigint_to_expr(two_l_plus_1 * fact_ratio_den)
  } else {
    make_rational_expr(&two_l_plus_1, &fact_ratio_den)
  };
  // Sqrt[Rational[2l+1, fact_ratio_den] / Pi] = Sqrt[arg]
  let sqrt_arg =
    times(vec![norm_inner, pow(const_expr("Pi"), Expr::Integer(-1))]);
  let sqrt_part = pow(
    sqrt_arg,
    call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
  );
  let norm_expr = times(vec![
    call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
    sqrt_part,
  ]);
  let cos_theta = call1("Cos", args[2].clone());
  let plm_raw = associated_legendre_p_ast(
    &Expr::Integer(l),
    &Expr::Integer(m),
    &cos_theta,
  )?;
  // Rewrite Sqrt[1 - Cos[θ]^2] → Sin[θ] in the result so the symbolic
  // form matches wolframscript's canonical Sin/Cos expression.
  let plm = rewrite_sqrt_one_minus_cos_sq(&plm_raw, &args[2]);
  // E^(I*m*φ)
  let imp = if m == 0 {
    Expr::Integer(1)
  } else {
    pow(
      const_expr("E"),
      times(vec![id_expr("I"), Expr::Integer(m), args[3].clone()]),
    )
  };
  // The normalization is evaluated first so its radical is in canonical
  // form when the product folds the rational coefficients into it.
  let norm = crate::evaluator::evaluate_expr_to_expr(&norm_expr)?;
  let imp = crate::evaluator::evaluate_expr_to_expr(&imp)?;
  times_ast(&[norm, plm, imp])
}

/// Build the symbolic Legendre polynomial expression for P_n(x)
fn legendre_polynomial_symbolic(n: usize, x: &Expr) -> Expr {
  if n == 0 {
    return Expr::Integer(1);
  }
  if n == 1 {
    return x.clone();
  }

  // n! P_n has integer coefficients; divide out their common content with
  // n! to leave the numerator over the least common denominator.
  let (coeffs, den) = legendre_coefficients(n);
  let g = coeffs.iter().fold(den.clone(), |g, c| {
    crate::functions::math_ast::gcd_bigint(&g, c)
  });
  let int_coeffs: Vec<BigInt> = coeffs.iter().map(|c| c / &g).collect();
  let lcm = den / &g;
  let terms: Vec<Expr> = int_coeffs
    .iter()
    .enumerate()
    .filter(|(_, c)| !c.is_zero())
    .map(|(k, c)| {
      let c_expr = bigint_to_expr(c.clone());
      if k == 0 {
        return c_expr;
      }
      let x_power = if k == 1 {
        x.clone()
      } else {
        pow2(x.clone(), Expr::Integer(k as i128))
      };
      if c.is_one() {
        x_power
      } else {
        times2(c_expr, x_power)
      }
    })
    .collect();

  let numerator = if terms.len() == 1 {
    terms.into_iter().next().unwrap()
  } else {
    plus(terms)
  };

  if lcm.is_one() {
    numerator
  } else {
    div2(numerator, bigint_to_expr(lcm))
  }
}

/// Compute Legendre polynomial coefficients using the recurrence relation.
/// Returns coefficients [a_0, a_1, ..., a_n] as (numerator, denominator) pairs.
fn legendre_coefficients(n: usize) -> (Vec<BigInt>, BigInt) {
  // B_m = m! P_m has integer coefficients:
  // B_{m+1} = (2m+1) x B_m - m^2 B_{m-1}.
  let b = integer_three_term(n, vec![BigInt::from(0), BigInt::from(1)], |m| {
    (BigInt::from(2 * m + 1), BigInt::from(m * m))
  });
  (b, factorial_big_usize(n))
}

/// LegendreQ[n, x] / LegendreQ[n, m, x] - Legendre function of the second kind.
/// The 3-arg associated form uses the Ferrers identity
///   Q_ν^μ(z) = (π / (2 sin(μπ))) ·
///     (cos(μπ) · P_ν^μ(z) − Γ(ν+μ+1)/Γ(ν−μ+1) · P_ν^(−μ)(z))
/// extended to |z| > 1 via principal-branch logs in the P prefactor —
/// matching wolframscript's complex-valued result for real z > 1.
/// `LegendreQ[ν, x]` (`m` absent) or `LegendreQ[ν, m, x]` at its singular
/// points: `x = ±1` and, without `m`, a negative integer degree `ν` (where
/// every value is a pole). A half-integer `ν` makes `x = -1` finite,
/// `-π / (2 Sin[ν π])`.
fn legendre_q_singular(nu: &Expr, m: Option<&Expr>, x: &Expr) -> Option<Expr> {
  let complex_infinity = || Some(Expr::Identifier("ComplexInfinity".into()));
  let nu_f = try_eval_to_f64(nu)?;
  let integer_nu = nu_f == nu_f.floor();
  let numeric_m = m.is_none_or(|m| try_eval_to_f64(m).is_some());
  if m.is_none() && integer_nu && nu_f < 0.0 {
    return complex_infinity();
  }
  let x_f = try_eval_to_f64(x)?;
  if !numeric_m || x_f.abs() != 1.0 {
    return None;
  }
  if x_f == 1.0 || integer_nu {
    return complex_infinity();
  }
  // x = -1 with ν not an integer: finite only for a half-integer ν (and,
  // with an order, only for m = 0).
  if m.is_some_and(|m| !matches!(m, Expr::Integer(0))) {
    return None;
  }
  let half_integer = (2.0 * nu_f) == (2.0 * nu_f).floor();
  if !half_integer {
    return complex_infinity();
  }
  // Sin[ν π] = (-1)^k for ν = k + 1/2.
  let k = (nu_f - 0.5).round() as i64;
  let sign = if k.rem_euclid(2) == 0 { -1 } else { 1 };
  let inexact = [nu, x]
    .iter()
    .any(|e| matches!(e, Expr::Real(_) | Expr::BigFloat(_, _)));
  Some(if inexact {
    Expr::Real(sign as f64 * std::f64::consts::FRAC_PI_2)
  } else {
    times(vec![
      crate::functions::math_ast::make_rational(sign as i128, 2),
      Expr::Identifier("Pi".into()),
    ])
  })
}

pub fn legendre_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 3 {
    if matches!(&args[1], Expr::Integer(0)) {
      return legendre_q_ast(&[args[0].clone(), args[2].clone()]);
    }
    if let Some(r) = legendre_q_singular(&args[0], Some(&args[1]), &args[2]) {
      return crate::evaluator::evaluate_expr_to_expr(&r);
    }
    return Ok(
      legendre_q_associated_ast(&args[0], &args[1], &args[2])?
        .unwrap_or_else(|| unevaluated("LegendreQ", args)),
    );
  }
  if args.len() == 2
    && let Some(r) = legendre_q_singular(&args[0], None, &args[1])
  {
    return crate::evaluator::evaluate_expr_to_expr(&r);
  }
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LegendreQ expects 2 or 3 arguments".into(),
    ));
  }

  let n = match &args[0] {
    // Degrees past 10^7 are not run through the three-term recurrence.
    Expr::Real(f) if f.abs() > 1.0e7 => {
      return Ok(unevaluated("LegendreQ", args));
    }
    Expr::Integer(n) if *n >= 0 => Some(*n as usize),
    Expr::Real(f) if *f >= 0.0 && *f == f.floor() => Some(*f as usize),
    _ => None,
  };

  let Some(n) = n else {
    // Complex/inexact path for non-integer ν, |z| > 1: wolframscript's
    // type-2 LegendreQ
    //   Q_ν(z) = Q_real(z) − (i π/2) · P_ν(z)
    // with
    //   Q_real(z) = √π/2 · Γ(ν+1) / (2^ν · Γ(ν+3/2) · z^(ν+1))
    //               · 2F1((ν+1)/2, (ν+2)/2, ν+3/2, 1/z²)
    // and P_ν via the standard Legendre P. Only fires when at least one
    // of ν / z is inexact and |z| > 1 (so the 2F1 series converges).
    let any_inexact = args.iter().any(|a| {
      matches!(a, Expr::Real(_) | Expr::BigFloat(_, _))
        || try_extract_complex_float(a).is_some_and(|(_, im)| im != 0.0)
    });
    if any_inexact
      && let (Some(nc), Some(zc)) = (
        try_extract_complex_float(&args[0]),
        try_extract_complex_float(&args[1]),
      )
      && (zc.0 * zc.0 + zc.1 * zc.1) > 1.0
    {
      let (re, im) = legendre_q_complex(nc, zc);
      return Ok(build_complex_float_expr(re, im));
    }
    // Real z with |z| < 1 and non-integer ν: type-2 LegendreQ on the cut.
    //   Q_ν(z) = (π / (2 sin(νπ))) · [P_ν(z) cos(νπ) − P_ν(−z)]
    // with P_ν(z) = 2F1(-ν, ν+1; 1; (1-z)/2). The formula is singular at
    // integer ν, but the integer-ν path is already handled above.
    if any_inexact
      && let (Some(nu), Some(xf)) =
        (try_eval_to_f64(&args[0]), try_eval_to_f64(&args[1]))
      && xf.abs() < 1.0
    {
      let pi = std::f64::consts::PI;
      let sin_nu_pi = (nu * pi).sin();
      if sin_nu_pi.abs() > 1e-12 {
        let cos_nu_pi = (nu * pi).cos();
        let p_z = hypergeometric2f1(-nu, nu + 1.0, 1.0, (1.0 - xf) / 2.0);
        let p_negz =
          hypergeometric2f1(-nu, nu + 1.0, 1.0, f64::midpoint(1.0, xf));
        let q = pi / (2.0 * sin_nu_pi) * (p_z * cos_nu_pi - p_negz);
        return Ok(Expr::Real(q));
      }
    }
    return Ok(unevaluated("LegendreQ", args));
  };

  // Numeric evaluation: the recurrence is stable on -1 < x < 1.
  if let Some(x_f) = expr_to_f64(&args[1])
    && x_f.abs() < 1.0
    && (matches!(&args[1], Expr::Real(_)) || matches!(&args[0], Expr::Real(_)))
  {
    return Ok(Expr::Real(legendre_q_eval_f64(n, x_f)));
  }
  if let Some(v) =
    super::complex_special::inexact_special_value("LegendreQ", args)
  {
    return Ok(v);
  }

  // Closed-form expansion for integer n ≥ 0 and non-Real x:
  //   Q_n(x) = LegendreP[n, x] · (Log[1+x] − Log[1−x])/2 − W_{n−1}(x)
  // with W_{n−1}(x) = Σ_{k=1..n} P_{k−1}(x) · P_{n−k}(x) / k.
  // Matches wolframscript's natural symbolic form (modulo Times factor
  // ordering); collapses to the rational-function form at rational x.
  legendre_q_symbolic_ast(n, &args[1])
}

fn legendre_q_symbolic_ast(
  n: usize,
  x: &Expr,
) -> Result<Expr, InterpreterError> {
  // Q_0(x) = -Log[1-x]/2 + Log[1+x]/2
  let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
  let neg_half = call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]);
  let log_1mx = call1("Log", plus(vec![Expr::Integer(1), neg(x.clone())]));
  let log_1px = call1("Log", plus(vec![Expr::Integer(1), x.clone()]));
  let q0 = plus(vec![
    times(vec![neg_half, log_1mx]),
    times(vec![half, log_1px]),
  ]);

  if n == 0 {
    return crate::evaluator::evaluate_expr_to_expr(&q0);
  }

  // LegendreP[n, x] (Woxi already returns the polynomial for symbolic x).
  let p_n = crate::evaluator::evaluate_expr_to_expr(&call(
    "LegendreP",
    vec![Expr::Integer(n as i128), x.clone()],
  ))?;

  // W_{n-1}(x) = Σ_{k=1..n} P_{k-1}(x) · P_{n-k}(x) / k
  let mut w_terms = Vec::with_capacity(n);
  for k in 1..=n {
    let p_k_minus_1 = crate::evaluator::evaluate_expr_to_expr(&call(
      "LegendreP",
      vec![Expr::Integer((k - 1) as i128), x.clone()],
    ))?;
    let p_n_minus_k = crate::evaluator::evaluate_expr_to_expr(&call(
      "LegendreP",
      vec![Expr::Integer((n - k) as i128), x.clone()],
    ))?;
    let one_over_k =
      call("Rational", vec![Expr::Integer(1), Expr::Integer(k as i128)]);
    w_terms.push(times(vec![one_over_k, p_k_minus_1, p_n_minus_k]));
  }
  let w = plus(w_terms);

  let result = plus(vec![neg(w), times(vec![p_n, q0])]);
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// `LegendreP[n, m, a, z]` or `LegendreQ[n, m, a, z]`, where the type `a`
/// (1, 2 or 3) picks the branch cuts. Type 1 is the default, and type 2 has
/// the same values.
pub fn legendre_typed_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let [n, m, kind, z] = args else {
    return Ok(unevaluated(name, args));
  };
  let default_type = |args: &[Expr]| {
    if name == "LegendreP" {
      legendre_p_ast(args)
    } else {
      legendre_q_ast(args)
    }
  };
  let no_order = matches!(m, Expr::Integer(0));
  let inexact = [n, m, z].into_iter().any(contains_inexact_real);
  match kind {
    Expr::Integer(1) => default_type(&[n.clone(), m.clone(), z.clone()]),
    Expr::Integer(2) if no_order || inexact => {
      default_type(&[n.clone(), m.clone(), z.clone()])
    }
    // The type only matters to the prefactor of P, which is 1 here.
    Expr::Integer(3) if no_order && name == "LegendreP" => {
      default_type(&[n.clone(), z.clone()])
    }
    Expr::Integer(3) => Ok(
      super::complex_special::inexact_special_value(name, args)
        .unwrap_or_else(|| unevaluated(name, args)),
    ),
    _ => Ok(unevaluated(name, args)),
  }
}

/// `LegendreQ[n, m, x]` with an order. An inexact argument gives a number;
/// integer degrees and orders otherwise give the closed form. `None` leaves
/// the call as it is.
fn legendre_q_associated_ast(
  n_expr: &Expr,
  m_expr: &Expr,
  z_expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  // Gamma[n + m + 1] has a pole.
  if let (Some((n, n_im)), Some((m, m_im))) = (
    try_extract_complex_float(n_expr),
    try_extract_complex_float(m_expr),
  ) && n_im + m_im == 0.0
    && n + m < 0.0
    && (n + m).fract() == 0.0
  {
    return Ok(Some(Expr::Identifier("ComplexInfinity".into())));
  }
  if let Some(v) = super::complex_special::inexact_special_value(
    "LegendreQ",
    &[n_expr.clone(), m_expr.clone(), z_expr.clone()],
  ) {
    return Ok(Some(v));
  }
  let (Expr::Integer(n), Expr::Integer(m)) = (n_expr, m_expr) else {
    return Ok(None);
  };
  let (Ok(n), Ok(order)) =
    (usize::try_from(*n), usize::try_from(m.unsigned_abs()))
  else {
    return Ok(None);
  };
  let terms = legendre_q_derivative_terms(n, order, z_expr);
  if *m > 0 {
    return crate::evaluator::evaluate_expr_to_expr(&plus(terms)).map(Some);
  }
  // Q[n, -m] = (-1)^m (n - m)!/(n + m)! Q[n, m], for m <= n here.
  let ratio: BigInt = (n - order + 1..=n + order).map(BigInt::from).product();
  let terms = if order % 2 == 1 {
    terms.into_iter().map(neg).collect()
  } else {
    terms
  };
  let sum = crate::evaluator::evaluate_expr_to_expr(&plus(terms))?;
  crate::evaluator::evaluate_expr_to_expr(&times2(
    make_rational_expr(&BigInt::from(1), &ratio),
    sum,
  ))
  .map(Some)
}

/// A polynomial by its coefficients, the constant one first.
type IntegerPolynomial = Vec<BigInt>;

fn poly_derivative(p: &IntegerPolynomial) -> IntegerPolynomial {
  p.iter()
    .enumerate()
    .skip(1)
    .map(|(k, c)| c * BigInt::from(k))
    .collect()
}

fn poly_product(
  a: &IntegerPolynomial,
  b: &IntegerPolynomial,
) -> IntegerPolynomial {
  if a.is_empty() || b.is_empty() {
    return Vec::new();
  }
  let mut out = vec![BigInt::from(0); a.len() + b.len() - 1];
  for (i, x) in a.iter().enumerate() {
    for (j, y) in b.iter().enumerate() {
      out[i + j] += x * y;
    }
  }
  out
}

/// `a + scale b`.
fn poly_add_scaled(
  a: &mut IntegerPolynomial,
  scale: &BigInt,
  b: &IntegerPolynomial,
) {
  if a.len() < b.len() {
    a.resize(b.len(), BigInt::from(0));
  }
  for (x, y) in a.iter_mut().zip(b) {
    *x += scale * y;
  }
}

/// `y_n` of `y_(k+1) = (2k + 1) x y_k - k^2 y_(k-1)` from `y_0` and `y_1`.
fn legendre_recurrence(
  y0: IntegerPolynomial,
  y1: IntegerPolynomial,
  n: usize,
) -> IntegerPolynomial {
  let (mut previous, mut current) = (y0, y1);
  for k in 0..n {
    let mut next = Vec::new();
    if k + 1 < n {
      let k = BigInt::from(k + 1);
      let slope = vec![BigInt::from(0), &k * 2 + 1];
      next = poly_product(&slope, &current);
      poly_add_scaled(&mut next, &-(&k * &k), &previous);
    }
    previous = std::mem::replace(&mut current, next);
  }
  previous
}

/// `sign p(x)/den` as a rational factor and the terms of a polynomial whose
/// coefficients have no common divisor.
fn primitive_terms(
  p: &IntegerPolynomial,
  sign: i64,
  den: &BigInt,
  x: &Expr,
) -> (Expr, Vec<Expr>) {
  let content = p
    .iter()
    .fold(BigInt::from(0), |g, c| gcd_bigint(&g, c))
    .max(BigInt::from(1));
  let terms = p
    .iter()
    .enumerate()
    .filter(|(_, c)| **c != BigInt::from(0))
    .map(|(k, c)| {
      let coefficient = bigint_to_expr(c / &content);
      if k == 0 {
        // Not `x^0`, which is Indeterminate at x = 0.
        coefficient
      } else {
        times2(coefficient, pow(x.clone(), Expr::Integer(k as i128)))
      }
    })
    .collect();
  (make_rational_expr(&(content * sign), den), terms)
}

/// The terms of
/// `LegendreQ[n, m, x] = (-1)^m (1 - x^2)^(m/2) D[LegendreQ[n, x], {x, m}]`
/// for `m > 0`: a rational function and, unless `m > n`, one times
/// `L = Log[1 + x]/2 - Log[1 - x]/2`.
///
/// `Q_n = P_n L - W_n`, where `n! P_n` and `n! W_n` have integer
/// coefficients and follow the recurrence
/// `y_(k+1) = (2k + 1) x y_k - k^2 y_(k-1)`, and the derivatives of `L` are
/// `T_j/(1 - x^2)^j` with `T_1 = 1`,
/// `T_(j+1) = (1 - x^2) T_j' + 2 j x T_j`.
fn legendre_q_derivative_terms(n: usize, m: usize, x: &Expr) -> Vec<Expr> {
  let int = |k: i64| BigInt::from(k);
  let p = legendre_recurrence(vec![int(1)], vec![int(0), int(1)], n);
  let w = legendre_recurrence(Vec::new(), vec![int(1)], n);
  let one_minus_square = vec![int(1), int(0), int(-1)];
  let mut p_derivatives = vec![p];
  let mut w_derivative = w;
  for k in 0..m {
    p_derivatives.push(poly_derivative(&p_derivatives[k]));
    w_derivative = poly_derivative(&w_derivative);
  }
  // The rational part's numerator over n! (1 - x^2)^m.
  let mut powers = vec![vec![int(1)]];
  for k in 0..m {
    powers.push(poly_product(&powers[k], &one_minus_square));
  }
  let mut numerator = Vec::new();
  poly_add_scaled(
    &mut numerator,
    &int(-1),
    &poly_product(&w_derivative, &powers[m]),
  );
  let mut t = vec![int(1)];
  let mut binomial = int(1);
  for j in 1..=m {
    binomial = binomial * BigInt::from(m - j + 1) / BigInt::from(j);
    let term =
      poly_product(&poly_product(&p_derivatives[m - j], &t), &powers[m - j]);
    poly_add_scaled(&mut numerator, &binomial, &term);
    let mut following = poly_product(&poly_derivative(&t), &one_minus_square);
    let slope = vec![int(0), int(2 * j as i64)];
    poly_add_scaled(&mut following, &int(1), &poly_product(&slope, &t));
    t = following;
  }
  let factorial: BigInt = (1..=n).map(BigInt::from).product();
  let sign = |k: usize| if k.is_multiple_of(2) { 1 } else { -1 };
  let square = || pow2(x.clone(), Expr::Integer(2));
  let below = || minus2(Expr::Integer(1), square());
  let above = |k: usize| {
    pow(
      plus(vec![Expr::Integer(-1), square()]),
      Expr::Integer(-(k as i128)),
    )
  };
  let half_power = |k: usize| pow(below(), make_rational(k as i128, 2));
  if m > n {
    // The powers of 1 - x^2 cancel; for an odd order the root stays with
    // each term.
    let power = m.div_ceil(2);
    let (scale, terms) =
      primitive_terms(&numerator, sign(m + power), &factorial, x);
    if m == 1 {
      // Sqrt[1 - x^2]/(x^2 - 1) is -1/Sqrt[1 - x^2].
      let root = pow(below(), make_rational(-1, 2));
      return vec![times(vec![Expr::Integer(-1), scale, plus(terms), root])];
    }
    let terms = if m % 2 == 1 {
      terms
        .into_iter()
        .map(|t| times2(t, half_power(1)))
        .collect()
    } else {
      terms
    };
    return vec![times(vec![scale, plus(terms), above(power)])];
  }
  // (-1)^m/(1 - x^2)^m = 1/(x^2 - 1)^m.
  let (scale, terms) = primitive_terms(&numerator, 1, &factorial, x);
  let rational = times(vec![scale, half_power(m), plus(terms), above(m)]);
  let (scale, terms) =
    primitive_terms(&p_derivatives[m], sign(m), &factorial, x);
  // A bare factor -1 goes into the sum of the logarithms.
  let (scale, flip) = match scale {
    Expr::Integer(-1) if terms.len() == 1 && m == n => (Expr::Integer(1), -1),
    scale => (scale, 1),
  };
  let half_log =
    |k: i128, e: Expr| times2(make_rational(k * flip, 2), call1("Log", e));
  let logarithm = plus(vec![
    half_log(-1, minus2(Expr::Integer(1), x.clone())),
    half_log(1, plus2(Expr::Integer(1), x.clone())),
  ]);
  vec![
    rational,
    times(vec![scale, half_power(m), plus(terms), logarithm]),
  ]
}

/// Type-2 LegendreQ_ν(z) for complex/inexact ν and |z| > 1.
/// `Q_ν(z) = Q_real(z) − (i π/2) · P_ν(z)` where
/// `Q_real(z) = √π/2 · Γ(ν+1) / (2^ν · Γ(ν+3/2) · z^(ν+1)) · 2F1(…)`.
fn legendre_q_complex(n: (f64, f64), z: (f64, f64)) -> (f64, f64) {
  let cmul = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    (ar * br - ai * bi, ar * bi + ai * br)
  };
  let cdiv = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    let d = br * br + bi * bi;
    ((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
  };
  let clog = |(r, i): (f64, f64)| {
    let im = if i == 0.0 { 0.0 } else { i };
    ((r * r + im * im).sqrt().ln(), im.atan2(r))
  };
  let cexp = |(r, i): (f64, f64)| {
    let mag = r.exp();
    (mag * i.cos(), mag * i.sin())
  };
  let cpow = |b: (f64, f64), e: (f64, f64)| cexp(cmul(e, clog(b)));

  let n_plus_one = (n.0 + 1.0, n.1);
  let n_plus_three_half = (n.0 + 1.5, n.1);
  let two_pow_n = cpow((2.0, 0.0), n);
  let z_pow_neg = cpow(z, (-n.0 - 1.0, -n.1));
  let prefactor = cmul(
    cdiv(
      gamma_complex(n_plus_one.0, n_plus_one.1),
      cmul(
        two_pow_n,
        gamma_complex(n_plus_three_half.0, n_plus_three_half.1),
      ),
    ),
    z_pow_neg,
  );
  let sqrt_pi_half = (std::f64::consts::PI.sqrt() / 2.0, 0.0);
  let prefactor = cmul(sqrt_pi_half, prefactor);

  let inv_z_sq = cdiv((1.0, 0.0), cmul(z, z));
  let f = hypergeometric_2f1_complex(
    (f64::midpoint(n.0, 1.0), n.1 / 2.0),
    (f64::midpoint(n.0, 2.0), n.1 / 2.0),
    n_plus_three_half,
    inv_z_sq,
  );
  let q_real = cmul(prefactor, f);

  // Subtract (iπ/2) · P_ν(z). Reuse the existing Legendre P numeric path
  // by reconstructing the call — works for the non-integer-ν branch we
  // care about here.
  let p_val = legendre_p_value_complex(n, z);
  let i_pi_half = (0.0, std::f64::consts::PI / 2.0);
  let subtract = cmul(i_pi_half, p_val);
  (q_real.0 - subtract.0, q_real.1 - subtract.1)
}

/// Compute LegendreP[ν, z] for complex ν, z via the hypergeometric form
/// `P_ν(z) = 2F1(−ν, ν+1, 1, (1−z)/2)`. Used by `legendre_q_complex` so
/// the type-2 Q definition stays self-contained.
fn legendre_p_value_complex(n: (f64, f64), z: (f64, f64)) -> (f64, f64) {
  let neg_n = (-n.0, -n.1);
  let n_plus_one = (n.0 + 1.0, n.1);
  let half_one_minus_z = (0.5 - 0.5 * z.0, -0.5 * z.1);
  hypergeometric_2f1_complex(neg_n, n_plus_one, (1.0, 0.0), half_one_minus_z)
}

/// Evaluate Q_n(x) numerically using recurrence
/// Q_0(x) = (1/2)*ln((1+x)/(1-x)), Q_1(x) = x*Q_0(x) - 1
/// (n+1)*Q_{n+1}(x) = (2n+1)*x*Q_n(x) - n*Q_{n-1}(x)
fn legendre_q_eval_f64(n: usize, x: f64) -> f64 {
  let q0 = 0.5 * ((1.0 + x) / (1.0 - x)).ln();
  if n == 0 {
    return q0;
  }
  let q1 = x * q0 - 1.0;
  if n == 1 {
    return q1;
  }

  let mut prev = q0;
  let mut curr = q1;
  for m in 1..n {
    let mf = m as f64;
    let next = ((2.0 * mf + 1.0) * x * curr - mf * prev) / (mf + 1.0);
    prev = curr;
    curr = next;
  }
  curr
}

/// Closed-form numeric evaluation of ChebyshevT/U for non-integer or complex
/// order n via the identities:
///   T_n(x) = Cos[n * ArcCos[x]]
///   U_n(x) = Sin[(n+1) * ArcCos[x]] / Sqrt[1 - x^2]
///
/// `kind` is "T" or "U". Returns Some(result) only when at least one of n
/// and x carries a Real literal (so the result evaluates numerically).
/// Delegates to Woxi's evaluator for Cos/Sin/ArcCos so the floating-point
/// precision matches the rest of the system.
fn chebyshev_general_numeric(
  kind: &str,
  n_expr: &Expr,
  x_expr: &Expr,
) -> Option<Expr> {
  fn has_real_literal(e: &Expr) -> bool {
    match e {
      Expr::Real(_) | Expr::BigFloat(_, _) => true,
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        args.iter().any(has_real_literal)
      }
      Expr::BinaryOp { left, right, .. } => {
        has_real_literal(left) || has_real_literal(right)
      }
      Expr::UnaryOp { operand, .. } => has_real_literal(operand),
      _ => false,
    }
  }
  if !has_real_literal(n_expr) && !has_real_literal(x_expr) {
    return None;
  }
  let acos_x = call1("ArcCos", x_expr.clone());
  let order = match kind {
    "T" => n_expr.clone(),
    "U" => plus2(n_expr.clone(), Expr::Integer(1)),
    _ => return None,
  };
  let arg = times2(order, acos_x);
  let trig = call1(
    match kind {
      "T" => "Cos",
      "U" => "Sin",
      _ => return None,
    },
    arg,
  );
  let final_expr = match kind {
    "T" => trig,
    "U" => {
      // Divide by Sqrt[1 - x^2]
      let denom = call1(
        "Sqrt",
        minus2(Expr::Integer(1), pow2(x_expr.clone(), Expr::Integer(2))),
      );
      div2(trig, denom)
    }
    _ => return None,
  };
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&final_expr).ok()?;
  // Distribute the leading scalar so the U-form result is a single
  // a + b*I expression rather than `c * (a + b*I)`.
  Some(
    crate::evaluator::evaluate_function_call_ast(
      "Expand",
      std::slice::from_ref(&evaluated),
    )
    .unwrap_or(evaluated),
  )
}

/// Exact (non-numeric) closed form of `ChebyshevT`/`ChebyshevU` for a
/// non-integer rational order, via the same identities as
/// [`chebyshev_general_numeric`] but kept symbolic. wolframscript performs this
/// rewrite for a half-integer order at any `x` (`ChebyshevT[1/2, x]` →
/// `Cos[ArcCos[x]/2]`), and for any other non-integer order only when `x` is
/// numeric (`ChebyshevT[1/3, 1/2]` → `Cos[Pi/9]`). The U-form uses the factored
/// denominator `Sqrt[1-x] Sqrt[1+x]` that wolframscript displays, and
/// `ChebyshevU[n, 1]` is the removable-singularity value `n + 1`.
fn chebyshev_general_exact(
  kind: &str,
  n_expr: &Expr,
  x_expr: &Expr,
) -> Option<Expr> {
  // n must be a non-integer rational p/q (q > 1) or an exact complex
  // number, which rewrites for a numeric x only (q = 0 below).
  let q = match n_expr {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(_), Expr::Integer(q)) if *q > 1 => *q,
        _ => return None,
      }
    }
    _ if crate::functions::predicate_ast::is_complex_number(n_expr)
      && !crate::syntax::contains_inexact(n_expr) =>
    {
      0
    }
    _ => return None,
  };
  // A half-integer order rewrites for any x; other orders only for numeric x.
  if q != 2 && !crate::functions::predicate_ast::is_numeric_q(x_expr) {
    return None;
  }
  // ChebyshevU[n, 1] = n + 1 (the Sin/Sqrt form is 0/0 there).
  if kind == "U" && matches!(x_expr, Expr::Integer(1)) {
    return crate::evaluator::evaluate_expr_to_expr(&plus2(
      n_expr.clone(),
      Expr::Integer(1),
    ))
    .ok();
  }
  let acos_x = call1("ArcCos", x_expr.clone());
  let order = match kind {
    "T" => n_expr.clone(),
    "U" => plus2(n_expr.clone(), Expr::Integer(1)),
    _ => return None,
  };
  let arg = times2(order, acos_x);
  let trig = call1(if kind == "T" { "Cos" } else { "Sin" }, arg);
  let final_expr = if kind == "T" {
    trig
  } else {
    // Sin[(n+1) ArcCos[x]] / (Sqrt[1 - x] Sqrt[1 + x]).
    let sqrt = |e: Expr| call1("Sqrt", e);
    let denom = times2(
      sqrt(minus2(Expr::Integer(1), x_expr.clone())),
      sqrt(plus2(Expr::Integer(1), x_expr.clone())),
    );
    div2(trig, denom)
  };
  crate::evaluator::evaluate_expr_to_expr(&final_expr).ok()
}

/// `ChebyshevT[n, 0]` and `ChebyshevU[n, 0]` for a symbolic order: both are
/// `Cos[n Pi/2]` (`T_n(0) = cos(n π/2)`, `U_n(0) = sin((n+1) π/2)`).
fn chebyshev_at_zero(
  n: &Expr,
  x: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if !matches!(x, Expr::Integer(0))
    || crate::functions::predicate_ast::is_numeric_q(n)
  {
    return None;
  }
  let arg = times(vec![n.clone(), id_expr("Pi"), make_rational(1, 2)]);
  Some(crate::evaluator::evaluate_expr_to_expr(&call1("Cos", arg)))
}

/// ChebyshevT[n, x] - Chebyshev polynomial of the first kind
pub fn chebyshev_t_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ChebyshevT expects exactly 2 arguments".into(),
    ));
  }

  let n = if let Expr::Integer(n) = &args[0] {
    n.unsigned_abs() as usize
  } else {
    // Complex (or non-integer) order with a numeric x: use the closed
    // form T_n(x) = Cos[n * ArcCos[x]] so wolframscript-style numeric
    // results work, e.g. ChebyshevT[1 - I, 0.5].
    if let Some(result) = chebyshev_general_numeric("T", &args[0], &args[1]) {
      return Ok(result);
    }
    // Exact non-integer order: rewrite to Cos[n ArcCos[x]] like wolframscript.
    if let Some(result) = chebyshev_general_exact("T", &args[0], &args[1]) {
      return Ok(result);
    }
    if let Some(result) = chebyshev_at_zero(&args[0], &args[1]) {
      return result;
    }
    return Ok(unevaluated("ChebyshevT", args));
  };

  match &args[1] {
    Expr::Integer(x) => {
      let (num, den) =
        chebyshev_t_eval_rational(n, (BigInt::from(*x), BigInt::from(1)));
      Ok(make_rational_expr(&num, &den))
    }
    Expr::FunctionCall {
      name,
      args: rat_args,
    } if name == "Rational" && rat_args.len() == 2 => {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&rat_args[0], &rat_args[1])
      {
        let (num, den) =
          chebyshev_t_eval_rational(n, (BigInt::from(*p), BigInt::from(*q)));
        Ok(make_rational_expr(&num, &den))
      } else {
        Ok(unevaluated("ChebyshevT", args))
      }
    }
    Expr::Real(f) => Ok(Expr::Real(chebyshev_t_eval_f64(n, *f))),
    _ => {
      // Symbolic: build the polynomial expression
      let expr = chebyshev_t_polynomial_symbolic(n, &args[1]);
      crate::evaluator::evaluate_expr_to_expr(&expr)
    }
  }
}

/// Evaluate T_n(p/q) as a rational number using the recurrence
/// T_0(x) = 1, T_1(x) = x, T_{n+1}(x) = 2x*T_n(x) - T_{n-1}(x)
/// BigInt version: the i128 recurrence silently substituted 0
/// on overflow (`checked_mul(...).unwrap_or(0)`), corrupting e.g.
/// ChebyshevT[20, 100] (whose value ≈ 5×10^45 exceeds i128). This
/// computes the exact rational T_n(p/q) with no overflow.
fn chebyshev_t_eval_rational(
  n: usize,
  x: (BigInt, BigInt),
) -> (BigInt, BigInt) {
  let p1 = x.0.clone();
  let value =
    integer_three_term_at(n, p1, |_| (BigInt::from(2), BigInt::from(1)), &x);
  (value, num_traits::pow::pow(x.1, n))
}

/// Evaluate T_n(x) numerically
fn chebyshev_t_eval_f64(n: usize, x: f64) -> f64 {
  if n == 0 {
    return 1.0;
  }
  if n == 1 {
    return x;
  }

  let mut tm1 = 1.0;
  let mut t = x;
  for _ in 2..=n {
    let tnew = 2.0 * x * t - tm1;
    tm1 = t;
    t = tnew;
  }
  t
}

/// Build symbolic Chebyshev polynomial T_n(x)
/// T_n has coefficients that can be computed via recurrence
fn chebyshev_t_polynomial_symbolic(n: usize, x: &Expr) -> Expr {
  // Compute coefficients: T_n(x) = Σ c_k x^k
  let coeffs = chebyshev_t_coefficients(n);
  let mut terms = integer_coefficient_terms(&coeffs, x);

  if terms.is_empty() {
    return Expr::Integer(0);
  }
  if terms.len() == 1 {
    return terms.pop().unwrap();
  }

  // Build sum from left to right using Plus
  let mut result = terms[0].clone();
  for t in terms.iter().skip(1) {
    result = plus2(result, t.clone());
  }
  result
}

/// Compute Chebyshev T coefficients as (numerator, denominator) pairs
/// T_n(x) = Σ c_k x^k where all c_k are integers (denom = 1)
fn chebyshev_t_coefficients(n: usize) -> Vec<BigInt> {
  // T_{k+1} = 2x T_k - T_{k-1}
  integer_three_term(n, vec![BigInt::from(0), BigInt::from(1)], |_| {
    (BigInt::from(2), BigInt::from(1))
  })
}

/// ChebyshevU[n, x] - Chebyshev polynomial of the second kind
pub fn chebyshev_u_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "ChebyshevU expects exactly 2 arguments".into(),
    ));
  }

  // Negative-index reflection: U_{-1}(x) = 0 and U_{-n}(x) = -U_{n-2}(x)
  // for n >= 2. Reduce to a non-negative order and negate.
  if let Expr::Integer(m) = &args[0]
    && *m < 0
  {
    if *m == -1 {
      return Ok(Expr::Integer(0));
    }
    let pos = chebyshev_u_ast(&[Expr::Integer(-*m - 2), args[1].clone()])?;
    // Expand so the leading -1 distributes over a polynomial result
    // (e.g. -U_2(x) = -(-1 + 4 x^2) becomes 1 - 4 x^2).
    let negated = neg(pos);
    return crate::evaluator::evaluate_function_call_ast("Expand", &[negated]);
  }

  let n = match &args[0] {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    _ => {
      // Complex (or non-integer) order with a numeric x: use the closed
      // form U_n(x) = Sin[(n+1) * ArcCos[x]] / Sqrt[1 - x^2].
      if let Some(result) = chebyshev_general_numeric("U", &args[0], &args[1]) {
        return Ok(result);
      }
      // Exact non-integer order: rewrite to the Sin/Sqrt closed form.
      if let Some(result) = chebyshev_general_exact("U", &args[0], &args[1]) {
        return Ok(result);
      }
      if let Some(result) = chebyshev_at_zero(&args[0], &args[1]) {
        return result;
      }
      return Ok(unevaluated("ChebyshevU", args));
    }
  };

  match &args[1] {
    Expr::Integer(x) => {
      let (num, den) =
        chebyshev_u_eval_rational(n, (BigInt::from(*x), BigInt::from(1)));
      Ok(make_rational_expr(&num, &den))
    }
    Expr::FunctionCall {
      name,
      args: rat_args,
    } if name == "Rational" && rat_args.len() == 2 => {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&rat_args[0], &rat_args[1])
      {
        let (num, den) =
          chebyshev_u_eval_rational(n, (BigInt::from(*p), BigInt::from(*q)));
        Ok(make_rational_expr(&num, &den))
      } else {
        Ok(unevaluated("ChebyshevU", args))
      }
    }
    Expr::Real(f) => Ok(Expr::Real(chebyshev_u_eval_f64(n, *f))),
    _ => {
      let expr = chebyshev_u_polynomial_symbolic(n, &args[1]);
      crate::evaluator::evaluate_expr_to_expr(&expr)
    }
  }
}

/// Evaluate U_n(p/q) as a rational number
/// U_0(x) = 1, U_1(x) = 2x, U_{n+1}(x) = 2x*U_n(x) - U_{n-1}(x)
/// BigInt version: see [`chebyshev_u_eval_rational`]
/// — same i128 overflow-to-0 corruption).
fn chebyshev_u_eval_rational(
  n: usize,
  x: (BigInt, BigInt),
) -> (BigInt, BigInt) {
  let p1 = &x.0 * 2;
  let value =
    integer_three_term_at(n, p1, |_| (BigInt::from(2), BigInt::from(1)), &x);
  (value, num_traits::pow::pow(x.1, n))
}

/// Evaluate U_n(x) numerically
fn chebyshev_u_eval_f64(n: usize, x: f64) -> f64 {
  if n == 0 {
    return 1.0;
  }
  if n == 1 {
    return 2.0 * x;
  }

  let mut um1 = 1.0;
  let mut u = 2.0 * x;
  for _ in 2..=n {
    let unew = 2.0 * x * u - um1;
    um1 = u;
    u = unew;
  }
  u
}

/// Build symbolic Chebyshev U polynomial
fn chebyshev_u_polynomial_symbolic(n: usize, x: &Expr) -> Expr {
  let coeffs = chebyshev_u_coefficients(n);
  let mut terms = integer_coefficient_terms(&coeffs, x);

  if terms.is_empty() {
    return Expr::Integer(0);
  }
  if terms.len() == 1 {
    return terms.pop().unwrap();
  }

  let mut result = terms[0].clone();
  for t in terms.iter().skip(1) {
    result = plus2(result, t.clone());
  }
  result
}

/// Compute Chebyshev U coefficients
/// U_0 = [1], U_1 = [0, 2], U_{n+1} = 2x*U_n - U_{n-1}
fn chebyshev_u_coefficients(n: usize) -> Vec<BigInt> {
  // U_{k+1} = 2x U_k - U_{k-1}
  integer_three_term(n, vec![BigInt::from(0), BigInt::from(2)], |_| {
    (BigInt::from(2), BigInt::from(1))
  })
}

/// GegenbauerC[n, x] - two-argument (renormalized) Gegenbauer polynomial.
/// Defined via the Chebyshev T relation
///   GegenbauerC[n, x] = (2/n) ChebyshevT[n, x]   (integer n >= 1)
/// and GegenbauerC[0, x] = ComplexInfinity.
fn gegenbauer_c_two_arg_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Prefactor 2/n. For n == 0 it diverges (ComplexInfinity); for integer n
  // we use an exact rational; for symbolic n we keep 2/n unevaluated so the
  // result matches Wolfram's general form (2*ChebyshevT[n, x])/n.
  let prefactor = match &args[0] {
    Expr::Integer(0) => {
      return Ok(id_expr("ComplexInfinity"));
    }
    Expr::Integer(n) => make_rational(2, *n),
    other => div2(Expr::Integer(2), other.clone()),
  };

  // (2/n) * ChebyshevT[n, x], evaluated so the rational prefactor combines
  // with the polynomial into Wolfram's canonical form.
  let cheb = call("ChebyshevT", vec![args[0].clone(), args[1].clone()]);
  let prod = times(vec![prefactor, cheb]);
  crate::evaluator::evaluate_expr_to_expr(&prod)
}

/// GegenbauerC[n, lambda, x] - Gegenbauer (ultraspherical) polynomial.
/// Also handles the two-argument form GegenbauerC[n, x], which is the
/// limiting (lambda -> 0) renormalization satisfying
///   GegenbauerC[n, x] = (2/n) ChebyshevT[n, x]  for integer n >= 1,
/// with GegenbauerC[0, x] = ComplexInfinity.
pub fn gegenbauer_c_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() == 3 && beyond_machine_degree(&args[0]) {
    return Ok(unevaluated("GegenbauerC", args));
  }
  if args.len() == 2 {
    return gegenbauer_c_two_arg_ast(args);
  }
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "GegenbauerC expects 2 or 3 arguments".into(),
    ));
  }

  // λ = 1/2 and λ = 1 are the Legendre and second-kind Chebyshev
  // polynomials, which a symbolic degree is rewritten to.
  if !crate::functions::predicate_ast::is_numeric_q(&args[0]) {
    let target = match &args[1] {
      Expr::Integer(1) => Some("ChebyshevU"),
      Expr::FunctionCall { name, args: r }
        if name == "Rational"
          && matches!(&r[..], [Expr::Integer(1), Expr::Integer(2)]) =>
      {
        Some("LegendreP")
      }
      _ => None,
    };
    if let Some(head) = target {
      return crate::evaluator::evaluate_expr_to_expr(&call(
        head,
        vec![args[0].clone(), args[2].clone()],
      ));
    }
  }

  // Complex/inexact path via the hypergeometric representation:
  //   GegenbauerC[n, λ, z] = ((2λ)_n / n!) · 2F1[-n, n+2λ, λ+1/2, (1-z)/2]
  // Only used when n itself is non-integer or complex; for non-negative
  // integer n the recurrence below gives an exact answer to higher
  // precision (the Gamma path here introduces ~1e-14 rounding).
  let n_is_nonneg_integer = matches!(&args[0], Expr::Integer(n) if *n >= 0);
  let any_inexact = args.iter().any(|a| {
    matches!(a, Expr::Real(_) | Expr::BigFloat(_, _))
      || try_extract_complex_float(a).is_some_and(|(_, im)| im != 0.0)
  });
  if !n_is_nonneg_integer
    && any_inexact
    && let (Some(n_c), Some(lam_c), Some(z_c)) = (
      try_extract_complex_float(&args[0]),
      try_extract_complex_float(&args[1]),
      try_extract_complex_float(&args[2]),
    )
  {
    let (re, im) = gegenbauer_c_complex(n_c, lam_c, z_c);
    return Ok(build_complex_float_expr(re, im));
  }

  let n = match &args[0] {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    _ => {
      return Ok(unevaluated("GegenbauerC", args));
    }
  };

  // GegenbauerC[n, 1/2, x] = LegendreP[n, x]. wolframscript returns the Legendre
  // form for this special case (a single combined fraction, e.g.
  // (-3 x + 5 x^3)/2), so delegate to LegendreP rather than emit the split
  // Gegenbauer polynomial.
  let is_one_half = matches!(
    &args[1],
    Expr::FunctionCall { name, args: ra }
      if name == "Rational"
        && ra.len() == 2
        && matches!(&ra[0], Expr::Integer(1))
        && matches!(&ra[1], Expr::Integer(2))
  );
  if is_one_half {
    return crate::evaluator::evaluate_function_call_ast(
      "LegendreP",
      &[args[0].clone(), args[2].clone()],
    );
  }

  // Extract lambda as rational (p/q)
  let lambda = match &args[1] {
    Expr::Integer(v) => Some((*v, 1i128)),
    Expr::FunctionCall {
      name,
      args: rat_args,
    } if name == "Rational" && rat_args.len() == 2 => {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&rat_args[0], &rat_args[1])
      {
        Some((*p, *q))
      } else {
        None
      }
    }
    _ => None,
  };

  // If lambda is not rational, check if x is real for numeric eval
  if lambda.is_none() {
    if let Some(lam_f) = expr_to_f64(&args[1])
      && let Some(x_f) = expr_to_f64(&args[2])
      && (matches!(&args[1], Expr::Real(_))
        || matches!(&args[2], Expr::Real(_)))
    {
      return Ok(Expr::Real(gegenbauer_eval_f64(n, lam_f, x_f)));
    }
    // Symbolic order parameter: build the explicit polynomial in x with the
    // Pochhammer coefficients kept factored, matching wolframscript.
    let poly = gegenbauer_symbolic_lambda(n, &args[1], &args[2]);
    return crate::evaluator::evaluate_expr_to_expr(&poly);
  }

  let lam = lambda.unwrap();
  let lam_big = || (BigInt::from(lam.0), BigInt::from(lam.1));

  match &args[2] {
    Expr::Integer(x) => {
      let (num, den) = gegenbauer_eval_rational(
        n,
        &lam_big(),
        &(BigInt::from(*x), BigInt::from(1)),
      );
      Ok(make_rational_expr(&num, &den))
    }
    Expr::FunctionCall {
      name,
      args: rat_args,
    } if name == "Rational" && rat_args.len() == 2 => {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&rat_args[0], &rat_args[1])
      {
        let (num, den) = gegenbauer_eval_rational(
          n,
          &lam_big(),
          &(BigInt::from(*p), BigInt::from(*q)),
        );
        Ok(make_rational_expr(&num, &den))
      } else {
        Ok(unevaluated("GegenbauerC", args))
      }
    }
    Expr::Real(f) => {
      let lam_f = lam.0 as f64 / lam.1 as f64;
      Ok(Expr::Real(gegenbauer_eval_f64(n, lam_f, *f)))
    }
    _ => {
      // Symbolic: build polynomial
      let expr = gegenbauer_polynomial_symbolic(n, lam, &args[2]);
      // Evaluate so a monomial argument like `2 x` distributes `(2 x)^k`
      // to `2^k x^k` (matching wolframscript); sum arguments stay factored.
      // Then reduce the polynomial-over-factorial fraction to lowest terms.
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&expr)?;
      reduce_poly_over_integer(evaluated)
    }
  }
}

/// GegenbauerC[n, λ, x] for a non-negative integer n and a symbolic order λ,
/// built from the explicit series
///   C_n^λ(x) = Σ_{k=0}^{⌊n/2⌋} (-1)^k · Pochhammer[λ, n-k]/(k! (n-2k)!) · (2x)^{n-2k}.
/// The Pochhammer factors λ(1+λ)…(n-k-1+λ) are kept as an unexpanded product so
/// the result matches wolframscript's factored form.
fn gegenbauer_symbolic_lambda(n: usize, lambda: &Expr, x: &Expr) -> Expr {
  let mut terms: Vec<Expr> = Vec::new();
  for k in 0..=(n / 2) {
    let power = n - 2 * k; // exponent of x
    let m = n - k; // number of Pochhammer factors
    // Rational coefficient (-1)^k · 2^power / (k! · power!), reduced.
    let num = BigInt::from(if k % 2 == 0 { 1 } else { -1 }) << power;
    let den = factorial_big_usize(k) * factorial_big_usize(power);
    let coeff = make_rational_expr(&num, &den);

    let mut factors: Vec<Expr> = Vec::new();
    if !matches!(coeff, Expr::Integer(1)) {
      factors.push(coeff);
    }
    // Pochhammer[λ, m] = λ · (1+λ) · … · (m-1+λ).
    for i in 0..m {
      factors.push(if i == 0 {
        lambda.clone()
      } else {
        plus(vec![Expr::Integer(i as i128), lambda.clone()])
      });
    }
    // x^power (omit for power 0, bare x for power 1).
    match power {
      0 => {}
      1 => factors.push(x.clone()),
      p => {
        factors.push(pow(x.clone(), Expr::Integer(p as i128)));
      }
    }
    terms.push(match factors.len() {
      0 => Expr::Integer(1),
      1 => factors.remove(0),
      _ => times(factors),
    });
  }
  match terms.len() {
    0 => Expr::Integer(0),
    1 => terms.remove(0),
    _ => plus(terms),
  }
}

/// Evaluate Gegenbauer C_n^lambda(p/q) as rational
/// C_0^λ = 1, C_1^λ = 2λx, C_{k+1}^λ = (2(k+λ)x C_k^λ - (k+2λ-1) C_{k-1}^λ) / (k+1)
fn gegenbauer_eval_rational(
  n: usize,
  lam: &(BigInt, BigInt),
  x: &(BigInt, BigInt),
) -> (BigInt, BigInt) {
  // n! s^n q^n C_n^λ(p/q) with λ = r/s, from the integer recurrence of
  // [`gegenbauer_coefficients`] evaluated at p/q.
  let (r, s) = lam;
  let value = integer_three_term_at(
    n,
    r * &x.0 * 2,
    |m| {
      let sm = s * m;
      ((&sm + r) * 2, s * m * (&sm + r * 2 - s))
    },
    x,
  );
  let den = factorial_big_usize(n)
    * num_traits::pow::pow(s.clone(), n)
    * num_traits::pow::pow(x.1.clone(), n);
  (value, den)
}

/// Complex/inexact JacobiP via the hypergeometric representation:
///   P_n^{(a,b)}(z) = ((a+1)_n / n!) · 2F1[-n, n+a+b+1, a+1, (1-z)/2]
fn jacobi_p_complex(
  n: (f64, f64),
  a: (f64, f64),
  b: (f64, f64),
  z: (f64, f64),
) -> (f64, f64) {
  let cmul = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    (ar * br - ai * bi, ar * bi + ai * br)
  };
  let cdiv = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    let d = br * br + bi * bi;
    ((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
  };
  let a_plus_one_plus_n = (a.0 + 1.0 + n.0, a.1 + n.1);
  let a_plus_one = (a.0 + 1.0, a.1);
  let n_plus_one = (n.0 + 1.0, n.1);
  let g_top = gamma_complex(a_plus_one_plus_n.0, a_plus_one_plus_n.1);
  let g_a = gamma_complex(a_plus_one.0, a_plus_one.1);
  let g_n_fac = gamma_complex(n_plus_one.0, n_plus_one.1);
  let prefactor = cdiv(g_top, cmul(g_a, g_n_fac));

  let neg_n = (-n.0, -n.1);
  let n_plus_ab_plus_1 = (n.0 + a.0 + b.0 + 1.0, n.1 + a.1 + b.1);
  let half_one_minus_z = (0.5 - 0.5 * z.0, -0.5 * z.1);
  let f = hypergeometric_2f1_complex(
    neg_n,
    n_plus_ab_plus_1,
    a_plus_one,
    half_one_minus_z,
  );
  cmul(prefactor, f)
}

/// Complex/inexact GegenbauerC via the hypergeometric representation:
///   C_n^λ(z) = ((2λ)_n / n!) · 2F1[-n, n+2λ, λ+1/2, (1-z)/2]
/// with `(2λ)_n / n! = Γ(2λ+n) / (Γ(2λ) · Γ(n+1))`. Inputs are `(re, im)`.
fn gegenbauer_c_complex(
  n: (f64, f64),
  lam: (f64, f64),
  z: (f64, f64),
) -> (f64, f64) {
  let cmul = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    (ar * br - ai * bi, ar * bi + ai * br)
  };
  let cdiv = |(ar, ai): (f64, f64), (br, bi): (f64, f64)| {
    let d = br * br + bi * bi;
    ((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
  };
  let two_lam = (2.0 * lam.0, 2.0 * lam.1);
  let two_lam_plus_n = (two_lam.0 + n.0, two_lam.1 + n.1);
  let n_plus_one = (n.0 + 1.0, n.1);
  let g_top = gamma_complex(two_lam_plus_n.0, two_lam_plus_n.1);
  let g_lam = gamma_complex(two_lam.0, two_lam.1);
  let g_n_fac = gamma_complex(n_plus_one.0, n_plus_one.1);
  let prefactor = cdiv(g_top, cmul(g_lam, g_n_fac));

  let neg_n = (-n.0, -n.1);
  let n_plus_two_lam = (n.0 + two_lam.0, n.1 + two_lam.1);
  let lam_plus_half = (lam.0 + 0.5, lam.1);
  let half_one_minus_z = (0.5 - 0.5 * z.0, -0.5 * z.1);
  let f = hypergeometric_2f1_complex(
    neg_n,
    n_plus_two_lam,
    lam_plus_half,
    half_one_minus_z,
  );
  cmul(prefactor, f)
}

/// Evaluate Gegenbauer C_n^lambda(x) numerically
fn gegenbauer_eval_f64(n: usize, lam: f64, x: f64) -> f64 {
  if n == 0 {
    return 1.0;
  }
  if n == 1 {
    return 2.0 * lam * x;
  }

  let mut cm1 = 1.0;
  let mut c = 2.0 * lam * x;
  for k in 1..n {
    let kf = k as f64;
    let c_new =
      (2.0 * (kf + lam) * x * c - (kf + 2.0 * lam - 1.0) * cm1) / (kf + 1.0);
    cm1 = c;
    c = c_new;
  }
  c
}

/// Build symbolic Gegenbauer polynomial
fn gegenbauer_polynomial_symbolic(
  n: usize,
  lam: (i128, i128),
  x: &Expr,
) -> Expr {
  let coeffs = gegenbauer_coefficients(n, lam);

  let mut terms: Vec<Expr> = Vec::new();
  for (k, c) in coeffs.into_iter().enumerate() {
    if matches!(c, Expr::Integer(0)) {
      continue;
    }
    let x_power = match k {
      0 => None,
      1 => Some(x.clone()),
      _ => Some(pow2(x.clone(), Expr::Integer(k as i128))),
    };
    terms.push(match (x_power, &c) {
      (None, _) => c,
      (Some(xp), Expr::Integer(1)) => xp,
      (Some(xp), Expr::Integer(-1)) => neg(xp),
      (Some(xp), _) => times2(c, xp),
    });
  }

  if terms.is_empty() {
    return Expr::Integer(0);
  }
  if terms.len() == 1 {
    return terms.pop().unwrap();
  }

  let mut result = terms[0].clone();
  for t in terms.iter().skip(1) {
    result = plus2(result, t.clone());
  }
  result
}

/// Compute Gegenbauer polynomial coefficients as (numerator, denominator) pairs
fn gegenbauer_coefficients(n: usize, lam: (i128, i128)) -> Vec<Expr> {
  // With λ = r/s, G_m = m! s^m C_m^λ has integer coefficients:
  // G_{m+1} = 2 (s m + r) x G_m - m s (s m + 2 r - s) G_{m-1}.
  let (r, s) = (BigInt::from(lam.0), BigInt::from(lam.1));
  let g = integer_three_term(n, vec![BigInt::from(0), &r * 2], |m| {
    let sm = &s * m;
    ((&sm + &r) * 2, &s * m * (&sm + &r * 2 - &s))
  });
  let den = factorial_big_usize(n) * num_traits::pow::pow(s, n);
  g.iter().map(|c| make_rational_expr(c, &den)).collect()
}

/// LaguerreL[n, x] - Laguerre polynomial
/// `e` is a machine or arbitrary-precision complex number `re + im I`.
fn is_inexact_complex(e: &Expr) -> bool {
  contains_float(e)
    && crate::functions::math_ast::try_extract_complex_float(e)
      .is_some_and(|(_, im)| im != 0.0)
}

pub fn laguerre_l_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "LaguerreL expects 2 or 3 arguments".into(),
    ));
  }

  // A degree past a machine integer is not expanded; L_n(0) = 1 still.
  if beyond_machine_degree(&args[0]) {
    if args.len() == 2 && matches!(args[1], Expr::Integer(0)) {
      return Ok(Expr::Integer(1));
    }
    return Ok(unevaluated("LaguerreL", args));
  }

  // 3-argument form: LaguerreL[n, a, x] — generalized Laguerre polynomial
  if args.len() == 3 {
    return generalized_laguerre_l_ast(&args[0], &args[1], &args[2]);
  }

  let n = match &args[0] {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    _ => {
      // Non-negative integer n has the polynomial formula; everything else
      // (rational / Real / symbolic n) uses the identity
      //   LaguerreL[n, x] = Hypergeometric1F1[-n, 1, x].
      // Only forward the rewrite when both n and x are numeric (so the
      // Hypergeometric1F1 path returns a Real); otherwise stay unevaluated.
      let neg_n = neg(args[0].clone());
      let rewrite = call(
        "Hypergeometric1F1",
        vec![neg_n, Expr::Integer(1), args[1].clone()],
      );
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&rewrite)?;
      if matches!(evaluated, Expr::Real(_) | Expr::BigFloat(_, _))
        || is_inexact_complex(&evaluated)
      {
        return Ok(evaluated);
      }
      if let Some(v) =
        crate::functions::math_ast::orthogonal_bigfloat::inexact_orthogonal_value(
          "LaguerreL",
          args,
        )
      {
        return Ok(v);
      }
      return Ok(unevaluated("LaguerreL", args));
    }
  };

  if let Some(value) =
    inexact_integer_laguerre(n, &Expr::Integer(0), &args[1], args)
  {
    return Ok(value);
  }
  match &args[1] {
    Expr::Integer(x) => {
      let (num, den) =
        laguerre_eval_rational(n, (BigInt::from(*x), BigInt::from(1)));
      Ok(make_rational_expr(&num, &den))
    }
    Expr::FunctionCall {
      name,
      args: rat_args,
    } if name == "Rational" && rat_args.len() == 2 => {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&rat_args[0], &rat_args[1])
      {
        let (num, den) =
          laguerre_eval_rational(n, (BigInt::from(*p), BigInt::from(*q)));
        Ok(make_rational_expr(&num, &den))
      } else {
        Ok(unevaluated("LaguerreL", args))
      }
    }
    _ => {
      let expr = laguerre_polynomial_symbolic(n, &args[1]);
      // Evaluate so a monomial argument like `2 x` distributes `(2 x)^k`
      // to `2^k x^k` (matching wolframscript); sum arguments stay factored.
      // Then reduce the polynomial-over-factorial fraction to lowest terms.
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&expr)?;
      let reduced = reduce_poly_over_integer(evaluated)?;
      // Unlike `LegendreP`, wolframscript collects `LaguerreL` over its
      // common denominator whatever the argument — `LaguerreL[2, Pi]` is
      // `(2 - 4*Pi + Pi^2)/2`, not the distributed sum — but it does expand
      // the numerator: `LaguerreL[2, x + 1]` is `(-1 - 2*x + x^2)/2`.
      expand_numerator(reduced)
    }
  }
}

/// LaguerreL[n, a, x] — generalized/associated Laguerre polynomial L_n^(a)(x)
/// Uses explicit sum: L_n^(a)(x) = sum_{k=0}^{n} C(n+a, n-k) * (-x)^k / k!
/// For integer a, this produces exact symbolic results.
fn generalized_laguerre_l_ast(
  n_expr: &Expr,
  a_expr: &Expr,
  x_expr: &Expr,
) -> Result<Expr, InterpreterError> {
  let n = match n_expr {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    _ => {
      let args = [n_expr.clone(), a_expr.clone(), x_expr.clone()];
      if let Some(v) =
        crate::functions::math_ast::orthogonal_bigfloat::inexact_orthogonal_value(
          "LaguerreL",
          &args,
        )
      {
        return Ok(v);
      }
      // A complex argument with an inexact one: the same continuation,
      // Gamma[n+a+1]/(Gamma[n+1] Gamma[a+1]) Hypergeometric1F1[-n, a+1, x].
      if args.iter().any(contains_float) {
        let one = || Expr::Integer(1);
        let rewrite = times(vec![
          call1("Gamma", plus(vec![n_expr.clone(), a_expr.clone(), one()])),
          pow(
            call1("Gamma", plus(vec![n_expr.clone(), one()])),
            Expr::Integer(-1),
          ),
          pow(
            call1("Gamma", plus(vec![a_expr.clone(), one()])),
            Expr::Integer(-1),
          ),
          call(
            "Hypergeometric1F1",
            vec![
              neg(n_expr.clone()),
              plus(vec![a_expr.clone(), one()]),
              x_expr.clone(),
            ],
          ),
        ]);
        let evaluated = crate::evaluator::evaluate_expr_to_expr(&rewrite)?;
        if is_inexact_complex(&evaluated) {
          return Ok(evaluated);
        }
      }
      return Ok(call("LaguerreL", args.to_vec()));
    }
  };

  let args = [n_expr.clone(), a_expr.clone(), x_expr.clone()];
  if let Some(value) = inexact_integer_laguerre(n, a_expr, x_expr, &args) {
    return Ok(value);
  }

  // For integer a, compute exact polynomial via the sum formula
  if let Some(a) = expr_to_i128(a_expr) {
    // L_n^(a)(x) = sum_{k=0}^{n} C(n+a, n-k) * (-1)^k * x^k / k!, each
    // coefficient scaled to a common denominator. Machine arithmetic, or
    // the evaluator's exact numbers once that overflows (a huge order).
    let (scaled, common_denom) = match laguerre_integer_order_coefficients(n, a)
    {
      Some((scaled, denom)) => (
        scaled.into_iter().map(Expr::Integer).collect::<Vec<_>>(),
        Expr::Integer(denom),
      ),
      None => laguerre_integer_order_coefficients_exact(n, a_expr)?,
    };

    let mut terms = Vec::new();
    for (k, scaled) in scaled.into_iter().enumerate() {
      if matches!(scaled, Expr::Integer(0)) {
        continue;
      }
      let term = if k == 0 {
        scaled
      } else {
        let power = if k == 1 {
          x_expr.clone()
        } else {
          pow2(x_expr.clone(), Expr::Integer(k as i128))
        };
        match scaled {
          Expr::Integer(1) => power,
          Expr::Integer(-1) => times2(Expr::Integer(-1), power),
          other => times2(other, power),
        }
      };
      terms.push(term);
    }
    if terms.is_empty() {
      return Ok(Expr::Integer(0));
    }

    let mut numer = terms[0].clone();
    for term in &terms[1..] {
      numer = plus2(numer, term.clone());
    }
    let result = if matches!(common_denom, Expr::Integer(1)) {
      numer
    } else {
      div2(numer, common_denom)
    };
    return distribute_inexact(&result);
  }

  // Symbolic order a: L_n^a(x) = Σ_{k=0}^{n} Binomial[n+a, n-k] (-1)^k x^k / k!.
  // Expand n! · (that sum) into an integer-coefficient polynomial in a and x,
  // then divide by n! so the result prints as a single fraction the way
  // wolframscript does (e.g. (2 + 3 a + a^2 - 4 x - 2 a x + x^2)/2).
  let n_fact = bigint_to_expr(factorial_big_usize(n));
  let pow = |b: Expr, e: i128| pow(b, Expr::Integer(e));
  let mut sum_terms: Vec<Expr> = Vec::with_capacity(n + 1);
  for k in 0..=n {
    let k_fact = bigint_to_expr(factorial_big_usize(k));
    sum_terms.push(times(vec![
      call(
        "Binomial",
        vec![
          plus(vec![Expr::Integer(n as i128), a_expr.clone()]),
          Expr::Integer((n - k) as i128),
        ],
      ),
      pow(Expr::Integer(-1), k as i128),
      pow(x_expr.clone(), k as i128),
      pow(k_fact, -1),
    ]));
  }
  let scaled = times(vec![n_fact.clone(), plus(sum_terms)]);
  let result = div2(call1("Expand", scaled), n_fact);
  distribute_inexact(&result)
}

/// The value of `result`, a polynomial over an integer; with inexact
/// coefficients the denominator goes into them.
fn distribute_inexact(result: &Expr) -> Result<Expr, InterpreterError> {
  let value = crate::evaluator::evaluate_expr_to_expr(result)?;
  if !contains_float(&value) || try_extract_complex_float(&value).is_some() {
    return Ok(value);
  }
  let expanded =
    crate::evaluator::evaluate_function_call_ast("Expand", &[value])?;
  let Expr::FunctionCall { name, args } = &expanded else {
    return Ok(expanded);
  };
  if name != "Plus" || !contains_machine_real(&expanded) {
    return Ok(expanded);
  }
  let terms = args
    .iter()
    .map(|term| match try_eval_to_f64(term) {
      Some(constant) => Expr::Real(constant),
      None => term.clone(),
    })
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&plus(terms))
}

/// `LaguerreL[n, a, x]` (the call `args`) for a nonnegative integer `n` and
/// numeric `a` and `x`, one of them inexact. The three-term recurrence is
/// used, as the terms of the explicit polynomial alternate in sign and can
/// exceed their sum by more than all the digits of the arguments.
fn inexact_integer_laguerre(
  n: usize,
  a: &Expr,
  x: &Expr,
  args: &[Expr],
) -> Option<Expr> {
  if !contains_float(a) && !contains_float(x) {
    return None;
  }
  let (za, zx) = (try_extract_complex_float(a)?, try_extract_complex_float(x)?);
  let complex = machine_complex_parts(a).is_some()
    || machine_complex_parts(x).is_some()
    || za.1 != 0.0
    || zx.1 != 0.0;
  if complex || contains_machine_real(a) || contains_machine_real(x) {
    let (re, im) = laguerre_recurrence(n, za, zx);
    if !re.is_finite() || !im.is_finite() {
      return None;
    }
    return Some(if complex {
      machine_complex_result(re, im)
    } else {
      Expr::Real(re)
    });
  }
  let value =
    crate::functions::math_ast::orthogonal_bigfloat::inexact_orthogonal_value(
      "LaguerreL",
      args,
    )?;
  // The result loses the digits by which a relative error of `x` grows in
  // it: Log10[Abs[x L'/L]], with L_n^(a)' = -L_(n-1)^(a+1).
  let Expr::BigFloat(digits, precision) = &value else {
    return Some(value);
  };
  let slope = if n == 0 {
    0.0
  } else {
    zx.0 * laguerre_recurrence(n - 1, (za.0 + 1.0, 0.0), zx).0
  };
  let growth = (slope / laguerre_recurrence(n, za, zx).0).abs().log10();
  Some(Expr::BigFloat(
    digits.clone(),
    if growth.is_finite() {
      precision - growth.max(0.0)
    } else {
      *precision
    },
  ))
}

/// Evaluate L_n(p/q) using recurrence. BigInt throughout: the i128 version
/// silently substituted 0 on overflow (`checked_mul(...).unwrap_or(0)`), so
/// LaguerreL[30, 100] returned 0 instead of ≈ -2.4×10^38.
fn laguerre_eval_rational(n: usize, x: (BigInt, BigInt)) -> (BigInt, BigInt) {
  // E_m = m! q^m L_m(p/q) is an integer, and the recurrence
  // (m+1) L_{m+1} = (2m+1-x) L_m - m L_{m-1} becomes
  //   E_{m+1} = (q (2m+1) - p) E_m - m^2 q^2 E_{m-1}
  // with no division: one reduction at the end instead of one per step.
  let (p, q) = x;
  if n == 0 {
    return (BigInt::from(1), BigInt::from(1));
  }
  let q2 = &q * &q;
  let mut prev = BigInt::from(1);
  let mut curr = &q - &p;
  for m in 1..n {
    let next = (&q * (2 * m + 1) - &p) * &curr - &q2 * (m * m) * &prev;
    prev = curr;
    curr = next;
  }
  (curr, factorial_big_usize(n) * num_traits::pow::pow(q, n))
}

/// `L_n^(a)(x)` in machine complex numbers by
/// `(k+1) L_{k+1} = (2k+1+a-x) L_k - (k+a) L_{k-1}`. With real `a` and `x`
/// the real parts are those of the real recurrence.
fn laguerre_recurrence(n: usize, a: (f64, f64), x: (f64, f64)) -> (f64, f64) {
  let mul = |p: (f64, f64), q: (f64, f64)| {
    (p.0 * q.0 - p.1 * q.1, p.0 * q.1 + p.1 * q.0)
  };
  let mut previous = (0.0, 0.0);
  let mut current = (1.0, 0.0);
  for k in 0..n {
    let k = k as f64;
    let up = mul((2.0 * k + 1.0 + a.0 - x.0, a.1 - x.1), current);
    let down = mul((k + a.0, a.1), previous);
    previous = current;
    current = ((up.0 - down.0) / (k + 1.0), (up.1 - down.1) / (k + 1.0));
  }
  current
}

/// Build symbolic Laguerre polynomial L_n(x)
/// Output as (c_0 + c_1*x + c_2*x^2 + ...) / n!
fn laguerre_polynomial_symbolic(n: usize, x: &Expr) -> Expr {
  use num_traits::Zero;
  let (n_fact, coeffs) = laguerre_scaled_coefficients(n);
  let mut terms: Vec<Expr> = Vec::new();
  for (k, c) in coeffs.iter().enumerate() {
    if c.is_zero() {
      continue;
    }
    let x_power = if k == 0 {
      None
    } else if k == 1 {
      Some(x.clone())
    } else {
      Some(pow2(x.clone(), Expr::Integer(k as i128)))
    };

    let term = match x_power {
      None => Expr::BigInteger(c.clone()),
      Some(xp) if *c == BigInt::from(1) => xp,
      Some(xp) if *c == BigInt::from(-1) => neg(xp),
      Some(xp) => times2(Expr::BigInteger(c.clone()), xp),
    };
    terms.push(term);
  }

  if terms.is_empty() {
    return Expr::Integer(0);
  }

  let mut numerator = terms[0].clone();
  for t in terms.iter().skip(1) {
    numerator = plus2(numerator, t.clone());
  }

  if n_fact == BigInt::from(1) {
    return numerator;
  }

  div2(numerator, Expr::BigInteger(n_fact.clone()))
}

/// Compute Laguerre scaled coefficients: n! * L_n(x) = Σ c_k x^k
/// c_k = (-1)^k * C(n,k) * n! / k!
fn laguerre_scaled_coefficients(n: usize) -> (BigInt, Vec<BigInt>) {
  let mut n_fact = BigInt::from(1);
  for k in 2..=n {
    n_fact *= k;
  }
  let mut coeffs = vec![BigInt::from(0); n + 1];
  let mut coeff = n_fact.clone();
  for k in 0..=n {
    if k > 0 {
      coeff *= (n - k + 1) as i128; // (n!/(n-k)!k!) n!/k!
      coeff /= k as i128;
      coeff /= k as i128;
    }
    let is_neg = k % 2 != 0;
    coeffs[k] = if is_neg {
      -coeff.clone()
    } else {
      coeff.clone()
    };
  }
  (n_fact, coeffs)
}

/// HermiteH[n, x] - Hermite polynomial (physicist's convention)
/// H_0(x) = 1, H_1(x) = 2x, H_{n+1}(x) = 2x*H_n(x) - 2n*H_{n-1}(x)
pub fn hermite_h_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "HermiteH expects exactly 2 arguments".into(),
    ));
  }

  let n = match &args[0] {
    Expr::Integer(n) if *n >= 0 => *n as usize,
    // Any other degree (non-integer, or an inexact integer like `3.`) with
    // real inexact arguments: H_ν(x) through its Kummer 1F1 form.
    _ => {
      if let Some(v) =
        crate::functions::math_ast::orthogonal_bigfloat::inexact_orthogonal_value(
          "HermiteH",
          args,
        )
      {
        return Ok(v);
      }
      // A machine complex argument: the same Kummer form, summed by the
      // complex Hypergeometric1F1.
      if crate::functions::math_ast::try_eval_to_f64(&args[0]).is_some()
        && crate::syntax::contains_inexact(&args[1])
        && crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(
          &args[1],
        )
        .is_some()
      {
        let nu = || args[0].clone();
        let z = || args[1].clone();
        let half = |e: Expr| times2(e, make_rational(1, 2));
        let kummer = times(vec![
          pow2(Expr::Integer(2), nu()),
          call1("Sqrt", const_expr("Pi")),
          minus2(
            div2(
              call(
                "Hypergeometric1F1",
                vec![
                  neg(half(nu())),
                  make_rational(1, 2),
                  pow2(z(), Expr::Integer(2)),
                ],
              ),
              call1("Gamma", half(minus2(Expr::Integer(1), nu()))),
            ),
            div2(
              times(vec![
                Expr::Integer(2),
                z(),
                call(
                  "Hypergeometric1F1",
                  vec![
                    half(minus2(Expr::Integer(1), nu())),
                    make_rational(3, 2),
                    pow2(z(), Expr::Integer(2)),
                  ],
                ),
              ]),
              call1("Gamma", neg(half(nu()))),
            ),
          ),
        ]);
        let value =
          crate::evaluator::evaluate_expr_to_expr(&call1("N", kummer))?;
        if crate::functions::list_helpers_ast::sorting::expr_to_complex_parts(
          &value,
        )
        .is_some()
        {
          return Ok(value);
        }
      }
      return Ok(unevaluated("HermiteH", args));
    }
  };

  match &args[1] {
    Expr::Integer(x) => {
      // Evaluate using recurrence with exact (BigInt) arithmetic
      let result = hermite_eval_big(n, &BigInt::from(*x));
      Ok(bigint_to_expr(result))
    }
    Expr::FunctionCall { name, args: r }
      if name == "Rational"
        && let [Expr::Integer(p), Expr::Integer(q)] = r.as_slice() =>
    {
      // q^n H_n(p/q) from H_{k+1} = 2x H_k - 2k H_{k-1}.
      let x = (BigInt::from(*p), BigInt::from(*q));
      let value = integer_three_term_at(
        n,
        &x.0 * 2,
        |k| (BigInt::from(2), BigInt::from(2 * k)),
        &x,
      );
      Ok(make_rational_expr(&value, &num_traits::pow::pow(x.1, n)))
    }
    Expr::Real(f) => Ok(Expr::Real(hermite_eval_f64(n, *f))),
    _ => {
      let expr = hermite_polynomial_symbolic(n, &args[1]);
      // For purely numeric x (Integer/Real/Complex combinations), expand
      // the polynomial so `HermiteH[3, 1 + I]` collapses to `-28 + 4 I`
      // rather than staying as `-12 (1 + I) + 8 (1 + I)^3`. Symbolic x
      // keeps the polynomial form unchanged.
      if is_fully_numeric_arg(&args[1]) {
        // Expand collapses `(1 + I)^3` etc.; evaluate the result so the
        // resulting numeric sum folds to a single number (HermiteH[3, 1/2]
        // = -5, not the un-summed -6 + 1).
        let expanded =
          crate::evaluator::evaluate_function_call_ast("Expand", &[expr])?;
        return crate::evaluator::evaluate_expr_to_expr(&expanded);
      }
      // Evaluate (not Expand) the substituted polynomial: a monomial argument
      // like `2 x` distributes `(2 x)^k` to `2^k x^k` (matching wolframscript),
      // while a sum argument like `1 + x` keeps `(1 + x)^k` factored.
      crate::evaluator::evaluate_expr_to_expr(&expr)
    }
  }
}

/// Returns true if `e` is built entirely from numeric atoms (Integer, Real,
/// BigInteger, BigFloat, the imaginary unit `I`, and Rational/Complex) and
/// numeric combinators (Plus, Times, Power, UnaryMinus, BinaryOp math).
fn is_fully_numeric_arg(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::BigInteger(_)
    | Expr::BigFloat(_, _) => true,
    Expr::Identifier(s) => s == "I",
    Expr::Constant(_) => true,
    Expr::UnaryOp { operand, .. } => is_fully_numeric_arg(operand),
    Expr::BinaryOp { left, right, .. } => {
      is_fully_numeric_arg(left) && is_fully_numeric_arg(right)
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "Complex" | "Rational"
      ) =>
    {
      args.iter().all(is_fully_numeric_arg)
    }
    _ => false,
  }
}

/// Evaluate H_n(x) for integer x using exact i128 arithmetic
/// Evaluate H_n(x) at an integer x exactly. Uses BigInt: the i128 version
/// panicked with "attempt to multiply with overflow" for moderate n and x
/// (e.g. HermiteH[20, 100] ≈ 10^39).
fn hermite_eval_big(n: usize, x: &BigInt) -> BigInt {
  if n == 0 {
    return BigInt::from(1);
  }
  if n == 1 {
    return BigInt::from(2) * x;
  }
  let mut hm1 = BigInt::from(1);
  let mut h = BigInt::from(2) * x;
  for k in 1..n {
    let hnew = BigInt::from(2) * x * &h - BigInt::from(2 * k as i128) * &hm1;
    hm1 = h;
    h = hnew;
  }
  h
}

/// Evaluate H_n(x) numerically
fn hermite_eval_f64(n: usize, x: f64) -> f64 {
  if n == 0 {
    return 1.0;
  }
  if n == 1 {
    return 2.0 * x;
  }
  let mut hm1 = 1.0;
  let mut h = 2.0 * x;
  for k in 1..n {
    let hnew = 2.0 * x * h - 2.0 * (k as f64) * hm1;
    hm1 = h;
    h = hnew;
  }
  h
}

/// Build symbolic Hermite polynomial using coefficient recurrence
fn hermite_polynomial_symbolic(n: usize, x: &Expr) -> Expr {
  let coeffs = hermite_coefficients(n);
  let mut terms = integer_coefficient_terms(&coeffs, x);

  if terms.is_empty() {
    return Expr::Integer(0);
  }
  if terms.len() == 1 {
    return terms.pop().unwrap();
  }

  let mut result = terms[0].clone();
  for t in terms.iter().skip(1) {
    result = plus2(result, t.clone());
  }
  result
}

/// Compute Hermite polynomial coefficients H_n(x) = Σ c_k x^k
fn hermite_coefficients(n: usize) -> Vec<BigInt> {
  // H_{k+1} = 2x H_k - 2k H_{k-1}
  integer_three_term(n, vec![BigInt::from(0), BigInt::from(2)], |k| {
    (BigInt::from(2), BigInt::from(2 * k))
  })
}

/// Recursively rewrite `(1 - Cos[θ]^2)^(1/2)` (i.e. `Sqrt[1 - Cos[θ]^2]`)
/// as `Sin[θ]` so the symbolic SphericalHarmonicY output matches Wolfram's
/// canonical Sin-based form. Treats both `Power[..., Rational[1, 2]]` and
/// the equivalent BinaryOp tree.
fn rewrite_sqrt_one_minus_cos_sq(expr: &Expr, theta: &Expr) -> Expr {
  let theta_str = expr_to_string(theta);
  // Match Cos[θ]^2 in any form (BinaryOp::Power or Power FunctionCall).
  let is_cos_theta_sq = |e: &Expr| -> bool {
    let (base, exp) = match e {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => (left.as_ref(), right.as_ref()),
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      _ => return false,
    };
    if !matches!(exp, Expr::Integer(2)) {
      return false;
    }
    matches!(base, Expr::FunctionCall { name, args } if name == "Cos" && args.len() == 1 && expr_to_string(&args[0]) == theta_str)
  };
  let is_one_minus_cos_sq = |e: &Expr| -> bool {
    // Match: 1 - Cos[θ]^2 in either `BinaryOp::Minus` or
    // `Plus[1, Times[-1, Cos[θ]^2]]` shape.
    if let Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } = e
      && matches!(left.as_ref(), Expr::Integer(1))
      && is_cos_theta_sq(right)
    {
      return true;
    }
    if let Expr::FunctionCall { name, args } = e
      && name == "Plus"
      && args.len() == 2
      && matches!(args[0], Expr::Integer(1))
      && let Expr::FunctionCall {
        name: tn,
        args: targs,
      } = &args[1]
      && tn == "Times"
      && targs.len() == 2
      && matches!(targs[0], Expr::Integer(-1))
      && is_cos_theta_sq(&targs[1])
    {
      return true;
    }
    false
  };
  // Sin[θ]; and Sin[θ]^e, collapsing the exponent 1 back to bare Sin[θ].
  let sin = || call1("Sin", theta.clone());
  let sin_pow = |e2: Expr| -> Expr {
    if matches!(&e2, Expr::Integer(1)) {
      sin()
    } else {
      pow(sin(), e2)
    }
  };
  // Double an exponent e → 2e (reduced), so (1 - Cos[θ]^2)^e becomes
  // Sin[θ]^(2e): 1/2 → 1 (Sin), 3/2 → 3 (Sin^3), 1 → 2 (Sin^2).
  let double_exp = |e: &Expr| -> Option<Expr> {
    match e {
      Expr::Integer(n) => Some(Expr::Integer(2 * n)),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(a), Expr::Integer(b)) = (&args[0], &args[1]) {
          let (num, den) = rat_reduce(2 * a, *b);
          if den == 1 {
            Some(Expr::Integer(num))
          } else {
            Some(call(
              "Rational",
              vec![Expr::Integer(num), Expr::Integer(den)],
            ))
          }
        } else {
          None
        }
      }
      _ => None,
    }
  };
  // Bare (1 - Cos[θ]^2) → Sin[θ]^2.
  if is_one_minus_cos_sq(expr) {
    return sin_pow(Expr::Integer(2));
  }
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if is_one_minus_cos_sq(left)
        && let Some(e2) = double_exp(right)
      {
        return sin_pow(e2);
      }
      pow2(
        rewrite_sqrt_one_minus_cos_sq(left, theta),
        rewrite_sqrt_one_minus_cos_sq(right, theta),
      )
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if is_one_minus_cos_sq(&args[0])
        && let Some(e2) = double_exp(&args[1])
      {
        return sin_pow(e2);
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: args
          .iter()
          .map(|a| rewrite_sqrt_one_minus_cos_sq(a, theta))
          .collect(),
      }
    }
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      rewrite_sqrt_one_minus_cos_sq(left, theta),
      rewrite_sqrt_one_minus_cos_sq(right, theta),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(rewrite_sqrt_one_minus_cos_sq(operand, theta)),
    },
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| rewrite_sqrt_one_minus_cos_sq(a, theta))
        .collect(),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|i| rewrite_sqrt_one_minus_cos_sq(i, theta))
        .collect(),
    ),
    _ => expr.clone(),
  }
}

/// ZernikeR[n, m, x] - radial Zernike polynomial R_n^m(x).
///
/// Defined for non-negative integers n, m. When (n - m) is odd or n < m
/// the polynomial is identically zero. Otherwise
///   R_n^m(x) = Sum_{k=0}^{(n-m)/2}
///       (-1)^k (n-k)! /
///         (k! * ((n+m)/2 - k)! * ((n-m)/2 - k)!) * x^(n-2k).
/// For symbolic x wolframscript returns the form x^m * (poly in x^2);
/// for numeric x the polynomial is evaluated exactly (rational) or as a
/// machine-precision real.
pub fn zernike_r_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "ZernikeR expects exactly 3 arguments".into(),
    ));
  }

  let (n, m) = match (&args[0], &args[1]) {
    (Expr::Integer(n), Expr::Integer(m)) if *n >= 0 && *m >= 0 => ((*n), (*m)),
    // Negative / non-integer orders are left unevaluated by wolframscript.
    _ => {
      return Ok(unevaluated("ZernikeR", args));
    }
  };

  // (n - m) odd or n < m  =>  identically zero (R_n^m == 0).
  if n < m || (n - m) % 2 != 0 {
    return Ok(Expr::Integer(0));
  }

  // Coefficients as (power, integer-coefficient) for the *full* polynomial
  // Sum c_k x^(n-2k). Returns None on i128 overflow so we stay symbolic.
  let coeffs = zernike_r_coefficients(n, m);

  match &args[2] {
    Expr::Integer(x) => Ok(zernike_eval_rational(&coeffs, (*x, 1))),
    Expr::FunctionCall { name, args: ra }
      if name == "Rational" && ra.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&ra[0], &ra[1]) {
        Ok(zernike_eval_rational(&coeffs, (*p, *q)))
      } else {
        Ok(unevaluated("ZernikeR", args))
      }
    }
    Expr::Real(f) => Ok(Expr::Real(zernike_eval_f64(&coeffs, *f))),
    other => Ok(zernike_r_polynomial_symbolic(&coeffs, m, other)),
  }
}

/// Coefficients of R_n^m(x) as (power, integer coefficient) pairs ordered by
/// ascending power (lowest power = m, step 2), from c_0 = C(n, (n+m)/2) at
/// power n and
///   c_k = -c_{k-1} ((n+m)/2 - k + 1) ((n-m)/2 - k + 1) / ((n - k + 1) k),
/// an exact division. Big integers: the i128 version gave up (and left
/// ZernikeR unevaluated) from about n = 70.
fn zernike_r_coefficients(n: i128, m: i128) -> Vec<(i128, BigInt)> {
  let s = (n - m) / 2;
  let a = i128::midpoint(n, m);
  let b = (n - m) / 2;
  let mut c = crate::functions::binomial_coeff_big(n, a);
  let mut out: Vec<(i128, BigInt)> = Vec::with_capacity((s + 1) as usize);
  out.push((n, c.clone()));
  for k in 1..=s {
    c = -(c * (a - k + 1) * (b - k + 1)) / ((n - k + 1) * k);
    out.push((n - 2 * k, c.clone()));
  }
  out.reverse();
  out
}

/// Evaluate Sum c_k x^power at rational x = p/q, returning an exact Expr:
/// Sum c_k p^power q^(n - power) over q^n, with n the highest power.
fn zernike_eval_rational(coeffs: &[(i128, BigInt)], x: (i128, i128)) -> Expr {
  let (p, q) = (BigInt::from(x.0), BigInt::from(x.1));
  let top = coeffs.iter().map(|(power, _)| *power).max().unwrap_or(0) as usize;
  let mut num = BigInt::from(0);
  for (power, coeff) in coeffs {
    let power = *power as usize;
    num += coeff
      * num_traits::pow::pow(p.clone(), power)
      * num_traits::pow::pow(q.clone(), top - power);
  }
  make_rational_expr(&num, &num_traits::pow::pow(q, top))
}

/// Evaluate the polynomial at a floating-point x.
fn zernike_eval_f64(coeffs: &[(i128, BigInt)], x: f64) -> f64 {
  use num_traits::ToPrimitive;
  let mut acc = 0.0;
  for (power, coeff) in coeffs {
    acc += coeff.to_f64().unwrap_or(f64::NAN) * x.powi(*power as i32);
  }
  acc
}

/// Build the symbolic form x^m * (polynomial in x), matching wolframscript.
fn zernike_r_polynomial_symbolic(
  coeffs: &[(i128, BigInt)],
  m: i128,
  x: &Expr,
) -> Expr {
  // Factor out x^m: each term has power >= m, write inner power as (power - m).
  let mut terms: Vec<Expr> = Vec::new();
  for (power, coeff) in coeffs {
    if coeff.is_zero() {
      continue;
    }
    let inner = power - m;
    let x_power = if inner == 0 {
      None
    } else if inner == 1 {
      Some(x.clone())
    } else {
      Some(pow2(x.clone(), Expr::Integer(inner)))
    };
    let term = match x_power {
      None => bigint_to_expr(coeff.clone()),
      Some(xp) if coeff.is_one() => xp,
      Some(xp) if (-coeff).is_one() => neg(xp),
      Some(xp) => times2(bigint_to_expr(coeff.clone()), xp),
    };
    terms.push(term);
  }

  // Build the inner sum (ascending powers, as wolframscript prints them).
  let inner_sum = if terms.is_empty() {
    Expr::Integer(0)
  } else if terms.len() == 1 {
    terms.pop().unwrap()
  } else {
    let mut result = terms[0].clone();
    for t in terms.iter().skip(1) {
      result = plus2(result, t.clone());
    }
    result
  };

  if m == 0 {
    return inner_sum;
  }

  // When the inner polynomial collapses to the constant 1 (e.g. R_n^n = x^n),
  // the result is just x^m without a redundant `*1`.
  if matches!(inner_sum, Expr::Integer(1)) {
    return if m == 1 {
      x.clone()
    } else {
      pow2(x.clone(), Expr::Integer(m))
    };
  }

  // x^m factor.
  let x_m = if m == 1 {
    x.clone()
  } else {
    pow2(x.clone(), Expr::Integer(m))
  };

  times2(x_m, inner_sum)
}

/// The coefficients of `n! L_n^(a)(x)`-style integer-order Laguerre
/// polynomials over their common denominator, `(c_0 … c_n, D)` with
/// `L = Σ c_k x^k / D`, in machine integers; `None` on overflow.
fn laguerre_integer_order_coefficients(
  n: usize,
  a: i128,
) -> Option<(Vec<i128>, i128)> {
  let reduce = |num: i128, den: i128| rat_reduce(num, den);
  // c_k = Binomial[n + a, n - k] (-1)^k / k!, each binomial taken on its
  // own: a recurrence over k would divide by the zero factor that a
  // negative order -n <= a <= -1 brings (the binomials below it vanish).
  let m = (n as i128).checked_add(a)?;
  let mut coeffs = Vec::with_capacity(n + 1);
  let mut factorial_k = 1i128;
  for k in 0..=n as i128 {
    if k > 0 {
      factorial_k = factorial_k.checked_mul(k)?;
    }
    let j = n as i128 - k;
    // Binomial[m, j] = m (m - 1) … (m - j + 1) / j!
    let (mut num, mut den) = (1i128, 1i128);
    for i in 0..j {
      num = num.checked_mul(m - i)?;
      den = den.checked_mul(i + 1)?;
      (num, den) = reduce(num, den);
    }
    let sign = if k % 2 == 0 { 1 } else { -1 };
    coeffs.push(if num == 0 {
      (0, 1)
    } else {
      reduce(sign * num, den.checked_mul(factorial_k)?)
    });
  }
  let mut denom = 1i128;
  for &(cn, cd) in &coeffs {
    if cn != 0 {
      let g = gcd_i128(denom, cd);
      denom = if g == 0 {
        denom.checked_mul(cd)?
      } else {
        (denom / g).checked_mul(cd)?
      };
    }
  }
  let scaled = coeffs
    .iter()
    .map(|&(cn, cd)| {
      if cn == 0 {
        Some(0)
      } else {
        cn.checked_mul(denom / cd)
      }
    })
    .collect::<Option<Vec<_>>>()?;
  Some((scaled, denom))
}

/// `laguerre_integer_order_coefficients` in exact arbitrary-size numbers,
/// for an order past the machine integers' reach.
fn laguerre_integer_order_coefficients_exact(
  n: usize,
  a: &Expr,
) -> Result<(Vec<Expr>, Expr), InterpreterError> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let n_expr = Expr::Integer(n as i128);
  let coeffs = (0..=n)
    .map(|k| {
      let k = Expr::Integer(k as i128);
      eval(times(vec![
        call(
          "Binomial",
          vec![
            plus(vec![n_expr.clone(), a.clone()]),
            minus2(n_expr.clone(), k.clone()),
          ],
        ),
        pow2(Expr::Integer(-1), k.clone()),
        pow2(call1("Factorial", k), Expr::Integer(-1)),
      ]))
    })
    .collect::<Result<Vec<_>, _>>()?;
  let denominators = coeffs
    .iter()
    .filter(|c| !matches!(c, Expr::Integer(0)))
    .map(|c| call1("Denominator", c.clone()))
    .collect::<Vec<_>>();
  let denom = eval(call("LCM", denominators))?;
  let scaled = coeffs
    .into_iter()
    .map(|c| eval(times2(c, denom.clone())))
    .collect::<Result<Vec<_>, _>>()?;
  Ok((scaled, denom))
}

/// An integer degree too large for a machine integer, which no polynomial
/// expansion can reach.
fn beyond_machine_degree(n: &Expr) -> bool {
  match n {
    Expr::Integer(n) => i64::try_from(*n).is_err(),
    Expr::BigInteger(_) => true,
    _ => false,
  }
}
