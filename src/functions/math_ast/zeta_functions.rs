use super::*;
use crate::functions::math_ast::bigfloat_fast::FastTranscendental;

/// Check if an expression contains any float-valued components (Real or BigFloat).
fn contains_float(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::BinaryOp { left, right, .. } => {
      contains_float(left) || contains_float(right)
    }
    Expr::UnaryOp { operand, .. } => contains_float(operand),
    Expr::FunctionCall { args, .. } => args.iter().any(contains_float),
    Expr::List(items) => items.iter().any(contains_float),
    _ => false,
  }
}

/// The largest `n` for which `Zeta[n]` and `Zeta[-n]` are written out.
const MAX_EXACT_ZETA: i128 = 20_000;

/// Zeta[s] - Riemann zeta function
/// Zeta[s, a] - Hurwitz zeta function
pub fn zeta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(r) = zeta_bigfloat_args("Zeta", args) {
    return Ok(r);
  }
  if args.len() == 2 {
    // The pole at 1 for every second argument.
    if matches!(&args[0], Expr::Real(s) if *s == 1.0) {
      return Ok(id_expr("ComplexInfinity"));
    }
    // Zeta[-n, a] = -BernoulliB[n + 1, a]/(n + 1)
    if let Expr::Integer(s @ -20..=0) = &args[0]
      && matches!(&args[1], Expr::Real(_))
    {
      let n = 1 - *s;
      return crate::evaluator::evaluate_expr_to_expr(&div2(
        call("BernoulliB", vec![Expr::Integer(n), args[1].clone()]),
        Expr::Integer(-n),
      ));
    }
    if let Some(r) = integer_shift_without_closed_form("Zeta", args) {
      return r;
    }
    if let Some(r) = zeta_negative_a(&args[0], &args[1], false, args) {
      return r;
    }
    return hurwitz_zeta_ast_inner(&args[0], &args[1], args);
  }

  // Zeta[ZetaZero[k]] = 0 (by definition of the non-trivial zeros), but only
  // when k is a concrete positive integer. For symbolic k, Wolfram leaves
  // Zeta[ZetaZero[k]] unevaluated. Zeta[ZetaZero[k, t]] = 0 still holds even
  // for symbolic k because the second argument fixes a unique zero.
  if let Expr::FunctionCall {
    name,
    args: zz_args,
  } = &args[0]
    && name == "ZetaZero"
  {
    let k_is_pos_int =
      matches!(zz_args.first(), Some(Expr::Integer(n)) if *n > 0);
    if zz_args.len() >= 2 || k_is_pos_int {
      return Ok(Expr::Integer(0));
    }
  }

  // Limits: as s -> +Infinity the series collapses to its first term, so
  // Zeta[Infinity] = 1; an undirected ComplexInfinity is Indeterminate.
  // Zeta[-Infinity] stays unevaluated (matching wolframscript).
  match &args[0] {
    Expr::Identifier(s) if s == "Infinity" => return Ok(Expr::Integer(1)),
    Expr::Identifier(s) if s == "ComplexInfinity" => {
      return Ok(id_expr("Indeterminate"));
    }
    _ => {}
  }

  match &args[0] {
    Expr::Integer(n) => {
      let n = *n;
      if n == 1 {
        // Zeta[1] = ComplexInfinity (pole)
        return Ok(id_expr("ComplexInfinity"));
      }
      if n == 0 {
        // Zeta[0] = -1/2
        return Ok(make_rational(-1, 2));
      }
      // The trivial zeros hold for every negative even integer; any other
      // integer past the machine integers stays as it is (its Bernoulli
      // number is out of reach).
      if n < 0 && n % 2 == 0 {
        return Ok(Expr::Integer(0));
      }
      if i64::try_from(n).is_err() {
        return Ok(unevaluated("Zeta", args));
      }
      if n > 0 && n % 2 == 0 {
        // Positive even integer: Zeta[2n] = |B_{2n}| * 2^{2n-1} * Pi^{2n} / (2n)!
        // (Beyond the limit the numbers have hundreds of thousands of
        // digits.)
        if n <= MAX_EXACT_ZETA {
          return Ok(zeta_positive_even(n as usize));
        }
      }
      if n < 0 && -n <= MAX_EXACT_ZETA {
        // Negative odd integer: Zeta[-n] = (-1)^n * B_{n+1} / (n+1)
        return Ok(zeta_negative_odd((-n) as usize));
      }
      // Positive odd integer >= 3 or overflow: return unevaluated
      Ok(unevaluated("Zeta", args))
    }
    Expr::Real(f) => {
      // Zeta has a simple pole at s = 1: Zeta[1.] = ComplexInfinity (like the
      // exact Zeta[1]), not a real Infinity.
      if *f == 1.0 {
        return Ok(id_expr("ComplexInfinity"));
      }
      Ok(Expr::Real(zeta_real_f64(*f)))
    }
    _ => {
      // Only evaluate numerically if the argument contains float components
      // (e.g., Zeta[0.5 + 3.0*I] evaluates, but Zeta[1/2 + 3*I] stays symbolic)
      if contains_float(&args[0])
        && let Some((re, im)) = try_extract_complex_float(&args[0])
      {
        if im == 0.0 {
          return Ok(Expr::Real(zeta_real_f64(re)));
        }
        let (res_re, res_im) = zeta_numeric_complex(re, im);
        return Ok(build_complex_float_expr(res_re, res_im));
      }
      // Symbolic argument: return unevaluated
      Ok(unevaluated("Zeta", args))
    }
  }
}

/// An explicit real number: Integer, Rational, Real or BigFloat.
/// `Zeta[s, n]` (or `HurwitzZeta[s, n]`) at an integer `n` when `Zeta[s]`
/// itself has no closed form (a symbolic or odd `s`): wolframscript moves the
/// argument only one step, onto `Zeta[s]` — `Zeta[s, 0]` and `Zeta[s, 1]` are
/// `Zeta[s]`, `Zeta[s, 2]` is `-1 + Zeta[s]`, `Zeta[s, -1]` is
/// `1 + Zeta[s]` — and keeps every other `n` as it is (`Zeta[3, 3]`,
/// `Zeta[s, -3]`). With a closed-form `Zeta[s]` (`Zeta[2, 10]`) and for
/// inexact arguments `None` hands over to the full evaluation.
fn integer_shift_without_closed_form(
  head: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let (s, Expr::Integer(n)) = (&args[0], &args[1]) else {
    return None;
  };
  if contains_float(s)
    || matches!(s, Expr::Integer(k) if *k <= 1)
    || !matches!(s, Expr::Identifier(_)) && !is_number_literal(s)
  {
    return None;
  }
  let zeta_s = match zeta_ast(std::slice::from_ref(s)) {
    Ok(v) => v,
    Err(e) => return Some(Err(e)),
  };
  let has_zeta = |e: &Expr| crate::syntax::expr_to_string(e).contains("Zeta[");
  if !has_zeta(&zeta_s) {
    return None;
  }
  // HurwitzZeta has a pole at a non-positive integer.
  let hurwitz = head == "HurwitzZeta";
  let shifted = match *n {
    0 if !hurwitz => zeta_s,
    1 => zeta_s,
    2 => plus2(Expr::Integer(-1), zeta_s),
    -1 if !hurwitz => plus2(Expr::Integer(1), zeta_s),
    _ => return Some(Ok(unevaluated(head, args))),
  };
  Some(crate::evaluator::evaluate_expr_to_expr(&shifted))
}

pub fn is_number_literal(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => true,
    Expr::FunctionCall { name, args } => name == "Rational" && args.len() == 2,
    _ => false,
  }
}

/// Whether `e` still contains an unevaluated `Zeta[s, a]` or `HurwitzZeta`.
fn contains_two_arg_zeta(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      (name == "Zeta" && args.len() == 2)
        || name == "HurwitzZeta"
        || args.iter().any(contains_two_arg_zeta)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_two_arg_zeta(left) || contains_two_arg_zeta(right)
    }
    Expr::UnaryOp { operand, .. } => contains_two_arg_zeta(operand),
    _ => false,
  }
}

/// `Zeta[…]`/`HurwitzZeta[…]` with an arbitrary-precision argument: the
/// value at the lowest precision among the arguments, which is also the tag
/// (wolframscript's own tags follow no rule we could pin down).
fn zeta_bigfloat_args(head: &str, args: &[Expr]) -> Option<Expr> {
  let prec = args
    .iter()
    .filter_map(|a| match a {
      Expr::BigFloat(_, p) => Some(*p),
      _ => None,
    })
    .reduce(f64::min)?;
  if !args.iter().all(is_number_literal) {
    return None;
  }
  let result = crate::functions::math_ast::n_eval_arbitrary(
    &unevaluated(head, args),
    prec,
  )
  .ok()?;
  match &result {
    Expr::BigFloat(digits, _) => Some(Expr::BigFloat(digits.clone(), prec)),
    _ => None,
  }
}

/// `Zeta[s, a]` (`signed = false`) or `HurwitzZeta[s, a]` (`signed = true`)
/// at a negative `a`: shift `a` up to `a + m ∈ (0, 1]` and add the `m`
/// terms in front — `((a + k)²)^(-s/2)` for `Zeta`, `(a + k)^(-s)` for
/// `HurwitzZeta`; a `k + a = 0` term is left out, except that it is 1 at
/// `s = 0`. An exact argument expands
/// only onto a closed-form base and only for a numeric `s`, like
/// wolframscript (`Zeta[3, -5/2]` → `28216/3375 + 7*Zeta[3]`,
/// `Zeta[3, -7/3]` stays). `None` when `a` is not a negative number.
fn zeta_negative_a(
  s: &Expr,
  a: &Expr,
  signed: bool,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let head = if signed { "HurwitzZeta" } else { "Zeta" };
  let a_val = expr_to_f64(a)?;
  if a_val >= 0.0 {
    return None;
  }
  let keep = || Some(Ok(unevaluated(head, args)));
  let exact = !contains_float(s) && !contains_float(a);
  let m = (-a_val).floor() as i128 + 1;
  // A symbolic order expands only at a negative integer a for Zeta, whose
  // terms are then plain powers: Zeta[s, -2] = 1 + 2^-s + Zeta[s].
  let integer_a = matches!(a, Expr::Integer(_));
  let symbolic_ok = integer_a && !signed;
  if (exact && !is_number_literal(s) && !symbolic_ok) || m > 100_000 {
    return keep();
  }
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let base_a = match eval(&plus2(a.clone(), Expr::Integer(m))) {
    Ok(v) => v,
    Err(e) => return Some(Err(e)),
  };
  let base = match zeta_ast(&[s.clone(), base_a]) {
    Ok(v) => v,
    Err(e) => return Some(Err(e)),
  };
  if exact && contains_two_arg_zeta(&base) {
    return keep();
  }
  let mut terms = vec![base];
  for k in 0..m {
    let x = match eval(&plus2(a.clone(), Expr::Integer(k))) {
      Ok(v) => v,
      Err(e) => return Some(Err(e)),
    };
    // The k = -a term is 0^(-s): 0 for s < 0 and, as wolframscript takes
    // it, 1 for s = 0 (Zeta[0, -3] = 1/2 - a = 7/2).
    if try_eval_to_f64(&x) == Some(0.0) {
      if expr_to_f64(s) == Some(0.0) {
        terms.push(Expr::Integer(1));
      }
      continue;
    }
    terms.push(if signed {
      // A machine term at a negative base: the correctly rounded
      // |x|^-s on the principal branch (Power's Exp[-s Log[|x|]] loses
      // the last bit of HurwitzZeta[0.5, -0.5]'s imaginary part).
      match (&x, s) {
        (Expr::Real(xv), Expr::Real(sv)) if *xv < 0.0 => {
          let magnitude = xv.abs().powf(-sv);
          let angle = -sv * std::f64::consts::PI;
          let noise =
            |v: f64| if v.abs() < 1e-15 * magnitude { 0.0 } else { v };
          crate::functions::math_ast::build_complex_float_expr(
            noise(magnitude * angle.cos()),
            noise(magnitude * angle.sin()),
          )
        }
        _ => pow2(x, times2(Expr::Integer(-1), s.clone())),
      }
    } else if let (true, Expr::Integer(j)) = (integer_a, &x) {
      pow2(Expr::Integer(j.abs()), times2(Expr::Integer(-1), s.clone()))
    } else {
      pow2(
        pow2(x, Expr::Integer(2)),
        times2(make_rational(-1, 2), s.clone()),
      )
    });
  }
  Some(eval(&plus(terms)))
}

/// Hurwitz zeta function Zeta[s, a]
/// HurwitzZeta[s, a] — the Hurwitz zeta function Sum_{k>=0} 1/(k+a)^s.
///
/// It coincides with the two-argument `Zeta[s, a]` everywhere except when `a`
/// is a non-positive integer: there the defining sum has a pole at k = -a, so
/// HurwitzZeta diverges (ComplexInfinity) for s > 0, whereas Wolfram's
/// `Zeta[s, a]` uses an analytic continuation that stays finite. For s <= 0
/// both reduce to the same Bernoulli-polynomial value, so we delegate to the
/// existing two-argument Zeta evaluation in every non-pole case.
pub fn hurwitz_zeta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("HurwitzZeta", args));
  if args.len() != 2 {
    return unevaluated();
  }
  let s = &args[0];
  let a = &args[1];

  // Pole: a non-positive integer with s > 0 makes the term 1/(k + a)^s at
  // k = -a equal to 1/0^s = ComplexInfinity.
  if let Expr::Integer(a_int) = a
    && *a_int <= 0
    && let Some(s_val) = expr_to_f64(s)
    && s_val > 0.0
  {
    return Ok(id_expr("ComplexInfinity"));
  }

  if let Some(r) = zeta_bigfloat_args("HurwitzZeta", args) {
    return Ok(r);
  }
  if let Expr::Integer(n) = a
    && *n >= 1
    && let Some(r) = integer_shift_without_closed_form("HurwitzZeta", args)
  {
    return r;
  }
  if let Some(r) = zeta_negative_a(s, a, true, args) {
    return r;
  }

  // Otherwise HurwitzZeta agrees with the two-argument Zeta. Reuse it.
  let result = zeta_ast(args)?;

  // When Zeta could not simplify it returns the unevaluated head `Zeta[s, a]`;
  // re-wrap that as HurwitzZeta to preserve the head.
  if let Expr::FunctionCall { name, args: r } = &result
    && name == "Zeta"
    && r.len() == 2
  {
    return unevaluated();
  }
  Ok(result)
}

fn hurwitz_zeta_ast_inner(
  s_expr: &Expr,
  a_expr: &Expr,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // An inexact complex argument (s or a off the real axis) with Re(a) > 0.
  if (contains_float(s_expr) || contains_float(a_expr))
    && let (Some(s), Some(a)) = (
      try_extract_complex_float(s_expr),
      try_extract_complex_float(a_expr),
    )
    && (s.1 != 0.0 || a.1 != 0.0)
    && let Some((re, im)) = hurwitz_zeta_complex(s, a)
  {
    return Ok(build_complex_float_expr(re, im));
  }

  // Zeta[s, 1] = Zeta[s]
  if matches!(a_expr, Expr::Integer(1)) {
    return zeta_ast(std::slice::from_ref(s_expr));
  }

  // Zeta[1, a] = ComplexInfinity (pole)
  if matches!(s_expr, Expr::Integer(1)) {
    return Ok(id_expr("ComplexInfinity"));
  }

  // Zeta[s, 1/2] = (-1 + 2^s) * Zeta[s] for all s
  if matches!(
    a_expr,
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2
        && matches!(&rargs[0], Expr::Integer(1))
        && matches!(&rargs[1], Expr::Integer(2))
  ) {
    // (-1 + 2^s) * Zeta[s]
    let two_pow_s = pow2(Expr::Integer(2), s_expr.clone());
    let factor = plus2(Expr::Integer(-1), two_pow_s);
    let zeta_s = call1("Zeta", s_expr.clone());
    // Evaluate the product so integer cases simplify fully
    let product = times2(factor, zeta_s);
    return crate::evaluator::evaluate_expr_to_expr(&product);
  }

  // Extract a as rational p/q if possible
  let a_rational: Option<(i128, i128)> = match a_expr {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&rargs[0], &rargs[1]) {
        Some((*p, *q))
      } else {
        None
      }
    }
    _ => None,
  };

  // General rational a = p/q > 1 (non-integer): reduce to the fractional
  // representative r in (0, 1] via the recurrence Zeta[s, a] = Zeta[s, a-1]
  // - (a-1)^(-s). E.g. Zeta[s, 3/2] -> Zeta[s, 1/2] - (1/2)^(-s), and
  // Zeta[s, 1/2] has a closed form, so the whole expression evaluates. For
  // other fractional parts (1/3, 2/3, ...) the reduced base stays symbolic,
  // matching wolframscript. Works for every s (the reduced base handles s).
  if let Some((p, q)) = a_rational
    && q >= 2
    && p > q
  {
    let m = (p - 1) / q; // integer steps down to r in (0, 1]
    let r_p = p - m * q; // reduced numerator, 1 <= r_p < q
    let reduced_a = make_rational(r_p, q);
    let base = hurwitz_zeta_ast_inner(
      s_expr,
      &reduced_a,
      &[s_expr.clone(), reduced_a.clone()],
    )?;
    let neg_s = times2(Expr::Integer(-1), s_expr.clone());
    // Like wolframscript, only expand onto a closed-form base, and never for
    // a symbolic s: Zeta[3, 7/3] and Zeta[s, 5/2] stay as they are.
    if !is_number_literal(s_expr) || contains_two_arg_zeta(&base) {
      return Ok(unevaluated("Zeta", args));
    }
    // base - sum_{j=0}^{m-1} ((r_p + j*q)/q)^(-s)
    let mut terms = vec![base];
    for j in 0..m {
      let term_a = make_rational(r_p + j * q, q);
      let pow = pow2(term_a, neg_s.clone());
      terms.push(times2(Expr::Integer(-1), pow));
    }
    let sum = plus(terms);
    return crate::evaluator::evaluate_expr_to_expr(&sum);
  }

  match s_expr {
    Expr::Integer(s) => {
      let s = *s;

      // Zeta[0, a] = 1/2 - a
      if s == 0 {
        if let Some((p, q)) = a_rational {
          // 1/2 - p/q = (q - 2p) / (2q)
          if let Some(two_p) = 2_i128.checked_mul(p) {
            let num = q - two_p;
            let den = 2 * q;
            return Ok(make_rational(num, den));
          }
        }
        // Symbolic a: return unevaluated
        return Ok(unevaluated("Zeta", args));
      }

      // Zeta[-n, a] for non-negative integer n: uses Bernoulli polynomials
      // Zeta[-n, a] = -B_{n+1}(a) / (n+1)
      // wolframscript evaluates these only at integer and half-integer a:
      // Zeta[-1, 1/3] stays unevaluated.
      if s < 0 {
        if let Some((p, q)) = a_rational.filter(|&(_, q)| q <= 2) {
          let abs_n = (-s) as usize;
          if let Some((num, den)) =
            bernoulli_polynomial_rational(abs_n + 1, p, q)
          {
            // -B_{n+1}(a) / (n+1)
            let result_num = -num;
            let result_den = den.checked_mul((abs_n + 1) as i128);
            if let Some(result_den) = result_den {
              return Ok(make_rational(result_num, result_den));
            }
          }
        }
        return Ok(unevaluated("Zeta", args));
      }

      // Positive integer s >= 2 with positive integer a:
      // Zeta[s, n] = Zeta[s] - sum_{k=1}^{n-1} 1/k^s
      if s >= 2
        && let Some((a_int, 1)) = a_rational
        && a_int >= 2
      {
        let zeta_s = zeta_ast(&[Expr::Integer(s)])?;
        let Some(sum) = (a_int.saturating_mul(s) <= 1_000_000)
          .then(|| harmonic_number(a_int as usize - 1, s as usize))
          .flatten()
        else {
          return Ok(unevaluated("Zeta", args));
        };
        let sum_rational = crate::evaluator::evaluate_expr_to_expr(&times2(
          Expr::Integer(-1),
          sum,
        ))?;
        return Ok(plus2(sum_rational, zeta_s));
      }

      // If a is a float, evaluate numerically
      if let Some(a_f) = expr_to_f64(a_expr)
        && contains_float(a_expr)
      {
        return Ok(Expr::Real(hurwitz_zeta_numeric(s as f64, a_f)));
      }

      // Return unevaluated
      Ok(unevaluated("Zeta", args))
    }
    Expr::Real(s_f) => {
      // Numeric evaluation
      let s = *s_f;
      match a_expr {
        Expr::Real(a) => {
          let result = hurwitz_zeta_numeric(s, *a);
          Ok(Expr::Real(result))
        }
        Expr::Integer(a) => {
          let result = hurwitz_zeta_numeric(s, *a as f64);
          Ok(Expr::Real(result))
        }
        Expr::FunctionCall { name, args: rargs }
          if name == "Rational" && rargs.len() == 2 =>
        {
          if let (Expr::Integer(p), Expr::Integer(q)) = (&rargs[0], &rargs[1]) {
            let a = *p as f64 / *q as f64;
            let result = hurwitz_zeta_numeric(s, a);
            return Ok(Expr::Real(result));
          }
          Ok(unevaluated("Zeta", args))
        }
        _ => {
          if contains_float(a_expr)
            && let Some((re, 0.0)) = try_extract_complex_float(a_expr)
          {
            let result = hurwitz_zeta_numeric(s, re);
            return Ok(Expr::Real(result));
          }
          Ok(unevaluated("Zeta", args))
        }
      }
    }
    _ => {
      // Check for numeric float arguments
      if (contains_float(s_expr) || contains_float(a_expr))
        && let Some(s_f) = expr_to_f64(s_expr)
        && let Some(a_f) = expr_to_f64(a_expr)
      {
        let result = hurwitz_zeta_numeric(s_f, a_f);
        return Ok(Expr::Real(result));
      }
      Ok(unevaluated("Zeta", args))
    }
  }
}

/// Evaluate Bernoulli polynomial B_n(x) at rational x = p/q.
/// Returns the result as (numerator, denominator) or None on overflow.
fn bernoulli_polynomial_rational(
  n: usize,
  p: i128,
  q: i128,
) -> Option<(i128, i128)> {
  // B_n(x) = sum_{k=0}^{n} C(n,k) * B_k * x^{n-k}
  let (mut sum_num, mut sum_den) = (0i128, 1i128);

  let mut binom: i128 = 1; // C(n, 0) = 1
  for k in 0..=n {
    if k > 0 {
      binom = binom.checked_mul((n + 1 - k) as i128)? / (k as i128);
    }
    let (bk_num, bk_den) = bernoulli_number(k)?;
    if bk_num == 0 {
      continue;
    }

    // x^{n-k} = p^{n-k} / q^{n-k}
    let exp = n - k;
    let x_num = p.checked_pow(exp as u32)?;
    let x_den = q.checked_pow(exp as u32)?;

    // term = binom * B_k * x^{n-k}
    let term_num = binom.checked_mul(bk_num)?.checked_mul(x_num)?;
    let term_den = bk_den.checked_mul(x_den)?;

    // sum += term
    let new_num = sum_num
      .checked_mul(term_den)?
      .checked_add(term_num.checked_mul(sum_den)?)?;
    let new_den = sum_den.checked_mul(term_den)?;
    (sum_num, sum_den) = rat_reduce(new_num, new_den);
  }

  Some((sum_num, sum_den))
}

/// Numeric evaluation of the Hurwitz zeta function ζ(s, a)
/// using Euler-Maclaurin summation.
fn hurwitz_zeta_numeric(s: f64, a: f64) -> f64 {
  if (s - 1.0).abs() < 1e-15 {
    return f64::INFINITY;
  }
  if let Some(v) = crate::functions::math_ast::hurwitz_zeta_f64(s, a, false) {
    return v;
  }

  // For s < 0.5, use the series representation directly with more terms
  // since the reflection formula is more complex for Hurwitz zeta.
  // For a = 1, reduce to Riemann zeta
  if (a - 1.0).abs() < 1e-15 {
    return zeta_numeric(s);
  }

  // Euler-Maclaurin summation for Hurwitz zeta
  // ζ(s, a) = sum_{k=0}^{N-1} (k+a)^{-s} + (N+a)^{1-s}/(s-1)
  //           + (N+a)^{-s}/2 + Bernoulli corrections
  let n: usize = 30;
  let nf = n as f64;

  let mut sum = 0.0;
  for k in 0..n {
    let term = k as f64 + a;
    if term > 0.0 {
      sum += term.powf(-s);
    }
  }

  let na = nf + a;
  // Integral correction
  sum += na.powf(1.0 - s) / (s - 1.0);
  // Endpoint correction
  sum += 0.5 * na.powf(-s);

  // Bernoulli corrections
  for (p_idx, &coeff) in EM_BERNOULLI.iter().enumerate() {
    let two_p = 2 * (p_idx + 1);
    let mut rising = 1.0;
    for j in 0..(two_p - 1) {
      rising *= s + j as f64;
    }
    sum += coeff * rising * na.powf(-(s + (two_p - 1) as f64));
  }

  sum
}

/// Try to extract a float value from an expression
fn expr_to_f64(expr: &Expr) -> Option<f64> {
  match expr {
    Expr::Real(f) => Some(*f),
    Expr::Integer(n) => Some(*n as f64),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1]) {
        Some(*p as f64 / *q as f64)
      } else {
        None
      }
    }
    _ => {
      // Only a real value: a complex one (`1.5 + I`) has no f64 image, and
      // dropping its imaginary part gave HurwitzZeta[2.3, 1.5 + I] as real.
      match try_extract_complex_float(expr) {
        Some((re, 0.0)) if contains_float(expr) => Some(re),
        _ => None,
      }
    }
  }
}

/// Compute Bernoulli number B_n as (numerator, denominator).
/// Returns None if overflow occurs during computation.
pub fn bernoulli_number(n: usize) -> Option<(i128, i128)> {
  if n == 0 {
    return Some((1, 1));
  }
  if n == 1 {
    return Some((-1, 2));
  }
  if n % 2 == 1 {
    return Some((0, 1));
  }

  // Compute all even Bernoulli numbers up to B_n using the recurrence:
  // B_m = -1/(m+1) * sum_{k=0}^{m-1} C(m+1, k) * B_k
  let mut b: Vec<(i128, i128)> = vec![(0, 1); n + 1];
  b[0] = (1, 1);
  b[1] = (-1, 2);

  for m in (2..=n).step_by(2) {
    let mut sum_n: i128 = 0;
    let mut sum_d: i128 = 1;
    let mut binom: i128 = 1; // C(m+1, 0)

    for k in 0..m {
      if k > 0 {
        // C(m+1, k) = C(m+1, k-1) * (m+2-k) / k
        binom = binom.checked_mul((m + 2 - k) as i128)? / (k as i128);
      }
      let (bk_n, bk_d) = b[k];
      if bk_n == 0 {
        continue;
      }

      // Add binom * B_k to sum: sum_n/sum_d + binom*bk_n/bk_d
      let term_n = binom.checked_mul(bk_n)?;
      let term_d = bk_d;

      let new_n = sum_n
        .checked_mul(term_d)?
        .checked_add(term_n.checked_mul(sum_d)?)?;
      let new_d = sum_d.checked_mul(term_d)?;
      (sum_n, sum_d) = rat_reduce(new_n, new_d);
    }

    // B_m = -sum / (m+1)
    let bm_n = -sum_n;
    let bm_d = sum_d.checked_mul((m + 1) as i128)?;
    b[m] = rat_reduce(bm_n, bm_d);
  }

  Some(b[n])
}

/// Compute Zeta[2n] for positive even integer 2n.
/// Returns the exact expression |B_{2n}| * 2^(2n-1) * Pi^(2n) / (2n)!
fn zeta_positive_even(two_n: usize) -> Expr {
  let (b_num, b_den) = super::number_theory::bernoulli_big(two_n);
  // |B_{2n}| * 2^(2n-1) / (2n)!
  let factorial: BigInt = (1..=two_n as u64).product();
  let (num, den) = super::rat_reduce_bigint(
    &(num_traits::Signed::abs(&b_num) * (BigInt::from(1) << (two_n - 1))),
    &(b_den * factorial),
  );
  let one = BigInt::from(1);
  let pi_power = pow2(id_expr("Pi"), Expr::Integer(two_n as i128));
  let numerator = if num == one {
    pi_power
  } else {
    times2(bigint_to_expr(num), pi_power)
  };
  if den == one {
    numerator
  } else {
    div2(numerator, bigint_to_expr(den))
  }
}

/// Compute Zeta[-n] for negative odd integer -n.
/// Returns (-1)^n * B_{n+1} / (n+1)
fn zeta_negative_odd(abs_n: usize) -> Expr {
  let (num, den) = super::number_theory::bernoulli_big(abs_n + 1);
  make_rational_expr(&-num, &(den * BigInt::from(abs_n as u64 + 1)))
}

/// Compute Zeta(s) numerically for real s using Euler-Maclaurin formula.
/// Machine `Zeta[s]` at a real `s`: rounded from the arbitrary-precision
/// Euler–Maclaurin sum, falling back to [`zeta_numeric`].
pub(crate) fn zeta_real_f64(s: f64) -> f64 {
  // ζ(s) = 1 + 2^-s + …, which rounds to 1 once 2^-s is below half an ulp
  // of 1; the series would otherwise be summed at a huge working precision.
  if s >= 64.0 {
    return 1.0;
  }
  // A negative argument goes through the reflection formula
  // ζ(s) = 2^s π^(s-1) sin(πs/2) Γ(1-s) ζ(1-s), whose ζ(1-s) is well inside
  // the half-plane where the sum converges fast.
  if s < 0.0 && s.fract() != 0.0 {
    use std::f64::consts::PI;
    return 2.0_f64.powf(s)
      * PI.powf(s - 1.0)
      * (PI * s / 2.0).sin()
      * gamma_fn(1.0 - s)
      * zeta_real_f64(1.0 - s);
  }
  crate::functions::math_ast::hurwitz_zeta_f64(s, 1.0, false)
    .unwrap_or_else(|| zeta_numeric(s))
}

pub fn zeta_numeric(s: f64) -> f64 {
  use std::f64::consts::PI;

  if (s - 1.0).abs() < 1e-15 {
    return f64::INFINITY;
  }

  // Zeta[0] = -1/2. The reflection formula below would otherwise evaluate
  // sin(0) * zeta(1) = 0 * Infinity = NaN at s = 0.
  if s == 0.0 {
    return -0.5;
  }

  // For s < 0.5, use the reflection formula:
  // zeta(s) = 2^s * pi^(s-1) * sin(pi*s/2) * Gamma(1-s) * zeta(1-s)
  if s < 0.5 {
    return 2.0_f64.powf(s)
      * PI.powf(s - 1.0)
      * (PI * s / 2.0).sin()
      * gamma_fn(1.0 - s)
      * zeta_numeric(1.0 - s);
  }

  // For s >= 0.5, use Euler-Maclaurin summation
  let n: usize = 20;
  let nf = n as f64;

  // Direct sum: sum_{k=1}^{N-1} k^{-s}
  let mut sum = 0.0;
  for k in 1..n {
    sum += (k as f64).powf(-s);
  }

  // Integral correction: N^{1-s} / (s-1)
  sum += nf.powf(1.0 - s) / (s - 1.0);
  // Endpoint correction: N^{-s} / 2
  sum += 0.5 * nf.powf(-s);

  // Bernoulli corrections: B_{2p}/(2p)! * prod_{j=0}^{2p-2}(s+j) * N^{-(s+2p-1)}
  for (p_idx, &coeff) in EM_BERNOULLI.iter().enumerate() {
    let two_p = 2 * (p_idx + 1);
    // Rising factorial: prod_{j=0}^{2p-2} (s+j)
    let mut rising = 1.0;
    for j in 0..(two_p - 1) {
      rising *= s + j as f64;
    }
    sum += coeff * rising * nf.powf(-(s + (two_p - 1) as f64));
  }

  sum
}

// ─── Complex arithmetic helpers ──────────────────────────────────────

pub(crate) fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
  (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn cdiv(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
  let d = b.0 * b.0 + b.1 * b.1;
  ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

fn cexp(z: (f64, f64)) -> (f64, f64) {
  let mag = z.0.exp();
  (mag * z.1.cos(), mag * z.1.sin())
}

fn cln(z: (f64, f64)) -> (f64, f64) {
  let r = (z.0 * z.0 + z.1 * z.1).sqrt();
  (r.ln(), z.1.atan2(z.0))
}

fn cpow(base: (f64, f64), exp: (f64, f64)) -> (f64, f64) {
  if base.0 == 0.0 && base.1 == 0.0 {
    return (0.0, 0.0);
  }
  cexp(cmul(exp, cln(base)))
}

fn csin(z: (f64, f64)) -> (f64, f64) {
  (z.0.sin() * z.1.cosh(), z.0.cos() * z.1.sinh())
}

/// Complex Gamma function using the Lanczos approximation.
pub fn gamma_complex(re: f64, im: f64) -> (f64, f64) {
  // Far off the real axis |Gamma| decays like e^(-Pi |Im z| / 2): the
  // reflection's Sin[Pi z] and the Lanczos t^(z + 1/2) e^-t overflow while
  // their partners underflow, and the product is NaN. The exponential of
  // LogGamma has no such intermediate (and underflows cleanly to 0).
  if im.abs() > 10.0 {
    return cexp(log_gamma_complex(re, im));
  }
  // Reflection for Re(z) < 0.5
  if re < 0.5 {
    // Gamma(z) = pi / (sin(pi*z) * Gamma(1-z))
    let sin_piz = csin((std::f64::consts::PI * re, std::f64::consts::PI * im));
    let g1z = gamma_complex(1.0 - re, -im);
    let prod = cmul(sin_piz, g1z);
    return cdiv((std::f64::consts::PI, 0.0), prod);
  }

  // Lanczos approximation with g=7, n=9
  const P: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.5203681218851,
    -1259.1392167224028,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507343278686905,
    -0.13857109526572012,
    9.984_369_578_019_572e-6,
    1.5056327351493116e-7,
  ];

  let z = (re - 1.0, im);
  let mut x = (P[0], 0.0);
  for i in 1..P.len() {
    let denom = (z.0 + i as f64, z.1);
    let term = cdiv((P[i], 0.0), denom);
    x.0 += term.0;
    x.1 += term.1;
  }
  let t = (z.0 + 7.5, z.1);
  let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();
  let pow = cpow(t, (z.0 + 0.5, z.1));
  let exp_neg_t = cexp((-t.0, -t.1));
  let r = cmul(cmul(pow, exp_neg_t), x);
  (sqrt_2pi * r.0, sqrt_2pi * r.1)
}

/// Complex LogGamma function, matching Wolfram's analytic-continuation
/// branch (continuous away from 0 and the negative real axis; in
/// particular `LogGamma[z] − Log[Gamma[z]]` is a multiple of 2πi for z
/// off the real axis).
///
/// Strategy: forward-shift z by enough to make Re(z+n) large, then apply
/// the complex Stirling series. The recurrence
/// `LogGamma(z) = LogGamma(z+1) − Log(z)` (with principal-branch Log)
/// gives the correct continuation.
pub fn log_gamma_complex(re: f64, im: f64) -> (f64, f64) {
  use std::f64::consts::PI;
  let log_2pi = (2.0 * PI).ln();
  // Forward-shift to |z| ≳ 11 for Stirling accuracy. Skipping the shift
  // when already large preserves precision for inputs like 12+3I.
  let mut z = (re, im);
  let mut acc_log = (0.0_f64, 0.0_f64);
  while z.0 * z.0 + z.1 * z.1 < 121.0 || z.0 < 11.0 {
    let lz = cln(z);
    acc_log = (acc_log.0 + lz.0, acc_log.1 + lz.1);
    z = (z.0 + 1.0, z.1);
  }
  // Stirling: (z - 1/2)*log(z) - z + log(2π)/2 + corrections
  let lz = cln(z);
  let z_half = (z.0 - 0.5, z.1);
  let main = cmul(z_half, lz);
  let mut result = (main.0 - z.0 + 0.5 * log_2pi, main.1 - z.1);
  // Correction series in inverse powers of z
  let inv_z = cdiv((1.0, 0.0), z);
  let inv_z2 = cmul(inv_z, inv_z);
  let mut term = inv_z;

  // Bernoulli corrections
  let coeffs = [
    1.0 / 12.0,        // B_2/2
    -1.0 / 360.0,      // B_4/4/3
    1.0 / 1260.0,      // B_6/6/5
    -1.0 / 1680.0,     // B_8/8/7
    1.0 / 1188.0,      // B_10/10/9
    -691.0 / 360360.0, // B_12/12/11
  ];
  for coeff in &coeffs {
    result = (result.0 + term.0 * coeff, result.1 + term.1 * coeff);
    term = cmul(term, inv_z2);
  }
  // Undo the recurrence shift: subtract sum of logs we accumulated.
  (result.0 - acc_log.0, result.1 - acc_log.1)
}

/// `Zeta[s]` for a complex machine `s`, as (re, im).
pub(crate) fn zeta_complex_f64(s_re: f64, s_im: f64) -> (f64, f64) {
  zeta_numeric_complex(s_re, s_im)
}

/// Compute Zeta(s) numerically for complex s using Euler-Maclaurin formula
/// with functional equation for Re(s) < 0.5.
fn zeta_numeric_complex(s_re: f64, s_im: f64) -> (f64, f64) {
  use std::f64::consts::PI;
  let s = (s_re, s_im);

  // Check for pole at s=1
  if (s_re - 1.0).abs() < 1e-15 && s_im.abs() < 1e-15 {
    return (f64::INFINITY, 0.0);
  }

  // For Re(s) < 0.5, use the reflection formula:
  // zeta(s) = 2^s * pi^(s-1) * sin(pi*s/2) * Gamma(1-s) * zeta(1-s)
  if s_re < 0.5 {
    let two_s = cpow((2.0, 0.0), s);
    let pi_s1 = cpow((PI, 0.0), (s_re - 1.0, s_im));
    let sin_ps2 = csin((PI * s_re / 2.0, PI * s_im / 2.0));
    let g = gamma_complex(1.0 - s_re, -s_im);
    let z = zeta_numeric_complex(1.0 - s_re, -s_im);
    let r = cmul(cmul(cmul(two_s, pi_s1), sin_ps2), cmul(g, z));
    return r;
  }

  // Euler-Maclaurin summation for Re(s) >= 0.5. The Bernoulli tail is
  // only small once the cut-off N is well past |s| (its terms scale like
  // |s|^(2p-1)/N^(2p-1)), so N grows with |s| as for HurwitzZeta.
  let n = (29.0_f64).max(25.0 + s_re.hypot(s_im)).ceil() as usize;
  hurwitz_zeta_em_complex(s, (1.0, 0.0), n)
}

/// `B_{2p}/(2p)!` for p = 1..10, the Euler–Maclaurin correction weights.
const EM_BERNOULLI: [f64; 10] = [
  1.0 / 12.0,                          // B_2/2!
  -1.0 / 720.0,                        // B_4/4!
  1.0 / 30240.0,                       // B_6/6!
  -1.0 / 1209600.0,                    // B_8/8!
  1.0 / 47900160.0,                    // B_10/10!
  -691.0 / 1307674368000.0,            // B_12/12!
  7.0 / 523069747200.0,                // B_14/14!
  -3617.0 / 10670622842880000.0,       // B_16/16!
  43867.0 / 5109094217170944000.0,     // B_18/18!
  -174611.0 / 802857662698291200000.0, // B_20/20!
];

/// `Σ_{k=0}^{n-1} (a+k)^{-s}` plus the Euler–Maclaurin tail at `a + n`:
/// `(a+n)^{1-s}/(s-1) + (a+n)^{-s}/2 + Σ_p B_{2p}/(2p)! (s)_{2p-1}
/// (a+n)^{-s-2p+1}`, with principal-branch powers. Accurate once `|a + n|`
/// is well past `|s|` and the 20th-order tail term.
fn hurwitz_zeta_em_complex(
  s: (f64, f64),
  a: (f64, f64),
  n: usize,
) -> (f64, f64) {
  let (s_re, s_im) = s;
  let mut sum = (0.0, 0.0);
  for k in 0..n {
    let term = cpow((a.0 + k as f64, a.1), (-s_re, -s_im));
    sum.0 += term.0;
    sum.1 += term.1;
  }
  let an = (a.0 + n as f64, a.1);
  // Integral correction: (a+n)^{1-s} / (s-1)
  let n1s = cpow(an, (1.0 - s_re, -s_im));
  let int_c = cdiv(n1s, (s_re - 1.0, s_im));
  sum.0 += int_c.0;
  sum.1 += int_c.1;
  // Endpoint correction: (a+n)^{-s} / 2
  let ns = cpow(an, (-s_re, -s_im));
  sum.0 += 0.5 * ns.0;
  sum.1 += 0.5 * ns.1;
  // Bernoulli corrections
  for (p_idx, &coeff) in EM_BERNOULLI.iter().enumerate() {
    let two_p = 2 * (p_idx + 1);
    // Rising factorial: prod_{j=0}^{2p-2} (s+j)
    let mut rising = (1.0, 0.0);
    for j in 0..(two_p - 1) {
      rising = cmul(rising, (s_re + j as f64, s_im));
    }
    let pow = cpow(an, (-(s_re + (two_p - 1) as f64), -s_im));
    let term = cmul(rising, pow);
    sum.0 += coeff * term.0;
    sum.1 += coeff * term.1;
  }
  sum
}

/// `Zeta[s, a]` for complex `s` and `a` with `Re(a) > 0` (where it agrees
/// with `HurwitzZeta`). `None` at the pole `s = 1`.
pub fn hurwitz_zeta_complex(
  s: (f64, f64),
  a: (f64, f64),
) -> Option<(f64, f64)> {
  if a.0 <= 0.0 || (s.0 == 1.0 && s.1 == 0.0) {
    return None;
  }
  // Far left of the critical strip the sum and the Euler–Maclaurin tail
  // nearly cancel: |a + n|^(1 - Re s) dwarfs the result, so machine
  // arithmetic loses those digits. Sum with enough extra bits instead.
  if s.0 < -1.0 {
    if let Some(z) = hurwitz_zeta_taylor(s, a) {
      return Some(z);
    }
    if let Some(z) = hurwitz_zeta_em_complex_bigfloat(s, a) {
      return Some(z);
    }
  }
  let target = 25.0 + (s.0 * s.0 + s.1 * s.1).sqrt();
  let n = (target - a.0).ceil().max(0.0) as usize;
  Some(hurwitz_zeta_em_complex(s, a, n))
}

/// `Zeta[s, a]` for complex `s` and `a` with `0 < Re(a)` and small
/// `Im(a)`, by the Taylor series in `a` about `a0 = 1` or `a0 = 1/2`:
/// `Zeta[s, a0 + h] = Σ_n Pochhammer[s, n]/n! (-h)^n Zeta[s + n, a0]`, with
/// `Zeta[s, 1] = Zeta[s]` and `Zeta[s, 1/2] = (2^s - 1) Zeta[s]`. For
/// `Re(s) << 0` its terms stay close to the result, unlike the
/// Euler–Maclaurin sum. `None` when the series converges slowly or its terms
/// grow far beyond the result.
fn hurwitz_zeta_taylor(s: (f64, f64), a: (f64, f64)) -> Option<(f64, f64)> {
  type C = (f64, f64);
  if s.1 == 0.0 && s.0.fract() == 0.0 {
    // Zeta[s + n] would meet its pole.
    return None;
  }
  let mut a = a;
  let mut extra: C = (0.0, 0.0);
  if a.0 < 0.25 {
    // Zeta[s, a] = a^(-s) + Zeta[s, a + 1]
    extra = cpow(a, (-s.0, -s.1));
    a.0 += 1.0;
  }
  let half = a.0 < 0.75;
  let a0 = if half { 0.5 } else { 1.0 };
  let h: C = (a.0 - a0, a.1);
  if h.0.hypot(h.1) > 0.6 * a0 {
    return None;
  }
  let minus_h = (-h.0, -h.1);
  let mut sum: C = (0.0, 0.0);
  let mut largest = extra.0.hypot(extra.1);
  let mut coeff: C = (1.0, 0.0);
  let mut small = 0;
  let mut n = 0usize;
  loop {
    if n > 3000 {
      return None;
    }
    let zeta = riemann_zeta_shifted(s, n, half);
    let term = cmul(coeff, zeta);
    sum = (sum.0 + term.0, sum.1 + term.1);
    let size = term.0.hypot(term.1);
    largest = largest.max(size);
    if n > 4 && size <= 1e-17 * sum.0.hypot(sum.1) {
      small += 1;
      if small >= 3 {
        break;
      }
    } else {
      small = 0;
    }
    // Pochhammer[s, n+1]/(n+1)! (-h)^(n+1)
    coeff = cmul(cmul(coeff, (s.0 + n as f64, s.1)), minus_h);
    coeff = (coeff.0 / (n + 1) as f64, coeff.1 / (n + 1) as f64);
    n += 1;
  }
  let result = (sum.0 + extra.0, sum.1 + extra.1);
  let size = result.0.hypot(result.1);
  // Accept a loss of at most two digits to cancellation.
  (size.is_finite() && largest <= 100.0 * size).then_some(result)
}

/// `Zeta[s + n]`, times `2^(s + n) - 1` when `half` (giving
/// `Zeta[s + n, 1/2]`). The values for the most recent `s` are cached,
/// since a plot asks for the same order at many arguments.
fn riemann_zeta_shifted(s: (f64, f64), n: usize, half: bool) -> (f64, f64) {
  type C = (f64, f64);
  thread_local! {
    static CACHE: std::cell::RefCell<((u64, u64), Vec<(C, C)>)> =
      const { std::cell::RefCell::new(((0, 0), Vec::new())) };
  }
  CACHE.with(|cache| {
    let mut cache = cache.borrow_mut();
    let key = (s.0.to_bits(), s.1.to_bits());
    if cache.0 != key {
      *cache = (key, Vec::new());
    }
    while cache.1.len() <= n {
      let k = cache.1.len() as f64;
      let w = (s.0 + k, s.1);
      let zeta = zeta_numeric_complex(w.0, w.1);
      // 2^w - 1 = Expm1[w Log[2]], without cancellation near w = 0.
      let (x, y) = (w.0 * std::f64::consts::LN_2, w.1 * std::f64::consts::LN_2);
      let factor = (
        x.exp_m1() * y.cos() - 2.0 * (y / 2.0).sin().powi(2),
        x.exp() * y.sin(),
      );
      cache.1.push((zeta, cmul(zeta, factor)));
    }
    let (full, halved) = cache.1[n];
    if half { halved } else { full }
  })
}

/// `B_2p/(2p)!` for p = 1..=terms as `bits`-bit numbers, cached per
/// precision.
fn em_bernoulli_bigfloat(
  terms: usize,
  bits: usize,
) -> std::rc::Rc<Vec<astro_float::BigFloat>> {
  use crate::functions::math_ast::numerical::bigint_to_bigfloat;
  thread_local! {
    static CACHE: std::cell::RefCell<
      std::collections::HashMap<(usize, usize), std::rc::Rc<Vec<astro_float::BigFloat>>>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());
  }
  CACHE.with(|cache| {
    cache
      .borrow_mut()
      .entry((terms, bits))
      .or_insert_with(|| {
        let rm = astro_float::RoundingMode::ToEven;
        let mut factorial = num_bigint::BigInt::from(2);
        let mut out = Vec::with_capacity(terms);
        for p in 1..=terms {
          let (num, den) = super::number_theory::bernoulli_big(2 * p);
          out.push(bigint_to_bigfloat(&num, bits, rm).div(
            &bigint_to_bigfloat(&(den * &factorial), bits, rm),
            bits,
            rm,
          ));
          factorial *= (2 * p + 1) * (2 * p + 2);
        }
        std::rc::Rc::new(out)
      })
      .clone()
  })
}

/// `Zeta[s, a]` for complex `s` and `a` with `Re(a) > 0` by Euler–Maclaurin
/// summation in BigFloat arithmetic, with the working precision raised by
/// the bits the sum and its tail cancel, so the result has full machine
/// accuracy also for `Re(s) << 0`.
fn hurwitz_zeta_em_complex_bigfloat(
  s: (f64, f64),
  a: (f64, f64),
) -> Option<(f64, f64)> {
  use crate::functions::math_ast::numerical::{
    astro_consts, bigfloat_from_f64,
  };
  use astro_float::{BigFloat, RoundingMode};
  type Bc = (BigFloat, BigFloat);
  let rm = RoundingMode::ToEven;
  let s_abs = s.0.hypot(s.1);
  // Cut-off n and number of Bernoulli terms: the p-th tail term shrinks by
  // about ((|s| + 2p) / (2π |a + n|))^2 per step.
  const TERMS: usize = 40;
  let mut n = 0usize;
  loop {
    let an = (a.0 + n as f64).hypot(a.1);
    let ratio =
      (s_abs + 2.0 * TERMS as f64) / (2.0 * std::f64::consts::PI * an);
    let cancel = (1.0 - s.0) * an.log2();
    if ratio < 0.6 && (2 * TERMS) as f64 * ratio.log2() < -(cancel + 64.0) {
      break;
    }
    n += 1;
    if n > 10_000 {
      return None;
    }
  }
  let an_abs = (a.0 + n as f64).hypot(a.1);

  // Extra bits: the cancellation, the phase s.1 Log|a + n| reduced mod 2π,
  // and a margin.
  let bits = 64
    + ((1.0 - s.0) * an_abs.log2()).max(0.0).ceil() as usize
    + (s.1.abs() * an_abs.ln()).max(1.0).log2().ceil() as usize
    + 32;
  // Whole words, and room for the 128-bit integers of `bigint_to_bigfloat`.
  let bits = bits.max(128).div_ceil(64) * 64;
  let mut cc = astro_consts().ok()?;
  let bf = |x: f64| bigfloat_from_f64(x, bits);
  let add = |x: &Bc, y: &Bc| (x.0.add(&y.0, bits, rm), x.1.add(&y.1, bits, rm));
  let mul = |x: &Bc, y: &Bc| {
    (
      x.0
        .mul(&y.0, bits, rm)
        .sub(&x.1.mul(&y.1, bits, rm), bits, rm),
      x.0
        .mul(&y.1, bits, rm)
        .add(&x.1.mul(&y.0, bits, rm), bits, rm),
    )
  };
  let scale =
    |x: &Bc, c: &BigFloat| (x.0.mul(c, bits, rm), x.1.mul(c, bits, rm));
  // Log[w] for Re(w) > 0, where Arg[w] = ArcTan[Im w / Re w].
  let ln = |w: &Bc, cc: &mut astro_float::Consts| -> Bc {
    let r2 = w
      .0
      .mul(&w.0, bits, rm)
      .add(&w.1.mul(&w.1, bits, rm), bits, rm);
    let half = BigFloat::from_f64(0.5, bits);
    (
      r2.ln_fast(bits, rm, cc).mul(&half, bits, rm),
      w.1.div(&w.0, bits, rm).atan(bits, rm, cc),
    )
  };
  let exp = |w: &Bc, cc: &mut astro_float::Consts| -> Bc {
    let m = w.0.exp_fast(bits, rm, cc);
    (
      m.mul(&w.1.cos(bits, rm, cc), bits, rm),
      m.mul(&w.1.sin(bits, rm, cc), bits, rm),
    )
  };
  let neg = |x: &Bc| (x.0.neg(), x.1.neg());
  let sb: Bc = (bf(s.0), bf(s.1));
  let ab: Bc = (bf(a.0), bf(a.1));
  let one = BigFloat::from_i32(1, bits);
  let mut sum: Bc = (BigFloat::from_i32(0, bits), BigFloat::from_i32(0, bits));
  for k in 0..n {
    let base = (
      ab.0.add(&BigFloat::from_u64(k as u64, bits), bits, rm),
      ab.1.clone(),
    );
    let l = ln(&base, &mut cc);
    sum = add(&sum, &exp(&neg(&mul(&sb, &l)), &mut cc));
  }
  let an: Bc = (
    ab.0.add(&BigFloat::from_u64(n as u64, bits), bits, rm),
    ab.1.clone(),
  );
  let l = ln(&an, &mut cc);
  // (a+n)^(-s)
  let pow_s = exp(&neg(&mul(&sb, &l)), &mut cc);
  // (a+n)^(1-s) / (s-1) = (a+n) (a+n)^(-s) / (s-1)
  let s1: Bc = (sb.0.sub(&one, bits, rm), sb.1.clone());
  let d = s1
    .0
    .mul(&s1.0, bits, rm)
    .add(&s1.1.mul(&s1.1, bits, rm), bits, rm);
  let inv_s1: Bc = (s1.0.div(&d, bits, rm), s1.1.neg().div(&d, bits, rm));
  sum = add(&sum, &mul(&mul(&an, &pow_s), &inv_s1));
  sum = add(&sum, &scale(&pow_s, &BigFloat::from_f64(0.5, bits)));
  // Σ_p B_2p/(2p)! (s)_(2p-1) (a+n)^(-s-2p+1)
  let a2 = mul(&an, &an);
  let ad = a2
    .0
    .mul(&a2.0, bits, rm)
    .add(&a2.1.mul(&a2.1, bits, rm), bits, rm);
  let inv_a2: Bc = (a2.0.div(&ad, bits, rm), a2.1.neg().div(&ad, bits, rm));
  let ad1 = an
    .0
    .mul(&an.0, bits, rm)
    .add(&an.1.mul(&an.1, bits, rm), bits, rm);
  let inv_an: Bc = (an.0.div(&ad1, bits, rm), an.1.neg().div(&ad1, bits, rm));
  let mut rising = sb.clone();
  let mut power = mul(&pow_s, &inv_an);
  let coeffs = em_bernoulli_bigfloat(TERMS, bits);
  for (p, coeff) in (1..=TERMS).zip(coeffs.iter()) {
    sum = add(&sum, &scale(&mul(&rising, &power), coeff));
    let next1: Bc = (sb.0.add(&bf((2 * p - 1) as f64), bits, rm), sb.1.clone());
    let next2: Bc = (sb.0.add(&bf((2 * p) as f64), bits, rm), sb.1.clone());
    rising = mul(&mul(&rising, &next1), &next2);
    power = mul(&power, &inv_a2);
  }
  let re = bigfloat_to_f64_nearest(&sum.0);
  let im = bigfloat_to_f64_nearest(&sum.1);
  (re.is_finite() && im.is_finite()).then_some((re, im))
}

/// PolyGamma[z] - digamma function (equivalent to PolyGamma[0, z])
/// PolyGamma[n, z] - n-th derivative of the digamma function
/// `PolyGamma[-2, z]`, the integral of the logarithm of the gamma function
/// from zero, by the Barnes function.
fn log_gamma_integral(z: f64) -> f64 {
  if z == 0.0 {
    return 0.0;
  }
  z * (1.0 - z) / 2.0
    + z / 2.0 * (2.0 * std::f64::consts::PI).ln()
    + z * libm::lgamma(z)
    - crate::functions::math_ast::log_barnes_g_float(z + 1.0)
}

pub fn polygamma_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (n_val, z_expr) = match args.len() {
    1 => (0_i128, &args[0]),
    2 => match &args[0] {
      Expr::Integer(n) => (*n, &args[1]),
      Expr::Real(_) | Expr::BigFloat(..) => {
        // An inexact order evaluates numerically when it is integral. A
        // non-integral order (WL's fractional-calculus continuation) is not
        // implemented and stays unevaluated.
        if let Expr::Real(order) = &args[0]
          && *order == -2.0
          && let Some(z) = crate::functions::math_ast::try_eval_to_f64(&args[1])
          && z >= 0.0
        {
          return Ok(Expr::Real(log_gamma_integral(z)));
        }
        return Ok(
          polygamma_order(&args[0])
            .and_then(|n| polygamma_inexact(n, &args[0], &args[1]))
            .unwrap_or_else(|| unevaluated("PolyGamma", args)),
        );
      }
      _ => {
        return Ok(unevaluated("PolyGamma", args));
      }
    },
    _ => {
      return Err(InterpreterError::EvaluationError(
        "PolyGamma expects 1 or 2 arguments".into(),
      ));
    }
  };

  if n_val < 0 {
    // `PolyGamma[-1, x]` is the logarithm of the gamma function, and the
    // further integrals start at zero.
    if n_val == -1 {
      return crate::evaluator::evaluate_expr_to_expr(&call1(
        "LogGamma",
        z_expr.clone(),
      ));
    }
    if matches!(z_expr, Expr::Integer(0)) {
      return Ok(Expr::Integer(0));
    }
    if n_val == -2
      && let Expr::Real(z) = z_expr
      && *z >= 0.0
    {
      return Ok(Expr::Real(log_gamma_integral(*z)));
    }
    return Ok(unevaluated("PolyGamma", args));
  }
  let n = n_val as usize;

  // Check for poles: z = 0 or negative integer
  if let Expr::Integer(z) = z_expr
    && *z <= 0
  {
    return Ok(id_expr("ComplexInfinity"));
  }

  match z_expr {
    // Past the machine integers the partial sums are out of reach: an odd
    // order is n! Zeta[n + 1, z], any other stays as it is.
    Expr::Integer(z) if *z > 0 && i64::try_from(*z).is_err() => {
      if n % 2 == 1 {
        let form = times2(
          call1("Factorial", Expr::Integer(n as i128)),
          call("Zeta", vec![Expr::Integer(n as i128 + 1), z_expr.clone()]),
        );
        return crate::evaluator::evaluate_expr_to_expr(&form);
      }
      Ok(call(
        "PolyGamma",
        vec![Expr::Integer(n as i128), z_expr.clone()],
      ))
    }
    Expr::Integer(z) if *z > 0 => {
      let z = *z as usize;
      if n == 0 {
        // Digamma at positive integer: psi(z) = H_{z-1} - EulerGamma
        return Ok(polygamma_digamma_integer(z));
      }
      if n % 2 == 1 {
        // Odd n: exact result via Zeta (n+1 is even)
        if let Some(expr) = polygamma_odd_integer(n, z) {
          return Ok(expr);
        }
      }
      // Even n >= 2: return unevaluated (involves odd Zeta values)
      Ok(call(
        "PolyGamma",
        vec![Expr::Integer(n as i128), Expr::Integer(z as i128)],
      ))
    }
    Expr::Real(_) | Expr::BigFloat(..) => Ok(
      polygamma_inexact(n, &Expr::Integer(n as i128), z_expr)
        .unwrap_or_else(|| unevaluated("PolyGamma", args)),
    ),
    // Negative rational z with n >= 1: the reflection formula
    // ψ⁽ⁿ⁾(z) = (-1)ⁿ ψ⁽ⁿ⁾(1 - z) - π dⁿ/dzⁿ cot(πz), as wolframscript does
    // (PolyGamma[1, -1/3] -> (4*Pi^2)/3 - PolyGamma[1, 4/3]). It leaves
    // the digamma function itself alone (PolyGamma[0, -1/2] stays).
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational"
        && n >= 1
        && matches!(&rargs[0], Expr::Integer(p) if *p < 0) =>
    {
      polygamma_reflection(n, z_expr)
    }
    // Half-integer z (Rational[odd, 2]) with odd n >= 1: use the
    // polygamma-Hurwitz relation PolyGamma[n, z] = (-1)^(n+1) n! Zeta[n+1, z].
    // For odd n, n+1 is even so Zeta[n+1, half-integer] reduces to a closed
    // pi-power form; (-1)^(n+1) = 1. Even n gives an odd Zeta value (no closed
    // form), so leave those unevaluated like wolframscript.
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational"
        && rargs.len() == 2
        && matches!(&rargs[1], Expr::Integer(2))
        && matches!(&rargs[0], Expr::Integer(p) if p % 2 != 0)
        && n >= 1
        && n % 2 == 1 =>
    {
      let hz =
        hurwitz_zeta_ast(&[Expr::Integer((n + 1) as i128), z_expr.clone()])?;
      // n! (the sign factor is +1 for odd n). Keep the product un-distributed
      // so e.g. PolyGamma[3, 3/2] prints 6*(-16 + Pi^4/6) like wolframscript.
      let factorial: i128 = (1..=n as i128).product();
      let product = times2(Expr::Integer(factorial), hz);
      crate::evaluator::evaluate_expr_to_expr(&product)
    }
    _ => {
      // Symbolic: return unevaluated in 2-arg form
      Ok(call(
        "PolyGamma",
        if args.len() == 1 {
          vec![Expr::Integer(0), args[0].clone()]
        } else {
          args.to_vec()
        },
      ))
    }
  }
}

/// `(-1)ⁿ PolyGamma[n, 1 - z] - π dⁿ/dzⁿ cot(πz)` for `n ≥ 1`. The
/// derivative is taken symbolically at a fresh variable and then evaluated
/// at `z`, so its form follows `D` and `Csc`/`Cot` at rational multiples of
/// π, as wolframscript's does (`Pi^2/(5/8 - Sqrt[5]/8)` for `z = -1/5`).
fn polygamma_reflection(n: usize, z: &Expr) -> Result<Expr, InterpreterError> {
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let t = crate::functions::scoping::unique_symbol("t");
  let derivative = eval(&call(
    "D",
    vec![
      call1("Cot", times2(id_expr("Pi"), id_expr(&t))),
      Expr::List(vec![id_expr(&t), Expr::Integer(n as i128)].into()),
    ],
  ))?;
  let at_z = crate::syntax::substitute_variable(&derivative, &t, z);
  let constant = times2(times2(Expr::Integer(-1), id_expr("Pi")), at_z);
  let sign = if n.is_multiple_of(2) { 1 } else { -1 };
  let reflected = times2(
    Expr::Integer(sign),
    call(
      "PolyGamma",
      vec![
        Expr::Integer(n as i128),
        plus2(Expr::Integer(1), times2(Expr::Integer(-1), z.clone())),
      ],
    ),
  );
  eval(&plus2(constant, reflected))
}

/// `PolyGamma[n, z]` when the order or the argument is inexact: an
/// arbitrary-precision result when either is a `BigFloat` (at the lower of
/// their precisions, the argument's tag reduced by the condition number
/// `|z ψ⁽ⁿ⁺¹⁾(z) / ψ⁽ⁿ⁾(z)|`), a machine real otherwise. The non-positive
/// integers are poles, where it is `ComplexInfinity` rather than the real
/// infinity the series would diverge to.
fn polygamma_inexact(n: usize, order: &Expr, z: &Expr) -> Option<Expr> {
  let zf = crate::functions::math_ast::try_eval_to_f64(z)?;
  if zf <= 0.0 && zf.fract() == 0.0 {
    return Some(id_expr("ComplexInfinity"));
  }
  let prec_of = |e: &Expr| match e {
    Expr::BigFloat(_, p) => Some(*p),
    _ => None,
  };
  match (prec_of(order), prec_of(z)) {
    (None, None) => polygamma_f64(n, zf).map(Expr::Real),
    (order_prec, z_prec) => {
      let prec = order_prec
        .into_iter()
        .chain(z_prec)
        .fold(f64::INFINITY, f64::min);
      let call_expr =
        call("PolyGamma", vec![Expr::Integer(n as i128), z.clone()]);
      let result =
        crate::functions::math_ast::n_eval_arbitrary(&call_expr, prec).ok()?;
      let Expr::BigFloat(digits, _) = &result else {
        return None;
      };
      let prec_out = match z_prec {
        Some(p) if p <= prec => {
          let cond =
            (zf * polygamma_f64(n + 1, zf)? / polygamma_f64(n, zf)?).abs();
          if cond > 0.0 && cond.is_finite() {
            prec - cond.log10()
          } else {
            prec
          }
        }
        _ => prec,
      };
      Some(Expr::BigFloat(digits.clone(), prec_out))
    }
  }
}

/// Build digamma at positive integer: H_{z-1} - EulerGamma
fn polygamma_digamma_integer(z: usize) -> Expr {
  let euler = id_expr("EulerGamma");
  if z == 1 {
    // H_0 = 0, so result is -EulerGamma
    return times2(Expr::Integer(-1), euler);
  }
  // H_{z-1} = Σ_{k=1}^{z-1} 1/k, exact for any z (it soon outgrows i128).
  match harmonic_number(z - 1, 1) {
    Some(h) => minus2(h, euler),
    None => call("PolyGamma", vec![Expr::Integer(z as i128)]),
  }
}

/// The exact generalized harmonic number Σ_{k=1}^{n} 1/k^r.
fn harmonic_number(n: usize, r: usize) -> Option<Expr> {
  crate::evaluator::evaluate_function_call_ast(
    "HarmonicNumber",
    &[Expr::Integer(n as i128), Expr::Integer(r as i128)],
  )
  .ok()
  .filter(|h| !matches!(h, Expr::FunctionCall { name, .. } if name == "HarmonicNumber"))
}

/// Build exact PolyGamma[n, z] for odd n >= 1 and positive integer z.
/// Returns n! * (zeta(n+1) - partial_sum)
fn polygamma_odd_integer(n: usize, z: usize) -> Option<Expr> {
  // Get zeta(n+1) as a symbolic expression (raw, not multiplied by n!)
  let zeta_expr = zeta_positive_even(n + 1);

  // Compute n!
  let mut nfact: i128 = 1;
  for i in 2..=n {
    nfact = nfact.checked_mul(i as i128)?;
  }

  if z == 1 {
    // No partial sum. Result = n! * zeta(n+1)
    // Need to multiply the coefficient of zeta by n!
    return polygamma_multiply_zeta_by_nfact(n + 1, nfact);
  }

  // Partial sum Σ_{k=1}^{z-1} 1/k^{n+1}, exact for any z.
  let partial_sum = harmonic_number(z - 1, n + 1)?;

  // Inner expression: Plus[-partial_sum, zeta(n+1)]
  let neg_ps = crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[Expr::Integer(-1), partial_sum],
  )
  .ok()?;
  let inner = plus(vec![neg_ps, zeta_expr]);

  if nfact == 1 {
    // n = 1: just the inner expression
    Some(inner)
  } else {
    // n >= 3: Times[n!, inner]
    Some(times2(Expr::Integer(nfact), inner))
  }
}

/// Multiply zeta(2n) coefficient by n! and build the expression
fn polygamma_multiply_zeta_by_nfact(two_n: usize, nfact: i128) -> Option<Expr> {
  let (b_num, b_den) = bernoulli_number(two_n)?;
  if b_num == 0 {
    return None;
  }

  // Same as zeta_positive_even but multiply by nfact
  let mut num = b_num.abs().checked_mul(nfact)?;
  let mut den = b_den.abs();

  // Multiply by 2^(2n-1)
  for _ in 0..(two_n - 1) {
    num = num.checked_mul(2)?;
    (num, den) = rat_reduce(num, den);
  }

  // Divide by (2n)!
  for k in 1..=two_n {
    den = den.checked_mul(k as i128)?;
    (num, den) = rat_reduce(num, den);
  }

  let pi_power = pow2(id_expr("Pi"), Expr::Integer(two_n as i128));

  if num == 1 && den == 1 {
    Some(pi_power)
  } else if num == 1 {
    Some(div2(pi_power, Expr::Integer(den)))
  } else if den == 1 {
    Some(times2(Expr::Integer(num), pi_power))
  } else {
    Some(div2(
      times2(Expr::Integer(num), pi_power),
      Expr::Integer(den),
    ))
  }
}

// ─── Number Theory Functions ─────────────────────────────────────

/// LerchPhi[z, s, a] - Lerch transcendent Φ(z, s, a) = Σ_{k=0}^∞ z^k / (k+a)^s
pub fn lerch_phi_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() > 3 {
    return lerch_phi_with_options(args);
  }
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "LerchPhi expects exactly 3 arguments".into(),
    ));
  }

  let z = &args[0];
  let s = &args[1];
  let a = &args[2];

  // Special case: z = 0 → a^(-s). Numericize only when an argument is inexact
  // (a machine number); exact arguments give the exact power
  // (e.g. LerchPhi[0, 2, 3] -> 1/9, LerchPhi[0.0, 2, 3] -> 0.1111...).
  if is_expr_zero(z) {
    // At a = 0 the only term left is the singular one, which is left out.
    if is_expr_zero(a) && try_eval_to_f64(s).is_some_and(|s| s > 0.0) {
      let inexact = contains_float(z) || contains_float(a) || contains_float(s);
      return Ok(if inexact {
        Expr::Real(0.0)
      } else {
        Expr::Integer(0)
      });
    }
    if (contains_float(z) || contains_float(a) || contains_float(s))
      && let (Some(af), Some(sf)) = (try_eval_to_f64(a), try_eval_to_f64(s))
    {
      return Ok(Expr::Real(af.powf(-sf)));
    }
    // Evaluate the full a^(-s) expression so the exponent Times[-1, s] folds
    // (e.g. 3^(-2) -> 1/9) instead of staying a literal Power.
    return crate::evaluator::evaluate_expr_to_expr(&pow2(
      a.clone(),
      neg(s.clone()),
    ));
  }

  if matches!(z, Expr::Integer(-1))
    && let Expr::Integer(order) = s
    && let Some(value) =
      crate::functions::infinite_sums::rational_alternating_zeta(*order, a)
  {
    return if matches!(a, Expr::Integer(_)) {
      crate::evaluator::evaluate_function_call_ast("Expand", &[value])
    } else {
      Ok(value)
    };
  }

  // From an integer `a` on, the series is that of the polylogarithm without
  // its first terms.
  if let (Expr::Integer(order), Expr::Integer(start @ 2..=200)) = (s, a)
    && *order != 0
    && !contains_float(z)
    && !matches!(z, Expr::Integer(1 | -1))
  {
    use crate::functions::primitive_rules::form;
    let mut terms = vec![form("PolyLog[s$, z$]/z$", &[("s$", s), ("z$", z)])];
    for k in 0..start - 1 {
      terms.push(form(
        "-z$^k$/(k$ + 1)^s$",
        &[("s$", s), ("z$", z), ("k$", &Expr::Integer(k))],
      ));
    }
    return crate::evaluator::evaluate_expr_to_expr(&times2(
      pow2(z.clone(), Expr::Integer(1 - start)),
      plus(terms),
    ));
  }
  if matches!(s, Expr::Integer(1))
    && matches!(z, Expr::Identifier(_))
    && matches!(a, Expr::FunctionCall { name, args } if name == "Rational"
      && matches!(args[..], [Expr::Integer(1), Expr::Integer(2)]))
  {
    return Ok(crate::functions::primitive_rules::form(
      "2 ArcTanh[Sqrt[z$]]/Sqrt[z$]",
      &[("z$", z)],
    ));
  }

  // At a root of unity 1 or -1 and an integer order above 1, the Hurwitz zeta
  // function without its singular term.
  if let Expr::Integer(order) = s
    && *order > 1
    && matches!(a, Expr::Identifier(_))
    && matches!(z, Expr::Integer(1 | -1))
  {
    let template = if matches!(z, Expr::Integer(1)) {
      "Zeta[s$, a$, IncludeSingularTerm -> False]"
    } else {
      "Zeta[s$, a$/2, IncludeSingularTerm -> False]/2^s$
        - Zeta[s$, (1 + a$)/2, IncludeSingularTerm -> False]/2^s$"
    };
    return Ok(crate::functions::primitive_rules::form(
      template,
      &[("s$", s), ("a$", a)],
    ));
  }

  // A negative integer s = -k and a non-integer a: the series
  // sum (n + a)^k z^n is rational in z,
  //   a^k + (sum_{j=1}^{k+1} c_j z^j) / (1 - z)^(k+1),
  //   c_j = Expand[sum_{i<j} (-1)^i Binomial[k+1, i] (j - i + a)^k].
  if let Expr::Integer(neg_k) = s
    && (-200..0).contains(neg_k)
    && !matches!(a, Expr::Integer(_) | Expr::BigInteger(_))
    && !contains_float(z)
    && !contains_float(a)
  {
    use crate::evaluator::evaluate_function_call_ast as ev;
    // The series diverges at z = 1.
    if matches!(z, Expr::Integer(1)) {
      return Ok(Expr::Identifier("ComplexInfinity".to_string()));
    }
    let k = -*neg_k;
    let mut terms = Vec::new();
    for j in 1..=k + 1 {
      let mut c = Vec::new();
      for i in 0..j {
        let binom = ev("Binomial", &[Expr::Integer(k + 1), Expr::Integer(i)])?;
        let sign = if i % 2 == 0 { 1 } else { -1 };
        let base = ev("Plus", &[Expr::Integer(j - i), a.clone()])?;
        c.push(ev(
          "Times",
          &[
            Expr::Integer(sign),
            binom,
            ev("Power", &[base, Expr::Integer(k)])?,
          ],
        )?);
      }
      let c = ev("Expand", &[ev("Plus", &c)?])?;
      terms.push(ev(
        "Times",
        &[c, ev("Power", &[z.clone(), Expr::Integer(j)])?],
      )?);
    }
    let numerator = ev("Plus", &terms)?;
    let denominator = ev(
      "Power",
      &[
        ev("Subtract", &[Expr::Integer(1), z.clone()])?,
        Expr::Integer(k + 1),
      ],
    )?;
    return ev(
      "Plus",
      &[
        ev("Power", &[a.clone(), Expr::Integer(k)])?,
        ev("Divide", &[numerator, denominator])?,
      ],
    );
  }

  // LerchPhi[z, 0, a] = 1/(1 - z): the series Σ_k z^k/(k+a)^0 is the geometric
  // series, independent of a. z = 0 is handled above.
  if is_expr_zero(s) {
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      Expr::Integer(1),
      minus2(Expr::Integer(1), z.clone()),
    ));
  }

  // LerchPhi[z, s, 0] = PolyLog[s, z]: the singular k = 0 term is left out
  // and the rest is Σ_{k≥1} z^k/k^s.
  if matches!(a, Expr::Integer(0)) {
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "PolyLog",
      vec![s.clone(), z.clone()],
    ));
  }

  // A non-positive integer a = -n with a positive integer order s (or a
  // negative one at a rational z, where the result is a rational number): the
  // singular k = n term is left out, the terms before it are finite and the
  // tail is a polylogarithm,
  // LerchPhi[z, s, -n] = Sum[z^k/(n - k)^s, {k, 0, n - 1}] + z^n PolyLog[s, z],
  // e.g. LerchPhi[2, 3, -4] = 14843/1728 + 16 PolyLog[3, 2].
  if let (Expr::Integer(a_int), Expr::Integer(s_int)) = (a, s)
    && *a_int <= 0
    && *a_int > -1000
    && (*s_int >= 1
      || (*s_int < 0
        && (matches!(z, Expr::Integer(_))
          || matches!(z, Expr::FunctionCall { name, .. } if name == "Rational"))))
  {
    let n = -*a_int;
    let mut terms: Vec<Expr> = (0..n)
      .map(|k| {
        times2(
          pow2(z.clone(), Expr::Integer(k)),
          pow2(Expr::Integer(n - k), Expr::Integer(-*s_int)),
        )
      })
      .collect();
    terms.push(times2(
      pow2(z.clone(), Expr::Integer(n)),
      call("PolyLog", vec![s.clone(), z.clone()]),
    ));
    return crate::evaluator::evaluate_expr_to_expr(&plus(terms));
  }

  // LerchPhi[z, s, 1] = PolyLog[s, z] / z (for z != 0, which the z = 0 case
  // above has already handled). Delegating to PolyLog reproduces
  // wolframscript's exact closed forms — e.g. LerchPhi[1/2, 2, 1] ->
  // 2 (Pi^2/12 - Log[2]^2/2), LerchPhi[1/3, 2, 1] -> 3 PolyLog[2, 1/3],
  // LerchPhi[z, s, 1] -> PolyLog[s, z]/z — as well as its numeric values,
  // instead of always floatifying.
  if matches!(a, Expr::Integer(1)) {
    let polylog = crate::evaluator::evaluate_function_call_ast(
      "PolyLog",
      &[s.clone(), z.clone()],
    )?;
    return crate::evaluator::evaluate_expr_to_expr(&div2(polylog, z.clone()));
  }

  // z = 1: LerchPhi[1, s, a] == HurwitzZeta[s, a]. Delegate for exact s and a
  // so the result stays exact (e.g. LerchPhi[1, 2, 1] -> Pi^2/6) instead of
  // being floatified, matching wolframscript.
  //
  // The delegation is restricted to the regime where Woxi's HurwitzZeta closed
  // form coincides with wolframscript's LerchPhi output: s an even integer
  // (always a Pi^(2k) closed form) or a in {1, 2} (Zeta[s] / -1 + Zeta[s]).
  // For odd s with a >= 3 wolframscript keeps a generalized-Zeta form, and
  // a <= 0 / s <= 1 diverge, so those stay on the existing paths.
  let is_exact_number = |e: &Expr| -> bool {
    matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(e, Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2)
  };
  let s_is_even_int = matches!(s, Expr::Integer(n) if *n % 2 == 0);
  let a_is_1_or_2 = matches!(a, Expr::Integer(1 | 2));
  if matches!(z, Expr::Integer(1))
    && is_exact_number(s)
    && is_exact_number(a)
    && try_eval_to_f64(s).is_some_and(|v| v > 1.0)
    && try_eval_to_f64(a).is_some_and(|v| v > 0.0)
    && (s_is_even_int || a_is_1_or_2)
  {
    let hz = crate::evaluator::evaluate_function_call_ast(
      "HurwitzZeta",
      &[s.clone(), a.clone()],
    )?;
    // Only use the closed form if HurwitzZeta actually simplified; if it
    // stayed unevaluated (e.g. a half-integer a Woxi doesn't close-form), fall
    // through to the existing numeric paths rather than emit HurwitzZeta[...].
    if !matches!(&hz, Expr::FunctionCall { name, .. } if name == "HurwitzZeta")
    {
      return Ok(hz);
    }
  }

  // Numeric evaluation.
  //   |z| < 1: wolframscript keeps exact arguments symbolic (there is no
  //     elementary closed form), so numericize only when an argument is
  //     inexact (or N[...] made it so).
  //   z == 1: wolframscript returns a HurwitzZeta-type closed form; Woxi
  //     cannot always produce it (e.g. LerchPhi[1, 2, 1/4] = π² + 8 Catalan),
  //     so fall back to the numeric value even for exact arguments.
  //   |z| > 1/2 off the branch cut [1, ∞) with a > 0: the series converges
  //     slowly (or diverges for |z| ≥ 1), so use the analytic continuation.
  if (contains_float(z) || contains_float(s) || contains_float(a))
    && let (Some(zc), Some(sf), Some(af)) = (
      try_extract_complex_float(z),
      try_eval_to_f64(s),
      try_eval_to_f64(a),
    )
    && c_abs(zc) > 0.5
    && let Some((re, im)) = lerch_phi_continued(zc, sf, af)
  {
    return Ok(if zc.1 == 0.0 {
      Expr::Real(re)
    } else {
      build_complex_float_expr(re, im)
    });
  }
  if let (Some(zf), Some(sf), Some(af)) =
    (try_eval_to_f64(z), try_eval_to_f64(s), try_eval_to_f64(a))
  {
    let inexact = contains_float(z) || contains_float(s) || contains_float(a);
    let z_is_one = (zf - 1.0).abs() < 1e-16 && sf > 1.0;
    let in_unit_disc = zf.abs() < 1.0;
    if z_is_one || (in_unit_disc && inexact) {
      let result = lerch_phi_numeric(zf, sf, af);
      if result.is_finite() {
        return Ok(Expr::Real(result));
      }
    }
  }

  // Analytic continuation for real z > 1, integer s ≥ 1, real a.
  // The series Σ z^k/(k+a)^s diverges, but the value is well-defined via
  // PV integral plus the iπ·residue at t = ln z. Wolfram's convention
  // for the recurrence uses `|a|^(-s)` (rather than `a^(-s)`) so that
  // both even- and odd-s cases line up with their numerical output.
  if (contains_float(z) || contains_float(s) || contains_float(a))
    && let (Some(zf), Some(sf), Some(af)) =
      (try_eval_to_f64(z), try_eval_to_f64(s), try_eval_to_f64(a))
    && zf > 1.0
    && (sf - sf.round()).abs() < 1e-12
    && (1.0..=30.0).contains(&sf)
  {
    let s_int = sf.round() as i32;
    if let Some((re, im)) = lerch_phi_z_gt_1(zf, s_int, af) {
      return Ok(complex_real(re, im));
    }
  }

  // A complex argument on or inside the unit circle with a whole-number
  // shift a ≥ 0 reduces to the polylogarithm:
  // Φ(z, s, a) = z^-a (Li_s(z) - Σ_{n=1}^{a-1} z^n/n^s), Φ(z, s, 0) = Li_s(z).
  if (contains_float(z) || contains_float(s) || contains_float(a))
    && let (Some(zc), Some(sf), Some(af)) = (
      try_extract_complex_float(z),
      try_eval_to_f64(s),
      try_eval_to_f64(a),
    )
    && zc.1 != 0.0
    && af >= 0.0
    && af.fract() == 0.0
    && af <= 64.0
    && let Some(li) = crate::functions::math_ast::polylog_complex(sf, zc)
  {
    type C = (f64, f64);
    let mul = |x: C, y: C| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
    let k = af as usize;
    let mut value = li;
    let mut zn: C = (1.0, 0.0);
    for n in 1..k {
      zn = mul(zn, zc);
      let w = (n as f64).powf(-sf);
      value = (value.0 - zn.0 * w, value.1 - zn.1 * w);
    }
    if k >= 1 {
      // Divide by z^a.
      let za = mul(zn, zc);
      let d = za.0 * za.0 + za.1 * za.1;
      value = (
        (value.0 * za.0 + value.1 * za.1) / d,
        (value.1 * za.0 - value.0 * za.1) / d,
      );
    }
    return Ok(build_complex_float_expr(value.0, value.1));
  }

  // Symbolic: return unevaluated
  Ok(unevaluated("LerchPhi", args))
}

/// LerchPhi[z, s, a, opts] with the options DoublyInfinite and
/// IncludeSingularTerm (both False by default).
///   IncludeSingularTerm -> True keeps the k = -a term at a non-positive
///   integer a: it is infinite for Re[s] > 0 (ComplexInfinity), 1 for s = 0
///   (so the sum is 1/(1 - z)), indeterminate for Re[s] = 0 otherwise, and 0
///   for Re[s] < 0 (no change).
///   DoublyInfinite -> True sums over all integers k, adding
///   Sum[z^-k/((a - k)^2)^(s/2), {k, 1, Infinity}] = LerchPhi[1/z, s, 1 - a]/z;
///   this is only evaluated numerically.
fn lerch_phi_with_options(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let symbolic = || Ok(unevaluated("LerchPhi", args));
  let mut doubly_infinite = false;
  let mut singular_term = false;
  for opt in &args[3..] {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = opt
    else {
      return symbolic();
    };
    let value = match replacement.as_ref() {
      Expr::Identifier(v) if v == "True" => true,
      Expr::Identifier(v) if v == "False" => false,
      _ => return symbolic(),
    };
    match pattern.as_ref() {
      Expr::Identifier(o) if o == "DoublyInfinite" => doubly_infinite = value,
      Expr::Identifier(o) if o == "IncludeSingularTerm" => {
        singular_term = value;
      }
      _ => return symbolic(),
    }
  }
  let (z, s, a) = (&args[0], &args[1], &args[2]);

  if singular_term {
    let a_is_nonpositive_integer = match a {
      Expr::Integer(n) => *n <= 0,
      Expr::Real(f) => *f <= 0.0 && f.fract() == 0.0,
      _ => false,
    };
    if a_is_nonpositive_integer {
      let re_s = try_extract_complex_float(s).map(|(re, _)| re);
      let s_is_zero = matches!(s, Expr::Integer(0))
        || matches!(s, Expr::Real(f) if *f == 0.0);
      match re_s {
        _ if s_is_zero => {
          return crate::evaluator::evaluate_expr_to_expr(&div2(
            Expr::Integer(1),
            minus2(Expr::Integer(1), z.clone()),
          ));
        }
        Some(re) if re > 0.0 => return Ok(id_expr("ComplexInfinity")),
        Some(0.0) => return Ok(id_expr("Indeterminate")),
        Some(_) => {}
        None => return symbolic(),
      }
    }
  }

  let base = lerch_phi_ast(&args[..3])?;
  if !doubly_infinite {
    if matches!(&base, Expr::FunctionCall { name, .. } if name == "LerchPhi") {
      return symbolic();
    }
    return Ok(base);
  }

  let inexact = contains_float(z) || contains_float(s) || contains_float(a);
  if !inexact || is_expr_zero(z) {
    return symbolic();
  }
  let reflected = lerch_phi_ast(&[
    div2(Expr::Integer(1), z.clone()),
    s.clone(),
    minus2(Expr::Integer(1), a.clone()),
  ])?;
  let total = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
    base,
    div2(reflected, z.clone()),
  ]))?;
  if matches!(total, Expr::Real(_))
    || try_extract_complex_float(&total).is_some()
  {
    return Ok(total);
  }
  symbolic()
}

/// HurwitzLerchPhi[z, s, a] - the Hurwitz-Lerch transcendent
/// Sum_{k=0}^inf z^k / (k + a)^s. It coincides with LerchPhi everywhere except
/// at a non-positive integer `a`, where the singular k = -a term is included
/// and the value is ComplexInfinity (LerchPhi instead omits that term).
pub fn hurwitz_lerch_phi_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let symbolic = || Ok(unevaluated("HurwitzLerchPhi", args));
  if args.len() != 3 {
    return symbolic();
  }
  // A non-positive integer third argument makes the k = -a term 0^-s,
  // which diverges for s > 0 and vanishes for s < 0 (leaving LerchPhi).
  if let Expr::Integer(a) = &args[2]
    && *a <= 0
    && !try_eval_to_f64(&args[1]).is_some_and(|s| s < 0.0)
  {
    return Ok(id_expr("ComplexInfinity"));
  }
  // z = -1 splits the alternating sum by parity of k:
  // 2^-s HurwitzZeta[s, a/2] - 2^-s HurwitzZeta[s, (1 + a)/2].
  if matches!(&args[0], Expr::Integer(-1)) {
    let (s, a) = (&args[1], &args[2]);
    if let Expr::Integer(order) = s
      && let Some(value) =
        crate::functions::infinite_sums::rational_alternating_zeta(*order, a)
    {
      return if matches!(a, Expr::Integer(_)) {
        crate::evaluator::evaluate_function_call_ast("Expand", &[value])
      } else {
        Ok(value)
      };
    }
    match s {
      Expr::Integer(0) => return Ok(make_rational(1, 2)),
      // The two halves have poles that cancel.
      Expr::Integer(1) if !matches!(a, Expr::Real(_)) => return symbolic(),
      Expr::Integer(1) => {
        let half = |e: Expr| {
          call(
            "PolyGamma",
            vec![Expr::Integer(0), times2(make_rational(1, 2), e)],
          )
        };
        return crate::evaluator::evaluate_expr_to_expr(&times2(
          make_rational(1, 2),
          minus2(half(plus2(Expr::Integer(1), a.clone())), half(a.clone())),
        ));
      }
      _ => {}
    }
    let two_s = pow2(Expr::Integer(2), times2(Expr::Integer(-1), s.clone()));
    let half = |e: Expr| times2(make_rational(1, 2), e);
    let result = plus(vec![
      times2(
        two_s.clone(),
        call("HurwitzZeta", vec![s.clone(), half(a.clone())]),
      ),
      times(vec![
        Expr::Integer(-1),
        two_s,
        call(
          "HurwitzZeta",
          vec![s.clone(), half(plus2(Expr::Integer(1), a.clone()))],
        ),
      ]),
    ]);
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  if matches!(&args[0], Expr::Integer(1))
    && matches!(&args[1], Expr::Integer(s) if *s > 1)
  {
    return crate::evaluator::evaluate_function_call_ast(
      "HurwitzZeta",
      &args[1..],
    );
  }
  // Otherwise delegate to LerchPhi; keep the HurwitzLerchPhi head when LerchPhi
  // itself stays unevaluated.
  let result = lerch_phi_ast(args)?;
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "LerchPhi") {
    return symbolic();
  }
  Ok(result)
}

/// Build a `Plus[Real, Times[Real, I]]` for downstream formatting.
fn complex_real(re: f64, im: f64) -> Expr {
  if im == 0.0 {
    return Expr::Real(re);
  }
  plus(vec![
    Expr::Real(re),
    times(vec![Expr::Real(im), id_expr("I")]),
  ])
}

/// LerchPhi(z, s, a) for real z > 1, integer s ≥ 1, real a (and a + k
/// non-zero for all integers k ≥ 0). Returns the (real, imaginary)
/// pair Wolfram prints.
fn lerch_phi_z_gt_1(z: f64, s: i32, a: f64) -> Option<(f64, f64)> {
  if z <= 1.0 || s < 1 {
    return None;
  }
  // Walk a up by integer steps until it lands strictly inside (0, 1].
  // Each shift contributes `|a + k|^(-s) · z^k` to the boundary sum.
  let target_a = 1.0 - (1.0 - a).fract();
  let mut shifts = 0i32;
  let mut a_shift = a;
  let mut boundary_real = 0.0_f64;
  let mut z_pow = 1.0_f64;
  while a_shift <= 0.0 {
    if a_shift.fract().abs() < 1e-12 {
      // Hit a non-positive integer pole — undefined.
      return None;
    }
    boundary_real += z_pow * a_shift.abs().powi(-s);
    a_shift += 1.0;
    z_pow *= z;
    shifts += 1;
    if shifts > 50 {
      return None;
    }
  }
  // a_shift is now > 0. Compute LerchPhi(z, s, a_shift) via PV
  // integral + iπ·residue.
  let (re_pos, im_pos) = lerch_phi_pv(z, s, a_shift)?;
  let re = boundary_real + z_pow * re_pos;
  let im = z_pow * im_pos;
  // Eat the synthesized variable so rustc doesn't complain about `target_a`.
  let _ = target_a;
  Some((re, im))
}

/// LerchPhi(z, s, a) with a > 0, z > 1 real, integer s. Returns the
/// principal-value integral as the real part and the residue
/// contribution as the imaginary part.
fn lerch_phi_pv(z: f64, s: i32, a: f64) -> Option<(f64, f64)> {
  if a <= 0.0 || z <= 1.0 || s < 1 {
    return None;
  }
  let ln_z = z.ln();
  let gamma_s = (1..s).map(|i| i as f64).product::<f64>().max(1.0);
  // The integrand has a simple pole at t = ln(z) with residue
  //   h(ln z) = (ln z)^(s−1) · e^(−a·ln z) = (ln z)^(s−1) · z^(−a).
  let h = |t: f64| t.powi(s - 1) * (-a * t).exp();
  let h_lnz = h(ln_z);
  // Subtract the singular part: g(t) = integrand(t) - h(ln z)/(t - ln z).
  // g is smooth at t = ln z (use Taylor expansion in a small window).
  let h_prime_lnz =
    (-a * ln_z).exp() * ln_z.powi(s - 2) * (((s - 1) as f64) - a * ln_z);
  let g = |t: f64| -> f64 {
    let delta = t - ln_z;
    if delta.abs() < 1e-4 {
      // 1/(1 − z e^(−t)) = 1/[(t − ln z)(1 − (t − ln z)/2 + …)]
      //                 = 1/(t − ln z) + 1/2 + (t − ln z)/12 + …
      // ⇒ integrand − h(ln z)/(t − ln z)
      //   = (h(t) − h(ln z))/(t − ln z) + h(t)·(1/2 + (t − ln z)/12 + …)
      //   → h'(ln z) + h(ln z)/2 as t → ln z.
      h_prime_lnz + h_lnz / 2.0
    } else {
      let denom = 1.0 - z * (-t).exp();
      h(t) / denom - h_lnz / delta
    }
  };
  let t_max = (50.0 + 10.0 / a).min(200.0);
  let int_g = gauss_legendre_integrate_lerch(0.0, t_max, &g);
  let re = (int_g + h_lnz * ((t_max - ln_z) / ln_z).ln()) / gamma_s;
  let im = -std::f64::consts::PI * ln_z.powi(s - 1) * z.powf(-a) / gamma_s;
  Some((re, im))
}

/// 64-point Gauss-Legendre on `[lo, hi]`, with a fixed local node table.
fn gauss_legendre_integrate_lerch<F: Fn(f64) -> f64>(
  lo: f64,
  hi: f64,
  f: &F,
) -> f64 {
  let nodes = lerch_gl_nodes();
  let half = (hi - lo) * 0.5;
  let mid = f64::midpoint(lo, hi);
  let mut sum = 0.0;
  for (t, w) in nodes {
    let x = mid + half * t;
    sum += w * f(x);
  }
  half * sum
}

fn lerch_gl_nodes() -> &'static [(f64, f64)] {
  use std::sync::OnceLock;
  static NODES: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
  NODES.get_or_init(|| {
    let n = 64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
      let mut x =
        -(std::f64::consts::PI * (4 * i + 3) as f64 / (4 * n + 2) as f64).cos();
      for _ in 0..100 {
        let (p, dp) = legendre_p_dp(n, x);
        let dx = -p / dp;
        x += dx;
        if dx.abs() < 1e-16 {
          break;
        }
      }
      let (_, dp) = legendre_p_dp(n, x);
      let w = 2.0 / ((1.0 - x * x) * dp * dp);
      out.push((x, w));
    }
    out
  })
}

fn legendre_p_dp(n: usize, x: f64) -> (f64, f64) {
  let mut p0 = 1.0;
  let mut p1 = x;
  for k in 1..n {
    let pk = ((2 * k + 1) as f64 * x * p1 - k as f64 * p0) / ((k + 1) as f64);
    p0 = p1;
    p1 = pk;
  }
  let dp = (n as f64) * (x * p1 - p0) / (x * x - 1.0);
  (p1, dp)
}

type Cplx = (f64, f64);

fn c_mul(x: Cplx, y: Cplx) -> Cplx {
  (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0)
}

fn c_div(x: Cplx, y: Cplx) -> Cplx {
  let d = y.0 * y.0 + y.1 * y.1;
  ((x.0 * y.0 + x.1 * y.1) / d, (x.1 * y.0 - x.0 * y.1) / d)
}

fn c_scale(x: Cplx, f: f64) -> Cplx {
  (x.0 * f, x.1 * f)
}

fn c_add(x: Cplx, y: Cplx) -> Cplx {
  (x.0 + y.0, x.1 + y.1)
}

fn c_abs(x: Cplx) -> f64 {
  x.0.hypot(x.1)
}

/// Adaptive 15-point Gauss-Kronrod quadrature of a complex integrand.
fn gauss_kronrod_complex(
  f: &dyn Fn(f64) -> Cplx,
  lo: f64,
  hi: f64,
  tol: f64,
  depth: u32,
) -> Cplx {
  const XK: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
  ];
  const WK: [f64; 8] = [
    0.022_935_322_010_529_22,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_2,
    0.140_653_259_715_525_9,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_8,
  ];
  // Gauss weights for the odd-indexed Kronrod nodes (and the center).
  const WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
  ];
  let center = f64::midpoint(lo, hi);
  let half = 0.5 * (hi - lo);
  let fc = f(center);
  let mut kronrod = c_scale(fc, WK[7]);
  let mut gauss = c_scale(fc, WG[3]);
  for i in 0..7 {
    let dx = half * XK[i];
    let pair = c_add(f(center - dx), f(center + dx));
    kronrod = c_add(kronrod, c_scale(pair, WK[i]));
    if i % 2 == 1 {
      gauss = c_add(gauss, c_scale(pair, WG[i / 2]));
    }
  }
  let kronrod = c_scale(kronrod, half);
  let gauss = c_scale(gauss, half);
  let err = c_abs((kronrod.0 - gauss.0, kronrod.1 - gauss.1));
  // The Gauss-Kronrod difference grossly overstates the Kronrod error on a
  // resolved piece, so a difference near round-off (relative to the piece)
  // or below the absolute tolerance is accepted; the tolerance is not halved
  // per level, which could push it below round-off and never terminate.
  if err <= tol.max(1e-14 * c_abs(kronrod)) || depth == 0 {
    return kronrod;
  }
  c_add(
    gauss_kronrod_complex(f, lo, center, tol, depth - 1),
    gauss_kronrod_complex(f, center, hi, tol, depth - 1),
  )
}

/// LerchPhi(z, s, a) for a complex z off the branch cut [1, ∞), a real
/// order s and a real a > 0, by analytic continuation of
///   Γ(s) Φ(z, s, a) = ∫_0^∞ t^(s-1) g(t) dt,  g(t) = e^(-a t)/(1 - z e^(-t)).
/// The piece over [0, t0] is integrated term by term from the Taylor series
/// of g, Σ_j g_j t0^(s+j)/(s+j), which also continues the integral to
/// Re s ≤ 0; the rest is integrated numerically. A non-positive integer s
/// uses the finite closed form Σ_k (k + a)^n z^k instead.
fn lerch_phi_continued(z: Cplx, s: f64, a: f64) -> Option<Cplx> {
  if a.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    || !s.is_finite()
    || (z.1 == 0.0 && z.0 >= 1.0)
  {
    return None;
  }
  let one_minus_z = (1.0 - z.0, -z.1);
  if s <= 0.0 && s.fract() == 0.0 {
    // Φ(z, -n, a) = a^n + Σ_{j=1}^{n+1} c_j z^j/(1 - z)^(n+1),
    // c_j = Σ_{i<j} (-1)^i Binomial[n + 1, i] (j - i + a)^n.
    if s < -200.0 {
      return None;
    }
    let n = (-s) as i32;
    let mut numerator: Cplx = (0.0, 0.0);
    let mut zj: Cplx = (1.0, 0.0);
    for j in 1..=n + 1 {
      zj = c_mul(zj, z);
      let mut c = 0.0;
      let mut binom = 1.0;
      for i in 0..j {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        c += sign * binom * (f64::from(j - i) + a).powi(n);
        binom = binom * f64::from(n + 1 - i) / f64::from(i + 1);
      }
      numerator = c_add(numerator, c_scale(zj, c));
    }
    let mut denominator: Cplx = (1.0, 0.0);
    for _ in 0..=n {
      denominator = c_mul(denominator, one_minus_z);
    }
    let value = c_add(c_div(numerator, denominator), (a.powi(n), 0.0));
    return Some(value);
  }

  // The integrand's poles sit at t = Log[z] + 2πik; the principal logarithm
  // is the nearest, which bounds the Taylor series' radius of convergence.
  let log_z = (c_abs(z).ln(), z.1.atan2(z.0));
  let radius = c_abs(log_z);
  if radius.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    || !radius.is_finite()
  {
    return None;
  }
  let t0 = (radius / 2.0).min(1.0);

  // Taylor coefficients of g = E/u with E = e^(-a t), u = 1 - z e^(-t),
  // scaled by t0^j (h_j = g_j t0^j) so they stay bounded even when the
  // radius, and with it t0, is tiny (z near 1).
  const TERMS: usize = 80;
  let mut factorial = 1.0;
  let mut t0_power = 1.0;
  let mut e_coef = Vec::with_capacity(TERMS);
  let mut u_coef = Vec::with_capacity(TERMS);
  for j in 0..TERMS {
    if j > 0 {
      factorial *= j as f64;
      t0_power *= t0;
    }
    e_coef.push((-a * t0).powi(j as i32) / factorial);
    let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
    u_coef.push(if j == 0 {
      one_minus_z
    } else {
      c_scale(z, -sign * t0_power / factorial)
    });
  }
  let mut h: Vec<Cplx> = Vec::with_capacity(TERMS);
  let mut head: Cplx = (0.0, 0.0);
  let t0_s = t0.powf(s);
  for j in 0..TERMS {
    let mut acc: Cplx = (e_coef[j], 0.0);
    for i in 1..=j {
      let p = c_mul(u_coef[i], h[j - i]);
      acc = (acc.0 - p.0, acc.1 - p.1);
    }
    let hj = c_div(acc, one_minus_z);
    h.push(hj);
    head = c_add(head, c_scale(hj, t0_s / (s + j as f64)));
  }

  let integrand = |t: f64| -> Cplx {
    // 1 - z e^(-t) = (1 - z) - z (e^(-t) - 1), free of cancellation near
    // t = 0 when z is close to 1.
    let w = c_scale(z, (-t).exp_m1());
    let denominator = (one_minus_z.0 - w.0, one_minus_z.1 - w.1);
    let gt = c_div(((-a * t).exp(), 0.0), denominator);
    c_scale(gt, t.powf(s - 1.0))
  };
  // Integrate the tail over geometrically growing segments until they stop
  // contributing past the poles' real part and the peak of t^(s-1) e^(-a t).
  let peak = ((s - 1.0) / a).max(0.0).max(log_z.0) + 2.0;
  let mut tail: Cplx = (0.0, 0.0);
  let mut lo = t0;
  for _ in 0..400 {
    let hi = lo + lo.max(0.5);
    let scale = c_abs(head).max(c_abs(tail)).max(1e-300);
    let piece = gauss_kronrod_complex(&integrand, lo, hi, 1e-16 * scale, 30);
    tail = c_add(tail, piece);
    lo = hi;
    if lo > peak && a * lo > 2.0 && c_abs(piece) <= 1e-18 * c_abs(tail) {
      break;
    }
  }
  let total = c_add(head, tail);
  let gamma = gamma_complex(s, 0.0).0;
  let value = c_scale(total, 1.0 / gamma);
  if !value.0.is_finite() || !value.1.is_finite() {
    return None;
  }
  // A real z gives a real value (z lies off the branch cut).
  Some(if z.1 == 0.0 { (value.0, 0.0) } else { value })
}

/// Compute LerchPhi numerically via series: Σ z^k / (k+a)^s
fn lerch_phi_numeric(z: f64, s: f64, a: f64) -> f64 {
  // For z = 1, this is the Hurwitz zeta: Σ 1/(k+a)^s
  // Use Euler-Maclaurin to add tail correction for better convergence
  let n_terms = if (z - 1.0).abs() < 1e-14 { 200 } else { 1000 };
  let mut sum = 0.0;
  let mut z_pow = 1.0; // z^k
  for k in 0..n_terms {
    // The terms are ((k + a)^2)^(-s/2).
    let denom = (k as f64 + a).abs().powf(s);
    if denom > 1e-300 {
      let term = z_pow / denom;
      sum += term;
      if term.abs() < 1e-15 * sum.abs() && k > 5 {
        return sum;
      }
    }
    z_pow *= z;
    if z_pow.abs() < 1e-300 {
      return sum;
    }
  }

  // For z=1 (Hurwitz zeta), add Euler-Maclaurin tail to extend the partial sum:
  //   Σ_{k=N}^∞ f(k) ≈ ∫_N^∞ f + f(N)/2 - f'(N)/12 + f'''(N)/720 - …
  // with f(t) = 1/(t+a)^s. For 200-term partial sums this brings the residual
  // below 1e-13 for moderate s, matching wolframscript at machine precision.
  if (z - 1.0).abs() < 1e-14 && s > 1.0 {
    let n = n_terms as f64;
    let na = n + a;
    let tail = na.powf(1.0 - s) / (s - 1.0);
    let f_n = 1.0 / na.powf(s);
    // -f'(N)/12 = s / (12 (N+a)^(s+1))
    let em2 = s / (12.0 * na.powf(s + 1.0));
    // f'''(N)/720 = -s(s+1)(s+2) / (720 (N+a)^(s+3))
    let em3 = -s * (s + 1.0) * (s + 2.0) / (720.0 * na.powf(s + 3.0));
    sum += tail + f_n / 2.0 + em2 + em3;
  }

  sum
}

/// PrimeZetaP[s] - Prime zeta function: P(s) = sum_{p prime} 1/p^s.
/// Computed via Möbius inversion: P(s) = sum_{k=1}^∞ μ(k)/k * log(ζ(ks)).
pub fn prime_zeta_p_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("PrimeZetaP", args));
  }

  // P(1) = sum_{p prime} 1/p diverges (Mertens), so wolframscript returns
  // ComplexInfinity for both the exact and the machine-real argument.
  if matches!(&args[0], Expr::Integer(1))
    || matches!(&args[0], Expr::Real(v) if *v == 1.0)
  {
    return Ok(id_expr("ComplexInfinity"));
  }

  // Only evaluate numerically for Real (approximate) arguments
  let s = match &args[0] {
    Expr::Real(v) if *v > 1.0 => *v,
    _ => {
      return Ok(unevaluated("PrimeZetaP", args));
    }
  };

  // Use Möbius inversion: P(s) = sum_{k=1}^K μ(k)/k * log(ζ(ks))
  // For s > 1, the series converges very rapidly.
  let max_k = 60;
  let mut result = 0.0_f64;

  for k in 1..=max_k {
    let mu = mobius(k);
    if mu == 0 {
      continue;
    }
    let ks = (k as f64) * s;
    // Use the evaluator's Zeta function for accuracy
    let zeta_expr = crate::evaluator::evaluate_expr_to_expr(&call1(
      "N",
      call1("Zeta", Expr::Real(ks)),
    ));
    let zeta_val = match zeta_expr {
      Ok(ref e) => try_eval_to_f64(e).unwrap_or(1.0),
      Err(_) => 1.0,
    };
    if zeta_val <= 1.0 {
      continue;
    }
    let term = (mu as f64) / (k as f64) * zeta_val.ln();
    result += term;
    if k > 5 && term.abs() < 1e-16 {
      break;
    }
  }

  Ok(Expr::Real(result))
}

/// Compute the Möbius function μ(n).
fn mobius(n: usize) -> i32 {
  if n == 0 {
    return 0;
  }
  if n == 1 {
    return 1;
  }
  let mut m = n;
  let mut num_factors = 0;
  let mut d = 2;
  while d * d <= m {
    if m.is_multiple_of(d) {
      m /= d;
      if m.is_multiple_of(d) {
        return 0; // p^2 divides n
      }
      num_factors += 1;
    }
    d += 1;
  }
  if m > 1 {
    num_factors += 1;
  }
  if num_factors % 2 == 0 { 1 } else { -1 }
}

/// Riemann-Siegel theta function θ(t) for real t:
///   θ(t) = arg(Γ(1/4 + i t/2)) − (t/2) log(π)
/// computed as Im(LogGamma(1/4 + i t/2)) − (t/2) log(π).
fn riemann_siegel_theta_numeric(t: f64) -> f64 {
  use std::f64::consts::PI;
  let (_re, im) = log_gamma_complex(0.25, t / 2.0);
  im - (t / 2.0) * PI.ln()
}

/// High-accuracy ζ(1/2 + i t) via Euler-Maclaurin summation with the
/// number of direct terms N scaled with t. For the critical line the
/// truncation error of the Euler-Maclaurin tail decays like N^{-(2p+1/2)}
/// while the imaginary part of the argument forces N ≳ t for the direct
/// sum to dominate the Bernoulli corrections. We pick N = max(30, t) and
/// include Bernoulli terms up to B_20.
fn zeta_half_plus_it(t: f64) -> (f64, f64) {
  let s_re = 0.5_f64;
  let s_im = t;

  let n: usize = (t.abs().ceil() as usize).max(30);
  let nf = n as f64;

  let mut sum = (0.0_f64, 0.0_f64);
  for k in 1..n {
    let term = cpow((k as f64, 0.0), (-s_re, -s_im));
    sum.0 += term.0;
    sum.1 += term.1;
  }

  // Integral correction: N^{1-s} / (s-1)
  let n1s = cpow((nf, 0.0), (1.0 - s_re, -s_im));
  let int_c = cdiv(n1s, (s_re - 1.0, s_im));
  sum.0 += int_c.0;
  sum.1 += int_c.1;

  // Endpoint correction: N^{-s} / 2
  let ns = cpow((nf, 0.0), (-s_re, -s_im));
  sum.0 += 0.5 * ns.0;
  sum.1 += 0.5 * ns.1;

  // Bernoulli corrections
  for (p_idx, &coeff) in EM_BERNOULLI.iter().enumerate() {
    let two_p = 2 * (p_idx + 1);
    let mut rising = (1.0, 0.0);
    for j in 0..(two_p - 1) {
      rising = cmul(rising, (s_re + j as f64, s_im));
    }
    let pow = cpow((nf, 0.0), (-(s_re + (two_p - 1) as f64), -s_im));
    let term = cmul(rising, pow);
    sum.0 += coeff * term.0;
    sum.1 += coeff * term.1;
  }

  sum
}

/// Riemann-Siegel Z function Z(t) for real t:
///   Z(t) = e^{i θ(t)} ζ(1/2 + i t)
/// which is real-valued for real t. Z is even: Z(-t) = Z(t).
fn riemann_siegel_z_numeric(t: f64) -> f64 {
  let t = t.abs(); // Z is even
  let theta = riemann_siegel_theta_numeric(t);
  let (zre, zim) = zeta_half_plus_it(t);
  // Re(e^{i θ} ζ) = cos θ · Re(ζ) − sin θ · Im(ζ)
  theta.cos() * zre - theta.sin() * zim
}

/// Average spacing between consecutive zeta zeros near height `t`, from the
/// Riemann-von Mangoldt zero-counting density dN/dT ~ (1/2π) ln(t/2π).
fn zeta_zero_average_gap(t: f64) -> f64 {
  let x = (t / (2.0 * std::f64::consts::PI)).max(3.0);
  2.0 * std::f64::consts::PI / x.ln()
}

/// Riemann-von Mangoldt zero-counting formula's smooth part,
/// N(T) ~ θ(T)/π + 1 (the true count N(T) = θ(T)/π + 1 + S(T), where S(T)
/// is a small fluctuating integer-ish term). `riemann_siegel_theta_numeric`
/// is a closed-form (LogGamma-based) evaluation, so this is O(1), unlike
/// `riemann_siegel_z_numeric` which does an O(t) direct summation — cheap
/// enough to bisect on directly.
fn zeta_zero_smooth_count(t: f64) -> f64 {
  riemann_siegel_theta_numeric(t) / std::f64::consts::PI + 1.0
}

/// Locate the |k|-th positive zero t_k of the Riemann-Siegel Z function
/// (equivalently, of ζ(1/2 + i t)). Negative k gives the conjugate zero
/// (t_{-k} = -t_k); k = 0 has no zero.
///
/// Two stages: first bisect the cheap smooth counting formula
/// `zeta_zero_smooth_count` to jump straight to the neighborhood of t_k
/// (O(log) calls, each O(1)) rather than linearly scanning from t = 0 —
/// scanning from 0 with an O(t)-per-call Z evaluation would cost O(t_k²)
/// overall, impractically slow once k is more than a few thousand. Then
/// scan a window around that estimate for the exact sign change, with a
/// step far finer (1/40 of the average gap) than the average-gap-based
/// step a first version of this used, which could miss closely-spaced
/// zero pairs (e.g. the Lehmer pair at t≈7005, zeros #6709/#6710, only
/// ≈0.038 apart against a ≈0.224 average gap there).
///
/// This is a best-effort numerical root-finder, not a certified computation:
/// it trusts that the smooth count rounds to the true zero count at the
/// window's left edge, which holds throughout the range this is practically
/// used for but isn't formally guaranteed (a fully certified computation
/// would use Turing's method / Gram point bracketing to verify the count).
pub(crate) fn zeta_zero_t_for_k(k: i128) -> Option<f64> {
  if k == 0 {
    return None;
  }
  let target = k.unsigned_abs();

  // Stage 1: bisect the smooth count to land near t_k. It's within 0 of
  // g(0) = 1 - target <= 0 for target >= 1, and eventually exceeds it for
  // large enough t, since the count grows without bound.
  let g = |t: f64| zeta_zero_smooth_count(t) - target as f64;
  let mut lo = 0.0f64;
  let mut hi = 15.0f64;
  loop {
    if g(hi) > 0.0 {
      break;
    }
    hi *= 2.0;
    if hi > 1.0e18 {
      // Absurdly large k: no realistic zero to find.
      return None;
    }
  }
  for _ in 0..200 {
    let mid = f64::midpoint(lo, hi);
    if g(mid) <= 0.0 { lo = mid } else { hi = mid }
  }
  let estimate = f64::midpoint(lo, hi);

  // Stage 2: scan a window around the estimate, wide enough to comfortably
  // contain t_k even if the smooth count is off by a handful of zeros.
  let gap = zeta_zero_average_gap(estimate);
  let margin = 25.0 * gap;
  let t_left = (estimate - margin).max(0.0);
  let t_right = estimate + margin;
  // The smooth formula is only asymptotically accurate; near t = 0 it
  // reads 1 (θ(0)/π + 1) even though the true count there is 0 (the first
  // zero sits at t ≈ 14.135). Use the known exact count instead whenever
  // the window's left edge falls in that zero-free region.
  // The smooth count misses the fluctuating S(t) (N = θ/π + 1 + S), so
  // rounding it is off by one now and then. Start instead from a "good"
  // Gram point g_j (θ(g_j) = jπ with (-1)^j Z(g_j) > 0): there S(g_j) is
  // even, and |S| < 2 (for t below 6.8·10^6) makes it 0, so exactly j + 1
  // zeros lie below g_j.
  let (t_left, mut count) = if t_left < 18.0 {
    (t_left.min(10.0), 0)
  } else {
    match good_gram_point_below(t_left) {
      Some((g, j)) => (g, (j + 1) as u128),
      None => (
        t_left,
        zeta_zero_smooth_count(t_left).round().max(0.0) as u128,
      ),
    }
  };
  let step = (gap / 40.0).clamp(0.005, 0.25);

  let mut t = t_left;
  let mut prev = riemann_siegel_z_numeric(t);
  while t < t_right {
    let next_t = (t + step).min(t_right);
    let next = riemann_siegel_z_numeric(next_t);
    if prev != 0.0 && next != 0.0 && prev.signum() != next.signum() {
      count += 1;
      if count == target {
        let mut lo = t;
        let mut hi = next_t;
        let mut flo = prev;
        for _ in 0..100 {
          let mid = f64::midpoint(lo, hi);
          let fmid = riemann_siegel_z_numeric(mid);
          if fmid == 0.0 {
            lo = mid;
            hi = mid;
            break;
          }
          if fmid.signum() == flo.signum() {
            lo = mid;
            flo = fmid;
          } else {
            hi = mid;
          }
        }
        let root = refine_zeta_zero(f64::midpoint(lo, hi));
        return Some(if k > 0 { root } else { -root });
      }
    }
    t = next_t;
    prev = next;
  }
  None
}

/// The Gram point `g_j`, where the Riemann–Siegel theta reaches `jπ`
/// (θ increases for t > 7), by bisection.
fn gram_point(j: i64) -> f64 {
  let target = j as f64 * std::f64::consts::PI;
  let mut lo = 7.0_f64;
  let mut hi = 20.0_f64;
  while riemann_siegel_theta_numeric(hi) < target {
    hi *= 2.0;
  }
  for _ in 0..200 {
    let mid = f64::midpoint(lo, hi);
    if riemann_siegel_theta_numeric(mid) < target {
      lo = mid;
    } else {
      hi = mid;
    }
    if hi - lo <= 1e-12 * hi {
      break;
    }
  }
  f64::midpoint(lo, hi)
}

/// The largest good Gram point `g_j <= t` — one with `(-1)^j Z(g_j) > 0`
/// (Gram's law) — with its index `j`. `None` below the first Gram point.
fn good_gram_point_below(t: f64) -> Option<(f64, i64)> {
  let mut j =
    (riemann_siegel_theta_numeric(t) / std::f64::consts::PI).floor() as i64;
  for _ in 0..1000 {
    if j < 0 {
      return None;
    }
    let g = gram_point(j);
    let z = riemann_siegel_z_numeric(g);
    let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
    if sign * z > 0.0 {
      return Some((g, j));
    }
    j -= 1;
  }
  None
}

/// Convert an astro-float number to the nearest f64 (for finite values in
/// the normal f64 range). The mantissa words are little-endian with the top
/// bit of the last word set, and the value is `0.mantissa * 2^exponent`.
pub(crate) fn bigfloat_to_f64_nearest(bf: &astro_float::BigFloat) -> f64 {
  let Some((words, _, sign, exp, _)) = bf.as_raw_parts() else {
    return f64::NAN;
  };
  // The top 128 bits of the mantissa; converting them rounds to nearest.
  let word_bits = astro_float::WORD_BIT_SIZE;
  let mut top: u128 = 0;
  let mut taken = 0;
  for w in words.iter().rev() {
    if taken + word_bits > 128 {
      break;
    }
    top = (top << word_bits) | (*w as u128);
    taken += word_bits;
  }
  if top == 0 {
    return 0.0;
  }
  let v = top as f64 * 2f64.powi(exp - taken as i32);
  if sign == astro_float::Sign::Neg {
    -v
  } else {
    v
  }
}

/// cos and sin of 2π·x for a 128-bit `x` in [0, 1), using only additions
/// and multiplications (astro-float's own cos/sin divide inside the series,
/// which dominates `zeta_half_plus_it_accurate`). `x` is reduced to the
/// nearest quarter turn, leaving |r| ≤ π/4 for the Taylor series.
struct SinCosTurns {
  bits: usize,
  two_pi: astro_float::BigFloat,
  quarter: astro_float::BigFloat,
  /// 1/k! for k = 0..TERMS.
  inv_fact: Vec<astro_float::BigFloat>,
}

impl SinCosTurns {
  /// (π/4)^k / k! < 2^-130 for k ≥ 32.
  const TERMS: usize = 34;

  fn new(bits: usize) -> Self {
    use astro_float::{BigFloat, RoundingMode};
    let rm = RoundingMode::ToEven;
    let mut cc = crate::functions::math_ast::numerical::astro_consts()
      .expect("astro-float constants");
    let two_pi = cc.pi(bits, rm).mul(&BigFloat::from_u64(2, bits), bits, rm);
    let mut inv_fact = vec![BigFloat::from_u64(1, bits)];
    for k in 1..=Self::TERMS {
      let prev = &inv_fact[k - 1];
      inv_fact.push(prev.div(&BigFloat::from_u64(k as u64, bits), bits, rm));
    }
    SinCosTurns {
      bits,
      two_pi,
      quarter: crate::functions::math_ast::numerical::bigfloat_from_f64(
        0.25, bits,
      ),
      inv_fact,
    }
  }

  fn eval(
    &self,
    x: &astro_float::BigFloat,
  ) -> (astro_float::BigFloat, astro_float::BigFloat) {
    use astro_float::{BigFloat, RoundingMode};
    let (bits, rm) = (self.bits, RoundingMode::ToEven);
    let q = (bigfloat_to_f64_nearest(x) * 4.0).round();
    let r = x
      .sub(
        &self.quarter.mul(
          &crate::functions::math_ast::numerical::bigfloat_from_f64(q, bits),
          bits,
          rm,
        ),
        bits,
        rm,
      )
      .mul(&self.two_pi, bits, rm);
    let r2 = r.mul(&r, bits, rm);
    // Horner in r²: cos r = Σ (-1)^j r^{2j}/(2j)!, sin r = r Σ (-1)^j
    // r^{2j}/(2j+1)!.
    let horner = |offset: usize| -> BigFloat {
      let mut acc = BigFloat::from_u64(0, bits);
      let mut j = (Self::TERMS - offset) / 2;
      loop {
        let coeff = &self.inv_fact[2 * j + offset];
        acc = acc.mul(&r2, bits, rm);
        acc = if j.is_multiple_of(2) {
          acc.add(coeff, bits, rm)
        } else {
          acc.sub(coeff, bits, rm)
        };
        if j == 0 {
          break acc;
        }
        j -= 1;
      }
    };
    let c = horner(0);
    let s = horner(1).mul(&r, bits, rm);
    match (q as i64).rem_euclid(4) {
      0 => (c, s),
      1 => (s.neg(), c),
      2 => (c.neg(), s.neg()),
      _ => (s, c.neg()),
    }
  }
}

/// ζ(1/2 + i t) for a zero-refinement step, evaluated in extended
/// precision.
///
/// The located zero is only correctly rounded if this value is accurate to
/// well below an ulp of t: t_1 = 14.13472514173469379… lies just 0.03 ulp
/// from the midpoint of two doubles. So the phases `t ln n` are reduced
/// modulo 2π, and their cos/sin, the magnitudes n^{-1/2} and the sum are
/// all taken at 128 bits — an f64 cos/sin is off by up to an ulp in a
/// platform-dependent way (glibc vs. macOS libm), which alone moves the
/// root by more than that margin. Only the Euler–Maclaurin correction
/// terms, which are small, are summed in f64. Same scheme (and cut-off) as
/// `zeta_half_plus_it`. Returns (Re, Im) as 128-bit numbers.
fn zeta_half_plus_it_accurate(
  t: f64,
) -> Option<(astro_float::BigFloat, astro_float::BigFloat)> {
  use astro_float::{BigFloat, RoundingMode};
  let bits = 128usize;
  let rm = RoundingMode::ToEven;
  let mut cc = crate::functions::math_ast::numerical::astro_consts().ok()?;
  let n: usize = (t.abs().ceil() as usize).max(30);
  let two_pi = cc.pi(bits, rm).mul(&BigFloat::from_u64(2, bits), bits, rm);
  // Turns per unit of ln n: t / (2π).
  let turns = crate::functions::math_ast::numerical::bigfloat_from_f64(t, bits)
    .div(&two_pi, bits, rm);
  // ln n for 1 ≤ n ≤ N from the logarithms of the primes, via the smallest
  // prime factor: ln n = ln p + ln(n / p).
  let mut spf = vec![0usize; n + 1];
  for i in 2..=n {
    if spf[i] == 0 {
      let mut j = i;
      while j <= n {
        if spf[j] == 0 {
          spf[j] = i;
        }
        j += i;
      }
    }
  }
  let mut ln: Vec<BigFloat> = Vec::with_capacity(n + 1);
  ln.push(BigFloat::from_u64(0, bits));
  ln.push(BigFloat::from_u64(0, bits));
  for i in 2..=n {
    let p = spf[i];
    let v = if p == i {
      BigFloat::from_u64(i as u64, bits).ln_fast(bits, rm, &mut cc)
    } else {
      ln[p].add(&ln[i / p], bits, rm)
    };
    ln.push(v);
  }
  // e^{-i t ln n} as (cos, -sin) of the reduced phase.
  let sincos = SinCosTurns::new(bits);
  let phase = |i: usize| -> (BigFloat, BigFloat) {
    let u = turns.mul(&ln[i], bits, rm);
    let (c, s) = sincos.eval(&u.sub(&u.int(), bits, rm));
    (c, s.neg())
  };
  let mut re = BigFloat::from_u64(0, bits);
  let mut im = BigFloat::from_u64(0, bits);
  // n^{-1/2} from its f64 value by two division-free Newton steps
  // y ← y (3 - n y²) / 2, each doubling the 53 correct bits.
  let half =
    crate::functions::math_ast::numerical::bigfloat_from_f64(0.5, bits);
  let three = BigFloat::from_u64(3, bits);
  let inv_sqrt = |i: usize| -> BigFloat {
    let nb = BigFloat::from_u64(i as u64, bits);
    let mut y = crate::functions::math_ast::numerical::bigfloat_from_f64(
      1.0 / (i as f64).sqrt(),
      bits,
    );
    for _ in 0..2 {
      let r = three.sub(&nb.mul(&y.mul(&y, bits, rm), bits, rm), bits, rm);
      y = y.mul(&r, bits, rm).mul(&half, bits, rm);
    }
    y
  };
  for i in 1..n {
    let (c, s) = phase(i);
    let m = inv_sqrt(i);
    re = re.add(&c.mul(&m, bits, rm), bits, rm);
    im = im.add(&s.mul(&m, bits, rm), bits, rm);
  }
  let (en_re, en_im) = phase(n);
  let sqrt_n = BigFloat::from_u64(n as u64, bits).sqrt(bits, rm);
  // N^{1-s} / (s - 1) with s - 1 = -1/2 + i t: multiply by the conjugate
  // (-1/2 - i t) and divide by |s - 1|^2 = 1/4 + t^2.
  let tb = crate::functions::math_ast::numerical::bigfloat_from_f64(t, bits);
  let a = sqrt_n.mul(&en_re, bits, rm);
  let b = sqrt_n.mul(&en_im, bits, rm);
  let den = half
    .mul(&half, bits, rm)
    .add(&tb.mul(&tb, bits, rm), bits, rm);
  let q_re = b
    .mul(&tb, bits, rm)
    .sub(&a.mul(&half, bits, rm), bits, rm)
    .div(&den, bits, rm);
  let q_im = a
    .mul(&tb, bits, rm)
    .add(&b.mul(&half, bits, rm), bits, rm)
    .neg()
    .div(&den, bits, rm);
  re = re.add(&q_re, bits, rm);
  im = im.add(&q_im, bits, rm);
  // N^{-s} / 2.
  let two_sqrt_n = sqrt_n.mul(&BigFloat::from_u64(2, bits), bits, rm);
  re = re.add(&en_re.div(&two_sqrt_n, bits, rm), bits, rm);
  im = im.add(&en_im.div(&two_sqrt_n, bits, rm), bits, rm);
  // Euler–Maclaurin corrections (each far below 1, so f64 suffices).
  let e_n = (
    bigfloat_to_f64_nearest(&en_re),
    bigfloat_to_f64_nearest(&en_im),
  );
  let nf = n as f64;
  let s = (0.5f64, t);
  let mut corr = (0.0f64, 0.0f64);
  for (p_idx, &coeff) in EM_BERNOULLI.iter().enumerate() {
    let two_p = 2 * (p_idx + 1);
    let mut rising = (1.0, 0.0);
    for j in 0..(two_p - 1) {
      rising = cmul(rising, (s.0 + j as f64, s.1));
    }
    let mag = coeff * nf.powf(-(0.5 + (two_p - 1) as f64));
    let term = cmul(rising, (mag * e_n.0, mag * e_n.1));
    corr = (corr.0 + term.0, corr.1 + term.1);
  }
  re = re.add(
    &crate::functions::math_ast::numerical::bigfloat_from_f64(corr.0, bits),
    bits,
    rm,
  );
  im = im.add(
    &crate::functions::math_ast::numerical::bigfloat_from_f64(corr.1, bits),
    bits,
    rm,
  );
  Some((re, im))
}

/// One Newton step on f(t) = ζ(1/2 + i t) from the f64 root `t0`, using
/// the extended-precision value `zeta_half_plus_it_accurate(t0)`. The
/// derivative only has to be roughly right (the step is tiny), so a central
/// difference of the plain f64 evaluation serves. The step is applied in
/// extended precision and the result rounded once to the nearest double.
fn refine_zeta_zero(t0: f64) -> f64 {
  use astro_float::RoundingMode;
  let bits = 128usize;
  let rm = RoundingMode::ToEven;
  let Some((f_re, f_im)) = zeta_half_plus_it_accurate(t0) else {
    return t0;
  };
  let h = 1e-4 * t0.abs().max(1.0).sqrt();
  let fp = zeta_half_plus_it(t0 + h);
  let fm = zeta_half_plus_it(t0 - h);
  let df = ((fp.0 - fm.0) / (2.0 * h), (fp.1 - fm.1) / (2.0 * h));
  // Re(f / df) = (f_re df_re + f_im df_im) / |df|^2.
  let df_norm = df.0 * df.0 + df.1 * df.1;
  let step = f_re
    .mul(
      &crate::functions::math_ast::numerical::bigfloat_from_f64(
        df.0 / df_norm,
        bits,
      ),
      bits,
      rm,
    )
    .add(
      &f_im.mul(
        &crate::functions::math_ast::numerical::bigfloat_from_f64(
          df.1 / df_norm,
          bits,
        ),
        bits,
        rm,
      ),
      bits,
      rm,
    );
  let step_f64 = bigfloat_to_f64_nearest(&step);
  if !step_f64.is_finite() || step_f64.abs() > 1e-6 * t0.abs().max(1.0) {
    return t0;
  }
  bigfloat_to_f64_nearest(
    &crate::functions::math_ast::numerical::bigfloat_from_f64(t0, bits)
      .sub(&step, bits, rm),
  )
}

/// Imaginary part of `ZetaZero[k, t]`: the `k`-th zero (counting from 1)
/// whose imaginary part exceeds `t`. Only positive `k` and non-negative `t`
/// are handled; anything else returns `None` so the call stays symbolic.
pub(crate) fn zeta_zero_t_after(k: i128, t: f64) -> Option<f64> {
  if k < 1 || !t.is_finite() || t < 0.0 {
    return None;
  }
  // Index of the first zero above `t`: start from the smooth count and
  // correct by stepping, since the smooth count is off by a few zeros.
  let mut n = (zeta_zero_smooth_count(t).floor() as i128).max(1);
  while zeta_zero_t_for_k(n)? <= t {
    n += 1;
  }
  while n > 1 && zeta_zero_t_for_k(n - 1)? > t {
    n -= 1;
  }
  zeta_zero_t_for_k(n.checked_add(k - 1)?)
}

/// Numeric evaluation of `ZetaZero[k, t]` as the machine complex `1/2 + i t'`.
pub fn zeta_zero_after_n_eval(k: i128, t: f64) -> Option<Expr> {
  zeta_zero_t_after(k, t).map(|t| build_complex_float_expr(0.5, t))
}

/// Numeric evaluation of ZetaZero[k] for use by N[] and by automatic
/// numericalization when ZetaZero appears mixed with an inexact number.
/// Returns the k-th non-trivial zero 1/2 + i t_k as a machine-complex Expr.
pub fn zeta_zero_n_eval(k: i128) -> Option<Expr> {
  zeta_zero_t_for_k(k).map(|t| build_complex_float_expr(0.5, t))
}

/// ZetaZero[k] — the k-th non-trivial zero of the Riemann zeta function on
/// the critical line, 1/2 + i t_k. It stays symbolic; `N` (which holds the
/// index, ZetaZero being NHoldFirst) evaluates it via `zeta_zero_n_eval`.
/// A numeric index that is not a nonzero integer (`ZetaZero[3.]`,
/// `ZetaZero[0]`, `ZetaZero[1/2]`) is rejected with `ZetaZero::intnz`.
/// ZetaZero[k, t] (the k-th zero above height t) evaluates under `N`;
/// ZetaZero[k, t1, t2] stays symbolic.
pub fn zeta_zero_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "ZetaZero expects 1 to 3 arguments".into(),
    ));
  }
  let k = &args[0];
  let nonzero_integer = match k {
    Expr::Integer(n) => *n != 0,
    Expr::BigInteger(_) => true,
    _ => false,
  };
  if args.len() == 1
    && !nonzero_integer
    && crate::functions::predicate_ast::is_numeric_q(k)
  {
    crate::emit_message(
      "ZetaZero::intnz: Nonzero integer expected at position 1 in ZetaZero.",
    );
  }
  Ok(unevaluated("ZetaZero", args))
}

/// RiemannSiegelZ[t] — the Riemann-Siegel Z function.
pub fn riemann_siegel_z_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RiemannSiegelZ expects exactly 1 argument".into(),
    ));
  }

  // Only evaluate for real numeric (Real) input; keep exact/symbolic
  // arguments unevaluated to mirror wolframscript.
  // The Euler–Maclaurin sum takes O(t) terms: past 10^8 it stays
  // unevaluated rather than run for hours.
  if let Some(t) = match &args[0] {
    Expr::Real(f) if f.abs() <= 1.0e8 => Some(*f),
    _ => None,
  } {
    return Ok(Expr::Real(riemann_siegel_z_numeric(t)));
  }

  Ok(unevaluated("RiemannSiegelZ", args))
}

/// RiemannSiegelTheta[t] — the Riemann-Siegel theta function for real t.
pub fn riemann_siegel_theta_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RiemannSiegelTheta expects exactly 1 argument".into(),
    ));
  }

  // Only evaluate for real numeric (Real) input; keep exact/symbolic
  // arguments unevaluated to mirror wolframscript.
  if let Expr::Real(t) = &args[0] {
    let v = riemann_siegel_theta_numeric(*t);
    // Normalize negative zero to positive zero (theta(0) = 0).
    let v = if v == 0.0 { 0.0 } else { v };
    return Ok(Expr::Real(v));
  }

  Ok(unevaluated("RiemannSiegelTheta", args))
}

/// RamanujanTauTheta[t] — the Riemann-Siegel-style theta function for the
/// weight-12 Ramanujan tau L-function: arg of its gamma factor on the critical
/// line, theta(t) = Im(logGamma(6 + i t)) - t log(2 Pi).
fn ramanujan_tau_theta_numeric(t: f64) -> f64 {
  use std::f64::consts::PI;
  let (_re, im) = log_gamma_complex(6.0, t);
  im - t * (2.0 * PI).ln()
}

/// Complex Gamma via exp of the complex log-Gamma.
fn cgamma(a: (f64, f64)) -> (f64, f64) {
  cexp(log_gamma_complex(a.0, a.1))
}

/// Upper incomplete gamma Gamma(a, x) for complex `a` and real `x > 0`. Uses the
/// lower-incomplete series (then Gamma(a) - gamma(a,x)) when `x < Re(a) + 1` to
/// avoid cancellation, and the continued fraction otherwise.
fn inc_gamma_upper(a: (f64, f64), x: f64) -> (f64, f64) {
  let xa = cpow((x, 0.0), a); // x^a
  let efac = (-x).exp();
  let pref = (xa.0 * efac, xa.1 * efac); // x^a e^{-x}
  if x < a.0 + 1.0 {
    // gamma(a,x) = x^a e^{-x} sum_{n>=0} x^n / (a (a+1) ... (a+n))
    let mut term = cdiv((1.0, 0.0), a);
    let mut sum = term;
    for n in 1..2000 {
      let denom = (a.0 + n as f64, a.1);
      term = cdiv((term.0 * x, term.1 * x), denom);
      sum = (sum.0 + term.0, sum.1 + term.1);
      if term.0.hypot(term.1) < 1e-18 * sum.0.hypot(sum.1) {
        break;
      }
    }
    let lower = cmul(pref, sum);
    let g = cgamma(a);
    (g.0 - lower.0, g.1 - lower.1)
  } else {
    // Continued fraction (modified Lentz):
    // Gamma(a,x) = x^a e^{-x} / (x+1-a - 1(1-a)/(x+3-a - 2(2-a)/(...)))
    let tiny = 1e-300;
    let mut b = (x + 1.0 - a.0, -a.1);
    let mut c = (1.0 / tiny, 0.0);
    let mut d = cdiv((1.0, 0.0), b);
    let mut h = d;
    for i in 1..2000 {
      let i = i as f64;
      let an = (-i * (i - a.0), i * a.1); // -i (i - a)
      b = (b.0 + 2.0, b.1);
      let andd = cmul(an, d);
      d = (andd.0 + b.0, andd.1 + b.1);
      if d.0.hypot(d.1) < tiny {
        d = (tiny, 0.0);
      }
      let anc = cdiv(an, c);
      c = (b.0 + anc.0, b.1 + anc.1);
      if c.0.hypot(c.1) < tiny {
        c = (tiny, 0.0);
      }
      d = cdiv((1.0, 0.0), d);
      let del = cmul(d, c);
      h = cmul(h, del);
      if (del.0 - 1.0).hypot(del.1) < 1e-16 {
        break;
      }
    }
    cmul(pref, h)
  }
}

/// RamanujanTauL[s] = L(s, Delta) for the weight-12 cusp form, via the smoothed
/// approximate functional equation (valid for all s):
///   L(s) = sum_n tau(n) [ n^{-s} Gamma(s, 2 pi n)
///                       + (2 pi)^{2s-12} n^{s-12} Gamma(12-s, 2 pi n) ] / Gamma(s)
fn ramanujan_tau_l_numeric(s: (f64, f64)) -> (f64, f64) {
  use std::f64::consts::PI;
  let twopi = 2.0 * PI;
  let gamma_s = cgamma(s);
  let s12 = (12.0 - s.0, -s.1);
  let twopi_pow = cpow((twopi, 0.0), (2.0 * s.0 - 12.0, 2.0 * s.1));
  let mut sum = (0.0_f64, 0.0_f64);
  for n in 1..500 {
    let tau = ramanujan_tau_compute(n) as f64;
    let x = twopi * n as f64;
    // tau * n^{-s} * Gamma(s, x)
    let n_neg_s = cpow((n as f64, 0.0), (-s.0, -s.1));
    let t1 = cmul((tau * n_neg_s.0, tau * n_neg_s.1), inc_gamma_upper(s, x));
    // tau * (2 pi)^{2s-12} * n^{s-12} * Gamma(12-s, x)
    let n_pow = cpow((n as f64, 0.0), (s.0 - 12.0, s.1));
    let t2 = cmul(
      cmul((tau * twopi_pow.0, tau * twopi_pow.1), n_pow),
      inc_gamma_upper(s12, x),
    );
    let term = (t1.0 + t2.0, t1.1 + t2.1);
    sum = (sum.0 + term.0, sum.1 + term.1);
    // Terms decay like e^{-2 pi n}; the transition is near n ~ |s|/(2 pi).
    if n as f64 > s.1.abs() / twopi + 5.0
      && term.0.hypot(term.1) < 1e-17 * sum.0.hypot(sum.1).max(1.0)
    {
      break;
    }
  }
  cdiv(sum, gamma_s)
}

/// RamanujanTauZ[t] = e^{i theta(t)} L(6 + i t) — real-valued on the critical
/// line.
fn ramanujan_tau_z_numeric(t: f64) -> f64 {
  let theta = ramanujan_tau_theta_numeric(t);
  let l = ramanujan_tau_l_numeric((6.0, t));
  let rot = (theta.cos(), theta.sin());
  cmul(rot, l).0
}

/// RamanujanTauZ[t] — numeric for real input, symbolic otherwise.
pub fn ramanujan_tau_z_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RamanujanTauZ expects exactly 1 argument".into(),
    ));
  }
  if let Expr::Real(t) = &args[0] {
    return Ok(Expr::Real(ramanujan_tau_z_numeric(*t)));
  }
  Ok(unevaluated("RamanujanTauZ", args))
}

/// RamanujanTauL[s] — numeric for real/complex machine input, symbolic for
/// exact input.
pub fn ramanujan_tau_l_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RamanujanTauL expects exactly 1 argument".into(),
    ));
  }
  // Real machine argument.
  if let Expr::Real(s) = &args[0] {
    let v = ramanujan_tau_l_numeric((*s, 0.0));
    return Ok(Expr::Real(v.0));
  }
  // Complex machine argument (re + im I with at least one inexact part).
  if contains_inexact_real(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im != 0.0
  {
    let v = ramanujan_tau_l_numeric((re, im));
    return Ok(build_complex_float_expr(v.0, v.1));
  }
  Ok(unevaluated("RamanujanTauL", args))
}

/// RamanujanTauTheta[t] — numeric for real (machine) input, symbolic otherwise.
pub fn ramanujan_tau_theta_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RamanujanTauTheta expects exactly 1 argument".into(),
    ));
  }
  if let Expr::Real(t) = &args[0] {
    let v = ramanujan_tau_theta_numeric(*t);
    let v = if v == 0.0 { 0.0 } else { v };
    return Ok(Expr::Real(v));
  }
  Ok(unevaluated("RamanujanTauTheta", args))
}

/// DirichletEta[s] — the Dirichlet eta function: (1 - 2^(1-s)) * Zeta[s]
pub fn dirichlet_eta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "DirichletEta expects exactly 1 argument".into(),
    ));
  }

  // Handle special case s=1: eta(1) = ln(2)
  if matches!(&args[0], Expr::Integer(1)) {
    return Ok(call1("Log", Expr::Integer(2)));
  }

  // For numeric (Real) input, compute directly
  if let Expr::Real(f) = &args[0] {
    // Special case: s=1.0 gives ln(2)
    if *f == 1.0 {
      return Ok(Expr::Real(2.0_f64.ln()));
    }
    let eta = (1.0 - 2.0_f64.powf(1.0 - f)) * zeta_numeric(*f);
    return Ok(num_to_expr(eta));
  }

  // For integer and rational inputs, compute the factor (1 - 2^(1-s)) exactly first
  let factor = {
    let one_minus_s = crate::evaluator::evaluate_function_call_ast(
      "Subtract",
      &[Expr::Integer(1), args[0].clone()],
    )?;
    let two_pow = crate::evaluator::evaluate_function_call_ast(
      "Power",
      &[Expr::Integer(2), one_minus_s],
    )?;
    crate::evaluator::evaluate_function_call_ast(
      "Subtract",
      &[Expr::Integer(1), two_pow],
    )?
  };

  let zeta =
    crate::evaluator::evaluate_function_call_ast("Zeta", &[args[0].clone()])?;
  crate::evaluator::evaluate_function_call_ast("Times", &[factor, zeta])
}

/// DirichletLambda[s] = sum over odd n of 1/n^s = (1 - 2^(-s)) Zeta[s].
/// (This is the Dirichlet lambda function, also written lambda(s).)
pub fn dirichlet_lambda_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "DirichletLambda expects exactly 1 argument".into(),
    ));
  }

  // For numeric (Real) input, compute directly.
  if let Expr::Real(f) = &args[0] {
    let lambda = (1.0 - 2.0_f64.powf(-f)) * zeta_numeric(*f);
    return Ok(num_to_expr(lambda));
  }

  // Past $MaxNumber's 2^52 bits 2^s cannot be formed: wolframscript keeps
  // the (1 - 2^-s) Zeta[s] form, whose 2^-s underflows.
  if let Expr::Integer(s) = &args[0]
    && *s > 1 << 52
  {
    crate::emit_message("General::unfl: Underflow occurred in computation.");
    return Ok(times(vec![
      plus(vec![
        Expr::Integer(1),
        times(vec![Expr::Integer(-1), call("Underflow", vec![])]),
      ]),
      call("Zeta", vec![args[0].clone()]),
    ]));
  }
  // Otherwise build ((2^s - 1) Zeta[s]) / 2^s. Written with 2^s in the
  // denominator (rather than the equivalent (1 - 2^(-s)) Zeta[s]) to match
  // wolframscript's canonical form for symbolic/fractional s, e.g.
  // DirichletLambda[x] -> ((-1 + 2^x) Zeta[x])/2^x. For integer s the Zeta
  // closed-forms collapse it to a clean value (DirichletLambda[2] -> Pi^2/8,
  // DirichletLambda[-1] -> 1/12).
  let two_pow_s = crate::evaluator::evaluate_function_call_ast(
    "Power",
    &[Expr::Integer(2), args[0].clone()],
  )?;
  let numer_factor = crate::evaluator::evaluate_function_call_ast(
    "Subtract",
    &[two_pow_s.clone(), Expr::Integer(1)],
  )?;
  let zeta =
    crate::evaluator::evaluate_function_call_ast("Zeta", &[args[0].clone()])?;
  let numer = crate::evaluator::evaluate_function_call_ast(
    "Times",
    &[numer_factor, zeta],
  )?;
  crate::evaluator::evaluate_function_call_ast("Divide", &[numer, two_pow_s])
}

/// DirichletBeta[s] — the Dirichlet beta function β(s) = Σ (-1)^n/(2n+1)^s.
/// Closed forms: odd positive integers via Euler numbers
/// (β(2k+1) = (-1)^k E_{2k} π^(2k+1) / (4^(k+1)(2k)!)), non-positive integers
/// β(n) = EulerE[-n]/2, β(2) = Catalan. Everything else (even positive
/// integers, fractional and symbolic s) uses the Hurwitz-zeta form
/// β(s) = (Zeta[s,1/4]/2^s − Zeta[s,3/4]/2^s)/2^s, matching wolframscript.
pub fn dirichlet_beta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "DirichletBeta expects exactly 1 argument".into(),
    ));
  }
  let s = &args[0];

  // Numeric (Real) argument: β(s) = 4^(-s) (ζ(s,1/4) − ζ(s,3/4)). The Hurwitz
  // zetas individually diverge at s = 1 (their difference β(1) = π/4 is finite),
  // so that point is handled directly.
  if let Expr::Real(f) = s {
    if *f == 1.0 {
      return Ok(Expr::Real(std::f64::consts::FRAC_PI_4));
    }
    // For large s the series 1 - 3^-s + 5^-s - … has converged after a few
    // terms, where 4^-s ζ(s, 1/4) would underflow against an overflow.
    let beta = if *f > 40.0 {
      (1..8).rev().fold(0.0, |acc, k| {
        let term = (2.0 * k as f64 - 1.0).powf(-f);
        if k % 2 == 1 { acc + term } else { acc - term }
      })
    } else {
      4.0_f64.powf(-f)
        * (hurwitz_zeta_numeric(*f, 0.25) - hurwitz_zeta_numeric(*f, 0.75))
    };
    return Ok(Expr::Real(beta));
  }

  // Exact integer argument.
  if let Some(n) = expr_to_i128(s) {
    // β(n) = EulerE[-n]/2 for n <= 0.
    if n <= 0 {
      let euler = crate::evaluator::evaluate_function_call_ast(
        "EulerE",
        &[Expr::Integer(-n)],
      )?;
      // An EulerE that stayed unevaluated (an index past the machine
      // integers) has reported so already: halve it without evaluating it
      // a second time.
      if matches!(&euler, Expr::FunctionCall { name, .. } if name == "EulerE") {
        return Ok(times(vec![make_rational(1, 2), euler]));
      }
      return crate::evaluator::evaluate_function_call_ast(
        "Divide",
        &[euler, Expr::Integer(2)],
      );
    }
    // β(2) is Catalan's constant.
    if n == 2 {
      return Ok(id_expr("Catalan"));
    }
    // Odd positive integers: β(2k+1) = (-1)^k E_{2k} π^(2k+1) / (4^(k+1)(2k)!).
    if n % 2 == 1 {
      let k = (n - 1) / 2;
      let sign = if k % 2 == 0 { 1 } else { -1 };
      let euler = crate::evaluator::evaluate_function_call_ast(
        "EulerE",
        &[Expr::Integer(2 * k)],
      )?;
      let pi_pow = crate::evaluator::evaluate_function_call_ast(
        "Power",
        &[id_expr("Pi"), Expr::Integer(n)],
      )?;
      let numer = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[Expr::Integer(sign), euler, pi_pow],
      )?;
      let four_pow = crate::evaluator::evaluate_function_call_ast(
        "Power",
        &[Expr::Integer(4), Expr::Integer(k + 1)],
      )?;
      let fact = crate::evaluator::evaluate_function_call_ast(
        "Factorial",
        &[Expr::Integer(2 * k)],
      )?;
      let denom = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[four_pow, fact],
      )?;
      return crate::evaluator::evaluate_function_call_ast(
        "Divide",
        &[numer, denom],
      );
    }
    // Even positive integers (>= 4) fall through to the Hurwitz form.
  }

  // General form: (Zeta[s,1/4]/2^s − Zeta[s,3/4]/2^s)/2^s.
  let two_pow_s = crate::evaluator::evaluate_function_call_ast(
    "Power",
    &[Expr::Integer(2), s.clone()],
  )?;
  let z1 = crate::evaluator::evaluate_function_call_ast(
    "Zeta",
    &[s.clone(), make_rational(1, 4)],
  )?;
  let z3 = crate::evaluator::evaluate_function_call_ast(
    "Zeta",
    &[s.clone(), make_rational(3, 4)],
  )?;
  let t1 = crate::evaluator::evaluate_function_call_ast(
    "Divide",
    &[z1, two_pow_s.clone()],
  )?;
  let t3 = crate::evaluator::evaluate_function_call_ast(
    "Divide",
    &[z3, two_pow_s.clone()],
  )?;
  let diff =
    crate::evaluator::evaluate_function_call_ast("Subtract", &[t1, t3])?;
  crate::evaluator::evaluate_function_call_ast("Divide", &[diff, two_pow_s])
}
