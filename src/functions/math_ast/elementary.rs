use super::*;

/// Check if an expression is known to be non-negative without assumptions.
/// Used for simplifications like Sqrt[x^2] → x (only valid when x >= 0).
fn is_known_non_negative(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(n) => *n >= 0,
    Expr::Real(f) => *f >= 0.0,
    // Known positive constants
    Expr::Constant(name) => matches!(
      name.as_str(),
      "Pi"
        | "E"
        | "EulerGamma"
        | "GoldenRatio"
        | "Degree"
        | "Catalan"
        | "Glaisher"
        | "Khinchin"
    ),
    // Abs[anything] is always non-negative
    Expr::FunctionCall { name, args } if name == "Abs" && args.len() == 1 => {
      true
    }
    // Sqrt[anything] is always non-negative (for real results)
    expr if is_sqrt(expr).is_some() => true,
    // A numeric quantity with a positive value (Sin[Pi/24], 3 - Sqrt[2]):
    // Sqrt[Sin[Pi/24]^2] is Sin[Pi/24].
    expr
      if crate::functions::predicate_ast::is_numeric_q(expr)
        && crate::functions::math_ast::try_eval_to_f64(expr)
          .is_some_and(|v| v > 0.0) =>
    {
      true
    }
    _ => false,
  }
}

/// Abs[x] - Absolute value
/// The parts of a number plus numeric functions that have no value, such as
/// `1 + Sin[1, 2]`: `1 + Re[Sin[1, 2]]` and `Im[Sin[1, 2]]`.
pub(crate) fn number_and_numeric_call(
  e: &Expr,
) -> Result<Option<(Expr, Expr)>, InterpreterError> {
  if !matches!(e, Expr::FunctionCall { name, args } if name == "Plus" && args.iter().any(|a| {
    // (Only calls with more than one argument may have none.)
    crate::syntax::any_child(a, |c| matches!(c, Expr::FunctionCall { .. }))
      || matches!(a, Expr::FunctionCall { .. })
  }))
    || !crate::functions::predicate_ast::is_numeric_q(e)
  {
    return Ok(None);
  }
  let has_value =
    |e: &Expr| super::numeric_utils::try_extract_complex_float(e).is_some();
  let (numbers, calls): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_additive_terms(e)
      .into_iter()
      .partition(has_value);
  if numbers.is_empty() || calls.is_empty() {
    return Ok(None);
  }
  // (A number that is only slow to compute has a value.)
  let value = crate::quietly(|| {
    crate::evaluator::evaluate_expr_to_expr(&call1("N", e.clone()))
  })?;
  if has_value(&value) || contains_infinity(&value) {
    return Ok(None);
  }
  let rest = plus(calls);
  let part = |head: &str| {
    plus2(
      call1(head, plus(numbers.clone())),
      call1(head, rest.clone()),
    )
  };
  Ok(Some((part("Re"), part("Im"))))
}

pub fn abs_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Abs expects exactly 1 argument".into(),
    ));
  }
  // Abs[Undefined] = Undefined, Abs[Indeterminate] = Indeterminate
  if matches!(&args[0], Expr::Identifier(s)
    if s == "Undefined" || s == "Indeterminate")
  {
    return Ok(args[0].clone());
  }
  // Abs[Interval[{a, b}, ...]] → the interval of absolute values.
  if let Some(result) = crate::functions::interval_ast::abs_interval(&args[0]) {
    return Ok(result);
  }
  // An arbitrary-precision complex number keeps its precision.
  if let Some(value) =
    super::numerical::fold_complex_bigfloat(&Expr::FunctionCall {
      name: "Abs".to_string(),
      args: args.to_vec().into(),
    })
  {
    return Ok(value);
  }
  if let Some((re, im)) = number_and_numeric_call(&args[0])? {
    return crate::evaluator::evaluate_expr_to_expr(&call1(
      "Sqrt",
      plus2(pow2(im, Expr::Integer(2)), pow2(re, Expr::Integer(2))),
    ));
  }
  // Handle any expression containing Infinity → Infinity
  if contains_infinity(&args[0]) {
    return Ok(id_expr("Infinity"));
  }
  // Handle integers and reals directly
  match &args[0] {
    Expr::Integer(n) => {
      // `checked_abs` returns None for `i128::MIN` (e.g. `Abs[-2^127]`),
      // whose magnitude `2^127` is not representable as an i128; promote
      // to a BigInteger in that case.
      return Ok(match n.checked_abs() {
        Some(a) => Expr::Integer(a),
        None => Expr::BigInteger(-BigInt::from(*n)),
      });
    }
    Expr::Real(f) => return Ok(Expr::Real(f.abs())),
    _ => {}
  }
  // Abs[known positive real] = x (symbolic, no numeric conversion):
  // Pi, E, GoldenRatio, Sqrt[n>0], positive^anything, etc.
  if is_strictly_positive_real(&args[0]) {
    return Ok(args[0].clone());
  }
  // Abs[Conjugate[x]] = Abs[x]
  if let Expr::FunctionCall { name, args: cargs } = &args[0]
    && name == "Conjugate"
    && cargs.len() == 1
  {
    return abs_ast(&[cargs[0].clone()]);
  }
  // Abs[Abs[x]] = Abs[x] (idempotent).
  if let Expr::FunctionCall { name, args: inner } = &args[0]
    && name == "Abs"
    && inner.len() == 1
  {
    return Ok(args[0].clone());
  }
  // Abs[Times[...]]: pull out real-constant factors as their magnitude and
  // drop the unit-modulus factor I (|I| = 1), keeping the remaining factors
  // under a single Abs. E.g. Abs[-2 x] = 2 Abs[x], Abs[I x] = Abs[x],
  // Abs[-Pi] = Pi. Matches wolframscript.
  {
    let mut factors: Vec<&Expr> = Vec::new();
    let is_times = collect_times_factors(&args[0], &mut factors);
    if is_times && factors.len() >= 2 {
      let mut pulled: Vec<Expr> = Vec::new();
      let mut kept: Vec<Expr> = Vec::new();
      let mut simplified = false;
      for f in &factors {
        if is_strictly_positive_real(f) {
          pulled.push((*f).clone());
          simplified = true;
        } else if let Some(absval) = negative_literal_abs(f) {
          pulled.push(absval);
          simplified = true;
        } else if is_imaginary_unit(f) {
          simplified = true; // |I| = 1, drop it
        } else if crate::functions::predicate_ast::is_numeric_q(f)
          && let Ok(size) = abs_ast(&[(*f).clone()])
          && !matches!(&size, Expr::FunctionCall { name, .. } if name == "Abs")
        {
          pulled.push(size);
          simplified = true;
        } else if let Some((base, exponent)) = as_power(f)
          && is_strictly_positive_real(base)
        {
          pulled.push(pow(base.clone(), call1("Re", exponent.clone())));
          simplified = true;
        } else {
          kept.push((*f).clone());
        }
      }
      if simplified {
        let mut all = pulled;
        if !kept.is_empty() {
          let kept_prod = if kept.len() == 1 {
            kept.into_iter().next().unwrap()
          } else {
            times(kept)
          };
          all.push(call1("Abs", kept_prod));
        }
        let result = match all.len() {
          0 => Expr::Integer(1),
          1 => all.into_iter().next().unwrap(),
          _ => times(all),
        };
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
    }
  }
  // Abs[b^z] = b^Re[z] for a strictly-positive real base b. Since
  // b^z = E^(z Log b) with Log b real, the magnitude is b^Re(z). This covers
  // complex/symbolic exponents the real-exponent rule below can't reach,
  // e.g. Abs[E^(2 I)] = 1, Abs[E^(2 + 3 I)] = E^2, Abs[2^(I x)] = 2^(-Im[x]).
  if let Some((base, exp)) = as_power(&args[0])
    && is_strictly_positive_real(base)
  {
    let re_exp = call1("Re", exp.clone());
    return crate::evaluator::evaluate_expr_to_expr(&pow(base.clone(), re_exp));
  }
  // Abs[base^exp] = Abs[base]^exp for a real numeric exponent (|z^n| = |z|^n).
  if let Some((base, exp)) = power_with_real_exponent(&args[0]) {
    let abs_base = abs_ast(std::slice::from_ref(base))?;
    return crate::evaluator::evaluate_expr_to_expr(&pow(
      abs_base,
      exp.clone(),
    ));
  }
  // Handle exact complex numbers and rationals: Abs[a + b*I] = Sqrt[a^2 + b^2]
  if let Some(((rn, rd), (in_, id))) = try_extract_complex_exact(&args[0]) {
    let (rn, rd) = rat_reduce(rn, rd);
    let (in_, id) = rat_reduce(in_, id);
    if in_ == 0 {
      // Pure real
      return Ok(make_rational(rn.abs(), rd));
    }
    // Abs = Sqrt[(rn/rd)^2 + (in_/id)^2]
    // = Sqrt[(rn^2 * id^2 + in_^2 * rd^2) / (rd^2 * id^2)]
    if let (Some(num2), Some(den2)) = (
      rn.checked_mul(rn)
        .and_then(|a| id.checked_mul(id).and_then(|b| a.checked_mul(b)))
        .and_then(|a| {
          in_
            .checked_mul(in_)
            .and_then(|c| rd.checked_mul(rd).and_then(|d| c.checked_mul(d)))
            .and_then(|b| a.checked_add(b))
        }),
      rd.checked_mul(rd)
        .and_then(|a| id.checked_mul(id).and_then(|b| a.checked_mul(b))),
    ) {
      // Check if num2 is a perfect square
      let num_sqrt = (num2 as f64).sqrt().round() as i128;
      let den_sqrt = (den2 as f64).sqrt().round() as i128;
      if num_sqrt * num_sqrt == num2 && den_sqrt * den_sqrt == den2 {
        return Ok(make_rational(num_sqrt, den_sqrt));
      }
      // Sqrt[num2/den2], simplified so perfect-square factors come out of the
      // radical (e.g. Abs[2 + 2 I] = Sqrt[8] = 2 Sqrt[2]), matching wolframscript.
      return sqrt_ast(&[make_rational(num2, den2)]);
    }
  }
  // The same magnitude once a part passes i128.
  if let Some(((rn, rd), (in_, id))) =
    try_extract_complex_exact_beyond_i128(&args[0])
  {
    let num2 = &rn * &rn * &id * &id + &in_ * &in_ * &rd * &rd;
    let den2 = &rd * &rd * &id * &id;
    return sqrt_ast(&[make_rational_expr(&num2, &den2)]);
  }
  // An exact algebraic complex number whose parts involve radicals or
  // constants (Abs[1 + I Sqrt[3]] = 2, Abs[-1/2 - I Sqrt[3]] = Sqrt[13]/2,
  // Abs[1 + I Pi] = Sqrt[1 + Pi^2]): |z| = Sqrt[Re[z]^2 + Im[z]^2] exactly,
  // rather than the machine-precision magnitude below.
  if let Some(result) = exact_algebraic_complex_abs(&args[0])? {
    return Ok(result);
  }
  // Handle floating-point complex numbers: Abs[3.0 + I] = sqrt(10)
  if let Some((re, im)) = try_extract_complex_f64(&args[0]) {
    if im != 0.0 {
      // Exact complex numbers are handled above, so reaching here means a
      // machine-precision value: the magnitude stays a machine real even when
      // it lands on a whole number (Abs[3. + 4. I] = 5., not 5).
      return Ok(Expr::Real((re * re + im * im).sqrt()));
    }
    // A machine-precision complex whose imaginary part is exactly 0. — e.g.
    // `5. + 0.*I`, which stays Complex[5., 0.] in Wolfram rather than folding
    // to a real. Its Abs is |re| as a machine real (`5.`, matching
    // wolframscript). Guard on the presence of the imaginary unit so a
    // genuinely real symbolic sum (Sqrt[2] - 3) is not floatified here but
    // keeps its exact form via the fallback below.
    if mentions_imaginary_unit(&args[0]) {
      return Ok(Expr::Real(re.abs()));
    }
  }
  // Fallback for a real-valued numeric expression that wasn't simplified
  // above (e.g. a sum like Sqrt[2] - 3): |x| exactly. Negative values are
  // negated (Abs[Sqrt[2] - 3] -> 3 - Sqrt[2]); non-negative values are
  // returned unchanged (Abs[Sqrt[2] + 1] -> 1 + Sqrt[2]). Floatifying here
  // would lose exactness. A Real-leaf expression still collapses to a Real
  // because the negation/identity re-evaluates the original arithmetic.
  match numeric_real_sign(&args[0]) {
    Some(NumericSign::Known(s)) if s < 0 => {
      let neg = neg(args[0].clone());
      crate::evaluator::evaluate_expr_to_expr(&neg)
    }
    Some(NumericSign::Known(_)) => Ok(args[0].clone()),
    Some(NumericSign::Undecidable) | None => Ok(unevaluated("Abs", args)),
  }
}

/// `Abs` of an exact complex number built only from integers, rationals,
/// `I`, positive real constants and rational powers of those, via
/// Sqrt[Re[z]^2 + Im[z]^2]. Returns None when `z` has another shape, holds a
/// machine real, or its real and imaginary parts don't separate cleanly.
fn exact_algebraic_complex_abs(
  z: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  fn is_exact_algebraic(e: &Expr) -> bool {
    match e {
      Expr::Integer(_) | Expr::BigInteger(_) => true,
      Expr::Identifier(s) | Expr::Constant(s) => matches!(
        s.as_str(),
        "I" | "Pi" | "E" | "EulerGamma" | "GoldenRatio" | "Degree" | "Catalan"
      ),
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Rational" | "Complex" => args
          .iter()
          .all(|a| matches!(a, Expr::Integer(_) | Expr::BigInteger(_))),
        "Plus" | "Times" => args.iter().all(is_exact_algebraic),
        "Power" if args.len() == 2 => {
          is_exact_algebraic(&args[0]) && is_rational_exponent(&args[1])
        }
        "Sqrt" if args.len() == 1 => is_exact_algebraic(&args[0]),
        _ => false,
      },
      Expr::BinaryOp { op, left, right } => {
        use crate::syntax::BinaryOperator as B;
        match op {
          B::Plus | B::Minus | B::Times | B::Divide => {
            is_exact_algebraic(left) && is_exact_algebraic(right)
          }
          B::Power => is_exact_algebraic(left) && is_rational_exponent(right),
          _ => false,
        }
      }
      Expr::UnaryOp {
        op: crate::syntax::UnaryOperator::Minus,
        operand,
      } => is_exact_algebraic(operand),
      _ => false,
    }
  }
  fn is_rational_exponent(e: &Expr) -> bool {
    match e {
      Expr::Integer(_) => true,
      Expr::FunctionCall { name, args } if name == "Rational" => {
        args.iter().all(|a| matches!(a, Expr::Integer(_)))
      }
      Expr::UnaryOp {
        op: crate::syntax::UnaryOperator::Minus,
        operand,
      } => is_rational_exponent(operand),
      _ => false,
    }
  }
  fn is_clean_real_part(e: &Expr) -> bool {
    !mentions_imaginary_unit(e)
      && !contains_head(e, "Re")
      && !contains_head(e, "Im")
      && crate::functions::predicate_ast::is_numeric_q(e)
  }
  fn contains_head(e: &Expr, head: &str) -> bool {
    match e {
      Expr::FunctionCall { name, args } => {
        name == head || args.iter().any(|a| contains_head(a, head))
      }
      Expr::BinaryOp { left, right, .. } => {
        contains_head(left, head) || contains_head(right, head)
      }
      Expr::UnaryOp { operand, .. } => contains_head(operand, head),
      Expr::List(items) => items.iter().any(|a| contains_head(a, head)),
      _ => false,
    }
  }
  if !mentions_imaginary_unit(z) || !is_exact_algebraic(z) {
    return Ok(None);
  }
  // Split a linear argument in one pass; otherwise ask Re and Im.
  let (re, im) = match super::complex::linear_re_im(z) {
    Some(parts) => parts,
    None => (
      crate::evaluator::evaluate_expr_to_expr(&call1("Re", z.clone()))?,
      crate::evaluator::evaluate_expr_to_expr(&call1("Im", z.clone()))?,
    ),
  };
  if !is_clean_real_part(&re) || !is_clean_real_part(&im) {
    return Ok(None);
  }
  // The parts are already evaluated: combine them with the arithmetic
  // primitives rather than re-evaluating the whole (possibly large) tree.
  let two = Expr::Integer(2);
  let sum =
    plus_ast(&[power_ast(&[re, two.clone()])?, power_ast(&[im, two])?])?;
  sqrt_ast(&[sum]).map(Some)
}

use crate::functions::list_helpers_ast::sorting::mentions_imaginary_unit;

/// If `f` is a negative numeric literal (Integer, Real, or Rational), return
/// its absolute value as an exact Expr; otherwise None. Used by `Abs` to pull
/// the magnitude of a negative coefficient out of a product.
fn negative_literal_abs(f: &Expr) -> Option<Expr> {
  match f {
    Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-*n)),
    Expr::Real(x) if *x < 0.0 => Some(Expr::Real(-*x)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(p), Expr::Integer(q)) = (&args[0], &args[1])
        && ((*p < 0) ^ (*q < 0))
      {
        Some(make_rational(p.abs(), q.abs()))
      } else {
        None
      }
    }
    _ => None,
  }
}

/// If `expr` is a power `base^exp` (in either Power form) whose exponent is a
/// real numeric literal (Integer, Real, or Rational — not symbolic, not
/// complex), return `(base, exp)`. Used by `Abs`/`Sign` for the rule
/// `f[base^exp] = f[base]^exp`, valid for any base when exp is real.
/// Extract `(base, exponent)` from a power expression in either the BinaryOp
/// or FunctionCall["Power", …] representation, for any exponent.
fn as_power(expr: &Expr) -> Option<(&Expr, &Expr)> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    _ => None,
  }
}

fn power_with_real_exponent(expr: &Expr) -> Option<(&Expr, &Expr)> {
  let (base, exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  let exp_is_real_numeric = match exp {
    Expr::Integer(_) | Expr::Real(_) => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!((&args[0], &args[1]), (Expr::Integer(_), Expr::Integer(_)))
    }
    _ => false,
  };
  if exp_is_real_numeric {
    Some((base, exp))
  } else {
    None
  }
}

/// True iff `expr` evaluates to the imaginary unit `I` itself.
fn is_imaginary_unit(expr: &Expr) -> bool {
  matches!(expr, Expr::Identifier(s) | Expr::Constant(s) if s == "I")
    || matches!(
      expr,
      Expr::FunctionCall { name, args }
        if name == "Complex"
          && args.len() == 2
          && matches!(&args[0], Expr::Integer(0))
          && matches!(&args[1], Expr::Integer(1))
    )
}

/// True iff `expr` is a positive real literal (Integer ≥ 1, BigInteger,
/// positive Real, positive Rational). These have a real-valued logarithm,
/// so `posreal^(b I)` lies on the unit circle whenever `b` is real.
fn is_positive_real_literal(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(n) => *n > 0,
    Expr::BigInteger(n) => n > &BigInt::from(0),
    Expr::Real(f) => *f > 0.0,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      (matches!(&args[0], Expr::Integer(n) if *n > 0)
        && matches!(&args[1], Expr::Integer(n) if *n > 0))
    }
    _ => false,
  }
}

/// Collect a Times product into a flat list of factors. Handles both the
/// `FunctionCall { name: "Times", args }` form and the binary-operator
/// tree form `BinaryOp { op: Times, left, right }`.
fn collect_times_factors<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) -> bool {
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        collect_times_factors(a, out);
      }
      true
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      collect_times_factors(left, out);
      collect_times_factors(right, out);
      true
    }
    _ => {
      out.push(expr);
      false
    }
  }
}

/// True iff `expr` is a value with zero real part and a non-zero
/// imaginary part — i.e. it lies on the imaginary axis. Recognized forms:
///   - `I` itself
///   - `Complex[0, n]` (the canonical pure-imaginary literal)
///   - `Times[..., I, ...]` where every non-`I` factor is syntactically
///     real (mentions no `I`).
fn is_purely_imaginary_product(expr: &Expr) -> bool {
  if is_imaginary_unit(expr) {
    return true;
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "Complex"
    && args.len() == 2
    && matches!(&args[0], Expr::Integer(0))
    && !matches!(&args[1], Expr::Integer(0))
  {
    return true;
  }
  // Try to flatten a Times product (FunctionCall or BinaryOp). If the
  // expression isn't a product, give up.
  let mut factors: Vec<&Expr> = Vec::new();
  let is_times = collect_times_factors(expr, &mut factors);
  if !is_times {
    return false;
  }
  let mut i_count = 0;
  for f in &factors {
    if is_imaginary_unit(f) {
      i_count += 1;
    } else if mentions_imaginary_unit(f) {
      return false;
    }
  }
  i_count == 1
}

/// Sign[x] - Sign of a number (-1, 0, or 1)
/// For complex z: Sign[z] = z / Abs[z]
pub fn sign_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Sign expects exactly 1 argument".into(),
    ));
  }
  // Sign of a unit-magnitude power is the power itself:
  //   Sign[I^realexp]    → I^realexp     (|I^realexp| = 1)
  //   Sign[posreal^(b I)] → posreal^(b I) (|a^(b I)| = 1 for a>0, b real)
  // Detected structurally: I^x where x mentions no I, or a^(c*I) where a
  // is a positive real literal and c is real (i.e. the exponent is a Times
  // product whose only I-mentioning factor is I itself).
  let power_parts: Option<(&Expr, &Expr)> = match &args[0] {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    Expr::FunctionCall { name, args: pargs }
      if name == "Power" && pargs.len() == 2 =>
    {
      Some((&pargs[0], &pargs[1]))
    }
    _ => None,
  };
  if let Some((base, exp)) = power_parts
    && ((is_imaginary_unit(base) && !mentions_imaginary_unit(exp))
      || (is_positive_real_literal(base) && is_purely_imaginary_product(exp)))
  {
    return Ok(args[0].clone());
  }
  // Sign[b^z] = b^(I Im[z]) for a strictly-positive real base b. Since
  // b^z = E^(z Log b) with |b^z| = b^Re[z], Sign = b^z / b^Re[z] = b^(z - Re[z])
  // = b^(I Im[z]). Mirrors the Abs[b^z] = b^Re[z] rule (Sign[E^x] = E^(I Im[x]),
  // Sign[2^x] = 2^(I Im[x])). The purely-imaginary-exponent case above already
  // returned the expression unchanged.
  if let Some((base, exp)) = power_parts
    && is_strictly_positive_real(base)
  {
    let im_exp = call1("Im", exp.clone());
    let new_exp = times(vec![id_expr("I"), im_exp]);
    return crate::evaluator::evaluate_expr_to_expr(&pow(
      base.clone(),
      new_exp,
    ));
  }
  // Handle Infinity, -Infinity, ComplexInfinity, Indeterminate
  if matches!(&args[0], Expr::Identifier(s) if s == "Infinity") {
    return Ok(Expr::Integer(1));
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "ComplexInfinity") {
    return Ok(id_expr("Indeterminate"));
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  // Check for -Infinity (UnaryOp::Minus applied to Infinity)
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = &args[0]
    && matches!(operand.as_ref(), Expr::Identifier(s) if s == "Infinity")
  {
    return Ok(Expr::Integer(-1));
  }
  // Check for negative infinity: Times[n, Infinity] where n < 0
  if let Expr::FunctionCall { name, args: fargs } = &args[0]
    && name == "Times"
  {
    let has_infinity = fargs
      .iter()
      .any(|a| matches!(a, Expr::Identifier(s) if s == "Infinity"));
    if has_infinity {
      let coeff = fargs.iter().find_map(|a| {
        if let Expr::Integer(n) = a {
          Some(*n as f64)
        } else {
          try_eval_to_f64(a)
        }
      });
      if let Some(c) = coeff {
        if c < 0.0 {
          return Ok(Expr::Integer(-1));
        } else if c > 0.0 {
          return Ok(Expr::Integer(1));
        }
      }
    }
  }
  match numeric_real_sign(&args[0]) {
    Some(NumericSign::Known(s)) => return Ok(Expr::Integer(i128::from(s))),
    Some(NumericSign::Undecidable) => return Ok(unevaluated("Sign", args)),
    None => {}
  }
  // `Sign[Times[r1, r2, ..., z]]` where every `ri` is a positive
  // *exact* real factor and `z` is an exact complex literal: pull the
  // reals out and recurse on the lone complex factor.
  // |Times[r..., z]| = (r1...rk) |z|, so the product divided by its
  // magnitude equals `z / |z| = Sign[z]`. Inexact factors (Real /
  // BigFloat) are intentionally excluded so the inexact-complex
  // numerical fallback can still produce a Real-coefficient answer.
  fn is_exact_positive(f: &Expr) -> bool {
    fn inner(f: &Expr) -> bool {
      match f {
        Expr::Integer(n) => *n > 0,
        Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2 =>
        {
          matches!(&args[0], Expr::Integer(n) if *n > 0)
            && matches!(&args[1], Expr::Integer(d) if *d > 0)
        }
        // `Power[positive_exact, exact_real]` — `2^(-1/2)` etc. The base
        // must be strictly positive; no non-real exponent (which would
        // introduce an imaginary phase). We don't recurse into the
        // exponent's positivity since real-valued exponents on a
        // positive base always give a positive result.
        Expr::FunctionCall { name, args }
          if name == "Power" && args.len() == 2 =>
        {
          inner(&args[0]) && {
            // Exponent must not contain `I` to keep the result real.
            !mentions_imaginary_unit(&args[1])
          }
        }
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } => inner(left) && !mentions_imaginary_unit(right),
        _ => is_positive_real_literal(f) && !matches!(f, Expr::Real(_)),
      }
    }
    inner(f)
  }
  if let Expr::FunctionCall {
    name,
    args: factors,
  } = &args[0]
    && name == "Times"
    && factors.len() >= 2
  {
    let mut complex_factor: Option<Expr> = None;
    let mut all_positive_reals_or_one_complex = true;
    for f in factors {
      if try_extract_complex_exact(f).is_some()
        && !matches!(f, Expr::Integer(_))
        && !matches!(f, Expr::FunctionCall { name, .. } if name == "Rational")
      {
        if complex_factor.is_some() {
          all_positive_reals_or_one_complex = false;
          break;
        }
        complex_factor = Some(f.clone());
      } else if !is_exact_positive(f) {
        all_positive_reals_or_one_complex = false;
        break;
      }
    }
    if all_positive_reals_or_one_complex && let Some(z) = complex_factor {
      return sign_ast(&[z]);
    }
  }
  // Handle complex numbers: Sign[a + b*I] = (a + b*I) / Abs[a + b*I]
  if let Some(((rn, rd), (in_, id))) = try_extract_complex_exact(&args[0]) {
    let (rn, rd) = rat_reduce(rn, rd);
    let (in_, id) = rat_reduce(in_, id);
    if in_ == 0 {
      // Pure real - already handled above by try_eval_to_f64
      return Ok(Expr::Integer(if rn > 0 {
        1
      } else if rn < 0 {
        -1
      } else {
        0
      }));
    }
    // Compute |z|^2 = (rn/rd)^2 + (in_/id)^2 = (rn^2*id^2 + in_^2*rd^2) / (rd^2*id^2)
    if let (Some(abs2_num), Some(abs2_den)) = (
      rn.checked_mul(rn)
        .and_then(|a| id.checked_mul(id).and_then(|b| a.checked_mul(b)))
        .and_then(|a| {
          in_
            .checked_mul(in_)
            .and_then(|c| rd.checked_mul(rd).and_then(|d| c.checked_mul(d)))
            .and_then(|b| a.checked_add(b))
        }),
      rd.checked_mul(rd)
        .and_then(|a| id.checked_mul(id).and_then(|b| a.checked_mul(b))),
    ) {
      // Simplify |z|^2 fraction
      let (abs2_n, abs2_d) = rat_reduce(abs2_num, abs2_den);

      // Check if |z|^2 is a perfect square (so |z| is rational)
      let abs2_sqrt = (abs2_n as f64).sqrt().round() as i128;
      let den_sqrt = (abs2_d as f64).sqrt().round() as i128;
      if abs2_sqrt * abs2_sqrt == abs2_n
        && den_sqrt * den_sqrt == abs2_d
        && abs2_sqrt != 0
      {
        // |z| = abs2_sqrt / den_sqrt
        // Sign = z / |z| = (rn/rd + (in_/id)*I) * (den_sqrt/abs2_sqrt)
        // Real part: (rn * den_sqrt) / (rd * abs2_sqrt)
        // Imag part: (in_ * den_sqrt) / (id * abs2_sqrt)
        let sign_re_num = rn.checked_mul(den_sqrt);
        let sign_re_den = rd.checked_mul(abs2_sqrt);
        let sign_im_num = in_.checked_mul(den_sqrt);
        let sign_im_den = id.checked_mul(abs2_sqrt);
        if let (Some(srn), Some(srd), Some(sin), Some(sid)) =
          (sign_re_num, sign_re_den, sign_im_num, sign_im_den)
        {
          return Ok(build_complex_expr(srn, srd, sin, sid));
        }
      } else {
        // |z| is irrational: Sign[z] = g / Sqrt[|g|^2] for the primitive
        // Gaussian integer g along z (clear the denominators, then the
        // common content): Sign[1/2 + I/3] is (3 + 2 I)/Sqrt[13].
        fn gcd(a: i128, b: i128) -> i128 {
          if b == 0 { a.abs() } else { gcd(b, a % b) }
        }
        let l = rd / gcd(rd, id) * id;
        let (gre, gim) = (rn * (l / rd), in_ * (l / id));
        let c = gcd(gre, gim).max(1);
        let (gre, gim) = (gre / c, gim / c);
        if let Some(norm) = gre
          .checked_mul(gre)
          .and_then(|a| gim.checked_mul(gim).and_then(|b| a.checked_add(b)))
        {
          return crate::evaluator::evaluate_expr_to_expr(&div2(
            build_complex_expr(gre, 1, gim, 1),
            make_sqrt(Expr::Integer(norm)),
          ));
        }
        let z_expr = build_complex_expr(rn, rd, in_, id);
        let abs_expr = make_sqrt(make_rational(abs2_n, abs2_d));
        return Ok(div2(z_expr, abs_expr));
      }
    }
  }
  // An exact number with a real and an imaginary part, such as `Pi + 2 I`:
  // z / Abs[z].
  if crate::functions::predicate_ast::is_numeric_q(&args[0])
    && !contains_inexact_real(&args[0])
    && let Some((re, im)) =
      crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
        &args[0],
      )
    && numeric_real_sign(&re).is_some()
    && matches!(numeric_real_sign(&im), Some(NumericSign::Known(s)) if s != 0)
  {
    let square = |e: Expr| pow(e, Expr::Integer(2));
    let norm = crate::evaluator::evaluate_expr_to_expr(&plus(vec![
      square(re),
      square(im),
    ]))?;
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      args[0].clone(),
      make_sqrt(norm),
    ));
  }
  // An arbitrary-precision complex number is z / Abs[z] at its precision,
  // and an imaginary one exactly `I` or `-I` (`Sign[3.`20 I]` is `I`).
  if !crate::functions::math_ast::jacobi::contains_machine_real(&args[0])
    && contains_inexact_real(&args[0])
    && crate::functions::predicate_ast::is_complex_number(&args[0])
    && let Some((re, im)) =
      crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
        &args[0],
      )
    && !matches!(im, Expr::Integer(0))
  {
    if matches!(re, Expr::Integer(0)) {
      return crate::evaluator::evaluate_expr_to_expr(&times(vec![
        sign_ast(std::slice::from_ref(&im))?,
        id_expr("I"),
      ]));
    }
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      args[0].clone(),
      call1("Abs", args[0].clone()),
    ));
  }
  // Inexact complex (e.g. 1. + I, 2. + 3 I): produce a numerical Sign.
  // We trigger this only when the expression actually contains a Real or
  // BigFloat literal — otherwise leave symbolic forms like Sign[Pi + I]
  // alone for a future symbolic implementation.
  fn has_real_or_bigfloat(expr: &Expr) -> bool {
    match expr {
      Expr::Real(_) | Expr::BigFloat(_, _) => true,
      Expr::BinaryOp { left, right, .. } => {
        has_real_or_bigfloat(left) || has_real_or_bigfloat(right)
      }
      Expr::UnaryOp { operand, .. } => has_real_or_bigfloat(operand),
      Expr::FunctionCall { args, .. } | Expr::List(args) => {
        args.iter().any(has_real_or_bigfloat)
      }
      _ => false,
    }
  }
  if has_real_or_bigfloat(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im != 0.0
  {
    let abs = (re * re + im * im).sqrt();
    if abs > 0.0 {
      return Ok(plus(vec![
        Expr::Real(re / abs),
        times(vec![Expr::Real(im / abs), id_expr("I")]),
      ]));
    }
  }
  // `Sign[Complex[-2., 0.]]` is the machine complex `-1. + 0.*I`.
  if let Some((re, im)) = machine_complex_parts(&args[0]) {
    let abs = (re * re + im * im).sqrt();
    if abs > 0.0 {
      return Ok(machine_complex_result(re / abs, im / abs));
    }
  }
  // Sign[Sign[x]] = Sign[x] (idempotent).
  if let Expr::FunctionCall { name, args: inner } = &args[0]
    && name == "Sign"
    && inner.len() == 1
  {
    return Ok(args[0].clone());
  }
  // Sign[Times[...]]: Sign is multiplicative. Pull the sign of each
  // real-constant factor out (positive → 1, negative → -1) and I (Sign[I] = I),
  // keeping the remaining factors under a single Sign. E.g. Sign[-2 x] =
  // -Sign[x], Sign[I x] = I Sign[x]. Matches wolframscript.
  {
    let mut factors: Vec<&Expr> = Vec::new();
    let is_times = collect_times_factors(&args[0], &mut factors);
    if is_times && factors.len() >= 2 {
      let mut pulled: Vec<Expr> = Vec::new();
      let mut kept: Vec<Expr> = Vec::new();
      let mut simplified = false;
      for f in &factors {
        if is_strictly_positive_real(f) {
          simplified = true; // Sign = 1, drop it
        } else if negative_literal_abs(f).is_some() {
          pulled.push(Expr::Integer(-1));
          simplified = true;
        } else if is_imaginary_unit(f) {
          pulled.push(id_expr("I"));
          simplified = true;
        } else if crate::functions::predicate_ast::is_numeric_q(f)
          || power_with_real_exponent(f).is_some()
        {
          // (A number whose sign is not known stays with the rest.)
          let sign = sign_ast(std::slice::from_ref(*f))?;
          if matches!(&sign, Expr::FunctionCall { name, .. } if name == "Sign")
          {
            kept.push((*f).clone());
          } else {
            pulled.push(sign);
            simplified = true;
          }
        } else {
          kept.push((*f).clone());
        }
      }
      // With a machine number, `I` is the machine complex `0. + 1.*I`.
      let machine = factors.iter().any(|f| matches!(f, Expr::Real(_)));
      let is_i = |e: &Expr| matches!(e, Expr::Identifier(n) if n == "I");
      if machine
        && !kept.is_empty()
        && pulled.iter().filter(|e| is_i(e)).count() == 1
        && pulled
          .iter()
          .all(|e| is_i(e) || matches!(e, Expr::Integer(_)))
      {
        let negative = pulled
          .iter()
          .filter(|e| matches!(e, Expr::Integer(-1)))
          .count();
        let im = if negative % 2 == 1 { -1.0 } else { 1.0 };
        let sign = crate::evaluator::evaluate_expr_to_expr(&call1(
          "Sign",
          if kept.len() == 1 {
            kept.remove(0)
          } else {
            times(kept)
          },
        ))?;
        return Ok(times(vec![machine_complex_result(0.0, im), sign]));
      }
      if simplified {
        let mut all = pulled;
        if !kept.is_empty() {
          let kept_prod = if kept.len() == 1 {
            kept.into_iter().next().unwrap()
          } else {
            times(kept)
          };
          all.push(call1("Sign", kept_prod));
        }
        let result = match all.len() {
          0 => Expr::Integer(1),
          1 => all.into_iter().next().unwrap(),
          _ => times(all),
        };
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
    }
  }
  // Sign[base^exp] = Sign[base]^exp for a real numeric exponent
  // (z^n / |z^n| = (z/|z|)^n).
  if let Some((base, exp)) = power_with_real_exponent(&args[0]) {
    let sign_base = sign_ast(std::slice::from_ref(base))?;
    return crate::evaluator::evaluate_expr_to_expr(&pow(
      sign_base,
      exp.clone(),
    ));
  }
  Ok(unevaluated("Sign", args))
}

/// Sqrt[x] - Square root
/// `-x` with the sign taken into the sum, when `x` is an exact numeric sum
/// (or a positive rational times one) whose value is a negative real.
fn negated_negative_exact_sum(x: &Expr) -> Option<Expr> {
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
  let (coefficient, sum) = match x {
    e if is_sum(e) => (None, e),
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && (matches!(&args[0], Expr::Integer(n) if *n > 0)
          || matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Rational"))
        && is_sum(&args[1]) =>
    {
      (Some(args[0].clone()), &args[1])
    }
    _ => return None,
  };
  if let Some(c) = &coefficient
    && try_eval_to_f64(c).is_none_or(|v| v <= 0.0)
  {
    return None;
  }
  if !crate::functions::predicate_ast::is_numeric_q(sum)
    || crate::functions::math_ast::contains_imaginary_unit(sum)
    || !try_eval_to_f64(sum).is_some_and(|v| v < 0.0)
  {
    return None;
  }
  let terms = match &crate::evaluator::evaluate_expr_to_expr(sum).ok()? {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    _ => return None,
  };
  let negated_sum = crate::evaluator::evaluate_expr_to_expr(&call(
    "Plus",
    terms
      .into_iter()
      .map(|t| call("Times", vec![Expr::Integer(-1), t]))
      .collect(),
  ))
  .ok()?;
  Some(match coefficient {
    Some(c) => call("Times", vec![c, negated_sum]),
    None => negated_sum,
  })
}

pub fn sqrt_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Sqrt expects exactly 1 argument".into(),
    ));
  }
  if let Some(flipped) =
    crate::functions::math_ast::negative_content_into_sum(&args[0])?
  {
    return sqrt_ast(&[flipped]);
  }
  // `Sqrt[-(-1)^(2/3)]` is a power of -1.
  if super::arithmetic::negated_root_of_unity(&args[0]).is_some() {
    return power_two(&args[0], &make_rational(1, 2));
  }
  // A positive numeric product of sums is Power's, which keeps it as one
  // radical or turns it into a reciprocal one: `Sqrt[1/(3 (1 + Sqrt[5]))]`
  // is `1/Sqrt[3 (1 + Sqrt[5])]`. (Power hands a square root it leaves
  // alone back to Sqrt, so this is done once.)
  thread_local! {
    static IN_POWER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
  }
  if !IN_POWER.with(std::cell::Cell::get)
    && matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Times")
    && crate::functions::math_ast::is_positive_numeric_sum_product(&args[0])
  {
    IN_POWER.with(|f| f.set(true));
    let result = power_two(&args[0], &make_rational(1, 2));
    IN_POWER.with(|f| f.set(false));
    // Taken only while it stays one radical; a split one is left to Sqrt.
    let result = result?;
    if crate::functions::math_ast::radical_factor_count(&result) <= 1 {
      return Ok(result);
    }
  }
  // A symbolic product with a negative number is Power's: the negated rest
  // stays whole under the root (`Sqrt[-4 x y]` is `2 Sqrt[-(x y)]`).
  if let Expr::FunctionCall {
    name,
    args: factors,
  } = &args[0]
    && name == "Times"
    && factors.iter().any(|f| match f {
      Expr::Integer(n) => *n < -1,
      Expr::FunctionCall { name, args } if name == "Rational" => {
        matches!(args.first(), Some(Expr::Integer(p)) if *p < 0)
      }
      _ => false,
    })
    && !crate::functions::predicate_ast::is_numeric_q(&args[0])
  {
    return power_two(&args[0], &make_rational(1, 2));
  }
  // An infinity raises its direction: `Sqrt[-Infinity]` is
  // `DirectedInfinity[I]`, as Power gives it.
  if crate::functions::math_ast::infinity_direction(&args[0]).is_some() {
    return crate::functions::math_ast::power_two(
      &args[0],
      &crate::functions::math_ast::make_rational(1, 2),
    );
  }
  // Sqrt is monotonic increasing on [0, ∞): map it over each interval span.
  if let Some(r) =
    crate::functions::interval_ast::map_monotonic_interval("Sqrt", &args[0])
  {
    return Ok(r);
  }
  // A time series keeps its stamps, the root taken value by value.
  if let Some(r) =
    crate::functions::timeseries_ast::try_series_arithmetic("Sqrt", args)
  {
    return Ok(r);
  }
  // Strip a top-level Unevaluated wrapper before computing.
  if let Expr::FunctionCall { name, args: u_args } = &args[0]
    && name == "Unevaluated"
    && u_args.len() == 1
  {
    return sqrt_ast(&[u_args[0].clone()]);
  }
  // The root of the reciprocal of a positive number is the reciprocal of
  // its root (`Sqrt[1/(5 - Sqrt[5])]` → `1/Sqrt[5 - Sqrt[5]]`), as
  // `power_two` does for any rational exponent.
  let reciprocal_of = match &args[0] {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(-1)) => Some(left.as_ref()),
    Expr::FunctionCall { name, args: pa }
      if name == "Power"
        && pa.len() == 2
        && matches!(&pa[1], Expr::Integer(-1)) =>
    {
      Some(&pa[0])
    }
    _ => None,
  };
  if let Some(b) = reciprocal_of
    && matches!(b, Expr::FunctionCall { name, .. } if name == "Plus")
    && let Some(v) = crate::functions::math_ast::try_eval_to_f64(b)
    && v != 0.0
  {
    let minus_half = Expr::FunctionCall {
      name: "Rational".to_string(),
      args: vec![Expr::Integer(-1), Expr::Integer(2)].into(),
    };
    if v > 0.0 {
      return crate::functions::math_ast::power_two(b, &minus_half);
    }
    // A negative sum: `Sqrt[1/(1 - Sqrt[2])]` is `I/Sqrt[-1 + Sqrt[2]]`.
    let negated = times_ast(&[Expr::Integer(-1), b.clone()])?;
    if matches!(&negated, Expr::FunctionCall { name, .. } if name == "Plus") {
      let root = crate::functions::math_ast::power_two(&negated, &minus_half)?;
      return times_ast(&[Expr::Identifier("I".into()), root]);
    }
  }
  // A Gaussian rational with a Gaussian rational root, e.g. `Sqrt[2 I]`.
  if let Some(result) = try_sqrt_gaussian(&args[0]) {
    return Ok(result);
  }
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  // Sqrt[Infinity] = Infinity
  if matches!(&args[0], Expr::Identifier(s) if s == "Infinity") {
    return Ok(id_expr("Infinity"));
  }
  // Sqrt[ComplexInfinity] = ComplexInfinity
  if matches!(&args[0], Expr::Identifier(s) if s == "ComplexInfinity") {
    return Ok(id_expr("ComplexInfinity"));
  }
  // An exact sum that is a negative real number is `I` times the root of
  // its negation: `Sqrt[-3 - Sqrt[17]]` is `I Sqrt[3 + Sqrt[17]]`, and the
  // negation goes into the sum (`Sqrt[(-3 - Sqrt[17])/2]` is
  // `I Sqrt[(3 + Sqrt[17])/2]`).
  if let Some(negated) = negated_negative_exact_sum(&args[0]) {
    let root =
      crate::evaluator::evaluate_expr_to_expr(&call("Sqrt", vec![negated]))?;
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Times",
      vec![Expr::Identifier("I".to_string()), root],
    ));
  }
  // Sqrt of an arbitrary-precision BigFloat: delegate to Power[base, 1/2] so
  // the precision-tracked bigfloat path computes it (rather than leaving
  // `Sqrt[2.`30.]` unevaluated).
  if matches!(&args[0], Expr::BigFloat(_, _)) {
    return power_two(&args[0], &make_rational(1, 2));
  }
  // Sqrt of a power whose exponents combine — either the inner exponent is
  // numeric with magnitude below 1 (`Sqrt[Sqrt[z]]` = z^(1/4)) or the inner
  // base is a known-positive real (`Sqrt[Pi^(-1)]` = Pi^(-1/2)). Power[base,
  // 1/2] owns that branch-safety rule, so delegate to it.
  {
    let nested = match &args[0] {
      Expr::FunctionCall { name, args: a }
        if name == "Sqrt" && a.len() == 1 =>
      {
        Some((a[0].clone(), make_rational(1, 2)))
      }
      Expr::FunctionCall { name, args: a }
        if name == "Power" && a.len() == 2 =>
      {
        Some((a[0].clone(), a[1].clone()))
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => Some(((**left).clone(), (**right).clone())),
      _ => None,
    };
    if let Some((base, e)) = nested
      && (inner_exp_abs_lt_one(&e)
        || is_pos_numeric(&base)
          && crate::functions::math_ast::is_real_numeric(&e))
    {
      return power_two(&args[0], &make_rational(1, 2));
    }
  }
  // `Sqrt[1/(2 Pi)]` is `1/Sqrt[2 Pi]` (see `flip_unit_fraction_radicand`).
  if let Some(flipped) =
    crate::functions::math_ast::flip_unit_fraction_radicand(&args[0])?
  {
    return power_two(&flipped, &make_rational(-1, 2));
  }
  if let Some(split) = crate::functions::math_ast::root_of_constant_powers(
    &args[0],
    &make_rational(1, 2),
  )? {
    return Ok(split);
  }
  // Sqrt[I] / Sqrt[-I]: delegate to Power[base, 1/2] so the imaginary-unit
  // canonicalization (Sqrt[I] = (-1)^(1/4), Sqrt[-I] = -(-1)^(3/4)) applies.
  if matches!(&args[0], Expr::Identifier(s) if s == "I")
    || matches!(&args[0],
      Expr::UnaryOp { op: UnaryOperator::Minus, operand }
        if matches!(operand.as_ref(), Expr::Identifier(s) if s == "I"))
  {
    return power_two(&args[0], &make_rational(1, 2));
  }
  // Positive rational square content can leave a complex radical without
  // changing its principal branch. Keep this in Sqrt's shared path so
  // Power[z, 1/2] uses the same exact normalization.
  if let Some(((rn, rd), (im, id))) = try_extract_complex_exact_big(&args[0])
    && im != BigInt::from(0)
  {
    if rn == BigInt::from(0) && (im == id || im == -&id) {
      let unit = if im < BigInt::from(0) {
        call("Complex", vec![Expr::Integer(0), Expr::Integer(-1)])
      } else {
        id_expr("I")
      };
      return power_two(&unit, &make_rational(1, 2));
    }
    let numerator = gcd_bigint(&(&rn * &id), &(&im * &rd));
    let denominator = &rd * &id;
    let common = gcd_bigint(&numerator, &denominator);
    let (outside_n, _) = extract_square_factor_big(&(numerator / &common));
    let (outside_d, _) = extract_square_factor_big(&(denominator / common));
    if outside_n != BigInt::from(1) || outside_d != BigInt::from(1) {
      let nsq = &outside_n * &outside_n;
      let dsq = &outside_d * &outside_d;
      let primitive = big_complex_to_expr(&(
        (&rn * &dsq, &rd * &nsq),
        (&im * &dsq, &id * &nsq),
      ));
      let primitive = crate::evaluator::evaluate_expr_to_expr(&primitive)?;
      return times_ast(&[
        make_rational_expr(&outside_n, &outside_d),
        sqrt_ast(&[primitive])?,
      ]);
    }
  }
  // Sqrt of an inexact complex number (a machine float with a nonzero
  // imaginary part, e.g. `2.0 + 3.0 I`) numericizes via Power[base, 1/2] to
  // match wolframscript, rather than staying wrapped as a symbolic Sqrt[…].
  // Exact complex arguments like `2 + 3 I` have no Real component and are left
  // symbolic.
  if machine_complex_parts(&args[0]).is_some() {
    return power_two(&args[0], &make_rational(1, 2));
  }
  // Handle Sqrt[Quantity[mag, unit]] by delegating to Power[quantity, 1/2]
  if crate::functions::quantity_ast::is_quantity(&args[0]).is_some() {
    let half = make_rational(1, 2);
    if let Some(result) =
      crate::functions::quantity_ast::try_quantity_power(&args[0], &half)
    {
      return result;
    }
  }
  // Sqrt[-q] for a negative exact rational q → I * Sqrt[q]
  if let Some((n, d)) = expr_to_big_rational(&args[0])
    && n.sign() == num_bigint::Sign::Minus
  {
    let sqrt_pos = sqrt_ast(&[make_rational_expr(&-n, &d)])?;
    return times_ast(&[id_expr("I"), sqrt_pos]);
  }
  match &args[0] {
    // Perfect squares: Sqrt[0]=0, Sqrt[1]=1, Sqrt[4]=2, etc.
    Expr::Integer(n) if *n >= 0 => {
      // Exact perfect square via BigInt (f64 sqrt is imprecise near i128 max).
      let bn = BigInt::from(*n);
      let r = bn.sqrt();
      if &r * &r == bn {
        return Ok(bigint_to_expr(r));
      }
      // Partial extraction, e.g. Sqrt[12] = 2*Sqrt[3].
      let (outside, inside) = extract_square_factor_big(&bn);
      if outside > BigInt::from(1) {
        let sqrt_part = make_sqrt(bigint_to_expr(inside));
        return times_ast(&[bigint_to_expr(outside), sqrt_part]);
      }
      // Not a perfect square, return symbolic
      Ok(make_sqrt(args[0].clone()))
    }
    // Sqrt of a BigInteger: extract the largest perfect-square factor, e.g.
    // Sqrt[10^41] -> 10^20 Sqrt[10].
    Expr::BigInteger(n) if *n >= BigInt::from(0) => {
      let r = n.sqrt();
      if &r * &r == *n {
        return Ok(bigint_to_expr(r));
      }
      let (outside, inside) = extract_square_factor_big(n);
      if outside > BigInt::from(1) {
        let sqrt_part = make_sqrt(bigint_to_expr(inside));
        return times_ast(&[bigint_to_expr(outside), sqrt_part]);
      }
      Ok(make_sqrt(args[0].clone()))
    }
    // Sqrt[Rational[a, b]] — simplify by extracting perfect square factors
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      // Numerator and denominator each give up their square factor, leaving
      // `(n_out / d_out) * Sqrt[n_in / d_in]`. Everything runs in BigInt, so a
      // numerator past i128 (e.g. Sqrt[2744*10^90/729] = 14*10^45/27 *
      // Sqrt[14], reached via Skewness/Correlation of large-integer lists) is
      // handled by the same code as a small one.
      let to_big = |e: &Expr| -> Option<BigInt> {
        match e {
          Expr::Integer(v) if *v >= 0 => Some(BigInt::from(*v)),
          Expr::BigInteger(v) if *v >= BigInt::from(0) => Some(v.clone()),
          _ => None,
        }
      };
      if let (Some(nb), Some(db)) = (to_big(&rargs[0]), to_big(&rargs[1]))
        && db > BigInt::from(0)
      {
        let one = BigInt::from(1);
        let (n_out, n_in) = extract_square_factor_big(&nb);
        let (d_out, d_in) = extract_square_factor_big(&db);
        let coeff = make_rational_expr(&n_out.clone(), &d_out.clone());
        if n_in == one && d_in == one {
          return Ok(coeff);
        }
        let radicand = if d_in == one {
          make_sqrt(bigint_to_expr(n_in))
        } else if n_in == one {
          power_ast(&[bigint_to_expr(d_in), make_rational(-1, 2)])?
        } else {
          make_sqrt(make_rational_expr(&n_in, &d_in))
        };
        if matches!(&coeff, Expr::Integer(1)) {
          return Ok(radicand);
        }
        return times_ast(&[coeff, radicand]);
      }
      Ok(make_sqrt(args[0].clone()))
    }
    Expr::Real(f) if *f >= 0.0 => Ok(Expr::Real(f.sqrt())),
    // Sqrt of a negative machine real is the numeric imaginary 0. + Sqrt[|f|] I
    // (an inexact base forces a numeric complex result, matching wolframscript).
    Expr::Real(f) => {
      let complex =
        call("Complex", vec![Expr::Real(0.0), Expr::Real((-*f).sqrt())]);
      crate::evaluator::evaluate_expr_to_expr(&complex)
    }
    // Sqrt[base^(2n)] → base^n only when base is known non-negative
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } if matches!(exp.as_ref(), Expr::Integer(n) if *n > 0 && n % 2 == 0)
      && is_known_non_negative(base) =>
    {
      if let Expr::Integer(n) = exp.as_ref() {
        let half = n / 2;
        if half == 1 {
          return Ok(*base.clone());
        }
        return Ok(pow2(*base.clone(), Expr::Integer(half)));
      }
      Ok(make_sqrt(args[0].clone()))
    }
    // Sqrt[b^(2n)] for a numeric quantity b with a negative value is
    // (-b)^n: Sqrt[(1 - Sqrt[2])^2] is -1 + Sqrt[2].
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left: base,
      right: exp,
    } if matches!(exp.as_ref(), Expr::Integer(n) if *n > 0 && n % 2 == 0)
      && crate::functions::predicate_ast::is_numeric_q(base)
      && crate::functions::math_ast::try_eval_to_f64(base)
        .is_some_and(|v| v < 0.0) =>
    {
      let Expr::Integer(n) = exp.as_ref() else {
        unreachable!()
      };
      let negated = times_ast(&[Expr::Integer(-1), *base.clone()])?;
      if *n == 2 {
        return Ok(negated);
      }
      power_two(&negated, &Expr::Integer(n / 2))
    }
    // Sqrt of a product: Sqrt[n * expr^2 * ...] → simplify factors.
    // Products reach here in either shape — `Times[…]` and the binary-operator
    // tree — and `collect_multiplicative_factors` flattens both, so the guard
    // has to admit both (it used to require the `Times[…]` head, which left
    // `Sqrt[-x/3]` unsimplified).
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    }
    | Expr::FunctionCall { name: _, args: _ }
      if matches!(
        &args[0],
        Expr::BinaryOp {
          op: BinaryOperator::Times,
          ..
        }
      ) || matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Times") =>
    {
      let factors =
        crate::functions::polynomial_ast::collect_multiplicative_factors(
          &args[0],
        );
      if let Some(root) = super::arithmetic::root_of_scaled_numeric_sum(
        &args[0],
        &make_rational(1, 2),
      )? {
        return Ok(root);
      }
      if let Some(split) = split_numeric_radicand(&factors) {
        return split;
      }
      // Separate into: integer part, squared symbolic factors, remainder
      let mut int_product = BigInt::from(1);
      // The denominator of a rational factor, whose square part comes out of
      // the radical just like the numerator's: Sqrt[Pi/18] → Sqrt[Pi/2]/3.
      let mut den_product = BigInt::from(1);
      let mut outside: Vec<Expr> = Vec::new(); // factors to move outside sqrt
      let mut inside: Vec<Expr> = Vec::new(); // factors to keep inside sqrt

      for f in &factors {
        match f {
          _ if expr_to_big_rational(f).is_some() => {
            let (n, d) = expr_to_big_rational(f).unwrap();
            int_product *= n;
            den_product *= d;
          }
          // expr^2 → move expr outside only if expr is known non-negative
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left: base,
            right: exp,
          } if matches!(exp.as_ref(), Expr::Integer(2))
            && is_known_non_negative(base) =>
          {
            outside.push(*base.clone());
          }
          // expr^(2n) → move expr^n outside (for any even n, including negative)
          // only if expr is known non-negative
          Expr::BinaryOp {
            op: BinaryOperator::Power,
            left: base,
            right: exp,
          } if matches!(exp.as_ref(), Expr::Integer(n) if n % 2 == 0 && *n != 0)
            && is_known_non_negative(base) =>
          {
            if let Expr::Integer(n) = exp.as_ref() {
              let half = n / 2;
              if half == 1 {
                outside.push(*base.clone());
              } else {
                outside.push(pow2(*base.clone(), Expr::Integer(half)));
              }
            }
          }
          // Power[base, even_n] (FunctionCall form) → move base^(n/2) outside
          // only if base is known non-negative
          Expr::FunctionCall {
            name: pname,
            args: pargs,
          } if pname == "Power"
            && pargs.len() == 2
            && matches!(&pargs[1], Expr::Integer(n) if n % 2 == 0 && *n != 0)
            && is_known_non_negative(&pargs[0]) =>
          {
            if let Expr::Integer(n) = &pargs[1] {
              let half = n / 2;
              if half == 1 {
                outside.push(pargs[0].clone());
              } else {
                outside.push(pow2(pargs[0].clone(), Expr::Integer(half)));
              }
            }
          }
          _ => {
            inside.push(f.clone());
          }
        }
      }

      // Handle the rational part: extract perfect square factors from the
      // numerator and the denominator separately.
      let one = BigInt::from(1);
      let negative = int_product.sign() == num_bigint::Sign::Minus;
      let (int_outside, int_inside) =
        extract_square_factor_big(&num_traits::Signed::abs(&int_product));
      let (den_outside, den_inside) = extract_square_factor_big(&den_product);

      if int_outside <= one && den_outside <= one && outside.is_empty() {
        // No simplification possible
        if let Some(result) = try_sqrt_gaussian(&args[0]) {
          return Ok(result);
        }
        return Ok(make_sqrt(args[0].clone()));
      }

      // Build outside factors
      if int_outside > one || den_outside > one {
        outside.insert(0, make_rational_expr(&int_outside, &den_outside));
      }

      // Build inside factors
      if int_inside > one || den_inside > one {
        inside.insert(0, make_rational_expr(&int_inside, &den_inside));
      }
      let sign = if negative { -1 } else { 1 };
      if sign < 0 {
        inside.insert(0, Expr::Integer(-1));
      }

      let outside_expr = if outside.len() == 1 {
        outside.remove(0)
      } else {
        crate::functions::polynomial_ast::build_product(outside)
      };

      if inside.is_empty() {
        Ok(outside_expr)
      } else {
        // The radicand is an evaluated product, so it has the canonical
        // shape later passes (the coefficient-into-radical merge) recognize.
        let inside_expr = if inside.len() == 1 {
          inside.remove(0)
        } else {
          times_ast(&inside)?
        };
        // A lone reciprocal of a numeric sum is rooted on its own
        // (`Sqrt[4/(1 + Sqrt[2])]` → `2/Sqrt[1 + Sqrt[2]]`).
        let sqrt_part = if inside.is_empty()
          && matches!(&inside_expr, Expr::BinaryOp { op: BinaryOperator::Power, right, .. }
            if matches!(right.as_ref(), Expr::Integer(-1)))
        {
          sqrt_ast(&[inside_expr])?
        } else {
          make_sqrt(inside_expr)
        };
        times_ast(&[outside_expr, sqrt_part])
      }
    }
    // Sqrt[Plus[...]] — extract perfect square GCD from integer coefficients.
    // E.g. Sqrt[4 + 36*t^2 + 36*t^4] → 2*Sqrt[1 + 9*t^2 + 9*t^4]
    _ if matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Plus") =>
    {
      if let Some(result) = try_sqrt_gaussian(&args[0]) {
        return Ok(result);
      }
      Ok(make_sqrt(args[0].clone()))
    }
    // Sqrt[a + b*I] for Gaussian integers — try to find exact Gaussian integer sqrt
    _ => {
      if let Some(result) = try_sqrt_gaussian(&args[0]) {
        return Ok(result);
      }
      Ok(make_sqrt(args[0].clone()))
    }
  }
}

/// Whether every leaf of `e` is a number or a named numeric constant, so that
/// `N` can reduce the whole expression to a value.
///
/// Deliberately local and more permissive than `NumericQ`, which does not yet
/// treat a special function of numeric arguments as numeric.
fn has_only_numeric_leaves(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::Constant(_) => true,
    Expr::Identifier(name) => name == "I" || is_pos_real_const(name),
    Expr::FunctionCall { args, .. } => args.iter().all(has_only_numeric_leaves),
    Expr::BinaryOp { left, right, .. } => {
      has_only_numeric_leaves(left) && has_only_numeric_leaves(right)
    }
    Expr::UnaryOp { operand, .. } => has_only_numeric_leaves(operand),
    _ => false,
  }
}

/// The real value of a fully numeric factor, when it reduces to one.
///
/// Splitting a radicand is only valid over a positive real factor, and the
/// sign of something like `1 - Sqrt[2]` — or of a special-function value —
/// can only be settled numerically, which is what wolframscript does before
/// it splits.
fn numeric_real_value(e: &Expr) -> Option<f64> {
  if !has_only_numeric_leaves(e) {
    return None;
  }
  let n =
    crate::evaluator::evaluate_function_call_ast("N", std::slice::from_ref(e))
      .ok()?;
  match n {
    Expr::Real(r) if r.is_finite() => Some(r),
    Expr::Integer(i) => Some(i as f64),
    _ => None,
  }
}

/// A radicand factor that wolframscript keeps under its own radical when it
/// splits a product: anything that reduces to a positive real — a positive
/// rational, a named constant, a machine real, a sum of radicals, a numeric
/// special-function value — and products/powers of those.
fn is_pos_numeric_factor(e: &Expr) -> bool {
  matches!(e, Expr::Real(r) if *r > 0.0)
    || is_pos_numeric(e)
    || numeric_real_value(e).is_some_and(|v| v > 0.0)
}

/// The magnitude of a negative numeric factor, if `f` is one.
///
/// wolframscript leaves the sign with the symbolic part of a split radicand —
/// `Sqrt[-2 x]` is `Sqrt[2]*Sqrt[-x]`, not `Sqrt[-2]*Sqrt[x]` — so the caller
/// moves the magnitude to the numeric side and keeps a `-1` on the other.
fn negative_numeric_magnitude(f: &Expr) -> Option<Expr> {
  match f {
    Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-n)),
    Expr::Real(r) if *r < 0.0 => Some(Expr::Real(-r)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *n < 0 && *d > 0 => {
          Some(make_rational(-n, *d))
        }
        _ => None,
      }
    }
    _ => None,
  }
}

/// Whether a positive numeric factor already carries a fractional exponent,
/// so that taking its square root halves that exponent (`Sqrt[Sqrt[3]]` is
/// `3^(1/4)`) instead of leaving a radical behind.
fn has_fractional_exponent(e: &Expr) -> bool {
  let exp = match e {
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      return true;
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      &args[1]
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      right,
      ..
    } => right.as_ref(),
    _ => return false,
  };
  matches!(exp, Expr::FunctionCall { name, .. } if name == "Rational")
}

/// `Sqrt[num * sym]` → `Sqrt[num] * Sqrt[sym]`, splitting a product radicand
/// into the groups wolframscript keeps under separate radicals:
///
/// - `Sqrt[2 x]` → `Sqrt[2] Sqrt[x]`, `Sqrt[12 x]` → `2 Sqrt[3] Sqrt[x]`
/// - `Sqrt[2 Pi x]` → `Sqrt[2 Pi] Sqrt[x]` (named constants stay numeric)
/// - `Sqrt[-2 x]` → `Sqrt[2] Sqrt[-x]`, `Sqrt[2 I x]` → `Sqrt[2] Sqrt[I x]`
/// - `Sqrt[x/2]` → `Sqrt[x]/Sqrt[2]`
/// - `Sqrt[2 Sqrt[3] x]` → `Sqrt[2] 3^(1/4) Sqrt[x]`
///
/// Returns `None` when everything lands in one group, so a purely numeric
/// radicand (`Sqrt[2 Pi]`) or a purely symbolic one is left to the
/// square-factor extraction that follows.
fn split_numeric_radicand(
  factors: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // Rationals, named constants and machine reals — the group that stays
  // together under one radical.
  let mut plain: Vec<Expr> = Vec::new();
  // Numeric factors that already carry a fractional exponent; each one
  // collapses on its own rather than joining a radical.
  let mut radicals: Vec<Expr> = Vec::new();
  // Everything else, including any sign and the imaginary unit.
  let mut rest: Vec<Expr> = Vec::new();
  for f in factors {
    if is_pos_numeric_factor(f) {
      if has_fractional_exponent(f) {
        radicals.push(f.clone());
      } else {
        plain.push(f.clone());
      }
    } else if let Some(mag) = negative_numeric_magnitude(f) {
      if !matches!(mag, Expr::Integer(1)) {
        plain.push(mag);
      }
      rest.push(Expr::Integer(-1));
    } else {
      rest.push(f.clone());
    }
  }
  let groups = usize::from(!plain.is_empty())
    + radicals.len()
    + usize::from(!rest.is_empty());
  if groups < 2 {
    return None;
  }
  Some((|| {
    let mut parts: Vec<Expr> = Vec::new();
    // The numeric group is evaluated into its canonical product first, so
    // its radical canonicalizes like any other numeric radicand
    // (`Sqrt[x/(2 Pi)]` → `Sqrt[x]/Sqrt[2 Pi]`).
    if !plain.is_empty() {
      parts.push(sqrt_ast(&[times_ast(&plain)?])?);
    }
    if !rest.is_empty() {
      let product = crate::functions::polynomial_ast::build_product(rest);
      parts.push(sqrt_ast(&[product])?);
    }
    for r in radicals {
      parts.push(sqrt_ast(&[r])?);
    }
    times_ast(&parts)
  })())
}

/// Extract the integer coefficient from a Plus term.
/// Returns (coefficient, base) where term = coefficient * base.
/// For Integer(n), returns (n, Integer(1)).
/// For Times[n, rest], returns (n, rest).
fn extract_int_coeff(term: &Expr) -> Option<(i128, Expr)> {
  match term {
    Expr::Integer(n) => Some((*n, Expr::Integer(1))),
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() >= 2
        && matches!(&args[0], Expr::Integer(_)) =>
    {
      if let Expr::Integer(n) = &args[0] {
        let base = if args.len() == 2 {
          args[1].clone()
        } else {
          unevaluated("Times", &args[1..])
        };
        Some((*n, base))
      } else {
        None
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let (c, base) = extract_int_coeff(operand)?;
      Some((-c, base))
    }
    _ => None,
  }
}

/// `Sqrt` of a sum with the square part of its integer content taken out:
/// `Sqrt[4 + 36*t^2 + 36*t^4]` → `2*Sqrt[1 + 9*t^2 + 9*t^4]`. Evaluation
/// keeps such a radical as it is (wolframscript's `Sqrt[4 - 4*k]`); `Solve`
/// writes its roots this way, and `Simplify` offers it as a candidate.
/// `None` when the content has no square factor.
pub fn sqrt_extracting_square_content(expr: &Expr) -> Option<Expr> {
  let terms = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => args,
    _ => return None,
  };

  if terms.is_empty() {
    return None;
  }

  // Extract integer coefficients from each Plus term
  let mut pairs: Vec<(i128, Expr)> = Vec::new();
  for term in terms {
    pairs.push(extract_int_coeff(term)?);
  }

  // Compute GCD of absolute values of all coefficients
  let mut g = pairs[0].0.abs();
  for &(c, _) in &pairs[1..] {
    g = gcd_i128(g, c);
    if g <= 1 {
      return None;
    }
  }

  if g <= 1 {
    return None;
  }

  // Find the largest perfect square factor of the GCD
  let mut sqrt_factor = 1i128;
  let mut remaining_g = g;
  let mut f = 2i128;
  while f * f <= remaining_g {
    while remaining_g % (f * f) == 0 {
      sqrt_factor *= f;
      remaining_g /= f * f;
    }
    f += 1;
  }

  if sqrt_factor <= 1 {
    return None;
  }

  // Factor to divide out from under the sqrt: sqrt_factor^2
  let factor_out = sqrt_factor * sqrt_factor;

  // Build new terms with coefficients divided by factor_out
  let mut new_terms: Vec<Expr> = Vec::new();
  for (coeff, base) in &pairs {
    let new_coeff = coeff / factor_out;
    if matches!(base, Expr::Integer(1)) {
      // Bare integer term
      new_terms.push(Expr::Integer(new_coeff));
    } else if new_coeff == 1 {
      new_terms.push(base.clone());
    } else if new_coeff == -1 {
      new_terms.push(negate_expr(base.clone()));
    } else {
      new_terms.push(times(vec![Expr::Integer(new_coeff), base.clone()]));
    }
  }

  let new_sum = if new_terms.len() == 1 {
    new_terms.remove(0)
  } else {
    plus(new_terms)
  };

  let sqrt_part = make_sqrt(new_sum);

  if sqrt_factor == 1 {
    Some(sqrt_part)
  } else {
    times_ast(&[Expr::Integer(sqrt_factor), sqrt_part]).ok()
  }
}

/// Try to compute an exact Gaussian rational square root of a complex number.
///
/// For `z = a + b*I` with rational `a`, `b`, finds `p + q*I` with rational
/// `p`, `q` such that `(p+qI)^2 = z`, choosing the principal root (`p > 0`,
/// or `p == 0` and `q > 0`). Returns `None` if no such root exists.
/// The square root of a Gaussian rational `w/D` (`w` a Gaussian integer,
/// `D` its least positive denominator) is `Sqrt[w]/Sqrt[D]`, taken exactly
/// when `w`, or the primitive part `u` of `w = g u`, is a Gaussian square:
/// `Sqrt[2 I]` is `1 + I`, `Sqrt[2/3 I]` is `(1 + I)/Sqrt[3]`,
/// `Sqrt[6 + 8 I]` is `(2 + I)*Sqrt[2]`. `Sqrt[I/8]` stays a power although
/// `I/8` is the square of `1/4 + I/4`.
pub(crate) fn try_sqrt_gaussian(expr: &Expr) -> Option<Expr> {
  let ((rn, rd), (in_, id)) = try_extract_complex_exact(expr)?;
  let (rn, rd) = rat_reduce(rn, rd);
  let (in_, id) = rat_reduce(in_, id);
  // Pure real cases are handled by existing code; skip to avoid duplication
  if in_ == 0 {
    return None;
  }
  let den = rd / gcd_i128(rd, id).max(1) * id;
  let a = rn.checked_mul(den / rd)?;
  let b = in_.checked_mul(den / id)?;
  let (root, content) = if let Some((p, q)) = sqrt_gaussian_integer(a, b) {
    (build_complex_expr(p, 1, q, 1), 1)
  } else {
    let g = gcd_i128(a, b).abs();
    if g <= 1 {
      return None;
    }
    let (p, q) = sqrt_gaussian_integer(a / g, b / g)?;
    (build_complex_expr(p, 1, q, 1), g)
  };
  let scale = crate::functions::math_ast::make_rational(content, den);
  let scale_root = sqrt_ast(&[scale]).ok()?;
  times_ast(&[root, scale_root]).ok()
}

/// Exact principal square root `p + q*I` of the Gaussian integer `a + b*I`
/// (with `b != 0`), if both parts are integers.
fn sqrt_gaussian_integer(a: i128, b: i128) -> Option<(i128, i128)> {
  // |z|^2 = a^2 + b^2; needs to be a perfect square n^2
  let m = a.checked_mul(a)?.checked_add(b.checked_mul(b)?)?;
  let n = (m as f64).sqrt() as i128;
  if n * n != m {
    return None; // |z| is not an integer
  }
  // p^2 = (n + a) / 2; needs n + a to be even and non-negative
  let n_plus_a = n.checked_add(a)?;
  if n_plus_a < 0 || n_plus_a % 2 != 0 {
    return None;
  }
  let p_sq = n_plus_a / 2;
  let p = (p_sq as f64).sqrt() as i128;
  if p * p != p_sq {
    return None; // p is not an integer
  }
  if p == 0 {
    // a == -n <= 0 and b != 0 → q^2 = n, with the sign of b
    let q = (n as f64).sqrt() as i128;
    if q * q != n {
      return None;
    }
    return Some((0, if b < 0 { -q } else { q }));
  }
  let two_p = p.checked_mul(2)?;
  if b % two_p != 0 {
    return None;
  }
  let q = b / two_p;
  // Verify: (p + q*I)^2 = p^2 - q^2 + 2pq*I should equal a + b*I
  let check_re = p.checked_mul(p)?.checked_sub(q.checked_mul(q)?)?;
  let check_im = p.checked_mul(q)?.checked_mul(2)?;
  if check_re != a || check_im != b {
    return None;
  }
  Some((p, q))
}

/// wolframscript refuses a non-real base for both spellings of the real root
/// and reports it under the head it was called by, leaving the call
/// unevaluated in that spelling: `CubeRoot[I]` stays `CubeRoot[I]` with
/// `CubeRoot::preal`, where the merely symbolic `CubeRoot[x]` canonicalizes to
/// `Surd[x, 3]`. Returns the unevaluated call once the message is emitted.
fn reject_non_real_base(head: &str, args: &[Expr]) -> Option<Expr> {
  let (_, im) = try_extract_complex_f64(&args[0])?;
  // A zero imaginary part is still a complex number when it survived as one:
  // `2. + 0. I` extracts as complex but not as a real, because Woxi spells it
  // `Plus[2., Times[0., I]]` rather than giving it a `Complex` head.
  if im == 0.0 && try_eval_to_f64(&args[0]).is_some() {
    return None;
  }
  use crate::syntax::MessagePiece;
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!("{head}::preal: The parameter ")),
    MessagePiece::Expr(&args[0]),
    MessagePiece::Text(" should be real valued.".to_string()),
  ]));
  Some(unevaluated(head, args))
}

/// Surd[x, n] - Real-valued nth root
/// `Surd[c x, n]` for a number `c`: the root of its absolute value comes out,
/// and so does its sign for an odd `n` (`-2^(1/3) Surd[x, 3]`).
fn surd_of_scaled(
  base: &Expr,
  n: i128,
) -> Result<Option<Expr>, InterpreterError> {
  if n < 2 {
    return Ok(None);
  }
  let (numbers, rest): (Vec<Expr>, Vec<Expr>) =
    crate::functions::polynomial_ast::collect_multiplicative_factors(base)
      .into_iter()
      .partition(|f| try_eval_to_f64(f).is_some());
  if numbers.is_empty() || rest.is_empty() {
    return Ok(None);
  }
  let evaluate = crate::evaluator::evaluate_expr_to_expr;
  let number = evaluate(&times(numbers))?;
  let negative = try_eval_to_f64(&number).is_some_and(|v| v < 0.0);
  let size = if negative {
    evaluate(&neg(number.clone()))?
  } else {
    number
  };
  let unit = matches!(size, Expr::Integer(1));
  let odd = n % 2 != 0;
  if unit && !(negative && odd) {
    return Ok(None);
  }
  let mut inner = evaluate(&times(rest))?;
  if negative && !odd {
    inner = evaluate(&neg(inner))?;
  }
  let mut factors = vec![];
  if negative && odd {
    factors.push(Expr::Integer(-1));
  }
  if !unit {
    factors.push(pow(size, make_rational(1, n)));
  }
  factors.push(call("Surd", vec![inner, Expr::Integer(n)]));
  evaluate(&times(factors)).map(Some)
}

pub fn surd_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Surd expects exactly 2 arguments".into(),
    ));
  }
  let base = &args[0];
  let degree = &args[1];

  // Surd[x, 0] → Surd::indet, Indeterminate (for any x, including symbolic).
  if is_literal_zero(degree) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Surd::indet: Indeterminate expression Surd[",
      base,
      ", 0] encountered.",
    ));
    return Ok(id_expr("Indeterminate"));
  }

  // The degree has to be an explicit integer. wolframscript leaves
  // `Surd[8, 1/2]` and `Surd[8, 2.]` unevaluated with `Surd::int` rather than
  // reading them as `8^2` and `8^(1/2.)`; a degree that is merely not a
  // number yet (`Surd[8, n]`) is not an error, so it stays quiet.
  let Expr::Integer(n) = degree else {
    if expr_to_num(degree).is_some() {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Surd::int: Integer expected at position 2 in ",
        &unevaluated("Surd", args),
        ".",
      ));
    }
    return Ok(unevaluated("Surd", args));
  };
  let n = *n;

  // Checked after the degree, matching wolframscript: `Surd[I, 1/2]` reports
  // `Surd::int`, not `Surd::preal`.
  if let Some(rejected) = reject_non_real_base("Surd", args) {
    return Ok(rejected);
  }

  // Surd is the real n-th root, so delegate to Power for *every* base, exact
  // or machine-precision. Power already returns the exact symbolic form
  // (Surd[2, 2] = Sqrt[2], Surd[8, -3] = 1/2, Surd[12, 2] = 2 Sqrt[3], ...),
  // keeps a machine-precision base inexact (Surd[1., 3] = 1., not 1) and
  // raises Power::infy for Surd[0., -3]; a second numeric path here only ever
  // drifted away from it. A negative base with an odd n uses the real
  // negative root -(|b|^(1/n)); with an even n it is undefined.
  //
  // `try_eval_to_f64` rather than `expr_to_num`: only the sign of the base is
  // needed, and `E`, `Pi`, `1/8` and `Sqrt[2]` have one even though they are
  // not plain numbers.
  let Some(x) = try_eval_to_f64(base) else {
    if let Some(result) = surd_of_scaled(base, n)? {
      return Ok(result);
    }
    return Ok(unevaluated("Surd", args));
  };
  let power = |b: Expr| -> Result<Expr, InterpreterError> {
    let expr = pow(b, make_rational(1, n));
    crate::evaluator::evaluate_expr_to_expr(&expr)
  };
  let negate = |e: Expr| -> Result<Expr, InterpreterError> {
    let expr = neg(e);
    crate::evaluator::evaluate_expr_to_expr(&expr)
  };
  if x < 0.0 {
    if n.rem_euclid(2) == 0 {
      crate::emit_message(
        "Surd::noneg: Surd is not defined for even roots of negative values.",
      );
      return Ok(id_expr("Indeterminate"));
    }
    // Odd root of a negative value: -(|b|^(1/n)).
    return negate(power(negate(base.clone())?)?);
  }
  power(base.clone())
}

/// Compute Floor or Ceiling via arbitrary-precision BigFloat when the value
/// exceeds what i128 can represent. `approx` is the f64 approximation used
/// only to pick a target precision. Returns an `Expr::BigInteger` on
/// success, or `None` if BigFloat evaluation of the input fails.
fn floor_via_bigfloat(
  expr: &Expr,
  approx: f64,
  is_floor: bool,
) -> Option<Expr> {
  use astro_float::RoundingMode;
  // A value past the machine range (`N[10^400, 450]`) has an infinite f64
  // image; its decimal exponent then comes from its digits.
  let mag_digits = if approx.is_finite() {
    approx.abs().log10().ceil() as i64
  } else {
    let (m, k) = crate::functions::math_ast::scaled_parts(expr)?;
    if !m.is_finite() {
      return None;
    }
    k + 1
  };
  // Target precision: at least as many decimal digits as the integer part,
  // plus a safety margin.  An argument that sits just below (or just above) an
  // integer — `(10^15 - 1)^(1/15)` is 10 minus 6.7*10^-16 — needs however many
  // digits it takes to separate it from that integer, so the evaluation is
  // retried at growing precision while the fractional digits are still all 0s
  // or all 9s and therefore say nothing about which side the true value is on.
  let base_precision = (mag_digits.max(20) as usize) + 10;
  let mut cc = crate::functions::math_ast::numerical::astro_consts().ok()?;
  let rm = RoundingMode::ToEven;
  const EXTRA_DIGIT_STEPS: [usize; 4] = [0, 30, 120, 500];
  let mut resolved: Option<(String, String, String)> = None;
  for (step, extra) in EXTRA_DIGIT_STEPS.iter().enumerate() {
    let bits = nominal_bits(base_precision + extra);
    let bf = expr_to_bigfloat(expr, bits, rm, &mut cc).ok()?;
    let decimal = bigfloat_to_string(&bf, None, rm, &mut cc).ok()?;
    // decimal looks like "[-]DIGITS.FRAC" (or just "[-]DIGITS.").
    let (sign, rest) = if let Some(s) = decimal.strip_prefix('-') {
      ("-", s)
    } else {
      ("", decimal.as_str())
    };
    let dot_pos = rest.find('.')?;
    let int_part = rest[..dot_pos].to_string();
    let frac_part = rest[dot_pos + 1..].to_string();
    let undecided = !frac_part.is_empty()
      && (frac_part.chars().all(|c| c == '0')
        || frac_part.chars().all(|c| c == '9'));
    resolved = Some((sign.to_string(), int_part, frac_part));
    if !undecided || step + 1 == EXTRA_DIGIT_STEPS.len() {
      break;
    }
  }
  let (sign, int_part, frac_part) = resolved?;
  let (sign, int_part, frac_part) =
    (sign.as_str(), int_part.as_str(), frac_part.as_str());
  // Parse the integer part as a BigInt.
  let int_str = format!("{sign}{int_part}");
  let int_bi = int_str.parse::<BigInt>().ok()?;
  // For Floor on a negative number with a non-zero fractional part, subtract 1.
  // For Ceiling on a positive number with a non-zero fractional part, add 1.
  let has_frac = !frac_part.chars().all(|c| c == '0');
  let adjusted = if is_floor {
    if sign == "-" && has_frac {
      int_bi - BigInt::from(1)
    } else {
      int_bi
    }
  } else if sign != "-" && has_frac {
    int_bi + BigInt::from(1)
  } else {
    int_bi
  };
  // Downshift to Integer if it fits i128.
  if let Ok(small) = adjusted.to_string().parse::<i128>() {
    Some(Expr::Integer(small))
  } else {
    Some(Expr::BigInteger(adjusted))
  }
}

/// The sign of a real numeric expression, as `Sign`, `Abs` and `Positive`
/// need it.
pub enum NumericSign {
  Known(i8),
  /// An exact expression that stays indistinguishable from 0 up to
  /// `$MaxExtraPrecision` extra digits (e.g. `Sqrt[2] + Sqrt[3] -
  /// Sqrt[5 + 2 Sqrt[6]]`): Wolfram leaves the call unevaluated.
  Undecidable,
}

/// Sign of a real numeric expression, or `None` when it has no machine value.
///
/// An exact expression whose machine value is tiny next to its terms
/// (`1 - c/Log[87/5, 21/5]` with `c` a convergent agreeing to 16 digits)
/// has lost its sign to cancellation, so it is re-evaluated with up to 50
/// extra digits like Wolfram's adaptive numerics; when even that cannot
/// separate it from 0, `N::meprec` is issued and the sign is undecidable.
pub fn numeric_real_sign(expr: &Expr) -> Option<NumericSign> {
  use astro_float::RoundingMode;
  // An arbitrary-precision number's sign is in its digits, whatever its
  // magnitude (`N[10^-400, 20]` underflows a machine number).
  if let Expr::BigFloat(digits, _) = expr {
    return Some(NumericSign::Known(
      if crate::functions::math_ast::numeric_utils::bigfloat_digits_are_zero(
        digits,
      ) {
        0
      } else if digits.starts_with('-') {
        -1
      } else {
        1
      },
    ));
  }
  let approx = try_eval_to_f64(expr)?;
  if !approx.is_finite() {
    return None;
  }
  let sign_of =
    |v: f64| NumericSign::Known(v.partial_cmp(&0.0).map_or(0, |o| o as i8));
  if crate::functions::predicate_ast::contains_real_literal(expr) {
    return Some(sign_of(approx));
  }
  let scale = cancellation_scale(expr).max(approx.abs());
  // Every term exactly 0, or nothing cancels.
  if scale == 0.0 || !scale.is_finite() || approx.abs() > 1e-10 * scale {
    return Some(sign_of(approx));
  }
  let mut cc = crate::functions::math_ast::numerical::astro_consts().ok()?;
  for digits in [30_i32, 45, 66] {
    let bits = super::numerical::nominal_bits(digits as usize);
    let Ok(bf) = expr_to_bigfloat(expr, bits, RoundingMode::ToEven, &mut cc)
    else {
      return Some(sign_of(approx));
    };
    let Some(v) = super::numerical::bigfloat_to_f64_approx(&bf) else {
      return Some(sign_of(approx));
    };
    if v.abs() > scale * 10f64.powi(8 - digits) {
      return Some(sign_of(v));
    }
  }
  // Numerics cannot separate the value from 0, but an exact rewrite may
  // prove it is 0 (nested radicals that cancel term by term).
  if let Ok(t) =
    crate::functions::polynomial_ast::together_ast(std::slice::from_ref(expr))
    && matches!(t, Expr::Integer(0))
  {
    return Some(NumericSign::Known(0));
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "N::meprec: Internal precision limit $MaxExtraPrecision = 50. reached while evaluating ",
    expr,
    ".",
  ));
  Some(NumericSign::Undecidable)
}

/// Magnitude of the largest quantity that cancels in `expr`'s machine
/// evaluation: the biggest term of a sum, scaled through products.
fn cancellation_scale(expr: &Expr) -> f64 {
  let value = || try_eval_to_f64(expr).map_or(0.0, f64::abs);
  match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().map(cancellation_scale).fold(0.0, f64::max)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } => cancellation_scale(left).max(cancellation_scale(right)),
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().map(cancellation_scale).product()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => cancellation_scale(left) * cancellation_scale(right),
    Expr::UnaryOp { operand, .. } => cancellation_scale(operand),
    _ => value(),
  }
}

/// Whether `expr` is an exact (non-`Real`) expression whose double-precision
/// value `approx` is so close to an integer that `Floor` / `Ceiling` cannot be
/// decided from it. Machine reals are excluded: `Floor[10.]` is 10 by
/// definition, there is no hidden exact value to resolve.
fn is_ambiguous_near_integer(expr: &Expr, approx: f64) -> bool {
  if crate::functions::predicate_ast::contains_real_literal(expr) {
    return false;
  }
  let distance = (approx - approx.round()).abs();
  distance < (1e-9 * approx.abs().max(1.0)).max(cancellation_error(expr))
}

/// A bound on the absolute error of the machine value of an exact sum.
/// Terms that cancel leave a value much smaller than the terms, and its
/// error is relative to them: `10^17 Sqrt[3] - 173205080756887720` is
/// 9.37 but comes out as 0. in double precision.
fn cancellation_error(expr: &Expr) -> f64 {
  if crate::functions::predicate_ast::contains_real_literal(expr) {
    return 0.0;
  }
  let terms: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => {
      args.iter().collect()
    }
    Expr::BinaryOp {
      op:
        crate::syntax::BinaryOperator::Plus | crate::syntax::BinaryOperator::Minus,
      left,
      right,
    } => vec![left.as_ref(), right.as_ref()],
    _ => return 0.0,
  };
  let magnitude: f64 = terms
    .iter()
    .map(|t| try_eval_to_f64(t).map_or(f64::INFINITY, f64::abs))
    .sum();
  magnitude * 1e-14
}

/// Floor[x] - Floor function
/// Exact integer Floor/Ceiling of an `Integer`, `BigInteger`, or
/// `Rational[…]` whose parts are Integer/BigInteger. Computed with BigInt
/// arithmetic so it stays correct for magnitudes beyond f64 range — the f64
/// path would convert such rationals to ±inf and then saturate `as i128` to
/// i128::MAX (e.g. Egyptian-fraction denominators around 1e300). Returns None
/// for non-exact arguments (Real, symbolic, complex), which fall through.
fn exact_floor_ceil(arg: &Expr, is_floor: bool) -> Option<Expr> {
  use num_traits::Zero;
  // Plain integers are already integral.
  if let Some(n) = expr_to_bigint(arg) {
    return Some(bigint_to_expr(n));
  }
  if let Expr::FunctionCall { name, args } = arg
    && name == "Rational"
    && args.len() == 2
  {
    let num = expr_to_bigint(&args[0])?;
    let den = expr_to_bigint(&args[1])?;
    if den.is_zero() {
      return None;
    }
    // Normalize so the denominator is positive.
    let (num, den) = if den.sign() == Sign::Minus {
      (-num, -den)
    } else {
      (num, den)
    };
    // BigInt `/` truncates toward zero; correct toward -inf (floor) or
    // +inf (ceiling) when the division has a remainder.
    let q = &num / &den;
    let r = &num - &q * &den;
    let adjusted = if r.is_zero() {
      q
    } else if is_floor {
      if num.sign() == Sign::Minus { q - 1 } else { q }
    } else if num.sign() == Sign::Minus {
      q
    } else {
      q + 1
    };
    return Some(bigint_to_expr(adjusted));
  }
  None
}

/// Floor/Ceiling/Round/IntegerPart leave an (un)signed infinity or
/// `Indeterminate` unchanged: `Floor[Infinity] == Infinity`,
/// `Floor[-Infinity] == -Infinity`, `Floor[ComplexInfinity] ==
/// ComplexInfinity`, `Floor[Indeterminate] == Indeterminate`. Returns the
/// canonical expression to emit, or `None` when the argument is finite. The
/// two-argument forms (e.g. `Floor[Infinity, 2]`) also pass these through, so
/// callers check only the first argument.
fn infinity_passthrough(arg: &Expr) -> Option<Expr> {
  if matches!(arg, Expr::Identifier(s) if s == "Infinity" || s == "ComplexInfinity" || s == "Indeterminate")
  {
    return Some(arg.clone());
  }
  if is_neg_infinity(arg) {
    return Some(arg.clone());
  }
  None
}

/// True if `e` is already integer-valued because it is a single-argument
/// Floor/Ceiling/Round/IntegerPart. An outer Floor/Ceiling/Round/IntegerPart is
/// then idempotent, matching wolframscript (Floor[Floor[x]] -> Floor[x],
/// Floor[Ceiling[x]] -> Ceiling[x], ...). The two-argument forms (e.g.
/// Floor[x, 2]) are not integer-valued, so they are excluded.
fn is_integer_valued_rounding(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if args.len() == 1
    && matches!(name.as_str(), "Floor" | "Ceiling" | "Round" | "IntegerPart"))
}

/// `Round[x, a]`, `Floor[x, a]` or `Ceiling[x, a]` with an infinite `a`: no
/// multiple of it is near, which is `0 a`.
fn rounded_to_infinite_step(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let infinite = |e: &Expr| {
    matches!(e, Expr::Identifier(s) if s == "ComplexInfinity")
      || infinity_passthrough(e).is_some()
  };
  match args {
    [_, step] if infinite(step) => {
      crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[Expr::Integer(0), step.clone()],
      )
      .map(Some)
    }
    // An unknown step leaves the infinite value open.
    [x, step]
      if infinite(x)
        && !crate::functions::predicate_ast::is_numeric_q(step) =>
    {
      Ok(None)
    }
    // `x/0` is infinite and `0 ComplexInfinity` indeterminate.
    [x, step]
      if (crate::functions::predicate_ast::is_numeric_q(x) || infinite(x))
        && matches!(try_eval_to_f64(step), Some(s) if s == 0.0) =>
    {
      let quotient = crate::evaluator::evaluate_function_call_ast(
        "Divide",
        &[x.clone(), step.clone()],
      )?;
      crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[step.clone(), quotient],
      )
      .map(Some)
    }
    _ => Ok(None),
  }
}

pub fn floor_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Floor expects 1 or 2 arguments".into(),
    ));
  }
  if args.len() == 1 && is_integer_valued_rounding(&args[0]) {
    return Ok(args[0].clone());
  }
  if let Some(indeterminate) = rounded_to_infinite_step(args)? {
    return Ok(indeterminate);
  }
  if args
    .get(1)
    .is_none_or(crate::functions::predicate_ast::is_numeric_q)
    && let Some(inf) = infinity_passthrough(&args[0])
  {
    return Ok(inf);
  }
  if args.len() == 1
    && let Some(r) =
      crate::functions::interval_ast::map_monotonic_interval("Floor", &args[0])
  {
    return Ok(r);
  }
  if args.len() == 2 {
    return floor_ceil_two_arg(&args[0], &args[1], true);
  }
  if let Some(result) = exact_floor_ceil(&args[0], true) {
    return Ok(result);
  }
  // An exact complex number rounds its parts exactly (the machine path
  // below would lose digits past 2^53).
  if !crate::syntax::contains_inexact(&args[0])
    && crate::functions::predicate_ast::is_numeric_q(&args[0])
    && let Some((re, im)) = complex_parts_for_rounding(&args[0])
  {
    let f = if true { floor_ast } else { ceiling_ast };
    let re_r = f(&[re])?;
    let im_r = f(&[im])?;
    return build_complex_result(re_r, im_r);
  }
  if let Some(n) = try_eval_to_f64(&args[0]) {
    // i128 fits ~38 decimal digits; beyond that, `.floor() as i128` saturates
    // at i128::MAX, mis-computing Floor for large symbolic products like
    // `Pi * 10^100`. Fall through to the arbitrary-precision path.
    // f64 has ~15-16 digits of integer precision, so any magnitude beyond
    // that needs BigFloat to preserve the integer part exactly.
    // An exact argument whose f64 image lands on (or right next to) an
    // integer cannot be decided in double precision: `(10^15 - 1)^(1/15)`
    // rounds to exactly 10.0 even though it is strictly below 10, so `Floor`
    // would answer 10 instead of 9. Such arguments go through the
    // arbitrary-precision path, which grows its precision until the two sides
    // of the integer separate.
    if n.is_finite()
      && n.abs() < 1e15
      && !(is_ambiguous_near_integer(&args[0], n))
    {
      return Ok(Expr::Integer(n.floor() as i128));
    }
    // BigFloat fallback: compute the expression to enough precision to
    // resolve the integer part exactly, then parse the leading digits as
    // a BigInt.
    if let Some(result) = floor_via_bigfloat(&args[0], n, true) {
      return Ok(result);
    }
    if !n.is_finite() {
      return Ok(unevaluated("Floor", args));
    }
    Ok(Expr::Integer(n.floor() as i128))
  } else if let Some((re, im)) = numeric_complex_value(&args[0]) {
    if im == 0.0 {
      Ok(Expr::Integer(re.floor() as i128))
    } else {
      // Floor[a + b*I] = Floor[a] + Floor[b]*I
      let floor_re = re.floor() as i128;
      let floor_im = im.floor() as i128;
      crate::evaluator::evaluate_function_call_ast(
        "Plus",
        &[
          Expr::Integer(floor_re),
          times(vec![Expr::Integer(floor_im), id_expr("I")]),
        ],
      )
    }
  } else if let Some(r) = extract_integer_offset(&args[0], true)? {
    Ok(r)
  } else if let Some(r) = try_symbolic_complex_rounding(&args[0], floor_ast) {
    Ok(r)
  } else {
    Ok(unevaluated("Floor", args))
  }
}

/// Ceiling[x] or Ceiling[x, a] - Ceiling function
pub fn ceiling_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Ceiling expects 1 or 2 arguments".into(),
    ));
  }
  if args.len() == 1 && is_integer_valued_rounding(&args[0]) {
    return Ok(args[0].clone());
  }
  if let Some(indeterminate) = rounded_to_infinite_step(args)? {
    return Ok(indeterminate);
  }
  if args
    .get(1)
    .is_none_or(crate::functions::predicate_ast::is_numeric_q)
    && let Some(inf) = infinity_passthrough(&args[0])
  {
    return Ok(inf);
  }
  if args.len() == 1
    && let Some(r) = crate::functions::interval_ast::map_monotonic_interval(
      "Ceiling", &args[0],
    )
  {
    return Ok(r);
  }
  if args.len() == 2 {
    return floor_ceil_two_arg(&args[0], &args[1], false);
  }
  if let Some(result) = exact_floor_ceil(&args[0], false) {
    return Ok(result);
  }
  // An exact complex number rounds its parts exactly (the machine path
  // below would lose digits past 2^53).
  if !crate::syntax::contains_inexact(&args[0])
    && crate::functions::predicate_ast::is_numeric_q(&args[0])
    && let Some((re, im)) = complex_parts_for_rounding(&args[0])
  {
    let f = if false { floor_ast } else { ceiling_ast };
    let re_r = f(&[re])?;
    let im_r = f(&[im])?;
    return build_complex_result(re_r, im_r);
  }
  if let Some(n) = try_eval_to_f64(&args[0]) {
    // f64 has ~15-16 digits of integer precision, so any magnitude beyond
    // that needs BigFloat to preserve the integer part exactly.
    // An exact argument whose f64 image lands on (or right next to) an
    // integer cannot be decided in double precision: `(10^15 - 1)^(1/15)`
    // rounds to exactly 10.0 even though it is strictly below 10, so `Floor`
    // would answer 10 instead of 9. Such arguments go through the
    // arbitrary-precision path, which grows its precision until the two sides
    // of the integer separate.
    if n.is_finite()
      && n.abs() < 1e15
      && !(is_ambiguous_near_integer(&args[0], n))
    {
      return Ok(Expr::Integer(n.ceil() as i128));
    }
    if let Some(result) = floor_via_bigfloat(&args[0], n, false) {
      return Ok(result);
    }
    if !n.is_finite() {
      return Ok(unevaluated("Ceiling", args));
    }
    Ok(Expr::Integer(n.ceil() as i128))
  } else if let Some((re, im)) = numeric_complex_value(&args[0]) {
    if im == 0.0 {
      Ok(Expr::Integer(re.ceil() as i128))
    } else {
      // Ceiling[a + b*I] = Ceiling[a] + Ceiling[b]*I
      let ceil_re = re.ceil() as i128;
      let ceil_im = im.ceil() as i128;
      crate::evaluator::evaluate_function_call_ast(
        "Plus",
        &[
          Expr::Integer(ceil_re),
          times(vec![Expr::Integer(ceil_im), id_expr("I")]),
        ],
      )
    }
  } else if let Some(r) = extract_integer_offset(&args[0], false)? {
    Ok(r)
  } else if let Some(r) = try_symbolic_complex_rounding(&args[0], ceiling_ast) {
    Ok(r)
  } else {
    Ok(unevaluated("Ceiling", args))
  }
}

/// `Floor[c + rest] = c + Floor[rest]` (and likewise Ceiling) for an integer
/// additive constant `c`. wolframscript extracts integer offsets from Floor and
/// Ceiling — but not from Round, IntegerPart, or non-integer offsets. Returns
/// None when the argument is not a sum containing an integer term.
fn extract_integer_offset(
  arg: &Expr,
  is_floor: bool,
) -> Result<Option<Expr>, InterpreterError> {
  // Skip complex sums: wolframscript extracts the full Gaussian-integer offset
  // (e.g. Floor[x + 3 + I] = (3 + I) + Floor[x]); rather than emit a partial
  // real-only split, leave such arguments to the complex-rounding path.
  fn has_imaginary_unit(e: &Expr) -> bool {
    match e {
      Expr::Identifier(s) => s == "I",
      Expr::FunctionCall { args, .. } => args.iter().any(has_imaginary_unit),
      Expr::BinaryOp { left, right, .. } => {
        has_imaginary_unit(left) || has_imaginary_unit(right)
      }
      Expr::UnaryOp { operand, .. } => has_imaginary_unit(operand),
      _ => false,
    }
  }
  if has_imaginary_unit(arg) {
    return Ok(None);
  }
  let terms: Vec<Expr> = match arg {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![(**left).clone(), (**right).clone()],
    _ => return Ok(None),
  };
  let Some(pos) = terms.iter().position(|t| matches!(t, Expr::Integer(_)))
  else {
    return Ok(None);
  };
  let Expr::Integer(c) = &terms[pos] else {
    unreachable!()
  };
  let c = *c;
  let rest: Vec<Expr> = terms
    .iter()
    .enumerate()
    .filter(|(i, _)| *i != pos)
    .map(|(_, t)| t.clone())
    .collect();
  if rest.is_empty() {
    return Ok(None);
  }
  let rest_expr = if rest.len() == 1 {
    rest.into_iter().next().unwrap()
  } else {
    plus(rest)
  };
  let rounded = if is_floor {
    floor_ast(&[rest_expr])?
  } else {
    ceiling_ast(&[rest_expr])?
  };
  Ok(Some(crate::evaluator::evaluate_function_call_ast(
    "Plus",
    &[Expr::Integer(c), rounded],
  )?))
}

/// Extract numerator/denominator from Integer or Rational expr
fn expr_fraction(e: &Expr) -> Option<(i128, i128)> {
  match e {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some((*n, *d))
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Helper for Floor[x, a] and Ceiling[x, a]
/// Floor[x, a] = a * Floor[x/a], Ceiling[x, a] = a * Ceiling[x/a]
fn floor_ceil_two_arg(
  x: &Expr,
  a: &Expr,
  is_floor: bool,
) -> Result<Expr, InterpreterError> {
  // A complex step and a numeric x: a Floor[x/a], rounding the Gaussian
  // quotient.
  let complex_step = is_complex_number(a)
    || crate::functions::predicate_ast::is_numeric_q(a)
      && complex_parts_for_rounding(a).is_some();
  if complex_step
    && matches!(
      crate::evaluator::evaluate_function_call_ast("NumericQ", std::slice::from_ref(x)),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  {
    let quotient = crate::evaluator::evaluate_function_call_ast(
      "Divide",
      &[x.clone(), a.clone()],
    )?;
    let rounded = if is_floor {
      floor_ast(&[quotient])?
    } else {
      ceiling_ast(&[quotient])?
    };
    return crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[a.clone(), rounded],
    );
  }
  // Complex x: apply componentwise to the real and imaginary parts, e.g.
  // Floor[a + b I, c] = Floor[a, c] + Floor[b, c] I.
  if crate::functions::predicate_ast::is_numeric_q(x)
    && crate::functions::predicate_ast::is_numeric_q(a)
    && let Some((re, im)) = complex_parts_for_rounding(x)
  {
    let re_r = floor_ceil_two_arg(&re, a, is_floor)?;
    let im_r = floor_ceil_two_arg(&im, a, is_floor)?;
    return build_complex_result(re_r, im_r);
  }
  // Try rational arithmetic first for exact results
  if let (Some((xn, xd)), Some((an, ad))) = (expr_fraction(x), expr_fraction(a))
  {
    if an == 0 {
      // Floor[x, 0] or Ceiling[x, 0] → Indeterminate
      return Ok(id_expr("Indeterminate"));
    }
    // x/a = (xn * ad) / (xd * an)
    let num = xn * ad;
    let den = xd * an;
    // Floor of rational num/den
    let floored = if is_floor {
      rational_floor(num, den)
    } else {
      rational_ceil(num, den)
    };
    // Result = a * floored = (an/ad) * floored = (an * floored) / ad
    let res_num = an * floored;
    if ad == 1 {
      return Ok(Expr::Integer(res_num));
    }
    let (rn, rd) = rat_reduce(res_num, ad);
    if rd == 1 {
      return Ok(Expr::Integer(rn));
    }
    return Ok(call("Rational", vec![Expr::Integer(rn), Expr::Integer(rd)]));
  }
  // Exact step `a` (rational): the result follows the type of `a`, so it stays
  // exact even when `x` is a symbolic constant (Floor[Pi, 1/10]) or a machine
  // float (Floor[2.7, 1/10] -> 27/10), matching wolframscript. Compute
  // a * Floor[x/a] via the single-argument Floor/Ceiling, which resolves both
  // exact transcendentals and floats to an integer. Falls through when the
  // quotient does not reduce to an integer (e.g. a symbolic x).
  if let Some((an, ad)) = expr_fraction(a)
    && an != 0
  {
    // q = x / a = x * (ad / an)
    let q = crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[x.clone(), make_rational(ad, an)],
    )?;
    let fq = if is_floor {
      floor_ast(std::slice::from_ref(&q))?
    } else {
      ceiling_ast(std::slice::from_ref(&q))?
    };
    if let Expr::Integer(k) = fq {
      // result = a * k = (an * k) / ad
      let res_num = an * k;
      if ad == 1 {
        return Ok(Expr::Integer(res_num));
      }
      let (rn, rd) = rat_reduce(res_num, ad);
      if rd == 1 {
        return Ok(Expr::Integer(rn));
      }
      return Ok(call("Rational", vec![Expr::Integer(rn), Expr::Integer(rd)]));
    }
  }
  // Exact symbolic step (Pi/2, Sqrt[2], E, ...): the result is an exact
  // multiple of `a`, e.g. Floor[3 Pi/5, Pi/2] -> Pi/2 and Ceiling[E, Pi/4]
  // -> Pi. The quotient x/a is formed symbolically first so that exact
  // boundaries (Floor[Pi, Pi/2] = Pi) are decided by the single-argument
  // Floor/Ceiling, not by a lossy machine division.
  if !crate::functions::predicate_ast::contains_real_literal(a)
    && let Some(af) = try_eval_to_f64(a)
    && af != 0.0
    && af.is_finite()
    && try_eval_to_f64(x).is_some()
  {
    let q = crate::evaluator::evaluate_function_call_ast(
      "Times",
      &[
        x.clone(),
        crate::evaluator::evaluate_function_call_ast(
          "Power",
          &[a.clone(), Expr::Integer(-1)],
        )?,
      ],
    )?;
    let fq = if is_floor {
      floor_ast(std::slice::from_ref(&q))?
    } else {
      ceiling_ast(std::slice::from_ref(&q))?
    };
    if matches!(fq, Expr::Integer(_) | Expr::BigInteger(_)) {
      return crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[fq, a.clone()],
      );
    }
  }
  // Fall back to floating point
  if let (Some(xf), Some(af)) = (try_eval_to_f64(x), try_eval_to_f64(a)) {
    if af == 0.0 {
      return Ok(id_expr("Indeterminate"));
    }
    let result = if is_floor {
      (xf / af).floor() * af
    } else {
      (xf / af).ceil() * af
    };
    // Result type follows `a`: if `a` is Real, result is Real; otherwise Integer
    let a_is_float = matches!(a, Expr::Real(_));
    if a_is_float {
      return Ok(Expr::Real(result));
    }
    if result.fract() == 0.0 && result.abs() < i128::MAX as f64 {
      return Ok(Expr::Integer(result as i128));
    }
    return Ok(Expr::Real(result));
  }
  let name = if is_floor { "Floor" } else { "Ceiling" };
  Ok(call(name, vec![x.clone(), a.clone()]))
}

/// Banker's rounding: round half to even
fn bankers_round(n: f64) -> f64 {
  if n.fract().abs() == 0.5 {
    let floor = n.floor();
    if floor as i128 % 2 == 0 {
      floor
    } else {
      n.ceil()
    }
  } else {
    n.round()
  }
}

/// Round[x] - Round to nearest integer using banker's rounding (round half to even)
/// Convert an integer-valued `f64` to an `Integer`, falling back to an exact
/// `BigInteger` when the magnitude exceeds the `i128` range (a plain `as i128`
/// cast would saturate to `i128::MAX`). `{:.0}` renders the float's exact
/// integer value without scientific notation.
fn f64_to_int_expr(v: f64) -> Expr {
  if v.abs() < i128::MAX as f64 {
    Expr::Integer(v as i128)
  } else if v.is_finite() {
    match format!("{v:.0}").parse::<BigInt>() {
      Ok(b) => Expr::BigInteger(b),
      Err(_) => Expr::Real(v),
    }
  } else {
    Expr::Real(v)
  }
}

pub fn round_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Round expects 1 or 2 arguments".into(),
    ));
  }
  if args.len() == 1 && is_integer_valued_rounding(&args[0]) {
    return Ok(args[0].clone());
  }
  if let Some(indeterminate) = rounded_to_infinite_step(args)? {
    return Ok(indeterminate);
  }
  if args
    .get(1)
    .is_none_or(crate::functions::predicate_ast::is_numeric_q)
    && let Some(inf) = infinity_passthrough(&args[0])
  {
    return Ok(inf);
  }
  if args.len() == 1
    && let Some(r) =
      crate::functions::interval_ast::map_monotonic_interval("Round", &args[0])
  {
    return Ok(r);
  }
  if args.len() == 2 {
    // Round[x, a] - round x to nearest multiple of a
    let eval_a = crate::evaluator::evaluate_expr_to_expr(&args[1])?;
    let eval_x = crate::evaluator::evaluate_expr_to_expr(&args[0])?;
    if let Some(rounded) = round_bigfloat(&eval_x, Some(&eval_a)) {
      return Ok(rounded);
    }
    // An exact multiple of the step stays.
    if crate::functions::predicate_ast::is_numeric_q(&eval_a)
      && !crate::syntax::contains_inexact(&eval_a)
      && !crate::syntax::contains_inexact(&eval_x)
      && !matches!(eval_a, Expr::Integer(_))
      && !matches!(try_eval_to_f64(&eval_a), Some(a) if a == 0.0)
      && matches!(
        crate::evaluator::evaluate_expr_to_expr(&div2(
          eval_x.clone(),
          eval_a.clone()
        ))?,
        Expr::Integer(_)
      )
    {
      return Ok(eval_x);
    }

    // Complex x with a real step: round the real and imaginary parts
    // componentwise (Round[a + b I, c] = Round[a, c] + Round[b, c] I).
    // A machine complex goes through `a Round[x/a]` instead, so a part that
    // rounds to zero vanishes: `Round[0.3 + 0.0001 I, 0.001]` is `0.3`.
    if !is_complex_number(&eval_a)
      && crate::functions::predicate_ast::is_numeric_q(&eval_a)
      && !has_inexact_imag_term(&eval_x)
      && let Some((re, im)) = complex_parts_for_rounding(&eval_x)
    {
      let re_r = round_ast(&[re, eval_a.clone()])?;
      let im_r = round_ast(&[im, eval_a])?;
      return build_complex_result(re_r, im_r);
    }

    // Complex step or machine complex x: Round[x, a] = a * Round[x/a]
    if !crate::functions::predicate_ast::is_numeric_q(&eval_a)
      && crate::functions::predicate_ast::is_numeric_q(&eval_x)
      && try_eval_to_f64(&eval_x).is_none()
    {
      return Ok(unevaluated("Round", &[eval_x, eval_a]));
    }
    if is_complex_number(&eval_a)
      || is_complex_number(&eval_x)
      || has_inexact_imag_term(&eval_x)
    {
      let quotient = crate::evaluator::evaluate_function_call_ast(
        "Divide",
        &[eval_x.clone(), eval_a.clone()],
      )?;
      let rounded = round_ast(&[quotient])?;
      return crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[eval_a, rounded],
      );
    }

    // So does a step that only is a number of machine precision, whose
    // zero parts stay.
    if let Some((_, im)) = try_extract_complex_float(&eval_a)
      && im != 0.0
      && let Some((x, _)) = try_extract_complex_float(&eval_x)
    {
      let (re, im) = try_extract_complex_float(&eval_a).unwrap_or((0.0, im));
      let size = re * re + im * im;
      let (qr, qi) = (x * re / size, -x * im / size);
      let (nr, ni) = (qr.round_ties_even(), qi.round_ties_even());
      return Ok(super::numeric_utils::machine_complex_result(
        re * nr - im * ni + 0.0,
        re * ni + im * nr + 0.0,
      ));
    }

    // A Rational step: a * Round[x/a], exact like the step.
    if let Expr::FunctionCall { name, args: rargs } = &eval_a
      && name == "Rational"
      && rargs.len() == 2
      && try_eval_to_f64(&eval_x).is_some()
    {
      let quotient = crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[
          eval_x.clone(),
          crate::evaluator::evaluate_function_call_ast(
            "Power",
            &[eval_a.clone(), Expr::Integer(-1)],
          )?,
        ],
      )?;
      let n = round_ast(&[quotient])?;
      if matches!(n, Expr::Integer(_) | Expr::BigInteger(_)) {
        return crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[n, eval_a],
        );
      }
    }

    // Check if a is symbolic (like Pi) — return n * a
    if let (Some(x_val), Some(a_val)) =
      (try_eval_to_f64(&eval_x), try_eval_to_f64(&eval_a))
    {
      if a_val == 0.0 {
        return Ok(eval_x);
      }
      let quotient_f = bankers_round(x_val / a_val);
      let a_is_real = matches!(&eval_a, Expr::Real(_));
      let a_is_int = matches!(&eval_a, Expr::Integer(_));
      // Big quotient: build the result without the saturating `as i128` cast.
      if quotient_f.is_finite() && quotient_f.abs() >= i128::MAX as f64 {
        let rounded = quotient_f * a_val;
        if a_is_int
          && rounded.fract() == 0.0
          && let Ok(b) = format!("{rounded:.0}").parse::<BigInt>()
        {
          return Ok(Expr::BigInteger(b));
        }
        return Ok(Expr::Real(rounded));
      }
      let n = quotient_f as i128;
      // If a is not a plain number, return n * a symbolically
      if !a_is_real && !a_is_int {
        // Symbolic: return n * a
        return crate::evaluator::evaluate_expr_to_expr(&times2(
          Expr::Integer(n),
          eval_a,
        ));
      }
      let rounded = n as f64 * a_val;
      // When the step a is Real, result should be Real;
      // when a is Integer, result should be Integer (if whole)
      if a_is_int && rounded.fract() == 0.0 && rounded.abs() < i128::MAX as f64
      {
        return Ok(Expr::Integer(rounded as i128));
      }
      if a_is_real || matches!(&eval_x, Expr::Real(_)) || rounded.fract() != 0.0
      {
        return Ok(Expr::Real(rounded));
      }
      if rounded.fract() == 0.0 && rounded.abs() < i128::MAX as f64 {
        return Ok(Expr::Integer(rounded as i128));
      }
      return Ok(Expr::Real(rounded));
    }
    return Ok(unevaluated("Round", args));
  }
  // Complex[re, im]: round real and imaginary parts separately
  if let Expr::FunctionCall { name, args: cargs } = &args[0]
    && name == "Complex"
    && cargs.len() == 2
  {
    let re = round_ast(&[cargs[0].clone()])?;
    let im = round_ast(&[cargs[1].clone()])?;
    return crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[re, times(vec![im, id_expr("I")])],
    );
  }
  // Exact complex in Plus/Times form: extract and round parts separately
  if let Some(((rn, rd), (in_, id))) = try_extract_complex_exact(&args[0])
    && in_ != 0
  {
    let re_rat = make_rational(rn, rd);
    let im_rat = make_rational(in_, id);
    let re_rounded = round_ast(&[re_rat])?;
    let im_rounded = round_ast(&[im_rat])?;
    return crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[re_rounded, times(vec![im_rounded, id_expr("I")])],
    );
  }
  if let Some(n) = try_eval_to_f64(&args[0]) {
    // A machine real rounds in f64. So does a small exact value that is
    // clearly away from a half-integer; anything else (an arbitrary-precision
    // number, a big magnitude, a near-tie) is rounded exactly.
    let near_tie = ((n - n.trunc()).abs() - 0.5).abs()
      < 1e-6_f64.max(cancellation_error(&args[0]));
    if matches!(&args[0], Expr::Real(_))
      || (n.abs() < 1e15
        && !near_tie
        && !matches!(&args[0], Expr::BigFloat(..)))
    {
      return Ok(f64_to_int_expr(bankers_round(n)));
    }
    if let Some(r) = round_bigfloat(&args[0], None) {
      return Ok(r);
    }
    if let Some(r) = round_exact(&args[0])? {
      return Ok(r);
    }
    Ok(f64_to_int_expr(bankers_round(n)))
  } else if let Some((re, im)) = numeric_complex_value(&args[0])
    && re.is_finite()
    && im.is_finite()
  {
    // Exact complex expression with irrational parts (e.g. a product of
    // `Root` objects): Round[a + b I] = Round[a] + Round[b] I. A sum of
    // conjugate algebraic terms is real in exact arithmetic but carries a
    // rounding-noise imaginary part numerically, so that part is dropped.
    let im = if im.abs() < 1e-9 * re.abs().max(1.0) {
      0.0
    } else {
      im
    };
    build_complex_result(
      f64_to_int_expr(bankers_round(re)),
      f64_to_int_expr(bankers_round(im)),
    )
  } else if let Some(r) = try_symbolic_complex_rounding(&args[0], round_ast) {
    Ok(r)
  } else {
    Ok(unevaluated("Round", args))
  }
}

/// `Round[x]` or `Round[x, a]` of an arbitrary-precision number, whose stored
/// digits (guard digits included) are taken as they are.
fn round_bigfloat(x: &Expr, step: Option<&Expr>) -> Option<Expr> {
  use num_traits::{Signed, Zero};
  let Expr::BigFloat(digits, _) = x else {
    return None;
  };
  let (mut num, mut den) = super::complex::bigfloat_exact_ratio(digits)?;
  let (step_num, step_den) = match step {
    Some(a) => expr_to_big_rational(a)?,
    None => (BigInt::from(1), BigInt::from(1)),
  };
  if step_num.is_zero() {
    return None;
  }
  num *= &step_den;
  den *= &step_num;
  if den.is_negative() {
    (num, den) = (-num, -den);
  }
  // Floor[(2 num + den)/(2 den)], back to the even neighbor on a tie.
  let (top, bottom) = (&num * 2 + &den, &den * 2);
  let mut n = &top / &bottom;
  let rest: BigInt = &top - &n * &bottom;
  if rest.is_negative() {
    n -= 1;
  }
  if rest.is_zero() && (&n % 2) != BigInt::zero() {
    n -= 1;
  }
  let (value, den): (BigInt, BigInt) = (n * step_num, step_den);
  let left: BigInt = &value % &den;
  if left.is_zero() {
    return Some(bigint_to_expr(value / den));
  }
  crate::evaluator::evaluate_expr_to_expr(&div2(
    bigint_to_expr(value),
    bigint_to_expr(den),
  ))
  .ok()
}

/// `Round[x]` for a real `x` via the exact `Floor[x + 1/2]`, stepping back
/// to the even neighbor on an exact tie. `None` when `Floor` does not reach
/// an integer.
fn round_exact(x: &Expr) -> Result<Option<Expr>, InterpreterError> {
  let eval_call = crate::evaluator::evaluate_function_call_ast;
  let shifted = eval_call("Plus", &[x.clone(), make_rational(1, 2)])?;
  let f = floor_ast(std::slice::from_ref(&shifted))?;
  let odd = match &f {
    Expr::Integer(n) => n % 2 != 0,
    Expr::BigInteger(b) => (b % 2u32) != BigInt::from(0),
    _ => return Ok(None),
  };
  if odd {
    let rest = eval_call(
      "Plus",
      &[
        shifted,
        eval_call("Times", &[Expr::Integer(-1), f.clone()])?,
      ],
    )?;
    if try_eval_to_f64(&rest) == Some(0.0) {
      return eval_call("Plus", &[f, Expr::Integer(-1)]).map(Some);
    }
  }
  Ok(Some(f))
}

/// Returns true if `expr` is a complex number with a non-zero imaginary part.
/// Handles Complex[re, im], Plus[re, Times[im, I]], I, etc.
fn is_complex_number(expr: &Expr) -> bool {
  if let Expr::FunctionCall { name, args } = expr
    && name == "Complex"
    && args.len() == 2
  {
    return !matches!(&args[1], Expr::Integer(0));
  }
  if let Some(((_, _), (in_, _))) = try_extract_complex_exact(expr) {
    return in_ != 0;
  }
  false
}

/// Mod[m, n] - Modulus, or Mod[m, n, d] with offset
/// Is `expr` an infinite quantity (`Infinity`, `-Infinity`, `ComplexInfinity`
/// or any `DirectedInfinity`)?
pub(crate) fn is_infinite_expr(expr: &Expr) -> bool {
  matches!(expr, Expr::Identifier(n) | Expr::Constant(n)
    if n == "Infinity" || n == "ComplexInfinity")
    || is_neg_infinity(expr)
    || matches!(expr, Expr::FunctionCall { name, .. } if name == "DirectedInfinity")
}

/// `Mod` and `Quotient` with an infinite operand, following wolframscript:
/// an infinite dividend has no remainder or quotient class, so `Mod` is
/// `Indeterminate` (reported as the `Infinity - Infinity` it comes from) and
/// `Quotient` diverges; an infinite divisor leaves the dividend unchanged with
/// a zero quotient. Both infinite is `Indeterminate`.
fn infinite_mod_quotient(
  quotient: bool,
  m: &Expr,
  n: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let indet = || Ok(id_expr("Indeterminate"));
  let m_inf = is_infinite_expr(m);
  let n_inf = is_infinite_expr(n);
  if !m_inf && !n_inf {
    return None;
  }
  if m_inf {
    // Of an unknown divisor nothing is subtracted.
    if !quotient
      && !n_inf
      && !matches!(m, Expr::Identifier(s) if s == "ComplexInfinity")
      && !crate::functions::predicate_ast::is_numeric_q(n)
    {
      return Some(Ok(m.clone()));
    }
    // An infinite divisor as well leaves nothing determined either way.
    if n_inf || !quotient {
      let endless = crate::functions::calculus_ast::is_infinity(n);
      crate::emit_message(&if quotient || endless {
        "Infinity::indet: Indeterminate expression 0 Infinity encountered."
          .to_string()
      } else {
        crate::syntax::format_message_slots(
          "Infinity::indet: Indeterminate expression {} - {} encountered.",
          &[m, m],
        )
      });
      return Some(indet());
    }
    // Quotient[±Infinity, y] diverges in the direction of the dividend,
    // flipped by the sign of the divisor.
    let flip = matches!(
      try_eval_to_f64(n),
      Some(v) if v < 0.0
    );
    let divided = crate::evaluator::evaluate_expr_to_expr(&times(vec![
      m.clone(),
      Expr::Integer(if flip { -1 } else { 1 }),
    ]));
    return Some(divided);
  }
  if !quotient && matches!(n, Expr::Identifier(s) if s == "ComplexInfinity") {
    crate::emit_message(
      "Infinity::indet: Indeterminate expression 0 ComplexInfinity \
       encountered.",
    );
    return Some(indet());
  }
  // Finite dividend, infinite divisor: nothing is taken away.
  Some(Ok(if quotient {
    Expr::Integer(0)
  } else {
    m.clone()
  }))
}

/// `Mod::indet` for a zero modulus, naming the call as written (`0` or `0.`)
/// and laid out like other messages.
fn mod_indet_message(args: &[Expr]) {
  use crate::syntax::MessagePiece;
  let call = unevaluated("Mod", args);
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text("Mod::indet: Indeterminate expression ".to_string()),
    MessagePiece::Expr(&call),
    MessagePiece::Text(" encountered.".to_string()),
  ]));
}

/// The value of a numeric expression as a machine complex number, through
/// `N` for one that shows no `I` or is no explicit number: `ArcSin[2]`, a
/// complex `Root` object. (A probe: what `N` says about the argument is no
/// message of the caller.)
pub(crate) fn numeric_complex_value(e: &Expr) -> Option<(f64, f64)> {
  try_extract_complex_float(e).or_else(|| {
    if !crate::functions::predicate_ast::is_numeric_q(e) {
      return None;
    }
    let n = crate::quietly(|| {
      crate::evaluator::evaluate_function_call_ast("N", std::slice::from_ref(e))
    })
    .ok()?;
    try_extract_complex_float(&n)
  })
}

/// Whether a numeric expression's value is not real (`ArcSin[2]`,
/// `(-1)^(1/3)`), beyond the rounding noise of evaluating a real one.
pub(crate) fn has_nonreal_numeric_value(e: &Expr) -> bool {
  numeric_complex_value(e).is_some_and(|(re, im)| {
    re.is_finite() && im.is_finite() && im.abs() > 1e-10 * re.hypot(im)
  })
}

/// `Quotient[m, n, d]` for an infinite `d`, where `m` counts for nothing:
/// `-d` with the sign of a number `n`, or `Floor[-d/n]`.
fn quotient_from_infinite_offset(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let [dividend, step, offset] = args else {
    return None;
  };
  let directed = crate::functions::calculus_ast::is_infinity(offset)
    || crate::functions::calculus_ast::is_negative_infinity(offset);
  if !is_infinite_expr(offset)
    || is_infinite_expr(step)
    || is_literal_zero(step)
    || is_infinite_expr(dividend) && !directed
  {
    return None;
  }
  let opposite = |e: &Expr| {
    crate::evaluator::evaluate_expr_to_expr(&times2(
      Expr::Integer(-1),
      e.clone(),
    ))
  };
  match try_eval_to_f64(step) {
    Some(n) if n > 0.0 => Some(opposite(offset)),
    Some(n) if n < 0.0 => Some(Ok(offset.clone())),
    Some(_) => None,
    None
      if directed && !crate::functions::predicate_ast::is_numeric_q(step) =>
    {
      Some(opposite(offset).and_then(|d| {
        crate::evaluator::evaluate_expr_to_expr(&call1(
          "Floor",
          div2(d, step.clone()),
        ))
      }))
    }
    None => None,
  }
}

pub fn mod_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(format!(
      "Mod expects 2 or 3 arguments; {} given",
      args.len()
    )));
  }

  // 3-argument form: Mod[m, n, d] = m - n * Floor[(m - d) / n]
  if args.len() == 3 {
    if is_infinite_expr(&args[0]) && !is_infinite_expr(&args[2]) {
      return infinite_mod_quotient(false, &args[0], &args[1])
        .unwrap_or_else(|| Ok(unevaluated("Mod", args)));
    }
    // An infinite modulus takes nothing off, and an infinite offset is all
    // there is.
    let endless = crate::functions::calculus_ast::is_infinity(&args[1])
      || crate::functions::calculus_ast::is_negative_infinity(&args[1]);
    let finite = |e: &Expr| try_eval_to_f64(e).is_some_and(f64::is_finite);
    if endless && finite(&args[0]) && finite(&args[2]) {
      return Ok(args[0].clone());
    }
    if endless
      && finite(&args[0])
      && crate::functions::calculus_ast::is_infinity(&args[2])
    {
      crate::emit_message(
        "Infinity::indet: Indeterminate expression 0 (-Infinity) encountered.",
      );
      return Ok(id_expr("Indeterminate"));
    }
    if let Some(quotient) = quotient_from_infinite_offset(args) {
      // (Infinity less infinitely much is indeterminate.)
      if is_infinite_expr(&args[0]) {
        crate::emit_message(
          "Infinity::indet: Indeterminate expression Infinity - Infinity \
           encountered.",
        );
        return Ok(id_expr("Indeterminate"));
      }
      if try_eval_to_f64(&args[1]).is_some() {
        return Ok(args[2].clone());
      }
      return crate::evaluator::evaluate_expr_to_expr(&minus2(
        args[0].clone(),
        times2(args[1].clone(), quotient?),
      ));
    }
    return mod3_ast(&args[0], &args[1], &args[2]);
  }

  if let Some(result) = infinite_mod_quotient(false, &args[0], &args[1]) {
    return result;
  }

  // 2-argument form: Mod[m, n]
  mod2_ast(&args[0], &args[1])
}

/// True if `expr` is a literal zero: `Integer(0)`, `BigInteger(0)`,
/// `Rational(0, q)`, or `Real(0.0)`. Used for division-by-zero detection in
/// Mod / Quotient / QuotientRemainder.
pub fn is_literal_zero(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(0) => true,
    Expr::Real(f) => *f == 0.0,
    Expr::BigInteger(n) => {
      use num_traits::Zero;
      n.is_zero()
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!(&args[0], Expr::Integer(0))
    }
    _ => false,
  }
}

/// True if `a` and `b` are exactly-equal rational literals (so `a - b == 0`).
/// Symbolic operands return `false`.
fn exact_rational_equal(a: &Expr, b: &Expr) -> bool {
  match (try_as_rational(a), try_as_rational(b)) {
    (Some((an, ad)), Some((bn, bd))) => an * bd == bn * ad,
    _ => false,
  }
}

/// Helper to extract (numerator, denominator) from Integer or Rational
pub fn try_as_rational(expr: &Expr) -> Option<(i128, i128)> {
  match expr {
    Expr::Integer(n) => Some((*n, 1)),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
        Some((*n, *d))
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Mod[m, n] - 2-argument form
fn mod2_ast(m: &Expr, n: &Expr) -> Result<Expr, InterpreterError> {
  // Mod[m, 0] => Indeterminate for any m (including symbolic), matching
  // wolframscript. The numeric branches below also guard against zero, but
  // this catches the case where m is symbolic and never reaches them.
  if is_literal_zero(n) {
    mod_indet_message(&[m.clone(), n.clone()]);
    return Ok(id_expr("Indeterminate"));
  }
  // BigInteger fast-path so `Mod[2^200, 10^100]` doesn't fall through
  // to the float branch and lose precision. Mirrors the
  // `((m % n) + n) % n` rule the small-integer path uses.
  let m_big = match m {
    Expr::Integer(v) => Some(BigInt::from(*v)),
    Expr::BigInteger(v) => Some(v.clone()),
    _ => None,
  };
  let n_big = match n {
    Expr::Integer(v) => Some(BigInt::from(*v)),
    Expr::BigInteger(v) => Some(v.clone()),
    _ => None,
  };
  if let (Some(mb), Some(nb)) = (m_big, n_big) {
    use num_traits::Zero;
    if nb.is_zero() {
      mod_indet_message(&[m.clone(), n.clone()]);
      return Ok(id_expr("Indeterminate"));
    }
    let rem: BigInt = ((&mb % &nb) + &nb) % &nb;
    // Demote to native i128 when the result fits, since downstream
    // code special-cases `Expr::Integer`.
    if let Ok(small) = i128::try_from(&rem) {
      return Ok(Expr::Integer(small));
    }
    return Ok(Expr::BigInteger(rem));
  }
  // Try exact rational arithmetic first
  if let (Some((mn, md)), Some((nn, nd))) =
    (try_as_rational(m), try_as_rational(n))
  {
    if nn == 0 && nd != 0 {
      // Mod[m, 0] => Indeterminate
      mod_indet_message(&[m.clone(), n.clone()]);
      return Ok(id_expr("Indeterminate"));
    }
    // Convert to common denominator: m = mn/md, n = nn/nd
    // Mod[mn/md, nn/nd] = Mod[mn*nd, nn*md] / (md*nd)
    let num_m = mn * nd;
    let num_n = nn * md;
    let common_d = md * nd;
    // Wolfram Mod: result = ((num_m % num_n) + num_n) % num_n, then divide by common_d
    let rem = ((num_m % num_n) + num_n) % num_n;
    return Ok(make_rational(rem, common_d));
  }

  // Without a machine real, when an operand is an exact real constant such
  // as Pi, E, GoldenRatio or Sqrt[2] (so the rational fast-path above did
  // not fire) or an arbitrary-precision number, use the defining identity
  // Mod[m, n] = m - n*Floor[m/n]: the result stays exact, or carries the
  // error in arbitrary-precision arithmetic. wolframscript: Mod[Pi, 1] =
  // -3 + Pi, Mod[5, Pi] = 5 - Pi, Mod[6.7`20, 2] = 0.7`19.019.
  if !mod_contains_machine_real(m)
    && !mod_contains_machine_real(n)
    && let (Some(_), Some(b)) = (try_eval_to_f64(m), try_eval_to_f64(n))
  {
    if b == 0.0 {
      mod_indet_message(&[m.clone(), n.clone()]);
      return Ok(id_expr("Indeterminate"));
    }
    // floor_quot = Floor[m/n]; evaluating the quotient first lets exact
    // cancellations (e.g. 2*Pi/Pi -> 2) happen so the floor is exact.
    let quotient = div2(m.clone(), n.clone());
    let floor_quot = call1("Floor", quotient);
    // result = m - n*Floor[m/n]
    let result = minus2(m.clone(), times2(n.clone(), floor_quot));
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }

  // Gaussian Mod: when at least one operand is genuinely complex,
  // Mod[m, n] = m - n*Quotient[m, n], with Quotient deciding how the complex
  // quotient is rounded (component-wise Round for an explicit number,
  // Floor for a divisor like Sqrt[2]): Mod[7 + 3*I, 2] = -1 - I,
  // Mod[3.5 + 4.2*I, 2] = -0.5 + 0.2*I, Mod[1 + I, Sqrt[2]] = 1 + I.
  let complex_exact = matches!(
    (try_extract_complex_exact(m), try_extract_complex_exact(n)),
    (Some((_, (m_im, _))), Some((_, (n_im, _)))) if m_im != 0 || n_im != 0
  );
  let complex_machine = matches!(
    (try_extract_complex_f64(m), try_extract_complex_f64(n)),
    (Some((_, m_im)), Some((_, n_im))) if m_im != 0.0 || n_im != 0.0
  );
  // (A complex value need not show `I`: `Mod[ArcSin[2], 1/2]`.)
  let complex_hidden = || {
    matches!(
      (numeric_complex_value(m), numeric_complex_value(n)),
      (Some((_, m_im)), Some((_, n_im))) if m_im != 0.0 || n_im != 0.0
    )
  };
  if complex_exact || complex_machine || complex_hidden() {
    let quotient = crate::evaluator::evaluate_function_call_ast(
      "Quotient",
      &[m.clone(), n.clone()],
    )?;
    let result = minus2(m.clone(), times2(n.clone(), quotient));
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }

  // Float fallback
  if let (Some(a), Some(b)) = (try_eval_to_f64(m), try_eval_to_f64(n)) {
    if b == 0.0 {
      mod_indet_message(&[m.clone(), n.clone()]);
      return Ok(id_expr("Indeterminate"));
    }
    let remainder = a % b;
    // Adjust only a remainder with the wrong sign. Adding the modulus to
    // an already valid remainder can discard its low bits (or all of it).
    let result = if remainder != 0.0
      && remainder.is_sign_negative() != b.is_sign_negative()
    {
      (remainder + b) % b
    } else {
      remainder
    };
    // This path is only reached when an operand is an inexact machine real, so
    // the result stays Real even when it is a whole number (Mod[10., 5.] = 0.,
    // not 0) — num_to_expr would otherwise collapse it to an Integer.
    return Ok(Expr::Real(result));
  }

  // Symbolic
  Ok(call("Mod", vec![m.clone(), n.clone()]))
}

/// Whether `expr` holds a machine-precision real.
fn mod_contains_machine_real(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) => true,
    Expr::UnaryOp { operand, .. } => mod_contains_machine_real(operand),
    Expr::BinaryOp { left, right, .. } => {
      mod_contains_machine_real(left) || mod_contains_machine_real(right)
    }
    Expr::FunctionCall { args, .. } => {
      args.iter().any(mod_contains_machine_real)
    }
    _ => false,
  }
}

/// Mod[m, n, d] - 3-argument form: m - n * Floor[(m - d) / n]
fn mod3_ast(m: &Expr, n: &Expr, d: &Expr) -> Result<Expr, InterpreterError> {
  // Mod[m, 0, d] => Indeterminate for any m (including symbolic).
  if is_literal_zero(n) {
    mod_indet_message(&[m.clone(), n.clone(), d.clone()]);
    return Ok(id_expr("Indeterminate"));
  }
  // Try exact rational arithmetic
  if let (Some((mn, md)), Some((nn, nd)), Some((dn, dd))) =
    (try_as_rational(m), try_as_rational(n), try_as_rational(d))
  {
    if nn == 0 && nd != 0 {
      mod_indet_message(&[m.clone(), n.clone(), d.clone()]);
      return Ok(id_expr("Indeterminate"));
    }
    // m - d = (mn*dd - dn*md) / (md*dd)
    let diff_n = mn * dd - dn * md;
    let diff_d = md * dd;
    // (m - d) / n = (diff_n * nd) / (diff_d * nn)
    let quot_n = diff_n * nd;
    let quot_d = diff_d * nn;
    // Floor of quot_n / quot_d
    let fl = floor_div(quot_n, quot_d);
    // result = m - n * fl = mn/md - nn/nd * fl = (mn*nd - nn*md*fl) / (md*nd)
    let res_n = mn * nd - nn * md * fl;
    let res_d = md * nd;
    return Ok(make_rational(res_n, res_d));
  }

  // Without a machine real, use the defining identity
  // Mod[m, n, d] = m - n*Floor[(m - d)/n] on numerically real operands,
  // exactly or in arbitrary-precision arithmetic. wolframscript:
  // Mod[Pi, 2, -1] = -4 + Pi, Mod[6.7`20, 2, 1] = 2.7`19.605.
  if !mod_contains_machine_real(m)
    && !mod_contains_machine_real(n)
    && !mod_contains_machine_real(d)
    && let (Some(_), Some(b), Some(_)) =
      (try_eval_to_f64(m), try_eval_to_f64(n), try_eval_to_f64(d))
  {
    if b == 0.0 {
      mod_indet_message(&[m.clone(), n.clone(), d.clone()]);
      return Ok(id_expr("Indeterminate"));
    }
    // floor_quot = Floor[(m - d)/n]
    let diff = minus2(m.clone(), d.clone());
    let quotient = div2(diff, n.clone());
    let floor_quot = call1("Floor", quotient);
    // result = m - n*Floor[(m - d)/n]
    let result = minus2(m.clone(), times2(n.clone(), floor_quot));
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }

  // Float fallback
  if let (Some(a), Some(b), Some(c)) =
    (try_eval_to_f64(m), try_eval_to_f64(n), try_eval_to_f64(d))
  {
    if b == 0.0 {
      mod_indet_message(&[m.clone(), n.clone(), d.clone()]);
      return Ok(id_expr("Indeterminate"));
    }
    let quotient = ((a - c) / b).floor();
    // An inexact offset only decides which multiple is taken off.
    if !mod_contains_machine_real(m)
      && !mod_contains_machine_real(n)
      && quotient.abs() < 1e15
    {
      return crate::evaluator::evaluate_expr_to_expr(&minus2(
        m.clone(),
        times2(n.clone(), Expr::Integer(quotient as i128)),
      ));
    }
    let result = a - b * quotient;
    // Reached only when an operand is an inexact machine real, so the result
    // stays Real even when it is a whole number (Mod[6., 3, 0] = 0., not 0).
    return Ok(Expr::Real(result));
  }

  // With a complex number, `m` less the multiple of `n` that the quotient of
  // the difference counts.
  if [m, n, d].iter().all(|e| numeric_complex_value(e).is_some()) {
    let quotient = quotient_ast(&[m.clone(), n.clone(), d.clone()])?;
    return crate::evaluator::evaluate_expr_to_expr(&minus2(
      m.clone(),
      times2(n.clone(), quotient),
    ));
  }

  // Symbolic
  Ok(call("Mod", vec![m.clone(), n.clone(), d.clone()]))
}

/// Integer floor division: floor(a / b)
fn floor_div(a: i128, b: i128) -> i128 {
  if b == 0 {
    return 0;
  }
  let d = a / b;
  let r = a % b;
  // Adjust if remainder has opposite sign to divisor
  if r != 0 && (r ^ b) < 0 { d - 1 } else { d }
}

/// Quotient[a, b] - Integer quotient
pub fn quotient_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(format!(
      "Quotient expects 2 or 3 arguments; {} given",
      args.len()
    )));
  }

  if args.len() == 2
    && let Some(result) = infinite_mod_quotient(true, &args[0], &args[1])
  {
    return result;
  }
  if !args.first().is_some_and(is_infinite_expr)
    && let Some(quotient) = quotient_from_infinite_offset(args)
  {
    return quotient;
  }
  // Any finite distance is nothing in an infinite step.
  if args.len() == 3
    && is_infinite_expr(&args[1])
    && !is_infinite_expr(&args[0])
    && !is_infinite_expr(&args[2])
    && crate::functions::predicate_ast::is_numeric_q(&args[0])
  {
    return Ok(Expr::Integer(0));
  }

  // Zero divisor (args[1] == 0). Matches wolframscript:
  //   Quotient[n, 0]    -> ComplexInfinity   (Quotient[0, 0] -> Indeterminate)
  //   Quotient[n, 0, d] -> ComplexInfinity   ((n - d) == 0 -> Indeterminate)
  // A symbolic numerator is treated as non-zero, hence ComplexInfinity.
  if args.len() == 3
    && is_literal_zero(&args[1])
    && !crate::functions::predicate_ast::is_numeric_q(&args[0])
    && crate::functions::predicate_ast::is_numeric_q(&args[2])
  {
    return Ok(unevaluated("Quotient", args));
  }
  if is_literal_zero(&args[1]) {
    let numerator_is_zero = if args.len() == 3 {
      exact_rational_equal(&args[0], &args[2])
    } else {
      is_literal_zero(&args[0])
    };
    let call = unevaluated("Quotient", args);
    if numerator_is_zero {
      crate::emit_message(&crate::syntax::format_message_slots(
        "Quotient::indet: Indeterminate expression {} encountered.",
        &[&call],
      ));
      return Ok(id_expr("Indeterminate"));
    }
    crate::emit_message(&crate::syntax::format_message_slots(
      "Quotient::infy: Infinite expression {} encountered.",
      &[&call],
    ));
    return Ok(id_expr("ComplexInfinity"));
  }

  // 3-argument form: Quotient[n, m, d] = Floor[(n - d) / m]
  if args.len() == 3 {
    if let (Some((nn, nd)), Some((mn, md)), Some((dn, dd))) = (
      try_as_rational(&args[0]),
      try_as_rational(&args[1]),
      try_as_rational(&args[2]),
    ) {
      if mn == 0 {
        return Err(InterpreterError::EvaluationError(
          "Quotient: division by zero".into(),
        ));
      }
      // (n - d) = (nn*dd - dn*nd) / (nd*dd)
      let diff_n = nn * dd - dn * nd;
      let diff_d = nd * dd;
      // (n - d) / m = (diff_n * md) / (diff_d * mn)
      let q_n = diff_n * md;
      let q_d = diff_d * mn;
      return Ok(Expr::Integer(floor_div(q_n, q_d)));
    }
    if let (Some(a), Some(b), Some(c)) = (
      try_eval_to_f64(&args[0]),
      try_eval_to_f64(&args[1]),
      try_eval_to_f64(&args[2]),
    ) {
      if b == 0.0 {
        return Err(InterpreterError::EvaluationError(
          "Quotient: division by zero".into(),
        ));
      }
      return Ok(Expr::Integer(((a - c) / b).floor() as i128));
    }
    // With a complex number, the quotient of the difference.
    if args.iter().all(|a| numeric_complex_value(a).is_some()) {
      let difference = crate::evaluator::evaluate_expr_to_expr(&minus2(
        args[0].clone(),
        args[2].clone(),
      ))?;
      return quotient_ast(&[difference, args[1].clone()]);
    }
    return Ok(unevaluated("Quotient", args));
  }

  // 2-argument form: Quotient[n, m] = Floor[n / m]
  if let (Expr::Integer(a), Expr::Integer(b)) = (&args[0], &args[1]) {
    if *b == 0 {
      Err(InterpreterError::EvaluationError(
        "Quotient: division by zero".into(),
      ))
    } else {
      Ok(Expr::Integer(floor_div(*a, *b)))
    }
  } else {
    // Exact arbitrary-precision path: if both args are Integer or
    // BigInteger, compute floor division without falling back to f64
    // (which loses precision for numbers that don't fit in 53 bits).
    use num_traits::Zero;
    let as_bigint = |e: &Expr| -> Option<BigInt> {
      match e {
        Expr::Integer(n) => Some(BigInt::from(*n)),
        Expr::BigInteger(n) => Some(n.clone()),
        _ => None,
      }
    };
    if let (Some(a), Some(b)) = (as_bigint(&args[0]), as_bigint(&args[1])) {
      if b.is_zero() {
        return Err(InterpreterError::EvaluationError(
          "Quotient: division by zero".into(),
        ));
      }
      // Floor division: when the sign of the dividend differs from the
      // divisor and there is a non-zero remainder, round the truncated
      // quotient toward -infinity.
      let (mut q, r) = (&a / &b, &a % &b);
      if !r.is_zero()
        && ((a.sign() != Sign::NoSign && b.sign() != Sign::NoSign)
          && (a.sign() != b.sign()))
      {
        q -= 1;
      }
      return Ok(bigint_to_expr(q));
    }
    if let (Some(a), Some(b)) =
      (try_eval_to_f64(&args[0]), try_eval_to_f64(&args[1]))
    {
      if b == 0.0 {
        Err(InterpreterError::EvaluationError(
          "Quotient: division by zero".into(),
        ))
      } else {
        let quotient = (a / b).floor();
        // An exact quotient that machine numbers cannot decide.
        let exact = div2(args[0].clone(), args[1].clone());
        if quotient.abs() >= 1e15 || is_ambiguous_near_integer(&exact, a / b) {
          return floor_ast(&[crate::evaluator::evaluate_expr_to_expr(
            &exact,
          )?]);
        }
        Ok(Expr::Integer(quotient as i128))
      }
    } else if let (Some((_, a_im)), Some((c_re, c_im))) = (
      numeric_complex_value(&args[0]),
      numeric_complex_value(&args[1]),
    ) && (a_im != 0.0 || c_im != 0.0)
    {
      if c_re == 0.0 && c_im == 0.0 {
        return Err(InterpreterError::EvaluationError(
          "Quotient: division by zero".into(),
        ));
      }
      // Gaussian quotient = Round[z/w], rounding the complex quotient
      // component-wise (round-half-to-even). This matches wolframscript and
      // the identity Mod[m, n] = m - n*Quotient[m, n]. Building the symbolic
      // Round and evaluating it also normalizes the display to `a + b*I`.
      // An operand that is no explicit number (`Sqrt[2]`, `2^(1/3)`) floors
      // instead: `Quotient[1 + I, Sqrt[2]]` is 0, and
      // `Quotient[Sqrt[2], 1.5 + 2. I]` is -I.
      let explicit_number =
        crate::functions::predicate_ast::is_numeric_expr(&args[0])
          && crate::functions::predicate_ast::is_numeric_expr(&args[1]);
      let quotient = div2(args[0].clone(), args[1].clone());
      let rounded =
        call1(if explicit_number { "Round" } else { "Floor" }, quotient);
      crate::evaluator::evaluate_expr_to_expr(&rounded)
    } else {
      Ok(unevaluated("Quotient", args))
    }
  }
}

/// Clip[x
pub fn clip_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Clip expects 1 to 3 arguments".into(),
    ));
  }

  // A complex number anywhere, even inside a symbolic call, is refused.
  if args.iter().any(crate::evaluator::contains_i) {
    crate::emit_message(
      "Clip::ncompl: Symbolic or noncomplex numerical arguments are expected.",
    );
    return Ok(unevaluated("Clip", args));
  }

  // The default bounds written out are dropped: `Clip[x, {-1, 1}]` is
  // `Clip[x]`.
  if args.len() == 2
    && matches!(&args[1], Expr::List(b)
      if b.len() == 2
        && matches!(b[0], Expr::Integer(-1))
        && matches!(b[1], Expr::Integer(1)))
  {
    return clip_ast(&args[..1]);
  }

  // Handle list first argument: thread Clip over each element. An element
  // it cannot clip leaves the whole call unevaluated (`Clip[{x, 2}]`).
  if let Expr::List(items) = &args[0] {
    let mut results = Vec::with_capacity(items.len());
    for item in items {
      let mut new_args = args.to_vec();
      new_args[0] = item.clone();
      let clipped = clip_ast(&new_args)?;
      if matches!(&clipped, Expr::FunctionCall { name, .. } if name == "Clip") {
        return Ok(unevaluated("Clip", args));
      }
      results.push(clipped);
    }
    return Ok(Expr::List(results.into()));
  }

  let unevaluated = || Ok(unevaluated("Clip", args));

  // Special values that don't compare like an ordinary real.
  match &args[0] {
    // Clip[Indeterminate] -> Indeterminate.
    Expr::Identifier(s) | Expr::Constant(s) if s == "Indeterminate" => {
      return Ok(args[0].clone());
    }
    // ComplexInfinity has no definite ordering: emit nord, stay unevaluated.
    Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity" => {
      crate::emit_message(
        "Clip::nord: Invalid comparison with ComplexInfinity attempted.",
      );
      return unevaluated();
    }
    _ => {}
  }
  // A genuine complex number can't be clipped: emit ncompl, stay unevaluated
  // (also one that shows no `I`, like `ArcSin[2]`).
  if crate::functions::predicate_ast::is_complex_number(&args[0])
    || has_nonreal_numeric_value(&args[0])
  {
    crate::emit_message(
      "Clip::ncompl: Symbolic or noncomplex numerical arguments are expected.",
    );
    return unevaluated();
  }

  // Numeric value of x, used only to decide the branch. The exact input is
  // preserved in the result, so Clip[1/2] stays 1/2 and Clip[Pi, {0, 10}] stays
  // Pi rather than being floatified. Infinity / -Infinity resolve to ±inf so
  // they clamp to the upper / lower bound respectively.
  let Some(x) = try_eval_to_f64_with_infinity(&args[0]) else {
    return unevaluated();
  };

  // Bounds: exact expressions plus their numeric values. The default range is
  // {-1, 1}.
  let (min_expr, max_expr, min_val, max_val) = if args.len() >= 2 {
    match &args[1] {
      Expr::List(bounds) if bounds.len() == 2 => {
        // `±Infinity` is a common one-sided bound (e.g. `Clip[x, {0,
        // Infinity}]` to only reject negatives), so bounds must accept it
        // the same way the clipped value itself does just below.
        let Some(min) = try_eval_to_f64_with_infinity(&bounds[0]) else {
          return unevaluated();
        };
        let Some(max) = try_eval_to_f64_with_infinity(&bounds[1]) else {
          return unevaluated();
        };
        (bounds[0].clone(), bounds[1].clone(), min, max)
      }
      _ => return unevaluated(),
    }
  } else {
    (Expr::Integer(-1), Expr::Integer(1), -1.0, 1.0)
  };

  // 3rd arg: replacement values {vBelow, vAbove} for out-of-range inputs;
  // otherwise the clamped bound itself is used.
  let (below_expr, above_expr) = if args.len() == 3 {
    match &args[2] {
      Expr::List(r) if r.len() == 2 => (r[0].clone(), r[1].clone()),
      _ => return unevaluated(),
    }
  } else {
    (min_expr, max_expr)
  };

  if x < min_val {
    Ok(below_expr)
  } else if x > max_val {
    Ok(above_expr)
  } else {
    // Within range: return the exact input unchanged.
    Ok(args[0].clone())
  }
}

/// Emit the IntegerExponent::ibase message for an invalid base `b`.
fn emit_integer_exponent_ibase(b: &Expr) {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "IntegerExponent::ibase: Base ",
    b,
    " is not an integer greater than 1.",
  ));
}

/// IntegerExponent[n, b] - largest power of b that divides n
/// IntegerExponent[n] - largest power of 2 that divides n
pub fn integer_exponent_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use num_traits::Zero;

  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "IntegerExponent expects 1 or 2 arguments".into(),
    ));
  }
  // Accept both Integer and BigInteger for the first argument so that
  // IntegerExponent[100!, 10] works even when the factorial overflows i128.
  let n: BigInt = match &args[0] {
    Expr::Integer(k) => BigInt::from(*k),
    Expr::BigInteger(k) => k.clone(),
    _ => {
      return Ok(unevaluated("IntegerExponent", args));
    }
  };
  let base: BigInt = if args.len() == 2 {
    match &args[1] {
      Expr::Integer(b) => BigInt::from(*b),
      Expr::BigInteger(b) => b.clone(),
      // A non-integer base is invalid: emit IntegerExponent::ibase.
      other
        if !crate::functions::predicate_ast::is_numeric_q(other)
          || !crate::syntax::contains_inexact(other)
            && expr_to_rational(other).is_none() =>
      {
        return Ok(unevaluated("IntegerExponent", args));
      }
      _ => {
        emit_integer_exponent_ibase(&args[1]);
        return Ok(unevaluated("IntegerExponent", args));
      }
    }
  } else {
    BigInt::from(10) // default base is 10 in Wolfram
  };

  // The base must be an integer greater than 1. This is validated before the
  // n == 0 short-circuit, so IntegerExponent[0, 1] emits ibase rather than
  // returning Infinity (matching wolframscript). Only an explicit base can be
  // invalid; the default base 10 is always valid.
  if args.len() == 2 && base <= BigInt::from(1) {
    emit_integer_exponent_ibase(&args[1]);
    return Ok(unevaluated("IntegerExponent", args));
  }

  if n.is_zero() {
    return Ok(id_expr("Infinity"));
  }

  let mut count: i128 = 0;
  let mut val = n.clone();
  if val.sign() == Sign::Minus {
    val = -val;
  }
  while !val.is_zero() && (&val % &base).is_zero() {
    count += 1;
    val /= &base;
  }
  Ok(Expr::Integer(count))
}

// ─── IntegerPart / FractionalPart ──────────────────────────────────

/// Build `re + im*I`, dropping a zero imaginary part. Used by the complex
/// branches of IntegerPart/FractionalPart.
fn build_complex_result(re: Expr, im: Expr) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_function_call_ast(
    "Plus",
    &[re, times(vec![im, id_expr("I")])],
  )
}

/// Split a complex number into its real and imaginary parts as expressions, for
/// the two-argument Floor/Ceiling/Round forms. Prefers the symbolic split (to
/// keep exact rational/symbolic components) and falls back to the machine-float
/// split. Returns `None` for a purely real argument.
fn complex_parts_for_rounding(expr: &Expr) -> Option<(Expr, Expr)> {
  if let Some((re, im)) =
    crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
      expr,
    )
    && !is_literal_zero(&im)
  {
    return Some((re, im));
  }
  if let Some((re, im)) = try_extract_complex_float(expr)
    && im != 0.0
  {
    return Some((Expr::Real(re), Expr::Real(im)));
  }
  None
}

/// Apply an integer-valued rounding function (Floor/Ceiling/Round/IntegerPart)
/// componentwise to a complex `a + b*I` whose parts are symbolic-real, e.g.
/// `Pi + E I` or `Sqrt[2] + Sqrt[3] I`. The scalar path already resolves such
/// real components (`Floor[Pi] == 3`), so we split, round each part and
/// recombine. Returns `None` when `arg` is not of real+imag*I form, has an
/// identically-zero imaginary part, or either rounded component fails to
/// resolve to an integer (so the caller leaves the call unevaluated, like
/// wolframscript does for `Floor[x + y I]`).
fn try_symbolic_complex_rounding(
  arg: &Expr,
  scalar: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Option<Expr> {
  let (re, im) =
    crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
      arg,
    )?;
  if matches!(im, Expr::Integer(0)) || matches!(im, Expr::Real(z) if z == 0.0) {
    return None;
  }
  let fr = scalar(std::slice::from_ref(&re)).ok()?;
  let fi = scalar(std::slice::from_ref(&im)).ok()?;
  let is_int = |e: &Expr| matches!(e, Expr::Integer(_) | Expr::BigInteger(_));
  if !is_int(&fr) || !is_int(&fi) {
    return None;
  }
  build_complex_result(fr, fi).ok()
}

/// IntegerPart[x] - Integer part (truncation toward zero)
pub fn integer_part_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "IntegerPart expects exactly 1 argument".into(),
    ));
  }
  if is_integer_valued_rounding(&args[0]) {
    return Ok(args[0].clone());
  }
  if args
    .get(1)
    .is_none_or(crate::functions::predicate_ast::is_numeric_q)
    && let Some(inf) = infinity_passthrough(&args[0])
  {
    return Ok(inf);
  }
  // Complex number: IntegerPart[a + b I] = IntegerPart[a] + IntegerPart[b] I,
  // truncating each component toward zero. Covers numeric/Real components;
  // symbolic-constant components (Pi + E I) extract no float and fall through.
  if let Some((re, im)) = numeric_complex_value(&args[0])
    && (im != 0.0
      || crate::functions::predicate_ast::is_complex_number(&args[0]))
  {
    return build_complex_result(
      Expr::Integer(re.trunc() as i128),
      Expr::Integer(im.trunc() as i128),
    );
  }
  match &args[0] {
    Expr::Integer(n) => Ok(Expr::Integer(*n)),
    Expr::Real(f) => Ok(f64_to_int_expr(f.trunc())),
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&rargs[0], &rargs[1])
        && *d != 0
      {
        // Truncate toward zero
        return Ok(Expr::Integer(n / d));
      }
      // A numerator or denominator beyond i128 truncates exactly through
      // Floor (a positive value) or Ceiling (a negative one); the sign of a
      // rational is its numerator's.
      if let Some(negative) = big_rational_is_negative(rargs) {
        return if negative {
          ceiling_ast(std::slice::from_ref(&args[0]))
        } else {
          floor_ast(std::slice::from_ref(&args[0]))
        };
      }
      Ok(unevaluated("IntegerPart", args))
    }
    // An arbitrary-precision number may lie past the machine range (its f64
    // value is infinite), so its sign comes from its digits and the
    // truncation from Floor/Ceiling, which work on the digits.
    Expr::BigFloat(digits, _) => {
      let r = if digits.starts_with('-') {
        ceiling_ast(std::slice::from_ref(&args[0]))?
      } else {
        floor_ast(std::slice::from_ref(&args[0]))?
      };
      if matches!(r, Expr::Integer(_) | Expr::BigInteger(_)) {
        Ok(r)
      } else {
        Ok(unevaluated("IntegerPart", args))
      }
    }
    _ => {
      if let Some(f) = try_eval_to_f64(&args[0]) {
        // An exact sum whose terms cancel has a machine value too inexact
        // for its sign or integer part: truncate through the exact Floor,
        // and through Ceiling when that shows the value is negative.
        if is_ambiguous_near_integer(&args[0], f)
          || cancellation_error(&args[0]) >= f.abs().min(f.fract().abs())
        {
          let fl = floor_ast(std::slice::from_ref(&args[0]))?;
          let negative = match &fl {
            Expr::Integer(n) => Some(*n < 0),
            Expr::BigInteger(b) => Some(b.sign() == Sign::Minus),
            _ => None,
          };
          match negative {
            Some(false) => return Ok(fl),
            Some(true) => {
              let r = ceiling_ast(std::slice::from_ref(&args[0]))?;
              if matches!(r, Expr::Integer(_) | Expr::BigInteger(_)) {
                return Ok(r);
              }
            }
            None => {}
          }
        }
        // f64 cannot hold the integer part of an arbitrary-precision number
        // or of a big value: truncate exactly through Floor/Ceiling.
        if matches!(&args[0], Expr::BigFloat(..)) || f.abs() >= 1e15 {
          let r = if f < 0.0 {
            ceiling_ast(std::slice::from_ref(&args[0]))?
          } else {
            floor_ast(std::slice::from_ref(&args[0]))?
          };
          if matches!(r, Expr::Integer(_) | Expr::BigInteger(_)) {
            return Ok(r);
          }
        }
        Ok(f64_to_int_expr(f.trunc()))
      } else if let Some(r) =
        try_symbolic_complex_rounding(&args[0], integer_part_ast)
      {
        Ok(r)
      } else {
        Ok(unevaluated("IntegerPart", args))
      }
    }
  }
}

/// Whether the rational with integer numerator and denominator `rargs`
/// (at least one of them a `BigInteger`) is negative; `None` when they are
/// not such integers.
fn big_rational_is_negative(rargs: &[Expr]) -> Option<bool> {
  let sign = |e: &Expr| match e {
    Expr::Integer(n) => Some(n.signum()),
    Expr::BigInteger(n) => Some(match n.sign() {
      num_bigint::Sign::Minus => -1,
      num_bigint::Sign::NoSign => 0,
      num_bigint::Sign::Plus => 1,
    }),
    _ => None,
  };
  if !rargs.iter().any(|e| matches!(e, Expr::BigInteger(_))) {
    return None;
  }
  let (n, d) = (sign(&rargs[0])?, sign(&rargs[1])?);
  (d != 0).then_some(n * d < 0)
}

/// Compute FractionalPart of a rational `n/d` (assumes positive `d`),
/// truncating toward zero — matches Wolfram's `FractionalPart`.
/// Returns (num, den) with |num| < den.
fn rational_fractional_part(n: i128, d: i128) -> (i128, i128) {
  let d = d.abs().max(1);
  // Truncate n/d toward zero.
  let trunc = n / d;
  let frac = n - trunc * d;
  (frac, d)
}

/// FractionalPart[x] - Fractional part: x - IntegerPart[x]
pub fn fractional_part_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "FractionalPart expects exactly 1 argument".into(),
    ));
  }
  if let Some(r) = crate::functions::interval_ast::map_monotonic_interval(
    "FractionalPart",
    &args[0],
  ) {
    return Ok(r);
  }
  // FractionalPart of an integer-valued expression is 0. IntegerPart, Floor,
  // Ceiling, and Round always return integers, so the fractional part of any
  // of them vanishes (a bare symbol could be non-integer and stays symbolic).
  if let Expr::FunctionCall { name, args: inner } = &args[0]
    && inner.len() == 1
    && matches!(name.as_str(), "IntegerPart" | "Floor" | "Ceiling" | "Round")
  {
    return Ok(Expr::Integer(0));
  }
  // FractionalPart of an infinite quantity is the full unit interval in the
  // corresponding direction (wolframscript): Infinity -> Interval[{0, 1}],
  // -Infinity -> Interval[{-1, 0}], ComplexInfinity -> Interval[{0, 1}].
  {
    let unit_interval = |lo: i128, hi: i128| {
      call1(
        "Interval",
        Expr::List(vec![Expr::Integer(lo), Expr::Integer(hi)].into()),
      )
    };
    if matches!(&args[0], Expr::Identifier(s) if s == "Infinity" || s == "ComplexInfinity")
    {
      return Ok(unit_interval(0, 1));
    }
    if is_neg_infinity(&args[0]) {
      return Ok(unit_interval(-1, 0));
    }
  }
  // FractionalPart[Indeterminate] -> Indeterminate.
  if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  // Exact complex rational: apply FractionalPart to real and imag parts
  // separately (FractionalPart truncates toward zero).
  if let Some(((rn, rd), (in_, id))) = try_extract_complex_exact(&args[0])
    && in_ != 0
  {
    let re_frac = rational_fractional_part(rn, rd);
    let im_frac = rational_fractional_part(in_, id);
    let build = |n: i128, d: i128| -> Expr {
      if n == 0 {
        Expr::Integer(0)
      } else {
        make_rational(n, d)
      }
    };
    return build_complex_result(
      build(re_frac.0, re_frac.1),
      build(im_frac.0, im_frac.1),
    );
  }
  // Inexact complex: FractionalPart[a + b I] = FractionalPart[a] +
  // FractionalPart[b] I with Real components. Forming a complex from a Real
  // promotes both parts to Real (Complex[2., 2.5]), so even an integer-valued
  // component yields `0.` here — matching wolframscript.
  // An arbitrary-precision complex number takes the fractional part of
  // each part at its own precision (`FractionalPart[2.`50 I]` is
  // `0``49.7*I`).
  if !crate::functions::math_ast::jacobi::contains_machine_real(&args[0])
    && contains_inexact_real(&args[0])
    && crate::functions::predicate_ast::is_complex_number(&args[0])
    && let Some((re, im)) =
      crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
        &args[0],
      )
    && !matches!(im, Expr::Integer(0))
  {
    let re = fractional_part_ast(std::slice::from_ref(&re))?;
    let im = fractional_part_ast(std::slice::from_ref(&im))?;
    return crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[
        re,
        crate::evaluator::evaluate_function_call_ast(
          "Times",
          &[im, Expr::Identifier("I".to_string())],
        )?,
      ],
    );
  }
  if contains_inexact_real(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && (im != 0.0
      || crate::functions::predicate_ast::is_complex_number(&args[0]))
  {
    return build_complex_result(
      Expr::Real(re - re.trunc()),
      Expr::Real(im - im.trunc()),
    );
  }
  match &args[0] {
    Expr::Integer(_) => Ok(Expr::Integer(0)),
    // Preserve Real type: FractionalPart[3.0] = 0. (not 0)
    Expr::Real(f) => Ok(Expr::Real(*f - f.trunc())),
    // x - IntegerPart[x] in arbitrary-precision arithmetic, which also
    // tracks the digits the subtraction cancels.
    Expr::BigFloat(..) => {
      let int_part = integer_part_ast(std::slice::from_ref(&args[0]))?;
      crate::evaluator::evaluate_function_call_ast(
        "Plus",
        &[
          args[0].clone(),
          crate::evaluator::evaluate_function_call_ast(
            "Times",
            &[Expr::Integer(-1), int_part],
          )?,
        ],
      )
    }
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&rargs[0], &rargs[1])
        && *d != 0
      {
        let int_part = n / d;
        let frac_n = n - int_part * d;
        if frac_n == 0 {
          return Ok(Expr::Integer(0));
        }
        return Ok(make_rational(frac_n, *d));
      }
      // Beyond i128: x - IntegerPart[x] in exact big-integer arithmetic.
      if big_rational_is_negative(rargs).is_some() {
        let int_part = integer_part_ast(std::slice::from_ref(&args[0]))?;
        return crate::evaluator::evaluate_function_call_ast(
          "Plus",
          &[
            args[0].clone(),
            crate::evaluator::evaluate_function_call_ast(
              "Times",
              &[Expr::Integer(-1), int_part],
            )?,
          ],
        );
      }
      Ok(unevaluated("FractionalPart", args))
    }
    _ => {
      // For symbolic expressions that contain no Real/BigFloat literal but
      // can still be evaluated to a real f64 (e.g. Pi, E, Pi^20, Pi+E),
      // return the exact symbolic form `x - Floor[x]` to match wolframscript
      // (FractionalPart[Pi^20] -> -8769956796 + Pi^20).
      fn has_inexact(e: &Expr) -> bool {
        match e {
          Expr::Real(_) | Expr::BigFloat(_, _) => true,
          Expr::BinaryOp { left, right, .. } => {
            has_inexact(left) || has_inexact(right)
          }
          Expr::UnaryOp { operand, .. } => has_inexact(operand),
          Expr::FunctionCall { args, .. } | Expr::List(args) => {
            args.iter().any(has_inexact)
          }
          _ => false,
        }
      }
      if !has_inexact(&args[0])
        && let Ok(floor_val) = floor_ast(&[args[0].clone()])
      {
        // IntegerPart truncates toward zero: Floor for x >= 0, Ceiling
        // for x < 0 (FractionalPart[81*(Pi - 29/2)] = 920 + 81*(-29/2 + Pi),
        // not 921 + ...).
        let x_negative = match &floor_val {
          Expr::Integer(n) => *n < 0,
          Expr::BigInteger(b) => b.sign() == Sign::Minus,
          _ => false,
        };
        let int_val = if x_negative {
          ceiling_ast(&[args[0].clone()]).unwrap_or(floor_val)
        } else {
          floor_val
        };
        if let Expr::Integer(n) = &int_val {
          if *n == 0 {
            return Ok(args[0].clone());
          }
          return crate::evaluator::evaluate_function_call_ast(
            "Plus",
            &[args[0].clone(), Expr::Integer(-*n)],
          );
        }
        if let Expr::BigInteger(_) = &int_val {
          return crate::evaluator::evaluate_function_call_ast(
            "Plus",
            &[args[0].clone(), neg(int_val)],
          );
        }
      }
      if let Some(f) = try_eval_to_f64(&args[0]) {
        let frac = f - f.trunc();
        if frac == 0.0 {
          Ok(Expr::Integer(0))
        } else {
          Ok(Expr::Real(frac))
        }
      } else {
        Ok(unevaluated("FractionalPart", args))
      }
    }
  }
}

// ─── MixedFractionParts ────────────────────────────────────────────

pub fn mixed_fraction_parts_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "MixedFractionParts expects exactly 1 argument".into(),
    ));
  }
  // Only a number splits into its parts.
  if !crate::functions::predicate_ast::is_numeric_q(&args[0]) {
    return Ok(unevaluated("MixedFractionParts", args));
  }
  let int_part = integer_part_ast(args)?;
  let frac_part = fractional_part_ast(args)?;
  Ok(Expr::List(vec![int_part, frac_part].into()))
}

// ─── Chop ──────────────────────────────────────────────────────────

/// Chop[x] or Chop[x, delta] - Replaces approximate real numbers close to zero by exact 0
pub fn chop_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Chop expects 1 or 2 arguments".into(),
    ));
  }
  let tolerance = if args.len() == 2 {
    let is_infinity = |e: &Expr| {
      matches!(e, Expr::Identifier(i) if i == "Infinity")
        || matches!(e, Expr::FunctionCall { name, args }
          if name == "DirectedInfinity" && matches!(args.as_slice(), [Expr::Integer(1)]))
    };
    match try_eval_to_f64(&args[1]) {
      Some(t) if t >= 0.0 => t,
      _ if is_infinity(&args[1]) => f64::INFINITY,
      // Anything but a non-negative number (or Infinity) is no tolerance.
      _ => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "Chop::tolnn: Tolerance specification ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(
            " must be a non-negative number.".to_string(),
          ),
        ]));
        return Ok(unevaluated("Chop", args));
      }
    }
  } else {
    1e-10 // Default tolerance
  };

  chop_expr(&args[0], tolerance)
}

fn chop_expr(expr: &Expr, tolerance: f64) -> Result<Expr, InterpreterError> {
  Ok(chop_changed(expr, tolerance)?.unwrap_or_else(|| expr.clone()))
}

/// `chop_expr`, returning `None` when nothing in `expr` is chopped, so an
/// untouched subterm (a large array of complex numbers, say) is neither
/// rebuilt nor evaluated again.
fn chop_changed(
  expr: &Expr,
  tolerance: f64,
) -> Result<Option<Expr>, InterpreterError> {
  match expr {
    Expr::Real(f) => Ok((f.abs() < tolerance).then_some(Expr::Integer(0))),
    // An arbitrary-precision number, including the zero `0``30` an exact
    // cancellation leaves.
    Expr::BigFloat(digits, _) => Ok(match digits.parse::<f64>() {
      Ok(f) if f.abs() < tolerance => Some(Expr::Integer(0)),
      _ => None,
    }),
    Expr::List(items) => {
      let mut out: Option<Vec<Expr>> = None;
      for (i, item) in items.iter().enumerate() {
        if let Some(c) = chop_changed(item, tolerance)? {
          out.get_or_insert_with(|| items.iter().take(i).cloned().collect());
          out.as_mut().unwrap().push(c);
        } else if let Some(v) = out.as_mut() {
          v.push(item.clone());
        }
      }
      Ok(out.map(|v| Expr::List(v.into())))
    }
    // Recursively chop into function calls (Plus, Times, Complex, …) and
    // re-evaluate so that chopped subterms like `Complex[0, 0]` collapse
    // to 0 and additive identities are simplified.
    Expr::FunctionCall { name, args } => {
      let mut changed = false;
      let mut chopped_args: Vec<Expr> = Vec::with_capacity(args.len());
      for a in args {
        match chop_changed(a, tolerance)? {
          Some(c) => {
            changed = true;
            chopped_args.push(c);
          }
          None => chopped_args.push(a.clone()),
        }
      }
      if !changed {
        return Ok(None);
      }
      crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: name.clone(),
        args: chopped_args.into(),
      })
      .map(Some)
    }
    Expr::BinaryOp { op, left, right } => {
      let (l, r) = (
        chop_changed(left, tolerance)?,
        chop_changed(right, tolerance)?,
      );
      if l.is_none() && r.is_none() {
        return Ok(None);
      }
      crate::evaluator::evaluate_expr_to_expr(&binop(
        *op,
        l.unwrap_or_else(|| left.as_ref().clone()),
        r.unwrap_or_else(|| right.as_ref().clone()),
      ))
      .map(Some)
    }
    Expr::UnaryOp { op, operand } => {
      let Some(new_operand) = chop_changed(operand, tolerance)? else {
        return Ok(None);
      };
      crate::evaluator::evaluate_expr_to_expr(&Expr::UnaryOp {
        op: *op,
        operand: Box::new(new_operand),
      })
      .map(Some)
    }
    // Equations and inequalities: `Chop[x + 1.*^-20 x^2 == 1]` is `x == 1`.
    Expr::Comparison {
      operands,
      operators,
    } => {
      let mut changed = false;
      let mut chopped: Vec<Expr> = Vec::with_capacity(operands.len());
      for o in operands {
        match chop_changed(o, tolerance)? {
          Some(c) => {
            changed = true;
            chopped.push(c);
          }
          None => chopped.push(o.clone()),
        }
      }
      if !changed {
        return Ok(None);
      }
      crate::evaluator::evaluate_expr_to_expr(&Expr::Comparison {
        operands: chopped,
        operators: operators.clone(),
      })
      .map(Some)
    }
    Expr::Rule {
      pattern,
      replacement,
    } => {
      let (l, r) = (
        chop_changed(pattern, tolerance)?,
        chop_changed(replacement, tolerance)?,
      );
      if l.is_none() && r.is_none() {
        return Ok(None);
      }
      Ok(Some(Expr::Rule {
        pattern: Box::new(l.unwrap_or_else(|| pattern.as_ref().clone())),
        replacement: Box::new(
          r.unwrap_or_else(|| replacement.as_ref().clone()),
        ),
      }))
    }
    _ => Ok(None),
  }
}

// ─── CubeRoot ──────────────────────────────────────────────────────

/// CubeRoot[x] — the real-valued cube root, i.e. `Surd[x, 3]`.
///
/// This is *only* a spelling of `Surd[x, 3]`: wolframscript formats
/// `CubeRoot[x]` as `Surd[x, 3]` and the two agree on every input, exact or
/// machine-precision. Keeping a second cube-root path here is what made the
/// two drift apart — it evaluated the inexact case with `f64::cbrt` while
/// `Surd` used `x^(1/n)`, and those disagree in the last bit for ~7% of
/// inputs (`CubeRoot[7.]` gave `1.9129311827723892` where wolframscript and
/// `Surd[7., 3]` give `1.912931182772389`). `cbrt` is also the one place the
/// MSVC libm returned a different last bit from macOS and glibc, which broke
/// `CubeRoot[2.]` on the Windows nightly.
pub fn cube_root_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "CubeRoot expects exactly 1 argument".into(),
    ));
  }
  // Only the non-real case has to be caught before delegating: it is reported
  // and left unevaluated under the head it was called by.
  if let Some(rejected) = reject_non_real_base("CubeRoot", args) {
    return Ok(rejected);
  }
  let root = surd_ast(&[args[0].clone(), Expr::Integer(3)])?;
  // A call that nothing came out of stays under its own name.
  if matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Times")
    && matches!(&root, Expr::FunctionCall { name, args: parts }
      if name == "Surd" && crate::evaluator::expr_equal(&parts[0], &args[0]))
  {
    return Ok(unevaluated("CubeRoot", args));
  }
  Ok(root)
}

// ─── Subdivide ─────────────────────────────────────────────────────

/// `Subdivide::sdmint` for the subdivision count, always the last argument;
/// the call is laid out two-dimensionally (1.5*^300 as 1.5 10^300).
fn subdivide_sdmint(args: &[Expr]) {
  use crate::syntax::MessagePiece;
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!(
      "Subdivide::sdmint: The number of subdivisions given in position {} \
       of ",
      args.len()
    )),
    MessagePiece::Expr(&unevaluated("Subdivide", args)),
    MessagePiece::Text(" should be a positive machine-sized integer.".into()),
  ]));
}

/// Subdivide[n] - subdivide [0,1] into n equal parts
/// Subdivide[xmax, n] - subdivide [0, xmax] into n equal parts
/// Subdivide[xmin, xmax, n] - subdivide [xmin, xmax] into n equal parts
pub fn subdivide_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Subdivide expects 1 to 3 arguments".into(),
    ));
  }

  // Extract (xmin, xmax, n) based on arity
  let (xmin, xmax, n_expr) = match args.len() {
    1 => (Expr::Integer(0), Expr::Integer(1), args[0].clone()),
    2 => (Expr::Integer(0), args[0].clone(), args[1].clone()),
    3 => (args[0].clone(), args[1].clone(), args[2].clone()),
    _ => unreachable!(),
  };

  // The number of subdivisions n (always the last argument) must be a positive
  // machine-sized integer. Wolfram also accepts an integer-valued Real (e.g.
  // 3.0). A concrete number that is not a positive integer triggers the
  // Subdivide::sdmint message and leaves the call unevaluated; a symbolic n is
  // left unevaluated silently.
  let uneval = || unevaluated("Subdivide", args);
  let n_val = match &n_expr {
    Expr::Integer(n) if *n > 0 && i64::try_from(*n).is_ok() => *n,
    Expr::BigInteger(b) => {
      use num_traits::ToPrimitive;
      match b.to_i64() {
        Some(n) if n > 0 => n as i128,
        _ => {
          subdivide_sdmint(args);
          return Ok(uneval());
        }
      }
    }
    Expr::Real(r)
      if r.is_finite()
        && *r > 0.0
        && r.fract() == 0.0
        && *r < i64::MAX as f64 =>
    {
      *r as i128
    }
    // Any other concrete number (a non-positive integer, a non-integral Real,
    // or a Rational) is invalid.
    _ if is_concrete_number(&n_expr)
      || crate::functions::predicate_ast::is_complex_number(&n_expr) =>
    {
      subdivide_sdmint(args);
      return Ok(uneval());
    }
    // Symbolic n: leave unevaluated without a message.
    _ => return Ok(uneval()),
  };

  crate::evaluator::reserve_memory(
    (n_val as u128 + 1) * std::mem::size_of::<Expr>() as u128,
  )?;

  // Fast path: both endpoints are integers
  if let (Expr::Integer(xmin_i), Expr::Integer(xmax_i)) = (&xmin, &xmax) {
    let mut items = Vec::with_capacity(n_val as usize + 1);
    let range = xmax_i - xmin_i;
    for i in 0..=n_val {
      let numer = xmin_i * n_val + i * range;
      items.push(make_rational(numer, n_val));
    }
    return Ok(Expr::List(items.into()));
  }

  // General path: build xmin + i*(xmax - xmin)/n symbolically and evaluate.
  // For vector endpoints, thread element-wise.
  let is_vector =
    matches!(&xmin, Expr::List(_)) || matches!(&xmax, Expr::List(_));
  if is_vector {
    // Both must be lists of the same length
    if let (Expr::List(xmin_items), Expr::List(xmax_items)) = (&xmin, &xmax) {
      if xmin_items.len() != xmax_items.len() {
        return Ok(unevaluated("Subdivide", args));
      }
      let dim = xmin_items.len();
      let mut result_items = Vec::with_capacity(n_val as usize + 1);
      for i in 0..=n_val {
        let mut point = Vec::with_capacity(dim);
        for d in 0..dim {
          // The end points are the given vectors themselves.
          let val = if i == 0 {
            xmin_items[d].clone()
          } else if i == n_val {
            xmax_items[d].clone()
          } else {
            subdivide_scalar_at(&xmin_items[d], &xmax_items[d], i, n_val)?
          };
          point.push(val);
        }
        result_items.push(Expr::List(point.into()));
      }
      return Ok(Expr::List(result_items.into()));
    }
    return Ok(unevaluated("Subdivide", args));
  }

  // Scalar, general (symbolic or float) endpoints
  let mut items = Vec::with_capacity(n_val as usize + 1);
  for i in 0..=n_val {
    items.push(subdivide_scalar_at(&xmin, &xmax, i, n_val)?);
  }
  Ok(Expr::List(items.into()))
}

/// Compute xmin*(n-i)/n + xmax*i/n for a single scalar pair of endpoints.
fn subdivide_scalar_at(
  xmin: &Expr,
  xmax: &Expr,
  i: i128,
  n: i128,
) -> Result<Expr, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr;

  // Machine endpoints: wolframscript's `a (1 - t) + b t` with
  // `t = i (1/n)`, the first product fused — reproducing its last digits
  // (`Subdivide[-7., 0, 21]` has -2.3333333333333335, not …33).
  if (matches!(xmin, Expr::Real(_)) || matches!(xmax, Expr::Real(_)))
    && let (Some(a), Some(b)) = (
      crate::functions::math_ast::try_eval_to_f64(xmin),
      crate::functions::math_ast::try_eval_to_f64(xmax),
    )
  {
    let t = i as f64 * (1.0 / n as f64);
    return Ok(Expr::Real(a.mul_add(1.0 - t, b * t)));
  }

  if i == 0 {
    return Ok(xmin.clone());
  }
  if i == n {
    return Ok(xmax.clone());
  }

  // Build: xmin*(n-i)/n + xmax*i/n  and evaluate
  let coeff_min = make_rational(n - i, n);
  let coeff_max = make_rational(i, n);

  let term_min = times2(coeff_min, xmin.clone());
  let term_max = times2(coeff_max, xmax.clone());
  let result = plus2(term_min, term_max);
  evaluate_expr_to_expr(&result)
}

/// Round a raw step up to the nearest "nice" number m * 10^k with
/// m in {1, 2, 2.5, 5}, returned as an exact (numerator, denominator).
fn nice_step_rational(raw: f64) -> Option<(i128, i128)> {
  if !(raw.is_finite() && raw > 0.0) {
    return None;
  }
  let mut k = raw.log10().floor() as i32;
  // Guard against floating-point error in the exponent.
  while 10f64.powi(k) > raw * (1.0 + 1e-9) {
    k -= 1;
  }
  while 10f64.powi(k + 1) <= raw * (1.0 + 1e-9) {
    k += 1;
  }
  let mantissa = raw / 10f64.powi(k);
  let eps = 1.0 + 1e-9;
  // (num, den) of the nice mantissa, plus an extra power of ten when the
  // mantissa rounds up past 5 into the next decade.
  let (mn, md, extra) = if mantissa <= 1.0 * eps {
    (1i128, 1i128, 0)
  } else if mantissa <= 2.0 * eps {
    (2, 1, 0)
  } else if mantissa <= 2.5 * eps {
    (5, 2, 0)
  } else if mantissa <= 5.0 * eps {
    (5, 1, 0)
  } else {
    (1, 1, 1)
  };
  let k = k + extra;
  let (mut sn, mut sd) = (mn, md);
  if k >= 0 {
    sn = sn.checked_mul(10i128.checked_pow(k as u32)?)?;
  } else {
    sd = sd.checked_mul(10i128.checked_pow((-k) as u32)?)?;
  }
  let (sn, sd) = rat_reduce(sn, sd);
  Some((sn, sd))
}

/// The step for divisions that are shortest in base `base`: the power of
/// `base` nearest (on a log scale) to the raw step.
fn base_power_step(raw: f64, base: i128) -> Option<(i128, i128)> {
  if !(raw.is_finite() && raw > 0.0) || base < 2 {
    return None;
  }
  let k = (raw.ln() / (base as f64).ln()).round() as i32;
  let p = base.checked_pow(k.unsigned_abs())?;
  Some(if k >= 0 { (p, 1) } else { (1, p) })
}

fn rat_to_f64((n, d): (i128, i128)) -> f64 {
  n as f64 / d as f64
}

/// The rational points dividing [min, max] into steps of exact size `step`
/// (a positive rational), with endpoints snapped to the nearest step multiple
/// covering the interval. Returns `None` when the point count is implausibly
/// large (guards against pathological inputs).
fn division_points(
  min: (i128, i128),
  max: (i128, i128),
  step: (i128, i128),
) -> Option<Vec<(i128, i128)>> {
  let (sn, sd) = step;
  // value/step = value_n*sd / (value_d*sn); floor for first, ceil for last.
  let first = (min.0 * sd).div_euclid(min.1 * sn);
  let last = -((-(max.0 * sd)).div_euclid(max.1 * sn));
  if last < first || (last - first) > 100_000 {
    return None;
  }
  let mut pts = Vec::with_capacity((last - first + 1) as usize);
  for i in first..=last {
    pts.push(rat_reduce(i * sn, sd));
  }
  Some(pts)
}

/// Round a positive rational to the nearest integer (half to even) with a
/// minimum of 1 — used to pick how many `dx` units make up a division step.
fn round_half_even_min1((n, d): (i128, i128)) -> i128 {
  let f = n.div_euclid(d);
  let r = n - f * d; // 0 <= r < d
  let twice = 2 * r;
  let m = if twice < d {
    f
  } else if twice > d {
    f + 1
  } else if f % 2 == 0 {
    f
  } else {
    f + 1
  };
  m.max(1)
}

/// The nice division step for `n` parts of [min, max]. With `dx = Some(..)`,
/// the step is constrained to an integer multiple of `dx` (the 3-element
/// {xmin, xmax, dx} range form): the raw step is measured in `dx` units,
/// rounded to a nice count of units, and scaled back.
fn find_divisions_step(
  min: (i128, i128),
  max: (i128, i128),
  n: i128,
  dx: Option<(i128, i128)>,
  base: i128,
) -> Option<(i128, i128)> {
  let raw = (rat_to_f64(max) - rat_to_f64(min)) / n as f64;
  match dx {
    None if base != 10 => base_power_step(raw, base),
    None => nice_step_rational(raw),
    Some((dn, dd)) => {
      let units = raw * dd as f64 / dn as f64;
      let nice = nice_step_rational(units)?;
      let m = round_half_even_min1(nice);
      Some(rat_reduce(m * dn, dd))
    }
  }
}

/// The nested FindDivisions[{xmin, xmax}, {n1, n2, ...}] output: a list with
/// one level per count. Level 0 is the flat major grid; each deeper level
/// subdivides the intervals of the level above, grouped by parent interval.
fn nested_divisions(
  min: (i128, i128),
  max: (i128, i128),
  counts: &[i128],
) -> Option<Vec<Expr>> {
  let step = find_divisions_step(min, max, counts[0], None, 10)?;
  let major = division_points(min, max, step)?;
  let mut levels = vec![Expr::List(
    major.iter().map(|&(n, d)| make_rational(n, d)).collect(),
  )];
  if counts.len() == 1 {
    return Some(levels);
  }
  // Recursively subdivide each consecutive major interval with the remaining
  // counts, then merge the per-interval results level by level.
  let mut sub_results = Vec::with_capacity(major.len().saturating_sub(1));
  for w in major.windows(2) {
    sub_results.push(nested_divisions(w[0], w[1], &counts[1..])?);
  }
  for level in 0..(counts.len() - 1) {
    let merged: Vec<Expr> =
      sub_results.iter().map(|sr| sr[level].clone()).collect();
    levels.push(Expr::List(merged.into()));
  }
  Some(levels)
}

/// FindDivisions[{xmin, xmax}, n] — about n "nice" numbers dividing the interval
/// into equally spaced parts, using step sizes of the form {1,2,2.5,5}*10^k.
/// Also supports FindDivisions[{xmin, xmax, dx}, n] (steps constrained to
/// multiples of dx) and FindDivisions[{xmin, xmax}, {n1, n2, ...}] (recursive
/// nested subdivision). Division endpoints may fall just outside [xmin, xmax].
/// Non-numeric endpoints stay unevaluated.
pub fn find_divisions_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("FindDivisions", args));
  if args.len() != 2 && args.len() != 3 {
    return unevaluated();
  }
  // A range that is no list, or a count that is neither a number nor a
  // list, is rejected (naming the call with its base).
  // So is a count below 1 or a range whose ends are not numbers.
  if !matches!(&args[0], Expr::List(_))
    || !matches!(&args[1], Expr::Integer(_) | Expr::List(_))
    || matches!(&args[1], Expr::Integer(n) if *n < 1)
    || matches!(&args[0], Expr::List(ends)
    if ends.iter().any(|e| {
      !crate::functions::predicate_ast::is_numeric_q(e)
        || crate::functions::predicate_ast::is_complex_number(e)
    }))
  {
    if let Expr::List(ends) = &args[0]
      && let Some(complex) = ends
        .iter()
        .find(|e| crate::functions::predicate_ast::is_complex_number(e))
    {
      for comparison in ["Less", "LessEqual"] {
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "{comparison}::nord: Invalid comparison with {{}} attempted."
          ),
          &[complex],
        ));
      }
    }
    let mut shown = args.to_vec();
    if shown.len() == 2 {
      shown.push(Expr::Integer(10));
    }
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FindDivisions::fdargs: The arguments in ",
      &crate::helpers::unevaluated("FindDivisions", &shown),
      " are not supported.",
    ));
    return unevaluated();
  }
  // FindDivisions[range, n, k]: numbers shortest in base k.
  let base = match args.get(2) {
    None => 10,
    Some(Expr::Integer(k)) if *k >= 2 => *k,
    Some(_) => return unevaluated(),
  };
  let range = match &args[0] {
    Expr::List(items) if items.len() == 2 || items.len() == 3 => items,
    _ => return unevaluated(),
  };
  // Machine-real endpoints give the same exact divisions as the rationals
  // they stand for: `FindDivisions[{0.3, 17.2}, 6]` is `{0, 5, 10, 15, 20}`.
  let endpoint = |e: &Expr| {
    expr_to_rational(e).or_else(|| match e {
      Expr::Real(x) if x.is_finite() && x.abs() < 1e20 => {
        Some(((x * 1e12).round() as i128, 1_000_000_000_000))
      }
      // So do the ends given as other quantities, such as Pi.
      other => try_eval_to_f64(other)
        .filter(|x| x.is_finite() && x.abs() < 1e20)
        .map(|x| ((x * 1e12).round() as i128, 1_000_000_000_000)),
    })
  };
  let (Some(min), Some(max)) = (endpoint(&range[0]), endpoint(&range[1]))
  else {
    return unevaluated();
  };
  let (min, max) = (rat_reduce(min.0, min.1), rat_reduce(max.0, max.1));
  // The ends may come in either order, and a single point is its own division.
  if min == max {
    return Ok(Expr::List(vec![range[0].clone()].into()));
  }
  if rat_to_f64(min) > rat_to_f64(max) {
    let mut swapped = args.to_vec();
    let mut ends = range.to_vec();
    ends.swap(0, 1);
    swapped[0] = Expr::List(ends.into());
    return find_divisions_ast(&swapped);
  }

  // A symbolic spacing unit such as Pi: the divisions are integer multiples
  // of it, chosen in units of dx.
  if range.len() == 3
    && expr_to_rational(&range[2]).is_none()
    && let Expr::Integer(n) = &args[1]
    && *n > 0
    && base == 10
    && let Some(d) = try_eval_to_f64(&range[2])
    && d > 0.0
  {
    let (lo, hi) = (rat_to_f64(min) / d, rat_to_f64(max) / d);
    let Some(nice) = nice_step_rational((hi - lo) / *n as f64) else {
      return unevaluated();
    };
    let m = round_half_even_min1(nice) as f64;
    let (first, last) = ((lo / m).floor() as i128, (hi / m).ceil() as i128);
    if last < first || last - first > 100_000 {
      return unevaluated();
    }
    let m = m as i128;
    return (first..=last)
      .map(|i| {
        crate::evaluator::evaluate_expr_to_expr(&crate::helpers::times(vec![
          Expr::Integer(i * m),
          range[2].clone(),
        ]))
      })
      .collect::<Result<Vec<_>, _>>()
      .map(|pts| Expr::List(pts.into()));
  }

  // Optional spacing unit dx (the 3-element range form). Must be positive.
  let dx = if range.len() == 3 {
    match expr_to_rational(&range[2]) {
      Some(d) if d.0 > 0 => Some(rat_reduce(d.0, d.1)),
      _ => return unevaluated(),
    }
  } else {
    None
  };

  match &args[1] {
    Expr::Integer(n) if *n > 0 => {
      let Some(step) = find_divisions_step(min, max, *n, dx, base) else {
        return unevaluated();
      };
      let Some(pts) = division_points(min, max, step) else {
        return unevaluated();
      };
      Ok(Expr::List(
        pts.iter().map(|&(n, d)| make_rational(n, d)).collect(),
      ))
    }
    // Nested subdivision counts {n1, n2, ...}. The dx spacing constraint is not
    // combined with nested counts (leave that form unevaluated).
    Expr::List(counts) if dx.is_none() && base == 10 && !counts.is_empty() => {
      let mut ns = Vec::with_capacity(counts.len());
      for c in counts {
        match c {
          Expr::Integer(n) if *n > 0 => ns.push(*n),
          _ => return unevaluated(),
        }
      }
      match nested_divisions(min, max, &ns) {
        Some(levels) => Ok(Expr::List(levels.into())),
        None => unevaluated(),
      }
    }
    _ => unevaluated(),
  }
}

/// Ramp[x] - returns max(0, x)
/// Ramp[list] - maps over lists
pub fn ramp_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Ramp expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::Integer(n) => Ok(Expr::Integer((*n).max(0))),
    Expr::Real(f) => Ok(if *f > 0.0 {
      Expr::Real(*f)
    } else {
      Expr::Real(0.0)
    }),
    Expr::List(items) => {
      let results: Result<Vec<Expr>, InterpreterError> = items
        .iter()
        .map(|x| ramp_ast(std::slice::from_ref(x)))
        .collect();
      Ok(Expr::List(results?.into()))
    }
    // Exact rationals and real-valued symbolic numerics (Pi, Sqrt[2], E - 3,
    // …): Ramp[x] = x for x >= 0, else 0. The exact input is preserved; a
    // negative value yields the integer 0 (the Real case is handled above).
    other => match try_eval_to_f64(other) {
      Some(v) if v >= 0.0 => Ok(other.clone()),
      Some(_) => Ok(Expr::Integer(0)),
      None => Ok(unevaluated("Ramp", args)),
    },
  }
}

/// KroneckerDelta[args...] - returns 1 if all arguments are equal, 0 otherwise
/// KroneckerDelta[n] - returns 1 if n==0, 0 if n!=0 (equivalent to KroneckerDelta[n, 0])
pub fn kronecker_delta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(Expr::Integer(1));
  }

  // Single argument: KroneckerDelta[n] is 1 if n==0, 0 otherwise
  if args.len() == 1 {
    return match &args[0] {
      Expr::Integer(n) => Ok(Expr::Integer(i128::from(*n == 0))),
      Expr::Real(f) => Ok(Expr::Integer(i128::from(*f == 0.0))),
      // Any other numeric quantity (I, Pi, Sqrt[2], 1 + I, …) is decided
      // by its magnitude.
      x => {
        let numeric = crate::evaluator::evaluate_function_call_ast(
          "NumericQ",
          std::slice::from_ref(x),
        )?;
        if matches!(numeric, Expr::Identifier(ref t) if t == "True") {
          let abs = crate::evaluator::evaluate_function_call_ast(
            "Abs",
            std::slice::from_ref(x),
          )?;
          if let Some(m) = try_eval_to_f64(&abs) {
            return Ok(Expr::Integer(i128::from(m == 0.0)));
          }
        }
        // An even function: of `n - 2` and `2 - n` it takes the latter.
        if let Some(negated) = turned_around(x) {
          return Ok(call1("KroneckerDelta", negated));
        }
        Ok(unevaluated("KroneckerDelta", args))
      }
    };
  }

  // Multi argument: 0 as soon as two arguments are certainly unequal, 1
  // when all are certainly equal, unevaluated otherwise. Beyond identical
  // and machine-comparable arguments, `Equal` decides:
  // `KroneckerDelta[1, Infinity]` is 0, `KroneckerDelta[1 + I, 1 - I]` is
  // 0, but `ComplexInfinity == ComplexInfinity` stays undecided and so
  // does `KroneckerDelta[ComplexInfinity, ComplexInfinity]`.
  let mut has_symbolic = false;
  let first_str = expr_to_string(&args[0]);
  let is_complex_infinity =
    |e: &Expr| matches!(e, Expr::Identifier(n) if n == "ComplexInfinity");
  for arg in &args[1..] {
    if expr_to_string(arg) == first_str && !is_complex_infinity(arg) {
      continue;
    }
    // Lists are compared as wholes: a differing length or a pair of
    // unequal numeric entries decides KroneckerDelta[{1, 0}, {0, 1}] = 0.
    if kronecker_lists_differ(&args[0], arg) {
      return Ok(Expr::Integer(0));
    }
    if let (Some(a), Some(b)) =
      (try_eval_to_f64(&args[0]), try_eval_to_f64(arg))
    {
      if a != b {
        return Ok(Expr::Integer(0));
      }
      continue;
    }
    let equal = crate::evaluator::evaluate_function_call_ast(
      "Equal",
      &[args[0].clone(), arg.clone()],
    )?;
    match &equal {
      Expr::Identifier(t) if t == "False" => return Ok(Expr::Integer(0)),
      Expr::Identifier(t) if t == "True" => {}
      _ => has_symbolic = true,
    }
  }
  if has_symbolic {
    Ok(unevaluated("KroneckerDelta", args))
  } else {
    Ok(Expr::Integer(1))
  }
}

/// Whether two lists are certainly different: their lengths differ, or some
/// pair of corresponding entries are unequal numbers (or differing lists).
fn kronecker_lists_differ(a: &Expr, b: &Expr) -> bool {
  match (a, b) {
    (Expr::List(xs), Expr::List(ys)) => {
      xs.len() != ys.len()
        || xs.iter().zip(ys.iter()).any(|(x, y)| match (x, y) {
          (Expr::List(_), _) | (_, Expr::List(_)) => {
            kronecker_lists_differ(x, y)
          }
          _ => matches!(
            (try_eval_to_f64(x), try_eval_to_f64(y)),
            (Some(p), Some(q)) if p != q
          ),
        })
    }
    // (A list and a number are not compared.)
    _ => false,
  }
}

/// DiscreteDelta[n1, n2, ...] - returns 1 if all ni are 0, 0 otherwise
/// DiscreteDelta[] - returns 1
pub fn discrete_delta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Ok(Expr::Integer(1));
  }
  let mut has_symbolic = false;
  for arg in args {
    match arg {
      Expr::Integer(n) => {
        if *n != 0 {
          return Ok(Expr::Integer(0));
        }
      }
      Expr::Real(f) => {
        if *f != 0.0 {
          return Ok(Expr::Integer(0));
        }
      }
      // Any other nonzero number: `DiscreteDelta[E]`, `DiscreteDelta[1/2]`.
      other
        if crate::functions::predicate_ast::is_numeric_q(other)
          && crate::functions::math_ast::try_eval_to_f64(other)
            .is_some_and(|v| v != 0.0) =>
      {
        return Ok(Expr::Integer(0));
      }
      _ => {
        has_symbolic = true;
      }
    }
  }
  if has_symbolic {
    // The zeros among them are dropped: `DiscreteDelta[0, x]` is
    // `DiscreteDelta[x]`.
    let rest: Vec<Expr> = args
      .iter()
      .filter(|a| !matches!(a, Expr::Integer(0)))
      .filter(|a| !matches!(a, Expr::Real(f) if *f == 0.0))
      .cloned()
      .collect();
    Ok(unevaluated("DiscreteDelta", &rest))
  } else {
    Ok(Expr::Integer(1))
  }
}

/// UnitStep[x] - returns 0 for x < 0, 1 for x >= 0
/// UnitStep[x1, x2, ...] - returns 1 if all xi >= 0, 0 if any xi < 0
/// UnitStep[list] - maps over lists (single arg only)
pub fn unit_step_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "UnitStep expects at least 1 argument".into(),
    ));
  }

  // Multi-arg: UnitStep[x1, x2, ...] = product of UnitStep[xi]; it is 0 if any
  // xi < 0 and 1 if all are >= 0. Arguments known to be >= 0 are dropped, and
  // the remaining symbolic arguments are deduplicated and sorted, matching
  // wolframscript (UnitStep[1/2, x] -> UnitStep[x], UnitStep[b, a] ->
  // UnitStep[a, b]).
  if args.len() > 1 {
    let mut remaining: Vec<Expr> = Vec::new();
    for arg in args {
      match try_eval_to_f64(arg) {
        Some(v) if v < 0.0 => return Ok(Expr::Integer(0)),
        Some(_) => {} // >= 0: contributes 1, drop it
        None => {
          let s = expr_to_string(arg);
          if !remaining.iter().any(|e| expr_to_string(e) == s) {
            remaining.push(arg.clone());
          }
        }
      }
    }
    if remaining.is_empty() {
      return Ok(Expr::Integer(1));
    }
    crate::functions::list_helpers_ast::stable_sort_by(
      &mut remaining,
      crate::functions::list_helpers_ast::canonical_cmp,
    );
    return Ok(call("UnitStep", remaining));
  }

  // Single arg
  match &args[0] {
    Expr::Integer(n) => Ok(Expr::Integer(i128::from(*n >= 0))),
    Expr::Real(f) => Ok(Expr::Integer(i128::from(*f >= 0.0))),
    Expr::Constant(c) => match c.as_str() {
      "Pi" | "E" | "Degree" => Ok(Expr::Integer(1)),
      _ => Ok(unevaluated("UnitStep", args)),
    },
    Expr::Identifier(name) if name == "Infinity" => Ok(Expr::Integer(1)),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => match operand.as_ref() {
      Expr::Constant(c) if matches!(c.as_str(), "Pi" | "E" | "Degree") => {
        Ok(Expr::Integer(0))
      }
      Expr::Identifier(name) if name == "Infinity" => Ok(Expr::Integer(0)),
      _ => Ok(unevaluated("UnitStep", args)),
    },
    // Times[-1, x] pattern (e.g. -Pi parses as Times[-1, Pi])
    Expr::FunctionCall { name, args: fargs }
      if name == "Times"
        && fargs.len() == 2
        && matches!(fargs[0], Expr::Integer(-1)) =>
    {
      match &fargs[1] {
        Expr::Constant(c) if matches!(c.as_str(), "Pi" | "E" | "Degree") => {
          Ok(Expr::Integer(0))
        }
        Expr::Identifier(n) if n == "Infinity" => Ok(Expr::Integer(0)),
        _ => Ok(unevaluated("UnitStep", args)),
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(-1)) => match right.as_ref() {
      Expr::Constant(c) if matches!(c.as_str(), "Pi" | "E" | "Degree") => {
        Ok(Expr::Integer(0))
      }
      Expr::Identifier(n) if n == "Infinity" => Ok(Expr::Integer(0)),
      _ => Ok(unevaluated("UnitStep", args)),
    },
    Expr::List(items) => {
      let results: Result<Vec<Expr>, InterpreterError> = items
        .iter()
        .map(|x| unit_step_ast(std::slice::from_ref(x)))
        .collect();
      Ok(Expr::List(results?.into()))
    }
    // Exact rationals and real-valued symbolic numerics (Sqrt[2] - 2, …):
    // UnitStep[x] = 1 for x >= 0, else 0.
    other => match crate::quietly(|| numeric_real_sign(other)) {
      Some(NumericSign::Known(..0)) => Ok(Expr::Integer(0)),
      Some(_) => Ok(Expr::Integer(1)),
      None => match try_eval_to_f64(other) {
        Some(v) => Ok(Expr::Integer(i128::from(v >= 0.0))),
        None => Ok(unevaluated("UnitStep", args)),
      },
    },
  }
}

pub fn heaviside_theta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "HeavisideTheta expects at least 1 argument".into(),
    ));
  }

  // Multi-arg: HeavisideTheta[x1, x2, ...] = product, 0 if any xi < 0
  if args.len() > 1 {
    let mut has_zero = args.iter().any(|a| {
      matches!(a, Expr::Integer(0)) || matches!(a, Expr::Real(x) if *x == 0.0)
    });
    let mut remaining = Vec::new();
    for arg in args {
      match try_eval_to_f64(arg).filter(|_| !has_zero) {
        Some(value) if value < 0.0 => return Ok(Expr::Integer(0)),
        // A positive number contributes 1.
        Some(value) if value > 0.0 => {}
        value => {
          has_zero |= value.is_some();
          if !remaining
            .iter()
            .any(|seen| crate::evaluator::expr_equal(seen, arg))
          {
            remaining.push(arg.clone());
          }
        }
      }
    }
    // If any arg is zero, HeavisideTheta[0] is undefined so the whole
    // expression stays unevaluated with ALL original arguments sorted.
    if has_zero {
      let mut sorted_args = args.to_vec();
      crate::functions::list_helpers_ast::stable_sort_by(
        &mut sorted_args,
        crate::functions::list_helpers_ast::canonical_cmp,
      );
      return Ok(call("HeavisideTheta", sorted_args));
    }
    if remaining.is_empty() {
      return Ok(Expr::Integer(1));
    }
    // Sort remaining args for canonical form
    crate::functions::list_helpers_ast::stable_sort_by(
      &mut remaining,
      crate::functions::list_helpers_ast::canonical_cmp,
    );
    return Ok(call("HeavisideTheta", remaining));
  }

  // Single arg
  match &args[0] {
    Expr::Integer(n) => {
      if *n > 0 {
        Ok(Expr::Integer(1))
      } else if *n < 0 {
        Ok(Expr::Integer(0))
      } else {
        // HeavisideTheta[0] stays symbolic
        Ok(call1("HeavisideTheta", Expr::Integer(0)))
      }
    }
    Expr::Real(f) => {
      if *f > 0.0 {
        Ok(Expr::Integer(1))
      } else if *f < 0.0 {
        Ok(Expr::Integer(0))
      } else {
        Ok(call1("HeavisideTheta", Expr::Real(0.0)))
      }
    }
    Expr::Constant(c) => match c.as_str() {
      "Pi" | "E" | "Degree" => Ok(Expr::Integer(1)),
      _ => Ok(unevaluated("HeavisideTheta", args)),
    },
    Expr::Identifier(name) if name == "Infinity" => Ok(Expr::Integer(1)),
    // Exact rationals and real-valued symbolic numerics (Sqrt[2] - 2, …):
    // HeavisideTheta[x] = 1 for x > 0, 0 for x < 0, and stays unevaluated at 0.
    other => match try_eval_to_f64(other) {
      Some(v) if v > 0.0 => Ok(Expr::Integer(1)),
      Some(v) if v < 0.0 => Ok(Expr::Integer(0)),
      _ => Ok(unevaluated("HeavisideTheta", args)),
    },
  }
}

/// True if `e` is a real-valued constant: a number, a named real constant
/// (Pi, E, EulerGamma, …), a Rational, or a sum/product/power/negation of such.
/// Deliberately excludes bare symbols and non-numeric heads so a symbolic
/// coefficient (`a`) is not mistaken for a constant.
fn is_real_constant(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::Constant(_) => true,
    // Named real constants appear as bare Identifiers inside a product
    // (e.g. the `Pi` in `Times[Pi, x]`), not as Expr::Constant.
    Expr::Identifier(name) => matches!(
      name.as_str(),
      "Pi"
        | "E"
        | "EulerGamma"
        | "GoldenRatio"
        | "Degree"
        | "Catalan"
        | "Glaisher"
        | "Khinchin"
    ),
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Rational" | "Times" | "Plus" | "Power") =>
    {
      args.iter().all(is_real_constant)
    }
    Expr::BinaryOp {
      op:
        BinaryOperator::Times
        | BinaryOperator::Divide
        | BinaryOperator::Power
        | BinaryOperator::Plus
        | BinaryOperator::Minus,
      left,
      right,
    } => is_real_constant(left) && is_real_constant(right),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_real_constant(operand),
    _ => false,
  }
}

/// True if `e` is a sum (`Plus`), where the numeric content lives inside a
/// single additive expression rather than as a top-level product factor.
fn is_additive(e: &Expr) -> bool {
  matches!(
    e,
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    }
  ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
}

/// The DiracDelta scaling law `DiracDelta[c g] = DiracDelta[g] / Abs[c]` for a
/// nonzero real constant factor `c`. Returns `(Abs[c], g)` when `c != 1`, or
/// `None` when there is no such factor (symbolic coefficient, coprime sum, bare
/// symbol). A sum's content (`2 x - 4 = 2 (x - 2)`) is factored out first.
fn dirac_delta_scale(arg: &Expr) -> Option<(Expr, Expr)> {
  // Factor a sum's numeric content so it appears as a product factor.
  let normalized = if is_additive(arg) {
    crate::functions::polynomial_ast::factor_terms_ast(std::slice::from_ref(
      arg,
    ))
    .ok()?
  } else {
    arg.clone()
  };
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(
      &normalized,
    );
  if factors.len() < 2 {
    return None;
  }
  let (consts, rest): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(is_real_constant);
  if consts.is_empty()
    || rest.is_empty()
    || rest
      .iter()
      .any(crate::functions::predicate_ast::is_complex_number)
  {
    return None;
  }
  let c = if consts.len() == 1 {
    consts.into_iter().next().unwrap()
  } else {
    crate::evaluator::evaluate_expr_to_expr(&times(consts)).ok()?
  };
  // `c == 1` leaves the argument unchanged; `c == -1` still normalizes the sign.
  if matches!(&c, Expr::Integer(1)) {
    return None;
  }
  let g = if rest.len() == 1 {
    rest.into_iter().next().unwrap()
  } else {
    times(rest)
  };
  let abs_c = crate::evaluator::evaluate_expr_to_expr(&call1("Abs", c)).ok()?;
  Some((abs_c, g))
}

pub fn dirac_delta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "DiracDelta expects at least 1 argument".into(),
    ));
  }

  // For numeric arguments: 0 for any non-zero value, symbolic at 0
  for arg in args {
    match arg {
      Expr::Integer(n) if *n != 0 => return Ok(Expr::Integer(0)),
      Expr::Real(f) if *f != 0.0 => return Ok(Expr::Integer(0)),
      Expr::Constant(_) => return Ok(Expr::Integer(0)), // Pi, E, etc. are non-zero
      Expr::Identifier(name) if name == "Infinity" => {
        return Ok(Expr::Integer(0));
      }
      _ if try_eval_to_f64(arg).is_some_and(|v| v.abs() > 1e-12) => {
        return Ok(Expr::Integer(0));
      }
      _ => {}
    }
  }

  // Scaling law: DiracDelta[c g] = DiracDelta[g] / Abs[c] (single-argument
  // form). Pulls a nonzero real constant out of the argument, e.g.
  // DiracDelta[2 x] -> DiracDelta[x]/2 and DiracDelta[-x] -> DiracDelta[x].
  // With several arguments each gives its own constant.
  let mut constants = Vec::new();
  let mut reduced = args.to_vec();
  for arg in &mut reduced {
    if let Some((abs_c, g)) = dirac_delta_scale(arg) {
      constants.push(abs_c);
      *arg = g;
    }
  }
  if !constants.is_empty() {
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      unevaluated("DiracDelta", &reduced),
      times(constants),
    ));
  }

  // If all args are zero, or mixed with symbolic, stay symbolic
  Ok(unevaluated("DiracDelta", args))
}

/// UnitBox[x] = 1 for |x| <= 1/2, 0 otherwise
pub fn unit_box_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let x = &args[0];
  match x {
    Expr::Integer(n) => {
      let v = (*n).abs();
      // |n| <= 1/2 only if n == 0
      Ok(Expr::Integer(i128::from(v == 0)))
    }
    Expr::Real(f) => {
      let v = f.abs();
      Ok(Expr::Integer(i128::from(v <= 0.5)))
    }
    Expr::FunctionCall { name, args: fargs }
      if name == "Rational" && fargs.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&fargs[0], &fargs[1])
        && *d != 0
      {
        let abs_val = (*n as f64 / *d as f64).abs();
        return Ok(Expr::Integer(i128::from(abs_val <= 0.5)));
      }
      Ok(unevaluated("UnitBox", args))
    }
    _ => Ok(unevaluated("UnitBox", args)),
  }
}

/// HeavisidePi[x] = 1 for |x| < 1/2, 0 for |x| > 1/2, unevaluated at |x| = 1/2
pub fn heaviside_pi_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let x = &args[0];
  match x {
    Expr::Integer(n) => {
      // |n| < 1/2 only if n == 0
      Ok(Expr::Integer(i128::from(*n == 0)))
    }
    Expr::Real(f) => {
      let v = f.abs();
      if (v - 0.5).abs() < f64::EPSILON {
        // At boundary, return unevaluated
        Ok(unevaluated("HeavisidePi", args))
      } else if v < 0.5 {
        Ok(Expr::Integer(1))
      } else {
        Ok(Expr::Integer(0))
      }
    }
    Expr::FunctionCall { name, args: fargs }
      if name == "Rational" && fargs.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&fargs[0], &fargs[1])
        && *d != 0
      {
        // Compare |n/d| with 1/2: |2*n| vs |d|
        let two_n_abs = (2 * *n).unsigned_abs();
        let d_abs = d.unsigned_abs();
        return if two_n_abs == d_abs {
          // At boundary, return unevaluated
          Ok(unevaluated("HeavisidePi", args))
        } else if two_n_abs < d_abs {
          Ok(Expr::Integer(1))
        } else {
          Ok(Expr::Integer(0))
        };
      }
      Ok(unevaluated("HeavisidePi", args))
    }
    _ => Ok(unevaluated("HeavisidePi", args)),
  }
}

/// UnitTriangle[x] = 1 - |x| for |x| <= 1, 0 otherwise
pub fn unit_triangle_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let x = &args[0];
  match x {
    Expr::Integer(n) => {
      let v = (*n).abs();
      Ok(if v <= 1 {
        Expr::Integer(1 - v)
      } else {
        Expr::Integer(0)
      })
    }
    Expr::Real(f) => {
      let v = f.abs();
      Ok(if v <= 1.0 {
        Expr::Real(1.0 - v)
      } else {
        Expr::Integer(0)
      })
    }
    Expr::FunctionCall { name, args: fargs }
      if name == "Rational" && fargs.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&fargs[0], &fargs[1])
        && *d != 0
      {
        let abs_val = (*n as f64 / *d as f64).abs();
        if abs_val <= 1.0 {
          // 1 - |n/d| = (|d| - |n|) / |d|
          let abs_n = n.abs();
          let abs_d = d.abs();
          let num = abs_d - abs_n;
          if num == 0 {
            return Ok(Expr::Integer(0));
          }
          return Ok(call(
            "Rational",
            vec![Expr::Integer(num), Expr::Integer(abs_d)],
          ));
        }
        return Ok(Expr::Integer(0));
      }
      Ok(unevaluated("UnitTriangle", args))
    }
    _ => Ok(unevaluated("UnitTriangle", args)),
  }
}

/// HeavisideLambda[x] = 1 - |x| for |x| < 1, 0 for |x| >= 1
pub fn heaviside_lambda_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let x = &args[0];
  match x {
    Expr::Integer(n) => {
      let v = (*n).abs();
      Ok(if v < 1 {
        Expr::Integer(1 - v)
      } else {
        Expr::Integer(0)
      })
    }
    Expr::Real(f) => {
      let v = f.abs();
      Ok(if v < 1.0 {
        Expr::Real(1.0 - v)
      } else {
        Expr::Real(0.0)
      })
    }
    Expr::FunctionCall { name, args: fargs }
      if name == "Rational" && fargs.len() == 2 =>
    {
      if let (Expr::Integer(n), Expr::Integer(d)) = (&fargs[0], &fargs[1])
        && *d != 0
      {
        let abs_n = n.abs();
        let abs_d = d.abs();
        // Compare |n/d| with 1: |n| vs |d|
        if abs_n >= abs_d {
          return Ok(Expr::Integer(0));
        }
        // 1 - |n/d| = (|d| - |n|) / |d|
        let num = abs_d - abs_n;
        return Ok(make_rational(num, abs_d));
      }
      Ok(unevaluated("HeavisideLambda", args))
    }
    _ => Ok(unevaluated("HeavisideLambda", args)),
  }
}
