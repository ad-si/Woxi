#[allow(unused_imports)]
use super::*;

/// True if `t` carries the imaginary unit `I` as a direct factor (possibly
/// nested inside Times/negation): `I`, `b I`, `-2 b I`, etc.
fn has_i_factor(t: &Expr) -> bool {
  match t {
    Expr::Identifier(s) if s == "I" => true,
    Expr::UnaryOp { operand, .. } => has_i_factor(operand),
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().any(has_i_factor)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => has_i_factor(left) || has_i_factor(right),
    _ => false,
  }
}

/// Distribute Re/Im (`head` is "Re" or "Im") over a Times or Plus:
///   - Times: pull out provably-real factors, `Re[r q] = r Re[q]`
///     (so `Re[2 a] = 2 Re[a]`).
///   - Plus: split off the terms that carry an explicit `I`,
///     `Re[rest + b I] = Re[rest] - Im[b]` (the non-I terms stay grouped).
///     Returns None when neither simplification applies. The constructed pieces are
///     re-evaluated, so nested `Re[I x]`/`Im[I x]` collapse via the recursion.
fn distribute_re_im(
  head: &str,
  expr: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let apply = |x: Expr| call1(head, x);
  // Times: Re[real_factors * rest] = (real_factors) * Re[rest].
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
    && args.len() >= 2
  {
    let (real_f, other_f): (Vec<Expr>, Vec<Expr>) =
      args.iter().cloned().partition(|a| {
        is_real_valued(a)
          && !matches!(a, Expr::FunctionCall { name, args }
            if name == "Abs"
              && args
                .iter()
                .any(|e| !crate::functions::predicate_ast::is_numeric_q(e)))
      });
    if !real_f.is_empty() && !other_f.is_empty() {
      let real_prod = match times_ast(&real_f) {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
      };
      let other = if other_f.len() == 1 {
        other_f.into_iter().next().unwrap()
      } else {
        times(other_f)
      };
      let combined = times(vec![real_prod, apply(other)]);
      return Some(crate::evaluator::evaluate_expr_to_expr(&combined));
    }
  }
  // Plus: the numeric terms' part is taken on its own, the rest of the sum
  // keeps one head (`Re[x^2 - 1]` is `-1 + Re[x^2]`, `Re[x + y]` stays).
  if let Expr::FunctionCall { name, args } = expr
    && name == "Plus"
    && args.len() >= 2
  {
    let (numeric, rest): (Vec<Expr>, Vec<Expr>) = args
      .iter()
      .cloned()
      .partition(crate::functions::predicate_ast::is_numeric_q);
    if !numeric.is_empty() && !rest.is_empty() {
      let sum = |mut terms: Vec<Expr>| {
        if terms.len() == 1 {
          terms.pop().unwrap()
        } else {
          plus(terms)
        }
      };
      let combined = plus(vec![apply(sum(numeric)), apply(sum(rest))]);
      return Some(crate::evaluator::evaluate_expr_to_expr(&combined));
    }
  }
  // Plus: split out the terms carrying an explicit I.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Plus"
    && args.len() >= 2
    && args.iter().any(has_i_factor)
  {
    let (i_terms, rest): (Vec<Expr>, Vec<Expr>) =
      args.iter().cloned().partition(has_i_factor);
    let mut parts: Vec<Expr> = Vec::new();
    if !rest.is_empty() {
      let rest_expr = if rest.len() == 1 {
        rest.into_iter().next().unwrap()
      } else {
        plus(rest)
      };
      parts.push(apply(rest_expr));
    }
    for it in i_terms {
      parts.push(apply(it));
    }
    let combined = plus(parts);
    return Some(crate::evaluator::evaluate_expr_to_expr(&combined));
  }
  // Plus with a `(-1)^r` term (a root of unity): every term's part
  // separately, when each one resolves.
  if let Expr::FunctionCall { name, args } = expr
    && name == "Plus"
    && args.len() >= 2
    && args.iter().any(|a| {
      minus_one_rational_power(a).is_some()
        || matches!(a, Expr::FunctionCall { name, args }
          if name == "Times" && args.iter().any(|f| minus_one_rational_power(f).is_some()))
    })
  {
    let mut parts: Vec<Expr> = Vec::with_capacity(args.len());
    for a in args {
      let part = match crate::evaluator::evaluate_expr_to_expr(&apply(a.clone())) {
        Ok(p) => p,
        Err(e) => return Some(Err(e)),
      };
      if matches!(&part, Expr::FunctionCall { name, .. } if name == head) {
        return None;
      }
      parts.push(part);
    }
    return Some(crate::evaluator::evaluate_expr_to_expr(&plus(parts)));
  }
  None
}

/// Re[z] - Real part of a complex number (for real numbers, returns the number itself)
/// When the structural extractors can't resolve `Re`/`Im` of a variable-free
/// (numeric) argument such as `E^I`, expand the argument with ComplexExpand
/// (which rewrites `E^I` → `Cos[1] + I Sin[1]`) and retry the extraction. WL
/// auto-evaluates `Re[E^I]` → `Cos[1]` but leaves the symbolic `Re[E^(I x)]`
/// untouched, which is exactly the `NumericQ` boundary. Returns `None` (so the
/// caller falls through to the unevaluated form) when expansion changes nothing,
/// which prevents unbounded re-entry.
fn re_im_via_complex_expand(
  which: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if !crate::functions::predicate_ast::is_numeric_q(arg) {
    return None;
  }
  // Expansion of an opaque numeric function (e.g. `ExpIntegralEi[Log[39]
  // ZetaZero[1]]`) rewrites to an ever-growing `Re[..] + I Im[..]` form;
  // retrying `Re`/`Im` on that result would re-enter here without end. Only
  // one expansion round is allowed per nested call chain.
  thread_local! {
    static EXPANDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
  }
  if EXPANDING.with(|f| f.replace(true)) {
    return None;
  }
  struct Reset;
  impl Drop for Reset {
    fn drop(&mut self) {
      EXPANDING.with(|f| f.set(false));
    }
  }
  let _reset = Reset;
  let expanded = match crate::evaluator::evaluate_function_call_ast(
    "ComplexExpand",
    std::slice::from_ref(arg),
  ) {
    Ok(e) => e,
    Err(e) => return Some(Err(e)),
  };
  use crate::syntax::{ExprForm, format_expr};
  if format_expr(&expanded, ExprForm::Input)
    == format_expr(arg, ExprForm::Input)
  {
    return None;
  }
  let result = if which == "Re" {
    re_ast(&[expanded])
  } else {
    im_ast(&[expanded])
  };
  // `Re[E^(I Pi/10)]` stays when its value would be a sum of radicals.
  let is_exponential = matches!(
    crate::functions::polynomial_ast::extract_base_and_exp(arg).0,
    Expr::Constant(ref c) | Expr::Identifier(ref c) if c == "E"
  );
  if is_exponential
    && !contains_machine_real(arg)
    && let Ok(value) = &result
    && crate::functions::dsolve_tools::mentions_head(value, "Plus")
    && !crate::functions::dsolve_tools::mentions_head(value, "Cos")
    && !crate::functions::dsolve_tools::mentions_head(value, "Sin")
  {
    return None;
  }
  // A retry that is still a stuck `Re[..]`/`Im[..]` gained nothing; keep the
  // original argument rather than the rewritten (e.g. `Log[1521]/2`) one.
  if let Ok(Expr::FunctionCall { name, .. }) = &result
    && name == which
  {
    return None;
  }
  Some(result)
}

/// True if `e` carries an explicit complex marker anywhere: the imaginary
/// unit `I` or a `Complex[a, b]` literal.
fn has_complex_marker(e: &Expr) -> bool {
  match e {
    Expr::Identifier(s) | Expr::Constant(s) => s == "I",
    Expr::FunctionCall { name, args } => {
      name == "Complex" || args.iter().any(has_complex_marker)
    }
    Expr::BinaryOp { left, right, .. } => {
      has_complex_marker(left) || has_complex_marker(right)
    }
    Expr::UnaryOp { operand, .. } => has_complex_marker(operand),
    Expr::List(items) => items.iter().any(has_complex_marker),
    _ => false,
  }
}

/// Real and imaginary parts (`None` for an imaginary part known to be 0) of a
/// variable-free expression whose complex pieces enter only linearly: sums,
/// and products with at most one non-real factor, over real leaves and
/// complex literals. Each node is visited once and its parts are combined
/// with the Plus/Times primitives directly (the leaves are already evaluated),
/// so this stays close to linear in the size of the expression, where
/// expanding the whole argument with ComplexExpand (and its Expand pass)
/// grows exponentially with the nesting of sums of radicals (as in repeated
/// circle inversions). Returns None for any other shape (a product of two
/// complex factors, a complex base under a power, a non-real leaf), leaving
/// those to the general path.
fn linear_re_im_parts(e: &Expr) -> Option<(Expr, Option<Expr>)> {
  // Any other node must be a real value without an explicit complex part.
  fn real_leaf(e: &Expr) -> Option<(Expr, Option<Expr>)> {
    (!has_complex_marker(e) && is_real_valued(e)).then(|| (e.clone(), None))
  }
  fn sum(mut terms: Vec<Expr>) -> Option<Expr> {
    if terms.len() == 1 {
      return terms.pop();
    }
    plus_ast(&terms).ok()
  }
  fn product(mut factors: Vec<Expr>) -> Option<Expr> {
    if factors.len() == 1 {
      return factors.pop();
    }
    times_ast(&factors).ok()
  }
  match e {
    Expr::Identifier(s) | Expr::Constant(s) if s == "I" => {
      Some((Expr::Integer(0), Some(Expr::Integer(1))))
    }
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      Some((args[0].clone(), Some(args[1].clone())))
    }
    Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty() => {
      let mut res = Vec::with_capacity(args.len());
      let mut ims = Vec::new();
      for a in args {
        let (r, i) = linear_re_im_parts(a)?;
        res.push(r);
        ims.extend(i);
      }
      let im = if ims.is_empty() {
        None
      } else {
        Some(sum(ims)?)
      };
      Some((sum(res)?, im))
    }
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      let mut reals = Vec::with_capacity(args.len());
      let mut complex_part: Option<(Expr, Expr)> = None;
      for a in args {
        match linear_re_im_parts(a)? {
          (r, None) => reals.push(r),
          (r, Some(i)) => {
            if complex_part.is_some() {
              return None;
            }
            complex_part = Some((r, i));
          }
        }
      }
      let scale = |x: Expr| {
        let mut factors = reals.clone();
        factors.push(x);
        product(factors)
      };
      Some(match complex_part {
        None => (product(reals)?, None),
        Some((r, i)) => (scale(r)?, Some(scale(i)?)),
      })
    }
    // The operator spellings reduce to the Plus/Times forms above; a complex
    // divisor is not linear.
    Expr::BinaryOp { op, left, right } => {
      let (l, r) = (left.as_ref().clone(), right.as_ref().clone());
      let canonical = match op {
        BinaryOperator::Plus => plus(vec![l, r]),
        BinaryOperator::Minus => {
          plus(vec![l, times(vec![Expr::Integer(-1), r])])
        }
        BinaryOperator::Times => times(vec![l, r]),
        BinaryOperator::Divide if !has_complex_marker(&r) => {
          times(vec![l, pow(r, Expr::Integer(-1))])
        }
        _ => return real_leaf(e),
      };
      linear_re_im_parts(&canonical)
    }
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Minus,
      operand,
    } => linear_re_im_parts(&times(vec![
      Expr::Integer(-1),
      operand.as_ref().clone(),
    ])),
    _ => real_leaf(e),
  }
}

/// Both parts `(Re[z], Im[z])` of an exact variable-free `z` with a complex
/// marker whose complex pieces enter only linearly (see [`linear_re_im_parts`]),
/// from a single pass over `z`.
pub fn linear_re_im(z: &Expr) -> Option<(Expr, Expr)> {
  // Machine-precision arguments are left to the numeric paths.
  if !has_complex_marker(z)
    || contains_machine_real(z)
    || !crate::functions::predicate_ast::is_numeric_q(z)
  {
    return None;
  }
  let (re, im) = linear_re_im_parts(z)?;
  Some((re, im.unwrap_or(Expr::Integer(0))))
}

/// The exponent `r` of `(-1)^r` for a rational `r`: that number is
/// `Cos[r Pi] + I Sin[r Pi]`.
fn minus_one_rational_power(expr: &Expr) -> Option<Expr> {
  let (base, exp) = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return None,
  };
  let is_minus_one = matches!(base, Expr::Integer(-1))
    || matches!(base, Expr::UnaryOp { op: crate::syntax::UnaryOperator::Minus, operand } if matches!(operand.as_ref(), Expr::Integer(1)));
  let rational = matches!(exp, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2);
  (is_minus_one && rational).then(|| exp.clone())
}

/// `Re` (`imaginary == false`) or `Im` of an infinity: the matching part of
/// its direction decides, `0` when that part vanishes and a real infinity
/// of its sign otherwise (`Re[-Infinity]` is `-Infinity`, `Im[I Infinity]`
/// is `Infinity`); ComplexInfinity has no parts (`Indeterminate`). `None`
/// for a finite argument or a direction whose part has no known sign.
fn infinity_part(e: &Expr, imaginary: bool) -> Option<Expr> {
  let direction = crate::functions::math_ast::infinity_direction(e)?;
  let Some(direction) = direction else {
    return Some(Expr::Identifier("Indeterminate".to_string()));
  };
  let part = crate::evaluator::evaluate_function_call_ast(
    if imaginary { "Im" } else { "Re" },
    &[direction],
  )
  .ok()?;
  let value = crate::functions::math_ast::try_eval_to_f64(&part)?;
  Some(if value == 0.0 {
    Expr::Integer(0)
  } else if value > 0.0 {
    Expr::Identifier("Infinity".to_string())
  } else {
    crate::evaluator::evaluate_expr_to_expr(&times2(
      Expr::Integer(-1),
      Expr::Identifier("Infinity".to_string()),
    ))
    .ok()?
  })
}

pub fn re_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Re expects exactly 1 argument".into(),
    ));
  }

  // A number with an uncertainty is real.
  if super::arithmetic::is_around(&args[0]) {
    return Ok(args[0].clone());
  }

  if let Some(part) = infinity_part(&args[0], false) {
    return Ok(part);
  }

  // The zeros of the zeta function lie on the critical line.
  if matches!(&args[0], Expr::FunctionCall { name, args: k }
    if name == "ZetaZero"
      && matches!(&k[..], [Expr::Integer(k)] if *k != 0))
  {
    return Ok(make_rational(1, 2));
  }

  // Re[Conjugate[x]] = Re[x]
  if let Expr::FunctionCall { name, args: ca } = &args[0]
    && name == "Conjugate"
    && ca.len() == 1
  {
    return re_ast(&[ca[0].clone()]);
  }

  if is_real_by_form(&args[0]) {
    return Ok(args[0].clone());
  }

  if let Some(r) = minus_one_rational_power(&args[0]) {
    return crate::evaluator::evaluate_expr_to_expr(&call1(
      "Cos",
      times(vec![r, Expr::Constant("Pi".to_string())]),
    ));
  }

  match &args[0] {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::BigInteger(_)
    | Expr::BigFloat(_, _) => return Ok(args[0].clone()),
    // The imaginary unit also appears as the constant spelling `I`
    // (e.g. in eigenvalue results), not only as Complex[0, 1].
    Expr::Constant(c) if c == "I" => return Ok(Expr::Integer(0)),
    Expr::FunctionCall { name, args: inner }
      if name == "Complex" && inner.len() == 2 =>
    {
      return Ok(inner[0].clone());
    }
    _ => {}
  }

  // Real-valued expressions (Pi, Sqrt[2], Log[2], Pi^2, sums of reals, …) are
  // their own real part. Complex expressions evaluate to None here and fall
  // through to the extraction paths below.
  if is_real_valued(&args[0]) {
    return Ok(args[0].clone());
  }

  // Try exact integer/rational complex extraction: handles a + b*I patterns
  if let Some(((rn, rd), _)) = try_extract_complex_exact(&args[0]) {
    return Ok(make_rational(rn, rd));
  }

  // Preserve BigFloat precision: `Plus[BigFloat, Times[BigFloat, I]]`
  // would otherwise be eaten by the float extractor below and downgraded
  // to a machine-precision Real, losing the precision marker that
  // Accuracy[…] needs.
  if let Some((re, _)) = try_extract_complex_bigfloat(&args[0]) {
    return Ok(re);
  }

  // Handle I * real_expr: Re[I * real] = 0. Run the exact extractors before
  // the float collapse below, so an exact factor like Pi isn't downgraded to a
  // machine Real — e.g. Re[I Pi] must be the exact 0, not 0. (float).
  // A machine pure imaginary is Complex[0., b], so its real part is the
  // machine zero: Re[1.5 I] is 0., as in wolframscript.
  if let Some(real_part) = extract_i_times_real(&args[0]) {
    let _ = real_part; // only need to know it's purely imaginary
    return Ok(if contains_machine_real(&args[0]) {
      Expr::Real(0.0)
    } else {
      Expr::Integer(0)
    });
  }

  // Handle I * expr (symbolic): Re[I * expr] = -Im[expr]
  if let Some(factor) = extract_i_times_any(&args[0]) {
    let im = im_ast(&[factor])?;
    return times_ast(&[Expr::Integer(-1), im]);
  }

  // Float complex extraction: handles 1.5 + 2.5*I patterns. Kept ahead of the
  // Plus-distributing path so a machine-precision summand wins, e.g.
  // Re[1 + 2.3 I] is the machine real 1., not the exact integer 1. Gated on a
  // machine Real so an exact summand like `I Pi` isn't collapsed to a float.
  if contains_machine_real(&args[0])
    && let Some((re, _)) = try_extract_complex_float(&args[0])
  {
    return Ok(Expr::Real(re));
  }

  // Distribute over Times (pull real factors) / Plus (split I terms).
  if let Some(result) = distribute_re_im("Re", &args[0]) {
    return result;
  }

  // A variable-free argument whose complex pieces enter only linearly:
  // split it term by term instead of expanding it as a whole.
  if let Some((re, _)) = linear_re_im(&args[0]) {
    return Ok(re);
  }

  // Variable-free numeric argument (e.g. E^I): expand via ComplexExpand.
  if let Some(result) = re_im_via_complex_expand("Re", &args[0]) {
    return result;
  }

  // Symbolic: return unevaluated
  Ok(unevaluated("Re", args))
}

/// Whether `e` is made of real and imaginary parts, absolute values,
/// arguments and rational numbers alone, by sums, products and integer powers.
fn is_real_by_form(e: &Expr) -> bool {
  if super::numeric_utils::expr_to_rational(e).is_some() {
    return true;
  }
  match e {
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Re" | "Im" | "Abs" | "Arg" => args.len() == 1,
      "Plus" => args.iter().all(is_real_by_form),
      // (Products of several such parts are not seen through.)
      "Times" => {
        args.iter().all(is_real_by_form)
          && args
            .iter()
            .filter(|a| super::numeric_utils::expr_to_rational(a).is_none())
            .count()
            <= 1
      }
      "Power" => {
        args.len() == 2
          && matches!(args[1], Expr::Integer(_))
          && is_real_by_form(&args[0])
      }
      _ => false,
    },
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Power,
      left,
      right,
    } => matches!(right.as_ref(), Expr::Integer(_)) && is_real_by_form(left),
    Expr::BinaryOp {
      op:
        crate::syntax::BinaryOperator::Plus
        | crate::syntax::BinaryOperator::Minus
        | crate::syntax::BinaryOperator::Times
        | crate::syntax::BinaryOperator::Divide,
      left,
      right,
    } => is_real_by_form(left) && is_real_by_form(right),
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Minus,
      operand,
    } => is_real_by_form(operand),
    _ => false,
  }
}

/// Im[z] - Imaginary part of a complex number (for real numbers, returns 0)
pub fn im_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Im expects exactly 1 argument".into(),
    ));
  }

  // A number with an uncertainty is real.
  if super::arithmetic::is_around(&args[0]) {
    return Ok(Expr::Integer(0));
  }

  if let Some(part) = infinity_part(&args[0], true) {
    return Ok(part);
  }

  if let Some((_, im)) = super::elementary::number_and_numeric_call(&args[0])? {
    return crate::evaluator::evaluate_expr_to_expr(&im);
  }

  // Im[Conjugate[x]] = -Im[x]
  if let Expr::FunctionCall { name, args: ca } = &args[0]
    && name == "Conjugate"
    && ca.len() == 1
  {
    let inner = im_ast(&[ca[0].clone()])?;
    return times_ast(&[Expr::Integer(-1), inner]);
  }

  // The parts of other numbers are real.
  if is_real_by_form(&args[0]) {
    return Ok(Expr::Integer(0));
  }

  if let Some(r) = minus_one_rational_power(&args[0]) {
    return crate::evaluator::evaluate_expr_to_expr(&call1(
      "Sin",
      times(vec![r, Expr::Constant("Pi".to_string())]),
    ));
  }

  match &args[0] {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::BigInteger(_)
    | Expr::BigFloat(_, _) => return Ok(Expr::Integer(0)),
    // The imaginary unit also appears as the constant spelling `I`
    // (e.g. in eigenvalue results), not only as Complex[0, 1].
    Expr::Constant(c) if c == "I" => return Ok(Expr::Integer(1)),
    Expr::FunctionCall { name, args: inner }
      if name == "Complex" && inner.len() == 2 =>
    {
      return Ok(inner[1].clone());
    }
    _ => {}
  }

  // Real-valued expressions (Pi, Sqrt[2], Log[2], Pi^2, sums of reals, …) have
  // imaginary part 0. Complex expressions fall through to the extractors.
  if is_real_valued(&args[0]) {
    return Ok(Expr::Integer(0));
  }

  // Try exact integer/rational complex extraction: handles a + b*I patterns
  if let Some((_, (in_, id))) = try_extract_complex_exact(&args[0]) {
    return Ok(make_rational(in_, id));
  }

  // Preserve BigFloat precision (mirrors `re_ast` above): keep the
  // imaginary BigFloat factor rather than collapsing to f64.
  if let Some((_, im)) = try_extract_complex_bigfloat(&args[0]) {
    return Ok(im);
  }

  // Handle I * real_expr: Im[I * real] = real. Run the exact extractors before
  // the float collapse below, otherwise an exact factor like Pi (which the
  // float extractor evaluates numerically) would be downgraded to a machine
  // Real — e.g. Im[I Pi] must be Pi, not 3.14159…
  if let Some(real_part) = extract_i_times_real(&args[0]) {
    return Ok(real_part);
  }

  // Handle I * expr (symbolic): Im[I * expr] = Re[expr]
  if let Some(factor) = extract_i_times_any(&args[0]) {
    return re_ast(&[factor]);
  }

  // Float complex extraction: handles 1.5 + 2.5*I patterns. Kept ahead of the
  // Plus-distributing path so a machine-precision summand wins, e.g.
  // Im[1 + 2.3 I] is the machine real 2.3, not an exact value. Gated on a
  // machine Real so an exact summand like `I Pi` isn't collapsed to a float.
  if contains_machine_real(&args[0])
    && let Some((_, im)) = try_extract_complex_float(&args[0])
  {
    return Ok(Expr::Real(im));
  }

  // Distribute over Times (pull real factors) / Plus (split I terms).
  if let Some(result) = distribute_re_im("Im", &args[0]) {
    return result;
  }

  // A variable-free argument whose complex pieces enter only linearly:
  // split it term by term instead of expanding it as a whole.
  if let Some((_, im)) = linear_re_im(&args[0]) {
    return Ok(im);
  }

  // Variable-free numeric argument (e.g. E^I): expand via ComplexExpand.
  if let Some(result) = re_im_via_complex_expand("Im", &args[0]) {
    return result;
  }

  // Symbolic: return unevaluated
  Ok(unevaluated("Im", args))
}

/// Flatten a product into its leaf factors, descending through nested Times
/// nodes in both the FunctionCall["Times", …] and BinaryOp Times spellings.
/// `5 Pi I/3` parses to a nested Times where `I` is buried, so a single-level
/// scan would miss it.
fn flatten_times_factors(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        flatten_times_factors(a, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      flatten_times_factors(left, out);
      flatten_times_factors(right, out);
    }
    _ => out.push(expr.clone()),
  }
}

/// Split a product into (count of `I` factors, the non-`I` factors), flattening
/// nested Times. Returns None if the expression is not a product.
fn split_i_factors(expr: &Expr) -> Option<(usize, Vec<Expr>)> {
  let is_product = matches!(expr, Expr::FunctionCall { name, .. } if name == "Times")
    || matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      }
    );
  if !is_product {
    return None;
  }
  let mut factors = Vec::new();
  flatten_times_factors(expr, &mut factors);
  let mut i_count = 0;
  let mut other_factors = Vec::new();
  for f in factors {
    if matches!(&f, Expr::Identifier(s) if s == "I") {
      i_count += 1;
    } else {
      other_factors.push(f);
    }
  }
  Some((i_count, other_factors))
}

fn product_of(mut factors: Vec<Expr>) -> Expr {
  if factors.len() == 1 {
    factors.pop().unwrap()
  } else {
    times(factors)
  }
}

/// Extract the real factor from an expression of the form `I * real_expr`.
/// Returns Some(real_expr) if the expression is I times a NumericQ real expression,
/// or None otherwise.
pub fn extract_i_times_real(expr: &Expr) -> Option<Expr> {
  let (i_count, other_factors) = split_i_factors(expr)?;
  // Exactly one I, and all other factors are real-valued
  if i_count == 1
    && !other_factors.is_empty()
    && other_factors.iter().all(is_real_valued)
  {
    return Some(product_of(other_factors));
  }
  None
}

/// Extract the factor from I * expr (any symbolic expression, not just real).
/// Returns Some(expr) if the expression is I times something, None otherwise.
fn extract_i_times_any(expr: &Expr) -> Option<Expr> {
  let (i_count, other_factors) = split_i_factors(expr)?;
  if i_count == 1 && !other_factors.is_empty() {
    return Some(product_of(other_factors));
  }
  None
}

/// Extract `(re, im)` from `Plus[a, Times[b, I]]` or just `Plus[a, I]`,
/// where `a` and `b` are BigFloats (or other expressions). Returns the
/// pieces as `Expr` so BigFloat precision markers survive — unlike
/// `try_extract_complex_float`, which collapses to `f64`.
/// Only matches when the input contains at least one BigFloat to avoid
/// stealing simpler real cases handled elsewhere.
fn try_extract_complex_bigfloat(expr: &Expr) -> Option<(Expr, Expr)> {
  let plus_args: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![*left.clone(), *right.clone()],
    _ => return None,
  };
  if plus_args.len() != 2 {
    return None;
  }
  let split_real_imag = |term: &Expr| -> Option<(Option<Expr>, Option<Expr>)> {
    // Pure real BigFloat
    if matches!(term, Expr::BigFloat(_, _)) {
      return Some((Some(term.clone()), None));
    }
    // Pure imaginary I
    if matches!(term, Expr::Identifier(s) if s == "I") {
      return Some((None, Some(Expr::Integer(1))));
    }
    // Times[..., I, ...]: collect non-I factors; require an I to be present
    let factors: Vec<&Expr> = match term {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().collect()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        // Flatten one level
        let v: Vec<&Expr> = vec![left.as_ref(), right.as_ref()];
        v
      }
      _ => return None,
    };
    let i_count = factors
      .iter()
      .filter(|f| matches!(f, Expr::Identifier(s) if s == "I"))
      .count();
    if i_count != 1 {
      return None;
    }
    let others: Vec<Expr> = factors
      .iter()
      .filter(|f| !matches!(f, Expr::Identifier(s) if s == "I"))
      .map(|f| (*f).clone())
      .collect();
    let im_part = if others.len() == 1 {
      others.into_iter().next().unwrap()
    } else {
      times(others)
    };
    Some((None, Some(im_part)))
  };
  let (a_re, a_im) = split_real_imag(&plus_args[0])?;
  let (b_re, b_im) = split_real_imag(&plus_args[1])?;
  // Exactly one term is real, the other imaginary
  let (re, im) = match (a_re, a_im, b_re, b_im) {
    (Some(r), None, None, Some(i)) => (r, i),
    (None, Some(i), Some(r), None) => (r, i),
    _ => return None,
  };
  let has_bigfloat =
    matches!(&re, Expr::BigFloat(_, _)) || contains_bigfloat(&im);
  if !has_bigfloat {
    return None;
  }
  Some((re, im))
}

fn contains_bigfloat(expr: &Expr) -> bool {
  match expr {
    Expr::BigFloat(_, _) => true,
    Expr::FunctionCall { args, .. } => args.iter().any(contains_bigfloat),
    Expr::BinaryOp { left, right, .. } => {
      contains_bigfloat(left) || contains_bigfloat(right)
    }
    Expr::UnaryOp { operand, .. } => contains_bigfloat(operand),
    _ => false,
  }
}

/// Check if an expression is known to be real-valued (not just known real constants,
/// but also NumericQ expressions that evaluate to real numbers).
pub fn is_real_valued(expr: &Expr) -> bool {
  if is_known_real(expr) {
    return true;
  }
  // Re, Im, Abs, and Arg return a real value for ANY argument, so nesting
  // them simplifies: Re[Re[x]] = Re[x], Im[Abs[x]] = 0, Re[Arg[x]] = Arg[x].
  if let Expr::FunctionCall { name, args } = expr
    && args.len() == 1
    && matches!(name.as_str(), "Re" | "Im" | "Abs" | "Arg")
  {
    return true;
  }
  // NumericQ expressions: check if they evaluate to a real number
  if crate::functions::predicate_ast::is_numeric_q(expr) {
    // Try to evaluate numerically - if it gives a real, it's real-valued
    if let Some(val) = try_eval_to_f64(expr) {
      return val.is_finite() || val.is_nan();
    }
  }
  false
}

/// Helper: check if an expression is a known real value (Integer, Real, or Rational)
fn is_known_real(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_) => true,
    Expr::Constant(c) if c == "Pi" || c == "E" => true,
    Expr::Identifier(s)
      if s == "Pi"
        || s == "E"
        || s == "Infinity"
        || s == "EulerGamma"
        || s == "GoldenRatio"
        || s == "Catalan"
        || s == "Degree"
        || s == "Glaisher"
        || s == "Khinchin" =>
    {
      true
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!((&args[0], &args[1]), (Expr::Integer(_), Expr::Integer(_)))
    }
    _ => false,
  }
}

/// Conjugate a single expression, returning the conjugated form.
/// For known reals, returns the value; for I, returns -I;
/// for Plus/Times/List, distributes; otherwise wraps in Conjugate[...].
/// True iff `expr` contains a machine-precision `Real` leaf. The float complex
/// extractors evaluate exact constants like `Pi`/`E` numerically, so Re/Im/
/// Conjugate must only fall back to them when the expression is genuinely
/// machine-precision — otherwise an exact `I Pi` would collapse to `3.14159…`.
fn contains_machine_real(expr: &Expr) -> bool {
  match expr {
    Expr::Real(_) => true,
    Expr::BinaryOp { left, right, .. } => {
      contains_machine_real(left) || contains_machine_real(right)
    }
    Expr::UnaryOp { operand, .. } => contains_machine_real(operand),
    Expr::FunctionCall { args, .. } => args.iter().any(contains_machine_real),
    Expr::List(items) => items.iter().any(contains_machine_real),
    _ => false,
  }
}

/// Flatten a Plus/Minus expression into its summands, rewriting `a - b` into
/// `a + (-1)*b`. Returns None for non-additive expressions.
fn collect_plus_terms(expr: &Expr) -> Option<Vec<Expr>> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Plus" && !args.is_empty() => {
      Some(args.to_vec())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      let mut t =
        collect_plus_terms(left).unwrap_or_else(|| vec![(**left).clone()]);
      t.extend(
        collect_plus_terms(right).unwrap_or_else(|| vec![(**right).clone()]),
      );
      Some(t)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      let mut t =
        collect_plus_terms(left).unwrap_or_else(|| vec![(**left).clone()]);
      t.push(neg((**right).clone()));
      Some(t)
    }
    _ => None,
  }
}

fn conjugate_one(expr: &Expr) -> Result<Expr, InterpreterError> {
  // Real-valued expressions are their own conjugate. `is_real_valued` covers
  // exact reals/constants plus any NumericQ expression that evaluates to a
  // finite real (Sqrt[2], Log[2], Sin[2], Pi^2, sums of reals, …). Complex
  // expressions evaluate to None here (they contain I, or a negative base
  // under a fractional power → NaN), so they correctly fall through.
  if is_real_valued(expr) {
    return Ok(expr.clone());
  }

  // The conjugate of an infinity has the conjugate direction.
  if let Expr::FunctionCall { name, args } = expr
    && name == "DirectedInfinity"
    && let [direction] = args.as_slice()
  {
    return crate::evaluator::evaluate_function_call_ast(
      "DirectedInfinity",
      &[conjugate_one(direction)?],
    );
  }

  // Conjugate is an involution, and Re/Im/Abs/Arg are real-valued for any
  // argument, so Conjugate of them is themselves.
  if let Expr::FunctionCall { name, args } = expr
    && args.len() == 1
  {
    match name.as_str() {
      "Conjugate" => return Ok(args[0].clone()),
      "Re" | "Im" | "Abs" | "Arg" => return Ok(expr.clone()),
      // Meromorphic functions that are real on the real line.
      "Zeta" | "Gamma" | "Erf" | "Erfc" | "Erfi" => {
        let inner = conjugate_one(&args[0])?;
        return crate::evaluator::evaluate_function_call_ast(name, &[inner]);
      }
      // So are these, but the conjugate of an argument that stays as a
      // whole is left outside (`Conjugate[Sin[x]]`, `Sin[2 Conjugate[x]]`).
      "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" | "Sinh" | "Cosh"
      | "Tanh" | "Coth" | "Sech" | "Csch"
        if !crate::functions::predicate_ast::is_numeric_q(&args[0]) =>
      {
        let inner =
          crate::evaluator::evaluate_expr_to_expr(&conjugate_one(&args[0])?)?;
        if !matches!(&inner, Expr::FunctionCall { name, .. }
          if name == "Conjugate")
        {
          return crate::evaluator::evaluate_function_call_ast(name, &[inner]);
        }
      }
      _ => {}
    }
  }

  // Complex[a, b] -> Complex[a, -b]
  if let Expr::FunctionCall { name, args } = expr
    && name == "Complex"
    && args.len() == 2
  {
    let neg_imag = match &args[1] {
      Expr::Integer(n) => Expr::Integer(-*n),
      Expr::Real(f) => Expr::Real(-*f),
      other => neg1(other.clone()),
    };
    return Ok(call("Complex", vec![args[0].clone(), neg_imag]));
  }

  // Try exact integer/rational complex extraction: handles numeric a + b*I patterns
  if let Some(((rn, rd), (in_, id))) = try_extract_complex_exact(expr) {
    return Ok(build_complex_expr(rn, rd, -in_, id));
  }

  // Float complex extraction: handles 1.5 + 2.5*I patterns. Gated on the
  // presence of a machine Real so an exact `I Pi` isn't downgraded to a float;
  // exact expressions fall through to the symbolic distribution below.
  if contains_machine_real(expr)
    && let Some((re, im)) = try_extract_complex_float(expr)
  {
    return Ok(build_complex_float_expr(re, -im));
  }

  // I -> -I
  if let Expr::Identifier(name) = expr
    && name == "I"
  {
    return times_ast(&[Expr::Integer(-1), id_expr("I")]);
  }

  // Distribute over Plus, but keep purely-symbolic ("bare") terms grouped
  // under a single Conjugate. Wolfram only distributes when at least one term
  // simplifies under conjugation (a number, or a term with a numeric
  // coefficient / I / integer power), and leaves the remaining bare terms
  // wrapped together:
  //   Conjugate[a + b]        -> Conjugate[a + b]   (no term simplifies)
  //   Conjugate[a + b + 2 I]  -> -2 I + Conjugate[a + b]
  //   Conjugate[2 a + b + c]  -> 2 Conjugate[a] + Conjugate[b + c]
  if let Some(terms) = collect_plus_terms(expr) {
    let conj_wrap = |t: &Expr| call1("Conjugate", t.clone());
    // A product of several symbolic factors is bare as well, whatever its
    // coefficient is: `Conjugate[a + 2 x y]` stays.
    let is_product = |t: &Expr| {
      crate::functions::polynomial_ast::collect_multiplicative_factors(t)
        .iter()
        .filter(|f| !crate::functions::predicate_ast::is_numeric_q(f))
        .count()
        > 1
    };
    let mut simplified: Vec<Expr> = Vec::new();
    let mut bare: Vec<Expr> = Vec::new();
    for t in &terms {
      if is_product(t) {
        bare.push(t.clone());
        continue;
      }
      let c = conjugate_one(t)?;
      if expr_to_string(&c) == expr_to_string(&conj_wrap(t)) {
        bare.push(t.clone());
      } else {
        simplified.push(c);
      }
    }
    // No term simplifies: leave Conjugate[sum] unevaluated.
    if simplified.is_empty() {
      return Ok(conj_wrap(expr));
    }
    let mut result = simplified;
    if let [alone] = bare.as_slice() {
      result.push(conjugate_one(alone)?);
    } else if !bare.is_empty() {
      result.push(conj_wrap(&plus_ast(&bare)?));
    }
    return plus_ast(&result);
  }

  // Distribute over Times: factor out known-real and I factors
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
    && !args.is_empty()
  {
    // Separate into known-real/I factors and symbolic factors. Real-valued
    // covers radicals like 1/Sqrt[2] that the syntactic is_known_real check
    // misses, so Conjugate[(1 + I)/Sqrt[2]] folds to (1 - I)/Sqrt[2].
    let mut real_factors: Vec<Expr> = Vec::new();
    let mut symbolic_factors: Vec<Expr> = Vec::new();
    let mut i_count: usize = 0;

    for arg in args {
      if is_known_real(arg) || is_real_valued(arg) {
        real_factors.push(arg.clone());
      } else if matches!(arg, Expr::Identifier(n) if n == "I") {
        i_count += 1;
      } else {
        // A factor that conjugates by itself moves out as well.
        let conjugated = conjugate_one(arg)?;
        if matches!(&conjugated, Expr::FunctionCall { name, args }
          if name == "Conjugate"
            && expr_to_string(&args[0]) == expr_to_string(arg))
        {
          symbolic_factors.push(arg.clone());
        } else {
          real_factors.push(conjugated);
        }
      }
    }

    // If we have any known factors or I to pull out
    if !real_factors.is_empty() || i_count > 0 {
      // Handle I^n: I^0=1, I^1=-I (conjugated), I^2=-1, I^3=I (conjugated)
      let i_mod = i_count % 4;
      // Build the I contribution as a single expression
      let i_factor: Option<Expr> = match i_mod {
        1 => {
          // Conjugate[I] = -I
          Some(neg(id_expr("I")))
        }
        2 => {
          // I*I = -1, Conjugate[-1] = -1
          Some(Expr::Integer(-1))
        }
        3 => {
          // I^3 = -I, Conjugate[-I] = I
          Some(id_expr("I"))
        }
        _ => None, // i_mod == 0: no I factor
      };

      // Build the conjugated symbolic part
      let conj_symbolic = if symbolic_factors.is_empty() {
        None
      } else if symbolic_factors.len() == 1 {
        Some(conjugate_one(&symbolic_factors[0])?)
      } else {
        Some(conjugate_one(&times(symbolic_factors))?)
      };

      // Combine: real_factors * i_factor * conj_symbolic
      let mut all_factors: Vec<Expr> = real_factors;
      if let Some(ifact) = i_factor {
        all_factors.push(ifact);
      }
      if let Some(cs) = conj_symbolic {
        all_factors.push(cs);
      }

      return times_ast(&all_factors);
    }
  }
  if let Expr::BinaryOp {
    op: BinaryOperator::Times,
    left,
    right,
  } = expr
  {
    // Convert to flattened form and handle there
    let flat = times(vec![*left.clone(), *right.clone()]);
    return conjugate_one(&flat);
  }

  // Numeric quotients distribute: Conjugate[(1 + I)/Sqrt[2]] =
  // (1 - I)/Sqrt[2]. Only when both parts conjugate cleanly — symbolic
  // quotients like b/Sqrt[a] stay wrapped as a whole, matching Wolfram.
  if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left,
    right,
  } = expr
    && crate::functions::predicate_ast::is_numeric_q(expr)
  {
    let num = conjugate_one(left)?;
    let den = conjugate_one(right)?;
    let clean = |e: &Expr| !expr_to_string(e).contains("Conjugate[");
    if clean(&num) && clean(&den) {
      return crate::evaluator::evaluate_expr_to_expr(&div2(num, den));
    }
  }

  if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left,
    right,
  } = expr
    && !crate::functions::predicate_ast::is_numeric_q(expr)
  {
    let mut factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(left);
    for f in
      crate::functions::polynomial_ast::collect_multiplicative_factors(right)
    {
      factors.push(crate::evaluator::evaluate_expr_to_expr(&pow2(
        f,
        Expr::Integer(-1),
      ))?);
    }
    factors.retain(|f| !matches!(f, Expr::Integer(1)));
    let conjugated = conjugate_one(&call("Times", factors.clone()))?;
    if factors.len() > 1
      && !matches!(&conjugated, Expr::FunctionCall { name, .. } if name == "Conjugate")
    {
      return Ok(conjugated);
    }
  }

  // Distribute over List (both Expr::List and FunctionCall "List")
  if let Expr::List(items) = expr {
    let conj_items: Vec<Expr> =
      items.iter().map(conjugate_one).collect::<Result<_, _>>()?;
    return Ok(Expr::List(conj_items.into()));
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "List"
  {
    let conj_args: Vec<Expr> =
      args.iter().map(conjugate_one).collect::<Result<_, _>>()?;
    return Ok(call("List", conj_args));
  }

  // UnaryOp Minus: Conjugate[-x] = -Conjugate[x]
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = expr
  {
    return times_ast(&[Expr::Integer(-1), conjugate_one(operand)?]);
  }

  // Conjugate[Power[base, exp]]:
  //   * base a positive real (E, positive number, Pi, …): the conjugate moves
  //     onto the exponent, since base^exp = E^(exp·Log[base]) with real
  //     Log[base]. So Conjugate[E^z] = E^Conjugate[z], Conjugate[2^I] = 2^(-I).
  //   * integer exponent: Conjugate distributes, Conjugate[base^n] =
  //     Conjugate[base]^n (e.g. Conjugate[x^2] = Conjugate[x]^2).
  let power_parts: Option<(&Expr, &Expr)> = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref(), right.as_ref())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    _ => None,
  };
  if let Some((base, exp)) = power_parts {
    if is_strictly_positive_real(base) {
      return Ok(pow2(base.clone(), conjugate_one(exp)?));
    }
    if matches!(exp, Expr::Integer(_)) {
      return Ok(pow2(conjugate_one(base)?, exp.clone()));
    }
  }

  // Default: return unevaluated Conjugate[expr]
  Ok(call1("Conjugate", expr.clone()))
}

/// Conjugate[z] - Complex conjugate (for real numbers, returns the number itself)
pub fn conjugate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Conjugate expects exactly 1 argument".into(),
    ));
  }

  // A number with an uncertainty is real.
  if super::arithmetic::is_around(&args[0]) {
    return Ok(args[0].clone());
  }

  conjugate_one(&args[0])
}

/// Heuristic: is `e` a strictly positive real value? Used to strip
/// positive-real scaling factors inside Arg[z * positive_real] = Arg[z].
pub fn is_strictly_positive_real(e: &Expr) -> bool {
  match e {
    Expr::Integer(n) => *n > 0,
    Expr::BigInteger(n) => {
      use num_traits::Signed;
      n.is_positive()
    }
    Expr::Real(f) => *f > 0.0,
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      matches!(
        (&args[0], &args[1]),
        (Expr::Integer(n), Expr::Integer(d)) if (*n > 0 && *d > 0) || (*n < 0 && *d < 0)
      )
    }
    Expr::Identifier(s) | Expr::Constant(s) => {
      matches!(
        s.as_str(),
        "Pi" | "E" | "GoldenRatio" | "EulerGamma" | "Catalan" | "Degree"
      )
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      is_strictly_positive_real(&args[0])
    }
    // Log[n] > 0 for a real argument above 1 (so `1/Log[10]` has a sign).
    Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
      match &args[0] {
        Expr::Integer(n) => *n > 1,
        Expr::Real(f) => *f > 1.0,
        _ => false,
      }
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      // Power[positive, real_exp] > 0; require the exponent to be
      // real-valued so a symbolic exponent (potentially complex) doesn't
      // erroneously claim Power[positive, sym] is positive real.
      is_strictly_positive_real(&args[0]) && is_real_valued(&args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => is_strictly_positive_real(left) && is_real_valued(right),
    Expr::FunctionCall { name, args } if name == "Times" => {
      args.iter().all(is_strictly_positive_real)
    }
    _ => false,
  }
}

/// Arg[z] - Argument (phase angle) of a complex number
/// Recognize `Re[v] + I*Im[v]` (in either Plus arg order, FunctionCall or
/// BinaryOp Plus) for some symbol `v`, returning the symbol's name. Used
/// to collapse `Arg[Re[v] + I·Im[v]]` back to `Arg[v]` after the
/// ComplexExpand substitution has run.
fn match_re_plus_i_im(expr: &Expr) -> Option<String> {
  let plus_args: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Plus" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => vec![*left.clone(), *right.clone()],
    _ => return None,
  };
  if plus_args.len() != 2 {
    return None;
  }
  fn extract_re_var(e: &Expr) -> Option<String> {
    if let Expr::FunctionCall { name, args } = e
      && name == "Re"
      && args.len() == 1
      && let Expr::Identifier(v) = &args[0]
    {
      return Some(v.clone());
    }
    None
  }
  fn extract_i_im_var(e: &Expr) -> Option<String> {
    let factors: Vec<&Expr> = match e {
      Expr::FunctionCall { name, args } if name == "Times" => {
        args.iter().collect()
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => vec![left.as_ref(), right.as_ref()],
      _ => return None,
    };
    if factors.len() != 2 {
      return None;
    }
    let is_i = |x: &Expr| matches!(x, Expr::Identifier(s) if s == "I");
    let im_var = |x: &Expr| -> Option<String> {
      if let Expr::FunctionCall { name, args } = x
        && name == "Im"
        && args.len() == 1
        && let Expr::Identifier(v) = &args[0]
      {
        return Some(v.clone());
      }
      None
    };
    if is_i(factors[0])
      && let Some(v) = im_var(factors[1])
    {
      return Some(v);
    }
    if is_i(factors[1])
      && let Some(v) = im_var(factors[0])
    {
      return Some(v);
    }
    None
  }
  // Either order: Re first then I*Im, or I*Im first then Re.
  if let Some(v1) = extract_re_var(&plus_args[0])
    && let Some(v2) = extract_i_im_var(&plus_args[1])
    && v1 == v2
  {
    return Some(v1);
  }
  if let Some(v1) = extract_re_var(&plus_args[1])
    && let Some(v2) = extract_i_im_var(&plus_args[0])
    && v1 == v2
  {
    return Some(v1);
  }
  None
}

/// True if the expression contains a machine-precision real anywhere, i.e. the
/// value it denotes is inexact.
fn arg_is_inexact(e: &Expr) -> bool {
  match e {
    Expr::Real(_) | Expr::BigFloat(_, _) => true,
    Expr::BinaryOp { left, right, .. } => {
      arg_is_inexact(left) || arg_is_inexact(right)
    }
    Expr::UnaryOp { operand, .. } => arg_is_inexact(operand),
    Expr::FunctionCall { args, .. } | Expr::List(args) => {
      args.iter().any(arg_is_inexact)
    }
    _ => false,
  }
}

pub fn arg_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Arg expects exactly 1 argument".into(),
    ));
  }

  // ComplexInfinity points every way.
  if matches!(&args[0], Expr::Identifier(n) if n == "ComplexInfinity")
    || matches!(&args[0], Expr::FunctionCall { name, args: inner }
      if name == "DirectedInfinity" && inner.is_empty())
  {
    crate::emit_message(
      "Arg::indet: Indeterminate expression Arg[ComplexInfinity] encountered.",
    );
    return Ok(call(
      "Interval",
      vec![Expr::List(
        vec![
          times2(Expr::Integer(-1), Expr::Identifier("Pi".to_string())),
          Expr::Identifier("Pi".to_string()),
        ]
        .into(),
      )],
    ));
  }
  if let Some((re, im)) = super::elementary::number_and_numeric_call(&args[0])?
  {
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "ArcTan",
      vec![re, im],
    ));
  }
  // Arg[DirectedInfinity[z]] = Arg[z]
  if let Expr::FunctionCall { name, args: inner } = &args[0]
    && name == "DirectedInfinity"
    && inner.len() == 1
  {
    return arg_ast(&[inner[0].clone()]);
  }

  // Arg[E^z] = Im[z] reduced into (-Pi, Pi], when Re[z] and Im[z] are concrete
  // reals (then E^z = E^Re[z] · E^(I·Im[z]) has positive real modulus, so the
  // argument is just the imaginary part of the exponent). Mirrors the
  // principal-branch reduction Log[E^z] uses.
  {
    let e_exp: Option<&Expr> = match &args[0] {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(left.as_ref(), Expr::Constant(c) | Expr::Identifier(c) if c == "E") => {
        Some(right.as_ref())
      }
      Expr::FunctionCall { name, args: pa }
        if name == "Power"
          && pa.len() == 2
          && matches!(&pa[0], Expr::Constant(c) | Expr::Identifier(c) if c == "E") =>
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
          return Ok(imz);
        }
        let result = plus(vec![
          imz,
          times(vec![Expr::Integer(-2 * k), const_expr("Pi")]),
        ]);
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
    }
  }

  // Arg[Re[v] + I*Im[v]] = Arg[v] — collapse the canonical complex split
  // (used by ComplexExpand) back to Arg[v] when both pieces refer to the
  // same symbol.
  if let Some(v) = match_re_plus_i_im(&args[0]) {
    return Ok(call1("Arg", Expr::Identifier(v)));
  }

  // Arg[Abs[z]] = 0: Abs is always a non-negative real, so its argument is 0.
  // A positive scalar multiple (Arg[2 Abs[x]]) reduces to this via the
  // factor-stripping below. wolframscript does NOT extend this to compound
  // forms like Arg[Abs[x] + 1] or Arg[Abs[x]^2], so keep it to a direct Abs.
  if let Expr::FunctionCall { name, args: inner } = &args[0]
    && name == "Abs"
    && inner.len() == 1
  {
    return Ok(Expr::Integer(0));
  }

  // A concrete inexact complex value with a nonzero imaginary part has an
  // inexact argument: Arg[2. I] = 1.5707..., not the exact Pi/2 that a pure
  // imaginary integer (Arg[2 I] = Pi/2) gives. Handle it before the
  // positive-real-factor stripping below, which would strip the inexact
  // scalar and recurse into Arg[I], discarding the inexactness. Purely real
  // inexact values (Arg[2. (-1)] = Pi) keep their exact argument and fall
  // through, since their imaginary part is zero.
  if arg_is_inexact(&args[0])
    && let Some((re, im)) = try_extract_complex_float(&args[0])
    && im != 0.0
  {
    return Ok(Expr::Real(im.atan2(re)));
  }

  // Arg[Times[positive_real, z, ...]] = Arg[Times[z, ...]]
  // Strip strictly-positive real factors (they don't affect the argument).
  if let Expr::FunctionCall {
    name,
    args: factors,
  } = &args[0]
    && name == "Times"
    && factors
      .iter()
      .any(|f| magnitude_to_strip(f, factors).is_some())
    && !factors.iter().all(is_strictly_positive_real)
  {
    let kept: Vec<Expr> = factors
      .iter()
      .filter_map(|f| {
        magnitude_to_strip(f, factors).unwrap_or_else(|| Some(f.clone()))
      })
      .collect();
    let remaining = if kept.len() == 1 {
      kept.into_iter().next().unwrap()
    } else {
      crate::evaluator::evaluate_expr_to_expr(&times(kept))?
    };
    return arg_ast(&[remaining]);
  }

  // A power between -1 and 1 takes no argument past the branch cut:
  // Arg[s^r] = r Arg[s].
  if let Some((base, exponent)) =
    crate::functions::symbolic_sums::as_power(&args[0])
    && let Some((n, d)) = expr_to_rational(&exponent)
    && n.abs() < d.abs()
    && !crate::functions::predicate_ast::is_numeric_q(&base)
  {
    return crate::evaluator::evaluate_expr_to_expr(&times2(
      exponent,
      call1("Arg", base),
    ));
  }

  // Try exact rational (pure real: integer or rational)
  if let Some((n, d)) = expr_to_rational(&args[0]) {
    let sign = if d > 0 { n } else { -n };
    return if sign > 0 {
      Ok(Expr::Integer(0))
    } else if sign < 0 {
      Ok(id_expr("Pi"))
    } else {
      Ok(Expr::Integer(0))
    };
  }

  // Pure real float
  if let Expr::Real(f) = &args[0] {
    return if *f > 0.0 {
      Ok(Expr::Integer(0))
    } else if *f < 0.0 {
      Ok(id_expr("Pi"))
    } else {
      Ok(Expr::Integer(0))
    };
  }

  // Real-valued composite (Sqrt[2], Log[2], Pi^2, Pi - 4, …): Arg is 0 for a
  // positive (or zero) value and Pi for a negative one.
  if is_real_valued(&args[0])
    && let Some(v) = try_eval_to_f64(&args[0])
  {
    return if v < 0.0 {
      Ok(id_expr("Pi"))
    } else {
      Ok(Expr::Integer(0))
    };
  }

  // Try exact complex extraction (handles Plus, Times, I, etc.)
  if let Some(((rn, rd), (in_, id))) = try_extract_complex_exact(&args[0]) {
    // Normalize signs to have positive denominators
    let (rn, rd) = rat_reduce(rn, rd);
    let (in_, id) = rat_reduce(in_, id);
    // Pure real
    if in_ == 0 {
      return if rn > 0 {
        Ok(Expr::Integer(0))
      } else if rn < 0 {
        Ok(id_expr("Pi"))
      } else {
        Ok(Expr::Integer(0))
      };
    }

    // Pure imaginary
    if rn == 0 {
      return if in_ > 0 {
        Ok(make_rational_times_pi(1, 2))
      } else {
        Ok(make_rational_times_pi(-1, 2))
      };
    }

    // General complex: compute ratio = |im/re| = (|in_| * rd) / (id * |rn|)
    let ratio_n = in_.abs().checked_mul(rd);
    let ratio_d = id.checked_mul(rn.abs());
    if let (Some(mut ratio_n), Some(mut ratio_d)) = (ratio_n, ratio_d) {
      (ratio_n, ratio_d) = rat_reduce(ratio_n, ratio_d);

      // Try to find exact ArcTan value as a fraction of Pi
      // ArcTan[0] = 0, ArcTan[1] = Pi/4
      let arctan_pi_frac: Option<(i128, i128)> = if ratio_n == 0 {
        Some((0, 1))
      } else if ratio_n == ratio_d {
        // ArcTan[1] = Pi/4
        Some((1, 4))
      } else {
        None
      };

      let re_positive = (rn > 0 && rd > 0) || (rn < 0 && rd < 0);

      if let Some((pi_n, pi_d)) = arctan_pi_frac {
        // We have ArcTan[|ratio|] = (pi_n/pi_d) * Pi
        // Now apply sign and quadrant
        let atan_sign = if in_ > 0 { 1i128 } else { -1i128 };

        if re_positive {
          // Arg = atan_sign * (pi_n/pi_d) * Pi
          return Ok(make_rational_times_pi(atan_sign * pi_n, pi_d));
        }
        // re < 0: Arg = atan_sign * (Pi - (pi_n/pi_d) * Pi)
        //       = atan_sign * ((pi_d - pi_n)/pi_d) * Pi
        let result_n = pi_d - pi_n;
        return Ok(make_rational_times_pi(atan_sign * result_n, pi_d));
      }
      // ArcTan doesn't simplify to exact Pi fraction
      // Build ArcTan[ratio] expression
      let ratio_expr = make_rational(ratio_n, ratio_d);
      let arctan_expr = call1("ArcTan", ratio_expr);

      let re_positive = (rn > 0 && rd > 0) || (rn < 0 && rd < 0);

      if re_positive {
        // Arg = sign * ArcTan[|ratio|]
        if in_ > 0 {
          return Ok(arctan_expr);
        }
        return Ok(negate_expr(arctan_expr));
      }
      // re < 0, im >= 0: Pi - ArcTan[|ratio|]
      // re < 0, im < 0: -Pi + ArcTan[|ratio|]
      let pi = id_expr("Pi");
      if in_ > 0 {
        return Ok(minus2(pi, arctan_expr));
      }
      return Ok(plus2(negate_expr(pi), arctan_expr));
    }
  }

  // A function of a complex number keeps its argument unresolved.
  if !arg_is_inexact(&args[0]) && has_function_of_nonreal(&args[0]) {
    return Ok(unevaluated("Arg", args));
  }

  // Exact symbolic complex with real-valued (possibly surd) parts that the
  // rational extractor above can't see: Arg[z] = ArcTan[Re[z], Im[z]].
  // E.g. Arg[1 + I Sqrt[3]] = ArcTan[1, Sqrt[3]] = Pi/3.
  if let (Ok(re), Ok(im)) = (
    crate::evaluator::evaluate_function_call_ast("Re", &[args[0].clone()]),
    crate::evaluator::evaluate_function_call_ast("Im", &[args[0].clone()]),
  ) && is_real_valued(&re)
    && is_real_valued(&im)
    && !crate::functions::dsolve_tools::mentions_head(&re, "Re")
    && !crate::functions::dsolve_tools::mentions_head(&im, "Im")
    && try_eval_to_f64(&im).is_some_and(|v| v != 0.0)
  {
    return crate::evaluator::evaluate_function_call_ast("ArcTan", &[re, im]);
  }

  // Try float extraction
  if let Some((re, im)) = try_extract_complex_float(&args[0])
    && (im != 0.0
      || re != 0.0
      || super::numeric_utils::machine_complex_parts(&args[0]).is_some())
  {
    // The machine complex zero has the argument `0.`.
    return Ok(Expr::Real(im.atan2(re)));
  }

  Ok(unevaluated("Arg", args))
}

/// What is left in the argument of `Arg` of a factor whose size does not
/// matter there: nothing of a positive number and, next to symbols, `-1` of
/// a negative one. `None` for a factor that stays.
#[allow(clippy::option_option)]
fn magnitude_to_strip(factor: &Expr, all: &[Expr]) -> Option<Option<Expr>> {
  if is_strictly_positive_real(factor) {
    return Some(None);
  }
  let beside_symbols = all
    .iter()
    .any(|f| !crate::functions::predicate_ast::is_numeric_q(f));
  let negative = match factor {
    Expr::Real(f) => *f < 0.0,
    Expr::Integer(n) => *n < -1,
    _ => expr_to_rational(factor).is_some_and(|(n, d)| (n < 0) == (d > 0)),
  };
  (beside_symbols && negative).then_some(Some(Expr::Integer(-1)))
}

/// Whether some function other than a power is applied to a number that is
/// not real.
fn has_function_of_nonreal(e: &Expr) -> bool {
  let children = crate::syntax::expr_children(e);
  if let Expr::FunctionCall { name, args } = e
    && !matches!(
      name.as_str(),
      "Plus" | "Times" | "Power" | "Rational" | "Complex" | "Sqrt" | "List"
    )
    && args.iter().any(|a| {
      crate::functions::predicate_ast::is_numeric_q(a) && !is_real_valued(a)
    })
  {
    return true;
  }
  children.into_iter().any(has_function_of_nonreal)
}

/// Helper: create a rational multiple of Pi as an expression.
/// make_rational_times_pi(n, d) = (n/d) * Pi
pub fn make_rational_times_pi(n: i128, d: i128) -> Expr {
  if n == 0 {
    return Expr::Integer(0);
  }
  let (n, d) = rat_reduce(n, d);
  if d == 1 {
    if n == 1 {
      id_expr("Pi")
    } else if n == -1 {
      negate_expr(id_expr("Pi"))
    } else {
      times2(Expr::Integer(n), id_expr("Pi"))
    }
  } else {
    let coeff = make_rational(n, d);
    times2(coeff, id_expr("Pi"))
  }
}

/// Rationalize[x] or Rationalize[x, tol]
pub fn rationalize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Rationalize expects 1 or 2 arguments".into(),
    ));
  }

  // The tolerance must be a non-negative real number.
  if let Some(tol) = args.get(1) {
    let ok = crate::functions::predicate_ast::is_numeric_q(tol)
      && crate::functions::math_ast::try_eval_to_f64(tol)
        .is_some_and(|t| t >= 0.0 && t.is_finite());
    if !ok {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Rationalize::tolnn: Tolerance specification ",
        tol,
        " must be a \
         non-negative number.",
      ));
      return Ok(crate::helpers::unevaluated("Rationalize", args));
    }
  }
  // Rationalize leaves exact values (integers, rationals, symbolic
  // constants like Pi, symbolic expressions) alone unless a non-zero
  // tolerance is given. With a tolerance, we numerically evaluate the
  // input first and then search for a rational approximation.
  let is_exact_rational =
    matches!(&args[0], Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(
        &args[0],
        Expr::FunctionCall { name, .. } if name == "Rational"
      );
  let is_symbolic = matches!(&args[0], Expr::Identifier(_) | Expr::Constant(_));
  if is_exact_rational {
    // Integers and rationals are already exact — return unchanged
    // regardless of whether a tolerance was provided.
    return Ok(args[0].clone());
  }
  if is_symbolic && args.len() == 1 {
    return Ok(args[0].clone());
  }

  // With an explicit zero tolerance, Rationalize only converts an actual
  // machine number (Real/BigFloat) to its exact rational; a symbolic value
  // (Pi, E, Sqrt[2], a bare symbol) is returned unchanged rather than being
  // numericized into a spurious approximation. A non-zero tolerance still
  // numerically approximates such values further down.
  let tol_is_zero = args.len() == 2
    && (matches!(&args[1], Expr::Integer(0))
      || matches!(&args[1], Expr::Real(t) if *t == 0.0));
  if tol_is_zero
    && !matches!(&args[0], Expr::Real(_) | Expr::BigFloat(_, _))
    && !crate::functions::math_ast::numeric_utils::contains_inexact_real(
      &args[0],
    )
  {
    return Ok(args[0].clone());
  }

  // Complex argument: rationalize the real and imaginary parts. Following
  // wolframscript, if either part has no exact rational (within the tolerance)
  // both parts stay as machine reals (all-or-nothing).
  if let Some((re, im)) = try_extract_complex_float(&args[0])
    && im != 0.0
  {
    let rat = |v: f64| -> Result<Expr, InterpreterError> {
      let mut a = vec![Expr::Real(v)];
      if args.len() == 2 {
        a.push(args[1].clone());
      }
      rationalize_ast(&a)
    };
    let re_r = rat(re)?;
    let im_r = rat(im)?;
    let is_exact = |e: &Expr| {
      matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
        || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
    };
    let (re_c, im_c) = if is_exact(&re_r) && is_exact(&im_r) {
      (re_r, im_r)
    } else {
      (Expr::Real(re), Expr::Real(im))
    };
    return crate::evaluator::evaluate_function_call_ast(
      "Plus",
      &[re_c, times(vec![im_c, id_expr("I")])],
    );
  }

  // A composite symbolic expression is handled structurally: an all-exact
  // expression is already rational where possible and stays unchanged
  // (Rationalize[-432/(5 Pi)] → -432/(5 Pi), NOT a float), and approximate
  // reals anywhere inside — arguments, equations, rules — are rationalized in
  // place with the same tolerance (Rationalize[0.5 x] → x/2,
  // Rationalize[x == 0.9 y, 0] → x == 9 y/10).
  if !matches!(&args[0], Expr::Real(_) | Expr::BigFloat(_, _)) {
    let tol = args.get(1);
    let map_reals = |e: &Expr| -> Result<Expr, InterpreterError> {
      fn walk(e: &Expr, tol: Option<&Expr>) -> Result<Expr, InterpreterError> {
        let w = |x: &Expr| walk(x, tol);
        Ok(match e {
          Expr::Real(_) | Expr::BigFloat(_, _) => {
            let mut a = vec![e.clone()];
            a.extend(tol.cloned());
            rationalize_ast(&a)?
          }
          Expr::BinaryOp { op, left, right } => binop(*op, w(left)?, w(right)?),
          Expr::UnaryOp { op, operand } => Expr::UnaryOp {
            op: *op,
            operand: Box::new(w(operand)?),
          },
          Expr::FunctionCall { name, args } => Expr::FunctionCall {
            name: name.clone(),
            args: args.iter().map(w).collect::<Result<Vec<_>, _>>()?.into(),
          },
          Expr::List(items) => Expr::List(
            items.iter().map(w).collect::<Result<Vec<_>, _>>()?.into(),
          ),
          Expr::Comparison {
            operands,
            operators,
          } => Expr::Comparison {
            operands: operands.iter().map(w).collect::<Result<_, _>>()?,
            operators: operators.clone(),
          },
          Expr::Rule {
            pattern,
            replacement,
          } => Expr::Rule {
            pattern: Box::new(w(pattern)?),
            replacement: Box::new(w(replacement)?),
          },
          Expr::RuleDelayed {
            pattern,
            replacement,
          } => Expr::RuleDelayed {
            pattern: Box::new(w(pattern)?),
            replacement: Box::new(w(replacement)?),
          },
          Expr::Association(pairs) => Expr::Association(
            pairs
              .iter()
              .map(|(k, v)| Ok((w(k)?, w(v)?)))
              .collect::<Result<_, InterpreterError>>()?,
          ),
          other => other.clone(),
        })
      }
      walk(e, tol)
    };
    // With a nonzero tolerance a numeric expression (Pi, Sqrt[2] + 0.5) is
    // approximated as a whole by the numeric path below; anything else only
    // has its machine numbers rationalized.
    let numeric_with_tolerance = args.len() == 2
      && !tol_is_zero
      && try_eval_to_f64(&args[0]).is_some()
      && matches!(
        crate::evaluator::evaluate_function_call_ast(
          "NumericQ",
          std::slice::from_ref(&args[0]),
        ),
        Ok(Expr::Identifier(ref t)) if t == "True"
      );
    if !numeric_with_tolerance {
      if !crate::functions::math_ast::numeric_utils::contains_inexact_real(
        &args[0],
      ) {
        return Ok(args[0].clone());
      }
      let mapped = map_reals(&args[0])?;
      return crate::evaluator::evaluate_expr_to_expr(&mapped);
    }
  }

  // An arbitrary-precision number is rationalized exactly, to its own
  // precision: `Rationalize[N[Pi, 40], 0]` is accurate to 40 digits.
  if let Expr::BigFloat(digits, precision) = &args[0]
    && let Some(result) =
      rationalize_bigfloat(&args[0], digits, *precision, args.get(1))
  {
    return Ok(result);
  }

  let x = match expr_to_num(&args[0]) {
    Some(x) => x,
    None => {
      // Fall back to numeric evaluation (e.g. for Pi, E) when available.
      match try_eval_to_f64(&args[0]) {
        Some(x) => x,
        None => {
          return Ok(unevaluated("Rationalize", args));
        }
      }
    }
  };

  // With the default tolerance a machine real beyond 2^38 is left as it
  // is, integral or not, as wolframscript does: Rationalize[2.5*^11] is
  // 250000000000 but Rationalize[3.*^11] stays 3.*^11.
  if args.len() == 1
    && matches!(&args[0], Expr::Real(_))
    && x.abs() > 2f64.powi(38)
  {
    return Ok(args[0].clone());
  }

  // For integers, just return the integer
  if x.fract() == 0.0 {
    return Ok(Expr::Integer(x as i128));
  }

  if args.len() == 2 {
    // Rationalize[x, tol]: find rational with smallest denominator within tolerance
    let tolerance = crate::functions::math_ast::try_eval_to_f64(&args[1])
      .unwrap_or(f64::EPSILON);
    if tolerance == 0.0 {
      return Ok(match rationalize_machine_zero_tolerance(x) {
        Some((n, d)) if d == BigInt::from(1) => bigint_to_expr(n),
        Some((n, d)) => {
          call("Rational", vec![bigint_to_expr(n), bigint_to_expr(d)])
        }
        None => num_to_expr(x),
      });
    }
    let (num, denom) = find_rational_smallest_denom(x, tolerance);
    let approx = num as f64 / denom as f64;
    if tolerance > 0.0 && (approx - x).abs() >= tolerance {
      return Ok(num_to_expr(x));
    }
    if denom == 1 {
      Ok(Expr::Integer(num as i128))
    } else {
      Ok(call(
        "Rational",
        vec![Expr::Integer(num as i128), Expr::Integer(denom as i128)],
      ))
    }
  } else {
    // Rationalize[x] with no tolerance: walk the continued-fraction
    // convergents of x's exact binary value and accept the first h/k that
    // reproduces x to machine precision (within a few ulps) with k < 10^6.
    // The exact binary fraction itself is accepted only when it is small
    // (k ≤ 2^31 with a small numerator), so N[Pi] and 1.234567 stay Real
    // while N[1/2^31] → 1/2^31. Boundaries verified against wolframscript:
    // N[123456/999983] and N[123457/999997] rationalize, 1.234567 (q=10^6),
    // N[999999/1000003], N[1/2^40], and N[1000001/2^30] do not
    // (differential fuzzer, seed 15336548261066338105).
    match rationalize_machine_default(x) {
      Some((n, d)) if d == BigInt::from(1) => Ok(bigint_to_expr(n)),
      Some((n, d)) => {
        Ok(call("Rational", vec![bigint_to_expr(n), bigint_to_expr(d)]))
      }
      None => Ok(num_to_expr(x)),
    }
  }
}

/// The exact value of a stored arbitrary-precision digit string, `n/d`
/// with `d > 0`.
pub(super) fn bigfloat_exact_ratio(digits: &str) -> Option<(BigInt, BigInt)> {
  let (mantissa, exponent) =
    crate::functions::math_ast::numerical::split_compact_digits(digits)
      .unwrap_or((digits, 0));
  let (negative, body) = match mantissa.strip_prefix('-') {
    Some(rest) => (true, rest),
    None => (false, mantissa),
  };
  let (int_part, frac_part) = body.split_once('.').unwrap_or((body, ""));
  let all = format!("{int_part}{frac_part}");
  if all.is_empty() || !all.bytes().all(|b| b.is_ascii_digit()) {
    return None;
  }
  let mut num: BigInt = all.parse().ok()?;
  if negative {
    num = -num;
  }
  let scale = exponent - frac_part.len() as i64;
  let ten = BigInt::from(10);
  if scale >= 0 {
    Some((num * num_traits::pow(ten, scale as usize), BigInt::from(1)))
  } else {
    Some((num, num_traits::pow(ten, (-scale) as usize)))
  }
}

/// `10^q` for a real `q` as `(10^⌊q⌋ · m, 2^40)`: an exact integer
/// numerator over a power of two, accurate to 40 bits in its last factor.
fn power_of_ten_ratio(q: f64) -> (BigInt, BigInt) {
  let whole = q.floor();
  let fraction = 10f64.powf(q - whole);
  let m = BigInt::from((fraction * 2f64.powi(40)).round() as i64);
  let scale = BigInt::from(1) << 40usize;
  if whole >= 0.0 {
    (m * num_traits::pow(BigInt::from(10), whole as usize), scale)
  } else {
    (
      m,
      scale * num_traits::pow(BigInt::from(10), (-whole) as usize),
    )
  }
}

/// `(⌊a/b⌋, a - b⌊a/b⌋)` for `b > 0`.
fn floor_div_mod(a: &BigInt, b: &BigInt) -> (BigInt, BigInt) {
  use num_traits::{Signed, Zero};
  let q = a / b;
  let r = a - &q * b;
  if !r.is_zero() && r.is_negative() {
    (q - 1, r + b)
  } else {
    (q, r)
  }
}

/// The continued-fraction convergents `h/k` of `num/den` (`den > 0`), in
/// order, until `step` accepts one (`Some(true)`) or gives up (`None`).
/// The last convergent is the value itself.
fn scan_convergents(
  num: &BigInt,
  den: &BigInt,
  mut step: impl FnMut(&BigInt, &BigInt) -> Option<bool>,
) -> Option<(BigInt, BigInt)> {
  use num_traits::Zero;
  let (mut p, mut q) = (num.clone(), den.clone());
  let (mut h_prev, mut k_prev) = (BigInt::zero(), BigInt::from(1));
  let (mut h_cur, mut k_cur) = (BigInt::from(1), BigInt::zero());
  while !q.is_zero() {
    let (a, r) = floor_div_mod(&p, &q);
    let h_next = &a * &h_cur + &h_prev;
    let k_next = &a * &k_cur + &k_prev;
    if step(&h_next, &k_next)? {
      return Some((h_next, k_next));
    }
    h_prev = std::mem::replace(&mut h_cur, h_next);
    k_prev = std::mem::replace(&mut k_cur, k_next);
    p = std::mem::replace(&mut q, r);
  }
  Some((h_cur, k_cur))
}

/// The rational with the smallest denominator in `[lo, hi]` (`lo <= hi`,
/// each `n/d` with `d > 0`).
fn simplest_rational_between(
  lo: (BigInt, BigInt),
  hi: (BigInt, BigInt),
) -> (BigInt, BigInt) {
  use num_traits::{Signed, Zero};
  if !lo.0.is_positive() && !hi.0.is_negative() {
    return (BigInt::zero(), BigInt::from(1));
  }
  if hi.0.is_negative() {
    let (n, d) = simplest_rational_between((-hi.0, hi.1), (-lo.0, lo.1));
    return (-n, d);
  }
  let (ln, ld) = lo;
  let (hn, hd) = hi;
  let (whole, rest) = floor_div_mod(&ln, &ld);
  if rest.is_zero() {
    return (whole, BigInt::from(1));
  }
  let next = &whole + 1;
  if &next * &hd <= hn {
    return (next, BigInt::from(1));
  }
  // Both ends lie in (whole, whole + 1): continue with the reciprocals of
  // the fractional parts, whose order is reversed.
  let (pn, pd) = simplest_rational_between(
    (hd.clone(), &hn - &whole * &hd),
    (ld.clone(), &ln - &whole * &ld),
  );
  (&whole * &pn + pd, pn)
}

/// `Rationalize` of an arbitrary-precision number of `precision` digits:
/// - with tolerance 0, the first convergent within
///   `1.22 · 10^-precision · |x|` (the factor fitted against wolframscript
///   as the machine one was: `N[Pi, 40]` gives
///   `262452630335382199398/83541266890691994833`);
/// - with a tolerance `dx`, the rational of smallest denominator within
///   `dx` of `x`;
/// - with none, that same rational `h/k` if it lies within `10^-4/k^2` of
///   `x`, else `x` itself.
fn rationalize_bigfloat(
  value: &Expr,
  digits: &str,
  precision: f64,
  tolerance: Option<&Expr>,
) -> Option<Expr> {
  use num_traits::{Signed, Zero};
  let (num, den) = bigfloat_exact_ratio(digits)?;
  let as_expr = |(n, d): (BigInt, BigInt)| {
    if d == BigInt::from(1) {
      bigint_to_expr(n)
    } else {
      call("Rational", vec![bigint_to_expr(n), bigint_to_expr(d)])
    }
  };
  if num.is_zero() {
    return Some(Expr::Integer(0));
  }
  let abs_num = num.abs();
  // |x - h/k| <= T 10^-p |x|:  |num k - h den| 10^(p - log10 T) <= |num| k.
  let to_precision = || {
    let (tm, ts) = power_of_ten_ratio(precision - 1.22f64.log10());
    scan_convergents(&num, &den, |h, k| {
      let err = (&num * k - h * &den).abs();
      Some(&err * &tm <= &abs_num * k * &ts)
    })
  };
  match tolerance {
    None => {
      // The rational to the number's precision, kept only when it is
      // within 10^-4/k^2 of it: |num k - h den| k 10^4 < den.
      let (h, k) = to_precision()?;
      let err = (&num * &k - &h * &den).abs();
      Some(if &err * &k * BigInt::from(10_000) < den {
        as_expr((h, k))
      } else {
        value.clone()
      })
    }
    Some(t) => {
      let zero = matches!(t, Expr::Integer(0))
        || matches!(t, Expr::Real(v) if *v == 0.0);
      if zero {
        return Some(as_expr(to_precision()?));
      }
      let (tn, td) = match t {
        Expr::Integer(n) => (BigInt::from(*n), BigInt::from(1)),
        Expr::BigInteger(n) => (n.clone(), BigInt::from(1)),
        Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2 =>
        {
          let part = |e: &Expr| match e {
            Expr::Integer(n) => Some(BigInt::from(*n)),
            Expr::BigInteger(n) => Some(n.clone()),
            _ => None,
          };
          (part(&args[0])?, part(&args[1])?)
        }
        Expr::Real(v) => f64_exact_ratio(*v)?,
        Expr::BigFloat(d, _) => bigfloat_exact_ratio(d)?,
        _ => return None,
      };
      if tn.is_negative() {
        return None;
      }
      // [x - dx, x + dx] over the common denominator den·td.
      let common = &den * &td;
      let lo = (&num * &td - &tn * &den, common.clone());
      let hi = (&num * &td + &tn * &den, common);
      Some(as_expr(simplest_rational_between(lo, hi)))
    }
  }
}

/// The exact binary fraction of a finite double: `x = n/d` with `d > 0`.
pub(super) fn f64_exact_ratio(x: f64) -> Option<(BigInt, BigInt)> {
  if !x.is_finite() {
    return None;
  }
  let bits = x.to_bits();
  let neg = bits >> 63 == 1;
  let exp = ((bits >> 52) & 0x7ff) as i64;
  let frac = bits & ((1u64 << 52) - 1);
  let (mant, e) = if exp == 0 {
    (frac, -1074i64)
  } else {
    (frac | (1u64 << 52), exp - 1075)
  };
  let mut n = BigInt::from(mant);
  if neg {
    n = -n;
  }
  if e >= 0 {
    Some((n << e as usize, BigInt::from(1)))
  } else {
    Some((n, BigInt::from(1) << (-e) as usize))
  }
}

/// Wolfram's default Rationalize acceptance for a machine real (see the
/// caller for the wolframscript-verified boundaries). Returns the accepted
/// rational, or None when x should stay a Real.
///
/// The rule: walk the continued-fraction convergents h/k of x's exact
/// binary value and accept the first one that reproduces x to machine
/// precision (within 4 ulps, or exactly) with |h|·k ≤ 2^39. The size
/// bound was bracketed against wolframscript: N[1/2^38] and
/// Rationalize[1234567.5] → 2469135/2 rationalize while N[1/2^40],
/// N[1000001/2^30], 1.234567 (|h|·k ≈ 1.2*10^12), and
/// N[999999/1000003] stay Real. An input suspiciously close to a half or
/// third — closer than 10^-5 but NOT machine-close, like 0.333333 or
/// 0.499999 — is ambiguous and stays Real (0.142857, one step further
/// from any t ≤ 3 fraction, still rationalizes to 142857/1000000).
fn rationalize_machine_default(x: f64) -> Option<(BigInt, BigInt)> {
  use num_traits::{Signed, Zero};
  let (num, den) = f64_exact_ratio(x)?;

  // Size bound |h|*k ≤ 2^38, pinned empirically against wolframscript:
  // 0.262143 (2.62*10^11) and N[1/2^38] (exactly 2^38) rationalize while
  // 0.333333, 0.499999, 0.276999 (2.77*10^11) and 0.524287 stay Real.
  // (A former looser 2^39 bound needed a wrong "close to s/2 or s/3"
  // ambiguity guard that also mis-bailed on 0.66667 -> 66667/100000.)
  let size_bound = BigInt::from(1u64) << 38;

  // Continued-fraction convergents h/k of num/den.
  let (mut p, mut q) = (num.clone(), den.clone());
  let (mut h_prev, mut k_prev) = (BigInt::zero(), BigInt::from(1));
  let (mut h_cur, mut k_cur) = (BigInt::from(1), BigInt::zero());
  // Machine-close means |num*k - h*den| / (den*k) ≤ 4*ulp(x). ulp(x) is
  // exactly 2^e for the same e that scales the mantissa, so
  // 4*ulp*den = 4*2^max(e,0) exactly (den = 2^-e when e < 0).
  let ulp_times_den: BigInt = if den > BigInt::from(1) {
    BigInt::from(1)
  } else {
    // den == 1: x = m*2^e with e ≥ 0; recover 2^e from num/mantissa scale.
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64;
    BigInt::from(1) << (exp - 1075).max(0) as usize
  };
  loop {
    if q.is_zero() {
      return None;
    }
    // Floor division (q is always positive here; the first p may be
    // negative for a negative x).
    let mut a = &p / &q;
    if (&p % &q) != BigInt::zero() && p < BigInt::zero() {
      a -= 1;
    }
    let r = &p - &a * &q;
    let h_next = &a * &h_cur + &h_prev;
    let k_next = &a * &k_cur + &k_prev;
    if k_next > BigInt::zero() {
      if h_next.abs() * &k_next > size_bound {
        return None;
      }
      let err_num = (&num * &k_next - &h_next * &den).abs();
      if err_num <= BigInt::from(4) * &k_next * &ulp_times_den {
        return Some((h_next, k_next));
      }
    }
    h_prev = h_cur;
    k_prev = k_cur;
    h_cur = h_next;
    k_cur = k_next;
    p = q;
    q = r;
  }
}

/// `Rationalize[x, 0]` for a machine real: the first continued-fraction
/// convergent h/k of x's exact binary value with
/// |x - h/k| <= 0.65 * $MachineEpsilon * |x|. The factor was fitted against
/// wolframscript on 42 values across magnitudes (41 match; the rest of the
/// rule is undocumented): 0.1 -> 1/10, N[Pi] -> 245850922/78256779,
/// Cos[0.3] -> 58592581/61331878.
fn rationalize_machine_zero_tolerance(x: f64) -> Option<(BigInt, BigInt)> {
  use num_traits::{Signed, Zero};
  let (num, den) = f64_exact_ratio(x)?;
  let scale = BigInt::from(20u32) << 52usize;
  let bound_factor = BigInt::from(13u32) * num.abs();
  let (mut p, mut q) = (num.clone(), den.clone());
  let (mut h_prev, mut k_prev) = (BigInt::zero(), BigInt::from(1));
  let (mut h_cur, mut k_cur) = (BigInt::from(1), BigInt::zero());
  while !q.is_zero() {
    let mut a = &p / &q;
    if !(&p % &q).is_zero() && p.is_negative() {
      a -= 1;
    }
    let r = &p - &a * &q;
    let h_next = &a * &h_cur + &h_prev;
    let k_next = &a * &k_cur + &k_prev;
    let err = (&num * &k_next - &h_next * &den).abs();
    if &err * &scale <= &bound_factor * &k_next {
      return Some((h_next, k_next));
    }
    h_prev = std::mem::replace(&mut h_cur, h_next);
    k_prev = std::mem::replace(&mut k_cur, k_next);
    p = std::mem::replace(&mut q, r);
  }
  Some((h_cur, k_cur))
}

/// Find rational with smallest denominator within tolerance.
/// Uses continued fractions with semi-convergent checking.
fn find_rational_smallest_denom(x: f64, tolerance: f64) -> (i64, i64) {
  if x == 0.0 {
    return (0, 1);
  }

  let sign: i64 = if x < 0.0 { -1 } else { 1 };
  let x = x.abs();

  // Any whole number will do: the one on the side of 0.
  let whole = x.floor();
  if whole < i64::MAX as f64 && x - whole < tolerance {
    return (sign * whole as i64, 1);
  }

  // p0, q0 = p_{n-2}, q_{n-2}; p1, q1 = p_{n-1}, q_{n-1}
  let mut p0: i64 = 0;
  let mut q0: i64 = 1;
  let mut p1: i64 = 1;
  let mut q1: i64 = 0;

  let mut xi = x;

  for _ in 0..50 {
    let ai = xi.floor() as i64;

    let Some(p2) = ai.checked_mul(p1).and_then(|v| v.checked_add(p0)) else {
      break;
    };
    let Some(q2) = ai.checked_mul(q1).and_then(|v| v.checked_add(q0)) else {
      break;
    };

    if q2 == 0 {
      break;
    }

    // Before accepting this full convergent, check semi-convergents
    // Semi-convergents: (p0 + j * p1) / (q0 + j * q1) for j = 1, ..., ai - 1.
    // The approximation error is monotone in j, so the smallest denominator
    // within tolerance is found at the smallest qualifying j. A partial
    // quotient `ai` can be astronomically large (e.g. Rationalize[0.333…3]
    // has a ~3.3*10^9 quotient), so cap the scan — beyond the cap the
    // denominator is far larger than the full convergent's anyway, and the
    // full convergent below is the better answer.
    if ai > 1 {
      let j_cap = ai.min(1_000_000);
      for j in 1..j_cap {
        let sp = p0 + j * p1;
        let sq = q0 + j * q1;
        if sq > 0 {
          let approx = sp as f64 / sq as f64;
          if (approx - x).abs() < tolerance {
            return (sign * sp, sq);
          }
        }
      }
    }

    // Check the full convergent
    let approx = p2 as f64 / q2 as f64;
    if (approx - x).abs() < tolerance {
      return (sign * p2, q2);
    }

    let frac = xi - ai as f64;
    if frac.abs() < 1e-15 {
      return (sign * p2, q2);
    }
    xi = 1.0 / frac;

    p0 = p1;
    q0 = q1;
    p1 = p2;
    q1 = q2;
  }

  (sign * p1, q1)
}

// ─── Numerator / Denominator ───────────────────────────────────────

/// Combine an exact complex rational expression (e.g. `3/7 + I/11`) into
/// `(numerator_expr, denominator_integer)`, where the numerator is an
/// integer (or `Complex[re, im]` with integer parts) and the denominator
/// is the LCM of the part denominators. Returns None if the expression
/// isn't a pure exact complex rational.
fn exact_complex_rational_numden(expr: &Expr) -> Option<(Expr, Expr)> {
  let ((rn, rd), (in_, id)) = try_extract_complex_exact(expr)?;
  let (rn, rd) = rat_reduce(rn, rd);
  let (in_, id) = rat_reduce(in_, id);
  if rd == 0 || id == 0 {
    return None;
  }
  let lcm_d = (rd / gcd_i128(rd, id)) * id;
  let re_num = rn * (lcm_d / rd);
  let im_num = in_ * (lcm_d / id);
  let num_expr = if im_num == 0 {
    Expr::Integer(re_num)
  } else {
    // Build re + im*I so Woxi's Plus/Times simplification formats it as
    // `33 + 7*I` instead of `Complex[33, 7]`.
    plus(vec![
      Expr::Integer(re_num),
      times(vec![Expr::Integer(im_num), id_expr("I")]),
    ])
  };
  let num_evaluated =
    crate::evaluator::evaluate_expr_to_expr(&num_expr).ok()?;
  Some((num_evaluated, Expr::Integer(lcm_d)))
}

/// A product holding a raw quotient node (`-(E^z/(-1 + 2*z))` as Together
/// can build it), rebuilt in canonical form so its factors are visible.
fn canonical_quotient_product(e: &Expr) -> Option<Expr> {
  if let Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand,
  } = e
  {
    let product = Expr::FunctionCall {
      name: "Times".to_string(),
      args: vec![Expr::Integer(-1), operand.as_ref().clone()].into(),
    };
    return Some(canonical_quotient_product(&product).unwrap_or(product));
  }
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Times"
    || !args.iter().any(|f| {
      matches!(
        f,
        Expr::BinaryOp {
          op: BinaryOperator::Divide,
          ..
        }
      ) || matches!(f, Expr::FunctionCall { name, .. } if name == "Times")
    })
  {
    return None;
  }
  let mut flat = Vec::new();
  for f in args {
    match f {
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        flat.push(left.as_ref().clone());
        flat.push(Expr::FunctionCall {
          name: "Power".to_string(),
          args: vec![right.as_ref().clone(), Expr::Integer(-1)].into(),
        });
      }
      Expr::FunctionCall { name, args: inner } if name == "Times" => {
        flat.extend(inner.iter().cloned());
      }
      other => flat.push(other.clone()),
    }
  }
  Some(Expr::FunctionCall {
    name: "Times".to_string(),
    args: flat.into(),
  })
}

/// Numerator[x] - Returns the numerator of a rational expression
pub fn numerator_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Numerator expects 1 or 2 arguments".into(),
    ));
  }
  // Optional Trig -> True option: return the trig-form numerator for
  // top-level Sin/Cos/Tan/Csc/Sec/Cot (and hyperbolic counterparts).
  let trig_option = args.len() == 2 && is_trig_true_option(&args[1]);
  if trig_option && let Some(n) = numerator_trig(&args[0]) {
    return Ok(n);
  }
  if let Some(flat) = canonical_quotient_product(&args[0]) {
    let mut rest = args.to_vec();
    rest[0] = flat;
    return numerator_ast(&rest);
  }
  // Exact complex rational: combine to common denominator and return the
  // integer (or Complex integer) numerator, e.g. 3/7 + I/11 → 33 + 7 I.
  // Only matches pure Plus of rationals/I — a single Rational is handled
  // below, and non-rational Plus falls through.
  if let Expr::FunctionCall { name, .. } = &args[0]
    && name == "Plus"
    && let Some((num, _den)) = exact_complex_rational_numden(&args[0])
  {
    return Ok(num);
  }
  match &args[0] {
    // Numerator[Rational[a, b]] → a
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      Ok(rargs[0].clone())
    }
    // Numerator[integer] → integer
    Expr::Integer(_) => Ok(args[0].clone()),
    // Numerator[real] → real
    Expr::Real(_) => Ok(args[0].clone()),
    // Numerator[a / b] (BinaryOp Divide) → a
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      ..
    } => Ok(left.as_ref().clone()),
    // Numerator[Times[...]] — collect non-denominator factors
    Expr::FunctionCall { name, args: targs } if name == "Times" => {
      let mut num_factors: Vec<Expr> = Vec::new();
      for factor in targs {
        if has_complex_number_exponent(factor) {
          num_factors.push(factor.clone());
        } else if let Some(neg_exp) = get_negative_power_exponent(factor) {
          // Power[base, negative] → skip (denominator factor)
          let _ = neg_exp;
        } else if let Some((above, _)) = split_exponent_sum(factor) {
          num_factors.push(above);
        } else if let Some((num_part, _)) = split_rational_power(factor) {
          // Sqrt[3/11] contributes Sqrt[3] to the numerator
          if !matches!(num_part, Expr::Integer(1)) {
            num_factors.push(num_part);
          }
        } else if let Expr::FunctionCall {
          name: rname,
          args: rargs,
        } = factor
        {
          if rname == "Rational" && rargs.len() == 2 {
            // Rational[a, b] → numerator contributes a
            num_factors.push(rargs[0].clone());
          } else {
            num_factors.push(factor.clone());
          }
        } else {
          num_factors.push(factor.clone());
        }
      }
      match num_factors.len() {
        0 => Ok(Expr::Integer(1)),
        1 => Ok(num_factors.into_iter().next().unwrap()),
        _ => {
          let product = times(num_factors);
          crate::evaluator::evaluate_expr_to_expr(&product)
        }
      }
    }
    other => {
      // A bare negative power (Power[base, -n], e.g. Numerator[x^-2]) is a
      // pure denominator, so its numerator is 1.
      if has_complex_number_exponent(other) {
        Ok(other.clone())
      } else if get_negative_power_exponent(other).is_some() {
        Ok(Expr::Integer(1))
      } else if let Some((above, _)) = split_exponent_sum(other) {
        crate::evaluator::evaluate_expr_to_expr(&above)
      } else if let Some((num_part, _)) = split_rational_power(other) {
        // Numerator[Sqrt[3/11]] → Sqrt[3]
        Ok(num_part)
      } else {
        Ok(other.clone())
      }
    }
  }
}

/// Denominator[x] - Returns the denominator of a rational expression
pub fn denominator_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Denominator expects 1 or 2 arguments".into(),
    ));
  }
  // Optional Trig -> True option enables denominator extraction
  // for top-level Tan/Cot/Sec/Csc and their hyperbolic counterparts.
  if let Some(flat) = canonical_quotient_product(&args[0]) {
    let mut rest = args.to_vec();
    rest[0] = flat;
    return denominator_ast(&rest);
  }
  let trig_option = args.len() == 2 && is_trig_true_option(&args[1]);
  if trig_option && let Some(d) = denominator_trig(&args[0]) {
    return Ok(d);
  }
  // Pure exact complex rational: 3/7 + I/11 → Denominator 77 (LCM).
  if let Expr::FunctionCall { name, .. } = &args[0]
    && name == "Plus"
    && let Some((_num, den)) = exact_complex_rational_numden(&args[0])
  {
    return Ok(den);
  }
  match &args[0] {
    // Denominator[Rational[a, b]] → b
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      Ok(rargs[1].clone())
    }
    // Denominator[integer] → 1
    Expr::Integer(_) => Ok(Expr::Integer(1)),
    // Denominator[real] → 1
    Expr::Real(_) => Ok(Expr::Integer(1)),
    // Denominator[a / b] → b
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      right,
      ..
    } => Ok(right.as_ref().clone()),
    // Denominator[Times[...]] — collect denominator factors
    Expr::FunctionCall { name, args: targs } if name == "Times" => {
      let mut denom_factors: Vec<Expr> = Vec::new();
      for factor in targs {
        if has_complex_number_exponent(factor) {
          continue;
        }
        if let Some((base, neg_exp)) = get_negative_power_exponent(factor) {
          // Power[base, -n] → denominator contributes Power[base, n]
          if matches!(neg_exp, Expr::Integer(1)) {
            denom_factors.push(base);
          } else {
            denom_factors.push(pow2(base, neg_exp));
          }
        } else if let Some((_, below)) = split_exponent_sum(factor) {
          denom_factors.push(below);
        } else if let Some((_, den_part)) = split_rational_power(factor) {
          // Sqrt[3/11] contributes Sqrt[11] to the denominator
          if !matches!(den_part, Expr::Integer(1)) {
            denom_factors.push(den_part);
          }
        } else if let Expr::FunctionCall {
          name: rname,
          args: rargs,
        } = factor
          && rname == "Rational"
          && rargs.len() == 2
        {
          // Rational[a, b] → denominator contributes b
          denom_factors.push(rargs[1].clone());
        }
      }
      match denom_factors.len() {
        0 => Ok(Expr::Integer(1)),
        1 => Ok(denom_factors.into_iter().next().unwrap()),
        _ => {
          let product = times(denom_factors);
          crate::evaluator::evaluate_expr_to_expr(&product)
        }
      }
    }
    other => {
      // A bare negative power (Power[base, -n] not inside a Times, e.g.
      // Denominator[x^-2]) contributes Power[base, n] to the denominator.
      if has_complex_number_exponent(other) {
        Ok(Expr::Integer(1))
      } else if let Some((base, pos_exp)) = get_negative_power_exponent(other) {
        if matches!(pos_exp, Expr::Integer(1)) {
          Ok(base)
        } else {
          Ok(pow2(base, pos_exp))
        }
      } else if let Some((_, below)) = split_exponent_sum(other) {
        crate::evaluator::evaluate_expr_to_expr(&below)
      } else if let Some((_, den_part)) = split_rational_power(other) {
        // Denominator[Sqrt[3/11]] → Sqrt[11]
        Ok(den_part)
      } else {
        Ok(Expr::Integer(1))
      }
    }
  }
}

/// Whether `e` is a power with a complex number as exponent, which has no
/// sign: `b^(-I)` stands above the fraction bar.
fn has_complex_number_exponent(e: &Expr) -> bool {
  crate::functions::symbolic_sums::as_power(e).is_some_and(|(_, exponent)| {
    try_extract_complex_exact(&exponent).is_some_and(|(_, im)| im.0 != 0)
  })
}

/// A power whose exponent is a sum with terms of either sign as what is above
/// and below the fraction bar: `y^(1 - a)` is `y` over `y^a`.
pub(crate) fn split_exponent_sum(factor: &Expr) -> Option<(Expr, Expr)> {
  let (base, exponent) = crate::functions::symbolic_sums::as_power(factor)?;
  // (With negative terms only, all of it is below.)
  let terms =
    crate::functions::polynomial_ast::collect_additive_terms(&exponent);
  if terms.len() > 1 {
    let turned: Option<Vec<Expr>> =
      terms.iter().map(negate_if_negative).collect();
    if let Some(turned) = turned {
      return Some((Expr::Integer(1), pow2(base.clone(), plus(turned))));
    }
  }
  crate::functions::polynomial_ast::together::exponent_sum_as_fraction(
    &base, &exponent,
  )
}

/// Match `Trig -> True` (or `Trig :> True`) option.
fn is_trig_true_option(expr: &Expr) -> bool {
  match expr {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      matches!(pattern.as_ref(), Expr::Identifier(s) if s == "Trig")
        && matches!(replacement.as_ref(), Expr::Identifier(s) if s == "True")
    }
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      matches!(&args[0], Expr::Identifier(s) if s == "Trig")
        && matches!(&args[1], Expr::Identifier(s) if s == "True")
    }
    _ => false,
  }
}

/// With `Trig -> True`, top-level Sin/Cos/Tan/Csc/Sec/Cot (and hyperbolic
/// counterparts) have a numerator obtained by writing the trig function in
/// its sin/cos identity form: Tan[x] -> Sin[x], Csc[x] -> 1, etc.
fn numerator_trig(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.len() != 1 {
    return None;
  }
  let arg = args[0].clone();
  match name.as_str() {
    "Sin" | "Cos" => Some(Expr::FunctionCall {
      name: name.clone(),
      args: vec![arg].into(),
    }),
    "Sinh" | "Cosh" => Some(Expr::FunctionCall {
      name: name.clone(),
      args: vec![arg].into(),
    }),
    // Tan[x] = Sin[x]/Cos[x]; Sec[x] = 1/Cos[x] -> numerator 1.
    "Tan" => Some(call1("Sin", arg)),
    "Sec" | "Csc" => Some(Expr::Integer(1)),
    "Tanh" => Some(call1("Sinh", arg)),
    "Sech" | "Csch" => Some(Expr::Integer(1)),
    // Cot[x] = Cos[x]/Sin[x]
    "Cot" => Some(call1("Cos", arg)),
    "Coth" => Some(call1("Cosh", arg)),
    _ => None,
  }
}

/// With `Trig -> True`, top-level Tan/Cot/Sec/Csc and their hyperbolic
/// counterparts have a denominator (the trig identity that puts them in
/// numerator/denominator form). Sin/Cos/Sinh/Cosh have denominator 1.
fn denominator_trig(expr: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if args.len() != 1 {
    return None;
  }
  let arg = args[0].clone();
  match name.as_str() {
    "Sin" | "Cos" | "Sinh" | "Cosh" => Some(Expr::Integer(1)),
    "Tan" | "Sec" => Some(call1("Cos", arg)),
    "Cot" | "Csc" => Some(call1("Sin", arg)),
    "Tanh" | "Sech" => Some(call1("Cosh", arg)),
    "Coth" | "Csch" => Some(call1("Sinh", arg)),
    _ => None,
  }
}

/// If expr is Power[base, neg_exp] where neg_exp is negative,
/// return Some((base, -neg_exp)) i.e. the base and the positive exponent.
/// E.g. Power[x, -2] → Some((x, 2)), Power[x, -1] → Some((x, 1)),
///      Power[y, Times[-1, m]] → Some((y, m)).
/// Split Power[Rational[p, q], e] with a POSITIVE non-integer numeric
/// exponent into its numerator and denominator parts: wolframscript gives
/// Numerator[Sqrt[3/11]] → Sqrt[3] and Denominator[5*(3/11)^(2/3)] →
/// 11^(2/3). A symbolic exponent keeps the power whole
/// (Numerator[(3/11)^x] → (3/11)^x), so only literal Rational exponents
/// match. Returns (p^e, q^e), both evaluated.
fn split_rational_power(expr: &Expr) -> Option<(Expr, Expr)> {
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
  let Expr::FunctionCall {
    name: bname,
    args: bargs,
  } = base
  else {
    return None;
  };
  if bname != "Rational" || bargs.len() != 2 {
    return None;
  }
  let (Expr::Integer(p), Expr::Integer(q)) = (&bargs[0], &bargs[1]) else {
    return None;
  };
  if *p <= 0 || *q <= 0 {
    return None;
  }
  let positive_fractional = matches!(
    exp,
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(n) if *n > 0)
        && matches!(&args[1], Expr::Integer(d) if *d > 0)
  );
  if !positive_fractional {
    return None;
  }
  let pow = |b: i128| {
    crate::evaluator::evaluate_expr_to_expr(&pow2(
      Expr::Integer(b),
      exp.clone(),
    ))
    .unwrap_or_else(|_| pow2(Expr::Integer(b), exp.clone()))
  };
  Some((pow(*p), pow(*q)))
}

pub fn get_negative_power_exponent(expr: &Expr) -> Option<(Expr, Expr)> {
  let (base, exp) = match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref().clone(), right.as_ref().clone()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (args[0].clone(), args[1].clone())
    }
    _ => return None,
  };
  negate_if_negative(&exp).map(|positive_exp| (base, positive_exp))
}

/// Return the negation of `exp` if it is recognisably negative (a negative
/// integer or rational literal, a unary-minus expression, or a product with
/// a negative exact leading coefficient — `-t`, `-2*t`, `-t/2`). An
/// *inexact* negative coefficient is not a denominator to wolframscript
/// (`Denominator[x^-1.5]` is 1), so those are left alone.
pub(crate) fn negate_if_negative(exp: &Expr) -> Option<Expr> {
  match exp {
    Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-n)),
    // A negative rational exponent (e.g. Power[x, -1/2] = 1/Sqrt[x]) is also a
    // denominator power: Rational[-n, d] negates to Rational[n, d].
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(n) if *n < 0) =>
    {
      if let Expr::Integer(n) = &args[0] {
        Some(call("Rational", vec![Expr::Integer(-n), args[1].clone()]))
      } else {
        None
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some(operand.as_ref().clone()),
    // The same shapes as parsed operators rather than evaluated calls:
    // `-t/2` reaches an unevaluated exponent as Divide[Times[-1, t], 2].
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      negate_if_negative(left).map(|positive| div2(positive, *right.clone()))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => negate_if_negative(left).map(|positive| {
      if matches!(&positive, Expr::Integer(1)) {
        right.as_ref().clone()
      } else {
        times2(positive, *right.clone())
      }
    }),
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      // Match Times[negative, rest...] as a negative form: the leading
      // coefficient flips sign, and a leading -1 disappears entirely.
      let rest = || {
        if args.len() == 2 {
          args[1].clone()
        } else {
          times(args[1..].to_vec())
        }
      };
      match &args[0] {
        Expr::Integer(-1) => Some(rest()),
        Expr::Integer(n) if *n < 0 => Some(times(
          [vec![Expr::Integer(-n)], args[1..].to_vec()].concat(),
        )),
        Expr::FunctionCall { name: rn, args: ra }
          if rn == "Rational"
            && ra.len() == 2
            && matches!(&ra[0], Expr::Integer(n) if *n < 0) =>
        {
          let Expr::Integer(n) = &ra[0] else {
            return None;
          };
          let positive =
            call("Rational", vec![Expr::Integer(-n), ra[1].clone()]);
          Some(times([vec![positive], args[1..].to_vec()].concat()))
        }
        _ => None,
      }
    }
    _ => None,
  }
}

// ─── Binomial ──────────────────────────────────────────────────────
