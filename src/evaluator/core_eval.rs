use super::*;

/// Whether `e` is a `ConditionalExpression[value, condition]`.
fn is_conditional_expression(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if name == "ConditionalExpression" && args.len() == 2)
}

/// Report that an in-place modification has nothing to modify:
/// `<Fn>::rvalue: <target> is not a variable with a value, so its value
/// cannot be changed.` The target renders in OutputForm, so a string shows
/// without its quotes, as wolframscript does.
fn emit_rvalue(fname: &str, target: &Expr) {
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    crate::syntax::MessagePiece::Text(format!("{fname}::rvalue: ")),
    crate::syntax::MessagePiece::Expr(target),
    crate::syntax::MessagePiece::Text(
      " is not a variable with a value, so its value cannot be changed."
        .to_string(),
    ),
  ]));
}

/// `I` and `Infinity` are symbols with values of their own
/// (`Complex[0, 1]`, `DirectedInfinity[1]`) that no assignment changes.
fn is_protected_value(name: &str) -> bool {
  matches!(name, "I" | "Infinity")
}

fn emit_protected_symbol(name: &str) {
  crate::emit_message(&format!("Set::wrsym: Symbol {name} is Protected."));
}

/// A compound-assignment call target with its arguments evaluated:
/// `f[1 + 1] += 2` reads and writes `f[2]`. Building it once keeps the
/// "does the target have a value?" comparison honest — the target only
/// counts as valueless when it evaluates back to exactly this form.
fn evaluated_call_target(expr: &Expr) -> Result<Expr, InterpreterError> {
  Ok(match expr {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(evaluate_expr_to_expr)
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(evaluated_call_target(func)?),
      args: args
        .iter()
        .map(evaluate_expr_to_expr)
        .collect::<Result<Vec<_>, _>>()?,
    },
    other => other.clone(),
  })
}

thread_local! {
  /// The enclosing abort handlers, innermost last: `true` for an
  /// `AbortProtect` (which defers an `Abort[]`), `false` for a `CheckAbort`
  /// (which catches it).
  static ABORT_HANDLERS: std::cell::RefCell<Vec<bool>> =
    const { std::cell::RefCell::new(Vec::new()) };
  /// An `Abort[]` was deferred by an enclosing `AbortProtect`.
  static ABORT_PENDING: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// Keeps an abort handler on `ABORT_HANDLERS` for the evaluation of its body,
/// popping it however that evaluation ends.
struct AbortHandlerGuard;

impl AbortHandlerGuard {
  fn push(protect: bool) -> Self {
    ABORT_HANDLERS.with(|h| h.borrow_mut().push(protect));
    AbortHandlerGuard
  }
}

impl Drop for AbortHandlerGuard {
  fn drop(&mut self) {
    ABORT_HANDLERS.with(|h| {
      h.borrow_mut().pop();
    });
  }
}

/// Is the innermost enclosing abort handler an `AbortProtect`?
fn abort_deferred() -> bool {
  ABORT_HANDLERS.with(|h| h.borrow().last() == Some(&true))
}

/// The order of two real numbers where their machine values cannot tell it.
pub(crate) fn exact_real_ord(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  exact_integer_ord(a, b).or_else(|| big_range_ord(a, b))
}

/// The order of two exact numbers with (almost) the same machine value,
/// `(10^20 - 1)^(1/20)` and 10, by the sign of their difference. Numbers no
/// precision tells apart are equal.
fn near_exact_ord(
  a: &Expr,
  b: &Expr,
  ma: f64,
  mb: f64,
) -> Option<std::cmp::Ordering> {
  use crate::functions::math_ast::{NumericSign, numeric_real_sign};
  if !ma.is_finite()
    || !mb.is_finite()
    || (ma - mb).abs() > 1e-10 * ma.abs().max(mb.abs())
    || crate::syntax::contains_inexact(a)
    || crate::syntax::contains_inexact(b)
  {
    return None;
  }
  let difference = plus2(a.clone(), times2(Expr::Integer(-1), b.clone()));
  Some(match crate::quietly(|| numeric_real_sign(&difference))? {
    NumericSign::Known(sign) => sign.cmp(&0),
    NumericSign::Undecidable => std::cmp::Ordering::Equal,
  })
}

/// The order of two real numbers at least one of which is an
/// arbitrary-precision number outside the machine range, where the f64
/// values both overflow (`1.*^400 > 10^399`) or underflow. Compared in
/// astro-float; `None` when the machine values decide it or either side is
/// not a real number.
pub(crate) fn big_range_ord(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  let is_literal = |e: &Expr| {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let machine = |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e);
  let decided = |v: Option<f64>| v.is_some_and(|x| x.is_finite() && x != 0.0);
  let (ma, mb) = (machine(a), machine(b));
  // A finite number whose machine value is not: `10^400`, `Pi*10^400`,
  // `10^-400`.
  let out_of_range = |e: &Expr, v: Option<f64>| match v {
    Some(x) if x.is_infinite() => {
      is_literal(e) || crate::functions::predicate_ast::is_numeric_q(e)
    }
    Some(0.0) => {
      matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
    }
    _ => false,
  };
  let has_bigfloat =
    matches!(a, Expr::BigFloat(..)) || matches!(b, Expr::BigFloat(..));
  let any_out_of_range = out_of_range(a, ma) || out_of_range(b, mb);
  // Every finite number lies between the infinities (`10^400 < Infinity`),
  // which its overflowed machine value cannot tell.
  if any_out_of_range {
    let infinity = |e: &Expr| {
      crate::functions::math_ast::try_eval_to_f64_with_infinity(e)
        .filter(|v| v.is_infinite())
    };
    match (out_of_range(a, ma), out_of_range(b, mb)) {
      (true, false) => {
        if let Some(v) = infinity(b) {
          return 0.0.partial_cmp(&v);
        }
      }
      (false, true) => {
        if let Some(v) = infinity(a) {
          return v.partial_cmp(&0.0);
        }
      }
      _ => {}
    }
  }
  if !any_out_of_range && !has_bigfloat {
    return near_exact_ord(a, b, ma?, mb?);
  }
  for (e, v) in [(a, ma), (b, mb)] {
    let comparable = is_literal(e)
      || any_out_of_range
        && v.is_some()
        && crate::functions::predicate_ast::is_numeric_q(e);
    if !comparable {
      return None;
    }
  }
  if decided(ma) && decided(mb) {
    return precise_ord(a, b);
  }
  // Numbers of different sign are ordered by it, however far outside
  // even arbitrary-precision range their magnitudes lie (`$MinNumber > 0`).
  let sign = |e: &Expr| match crate::functions::math_ast::numeric_real_sign(e) {
    Some(crate::functions::math_ast::NumericSign::Known(s)) => Some(s),
    _ => None,
  };
  if let (Some(sa), Some(sb)) = (sign(a), sign(b))
    && sa != sb
  {
    return Some(sa.cmp(&sb));
  }
  let rm = astro_float::RoundingMode::ToEven;
  let mut cc = crate::functions::math_ast::numerical::astro_consts().ok()?;
  let bits = 512;
  let x =
    crate::functions::math_ast::expr_to_bigfloat(a, bits, rm, &mut cc).ok()?;
  let y =
    crate::functions::math_ast::expr_to_bigfloat(b, bits, rm, &mut cc).ok()?;
  // Inexact numbers that agree up to the last seven bits (or the digits an
  // arbitrary-precision one commits to) are equal, as in `Equal`.
  let inexact = |e: &Expr| {
    crate::functions::math_ast::numeric_utils::contains_inexact_real(e)
  };
  if inexact(a) || inexact(b) {
    let precision = [a, b]
      .iter()
      .filter_map(|e| match e {
        Expr::BigFloat(_, p) => Some(*p),
        _ => None,
      })
      .fold(f64::INFINITY, f64::min);
    let tolerance = 2f64.powi(-46).max(10f64.powf(-(precision - 1.0).max(0.0)));
    let larger = if x.abs().cmp(&y.abs()).is_some_and(|c| c < 0) {
      y.abs()
    } else {
      x.abs()
    };
    let slack =
      larger.mul(&astro_float::BigFloat::from_f64(tolerance, bits), bits, rm);
    let gap = x.sub(&y, bits, rm).abs();
    if !gap.sub(&slack, bits, rm).is_positive() {
      return Some(std::cmp::Ordering::Equal);
    }
  }
  // By the sign of the difference: astro-float's `cmp` misorders a number
  // this far below 1 against zero.
  let d = x.sub(&y, bits, rm);
  Some(if d.is_zero() {
    std::cmp::Ordering::Equal
  } else if d.is_positive() {
    std::cmp::Ordering::Greater
  } else {
    std::cmp::Ordering::Less
  })
}

/// The order of two real numbers whose machine values nearly coincide, when
/// the less precise one has more digits than a machine number. As in
/// Wolfram, they count as equal while they differ by at most the last seven
/// bits of the shared precision.
pub(crate) fn precise_ord(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  let precision = |e: &Expr| match e {
    Expr::BigFloat(_, p) => Some(*p),
    _ => None,
  };
  let shared = match (precision(a), precision(b)) {
    (Some(p), Some(q)) => p.min(q),
    (Some(p), None) | (None, Some(p)) => p,
    (None, None) => return None,
  };
  let inexact = |e: &Expr| {
    crate::functions::math_ast::numeric_utils::contains_inexact_real(e)
  };
  if shared <= 16.0 || matches!(a, Expr::Real(_)) || matches!(b, Expr::Real(_))
  {
    return None;
  }
  // `Pi + 1.` is as precise as its machine real.
  if [a, b].iter().any(|e| precision(e).is_none() && inexact(e)) {
    return None;
  }
  let (x, y) = (
    crate::functions::math_ast::try_eval_to_f64(a)?,
    crate::functions::math_ast::try_eval_to_f64(b)?,
  );
  if (x - y).abs() > x.abs().max(y.abs()) * 2f64.powi(-40) {
    return x.partial_cmp(&y);
  }
  let rm = astro_float::RoundingMode::ToEven;
  let mut cc = crate::functions::math_ast::numerical::astro_consts().ok()?;
  let bits =
    crate::functions::math_ast::nominal_bits(shared.ceil() as usize + 20);
  let x =
    crate::functions::math_ast::expr_to_bigfloat(a, bits, rm, &mut cc).ok()?;
  let y =
    crate::functions::math_ast::expr_to_bigfloat(b, bits, rm, &mut cc).ok()?;
  let d = x.sub(&y, bits, rm);
  if d.is_zero() {
    return Some(std::cmp::Ordering::Equal);
  }
  // The ratio is far inside the machine range.
  let ratio = d.div(&x, bits, rm).abs();
  let digits = crate::functions::math_ast::numerical::bigfloat_to_string(
    &ratio, None, rm, &mut cc,
  )
  .ok()?;
  let ratio: f64 = digits.replace("*^", "e").parse().ok()?;
  Some(if ratio <= 128.0 * 10f64.powf(-shared) {
    std::cmp::Ordering::Equal
  } else if d.is_positive() {
    std::cmp::Ordering::Greater
  } else {
    std::cmp::Ordering::Less
  })
}

/// Compare two operands as exact integers when both are `Integer` /
/// `BigInteger`. f64 conversion silently rounds 1-ULP differences to
/// a tie above ~2^53, so `2^60 < 2^60 + 1` would otherwise return
/// False. Returns `None` if either side isn't an exact integer, in
/// which case the f64 path takes over.
fn exact_integer_ord(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  // Each side as an exact fraction with a positive denominator. Rationals are
  // included so a value too small for an f64 still compares correctly: without
  // this `10^-400 > 0` went through the f64 path, underflowed to 0.0 and
  // answered False.
  fn as_fraction(e: &Expr) -> Option<(BigInt, BigInt)> {
    match e {
      Expr::Integer(n) => Some((BigInt::from(*n), BigInt::from(1))),
      Expr::BigInteger(n) => Some((n.clone(), BigInt::from(1))),
      Expr::FunctionCall { name, args } if name == "Rational" => {
        let [n, d] = args.as_slice() else { return None };
        let (num, num_den) = as_fraction(n)?;
        let (den, den_den) = as_fraction(d)?;
        // Only a plain integer numerator and denominator make a Rational.
        if num_den != BigInt::from(1) || den_den != BigInt::from(1) {
          return None;
        }
        if num_traits::Zero::is_zero(&den) {
          return None;
        }
        // Keep the denominator positive so cross-multiplication preserves
        // the ordering.
        if den < BigInt::from(0) {
          Some((-num, -den))
        } else {
          Some((num, den))
        }
      }
      _ => None,
    }
  }
  let (an, ad) = as_fraction(a)?;
  let (bn, bd) = as_fraction(b)?;
  Some((an * bd).cmp(&(bn * ad)))
}

/// Whether `expr` is finished data — numbers, strings, and lists of them —
/// whose evaluation is itself whatever the environment holds.
pub(crate) fn is_inert_data(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::String(_) => true,
    Expr::FunctionCall { name, args }
      if name == "Rational" || name == "Complex" =>
    {
      args.iter().all(|a| {
        matches!(
          a,
          Expr::Integer(_)
            | Expr::BigInteger(_)
            | Expr::Real(_)
            | Expr::BigFloat(_, _)
        ) || matches!(a, Expr::FunctionCall { name, .. } if name == "Rational")
          && is_inert_data(a)
      })
    }
    Expr::List(items) => is_inert_list(items),
    _ => is_machine_complex_number(expr),
  }
}

/// A machine complex number in the shape arithmetic leaves it
/// (`build_complex_float_expr`): `re + im*I`, `re - im*I` or `im*I`, with
/// machine reals `re ≠ 0` and `im > 0`. Evaluating one gives it back.
fn is_machine_complex_number(expr: &Expr) -> bool {
  use crate::syntax::BinaryOperator;
  let imaginary_term = |e: &Expr| {
    matches!(e, Expr::BinaryOp { op: BinaryOperator::Times, left, right }
      if matches!(left.as_ref(), Expr::Real(im) if *im > 0.0 && im.is_finite())
        && matches!(right.as_ref(), Expr::Identifier(i) if i == "I"))
  };
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      left,
      right,
    } => {
      matches!(left.as_ref(), Expr::Real(re) if *re != 0.0 && re.is_finite())
        && (imaginary_term(right)
          // A machine complex number with an exactly zero imaginary part
          // keeps its `re + 0.*I` shape (`z Conjugate[z]` is one); without
          // this a whole array of them was re-evaluated on every lookup.
          || (matches!(expr, Expr::BinaryOp { op: BinaryOperator::Plus, .. })
            && matches!(right.as_ref(), Expr::BinaryOp {
              op: BinaryOperator::Times, left: z, right: i }
              if matches!(z.as_ref(), Expr::Real(im) if *im == 0.0)
                && matches!(i.as_ref(), Expr::Identifier(n) if n == "I"))))
    }
    // A unit coefficient alone is not kept (`1.*I` becomes `I`).
    Expr::BinaryOp { left, .. } => {
      imaginary_term(expr)
        && !matches!(left.as_ref(), Expr::Real(im) if *im == 1.0)
    }
    _ => false,
  }
}

/// Whether evaluating `expr` returns it unchanged: a number, a string, a
/// rational in lowest terms, or a list of those. Unlike `is_inert_data` this
/// rejects a `Rational[2, 4]` that still has to be reduced.
pub(crate) fn is_evaluated_data(expr: &Expr) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::String(_) => true,
    Expr::FunctionCall { name, args } if name == "Rational" => {
      matches!(
        args.as_slice(),
        [Expr::Integer(n), Expr::Integer(d)]
          if *d > 1 && crate::functions::math_ast::gcd_i128(*n, *d) == 1
      )
    }
    // A shared table of numbers (complex ones included, in the shape
    // arithmetic leaves them) answers in O(1) after the first time (a
    // memoized `f[1] = table` read element by element).
    Expr::List(_)
      if crate::syntax::shared_numeric_data_kind(expr)
        != crate::syntax::NOT_NUMERIC_DATA =>
    {
      true
    }
    Expr::List(items) => items.iter().all(is_evaluated_data),
    _ => false,
  }
}

/// A shared list (a large OwnValue) or a tree-backed one (built by
/// `Prepend`) whose elements are inert data: it holds no symbols, slots or
/// calls to evaluate, and is answered in O(1) after the first time.
pub(crate) fn is_shared_inert_list(items: &crate::ExprList) -> bool {
  (items.is_shared() || items.is_tree()) && is_inert_list(items)
}

/// `is_inert_data` of a list's elements, memoized on shared and tree-backed
/// lists so a symbol holding a large array answers in O(1) on every lookup.
fn is_inert_list(items: &crate::ExprList) -> bool {
  if items.is_shared() || items.is_tree() {
    items.cached_all(is_inert_data)
  } else {
    items.iter().all(is_inert_data)
  }
}

/// Lists at least this long are switched to the O(1)-clone shared
/// representation once they are a symbol's OwnValue.
const SHARE_MIN_LEN: usize = 16;

/// Switch `expr`'s large lists (and large argument lists) to the shared
/// representation, stopping at lists that already are shared.
pub(crate) fn share_large_lists(expr: &mut Expr, depth: usize) {
  let list = match expr {
    Expr::List(items) => items,
    Expr::FunctionCall { args, .. } => args,
    // An NDSolve result is `{{y -> InterpolatingFunction[…][t]}}`: its
    // tabulated points sit behind a rule and a curried call, and a copy of
    // the result must not copy them.
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      if depth < 64 {
        share_large_lists(pattern, depth + 1);
        share_large_lists(replacement, depth + 1);
      }
      return;
    }
    // Lists inside a curried call or an operator node (an
    // `InterpolatingFunction[…][x]` within a product) are shared too.
    Expr::CurriedCall { func, args } => {
      if depth < 64 {
        share_large_lists(func, depth + 1);
        for arg in args.iter_mut() {
          share_large_lists(arg, depth + 1);
        }
      }
      return;
    }
    Expr::BinaryOp { left, right, .. } => {
      if depth < 64 {
        share_large_lists(left, depth + 1);
        share_large_lists(right, depth + 1);
      }
      return;
    }
    Expr::Function { body } | Expr::NamedFunction { body, .. } => {
      if depth < 64 {
        share_large_lists(body, depth + 1);
      }
      return;
    }
    // Operator nodes (`f /@ list`, `f @@ x`, `e /. r`, `a[[i]]`, `a; b`).
    Expr::Map { func, list }
    | Expr::Apply { func, list }
    | Expr::MapApply { func, list } => {
      if depth < 64 {
        share_large_lists(func, depth + 1);
        share_large_lists(list, depth + 1);
      }
      return;
    }
    Expr::ReplaceAll { expr: e, rules }
    | Expr::ReplaceRepeated { expr: e, rules } => {
      if depth < 64 {
        share_large_lists(e, depth + 1);
        share_large_lists(rules, depth + 1);
      }
      return;
    }
    Expr::Part { expr: e, index } => {
      if depth < 64 {
        share_large_lists(e, depth + 1);
        share_large_lists(index, depth + 1);
      }
      return;
    }
    Expr::CompoundExpr(items) => {
      if depth < 64 {
        for item in items.iter_mut() {
          share_large_lists(item, depth + 1);
        }
      }
      return;
    }
    Expr::UnaryOp { operand, .. } => {
      if depth < 64 {
        share_large_lists(operand, depth + 1);
      }
      return;
    }
    _ => return,
  };
  // A tree is already O(1) to clone, and walking it mutably would copy
  // every chunk it shares with its other clones.
  if list.is_shared() || list.is_tree() {
    return;
  }
  if depth < 64 {
    for child in list.iter_mut() {
      share_large_lists(child, depth + 1);
    }
  }
  if list.len() >= SHARE_MIN_LEN {
    list.share();
  }
}

/// A copy of `name`'s stored OwnValue. Its large lists are made shared on
/// the first lookup, so later lookups copy a pointer instead of the array
/// (`Length[data]` inside a loop over a 10^5-element table).
pub(crate) fn stored_value_for_lookup(name: &str) -> Option<StoredValue> {
  ENV.with(|e| {
    // Some callers evaluate while still holding a shared borrow of ENV;
    // they get a plain copy, and the sharing happens on a later lookup.
    // Sharing changes how the value is stored, not what it is, so the
    // epoch stays put.
    let Ok(mut env) = e.try_borrow_mut_unversioned() else {
      return e.borrow().get(name).cloned();
    };
    let value = env.get_mut(name)?;
    if let StoredValue::ExprVal(x) = value {
      share_large_lists(x, 0);
    }
    Some(value.clone())
  })
}

/// `AppendTo[x, e]` / `PrependTo[x, e]` for the assignment `x = Append[x, e]`
/// / `x = Prepend[x, e]`, when `x` is a plain unprotected symbol that
/// currently holds a list and carries no upvalues.
fn self_append_as_append_to(lhs: &Expr, rhs: &Expr) -> Option<Expr> {
  let Expr::Identifier(var) = lhs else {
    return None;
  };
  let Expr::FunctionCall { name, args } = rhs else {
    return None;
  };
  let in_place = match name.as_str() {
    "Append" => "AppendTo",
    "Prepend" => "PrependTo",
    _ => return None,
  };
  if args.len() != 2
    || !matches!(&args[0], Expr::Identifier(v) if v == var)
    || var.starts_with('$')
    || crate::evaluator::pattern_matching::is_symbol_protected(var)
    || crate::UPVALUES.with(|m| m.borrow().contains_key(var))
  {
    return None;
  }
  let holds_list = ENV.with(|e| {
    e.try_borrow().is_ok_and(|env| {
      matches!(env.get(var), Some(StoredValue::ExprVal(Expr::List(_))))
    })
  });
  holds_list.then(|| call(in_place, args.to_vec()))
}

thread_local! {
  /// Tells the next `Expr::Part` evaluation that its base and indices are
  /// evaluated already (see `evaluate_part_of_evaluated`).
  static PART_ARGS_EVALUATED: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// Evaluates `part`, an `Expr::Part` chain built from the evaluated
/// arguments of a `Part[expr, i, …]` call, without evaluating them again.
pub(crate) fn evaluate_part_of_evaluated(
  part: &Expr,
) -> Result<Expr, InterpreterError> {
  PART_ARGS_EVALUATED.with(|c| c.set(true));
  let result = evaluate_expr_to_expr(part);
  PART_ARGS_EVALUATED.with(|c| c.set(false));
  result
}

/// Might re-evaluating `expr`, the stored value of `self_name`, give a
/// different result? A value that mentions only unbound symbols is already
/// at its fixed point and is returned as is; one that mentions a bound
/// symbol (`self_name` included) or is a call is evaluated again.
pub(super) fn needs_reevaluation(expr: &Expr, self_name: &str) -> bool {
  match expr {
    // The symbol itself counts too: `z = {z}` re-reads `z` without end, and
    // wolframscript stops it at $RecursionLimit.
    Expr::Identifier(n) => {
      n == self_name || ENV.with(|e| e.borrow().contains_key(n))
    }
    Expr::List(items) => {
      if is_shared_inert_list(items) {
        return false;
      }
      // Without calls, the answer is whether a mentioned symbol is bound,
      // read off the memo of a shared or tree-backed list.
      if items.memoizes()
        && let Some(names) = list_mentions(items)
        && names.iter().all(|(_, head)| !head)
      {
        return names.iter().any(|(n, _)| {
          n == self_name || ENV.with(|e| e.borrow().contains_key(n))
        });
      }
      // Elements other than lists first: a call answers at once, before a
      // value nested in itself step by step (`r = {r, x^i}`) is walked all
      // the way down.
      let is_list = |a: &&Expr| matches!(a, Expr::List(_));
      items
        .iter()
        .filter(|a| !is_list(a))
        .any(|a| needs_reevaluation(a, self_name))
        || items
          .iter()
          .filter(is_list)
          .any(|a| needs_reevaluation(a, self_name))
    }
    // FunctionCall / BinaryOp / UnaryOp / CurriedCall stored via SetDelayed
    // (`x := expr`) must be re-evaluated on each lookup — that is the whole
    // point of `:=`. Set (`x = expr`) evaluates the RHS first, so the stored
    // value would only be a FunctionCall when evaluation didn't reduce it
    // (e.g. `x = Sin[a]` with `a` unbound); re-evaluating those on lookup is
    // also the right behavior (matches wolframscript: when `a` later gets a
    // value, `x` picks it up).
    // An `InterpolatingFunction[…]` is finished data (an NDSolve or
    // Interpolation result): re-evaluating it would walk every tabulated
    // point on each lookup of the symbol that holds it.
    Expr::FunctionCall { name, .. } if name == "InterpolatingFunction" => false,
    // Likewise a structured `BSplineFunction[…]` (its control net can hold
    // an image's worth of samples).
    Expr::FunctionCall { name, args }
      if crate::syntax::is_structured_bspline(name, args) =>
    {
      false
    }
    Expr::FunctionCall { name, .. }
      if (name == "Rational" || name == "Complex") && is_inert_data(expr) =>
    {
      false
    }
    Expr::FunctionCall { .. } => true,
    Expr::BinaryOp { .. } => true,
    Expr::UnaryOp { .. } => true,
    Expr::CurriedCall { .. } => true,
    // `line := lines[[i]]` reads the part afresh each time, like a call.
    Expr::Part { .. } => true,
    Expr::Comparison { .. } => true,
    // `x := (n++; If[n < 3, x, n])` runs its statements on every read.
    Expr::CompoundExpr(_) => true,
    // Operator forms (`x := f /@ list`, `x := expr /. rules`) are calls too.
    Expr::Map { .. }
    | Expr::Apply { .. }
    | Expr::MapApply { .. }
    | Expr::ReplaceAll { .. }
    | Expr::ReplaceRepeated { .. }
    | Expr::PrefixApply { .. }
    | Expr::Postfix { .. } => true,
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      needs_reevaluation(pattern, self_name)
        || needs_reevaluation(replacement, self_name)
    }
    _ => false,
  }
}

/// Check whether user-defined rules (DownValues, or upvalues installed via
/// TagSetDelayed) are attached to the given head.
pub(crate) fn has_user_rules(name: &str) -> bool {
  crate::FUNC_DEFS.with(|m| m.borrow().contains_key(name))
}

/// Whether user-defined rules attached to `head` could apply to `args`.
///
/// An upvalue only fires when the symbol it is tagged on appears among the
/// operands, so unrelated upvalues must not divert an operation from its
/// built-in path (`Divide[37, 1.8]` stays a single IEEE division even while
/// some `mytag` carries upvalues on Times). A plain DownValue on the head
/// itself (`Unprotect[Times]; Times[x_, y_] := …`) has no such restriction and
/// always counts.
fn arith_rules_may_apply(head: &str, args: &[Expr]) -> bool {
  let rule_count =
    crate::FUNC_DEFS.with(|m| m.borrow().get(head).map_or(0, Vec::len));
  if rule_count == 0 {
    return false;
  }
  let tags_with_upvalues: Vec<String> = crate::UPVALUES.with(|m| {
    m.borrow()
      .iter()
      .filter(|(_, entries)| entries.iter().any(|e| e.0 == head))
      .map(|(tag, _)| tag.clone())
      .collect()
  });
  let upvalue_count = crate::UPVALUES.with(|m| {
    m.borrow()
      .values()
      .flatten()
      .filter(|entry| entry.0 == head)
      .count()
  });
  // More rules than accounted-for upvalues means at least one is a DownValue
  // on the head; those can match anything.
  if rule_count > upvalue_count {
    return true;
  }
  args.iter().any(|arg| {
    let arg_head = match arg {
      Expr::FunctionCall { name, .. } => name.as_str(),
      Expr::Identifier(s) => s.as_str(),
      _ => return false,
    };
    tags_with_upvalues.iter().any(|tag| tag == arg_head)
  })
}

/// Whether any user-defined rule — a DownValue, a memoized value, or an
/// upvalue of whatever tag — is attached to `head`, so that a call of it has
/// to go through the rule-aware function-call path.
pub(crate) fn head_has_user_rules(head: &str) -> bool {
  crate::FUNC_DEFS.with(|m| m.borrow().get(head).is_some_and(|v| !v.is_empty()))
    || crate::MEMO_VALUES
      .with(|m| m.borrow().get(head).is_some_and(|c| !c.is_empty()))
}

/// `-a`, `a - b` and `a / b` are shorthand for `Times[-1, a]`,
/// `Plus[a, Times[-1, b]]` and `Times[a, Power[b, -1]]`. When any head such a
/// shorthand expands to carries user-defined rules (typically upvalues
/// installed with TagSetDelayed), the expanded form has to be evaluated
/// through the rule-aware function-call path so those rules get a chance to
/// fire. Without it `mytag[3] - mytag[3]` collapses numerically to `0` instead
/// of reaching the `mytag` upvalues via `mytag[3] + mytag[-3]` and producing
/// `mytag[0]`.
///
/// Returns `None` when no such rule could apply (see `arith_rules_may_apply`),
/// leaving the built-in arithmetic path in charge. `head` is `"Minus"`,
/// `"Subtract"` or `"Divide"` with the matching arity; anything else is `None`.
pub fn expand_arith_shorthand(
  head: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // The inner call wraps the last operand; the outer one combines the result
  // with the remaining operand (absent for the unary `Minus`).
  let (inner_head, outer_head) = match (head, args.len()) {
    ("Minus", 1) => ("Times", None),
    ("Subtract", 2) => ("Times", Some("Plus")),
    ("Divide", 2) => ("Power", Some("Times")),
    _ => return None,
  };
  if !arith_rules_may_apply(inner_head, args)
    && !outer_head.is_some_and(|h| arith_rules_may_apply(h, args))
  {
    return None;
  }
  let last = args[args.len() - 1].clone();
  let inner_args = if inner_head == "Power" {
    [last, Expr::Integer(-1)]
  } else {
    [Expr::Integer(-1), last]
  };
  Some(
    evaluate_function_call_ast(inner_head, &inner_args).and_then(|inner| {
      match outer_head {
        Some(outer) => {
          evaluate_function_call_ast(outer, &[args[0].clone(), inner])
        }
        None => Ok(inner),
      }
    }),
  )
}

/// Check if a function has a specific Hold attribute (built-in or user-defined).
fn has_hold_attribute(name: &str, attr: u32) -> bool {
  get_builtin_attributes(name).contains(attr)
    || crate::func_attrs_contains(name, attr)
}

/// Whether `expr`'s head suppresses evaluation of the arguments it holds.
/// Used to decide whether a subexpression pulled out of it has to be evaluated
/// once it leaves the wrapper.
pub(crate) fn head_holds_arguments(expr: &Expr) -> bool {
  // `Function` holds its parameters and body (HoldAll).
  if matches!(expr, Expr::NamedFunction { .. } | Expr::Function { .. }) {
    return true;
  }
  let Expr::FunctionCall { name, .. } = expr else {
    return false;
  };
  use Attributes as A;
  let attr = A::HoldAll | A::HoldAllComplete | A::HoldFirst | A::HoldRest;
  has_hold_attribute(name, attr)
}

/// Whether `name` holds the argument at the 0-based position `index`.
/// Mirrors the Hold-attribute logic of `evaluate_args_with_hold`, including
/// its `Association` exception, for callers that walk arguments themselves
/// (the tracing functions).
pub(crate) fn holds_argument_at(name: &str, index: usize) -> bool {
  use Attributes as A;
  if has_hold_attribute(name, A::HoldAll)
    || (name != "Association" && has_hold_attribute(name, A::HoldAllComplete))
  {
    return true;
  }
  if index == 0 {
    has_hold_attribute(name, A::HoldFirst)
  } else {
    has_hold_attribute(name, A::HoldRest)
  }
}

/// Evaluate function arguments respecting Hold attributes.
/// Returns the evaluated (or held) arguments based on the function's attributes.
/// Held arguments still honor `Evaluate[expr]`: it forces evaluation of the
/// wrapped expression even though the surrounding head holds. HoldAllComplete
/// is the exception — it suppresses Evaluate too.
fn evaluate_args_with_hold(
  name: &str,
  args: &[Expr],
) -> Result<Vec<Expr>, InterpreterError> {
  // wolframscript reports HoldAllComplete on Association, but the kernel still
  // builds the association from evaluated parts (`<|a -> <|b -> 1|>|>` nests a
  // real association) — the attribute does not suppress evaluation there, so
  // neither does it here.
  use Attributes as A;
  let hold_all_complete =
    name != "Association" && has_hold_attribute(name, A::HoldAllComplete);
  let hold_all = has_hold_attribute(name, A::HoldAll) || hold_all_complete;
  let hold_first = has_hold_attribute(name, A::HoldFirst);
  let hold_rest = has_hold_attribute(name, A::HoldRest);

  let process_held = |arg: &Expr| -> Result<Expr, InterpreterError> {
    if hold_all_complete {
      Ok(arg.clone())
    } else {
      unwrap_top_level_evaluate(arg)
    }
  };

  // HoldAllComplete keeps `Sequence[…]` un-spliced (Wolfram preserves the
  // wrapper); other hold attributes still splice so multi-arg
  // `Evaluate[…]` produces a flat sequence in the surrounding context.
  let maybe_splice = |xs: Vec<Expr>| -> Vec<Expr> {
    if hold_all_complete {
      xs
    } else {
      splice_top_level_sequences(xs)
    }
  };
  if hold_all {
    let raw: Result<Vec<Expr>, _> = args.iter().map(process_held).collect();
    Ok(maybe_splice(raw?))
  } else if hold_first && !args.is_empty() {
    let mut result = vec![process_held(&args[0])?];
    for arg in &args[1..] {
      result.push(evaluate_argument(arg)?);
    }
    Ok(maybe_splice(result))
  } else if hold_rest && !args.is_empty() {
    let mut result = vec![evaluate_argument(&args[0])?];
    for arg in &args[1..] {
      result.push(process_held(arg)?);
    }
    Ok(maybe_splice(result))
  } else if name == "EventHandler"
    && args.len() >= 2
    && crate::is_visual_mode()
    && !crate::functions::graphics::live_mouse_events(&args[1..]).is_empty()
  {
    // A plot rendered as it is evaluated (`ArrayPlot`, …) is drawn here,
    // before the display pass that records the drawing areas of an
    // `EventHandler`'s graphics; draw it with its drawing area recorded
    // already, so a live widget can map mouse presses over it to
    // `MousePosition["Graphics"]`.
    let content = crate::functions::graphics::with_plot_frame_markers(|| {
      evaluate_argument(&args[0])
    })?;
    let mut result = vec![content];
    for arg in &args[1..] {
      result.push(evaluate_argument(arg)?);
    }
    Ok(result)
  } else {
    args.iter().map(evaluate_argument).collect::<Result<_, _>>()
  }
}

/// Evaluate one non-held argument, honoring the rule that an `Unevaluated`
/// wrapper *produced by* the evaluation is stripped and its content evaluated.
///
/// Wolfram keeps the wrapper only when `Unevaluated[…]` is written literally in
/// the argument list (`{0, Unevaluated[1 + 1], 9}` stays as-is), but strips it
/// as soon as it comes back out of a function: `If`, `Which`, `Switch`,
/// `Module` and ordinary downvalues all give `{0, 1, 5, 9}` for
/// `{0, If[True, Unevaluated[Sequence[1, 2 + 3]], {}], 9}`. That makes
/// `Unevaluated[Sequence[…]]` the idiomatic way to splice a variable number of
/// items into a list — common in Demonstrations, where a conditional adds
/// several graphics primitives at once.
///
/// The one evaluation that does *not* strip it is applying a pure function
/// whose body is literally `Unevaluated[…]`: `(Unevaluated[Sequence[#, #^2]]
/// &)[3]` and `Function[u, Unevaluated[Sequence[1, 2]]][7]` both keep the
/// wrapper in wolframscript (`{0, Unevaluated[Sequence[3, 3^2]], 9}`), the
/// same way a literal `Unevaluated[…]` argument does — the substituted body
/// *is* the argument's written form. A slot standing in for an already
/// `Unevaluated` argument (`(# &)[Unevaluated[Sequence[1, 2]]]`) is a
/// different body and still splices.
fn evaluate_argument(arg: &Expr) -> Result<Expr, InterpreterError> {
  let evaluated = evaluate_expr_to_expr(arg)?;
  if matches!(arg, Expr::FunctionCall { name, .. } if name == "Unevaluated")
    || applies_unevaluated_bodied_function(arg)
  {
    return Ok(evaluated);
  }
  match &evaluated {
    Expr::FunctionCall { name, args }
      if name == "Unevaluated" && args.len() == 1 =>
    {
      evaluate_expr_to_expr(&args[0])
    }
    _ => Ok(evaluated),
  }
}

/// Is `arg` the application of a pure function (`body &`, `Function[…]`)
/// whose body is a top-level `Unevaluated[…]`? Such a call answers with the
/// wrapper intact, so the caller must not strip it — see `evaluate_argument`.
fn applies_unevaluated_bodied_function(arg: &Expr) -> bool {
  let body = match arg {
    Expr::CurriedCall { func, .. } => match &**func {
      Expr::Function { body } => Some(&**body),
      Expr::NamedFunction { body, .. } => Some(&**body),
      // `Function[u, body]` / `Function[body]` written out in head form.
      Expr::FunctionCall { name, args }
        if name == "Function" && (1..=2).contains(&args.len()) =>
      {
        args.last()
      }
      _ => None,
    },
    _ => None,
  };
  matches!(body, Some(Expr::FunctionCall { name, args })
    if name == "Unevaluated" && args.len() == 1)
}

/// If `expr` is `Unevaluated[inner]`, return `inner`; otherwise return `expr`
/// unchanged. Used by select built-ins (Length, Sqrt, etc.) that consume
/// the Unevaluated wrapper before computing.
pub fn strip_unevaluated(expr: &Expr) -> Expr {
  strip_unevaluated_ref(expr).clone()
}

/// Borrowing form of `strip_unevaluated`, for callers that only inspect the
/// stripped expression (copying a large list just to count it is O(n)).
pub fn strip_unevaluated_ref(expr: &Expr) -> &Expr {
  if let Expr::FunctionCall { name, args } = expr
    && name == "Unevaluated"
    && args.len() == 1
  {
    return &args[0];
  }
  expr
}

/// The arguments of `arg` when it is `Evaluate[…]`, in either spelling:
/// `Evaluate[x]` or `x // Evaluate` (which stays an `Expr::Postfix` while
/// held).
pub fn evaluate_wrapper_args(arg: &Expr) -> Option<&[Expr]> {
  match arg {
    Expr::FunctionCall { name, args } if name == "Evaluate" => Some(args),
    Expr::Postfix { expr, func } if matches!(func.as_ref(), Expr::Identifier(f) if f == "Evaluate") => {
      Some(std::slice::from_ref(expr.as_ref()))
    }
    _ => None,
  }
}

/// If `arg` is `Evaluate[expr]`, evaluate `expr`. Otherwise return `arg`
/// unchanged. (Only the top-level Evaluate is unwrapped — nested calls
/// keep their normal evaluation rules.) Multi-argument
/// `Evaluate[a, b, …]` becomes `Sequence[a-evaluated, b-evaluated, …]`,
/// which the caller splices into the surrounding args.
pub fn unwrap_top_level_evaluate(arg: &Expr) -> Result<Expr, InterpreterError> {
  if let Some(args) = evaluate_wrapper_args(arg) {
    if args.len() == 1 {
      return evaluate_expr_to_expr(&args[0]);
    }
    let evaluated: Result<Vec<Expr>, _> =
      args.iter().map(evaluate_expr_to_expr).collect();
    return Ok(call("Sequence", evaluated?));
  }
  Ok(arg.clone())
}

/// Splice any top-level `Sequence[...]` elements in `args` into the list.
/// Required so that `Hold[Evaluate[1, 2]]` flattens to `Hold[1, 2]` (the
/// `Evaluate` produces a `Sequence` that gets spliced into Hold's args).
fn splice_top_level_sequences(args: Vec<Expr>) -> Vec<Expr> {
  let mut out = Vec::with_capacity(args.len());
  for a in args {
    if let Expr::FunctionCall { name, args: inner } = &a
      && name == "Sequence"
    {
      out.extend(inner.iter().cloned());
    } else {
      out.push(a);
    }
  }
  out
}

/// Helper to construct an RGBColor Expr from numeric values.
/// Uses Integer for whole numbers (0, 1) and Real for fractional values.
fn rgb_color_expr(r: f64, g: f64, b: f64) -> Expr {
  fn num(v: f64) -> Expr {
    if v == 0.0 {
      Expr::Integer(0)
    } else if v == 1.0 {
      Expr::Integer(1)
    } else {
      Expr::Real(v)
    }
  }
  call("RGBColor", vec![num(r), num(g), num(b)])
}

/// Helper to construct a GrayLevel Expr.
fn gray_level_expr(g: f64) -> Expr {
  fn num(v: f64) -> Expr {
    if v == 0.0 {
      Expr::Integer(0)
    } else if v == 1.0 {
      Expr::Integer(1)
    } else {
      Expr::Real(v)
    }
  }
  call1("GrayLevel", num(g))
}

/// Map named color identifiers to their Wolfram Language evaluation result.
/// Basic colors → RGBColor[r, g, b] or GrayLevel[g]
/// Light* colors → RGBColor[r, g, b] or GrayLevel[g]
pub fn named_color_expr(name: &str) -> Option<Expr> {
  Some(match name {
    // Basic colors
    "Red" => rgb_color_expr(1.0, 0.0, 0.0),
    "Green" => rgb_color_expr(0.0, 1.0, 0.0),
    "Blue" => rgb_color_expr(0.0, 0.0, 1.0),
    "Black" => gray_level_expr(0.0),
    "White" => gray_level_expr(1.0),
    "Gray" => gray_level_expr(0.5),
    "Cyan" => rgb_color_expr(0.0, 1.0, 1.0),
    "Magenta" => rgb_color_expr(1.0, 0.0, 1.0),
    "Yellow" => rgb_color_expr(1.0, 1.0, 0.0),
    "Brown" => rgb_color_expr(0.6, 0.4, 0.2),
    "Orange" => rgb_color_expr(1.0, 0.5, 0.0),
    "Pink" => rgb_color_expr(1.0, 0.5, 0.5),
    "Purple" => rgb_color_expr(0.5, 0.0, 0.5),
    // Light colors
    "LightRed" => rgb_color_expr(1.0, 0.85, 0.85),
    "LightBlue" => rgb_color_expr(0.87, 0.94, 1.0),
    "LightGreen" => rgb_color_expr(0.88, 1.0, 0.88),
    "LightGray" => gray_level_expr(0.85),
    "LightOrange" => rgb_color_expr(1.0, 0.9, 0.8),
    "LightYellow" => rgb_color_expr(1.0, 1.0, 0.85),
    "LightPurple" => rgb_color_expr(0.94, 0.88, 0.94),
    "LightCyan" => rgb_color_expr(0.9, 1.0, 1.0),
    "LightMagenta" => rgb_color_expr(1.0, 0.9, 1.0),
    "LightBrown" => rgb_color_expr(0.94, 0.91, 0.88),
    "LightPink" => rgb_color_expr(1.0, 0.925, 0.925),
    // Standard colors (WL 14.2+)
    "StandardRed" => rgb_color_expr(0.93, 0.27, 0.27),
    "StandardGreen" => rgb_color_expr(0.14, 0.8, 0.14),
    "StandardBlue" => rgb_color_expr(0.4, 0.6, 1.0),
    "StandardYellow" => rgb_color_expr(1.0, 0.75, 0.0),
    "StandardOrange" => rgb_color_expr(0.98, 0.56, 0.17),
    "StandardPurple" => rgb_color_expr(0.8, 0.3, 0.8),
    "StandardBrown" => rgb_color_expr(0.67, 0.54, 0.42),
    "StandardGray" => gray_level_expr(0.62),
    "StandardPink" => rgb_color_expr(1.0, 0.51, 0.51),
    "StandardCyan" => rgb_color_expr(0.0, 0.74, 0.74),
    "StandardMagenta" => rgb_color_expr(0.95, 0.43, 0.96),
    _ => return None,
  })
}

/// Map the shorthand line-style directives to the expression they evaluate
/// to. `Thick` is `Thickness[Large]`, `Dotted` is `Dashing[{0, Small}]`, and
/// so on — the same relationship [`named_color_expr`] captures for colors.
pub fn style_directive_expr(name: &str) -> Option<Expr> {
  let thickness = |size: &str| call1("Thickness", id_expr(size));
  let small = || id_expr("Small");
  let dashing =
    |segments: Vec<Expr>| call1("Dashing", Expr::List(segments.into()));
  Some(match name {
    "Thick" => thickness("Large"),
    "Thin" => thickness("Tiny"),
    "Dashed" => dashing(vec![small(), small()]),
    "Dotted" => dashing(vec![Expr::Integer(0), small()]),
    "DotDashed" => dashing(vec![Expr::Integer(0), small(), small(), small()]),
    _ => return None,
  })
}

/// Find the index of a Label[tag] in a list of expressions where `tag` matches `goto_tag`.
/// Both the goto tag and each label's tag are compared after evaluation,
/// since neither Goto nor Label has HoldAll.
pub fn find_label_index(exprs: &[Expr], goto_tag: &Expr) -> Option<usize> {
  let tag_str = expr_to_string(goto_tag);
  for (i, expr) in exprs.iter().enumerate() {
    if let Expr::FunctionCall { name, args } = expr
      && name == "Label"
      && args.len() == 1
    {
      // Evaluate the label's tag to match Goto's evaluated tag
      let label_tag =
        evaluate_expr_to_expr(&args[0]).unwrap_or_else(|_| args[0].clone());
      if expr_to_string(&label_tag) == tag_str {
        return Some(i);
      }
    }
  }
  None
}

/// Prepare arguments for iterating functions (Sum, Product, NSum).
/// The body (args[0]) is kept unevaluated to preserve the iteration variable.
/// Iterator specs (args[1..]) have their bounds evaluated but variable names preserved.
fn prepare_iterating_function_args(
  args: &[Expr],
) -> Result<Vec<Expr>, InterpreterError> {
  let mut result = Vec::new();

  // Body stays unevaluated
  result.push(args[0].clone());

  // Process iterator specs
  for arg in &args[1..] {
    if let Expr::List(items) = arg {
      if items.is_empty() {
        result.push(arg.clone());
        continue;
      }
      let mut new_items = Vec::new();
      // First element is the variable name — keep unevaluated
      new_items.push(items[0].clone());
      // Remaining elements are bounds — evaluate them
      for item in &items[1..] {
        new_items.push(evaluate_expr_to_expr(item)?);
      }
      result.push(Expr::List(new_items.into()));
    } else {
      result.push(evaluate_expr_to_expr(arg)?);
    }
  }

  Ok(result)
}

/// Early dispatch for FunctionCall in evaluate_expr_to_expr — handles held functions
/// before argument evaluation. Returns Some(result) if handled, None otherwise.
#[inline(never)]
fn evaluate_expr_to_expr_early_dispatch(
  name: &str,
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  match name {
    "Protect" | "Unprotect" | "Condition" | "MessageName" | "Attributes" => {
      // These hold their arguments, but `Evaluate[e]` still evaluates.
      if args.iter().any(|a| {
        matches!(a, Expr::FunctionCall { name, args } if name == "Evaluate" && args.len() == 1)
      }) {
        let mut evaluated = Vec::with_capacity(args.len());
        for a in args {
          match a {
            Expr::FunctionCall { name, args: inner }
              if name == "Evaluate" && inner.len() == 1 =>
            {
              evaluated.push(evaluate_expr_to_expr(&inner[0])?);
            }
            other => evaluated.push(other.clone()),
          }
        }
        return Ok(Some(evaluate_function_call_ast(name, &evaluated)?));
      }
      // MessageName holds only its symbol: the tag and language evaluate.
      if name == "MessageName" && args.len() > 1 {
        let mut evaluated = Vec::with_capacity(args.len());
        evaluated.push(args[0].clone());
        for a in &args[1..] {
          evaluated.push(evaluate_expr_to_expr(a)?);
        }
        return Ok(Some(evaluate_function_call_ast(name, &evaluated)?));
      }
      return Ok(Some(evaluate_function_call_ast(name, args)?));
    }
    #[cfg(not(target_arch = "wasm32"))]
    "Save" | "DumpSave" if !args.is_empty() => {
      // HoldRest: evaluate the file name, hold the symbols.
      let mut given = args.to_vec();
      given[0] = evaluate_expr_to_expr(&args[0])?;
      return Ok(Some(evaluate_function_call_ast(name, &given)?));
    }
    "CompoundExpression" => {
      if args.is_empty() {
        return Ok(Some(null_expr()));
      }
      let mut result = null_expr();
      let mut start_index = 0;
      'goto_loop: loop {
        // `start_index` is reassigned on a Goto and only takes effect on the
        // next `'goto_loop` pass, which is exactly the intent.
        #[allow(clippy::mut_range_bound)]
        for i in start_index..args.len() {
          match evaluate_expr_to_expr(&args[i]) {
            Ok(val) => {
              // A `Return[val]` produced by Block/Module/While/For
              // short-circuits the remaining statements — matching
              // wolframscript's CompoundExpression behavior.
              if is_literal_return(&val) {
                return Ok(Some(val));
              }
              result = val;
            }
            Err(InterpreterError::GotoSignal(tag)) => {
              if let Some(label_idx) = find_label_index(args, &tag) {
                start_index = label_idx + 1;
                continue 'goto_loop;
              }
              return Err(InterpreterError::GotoSignal(tag));
            }
            Err(e) => return Err(e),
          }
        }
        break;
      }
      // If the final value is a `Sequence[...]`, splice and take the last
      // spliced element — wolframscript yields `2` for
      // `a; Sequence[1, 2]`, not the whole Sequence. Empty sequences
      // collapse to Null.
      if let Expr::FunctionCall {
        name: n,
        args: seq_args,
      } = &result
        && n == "Sequence"
      {
        result = seq_args.last().cloned().unwrap_or_else(null_expr);
      }
      return Ok(Some(result));
    }
    "Pattern" if args.len() == 2 => {
      return Ok(Some(evaluate_pattern_function_ast(args)?));
    }
    "RuleDelayed" if args.len() == 2 => {
      return Ok(Some(evaluate_rule_delayed_ast(args)?));
    }
    "AbsoluteTiming" | "Timing" if args.len() == 1 => {
      let start = web_time::Instant::now();
      let result = evaluate_expr_to_expr(&args[0])?;
      let elapsed = start.elapsed().as_secs_f64();
      return Ok(Some(Expr::List(vec![Expr::Real(elapsed), result].into())));
    }
    // MaxMemoryUsed[expr]: the bytes needed while evaluating the held expr —
    // at least its result's ByteCount, or the process's peak growth when
    // the evaluation needed more transiently.
    "MaxMemoryUsed" if args.len() == 1 => {
      let before = crate::functions::memory::max_memory_used();
      let result = evaluate_expr_to_expr(&args[0])?;
      let growth = crate::functions::memory::max_memory_used() - before;
      let bytes = match crate::functions::predicate_ast::byte_count_ast(
        std::slice::from_ref(&result),
      )? {
        Expr::Integer(b) => b.max(growth),
        _ => growth,
      };
      return Ok(Some(Expr::Integer(bytes)));
    }
    "RepeatedTiming" if args.len() == 1 => {
      let mut times = Vec::new();
      let mut last_result = null_expr();
      let overall_start = web_time::Instant::now();
      for _ in 0..100 {
        let start = web_time::Instant::now();
        last_result = evaluate_expr_to_expr(&args[0])?;
        times.push(start.elapsed().as_secs_f64());
        if times.len() >= 3 && overall_start.elapsed().as_secs_f64() > 0.5 {
          break;
        }
      }
      times.sort_by(|a, b| a.partial_cmp(b).unwrap());
      let median = times[times.len() / 2];
      return Ok(Some(Expr::List(
        vec![Expr::Real(median), last_result].into(),
      )));
    }
    // The parallel forms hand their loop to Table: an inner iterator that
    // fails there is reported as Table's on each attempt, and the call
    // fails.
    "ParallelSum" | "ParallelProduct"
      if args.len() >= 3
        && let Some(reports) = parallel_inner_iterator_failure(args) =>
    {
      for message in reports {
        crate::emit_message(&message);
      }
      return Ok(Some(Expr::Identifier("$Failed".into())));
    }
    "Sum" | "Product" | "NSum" | "NProduct"
      if let Some(result) = malformed_sum_iterators(name, args) =>
    {
      return Ok(Some(result));
    }
    "Sum" | "ParallelSum" | "Product" | "ParallelProduct" | "NSum"
    | "NProduct"
      if let Some((rewritten, renamed)) = rename_compound_iterators(args) =>
    {
      return Ok(Some(evaluate_with_compound_iterators(&renamed, || {
        evaluate_expr_to_expr(&call(name, rewritten))
      })?));
    }
    "Sum" | "ParallelSum"
      if let Some(value) =
        crate::functions::list_helpers_ast::endlessly_repeated(args)? =>
    {
      return Ok(Some(value));
    }
    "Sum" | "ParallelSum" | "Product" | "ParallelProduct"
      if let Some((rewritten, fresh)) = name_count_only_iterators(args) =>
    {
      let result = evaluate_expr_to_expr(&call(name, rewritten))?;
      // A sum that stays symbolic must not leak the internal iterator name.
      let mut leaked = false;
      for name in fresh {
        leaked |= matches!(
          crate::functions::predicate_ast::free_q_ast(&[
            result.clone(),
            Expr::Identifier(name),
          ])?,
          Expr::Identifier(ref b) if b == "False"
        );
      }
      return Ok(Some(if leaked {
        crate::helpers::unevaluated(name, args)
      } else {
        result
      }));
    }
    "Sum" | "ParallelSum" if args.len() >= 2 => {
      let prepared = prepare_iterating_function_args(args)?;
      return Ok(Some(crate::functions::list_helpers_ast::sum_ast(
        &prepared,
      )?));
    }
    "Product" | "ParallelProduct" if args.len() >= 2 => {
      let prepared = prepare_iterating_function_args(args)?;
      return Ok(Some(crate::functions::list_helpers_ast::product_ast(
        &prepared,
      )?));
    }
    "NSum" | "NProduct"
      if let Some(message) =
        crate::evaluator::dispatch::argument_messages::repeated_iterator(
          name, args,
        ) =>
    {
      crate::emit_message(&message);
      return Ok(Some(crate::helpers::unevaluated(name, args)));
    }
    "NSum" | "NProduct"
      if let Some(Expr::List(spec)) = args.get(1)
        && let Some(var) = spec.first()
        && crate::functions::calculus_ast::is_invalid_calculus_variable(
          var,
        ) =>
    {
      crate::emit_message(
        &crate::functions::list_helpers_ast::iterator_variable_message(
          name, var,
        ),
      );
      return Ok(Some(crate::helpers::unevaluated(name, args)));
    }
    "NSum" if args.len() >= 2 => {
      let prepared = prepare_iterating_function_args(args)?;
      return Ok(Some(crate::functions::math_ast::nsum_ast(&prepared)?));
    }
    "NProduct" if args.len() >= 2 => {
      let prepared = prepare_iterating_function_args(args)?;
      return Ok(Some(crate::functions::math_ast::nproduct_ast(&prepared)?));
    }
    _ => {}
  }
  Ok(None)
}

/// The messages for an inner iterator of `ParallelSum`/`ParallelProduct`
/// that fails in the `Table` they hand their loop to (one per attempt).
fn parallel_inner_iterator_failure(args: &[Expr]) -> Option<Vec<String>> {
  use crate::functions::list_helpers_ast as lh;
  let iters =
    lh::table_counted_iterators(lh::table_evaluate_iterators(&args[1..]));
  let (msg, idx) = lh::table_iterator_failure("Table", &iters)?;
  if idx == 0 {
    return None;
  }
  let reports = lh::iterator_failure_reports(&iters, idx, &msg)?;
  // Each attempt at an infinite range in infinite steps fails on its own.
  if lh::is_endless_range(&iters[idx]) {
    let mut messages = vec![msg.clone()];
    for _ in 1..reports {
      messages.push(lh::ENDLESS_STEP.to_string());
      messages.push(msg.clone());
    }
    return Some(messages);
  }
  Some(vec![msg; reports])
}

/// `Sum[expr, {n}]` and `Product[expr, {n}]` add or multiply `n` copies of
/// `expr`, evaluating it afresh for each one (as `Table[expr, {n}]` does).
/// Give each such count-only iterator its own fresh, unused variable so the
/// regular `{i, n}` machinery handles it; returns the rewritten `args` and
/// the fresh names, or `None` when no iterator is count-only.
fn name_count_only_iterators(
  args: &[Expr],
) -> Option<(Vec<Expr>, Vec<String>)> {
  // `{Method -> Automatic}` is a list of options, not a count.
  let count_only = |it: &Expr| {
    matches!(it, Expr::List(items) if items.len() == 1
      && !is_valid_replace_rules(&items[0]))
  };
  if args.len() < 2 || !args[1..].iter().any(count_only) {
    return None;
  }
  let mut fresh_names = Vec::new();
  let mut rewritten = args.to_vec();
  for spec in &mut rewritten[1..] {
    if count_only(spec)
      && let Expr::List(items) = spec
    {
      let fresh = crate::functions::scoping::unique_symbol("iterator");
      *spec = Expr::List(
        vec![Expr::Identifier(fresh.clone()), items[0].clone()].into(),
      );
      fresh_names.push(fresh);
    }
  }
  Some((rewritten, fresh_names))
}

/// `Sum`/`Product` (and the numeric forms) with an iterator that is `{}` or
/// has more than four entries. A trailing `{}` after another iterator is
/// dropped, as by wolframscript; any other one is reported (`::itform`, or
/// `::itfn` for `NSum`/`NProduct`) and the call stays unevaluated.
fn malformed_sum_iterators(name: &str, args: &[Expr]) -> Option<Expr> {
  // With no iterator at all, the first option is taken for one.
  if let [_, option @ Expr::Rule { .. }, rest @ ..] = args
    && rest.iter().all(|a| matches!(a, Expr::Rule { .. }))
  {
    let (tag, text) = if matches!(name, "NSum" | "NProduct") {
      ("itfn", "{} does not have the correct form for an iterator.")
    } else {
      (
        "vloc",
        "The variable {} cannot be localized so that it can be assigned to \
         numerical values.",
      )
    };
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!("{name}::{tag}: {text}"),
      &[option],
    ));
    return Some(crate::helpers::unevaluated(name, args));
  }
  if matches!(name, "Sum" | "Product" | "NSum" | "NProduct")
    && args.len() > 2
    && let Some(Ok(result)) =
      crate::evaluator::dispatch::unknown_options::check_unknown_options(
        name, args,
      )
  {
    return Some(result);
  }
  // A number is no iterator: the summand of a call without one is evaluated.
  if matches!(name, "Sum" | "Product")
    && args.iter().skip(1).any(|a| {
      matches!(a, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
    })
  {
    let mut shown = args.to_vec();
    shown[0] = evaluate_expr_to_expr(&args[0]).unwrap_or(args[0].clone());
    // A list is summed element by element.
    fn each(name: &str, summand: &Expr, rest: &[Expr]) -> Expr {
      if let Expr::List(items) = summand {
        return Expr::List(items.iter().map(|e| each(name, e, rest)).collect());
      }
      // The empty sum of zeros and product of ones.
      let neutral = i128::from(name == "Product");
      if matches!(summand, Expr::Integer(n) if *n == neutral) {
        return summand.clone();
      }
      let mut args = vec![summand.clone()];
      args.extend_from_slice(rest);
      crate::helpers::unevaluated(name, &args)
    }
    return Some(each(name, &shown[0], &shown[1..]));
  }
  let is_empty = |e: &Expr| matches!(e, Expr::List(items) if items.is_empty());
  let iterator_end = args.iter().rposition(|a| {
    !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
  })?
    + 1;
  let mut end = iterator_end;
  while end > 2 && is_empty(&args[end - 1]) {
    end -= 1;
  }
  let bad = (1..end).find(|&i| {
    matches!(&args[i], Expr::List(items) if items.is_empty() || items.len() > 4)
  });
  let Some(i) = bad else {
    if let Some(result) = unusable_sum_variable(name, args, end) {
      return Some(result);
    }
    // The number of steps of size zero is infinite.
    if args[1..end].iter().any(|a| {
      matches!(a, Expr::List(items)
        if items.len() == 4
          && matches!(items[3], Expr::Integer(0))
          && crate::syntax::expr_to_string(&items[1])
            != crate::syntax::expr_to_string(&items[2]))
    }) {
      let _ = crate::evaluator::evaluate_function_call_ast(
        "Power",
        &[Expr::Integer(0), Expr::Integer(-1)],
      );
      return Some(crate::helpers::unevaluated(name, args));
    }
    if end == iterator_end {
      return None;
    }
    let kept: Vec<Expr> = args[..end]
      .iter()
      .chain(&args[iterator_end..])
      .cloned()
      .collect();
    return Some(
      evaluate_expr_to_expr(&call(name, kept))
        .unwrap_or_else(|_| crate::helpers::unevaluated(name, args)),
    );
  };
  use crate::syntax::MessagePiece;
  let numeric = matches!(name, "NSum" | "NProduct");
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(if numeric {
      format!("{name}::itfn: ")
    } else {
      format!("{name}::itform: Argument ")
    }),
    MessagePiece::Expr(&args[i]),
    MessagePiece::Text(if numeric {
      " does not have the correct form for an iterator.".to_string()
    } else {
      format!(
        " at position {} does not have the correct form for an iterator.",
        i + 1
      )
    }),
  ]));
  Some(crate::helpers::unevaluated(name, args))
}

fn arithmetic_or_ratio(e: &Expr) -> bool {
  matches!(
    e,
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } | Expr::FunctionCall { .. }
  )
}

/// Whether an iterator with these bounds takes no value.
fn empty_range(bounds: &[Expr]) -> bool {
  let (min, max, step) = match bounds {
    [max] => (Expr::Integer(1), max.clone(), Expr::Integer(1)),
    [min, max] => (min.clone(), max.clone(), Expr::Integer(1)),
    [min, max, step] => (min.clone(), max.clone(), step.clone()),
    _ => return false,
  };
  let steps = crate::helpers::div2(crate::helpers::minus2(max, min), step);
  evaluate_expr_to_expr(&steps).is_ok_and(|steps| {
    crate::functions::math_ast::try_eval_to_f64(&steps)
      .is_some_and(|steps| steps < 0.0)
  })
}

/// A number or an arithmetic expression in place of the variable of `Sum` or
/// `Product` cannot take values: the call stays as written.
fn unusable_sum_variable(
  name: &str,
  args: &[Expr],
  end: usize,
) -> Option<Expr> {
  if !matches!(name, "Sum" | "Product") {
    return None;
  }
  let neutral = i128::from(name == "Product");
  if matches!(&args[0], Expr::Integer(n) if *n == neutral) {
    return None;
  }
  let arithmetic = |e: &Expr| match e {
    Expr::BinaryOp { op, .. } => {
      use crate::syntax::BinaryOperator as B;
      matches!(op, B::Plus | B::Minus | B::Times | B::Divide | B::Power)
    }
    Expr::FunctionCall { name, .. } => {
      matches!(name.as_str(), "Plus" | "Times" | "Power")
    }
    _ => false,
  };
  use crate::functions::list_helpers_ast as lh;
  let (position, var, message) =
    args[1..end]
      .iter()
      .enumerate()
      .find_map(|(i, spec)| match spec {
        Expr::List(items)
          if items.len() >= 2 && !lh::is_iterator_variable(&items[0]) =>
        {
          let message = lh::iterator_variable_message(name, &items[0]);
          // (A protected head is only noted once the bounds are known.)
          let known = !items[1..].iter().any(|bound| {
            crate::evaluator::has_free_symbols(bound)
              || crate::functions::expr_form::infinity_children(bound).is_some()
              || matches!(bound, Expr::Identifier(s) if s == "Infinity")
          });
          let message =
            Some(message).filter(|m| known || !m.contains("::write: "));
          Some((i, &items[0], message))
        }
        Expr::List(_) => None,
        Expr::String(_) | Expr::Rule { .. } | Expr::RuleDelayed { .. } => {
          Some((i, spec, None))
        }
        // A function of the system takes no values either.
        Expr::Function { .. } => Some((i, spec, None)),
        Expr::FunctionCall { name, args }
          if !args.is_empty()
            && crate::evaluator::functions::is_builtin_symbol(name)
            && !matches!(name.as_str(), "Subscript" | "Sequence") =>
        {
          Some((i, spec, None))
        }
        other => arithmetic(other).then_some((i, other, None)),
      })?;
  // No value to take is no failure: the sum is empty.
  if let Expr::List(items) = &args[position + 1]
    && arithmetic_or_ratio(&items[0])
    && empty_range(&items[1..])
  {
    return Some(Expr::Integer(neutral));
  }
  // (An inner iterator fails on each attempt.)
  for _ in 0..if position == 0 { 1 } else { 4 } {
    if let Some(message) = &message {
      crate::emit_message(message);
    }
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::vloc: The variable "),
      var,
      " cannot be localized so that it can be assigned to numerical values.",
    ));
  }
  Some(crate::helpers::unevaluated(name, args))
}

/// An iterator variable may be any compound expression, not just a symbol:
/// `Table[Subscript[x, 1]^2, {Subscript[x, 1], 3}]`. Rename each such
/// iterator of an iterating function's `args` (body first) to a fresh symbol
/// throughout the body and the later iterators; `None` when every iterator
/// is already a symbol. Alongside the rewritten `args` come the
/// `(fresh, original)` pairs that [`restore_compound_iterators`] maps back.
pub fn rename_compound_iterators(
  args: &[Expr],
) -> Option<(Vec<Expr>, Vec<(Expr, Expr)>)> {
  let compound_var = |it: &Expr| match it {
    Expr::List(items)
      if items.len() >= 2
        && matches!(
          items[0],
          Expr::FunctionCall { .. } | Expr::Constant(_)
        )
        && crate::functions::list_helpers_ast::is_iterator_variable(
          &items[0],
        ) =>
    {
      Some(items[0].clone())
    }
    _ => None,
  };
  if args.len() < 2 || !args[1..].iter().any(|it| compound_var(it).is_some()) {
    return None;
  }
  let mut rewritten = args.to_vec();
  let mut renamed = Vec::new();
  for i in 1..rewritten.len() {
    let Some(var) = compound_var(&rewritten[i]) else {
      continue;
    };
    let fresh =
      Expr::Identifier(crate::functions::scoping::unique_symbol("iterator"));
    let substitute = |e: &Expr| {
      crate::functions::polynomial_ast::solve::substitute_expr(e, &var, &fresh)
    };
    rewritten[0] = substitute(&rewritten[0]);
    for spec in &mut rewritten[i..] {
      *spec = substitute(spec);
    }
    renamed.push((fresh, var));
  }
  Some((rewritten, renamed))
}

thread_local! {
  /// The compound iterators in use: their fresh names and what was written.
  static WRITTEN_ITERATORS: std::cell::RefCell<Vec<(Expr, Expr)>> =
    const { std::cell::RefCell::new(Vec::new()) };
}

/// `e` as it was written, with the compound iterators in place of the fresh
/// names that stand for them.
pub fn with_written_iterators(e: &Expr) -> Expr {
  WRITTEN_ITERATORS.with(|w| {
    w.borrow().iter().fold(e.clone(), |acc, (fresh, var)| {
      crate::functions::polynomial_ast::solve::substitute_expr(&acc, fresh, var)
    })
  })
}

/// Run the iteration `run` of a call whose compound iterators
/// [`rename_compound_iterators`] renamed.
///
/// Wolfram gives the compound variable itself the current value while the
/// loop runs, so the body also sees it where it is only built at run time
/// (`data[[Plus @@ Array[i, 2]]]`, or a function `g[] := i[1]` called from
/// the body): each `i[1]` is defined as its fresh name for the duration of
/// the loop, and the head's earlier definitions are restored afterwards.
/// The original variables are also put back wherever the fresh names
/// survive in the result — in held parts the iteration never evaluated
/// (`Table[Hold[x[1]], {x[1], 2}]` is `{Hold[x[1]], Hold[x[1]]}`).
pub fn evaluate_with_compound_iterators(
  renamed: &[(Expr, Expr)],
  run: impl FnOnce() -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let mut saved: Vec<(String, Expr)> = Vec::new();
  for (fresh, var) in renamed {
    let Expr::FunctionCall { name: head, .. } = var else {
      continue;
    };
    if crate::evaluator::pattern_matching::is_symbol_protected(head) {
      continue;
    }
    if !saved.iter().any(|(h, _)| h == head) {
      let current = evaluate_expr_to_expr(&call(
        "DownValues",
        vec![Expr::Identifier(head.clone())],
      ))?;
      saved.push((head.clone(), current));
    }
    evaluate_expr_to_expr(&call(
      "SetDelayed",
      vec![var.clone(), fresh.clone()],
    ))?;
  }
  let depth = WRITTEN_ITERATORS.with(|w| {
    let mut written = w.borrow_mut();
    written.extend(renamed.iter().cloned());
    written.len() - renamed.len()
  });
  let result = run();
  WRITTEN_ITERATORS.with(|w| w.borrow_mut().truncate(depth));
  for (head, values) in saved.into_iter().rev() {
    evaluate_expr_to_expr(&call(
      "Set",
      vec![call("DownValues", vec![Expr::Identifier(head)]), values],
    ))?;
  }
  Ok(renamed.iter().fold(result?, |acc, (fresh, var)| {
    crate::functions::polynomial_ast::solve::substitute_expr(&acc, fresh, var)
  }))
}

/// Whether an expression is a valid rules slot for ReplaceAll /
/// ReplaceRepeated: a single Rule/RuleDelayed, or a (possibly nested)
/// list of such rules. Anything else triggers ReplaceAll::reps in
/// Wolfram.
fn is_valid_replace_rules(expr: &Expr) -> bool {
  match expr {
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
    Expr::FunctionCall { name, .. }
      if name == "Rule" || name == "RuleDelayed" =>
    {
      true
    }
    Expr::List(items) => items.iter().all(is_valid_replace_rules),
    // An Association is accepted anywhere a list of rules is expected: it
    // behaves as if it were the list of its key -> value pairs.
    Expr::Association(_) => true,
    _ => false,
  }
}

/// Emit the `reps` message for a replacement-rules argument that is neither a
/// rule, a list of rules, nor a dispatch table, and report whether it did.
///
/// wolframscript shows the offending argument as a list of rules, so a bare
/// rule is displayed wrapped in braces while one that is already a list is
/// shown as is.
/// Whether `expr` is `Return[]` or `Return[val]`. A `Return` is a value like
/// any other (`{Return[1], 2}` stays) that `CompoundExpression` and the loops
/// stop at and that definitions, `Do` and `Scan` take the value of.
pub fn is_literal_return(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, args }
    if name == "Return" && args.len() <= 1)
}

/// The value a `Return` that reaches a definition stands for, and anything
/// else as it is.
pub fn take_return(expr: Expr) -> Expr {
  match &expr {
    Expr::FunctionCall { args, .. } if is_literal_return(&expr) => {
      args.first().cloned().unwrap_or_else(null_expr)
    }
    _ => expr,
  }
}

/// `expr /. {rules1, …}` where every element is a list, but not all of them
/// rules: each is applied (and reported) on its own.
pub(crate) fn replace_by_each_list(
  head: &str,
  expr: &Expr,
  rules: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::List(lists) = rules else {
    return None;
  };
  if lists.is_empty()
    || is_valid_replace_rules(rules)
    || !lists.iter().all(|l| matches!(l, Expr::List(_)))
  {
    return None;
  }
  let results = lists
    .iter()
    .map(|l| evaluate_function_call_ast(head, &[expr.clone(), l.clone()]))
    .collect::<Result<Vec<_>, _>>();
  Some(results.map(|r| Expr::List(r.into())))
}

pub(crate) fn reject_invalid_replace_rules(head: &str, rules: &Expr) -> bool {
  if let Expr::List(items) = rules
    && head != "ReplaceList"
    && items.iter().any(|i| matches!(i, Expr::List(_)))
    && !items.iter().all(|i| matches!(i, Expr::List(_)))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::rmix: Elements of "),
      rules,
      " are a mixture of lists and nonlists.",
    ));
    return true;
  }
  if is_valid_replace_rules(rules) {
    // (A left-hand side that is no valid pattern matches nothing.)
    let each: Vec<&Expr> = match rules {
      Expr::List(items) => items.iter().collect(),
      one => vec![one],
    };
    // (Replace checks its own.)
    for rule in each.into_iter().filter(|_| head == "ReplaceAll") {
      if let Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } =
        rule
        && matches!(pattern.as_ref(), Expr::FunctionCall { .. } | Expr::List(_))
      {
        crate::evaluator::pattern_matching::report_invalid_repetition(pattern);
      }
    }
    return false;
  }
  let shown = match rules {
    Expr::List(_) => rules.clone(),
    _ => Expr::List(vec![rules.clone()].into()),
  };
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{head}::reps: "),
    &shown,
    " is neither a list of replacement rules nor a valid dispatch table and \
     so cannot be used for replacing.",
  ));
  true
}

/// Evaluate an Expr AST and return a new Expr (not a string).
/// This is the core function for AST-based evaluation without string round-trips.
pub fn evaluate_expr_to_expr(expr: &Expr) -> Result<Expr, InterpreterError> {
  // Dynamically grow the stack when running low. This prevents stack
  // overflows in debug builds where the massive evaluate_function_call_ast_inner
  // function uses large stack frames.  The 2 MB red zone triggers a 4 MB
  // growth so that even deep user-defined recursion (e.g. naive Fibonacci,
  // n-queens) succeeds regardless of the initial thread stack size.
  stacker::maybe_grow(2 * 1024 * 1024, 4 * 1024 * 1024, || {
    evaluate_expr_to_expr_impl(expr)
  })
}

/// The value of a symbol from what is stored for it.
fn own_value(
  name: &String,
  stored: StoredValue,
) -> Result<Expr, InterpreterError> {
  match stored {
    // Re-evaluate the stored value so that later changes to free
    // symbols propagate, matching Wolfram's OwnValues semantics
    // (`z = 1 + x; x = 2; z` returns 3). Only re-evaluate when the
    // stored expression mentions a free Identifier that itself has
    // a stored value — otherwise the stored value is already at
    // fixpoint and re-evaluating is wasted work (plus risks
    // quadratic blowup for growing lists like `k = {k, 1}`).
    StoredValue::ExprVal(e) => {
      // Several conditional own values: the first whose guard holds
      // gives the value, else the unconditional one, else the symbol.
      if let Some((rules, fallback)) =
        crate::evaluator::assignment::conditional_own_values(&e)
      {
        for rule in &rules {
          if let Expr::FunctionCall { args, .. } = rule
            && args.len() == 2
            && matches!(
              evaluate_expr_to_expr(&args[1]),
              Ok(Expr::Identifier(ref s)) if s == "True"
            )
          {
            return evaluate_expr_to_expr(&args[0]);
          }
        }
        return match fallback {
          Some(v) => evaluate_expr_to_expr(&v),
          None => Ok(Expr::Identifier(name.clone())),
        };
      }
      // `a /; cond := body` stored the OwnValue as
      // `Condition[body, cond]` so the guard can be re-checked at
      // lookup time. Evaluate the test; if it isn't True the rule
      // doesn't fire and the symbol returns as itself.
      if let Expr::FunctionCall {
        name: cond_name,
        args: cond_args,
      } = &e
        && cond_name == "Condition"
        && cond_args.len() == 2
      {
        let test_eval = evaluate_expr_to_expr(&cond_args[1]);
        let passes = matches!(
          test_eval,
          Ok(Expr::Identifier(ref s)) if s == "True"
        );
        if !passes {
          return Ok(Expr::Identifier(name.clone()));
        }
        return evaluate_expr_to_expr(&cond_args[0]);
      }
      if matches!(&e, Expr::Identifier(s) if s == name) {
        return Ok(e);
      }
      if !needs_reevaluation(&e, name) {
        return Ok(e);
      }
      let _settled = crate::SettledMessages::new(
        crate::evaluator::assignment::own_value_messages(name),
        || crate::syntax::expr_to_string(&e),
      );
      // A value that leads back to the symbol itself (`x = x + 1`
      // with `x` unbound, `z = {z}`) recurses until $RecursionLimit
      // terminates the evaluation, as in wolframscript.
      evaluate_expr_to_expr(&e)
    }
    StoredValue::Raw(val) => {
      // Parse the stored value back to Expr. If the parsed result is
      // itself a free symbol bound to another value (e.g. `a = b;
      // b = 4` stored a as Raw("b")), recursively evaluate so the
      // chain resolves all the way through.
      let parsed = string_to_expr(&val)?;
      if matches!(&parsed, Expr::Identifier(s) if s == name) {
        return Ok(parsed);
      }
      if !needs_reevaluation(&parsed, name) {
        return Ok(parsed);
      }
      // A value that leads back to the symbol itself (`x = x + 1`
      // with `x` unbound, `z = {z}`) recurses until $RecursionLimit
      // terminates the evaluation, as in wolframscript.
      evaluate_expr_to_expr(&parsed)
    }
    StoredValue::Association(items) => {
      // Convert stored association back to Expr::Association
      let expr_items: Vec<(Expr, Expr)> = items
        .into_iter()
        .map(|(k, v)| {
          let key_expr = string_to_expr(&k).unwrap_or(Expr::String(k));
          (key_expr, v)
        })
        .collect();
      Ok(Expr::Association(expr_items))
    }
  }
}

fn evaluate_expr_to_expr_impl(expr: &Expr) -> Result<Expr, InterpreterError> {
  // A terminated evaluation stays terminated: nothing new is evaluated until
  // the top level clears the latch (see `crate::start_termination`).
  if let Some(tag) = crate::termination_in_flight() {
    return Err(InterpreterError::Terminated(tag));
  }
  // An enclosing TimeConstrained / MemoryConstrained limit that ran out
  // aborts the evaluation here.
  check_limits()?;

  // $RecursionLimit enforcement: prevent infinite recursion from
  // user-defined functions. Exceeding the limit terminates the whole
  // evaluation, which the top level reports as
  // `TerminatedEvaluation[RecursionLimit]`.
  let depth = crate::RECURSION_DEPTH.with(|d| {
    let cur = d.get();
    d.set(cur + 1);
    cur
  });
  struct DepthGuard;
  impl Drop for DepthGuard {
    fn drop(&mut self) {
      crate::RECURSION_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
  }
  let _guard = DepthGuard;

  // Reading `$RecursionLimit` out of the environment costs a hash lookup, so
  // it only happens once the depth passes the smallest limit Wolfram accepts
  // for the variable (20); shallower evaluations can never exceed any limit.
  const MIN_SETTABLE_RECURSION_LIMIT: usize = 20;
  if depth > MIN_SETTABLE_RECURSION_LIMIT {
    let limit = crate::recursion_limit();
    if depth > limit {
      return Err(crate::recursion_limit_exceeded(limit));
    }
  }

  // Trampoline loop: tail-recursive calls return TailCall instead of
  // recursing, so the call stack stays flat regardless of recursion depth.
  // The vast majority of evaluations don't return TailCall, so avoid the
  // up-front Expr::clone() and only allocate the owned `current` once a
  // TailCall is actually observed.
  let assign_seq = crate::epoch::own_value_seq();
  let leaves = |expr: &Expr, head: &str| matches!(expr, Expr::FunctionCall { name, .. } if name == head);
  let result = match evaluate_expr_to_expr_inner(expr) {
    Err(InterpreterError::TailCall(next)) => {
      let mut current = *next;
      loop {
        check_limits()?;
        match evaluate_expr_to_expr_inner(&current) {
          Err(InterpreterError::TailCall(next)) => current = *next,
          Err(InterpreterError::ReturnFrom(value, head))
            if leaves(&current, &head) || leaves(expr, &head) =>
          {
            break Ok(*value);
          }
          result => break result,
        }
      }
    }
    Err(InterpreterError::ReturnFrom(value, head)) if leaves(expr, &head) => {
      Ok(*value)
    }
    result => result,
  }?;
  let result = reevaluate_after_own_value_change(expr, result, assign_seq)?;
  Ok(share_nested_result(result))
}

/// Switch the arguments of a result nested at least three calls or lists
/// deep to the shared representation, so they can carry the mark of a
/// verified fixed point (see `evaluate_reusing_fixed_point`). Wrapping an
/// evaluated value one level deeper, as in `Nest[g[#, y] &, 0, 3000]` or
/// `FixedPoint`, then evaluates only the new level instead of the whole
/// value, which also kept such nests under `$RecursionLimit`.
fn share_nested_result(mut result: Expr) -> Expr {
  let nested = |e: &Expr| match e {
    Expr::List(items) | Expr::FunctionCall { args: items, .. } => {
      items.memoizes()
        || items
          .iter()
          .any(|a| matches!(a, Expr::List(_) | Expr::FunctionCall { .. }))
    }
    _ => false,
  };
  if let Expr::List(items) | Expr::FunctionCall { args: items, .. } = &result
    && !items.memoizes()
    && items.iter().any(nested)
  {
    // Large lists inside are shared first: `share_large_lists` stops at a
    // shared list, so a stored value holding this one would otherwise keep
    // them as plain vectors, copied whole by every read of a part.
    share_large_lists(&mut result, 0);
    if let Expr::List(items) | Expr::FunctionCall { args: items, .. } =
      &mut result
    {
      items.share();
    }
  }
  result
}

/// Heads that hold their arguments by name in the evaluator rather than
/// through a Hold attribute (`Manipulate` reports none, as in Wolfram, yet
/// holds its body and specs).
fn holds_arguments_by_name(name: &str) -> bool {
  name == "Table"
  || name == "Do"
  // ParallelDo holds its body like Do so side-effecting expressions
  // (e.g. Print[i]) aren't evaluated once before iteration begins.
  || name == "ParallelDo"
  || name == "With"
  || name == "Block"
  // BlockRandom is deliberately absent: it is HoldFirst, not HoldAll,
  // so only its body is held (by the attribute machinery) while any
  // trailing option evaluates normally.
  || name == "Function"
  || name == "For"
  || name == "While"
  || name == "Until"
  || name == "ClearAll"
  || name == "Clear"
  || name == "Hold"
  || name == "HoldForm"
  || name == "HoldComplete"
  || name == "Unevaluated"
  || name == "ValueQ"
  || name == "Reap"
  || name == "Plot"
  || name == "Plot3D"
  // Note: Graphics is NOT held – its args are evaluated normally
  // (so Thick → Thickness[Large], Red → RGBColor[1,0,0], etc.)
  || name == "ParametricPlot"
  // The 3D counterparts of the held 2D plotting heads above need the
  // same treatment: each takes a symbolic body plus `{var, min, max}`
  // iterator specs, so a `Module` local reused as one of those
  // iterator variables (a common idiom — see the "Firm with Two
  // Plants" Demonstration, whose Manipulate reuses its `Q` control as
  // ParametricPlot3D's own iterator) must stay unevaluated in the
  // iterator position rather than being substituted away before the
  // plot function ever sees it as a symbol.
  || name == "ParametricPlot3D"
  || name == "ContourPlot3D"
  || name == "RegionPlot3D"
  || name == "VectorPlot3D"
  || name == "SphericalPlot3D"
  || name == "RevolutionPlot3D"
  || name == "PolarPlot"
  || name == "DensityPlot"
  || name == "ContourPlot"
  || name == "RegionPlot"
  || name == "StreamPlot"
  || name == "VectorPlot"
  || name == "StreamDensityPlot"
  || name == "VectorDensityPlot"
  || name == "DiscretePlot"
  || name == "DiscretePlot3D"
  || name == "Show"
  || name == "GraphicsRow"
  || name == "GraphicsColumn"
  || name == "GraphicsGrid"
  || name == "PlotGrid"
  || name == "BooleanTable"
  // Manipulate holds its body and variable specs so that controls
  // like Plot[Sin[a*x], {x, 0, 6}] aren't evaluated with `a` free
  // (matching Wolfram Language notebook behavior).
  || name == "Manipulate"
  // Animate is Manipulate that auto-plays; it holds its body and
  // variable spec for the same reason. (ListAnimate is deliberately
  // NOT held: its argument is a precomputed list of frames that must
  // evaluate first, matching Wolfram Language.)
  || name == "Animate"
  // Control likewise holds its variable spec so that the bound symbol
  // and any symbolic values stay intact for interactive rendering.
  || name == "Control"
  // LocatorPane holds its body graphic so it isn't evaluated with the
  // locator point free; ClickPane holds its handler so it stays an
  // un-applied function until fed a click position.
  || name == "LocatorPane"
  || name == "ClickPane"
  // GeometricScene holds its point-definition rules and primitives:
  // the primitives reference point *symbols*, not values, and must
  // stay symbolic until a `["Graphics"]` property substitutes them in.
  || name == "GeometricScene"
  // TemplateIf's condition refers to slots that are only filled when
  // the template is applied, so it must not evaluate before then
  // (`TemplateIf[StringQ[TemplateSlot[1]], …]`).
  || name == "TemplateIf"
  // NDSolve holds its equations, dependent variable(s) and
  // independent-variable spec (matching Wolfram: NDSolve has
  // HoldAll) so that an independent variable name reused elsewhere
  // in the caller's scope — e.g. a Manipulate animation control
  // also named `t`, as in the "Spring-Cart-Pendulum System"
  // Demonstration's `sol[t_] = First[NDSolve[…, {t, 0, tMax}]]` —
  // isn't substituted with its outer value before the solver ever
  // sees `t` as the symbolic integration variable. The
  // equations/bounds still resolve correctly: the solver
  // substitutes each grid value for the iterator and evaluates the
  // rest itself (picking up other free symbols, like a
  // Module-local coefficient, from scope).
  //
  // DSolve is deliberately NOT held here even though real Wolfram
  // gives it the same HoldAll attribute: unlike NDSolve's numeric
  // stepper, DSolve's symbolic classifiers evaluate sub-expressions
  // directly rather than through a scoped substitute-then-evaluate
  // step, so holding its args swaps this bug for a silently wrong
  // symbolic solution (`y[x] -> 5 + C[1]` instead of `x + C[1]`
  // under `Block[{x = 5}, …]`) rather than fixing it.
  || name == "NDSolve"
  || name == "NDSolveValue"
  // MatrixPropertyDistribution holds its property expression: it is a
  // function of the symbolic matrix variable (e.g. Eigenvalues[x]) and
  // only becomes evaluable once a sampled matrix is substituted in.
  || name == "MatrixPropertyDistribution"
}

/// Wolfram evaluates a result again when it changed and mentions a symbol
/// that got a value meanwhile: in `{x, x = 5}` the first element is
/// evaluated before the second assigns `x`, so the result `{x, 5}` is
/// evaluated once more, to `{5, 5}`. Only lists and calls of heads that
/// evaluate their arguments are re-evaluated this way, and only when an
/// argument still mentions (outside held parts) a symbol whose own value
/// was assigned while they were evaluated.
fn reevaluate_after_own_value_change(
  expr: &Expr,
  result: Expr,
  assign_seq: u64,
) -> Result<Expr, InterpreterError> {
  use crate::epoch::{
    AssignedSince, assigned_symbol, own_values_assigned_since,
  };
  if !matches!(expr, Expr::List(_) | Expr::FunctionCall { .. })
    || !matches!(result, Expr::List(_) | Expr::FunctionCall { .. })
  {
    return Ok(result);
  }
  let assigned = own_values_assigned_since(assign_seq);
  let holds = |e: &Expr| {
    head_holds_arguments(e)
      || matches!(e, Expr::FunctionCall { name, .. } if holds_arguments_by_name(name))
  };
  if matches!(assigned, AssignedSince::Nothing) || holds(expr) {
    return Ok(result);
  }
  fn mentions_assigned(
    e: &Expr,
    assigned: &AssignedSince,
    holds: &dyn Fn(&Expr) -> bool,
  ) -> bool {
    let go = |x: &Expr| mentions_assigned(x, assigned, holds);
    match e {
      Expr::Identifier(name) => {
        assigned_symbol(assigned, name)
          && crate::ENV.with(|env| env.borrow().contains_key(name))
      }
      Expr::List(items) => items.iter().any(go),
      Expr::FunctionCall { args, .. } => !holds(e) && args.iter().any(go),
      Expr::BinaryOp { left, right, .. } => go(left) || go(right),
      Expr::UnaryOp { operand, .. } => go(operand),
      Expr::Comparison { operands, .. } => operands.iter().any(go),
      Expr::Rule {
        pattern,
        replacement,
      } => go(pattern) || go(replacement),
      _ => false,
    }
  }
  if mentions_assigned(&result, &assigned, &holds) {
    evaluate_expr_to_expr(&result)
  } else {
    Ok(result)
  }
}

pub fn evaluate_expr_to_expr_inner(
  expr: &Expr,
) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::List(items) | Expr::FunctionCall { args: items, .. }
      if items.is_shared() || items.is_tree() =>
    {
      evaluate_reusing_fixed_point(expr, items)
    }
    _ => evaluate_expr_to_expr_uncached(expr),
  }
}

/// Evaluate an expression whose elements or arguments are a shared or
/// tree-backed list (a large stored value, one substituted out of a
/// definition, or one grown by `AppendTo`).
///
/// Wolfram re-evaluates a stored value on every read but skips the work
/// when nothing it could depend on changed since it was last found to be
/// fully evaluated. The same here: once evaluating `expr` returned `expr`
/// itself, with no definition changing (see `crate::epoch`) and no message
/// or output produced along the way, the shared list is marked with the
/// current epoch, and until the epoch moves on, evaluating any clone of it
/// returns it as is.
fn evaluate_reusing_fixed_point(
  expr: &Expr,
  items: &crate::ExprList,
) -> Result<Expr, InterpreterError> {
  let epoch = crate::epoch::current_epoch();
  let protected_epoch = crate::epoch::current_protected_epoch();
  let head = owner_tag(expr);
  let mark = items.evaluated_mark();
  if mark.head == head
    && (mark.epoch == epoch
      || mark.epoch == protected_epoch
      || mark_survives_own_values(expr, items, mark))
  {
    return Ok(expr.clone());
  }
  let effects = crate::epoch::side_effect_count();
  let result = evaluate_expr_to_expr_uncached(expr)?;
  if crate::epoch::current_epoch() == epoch
    && crate::epoch::side_effect_count() == effects
    && identical_exprs(&result, expr)
  {
    // Only protected symbols: no assignment to an unprotected one can
    // change what it evaluates to.
    items.mark_evaluated(
      if mentions_only_protected_symbols(expr) {
        protected_epoch
      } else {
        epoch
      },
      head,
    );
    // The input, not the equal result, so the mark travels with it.
    return Ok(expr.clone());
  }
  Ok(result)
}

/// The `owner_head_tag` of a list or call: what an evaluated mark on its
/// elements or arguments was set for.
pub fn owner_tag(expr: &Expr) -> u64 {
  match expr {
    Expr::FunctionCall { name, .. } => {
      crate::expr_list::owner_head_tag(Some(name))
    }
    _ => crate::expr_list::owner_head_tag(None),
  }
}

/// A mark set at an epoch that has moved on still holds when only own
/// values of symbols the expression cannot depend on were assigned since
/// (the loop variable of `Do[r = {r, x^i}, …]` for the value of `r`), so
/// reading the value does not evaluate it all the way down again.
///
/// The expression must depend on own values alone: every head it calls is
/// protected (a user function's rules could read any symbol), and no
/// unprotected symbol it mentions has upvalues (their conditions could).
/// Every other kind of change advances the protected epoch too, and the
/// log of recent assignments names the symbols whose own values changed.
fn mark_survives_own_values(
  expr: &Expr,
  items: &crate::ExprList,
  mark: crate::expr_list::EvaluatedMark,
) -> bool {
  use crate::epoch::{
    AssignedSince, assigned_symbol, own_values_assigned_since,
  };
  if mark.epoch == 0
    || mark.protected_epoch != crate::epoch::current_protected_epoch()
  {
    return false;
  }
  let assigned = match own_values_assigned_since(mark.own_value_seq) {
    AssignedSince::Any => return false,
    assigned => assigned,
  };
  let Some(mentions) = list_mentions(items) else {
    return false;
  };
  let head = match expr {
    Expr::FunctionCall { name, .. } => Some((name, true)),
    _ => None,
  };
  let independent = |name: &String, as_head: bool| {
    if !name.starts_with('$')
      && crate::evaluator::pattern_matching::is_symbol_protected(name)
    {
      return true;
    }
    !as_head
      && !assigned_symbol(&assigned, name)
      && !crate::UPVALUES.with(|m| m.borrow().contains_key(name))
  };
  head.into_iter().all(|(n, h)| independent(n, h))
    && mentions.iter().all(|(n, h)| independent(n, *h))
}

/// The most distinct symbols a memo of `list_mentions` records; an
/// expression mentioning more is not memoized (`None`), so the memo stays
/// small.
const MENTIONS_CAP: usize = 32;

/// The symbols the elements of `items` mention (see
/// `crate::expr_list::Mentions`), memoized on a shared or tree-backed list:
/// a list nested in itself step by step (`r = {r, x}` in a loop) answers
/// from the memo of the previous step instead of being walked whole.
pub(crate) fn list_mentions(
  items: &crate::ExprList,
) -> crate::expr_list::Mentions {
  items.cached_mentions(|elements| {
    let mut acc = Vec::new();
    for e in elements {
      if !add_mentions(e, &mut acc) {
        return None;
      }
    }
    Some(std::sync::Arc::new(acc))
  })
}

fn add_mention(acc: &mut Vec<(String, bool)>, name: &str, head: bool) -> bool {
  if let Some(entry) = acc.iter_mut().find(|(n, _)| n == name) {
    entry.1 |= head;
    true
  } else if acc.len() < MENTIONS_CAP {
    acc.push((name.to_string(), head));
    true
  } else {
    false
  }
}

fn add_list_mentions(
  items: &crate::ExprList,
  acc: &mut Vec<(String, bool)>,
) -> bool {
  if !items.memoizes() {
    return items.iter().all(|e| add_mentions(e, acc));
  }
  match list_mentions(items) {
    Some(names) => names.iter().all(|(n, h)| add_mention(acc, n, *h)),
    None => false,
  }
}

/// Add the symbols `expr` mentions to `acc`; false when it holds something
/// that is not only numbers, strings, symbols, lists, calls and operators,
/// or too many symbols.
fn add_mentions(expr: &Expr, acc: &mut Vec<(String, bool)>) -> bool {
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::String(_) => true,
    Expr::Identifier(name) | Expr::Constant(name) => {
      add_mention(acc, name, false)
    }
    Expr::List(items) => add_list_mentions(items, acc),
    Expr::FunctionCall { name, args } => {
      add_mention(acc, name, true) && add_list_mentions(args, acc)
    }
    // Operators stand for built-in, protected heads.
    Expr::BinaryOp { left, right, .. } => {
      add_mentions(left, acc) && add_mentions(right, acc)
    }
    Expr::UnaryOp { operand, .. } => add_mentions(operand, acc),
    Expr::Comparison { operands, .. } => {
      operands.iter().all(|o| add_mentions(o, acc))
    }
    _ => false,
  }
}

/// Whether every symbol `expr` mentions, heads included, is protected, and
/// it is built only from numbers, strings, symbols, lists, calls and
/// operators.
pub(crate) fn mentions_only_protected_symbols(expr: &Expr) -> bool {
  fn go(e: &Expr, seen: &mut Vec<String>) -> bool {
    let mut check = |name: &String| {
      seen.contains(name)
        || !name.starts_with('$')
          && crate::evaluator::pattern_matching::is_symbol_protected(name)
          && {
            seen.push(name.clone());
            true
          }
    };
    // A shared or tree-backed list answers from its memo when it has one,
    // so a value nested in itself step by step is not walked whole on
    // every step.
    let memoized = |items: &crate::ExprList| {
      if items.memoizes() {
        list_mentions(items)
      } else {
        None
      }
    };
    match e {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_) => true,
      Expr::Identifier(name) | Expr::Constant(name) => check(name),
      Expr::List(items) => match memoized(items) {
        Some(names) => names.iter().all(|(n, _)| check(n)),
        None => items.iter().all(|i| go(i, seen)),
      },
      Expr::FunctionCall { name, args } => {
        check(name)
          && match memoized(args) {
            Some(names) => names.iter().all(|(n, _)| check(n)),
            None => args.iter().all(|a| go(a, seen)),
          }
      }
      // Operators stand for built-in, protected heads.
      Expr::BinaryOp { left, right, .. } => go(left, seen) && go(right, seen),
      Expr::UnaryOp { operand, .. } => go(operand, seen),
      Expr::Comparison { operands, .. } => operands.iter().all(|o| go(o, seen)),
      // A pure function holds its body, so it evaluates to itself
      // whatever values its symbols have.
      Expr::Function { .. } | Expr::NamedFunction { .. } => true,
      _ => false,
    }
  }
  go(expr, &mut Vec::new())
}

/// Whether `a` and `b` are the same expression in every detail that could
/// show in output or steer evaluation. Variants it does not know are never
/// identical, which only costs a missed reuse.
pub(crate) fn identical_exprs(a: &Expr, b: &Expr) -> bool {
  fn same_lists(x: &crate::ExprList, y: &crate::ExprList) -> bool {
    x.same_shared(y)
      || x.len() == y.len()
        && x.iter().zip(y.iter()).all(|(p, q)| identical_exprs(p, q))
  }
  match (a, b) {
    (Expr::Integer(x), Expr::Integer(y)) => x == y,
    (Expr::BigInteger(x), Expr::BigInteger(y)) => x == y,
    (Expr::Real(x), Expr::Real(y)) => x.to_bits() == y.to_bits(),
    (Expr::BigFloat(x, p), Expr::BigFloat(y, q)) => {
      x == y && p.to_bits() == q.to_bits()
    }
    (Expr::String(x), Expr::String(y))
    | (Expr::Identifier(x), Expr::Identifier(y))
    | (Expr::Constant(x), Expr::Constant(y)) => x == y,
    (Expr::List(x), Expr::List(y)) => same_lists(x, y),
    (
      Expr::FunctionCall { name: m, args: x },
      Expr::FunctionCall { name: n, args: y },
    ) => m == n && same_lists(x, y),
    (
      Expr::Rule {
        pattern: p1,
        replacement: r1,
      },
      Expr::Rule {
        pattern: p2,
        replacement: r2,
      },
    )
    | (
      Expr::RuleDelayed {
        pattern: p1,
        replacement: r1,
      },
      Expr::RuleDelayed {
        pattern: p2,
        replacement: r2,
      },
    ) => identical_exprs(p1, p2) && identical_exprs(r1, r2),
    (
      Expr::BinaryOp {
        op: o1,
        left: l1,
        right: r1,
      },
      Expr::BinaryOp {
        op: o2,
        left: l2,
        right: r2,
      },
    ) => o1 == o2 && identical_exprs(l1, l2) && identical_exprs(r1, r2),
    (
      Expr::UnaryOp {
        op: o1,
        operand: x1,
      },
      Expr::UnaryOp {
        op: o2,
        operand: x2,
      },
    ) => o1 == o2 && identical_exprs(x1, x2),
    (
      Expr::Comparison {
        operands: x1,
        operators: p1,
      },
      Expr::Comparison {
        operands: x2,
        operators: p2,
      },
    ) => {
      p1 == p2
        && x1.len() == x2.len()
        && x1.iter().zip(x2.iter()).all(|(p, q)| identical_exprs(p, q))
    }
    (
      Expr::CurriedCall { func: f1, args: a1 },
      Expr::CurriedCall { func: f2, args: a2 },
    ) => {
      identical_exprs(f1, f2)
        && a1.len() == a2.len()
        && a1.iter().zip(a2.iter()).all(|(p, q)| identical_exprs(p, q))
    }
    (Expr::Association(x), Expr::Association(y)) => {
      x.len() == y.len()
        && x.iter().zip(y.iter()).all(|((k1, v1), (k2, v2))| {
          identical_exprs(k1, k2) && identical_exprs(v1, v2)
        })
    }
    // Pure functions and slots (as in the `Root[poly &, k]` entries of
    // exact polyhedron coordinates): without them a stored list holding
    // one is never found to be a fixed point and is rebuilt on every read.
    (Expr::Slot(x), Expr::Slot(y))
    | (Expr::SlotSequence(x), Expr::SlotSequence(y)) => x == y,
    (Expr::Function { body: b1 }, Expr::Function { body: b2 }) => {
      identical_exprs(b1, b2)
    }
    (
      Expr::NamedFunction {
        params: p1,
        body: b1,
        bracketed: k1,
      },
      Expr::NamedFunction {
        params: p2,
        body: b2,
        bracketed: k2,
      },
    ) => p1 == p2 && k1 == k2 && identical_exprs(b1, b2),
    // The held forms of a program's body (as in a compiled function).
    (Expr::CompoundExpr(x), Expr::CompoundExpr(y)) => {
      x.len() == y.len()
        && x.iter().zip(y.iter()).all(|(p, q)| identical_exprs(p, q))
    }
    (
      Expr::Part {
        expr: e1,
        index: i1,
      },
      Expr::Part {
        expr: e2,
        index: i2,
      },
    ) => identical_exprs(e1, e2) && identical_exprs(i1, i2),
    (Expr::Map { func: f1, list: l1 }, Expr::Map { func: f2, list: l2 })
    | (
      Expr::Apply { func: f1, list: l1 },
      Expr::Apply { func: f2, list: l2 },
    ) => identical_exprs(f1, f2) && identical_exprs(l1, l2),
    (
      Expr::Pattern {
        name: n1,
        head: h1,
        blank_type: b1,
      },
      Expr::Pattern {
        name: n2,
        head: h2,
        blank_type: b2,
      },
    ) => n1 == n2 && h1 == h2 && b1 == b2,
    _ => false,
  }
}

fn evaluate_expr_to_expr_uncached(
  expr: &Expr,
) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::Integer(n) => Ok(Expr::Integer(*n)),
    Expr::BigInteger(n) => Ok(Expr::BigInteger(n.clone())),
    Expr::Real(f) => Ok(Expr::Real(*f)),
    Expr::BigFloat(d, p) => {
      // A literal such as `1.5`10^21` claims a precision no memory holds;
      // like N[x, p] it fails before anything formats or computes with it.
      // A precision of a few million digits is far below the check.
      if *p > 1e7 {
        crate::evaluator::reserve_memory(
          (*p * std::f64::consts::LOG2_10 / 8.0) as u128,
        )?;
      }
      Ok(Expr::BigFloat(d.clone(), *p))
    }
    Expr::String(s) => Ok(Expr::String(s.clone())),
    Expr::Identifier(name) => {
      // A qualified spelling of a system variable reads through to the one
      // Woxi actually keeps (`System`Private`$InputFileName` → `$InputFileName`).
      if let Some(plain) =
        crate::evaluator::listable::system_variable_alias(name)
      {
        return evaluate_expr_to_expr(&id_expr(plain));
      }
      // The grammar's constants have one canonical node, `Expr::Constant`;
      // a symbol spelled `Pi` (as `Pi k` parses) evaluates to it, so the
      // ordering comparators see a single spelling.
      if matches!(name.as_str(), "Pi" | "E" | "Degree") {
        return evaluate_expr_to_expr(&Expr::Constant(name.clone()));
      }
      // Look up in environment
      if let Some(stored) = stored_value_for_lookup(name) {
        // (An own value is a definition: a `Return` ends it.)
        own_value(name, stored).map(take_return)
      } else {
        #[cfg(not(target_arch = "wasm32"))]
        if name == "Now" {
          use chrono::Local;
          let now = Local::now();
          let seconds = now
            .format("%S%.f")
            .to_string()
            .parse::<f64>()
            .unwrap_or(0.0);
          let tz_offset_hours = now.offset().local_minus_utc() as f64 / 3600.0;
          let now_part = |fmt: &str| {
            Expr::Integer(now.format(fmt).to_string().parse::<i128>().unwrap())
          };
          return Ok(call(
            "DateObject",
            vec![
              Expr::List(
                vec![
                  now_part("%Y"),
                  now_part("%m"),
                  now_part("%d"),
                  now_part("%H"),
                  now_part("%M"),
                  Expr::Real(seconds),
                ]
                .into(),
              ),
              str_expr("Instant"),
              str_expr("Gregorian"),
              Expr::Real(tz_offset_hours),
            ],
          ));
        }
        #[cfg(target_arch = "wasm32")]
        if name == "Now" {
          let now = js_sys::Date::new_0();
          let seconds =
            now.get_seconds() as f64 + now.get_milliseconds() as f64 / 1000.0;
          let tz_offset_hours = -(now.get_timezone_offset() / 60.0);
          return Ok(call(
            "DateObject",
            vec![
              Expr::List(
                vec![
                  Expr::Integer(now.get_full_year() as i128),
                  Expr::Integer((now.get_month() + 1) as i128),
                  Expr::Integer(now.get_date() as i128),
                  Expr::Integer(now.get_hours() as i128),
                  Expr::Integer(now.get_minutes() as i128),
                  Expr::Real(seconds),
                ]
                .into(),
              ),
              str_expr("Instant"),
              str_expr("Gregorian"),
              Expr::Real(tz_offset_hours),
            ],
          ));
        }
        // Handle Today/Tomorrow/Yesterday → DateObject[{y, m, d}, Day]
        #[cfg(not(target_arch = "wasm32"))]
        if name == "Today" || name == "Tomorrow" || name == "Yesterday" {
          use chrono::{Duration, Local};
          let now = Local::now();
          let date = match name.as_str() {
            "Tomorrow" => now + Duration::days(1),
            "Yesterday" => now - Duration::days(1),
            _ => now,
          };
          return Ok(call(
            "DateObject",
            vec![
              Expr::List(
                vec![
                  Expr::Integer(
                    date.format("%Y").to_string().parse::<i128>().unwrap(),
                  ),
                  Expr::Integer(
                    date.format("%m").to_string().parse::<i128>().unwrap(),
                  ),
                  Expr::Integer(
                    date.format("%d").to_string().parse::<i128>().unwrap(),
                  ),
                ]
                .into(),
              ),
              str_expr("Day"),
            ],
          ));
        }
        #[cfg(target_arch = "wasm32")]
        if name == "Today" || name == "Tomorrow" || name == "Yesterday" {
          let now = js_sys::Date::new_0();
          let offset_days: i32 = match name.as_str() {
            "Tomorrow" => 1,
            "Yesterday" => -1,
            _ => 0,
          };
          let ms = now.get_time() + (offset_days as f64) * 86_400_000.0;
          let d = js_sys::Date::new(&wasm_bindgen::JsValue::from_f64(ms));
          return Ok(call(
            "DateObject",
            vec![
              Expr::List(
                vec![
                  Expr::Integer(d.get_full_year() as i128),
                  Expr::Integer((d.get_month() + 1) as i128),
                  Expr::Integer(d.get_date() as i128),
                ]
                .into(),
              ),
              str_expr("Day"),
            ],
          ));
        }
        // Handle system $ variables (both unqualified `$Foo` and
        // System-context-qualified `System`$Foo` forms).
        if name.starts_with('$')
          && let Some(val) = get_system_variable(name)
        {
          return Ok(val);
        }
        if let Some(short) = name.strip_prefix("System`")
          && short.starts_with('$')
          && let Some(val) = get_system_variable(short)
        {
          return Ok(val);
        }
        // Handle named colors (Red → RGBColor[1, 0, 0], etc.)
        if let Some(color_expr) = named_color_expr(name) {
          return Ok(color_expr);
        }
        // Thick → Thickness[Large], Dashed → Dashing[{Small, Small}], …
        if let Some(style_expr) = style_directive_expr(name) {
          return Ok(style_expr);
        }
        // (A name that spells its context out was created when its line was
        // read — see `contexts::resolve` — not when it is evaluated.)
        // Return as symbolic identifier
        Ok(Expr::Identifier(name.clone()))
      }
    }
    Expr::Slot(n) => {
      // Slots should be replaced before evaluation
      Ok(Expr::Slot(*n))
    }
    Expr::SlotSequence(n) => Ok(Expr::SlotSequence(*n)),
    // The symbol `I` evaluates to the number.
    Expr::Constant(name) if name == "I" => Ok(id_expr("I")),
    Expr::Constant(name) => {
      // After `Unprotect[c]; c = value`, the user has reassigned the
      // built-in constant. Honor the new OwnValue if one was stored —
      // matching wolframscript's `Unprotect[Pi]; Pi = 3; Pi → 3`.
      if let Some(stored) = ENV.with(|e| e.borrow().get(name).cloned()) {
        match stored {
          StoredValue::Raw(val) => return string_to_expr(&val),
          StoredValue::ExprVal(e) => return Ok(e),
          StoredValue::Association(_) => {}
        }
      }
      Ok(Expr::Constant(name.clone()))
    }
    // A list of numbers and strings is already its own value; a shared one
    // (a symbol's array, substituted into a function body) is returned as
    // the pointer it is instead of being rebuilt element by element.
    // A shared list answers from its cached inert flag in O(1), the same
    // test a symbol's stored value is given (`needs_reevaluation`); so does
    // a tree-backed one, which only `Prepend` and friends build from
    // already evaluated parts.
    Expr::List(items)
      if (if items.is_shared() || items.is_tree() {
        is_inert_list(items)
      } else {
        items.iter().all(is_evaluated_data)
      }) && !arith_rules_may_apply("List", items) =>
    {
      Ok(expr.clone())
    }
    Expr::List(items) => {
      let mut evaluated: Vec<Expr> = Vec::with_capacity(items.len());
      // Snapshot FUNC_DEFS state before evaluation so we can detect
      // whether any list element added or removed DownValues. Wolfram's
      // evaluator iterates each expression to a fixed point; if a later
      // element introduces a rule, earlier elements that didn't match
      // before are re-evaluated against the new rule.
      //
      // The key insight: we only need to detect *whether* the rule set
      // changed, not collect the names. Comparing FUNC_DEFS length
      // before/after is O(1); only when the length differs do we need
      // the full re-evaluation pass. Length-equal-but-different (a
      // remove + insert of the same name) doesn't happen via normal
      // element evaluation, so the cheap check is sufficient.
      let len_before = crate::FUNC_DEFS.with(|m| m.borrow().len());
      for item in items {
        let val = evaluate_argument(item)?;
        crate::evaluator::listable::push_list_element(&mut evaluated, val);
      }
      // If any new DownValues were introduced during element evaluation,
      // re-evaluate the elements once so that earlier items pick up
      // rules defined by later items (matches wolframscript:
      // `{F[a, b], F[x__]:=H[x]; F[a,b], F=.; F[a,b]}` →
      // `{H[a, b], H[a, b], H[a, b]}`). Limited to one re-evaluation pass
      // to avoid infinite loops; deeper fixed-point semantics would need
      // pervasive iteration in the evaluator itself.
      let len_after = crate::FUNC_DEFS.with(|m| m.borrow().len());
      if len_after != len_before {
        let mut re_eval: Vec<Expr> = Vec::with_capacity(evaluated.len());
        for item in &evaluated {
          re_eval.push(evaluate_expr_to_expr(item)?);
        }
        return Ok(Expr::List(re_eval.into()));
      }
      // A tagged rule can hang on `List` as readily as on `Plus`:
      // `obj /: {obj, x_} = 3` makes `{obj, 7}` evaluate to 3. Only a rule
      // that could actually apply diverts the list from being itself.
      if arith_rules_may_apply("List", &evaluated) {
        return evaluate_function_call_ast("List", &evaluated);
      }
      Ok(Expr::List(evaluated.into()))
    }
    // An `InterpolatingFunction[…]` is finished data (an NDSolve or
    // Interpolation result whose tabulated points are already numbers), so
    // evaluating it again would only walk every data point — and that walk
    // happens each time the object is looked up or substituted.
    Expr::FunctionCall { name, args }
      if name == "InterpolatingFunction"
        && ((2..=4).contains(&args.len())
          || crate::functions::ode_ast::periodic_interpolation_base(args)
            .is_some())
        && matches!(args[0], Expr::List(_)) =>
    {
      Ok(expr.clone())
    }
    Expr::FunctionCall { name, args }
      if crate::syntax::is_structured_bspline(name, args) =>
    {
      Ok(expr.clone())
    }
    Expr::FunctionCall { name, args } => {
      // A machine-complex value (`Plus[0.3, Times[0.2, I]]`) is already
      // fully evaluated; re-evaluating it each time a variable holding it
      // is read dominated complex iteration loops.
      if name == "Plus"
        && crate::functions::math_ast::is_normalized_machine_complex(expr)
        && !has_user_rules("Plus")
      {
        return Ok(expr.clone());
      }
      // One with a zero real part (`0. + 0.*I`, most of a filtered
      // spectrum) is its normalized form as well.
      if name == "Plus"
        && let Some((re, im)) =
          crate::functions::math_ast::signed_machine_complex_shape(expr)
        && !has_user_rules("Plus")
        && !has_user_rules("Times")
      {
        return Ok(crate::functions::math_ast::normalized_machine_complex(
          re, im,
        ));
      }
      // `System`Plus[1, 2]` is the built-in `Plus[1, 2]`: a head that spells
      // out the System context evaluates as its short name.
      if let Some(short) = name.strip_prefix("System`")
        && !short.is_empty()
        && !short.contains('`')
        && crate::evaluator::functions::is_builtin_symbol(short)
      {
        return evaluate_expr_to_expr(&Expr::FunctionCall {
          name: short.to_string(),
          args: args.clone(),
        });
      }
      // The `InterpolatingFunctionAnatomy` package symbols live in Woxi's
      // flat namespace, so the spelled-out package context is dropped
      // (`DifferentialEquations`InterpolatingFunctionAnatomy`
      // InterpolatingFunctionDomain[f]` is `InterpolatingFunctionDomain[f]`).
      if let Some(short) =
        name.strip_prefix("DifferentialEquations`InterpolatingFunctionAnatomy`")
        && crate::functions::ode_ast::INTERPOLATING_FUNCTION_ANATOMY
          .iter()
          .any(|(function, _)| *function == short)
      {
        return evaluate_expr_to_expr(&Expr::FunctionCall {
          name: short.to_string(),
          args: args.clone(),
        });
      }
      // Track function calls on the evaluation stack for stack traces.
      crate::push_eval_stack(name);
      // A literal `Sequence[…]` argument splices into the enclosing call
      // before anything else happens — flattening is part of building the
      // expression, not of evaluating the argument, so it applies through
      // holds too (`Hold[Sequence[1, 2]]` is `Hold[1, 2]`). Heads carrying
      // `SequenceHold` (`Set`, `Rule`, …) opt out. Doing it here, ahead of
      // the held-head special cases below, is what makes
      // `If[i != 2, i, Sequence[]]` reduce to `If[i != 2, i]` — and hence
      // to `Null` when the test fails — instead of returning the empty
      // sequence for the surrounding list to swallow.
      // The `Sequence`/`Splice` head scan comes first so that the common
      // call — no splice among the arguments — costs one `matches!` per
      // argument and never looks the head's attributes up.
      let flattened_args: Option<crate::ExprList> = if args.iter().any(|a| {
        matches!(a, Expr::FunctionCall { name: n, .. }
          if n == "Sequence" || n == "Splice")
      }) {
        match crate::evaluator::listable::flatten_sequences(name, args) {
          std::borrow::Cow::Borrowed(_) => None,
          std::borrow::Cow::Owned(spliced) => Some(spliced.into()),
        }
      } else {
        None
      };
      let args: &crate::ExprList = flattened_args.as_ref().unwrap_or(args);
      let result: Result<Expr, InterpreterError> = (|| {
        // Special handling for If - lazy evaluation of branches
        if name == "If" && (args.len() == 2 || args.len() == 3) {
          let cond = evaluate_expr_to_expr(&args[0])?;
          if matches!(&cond, Expr::Identifier(s) if s == "True") {
            return Err(InterpreterError::TailCall(Box::new(args[1].clone())));
          } else if matches!(&cond, Expr::Identifier(s) if s == "False") {
            if args.len() == 3 {
              return Err(InterpreterError::TailCall(Box::new(
                args[2].clone(),
              )));
            }
            return Ok(null_expr());
          }
          // Condition didn't evaluate to True/False - return unevaluated.
          // The held branches are left alone except for an explicit
          // `Evaluate[…]`, which forces evaluation through the hold.
          let mut new_args = vec![cond];
          for arg in args.iter().skip(1) {
            new_args.push(unwrap_top_level_evaluate(arg)?);
          }
          return Ok(Expr::FunctionCall {
            name: name.clone(),
            args: splice_top_level_sequences(new_args).into(),
          });
        }
        // Special handling for Module/Block/Assuming - don't evaluate args (body needs local bindings first)
        if name == "Module" {
          return module_ast(args);
        }
        if name == "Block" {
          return block_ast(args);
        }
        if name == "Assuming" && args.len() == 2 {
          return assuming_ast(args);
        }
        // Special handling for Set - first arg must be identifier or Part, second gets evaluated
        // Any other number of values makes a sequence of them.
        if matches!(name.as_str(), "Set" | "SetDelayed")
          && (args.len() == 1 || args.len() > 2)
        {
          let values = call("Sequence", args[1..].to_vec());
          return if name == "Set" {
            set_ast(&unwrap_top_level_evaluate(&args[0])?, &values)
          } else {
            set_delayed_ast(&args[0], &values)
          };
        }
        if name == "Set" && args.len() == 2 {
          // Set has HoldFirst, but Evaluate[...] still forces evaluation of
          // the LHS even through the hold — the standard idiom for
          // assigning to a programmatically-built symbol, e.g.
          // `Evaluate[Symbol["p" <> ToString[i]]] = value`.
          let lhs = unwrap_top_level_evaluate(&args[0])?;
          // `x = Append[x, e]` grows a stored list: run it as the in-place
          // `AppendTo[x, e]` instead of copying the array on every pass.
          if let Some(grow) = self_append_as_append_to(&lhs, &args[1]) {
            return evaluate_expr_to_expr(&grow);
          }
          return set_ast(&lhs, &args[1]);
        }
        // Special handling for SetDelayed - stores function definitions
        if name == "SetDelayed" && args.len() == 2 {
          // Before applying the SetDelayed normally, check if any
          // user-defined SetDelayed rule (typically an UpValue installed
          // via `(F[x_] := s_) ^:= Q[x, s]`) matches the call. This is
          // what lets `F[1] := 2` evaluate to `Q[1, 2]` for case 4709 —
          // Wolfram's UpValues-on-SetDelayed mechanism.
          let has_setdelayed_rules = crate::FUNC_DEFS.with(|m| {
            m.borrow().get("SetDelayed").is_some_and(|v| !v.is_empty())
          });
          if has_setdelayed_rules {
            let result =
              crate::evaluator::evaluate_function_call_ast("SetDelayed", args)?;
            // If a user-defined rule matched, the result will differ from
            // the original `SetDelayed[…]` shell. Otherwise fall through
            // to the built-in handler. `Expr` doesn't impl `PartialEq` so
            // compare via the canonical InputForm rendering.
            let original = unevaluated("SetDelayed", args);
            let unchanged =
              expr_to_string(&result) == expr_to_string(&original);
            if !unchanged {
              return Ok(result);
            }
          }
          // `Evaluate[lhs] := rhs` assigns to what `lhs` evaluates to
          // (`Evaluate[Symbol["x"]] := 1` defines `x`).
          if let Some([inner]) = evaluate_wrapper_args(&args[0]) {
            let lhs = evaluate_expr_to_expr(inner)?;
            return set_delayed_ast(&lhs, &args[1]);
          }
          return set_delayed_ast(&args[0], &args[1]);
        }
        // Special handling for TagSetDelayed - stores upvalue definitions
        if name == "TagSetDelayed" && args.len() == 3 {
          return tag_set_delayed_ast(&args[0], &args[1], &args[2], false);
        }
        // Special handling for TagSet - stores evaluated upvalue definitions
        if name == "TagSet" && args.len() == 3 {
          return tag_set_delayed_ast(&args[0], &args[1], &args[2], true);
        }
        // Special handling for TagUnset - removes upvalue definitions
        if name == "TagUnset" && args.len() == 2 {
          return tag_unset_ast(&args[0], &args[1]);
        }
        // Special handling for UpSet - automatically determines tags from LHS
        if name == "UpSet" && args.len() == 2 {
          return upset_ast(&args[0], &args[1]);
        }
        // Special handling for UpSetDelayed - like UpSet but delayed (no RHS evaluation)
        if name == "UpSetDelayed" && args.len() == 2 {
          return upset_delayed_ast(&args[0], &args[1]);
        }
        // Special handling for Increment/Decrement - x++ / x--
        // and PreIncrement/PreDecrement - ++x / --x
        if (name == "Increment"
          || name == "Decrement"
          || name == "PreIncrement"
          || name == "PreDecrement")
          && args.len() == 1
        {
          if let Expr::Identifier(var_name) | Expr::Constant(var_name) =
            &args[0]
          {
            let current = ENV.with(|e| e.borrow().get(var_name).cloned());
            let current_val = match current {
              Some(StoredValue::ExprVal(e)) => e,
              Some(StoredValue::Raw(s)) => {
                crate::syntax::string_to_expr(&s).unwrap_or(Expr::Integer(0))
              }
              _ if is_protected_value(var_name) => {
                emit_protected_symbol(var_name);
                let up = matches!(name.as_str(), "Increment" | "PreIncrement");
                let old = evaluate_expr_to_expr(&args[0])?;
                return if name.starts_with("Pre") {
                  let step = Expr::Integer(if up { 1 } else { -1 });
                  evaluate_expr_to_expr(&plus2(old, step))
                } else {
                  Ok(old)
                };
              }
              _ => {
                // Match Mathematica: unset variable → emit rvalue warning
                // and leave the Increment/Decrement/PreIncrement/PreDecrement
                // call unevaluated.
                crate::emit_message(&format!(
                  "{name}::rvalue: {var_name} is not a variable with a value, so its value cannot be changed."
                ));
                return Ok(Expr::FunctionCall {
                  name: name.clone(),
                  args: args.clone(),
                });
              }
            };
            let delta = if name == "Increment" || name == "PreIncrement" {
              Expr::Integer(1)
            } else {
              Expr::Integer(-1)
            };
            let new_val =
              evaluate_expr_to_expr(&plus2(current_val.clone(), delta))?;
            ENV.with(|e| {
              e.borrow_mut_own_value(var_name).insert(
                var_name.clone(),
                StoredValue::Raw(expr_to_string(&new_val)),
              );
            });
            // Post-increment/decrement returns old value; pre returns new value
            if name == "PreIncrement" || name == "PreDecrement" {
              return Ok(new_val);
            }
            return Ok(current_val);
          }
          // Handle Part expressions: ++x[[i]], --x[[i]], x[[i]]++, x[[i]]--
          // and indexed variables: ++x[a], x[a]++ (a DownValue set via `x[a] = v`).
          let is_part = matches!(&args[0], Expr::Part { .. });
          let is_call = matches!(&args[0], Expr::FunctionCall { .. });
          if is_part || is_call {
            // Get the current value at the part position
            let current_val = evaluate_expr_to_expr(&args[0])?;
            if is_call
              && expr_to_string(&current_val) == expr_to_string(&args[0])
            {
              // No value stored for `x[a]`: same rvalue failure as an
              // unset symbol.
              crate::emit_message(&crate::syntax::format_message_with_expr(
                &format!("{name}::rvalue: "),
                &args[0],
                " is not a variable with a value, so its value cannot be changed.",
              ));
              return Ok(Expr::FunctionCall {
                name: name.clone(),
                args: args.clone(),
              });
            }
            let delta = if name == "Increment" || name == "PreIncrement" {
              Expr::Integer(1)
            } else {
              Expr::Integer(-1)
            };
            let new_val =
              evaluate_expr_to_expr(&plus2(current_val.clone(), delta))?;
            // Use Set to assign the new value back to the part
            crate::evaluator::assignment::set_ast(&args[0], &new_val)?;
            if name == "PreIncrement" || name == "PreDecrement" {
              return Ok(new_val);
            }
            return Ok(current_val);
          }
          // Target is a non-assignable literal (number, string, expression).
          // Match wolframscript: emit an rvalue message and leave the call
          // unevaluated — e.g. `--5` → "PreDecrement::rvalue: 5 is not a
          // variable...".
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!("{name}::rvalue: "),
            &args[0],
            " is not a variable with a value, so its value cannot be changed.",
          ));
          return Ok(Expr::FunctionCall {
            name: name.clone(),
            args: args.clone(),
          });
        }
        // Special handling for Unset - x =. (removes definition)
        if name == "Unset" && args.len() == 1 {
          // Thread over lists: '{a, {b}} =.' → {Unset[a], Unset[{b}]}.
          if let Expr::List(items) = &args[0] {
            let mut results = Vec::with_capacity(items.len());
            for it in items {
              let r = evaluate_expr_to_expr(&call1("Unset", it.clone()))?;
              results.push(r);
            }
            return Ok(Expr::List(results.into()));
          }
          if let Expr::Identifier(var_name) | Expr::Constant(var_name) =
            &args[0]
          {
            if crate::evaluator::pattern_matching::is_symbol_protected(var_name)
            {
              crate::emit_message(&format!(
                "Unset::wrsym: Symbol {var_name} is Protected."
              ));
              return Ok(Expr::Identifier("$Failed".to_string()));
            }
            let had_value = ENV.with(|e| e.borrow_mut().remove(var_name));
            if had_value.is_none() {
              // No OwnValue was set. Mathematica still returns Null for
              // 'foo =.' even if foo was never defined, so do the same.
              return Ok(null_expr());
            }
            return Ok(null_expr());
          }
          // OwnValues[sym] =. clears the OwnValue for sym (equivalent to
          // sym =.). Wolfram returns Null whether or not the value was set.
          if let Expr::FunctionCall {
            name: head,
            args: lhs_args,
          } = &args[0]
            && head == "OwnValues"
            && lhs_args.len() == 1
            && let Expr::Identifier(var_name) = &lhs_args[0]
          {
            ENV.with(|e| e.borrow_mut().remove(var_name));
            return Ok(null_expr());
          }
          // SubValues[sym] =. and DownValues[sym] =. clear the corresponding
          // function definitions for sym. A SubValue rule (from `f[a][b] =
          // …`/`f[a][b] := …`) lives in SUB_VALUES rather than FUNC_DEFS, so
          // both maps need clearing for `SubValues[sym] =.` to actually undo
          // a curried definition.
          if let Expr::FunctionCall {
            name: head,
            args: lhs_args,
          } = &args[0]
            && (head == "DownValues" || head == "SubValues")
            && lhs_args.len() == 1
            && let Expr::Identifier(sym_name) = &lhs_args[0]
          {
            crate::FUNC_DEFS.with(|m| {
              m.borrow_mut().remove(sym_name);
            });
            if head == "SubValues" {
              crate::evaluator::assignment::SUB_VALUES.with(|m| {
                m.borrow_mut().remove(sym_name);
              });
            }
            return Ok(null_expr());
          }
          // UpValues[sym] =. removes every upvalue rule attached to
          // `sym`. Each rule lives in two places: `UPVALUES[sym]` (for
          // introspection) and `FUNC_DEFS[outer_head]` (where dispatch
          // looks). Drop both. (Mirrors the upvalue-cleanup branch of
          // `ClearAll[sym]`.)
          if let Expr::FunctionCall {
            name: head,
            args: lhs_args,
          } = &args[0]
            && head == "UpValues"
            && lhs_args.len() == 1
            && let Expr::Identifier(sym_name) = &lhs_args[0]
          {
            crate::evaluator::assignment::clear_upvalues_of(sym_name);
            return Ok(null_expr());
          }
          // Messages[sym] =. — Woxi has no per-symbol message storage
          // yet; treat as a no-op success.
          if let Expr::FunctionCall {
            name: head,
            args: lhs_args,
          } = &args[0]
            && head == "Messages"
            && lhs_args.len() == 1
            && matches!(&lhs_args[0], Expr::Identifier(_))
          {
            return Ok(null_expr());
          }
          // A raw object (a number, a string) has no values at all.
          if matches!(
            &args[0],
            Expr::Integer(_)
              | Expr::BigInteger(_)
              | Expr::Real(_)
              | Expr::BigFloat(..)
              | Expr::String(_)
          ) || matches!(&args[0], Expr::FunctionCall { name, .. }
            if name == "Rational" || name == "Complex")
          {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "Unset::usraw: Cannot unset raw object ",
              &args[0],
              ".",
            ));
            return Ok(fail_expr());
          }
          // A protected head has no values to remove (`(a -> b) =.`).
          if !matches!(&args[0], Expr::Identifier(_) | Expr::List(_) | Expr::Part { .. })
            && let head = crate::evaluator::pattern_matching::get_expr_head(&args[0])
            && crate::evaluator::pattern_matching::is_symbol_protected(&head)
            // These hold definitions of their argument.
            && !matches!(
              head.as_str(),
              "Part" | "N" | "Options" | "Default" | "Format" | "Attributes"
                | "Messages" | "MessageName" | "OwnValues" | "DownValues"
                | "UpValues" | "SubValues" | "NValues" | "FormatValues"
                | "DefaultValues" | "Condition" | "HoldPattern" | "Pattern"
                | "Verbatim" | "MakeBoxes" | "Derivative"
            )
            // nor do the upvalues of its arguments.
            && !crate::functions::list_helpers_ast::expr_children(&args[0])
              .unwrap_or_default()
              .iter()
              .any(|a| {
                let tag = crate::evaluator::pattern_matching::get_expr_head(a);
                let tag = if matches!(a, Expr::Identifier(_)) {
                  expr_to_string(a)
                } else {
                  tag
                };
                crate::UPVALUES.with(|m| {
                  m.borrow().get(&tag).is_some_and(|v| !v.is_empty())
                })
              })
          {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              &format!("Unset::write: Tag {head} in "),
              &crate::evaluator::assignment::evaluated_arithmetic_lhs(&args[0]),
              " is Protected.",
            ));
            return Ok(fail_expr());
          }
          if let Expr::FunctionCall { name: symbol, .. } = &args[0]
            && let Some((head, shown)) =
              crate::evaluator::assignment::protected_value_call(
                symbol, &args[0],
              )
          {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              &format!("Unset::write: Tag {head} in "),
              &shown,
              " is Protected.",
            ));
            return Ok(fail_expr());
          }
          // Pattern-based unset: f[args] =.
          // Requires a matching DownValue in FUNC_DEFS; otherwise Mathematica
          // emits an 'Unset::norep' warning and returns $Failed.
          if let Expr::FunctionCall {
            name: head,
            args: lhs_args,
          } = &args[0]
          {
            // The arguments are evaluated, as `Set` evaluates them (unless
            // the head holds them): `k = Unique[]; f[k] = 1; f[k] =.` removes
            // the value of `f[$1]`.
            let mut evaluated_args = Vec::with_capacity(lhs_args.len());
            for (i, a) in lhs_args.iter().enumerate() {
              if crate::evaluator::assignment::lhs_slot_is_held(head, i)
                || crate::evaluator::pattern_matching::contains_pattern(a)
              {
                evaluated_args.push(a.clone());
              } else {
                evaluated_args.push(evaluate_expr_to_expr(a)?);
              }
            }
            let target = Expr::FunctionCall {
              name: head.clone(),
              args: evaluated_args.clone().into(),
            };
            // A value for literal arguments (`f[a] = 1`) is kept apart from
            // the pattern rules.
            let removed_memo = crate::MEMO_VALUES.with(|m| {
              let mut map = m.borrow_mut();
              let Some(cache) = map.get_mut(head) else {
                return false;
              };
              cache
                .remove(&crate::definition_memo_key(&evaluated_args))
                .is_some()
            });
            if removed_memo {
              return Ok(null_expr());
            }
            let args = [target];
            let Expr::FunctionCall { args: lhs_args, .. } = &args[0] else {
              unreachable!()
            };
            let had_any = crate::FUNC_DEFS.with(|m| {
              m.borrow().get(head).is_some_and(|defs| !defs.is_empty())
            });
            if !had_any {
              let lhs_str = expr_to_string(&args[0]);
              crate::emit_message(&format!(
                "Unset::norep: Assignment on {head} for {lhs_str} not found."
              ));
              return Ok(fail_expr());
            }
            // Reconstruct each entry's LHS pattern and remove only the entry
            // whose LHS matches the unset pattern. Two entries with the same
            // outer head can have different inner patterns (e.g.
            // `MakeBoxes[F[x__], fmt_]` vs `MakeBoxes[G[x___], fmt_]`); we
            // need per-entry comparison so unsetting one keeps the other.
            let target_lhs_str = expr_to_string(&args[0]);
            let mut removed_any = false;
            crate::FUNC_DEFS.with(|m| {
              let mut map = m.borrow_mut();
              if let Some(entries) = map.get_mut(head) {
                let original_len = entries.len();
                entries.retain(|rule| {
                  let (params, conds, _, heads, blank_types, _) = rule.parts();
                  let pattern_args: Vec<Expr> = params
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                      // Structural pattern: pull the original pattern AST
                      // out of the __StructuralPattern__ marker.
                      if let Some(Some(Expr::FunctionCall {
                        name: cn,
                        args: ca,
                      })) = conds.get(i)
                        && cn == "__StructuralPattern__"
                        && ca.len() == 2
                      {
                        return ca[1].clone();
                      }
                      // Literal-match (SameQ): use the literal value.
                      if let Some(Some(Expr::Comparison {
                        operands,
                        operators,
                      })) = conds.get(i)
                        && operators
                          .iter()
                          .any(|op| matches!(op, ComparisonOp::SameQ))
                        && let Some(literal_val) = operands.get(1)
                      {
                        return literal_val.clone();
                      }
                      Expr::Pattern {
                        name: p.clone(),
                        head: heads.get(i).and_then(std::clone::Clone::clone),
                        blank_type: blank_types.get(i).copied().unwrap_or(1),
                      }
                    })
                    .collect();
                  let entry_lhs = Expr::FunctionCall {
                    name: head.clone(),
                    args: pattern_args.into(),
                  };
                  let entry_lhs_str = expr_to_string(&entry_lhs);
                  entry_lhs_str != target_lhs_str
                });
                removed_any = entries.len() < original_len;
                if entries.is_empty() {
                  map.remove(head);
                }
              }
            });
            if !removed_any {
              let lhs_str = expr_to_string(&args[0]);
              crate::emit_message(&format!(
                "Unset::norep: Assignment on {head} for {lhs_str} not found."
              ));
              return Ok(fail_expr());
            }
            let _ = lhs_args;
            return Ok(null_expr());
          }
          // `f[a][b] =.` removes the rule stored for that left-hand side.
          if matches!(&args[0], Expr::CurriedCall { .. }) {
            let lhs =
              crate::evaluator::assignment::evaluated_curried_lhs(&args[0])?;
            if matches!(lhs, Expr::FunctionCall { .. }) {
              return crate::evaluator::evaluate_expr_to_expr(&call1(
                "Unset", lhs,
              ));
            }
            let mut inner = &lhs;
            while let Expr::CurriedCall { func, .. } = inner {
              inner = func;
            }
            if let Expr::FunctionCall { name: head, .. } = inner {
              let written = expr_to_string(&lhs);
              let removed =
                crate::evaluator::assignment::SUB_VALUES.with(|m| {
                  m.borrow_mut().get_mut(head).is_some_and(|rules| {
                    let before = rules.len();
                    rules.retain(|(rule, ..)| expr_to_string(rule) != written);
                    rules.len() < before
                  })
                });
              if !removed {
                crate::emit_message(&format!(
                  "Unset::norep: Assignment on {head} for {written} not found."
                ));
                return Ok(fail_expr());
              }
            }
          }
          return Ok(null_expr());
        }
        // Definition and FullDefinition have HoldAll in Wolfram, so their
        // argument stays unevaluated. Information has no Hold attribute —
        // its argument is evaluated like any other call. The `?symbol` REPL
        // shortcut wraps the arg in `Unevaluated` to preserve symbol
        // inspection (handled in the Information dispatcher).
        if (name == "Definition" || name == "FullDefinition")
          && !args.is_empty()
        {
          return evaluate_function_call_ast(name, args);
        }
        // ApplyTo[x, f] (x //= f): set x to f[x] and return the new
        // value. HoldFirst; an unset variable emits rvalue.
        if name == "ApplyTo" && args.len() == 2 {
          if let Expr::Identifier(var_name) = &args[0] {
            let current = ENV.with(|e| e.borrow().get(var_name).cloned());
            let current_val = match current {
              Some(StoredValue::ExprVal(e)) => e,
              Some(StoredValue::Raw(s)) => {
                crate::syntax::string_to_expr(&s).unwrap_or(Expr::Integer(0))
              }
              _ => {
                crate::emit_message(&format!(
                  "ApplyTo::rvalue: {var_name} is not a variable with a value, so its value cannot be changed."
                ));
                return Ok(Expr::FunctionCall {
                  name: name.clone(),
                  args: args.clone(),
                });
              }
            };
            let func = evaluate_expr_to_expr(&args[1])?;
            let new_val =
              crate::evaluator::function_application::apply_function_to_arg(
                &func,
                &current_val,
              )?;
            ENV.with(|e| {
              e.borrow_mut_own_value(var_name).insert(
                var_name.clone(),
                StoredValue::ExprVal(new_val.clone()),
              );
            });
            return Ok(new_val);
          }
          // A part (`a[[2]] //= Sqrt`) or a call that already has a value
          // (`counts[x] //= f`) is read, transformed and written back, as
          // AddTo does for its targets.
          let is_part = matches!(&args[0], Expr::Part { .. })
            || matches!(&args[0], Expr::FunctionCall { name: n, .. } if n == "Part");
          if is_part
            || matches!(
              &args[0],
              Expr::FunctionCall { .. } | Expr::CurriedCall { .. }
            )
          {
            let target = if is_part {
              args[0].clone()
            } else {
              evaluated_call_target(&args[0])?
            };
            let current_val = evaluate_expr_to_expr(&target)?;
            let unset = !is_part
              && expr_to_string(&current_val) == expr_to_string(&target);
            if !unset {
              let func = evaluate_expr_to_expr(&args[1])?;
              let new_val =
                crate::evaluator::function_application::apply_function_to_arg(
                  &func,
                  &current_val,
                )?;
              crate::evaluator::assignment::set_ast(&args[0], &new_val)?;
              return Ok(new_val);
            }
          }
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "ApplyTo::rvalue: ",
            &args[0],
            " is not a variable with a value, so its value cannot be changed.",
          ));
          return Ok(Expr::FunctionCall {
            name: name.clone(),
            args: args.clone(),
          });
        }
        // Special handling for AddTo, SubtractFrom, TimesBy, DivideBy - x += y, x -= y, etc.
        if (name == "AddTo"
          || name == "SubtractFrom"
          || name == "TimesBy"
          || name == "DivideBy")
          && args.len() == 2
        {
          let op = match name.as_str() {
            "AddTo" => BinaryOperator::Plus,
            "SubtractFrom" => BinaryOperator::Minus,
            "TimesBy" => BinaryOperator::Times,
            "DivideBy" => BinaryOperator::Divide,
            _ => unreachable!(),
          };
          // A rule or a written fraction has a protected head: the new
          // value is computed, but cannot be stored.
          let protected_head = match &args[0] {
            Expr::Rule { .. } => Some("Rule"),
            Expr::RuleDelayed { .. } => Some("RuleDelayed"),
            Expr::FunctionCall { name: h, .. }
              if h == "Rational" || h == "Times" =>
            {
              Some("Times")
            }
            Expr::BinaryOp {
              op: BinaryOperator::Divide | BinaryOperator::Times,
              ..
            } => Some("Times"),
            _ => None,
          };
          if let Some(head) = protected_head {
            let current_val = evaluate_expr_to_expr(&args[0])?;
            let rhs = evaluate_expr_to_expr(&args[1])?;
            let new_val = evaluate_expr_to_expr(&binop(op, current_val, rhs))?;
            crate::emit_message(&crate::syntax::format_message_pieces(&[
              crate::syntax::MessagePiece::Text(format!(
                "Set::write: Tag {head} in "
              )),
              crate::syntax::MessagePiece::Expr(&args[0]),
              crate::syntax::MessagePiece::Text(" is Protected.".to_string()),
            ]));
            return Ok(new_val);
          }
          if !matches!(
            &args[0],
            Expr::Identifier(_)
              | Expr::Constant(_)
              | Expr::Part { .. }
              | Expr::FunctionCall { .. }
              | Expr::CurriedCall { .. }
              | Expr::List(_)
          ) {
            emit_rvalue(name, &args[0]);
            return Ok(Expr::FunctionCall {
              name: name.clone(),
              args: args.clone(),
            });
          }
          // `{w, h} *= k` is `{w, h} = {w, h} k`: the list of targets is
          // read, combined, and assigned back element by element.
          if let Expr::List(_) = &args[0] {
            let current_val = evaluate_expr_to_expr(&args[0])?;
            // A list of what holds no value is no target.
            if expr_to_string(&current_val) == expr_to_string(&args[0]) {
              emit_rvalue(name, &args[0]);
              return Ok(Expr::FunctionCall {
                name: name.clone(),
                args: args.clone(),
              });
            }
            let rhs = evaluate_expr_to_expr(&args[1])?;
            let new_val = evaluate_expr_to_expr(&binop(op, current_val, rhs))?;
            crate::evaluator::assignment::set_ast(&args[0], &new_val)?;
            return Ok(new_val);
          }
          if let Expr::Identifier(var_name) | Expr::Constant(var_name) =
            &args[0]
          {
            let current = ENV.with(|e| e.borrow().get(var_name).cloned());
            let current_val = match current {
              Some(StoredValue::ExprVal(e)) => e,
              Some(StoredValue::Raw(s)) => {
                crate::syntax::string_to_expr(&s).unwrap_or(Expr::Integer(0))
              }
              _ if is_protected_value(var_name) => {
                let rhs = evaluate_expr_to_expr(&args[1])?;
                let new_val =
                  evaluate_expr_to_expr(&binop(op, args[0].clone(), rhs))?;
                emit_protected_symbol(var_name);
                return Ok(new_val);
              }
              _ => {
                crate::emit_message(&format!(
                  "{name}::rvalue: {var_name} is not a variable with a value, so its value cannot be changed."
                ));
                // Match Mathematica: leave the whole call unevaluated.
                return Ok(Expr::FunctionCall {
                  name: name.clone(),
                  args: args.clone(),
                });
              }
            };
            let rhs = evaluate_expr_to_expr(&args[1])?;
            let new_val = evaluate_expr_to_expr(&binop(op, current_val, rhs))?;
            ENV.with(|e| {
              e.borrow_mut_own_value(var_name).insert(
                var_name.clone(),
                StoredValue::ExprVal(new_val.clone()),
              );
            });
            return Ok(new_val);
          }
          if let Expr::Part { .. } = &args[0] {
            let rhs = evaluate_expr_to_expr(&args[1])?;
            let current_val = evaluate_expr_to_expr(&args[0])?;
            let new_val = evaluate_expr_to_expr(&binop(op, current_val, rhs))?;
            crate::evaluator::assignment::set_ast(&args[0], &new_val)?;
            return Ok(new_val);
          }
          // A call target — `counts[x] += 1` on a symbol used as a lookup
          // table, or `state["pos"] += n` on one used as a record. Like a
          // symbol target it has to hold a value already: with no
          // definition to read, `counts[x]` evaluates back to itself and
          // wolframscript reports `::rvalue` rather than defining it.
          if matches!(
            &args[0],
            Expr::FunctionCall { .. } | Expr::CurriedCall { .. }
          ) {
            let target = evaluated_call_target(&args[0])?;
            let current_val = evaluate_expr_to_expr(&target)?;
            if expr_to_string(&current_val) == expr_to_string(&target) {
              emit_rvalue(name, &args[0]);
              return Ok(Expr::FunctionCall {
                name: name.clone(),
                args: args.clone(),
              });
            }
            let rhs = evaluate_expr_to_expr(&args[1])?;
            let new_val = evaluate_expr_to_expr(&binop(op, current_val, rhs))?;
            // Write through the target as written — `set_ast` evaluates the
            // arguments itself, and messages about it quote the source form.
            crate::evaluator::assignment::set_ast(&args[0], &new_val)?;
            return Ok(new_val);
          }
        }
        // AppendTo/PrependTo on a Part target: AppendTo[x[[i]], v]
        // Evaluate the current value at the Part location, append, then
        // write back via the existing Part-assignment machinery. This is
        // how wolframscript handles `AppendTo[nums[[k]], i]`.
        if (name == "AppendTo" || name == "PrependTo")
          && args.len() == 2
          && let Expr::Part { .. } = &args[0]
        {
          let elem = evaluate_expr_to_expr(&args[1])?;
          let is_append = name == "AppendTo";
          let mut current = evaluate_expr_to_expr(&args[0])?;
          // A part that is not there stays a call of `Part`, which takes the
          // element as one more argument.
          if let Expr::Part { .. } = &current {
            let mut parts = Vec::new();
            let mut whole = &current;
            while let Expr::Part { expr, index } = whole {
              parts.insert(0, index.as_ref().clone());
              whole = expr;
            }
            parts.insert(0, whole.clone());
            parts.insert(if is_append { parts.len() } else { 0 }, elem);
            let mut parts = parts.into_iter();
            let Some(first) = parts.next() else {
              return Ok(unevaluated(name, args));
            };
            let longer = parts.fold(first, |expr, index| Expr::Part {
              expr: Box::new(expr),
              index: Box::new(index),
            });
            crate::evaluator::assignment::set_ast(&args[0], &longer)?;
            return Ok(longer);
          }
          let new_val = match &mut current {
            Expr::List(items) => {
              let mut items = std::mem::take(items);
              if is_append {
                items.push(elem);
              } else {
                items.insert(0, elem);
              }
              Expr::List(items)
            }
            Expr::FunctionCall {
              name: head,
              args: fa,
            } => {
              let head = std::mem::take(head);
              let mut fa = std::mem::take(fa);
              if is_append {
                fa.push(elem);
              } else {
                fa.insert(0, elem);
              }
              Expr::FunctionCall {
                name: head,
                args: fa,
              }
            }
            _ => {
              // The Part location holds an atom, which cannot be extended.
              // wolframscript reports it against the original Part
              // expression rather than against the value it found.
              crate::emit_message(&crate::syntax::format_message_pieces(&[
                crate::syntax::MessagePiece::Text(format!(
                  "{name}::normal: Nonatomic expression expected at position 1 in "
                )),
                crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
                crate::syntax::MessagePiece::Text(".".to_string()),
              ]));
              return Ok(unevaluated(name, args));
            }
          };
          crate::evaluator::assignment::set_ast(&args[0], &new_val)?;
          return Ok(new_val);
        }
        // AppendTo/PrependTo on an indexed (DownValue) target:
        // AppendTo[f[1], v] after `f[1] = {…}`. Evaluate the stored value,
        // extend it, and write it back through the same indexed-assignment
        // path `f[1] = …` takes. A target with no stored value evaluates
        // to itself — that is the rvalue error case.
        if (name == "AppendTo" || name == "PrependTo")
          && args.len() == 2
          && matches!(&args[0], Expr::FunctionCall { .. })
        {
          let is_append = name == "AppendTo";
          let mut current = evaluate_expr_to_expr(&args[0])?;
          let has_value = expr_to_string(&current) != expr_to_string(&args[0]);
          if has_value {
            let elem = evaluate_expr_to_expr(&args[1])?;
            let new_val = match &mut current {
              Expr::List(items) => {
                let mut items = std::mem::take(items);
                if is_append {
                  items.push(elem);
                } else {
                  items.insert(0, elem);
                }
                Expr::List(items)
              }
              Expr::FunctionCall {
                name: head,
                args: fa,
              } => {
                let head = std::mem::take(head);
                let mut fa = std::mem::take(fa);
                if is_append {
                  fa.push(elem);
                } else {
                  fa.insert(0, elem);
                }
                Expr::FunctionCall {
                  name: head,
                  args: fa,
                }
              }
              _ => {
                crate::emit_message(&crate::syntax::format_message_pieces(&[
                  crate::syntax::MessagePiece::Text(format!(
                    "{name}::normal: Nonatomic expression expected at position 1 in "
                  )),
                  crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
                  crate::syntax::MessagePiece::Text(".".to_string()),
                ]));
                return Ok(unevaluated(name, args));
              }
            };
            crate::evaluator::assignment::set_ast(&args[0], &new_val)?;
            return Ok(new_val);
          }
        }
        // A rule has a protected head: the extended rule is built, but
        // cannot be stored.
        if (name == "AppendTo" || name == "PrependTo")
          && args.len() == 2
          && matches!(&args[0], Expr::Rule { .. } | Expr::RuleDelayed { .. })
        {
          let head = if matches!(&args[0], Expr::Rule { .. }) {
            "Rule"
          } else {
            "RuleDelayed"
          };
          let base = if name == "AppendTo" {
            "Append"
          } else {
            "Prepend"
          };
          let new_val = evaluate_function_call_ast(base, args)?;
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(format!(
              "Set::write: Tag {head} in "
            )),
            crate::syntax::MessagePiece::Expr(&args[0]),
            crate::syntax::MessagePiece::Text(" is Protected.".to_string()),
          ]));
          return Ok(new_val);
        }
        if (name == "AppendTo" || name == "PrependTo")
          && args.len() == 2
          && matches!(&args[0], Expr::BinaryOp { .. })
          && let target = evaluate_expr_to_expr(&args[0])?
          && expr_to_string(&target) != expr_to_string(&args[0])
          && let Expr::String(ref head) = evaluate_function_call_ast(
            "SymbolName",
            &[evaluate_function_call_ast(
              "Head",
              std::slice::from_ref(&target),
            )?],
          )?
          && matches!(head.as_str(), "Plus" | "Times" | "Power")
        {
          let extended = evaluate_function_call_ast(
            if name == "AppendTo" {
              "Append"
            } else {
              "Prepend"
            },
            &[target.clone(), args[1].clone()],
          )?;
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!("Set::write: Tag {head} in "),
            &target,
            " is Protected.",
          ));
          return evaluate_expr_to_expr(&extended);
        }
        // Arithmetic is evaluated: a number has no elements, and a sum or
        // product with one more cannot be stored.
        if (name == "AppendTo" || name == "PrependTo")
          && args.len() == 2
          && matches!(&args[0], Expr::BinaryOp { .. })
          && crate::functions::predicate_ast::is_numeric_q(
            &evaluate_expr_to_expr(&args[0])?,
          )
        {
          let call = unevaluated(
            name,
            &[args[0].clone(), evaluate_expr_to_expr(&args[1])?],
          );
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!(
              "{name}::normal: Nonatomic expression expected at position 1 in "
            ),
            &call,
            ".",
          ));
          return Ok(call);
        }
        // A target that is neither a symbol nor a Part cannot hold a value.
        if (name == "AppendTo" || name == "PrependTo")
          && args.len() == 2
          && !matches!(&args[0], Expr::Identifier(_) | Expr::Part { .. })
        {
          // A list that is another one once evaluated takes the new value
          // as an assignment would.
          if matches!(&args[0], Expr::List(_)) {
            let value = evaluate_expr_to_expr(&args[0])?;
            if !crate::evaluator::pattern_matching::expr_equal(&value, &args[0])
            {
              let longer = evaluate_expr_to_expr(&call(
                name.trim_end_matches("To"),
                vec![value, args[1].clone()],
              ))?;
              return crate::evaluator::assignment::set_ast(&args[0], &longer);
            }
          }
          emit_rvalue(name, &args[0]);
          return Ok(unevaluated(
            name,
            &[args[0].clone(), evaluate_expr_to_expr(&args[1])?],
          ));
        }
        // Special handling for AppendTo, PrependTo - x = Append[x, elem]
        if (name == "AppendTo" || name == "PrependTo")
          && args.len() == 2
          && let Expr::Identifier(var_name) = &args[0]
        {
          let elem = evaluate_expr_to_expr(&args[1])?;
          let is_append = name == "AppendTo";
          // Fast path: stored value is already an ExprVal(List) or
          // ExprVal(FunctionCall). Mutate the stored ExprList in place
          // and clone the result once for the return value. Avoids the
          // O(N) clone-on-read that the previous get(...).cloned() path
          // paid on every iteration of a `Do[AppendTo[xs, …], …]` loop.
          // A stored value that is known to be evaluated stays so with one
          // more evaluated element: the mark the mutation drops is put
          // back, or every read between two `AppendTo`s of a loop would
          // evaluate the whole accumulated list again.
          let epochs_before = (
            crate::epoch::current_epoch(),
            crate::epoch::current_protected_epoch(),
          );
          let remark = |items: &crate::ExprList,
                        mark_before: u64,
                        head: u64| {
            if mark_before == 0 {
              return;
            }
            if mark_before == epochs_before.1
              && mentions_only_protected_symbols(&elem)
            {
              items
                .mark_evaluated(crate::epoch::current_protected_epoch(), head);
            } else if (mark_before == epochs_before.0
              || mark_before == epochs_before.1)
              && !crate::syntax::mentions_symbol(&elem, var_name)
            {
              items.mark_evaluated(crate::epoch::current_epoch(), head);
            }
          };
          let mutated = ENV.with(|e| -> Option<Expr> {
            let mut env = e.borrow_mut_own_value(var_name);
            match env.get_mut(var_name) {
              Some(StoredValue::ExprVal(stored)) => match stored {
                Expr::List(items) => {
                  let head = crate::expr_list::owner_head_tag(None);
                  let mark_before = items.evaluated_at_for(head);
                  if is_append {
                    items.push_back(elem.clone());
                  } else {
                    items.push_front(elem.clone());
                  }
                  // Share a large list first so the clone returned to the
                  // caller is O(1) instead of a copy of the whole array.
                  share_large_lists(stored, 0);
                  if let Expr::List(items) = &*stored {
                    remark(items, mark_before, head);
                  }
                  Some(stored.clone())
                }
                Expr::FunctionCall {
                  name: fn_name,
                  args: fn_args,
                } => {
                  let head = crate::expr_list::owner_head_tag(Some(fn_name));
                  let mark_before = fn_args.evaluated_at_for(head);
                  if is_append {
                    fn_args.push_back(elem.clone());
                  } else {
                    fn_args.push_front(elem.clone());
                  }
                  remark(fn_args, mark_before, head);
                  Some(stored.clone())
                }
                _ => None,
              },
              _ => None,
            }
          });
          if let Some(new_val) = mutated {
            // Register the appended/prepended symbol in $PrintForms /
            // $OutputForms when the target is `$BoxForms`. wolframscript
            // exposes user-added box forms in those lists even after a
            // subsequent `$BoxForms=.` clears the OwnValue.
            if var_name == "$BoxForms"
              && let Expr::Identifier(form_name) = &args[1]
            {
              crate::evaluator::assignment::register_user_print_form(form_name);
            }
            return Ok(new_val);
          }

          // Slow path: stored value is Raw / Association / not yet bound /
          // a non-list ExprVal. Read, decode, mutate, store back.
          let current = ENV.with(|e| e.borrow().get(var_name).cloned());
          let mut current_val = match current {
            Some(StoredValue::ExprVal(e)) => e,
            Some(StoredValue::Raw(s)) => crate::syntax::string_to_expr(&s)
              .unwrap_or(Expr::List(vec![].into())),
            // An association gains the appended rule as an entry — the same
            // write `Append[assoc, rule]` followed by `Set` would make.
            Some(StoredValue::Association(_)) => {
              let assoc = evaluate_expr_to_expr(&args[0])?;
              let appended = evaluate_expr_to_expr(&call(
                if is_append { "Append" } else { "Prepend" },
                vec![assoc, elem],
              ))?;
              crate::evaluator::assignment::set_ast(&args[0], &appended)?;
              return Ok(appended);
            }
            // System variables like `$BoxForms` aren't in ENV until written —
            // first AppendTo seeds the env from the built-in default.
            _ => {
              if let Some(default) =
                crate::evaluator::listable::get_system_variable(var_name)
              {
                default
              } else {
                // wolframscript reports that the target has no value and
                // leaves the call alone; it is not an error.
                emit_rvalue(name, &args[0]);
                return Ok(Expr::FunctionCall {
                  name: name.clone(),
                  args: args.clone(),
                });
              }
            }
          };
          let new_val = match &mut current_val {
            Expr::List(items) => {
              let mut items = std::mem::take(items);
              if is_append {
                items.push(elem);
              } else {
                items.insert(0, elem);
              }
              Expr::List(items)
            }
            // AppendTo/PrependTo also work on any FunctionCall head
            // (matches wolframscript: AppendTo[f[a,b], x] -> f[a,b,x]).
            Expr::FunctionCall {
              name: head,
              args: fn_args,
            } => {
              let mut new_args = std::mem::take(fn_args);
              if is_append {
                new_args.push(elem);
              } else {
                new_args.insert(0, elem);
              }
              Expr::FunctionCall {
                name: head.clone(),
                args: new_args,
              }
            }
            _ => {
              return Err(InterpreterError::EvaluationError(format!(
                "{name}: {var_name} is not a list"
              )));
            }
          };
          // Store as ExprVal rather than re-serializing to a Raw string.
          // The Raw form forces the next AppendTo/PrependTo on the same
          // variable to re-parse the entire list, which makes a tight
          // `Do[AppendTo[xs, …], …]` loop quadratic. ExprVal keeps the
          // updated list as an Expr in place, so the loop is amortized
          // O(n).
          ENV.with(|e| {
            e.borrow_mut_own_value(var_name)
              .insert(var_name.clone(), StoredValue::ExprVal(new_val.clone()));
          });
          if var_name == "$BoxForms"
            && let Expr::Identifier(form_name) = &args[1]
          {
            crate::evaluator::assignment::register_user_print_form(form_name);
          }
          return Ok(new_val);
        }
        // AssociateTo on something other than a symbol: a part of a variable
        // is updated through Part assignment; anything else is reported.
        if name == "AssociateTo"
          && args.len() == 2
          && !matches!(&args[0], Expr::Identifier(_))
        {
          return associate_to_non_symbol(&args[0], &args[1]);
        }
        // Special handling for AssociateTo - x = Append[x, key -> val]
        if name == "AssociateTo"
          && args.len() == 2
          && let Expr::Identifier(var_name) = &args[0]
        {
          let rule = evaluate_expr_to_expr(&args[1])?;
          // Collect the key→value pairs to add. The second argument may be a
          // single rule (`a -> b`), an association, or a list of rules and/or
          // associations (`{k1 -> v1, k2 -> v2}`) — all documented forms.
          fn collect_pairs(e: &Expr, out: &mut Vec<(Expr, Expr)>) -> bool {
            match e {
              Expr::Rule {
                pattern,
                replacement,
              } => {
                out.push((
                  pattern.as_ref().clone(),
                  replacement.as_ref().clone(),
                ));
                true
              }
              Expr::Association(items) => {
                out.extend(items.iter().cloned());
                true
              }
              Expr::List(items) => {
                items.iter().all(|it| collect_pairs(it, out))
              }
              _ => false,
            }
          }
          let mut new_pairs: Vec<(Expr, Expr)> = Vec::new();
          if !collect_pairs(&rule, &mut new_pairs) {
            // Not a recognized key-value form — return unevaluated.
            return Ok(call("AssociateTo", vec![args[0].clone(), rule]));
          }
          let current = ENV.with(|e| e.borrow().get(var_name).cloned());
          let mut items = match &current {
            Some(StoredValue::Association(pairs)) => pairs
              .iter()
              .map(|(k, v)| {
                let ke = crate::syntax::string_to_expr(k)
                  .unwrap_or(Expr::String(k.clone()));
                (ke, v.clone())
              })
              .collect::<Vec<_>>(),
            Some(StoredValue::ExprVal(Expr::Association(items))) => {
              items.clone()
            }
            Some(StoredValue::Raw(s)) => {
              match crate::syntax::string_to_expr(s) {
                Ok(Expr::Association(ref items)) => items.clone(),
                _ => {
                  return Ok(call("AssociateTo", vec![args[0].clone(), rule]));
                }
              }
            }
            None => {
              crate::emit_message(&format!(
                "AssociateTo::blnoval: The symbol {var_name} at position 1 \
                 should have an immediate value defined."
              ));
              return Ok(call("AssociateTo", vec![args[0].clone(), rule]));
            }
            _ => {
              return Ok(call("AssociateTo", vec![args[0].clone(), rule]));
            }
          };
          for (key, val) in new_pairs {
            if let Some(pos) = items.iter().position(|(k, _)| {
              crate::evaluator::pattern_matching::expr_equal(k, &key)
            }) {
              items[pos].1 = val;
            } else {
              items.push((key, val));
            }
          }
          let new_val = Expr::Association(items);
          let pairs: Vec<(String, Expr)> = match &new_val {
            Expr::Association(items) => items
              .iter()
              .map(|(k, v)| (expr_to_string(k), v.clone()))
              .collect(),
            _ => unreachable!(),
          };
          ENV.with(|e| {
            e.borrow_mut_own_value(var_name)
              .insert(var_name.clone(), StoredValue::Association(pairs));
          });
          return Ok(new_val);
        }
        // Special handling for KeyDropFrom - removes key from association variable
        if name == "KeyDropFrom"
          && args.len() == 2
          && let Expr::Identifier(var_name) = &args[0]
        {
          let key = evaluate_expr_to_expr(&args[1])?;
          let current = ENV.with(|e| e.borrow().get(var_name).cloned());
          let items = match &current {
            Some(StoredValue::Association(pairs)) => pairs
              .iter()
              .map(|(k, v)| {
                let ke = crate::syntax::string_to_expr(k)
                  .unwrap_or(Expr::String(k.clone()));
                (ke, v.clone())
              })
              .collect::<Vec<_>>(),
            Some(StoredValue::ExprVal(Expr::Association(items))) => {
              items.clone()
            }
            Some(StoredValue::Raw(s)) => {
              match crate::syntax::string_to_expr(s) {
                Ok(Expr::Association(ref items)) => items.clone(),
                _ => {
                  return Ok(call("KeyDropFrom", vec![args[0].clone(), key]));
                }
              }
            }
            _ => {
              // Undefined symbol: wolframscript emits ::blnoval.
              crate::emit_message(&format!(
                "KeyDropFrom::blnoval: The symbol {var_name} at position 1 should have an immediate value defined."
              ));
              return Ok(call("KeyDropFrom", vec![args[0].clone(), key]));
            }
          };
          let filtered: Vec<(Expr, Expr)> = items
            .into_iter()
            .filter(|(k, _)| {
              !crate::evaluator::pattern_matching::expr_equal(k, &key)
            })
            .collect();
          let new_val = Expr::Association(filtered);
          let pairs: Vec<(String, Expr)> = match &new_val {
            Expr::Association(items) => items
              .iter()
              .map(|(k, v)| (expr_to_string(k), v.clone()))
              .collect(),
            _ => unreachable!(),
          };
          ENV.with(|e| {
            e.borrow_mut_own_value(var_name)
              .insert(var_name.clone(), StoredValue::Association(pairs));
          });
          return Ok(new_val);
        }
        // Return[val] is a value that the constructs around it look for;
        // Return[val, head] leaves the nearest `head` at once.
        if name == "Return" && args.len() <= 2 {
          let mut values = args
            .iter()
            .map(evaluate_expr_to_expr)
            .collect::<Result<Vec<_>, _>>()?;
          if let [_, Expr::Identifier(head)] = &values[..] {
            let head = head.clone();
            let value = values.swap_remove(0);
            return Err(InterpreterError::ReturnFrom(Box::new(value), head));
          }
          return Ok(call("Return", values));
        }
        // Break[] and Continue[] raise their loop signals; Break[val] (or
        // Break[val, loop]) also makes `val` the value of the loop it
        // leaves.
        if (name == "Break" || name == "Continue")
          && (args.len() < 2
            || matches!(&args[1], Expr::Identifier(h)
              if matches!(h.as_str(), "Do" | "For" | "While" | "Until")))
        {
          let value = match args.first() {
            Some(a) => Some(evaluate_expr_to_expr(a)?),
            None => None,
          };
          let mut shown = value.clone().into_iter().collect::<Vec<_>>();
          shown.extend(args.iter().skip(1).cloned());
          set_loop_signal(
            Some(Expr::FunctionCall {
              name: name.clone(),
              args: shown.into(),
            }),
            if name == "Break" { value } else { None },
          );
          return Err(if name == "Break" {
            InterpreterError::BreakSignal
          } else {
            InterpreterError::ContinueSignal
          });
        }
        // Label[tag] is not evaluated — it stays symbolic.
        // CompoundExpression handles it via find_label_index on the AST.
        // Special handling for Goto[tag] — evaluates the tag then raises GotoSignal
        if name == "Goto" && args.len() == 1 {
          let tag = evaluate_expr_to_expr(&args[0])?;
          return Err(InterpreterError::GotoSignal(Box::new(tag)));
        }
        // Special handling for Throw[value] and Throw[value, tag]
        if name == "Throw" && !args.is_empty() && args.len() <= 2 {
          let val = evaluate_expr_to_expr(&args[0])?;
          let tag = if args.len() == 2 {
            Some(Box::new(evaluate_expr_to_expr(&args[1])?))
          } else {
            None
          };
          return Err(InterpreterError::ThrowValue(Box::new(val), tag));
        }
        // Special handling for Catch[expr], Catch[expr, form] and
        // Catch[expr, form, f]. The form is matched as a pattern (so `a | b`
        // and `_` work); with the 3-argument form, `f[value, tag]` is returned
        // instead of the bare thrown value.
        if name == "Catch" && !args.is_empty() && args.len() <= 3 {
          let tag_pattern = if args.len() >= 2 {
            Some(evaluate_expr_to_expr(&args[1])?)
          } else {
            None
          };
          let outcome = evaluate_expr_to_expr(&args[0]);
          // Running out of memory throws `SystemException[
          // "MemoryAllocationFailure"]`, which a matching form catches
          // (`Catch[expr, _SystemException]`).
          let outcome = match outcome {
            Err(InterpreterError::Terminated(tag))
              if tag == crate::evaluator::resource_limits::OUT_OF_MEMORY =>
            {
              let exception = Expr::FunctionCall {
                name: "SystemException".to_string(),
                args: vec![Expr::String("MemoryAllocationFailure".into())]
                  .into(),
              };
              if tag_pattern.as_ref().is_some_and(|p| {
                crate::functions::list_helpers_ast::matches_pattern_ast(
                  &exception, p,
                )
              }) {
                crate::take_termination();
                Err(InterpreterError::ThrowValue(
                  Box::new(exception.clone()),
                  Some(Box::new(exception)),
                ))
              } else {
                Err(InterpreterError::Terminated(tag))
              }
            }
            other => other,
          };
          match outcome {
            Ok(result) => return Ok(result),
            Err(InterpreterError::ThrowValue(val, thrown_tag)) => {
              let matched = match &tag_pattern {
                // No form: only untagged Throws are caught — a tagged
                // Throw passes through Catch[expr] to the top level
                // (Throw::nocatch), matching wolframscript.
                None => thrown_tag.is_none(),
                // A form only matches a tagged Throw whose tag matches it.
                Some(pattern) => match &thrown_tag {
                  Some(tag) => {
                    crate::functions::list_helpers_ast::matches_pattern_ast(
                      tag, pattern,
                    )
                  }
                  None => false,
                },
              };
              if !matched {
                // Tag doesn't match - re-throw.
                return Err(InterpreterError::ThrowValue(val, thrown_tag));
              }
              // Caught. With a third argument, apply f to value and tag.
              if args.len() == 3 {
                let f = evaluate_expr_to_expr(&args[2])?;
                let tag_expr = thrown_tag.map_or_else(null_expr, |t| *t);
                let application = if let Expr::Identifier(fname) = &f {
                  Expr::FunctionCall {
                    name: fname.clone(),
                    args: vec![*val, tag_expr].into(),
                  }
                } else {
                  Expr::CurriedCall {
                    func: Box::new(f),
                    args: vec![*val, tag_expr],
                  }
                };
                return evaluate_expr_to_expr(&application);
              }
              return Ok(*val);
            }
            Err(e) => return Err(e),
          }
        }
        // Enclose[expr] / Enclose[expr, handler] — evaluate `expr` with a
        // confirmation scope open, and turn any confirmation failure thrown
        // inside it into a result. `Enclose` is HoldFirst, so the body is
        // still unevaluated here.
        if name == "Enclose"
          && (matches!(args.len(), 1 | 2)
            // A tagged one without a confirmation in it is its value.
            || args.len() == 3
              && !crate::functions::confirm_ast::contains_confirmation(
                &args[0],
              ))
        {
          use crate::functions::confirm_ast;
          let outcome =
            confirm_ast::with_enclose_scope(|| evaluate_expr_to_expr(&args[0]));
          let failure = match outcome {
            Ok(value) => return Ok(value),
            Err(InterpreterError::ThrowValue(value, tag))
              if confirm_ast::is_confirmation_throw(&tag) =>
            {
              *value
            }
            Err(e) => return Err(e),
          };
          if args.len() == 1 {
            return Ok(failure);
          }
          let handler = evaluate_expr_to_expr(&args[1])?;
          // A string second argument reads a property off the failure; any
          // other handler is applied to it.
          if let Expr::String(property) = &handler {
            if let Expr::FunctionCall {
              name: fname,
              args: fargs,
            } = &failure
              && fname == "Failure"
              && let Some(value) =
                confirm_ast::failure_property(fargs, property)
            {
              return Ok(value);
            }
            return Ok(failure);
          }
          let application = if let Expr::Identifier(hname) = &handler {
            Expr::FunctionCall {
              name: hname.clone(),
              args: vec![failure].into(),
            }
          } else {
            Expr::CurriedCall {
              func: Box::new(handler),
              args: vec![failure],
            }
          };
          return evaluate_expr_to_expr(&application);
        }

        // The Confirm* family. All of them are HoldAll, so the original call
        // is still available for the `::confirmnotag` report.
        if matches!(
          name.as_str(),
          "Confirm"
            | "ConfirmBy"
            | "ConfirmMatch"
            | "ConfirmAssert"
            | "ConfirmQuiet"
        ) && !args.is_empty()
          && args.len() <= 3
          // ConfirmBy and ConfirmMatch need their test: a lone value is a
          // wrong count.
          && (args.len() >= 2
            || !matches!(name.as_str(), "ConfirmBy" | "ConfirmMatch"))
        {
          use crate::functions::confirm_ast;
          if !confirm_ast::inside_enclose() {
            let held = Expr::FunctionCall {
              name: name.clone(),
              args: args.to_vec().into(),
            };
            return Ok(confirm_ast::no_enclose_failure(name, held));
          }
          // `ConfirmQuiet` only suppresses messages; it never fails.
          if name == "ConfirmQuiet" {
            crate::push_quiet();
            let result = evaluate_expr_to_expr(&args[0]);
            crate::pop_quiet();
            return result;
          }
          let information = if args.len() >= 2 && name == "Confirm" {
            evaluate_expr_to_expr(&args[1])?
          } else if args.len() >= 3 {
            evaluate_expr_to_expr(&args[2])?
          } else {
            null_expr()
          };
          let value = evaluate_expr_to_expr(&args[0])?;
          let failure = match name.as_str() {
            "Confirm" => confirm_ast::is_failure_value(&value)
              .then(|| confirm_ast::confirm_failure(&value, information)),
            "ConfirmBy" => {
              let f = evaluate_expr_to_expr(&args[1])?;
              let applied = if let Expr::Identifier(fname) = &f {
                Expr::FunctionCall {
                  name: fname.clone(),
                  args: vec![value.clone()].into(),
                }
              } else {
                Expr::CurriedCall {
                  func: Box::new(f.clone()),
                  args: vec![value.clone()],
                }
              };
              let verdict = evaluate_expr_to_expr(&applied)?;
              (!matches!(&verdict, Expr::Identifier(s) if s == "True")).then(
                || confirm_ast::confirm_by_failure(&value, &f, information),
              )
            }
            "ConfirmMatch" => {
              let pattern = args[1].clone();
              let matched =
                crate::functions::list_helpers_ast::matches_pattern_ast(
                  &value, &pattern,
                );
              (!matched).then(|| {
                confirm_ast::confirm_match_failure(
                  &value,
                  &pattern,
                  information,
                )
              })
            }
            // ConfirmAssert reports the *held* test alongside its value.
            _ => (!matches!(&value, Expr::Identifier(s) if s == "True")).then(
              || {
                confirm_ast::confirm_assert_failure(
                  &args[0],
                  &value,
                  information,
                )
              },
            ),
          };
          return match failure {
            Some(f) => Err(confirm_ast::throw_failure(f)),
            // An assertion that holds has no value.
            None if name == "ConfirmAssert" => Ok(null_expr()),
            None => Ok(value),
          };
        }

        // Special handling for Abort[] - abort computation
        if name == "Abort" && args.is_empty() {
          // Inside AbortProtect the abort waits until the protected
          // evaluation completes.
          if abort_deferred() {
            ABORT_PENDING.with(|p| p.set(true));
            return Ok(Expr::Identifier("$Aborted".to_string()));
          }
          return Err(InterpreterError::Abort);
        }
        // Quit[] / Exit[] - terminate the process
        if (name == "Quit" || name == "Exit") && args.len() <= 1 {
          #[cfg(not(target_arch = "wasm32"))]
          {
            let code = if args.len() == 1 {
              if let Ok(val) = evaluate_expr_to_expr(&args[0]) {
                crate::functions::math_ast::try_eval_to_f64(&val)
                  .map_or(0, |f| f as i32)
              } else {
                0
              }
            } else {
              0
            };
            std::process::exit(code);
          }
          #[cfg(target_arch = "wasm32")]
          {
            return Err(InterpreterError::Abort);
          }
        }
        // Interrupt[] behaves like Abort[] in batch mode
        if name == "Interrupt" && args.is_empty() {
          return Err(InterpreterError::Abort);
        }
        // Pause[n] - sleep for n seconds (wall clock) and return Null.
        // A negative or non-numeric n emits Pause::numnm and leaves the
        // call unevaluated, matching wolframscript.
        if name == "Pause" && args.len() == 1 {
          let evaluated = evaluate_expr_to_expr(&args[0]).ok();
          let secs = evaluated
            .as_ref()
            .and_then(crate::functions::math_ast::try_eval_to_f64);
          match secs {
            Some(s) if s >= 0.0 => {
              if s > 0.0 {
                // A front end recording the evaluation (a Woxi Studio button
                // action) replays the pause on its own timer instead.
                match crate::record_pause(s) {
                  None => pause_seconds(s)?,
                  Some(true) => {}
                  Some(false) => return Err(InterpreterError::Abort),
                }
              }
              // A pause is where a socket handler gets its turn: it runs on
              // this thread, so it can only fire where evaluation stops to
              // wait. wolframscript behaves the same way.
              crate::functions::socket_ast::pump_socket_events();
              return Ok(null_expr());
            }
            _ => {
              let shown = evaluated.as_ref().unwrap_or(&args[0]);
              let call_str = expr_to_string(&call1("Pause", shown.clone()));
              crate::emit_message(&format!(
                "Pause::numnm: Non-negative machine-sized number expected at position 1 in {call_str}."
              ));
              return Ok(call1("Pause", shown.clone()));
            }
          }
        }
        // AbortProtect[expr] evaluates expr completely, saving an Abort[]
        // raised in it (outside a nested CheckAbort) until the evaluation is
        // done; the abort then continues unless an outer AbortProtect defers
        // it further.
        if name == "AbortProtect" && args.len() == 1 {
          let result = {
            let _guard = AbortHandlerGuard::push(true);
            evaluate_expr_to_expr(&args[0])
          };
          if ABORT_PENDING.with(std::cell::Cell::get) && !abort_deferred() {
            ABORT_PENDING.with(|p| p.set(false));
            return Err(InterpreterError::Abort);
          }
          return result;
        }
        // PreemptProtect[expr]: nothing preempts an evaluation here.
        if name == "PreemptProtect" && args.len() == 1 {
          return evaluate_expr_to_expr(&args[0]);
        }
        // Special handling for CheckAbort[expr, failexpr] and
        // CheckAbort[expr, failexpr, PropagateAborts -> p]: with
        // PropagateAborts -> True the abort continues past CheckAbort after
        // failexpr is evaluated. The default Automatic absorbs an Abort[]
        // like False does (only interactive interrupts propagate then).
        // `None` stands for Automatic: an abort from a TimeConstrained
        // limit propagates, a user `Abort[]` does not.
        let propagate = match args.get(2) {
          None => Some(None),
          Some(Expr::Rule {
            pattern,
            replacement,
          }) if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "PropagateAborts") => {
            match replacement.as_ref() {
              Expr::Identifier(v) if v == "True" => Some(Some(true)),
              Expr::Identifier(v) if v == "False" => Some(Some(false)),
              Expr::Identifier(v) if v == "Automatic" => Some(None),
              _ => None,
            }
          }
          _ => None,
        };
        if name == "CheckAbort"
          && (args.len() == 2 || args.len() == 3)
          && let Some(propagate) = propagate
        {
          let body = {
            let _guard = AbortHandlerGuard::push(false);
            evaluate_expr_to_expr(&args[0])
          };
          match body {
            Ok(result) => return Ok(result),
            Err(InterpreterError::Abort)
              if propagate.unwrap_or_else(|| limit_abort_active(false)) =>
            {
              let limit_abort = limit_abort_active(true);
              evaluate_expr_to_expr(&args[1])?;
              set_limit_abort(limit_abort);
              return Err(InterpreterError::Abort);
            }
            Err(InterpreterError::Abort) => {
              limit_abort_active(true);
              return Err(InterpreterError::TailCall(Box::new(
                args[1].clone(),
              )));
            }
            Err(e) => return Err(e),
          }
        }
        // Special handling for Check[expr, failexpr] and the tag-filtered
        // Check[expr, failexpr, s1::t1, ...] form (tags may also come in
        // lists). With tags, only the listed messages trigger failexpr.
        if name == "Check" && args.len() >= 2 {
          fn collect_message_tags(e: &Expr, out: &mut Vec<String>) {
            match e {
              Expr::FunctionCall { name, args }
                if name == "MessageName" && args.len() == 2 =>
              {
                let sym = expr_to_string(&args[0]);
                let tag = match &args[1] {
                  Expr::String(s) => s.clone(),
                  other => expr_to_string(other),
                };
                out.push(format!("{sym}::{tag}"));
              }
              Expr::List(items) => {
                for item in items {
                  collect_message_tags(item, out);
                }
              }
              _ => {}
            }
          }
          // What names no message leaves the call as it stands.
          fn misnamed(e: &Expr) -> Option<&Expr> {
            match e {
              Expr::FunctionCall { name, .. } if name == "MessageName" => None,
              // (Groups of messages go by the name of one.)
              Expr::String(_) => None,
              Expr::List(items) => items.iter().find_map(misnamed),
              other => Some(other),
            }
          }
          if let Some(group) = args[2..].iter().find(|e| {
            matches!(e, Expr::String(s) if !matches!(
              s.as_str(),
              "Compiler"
                | "CompilerWarnings"
                | "Graphics"
                | "Obsolete"
                | "Packing"
                | "Spelling"
                | "Symbolics"
            ))
          }) {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "Check::mgre: Message group ",
              group,
              " was not resolved to a list of messages of the form \
               symbol::name or symbol::name::language.",
            ));
            return Ok(unevaluated("Check", args));
          }
          if let Some(bad) = args[2..].iter().find_map(misnamed) {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "Message::name: Message name ",
              bad,
              " is not of the form symbol::name or symbol::name::language.",
            ));
            return Ok(unevaluated("Check", args));
          }
          // A message counts as soon as it is generated, even when
          // `General::stop` withholds it from the output — so the counters
          // rather than the captured-message buffer are what is compared.
          // Only a `Quiet` deeper than this `Check` hides one from it.
          let depth = crate::quiet_depth();
          let mut tags: Vec<String> = Vec::new();
          for spec in &args[2..] {
            collect_message_tags(spec, &mut tags);
          }
          let tag_counts_before: Vec<usize> = tags
            .iter()
            .map(|tag| crate::generated_message_count_of(tag, depth))
            .collect();
          let messages_before = crate::generated_message_count(depth);
          let unimplemented_before = crate::unimplemented_call_count();
          match evaluate_expr_to_expr(&args[0]) {
            Ok(result) => {
              let triggered = if args.len() == 2 {
                crate::generated_message_count(depth) > messages_before
                  || crate::unimplemented_call_count() > unimplemented_before
              } else {
                tags.iter().zip(&tag_counts_before).any(|(tag, before)| {
                  crate::generated_message_count_of(tag, depth) > *before
                })
              };
              if triggered {
                return Err(InterpreterError::TailCall(Box::new(
                  args[1].clone(),
                )));
              }
              return Ok(result);
            }
            // `Check` reacts to messages, not to control flow: a `Throw`,
            // `Return`, `Break`, `Continue`, `Goto` or `Abort` raised inside
            // it passes straight through, so `Catch[Check[Throw[1], "F"]]`
            // is `1` and not `"F"`.
            Err(
              signal @ (InterpreterError::ReturnFrom(..)
              | InterpreterError::BreakSignal
              | InterpreterError::ContinueSignal
              | InterpreterError::ThrowValue(_, _)
              | InterpreterError::Abort
              | InterpreterError::Terminated(_)
              | InterpreterError::TailCall(_)
              | InterpreterError::GotoSignal(_)),
            ) => return Err(signal),
            Err(_) => {
              return Err(InterpreterError::TailCall(Box::new(
                args[1].clone(),
              )));
            }
          }
        }
        // Special handling for Association[args]: if any raw arg is
        // structurally non-normalizable (e.g. a List containing a non-Rule
        // item), short-circuit to the unevaluated `Association[args]` form
        // BEFORE evaluating args. wolframscript's `Association` has
        // `HoldAllComplete`, so when normalization can't proceed it keeps
        // the inner Association literals (with their empty `{}`/`<||>`
        // entries) intact rather than collapsing them via standalone
        // evaluation.
        if name == "Association" && !args.is_empty() {
          fn is_normalizable_assoc_arg(e: &Expr) -> bool {
            match e {
              Expr::Rule { .. }
              | Expr::RuleDelayed { .. }
              | Expr::Association(_) => true,
              Expr::FunctionCall { name: n, args: ca }
                if n == "Rule" && ca.len() == 2 =>
              {
                true
              }
              Expr::FunctionCall { name: n, args: ca }
                if n == "RuleDelayed" && ca.len() == 2 =>
              {
                true
              }
              Expr::FunctionCall {
                name: n,
                args: aargs,
              } if n == "Association" => {
                aargs.iter().all(is_normalizable_assoc_arg)
              }
              Expr::List(items) => items.iter().all(is_normalizable_assoc_arg),
              _ => false,
            }
          }
          if !args.iter().all(is_normalizable_assoc_arg) {
            // HoldAllComplete, but Association still evaluates its arguments
            // to see whether they normalize to a valid association structure
            // — e.g. Association[Table[k -> v, ...]] builds from the resulting
            // list of rules. If the evaluated form is a valid structure, build
            // from it; otherwise keep the ORIGINAL held arguments
            // (Association[Range[3]] and Association[x] stay unevaluated).
            let evaluated: Vec<Expr> = args
              .iter()
              .map(crate::evaluator::evaluate_expr_to_expr)
              .collect::<Result<_, _>>()?;
            if evaluated.iter().all(is_normalizable_assoc_arg) {
              return crate::evaluator::evaluate_expr_to_expr(&call(
                "Association",
                evaluated,
              ));
            }
            return Ok(unevaluated(name, args));
          }
        }
        // FunctionInterpolation samples its expression as written, at
        // numbers: `FunctionInterpolation[f[c], {c, 0, 1}]` with
        // `f[c_?NumericQ] := …` interpolates f, where evaluating `f[c]` for
        // a symbolic `c` first would leave nothing to sample.
        if name == "FunctionInterpolation" && args.len() >= 2 {
          let result = with_local_iterators(name, args, || {
            let mut evaluated = vec![args[0].clone()];
            for a in &args[1..] {
              evaluated.push(evaluate_expr_to_expr(a)?);
              if let Some(range) = evaluated.last()
                && !crate::syntax::is_rule_expr(range)
                && !is_numeric_range(range)
              {
                crate::emit_message(&crate::syntax::format_message_slots(
                  "FunctionInterpolation::range: Argument {} is not in the \
                   form of a range specification, {x, xmin, xmax}.",
                  &[a],
                ));
                return Ok(unevaluated(name, args));
              }
            }
            evaluate_function_call_ast(name, &evaluated)
          })?;
          return Ok(result);
        }
        // The numeric searches hold their arguments (HoldAll): the iterator
        // variable is a free symbol while the arguments are evaluated, even
        // when it has a value outside — `th = 0.3; NIntegrate[th^2, {th, 0,
        // 1}]` integrates over `th`, it does not see `0.3`.
        if matches!(
          name.as_str(),
          "NIntegrate"
            | "FindMinimum"
            | "FindMaximum"
            | "FindMinValue"
            | "FindMaxValue"
            | "FindArgMin"
            | "FindArgMax"
        ) && args.len() >= 2
        {
          // The implementations evaluate parts of their arguments again
          // (the start values, the function at each point), so the
          // variables stay free for the whole search.
          let result = with_local_iterators(name, args, || {
            // The search specification is checked before the function is
            // evaluated (against a quiet evaluation of it): a refused one
            // leaves the function as written, its messages unsaid.
            // (The function is evaluated first only when the held one
            // would be refused: its variables may come out of it,
            // `Thread[vars >= 0]`.)
            let mut evaluated: Vec<Expr> = Vec::with_capacity(args.len());
            evaluated.push(args[0].clone());
            for a in &args[1..] {
              evaluated.push(evaluate_expr_to_expr(a)?);
            }
            let refused = |e: &[Expr]| {
              crate::quietly(|| {
                crate::evaluator::dispatch::reject_search_spec(name, e)
              })
              .is_some()
            };
            if name != "NIntegrate" && refused(&evaluated) {
              evaluated[0] =
                crate::quietly(|| evaluate_expr_to_expr(&args[0]))?;
            }
            if name != "NIntegrate"
              && refused(&evaluated)
              && let Some(mut rejected) =
                crate::evaluator::dispatch::reject_search_spec(name, &{
                  let mut written = evaluated.clone();
                  written[0] = args[0].clone();
                  written
                })
            {
              if let Expr::FunctionCall { args: shown, .. } = &mut rejected
                && let Some(first) = shown.first_mut()
              {
                *first = args[0].clone();
              }
              return Ok(rejected);
            }
            evaluated[0] = evaluate_expr_to_expr(&args[0])?;
            let variables =
              crate::evaluator::symbol_values::specified_variables(
                &evaluated[1..],
              );
            evaluated[0] =
              crate::evaluator::symbol_values::with_dependent_values(
                &evaluated[0],
                &variables,
              );
            if name == "NIntegrate" {
              return crate::functions::calculus_ast::with_held_integrand(
                &args[0],
                &evaluated[0],
                || evaluate_function_call_ast(name, &evaluated),
              );
            }
            evaluate_function_call_ast(name, &evaluated)
          })?;
          // Like FindRoot, the Find* optimizers name a variable that has a
          // value by that value in the solution rules
          // (`th = 0.3; FindMinimum[…, {th, 0}]` is `{…, {0.3 -> 1.}}`).
          if name == "NIntegrate"
            && !matches!(&result, Expr::FunctionCall { name: h, .. }
              if h == name)
          {
            return Ok(result);
          }
          // A search that stays unevaluated shows its arguments as written
          // (`FindMinimum[{…, Thread[vars >= 0]}, vars]`), not as evaluated.
          if matches!(&result, Expr::FunctionCall { name: h, .. } if h == name)
          {
            return Ok(Expr::FunctionCall {
              name: name.clone(),
              args: args.clone(),
            });
          }
          let names = local_iterator_names(name, args);
          return Ok(crate::functions::string_ast::map_expr_tree(
            &result,
            &|node: &Expr| match node {
              Expr::Rule {
                pattern,
                replacement,
              } if matches!(pattern.as_ref(),
                Expr::Identifier(v) if names.contains(v)) =>
              {
                let lhs = evaluate_expr_to_expr(pattern).ok()?;
                Some(Expr::Rule {
                  pattern: Box::new(lhs),
                  replacement: replacement.clone(),
                })
              }
              _ => None,
            },
          ));
        }
        // Special handling for Quiet[expr], Quiet[expr, msgs], Quiet[expr, moff, mon]
        if name == "Quiet" {
          if (args.is_empty() || args.len() > 3)
            && let Some(result) =
              dispatch::arg_count::check_arg_count(name, args)
          {
            return result;
          }
          return crate::functions::control_flow_ast::quiet_ast(args);
        }
        // Special handling for Switch - lazy evaluation of branches.
        // `>= 2` (rather than `>= 3`) so an even argument count like
        // `Switch[2, 1]` reaches switch_ast, which reports Switch::argct.
        if name == "Switch" && args.len() >= 2 {
          // `Evaluate[…]` escapes Switch's hold and its result splices, so
          // `Switch[x, Evaluate[pairs /. List -> Sequence]]` supplies the
          // pattern/value arguments computed at call time.
          let unwrapped = args
            .iter()
            .map(unwrap_top_level_evaluate)
            .collect::<Result<Vec<_>, _>>()?;
          return crate::functions::control_flow_ast::switch_ast(
            &splice_top_level_sequences(unwrapped),
          );
        }
        // Special handling for Piecewise - lazy evaluation of branches
        if name == "Piecewise" && !args.is_empty() && args.len() <= 2 {
          return crate::functions::control_flow_ast::piecewise_ast(args);
        }
        // Special handling for TraceScan - traces evaluation of sub-expressions
        if name == "TraceScan" && args.len() >= 2 && args.len() <= 4 {
          return crate::functions::control_flow_ast::trace_scan_ast(args);
        }
        // Special handling for TracePrint - prints the evaluation trace
        if name == "TracePrint" && !args.is_empty() && args.len() <= 2 {
          return crate::functions::control_flow_ast::trace_print_ast(args);
        }
        // Special handling for Table, Do, With - don't evaluate args (body needs iteration/bindings)
        // These functions take unevaluated expressions as first argument
        // (NDSolve and NDSolveValue hold only what they solve: with fewer
        // than 3 arguments they evaluate them, as Wolfram does.)
        if holds_arguments_by_name(name)
          && !(matches!(name.as_str(), "NDSolve" | "NDSolveValue")
            && args.len() < 3)
        {
          // Show/GraphicsRow/GraphicsColumn/GraphicsGrid/PlotGrid/
          // BooleanTable aren't actually HoldAll in Wolfram Language, so a
          // `Sequence @@ list` argument must reduce to `Sequence[…]` before
          // the flatten below can splice it (see `resolve_sequence_apply_args`).
          let resolved: std::borrow::Cow<[Expr]> = if matches!(
            name.as_str(),
            "Show"
              | "GraphicsRow"
              | "GraphicsColumn"
              | "GraphicsGrid"
              | "PlotGrid"
              | "BooleanTable"
          ) {
            crate::evaluator::listable::resolve_sequence_apply_args(args)?
          } else if matches!(name.as_str(), "NDSolve" | "NDSolveValue") {
            std::borrow::Cow::Owned(
              crate::evaluator::listable::resolve_solver_sequence_args(args)?,
            )
          } else {
            std::borrow::Cow::Borrowed(args)
          };
          // Flatten Sequence even in held args (unless SequenceHold)
          let flattened = flatten_sequences(name, &resolved);
          // Honor Evaluate[...] inside HoldAll wrappers like Hold and
          // HoldForm — Evaluate forces evaluation of its argument even
          // through a hold. HoldComplete suppresses it (matching Wolfram).
          // The plotting heads are included so the common
          // `Plot[Table[…] // Evaluate, …]` idiom yields the evaluated
          // list of curves instead of a whole-body expression the
          // samplers can't decompose.
          let args: std::borrow::Cow<[Expr]> = if matches!(
            name.as_str(),
            "Hold"
              | "HoldForm"
              | "Function"
              | "Reap"
              | "Manipulate"
              | "Animate"
              // Table/Do honor a top-level Evaluate[...] body the same way
              // the plotting heads do: the body is evaluated once with the
              // iterator still symbolic (e.g. so `Table[Evaluate[RSolve[…,n]]…,
              // {n,…}]` solves the recurrence once and then substitutes each n)
              // instead of being re-derived per value.
              | "Table"
              | "Do"
              | "Plot"
              | "Plot3D"
              | "ParametricPlot"
              | "ParametricPlot3D"
              | "ContourPlot3D"
              | "RegionPlot3D"
              | "VectorPlot3D"
              | "SphericalPlot3D"
              | "RevolutionPlot3D"
              | "PolarPlot"
              | "DensityPlot"
              | "ContourPlot"
              | "RegionPlot"
              | "StreamPlot"
              | "VectorPlot"
              | "StreamDensityPlot"
              | "VectorDensityPlot"
              | "DiscretePlot"
              | "DiscretePlot3D"
          ) {
            let raw: Vec<Expr> = flattened
              .iter()
              .map(unwrap_top_level_evaluate)
              .collect::<Result<Vec<Expr>, _>>()?;
            // Multi-arg Evaluate yields a Sequence that must splice into
            // the surrounding hold context (e.g. `Hold[Evaluate[1, 2]]`
            // becomes `Hold[1, 2]`).
            std::borrow::Cow::Owned(splice_top_level_sequences(raw))
          } else {
            flattened
          };
          // Pass unevaluated args to the function dispatcher
          return evaluate_function_call_ast(name, &args);
        }
        // Check if name is a variable holding a callable value (Function,
        // FunctionCall like Composition) or an association. Only those two
        // shapes are wanted here, and this runs for every call whose head is
        // a symbol, so the store is asked what it holds before anything is
        // copied out of it — an association can be very large.
        let head_is_association = ENV.with(|e| {
          matches!(
            e.borrow().get(name),
            Some(
              StoredValue::Association(_)
                | StoredValue::ExprVal(Expr::Association(_))
            )
          )
        });
        // A symbol holding an `InterpolatingFunction` (an NDSolve or
        // Interpolation result) is applied straight from the store: copying
        // out its whole data table on every call made sampling it O(points).
        // Only plain numeric arguments take this route, so nothing user-defined
        // can run while the store is borrowed.
        let holds_interpolation = ENV.with(|e| {
          matches!(
            e.borrow().get(name),
            Some(StoredValue::ExprVal(Expr::FunctionCall { name: head, .. }))
              if head == "InterpolatingFunction"
          )
        });
        if holds_interpolation {
          let mut prepared: Vec<Expr> = Vec::with_capacity(args.len());
          for a in args {
            prepared.push(evaluate_expr_to_expr(a)?);
          }
          if (1..=2).contains(&prepared.len())
            && prepared.iter().all(|p| {
              matches!(p, Expr::Integer(_) | Expr::Real(_) | Expr::String(_))
            })
          {
            let applied = ENV.with(|e| {
              match e.borrow().get(name) {
              Some(StoredValue::ExprVal(Expr::FunctionCall {
                name: head,
                args: func_args,
              }))
                if head == "InterpolatingFunction"
                  && ((2..=4).contains(&func_args.len())
                    || crate::functions::ode_ast::periodic_interpolation_base(
                      func_args,
                    )
                    .is_some()) =>
              {
                Some(
                  crate::functions::ode_ast::evaluate_interpolating_function(
                    func_args, &prepared,
                  ),
                )
              }
              _ => None,
            }
            });
            if let Some(result) = applied {
              return result;
            }
          }
        }
        // A built-in symbol that has a value (`Red`, `Dotted`, `Thick`, …)
        // evaluates as a head too, like any symbol with an OwnValue:
        // `Dotted[u, v]` is `Dashing[{0, Small}][u, v]`, so rules written
        // with it on either side keep matching each other.
        if let Some(head_value) =
          named_color_expr(name).or_else(|| style_directive_expr(name))
          && !ENV.with(|e| e.borrow().contains_key(name))
        {
          let mut prepared: Vec<Expr> = Vec::with_capacity(args.len());
          for a in args {
            prepared.push(evaluate_expr_to_expr(a)?);
          }
          return apply_curried_call(&head_value, &prepared);
        }
        let var_val = ENV.with(|e| match e.borrow().get(name) {
          Some(
            value @ StoredValue::ExprVal(
              Expr::Function { .. }
              | Expr::NamedFunction { .. }
              | Expr::FunctionCall { .. }
              | Expr::CurriedCall { .. },
            ),
          ) => Some(value.clone()),
          _ => None,
        });
        if let Some(StoredValue::ExprVal(stored_expr)) = &var_val {
          match stored_expr {
            Expr::Function { .. }
            | Expr::NamedFunction { .. }
            | Expr::FunctionCall { .. }
            | Expr::CurriedCall { .. } => {
              // A stored call is a delayed body to evaluate first — the
              // memoization idiom `tpl := tpl = StringTemplate[…]` yields
              // the template, not the `Set` — and what it yields is what
              // gets applied.
              let head_value = match stored_expr {
                // Finished interpolation data: re-evaluating it would walk
                // every tabulated point on each call (see the CurriedCall
                // case).
                Expr::FunctionCall { name: head, .. }
                  if head == "InterpolatingFunction" =>
                {
                  stored_expr.clone()
                }
                Expr::FunctionCall {
                  name: head,
                  args: head_args,
                } if crate::syntax::is_structured_bspline(head, head_args) => {
                  stored_expr.clone()
                }
                Expr::FunctionCall { .. } | Expr::CurriedCall { .. } => {
                  evaluate_expr_to_expr(&Expr::Identifier(name.clone()))?
                }
                other => other.clone(),
              };
              if let Expr::Identifier(new_head) = &head_value
                && new_head != name
              {
                return Err(InterpreterError::TailCall(Box::new(
                  Expr::FunctionCall {
                    name: new_head.clone(),
                    args: args.to_vec().into(),
                  },
                )));
              }
              // (A delayed `p := Association[…]` yields an association,
              // which is applied as one.)
              if matches!(
                head_value,
                Expr::Function { .. }
                  | Expr::NamedFunction { .. }
                  | Expr::FunctionCall { .. }
                  | Expr::CurriedCall { .. }
                  | Expr::Association(_)
              ) {
                // For Function[{params}, body, attrs] with HoldAll/HoldFirst/
                // HoldRest, suppress argument evaluation so the function body
                // sees the unevaluated forms.
                let hold_attrs = function_hold_attributes(&head_value);
                let mut prepared: Vec<Expr> = Vec::with_capacity(args.len());
                for (i, a) in args.iter().enumerate() {
                  let hold = hold_attrs.0
                    || (hold_attrs.1 && i == 0)
                    || (hold_attrs.2 && i > 0);
                  if hold {
                    prepared.push(a.clone());
                  } else {
                    prepared.push(evaluate_expr_to_expr(a)?);
                  }
                }
                return apply_curried_call(&head_value, &prepared);
              }
            }
            _ => {}
          }
        }
        // Variable holds a symbol name (e.g. t = Flatten) — re-dispatch as that function
        if let Some(resolved_name) = resolve_identifier_to_func_name(name) {
          return Err(InterpreterError::TailCall(Box::new(
            Expr::FunctionCall {
              name: resolved_name,
              args: args.to_vec().into(),
            },
          )));
        }
        // Check if name is a variable holding an association (for nested
        // access: assoc["a", "b"]). A scoping construct binds its locals as
        // ordinary expression values, so `Block[{o = <|…|>}, o["k"]]` has to
        // reach the association through that representation too — it is how
        // WLX hands a component its `$Options`.
        if head_is_association {
          // Evaluate arguments and perform nested access. A `Sequence[…]`
          // among them splices first, the way it does for any other head —
          // `f[k_, rest__] := assoc[k, rest]` reaches here with the
          // sequence still wrapped.
          let evaluated_args: Vec<Expr> = args
            .iter()
            .map(evaluate_expr_to_expr)
            .collect::<Result<_, _>>()?;
          let evaluated_args = crate::evaluator::listable::flatten_sequences(
            name,
            &evaluated_args,
          );
          // A definition written on the symbol takes precedence over the
          // association it holds, the same way it does for a symbol holding
          // anything else (`t = 1; t[x_] := x^2; t[3]` is 9). Objects built
          // out of a symbol keep their fields as definitions and the symbol's
          // own value as the key list; both have to stay reachable.
          if crate::FUNC_DEFS.with(|m| m.borrow().contains_key(name)) {
            let dispatched = evaluate_function_call_ast(name, &evaluated_args)?;
            let untouched = Expr::FunctionCall {
              name: name.clone(),
              args: evaluated_args.to_vec().into(),
            };
            if expr_to_string(&dispatched) != expr_to_string(&untouched) {
              return Ok(dispatched);
            }
          }
          return association_nested_access(name, &evaluated_args);
        }

        // Try early dispatch for held functions
        if let Some(result) = evaluate_expr_to_expr_early_dispatch(name, args)?
        {
          return Ok(result);
        }

        // Evaluate arguments (respecting Hold attributes)
        let shown = crate::shown_message_count();
        let evaluated_args = evaluate_args_with_hold(name, args)?;
        let _dispatched = crate::DispatchedCall::new(name, &evaluated_args);
        // (`DeleteDuplicates` and `Log` do evaluate their argument again.)
        let _settled = (!matches!(name.as_str(), "DeleteDuplicates" | "Log"))
          .then(|| crate::SettledMessages::since(shown, &evaluated_args));
        // Flatten Sequence arguments (unless function has SequenceHold
        // attribute), then dispatch to the function implementation. The
        // arguments are handed over owned when nothing was spliced, so an
        // unevaluated result reuses them instead of copying them.
        let spliced = match flatten_sequences(name, &evaluated_args) {
          std::borrow::Cow::Owned(spliced) => Some(spliced),
          std::borrow::Cow::Borrowed(_) => None,
        };
        match spliced {
          Some(spliced) => evaluate_function_call_ast(name, &spliced),
          None => crate::evaluator::dispatch::evaluate_functions::evaluate_function_call_owned(
            name,
            evaluated_args,
          ),
        }
      })(); // end of closure for stack tracking
      // Capture stack trace before popping, so errors carry context
      if matches!(&result, Err(InterpreterError::EvaluationError(_))) {
        crate::capture_error_trace();
      }
      crate::pop_eval_stack();
      result
    }
    Expr::BinaryOp { op, left, right } => {
      // Short-circuit evaluation for And (&&) and Or (||):
      // Evaluate left side first, and only evaluate right side if needed.
      match op {
        BinaryOperator::And => {
          let left_val = evaluate_expr_to_expr(left)?;
          if matches!(&left_val, Expr::Identifier(s) if s == "False") {
            return Ok(bool_expr(false));
          }
          let right_val = evaluate_expr_to_expr(right)?;
          let has_user_rules =
            crate::FUNC_DEFS.with(|m| m.borrow().contains_key("And"));
          if has_user_rules {
            return evaluate_function_call_ast("And", &[left_val, right_val]);
          }
          return Ok(crate::functions::boolean_ast::and_of_evaluated(&[
            left_val, right_val,
          ]));
        }
        BinaryOperator::Or => {
          let left_val = evaluate_expr_to_expr(left)?;
          if matches!(&left_val, Expr::Identifier(s) if s == "True") {
            return Ok(bool_expr(true));
          }
          let right_val = evaluate_expr_to_expr(right)?;
          let has_user_rules =
            crate::FUNC_DEFS.with(|m| m.borrow().contains_key("Or"));
          if has_user_rules {
            return evaluate_function_call_ast("Or", &[left_val, right_val]);
          }
          return Ok(crate::functions::boolean_ast::or_of_evaluated(&[
            left_val, right_val,
          ]));
        }
        BinaryOperator::StringJoin => {
          // StringJoin is Flat: evaluate the whole `a <> b <> c` chain as one
          // StringJoin so string_join_ast sees every operand at once (correct
          // message positions and a flat result), rather than evaluating each
          // nested BinaryOp separately and emitting premature messages.
          fn gather(e: &Expr, out: &mut Vec<Expr>) {
            if let Expr::BinaryOp {
              op: BinaryOperator::StringJoin,
              left,
              right,
            } = e
            {
              gather(left, out);
              gather(right, out);
            } else {
              out.push(e.clone());
            }
          }
          let mut operands = Vec::new();
          gather(left, &mut operands);
          gather(right, &mut operands);
          let mut evaled = Vec::with_capacity(operands.len());
          for o in &operands {
            evaled.push(evaluate_expr_to_expr(o)?);
          }
          return crate::functions::string_ast::string_join_ast(&evaled);
        }
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide => {
          // A machine-complex number in the infix shape arithmetic builds
          // (`re + im*I`, a zero part included) evaluates to its
          // `Plus[re, Times[im, I]]` form; taking the general path for
          // every element dominated arithmetic on complex arrays.
          if matches!(op, BinaryOperator::Plus | BinaryOperator::Minus)
            && let Some((re, im)) =
              crate::functions::math_ast::signed_machine_complex_shape(expr)
            && !has_user_rules("Plus")
            && !has_user_rules("Times")
          {
            return Ok(crate::functions::math_ast::normalized_machine_complex(
              re, im,
            ));
          }
          return evaluate_flat_chain(*op, left, right);
        }
        _ => {}
      }

      // An operator always consumes its operands, so an `Unevaluated[…]`
      // wrapper comes off here the way it does before any other head's rules
      // run: `Unevaluated[1 + 1] + 3` is 5.
      let left_val = strip_unevaluated(&evaluate_expr_to_expr(left)?);
      let right_val = strip_unevaluated(&evaluate_expr_to_expr(right)?);
      evaluate_binary_op_pair(*op, left_val, right_val)
    }
    Expr::UnaryOp { op, operand } => {
      let val = evaluate_expr_to_expr(operand)?;
      match op {
        UnaryOperator::Minus => {
          // `-x` is `Times[-1, x]`; let user-defined rules on Times apply
          // before the built-in path.
          if let Some(result) =
            expand_arith_shorthand("Minus", std::slice::from_ref(&val))
          {
            return result;
          }
          if is_conditional_expression(&val) {
            return evaluate_function_call_ast(
              "Times",
              &[Expr::Integer(-1), val],
            );
          }
          // `-Sequence[a, b]` is `Times[-1, a, b]`.
          if let Expr::FunctionCall { name, args } = &val
            && name == "Sequence"
          {
            let mut factors = vec![Expr::Integer(-1)];
            factors.extend(args.iter().cloned());
            return evaluate_function_call_ast("Times", &factors);
          }
          // Use times_ast for proper distribution: -(a+b) → -a - b
          crate::functions::math_ast::times_ast(&[Expr::Integer(-1), val])
        }
        UnaryOperator::Not => crate::functions::boolean_ast::not_ast(&[val]),
      }
    }
    Expr::Comparison {
      operands,
      operators,
    } => {
      if operands.len() < 2 || operators.is_empty() {
        return Ok(bool_expr(true));
      }

      // As with the arithmetic operators, a comparison consumes its
      // operands, so `Unevaluated[Symbol] === Symbol` is True. Only the
      // structural comparisons take the wrapper off here: the arithmetic
      // ones compare the *unevaluated* content, which Woxi cannot hand them
      // without evaluating it (see "Unevaluated" in conformance_gaps.md).
      let structural = operators
        .iter()
        .all(|op| matches!(op, ComparisonOp::SameQ | ComparisonOp::UnsameQ));
      let values: Vec<Expr> = operands
        .iter()
        .map(|operand| {
          let value = evaluate_expr_to_expr(operand)?;
          Ok(if structural {
            strip_unevaluated(&value)
          } else {
            value
          })
        })
        .collect::<Result<_, InterpreterError>>()?;

      compare_values(values, operators)
    }
    Expr::CompoundExpr(exprs) => {
      let mut result = null_expr();
      let mut start_index = 0;
      'goto_loop: loop {
        // `start_index` is reassigned on a Goto and only takes effect on the
        // next `'goto_loop` pass, which is exactly the intent.
        #[allow(clippy::mut_range_bound)]
        for i in start_index..exprs.len() {
          // Between statements is the other place a socket handler can run.
          // Costs one relaxed atomic load while no socket is listening.
          crate::functions::socket_ast::pump_socket_events();
          match evaluate_expr_to_expr(&exprs[i]) {
            Ok(val) => {
              // A `Return[val]` produced by Block/Module/While/For
              // short-circuits the remaining statements, the same way the
              // `CompoundExpression[…]` spelling above does.
              if is_literal_return(&val) {
                return Ok(val);
              }
              result = val;
            }
            Err(InterpreterError::GotoSignal(tag)) => {
              if let Some(label_idx) = find_label_index(exprs, &tag) {
                start_index = label_idx + 1;
                continue 'goto_loop;
              }
              return Err(InterpreterError::GotoSignal(tag));
            }
            Err(e) => return Err(e),
          }
        }
        break;
      }
      // Trailing `Sequence[...]` splices into the surrounding context;
      // wolframscript yields `2` for `a; Sequence[1, 2]`. Empty sequences
      // collapse to Null.
      if let Expr::FunctionCall {
        name: n,
        args: seq_args,
      } = &result
        && n == "Sequence"
      {
        result = seq_args.last().cloned().unwrap_or_else(null_expr);
      }
      Ok(result)
    }
    Expr::Association(items) => {
      let mut deduped: Vec<(Expr, Expr)> = Vec::new();
      for (k, v) in items {
        let key = evaluate_expr_to_expr(k)?;
        let val = evaluate_expr_to_expr(v)?;
        if let Some(pos) = deduped.iter().position(|(ek, _)| {
          crate::evaluator::pattern_matching::expr_equal(ek, &key)
        }) {
          deduped[pos].1 = val;
        } else {
          deduped.push((key, val));
        }
      }
      Ok(Expr::Association(deduped))
    }
    Expr::Rule {
      pattern,
      replacement,
    } => {
      let p = evaluate_expr_to_expr(pattern)?;
      let r = evaluate_expr_to_expr(replacement)?;
      Ok(rule_expr(p, r))
    }
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      // RuleDelayed has HoldRest: evaluate the pattern (LHS) but hold the
      // replacement (RHS) so it re-evaluates per match.
      let p = evaluate_expr_to_expr(pattern)?;
      Ok(rule_delayed_expr(p, *replacement.clone()))
    }
    Expr::ReplaceAll { expr: e, rules } => {
      let shown = crate::shown_message_count();
      let evaluated_expr = evaluate_expr_to_expr(e)?;
      let evaluated_rules = evaluate_expr_to_expr(rules)?;
      // Unwrap Dispatch[rules] → use inner rules
      let unwrapped =
        if let Expr::FunctionCall { name, args } = &evaluated_rules {
          if name == "Dispatch" && args.len() == 1 {
            &args[0]
          } else {
            &evaluated_rules
          }
        } else {
          &evaluated_rules
        };
      // Validate rules shape. Wolfram emits ReplaceAll::reps and returns
      // the call unevaluated when the rules slot isn't a Rule/RuleDelayed
      // (or list of such, possibly nested for multi-solution forms).
      // Mirror that here so `eqs /. sol` with `sol` unbound surfaces the
      // same diagnostic instead of silently returning `eqs`.
      let before = crate::shown_message_count();
      if let Some(results) =
        replace_by_each_list("ReplaceAll", &evaluated_expr, unwrapped)
      {
        return results;
      }
      if reject_invalid_replace_rules("ReplaceAll", unwrapped) {
        return Ok(unevaluated(
          "ReplaceAll",
          &[evaluated_expr, evaluated_rules],
        ));
      }
      let result = match crate::functions::expr_form::complex_factor_call(
        "ReplaceAll",
        &[evaluated_expr.clone(), unwrapped.clone()],
      ) {
        Some(result) => result?,
        None => apply_replace_all_ast(&evaluated_expr, unwrapped)?,
      };
      // What the expression has reported is not reported again by the parts
      // that no rule changed, nor what the values of delayed rules have.
      if crate::shown_message_count() > shown {
        let _replaced =
          crate::SettledMessages::since(before, std::slice::from_ref(&result));
        let _settled = crate::SettledMessages::since(
          shown,
          &[evaluated_expr, evaluated_rules.clone()],
        );
        return evaluate_expr_to_expr(&result);
      }
      Err(InterpreterError::TailCall(Box::new(result)))
    }
    Expr::ReplaceRepeated { expr: e, rules } => {
      let shown = crate::shown_message_count();
      let evaluated_expr = evaluate_expr_to_expr(e)?;
      let evaluated_rules = evaluate_expr_to_expr(rules)?;
      let _settled = crate::SettledMessages::since(
        shown,
        std::slice::from_ref(&evaluated_expr),
      );
      // Unwrap Dispatch[rules] → use inner rules
      let unwrapped =
        if let Expr::FunctionCall { name, args } = &evaluated_rules {
          if name == "Dispatch" && args.len() == 1 {
            &args[0]
          } else {
            &evaluated_rules
          }
        } else {
          &evaluated_rules
        };
      // Same `reps` shape-validation as ReplaceAll: emit the matching
      // ReplaceRepeated::reps message and return the call unevaluated
      // when the rules slot isn't a Rule / RuleDelayed (or list of
      // such, possibly nested for multi-solution forms).
      if let Some(results) =
        replace_by_each_list("ReplaceRepeated", &evaluated_expr, unwrapped)
      {
        return results;
      }
      if reject_invalid_replace_rules("ReplaceRepeated", unwrapped) {
        return Ok(unevaluated(
          "ReplaceRepeated",
          &[evaluated_expr, evaluated_rules],
        ));
      }
      match crate::functions::expr_form::complex_factor_call(
        "ReplaceRepeated",
        &[evaluated_expr.clone(), unwrapped.clone()],
      ) {
        Some(result) => result,
        None => apply_replace_repeated_ast(&evaluated_expr, unwrapped),
      }
    }
    // `f /@ x` is `Map[f, x]`: one implementation, so the operator form
    // cannot drift from the bracket form (it evaluates its head too, so
    // `Function[…][2] /@ x` maps the function that call returns).
    Expr::Map { func, list } => evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "Map".to_string(),
      args: vec![(**func).clone(), (**list).clone()].into(),
    }),
    Expr::Apply { func, list } => {
      // Apply does not hold its head, so evaluate it (matching the function
      // form `Apply[f, list]`). This normalizes a compound head such as
      // `f + g` to `Plus[f, g]`, so `(f + g) @@ {1, 2}` yields `(f + g)[1, 2]`
      // rather than mis-associating as `f + g[1, 2]`.
      let evaluated_func = evaluate_expr_to_expr(func)?;
      let evaluated_list = evaluate_expr_to_expr(list)?;
      match crate::functions::expr_form::complex_factor_call(
        "Apply",
        &[evaluated_func.clone(), evaluated_list.clone()],
      ) {
        Some(result) => result,
        None => apply_apply_ast(&evaluated_func, &evaluated_list),
      }
    }
    Expr::MapApply { func, list } => {
      let evaluated_list = evaluate_expr_to_expr(list)?;
      apply_map_apply_ast(func, &evaluated_list)
    }
    // `f @ x` is `f[x]`; the parser already builds that node, and one
    // constructed some other way evaluates as it.
    Expr::PrefixApply { func, arg } => {
      evaluate_expr_to_expr(&match func.as_ref() {
        Expr::Identifier(name) => Expr::FunctionCall {
          name: name.clone(),
          args: vec![(**arg).clone()].into(),
        },
        _ => Expr::CurriedCall {
          func: func.clone(),
          args: vec![(**arg).clone()],
        },
      })
    }
    Expr::Postfix { expr: e, func } => {
      // `expr // f` is `f[expr]`. If `f` is a head with HoldAll/
      // HoldAllComplete (e.g. `Hold`, `FullForm`), pre-evaluating expr
      // would defeat the hold and let side effects fire. Normalize the
      // Postfix chain to a `FunctionCall` and let the regular evaluator
      // apply f's hold attributes — including for chained postfix like
      // `e // OutputForm // MakeBoxes`, where the inner Postfix needs
      // to surface as `OutputForm[e]` (a FunctionCall) before MakeBoxes
      // sees it.
      let func_holds_all = matches!(
        func.as_ref(),
        Expr::Identifier(name)
          if has_hold_attribute(name, Attributes::HoldAll)
            || has_hold_attribute(name, Attributes::HoldAllComplete)
      );
      if func_holds_all && let Expr::Identifier(name) = func.as_ref() {
        // Convert any nested `Postfix(e, f)` to `FunctionCall { name: f,
        // args: [e] }` recursively so the held argument is in normal
        // structural form.
        fn normalize_postfix(e: &Expr) -> Expr {
          if let Expr::Postfix {
            expr: inner_e,
            func: inner_f,
          } = e
            && let Expr::Identifier(inner_name) = inner_f.as_ref()
          {
            Expr::FunctionCall {
              name: inner_name.clone(),
              args: vec![normalize_postfix(inner_e)].into(),
            }
          } else {
            e.clone()
          }
        }
        let arg = normalize_postfix(e);
        return evaluate_expr_to_expr(&Expr::FunctionCall {
          name: name.clone(),
          args: vec![arg].into(),
        });
      }
      let evaluated_expr = evaluate_expr_to_expr(e)?;
      // `expr // f` is `f[expr]`. Like PrefixApply, the head must be
      // evaluated first so a dynamic head like `expr // If[cond, A, B]`
      // reduces before application.
      let evaluated_func = if matches!(func.as_ref(), Expr::FunctionCall { .. })
      {
        evaluate_expr_to_expr(func)?
      } else {
        (**func).clone()
      };
      apply_postfix_ast(&evaluated_expr, &evaluated_func)
    }
    Expr::Part { expr: e, index } => {
      // Set by the `Part[expr, i, …]` call form, whose arguments were
      // evaluated already: evaluating them again would report a failure
      // among them twice (`Part[Sqrt[1, 2], 1]`, `Part[x[[1]], 2]`).
      let args_evaluated = PART_ARGS_EVALUATED.with(|c| c.replace(false));
      // Fast path: `var[[k]]` where `var` is an Identifier bound to a
      // List in ENV and `k` is an Integer literal (or evaluates to one
      // without needing the surrounding Part machinery). Clone only the
      // indexed element instead of the whole stored list.
      //
      // The general path below cleans `eval_part_base` -> `stored.clone()`
      // -> `extract_part_ast` and pays the full O(N) list copy on every
      // invocation. asciiLess in build_summary.wls hits this path on
      // every comparison (`a[[i]]`, `b[[i]]` over ~30 chars × thousands
      // of compares).
      if let Expr::Identifier(var_name) = e.as_ref() {
        let idx_expr = match index.as_ref() {
          Expr::Integer(n) => Some(*n),
          other => match evaluate_expr_to_expr(other) {
            Ok(Expr::Integer(n)) => Some(n),
            _ => None,
          },
        };
        if let Some(i) = idx_expr {
          let elem = ENV.with(|env| -> Option<Expr> {
            let env = env.borrow();
            match env.get(var_name) {
              Some(StoredValue::ExprVal(Expr::List(items))) => {
                let len = items.len() as i128;
                let pos = if i > 0 {
                  if i > len {
                    return None;
                  }
                  (i as usize) - 1
                } else if i < 0 {
                  let p = len + i;
                  if p < 0 {
                    return None;
                  }
                  p as usize
                } else {
                  return None;
                };
                items.get(pos).cloned()
              }
              _ => None,
            }
          });
          if let Some(v) = elem {
            return part_extraction::evaluate_if_part_assigned(var_name, v);
          }
        }
      }

      // Collect the full chain of Part indices (innermost first)
      // e.g. Part[Part[Part[base, i], j], k] -> base, [i, j, k]
      let mut indices_unevaluated = vec![index.as_ref().clone()];
      let mut base_expr = e.as_ref();
      while let Expr::Part {
        expr: inner_e,
        index: inner_idx,
      } = base_expr
      {
        indices_unevaluated.push(inner_idx.as_ref().clone());
        base_expr = inner_e.as_ref();
      }
      indices_unevaluated.reverse(); // now [i, j, k] order (outermost to innermost)

      // Evaluate all indices
      let mut indices = Vec::with_capacity(indices_unevaluated.len());
      for idx in &indices_unevaluated {
        if args_evaluated {
          indices.push(idx.clone());
          continue;
        }
        if let Expr::FunctionCall { name, args } = idx
          && name == "Span"
          && (args.len() == 2 || args.len() == 3)
        {
          let mut evaluated_args = Vec::with_capacity(args.len());
          for arg in args {
            if matches!(arg, Expr::Identifier(s) if s == "All") {
              evaluated_args.push(arg.clone());
            } else {
              evaluated_args.push(evaluate_expr_to_expr(arg)?);
            }
          }
          indices.push(call("Span", evaluated_args));
        } else {
          part_extraction::push_part_index(
            &mut indices,
            evaluate_expr_to_expr(idx)?,
          );
        }
      }

      // Check if any index needs the recursive apply_part_indices path:
      // - `All` always needs it (even alone, to return the expression itself)
      // - `List` / `Span` / `UpTo` in non-last position need it (to map
      //   remaining indices over each extracted element rather than extract
      //   sequentially)
      let needs_mapping = indices.iter().enumerate().any(|(i, idx)| {
        matches!(idx, Expr::Identifier(s) if s == "All")
          || (i + 1 < indices.len()
            && (matches!(idx, Expr::List(_))
              || matches!(idx, Expr::FunctionCall { name, .. } if name == "Span")))
      });

      // Fast path for a chain of integer positions into a variable's stored
      // list — `m[[i]][[j]]` and `m[[i, j]]` alike. `eval_part_base` below
      // clones the whole stored value, so reading one cell of a table cost
      // a copy of the entire table: a Demonstration stepping through a
      // 7x3900 population history spent seconds per frame on those copies.
      // Walking the stored value in place and cloning only the element
      // found makes the read independent of the table's size.
      if let Expr::Identifier(var_name) = base_expr
        && indices.iter().all(|i| matches!(i, Expr::Integer(_)))
      {
        let elem = ENV.with(|env| -> Option<Expr> {
          let env = env.borrow();
          let Some(StoredValue::ExprVal(stored)) = env.get(var_name) else {
            return None;
          };
          let mut current = stored;
          for idx in &indices {
            let Expr::List(items) = current else {
              return None;
            };
            let Expr::Integer(i) = idx else {
              return None;
            };
            let len = items.len() as i128;
            let pos = if *i > 0 && *i <= len {
              (*i as usize) - 1
            } else if *i < 0 && len + *i >= 0 {
              (len + *i) as usize
            } else {
              return None;
            };
            current = &items[pos];
          }
          Some(current.clone())
        });
        if let Some(v) = elem {
          return part_extraction::evaluate_if_part_assigned(var_name, v);
        }
      }

      // Set when a multi-index extraction reaches an atom with indices left
      // over — the spec is deeper than the object (Part::partd), as opposed
      // to an out-of-bounds index (Part::partw, already emitted).
      let mut hit_atom_mid = false;
      // Set when the extraction that failed has already said why (an index
      // out of range, a span that cannot be taken), so Part::partd would be
      // a second, wrong diagnosis.
      let mut failure_reported = false;
      let base_val = if args_evaluated {
        base_expr.clone()
      } else {
        let stored = eval_part_base(base_expr)?;
        // A failure names the parts of a stored list by their present values.
        if matches!(base_expr, Expr::Identifier(_))
          && matches!(&stored, Expr::List(_))
          && !part_extraction::integer_path_exists(&stored, &indices)
        {
          evaluate_expr_to_expr(&stored)?
        } else {
          stored
        }
      };
      // Only the extraction counts as inside this Part: the base and the
      // indices are evaluations of their own, which report their own failed
      // parts (`x[[1]][[2]]` reports `x[[1]]`, as `{1, 2}[[x[[1]]]]` does).
      // The guard also restores the depth on an early or failed return.
      struct PartDepthGuard;
      impl Drop for PartDepthGuard {
        fn drop(&mut self) {
          PART_DEPTH.with(|d| *d.borrow_mut() -= 1);
        }
      }
      PART_DEPTH.with(|d| *d.borrow_mut() += 1);
      let depth_guard = PartDepthGuard;
      // Indices that splice away to nothing (`{1, 2}[[Sequence[]]]`) leave
      // `Part[expr]`, which is the object itself.
      if indices.is_empty() {
        return Ok(base_val);
      }
      // Read off the base's head before the too-deep branch below consumes
      // the value: `base_val` is the whole object, and cloning it a second
      // time just to ask what its head is doubled the cost of every failing
      // Part on a large list.
      let base_holds = head_holds_arguments(&base_val);
      let held_head = |e: &Expr| match e {
        Expr::FunctionCall { name, .. } => Some(name.clone()),
        Expr::Function { .. } | Expr::NamedFunction { .. } => {
          Some("Function".to_string())
        }
        _ => None,
      };
      let base_head = if base_holds {
        held_head(&base_val)
      } else {
        None
      };
      // An index that cannot address any part fails the whole spec before
      // the object is looked at. Returning here also keeps a held base
      // (`Hold[a][[x]]`) from re-evaluating the unevaluated Part below.
      if let Some(bad) = part_extraction::invalid_part_spec(&indices) {
        part_extraction::emit_pkspec1(bad);
        return Ok(indices.into_iter().fold(base_val, |acc, idx| Expr::Part {
          expr: Box::new(acc),
          index: Box::new(idx),
        }));
      }
      if indices.len() > 1
        && let Some(call) =
          part_extraction::sparse_part_missing(&base_val, &indices)
      {
        return Ok(call);
      }
      let mut lifted_piece = false;
      // A piece taken out of a held part of the object (`{Hold[1 + 1]}[[1,
      // 1]]`) leaves the wrapper that kept it unevaluated.
      let mut lifted_from_held = false;
      let result = if needs_mapping {
        // All requires collecting indices and mapping — must clone base.
        // A specification that cannot be taken anywhere in the mapping
        // leaves the whole Part unevaluated, `All` and all: keeping only
        // part of it would ask for a different part once the object is
        // there (`f[[All, 2, 2]]` is not `f[[2, 2]]`).
        part_extraction::take_lifted_from_held();
        let mapped =
          part_extraction::try_apply_part_indices(&base_val, &indices)?;
        if part_extraction::take_lifted_from_held() {
          lifted_from_held = true;
        }
        match mapped {
          Ok(part) => part,
          Err(failure) => {
            hit_atom_mid = failure == part_extraction::PartFailure::TooDeep;
            failure_reported = !hit_atom_mid;
            indices.iter().fold(base_val, |acc, idx| Expr::Part {
              expr: Box::new(acc),
              index: Box::new(idx.clone()),
            })
          }
        }
      } else {
        // Fast path: no All, use original optimized approach
        let mut result = extract_part_ast(&base_val, &indices[0])?;
        // A piece of a symbol that has had a Part assignment may still be
        // unevaluated, and the next index addresses what it evaluates to.
        // (A single index is followed by the evaluation further down.)
        if let Expr::Identifier(var_name) = base_expr
          && indices.len() > 1
        {
          result =
            part_extraction::evaluate_if_part_assigned(var_name, result)?;
        }

        if indices.len() > 1 {
          // Multi-index Part: if extraction returns an unevaluated Part at
          // any level, the spec is deeper than the object — return the full
          // Part expression unevaluated (matching wolframscript Part::partd).
          let mut part_too_deep = false;
          // A first extraction that fails hands back the Part it could not
          // take; one that succeeds on a held piece (`Dynamic[x[[2]]][[1]]`)
          // hands back that piece, which is a Part expression of its own.
          if part_extraction::part_failed(&base_val, &result, &indices[0]) {
            part_too_deep = true;
          }
          for idx in &indices[1..] {
            if part_too_deep {
              break;
            }
            // An atom has no parts — except part 0, its head:
            // `{k}[[1, 0]]` is `Symbol`.
            // A span of one is reported by the extraction (`Part::take`).
            let span_of_atom = part_extraction::is_part_atom(&result)
              && matches!(idx, Expr::FunctionCall { name, .. } if name == "Span");
            if part_extraction::is_part_atom(&result)
              && !span_of_atom
              && !matches!(idx, Expr::Integer(0))
            {
              part_too_deep = true;
              hit_atom_mid = true;
              break;
            }
            // (The rows of a sparse array are lists.)
            let taken = if matches!(idx, Expr::Integer(0))
              && matches!(&result, Expr::FunctionCall { name, .. }
                if name == "SparseArray")
            {
              Expr::Identifier("List".to_string())
            } else {
              extract_part_ast(&result, idx)?
            };
            if part_extraction::part_failed(&result, &taken, idx) {
              part_too_deep = true;
              failure_reported |= span_of_atom;
            } else if head_holds_arguments(&result) {
              lifted_from_held = true;
            }
            result = taken;
          }
          if let Expr::Part { .. } = &result
            && !part_too_deep
          {
            lifted_piece = true;
          }
          if part_too_deep {
            result = base_val;
            for idx in &indices {
              result = Expr::Part {
                expr: Box::new(result),
                index: Box::new(idx.clone()),
              };
            }
          }
        }

        result
      };
      drop(depth_guard);

      // Taking a part out of a held expression lifts it out of the wrapper
      // that was suppressing evaluation, so the extracted piece evaluates:
      // `Hold[1 + 1][[1]]` is 2. Results that keep the holding head (such as
      // `Hold[1 + 1, 2 + 2][[{1, 2}]]`) are unaffected, since evaluating them
      // just re-applies the same hold. A failed extraction comes back as the
      // unevaluated Part itself, which must not be evaluated again: that
      // would retry the same extraction forever.
      //
      // A piece that is itself a `Part` (`Hold[x[[2]]][[1]]`) is such a lift
      // too, unlike a failed extraction, whose `Part` still wraps the held
      // object it could not index.
      let piece_is_part = lifted_piece
        || (base_holds
          && matches!(&result, Expr::Part { .. })
          && base_head.is_some()
          && held_head(get_part_base(&result)) != base_head);
      let result = if piece_is_part
        || (lifted_from_held && !matches!(result, Expr::Part { .. }))
        || (base_holds && !matches!(result, Expr::Part { .. }))
      {
        evaluate_expr_to_expr(&result)?
      } else {
        result
      };

      // A Part assignment stores the expression it rebuilt without evaluating
      // it, so a piece taken out of a symbol that has had one is evaluated
      // here — `a = {sC f[x]}; a[[1,1]] = 1` leaves `Times[1, f[x]]` inside
      // the list, and `a[[1]]` is the `f[x]` it stands for.
      // (No parts at all are evaluated already: `x[[{}]]` is `Symbol[]`.)
      let result = match base_expr {
        Expr::Identifier(var_name)
          if !indices
            .iter()
            .any(|i| matches!(i, Expr::List(items) if items.is_empty())) =>
        {
          part_extraction::evaluate_if_part_assigned(var_name, result)?
        }
        _ => result,
      };

      // Part::partd / Part::pspec1: warn only at the outermost Part level
      let at_outermost = PART_DEPTH.with(|d| *d.borrow() == 0);
      if at_outermost
        && !piece_is_part
        && let Expr::Part { .. } = &result
      {
        // A string part spec on a non-association is never applicable,
        // regardless of the base (wolframscript: Part::pspec1).
        if let Some(Expr::String(s)) =
          indices.iter().find(|i| matches!(i, Expr::String(_)))
        {
          crate::emit_message(&format!(
            "Part::pspec1: Part specification {s} is not applicable."
          ));
          return Ok(result);
        }
        let base = get_part_base(&result);
        // A span of an atom fails with Part::take, raised by the extraction.
        let span_of_atom = matches!(
          indices.first(),
          Some(Expr::FunctionCall { name, .. }) if name == "Span"
        );
        if failure_reported || (span_of_atom && !hit_atom_mid) {
          return Ok(result);
        }
        // An atom has no parts at all. (The infinities are
        // `DirectedInfinity` calls, and the extraction reports their missing
        // parts.)
        if hit_atom_mid || part_extraction::is_part_atom(base) {
          // Lazily: the message quotes the whole object, so rendering it is
          // as expensive as printing the list that was indexed.
          crate::emit_message_with("Part::partd", || {
            // The kernel writes a span in the specification with `;;`.
            fn spans_as_text(e: &Expr) -> Expr {
              match e {
                Expr::Part { expr, index } => Expr::Part {
                  expr: Box::new(match expr.as_ref() {
                    span @ Expr::FunctionCall { name, .. }
                      if name == "Span" =>
                    {
                      Expr::Identifier(format!(
                        "({})",
                        crate::syntax::expr_to_input_form(span)
                      ))
                    }
                    other => spans_as_text(other),
                  }),
                  index: Box::new(match index.as_ref() {
                    span @ Expr::FunctionCall { name, .. }
                      if name == "Span" =>
                    {
                      Expr::Identifier(crate::syntax::expr_to_input_form(span))
                    }
                    other => other.clone(),
                  }),
                },
                other => other.clone(),
              }
            }
            crate::syntax::format_message_with_expr(
              "Part::partd: Part specification ",
              &spans_as_text(&result),
              " is longer than depth of object.",
            )
          });
        }
      }
      Ok(result)
    }
    Expr::Function { body } => {
      // Function has HoldAll, so like any held argument a body that *is*
      // `Evaluate[expr]` is evaluated now: `Evaluate[expr]&` becomes
      // `Function[expr_evaluated]`. A nested `f[Evaluate[expr]]&` stays held
      // — evaluating it here would run `expr` before its slots are filled.
      let new_body = unwrap_top_level_evaluate(body)?;
      Ok(Expr::Function {
        body: Box::new(new_body),
      })
    }
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      // Return named function as-is
      Ok(Expr::NamedFunction {
        params: params.clone(),
        body: body.clone(),
        bracketed: *bracketed,
      })
    }
    Expr::Pattern {
      name,
      head,
      blank_type,
    } => Ok(Expr::Pattern {
      name: name.clone(),
      head: head.clone(),
      blank_type: *blank_type,
    }),
    Expr::PatternOptional {
      name,
      head,
      default,
    } => Ok(Expr::PatternOptional {
      name: name.clone(),
      head: head.clone(),
      // The default value is an argument like any other: `a_:(1 + 1)`.
      default: match default {
        Some(value) => Some(Box::new(evaluate_expr_to_expr(value)?)),
        None => None,
      },
    }),
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => Ok(Expr::PatternTest {
      name: name.clone(),
      head: head.clone(),
      blank_type: *blank_type,
      test: test.clone(),
    }),
    Expr::Raw(s) => {
      // Fallback: parse and evaluate the raw string
      let parsed = string_to_expr(s)?;
      // A shape the parser hands back unparsed comes back as the very same
      // `Raw`; handing that to the trampoline again spins forever. Leave it
      // alone instead — the caller sees the text it gave.
      if matches!(&parsed, Expr::Raw(again) if again == s) {
        return Ok(expr.clone());
      }
      Err(InterpreterError::TailCall(Box::new(parsed)))
    }
    Expr::Image { .. } => Ok(expr.clone()),
    Expr::Graphics { .. } => Ok(expr.clone()),
    Expr::CurriedCall { func, args } => {
      // Evaluate the curried call: f[a][b] -> apply f[a] to args.
      // Honor Function[{params}, body, attrs] hold attributes so that
      // Function[..., HoldAll][1+1] sees its arg unevaluated.
      // An `InterpolatingFunction[…]` head is inert, finished data (its
      // tabulated points are already numbers), so re-evaluating it would
      // only walk every data point again on each call — making sampling an
      // NDSolve result cost O(points) per sample instead of a binary search.
      if let Expr::FunctionCall {
        name,
        args: func_args,
      } = &**func
        && name == "InterpolatingFunction"
        && (2..=5).contains(&func_args.len())
        && matches!(func_args[0], Expr::List(_))
      {
        // Applied straight from the borrowed data: copying the tabulated
        // points just to call it made every sample O(grid size).
        let mut prepared: Vec<Expr> = Vec::with_capacity(args.len());
        for a in args {
          prepared.push(evaluate_expr_to_expr(a)?);
        }
        let prepared =
          crate::evaluator::listable::flatten_sequences("Function", &prepared);
        // A notebook-saved function keeps its grid and values as
        // `CompressedData["…"]`, which only becomes the data once evaluated.
        if func_args.iter().any(holds_compressed_data) {
          let expanded = func_args
            .iter()
            .map(evaluate_expr_to_expr)
            .collect::<Result<Vec<_>, _>>()?;
          return crate::functions::ode_ast::evaluate_interpolating_function(
            &expanded, &prepared,
          );
        }
        return crate::functions::ode_ast::evaluate_interpolating_function(
          func_args, &prepared,
        );
      }
      let evaluated_func = match &**func {
        Expr::FunctionCall { name, .. } if name == "InterpolatingFunction" => {
          (**func).clone()
        }
        Expr::FunctionCall { name, args }
          if crate::syntax::is_structured_bspline(name, args) =>
        {
          (**func).clone()
        }
        _ => evaluate_expr_to_expr(func)?,
      };
      let hold_attrs = function_hold_attributes(&evaluated_func);
      let mut prepared: Vec<Expr> = Vec::with_capacity(args.len());
      for (i, a) in args.iter().enumerate() {
        let hold =
          hold_attrs.0 || (hold_attrs.1 && i == 0) || (hold_attrs.2 && i > 0);
        if hold {
          prepared.push(a.clone());
        } else {
          prepared.push(evaluate_expr_to_expr(a)?);
        }
      }
      // An argument that evaluated to `Sequence[…]` splices into the
      // argument list, exactly as it does for a named head — this is what
      // makes `Function[{a, b}, …][Sequence @@ {1, 2}]` bind both params.
      let prepared =
        crate::evaluator::listable::flatten_sequences("Function", &prepared);
      apply_curried_call(&evaluated_func, &prepared)
    }
  }
}

/// Whether `e` is a `CompressedData[…]` or a short list (a packed array's
/// `{tag, offsets, CompressedData[…]}` wrapper) holding one. Long data lists
/// are never walked, so a plain tabulated function stays cheap to sample.
fn holds_compressed_data(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, .. } => name == "CompressedData",
    Expr::List(items) => {
      items.len() <= 4
        && items.iter().any(|i| {
          matches!(i, Expr::FunctionCall { name, .. } if name == "CompressedData")
        })
    }
    _ => false,
  }
}

/// Evaluate a parsed chain of `+`/`-` or `*`/`/` the way Wolfram reads it:
/// as one flat `Plus` (`Times`) of the operands, each subtrahend negated
/// (divisor inverted) — `a - b + c` is `Plus[a, Times[-1, b], c]` and
/// `a / b * c` is `Times[a, Power[b, -1], c]`. Folding the operands pairwise
/// instead re-sorted and re-collected the growing sum or product at every
/// step, which made a long one quadratic to evaluate. The chain is walked
/// with an explicit stack, so a long one (a word list built as
/// `w1*w2*...*w1400`) spends no `$RecursionLimit` budget either.
fn evaluate_flat_chain(
  root_op: BinaryOperator,
  root_left: &Expr,
  root_right: &Expr,
) -> Result<Expr, InterpreterError> {
  let (head, plain, inverse) = match root_op {
    BinaryOperator::Plus | BinaryOperator::Minus => {
      ("Plus", BinaryOperator::Plus, BinaryOperator::Minus)
    }
    _ => ("Times", BinaryOperator::Times, BinaryOperator::Divide),
  };
  // Operands with whether they are inverted, left to right. The tree is
  // left-deep for a parsed chain, so walk it with an explicit stack rather
  // than recursion.
  let mut operands: Vec<(&Expr, bool)> = Vec::new();
  // The dividend of a quotient that is itself a quotient (`x/y/z`) is
  // `Times[Times[x, y^-1], z^-1]`: its inner product is evaluated on its own
  // first, as in Wolfram, which matters when that two-factor product
  // distributes a sign: `(a + b)/(-2)/c` is `(-a - b)/(2 c)`. Times being
  // Flat, every other grouping evaluates the same flattened.
  // (A purely numeric dividend folds pairwise below, leaf by leaf, and is
  // never grouped: no sign distributes into a number.)
  fn numeric_tree(e: &Expr) -> bool {
    match e {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..) => true,
      Expr::FunctionCall { name, args } => {
        (name == "Rational" || name == "Complex") && args.len() == 2
      }
      Expr::BinaryOp { left, right, .. } => {
        numeric_tree(left) && numeric_tree(right)
      }
      Expr::UnaryOp { operand, .. } => numeric_tree(operand),
      _ => false,
    }
  }
  let quotient_of_quotient = |op: BinaryOperator, left: &Expr| {
    op == BinaryOperator::Divide
      && matches!(
        left,
        Expr::BinaryOp {
          op: BinaryOperator::Divide,
          ..
        }
      )
      && !numeric_tree(left)
  };
  let mut grouped = false;
  // A parsed chain is left-deep, so a sum or product on the right of an
  // operator was bracketed: `7*(Pi/3.3)` is `Times[7, Times[Pi, 3.3^-1]]`,
  // whose inner product Wolfram evaluates first (to a machine number here,
  // which then rounds differently from the flat `7*Pi/3.3`). It is one
  // operand, flattened only after it is evaluated.
  let mut work: Vec<(&Expr, bool, bool)> =
    vec![(root_right, root_op == inverse, true)];
  if quotient_of_quotient(root_op, root_left) {
    operands.push((root_left, false));
    grouped = true;
  } else {
    work.push((root_left, false, false));
  }
  while let Some((e, inverted, bracketed)) = work.pop() {
    match e {
      // An inverted `(a + b)` / `(a b)` stays one operand, inverted whole.
      Expr::BinaryOp { op, left, right }
        if !inverted && !bracketed && (*op == plain || *op == inverse) =>
      {
        work.push((right, *op == inverse, true));
        if quotient_of_quotient(*op, left) {
          // Evaluated as a unit (see above); keeps left-to-right order since
          // `left` would be popped next anyway.
          operands.push((left, false));
          grouped = true;
        } else {
          work.push((left, false, false));
        }
      }
      _ => operands.push((e, inverted)),
    }
  }
  let mut values = Vec::with_capacity(operands.len());
  // Whether a subtracted product was negated already (below): the values no
  // longer follow the tree, so they are not folded along it.
  let mut negated_product = false;
  for (e, inverted) in &operands {
    // A subtracted product is one flat `Times[-1, b, c]`, as `a - b c`
    // parses, so the -1 joins its factors: `x - I/2 (2 I)^n` is
    // `x - I*I^n*2^(-1 + n)`, not the negated `I^(1 + n)*2^(-1 + n)`.
    if *inverted
      && head == "Plus"
      && !numeric_tree(e)
      && let Expr::BinaryOp {
        op: BinaryOperator::Times,
        ..
      } = e
    {
      let mut factors = vec![Expr::Integer(-1)];
      let mut stack = vec![*e];
      let mut leaves = Vec::new();
      while let Some(node) = stack.pop() {
        match node {
          Expr::BinaryOp {
            op: BinaryOperator::Times,
            left,
            right,
          } => {
            stack.push(right);
            stack.push(left);
          }
          other => leaves.push(other),
        }
      }
      for leaf in leaves {
        let value = evaluate_expr_to_expr(leaf)?;
        factors.push(match strip_unevaluated_ref(&value) {
          inner if std::ptr::eq(inner, &raw const value) => value,
          inner => inner.clone(),
        });
      }
      values.push((evaluate_function_call_ast("Times", &factors)?, false));
      negated_product = true;
      continue;
    }
    let value = evaluate_expr_to_expr(e)?;
    // Copy only an `Unevaluated` wrapper's content, not every operand.
    let value = match strip_unevaluated_ref(&value) {
      inner if std::ptr::eq(inner, &raw const value) => value,
      inner => inner.clone(),
    };
    values.push((value, *inverted));
  }
  // A chain of numbers alone is folded pairwise along the tree, as each
  // operator is applied in turn: machine and arbitrary-precision results
  // round per operation (`x/5` divides rather than multiplying by `0.2`).
  let is_number = |e: &Expr| match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => true,
    Expr::FunctionCall { name, args } => {
      (name == "Rational" || name == "Complex") && args.len() == 2
    }
    _ => false,
  };
  // A grouped dividend is the leftmost subtree, so folding the values left
  // to right applies the operators in the same order the tree does.
  if grouped && !negated_product && values.iter().all(|(v, _)| is_number(v)) {
    let mut values = values.into_iter();
    let (mut acc, _) = values.next().expect("chain: no operand");
    for (v, inverted) in values {
      acc = evaluate_binary_op_pair(
        if inverted { inverse } else { plain },
        acc,
        v,
      )?;
    }
    return Ok(acc);
  }
  if !negated_product && values.iter().all(|(v, _)| is_number(v)) {
    return fold_chain_pairwise(
      root_op,
      root_left,
      root_right,
      (plain, inverse),
      values.into_iter().map(|(v, _)| v),
    );
  }
  // An inverted operand is `Times[-1, b]` / `Power[b, -1]`, evaluated with
  // the user's rules for that head (`mytag[3] - mytag[3]`).
  let invert = |v: Expr| {
    if head == "Plus" {
      evaluate_function_call_ast("Times", &[Expr::Integer(-1), v])
    } else {
      evaluate_function_call_ast("Power", &[v, Expr::Integer(-1)])
    }
  };
  let has_sequence = values.iter().any(
    |(v, _)| matches!(v, Expr::FunctionCall { name, .. } if name == "Sequence"),
  );
  if has_sequence {
    // Re-evaluating the call form splices the Sequence operands:
    // `1 - Sequence[3, 4]` is `Plus[1, Times[-1, 3, 4]]`.
    let terms = values
      .into_iter()
      .map(|(v, inverted)| match (inverted, head) {
        (false, _) => v,
        (true, "Plus") => neg(v),
        (true, _) => pow(v, Expr::Integer(-1)),
      })
      .collect();
    return evaluate_expr_to_expr(&call(head, terms));
  }
  let terms = values
    .into_iter()
    .map(|(v, inverted)| if inverted { invert(v) } else { Ok(v) })
    .collect::<Result<Vec<_>, _>>()?;
  // `Unprotect[Plus]; Plus = Q; a + b` is `Q[a, b]`.
  match head_own_value(head) {
    Some(new_head) => evaluate_function_call_ast(&new_head, &terms),
    None => evaluate_function_call_ast(head, &terms),
  }
}

/// Whether numbers in a chain that runs one way contradict each other:
/// `10 < x <= 10` cannot hold, whatever `x` is.
pub(crate) fn chain_is_contradictory(
  values: &[Expr],
  operators: &[ComparisonOp],
) -> bool {
  use ComparisonOp::{Equal, Greater, GreaterEqual, Less, LessEqual};
  let upward = operators
    .iter()
    .all(|o| matches!(o, Less | LessEqual | Equal));
  let downward = operators
    .iter()
    .all(|o| matches!(o, Greater | GreaterEqual | Equal));
  if !upward && !downward {
    return false;
  }
  let numbers: Vec<usize> = (0..values.len())
    .filter(|&i| {
      crate::functions::math_ast::try_eval_to_f64(&values[i]).is_some()
    })
    .collect();
  numbers.windows(2).any(|pair| {
    let between = &operators[pair[0]..pair[1]];
    let operator = if between.iter().all(|o| matches!(o, Equal)) {
      Equal
    } else if between.iter().any(|o| matches!(o, Less | Greater)) {
      if upward { Less } else { Greater }
    } else if upward {
      LessEqual
    } else {
      GreaterEqual
    };
    let ends = Expr::Comparison {
      operands: vec![values[pair[0]].clone(), values[pair[1]].clone()],
      operators: vec![operator],
    };
    pair[1] > pair[0] + 1
      && matches!(evaluate_expr_to_expr(&ends),
        Ok(Expr::Identifier(ref s)) if s == "False")
  })
}

/// Fold the already-evaluated operands of a `+`/`-` or `*`/`/` chain
/// pairwise along the chain's tree, in the order `evaluate_flat_chain`
/// collected them.
fn fold_chain_pairwise(
  root_op: BinaryOperator,
  root_left: &Expr,
  root_right: &Expr,
  (plain, inverse): (BinaryOperator, BinaryOperator),
  mut values: impl Iterator<Item = Expr>,
) -> Result<Expr, InterpreterError> {
  // A right operand is a bracketed unit, already evaluated as one value.
  enum Work<'a> {
    Node(&'a Expr, bool, bool),
    Combine(BinaryOperator),
  }
  let mut work = vec![
    Work::Combine(root_op),
    Work::Node(root_right, root_op == inverse, true),
    Work::Node(root_left, false, false),
  ];
  let mut results: Vec<Expr> = Vec::new();
  while let Some(item) = work.pop() {
    match item {
      Work::Node(Expr::BinaryOp { op, left, right }, false, false)
        if *op == plain || *op == inverse =>
      {
        work.push(Work::Combine(*op));
        work.push(Work::Node(right, *op == inverse, true));
        work.push(Work::Node(left, false, false));
      }
      Work::Node(..) => {
        results.push(values.next().expect("chain: missing operand"));
      }
      Work::Combine(op) => {
        let right = results.pop().expect("chain: missing right operand");
        let left = results.pop().expect("chain: missing left operand");
        results.push(strip_unevaluated(&evaluate_binary_op_pair(
          op, left, right,
        )?));
      }
    }
  }
  Ok(results.pop().expect("chain: missing result"))
}

/// The symbol a built-in arithmetic head has been assigned as its own value
/// (`Unprotect[Plus]; Plus = Q`), which then stands in for it.
fn head_own_value(name: &str) -> Option<String> {
  let new_head = ENV.with(|e| {
    let env = e.borrow();
    match env.get(name) {
      Some(StoredValue::ExprVal(Expr::Identifier(s))) => Some(s.clone()),
      // OwnValues set via `Sym = simple_identifier` are stored as Raw
      // text (the assignment shortcut). Treat a single-identifier
      // textual value the same as a head substitution.
      Some(StoredValue::Raw(s))
        if s.chars().all(|c| c.is_alphanumeric() || c == '$') =>
      {
        Some(s.clone())
      }
      _ => None,
    }
  })?;
  (new_head != name).then_some(new_head)
}

/// [`combine_binary_op_pair`], carrying a machine computation that
/// overflowed on with arbitrary-precision numbers as wolframscript does.
fn evaluate_binary_op_pair(
  op: BinaryOperator,
  left_val: Expr,
  right_val: Expr,
) -> Result<Expr, InterpreterError> {
  let head = match op {
    BinaryOperator::Plus => "Plus",
    BinaryOperator::Minus => "Subtract",
    BinaryOperator::Times => "Times",
    BinaryOperator::Divide => "Divide",
    BinaryOperator::Power => "Power",
    _ => return combine_binary_op_pair(op, left_val, right_val),
  };
  // Machine numbers are small, so keeping the operands costs little.
  let is_machine = |e: &Expr| {
    matches!(e, Expr::Real(_))
      || crate::functions::math_ast::numeric_utils::machine_complex_shape(e)
        .is_some()
  };
  let operands = (is_machine(&left_val) || is_machine(&right_val))
    .then(|| [left_val.clone(), right_val.clone()]);
  let result = combine_binary_op_pair(op, left_val, right_val)?;
  Ok(
    operands
      .and_then(|operands| {
        crate::functions::math_ast::numerical::continue_past_machine_range(
          head, &operands, &result,
        )
      })
      .unwrap_or(result),
  )
}

/// Combine two already-evaluated operands of a `BinaryOp` (`Plus`, `Minus`,
/// `Times`, `Divide`, `Power`, `Alternatives`).
fn combine_binary_op_pair(
  op: BinaryOperator,
  left_val: Expr,
  right_val: Expr,
) -> Result<Expr, InterpreterError> {
  // Splice Sequence operands into the corresponding n-ary operation, e.g.
  // `Sequence[1, 2] + Sequence[3, 4]` -> `Plus[1, 2, 3, 4]` = 10. Map
  // subtraction and division onto Plus/Times (with a negated/reciprocal
  // second operand) so the spliced arguments combine the same way Wolfram
  // does (`Sequence[1, 2] - 3` -> `Plus[1, 2, -3]` = 0). Re-evaluating the
  // function-call form runs `flatten_sequences`, which performs the splice.
  {
    let is_seq = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Sequence");
    if is_seq(&left_val) || is_seq(&right_val) {
      let neg = |e: Expr| neg(e);
      let recip = |e: Expr| pow(e, Expr::Integer(-1));
      let spliced: Option<(&str, Expr, Expr)> = match op {
        BinaryOperator::Plus => {
          Some(("Plus", left_val.clone(), right_val.clone()))
        }
        BinaryOperator::Times => {
          Some(("Times", left_val.clone(), right_val.clone()))
        }
        BinaryOperator::Power => {
          Some(("Power", left_val.clone(), right_val.clone()))
        }
        BinaryOperator::StringJoin => {
          Some(("StringJoin", left_val.clone(), right_val.clone()))
        }
        BinaryOperator::Minus => {
          Some(("Plus", left_val.clone(), neg(right_val.clone())))
        }
        BinaryOperator::Divide => {
          Some(("Times", left_val.clone(), recip(right_val.clone())))
        }
        _ => None,
      };
      if let Some((name, l, r)) = spliced {
        return evaluate_expr_to_expr(&call(name, vec![l, r]));
      }
    }
  }

  // For operators with corresponding function names (Plus, Times, Power, etc.),
  // check if there are user-defined rules (e.g. upvalues from TagSetDelayed).
  // If so, route through evaluate_function_call_ast which checks FUNC_DEFS first.
  let func_name = match op {
    BinaryOperator::Plus => Some("Plus"),
    BinaryOperator::Times => Some("Times"),
    BinaryOperator::Power => Some("Power"),
    BinaryOperator::StringJoin => Some("StringJoin"),
    _ => None,
  };
  if let Some(name) = func_name {
    if has_user_rules(name) {
      return evaluate_function_call_ast(name, &[left_val, right_val]);
    }
    // If the head symbol has an OwnValue (e.g. `Unprotect[Plus]; Plus=Q`),
    // substitute the head and re-evaluate as `Q[a, b]` rather than the
    // built-in plus_ast path. Matches Wolfram: `Plus = Q; a + b` → `Q[a, b]`.
    if let Some(new_head) = head_own_value(name) {
      return evaluate_function_call_ast(&new_head, &[left_val, right_val]);
    }
  }

  if is_conditional_expression(&left_val)
    || is_conditional_expression(&right_val)
  {
    let name = func_name.or(match op {
      BinaryOperator::Minus => Some("Subtract"),
      BinaryOperator::Divide => Some("Divide"),
      _ => None,
    });
    if let Some(name) = name {
      return evaluate_function_call_ast(name, &[left_val, right_val]);
    }
  }

  // Machine-complex arithmetic (`z^3 + c/z^3 - I` in an iteration loop):
  // evaluate directly instead of through the symbolic machinery.
  if let Some(name) = func_name.or(match op {
    BinaryOperator::Minus => Some("Subtract"),
    BinaryOperator::Divide => Some("Divide"),
    _ => None,
  }) && !has_user_rules(name)
    && let Some(result) = crate::functions::math_ast::fast_machine_complex_binop(
      op, &left_val, &right_val,
    )
  {
    return Ok(result);
  }

  // `a - b` / `a / b` expand to Plus/Times/Power; let user-defined rules
  // on those heads apply before the built-in arithmetic below.
  let shorthand_head = match op {
    BinaryOperator::Minus => Some("Subtract"),
    BinaryOperator::Divide => Some("Divide"),
    _ => None,
  };
  if let Some(head) = shorthand_head
    && let Some(result) =
      expand_arith_shorthand(head, &[left_val.clone(), right_val.clone()])
  {
    return result;
  }

  // Check for list threading (arithmetic operations thread over lists)
  let has_list =
    matches!(&left_val, Expr::List(_)) || matches!(&right_val, Expr::List(_));

  // Plus and Times are Flat: an operand that is itself an unevaluated sum
  // (`{a} + {b, c}` after Thread::tdlen) must splice into this one rather
  // than be broadcast as a scalar, so delegate to the n-ary implementations.
  if has_list && let Some(name @ ("Plus" | "Times")) = func_name {
    return evaluate_function_call_ast(name, &[left_val, right_val]);
  }
  if has_list
    && matches!(
      op,
      BinaryOperator::Minus | BinaryOperator::Divide | BinaryOperator::Power
    )
  {
    return thread_binary_op(&left_val, &right_val, op);
  }

  // Try numeric evaluation
  let left_num = expr_to_number(&left_val);
  let right_num = expr_to_number(&right_val);

  match op {
    BinaryOperator::Plus => {
      // Use plus_ast for proper symbolic handling and canonical ordering
      crate::functions::math_ast::plus_ast(&[left_val, right_val])
    }
    BinaryOperator::Minus => {
      // Handle BigInteger arithmetic
      if let Some(result) =
        bigint_binary_op(&left_val, &right_val, |a, b| a - b)
      {
        Ok(result)
      } else if matches!(&left_val, Expr::BigFloat(_, _))
        || matches!(&right_val, Expr::BigFloat(_, _))
      {
        // Arbitrary-precision operands: route through subtract_ast
        // (a + (-1)*b) so precision is tracked, instead of collapsing to
        // an f64 Real. Matches `Subtract[N[Pi,30], 3]`.
        crate::functions::math_ast::subtract_ast(&[left_val, right_val])
      } else if let (Some(l), Some(r)) = (left_num, right_num) {
        if matches!(&left_val, Expr::Real(_))
          || matches!(&right_val, Expr::Real(_))
        {
          let difference = l - r;
          if difference.is_finite() {
            Ok(Expr::Real(difference))
          } else {
            crate::functions::math_ast::subtract_ast(&[left_val, right_val])
          }
        } else {
          Ok(num_to_expr(l - r))
        }
      } else if matches!(&left_val, Expr::Integer(0)) {
        // 0 - x => -x via times_ast for proper distribution
        crate::functions::math_ast::times_ast(&[Expr::Integer(-1), right_val])
      } else if crate::functions::quantity_ast::is_quantity(&left_val).is_some()
        || crate::functions::quantity_ast::is_quantity(&right_val).is_some()
      {
        // Quantity subtraction: delegate to subtract_ast → Plus[a, Times[-1, b]]
        crate::functions::math_ast::subtract_ast(&[left_val, right_val])
      } else {
        // Use subtract_ast for proper distribution of -1 over Plus
        crate::functions::math_ast::subtract_ast(&[left_val, right_val])
      }
    }
    BinaryOperator::Times => {
      // Use times_ast for proper symbolic handling and canonical ordering
      crate::functions::math_ast::times_ast(&[left_val, right_val])
    }
    BinaryOperator::Divide => {
      // Delegate to divide_ast for proper handling of Rational, Real, etc.
      crate::functions::math_ast::divide_ast(&[left_val, right_val])
    }
    BinaryOperator::Power => {
      // Delegate to power_ast for proper handling of Rational, Real, etc.
      crate::functions::math_ast::power_ast(&[left_val, right_val])
    }
    BinaryOperator::And | BinaryOperator::Or => {
      // Handled above with short-circuit evaluation
      unreachable!()
    }
    BinaryOperator::StringJoin => {
      // Route through string_join_ast so that non-string arguments emit
      // the StringJoin::string warning and return unevaluated (matching
      // wolframscript), instead of silently coercing identifiers/integers.
      crate::functions::string_ast::string_join_ast(&[left_val, right_val])
    }
    BinaryOperator::Alternatives => {
      // `a | b | c` (the `|` operator) is a flat Alternatives head in WL:
      // Length[a | b | c] == 3. The parser builds it as a nested BinaryOp
      // chain, so canonicalize the evaluated chain into a flat
      // Alternatives[...] FunctionCall. This makes structural operations
      // (Part, Sort, MemberQ, Append, …) see all operands as siblings,
      // matching wolframscript. Held patterns keep their BinaryOp form and
      // are handled directly by the pattern matcher, which accepts both.
      fn push_alt(e: &Expr, out: &mut Vec<Expr>) {
        match e {
          Expr::FunctionCall { name, args } if name == "Alternatives" => {
            out.extend(args.iter().cloned());
          }
          Expr::BinaryOp {
            op: BinaryOperator::Alternatives,
            left,
            right,
          } => {
            push_alt(left, out);
            push_alt(right, out);
          }
          other => out.push(other.clone()),
        }
      }
      let mut parts = Vec::new();
      push_alt(&left_val, &mut parts);
      push_alt(&right_val, &mut parts);
      Ok(call("Alternatives", parts))
    }
  }
}

/// Inspect a stored Function value for Hold attributes.
/// Returns (hold_all, hold_first, hold_rest).
fn function_hold_attributes(expr: &Expr) -> (bool, bool, bool) {
  let attrs = match expr {
    Expr::FunctionCall { name, args }
      if name == "Function" && args.len() >= 3 =>
    {
      Some(&args[2])
    }
    _ => None,
  };
  let has = |needle: &str| -> bool {
    match attrs {
      Some(Expr::Identifier(s)) => s == needle,
      Some(Expr::List(items)) => items
        .iter()
        .any(|e| matches!(e, Expr::Identifier(s) if s == needle)),
      _ => false,
    }
  };
  (
    has("HoldAll") || has("HoldAllComplete"),
    has("HoldFirst"),
    has("HoldRest"),
  )
}

/// Determines whether a comparison chain should stay as a single node or
/// split into pairwise `&&`. wolframscript's rules:
///   - Homogeneous operators → keep chain.
///   - Presence of any NotEqual/UnsameQ in a mixed chain → split.
///   - Mixing a Less-direction op (`<`, `<=`) with a Greater-direction op
///     (`>`, `>=`) → split (pairwise makes the directionality explicit).
///   - Otherwise (Equal/SameQ mixed with one direction of inequalities,
///     or only Less-direction / only Greater-direction ops) → keep as a
///     single chain.  These print either as `a == b == c` or `Inequality[…]`.
///     Numeric range [lo, hi] of an expression for interval comparison: an
///     `Interval[{a,b}, …]` collapses to its overall min/max, and a scalar number
///     `s` becomes the degenerate range [s, s]. Returns None if any bound is not a
///     finite real (e.g. a symbol).
fn interval_numeric_bounds(expr: &Expr) -> Option<(f64, f64)> {
  use crate::functions::math_ast::try_eval_to_f64_with_infinity as to_f64;
  if let Some(subs) = crate::functions::interval_ast::is_interval(expr) {
    if subs.is_empty() {
      return None;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (l, h) in &subs {
      lo = lo.min(to_f64(l)?);
      hi = hi.max(to_f64(h)?);
    }
    Some((lo, hi))
  } else {
    let v = to_f64(expr)?;
    Some((v, v))
  }
}

/// Whether two numbers an ordering comparison sees as `l` and `r` count as
/// equal: `Less`/`Greater` on a machine real use `Equal`'s tolerance, so
/// `0.14062500000000006 > 0.140625` is `False` (and `>=` is `True`). Exact
/// operands compare exactly.
fn machine_tolerant_equal(left: &Expr, right: &Expr, l: f64, r: f64) -> bool {
  if !(crate::functions::math_ast::numeric_utils::contains_inexact_real(left)
    || crate::functions::math_ast::numeric_utils::contains_inexact_real(right))
  {
    return false;
  }
  // Only operands within a few ULPs can be `Equal`; skip the call otherwise.
  if l == r || (l - r).abs() > l.abs().max(r.abs()) * 2f64.powi(-40) {
    return l == r;
  }
  let pair = [left.clone(), right.clone()];
  matches!(
    crate::functions::boolean_ast::equal_ast(&pair),
    Ok(Expr::Identifier(ref s)) if s == "True"
  )
}

/// Compare two values when at least one is an Interval, following Wolfram:
/// `X < Y` is True when X lies entirely below Y, False when entirely at/above,
/// and indeterminate (None) when the ranges overlap. `==`/`!=` resolve only for
/// disjoint ranges. None lets the caller leave the comparison unevaluated.
fn interval_compare(
  op: ComparisonOp,
  left: &Expr,
  right: &Expr,
) -> Option<bool> {
  use ComparisonOp as C;
  let (xlo, xhi) = interval_numeric_bounds(left)?;
  let (ylo, yhi) = interval_numeric_bounds(right)?;
  let disjoint = xhi < ylo || yhi < xlo;
  match op {
    C::Less => {
      if xhi < ylo {
        Some(true)
      } else if xlo >= yhi {
        Some(false)
      } else {
        None
      }
    }
    C::LessEqual => {
      if xhi <= ylo {
        Some(true)
      } else if xlo > yhi {
        Some(false)
      } else {
        None
      }
    }
    C::Greater => {
      if xlo > yhi {
        Some(true)
      } else if xhi <= ylo {
        Some(false)
      } else {
        None
      }
    }
    C::GreaterEqual => {
      if xlo >= yhi {
        Some(true)
      } else if xhi < ylo {
        Some(false)
      } else {
        None
      }
    }
    // Equal/Unequal resolve only when the ranges cannot overlap; identical
    // intervals are still caught by the structural string-equality fallback.
    C::Equal if disjoint => Some(false),
    C::NotEqual if disjoint => Some(true),
    _ => None,
  }
}

fn all_same_comparison_family(ops: &[ComparisonOp]) -> bool {
  use ComparisonOp as C;
  let mixed = ops.iter().skip(1).any(|op| op != &ops[0]);
  if !mixed {
    return true;
  }
  let mut has_unequal = false;
  let mut has_less = false;
  let mut has_greater = false;
  for op in ops {
    match op {
      C::NotEqual | C::UnsameQ => has_unequal = true,
      C::Less | C::LessEqual => has_less = true,
      C::Greater | C::GreaterEqual => has_greater = true,
      C::Equal | C::SameQ => {}
    }
  }
  if has_unequal {
    return false;
  }
  if has_less && has_greater {
    return false;
  }
  true
}

/// Check if an expression contains free symbols (unbound identifiers).
/// Known constants (True, False, I, Pi, etc.) are NOT free symbols.
pub fn has_free_symbols(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(name) => !matches!(
      name.as_str(),
      "True"
        | "False"
        | "Null"
        | "I"
        | "Pi"
        | "E"
        | "Degree"
        | "Infinity"
        | "ComplexInfinity"
        | "Indeterminate"
        | "Nothing"
    ),
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::String(_)
    | Expr::Constant(_)
    | Expr::Slot(_)
    | Expr::SlotSequence(_) => false,
    Expr::List(items) => items.iter().any(has_free_symbols),
    Expr::BinaryOp { left, right, .. } => {
      has_free_symbols(left) || has_free_symbols(right)
    }
    Expr::UnaryOp { operand, .. } => has_free_symbols(operand),
    // An applied head is symbolic whatever its name: `Null[0]` is as open as
    // `f[0]` (`NDSolveValue` can solve for a function named `Null`), so
    // `Null[0] == 1` stays unevaluated instead of collapsing to False.
    Expr::FunctionCall { .. } => true,
    Expr::Comparison { operands, .. } => operands.iter().any(has_free_symbols),
    Expr::Rule {
      pattern,
      replacement,
    } => has_free_symbols(pattern) || has_free_symbols(replacement),
    Expr::Association(pairs) => pairs
      .iter()
      .any(|(k, v)| has_free_symbols(k) || has_free_symbols(v)),
    // Patterns like a_ / a_Integer / a_. are symbolic — they can match
    // anything, so Unequal[a_, b_] must stay unevaluated (matches Wolfram).
    Expr::Pattern { .. }
    | Expr::PatternOptional { .. }
    | Expr::PatternTest { .. } => true,
    // Compound heads: `Subscript[c, 1][0]` is as symbolic as `f[0]`, so
    // `Subscript[c, 1][0] == 0` must stay unevaluated rather than collapse
    // to False. So is `0[0]`, whose head may be anything.
    Expr::CurriedCall { .. } => true,
    Expr::Part { expr, index } => {
      has_free_symbols(expr) || has_free_symbols(index)
    }
    Expr::CompoundExpr(items) => items.iter().any(has_free_symbols),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => has_free_symbols(pattern) || has_free_symbols(replacement),
    Expr::ReplaceAll { expr, rules }
    | Expr::ReplaceRepeated { expr, rules } => {
      has_free_symbols(expr) || has_free_symbols(rules)
    }
    Expr::Map { func, list }
    | Expr::Apply { func, list }
    | Expr::MapApply { func, list } => {
      has_free_symbols(func) || has_free_symbols(list)
    }
    Expr::PrefixApply { func, arg } => {
      has_free_symbols(func) || has_free_symbols(arg)
    }
    Expr::Postfix { expr, func } => {
      has_free_symbols(expr) || has_free_symbols(func)
    }
    // A pure function is an opaque object, never a number: comparing one
    // against anything else stays unevaluated in Wolfram even when its body
    // is slot-only (`(# &) == 0`).
    Expr::Function { .. } | Expr::NamedFunction { .. } => true,
    _ => false,
  }
}

/// The iterator variables of a numeric search: `{x, …}` specifications
/// after the first argument for `NIntegrate`, and the variable
/// specification (`x`, `{x, x0, …}`, `{{x, x0}, {y, y0}}`, a list of symbols)
/// for `FindRoot` and the `Find*` optimizers.
fn local_iterator_names(name: &str, args: &[Expr]) -> Vec<String> {
  let mut names: Vec<String> = Vec::new();
  let add_spec = |spec: &Expr, names: &mut Vec<String>| match spec {
    // A symbol holding the variable list (`vars = {x, y}; FindMinimum[f,
    // vars]`) names those variables, not itself.
    Expr::Identifier(_)
      if let Ok(Expr::List(ref items)) = evaluate_expr_to_expr(spec) =>
    {
      for item in items {
        match item {
          Expr::Identifier(w) => names.push(w.clone()),
          Expr::List(inner) => {
            if let Some(Expr::Identifier(w)) = inner.first() {
              names.push(w.clone());
            }
          }
          _ => {}
        }
      }
    }
    Expr::Identifier(v) => names.push(v.clone()),
    // `{x, x0, …}`: the variable is the first element (the start `x0` may
    // itself be a symbol with a value); `{{x, x0}, {y, y0}}`: each first.
    Expr::List(items) => match items.first() {
      Some(Expr::Identifier(v)) => names.push(v.clone()),
      _ => {
        for item in items {
          if let Expr::List(inner) = item
            && let Some(Expr::Identifier(v)) = inner.first()
          {
            names.push(v.clone());
          }
        }
      }
    },
    _ => {}
  };
  let is_option =
    |a: &Expr| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  if name == "NIntegrate" {
    for spec in args[1..].iter().take_while(|a| !is_option(a)) {
      if let Expr::List(items) = spec
        && let Some(Expr::Identifier(v)) = items.first()
      {
        names.push(v.clone());
      }
    }
  } else if args.len() > 1 && !is_option(&args[1]) {
    add_spec(&args[1], &mut names);
  }
  names.sort();
  names.dedup();
  names
}

/// Run `f` with the iterator variables of the numeric search `name` free,
/// their values set aside the way `Block` does and restored afterwards.
pub(crate) fn with_local_iterators<T>(
  name: &str,
  args: &[Expr],
  f: impl FnOnce() -> T,
) -> T {
  let saved: Vec<_> = local_iterator_names(name, args)
    .iter()
    .map(|n| crate::evaluator::symbol_values::take_symbol_values(n))
    .collect();
  let result = f();
  for s in saved {
    crate::evaluator::symbol_values::restore_symbol_values(s);
  }
  result
}

/// `AssociateTo[target, rules]` where `target` is not a symbol. A part of a
/// variable (`x[[1]]`) is updated as `x[[1]] = Append[x[[1]], rules]`, and the
/// variable's new value is the result, as in wolframscript. Anything else is
/// reported the way wolframscript reports it: a number is not a variable, an
/// expression with a protected head (a list, an assignment) cannot be
/// written to, and any other expression is not an association.
fn associate_to_non_symbol(
  target: &Expr,
  rules: &Expr,
) -> Result<Expr, InterpreterError> {
  let rules = evaluate_expr_to_expr(rules)?;
  let unevaluated_call =
    || call("AssociateTo", vec![target.clone(), rules.clone()]);
  if let Expr::Part { .. } = target {
    let mut root = target;
    while let Expr::Part { expr, .. } = root {
      root = expr;
    }
    if let Expr::Identifier(_) = root {
      let assigned = evaluate_expr_to_expr(&call(
        "Set",
        vec![
          target.clone(),
          call("Append", vec![target.clone(), rules.clone()]),
        ],
      ))?;
      if matches!(&assigned, Expr::FunctionCall { name, .. } if name == "Set") {
        return Ok(unevaluated_call());
      }
      return evaluate_expr_to_expr(root);
    }
  }
  let show =
    |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output);
  let head = match crate::functions::expr_form::decompose_expr(target) {
    crate::functions::expr_form::ExprForm::Composite { head, .. } => Some(head),
    crate::functions::expr_form::ExprForm::Atom(_) => None,
  };
  match head {
    None => crate::emit_message(&format!(
      "AssociateTo::rvalue: {} is not a variable with a value, so its value \
       cannot be changed.",
      show(target)
    )),
    Some(head) => {
      let protected = matches!(
        crate::evaluator::evaluate_function_call_ast(
          "Attributes",
          &[Expr::Identifier(head.clone())],
        ),
        Ok(Expr::List(ref attrs))
          if attrs.iter().any(|a| matches!(a, Expr::Identifier(n) if n == "Protected"))
      );
      if protected {
        crate::emit_message(&format!(
          "AssociateTo::wrsym: Symbol {head} is Protected."
        ));
      } else {
        crate::emit_message(&format!(
          "AssociateTo::invak: The argument {} is not a valid Association.",
          show(target)
        ));
      }
    }
  }
  Ok(unevaluated_call())
}

thread_local! {
  /// The `Break[…]`/`Continue[…]` call behind the loop signal in flight,
  /// and the value a `Break[val]` gives the loop it leaves.
  static LOOP_SIGNAL: std::cell::RefCell<(Option<Expr>, Option<Expr>)> =
    const { std::cell::RefCell::new((None, None)) };
}

fn set_loop_signal(call: Option<Expr>, value: Option<Expr>) {
  LOOP_SIGNAL.with(|s| *s.borrow_mut() = (call, value));
}

/// The `Break[…]` or `Continue[…]` call that raised the loop signal now
/// reaching the top level, for its `nofwd` message.
pub fn loop_signal_call() -> Option<Expr> {
  LOOP_SIGNAL.with(|s| s.borrow().0.clone())
}

/// The result of a loop that has finished: one left by `Break[val]` gives
/// `val` in place of `Null`.
pub fn loop_result(
  result: Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let value = LOOP_SIGNAL.with(|s| s.borrow_mut().1.take());
  match (&result, value) {
    (Ok(Expr::Identifier(n)), Some(v)) if n == "Null" => Ok(v),
    _ => result,
  }
}

/// The `::nord` message for the first of `values` that has no order.
fn unorderable_message(
  op: crate::syntax::ComparisonOp,
  values: &[Expr],
) -> Option<String> {
  use crate::syntax::{ComparisonOp, MessagePiece};
  let culprit = values
    .iter()
    .find_map(crate::functions::math_ast::unorderable_display)?;
  let head = match op {
    ComparisonOp::Less => "Less",
    ComparisonOp::LessEqual => "LessEqual",
    ComparisonOp::Greater => "Greater",
    _ => "GreaterEqual",
  };
  Some(crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!("{head}::nord: Invalid comparison with ")),
    culprit,
    MessagePiece::Text(" attempted.".to_string()),
  ]))
}

/// Decides a comparison chain whose operands are already evaluated: the
/// operator form `a < b` after evaluating its operands, and `Less[a, b]`
/// and its relatives, whose arguments the evaluator has evaluated before.
#[allow(clippy::ptr_arg)]
pub fn compare_values(
  values: Vec<Expr>,
  operators: &Vec<ComparisonOp>,
) -> Result<Expr, InterpreterError> {
  // Sparse, packed and structured arrays compare as the lists they stand for.
  if let Some(verdict) =
    crate::functions::boolean_ast::array_comparison(&values, operators)?
  {
    return Ok(verdict);
  }
  // Mixed-operator chains (e.g. `a == b != c`, `a < b > c`) split into
  // pairwise `a op1 b && b op2 c && …` per wolframscript. Homogeneous
  // chains stay intact so downstream code can keep the `Comparison`
  // node and decide numerically.
  if operators.len() >= 2 && !all_same_comparison_family(operators) {
    let mut terms: Vec<Expr> = Vec::with_capacity(operators.len());
    for i in 0..operators.len() {
      terms.push(Expr::Comparison {
        operands: vec![values[i].clone(), values[i + 1].clone()],
        operators: vec![operators[i]],
      });
    }
    let and_expr = call("And", terms);
    return evaluate_expr_to_expr(&and_expr);
  }

  // A tagged rule can hang on `Equal` and its relatives as readily as on
  // `Plus`: `obj /: (obj == 1) = 5` makes `obj == 1` evaluate to 5.
  {
    let (head, args) =
      crate::syntax::comparison_head_and_args(&values, operators);
    if arith_rules_may_apply(&head, &args) {
      return evaluate_function_call_ast(&head, &args);
    }
  }

  // For homogeneous monotone chains (all Less, all LessEqual, all
  // Greater, all GreaterEqual) detect contradictions across non-adjacent
  // numeric values. `1 < 3 < x < 2` is False because 3 < ... < 2 cannot
  // hold even though x is symbolic; without this scan the pair (3, x)
  // would short-circuit to an unevaluated form.
  use crate::functions::math_ast::try_eval_to_f64_with_infinity as try_eval_to_f64;
  let monotone_op = operators.first().filter(|_| {
    operators.iter().all(|op| {
      matches!(
        op,
        ComparisonOp::Less
          | ComparisonOp::LessEqual
          | ComparisonOp::Greater
          | ComparisonOp::GreaterEqual
      )
    }) && operators.iter().skip(1).all(|op| op == &operators[0])
  });
  if let Some(op) = monotone_op {
    let nums: Vec<(usize, f64)> = values
      .iter()
      .enumerate()
      .filter_map(|(i, e)| try_eval_to_f64(e).map(|n| (i, n)))
      .collect();
    for w in nums.windows(2) {
      // f64 conversion silently rounds 1-ULP differences above
      // ~2^53 to a tie — `2^60 < 2^60 + 1` would otherwise
      // short-circuit to False. Use the BigInt path when both
      // endpoints are exact integers; let the f64 fallback handle
      // any pair that mixes a non-integer.
      let exact = exact_real_ord(&values[w[0].0], &values[w[1].0]);
      let ok = match (exact, op) {
        (Some(o), ComparisonOp::Less) => {
          matches!(o, std::cmp::Ordering::Less)
        }
        (Some(o), ComparisonOp::LessEqual) => {
          !matches!(o, std::cmp::Ordering::Greater)
        }
        (Some(o), ComparisonOp::Greater) => {
          matches!(o, std::cmp::Ordering::Greater)
        }
        (Some(o), ComparisonOp::GreaterEqual) => {
          !matches!(o, std::cmp::Ordering::Less)
        }
        (None, _) => {
          let (l, r) = (w[0].1, w[1].1);
          let tol_eq =
            || machine_tolerant_equal(&values[w[0].0], &values[w[1].0], l, r);
          match op {
            ComparisonOp::Less => l < r && !tol_eq(),
            ComparisonOp::LessEqual => l <= r || tol_eq(),
            ComparisonOp::Greater => l > r && !tol_eq(),
            ComparisonOp::GreaterEqual => l >= r || tol_eq(),
            _ => true,
          }
        }
        _ => true,
      };
      if !ok {
        // Numbers without an order are reported in each pair up to the
        // one that fails, or three times when that takes the whole chain.
        if let Some(message) = unorderable_message(*op, &values) {
          let count = if w[1].0 == w[0].0 + 1 {
            values[..=w[0].0]
              .windows(2)
              .filter(|pair| {
                pair
                  .iter()
                  .all(crate::functions::predicate_ast::is_numeric_q)
                  && unorderable_message(*op, pair).is_some()
              })
              .count()
          } else {
            3
          };
          for _ in 0..count {
            crate::emit_message(&message);
          }
        }
        return Ok(bool_expr(false));
      }
    }
    // The numeric relations all hold, so a run of numeric operands
    // shrinks to the ends that still bound a symbolic neighbor:
    // `1 < 2 < 3 < a` is `3 < a`, `a < 1 < 2 < 3` is `a < 1` and
    // `a < 1 < 2 < 3 < b` is `a < 1 < 3 < b`.
    // A non-real numeric operand (`1 < 2 < 1 + I`) is left to the
    // `::nord` handling below, which reports the whole chain before
    // its remainder is evaluated (and reported) again.
    let numeric: Vec<bool> = (0..values.len())
      .map(|i| nums.iter().any(|(j, _)| *j == i))
      .collect();
    let has_non_real_number = values.iter().enumerate().any(|(i, e)| {
      !numeric[i] && crate::functions::predicate_ast::is_numeric_q(e)
    });
    if !nums.is_empty() && nums.len() < values.len() && !has_non_real_number {
      let last = values.len() - 1;
      let kept: Vec<Expr> = values
        .iter()
        .enumerate()
        .filter(|(i, _)| {
          let i = *i;
          if !numeric[i] {
            return true;
          }
          let run_start = i == 0 || !numeric[i - 1];
          let run_end = i == last || !numeric[i + 1];
          let leading = (0..=i).all(|k| numeric[k]);
          let trailing = (i..=last).all(|k| numeric[k]);
          if leading {
            run_end
          } else if trailing {
            run_start
          } else {
            run_start || run_end
          }
        })
        .map(|(_, e)| e.clone())
        .collect();
      if kept.len() < values.len() {
        return evaluate_expr_to_expr(&Expr::Comparison {
          operators: vec![*op; kept.len() - 1],
          operands: kept,
        });
      }
    }
  }

  // Relations with intervals that hold are left out at both ends of a
  // chain: `2 <= Interval[{3, 6}] <= 5` is `Interval[{3, 6}] <= 5`.
  if let Some(op) = monotone_op
    && operators.len() >= 2
    && values
      .iter()
      .any(|v| crate::functions::interval_ast::is_interval(v).is_some())
  {
    let verdicts: Vec<Option<bool>> = values
      .windows(2)
      .map(|pair| interval_compare(*op, &pair[0], &pair[1]))
      .collect();
    if verdicts.contains(&Some(false)) {
      return Ok(bool_expr(false));
    }
    let Some(first) = verdicts.iter().position(Option::is_none) else {
      return Ok(bool_expr(true));
    };
    let last = verdicts.iter().rposition(Option::is_none).unwrap_or(first);
    if last - first + 1 < operators.len() {
      return Ok(Expr::Comparison {
        operands: values[first..=last + 1].to_vec(),
        operators: operators[first..=last].to_vec(),
      });
    }
  }

  // Comparisons with complex infinities: the four order relations are
  // invalid — emit `<Head>::nord` and stay unevaluated like
  // wolframscript — and Equal/Unequal between TWO complex infinities
  // is indeterminate (unevaluated, no message). Real-directed
  // infinities (DirectedInfinity[±1]) stay comparable.
  {
    let complex_inf_display = |e: &Expr| -> Option<String> {
      match e {
        Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity" => {
          Some("ComplexInfinity".to_string())
        }
        Expr::FunctionCall { name, args } if name == "DirectedInfinity" => {
          match args.len() {
            0 => Some("ComplexInfinity".to_string()),
            1 => {
              let real = matches!(
                &args[0],
                Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_)
              ) || matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Rational");
              if real {
                None
              } else {
                Some(format!("{} Infinity", expr_to_string(&args[0])))
              }
            }
            _ => None,
          }
        }
        _ => None,
      }
    };
    for i in 0..operators.len() {
      let op = operators[i];
      let display = complex_inf_display(&values[i])
        .or_else(|| complex_inf_display(&values[i + 1]));
      let Some(display) = display else { continue };
      let head = match op {
        ComparisonOp::Less => Some("Less"),
        ComparisonOp::LessEqual => Some("LessEqual"),
        ComparisonOp::Greater => Some("Greater"),
        ComparisonOp::GreaterEqual => Some("GreaterEqual"),
        _ => None,
      };
      if let Some(head) = head {
        crate::emit_message(&format!(
          "{head}::nord: Invalid comparison with {display} attempted."
        ));
        return Ok(Expr::Comparison {
          operands: values,
          operators: operators.clone(),
        });
      }
      let _ = display;
    }

    // Equal/Unequal with infinities (wolframscript-verified):
    // any infinity vs a finite numeric quantity → False / True;
    // two explicit directions compare by direction (Infinity ==
    // DirectedInfinity[I] → False, DirectedInfinity[I] ==
    // DirectedInfinity[I] → True); ComplexInfinity (unknown
    // direction) vs any infinity stays unevaluated.
    for i in 0..operators.len() {
      let op = operators[i];
      if !matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual) {
        continue;
      }
      let verdict = crate::functions::boolean_ast::infinity_equal_verdict(
        &values[i],
        &values[i + 1],
      );
      match verdict {
        None => {}
        Some(Some(eq)) => {
          let result = eq == matches!(op, ComparisonOp::Equal);
          // A false pair settles an Equal chain (and an equal
          // adjacent pair settles an Unequal chain) of any length;
          // a true pair is only decisive for a 2-operand comparison.
          if !result || values.len() == 2 {
            return Ok(bool_expr(result));
          }
        }
        Some(None) => {
          return Ok(Expr::Comparison {
            operands: values,
            operators: operators.clone(),
          });
        }
      }
    }
  }

  // A comparison with something undefined is undefined itself.
  if operators
    .iter()
    .all(|op| !matches!(op, ComparisonOp::SameQ | ComparisonOp::UnsameQ))
    && values.iter().any(crate::functions::math_ast::is_undefined)
  {
    return Ok(crate::helpers::id_expr("Undefined"));
  }

  // UnsameQ with 3+ operands is NOT transitive: it requires ALL pairs
  // to be distinct, not just adjacent ones. Delegate to unsame_q_ast,
  // which implements the correct all-pairs check.
  if operators.len() >= 2
    && operators.iter().all(|op| *op == ComparisonOp::SameQ)
  {
    return crate::functions::boolean_ast::same_q_ast(&values);
  }
  if operators.len() >= 2
    && operators.iter().all(|op| *op == ComparisonOp::UnsameQ)
  {
    return crate::functions::boolean_ast::unsame_q_ast(&values);
  }

  // Unequal (!=) with 3+ operands is also all-pairs, not adjacent
  // pairs. "abc" != "def" != "abc" must return False.
  if operators.len() >= 2
    && operators.iter().all(|op| *op == ComparisonOp::NotEqual)
  {
    let result = crate::functions::boolean_ast::unequal_ast(&values)?;
    // Preserve the chained-comparison form for symbolic results so
    // that 1 != 2 != x prints as `1 != 2 != x`, not Unequal[...].
    if matches!(&result, Expr::FunctionCall { name, .. } if name == "Unequal") {
      return Ok(Expr::Comparison {
        operands: values,
        operators: operators.clone(),
      });
    }
    return Ok(result);
  }

  // A chain of three or more with a number in it that has no order is
  // reported three times over, and loses the ends that are known to hold.
  if let Some(op) = monotone_op
    && let Some(message) = unorderable_message(*op, &values)
  {
    for _ in 0..if operators.len() == 1 { 1 } else { 3 } {
      crate::emit_message(&message);
    }
    let decided = |k: usize| {
      try_eval_to_f64(&values[k]).is_some()
        && try_eval_to_f64(&values[k + 1]).is_some()
    };
    let start = (0..operators.len()).find(|&k| !decided(k)).unwrap_or(0);
    let end = (0..operators.len())
      .rev()
      .find(|&k| !decided(k))
      .unwrap_or(operators.len() - 1);
    return Ok(Expr::Comparison {
      operands: values[start..=end + 1].to_vec(),
      operators: operators[start..=end].to_vec(),
    });
  }

  if operators.len() >= 2 && chain_is_contradictory(&values, operators) {
    return Ok(bool_expr(false));
  }

  // Evaluate comparison chain
  for i in 0..operators.len() {
    let left = &values[i];
    let right = &values[i + 1];
    let op = &operators[i];

    // Ordering a non-real number against another numeric quantity is
    // rejected with ::nord naming the non-real operand. The segments
    // before this one already held, so only the remainder comes back,
    // and wolframscript evaluates that remainder again (reporting it a
    // second time): `1 < 2 < 1 + I` is `2 < 1 + I` with two messages.
    if let Some(head) = match op {
      ComparisonOp::Less => Some("Less"),
      ComparisonOp::LessEqual => Some("LessEqual"),
      ComparisonOp::Greater => Some("Greater"),
      ComparisonOp::GreaterEqual => Some("GreaterEqual"),
      _ => None,
    } && crate::functions::predicate_ast::is_numeric_q(left)
      && crate::functions::predicate_ast::is_numeric_q(right)
      && let Some(culprit) = [left, right]
        .into_iter()
        .find_map(crate::functions::math_ast::unorderable_display)
    {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "{head}::nord: Invalid comparison with "
        )),
        culprit,
        crate::syntax::MessagePiece::Text(" attempted.".to_string()),
      ]));
      let rest = Expr::Comparison {
        operands: values[i..].to_vec(),
        operators: operators[i..].to_vec(),
      };
      return if i == 0 {
        Ok(rest)
      } else {
        evaluate_expr_to_expr(&rest)
      };
    }

    // Numeric quantities that have no numeric value (`Sin[1, 2]`, a call
    // with a wrong count) cannot be ordered: ::nord2 names both operands.
    if let Some(head) = match op {
      ComparisonOp::Less => Some("Less"),
      ComparisonOp::LessEqual => Some("LessEqual"),
      ComparisonOp::Greater => Some("Greater"),
      ComparisonOp::GreaterEqual => Some("GreaterEqual"),
      _ => None,
    } && crate::functions::predicate_ast::is_numeric_q(left)
      && crate::functions::predicate_ast::is_numeric_q(right)
      && [left, right].into_iter().any(|e| {
        crate::functions::math_ast::try_eval_to_f64(e).is_none()
          && !crate::functions::predicate_ast::is_numeric_expr(&crate::quietly(
            || {
              evaluate_expr_to_expr(&call1("N", e.clone()))
                .unwrap_or_else(|_| e.clone())
            },
          ))
      })
    {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "{head}::nord2: Comparison of "
        )),
        crate::syntax::MessagePiece::Expr(left),
        crate::syntax::MessagePiece::Text(" and ".to_string()),
        crate::syntax::MessagePiece::Expr(right),
        crate::syntax::MessagePiece::Text(" is invalid.".to_string()),
      ]));
      return Ok(Expr::Comparison {
        operands: values[i..].to_vec(),
        operators: operators[i..].to_vec(),
      });
    }

    // Nothing is known to equal (or differ from) Indeterminate, not even
    // itself, so the whole chain stays unevaluated instead of being
    // decided structurally.
    if matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual)
      && (matches!(left, Expr::Identifier(s) | Expr::Constant(s)
            if s == "Indeterminate")
        || matches!(right, Expr::Identifier(s) | Expr::Constant(s)
            if s == "Indeterminate"))
    {
      return Ok(Expr::Comparison {
        operands: values,
        operators: operators.clone(),
      });
    }

    // `True`/`False` and `Null` are each only comparable with their own
    // kind. `True == False` is False and `Null == Null` is True, but a
    // Boolean against Null, a number, a string or a list has no value and
    // stays unevaluated — `1 == True` is not False.
    if matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual) {
      let kind = |e: &Expr| match e {
        Expr::Identifier(s) | Expr::Constant(s) => match s.as_str() {
          "True" | "False" => Some(0u8),
          "Null" => Some(1u8),
          _ => None,
        },
        _ => None,
      };
      let (kl, kr) = (kind(left), kind(right));
      if (kl.is_some() || kr.is_some()) && kl != kr {
        // Segments before this one already held, so only the
        // undecidable remainder comes back: `2 > 1 == True` is
        // `1 == True`, not the whole chain.
        return Ok(Expr::Comparison {
          operands: values[i..].to_vec(),
          operators: operators[i..].to_vec(),
        });
      }
    }

    // Interval comparisons: Interval[{a,b}] < Interval[{c,d}], a scalar
    // counting as the degenerate interval {s,s}. A determinable result is
    // used directly; an indeterminate (overlapping) one falls through to
    // the normal logic, which leaves the comparison unevaluated.
    if (crate::functions::interval_ast::is_interval(left).is_some()
      || crate::functions::interval_ast::is_interval(right).is_some())
      && let Some(b) = interval_compare(*op, left, right)
    {
      if !b {
        return Ok(bool_expr(false));
      }
      continue;
    }

    // Ordering comparisons on DateObject / TimeObject: compare by absolute
    // time (dates) or seconds-since-midnight (times of day). Both operands
    // must be the same kind. A determinable result is used; anything else
    // falls through to the normal (unevaluated) handling.
    if matches!(
      op,
      ComparisonOp::Less
        | ComparisonOp::LessEqual
        | ComparisonOp::Greater
        | ComparisonOp::GreaterEqual
    ) && let (Some((lv, lk)), Some((rv, rk))) = (
      crate::functions::datetime_ast::datetime_order_key(left),
      crate::functions::datetime_ast::datetime_order_key(right),
    ) && lk == rk
    {
      let ok = match op {
        ComparisonOp::Less => lv < rv,
        ComparisonOp::LessEqual => lv <= rv,
        ComparisonOp::Greater => lv > rv,
        ComparisonOp::GreaterEqual => lv >= rv,
        _ => true,
      };
      if !ok {
        return Ok(bool_expr(false));
      }
      continue;
    }

    // Enharmonic MusicPitch equality (WL 15): two `MusicPitch` objects
    // compare equal by their sounding MIDI pitch, so `MusicPitch["C#"]`
    // equals `MusicPitch["Db"]`. Only `Equal` has this rule — Wolfram
    // leaves `!=` on distinct pitch objects unevaluated.
    if matches!(op, ComparisonOp::Equal)
      && matches!(left, Expr::FunctionCall { name, .. } if name == "MusicPitch")
      && matches!(right, Expr::FunctionCall { name, .. } if name == "MusicPitch")
      && let (Some(lm), Some(rm)) = (
        crate::functions::music_ast::music_pitch_midi(left),
        crate::functions::music_ast::music_pitch_midi(right),
      )
    {
      if lm != rm {
        return Ok(bool_expr(false));
      }
      continue;
    }

    // Any other (in)equality touching a MusicPitch stays unevaluated
    // (after the structurally-identical collapse below), matching
    // Wolfram: `MusicPitch["C#"] != MusicPitch["Db"]` and
    // `MusicPitch["C"] == 5` both echo back.
    if matches!(op, ComparisonOp::Equal | ComparisonOp::NotEqual)
      && (matches!(left, Expr::FunctionCall { name, .. } if name == "MusicPitch")
        || matches!(right, Expr::FunctionCall { name, .. } if name == "MusicPitch"))
    {
      if expr_to_string(left) == expr_to_string(right) {
        if matches!(op, ComparisonOp::NotEqual) {
          return Ok(bool_expr(false));
        }
        continue;
      }
      return Ok(Expr::Comparison {
        operands: values,
        operators: operators.clone(),
      });
    }

    // Identical up to the display form and the identity of whatever it
    // summarizes (a Graph's `Graph[<v>, <e>]`, nested images).
    let is_graph = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Graph");
    let identical = |a: &Expr, b: &Expr| {
      expr_to_string(a) + &crate::syntax::graphics_identity_suffix(a)
        == expr_to_string(b) + &crate::syntax::graphics_identity_suffix(b)
    };
    let result = match op {
      ComparisonOp::SameQ => {
        crate::functions::boolean_ast::same_q_pair(left, right)
      }
      ComparisonOp::Equal => {
        // `expr_to_string` reports every `Image[…]` as the same
        // `-Image-` display placeholder, so the string-identity
        // fallback further below would treat any two images as
        // Equal regardless of their pixel data — compare the
        // actual raster content instead.
        if matches!(left, Expr::Image { .. } | Expr::Graphics { .. })
          || matches!(right, Expr::Image { .. } | Expr::Graphics { .. })
        {
          crate::evaluator::pattern_matching::expr_equal(left, right)
        } else if let Some(ord) = exact_integer_ord(left, right) {
          matches!(ord, std::cmp::Ordering::Equal)
        } else if let (Some(_), Some(_)) =
          (try_eval_to_f64(left), try_eval_to_f64(right))
        {
          // Numbers: the tolerance rules (machine guard bits, low
          // BigFloat precision, exact radicals that round apart) live
          // in `Equal`'s single implementation.
          let pair = [left.clone(), right.clone()];
          match crate::functions::boolean_ast::equal_ast(&pair)? {
            Expr::Identifier(ref verdict) => verdict == "True",
            // Exact numbers that agree but are not proven equal.
            _ => {
              return Ok(Expr::Comparison {
                operands: values,
                operators: operators.clone(),
              });
            }
          }
        } else if let Some(equal) =
          crate::functions::boolean_ast::complex_constants_equal(&[
            left.clone(),
            right.clone(),
          ])
        {
          equal
        } else if identical(left, right) {
          true
        } else if is_graph(left) && is_graph(right) {
          // Two graphs are equal only when they are the same graph.
          false
        } else if let Some(ord) =
          crate::functions::quantity_ast::try_quantity_compare(left, right)
        {
          ord == std::cmp::Ordering::Equal
        } else if let Some(mismatch) =
          crate::functions::quantity_ast::quantity_comparison_mismatch(
            left, right,
          )
        {
          // `Quantity[3, "Days"] == Pi`: dimensions that cannot match
          // leave the comparison unevaluated, with a message.
          crate::functions::quantity_ast::emit_quantity_mismatch_message(
            &mismatch, left, right,
          );
          return Ok(Expr::Comparison {
            operands: values,
            operators: operators.clone(),
          });
        } else if crate::functions::boolean_ast::all_components_equal(
          left, right,
        ) {
          // Same head and arity with every leaf determinably equal,
          // e.g. `RGBColor[0., 0., 1.] == RGBColor[0, 0, 1]`.
          true
        } else if let Some(equal) =
          crate::functions::boolean_ast::lists_elementwise_equal(left, right)?
        {
          // Equal-length lists decide element by element.
          equal
        } else if crate::functions::boolean_ast::structurally_unequal(
          left, right,
        ) {
          // A structural shape mismatch (different list lengths, or a
          // `List` lined up against a `Rule`) decides `Equal` no
          // matter what free symbol is nested inside — e.g.
          // `{{x -> 1}} == {{}}` is `False` even though `x` is
          // unbound.
          false
        } else if has_free_symbols(left)
          || has_free_symbols(right)
          || crate::functions::boolean_ast::equality_undecidable(left, right)
        {
          // Symbolic, or shapes that cannot decide it (`{1, 2} == 0`):
          // return unevaluated
          return Ok(Expr::Comparison {
            operands: values,
            operators: operators.clone(),
          });
        } else {
          false
        }
      }
      ComparisonOp::UnsameQ => {
        !crate::functions::boolean_ast::same_q_pair(left, right)
      }
      ComparisonOp::NotEqual => {
        if matches!(left, Expr::Image { .. } | Expr::Graphics { .. })
          || matches!(right, Expr::Image { .. } | Expr::Graphics { .. })
        {
          !crate::evaluator::pattern_matching::expr_equal(left, right)
        } else if let Some(ord) = exact_integer_ord(left, right) {
          !matches!(ord, std::cmp::Ordering::Equal)
        } else if let (Some(_), Some(_)) =
          (try_eval_to_f64(left), try_eval_to_f64(right))
        {
          // Same tolerance as `Equal` (`0.1 + 0.2 != 0.3` is False), so
          // defer to its single implementation instead of comparing bits.
          let pair = [left.clone(), right.clone()];
          match crate::functions::boolean_ast::equal_ast(&pair)? {
            Expr::Identifier(ref verdict) => verdict != "True",
            _ => {
              return Ok(Expr::Comparison {
                operands: values,
                operators: operators.clone(),
              });
            }
          }
        } else if let Some(equal) =
          crate::functions::boolean_ast::complex_constants_equal(&[
            left.clone(),
            right.clone(),
          ])
        {
          !equal
        } else if identical(left, right) {
          false
        } else if is_graph(left) && is_graph(right) {
          true
        } else if let Some(ord) =
          crate::functions::quantity_ast::try_quantity_compare(left, right)
        {
          ord != std::cmp::Ordering::Equal
        } else if let Some(mismatch) =
          crate::functions::quantity_ast::quantity_comparison_mismatch(
            left, right,
          )
        {
          // `Quantity[3, "Days"] != Pi`: dimensions that cannot match
          // leave the comparison unevaluated, with a message.
          crate::functions::quantity_ast::emit_quantity_mismatch_message(
            &mismatch, left, right,
          );
          return Ok(Expr::Comparison {
            operands: values,
            operators: operators.clone(),
          });
        } else if crate::functions::boolean_ast::all_components_equal(
          left, right,
        ) {
          // Determinably equal component-wise → `!=` is False.
          false
        } else if let Some(equal) =
          crate::functions::boolean_ast::lists_elementwise_equal(left, right)?
        {
          !equal
        } else if crate::functions::boolean_ast::structurally_unequal(
          left, right,
        ) {
          // A structural shape mismatch decides `!=` regardless of any
          // free symbol nested inside, mirroring the `Equal` rule above.
          true
        } else if has_free_symbols(left)
          || has_free_symbols(right)
          || crate::functions::boolean_ast::equality_undecidable(left, right)
        {
          // Symbolic, or shapes that cannot decide it (`{1, 2} != 0`):
          // return unevaluated
          return Ok(Expr::Comparison {
            operands: values,
            operators: operators.clone(),
          });
        } else {
          true
        }
      }
      ComparisonOp::Less => {
        if let Some(ord) = exact_real_ord(left, right) {
          matches!(ord, std::cmp::Ordering::Less)
        } else if let (Some(l), Some(r)) =
          (try_eval_to_f64(left), try_eval_to_f64(right))
        {
          let tol_eq =
            |l: f64, r: f64| machine_tolerant_equal(left, right, l, r);
          l < r && !tol_eq(l, r)
        } else if let Some(ord) =
          crate::functions::quantity_ast::try_quantity_compare(left, right)
        {
          ord == std::cmp::Ordering::Less
        } else {
          // Return unevaluated comparison
          return Ok(Expr::Comparison {
            operands: values,
            operators: operators.clone(),
          });
        }
      }
      ComparisonOp::LessEqual => {
        if let Some(ord) = exact_real_ord(left, right) {
          !matches!(ord, std::cmp::Ordering::Greater)
        } else if let (Some(l), Some(r)) =
          (try_eval_to_f64(left), try_eval_to_f64(right))
        {
          let tol_eq =
            |l: f64, r: f64| machine_tolerant_equal(left, right, l, r);
          l <= r || tol_eq(l, r)
        } else if let Some(ord) =
          crate::functions::quantity_ast::try_quantity_compare(left, right)
        {
          ord != std::cmp::Ordering::Greater
        } else {
          return Ok(Expr::Comparison {
            operands: values,
            operators: operators.clone(),
          });
        }
      }
      ComparisonOp::Greater => {
        if let Some(ord) = exact_real_ord(left, right) {
          matches!(ord, std::cmp::Ordering::Greater)
        } else if let (Some(l), Some(r)) =
          (try_eval_to_f64(left), try_eval_to_f64(right))
        {
          let tol_eq =
            |l: f64, r: f64| machine_tolerant_equal(left, right, l, r);
          l > r && !tol_eq(l, r)
        } else if let Some(ord) =
          crate::functions::quantity_ast::try_quantity_compare(left, right)
        {
          ord == std::cmp::Ordering::Greater
        } else {
          return Ok(Expr::Comparison {
            operands: values,
            operators: operators.clone(),
          });
        }
      }
      ComparisonOp::GreaterEqual => {
        if let Some(ord) = exact_real_ord(left, right) {
          !matches!(ord, std::cmp::Ordering::Less)
        } else if let (Some(l), Some(r)) =
          (try_eval_to_f64(left), try_eval_to_f64(right))
        {
          let tol_eq =
            |l: f64, r: f64| machine_tolerant_equal(left, right, l, r);
          l >= r || tol_eq(l, r)
        } else if let Some(ord) =
          crate::functions::quantity_ast::try_quantity_compare(left, right)
        {
          ord != std::cmp::Ordering::Less
        } else {
          return Ok(Expr::Comparison {
            operands: values,
            operators: operators.clone(),
          });
        }
      }
    };

    if !result {
      return Ok(bool_expr(false));
    }
  }
  Ok(bool_expr(true))
}

/// `{x, xmin, xmax}` with a symbol and two real numbers.
fn is_numeric_range(e: &Expr) -> bool {
  matches!(e, Expr::List(range)
  if matches!(&range[..], [Expr::Identifier(_), low, high]
    if [low, high].iter().all(|b| {
      crate::functions::math_ast::try_eval_to_f64(b).is_some()
    })))
}
