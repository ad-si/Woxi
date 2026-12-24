pub use super::collation::{
  wolfram_string_cmp, wolfram_string_order, wolfram_symbol_cmp,
};
use super::utilities::*;
use super::*;

/// Wolfram canonical ordering for expressions.
/// For strings: case-insensitive first, then lowercase before uppercase for ties.
/// For numbers: numeric comparison.
/// Mixed: numbers before strings.
/// Extract (real, imaginary) parts from a numeric expression for sorting.
/// Returns None for non-numeric expressions.
/// Whether `e` mentions the imaginary unit `I` or a `Complex[…]` literal
/// anywhere. Checked structurally, as rendering the expression to a string
/// for this made machine complex arithmetic (`Dot` of complex matrices
/// calls `expr_to_complex_parts` per element) dominated by formatting.
pub(crate) fn mentions_imaginary_unit(e: &Expr) -> bool {
  match e {
    Expr::Identifier(n) | Expr::Constant(n) => n == "I",
    Expr::FunctionCall { name, .. } if name == "Complex" => true,
    Expr::Integer(_) | Expr::Real(_) | Expr::BigFloat(..) => false,
    Expr::List(items) | Expr::FunctionCall { args: items, .. } => {
      items.iter().any(mentions_imaginary_unit)
    }
    Expr::BinaryOp { left, right, .. } => {
      mentions_imaginary_unit(left) || mentions_imaginary_unit(right)
    }
    Expr::UnaryOp { operand, .. } => mentions_imaginary_unit(operand),
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .any(mentions_imaginary_unit),
  }
}

pub fn expr_to_complex_parts(e: &Expr) -> Option<(f64, f64)> {
  use crate::functions::math_ast::try_eval_to_f64;
  use crate::functions::math_ast::try_eval_to_f64_with_infinity;
  // Pure real number (including Infinity/-Infinity)
  if let Some(v) = try_eval_to_f64_with_infinity(e) {
    return Some((v, 0.0));
  }
  // Every complex form below involves the imaginary unit (or an explicit
  // `Complex[…]`).
  if !mentions_imaginary_unit(e) {
    return None;
  }
  match e {
    // Pure imaginary: n*I (BinaryOp form)
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if matches!(right.as_ref(), Expr::Identifier(name) if name == "I")
        && let Some(im) = try_eval_to_f64(left)
      {
        return Some((0.0, im));
      }
      if matches!(left.as_ref(), Expr::Identifier(name) if name == "I")
        && let Some(im) = try_eval_to_f64(right)
      {
        return Some((0.0, im));
      }
      None
    }
    // a + b*I (BinaryOp form)
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      if let Some(re) = try_eval_to_f64(left)
        && let Some((_, im)) = expr_to_complex_parts(right)
      {
        return Some((re, im));
      }
      None
    }
    // a - b*I (BinaryOp form)
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      if let Some(re) = try_eval_to_f64(left)
        && let Some((_, im)) = expr_to_complex_parts(right)
      {
        return Some((re, -im));
      }
      None
    }
    // Plus[…]: the parts of the terms add up, in either order (`I - Pi` is
    // Plus[I, Times[-1, Pi]]).
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      args.iter().try_fold((0.0, 0.0), |(re, im), term| {
        let (r, i) = match try_eval_to_f64(term) {
          Some(r) => (r, 0.0),
          None => expr_to_complex_parts(term)?,
        };
        Some((re + r, im + i))
      })
    }
    // FunctionCall Times[…, I, …] — one I among real factors, of which
    // there may be more than one: `-I Sqrt[3]` is Times[-1, I, Sqrt[3]].
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      let mut imaginary_units = 0;
      let mut coefficient = 1.0;
      for arg in args {
        if matches!(arg, Expr::Identifier(n) | Expr::Constant(n) if n == "I") {
          imaginary_units += 1;
        } else {
          coefficient *= try_eval_to_f64(arg)?;
        }
      }
      if imaginary_units == 1 {
        return Some((0.0, coefficient));
      }
      None
    }
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      if let (Some(re), Some(im)) =
        (try_eval_to_f64(&args[0]), try_eval_to_f64(&args[1]))
      {
        return Some((re, im));
      }
      None
    }
    // Just I
    Expr::Identifier(name) if name == "I" => Some((0.0, 1.0)),
    // Negated: -I, -(a+bI)
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      if let Some((re, im)) = expr_to_complex_parts(operand) {
        return Some((-re, -im));
      }
      None
    }
    _ => None,
  }
}

/// Check if an expression is Infinity or -Infinity (DirectedInfinity).
/// In Wolfram's canonical ordering, these sort after all finite numbers.
fn is_infinity_expr(e: &Expr) -> Option<i8> {
  let symbol = |e: &Expr, wanted: &str| matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == wanted);
  if symbol(e, "Infinity") {
    return Some(1);
  }
  // ComplexInfinity < -Infinity < Infinity, as wolframscript sorts them.
  if symbol(e, "ComplexInfinity") {
    return Some(-2);
  }
  let negated_infinity = match e {
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Minus,
      operand,
    } => symbol(operand, "Infinity"),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      matches!(left.as_ref(), Expr::Integer(-1)) && symbol(right, "Infinity")
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      matches!(&args[0], Expr::Integer(-1)) && symbol(&args[1], "Infinity")
    }
    Expr::FunctionCall { name, args }
      if name == "DirectedInfinity" && args.len() == 1 =>
    {
      matches!(&args[0], Expr::Integer(-1))
    }
    _ => false,
  };
  negated_infinity.then_some(-1)
}

/// Exact ordering for real exact numbers (`Integer`, `BigInteger`, and
/// `Rational[…]` with integer parts), via BigInt cross-multiplication. Used
/// ahead of the f64 comparison in `canonical_cmp`, which collapses magnitudes
/// beyond ~1.8e308 to ±inf and reports distinct values as equal — breaking
/// Sort/MaximalBy on very large BigIntegers (e.g. Egyptian-fraction
/// denominators). Returns None unless both arguments are exact real numbers,
/// so Reals, complex values, and symbolic terms fall through unchanged.
pub(crate) fn exact_real_cmp(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  fn as_ratio(e: &Expr) -> Option<(BigInt, BigInt)> {
    match e {
      Expr::Integer(n) => Some((BigInt::from(*n), BigInt::from(1))),
      Expr::BigInteger(n) => Some((n.clone(), BigInt::from(1))),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        let n = crate::functions::math_ast::expr_to_bigint(&args[0])?;
        let d = crate::functions::math_ast::expr_to_bigint(&args[1])?;
        match d.sign() {
          Sign::NoSign => None,
          Sign::Minus => Some((-n, -d)),
          Sign::Plus => Some((n, d)),
        }
      }
      _ => None,
    }
  }
  let (an, ad) = as_ratio(a)?;
  let (bn, bd) = as_ratio(b)?;
  // a/ad vs b/bd  ⇔  an*bd vs bn*ad  (both denominators positive).
  Some((an * &bd).cmp(&(bn * &ad)))
}

/// `#n` / `##n` as the `Slot[n]` / `SlotSequence[n]` compound they are, so
/// the comparators order them by head like any other call:
/// `Sort[{#, a, f[x]}]` = `{a, f[x], #1}`.
pub(crate) fn slot_as_call(e: &Expr) -> Option<Expr> {
  match e {
    Expr::Slot(n) => Some(call("Slot", vec![Expr::Integer(*n as i128)])),
    Expr::SlotSequence(n) => {
      Some(call("SlotSequence", vec![Expr::Integer(*n as i128)]))
    }
    // `a[[i, j]]` orders as the call `Part[a, i, j]` (after `f[a]`).
    Expr::Part { .. } => {
      let mut indices = Vec::new();
      let mut inner = e;
      while let Expr::Part { expr, index } = inner {
        indices.push(index.as_ref().clone());
        inner = expr;
      }
      indices.push(inner.clone());
      indices.reverse();
      Some(call("Part", indices))
    }
    // A pattern orders as its full form: `x_Integer` is
    // `Pattern[x, Blank[Integer]]`, `_` is `Blank[]`.
    Expr::Pattern {
      name,
      head,
      blank_type,
    } => {
      let blank = call(
        match blank_type {
          2 => "BlankSequence",
          3 => "BlankNullSequence",
          _ => "Blank",
        },
        head.iter().map(|h| Expr::Identifier(h.clone())).collect(),
      );
      Some(if name.is_empty() {
        blank
      } else {
        call("Pattern", vec![Expr::Identifier(name.clone()), blank])
      })
    }
    _ => None,
  }
}

/// `a -> b` and `a :> b` order as the `Rule`/`RuleDelayed` calls they are,
/// and `a == b`, `a < b <= c` as their `Equal`/`Inequality` calls.
pub(crate) fn rule_as_call(e: &Expr) -> Option<Expr> {
  match e {
    Expr::Comparison {
      operands,
      operators,
    } => {
      let (head, args) =
        crate::syntax::comparison_head_and_args(operands, operators);
      Some(call(&head, args))
    }
    Expr::Rule {
      pattern,
      replacement,
    } => Some(call(
      "Rule",
      vec![pattern.as_ref().clone(), replacement.as_ref().clone()],
    )),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some(call(
      "RuleDelayed",
      vec![pattern.as_ref().clone(), replacement.as_ref().clone()],
    )),
    // `!a` is `Not[a]`, and the logical operators are their calls, so they
    // sort by head like any other compound expression.
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => Some(call("Not", vec![operand.as_ref().clone()])),
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::And | crate::syntax::BinaryOperator::Or,
      ..
    } => match crate::functions::expr_form::decompose_expr(e) {
      crate::functions::expr_form::ExprForm::Composite { head, children } => {
        Some(call(&head, children))
      }
      crate::functions::expr_form::ExprForm::Atom(_) => None,
    },
    _ => None,
  }
}

/// `canonical_cmp` of two expressions that none of its special cases
/// concern: machine integers, symbols without built-in meaning, and calls
/// of such symbols. A number precedes a symbol, which precedes a call;
/// symbols order by name, and calls by head, then argument count, then
/// argument by argument. `None` for every other pair.
///
/// The general comparison reaches the same answers only after probing each
/// operand for every special form it knows (and rendering symbols to
/// compare them), which made ordering the factors and terms of a large
/// expression in undefined functions — `g[a, b]*g[c, d] + …` — crawl.
fn plain_canonical_cmp(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  use crate::functions::math_ast::canonical_polynomial::is_plain_symbol;
  use std::cmp::Ordering;
  // 0: machine integer, 1: plain symbol, 2: call of a plain symbol.
  let class = |e: &Expr| match e {
    Expr::Integer(_) => Some(0u8),
    Expr::Identifier(name) if is_plain_symbol(name) => Some(1),
    Expr::FunctionCall { name, .. } if is_plain_symbol(name) => Some(2),
    _ => None,
  };
  let (ca, cb) = (class(a)?, class(b)?);
  if ca != cb {
    return Some(ca.cmp(&cb));
  }
  Some(match (a, b) {
    (Expr::Integer(x), Expr::Integer(y)) => x.cmp(y),
    (Expr::Identifier(x), Expr::Identifier(y)) => wolfram_symbol_cmp(x, y),
    (
      Expr::FunctionCall { name: na, args: aa },
      Expr::FunctionCall { name: nb, args: ab },
    ) => wolfram_symbol_cmp(na, nb)
      .then_with(|| aa.len().cmp(&ab.len()))
      .then_with(|| {
        aa.iter()
          .zip(ab.iter())
          .map(|(x, y)| canonical_cmp(x, y))
          .find(|o| o.is_ne())
          .unwrap_or(Ordering::Equal)
      }),
    _ => return None,
  })
}

/// Stable sort of `v` by `cmp`, the way `slice::sort_by` sorts, except that
/// it never panics when `cmp` is not a total order.
///
/// The canonical order is a heuristic model of Wolfram's, and for some
/// families of expressions (e.g. nested radical sums such as
/// `Sqrt[(5 - Sqrt[5])/2]` against sums of its products) it is not yet
/// transitive. `slice::sort_by` detects such inconsistencies and panics,
/// which would abort the whole evaluation; this merge sort just yields
/// some ordering instead. For a consistent `cmp` the result is identical
/// to `slice::sort_by`'s, since a stable sort's output is unique.
pub fn stable_sort_by<T, F>(v: &mut [T], mut cmp: F)
where
  F: FnMut(&T, &T) -> std::cmp::Ordering,
{
  let n = v.len();
  if n < 2 {
    return;
  }
  let mut src: Vec<usize> = (0..n).collect();
  let mut dst: Vec<usize> = vec![0; n];
  // Bottom-up merge sort of the indices. Taking from the right run only when
  // it is strictly less keeps equal elements in their original order.
  let mut width = 1;
  while width < n {
    let mut start = 0;
    while start < n {
      let mid = (start + width).min(n);
      let end = (start + 2 * width).min(n);
      let (mut l, mut r) = (start, mid);
      for slot in &mut dst[start..end] {
        let take_right = l >= mid
          || (r < end
            && cmp(&v[src[r]], &v[src[l]]) == std::cmp::Ordering::Less);
        if take_right {
          *slot = src[r];
          r += 1;
        } else {
          *slot = src[l];
          l += 1;
        }
      }
      start = end;
    }
    std::mem::swap(&mut src, &mut dst);
    width *= 2;
  }
  // Move the elements into place: position `k` receives the old `v[src[k]]`.
  for i in 0..n {
    if src[i] == usize::MAX {
      continue;
    }
    let mut cur = i;
    loop {
      let from = src[cur];
      src[cur] = usize::MAX;
      if from == i {
        break;
      }
      v.swap(cur, from);
      cur = from;
    }
  }
}

/// Sort `v` by `cmp` exactly as `slice::sort_by` does, but without
/// panicking when `cmp` is not a total order.
///
/// Up to 20 elements `slice::sort_by` runs an insertion sort, which never
/// panics; the same one here gives the same order even for an intransitive
/// `cmp` (the order the canonical-order conformance tests were matched
/// against). Longer slices, where `slice::sort_by` may detect an
/// inconsistency and panic, go through [`stable_sort_by`].
pub fn sort_by_tolerant<T, F>(v: &mut [T], mut cmp: F)
where
  F: FnMut(&T, &T) -> std::cmp::Ordering,
{
  if v.len() > 20 {
    return stable_sort_by(v, cmp);
  }
  for i in 1..v.len() {
    let mut j = i;
    while j > 0 && cmp(&v[i], &v[j - 1]) == std::cmp::Ordering::Less {
      j -= 1;
    }
    v[j..=i].rotate_right(1);
  }
}

/// Whether `e` is an atomic object that sorts right after the numbers
/// (a graph, an explicit sparse array): `{1, Graph[…], "s", a, f[x]}`.
fn sorts_after_numbers(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } if name == "Graph" => {
      args.len() >= 2
        && matches!(&args[0], Expr::List(_))
        && matches!(&args[1], Expr::List(_))
    }
    Expr::FunctionCall { name, args } if name == "SparseArray" => {
      args.len() == 4
        && matches!(&args[0], Expr::Identifier(a) if a == "Automatic")
    }
    _ => false,
  }
}

/// The order of a graph or sparse array against an expression that is
/// none: after the finite numbers, before everything else (infinities
/// still come last). `None` when neither or both are such objects, which
/// keep the general order among themselves.
fn atomic_object_order(a: &Expr, b: &Expr) -> Option<std::cmp::Ordering> {
  let finite_number = |e: &Expr| {
    crate::functions::predicate_ast::is_numeric_expr(e)
      && is_infinity_expr(e).is_none()
  };
  match (sorts_after_numbers(a), sorts_after_numbers(b)) {
    (true, false) => Some(if finite_number(b) {
      std::cmp::Ordering::Greater
    } else {
      std::cmp::Ordering::Less
    }),
    (false, true) => Some(if finite_number(a) {
      std::cmp::Ordering::Less
    } else {
      std::cmp::Ordering::Greater
    }),
    _ => None,
  }
}

pub fn canonical_cmp(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  if let Some(order) = atomic_object_order(a, b) {
    return order;
  }
  // Pure functions of slots order by their bodies.
  if let (Expr::Function { body: ba }, Expr::Function { body: bb }) = (a, b) {
    return canonical_cmp(ba, bb);
  }
  #[cfg(test)]
  let general_only = plain_order_tests::GENERAL_ONLY.get();
  #[cfg(not(test))]
  let general_only = false;
  if !general_only && let Some(order) = plain_canonical_cmp(a, b) {
    return order;
  }
  if matches!(a, Expr::Association(_)) || matches!(b, Expr::Association(_)) {
    return compare_exprs(a, b).cmp(&0).reverse();
  }
  let (sa, sb) = (slot_as_call(a), slot_as_call(b));
  if sa.is_some() || sb.is_some() {
    return canonical_cmp(sa.as_ref().unwrap_or(a), sb.as_ref().unwrap_or(b));
  }
  let (ra, rb) = (rule_as_call(a), rule_as_call(b));
  if ra.is_some() || rb.is_some() {
    return canonical_cmp(ra.as_ref().unwrap_or(a), rb.as_ref().unwrap_or(b));
  }
  // Two compatible Quantities sort by their physical value (converted to a
  // common unit): Sort[{3 m, 100 cm, 2 m}] -> {100 cm, 2 m, 3 m}. A tie in
  // value falls through to the structural comparison below.
  if let Some(ord) = crate::functions::quantity_ast::try_quantity_compare(a, b)
    && ord != std::cmp::Ordering::Equal
  {
    return ord;
  }

  // Handle Infinity/-Infinity separately: they sort after all numbers, and
  // against anything else as the `DirectedInfinity[…]` call they are (after
  // symbols and `z^2`, before `f[x]`).
  // (A `DirectedInfinity[…]` call already is that call.)
  let directed_call = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedInfinity");
  let a_inf = is_infinity_expr(a).filter(|_| !directed_call(a));
  let b_inf = is_infinity_expr(b).filter(|_| !directed_call(b));
  let as_call = |dir: i8| match dir {
    -2 => call("DirectedInfinity", vec![]),
    d => call("DirectedInfinity", vec![Expr::Integer(d as i128)]),
  };
  let is_number = |e: &Expr| {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::FunctionCall { name, args }
        if (name == "Rational" || name == "Complex") && args.len() == 2)
  };
  match (a_inf, b_inf) {
    (Some(ai), Some(bi)) => {
      // Both infinity: ComplexInfinity < -Infinity < Infinity
      return ai.cmp(&bi);
    }
    (Some(_), None) if is_number(b) => return std::cmp::Ordering::Greater,
    (None, Some(_)) if is_number(a) => return std::cmp::Ordering::Less,
    (Some(ai), None) => return canonical_cmp(&as_call(ai), b),
    (None, Some(bi)) => return canonical_cmp(a, &as_call(bi)),
    (None, None) => {}
  }

  // Exact comparison for large integers/rationals before falling back to the
  // f64 path (which loses precision and collapses values beyond f64 range).
  if let Some(ord) = exact_real_cmp(a, b) {
    return ord;
  }

  // Only NUMBER LITERALS compare numerically; symbolic constants (Pi, E,
  // Degree, GoldenRatio) and numeric composites (2*Pi, Sqrt[2]) sort
  // structurally after all numbers, per Wolfram canonical order
  // (Sort[{E, 3}] = {3, E}, Sort[{Sqrt[2], 7}] = {7, Sqrt[2]}).
  let is_number_literal = |e: &Expr| -> bool {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
    ) || matches!(e, Expr::FunctionCall { name, args } if name == "Rational" && args.len() == 2)
      || crate::functions::predicate_ast::is_complex_number(e)
  };
  let a_num = if is_number_literal(a) {
    expr_to_complex_parts(a)
  } else {
    None
  };
  let b_num = if is_number_literal(b) {
    expr_to_complex_parts(b)
  } else {
    None
  };

  match (a_num, b_num) {
    (Some((a_re, a_im)), Some((b_re, b_im))) => {
      // Compare real parts, then imaginary magnitude and sign.
      match if a_re == b_re {
        std::cmp::Ordering::Equal
      } else {
        a_re.total_cmp(&b_re)
      } {
        std::cmp::Ordering::Equal => {
          // Numerically equal real parts tie-break by the real part's type,
          // Integer before machine Real before arbitrary-precision Real
          // before Rational, and only then by the imaginary part's
          // magnitude and sign. wolframscript: Sort[{1., 1}] = {1, 1.},
          // Sort[{3/2, 1.5}] = {1.5, 3/2}, Sort[{0., I}] = {I, 0.},
          // Sort[{1/2, 0.5 + 0.1 I}] = {0.5 + 0.1*I, 1/2}.
          let type_rank = |e: &Expr| -> u8 {
            let parts = if crate::functions::predicate_ast::is_complex_number(e)
            {
              crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(e)
            } else {
              None
            };
            // A machine complex number's parts are both machine reals
            // (`1. I` is `Complex[0., 1.]`).
            if matches!(&parts, Some((_, Expr::Real(_)))) {
              return 1;
            }
            match parts.as_ref().map_or(e, |(re, _)| re) {
              Expr::Integer(_) | Expr::BigInteger(_) => 0,
              Expr::Real(_) => 1,
              Expr::BigFloat(..) => 2,
              _ => 3,
            }
          };
          type_rank(a)
            .cmp(&type_rank(b))
            .then_with(|| a_im.abs().total_cmp(&b_im.abs()))
            .then_with(|| {
              if a_im == b_im {
                std::cmp::Ordering::Equal
              } else {
                a_im.total_cmp(&b_im)
              }
            })
        }
        other => other,
      }
    }
    (Some(_), None) => std::cmp::Ordering::Less, // numbers before non-numbers
    (None, Some(_)) => std::cmp::Ordering::Greater,
    (None, None) => {
      // Number-literal coefficients strip off before comparing — Wolfram's
      // canonical order gives Sort[{Sqrt[11], 2*Sqrt[2]}] =
      // {2*Sqrt[2], Sqrt[11]} — and only break a tie on the symbolic
      // part, ascending (Sort[{2*x, x}] = {x, 2*x}).
      {
        let (ca, ra) = numeric_coeff_and_rest_expr(a);
        let (cb, rb) = numeric_coeff_and_rest_expr(b);
        if ra.is_some() || rb.is_some() {
          let ord = canonical_cmp(
            ra.as_deref().unwrap_or(a),
            rb.as_deref().unwrap_or(b),
          );
          if ord != std::cmp::Ordering::Equal {
            return ord;
          }
          if ca != cb {
            let ka = (ca.0, ca.1.abs(), ca.1);
            let kb = (cb.0, cb.1.abs(), cb.1);
            return if ka < kb {
              std::cmp::Ordering::Less
            } else {
              std::cmp::Ordering::Greater
            };
          }
        }
      }
      // A leading factor that is not a number literal behaves like a
      // coefficient too: wolframscript compares products from their last
      // factor backwards, so `(a + b) x` sorts before `x^2` (x precedes
      // x^2) while `(a + b) x^2` sorts after `x^2` (same last factor, and
      // the extra factor breaks the tie).
      let (fa, fb) = (times_factors_for_order(a), times_factors_for_order(b));
      if fa.is_some() || fb.is_some() {
        let single_a = [a];
        let single_b = [b];
        let fa = fa.unwrap_or_else(|| single_a.to_vec());
        let fb = fb.unwrap_or_else(|| single_b.to_vec());
        let mut i = fa.len();
        let mut j = fb.len();
        while i > 0 && j > 0 {
          let ord = canonical_cmp(fa[i - 1], fb[j - 1]);
          if ord != std::cmp::Ordering::Equal {
            return ord;
          }
          i -= 1;
          j -= 1;
        }
        if i != j {
          return i.cmp(&j);
        }
      }

      // An expression with a compound head (`h[a][1]`, `Derivative[1][f]`)
      // orders after every other kind: Sort[{h[a][1], x, {1}, "s", Sin[x]}]
      // puts it last.
      // (`Derivative[1][f][x]` is held flat, as `Derivative[1, f, x]`.)
      let compound_head = |e: &Expr| match e {
        Expr::CurriedCall { .. } => true,
        Expr::FunctionCall { name, args } => {
          name == "Derivative"
            && args.iter().any(|a| !matches!(a, Expr::Integer(_)))
        }
        _ => false,
      };
      match (compound_head(a), compound_head(b)) {
        (true, false) => return std::cmp::Ordering::Greater,
        (false, true) => return std::cmp::Ordering::Less,
        (true, true) => {
          // Two of them order by their heads, then their arguments.
          if let (Some((ha, aa)), Some((hb, ab))) =
            (compound_head_view(a), compound_head_view(b))
          {
            let ord = canonical_cmp(&ha, &hb);
            if ord != std::cmp::Ordering::Equal {
              return ord;
            }
            return compare_same_head_args(aa, ab).cmp(&0).reverse();
          }
        }
        _ => {}
      }

      // Powers of integer or rational bases order by base then exponent,
      // ascending (Sort[{Sqrt[11], Sqrt[2]}] = {Sqrt[2], Sqrt[11]},
      // Sort[{Sqrt[3], Sqrt[5/3]}] = {Sqrt[5/3], Sqrt[3]}); the
      // head-name/argument comparison below would order 11 before 2.
      if let (Some((ba, ea)), Some((bb, eb))) =
        (int_base_power(a), int_base_power(b))
      {
        match ratio_cmp(ba, bb) {
          std::cmp::Ordering::Equal => {}
          other => return other,
        }
        if ea != eb {
          return if ea < eb {
            std::cmp::Ordering::Less
          } else {
            std::cmp::Ordering::Greater
          };
        }
        return std::cmp::Ordering::Equal;
      }
      // A power of a number compares by its base first, and a number
      // precedes everything that is not one — so it sorts ahead of every
      // symbol, string or compound, and two such powers of the same base
      // compare by exponent: Sort[{E, "s", 2^x, Sqrt[2]}] =
      // {Sqrt[2], 2^x, s, E} (wolframscript-verified). Kept in step with
      // the same rule in `compare_exprs`.
      match (number_base_power(a), number_base_power(b)) {
        (Some(_), None) => return std::cmp::Ordering::Less,
        (None, Some(_)) => return std::cmp::Ordering::Greater,
        (Some((ba, ea)), Some((bb, eb))) => {
          let ord = canonical_cmp(&ba, &bb);
          if ord != std::cmp::Ordering::Equal {
            return ord;
          }
          let ord = canonical_cmp(&ea, &eb);
          if ord != std::cmp::Ordering::Equal {
            return ord;
          }
        }
        (None, None) => {}
      }
      // Same-base powers (or a power against its bare base) compare by
      // exponent, ascending: Sort[{Pi, 1/Pi}] = {Pi^(-1), Pi},
      // Sort[{x, Sqrt[x], x^2}] = {Sqrt[x], x, x^2} (wolframscript-verified).
      // Exponents that are no plain numbers order canonically below:
      // Sort[{x^(-Sqrt[2]), x^2}] = {x^2, x^(-Sqrt[2])}.
      // The bases are compared structurally, in place: rendering them (or
      // cloning them) for every comparison made sorting the factors of a
      // large product slow.
      {
        let (ba, bb) = (power_base_ref(a), power_base_ref(b));
        let exponent = |e: &Expr, is_pow: bool| -> Option<f64> {
          if is_pow {
            let (_, exp) = power_parts(e)?;
            crate::functions::math_ast::is_concrete_number(&exp)
              .then(|| crate::functions::math_ast::try_eval_to_f64(&exp))
              .flatten()
          } else {
            Some(1.0)
          }
        };
        if (ba.is_some() || bb.is_some())
          && crate::evaluator::pattern_matching::expr_equal(
            ba.unwrap_or(a),
            bb.unwrap_or(b),
          )
          && let (Some(ea), Some(eb)) =
            (exponent(a, ba.is_some()), exponent(b, bb.is_some()))
          && ea != eb
        {
          return if ea < eb {
            std::cmp::Ordering::Less
          } else {
            std::cmp::Ordering::Greater
          };
        }
      }
      // Any other power orders by its base, then by its exponent (a bare
      // expression counting as its first power): Sort[{z, f[x]^2}] and
      // Sort[{Pi, 1/Log[3]}] put the symbol first. Sums keep their own
      // class rules below.
      {
        let (pa, pb) = (power_parts(a), power_parts(b));
        if (pa.is_some() || pb.is_some())
          && sum_terms_list(a).is_none()
          && sum_terms_list(b).is_none()
        {
          let (ba, ea) = pa.unwrap_or_else(|| (a.clone(), Expr::Integer(1)));
          let (bb, eb) = pb.unwrap_or_else(|| (b.clone(), Expr::Integer(1)));
          let ord = canonical_cmp(&ba, &bb);
          if ord != std::cmp::Ordering::Equal {
            return ord;
          }
          let ord = canonical_cmp(&ea, &eb);
          if ord != std::cmp::Ordering::Equal {
            return ord;
          }
        }
      }
      // A power with a symbolic exponent against a sum compares its base
      // with the sum: `Sort[{1 - E^(-2 t), E^(-t)}]` puts the power first
      // (`E` precedes `E^(-2 t)`, the sum's greatest term), while
      // `Sort[{a + b, w^z}]` keeps the sum first.
      {
        let symbolic_power = |e: &Expr| {
          power_parts(e).filter(|(base, exp)| {
            sum_terms_list(base).is_none()
              && crate::functions::math_ast::try_eval_to_f64(exp).is_none()
          })
        };
        match (symbolic_power(a), symbolic_power(b)) {
          (Some((base, _)), None) if sum_terms_list(b).is_some() => {
            let ord = canonical_cmp(&base, b);
            if ord != std::cmp::Ordering::Equal {
              return ord;
            }
          }
          (None, Some((base, _))) if sum_terms_list(a).is_some() => {
            let ord = canonical_cmp(a, &base);
            if ord != std::cmp::Ordering::Equal {
              return ord;
            }
          }
          _ => {}
        }
      }
      // A power of a sum against another sum compares its base with that
      // sum, the power last on a tie: Sort[{(1 - x)^2, -1 + x}] keeps the
      // power first, as 1 - x orders before -1 + x.
      {
        let sum_base = |e: &Expr| {
          power_parts(e)
            .and_then(|(base, _)| sum_terms_list(&base).map(|_| base))
        };
        match (sum_base(a), sum_base(b)) {
          (Some(base), None) if sum_terms_list(b).is_some() => {
            let ord = canonical_cmp(&base, b);
            return if ord == std::cmp::Ordering::Equal {
              std::cmp::Ordering::Greater
            } else {
              ord
            };
          }
          (None, Some(base)) if sum_terms_list(a).is_some() => {
            let ord = canonical_cmp(a, &base);
            return if ord == std::cmp::Ordering::Equal {
              std::cmp::Ordering::Less
            } else {
              ord
            };
          }
          _ => {}
        }
      }
      // Additive expressions (sums) hold a class-based place in canonical
      // order (wolframscript-verified probe families in Pi and x):
      //   {1, 1+x^(-1), 1+Sqrt[x], x^(-2), x^(-1), 93/x, Sqrt[x], x, 2*x,
      //    x^2, x^3, 1+x, 2+x, 1+2*x, 1+x^2, x+x^2}
      // A sum whose greatest (last canonical) term is sub-linear (exponent
      // < 1), has a negative leading coefficient, or carries a negative
      // lower-order term sorts BEFORE monomials and atoms; every other sum
      // sorts AFTER them but before plain function calls
      // (Sort[{Cos[x], 1+x}] = {1+x, Cos[x]}). Two sums compare termwise
      // from the greatest term down.
      {
        let a_terms = sum_terms_list(a);
        let b_terms = sum_terms_list(b);
        let skip = matches!(a, Expr::List(_) | Expr::Pattern { .. })
          || matches!(b, Expr::List(_) | Expr::Pattern { .. });
        if !skip {
          match (&a_terms, &b_terms) {
            // The early/late class only places a sum among non-sums; two
            // sums compare termwise (Sort[{x - y z^3, 1 + x y z}] and
            // Sort[{-3 + x, 8 - (-3 + x)^2}] put the second sum first,
            // wolframscript-verified).
            (Some(ta), Some(tb)) => {
              let ord = cmp_sum_terms(ta, tb);
              if ord != std::cmp::Ordering::Equal {
                return ord;
              }
            }
            // A sum led by another symbol than the monomial's: by those
            // symbols (`Sort[{a, a - 2/c}]` = `{a, a - 2/c}`); the classes
            // below only order a sum against its own leading variable.
            (Some(ta), None)
              if let Some(ord) = sum_lead_variable_order(ta, b) =>
            {
              return ord;
            }
            (None, Some(tb))
              if let Some(ord) = sum_lead_variable_order(tb, a) =>
            {
              return ord.reverse();
            }
            (Some(ta), None)
              if let Some(ord) = linear_sum_vs_monomial(ta, b) =>
            {
              return ord;
            }
            (None, Some(tb))
              if let Some(ord) = linear_sum_vs_monomial(tb, a) =>
            {
              return ord.reverse();
            }
            (Some(ta), None) if let Some(ord) = sum_lead_term_order(ta, b) => {
              return ord;
            }
            (None, Some(tb)) if let Some(ord) = sum_lead_term_order(tb, a) => {
              return ord.reverse();
            }
            (Some(ta), None) => {
              return if sum_sorts_early(ta) || sum_precedes_call(ta, b) {
                std::cmp::Ordering::Less
              } else {
                std::cmp::Ordering::Greater
              };
            }
            (None, Some(tb)) => {
              return if sum_sorts_early(tb) || sum_precedes_call(tb, a) {
                std::cmp::Ordering::Greater
              } else {
                std::cmp::Ordering::Less
              };
            }
            (None, None) => {}
          }
        }
      }
      // Handle compound expressions (lists, function calls) element-wise
      match (a, b) {
        // Both lists: Wolfram's canonical order compares by length first, then
        // element by element — so `{2}` and `{3}` precede `{1, 2}`.
        (Expr::List(a_items), Expr::List(b_items)) => {
          match a_items.len().cmp(&b_items.len()) {
            std::cmp::Ordering::Equal => {}
            other => return other,
          }
          for (ai, bi) in a_items.iter().zip(b_items.iter()) {
            let ord = canonical_cmp(ai, bi);
            if ord != std::cmp::Ordering::Equal {
              return ord;
            }
          }
          return std::cmp::Ordering::Equal;
        }
        // Both function calls: compare by name first, then args element-wise
        (
          Expr::FunctionCall {
            name: a_name,
            args: a_args,
          },
          Expr::FunctionCall {
            name: b_name,
            args: b_args,
          },
        ) => {
          let name_ord = wolfram_symbol_cmp(a_name, b_name);
          if name_ord != std::cmp::Ordering::Equal {
            return name_ord;
          }
          // Same head: Wolfram orders by argument count first, then argument
          // by argument (so f[3] precedes f[1, 2]).
          match a_args.len().cmp(&b_args.len()) {
            std::cmp::Ordering::Equal => {}
            other => return other,
          }
          for (ai, bi) in a_args.iter().zip(b_args.iter()) {
            let ord = canonical_cmp(ai, bi);
            if ord != std::cmp::Ordering::Equal {
              return ord;
            }
          }
          return std::cmp::Ordering::Equal;
        }
        // Against a plain call a list is the call `List[…]`, ordered by
        // head name (Sort[{Li[a], {a}, Lz[a]}] keeps that order); it sorts
        // after every other expression.
        (Expr::List(items), call @ Expr::FunctionCall { .. })
          if is_plain_func_call(call) =>
        {
          return canonical_cmp(
            &crate::helpers::call("List", items.to_vec()),
            call,
          );
        }
        (call @ Expr::FunctionCall { .. }, Expr::List(items))
          if is_plain_func_call(call) =>
        {
          return canonical_cmp(
            call,
            &crate::helpers::call("List", items.to_vec()),
          );
        }
        (Expr::List(_), _) => return std::cmp::Ordering::Greater,
        (_, Expr::List(_)) => return std::cmp::Ordering::Less,
        // Function calls sort after atoms but before lists
        (Expr::FunctionCall { .. }, _) => return std::cmp::Ordering::Greater,
        (_, Expr::FunctionCall { .. }) => return std::cmp::Ordering::Less,
        // Pattern-vs-Pattern: order by the head name (e.g. `_Integer` <
        // `_Symbol` because `Integer` < `Symbol` alphabetically), then by
        // the optional pattern variable name. Matches wolframscript's
        // `Sort[{_Symbol, _Integer}]` = `{_Integer, _Symbol}`.
        (
          Expr::Pattern {
            name: a_name,
            head: a_head,
            blank_type: a_bt,
          },
          Expr::Pattern {
            name: b_name,
            head: b_head,
            blank_type: b_bt,
          },
        ) => {
          let a_h = a_head.as_deref().unwrap_or("");
          let b_h = b_head.as_deref().unwrap_or("");
          let head_ord = wolfram_symbol_cmp(a_h, b_h);
          if head_ord != std::cmp::Ordering::Equal {
            return head_ord;
          }
          let bt_ord = a_bt.cmp(b_bt);
          if bt_ord != std::cmp::Ordering::Equal {
            return bt_ord;
          }
          return wolfram_symbol_cmp(a_name, b_name);
        }
        // Patterns (`_Symbol`, `x_Integer`, etc.) sort like function calls:
        // an atomic Identifier comes before a Pattern. Matches
        // wolframscript's `Sort[{a, _Symbol, _Integer}]` =
        // `{a, _Integer, _Symbol}`.
        (Expr::Pattern { .. }, _) => return std::cmp::Ordering::Greater,
        (_, Expr::Pattern { .. }) => return std::cmp::Ordering::Less,
        _ => {}
      }

      // Two strings: whitespace is ignored at the first comparison level
      // and only breaks ties, so a product of strings keeps
      // `"complex" " roots are\n"` in that order (the snapshot of a
      // Demonstration shows "The complex roots are").
      if let (Expr::String(sa), Expr::String(sb)) = (a, b) {
        return wolfram_string_cmp(sa, sb);
      }
      // Atomic non-numeric: string/symbol comparison
      let sa = expr_to_string(a);
      let sb = expr_to_string(b);
      0.cmp(&rendered_form_order(&sa, &sb))
    }
  }
}

/// AST-based SortBy: sort elements by the value of a function.
/// SortBy[{a, b, c}, f] -> elements sorted by f[x]
/// Compute the sort key for `item` under `func`. A list of functions
/// `{f1, …, fn}` yields the tuple `{f1[item], …, fn[item]}`, giving a
/// lexicographic multi-criteria sort; any other `func` is applied directly.
fn sort_key(func: &Expr, item: &Expr) -> Result<Expr, InterpreterError> {
  if let Expr::List(funcs) = func {
    let keys: Vec<Expr> = funcs
      .iter()
      .map(|f| apply_func_ast(f, item))
      .collect::<Result<_, InterpreterError>>()?;
    Ok(Expr::List(keys.into()))
  } else {
    apply_func_ast(func, item)
  }
}

/// Ordering induced by a user-supplied comparison function. `p[a, b]` giving
/// True puts `a` first and `p[b, a]` giving True puts `b` first; anything else
/// (a symbolic, non-Boolean result — `c < a` say) leaves the pair
/// incomparable, so a stable sort keeps them in their original order.
pub fn comparator_cmp(p: &Expr, a: &Expr, b: &Expr) -> std::cmp::Ordering {
  let is_true = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "True");
  if matches!(apply_func_to_two_args(p, a, b), Ok(ref r) if is_true(r)) {
    return std::cmp::Ordering::Less;
  }
  if matches!(apply_func_to_two_args(p, b, a), Ok(ref r) if is_true(r)) {
    return std::cmp::Ordering::Greater;
  }
  std::cmp::Ordering::Equal
}

/// `SortBy[list, f, p]` — like [`sort_by_ast`], but the keys `f` produces are
/// ordered by the comparison function `p` instead of canonically.
pub fn sort_by_with_ordering_ast(
  list: &Expr,
  func: &Expr,
  p: &Expr,
) -> Result<Expr, InterpreterError> {
  // Sort `items` by their keys, returning the reordered items.
  let ordered = |items: &[Expr],
                 key_of: &dyn Fn(&Expr) -> &Expr|
   -> Result<Vec<usize>, InterpreterError> {
    let keys: Vec<Expr> = items
      .iter()
      .map(|i| sort_key(func, key_of(i)))
      .collect::<Result<_, InterpreterError>>()?;
    let mut idx: Vec<usize> = (0..items.len()).collect();
    crate::functions::list_helpers_ast::stable_sort_by(&mut idx, |&a, &b| {
      comparator_cmp(p, &keys[a], &keys[b])
    });
    Ok(idx)
  };
  match list {
    Expr::List(items) => {
      let idx = ordered(items, &|e| e)?;
      Ok(Expr::List(idx.iter().map(|&i| items[i].clone()).collect()))
    }
    Expr::Association(pairs) => {
      let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
      let idx = ordered(&values, &|e| e)?;
      Ok(Expr::Association(
        idx.iter().map(|&i| pairs[i].clone()).collect(),
      ))
    }
    Expr::FunctionCall { name, args } => {
      let idx = ordered(args, &|e| e)?;
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: idx.iter().map(|&i| args[i].clone()).collect(),
      })
    }
    other => {
      if is_atomic_arg(other) {
        emit_nonatomic_normal_message(
          "SortBy",
          &[list.clone(), func.clone(), p.clone()],
        );
      }
      Ok(call("SortBy", vec![list.clone(), func.clone(), p.clone()]))
    }
  }
}

pub fn sort_by_ast(list: &Expr, func: &Expr) -> Result<Expr, InterpreterError> {
  match list {
    Expr::List(items) => {
      let mut keyed: Vec<(Expr, Expr)> = items
        .iter()
        .map(|item| {
          let key = sort_key(func, item)?;
          Ok((item.clone(), key))
        })
        .collect::<Result<_, InterpreterError>>()?;

      crate::functions::list_helpers_ast::stable_sort_by(&mut keyed, |a, b| {
        let key_ord = canonical_cmp(&a.1, &b.1);
        if key_ord == std::cmp::Ordering::Equal {
          canonical_cmp(&a.0, &b.0)
        } else {
          key_ord
        }
      });

      Ok(Expr::List(
        keyed.into_iter().map(|(item, _)| item).collect(),
      ))
    }
    Expr::Association(pairs) => {
      let mut keyed: Vec<((Expr, Expr), Expr)> = pairs
        .iter()
        .map(|(k, v)| {
          let key = sort_key(func, v)?;
          Ok(((k.clone(), v.clone()), key))
        })
        .collect::<Result<_, InterpreterError>>()?;

      crate::functions::list_helpers_ast::stable_sort_by(&mut keyed, |a, b| {
        let key_ord = canonical_cmp(&a.1, &b.1);
        if key_ord == std::cmp::Ordering::Equal {
          canonical_cmp(&(a.0).1, &(b.0).1)
        } else {
          key_ord
        }
      });

      Ok(Expr::Association(
        keyed.into_iter().map(|(pair, _)| pair).collect(),
      ))
    }
    Expr::FunctionCall { name, args } => {
      let mut keyed: Vec<(Expr, Expr)> = args
        .iter()
        .map(|item| {
          let key = sort_key(func, item)?;
          Ok((item.clone(), key))
        })
        .collect::<Result<_, InterpreterError>>()?;

      crate::functions::list_helpers_ast::stable_sort_by(&mut keyed, |a, b| {
        let key_ord = canonical_cmp(&a.1, &b.1);
        if key_ord == std::cmp::Ordering::Equal {
          canonical_cmp(&a.0, &b.0)
        } else {
          key_ord
        }
      });

      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: keyed.into_iter().map(|(item, _)| item).collect(),
      })
    }
    other => {
      if is_atomic_arg(other) {
        emit_nonatomic_normal_message("SortBy", &[list.clone(), func.clone()]);
      }
      Ok(call("SortBy", vec![list.clone(), func.clone()]))
    }
  }
}

/// PositionLargest[list] / PositionSmallest[list]: the 1-based positions of all
/// occurrences of the maximum (resp. minimum) element of a numeric list, in
/// ascending order. Non-numeric lists are left unevaluated. (The 2-argument
/// n-extrema form is not handled here.)
pub fn position_extreme_ast(
  args: &[Expr],
  largest: bool,
) -> Result<Expr, InterpreterError> {
  let name = if largest {
    "PositionLargest"
  } else {
    "PositionSmallest"
  };
  let unevaluated = || Ok(unevaluated(name, args));
  // An association's values are ranked; positions count its entries.
  if let Some(Expr::Association(pairs)) = args.first() {
    let mut list_args = args.to_vec();
    list_args[0] = Expr::List(pairs.iter().map(|(_, v)| v.clone()).collect());
    let result = position_extreme_ast(&list_args, largest)?;
    if matches!(&result, Expr::FunctionCall { name: h, .. } if h == name) {
      return unevaluated();
    }
    return Ok(result);
  }
  // The elements of any other head are ranked like a list's.
  if let Some(first @ Expr::FunctionCall { args: elements, .. }) = args.first()
    && !is_atomic_arg(first)
    && !crate::functions::predicate_ast::is_atomic_object(first)
    && !matches!(first, Expr::FunctionCall { name, .. } if name == "SparseArray")
  {
    // A bad count is reported in the call as given.
    if let Some(n) = args.get(1)
      && !matches!(n, Expr::Integer(k) if *k >= 0)
      && !matches!(n, Expr::Identifier(s) if s == "Automatic")
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!(
          "{name}::intpma: Positive machine-sized integer or Automatic expected at position 2 in "
        ),
        &crate::helpers::unevaluated(name, args),
        ".",
      ));
      return unevaluated();
    }
    let mut list_args = args.to_vec();
    list_args[0] = Expr::List(elements.clone());
    let result = position_extreme_ast(&list_args, largest)?;
    if matches!(&result, Expr::FunctionCall { name: h, .. } if h == name) {
      return unevaluated();
    }
    return Ok(result);
  }
  let Some(Expr::List(items)) = args.first() else {
    if args.first().is_some_and(is_atomic_arg) {
      emit_nonatomic_normal_message(name, args);
    }
    return unevaluated();
  };
  // No elements have no positions.
  if items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  // `PositionLargest[list, n, p]` orders the elements with the ordering
  // function p (p[a, b] is 1 when a sorts before b, 0 when they tie).
  if let Some(p) = args.get(2) {
    let order = |a: &Expr, b: &Expr| -> Result<i128, InterpreterError> {
      let r = crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "Apply".to_string(),
        args: vec![p.clone(), Expr::List(vec![a.clone(), b.clone()].into())]
          .into(),
      })?;
      Ok(match r {
        Expr::Integer(k) => k,
        Expr::Identifier(ref t) if t == "True" => 1,
        Expr::Identifier(ref t) if t == "False" => -1,
        _ => 0,
      })
    };
    // Distinct values (ties under p) with their ascending positions.
    let mut groups: Vec<(Expr, Vec<Expr>)> = Vec::new();
    for (i, it) in items.iter().enumerate() {
      let pos = Expr::Integer((i + 1) as i128);
      let mut found = None;
      for (gi, (g, _)) in groups.iter().enumerate() {
        if order(g, it)? == 0 {
          found = Some(gi);
          break;
        }
      }
      match found {
        Some(gi) => groups[gi].1.push(pos),
        None => groups.push((it.clone(), vec![pos])),
      }
    }
    // Insertion sort ascending under p (the comparisons may fail).
    let mut sorted: Vec<(Expr, Vec<Expr>)> = Vec::with_capacity(groups.len());
    for g in groups {
      let mut at = sorted.len();
      for (k, (h, _)) in sorted.iter().enumerate() {
        if order(&g.0, h)? > 0 {
          at = k;
          break;
        }
      }
      sorted.insert(at, g);
    }
    let groups: Vec<Vec<Expr>> = sorted.into_iter().map(|(_, ps)| ps).collect();
    let n = match &args[1] {
      Expr::Integer(n) if *n >= 0 => Some(*n as usize),
      Expr::Identifier(s) if s == "Automatic" => None,
      _ => return unevaluated(),
    };
    return Ok(keep_extreme_groups(&groups, n, largest));
  }
  if let Some(n) = args.get(1)
    && !matches!(n, Expr::Integer(k) if *k >= 0)
    && !matches!(n, Expr::Identifier(s) if s == "Automatic")
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "{name}::intpma: Positive machine-sized integer or Automatic expected at position 2 in "
      ),
      &crate::helpers::unevaluated(name, args),
      ".",
    ));
    return unevaluated();
  }
  // A lone element is the extreme one, whatever it is but an array of
  // machine integers or of reals.
  fn all_numbers(e: &Expr, number: &dyn Fn(&Expr) -> bool) -> bool {
    match e {
      Expr::List(items) => items.iter().all(|i| all_numbers(i, number)),
      other => number(other),
    }
  }
  let is_array = matches!(&items[0], Expr::List(inner) if !inner.is_empty())
    && (all_numbers(&items[0], &|e| matches!(e, Expr::Integer(_)))
      || all_numbers(&items[0], &|e| matches!(e, Expr::Real(_))));
  if items.len() == 1 && !is_array {
    let group = vec![Expr::Integer(1)];
    match args.get(1) {
      None => return Ok(keep_extreme_groups(&[group], None, largest)),
      Some(Expr::Identifier(s)) if s == "Automatic" => {
        return Ok(keep_extreme_groups(&[group], None, largest));
      }
      Some(Expr::Integer(n)) if *n >= 0 => {
        return Ok(keep_extreme_groups(&[group], Some(*n as usize), largest));
      }
      _ => {}
    }
  }
  let mut vals = Vec::with_capacity(items.len());
  for it in items {
    // Infinite values rank beyond every number.
    let value = match it {
      Expr::Identifier(s) if s == "Infinity" => Some(f64::INFINITY),
      _ if crate::syntax::expr_to_string(it) == "-Infinity" => {
        Some(f64::NEG_INFINITY)
      }
      _ => crate::functions::math_ast::try_eval_to_f64(it),
    };
    if let Some(v) = value {
      vals.push(v);
    } else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::rvec2: Input "),
        &args[0],
        " is not a real-valued vector.",
      ));
      return unevaluated();
    }
  }
  // `PositionLargest[list, n]` groups the positions by value and keeps the n
  // extreme values, one sublist each. `Automatic` (and no second argument)
  // asks for the single extreme value and gives its positions flat.
  let n: Option<usize> = match args.get(1) {
    None => None,
    Some(Expr::Identifier(s)) if s == "Automatic" => None,
    Some(Expr::Integer(n)) if *n >= 0 => Some(*n as usize),
    // `PositionLargest[list, n, Order]` is the default ordering spelled out.
    Some(_) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!(
          "{name}::intpma: Positive machine-sized integer or Automatic expected at position 2 in "
        ),
        &crate::helpers::unevaluated(name, args),
        ".",
      ));
      return unevaluated();
    }
  };

  if let Some(n) = n {
    // Distinct values in ascending order, each with its ascending positions.
    let mut groups: Vec<(f64, Vec<Expr>)> = Vec::new();
    for (i, v) in vals.iter().enumerate() {
      let pos = Expr::Integer((i + 1) as i128);
      match groups.iter_mut().find(|(g, _)| g == v) {
        Some((_, ps)) => ps.push(pos),
        None => groups.push((*v, vec![pos])),
      }
    }
    groups.sort_by(|a, b| {
      a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
    });
    let groups: Vec<Vec<Expr>> = groups.into_iter().map(|(_, ps)| ps).collect();
    return Ok(keep_extreme_groups(&groups, Some(n), largest));
  }

  let target = if largest {
    vals.iter().copied().fold(f64::NEG_INFINITY, f64::max)
  } else {
    vals.iter().copied().fold(f64::INFINITY, f64::min)
  };
  let positions: Vec<Expr> = vals
    .iter()
    .enumerate()
    .filter(|(_, v)| **v == target)
    .map(|(i, _)| Expr::Integer((i + 1) as i128))
    .collect();
  Ok(Expr::List(positions.into()))
}

/// The n extreme groups of positions, given the groups in ascending order of
/// value. `None` asks for the single extreme value, its positions flat.
fn keep_extreme_groups(
  groups: &[Vec<Expr>],
  n: Option<usize>,
  largest: bool,
) -> Expr {
  let Some(n) = n else {
    let g = if largest {
      groups.last()
    } else {
      groups.first()
    };
    return Expr::List(g.cloned().unwrap_or_default().into());
  };
  let mut kept: Vec<Vec<Expr>> = if largest {
    // The n largest, then reversed at both levels — wolframscript builds
    // the ascending grouping and reverses the whole structure, so the
    // positions inside each sublist come out descending too. Asking for a
    // single value takes the same path as the one-argument form, which
    // leaves those positions ascending.
    let start = groups.len().saturating_sub(n);
    groups[start..]
      .iter()
      .map(|ps| {
        if n == 1 {
          ps.clone()
        } else {
          ps.iter().rev().cloned().collect()
        }
      })
      .collect()
  } else {
    groups.iter().take(n).cloned().collect()
  };
  if largest {
    kept.reverse();
  }
  Expr::List(kept.into_iter().map(|ps| Expr::List(ps.into())).collect())
}

/// Apply the position-count argument of `Ordering` / `OrderingBy` to the full
/// ordering. `n` positions are taken from the front, `-n` from the back, and
/// `All` keeps everything.
///
/// Asking for more positions than exist is a `Take` failure in wolframscript,
/// reported against the ordering itself rather than the original list, after
/// which the whole call is left unevaluated.
/// The positions `ordering` limited by the sequence specification `count`;
/// a specification that is none is reported in each of `shown` (calls to
/// `Ordering` with it in position 2).
fn limit_ordering(
  count: Option<&Expr>,
  shown: &[Expr],
  ordering: Vec<Expr>,
) -> Option<Vec<Expr>> {
  let Some(count) = count else {
    return Some(ordering);
  };
  if matches!(count, Expr::Identifier(n) if n == "All") {
    return Some(ordering);
  }
  // Anything but a count, UpTo[n] or {n}, {m, n}, {m, n, s} is no sequence
  // specification.
  let integer = |e: &Expr| matches!(e, Expr::Integer(_) | Expr::BigInteger(_));
  let valid = integer(count)
    || matches!(count, Expr::List(items)
      if (1..=3).contains(&items.len()) && items.iter().all(integer))
    || matches!(count, Expr::FunctionCall { name, .. } if name == "UpTo");
  if !valid {
    for call in shown {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "Ordering::seqs: Sequence specification (+n, -n, {+n}, {-n}, \
           {m, n} or {m, n, s}) expected at position 2 in "
            .to_string(),
        ),
        crate::syntax::MessagePiece::Expr(call),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
    }
    return None;
  }
  // A sequence specification `{m, n}` / `{m, n, s}` is Take's.
  if matches!(count, Expr::List(_)) {
    return match crate::evaluator::evaluate_function_call_ast(
      "Take",
      &[Expr::List(ordering.into()), count.clone()],
    ) {
      Ok(Expr::List(ref items)) => Some(items.to_vec()),
      _ => None,
    };
  }
  let Some(n) = expr_to_i128(count) else {
    return Some(ordering);
  };
  if n.unsigned_abs() as usize > ordering.len() {
    let (from, to) = if n >= 0 {
      ("1".to_string(), n.to_string())
    } else {
      (n.to_string(), "-1".to_string())
    };
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("Take::take: Cannot take positions {from} through {to} in "),
      &Expr::List(ordering.into()),
      ".",
    ));
    return None;
  }
  let mut ordering = ordering;
  if n >= 0 {
    ordering.truncate(n as usize);
  } else {
    let abs_n = n.unsigned_abs() as usize;
    ordering = ordering.split_off(ordering.len() - abs_n);
  }
  Some(ordering)
}

/// Sort with an explicit ordering function the way wolframscript does: a merge
/// sort whose merge step takes from the left run unless `p[left, right]`
/// evaluates to exactly `False`.
///
/// A definite `False` therefore *swaps* a pair the comparison cannot separate —
/// `Sort[{1, 2}, #1 === #2 &]` is `{2, 1}` and `Sort[Range[5],
/// Mod[#1, 2] > Mod[#2, 2] &]` is `{5, 3, 1, 4, 2}` — while a symbolic
/// (non-Boolean) result keeps the original order, so `Sort[{c, a, b}, Less]` is
/// unchanged. A plain stable sort cannot express this: it keeps the input order
/// in both cases.
pub fn wl_ordering_sort<T: Clone>(
  items: &[T],
  take_left: &mut impl FnMut(&T, &T) -> Result<bool, InterpreterError>,
) -> Result<Vec<T>, InterpreterError> {
  if items.len() <= 1 {
    return Ok(items.to_vec());
  }
  let mid = items.len() / 2;
  let left = wl_ordering_sort(&items[..mid], take_left)?;
  let right = wl_ordering_sort(&items[mid..], take_left)?;
  let mut out = Vec::with_capacity(items.len());
  let (mut i, mut j) = (0usize, 0usize);
  while i < left.len() && j < right.len() {
    if take_left(&left[i], &right[j])? {
      out.push(left[i].clone());
      i += 1;
    } else {
      out.push(right[j].clone());
      j += 1;
    }
  }
  out.extend_from_slice(&left[i..]);
  out.extend_from_slice(&right[j..]);
  Ok(out)
}

/// `p[a, b]` for a sort comparison: `Ok(false)` only when it evaluates to a
/// definite `False`, so a symbolic result leaves the pair in place.
pub fn comparator_keeps_order(
  comparator: &Expr,
  a: &Expr,
  b: &Expr,
) -> Result<bool, InterpreterError> {
  let verdict = crate::functions::list_helpers_ast::apply_func_to_two_args(
    comparator, a, b,
  )?;
  // An ordering function may answer like Order: -1 (like False) puts b
  // first, 1 and 0 keep the pair as it is.
  Ok(
    !matches!(&verdict, Expr::Identifier(s) if s == "False")
      && !matches!(&verdict, Expr::Integer(-1)),
  )
}

pub fn ordering_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Ordering expects 1, 2, or 3 arguments".into(),
    ));
  }

  // Ordering works on any nonatomic expression; atoms emit ::normal.
  // An association is ordered by its values (the result is positional indices,
  // not keys): Ordering[<|a->3, b->1, c->2|>] -> {2, 3, 1}.
  let assoc_values: Vec<Expr>;
  let items: &[Expr] = match &args[0] {
    Expr::List(items) => items.as_slice(),
    Expr::Association(pairs) => {
      assoc_values = pairs.iter().map(|(_, v)| v.clone()).collect();
      &assoc_values
    }
    // Rational/Complex are atoms — their internal args have no ordering.
    Expr::FunctionCall { args: fc_args, .. } if !is_atomic_arg(&args[0]) => {
      fc_args.as_slice()
    }
    _ => {
      emit_nonatomic_normal_message("Ordering", args);
      return Ok(unevaluated("Ordering", args));
    }
  };

  let mut indexed: Vec<(usize, &Expr)> = items.iter().enumerate().collect();

  // With 3 args the third is an ordering function p (a bare symbol like
  // Less/Greater, or a predicate). p[a, b] is applied to each pair: a comes
  // before b when it is True, after when False, and when p[a, b] yields
  // neither (e.g. Less on non-numeric symbols, where `c < a` stays symbolic)
  // the pair is treated as incomparable so the original order is kept — this
  // is why `Ordering[{c, a, b}, All, Less]` is {1, 2, 3}, not the canonical
  // {2, 3, 1}. Without a comparator, the default canonical order is used.
  if let Some(comparator) = args.get(2) {
    let p = comparator.clone();
    let mut take_left = |a: &(usize, &Expr), b: &(usize, &Expr)| {
      comparator_keeps_order(&p, a.1, b.1)
    };
    indexed = wl_ordering_sort(&indexed, &mut take_left)?;
  } else {
    crate::functions::list_helpers_ast::stable_sort_by(&mut indexed, |a, b| {
      crate::functions::list_helpers_ast::canonical_cmp(a.1, b.1)
    });
  }

  let result: Vec<Expr> = indexed
    .iter()
    .map(|(idx, _)| Expr::Integer((*idx + 1) as i128))
    .collect();

  // The second argument, if present and not the symbol `All`, limits the
  // number of positions returned.
  match limit_ordering(args.get(1), &[unevaluated("Ordering", args)], result) {
    Some(result) => Ok(Expr::List(result.into())),
    None => Ok(unevaluated("Ordering", args)),
  }
}

/// OrderingBy[list, f] / OrderingBy[list, f, n] — the positions that order
/// `list` by `f` applied to each element (ascending, stable). `n` limits the
/// number of positions: positive keeps the first `n`, negative the last `|n|`,
/// `All` keeps them all.
pub fn ordering_by_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 4 {
    return Err(InterpreterError::EvaluationError(
      "OrderingBy expects 2, 3, or 4 arguments".into(),
    ));
  }
  // Like Ordering, OrderingBy operates on any nonatomic expression. For an
  // association it orders by the values, returning positional indices (not
  // keys): OrderingBy[<|a->{5,2}, b->{3,8}, c->{1,0}|>, First] -> {3, 2, 1}.
  let assoc_values: Vec<Expr>;
  let items: &[Expr] = match &args[0] {
    Expr::List(items) => items.as_slice(),
    Expr::Association(pairs) => {
      assoc_values = pairs.iter().map(|(_, v)| v.clone()).collect();
      &assoc_values
    }
    Expr::FunctionCall { args: fc_args, .. } if !is_atomic_arg(&args[0]) => {
      fc_args.as_slice()
    }
    _ => {
      return Ok(unevaluated("OrderingBy", args));
    }
  };

  let func = &args[1];
  let mut keyed: Vec<(usize, Expr)> = Vec::with_capacity(items.len());
  for (i, item) in items.iter().enumerate() {
    keyed.push((i, apply_func_ast(func, item)?));
  }
  let keys_in_order: Vec<Expr> = keyed.iter().map(|(_, k)| k.clone()).collect();

  // The optional 4th argument is an ordering function `p` applied to the
  // *keys* (the f-values), mirroring Ordering's 3-arg comparator: keys a and b
  // are ordered by p[a, b] / p[b, a], and incomparable pairs keep their
  // original order (stable). Without it, the default key comparison is used.
  if let Some(comparator) = args.get(3) {
    let p = comparator.clone();
    let mut err: Option<InterpreterError> = None;
    let is_true = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "True");
    keyed.sort_by(|a, b| {
      if err.is_some() {
        return std::cmp::Ordering::Equal;
      }
      match crate::functions::list_helpers_ast::apply_func_to_two_args(
        &p, &a.1, &b.1,
      ) {
        Ok(ref r) if is_true(r) => return std::cmp::Ordering::Less,
        Ok(_) => {}
        Err(e) => {
          err = Some(e);
          return std::cmp::Ordering::Equal;
        }
      }
      match crate::functions::list_helpers_ast::apply_func_to_two_args(
        &p, &b.1, &a.1,
      ) {
        Ok(ref r) if is_true(r) => std::cmp::Ordering::Greater,
        Ok(_) => std::cmp::Ordering::Equal,
        Err(e) => {
          err = Some(e);
          std::cmp::Ordering::Equal
        }
      }
    });
    if let Some(e) = err {
      return Err(e);
    }
  } else {
    crate::functions::list_helpers_ast::stable_sort_by(&mut keyed, |a, b| {
      by_key_cmp(&a.1, &b.1)
    });
  }

  let result: Vec<Expr> = keyed
    .iter()
    .map(|(idx, _)| Expr::Integer((*idx + 1) as i128))
    .collect();

  // The 3rd argument, if present and not `All`, limits how many positions are
  // returned: positive keeps the first n, negative the last |n|.
  // OrderingBy orders the keys, then the {key, element} pairs, and reports a
  // bad specification for both.
  let shown: Vec<Expr> = args.get(2).map_or_default(|count| {
    let pairs = keys_in_order
      .iter()
      .zip(items.iter())
      .map(|(k, v)| Expr::List(vec![k.clone(), v.clone()].into()))
      .collect::<Vec<_>>();
    vec![
      unevaluated(
        "Ordering",
        &[Expr::List(keys_in_order.clone().into()), count.clone()],
      ),
      unevaluated("Ordering", &[Expr::List(pairs.into()), count.clone()]),
    ]
  });
  match limit_ordering(args.get(2), &shown, result) {
    Some(result) => Ok(Expr::List(result.into())),
    None => Ok(unevaluated("OrderingBy", args)),
  }
}

/// Comparator for *By key expressions: numeric when possible, lexicographic fallback.
fn by_key_cmp(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  // Exact ordering for integer/rational keys first: parsing them as f64
  // (below) collapses any magnitude beyond ~1.8e308 to inf, so e.g. a
  // 1348-digit and a 2847-digit denominator would compare equal — making
  // MaximalBy/MinimalBy pick the wrong element on huge BigIntegers.
  if let Some(ord) = exact_real_cmp(a, b) {
    return ord;
  }
  let ka = expr_to_string(a);
  let kb = expr_to_string(b);
  if let (Ok(na), Ok(nb)) = (ka.parse::<f64>(), kb.parse::<f64>()) {
    na.partial_cmp(&nb).unwrap_or(std::cmp::Ordering::Equal)
  } else {
    // Anything else in canonical order, as Sort has it: the head `f` comes
    // before `Integer`, which a byte comparison of the text put first.
    canonical_cmp(a, b)
  }
}

/// MinimalBy[list, f] - Returns all elements that minimize f
/// MinimalBy[list, f, n] - Returns the n elements with smallest f values
/// MinimalBy/MaximalBy over an association: rank each (key, value) pair by
/// `func` applied to the *value*, returning an association of the selected
/// pairs. Without `n`, keep every pair tying the extreme value (in original
/// order). With `n`, keep the `n` pairs sorted by the criterion (stable).
fn minimal_maximal_by_assoc(
  pairs: &[(Expr, Expr)],
  func: &Expr,
  n: Option<i128>,
  maximal: bool,
) -> Result<Expr, InterpreterError> {
  if pairs.is_empty() {
    return Ok(Expr::Association(vec![]));
  }
  // (key, value, criterion = func[value])
  let keyed: Vec<((Expr, Expr), Expr)> = pairs
    .iter()
    .map(|(k, v)| Ok(((k.clone(), v.clone()), apply_func_ast(func, v)?)))
    .collect::<Result<_, InterpreterError>>()?;

  if let Some(n_val) = n {
    let mut indexed: Vec<(usize, &Expr)> =
      keyed.iter().enumerate().map(|(i, (_, c))| (i, c)).collect();
    crate::functions::list_helpers_ast::stable_sort_by(
      &mut indexed,
      |(_, a), (_, b)| {
        if maximal {
          by_key_cmp(b, a)
        } else {
          by_key_cmp(a, b)
        }
      },
    );
    let take = (n_val.max(0) as usize).min(keyed.len());
    let result: Vec<(Expr, Expr)> = indexed
      .into_iter()
      .take(take)
      .map(|(i, _)| keyed[i].0.clone())
      .collect();
    Ok(Expr::Association(result))
  } else {
    let extreme = keyed
      .iter()
      .map(|(_, c)| c)
      .min_by(|a, b| {
        if maximal {
          by_key_cmp(b, a)
        } else {
          by_key_cmp(a, b)
        }
      })
      .cloned();
    let result: Vec<(Expr, Expr)> = match extreme {
      Some(ex) => {
        let ex_str = expr_to_string(&ex);
        keyed
          .into_iter()
          .filter(|(_, c)| expr_to_string(c) == ex_str)
          .map(|(kv, _)| kv)
          .collect()
      }
      None => vec![],
    };
    Ok(Expr::Association(result))
  }
}

pub fn minimal_by_ast(
  list: &Expr,
  func: &Expr,
  n: Option<i128>,
) -> Result<Expr, InterpreterError> {
  // Association form: rank by f applied to each value, return an association.
  if let Expr::Association(pairs) = list {
    return minimal_maximal_by_assoc(pairs, func, n, false);
  }
  let items = match list {
    Expr::List(items) if !items.is_empty() => items,
    Expr::List(_) => return Ok(Expr::List(vec![].into())),
    _ => {
      let mut args = vec![list.clone(), func.clone()];
      if let Some(nv) = n {
        args.push(Expr::Integer(nv));
      }
      return Ok(call("MinimalBy", args));
    }
  };

  let keyed: Vec<(Expr, Expr)> = items
    .iter()
    .map(|item| {
      let key = apply_func_ast(func, item)?;
      Ok((item.clone(), key))
    })
    .collect::<Result<_, InterpreterError>>()?;

  if let Some(n_val) = n {
    // Sort by key ascending, take n elements
    let mut indexed: Vec<(usize, &Expr)> =
      keyed.iter().enumerate().map(|(i, (_, k))| (i, k)).collect();
    crate::functions::list_helpers_ast::stable_sort_by(
      &mut indexed,
      |(_, a), (_, b)| by_key_cmp(a, b),
    );
    let take = (n_val as usize).min(keyed.len());
    let result: Vec<Expr> = indexed
      .into_iter()
      .take(take)
      .map(|(i, _)| keyed[i].0.clone())
      .collect();
    Ok(Expr::List(result.into()))
  } else {
    let min_key = keyed
      .iter()
      .map(|(_, k)| k)
      .min_by(|a, b| by_key_cmp(a, b))
      .cloned();

    if let Some(min_k) = min_key {
      let min_str = expr_to_string(&min_k);
      let result: Vec<Expr> = keyed
        .into_iter()
        .filter(|(_, k)| expr_to_string(k) == min_str)
        .map(|(item, _)| item)
        .collect();
      Ok(Expr::List(result.into()))
    } else {
      Ok(Expr::List(vec![].into()))
    }
  }
}

/// MaximalBy[list, f] - Returns all elements that maximize f
/// MaximalBy[list, f, n] - Returns the n elements with largest f values
pub fn maximal_by_ast(
  list: &Expr,
  func: &Expr,
  n: Option<i128>,
) -> Result<Expr, InterpreterError> {
  // Association form: rank by f applied to each value, return an association.
  if let Expr::Association(pairs) = list {
    return minimal_maximal_by_assoc(pairs, func, n, true);
  }
  let items = match list {
    Expr::List(items) if !items.is_empty() => items,
    Expr::List(_) => return Ok(Expr::List(vec![].into())),
    _ => {
      let mut args = vec![list.clone(), func.clone()];
      if let Some(nv) = n {
        args.push(Expr::Integer(nv));
      }
      return Ok(call("MaximalBy", args));
    }
  };

  let keyed: Vec<(Expr, Expr)> = items
    .iter()
    .map(|item| {
      let key = apply_func_ast(func, item)?;
      Ok((item.clone(), key))
    })
    .collect::<Result<_, InterpreterError>>()?;

  if let Some(n_val) = n {
    // Sort by key descending, take n elements
    let mut indexed: Vec<(usize, &Expr)> =
      keyed.iter().enumerate().map(|(i, (_, k))| (i, k)).collect();
    crate::functions::list_helpers_ast::stable_sort_by(
      &mut indexed,
      |(_, a), (_, b)| by_key_cmp(b, a),
    );
    let take = (n_val as usize).min(keyed.len());
    let result: Vec<Expr> = indexed
      .into_iter()
      .take(take)
      .map(|(i, _)| keyed[i].0.clone())
      .collect();
    Ok(Expr::List(result.into()))
  } else {
    let max_key = keyed
      .iter()
      .map(|(_, k)| k)
      .max_by(|a, b| by_key_cmp(a, b))
      .cloned();

    if let Some(max_k) = max_key {
      let max_str = expr_to_string(&max_k);
      let result: Vec<Expr> = keyed
        .into_iter()
        .filter(|(_, k)| expr_to_string(k) == max_str)
        .map(|(item, _)| item)
        .collect();
      Ok(Expr::List(result.into()))
    } else {
      Ok(Expr::List(vec![].into()))
    }
  }
}

/// AST-based Sort: sort a list.
/// Whether `e` is an atomic argument for which list functions emit
/// `::normal` (numbers, strings, symbols, constants). Lists, function calls,
/// and associations are nonatomic and operable. Rational and Complex are
/// atoms despite their FunctionCall storage (AtomQ[5/3] = True), so list
/// functions must not operate on their internal arguments.
pub fn is_atomic_arg(e: &Expr) -> bool {
  matches!(
    e,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(_, _)
      | Expr::String(_)
      | Expr::Identifier(_)
      | Expr::Constant(_)
  ) || matches!(e, Expr::FunctionCall { name, args }
      if (name == "Rational" || name == "Complex") && args.len() == 2)
    || crate::functions::predicate_ast::is_complex_number(e)
}

/// Emit `<F>::normal: Nonatomic expression expected at position 1 in <call>.`,
/// matching wolframscript for list functions applied to an atom. The call
/// renders in 2D OutputForm — a rational argument spans three lines with the
/// message text on the baseline, exactly as wolframscript prints it.
pub fn emit_nonatomic_normal_message(name: &str, args: &[Expr]) {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{name}::normal: Nonatomic expression expected at position 1 in "),
    &unevaluated(name, args),
    ".",
  ));
}

/// Purely lexicographic comparison: unlike canonical `Sort`, lists are
/// compared element by element (shorter lists are a tie-break, not pulled to
/// the front), so `{2}` sorts between `{1, 9}` and `{3}`. Non-list expressions
/// fall back to the canonical order.
fn lexicographic_cmp(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  if let (Expr::List(la), Expr::List(lb)) = (a, b) {
    for (ai, bi) in la.iter().zip(lb.iter()) {
      let ord = lexicographic_cmp(ai, bi);
      if ord != std::cmp::Ordering::Equal {
        return ord;
      }
    }
    return la.len().cmp(&lb.len());
  }
  canonical_cmp(a, b)
}

/// `LexicographicSort[list]` — sort by the purely lexicographic order.
pub fn lexicographic_sort_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  match list {
    Expr::List(items) => {
      let mut sorted = items.clone();
      crate::functions::list_helpers_ast::stable_sort_by(
        &mut sorted,
        lexicographic_cmp,
      );
      Ok(Expr::List(sorted))
    }
    _ => sort_ast(list),
  }
}

pub fn sort_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  match list {
    // All machine reals, or all machine integers: canonical order is
    // numeric order (stable for equal values), compared without the
    // general comparator's dispatch.
    Expr::List(items) if items.iter().all(|e| matches!(e, Expr::Real(_))) => {
      let mut values: Vec<f64> = items
        .iter()
        .map(|e| match e {
          Expr::Real(r) => *r,
          _ => unreachable!(),
        })
        .collect();
      values
        .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
      Ok(Expr::List(values.into_iter().map(Expr::Real).collect()))
    }
    Expr::List(items)
      if items.iter().all(|e| matches!(e, Expr::Integer(_))) =>
    {
      let mut values: Vec<i128> = items
        .iter()
        .map(|e| match e {
          Expr::Integer(n) => *n,
          _ => unreachable!(),
        })
        .collect();
      values.sort_unstable();
      Ok(Expr::List(values.into_iter().map(Expr::Integer).collect()))
    }
    Expr::List(items) => {
      let mut sorted = items.clone();
      crate::functions::list_helpers_ast::stable_sort_by(
        &mut sorted,
        canonical_cmp,
      );
      Ok(Expr::List(sorted))
    }
    Expr::Association(pairs) => {
      let mut sorted = pairs.clone();
      crate::functions::list_helpers_ast::stable_sort_by(
        &mut sorted,
        |a, b| canonical_cmp(&a.1, &b.1),
      );
      Ok(Expr::Association(sorted))
    }
    // Rational/Complex are atoms — their internal args must not sort
    // (Sort[5/3] emits Sort::normal, it does not become 3/5).
    Expr::FunctionCall { name, args } if !is_atomic_arg(list) => {
      let mut sorted = args.clone();
      crate::functions::list_helpers_ast::stable_sort_by(
        &mut sorted,
        canonical_cmp,
      );
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: sorted,
      })
    }
    // `Blank[h]` has at most one part, and `Pattern[x, Blank[…]]` already
    // puts its symbol first: a pattern is its own sorted form.
    Expr::Pattern { .. } => Ok(list.clone()),
    other => {
      if is_atomic_arg(other) {
        emit_nonatomic_normal_message("Sort", std::slice::from_ref(other));
      }
      Ok(call1("Sort", list.clone()))
    }
  }
}

/// OrderedQ[list] - Tests if a list is in sorted (non-decreasing) order
pub fn ordered_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "OrderedQ expects exactly 1 argument".into(),
    ));
  }

  if let Expr::List(items) = &args[0] {
    if items.len() <= 1 {
      return Ok(bool_expr(true));
    }
    for i in 0..items.len() - 1 {
      if !expr_le(&items[i], &items[i + 1]) {
        return Ok(bool_expr(false));
      }
    }
    Ok(bool_expr(true))
  } else {
    Ok(unevaluated("OrderedQ", args))
  }
}

/// Compare two Expr values for canonical ordering.
/// Returns 1 if a < b, -1 if a > b, 0 if equal (Wolfram Order convention).
pub fn compare_exprs(a: &Expr, b: &Expr) -> i64 {
  use crate::functions::math_ast::try_eval_to_f64_with_infinity;
  if let Some(order) = atomic_object_order(a, b) {
    return match order {
      std::cmp::Ordering::Less => 1,
      std::cmp::Ordering::Greater => -1,
      std::cmp::Ordering::Equal => 0,
    };
  }
  if matches!((a, b), (Expr::Function { .. }, Expr::Function { .. })) {
    return canonical_cmp(a, b).reverse() as i64;
  }
  let (ra, rb) = (rule_as_call(a), rule_as_call(b));
  if ra.is_some() || rb.is_some() {
    return compare_exprs(ra.as_ref().unwrap_or(a), rb.as_ref().unwrap_or(b));
  }
  // Two calls of the same non-built-in head: none of the special cases
  // below concern them, and they end up comparing argument by argument.
  if let (
    Expr::FunctionCall { name: na, args: aa },
    Expr::FunctionCall { name: nb, args: ab },
  ) = (a, b)
    && na == nb
    && crate::functions::math_ast::canonical_polynomial::is_plain_symbol(na)
  {
    return compare_same_head_args(aa, ab);
  }
  // Two calls with compound heads (`h[f[a]][x]`, `f'[a]`) order by their
  // heads first, then by their arguments.
  if let (Some((ha, aa)), Some((hb, ab))) =
    (compound_head_view(a), compound_head_view(b))
  {
    let ord = compare_exprs(&ha, &hb);
    if ord != 0 {
      return ord;
    }
    return compare_same_head_args(aa, ab);
  }
  let (sa, sb) = (slot_as_call(a), slot_as_call(b));
  if sa.is_some() || sb.is_some() {
    return compare_exprs(sa.as_ref().unwrap_or(a), sb.as_ref().unwrap_or(b));
  }
  // ByteArray vs ByteArray: compare by decoded byte payload, not by the
  // wrapping `ByteArray["<base64>"]` string. wolframscript:
  //   Order[ByteArray[{1, 99}], ByteArray[{2, 0}]] = 1
  // because the first byte 1 < 2.
  if let (Some(a_bytes), Some(b_bytes)) =
    (decode_byte_array(a), decode_byte_array(b))
  {
    return match a_bytes.as_slice().cmp(b_bytes.as_slice()) {
      std::cmp::Ordering::Less => 1,
      std::cmp::Ordering::Greater => -1,
      std::cmp::Ordering::Equal => 0,
    };
  }
  // Only NUMBER LITERALS compare by value — symbolic constants (Pi, E)
  // and numeric composites (2*Pi, Sqrt[2]) sort structurally after all
  // numbers in Wolfram's canonical order (Sort[{Pi, 7}] = {7, Pi}).
  // Complex literals order by real part, then imaginary magnitude and sign
  // (Sort[{I, -I, 1, 1 + I}] = {-I, I, 1, 1 + I}).
  let literal_parts = |e: &Expr| -> Option<(f64, f64)> {
    match e {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..) => {
        try_eval_to_f64_with_infinity(e).map(|v| (v, 0.0))
      }
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        try_eval_to_f64_with_infinity(e).map(|v| (v, 0.0))
      }
      _ if crate::functions::predicate_ast::is_complex_number(e) => {
        crate::functions::math_ast::try_extract_complex_float(e)
      }
      _ => None,
    }
  };
  let a_lit = literal_parts(a);
  let b_lit = literal_parts(b);
  if let (Some((ar, ai)), Some((br, bi))) = (a_lit, b_lit) {
    if ar != br {
      return if ar < br { 1 } else { -1 };
    }
    if ai.abs() != bi.abs() {
      return if ai.abs() < bi.abs() { 1 } else { -1 };
    }
    if ai != bi {
      return if ai < bi { 1 } else { -1 };
    }
    // Numerically equal number atoms tie-break by type: Integer
    // before Real before Rational. wolframscript: Sort[{1., 1}] =
    // {1, 1.} and Sort[{3/2, 1.5}] = {1.5, 3/2}.
    let type_rank = |e: &Expr| -> Option<i64> {
      match e {
        Expr::Integer(_) | Expr::BigInteger(_) => Some(0),
        Expr::Real(_) | Expr::BigFloat(..) => Some(1),
        Expr::FunctionCall { name, args }
          if name == "Rational" && args.len() == 2 =>
        {
          Some(2)
        }
        _ => None,
      }
    };
    return match (type_rank(a), type_rank(b)) {
      (Some(ra), Some(rb)) if ra < rb => 1,
      (Some(ra), Some(rb)) if ra > rb => -1,
      _ => 0,
    };
  }
  // Numbers come before non-numbers
  if a_lit.is_some() {
    return 1;
  }
  if b_lit.is_some() {
    return -1;
  }
  // Directed infinities (Infinity, -Infinity, ComplexInfinity) order as
  // their DirectedInfinity[...] head: after symbols, among composites,
  // with -Infinity before Infinity (Sort[{-Infinity, 5}] = {5, -Infinity}).
  let normalize_infinity = |e: &Expr| -> Option<Expr> {
    if matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedInfinity")
    {
      return None; // already in canonical form
    }
    if !crate::functions::predicate_ast::is_directed_infinity(e) {
      return None;
    }
    let dir = if matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity")
    {
      vec![]
    } else if crate::functions::math_ast::is_neg_infinity(e) {
      vec![Expr::Integer(-1)]
    } else {
      vec![Expr::Integer(1)]
    };
    Some(call("DirectedInfinity", dir))
  };
  let a_inf = normalize_infinity(a);
  let b_inf = normalize_infinity(b);
  if a_inf.is_some() || b_inf.is_some() {
    return compare_exprs(
      a_inf.as_ref().unwrap_or(a),
      b_inf.as_ref().unwrap_or(b),
    );
  }

  // A power of a sum against another sum compares its base with that sum
  // (the power last on a tie): Sort[{(1 - x)^2, -1 + x}] keeps the power
  // first, since 1 - x orders before -1 + x.
  {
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
    let sum_power_base = |e: &Expr| -> Option<Expr> {
      let (base, _) = power_parts(e)?;
      is_sum(&base).then_some(base)
    };
    match (sum_power_base(a), sum_power_base(b)) {
      (Some(base), None) if is_sum(b) => {
        let r = compare_exprs(&base, b);
        return if r != 0 { r } else { -1 };
      }
      (None, Some(base)) if is_sum(a) => {
        let r = compare_exprs(a, &base);
        return if r != 0 { r } else { 1 };
      }
      _ => {}
    }
  }

  // Two Lists: Wolfram's canonical order compares expressions with the same
  // head by length first, then element by element — so `{2}` and `{3}` (each
  // length 1) precede `{1, 2}` (length 2). Without this, Lists fell through to
  // a lexicographic string comparison that ordered `{1, 2}` first.
  if let (Expr::List(la), Expr::List(lb)) = (a, b) {
    match la.len().cmp(&lb.len()) {
      std::cmp::Ordering::Less => return 1,
      std::cmp::Ordering::Greater => return -1,
      std::cmp::Ordering::Equal => {}
    }
    for (ai, bi) in la.iter().zip(lb.iter()) {
      let ord = compare_exprs(ai, bi);
      if ord != 0 {
        return ord;
      }
    }
    return 0;
  }

  // Lists are List-headed calls against ordinary function calls. Reuse
  // Sort's structural comparison instead of comparing their printed braces.
  if matches!(a, Expr::List(_)) && is_plain_func_call(b)
    || matches!(b, Expr::List(_)) && is_plain_func_call(a)
  {
    return match canonical_cmp(a, b) {
      std::cmp::Ordering::Less => 1,
      std::cmp::Ordering::Equal => 0,
      std::cmp::Ordering::Greater => -1,
    };
  }

  // A complex linear leading coefficient uses the same coefficient
  // comparison as Sort when its sum is compared with a monomial.
  for (sum, monomial, reverse) in [(a, b, false), (b, a, true)] {
    if let Some(terms) = sum_terms_list(sum)
      && terms
        .last()
        .is_some_and(|lead| numeric_coeff_and_rest_expr(lead).0.1 != 0.0)
      && let Some(ord) = linear_sum_vs_monomial(&terms, monomial)
    {
      let order = match ord {
        std::cmp::Ordering::Less => 1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => -1,
      };
      return if reverse { -order } else { order };
    }
  }
  // Two sums: like products, Wolfram compares them from their LAST term
  // backwards, so the leading (highest) terms decide and the constant only
  // breaks a tie — Order[-3 + x^2, 3 + x] = -1 (x < x^2), Order[2 + x^3,
  // 1 + x^4] = 1, Order[3 + x^5, 1 + x + x^2] = -1 (element-wise beats the
  // shorter length). A sum that runs out of terms first comes first:
  // Order[x + x^2, 1 + x + x^2] = 1. All wolframscript-verified.
  if let (Some(ta), Some(tb)) =
    (plus_terms_for_order(a), plus_terms_for_order(b))
  {
    let mut i = ta.len();
    let mut j = tb.len();
    while i > 0 && j > 0 {
      let ord = compare_exprs(ta[i - 1], tb[j - 1]);
      if ord != 0 {
        return ord;
      }
      i -= 1;
      j -= 1;
    }
    if i != j {
      return if i < j { 1 } else { -1 };
    }
    return 0;
  }

  // Wolfram's canonical order compares terms with their number-literal
  // coefficients stripped first — Order[2*Sqrt[2], Sqrt[11]] = 1 because
  // Sqrt[2] < Sqrt[11], Order[-Sqrt[11], 2*Sqrt[6]] = -1 — and only breaks
  // a tie on the symbolic part by the coefficients, ascending:
  // Order[-6*x^2, -5*x^2] = 1, Order[-x, x] = 1, Order[2*x, x] = -1
  // (all wolframscript-verified).
  {
    let (ca, ra) = numeric_coeff_and_rest_expr(a);
    let (cb, rb) = numeric_coeff_and_rest_expr(b);
    if ra.is_some() || rb.is_some() {
      let ord =
        compare_exprs(ra.as_deref().unwrap_or(a), rb.as_deref().unwrap_or(b));
      if ord != 0 {
        return ord;
      }
      if ca != cb {
        let ka = (ca.0, ca.1.abs(), ca.1);
        let kb = (cb.0, cb.1.abs(), cb.1);
        return if ka < kb { 1 } else { -1 };
      }
      // Coefficient and symbolic part both tie (e.g. 2*x vs 2.*x): fall
      // through so the structural comparison below can still distinguish
      // numerically-equal-but-distinct coefficient types.
    }
  }

  // A leading factor that is not a number literal behaves like a coefficient
  // too, products comparing from their last factor backwards:
  // Order[(a + b)*x, a*x] = -1 because the tie on x falls to a vs a + b.
  let (fa, fb) = (times_factors_for_order(a), times_factors_for_order(b));
  if fa.is_some() || fb.is_some() {
    let single_a = [a];
    let single_b = [b];
    let fa = fa.unwrap_or_else(|| single_a.to_vec());
    let fb = fb.unwrap_or_else(|| single_b.to_vec());
    let mut i = fa.len();
    let mut j = fb.len();
    while i > 0 && j > 0 {
      let ord = compare_exprs(fa[i - 1], fb[j - 1]);
      if ord != 0 {
        return ord;
      }
      i -= 1;
      j -= 1;
    }
    if i != j {
      return if i < j { 1 } else { -1 };
    }
  }

  // Two powers of integer or rational bases with numeric exponents compare
  // by base ascending, then exponent ascending: Order[Sqrt[2], Sqrt[11]] = 1,
  // Order[2^(1/3), Sqrt[2]] = 1, Order[Sqrt[5/3], Sqrt[3]] = 1 (all
  // wolframscript-verified). The string comparisons below would order
  // "11" before "2" lexicographically.
  if let (Some((ba, ea)), Some((bb, eb))) =
    (int_base_power(a), int_base_power(b))
  {
    match ratio_cmp(ba, bb) {
      std::cmp::Ordering::Equal => {}
      std::cmp::Ordering::Less => return 1,
      std::cmp::Ordering::Greater => return -1,
    }
    if ea != eb {
      return if ea < eb { 1 } else { -1 };
    }
    return 0;
  }

  // A power of a number compares by its base first, and a number precedes
  // everything that is not one — so it sorts ahead of every symbol, string
  // or compound, and two such powers of the same base compare by exponent:
  // Sort[{E, "s", 2^x, Sqrt[2]}] = {Sqrt[2], 2^x, s, E}
  // (wolframscript-verified).
  {
    match (number_base_power(a), number_base_power(b)) {
      (Some(_), None) => return 1,
      (None, Some(_)) => return -1,
      (Some((ba, ea)), Some((bb, eb))) => {
        let ord = compare_exprs(&ba, &bb);
        if ord != 0 {
          return ord;
        }
        let ord = compare_exprs(&ea, &eb);
        if ord != 0 {
          return ord;
        }
      }
      (None, None) => {}
    }
  }

  // Associations precede other nonnumeric expressions. Compare entries
  // lexicographically in insertion order, with delayed entries first, then
  // keys and values; a shared prefix precedes its extension.
  match (a, b) {
    (Expr::Association(aa), Expr::Association(ab)) => {
      fn entry<'a>(key: &Expr, value: &'a Expr) -> (bool, &'a Expr) {
        if let Expr::RuleDelayed {
          pattern,
          replacement,
        } = value
          && crate::syntax::assoc_marker_matches(key, pattern)
        {
          (true, replacement)
        } else {
          (false, value)
        }
      }
      for ((ka, va), (kb, vb)) in aa.iter().zip(ab) {
        let (da, va) = entry(ka, va);
        let (db, vb) = entry(kb, vb);
        if da != db {
          return if da { 1 } else { -1 };
        }
        let key_order = compare_exprs(ka, kb);
        if key_order != 0 {
          return key_order;
        }
        let value_order = compare_exprs(va, vb);
        if value_order != 0 {
          return value_order;
        }
      }
      return match aa.len().cmp(&ab.len()) {
        std::cmp::Ordering::Less => 1,
        std::cmp::Ordering::Greater => -1,
        std::cmp::Ordering::Equal => 0,
      };
    }
    (Expr::Association(_), _) => return 1,
    (_, Expr::Association(_)) => return -1,
    _ => {}
  }

  // Powers with the same symbolic base compare by exponent, canonically:
  // Order[E^(-2*t), E^(-1/9*t^2)] = 1 because the exponent -2*t precedes
  // -1/9*t^2 (degree ascending; wolframscript-verified). The string
  // comparison below would order "E^(-1/9*t^2)" first on '1' < '2'.
  if let (Some((ba, ea)), Some((bb, eb))) = (power_parts(a), power_parts(b))
    && expr_to_string(&ba) == expr_to_string(&bb)
  {
    let ord = compare_exprs(&ea, &eb);
    if ord != 0 {
      return ord;
    }
  }

  // A power against a string, or a power of a string against any atom,
  // orders by base and then exponent (the atom being itself^1), with the
  // bases compared by the one string order. The rendered-form comparison
  // below quotes strings, so it disagreed with the string-to-string order
  // and made the order intransitive: Sort's comparator then panicked on a
  // product of strings and their powers.
  for (p, atom, sign) in [(a, b, 1), (b, a, -1)] {
    if let Some((base, exp)) = power_parts(p)
      && is_atom_expr(atom)
      && (matches!(atom, Expr::String(_)) || matches!(base, Expr::String(_)))
    {
      let ord = compare_exprs(&base, atom);
      let ord = if ord != 0 {
        ord
      } else {
        compare_exprs(&exp, &Expr::Integer(1))
      };
      return sign * ord;
    }
  }

  // Wolfram canonical ordering: symbols and compounds are compared structurally
  // Classification: atom-like (atoms, constants, powers) sort before function calls
  let a_is_atom = is_atom_expr(a);
  let b_is_atom = is_atom_expr(b);
  let a_is_power = is_power_expr(a);
  let b_is_power = is_power_expr(b);
  let a_is_func_call = !a_is_atom && !a_is_power && is_plain_func_call(a);
  let b_is_func_call = !b_is_atom && !b_is_power && is_plain_func_call(b);
  // Patterns (`_Symbol`, `x_`, `x_Integer`, etc.) sort like function calls
  // for canonical-order purposes: an atom always comes before a Pattern,
  // matching wolframscript's `Sort[{a, _Symbol, _Integer}]` =
  // `{a, _Integer, _Symbol}`.
  let a_is_pattern = matches!(a, Expr::Pattern { .. });
  let b_is_pattern = matches!(b, Expr::Pattern { .. });

  // Atoms and powers always sort before plain function calls
  let a_is_atom_like = a_is_atom || a_is_power;
  let b_is_atom_like = b_is_atom || b_is_power;
  let a_is_compound = a_is_func_call || a_is_pattern;
  let b_is_compound = b_is_func_call || b_is_pattern;

  if a_is_atom_like && b_is_compound {
    1 // atom/power always before function call / pattern
  } else if a_is_compound && b_is_atom_like {
    -1 // function call / pattern always after atom/power
  } else {
    // Same category: use standard ordering
    match (a_is_atom, b_is_atom) {
      (true, true) => {
        if let (Expr::String(x), Expr::String(y)) = (a, b) {
          return wolfram_string_order(x, y);
        }
        // Both atoms: alphabetical comparison
        let a_str = expr_to_string(a);
        let b_str = expr_to_string(b);
        rendered_form_order(&a_str, &b_str)
      }
      (true, false) => {
        // Atom vs compound: compare atom with compound's sort key
        // Special case: Plus[neg, atom] with same atom sorts before the atom
        // (Wolfram: (-3+x)*x not x*(-3+x))
        if crate::functions::additive_is_neg_const_plus_ident(b, a) {
          return -1; // compound (Plus) comes before atom
        }
        // A sum whose highest canonical term is the NEGATED atom sorts
        // before the atom (coefficient -1 < 1 on the tied term), matching
        // wolframscript: Gamma[a - s]*Gamma[s], but Gamma[s]*Gamma[2 + s].
        if sum_highest_term_negates(b, a) {
          return -1;
        }
        let b_key = expr_sort_key(b);
        let a_str = expr_to_string(a);
        let cmp = rendered_form_order(&a_str, &b_key);
        if cmp == 0 {
          1 // atom comes before compound with same key
        } else {
          cmp
        }
      }
      (false, true) => {
        // Compound vs atom: reverse of above
        if crate::functions::additive_is_neg_const_plus_ident(a, b) {
          return 1; // compound (Plus) comes before atom
        }
        if sum_highest_term_negates(a, b) {
          return 1;
        }
        let a_key = expr_sort_key(a);
        let b_str = expr_to_string(b);
        let cmp = rendered_form_order(&a_key, &b_str);
        if cmp == 0 {
          -1 // compound comes after atom with same key
        } else {
          cmp
        }
      }
      (false, false) => {
        // Same-head plain function calls: compare arguments structurally.
        // This matches Wolfram's canonical ordering, e.g. Cos[x] before
        // Cos[Cos[x]] (because x < Cos[x] — atoms precede function calls).
        if let (
          Expr::FunctionCall { name: na, args: aa },
          Expr::FunctionCall { name: nb, args: ab },
        ) = (a, b)
          && na == nb
          && a_is_func_call
          && b_is_func_call
        {
          return compare_same_head_args(aa, ab);
        }
        // Both compounds: compare sort keys, then by full string
        let a_key = expr_sort_key(a);
        let b_key = expr_sort_key(b);
        let cmp = rendered_form_order(&a_key, &b_key);
        if cmp != 0 {
          return cmp;
        }
        // Identical expressions tie without being formatted.
        if crate::evaluator::pattern_matching::expr_equal(a, b) {
          return 0;
        }
        let a_str = order_string(a);
        let b_str = order_string(b);
        rendered_form_order(&a_str, &b_str)
      }
    }
  }
}

/// A call whose head is itself compound, as `(head, arguments)`. The
/// single-index `Derivative[n][f][args…]` is held flat as
/// `Derivative[n, f, args…]`, and is seen here as its curried shape.
fn compound_head_view(e: &Expr) -> Option<(Expr, &[Expr])> {
  match e {
    Expr::CurriedCall { func, args } => Some((func.as_ref().clone(), args)),
    Expr::FunctionCall { name, args } if name == "Derivative" => {
      match args.len() {
        2 => Some((
          Expr::FunctionCall {
            name: name.clone(),
            args: vec![args[0].clone()].into(),
          },
          &args[1..],
        )),
        n if n >= 3 => Some((
          Expr::CurriedCall {
            func: Box::new(Expr::FunctionCall {
              name: name.clone(),
              args: vec![args[0].clone()].into(),
            }),
            args: vec![args[1].clone()],
          },
          &args[2..],
        )),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Two calls with the same head order by argument count first, then argument
/// by argument (Wolfram: f[3] precedes f[1, 2]).
fn compare_same_head_args(aa: &[Expr], ab: &[Expr]) -> i64 {
  match aa.len().cmp(&ab.len()) {
    std::cmp::Ordering::Less => return 1,
    std::cmp::Ordering::Greater => return -1,
    std::cmp::Ordering::Equal => {}
  }
  for (ai, bi) in aa.iter().zip(ab.iter()) {
    let ord = compare_exprs(ai, bi);
    if ord != 0 {
      return ord;
    }
  }
  0
}

/// The full string two otherwise tied compound expressions are ordered by.
/// An `InterpolatingFunction[…]` head spells out every tabulated point, so
/// ordering `H[t] xA[t]` after substituting NDSolve results would format
/// thousands of numbers per comparison; a digest of the data stands in for
/// them, which still tells two different functions apart.
fn order_string(e: &Expr) -> String {
  if let Expr::CurriedCall { func, args } = e
    && let Expr::FunctionCall { name, args: fargs } = func.as_ref()
    && name == "InterpolatingFunction"
  {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    fargs.len().hash(&mut hasher);
    for part in fargs {
      hash_numeric_tree(part, &mut hasher);
    }
    let call_args = args.iter().map(order_string).collect::<Vec<_>>();
    return format!(
      "InterpolatingFunction[<{:016x}>][{}]",
      hasher.finish(),
      call_args.join(", ")
    );
  }
  expr_to_string(e)
}

fn hash_numeric_tree(e: &Expr, hasher: &mut impl std::hash::Hasher) {
  use std::hash::Hash;
  match e {
    Expr::Integer(n) => n.hash(hasher),
    Expr::Real(x) => x.to_bits().hash(hasher),
    Expr::List(items) => {
      items.len().hash(hasher);
      for item in items {
        hash_numeric_tree(item, hasher);
      }
    }
    other => expr_to_string(other).hash(hasher),
  }
}

/// A power of an integer base with a numeric exponent — Sqrt[2],
/// 2^(1/3), Power[5, -1] — as `(base, exponent)`. These compare by base
/// ascending then exponent ascending in Wolfram's canonical order.
fn int_base_power(e: &Expr) -> Option<((i128, i128), f64)> {
  use crate::functions::math_ast::try_eval_to_f64_with_infinity;
  let (base, exp) = match e {
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => (
      args[0].clone(),
      call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
    ),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (args[0].clone(), args[1].clone())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => ((**left).clone(), (**right).clone()),
    _ => return None,
  };
  // Bases may be integers or rationals — Sort[{Sqrt[3], Sqrt[5/3]}] =
  // {Sqrt[5/3], Sqrt[3]} because 5/3 < 3. Normalized to den > 0.
  let b = match &base {
    Expr::Integer(b) => (*b, 1),
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
          if *d < 0 {
            (-n, -d)
          } else {
            (*n, *d)
          }
        }
        _ => return None,
      }
    }
    _ => return None,
  };
  let e = try_eval_to_f64_with_infinity(&exp)?;
  Some((b, e))
}

/// Order two powers of integer/rational bases with numeric exponents by
/// base ascending, then exponent ascending — Wolfram's canonical order for
/// numeric radicals (Order[Sqrt[5/3], Sqrt[3]] = 1, Order[2^(1/3),
/// Sqrt[2]] = 1). None unless both expressions are such powers.
pub fn numeric_base_power_cmp(
  a: &Expr,
  b: &Expr,
) -> Option<std::cmp::Ordering> {
  let (ba, ea) = int_base_power(a)?;
  let (bb, eb) = int_base_power(b)?;
  Some(
    ratio_cmp(ba, bb)
      .then(ea.partial_cmp(&eb).unwrap_or(std::cmp::Ordering::Equal)),
  )
}

/// Compare two exact rationals `(num, den)` with positive denominators by
/// cross-multiplication, falling back to f64 on i128 overflow.
fn ratio_cmp(a: (i128, i128), b: (i128, i128)) -> std::cmp::Ordering {
  if let (Some(l), Some(r)) = (a.0.checked_mul(b.1), b.0.checked_mul(a.1)) {
    l.cmp(&r)
  } else {
    let l = a.0 as f64 / a.1 as f64;
    let r = b.0 as f64 / b.1 as f64;
    l.partial_cmp(&r).unwrap_or(std::cmp::Ordering::Equal)
  }
}

/// Decompose a power expression — Power[b, e] (either Expr shape) or
/// Sqrt[b] — into `(base, exponent)`. Non-power expressions yield None.
/// `(base, exponent)` of a power whose base is an integer or rational.
fn number_base_power(e: &Expr) -> Option<(Expr, Expr)> {
  power_parts(e).filter(|(base, _)| {
    matches!(base, Expr::Integer(_) | Expr::BigInteger(_))
      || matches!(base, Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2)
      // An exact complex number too: `Sort[{2^n, I^n}]` is `{I^n, 2^n}`.
      || crate::functions::math_ast::try_extract_complex_exact(base)
        .is_some_and(|(_, (im, _))| im != 0)
  })
}

/// The base of a power (`Power[b, e]`, `b^e`, `Sqrt[b]`), borrowed.
fn power_base_ref(e: &Expr) -> Option<&Expr> {
  match e {
    Expr::FunctionCall { name, args }
      if (name == "Sqrt" && args.len() == 1)
        || (name == "Power" && args.len() == 2) =>
    {
      Some(&args[0])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      ..
    } => Some(left),
    _ => None,
  }
}

fn power_parts(e: &Expr) -> Option<(Expr, Expr)> {
  match e {
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some((
        args[0].clone(),
        call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
      ))
    }
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some(((**left).clone(), (**right).clone())),
    _ => None,
  }
}

/// Split a term into its leading number-literal coefficient and the
/// remaining symbolic factors. Returns `((re, im), Some(rest))` when a
/// literal coefficient (or unary minus) was actually stripped, and
/// `((1.0, 0.0), None)` when the term carries no literal coefficient — so
/// callers can tell `x` (nothing stripped) apart from `1.0*x`. Imaginary
/// coefficients count as literals so that `-I x` sorts between `-x` and
/// `I x` the way number literals themselves do.
fn numeric_coeff_and_rest_expr(
  e: &Expr,
) -> ((f64, f64), Option<std::borrow::Cow<'_, Expr>>) {
  use crate::functions::math_ast::try_eval_to_f64_with_infinity;
  use std::borrow::Cow;
  let literal = |x: &Expr| -> Option<(f64, f64)> {
    match x {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..) => {
        try_eval_to_f64_with_infinity(x).map(|v| (v, 0.0))
      }
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        try_eval_to_f64_with_infinity(x).map(|v| (v, 0.0))
      }
      Expr::Identifier(s) | Expr::Constant(s) if s == "I" => Some((0.0, 1.0)),
      Expr::FunctionCall { name, args }
        if name == "Complex" && args.len() == 2 =>
      {
        crate::functions::math_ast::try_extract_complex_float(x)
      }
      _ if crate::functions::predicate_ast::is_complex_number(x) => {
        crate::functions::math_ast::try_extract_complex_float(x)
      }
      _ => None,
    }
  };
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let ((cr, ci), r) = numeric_coeff_and_rest_expr(operand);
      ((-cr, -ci), Some(r.unwrap_or(Cow::Borrowed(&**operand))))
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      // Every literal factor joins the coefficient, so `-I x` compares as
      // coefficient -I against `x` rather than leaving `I x` in the
      // symbolic part.
      // The symbolic factors are only borrowed: a lone one is the rest
      // itself, and only several are cloned into a new product.
      let mut coeff = (1.0, 0.0);
      let mut rest: Vec<&Expr> = Vec::new();
      let mut stripped = false;
      for arg in args {
        if let Some((r, i)) = literal(arg) {
          coeff = (coeff.0 * r - coeff.1 * i, coeff.0 * i + coeff.1 * r);
          stripped = true;
        } else {
          rest.push(arg);
        }
      }
      if stripped && !rest.is_empty() {
        let rest = if let [only] = rest.as_slice() {
          Cow::Borrowed(*only)
        } else {
          let owned: Vec<Expr> = rest.into_iter().cloned().collect();
          Cow::Owned(unevaluated("Times", &owned))
        };
        (coeff, Some(rest))
      } else {
        ((1.0, 0.0), None)
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      if let Some((lr, li)) = literal(left) {
        let ((rr, ri), r) = numeric_coeff_and_rest_expr(right);
        (
          (lr * rr - li * ri, lr * ri + li * rr),
          Some(r.unwrap_or(Cow::Borrowed(&**right))),
        )
      } else {
        ((1.0, 0.0), None)
      }
    }
    _ => ((1.0, 0.0), None),
  }
}

/// Flattened additive terms of a sum, in stored (canonical, ascending)
/// order — the greatest term is last. Minus-chain right operands come back
/// negated. Returns None unless `e` is an additive expression with at
/// least two terms.
fn sum_terms_list(e: &Expr) -> Option<Vec<Expr>> {
  fn collect(e: &Expr, negate: bool, out: &mut Vec<Expr>) {
    match e {
      Expr::FunctionCall { name, args } if name == "Plus" => {
        for a in args {
          collect(a, negate, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        collect(left, negate, out);
        collect(right, negate, out);
      }
      Expr::BinaryOp {
        op: BinaryOperator::Minus,
        left,
        right,
      } => {
        collect(left, negate, out);
        collect(right, !negate, out);
      }
      _ => out.push(if negate { neg1(e.clone()) } else { e.clone() }),
    }
  }
  if !matches!(e, Expr::FunctionCall { name, .. } if name == "Plus")
    && !matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    )
  {
    return None;
  }
  let mut out = Vec::new();
  collect(e, false, &mut out);
  if out.len() >= 2 { Some(out) } else { None }
}

/// A symbol or a named constant (`Pi`, `E`; not `I`), which order alike
/// in a term's degree.
fn is_order_symbol(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(_)) || matches!(e, Expr::Constant(c) if c != "I")
}

/// Whether one of a product's factors is a negative power.
fn has_denominator(factors: &[&Expr]) -> bool {
  factors.iter().any(|f| {
    power_parts(f).is_some_and(|(_, exponent)| {
      crate::functions::math_ast::try_eval_to_f64(&exponent)
        .is_some_and(|e| e < 0.0)
    })
  })
}

/// The numeric exponent of a term with its literal coefficient stripped:
/// `x` -> 1, `Sqrt[x]` -> 0.5, `x^n` -> n, `93/x` -> -1. None when the
/// exponent is not numeric (e.g. `2^x`).
fn term_exponent(t: &Expr) -> Option<f64> {
  let (_, r) = numeric_coeff_and_rest_expr(t);
  let rest = r.as_deref().unwrap_or(t);
  if let Some(factors) = times_factors_for_order(rest) {
    // A product of variables is not linear merely because its outer head
    // is Times. Use its total degree for the early/late sum class.
    // A named constant counts as a symbol: `Sort[{Pi^4, c + b Pi}]` puts
    // the power first, as with `y`.
    let degrees: Option<Vec<f64>> = factors
      .iter()
      .map(|factor| {
        if is_order_symbol(factor) {
          Some(1.0)
        } else if let Some((base, exponent)) = power_parts(factor)
          && is_order_symbol(&base)
        {
          crate::functions::math_ast::try_eval_to_f64(&exponent)
        } else {
          None
        }
      })
      .collect();
    // A product with a factor that is no power of a symbol (`x (3 + y)`)
    // has no degree: `Sort[{x, -2 + x (3 + y)}]` puts `x` first.
    // With a denominator the last factor decides: `x/a` is `a^(-1) x`,
    // linear in `x`, while `x/y` ends in `y^(-1)`.
    return degrees.map(|degrees| {
      if has_denominator(&factors) {
        degrees[degrees.len() - 1]
      } else {
        degrees.iter().sum()
      }
    });
  }
  if let Some((_, exp)) = power_parts(rest) {
    crate::functions::math_ast::try_eval_to_f64(&exp)
  } else {
    Some(1.0)
  }
}

/// True when `t` is a negative number literal or carries a negative literal
/// coefficient (`-3`, `-x`, `-2*Sqrt[5]`).
fn term_is_negative(t: &Expr) -> bool {
  if matches!(
    t,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    }
  ) {
    return true;
  }
  if let Some(v) = crate::functions::math_ast::try_eval_to_f64(t) {
    return v < 0.0;
  }
  let ((cre, cim), r) = numeric_coeff_and_rest_expr(t);
  r.is_some() && cim == 0.0 && cre < 0.0
}

/// A sum whose greatest term is linear, `c*v`, against a monomial `k*u^e`:
/// the variables order first (`Sort[{a, -1 + 2x}]` puts `a` first, but
/// `-1 + 2x` precedes `z`); for the same variable the coefficients compare,
/// whatever the monomial's exponent, and on a tie a negative lower term puts
/// the sum first. wolframscript-verified: `{-1 + x/2, x}`, `{1 + x/2, x}`,
/// `{x, -5 + 2x}`, `{x^3, -1 + 2x}`, `{-1 + x, x}`, `{x, 1 + x}`,
/// `{x^2, 1 + x}`. `None` for any other shape.
fn linear_sum_vs_monomial(
  terms: &[Expr],
  monomial: &Expr,
) -> Option<std::cmp::Ordering> {
  let lead = terms.last()?;
  let ((c, c_im), lead_rest) = numeric_coeff_and_rest_expr(lead);
  let lead_var =
    lead_rest.map_or_else(|| lead.clone(), std::borrow::Cow::into_owned);
  if !matches!(lead_var, Expr::Identifier(_)) {
    return None;
  }
  let ((k, k_im), mono_rest) = numeric_coeff_and_rest_expr(monomial);
  let mono_core =
    mono_rest.map_or_else(|| monomial.clone(), std::borrow::Cow::into_owned);
  let mono_var = match power_parts(&mono_core) {
    Some((base, exp)) => {
      crate::functions::math_ast::try_eval_to_f64(&exp)?;
      base
    }
    None => mono_core,
  };
  if !matches!(mono_var, Expr::Identifier(_)) {
    return None;
  }
  let ord = canonical_cmp(&lead_var, &mono_var);
  if ord != std::cmp::Ordering::Equal {
    return Some(ord);
  }
  Some(
    match (c, c_im.abs(), c_im).partial_cmp(&(k, k_im.abs(), k_im))? {
      std::cmp::Ordering::Equal => {
        if negative_constant_lower_terms(terms) {
          std::cmp::Ordering::Less
        } else {
          std::cmp::Ordering::Greater
        }
      }
      other => other,
    },
  )
}

/// A sum (its `terms`) against a monomial whose symbol differs from the
/// symbol of the sum's leading term: the order of those two symbols.
/// `None` when either is no plain symbol (power of one, with a number
/// coefficient) or they agree.
fn sum_lead_variable_order(
  terms: &[Expr],
  monomial: &Expr,
) -> Option<std::cmp::Ordering> {
  // Only the bases matter: distinct symbols decide whatever the exponents
  // (`Sort[{a + b, w^z}]` keeps the sum first); one symbol is left to the
  // degree rules.
  let symbol_of = |e: &Expr| -> Option<Expr> {
    let (_, rest) = numeric_coeff_and_rest_expr(e);
    let core = rest.map_or_else(|| e.clone(), std::borrow::Cow::into_owned);
    let base = power_parts(&core).map_or(core, |(base, _)| base);
    // A named constant orders like a symbol: `Sort[{q, 1 + Pi}]` puts the
    // sum first, `Sort[{a, 1 + Pi}]` puts it last.
    matches!(base, Expr::Identifier(_) | Expr::Constant(_)).then_some(base)
  };
  let lead = symbol_of(terms.last()?)?;
  let other = symbol_of(monomial)?;
  let ord = canonical_cmp(&lead, &other);
  (ord != std::cmp::Ordering::Equal).then_some(ord)
}

/// A sum whose greatest term is no monomial of a symbol (`E^x`, `y^x`) or
/// a product free of the symbol (or power of one) it meets: that term
/// against the
/// other expression, which wins a tie. wolframscript-verified:
/// `{1 + E^x, x}`, `{1 + y^x, z}`, `{y, 1 + y^x}`, `{1 + a b, x}`,
/// `{x, 1 + x y}`, `{E^x, 1 + E^x}`. `None` for the other shapes, which
/// the degree classes order.
fn sum_lead_term_order(
  terms: &[Expr],
  other: &Expr,
) -> Option<std::cmp::Ordering> {
  let lead = terms.last()?;
  let (_, rest) = numeric_coeff_and_rest_expr(lead);
  let core = rest.as_deref().unwrap_or(lead);
  let applies = if term_exponent(lead).is_none() {
    true
  } else if let Some(factors) = times_factors_for_order(core)
    && let sym =
      power_parts(other).map_or_else(|| other.clone(), |(base, _)| base)
    && is_order_symbol(&sym)
  {
    // A quotient is placed by its last factor: `x/y` ends in `y^(-1)`.
    if has_denominator(&factors)
      && let Some(last) = factors.last()
    {
      let (base, exponent) = power_parts(last)
        .unwrap_or_else(|| ((*last).clone(), Expr::Integer(1)));
      return Some(match canonical_cmp(&base, &sym) {
        std::cmp::Ordering::Equal
          if crate::functions::math_ast::try_eval_to_f64(&exponent)
            .is_some_and(|e| e < 1.0) =>
        {
          std::cmp::Ordering::Less
        }
        std::cmp::Ordering::Equal => std::cmp::Ordering::Greater,
        ord => ord,
      });
    }
    !factors.iter().any(|f| {
      let base = power_parts(f).map_or_else(|| (*f).clone(), |(b, _)| b);
      crate::syntax::expr_to_string(&base)
        == crate::syntax::expr_to_string(&sym)
    })
  } else {
    false
  };
  if !applies {
    return None;
  }
  Some(match canonical_cmp(lead, other) {
    std::cmp::Ordering::Equal => std::cmp::Ordering::Greater,
    ord => ord,
  })
}

/// The terms below a sum's lead are all numbers and one is negative:
/// `-3 + x` sorts before `x`, while `-b + q` and `-3 + b + q` sort after
/// `q` (wolframscript-verified).
fn negative_constant_lower_terms(terms: &[Expr]) -> bool {
  let lower = &terms[..terms.len().saturating_sub(1)];
  lower.iter().any(term_is_negative)
    && lower
      .iter()
      .all(crate::functions::predicate_ast::is_numeric_q)
}

/// Whether a sum sorts in the EARLY class — before monomials and atoms —
/// in Wolfram's canonical Sort order. wolframscript-verified:
///   Sort[{Pi, 1 + 1/Pi}]  = {1 + Pi^(-1), Pi}   (sub-linear lead)
///   Sort[{x, 5 - x}]      = {5 - x, x}          (negative lead coeff)
///   Sort[{1/x, -3 + x}]   = {-3 + x, x^(-1)}    (negative lower term)
///   Sort[{x, 2 + x}]      = {x, 2 + x}          (late: all-positive linear)
///   Sort[{1/x, x - x^2}]  = {x^(-1), x - x^2}   (late: super-linear lead)
fn sum_sorts_early(terms: &[Expr]) -> bool {
  let Some(lead) = terms.last() else {
    return false;
  };
  let Some(exp) = term_exponent(lead) else {
    return false;
  };
  // For a quotient the signs don't matter: `Sort[{x/a, -1 + x/a}]`.
  let (_, rest) = numeric_coeff_and_rest_expr(lead);
  if times_factors_for_order(rest.as_deref().unwrap_or(lead))
    .is_some_and(|factors| has_denominator(&factors))
  {
    return exp < 1.0;
  }
  if exp < 1.0 {
    return true;
  }
  if exp == 1.0
    && (term_is_negative(lead) || negative_constant_lower_terms(terms))
  {
    return true;
  }
  false
}

/// Compare two sums termwise from the greatest (last canonical) term down;
/// when one runs out, its missing terms count as 0 against the other's
/// remaining greatest term (Sort[{2 + Pi, Pi}] = {Pi, 2 + Pi} but
/// Sort[{-3 + x, x}] = {-3 + x, x}).
fn cmp_sum_terms(ta: &[Expr], tb: &[Expr]) -> std::cmp::Ordering {
  let (mut i, mut j) = (ta.len(), tb.len());
  loop {
    match (i, j) {
      (0, 0) => return std::cmp::Ordering::Equal,
      (0, _) => return canonical_cmp(&Expr::Integer(0), &tb[j - 1]),
      (_, 0) => return canonical_cmp(&ta[i - 1], &Expr::Integer(0)),
      _ => {
        let ord = canonical_cmp(&ta[i - 1], &tb[j - 1]);
        if ord != std::cmp::Ordering::Equal {
          return ord;
        }
        i -= 1;
        j -= 1;
      }
    }
  }
}

/// A sum sorts before a plain call when its greatest term does:
/// Sort[{Cos[x], 1 + x}] = {1 + x, Cos[x]}, but
/// Sort[{C[1] + Log[2], C[1]}] = {C[1], C[1] + Log[2]}.
fn sum_precedes_call(terms: &[Expr], call: &Expr) -> bool {
  is_plain_call_non_power(call)
    && terms
      .iter()
      .max_by(|x, y| canonical_cmp(x, y))
      .is_some_and(|greatest| {
        canonical_cmp(greatest, call) == std::cmp::Ordering::Less
      })
}

/// A plain function call that is not itself a power (Sqrt/Power) — sums
/// sort before these (Sort[{Cos[x], 1 + x}] = {1 + x, Cos[x]}).
fn is_plain_call_non_power(e: &Expr) -> bool {
  is_plain_func_call(e)
    && !matches!(e, Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1)
}

/// True when `sum` is an additive expression whose highest (last) canonical
/// term is exactly the negation of `atom`. Wolfram's canonical order compares
/// sums by their highest term first, and on a symbol tie the negative
/// coefficient sorts first — so `a - s` and `2 - s` sort before `s`, while
/// `2 + s` sorts after it.
fn sum_highest_term_negates(sum: &Expr, atom: &Expr) -> bool {
  let last = match sum {
    Expr::FunctionCall { name, args } if name == "Plus" && args.len() >= 2 => {
      args.last().cloned()
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      right,
      ..
    } => Some(Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand: right.clone(),
    }),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      right,
      ..
    } => Some((**right).clone()),
    _ => None,
  };
  let Some(last) = last else { return false };
  let negated_inner = match &last {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some((**operand).clone()),
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(n) if *n < 0) =>
    {
      Some(args[1].clone())
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(n) if *n < 0) => {
      Some((**right).clone())
    }
    _ => None,
  };
  match negated_inner {
    Some(inner) => expr_to_string(&inner) == expr_to_string(atom),
    None => false,
  }
}

/// If `expr` is `ByteArray["<base64>"]`, decode and return its raw byte
/// payload. Used by `compare_exprs` so canonical-order comparisons walk
/// the underlying bytes rather than the base64 wrapper string.
fn decode_byte_array(expr: &Expr) -> Option<Vec<u8>> {
  if let Expr::FunctionCall { name, args } = expr
    && name == "ByteArray"
    && args.len() == 1
    && let Expr::String(b64) = &args[0]
  {
    use base64::Engine;
    let engine = base64::engine::general_purpose::STANDARD;
    return engine.decode(b64).ok();
  }
  None
}

/// Check if an expression is a Power (BinaryOp or FunctionCall)
fn is_power_expr(e: &Expr) -> bool {
  matches!(
    e,
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      ..
    }
  ) || matches!(e, Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2)
}

/// Check if an expression is a plain function call (not Plus/Times/Power/Rational)
fn is_plain_func_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. }
    if name != "Plus" && name != "Times" && name != "Power" && name != "Rational")
}

/// Extract the sort key for a compound expression.
/// For Plus/Times: the last (largest) symbolic argument
/// For Power: the base
/// For other functions: the last argument, or the function name
pub fn expr_sort_key(e: &Expr) -> String {
  match e {
    Expr::FunctionCall { name, args } if !args.is_empty() => {
      // For Plus/Times (Orderless), use the last symbolic argument
      if (name == "Plus" || name == "Times")
        && let Some(last) = args.last()
      {
        if is_atom_expr(last) {
          return expr_to_string(last);
        }
        return expr_sort_key(last);
      }
      // For Power/Sqrt: sort key is the base (same as BinaryOp::Power)
      if name == "Power" && args.len() == 2 {
        if is_atom_expr(&args[0]) {
          return expr_to_string(&args[0]);
        }
        return expr_sort_key(&args[0]);
      }
      if let Some(sqrt_arg) = crate::functions::math_ast::is_sqrt(e) {
        if is_atom_expr(sqrt_arg) {
          return expr_to_string(sqrt_arg);
        }
        return expr_sort_key(sqrt_arg);
      }
      // For other function calls (like C[1], Sin[x]), use the function name
      name.clone()
    }
    // For CurriedCall whose head is itself a FunctionCall (e.g. the
    // `Derivative[1][f]` shape stored as `CurriedCall { Derivative[1], [f] }`),
    // use the inner head name as the sort key. This keeps mixed flat
    // (`FunctionCall { Derivative, [1, f] }`) and curried forms in the
    // same sort bucket so Times canonical ordering can compare their
    // arguments structurally.
    Expr::CurriedCall { func, .. } => {
      if let Expr::FunctionCall { name, .. } = func.as_ref() {
        return name.clone();
      }
      expr_to_string(e)
    }
    Expr::BinaryOp { op, left, right } => {
      match op {
        BinaryOperator::Power => {
          // Power: sort key is the base (recurse for compound bases)
          if is_atom_expr(left) {
            expr_to_string(left)
          } else {
            expr_sort_key(left)
          }
        }
        BinaryOperator::Plus | BinaryOperator::Times => {
          // For binary plus/times: use the "larger" operand
          let l = expr_to_string(left);
          let r = expr_to_string(right);
          if rendered_form_order(&l, &r) >= 0 {
            r
          } else {
            l
          }
        }
        _ => expr_to_string(e),
      }
    }
    _ => expr_to_string(e),
  }
}

/// The order of two expressions by their printed forms (or the sort keys made
/// from them): 1 if `a` comes first, -1 if `b` does. Names compare as
/// symbols do. In any other form the punctuation stands for structure (the
/// braces of a list, the quotes of a string, the `#` of a slot) and counts
/// from the start, by code point.
pub fn rendered_form_order(a: &str, b: &str) -> i64 {
  let is_name = |s: &str| {
    s.chars()
      .all(|c| c.is_alphanumeric() || c == '$' || c == '`' || !c.is_ascii())
  };
  if is_name(a) && is_name(b) {
    return i64::from(wolfram_symbol_cmp(b, a) as i8);
  }
  let folded = |s: &str| -> Vec<char> {
    s.chars()
      .map(|c| c.to_lowercase().next().unwrap_or(c))
      .collect()
  };
  // Lowercase comes first among forms that only differ in case.
  let capitals =
    |s: &str| -> Vec<bool> { s.chars().map(char::is_uppercase).collect() };
  match folded(a)
    .cmp(&folded(b))
    .then_with(|| capitals(a).cmp(&capitals(b)))
  {
    std::cmp::Ordering::Less => 1,
    std::cmp::Ordering::Equal => 0,
    std::cmp::Ordering::Greater => -1,
  }
}

/// Helper: compare two Expr values for ordering (less-or-equal)
fn expr_le(a: &Expr, b: &Expr) -> bool {
  // Use canonical_cmp for consistency with Sort
  !matches!(canonical_cmp(a, b), std::cmp::Ordering::Greater)
}

/// The terms of a sum, flattened, for the canonical order's
/// last-term-first comparison. `None` for anything that is not a sum. A
/// `a - b` binary node is rejected rather than flattened: its second term
/// carries an implicit negation that the borrowed terms cannot express, and
/// evaluated sums always arrive as `Plus[...]` with explicit `-1` factors.
fn plus_terms_for_order(e: &Expr) -> Option<Vec<&Expr>> {
  fn flatten<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) -> bool {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Plus" && args.len() >= 2 =>
      {
        for a in args {
          flatten(a, out);
        }
        true
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus,
        left,
        right,
      } => {
        flatten(left, out);
        flatten(right, out);
        true
      }
      other => {
        out.push(other);
        false
      }
    }
  }
  let mut terms = Vec::new();
  if !flatten(e, &mut terms) || terms.len() < 2 {
    return None;
  }
  Some(terms)
}

/// The factors of a product, flattened, for the canonical order's
/// last-factor-first comparison. `None` for anything that is not a product,
/// and for a product whose leading factor is a number literal (that case is
/// already handled by the numeric-coefficient rule).
fn times_factors_for_order(e: &Expr) -> Option<Vec<&Expr>> {
  fn flatten<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) -> bool {
    match e {
      Expr::FunctionCall { name, args }
        if name == "Times" && args.len() >= 2 =>
      {
        for a in args {
          flatten(a, out);
        }
        true
      }
      Expr::BinaryOp {
        op: BinaryOperator::Times,
        left,
        right,
      } => {
        flatten(left, out);
        flatten(right, out);
        true
      }
      other => {
        out.push(other);
        false
      }
    }
  }
  let mut factors = Vec::new();
  if !flatten(e, &mut factors) || factors.len() < 2 {
    return None;
  }
  if matches!(
    factors[0],
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
  ) || matches!(factors[0], Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
  {
    return None;
  }
  // Arithmetic construction can retain denominator factors in a different
  // position from canonical Order. Compare the factors in canonical order
  // rather than letting that stored position change the product's order.
  crate::functions::list_helpers_ast::stable_sort_by(&mut factors, |a, b| {
    canonical_cmp(a, b)
  });
  Some(factors)
}

#[cfg(test)]
mod plain_order_tests {
  use super::*;
  use std::cell::Cell;

  thread_local! {
    /// Bypass `plain_canonical_cmp`, to compare it with the general code.
    pub(super) static GENERAL_ONLY: Cell<bool> = const { Cell::new(false) };
  }

  fn parse(source: &str) -> Expr {
    crate::parse_to_expr(source).unwrap()
  }

  /// Integers, symbols and (nested) calls of undefined heads, among them
  /// names differing only in case, equal expressions, and calls differing
  /// in head, argument count and one argument.
  const PLAIN: [&str; 30] = [
    "-7",
    "0",
    "3",
    "12",
    "a",
    "A",
    "ab",
    "aB",
    "b",
    "x",
    "x1",
    "x10",
    "x2",
    "$v",
    "f[]",
    "f[a]",
    "f[b]",
    "f[a, b]",
    "f[b, a]",
    "F[a]",
    "g[a]",
    "g[1]",
    "g[2]",
    "g[10]",
    "g[x[1], x[2]]",
    "g[x[2], x[1]]",
    "g[x[1], x[10]]",
    "g[f[a], 3]",
    "h[g[x[1], x[2]], a]",
    "x[1]",
  ];

  #[test]
  fn plain_order_is_the_canonical_order() {
    let exprs: Vec<Expr> = PLAIN.iter().map(|s| parse(s)).collect();
    for (a, sa) in exprs.iter().zip(PLAIN) {
      for (b, sb) in exprs.iter().zip(PLAIN) {
        let fast = plain_canonical_cmp(a, b)
          .unwrap_or_else(|| panic!("{sa} and {sb} are plain"));
        GENERAL_ONLY.set(true);
        let general = canonical_cmp(a, b);
        GENERAL_ONLY.set(false);
        assert_eq!(fast, general, "{sa} against {sb}");
        assert_eq!(canonical_cmp(a, b), general, "{sa} against {sb}");
      }
    }
  }

  /// Anything with built-in meaning is left to the general comparison.
  #[test]
  fn plain_order_declines_everything_else() {
    let plain = parse("g[a]");
    for source in [
      "1.5", "1/2", "\"s\"", "Pi", "Infinity", "Sin[x]", "a + b", "2 a", "a^2",
      "{a}", "List", "x_", "ctx`a", "ctx`f[a]",
    ] {
      let other = parse(source);
      assert!(plain_canonical_cmp(&plain, &other).is_none(), "{source}");
      assert!(plain_canonical_cmp(&other, &plain).is_none(), "{source}");
    }
  }

  /// A call with an argument the fast path does not know still orders by
  /// its plain parts first and by the general comparison of the rest.
  #[test]
  fn plain_calls_with_other_arguments_use_the_general_order() {
    let sources = [
      "g[a, 1/2]",
      "g[a, 1.5]",
      "g[a, Pi]",
      "g[a, b + c]",
      "g[a, {1}]",
      "g[a, \"s\"]",
      "g[b, 1/2]",
      "g[Sin[x]]",
      "g[2 a]",
      "g[a^2]",
    ];
    let exprs: Vec<Expr> = sources.iter().map(|s| parse(s)).collect();
    for (a, sa) in exprs.iter().zip(sources) {
      for (b, sb) in exprs.iter().zip(sources) {
        let fast = canonical_cmp(a, b);
        GENERAL_ONLY.set(true);
        let general = canonical_cmp(a, b);
        GENERAL_ONLY.set(false);
        assert_eq!(fast, general, "{sa} against {sb}");
      }
    }
  }
}

#[cfg(test)]
mod stable_sort_by_tests {
  use super::{sort_by_tolerant, stable_sort_by};

  #[test]
  fn tolerant_sort_matches_slice_sort_by_for_short_slices() {
    // Rock-paper-scissors with ties: for up to 20 elements the result is
    // slice::sort_by's own, whatever the comparator.
    let cmp = |a: &(u8, usize), b: &(u8, usize)| match (a.0 % 3, b.0 % 3) {
      (x, y) if x == y => std::cmp::Ordering::Equal,
      (0, 1) | (1, 2) | (2, 0) => std::cmp::Ordering::Less,
      _ => std::cmp::Ordering::Greater,
    };
    for len in 0..=20 {
      let v: Vec<(u8, usize)> =
        (0..len).map(|i| (((i * 7 + 3) % 5) as u8, i)).collect();
      let mut expected = v.clone();
      expected.sort_by(cmp);
      let mut got = v.clone();
      sort_by_tolerant(&mut got, cmp);
      assert_eq!(got, expected, "length {len}");
    }
    // Longer ones do not panic.
    let mut long: Vec<(u8, usize)> =
      (0..200).map(|i| (((i * 7 + 3) % 5) as u8, i)).collect();
    sort_by_tolerant(&mut long, cmp);
    assert_eq!(long.len(), 200);
  }
  use std::cmp::Ordering;

  #[test]
  fn matches_slice_sort_by_for_a_total_order() {
    // Pairs sorted by their first component only, so the stability of the
    // second component is checked too.
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };
    for len in [0, 1, 2, 3, 7, 16, 33, 100, 257] {
      let v: Vec<(u64, usize)> = (0..len).map(|i| (next() % 10, i)).collect();
      let mut expected = v.clone();
      expected.sort_by_key(|a| a.0);
      let mut got = v;
      stable_sort_by(&mut got, |a, b| a.0.cmp(&b.0));
      assert_eq!(got, expected, "length {len}");
    }
  }

  #[test]
  fn tolerates_a_comparator_that_is_not_a_total_order() {
    // Rock-paper-scissors: 0 < 1 < 2 < 0. `slice::sort_by` may panic on
    // this; the merge sort must just return a permutation of the input.
    let cmp = |a: &u8, b: &u8| match (a, b) {
      _ if a == b => Ordering::Equal,
      (0, 1) | (1, 2) | (2, 0) => Ordering::Less,
      _ => Ordering::Greater,
    };
    let mut v: Vec<u8> =
      (0..300).map(|i| ((i * 7 + i / 3) % 3) as u8).collect();
    let mut counts = [0; 3];
    for &x in &v {
      counts[x as usize] += 1;
    }
    stable_sort_by(&mut v, cmp);
    let mut after = [0; 3];
    for &x in &v {
      after[x as usize] += 1;
    }
    assert_eq!(counts, after);
  }
}
