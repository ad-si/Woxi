//! AST-native boolean functions.
//!
//! These functions work directly with `Expr` AST nodes.

use super::*;
use crate::evaluator::evaluate_expr_to_expr;
use std::collections::{BTreeMap, BTreeSet};

/// Helper to check if an Expr is True or False
fn as_bool(expr: &Expr) -> Option<bool> {
  match expr {
    Expr::Identifier(s) if s == "True" => Some(true),
    Expr::Identifier(s) if s == "False" => Some(false),
    _ => None,
  }
}

/// And[expr1, expr2, ...] - Logical AND
pub fn and_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let mut remaining = Vec::new();
  for arg in args {
    let evaluated = evaluate_expr_to_expr(arg)?;
    if and_absorb(&evaluated, &mut remaining) {
      return Ok(bool_expr(false));
    }
  }
  Ok(and_from_remaining(remaining))
}

/// `And` of operands that are already evaluated, so they are not evaluated
/// a second time (which would re-issue messages a surrounding `Quiet`
/// suppressed while producing them).
pub fn and_of_evaluated(args: &[Expr]) -> Expr {
  let mut remaining = Vec::new();
  for evaluated in args {
    if and_absorb(evaluated, &mut remaining) {
      return bool_expr(false);
    }
  }
  and_from_remaining(remaining)
}

/// Fold one evaluated `And` operand into `remaining`; true when it is False.
fn and_absorb(evaluated: &Expr, remaining: &mut Vec<Expr>) -> bool {
  // And is Flat: splice nested And (whether stored as a FunctionCall or a
  // `&&` BinaryOp chain) so `a && b && c` is And[a, b, c], not the nested
  // And[And[a, b], c] the parser builds. Matches wolframscript.
  let mut pieces = Vec::new();
  splice_flat_head(evaluated, BinaryOperator::And, "And", &mut pieces);
  for piece in pieces {
    match as_bool(&piece) {
      Some(false) => return true,
      Some(true) => {} // Skip True values
      None => remaining.push(piece),
    }
  }
  false
}

fn and_from_remaining(mut remaining: Vec<Expr>) -> Expr {
  match remaining.len() {
    0 => bool_expr(true),
    1 => remaining.remove(0),
    _ => call("And", remaining),
  }
}

/// Flatten a Flat boolean head: if `expr` is `head[...]` (as a FunctionCall or
/// a nested `op` BinaryOp chain), append its leaf operands to `out`; otherwise
/// append `expr` itself.
fn splice_flat_head(
  expr: &Expr,
  op: BinaryOperator,
  head: &str,
  out: &mut Vec<Expr>,
) {
  match expr {
    Expr::FunctionCall { name, args } if name == head => {
      for a in args {
        splice_flat_head(a, op, head, out);
      }
    }
    Expr::BinaryOp { op: o, left, right } if *o == op => {
      splice_flat_head(left, op, head, out);
      splice_flat_head(right, op, head, out);
    }
    _ => out.push(expr.clone()),
  }
}

/// Or[expr1, expr2, ...] - Logical OR
pub fn or_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let mut remaining = Vec::new();
  for arg in args {
    let evaluated = evaluate_expr_to_expr(arg)?;
    if or_absorb(&evaluated, &mut remaining) {
      return Ok(bool_expr(true));
    }
  }
  Ok(or_from_remaining(remaining))
}

/// `Or` of operands that are already evaluated; see [`and_of_evaluated`].
pub fn or_of_evaluated(args: &[Expr]) -> Expr {
  let mut remaining = Vec::new();
  for evaluated in args {
    if or_absorb(evaluated, &mut remaining) {
      return bool_expr(true);
    }
  }
  or_from_remaining(remaining)
}

/// Fold one evaluated `Or` operand into `remaining`; true when it is True.
fn or_absorb(evaluated: &Expr, remaining: &mut Vec<Expr>) -> bool {
  // Or is Flat: splice nested Or (FunctionCall or `||` BinaryOp chain) so
  // `a || b || c` is Or[a, b, c] rather than Or[Or[a, b], c].
  let mut pieces = Vec::new();
  splice_flat_head(evaluated, BinaryOperator::Or, "Or", &mut pieces);
  for piece in pieces {
    match as_bool(&piece) {
      Some(true) => return true,
      Some(false) => {} // Skip False values
      None => remaining.push(piece),
    }
  }
  false
}

fn or_from_remaining(mut remaining: Vec<Expr>) -> Expr {
  match remaining.len() {
    0 => bool_expr(false),
    1 => remaining.remove(0),
    _ => call("Or", remaining),
  }
}

/// Not[expr] - Logical NOT
pub fn not_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    // Return unevaluated for wrong number of arguments
    return Ok(unevaluated("Not", args));
  }

  let evaluated = args[0].clone();
  match as_bool(&evaluated) {
    Some(true) => Ok(bool_expr(false)),
    Some(false) => Ok(bool_expr(true)),
    None if matches!(&evaluated, Expr::Identifier(s) if s == "Undefined") => {
      Ok(evaluated)
    }
    None => {
      // Double negation: Not[Not[x]] → x. The inner operand is already in
      // normal form (it was produced by evaluating the inner Not).
      if let Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } = &evaluated
      {
        return Ok((**operand).clone());
      }
      if let Expr::FunctionCall { name, args: inner } = &evaluated
        && name == "Not"
        && inner.len() == 1
      {
        return Ok(inner[0].clone());
      }
      // `!(x ∈ d)` is `x ∉ d` and `!(x ∉ d)` is `x ∈ d`, for a single
      // element (not an `Alternatives` of them).
      if let Expr::FunctionCall { name, args: inner } = &evaluated
        && (name == "Element" || name == "NotElement")
        && inner.len() == 2
        && !matches!(&inner[0], Expr::FunctionCall { name: a, .. } if a == "Alternatives")
        && !matches!(
          &inner[0],
          Expr::BinaryOp {
            op: crate::syntax::BinaryOperator::Alternatives,
            ..
          }
        )
      {
        let negated = if name == "Element" {
          "NotElement"
        } else {
          "Element"
        };
        return evaluate_expr_to_expr(&crate::helpers::unevaluated(
          negated, inner,
        ));
      }
      // Negate a single comparison: Not[a > b] → a <= b, etc.
      if let Expr::Comparison {
        operands,
        operators,
      } = &evaluated
        && operators.len() == 1
        && let Some(neg_op) = negate_comparison_op(operators[0])
      {
        return evaluate_expr_to_expr(&Expr::Comparison {
          operands: operands.clone(),
          operators: vec![neg_op],
        });
      }
      Ok(Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand: Box::new(evaluated),
      })
    }
  }
}

fn negate_comparison_op(op: ComparisonOp) -> Option<ComparisonOp> {
  match op {
    ComparisonOp::Equal => Some(ComparisonOp::NotEqual),
    ComparisonOp::NotEqual => Some(ComparisonOp::Equal),
    ComparisonOp::Less => Some(ComparisonOp::GreaterEqual),
    ComparisonOp::LessEqual => Some(ComparisonOp::Greater),
    ComparisonOp::Greater => Some(ComparisonOp::LessEqual),
    ComparisonOp::GreaterEqual => Some(ComparisonOp::Less),
    // SameQ/UnsameQ aren't negated via the comparison-op channel; leave
    // them to fall through to the symbolic `Not[...]` form.
    _ => None,
  }
}

/// Xor[expr1, expr2, ...] - Logical XOR
/// Reduce a list of Xor/Xnor operands the way wolframscript does:
/// drop `False`, count `True` parity, cancel syntactically-identical operand
/// pairs (a ⊻ a = False), and return the surviving operands in canonical
/// order together with whether an odd number of `True` operands remained.
fn reduce_xor_operands(args: &[Expr]) -> (Vec<Expr>, bool) {
  let mut true_count = 0;
  let mut remaining: Vec<Expr> = Vec::new();
  for arg in args {
    let evaluated = arg.clone();
    match as_bool(&evaluated) {
      Some(true) => true_count += 1,
      Some(false) => {} // Skip False (the Xor identity element)
      None => {
        // Two syntactically-identical operands cancel: a ⊻ a = False.
        // Remove the existing partner instead of keeping the duplicate so
        // an even multiplicity vanishes and an odd one keeps a single copy.
        let ev_str = expr_to_string(&evaluated);
        if let Some(pos) =
          remaining.iter().position(|e| expr_to_string(e) == ev_str)
        {
          remaining.remove(pos);
        } else {
          remaining.push(evaluated);
        }
      }
    }
  }
  // wolframscript reports the surviving operands in canonical order
  // (Xor[b, a] -> Xor[a, b]).
  crate::functions::list_helpers_ast::stable_sort_by(
    &mut remaining,
    crate::functions::list_helpers_ast::canonical_cmp,
  );
  (remaining, true_count % 2 == 1)
}

pub fn xor_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Xor[] = False (empty XOR is the identity element)
  if args.is_empty() {
    return Ok(bool_expr(false));
  }
  // Single argument: Xor[x] => x
  if args.len() == 1 {
    return Ok(args[0].clone());
  }

  let (remaining, odd_true) = reduce_xor_operands(args);

  if remaining.is_empty() {
    return Ok(bool_expr(odd_true));
  }

  let core = if remaining.len() == 1 {
    remaining.into_iter().next().unwrap()
  } else {
    call("Xor", remaining)
  };

  // An odd number of True operands negates the result:
  //   Xor[a, True] -> Not[a],  Xor[a, b, True] -> Not[Xor[a, b]].
  if odd_true { not_ast(&[core]) } else { Ok(core) }
}

pub fn xnor_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Xnor[] => True (0 true values, even)
  if args.is_empty() {
    return Ok(bool_expr(true));
  }
  // Xnor is the negation of Xor: reduce the operands the same way, then wrap
  // them in the Xnor head and apply the extra outer negation.
  let (remaining, odd_true) = reduce_xor_operands(args);

  // No surviving operands: Xnor[] of an even True count is True, odd is False.
  if remaining.is_empty() {
    return Ok(bool_expr(!odd_true));
  }

  // A single operand x: Xnor reduces to x (odd True) or Not[x] (even True),
  // e.g. Xnor[a] -> !a, Xnor[a, True] -> a.
  if remaining.len() == 1 {
    let x = remaining.into_iter().next().unwrap();
    return if odd_true { Ok(x) } else { not_ast(&[x]) };
  }

  // Two or more operands keep the Xnor head; an odd True count negates it:
  //   Xnor[a, b] stays Xnor[a, b],  Xnor[a, b, True] -> Not[Xnor[a, b]].
  let core = call("Xnor", remaining);
  if odd_true { not_ast(&[core]) } else { Ok(core) }
}

/// SameQ[expr1, expr2] - Tests whether expressions are identical
pub fn same_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // SameQ[] and SameQ[x] return True (vacuously true). SameQ is not
  // HoldAll, so its arguments are already evaluated by the time this runs.
  Ok(bool_expr(
    args.len() < 2
      || args[1..]
        .iter()
        .all(|arg| same_q_among(args.len(), &args[0], arg)),
  ))
}

/// SameQ of two out of `count` expressions: of more than two, machine
/// numbers have to be the same to the last bit.
pub(crate) fn same_q_among(count: usize, a: &Expr, b: &Expr) -> bool {
  fn reals(e: &Expr, out: &mut Vec<f64>) {
    match e {
      Expr::Real(x) => out.push(*x),
      other => {
        for child in crate::syntax::expr_children(other) {
          reals(child, out);
        }
      }
    }
  }
  same_q_pair(a, b)
    && (count < 3 || {
      let (mut left, mut right) = (Vec::new(), Vec::new());
      reals(a, &mut left);
      reals(b, &mut right);
      left.len() != right.len()
        || left
          .iter()
          .zip(&right)
          .all(|(x, y)| x == y || x.is_nan() && y.is_nan())
    })
}

/// The one SameQ test, also behind `===` and `=!=`: the display form plus
/// the identity of anything it summarizes (a Graph's `Graph[<v>, <e>]`,
/// nested images and graphics) must agree, up to machine reals SameQ
/// identifies. Images and graphics, which all display as the same
/// placeholder, compare their content.
pub fn same_q_pair(a: &Expr, b: &Expr) -> bool {
  if matches!(a, Expr::Image { .. } | Expr::Graphics { .. })
    || matches!(b, Expr::Image { .. } | Expr::Graphics { .. })
  {
    return crate::evaluator::pattern_matching::expr_equal(a, b);
  }
  if let Some(same) = same_plain_data(a, b) {
    return same;
  }
  // A held operator whose spelling hides its nesting is decided by its
  // structure (see `has_hidden_nesting`).
  if has_hidden_nesting(a) || has_hidden_nesting(b) {
    return same_with_tolerant_reals(a, b);
  }
  let identity =
    |e: &Expr| expr_to_string(e) + &crate::syntax::graphics_identity_suffix(e);
  (identity(a) == identity(b) || same_with_tolerant_reals(a, b))
    && crate::syntax::same_imaginary_units(a, b)
}

/// Whether `expr` holds a held operator chain with an operand that is a
/// call of the same head: `(a + b) + c`, which the parser keeps as the
/// operator node `+` over `Plus[a, b]` and `c`, while `a + b + c` is a
/// chain of `+` nodes. Out of their held context both spell `a + b + c`,
/// so a comparison of spellings cannot tell `Plus[Plus[a, b], c]` from
/// `Plus[a, b, c]`.
fn has_hidden_nesting(expr: &Expr) -> bool {
  if let Expr::BinaryOp { op, left, right } = expr {
    let head = match op {
      crate::syntax::BinaryOperator::Plus => "Plus",
      crate::syntax::BinaryOperator::Times => "Times",
      crate::syntax::BinaryOperator::And => "And",
      crate::syntax::BinaryOperator::Or => "Or",
      crate::syntax::BinaryOperator::StringJoin => "StringJoin",
      _ => "",
    };
    let same_head =
      |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == head);
    if !head.is_empty() && (same_head(left) || same_head(right)) {
      return true;
    }
  }
  crate::syntax::expr_children(expr)
    .iter()
    .any(|c| has_hidden_nesting(c))
}

/// SameQ decided without printing for plain data: machine integers, machine
/// reals, strings and lists of them (a `FixedPoint` iterating on a long
/// list compared both lists' text every step). `None` for anything else.
/// Two machine reals are the same when their (round-trip) spellings agree
/// or they are one unit in the last place apart, as in
/// `same_with_tolerant_reals`.
fn same_plain_data(a: &Expr, b: &Expr) -> Option<bool> {
  match (a, b) {
    (Expr::Integer(x), Expr::Integer(y)) => Some(x == y),
    (Expr::Real(x), Expr::Real(y)) => {
      Some(x == y || (x.is_nan() && y.is_nan()) || same_q_real_bigfloat(a, b))
    }
    // Symbols without a context mark are the same exactly when their
    // names are (a context-qualified name can print like a bare one).
    (Expr::Identifier(x), Expr::Identifier(y))
      if !x.contains('`') && !y.contains('`') =>
    {
      Some(x == y)
    }
    (Expr::String(x), Expr::String(y)) => Some(x == y),
    // Differently spelled atoms of these kinds never print alike.
    (
      Expr::Integer(_) | Expr::Real(_) | Expr::String(_),
      Expr::Integer(_) | Expr::Real(_) | Expr::String(_),
    ) => Some(false),
    (Expr::List(xs), Expr::List(ys)) => {
      if xs.same_shared(ys) {
        return Some(true);
      }
      if xs.len() != ys.len() {
        return Some(false);
      }
      let mut verdict = true;
      for (x, y) in xs.iter().zip(ys.iter()) {
        if !same_plain_data(x, y)? {
          verdict = false;
        }
      }
      Some(verdict)
    }
    _ => None,
  }
}

/// Whether `a` and `b` are the same expression up to machine reals that
/// SameQ identifies (one unit in the last place apart, or a tagged real
/// that rounds alike): `{0.30000000000000004} === {0.3}` is True.
pub fn same_with_tolerant_reals(a: &Expr, b: &Expr) -> bool {
  // Bounded depth: the spellings already differ, so past it the
  // expressions count as different rather than risking the stack.
  fn go(a: &Expr, b: &Expr, depth: usize) -> bool {
    if depth > 256 {
      return false;
    }
    let all = |x: &[Expr], y: &[Expr]| {
      x.len() == y.len() && x.iter().zip(y).all(|(p, q)| go(p, q, depth + 1))
    };
    match (a, b) {
      // Two machine reals print alike exactly when their bits agree, so the
      // one-ULP test decides it without formatting either (memoized-value
      // lookups compare thousands of stored arguments this way).
      (Expr::Real(x), Expr::Real(y)) => within_one_ulp(*x, *y),
      (Expr::Integer(x), Expr::Integer(y)) => x == y,
      (
        Expr::Real(_) | Expr::BigFloat(..),
        Expr::Real(_) | Expr::BigFloat(..),
      ) => expr_to_string(a) == expr_to_string(b) || same_q_real_bigfloat(a, b),
      (Expr::List(x), Expr::List(y)) => all(x, y),
      (
        Expr::FunctionCall { name: m, args: x },
        Expr::FunctionCall { name: n, args: y },
      ) => m == n && all(x, y),
      (
        Expr::Rule {
          pattern: p1,
          replacement: r1,
        },
        Expr::Rule {
          pattern: p2,
          replacement: r2,
        },
      ) => go(p1, p2, depth + 1) && go(r1, r2, depth + 1),
      // A held operator node prints alike whether it stands for a nested
      // call or a flat one: `(a + b) + c` is `Plus[Plus[a, b], c]`, while
      // the parser's chain for `a + b + c` is `Plus[a, b, c]`. Out of its
      // held context neither spelling shows the difference, so those
      // compare by their FullForm head and arguments.
      (Expr::BinaryOp { .. } | Expr::UnaryOp { .. }, _)
      | (_, Expr::BinaryOp { .. } | Expr::UnaryOp { .. }) => {
        use crate::functions::expr_form::{ExprForm, decompose_expr};
        match (decompose_expr(a), decompose_expr(b)) {
          (
            ExprForm::Composite {
              head: h1,
              children: c1,
            },
            ExprForm::Composite {
              head: h2,
              children: c2,
            },
          ) => h1 == h2 && all(&c1, &c2),
          (ExprForm::Atom(x), ExprForm::Atom(y)) => x == y,
          _ => false,
        }
      }
      // Anything else (and a mix of forms) is the same exactly when it is
      // spelled the same.
      _ => expr_to_string(a) == expr_to_string(b),
    }
  }
  go(a, b, 0)
}

/// SameQ between two floating-point operands. Matches wolframscript's
/// precision-aware semantics: both values are rounded to the *lower* of
/// their two precisions and compared. Machine-precision `Real` is
/// treated as having ≈15.954589770191003 digits of precision (Wolfram's
/// `$MachinePrecision`).
///
/// - Two plain Reals fall back to bit-exact equality (handled by the
///   string-comparison path before this is reached, so we return false
///   here to defer).
/// - When *both* operands sit in the machine-precision band we still
///   require bit-exact f64 agreement — wolframscript treats two machine
///   reals strictly.
/// - Otherwise (at least one tagged precision below the machine band),
///   we compare with a ½-ULP tolerance at the lower precision:
///   `|a - b| ≤ ½ · 10^(⌊log10 max(|a|,|b|)⌋ - p_min + 1)`. So
///   `N[2/9, 4] === .2222` is True (both round to `0.2222` at 4 digits)
///   even though `.2222` carries the full machine precision.
pub fn same_q_real_bigfloat(a: &Expr, b: &Expr) -> bool {
  // $MachinePrecision in Wolfram, used when comparing a machine-precision
  // Real against a tagged BigFloat.
  const MACHINE_PRECISION: f64 = 15.954589770191003;
  fn as_pair(e: &Expr) -> Option<(f64, f64, bool)> {
    // (value, precision_digits, is_machine_real)
    match e {
      Expr::Real(f) => Some((*f, MACHINE_PRECISION, true)),
      Expr::BigFloat(s, p) => s.parse::<f64>().ok().map(|f| (f, *p, false)),
      _ => None,
    }
  }
  let Some((va, pa, a_machine)) = as_pair(a) else {
    return false;
  };
  let Some((vb, pb, b_machine)) = as_pair(b) else {
    return false;
  };
  let machine_band = |p: f64| -> bool { (15.0..=16.5).contains(&p) };
  // Two plain Reals, or both operands in the machine band (machine Real or
  // BigFloat tagged ~15.95): wolframscript's SameQ considers two
  // machine-precision reals identical when they differ by at most one unit
  // in the last place (one ULP). `1.0 === 1.0000000000000002` is True (1
  // ULP) while `1.0 === 1.0000000000000004` is False (2 ULP).
  if (a_machine && b_machine) || (machine_band(pa) && machine_band(pb)) {
    return within_one_ulp(va, vb);
  }
  // Otherwise: round to the lower precision and compare with ½-ULP
  // tolerance at that position.
  let p_min = pa.min(pb);
  if !p_min.is_finite() || p_min <= 0.0 {
    return false;
  }
  let scale = va.abs().max(vb.abs());
  if scale == 0.0 {
    return va == vb;
  }
  let exponent = scale.log10().floor();
  let tol = 0.5 * 10f64.powf(exponent - p_min + 1.0);
  (va - vb).abs() <= tol
}

/// Whether two machine-precision reals differ by at most one unit in the
/// last place (one ULP), matching wolframscript's SameQ on machine reals.
///
/// IEEE-754 bit patterns are monotonic within each sign, so adjacent
/// representable doubles map to adjacent integers. Mapping the raw bits to a
/// sign-magnitude-ordered key makes the comparison correct across the
/// exponent boundaries and across zero.
fn within_one_ulp(a: f64, b: f64) -> bool {
  if a == b {
    return true;
  }
  if !a.is_finite() || !b.is_finite() {
    return false;
  }
  // Map raw bits to a monotonically increasing key spanning negatives and
  // positives, then compare the integer distance. The key is widened to
  // i128 because two keys near opposite ends of the i64 range (e.g. the
  // most negative and most positive finite doubles) differ by more than
  // `i64::MAX`, which would overflow a plain i64 subtraction.
  let key = |f: f64| -> i128 {
    let bits = f.to_bits() as i64 as i128;
    if bits < 0 {
      i64::MIN as i128 - bits
    } else {
      bits
    }
  };
  (key(a) - key(b)).unsigned_abs() <= 1
}

/// UnsameQ[expr1, expr2] - Tests whether expressions are not identical
pub fn unsame_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // UnsameQ[] and UnsameQ[x] return True (vacuously true); otherwise every
  // pair must differ.
  for i in 0..args.len() {
    for j in (i + 1)..args.len() {
      if same_q_among(args.len(), &args[i], &args[j]) {
        return Ok(bool_expr(false));
      }
    }
  }
  Ok(bool_expr(true))
}

/// Which[test1, value1, test2, value2, ...] - Multi-way conditional
pub fn which_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Which takes test/value pairs, so an odd number of arguments is an error.
  // wolframscript warns Which::argctu (1 argument) / Which::argct (other odd
  // counts) and returns the call unevaluated. Which[] is valid and yields Null.
  if !args.len().is_multiple_of(2) {
    let n = args.len();
    let (tag, word) = if n == 1 {
      ("argctu", "argument")
    } else {
      ("argct", "arguments")
    };
    crate::emit_message(&format!(
      "Which::{tag}: Which called with {n} {word}."
    ));
    return Ok(unevaluated("Which", args));
  }

  for i in (0..args.len()).step_by(2) {
    let test = evaluate_expr_to_expr(&args[i])?;
    match as_bool(&test) {
      Some(true) => return evaluate_expr_to_expr(&args[i + 1]),
      Some(false) => {} // Skip this pair
      None => {
        // Non-boolean condition: return Which with remaining pairs
        let mut remaining = vec![test, args[i + 1].clone()];
        for j in ((i + 2)..args.len()).step_by(1) {
          remaining.push(args[j].clone());
        }
        return Ok(call("Which", remaining));
      }
    }
  }

  Ok(null_expr())
}

/// While[test, body] or While[test] - While loop
/// Single-arg form: evaluates test repeatedly (do-while pattern with side effects)
pub fn while_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  loop_with_test("While", args)
}

/// `Until[test, body]` evaluates `test` after each `body`, until it is `True`.
pub fn until_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  loop_with_test("Until", args).map(crate::evaluator::take_return)
}

fn loop_with_test(name: &str, args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(format!(
      "{name} expects 1 or 2 arguments"
    )));
  }

  // Safety cap to catch runaway loops in interactive use. Wolframscript
  // has no fixed iteration limit; we set a very high one so that practical
  // loops (e.g. `While[SessionTime[] - start < 2.5, …]` which on a fast
  // machine can spin millions of times before the wall-clock condition
  // trips) aren't truncated, while a true infinite loop still terminates
  // eventually instead of hanging the host.
  const MAX_ITERATIONS: usize = 1_000_000_000;
  let until = name == "Until";
  let mut iterations: usize = 0;

  loop {
    // `While` runs the body only while the test is literally `True`. Any
    // other result (`False`, a number, an unassigned symbol) ends the loop
    // quietly; `Until` goes on with them, and runs its body first.
    if !until || iterations > 0 {
      let test = match evaluate_expr_to_expr(&args[0]) {
        Err(
          InterpreterError::BreakSignal | InterpreterError::ContinueSignal,
        ) => {
          break;
        }
        other => other?,
      };
      if (as_bool(&test) == Some(true)) == until {
        break;
      }
    }
    if args.len() == 2 {
      match evaluate_expr_to_expr(&args[1]) {
        // A `Return` ends the loop and is passed up.
        Ok(val) if crate::evaluator::is_literal_return(&val) => {
          return Ok(val);
        }
        Ok(_) => {}
        Err(InterpreterError::BreakSignal) => break,
        Err(InterpreterError::ContinueSignal) => {}
        Err(e) => return Err(e),
      }
    }
    iterations += 1;
    if iterations >= MAX_ITERATIONS {
      return Err(InterpreterError::EvaluationError(format!(
        "{name}: maximum iterations exceeded"
      )));
    }
  }

  Ok(null_expr())
}

/// Whether two expressions are determinably equal component by component:
/// the same head and arity with every leaf numerically or structurally
/// equal. Lets `Equal` reduce e.g. `RGBColor[0., 0., 1.] == RGBColor[0, 0, 1]`
/// or `f[1., x] == f[1, x]` to True. Returns false when any component is not
/// determinably equal (the caller then leaves the comparison symbolic rather
/// than concluding False, matching Wolfram).
/// Whether two numeric leaves are equal under `Equal` semantics: exactly,
/// or — when either is a machine Real — up to the last ~7 bits
/// (`2^-46 · max(|a|, |b|)`), so `0.9338094023943001 == 0.9338094023943`.
/// Numeric leaves compare by `Equal`'s own rules (machine guard bits,
/// exact radicals that round apart).
fn leaves_numerically_equal(a: &Expr, b: &Expr, va: f64, vb: f64) -> bool {
  va == vb
    || matches!(
      equal_ast(&[a.clone(), b.clone()]),
      Ok(Expr::Identifier(ref s)) if s == "True"
    )
}

pub fn all_components_equal(a: &Expr, b: &Expr) -> bool {
  use crate::functions::math_ast::try_eval_to_f64;
  match (a, b) {
    (
      Expr::FunctionCall { name: n1, args: a1 },
      Expr::FunctionCall { name: n2, args: a2 },
    ) if n1 == n2 && a1.len() == a2.len() => a1
      .iter()
      .zip(a2.iter())
      .all(|(x, y)| all_components_equal(x, y)),
    (Expr::List(l1), Expr::List(l2)) if l1.len() == l2.len() => l1
      .iter()
      .zip(l2.iter())
      .all(|(x, y)| all_components_equal(x, y)),
    _ => {
      if let (Some(va), Some(vb)) = (try_eval_to_f64(a), try_eval_to_f64(b)) {
        leaves_numerically_equal(a, b, va, vb)
      } else {
        same_q_pair(a, b)
      }
    }
  }
}

/// wolframscript displays an unevaluated comparison in chained operator form
/// (`a < b`, `a == b == c`) rather than keeping the `Less[a, b]` head. Build
/// the `Expr::Comparison` node the formatter renders that way; the evaluator's
/// Comparison arm treats it as a stable fixpoint for symbolic operands.
fn symbolic_comparison_chain(args: &[Expr], op: ComparisonOp) -> Expr {
  Expr::Comparison {
    operands: args.to_vec(),
    operators: vec![op; args.len().saturating_sub(1)],
  }
}

/// Equality verdict for a pair involving infinities, per wolframscript:
/// `None` when neither operand is an infinity (proceed normally),
/// `Some(None)` when indeterminate (ComplexInfinity vs any infinity —
/// stay unevaluated), `Some(Some(eq))` when decisive: an infinity never
/// equals a finite numeric quantity, and two explicit directions compare
/// by direction (Infinity == DirectedInfinity[I] → False).
/// `Indeterminate` compares to nothing — not even to itself — so `Equal` and
/// `Unequal` stay unevaluated whenever one operand is it. (`SameQ` is
/// structural and still says `True`.)
fn is_indeterminate(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "Indeterminate")
}

pub fn infinity_equal_verdict(a: &Expr, b: &Expr) -> Option<Option<bool>> {
  // `x Infinity` has no direction to compare.
  let undirected = |e: &Expr| {
    let factors =
      crate::functions::polynomial_ast::collect_multiplicative_factors(e);
    factors.len() > 1
      && factors
        .iter()
        .any(|f| matches!(f, Expr::Identifier(s) if s == "Infinity"))
      && factors.iter().any(|f| {
        !crate::functions::predicate_ast::is_directed_infinity(f)
          && !crate::functions::predicate_ast::is_numeric_q(f)
      })
  };
  if undirected(a) || undirected(b) {
    return Some(None);
  }
  // None = not an infinity; Some(None) = ComplexInfinity (direction
  // unknown); Some(Some(d)) = explicit direction d.
  fn inf_direction(e: &Expr) -> Option<Option<String>> {
    match e {
      Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity" => {
        Some(None)
      }
      Expr::FunctionCall { name, args } if name == "DirectedInfinity" => {
        match args.len() {
          0 => Some(None),
          1 => Some(Some(expr_to_string(&args[0]))),
          _ => None,
        }
      }
      _ => {
        if crate::functions::predicate_ast::is_directed_infinity(e) {
          if crate::functions::math_ast::is_neg_infinity(e) {
            Some(Some("-1".to_string()))
          } else {
            Some(Some("1".to_string()))
          }
        } else {
          None
        }
      }
    }
  }

  let (ka, kb) = (inf_direction(a), inf_direction(b));
  match (&ka, &kb) {
    (None, None) => None,
    (Some(_), None) | (None, Some(_)) => {
      let finite = if ka.is_some() { b } else { a };
      if crate::functions::predicate_ast::is_numeric_q(finite) {
        Some(Some(false))
      } else {
        None // symbolic operand — leave to the normal machinery
      }
    }
    (Some(None), Some(_)) | (Some(_), Some(None)) => Some(None),
    (Some(Some(d1)), Some(Some(d2))) => Some(Some(d1 == d2)),
  }
}

/// Whether `a` and `b` can be proven to never be equal, no matter what any
/// bare symbol nested inside either one is later bound to — e.g. comparing
/// a `List` and a `Rule[…]`, or two `List`s of different lengths, is decided
/// this way regardless of what values their elements hold: `{{x -> 1}} ==
/// {{}}` is `False` even though `x` is unbound, since the outer lengths (1
/// vs. 1) match but the inner ones (1 vs. 0) never can. Returns `false`
/// whenever it cannot decide, so the caller falls back to leaving the
/// comparison symbolic rather than concluding `False` outright.
pub fn structurally_unequal(a: &Expr, b: &Expr) -> bool {
  // A bare symbol is still an open variable — it could be bound to
  // anything, so nothing touching it can be decided this way.
  if matches!(a, Expr::Identifier(_)) || matches!(b, Expr::Identifier(_)) {
    return false;
  }
  // Lists are compared element by element; rules are not compared part by
  // part at all — `(1 -> 1) == (1 -> 2)` stays unevaluated in wolframscript.
  let is_rule =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  if is_rule(a) || is_rule(b) {
    return false;
  }
  match (a, b) {
    (Expr::List(a1), Expr::List(a2)) => {
      a1.len() != a2.len()
        || a1
          .iter()
          .zip(a2.iter())
          .any(|(x, y)| structurally_unequal(x, y))
    }
    (Expr::List(_), _) | (_, Expr::List(_)) => false,
    _ => {
      use crate::functions::math_ast::try_eval_to_f64;
      match (try_eval_to_f64(a), try_eval_to_f64(b)) {
        (Some(x), Some(y)) => !leaves_numerically_equal(a, b, x, y),
        _ => matches!((a, b), (Expr::String(x), Expr::String(y)) if x != y),
      }
    }
  }
}

/// Whether `a == b` cannot be decided from the shapes involved, once
/// [`structurally_unequal`] has found no definite difference: a `List` or a
/// rule lined up against anything not identical to it, at the top or in
/// corresponding elements of equal-length lists. wolframscript leaves
/// `{1, 2} == 0`, `{1} == {{1}}` and `(1 -> 1) == (1 -> 2)` unevaluated
/// (Solve relies on `{e1, e2, …} == 0` staying that way, to thread the
/// scalar across the list itself), rather than calling them False.
pub fn equality_undecidable(a: &Expr, b: &Expr) -> bool {
  let structured = |e: &Expr| {
    matches!(
      e,
      Expr::List(_) | Expr::Rule { .. } | Expr::RuleDelayed { .. }
    )
  };
  match (a, b) {
    (Expr::List(x), Expr::List(y)) => {
      x.len() == y.len()
        && x
          .iter()
          .zip(y.iter())
          .any(|(p, q)| equality_undecidable(p, q))
    }
    _ if structured(a) || structured(b) => {
      expr_to_string(a) != expr_to_string(b) && !all_components_equal(a, b)
    }
    _ => false,
  }
}

/// Whether two exact numbers whose machine values differ are nonetheless
/// equal. The machine difference is judged against the size of the terms
/// that cancel in it (`numeric_real_sign`), not of the values: comparing a
/// long radical expression with 0, the value itself is the rounding noise.
/// An algebraic difference that stays 0 through the extra precision is 0;
/// anything else is left to [`exact_numbers_coincide`]. `None` when the
/// numbers agree as far as can be told but nothing proves them equal.
fn exact_difference_vanishes(
  a: &Expr,
  b: &Expr,
  fa: f64,
  fb: f64,
) -> Option<bool> {
  fn algebraic(e: &Expr) -> bool {
    match e {
      Expr::Integer(_) | Expr::BigInteger(_) => true,
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Rational" | "Plus" | "Times" | "Sqrt" => args.iter().all(algebraic),
        "Power" if args.len() == 2 => {
          algebraic(&args[0])
            && matches!(&args[1], Expr::Integer(_))
              | matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Rational")
        }
        _ => false,
      },
      Expr::BinaryOp { left, right, .. } => algebraic(left) && algebraic(right),
      Expr::UnaryOp { operand, .. } => algebraic(operand),
      _ => false,
    }
  }
  let difference = crate::helpers::plus2(
    a.clone(),
    crate::helpers::times2(Expr::Integer(-1), b.clone()),
  );
  // With other constants (`E - 1/E`), only values that nearly agree need it.
  let is_algebraic = algebraic(&difference);
  if is_algebraic || (fa - fb).abs() <= 1e-6 * fa.abs().max(fb.abs()).max(1.0) {
    use crate::functions::math_ast::{NumericSign, numeric_real_sign};
    // (Nothing proves values of special functions equal.)
    let provable = is_algebraic || is_elementary_number(&difference);
    match quietly_sign(&difference).filter(|sign| {
      provable || matches!(sign, NumericSign::Known(s) if *s != 0)
    }) {
      Some(NumericSign::Known(s)) => return Some(s == 0),
      Some(NumericSign::Undecidable) => return Some(true),
      None => {}
    }
    fn quietly_sign(e: &Expr) -> Option<NumericSign> {
      let snapshot = crate::snapshot_warnings();
      crate::push_quiet();
      let v = crate::evaluator::evaluate_expr_to_expr(e)
        .ok()
        .and_then(|v| numeric_real_sign(&v));
      crate::pop_quiet();
      crate::restore_warnings(snapshot);
      v
    }
  }
  exact_numbers_coincide(a, b, fa, fb)
}

/// Whether `e` is built from elementary functions, whose identities
/// wolframscript proves. It proves none of those between special functions
/// (`Erf[1] + Erfc[1] == 1` stays unevaluated).
fn is_elementary_number(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      !matches!(
        name.as_str(),
        "ProductLog"
          | "Gamma"
          | "LogGamma"
          | "Beta"
          | "PolyGamma"
          | "Zeta"
          | "PolyLog"
          | "Erf"
          | "Erfc"
          | "Erfi"
          | "InverseErf"
          | "InverseErfc"
          | "FresnelS"
          | "FresnelC"
          | "ExpIntegralE"
          | "ExpIntegralEi"
          | "LogIntegral"
          | "SinIntegral"
          | "CosIntegral"
          | "SinhIntegral"
          | "CoshIntegral"
          | "BesselJ"
          | "BesselY"
          | "BesselI"
          | "BesselK"
          | "AiryAi"
          | "AiryBi"
          | "EllipticK"
          | "EllipticE"
          | "EllipticF"
          | "EllipticPi"
          | "Hypergeometric0F1"
          | "Hypergeometric1F1"
          | "Hypergeometric2F1"
          | "HypergeometricPFQ"
      ) && args.iter().all(is_elementary_number)
    }
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .all(is_elementary_number),
  }
}

fn exact_numbers_coincide(
  a: &Expr,
  b: &Expr,
  fa: f64,
  fb: f64,
) -> Option<bool> {
  let proven = is_elementary_number(a) && is_elementary_number(b);
  let agree = proven.then_some(true);
  let scale = fa.abs().max(fb.abs());
  // Against zero the machine values carry only rounding noise (an exact
  // zero written as `-g + g (2 + g)/(2 + g)` evaluates to `-1.1*^-16`), so
  // the quick rejection measures the difference absolutely there. It is
  // generous: the machine values of large canceling sums of radicals and
  // trig values (the back-substituted root of a radical system) can be off
  // by far more than a few ulps, so only a clear gap is rejected on them;
  // anything closer is decided by the high-precision difference below.
  if (fa - fb).abs() > scale.max(1.0) * 1e-6 {
    return Some(false);
  }
  let difference = crate::helpers::call(
    "N",
    vec![
      crate::helpers::plus2(
        a.clone(),
        crate::helpers::times2(Expr::Integer(-1), b.clone()),
      ),
      Expr::Integer(80),
    ],
  );
  let magnitude = match &crate::evaluator::evaluate_expr_to_expr(&difference) {
    Ok(Expr::Integer(n)) => *n as f64,
    Ok(Expr::Real(r)) => *r,
    Ok(Expr::BigFloat(digits, _)) => {
      // `1.23…*^-97` is beyond f64's range for very small differences.
      let (mantissa, exponent) =
        crate::functions::math_ast::numerical::split_compact_digits(digits)
          .unwrap_or((digits.as_str(), 0));
      let mantissa: f64 = mantissa.parse().unwrap_or(f64::NAN);
      let exponent = exponent as i32;
      if mantissa == 0.0 {
        0.0
      } else {
        return if mantissa.abs().log10() + f64::from(exponent)
          < scale.max(f64::MIN_POSITIVE).log10() - 70.0
        {
          agree
        } else {
          Some(false)
        };
      }
    }
    // No arbitrary-precision value: only a gap the machine numbers resolve
    // tells the two apart.
    _ if !proven && (fa - fb).abs() <= scale.max(1.0) * 1e-13 => return None,
    _ => return Some(false),
  };
  if magnitude.abs() <= scale * 1e-70 {
    agree
  } else {
    Some(false)
  }
}

/// Verdict for `Equal` over numeric complex constants such as `1 + I`.
/// `None` when an operand is not a plain complex number, or when two exact
/// operands agree to within machine precision without being identical (left
/// for the symbolic machinery rather than guessed).
pub fn complex_constants_equal(args: &[Expr]) -> Option<bool> {
  use crate::functions::math_ast::numeric_utils::try_extract_complex_f64;
  // (Through `N` for a value that shows no `I`: `ArcSin[2]`.)
  let parts: Vec<(f64, f64)> = args
    .iter()
    .map(|a| {
      try_extract_complex_f64(a)
        .or_else(|| crate::functions::math_ast::numeric_complex_value(a))
    })
    .collect::<Option<_>>()?;
  if parts.iter().any(|(r, i)| !r.is_finite() || !i.is_finite()) {
    return None;
  }
  let any_inexact = args.iter().any(|a| expr_to_string(a).contains('.'));
  let (r0, i0) = parts[0];
  let mut all_same = true;
  for (k, &(r, i)) in parts.iter().enumerate().skip(1) {
    let scale = r0.abs().max(i0.abs()).max(r.abs()).max(i.abs());
    let diff = (r - r0).abs().max((i - i0).abs());
    if diff == 0.0 {
      continue;
    }
    if any_inexact {
      if diff > scale * 2.0_f64.powi(-46) {
        return Some(false);
      }
      continue;
    }
    // The machine values of exact operands carry the rounding error of the
    // terms that canceled in them, which can dwarf the result itself:
    // `((3*10^8 - I Sqrt[10])/10^9 - 3/10)^2` comes out with an imaginary
    // part of `-3.5*^-25` against a value of `-1.*^-17`. So the exact
    // difference decides, and only failing that a clear machine gap.
    match exact_complex_numbers_coincide(&args[0], &args[k], scale) {
      Some(true) => {}
      Some(false) => return Some(false),
      None if diff > scale * 1e-6 => return Some(false),
      None => all_same = false,
    }
  }
  if all_same || any_inexact {
    Some(true)
  } else {
    None
  }
}

/// Whether two exact complex numbers are equal, judged from their
/// difference: `Some(true)` when it expands to zero or vanishes to 70 digits
/// between elementary numbers, `Some(false)` when its high-precision value
/// is clearly away from zero relative to `scale`, the size of the operands,
/// and `None` when neither can be told.
fn exact_complex_numbers_coincide(
  a: &Expr,
  b: &Expr,
  scale: f64,
) -> Option<bool> {
  let difference = crate::helpers::plus2(
    a.clone(),
    crate::helpers::times2(Expr::Integer(-1), b.clone()),
  );
  let evaluate = |head: &str, args: Vec<Expr>| {
    crate::quietly(|| {
      crate::evaluator::evaluate_expr_to_expr(&crate::helpers::call(head, args))
    })
    .ok()
  };
  if matches!(
    evaluate("Expand", vec![difference.clone()]),
    Some(Expr::Integer(0))
  ) {
    return Some(true);
  }
  let value = evaluate("N", vec![difference, Expr::Integer(80)])?;
  // A part's base-10 exponent, `None` for zero or anything not a number.
  let exponent = |part: Expr| -> Option<Option<f64>> {
    match &part {
      Expr::Integer(0) => Some(None),
      Expr::Integer(n) => Some(Some((*n as f64).abs().log10())),
      Expr::Real(r) if *r == 0.0 => Some(None),
      Expr::Real(r) => Some(Some(r.abs().log10())),
      Expr::BigFloat(digits, _) => {
        let (mantissa, exp) =
          crate::functions::math_ast::numerical::split_compact_digits(digits)
            .unwrap_or((digits.as_str(), 0));
        let mantissa: f64 = mantissa.parse().ok()?;
        Some(
          (mantissa != 0.0)
            .then(|| mantissa.abs().log10() + f64::from(exp as i32)),
        )
      }
      _ => None,
    }
  };
  let re = exponent(evaluate("Re", vec![value.clone()])?)?;
  let im = exponent(evaluate("Im", vec![value])?)?;
  let threshold = scale.max(f64::MIN_POSITIVE).log10() - 70.0;
  if [re, im].iter().flatten().any(|e| *e >= threshold) {
    Some(false)
  } else {
    // Agreement to 70 digits proves the identity between elementary
    // numbers, as it does for real ones (see `exact_numbers_coincide`).
    (is_elementary_number(a) && is_elementary_number(b)).then_some(true)
  }
}

/// Equal[a, b] or a == b - Tests for equality
/// Returns True if all args are identical, False if all are numeric and differ,
/// or stays symbolic (unevaluated) if args contain symbols and aren't identical.
/// [`array_object_verdict`] for the operands of a chain of one operator.
pub fn array_comparison(
  values: &[Expr],
  operators: &[ComparisonOp],
) -> Result<Option<Expr>, InterpreterError> {
  let all = |op: ComparisonOp| operators.iter().all(|o| *o == op);
  if all(ComparisonOp::Equal) {
    array_object_verdict(values, equal_ast)
  } else if all(ComparisonOp::NotEqual) {
    array_object_verdict(values, unequal_ast)
  } else {
    Ok(None)
  }
}

/// A comparison with packed, sparse or structured arrays decides on the lists
/// they stand for; `None` when there is no such operand or no decision.
fn array_object_verdict(
  args: &[Expr],
  compare: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Result<Option<Expr>, InterpreterError> {
  let is_array_object = |e: &Expr| {
    crate::functions::list_helpers_ast::is_sparse_array_object(e)
      || crate::functions::linear_algebra_ast::is_structured_matrix(e)
      || matches!(e, Expr::FunctionCall { name, .. }
        if name == "NumericArray" || name == "ByteArray")
  };
  if !args.iter().any(is_array_object) {
    return Ok(None);
  }
  let dense: Vec<Expr> = args
    .iter()
    .map(|a| {
      if is_array_object(a) {
        evaluate_expr_to_expr(&call1("Normal", a.clone()))
      } else {
        Ok(a.clone())
      }
    })
    .collect::<Result<_, _>>()?;
  if dense.iter().any(is_array_object) {
    return Ok(None);
  }
  let verdict = compare(&dense)?;
  Ok(
    matches!(&verdict, Expr::Identifier(b) if b == "True" || b == "False")
      .then_some(verdict),
  )
}

pub fn equal_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Equal[] and Equal[x] return True (like wolframscript)
  if args.len() < 2 {
    return Ok(bool_expr(true));
  }
  if let Some(verdict) = array_object_verdict(args, equal_ast)? {
    return Ok(verdict);
  }

  // Nothing is known to equal (or differ from) Indeterminate, not even itself:
  // the comparison stays unevaluated rather than deciding structurally.
  if args.iter().any(is_indeterminate) {
    return Ok(symbolic_comparison_chain(args, ComparisonOp::Equal));
  }

  // Infinity rules run before the string-identity fast path so
  // ComplexInfinity == ComplexInfinity stays unevaluated.
  for pair in args.windows(2) {
    match infinity_equal_verdict(&pair[0], &pair[1]) {
      Some(Some(false)) => {
        return Ok(bool_expr(false));
      }
      Some(None) => {
        return Ok(symbolic_comparison_chain(args, ComparisonOp::Equal));
      }
      _ => {}
    }
  }

  // Enharmonic MusicPitch equality (WL 15): two `MusicPitch` objects are equal
  // when they denote the same sounding pitch, so `MusicPitch["C#"]` equals
  // `MusicPitch["Db"]`. Compares by MIDI number across every form.
  if args.iter().all(
    |a| matches!(a, Expr::FunctionCall { name, .. } if name == "MusicPitch"),
  ) {
    let midis: Option<Vec<i128>> = args
      .iter()
      .map(crate::functions::music_ast::music_pitch_midi)
      .collect();
    if let Some(midis) = midis {
      let all_equal = midis.iter().all(|m| *m == midis[0]);
      return Ok(bool_expr(all_equal));
    }
  }

  use crate::functions::math_ast::try_eval_to_f64;

  // The display form plus the identity of anything it summarizes (a
  // Graph's `Graph[<v>, <e>]`, nested images and graphics).
  let identity =
    |e: &Expr| expr_to_string(e) + &crate::syntax::graphics_identity_suffix(e);
  let first_str = identity(&args[0]);
  let mut all_identical = true;

  for arg in args.iter().skip(1) {
    // `expr_to_string` reports every `Image[…]` as the same `-Image-`
    // display placeholder, so the string fast path below would treat any
    // two images as Equal regardless of their pixel data. Compare the
    // actual raster content instead whenever either side is an image.
    if matches!(&args[0], Expr::Image { .. } | Expr::Graphics { .. })
      || matches!(arg, Expr::Image { .. } | Expr::Graphics { .. })
    {
      if !crate::evaluator::pattern_matching::expr_equal(&args[0], arg) {
        all_identical = false;
        break;
      }
      continue;
    }
    // Held operators whose spelling hides their nesting compare by
    // structure (see `has_hidden_nesting`).
    let val_str = identity(arg);
    if val_str != first_str
      || ((has_hidden_nesting(&args[0]) || has_hidden_nesting(arg))
        && !same_with_tolerant_reals(&args[0], arg))
    {
      all_identical = false;
      break;
    }
  }

  if all_identical {
    return Ok(bool_expr(true));
  }

  // Lists of the same length compare element by element: one pair known to
  // differ decides False (`{15 Degree, x} == {Infinity, y}`), and every pair
  // known equal decides True.
  if args.len() == 2
    && let Some(verdict) = lists_elementwise_equal(&args[0], &args[1])?
  {
    return Ok(bool_expr(verdict));
  }

  // Graphs are equal only when they are the same graph.
  let is_graph =
    |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Graph");
  if args.iter().all(is_graph) {
    return Ok(bool_expr(false));
  }

  // Any other equality touching a MusicPitch stays unevaluated, matching
  // Wolfram: only the all-pitch enharmonic rule above resolves, so e.g.
  // `MusicPitch["C"] == 5` echoes back.
  if args.iter().any(
    |a| matches!(a, Expr::FunctionCall { name, .. } if name == "MusicPitch"),
  ) {
    return Ok(symbolic_comparison_chain(args, ComparisonOp::Equal));
  }

  // Check if all args are numeric
  let nums: Vec<Option<f64>> = args.iter().map(try_eval_to_f64).collect();
  if nums.iter().all(std::option::Option::is_some) {
    // `Equal` compares machine-precision Reals up to the last ~7 bits (the
    // f64 "guard" bits wolframscript ignores). Promote to exact comparison
    // only if no operand is a Real; otherwise two values that differ by at
    // most `2^-46 · max(|a|, |b|)` are considered equal.
    //
    // When any operand is a BigFloat with low precision p, also widen the
    // tolerance to `10^-p · max(|a|, |b|)`: 3.1416 == 3.14`2 should be
    // True because the shorter operand only commits to ~2 digits.
    let any_real = args.iter().any(|a| {
      matches!(a, Expr::Real(_) | Expr::BigFloat(_, _))
        || matches!(a, Expr::UnaryOp { operand, .. }
          if matches!(operand.as_ref(), Expr::Real(_)))
    });
    let min_bigfloat_precision: Option<f64> = args
      .iter()
      .filter_map(|a| match a {
        Expr::BigFloat(_, p) => Some(*p),
        _ => None,
      })
      .reduce(f64::min);
    let first = nums[0].unwrap();
    let mut undecided = false;
    for (i, n) in nums.iter().enumerate().skip(1) {
      let v = n.unwrap();
      if let Some(order) = crate::evaluator::core_eval::precise_ord(
        &args[0], &args[i],
      )
      .or_else(|| {
        // Machine values that overflowed or underflowed cannot tell the
        // operands apart.
        (any_real
          && (!first.is_finite()
            || !v.is_finite()
            || (first == 0.0 && v == 0.0)))
          .then(|| {
            crate::evaluator::core_eval::big_range_ord(&args[0], &args[i])
          })
          .flatten()
      }) {
        if order.is_ne() {
          return Ok(bool_expr(false));
        }
        continue;
      }
      if any_real {
        let mut tol = f64::max(first.abs(), v.abs()) * (2.0_f64).powi(-46);
        if let Some(p) = min_bigfloat_precision {
          // wolframscript's `Equal` is more lenient than
          // `|a - b| < 10^-p`: it returns True whenever the
          // precision of the difference is below 1 (i.e. the
          // result has no significant digit). Practically this
          // works out to roughly an extra decade of slack —
          // `13.1416``4 == 13.1413``4 → True` even though
          // `|Δ| = 3e-4 > 10^-5.12`. Use `10^-(p - 1)` as the
          // tolerance for precision-tagged operands so low-
          // precision near-equal accuracy literals match
          // wolframscript.
          let widened_p = (p - 1.0).max(0.0);
          let prec_tol =
            f64::max(first.abs(), v.abs()) * 10.0_f64.powf(-widened_p);
          if prec_tol > tol {
            tol = prec_tol;
          }
        }
        if (first - v).abs() > tol && first != v {
          return Ok(bool_expr(false));
        }
      // Exact operands compare exactly even when their machine values
      // coincide: `Equal[1, 1 + 10^-17]` is False.
      } else {
        match exact_difference_vanishes(&args[0], &args[i], first, v) {
          Some(true) => {}
          Some(false) => return Ok(bool_expr(false)),
          None => undecided = true,
        }
      }
    }
    if undecided {
      return Ok(symbolic_comparison_chain(args, ComparisonOp::Equal));
    }
    return Ok(bool_expr(true));
  }

  // Numeric complex constants (`1 + I`, `2.5 - 3 I`) compare by their real and
  // imaginary parts; the real-only path above cannot see them.
  if let Some(verdict) = complex_constants_equal(args) {
    return Ok(bool_expr(verdict));
  }

  // Structured operands sharing head and arity are equal when every component
  // is determinably equal — e.g. `RGBColor[0., 0., 1.] == RGBColor[0, 0, 1]`.
  // Only ever concludes True here; mismatches fall through to the symbolic
  // form (Wolfram leaves `f[1.] == f[2]` unevaluated, not False).
  if matches!(&args[0], Expr::FunctionCall { .. } | Expr::List(_))
    && args
      .iter()
      .skip(1)
      .all(|a| all_components_equal(&args[0], a))
  {
    return Ok(bool_expr(true));
  }

  // A structural shape mismatch (different list lengths, or a `List` lined
  // up against a `Rule`) decides `Equal` regardless of any free symbol
  // nested inside — e.g. `{{x -> 1}} == {{}}` is `False` even though `x` is
  // never bound, because no value of `x` changes the outer shapes involved.
  if args.windows(2).any(|w| structurally_unequal(&w[0], &w[1])) {
    return Ok(bool_expr(false));
  }

  // Only stay symbolic if at least one arg has free symbols, or the shapes
  // compared cannot decide it
  if args.iter().any(crate::evaluator::has_free_symbols)
    || args.windows(2).any(|w| equality_undecidable(&w[0], &w[1]))
  {
    Ok(symbolic_comparison_chain(args, ComparisonOp::Equal))
  } else {
    // No free symbols, not identical → False
    Ok(bool_expr(false))
  }
}

/// Decides `a == b` for two lists of the same length from their elements,
/// as Wolfram does: `Some(false)` as soon as one pair of corresponding
/// elements is known to differ, `Some(true)` when every pair is known to be
/// equal, and `None` when the lists are not comparable this way or some pair
/// stays undecided.
pub fn lists_elementwise_equal(
  a: &Expr,
  b: &Expr,
) -> Result<Option<bool>, InterpreterError> {
  let (Expr::List(xs), Expr::List(ys)) = (a, b) else {
    return Ok(None);
  };
  if xs.len() != ys.len() {
    return Ok(None);
  }
  let mut all_true = true;
  for (x, y) in xs.iter().zip(ys) {
    match equal_ast(&[x.clone(), y.clone()])? {
      Expr::Identifier(ref s) if s == "False" => return Ok(Some(false)),
      Expr::Identifier(ref s) if s == "True" => {}
      _ => all_true = false,
    }
  }
  Ok(all_true.then_some(true))
}

/// Unequal[a, b] or a != b - Tests for inequality
/// Returns False if any args are identical, True if all are numeric and pairwise different,
/// or stays symbolic (unevaluated) if args contain symbols and aren't identical.
pub fn unequal_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "Unequal expects at least 2 arguments".into(),
    ));
  }
  if let Some(verdict) = array_object_verdict(args, unequal_ast)? {
    return Ok(verdict);
  }

  if args.iter().any(is_indeterminate) {
    return Ok(symbolic_comparison_chain(args, ComparisonOp::NotEqual));
  }

  // Infinity rules run before the duplicate collapse so
  // ComplexInfinity != ComplexInfinity stays unevaluated while
  // ComplexInfinity != -1/2 is True.
  let mut infinity_decided = 0usize;
  for i in 0..args.len() {
    for j in i + 1..args.len() {
      match infinity_equal_verdict(&args[i], &args[j]) {
        Some(Some(true)) => {
          return Ok(bool_expr(false));
        }
        Some(Some(false)) => infinity_decided += 1,
        Some(None) => {
          return Ok(symbolic_comparison_chain(args, ComparisonOp::NotEqual));
        }
        None => {}
      }
    }
  }
  // All pairs decided unequal by the infinity rules (e.g. the 2-operand
  // ComplexInfinity != -1/2) — True without consulting the numeric path.
  if infinity_decided == args.len() * (args.len() - 1) / 2 {
    return Ok(bool_expr(true));
  }

  use crate::functions::math_ast::try_eval_to_f64;

  let strs: Vec<String> = args.iter().map(expr_to_string).collect();
  let has_free = args.iter().any(crate::evaluator::has_free_symbols);

  // For symbolic chains, Wolfram only collapses Unequal to False when the
  // *first* pair is structurally identical (a != a != b → False, but
  // a != b != a and b != a != a stay unevaluated). For all-numeric / all-string args,
  // any duplicate (even non-adjacent) collapses to False.
  // Two operands also count as "equal" when they share head and arity with
  // every leaf determinably equal, e.g. RGBColor[0., 0., 1.] != RGBColor[0,
  // 0, 1] is False.
  // `expr_to_string` reports every `Image[…]` as the same `-Image-` display
  // placeholder, so the string-identity checks above would treat any two
  // images as a duplicate pair regardless of their pixel data — compare
  // those pairs structurally instead.
  let pair_identical = |i: usize, j: usize| {
    if matches!(args[i], Expr::Image { .. } | Expr::Graphics { .. })
      || matches!(args[j], Expr::Image { .. } | Expr::Graphics { .. })
    {
      crate::evaluator::pattern_matching::expr_equal(&args[i], &args[j])
    } else {
      strs[i] == strs[j] || all_components_equal(&args[i], &args[j])
    }
  };
  if has_free {
    // (Pairs of distinct values at the start are passed over.)
    for i in 0..strs.len() - 1 {
      if pair_identical(i, i + 1) {
        return Ok(bool_expr(false));
      }
      if crate::evaluator::has_free_symbols(&args[i])
        || crate::evaluator::has_free_symbols(&args[i + 1])
      {
        break;
      }
    }
  } else {
    for i in 0..strs.len() {
      for j in i + 1..strs.len() {
        if pair_identical(i, j) {
          return Ok(bool_expr(false));
        }
      }
    }
  }

  // Wolfram has no Unequal rule for MusicPitch: `!=` involving distinct pitch
  // objects stays unevaluated (only Equal compares enharmonically), while
  // structurally identical operands already collapsed to False above.
  if args.iter().any(
    |a| matches!(a, Expr::FunctionCall { name, .. } if name == "MusicPitch"),
  ) {
    return Ok(symbolic_comparison_chain(args, ComparisonOp::NotEqual));
  }

  // Check if all args are numeric
  let nums: Vec<Option<f64>> = args.iter().map(try_eval_to_f64).collect();
  if nums.iter().all(std::option::Option::is_some) {
    // Structurally different numbers can still be `Equal` within machine
    // tolerance (`0.1 + 0.2 != 0.3` is False), so decide each pair with the
    // canonical `Equal` rather than assuming they differ.
    let mut undecided = false;
    for i in 0..args.len() {
      for j in i + 1..args.len() {
        let pair = [args[i].clone(), args[j].clone()];
        match equal_ast(&pair)? {
          Expr::Identifier(ref s) if s == "True" => {
            return Ok(bool_expr(false));
          }
          Expr::Identifier(_) => {}
          _ => undecided = true,
        }
      }
    }
    if undecided {
      return Ok(symbolic_comparison_chain(args, ComparisonOp::NotEqual));
    }
    return Ok(bool_expr(true));
  }

  if args.len() == 2
    && let Some(equal) = complex_constants_equal(args)
  {
    return Ok(bool_expr(!equal));
  }

  if args.len() == 2
    && let Some(equal) = lists_elementwise_equal(&args[0], &args[1])?
  {
    return Ok(bool_expr(!equal));
  }

  // For the common 2-argument form, a structural shape mismatch (different
  // list lengths, or a `List` lined up against a `Rule`) decides `Unequal`
  // regardless of any free symbol nested inside, mirroring the analogous
  // `Equal` rule above.
  if args.len() == 2 && structurally_unequal(&args[0], &args[1]) {
    return Ok(bool_expr(true));
  }

  // Only stay symbolic if at least one arg has free symbols, or the shapes
  // compared cannot decide it
  if has_free || args.windows(2).any(|w| equality_undecidable(&w[0], &w[1])) {
    Ok(symbolic_comparison_chain(args, ComparisonOp::NotEqual))
  } else {
    // No free symbols, pairwise different → True
    Ok(bool_expr(true))
  }
}

/// Helper to extract numeric value from Expr — delegates to try_eval_to_f64_with_infinity for full recursive evaluation
fn expr_to_num(expr: &Expr) -> Option<f64> {
  crate::functions::math_ast::try_eval_to_f64_with_infinity(expr)
}

/// Boole[expr] - Converts True to 1 and False to 0
pub fn boole_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Boole expects exactly 1 argument".into(),
    ));
  }

  let evaluated = evaluate_expr_to_expr(&args[0])?;
  match as_bool(&evaluated) {
    Some(true) => Ok(Expr::Integer(1)),
    Some(false) => Ok(Expr::Integer(0)),
    None => Ok(call1("Boole", evaluated)),
  }
}

/// TrueQ[expr] - Returns True if expr is explicitly True
pub fn true_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "TrueQ expects exactly 1 argument".into(),
    ));
  }

  // The argument is evaluated already (evaluating it again would repeat
  // its messages).
  Ok(bool_expr(
    matches!(&args[0], Expr::Identifier(s) if s == "True"),
  ))
}

/// Implies[a, b] - Logical implication (a implies b, i.e., !a || b)
pub fn implies_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Implies expects exactly 2 arguments".into(),
    ));
  }

  let a = evaluate_expr_to_expr(&args[0])?;
  match as_bool(&a) {
    Some(false) => Ok(bool_expr(true)), // False implies anything
    Some(true) => {
      let b = evaluate_expr_to_expr(&args[1])?;
      match as_bool(&b) {
        Some(val) => Ok(bool_expr(val)),
        None => Ok(b), // True implies symbolic expr → return the expr
      }
    }
    // Symbolic antecedent: simplify based on the consequent.
    None => {
      let b = evaluate_expr_to_expr(&args[1])?;
      match as_bool(&b) {
        // Implies[a, True] → True (anything implies a truth).
        Some(true) => Ok(bool_expr(true)),
        // Implies[a, False] → Not[a].
        Some(false) => not_ast(&[a]),
        None => {
          // Implies[a, a] → True.
          if expr_to_string(&a) == expr_to_string(&b) {
            Ok(bool_expr(true))
          } else {
            Ok(call("Implies", vec![a, b]))
          }
        }
      }
    }
  }
}

/// Nand[expr1, expr2, ...] - Logical NAND (Not And)
pub fn nand_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Nand[] = Not[And[]] = Not[True] = False
  if args.is_empty() {
    return Ok(bool_expr(false));
  }
  // Nand[a] = Not[a]
  if args.len() == 1 {
    let evaluated = evaluate_expr_to_expr(&args[0])?;
    return not_ast(&[evaluated]);
  }

  let mut remaining = Vec::new();
  for arg in args {
    let evaluated = evaluate_expr_to_expr(arg)?;
    match as_bool(&evaluated) {
      Some(false) => return Ok(bool_expr(true)),
      Some(true) => {} // Skip True values
      None => remaining.push(evaluated),
    }
  }
  match remaining.len() {
    // All were True → Nand is Not[And[]] = Not[True] = False.
    0 => Ok(bool_expr(false)),
    // A lone surviving operand collapses to its negation: Nand[a, True] -> !a.
    1 => not_ast(&[remaining.into_iter().next().unwrap()]),
    // Some symbolic: Nand[remaining...]
    _ => Ok(call("Nand", remaining)),
  }
}

/// Nor[expr1, expr2, ...] - Logical NOR (Not Or)
pub fn nor_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Nor[] = Not[Or[]] = Not[False] = True
  if args.is_empty() {
    return Ok(bool_expr(true));
  }
  // Nor[a] = Not[a]
  if args.len() == 1 {
    let evaluated = evaluate_expr_to_expr(&args[0])?;
    return not_ast(&[evaluated]);
  }

  let mut remaining = Vec::new();
  for arg in args {
    let evaluated = evaluate_expr_to_expr(arg)?;
    match as_bool(&evaluated) {
      Some(true) => return Ok(bool_expr(false)),
      Some(false) => {} // Skip False values
      None => remaining.push(evaluated),
    }
  }
  match remaining.len() {
    // All were False → Nor is Not[Or[]] = Not[False] = True.
    0 => Ok(bool_expr(true)),
    // A lone surviving operand collapses to its negation: Nor[a, False] -> !a.
    1 => not_ast(&[remaining.into_iter().next().unwrap()]),
    // Some symbolic: Nor[remaining...]
    _ => Ok(call("Nor", remaining)),
  }
}

/// Equivalent[expr1, expr2, ...] - True if all args have the same truth value
pub fn equivalent_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Equivalent[] and Equivalent[a] are vacuously True.
  if args.len() < 2 {
    return Ok(bool_expr(true));
  }

  let mut has_true = false;
  let mut has_false = false;
  let mut remaining = Vec::new();

  for arg in args {
    let evaluated = evaluate_expr_to_expr(arg)?;
    match as_bool(&evaluated) {
      Some(true) => has_true = true,
      Some(false) => has_false = true,
      None => remaining.push(evaluated),
    }
  }

  // Duplicate operands are redundant (Equivalent[a, b, a] == Equivalent[a, b]),
  // matching wolframscript. Keep first-occurrence order.
  let mut seen = std::collections::HashSet::new();
  remaining.retain(|e| seen.insert(expr_to_string(e)));

  // If we have both True and False, it's False
  if has_true && has_false {
    return Ok(bool_expr(false));
  }

  // If all are known and the same value, it's True
  if remaining.is_empty() {
    return Ok(bool_expr(true));
  }

  // If some symbolic: the presence of an explicit True or False reduces
  // the chain to logical conjunction/disjunction over the symbolic terms:
  // - Equivalent[..., True, ...] = And[symbolic...]
  // - Equivalent[..., False, ...] = And[Not[symbolic]...]  (symbolic all False)
  // Without any boolean literal, keep the call symbolic.
  if has_true {
    if remaining.len() == 1 {
      return Ok(remaining.into_iter().next().unwrap());
    }
    return Ok(call("And", remaining));
  }
  if has_false {
    let negated: Vec<Expr> =
      remaining.into_iter().map(|e| call1("Not", e)).collect();
    if negated.len() == 1 {
      return Ok(negated.into_iter().next().unwrap());
    }
    return Ok(call("And", negated));
  }
  // No boolean literal: a single distinct operand (e.g. Equivalent[a, a]) is
  // vacuously True; otherwise keep the deduplicated chain symbolic.
  if remaining.len() <= 1 {
    return Ok(bool_expr(true));
  }
  Ok(call("Equivalent", remaining))
}

/// Evaluate `body` over every True/False assignment of each variable group,
/// one nesting level per group. Within a group the first variable cycles
/// slowest (MSB) and True comes before False, so `{p, q}` enumerates
/// TT, TF, FT, FF. An empty group contributes a single (empty) assignment,
/// which is why `BooleanTable[expr, vars, {}]` wraps each value in a list.
fn boolean_table_levels(
  body: &Expr,
  groups: &[Vec<String>],
) -> Result<Expr, InterpreterError> {
  let Some((vars, rest)) = groups.split_first() else {
    return evaluate_expr_to_expr(body);
  };

  let n = vars.len();
  let num_combos = 1usize << n;
  let mut results = Vec::with_capacity(num_combos);

  for i in 0..num_combos {
    let mut substituted = body.clone();
    for (j, var_name) in vars.iter().enumerate() {
      let bit = (i >> (n - 1 - j)) & 1;
      let val = bool_expr(bit == 0);
      substituted =
        crate::syntax::substitute_variable(&substituted, var_name, &val);
    }
    results.push(boolean_table_levels(&substituted, rest)?);
  }

  Ok(Expr::List(results.into()))
}

/// Read one variable-group argument: a list of variables, or a bare
/// variable standing for a one-element group.
/// Is `e` a combination of truth values rather than one of its own?
fn is_connective(e: &Expr) -> bool {
  match e {
    Expr::BinaryOp { op, .. } => {
      matches!(op, BinaryOperator::And | BinaryOperator::Or)
    }
    Expr::UnaryOp { op, .. } => matches!(op, UnaryOperator::Not),
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "And"
        | "Or"
        | "Not"
        | "Xor"
        | "Nand"
        | "Nor"
        | "Xnor"
        | "Implies"
        | "Equivalent"
    ),
    _ => false,
  }
}

fn boolean_table_group(spec: &Expr) -> Result<Vec<Expr>, InterpreterError> {
  // BooleanTable holds nothing, so a group given as an expression
  // (`Take[vars, 2]`, a symbol bound to a list, `Array[x, 3]`, …) is the list
  // it evaluates to. A symbol with no value evaluates to itself and stays a
  // bare group.
  // Any expression can stand for a truth value — a symbol, `x[1]`, even a
  // string (`{"A", "B"}`).
  let spec = evaluate_expr_to_expr(spec)?;
  Ok(match &spec {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  })
}

/// BooleanTable[bf] - truth table over the expression's own variables
/// BooleanTable[expr, {var1, var2, ...}] - truth table over the given variables
/// BooleanTable[expr, {a1, ...}, {b1, ...}, ...] - one nesting level per
/// variable group, outermost level varying the `ai`.
pub fn boolean_table_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Wolfram states a minimum of two arguments even though the one-argument
  // form is valid, so the count is checked here rather than in the generic
  // arity table.
  let Some(body) = args.first() else {
    crate::emit_message(
      "BooleanTable::argm: BooleanTable called with 0 arguments; 2 or more arguments are expected.",
    );
    return Ok(unevaluated("BooleanTable", args));
  };

  // BooleanTable holds nothing, so the body is whatever it evaluates to
  // before any variable is bound — `f @@ vars` has to become the applied
  // expression here, or substituting the variables would never reach it.
  let body = &evaluate_expr_to_expr(body)?;

  // A `BooleanFunction` object of n variables is a function, not an
  // expression in variables: its table runs over every n-tuple.
  if args.len() == 1
    && let Some((arity, _)) = bdd_from_object(body)
  {
    let mut values = Vec::with_capacity(1 << arity.min(20));
    let count = 1usize << arity;
    for row in 0..count {
      let tuple: Vec<Expr> = (0..arity)
        .map(|i| bool_expr(row >> (arity - 1 - i) & 1 == 0))
        .collect();
      values.push(crate::evaluator::evaluate_expr_to_expr(
        &Expr::CurriedCall {
          func: Box::new(body.clone()),
          args: tuple,
        },
      )?);
    }
    return Ok(Expr::List(values.into()));
  }

  // (What was no specification of one has no table.)
  if args.len() == 1
    && matches!(body, Expr::FunctionCall { name, .. }
      if name == "BooleanFunction")
  {
    return Ok(unevaluated("BooleanTable", std::slice::from_ref(body)));
  }

  if args.len() == 1 {
    // BooleanTable[bf] varies every variable of bf, in BooleanVariables
    // order. Whatever is no Boolean expression is a variable of its own.
    let mut vars = Vec::new();
    collect_boolean_variable_exprs(body, &mut vars);
    crate::functions::list_helpers_ast::stable_sort_by(&mut vars, |a, b| {
      (-crate::functions::list_helpers_ast::compare_exprs(a, b)).cmp(&0)
    });
    let mut renamed = body.clone();
    let mut names = Vec::with_capacity(vars.len());
    for (i, var) in vars.iter().enumerate() {
      if let Expr::Identifier(name) = var {
        names.push(name.clone());
      } else {
        let fresh = format!("$BooleanTableVar{i}$");
        renamed = crate::functions::polynomial_ast::substitute_expr(
          &renamed,
          var,
          &Expr::Identifier(fresh.clone()),
        );
        names.push(fresh);
      }
    }
    return boolean_table_levels(&renamed, &[names]);
  }
  // Indexed variables (`x[1]`) are renamed to fresh symbols in the body,
  // so the substitution below works on names alone.
  let mut renamed_body = body.clone();
  let mut fresh_count = 0usize;
  let mut groups = Vec::with_capacity(args.len() - 1);
  for spec in &args[1..] {
    let mut names = Vec::new();
    for var in boolean_table_group(spec)? {
      if is_connective(&var) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "BooleanTable::bvar: ",
          &var,
          " is not a valid Boolean variable.",
        ));
        return Ok(unevaluated("BooleanTable", args));
      }
      match &var {
        Expr::Identifier(name) => names.push(name.clone()),
        other => {
          let fresh = format!("$BooleanTableVar{fresh_count}$");
          fresh_count += 1;
          renamed_body = crate::functions::polynomial_ast::substitute_expr(
            &renamed_body,
            other,
            &Expr::Identifier(fresh.clone()),
          );
          names.push(fresh);
        }
      }
    }
    groups.push(names);
  }
  boolean_table_levels(&renamed_body, &groups)
}

/// LogicalExpand[expr] - expand logical expression to disjunctive normal form
pub fn logical_expand_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "LogicalExpand expects exactly 1 argument".into(),
    ));
  }

  let expr = evaluate_expr_to_expr(&args[0])?;
  if let Some(list) = unexpandable_list(&expr, true) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "LogicalExpand::elist: List encountered during logical expansion of \
       ",
      list,
      ".",
    ));
    return Ok(unevaluated("LogicalExpand", args));
  }
  let expr = expand_series_equations(&expr)?;
  let expr = expand_equations(&expr);
  Ok(normalize_not(&simplify_sorted_dnf(&to_dnf(&expr))))
}

/// The first list `LogicalExpand` would have to expand as a truth value:
/// one that stays un-negated (`positive`) among the operands of the logical
/// connectives, or any one under `Xor` or `Equivalent`. A negated list
/// (`!{a}`, `Nand[a, {b}]`) is left as it is, and so is one inside any
/// other head.
fn unexpandable_list(expr: &Expr, positive: bool) -> Option<&Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return (positive && matches!(expr, Expr::List(_))).then_some(expr);
  };
  match name.as_str() {
    "And" | "Or" => args.iter().find_map(|a| unexpandable_list(a, positive)),
    "Not" | "Nand" | "Nor" => {
      args.iter().find_map(|a| unexpandable_list(a, !positive))
    }
    "Implies" if args.len() == 2 => unexpandable_list(&args[0], !positive)
      .or_else(|| unexpandable_list(&args[1], positive)),
    "Xor" | "Equivalent" => args.iter().find_map(|a| {
      unexpandable_list(a, true).or_else(|| unexpandable_list(a, false))
    }),
    _ => None,
  }
}

/// Equations as `LogicalExpand` leaves them: list equations threaded
/// elementwise (`{x, y} == {1, 2}` is `x == 1 && y == 2`, lists of other
/// lengths are never equal), every side of a chain `a == b == c` equated
/// to the canonically least one, which goes on the right (`1 == a` is
/// `a == 1`, `x == y == 1` is `x == 1 && y == 1`); `!=` likewise.
fn expand_equations(expr: &Expr) -> Expr {
  use crate::functions::list_helpers_ast::sorting::canonical_cmp;
  fn chain(operands: &[Expr]) -> Expr {
    if operands.iter().all(|o| matches!(o, Expr::List(_))) {
      let lists: Vec<&crate::ExprList> = operands
        .iter()
        .map(|o| match o {
          Expr::List(items) => items,
          _ => unreachable!(),
        })
        .collect();
      let len = lists[0].len();
      if lists.iter().any(|l| l.len() != len) {
        return bool_expr(false);
      }
      let parts: Vec<Expr> = (0..len)
        .map(|i| {
          let column: Vec<Expr> = lists.iter().map(|l| l[i].clone()).collect();
          chain(&column)
        })
        .collect();
      return Expr::FunctionCall {
        name: "And".into(),
        args: parts.into(),
      };
    }
    let least = operands
      .iter()
      .min_by(|a, b| canonical_cmp(a, b))
      .unwrap()
      .clone();
    let mut parts: Vec<Expr> = Vec::new();
    let mut skipped = false;
    for o in operands {
      if !skipped && canonical_cmp(o, &least) == std::cmp::Ordering::Equal {
        skipped = true;
        continue;
      }
      parts.push(Expr::Comparison {
        operands: vec![o.clone(), least.clone()],
        operators: vec![ComparisonOp::Equal],
      });
    }
    match parts.len() {
      0 => bool_expr(true),
      1 => parts.pop().unwrap(),
      _ => Expr::FunctionCall {
        name: "And".into(),
        args: parts.into(),
      },
    }
  }
  fn unequal(a: &Expr, b: &Expr) -> Expr {
    if let (Expr::List(xs), Expr::List(ys)) = (a, b) {
      if xs.len() != ys.len() {
        return bool_expr(true);
      }
      return Expr::FunctionCall {
        name: "Or".into(),
        args: xs
          .iter()
          .zip(ys.iter())
          .map(|(x, y)| unequal(x, y))
          .collect(),
      };
    }
    let (l, r) = if canonical_cmp(a, b) == std::cmp::Ordering::Less {
      (b, a)
    } else {
      (a, b)
    };
    Expr::Comparison {
      operands: vec![l.clone(), r.clone()],
      operators: vec![ComparisonOp::NotEqual],
    }
  }
  match expr {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() >= 2
      && operators.iter().all(|o| *o == ComparisonOp::Equal) =>
    {
      chain(operands)
    }
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2 && operators[0] == ComparisonOp::NotEqual => {
      unequal(&operands[0], &operands[1])
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "And"
          | "Or"
          | "Not"
          | "Xor"
          | "Implies"
          | "Equivalent"
          | "Nand"
          | "Nor"
      ) =>
    {
      Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(expand_equations).collect(),
      }
    }
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(expand_equations(operand)),
    },
    Expr::BinaryOp { op, left, right }
      if matches!(op, BinaryOperator::And | BinaryOperator::Or) =>
    {
      Expr::BinaryOp {
        op: *op,
        left: Box::new(expand_equations(left)),
        right: Box::new(expand_equations(right)),
      }
    }
    other => other.clone(),
  }
}

/// A DNF the way `LogicalExpand` leaves it: contradictory conjunctions and
/// `True` literals dropped, conjunctions that differ in one complemented
/// literal merged (`(a && b) || (!a && b)` is `b`), subsumed ones absorbed,
/// and the literals of each conjunction and the conjunctions themselves in
/// canonical order.
fn simplify_sorted_dnf(expr: &Expr) -> Expr {
  use crate::functions::list_helpers_ast::sorting::canonical_cmp;
  let clauses: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Or" => args.to_vec(),
    other => vec![other.clone()],
  };
  // Each conjunction as its literals keyed by (atom text, polarity).
  type Clause = BTreeMap<String, (bool, Expr)>;
  let mut sets: Vec<Clause> = Vec::new();
  'clauses: for clause in &clauses {
    let parts: Vec<Expr> = match clause {
      Expr::FunctionCall { name, args } if name == "And" => args.to_vec(),
      other => vec![other.clone()],
    };
    let mut lits = Clause::new();
    for p in &parts {
      match p {
        Expr::Identifier(t) if t == "True" => continue,
        Expr::Identifier(f) if f == "False" => continue 'clauses,
        _ => {}
      }
      let (key, positive, atom) = dnf_literal(p);
      match lits.get(&key) {
        Some((existing, _)) if *existing != positive => continue 'clauses,
        _ => {
          lits.insert(key, (positive, atom));
        }
      }
    }
    if lits.is_empty() {
      return bool_expr(true);
    }
    let same = |a: &Clause| {
      a.len() == lits.len()
        && a
          .iter()
          .all(|(k, v)| lits.get(k).is_some_and(|w| w.0 == v.0))
    };
    if !sets.iter().any(same) {
      sets.push(lits);
    }
  }
  if sets.is_empty() {
    return bool_expr(false);
  }
  loop {
    let mut changed = false;
    // A one-literal conjunction l strikes ¬l from every other conjunction:
    // `!a || (a && b)` is `!a || b`.
    let units: Vec<(String, bool)> = sets
      .iter()
      .filter(|set| set.len() == 1)
      .flat_map(|set| set.iter().map(|(k, v)| (k.clone(), v.0)))
      .collect();
    for set in &mut sets {
      if set.len() < 2 {
        continue;
      }
      let struck: Vec<String> = set
        .iter()
        .filter(|(k, v)| units.iter().any(|(uk, up)| uk == *k && *up != v.0))
        .map(|(k, _)| k.clone())
        .collect();
      if struck.len() == set.len() {
        return bool_expr(true);
      }
      if !struck.is_empty() {
        for k in struck {
          set.remove(&k);
        }
        changed = true;
      }
    }
    // Absorption: drop a conjunction that contains another.
    let mut i = 0;
    while i < sets.len() {
      let absorbed = (0..sets.len()).any(|j| {
        j != i
          && sets[j].len() <= sets[i].len()
          && sets[j]
            .iter()
            .all(|(k, v)| sets[i].get(k).is_some_and(|w| w.0 == v.0))
          && (sets[j].len() < sets[i].len() || j < i)
      });
      if absorbed {
        sets.remove(i);
        changed = true;
      } else {
        i += 1;
      }
    }
    // Merging: two conjunctions alike but for one complemented literal.
    'merge: for i in 0..sets.len() {
      for j in i + 1..sets.len() {
        if sets[i].len() != sets[j].len() || sets[i].keys().ne(sets[j].keys()) {
          continue;
        }
        let differing: Vec<&String> = sets[i]
          .iter()
          .filter(|(k, v)| sets[j][*k].0 != v.0)
          .map(|(k, _)| k)
          .collect();
        if let [key] = differing.as_slice() {
          let key = (*key).clone();
          let mut merged = sets[i].clone();
          merged.remove(&key);
          if merged.is_empty() {
            return bool_expr(true);
          }
          sets.remove(j);
          sets[i] = merged;
          changed = true;
          break 'merge;
        }
      }
    }
    if !changed {
      break;
    }
  }
  let mut conjunctions: Vec<Expr> = sets
    .into_iter()
    .map(|lits| {
      let mut parts: Vec<Expr> = lits
        .into_values()
        .map(|(positive, atom)| {
          if positive {
            atom
          } else {
            Expr::FunctionCall {
              name: "Not".into(),
              args: vec![atom].into(),
            }
          }
        })
        .collect();
      crate::functions::list_helpers_ast::stable_sort_by(
        &mut parts,
        canonical_cmp,
      );
      if parts.len() == 1 {
        parts.pop().unwrap()
      } else {
        Expr::FunctionCall {
          name: "And".into(),
          args: parts.into(),
        }
      }
    })
    .collect();
  crate::functions::list_helpers_ast::stable_sort_by(
    &mut conjunctions,
    canonical_cmp,
  );
  if conjunctions.len() == 1 {
    conjunctions.pop().unwrap()
  } else {
    Expr::FunctionCall {
      name: "Or".into(),
      args: conjunctions.into(),
    }
  }
}

/// `lhs == rhs` with a series on either side is the conjunction of its
/// coefficient equations: every coefficient of `lhs - rhs` vanishes
/// (`LogicalExpand[Series[f[x], {x, 0, 1}] == 0]` is
/// `f[0] == 0 && f'[0] == 0`).
fn expand_series_equations(expr: &Expr) -> Result<Expr, InterpreterError> {
  let is_series = |e: &Expr| matches!(e, Expr::FunctionCall { name, args } if name == "SeriesData" && args.len() == 6);
  match expr {
    Expr::Comparison {
      operands,
      operators,
    } if operands.len() == 2
      && operators.as_slice() == [ComparisonOp::Equal]
      && (is_series(&operands[0]) || is_series(&operands[1])) =>
    {
      let difference = evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "Subtract".to_string(),
        args: vec![operands[0].clone(), operands[1].clone()].into(),
      })?;
      let Expr::FunctionCall { name, args } = &difference else {
        return Ok(expr.clone());
      };
      let (true, Expr::List(coeffs)) = (name == "SeriesData", &args[2]) else {
        return Ok(expr.clone());
      };
      let equations: Vec<Expr> = coeffs
        .iter()
        .map(|c| Expr::Comparison {
          operands: vec![c.clone(), Expr::Integer(0)],
          operators: vec![ComparisonOp::Equal],
        })
        .collect();
      evaluate_expr_to_expr(&Expr::FunctionCall {
        name: "And".to_string(),
        args: equations.into(),
      })
    }
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "And" | "Or" | "Not" | "Xor" | "Implies") =>
    {
      let mapped: Result<Vec<Expr>, InterpreterError> =
        args.iter().map(expand_series_equations).collect();
      evaluate_expr_to_expr(&Expr::FunctionCall {
        name: name.clone(),
        args: mapped?.into(),
      })
    }
    _ => Ok(expr.clone()),
  }
}

/// Recursively convert FunctionCall("Not", [x]) to UnaryOp(Not, x)
fn normalize_not(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } if name == "Not" && args.len() == 1 => {
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand: Box::new(normalize_not(&args[0])),
      }
    }
    Expr::FunctionCall { name, args } => {
      let new_args: Vec<Expr> = args.iter().map(normalize_not).collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    _ => expr.clone(),
  }
}

/// Convert an expression to disjunctive normal form (DNF).
/// Steps: eliminate compound connectives → push Not inward → distribute And over Or.
fn to_dnf(expr: &Expr) -> Expr {
  let eliminated = eliminate_connectives(expr);
  let negated = push_not_inward(&eliminated);
  distribute_and_over_or(&negated)
}

/// Decompose a literal into `(variable-key, is_positive, positive-atom)`.
/// Negation is recognized in either the `Not[..]` head form or the
/// `UnaryOp::Not` form produced by `normalize_not`.
fn dnf_literal(e: &Expr) -> (String, bool, Expr) {
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => (expr_to_string(operand), false, (**operand).clone()),
    Expr::FunctionCall { name, args } if name == "Not" && args.len() == 1 => {
      (expr_to_string(&args[0]), false, args[0].clone())
    }
    _ => (expr_to_string(e), true, e.clone()),
  }
}

/// Canonicalize a DNF expression to match Wolfram's `BooleanConvert` output:
/// drop contradictory conjunctions (those containing a variable and its
/// negation, or a `False`), remove `True` literals, dedup repeated literals
/// and clauses, apply absorption (drop a clause subsumed by a more general
/// one), then order literals within each conjunction by variable name and
/// order the conjunctions positive-literal-first (descending minterm order).
fn canonicalize_dnf(expr: &Expr) -> Expr {
  use std::cmp::Ordering;

  // Reduce one conjunction to its literal set. `None` => the clause is
  // unsatisfiable (contains `False` or contradictory literals).
  let clause_lits = |clause: &Expr| -> Option<BTreeMap<String, (bool, Expr)>> {
    let parts: Vec<Expr> = match clause {
      Expr::FunctionCall { name, args } if name == "And" => args.to_vec(),
      other => vec![other.clone()],
    };
    let mut lits: BTreeMap<String, (bool, Expr)> = BTreeMap::new();
    for p in &parts {
      if let Expr::Identifier(s) = p {
        if s == "True" {
          continue;
        }
        if s == "False" {
          return None;
        }
      }
      let (key, positive, atom) = dnf_literal(p);
      match lits.get(&key) {
        Some((existing, _)) if *existing != positive => return None,
        _ => {
          lits.insert(key, (positive, atom));
        }
      }
    }
    Some(lits)
  };

  let clause_exprs: Vec<Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "Or" => args.to_vec(),
    other => vec![other.clone()],
  };

  // Collect satisfiable clauses as sorted literal vectors.
  let mut clauses: Vec<Vec<(String, bool, Expr)>> = Vec::new();
  for c in &clause_exprs {
    match clause_lits(c) {
      None => {}
      Some(lits) => {
        if lits.is_empty() {
          // An empty conjunction is `True`, which absorbs the whole Or.
          return bool_expr(true);
        }
        clauses.push(
          lits
            .into_iter()
            .map(|(k, (pos, atom))| (k, pos, atom))
            .collect(),
        );
      }
    }
  }
  if clauses.is_empty() {
    return bool_expr(false);
  }

  // Signature for dedup/subset tests: the (variable, sign) pairs.
  let sig = |c: &[(String, bool, Expr)]| -> Vec<(String, bool)> {
    c.iter().map(|(k, p, _)| (k.clone(), *p)).collect()
  };

  loop {
    let mut changed = false;
    // A one-literal conjunction l strikes ¬l from every other conjunction:
    // `a || (!a && b && c)` is `a || (b && c)`. One struck empty means the
    // units already cover everything: the whole Or is True.
    let units: Vec<(String, bool)> = clauses
      .iter()
      .filter(|c| c.len() == 1)
      .map(|c| (c[0].0.clone(), c[0].1))
      .collect();
    for clause in &mut clauses {
      if clause.len() < 2 {
        continue;
      }
      let before = clause.len();
      let stays = |lit: &(String, bool, Expr)| {
        !units.iter().any(|(k, p)| *k == lit.0 && *p != lit.1)
      };
      if !clause.iter().any(&stays) {
        return bool_expr(true);
      }
      clause.retain(|l| stays(l));
      changed |= clause.len() != before;
    }
    // Two conjunctions alike but for one complemented literal merge:
    // `(a && b) || (a && !b)` is `a`.
    'merge: for i in 0..clauses.len() {
      for j in i + 1..clauses.len() {
        let (ci, cj) = (&clauses[i], &clauses[j]);
        if ci.len() != cj.len()
          || ci.iter().zip(cj.iter()).any(|(x, y)| x.0 != y.0)
        {
          continue;
        }
        let differing: Vec<usize> =
          (0..ci.len()).filter(|&k| ci[k].1 != cj[k].1).collect();
        if let [k] = differing.as_slice() {
          let mut merged = ci.clone();
          merged.remove(*k);
          if merged.is_empty() {
            return bool_expr(true);
          }
          clauses.remove(j);
          clauses[i] = merged;
          changed = true;
          break 'merge;
        }
      }
    }
    if !changed {
      break;
    }
  }

  // Dedup identical clauses.
  let mut seen: BTreeSet<Vec<(String, bool)>> = BTreeSet::new();
  clauses.retain(|c| seen.insert(sig(c)));

  // Absorption: drop a clause that is subsumed by a strictly more general one.
  let sigs: Vec<Vec<(String, bool)>> = clauses.iter().map(|c| sig(c)).collect();
  let keep: Vec<bool> = (0..clauses.len())
    .map(|i| {
      !sigs.iter().enumerate().any(|(j, other)| {
        j != i
          && other.len() < sigs[i].len()
          && other.iter().all(|lit| sigs[i].contains(lit))
      })
    })
    .collect();
  let mut clauses: Vec<Vec<(String, bool, Expr)>> = clauses
    .into_iter()
    .zip(keep)
    .filter_map(|(c, k)| if k { Some(c) } else { None })
    .collect();

  // Order conjunctions: lexicographically by variable name, positive literal
  // before its negation, shorter clause first.
  clauses.sort_by(|a, b| {
    for (x, y) in a.iter().zip(b.iter()) {
      match x.0.cmp(&y.0) {
        Ordering::Equal => {}
        o => return o,
      }
      match (x.1, y.1) {
        (true, false) => return Ordering::Less,
        (false, true) => return Ordering::Greater,
        _ => {}
      }
    }
    a.len().cmp(&b.len())
  });

  let rebuild = |lits: &[(String, bool, Expr)]| -> Expr {
    let parts: Vec<Expr> = lits
      .iter()
      .map(|(_, pos, atom)| {
        if *pos {
          atom.clone()
        } else {
          Expr::UnaryOp {
            op: UnaryOperator::Not,
            operand: Box::new(atom.clone()),
          }
        }
      })
      .collect();
    if parts.len() == 1 {
      parts.into_iter().next().unwrap()
    } else {
      call("And", parts)
    }
  };

  let rebuilt: Vec<Expr> = clauses.iter().map(|c| rebuild(c)).collect();
  if rebuilt.len() == 1 {
    rebuilt.into_iter().next().unwrap()
  } else {
    call("Or", rebuilt)
  }
}

/// Step 1: Eliminate Implies, Equivalent, Xor, Nand, Nor
/// Every way of picking `wanted` of the first `n` positions, in increasing
/// order.
fn bc_combinations(n: usize, wanted: usize) -> Vec<Vec<usize>> {
  let mut out = Vec::new();
  let mut picked = Vec::with_capacity(wanted);
  fn walk(
    n: usize,
    wanted: usize,
    next: usize,
    picked: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
  ) {
    if picked.len() == wanted {
      out.push(picked.clone());
      return;
    }
    for i in next..n {
      picked.push(i);
      walk(n, wanted, i + 1, picked, out);
      picked.pop();
    }
  }
  walk(n, wanted, 0, &mut picked, &mut out);
  out
}

fn eliminate_connectives(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } => {
      match name.as_str() {
        "Implies" if args.len() == 2 => {
          // Implies[a, b] → Or[b, Not[a]]
          let a = eliminate_connectives(&args[0]);
          let b = eliminate_connectives(&args[1]);
          call("Or", vec![b, call1("Not", a)])
        }
        "Equivalent" if args.len() >= 2 => {
          // Equivalent[a, b] → And[Or[Not[a], b], Or[a, Not[b]]]
          // For more args: pairwise equivalence
          let elim_args: Vec<Expr> =
            args.iter().map(eliminate_connectives).collect();
          if elim_args.len() == 2 {
            let a = &elim_args[0];
            let b = &elim_args[1];
            // (a && b) || (!a && !b)
            call(
              "Or",
              vec![
                call("And", vec![a.clone(), b.clone()]),
                call(
                  "And",
                  vec![call1("Not", a.clone()), call1("Not", b.clone())],
                ),
              ],
            )
          } else {
            // Pairwise: And[Equivalent[a1,a2], Equivalent[a2,a3], ...]
            let mut pairs = Vec::new();
            for i in 0..elim_args.len() - 1 {
              pairs.push(eliminate_connectives(&call(
                "Equivalent",
                vec![elim_args[i].clone(), elim_args[i + 1].clone()],
              )));
            }
            call("And", pairs)
          }
        }
        "Xor" if args.len() >= 2 => {
          // Xor[a, b] → Or[And[a, Not[b]], And[b, Not[a]]] (Wolfram order)
          let elim_args: Vec<Expr> =
            args.iter().map(eliminate_connectives).collect();
          if elim_args.len() == 2 {
            let a = &elim_args[0];
            let b = &elim_args[1];
            call(
              "Or",
              vec![
                call("And", vec![a.clone(), call1("Not", b.clone())]),
                call("And", vec![b.clone(), call1("Not", a.clone())]),
              ],
            )
          } else {
            // Reduce: Xor[a, b, c, ...] → Xor[Xor[a, b], c, ...]
            let mut result = elim_args[0].clone();
            for arg in &elim_args[1..] {
              result =
                eliminate_connectives(&call("Xor", vec![result, arg.clone()]));
            }
            result
          }
        }
        // Xnor[a, b, …] → Not[Xor[a, b, …]]
        "Xnor" if args.len() >= 2 => {
          call1("Not", eliminate_connectives(&call("Xor", args.to_vec())))
        }
        "Nand" if args.len() >= 2 => {
          // Nand[a, b] → Not[And[a, b]]
          let elim_args: Vec<Expr> =
            args.iter().map(eliminate_connectives).collect();
          call1("Not", call("And", elim_args))
        }
        "Nor" if args.len() >= 2 => {
          // Nor[a, b] → Not[Or[a, b]]
          let elim_args: Vec<Expr> =
            args.iter().map(eliminate_connectives).collect();
          call1("Not", call("Or", elim_args))
        }
        "If" if args.len() == 3 => {
          // As a boolean expression, If[a, b, c] is (a && b) || (!a && c).
          let a = eliminate_connectives(&args[0]);
          let b = eliminate_connectives(&args[1]);
          let c = eliminate_connectives(&args[2]);
          let not_a = call1("Not", a.clone());
          call(
            "Or",
            vec![call("And", vec![a, b]), call("And", vec![not_a, c])],
          )
        }
        // Majority[e₁, …, eₙ] holds when more than half its arguments do,
        // which is the Or of every conjunction of ⌊n/2⌋ + 1 of them.
        "Majority" if args.len() >= 3 => {
          let elim_args: Vec<Expr> =
            args.iter().map(eliminate_connectives).collect();
          let wanted = elim_args.len() / 2 + 1;
          let clauses: Vec<Expr> = bc_combinations(elim_args.len(), wanted)
            .into_iter()
            .map(|picked| {
              call(
                "And",
                picked
                  .into_iter()
                  .map(|i| elim_args[i].clone())
                  .collect::<Vec<_>>(),
              )
            })
            .collect();
          call("Or", clauses)
        }
        "And" | "Or" | "Not" => {
          let new_args: Vec<Expr> =
            args.iter().map(eliminate_connectives).collect();
          Expr::FunctionCall {
            name: name.clone(),
            args: new_args.into(),
          }
        }
        _ => expr.clone(),
      }
    }
    // Convert UnaryOp(Not, x) to FunctionCall("Not", [x]) for uniform processing
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => {
      let inner = eliminate_connectives(operand);
      call1("Not", inner)
    }
    _ => expr.clone(),
  }
}

/// Helper: apply Not to an inner expression and push inward
fn apply_not_inward(inner: &Expr) -> Expr {
  match inner {
    // Not[Not[a]] → a (handles FunctionCall form)
    Expr::FunctionCall {
      name: inner_name,
      args: inner_args,
    } if inner_name == "Not" && inner_args.len() == 1 => {
      push_not_inward(&inner_args[0])
    }
    // Not[Not[a]] → a (handles UnaryOp form)
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => push_not_inward(operand),
    // Not[And[a, b, ...]] → Or[Not[a], Not[b], ...]
    Expr::FunctionCall {
      name: inner_name,
      args: inner_args,
    } if inner_name == "And" => {
      let new_args: Vec<Expr> =
        inner_args.iter().map(apply_not_inward).collect();
      call("Or", new_args)
    }
    // Not[Or[a, b, ...]] → And[Not[a], Not[b], ...]
    Expr::FunctionCall {
      name: inner_name,
      args: inner_args,
    } if inner_name == "Or" => {
      let new_args: Vec<Expr> =
        inner_args.iter().map(apply_not_inward).collect();
      call("And", new_args)
    }
    // Not[True] → False, Not[False] → True
    Expr::Identifier(s) if s == "True" => bool_expr(false),
    Expr::Identifier(s) if s == "False" => bool_expr(true),
    // Not[other] → Not[other] (keep as-is, recurse into inner)
    other => {
      let recurse = push_not_inward(other);
      call1("Not", recurse)
    }
  }
}

/// Step 2: Push Not inward using De Morgan's laws and double negation elimination
fn push_not_inward(expr: &Expr) -> Expr {
  match expr {
    // Handle Not as FunctionCall
    Expr::FunctionCall { name, args } if name == "Not" && args.len() == 1 => {
      apply_not_inward(&args[0])
    }
    // Handle Not as UnaryOp
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => apply_not_inward(operand),
    Expr::FunctionCall { name, args } => {
      let new_args: Vec<Expr> = args.iter().map(push_not_inward).collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    _ => expr.clone(),
  }
}

/// Step 3: Distribute And over Or to achieve DNF.
/// The result is an Or of Ands (or simpler expressions).
/// Add a literal to a conjunction under construction. A repeated literal
/// is dropped; `false` when the literal contradicts one already there
/// (`x && !x`), so the whole conjunction is False.
fn add_dnf_literal(group: &mut Vec<Expr>, lit: &Expr) -> bool {
  let (key, positive, _) = dnf_literal(lit);
  for existing in group.iter() {
    let (k, p, _) = dnf_literal(existing);
    if k == key {
      if p != positive {
        return false;
      }
      return true;
    }
  }
  group.push(lit.clone());
  true
}

fn distribute_and_over_or(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } if name == "And" => {
      // First recursively convert all sub-expressions
      let sub: Vec<Expr> = args.iter().map(distribute_and_over_or).collect();

      // The conjunctions of the expansion, built literal by literal so a
      // contradictory one is dropped as soon as it appears instead of being
      // multiplied out further.
      let mut and_groups: Vec<Vec<Expr>> = vec![vec![]];

      for term in &sub {
        let alternatives: Vec<Expr> = match term {
          Expr::FunctionCall {
            name: tn,
            args: targs,
          } if tn == "Or" => targs.to_vec(),
          other => vec![other.clone()],
        };
        // For each existing group, cross-product with the alternatives
        // (Wolfram order: iterate existing groups first, then alternatives)
        let mut new_groups: Vec<Vec<Expr>> = Vec::new();
        for existing in &and_groups {
          for alt in &alternatives {
            let alt_literals: Vec<Expr> = match alt {
              Expr::FunctionCall {
                name: an,
                args: aargs,
              } if an == "And" => aargs.to_vec(),
              _ => vec![alt.clone()],
            };
            let mut group = existing.clone();
            if alt_literals.iter().all(|l| add_dnf_literal(&mut group, l))
              && !new_groups.iter().any(|g| {
                g.len() == group.len()
                  && g.iter().zip(&group).all(|(a, b)| {
                    crate::evaluator::pattern_matching::expr_equal(a, b)
                  })
              })
            {
              new_groups.push(group);
            }
          }
        }
        and_groups = new_groups;
      }

      if and_groups.is_empty() {
        return bool_expr(false);
      }

      // Build result
      let or_terms: Vec<Expr> = and_groups
        .into_iter()
        .map(|group| {
          if group.len() == 1 {
            group.into_iter().next().unwrap()
          } else {
            call("And", group)
          }
        })
        .collect();

      if or_terms.len() == 1 {
        or_terms.into_iter().next().unwrap()
      } else {
        call("Or", or_terms)
      }
    }
    Expr::FunctionCall { name, args } if name == "Or" => {
      // Recursively distribute in each alternative, then flatten Or
      let mut result = Vec::new();
      for arg in args {
        let mut converted = distribute_and_over_or(arg);
        let is_or =
          matches!(&converted, Expr::FunctionCall { name, .. } if name == "Or");
        if is_or {
          if let Expr::FunctionCall {
            args: ref mut oargs,
            ..
          } = converted
          {
            result.extend(oargs.drain(..));
          }
        } else {
          result.push(converted);
        }
      }
      if result.len() == 1 {
        result.into_iter().next().unwrap()
      } else {
        call("Or", result)
      }
    }
    Expr::FunctionCall { name, args } => {
      // Recurse into other function calls (like Not)
      let new_args: Vec<Expr> =
        args.iter().map(distribute_and_over_or).collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    _ => expr.clone(),
  }
}

/// Convert an expression to conjunctive normal form (CNF).
/// Steps: eliminate compound connectives → push Not inward → distribute Or over And → simplify.
fn to_cnf(expr: &Expr) -> Expr {
  let eliminated = eliminate_connectives(expr);
  let negated = push_not_inward(&eliminated);
  let cnf = distribute_or_over_and(&negated);
  simplify_cnf(&cnf)
}

/// Remove tautological clauses from CNF (clauses containing x and Not[x]).
fn simplify_cnf(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } if name == "And" => {
      let simplified: Vec<Expr> = args
        .iter()
        .map(simplify_cnf)
        .filter(|clause| !is_tautological_clause(clause))
        .collect();
      if simplified.is_empty() {
        bool_expr(true)
      } else if simplified.len() == 1 {
        simplified.into_iter().next().unwrap()
      } else {
        call("And", simplified)
      }
    }
    _ => expr.clone(),
  }
}

/// Check if an Or clause is a tautology (contains both x and Not[x]).
fn is_tautological_clause(clause: &Expr) -> bool {
  let literals = match clause {
    Expr::FunctionCall { name, args } if name == "Or" => args.clone(),
    _ => return false,
  };

  for lit in &literals {
    // Check if the negation of this literal also appears
    match lit {
      Expr::FunctionCall { name, args } if name == "Not" && args.len() == 1 => {
        // This is Not[x] — check if x appears
        let inner = &args[0];
        for other in &literals {
          if expr_eq(other, inner) {
            return true;
          }
        }
      }
      _ => {
        // This is x — check if Not[x] appears
        for other in &literals {
          if let Expr::FunctionCall { name, args } = other
            && name == "Not"
            && args.len() == 1
            && expr_eq(&args[0], lit)
          {
            return true;
          }
        }
      }
    }
  }
  false
}

/// Simple structural equality check for expressions
fn expr_eq(a: &Expr, b: &Expr) -> bool {
  expr_to_string(a) == expr_to_string(b)
}

/// Distribute Or over And to achieve CNF (AND of ORs).
/// This is the dual of distribute_and_over_or.
fn distribute_or_over_and(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } if name == "Or" => {
      // First recursively convert all sub-expressions
      let sub: Vec<Expr> = args.iter().map(distribute_or_over_and).collect();

      // Cross-product: distribute Or over And
      let mut or_groups: Vec<Vec<Expr>> = vec![vec![]];

      for term in &sub {
        match term {
          Expr::FunctionCall {
            name: tn,
            args: targs,
          } if tn == "And" => {
            let mut new_groups = Vec::new();
            for existing in &or_groups {
              for alt in targs {
                let alt_literals = match alt {
                  Expr::FunctionCall {
                    name: on,
                    args: oargs,
                  } if on == "Or" => oargs.clone(),
                  _ => vec![alt.clone()].into(),
                };
                let mut group = existing.clone();
                group.extend(alt_literals);
                new_groups.push(group);
              }
            }
            or_groups = new_groups;
          }
          Expr::FunctionCall {
            name: on,
            args: oargs,
          } if on == "Or" => {
            for group in &mut or_groups {
              group.extend(oargs.clone());
            }
          }
          _ => {
            for group in &mut or_groups {
              group.push(term.clone());
            }
          }
        }
      }

      // Build result: And of Ors
      let and_terms: Vec<Expr> = or_groups
        .into_iter()
        .map(|group| {
          if group.len() == 1 {
            group.into_iter().next().unwrap()
          } else {
            call("Or", group)
          }
        })
        .collect();

      if and_terms.len() == 1 {
        and_terms.into_iter().next().unwrap()
      } else {
        call("And", and_terms)
      }
    }
    Expr::FunctionCall { name, args } if name == "And" => {
      let mut result = Vec::new();
      for arg in args {
        let mut converted = distribute_or_over_and(arg);
        let is_and = matches!(&converted, Expr::FunctionCall { name, .. } if name == "And");
        if is_and {
          if let Expr::FunctionCall {
            args: ref mut aargs,
            ..
          } = converted
          {
            result.extend(aargs.drain(..));
          }
        } else {
          result.push(converted);
        }
      }
      if result.len() == 1 {
        result.into_iter().next().unwrap()
      } else {
        call("And", result)
      }
    }
    Expr::FunctionCall { name, args } => {
      let new_args: Vec<Expr> =
        args.iter().map(distribute_or_over_and).collect();
      Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }
    }
    _ => expr.clone(),
  }
}

// ─── BooleanConvert ────────────────────────────────────────────────

/// Negate a boolean literal, collapsing double negation: `Not[x] -> x`,
/// `x -> Not[x]`.
fn bc_negate_literal(e: &Expr) -> Expr {
  // A comparison negates to its complement: `!(x > 1)` is `x <= 1`.
  if let Expr::Comparison { .. } = e
    && let Ok(negated) = crate::evaluator::evaluate_function_call_ast(
      "Not",
      std::slice::from_ref(e),
    )
    && !matches!(
      &negated,
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        ..
      }
    )
    && !matches!(&negated, Expr::FunctionCall { name, .. } if name == "Not")
  {
    return negated;
  }
  match e {
    Expr::FunctionCall { name, args } if name == "Not" && args.len() == 1 => {
      args[0].clone()
    }
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => (**operand).clone(),
    _ => call1("Not", e.clone()),
  }
}

/// Rewrite one clause with the given head (`Or` for the AND form, `And` for
/// the OR form) as `Not[<dual>[negated literals]]` via De Morgan; other
/// clauses (bare literals) are returned unchanged.
fn bc_demorgan_clause(clause: &Expr, clause_head: &str, dual: &str) -> Expr {
  if let Expr::FunctionCall { name, args } = clause
    && name == clause_head
  {
    let negated: Vec<Expr> = args.iter().map(bc_negate_literal).collect();
    return call1("Not", call(dual, negated));
  }
  clause.clone()
}

/// Convert a normal form to an "AND"/"OR"-only form. `top` is the connective
/// joining the clauses (`And` for the AND form built from CNF, `Or` for the
/// OR form built from DNF); `clause_head`/`dual` are the connective inside a
/// clause and its De Morgan dual.
fn bc_to_single_connective(
  nf: &Expr,
  top: &str,
  clause_head: &str,
  dual: &str,
) -> Expr {
  match nf {
    Expr::FunctionCall { name, args } if name == top => Expr::FunctionCall {
      name: top.to_string(),
      args: args
        .iter()
        .map(|c| bc_demorgan_clause(c, clause_head, dual))
        .collect::<Vec<_>>()
        .into(),
    },
    // A single clause (or a bare literal) is rewritten on its own.
    other => bc_demorgan_clause(other, clause_head, dual),
  }
}

/// Rewrite a DNF with `Implies` and `Not` only: `x || y` is
/// `Implies[!x, y]` and `x && y` is `!Implies[x, !y]`, each folded from the
/// right over the terms of the disjunction and the literals of a term.
fn bc_to_implies(dnf: &Expr) -> Expr {
  fn negate(e: Expr) -> Expr {
    match &e {
      Expr::FunctionCall { name, args } if name == "Not" && args.len() == 1 => {
        args[0].clone()
      }
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } => (**operand).clone(),
      _ => call1("Not", e),
    }
  }
  fn conjunction(literals: &[Expr]) -> Expr {
    match literals {
      [] => bool_expr(true),
      [single] => single.clone(),
      [first, rest @ ..] => negate(call(
        "Implies",
        vec![first.clone(), negate(conjunction(rest))],
      )),
    }
  }
  fn term(t: &Expr) -> Expr {
    match t {
      Expr::FunctionCall { name, args } if name == "And" => {
        conjunction(&args.iter().cloned().collect::<Vec<_>>())
      }
      other => other.clone(),
    }
  }
  fn disjunction(terms: &[Expr]) -> Expr {
    match terms {
      [] => bool_expr(false),
      [single] => term(single),
      [first, rest @ ..] => {
        call("Implies", vec![negate(term(first)), disjunction(rest)])
      }
    }
  }
  match dnf {
    Expr::FunctionCall { name, args } if name == "Or" => {
      disjunction(&args.iter().cloned().collect::<Vec<_>>())
    }
    other => term(other),
  }
}

/// Rewrite a normal form with one Sheffer connective. `top` is the connective
/// joining the clauses of the normal form (`Or` for a DNF, `And` for a CNF),
/// `clause_head` the one inside a clause, and `sheffer` the `Nand`/`Nor` that
/// replaces both. `Nand[Nand[t₁…], Nand[t₂…]]` is `t₁ ∨ t₂` and dually for
/// `Nor`, so a clause that is a bare literal joins negated.
fn bc_to_sheffer(
  nf: &Expr,
  top: &str,
  clause_head: &str,
  sheffer: &str,
) -> Expr {
  let clause = |c: &Expr| match c {
    Expr::FunctionCall { name, args } if name == clause_head => {
      call(sheffer, args.iter().cloned().collect())
    }
    literal => bc_negate_literal(literal),
  };
  match nf {
    Expr::FunctionCall { name, args } if name == top => {
      call(sheffer, args.iter().map(clause).collect())
    }
    // One clause on its own is that clause negated twice: the Sheffer
    // connective already negates it, so a Not goes back on the outside.
    Expr::FunctionCall { name, args } if name == clause_head => {
      call1("Not", call(sheffer, args.iter().cloned().collect()))
    }
    // A bare literal, `True` or `False` needs no connective at all.
    other => other.clone(),
  }
}

/// The value of `expr` for every assignment of `variables`, indexed by the
/// assignment read as a binary number whose lowest bit is the last variable.
/// `None` when the expression is not Boolean-valued or has too many variables
/// to enumerate.
fn bc_truth_table(
  expr: &Expr,
  variables: &[Expr],
) -> Result<Option<Vec<bool>>, InterpreterError> {
  let n = variables.len();
  if n > 16 {
    return Ok(None);
  }
  let compiled = BoolNode::compile(expr, variables);
  let mut table = Vec::with_capacity(1usize << n);
  for bits in 0..(1usize << n) {
    let values = |i: usize| (bits >> (n - 1 - i)) & 1 == 1;
    match boolean_value_under(expr, compiled.as_ref(), variables, &values)? {
      Some(v) => table.push(v),
      None => return Ok(None),
    }
  }
  Ok(Some(table))
}

/// The conjunction of the named variables, which is the variable itself when
/// only one is named and `True` when none are.
fn bc_conjunction(variables: &[Expr], mask: usize) -> Expr {
  let chosen: Vec<Expr> = variables
    .iter()
    .enumerate()
    .filter(|(i, _)| (mask >> i) & 1 == 1)
    .map(|(_, var)| var.clone())
    .collect();
  match chosen.len() {
    0 => bool_expr(true),
    1 => chosen.into_iter().next().unwrap(),
    _ => call("And", chosen),
  }
}

/// The algebraic normal form: an `Xor` of conjunctions of plain variables,
/// which is the Möbius transform of the truth table over GF(2). A leading
/// constant `True` is written as a `Not` around the rest, the way
/// wolframscript writes it.
fn bc_algebraic_normal_form(variables: &[Expr], table: &[bool]) -> Expr {
  let n = variables.len();
  // `table` counts the first variable in the highest bit; the transform is
  // easier with each variable owning its own bit from the bottom up.
  let mut coefficients: Vec<bool> = (0..table.len())
    .map(|mask| {
      let index = (0..n)
        .filter(|i| (mask >> i) & 1 == 1)
        .fold(0usize, |acc, i| acc | (1 << (n - 1 - i)));
      table[index]
    })
    .collect();
  for i in 0..n {
    for mask in 0..coefficients.len() {
      if (mask >> i) & 1 == 1 {
        coefficients[mask] ^= coefficients[mask ^ (1 << i)];
      }
    }
  }
  let constant = coefficients[0];
  // Shorter conjunctions come first, and among equals the ones naming the
  // earlier variables.
  let mut masks: Vec<usize> = (1..coefficients.len())
    .filter(|mask| coefficients[*mask])
    .collect();
  masks.sort_by_key(|mask| {
    let named: Vec<usize> = (0..n).filter(|i| (mask >> i) & 1 == 1).collect();
    (named.len(), named)
  });
  let terms: Vec<Expr> = masks
    .into_iter()
    .map(|mask| bc_conjunction(variables, mask))
    .collect();
  let joined = match terms.len() {
    0 => return bool_expr(constant),
    1 => terms.into_iter().next().unwrap(),
    _ => call("Xor", terms),
  };
  if constant {
    call1("Not", joined)
  } else {
    joined
  }
}

/// The nested `If` a Shannon decomposition gives: each variable in turn splits
/// the truth table, and a variable both halves agree on is skipped.
fn bc_decision_tree(variables: &[Expr], table: &[bool]) -> Expr {
  let Some((first, rest)) = variables.split_first() else {
    return bool_expr(table[0]);
  };
  let (low, high) = table.split_at(table.len() / 2);
  if low == high {
    return bc_decision_tree(rest, low);
  }
  call(
    "If",
    vec![
      first.clone(),
      bc_decision_tree(rest, high),
      bc_decision_tree(rest, low),
    ],
  )
}

/// The `"BDT"` form of a truth table: the reduced decision diagram with
/// complement edges (a node is stored in its regular form, the one true
/// when every variable is, and its negation is an edge to it), written out
/// as `(v && then) || ( !v && else)`. A complemented child prints as the
/// negation of its regular node — `(a && X) || ( !a &&  !X)` for
/// `Xor[a, b, c]` — and a complemented root pushes its negation into both
/// children. `True`/`False` children collapse their branch.
fn bc_binary_decision_tree(variables: &[Expr], table: &[bool]) -> Expr {
  fn and(parts: Vec<Expr>) -> Expr {
    let mut flat = Vec::new();
    for p in parts {
      match p {
        Expr::Identifier(ref s) if s == "True" => {}
        Expr::FunctionCall { ref name, ref args } if name == "And" => {
          flat.extend(args.iter().cloned());
        }
        other => flat.push(other),
      }
    }
    if flat.len() == 1 {
      flat.pop().unwrap()
    } else {
      call("And", flat)
    }
  }
  fn is_false(e: &Expr) -> bool {
    matches!(e, Expr::Identifier(s) if s == "False")
  }
  // The first variable the table depends on, and its two cofactors.
  fn split<'a>(
    variables: &'a [Expr],
    table: &'a [bool],
  ) -> Option<(&'a Expr, &'a [Expr], &'a [bool], &'a [bool])> {
    let (first, rest) = variables.split_first()?;
    let (low, high) = table.split_at(table.len() / 2);
    if low == high {
      return split(rest, low);
    }
    Some((first, rest, high, low))
  }
  // A node written out from its two (already rendered) children.
  fn node(var: &Expr, then: Expr, els: Expr) -> Expr {
    let mut terms = Vec::new();
    if !is_false(&then) {
      terms.push(and(vec![var.clone(), then]));
    }
    if !is_false(&els) {
      terms.push(and(vec![call("Not", vec![var.clone()]), els]));
    }
    match terms.len() {
      0 => bool_expr(false),
      1 => terms.pop().unwrap(),
      _ => call("Or", terms),
    }
  }
  // A child edge: a constant, a regular node, or the negation of one.
  fn child(variables: &[Expr], table: &[bool]) -> Expr {
    if table.iter().all(|v| *v) {
      return bool_expr(true);
    }
    if table.iter().all(|v| !*v) {
      return bool_expr(false);
    }
    if *table.last().unwrap() {
      regular(variables, table)
    } else {
      let negated: Vec<bool> = table.iter().map(|v| !v).collect();
      call("Not", vec![regular(variables, &negated)])
    }
  }
  fn regular(variables: &[Expr], table: &[bool]) -> Expr {
    let (var, rest, high, low) =
      split(variables, table).expect("a non-constant table");
    node(var, child(rest, high), child(rest, low))
  }
  if table.iter().all(|v| *v) || table.iter().all(|v| !*v) {
    return bool_expr(table[0]);
  }
  if *table.last().unwrap() {
    return regular(variables, table);
  }
  // A complemented root: its negation goes into both children.
  let negated: Vec<bool> = table.iter().map(|v| !v).collect();
  let (var, rest, high, low) =
    split(variables, &negated).expect("a non-constant table");
  let flip = |t: &[bool]| t.iter().map(|v| !v).collect::<Vec<bool>>();
  node(var, child(rest, &flip(high)), child(rest, &flip(low)))
}

/// Drop the clauses a normal form does not need. Distributing a DNF into a
/// CNF leaves consensus clauses behind — `(b || c)` in
/// `(!a || b) && (a || c) && (b || c)` — which subsumption alone cannot see.
/// Clauses are tried from the left, and one whose removal leaves the same
/// truth table goes.
fn bc_drop_redundant_clauses(
  nf: &Expr,
  top: &str,
  variables: &[Expr],
  table: &[bool],
) -> Result<Expr, InterpreterError> {
  let Expr::FunctionCall { name, args } = nf else {
    return Ok(nf.clone());
  };
  if name != top || args.len() < 2 {
    return Ok(nf.clone());
  }
  let mut kept: Vec<Expr> = args.iter().cloned().collect();
  let mut i = 0;
  while i < kept.len() && kept.len() > 1 {
    let mut without = kept.clone();
    without.remove(i);
    let candidate = call(top, without.clone());
    if bc_truth_table(&candidate, variables)?.as_deref() == Some(table) {
      kept = without;
    } else {
      i += 1;
    }
  }
  Ok(if kept.len() == 1 {
    kept.into_iter().next().unwrap()
  } else {
    call(top, kept)
  })
}

fn is_truth_value(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s == "True" || s == "False")
}

/// `expr` where `condition` holds: `True` or `False` where the condition
/// decides it, and with the values of the variables that it fixes.
fn under_condition(
  expr: &Expr,
  condition: &Expr,
) -> Result<Expr, InterpreterError> {
  let literals: Vec<Expr> = match condition {
    Expr::FunctionCall { name, args } if name == "And" => args.to_vec(),
    other => vec![other.clone()],
  };
  let mut value = expr.clone();
  let mut fixed = true;
  for literal in &literals {
    match literal {
      Expr::Identifier(v) if v != "True" && v != "False" => {
        value = crate::syntax::substitute_variable(&value, v, &bool_expr(true));
      }
      Expr::FunctionCall { name, args }
        if name == "Not" && matches!(&args[..], [Expr::Identifier(_)]) =>
      {
        if let Expr::Identifier(v) = &args[0] {
          value =
            crate::syntax::substitute_variable(&value, v, &bool_expr(false));
        }
      }
      _ => fixed = false,
    }
  }
  if fixed {
    return crate::evaluator::evaluate_expr_to_expr(&value);
  }
  if !matches!(condition, Expr::FunctionCall { name, .. }
    if matches!(name.as_str(), "And" | "Or" | "Not" | "Xor" | "Implies" | "Equivalent" | "Nand" | "Nor"))
  {
    return Ok(expr.clone());
  }
  let follows = |e: Expr| {
    crate::evaluator::evaluate_expr_to_expr(&call1(
      "TautologyQ",
      call("Implies", vec![condition.clone(), e]),
    ))
    .map(|v| matches!(&v, Expr::Identifier(s) if s == "True"))
  };
  if follows(expr.clone())? {
    return Ok(bool_expr(true));
  }
  if follows(call1("Not", expr.clone()))? {
    return Ok(bool_expr(false));
  }
  Ok(expr.clone())
}

/// BooleanConvert[expr] or BooleanConvert[expr, form]
/// Convert boolean expressions to different normal forms.
/// Supported forms: "DNF"/"SOP", "CNF"/"POS", "AND", "OR", "NAND", "NOR",
/// "IMPLIES", "ANF", "IF"/"BDT", "BFF", or default (DNF).
pub fn boolean_convert_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // With a condition as well, the form has to be one.
  if let [expr, form, _] = args {
    if !matches!(form, Expr::String(_)) {
      crate::emit_message(&crate::syntax::format_message_slots(
        "BooleanConvert::bform: {} is not a valid Boolean expression form \
         specification.",
        &[form],
      ));
      return Ok(unevaluated("BooleanConvert", args));
    }
    let expr = &under_condition(expr, &args[2])?;
    if is_truth_value(expr) {
      return Ok(expr.clone());
    }
    let converted = boolean_convert_ast(&[expr.clone(), form.clone()])?;
    return Ok(match &converted {
      Expr::FunctionCall { name, .. } if name == "BooleanConvert" => {
        unevaluated("BooleanConvert", args)
      }
      _ => converted,
    });
  }
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "BooleanConvert expects 1 to 3 arguments".into(),
    ));
  }

  let expr = &args[0];
  // Helper: sort literals within And/Or clauses, and the clauses themselves,
  // for canonical output. wolframscript orders literals by the variable they
  // mention whether or not it is negated — `(a || !b)`, not `(!b || a)` — and
  // orders clauses literal by literal, a negated one first, so
  // `(!a || b) && (a || !b)` and not the other way round.
  fn sort_boolean_expr(expr: &Expr) -> Expr {
    /// The variable each literal mentions and whether it is negated, with a
    /// negated literal sorting first, literal by literal:
    /// `(!a || !b || c) && (a || b)`.
    fn sort_key(e: &Expr) -> Vec<(String, u8)> {
      match e {
        Expr::FunctionCall { name, args } if name == "Or" || name == "And" => {
          args.iter().flat_map(sort_key).collect()
        }
        Expr::FunctionCall { name, args }
          if name == "Not" && args.len() == 1 =>
        {
          vec![(expr_to_string(&args[0]), 0)]
        }
        Expr::UnaryOp {
          op: UnaryOperator::Not,
          operand,
        } => vec![(expr_to_string(operand), 0)],
        _ => vec![(expr_to_string(e), 1)],
      }
    }
    match expr {
      Expr::FunctionCall { name, args } if name == "Or" || name == "And" => {
        let mut sorted_args: Vec<Expr> =
          args.iter().map(sort_boolean_expr).collect();
        sorted_args.sort_by_key(sort_key);
        Expr::FunctionCall {
          name: name.clone(),
          args: sorted_args.into(),
        }
      }
      _ => expr.clone(),
    }
  }

  let form = if args.len() == 2 {
    match &args[1] {
      // The names of the forms are case-insensitive.
      Expr::String(s) => {
        let form = s.to_uppercase();
        if !matches!(
          form.as_str(),
          "DNF"
            | "SOP"
            | "CNF"
            | "POS"
            | "NAND"
            | "NOR"
            | "ANF"
            | "IF"
            | "BDT"
            | "AND"
            | "OR"
            | "BFF"
            | "ESOP"
            | "IMPLIES"
        ) {
          crate::emit_message(&format!(
            "BooleanConvert::bform: {s} is not a valid Boolean expression form specification."
          ));
          return Ok(unevaluated("BooleanConvert", args));
        }
        form
      }
      // Anything else is a condition, under the default form.
      condition => {
        let value = under_condition(&args[0], condition)?;
        return if is_truth_value(&value) {
          Ok(value)
        } else {
          boolean_convert_ast(&[value])
        };
      }
    }
  } else {
    "DNF".to_string()
  };

  // An expression true (or false) under every assignment has no normal form
  // to write out, whichever one was asked for.
  let variables = boolean_variable_list(expr);
  let table = bc_truth_table(expr, &variables)?;
  if let Some(table) = &table {
    if table.iter().all(|v| *v) {
      return Ok(bool_expr(true));
    }
    if table.iter().all(|v| !*v) {
      return Ok(bool_expr(false));
    }
  }

  // A conjunction of literals is a normal form as it is written.
  let normalized = normalize_not(expr);
  let is_literal = |e: &Expr| {
    let atom = match e {
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } => operand.as_ref(),
      other => other,
    };
    variables
      .iter()
      .any(|v| crate::evaluator::expr_equal(v, atom))
  };
  let literals = matches!(&normalized, Expr::FunctionCall { name, args }
    if name == "And"
      && args.len() == variables.len()
      && args.iter().all(is_literal));
  let dnf = || match &table {
    _ if literals => normalized.clone(),
    Some(table) => truth_table_to_expr(table, &variables),
    None => canonicalize_dnf(&normalize_not(&to_dnf(expr))),
  };
  let cnf = || -> Result<Expr, InterpreterError> {
    if let Some(table) = &table {
      return Ok(truth_table_to_cnf(table, &variables));
    }
    let cnf =
      sort_boolean_expr(&normalize_not(&reduce_cnf_clauses(&to_cnf(expr))));
    match &table {
      Some(table) => bc_drop_redundant_clauses(&cnf, "And", &variables, table),
      None => Ok(cnf),
    }
  };

  let result = match form.as_str() {
    // `SOP` and `POS` are the sum-of-products and product-of-sums names for
    // the same two normal forms.
    "DNF" | "SOP" => dnf(),
    "CNF" | "POS" => cnf()?,
    // A DNF is a Nand of Nands, a CNF a Nor of Nors.
    "NAND" => normalize_not(&bc_to_sheffer(&dnf(), "Or", "And", "Nand")),
    "NOR" => normalize_not(&bc_to_sheffer(&cnf()?, "And", "Or", "Nor")),
    "ANF" | "IF" | "BDT" => {
      let Some(table) = &table else {
        return Ok(unevaluated("BooleanConvert", args));
      };
      let built = match form.as_str() {
        "ANF" => bc_algebraic_normal_form(&variables, table),
        "BDT" => bc_binary_decision_tree(&variables, table),
        _ => bc_decision_tree(&variables, table),
      };
      normalize_not(&built)
    }
    // The BooleanFunction form: the opaque `BooleanFunction["BDD" -> …]`
    // object of the truth table, applied to the variables.
    "BFF" => {
      let Some(table) = &table else {
        return Ok(unevaluated("BooleanConvert", args));
      };
      Expr::CurriedCall {
        func: Box::new(bdd_object(table, variables.len())),
        args: variables.clone(),
      }
    }
    // Express with Implies and Not only, starting from the DNF.
    // (A disjunction of literals keeps its order.)
    "IMPLIES" => {
      let written = match &normalized {
        Expr::FunctionCall { name, args }
          if name == "Or" && args.iter().all(is_literal) =>
        {
          normalized.clone()
        }
        _ => dnf(),
      };
      normalize_not(&bc_to_implies(&written))
    }
    // Express with Or and Not only: take the DNF and rewrite every
    // conjunctive clause And[l…] as Not[Or[!l…]] (De Morgan). normalize_not
    // renders the introduced Not[…] wrappers with the `!` operator.
    "OR" => normalize_not(&bc_to_single_connective(&dnf(), "Or", "And", "Or")),
    // Express with And and Not only: take the CNF and rewrite every
    // disjunctive clause Or[l…] as Not[And[!l…]] (De Morgan).
    "AND" => {
      normalize_not(&bc_to_single_connective(&cnf()?, "And", "Or", "And"))
    }
    _ => {
      return Ok(unevaluated("BooleanConvert", args));
    }
  };

  Ok(result)
}

/// Drop the redundancy distributing a DNF into a CNF leaves behind: a literal
/// repeated inside a clause, a clause holding both polarities of a variable
/// (it is always true), and a clause implied by a shorter one. The surviving
/// clauses keep the order they first appeared in.
fn reduce_cnf_clauses(expr: &Expr) -> Expr {
  /// The literals of a clause as `(negated, name)` keys, or None when the
  /// clause is not a disjunction of literals.
  fn clause_literals(clause: &Expr) -> Option<Vec<((bool, String), Expr)>> {
    let parts: Vec<&Expr> = match clause {
      Expr::FunctionCall { name, args } if name == "Or" => {
        args.iter().collect()
      }
      other => vec![other],
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
      let key = match part {
        Expr::FunctionCall { name, args }
          if name == "Not" && args.len() == 1 =>
        {
          (true, expr_to_string(&args[0]))
        }
        Expr::UnaryOp {
          op: UnaryOperator::Not,
          operand,
        } => (true, expr_to_string(operand)),
        Expr::Identifier(name) => (false, name.clone()),
        _ => return None,
      };
      out.push((key, part.clone()));
    }
    Some(out)
  }

  let clauses: Vec<&Expr> = match expr {
    Expr::FunctionCall { name, args } if name == "And" => args.iter().collect(),
    // A lone clause still loses its repeated literals.
    single => vec![single],
  };
  let mut reduced: Vec<(Vec<(bool, String)>, Expr)> = Vec::new();
  for clause in clauses {
    let Some(literals) = clause_literals(clause) else {
      return expr.clone();
    };
    let mut keys: Vec<(bool, String)> = Vec::new();
    let mut kept: Vec<Expr> = Vec::new();
    for (key, literal) in literals {
      if keys.contains(&key) {
        continue;
      }
      keys.push(key.clone());
      kept.push(literal);
    }
    // A clause holding a variable and its negation is satisfied by anything.
    if keys
      .iter()
      .any(|(negated, name)| keys.contains(&(!negated, name.clone())))
    {
      continue;
    }
    let rebuilt = if kept.len() == 1 {
      kept.remove(0)
    } else {
      call("Or", kept)
    };
    reduced.push((keys, rebuilt));
  }
  // A one-literal clause l makes ¬l false everywhere, so it is struck from
  // every other clause: `!a && (a || b)` is `!a && b`.
  loop {
    let units: Vec<(bool, String)> = reduced
      .iter()
      .filter(|(keys, _)| keys.len() == 1)
      .map(|(keys, _)| keys[0].clone())
      .collect();
    let mut changed = false;
    for (keys, clause) in &mut reduced {
      if keys.len() < 2 {
        continue;
      }
      let kept: Vec<usize> = (0..keys.len())
        .filter(|&i| {
          let (negated, name) = &keys[i];
          !units.contains(&(!negated, name.clone()))
        })
        .collect();
      if kept.is_empty() {
        return bool_expr(false);
      }
      if kept.len() == keys.len() {
        continue;
      }
      let literals: Vec<Expr> = match &*clause {
        Expr::FunctionCall { args, .. } => args.to_vec(),
        other => vec![other.clone()],
      };
      *keys = kept.iter().map(|&i| keys[i].clone()).collect();
      let mut lits: Vec<Expr> =
        kept.iter().map(|&i| literals[i].clone()).collect();
      *clause = if lits.len() == 1 {
        lits.remove(0)
      } else {
        call("Or", lits)
      };
      changed = true;
    }
    if !changed {
      break;
    }
  }
  // A clause implied by a shorter one carries nothing of its own.
  let mut survivors: Vec<Expr> = Vec::new();
  for (i, (keys, clause)) in reduced.iter().enumerate() {
    let subsumed = reduced.iter().enumerate().any(|(j, (other, _))| {
      j != i
        && other.iter().all(|k| keys.contains(k))
        && (other.len() < keys.len() || (other.len() == keys.len() && j < i))
    });
    if !subsumed {
      survivors.push(clause.clone());
    }
  }
  match survivors.len() {
    0 => bool_expr(true),
    1 => survivors.remove(0),
    _ => call("And", survivors),
  }
}

/// TautologyQ[expr] - True if the boolean expression is true for all variable
/// assignments. TautologyQ[expr, {vars}] tests over the explicitly given
/// variables; if a variable of `expr` is missing from the list the expression
/// is not Boolean-valued and the call stays unevaluated (matching wolframscript).
pub fn tautology_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("TautologyQ", args));
  if args.len() != 1 && args.len() != 2 {
    return unevaluated();
  }

  let expr = &args[0];
  // (An empty list names no variables.)
  let explicit_vars =
    args.len() == 2 && !matches!(&args[1], Expr::List(v) if v.is_empty());

  // Determine the variables to enumerate over.
  let var_list: Vec<Expr> = if explicit_vars {
    // A single variable may stand alone.

    match &args[1] {
      Expr::List(items) => items.to_vec(),
      v => vec![v.clone()],
    }
  } else {
    boolean_variable_list(expr)
  };
  let n = var_list.len();

  // Limit to 20 variables to prevent combinatorial explosion
  if n > 20 {
    return unevaluated();
  }

  let compiled = BoolNode::compile(expr, &var_list);
  let mut has_false = false;
  // From all True on, the last variable changing fastest.
  for bits in (0..(1u64 << n)).rev() {
    let values = |i: usize| (bits >> (n - 1 - i)) & 1 == 1;
    match boolean_value_under(expr, compiled.as_ref(), &var_list, &values)? {
      Some(true) => {}
      Some(false) => has_false = true,
      None => {
        // A non-Boolean result means a free variable remained. With an explicit
        // variable list this is an error; for the auto-detected form it
        // cannot happen, but treat it as not-True.
        if explicit_vars {
          use crate::syntax::MessagePiece;
          let negated = call1("Not", expr.clone());
          let assignment =
            Expr::List((0..n).map(|i| bool_expr(values(i))).collect());
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            MessagePiece::Text("TautologyQ::boolv: ".to_string()),
            MessagePiece::Expr(&negated),
            MessagePiece::Text(" is not Boolean valued at ".to_string()),
            MessagePiece::Expr(&assignment),
            MessagePiece::Text(".".to_string()),
          ]));
          return unevaluated();
        }
        has_false = true;
      }
    }
  }

  Ok(bool_expr(!has_false))
}

/// The explicit expression of `BooleanFunction[k, n]` in the given
/// variables, in the minimal sum-of-products form Wolfram writes it in —
/// the value of `BooleanFunction[k, n, vars]` and of the applied form
/// `BooleanFunction[k, n][v1, …, vn]` once any argument is symbolic.
///
/// Bit `v` of `k` is the value for the assignment reading the variables as
/// a binary number with the first variable most significant and True as 1,
/// so `BooleanFunction[7, 2]` is Nand. `k` is taken two's-complement, which
/// is what makes `BooleanFunction[-1, n]` the constant True.
pub fn boolean_function_expr(k: i128, vars: &[Expr]) -> Expr {
  truth_table_to_expr(&truth_table_from_index(k, vars.len()), vars)
}

/// The truth table of `BooleanFunction[k, n]`, indexed by the assignment
/// read as a binary number with the first variable most significant and
/// True as 1. `k` is taken two's-complement, which is what makes
/// `BooleanFunction[-1, n]` the constant True.
pub fn truth_table_from_index(k: i128, n: usize) -> Vec<bool> {
  // Bits past the 128 of `k` repeat its sign bit, as two's complement does.
  (0..(1usize << n))
    .map(|i| (k >> i.min(127)) & 1 == 1)
    .collect()
}

/// One node of a reduced ordered binary decision diagram: the variable it
/// branches on and its two outgoing edges. An edge is a `(node, negated)`
/// pair where node `0` is the True terminal, so `(0, true)` is False.
type BddEdge = (usize, bool);
struct BddNode {
  var: usize,
  then_edge: BddEdge,
  else_edge: BddEdge,
}

/// Wolfram's internal serialization of the ROBDD for a Boolean function of
/// `n` variables — the list carried by the `"BDD" -> {…}` rule inside the
/// `BooleanFunction` object `BooleanFunction[k, n]` evaluates to.
///
/// The first element is `±n`, negative when the root edge is complemented;
/// for a constant function that element is the whole list. Every further
/// group of three is a node `{var, then, else}`, listed in the order a
/// then-branch-first depth-first walk from the root first reaches them. A
/// branch value `v` refers to the `|v|`-th node in that order, negated when
/// `v` is negative, except that `±1` is the True/False terminal — the root
/// sits at position 1 and, having no incoming edge, is never referred to.
/// Complement edges are normalized the usual way: a then-branch is never
/// negated, so `Not` shows up only as a sign on the root or an else-branch.
pub fn bdd_encoding(table: &[bool], n: usize) -> Vec<i64> {
  let mut nodes: Vec<BddNode> = Vec::new();
  let mut unique: BTreeMap<(usize, BddEdge, BddEdge), usize> = BTreeMap::new();

  // Assignments sharing a prefix of the variables are contiguous in the
  // table, with the branch variable splitting the block in half: the upper
  // half is where it is True.
  fn build(
    table: &[bool],
    var: usize,
    lo: usize,
    len: usize,
    nodes: &mut Vec<BddNode>,
    unique: &mut BTreeMap<(usize, BddEdge, BddEdge), usize>,
  ) -> BddEdge {
    if len == 1 {
      return (0, !table[lo]);
    }
    let half = len / 2;
    let then_edge = build(table, var + 1, lo + half, half, nodes, unique);
    let else_edge = build(table, var + 1, lo, half, nodes, unique);
    // The variable does not matter on this sub-cube, so no node for it.
    if then_edge == else_edge {
      return then_edge;
    }
    // Keep the then-branch positive, pushing its sign up to the parent.
    let negated = then_edge.1;
    let flip = |e: BddEdge| if negated { (e.0, !e.1) } else { e };
    let (then_edge, else_edge) = (flip(then_edge), flip(else_edge));
    let id = *unique
      .entry((var, then_edge, else_edge))
      .or_insert_with(|| {
        nodes.push(BddNode {
          var,
          then_edge,
          else_edge,
        });
        nodes.len()
      });
    (id, negated)
  }

  let root = build(table, 0, 0, table.len(), &mut nodes, &mut unique);
  let mut out = vec![if root.1 { -(n as i64) } else { n as i64 }];
  if root.0 == 0 {
    return out;
  }

  // Number the nodes in first-visit order of a then-first depth-first walk,
  // then write them out in that same order.
  let mut position: BTreeMap<usize, usize> = BTreeMap::new();
  let mut order: Vec<usize> = Vec::new();
  fn visit(
    id: usize,
    nodes: &[BddNode],
    position: &mut BTreeMap<usize, usize>,
    order: &mut Vec<usize>,
  ) {
    if id == 0 || position.contains_key(&id) {
      return;
    }
    position.insert(id, order.len() + 1);
    order.push(id);
    let node = &nodes[id - 1];
    visit(node.then_edge.0, nodes, position, order);
    visit(node.else_edge.0, nodes, position, order);
  }
  visit(root.0, &nodes, &mut position, &mut order);

  for id in &order {
    let node = &nodes[id - 1];
    let reference = |e: BddEdge| -> i64 {
      let p = if e.0 == 0 { 1 } else { position[&e.0] } as i64;
      if e.1 { -p } else { p }
    };
    out.push(node.var as i64);
    out.push(reference(node.then_edge));
    out.push(reference(node.else_edge));
  }
  out
}

/// The `BooleanFunction["BDD" -> {…}]` object for a truth table, which is
/// what `BooleanFunction[k, n]`, `BooleanMinterms[spec, n]` and
/// `BooleanMaxterms[spec, n]` all evaluate to in wolframscript.
pub fn bdd_object(table: &[bool], n: usize) -> Expr {
  call(
    "BooleanFunction",
    vec![rule_expr(
      str_expr("BDD"),
      Expr::List(
        bdd_encoding(table, n)
          .into_iter()
          .map(|v| Expr::Integer(v as i128))
          .collect(),
      ),
    )],
  )
}

/// The variable count and truth table a `BooleanFunction["BDD" -> {…}]`
/// object encodes — the inverse of [`bdd_object`]. Anything that is not
/// such an object, or whose encoding is malformed, gives None.
pub fn bdd_from_object(expr: &Expr) -> Option<(usize, Vec<bool>)> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "BooleanFunction" || args.len() != 1 {
    return None;
  }
  let Expr::Rule {
    pattern,
    replacement,
  } = &args[0]
  else {
    return None;
  };
  match pattern.as_ref() {
    Expr::String(s) if s == "BDD" => {}
    _ => return None,
  }
  let Expr::List(items) = replacement.as_ref() else {
    return None;
  };
  let code: Vec<i64> = items
    .iter()
    .map(|i| match i {
      Expr::Integer(v) => i64::try_from(*v).ok(),
      _ => None,
    })
    .collect::<Option<_>>()?;
  let (head, rest) = code.split_first()?;
  if rest.len() % 3 != 0 {
    return None;
  }
  let n = head.unsigned_abs() as usize;
  if n > 24 {
    return None;
  }
  let root_negated = *head < 0;
  let triples: Vec<&[i64]> = rest.chunks(3).collect();
  if triples.iter().any(|t| t[0] < 0 || t[0] as usize >= n) {
    return None;
  }

  // `±1` is the terminal; any other reference is the node at that position,
  // one-based in the order the triples are listed.
  let follow = |reference: i64| -> Option<(usize, bool)> {
    let position = reference.unsigned_abs() as usize;
    if position == 0 || position > triples.len() {
      return None;
    }
    Some((position, reference < 0))
  };
  let mut table = Vec::with_capacity(1 << n);
  for index in 0..(1usize << n) {
    let bits: Vec<bool> =
      (0..n).map(|v| (index >> (n - 1 - v)) & 1 == 1).collect();
    let mut value = !root_negated;
    let mut position = 1usize;
    if triples.is_empty() {
      table.push(value);
      continue;
    }
    loop {
      let triple = triples[position - 1];
      let branch = if bits[triple[0] as usize] {
        triple[1]
      } else {
        triple[2]
      };
      if branch.unsigned_abs() == 1 {
        // The True terminal, reached through however many complements.
        if branch < 0 {
          value = !value;
        }
        break;
      }
      let (next, negated) = follow(branch)?;
      if negated {
        value = !value;
      }
      position = next;
    }
    table.push(value);
  }
  Some((n, table))
}

/// The explicit Boolean expression a truth table stands for, in the minimal
/// sum-of-products form Wolfram writes it in.
pub fn truth_table_to_expr(table: &[bool], vars: &[Expr]) -> Expr {
  let n = vars.len();
  if n == 0 {
    return bool_expr(table.first().copied().unwrap_or(false));
  }
  implicants_to_expr(&irredundant_cover(table, n), vars)
}

/// The conjunctive counterpart of [`truth_table_to_expr`]: the negated terms
/// of the negated function.
pub fn truth_table_to_cnf(table: &[bool], vars: &[Expr]) -> Expr {
  let negated: Vec<bool> = table.iter().map(|v| !v).collect();
  if vars.is_empty() {
    return bool_expr(table.first().copied().unwrap_or(false));
  }
  cover_to_expr(&irredundant_cover(&negated, vars.len()), vars, true)
}

/// An irredundant sum of prime implicants of a truth table (Minato and
/// Morreale). The last variable is split on first, which is what
/// wolframscript's choice among such sums agrees with most often.
fn irredundant_cover(table: &[bool], n: usize) -> Vec<Implicant> {
  /// Covers `lower` without leaving `upper`; `order` are the variables, the
  /// first of which the halves of the tables belong to.
  fn cover(
    lower: &[bool],
    upper: &[bool],
    order: &[usize],
  ) -> (Vec<Implicant>, Vec<bool>) {
    if !lower.contains(&true) {
      return (Vec::new(), vec![false; lower.len()]);
    }
    if !upper.contains(&false) {
      let all = Implicant { mask: 0, value: 0 };
      return (vec![all], vec![true; lower.len()]);
    }
    let combine = |a: &[bool], b: &[bool], f: fn(bool, bool) -> bool| {
      a.iter()
        .zip(b)
        .map(|(a, b)| f(*a, *b))
        .collect::<Vec<bool>>()
    };
    let minus = |a: &[bool], b: &[bool]| combine(a, b, |a, b| a && !b);
    let or = |a: &[bool], b: &[bool]| combine(a, b, |a, b| a || b);
    let half = lower.len() / 2;
    let (low0, low1) = lower.split_at(half);
    let (up0, up1) = upper.split_at(half);
    let (without, covered0) = cover(&minus(low0, up1), up0, &order[1..]);
    let (with, covered1) = cover(&minus(low1, up0), up1, &order[1..]);
    let (free, covered) = cover(
      &or(&minus(low0, &covered0), &minus(low1, &covered1)),
      &combine(up0, up1, |a, b| a && b),
      &order[1..],
    );
    let bit = 1u64 << order[0];
    let mut terms = free;
    terms.extend(without.into_iter().map(|t| Implicant {
      mask: t.mask | bit,
      value: t.value,
    }));
    terms.extend(with.into_iter().map(|t| Implicant {
      mask: t.mask | bit,
      value: t.value | bit,
    }));
    let mut all = or(&covered0, &covered);
    all.extend(or(&covered1, &covered));
    (terms, all)
  }
  let order: Vec<usize> = std::iter::once(n - 1).chain(0..n - 1).collect();
  // The table with the last variable in the highest bit of the index.
  let rotated: Vec<bool> = (0..table.len())
    .map(|i| table[(i << 1 | i >> (n - 1)) & (table.len() - 1)])
    .collect();
  cover(&rotated, &rotated, &order).0
}

/// `If[p, q, r]` among the connectives of a Boolean expression as
/// `(p && q) || (!p && r)`.
pub fn expand_conditionals(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } if name == "If" && args.len() == 3 => {
      eliminate_connectives(expr)
    }
    Expr::FunctionCall { name, .. }
      if !matches!(
        name.as_str(),
        "And"
          | "Or"
          | "Not"
          | "Xor"
          | "Xnor"
          | "Nand"
          | "Nor"
          | "Implies"
          | "Equivalent"
          | "Majority"
      ) =>
    {
      expr.clone()
    }
    Expr::FunctionCall { .. }
    | Expr::List(_)
    | Expr::UnaryOp {
      op: UnaryOperator::Not,
      ..
    }
    | Expr::BinaryOp {
      op: BinaryOperator::And | BinaryOperator::Or,
      ..
    } => crate::syntax::map_children(expr, &|c| expand_conditionals(c)),
    _ => expr.clone(),
  }
}

/// Rewrites every `BooleanFunction[bdd][v1, …, vn]` inside an expression to
/// the explicit Boolean expression in those variables. The object is opaque
/// to the evaluator, so the Boolean-algebra functions (`BooleanConvert`,
/// `BooleanMinimize`, `SatisfiableQ`, …) run this first to get back to
/// ordinary connectives — matching wolframscript, where
/// `BooleanConvert[BooleanFunction[7, 2][a, b]]` is `!a || !b`.
pub fn expand_boolean_function_objects(expr: &Expr) -> Expr {
  if let Expr::CurriedCall { func, args } = expr
    && let Some((n, table)) = bdd_from_object(func)
    && args.len() == n
  {
    let vars: Vec<Expr> =
      args.iter().map(expand_boolean_function_objects).collect();
    return truth_table_to_expr(&table, &vars);
  }
  match expr {
    Expr::List(items) => {
      Expr::List(items.iter().map(expand_boolean_function_objects).collect())
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(expand_boolean_function_objects).collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      expand_boolean_function_objects(left),
      expand_boolean_function_objects(right),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(expand_boolean_function_objects(operand)),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: Box::new(expand_boolean_function_objects(func)),
      args: args.iter().map(expand_boolean_function_objects).collect(),
    },
    other => other.clone(),
  }
}

/// BooleanFunction[k, n] — the k-th Boolean function of n variables, as the
/// opaque BDD object wolframscript returns; and BooleanFunction[k, n, vars],
/// which writes that function out in the given variables. A variable list
/// longer than `n` keeps only its first `n` entries, matching wolframscript.
pub fn boolean_function_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("BooleanFunction", args));
  // `BooleanFunction[k]` has as few variables as the digits of `k` need.
  if let [Expr::Integer(k)] = args
    && *k != 0
  {
    let bits = k.unsigned_abs().bit_width();
    let count = i128::from(bits.next_power_of_two().trailing_zeros());
    return boolean_function_ast(&[args[0].clone(), Expr::Integer(count)]);
  }
  if args.len() != 2 && args.len() != 3 {
    return unevaluated();
  }
  // Only a number gives the function of a number of variables.
  if matches!(
    &args[0],
    Expr::List(_) | Expr::String(_) | Expr::Identifier(_)
  ) && matches!(&args[1], Expr::Integer(_))
  {
    let call = unevaluated()?;
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BooleanFunction::bspec: ",
      &call,
      " is not a valid BooleanFunction specification.",
    ));
    return Ok(call);
  }
  let (Expr::Integer(k), Expr::Integer(n)) = (
    &evaluate_expr_to_expr(&args[0])?,
    &evaluate_expr_to_expr(&args[1])?,
  ) else {
    return unevaluated();
  };
  if *n < 0 || *n > 24 {
    return unevaluated();
  }
  let n = *n as usize;
  let table = truth_table_from_index(*k, n);
  let Some(vars) = args.get(2) else {
    // A function of no variables is a constant, which wolframscript hands
    // back as the pure function `True &` rather than a BDD object.
    if n == 0 {
      return Ok(Expr::Function {
        body: Box::new(bool_expr(table[0])),
      });
    }
    return Ok(bdd_object(&table, n));
  };
  let Expr::List(vars) = &evaluate_expr_to_expr(vars)? else {
    return unevaluated();
  };
  if vars.len() < n {
    crate::emit_message(&format!(
      "BooleanFunction::{}: BooleanFunction[<{n}>] called with {} \
       argument{}; {n} arguments are expected.",
      if vars.len() == 1 { "argr" } else { "argrx" },
      vars.len(),
      if vars.len() == 1 { "" } else { "s" },
    ));
    if table.iter().all(|v| *v == table[0]) {
      return Ok(bool_expr(table[0]));
    }
    return unevaluated();
  }
  Ok(truth_table_to_expr(&table, &vars[..n]))
}

/// `BooleanFunction[spec, {x1, …}]`, where `spec` is an index, a truth table
/// or a list of rules, written out in the variables; a form such as `"CNF"`
/// may follow, also after `BooleanFunction[k, n, {x1, …}]`.
pub fn boolean_function_of_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let bad = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BooleanFunction::bspec: ",
      &unevaluated("BooleanFunction", args),
      " is not a valid BooleanFunction specification.",
    ));
    Ok(unevaluated("BooleanFunction", args))
  };
  if let [_, _, _, form] = args
    && crate::functions::predicate_ast::is_numeric_q(form)
  {
    return bad();
  }
  let (written, format) = if args.len() == 4 {
    (boolean_function_ast(&args[..3])?, Some(&args[3]))
  } else {
    let Expr::List(vars) = &args[1] else {
      return bad();
    };
    let written = match &args[0] {
      Expr::Integer(_) => boolean_function_ast(&[
        args[0].clone(),
        Expr::Integer(vars.len() as i128),
        args[1].clone(),
      ])?,
      Expr::List(entries) => {
        // (The messages name the whole call.)
        let object = crate::quietly(|| boolean_function_rules_ast(&args[..1]))?;
        match &object {
          Expr::Function { body } => body.as_ref().clone(),
          _ => match bdd_from_object(&object) {
            Some((n, table)) if n == vars.len() && !entries.is_empty() => {
              truth_table_to_expr(&table, vars)
            }
            _ => return bad(),
          },
        }
      }
      _ => return bad(),
    };
    (written, args.get(2))
  };
  if matches!(&written, Expr::FunctionCall { name, .. }
    if name == "BooleanFunction")
  {
    return bad();
  }
  match format {
    Some(format) => boolean_convert_ast(&[written, format.clone()]),
    None => Ok(written),
  }
}

/// BooleanFunction[{{b1, …, bn} -> v, …}] — the Boolean function given by
/// rules whose left sides are lists of 1/0/True/False or `_` (any value).
/// The first rule matching an input decides its value. Inputs no rule
/// covers are "don't care": a subcube of the inputs (read with the first
/// variable outermost) whose specified values all agree takes that value,
/// and a half with nothing specified copies its sibling, so the variable
/// drops out — wolframscript's choice, e.g. `{{1, 1} -> 1, {0, 0} -> 0}`
/// is the first variable and `{{1, _} -> 1}` is `True`.
pub fn boolean_function_rules_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let bspec = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BooleanFunction::bspec: ",
      &unevaluated("BooleanFunction", args),
      " is not a valid BooleanFunction specification.",
    ));
    Ok(unevaluated("BooleanFunction", args))
  };
  let Expr::List(rules) = &args[0] else {
    return bspec();
  };
  let bit = |e: &Expr| match e {
    Expr::Integer(1) => Some(true),
    Expr::Integer(0) => Some(false),
    Expr::Identifier(s) if s == "True" => Some(true),
    Expr::Identifier(s) if s == "False" => Some(false),
    _ => None,
  };
  // A list of values is the truth table, from all inputs True to all False.
  if let Some(table) = rules.iter().map(bit).collect::<Option<Vec<bool>>>()
    && table.len() > 1
    && table.len().is_power_of_two()
  {
    let n = table.len().trailing_zeros() as usize;
    let table: Vec<bool> = table.into_iter().rev().collect();
    return Ok(bdd_object(&table, n));
  }
  // Each rule as (per-variable constraint, value); `None` matches anything.
  let mut parsed: Vec<(Vec<Option<bool>>, bool)> = Vec::new();
  for r in rules {
    let Expr::Rule {
      pattern,
      replacement,
    } = r
    else {
      return bspec();
    };
    let (Expr::List(lhs), Some(value)) =
      (pattern.as_ref(), bit(replacement.as_ref()))
    else {
      return bspec();
    };
    let mut constraint = Vec::with_capacity(lhs.len());
    for e in lhs {
      match e {
        Expr::Pattern {
          name,
          head: None,
          blank_type: 1,
        } if name.is_empty() => constraint.push(None),
        Expr::FunctionCall { name, args }
          if name == "Blank" && args.is_empty() =>
        {
          constraint.push(None);
        }
        other => match bit(other) {
          Some(b) => constraint.push(Some(b)),
          None => return bspec(),
        },
      }
    }
    parsed.push((constraint, value));
  }
  let Some(n) = parsed.first().map(|(c, _)| c.len()) else {
    return bspec();
  };
  if n == 0 || n > 24 || parsed.iter().any(|(c, _)| c.len() != n) {
    return bspec();
  }
  // The specified truth table: entry i is the input whose variable j is
  // bit n - 1 - j of i.
  let spec: Vec<Option<bool>> = (0..(1usize << n))
    .map(|i| {
      parsed.iter().find_map(|(constraint, value)| {
        constraint
          .iter()
          .enumerate()
          .all(|(j, c)| c.is_none_or(|b| b == ((i >> (n - 1 - j)) & 1 == 1)))
          .then_some(*value)
      })
    })
    .collect();
  /// Resolve the don't-cares of one subcube; `None` when it has no
  /// specified entry at all.
  fn resolve(spec: &[Option<bool>]) -> Option<Vec<bool>> {
    let mut known = spec.iter().flatten();
    let first = *known.next()?;
    if known.all(|v| *v == first) {
      return Some(vec![first; spec.len()]);
    }
    let (lo, hi) = spec.split_at(spec.len() / 2);
    let (lo, hi) = match (resolve(lo), resolve(hi)) {
      (Some(lo), Some(hi)) => (lo, hi),
      (Some(lo), None) => (lo.clone(), lo),
      (None, Some(hi)) => (hi.clone(), hi),
      (None, None) => {
        unreachable!("a subcube with entries has a half with one")
      }
    };
    Some([lo, hi].concat())
  }
  let table = resolve(&spec).unwrap_or_else(|| vec![false; spec.len()]);
  Ok(bdd_object(&table, n))
}

/// BooleanMinimize[expr], BooleanMinimize[expr, form] or
/// BooleanMinimize[expr, form, cond] - the minimal sum-of-products form
/// (`"CNF"`: product-of-sums) of `expr`, its value free wherever `cond`
/// fails. A non-string second argument is the condition, with the default
/// form. The other forms of `BooleanConvert` are reached from the minimal
/// DNF (`"NAND"`, `"OR"`, `"ANF"`) or CNF (`"NOR"`, `"AND"`).
pub fn boolean_minimize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (expr, form, cond) = match args {
    [expr] => (expr, "DNF".to_string(), None),
    [expr, Expr::String(form)] => (expr, form.to_uppercase(), None),
    [expr, cond] => (expr, "DNF".to_string(), Some(cond)),
    [expr, Expr::String(form), cond] => (expr, form.to_uppercase(), Some(cond)),
    [_, form, _] => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "BooleanMinimize::bform: ",
        form,
        " is not a valid Boolean expression form \
         specification.",
      ));
      return Ok(unevaluated("BooleanMinimize", args));
    }
    _ => return Ok(unevaluated("BooleanMinimize", args)),
  };
  let cond = cond.cloned().unwrap_or_else(|| bool_expr(true));
  let still_held = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "BooleanMinimize");
  let convert = |e: Expr, to: &str| {
    evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "BooleanConvert".to_string(),
      args: vec![e, Expr::String(to.to_string())].into(),
    })
  };
  // Minimize the complement and negate the result back into a CNF.
  let cnf = || -> Result<Option<Expr>, InterpreterError> {
    let dnf = minimize_dnf(&call1("Not", expr.clone()), &cond, args)?;
    if still_held(&dnf) {
      return Ok(None);
    }
    convert(call1("Not", dnf), "CNF").map(Some)
  };
  let held = || Ok(unevaluated("BooleanMinimize", args));
  match form.as_str() {
    "DNF" | "SOP" => minimize_dnf(expr, &cond, args),
    "CNF" | "POS" => {
      Ok(cnf()?.unwrap_or_else(|| unevaluated("BooleanMinimize", args)))
    }
    "NAND" | "OR" | "ANF" => {
      let dnf = minimize_dnf(expr, &cond, args)?;
      if still_held(&dnf) {
        held()
      } else {
        convert(dnf, &form)
      }
    }
    "NOR" | "AND" => match cnf()? {
      Some(cnf) => convert(cnf, &form),
      None => held(),
    },
    _ => {
      crate::emit_message(&format!(
        "BooleanMinimize::bform: {form} is not a valid Boolean expression \
         form specification.",
        form = match &args[1] {
          Expr::String(text) => text.clone(),
          other => crate::syntax::expr_to_string(other),
        }
      ));
      held()
    }
  }
}

/// The minimal sum-of-products form of `expr` wherever `cond` holds (its
/// value elsewhere is free); `args` is what the call returns unevaluated
/// when there are too many variables to minimize.
fn minimize_dnf(
  expr: &Expr,
  cond: &Expr,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unconditional = matches!(cond, Expr::Identifier(s) if s == "True");
  // Handle trivial cases
  if matches!(expr, Expr::Identifier(s) if s == "True") {
    return Ok(bool_expr(true));
  }
  if matches!(expr, Expr::Identifier(s) if s == "False") {
    return Ok(bool_expr(false));
  }

  let var_list = if unconditional {
    boolean_variable_list(expr)
  } else {
    boolean_variable_list(&Expr::FunctionCall {
      name: "And".to_string(),
      args: vec![expr.clone(), cond.clone()].into(),
    })
  };
  let n = var_list.len();

  // Limit to 20 variables
  if n > 20 {
    return Ok(unevaluated("BooleanMinimize", args));
  }

  if n == 0 {
    return evaluate_expr_to_expr(expr);
  }

  // The inputs where `cond` fails (a condition that is not Boolean there
  // does not fail).
  let mut free: Vec<u64> = Vec::new();
  if !unconditional {
    let compiled = BoolNode::compile(cond, &var_list);
    for bits in 0..(1u64 << n) {
      let values = |i: usize| (bits >> i) & 1 == 1;
      if boolean_value_under(cond, compiled.as_ref(), &var_list, &values)?
        == Some(false)
      {
        free.push(bits);
      }
    }
  }

  // Build truth table: collect minterms (variable assignments that give True)
  let mut minterms: Vec<u64> = Vec::new();
  let compiled = BoolNode::compile(expr, &var_list);
  for bits in 0..(1u64 << n) {
    let values = |i: usize| (bits >> i) & 1 == 1;
    if free.binary_search(&bits).is_err()
      && boolean_value_under(expr, compiled.as_ref(), &var_list, &values)?
        == Some(true)
    {
      minterms.push(bits);
    }
  }

  if minterms.is_empty() {
    return Ok(bool_expr(false));
  }
  if minterms.len() + free.len() == (1usize << n) {
    return Ok(bool_expr(true));
  }

  // Quine-McCluskey: find prime implicants, the free inputs merging with
  // the true ones but left uncovered.
  let mut cells = minterms.clone();
  cells.extend_from_slice(&free);
  let prime_implicants = quine_mccluskey(&cells, n);

  // Greedy set cover
  let cover = greedy_cover(&prime_implicants, &minterms);

  // Convert to Boolean expression
  Ok(implicants_to_expr(&cover, &var_list))
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Implicant {
  mask: u64,  // which bits matter (1 = matters)
  value: u64, // required value for bits that matter
}

impl Implicant {
  fn covers(&self, minterm: u64) -> bool {
    (minterm & self.mask) == self.value
  }
}

fn quine_mccluskey(minterms: &[u64], n: usize) -> Vec<Implicant> {
  let full_mask = (1u64 << n) - 1;

  let mut current: Vec<Implicant> = minterms
    .iter()
    .map(|&m| Implicant {
      mask: full_mask,
      value: m,
    })
    .collect();

  let mut all_prime: Vec<Implicant> = Vec::new();

  loop {
    let mut next: Vec<Implicant> = Vec::new();
    let mut used = vec![false; current.len()];

    for i in 0..current.len() {
      for j in (i + 1)..current.len() {
        if current[i].mask != current[j].mask {
          continue;
        }
        let diff = current[i].value ^ current[j].value;
        if diff.is_power_of_two() {
          let new_mask = current[i].mask & !diff;
          let new_value = current[i].value & new_mask;
          let merged = Implicant {
            mask: new_mask,
            value: new_value,
          };
          if !next.contains(&merged) {
            next.push(merged);
          }
          used[i] = true;
          used[j] = true;
        }
      }
    }

    for (i, imp) in current.iter().enumerate() {
      if !used[i] && !all_prime.contains(imp) {
        all_prime.push(imp.clone());
      }
    }

    if next.is_empty() {
      break;
    }
    current = next;
  }

  all_prime
}

fn greedy_cover(primes: &[Implicant], minterms: &[u64]) -> Vec<Implicant> {
  let mut uncovered: Vec<u64> = minterms.to_vec();
  let mut cover: Vec<Implicant> = Vec::new();

  // Essential prime implicants
  loop {
    let mut found_essential = false;
    let mut i = 0;
    while i < uncovered.len() {
      let mt = uncovered[i];
      let covering: Vec<usize> = primes
        .iter()
        .enumerate()
        .filter(|(_, p)| p.covers(mt))
        .map(|(idx, _)| idx)
        .collect();
      if covering.len() == 1 {
        let essential = &primes[covering[0]];
        if !cover.contains(essential) {
          cover.push(essential.clone());
          found_essential = true;
        }
        uncovered.retain(|&m| !essential.covers(m));
        i = 0;
        continue;
      }
      i += 1;
    }
    if !found_essential {
      break;
    }
  }

  // Greedy for remaining
  while !uncovered.is_empty() {
    let best = primes
      .iter()
      .filter(|p| !cover.contains(p))
      .max_by_key(|p| uncovered.iter().filter(|&&m| p.covers(m)).count());
    if let Some(best_prime) = best {
      let bp = best_prime.clone();
      uncovered.retain(|&m| !bp.covers(m));
      cover.push(bp);
    } else {
      break;
    }
  }

  cover
}

/// The variables are given as expressions rather than names because
/// `BooleanFunction[k, n, vars]` accepts any expression per position (a
/// Demonstration typically passes styled labels), not just symbols.
fn implicants_to_expr(implicants: &[Implicant], vars: &[Expr]) -> Expr {
  cover_to_expr(implicants, vars, false)
}

/// The sum of the implicants or, when `negated`, the product of clauses its
/// negation is.
fn cover_to_expr(
  implicants: &[Implicant],
  vars: &[Expr],
  negated: bool,
) -> Expr {
  let (outer, inner) = if negated {
    ("And", "Or")
  } else {
    ("Or", "And")
  };
  if implicants.is_empty() {
    return bool_expr(negated);
  }

  // wolframscript writes the terms in descending order of their literal
  // pattern, reading the variables left to right and ranking a positive
  // literal above a negative one and a variable that does not appear at all
  // below both: `(a && b) || (a && c) || (b && c)`, `(a && b) || (!a && !b)`.
  let mut order: Vec<usize> = (0..vars.len()).collect();
  order.sort_by(|&a, &b| {
    crate::functions::list_helpers_ast::canonical_cmp(&vars[a], &vars[b])
  });
  let rank = |imp: &Implicant| -> Vec<i8> {
    order
      .iter()
      .map(|&i| {
        let bit = 1u64 << i;
        if imp.mask & bit == 0 {
          -1
        } else if imp.value & bit != 0 {
          2
        } else {
          0
        }
      })
      .collect()
  };
  let mut implicants: Vec<&Implicant> = implicants.iter().collect();
  implicants.sort_by_key(|b| std::cmp::Reverse(rank(b)));

  let mut terms: Vec<Expr> = Vec::new();
  for imp in implicants {
    let mut literals: Vec<Expr> = Vec::new();
    for &i in &order {
      let bit = 1u64 << i;
      if imp.mask & bit != 0 {
        let var = vars[i].clone();
        if (imp.value & bit != 0) == negated {
          literals.push(Expr::UnaryOp {
            op: UnaryOperator::Not,
            operand: Box::new(var),
          });
        } else {
          literals.push(var);
        }
      }
    }
    let term = if literals.is_empty() {
      bool_expr(!negated)
    } else if literals.len() == 1 {
      literals.remove(0)
    } else {
      call(inner, literals)
    };
    terms.push(term);
  }

  if terms.len() == 1 {
    terms.remove(0)
  } else {
    call(outer, terms)
  }
}

/// BooleanCountingFunction[spec, vars] — build a Boolean expression
/// (DNF) that is True iff the count of True variables in `vars` matches
/// `spec`. Supported `spec` shapes:
///
///   k                   — at most k (counts {0, 1, …, k})
///   {k}                 — exactly k
///   {kmin, kmax}        — between kmin and kmax inclusive
///   {kmin, kmax, step}  — counts {kmin, kmin+step, …} ≤ kmax
///
/// Wolfram emits a specific (sometimes non-minimal) form for each
/// spec shape. We match wolframscript byte-for-byte for the
/// "exactly k" and "at most k" patterns, where the structure is simple
/// and unambiguous. For other shapes the result is a logically
/// equivalent DNF produced by running the sum-of-minterms through
/// `BooleanMinimize` — it may differ from wolframscript's particular
/// term selection but is guaranteed to be correct.
pub fn boolean_counting_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Ok(unevaluated("BooleanCountingFunction", args));
  }
  // A spec read against a count of variables or an explicit variable list
  // must be well-formed. Whether it is does not depend on how many variables
  // there are (counts past them simply never match), so it is checked
  // against none: a count like `10^20` must not be enumerated.
  let has_width = matches!(&args[1], Expr::Integer(n) if *n >= 0)
    || matches!(&args[1], Expr::List(_));
  if matches!(&args[0], Expr::Identifier(s) if s == "Infinity")
    && matches!(&args[1], Expr::Integer(0..))
  {
    return Ok(Expr::Function {
      body: Box::new(bool_expr(true)),
    });
  }
  if has_width && parse_counting_spec(&args[0], 0).is_none() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BooleanCountingFunction::bspec: ",
      &unevaluated("BooleanCountingFunction", args),
      " is not a valid \
       BooleanCountingFunction specification.",
    ));
    return Ok(unevaluated("BooleanCountingFunction", args));
  }

  // Over a number of variables the counts are written the shortest way.
  if let Expr::Integer(n @ 0..) = &args[1]
    && args.len() == 2
    && let Some(short) = short_counting_spec(&args[0], *n)
  {
    return Ok(match short {
      Expr::Identifier(_) => Expr::Function {
        body: Box::new(short),
      },
      short => {
        unevaluated("BooleanCountingFunction", &[short, args[1].clone()])
      }
    });
  }

  // Any expressions but the truth values may stand for the variables.
  // They are taken in canonical order.
  if let Expr::List(given) = &args[1]
    && let sorted = crate::evaluator::evaluate_function_call_ast(
      "Sort",
      std::slice::from_ref(&args[1]),
    )?
    && let Expr::List(items) = &sorted
    && (given.iter().any(|i| !matches!(i, Expr::Identifier(_)))
      || !crate::evaluator::expr_equal(&args[1], &sorted))
  {
    let names: Vec<String> = (0..items.len())
      .map(|i| format!("woxi$count{i:04}"))
      .collect();
    let mut renamed = args.to_vec();
    renamed[1] = Expr::List(names.iter().map(|n| id_expr(n)).collect());
    let built = boolean_counting_function_ast(&renamed)?;
    if crate::functions::dsolve_tools::mentions_head(
      &built,
      "BooleanCountingFunction",
    ) {
      return Ok(unevaluated("BooleanCountingFunction", args));
    }
    let back = names.iter().zip(items).fold(built, |e, (name, item)| {
      crate::syntax::substitute_variable(&e, name, item)
    });
    return crate::evaluator::evaluate_expr_to_expr(&back);
  }
  // A third argument names the form the expression is written in, exactly as
  // `BooleanConvert` writes it.
  if args.len() == 3 {
    let built = boolean_counting_function_ast(&args[..2])?;
    if matches!(&built, Expr::FunctionCall { name, .. }
      if name == "BooleanCountingFunction")
    {
      return Ok(unevaluated("BooleanCountingFunction", args));
    }
    return boolean_convert_ast(&[built, args[2].clone()]);
  }
  let vars: Vec<String> = match &args[1] {
    Expr::List(items) => {
      let mut out = Vec::with_capacity(items.len());
      for it in items {
        if let Expr::Identifier(s) = it {
          out.push(s.clone());
        } else {
          return Ok(unevaluated("BooleanCountingFunction", args));
        }
      }
      out
    }
    _ => {
      return Ok(unevaluated("BooleanCountingFunction", args));
    }
  };
  let n = vars.len();
  if n == 0 {
    return Ok(unevaluated("BooleanCountingFunction", args));
  }

  let count_set: Vec<usize> = match parse_counting_spec(&args[0], n) {
    Some(cs) => cs,
    None => {
      return Ok(unevaluated("BooleanCountingFunction", args));
    }
  };

  // Trivial extremes.
  if count_set.is_empty() {
    return Ok(bool_expr(false));
  }
  if count_set.len() == n + 1 {
    return Ok(bool_expr(true));
  }

  // A variable list holding literals (`{True, False}`, or the substitution a
  // BooleanTable makes) folds down to a value.
  let fold = |expr: Expr| -> Expr {
    if vars.iter().any(|v| v == "True" || v == "False") {
      crate::evaluator::evaluate_expr_to_expr(&expr).unwrap_or(expr)
    } else {
      expr
    }
  };

  // "Exactly k" — natural sum-of-minterms in lex order over which
  // variables are true.
  if count_set.len() == 1 {
    return Ok(fold(exactly_k_dnf(&vars, count_set[0])));
  }

  // "At most k" — Or over (n-k)-subsets of negated variables.
  // Detected as count_set = {0, 1, …, kmax}.
  if let Some(kmax) = detect_at_most(&count_set)
    && kmax < n
  {
    return Ok(fold(at_most_k_dnf(&vars, kmax)));
  }

  // General case: emit sum-of-minterms and minimize.
  let dnf = minterms_to_dnf(&vars, &count_set);
  boolean_minimize_ast(&[dnf]).map(fold)
}

/// The shortest spec for the counts out of `n` that `spec` names: `True` for
/// all of them, `False` for none, `{k}` for a single one, `k` for those up to
/// `k`, and ranges end with the last count in them.
fn short_counting_spec(spec: &Expr, n: i128) -> Option<Expr> {
  let integer = Expr::Integer;
  let list = |items: Vec<i128>| {
    Expr::List(items.into_iter().map(Expr::Integer).collect())
  };
  // A list of counts stays one.
  if let Expr::List(items) = spec
    && let [Expr::List(_)] = &items[..]
  {
    let counts =
      parse_counting_spec(spec, usize::try_from(n).unwrap_or(usize::MAX))?;
    return Some(match &counts[..] {
      [] => bool_expr(false),
      [k] => list(vec![*k as i128]),
      all if all.len() as i128 == n + 1 => bool_expr(true),
      some => {
        Expr::List(vec![list(some.iter().map(|k| *k as i128).collect())].into())
      }
    });
  }
  parse_counting_spec(spec, 0)?;
  let (low, high, step) = match spec {
    Expr::Integer(k) => (0, *k, 1),
    Expr::List(items) => match &items[..] {
      [Expr::Integer(k)] => (*k, *k, 1),
      [Expr::Integer(a), Expr::Integer(b)] => (*a, *b, 1),
      [Expr::Integer(a), Expr::Integer(b), Expr::Integer(st)] => (*a, *b, *st),
      _ => return None,
    },
    _ => return None,
  };
  let high = high.min(n);
  if low > high {
    return Some(bool_expr(false));
  }
  let last = high - (high - low) % step;
  Some(if last == low && (low > 0 || n > 0) {
    list(vec![low])
  } else if step > 1 {
    list(vec![low, last, step])
  } else if low > 0 {
    list(vec![low, last])
  } else if last == n {
    bool_expr(true)
  } else {
    integer(last)
  })
}

/// The counts of True arguments a `BooleanCountingFunction` spec accepts over
/// `n` variables, for the applied form `BooleanCountingFunction[spec, n][…]`.
pub fn counting_spec_counts(spec: &Expr, n: usize) -> Option<Vec<usize>> {
  parse_counting_spec(spec, n)
}

/// Parse the first argument of `BooleanCountingFunction` into the set of
/// true-counts that should produce True. Returns None for unrecognized
/// shapes; counts outside [0, n] are dropped so out-of-range specs
/// degrade to False gracefully.
fn parse_counting_spec(spec: &Expr, n: usize) -> Option<Vec<usize>> {
  // Counts past `n` never match, so every range is cut at `n` before it is
  // enumerated; the arithmetic stays in i128 so huge bounds cannot wrap.
  let n = n as i128;
  let counts = |lo: i128, hi: i128, step: i128| -> Vec<usize> {
    let hi = hi.min(n);
    if lo > hi {
      return Vec::new();
    }
    (0..=(hi - lo) / step)
      .map(|i| (lo + i * step) as usize)
      .collect()
  };
  match spec {
    // `k_max` — at most k_max true.
    Expr::Integer(k) if *k >= 0 => Some(counts(0, *k, 1)),
    Expr::Identifier(s) if s == "Infinity" => Some(counts(0, n, 1)),
    Expr::List(items) => match items.len() {
      // {k} — exactly k; {{k1, k2, …}} — any of those counts.
      1 => match &items[0] {
        // A count past the number of variables simply never matches.
        Expr::Integer(k) if *k >= 0 => Some(counts(*k, *k, 1)),
        Expr::Integer(_) => None,
        Expr::List(ks) => {
          let mut out = Vec::with_capacity(ks.len());
          for c in ks {
            let Expr::Integer(k) = c else {
              return None;
            };
            if (0..=n).contains(k) {
              out.push(*k as usize);
            }
          }
          out.sort_unstable();
          out.dedup();
          Some(out)
        }
        _ => None,
      },
      // {kmin, kmax} — between kmin and kmax inclusive.
      2 => match (&items[0], &items[1]) {
        (Expr::Integer(a), Expr::Integer(b)) if *a >= 0 && *b >= 0 => {
          Some(counts(*a, *b, 1))
        }
        _ => None,
      },
      // {kmin, kmax, step} — counts {kmin, kmin+step, …} ≤ kmax.
      3 => match (&items[0], &items[1], &items[2]) {
        (Expr::Integer(a), Expr::Integer(b), Expr::Integer(st))
          if *a >= 0 && *b >= 0 && *st >= 1 =>
        {
          Some(counts(*a, *b, *st))
        }
        _ => None,
      },
      _ => None,
    },
    _ => None,
  }
}

/// Detect the "at most k" pattern: count_set == {0, 1, …, kmax}.
fn detect_at_most(count_set: &[usize]) -> Option<usize> {
  if count_set.is_empty() || count_set[0] != 0 {
    return None;
  }
  for (i, &v) in count_set.iter().enumerate() {
    if v != i {
      return None;
    }
  }
  Some(*count_set.last().unwrap())
}

/// "Exactly k" DNF: Or over all k-subsets `S` of `vars` of
/// `AND_{v in S} v && AND_{v not in S} !v`. Subsets are emitted in
/// the lex order returned by `subsets_in_lex_order` (matches Wolfram's
/// output).
fn exactly_k_dnf(vars: &[String], k: usize) -> Expr {
  let n = vars.len();
  if k > n {
    return bool_expr(false);
  }
  let subsets = subsets_in_lex_order(n, k);
  let mut terms: Vec<Expr> = Vec::with_capacity(subsets.len());
  for s in &subsets {
    let mut literals: Vec<Expr> = Vec::with_capacity(n);
    for (i, name) in vars.iter().enumerate() {
      let var = Expr::Identifier(name.clone());
      if s.contains(&i) {
        literals.push(var);
      } else {
        literals.push(Expr::UnaryOp {
          op: UnaryOperator::Not,
          operand: Box::new(var),
        });
      }
    }
    terms.push(if literals.len() == 1 {
      literals.remove(0)
    } else {
      call("And", literals)
    });
  }
  or_of(terms)
}

/// "At most k_max" DNF: Or over (n - k_max)-subsets `S` of `vars` of
/// `AND_{v in S} !v`. Subsets are in lex order.
fn at_most_k_dnf(vars: &[String], kmax: usize) -> Expr {
  let n = vars.len();
  let neg_count = n.saturating_sub(kmax);
  if neg_count == 0 {
    return bool_expr(true);
  }
  let subsets = subsets_in_lex_order(n, neg_count);
  let mut terms: Vec<Expr> = Vec::with_capacity(subsets.len());
  for s in &subsets {
    let mut literals: Vec<Expr> = Vec::with_capacity(s.len());
    for &i in s {
      literals.push(Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand: Box::new(Expr::Identifier(vars[i].clone())),
      });
    }
    terms.push(if literals.len() == 1 {
      literals.remove(0)
    } else {
      call("And", literals)
    });
  }
  or_of(terms)
}

/// Sum-of-minterms DNF for the given count set, in lex order over
/// which variables are true.
fn minterms_to_dnf(vars: &[String], count_set: &[usize]) -> Expr {
  let n = vars.len();
  let mut count_set: Vec<usize> = count_set.to_vec();
  count_set.sort_unstable();
  let mut terms: Vec<Expr> = Vec::new();
  for &k in &count_set {
    let subsets = subsets_in_lex_order(n, k);
    for s in &subsets {
      let mut literals: Vec<Expr> = Vec::with_capacity(n);
      for (i, name) in vars.iter().enumerate() {
        let var = Expr::Identifier(name.clone());
        if s.contains(&i) {
          literals.push(var);
        } else {
          literals.push(Expr::UnaryOp {
            op: UnaryOperator::Not,
            operand: Box::new(var),
          });
        }
      }
      terms.push(if literals.len() == 1 {
        literals.remove(0)
      } else {
        call("And", literals)
      });
    }
  }
  or_of(terms)
}

/// All k-subsets of {0, 1, …, n-1} in lex order. Each subset is a
/// strictly increasing Vec<usize>.
fn subsets_in_lex_order(n: usize, k: usize) -> Vec<Vec<usize>> {
  let mut out = Vec::new();
  if k > n {
    return out;
  }
  let mut cur: Vec<usize> = (0..k).collect();
  if k == 0 {
    out.push(Vec::new());
    return out;
  }
  loop {
    out.push(cur.clone());
    // Find the rightmost index that can be incremented.
    let mut i = k;
    while i > 0 {
      i -= 1;
      if cur[i] < n - (k - i) {
        cur[i] += 1;
        for j in i + 1..k {
          cur[j] = cur[j - 1] + 1;
        }
        break;
      }
      if i == 0 {
        return out;
      }
    }
    // Termination check: when no index could be incremented we've
    // emitted the last subset (n-k, n-k+1, …, n-1).
    if cur[0] > n - k {
      return out;
    }
  }
}

/// Wrap `terms` in an `Or` head, or unwrap if there's only one.
fn or_of(mut terms: Vec<Expr>) -> Expr {
  if terms.is_empty() {
    return bool_expr(false);
  }
  if terms.len() == 1 {
    return terms.remove(0);
  }
  call("Or", terms)
}

/// VectorLess[{v1, v2, ...}] - componentwise strict less-than comparison
/// Returns True if for each consecutive pair, every component is strictly less.
pub fn vector_less_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(vector_compare_ast(args, "VectorLess", false))
}

/// VectorLessEqual[{v1, v2, ...}] - componentwise less-than-or-equal comparison
/// Returns True if for each consecutive pair, every component is less than or equal.
pub fn vector_less_equal_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(vector_compare_ast(args, "VectorLessEqual", true))
}

fn vector_compare_ast(args: &[Expr], name: &str, allow_equal: bool) -> Expr {
  // VectorLess/VectorLessEqual takes exactly 1 argument: a list of vectors/scalars
  if args.len() != 1 {
    return unevaluated(name, args);
  }

  let Expr::List(items) = &args[0] else {
    return unevaluated(name, args);
  };

  if items.len() < 2 {
    return unevaluated(name, args);
  }

  // Check if items are vectors (lists) or scalars
  for i in 0..items.len() - 1 {
    let a = &items[i];
    let b = &items[i + 1];

    if let (Expr::List(args_a), Expr::List(args_b)) = (a, b) {
      // Mismatched lengths → False
      if args_a.len() != args_b.len() {
        return bool_expr(false);
      }
      // Empty vectors → True (vacuously), continue to next pair
      for (ea, eb) in args_a.iter().zip(args_b.iter()) {
        let Some(na) = expr_to_num(ea) else {
          return unevaluated(name, args);
        };
        let Some(nb) = expr_to_num(eb) else {
          return unevaluated(name, args);
        };
        if allow_equal {
          if na > nb {
            return bool_expr(false);
          }
        } else if na >= nb {
          return bool_expr(false);
        }
      }
    } else {
      let Some(na) = expr_to_num(a) else {
        return unevaluated(name, args);
      };
      let Some(nb) = expr_to_num(b) else {
        return unevaluated(name, args);
      };
      if allow_equal {
        if na > nb {
          return bool_expr(false);
        }
      } else if na >= nb {
        return bool_expr(false);
      }
    }
  }

  bool_expr(true)
}

// ---------------------------------------------------------------------------
// BooleanVariables / SatisfiableQ / SatisfiabilityCount
// (SatisfiabilityInstances is not implemented: wolframscript's instance
// ordering and free-variable assignments follow its internal BDD structure,
// which is expression-dependent and not reproducible black-box.)

/// Collect the Boolean variables of `expr` as expressions: anything that is
/// not a logical connective, True/False, or a list counts as a variable —
/// including opaque subexpressions like f[b] (matching wolframscript).
fn collect_boolean_variable_exprs(expr: &Expr, out: &mut Vec<Expr>) {
  let push = |e: &Expr, out: &mut Vec<Expr>| {
    if !out
      .iter()
      .any(|v| crate::evaluator::pattern_matching::expr_equal(v, e))
    {
      out.push(e.clone());
    }
  };
  match expr {
    Expr::Identifier(name) if name == "True" || name == "False" => {}
    Expr::Identifier(_) => push(expr, out),
    // A call with a wrong number of arguments stands for itself.
    Expr::FunctionCall { name, args }
      if name == "Not" && args.len() != 1
        || name == "Implies" && args.len() != 2 =>
    {
      push(expr, out);
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "And"
          | "Or"
          | "Not"
          | "Xor"
          | "Xnor"
          | "Nand"
          | "Nor"
          | "Implies"
          | "Equivalent"
          | "Majority"
      ) =>
    {
      for arg in args {
        collect_boolean_variable_exprs(arg, out);
      }
    }
    Expr::List(items) => {
      for item in items {
        collect_boolean_variable_exprs(item, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::And | BinaryOperator::Or,
      left,
      right,
    } => {
      collect_boolean_variable_exprs(left, out);
      collect_boolean_variable_exprs(right, out);
    }
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => {
      collect_boolean_variable_exprs(operand, out);
    }
    _ => push(expr, out),
  }
}

/// A Boolean expression over numbered variables, for truth tables that
/// would otherwise substitute and evaluate the whole expression once per
/// assignment (2^n evaluations of a large DNF).
enum BoolNode {
  Const(bool),
  Var(usize),
  Not(Box<BoolNode>),
  And(Vec<BoolNode>),
  Or(Vec<BoolNode>),
  Xor(Vec<BoolNode>),
  Nand(Vec<BoolNode>),
  Nor(Vec<BoolNode>),
  Implies(Box<BoolNode>, Box<BoolNode>),
  Equivalent(Vec<BoolNode>),
}

impl BoolNode {
  /// `None` when `expr` holds anything but the plain connectives over
  /// `vars`, which the caller then evaluates the general way.
  fn compile(expr: &Expr, vars: &[Expr]) -> Option<BoolNode> {
    if let Some(i) = vars
      .iter()
      .position(|v| crate::evaluator::pattern_matching::expr_equal(v, expr))
    {
      return Some(BoolNode::Var(i));
    }
    let all = |args: &[Expr]| -> Option<Vec<BoolNode>> {
      args.iter().map(|a| BoolNode::compile(a, vars)).collect()
    };
    Some(match expr {
      Expr::Identifier(s) if s == "True" => BoolNode::Const(true),
      Expr::Identifier(s) if s == "False" => BoolNode::Const(false),
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        operand,
      } => BoolNode::Not(Box::new(BoolNode::compile(operand, vars)?)),
      Expr::BinaryOp {
        op: BinaryOperator::And,
        left,
        right,
      } => BoolNode::And(all(&[(**left).clone(), (**right).clone()])?),
      Expr::BinaryOp {
        op: BinaryOperator::Or,
        left,
        right,
      } => BoolNode::Or(all(&[(**left).clone(), (**right).clone()])?),
      // Between truth values, `a == b` is `Equivalent[a, b]` and `a != b`
      // is `Xor[a, b]`.
      Expr::Comparison {
        operands,
        operators,
      } if operators.iter().all(|op| *op == ComparisonOp::Equal) => {
        BoolNode::Equivalent(all(operands)?)
      }
      Expr::Comparison {
        operands,
        operators,
      } if operands.len() == 2 && operators[0] == ComparisonOp::NotEqual => {
        BoolNode::Xor(all(operands)?)
      }
      Expr::FunctionCall { name, args } => match name.as_str() {
        "Not" if args.len() == 1 => {
          BoolNode::Not(Box::new(BoolNode::compile(&args[0], vars)?))
        }
        "And" => BoolNode::And(all(args)?),
        "Or" => BoolNode::Or(all(args)?),
        "Xor" => BoolNode::Xor(all(args)?),
        "Nand" => BoolNode::Nand(all(args)?),
        "Nor" => BoolNode::Nor(all(args)?),
        "Equivalent" => BoolNode::Equivalent(all(args)?),
        "Implies" if args.len() == 2 => BoolNode::Implies(
          Box::new(BoolNode::compile(&args[0], vars)?),
          Box::new(BoolNode::compile(&args[1], vars)?),
        ),
        _ => return None,
      },
      _ => return None,
    })
  }

  fn eval(&self, values: &dyn Fn(usize) -> bool) -> bool {
    match self {
      BoolNode::Const(b) => *b,
      BoolNode::Var(i) => values(*i),
      BoolNode::Not(a) => !a.eval(values),
      BoolNode::And(xs) => xs.iter().all(|x| x.eval(values)),
      BoolNode::Or(xs) => xs.iter().any(|x| x.eval(values)),
      BoolNode::Xor(xs) => {
        xs.iter().filter(|x| x.eval(values)).count() % 2 == 1
      }
      BoolNode::Nand(xs) => !xs.iter().all(|x| x.eval(values)),
      BoolNode::Nor(xs) => !xs.iter().any(|x| x.eval(values)),
      BoolNode::Implies(a, b) => !a.eval(values) || b.eval(values),
      BoolNode::Equivalent(xs) => {
        let mut it = xs.iter().map(|x| x.eval(values));
        match it.next() {
          Some(first) => it.all(|v| v == first),
          None => true,
        }
      }
    }
  }
}

/// The truth value of `expr` when `vars[i]` is `values(i)`: natively for
/// the plain connectives, otherwise by substituting and evaluating. `None`
/// when the result is not True or False.
fn boolean_value_under(
  expr: &Expr,
  compiled: Option<&BoolNode>,
  vars: &[Expr],
  values: &dyn Fn(usize) -> bool,
) -> Result<Option<bool>, InterpreterError> {
  if let Some(node) = compiled {
    return Ok(Some(node.eval(values)));
  }
  let values: Vec<Expr> =
    (0..vars.len()).map(|i| bool_expr(values(i))).collect();
  let substituted = substitute_boolean_vars(expr, vars, &values);
  Ok(match &evaluate_expr_to_expr(&substituted)? {
    Expr::Identifier(s) if s == "True" => Some(true),
    Expr::Identifier(s) if s == "False" => Some(false),
    _ => None,
  })
}

/// The variables of a Boolean expression in canonical order, the way
/// `BooleanVariables` lists them: every maximal subexpression that is not a
/// connective (a symbol, a string, `x > 0`, …).
fn boolean_variable_list(expr: &Expr) -> Vec<Expr> {
  let mut vars = Vec::new();
  collect_boolean_variable_exprs(expr, &mut vars);
  crate::functions::list_helpers_ast::stable_sort_by(&mut vars, |a, b| {
    (-crate::functions::list_helpers_ast::compare_exprs(a, b)).cmp(&0)
  });
  vars
}

/// `expr` with all `vars` replaced by their `values` at once. (One may be
/// part of another, as `a` of `Not[a, b]`.)
fn substitute_boolean_vars(
  expr: &Expr,
  vars: &[Expr],
  values: &[Expr],
) -> Expr {
  if let Some(i) = vars
    .iter()
    .position(|v| crate::evaluator::pattern_matching::expr_equal(expr, v))
  {
    return values[i].clone();
  }
  match expr {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| substitute_boolean_vars(a, vars, values))
        .collect::<Vec<_>>()
        .into(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      substitute_boolean_vars(left, vars, values),
      substitute_boolean_vars(right, vars, values),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(substitute_boolean_vars(operand, vars, values)),
    },
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|i| substitute_boolean_vars(i, vars, values))
        .collect::<Vec<_>>()
        .into(),
    ),
    _ => expr.clone(),
  }
}

/// BooleanVariables[expr] - the Boolean variables, canonically sorted.
pub fn boolean_variables_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("BooleanVariables", args));
  }
  Ok(Expr::List(boolean_variable_list(&args[0]).into()))
}

/// Resolve the variable list for the 1- or 2-argument satisfiability forms.
fn satisfiability_vars(args: &[Expr]) -> std::vec::Vec<Expr> {
  // (An empty list names none; the formula's own ones count then.)
  if args.len() >= 2 && !matches!(&args[1], Expr::List(vars) if vars.is_empty())
  {
    match &args[1] {
      Expr::List(items) => items.iter().cloned().collect(),
      single => vec![single.clone()],
    }
  } else {
    boolean_variable_list(&args[0])
  }
}

/// Enumerate assignments (all-True first, descending) and classify each
/// evaluation as True / False / non-Boolean. Returns (true_count, first
/// non-Boolean assignment if any).
fn count_satisfying(
  expr: &Expr,
  vars: &[Expr],
) -> Result<(u64, Option<Vec<bool>>), InterpreterError> {
  let n = vars.len();
  let mut count = 0u64;
  for idx in 0..(1u64 << n) {
    let assignment: Vec<bool> =
      (0..n).map(|j| (idx >> (n - 1 - j)) & 1 == 0).collect();
    let values: Vec<Expr> = assignment.iter().map(|&b| bool_expr(b)).collect();
    let substituted = substitute_boolean_vars(expr, vars, &values);
    let result = evaluate_expr_to_expr(&substituted)?;
    match &result {
      Expr::Identifier(s) if s == "True" => count += 1,
      Expr::Identifier(s) if s == "False" => {}
      _ => return Ok((count, Some(assignment))),
    }
  }
  Ok((count, None))
}

/// SatisfiableQ[expr] / SatisfiableQ[expr, vars]
pub fn satisfiable_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("SatisfiableQ", args);
  let vars = satisfiability_vars(args);
  if vars.len() > 24 {
    return Ok(unevaluated());
  }
  // Short-circuiting variant of count_satisfying: stop at the first True.
  let n = vars.len();
  for idx in 0..(1u64 << n) {
    let assignment: Vec<bool> =
      (0..n).map(|j| (idx >> (n - 1 - j)) & 1 == 0).collect();
    let values: Vec<Expr> = assignment.iter().map(|&b| bool_expr(b)).collect();
    let substituted = substitute_boolean_vars(&args[0], &vars, &values);
    let result = evaluate_expr_to_expr(&substituted)?;
    match &result {
      Expr::Identifier(s) if s == "True" => {
        return Ok(bool_expr(true));
      }
      Expr::Identifier(s) if s == "False" => {}
      _ => {
        let shown = Expr::List(
          assignment
            .iter()
            .map(|&b| bool_expr(b))
            .collect::<Vec<_>>()
            .into(),
        );
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "SatisfiableQ::boolv: ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[0]),
          crate::syntax::MessagePiece::Text(
            " is not Boolean valued at ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&shown),
          crate::syntax::MessagePiece::Text(".".to_string()),
        ]));
        return Ok(unevaluated());
      }
    }
  }
  Ok(bool_expr(false))
}

/// The satisfying assignments of `expr` over `vars`, at most `limit` of
/// them, in the order `SatisfiabilityInstances` lists them. `Ok(None)` when
/// there are too many variables to tabulate, and `Some(Err(a))` when
/// `expr` is not Boolean valued at the assignment `a` (the first such one,
/// counting from all-True).
///
/// The order follows the reduced ordered BDD of the function with the
/// variables in the given order: its paths to True, walked then-branch
/// first, are visited round-robin — the first assignment of every path,
/// then the second of every path that has one, and so on. A path fixes the
/// variables it branches on; the ones it skips are free and count through
/// their values True-first, the first free variable changing fastest. So
/// `p || q || r` gives `{T,T,T}, {F,T,T}, {F,F,T}, {T,F,T}, {F,T,F}, …`.
///
/// wolframscript answers a request for a single instance with a different
/// solver, whose choice among several solutions is not reproduced here.
pub fn satisfying_assignments(
  expr: &Expr,
  vars: &[Expr],
  limit: usize,
) -> Result<Option<Result<Vec<Vec<bool>>, Vec<bool>>>, InterpreterError> {
  let n = vars.len();
  if n > 20 {
    return Ok(None);
  }
  // Indexed by the assignment read as a binary number, the first variable
  // most significant and True as 1 — the layout of `bdd_encoding`.
  let compiled = BoolNode::compile(expr, vars);
  let size = 1usize << n;
  let mut table = vec![false; size];
  for idx in (0..size).rev() {
    let values = |i: usize| (idx >> (n - 1 - i)) & 1 == 1;
    if let Some(b) =
      boolean_value_under(expr, compiled.as_ref(), vars, &values)?
    {
      table[idx] = b;
    } else {
      // The instances wanted may come before the first undecided one.
      let found: Vec<Vec<bool>> = (idx + 1..size)
        .rev()
        .filter(|&i| table[i])
        .take(limit)
        .map(|i| (0..n).map(|k| (i >> (n - 1 - k)) & 1 == 1).collect())
        .collect();
      return Ok(Some(if found.len() == limit {
        Ok(found)
      } else {
        Err((0..n).map(values).collect())
      }));
    }
  }

  // The BDD paths to True: `Some(b)` for a variable the path branches on,
  // `None` for one it skips.
  fn paths(
    table: &[bool],
    prefix: &mut Vec<Option<bool>>,
    out: &mut Vec<Vec<Option<bool>>>,
  ) {
    if !table.contains(&true) {
      return;
    }
    if table.len() == 1 {
      out.push(prefix.clone());
      return;
    }
    let (low, high) = table.split_at(table.len() / 2);
    if low == high {
      prefix.push(None);
      paths(low, prefix, out);
    } else {
      prefix.push(Some(true));
      paths(high, prefix, out);
      prefix.pop();
      prefix.push(Some(false));
      paths(low, prefix, out);
    }
    prefix.pop();
  }
  let mut found = Vec::new();
  paths(&table, &mut Vec::with_capacity(n), &mut found);

  let mut instances = Vec::new();
  let mut round = 0u64;
  while instances.len() < limit {
    let mut any = false;
    for path in &found {
      let free = path.iter().filter(|v| v.is_none()).count();
      if round >= 1u64 << free {
        continue;
      }
      any = true;
      let mut j = 0;
      instances.push(
        path
          .iter()
          .map(|v| {
            v.unwrap_or_else(|| {
              j += 1;
              (round >> (j - 1)) & 1 == 0
            })
          })
          .collect(),
      );
      if instances.len() == limit {
        break;
      }
    }
    if !any {
      break;
    }
    round += 1;
  }
  Ok(Some(Ok(instances)))
}

/// Whether `expr` is built from the plain connectives over `vars` alone.
pub fn is_connective_formula(expr: &Expr, vars: &[Expr]) -> bool {
  BoolNode::compile(expr, vars).is_some()
}

/// SatisfiabilityInstances[expr, vars] / SatisfiabilityInstances[expr, vars, n]
pub fn satisfiability_instances_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("SatisfiabilityInstances", args);
  // SatisfiabilityInstances[f]: f is a pure Boolean function, solved over
  // as many variables as it takes.
  if let [f] = args {
    let arity = match f {
      Expr::Function { body } => {
        crate::evaluator::function_application::max_slot_index(body)
      }
      Expr::NamedFunction { params, .. } => params.len(),
      _ => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "SatisfiabilityInstances::bfun: ",
          f,
          " is not a Boolean-valued pure function.",
        ));
        return Ok(unevaluated());
      }
    };
    let vars: Vec<Expr> = (1..=arity)
      .map(|k| Expr::Identifier(format!("SatisfiabilityInstances`v{k}")))
      .collect();
    let body = evaluate_expr_to_expr(&Expr::CurriedCall {
      func: Box::new(f.clone()),
      args: vars.clone(),
    })?;
    let result =
      satisfiability_instances_ast(&[body, Expr::List(vars.into())])?;
    if matches!(&result, Expr::FunctionCall { name, .. } if name == "SatisfiabilityInstances")
    {
      return Ok(unevaluated());
    }
    return Ok(result);
  }
  if args.len() < 2 || args.len() > 3 {
    return Ok(unevaluated());
  }
  let limit = match args.get(2) {
    None => 1,
    Some(Expr::Integer(k)) if *k >= 1 && i64::try_from(*k).is_ok() => {
      *k as usize
    }
    Some(Expr::Identifier(s)) if s == "All" => usize::MAX,
    Some(_) => {
      crate::emit_message(
        "SatisfiabilityInstances::intpm: Positive machine-sized integer \
         expected at position 3 in SatisfiabilityInstances.",
      );
      return Ok(unevaluated());
    }
  };
  let vars = satisfiability_vars(args);
  match satisfying_assignments(&args[0], &vars, limit)? {
    None => Ok(unevaluated()),
    Some(Ok(instances)) => Ok(Expr::List(
      instances
        .into_iter()
        .map(|a| Expr::List(a.into_iter().map(bool_expr).collect()))
        .collect(),
    )),
    Some(Err(assignment)) => {
      let shown = Expr::List(assignment.into_iter().map(bool_expr).collect());
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "SatisfiabilityInstances::boolv: ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[0]),
        crate::syntax::MessagePiece::Text(
          " is not Boolean valued at ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&shown),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
      Ok(unevaluated())
    }
  }
}

/// SatisfiabilityCount[expr] / SatisfiabilityCount[expr, vars]
pub fn satisfiability_count_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("SatisfiabilityCount", args);
  let vars = satisfiability_vars(args);
  if vars.len() > 24 {
    return Ok(unevaluated());
  }
  match count_satisfying(&args[0], &vars)? {
    (count, None) => Ok(Expr::Integer(count as i128)),
    // Non-Boolean evaluation: stay unevaluated (wolframscript is silent
    // here, unlike SatisfiableQ's boolv message)
    (_, Some(_)) => Ok(unevaluated()),
  }
}

/// Majority[b1, b2, ...] - True when more than half the arguments are True.
/// Symbolic arguments simplify by canceling True/False pairs and deciding
/// early when the outcome no longer depends on the unknowns (matching
/// wolframscript: Majority[True, False, x] -> x, Majority[a, b] -> a && b).
pub fn majority_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let n = args.len();
  let trues = args
    .iter()
    .filter(|a| matches!(a, Expr::Identifier(s) if s == "True"))
    .count();
  let falses = args
    .iter()
    .filter(|a| matches!(a, Expr::Identifier(s) if s == "False"))
    .count();
  let unknowns = n - trues - falses;
  // Decided regardless of the unknowns
  if 2 * trues > n {
    return Ok(bool_expr(true));
  }
  if 2 * (trues + unknowns) <= n {
    return Ok(bool_expr(false));
  }
  // Cancel one True/False pair and re-evaluate
  if trues >= 1 && falses >= 1 {
    let mut rest: Vec<Expr> = args.to_vec();
    let ti = rest
      .iter()
      .position(|a| matches!(a, Expr::Identifier(s) if s == "True"))
      .unwrap();
    rest.remove(ti);
    let fi = rest
      .iter()
      .position(|a| matches!(a, Expr::Identifier(s) if s == "False"))
      .unwrap();
    rest.remove(fi);
    return majority_ast(&rest);
  }
  // Purely symbolic simplifications
  if n == 1 {
    return Ok(args[0].clone());
  }
  if n == 2 && unknowns == 2 {
    return evaluate_expr_to_expr(&unevaluated("And", args));
  }
  // Majority is Orderless: canonically sort the remaining arguments
  let mut sorted = args.to_vec();
  crate::functions::list_helpers_ast::stable_sort_by(&mut sorted, |a, b| {
    (-crate::functions::list_helpers_ast::compare_exprs(a, b)).cmp(&0)
  });
  Ok(call("Majority", sorted))
}

/// The arguments of `BooleanMinterms` or `BooleanMaxterms` with a single
/// index as a list of one, and rows of 0 and 1 as rows of truth values.
fn listed_terms(args: &[Expr]) -> Vec<Expr> {
  let mut out = args.to_vec();
  let count = match args.get(1) {
    Some(Expr::Integer(n)) => *n,
    Some(Expr::List(vars)) => vars.len() as i128,
    _ => return out,
  };
  match &args[0] {
    // Rows next to numbers of terms: all as rows.
    Expr::List(items)
      if (1..=32).contains(&count)
        && items.iter().any(|i| matches!(i, Expr::Integer(0..)))
        && items.iter().any(|i| matches!(i, Expr::List(_)))
        && items.iter().all(|i| {
          match i {
          Expr::Integer(0..) => true,
          Expr::List(cells) => {
            cells.len() as i128 == count
              && cells.iter().all(|c| {
                matches!(c, Expr::Identifier(s) if s == "True" || s == "False")
              })
          }
          _ => false,
        }
        }) =>
    {
      let row = |i: &Expr| match i {
        Expr::Integer(k) => Expr::List(
          (0..count)
            .rev()
            .map(|bit| bool_expr(k >> bit & 1 == 1))
            .collect(),
        ),
        other => other.clone(),
      };
      out[0] = Expr::List(items.iter().map(row).collect());
    }
    Expr::Integer(k) if (1..=32).contains(&count) => {
      let index = k.rem_euclid(1i128 << count);
      out[0] = Expr::List(vec![Expr::Integer(index)].into());
    }
    Expr::List(rows)
      if !rows.is_empty()
        && rows.iter().all(|row| {
          matches!(row, Expr::List(cells) if !cells.is_empty()
            && cells.iter().all(|c| matches!(c, Expr::Integer(_))))
        }) =>
    {
      let row = |r: &Expr| match r {
        Expr::List(cells) => Expr::List(
          cells
            .iter()
            .map(|c| bool_expr(matches!(c, Expr::Integer(n) if n % 2 != 0)))
            .collect::<Vec<_>>()
            .into(),
        ),
        other => other.clone(),
      };
      out[0] = Expr::List(rows.iter().map(row).collect::<Vec<_>>().into());
    }
    _ => {}
  }
  out
}

/// `BooleanMinterms[{{b1, b2, …}, …}]` and `BooleanMaxterms[…]`: the function
/// of as many unnamed variables as the rows have entries. (Of a number only
/// matters whether it is odd.)
pub fn boolean_rows_object(
  head: &str,
  rows: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::List(rows) = rows else { return None };
  if rows.is_empty() {
    return Some(Ok(Expr::Function {
      body: Box::new(bool_expr(head != "BooleanMinterms")),
    }));
  }
  let mut width = None;
  let mut indices = Vec::new();
  for row in rows {
    let Expr::List(row) = row else { return None };
    if row.is_empty()
      || row.len() > 24
      || *width.get_or_insert(row.len()) != row.len()
    {
      return None;
    }
    let mut index = 0i128;
    for entry in row {
      let bit = match entry {
        Expr::Integer(n) => n.rem_euclid(2),
        Expr::Identifier(t) if t == "True" => 1,
        Expr::Identifier(t) if t == "False" => 0,
        _ => return None,
      };
      index = 2 * index + bit;
    }
    indices.push(Expr::Integer(index));
  }
  boolean_terms_object(
    head,
    &[Expr::List(indices.into()), Expr::Integer(width? as i128)],
    head == "BooleanMinterms",
  )
}

/// Terms in variables of which some are truth values (`0`, `1`, `True` and
/// `False`): those take their place in the terms of the others. `None` if all
/// of them are variables.
fn terms_with_constant_variables(
  args: &[Expr],
  terms: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Option<Result<Expr, InterpreterError>> {
  let [spec, Expr::List(vars)] = args else {
    return None;
  };
  let truth = |e: &Expr| match e {
    Expr::Integer(n @ 0..=1) => Some(*n == 1),
    Expr::Identifier(s) if s == "True" || s == "False" => Some(s == "True"),
    _ => None,
  };
  if !vars.iter().any(|v| truth(v).is_some()) {
    return None;
  }
  let name = |i: usize| format!("$Term{i}$");
  let named: Expr = Expr::List(
    vars
      .iter()
      .enumerate()
      .map(|(i, v)| truth(v).map_or_else(|| v.clone(), |_| id_expr(&name(i))))
      .collect(),
  );
  let written = match terms(&[spec.clone(), named]) {
    Ok(written) => written,
    error => return Some(error),
  };
  let value =
    vars
      .iter()
      .enumerate()
      .fold(written, |e, (i, v)| match truth(v) {
        Some(b) => {
          crate::syntax::substitute_variable(&e, &name(i), &bool_expr(b))
        }
        None => e,
      });
  Some(evaluate_expr_to_expr(&value))
}

/// `BooleanMinterms[spec, n]` / `BooleanMaxterms[spec, n]` — the same
/// function as the variable-list form, but of an unnamed `n` variables, so
/// wolframscript hands back the opaque `BooleanFunction["BDD" -> …]`
/// object. Only integer term indices are accepted here (a True/False row
/// spec needs the variable list to position it), and an empty spec gives
/// the constant pure function `False &` for minterms, `True &` for
/// maxterms. Everything else emits ::bspec.
fn boolean_terms_object(
  head: &str,
  args: &[Expr],
  minterms: bool,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::Integer(n) = &args[1] else {
    return None;
  };
  let bspec = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::bspec: "),
      &unevaluated(head, args),
      &format!(" is not a valid {head} specification."),
    ));
    Ok(unevaluated(head, args))
  };
  if *n < 1 || *n > 24 {
    return Some(bspec());
  }
  let n = *n as usize;
  let Expr::List(spec_items) = &args[0] else {
    return Some(bspec());
  };
  if spec_items.is_empty() {
    return Some(Ok(Expr::Function {
      body: Box::new(bool_expr(!minterms)),
    }));
  }
  if !spec_items
    .iter()
    .all(|i| matches!(i, Expr::Integer(v) if *v >= 0))
  {
    return Some(bspec());
  }
  // A minterm index is the assignment read with the first variable most
  // significant; it is the one row where the term is True. A maxterm index
  // names the clause instead, which is False on the complementary row.
  let mut table = vec![!minterms; 1usize << n];
  for i in spec_items {
    let Expr::Integer(v) = i else { unreachable!() };
    let index = (*v as usize) % (1usize << n);
    table[if minterms {
      index
    } else {
      !index & ((1 << n) - 1)
    }] = minterms;
  }
  Some(Ok(bdd_object(&table, n)))
}

/// BooleanMinterms[spec, {v1, ...}] — the disjunction of minterms given
/// either as True/False rows (positionally over the variables; short rows
/// cover a prefix) or as minterm indices (taken mod 2^n). Terms are
/// deduplicated and ordered by descending minterm index; the empty
/// specification gives False. Boolean expressions and other malformed
/// specifications emit ::bspec.
pub fn boolean_minterms_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(result) =
    terms_with_constant_variables(args, boolean_minterms_ast)
  {
    return result;
  }
  let args = &listed_terms(args)[..];
  if let Some(object) = boolean_terms_object("BooleanMinterms", args, true) {
    return object;
  }
  let unevaluated = || unevaluated("BooleanMinterms", args);
  let bspec = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BooleanMinterms::bspec: ",
      &unevaluated(),
      " is not a valid BooleanMinterms specification.",
    ));
  };
  let vars = match &args[1] {
    Expr::List(v) if !v.is_empty() => v,
    _ => {
      bspec();
      return Ok(unevaluated());
    }
  };
  let nvars = vars.len();
  if nvars > 32 {
    return Ok(unevaluated());
  }
  // Each minterm becomes a bit row over a prefix of the variables
  let mut rows: Vec<Vec<bool>> = Vec::new();
  let Expr::List(spec_items) = &args[0] else {
    bspec();
    return Ok(unevaluated());
  };
  // (A negative number counts from the last minterm.)
  let all_ints = spec_items.iter().all(|i| matches!(i, Expr::Integer(_)));
  let all_rows = spec_items.iter().all(|i| {
    matches!(i, Expr::List(cells) if cells.iter().all(
      |c| matches!(c, Expr::Identifier(s) if s == "True" || s == "False")
    ))
  });
  if all_ints && !spec_items.is_empty() {
    for i in spec_items {
      let Expr::Integer(v) = i else { unreachable!() };
      let idx = v.rem_euclid(1i128 << nvars);
      rows.push(
        (0..nvars)
          .map(|b| (idx >> (nvars - 1 - b)) & 1 == 1)
          .collect(),
      );
    }
  } else if all_rows {
    // Rows must share one length (at most the variable count)
    let mut row_len: Option<usize> = None;
    for i in spec_items {
      let Expr::List(cells) = i else { unreachable!() };
      if cells.len() > nvars
        || *row_len.get_or_insert(cells.len()) != cells.len()
      {
        bspec();
        return Ok(unevaluated());
      }
      rows.push(
        cells
          .iter()
          .map(|c| matches!(c, Expr::Identifier(s) if s == "True"))
          .collect(),
      );
    }
  } else if spec_items.is_empty() {
    return Ok(bool_expr(false));
  } else {
    bspec();
    return Ok(unevaluated());
  }

  // Deduplicate and order by descending minterm index (rows left-aligned)
  let sort_key = |row: &Vec<bool>| -> u64 {
    let mut k = 0u64;
    for b in 0..nvars {
      k <<= 1;
      if *row.get(b).unwrap_or(&false) {
        k |= 1;
      }
    }
    k
  };
  rows.sort_by_key(|r| std::cmp::Reverse(sort_key(r)));
  rows.dedup();

  // A specification covering every minterm simplifies to True
  let covered: u64 = rows.iter().map(|r| 1u64 << (nvars - r.len())).sum();
  if covered >= (1u64 << nvars) {
    return Ok(bool_expr(true));
  }

  let Some(table) = table_of_rows(&rows, nvars) else {
    return Ok(cover_to_expr(&implicants_of_rows(&rows, true), vars, false));
  };
  Ok(truth_table_to_expr(&table, vars))
}

/// The truth table that holds for the assignments beginning with one of the
/// rows, unless there are too many variables to write it out.
fn table_of_rows(rows: &[Vec<bool>], nvars: usize) -> Option<Vec<bool>> {
  if nvars > 16 {
    return None;
  }
  let mut table = vec![false; 1 << nvars];
  for row in rows {
    let prefix = row.iter().fold(0usize, |k, b| k << 1 | *b as usize);
    let free = nvars - row.len();
    table[prefix << free..(prefix + 1) << free].fill(true);
  }
  Some(table)
}

/// The rows as terms, a variable being positive where its cell is `positive`.
fn implicants_of_rows(rows: &[Vec<bool>], positive: bool) -> Vec<Implicant> {
  rows
    .iter()
    .map(|row| Implicant {
      mask: (1u64 << row.len()) - 1,
      value: row
        .iter()
        .enumerate()
        .map(|(i, b)| u64::from(*b == positive) << i)
        .sum(),
    })
    .collect()
}

/// UnateQ[bf] / UnateQ[bf, {vars}] — True when the Boolean function is
/// positive unate (monotone increasing) in every listed variable (all of
/// its Boolean variables by default). Checked over the full truth table:
/// a violation is any assignment pair, differing only in the tested
/// variable, with f(var=False) True but f(var=True) False. Expressions
/// whose Boolean-variable set is empty (or opaque non-Boolean atoms) are
/// vacuously True, like wolframscript.
pub fn unate_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("UnateQ", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }
  let eval = crate::evaluator::evaluate_expr_to_expr;
  let vars = match eval(&call1("BooleanVariables", args[0].clone()))? {
    Expr::List(ref v) => v.to_vec(),
    _ => return unevaluated(),
  };
  if vars.is_empty() {
    return Ok(bool_expr(true));
  }
  let n = vars.len();
  if n > 16 {
    return unevaluated();
  }
  // Which variable positions to test for positive unateness.
  let key = |e: &Expr| expr_to_string(e);
  let checked: Vec<usize> = match args.get(1) {
    None => (0..n).collect(),
    Some(Expr::List(sel)) => sel
      .iter()
      .filter_map(|s| vars.iter().position(|v| key(v) == key(s)))
      .collect(),
    // A single variable; anything that is none of the function's variables
    // selects nothing to test (`UnateQ[Xor[x, y], 0]` is True).
    Some(single) => vars
      .iter()
      .position(|v| key(v) == key(single))
      .into_iter()
      .collect(),
  };

  // Direct truth table via ReplaceAll so opaque variables (like `x + y`,
  // which BooleanVariables reports as one atom) substitute fine too.
  // Index bit 0 = True for that variable, first variable outermost.
  let mut table: Vec<Expr> = Vec::with_capacity(1 << n);
  for idx in 0..(1usize << n) {
    let rules: Vec<Expr> = vars
      .iter()
      .enumerate()
      .map(|(vi, v)| {
        rule_expr(v.clone(), bool_expr(idx & (1usize << (n - 1 - vi)) == 0))
      })
      .collect();
    table.push(eval(&call(
      "ReplaceAll",
      vec![args[0].clone(), Expr::List(rules.into())],
    ))?);
  }
  let is_true = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "True");
  let is_false = |e: &Expr| matches!(e, Expr::Identifier(s) if s == "False");
  // BooleanTable orders assignments with True first, the first variable
  // outermost: bit 0 in the index means True for that variable.
  for &vi in &checked {
    let bit = 1usize << (n - 1 - vi);
    for idx_true in 0..(1usize << n) {
      if idx_true & bit != 0 {
        continue; // this index has the tested variable False
      }
      let idx_false = idx_true | bit;
      if is_true(&table[idx_false]) && is_false(&table[idx_true]) {
        return Ok(bool_expr(false));
      }
    }
  }
  Ok(bool_expr(true))
}

/// BooleanMaxterms[spec, {vars}] — the conjunction of maxterms given as
/// True/False rows or indices. The dual of BooleanMinterms: literals keep
/// the same polarity (plain where True / bit 1, negated where False),
/// each maxterm is an Or, the terms conjoin in ascending index order, an
/// empty specification is True, and covering every index collapses to
/// False.
pub fn boolean_maxterms_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(result) =
    terms_with_constant_variables(args, boolean_maxterms_ast)
  {
    return result;
  }
  let args = &listed_terms(args)[..];
  let unevaluated = || unevaluated("BooleanMaxterms", args);
  if args.len() != 2 {
    return Ok(unevaluated());
  }
  if let Some(object) = boolean_terms_object("BooleanMaxterms", args, false) {
    return object;
  }
  let bspec = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BooleanMaxterms::bspec: ",
      &unevaluated(),
      " is not a valid BooleanMaxterms specification.",
    ));
  };
  let vars = match &args[1] {
    Expr::List(v) if !v.is_empty() => v,
    _ => {
      bspec();
      return Ok(unevaluated());
    }
  };
  let nvars = vars.len();
  if nvars > 32 {
    return Ok(unevaluated());
  }
  let mut rows: Vec<Vec<bool>> = Vec::new();
  let Expr::List(spec_items) = &args[0] else {
    bspec();
    return Ok(unevaluated());
  };
  let all_ints = spec_items.iter().all(|i| matches!(i, Expr::Integer(_)));
  let all_rows = spec_items.iter().all(|i| {
    matches!(i, Expr::List(cells) if cells.iter().all(
      |c| matches!(c, Expr::Identifier(s) if s == "True" || s == "False")
    ))
  });
  if all_ints && !spec_items.is_empty() {
    for i in spec_items {
      let Expr::Integer(v) = i else { unreachable!() };
      let idx = v.rem_euclid(1i128 << nvars);
      rows.push(
        (0..nvars)
          .map(|b| (idx >> (nvars - 1 - b)) & 1 == 1)
          .collect(),
      );
    }
  } else if all_rows {
    let mut row_len: Option<usize> = None;
    for i in spec_items {
      let Expr::List(cells) = i else { unreachable!() };
      if cells.len() > nvars
        || *row_len.get_or_insert(cells.len()) != cells.len()
      {
        bspec();
        return Ok(unevaluated());
      }
      rows.push(
        cells
          .iter()
          .map(|c| matches!(c, Expr::Identifier(s) if s == "True"))
          .collect(),
      );
    }
  } else if spec_items.is_empty() {
    return Ok(bool_expr(true));
  } else {
    bspec();
    return Ok(unevaluated());
  }

  // Deduplicate and order by ascending maxterm index (rows left-aligned).
  let sort_key = |row: &Vec<bool>| -> u64 {
    let mut k = 0u64;
    for b in 0..nvars {
      k <<= 1;
      if *row.get(b).unwrap_or(&false) {
        k |= 1;
      }
    }
    k
  };
  rows.sort_by_key(&sort_key);
  rows.dedup();

  // Covering every maxterm collapses the conjunction to False.
  let covered: u64 = rows.iter().map(|r| 1u64 << (nvars - r.len())).sum();
  if covered >= (1u64 << nvars) {
    return Ok(bool_expr(false));
  }

  // The clause with the given literals fails where all of them do.
  let Some(mut table) = table_of_rows(&rows, nvars) else {
    return Ok(cover_to_expr(&implicants_of_rows(&rows, false), vars, true));
  };
  table.reverse();
  Ok(truth_table_to_cnf(
    &table.iter().map(|v| !v).collect::<Vec<bool>>(),
    vars,
  ))
}

/// Conjunction[expr, vars] / Disjunction[expr, vars] — And/Or of the
/// expression over every True/False assignment of the given variables
/// (a bare symbol counts as one variable), like wolframscript's Boolean
/// quantifier eliminations.
fn boolean_quantifier(
  name: &str,
  args: &[Expr],
  conjunct: bool,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated(name, args));
  if args.len() != 2 {
    return unevaluated();
  }
  let vars: Vec<Expr> = match &args[1] {
    Expr::List(v) => v.to_vec(),
    single => vec![single.clone()],
  };
  // An expression free of every variable (numbers are no variables) is
  // its own result: `Conjunction[a && b, {}]` is `a && b`.
  let free_of_vars = vars.iter().all(|v| {
    crate::functions::predicate_ast::is_numeric_q(v)
      || matches!(
        crate::functions::predicate_ast::free_q_ast(&[args[0].clone(), v.clone()]),
        Ok(Expr::Identifier(ref t)) if t == "True"
      )
  });
  if free_of_vars {
    return Ok(args[0].clone());
  }
  let n = vars.len();
  if n > 16 {
    return unevaluated();
  }
  let eval = crate::evaluator::evaluate_expr_to_expr;
  // One branch per assignment, the first variable varying fastest and True
  // before False: `f[True, True], f[False, True], f[True, False], …`.
  let mut branches: Vec<Expr> = Vec::with_capacity(1 << n);
  for idx in 0..(1usize << n) {
    let rules: Vec<Expr> = vars
      .iter()
      .enumerate()
      .map(|(vi, v)| rule_expr(v.clone(), bool_expr(idx & (1usize << vi) == 0)))
      .collect();
    branches.push(eval(&call(
      "ReplaceAll",
      vec![args[0].clone(), Expr::List(rules.into())],
    ))?);
  }
  let combined = eval(&call(if conjunct { "And" } else { "Or" }, branches))?;
  // A Boolean expression comes back minimized (x || x collapses, absorption
  // applies); any other one is the plain combination of its branches.
  if !is_pure_boolean(&args[0]) {
    return Ok(combined);
  }
  eval(&call1("BooleanMinimize", combined))
}

/// Built from symbols, True/False and the logical connectives only.
fn is_pure_boolean(e: &Expr) -> bool {
  match e {
    Expr::Identifier(_) => true,
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "And"
          | "Or"
          | "Not"
          | "Xor"
          | "Nand"
          | "Nor"
          | "Xnor"
          | "Implies"
          | "Equivalent"
      ) && args.iter().all(is_pure_boolean)
    }
    Expr::UnaryOp { operand, .. } => {
      matches!(
        e,
        Expr::UnaryOp {
          op: crate::syntax::UnaryOperator::Not,
          ..
        }
      ) && is_pure_boolean(operand)
    }
    Expr::BinaryOp { op, left, right } => {
      matches!(
        op,
        crate::syntax::BinaryOperator::And | crate::syntax::BinaryOperator::Or
      ) && is_pure_boolean(left)
        && is_pure_boolean(right)
    }
    _ => false,
  }
}

pub fn conjunction_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  boolean_quantifier("Conjunction", args, true)
}

pub fn disjunction_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  boolean_quantifier("Disjunction", args, false)
}

#[cfg(test)]
mod xor_reduction_tests {
  use super::*;

  #[test]
  fn duplicate_cancellation_preserves_true_parity() {
    for true_count in 0..6 {
      for copies in 0..6 {
        let mut args = vec![Expr::Identifier("a".into()); copies];
        args.extend(vec![bool_expr(true); true_count]);
        args.push(bool_expr(false));
        let (remaining, odd) = reduce_xor_operands(&args);
        assert_eq!(remaining.len(), copies % 2);
        assert_eq!(odd, true_count % 2 == 1);
      }
    }
  }
}
