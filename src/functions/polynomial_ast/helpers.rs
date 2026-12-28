use super::*;

// ─── helpers ────────────────────────────────────────────────────────

use std::collections::HashMap;

/// Extract a map of variable_name → exponent from a list of variable factors.
/// E.g. [x^2, y] → {"x": 2, "y": 1}
pub fn extract_exponent_map(var_factors: &[Expr]) -> HashMap<String, i128> {
  let mut map = HashMap::new();
  for f in var_factors {
    match f {
      Expr::Identifier(name) => {
        *map.entry(name.clone()).or_insert(0) += 1;
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } => {
        let name = expr_to_string(left);
        let exp = match right.as_ref() {
          Expr::Integer(n) => *n,
          _ => 1,
        };
        *map.entry(name).or_insert(0) += exp;
      }
      _ => {
        let name = expr_to_string(f);
        *map.entry(name).or_insert(0) += 1;
      }
    }
  }
  map
}

/// Build an Integer expression.
pub fn mk_int(n: i128) -> Expr {
  Expr::Integer(n)
}

/// Build a `Rational[n, d]` expression.
pub fn mk_ratio(n: i128, d: i128) -> Expr {
  call("Rational", vec![Expr::Integer(n), Expr::Integer(d)])
}

/// Build `Times[a, b]`.
pub fn mk_times(a: Expr, b: Expr) -> Expr {
  times(vec![a, b])
}

// ─── Ascending trimmed polynomial coefficient vectors ────────────────

/// Drop trailing zero coefficients (keeping at least one entry).
pub fn trim(v: &mut Vec<i128>) {
  while v.len() > 1 && *v.last().unwrap() == 0 {
    v.pop();
  }
}

/// True for the zero polynomial `[0]`.
pub fn is_zero(v: &[i128]) -> bool {
  v == [0]
}

/// Degree of a trimmed coefficient vector.
pub fn deg(v: &[i128]) -> usize {
  v.len() - 1
}

// ─── Helper functions for building expressions ─────────────────────

/// Build an equality comparison: lhs == rhs
pub fn make_equality(lhs: &Expr, rhs: &Expr) -> Expr {
  Expr::Comparison {
    operands: vec![lhs.clone(), rhs.clone()],
    operators: vec![ComparisonOp::Equal],
  }
}

/// Build a comparison expression.
pub fn make_comparison(lhs: &Expr, rhs: &Expr, op: CompOp) -> Expr {
  let comp_op = match op {
    CompOp::Equal => ComparisonOp::Equal,
    CompOp::NotEqual => ComparisonOp::NotEqual,
    CompOp::Less => ComparisonOp::Less,
    CompOp::LessEqual => ComparisonOp::LessEqual,
    CompOp::Greater => ComparisonOp::Greater,
    CompOp::GreaterEqual => ComparisonOp::GreaterEqual,
  };
  Expr::Comparison {
    operands: vec![lhs.clone(), rhs.clone()],
    operators: vec![comp_op],
  }
}

/// Build a compound inequality: low op1 var op2 high
/// Always produces Inequality[low, Op1, var, Op2, high] as an Expr::FunctionCall,
/// matching Wolfram's Reduce which always returns Inequality head.
pub fn make_compound_inequality(
  low: &Expr,
  op1: CompOp,
  var: &str,
  op2: CompOp,
  high: &Expr,
) -> Expr {
  let op1_name = match op1 {
    CompOp::Less => "Less",
    CompOp::LessEqual => "LessEqual",
    CompOp::Greater => "Greater",
    CompOp::GreaterEqual => "GreaterEqual",
    _ => "Less",
  };
  let op2_name = match op2 {
    CompOp::Less => "Less",
    CompOp::LessEqual => "LessEqual",
    CompOp::Greater => "Greater",
    CompOp::GreaterEqual => "GreaterEqual",
    _ => "Less",
  };
  call(
    "Inequality",
    vec![
      low.clone(),
      id_expr(op1_name),
      id_expr(var),
      id_expr(op2_name),
      high.clone(),
    ],
  )
}

/// Build an Or expression from a list of terms.
pub fn build_or(mut terms: Vec<Expr>) -> Expr {
  // Filter out False
  terms.retain(|t| !matches!(t, Expr::Identifier(s) if s == "False"));

  if terms.is_empty() {
    return bool_expr(false);
  }
  if terms.len() == 1 {
    return terms.remove(0);
  }
  terms.iter().skip(1).fold(terms[0].clone(), |acc, t| {
    binop(BinaryOperator::Or, acc, t.clone())
  })
}

/// Build a sum from parts.
pub fn build_sum_from_parts(parts: &[Expr]) -> Expr {
  if parts.is_empty() {
    Expr::Integer(0)
  } else {
    parts
      .iter()
      .skip(1)
      .fold(parts[0].clone(), |acc, p| add_exprs(&acc, p))
  }
}

/// Flip an inequality operator.
pub fn flip_op(op: CompOp) -> CompOp {
  match op {
    CompOp::Less => CompOp::Greater,
    CompOp::LessEqual => CompOp::GreaterEqual,
    CompOp::Greater => CompOp::Less,
    CompOp::GreaterEqual => CompOp::LessEqual,
    other => other,
  }
}

/// Combine two results with Or.
pub fn or_results(a: &Expr, b: &Expr) -> Expr {
  match (a, b) {
    (Expr::Identifier(s), _) if s == "False" => b.clone(),
    (_, Expr::Identifier(s)) if s == "False" => a.clone(),
    (Expr::Identifier(s), _) if s == "True" => bool_expr(true),
    (_, Expr::Identifier(s)) if s == "True" => bool_expr(true),
    _ => binop(BinaryOperator::Or, a.clone(), b.clone()),
  }
}

/// Combine two results with And.
pub fn and_results(a: &Expr, b: &Expr) -> Expr {
  match (a, b) {
    (Expr::Identifier(s), _) if s == "True" => b.clone(),
    (_, Expr::Identifier(s)) if s == "True" => a.clone(),
    (Expr::Identifier(s), _) if s == "False" => bool_expr(false),
    (_, Expr::Identifier(s)) if s == "False" => bool_expr(false),
    _ => binop(BinaryOperator::And, a.clone(), b.clone()),
  }
}

/// Compare two expressions for ordering (used to sort solutions).
pub(super) fn compare_exprs(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  // Try numeric comparison first
  if let (Some(va), Some(vb)) = (expr_to_number(a), expr_to_number(b)) {
    return va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal);
  }
  // Compare solution values within equalities
  if let (Some((_, rhs_a, _)), Some((_, rhs_b, _))) =
    (extract_comparison(a), extract_comparison(b))
  {
    if let (Some(va), Some(vb)) =
      (expr_to_number(&rhs_a), expr_to_number(&rhs_b))
    {
      return va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal);
    }
    // For symbolic expressions, compare string representations
    let sa = expr_to_string(&rhs_a);
    let sb = expr_to_string(&rhs_b);
    // Negative values come first
    let a_neg = sa.starts_with('-');
    let b_neg = sb.starts_with('-');
    if a_neg && !b_neg {
      return std::cmp::Ordering::Less;
    }
    if !a_neg && b_neg {
      return std::cmp::Ordering::Greater;
    }
    return sa.cmp(&sb);
  }
  let sa = expr_to_string(a);
  let sb = expr_to_string(b);
  sa.cmp(&sb)
}

/// Every maximal subexpression of `expr` that the polynomial engine cannot
/// use as a variable — a function call (`f[1]`, `Sin[a]`), a part extraction
/// (`q[[1]]`), anything that is not arithmetic structure or an atom.
/// Deduplicated by rendering, in first-seen order.
pub(super) fn opaque_atoms(expr: &Expr, out: &mut Vec<Expr>) {
  let push = |out: &mut Vec<Expr>, e: &Expr| {
    let key = expr_to_string(e);
    if !out.iter().any(|seen| expr_to_string(seen) == key) {
      out.push(e.clone());
    }
  };
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::Identifier(_)
    | Expr::Constant(_) => {}
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "Rational" | "Subtract" | "Divide"
      ) =>
    {
      args.iter().for_each(|a| opaque_atoms(a, out));
    }
    Expr::BinaryOp {
      op:
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide
        | BinaryOperator::Power,
      left,
      right,
    } => {
      opaque_atoms(left, out);
      opaque_atoms(right, out);
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => opaque_atoms(operand, out),
    other => push(out, other),
  }
}

/// True if `expr` is a quotient whose numerator and denominator share an
/// opaque subexpression (see [`opaque_atoms`]) — the only shape in which
/// abstracting those subexpressions into stand-in symbols can cancel
/// anything. Cheap enough to gate the (otherwise doubled) retry on.
pub(super) fn shares_opaque_atom_across_quotient(expr: &Expr) -> bool {
  let (num, den) = super::together::extract_num_den(expr);
  if matches!(den, Expr::Integer(1)) {
    return false;
  }
  let (mut in_num, mut in_den) = (Vec::new(), Vec::new());
  opaque_atoms(&num, &mut in_num);
  opaque_atoms(&den, &mut in_den);
  in_num.iter().any(|a| {
    let key = expr_to_string(a);
    in_den.iter().any(|b| expr_to_string(b) == key)
  })
}

/// Whether `e` is an exact numeric expression (radicals, `GoldenRatio`, …)
/// that is zero though not written as `0`: its value at 50 digits vanishes.
/// Eliminating or dividing over such coefficients leaves unsimplified zeros
/// behind, and taken as a pivot or leading coefficient they divide by zero.
pub fn is_exact_numeric_zero(e: &Expr) -> bool {
  if matches!(
    e,
    Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) | Expr::BigFloat(..)
  ) || crate::syntax::contains_inexact(e)
    || !crate::functions::predicate_ast::is_numeric_q(e)
  {
    return false;
  }
  /// The magnitude of a numeric expression, from its value at 50 digits.
  fn size(e: &Expr) -> Option<f64> {
    let n = crate::helpers::call("N", vec![e.clone(), Expr::Integer(50)]);
    let v = crate::evaluator::evaluate_expr_to_expr(&n).ok()?;
    let (re, im) = crate::functions::math_ast::try_extract_complex_float(&v)
      .or_else(|| crate::functions::list_helpers_ast::expr_to_complex_parts(&v))
      .or_else(|| {
        crate::functions::math_ast::try_eval_to_f64(&v).map(|r| (r, 0.0))
      })?;
    Some(re.abs() + im.abs())
  }
  // Only a sum can cancel, and it does when its value is nothing against its
  // terms: `10^-40` and `E^-100` are small, not zero.
  let terms = collect_additive_terms(e);
  if terms.len() < 2 {
    let factors = collect_multiplicative_factors(e);
    if factors.len() > 1 {
      return factors.iter().any(is_exact_numeric_zero);
    }
    return match crate::functions::math_ast::extract_base_exponent(e) {
      (base, Expr::Integer(k)) if k > 1 => is_exact_numeric_zero(&base),
      _ => size(e).is_some_and(|v| v < 1e-60),
    };
  }
  size(e).is_some_and(|v| {
    v < 1e-30
      && terms
        .iter()
        .filter_map(size)
        .reduce(f64::max)
        .is_some_and(|largest| v <= 1e-40 * largest)
  })
}
