//! Conditions on rounded values as conditions on what is rounded.

use super::*;
use crate::functions::predicate_ast::is_numeric_q;

fn compare(lhs: &Expr, op: ComparisonOp, rhs: Expr) -> Expr {
  Expr::Comparison {
    operands: vec![lhs.clone(), rhs],
    operators: vec![op],
  }
}

/// `f[u]` and `Quotient[a, m]` as the name of a rounding and its argument.
fn rounded(e: &Expr) -> Option<(&str, Expr)> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  match (name.as_str(), args.as_slice()) {
    ("Floor" | "Ceiling" | "Round", [u]) => Some((name, u.clone())),
    ("Quotient", [a, m]) if is_numeric_q(m) => {
      Some(("Floor", div2(a.clone(), m.clone())))
    }
    _ => None,
  }
}

/// `f[u] op n` for an integer `n` and a real `u`.
fn bounds(rounding: &str, u: &Expr, op: ComparisonOp, n: i128) -> Expr {
  use ComparisonOp::{Greater, GreaterEqual, Less, LessEqual};
  let int = Expr::Integer;
  let half = |k: i128| crate::functions::math_ast::make_rational(2 * k + 1, 2);
  match op {
    // A rounded value is an integer.
    Less => bounds(rounding, u, LessEqual, n - 1),
    Greater => bounds(rounding, u, GreaterEqual, n + 1),
    LessEqual => match rounding {
      "Floor" => compare(u, Less, int(n + 1)),
      "Ceiling" => compare(u, LessEqual, int(n)),
      _ if n % 2 == 0 => compare(u, LessEqual, half(n)),
      _ => compare(u, Less, half(n)),
    },
    GreaterEqual => match rounding {
      "Floor" => compare(u, GreaterEqual, int(n)),
      "Ceiling" => compare(u, Greater, int(n - 1)),
      _ if n % 2 == 0 => compare(u, GreaterEqual, half(n - 1)),
      _ => compare(u, Greater, half(n - 1)),
    },
    _ => call(
      "And",
      vec![
        bounds(rounding, u, GreaterEqual, n),
        bounds(rounding, u, LessEqual, n),
      ],
    ),
  }
}

fn condition(e: &Expr) -> Option<Expr> {
  use ComparisonOp::{Equal, Greater, GreaterEqual, Less, LessEqual};
  let Expr::Comparison {
    operands,
    operators,
  } = e
  else {
    return None;
  };
  let ([lhs, rhs], [op]) = (operands.as_slice(), operators.as_slice()) else {
    return None;
  };
  let (rounded_side, number, op) = match op {
    Equal | Less | LessEqual | Greater | GreaterEqual => {
      if rounded(lhs).is_some() {
        (lhs, rhs, *op)
      } else {
        let mirrored = match op {
          Less => Greater,
          LessEqual => GreaterEqual,
          Greater => Less,
          GreaterEqual => LessEqual,
          other => *other,
        };
        (rhs, lhs, mirrored)
      }
    }
    _ => return None,
  };
  let (rounding, u) = rounded(rounded_side)?;
  let (p, q) = crate::functions::math_ast::expr_to_rational(number)?;
  if q == 1 {
    return Some(bounds(rounding, &u, op, p));
  }
  let below = p.div_euclid(q);
  Some(match op {
    Less | LessEqual => bounds(rounding, &u, LessEqual, below),
    Greater | GreaterEqual => bounds(rounding, &u, GreaterEqual, below + 1),
    _ => bool_expr(false),
  })
}

/// `system` with every comparison of `Floor`, `Ceiling`, `Round` or
/// `Quotient` with a rational number written as inequalities, if it has one.
pub(super) fn without_roundings(system: &Expr) -> Option<Expr> {
  // A lone inequality has no finite set of values and is not solved.
  if matches!(system, Expr::Comparison { operators, .. }
    if operators.as_slice() != [ComparisonOp::Equal])
  {
    return None;
  }
  let changed = std::cell::Cell::new(false);
  fn walk(e: &Expr, changed: &std::cell::Cell<bool>) -> Expr {
    if let Some(found) = condition(e) {
      changed.set(true);
      return found;
    }
    let compound = match e {
      Expr::List(_) => true,
      Expr::FunctionCall { name, .. } => {
        matches!(name.as_str(), "And" | "Or" | "Not")
      }
      Expr::BinaryOp { op, .. } => {
        matches!(op, BinaryOperator::And | BinaryOperator::Or)
      }
      _ => false,
    };
    if compound {
      crate::syntax::map_children(e, &|c| walk(c, changed))
    } else {
      e.clone()
    }
  }
  let rewritten = walk(system, &changed);
  changed
    .get()
    .then(|| crate::evaluator::evaluate_expr_to_expr(&rewritten).ok())
    .flatten()
}
