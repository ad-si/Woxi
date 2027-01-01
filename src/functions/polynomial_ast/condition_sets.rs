//! Combinations of comparisons of one quantity with real numbers, simplified
//! by the set of values they leave: `a > 2 || a > 4` is `a > 2`.

use crate::functions::math_ast::try_eval_to_f64;
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::functions::predicate_ast::is_numeric_q;
use crate::helpers::*;
use crate::syntax::{
  BinaryOperator, ComparisonOp, Expr, UnaryOperator, expr_to_string,
};

/// A number the quantity is compared with, and the comparison as written:
/// `3 a > 4` compares `a` with `4/3`.
#[derive(Clone)]
struct Bound {
  value: f64,
  shown: Expr,
  number: Expr,
}

/// A condition on one quantity.
enum Condition {
  Compare(usize, ComparisonOp),
  All(Vec<Condition>),
  Any(Vec<Condition>),
  Not(Box<Condition>),
  Odd(Vec<Condition>),
  Implies(Box<Condition>, Box<Condition>),
}

impl Condition {
  /// Whether it holds in a cell: cell `2 k + 1` is the `k`-th number, the
  /// even ones are the intervals around them.
  fn holds(&self, cell: usize, rank: &[usize]) -> bool {
    match self {
      Self::Compare(bound, op) => {
        let order = cell.cmp(&(2 * rank[*bound] + 1));
        match op {
          ComparisonOp::Equal | ComparisonOp::SameQ => order.is_eq(),
          ComparisonOp::NotEqual | ComparisonOp::UnsameQ => order.is_ne(),
          ComparisonOp::Less => order.is_lt(),
          ComparisonOp::LessEqual => order.is_le(),
          ComparisonOp::Greater => order.is_gt(),
          ComparisonOp::GreaterEqual => order.is_ge(),
        }
      }
      Self::All(parts) => parts.iter().all(|p| p.holds(cell, rank)),
      Self::Any(parts) => parts.iter().any(|p| p.holds(cell, rank)),
      Self::Not(part) => !part.holds(cell, rank),
      Self::Odd(parts) => {
        parts.iter().filter(|p| p.holds(cell, rank)).count() % 2 == 1
      }
      Self::Implies(a, b) => !a.holds(cell, rank) || b.holds(cell, rank),
    }
  }
}

fn flipped(op: ComparisonOp) -> ComparisonOp {
  match op {
    ComparisonOp::Less => ComparisonOp::Greater,
    ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
    ComparisonOp::Greater => ComparisonOp::Less,
    ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
    other => other,
  }
}

fn negated(op: ComparisonOp) -> ComparisonOp {
  match op {
    ComparisonOp::Less => ComparisonOp::GreaterEqual,
    ComparisonOp::LessEqual => ComparisonOp::Greater,
    ComparisonOp::Greater => ComparisonOp::LessEqual,
    ComparisonOp::GreaterEqual => ComparisonOp::Less,
    ComparisonOp::Equal => ComparisonOp::NotEqual,
    ComparisonOp::NotEqual => ComparisonOp::Equal,
    ComparisonOp::SameQ => ComparisonOp::UnsameQ,
    ComparisonOp::UnsameQ => ComparisonOp::SameQ,
  }
}

fn real_number(e: &Expr) -> Option<f64> {
  is_numeric_q(e)
    .then(|| try_eval_to_f64(e))
    .flatten()
    .filter(|v| v.is_finite())
}

/// `lhs op rhs` with one side a real number: the quantity, the number and
/// which way round they are.
fn quantity_and_bound(
  lhs: &Expr,
  op: ComparisonOp,
  rhs: &Expr,
) -> Option<(String, Bound, ComparisonOp)> {
  if matches!(op, ComparisonOp::SameQ | ComparisonOp::UnsameQ) {
    return None;
  }
  let (quantity, number, op) = if real_number(rhs).is_some() {
    (lhs, rhs, op)
  } else if real_number(lhs).is_some() {
    (rhs, lhs, flipped(op))
  } else {
    return None;
  };
  if is_numeric_q(quantity)
    || matches!(
      quantity,
      Expr::String(_) | Expr::List(_) | Expr::Association(_)
    )
  {
    return None;
  }
  // A number added to the quantity goes to the other side.
  let (numbers, terms): (Vec<Expr>, Vec<Expr>) =
    collect_additive_terms(quantity)
      .into_iter()
      .partition(|t| real_number(t).is_some());
  let (shown, number) = if numbers.is_empty() {
    (quantity.clone(), number.clone())
  } else {
    let moved = crate::evaluator::evaluate_expr_to_expr(&minus2(
      number.clone(),
      plus(numbers),
    ))
    .ok()?;
    let rest = crate::evaluator::evaluate_expr_to_expr(&plus(terms)).ok()?;
    (rest, moved)
  };
  let (factors, rest): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(&shown)
      .into_iter()
      .partition(|f| real_number(f).is_some());
  let mut scale = 1.0;
  for factor in &factors {
    scale *= real_number(factor)?;
  }
  if scale == 0.0 || rest.is_empty() {
    return None;
  }
  let name = if factors.is_empty() {
    expr_to_string(&shown)
  } else {
    expr_to_string(&crate::evaluator::evaluate_expr_to_expr(&times(rest)).ok()?)
  };
  let value = real_number(&number)? / scale;
  let op = if scale < 0.0 { flipped(op) } else { op };
  // (What is shown has the quantity on the left, in the direction written.)
  if scale < 0.0 {
    return None;
  }
  Some((
    name,
    Bound {
      value,
      shown,
      number,
    },
    op,
  ))
}

fn comparison_op(e: &Expr) -> Option<ComparisonOp> {
  Some(match e {
    Expr::Identifier(name) => match name.as_str() {
      "Less" => ComparisonOp::Less,
      "LessEqual" => ComparisonOp::LessEqual,
      "Greater" => ComparisonOp::Greater,
      "GreaterEqual" => ComparisonOp::GreaterEqual,
      "Equal" => ComparisonOp::Equal,
      _ => return None,
    },
    _ => return None,
  })
}

/// The parts of a connective, by its name.
fn connective(e: &Expr) -> Option<(&str, Vec<&Expr>)> {
  match e {
    Expr::BinaryOp {
      op: op @ (BinaryOperator::And | BinaryOperator::Or),
      left,
      right,
    } => Some((
      if matches!(op, BinaryOperator::And) {
        "And"
      } else {
        "Or"
      },
      vec![left, right],
    )),
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => Some(("Not", vec![operand])),
    Expr::FunctionCall { name, args } => {
      let known = match name.as_str() {
        "And" | "Or" | "Xor" => true,
        "Not" => args.len() == 1,
        "Implies" => args.len() == 2,
        _ => false,
      };
      known.then(|| (name.as_str(), args.iter().collect()))
    }
    _ => None,
  }
}

/// The comparisons and the quantity of a condition on a single one.
#[derive(Default)]
struct Reader {
  quantity: Option<String>,
  bounds: Vec<Bound>,
}

impl Reader {
  fn compare(
    &mut self,
    lhs: &Expr,
    op: ComparisonOp,
    rhs: &Expr,
  ) -> Option<Condition> {
    let (name, bound, op) = quantity_and_bound(lhs, op, rhs)?;
    match &self.quantity {
      Some(known) if *known != name => return None,
      _ => self.quantity = Some(name),
    }
    self.bounds.push(bound);
    Some(Condition::Compare(self.bounds.len() - 1, op))
  }

  fn read(&mut self, e: &Expr) -> Option<Condition> {
    let chain =
      |reader: &mut Self, operands: &[&Expr], operators: &[ComparisonOp]| {
        operators
          .iter()
          .zip(operands.windows(2))
          .map(|(op, pair)| reader.compare(pair[0], *op, pair[1]))
          .collect::<Option<Vec<_>>>()
          .map(Condition::All)
      };
    if let Some((name, parts)) = connective(e) {
      let mut read = parts
        .iter()
        .map(|p| self.read(p))
        .collect::<Option<Vec<_>>>()?;
      return Some(match name {
        "And" => Condition::All(read),
        "Or" => Condition::Any(read),
        "Xor" => Condition::Odd(read),
        "Not" => Condition::Not(Box::new(read.pop()?)),
        _ => {
          let then = read.pop()?;
          Condition::Implies(Box::new(read.pop()?), Box::new(then))
        }
      });
    }
    match e {
      Expr::Comparison {
        operands,
        operators,
      } => {
        // (`a != b != c` compares every pair.)
        if operators.len() > 1
          && operators
            .iter()
            .any(|o| matches!(o, ComparisonOp::NotEqual))
        {
          return None;
        }
        chain(self, &operands.iter().collect::<Vec<_>>(), operators)
      }
      Expr::FunctionCall { name, args }
        if name == "Inequality" && args.len() % 2 == 1 && args.len() > 2 =>
      {
        let operands: Vec<&Expr> = args.iter().step_by(2).collect();
        let operators = args
          .iter()
          .skip(1)
          .step_by(2)
          .map(comparison_op)
          .collect::<Option<Vec<_>>>()?;
        chain(self, &operands, &operators)
      }
      _ => None,
    }
  }

  /// The bounds in order without repetition, and the place of each.
  fn ranked(&self) -> (Vec<&Bound>, Vec<usize>) {
    let mut order: Vec<usize> = (0..self.bounds.len()).collect();
    order
      .sort_by(|&a, &b| self.bounds[a].value.total_cmp(&self.bounds[b].value));
    let mut distinct: Vec<&Bound> = Vec::new();
    let mut rank = vec![0; self.bounds.len()];
    for i in order {
      let bound = &self.bounds[i];
      let same = distinct.last().is_some_and(|last| {
        (last.value - bound.value).abs()
          <= 4.0 * f64::EPSILON * bound.value.abs()
      });
      if !same {
        distinct.push(bound);
      }
      rank[i] = distinct.len() - 1;
    }
    (distinct, rank)
  }
}

fn comparison(left: Expr, op: ComparisonOp, right: Expr) -> Expr {
  Expr::Comparison {
    operands: vec![left, right],
    operators: vec![op],
  }
}

fn comparison_with(bound: &Bound, op: ComparisonOp) -> Expr {
  comparison(bound.shown.clone(), op, bound.number.clone())
}

fn op_expr(op: ComparisonOp) -> Expr {
  id_expr(op.head_name())
}

/// The alternatives that hold in exactly the given cells, or `None` for two
/// bounds that are written differently.
fn written(cells: &[bool], bounds: &[&Bound]) -> Option<Vec<Expr>> {
  if cells.iter().all(|c| *c) {
    return Some(vec![bool_expr(true)]);
  }
  if let [left, false, right] = cells[..]
    && left
    && right
  {
    return Some(vec![comparison_with(bounds[0], ComparisonOp::NotEqual)]);
  }
  let mut out = Vec::new();
  let mut cell = 0;
  while cell < cells.len() {
    if !cells[cell] {
      cell += 1;
      continue;
    }
    let first = cell;
    while cell < cells.len() && cells[cell] {
      cell += 1;
    }
    let last = cell - 1;
    let below = (first > 0).then(|| {
      if first % 2 == 1 {
        (bounds[first / 2], ComparisonOp::GreaterEqual)
      } else {
        (bounds[first / 2 - 1], ComparisonOp::Greater)
      }
    });
    let above = (last + 1 < cells.len()).then(|| {
      if last % 2 == 1 {
        (bounds[last / 2], ComparisonOp::LessEqual)
      } else {
        (bounds[last / 2], ComparisonOp::Less)
      }
    });
    out.push(match (below, above) {
      (Some((b, _)), Some(_)) if first == last && first % 2 == 1 => {
        comparison_with(b, ComparisonOp::Equal)
      }
      (Some((low, a)), Some((high, b))) => {
        if expr_to_string(&low.shown) != expr_to_string(&high.shown) {
          return None;
        }
        call(
          "Inequality",
          vec![
            low.number.clone(),
            op_expr(flipped(a)),
            low.shown.clone(),
            op_expr(b),
            high.number.clone(),
          ],
        )
      }
      (Some((b, op)), None) | (None, Some((b, op))) => comparison_with(b, op),
      (None, None) => bool_expr(true),
    });
  }
  Some(out)
}

fn connected(head: &str, mut parts: Vec<Expr>) -> Expr {
  match parts.len() {
    0 => bool_expr(head == "And"),
    1 => parts.remove(0),
    _ => call(head, parts),
  }
}

/// The order of alternatives: what compares nothing, then the conditions
/// that are no `>` or its opposite, then those, each by the quantity and
/// with the larger numbers first.
fn alternative_order(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  let key = |e: &Expr| match e {
    Expr::Comparison {
      operands,
      operators,
    } => (
      if matches!(
        operators[..],
        [ComparisonOp::Greater | ComparisonOp::LessEqual]
      ) {
        2
      } else {
        1
      },
      operands.first().cloned(),
    ),
    Expr::FunctionCall { name, args } if name == "Inequality" => {
      (1, args.get(2).cloned())
    }
    _ => (0, None),
  };
  let ((class, quantity), (other, second)) = (key(a), key(b));
  class.cmp(&other).then_with(|| match (&quantity, &second) {
    (Some(x), Some(y)) => {
      crate::functions::list_helpers_ast::sorting::canonical_cmp(x, y)
        .then_with(|| compared_number(b).total_cmp(&compared_number(a)))
    }
    _ => std::cmp::Ordering::Equal,
  })
}

/// The number a condition compares with.
fn compared_number(e: &Expr) -> f64 {
  let mut reader = Reader::default();
  reader.read(e);
  reader
    .bounds
    .first()
    .map_or(f64::INFINITY, |bound| bound.value)
}

fn flatten(name: &str, e: &Expr, out: &mut Vec<Expr>) {
  match connective(e) {
    Some((head, parts)) if head == name => {
      for part in parts {
        flatten(name, part, out);
      }
    }
    _ => out.push(e.clone()),
  }
}

/// The number of symbols and numbers in the full form of a condition.
fn leaves(e: &Expr) -> usize {
  if let Some((name @ ("And" | "Or"), _)) = connective(e) {
    let mut parts = Vec::new();
    flatten(name, e, &mut parts);
    return 1 + parts.iter().map(leaves).sum::<usize>();
  }
  if let Some((_, parts)) = connective(e) {
    return 1 + parts.into_iter().map(leaves).sum::<usize>();
  }
  match e {
    Expr::Comparison { operands, .. } => {
      1 + operands
        .iter()
        .map(super::simplify::leaf_count)
        .sum::<usize>()
    }
    Expr::FunctionCall { name, args } if name == "Inequality" => {
      1 + args.iter().map(super::simplify::leaf_count).sum::<usize>()
    }
    _ => super::simplify::leaf_count(e),
  }
}

/// Whether one condition on a quantity follows from another.
fn follows(from: &Expr, what: &Expr) -> bool {
  if expr_to_string(from) == expr_to_string(what) {
    return true;
  }
  let mut reader = Reader::default();
  let (Some(a), Some(b)) = (reader.read(from), reader.read(what)) else {
    return false;
  };
  let (bounds, rank) = reader.ranked();
  (0..=2 * bounds.len()).all(|c| !a.holds(c, &rank) || b.holds(c, &rank))
}

/// `!(a > 2 && b > 1)` with the comparisons themselves negated, where the
/// condition consists of nothing else.
fn negation(e: &Expr) -> Option<Expr> {
  if let Some((name, parts)) = connective(e) {
    let other = match name {
      "And" => "Or",
      "Or" => "And",
      _ => return None,
    };
    return Some(call(
      other,
      parts
        .into_iter()
        .map(negation)
        .collect::<Option<Vec<_>>>()?,
    ));
  }
  match e {
    Expr::Comparison {
      operands,
      operators,
    } if operators.len() == 1 => {
      quantity_and_bound(&operands[0], operators[0], &operands[1])?;
      Some(comparison(
        operands[0].clone(),
        negated(operators[0]),
        operands[1].clone(),
      ))
    }
    _ => None,
  }
}

/// A combination of conditions with those on the same quantity combined, if
/// that makes it simpler.
pub(super) fn combine_conditions(e: &Expr) -> Option<Expr> {
  combine_to(e, leaves(e))
}

/// [`combine_conditions`] into something of less than `size` leaves.
fn combine_to(e: &Expr, size: usize) -> Option<Expr> {
  let (name, parts) = connective(e)?;
  // All of it says something about one quantity.
  let mut reader = Reader::default();
  if let Some(condition) = reader.read(e) {
    let (bounds, rank) = reader.ranked();
    let cells: Vec<bool> = (0..=2 * bounds.len())
      .map(|c| condition.holds(c, &rank))
      .collect();
    let mut given = Vec::new();
    flatten("Or", e, &mut given);
    if let Some(mut alternatives) = written(&cells, &bounds)
      // (As many alternatives as before are simplified one by one.)
      && (alternatives.len() == 1 || alternatives.len() < given.len()
        || name != "Or")
    {
      if alternatives.len() == 2 {
        alternatives
          .sort_by(|a, b| compared_number(b).total_cmp(&compared_number(a)));
      }
      let result = connected("Or", alternatives);
      if leaves(&result) < size {
        return Some(result);
      }
    }
  }
  if name == "Not" {
    let opposite = negation(parts[0])?;
    return Some(combine_conditions(&opposite).unwrap_or(opposite));
  }
  if name != "And" && name != "Or" {
    return None;
  }
  let mut flat = Vec::new();
  flatten(name, e, &mut flat);
  // (Repeated conditions are left to the simplification as Booleans.)
  if flat
    .iter()
    .enumerate()
    .any(|(i, a)| flat[..i].iter().any(|b| crate::evaluator::expr_equal(a, b)))
  {
    return None;
  }
  let mut changed = false;
  let mut operands: Vec<Expr> = Vec::new();
  for part in &flat {
    match combine_conditions(part) {
      Some(simpler) => {
        changed = true;
        flatten(name, &simpler, &mut operands);
      }
      None => operands.push(part.clone()),
    }
  }
  let mut merged = false;
  // Those on the same quantity, taken together.
  let quantity = |e: &Expr| {
    let mut reader = Reader::default();
    reader.read(e).and(reader.quantity)
  };
  let mut at = 0;
  while at < operands.len() {
    if let Some(of) = quantity(&operands[at]) {
      let group: Vec<usize> = (at..operands.len())
        .filter(|&i| quantity(&operands[i]).as_ref() == Some(&of))
        .collect();
      if group.len() > 1 && group.len() < operands.len() {
        let together =
          call(name, group.iter().map(|&i| operands[i].clone()).collect());
        if let Some(simpler) = combine_to(&together, leaves(&together) - 1) {
          for &i in group.iter().skip(1).rev() {
            operands.remove(i);
          }
          let mut pieces = Vec::new();
          flatten(name, &simpler, &mut pieces);
          let count = pieces.len();
          operands.splice(at..=at, pieces);
          at += count;
          merged = true;
          continue;
        }
      }
    }
    at += 1;
  }
  // A condition that follows from the others adds nothing.
  let redundant = |i: usize, operands: &[Expr]| {
    let conjuncts = |e: &Expr| {
      let mut out = Vec::new();
      flatten("And", e, &mut out);
      out
    };
    let rest = operands.iter().enumerate().filter(|(j, _)| *j != i);
    if name == "And" {
      let others: Vec<Expr> = rest.map(|(_, o)| o.clone()).collect();
      others.iter().any(|o| follows(o, &operands[i]))
    } else {
      let own = conjuncts(&operands[i]);
      rest.into_iter().any(|(_, wider)| {
        conjuncts(wider)
          .iter()
          .all(|w| own.iter().any(|o| follows(o, w)))
      })
    }
  };
  let mut i = operands.len();
  while i > 0 {
    i -= 1;
    if operands.len() > 1
      && holds_comparison(&operands[i])
      && redundant(i, &operands)
    {
      operands.remove(i);
      merged = true;
    }
  }
  if !changed && !merged {
    return None;
  }
  let absorbing = bool_expr(name == "Or");
  if operands
    .iter()
    .any(|o| crate::evaluator::expr_equal(o, &absorbing))
  {
    return Some(absorbing);
  }
  let neutral = bool_expr(name == "And");
  operands.retain(|o| !crate::evaluator::expr_equal(o, &neutral));
  if merged {
    if name == "Or" {
      operands.sort_by(alternative_order);
    } else {
      operands.sort_by_key(|o| usize::from(!matches!(o, Expr::Identifier(_))));
    }
  }
  Some(connected(name, operands))
}

fn holds_comparison(e: &Expr) -> bool {
  matches!(e, Expr::Comparison { .. })
    || matches!(e, Expr::FunctionCall { name, .. } if name == "Inequality")
    || connective(e)
      .is_some_and(|(_, parts)| parts.into_iter().any(holds_comparison))
}
