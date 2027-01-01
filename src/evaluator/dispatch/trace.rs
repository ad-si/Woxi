//! `Trace[expr]` and `Trace[expr, form]`: the chain of expressions an
//! evaluation goes through, with the evaluations of subexpressions as
//! nested lists.

use crate::InterpreterError;
use crate::evaluator::evaluate_expr_to_expr;
use crate::helpers::{call, call1, id_expr};
use crate::syntax::{Expr, expr_to_string};

/// One entry of a trace: an expression the evaluation passed through, or
/// the evaluation of a part of it.
enum Entry {
  Step(Expr),
  Part(Vec<Entry>),
}

/// The trace of an evaluation along with its result.
struct Traced {
  entries: Vec<Entry>,
  result: Expr,
}

/// How many rewritings of one expression are recorded before the rest is
/// evaluated in one go.
const MAX_CHAIN: usize = 4096;

pub(super) fn trace_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let traced = trace(&args[0])?;
  let entries = match args.get(1) {
    None => traced.entries,
    Some(form) => select(traced.entries, form)?,
  };
  Ok(to_expr(entries))
}

fn to_expr(entries: Vec<Entry>) -> Expr {
  Expr::List(
    entries
      .into_iter()
      .map(|entry| match entry {
        Entry::Step(e) => call1("HoldCompleteForm", e),
        Entry::Part(inner) => to_expr(inner),
      })
      .collect(),
  )
}

/// The entries that match `form`. A symbol stands for the calls it heads
/// and for what they turn into.
fn select(
  entries: Vec<Entry>,
  form: &Expr,
) -> Result<Vec<Entry>, InterpreterError> {
  let matches = |e: &Expr| -> Result<bool, InterpreterError> {
    if let Expr::Identifier(symbol) = form {
      return Ok(match e {
        Expr::Identifier(s) => s == symbol,
        _ => crate::evaluator::pattern_matching::get_expr_head(e) == *symbol,
      });
    }
    let held = |e: &Expr| call1("Hold", e.clone());
    Ok(matches!(
      evaluate_expr_to_expr(&call("MatchQ", vec![held(e), held(form)]))?,
      Expr::Identifier(ref b) if b == "True"
    ))
  };
  let by_symbol = matches!(form, Expr::Identifier(_));
  let mut kept = Vec::new();
  let mut follows_match = false;
  for entry in entries {
    match entry {
      Entry::Step(e) => {
        let matched = matches(&e)?;
        if matched || (by_symbol && follows_match) {
          kept.push(Entry::Step(e));
        }
        follows_match = matched;
      }
      Entry::Part(inner) => {
        let inner = select(inner, form)?;
        if !inner.is_empty() {
          kept.push(Entry::Part(inner));
        }
      }
    }
  }
  Ok(kept)
}

/// A single rewriting of `e` by the definitions of a symbol: `Hold` keeps
/// what the definition gives from being evaluated.
fn apply_definitions(
  property: &str,
  symbol: &str,
  e: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let definitions = evaluate_expr_to_expr(&call1(property, id_expr(symbol)))?;
  let Expr::List(rules) = &definitions else {
    return Ok(None);
  };
  for rule in rules {
    let Expr::RuleDelayed {
      pattern,
      replacement,
    } = rule
    else {
      continue;
    };
    let (body, condition) = match &**replacement {
      Expr::FunctionCall { name, args }
        if name == "Condition" && args.len() == 2 =>
      {
        (args[0].clone(), Some(args[1].clone()))
      }
      body => (body.clone(), None),
    };
    let mut lhs = call1("Hold", (**pattern).clone());
    if let Some(condition) = condition {
      lhs = call("Condition", vec![lhs, condition]);
    }
    let held_rule = Expr::RuleDelayed {
      pattern: Box::new(lhs),
      replacement: Box::new(call1("Hold", body)),
    };
    let subject = call1("Hold", e.clone());
    let replaced =
      evaluate_expr_to_expr(&call("Replace", vec![subject, held_rule]))?;
    if let Expr::FunctionCall { name, args } = &replaced
      && name == "Hold"
      && args.len() == 1
      && expr_to_string(&args[0]) != expr_to_string(e)
    {
      return Ok(Some(args[0].clone()));
    }
  }
  Ok(None)
}

/// What one rule turns `e`, whose arguments are evaluated, into, when that
/// is known without evaluating it to the end.
fn rewrite_once(e: &Expr) -> Result<Option<Expr>, InterpreterError> {
  match e {
    Expr::FunctionCall { name, args } => {
      if name == "If"
        && args.len() >= 2
        && let Expr::Identifier(test) = &args[0]
      {
        return Ok(match (test.as_str(), args.get(2)) {
          ("True", _) => Some(args[1].clone()),
          ("False", Some(other)) => Some(other.clone()),
          ("False", None) => Some(id_expr("Null")),
          _ => None,
        });
      }
      if crate::evaluator::functions::is_builtin_symbol(name) {
        return Ok(None);
      }
      apply_definitions("DownValues", name, e)
    }
    Expr::Apply { func, list } => match (&**func, &**list) {
      (Expr::Identifier(head), Expr::List(items)) => {
        Ok(Some(call(head, items.to_vec())))
      }
      _ => Ok(None),
    },
    Expr::CurriedCall { func, args } => match &**func {
      Expr::Function { body } => {
        Ok(Some(crate::syntax::substitute_slots(body, args)))
      }
      _ => Ok(None),
    },
    _ => Ok(None),
  }
}

fn same(a: &Expr, b: &Expr) -> bool {
  expr_to_string(a) == expr_to_string(b)
}

/// Continue a chain that has arrived at `next`.
fn follow(
  mut entries: Vec<Entry>,
  next: &Expr,
  depth: usize,
) -> Result<Traced, InterpreterError> {
  let rest = trace_at(next, depth + 1)?;
  entries.push(Entry::Step(next.clone()));
  let mut further = rest.entries.into_iter().peekable();
  if matches!(further.peek(), Some(Entry::Step(first)) if same(first, next)) {
    further.next();
  }
  entries.extend(further);
  Ok(Traced {
    entries,
    result: rest.result,
  })
}

fn trace(e: &Expr) -> Result<Traced, InterpreterError> {
  trace_at(e, 0)
}

fn trace_at(e: &Expr, depth: usize) -> Result<Traced, InterpreterError> {
  if let Expr::CompoundExpr(statements) = e {
    return trace_statements(e, statements);
  }
  if let Expr::Identifier(symbol) = e {
    let unchanged = Traced {
      entries: Vec::new(),
      result: e.clone(),
    };
    if crate::evaluator::functions::is_builtin_symbol(symbol) {
      return Ok(unchanged);
    }
    return Ok(match apply_definitions("OwnValues", symbol, e)? {
      Some(value) if depth < MAX_CHAIN => {
        follow(vec![Entry::Step(e.clone())], &value, depth)?
      }
      _ => unchanged,
    });
  }

  if let Expr::BinaryOp {
    op: crate::syntax::BinaryOperator::Divide,
    left,
    right,
  } = e
  {
    return trace_quotient(left, right, depth);
  }

  // The parts are evaluated first, those the head holds excepted.
  let mut entries = Vec::new();
  let mut current = e.clone();
  if let Some((head, parts)) = call_parts(e) {
    let mut new_parts = Vec::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
      if crate::evaluator::core_eval::holds_argument_at(&head, i) {
        new_parts.push(part.clone());
        continue;
      }
      let traced = trace_at(part, depth)?;
      if !traced.entries.is_empty() {
        entries.push(Entry::Part(traced.entries));
      }
      new_parts.push(traced.result);
    }
    if !entries.is_empty() {
      current = with_parts(e, &head, new_parts);
    }
  }
  let had_parts = !entries.is_empty();

  if depth < MAX_CHAIN
    && let Some(next) = rewrite_once(&current)?
  {
    entries.push(Entry::Step(current));
    return follow(entries, &next, depth);
  }
  let result = evaluate_expr_to_expr(&current)?;
  if !same(&result, &current) {
    entries.push(Entry::Step(current));
    entries.push(Entry::Step(result.clone()));
  } else if had_parts {
    entries.push(Entry::Step(current));
  }
  Ok(Traced { entries, result })
}

/// `a/b` is `a b^(-1)`, whose second factor is a part of its own:
/// `x/6` goes by way of `{6^(-1), 1/6}`.
fn trace_quotient(
  left: &Expr,
  right: &Expr,
  depth: usize,
) -> Result<Traced, InterpreterError> {
  let mut entries = Vec::new();
  let above = trace_at(left, depth)?;
  if !above.entries.is_empty() {
    entries.push(Entry::Part(above.entries));
  }
  let below = trace_at(right, depth)?;
  let inverse = crate::helpers::pow2(below.result.clone(), Expr::Integer(-1));
  let value = evaluate_expr_to_expr(&inverse)?;
  let mut part = Vec::new();
  let has_steps = !below.entries.is_empty();
  if has_steps {
    part.push(Entry::Part(below.entries));
  }
  let number = crate::functions::math_ast::expr_to_rational(&value).is_some();
  if number || has_steps {
    part.push(Entry::Step(inverse.clone()));
  }
  if number {
    part.push(Entry::Step(value));
  }
  if !part.is_empty() {
    entries.push(Entry::Part(part));
  }
  let current = crate::helpers::div2(above.result, below.result);
  let result = evaluate_expr_to_expr(&current)?;
  if number || !same(&result, &current) {
    entries.push(Entry::Step(current));
    entries.push(Entry::Step(result.clone()));
  } else if !entries.is_empty() {
    entries.push(Entry::Step(current));
  }
  Ok(Traced { entries, result })
}

/// `a; b; c`: each statement in turn, then the value of the last one.
fn trace_statements(
  e: &Expr,
  statements: &[Expr],
) -> Result<Traced, InterpreterError> {
  let mut entries = vec![Entry::Step(e.clone())];
  let mut result = id_expr("Null");
  for statement in statements {
    let traced = trace(statement)?;
    if !traced.entries.is_empty() {
      entries.push(Entry::Part(traced.entries));
    }
    result = traced.result;
  }
  entries.push(Entry::Step(result.clone()));
  Ok(Traced { entries, result })
}

/// The head and the arguments of a call in whichever form it is stored.
/// `None` for an atom, and for the forms that are only evaluated as a whole.
fn call_parts(e: &Expr) -> Option<(String, Vec<Expr>)> {
  match e {
    Expr::FunctionCall { name, args } => Some((name.clone(), args.to_vec())),
    Expr::List(items) => Some(("List".to_string(), items.to_vec())),
    Expr::BinaryOp { op, left, right }
      if matches!(
        op,
        crate::syntax::BinaryOperator::Plus
          | crate::syntax::BinaryOperator::Times
          | crate::syntax::BinaryOperator::Power
      ) =>
    {
      let head = crate::evaluator::pattern_matching::get_expr_head(e);
      let mut parts = Vec::new();
      // `a + b + c` is a single sum of three terms.
      fn collect(
        e: &Expr,
        op: crate::syntax::BinaryOperator,
        parts: &mut Vec<Expr>,
      ) {
        match e {
          Expr::BinaryOp {
            op: inner,
            left,
            right,
          } if *inner == op
            && !matches!(op, crate::syntax::BinaryOperator::Power) =>
          {
            collect(left, op, parts);
            collect(right, op, parts);
          }
          _ => parts.push(e.clone()),
        }
      }
      collect(left, *op, &mut parts);
      if matches!(op, crate::syntax::BinaryOperator::Power) {
        parts.push((**right).clone());
      } else {
        collect(right, *op, &mut parts);
      }
      Some((head, parts))
    }
    Expr::Comparison {
      operands,
      operators,
    } if !operators.is_empty() => Some((
      crate::evaluator::pattern_matching::get_expr_head(e),
      operands.clone(),
    )),
    Expr::ReplaceAll { expr, rules } => Some((
      "ReplaceAll".to_string(),
      vec![(**expr).clone(), (**rules).clone()],
    )),
    _ => None,
  }
}

/// `e` with its parts, as `call_parts` gives them, replaced.
fn with_parts(e: &Expr, head: &str, parts: Vec<Expr>) -> Expr {
  match e {
    Expr::List(_) => Expr::List(parts.into()),
    Expr::Comparison { operators, .. } => Expr::Comparison {
      operands: parts,
      operators: operators.clone(),
    },
    Expr::ReplaceAll { .. } if parts.len() == 2 => {
      let mut parts = parts.into_iter();
      match (parts.next(), parts.next()) {
        (Some(expr), Some(rules)) => Expr::ReplaceAll {
          expr: Box::new(expr),
          rules: Box::new(rules),
        },
        _ => e.clone(),
      }
    }
    _ => call(head, parts),
  }
}
