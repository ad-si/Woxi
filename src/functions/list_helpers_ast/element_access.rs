#[allow(unused_imports)]
use super::utilities::*;
use super::*;

/// Decompose a BinaryOp or UnaryOp expression into canonical Wolfram
/// (head_name, args) form so that First/Rest/Part/etc. can operate on them.
///
/// Returns None for atoms and already-handled types (List, FunctionCall).
/// Flatten a chained binary operator (Plus/Times/And/Or/StringJoin/Alternatives)
/// into its full n-ary argument list. e.g. `(((1+2)+3)+4)` → `[1, 2, 3, 4]`.
fn flatten_assoc_binop(
  op: BinaryOperator,
  left: &Expr,
  right: &Expr,
) -> Vec<Expr> {
  let mut out = flatten_assoc_one(op, left);
  out.extend(flatten_assoc_one(op, right));
  out
}

fn flatten_assoc_one(op: BinaryOperator, expr: &Expr) -> Vec<Expr> {
  if let Expr::BinaryOp {
    op: inner_op,
    left,
    right,
  } = expr
    && *inner_op == op
  {
    flatten_assoc_binop(op, left, right)
  } else {
    vec![expr.clone()]
  }
}

pub fn expr_to_head_args(expr: &Expr) -> Option<(String, Vec<Expr>)> {
  // The infinities are `DirectedInfinity` calls: `-Infinity` is
  // `DirectedInfinity[-1]`, not `Times[-1, Infinity]`.
  if let Some(children) = crate::functions::expr_form::infinity_children(expr) {
    return Some(("DirectedInfinity".to_string(), children));
  }
  match expr {
    Expr::BinaryOp { op, left, right } => {
      let (head, args) = match op {
        BinaryOperator::Plus => (
          "Plus",
          flatten_assoc_binop(BinaryOperator::Plus, left, right),
        ),
        BinaryOperator::Minus => {
          // a - b  =  Plus[a, Times[-1, b]]
          let neg_right = neg(*right.clone());
          // Still flatten any further chained Plus on the left.
          let mut args = flatten_assoc_one(BinaryOperator::Plus, left.as_ref());
          args.push(neg_right);
          ("Plus", args)
        }
        BinaryOperator::Times => (
          "Times",
          flatten_assoc_binop(BinaryOperator::Times, left, right),
        ),
        BinaryOperator::Divide => {
          // a / b  =  Times[a, Power[b, -1]]
          let inv_right = pow(*right.clone(), Expr::Integer(-1));
          let mut args =
            flatten_assoc_one(BinaryOperator::Times, left.as_ref());
          args.push(inv_right);
          ("Times", args)
        }
        BinaryOperator::Power => ("Power", vec![*left.clone(), *right.clone()]),
        BinaryOperator::And => {
          ("And", flatten_assoc_binop(BinaryOperator::And, left, right))
        }
        BinaryOperator::Or => {
          ("Or", flatten_assoc_binop(BinaryOperator::Or, left, right))
        }
        BinaryOperator::StringJoin => (
          "StringJoin",
          flatten_assoc_binop(BinaryOperator::StringJoin, left, right),
        ),
        BinaryOperator::Alternatives => (
          "Alternatives",
          flatten_assoc_binop(BinaryOperator::Alternatives, left, right),
        ),
      };
      Some((head.to_string(), args))
    }
    Expr::UnaryOp { op, operand } => match op {
      UnaryOperator::Minus => Some((
        "Times".to_string(),
        vec![Expr::Integer(-1), *operand.clone()],
      )),
      UnaryOperator::Not => Some(("Not".to_string(), vec![*operand.clone()])),
    },
    // Function[x, body] / Function[{x, y}, body] are ordinary expressions
    // whose parts are the parameter spec and the body.
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      let spec = if params.len() == 1 && !*bracketed {
        Expr::Identifier(params[0].clone())
      } else {
        Expr::List(
          params
            .iter()
            .map(|p| Expr::Identifier(p.clone()))
            .collect::<Vec<_>>()
            .into(),
        )
      };
      Some(("Function".to_string(), vec![spec, *body.clone()]))
    }
    Expr::Function { body } => {
      Some(("Function".to_string(), vec![*body.clone()]))
    }
    Expr::Rule {
      pattern,
      replacement,
    } => Some((
      "Rule".to_string(),
      vec![*pattern.clone(), *replacement.clone()],
    )),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some((
      "RuleDelayed".to_string(),
      vec![*pattern.clone(), *replacement.clone()],
    )),
    Expr::Comparison {
      operands,
      operators,
    } => Some(crate::syntax::comparison_head_and_args(operands, operators)),
    // `#n` / `##n` are the compounds `Slot[n]` / `SlotSequence[n]`, and
    // `x_h` is `Pattern[x, Blank[h]]`.
    Expr::Slot(_) | Expr::SlotSequence(_) | Expr::Pattern { .. } => {
      match &crate::functions::list_helpers_ast::sorting::slot_as_call(expr)? {
        Expr::FunctionCall { name, args } => {
          Some((name.clone(), args.to_vec()))
        }
        _ => None,
      }
    }
    // An unevaluated part `a[[i, j]]` is the call `Part[a, i, j]`.
    Expr::Part { .. } => {
      match crate::functions::expr_form::decompose_expr(expr) {
        crate::functions::expr_form::ExprForm::Composite { head, children } => {
          Some((head, children))
        }
        crate::functions::expr_form::ExprForm::Atom(_) => None,
      }
    }
    _ => None,
  }
}

/// The arguments of a curried call `f[a][b, …]` — an expression whose head
/// is itself compound.
fn curried_args(expr: &Expr) -> Option<Vec<Expr>> {
  match expr {
    Expr::CurriedCall { args, .. } => Some(args.clone()),
    _ => None,
  }
}

/// AST-based First: return first element of list.
/// First[list] or First[list, default] - returns default if list is empty.
/// Emit `<F>::normal: Nonatomic expression expected at position 1 in
/// <F>[expr].` for First/Last/Rest/Most applied to an atom.
fn nonatomic_message(fname: &str, expr: &Expr) {
  crate::functions::list_helpers_ast::sorting::emit_nonatomic_normal_message(
    fname,
    std::slice::from_ref(expr),
  );
}

/// Short-circuit for the FunctionCall-shaped atoms (Rational, Complex —
/// AtomQ[5/3] = True): element access must not read their internal
/// arguments. Returns the unevaluated call (or the default when given),
/// emitting `::normal` like any other atom.
fn atomic_arg_result(
  fname: &str,
  list: &Expr,
  default: Option<&Expr>,
) -> Option<Result<Expr, InterpreterError>> {
  // `x_?t` is `PatternTest[x_, t]`, `x_:v` is `Optional[x_, v]`.
  let parts = match list {
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => Some((
      Expr::Pattern {
        name: name.clone(),
        head: head.clone(),
        blank_type: *blank_type,
      },
      test.as_ref().clone(),
    )),
    Expr::PatternOptional {
      name,
      head,
      default: Some(value),
    } => Some((
      Expr::Pattern {
        name: name.clone(),
        head: head.clone(),
        blank_type: 1,
      },
      value.as_ref().clone(),
    )),
    _ => None,
  };
  if let Some((pattern, second)) = parts {
    return match fname {
      "First" => Some(Ok(pattern)),
      "Last" => Some(Ok(second)),
      _ => None,
    };
  }
  if !crate::functions::list_helpers_ast::sorting::is_atomic_arg(list) {
    return None;
  }
  if let Some(d) = default {
    return Some(Ok(d.clone()));
  }
  nonatomic_message(fname, list);
  Some(Ok(call1(fname, list.clone())))
}

/// If `expr` is a one-dimensional SparseArray, return its dense vector form
/// so element access yields the scalar entry at each position. Returns None
/// for higher-rank SparseArrays (whose sub-arrays stay sparse) or non-sparse
/// expressions.
fn dense_1d_sparse(expr: &Expr) -> Option<Expr> {
  if let Expr::FunctionCall { name, args: sa } = expr
    && name == "SparseArray"
    && sa.len() == 4
    && matches!(&sa[1], Expr::List(d) if d.len() == 1)
  {
    let dense =
      crate::functions::list_helpers_ast::sparse_array_ast(sa).ok()?;
    if matches!(&dense, Expr::List(_)) {
      return Some(dense);
    }
  }
  None
}

pub fn first_ast(
  list: &Expr,
  default: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  if let Some(dense) = dense_1d_sparse(list) {
    return first_ast(&dense, default);
  }
  // A rendered graphic is a sequence over its symbolic form, so
  // `First[Plot[…]]` is the plot's primitives — the way a Demonstration
  // reuses a curve as a drawable shape.
  if let Some(symbolic) =
    crate::evaluator::part_extraction::graphics_symbolic_form(list)
  {
    return first_ast(&symbolic, default);
  }
  if let Some(res) = atomic_arg_result("First", list, default) {
    return res;
  }
  match list {
    Expr::Association(pairs) => {
      if pairs.is_empty() {
        if let Some(d) = default {
          return Ok(d.clone());
        }
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "First::nofirst: ",
          list,
          " has zero length and no first element.",
        ));
        return Ok(call1("First", list.clone()));
      }
      Ok(pairs[0].1.clone())
    }
    Expr::List(items) => {
      if items.is_empty() {
        if let Some(d) = default {
          Ok(d.clone())
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "First::nofirst: ",
            list,
            " has zero length and no first element.",
          ));
          Ok(call1("First", list.clone()))
        }
      } else {
        Ok(items[0].clone())
      }
    }
    Expr::FunctionCall { name, args } => {
      // NumericArray / ByteArray wrap a single list payload that should be
      // indexed as if it were the sequence itself. The 2-arg
      // `NumericArray[list, dtype]` form is what the dispatcher emits;
      // re-wrap a nested list element so multi-dim arrays return a typed
      // sub-array (`First[NumericArray[<2,2>, …]] → NumericArray[<2>, …]`).
      if (name == "NumericArray" || name == "ByteArray")
        && (args.len() == 1 || args.len() == 2)
        && let Expr::List(items) = &args[0]
      {
        if items.is_empty() {
          if let Some(d) = default {
            return Ok(d.clone());
          }
        } else {
          let elem = items[0].clone();
          if name == "NumericArray"
            && args.len() == 2
            && matches!(elem, Expr::List(_))
          {
            return Ok(call("NumericArray", vec![elem, args[1].clone()]));
          }
          return Ok(elem);
        }
      }
      if args.is_empty() {
        if let Some(d) = default {
          Ok(d.clone())
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "First::nofirst: ",
            list,
            " has zero length and no first element.",
          ));
          Ok(call1("First", list.clone()))
        }
      } else {
        Ok(args[0].clone())
      }
    }
    _ => {
      // Try decomposing BinaryOp/UnaryOp (and a curried `f[a][b, …]`, whose
      // head is itself an expression) to canonical form
      if let Some(args) = curried_args(list)
        .or_else(|| expr_to_head_args(list).map(|(_, args)| args))
      {
        if args.is_empty() {
          if let Some(d) = default {
            return Ok(d.clone());
          }
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "First::nofirst: ",
            list,
            " has zero length and no first element.",
          ));
          return Ok(call1("First", list.clone()));
        }
        return Ok(args[0].clone());
      }
      if let Some(d) = default {
        Ok(d.clone())
      } else {
        nonatomic_message("First", list);
        Ok(call1("First", list.clone()))
      }
    }
  }
}

/// AST-based Last: return last element of list.
/// Last[list] or Last[list, default] - returns default if list is empty.
pub fn last_ast(
  list: &Expr,
  default: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  if let Some(dense) = dense_1d_sparse(list) {
    return last_ast(&dense, default);
  }
  if let Some(symbolic) =
    crate::evaluator::part_extraction::graphics_symbolic_form(list)
  {
    return last_ast(&symbolic, default);
  }
  if let Some(res) = atomic_arg_result("Last", list, default) {
    return res;
  }
  match list {
    Expr::Association(pairs) => {
      if pairs.is_empty() {
        if let Some(d) = default {
          return Ok(d.clone());
        }
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Last::nolast: ",
          list,
          " has zero length and no last element.",
        ));
        return Ok(call1("Last", list.clone()));
      }
      Ok(pairs[pairs.len() - 1].1.clone())
    }
    Expr::List(items) => {
      if items.is_empty() {
        if let Some(d) = default {
          Ok(d.clone())
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Last::nolast: ",
            list,
            " has zero length and no last element.",
          ));
          Ok(call1("Last", list.clone()))
        }
      } else {
        Ok(items[items.len() - 1].clone())
      }
    }
    Expr::FunctionCall { name, args } => {
      // NumericArray / ByteArray wrap a single list payload that should be
      // indexed as if it were the sequence itself. Mirrors the First handler
      // above — the 2-arg `NumericArray[list, dtype]` form re-wraps nested
      // list results so `Last[NumericArray[<2,2>, …]]` returns a typed
      // sub-array.
      if (name == "NumericArray" || name == "ByteArray")
        && (args.len() == 1 || args.len() == 2)
        && let Expr::List(items) = &args[0]
      {
        if items.is_empty() {
          if let Some(d) = default {
            return Ok(d.clone());
          }
        } else {
          let elem = items[items.len() - 1].clone();
          if name == "NumericArray"
            && args.len() == 2
            && matches!(elem, Expr::List(_))
          {
            return Ok(call("NumericArray", vec![elem, args[1].clone()]));
          }
          return Ok(elem);
        }
      }
      if args.is_empty() {
        if let Some(d) = default {
          Ok(d.clone())
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Last::nolast: ",
            list,
            " has zero length and no last element.",
          ));
          Ok(call1("Last", list.clone()))
        }
      } else {
        Ok(args[args.len() - 1].clone())
      }
    }
    _ => {
      // Try decomposing BinaryOp/UnaryOp (or a curried call) to canonical
      // form
      if let Some(args) = curried_args(list)
        .or_else(|| expr_to_head_args(list).map(|(_, args)| args))
      {
        if args.is_empty() {
          if let Some(d) = default {
            return Ok(d.clone());
          }
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Last::nolast: ",
            list,
            " has zero length and no last element.",
          ));
          return Ok(call1("Last", list.clone()));
        }
        return Ok(args[args.len() - 1].clone());
      }
      if let Some(d) = default {
        Ok(d.clone())
      } else {
        nonatomic_message("Last", list);
        Ok(call1("Last", list.clone()))
      }
    }
  }
}

/// AST-based Rest: return all but first element.
pub fn rest_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  if let Some(res) = atomic_arg_result("Rest", list, None) {
    return res;
  }
  let norest = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Rest::norest: Cannot take Rest of expression ",
      list,
      " with length zero.",
    ));
    Ok(call1("Rest", list.clone()))
  };
  match list {
    Expr::Association(pairs) => {
      if pairs.is_empty() {
        norest()
      } else {
        Ok(Expr::Association(pairs[1..].to_vec()))
      }
    }
    Expr::List(items) => {
      if items.is_empty() {
        norest()
      } else {
        Ok(Expr::List(items[1..].to_vec().into()))
      }
    }
    Expr::FunctionCall { name, args } => {
      if args.is_empty() {
        norest()
      } else {
        // Evaluate so e.g. Times[x] reduces to x
        crate::evaluator::evaluate_function_call_ast(name, &args[1..])
      }
    }
    Expr::CurriedCall { func, args } => {
      if args.is_empty() {
        norest()
      } else {
        crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
          func: func.clone(),
          args: args[1..].to_vec(),
        })
      }
    }
    _ => {
      // Try decomposing BinaryOp/UnaryOp to canonical form
      if let Some((head, args)) = expr_to_head_args(list) {
        if args.is_empty() {
          return norest();
        }
        // Evaluate so e.g. Times[x] reduces to x
        return crate::evaluator::evaluate_function_call_ast(&head, &args[1..]);
      }
      nonatomic_message("Rest", list);
      Ok(call1("Rest", list.clone()))
    }
  }
}

/// AST-based Most: return all but last element.
pub fn most_ast(list: &Expr) -> Result<Expr, InterpreterError> {
  if let Some(res) = atomic_arg_result("Most", list, None) {
    return res;
  }
  let nomost = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Most::nomost: Cannot take Most of expression ",
      list,
      " with length zero.",
    ));
    Ok(call1("Most", list.clone()))
  };
  match list {
    Expr::Association(pairs) => {
      if pairs.is_empty() {
        nomost()
      } else {
        Ok(Expr::Association(pairs[..pairs.len() - 1].to_vec()))
      }
    }
    Expr::List(items) => {
      if items.is_empty() {
        nomost()
      } else {
        Ok(Expr::List(items[..items.len() - 1].to_vec().into()))
      }
    }
    Expr::FunctionCall { name, args } => {
      if args.is_empty() {
        nomost()
      } else {
        crate::evaluator::evaluate_function_call_ast(
          name,
          &args[..args.len() - 1],
        )
      }
    }
    Expr::CurriedCall { func, args } => {
      if args.is_empty() {
        nomost()
      } else {
        crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
          func: func.clone(),
          args: args[..args.len() - 1].to_vec(),
        })
      }
    }
    _ => {
      // Try decomposing BinaryOp/UnaryOp to canonical form
      if let Some((head, args)) = expr_to_head_args(list) {
        if args.is_empty() {
          return nomost();
        }
        return crate::evaluator::evaluate_function_call_ast(
          &head,
          &args[..args.len() - 1],
        );
      }
      nonatomic_message("Most", list);
      Ok(call1("Most", list.clone()))
    }
  }
}

/// Emit the Take::take / Drop::drop message for an invalid position range.
/// The 0-based positions `{start, end, step}` picks from a list of `len`
/// elements, as Take and Drop read the spec, or `None` when it does not fit
/// the list (which they report). Negative endpoints count from the end. A
/// range whose end sits right before its start (in the step's direction) is
/// empty; an empty span may
/// sit one past either end — `Take[list, {n + 1, -1}]` on a list of n
/// elements is `{}`, which is how a quicksort partition asks for
/// "everything after the last pivot".
pub(crate) fn step_range_positions(
  len: i128,
  start: i128,
  end: i128,
  step: i128,
) -> Option<Vec<usize>> {
  if step == 0 {
    return None;
  }
  // A start of 0 counts from the end, as `-0`, for a positive step: it is
  // one past the last element, where only the empty span can begin
  // (`Take[{a}, {0, -1}]`, `Take[{a}, {0, 1}]` and `Drop[{}, {0}]` are fine,
  // `Take[{a}, {0}]` is not).
  let real_start = if start < 0 || (start == 0 && step > 0) {
    len + start + 1
  } else {
    start
  };
  let real_end = if end < 0 { len + end + 1 } else { end };
  // Empty when the end sits right before the start in the step's
  // direction, whatever the step's size: {4, 3, 2} and {5, 6, -2} take
  // nothing, {4, 2, 2} and {4, 6, -2} do not fit.
  let adjacent_empty = real_end == real_start - step.signum();
  let in_range =
    real_start >= 1 && real_end >= 1 && real_start <= len && real_end <= len;
  // The empty span sits one past the end its step points away from:
  // {n + 1, n} for a positive step, {n, n + 1} for a negative one
  // (`Take[Range[6], {6, 7, -1}]` is `{}`).
  let empty_in_range = if step > 0 {
    real_start >= 1 && real_start <= len + 1 && real_end >= 0 && real_end <= len
  } else {
    // … and one before the start for a negative one, where only a negative
    // start can point: `Take[{a}, {-2, 1, -1}]` is `{}`, `{0, 1, -1}` is no
    // span.
    (real_start >= 1 || (start < 0 && real_start == 0))
      && real_start <= len
      && real_end <= len + 1
  };
  let proper = (step > 0 && real_end >= real_start)
    || (step < 0 && real_end <= real_start);
  if !((in_range && proper) || (adjacent_empty && (in_range || empty_in_range)))
  {
    return None;
  }
  let mut positions = Vec::new();
  let mut i = real_start;
  while (step > 0 && i <= real_end) || (step < 0 && i >= real_end) {
    positions.push((i - 1) as usize);
    i += step;
  }
  Some(positions)
}

pub(crate) fn take_drop_message(
  fname: &str,
  from: i128,
  to: i128,
  list: &Expr,
) {
  let (tag, verb) = if fname == "Take" {
    ("take", "take")
  } else {
    ("drop", "drop")
  };
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{fname}::{tag}: Cannot {verb} positions {from} through {to} in "),
    list,
    ".",
  ));
}

/// The (from, to) display range of a Take/Drop spec, for messages.
/// The count carried by a valid `UpTo[n]` wrapper: a non-negative
/// integer, or effectively unbounded for `UpTo[Infinity]`.
pub(crate) fn upto_count(e: &Expr) -> Option<i128> {
  if let Expr::FunctionCall { name, args } = e
    && name == "UpTo"
    && args.len() == 1
  {
    return match &args[0] {
      Expr::Integer(v) if *v >= 0 => Some(*v),
      Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
        Some(i128::MAX)
      }
      Expr::FunctionCall { name: dn, args: da }
        if dn == "DirectedInfinity"
          && da.len() == 1
          && matches!(&da[0], Expr::Integer(1)) =>
      {
        Some(i128::MAX)
      }
      _ => None,
    };
  }
  None
}

/// Whether an expression has the shape of a valid Take/Drop sequence
/// specification: ±n, All, None, UpTo[n], {i}, {i, j} or {i, j, s} with
/// machine-sized integer entries, a nonzero step, and UpTo allowed for
/// the i/j endpoints. Used to decide when to emit Take::seqs/Drop::seqs.
pub fn seq_spec_shape_ok(spec: &Expr) -> bool {
  const M: i128 = i64::MAX as i128;
  let machine =
    |e: &Expr| matches!(e, Expr::Integer(v) if (-M..=M).contains(v));
  let endpoint = |e: &Expr| machine(e) || upto_count(e).is_some();
  match spec {
    Expr::Identifier(s) if s == "All" || s == "None" => true,
    e if machine(e) || upto_count(e).is_some() => true,
    Expr::List(parts) => match parts.as_slice() {
      // The empty spec `{}` is the empty range: Take takes nothing, Drop
      // drops nothing.
      [] => true,
      [i] => machine(i),
      [i, j] => endpoint(i) && endpoint(j),
      [i, j, s] => {
        endpoint(i)
          && endpoint(j)
          && machine(s)
          && !matches!(s, Expr::Integer(0))
      }
      _ => false,
    },
    // A Span (i;;j;;k) is a valid sequence spec; its bounds may be machine
    // integers or `All`, and a step must be a nonzero machine integer. It is
    // converted to the equivalent list form by take_ast/drop_ast.
    Expr::FunctionCall { name, args } if name == "Span" => {
      let bound =
        |e: &Expr| machine(e) || matches!(e, Expr::Identifier(s) if s == "All");
      match args.as_slice() {
        [i, j] => bound(i) && bound(j),
        [i, j, s] => {
          bound(i) && bound(j) && machine(s) && !matches!(s, Expr::Integer(0))
        }
        _ => false,
      }
    }
    _ => false,
  }
}

fn spec_range(n: &Expr) -> Option<(i128, i128)> {
  match n {
    Expr::Integer(v) if *v >= 0 => Some((1, *v)),
    Expr::FunctionCall { name, args } if name == "UpTo" => match &args[..] {
      [Expr::Integer(v)] if *v >= 0 => Some((1, *v)),
      _ => None,
    },
    Expr::Identifier(s) if s == "None" => Some((1, 0)),
    Expr::Identifier(s) if s == "All" => Some((1, -1)),
    Expr::Integer(v) => Some((*v, -1)),
    Expr::List(spec) => {
      let nums: Option<Vec<i128>> =
        spec.iter().map(super::utilities::expr_to_i128).collect();
      match nums.as_deref() {
        Some([i]) => Some((*i, *i)),
        Some([i, j] | [i, j, _]) => Some((*i, *j)),
        _ => None,
      }
    }
    _ => None,
  }
}

/// Multi-dimensional Take: `Take[list, spec1, spec2, …]`.
pub fn take_multi_ast(
  list: &Expr,
  specs: &[Expr],
) -> Result<Expr, InterpreterError> {
  if specs.is_empty() {
    return Ok(list.clone());
  }

  // Apply the first spec at this level
  let result = take_ast(list, &specs[0])?;

  // If there are more specs, apply them recursively to each element
  if specs.len() == 1 {
    return Ok(result);
  }
  // A refused first take leaves the whole call as written.
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Take") {
    let mut all = vec![list.clone()];
    all.extend(specs.iter().cloned());
    return Ok(call("Take", all));
  }

  // The first part whose take is refused leaves the whole call as written.
  let take_parts =
    |items: &[Expr]| -> Result<Option<Vec<Expr>>, InterpreterError> {
      let mut taken = Vec::with_capacity(items.len());
      for item in items {
        let part = take_multi_ast(item, &specs[1..])?;
        if matches!(&part, Expr::FunctionCall { name, .. } if name == "Take") {
          return Ok(None);
        }
        taken.push(part);
      }
      Ok(Some(taken))
    };
  let refused = || {
    let mut all = vec![list.clone()];
    all.extend(specs.iter().cloned());
    call("Take", all)
  };
  Ok(match &result {
    Expr::List(items) => {
      take_parts(items)?.map_or_else(refused, |parts| Expr::List(parts.into()))
    }
    Expr::FunctionCall { name, args } if name != "SparseArray" => {
      take_parts(args)?.map_or_else(refused, |parts| Expr::FunctionCall {
        name: name.clone(),
        args: parts.into(),
      })
    }
    Expr::Association(pairs) => {
      let (keys, values): (Vec<Expr>, Vec<Expr>) =
        pairs.iter().cloned().unzip();
      take_parts(&values)?.map_or_else(refused, |parts| {
        Expr::Association(keys.into_iter().zip(parts).collect())
      })
    }
    _ => result,
  })
}

/// Convert a `Span[i, j]` / `Span[i, j, k]` sequence spec into the equivalent
/// `{i, j}` / `{i, j, k}` list form that Take/Drop understand. A missing/`All`
/// start becomes 1 and a missing/`All` end becomes -1. Returns None for a
/// non-Span or a symbolic (non-integer) bound.
fn span_to_take_spec(span: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = span else {
    return None;
  };
  if name != "Span" || !(args.len() == 2 || args.len() == 3) {
    return None;
  }
  let bound = |e: &Expr, all_default: i128| -> Option<Expr> {
    match e {
      Expr::Integer(_) => Some(e.clone()),
      Expr::Identifier(s) if s == "All" => Some(Expr::Integer(all_default)),
      _ => None,
    }
  };
  let mut spec = vec![bound(&args[0], 1)?, bound(&args[1], -1)?];
  if args.len() == 3 {
    match &args[2] {
      Expr::Integer(_) => spec.push(args[2].clone()),
      _ => return None,
    }
  }
  Some(Expr::List(spec.into()))
}

/// AST-based Take: take the first `n` elements. Returns unevaluated if `n`
/// exceeds the list length (so the fallback path can emit the error).
fn take_ast(list: &Expr, n: &Expr) -> Result<Expr, InterpreterError> {
  // Normalize a nested Alternatives chain (`a | b | c`) into a flat
  // Alternatives[a, b, c] so Take sees all operands as siblings, matching WS.
  if let Some(flat) = crate::evaluator::flatten_alternatives_binop(list) {
    return take_ast(&flat, n);
  }
  // Handle All: return the list unchanged
  if matches!(n, Expr::Identifier(name) if name == "All") {
    return Ok(list.clone());
  }
  // A Span spec (i;;j;;k) maps onto the {i, j, k} list form; a take it
  // refuses keeps the span as it was written.
  if let Some(spec) = span_to_take_spec(n) {
    let result = take_ast(list, &spec)?;
    if let Expr::FunctionCall { name, args } = &result
      && name == "Take"
      && args.len() == 2
    {
      return Ok(call("Take", vec![args[0].clone(), n.clone()]));
    }
    return Ok(result);
  }

  // Handle associations: Take on values, reconstruct association
  if let Expr::Association(pairs) = list {
    let rules: Vec<Expr> = pairs
      .iter()
      .map(|(k, v)| rule_expr(k.clone(), v.clone()))
      .collect();
    let entries = Expr::List(rules.into());
    let result = crate::quietly(|| take_ast(&entries, n))?;
    if matches!(&result, Expr::FunctionCall { name, .. } if name == "Take") {
      if let Some((from, to)) = spec_range(n) {
        take_drop_message("Take", from, to, list);
      }
      return Ok(call("Take", vec![list.clone(), n.clone()]));
    }
    // Convert result back to association
    if let Expr::List(items) = &result {
      let mut new_pairs = Vec::new();
      for item in items {
        match item {
          Expr::Rule {
            pattern,
            replacement,
          }
          | Expr::RuleDelayed {
            pattern,
            replacement,
          } => {
            new_pairs.push((*pattern.clone(), *replacement.clone()));
          }
          _ => return Ok(result.clone()),
        }
      }
      return Ok(Expr::Association(new_pairs));
    }
    return Ok(result);
  }

  let (items, head): (&[Expr], Option<&str>) = match list {
    Expr::List(items) => (items.as_slice(), None),
    // A rational and a complex number are atoms, not the `Rational[n, d]`
    // and `Plus[…]` they are stored as, so they fall through to the message.
    Expr::FunctionCall { name: h, args }
      if !crate::evaluator::part_extraction::is_atomic_number_expr(list) =>
    {
      (args.as_slice(), Some(h.as_str()))
    }
    _ => {
      if let Some((from, to)) = spec_range(n) {
        take_drop_message("Take", from, to, list);
      }
      return Ok(call("Take", vec![list.clone(), n.clone()]));
    }
  };

  // Helper to wrap result in the original head.
  let wrap = |v: Vec<Expr>| -> Expr {
    match head {
      Some(h) => call(h, v),
      None => Expr::List(v.into()),
    }
  };

  // An empty sequence spec `{}` is the empty range: Take takes nothing.
  if matches!(n, Expr::List(spec) if spec.is_empty()) {
    return Ok(wrap(Vec::new()));
  }

  // Handle None: an empty take
  if matches!(n, Expr::Identifier(name) if name == "None") {
    return Ok(wrap(Vec::new()));
  }

  // Handle Take[list, {start, end}] and Take[list, {start, end, step}]
  if let Expr::List(spec) = n {
    // `{k}` is the one-position range `{k, k}`.
    let spec: &[Expr] = match spec.as_slice() {
      [k] => &[k.clone(), k.clone()],
      _ => spec,
    };
    if spec.len() >= 2 {
      let len = items.len() as i128;
      // UpTo[k] endpoints clamp to the list length.
      let endpoint = |e: &Expr| -> Option<i128> {
        upto_count(e)
          .map(|k| k.min(len))
          .or_else(|| expr_to_i128(e))
      };
      if let (Some(start), Some(end)) = (endpoint(&spec[0]), endpoint(&spec[1]))
      {
        let step = if spec.len() == 3 {
          expr_to_i128(&spec[2]).unwrap_or(1)
        } else {
          1
        };
        if let Some(positions) = step_range_positions(len, start, end, step) {
          return Ok(wrap(
            positions.into_iter().map(|i| items[i].clone()).collect(),
          ));
        }
        if step != 0 {
          let written = |e: &Expr, at: i128| upto_count(e).unwrap_or(at);
          take_drop_message(
            "Take",
            written(&spec[0], start),
            written(&spec[1], end),
            list,
          );
          return Ok(call("Take", vec![list.clone(), n.clone()]));
        }
      }
    }
    return Ok(call("Take", vec![list.clone(), n.clone()]));
  }

  // Handle UpTo[n]: take up to n elements (clamp to list length)
  if let Some(max_count) = upto_count(n) {
    let actual = max_count.min(items.len() as i128) as usize;
    return Ok(wrap(items[..actual].to_vec()));
  }

  let Some(count) = expr_to_i128(n) else {
    return Ok(call("Take", vec![list.clone(), n.clone()]));
  };

  let len = items.len() as i128;
  if count >= 0 {
    if count > len {
      // Print warning to stderr and return unevaluated
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("Take::take: Cannot take positions 1 through {count} in "),
        list,
        ".",
      ));
      return Ok(call("Take", vec![list.clone(), n.clone()]));
    }
    Ok(wrap(items[..count as usize].to_vec()))
  } else {
    if -count > len {
      // Print warning to stderr and return unevaluated
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("Take::take: Cannot take positions {count} through -1 in "),
        list,
        ".",
      ));
      return Ok(call("Take", vec![list.clone(), n.clone()]));
    }
    Ok(wrap(items[items.len() - (-count) as usize..].to_vec()))
  }
}

/// AST-based Drop: drop first n elements.
pub fn drop_ast(list: &Expr, n: &Expr) -> Result<Expr, InterpreterError> {
  // Normalize a nested Alternatives chain (`a | b | c`) into a flat
  // Alternatives[a, b, c] so Drop sees all operands as siblings, matching WS.
  if let Some(flat) = crate::evaluator::flatten_alternatives_binop(list) {
    return drop_ast(&flat, n);
  }
  // A Span spec (i;;j;;k) maps onto the {i, j, k} list form; a drop it
  // refuses keeps the span as it was written.
  if let Some(spec) = span_to_take_spec(n) {
    let result = drop_ast(list, &spec)?;
    if let Expr::FunctionCall { name, args } = &result
      && name == "Drop"
      && args.len() == 2
    {
      return Ok(call("Drop", vec![args[0].clone(), n.clone()]));
    }
    return Ok(result);
  }
  // Handle associations: convert to rules, apply Drop, convert back
  if let Expr::Association(pairs) = list {
    let rules: Vec<Expr> = pairs
      .iter()
      .map(|(k, v)| rule_expr(k.clone(), v.clone()))
      .collect();
    let result = drop_ast(&Expr::List(rules.into()), n)?;
    if let Expr::List(items) = &result {
      let mut new_pairs = Vec::new();
      for item in items {
        match item {
          Expr::Rule {
            pattern,
            replacement,
          }
          | Expr::RuleDelayed {
            pattern,
            replacement,
          } => {
            new_pairs.push((*pattern.clone(), *replacement.clone()));
          }
          _ => return Ok(result.clone()),
        }
      }
      return Ok(Expr::Association(new_pairs));
    }
    return Ok(result);
  }

  let (items, drop_head): (&[Expr], Option<&str>) = match list {
    Expr::List(items) => (items.as_slice(), None),
    // See `take_ast`: an atomic number keeps its parts to itself.
    Expr::FunctionCall { name: h, args }
      if !crate::evaluator::part_extraction::is_atomic_number_expr(list) =>
    {
      (args.as_slice(), Some(h.as_str()))
    }
    _ => {
      if let Some((from, to)) = spec_range(n) {
        take_drop_message("Drop", from, to, list);
      }
      return Ok(call("Drop", vec![list.clone(), n.clone()]));
    }
  };

  let wrap_drop = |v: Vec<Expr>| -> Expr {
    match drop_head {
      Some(h) => call(h, v),
      None => Expr::List(v.into()),
    }
  };

  let len = items.len() as i128;

  // Handle None (drop nothing) and All (drop everything)
  if matches!(n, Expr::Identifier(name) if name == "None") {
    return Ok(list.clone());
  }
  if matches!(n, Expr::Identifier(name) if name == "All") {
    return Ok(wrap_drop(Vec::new()));
  }
  // An empty sequence spec `{}` drops nothing (used per dimension, e.g.
  // Drop[matrix, {}, {1}] drops only the first column).
  if matches!(n, Expr::List(spec) if spec.is_empty()) {
    return Ok(list.clone());
  }

  // UpTo[k] endpoints clamp to the list length.
  let endpoint = |e: &Expr| -> Option<i128> {
    upto_count(e)
      .map(|k| k.min(len))
      .or_else(|| expr_to_i128(e))
  };

  // Drop[list, {k}], Drop[list, {m, n}] and Drop[list, {m, n, s}]: the
  // positions Take would pick, validated the same way (a zero step was
  // already reported as ::seqs).
  if let Expr::List(spec) = n {
    let bounds = match spec.as_slice() {
      [k] => expr_to_i128(k).map(|k| (k, k, 1)),
      [m, n_end] => endpoint(m).zip(endpoint(n_end)).map(|(m, e)| (m, e, 1)),
      [m, n_end, step] => endpoint(m)
        .zip(endpoint(n_end))
        .zip(expr_to_i128(step))
        .map(|((m, e), s)| (m, e, s)),
      _ => None,
    };
    if let Some((m, n_end, step)) = bounds {
      let Some(positions) = step_range_positions(len, m, n_end, step) else {
        let written =
          |i: usize, at: i128| spec.get(i).and_then(upto_count).unwrap_or(at);
        take_drop_message("Drop", written(0, m), written(1, n_end), list);
        return Ok(call("Drop", vec![list.clone(), n.clone()]));
      };
      let to_drop: std::collections::HashSet<usize> =
        positions.into_iter().collect();
      let result: Vec<Expr> = items
        .iter()
        .enumerate()
        .filter(|(idx, _)| !to_drop.contains(idx))
        .map(|(_, item)| item.clone())
        .collect();
      return Ok(wrap_drop(result));
    }
    return Ok(call("Drop", vec![list.clone(), n.clone()]));
  }

  // Handle UpTo[n]: drop min(n, len) elements from the front.
  if let Some(max_count) = upto_count(n) {
    let drop_count = max_count.min(len) as usize;
    return Ok(wrap_drop(items[drop_count..].to_vec()));
  }

  let Some(count) = expr_to_i128(n) else {
    return Ok(call("Drop", vec![list.clone(), n.clone()]));
  };

  if count.unsigned_abs() > len.unsigned_abs() {
    let (from, to) = if count >= 0 { (1, count) } else { (count, -1) };
    take_drop_message("Drop", from, to, list);
    return Ok(call("Drop", vec![list.clone(), n.clone()]));
  }
  if count >= 0 {
    Ok(wrap_drop(items[count as usize..].to_vec()))
  } else {
    let keep = (len + count) as usize;
    Ok(wrap_drop(items[..keep].to_vec()))
  }
}

/// Drop[list, rows, cols] — 3-argument Drop.
/// When `rows` is `None`, all rows are kept and `cols` is applied to each row.
pub fn drop_multi_ast(
  list: &Expr,
  rows: &Expr,
  cols: &Expr,
) -> Result<Expr, InterpreterError> {
  // Any other head is dropped from the same way, on its argument list, and
  // only the finished expression is evaluated: `Drop[(a + b + c) (t + u +
  // v) (x + y + z), 2, 2]` keeps `Times[Plus[z]]`, which is z.
  if let Expr::FunctionCall { name, args } = list
    && name != "SparseArray"
  {
    // (A range that does not fit is reported for the expression itself.)
    if !matches!(rows, Expr::Identifier(s) if s == "None")
      && matches!(&drop_ast(list, rows)?,
        Expr::FunctionCall { name, .. } if name == "Drop")
    {
      return Ok(call("Drop", vec![list.clone(), rows.clone(), cols.clone()]));
    }
    if let Expr::List(parts) =
      &drop_multi_ast(&Expr::List(args.clone()), rows, cols)?
    {
      return crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
        name: name.clone(),
        args: parts.clone(),
      });
    }
    return Ok(call("Drop", vec![list.clone(), rows.clone(), cols.clone()]));
  }
  // First apply row dropping
  let after_rows = if matches!(rows, Expr::Identifier(s) if s == "None") {
    list.clone()
  } else {
    drop_ast(list, rows)?
  };

  // Then apply column dropping to each element
  if matches!(cols, Expr::Identifier(s) if s == "None") {
    return Ok(after_rows);
  }

  match &after_rows {
    Expr::List(items) => {
      let mut result = Vec::with_capacity(items.len());
      for item in items {
        let part = drop_ast(item, cols)?;
        // The first refused part leaves the whole call as written.
        if matches!(&part, Expr::FunctionCall { name, .. } if name == "Drop") {
          return Ok(call(
            "Drop",
            vec![list.clone(), rows.clone(), cols.clone()],
          ));
        }
        result.push(part);
      }
      Ok(Expr::List(result.into()))
    }
    _ => Ok(call("Drop", vec![list.clone(), rows.clone(), cols.clone()])),
  }
}

/// Whether the integers at the start of a position lead to an association.
fn ends_in_association(list: &Expr, path: &[Expr]) -> bool {
  let steps: Vec<Expr> = path
    .iter()
    .take_while(|p| expr_to_i128(p).is_some())
    .cloned()
    .collect();
  let mut part = vec![list.clone()];
  part.extend(steps);
  matches!(
    crate::quietly(|| {
      crate::evaluator::evaluate_function_call_ast("Part", &part)
    }),
    Ok(Expr::Association(_))
  )
}

/// A single position as the list of parts that `Insert::ins` shows.
fn position_path(pos: &Expr) -> Expr {
  match pos {
    Expr::List(_) => pos.clone(),
    _ => Expr::List(vec![pos.clone()].into()),
  }
}

/// Why nothing can be inserted at a path through an association.
enum InsertFailure {
  MissingKey,
  OutOfRange,
}

/// The failure of inserting at `path` in `subject`, when the path leads
/// through an association or ends in one.
fn insert_path_failure(subject: &Expr, path: &[Expr]) -> Option<InsertFailure> {
  let mut current = subject;
  let mut associated = false;
  for (at, component) in path.iter().enumerate() {
    let last = at + 1 == path.len();
    let key = match component {
      Expr::String(_) => Some(component),
      Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
        Some(&args[0])
      }
      _ => None,
    };
    associated |= matches!(current, Expr::Association(_));
    let part = match (current, key) {
      (Expr::Association(pairs), Some(key)) => {
        let written = expr_to_string(key);
        let Some((_, value)) =
          pairs.iter().find(|(k, _)| expr_to_string(k) == written)
        else {
          return Some(InsertFailure::MissingKey);
        };
        Some(value)
      }
      (_, Some(_)) => return None,
      (subject, None) => {
        let n = expr_to_i128(component)?;
        let parts: Vec<&Expr> = match subject {
          Expr::Association(pairs) => pairs.iter().map(|(_, v)| v).collect(),
          Expr::List(items) => items.iter().collect(),
          Expr::FunctionCall { args, .. } => args.iter().collect(),
          Expr::Integer(_)
          | Expr::Real(_)
          | Expr::String(_)
          | Expr::Identifier(_)
          | Expr::Constant(_) => {
            return associated.then_some(InsertFailure::OutOfRange);
          }
          _ => return None,
        };
        let len = parts.len() as i128;
        // One can insert after the last part as well.
        let reach = len + i128::from(last);
        if n == 0 || n.abs() > reach {
          return associated.then_some(InsertFailure::OutOfRange);
        }
        if last {
          None
        } else {
          let i = if n > 0 { n - 1 } else { len + n };
          Some(parts[i as usize])
        }
      }
    };
    match part {
      Some(part) if !last => current = part,
      _ => return None,
    }
  }
  None
}

/// Insert[list, elem, n] - Insert element at position n (1-indexed).
/// Threads through any non-atomic head, so e.g. Insert[f[a,b], x, 2] returns
/// f[a, x, b].
fn insert_ins_message(path: &[i128], list: &Expr) {
  let pos = format!(
    "{{{}}}",
    path
      .iter()
      .map(std::string::ToString::to_string)
      .collect::<Vec<_>>()
      .join(", ")
  );
  // wolframscript's Insert::ins text has no trailing period
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("Insert::ins: Cannot insert at position {pos} in "),
    list,
    "",
  ));
}

/// Insert `elem` along nested `paths` (lists of part indices; the last
/// index is the insertion point). All positions refer to the original
/// expression. Returns Err(failing_path) on any invalid position.
fn insert_paths(
  expr: &Expr,
  elem: &Expr,
  paths: &[Vec<i128>],
) -> Result<Expr, Vec<i128>> {
  let (items, head): (Vec<Expr>, Option<String>) = match parts_and_head(expr) {
    Some(p) => p,
    None => return Err(paths[0].clone()),
  };
  let len = items.len() as i128;

  // Paths that descend deeper, grouped by their (0-based) first index
  let mut deeper: std::collections::BTreeMap<usize, Vec<Vec<i128>>> =
    std::collections::BTreeMap::default();
  // Insertion indices at this level (0-based slots in the original)
  let mut here: Vec<usize> = Vec::new();
  for path in paths {
    let n = path[0];
    if path.len() == 1 {
      let idx = if n > 0 {
        if n - 1 > len {
          return Err(path.clone());
        }
        (n - 1) as usize
      } else if n < 0 {
        if n < -(len + 1) {
          return Err(path.clone());
        }
        (len + 1 + n) as usize
      } else {
        return Err(path.clone());
      };
      here.push(idx);
    } else {
      // Part index for descent
      let idx = if n > 0 {
        if n > len {
          return Err(path.clone());
        }
        (n - 1) as usize
      } else if n < 0 {
        if -n > len {
          return Err(path.clone());
        }
        (len + n) as usize
      } else {
        return Err(path.clone());
      };
      deeper.entry(idx).or_default().push(path[1..].to_vec());
    }
  }

  let mut result = items;
  // Recurse first (uses original child contents), tracking failures with
  // the full path restored
  for (idx, sub_paths) in &deeper {
    match insert_paths(&result[*idx], elem, sub_paths) {
      Ok(new_child) => result[*idx] = new_child,
      Err(mut failing) => {
        // Restore the leading index of the failing path
        let lead = paths
          .iter()
          .find(|p| p.len() > 1 && p[1..] == failing[..])
          .map_or((*idx + 1) as i128, |p| p[0]);
        failing.insert(0, lead);
        return Err(failing);
      }
    }
  }
  // Insert at this level from rightmost to leftmost
  here.sort_unstable();
  for idx in here.into_iter().rev() {
    result.insert(idx, elem.clone());
  }
  Ok(match head {
    Some(name) => Expr::FunctionCall {
      name,
      args: result.into(),
    },
    None => Expr::List(result.into()),
  })
}

pub fn insert_ast(
  list: &Expr,
  elem: &Expr,
  pos: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    || call("Insert", vec![list.clone(), elem.clone(), pos.clone()]);

  // A rendered graphic is `Graphics[…]`/`Graphics3D[…]` underneath:
  // inserting (a style, say) edits that form and renders it again.
  if let Some(symbolic) =
    crate::evaluator::part_extraction::graphics_symbolic_form(list)
  {
    return crate::evaluator::evaluate_expr_to_expr(&insert_ast(
      &symbolic, elem, pos,
    )?);
  }

  let is_key_comp = |c: &Expr| {
    matches!(c, Expr::String(_))
      || matches!(c, Expr::FunctionCall { name, args }
        if name == "Key" && args.len() == 1)
  };
  // Every path that names a key or leads through an association is checked
  // against the subject as given, before anything is inserted.
  let paths: Vec<Vec<Expr>> = match pos {
    Expr::List(items)
      if !items.is_empty()
        && items.iter().all(|p| matches!(p, Expr::List(_))) =>
    {
      items
        .iter()
        .map(|p| match p {
          Expr::List(c) => c.to_vec(),
          _ => Vec::new(),
        })
        .collect()
    }
    Expr::List(items) => vec![items.to_vec()],
    other => vec![vec![other.clone()]],
  };
  for path in &paths {
    let Some(failure) = insert_path_failure(list, path) else {
      continue;
    };
    let shown = Expr::List(path.clone().into());
    crate::emit_message(&match failure {
      InsertFailure::MissingKey => crate::syntax::format_message_slots(
        "Insert::psl1: Position specification {} in {} is not applicable.",
        &[&shown, &unevaluated()],
      ),
      InsertFailure::OutOfRange => crate::syntax::format_message_slots(
        "Insert::ins: Cannot insert at position {} in {}",
        &[&shown, list],
      ),
    });
    return Ok(unevaluated());
  }
  // Several paths, some through associations (`{{1}, {3, Key[a], 1}}`):
  // insert at each one, later positions first so that earlier ones still
  // address the original parts.
  if let Expr::List(paths) = pos
    && !paths.is_empty()
    && paths
      .iter()
      .all(|p| matches!(p, Expr::List(c) if !c.is_empty()))
    && paths
      .iter()
      .any(|p| matches!(p, Expr::List(c) if c.iter().any(is_key_comp)))
  {
    let comps = |p: &Expr| match p {
      Expr::List(c) => c.to_vec(),
      _ => vec![],
    };
    let mut ordered: Vec<Vec<Expr>> = paths.iter().map(comps).collect();
    // Integer components order numerically; keys count as equal.
    ordered.sort_by(|a, b| {
      for (x, y) in a.iter().zip(b) {
        if let (Some(x), Some(y)) = (expr_to_i128(x), expr_to_i128(y)) {
          let ord = x.cmp(&y);
          if ord != std::cmp::Ordering::Equal {
            return ord;
          }
        }
      }
      a.len().cmp(&b.len())
    });
    let mut result = list.clone();
    for path in ordered.iter().rev() {
      let next = insert_ast(&result, elem, &Expr::List(path.clone().into()))?;
      if matches!(&next, Expr::FunctionCall { name, .. } if name == "Insert") {
        return Ok(unevaluated());
      }
      result = next;
    }
    return Ok(result);
  }

  // A single path through associations (`{1, Key[a]}`, `{"k", 2}`, or
  // integer parts of an association `{2, 1}`): descend one component at a
  // time, inserting at the last one.
  if let Expr::List(path) = pos
    && !path.is_empty()
    && (path.len() > 1 || !matches!(list, Expr::List(_)))
    && !path.iter().all(|c| matches!(c, Expr::List(_)))
    && (path.iter().any(is_key_comp)
      || (path.len() > 1 && matches!(list, Expr::Association(_))))
  {
    if let [only] = path.as_slice() {
      let inserted = insert_ast(list, elem, only)?;
      // (What fails is shown as it was given.)
      return Ok(match inserted {
        Expr::FunctionCall { ref name, .. }
          if name == "Insert"
            && !matches!(list, Expr::FunctionCall { name, .. }
              if name == "Insert") =>
        {
          unevaluated()
        }
        inserted => inserted,
      });
    }
    let rest = if path.len() == 2 {
      path[1].clone()
    } else {
      Expr::List(path[1..].to_vec().into())
    };
    let key_of = |c: &Expr| match c {
      Expr::String(_) => Some(c.clone()),
      Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
        Some(args[0].clone())
      }
      _ => None,
    };
    // The insertion into one part, or None when it failed.
    let insert_inner = |part: &Expr| -> Result<Option<Expr>, InterpreterError> {
      let inner = insert_ast(part, elem, &rest)?;
      let failed = matches!(&inner, Expr::FunctionCall { name, args }
        if name == "Insert" && args.len() == 3 && expr_to_string(&args[0]) == expr_to_string(part));
      Ok((!failed).then_some(inner))
    };
    let rebuilt = match (list, &path[0]) {
      (Expr::Association(pairs), comp) => {
        let slot = match key_of(comp) {
          Some(key) => {
            let ks = expr_to_string(&key);
            pairs.iter().position(|(k, _)| expr_to_string(k) == ks)
          }
          None => expr_to_i128(comp).and_then(|n| {
            let len = pairs.len() as i128;
            let i = if n < 0 { len + n } else { n - 1 };
            (0..len).contains(&i).then_some(i as usize)
          }),
        };
        slot.map(|i| {
          insert_inner(&pairs[i].1).map(|inner| {
            inner.map(|v| {
              let mut new_pairs = pairs.clone();
              new_pairs[i].1 = v;
              Expr::Association(new_pairs)
            })
          })
        })
      }
      (Expr::List(items), comp) => expr_to_i128(comp)
        .and_then(|n| {
          let len = items.len() as i128;
          let i = if n < 0 { len + n } else { n - 1 };
          (0..len).contains(&i).then_some(i as usize)
        })
        .map(|i| {
          insert_inner(&items[i]).map(|inner| {
            inner.map(|v| {
              let mut new_items = items.to_vec();
              new_items[i] = v;
              Expr::List(new_items.into())
            })
          })
        }),
      _ => None,
    };
    match rebuilt {
      Some(Ok(Some(result))) => return Ok(result),
      // An inner insertion that failed has reported it; the whole call
      // stays unevaluated.
      Some(Ok(None)) => return Ok(unevaluated()),
      Some(Err(e)) => return Err(e),
      None => {}
    }
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "Insert::ins: Cannot insert at position ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&position_path(pos)),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(list),
    ]));
    return Ok(unevaluated());
  }

  // Association subject: the inserted element must be a `key -> value` rule,
  // and the position (an integer or `Key[k]`) gives where the new pair is
  // placed. Integer `n` inserts before the n-th entry (negatives count from
  // the end, -1 = after the last); `Key[k]` (or a string key) inserts
  // before key `k`.
  if let Expr::Association(pairs) = list {
    let as_pair = |e: &Expr| match e {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => Some(((**pattern).clone(), (**replacement).clone())),
      Expr::FunctionCall { name, args }
        if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
      {
        Some((args[0].clone(), args[1].clone()))
      }
      _ => None,
    };
    // A rule, or a list of rules inserted together.
    let kv: Option<Vec<(Expr, Expr)>> = match elem {
      Expr::List(rules) => rules.iter().map(as_pair).collect(),
      other => as_pair(other).map(|p| vec![p]),
    };
    let Some(new) = kv else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Insert::invdt: The argument ",
        elem,
        " is not a rule or a list of rules.",
      ));
      return Ok(list.clone());
    };
    let len = pairs.len() as i128;
    let idx: Option<usize> = match pos {
      Expr::Integer(_) | Expr::BigInteger(_) => {
        expr_to_i128(pos).and_then(|n| {
          let i = if n >= 0 { n - 1 } else { len + n + 1 };
          (0..=len).contains(&i).then_some(i as usize)
        })
      }
      Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
        let ks = expr_to_string(&args[0]);
        pairs.iter().position(|(k, _)| expr_to_string(k) == ks)
      }
      // A string position names a key, as it does in Part.
      Expr::String(key) => pairs
        .iter()
        .position(|(k, _)| matches!(k, Expr::String(s) if s == key)),
      _ => None,
    };
    if let Some(i) = idx {
      // An inserted key replaces the existing entry with that key.
      let new_keys: Vec<String> =
        new.iter().map(|(k, _)| expr_to_string(k)).collect();
      let keep =
        |(k, _): &&(Expr, Expr)| !new_keys.contains(&expr_to_string(k));
      let mut new_pairs: Vec<(Expr, Expr)> =
        pairs[..i].iter().filter(keep).cloned().collect();
      new_pairs.extend(new);
      new_pairs.extend(pairs[i..].iter().filter(keep).cloned());
      return Ok(Expr::Association(new_pairs));
    }
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "Insert::ins: Cannot insert at position ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&position_path(pos)),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(list),
    ]));
    return Ok(unevaluated());
  }

  // Parse the position specification:
  //   n              single top-level position
  //   {p1, ..., pk}  one nested path
  //   {{...}, ...}   several paths
  let paths: Vec<Vec<i128>> = match pos {
    // No positions: nothing is inserted.
    Expr::List(inner) if inner.is_empty() => return Ok(list.clone()),
    Expr::Integer(_) | Expr::BigInteger(_) => {
      vec![vec![expr_to_i128(pos).unwrap()]]
    }
    Expr::List(inner)
      if !inner.is_empty()
        && inner.iter().all(|i| matches!(i, Expr::List(_))) =>
    {
      let mut ps = Vec::with_capacity(inner.len());
      for sub in inner {
        let Expr::List(sub_items) = sub else {
          unreachable!()
        };
        let path: Option<Vec<i128>> =
          sub_items.iter().map(expr_to_i128).collect();
        match path {
          Some(p) if !p.is_empty() => ps.push(p),
          // An empty path is a position, just not one to insert at.
          Some(_) => {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "Insert::ins: Cannot insert at position {} in ",
              list,
              "",
            ));
            return Ok(unevaluated());
          }
          _ => {
            // The positions before it are checked first.
            if let Err(failing) = insert_paths(list, elem, &ps) {
              insert_ins_message(&failing, list);
              return Ok(unevaluated());
            }
            crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("Insert::psl: Position specification ".to_string()),
crate::syntax::MessagePiece::Expr(sub),
crate::syntax::MessagePiece::Text(" in ".to_string()),
crate::syntax::MessagePiece::Expr(&unevaluated()),
crate::syntax::MessagePiece::Text(" is not a machine-sized integer or a list of machine-sized integers.".to_string()),
]));
            return Ok(unevaluated());
          }
        }
      }
      ps
    }
    Expr::List(inner) if !inner.is_empty() => {
      if let Some(p) = inner
        .iter()
        .map(expr_to_i128)
        .collect::<Option<Vec<i128>>>()
      {
        vec![p]
      } else if ends_in_association(list, inner) {
        crate::emit_message(&crate::syntax::format_message_slots(
          "Insert::psl1: Position specification {} in {} is not applicable.",
          &[pos, &unevaluated()],
        ));
        return Ok(unevaluated());
      } else {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("Insert::psl: Position specification ".to_string()),
crate::syntax::MessagePiece::Expr(&if is_key_comp(pos) {
  position_path(pos)
} else {
  pos.clone()
}),
crate::syntax::MessagePiece::Text(" in ".to_string()),
crate::syntax::MessagePiece::Expr(&unevaluated()),
crate::syntax::MessagePiece::Text(" is not a machine-sized integer or a list of machine-sized integers.".to_string()),
]));
        return Ok(unevaluated());
      }
    }
    _ => {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("Insert::psl: Position specification ".to_string()),
crate::syntax::MessagePiece::Expr(&if is_key_comp(pos) {
  position_path(pos)
} else {
  pos.clone()
}),
crate::syntax::MessagePiece::Text(" in ".to_string()),
crate::syntax::MessagePiece::Expr(&unevaluated()),
crate::syntax::MessagePiece::Text(" is not a machine-sized integer or a list of machine-sized integers.".to_string()),
]));
      return Ok(unevaluated());
    }
  };
  match insert_paths(list, elem, &paths) {
    // Re-evaluate so a rebuilt operator expression (e.g. Power[y, x, 2])
    // renders in its normal form (y^x^2).
    Ok(result) => crate::evaluator::evaluate_expr_to_expr(&result),
    Err(failing) => {
      insert_ins_message(&failing, list);
      Ok(unevaluated())
    }
  }
}

/// Extract[list, n] - extracts element at position n
/// Extract[list, {n1, n2, ...}] - extracts element at nested position
/// A single component of an Extract path: a part index or an
/// association key.
enum ExtractComp {
  Idx(i128),
  Key(Expr),
}

/// Outcome of resolving one path: the part, or which message to emit.
enum ExtractOutcome {
  /// The part, and whether the path went through a delayed association
  /// entry (`k :> v`), whose value is taken unevaluated.
  Found(Expr, bool),
  /// Out-of-range index; Extract::partw always reports the *first*
  /// component of the failing path and the original subject.
  Partw,
  /// Path descends below the depth of the object.
  Partd,
  /// A key is looked up in what is no association.
  Pspec1,
  /// Missing association key (with the inner association it was
  /// looked up in); the result is Missing[KeyAbsent, Key[k]].
  Keyw(Expr, Expr),
}

/// The unevaluated value of a delayed association entry (`k :> v`).
fn delayed_entry(key: &Expr, value: &Expr) -> Option<Expr> {
  match value {
    Expr::RuleDelayed {
      pattern,
      replacement,
    } if crate::syntax::assoc_marker_matches(key, pattern) => {
      Some(replacement.as_ref().clone())
    }
    _ => None,
  }
}

fn extract_resolve(subject: &Expr, path: &[ExtractComp]) -> ExtractOutcome {
  use std::borrow::Cow;
  // The subject is only borrowed while the path walks down it: copying the
  // element list of every level made each lookup cost as much as the
  // expression is wide, so a loop of lookups into a big matrix crawled.
  let mut current: Cow<Expr> = Cow::Borrowed(subject);
  let mut delayed = false;
  for comp in path {
    let next: Cow<Expr> = match comp {
      ExtractComp::Idx(0) => Cow::Owned(match current.as_ref() {
        Expr::CurriedCall { func, .. } => (**func).clone(),
        other => Expr::Identifier(
          crate::evaluator::pattern_matching::get_expr_head(other),
        ),
      }),
      ExtractComp::Idx(n) => {
        use crate::functions::expr_form::{ExprForm, decompose_expr};
        // A rational and a complex number are atoms, so the specification
        // is longer than their depth however deep it goes.
        if crate::evaluator::part_extraction::is_atomic_number_expr(&current) {
          return ExtractOutcome::Partd;
        }
        // The zero-based slot `n` names among `len` elements.
        let slot = |len: usize| -> Option<usize> {
          let len = len as i128;
          let idx = if *n < 0 { len + n } else { n - 1 };
          (0..len).contains(&idx).then_some(idx as usize)
        };
        // Operator nodes (Plus, Power, …) decompose to head + children.
        let decomposed;
        let items: &[Expr] = match current.as_ref() {
          Expr::List(items) => items,
          Expr::FunctionCall { args, .. } => args,
          Expr::CurriedCall { args, .. } => args,
          Expr::Association(pairs) => {
            let Some(idx) = slot(pairs.len()) else {
              return ExtractOutcome::Partw;
            };
            let (k, v) = &pairs[idx];
            let raw = delayed_entry(k, v);
            delayed |= raw.is_some();
            let value = raw.unwrap_or_else(|| v.clone());
            current = Cow::Owned(value);
            continue;
          }
          other => match decompose_expr(other) {
            ExprForm::Composite { children, .. } => {
              decomposed = children;
              &decomposed
            }
            ExprForm::Atom(_) => return ExtractOutcome::Partd,
          },
        };
        let Some(idx) = slot(items.len()) else {
          return ExtractOutcome::Partw;
        };
        match &current {
          // Still inside the borrowed subject: keep borrowing.
          Cow::Borrowed(Expr::List(items)) => Cow::Borrowed(&items[idx]),
          Cow::Borrowed(Expr::FunctionCall { args, .. }) => {
            Cow::Borrowed(&args[idx])
          }
          Cow::Borrowed(Expr::CurriedCall { args, .. }) => {
            Cow::Borrowed(&args[idx])
          }
          _ => Cow::Owned(items[idx].clone()),
        }
      }
      ExtractComp::Key(key) => {
        let Expr::Association(pairs) = current.as_ref() else {
          return ExtractOutcome::Pspec1;
        };
        let key_str = expr_to_string(key);
        match pairs.iter().find(|(k, _)| expr_to_string(k) == key_str) {
          Some((k, v)) => Cow::Owned(match delayed_entry(k, v) {
            Some(raw) => {
              delayed = true;
              raw
            }
            None => v.clone(),
          }),
          None => {
            return ExtractOutcome::Keyw(key.clone(), current.into_owned());
          }
        }
      }
    };
    current = next;
  }
  ExtractOutcome::Found(current.into_owned(), delayed)
}

/// Unified Extract: `Extract[expr, pos]`, `Extract[expr, {pos1, …}]`,
/// and `Extract[expr, pos, h]` (h wraps each part and evaluates).
/// Paths may contain integers (0 is the head, negatives count from the
/// end), `Key[k]`, and strings (association keys). Emits ::psl1 for
/// inapplicable specs, ::partw / ::partd for bad paths, and ::keyw
/// (yielding Missing[KeyAbsent, …]) for absent keys.
pub fn extract_unified_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("Extract", args);
  let show =
    |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output);
  let subject = &args[0];
  let spec = &args[1];
  let head = args.get(2);

  let parse_comp = |e: &Expr| -> Option<ExtractComp> {
    match e {
      Expr::Integer(n) => Some(ExtractComp::Idx(*n)),
      Expr::BigInteger(n) => {
        use num_traits::ToPrimitive;
        n.to_i128().map(ExtractComp::Idx)
      }
      Expr::String(_) => Some(ExtractComp::Key(e.clone())),
      Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
        Some(ExtractComp::Key(args[0].clone()))
      }
      _ => None,
    }
  };
  let psl1 = || {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Extract::psl1: Position specification {} in {} is not applicable.",
      &[spec, &original()],
    ));
    Ok(original())
  };

  // A position component that the simple ExtractComp path can't represent
  // but `Part` handles directly: `All`, `Span[..]`, or a list of indices
  // (`{1, 3}`). Such a path is resolved by delegating to the Part machinery.
  let is_part_index = |e: &Expr| -> bool {
    matches!(
      e,
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::String(_) | Expr::List(_)
    ) || matches!(e, Expr::Identifier(s) if s == "All")
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Span" || name == "Key")
  };

  // A single path: either a simple integer/key path (resolved via
  // `extract_resolve`, with Extract's own messages) or a path containing
  // `All`/`Span`/list selectors (resolved by delegating to `Part`).
  enum Path {
    Simple(Vec<ExtractComp>),
    ViaPart(Vec<Expr>),
  }
  let classify = |comps: &[Expr]| -> Option<Path> {
    match comps.iter().map(&parse_comp).collect::<Option<Vec<_>>>() {
      Some(path) => Some(Path::Simple(path)),
      None if comps.iter().all(&is_part_index) => {
        Some(Path::ViaPart(comps.to_vec()))
      }
      None => None,
    }
  };

  // Parse the spec into one or many paths. A list of lists is a
  // multi-path spec; the empty list extracts nothing.
  enum Paths {
    Single(Path),
    Multi(Vec<Path>),
  }
  let paths = match spec {
    Expr::List(items) if items.iter().all(|e| matches!(e, Expr::List(_))) => {
      let mut multi = Vec::new();
      for item in items {
        let Expr::List(comps) = item else {
          unreachable!()
        };
        match classify(comps) {
          Some(path) => multi.push(path),
          None => return psl1(),
        }
      }
      Paths::Multi(multi)
    }
    Expr::List(items) => match classify(items) {
      Some(path) => Paths::Single(path),
      None => return psl1(),
    },
    // A bare position component (integer index, `Key[k]`, a string key, or
    // `All`) is a single-element path.
    other => match classify(std::slice::from_ref(other)) {
      Some(path) => Paths::Single(path),
      None => return psl1(),
    },
  };

  let wrap = |part: Expr| -> Result<Expr, InterpreterError> {
    match head {
      None => Ok(part),
      Some(Expr::Identifier(h)) => {
        crate::evaluator::evaluate_function_call_ast(h, &[part])
      }
      Some(h) => crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
        func: Box::new(h.clone()),
        args: vec![part],
      }),
    }
  };

  let resolve_one = |p: &Path| -> Result<Option<Expr>, InterpreterError> {
    let path = match p {
      Path::Simple(path) => path,
      Path::ViaPart(comps) => {
        // Delegate to Part, which handles All / Span / list selectors.
        let mut part = Expr::Part {
          expr: Box::new(subject.clone()),
          index: Box::new(comps[0].clone()),
        };
        for c in &comps[1..] {
          part = Expr::Part {
            expr: Box::new(part),
            index: Box::new(c.clone()),
          };
        }
        let result = crate::evaluator::evaluate_expr_to_expr(&part)?;
        // A failed Part comes back unevaluated; treat it as no result.
        let failed = matches!(&result, Expr::Part { .. })
          || matches!(&result, Expr::FunctionCall { name, .. } if name == "Part");
        return if failed {
          Ok(None)
        } else {
          Ok(Some(wrap(result)?))
        };
      }
    };
    match extract_resolve(subject, path) {
      // A delayed value is evaluated only when no head is there to hold it.
      ExtractOutcome::Found(part, true) if head.is_none() => {
        Ok(Some(crate::evaluator::evaluate_expr_to_expr(&part)?))
      }
      ExtractOutcome::Found(part, _) => Ok(Some(wrap(part)?)),
      ExtractOutcome::Partw => {
        // A path through the keys of an association is walked part by part
        // up to the last of them; what is left is taken as one.
        let keys = path
          .iter()
          .rposition(|c| matches!(c, ExtractComp::Key(_)))
          .map_or(0, |i| i + 1);
        let walked = match extract_resolve(subject, &path[..keys]) {
          ExtractOutcome::Found(part, _) if keys < path.len() => Some(part),
          _ => None,
        };
        let (subject, path) = match &walked {
          Some(part) => (part, &path[keys..]),
          None => (subject, &path[..]),
        };
        let first = match path.first() {
          Some(ExtractComp::Idx(n)) => Expr::Integer(*n),
          Some(ExtractComp::Key(k)) => call1("Key", k.clone()),
          None => Expr::Integer(0),
        };
        crate::emit_message(&crate::syntax::format_message_slots(
          "Extract::partw: Part {} of {} does not exist.",
          &[&first, subject],
        ));
        Ok(None)
      }
      // A key looks nothing up outside an association.
      ExtractOutcome::Pspec1
        if let Some(ExtractComp::Key(key)) =
          path.iter().find(|c| matches!(c, ExtractComp::Key(_))) =>
      {
        let shown = if matches!(key, Expr::String(_))
          && !crate::functions::dsolve_tools::mentions_head(spec, "Key")
        {
          key.clone()
        } else {
          call1("Key", key.clone())
        };
        crate::emit_message(&format!(
          "Extract::pspec1: Part specification {} is not applicable.",
          show(&shown)
        ));
        Ok(None)
      }
      ExtractOutcome::Partd | ExtractOutcome::Pspec1 => {
        let path_expr = Expr::List(
          path
            .iter()
            .map(|c| match c {
              ExtractComp::Idx(n) => Expr::Integer(*n),
              ExtractComp::Key(k) => call1("Key", k.clone()),
            })
            .collect(),
        );
        crate::emit_message(&format!(
          "Extract::partd: Part specification {} is longer than depth of object.",
          show(&path_expr)
        ));
        Ok(None)
      }
      ExtractOutcome::Keyw(key, container) => {
        crate::emit_message(&format!(
          "Extract::keyw: Key {} does not exist in {}.",
          show(&key),
          show(&container)
        ));
        let key = if matches!(key, Expr::String(_))
          && !crate::functions::dsolve_tools::mentions_head(spec, "Key")
        {
          key
        } else {
          call1("Key", key)
        };
        let missing = call("Missing", vec![str_expr("KeyAbsent"), key]);
        Ok(Some(missing))
      }
    }
  };

  match paths {
    Paths::Single(path) => match resolve_one(&path)? {
      Some(part) => Ok(part),
      None => Ok(original()),
    },
    Paths::Multi(multi) => {
      let mut out = Vec::with_capacity(multi.len());
      for path in &multi {
        match resolve_one(path)? {
          Some(part) => out.push(part),
          None => return Ok(original()),
        }
      }
      Ok(Expr::List(out.into()))
    }
  }
}

/// ReplacePart[list, n -> val] - replaces element at position n
/// ReplacePart[expr, rules] — replace parts by position. Positions may be
/// integers, nested paths, lists of paths, or patterns matching index
/// sequences (i_ binds the index; {_, 1} replaces the first element at
/// every depth-2 branch). Each part position takes the FIRST matching
/// rule; replaced parts are not re-examined. Atomic subjects come back
/// unchanged; invalid rule specifications emit ::reps.
/// Resolve a single MapAt/Delete/ReplacePart position spec against an
/// association's ordered pairs. Accepts an integer index (1-based, negative
/// from the end), `Key[k]`, a bare key (`String`/`Identifier`), and
/// single-element wrappers `{Key[k]}` / `{k}`. Returns `None` for anything
/// that does not identify an existing entry.
fn assoc_position_index(spec: &Expr, pairs: &[(Expr, Expr)]) -> Option<usize> {
  match spec {
    Expr::Integer(_) | Expr::BigInteger(_) => {
      let n = expr_to_i128(spec)?;
      let len = pairs.len() as i128;
      let idx = if n < 0 { len + n } else { n - 1 };
      (idx >= 0 && (idx as usize) < pairs.len()).then_some(idx as usize)
    }
    Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
      let ks = expr_to_string(&args[0]);
      pairs.iter().position(|(k, _)| expr_to_string(k) == ks)
    }
    Expr::String(_) | Expr::Identifier(_) => {
      let ks = expr_to_string(spec);
      pairs.iter().position(|(k, _)| expr_to_string(k) == ks)
    }
    Expr::List(items) if items.len() == 1 => {
      assoc_position_index(&items[0], pairs)
    }
    _ => None,
  }
}

/// Decompose a subject into its replaceable parts and optional head name.
/// Lists have no head; everything non-atomic — function calls, operator
/// expressions (`x^2`, `a + b`, `-a`), rules, patterns — goes through the
/// canonical [`decompose_expr`], so integer part indices address it exactly as
/// Wolfram's FullForm does. Atoms yield None and are left unchanged.
pub(crate) fn parts_and_head(
  expr: &Expr,
) -> Option<(Vec<Expr>, Option<String>)> {
  use crate::functions::expr_form::{ExprForm, decompose_expr};
  match expr {
    Expr::List(items) => Some((items.to_vec(), None)),
    // FullForm shows these as `DirectedInfinity[…]`, but wolframscript leaves
    // them untouched here: `ReplacePart[Infinity, 1 -> 2]` is `Infinity`.
    Expr::Identifier(s) | Expr::Constant(s)
      if s == "Infinity" || s == "ComplexInfinity" =>
    {
      None
    }
    // An association is addressed by key, not by FullForm position: the
    // callers that support it (`ReplacePart`, `Delete`, `MapAt`) match on
    // `Expr::Association` before reaching here, and the positional
    // `ReplacePart[assoc, x, 1]` spelling stays unevaluated in wolframscript.
    Expr::Association(_) => None,
    // A rational and a complex number decompose to `Rational[n, d]` and
    // `Complex[re, im]` in FullForm, but they are atoms: `Delete[1/2, 1]`
    // and `ReplacePart[3 + 4 I, 1 -> 9]` must not reach those parts.
    _ if crate::evaluator::part_extraction::is_atomic_number_expr(expr) => None,
    _ => match decompose_expr(expr) {
      ExprForm::Composite { head, children } => Some((children, Some(head))),
      ExprForm::Atom(_) => None,
    },
  }
}

/// `ReplacePart[expr, new, pos]` — the positional spelling of
/// `ReplacePart[expr, pos -> new]`. `pos` is a machine integer, a list of them
/// naming one part, or a list of such lists naming several; anything else
/// (a pattern, an association key) is rejected with `::psl`. A position that
/// does not exist is reported with `::partw`, where the rule form would just
/// leave the expression alone.
pub fn replace_part_positional_ast(
  expr: &Expr,
  new: &Expr,
  pos: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated =
    || call("ReplacePart", vec![expr.clone(), new.clone(), pos.clone()]);
  let int_of = |e: &Expr| match e {
    Expr::Integer(n) => Some(*n),
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      n.to_i128()
    }
    _ => None,
  };
  // The paths `pos` names, or None when it is not a positional specification.
  let paths: Option<Vec<Vec<i128>>> = match pos {
    Expr::Integer(_) | Expr::BigInteger(_) => {
      int_of(pos).map(|n| vec![vec![n]])
    }
    Expr::List(items) if items.iter().all(|i| matches!(i, Expr::List(_))) => {
      items
        .iter()
        .map(|i| {
          let Expr::List(inner) = i else { unreachable!() };
          inner.iter().map(&int_of).collect::<Option<Vec<i128>>>()
        })
        .collect()
    }
    Expr::List(items) => items
      .iter()
      .map(&int_of)
      .collect::<Option<Vec<i128>>>()
      .map(|p| vec![p]),
    _ => None,
  };
  let Some(paths) = paths else {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "ReplacePart::psl: Position specification ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(pos),
      crate::syntax::MessagePiece::Text(" in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated()),
      crate::syntax::MessagePiece::Text(
        " is not a machine-sized integer or a list of machine-sized integers."
          .to_string(),
      ),
    ]));
    return Ok(unevaluated());
  };

  // Every named part must exist; `{}` names none, leaving expr untouched.
  for path in &paths {
    if !path.is_empty() && part_at_path(expr, path).is_none() {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!(
          "ReplacePart::partw: Part {{{}}} of ",
          path
            .iter()
            .map(std::string::ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
        ),
        expr,
        " does not exist.",
      ));
      return Ok(unevaluated());
    }
  }

  replace_part_ast(expr, &rule_expr(pos.clone(), new.clone()))
}

/// The subexpression at a 1-based integer path, or None if it does not exist.
/// Index 0 names the head, which always exists on a non-atomic expression.
fn part_at_path(expr: &Expr, path: &[i128]) -> Option<Expr> {
  let mut current = expr.clone();
  for &n in path {
    let (items, head) = parts_and_head(&current)?;
    if n == 0 {
      current = Expr::Identifier(head.unwrap_or_else(|| "List".to_string()));
      continue;
    }
    let len = items.len() as i128;
    let idx = if n > 0 { n - 1 } else { len + n };
    current = usize::try_from(idx)
      .ok()
      .and_then(|u| items.get(u))?
      .clone();
  }
  Some(current)
}

/// `ReplacePart[expr, new, {i1, i2, …}, {j1, j2, …}]` — part `i_k` of `expr`
/// becomes part `j_k` of `new`. Each position is a part index or a list of
/// them; a bare position list names a single position. Written as the rule
/// form `i_k -> new[[j_k]]`, so the single replacement code does the work.
pub fn replace_part_indexed_ast(
  expr: &Expr,
  new: &Expr,
  pos: &Expr,
  npos: &Expr,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || {
    call(
      "ReplacePart",
      vec![expr.clone(), new.clone(), pos.clone(), npos.clone()],
    )
  };
  // The individual positions: `{{1}, {2, 3}}` is two, `{1, 2}` is one, and a
  // bare index is one.
  let positions = |e: &Expr| -> Vec<Expr> {
    match e {
      Expr::List(items)
        if !items.is_empty()
          && items.iter().all(|i| matches!(i, Expr::List(_))) =>
      {
        items.iter().cloned().collect()
      }
      other => vec![other.clone()],
    }
  };
  let (targets, sources) = (positions(pos), positions(npos));
  if targets.len() != sources.len() {
    return Ok(unevaluated());
  }
  let mut rules = Vec::with_capacity(targets.len());
  for (target, source) in targets.into_iter().zip(sources) {
    let source_args = match &source {
      Expr::List(idx) => idx.iter().cloned().collect::<Vec<Expr>>(),
      single => vec![single.clone()],
    };
    let mut part_args = vec![new.clone()];
    part_args.extend(source_args);
    let value =
      crate::evaluator::evaluate_expr_to_expr(&call("Part", part_args))?;
    rules.push(call("Rule", vec![target, value]));
  }
  replace_part_ast(expr, &Expr::List(rules.into()))
}

pub fn replace_part_ast(
  expr: &Expr,
  rule: &Expr,
) -> Result<Expr, InterpreterError> {
  replace_part_heads_ast(expr, rule, false)
}

/// `ReplacePart[expr, rules, Heads -> heads]`: with `heads` true, position
/// patterns also match the head positions (index 0).
/// The rules of `ReplacePart` without the positions that can never match: a
/// component is an integer, a string, a key or a pattern, and anything else
/// is reported.
fn without_invalid_positions(
  rules: Vec<(Expr, Expr, bool)>,
  keyed: bool,
) -> Vec<(Expr, Expr, bool)> {
  let invalid = |parts: &[Expr]| -> bool {
    if let [text @ Expr::String(_)] = parts
      && !keyed
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ReplacePart::int: Integer expected at position 1 in ",
        &Expr::List(vec![text.clone()].into()),
        ".",
      ));
      return true;
    }
    let bad = parts.iter().find(|p| {
      !matches!(p, Expr::Integer(_) | Expr::BigInteger(_) | Expr::String(_))
        && !matches!(p, Expr::FunctionCall { name, .. } if name == "Key")
        && !crate::evaluator::pattern_matching::has_pattern_construct(p)
    });
    if let Some(bad) = bad {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ReplacePart::pkspec1: The expression ",
        bad,
        " cannot be used as a part specification.",
      ));
    }
    bad.is_some()
  };
  rules
    .into_iter()
    .filter_map(|(lhs, rhs, delayed)| {
      let lhs = match &lhs {
        Expr::List(items) if items.is_empty() => lhs,
        Expr::List(items)
          if items.iter().all(|i| matches!(i, Expr::List(_))) =>
        {
          let kept: Vec<Expr> = items
            .iter()
            .filter(|i| !matches!(i, Expr::List(parts) if invalid(parts)))
            .cloned()
            .collect();
          if kept.is_empty() {
            return None;
          }
          Expr::List(kept.into())
        }
        Expr::List(items) => {
          if invalid(items) {
            return None;
          }
          lhs
        }
        single => {
          if invalid(std::slice::from_ref(single)) {
            return None;
          }
          lhs
        }
      };
      Some((lhs, rhs, delayed))
    })
    .collect()
}

pub fn replace_part_heads_ast(
  expr: &Expr,
  rule: &Expr,
  heads: bool,
) -> Result<Expr, InterpreterError> {
  // Normalize the rule spec into an ordered list of (lhs, rhs, delayed)
  let as_rule = |r: &Expr| -> Option<(Expr, Expr, bool)> {
    crate::functions::expr_form::rule_parts(r)
      .map(|(lhs, rhs, delayed)| (lhs.clone(), rhs.clone(), delayed))
  };
  let rules: Vec<(Expr, Expr, bool)> = match rule {
    Expr::List(items) if items.iter().all(|r| as_rule(r).is_some()) => {
      items.iter().map(|r| as_rule(r).unwrap()).collect()
    }
    single => {
      if let Some(r) = as_rule(single) {
        vec![r]
      } else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "ReplacePart::reps: ",
          rule,
          " is neither a list of replacement rules nor a valid dispatch table and so cannot be used for replacing.",
        ));
        return Ok(call("ReplacePart", vec![expr.clone(), rule.clone()]));
      }
    }
  };

  // A SparseArray's positions are those of the array it stands for:
  // densify, replace, and re-sparsify against the same background.
  if matches!(expr, Expr::FunctionCall { name, .. } if name == "SparseArray")
    && let (Some(dense), Some(background)) = (
      super::densify_sparse_array(expr),
      crate::functions::sparse_array_background(expr),
    )
  {
    let replaced = replace_part_ast(&dense, rule)?;
    return Ok(
      crate::evaluator::dispatch::list_operations::dense_to_sparse_array_with_default(
        &replaced,
        &background,
      )
      .unwrap_or(replaced),
    );
  }

  let rules =
    without_invalid_positions(rules, matches!(expr, Expr::Association(_)));

  // Association subject: positions are integer indices, `Key[k]`, strings,
  // or single-element wrappers thereof. Apply each rule's RHS to the value at
  // the resolved position.
  if let Expr::Association(pairs) = expr {
    let mut new_pairs = pairs.clone();
    for (lhs, rhs, _delayed) in &rules {
      if let Some(idx) = assoc_position_index(lhs, &new_pairs) {
        new_pairs[idx].1 = crate::evaluator::evaluate_expr_to_expr(rhs)?;
      }
    }
    return Ok(Expr::Association(new_pairs));
  }

  // Expand each rule LHS into one or more path matchers (each a list of
  // per-level components: integers or patterns)
  #[derive(Clone)]
  enum Comp {
    Index(i128),
    Pattern(Expr),
  }
  let to_comp = |e: &Expr| -> Comp {
    match e {
      Expr::Integer(n) => Comp::Index(*n),
      other => Comp::Pattern(other.clone()),
    }
  };
  // A pattern for the whole position list, such as `{i_, j_} /; i == j`,
  // is matched against `{i, j, …}` at every depth; a bare pattern such as
  // `_?EvenQ` is the one-component path `{_?EvenQ}`.
  fn whole_position_pattern(lhs: &Expr) -> bool {
    match lhs {
      Expr::List(_) => true,
      Expr::FunctionCall { name, args }
        if (name == "Condition" || name == "PatternTest")
          && args.len() == 2 =>
      {
        whole_position_pattern(&args[0])
      }
      Expr::FunctionCall { name, args }
        if name == "Pattern" && args.len() == 2 =>
      {
        whole_position_pattern(&args[1])
      }
      _ => false,
    }
  }
  // matcher -> (path components, rule index); `Whole` paths match the
  // position list as a whole
  let mut matchers: Vec<(Vec<Comp>, usize)> = Vec::new();
  let mut whole: Vec<(Expr, usize)> = Vec::new();
  for (ri, (lhs, _, _)) in rules.iter().enumerate() {
    match lhs {
      Expr::List(items)
        if !items.is_empty()
          && items.iter().all(|i| matches!(i, Expr::List(_))) =>
      {
        // {{p1...}, {p2...}}: several paths for the same rule
        for sub in items {
          if let Expr::List(parts) = sub {
            matchers.push((parts.iter().map(to_comp).collect(), ri));
          }
        }
      }
      Expr::List(items) if !items.is_empty() => {
        matchers.push((items.iter().map(to_comp).collect(), ri));
      }
      other if whole_position_pattern(other) => whole.push((other.clone(), ri)),
      other => matchers.push((vec![to_comp(other)], ri)),
    }
  }
  // Walk the expression; at each child position try the matchers in rule
  // order against the full path so far. `active` holds, in rule order, the
  // indices of the matchers whose leading components agree with the path so
  // far: each level hands its children only the matchers that can still
  // reach them, so thousands of literal positions cost one lookup per
  // element instead of one comparison per position.
  fn walk(
    expr: &Expr,
    path: &mut Vec<(i128, i128)>, // (1-based index, level length)
    matchers: &[(Vec<Comp>, usize)],
    active: &[usize],
    whole: &[(Expr, usize)],
    rules: &[(Expr, Expr, bool)],
    heads: bool,
  ) -> Result<Expr, InterpreterError> {
    let (items, head): (Vec<Expr>, Option<String>) = match parts_and_head(expr)
    {
      Some(p) => p,
      None => return Ok(expr.clone()),
    };
    let items = items.as_slice();
    let len = items.len() as i128;
    // Position 0 at this level replaces the head
    let mut new_head: Option<Expr> = None;
    for &mi in active {
      let (comps, ri) = &matchers[mi];
      if comps.len() != path.len() + 1 {
        continue;
      }
      let mut all_match = true;
      for (comp, &(p_idx, p_len)) in comps.iter().zip(path.iter()) {
        match comp {
          Comp::Index(n) => {
            let norm = if *n >= 0 { *n } else { p_len + *n + 1 };
            if norm != p_idx {
              all_match = false;
              break;
            }
          }
          // Patterns over head positions are only tried with Heads -> True.
          Comp::Pattern(pat)
            if heads
              && crate::evaluator::pattern_matching::match_pattern(
                &Expr::Integer(p_idx),
                pat,
              )
              .is_some() => {}
          Comp::Pattern(_) => {
            all_match = false;
            break;
          }
        }
      }
      let head_comp = match comps.last() {
        Some(Comp::Index(n)) => *n == 0 || *n == -len - 1,
        Some(Comp::Pattern(pat)) if heads => {
          crate::evaluator::pattern_matching::match_pattern(
            &Expr::Integer(0),
            pat,
          )
          .is_some()
        }
        _ => false,
      };
      if all_match && head_comp {
        let (_, rhs, _) = &rules[*ri];
        let value = crate::evaluator::evaluate_expr_to_expr(rhs)?;
        new_head = Some(value);
        break;
      }
    }
    // Sort the matchers that continue below this level by their component
    // here: an index names exactly one child, a pattern is tried on each.
    let depth = path.len();
    let mut by_index: std::collections::HashMap<i128, Vec<usize>> =
      std::collections::HashMap::new();
    let mut by_pattern: Vec<usize> = Vec::new();
    for &mi in active {
      let comps = &matchers[mi].0;
      if comps.len() <= depth {
        continue;
      }
      match &comps[depth] {
        Comp::Index(n) => {
          let norm = if *n >= 0 { *n } else { len + *n + 1 };
          if (1..=len).contains(&norm) {
            by_index.entry(norm).or_default().push(mi);
          }
        }
        Comp::Pattern(_) => by_pattern.push(mi),
      }
    }
    let mut out: Vec<Expr> = Vec::with_capacity(items.len());
    'next_item: for (i0, item) in items.iter().enumerate() {
      let idx = (i0 + 1) as i128;
      // The matchers that reach this child, in rule order
      let mut candidates: Vec<usize> =
        by_index.get(&idx).cloned().unwrap_or_default();
      if !by_pattern.is_empty() {
        candidates.extend(by_pattern.iter().copied().filter(|&mi| {
          matches!(&matchers[mi].0[depth], Comp::Pattern(pat)
            if crate::evaluator::pattern_matching::match_pattern(
              &Expr::Integer(idx),
              pat,
            )
            .is_some())
        }));
        candidates.sort_unstable();
      }
      path.push((idx, len));
      // The first rule (in rule order) whose position pattern matches
      let whole_match = if whole.is_empty() {
        None
      } else {
        let position = Expr::List(
          path
            .iter()
            .map(|&(i, _)| Expr::Integer(i))
            .collect::<Vec<_>>()
            .into(),
        );
        whole.iter().find_map(|(pat, ri)| {
          crate::evaluator::pattern_matching::match_pattern(&position, pat)
            .map(|bs| (*ri, bs))
        })
      };
      // Try each matcher whose depth equals the current path length
      for &mi in &candidates {
        let (comps, ri) = &matchers[mi];
        if comps.len() != path.len() {
          continue;
        }
        if whole_match.as_ref().is_some_and(|(wri, _)| wri < ri) {
          break;
        }
        let mut bindings: Vec<(String, Expr)> = Vec::new();
        let mut ok = true;
        for (comp, &(p_idx, p_len)) in comps.iter().zip(path.iter()) {
          match comp {
            Comp::Index(n) => {
              let norm = if *n >= 0 { *n } else { p_len + *n + 1 };
              if norm != p_idx {
                ok = false;
                break;
              }
            }
            Comp::Pattern(pat) => {
              if let Some(bs) =
                crate::evaluator::pattern_matching::match_pattern(
                  &Expr::Integer(p_idx),
                  pat,
                )
              {
                // Repeated pattern variables must bind consistently
                // (anonymous blanks bind nothing)
                for (name, val) in bs.into_iter().filter(|(n, _)| !n.is_empty())
                {
                  match bindings.iter().find(|(n, _)| *n == name) {
                    Some((_, prev))
                      if !crate::evaluator::pattern_matching::expr_equal(
                        prev, &val,
                      ) =>
                    {
                      ok = false;
                      break;
                    }
                    Some(_) => {}
                    None => bindings.push((name, val)),
                  }
                }
                if !ok {
                  break;
                }
              } else {
                ok = false;
                break;
              }
            }
          }
        }
        if ok {
          let (_, rhs, _) = &rules[*ri];
          let mut value = rhs.clone();
          for (name, bound) in &bindings {
            value = crate::syntax::substitute_variable(&value, name, bound);
          }
          let value = crate::evaluator::evaluate_expr_to_expr(&value)?;
          out.push(value);
          path.pop();
          continue 'next_item;
        }
      }
      if let Some((ri, bindings)) = whole_match {
        let mut value = rules[ri].1.clone();
        for (name, bound) in &bindings {
          value = crate::syntax::substitute_variable(&value, name, bound);
        }
        out.push(crate::evaluator::evaluate_expr_to_expr(&value)?);
        path.pop();
        continue 'next_item;
      }
      // No rule applies here: recurse only where a deeper path could still
      // match, so replacing one entry of a matrix leaves the other rows be.
      candidates.retain(|&mi| matchers[mi].0.len() > path.len());
      if !whole.is_empty() || !candidates.is_empty() {
        let replaced =
          walk(item, path, matchers, &candidates, whole, rules, heads)?;
        out.push(replaced);
      } else {
        out.push(item.clone());
      }
      path.pop();
    }
    // Put the parts back the way `parts_and_head` took them apart, so a rule
    // stays an `Expr::Rule` rather than coming back as a `Rule[…]` call that
    // every later reader would have to recognize separately.
    if let Some(new_head) = new_head {
      return Ok(match new_head {
        Expr::Identifier(ref h) => {
          crate::functions::expr_form::compose_expr(h, &out)
        }
        other => Expr::CurriedCall {
          func: Box::new(other),
          args: out,
        },
      });
    }
    Ok(match head {
      Some(h) => crate::functions::expr_form::compose_expr(&h, &out),
      None => Expr::List(out.into()),
    })
  }

  if parts_and_head(expr).is_none() {
    // Atomic subjects come back unchanged
    return Ok(expr.clone());
  }
  let all: Vec<usize> = (0..matchers.len()).collect();
  walk(
    expr,
    &mut Vec::new(),
    &matchers,
    &all,
    &whole,
    &rules,
    heads,
  )
}

pub fn delete_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "Delete expects exactly 2 arguments".into(),
    ));
  }
  // A rendered graphic is edited through its symbolic form.
  if let Some(symbolic) =
    crate::evaluator::part_extraction::graphics_symbolic_form(&args[0])
  {
    return crate::evaluator::evaluate_expr_to_expr(&delete_ast(&[
      symbolic,
      args[1].clone(),
    ])?);
  }

  // Association subject: positions are integer indices, `Key[k]`, bare keys,
  // single-element wrappers thereof, or a list `{{p1}, {p2}, …}` of such.
  // Delete the entries at the resolved positions; unresolved positions (e.g.
  // an absent key) are silently skipped.
  if let Expr::Association(pairs) = &args[0] {
    let mut indices: Vec<usize> = Vec::new();
    match &args[1] {
      Expr::List(items)
        if !items.is_empty()
          && items.iter().all(|p| matches!(p, Expr::List(_))) =>
      {
        for sub in items {
          if let Expr::List(parts) = sub
            && parts.len() == 1
            && let Some(i) = assoc_position_index(&parts[0], pairs)
          {
            indices.push(i);
          }
        }
      }
      Expr::FunctionCall { name, args: key }
        if name == "Key" && key.len() != 1 =>
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "Delete::pkspec: The expression {} cannot be used as a part \
           specification. Use {} instead.",
          &[&args[1], &call1("Key", args[1].clone())],
        ));
        return Ok(unevaluated("Delete", args));
      }
      other => {
        if let Some(i) = assoc_position_index(other, pairs) {
          indices.push(i);
        }
      }
    }
    indices.sort_unstable();
    indices.dedup();
    let mut new_pairs = pairs.clone();
    for i in indices.into_iter().rev() {
      new_pairs.remove(i);
    }
    return Ok(Expr::Association(new_pairs));
  }

  // Extract items and optional head name. Operator expressions such as
  // `x^2` are decomposed to their full-form parts (Power[x, 2]) so integer
  // positions address them like Wolfram's FullForm.
  let Some((items_owned, head_owned)) = parts_and_head(&args[0]) else {
    if matches!(&args[1], Expr::Identifier(_) | Expr::Real(_))
      || matches!(&args[1], Expr::FunctionCall { name, .. } if name != "Key")
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "Delete::pkspec: The expression {} cannot be used as a part \
         specification. Use Key[{}] instead.",
        &[&args[1], &args[1]],
      ));
      return Ok(unevaluated("Delete", args));
    }
    // Atomic subject: wolframscript shows the scalar position without
    // braces here (Part 1 of y does not exist.)
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text("Delete::partw: Part ".to_string()),
      crate::syntax::MessagePiece::Expr(&args[1]),
      crate::syntax::MessagePiece::Text(" of ".to_string()),
      crate::syntax::MessagePiece::Expr(&args[0]),
      crate::syntax::MessagePiece::Text(" does not exist.".to_string()),
    ]));
    return Ok(unevaluated("Delete", args));
  };
  let items = items_owned.as_slice();
  let head_name = head_owned.as_deref();

  match &args[1] {
    // Delete[expr, n] - delete at position n
    Expr::Integer(_) | Expr::BigInteger(_) => {
      let Some(pos) = expr_to_i128(&args[1]) else {
        return Ok(args[0].clone());
      };
      // Out-of-range: emit Delete::partw and return unevaluated (matches
      // wolframscript). Position 0 deletes the head, which is always valid.
      let len = items.len() as i128;
      if pos != 0 && (pos > len || pos < -len) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          // (A graph is an atom to Delete.)
          &if matches!(&args[0], Expr::FunctionCall { name, .. }
            if name == "Graph")
          {
            format!("Delete::partw: Part {pos} of ")
          } else {
            format!("Delete::partw: Part {{{pos}}} of ")
          },
          &args[0],
          " does not exist.",
        ));
        return Ok(unevaluated("Delete", args));
      }
      let deleted = delete_at_position_general(items, pos, head_name);
      return crate::evaluator::evaluate_expr_to_expr(&deleted);
    }
    Expr::List(pos_list) => {
      // Determine if this is a multi-part position {i, j, ...} or multiple positions {{p1}, {p2}, ...}
      let is_multiple_positions =
        pos_list.iter().all(|p| matches!(p, Expr::List(_)));

      let is_bad = |i: &Expr| match i {
        Expr::Identifier(s) => s != "All",
        Expr::Integer(_) | Expr::BigInteger(_) => false,
        other => crate::functions::predicate_ast::is_numeric_q(other),
      };
      let bad = if is_multiple_positions {
        pos_list.iter().find_map(|p| match p {
          Expr::List(path) => path.iter().find(|i| is_bad(i)),
          _ => None,
        })
      } else {
        pos_list.iter().find(|i| is_bad(i))
      };
      if let Some(bad) = bad {
        crate::emit_message(&crate::syntax::format_message_slots(
          "Delete::psl: Position specification {} in {} is not a \
           machine-sized integer or a list of machine-sized integers.",
          &[bad, &args[0]],
        ));
        return Ok(unevaluated("Delete", args));
      }
      if is_multiple_positions && !pos_list.is_empty() {
        // Multiple positions: Delete[expr, {{p1}, {p2}, ...}]. Positions
        // refer to the original expression: normalize negatives against
        // it, deduplicate (deleting the same part twice deletes once),
        // and apply deepest/rightmost first.
        let partw_path = |path: &[i128]| {
          let shown = if path.len() == 1 {
            format!("{{{}}}", path[0])
          } else {
            format!(
              "{{{}}}",
              path
                .iter()
                .map(std::string::ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
            )
          };
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!("Delete::partw: Part {shown} of "),
            &args[0],
            " does not exist.",
          ));
        };
        let mut positions: Vec<Vec<i128>> = Vec::new();
        for p in pos_list {
          if let Expr::List(inner) = p {
            let raw: Vec<i128> =
              inner.iter().filter_map(expr_to_i128).collect();
            if raw.len() != inner.len() || raw.is_empty() {
              return Ok(unevaluated("Delete", args));
            }
            // Normalize each index against the original structure
            let mut cursor = args[0].clone();
            let mut norm = Vec::with_capacity(raw.len());
            for (depth, &ix) in raw.iter().enumerate() {
              let Some((sub_items, _)) = parts_and_head(&cursor) else {
                crate::emit_message(&crate::syntax::format_message_with_expr(
                  &format!("Delete::partw: Part {} of ", raw[depth]),
                  &cursor,
                  " does not exist.",
                ));
                return Ok(unevaluated("Delete", args));
              };
              let len = sub_items.len() as i128;
              let pos_ix = if ix > 0 { ix } else { len + ix + 1 };
              if pos_ix < 1 || pos_ix > len {
                partw_path(&raw);
                return Ok(unevaluated("Delete", args));
              }
              norm.push(pos_ix);
              if depth + 1 < raw.len() {
                cursor = sub_items[(pos_ix - 1) as usize].clone();
              }
            }
            positions.push(norm);
          }
        }
        positions.sort();
        positions.dedup();
        let mut result = args[0].clone();
        for pos in positions.iter().rev() {
          if pos.len() == 1 {
            let Some((cur_items, cur_head)) = parts_and_head(&result) else {
              return Ok(result);
            };
            result = delete_at_position_general(
              &cur_items,
              pos[0],
              cur_head.as_deref(),
            );
          } else if let Ok(v) = delete_at_deep_position(&result, pos)? {
            result = v;
          } else {
            partw_path(pos);
            return Ok(unevaluated("Delete", args));
          }
        }
        // Evaluate once after all structural deletions (e.g. Power[] -> 1).
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
      // Multi-part position: Delete[expr, {i, j, ...}]
      let pos: Vec<i128> = pos_list.iter().filter_map(expr_to_i128).collect();
      if pos.len() == pos_list.len() {
        let len = items.len() as i128;
        if pos.len() == 1 && (-len..=len).contains(&pos[0]) {
          let deleted = delete_at_position_general(items, pos[0], head_name);
          return crate::evaluator::evaluate_expr_to_expr(&deleted);
        }
        match delete_at_deep_position(&args[0], &pos)? {
          Ok(v) => return crate::evaluator::evaluate_expr_to_expr(&v),
          Err(fail) => {
            // Descent into an atom names the inner subject (Part 1
            // of b); an out-of-range final index names the full path
            let atomic = !matches!(
              fail.subject,
              Expr::List(_) | Expr::FunctionCall { .. }
            );
            if atomic {
              crate::emit_message(&crate::syntax::format_message_with_expr(
                &format!("Delete::partw: Part {} of ", fail.index),
                &fail.subject,
                " does not exist.",
              ));
            } else {
              crate::emit_message(&crate::syntax::format_message_with_expr(
                &format!(
                  "Delete::partw: Part {{{}}} of ",
                  pos
                    .iter()
                    .map(std::string::ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
                ),
                &args[0],
                " does not exist.",
              ));
            }
            return Ok(unevaluated("Delete", args));
          }
        }
      }
    }
    Expr::String(_) => {
      crate::emit_message(&crate::syntax::format_message_slots(
        "Delete::psl: Position specification {} in {} is not a \
         machine-sized integer or a list of machine-sized integers.",
        &[&args[1], &args[0]],
      ));
    }
    _ => {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "Delete::pkspec: The expression ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text(
          " cannot be used as a part specification. Use Key[".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text("] instead.".to_string()),
      ]));
    }
  }

  Ok(unevaluated("Delete", args))
}

/// Delete element at a single flat position in an expression
fn delete_at_position_general(
  items: &[Expr],
  pos: i128,
  head_name: Option<&str>,
) -> Expr {
  let wrap = |result_items: Vec<Expr>| -> Expr {
    match head_name {
      Some(h) => call(h, result_items),
      None => Expr::List(result_items.into()),
    }
  };
  let len = items.len() as i128;
  let idx = if pos > 0 {
    (pos - 1) as usize
  } else if pos < 0 {
    (len + pos) as usize
  } else {
    // Position 0 = delete the head, return Sequence[args...]
    return unevaluated("Sequence", items);
  };
  if idx >= items.len() {
    return wrap(items.to_vec());
  }
  let mut result = items.to_vec();
  result.remove(idx);
  wrap(result)
}

/// Delete element at a deep multi-part position {i, j, ...}.
/// On an out-of-range or atom-descent failure, returns the failing index
/// together with the sub-expression it could not index into (for
/// wolframscript-matching error messages).
pub(crate) struct DeepDeleteFailure {
  pub(crate) index: i128,
  pub(crate) subject: Expr,
}

fn delete_at_deep_position(
  expr: &Expr,
  pos: &[i128],
) -> Result<Result<Expr, DeepDeleteFailure>, InterpreterError> {
  if pos.is_empty() {
    return Ok(Ok(expr.clone()));
  }
  let (items, head): (Vec<Expr>, Option<String>) = match parts_and_head(expr) {
    Some(p) => p,
    None => {
      return Ok(Err(DeepDeleteFailure {
        index: pos[0],
        subject: expr.clone(),
      }));
    }
  };

  // Position 0 at this level → delete the head. Mathematica folds an
  // "unheaded" argument list into the parent by turning it into a
  // Sequence so the outer head absorbs it.
  if pos[0] == 0 {
    let unheaded = call("Sequence", items);
    if pos.len() == 1 {
      return Ok(Ok(unheaded));
    }
    return Ok(Err(DeepDeleteFailure {
      index: pos[1],
      subject: unheaded,
    }));
  }

  let len = items.len() as i128;
  let idx = if pos[0] > 0 && pos[0] <= len {
    (pos[0] - 1) as usize
  } else if pos[0] < 0 && (-pos[0]) <= len {
    (len + pos[0]) as usize
  } else {
    return Ok(Err(DeepDeleteFailure {
      index: pos[0],
      subject: expr.clone(),
    }));
  };

  let rebuild = |new_items: Vec<Expr>| -> Expr {
    match &head {
      Some(h) => flatten_sequences(Expr::FunctionCall {
        name: h.clone(),
        args: new_items.into(),
      }),
      None => flatten_sequences(Expr::List(new_items.into())),
    }
  };

  if pos.len() == 1 {
    let mut result = items;
    result.remove(idx);
    Ok(Ok(rebuild(result)))
  } else {
    match delete_at_deep_position(&items[idx], &pos[1..])? {
      Ok(sub) => {
        let mut result = items.clone();
        result[idx] = sub;
        Ok(Ok(rebuild(result)))
      }
      Err(fail) => Ok(Err(fail)),
    }
  }
}

/// Splice any top-level `Sequence[...]` args into their parent — matches
/// Mathematica's post-evaluation Sequence-flattening rule.
fn flatten_sequences(expr: Expr) -> Expr {
  let splice = |items: &[Expr]| -> Vec<Expr> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
      if let Expr::FunctionCall {
        name: inner_name,
        args: inner_args,
      } = item
        && inner_name == "Sequence"
      {
        out.extend(inner_args.iter().cloned());
      } else {
        out.push(item.clone());
      }
    }
    out
  };
  match &expr {
    Expr::List(items) => Expr::List(splice(items).into()),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: splice(args).into(),
    },
    _ => expr,
  }
}
