use super::*;

fn expr_to_i64(expr: &Expr) -> Option<i64> {
  match expr {
    Expr::Integer(n) => Some(*n as i64),
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      n.to_i64()
    }
    Expr::Real(f) => Some(*f as i64),
    _ => None,
  }
}

fn part_take_unevaluated(expr: &Expr, index: &Expr) -> Expr {
  Expr::Part {
    expr: Box::new(expr.clone()),
    index: Box::new(index.clone()),
  }
}

/// `a | b | c` (Alternatives) is a flat, associative head in WL but is stored
/// as a nested BinaryOp chain. Rewrite it into a flattened
/// `Alternatives[a, b, c]` FunctionCall so positional operations (Part, Take,
/// …) see all operands as siblings, matching wolframscript. Returns `None`
/// when `expr` is not such a chain.
pub fn flatten_alternatives_binop(expr: &Expr) -> Option<Expr> {
  fn gather(e: &Expr, out: &mut Vec<Expr>) -> bool {
    if let Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left,
      right,
    } = e
    {
      gather(left, out);
      gather(right, out);
      true
    } else {
      out.push(e.clone());
      false
    }
  }
  // Anything but an Alternatives node is left alone without copying it.
  if !matches!(
    expr,
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      ..
    }
  ) {
    return None;
  }
  let mut parts = Vec::new();
  gather(expr, &mut parts);
  Some(call("Alternatives", parts))
}

fn part_take_warn(expr: &Expr, start: i64, end: i64) {
  crate::emit_message_to_stdout(&crate::syntax::message_with_expr_2d(
    &format!("Part::take: Cannot take positions {start} through {end} in "),
    expr,
    ".",
  ));
}

/// `Part::partw` about a position `expr` lacks, quoting `expr` in
/// OutputForm as the kernel does.
fn part_missing_warn(position: &str, expr: &Expr) {
  crate::emit_message_to_stdout(&crate::syntax::message_with_expr_2d(
    &format!("Part::partw: Part {position} of "),
    expr,
    " does not exist.",
  ));
}

/// A span endpoint as a position in a part of length `len`: an integer, or
/// `UpTo[n]`, which stands for `Min[n, len]` at either end of the span
/// (`l[[2 ;; UpTo[9]]]` stops at the last element, `{}[[1 ;; UpTo[3]]]` is
/// `{}`).
fn span_endpoint(e: &Expr, len: i64) -> Option<i64> {
  match e {
    Expr::FunctionCall { name, args } if name == "UpTo" && args.len() == 1 => {
      expr_to_i64(&args[0])
        .filter(|n| *n >= 0)
        .map(|n| n.min(len))
    }
    other => expr_to_i64(other),
  }
}

fn extract_span_from_items(
  expr: &Expr,
  index: &Expr,
  items: &[Expr],
  start_expr: &Expr,
  end_expr: &Expr,
  step_expr: Option<&Expr>,
  rebuild: impl FnOnce(Vec<Expr>) -> Expr,
) -> Result<Expr, InterpreterError> {
  let whole = |e: &Expr| match e {
    Expr::Integer(_) | Expr::BigInteger(_) => true,
    Expr::Real(f) => f.fract() == 0.0,
    Expr::Identifier(s) => s == "All",
    Expr::FunctionCall { name, args } => {
      name == "UpTo"
        && matches!(&args[..], [n] if matches!(n, Expr::Integer(0..))
          || crate::functions::calculus_ast::is_infinity(n))
    }
    _ => false,
  };
  if [Some(start_expr), Some(end_expr), step_expr]
    .into_iter()
    .flatten()
    .any(|e| !whole(e))
  {
    crate::emit_message_to_stdout(&crate::syntax::format_message_with_expr(
      "Part::span: ",
      index,
      " is not a valid Span specification. A Span specification should be 1, \
       2 or 3 machine-sized integers separated by ;;. (Any of the integers \
       can be omitted or replaced with All.)",
    ));
    return Ok(part_take_unevaluated(expr, index));
  }
  let len = items.len() as i64;
  let start_raw = if matches!(start_expr, Expr::Identifier(s) if s == "All") {
    1
  } else if let Some(v) = span_endpoint(start_expr, len) {
    v
  } else {
    return Ok(part_take_unevaluated(expr, index));
  };
  let step = match step_expr {
    Some(e) => match expr_to_i64(e) {
      Some(v) => v,
      None => return Ok(part_take_unevaluated(expr, index)),
    },
    None => 1,
  };
  if step == 0 {
    let end_raw = if matches!(end_expr, Expr::Identifier(s) if s == "All") {
      len
    } else if let Some(v) = span_endpoint(end_expr, len) {
      v
    } else {
      return Ok(part_take_unevaluated(expr, index));
    };
    part_take_warn(expr, start_raw, end_raw);
    return Ok(part_take_unevaluated(expr, index));
  }
  let end_raw = if matches!(end_expr, Expr::Identifier(s) if s == "All") {
    if step < 0 { -1 } else { len }
  } else if let Some(v) = span_endpoint(end_expr, len) {
    v
  } else {
    return Ok(part_take_unevaluated(expr, index));
  };
  // An open end is reported as `-1`, as wolframscript writes it:
  // `{1, 2, 3}[[5 ;;]]` cannot take positions 5 through -1.
  let end_shown = if matches!(end_expr, Expr::Identifier(s) if s == "All") {
    -1
  } else {
    end_raw
  };

  // The positions Take would pick: Part reads a span exactly as Take reads
  // `{m, n, s}`.
  let Some(positions) =
    crate::functions::list_helpers_ast::step_range_positions(
      i128::from(len),
      i128::from(start_raw),
      i128::from(end_raw),
      i128::from(step),
    )
  else {
    // (The number of an `UpTo` is shown as given.)
    let shown = |e: &Expr, value: i64| match e {
      Expr::FunctionCall { name, args }
        if name == "UpTo" && args.len() == 1 =>
      {
        expr_to_i64(&args[0]).unwrap_or(value)
      }
      _ => value,
    };
    part_take_warn(
      expr,
      shown(start_expr, start_raw),
      shown(end_expr, end_shown),
    );
    return Ok(part_take_unevaluated(expr, index));
  };
  if positions.is_empty() {
    // An empty span of a call evaluates: `Plus[a, b, c, d][[-1 ;; -2]]` is
    // `0`.
    let empty = rebuild(Vec::new());
    return crate::evaluator::evaluate_expr_to_expr(&empty);
  }
  Ok(rebuild(
    positions.into_iter().map(|i| items[i].clone()).collect(),
  ))
}

/// Whether `taken` is the unevaluated `obj[[index]]` that a failed extraction
/// hands back, as opposed to a piece of `obj` that is a `Part` expression
/// itself (the `x[[2]]` held inside `Dynamic[x[[2]]]`).
pub fn part_failed(obj: &Expr, taken: &Expr, index: &Expr) -> bool {
  // `Expr` has no structural equality; the printed forms stand in for it
  // (only reached once the extraction came back as a `Part`).
  let Expr::Part { expr, index: i } = taken else {
    return false;
  };
  // A structural match settles it without printing: rendering a large
  // object on every failed access made `s[[i, j]]` over an n×n Table cost
  // the object's size n² times.
  let same = |a: &Expr, b: &Expr| {
    crate::evaluator::pattern_matching::expr_equal(a, b)
      || crate::syntax::format_expr(a, crate::syntax::ExprForm::Output)
        == crate::syntax::format_expr(b, crate::syntax::ExprForm::Output)
  };
  same(i, index) && same(expr, obj)
}

/// Get the innermost base of nested Part expressions
pub fn get_part_base(expr: &Expr) -> &Expr {
  match expr {
    Expr::Part { expr: inner, .. } => get_part_base(inner),
    _ => expr,
  }
}

/// Why a Part specification could not be taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartFailure {
  /// An index was left over at an atom: the specification is longer than the
  /// depth of the object (`Part::partd`).
  TooDeep,
  /// Any other failure (an index out of range, a span that cannot be taken),
  /// already reported by the extraction that failed.
  Other,
}

/// Apply a chain of Part indices to an expression, handling All by mapping
/// over elements. A specification that cannot be taken comes back as the
/// whole `Part` expression, unevaluated.
pub fn apply_part_indices(
  expr: &Expr,
  indices: &[Expr],
) -> Result<Expr, InterpreterError> {
  Ok(match try_apply_part_indices(expr, indices)? {
    Ok(part) => part,
    Err(_) => indices.iter().fold(expr.clone(), |acc, idx| Expr::Part {
      expr: Box::new(acc),
      index: Box::new(idx.clone()),
    }),
  })
}

/// Whether Part treats `expr` as an atom: it has no parts but its head.
pub(crate) fn is_part_atom(expr: &Expr) -> bool {
  // The infinities are `DirectedInfinity` calls.
  if crate::functions::expr_form::infinity_children(expr).is_some() {
    return false;
  }
  matches!(
    expr,
    Expr::Identifier(_)
      | Expr::Constant(_)
      | Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(_, _)
      | Expr::String(_)
  ) || is_atomic_number_expr(expr)
    || crate::functions::predicate_ast::is_fully_atomic_object(expr)
}

/// Map the remaining indices over the parts of `expr`, keeping its head.
/// `None` if `expr` has no part list to map over.
fn map_part_indices(
  expr: &Expr,
  rest: &[Expr],
) -> Result<Option<Result<Expr, PartFailure>>, InterpreterError> {
  let map_all = |items: &[Expr]| -> Result<
    Result<Vec<Expr>, PartFailure>,
    InterpreterError,
  > {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
      match try_apply_part_indices(item, rest)? {
        Ok(part) => out.push(part),
        Err(failure) => return Ok(Err(failure)),
      }
    }
    Ok(Ok(out))
  };
  Ok(Some(match expr {
    Expr::List(items) => map_all(items)?.map(|v| Expr::List(v.into())),
    Expr::FunctionCall { name, args } => {
      map_all(args)?.map(|v| Expr::FunctionCall {
        name: name.clone(),
        args: v.into(),
      })
    }
    Expr::Association(pairs) => {
      let mut out = Vec::with_capacity(pairs.len());
      for (key, value) in pairs {
        match try_apply_part_indices(value, rest)? {
          Ok(part) => out.push((key.clone(), part)),
          Err(failure) => return Ok(Some(Err(failure))),
        }
      }
      Ok(Expr::Association(out))
    }
    _ => return Ok(None),
  }))
}

thread_local! {
  /// Set by [`try_apply_part_indices`] when it takes a piece out of an
  /// expression whose head holds its arguments: the piece leaves the wrapper
  /// that kept it unevaluated, so the result has to be evaluated.
  static LIFTED_FROM_HELD: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// Whether the last [`try_apply_part_indices`] took a piece out of a held
/// expression; clears the flag.
pub fn take_lifted_from_held() -> bool {
  LIFTED_FROM_HELD.with(|f| f.replace(false))
}

/// Take part `idx` of `expr`, reporting a failed extraction.
fn take_part_step(
  expr: &Expr,
  idx: &Expr,
) -> Result<Result<Expr, PartFailure>, InterpreterError> {
  // An atom has no parts — except part 0, its head. A span is left to the
  // extraction, which reports it (`Part::take`).
  if is_part_atom(expr)
    && (matches!(idx, Expr::List(_))
      || matches!(idx, Expr::Integer(n) if *n != 0)
      || matches!(idx, Expr::BigInteger(_)))
  {
    return Ok(Err(PartFailure::TooDeep));
  }
  let taken = extract_part_ast(expr, idx)?;
  if part_failed(expr, &taken, idx) {
    return Ok(Err(PartFailure::Other));
  }
  if crate::evaluator::core_eval::head_holds_arguments(expr)
    && !matches!(idx, Expr::FunctionCall { name, .. } if name == "Span")
    && !matches!(idx, Expr::List(_))
  {
    LIFTED_FROM_HELD.with(|f| f.set(true));
  }
  Ok(Ok(taken))
}

/// [`apply_part_indices`], telling a specification that cannot be taken
/// apart from a result.
pub fn try_apply_part_indices(
  expr: &Expr,
  indices: &[Expr],
) -> Result<Result<Expr, PartFailure>, InterpreterError> {
  if indices.is_empty() {
    return Ok(Ok(expr.clone()));
  }
  // No parts of an atom or a call are its head applied to nothing, which
  // has no parts left for the later indices: `1.5[[{}, 1]]` is `Real[]`.
  if matches!(&indices[0], Expr::List(items) if items.is_empty())
    && !matches!(expr, Expr::List(_) | Expr::Association(_))
  {
    return extract_part_ast(expr, &indices[0]).map(Ok);
  }
  // A NumericArray indexes the array it stands for (see
  // `extract_part_ast_rest`), with every index — `All` included — applied
  // to that array rather than to the wrapper's arguments.
  if let Expr::FunctionCall { name, args: na } = expr
    && name == "NumericArray"
    && (na.len() == 1 || na.len() == 2)
    && matches!(&na[0], Expr::List(_))
  {
    let part = match try_apply_part_indices(&na[0], indices)? {
      Ok(part) => part,
      Err(failure) => return Ok(Err(failure)),
    };
    if matches!(part, Expr::List(_)) {
      let mut wrap = vec![part];
      wrap.extend(na.get(1).cloned());
      return crate::evaluator::evaluate_function_call_ast(
        "NumericArray",
        &wrap,
      )
      .map(Ok);
    }
    return Ok(Ok(part));
  }
  // A SparseArray, likewise, indexes the dense array it stands for — `All`
  // included — and an array part of it is a SparseArray again.
  // (Its heads are those of the array, except for its own.)
  if let Expr::FunctionCall { name, args: sa } = expr
    && name == "SparseArray"
    && sa.len() == 4
    && indices.len() > 1
    && indices[1..].iter().any(|i| matches!(i, Expr::Integer(0)))
    && let dense = crate::functions::list_helpers_ast::sparse_array_ast(sa)?
    && matches!(dense, Expr::List(_))
  {
    return try_apply_part_indices(&dense, indices);
  }
  if let Expr::FunctionCall { name, args: sa } = expr
    && name == "SparseArray"
    && sa.len() == 4
    && indices.len() > 1
    && let Some(part) = sparse_array_part(sa, indices)
  {
    return part.map(Ok);
  }
  if let Some(call) = sparse_part_missing(expr, indices) {
    return Ok(Ok(call));
  }
  if let Expr::FunctionCall { name, args: sa } = expr
    && name == "SparseArray"
    && sa.len() == 4
    && indices.len() > 1
  {
    let dense = crate::functions::list_helpers_ast::sparse_array_ast(sa)?;
    if matches!(&dense, Expr::List(_)) {
      let part = match try_apply_part_indices(&dense, indices)? {
        Ok(part) => part,
        Err(failure) => return Ok(Err(failure)),
      };
      if matches!(part, Expr::List(_)) {
        return crate::evaluator::evaluate_function_call_ast(
          "SparseArray",
          &[part],
        )
        .map(Ok);
      }
      return Ok(Ok(part));
    }
  }
  if let Some(part) =
    crate::functions::linear_algebra_ast::symmetrized_array_part(expr, indices)
  {
    return part.map(Ok);
  }
  if let Some(dense) =
    crate::functions::linear_algebra_ast::structured_matrix_to_dense(expr)
  {
    return try_apply_part_indices(&dense, indices);
  }
  let idx = &indices[0];
  let rest = &indices[1..];
  if matches!(idx, Expr::Identifier(s) if s == "All") {
    // `All` takes every part of an atom too — there are none, so the result
    // is its head with no arguments: `x[[All]]` is `Symbol[]`, and the
    // remaining indices have nothing to be mapped over.
    if is_part_atom(expr) {
      let head = crate::evaluator::pattern_matching::get_expr_head(expr);
      return Ok(Ok(Expr::FunctionCall {
        name: head,
        args: vec![].into(),
      }));
    }
    if rest.is_empty() {
      return Ok(Ok(expr.clone()));
    }
    if let Some(mapped) = map_part_indices(expr, rest)? {
      return Ok(mapped);
    }
    // Any other compound form (a rule, an operator kept in its own node):
    // take all of its parts as a span, which hands them back under the same
    // head, and map over those.
    let span = Expr::FunctionCall {
      name: "Span".to_string(),
      args: vec![Expr::Integer(1), Expr::Integer(-1)].into(),
    };
    let all_parts = match take_part_step(expr, &span)? {
      Ok(parts) => parts,
      Err(failure) => return Ok(Err(failure)),
    };
    Ok(map_part_indices(&all_parts, rest)?.unwrap_or(Err(PartFailure::Other)))
  } else if let Expr::List(sub_indices) = idx {
    // Part[expr, {i1, i2, ...}, rest...] → {Part[expr, i1, rest...], ...}
    // (map remaining indices over each extracted element, like All does)
    if rest.is_empty() {
      return take_part_step(expr, idx);
    }
    // A position the expression lacks fails the whole list, which reports
    // it.
    if let Some(len) = positional_length(expr)
      && let Some(positions) = sub_indices
        .iter()
        .map(simple_position)
        .collect::<Option<Vec<i64>>>()
      && positions.iter().any(|p| p.unsigned_abs() > len as u64)
    {
      return take_part_step(expr, idx);
    }
    let mut results = Vec::with_capacity(sub_indices.len());
    for sub_idx in sub_indices {
      let extracted = match take_part_step(expr, sub_idx)? {
        Ok(part) => part,
        Err(failure) => return Ok(Err(failure)),
      };
      match try_apply_part_indices(&extracted, rest)? {
        Ok(part) => results.push(part),
        Err(failure) => return Ok(Err(failure)),
      }
    }
    Ok(Ok(Expr::List(results.into())))
  } else if let Expr::FunctionCall { name, .. } = idx
    && name == "Span"
    && !rest.is_empty()
  {
    // Part[expr, Span[...], rest...] → map remaining indices
    // over each element of the extracted sub-list, the same way a bare
    // list-of-positions index does.
    let extracted = match take_part_step(expr, idx)? {
      Ok(part) => part,
      Err(failure) => return Ok(Err(failure)),
    };
    match map_part_indices(&extracted, rest)? {
      Some(mapped) => Ok(mapped),
      None => try_apply_part_indices(&extracted, rest),
    }
  } else {
    // Normal index: extract, then continue with remaining indices
    let extracted = match take_part_step(expr, idx)? {
      Ok(part) => part,
      Err(failure) => return Ok(Err(failure)),
    };
    try_apply_part_indices(&extracted, rest)
  }
}

thread_local! {
  /// The symbols whose stored value was rebuilt by a Part assignment. Such a
  /// value is stored the way it was assembled, without being evaluated again
  /// — that is what wolframscript does, and reading the symbol is what
  /// evaluates it. So `a = sC f[x]; a[[1]] = 1` leaves `Times[1, f[x]]`
  /// behind, and a later `a[[2]] = …` really does address *that* expression's
  /// second part, while `a` itself reads back as `f[x]`.
  ///
  /// Every other stored value came from evaluating a right-hand side and is
  /// already in evaluated form, so the far more common `bigTable[[i]]` never
  /// pays for a re-evaluation it cannot need.
  static PART_ASSIGNED: crate::epoch::EpochCell<std::collections::HashSet<String>> =
    crate::epoch::EpochCell::new(std::collections::HashSet::new());
}

/// Remember that `var_name`'s value was rebuilt by a Part assignment.
pub fn note_part_assigned(var_name: &str) {
  PART_ASSIGNED.with(|set| {
    set
      .borrow_mut_own_value(var_name)
      .insert(var_name.to_string())
  });
}

/// Forget it again — the symbol has just been given a whole new value, which
/// arrived evaluated.
pub fn forget_part_assigned(var_name: &str) {
  PART_ASSIGNED.with(|set| {
    let mut set = set.borrow_mut_own_value(var_name);
    if !set.is_empty() {
      set.remove(var_name);
    }
  });
}

/// Evaluate what was read out of `var_name` unless it is finished data: a
/// Part assignment can have left it unevaluated, and a symbolic piece
/// evaluates in the current environment (`r = {f[t] -> g[t]}` read as
/// `r[[1]]` inside `Table[…, {t, 1, 2}]` is `f[1] -> g[1]`). A piece
/// taken out of a stored list is otherwise handed over as it stands.
pub fn evaluate_if_part_assigned(
  var_name: &str,
  part: Expr,
) -> Result<Expr, InterpreterError> {
  // An unevaluated `Part` (the stored value had no such part) is the
  // answer itself; evaluating it would only extract it again.
  if !matches!(part, Expr::Part { .. })
    && (was_part_assigned(var_name)
      || !crate::evaluator::core_eval::is_inert_data(&part))
  {
    evaluate_expr_to_expr(&part)
  } else {
    Ok(part)
  }
}

fn was_part_assigned(var_name: &str) -> bool {
  PART_ASSIGNED
    .with(|set| !set.borrow().is_empty() && set.borrow().contains(var_name))
}

/// Evaluate the base expression of a Part, with optimization for identifiers
/// in ENV.
///
/// A stored value is handed back as it stands unless a Part assignment left
/// it unevaluated — see `PART_ASSIGNED` — since re-walking a whole table on
/// every `a[[i]]` is what this shortcut exists to avoid. A list is handed
/// back either way: evaluating one is what makes filling a table quadratic,
/// and its elements were evaluated as they were assigned.
pub fn eval_part_base(e: &Expr) -> Result<Expr, InterpreterError> {
  if let Expr::Identifier(var_name) = e {
    let stored =
      match crate::evaluator::core_eval::stored_value_for_lookup(var_name) {
        Some(StoredValue::ExprVal(stored)) => Some(stored),
        _ => None,
      };
    if let Some(stored) = stored {
      // `x := body` (SetDelayed) stores `body` unevaluated — plain
      // identifier lookup re-evaluates it every access (see
      // `needs_reevaluation` in core_eval), and Part must match that or a
      // symbol whose delayed value is a function call (`getCoor := bar[p]`)
      // hands the raw call to `extract_part_ast` and misreads its argument
      // count as a part depth (`getCoor[[2, 2]]` reporting
      // `Part::partw: Part 2 of bar[p] does not exist`). A stored `List` is
      // exempt: `Set`/`SetDelayed` both evaluate a list literal's elements
      // as they are built (`Table`, list assignment, …), so re-walking it
      // here on every access would only pay an O(n) needs_reevaluation scan
      // for no benefit — the table-filling cost this shortcut exists to
      // avoid (see module docs above).
      let needs_eval = !matches!(stored, Expr::List(_))
        && (was_part_assigned(var_name)
          || crate::evaluator::core_eval::needs_reevaluation(
            &stored, var_name,
          ));
      return if needs_eval {
        evaluate_expr_to_expr(&stored)
      } else {
        Ok(stored)
      };
    }
  }
  evaluate_expr_to_expr(e)
}

/// Whether the leading integers of `indices` address parts of nested lists.
pub fn integer_path_exists(expr: &Expr, indices: &[Expr]) -> bool {
  let mut current = expr;
  for index in indices {
    let Expr::Integer(i) = index else {
      return true;
    };
    let items = match current {
      Expr::List(items) => items,
      Expr::Integer(_) | Expr::Real(_) | Expr::Identifier(_) => return *i == 0,
      _ => return true,
    };
    let Some(at) = usize::try_from(i.unsigned_abs())
      .ok()
      .filter(|at| *at <= items.len())
    else {
      return false;
    };
    if at == 0 {
      return true;
    }
    current = if *i > 0 {
      &items[at - 1]
    } else {
      &items[items.len() - at]
    };
  }
  true
}

/// Number of positionally-indexable parts of `expr`, or `None` for atoms and
/// expressions (like ByteArray) whose part count differs from their argument
/// count. Used to validate a list-of-positions spec atomically.
fn positional_length(expr: &Expr) -> Option<usize> {
  match expr {
    Expr::List(items) => Some(items.len()),
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => Some(2),
    Expr::FunctionCall { name, args } if name != "ByteArray" => {
      Some(args.len())
    }
    _ => None,
  }
}

/// Rewrap the elements selected by a list-of-positions spec with the head of
/// the original expression: `f[a,b,c][[{1,3}]]` is `f[a, c]`, `(x->y)[[{1,2}]]`
/// is `x -> y`, and a List keeps the List head. Only used on expressions that
/// `positional_length` accepts.
fn rewrap_part_list(expr: &Expr, elems: Vec<Expr>) -> Expr {
  match expr {
    Expr::FunctionCall { name, .. } => Expr::FunctionCall {
      name: name.clone(),
      args: elems.into(),
    },
    Expr::Rule { .. } if elems.len() == 2 => {
      rule_expr(elems[0].clone(), elems[1].clone())
    }
    Expr::RuleDelayed { .. } if elems.len() == 2 => {
      rule_delayed_expr(elems[0].clone(), elems[1].clone())
    }
    _ => Expr::List(elems.into()),
  }
}

/// Concrete integer position from an index expression (Integer, integer-valued
/// Real, or BigInteger), or `None` for anything else.
fn simple_position(e: &Expr) -> Option<i64> {
  match e {
    Expr::Integer(n) => Some(*n as i64),
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      n.to_i64()
    }
    Expr::Real(f) if f.is_finite() && f.fract() == 0.0 => Some(*f as i64),
    _ => None,
  }
}

/// The first index of a Part spec that cannot address a part of anything:
/// a symbol other than `All`, a non-integer number, an arbitrary
/// expression, or a list holding anything but positions and keys. WL
/// rejects such a spec with Part::pkspec1 before it looks at the object, so
/// `x[[1 + y]]` reports the spec rather than the depth. Spans and `UpTo`
/// carry their own messages and are left to `extract_part_ast`.
pub fn invalid_part_spec(indices: &[Expr]) -> Option<&Expr> {
  let position_or_key = |e: &Expr| {
    simple_position(e).is_some()
      || matches!(e, Expr::BigInteger(_) | Expr::String(_))
      || matches!(e, Expr::FunctionCall { name, args }
        if name == "Key" && args.len() == 1)
  };
  indices.iter().find(|idx| {
    let valid = position_or_key(idx)
      || matches!(idx, Expr::Identifier(s) if s == "All")
      || matches!(idx, Expr::FunctionCall { name, .. }
        if name == "Span" || name == "UpTo")
      || matches!(idx, Expr::List(items) if items.iter().all(position_or_key));
    !valid
  })
}

/// `Key[]` or `Key[a, b]`, which name no key.
pub fn is_malformed_key(index: &Expr) -> bool {
  matches!(index, Expr::FunctionCall { name, args }
    if name == "Key" && args.len() != 1)
}

/// Append an evaluated Part index to `indices`. Part has no SequenceHold,
/// so an index that evaluated to a Sequence splices into several:
/// `m[[Sequence @@ {i, j}]]` is `m[[i, j]]`, and `m[[Sequence[]]]` is `m`.
pub fn push_part_index(indices: &mut Vec<Expr>, evaluated: Expr) {
  match &evaluated {
    Expr::FunctionCall { name, args } if name == "Sequence" => {
      indices.extend(args.iter().cloned());
    }
    _ => indices.push(evaluated),
  }
}

/// Emit Part::pkspec1 for `index`.
pub fn emit_pkspec1(index: &Expr) {
  if is_malformed_key(index) {
    crate::emit_message_to_stdout(&crate::syntax::format_message_with_expr(
      "Part::pspec1: Part specification ",
      index,
      " is not applicable.",
    ));
    return;
  }
  crate::emit_message_to_stdout(&crate::syntax::format_message_with_expr(
    "Part::pkspec1: The expression ",
    index,
    " cannot be used as a part specification.",
  ));
}

/// Extract part from expression on AST (expr[[index]])
pub fn extract_part_ast(
  expr: &Expr,
  index: &Expr,
) -> Result<Expr, InterpreterError> {
  // Normalize a nested Alternatives chain (`a | b | c`) into a flat
  // Alternatives[a, b, c] so positional access matches wolframscript.
  if let Some(flat) = flatten_alternatives_binop(expr) {
    return extract_part_ast(&flat, index);
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "Times"
    && let Some(factors) =
      crate::functions::expr_form::with_complex_coefficient(args)
  {
    return extract_part_ast(&crate::helpers::call(name, factors), index)
      .map(|part| crate::functions::expr_form::split_complex_factors(&part));
  }

  // A slot outside a function is the compound `Slot[n]`: `#[[1]]` is `1`
  // (so `#[[1]] > 0` is `True` once evaluated), and `#[[2]]` is an
  // out-of-range part. A pattern is likewise `Pattern[x, Blank[…]]`.
  if matches!(
    expr,
    Expr::Slot(_) | Expr::SlotSequence(_) | Expr::Pattern { .. }
  ) && let Some(call) =
    crate::functions::list_helpers_ast::sorting::slot_as_call(expr)
  {
    return extract_part_ast(&call, index);
  }
  // The infinities are DirectedInfinity calls: `Infinity[[1]]` is `1`.
  if let Some(children) = crate::functions::expr_form::infinity_children(expr) {
    let directed = Expr::FunctionCall {
      name: "DirectedInfinity".to_string(),
      args: children.into(),
    };
    let taken = extract_part_ast(&directed, index)?;
    return Ok(if part_failed(&directed, &taken, index) {
      part_take_unevaluated(expr, index)
    } else {
      taken
    });
  }
  // An unevaluated part (`Hold[{a}[[1]]][[1]]`) is the call `Part[{a}, 1]`.
  if matches!(expr, Expr::Part { .. })
    && let Some((head, args)) =
      crate::functions::list_helpers_ast::expr_to_head_args(expr)
  {
    return extract_part_ast(
      &Expr::FunctionCall {
        name: head,
        args: args.into(),
      },
      index,
    );
  }

  // No parts at all are the head applied to nothing, for an atom too:
  // `(-1)[[{}]]` is `Integer[]` and `(a -> b)[[{}]]` is `Rule[]`.
  if matches!(index, Expr::List(items) if items.is_empty())
    && !matches!(expr, Expr::List(_) | Expr::Association(_))
    && crate::functions::dataset_ast::dataset_contents(expr).is_none()
  {
    let head =
      crate::functions::predicate_ast::head_ast(std::slice::from_ref(expr))?;
    // (Evaluated here, once: `Symbol[]` reports its missing argument.)
    return crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
      name: "Apply".to_string(),
      args: vec![head, Expr::List(vec![].into())].into(),
    });
  }

  // A Dataset indexes the data it wraps, not its `Dataset[data, type,
  // metadata]` structure. A part that is itself a collection stays a Dataset,
  // a scalar part comes out bare.
  if let Some(data) = crate::functions::dataset_ast::dataset_contents(expr) {
    let part = extract_part_ast(&data, index)?;
    return Ok(match &part {
      Expr::List(_) | Expr::Association(_) => {
        crate::functions::dataset_ast::dataset_ast(std::slice::from_ref(&part))
      }
      _ => part,
    });
  }

  if let Some(symbolic) = graphics_symbolic_form(expr) {
    return extract_part_ast(&symbolic, index);
  }

  if let Some(coords) = interpolating_function_coordinates_part(expr, index) {
    return Ok(coords);
  }

  // A span of an atom is a span of its (empty) part list: anything but an
  // empty span cannot be taken (`h[[2 ;; 3]]` is Part::take, not
  // Part::partd), and an empty one is the bare head, `h[[1 ;; 0]]` being
  // `Symbol[]`.
  if let Expr::FunctionCall { name, args } = index
    && name == "Span"
    && (args.len() == 2 || args.len() == 3)
    && is_part_atom(expr)
  {
    let head = crate::evaluator::pattern_matching::get_expr_head(expr);
    return extract_span_from_items(
      expr,
      index,
      &[],
      &args[0],
      &args[1],
      args.get(2),
      |_| Expr::FunctionCall {
        name: head,
        args: vec![].into(),
      },
    );
  }

  // A tree is an atom: Part cannot reach inside it, so the call stays
  // unevaluated and the caller reports Part::partd.
  if crate::functions::predicate_ast::is_fully_atomic_object(expr) {
    if matches!(index, Expr::Integer(0))
      && let Expr::FunctionCall { name, .. } = expr
    {
      return Ok(Expr::Identifier(name.clone()));
    }
    return Ok(Expr::Part {
      expr: Box::new(expr.clone()),
      index: Box::new(index.clone()),
    });
  }

  // A rational or a complex number is an atom as well, however it happens to
  // be stored: `(1/2)[[1]]` must not reach the `Rational[1, 2]` numerator,
  // and `(3 + 4 I)[[1]]` must not reach into the Plus-Times tree. Only part 0
  // — the head — resolves; anything else stays unevaluated for the caller to
  // report as Part::partd.
  if is_atomic_number_expr(expr) {
    if matches!(index, Expr::Integer(0)) {
      return crate::functions::predicate_ast::head_ast(std::slice::from_ref(
        expr,
      ));
    }
    return Ok(Expr::Part {
      expr: Box::new(expr.clone()),
      index: Box::new(index.clone()),
    });
  }
  extract_part_ast_rest(expr, index)
}

/// Part 3 of a one-dimensional `InterpolatingFunction` is its list of grid
/// coordinates in the Wolfram Language's layout (`f[[3, 1]]` is the grid of
/// sample points, the common idiom for the steps `NDSolve` took). Woxi keeps
/// the samples as `{x, y}` pairs or `{{x}, y, y'}` rows, so
/// that part is read through the function's "Coordinates" property.
fn interpolating_function_coordinates_part(
  expr: &Expr,
  index: &Expr,
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "InterpolatingFunction"
    || !matches!(index, Expr::Integer(3))
    || args.len() != 3
    || !matches!(args[2], Expr::Integer(_))
    || !matches!(&args[0], Expr::List(domain) if domain.len() == 1)
  {
    return None;
  }
  match crate::functions::ode_ast::evaluate_interpolating_function(
    args,
    &[Expr::String("Coordinates".to_string())],
  ) {
    Ok(coords @ Expr::List(_)) => Some(coords),
    _ => None,
  }
}

/// Whether `expr` is one of the numbers that Wolfram stores as a compound
/// expression but treats as an atom: a `Rational[n, d]` or a complex number.
/// The cheap shape test comes first so the hot Part paths (lists,
/// associations, …) never pay for the complex-number extraction.
pub(crate) fn is_atomic_number_expr(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::FunctionCall { .. } | Expr::BinaryOp { .. } | Expr::UnaryOp { .. }
  ) && crate::functions::predicate_ast::is_atomic_number(expr)
}

/// The symbolic `Graphics[…]` form of a rendered graphic, so the sequence
/// functions (`Part`, `First`, `Last`) can reach its primitives the way
/// Wolfram's do — `First[Plot[…]]` is the plot's line, not an error.
pub fn graphics_symbolic_form(expr: &Expr) -> Option<Expr> {
  // An image is an atom, as in the Wolfram Language: it has no parts.
  if matches!(expr, Expr::Image { .. }) {
    return None;
  }

  // A graphic that remembers its symbolic form (e.g. a plot's
  // `Graphics3D[GraphicsComplex[…], opts]`) uses it directly.
  if let Expr::Graphics {
    structure: Some(symbolic),
    ..
  } = expr
  {
    return Some(symbolic.as_ref().clone());
  }

  // A rendered 2D plot that kept its sampled curves (`PlotSource`)
  // reconstitutes them as primitives, so `ParametricPlot[…][[1]]` yields
  // something a surrounding `Graphics[{…}]` can draw — matching Wolfram
  // where part 1 of a plot is its primitives.
  if let Expr::Graphics {
    structure: None,
    source: Some(source),
    is_3d: false,
    ..
  } = expr
  {
    // A log axis is drawn in `Log` space: `First[LogPlot[E^x, {x, 0, 3}]]`
    // is a line with `y = x`.
    let source = crate::functions::graphics::log_scaled_plot_source(source);
    let source = source.as_ref();
    // Each series yields its curve group and its fill polygons; every fill
    // is placed before every curve (below), as in Wolfram's own plot
    // primitives, so a `Filling -> {1 -> {2}}` area never covers the line
    // of curve 1 when the primitives are drawn again.
    let (fill_groups, curve_groups): (Vec<Vec<Expr>>, Vec<Expr>) = source
      .series
      .iter()
      .enumerate()
      .map(|(index, s)| {
        let to_list = |pts: &[(f64, f64)]| {
          Expr::List(
            pts
              .iter()
              .filter(|(x, y)| x.is_finite() && y.is_finite())
              .map(|(x, y)| {
                Expr::List(vec![Expr::Real(*x), Expr::Real(*y)].into())
              })
              .collect(),
          )
        };
        let rgb_expr = crate::functions::plot::rgb_u8_expr;
        // A curve broken by gaps (an excluded pole, a `RegionFunction`
        // cut) is one `Line` per unbroken piece, as in Wolfram; joining
        // the pieces would draw chords across the gaps.
        let draws: Vec<Expr> = if s.is_scatter {
          vec![call1("Point", to_list(&s.points))]
        } else {
          // The plot's own y range clips the curve, as in Wolfram: the
          // pole of `First[Plot[1/x, {x, 0, 9}, PlotRange -> {0, 1.4}]]`
          // must not reach y = 10^6 and stretch the range of the
          // `Graphics` the line is drawn in. The cut is at the range
          // itself, not the padded one the plot is drawn in: a list plot's
          // line ends at its automatic range's top where it leaves out an
          // outlier, as in `ListLinePlot[{1, 2, 3, 500, 4}]`.
          let clip_y =
            crate::functions::graphics::plot_source_clip_y_range(source);
          let pieces: Vec<Vec<(f64, f64)>> = s
            .points
            .split(|(x, y)| !x.is_finite() || !y.is_finite())
            .filter(|run| !run.is_empty())
            .flat_map(|run| {
              crate::functions::graphics::clip_segment_to_y_range(run, clip_y)
            })
            .filter(|piece| !piece.is_empty())
            .collect();
          // A `ColorFunction` curve keeps its coloring as one color per
          // vertex, as in Wolfram: `First[Plot[…, ColorFunction -> f]]`
          // is a `Line[pts, VertexColors -> {…}]`.
          let line = |pts: &[(f64, f64)]| match &s.color_function {
            Some(cf) => {
              let colors: Option<Vec<Expr>> = pts
                .iter()
                .filter(|(x, y)| x.is_finite() && y.is_finite())
                .map(|&p| {
                  crate::functions::plot::color_function_color(
                    &cf.function,
                    cf.scaling,
                    p,
                    cf.ranges,
                  )
                  .map(|c| {
                    let mut channels =
                      vec![Expr::Real(c.r), Expr::Real(c.g), Expr::Real(c.b)];
                    if c.a < 1.0 {
                      channels.push(Expr::Real(c.a));
                    }
                    call("RGBColor", channels)
                  })
                })
                .collect();
              match colors {
                Some(colors) => call(
                  "Line",
                  vec![
                    to_list(pts),
                    Expr::Rule {
                      pattern: Box::new(Expr::Identifier(
                        "VertexColors".to_string(),
                      )),
                      replacement: Box::new(Expr::List(colors.into())),
                    },
                  ],
                ),
                None => call1("Line", to_list(pts)),
              }
            }
            None => call1("Line", to_list(pts)),
          };
          if pieces.is_empty() {
            vec![line(&s.points)]
          } else {
            pieces.iter().map(|r| line(r)).collect()
          }
        };
        let mut style = vec![crate::functions::plot::series_color_expr(s)];
        // A translucent curve (`PlotStyle -> Opacity[a]`, or a
        // `ColorFunction` returning `Directive[c, Opacity[a]]`) stays
        // translucent wherever its extracted primitives are drawn.
        if let Some(a) = s.opacity {
          style.insert(0, call1("Opacity", Expr::Real(a)));
        }
        // A curve keeps its weight and dashes: the plot draws it with
        // `AbsoluteThickness[2]` unless `PlotStyle` says otherwise, and the
        // extracted line is drawn the same way wherever it is placed. A
        // relative `Thickness[t]` stays relative, so the line scales with
        // the graphic it is placed in.
        if !s.is_scatter {
          style.push(crate::functions::graphics::series_thickness_expr(s, 2.0));
          style.extend(crate::functions::graphics::series_dashing_expr(
            s,
            source.image_size.0,
          ));
          // `Arrowheads` from `PlotStyle` stays on the curve, so that
          // `plot /. Line -> Arrow` draws the heads it specifies.
          if let Some(spec) = &s.arrowheads {
            style.push(call1("Arrowheads", spec.clone()));
          }
        }
        // One `Directive`, as in Wolfram's plot primitives, so the line
        // stays the second element of its group.
        let style = if style.len() == 1 {
          style.remove(0)
        } else {
          call("Directive", style)
        };
        let mut group = vec![style];
        group.extend(draws);
        let mut fills = Vec::new();
        // `Filling` draws a shaded region under the curve — bake it in as
        // an explicit `Polygon` primitive alongside the `Line`, the way
        // Wolfram does. Without this, a Demonstration's `region =
        // First[Plot[…, Filling -> …]]` (extracting the drawing to
        // transform and redraw elsewhere, e.g. with
        // `GeometricTransformation`) silently loses the shading.
        for fill in s.fills() {
          let fill_color = fill.color.unwrap_or(s.color);
          let opacity = fill.opacity.unwrap_or(0.2);
          let to_polygon = |points: Vec<(f64, f64)>| {
            call1(
              "Polygon",
              Expr::List(
                points
                  .into_iter()
                  .map(|(x, y)| {
                    Expr::List(vec![Expr::Real(x), Expr::Real(y)].into())
                  })
                  .collect(),
              ),
            )
          };
          // A two-color style `{below, above}`: the area is cut where the
          // curve crosses its target, each side in its own color.
          if let Some(below_color) = fill.below_color {
            let Some(pieces) =
              series_fill_pieces(s, fill.filling, &source.series)
            else {
              continue;
            };
            for (color, want_above) in
              [(fill_color, true), (below_color, false)]
            {
              let polygons: Vec<Expr> = pieces
                .iter()
                .filter(|(above, _)| *above == want_above)
                .map(|(_, piece)| to_polygon(piece.clone()))
                .collect();
              if polygons.is_empty() {
                continue;
              }
              let mut group = vec![call(
                "Opacity",
                vec![Expr::Real(opacity), rgb_expr(color)],
              )];
              group.extend(polygons);
              fills.push(Expr::List(group.into()));
            }
            continue;
          }
          let Some(polygon_points) =
            series_fill_polygon(s, fill.filling, &source.series)
          else {
            continue;
          };
          let styled_fill =
            call("Opacity", vec![Expr::Real(opacity), rgb_expr(fill_color)]);
          fills.push(Expr::List(
            vec![styled_fill, to_polygon(polygon_points)].into(),
          ));
        }
        // Scattered points with a `Filling` carry a stem from each point
        // to the fill reference instead of a shaded area.
        fills.extend(crate::functions::plot::scatter_stem_primitives(
          &source.series,
          index,
          source.y_range,
          0.3,
        ));
        (fills, Expr::List(group.into()))
      })
      .unzip();
    let series: Vec<Expr> = fill_groups
      .into_iter()
      .flatten()
      .chain(curve_groups)
      .collect();
    // The options a plot shares with `Graphics` (an `Epilog`, a
    // `Background`, a `PlotRange`, …) stay with the drawing, so editing it —
    // `Append[plot, PlotLabel -> …]` — and redrawing keeps them. Options that
    // only steer sampling or styling (`MaxRecursion`, `PlotStyle`, …) were
    // already applied to the curves.
    // They form one list, as in Wolfram's `Graphics[prims, {opts}]`: part 2
    // of a plot is its option list.
    let options: Vec<Expr> = source
      .options
      .iter()
      .filter(|opt| {
        crate::functions::graphics::option_name_value(opt)
          .is_some_and(|(name, _)| GRAPHICS_PLOT_OPTIONS.contains(&name))
      })
      .cloned()
      .collect();
    return Some(call(
      "Graphics",
      vec![Expr::List(series.into()), Expr::List(options.into())],
    ));
  }
  None
}

/// Plot options that mean the same thing on the `Graphics` a plot is
/// redrawn as.
const GRAPHICS_PLOT_OPTIONS: &[&str] = &[
  "AspectRatio",
  "Axes",
  "AxesLabel",
  "AxesOrigin",
  "AxesStyle",
  "Background",
  "Epilog",
  "Frame",
  "FrameLabel",
  "FrameStyle",
  "FrameTicks",
  "GridLines",
  "ImageSize",
  "LabelStyle",
  "PlotLabel",
  "PlotRange",
  "PlotRangePadding",
  "Prolog",
  "Ticks",
  "TicksStyle",
];

/// The polygon points for one `Filling` of a `PlotSeriesData`: the curve's
/// points followed by the same x-values back along the reference level, so
/// the closed loop matches what `AreaSeries` draws when rendering the SVG.
/// `None` for unfilled or scatter series (a scatter plot's `Filling` draws
/// per-point stems, not a shaded area, so it has no single polygon).
fn series_fill_polygon(
  s: &crate::syntax::PlotSeriesData,
  filling: crate::syntax::SeriesFilling,
  all_series: &[crate::syntax::PlotSeriesData],
) -> Option<Vec<(f64, f64)>> {
  match series_fill_boundary(s, filling, all_series)? {
    FillBoundary::Curve(target) => {
      crate::functions::plot::fill_between_polygon(&s.points, target)
    }
    FillBoundary::Level(finite, ref_y) => {
      let mut polygon = finite.clone();
      polygon.extend(finite.iter().rev().map(|&(x, _)| (x, ref_y)));
      Some(polygon)
    }
  }
}

/// The filled region of a series split where the curve crosses its fill
/// target, each piece tagged `true` when the curve lies above the target.
fn series_fill_pieces(
  s: &crate::syntax::PlotSeriesData,
  filling: crate::syntax::SeriesFilling,
  all_series: &[crate::syntax::PlotSeriesData],
) -> Option<Vec<(bool, Vec<(f64, f64)>)>> {
  let by_side = crate::functions::plot::fill_between_polygons_by_side;
  Some(match series_fill_boundary(s, filling, all_series)? {
    FillBoundary::Curve(target) => by_side(&s.points, target),
    FillBoundary::Level(finite, ref_y) => {
      let (xa, xb) = (finite[0].0, finite[finite.len() - 1].0);
      by_side(&finite, &[(xa.min(xb), ref_y), (xa.max(xb), ref_y)])
    }
  })
}

/// What a series' fill reaches to: another curve, or a constant level
/// (with the series' finite points).
enum FillBoundary<'a> {
  Curve(&'a [(f64, f64)]),
  Level(Vec<(f64, f64)>, f64),
}

fn series_fill_boundary<'a>(
  s: &crate::syntax::PlotSeriesData,
  filling: crate::syntax::SeriesFilling,
  all_series: &'a [crate::syntax::PlotSeriesData],
) -> Option<FillBoundary<'a>> {
  if s.is_scatter {
    return None;
  }
  let finite: Vec<(f64, f64)> = s
    .points
    .iter()
    .copied()
    .filter(|(x, y)| x.is_finite() && y.is_finite())
    .collect();
  if finite.len() < 2 {
    return None;
  }
  let (y_min, y_max) = finite
    .iter()
    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(_, y)| {
      (lo.min(y), hi.max(y))
    });
  let ref_y = match filling {
    crate::syntax::SeriesFilling::None => return None,
    crate::syntax::SeriesFilling::Axis => 0.0,
    crate::syntax::SeriesFilling::Bottom => y_min,
    crate::syntax::SeriesFilling::Top => y_max,
    crate::syntax::SeriesFilling::Value(v) => v,
    crate::syntax::SeriesFilling::Series(j) => {
      return Some(FillBoundary::Curve(&all_series.get(j)?.points));
    }
  };
  Some(FillBoundary::Level(finite, ref_y))
}

/// A part of `SparseArray[Automatic, dims, background, data]` taken from its
/// stored entries, without building the dense array: each index is an
/// integer (from the end when negative), `All`, a `Span` of integers or a
/// list of integers. `None` for anything else or a position out of range,
/// which the dense route reports.
fn sparse_array_part(
  sa: &[Expr],
  indices: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let [Expr::Identifier(auto), Expr::List(dims), background, data] = sa else {
    return None;
  };
  if auto != "Automatic" || indices.len() > dims.len() {
    return None;
  }
  let dims: Vec<usize> = dims
    .iter()
    .map(|d| match d {
      Expr::Integer(k) if *k >= 0 => Some(*k as usize),
      _ => None,
    })
    .collect::<Option<_>>()?;
  // 0-based positions an index selects; `None` inside for a scalar index.
  let resolve = |k: i128, len: usize| -> Option<usize> {
    let len = len as i128;
    let k = if k < 0 { len + k + 1 } else { k };
    (1..=len).contains(&k).then(|| (k - 1) as usize)
  };
  // (kept in the result, selected indices); a whole dimension is kept as
  // is without listing its indices (`full[d]`).
  let mut selections: Vec<(bool, Vec<usize>)> = Vec::with_capacity(dims.len());
  let mut full: Vec<bool> = Vec::with_capacity(dims.len());
  for (d, &len) in dims.iter().enumerate() {
    let whole = match indices.get(d) {
      None => true,
      Some(Expr::Identifier(a)) => a == "All",
      _ => false,
    };
    full.push(whole);
    if whole {
      selections.push((true, Vec::new()));
      continue;
    }
    let spec = &indices[d];
    let sel = match spec {
      Expr::Integer(k) => (false, vec![resolve(*k, len)?]),
      Expr::List(ks) => (
        true,
        ks.iter()
          .map(|k| match k {
            Expr::Integer(k) => resolve(*k, len),
            _ => None,
          })
          .collect::<Option<_>>()?,
      ),
      Expr::FunctionCall { name, args }
        if name == "Span" && (2..=3).contains(&args.len()) =>
      {
        let bound = |e: &Expr, default: usize| -> Option<usize> {
          match e {
            Expr::Identifier(a) if a == "All" => Some(default),
            Expr::Integer(k) => resolve(*k, len),
            _ => None,
          }
        };
        let start = bound(&args[0], 0)?;
        let end = bound(&args[1], len.checked_sub(1)?)?;
        let step = match args.get(2) {
          None => 1,
          Some(Expr::Integer(st)) if *st > 0 => *st as usize,
          _ => return None,
        };
        if end + 1 < start {
          return None;
        }
        (true, (start..=end).step_by(step).collect())
      }
      _ => return None,
    };
    selections.push(sel);
  }
  // A single element is read from its row of the compressed storage
  // (`{1, {rowPointers, columnIndices}, values}`) without listing the rest.
  if selections.iter().all(|(kept, _)| !kept)
    && let Expr::List(storage) = data
    && let [Expr::Integer(1), Expr::List(structure), Expr::List(values)] =
      storage.as_slice()
    && let [Expr::List(row_ptr), Expr::List(columns)] = structure.as_slice()
  {
    let target: Vec<usize> = selections.iter().map(|(_, sel)| sel[0]).collect();
    let (row, rest) = if dims.len() == 1 {
      (0, &target[..])
    } else {
      (target[0], &target[1..])
    };
    let bound = |i: usize| match row_ptr.get(i) {
      Some(Expr::Integer(k)) if *k >= 0 => Some(*k as usize),
      _ => None,
    };
    if let (Some(lo), Some(hi)) = (bound(row), bound(row + 1)) {
      for e in lo..hi.min(columns.len()).min(values.len()) {
        let Expr::List(cols) = &columns[e] else { break };
        if cols.len() == rest.len()
          && cols
            .iter()
            .zip(rest)
            .all(|(c, &t)| matches!(c, Expr::Integer(k) if *k == t as i128 + 1))
        {
          return Some(Ok(values[e].clone()));
        }
      }
      return Some(Ok(background.clone()));
    }
  }
  // Every selected original index → its places in the result.
  let places: Vec<std::collections::HashMap<usize, Vec<usize>>> = selections
    .iter()
    .zip(&full)
    .map(|((_, sel), &whole)| {
      let mut m: std::collections::HashMap<usize, Vec<usize>> =
        std::collections::HashMap::new();
      if !whole {
        for (out, &i) in sel.iter().enumerate() {
          m.entry(i).or_default().push(out);
        }
      }
      m
    })
    .collect();
  let new_dims: Vec<usize> = selections
    .iter()
    .zip(&full)
    .zip(&dims)
    .filter(|(((kept, _), _), _)| *kept)
    .map(|(((_, sel), &whole), &len)| if whole { len } else { sel.len() })
    .collect();
  // With the first index fixed, only that row's entries are read.
  let row_entries = || -> Option<Vec<(Vec<i128>, Expr)>> {
    if dims.len() < 2 || selections[0].0 {
      return None;
    }
    let Expr::List(storage) = data else {
      return None;
    };
    let [Expr::Integer(1), Expr::List(structure), Expr::List(values)] =
      storage.as_slice()
    else {
      return None;
    };
    let [Expr::List(row_ptr), Expr::List(columns)] = structure.as_slice()
    else {
      return None;
    };
    let row = selections[0].1[0];
    let bound = |i: usize| match row_ptr.get(i) {
      Some(Expr::Integer(k)) if *k >= 0 => Some(*k as usize),
      _ => None,
    };
    let (lo, hi) = (bound(row)?, bound(row + 1)?);
    (lo..hi)
      .map(|e| {
        let Expr::List(cols) = columns.get(e)? else {
          return None;
        };
        let mut pos = vec![row as i128 + 1];
        for c in cols {
          match c {
            Expr::Integer(k) => pos.push(*k),
            _ => return None,
          }
        }
        Some((pos, values.get(e)?.clone()))
      })
      .collect()
  };
  let entries = row_entries().unwrap_or_else(|| {
    crate::functions::list_helpers_ast::sparse_array_extract_rules(&dims, data)
  });
  // Indices taken in increasing order (a span, `All`) keep the stored
  // entries in order: the part's storage is then written directly instead
  // of going through a rule list.
  let ordered = selections
    .iter()
    .all(|(_, sel)| sel.windows(2).all(|pair| pair[0] < pair[1]))
    && !new_dims.contains(&0);
  let mut kept: Vec<(Vec<usize>, Expr)> = Vec::new();
  let mut rules: Vec<Expr> = Vec::new();
  for (pos, value) in entries {
    let mut outs: Vec<Vec<usize>> = vec![Vec::new()];
    let mut hit = true;
    for (d, &p) in pos.iter().enumerate() {
      let own = [(p - 1) as usize];
      let targets: &[usize] = if full[d] {
        &own
      } else if let Some(t) = places[d].get(&((p - 1) as usize)) {
        t
      } else {
        hit = false;
        break;
      };
      if selections[d].0 {
        outs = outs
          .into_iter()
          .flat_map(|o| {
            targets.iter().map(move |t| {
              let mut o = o.clone();
              o.push(*t);
              o
            })
          })
          .collect();
      }
    }
    if !hit {
      continue;
    }
    if new_dims.is_empty() {
      return Some(Ok(value));
    }
    if ordered {
      kept.extend(
        outs
          .into_iter()
          .map(|o| (o.into_iter().map(|i| i + 1).collect(), value.clone())),
      );
      continue;
    }
    for o in outs {
      rules.push(Expr::Rule {
        pattern: Box::new(Expr::List(
          o.iter().map(|i| Expr::Integer(*i as i128 + 1)).collect(),
        )),
        replacement: Box::new(value.clone()),
      });
    }
  }
  if new_dims.is_empty() {
    return Some(Ok(background.clone()));
  }
  if ordered {
    // An entry stored at the background is no entry of the part.
    let at_background =
      crate::functions::list_helpers_ast::SparseBackground::new(background);
    kept.retain(|(_, value)| {
      !crate::functions::list_helpers_ast::is_sparse_background(
        value,
        &at_background,
      )
    });
    return Some(Ok(
      crate::evaluator::dispatch::list_operations::build_sparse_array_csr(
        &new_dims, background, &kept,
      ),
    ));
  }
  Some(crate::evaluator::evaluate_function_call_ast(
    "SparseArray",
    &[
      Expr::List(rules.into()),
      Expr::List(new_dims.iter().map(|d| Expr::Integer(*d as i128)).collect()),
      background.clone(),
    ],
  ))
}

/// Reports a position outside the dimensions of a sparse array, for the
/// array and for the lists it stands for.
pub(crate) fn sparse_part_missing(
  array: &Expr,
  indices: &[Expr],
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = array else {
    return None;
  };
  let [_, Expr::List(dimensions), ..] = &args[..] else {
    return None;
  };
  if name != "SparseArray" || args.len() != 4 {
    return None;
  }
  let missing = indices.iter().zip(dimensions).find_map(|(i, d)| {
    let Expr::Integer(d) = d else {
      return None;
    };
    let is_missing = |i: &Expr| matches!(i, Expr::Integer(i) if i.abs() > *d);
    match i {
      Expr::List(positions) => positions
        .iter()
        .find(|p| is_missing(p))
        .map(expr_to_string)
        .map(Ok),
      Expr::FunctionCall { name, args } if name == "Span" => {
        match (args.first(), args.get(1)) {
          (Some(Expr::Integer(from)), Some(Expr::Integer(to)))
            if args.len() == 2 && (from.abs() > *d || to.abs() > *d) =>
          {
            Some(Err((*from as i64, *to as i64)))
          }
          _ => None,
        }
      }
      _ => is_missing(i).then(|| Ok(expr_to_string(i))),
    }
  })?;
  let whole = Expr::Part {
    expr: Box::new(array.clone()),
    index: Box::new(indices[0].clone()),
  };
  let whole = indices[1..].iter().fold(whole, |inner, i| Expr::Part {
    expr: Box::new(inner),
    index: Box::new(i.clone()),
  });
  let warn = |e: &Expr| match &missing {
    Ok(position) => part_missing_warn(position, e),
    Err((from, to)) => part_take_warn(e, *from, *to),
  };
  warn(&whole);
  if let Ok(dense) = crate::functions::list_helpers_ast::sparse_array_ast(args)
  {
    warn(&dense);
  }
  Some(whole)
}

/// The rest of `extract_part_ast`, after the graphics and Tree atoms have
/// been handled.
fn extract_part_ast_rest(
  expr: &Expr,
  index: &Expr,
) -> Result<Expr, InterpreterError> {
  // A SparseArray indexed with Part is densified, then the part is taken from
  // the dense nested list. This covers every rank and index form (a single
  // integer, a multi-index chain like [[1, 2, 3]], spans, All, ...); without it
  // a higher-rank SparseArray would be treated as an ordinary expression and
  // Part would wrongly index into its stored {Automatic, dims, default, data}
  // arguments (e.g. [[2, 2]] returning the second dimension).
  if let Expr::FunctionCall { name, args: sa } = expr
    && name == "SparseArray"
    && sa.len() == 4
    && matches!(index, Expr::Integer(0))
  {
    return Ok(Expr::Identifier(name.clone()));
  }
  if let Expr::FunctionCall { name, args: sa } = expr
    && name == "SparseArray"
    && sa.len() == 4
    && let Some(part) = sparse_array_part(sa, std::slice::from_ref(index))
  {
    return part;
  }
  if let Some(call) = sparse_part_missing(expr, std::slice::from_ref(index)) {
    return Ok(call);
  }
  if let Expr::FunctionCall { name, args: sa } = expr
    && name == "SparseArray"
    && sa.len() == 4
  {
    let dense = crate::functions::list_helpers_ast::sparse_array_ast(sa)?;
    if matches!(&dense, Expr::List(_)) {
      let part = extract_part_ast(&dense, index)?;
      if matches!(part, Expr::List(_)) {
        return crate::evaluator::evaluate_function_call_ast(
          "SparseArray",
          &[part],
        );
      }
      return Ok(part);
    }
  }

  // A NumericArray stands for its array: a part that is itself an array
  // stays a NumericArray of the same type, a single element is a number.
  if let Expr::FunctionCall { name, args: na } = expr
    && name == "NumericArray"
    && (na.len() == 1 || na.len() == 2)
    && matches!(&na[0], Expr::List(_))
  {
    let part = extract_part_ast(&na[0], index)?;
    if matches!(part, Expr::List(_)) {
      let mut wrap = vec![part];
      wrap.extend(na.get(1).cloned());
      return crate::evaluator::evaluate_function_call_ast(
        "NumericArray",
        &wrap,
      );
    }
    return Ok(part);
  }

  if let Some(part) =
    crate::functions::linear_algebra_ast::symmetrized_array_part(
      expr,
      std::slice::from_ref(index),
    )
  {
    return part;
  }
  // A structured matrix (CauchyMatrix[…], BlockDiagonalMatrix[…], the
  // LUDecomposition wrappers, …) is likewise densified first, so Part indexes
  // the matrix it represents rather than its stored StructuredData payload.
  if let Some(dense) =
    crate::functions::linear_algebra_ast::structured_matrix_to_dense(expr)
  {
    return extract_part_ast(&dense, index);
  }

  // `UpTo[n]` is a *Take* specification, not a part specification: Take,
  // Drop and Partition accept it, `[[…]]` does not. wolframscript rejects
  // every `expr[[UpTo[n]]]`, however well-formed, so Woxi does too.
  if let Expr::FunctionCall { name, .. } = index
    && name == "UpTo"
  {
    crate::emit_message_to_stdout(&crate::syntax::format_message_with_expr(
      "Part::pkspec1: The expression ",
      index,
      " cannot be used as a part specification.",
    ));
    return Ok(part_take_unevaluated(expr, index));
  }

  // For associations, handle key-based lookup and integer position indexing
  if let Expr::Association(items) = expr {
    // Positional lookup shared by the single-integer and list-index forms.
    // Returns the (key, value) entry, or None when out of bounds (the caller
    // emits Part::partw).
    let entry_at = |i: i128| -> Option<&(Expr, Expr)> {
      if i == 0 {
        return None;
      }
      let idx = if i > 0 {
        (i as usize) - 1
      } else {
        let pos = items.len() as i128 + i;
        if pos < 0 {
          return None;
        }
        pos as usize
      };
      items.get(idx)
    };
    let missing_for =
      |key: &Expr| call("Missing", vec![str_expr("KeyAbsent"), key.clone()]);
    // Key-based lookup shared by the string, Key[...], and list-index forms.
    // String indices match only string keys; Key[k] matches any key exactly.
    let lookup = |key: &Expr| -> Option<Expr> {
      items
        .iter()
        .find(|(k, _)| crate::evaluator::pattern_matching::expr_equal(k, key))
        .map(|(k, v)| {
          crate::functions::association_ast::assoc_entry_value(k, v)
        })
    };
    match index {
      // Integer index: access by position (return value, not rule)
      Expr::Integer(i) => {
        if *i == 0 {
          return Ok(id_expr("Association"));
        }
        if let Some((k, v)) = entry_at(*i) {
          return Ok(crate::functions::association_ast::assoc_entry_value(
            k, v,
          ));
        }
        part_missing_warn(&i.to_string(), expr);
        return Ok(part_take_unevaluated(expr, index));
      }
      // String index: lookup among string keys; absent -> Missing[KeyAbsent, key]
      Expr::String(_) => {
        if let Some(v) = lookup(index) {
          return Ok(v.clone());
        }
        return Ok(missing_for(index));
      }
      // Key[k] index: exact key-expression lookup (works for non-string keys)
      Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
        if let Some(v) = lookup(&args[0]) {
          return Ok(v.clone());
        }
        return Ok(missing_for(index));
      }
      // Span: positional slice preserving the key -> value entries
      Expr::FunctionCall { name, args }
        if name == "Span" && (args.len() == 2 || args.len() == 3) =>
      {
        let rule_items: Vec<Expr> = items
          .iter()
          .map(|(k, v)| rule_expr(k.clone(), v.clone()))
          .collect();
        return extract_span_from_items(
          expr,
          index,
          &rule_items,
          &args[0],
          &args[1],
          args.get(2),
          |selected| {
            Expr::Association(
              selected
                .into_iter()
                .map(|r| match &r {
                  Expr::Rule {
                    pattern,
                    replacement,
                  } => ((**pattern).clone(), (**replacement).clone()),
                  _ => (r.clone(), null_expr()),
                })
                .collect(),
            )
          },
        );
      }
      // List index: sub-association of the selected entries
      Expr::List(idxs) => {
        let mut selected: Vec<(Expr, Expr)> = Vec::with_capacity(idxs.len());
        for ix in idxs {
          match ix {
            Expr::Integer(i) => {
              if let Some((k, v)) = entry_at(*i) {
                selected.push((k.clone(), v.clone()));
              } else {
                part_missing_warn(&i.to_string(), expr);
                return Ok(part_take_unevaluated(expr, index));
              }
            }
            Expr::String(_) => match lookup(ix) {
              Some(v) => selected.push((ix.clone(), v.clone())),
              None => selected.push((ix.clone(), missing_for(ix))),
            },
            Expr::FunctionCall { name, args }
              if name == "Key" && args.len() == 1 =>
            {
              match lookup(&args[0]) {
                Some(v) => selected.push((args[0].clone(), v.clone())),
                None => selected.push((args[0].clone(), missing_for(ix))),
              }
            }
            _ => {
              crate::emit_message_to_stdout(
                &crate::syntax::format_message_with_expr(
                  "Part::pkspec1: The expression ",
                  ix,
                  " cannot be used as a part specification.",
                ),
              );
              return Ok(part_take_unevaluated(expr, index));
            }
          }
        }
        return Ok(Expr::Association(selected));
      }
      // Anything else is not a valid association part specification
      _ => {
        crate::emit_message_to_stdout(
          &crate::syntax::format_message_with_expr(
            "Part::pkspec1: The expression ",
            index,
            " cannot be used as a part specification.",
          ),
        );
        return Ok(part_take_unevaluated(expr, index));
      }
    }
  }

  // Span[start, end] or Span[start, end, step]
  if let Expr::FunctionCall { name, args } = index
    && name == "Span"
    && (args.len() == 2 || args.len() == 3)
  {
    match expr {
      Expr::List(items) => {
        return extract_span_from_items(
          expr,
          index,
          items,
          &args[0],
          &args[1],
          args.get(2),
          |v: Vec<Expr>| Expr::List(v.into()),
        );
      }
      Expr::FunctionCall {
        name,
        args: fn_args,
      } => {
        return extract_span_from_items(
          expr,
          index,
          fn_args,
          &args[0],
          &args[1],
          args.get(2),
          |mut selected| {
            // A single term or factor stands for itself.
            if selected.len() == 1 && matches!(name.as_str(), "Plus" | "Times")
            {
              return selected.remove(0);
            }
            Expr::FunctionCall {
              name: name.clone(),
              args: selected.into(),
            }
          },
        );
      }
      _ => return Ok(part_take_unevaluated(expr, index)),
    }
  }

  let idx = match index {
    Expr::Integer(n) => *n as i64,
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      match n.to_i64() {
        Some(v) => v,
        None => return Ok(part_take_unevaluated(expr, index)),
      }
    }
    // Only integer-valued Reals are valid part specs (e.g. 2.0 -> 2).
    // A non-integer Real (1.5) or a Rational (3/2) errors Part::pkspec1
    // (matching wolframscript), rather than silently truncating 1.5 -> 1.
    Expr::Real(f) if f.is_finite() && f.fract() == 0.0 => *f as i64,
    Expr::Real(_) => {
      crate::emit_message_to_stdout(&crate::syntax::format_message_with_expr(
        "Part::pkspec1: The expression ",
        index,
        " cannot be used as a part specification.",
      ));
      return Ok(part_take_unevaluated(expr, index));
    }
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      crate::emit_message_to_stdout(&crate::syntax::format_message_with_expr(
        "Part::pkspec1: The expression ",
        index,
        " cannot be used as a part specification.",
      ));
      return Ok(part_take_unevaluated(expr, index));
    }
    Expr::List(indices) => {
      // Part[expr, {i1, i2, ...}] collects the elements at each position. When
      // every position is a concrete integer and the expression has a known
      // length, validate the bounds up front: a single out-of-range position
      // fails the WHOLE spec with one Part::partw naming the full index list
      // (matching wolframscript), instead of returning a partially-resolved
      // list with a per-index message.
      //
      // A key only addresses an association (handled above), so a string
      // among the positions fails the whole spec here.
      if indices.iter().any(|i| matches!(i, Expr::String(_))) {
        crate::emit_message_to_stdout(
          &crate::syntax::format_message_with_expr(
            "Part::pspec1: Part specification ",
            index,
            " is not applicable.",
          ),
        );
        return Ok(part_take_unevaluated(expr, index));
      }
      if let Some(len) = positional_length(expr) {
        let positions: Option<Vec<i64>> =
          indices.iter().map(simple_position).collect();
        if let Some(positions) = positions {
          let len = len as i64;
          let in_range = |i: i64| {
            i == 0 || (1..=len).contains(&i) || (-len..=-1).contains(&i)
          };
          if !positions.iter().all(|&i| in_range(i)) {
            part_missing_warn(
              &crate::syntax::format_expr(
                index,
                crate::syntax::ExprForm::Output,
              ),
              expr,
            );
            return Ok(part_take_unevaluated(expr, index));
          }
          // All positions valid: extract each part and keep the head of the
          // original expression (f[a,b,c][[{1,3}]] -> f[a, c]).
          let mut results = Vec::with_capacity(indices.len());
          for idx_expr in indices {
            results.push(extract_part_ast(expr, idx_expr)?);
          }
          return Ok(rewrap_part_list(expr, results));
        }
      }
      // Fallback: non-positional expression (e.g. ByteArray) or non-integer
      // index entries — extract each part under a List head (legacy behavior).
      let mut results = Vec::new();
      for idx_expr in indices {
        results.push(extract_part_ast(expr, idx_expr)?);
      }
      return Ok(Expr::List(results.into()));
    }
    _ => return Ok(part_take_unevaluated(expr, index)),
  };

  match expr {
    Expr::List(items) => {
      if idx == 0 {
        // Part[{...}, 0] returns the head, which is List
        return Ok(id_expr("List"));
      }
      let len = items.len() as i64;
      let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
      if actual_idx >= 0 && actual_idx < len {
        Ok(items[actual_idx as usize].clone())
      } else {
        // Print warning to stderr and return unevaluated Part expression
        part_missing_warn(&idx.to_string(), expr);
        Ok(part_take_unevaluated(expr, index))
      }
    }
    Expr::FunctionCall { name, args } => {
      if idx == 0 {
        // Part[f[...], 0] returns the head
        return Ok(Expr::Identifier(name.clone()));
      }
      // ByteArray["base64"] indexes into the decoded byte sequence,
      // matching wolframscript: ByteArray[{1, 25, 3}][[2]] -> 25.
      if name == "ByteArray"
        && args.len() == 1
        && let Expr::String(b64) = &args[0]
      {
        use base64::Engine;
        let engine = base64::engine::general_purpose::STANDARD;
        if let Ok(bytes) = engine.decode(b64) {
          let len = bytes.len() as i64;
          let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
          if actual_idx >= 0 && actual_idx < len {
            return Ok(Expr::Integer(bytes[actual_idx as usize] as i128));
          }
          part_missing_warn(&idx.to_string(), expr);
          return Ok(part_take_unevaluated(expr, index));
        }
      }
      let len = args.len() as i64;
      let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
      if actual_idx >= 0 && actual_idx < len {
        Ok(args[actual_idx as usize].clone())
      } else {
        part_missing_warn(&idx.to_string(), expr);
        Ok(part_take_unevaluated(expr, index))
      }
    }
    // `f[a][b, c]` has head `f[a]` and parts `b`, `c`.
    Expr::CurriedCall { func, args } => {
      if idx == 0 {
        return Ok(func.as_ref().clone());
      }
      let len = args.len() as i64;
      let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
      if actual_idx >= 0 && actual_idx < len {
        Ok(args[actual_idx as usize].clone())
      } else {
        part_missing_warn(&idx.to_string(), expr);
        Ok(part_take_unevaluated(expr, index))
      }
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      // Rule[a, b] has Part 0 = Rule/RuleDelayed, Part 1 = a, Part 2 = b
      if idx == 0 {
        let head_name = if matches!(expr, Expr::Rule { .. }) {
          "Rule"
        } else {
          "RuleDelayed"
        };
        return Ok(id_expr(head_name));
      }
      let parts: [&Expr; 2] = [pattern, replacement];
      let len = 2i64;
      let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
      if actual_idx >= 0 && actual_idx < len {
        Ok(parts[actual_idx as usize].clone())
      } else {
        part_missing_warn(&idx.to_string(), expr);
        Ok(part_take_unevaluated(expr, index))
      }
    }
    // Strings are atoms in Wolfram Language — Part[string, n] for n ≠ 0
    // returns unevaluated (handled by the fallback arm below).
    Expr::BinaryOp { .. } => {
      // The parts of the call the operators stand for: `a - b + c` is
      // `Plus[a, Times[-1, b], c]`.
      let crate::functions::expr_form::ExprForm::Composite {
        head: head_name,
        children: parts,
      } = crate::functions::expr_form::decompose_expr(expr)
      else {
        return Ok(part_take_unevaluated(expr, index));
      };
      if idx == 0 {
        return Ok(id_expr(&head_name));
      }
      let len = parts.len() as i64;
      let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
      if actual_idx >= 0 && actual_idx < len {
        Ok(parts[actual_idx as usize].clone())
      } else {
        part_missing_warn(&idx.to_string(), expr);
        Ok(part_take_unevaluated(expr, index))
      }
    }
    Expr::UnaryOp { op, operand } => {
      let (head_name, parts): (&str, Vec<Expr>) = match op {
        UnaryOperator::Minus => {
          ("Times", vec![Expr::Integer(-1), *operand.clone()])
        }
        UnaryOperator::Not => ("Not", vec![*operand.clone()]),
      };
      if idx == 0 {
        return Ok(id_expr(head_name));
      }
      let len = parts.len() as i64;
      let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
      if actual_idx >= 0 && actual_idx < len {
        Ok(parts[actual_idx as usize].clone())
      } else {
        part_missing_warn(&idx.to_string(), expr);
        Ok(part_take_unevaluated(expr, index))
      }
    }
    // A pattern is an ordinary expression, not an atom: `x_Symbol` is
    // `Pattern[x, Blank[Symbol]]`, so `[[1]]` is `x` and `[[2]]` is `_Symbol`.
    // A pure function is likewise `Function[body]` (or `Function[params,
    // body]`), so `(#1 + 1 &)[[1]]` is its body.
    Expr::Pattern { .. }
    | Expr::PatternTest { .. }
    | Expr::PatternOptional { .. }
    | Expr::Function { .. }
    | Expr::NamedFunction { .. } => {
      let crate::functions::expr_form::ExprForm::Composite { head, children } =
        crate::functions::expr_form::decompose_expr(expr)
      else {
        return Ok(part_take_unevaluated(expr, index));
      };
      if idx == 0 {
        return Ok(Expr::Identifier(head));
      }
      let len = children.len() as i64;
      let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
      if actual_idx >= 0 && actual_idx < len {
        Ok(children[actual_idx as usize].clone())
      } else {
        part_missing_warn(&idx.to_string(), expr);
        Ok(part_take_unevaluated(expr, index))
      }
    }
    Expr::Comparison {
      operands,
      operators,
    } => {
      // Index into the WL structure: uniform `a op b op c` is Op[a, b, c];
      // mixed `a < b <= c` is Inequality[a, Less, b, LessEqual, c].
      let (head, parts) =
        crate::syntax::comparison_head_and_args(operands, operators);
      if idx == 0 {
        return Ok(Expr::Identifier(head));
      }
      let len = parts.len() as i64;
      let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
      if actual_idx >= 0 && actual_idx < len {
        Ok(parts[actual_idx as usize].clone())
      } else {
        part_missing_warn(&idx.to_string(), expr);
        Ok(part_take_unevaluated(expr, index))
      }
    }
    _ => {
      // Atoms: Part[atom, 0] returns the Head of the atom
      if idx == 0 {
        return crate::functions::predicate_ast::head_ast(
          std::slice::from_ref(expr),
        );
      }
      Ok(part_take_unevaluated(expr, index))
    }
  }
}
