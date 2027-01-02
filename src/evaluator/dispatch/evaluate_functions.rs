use super::*;
use crate::functions::math_ast::rat_reduce;

/// Transform a Dataset type expression for DeleteMissing:
/// Replace the fixed-length count in Vector[elem_type, N] with TypeSystem`AnyLength.
/// The message an integer-parameterized graph family (`StarGraph[n]`,
/// `HypercubeGraph[n]`, …) gives for a numeric size argument that is not a
/// machine-sized integer in the family's range, or `None` when the size is
/// acceptable or symbolic (a symbolic size stays unevaluated silently).
fn graph_family_size_message(name: &str, args: &[Expr]) -> Option<String> {
  // The leading positional arguments that must be positive machine
  // integers (`::intpm`), checked in order.
  let positional = args
    .iter()
    .take_while(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .count();
  let positive_at: &[usize] = match name {
    "KaryTree" | "CompleteKaryTree" if positional == 2 => &[0, 1],
    "KaryTree" | "CompleteKaryTree" => &[0],
    "KnightTourGraph" | "TuranGraph" | "HararyGraph" | "PetersenGraph"
      if positional == 2 =>
    {
      &[0, 1]
    }
    "CirculantGraph" if positional == 2 => &[0],
    _ => &[],
  };
  let call_str = || {
    crate::syntax::format_expr(
      &unevaluated(name, args),
      crate::syntax::ExprForm::Output,
    )
  };
  if name == "PetersenGraph" && positional == 1 {
    return Some(format!(
      "PetersenGraph::inv: The argument {} in {} is not a valid 0 or 2 \
       arguments.",
      crate::syntax::format_expr(&args[0], crate::syntax::ExprForm::Output),
      call_str()
    ));
  }
  // Anything but a symbol (left for later) or a positive machine integer.
  for &i in positive_at {
    let a = &args[i];
    let ok = matches!(a, Expr::Identifier(s) if s != "Infinity")
      || matches!(a, Expr::Integer(n) if i64::try_from(*n).is_ok_and(|n| n >= 1));
    if !ok {
      return Some(crate::syntax::format_message_slots(
        &format!(
          "{name}::intpm: Positive machine-sized integer expected at position \
           {} in {{}}.",
          i + 1
        ),
        &[&unevaluated(name, args)],
      ));
    }
  }
  // DeBruijnGraph[m, n]: anything but a symbol or a positive machine
  // integer is `intpm` (a list or a string included), and a third
  // argument other than an option is no valid parameter.
  if name == "DeBruijnGraph" && (2..=3).contains(&positional) {
    let output =
      |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output);
    let call_str = || output(&unevaluated(name, args));
    for (i, a) in args[..2].iter().enumerate() {
      // A symbol or a pattern may still stand for one.
      let ok = matches!(a, Expr::Identifier(_) | Expr::Pattern { .. })
        || matches!(a, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Blank" | "BlankSequence" | "BlankNullSequence" | "Pattern"))
        || matches!(a, Expr::Integer(n) if i64::try_from(*n).is_ok_and(|n| n >= 1));
      if !ok {
        return Some(format!(
          "DeBruijnGraph::intpm: Positive machine-sized integer expected at \
           position {} in {}.",
          i + 1,
          call_str()
        ));
      }
    }
    if positional == 3 {
      return Some(format!(
        "DeBruijnGraph::inv: The argument {} in {} is not a valid parameter.",
        output(&args[2]),
        call_str()
      ));
    }
  }
  // CirculantGraph[n, j] jumps: a machine integer or a list of them.
  if name == "CirculantGraph" && positional == 2 {
    let machine =
      |e: &Expr| matches!(e, Expr::Integer(n) if i64::try_from(*n).is_ok());
    let jumps_ok = match &args[1] {
      Expr::List(items) => items.iter().all(machine),
      e => machine(e),
    };
    if !jumps_ok && !matches!(&args[1], Expr::Identifier(_)) {
      return Some(format!(
        "CirculantGraph::inv: The argument {} in {} is not a valid parameter.",
        expr_to_string(&args[1]),
        call_str()
      ));
    }
  }
  // TorusGraph[{n1, n2, …}]: a list of positive integers, checked before
  // the argument count. Symbols may still become some.
  if name == "TorusGraph"
    && let Some(first) = args.first()
    && !matches!(first, Expr::List(items) if !items.is_empty()
      && items.iter().all(|e| matches!(e, Expr::Integer(n) if *n >= 1)
        || !crate::functions::predicate_ast::is_numeric_q(e)))
  {
    return Some(format!(
      "TorusGraph::vrposint: The value {} at position 1 in {} is expected \
       to be a list of positive integers.",
      expr_to_string(first),
      call_str()
    ));
  }
  if name == "TorusGraph" && positional > 1 {
    return Some(format!(
      "TorusGraph::argx: TorusGraph called with {positional} arguments; 1 \
       argument is expected."
    ));
  }
  enum Rule {
    /// `::intpm` — a positive machine integer.
    Positive,
    /// `::intnm` — a non-negative machine integer.
    NonNegative,
    /// `::ilsmp` — a positive machine integer or a list of them.
    PositiveOrList,
  }
  let rule = match name {
    "StarGraph" | "CycleGraph" | "ButterflyGraph" | "WheelGraph" => {
      Rule::Positive
    }
    "HypercubeGraph" => Rule::NonNegative,
    "CompleteGraph" | "GridGraph" => Rule::PositiveOrList,
    _ => return None,
  };
  let size = args.first()?;
  let machine = |e: &Expr| match e {
    Expr::Integer(n) => i64::try_from(*n).ok(),
    _ => None,
  };
  let not_symbol = |s: &str| matches!(s, "I" | "Infinity" | "ComplexInfinity");
  let numeric = |e: &Expr| {
    matches!(
      e,
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
        | Expr::String(_)
    ) || matches!(e, Expr::Identifier(s) if not_symbol(s))
      || crate::functions::predicate_ast::is_complex_number(e)
  };
  match rule {
    Rule::Positive | Rule::NonNegative => {
      let min = i64::from(matches!(rule, Rule::Positive));
      // Anything but a bare symbol (that may yet be a number) is checked:
      // `CycleGraph[1/2]`, `CycleGraph[{1}]`, `CycleGraph[f[x]]`.
      let symbolic = matches!(size, Expr::Pattern { .. })
        || matches!(size, Expr::Identifier(s) if !not_symbol(s));
      if symbolic || machine(size).is_some_and(|n| n >= min) {
        return None;
      }
      let (tag, what) = if min == 1 {
        ("intpm", "Positive")
      } else {
        ("intnm", "Non-negative")
      };
      // (The call is laid out in 2D: `CycleGraph[1/2]` stacks the fraction.)
      Some(crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "{name}::{tag}: {what} machine-sized integer expected at position \
           1 in "
        )),
        crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]))
    }
    Rule::PositiveOrList => {
      let valid = |e: &Expr| machine(e).is_some_and(|n| n >= 1);
      let bad = match size {
        // (A constant such as `Pi` is a symbol here.)
        Expr::List(items) => items.iter().any(|e| {
          let symbol = matches!(e, Expr::Identifier(_) | Expr::Constant(_));
          (numeric(e)
            || matches!(e, Expr::List(_))
            || !symbol && crate::functions::predicate_ast::is_numeric_q(e))
            && !valid(e)
        }),
        // CompleteGraph[0] is the graph without vertices.
        Expr::Integer(0) if name == "CompleteGraph" => false,
        // (A call is no size either: `CompleteGraph[f[x]]`.)
        e @ Expr::FunctionCall { .. } if name == "CompleteGraph" => !valid(e),
        Expr::Function { .. } => name == "CompleteGraph",
        e => {
          let number = name == "CompleteGraph"
            && !matches!(e, Expr::Identifier(_) | Expr::Constant(_))
            && crate::functions::predicate_ast::is_numeric_q(e);
          (numeric(e) || number) && !valid(e)
        }
      };
      bad.then(|| {
        crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(format!(
            "{name}::ilsmp: Single or list of positive machine-sized \
             integers expected at position 1 of "
          )),
          crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
          crate::syntax::MessagePiece::Text(".".to_string()),
        ])
      })
    }
  }
}

/// An upper estimate of the expressions an integer-parameterized graph
/// family builds — vertices plus three per edge (`UndirectedEdge[a, b]`) —
/// from its machine-integer size arguments, saturating; `None` for a family
/// or argument shape not listed (symbolic sizes included). Used to refuse a
/// graph no memory could hold before building it: unchecked,
/// `CycleGraph[10^12]` aborted the process on allocation and
/// `HypercubeGraph[100]` overflowed its vertex count.
fn graph_family_part_count(name: &str, args: &[Expr]) -> Option<u128> {
  let int = |e: &Expr| match e {
    Expr::Integer(n) => u128::try_from(*n).ok(),
    _ => None,
  };
  let ints = |e: &Expr| match e {
    Expr::List(items) => items.iter().map(int).collect::<Option<Vec<_>>>(),
    other => int(other).map(|n| vec![n]),
  };
  let pow = |b: u128, e: u128| {
    u32::try_from(e)
      .ok()
      .and_then(|e| b.checked_pow(e))
      .unwrap_or(u128::MAX)
  };
  let product =
    |ds: &[u128]| ds.iter().fold(1u128, |acc, &d| acc.saturating_mul(d));
  let sum =
    |ds: &[u128]| ds.iter().fold(0u128, |acc, &d| acc.saturating_add(d));
  let arg = |i: usize| args.get(i).and_then(int);
  let (vertices, edges) = match name {
    "CompleteGraph" => {
      let v = sum(&ints(args.first()?)?);
      (v, v.saturating_mul(v) / 2)
    }
    "CycleGraph" | "StarGraph" | "WheelGraph" => {
      let n = arg(0)?;
      (n, n.saturating_mul(2))
    }
    "GridGraph" | "TorusGraph" => {
      let dims = ints(args.first()?)?;
      let v = product(&dims);
      (v, v.saturating_mul(dims.len() as u128))
    }
    "HypercubeGraph" => {
      let n = arg(0)?;
      let v = pow(2, n);
      (v, v.saturating_mul(n))
    }
    "ButterflyGraph" => {
      let n = arg(0)?;
      let b = args.get(1).map_or(Some(2), int)?;
      let v = pow(b, n).saturating_mul(n.saturating_add(1));
      (v, v.saturating_mul(b))
    }
    "CompleteKaryTree" => {
      let n = arg(0)?;
      let k = args.get(1).map_or(Some(2), int)?;
      let v = pow(k, n);
      (v, v)
    }
    "KaryTree" => {
      let n = arg(0)?;
      (n, n)
    }
    "KnightTourGraph" => {
      let v = arg(0)?.saturating_mul(arg(1)?);
      (v, v.saturating_mul(4))
    }
    "TuranGraph" => {
      let n = arg(0)?;
      (n, n.saturating_mul(n) / 2)
    }
    "CirculantGraph" => {
      let n = arg(0)?;
      let jumps = ints(args.get(1)?)?.len() as u128;
      (n, n.saturating_mul(jumps))
    }
    "HararyGraph" => {
      let k = arg(0)?;
      let n = arg(1)?;
      (n, n.saturating_mul(k) / 2 + n)
    }
    "DeBruijnGraph" => {
      let m = arg(0)?;
      let n = arg(1)?;
      let v = pow(m, n);
      (v, v.saturating_mul(m))
    }
    _ => return None,
  };
  Some(vertices.saturating_add(edges.saturating_mul(3)))
}

fn delete_missing_type(type_expr: &Expr) -> Expr {
  if let Expr::FunctionCall { name, args } = type_expr
    && name == "TypeSystem`Vector"
    && args.len() == 2
  {
    return call(
      "TypeSystem`Vector",
      vec![args[0].clone(), id_expr("TypeSystem`AnyLength")],
    );
  }
  type_expr.clone()
}

/// The flat argument list of an Orderless expression, with the head that
/// rebuilds it. `None` for anything whose arguments cannot be reordered:
/// a non-Orderless head, or too few (or unmanageably many) arguments.
///
/// `Times` and `Plus` reach here as nested `BinaryOp` chains rather than a
/// single call, so they are flattened — which is what they mean anyway, both
/// being `Flat`.
fn orderless_parts(expr: &Expr) -> Option<(String, Vec<Expr>)> {
  // Reordering is only worth trying for a handful of arguments: the readings
  // are factorial in their number, and a rule guarded on a product of seven
  // factors is not what this is for.
  const MAX_ARGS: usize = 5;
  let (head, args) = match expr {
    Expr::BinaryOp { op, .. } => {
      let head = match op {
        BinaryOperator::Times => "Times",
        BinaryOperator::Plus => "Plus",
        _ => return None,
      };
      (head.to_string(), flatten_orderless_chain(expr, *op))
    }
    Expr::FunctionCall { name, args } => (name.clone(), args.to_vec()),
    _ => return None,
  };
  if args.len() < 2 || args.len() > MAX_ARGS {
    return None;
  }
  if !crate::evaluator::listable::is_builtin_orderless(&head)
    && !crate::func_attrs_contains(&head, Attributes::Orderless)
  {
    return None;
  }
  Some((head, args))
}

/// Flatten a `BinaryOp` chain of one operator into its operands.
fn flatten_orderless_chain(expr: &Expr, target: BinaryOperator) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp { op, left, right } if *op == target => {
      let mut parts = flatten_orderless_chain(left, target);
      parts.extend(flatten_orderless_chain(right, target));
      parts
    }
    other => vec![other.clone()],
  }
}

/// How many readings of the arguments a structural condition should be
/// offered before the rule is abandoned — `1` (the argument as it stands)
/// unless exactly one parameter carries a structural pattern and its argument
/// is a reorderable Orderless expression.
///
/// Limiting this to a single structural parameter keeps the retry linear:
/// with two, the readings would multiply.
fn orderless_reading_count(
  conditions: &[Option<Expr>],
  params: &[String],
  effective_args: &[Expr],
) -> usize {
  let mut found: Option<usize> = None;
  for cond in conditions.iter().flatten() {
    let Expr::FunctionCall {
      name: marker,
      args: marker_args,
    } = cond
    else {
      continue;
    };
    if marker != "__StructuralPattern__" || marker_args.len() != 2 {
      continue;
    }
    let Expr::Identifier(param_name) = &marker_args[0] else {
      continue;
    };
    let Some(idx) = params.iter().position(|p| p == param_name) else {
      continue;
    };
    if found.is_some() {
      return 1; // more than one structural parameter — keep the first reading
    }
    found = Some(idx);
  }
  let Some(idx) = found else { return 1 };
  let Some(arg) = effective_args.get(idx) else {
    return 1;
  };
  match orderless_parts(arg) {
    Some((_, args)) => (1..=args.len()).product(),
    None => 1,
  }
}

/// The `n`-th reading of an Orderless argument, counting lexicographically
/// from the argument exactly as it stands (`n == 0`). Anything that cannot be
/// reordered, and any `n` past the last permutation, comes back unchanged.
fn nth_orderless_reading(expr: &Expr, n: usize) -> Expr {
  if n == 0 {
    return expr.clone();
  }
  let Some((head, args)) = orderless_parts(expr) else {
    return expr.clone();
  };
  let mut order: Vec<usize> = (0..args.len()).collect();
  for _ in 0..n {
    if !next_permutation(&mut order) {
      return expr.clone();
    }
  }
  Expr::FunctionCall {
    name: head,
    args: order.into_iter().map(|i| args[i].clone()).collect(),
  }
}

/// Generate next lexicographic permutation in-place. Returns false when done.
fn next_permutation(arr: &mut [usize]) -> bool {
  let n = arr.len();
  if n <= 1 {
    return false;
  }
  // Find largest i such that arr[i] < arr[i+1]
  let mut i = n - 2;
  loop {
    if arr[i] < arr[i + 1] {
      break;
    }
    if i == 0 {
      return false;
    }
    i -= 1;
  }
  // Find largest j such that arr[i] < arr[j]
  let mut j = n - 1;
  while arr[j] <= arr[i] {
    j -= 1;
  }
  arr.swap(i, j);
  arr[i + 1..].reverse();
  true
}

/// Resolve a stored optional-parameter default. `f[x_, y_.]` stores the
/// deferred placeholder `Default[f, i]`, which only becomes a value once a
/// `Default[f]` is set; until then the definition does not apply at all,
/// the way wolframscript leaves `g[1]` unevaluated for `g[x_, y_.] := …`.
fn resolve_param_default(default: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, .. } = default else {
    return Some(default.clone());
  };
  if name != "Default" {
    return Some(default.clone());
  }
  let evaluated = crate::evaluator::evaluate_expr_to_expr(default).ok()?;
  if expr_to_string(&evaluated) == expr_to_string(default) {
    return None;
  }
  Some(evaluated)
}

/// The outcome of evaluating a call that a pattern rule rewrites to itself
/// (`g[x_] := g[x]` applied to `g[3]`): wolframscript keeps applying the
/// rule until `$IterationLimit` stops it, and the call evaluates to
/// `TerminatedEvaluation["IterationLimit"]`. Only a rule *with patterns*
/// does that — a literal one (`f[x] := f[x]`) is a fixed point.
pub(crate) fn iteration_limit_exceeded() -> Expr {
  crate::emit_message(
    "$IterationLimit::itlim: Iteration limit of 4096 exceeded.",
  );
  crate::helpers::call1(
    "TerminatedEvaluation",
    Expr::String("IterationLimit".to_string()),
  )
}

/// True when a rule body, after substitution, is exactly the call being
/// evaluated (`g[x_] := g[x]` applied to `g[3]`).
fn is_identity_rewrite(name: &str, args: &[Expr], body: &Expr) -> bool {
  match body {
    Expr::FunctionCall {
      name: n,
      args: body_args,
    } if n == name && body_args.len() == args.len() => body_args
      .iter()
      .zip(args.iter())
      .all(|(a, b)| expr_to_string(a) == expr_to_string(b)),
    _ => false,
  }
}

thread_local! {
  /// The call (argument slice address and length, head address, recursion
  /// depth) whose unevaluated result [`evaluate_function_call_owned`] builds
  /// itself, and whether the fall-through of that very call was reached.
  static OWNED_FALLTHROUGH: std::cell::Cell<(usize, usize, usize, usize)> =
    const { std::cell::Cell::new((0, 0, 0, 0)) };
  static OWNED_FALLTHROUGH_HIT: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// [`evaluate_function_call_ast`] for a caller that owns the evaluated
/// arguments. When no rule applies, the call is rebuilt by moving `args`
/// into it instead of cloning the slice — a deep copy that, paid at every
/// level of a nested expression such as `Fold[h[{#1, #2}] &, 0, list]`'s,
/// made re-evaluating it quadratic in its depth.
pub(crate) fn evaluate_function_call_owned(
  name: &str,
  args: Vec<Expr>,
) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return evaluate_function_call_ast(name, &args);
  }
  // `evaluate_function_call_ast` runs its body one level deeper.
  let depth = crate::RECURSION_DEPTH.with(std::cell::Cell::get) + 1;
  let key = (
    args.as_ptr() as usize,
    args.len(),
    name.as_ptr() as usize,
    depth,
  );
  let prev_key = OWNED_FALLTHROUGH.with(|c| c.replace(key));
  let prev_hit = OWNED_FALLTHROUGH_HIT.with(|c| c.replace(false));
  let result = evaluate_function_call_ast(name, &args);
  let hit = OWNED_FALLTHROUGH_HIT.with(|c| c.replace(prev_hit));
  OWNED_FALLTHROUGH.with(|c| c.set(prev_key));
  if hit && result.is_ok() {
    return Ok(call(name, args));
  }
  result
}

/// Evaluate the closed form a numeric function returned, so that a call
/// around it finds `Times[1/6, Pi^2]` for `Zeta[2]` and not a quotient as it
/// was written down.
fn in_normal_form(name: &str, result: Expr) -> Result<Expr, InterpreterError> {
  thread_local! {
    static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
  }
  let is_arithmetic = match &result {
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => true,
    Expr::FunctionCall { name, .. } => {
      matches!(name.as_str(), "Plus" | "Times" | "Power")
    }
    _ => false,
  };
  // The arithmetic functions build normal forms themselves.
  if !is_arithmetic
    || ACTIVE.get()
    || matches!(
      name,
      "Plus" | "Times" | "Power" | "Divide" | "Subtract" | "Minus" | "Sqrt"
    )
    || !crate::evaluator::attributes::get_builtin_attributes(name)
      .contains(crate::evaluator::attributes::Attributes::NumericFunction)
    // A form in the function itself would be evaluated without end, and one
    // out of range is left as it is.
    || [name, "Overflow", "Underflow"]
      .iter()
      .any(|head| crate::functions::math_ast::expr_contains_head(&result, head))
  {
    return Ok(result);
  }
  struct Reset;
  impl Drop for Reset {
    fn drop(&mut self) {
      ACTIVE.set(false);
    }
  }
  ACTIVE.set(true);
  let _reset = Reset;
  // The parts have given their messages on the way here.
  crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&result))
}

/// The arguments with the delayed values of an association that is reduced to
/// its values evaluated: `Max[<|a -> 1, b :> 1 + 2|>]` is `3`.
fn with_delayed_values(name: &str, args: &[Expr]) -> Option<Vec<Expr>> {
  let at = usize::from(name == "Apply");
  let Some(Expr::Association(items)) = args.get(at) else {
    return None;
  };
  if !matches!(
    name,
    "Max"
      | "Min"
      | "MinMax"
      | "Total"
      | "Mean"
      | "Median"
      | "Variance"
      | "StandardDeviation"
      | "Quantile"
      | "Quartiles"
      | "Tally"
      | "Counts"
      | "First"
      | "Last"
      | "Apply"
  ) || !items
    .iter()
    .any(|(_, v)| matches!(v, Expr::RuleDelayed { .. }))
  {
    return None;
  }
  let mut out = args.to_vec();
  out[at] = Expr::Association(
    items
      .iter()
      .map(|(k, v)| {
        (
          k.clone(),
          crate::functions::association_ast::assoc_entry_value(k, v),
        )
      })
      .collect(),
  );
  Some(out)
}

pub(crate) fn evaluate_function_call_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // A terminated evaluation stays terminated (see `crate::start_termination`).
  if let Some(tag) = crate::termination_in_flight() {
    return Err(InterpreterError::Terminated(tag));
  }
  // An enclosing TimeConstrained limit that ran out aborts here too: loops
  // such as `FixedPoint[f, 1]` build calls without passing through
  // `evaluate_expr_to_expr`.
  crate::evaluator::resource_limits::check_limits()?;

  // Track recursion depth to prevent stack overflow from mutually-recursive
  // rules (e.g. ArcSec ↔ ArcCos cycles through built-in + user rules).
  // This catches cycles that bypass the depth guard in evaluate_expr_to_expr_impl
  // because they stay entirely within evaluate_function_call_ast_inner.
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

  // Same `$RecursionLimit` budget as `evaluate_expr_to_expr_impl`, read from
  // the environment only once the depth passes the smallest limit Wolfram
  // accepts for the variable (20).
  const MIN_SETTABLE_RECURSION_LIMIT: usize = 20;
  if depth > MIN_SETTABLE_RECURSION_LIMIT {
    let limit = crate::recursion_limit();
    if depth > limit {
      return Err(crate::recursion_limit_exceeded(limit));
    }
  }

  let result = stacker::maybe_grow(2 * 1024 * 1024, 4 * 1024 * 1024, || {
    evaluate_function_call_ast_inner(name, args)
  });
  // Parameters of the wrong shape leave a question about a distribution
  // open.
  let result = match result {
    Err(InterpreterError::EvaluationError(ref message))
      if message.contains("Distribution expects") =>
    {
      return Ok(unevaluated(name, args));
    }
    other => other?,
  };
  let result = in_normal_form(name, result)?;
  Ok(
    crate::functions::math_ast::numerical::continue_past_machine_range(
      name, args, &result,
    )
    .unwrap_or(result),
  )
}

/// Switch any large `Expr::List` value in `values` to the shared
/// (copy-on-write) representation.
///
/// Used before substituting function-call args into a user-defined body:
/// `substitute_variables` clones the bound value at every position the
/// parameter is referenced, so a 1500-element Vec list referenced twice
/// would otherwise cost two full O(N) clones. A shared list clones in O(1),
/// turning the substitution cost from O(N × occurrences) into
/// O(N + occurrences) for that arg — and a list that already is shared (a
/// symbol's value) costs nothing at all, where rebuilding it as a tree
/// copied it on every call.
///
/// Lists shorter than `share_large_lists`' threshold stay plain vectors,
/// where the one-time conversion would dominate.
fn promote_lists_for_substitution(values: &mut [Expr]) {
  // Nested arrays too: a matrix held in a small state list
  // (`{grid, {x, y}, dir}`) is otherwise copied in full at every place the
  // body mentions the parameter.
  for v in values {
    crate::evaluator::share_large_lists(v, 0);
  }
}

/// `f[…, ConditionalExpression[x, c], …]` as `ConditionalExpression[f[…, x,
/// …], c]` for a numeric function or an algebraic transformation `f`; the
/// conditions of several arguments are joined.
fn move_into_conditional_expression(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let parts = |e: &Expr| match e {
    Expr::FunctionCall { name, args }
      if name == "ConditionalExpression" && args.len() == 2 =>
    {
      Some((args[0].clone(), args[1].clone()))
    }
    _ => None,
  };
  if !args.iter().any(|a| parts(a).is_some()) {
    return None;
  }
  let transformation =
    matches!(
      name,
      "Expand" | "Together" | "Factor" | "Cancel" | "Apart" | "D" | "Integrate"
    ) && args.iter().skip(1).all(|a| !matches!(a, Expr::List(_)));
  if !transformation
    && !crate::evaluator::attributes::get_builtin_attributes(name)
      .contains(Attributes::NumericFunction)
  {
    return None;
  }
  let mut conditions: Vec<Expr> = Vec::new();
  let values: Vec<Expr> = args
    .iter()
    .map(|a| {
      let Some((value, condition)) = parts(a) else {
        return a.clone();
      };
      match &condition {
        Expr::FunctionCall { name, args } if name == "And" => {
          conditions.extend(args.iter().cloned());
        }
        _ => conditions.push(condition),
      }
      value
    })
    .collect();
  if args.iter().filter(|a| parts(a).is_some()).count() > 1 {
    let mut keyed: Vec<(String, Expr)> = conditions
      .into_iter()
      .map(|c| (expr_to_string(&c), c))
      .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.dedup_by(|a, b| a.0 == b.0);
    conditions = keyed.into_iter().map(|(_, c)| c).collect();
  }
  let condition = if conditions.len() == 1 {
    conditions.remove(0)
  } else {
    call("And", conditions)
  };
  Some(evaluate_function_call_ast(name, &values).and_then(|value| {
    crate::evaluator::evaluate_expr_to_expr(&call(
      "ConditionalExpression",
      vec![value, condition],
    ))
  }))
}

/// Whether assigning `candidate` to parameter `param_idx` agrees with what an
/// earlier slot of the same pattern-variable name already consumed. A
/// non-linear pattern like `f[a__, a__]` repeats a name across slots, and the
/// repeated slots must receive the same arguments — so a split that breaks the
/// repeat is rejected here and the caller backtracks to the next one.
fn repeat_ok(
  params: &[String],
  assigned: &[Vec<Expr>],
  param_idx: usize,
  candidate: &[Expr],
) -> bool {
  let Some(name) = params.get(param_idx) else {
    return true;
  };
  if name.is_empty() || name.starts_with('_') {
    return true;
  }
  for (i, prev) in assigned.iter().enumerate() {
    if params.get(i).map(String::as_str) != Some(name.as_str()) {
      continue;
    }
    if prev.len() != candidate.len()
      || !prev
        .iter()
        .zip(candidate)
        .all(|(a, b)| crate::evaluator::pattern_matching::expr_equal(a, b))
    {
      return false;
    }
  }
  true
}

/// Match the argument(s) a structural slot received against its pattern.
/// A sequence slot (`r : (_Rule)..`) may hold several arguments packed as
/// `Sequence[…]`, or none: they are matched as the elements of a list
/// against the one-element list pattern, which is how the pattern sees the
/// arguments of a call.
fn structural_slot_match(
  arg: &Expr,
  pattern: &Expr,
  is_sequence: bool,
) -> Option<Vec<(String, Expr)>> {
  if !is_sequence {
    return crate::evaluator::pattern_matching::match_pattern(arg, pattern);
  }
  let items: Vec<Expr> = match arg {
    Expr::FunctionCall { name, args } if name == "Sequence" => args.to_vec(),
    other => vec![other.clone()],
  };
  crate::evaluator::pattern_matching::match_pattern(
    &Expr::List(items.into()),
    &Expr::List(vec![pattern.clone()].into()),
  )
}

/// The pattern-variable names the argument splitter must treat as repeated.
///
/// `constrain_repeated_params` stores every slot after the first occurrence of
/// a name under a synthetic `__sp<i>` name and moves the original pattern into
/// a `__StructuralPattern__` condition, so `f[a__, a__]` is stored as params
/// `["a", "__sp1"]`. Recover the original name from that condition — otherwise
/// the splitter cannot see the repeat and may commit to a split (`a → 1`,
/// `__sp1 → 2, 1, 2`) that the later structural check rejects outright instead
/// of backtracking to the split that honors it (`a → 1, 2` twice).
fn repeat_check_names(
  params: &[String],
  conditions: &[Option<Expr>],
) -> Vec<String> {
  fn pattern_name(pat: &Expr) -> Option<&str> {
    match pat {
      Expr::Pattern { name, .. } | Expr::PatternTest { name, .. } => {
        Some(name.as_str())
      }
      _ => None,
    }
  }
  params
    .iter()
    .enumerate()
    .map(|(i, param)| {
      let recovered = match conditions.get(i).and_then(|c| c.as_ref()) {
        Some(Expr::FunctionCall { name, args })
          if name == "__StructuralPattern__" && args.len() == 2 =>
        {
          pattern_name(&args[1])
        }
        _ => None,
      };
      recovered.unwrap_or(param.as_str()).to_string()
    })
    .collect()
}

/// Distribute function call args to params using backtracking,
/// handling BlankSequence/BlankNullSequence params that consume variable numbers of args.
/// `assigned` carries the args already given to params `0..param_idx` so a
/// repeated pattern variable can reject (and backtrack past) a split that
/// gives its slots different arguments.
fn distribute_args_to_params(
  args: &[Expr],
  params: &[String],
  blank_types: &[u8],
  param_heads: &[Option<String>],
  param_defaults: &[Option<Expr>],
  param_idx: usize,
  assigned: &[Vec<Expr>],
) -> Option<Vec<Vec<Expr>>> {
  stacker::maybe_grow(2 * 1024 * 1024, 4 * 1024 * 1024, || {
    distribute_args_to_params_impl(
      args,
      params,
      blank_types,
      param_heads,
      param_defaults,
      param_idx,
      assigned,
    )
  })
}

fn distribute_args_to_params_impl(
  args: &[Expr],
  params: &[String],
  blank_types: &[u8],
  param_heads: &[Option<String>],
  param_defaults: &[Option<Expr>],
  param_idx: usize,
  assigned: &[Vec<Expr>],
) -> Option<Vec<Vec<Expr>>> {
  if param_idx >= blank_types.len() {
    return if args.is_empty() { Some(vec![]) } else { None };
  }

  let bt = blank_types[param_idx];
  let head = &param_heads[param_idx];

  if bt >= 2 {
    // Sequence param: consume min..max args
    let min_count: usize = usize::from(bt == 2);
    let rest_min: usize = blank_types[param_idx + 1..]
      .iter()
      .zip(param_defaults[param_idx + 1..].iter())
      .map(|(&t, d)| {
        if d.is_some() {
          0
        } else if t >= 2 {
          usize::from(t == 2)
        } else {
          1
        }
      })
      .sum();
    let max_count = if args.len() >= rest_min {
      args.len() - rest_min
    } else {
      return None;
    };

    for count in min_count..=max_count {
      let seq_args = &args[..count];
      // Check head constraint
      if let Some(h) = head
        && !seq_args.iter().all(|a| {
          crate::evaluator::pattern_matching::head_constraint_matches(
            &crate::evaluator::pattern_matching::get_expr_head(a),
            h,
          )
        })
      {
        continue;
      }
      if !repeat_ok(params, assigned, param_idx, seq_args) {
        continue;
      }
      let mut next_assigned = assigned.to_vec();
      next_assigned.push(seq_args.to_vec());
      if let Some(mut rest) = distribute_args_to_params(
        &args[count..],
        params,
        blank_types,
        param_heads,
        param_defaults,
        param_idx + 1,
        &next_assigned,
      ) {
        rest.insert(0, seq_args.to_vec());
        return Some(rest);
      }
    }
    None
  } else {
    // Regular param: consume 0 or 1 args
    if args.is_empty() {
      // Try using default
      if param_defaults[param_idx].is_some() {
        let mut next_assigned = assigned.to_vec();
        next_assigned.push(vec![]);
        if let Some(mut rest) = distribute_args_to_params(
          args,
          params,
          blank_types,
          param_heads,
          param_defaults,
          param_idx + 1,
          &next_assigned,
        ) {
          rest.insert(0, vec![]);
          return Some(rest);
        }
      }
      return None;
    }
    // Check head constraint
    if let Some(h) = head
      && !crate::evaluator::pattern_matching::head_constraint_matches(
        &crate::evaluator::pattern_matching::get_expr_head(&args[0]),
        h,
      )
    {
      return None;
    }
    let taken = vec![args[0].clone()];
    if !repeat_ok(params, assigned, param_idx, &taken) {
      return None;
    }
    let mut next_assigned = assigned.to_vec();
    next_assigned.push(taken.clone());
    if let Some(mut rest) = distribute_args_to_params(
      &args[1..],
      params,
      blank_types,
      param_heads,
      param_defaults,
      param_idx + 1,
      &next_assigned,
    ) {
      rest.insert(0, taken);
      return Some(rest);
    }
    None
  }
}

/// Extract option bindings from function arguments for OptionsPattern.
/// Merges explicit options with stored Options[func_name] defaults.
/// The options an `OptionsPattern[…]` nested inside an argument pattern
/// matched (`g[h[x_, OptionsPattern[{"A" -> 1}]]] := OptionValue[h, "A"]`),
/// reported by the structural matcher under its `__OptionsPattern__` key,
/// as an `OPTION_VALUE_CONTEXT` frame for the time the body evaluates. Its
/// name, `NESTED_OPTIONS_FRAME`, keeps it from answering a one-argument
/// `OptionValue[name]`, which in Wolfram only reads the defining head's own
/// options.
struct NestedOptionFrame(bool);

pub(crate) const NESTED_OPTIONS_FRAME: &str = "\u{0}nested";

impl NestedOptionFrame {
  fn push(structural: &[(String, Expr)]) -> Self {
    let nested: Vec<(String, Expr)> = structural
      .iter()
      .filter(|(k, _)| k == "__OptionsPattern__")
      .flat_map(|(_, v)| match v {
        Expr::List(items) => {
          items.iter().filter_map(extract_rule_pair).collect()
        }
        _ => Vec::new(),
      })
      .collect();
    if nested.is_empty() {
      return NestedOptionFrame(false);
    }
    crate::OPTION_VALUE_CONTEXT.with(|ctx| {
      ctx
        .borrow_mut()
        .push((NESTED_OPTIONS_FRAME.to_string(), nested));
    });
    NestedOptionFrame(true)
  }
}

impl Drop for NestedOptionFrame {
  fn drop(&mut self) {
    if self.0 {
      crate::OPTION_VALUE_CONTEXT.with(|ctx| {
        ctx.borrow_mut().pop();
      });
    }
  }
}

fn collect_option_bindings(
  func_name: &str,
  params: &[String],
  effective_args: &[Expr],
  inline_opts: Option<&Vec<Expr>>,
) -> Option<Vec<(String, Expr)>> {
  // Find the __opts parameter
  let opts_idx = params.iter().position(|p| p.starts_with("__opts"))?;
  let opts_arg = &effective_args[opts_idx];

  // Get defaults: inline OptionsPattern[{...}] defaults take priority over Options[func_name]
  let defaults: Vec<Expr> = if let Some(inline) = inline_opts {
    inline.clone()
  } else {
    crate::FUNC_OPTIONS
      .with(|m| m.borrow().get(func_name).cloned())
      .unwrap_or_default()
  };

  // Build default bindings. A symbol among the defaults
  // (`OptionsPattern[{f, Graphics3D}]`) stands for its current Options; an
  // earlier source of an option wins over a later one.
  let mut bindings: Vec<(String, Expr)> = Vec::new();
  fn add_defaults(rule: &Expr, bindings: &mut Vec<(String, Expr)>) {
    match rule {
      Expr::Identifier(sym) => {
        let options = crate::FUNC_OPTIONS
          .with(|m| m.borrow().get(sym).cloned())
          .or_else(|| {
            match crate::evaluator::evaluate_function_call_ast(
              "Options",
              &[Expr::Identifier(sym.clone())],
            ) {
              Ok(Expr::List(ref items)) => Some(items.to_vec()),
              _ => None,
            }
          })
          .unwrap_or_default();
        for o in &options {
          add_defaults(o, bindings);
        }
      }
      Expr::List(items) => {
        for item in items {
          add_defaults(item, bindings);
        }
      }
      _ => {
        if let Some((key, val)) = extract_rule_pair(rule)
          && !bindings.iter().any(|(k, _)| *k == key)
        {
          bindings.push((key, val));
        }
      }
    }
  }
  for rule in &defaults {
    add_defaults(rule, &mut bindings);
  }

  // Extract explicit options from the argument. Wolfram accepts a
  // single rule, a Sequence of rules, a list of rules, or arbitrarily-
  // nested lists/Sequences thereof — `f[x, {{{n -> 4}}}]` should still
  // pull `n -> 4` out for OptionValue lookups.
  fn collect_rules(expr: &Expr, out: &mut Vec<Expr>) {
    match expr {
      Expr::Rule { .. } | Expr::RuleDelayed { .. } => out.push(expr.clone()),
      Expr::List(items) => {
        for item in items {
          collect_rules(item, out);
        }
      }
      Expr::FunctionCall { name, args } if name == "Sequence" => {
        for arg in args {
          collect_rules(arg, out);
        }
      }
      _ => {}
    }
  }
  let mut explicit_rules: Vec<Expr> = Vec::new();
  collect_rules(opts_arg, &mut explicit_rules);

  // Override defaults with explicit options. The first explicit rule for
  // a name wins, as `OptionValue` takes the first matching option:
  // `f[a -> 1, a -> 2]` sees `a` as 1.
  let mut explicit_keys: Vec<String> = Vec::new();
  let known: Vec<String> = bindings.iter().map(|(k, _)| k.clone()).collect();
  // (Reported whenever `OptionValue` looks something up.)
  let mut unknown = vec![match inline_opts.map(Vec::as_slice) {
    Some([Expr::Identifier(source)]) => Expr::Identifier(source.clone()),
    Some(rules) => Expr::List(rules.to_vec().into()),
    None => Expr::Identifier(func_name.to_string()),
  }];
  for rule in &explicit_rules {
    if let Some((key, val)) = extract_rule_pair(rule) {
      if !known.contains(&key) {
        unknown.push(Expr::Identifier(key.clone()));
      }
      if explicit_keys.contains(&key) {
        continue;
      }
      explicit_keys.push(key.clone());
      if let Some(existing) = bindings.iter_mut().find(|(k, _)| k == &key) {
        existing.1 = val;
      } else {
        bindings.push((key, val));
      }
    }
  }
  if unknown.len() > 1 {
    bindings.push((
      super::predicate_functions::UNKNOWN_OPTIONS.to_string(),
      Expr::List(unknown.into()),
    ));
  }

  Some(bindings)
}

/// Extract the key-value pair from a Rule or RuleDelayed expression.
/// Both Symbol keys (`m -> 7`) and String keys (`"m" -> 7`) collapse to
/// the bare name `"m"` so that `OptionValue[m]` and `OptionValue["m"]`
/// both find the same binding (matching Wolfram).
fn extract_rule_pair(rule: &Expr) -> Option<(String, Expr)> {
  match rule {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      let key = match pattern.as_ref() {
        Expr::Identifier(s) => s.clone(),
        Expr::String(s) => s.clone(),
        _ => expr_to_string(pattern),
      };
      Some((key, *replacement.clone()))
    }
    _ => None,
  }
}

/// Unwrap a possibly Labeled-wrapped graph edge and return its two endpoints,
/// regardless of direction. Handles Rule (`a -> b`), DirectedEdge,
/// UndirectedEdge and TwoWayRule (`a <-> b`).
fn edge_endpoints(edge: &Expr) -> Option<(Expr, Expr)> {
  edge_endpoints_dir(edge).map(|(s, d, _)| (s, d))
}

/// Like `edge_endpoints` but also reports whether the edge is directed.
/// Rule and DirectedEdge are directed; TwoWayRule and UndirectedEdge are not.
fn edge_endpoints_dir(edge: &Expr) -> Option<(Expr, Expr, bool)> {
  // Peel a Labeled[edge, label] wrapper if present.
  let inner = match edge {
    Expr::FunctionCall { name, args }
      if name == "Labeled" && args.len() == 2 =>
    {
      &args[0]
    }
    _ => edge,
  };
  match inner {
    Expr::Rule {
      pattern,
      replacement,
    } => Some(((**pattern).clone(), (**replacement).clone(), true)),
    Expr::FunctionCall { name, args } if args.len() == 2 => match name.as_str()
    {
      "DirectedEdge" | "Rule" => Some((args[0].clone(), args[1].clone(), true)),
      "UndirectedEdge" | "TwoWayRule" => {
        Some((args[0].clone(), args[1].clone(), false))
      }
      _ => None,
    },
    // (The third argument of an edge is its tag.)
    Expr::FunctionCall { name, args }
      if args.len() == 3
        && matches!(name.as_str(), "DirectedEdge" | "UndirectedEdge") =>
    {
      let directed = name == "DirectedEdge";
      Some((args[0].clone(), args[1].clone(), directed))
    }
    _ => None,
  }
}

/// True if `s` is a plain Wolfram symbol name (letters/digits/`$`/context
/// backtick, not starting with a digit). A FunctionCall whose head is *not*
/// identifier-like is really a stringified expression (e.g. a pure function
/// `#1 > 0 &` used as a `?test`) that must be re-parsed before it can apply.
fn is_identifier_like(s: &str) -> bool {
  let mut chars = s.chars();
  match chars.next() {
    Some(c) if c.is_alphabetic() || c == '$' => s
      .chars()
      .all(|c| c.is_alphanumeric() || c == '$' || c == '`'),
    _ => false,
  }
}

/// Load a context named alongside a package in
/// `BeginPackage["A`", {"B`", …}]`, the way wolframscript's `BeginPackage`
/// does — it calls `Needs` on each of them, so the file providing `B`` is
/// read before `A``'s own definitions are. Without the read the context is
/// only *named*, and every symbol the package expects from it is missing.
///
/// A context already loaded, or one that ships with the Wolfram Language
/// (Woxi keeps every built-in in one namespace), needs no file.
/// Bring into being the symbols a context that ships with the Wolfram
/// Language exports. Woxi keeps its built-ins in one namespace, so nothing
/// else would create them — and a package that reads one of the names by its
/// short form has to land on the same symbol the built-in produces.
pub(crate) fn register_standard_context_symbols(ctx: &str) {
  // Loaded is loaded: the package is in `$Packages` from now on, and the
  // functions it defines answer to their qualified names.
  crate::register_package(ctx.to_string());
  if ctx == "CodeParser`" {
    crate::functions::code_parser::register_context_symbols();
    // Reading `LeafNode` after the context is loaded has to find
    // `CodeParser`LeafNode`, which is what putting the context on
    // `$ContextPath` is for. Only the contexts Woxi has symbols for go on
    // the path; the rest stay named but empty, as before.
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "ComputationalGeometry`" {
    // Its exports, so a bare `ConvexHull` read after loading is
    // `ComputationalGeometry`ConvexHull`; one read before it (on the same
    // line, say) stays the `Global`` symbol, as in wolframscript.
    for name in [
      "AllPoints",
      "BoundedDiagram",
      "ConvexHull",
      "ConvexHullArea",
      "ConvexHullMedian",
      "DelaunayTriangulation",
      "DelaunayTriangulationQ",
      "DiagramPlot",
      "Hull",
      "LabelPoints",
      "NearestNeighbor",
      "PlanarGraphPlot",
      "Ray",
      "TileAreas",
      "TriangularSurfacePlot",
      "TrimPoints",
      "VoronoiDiagram",
    ] {
      crate::evaluator::contexts::create_symbol(&format!(
        "ComputationalGeometry`{name}"
      ));
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "BarCharts`" {
    // Its exports that are not System symbols, plus its own `BarSpacing`
    // (a loaded notebook reads it back as `BarCharts`BarSpacing`). Its own
    // `BarChart` shadows the System one while the package is on
    // `$ContextPath`; dispatch redirects the bare name (see
    // `evaluate_function_call_ast_inner`).
    for name in [
      "BarEdgeStyle",
      "BarEdges",
      "BarGroupSpacing",
      "BarLabels",
      "BarOrientation",
      "BarSpacing",
      "BarStyle",
      "BarValues",
      "GeneralizedBarChart",
      "GeneralizedBarChart3D",
      "PercentileBarChart",
      "StackedBarChart",
    ] {
      crate::evaluator::contexts::create_symbol(&format!("{ctx}{name}"));
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "PlotLegends`" {
    // Its exports, so a bare `ShowLegend` read after loading is
    // `PlotLegends`ShowLegend` (the dispatch entry Woxi implements), and
    // the legend options it reads answer to their bare names too.
    for name in [
      "Legend",
      "LegendBackground",
      "LegendBorder",
      "LegendLabelSpace",
      "LegendPosition",
      "LegendShadow",
      "LegendSize",
      "LegendTextSpace",
      "PlotLegend",
      "ShowLegend",
    ] {
      crate::evaluator::contexts::create_symbol(&format!("{ctx}{name}"));
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "PolyhedronOperations`" {
    // Its exports, so a bare `Truncate` read after loading is
    // `PolyhedronOperations`Truncate` (the dispatch entry Woxi implements).
    for name in ["Geodesate", "OpenTruncate", "Stellate", "Truncate"] {
      crate::evaluator::contexts::create_symbol(&format!("{ctx}{name}"));
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "Polytopes`" {
    // Its functions are dispatch entries on the names it exports, active
    // while it is on `$ContextPath`; the symbols are created so a bare
    // `Pentagon` read afterwards is `Polytopes`Pentagon`. (`Triangle` and
    // `Square` stay the System symbols.)
    for name in [
      "CircumscribedRadius",
      "Decagon",
      "Digon",
      "Dodecagon",
      "Faces",
      "Heptagon",
      "Hexagon",
      "InscribedRadius",
      "Nonagon",
      "NumberOfEdges",
      "NumberOfFaces",
      "NumberOfVertices",
      "Octagon",
      "Pentagon",
      "Undecagon",
      "Vertices",
    ] {
      crate::evaluator::contexts::create_symbol(&format!("Polytopes`{name}"));
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "GraphUtilities`" {
    // Its exports that are not System symbols; read after loading, a bare
    // `HamiltonianCycles` is `GraphUtilities\`HamiltonianCycles`.
    for name in [
      "Aggressive",
      "Bicomponents",
      "CommunityModularity",
      "CommunityStructureAssignment",
      "CommunityStructurePartition",
      "ExpressionTreePlot",
      "GraphCoordinates",
      "GraphCoordinates3D",
      "GraphEdit",
      "GraphPath",
      "HamiltonianCycles",
      "LineScaledCoordinate",
      "LinkRankMatrix",
      "LinkRanks",
      "MaximalBipartiteMatching",
      "MaximalIndependentEdgeSet",
      "MaximalIndependentVertexSet",
      "MinCut",
      "MinimumBandwidthOrdering",
      "NeighborhoodSubgraph",
      "NeighborhoodVertices",
      "PageRanks",
      "PageRankVector",
      "Parent",
      "PseudoDiameter",
      "RecursionMethod",
      "RefinementMethod",
      "RemoveSinks",
      "StrongComponents",
      "TeleportProbability",
      "ToCombinatoricaGraph",
      "WeakComponents",
      "Weighted",
    ] {
      crate::evaluator::contexts::create_symbol(&format!("{ctx}{name}"));
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "Splines`" {
    // A bare `Spline` read after the package is loaded is the package's.
    for name in crate::functions::splines_package::EXPORTS {
      crate::evaluator::contexts::create_symbol(&format!("{ctx}{name}"));
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "VectorFieldPlots`" {
    // A bare `VectorFieldPlot` read after the package is loaded is the
    // package's; its functions dispatch on the qualified names.
    for name in crate::functions::vector_field_plots::EXPORTS {
      crate::evaluator::contexts::create_symbol(&format!("{ctx}{name}"));
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "WorldPlot`" {
    // A bare `WorldPlot` read after the package is loaded is the package's,
    // and `World` holds the names of every country.
    for name in crate::functions::world_plot_package::EXPORTS {
      crate::evaluator::contexts::create_symbol(&format!("{ctx}{name}"));
    }
    crate::functions::world_plot_package::on_load();
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "HypothesisTesting`" {
    // A bare `MeanCI` read after the package is loaded is the package's.
    for name in [
      "ChiSquareCI",
      "ChiSquarePValue",
      "EqualVariances",
      "FRatioCI",
      "FRatioPValue",
      "FullReport",
      "KnownVariance",
      "MeanCI",
      "MeanDifferenceCI",
      "MeanDifferenceTest",
      "MeanTest",
      "NormalCI",
      "NormalPValue",
      "OneSidedPValue",
      "StudentTCI",
      "StudentTPValue",
      "TwoSided",
      "TwoSidedPValue",
      "VarianceCI",
      "VarianceRatioCI",
      "VarianceRatioTest",
    ] {
      crate::evaluator::contexts::create_symbol(&format!(
        "HypothesisTesting`{name}"
      ));
    }
    // The package defines `Options[f]` for each function it implements
    // (kept if the session already changed them with `SetOptions`).
    for (name, _) in crate::functions::math_ast::LEGACY_OPTIONS {
      let full = format!("HypothesisTesting`{name}");
      if let Some(defaults) =
        crate::functions::math_ast::legacy_default_options(name)
      {
        crate::FUNC_OPTIONS.with(|m| {
          m.borrow_mut().entry(full).or_insert(defaults);
        });
      }
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "HierarchicalClustering`" {
    // A bare `ClusterFlatten` read after the package is loaded is the
    // package's; one read on the same line as the `Get` (before it ran) is
    // `Global\`ClusterFlatten` and stays undefined, as in wolframscript.
    for name in [
      "Agglomerate",
      "Cluster",
      "ClusterFlatten",
      "ClusterSplit",
      "DendrogramPlot",
      "DirectAgglomerate",
      "DistanceMatrix",
      "HighlightLevel",
      "HighlightStyle",
      "LeafLabels",
      "Linkage",
      "Orientation",
      "TruncateDendrogram",
    ] {
      crate::evaluator::contexts::create_symbol(&format!("{ctx}{name}"));
    }
    crate::prepend_to_context_path(ctx);
  }
  if ctx == "Combinatorica`" {
    // Combinatorica has no values to pre-create (its functions are ordinary
    // dispatch entries, not symbol-table lookups), but putting it on
    // `$ContextPath` is what lets `combinatorica_context_active` in
    // `evaluate_function_call_ast_inner` redirect the bare names it shadows
    // (`Derangements`, `Permutations[n_Integer]`) to their
    // `Combinatorica\`` implementation.
    crate::prepend_to_context_path(ctx);
  }
}

#[cfg(not(target_arch = "wasm32"))]
fn load_needed_context(ctx: &str) -> Result<(), InterpreterError> {
  if crate::utils::is_standard_distribution_context(ctx)
    || crate::packages_list().iter().any(|pkg| pkg == ctx)
  {
    if !package_loaded(ctx) {
      crate::functions::plot_legends_package::announce_obsolete_package(ctx);
    }
    register_standard_context_symbols(ctx);
    crate::register_package(ctx.to_string());
    return Ok(());
  }
  use crate::evaluator::dispatch::io_functions::{
    evaluate_file, resolve_get_target,
  };
  // The read file opens and closes its own package; `$ContextPath` is the
  // caller's business, so put back whatever the file left behind.
  let saved_path = crate::save_context_path();
  let loaded = resolve_get_target(ctx).as_deref().and_then(evaluate_file);
  crate::restore_context_path(saved_path);
  if let Some(result) = loaded {
    result?;
  } else {
    crate::emit_message_to_stdout(&format!("Get::noopen: Cannot open {ctx}."));
  }
  // Either the file never opened, or it opened without creating the context
  // it was supposed to provide. Both are the same thing to the caller.
  if !crate::packages_list().iter().any(|pkg| pkg == ctx) {
    crate::emit_message_to_stdout(&format!(
      "Needs::nocont: Context {ctx} was not created when Needs was evaluated."
    ));
    crate::register_package(ctx.to_string());
  }
  Ok(())
}

#[cfg(target_arch = "wasm32")]
fn load_needed_context(ctx: &str) -> Result<(), InterpreterError> {
  register_standard_context_symbols(ctx);
  crate::register_package(ctx.to_string());
  Ok(())
}

/// Rewrite a legacy `PieCharts\`` option to the option `PieChart` accepts
/// today, so `PieCharts\`PieChart` can be normalized to a plain `PieChart`
/// call (see the qualified-name normalization below) without its options
/// being left unevaluated under their old, unrecognized names.
fn normalize_piecharts_option(arg: &Expr) -> Expr {
  fn renamed_option(pattern: &Expr) -> Option<&'static str> {
    match pattern {
      // The option names are spelled bare once `Get["PieCharts`"]` has put
      // the package on `$ContextPath`, qualified otherwise.
      Expr::Identifier(id)
        if id == "PieCharts`PieStyle" || id == "PieStyle" =>
      {
        Some("ChartStyle")
      }
      Expr::Identifier(id)
        if id == "PieCharts`PieLabels" || id == "PieLabels" =>
      {
        Some("ChartLabels")
      }
      _ => None,
    }
  }
  // `PieStyle -> {{Red}, {Green, EdgeForm[…]}, …}` gave each wedge a list
  // of directives; the modern `ChartStyle` spells one wedge's directives
  // as `Directive[…]`.
  fn translated_value(new_name: &str, value: &Expr) -> Expr {
    match value {
      Expr::List(items) if new_name == "ChartStyle" => Expr::List(
        items
          .iter()
          .map(|item| match item {
            Expr::List(directives) => Expr::FunctionCall {
              name: "Directive".to_string(),
              args: directives.clone(),
            },
            other => other.clone(),
          })
          .collect(),
      ),
      other => other.clone(),
    }
  }
  match arg {
    Expr::Rule {
      pattern,
      replacement,
    } => match renamed_option(pattern) {
      Some(new_name) => {
        rule_expr(id_expr(new_name), translated_value(new_name, replacement))
      }
      None => arg.clone(),
    },
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => match renamed_option(pattern) {
      Some(new_name) => rule_delayed_expr(
        id_expr(new_name),
        translated_value(new_name, replacement),
      ),
      None => arg.clone(),
    },
    other => other.clone(),
  }
}

/// Translate the arguments of a legacy `PieCharts\`PieChart` call to the
/// modern `PieChart`: rename its options (see
/// [`normalize_piecharts_option`]) and keep its wedge layout. The package
/// laid the first wedge out from the positive x axis and went
/// counterclockwise, whereas `PieChart` starts at 9 o'clock and goes
/// clockwise, so an explicit `SectorOrigin -> 0` is added unless the call
/// names one itself.
fn normalize_piecharts_args(args: &[Expr]) -> Vec<Expr> {
  let mut out: Vec<Expr> =
    args.iter().map(normalize_piecharts_option).collect();
  let names_sector_origin = out.iter().any(|a| {
    matches!(
      a,
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(id) if id == "SectorOrigin")
    )
  });
  if !names_sector_origin {
    out.push(rule_expr(id_expr("SectorOrigin"), Expr::Integer(0)));
  }
  out
}

/// Evaluate one stored overload condition against the call's bindings.
///
/// A literal slot (`f[p_, g[2, 3]] := …`) is stored as `_dvN === literal`
/// with the literal already evaluated at definition time. Re-evaluating that
/// comparison per call would evaluate the literal again, and a literal that
/// calls a head whose own rules mention `f` (`g[f[e, 1], _] := …`) then
/// recurses forever. The literal is a pattern, not an expression to
/// compute, so it is compared structurally as it was stored.
fn eval_dispatch_condition(
  cond_expr: &Expr,
  bindings: &[(&str, &Expr)],
  substituted_cond: &Expr,
) -> Result<Expr, InterpreterError> {
  if let Expr::Comparison {
    operands,
    operators,
  } = cond_expr
    && let [Expr::Identifier(slot), literal] = operands.as_slice()
    && slot.starts_with("_dv")
    && matches!(operators.as_slice(), [ComparisonOp::SameQ])
    && let Some((_, value)) = bindings.iter().find(|(n, _)| n == slot)
  {
    return crate::functions::boolean_ast::same_q_ast(&[
      (*value).clone(),
      literal.clone(),
    ]);
  }
  evaluate_expr_to_expr(substituted_cond)
}

/// A `NumericArray[data, type]` stands for the array `data`: Wolfram's
/// structural list functions work on that array and give a NumericArray of
/// the same type back (`Take`, `Reverse`, `Part` of a row, …), and a few
/// summaries give plain values (`Total`, `Max`, `Length`). Functions that
/// traverse the elements (`Map`, `Sort`, `Mean`) are not listed: Wolfram
/// refuses those. `None` when no argument is a NumericArray.
fn numeric_array_list_operation(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  const STRUCTURAL: &[&str] = &[
    "Take",
    "Drop",
    "Reverse",
    "Transpose",
    "First",
    "Last",
    "Rest",
    "Most",
    "Part",
    "Flatten",
    "RotateLeft",
    "RotateRight",
    "ArrayReshape",
    "Differences",
    "Join",
  ];
  const VALUES: &[&str] = &["Total", "Max", "Min", "Length"];
  let structural = STRUCTURAL.contains(&name);
  if !structural && !VALUES.contains(&name) {
    return None;
  }
  let payload = |e: &Expr| match e {
    Expr::FunctionCall { name, args: na }
      if name == "NumericArray"
        && (na.len() == 1 || na.len() == 2)
        && matches!(&na[0], Expr::List(_)) =>
    {
      Some((na[0].clone(), na.get(1).cloned()))
    }
    _ => None,
  };
  let mut array_type = None;
  let mut found = false;
  let dense: Vec<Expr> = args
    .iter()
    .map(|a| match payload(a) {
      Some((data, ty)) => {
        found = true;
        if array_type.is_none() {
          array_type = ty;
        }
        data
      }
      None => a.clone(),
    })
    .collect();
  // Only the array argument itself: `Take[list, na]` is not this, and Join
  // joins NumericArrays with each other only.
  if !found
    || payload(&args[0]).is_none()
    || (name == "Join" && !args.iter().all(|a| payload(a).is_some()))
  {
    return None;
  }
  let result = match evaluate_function_call_ast(name, &dense) {
    Ok(r) => r,
    Err(e) => return Some(Err(e)),
  };
  if structural && matches!(result, Expr::List(_)) {
    let mut wrap = vec![result];
    wrap.extend(array_type);
    return Some(evaluate_function_call_ast("NumericArray", &wrap));
  }
  Some(Ok(result))
}

/// The plots of array data draw a `NumericArray[data, type]` as the array
/// it holds (`ArrayPlot[na]`, `ListPlot3D[Reverse[na]]`), where Woxi's
/// renderers expect the list itself. `None` when the data of `name` is not
/// a NumericArray.
fn numeric_array_plot(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  const ARRAY_PLOTS: &[&str] = &[
    "ArrayPlot",
    "MatrixPlot",
    "ReliefPlot",
    "ListPlot",
    "ListLinePlot",
    "ListPlot3D",
    "ListDensityPlot",
    "ListContourPlot",
  ];
  if !ARRAY_PLOTS.contains(&name) {
    return None;
  }
  let Some(Expr::FunctionCall {
    name: head,
    args: na,
  }) = args.first()
  else {
    return None;
  };
  if head != "NumericArray"
    || !(na.len() == 1 || na.len() == 2)
    || !matches!(&na[0], Expr::List(_))
  {
    return None;
  }
  let mut dense = args.to_vec();
  dense[0] = na[0].clone();
  Some(evaluate_function_call_ast(name, &dense))
}

/// The rules defined for `name`, as a copy the caller can keep while
/// evaluating (which may redefine them). Every call of a user-defined
/// function asks for them, so the copy is made once per change to the
/// definitions and shared until the next one: copying the bodies of all of a
/// function's rules on each of its calls was a large part of what a small
/// recursive function cost.
fn user_overloads(
  name: &str,
) -> Option<std::rc::Rc<Vec<crate::evaluator::stored_rule::StoredRule>>> {
  type Snapshot = (
    u64,
    std::rc::Rc<Vec<crate::evaluator::stored_rule::StoredRule>>,
  );
  thread_local! {
    static SNAPSHOTS: std::cell::RefCell<rustc_hash::FxHashMap<String, Snapshot>> =
      std::cell::RefCell::new(rustc_hash::FxHashMap::default());
  }
  // Every change to `FUNC_DEFS` advances this epoch (see `crate::epoch`).
  let epoch = crate::epoch::current_protected_epoch();
  if let Some(defs) = SNAPSHOTS.with(|s| {
    s.borrow()
      .get(name)
      .filter(|(at, _)| *at == epoch)
      .map(|(_, defs)| defs.clone())
  }) {
    return Some(defs);
  }
  let Some(defs) = crate::FUNC_DEFS.with(|m| m.borrow().get(name).cloned())
  else {
    SNAPSHOTS.with(|s| s.borrow_mut().remove(name));
    return None;
  };
  let defs = std::rc::Rc::new(defs);
  SNAPSHOTS.with(|s| {
    s.borrow_mut()
      .insert(name.to_string(), (epoch, defs.clone()))
  });
  Some(defs)
}

/// The arguments with only the first of several rules for the same option at
/// their end, or `None` if none is repeated.
fn with_options_once(args: &[Expr]) -> Option<Vec<Expr>> {
  fn option_name(e: &Expr) -> Option<&str> {
    match crate::functions::expr_form::rule_parts(e) {
      Some((Expr::Identifier(o), ..)) => Some(o),
      _ => None,
    }
  }
  let first = args.len()
    - args
      .iter()
      .rev()
      .take_while(|a| option_name(a).is_some())
      .count();
  if first == 0 {
    return None;
  }
  let mut once = args[..first].to_vec();
  for (i, option) in args.iter().enumerate().skip(first) {
    let name = option_name(option);
    if !args[first..i].iter().any(|o| option_name(o) == name) {
      once.push(option.clone());
    }
  }
  (once.len() < args.len()).then_some(once)
}

fn evaluate_function_call_ast_inner(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if let Some(values) = with_delayed_values(name, args) {
    return evaluate_function_call_ast_inner(name, &values);
  }
  // Throw[value] / Throw[value, tag] reached with evaluated arguments (as
  // `Throw /@ {a, b}` applies it) throws just like the written call.
  if name == "Throw" && (1..=2).contains(&args.len()) {
    return Err(InterpreterError::ThrowValue(
      Box::new(args[0].clone()),
      args.get(1).map(|t| Box::new(t.clone())),
    ));
  }

  // Big numeric arrays (simulation grids) are combined elementwise in one
  // pass instead of threading the Listable head over every element. The
  // numbers outside the lists are combined first, as threading does.
  let folded_scalars = if name == "Plus"
    && args.len() >= 3
    && args.iter().any(|a| matches!(a, Expr::List(_)))
  {
    crate::evaluator::listable::fold_scalar_numbers(name, args)?
  } else {
    None
  };
  let args = folded_scalars.as_deref().unwrap_or(args);
  if let Some(op) = match name {
    "Plus" => Some((|a, b| a + b) as fn(f64, f64) -> f64),
    "Times" if args.len() == 2 => Some((|a, b| a * b) as fn(f64, f64) -> f64),
    _ => None,
  } && let Some(result) =
    crate::functions::math_ast::machine_tensor_call(args, op)
  {
    return Ok(result);
  }

  if let [arg @ Expr::List(_)] = args
    && let Some(op) = match name {
      "Sin" => Some(f64::sin as fn(f64) -> f64),
      "Cos" => Some(f64::cos as fn(f64) -> f64),
      "Tan" => Some(f64::tan as fn(f64) -> f64),
      _ => None,
    }
    && let Some(result) =
      crate::functions::math_ast::machine_tensor_map(arg, op)
  {
    return Ok(result);
  }
  // The same for the elementwise functions whose machine result is exact
  // or an integer (`Sign[R - qq]` over a 50x50 matrix, thousands of times).
  if let [arg @ Expr::List(_)] = args
    && let Some(result) =
      crate::evaluator::listable::machine_real_elementwise(name, arg)
  {
    return Ok(result);
  }

  if let Some(result) = numeric_array_list_operation(name, args) {
    return result;
  }
  if let Some(result) = numeric_array_plot(name, args) {
    return result;
  }

  // An elementary function of a power series is a power series.
  if let [sd @ Expr::FunctionCall { name: sd_head, .. }] = args
    && sd_head == "SeriesData"
    && let Some(series) =
      crate::functions::calculus_ast::function_of_series(name, sd)
  {
    return Ok(series);
  }

  // The complex coefficient of a product is one of its parts.
  if let Some(result) =
    crate::functions::expr_form::complex_factor_call(name, args)
  {
    return result;
  }

  // Matrix and list functions see the matrix a structured array stands for.
  if let Some(result) =
    crate::functions::list_helpers_ast::array_object_call(name, args)
  {
    return result;
  }
  if let Some(result) =
    crate::functions::linear_algebra_ast::structured_matrix_call(name, args)
  {
    return result;
  }

  // Legacy standard-distribution package functions whose modern built-in
  // equivalent lives under a different name. Woxi keeps every built-in in
  // one flat namespace (see `is_standard_distribution_context`), so a
  // qualified call to one of these is normalized to its modern name before
  // dispatch rather than reimplementing the legacy function separately.
  //
  // `Combinatorica\`` is different: it shadows bare names once loaded
  // (`Get["Combinatorica`"]`/`Needs["Combinatorica`"]` put it on
  // `$ContextPath`, which is what a bare name is read against — see
  // `register_standard_context_symbols`), the way it does in Mathematica
  // itself, rather than being renamed at read time. `Derangements` has no
  // built-in of its own to conflict with; `Permutations` does, but
  // Combinatorica only extends it to accept a bare integer `n` (meaning
  // `Range[n]`), so only that shape is redirected — a list argument keeps
  // using the built-in's identical (lexicographic) algorithm.
  // The `HierarchicalClustering`` package: its symbols are read under
  // their full names once the package is loaded.
  {
    let bare = name.strip_prefix("HierarchicalClustering`");
    match bare {
      Some("Agglomerate") => {
        return crate::functions::hierarchical_clustering::agglomerate_ast(
          args,
        );
      }
      Some("ClusterFlatten") => {
        return crate::functions::hierarchical_clustering::cluster_flatten_ast(
          args,
        );
      }
      Some("DendrogramPlot") => {
        return crate::functions::hierarchical_clustering::dendrogram_plot_ast(
          args,
        );
      }
      _ => {}
    }
  }
  // `GraphUtilities\`` is not autoloaded: until `Needs`/`Get` loads it, a
  // qualified call (`GraphUtilities\`VertexList[…]`) stays unevaluated, as
  // in wolframscript.
  if name.starts_with("GraphUtilities`") && !package_loaded("GraphUtilities`") {
    return Ok(unevaluated(name, args));
  }
  if name == "GraphUtilities`ExpressionTreePlot" && !args.is_empty() {
    return crate::functions::tree_form::expression_tree_plot_ast(args);
  }

  // `MultivariateStatistics`EllipsoidQuantile[dist, p]` is the smallest
  // ellipsoid holding probability p of a multinormal distribution: the
  // Mahalanobis ball of squared radius q = InverseCDF[ChiSquareDistribution[d],
  // p]. Written the way the package writes it: semi-axes Sqrt[q λ] along the
  // covariance's eigenvectors, `Ellipsoid[mean, radii, directions]` — or just
  // `Ellipsoid[mean, radii]` for an exact diagonal covariance.
  if name == "MultivariateStatistics`EllipsoidQuantile"
    && args.len() == 2
    && matches!(&args[0], Expr::FunctionCall { name: d, .. }
      if d == "MultinormalDistribution")
  {
    let eval = crate::evaluator::evaluate_expr_to_expr;
    let mean = eval(&call1("Mean", args[0].clone()))?;
    let q = eval(&call(
      "InverseCDF",
      vec![
        call1("ChiSquareDistribution", call1("Length", mean.clone())),
        args[1].clone(),
      ],
    ))?;
    let cov = eval(&call1("Covariance", args[0].clone()))?;
    // An approximate probability makes the whole ellipsoid approximate.
    let cov = if matches!(args[1], Expr::Real(_)) {
      eval(&call1("N", cov))?
    } else {
      cov
    };
    let radius =
      |variance: &Expr| call1("Sqrt", times(vec![q.clone(), variance.clone()]));
    let exact_diagonal = match &cov {
      Expr::List(rows) => rows.iter().enumerate().all(|(i, row)| {
        matches!(row, Expr::List(cells) if cells.iter().enumerate().all(
          |(j, c)| i == j || matches!(c, Expr::Integer(0))))
      }),
      _ => false,
    };
    if exact_diagonal && let Expr::List(rows) = &cov {
      let radii: Vec<Expr> = rows
        .iter()
        .enumerate()
        .filter_map(|(i, row)| match row {
          Expr::List(cells) => cells.get(i).map(radius),
          _ => None,
        })
        .collect();
      return eval(&call("Ellipsoid", vec![mean, Expr::List(radii.into())]));
    }
    let system = eval(&call1("Eigensystem", cov))?;
    if let Expr::List(parts) = &system
      && let [Expr::List(values), directions] = parts.as_slice()
    {
      let radii: Vec<Expr> = values.iter().map(radius).collect();
      return eval(&call(
        "Ellipsoid",
        vec![mean, Expr::List(radii.into()), directions.clone()],
      ));
    }
    return Ok(unevaluated(name, args));
  }

  // `GraphUtilities\`WeakComponents[g]`: the weakly connected components,
  // each in vertex-list order, ordered by their first vertex — of a rule
  // list, a `Graph` or a Combinatorica graph.
  if name == "GraphUtilities`WeakComponents" && args.len() == 1 {
    return weak_components(&args[0])
      .map(|r| r.unwrap_or_else(|| unevaluated(name, args)));
  }

  // `GraphUtilities\`GraphCoordinates[g]` / `GraphCoordinates3D[g]`, once
  // the package is loaded. The package reads the coordinates out of the
  // `VertexCoordinateRules` option of a `GraphPlot`, which today's
  // `GraphPlot` no longer sets — so in wolframscript every non-empty graph
  // comes back as the bare symbol `VertexCoordinateRules`, and an empty one
  // as `{}`.
  if let Some(short) = name.strip_prefix("GraphUtilities`")
    && matches!(short, "GraphCoordinates" | "GraphCoordinates3D")
    && args.len() == 1
    && package_loaded("GraphUtilities`")
  {
    let empty = match &args[0] {
      Expr::List(items) => items.is_empty(),
      g => evaluate_expr_to_expr(&call1("VertexCount", g.clone()))
        .is_ok_and(|c| matches!(c, Expr::Integer(0))),
    };
    if empty {
      return Ok(Expr::List(vec![].into()));
    }
    if matches!(&args[0], Expr::List(_))
      || matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Graph")
    {
      return Ok(id_expr("VertexCoordinateRules"));
    }
  }

  // `GraphUtilities\`` works on a graph given as a plain list of rules
  // (`{1 -> 2, 2 -> 3}`), whose items may also be labeled edges the way
  // `GraphPlot` takes them (`{1 -> 2, "label"}`), or on a `Graph`. Build
  // the equivalent `Graph` and delegate to the built-in graph functions
  // instead of reimplementing them.
  // While the package is loaded its `AdjacencyMatrix` shadows the
  // built-in, so the bare name reads a (labeled) rule list too.
  let shadowed = (name == "AdjacencyMatrix"
    && matches!(args.first(), Some(Expr::List(_)))
    && crate::context_path_contains("GraphUtilities`"))
  .then_some(name);
  if let Some(short) = name.strip_prefix("GraphUtilities`").or(shadowed)
    && matches!(
      short,
      "VertexList"
        | "AdjacencyMatrix"
        | "PageRanks"
        | "ClosenessCentrality"
        | "CommunityStructureAssignment"
        | "CommunityStructurePartition"
    )
    && args.len() == 1
    && let Some(graph) = graph_utilities_graph(&args[0])?
  {
    let vertices = crate::evaluator::evaluate_expr_to_expr(&call1(
      "VertexList",
      graph.clone(),
    ))?;
    return match short {
      "VertexList" => Ok(vertices),
      "AdjacencyMatrix" => crate::evaluator::evaluate_expr_to_expr(&call1(
        "AdjacencyMatrix",
        graph,
      )),
      // The communities of maximal modularity (`FindGraphCommunities`),
      // either as the vertex lists themselves or as each vertex's 1-based
      // community number, in `VertexList` order.
      "CommunityStructurePartition" | "CommunityStructureAssignment" => {
        let communities = crate::evaluator::evaluate_expr_to_expr(&call1(
          "FindGraphCommunities",
          graph,
        ))?;
        let Expr::List(groups) = &communities else {
          return Ok(unevaluated(name, args));
        };
        if short == "CommunityStructurePartition" {
          return Ok(communities);
        }
        let Expr::List(vs) = &vertices else {
          return Ok(unevaluated(name, args));
        };
        let number = |v: &Expr| {
          groups.iter().position(
            |g| matches!(g, Expr::List(members) if members.iter().any(|m| crate::functions::boolean_ast::same_q_pair(m, v))),
          )
        };
        match vs.iter().map(number).collect::<Option<Vec<_>>>() {
          Some(ks) => Ok(Expr::List(
            ks.into_iter()
              .map(|k| Expr::Integer(k as i128 + 1))
              .collect::<Vec<_>>()
              .into(),
          )),
          None => Ok(unevaluated(name, args)),
        }
      }
      // Not the built-in's (n - 1)/Σd: the package's closeness is the
      // reciprocal of the distance sum, and 0. for a vertex that cannot
      // reach every other one.
      "ClosenessCentrality" => {
        let distances = crate::evaluator::evaluate_expr_to_expr(&call1(
          "GraphDistanceMatrix",
          graph,
        ))?;
        let Expr::List(rows) = &distances else {
          return Ok(unevaluated(name, args));
        };
        let closeness = rows.iter().map(|row| {
          let Expr::List(ds) = row else {
            return None;
          };
          let mut total = 0.0;
          for d in ds {
            total += match d {
              Expr::Integer(n) => *n as f64,
              Expr::Real(r) => *r,
              _ => return Some(Expr::Real(0.0)),
            };
          }
          Some(Expr::Real(if total > 0.0 { 1.0 / total } else { 0.0 }))
        });
        match closeness.collect::<Option<Vec<_>>>() {
          Some(c) => Ok(Expr::List(c.into())),
          None => Ok(unevaluated(name, args)),
        }
      }
      _ => {
        let ranks = crate::evaluator::evaluate_expr_to_expr(&call1(
          "PageRankCentrality",
          graph,
        ))?;
        crate::evaluator::evaluate_expr_to_expr(&call(
          "Thread",
          vec![call("Rule", vec![vertices, ranks])],
        ))
      }
    };
  }

  // `LinearRegression`Regress` (also bare `Regress` once the package is on
  // `$ContextPath`) is the legacy spelling of a least-squares fit.
  if name == "LinearRegression`Regress"
    || (name == "Regress" && crate::context_path_contains("LinearRegression`"))
  {
    return crate::functions::linear_algebra_ast::regress_ast(args);
  }

  // `GraphUtilities`GraphPath[rules, a, b]` is the shortest path from `a` to
  // `b` in a graph given as a list of rules, i.e. `FindShortestPath`.
  if name == "GraphUtilities`GraphPath"
    && args.len() == 3
    && matches!(&args[0], Expr::List(_))
  {
    let graph = crate::evaluator::evaluate_expr_to_expr(&call1(
      "Graph",
      args[0].clone(),
    ))?;
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "FindShortestPath",
      vec![graph, args[1].clone(), args[2].clone()],
    ));
  }

  // `GraphUtilities\`HamiltonianCycles[g]` / `HamiltonianCycles[g, n | All]`:
  // up to n (default 1) Hamiltonian cycles of a rule list, `Graph`,
  // Combinatorica graph or adjacency matrix, each as a vertex sequence from
  // the first vertex.
  if name == "GraphUtilities`HamiltonianCycles" && (1..=2).contains(&args.len())
  {
    let limit = match args.get(1) {
      None => Some(1),
      Some(Expr::Identifier(a)) if a == "All" => None,
      Some(Expr::Integer(k)) if *k > 0 => Some(*k as usize),
      Some(_) => return Ok(unevaluated(name, args)),
    };
    return hamiltonian_cycles(&args[0], limit)
      .map(|r| r.unwrap_or_else(|| unevaluated(name, args)));
  }

  // Read only by the arms below that need them, so other calls skip the
  // `$ContextPath` lookups.
  let combinatorica_active = || crate::context_path_contains("Combinatorica`");
  let graph_utilities_active =
    || crate::context_path_contains("GraphUtilities`");
  let combinatorica_graph_first = matches!(
    args.first(),
    Some(Expr::FunctionCall { name: head, .. }) if head == "Combinatorica`Graph"
  );
  let original_name = name;
  let name = match name {
    // The legacy graph packages read a Combinatorica graph too.
    "GraphDistanceMatrix" if combinatorica_graph_first && args.len() == 1 => {
      "Combinatorica`GraphDistanceMatrix"
    }
    "GraphPath" | "GraphUtilities`GraphPath"
      if combinatorica_graph_first && args.len() == 3 =>
    {
      "Combinatorica`ShortestPath"
    }
    "GraphPath" if graph_utilities_active() => "GraphUtilities`GraphPath",
    "HamiltonianCycles" if graph_utilities_active() => {
      "GraphUtilities`HamiltonianCycles"
    }
    // Combinatorica's permutation inverse is the built-in one.
    "Combinatorica`InversePermutation" => "InversePermutation",
    "PieCharts`PieChart" => "PieChart",
    // The legacy `BarCharts`` package exports a `BarChart` of its own; with
    // the package on `$ContextPath` (ahead of `System``) that is the one a
    // bare `BarChart` names, as a printed `BarCharts`BarChart[…]` reads back.
    "BarChart" if crate::context_path_contains("BarCharts`") => {
      "BarCharts`BarChart"
    }
    "Derangements" if combinatorica_active() => "Combinatorica`Derangements",
    "NextPermutation" if combinatorica_active() => {
      "Combinatorica`NextPermutation"
    }
    // A Combinatorica graph printed with its package on the path reads back
    // as `Graph[{{{u, v}}, …}, {{{x, y}}, …}, …]`: edges given as lists, which
    // the built-in Graph never takes.
    "Graph"
      if combinatorica_active()
        && args.len() >= 2
        && matches!(&args[0], Expr::List(edges)
          if edges.iter().all(|e| matches!(e, Expr::List(_))))
        && matches!(&args[1], Expr::List(vs)
          if vs.iter().all(|v| matches!(v, Expr::List(_)))) =>
    {
      "Combinatorica`Graph"
    }
    "RandomKSubset" if combinatorica_active() => "Combinatorica`RandomKSubset",
    "RandomSubset" if combinatorica_active() => "Combinatorica`RandomSubset",
    "ToCycles" if combinatorica_active() => "Combinatorica`ToCycles",
    "FromCycles" if combinatorica_active() => "Combinatorica`FromCycles",
    "PermutationWithCycle" if combinatorica_active() => {
      "Combinatorica`PermutationWithCycle"
    }
    "Orbits" if combinatorica_active() => "Combinatorica`Orbits",
    "OrbitRepresentatives" if combinatorica_active() => {
      "Combinatorica`OrbitRepresentatives"
    }
    "Cofactor" if combinatorica_active() => "Combinatorica`Cofactor",
    "UnrankPermutation" if combinatorica_active() => {
      "Combinatorica`UnrankPermutation"
    }
    "StableMarriage" if combinatorica_active() => {
      "Combinatorica`StableMarriage"
    }
    "SymmetricGroup" if combinatorica_active() => {
      "Combinatorica`SymmetricGroup"
    }
    "AlternatingGroup" if combinatorica_active() => {
      "Combinatorica`AlternatingGroup"
    }
    "CyclicGroup" if combinatorica_active() => "Combinatorica`CyclicGroup",
    "DihedralGroup" if combinatorica_active() => "Combinatorica`DihedralGroup",
    "Backtrack" if combinatorica_active() => "Combinatorica`Backtrack",
    "Josephus" if combinatorica_active() => "Combinatorica`Josephus",
    "Tableaux" if combinatorica_active() => "Combinatorica`Tableaux",
    "NumberOfTableaux" if combinatorica_active() => {
      "Combinatorica`NumberOfTableaux"
    }
    "FromUnorderedPairs"
    | "FromOrderedPairs"
    | "ToAdjacencyLists"
    | "BreadthFirstTraversal"
      if combinatorica_active() =>
    {
      combinatorica_graph_name(name)
    }
    "RandomGraph"
      if combinatorica_active()
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(_)) =>
    {
      "Combinatorica`RandomGraph"
    }
    "ExactRandomGraph" if combinatorica_active() => {
      "Combinatorica`ExactRandomGraph"
    }
    // Combinatorica's graph constructors shadow the built-in ones of the
    // same name once the package is loaded. (Its `RandomTree` does not: in
    // Wolfram Language 14 a bare `RandomTree` is still the System symbol.
    // Only `Combinatorica`RandomTree` spelled out — after which the bare
    // name reads as the package's symbol — is the package's tree.)
    "CompleteGraph" | "EmptyGraph" | "GridGraph" | "InduceSubgraph"
    | "ListGraphs" | "CodeToLabeledTree" | "RadialEmbedding" | "ConnectedQ"
    | "BooleanAlgebra" | "Cycle"
      if combinatorica_active() =>
    {
      match name {
        "CompleteGraph" => "Combinatorica`CompleteGraph",
        "Cycle" => "Combinatorica`Cycle",
        "EmptyGraph" => "Combinatorica`EmptyGraph",
        "GridGraph" => "Combinatorica`GridGraph",
        "InduceSubgraph" => "Combinatorica`InduceSubgraph",
        "ListGraphs" => "Combinatorica`ListGraphs",
        "CodeToLabeledTree" => "Combinatorica`CodeToLabeledTree",
        "RadialEmbedding" => "Combinatorica`RadialEmbedding",
        "BooleanAlgebra" => "Combinatorica`BooleanAlgebra",
        _ => "Combinatorica`ConnectedQ",
      }
    }
    "KSubsets" if combinatorica_active() => "Combinatorica`KSubsets",
    "KSetPartitions" if combinatorica_active() => {
      "Combinatorica`KSetPartitions"
    }
    "ToAdjacencyMatrix" | "IncidenceMatrix" | "Edges" | "M"
      if combinatorica_active()
        && matches!(
          args.first(),
          Some(Expr::FunctionCall { name: head, .. })
            if head == "Combinatorica`Graph"
        ) =>
    {
      combinatorica_graph_name(name)
    }
    "V"
    | "ConnectedComponents"
    | "Neighborhood"
    | "IsomorphicQ"
    | "SpringEmbedding"
    | "DegreeSequence"
    | "ToUnorderedPairs"
    | "ShortestPath"
    | "ShowGraph"
    | "ShowLabeledGraph"
    | "SetGraphOptions"
    | "DeleteEdges"
    | "AddEdges"
    | "AllPairsShortestPath"
    | "Vertices"
      if combinatorica_active()
        && matches!(
          args.first(),
          Some(Expr::FunctionCall { name: head, .. })
            if head == "Combinatorica`Graph"
        ) =>
    {
      combinatorica_graph_name(name)
    }
    "RandomPermutation"
      if combinatorica_active()
        && args.len() == 1
        && (matches!(&args[0], Expr::Integer(n) if *n >= 0)
          || matches!(&args[0], Expr::List(_))) =>
    {
      "Combinatorica`RandomPermutation"
    }
    "Permutations"
      if combinatorica_active()
        && args.len() == 1
        && matches!(&args[0], Expr::Integer(n) if *n >= 0) =>
    {
      "Combinatorica`Permutations"
    }
    other => other,
  };

  // `PieCharts`PieChart` renamed its options relative to the modern
  // `PieChart` (`PieStyle` -> `ChartStyle`, `PieLabels` -> `ChartLabels`);
  // translate them alongside the head so old demonstrations still render.
  let normalized_pie_args;
  let args: &[Expr] = if original_name == "PieCharts`PieChart" {
    normalized_pie_args = normalize_piecharts_args(args);
    &normalized_pie_args
  } else {
    args
  };

  // Every graph query/analysis function below documents its first argument
  // as "a graph or a list of edges" (VertexList, EdgeList, the centrality
  // measures, connectivity predicates, …) — Wolfram accepts a bare edge
  // list anywhere a `Graph[...]` object is expected. Rather than teaching
  // each of these functions to parse a bare edge list itself, normalize it
  // once here through the same `Graph[edges] -> Graph[vertices, edges]`
  // canonicalization `Graph` itself already performs.
  const GRAPH_ARG_FUNCTIONS: &[&str] = &[
    "AcyclicGraphQ",
    "AdjacencyList",
    "AdjacencyMatrix",
    "BetweennessCentrality",
    "ChromaticPolynomial",
    "ClosenessCentrality",
    "ConnectedComponents",
    "ConnectedGraphComponents",
    "ConnectedGraphQ",
    "DegreeCentrality",
    "DirectedGraphQ",
    "EdgeAdd",
    "EccentricityCentrality",
    "EdgeBetweennessCentrality",
    "EdgeConnectivity",
    "EdgeContract",
    "EdgeCount",
    "EdgeDelete",
    "EdgeList",
    "EdgeQ",
    "EdgeRules",
    "EdgeTags",
    "EigenvectorCentrality",
    "EulerianGraphQ",
    "FindIndependentEdgeSet",
    "FindIndependentVertexSet",
    "FindMaximumFlow",
    "FindMinimumCostFlow",
    "FindSpanningTree",
    "GlobalClusteringCoefficient",
    "GraphComplement",
    "GraphDisjointUnion",
    "GraphDistance",
    "GraphDistanceMatrix",
    "GraphEmbedding",
    "GraphPower",
    "GraphReciprocity",
    "IncidenceList",
    "IncidenceMatrix",
    "IndexGraph",
    "KatzCentrality",
    "KirchhoffMatrix",
    "LocalClusteringCoefficient",
    "MeanClusteringCoefficient",
    "MeanDegreeConnectivity",
    "GraphHub",
    "MixedGraphQ",
    "MultigraphQ",
    "PageRankCentrality",
    "RadialityCentrality",
    "TopologicalSort",
    "TreeGraphQ",
    "TuttePolynomial",
    "UndirectedGraphQ",
    "VertexAdd",
    "VertexConnectivity",
    "VertexContract",
    "VertexCount",
    "VertexDegree",
    "VertexDelete",
    "VertexEccentricity",
    "VertexInDegree",
    "VertexIndex",
    "VertexList",
    "VertexOutDegree",
    "VertexQ",
    "VertexReplace",
    "WeaklyConnectedComponents",
    "WeaklyConnectedGraphQ",
    "WeightedAdjacencyMatrix",
    "WeightedGraphQ",
  ];
  // (An empty list is the null graph.)
  if let Some(Expr::List(_)) = args.first()
    && GRAPH_ARG_FUNCTIONS.contains(&name)
    && let Ok(canonical) =
      evaluate_function_call_ast("Graph", std::slice::from_ref(&args[0]))
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &canonical
    && gname == "Graph"
    && gargs.len() >= 2
  {
    let mut new_args = args.to_vec();
    new_args[0] = canonical;
    let result = crate::functions::graph::with_graph_as_given(args, || {
      evaluate_function_call_ast(name, &new_args)
    })?;
    // A result still headed by the same function name means it fell
    // through to its own "can't handle this" case rather than computing an
    // answer (e.g. `VertexInDegree[g, v]` for a `v` not in `g`). Echo back
    // the caller's original bare edge list there instead of leaking this
    // normalization's internal `Graph[...]` into the held result — Wolfram
    // never surfaces it either.
    if let Expr::FunctionCall { name: rname, .. } = &result
      && rname == name
    {
      return Ok(unevaluated(name, args));
    }
    return Ok(result);
  }

  // Propagate uncertainty through an elementary unary function applied to an
  // Around value: f[Around[a, δ]] = Around[f[a], |f'[a]|·δ].
  if let Some(result) = crate::functions::try_around_unary(name, args) {
    return result;
  }

  // A machine Real times a NESTED exact-times-constant product folds in
  // wolframscript's pre-flattening order (((outer * reals) * nested exact)
  // * constants), one ulp away from the flattened fold — decide before the
  // Flat attribute erases the nesting (differential fuzzer, seed
  // 4134943276941009607).
  if name == "Times"
    && let Some(result) =
      crate::functions::math_ast::nested_exact_const_machine_times(args)
  {
    return Ok(result);
  }

  // Apply Flat attribute: flatten nested calls of the same function
  let has_flat =
    is_builtin_flat(name) || crate::func_attrs_contains(name, Attributes::Flat);
  let args_after_flat;
  // Only copy the arguments when one of them actually splices in.
  let nested = |arg: &Expr| match arg {
    Expr::FunctionCall { name: inner, args } => {
      inner == name
        || (inner == "Unevaluated"
          && args.len() == 1
          && matches!(&args[0],
            Expr::FunctionCall { name: inner, .. } if inner == name))
    }
    _ => false,
  };
  let args = if has_flat && args.iter().any(nested) {
    let mut flat_args: Vec<Expr> = Vec::new();
    for arg in args {
      match arg {
        Expr::FunctionCall {
          name: inner_name,
          args: inner_args,
        } if inner_name == name => {
          flat_args.extend(inner_args.clone());
        }
        // `Unevaluated[f[a, b]]` inside a Flat `f[…]` flattens to
        // `Unevaluated[a], Unevaluated[b]` — each inner arg is rewrapped
        // so the hold context is preserved per spliced element.
        Expr::FunctionCall {
          name: u_name,
          args: u_args,
        } if u_name == "Unevaluated"
          && u_args.len() == 1
          && matches!(&u_args[0],
            Expr::FunctionCall { name: inner, .. } if inner == name) =>
        {
          if let Expr::FunctionCall {
            args: inner_args, ..
          } = &u_args[0]
          {
            for inner in inner_args {
              flat_args.push(call1("Unevaluated", inner.clone()));
            }
          }
        }
        _ => flat_args.push(arg.clone()),
      }
    }
    args_after_flat = flat_args;
    &args_after_flat[..]
  } else {
    args
  };

  // Thread Listable functions over list arguments. This runs after Flat, as
  // in the Wolfram Language: a nested unevaluated `{a} + {b, c}` must splice
  // into `{a} + {b, c} + {d, e, f}` rather than be broadcast as a scalar.
  let is_listable = is_builtin_listable(name)
    || crate::func_attrs_contains(name, Attributes::Listable);
  if name == "DigitCount"
    && (crate::functions::math_ast::digits::digit_count_base_too_large(args)
      || crate::functions::math_ast::digits::digit_count_bad_base(args)
      || crate::functions::math_ast::digits::digit_count_bad_digit(args)
      // A list of digits is one request, not threaded over.
      || (matches!(args.get(2), Some(Expr::List(_)))
        && args[..2].iter().any(|a| {
          !matches!(a, Expr::List(_))
            && !crate::functions::predicate_ast::is_numeric_q(a)
        })))
  {
    return Ok(unevaluated(name, args));
  }
  // A built-in that only threads by its own definitions (wolframscript
  // does not mark it Listable) is reported once when called with the wrong
  // number of arguments, not threaded: `NextPrime[{1, 2}, 3, 4]` stays as
  // it is.
  let wrong_count = crate::evaluator::attributes::wolfram_marks_listable(name)
    == Some(false)
    && !crate::func_attrs_contains(name, Attributes::Listable)
    && crate::evaluator::dispatch::arg_count::get_arg_count_range(name)
      .is_some_and(|(min, max)| args.len() < min || args.len() > max);
  if is_listable
    && !wrong_count
    && let Some(result) = thread_listable(name, args)?
  {
    return Ok(result);
  }

  if let Some(result) = move_into_conditional_expression(name, args) {
    return result;
  }

  // Apply Orderless attribute: sort arguments into canonical order.
  // Plus and Times are exempt: Wolfram's machine-precision fold is
  // input-order-sensitive (Plus[0.1, 0.7, 0.3] → 1.0999999999999999 but
  // Plus[0.1, 0.3, 0.7] → 1.1; Times[3, 1/7, 0.1, 0.2, 0.3] →
  // 0.002571428571428571 but Times[0.1, 0.2, 3, 1/7, 0.3] →
  // 0.0025714285714285717), so plus_ast/times_ast must see the original
  // argument order; both canonically sort their own symbolic output.
  let has_orderless = name != "Plus"
    && name != "Times"
    && (is_builtin_orderless(name)
      || crate::func_attrs_contains(name, Attributes::Orderless));
  let args_after_sort;
  let args = if has_orderless {
    args_after_sort = orderless_sorted(args);
    &args_after_sort[..]
  } else {
    args
  };

  // Handle structural conversions early
  match name {
    "Rule" if args.len() == 2 => {
      return Ok(rule_expr(args[0].clone(), args[1].clone()));
    }
    "PatternTest" if args.len() == 2 => return evaluate_pattern_test_ast(args),
    "Blank" => return evaluate_blank_ast(args),
    "BlankSequence" | "BlankNullSequence" if args.len() <= 1 => {
      return evaluate_blank_sequence_ast(name, args);
    }
    "Slot" if args.len() == 1 => {
      if let Expr::Integer(n) = &args[0]
        && *n >= 0
      {
        return Ok(Expr::Slot(*n as usize));
      }
    }
    "SlotSequence" if args.len() == 1 => {
      if let Expr::Integer(n) = &args[0]
        && *n >= 0
      {
        return Ok(Expr::SlotSequence(*n as usize));
      }
    }
    _ => {}
  }

  // MakeBoxes[head[args], form] consults user `Format[head[…], form]`
  // rules BEFORE user `MakeBoxes[head[…], fmt_]` patterns — Format
  // definitions take precedence over MakeBoxes downvalues for the same
  // head, matching wolframscript. When a Format rule applies, the
  // formatted result is fed back into MakeBoxes for recursive boxing.
  if name == "MakeBoxes"
    && (args.len() == 1 || args.len() == 2)
    && let Expr::FunctionCall { name: head, .. } = &args[0]
  {
    let target_form = if args.len() == 2 {
      if let Expr::Identifier(form) = &args[1] {
        Some(form.clone())
      } else {
        None
      }
    } else {
      None
    };
    let has_format_rule = crate::evaluator::assignment::FORMAT_VALUES
      .with(|m| m.borrow().contains_key(head));
    if has_format_rule {
      let mut format_args = vec![args[0].clone()];
      if let Some(form) = &target_form {
        format_args.push(Expr::Identifier(form.clone()));
      }
      let format_call = call("Format", format_args);
      if let Ok(formatted) = evaluate_expr_to_expr(&format_call) {
        // The Format dispatcher returns `args[0].clone()` (or
        // `Format[args[0], …]` unevaluated) when no user rule matches.
        // Detect both shapes so we only recurse when Format actually
        // substituted something different.
        let is_format_wrapper = matches!(
          &formatted,
          Expr::FunctionCall { name: fname, args: fargs }
            if fname == "Format"
              && (fargs.len() == 1 || fargs.len() == 2)
              && crate::evaluator::pattern_matching::expr_equal(&fargs[0], &args[0])
        );
        let unchanged = is_format_wrapper
          || crate::evaluator::pattern_matching::expr_equal(
            &formatted, &args[0],
          );
        if !unchanged {
          // Box the formatted result through the standard MakeBoxes path.
          let mut new_args = vec![formatted];
          if let Some(form) = target_form {
            new_args.push(Expr::Identifier(form));
          }
          return evaluate_function_call_ast_inner("MakeBoxes", &new_args);
        }
      }
    }
  }

  // Fast path: memoized literal-argument value (`f[x_] := f[x] = …`). These
  // are stored in MEMO_VALUES keyed by the joined argument string instead of
  // as FUNC_DEFS overloads, so lookup is O(1) rather than a linear scan over
  // every accumulated value. Checked before pattern overloads so memoized
  // base cases take priority, matching the literal-before-pattern ordering.
  if let Some(v) = crate::MEMO_VALUES.with(|m| {
    let map = m.borrow();
    let cache = map.get(name)?;
    if cache.is_empty() {
      return None;
    }
    cache
      .get(&crate::memo_key(cache, args))
      .map(|(_, v)| v.clone())
  }) {
    // The stored value is evaluated like any rule's right-hand side: it
    // may mention symbols that have values by now (`f[1] = g + 1; g = 5;
    // f[1]` is 6). Numbers, strings and lists of them are their own value.
    return if crate::evaluator::core_eval::is_evaluated_data(&v) {
      Ok(v)
    } else {
      evaluate_expr_to_expr(&v)
    };
  }

  // Check for user-defined functions (before built-in dispatch, so user
  // overrides take precedence — matching Wolfram Language semantics)
  // Clone overloads to avoid holding the borrow across evaluate calls.
  //
  // HoldAllComplete suppresses UpValues lookup (matching Wolfram). Woxi
  // stores upvalues in FUNC_DEFS too (their params start with `_up`), so
  // when the head carries HoldAllComplete we drop those entries before
  // dispatch — DownValues for the same head are still tried as usual.
  // `h /: MakeBoxes[h[x_], form_] := …` is a format value of `h`, no up value.
  let head_has_hold_all_complete = name != "MakeBoxes"
    && (crate::func_attrs_contains(name, Attributes::HoldAllComplete)
      || get_builtin_attributes(name).contains(Attributes::HoldAllComplete));
  // A head can carry thousands of literal rules (the `Subscript[a, b] = …`
  // definitions a notebook saved with its Manipulate). Matching against them
  // all on every call made each further definition and each use quadratic,
  // so the literal rules these arguments cannot match are left out.
  // An Orderless head matches its arguments in any order and an
  // `Unevaluated` wrapper is seen through, so those calls keep every rule.
  let skip_mismatched_literals = !has_orderless
    && !matches!(name, "Plus" | "Times")
    && !args.iter().any(|a| {
      matches!(a, Expr::FunctionCall { name, args: ua }
        if name == "Unevaluated" && ua.len() == 1)
    });
  let mut kept_overloads: Option<Vec<usize>> = None;
  let overloads = user_overloads(name).map(|defs| {
    let defs = if skip_mismatched_literals {
      let kept: Vec<usize> = (0..defs.len())
        .filter(|&i| {
          let (params, conditions, _, _, blank_types, _) = defs[i].parts();
          !(params.len() == args.len()
            && blank_types.iter().all(|&bt| bt < 2)
            && literal_slot_mismatch(conditions, args))
        })
        .collect();
      if kept.len() == defs.len() {
        defs
      } else {
        let copy =
          std::rc::Rc::new(kept.iter().map(|&i| defs[i].clone()).collect());
        kept_overloads = Some(kept);
        copy
      }
    } else {
      defs
    };
    if head_has_hold_all_complete {
      std::rc::Rc::new(
        defs
          .iter()
          .filter(|rule| !rule.0.iter().any(|p| p.starts_with("_up")))
          .cloned()
          .collect::<Vec<_>>(),
      )
    } else {
      defs
    }
  });
  // The inline options are stored per rule, in the order of the rules.
  let inline_opts_overloads = crate::FUNC_OPTS_INLINE.with(|m| {
    let map = m.borrow();
    match (map.get(name), &kept_overloads) {
      (Some(all), Some(kept)) => Some(
        kept
          .iter()
          .map(|&i| all.get(i).cloned().flatten())
          .collect(),
      ),
      (all, _) => all.cloned(),
    }
  });

  // For user-defined-function matching only: strip top-level
  // `Unevaluated[expr]` wrappers from args. The wrapper holds its argument
  // from outer evaluation but is transparent to pattern matching and
  // binding. Wolfram: `f[Unevaluated[1+2]]` with rule `f[x_]:=List[x]`
  // binds x to `1+2` (held). If no rule matches, the wrapper is preserved
  // in the fall-through output, so we keep the original `args` and use a
  // separate `stripped_args` only inside the overload-matching block.
  let has_unevaluated = args.iter().any(|a| {
    matches!(a, Expr::FunctionCall { name, args: ua }
      if name == "Unevaluated" && ua.len() == 1)
  });
  let stripped_args_owned: Vec<Expr> = if has_unevaluated {
    args
      .iter()
      .map(|a| match a {
        Expr::FunctionCall { name, args: ua }
          if name == "Unevaluated" && ua.len() == 1 =>
        {
          ua[0].clone()
        }
        _ => a.clone(),
      })
      .collect()
  } else {
    Vec::new()
  };
  let match_args: &[Expr] = if has_unevaluated {
    &stripped_args_owned[..]
  } else {
    args
  };

  if let Some(overloads) = overloads {
    // User rules see every order of an Orderless head's arguments, Plus
    // and Times included (only their numeric fold is order-sensitive).
    let try_orders = has_orderless || matches!(name, "Plus" | "Times");
    if let Some(value) = apply_user_overloads(
      name,
      match_args,
      &overloads,
      inline_opts_overloads.as_ref(),
      try_orders,
    )? {
      return Ok(value);
    }
    // A Flat and Orderless head applies a rule to any of its arguments
    // the rule's own arity covers: `g[a_] + g[b_] := …` combines two of
    // the terms of `g[1] + g[2] + g[3]` and leaves the rest.
    if let Some(value) = apply_user_overloads_to_subsets(
      name,
      match_args,
      &overloads,
      inline_opts_overloads.as_ref(),
    )? {
      return Ok(value);
    }
  }

  // No user rule applied and no built-in can: the call stays as written.
  if !crate::evaluator::may_have_builtin_dispatch(name) {
    return Ok(unknown_call(name, args));
  }

  // A numeric function of Indeterminate is Indeterminate, whatever the
  // other arguments and however many there are (`Gamma[Indeterminate]`,
  // `Quotient[1, Indeterminate]`, `Sin[x, Indeterminate]`).
  if args
    .iter()
    .any(|a| matches!(a, Expr::Identifier(s) | Expr::Constant(s) if s == "Indeterminate"))
    && crate::evaluator::attributes::get_builtin_attributes(name)
      .contains(crate::evaluator::attributes::Attributes::NumericFunction)
  {
    return Ok(Expr::Identifier("Indeterminate".to_string()));
  }
  // So is one of Undefined undefined.
  if args.iter().any(crate::functions::math_ast::is_undefined)
    && (matches!(name, "Boole" | "HeavisideTheta" | "GCD")
      || crate::evaluator::attributes::get_builtin_attributes(name)
        .contains(crate::evaluator::attributes::Attributes::NumericFunction))
  {
    return Ok(id_expr("Undefined"));
  }

  if !args.is_empty()
    && let Some(result) = call_with_graphs(name, args)
  {
    return result;
  }
  // A few graph functions check their graph before their argument count;
  // a symbol there waits silently.
  if GRAPH_BEFORE_COUNT.contains(&name) {
    if matches!(args.first(), Some(Expr::Identifier(n) | Expr::Constant(n)) if n != "I")
      && !SYMBOL_GRAPH_MESSAGE_FUNCTIONS.contains(&name)
    {
      return Ok(unevaluated(name, args));
    }
    if let Some(unevaluated) = graph_argument_message(name, args) {
      return Ok(unevaluated);
    }
  }
  // The values a few functions take without arguments: the empty product
  // (`UnitStep[]`, `TensorProduct[]`), the gcd of nothing, no upvalues, the
  // default wavelet.
  if args.is_empty() {
    match name {
      "UnitStep" | "HeavisideTheta" | "TensorProduct" => {
        return Ok(Expr::Integer(1));
      }
      "ExtendedGCD" => {
        return Ok(Expr::List(
          vec![Expr::Integer(0), Expr::List(vec![].into())].into(),
        ));
      }
      "UpValues" => return Ok(Expr::List(vec![].into())),
      _ => {}
    }
  }
  if let Some(filled) = arg_count::distribution_defaults(name, args) {
    return evaluate_function_call_ast(name, &filled);
  }
  // A wavelet given fewer parameters than it has takes the defaults of the
  // rest (`SymletWavelet[]` is `SymletWavelet[4]`); more are a count error.
  if let Some(defaults) = arg_count::wavelet_defaults(name)
    && args.len() < defaults.len()
  {
    let mut filled = args.to_vec();
    filled.extend(defaults[args.len()..].iter().cloned());
    return Ok(Expr::FunctionCall {
      name: name.to_string(),
      args: filled.into(),
    });
  }
  // A lone argument of RegionConvert that is no region is reported as
  // such before the count (a region or a symbol is a count error).
  // (A pattern stays silently.)
  if name == "RegionConvert"
    && let [region] = args
    && crate::evaluator::pattern_matching::contains_pattern(region)
  {
    return Ok(unevaluated(name, args));
  }
  if name == "RegionConvert"
    && let [region] = args
    && !matches!(region, Expr::Identifier(_))
    && !matches!(
      crate::evaluator::evaluate_expr_to_expr(&call1("RegionQ", region.clone())),
      Ok(Expr::Identifier(ref t)) if t == "True"
    )
  {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text("RegionConvert::reg: ".to_string()),
      crate::syntax::MessagePiece::Expr(region),
      crate::syntax::MessagePiece::Text(
        " is not a correctly specified region.".to_string(),
      ),
    ]));
    return Ok(unevaluated(name, args));
  }
  // The symbol of a definition query is checked before its count.
  if let Some(result) = arg_count::check_symbol_argument(name, args) {
    return result;
  }
  if name == "Quantile"
    && let [distribution @ Expr::FunctionCall { .. }] = args
  {
    let form =
      crate::functions::math_ast::distributions::distribution_operator_ast(
        name,
        distribution,
      )?;
    if !matches!(&form, Expr::FunctionCall { name, .. } if name == "Quantile") {
      return Ok(form);
    }
  }
  // Check argument count for known built-in functions
  if let Some(result) = arg_count::check_arg_count(name, args) {
    return result;
  }
  // A held head that only holds to check its count evaluates its arguments
  // now, a lone variable of a proper condition becoming a list of one
  // (`ImplicitRegion[c, x]` is `ImplicitRegion[c, {x}]`).
  let evaluated_args;
  let args: &[Expr] = if name == "ImplicitRegion" {
    let mut evaluated = args
      .iter()
      .map(crate::evaluator::evaluate_expr_to_expr)
      .collect::<Result<Vec<_>, _>>()?;
    if let [cond, vars] = evaluated.as_mut_slice()
      && matches!(vars, Expr::Identifier(_))
      && super::polynomial_functions::is_valid_constraint(cond)
    {
      *vars = Expr::List(vec![vars.clone()].into());
    }
    evaluated_args = evaluated;
    &evaluated_args
  } else {
    args
  };
  if let Some(result) =
    super::unknown_options::check_unknown_options(name, args)
  {
    return result;
  }
  if let Some(result) = arg_count::check_machine_int_args(name, args) {
    return result;
  }
  if !GRAPH_BEFORE_COUNT.contains(&name)
    && let Some(unevaluated) = graph_argument_message(name, args)
  {
    return Ok(unevaluated);
  }
  // The measures map over a list of regions; one element that is no region
  // makes the whole list none.
  if let (
    "Area" | "Volume" | "Perimeter" | "ArcLength" | "RegionMeasure"
    | "RegionDimension",
    [Expr::List(regions)],
  ) = (name, args)
    && (regions.is_empty()
      || !regions.iter().all(|r| matches!(r, Expr::List(_))))
  {
    crate::push_quiet();
    let measures: Result<Vec<Expr>, InterpreterError> = regions
      .iter()
      .map(|r| evaluate_function_call_ast(name, std::slice::from_ref(r)))
      .collect();
    crate::pop_quiet();
    let measures = measures?;
    if measures.iter().all(
      |m| !matches!(m, Expr::FunctionCall { name: head, .. } if head == name),
    ) {
      return Ok(Expr::List(measures.into()));
    }
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::reg: "),
      &args[0],
      " is not a correctly specified region.",
    ));
    return Ok(unevaluated(name, args));
  }
  // The moments of data or a distribution: an atom is neither, and the
  // order of a vector's moment is a single number or variable.
  if let (
    "Moment" | "CentralMoment" | "Cumulant" | "FactorialMoment",
    [subject, order],
  ) = (name, args)
  {
    // A sum of symbols or an undefined call is no data either.
    let undefined = match subject {
      Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => true,
      Expr::FunctionCall { name: head, .. } => {
        matches!(head.as_str(), "Plus" | "Times" | "Power")
          || !crate::evaluator::functions::is_builtin_symbol(head)
          || crate::evaluator::attributes::get_builtin_attributes(head)
            .contains(crate::evaluator::attributes::Attributes::NumericFunction)
      }
      // A list of numbers next to lists is neither a vector nor a matrix.
      Expr::List(items) => {
        items.iter().any(|i| matches!(i, Expr::List(_)))
          && items.iter().any(|i| !matches!(i, Expr::List(_)))
      }
      _ => false,
    } || matches!(subject, Expr::FunctionCall { name: head, args: inner }
      if inner.len() == 1 && head.ends_with("By")
        && crate::evaluator::functions::is_builtin_symbol(head));
    if undefined
      || crate::functions::list_helpers_ast::sorting::is_atomic_arg(subject)
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::arg1: The first argument "),
        subject,
        " is expected to be a vector, a matrix or a distribution.",
      ));
      return Ok(unevaluated(name, args));
    }
    if matches!(subject, Expr::List(items)
      if !items.is_empty() && items.iter().all(|i| !matches!(i, Expr::List(_))))
      && matches!(order, Expr::List(_))
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::vectarg2: The second argument "),
        order,
        " must be a single number or variable when the first argument is a \
         vector.",
      ));
      return Ok(unevaluated(name, args));
    }
  }
  if let Some(message) = argument_shape_message(name, args)
    .or_else(|| argument_messages::argument_message(name, args))
    .map(|message| {
      // (`SolveValues` asks `Solve`, and reports under its own name.)
      let head = crate::functions::polynomial_ast::solve::solver_head();
      // (The message may start with a line of exponents.)
      if name == "Solve" && head != "Solve" {
        let shift = " ".repeat(head.len() - "Solve".len());
        let lines: Vec<String> = message
          .lines()
          .map(|line| match line.strip_prefix("Solve::") {
            Some(rest) => format!("{head}::{rest}"),
            None if line.starts_with(' ') => format!("{shift}{line}"),
            None => line.to_string(),
          })
          .collect();
        lines.join("\n")
      } else {
        message
      }
    })
  {
    crate::emit_message(&message);
    return Ok(unevaluated(name, args));
  }
  // A repetition with an invalid count is reported and matches nothing.
  if matches!(
    name,
    "MatchQ"
      | "FreeQ"
      | "MemberQ"
      | "Count"
      | "Cases"
      | "DeleteCases"
      | "Position"
      | "FirstCase"
      | "FirstPosition"
      | "Replace"
  ) && let Some(pattern) = args.get(1)
  {
    crate::evaluator::pattern_matching::report_invalid_repetition(pattern);
  }
  if let Some(value) = degenerate_region_measure(name, args) {
    return Ok(value);
  }
  if let Some(region) = non_region_argument(name, args) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::reg: "),
      region,
      " is not a correctly specified region.",
    ));
    return Ok(unevaluated(name, args));
  }
  if let Some(result) = composite_variables::call_with_symbols(name, args) {
    return result;
  }
  if let Some(result) = arg_count::check_atomic_subject(name, args) {
    return result;
  }
  if let Some(result) = arg_count::check_argument_kind(name, args) {
    return result;
  }

  if let Some(result) = arg_count::list_function_on_call_form(name, args) {
    return result;
  }
  if arg_count::stays_unevaluated_past_machine_ints(name, args) {
    return Ok(Expr::FunctionCall {
      name: name.to_string(),
      args: args.to_vec().into(),
    });
  }

  // Of an option given more than once the first counts.
  if matches!(
    name,
    "Factor"
      | "FactorList"
      | "FactorSquareFree"
      | "FactorSquareFreeList"
      | "FactorTerms"
      | "Expand"
      | "ExpandAll"
      | "Together"
      | "Cancel"
      | "Apart"
      | "PolynomialGCD"
      | "PolynomialLCM"
      | "Resultant"
      | "Discriminant"
  ) && let Some(once) = with_options_once(args)
  {
    return evaluate_function_call_ast(name, &once);
  }

  // `All` as a level specification means every level, `{0, Infinity}`.
  // Rewriting it once here saves each head parsing it, and each head
  // below already understands `{0, Infinity}`. Only heads whose argument
  // at that position really is a level belong in this list: `Flatten`
  // rejects `All` outright, and `MapAt` reads it as a position.
  let level_position = match name {
    "Map" | "Apply" | "Scan" | "MapIndexed" | "Cases" | "ParallelCases"
    | "Count" | "Position" | "Replace" | "FreeQ" | "MemberQ"
    | "DeleteCases" | "TreeCases" | "TreeCount" | "TreePosition" => Some(2),
    "Level" | "Total" => Some(1),
    "FirstCase" | "FirstPosition" => Some(3),
    _ => None,
  };
  if let Some(position) = level_position
    && args.len() == position + 1
    && matches!(&args[position], Expr::Identifier(s) | Expr::Constant(s) if s == "All")
  {
    let mut rewritten = args.to_vec();
    rewritten[position] =
      Expr::List(vec![Expr::Integer(0), id_expr("Infinity")].into());
    return evaluate_function_call_ast(name, &rewritten);
  }
  // `{}` there is an empty list of options (except in Level), and so is a
  // list of such: the default level applies, `Map[f, {1}, {}]` is
  // `Map[f, {1}]`.
  let empty_is_level = matches!(name, "Level" | "FirstCase" | "FirstPosition");
  if let Some(position) = level_position
    && !empty_is_level
    && args.get(position).is_some_and(is_nested_empty_list)
  {
    let mut rest = args.to_vec();
    rest.remove(position);
    return evaluate_function_call_ast(name, &rest);
  }
  // Any other level specification must be `n`, `{n}` or `{m, n}` (an
  // option such as `Heads -> True`, or a list of options, may stand in its
  // place).
  // (The name of an option is a symbol or a string, so `1 -> 2` is none.)
  let is_option = |e: &Expr| {
    arg_count::is_option_arg(e)
      && !matches!(
        crate::functions::expr_form::rule_parts(e),
        Some((
          Expr::Integer(_) | Expr::Real(_) | Expr::FunctionCall { .. },
          ..
        ))
      )
  };
  // `Heads -> True` changes nothing about the default level.
  if name == "Apply"
    && let [f, e, option] = args
    && let Some((Expr::Identifier(o), ..)) =
      crate::functions::expr_form::rule_parts(option)
    && o == "Heads"
  {
    return evaluate_function_call_ast(name, &[f.clone(), e.clone()]);
  }
  // FirstCase and FirstPosition hold their arguments; their level is
  // checked as it evaluates.
  let evaluated_level = match level_position.and_then(|p| args.get(p)) {
    Some(spec) if matches!(name, "FirstCase" | "FirstPosition") => {
      Some(evaluate_expr_to_expr(spec)?)
    }
    Some(spec) => Some(spec.clone()),
    None => None,
  };
  // A surplus argument after the level is a malformed option, reported
  // first.
  if let Some(spec) = evaluated_level.as_ref()
    && level_position
      .is_none_or(|p| args.iter().skip(p + 1).all(&is_option))
    && !is_option(spec)
    // `{}` is an empty list of options everywhere but in Level.
    && !matches!(spec, Expr::List(items) if items.iter().all(is_option)
      && (!empty_is_level || !items.is_empty()))
    && !crate::functions::list_helpers_ast::is_level_spec(spec)
  {
    // ParallelCases has nothing to parallelize and leaves it to Cases.
    if name == "ParallelCases" {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ParallelCases::nopar1: ",
        &crate::helpers::unevaluated("Cases", args),
        " cannot be parallelized; proceeding with sequential evaluation.",
      ));
      return evaluate_function_call_ast("Cases", args);
    }
    // (What is no tree has no levels to ask for.)
    if matches!(name, "TreeCases" | "TreeCount" | "TreePosition")
      && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Tree")
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::tree: Tree expected at position 1 in "),
        &unevaluated(name, args),
        ".",
      ));
      return Ok(unevaluated(name, args));
    }
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "{name}::level: Level specification "
      )),
      crate::syntax::MessagePiece::Expr(spec),
      crate::syntax::MessagePiece::Text(
        " is not of the form n, {n} or {m, n}.".to_string(),
      ),
    ]));
    return Ok(crate::helpers::unevaluated(name, args));
  }

  if matches!(name, "Table" | "ParallelTable" | "Do" | "ParallelDo")
    && let Some((rewritten, renamed)) =
      crate::evaluator::rename_compound_iterators(args)
  {
    // The message shows the iterator as it was written.
    if name == "Table" {
      use crate::functions::list_helpers_ast as lh;
      let iterators =
        crate::quietly(|| lh::table_evaluate_iterators(&args[1..]));
      if let Some((message, 0)) = lh::table_iterator_failure(name, &iterators)
        && message.contains("::iterb: ")
      {
        crate::emit_message(&message);
        return Ok(crate::helpers::unevaluated(name, args));
      }
    }
    return crate::evaluator::evaluate_with_compound_iterators(
      &renamed,
      || evaluate_function_call_ast(name, &rewritten),
    );
  }

  // Functions of a number out of range.
  if let [
    Expr::FunctionCall {
      name: range,
      args: none,
    },
  ] = args
    && none.is_empty()
    && matches!(range.as_str(), "Overflow" | "Underflow")
  {
    let large = range == "Overflow";
    let value = match name {
      "Abs" | "Re" | "Log" => Some(args[0].clone()),
      "Conjugate" | "Exp" | "Sqrt" | "Floor" | "Round" | "Gamma" if large => {
        Some(args[0].clone())
      }
      "Sin" if !large => Some(args[0].clone()),
      "Cos" | "Exp" if !large => {
        Some(call("Plus", vec![Expr::Integer(1), args[0].clone()]))
      }
      "Arg" | "Im" if large => Some(Expr::Integer(0)),
      "Sign" if large => Some(Expr::Integer(1)),
      "Sin" | "Cos" | "ArcTan" | "Tanh" => Some(id_expr("Indeterminate")),
      _ => None,
    };
    if let Some(value) = value {
      return Ok(value);
    }
  }

  if let Some(over_base) = with_domain_of_one_sign(name, args) {
    return evaluate_function_call_ast(name, &over_base);
  }

  // A function curried for no arguments is called at once.
  if let ("Curry" | "CurryApplied", [f, arity]) = (name, args)
    && (matches!(arity, Expr::Integer(0))
      || matches!(arity, Expr::List(items) if items.is_empty()))
  {
    return evaluate_expr_to_expr(&match f {
      Expr::Identifier(head) => call(head, Vec::new()),
      head => Expr::CurriedCall {
        func: Box::new(head.clone()),
        args: Vec::new(),
      },
    });
  }

  // The properties of a distribution with an invalid parameter stay
  // unevaluated under its message.
  if matches!(
    name,
    "PDF"
      | "CDF"
      | "SurvivalFunction"
      | "HazardFunction"
      | "InverseCDF"
      | "InverseSurvivalFunction"
      | "Quantile"
      | "Quartiles"
      | "InterquartileRange"
      | "QuartileSkewness"
      | "QuartileDeviation"
      | "Mean"
      | "Median"
      | "Variance"
      | "Covariance"
      | "StandardDeviation"
      | "Skewness"
      | "Kurtosis"
      | "Moment"
      | "CentralMoment"
      | "FactorialMoment"
      | "Cumulant"
      | "CharacteristicFunction"
      | "MomentGeneratingFunction"
      | "CentralMomentGeneratingFunction"
      | "CumulantGeneratingFunction"
      | "FactorialMomentGeneratingFunction"
      | "DistributionDomain"
      | "Likelihood"
      | "LogLikelihood"
  ) && let Some(dist @ Expr::FunctionCall { .. }) = args.first()
  {
    let quiet = matches!(
      name,
      "CentralMomentGeneratingFunction" | "FactorialMomentGeneratingFunction"
    ) || matches!(name, "PDF" | "CDF")
      && matches!(dist, Expr::FunctionCall { name, .. }
        if name == "ProductDistribution");
    let reject =
      crate::functions::math_ast::distribution_parameters::reject_bad_distribution_params;
    let rejected = if quiet {
      crate::quietly(|| reject(dist))
    } else {
      reject(dist)
    };
    if rejected {
      return Ok(crate::helpers::unevaluated(name, args));
    }
    // `UniformDistribution[{1, 2, 3}]` has no range.
    if let Expr::FunctionCall {
      name: family,
      args: parameters,
    } = dist
      && family == "UniformDistribution"
      && let [Expr::List(range)] = &parameters[..]
      && range.len() != 2
      && !range.iter().all(|r| matches!(r, Expr::List(_)))
    {
      return Ok(crate::helpers::unevaluated(name, args));
    }
    if let Some(value) =
      crate::evaluator::dispatch::math_functions::machine_zero(name, args)
    {
      return Ok(value);
    }
    if let Some(value) =
      crate::functions::math_ast::distribution_forms::tabulated(name, args)
    {
      return Ok(value);
    }
  }

  // Several statistics functions operate on an association's values: replace
  // an association first argument with its list of values, like wolframscript.
  // (Mean/Total/Max/Min already handle associations in their own routines.)
  if matches!(
    name,
    "Median"
      | "MinMax"
      | "Variance"
      | "StandardDeviation"
      | "Quantile"
      | "GeometricMean"
      | "HarmonicMean"
      | "RootMeanSquare"
      | "Kurtosis"
      | "Skewness"
      | "Quartiles"
      | "InterquartileRange"
      | "TrimmedMean"
      | "WinsorizedMean"
      | "TrimmedVariance"
      | "WinsorizedVariance"
      | "CentralMoment"
  ) && let Some(Expr::Association(pairs)) = args.first()
  {
    let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
    let mut new_args = args.to_vec();
    new_args[0] = Expr::List(values.into());
    return evaluate_function_call_ast(name, &new_args);
  }

  // Unary numeric functions thread through a Quantity's magnitude (keeping the
  // unit), matching wolframscript: Abs[Quantity[-5, m]] = Quantity[5, m], while
  // Sign reduces to the bare sign of the magnitude.
  if args.len() == 1
    && matches!(
      name,
      "Abs"
        | "Floor"
        | "Ceiling"
        | "Round"
        | "IntegerPart"
        | "FractionalPart"
        | "Re"
        | "Im"
        | "Conjugate"
        | "Sign"
        | "Positive"
        | "Negative"
        | "NonNegative"
        | "NonPositive"
    )
    && let Some(result) =
      crate::functions::quantity_ast::try_quantity_unary(name, &args[0])
  {
    return result;
  }

  // Dispatch through built-in submodules (after user-defined functions)
  if let Some(result) = structural::dispatch_structural(name, args) {
    return result;
  }
  if let Some(result) = attributes::dispatch_attributes(name, args) {
    return result;
  }
  if let Some(result) =
    evaluation_control::dispatch_evaluation_control(name, args)
  {
    return result;
  }
  if let Some(result) =
    timeseries_functions::dispatch_timeseries_functions(name, args)
  {
    return result;
  }
  // A Dataset behaves as the data it wraps, so the list and statistics heads
  // see that data rather than the `Dataset[data, type, metadata]` structure.
  // Checked before the list handlers, which would otherwise index the
  // structure itself.
  if args.iter().any(crate::functions::dataset_ast::is_dataset)
    && crate::functions::dataset_ast::dataset_passthrough_head(name)
  {
    return crate::functions::dataset_ast::dataset_passthrough(name, args);
  }
  if let Some(result) = audio_functions::dispatch_audio_functions(name, args) {
    return result;
  }
  if let Some(result) =
    wavelet_functions::dispatch_wavelet_functions(name, args)
  {
    return result;
  }
  if let Some(result) = list_operations::dispatch_list_operations(name, args) {
    return result;
  }
  if let Some(result) = string_functions::dispatch_string_functions(name, args)
  {
    // A pattern the regex engine cannot compile must not take the whole
    // evaluation down with it: report it and leave the call as written, the
    // way wolframscript answers an unusable regular expression.
    if let Err(InterpreterError::EvaluationError(message)) = &result
      && let Some(reason) = message.strip_prefix("Invalid regular expression: ")
    {
      crate::emit_message(&format!(
        "RegularExpression::badregex: The regular expression in {} could not \
         be compiled: {}",
        name,
        // The engine's message spans several lines of parse art; its last
        // line names the reason.
        reason
          .lines()
          .map(str::trim)
          .rfind(|l| !l.is_empty())
          .unwrap_or(reason)
          .trim_start_matches("error: ")
      ));
      return Ok(unevaluated(name, args));
    }
    return result;
  }
  if let Some(result) = image_functions::dispatch_image_functions(name, args) {
    return result;
  }
  // Sockets come before the stream functions: `Close`, `ReadString`,
  // `ReadLine`, `Read` and `BinaryReadList` all take a `SocketObject` as
  // readily as an `InputStream`, and only the socket dispatch can tell.
  if let Some(result) =
    crate::functions::socket_ast::dispatch_socket_functions(name, args)
  {
    return result;
  }
  if let Some(result) = io_functions::dispatch_io_functions(name, args) {
    return result;
  }
  if let Some(result) =
    datetime_functions::dispatch_datetime_functions(name, args)
  {
    return result;
  }
  if let Some(result) = plotting::dispatch_plotting(name, args) {
    let result = plotting::non_numeric_limit_is_plln(name, args, result);
    let result = plotting::empty_plot_for_nothing_to_draw(name, args, result);
    // Shown in a list or a `Grid` later, the picture is drawn again at the
    // container's size; remember how it was made.
    if let Ok(plot) = &result {
      crate::functions::container_layout::remember_plot_call(name, args, plot);
    }
    return result;
  }
  if let Some(result) =
    predicate_functions::dispatch_predicate_functions(name, args)
  {
    return result;
  }
  if let Some(result) = music_functions::dispatch_music_functions(name, args) {
    return result;
  }
  if let Some(result) =
    association_functions::dispatch_association_functions(name, args)
  {
    return result;
  }
  if let Some(result) =
    quantity_functions::dispatch_quantity_functions(name, args)
  {
    return result;
  }
  if let Some(result) =
    interval_functions::dispatch_interval_functions(name, args)
  {
    return result;
  }
  if let [arg] = args
    && let Some(result) =
      crate::functions::math_ast::numerical::bigfloat_complex_function(
        name, arg,
      )
  {
    return result;
  }
  if let [arg] = args
    && let Some(result) =
      crate::functions::math_ast::numerical::bigfloat_inverse_off_domain(
        name, arg,
      )
  {
    return result;
  }
  if let [arg] = args
    && matches!(name, "Sin" | "Cos" | "Tan" | "Cot" | "Csc" | "Haversine")
    && let Some(radians) = crate::functions::quantity_ast::angle_in_radians(arg)
  {
    return evaluate_function_call_ast(name, &[radians?]);
  }
  if let Some(result) = math_functions::dispatch_math_functions(name, args) {
    let result =
      crate::functions::math_ast::complex_sign::canonical_complex_argument(
        name, result,
      );
    return result;
  }
  if let Some(result) =
    boolean_functions::dispatch_boolean_functions(name, args)
  {
    return result;
  }
  if let Some(result) =
    polynomial_functions::dispatch_polynomial_functions(name, args)
  {
    return result;
  }
  if let Some(result) =
    calculus_functions::dispatch_calculus_functions(name, args)
  {
    return result;
  }
  if let Some(result) =
    linear_algebra_functions::dispatch_linear_algebra_functions(name, args)
  {
    return result;
  }
  if let Some(result) =
    complex_and_special::dispatch_complex_and_special(name, args)
  {
    return result;
  }

  // Element data function
  if name == "ElementData" {
    return crate::functions::element_data::element_data_ast(args);
  }

  // Isotope data function
  if name == "IsotopeData" {
    return crate::functions::isotope_data::isotope_data_ast(args);
  }

  // Polyhedron data function
  if name == "PolyhedronData" {
    return crate::functions::polyhedron_data::polyhedron_data_ast(args);
  }

  // Lattice data function
  if name == "LatticeData" {
    return crate::functions::lattice_data::lattice_data_ast(args);
  }

  // Finite group data function
  if name == "FiniteGroupData" {
    return crate::functions::finite_group_data::finite_group_data_ast(args);
  }

  // Knot data function
  if name == "KnotData" {
    return crate::functions::knot_data::knot_data_ast(args);
  }

  // The legacy `PolyhedronOperations` package: Truncate/OpenTruncate/
  // Stellate/Geodesate a graphics expression's Polygon faces,
  // corner-cutting, pyramiding or subdividing each one (`Needs["PolyhedronOperations`"]` has nothing to
  // load — see `evaluator::contexts` — so the fully-qualified names work
  // unconditionally, as they do for every context Woxi recognizes).
  if name == "PolyhedronOperations`Truncate"
    && (args.len() == 1 || args.len() == 2)
  {
    let ratio = match args.get(1) {
      Some(r) => match crate::functions::math_ast::try_eval_to_f64(r) {
        Some(v) => v,
        None => return Ok(unevaluated(name, args)),
      },
      None => crate::functions::polyhedron_operations::DEFAULT_TRUNCATE_RATIO,
    };
    if !(0.0..=0.5).contains(&ratio) {
      return Ok(unevaluated(name, args));
    }
    return Ok(crate::functions::polyhedron_operations::truncate(
      &args[0], ratio,
    ));
  }
  if name == "PolyhedronOperations`OpenTruncate"
    && (args.len() == 1 || args.len() == 2)
  {
    let ratio = match args.get(1) {
      Some(r) => match crate::functions::math_ast::try_eval_to_f64(r) {
        Some(v) => v,
        None => return Ok(unevaluated(name, args)),
      },
      None => crate::functions::polyhedron_operations::DEFAULT_TRUNCATE_RATIO,
    };
    if !(0.0..=0.5).contains(&ratio) {
      return Ok(unevaluated(name, args));
    }
    return Ok(crate::functions::polyhedron_operations::open_truncate(
      &args[0], ratio,
    ));
  }
  // `Geodesate[expr, n]` on the unit sphere around the origin, or
  // `Geodesate[expr, n, center, radius]` on a given sphere.
  if name == "PolyhedronOperations`Geodesate"
    && (args.len() == 2 || args.len() == 4)
  {
    use crate::functions::polyhedron_operations as po;
    let order = match &args[1] {
      Expr::Integer(n) if *n >= 1 => *n as usize,
      _ => return Ok(unevaluated(name, args)),
    };
    let (center, radius) = if args.len() == 4 {
      match (
        po::as_point(&args[2]),
        crate::functions::math_ast::try_eval_to_f64(&args[3]),
      ) {
        (Some(c), Some(r)) => (c, r),
        _ => return Ok(unevaluated(name, args)),
      }
    } else {
      ([0.0; 3], 1.0)
    };
    return Ok(po::geodesate(&args[0], order, center, radius));
  }
  if name == "PolyhedronOperations`Stellate"
    && (args.len() == 1 || args.len() == 2)
  {
    // The package's `NumberQ[N[ratio]]` condition; the ratio itself stays
    // exact, so an exact `GraphicsComplex` keeps exact apexes.
    let ratio = match args.get(1) {
      Some(r) if crate::functions::math_ast::try_eval_to_f64(r).is_some() => {
        r.clone()
      }
      Some(_) => return Ok(unevaluated(name, args)),
      None => Expr::Integer(
        crate::functions::polyhedron_operations::DEFAULT_STELLATE_RATIO,
      ),
    };
    return crate::functions::polyhedron_operations::stellate(&args[0], &ratio);
  }

  // Chemistry: molecules and their properties
  match name {
    "Molecule" => {
      return crate::functions::molecule_ast::molecule_ast(args);
    }
    "MoleculePlot" => {
      return crate::functions::molecule_render::molecule_plot_ast(args);
    }
    "MoleculePlot3D" => {
      return crate::functions::molecule_render::molecule_plot3d_ast(args);
    }
    "Exception" if args.len() <= 2 => {
      return crate::functions::confirm_ast::exception_ast(args);
    }
    "ExceptionQ" if args.len() == 1 || args.len() == 2 => {
      return crate::functions::confirm_ast::exception_q_ast(args);
    }
    "ExceptionTypes" if args.len() <= 1 => {
      return crate::functions::confirm_ast::exception_types_ast(args);
    }
    "ExceptionTypeRegisteredQ" if args.len() == 1 || args.len() == 2 => {
      return crate::functions::confirm_ast::exception_type_registered_q_ast(
        args,
      );
    }
    "MoleculeQ" => {
      return crate::functions::molecule_ast::molecule_q_ast(args);
    }
    "ConnectedMoleculeQ" if args.len() == 1 => {
      return crate::functions::molecule_ast::connected_molecule_q_ast(args);
    }
    "ConnectedMoleculeComponents" if args.len() == 1 => {
      return crate::functions::molecule_ast::connected_molecule_components_ast(
        args,
      );
    }
    "BondQ" if args.len() == 2 => {
      return crate::functions::molecule_ast::bond_q_ast(args);
    }
    // A string stands for the molecule it names or describes.
    "AtomList" | "BondList" | "AtomCount" | "BondCount" | "MoleculeValue"
      if matches!(args.first(), Some(Expr::String(_))) =>
    {
      let mut call_args = args.to_vec();
      call_args[0] = crate::quietly(|| {
        crate::functions::molecule_ast::molecule_ast(&args[..1])
      })?;
      if crate::functions::molecule_ast::is_uninterpreted(&call_args[0]) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{name}::mol: Argument "),
          &args[0],
          " is not a valid molecule.",
        ));
        if name == "MoleculeValue" && args.len() == 1 {
          crate::emit_message(
            "MoleculeValue::argtu: MoleculeValue called with 1 argument; 2 \
             or 3 arguments are expected.",
          );
        } else if name == "MoleculeValue" {
          crate::functions::molecule_ast::report_no_property(args);
        }
        return Ok(unevaluated(name, args));
      }
      let value = evaluate_function_call_ast(name, &call_args)?;
      return Ok(match value {
        Expr::FunctionCall { name: ref head, .. } if head == name => {
          unevaluated(name, args)
        }
        value => value,
      });
    }
    // A subject that is neither a molecule nor a name or SMILES string
    // of one is mol.
    "AtomList" | "BondList" | "AtomCount" | "BondCount" | "MoleculeValue"
      if args.first().is_some_and(|m| {
        !matches!(m, Expr::String(_))
          && !matches!(m, Expr::FunctionCall { name, .. }
            if name == "Entity" || name == "Molecule"
              && !crate::functions::molecule_ast::is_uninterpreted(m))
          && !matches!(m, Expr::List(items) if name == "MoleculeValue"
            && items.iter().all(|i| matches!(i, Expr::FunctionCall { name, .. }
              if matches!(name.as_str(), "Molecule" | "Entity"))))
      }) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::mol: Argument "),
        &args[0],
        " is not a valid molecule.",
      ));
      // A lone argument of MoleculeValue is a count error as well.
      if name == "MoleculeValue" && args.len() == 1 {
        crate::emit_message(
          "MoleculeValue::argtu: MoleculeValue called with 1 argument; 2 or \
           3 arguments are expected.",
        );
      }
      return Ok(unevaluated(name, args));
    }
    "AtomList" => {
      return crate::functions::molecule_ast::atom_list_ast(args);
    }
    "BondList" => {
      return crate::functions::molecule_ast::bond_list_ast(args);
    }
    "AtomCount" => {
      return crate::functions::molecule_ast::atom_count_ast(args);
    }
    "BondCount" => {
      return crate::functions::molecule_ast::bond_count_ast(args);
    }
    "MoleculeValue" => {
      return crate::functions::molecule_ast::molecule_value_ast(args);
    }
    _ => {}
  }

  // Entity store functions
  match name {
    "EntityStore" => {
      return crate::functions::entity_ast::entity_store_ast(args);
    }
    "EntityRegister" => {
      return crate::functions::entity_ast::entity_register_ast(args);
    }
    "EntityUnregister" => {
      return crate::functions::entity_ast::entity_unregister_ast(args);
    }
    "EntityStores" => {
      return crate::functions::entity_ast::entity_stores_ast(args);
    }
    "EntityValue" => {
      return crate::functions::entity_ast::entity_value_ast(args);
    }
    "EntityList" => return crate::functions::entity_ast::entity_list_ast(args),
    "EntityProperties" => {
      return crate::functions::entity_ast::entity_properties_ast(args);
    }
    "CanonicalName" => {
      return crate::functions::entity_ast::canonical_name_ast(args);
    }
    "EntityClassList" => {
      return crate::functions::entity_ast::entity_class_list_ast(args);
    }
    "CityData" => {
      return crate::functions::city_data::city_data_ast(args);
    }
    "CountryData" => {
      return crate::functions::country_data::country_data_ast(args);
    }
    "ChemicalData" => {
      return crate::functions::chemical_data::chemical_data_ast(args);
    }
    "ProteinData" => {
      return crate::functions::protein_data::protein_data_ast(args);
    }
    "GraphData" => {
      return crate::functions::graph_data::graph_data_ast(args);
    }
    "ExternalIdentifier" => {
      return crate::functions::wikidata_ast::external_identifier_ast(args);
    }
    "WikidataData" => {
      return crate::functions::wikidata_ast::wikidata_data_ast(args);
    }
    "GeoDistance" => {
      return crate::functions::geo_math::geo_distance_ast(args);
    }
    "GeoDirection" => {
      return crate::functions::geo_math::geo_direction_ast(args);
    }
    "GeoDestination" => {
      return crate::functions::geo_math::geo_destination_ast(args);
    }
    "GeoLength" => {
      return crate::functions::geo_math::geo_length_ast(args);
    }
    "GeoBounds" => {
      return crate::functions::geo_math::geo_bounds_ast(args);
    }
    "GeoAntipode" => {
      return crate::functions::geo_math::geo_antipode_ast(args);
    }
    "GeoNearest" => {
      return crate::functions::geographics::geo_nearest_ast(args);
    }
    // Interpreter["Country"] stays symbolic until applied to an input via the
    // curried form Interpreter["Country"][name] (see apply_curried_call).
    // Returning here avoids the "not yet implemented" warning.
    "Interpreter" => {
      return Ok(unevaluated("Interpreter", args));
    }
    _ => {}
  }

  // Check if the variable stores a value that can be called as a function
  // (e.g., anonymous function stored in a variable: f = (# + 1) &; f[5])
  let stored_value = crate::ENV.with(|e| {
    let env = e.borrow();
    env.get(name).cloned()
  });
  if let Some(stored) = &stored_value {
    let parsed = match stored {
      crate::StoredValue::ExprVal(e) => Some(e.clone()),
      crate::StoredValue::Raw(val_str) => {
        crate::syntax::string_to_expr(val_str).ok()
      }
      crate::StoredValue::Association(_) => None,
    };
    // `g = Derivative[1, 0][f]; g[x, y]` applies the stored derivative operator.
    if let Some(Expr::CurriedCall {
      func,
      args: targets,
    }) = &parsed
      && matches!(func.as_ref(), Expr::FunctionCall { name: n, .. } if n == "Derivative")
      && targets.len() == 1
    {
      let target = Expr::CurriedCall {
        func: func.clone(),
        args: targets.clone(),
      };
      return crate::evaluator::function_application::apply_curried_call(
        &target, args,
      );
    }
    if let Some(Expr::Function { body }) = &parsed {
      let substituted = crate::syntax::substitute_slots(body, args);
      // Tail-call: return body for the trampoline to evaluate.
      let mut body = substituted;
      loop {
        match evaluate_expr_to_expr_inner(&body) {
          Err(InterpreterError::TailCall(next)) => body = *next,
          result => return result,
        }
      }
    }
  }

  // Begin["ctx`"] / BeginPackage["ctx`"] push context and return the context string.
  // The 2-arg `BeginPackage["ctx`", {"Other`Pkg`", …}]` form takes a list
  // of packages to load alongside; Woxi just ignores the second arg
  // (those packages are no-ops here) and still pushes the requested
  // context, matching wolframscript's `$Context` value after the call.
  // A "relative" context argument that starts with a backtick is
  // resolved against the current context — `Begin["`Private`"]` from
  // inside `MyPackage`` pushes `MyPackage`Private``.
  // A context is symbol names each ending in a backtick, the first one
  // optionally led by one (`Begin["a"]` and `Begin[5]` are none).
  if (name == "Begin" || name == "BeginPackage")
    && (args.len() == 1 || args.len() == 2)
  {
    let valid_context = |s: &str| {
      let body = s.strip_prefix('`').unwrap_or(s);
      body.ends_with('`')
        && body[..body.len() - 1].split('`').all(|seg| {
          let mut chars = seg.chars();
          chars.next().is_some_and(|c| c.is_alphabetic() || c == '$')
            && chars.all(|c| c.is_alphanumeric() || c == '$')
        })
    };
    if !matches!(&args[0], Expr::String(ctx) if valid_context(ctx)) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::cxt: Invalid context specified at position 1 in "),
        &unevaluated(name, args),
        ". A context must consist of valid symbol names separated by and \
         ending with `.",
      ));
      return Ok(unevaluated(name, args));
    }
  }
  if (name == "Begin" || name == "BeginPackage")
    && (args.len() == 1 || args.len() == 2)
    && let Expr::String(ctx) = &args[0]
  {
    let resolved = if let Some(rel) = ctx.strip_prefix('`') {
      let parent = crate::current_context();
      let parent_trimmed = parent.trim_end_matches('`');
      format!("{parent_trimmed}`{rel}")
    } else {
      ctx.clone()
    };
    crate::push_context(resolved.clone());
    // BeginPackage also re-points $ContextPath to
    // `[pkg`, extras…, "System`"]` so symbols defined inside the
    // package are read from the new context. Begin doesn't touch
    // $ContextPath.
    if name == "BeginPackage" {
      let mut path = vec![resolved.clone()];
      if args.len() == 2
        && let Expr::List(items) = &args[1]
      {
        for item in items {
          if let Expr::String(extra) = item {
            path.push(extra.clone());
            load_needed_context(extra)?;
          }
        }
      }
      path.push("System`".to_string());
      crate::push_context_path(path);
      // Register the new context so `$Packages` reflects it.
      crate::register_package(resolved.clone());
    }
    return Ok(Expr::String(resolved));
  }
  // End[] pops the context stack and returns the ended context
  if name == "End" && args.is_empty() {
    let ctx = crate::pop_context().unwrap_or_else(|| "Global`".to_string());
    return Ok(Expr::String(ctx));
  }
  // EndPackage[] pops the context stack and returns Null. WL semantics:
  // the package context (and the extras passed to BeginPackage[]) are
  // prepended to the underlying $ContextPath, so the package's exports
  // remain reachable after EndPackage[].
  // Without a prior BeginPackage[], wolframscript emits
  // `EndPackage::noctx` and still returns Null.
  if name == "EndPackage" && args.is_empty() {
    if !crate::has_package_context() {
      crate::emit_message("EndPackage::noctx: No previous context defined.");
      return Ok(null_expr());
    }
    crate::pop_context();
    if let Some(active) = crate::pop_context_path() {
      // The package's own context is prepended to the path that was in force
      // before it. A context named in `BeginPackage["P`", {…}]` joins the
      // path too, but only if it is not already on it: one that is keeps
      // whatever position it had. (Verified against wolframscript: reading
      // `O9`` after `M1`` and `N9`` gives `{O9`, N9`, M1`, …}`, while a
      // freshly needed context lands right behind the package.)
      let base = crate::current_context_path();
      let prepend: Vec<String> = active
        .iter()
        .take(active.len().saturating_sub(1))
        .filter(|ctx| Some(*ctx) == active.first() || !base.contains(ctx))
        .cloned()
        .collect();
      let mut merged: Vec<String> =
        Vec::with_capacity(prepend.len() + base.len());
      for entry in prepend.into_iter().chain(base) {
        if !merged.contains(&entry) {
          merged.push(entry);
        }
      }
      crate::push_context_path(merged);
    }
    return Ok(null_expr());
  }

  // Needs["pkg`"] loads the file providing the context — from a paclet in a
  // directory registered with `PacletDirectoryLoad`, or from `$Path` — and
  // leaves the context on `$ContextPath`, so its symbols can be named
  // unqualified. `Needs["pkg`", "file"]` reads the named file instead.
  //
  // The rule forms load the same way but keep `$ContextPath` as they found
  // it: `Needs["pkg`" -> "p`"]` records `p`` as an alias for the context in
  // `$ContextAliases`, so its symbols are reachable as `p`sym`, and
  // `Needs["pkg`" -> None]` records nothing, leaving only the full name.
  //
  // A package that ships with the Wolfram Language loads as a no-op, because
  // Woxi keeps every built-in in one namespace.
  if name == "Needs" && (args.len() == 1 || args.len() == 2) {
    let call = || {
      crate::syntax::format_expr(
        &unevaluated("Needs", args),
        crate::syntax::ExprForm::Output,
      )
    };
    let cxru = || {
      crate::emit_message_to_stdout(&format!(
        "Needs::cxru: Context or appropriately structured rule expected at \
         position 1 in {}.",
        call()
      ));
    };
    // An alias is a context of a single segment: `p``, never `p`q``.
    let is_alias = |name: &str| {
      crate::utils::context_segments(name).is_some_and(|s| s.len() == 1)
    };
    // `None` means "no rule given"; `Some(None)` is `-> None`, which asks for
    // neither a context-path entry nor an alias.
    let (ctx, alias) = match &args[0] {
      Expr::String(ctx) => (ctx, None),
      Expr::Rule {
        pattern,
        replacement,
      } => match (pattern.as_ref(), replacement.as_ref()) {
        (Expr::String(ctx), Expr::String(alias))
          if crate::utils::context_segments(ctx).is_some()
            && is_alias(alias) =>
        {
          (ctx, Some(Some(alias)))
        }
        (Expr::String(ctx), Expr::Identifier(none))
          if none == "None"
            && crate::utils::context_segments(ctx).is_some() =>
        {
          (ctx, Some(None))
        }
        _ => {
          cxru();
          return Ok(unevaluated("Needs", args));
        }
      },
      _ => {
        cxru();
        return Ok(unevaluated("Needs", args));
      }
    };
    if crate::utils::context_segments(ctx).is_none() {
      crate::emit_message_to_stdout(&format!(
        "Needs::cxt: Invalid context specified at position 1 in {}. A context \
         must consist of valid symbol names separated by and ending with `.",
        call()
      ));
      return Ok(unevaluated("Needs", args));
    }
    // The alias is recorded as soon as the rule has been read, so that even a
    // call that goes on to fail on its second argument leaves it behind; only
    // a *load* that does not produce the context takes it back out again,
    // restoring whatever the alias stood for before.
    let previous_alias = match alias {
      Some(Some(alias)) => {
        let previous = crate::context_alias_target(alias);
        crate::evaluator::contexts::set_alias(alias, ctx);
        Some((alias, previous))
      }
      _ => None,
    };
    #[cfg(target_arch = "wasm32")]
    let _ = &previous_alias;
    #[cfg(not(target_arch = "wasm32"))]
    let forget_alias = || {
      if let Some((alias, previous)) = &previous_alias {
        crate::set_context_alias(alias, previous.as_deref());
      }
    };
    if let Some(file) = args.get(1)
      && !matches!(file, Expr::String(_))
    {
      crate::emit_message_to_stdout(&format!(
        "Needs::string: String expected at position 2 in {}.",
        call()
      ));
      return Ok(unevaluated("Needs", args));
    }
    if crate::utils::is_standard_distribution_context(ctx) {
      // `Needs` reads a package only the first time.
      if !package_loaded(ctx) {
        crate::functions::plot_legends_package::announce_obsolete_package(ctx);
      }
      register_standard_context_symbols(ctx);
      return Ok(null_expr());
    }
    // An already-loaded context is not read a second time.
    if crate::packages_list().iter().any(|pkg| pkg == ctx) {
      return Ok(null_expr());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
      use crate::evaluator::dispatch::io_functions::{
        evaluate_file, resolve_get_target,
      };
      let requested = match args.get(1) {
        Some(Expr::String(file)) => file,
        _ => ctx,
      };
      // A rule form reaches the package by alias or by full name, so whatever
      // the file did to `$ContextPath` — its own `EndPackage[]` above all —
      // is undone once it has been read.
      let saved_path = alias.is_some().then(crate::save_context_path);
      let restore_path = || {
        if let Some(saved) = saved_path.clone() {
          crate::restore_context_path(saved);
        }
      };
      let loaded = resolve_get_target(requested)
        .as_deref()
        .and_then(evaluate_file);
      let nocont = format!(
        "Needs::nocont: Context {ctx} was not created when Needs was evaluated."
      );
      let Some(result) = loaded else {
        restore_path();
        forget_alias();
        crate::emit_message_to_stdout(&format!(
          "Get::noopen: Cannot open {requested}."
        ));
        crate::emit_message_to_stdout(&nocont);
        return Ok(fail_expr());
      };
      restore_path();
      result?;
      // The file loaded but never opened the context it was supposed to
      // provide — wolframscript reports that and still returns Null.
      if !crate::packages_list().iter().any(|pkg| pkg == ctx) {
        forget_alias();
        crate::emit_message_to_stdout(&nocont);
      }
      return Ok(null_expr());
    }
    #[cfg(target_arch = "wasm32")]
    return Ok(fail_expr());
  }

  // Package/message/system functions - no-op in Woxi, returns Null
  if name == "Begin"
    || name == "End"
    || name == "BeginPackage"
    || name == "ClearAttributes"
  {
    return Ok(null_expr());
  }

  // Off[Head::tag, ...] / On[Head::tag, ...] — toggle message suppression.
  // Each argument is expected to be `MessageName[Head, "tag"]`.
  if name == "Off" || name == "On" {
    // A string names a message group (none is known here); anything but a
    // symbol or `symbol::name` is no message name. Groups are reported
    // first.
    for a in args {
      if let Expr::String(group) = a {
        crate::emit_message(&format!(
          "{name}::mgre: Message group {group} was not resolved to a list of \
           messages of the form symbol::name or symbol::name::language."
        ));
      }
    }
    for a in args {
      if !matches!(a, Expr::Identifier(_) | Expr::String(_))
        && !matches!(a, Expr::FunctionCall { name: mn, .. } if mn == "MessageName")
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Message::name: Message name ",
          a,
          " is not of the form symbol::name or symbol::name::language.",
        ));
      }
    }
    for a in args {
      if let Expr::FunctionCall { name: mn, args: ma } = a
        && mn == "MessageName"
        && ma.len() == 2
        && let Expr::Identifier(head) = &ma[0]
      {
        let tag_str = match &ma[1] {
          Expr::String(s) => s.clone(),
          Expr::Identifier(s) => s.clone(),
          _ => continue,
        };
        let key = format!("{head}::{tag_str}");
        if name == "Off" {
          crate::off_message(&key);
        } else {
          crate::on_message(&key);
        }
      }
    }
    return Ok(null_expr());
  }
  // SetOptions[f] (no rules) returns the current options of `f`, matching
  // wolframscript. The variant with option rules is not implemented yet —
  // fall through to the unevaluated form for that case.
  // SetOptions[f] gives f's current option list; SetOptions[f, name -> value, …]
  // replaces those entries in it, stores the result as f's options and returns
  // the updated list. Every name has to be one f already has: a single unknown
  // one refuses the whole call and leaves the stored options untouched, as
  // wolframscript does.
  if name == "SetOptions" {
    if args.len() == 1 {
      return crate::evaluator::evaluate_expr_to_expr(&unevaluated(
        "Options", args,
      ));
    }
    let render =
      |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output);
    // SetOptions[sock, name -> value, …] sets socket options. Only loose
    // rules qualify; a list of them is the generic "not a symbol" case.
    if let Some(uuid) =
      crate::functions::socket_ast::socket_object_uuid(&args[0])
      && let Some(result) =
        crate::functions::socket_ast::socket_set_options(&uuid, &args[1..])
    {
      return Ok(result);
    }
    // In a notebook, `SetOptions[$FrontEnd, …]` (e.g. a longer
    // `DynamicEvaluationTimeout`) configures the front end itself, which
    // takes any of its many options silently and returns nothing.
    if crate::is_visual_mode()
      && matches!(&args[0], Expr::Identifier(h)
        if h == "$FrontEnd" || h == "$FrontEndSession")
    {
      return Ok(Expr::Identifier("Null".to_string()));
    }
    let Expr::Identifier(head) = &args[0] else {
      crate::emit_message(&format!(
        "SetOptions::sstm: Argument {} is not a symbol or a stream.",
        render(&args[0])
      ));
      return Ok(unevaluated("SetOptions", args));
    };
    // The options may be given one by one or gathered into lists. Each is kept
    // as (name, replacement, delayed) so the stored rule always names the
    // option with a symbol, even when the caller used a string.
    let mut updates: Vec<(String, Expr, bool)> = Vec::new();
    for arg in &args[1..] {
      let items: Vec<&Expr> = match arg {
        Expr::List(items) => items.iter().collect(),
        other => vec![other],
      };
      for item in items {
        let (pattern, replacement, delayed) = match item {
          Expr::Rule {
            pattern,
            replacement,
          } => (pattern.as_ref(), replacement.as_ref(), false),
          Expr::RuleDelayed {
            pattern,
            replacement,
          } => (pattern.as_ref(), replacement.as_ref(), true),
          _ => {
            crate::emit_message(&format!(
              "SetOptions::rep: {} is not a valid replacement rule.",
              render(item)
            ));
            return Ok(unevaluated("SetOptions", args));
          }
        };
        let key = match pattern {
          Expr::Identifier(n) => n.clone(),
          Expr::String(s) => s.clone(),
          other => {
            crate::emit_message(&format!(
              "SetOptions::rep: {} is not a valid replacement rule.",
              render(other)
            ));
            return Ok(unevaluated("SetOptions", args));
          }
        };
        updates.push((key, replacement.clone(), delayed));
      }
    }

    let mut current: Vec<Expr> = crate::FUNC_OPTIONS
      .with(|m| m.borrow().get(head).cloned())
      .unwrap_or_else(|| {
        crate::evaluator::dispatch::predicate_functions::builtin_default_options(
          head,
        )
      });
    let names_option = |rule: &Expr, key: &str| match rule {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        match pattern.as_ref() {
          Expr::Identifier(n) => n == key,
          Expr::String(s) => s == key,
          _ => false,
        }
      }
      _ => false,
    };
    // Reject before changing anything, so a bad name leaves no partial update.
    // A built-in whose defaults Woxi does not tabulate cannot be checked:
    // its options are accepted rather than all reported unknown.
    let unchecked = current.is_empty() && arg_count::takes_options(head);
    for (key, _, _) in &updates {
      if !unchecked && !current.iter().any(|rule| names_option(rule, key)) {
        crate::emit_message(&format!(
          "SetOptions::optnf: {key} is not a known option for {head}."
        ));
        return Ok(unevaluated("SetOptions", args));
      }
    }
    for (key, replacement, delayed) in updates {
      let pattern = Box::new(Expr::Identifier(key.clone()));
      let replacement = Box::new(replacement);
      let rule = if delayed {
        Expr::RuleDelayed {
          pattern,
          replacement,
        }
      } else {
        Expr::Rule {
          pattern,
          replacement,
        }
      };
      match current.iter_mut().find(|slot| names_option(slot, &key)) {
        Some(slot) => *slot = rule,
        None => current.push(rule),
      }
    }
    crate::FUNC_OPTIONS
      .with(|m| m.borrow_mut().insert(head.clone(), current.clone()));
    return Ok(Expr::List(current.into()));
  }

  // SetSystemOptions[name -> value] / SetSystemOptions["cat" -> "sub" -> value]
  // / SetSystemOptions[{rule, …}] resets internal system options. Woxi has no
  // internal system options of its own for any of them to actually change, so
  // the call is otherwise a no-op; it normalizes the given rule(s) into a flat
  // list and returns that, matching how the function is documented and always
  // used in practice (as a statement whose result is discarded with `;`).
  if name == "SetSystemOptions" && !args.is_empty() {
    let mut rules: Vec<Expr> = Vec::new();
    let mut all_rules = true;
    for arg in args {
      let items: Vec<&Expr> = match arg {
        Expr::List(items) => items.iter().collect(),
        other => vec![other],
      };
      for item in items {
        match item {
          Expr::Rule { .. } | Expr::RuleDelayed { .. } => {
            rules.push(item.clone());
          }
          _ => all_rules = false,
        }
      }
    }
    if all_rules {
      return Ok(Expr::List(rules.into()));
    }
  }

  // Circle[] defaults to Circle[{0, 0}]
  if name == "Circle" {
    let center = if args.is_empty() {
      Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())
    } else {
      args[0].clone()
    };
    let mut new_args = vec![center];
    if args.len() > 1 {
      new_args.extend_from_slice(&args[1..]);
    }
    return Ok(call("Circle", new_args));
  }

  // Darker[color] and Darker[color, amount] — darken a color
  if name == "Darker"
    && !args.is_empty()
    && args.len() <= 2
    && let Some(result) = evaluate_darker_lighter(args, true)
  {
    return Ok(result);
  }

  // Lighter[color] and Lighter[color, amount] — lighten a color
  if name == "Lighter"
    && !args.is_empty()
    && args.len() <= 2
    && let Some(result) = evaluate_darker_lighter(args, false)
  {
    return Ok(result);
  }

  // Blend[{c1, c2, ...}] and Blend[{c1, c2, ...}, t]
  // A color space as third argument is the one to blend in.
  if name == "Blend"
    && let [Expr::List(colors), at, Expr::Identifier(space)] = args
    && matches!(
      space.as_str(),
      "RGBColor" | "Hue" | "CMYKColor" | "GrayLevel"
    )
  {
    let target = match space.as_str() {
      "RGBColor" => "RGB",
      "Hue" => "HSB",
      "CMYKColor" => "CMYK",
      _ => "Grayscale",
    };
    let convert = |e: &Expr| {
      crate::evaluator::evaluate_expr_to_expr(&call(
        "ColorConvert",
        vec![e.clone(), str_expr(target)],
      ))
    };
    let converted = colors
      .iter()
      .map(|c| match c {
        Expr::List(pair) if pair.len() == 2 => {
          Ok(Expr::List(vec![pair[0].clone(), convert(&pair[1])?].into()))
        }
        color => convert(color),
      })
      .collect::<Result<Vec<_>, InterpreterError>>()?;
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Blend",
      vec![Expr::List(converted.into()), at.clone()],
    ));
  }
  if name == "Blend"
    && !args.is_empty()
    && args.len() <= 2
    && let Some(result) = evaluate_blend(args)
  {
    return Ok(result);
  }
  if name == "Blend"
    && let [colors, _] = args
    && !matches!(colors, Expr::List(_) | Expr::String(_))
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Blend::arg: {} is not a valid list of colors or images, or pairs of a \
       real number and a color or an image.",
      &[colors],
    ));
    return Ok(unevaluated(name, args));
  }

  // PlotRange[g] — the range a graphic is drawn over (before padding).
  if name == "PlotRange"
    && args.len() == 1
    && let Some(range) =
      crate::functions::graphics::absolute_plot_range(&args[0])
  {
    return Ok(crate::functions::graphics::plot_range_expr(range));
  }

  // AbsoluteOptions[g, PlotRange] — the effective option values of a
  // graphic. Only the plot range is computed; any other option reports the
  // value it was given.
  if name == "AbsoluteOptions"
    && args.len() == 2
    && matches!(&args[0], Expr::Graphics { .. })
    || name == "AbsoluteOptions"
      && args.len() == 2
      && matches!(&args[0], Expr::FunctionCall { name: g, .. } if g == "Graphics" || g == "Graphics3D")
  {
    let is_3d = matches!(&args[0], Expr::Graphics { is_3d: true, .. })
      || matches!(&args[0], Expr::FunctionCall { name: g, .. } if g == "Graphics3D");
    let names: Vec<Expr> = match &args[1] {
      Expr::List(items) => items.to_vec(),
      other => vec![other.clone()],
    };
    let given = crate::evaluator::evaluate_function_call_ast(
      "Options",
      &[args[0].clone()],
    )
    .ok();
    let mut rules = Vec::new();
    for opt in names {
      if matches!(&opt, Expr::Identifier(n) if n == "PlotRange") {
        if is_3d {
          if let Some(range) =
            crate::functions::plot3d::absolute_plot_range_3d(&args[0])
          {
            let pair = |(a, b): (f64, f64)| {
              Expr::List(vec![Expr::Real(a), Expr::Real(b)].into())
            };
            rules.push(Expr::Rule {
              pattern: Box::new(opt.clone()),
              replacement: Box::new(Expr::List(
                range.iter().map(|r| pair(*r)).collect(),
              )),
            });
          }
          continue;
        }
        if let Some(range) =
          crate::functions::graphics::absolute_plot_range(&args[0])
        {
          rules.push(Expr::Rule {
            pattern: Box::new(opt.clone()),
            replacement: Box::new(crate::functions::graphics::plot_range_expr(
              range,
            )),
          });
        }
        continue;
      }
      if let Some(Expr::List(given)) = &given
        && let Some(rule) = given.iter().find(|r| {
          matches!(r, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
            if crate::syntax::expr_to_string(pattern) == crate::syntax::expr_to_string(&opt))
        })
      {
        rules.push(rule.clone());
      }
    }
    return Ok(Expr::List(rules.into()));
  }

  // AbsoluteOptions[graph, opt] — the effective option values of a graph.
  // `VertexCoordinates` reports the layout the graph is drawn with; any
  // other option reports the value it was given.
  if name == "AbsoluteOptions"
    && args.len() == 2
    && matches!(&args[0], Expr::FunctionCall { name: g, args: ga }
      if g == "Graph" && ga.len() >= 2)
  {
    let names: Vec<Expr> = match &args[1] {
      Expr::List(items) => items.to_vec(),
      other => vec![other.clone()],
    };
    let given = evaluate_function_call_ast("Options", &[args[0].clone()]).ok();
    let mut rules = Vec::new();
    for opt in names {
      if matches!(&opt, Expr::Identifier(n) if n == "VertexCoordinates") {
        let coordinates =
          evaluate_function_call_ast("GraphEmbedding", &[args[0].clone()])?;
        if matches!(coordinates, Expr::List(_)) {
          rules.push(Expr::Rule {
            pattern: Box::new(opt),
            replacement: Box::new(coordinates),
          });
        }
        continue;
      }
      if let Some(Expr::List(given)) = &given
        && let Some(rule) = given.iter().find(|r| {
          matches!(r, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
            if crate::syntax::expr_to_string(pattern) == crate::syntax::expr_to_string(&opt))
        })
      {
        rules.push(rule.clone());
      }
    }
    return Ok(Expr::List(rules.into()));
  }

  // ToColor[color, head] — the color converted to the space `head` names.
  if name == "ToColor"
    && args.len() == 2
    && let Some(result) = crate::functions::color_blend::to_color(args)
  {
    return Ok(result);
  }

  // Refresh[expr, opts…] — the FrontEnd refresh wrapper displays (and
  // returns) its first argument; the update-interval options only matter
  // inside a Dynamic FrontEnd context, where a finite `UpdateInterval`
  // asks the front end to re-evaluate the enclosing `Dynamic` on a timer.
  if name == "Refresh" && !args.is_empty() {
    let interval = args[1..].iter().find_map(|opt| match opt {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "UpdateInterval") => {
        evaluate_expr_to_expr(replacement)
          .ok()
          .and_then(|t| crate::functions::math_ast::try_eval_to_f64(&t))
          .filter(|t| t.is_finite())
      }
      _ => None,
    });
    if let Some(seconds) = interval {
      crate::request_timed_refresh(seconds.max(0.0));
    }
    return evaluate_expr_to_expr(&args[0]);
  }

  // DiffusionPDETerm[{u[x…], {x…}}, c] is the inactive operator
  // -Div[c Grad[u]]: Inactive[Div][(-c) . Inactive[Grad][u, {x…}], {x…}],
  // a scalar c standing for c times the identity. A dependent variable
  // that is not a function of the variables has none: {u, x} gives 0.
  if name == "DiffusionPDETerm"
    && (1..=2).contains(&args.len())
    && let Expr::List(spec) = &args[0]
    && spec.len() == 2
  {
    if let (Expr::FunctionCall { args: uargs, .. }, Expr::List(vars)) =
      (&spec[0], &spec[1])
      && !vars.is_empty()
      && uargs.len() == vars.len()
      && uargs
        .iter()
        .zip(vars.iter())
        .all(|(a, v)| matches!((a, v), (Expr::Identifier(a), Expr::Identifier(v)) if a == v))
    {
      let n = vars.len();
      let c = args.get(1).cloned().unwrap_or(Expr::Integer(1));
      let matrix = match &c {
        Expr::List(_) => evaluate_expr_to_expr(&call(
          "Times",
          vec![Expr::Integer(-1), c.clone()],
        ))?,
        scalar => {
          let negated = evaluate_expr_to_expr(&call(
            "Times",
            vec![Expr::Integer(-1), scalar.clone()],
          ))?;
          Expr::List(
            (0..n)
              .map(|i| {
                Expr::List(
                  (0..n)
                    .map(|j| {
                      if i == j {
                        negated.clone()
                      } else {
                        Expr::Integer(0)
                      }
                    })
                    .collect(),
                )
              })
              .collect(),
          )
        }
      };
      let grad = Expr::CurriedCall {
        func: Box::new(call("Inactive", vec![Expr::Identifier("Grad".into())])),
        args: vec![spec[0].clone(), spec[1].clone()],
      };
      let div = Expr::CurriedCall {
        func: Box::new(call("Inactive", vec![Expr::Identifier("Div".into())])),
        args: vec![call("Dot", vec![matrix, grad]), spec[1].clone()],
      };
      return evaluate_expr_to_expr(&div);
    }
    if args.len() == 2 {
      return Ok(Expr::Integer(0));
    }
  }

  // Disk[] → Disk[{0, 0}] (default center)
  if name == "Disk" && args.is_empty() {
    return Ok(call(
      "Disk",
      vec![Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())],
    ));
  }

  // Parallelogram[] is the unit rhombus at the origin.
  if name == "Parallelogram" && args.is_empty() {
    let pair =
      |a, b| Expr::List(vec![Expr::Integer(a), Expr::Integer(b)].into());
    return Ok(call(
      "Parallelogram",
      vec![pair(0, 0), Expr::List(vec![pair(1, 0), pair(1, 1)].into())],
    ));
  }

  // Rectangle[] → Rectangle[{0, 0}] (default origin)
  if name == "Rectangle" && args.is_empty() {
    return Ok(call(
      "Rectangle",
      vec![Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())],
    ));
  }

  // MessageName[sym, tag] — fall back to built-in message templates when
  // the user has not installed their own DownValue. Wolfram returns the
  // template text; without this, e.g. `General::argr` would stay
  // unevaluated as `MessageName[General, argr]`.
  if name == "MessageName"
    && args.len() == 2
    && let Some(text) = builtin_message_text(&args[0], &args[1])
  {
    return Ok(str_expr(text));
  }

  // BezierFunction[{p1, p2, ...}] → wolframscript's structured 7-arg form
  // BezierFunction[degree, knots, {n}, {points, {}}, {0}, MachinePrecision, "Unevaluated"].
  // Already-structured (multi-arg) calls and `BezierFunction[points][t]` (handled
  // at function-application time) fall through unchanged.
  // The control points are a rectangular array of numbers of dimensions
  // greater than 1.
  // (A `SplineDegree` of a Bézier curve changes nothing.)
  if name == "BezierFunction"
    && let [points, option] = args
    && let Some((Expr::Identifier(o), _, _)) =
      crate::functions::expr_form::rule_parts(option)
    && o == "SplineDegree"
  {
    return evaluate_function_call_ast(name, std::slice::from_ref(points));
  }
  if name == "BezierFunction" && args.len() == 1 {
    let valid = match &args[0] {
      Expr::List(points) => {
        !points.is_empty()
          && crate::functions::math_ast::array_dimensions(&args[0]).is_some()
          && has_real_leaves(&args[0])
      }
      _ => false,
    };
    if !valid {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "BezierFunction::invcpts: ",
        &args[0],
        " should be a rectangular array of machine-sized real numbers of any \
         depth whose dimensions are greater than 1.",
      ));
      return Ok(unevaluated(name, args));
    }
  }
  if name == "BezierFunction"
    && args.len() == 1
    && let Expr::List(points) = &args[0]
    && !points.is_empty()
  {
    let to_real = |e: &Expr| -> Expr {
      match e {
        Expr::Integer(n) => Expr::Real(*n as f64),
        Expr::Real(_) => e.clone(),
        _ => e.clone(),
      }
    };
    let points_real: Vec<Expr> = points
      .iter()
      .map(|p| match p {
        Expr::List(coords) => Expr::List(coords.iter().map(to_real).collect()),
        _ => to_real(p),
      })
      .collect();
    return Ok(call(
      "BezierFunction",
      vec![
        Expr::Integer(1),
        Expr::List(
          vec![Expr::List(vec![Expr::Real(0.0), Expr::Real(1.0)].into())]
            .into(),
        ),
        Expr::List(vec![Expr::Integer((points.len() as i128) - 1)].into()),
        Expr::List(
          vec![Expr::List(points_real.into()), Expr::List(vec![].into())]
            .into(),
        ),
        Expr::List(vec![Expr::Integer(0)].into()),
        id_expr("MachinePrecision"),
        str_expr("Unevaluated"),
      ],
    ));
  }

  // BSplineFunction[{p1, p2, ...}] (curve) or BSplineFunction[array]
  // (surface / higher-dimensional manifold) → wolframscript's structured form
  // BSplineFunction[dim, ranges, degrees, closed, {points, Automatic}, knots,
  // {0,...}, MachinePrecision, Unevaluated].
  // Already-structured (9-arg) calls and `BSplineFunction[pts][t]` (handled at
  // function-application time) fall through unchanged.
  if name == "BSplineFunction"
    && let Some(points @ Expr::List(_)) = args.first()
    && !super::arg_count::is_option_arg(points)
    && (crate::functions::math_ast::array_dimensions(points).is_none()
      || !has_real_leaves(points))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BSplineFunction::invcpts: ",
      points,
      " should be a rectangular array of machine-sized real numbers of any \
       depth whose dimensions are greater than 1.",
    ));
    return Ok(unevaluated(name, args));
  }
  if name == "BSplineFunction"
    && let Some(Expr::List(top)) = args.first()
    && !top.is_empty()
    && let Some(structured) = build_bspline_function(top, &args[1..])
  {
    return Ok(structured);
  }

  // RGBColor["#rrggbb"] parses a CSS-style hex string into channel values.
  // Accepts `#` followed by exactly 3 (shorthand), 6 (RGB), or 8 (RGBA) hex
  // digits, case-insensitively; anything else is left symbolic.
  if name == "RGBColor"
    && args.len() == 1
    && let Expr::String(s) = &args[0]
    && let Some(channels) = parse_hex_color(s)
  {
    return Ok(call(
      "RGBColor",
      channels.into_iter().map(Expr::Real).collect(),
    ));
  }

  // The current-date symbols are values: as a head they evaluate first,
  // `Now[1]` being `DateObject[…][1]`.
  if matches!(name, "Now" | "Today" | "Tomorrow" | "Yesterday") {
    // The arguments are evaluated already.
    let head = evaluate_expr_to_expr(&Expr::Identifier(name.to_string()))?;
    return crate::evaluator::function_application::apply_curried_call(
      &head, args,
    );
  }

  // Without a front end there is nothing to update.
  if name == "Update" {
    return Ok(Expr::Identifier("Null".to_string()));
  }

  if matches!(name, "Exists" | "ForAll") && (2..=3).contains(&args.len()) {
    return crate::functions::resolve_ast::evaluate_quantifier(name, args);
  }

  // Graphics primitives and style directives: return as symbolic (unevaluated)
  match name {
    "RGBColor"
    | "Hue"
    | "GrayLevel"
    | "CMYKColor"
    | "Opacity"
    | "Thickness"
    | "PointSize"
    | "Dashing"
    | "EdgeForm"
    | "FaceForm"
    | "Haloing"
    | "Directive"
    | "Point"
    | "Line"
    | "Disk"
    | "Rectangle"
    | "Polygon"
    | "RegularPolygon"
    | "Arrow"
    | "BezierCurve"
    | "BezierFunction"
    | "BSplineCurve"
    | "PolarCurve"
    | "FilledPolarCurve"
    | "GraphicsComplex"
    | "Rotate"
    | "Translate"
    | "Scale"
    | "Arrowheads"
    | "AbsoluteThickness"
    | "Inset"
    | "Text"
    | "Style"
    | "Subscript"
    | "BaseForm"
    | "Out"
    | "Condition"
    | "MessageName"
    | "Plot3D"
    | "Integer"
    | "Optional"
    | "String"
    | "Scaled"
    | "NonCommutativeMultiply"
    | "Superscript"
    | "Repeated"
    | "RepeatedNull"
    | "NumberForm"
    | "PercentForm"
    | "DigitBlock"
    | "Cubics"
    | "PageWidth"
    | "Constant"
    | "Catalan"
    | "Placed"
    | "Alternatives"
    | "Offset"
    | "RowBox"
    | "Bond"
    | "Atom"
    | "Colon"
    | "Cap"
    | "Cup"
    | "Congruent"
    | "DirectedEdge"
    | "RightTee"
    | "DoubleRightTee"
    | "LeftTee"
    | "DoubleLeftTee"
    | "UndirectedEdge"
    | "Entity"
    | "InfiniteLine"
    | "Ball"
    | "PlusMinus"
    | "MinusPlus"
    | "CircleTimes"
    | "CircleDot"
    | "Wedge"
    | "Del"
    | "Dispatch"
    | "Cycles"
    | "Exists"
    | "ForAll"
    | "ProbabilityDistribution"
    | "PatternSequence"
    | "StartOfString"
    | "EndOfString"
    | "Whitespace"
    | "SphericalBesselJ"
    | "HoldAllComplete"
    | "CirclePlus"
    | "CircleMinus"
    | "Glow"
    | "PrincipalValue"
    | "LetterCharacter"
    | "Longest"
    | "Shortest"
    | "GenerateConditions"
    | "OverTilde"
    | "AngleBracket"
    | "Larger"
    | "MixtureDistribution"
    | "ReliabilityDistribution"
    | "PermutationGroup"
    | "Threaded"
    | "WeightedData"
    | "LightDarkSwitched"
    | "ThemeColor"
    | "SystemColor"
    | "LegendLabel" => {
      return Ok(unevaluated(name, args));
    }
    // UpTo stays symbolic but validates its argument: anything numeric
    // that is not a non-negative integer (or Infinity) emits ::innf.
    "UpTo" => {
      // A non-negative machine real with an integer value is that integer.
      if let [Expr::Real(f)] = args
        && f.is_finite()
        && f.fract() == 0.0
        && *f >= 0.0
        && *f < 9.0e15
      {
        return Ok(unevaluated(name, &[Expr::Integer(*f as i128)]));
      }
      if args.len() == 1 {
        let invalid = match &args[0] {
          Expr::Integer(v) => *v < 0,
          Expr::BigInteger(v) => v.sign() == Sign::Minus,
          Expr::Real(_) | Expr::BigFloat(..) | Expr::String(_) => true,
          Expr::FunctionCall { name: rational, .. }
            if rational == "Rational" =>
          {
            true
          }
          Expr::FunctionCall { name: dn, args: da }
            if dn == "DirectedInfinity" =>
          {
            !(da.len() == 1 && matches!(&da[0], Expr::Integer(1)))
          }
          other => crate::functions::predicate_ast::is_numeric_q(other),
        };
        if invalid {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "UpTo::innf: Non-negative integer or Infinity expected at position 1 in ",
            &unevaluated("UpTo", args),
            ".",
          ));
        }
      }
      return Ok(unevaluated(name, args));
    }
    _ => {}
  }

  // Permute[list, perm] — permute list elements
  if name == "Permute" && args.len() == 2 {
    // Permute operates on any non-atomic expression, not just Lists; the
    // result keeps the original head (e.g. Permute[f[a,b,c], perm] -> f[...]).
    let head_and_items: Option<(Option<&String>, &[Expr])> = match &args[0] {
      Expr::List(list) => Some((None, list)),
      Expr::FunctionCall { name: h, args: a } => Some((Some(h), a)),
      _ => None,
    };
    if let Some((head, list)) = head_and_items {
      let rebuild = |v: Vec<Expr>| -> Expr {
        match head {
          None => Expr::List(v.into()),
          Some(h) => Expr::FunctionCall {
            name: h.clone(),
            args: v.into(),
          },
        }
      };
      // (An orderless head sorts its arguments again.)
      let rebuild = |v: Vec<Expr>| evaluate_expr_to_expr(&rebuild(v));
      // Permute[expr, {p1, p2, ...}] — permutation list form
      // Element at position i goes to position perm[i]
      if let Expr::List(perm) = &args[1] {
        let report = |text: String, bad: &Expr| {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!("Permute::{text}"),
            bad,
            ".",
          ));
        };
        if !perm.iter().all(|p| matches!(p, Expr::Integer(_))) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Permute::perm: ",
            &args[1],
            " is not a valid permutation.",
          ));
          return Ok(unevaluated(name, args));
        }
        let Some(images) =
          crate::evaluator::dispatch::list_operations::permutation_list_indices(
            name, &args[1], true,
          )
        else {
          return Ok(unevaluated(name, args));
        };
        // Points past the end of the permutation list stay in place; those
        // past the end of the expression must.
        if let Some(last) = images
          .iter()
          .enumerate()
          .rposition(|(i, &image)| i != image)
          && last >= list.len()
        {
          report(
            format!(
              "lowlen: Required length {} is smaller than maximum {} of \
               support of ",
              list.len(),
              last + 1
            ),
            &args[1],
          );
          return Ok(unevaluated(name, args));
        }
        let mut result = list.to_vec();
        for (item, &image) in list.iter().zip(&images) {
          result[image] = item.clone();
        }
        return rebuild(result);
      }
      // Permute[expr, group] — one permuted expression per group element,
      // in GroupElements order, each reading position i from position g(i).
      if let Expr::FunctionCall { name: gname, .. } = &args[1]
        && gname.ends_with("Group")
        && let Ok(Expr::List(ref elements)) =
          crate::with_messages_dropped(&["GroupElements::grp"], || {
            evaluate_function_call_ast("GroupElements", &[args[1].clone()])
          })
      {
        let largest = elements
          .iter()
          .filter_map(crate::evaluator::dispatch::valid_cycles)
          .flatten()
          .flatten()
          .max()
          .unwrap_or(0);
        if largest as u128 > list.len() as u128 {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!(
              "Permute::lowlen: Required length {} is smaller than maximum \
               {largest} of support of ",
              list.len(),
            ),
            &args[1],
            ".",
          ));
          return Ok(unevaluated(name, args));
        }
        let n = Expr::Integer(list.len() as i128);
        let mut out = Vec::with_capacity(elements.len());
        for g in elements {
          let Ok(Expr::List(ref images)) = evaluate_function_call_ast(
            "PermutationList",
            &[g.clone(), n.clone()],
          ) else {
            return Ok(unevaluated(name, args));
          };
          let mut permuted = Vec::with_capacity(list.len());
          for i in images {
            match expr_to_i128(i) {
              Some(k) if k >= 1 && (k as usize) <= list.len() => {
                permuted.push(list[k as usize - 1].clone());
              }
              _ => return Ok(unevaluated(name, args)),
            }
          }
          out.push(rebuild(permuted)?);
        }
        return Ok(Expr::List(out.into()));
      }
      // Permute[expr, Cycles[{...}]] — cycle notation. Every point must
      // be a valid position of `expr` (a zero, a negative or a point past
      // the end indexed out of bounds).
      if let Some(cycle_list) =
        crate::evaluator::dispatch::valid_cycles(&args[1])
      {
        if cycle_list
          .iter()
          .flatten()
          .any(|&p| p as u128 > list.len() as u128)
        {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!(
              "Permute::lowlen: Required length {} is smaller than maximum {} \
               of support of ",
              list.len(),
              cycle_list.iter().flatten().max().unwrap_or(&0)
            ),
            &args[1],
            ".",
          ));
          return Ok(unevaluated(name, args));
        }
        let mut result = list.to_vec();
        for c in &cycle_list {
          let indices: Vec<usize> = c.iter().map(|&n| n as usize).collect();
          if indices.len() >= 2 {
            // Cycle (a,b,c): position a gets value from c, b from a, c from b
            let last_val = list[indices[indices.len() - 1] - 1].clone();
            for i in (1..indices.len()).rev() {
              result[indices[i] - 1] = list[indices[i - 1] - 1].clone();
            }
            result[indices[0] - 1] = last_val;
          }
        }
        return rebuild(result);
      }
    }
    if head_and_items.is_some()
      && matches!(&args[1], Expr::FunctionCall { name, args }
        if name == "Cycles" && args.len() != 1)
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Permute::perm: ",
        &args[1],
        " is not a valid permutation.",
      ));
    }
    if is_plain_atom(&args[0]) || matches!(&args[0], Expr::Association(_)) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Permute::normal: Nonatomic expression expected at position 1 in ",
        &unevaluated(name, args),
        ".",
      ));
    }
    return Ok(unevaluated(name, args));
  }

  // PermutationList[Cycles[{cycle1, cycle2, ...}]] — convert cycle notation to list form
  if name == "PermutationList" && (args.len() == 1 || args.len() == 2) {
    // A length must be a non-negative machine integer.
    if let Some(len) = args.get(1)
      && !matches!(len, Expr::Integer(n) if i64::try_from(*n).is_ok_and(|n| n >= 0))
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "PermutationList::intnm: Non-negative machine-sized integer expected \
         at position 2 in ",
        &unevaluated(name, args),
        ".",
      ));
      return Ok(unevaluated(name, args));
    }
    if let Some(cycle_list) = crate::evaluator::dispatch::valid_cycles(&args[0])
    {
      // The largest point sets the list length.
      let max_elem_wide =
        cycle_list.iter().flatten().copied().max().unwrap_or(0);
      if args.len() == 1 {
        crate::evaluator::reserve_nested_array(&[usize::try_from(
          max_elem_wide,
        )
        .unwrap_or(usize::MAX)])?;
      }
      let mut max_elem = usize::try_from(max_elem_wide).unwrap_or(usize::MAX);
      // Allow explicit length via second argument, which must cover the
      // support.
      if args.len() == 2
        && let Expr::Integer(n) = &args[1]
      {
        if *n < max_elem as i128 {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(format!(
              "PermutationList::lowlen: Required length {n} is smaller than maximum {max_elem} of support of "
            )),
            crate::syntax::MessagePiece::Expr(&args[0]),
            crate::syntax::MessagePiece::Text(".".to_string()),
          ]));
          return Ok(Expr::FunctionCall {
            name: name.into(),
            args: args.to_vec().into(),
          });
        }
        crate::evaluator::reserve_memory(
          n.unsigned_abs() * std::mem::size_of::<Expr>() as u128,
        )?;
        max_elem = *n as usize;
      }
      // Build identity permutation
      let mut perm: Vec<usize> = (0..=max_elem).collect();
      // Apply each cycle
      for c in &cycle_list {
        let indices: Vec<usize> = c.iter().map(|&n| n as usize).collect();
        if indices.len() >= 2 {
          // Cycle (a, b, c) means a->b, b->c, c->a
          let first = indices[0];
          for i in 0..indices.len() - 1 {
            perm[indices[i]] = indices[i + 1];
          }
          perm[indices[indices.len() - 1]] = first;
        }
      }
      let result: Vec<Expr> = (1..=max_elem)
        .map(|i| Expr::Integer(perm[i] as i128))
        .collect();
      return Ok(Expr::List(result.into()));
    }
    // Permutation-list input: validate it is a permutation of {1..len}, then
    // return it (optionally re-lengthed by the second argument, padding with
    // fixed points or trimming trailing ones).
    if let Expr::List(plist) = &args[0] {
      let mut vals: Vec<i128> = Vec::with_capacity(plist.len());
      let all_int = plist.iter().all(|e| {
        if let Expr::Integer(v) = e {
          vals.push(*v);
          true
        } else {
          false
        }
      });
      if all_int {
        let len = vals.len() as i128;
        let mut sorted = vals.clone();
        sorted.sort_unstable();
        let is_perm =
          sorted.iter().enumerate().all(|(i, &v)| v == i as i128 + 1);
        if !is_perm {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "PermutationList::permlist: Invalid permutation list ",
            &args[0],
            ".",
          ));
          return Ok(unevaluated(name, args));
        }
        // Largest moved position (0 for the identity).
        let support_max = (1..=len)
          .rev()
          .find(|&i| vals[(i - 1) as usize] != i)
          .unwrap_or(0);
        let n = match (args.len() == 2).then(|| &args[1]) {
          Some(Expr::Integer(n)) => {
            if *n < support_max {
              crate::emit_message(&crate::syntax::format_message_with_expr(
                &format!(
                  "PermutationList::lowlen: Required length {n} is smaller than maximum {support_max} of support of "
                ),
                &args[0],
                ".",
              ));
              return Ok(unevaluated(name, args));
            }
            *n
          }
          _ => len,
        };
        let result: Vec<Expr> = (1..=n)
          .map(|i| {
            let v = if i <= len { vals[(i - 1) as usize] } else { i };
            Expr::Integer(v)
          })
          .collect();
        return Ok(Expr::List(result.into()));
      }
    }
    return Ok(unevaluated(name, args));
  }

  // PermutationCycles[{p1, p2, ...}] — convert permutation list to cycle
  // notation. PermutationCycles[perm, h] applies the head `h` to the list of
  // every cycle, fixed points included (`h[{{1, 2}, {3}}]`).
  if name == "PermutationCycles" && (args.len() == 1 || args.len() == 2) {
    // A permutation already in cyclic form (Cycles canonicalizes itself) is
    // returned as it is; with a head it goes through its permutation list.
    if matches!(&args[0], Expr::FunctionCall { name: h, .. } if h == "Cycles") {
      if args.len() == 1 {
        // (A call that repeats a point has been reported and is none.)
        let repeats = matches!(&args[0], Expr::FunctionCall { args: c, .. }
        if matches!(c.as_slice(), [Expr::List(cycles)] if {
          let mut seen = std::collections::HashSet::new();
          cycles.iter().any(|cycle| matches!(cycle, Expr::List(points)
            if points.iter().any(|p| !seen.insert(expr_to_string(p)))))
        }));
        return Ok(if repeats {
          unevaluated(name, args)
        } else {
          args[0].clone()
        });
      }
      let list =
        evaluate_expr_to_expr(&call1("PermutationList", args[0].clone()))?;
      if matches!(&list, Expr::List(_)) {
        return evaluate_expr_to_expr(&call(
          "PermutationCycles",
          vec![list, args[1].clone()],
        ));
      }
      return Ok(unevaluated(name, args));
    }
    let with_singletons = args.len() == 2;
    if !matches!(&args[0], Expr::List(_)) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "PermutationCycles::perm: ",
        &args[0],
        " is not a valid permutation.",
      ));
      return Ok(unevaluated(name, args));
    }
    // A list has to be a genuine permutation of 1..n; a repeat used to be
    // read as the identity.
    if matches!(&args[0], Expr::List(_))
      && crate::evaluator::dispatch::list_operations::permutation_list_indices(
        "PermutationCycles",
        &args[0],
        true,
      )
      .is_none()
    {
      // A list holding anything but integers is no permutation at all.
      if matches!(&args[0], Expr::List(items)
        if items.iter().any(|i| !matches!(i, Expr::Integer(_))))
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "PermutationCycles::perm: ",
          &args[0],
          " is not a valid permutation.",
        ));
      }
      return Ok(unevaluated(name, args));
    }
    if let Expr::List(perm) = &args[0] {
      let n = perm.len();
      // Extract integer values
      let mut perm_vals: Vec<usize> = Vec::with_capacity(n);
      let mut valid = true;
      for p in perm {
        if let Expr::Integer(val) = p {
          let v = *val as usize;
          if v >= 1 && v <= n {
            perm_vals.push(v);
          } else {
            valid = false;
            break;
          }
        } else {
          valid = false;
          break;
        }
      }
      if valid && perm_vals.len() == n {
        let mut visited = vec![false; n + 1];
        let mut cycles: Vec<Expr> = Vec::new();
        for i in 1..=n {
          if !visited[i] && (with_singletons || perm_vals[i - 1] != i) {
            // Found start of a cycle
            let mut cycle = Vec::new();
            let mut j = i;
            while !visited[j] {
              visited[j] = true;
              cycle.push(Expr::Integer(j as i128));
              j = perm_vals[j - 1];
            }
            if cycle.len() >= 2 || with_singletons {
              cycles.push(Expr::List(cycle.into()));
            }
          } else {
            visited[i] = true;
          }
        }
        if with_singletons {
          return crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
            func: Box::new(args[1].clone()),
            args: vec![Expr::List(cycles.into())],
          });
        }
        return Ok(call1("Cycles", Expr::List(cycles.into())));
      }
    }
    return Ok(unevaluated(name, args));
  }

  // PermutationReplace[expr, perm] — replace each point by its image under perm.
  // perm may be Cycles[{...}] or a permutation list {p1, p2, ...}.
  if name == "PermutationReplace" && args.len() == 2 {
    // A list of permutations {Cycles[…], …}: apply each to the point/list and
    // return the list of results (PermutationReplace[e, {p1, …}] threads over
    // the permutations). Integer permutation-lists are handled below as a
    // single permutation, so only an all-Cycles list takes this branch.
    if let Expr::List(perms) = &args[1]
      && !perms.is_empty()
      && perms.iter().all(
        |p| matches!(p, Expr::FunctionCall { name: h, .. } if h == "Cycles"),
      )
    {
      let results: Vec<Expr> = perms
        .iter()
        .map(|p| {
          evaluate_expr_to_expr(&call(
            "PermutationReplace",
            vec![args[0].clone(), p.clone()],
          ))
          .unwrap_or_else(|_| args[0].clone())
        })
        .collect();
      // (One that is no permutation keeps the whole call.)
      let stuck = |e: &Expr| {
        matches!(e, Expr::FunctionCall { name: h, .. }
          if h == "PermutationReplace")
      };
      if !stuck(&args[0]) && results.iter().any(stuck) {
        return Ok(unevaluated(name, args));
      }
      return Ok(Expr::List(results.into()));
    }
    // Build the image map: point -> image. Points absent from the map are fixed.
    let mut images: std::collections::HashMap<i128, i128> =
      std::collections::HashMap::new();
    let mut valid_perm = false;
    match &args[1] {
      Expr::FunctionCall {
        name: cname,
        args: cargs,
      } if cname == "Cycles"
        && cargs.len() == 1
        && matches!(&cargs[0], Expr::List(_)) =>
      {
        if let Expr::List(cycle_list) = &cargs[0] {
          valid_perm = true;
          for cycle in cycle_list {
            if let Expr::List(c) = cycle {
              let indices: Vec<i128> = c
                .iter()
                .filter_map(|e| {
                  if let Expr::Integer(n) = e {
                    Some(*n)
                  } else {
                    None
                  }
                })
                .collect();
              if indices.len() != c.len() {
                valid_perm = false;
                break;
              }
              if indices.len() >= 2 {
                for i in 0..indices.len() - 1 {
                  valid_perm &=
                    images.insert(indices[i], indices[i + 1]).is_none();
                }
                valid_perm &= images
                  .insert(indices[indices.len() - 1], indices[0])
                  .is_none();
              }
            } else {
              valid_perm = false;
              break;
            }
          }
        }
      }
      Expr::List(perm) => {
        let mut points: Vec<i128> = perm
          .iter()
          .filter_map(|p| match p {
            Expr::Integer(n) => Some(*n),
            _ => None,
          })
          .collect();
        points.sort_unstable();
        if perm.iter().any(
          |p| matches!(p, Expr::FunctionCall { name, .. } if name == "Cycles"),
        ) {
          return Ok(unevaluated(name, args));
        }
        if !perm.is_empty() && !points.into_iter().eq(1..=perm.len() as i128) {
          crate::emit_message(&crate::syntax::format_message_slots(
            "PermutationReplace::permlist: Invalid permutation list {}.",
            &[&args[1]],
          ));
          return Ok(unevaluated(name, args));
        }
        valid_perm = true;
        for (i, p) in perm.iter().enumerate() {
          if let Expr::Integer(val) = p {
            images.insert((i + 1) as i128, *val);
          } else {
            valid_perm = false;
            break;
          }
        }
      }
      _ => {}
    }

    if valid_perm {
      // Map a single expr: integers get their image (default: identity);
      // lists are mapped element-wise (recursively); other exprs unchanged.
      fn map_point(
        e: &Expr,
        images: &std::collections::HashMap<i128, i128>,
      ) -> Expr {
        match e {
          Expr::Integer(n) => Expr::Integer(*images.get(n).unwrap_or(n)),
          Expr::List(items) => {
            Expr::List(items.iter().map(|it| map_point(it, images)).collect())
          }
          other => other.clone(),
        }
      }
      return Ok(map_point(&args[0], &images));
    }
    return Ok(unevaluated(name, args));
  }

  // The size of an integer-parameterized graph family must be a
  // machine-sized integer in range; anything else numeric draws the
  // family's message and stays unevaluated. (Unchecked, a negative or
  // non-machine size reached the builders below as a wrapped-around
  // `usize` and aborted on allocation.)
  if let Some(message) = graph_family_size_message(name, args) {
    crate::emit_message(&message);
    return Ok(unevaluated(name, args));
  }
  // A size that is valid but describes more vertices and edges than fit in
  // memory fails before anything is built.
  if let Some(parts) = graph_family_part_count(name, args) {
    crate::evaluator::reserve_memory(
      parts.saturating_mul(std::mem::size_of::<Expr>() as u128),
    )?;
  }

  // A named graph family with trailing options (`StarGraph[5, ImageSize ->
  // 300]`) is the graph its other arguments build, carrying the options.
  // (KaryTree, CompleteKaryTree, HararyGraph, HypercubeGraph and
  // PetersenGraph read their options themselves: they shape the layout.)
  if matches!(
    name,
    "CompleteGraph"
      | "CycleGraph"
      | "GridGraph"
      | "TorusGraph"
      | "StarGraph"
      | "WheelGraph"
      | "CirculantGraph"
      | "TuranGraph"
      | "DeBruijnGraph"
      | "ButterflyGraph"
      | "KnightTourGraph"
      | "PathGraph"
  ) && let Some(first_option) = args
    .iter()
    .position(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    && first_option > 0
    && args[first_option..]
      .iter()
      .all(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
  {
    let graph = evaluate_function_call_ast(name, &args[..first_option])?;
    let Expr::FunctionCall {
      name: graph_head,
      args: graph_args,
    } = &graph
    else {
      return Ok(unevaluated(name, args));
    };
    if graph_head != "Graph" || !(2..=3).contains(&graph_args.len()) {
      return Ok(unevaluated(name, args));
    }
    let mut options: Vec<Expr> = match graph_args.get(2) {
      Some(Expr::List(own)) => own.to_vec(),
      Some(_) => return Ok(unevaluated(name, args)),
      None => Vec::new(),
    };
    options.extend(args[first_option..].iter().cloned());
    let mut new_args = vec![graph_args[0].clone(), graph_args[1].clone()];
    new_args.extend(options);
    return Ok(call("Graph", new_args));
  }

  // RelationGraph[f, {v1, ..., vn}, opts...] → Graph whose edge i->j exists
  // whenever f[vi, vj] evaluates to True. The graph is undirected when the
  // relation is symmetric over every pair (f[vi,vj] == f[vj,vi]), otherwise
  // directed. Self-loops are included when f[vi, vi] is True.
  if name == "RelationGraph" && args.len() >= 2 {
    if let Expr::List(verts) = &args[1] {
      let f = &args[0];
      let vertices: Vec<Expr> = verts.to_vec();
      let n = vertices.len();

      // rel[i][j] = whether f[vi, vj] is True.
      let mut rel = vec![vec![false; n]; n];
      for i in 0..n {
        for j in 0..n {
          let res = crate::functions::list_helpers_ast::apply_func_to_two_args(
            f,
            &vertices[i],
            &vertices[j],
          )?;
          rel[i][j] = matches!(&res, Expr::Identifier(s) if s == "True");
        }
      }

      // Symmetric iff rel[i][j] == rel[j][i] for all i < j.
      let mut symmetric = true;
      'sym: for i in 0..n {
        for j in (i + 1)..n {
          if rel[i][j] != rel[j][i] {
            symmetric = false;
            break 'sym;
          }
        }
      }

      let mut edges = Vec::new();
      if symmetric {
        // One undirected edge per unordered pair (i <= j) where the relation holds.
        for i in 0..n {
          for j in i..n {
            if rel[i][j] {
              edges.push(call(
                "UndirectedEdge",
                vec![vertices[i].clone(), vertices[j].clone()],
              ));
            }
          }
        }
      } else {
        // One directed edge per ordered pair (i, j) where the relation holds.
        for i in 0..n {
          for j in 0..n {
            if rel[i][j] {
              edges.push(call(
                "DirectedEdge",
                vec![vertices[i].clone(), vertices[j].clone()],
              ));
            }
          }
        }
      }

      let opts: Vec<Expr> = args[2..]
        .iter()
        .filter(|a| matches!(a, Expr::Rule { .. }))
        .cloned()
        .collect();
      let mut graph_args =
        vec![Expr::List(vertices.into()), Expr::List(edges.into())];
      if !opts.is_empty() {
        graph_args.push(Expr::List(opts.into()));
      }
      return Ok(call("Graph", graph_args));
    }
    return Ok(unevaluated(name, args));
  }

  // CompleteGraph[n] → Graph[{1,...,n}, {UndirectedEdge[i,j] for all i<j}]
  if name == "CompleteGraph" && !args.is_empty() {
    if let Expr::Integer(n) = &args[0] {
      let n = *n as usize;
      let vertices: Vec<Expr> =
        (1..=n).map(|i| Expr::Integer(i as i128)).collect();
      let mut edges = Vec::new();
      for i in 1..=n {
        for j in (i + 1)..=n {
          edges.push(call(
            "UndirectedEdge",
            vec![Expr::Integer(i as i128), Expr::Integer(j as i128)],
          ));
        }
      }
      // Wolfram draws K4 as a triangle around its center, every other
      // complete graph as a regular polygon.
      let layout = if n == 4 {
        str_expr("StarEmbedding")
      } else {
        layout_with("CircularEmbedding", "OptimalOrder", id_expr("False"))
      };
      return Ok(graph_with_layout(vertices, edges, layout));
    }
    // CompleteGraph[{n1, ..., nk}] → complete k-partite graph: vertices
    // partitioned into groups of the given sizes, with an edge between every
    // pair of vertices in *different* groups. A single-element list {n} is the
    // ordinary complete graph K_n (matching wolframscript).
    if let Expr::List(parts) = &args[0] {
      let sizes: Option<Vec<usize>> = parts
        .iter()
        .map(|p| match p {
          Expr::Integer(n) if *n >= 0 => Some(*n as usize),
          _ => None,
        })
        .collect();
      if let Some(sizes) = sizes
        && !sizes.is_empty()
      {
        let total: usize = sizes.iter().sum();
        let vertices: Vec<Expr> =
          (1..=total).map(|i| Expr::Integer(i as i128)).collect();
        // part_of[v] = index of the group containing 1-indexed vertex v.
        let single_part = sizes.len() == 1;
        let mut part_of = vec![0usize; total + 1];
        let mut v = 1;
        for (pi, &sz) in sizes.iter().enumerate() {
          for _ in 0..sz {
            part_of[v] = pi;
            v += 1;
          }
        }
        let mut edges = Vec::new();
        for i in 1..=total {
          for j in (i + 1)..=total {
            // K_n for a single part; otherwise only cross-part edges.
            if single_part || part_of[i] != part_of[j] {
              edges.push(call(
                "UndirectedEdge",
                vec![Expr::Integer(i as i128), Expr::Integer(j as i128)],
              ));
            }
          }
        }
        let mut opts: Vec<Expr> = args[1..]
          .iter()
          .filter(|a| matches!(a, Expr::Rule { .. }))
          .cloned()
          .collect();
        if !single_part {
          opts.insert(
            0,
            rule_expr(
              id_expr("GraphLayout"),
              layout_with(
                "MultipartiteLayout",
                "VertexPartition",
                int_list(&sizes),
              ),
            ),
          );
        }
        let mut graph_args =
          vec![Expr::List(vertices.into()), Expr::List(edges.into())];
        if !opts.is_empty() {
          graph_args.push(Expr::List(opts.into()));
        }
        return Ok(call("Graph", graph_args));
      }
    }
    return Ok(unevaluated(name, args));
  }

  // CycleGraph[n, opts...] → cycle graph: vertices 1..n with edges 1-2, 2-3, ..., n-1.
  if name == "CycleGraph"
    && !args.is_empty()
    && let Expr::Integer(n) = &args[0]
  {
    let n = *n as usize;
    if n >= 1 {
      let vertices: Vec<Expr> =
        (1..=n).map(|i| Expr::Integer(i as i128)).collect();
      // wolframscript lists the cycle edges in sorted order:
      // {1-2, 1-n, 2-3, 3-4, ...}. The construction is literal, so
      // CycleGraph[1] has a self-loop and CycleGraph[2] a doubled edge.
      let mut pairs: Vec<(usize, usize)> = Vec::new();
      for i in 1..n {
        pairs.push((i, i + 1));
      }
      pairs.push((1, n));
      pairs.sort_unstable();
      let edges: Vec<Expr> = pairs
        .into_iter()
        .map(|(a, b)| {
          call(
            "UndirectedEdge",
            vec![Expr::Integer(a as i128), Expr::Integer(b as i128)],
          )
        })
        .collect();
      return Ok(graph_with_layout(
        vertices,
        edges,
        str_expr("CircularEmbedding"),
      ));
    }
  }

  // GridGraph[{m, n}] → m×n grid: vertices 1..m*n in row-major order.
  // For each v: if not in last column emit v—(v+1); if not in last row emit v—(v+m).
  if name == "GridGraph"
    && args.len() == 1
    && let Expr::List(dims) = &args[0]
    && dims.len() == 2
    && let (Expr::Integer(mc), Expr::Integer(nc)) = (&dims[0], &dims[1])
  {
    let m = *mc as usize;
    let n = *nc as usize;
    if m >= 1 && n >= 1 {
      let total = m * n;
      let vertices: Vec<Expr> =
        (1..=total).map(|i| Expr::Integer(i as i128)).collect();
      let mut edges = Vec::new();
      for v in 1..=total {
        let col = ((v - 1) % m) + 1;
        let row = ((v - 1) / m) + 1;
        if col < m {
          let edge =
            vec![Expr::Integer(v as i128), Expr::Integer((v + 1) as i128)];
          edges.push(call("UndirectedEdge", edge));
        }
        if row < n {
          let edge =
            vec![Expr::Integer(v as i128), Expr::Integer((v + m) as i128)];
          edges.push(call("UndirectedEdge", edge));
        }
      }
      return Ok(graph_with_layout(
        vertices,
        edges,
        layout_with("GridEmbedding", "Dimension", int_list(&[m, n])),
      ));
    }
  }

  // TorusGraph[{n1, …, nk}] → the k-dimensional torus graph, i.e. the
  // Cartesian product of cycles C_{n1} □ … □ C_{nk}. Vertices 1..(∏ ni) are
  // laid out row-major (the first dimension is outermost); each vertex emits a
  // forward edge in every dimension, wrapping around, in vertex-then-dimension
  // order — reproducing wolframscript's EdgeList exactly (including the double
  // edges a size-2 dimension produces).
  if name == "TorusGraph"
    && args.len() == 1
    && let Expr::List(dims) = &args[0]
    && !dims.is_empty()
    && dims
      .iter()
      .all(|d| matches!(d, Expr::Integer(n) if *n >= 1))
  {
    let sizes: Vec<usize> = dims
      .iter()
      .map(|d| match d {
        Expr::Integer(n) => *n as usize,
        _ => unreachable!("guarded above"),
      })
      .collect();
    let k = sizes.len();
    let total: usize = sizes.iter().product();
    // strides[d] = product of the sizes after dimension d.
    let mut strides = vec![1usize; k];
    for d in (0..k.saturating_sub(1)).rev() {
      strides[d] = strides[d + 1] * sizes[d + 1];
    }
    let vertices: Vec<Expr> =
      (1..=total).map(|i| Expr::Integer(i as i128)).collect();
    let mut edges = Vec::new();
    for v in 1..=total {
      let idx0 = v - 1;
      for d in 0..k {
        let coord_d = (idx0 / strides[d]) % sizes[d];
        let neighbor0 = if coord_d + 1 < sizes[d] {
          idx0 + strides[d]
        } else {
          idx0 - coord_d * strides[d]
        };
        let edge = vec![
          Expr::Integer(v as i128),
          Expr::Integer((neighbor0 + 1) as i128),
        ];
        edges.push(call("UndirectedEdge", edge));
      }
    }
    return Ok(call(
      "Graph",
      vec![Expr::List(vertices.into()), Expr::List(edges.into())],
    ));
  }

  // StarGraph[n] → star graph with 1 center vertex connected to n-1 outer vertices
  if name == "StarGraph"
    && args.len() == 1
    && let Expr::Integer(n) = &args[0]
  {
    let n = *n as usize;
    if n >= 2 {
      let vertices: Vec<Expr> =
        (1..=n).map(|i| Expr::Integer(i as i128)).collect();
      let edges: Vec<Expr> = (2..=n)
        .map(|i| {
          call(
            "UndirectedEdge",
            vec![Expr::Integer(1), Expr::Integer(i as i128)],
          )
        })
        .collect();
      return Ok(graph_with_layout(
        vertices,
        edges,
        str_expr("StarEmbedding"),
      ));
    } else if n == 1 {
      return Ok(call(
        "Graph",
        vec![
          Expr::List(vec![Expr::Integer(1)].into()),
          Expr::List(vec![].into()),
        ],
      ));
    }
  }

  // WheelGraph[n] → wheel graph: hub vertex 1 connected to the rim
  // vertices 2..n, plus a cycle on the rim vertices 2..n.
  // Matches wolframscript's vertex/edge ordering, including the degenerate
  // small cases (n=2 self-loop, n=3 double edge).
  if name == "WheelGraph"
    && args.len() == 1
    && let Expr::Integer(n) = &args[0]
  {
    let n = *n as usize;
    if n >= 1 {
      let vertices: Vec<Expr> =
        (1..=n).map(|i| Expr::Integer(i as i128)).collect();
      let mk_edge = |a: usize, b: usize| {
        call(
          "UndirectedEdge",
          vec![Expr::Integer(a as i128), Expr::Integer(b as i128)],
        )
      };
      let mut edges = Vec::new();
      // Hub (vertex 1) connected to every rim vertex.
      for i in 2..=n {
        edges.push(mk_edge(1, i));
      }
      // Cycle on the rim vertices 2..n. `m` rim vertices.
      let m = n.saturating_sub(1);
      if m == 1 {
        // Single rim vertex → self-loop (CycleGraph of one vertex).
        edges.push(mk_edge(2, 2));
      } else if m == 2 {
        // Two rim vertices → double edge (CycleGraph of two vertices).
        edges.push(mk_edge(2, 3));
        edges.push(mk_edge(2, 3));
      } else if m >= 3 {
        // Canonical cycle edges, sorted lexicographically by (min, max).
        let mut cyc: Vec<(usize, usize)> = Vec::new();
        for i in 2..n {
          cyc.push((i, i + 1));
        }
        // Closing edge between the first and last rim vertices.
        cyc.push((2, n));
        cyc.sort_unstable();
        for (a, b) in cyc {
          edges.push(mk_edge(a, b));
        }
      }
      return Ok(graph_with_layout(
        vertices,
        edges,
        str_expr("StarEmbedding"),
      ));
    }
  }

  // HararyGraph[k, n] — the minimal k-connected graph on n vertices.
  // Even k = 2r: circulant graph with jumps 1..r. Odd k = 2r + 1 adds the
  // diameter jump n/2 (n even), or the (1, 1 + (n-1)/2) edge plus
  // (i, i + (n+1)/2) for i = 1..(n-1)/2 (n odd).
  if name == "HararyGraph" && args.len() >= 2 {
    // Arguments beyond position 2 must be options (rules); they only
    // affect rendering, so they are validated and ignored.
    for extra in &args[2..] {
      let is_opt = matches!(
        extra,
        Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
      );
      if !is_opt {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "HararyGraph::nonopt: Options expected (instead of ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(extra),
          crate::syntax::MessagePiece::Text(
            ") beyond position 2 in ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&unevaluated("HararyGraph", args)),
          crate::syntax::MessagePiece::Text(
            ". An option must be a rule or a list of rules.".to_string(),
          ),
        ]));
        return Ok(unevaluated("HararyGraph", args));
      }
    }
    // Positive machine-sized integers required (intpm); reals, zero, and
    // negative integers warn, symbolic arguments stay silent.
    let call_expr = unevaluated("HararyGraph", args);
    let classify = |e: &Expr| -> Option<Option<i128>> {
      // Some(Some(v)): positive integer; Some(None): invalid numeric
      // (emit intpm); None: symbolic (stay unevaluated silently)
      match e {
        Expr::Integer(v) if *v >= 1 => Some(Some(*v)),
        Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_) => Some(None),
        _ => None,
      }
    };
    let unevaluated = unevaluated("HararyGraph", args);
    let (k, n) = match (classify(&args[0]), classify(&args[1])) {
      (Some(None), _) => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("HararyGraph::intpm: Positive machine-sized integer expected at position 1 in ".to_string()),
crate::syntax::MessagePiece::Expr(&call_expr),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
        return Ok(unevaluated);
      }
      (_, Some(None)) => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("HararyGraph::intpm: Positive machine-sized integer expected at position 2 in ".to_string()),
crate::syntax::MessagePiece::Expr(&call_expr),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
        return Ok(unevaluated);
      }
      (Some(Some(k)), Some(Some(n))) => (k, n),
      _ => return Ok(unevaluated),
    };
    if k < 2 {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("HararyGraph::intg: Integer greater than 1 expected at position 1 in ".to_string()),
crate::syntax::MessagePiece::Expr(&call_expr),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
      return Ok(unevaluated);
    }
    if n <= k {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "HararyGraph::intg: Integer greater than {k} expected at position 2 in "
        )),
        crate::syntax::MessagePiece::Expr(&call_expr),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
      return Ok(unevaluated);
    }
    let (k, n) = (k as usize, n as usize);
    let mut pairs: std::collections::BTreeSet<(usize, usize)> =
      std::collections::BTreeSet::new();
    let mut add = |a: usize, b: usize| {
      if a != b {
        pairs.insert((a.min(b), a.max(b)));
      }
    };
    let r = k / 2;
    for i in 1..=n {
      for j in 1..=r {
        add(i, (i - 1 + j) % n + 1);
      }
    }
    if k % 2 == 1 {
      if n % 2 == 0 {
        for i in 1..=n {
          add(i, (i - 1 + n / 2) % n + 1);
        }
      } else {
        let half = (n - 1) / 2;
        add(1, 1 + half);
        for i in 1..=half {
          add(i, i + half + 1);
        }
      }
    }
    let vertices: Vec<Expr> =
      (1..=n).map(|i| Expr::Integer(i as i128)).collect();
    let edges: Vec<Expr> = pairs
      .into_iter()
      .map(|(a, b)| {
        call(
          "UndirectedEdge",
          vec![Expr::Integer(a as i128), Expr::Integer(b as i128)],
        )
      })
      .collect();
    return Ok(call(
      "Graph",
      vec![Expr::List(vertices.into()), Expr::List(edges.into())],
    ));
  }

  // CirculantGraph[n, {j1, j2, ...}] — circulant graph
  // CirculantGraph[n, j] or CirculantGraph[n, {j1, j2, ...}] — each vertex i
  // connects to i±j (mod n) for every jump j. Edges wrap around modularly and
  // are deduplicated by undirected pair, listed in lexicographic order.
  if name == "CirculantGraph"
    && args.len() == 2
    && let Expr::Integer(n) = &args[0]
    && matches!(&args[1], Expr::List(_) | Expr::Integer(_))
  {
    let n = *n as usize;
    let jump_vals: Vec<usize> = match &args[1] {
      Expr::List(jumps) => jumps
        .iter()
        .filter_map(|j| match j {
          Expr::Integer(v) => Some(*v as usize),
          _ => None,
        })
        .collect(),
      Expr::Integer(v) => vec![*v as usize],
      _ => unreachable!(),
    };
    let vertices: Vec<Expr> =
      (1..=n).map(|i| Expr::Integer(i as i128)).collect();
    // BTreeSet keeps edges deduplicated and in lexicographic (min, max) order.
    let mut edge_set = std::collections::BTreeSet::new();
    for i in 1..=n {
      for &j in &jump_vals {
        if n == 0 {
          continue;
        }
        let target = ((i - 1 + j) % n) + 1;
        if i != target {
          let (a, b) = if i < target { (i, target) } else { (target, i) };
          edge_set.insert((a, b));
        }
      }
    }
    let edges: Vec<Expr> = edge_set
      .into_iter()
      .map(|(a, b)| {
        call(
          "UndirectedEdge",
          vec![Expr::Integer(a as i128), Expr::Integer(b as i128)],
        )
      })
      .collect();
    return Ok(graph_with_layout(
      vertices,
      edges,
      unpacked_layout(layout_with(
        "CircularEmbedding",
        "OptimalOrder",
        id_expr("False"),
      )),
    ));
  }

  // KaryTree[n] or KaryTree[n, k] — k-ary tree with n vertices (default k=2)
  if name == "KaryTree"
    && !args.is_empty()
    && let n_positional = args
      .iter()
      .take_while(|a| !crate::syntax::is_rule_expr(a))
      .count()
    && (n_positional == 1 || n_positional == 2)
    && args[n_positional..].iter().all(crate::syntax::is_rule_expr)
    && let Expr::Integer(n) = &args[0]
  {
    let n = *n as usize;
    let tree_options = &args[n_positional..];
    let k = if n_positional == 2 {
      if let Expr::Integer(kv) = &args[1] {
        *kv as usize
      } else {
        2
      }
    } else {
      2
    };
    if n >= 1 {
      let vertices: Vec<Expr> =
        (1..=n).map(|i| Expr::Integer(i as i128)).collect();
      let mut edges = Vec::new();
      for i in 1..=n {
        for c in 0..k {
          let child = k * (i - 1) + c + 2;
          if child <= n {
            let edge =
              vec![Expr::Integer(i as i128), Expr::Integer(child as i128)];
            edges.push(call("UndirectedEdge", edge));
          }
        }
      }
      let mut graph_args =
        vec![Expr::List(vertices.into()), Expr::List(edges.into())];
      graph_args.extend(tree_options.iter().cloned());
      push_tree_layout(&mut graph_args, tree_options);
      return Ok(call("Graph", graph_args));
    }
  }

  // CompleteKaryTree[n] or CompleteKaryTree[n, k] — complete k-ary tree
  // with n levels (depth n-1, default branching factor k=2).
  if name == "CompleteKaryTree"
    && !args.is_empty()
    && let n_positional = args
      .iter()
      .take_while(|a| !crate::syntax::is_rule_expr(a))
      .count()
    && (n_positional == 1 || n_positional == 2)
    && args[n_positional..].iter().all(crate::syntax::is_rule_expr)
    && let Expr::Integer(n) = &args[0]
  {
    let n = *n;
    let tree_options = &args[n_positional..];
    let k = if n_positional == 2 {
      if let Expr::Integer(kv) = &args[1] {
        *kv
      } else {
        return Ok(unevaluated(name, args));
      }
    } else {
      2
    };
    // Both n (levels) and k (branching) must be positive integers.
    if n >= 1 && k >= 1 {
      let n = n as usize;
      let k = k as usize;
      // Total vertices for a complete k-ary tree with n levels.
      let num_vertices: usize = if k == 1 {
        n
      } else {
        // (k^n - 1) / (k - 1)
        let mut sum = 0usize;
        let mut pow = 1usize;
        for _ in 0..n {
          sum += pow;
          pow *= k;
        }
        sum
      };
      let vertices: Vec<Expr> = (1..=num_vertices)
        .map(|i| Expr::Integer(i as i128))
        .collect();
      let mut edges = Vec::new();
      for i in 1..=num_vertices {
        for c in 0..k {
          let child = k * (i - 1) + c + 2;
          if child <= num_vertices {
            let edge =
              vec![Expr::Integer(i as i128), Expr::Integer(child as i128)];
            edges.push(call("UndirectedEdge", edge));
          }
        }
      }
      let mut graph_args =
        vec![Expr::List(vertices.into()), Expr::List(edges.into())];
      graph_args.extend(tree_options.iter().cloned());
      push_tree_layout(&mut graph_args, tree_options);
      return Ok(call("Graph", graph_args));
    }
  }

  // HypercubeGraph[n, opts...] — n-dimensional hypercube graph; trailing
  // options (VertexStyle, EdgeStyle, ImageSize, ...) are Graph options.
  if name == "HypercubeGraph"
    && !args.is_empty()
    && args[1..].iter().all(crate::syntax::is_rule_expr)
    && let Expr::Integer(n) = &args[0]
  {
    let n = *n as usize;
    let num_vertices = 1usize << n; // 2^n
    let vertices: Vec<Expr> = (1..=num_vertices)
      .map(|i| Expr::Integer(i as i128))
      .collect();
    let mut edges = Vec::new();
    for i in 0..num_vertices {
      for bit in 0..n {
        let j = i ^ (1 << bit);
        if i < j {
          let edge = vec![
            Expr::Integer((i + 1) as i128),
            Expr::Integer((j + 1) as i128),
          ];
          edges.push(call("UndirectedEdge", edge));
        }
      }
    }
    let mut graph_args =
      vec![Expr::List(vertices.into()), Expr::List(edges.into())];
    graph_args.extend(args[1..].iter().cloned());
    return Ok(call("Graph", graph_args));
  }

  // TuranGraph[n, k] — complete k-partite graph with n vertices, partitions as equal as possible
  if name == "TuranGraph"
    && args.len() == 2
    && let Expr::Integer(n) = &args[0]
    && let Expr::Integer(k) = &args[1]
  {
    let n = *n as usize;
    let k = *k as usize;
    let vertices: Vec<Expr> =
      (1..=n).map(|i| Expr::Integer(i as i128)).collect();

    // Assign each vertex to a partition
    // Partition sizes: n%k partitions of ceil(n/k), rest of floor(n/k)
    let mut partition = vec![0usize; n];
    let base = n / k;
    let extra = n % k;
    let mut idx = 0;
    for p in 0..k {
      let size = base + usize::from(p < extra);
      for _ in 0..size {
        if idx < n {
          partition[idx] = p;
          idx += 1;
        }
      }
    }

    // Add edges between vertices in different partitions
    let mut edges = Vec::new();
    for i in 0..n {
      for j in (i + 1)..n {
        if partition[i] != partition[j] {
          let edge = vec![
            Expr::Integer((i + 1) as i128),
            Expr::Integer((j + 1) as i128),
          ];
          edges.push(call("UndirectedEdge", edge));
        }
      }
    }

    let sizes: Vec<usize> =
      (0..k).map(|p| base + usize::from(p < extra)).collect();
    return Ok(graph_with_layout(
      vertices,
      edges,
      layout_with("MultipartiteLayout", "VertexPartition", int_list(&sizes)),
    ));
  }

  // DeBruijnGraph[m, n] — n-dimensional De Bruijn graph with m symbols
  if name == "DeBruijnGraph"
    && args.len() == 2
    && let Expr::Integer(m) = &args[0]
    && let Expr::Integer(n) = &args[1]
  {
    // m^n vertices, each with m edges.
    let Some(num_vertices) = u32::try_from(*n)
      .ok()
      .and_then(|n| u128::try_from(*m).ok()?.checked_pow(n))
    else {
      return Err(crate::evaluator::reserve_memory(u128::MAX).unwrap_err());
    };
    crate::evaluator::reserve_memory(
      num_vertices
        .saturating_mul(*m as u128 + 1)
        .saturating_mul(64),
    )?;
    let m = *m as usize;
    let n = *n as usize;
    let num_vertices = num_vertices as usize;
    let vertices: Vec<Expr> = (1..=num_vertices)
      .map(|i| Expr::Integer(i as i128))
      .collect();

    // For each vertex v (0-indexed), successors are: (v % m^(n-1)) * m + c for c in 0..m
    let shift = m.pow((n as u32).saturating_sub(1));
    let mut edges = Vec::new();
    for v in 0..num_vertices {
      let base = (v % shift) * m;
      for c in 0..m {
        let w = base + c;
        let edge = vec![
          Expr::Integer((v + 1) as i128),
          Expr::Integer((w + 1) as i128),
        ];
        edges.push(call("DirectedEdge", edge));
      }
    }

    return Ok(call(
      "Graph",
      vec![Expr::List(vertices.into()), Expr::List(edges.into())],
    ));
  }

  // RecurrenceFilter[tf, data] for a single-input single-output sampled
  // TransferFunctionModel n(z)/d(z): the recurrence of its coefficients in
  // powers of z^-1, {{a0, …, an}, {b0, …, bn}} from the highest power down.
  if name == "RecurrenceFilter"
    && matches!(args.len(), 2 | 3)
    && let Expr::FunctionCall {
      name: model,
      args: margs,
    } = &args[0]
    && model == "TransferFunctionModel"
    && margs.len() >= 2
    && let Expr::List(parts) = &margs[0]
    && parts.len() == 2
    && let (Expr::List(nums), Expr::List(dens)) = (&parts[0], &parts[1])
    && let ([Expr::List(num_row)], [Expr::List(den_row)]) =
      (nums.as_slice(), dens.as_slice())
    && let ([num], [den]) = (num_row.as_slice(), den_row.as_slice())
  {
    let var = margs[1].clone();
    let coefficients = |p: &Expr| -> Result<Vec<Expr>, InterpreterError> {
      let list = crate::evaluator::evaluate_function_call_ast(
        "CoefficientList",
        &[p.clone(), var.clone()],
      )?;
      Ok(match &list {
        Expr::List(c) => c.to_vec(),
        _ => Vec::new(),
      })
    };
    let (n_coeffs, d_coeffs) = (coefficients(num)?, coefficients(den)?);
    if !d_coeffs.is_empty() && n_coeffs.len() <= d_coeffs.len() {
      let order = d_coeffs.len();
      let a: Vec<Expr> = d_coeffs.into_iter().rev().collect();
      let mut b: Vec<Expr> = vec![Expr::Integer(0); order - n_coeffs.len()];
      b.extend(n_coeffs.into_iter().rev());
      let mut filter = args.to_vec();
      filter[0] =
        Expr::List(vec![Expr::List(a.into()), Expr::List(b.into())].into());
      return crate::evaluator::evaluate_function_call_ast(
        "RecurrenceFilter",
        &filter,
      );
    }
  }

  // RecurrenceFilter[{{a0, a1, ...}, {b0, b1, ...}}, data] → IIR filter; a
  // third argument lists the outputs before the first one, latest first.
  if name == "RecurrenceFilter"
    && (args.len() == 2 || args.len() == 3 && matches!(args[1], Expr::List(_)))
    && let Expr::List(coeffs) = &args[0]
    && coeffs.len() == 2
    && let (Expr::List(a_coeffs), Expr::List(b_coeffs)) =
      (&coeffs[0], &coeffs[1])
    && !a_coeffs.is_empty()
  {
    // Image input: apply the filter along rows, then along columns,
    // per channel. The result preserves dimensions, channels, and
    // image_type.
    if let Expr::Image {
      color_space: _,
      display_size: _,
      width,
      height,
      channels,
      data,
      image_type,
    } = &args[1]
    {
      let w = *width as usize;
      let h = *height as usize;
      let ch = *channels as usize;
      let a_floats: Vec<f64> = a_coeffs
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
          InterpreterError::EvaluationError(
            "RecurrenceFilter: a-coefficients must be numeric for an Image input"
              .into(),
          )
        })?;
      let b_floats: Vec<f64> = b_coeffs
        .iter()
        .map(crate::functions::math_ast::try_eval_to_f64)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
          InterpreterError::EvaluationError(
            "RecurrenceFilter: b-coefficients must be numeric for an Image input"
              .into(),
          )
        })?;
      let filter_1d = |seq: &[f64]| -> Vec<f64> {
        let n = seq.len();
        let mut out = vec![0.0_f64; n];
        for i in 0..n {
          let mut s = 0.0;
          for (j, bj) in b_floats.iter().enumerate() {
            if i >= j {
              s += bj * seq[i - j];
            }
          }
          for (k, ak) in a_floats.iter().enumerate().skip(1) {
            if i >= k {
              s -= ak * out[i - k];
            }
          }
          out[i] = s / a_floats[0];
        }
        out
      };
      let mut tmp = data.as_ref().clone();
      // Row pass.
      for c_idx in 0..ch {
        let mut row_buf = vec![0.0; w];
        for y in 0..h {
          for x in 0..w {
            row_buf[x] = tmp[(y * w + x) * ch + c_idx];
          }
          let filtered = filter_1d(&row_buf);
          for x in 0..w {
            tmp[(y * w + x) * ch + c_idx] = filtered[x];
          }
        }
      }
      // Column pass.
      for c_idx in 0..ch {
        let mut col_buf = vec![0.0; h];
        for x in 0..w {
          for y in 0..h {
            col_buf[y] = tmp[(y * w + x) * ch + c_idx];
          }
          let filtered = filter_1d(&col_buf);
          for y in 0..h {
            tmp[(y * w + x) * ch + c_idx] = filtered[y];
          }
        }
      }
      return Ok(Expr::Image {
        color_space: None,
        display_size: None,
        width: *width,
        height: *height,
        channels: *channels,
        data: std::sync::Arc::new(tmp),
        image_type: *image_type,
      });
    }

    // List input: filter along the flat sequence.
    let Expr::List(data) = &args[1] else {
      return Ok(unevaluated("RecurrenceFilter", args));
    };
    let earlier: &[Expr] = match args.get(2) {
      None => &[],
      Some(Expr::List(values)) => values,
      Some(other) => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "RecurrenceFilter::init: Expecting a real number instead of ",
          other,
          ".",
        ));
        return Ok(unevaluated("RecurrenceFilter", args));
      }
    };
    // y[n] = (sum_j b[j]*x[n-j] - sum_i(i>0) a[i]*y[n-i]) / a[0]
    let n = data.len();
    let mut output: Vec<Expr> = Vec::with_capacity(n);
    for i in 0..n {
      let mut sum = Expr::Integer(0);
      for (j, bj) in b_coeffs.iter().enumerate() {
        if i >= j {
          let term = times2(bj.clone(), data[i - j].clone());
          sum = plus2(sum, term);
        }
      }
      for (k, ak) in a_coeffs.iter().enumerate().skip(1) {
        let before = if i >= k {
          Some(&output[i - k])
        } else {
          earlier.get(k - i - 1)
        };
        if let Some(value) = before {
          sum = minus2(sum, times2(ak.clone(), value.clone()));
        }
      }
      let result = div2(sum, a_coeffs[0].clone());
      output.push(evaluate_expr_to_expr(&result)?);
    }
    return Ok(Expr::List(output.into()));
  }

  // CantorMesh[n]    → 1D Cantor set MeshRegion (Lines)
  // CantorMesh[n, d] → d-dimensional Cantor set MeshRegion
  if name == "CantorMesh" && (args.len() == 1 || args.len() == 2) {
    use crate::syntax::MessagePiece;
    // The step is a non-negative machine integer, the dimension 1, 2 or 3.
    let n = match &args[0] {
      Expr::Integer(n) if (0..=i64::MAX as i128).contains(n) => *n as u64,
      _ => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(
            "CantorMesh::intnm: Non-negative machine-sized integer expected \
             at position 1 in "
              .into(),
          ),
          MessagePiece::Expr(&unevaluated(name, args)),
          MessagePiece::Text(".".into()),
        ]));
        return Ok(unevaluated(name, args));
      }
    };
    let d = match args.get(1) {
      None => 1,
      Some(Expr::Integer(d)) if (1..=3).contains(d) => *d as usize,
      Some(_) => {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(
            "CantorMesh::intp: Dimension 1, 2 or 3 expected at position 2 in "
              .into(),
          ),
          MessagePiece::Expr(&unevaluated(name, args)),
          MessagePiece::Text(".".into()),
        ]));
        return Ok(unevaluated(name, args));
      }
    };
    // 2^n intervals on each axis, each cell of the product kept.
    let cells = 2u128.checked_pow(n.min(127) as u32).unwrap_or(u128::MAX);
    crate::evaluator::reserve_memory(
      cells
        .saturating_pow(d as u32)
        .saturating_mul(16 * d as u128),
    )?;
    let n = n as usize;

    // 1D Cantor intervals at step n.
    let mut segments: Vec<(f64, f64)> = vec![(0.0, 1.0)];
    for _ in 0..n {
      let mut new_segs = Vec::with_capacity(segments.len() * 2);
      for (a, b) in &segments {
        let third = (b - a) / 3.0;
        new_segs.push((*a, a + third));
        new_segs.push((a + 2.0 * third, *b));
      }
      segments = new_segs;
    }

    if d == 1 {
      let mut points: Vec<f64> = Vec::new();
      for (a, b) in &segments {
        points.push(*a);
        points.push(*b);
      }
      let vertex_exprs: Vec<Expr> = points
        .iter()
        .map(|x| Expr::List(vec![Expr::Real(*x)].into()))
        .collect();
      let line_pairs: Vec<Expr> = (0..segments.len())
        .map(|i| {
          Expr::List(
            vec![
              Expr::Integer((2 * i + 1) as i128),
              Expr::Integer((2 * i + 2) as i128),
            ]
            .into(),
          )
        })
        .collect();
      return Ok(call(
        "MeshRegion",
        vec![
          Expr::List(vertex_exprs.into()),
          Expr::List(vec![call1("Line", Expr::List(line_pairs.into()))].into()),
        ],
      ));
    }

    // d = 2, 3: the vertices are the grid of all interval endpoints (the
    // first axis outermost), the cells the products of the intervals in the
    // same order: quadrilaterals and hexahedra, corners counterclockwise
    // from the lower-left (and below before above).
    let mut coords: Vec<f64> = Vec::with_capacity(segments.len() * 2);
    for (a, b) in &segments {
      coords.push(*a);
      coords.push(*b);
    }
    // The intervals are disjoint and in order, so their endpoints are
    // already distinct and sorted.
    let nc = coords.len();
    let real = |v: &[usize]| {
      Expr::List(v.iter().map(|&i| Expr::Real(coords[i])).collect())
    };
    // 1-based position of a grid vertex.
    let pos = |ix: &[usize]| -> Expr {
      Expr::Integer(ix.iter().fold(0usize, |acc, &i| acc * nc + i) as i128 + 1)
    };
    let seg_indices: Vec<(usize, usize)> =
      (0..segments.len()).map(|i| (2 * i, 2 * i + 1)).collect();
    let (vertices, cells, head): (Vec<Expr>, Vec<Expr>, &str) = if d == 2 {
      let vertices = (0..nc)
        .flat_map(|x| (0..nc).map(move |y| [x, y]))
        .map(|v| real(&v))
        .collect();
      let mut cells = Vec::with_capacity(seg_indices.len().pow(2));
      for &(x0, x1) in &seg_indices {
        for &(y0, y1) in &seg_indices {
          cells.push(Expr::List(
            vec![
              pos(&[x0, y0]),
              pos(&[x1, y0]),
              pos(&[x1, y1]),
              pos(&[x0, y1]),
            ]
            .into(),
          ));
        }
      }
      (vertices, cells, "Polygon")
    } else {
      let vertices = (0..nc)
        .flat_map(|x| {
          (0..nc).flat_map(move |y| (0..nc).map(move |z| [x, y, z]))
        })
        .map(|v| real(&v))
        .collect();
      let mut cells = Vec::with_capacity(seg_indices.len().pow(3));
      for &(x0, x1) in &seg_indices {
        for &(y0, y1) in &seg_indices {
          for &(z0, z1) in &seg_indices {
            cells.push(Expr::List(
              vec![
                pos(&[x0, y0, z0]),
                pos(&[x1, y0, z0]),
                pos(&[x1, y1, z0]),
                pos(&[x0, y1, z0]),
                pos(&[x0, y0, z1]),
                pos(&[x1, y0, z1]),
                pos(&[x1, y1, z1]),
                pos(&[x0, y1, z1]),
              ]
              .into(),
            ));
          }
        }
      }
      (vertices, cells, "Hexahedron")
    };
    return Ok(call(
      "MeshRegion",
      vec![
        Expr::List(vertices.into()),
        Expr::List(vec![call1(head, Expr::List(cells.into()))].into()),
      ],
    ));
  }

  // ArrayMesh takes a rectangular array (`inv` otherwise); one without a
  // nonzero cell is the empty region of its depth.
  if name == "ArrayMesh" && args.len() == 1 {
    let is_array = matches!(
      evaluate_expr_to_expr(&call1("ArrayQ", args[0].clone()))?,
      Expr::Identifier(ref t) if t == "True"
    );
    if !is_array {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "ArrayMesh::inv: The argument ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[0]),
        crate::syntax::MessagePiece::Text(" in ".to_string()),
        crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
        crate::syntax::MessagePiece::Text(" is not a valid array.".to_string()),
      ]));
      return Ok(unevaluated(name, args));
    }
    fn any_nonzero(e: &Expr) -> bool {
      match e {
        Expr::List(items) => items.iter().any(any_nonzero),
        Expr::Integer(0) => false,
        Expr::Real(x) => *x != 0.0,
        _ => true,
      }
    }
    if !any_nonzero(&args[0]) {
      let depth = evaluate_expr_to_expr(&call1("ArrayDepth", args[0].clone()))?;
      return Ok(call1("EmptyRegion", depth));
    }
  }

  // ArrayMesh[vec] → MeshRegion from a binary 1D array (Lines)
  if name == "ArrayMesh"
    && args.len() == 1
    && let Expr::List(cells) = &args[0]
    && cells.iter().all(|c| matches!(c, Expr::Integer(_)))
  {
    let bits: Vec<bool> = cells
      .iter()
      .map(|c| !matches!(c, Expr::Integer(0)))
      .collect();
    if bits.iter().all(|b| !*b) {
      return Ok(call1("EmptyRegion", Expr::Integer(1)));
    }
    // Collect needed vertex positions (endpoints of any non-zero cell).
    let mut needed: std::collections::BTreeSet<i64> =
      std::collections::BTreeSet::new();
    for (i, &b) in bits.iter().enumerate() {
      if b {
        needed.insert(i as i64);
        needed.insert(i as i64 + 1);
      }
    }
    let vertex_list: Vec<i64> = needed.into_iter().collect();
    let position_for: std::collections::HashMap<i64, usize> = vertex_list
      .iter()
      .enumerate()
      .map(|(i, &v)| (v, i + 1))
      .collect();
    let vertex_exprs: Vec<Expr> = vertex_list
      .iter()
      .map(|&v| Expr::List(vec![Expr::Real(v as f64)].into()))
      .collect();
    let mut line_pairs: Vec<Expr> = Vec::new();
    for (i, &b) in bits.iter().enumerate() {
      if b {
        let a = position_for[&(i as i64)];
        let c = position_for[&(i as i64 + 1)];
        line_pairs.push(Expr::List(
          vec![Expr::Integer(a as i128), Expr::Integer(c as i128)].into(),
        ));
      }
    }
    return Ok(call(
      "MeshRegion",
      vec![
        Expr::List(vertex_exprs.into()),
        Expr::List(vec![call1("Line", Expr::List(line_pairs.into()))].into()),
      ],
    ));
  }

  // ArrayMesh[matrix] → MeshRegion from a binary 2D array
  if name == "ArrayMesh"
    && args.len() == 1
    && let Expr::List(rows) = &args[0]
  {
    let nrows = rows.len();
    if nrows == 0 {
      return Ok(unevaluated("ArrayMesh", args));
    }
    // Parse the matrix
    let mut matrix: Vec<Vec<bool>> = Vec::new();
    let mut ncols = 0usize;
    for row in rows {
      if let Expr::List(cols) = row {
        if ncols == 0 {
          ncols = cols.len();
        }
        let row_vals: Vec<bool> = cols
          .iter()
          .map(|e| !matches!(e, Expr::Integer(0)))
          .collect();
        matrix.push(row_vals);
      } else {
        return Ok(unevaluated("ArrayMesh", args));
      }
    }

    // Collect vertices: process columns left-to-right, within each column rows bottom-to-top
    // Each cell corner is (x_left/x_right, y_bottom/y_top) added as BL, TL, BR, TR
    let mut vertices: Vec<(f64, f64)> = Vec::new();
    let mut vertex_index =
      std::collections::HashMap::<(i64, i64), usize>::new();

    let add_vertex =
      |x: i64,
       y: i64,
       vertices: &mut Vec<(f64, f64)>,
       index: &mut std::collections::HashMap<(i64, i64), usize>|
       -> usize {
        if let Some(&idx) = index.get(&(x, y)) {
          idx
        } else {
          let idx = vertices.len() + 1; // 1-indexed
          vertices.push((x as f64, y as f64));
          index.insert((x, y), idx);
          idx
        }
      };

    // Phase 1: collect vertices in the right order
    for col in 0..ncols {
      for row in (0..nrows).rev() {
        if matrix[row][col] {
          let y_bottom = (nrows - 1 - row) as i64;
          let y_top = y_bottom + 1;
          let x_left = col as i64;
          let x_right = x_left + 1;
          // BL, TL, BR, TR order
          add_vertex(x_left, y_bottom, &mut vertices, &mut vertex_index);
          add_vertex(x_left, y_top, &mut vertices, &mut vertex_index);
          add_vertex(x_right, y_bottom, &mut vertices, &mut vertex_index);
          add_vertex(x_right, y_top, &mut vertices, &mut vertex_index);
        }
      }
    }

    // Phase 2: create polygons in row-major order (top-to-bottom, left-to-right)
    let mut polygons: Vec<Expr> = Vec::new();
    for row in 0..nrows {
      for col in 0..ncols {
        if matrix[row][col] {
          let y_bottom = (nrows - 1 - row) as i64;
          let y_top = y_bottom + 1;
          let x_left = col as i64;
          let x_right = x_left + 1;
          // CCW: BR, TR, TL, BL
          let br = vertex_index[&(x_right, y_bottom)];
          let tr = vertex_index[&(x_right, y_top)];
          let tl = vertex_index[&(x_left, y_top)];
          let bl = vertex_index[&(x_left, y_bottom)];
          polygons.push(Expr::List(
            vec![
              Expr::Integer(br as i128),
              Expr::Integer(tr as i128),
              Expr::Integer(tl as i128),
              Expr::Integer(bl as i128),
            ]
            .into(),
          ));
        }
      }
    }

    // Build MeshRegion[vertices, {Polygon[polygons]}]
    let vertex_exprs: Vec<Expr> = vertices
      .iter()
      .map(|(x, y)| Expr::List(vec![Expr::Real(*x), Expr::Real(*y)].into()))
      .collect();

    return Ok(call(
      "MeshRegion",
      vec![
        Expr::List(vertex_exprs.into()),
        Expr::List(vec![call1("Polygon", Expr::List(polygons.into()))].into()),
      ],
    ));
  }

  if name == "FindDistributionParameters" {
    return crate::functions::math_ast::find_distribution_parameters_ast(args);
  }
  if name == "EstimatedDistribution" {
    return crate::functions::math_ast::estimated_distribution_ast(args);
  }

  // ParameterMixtureDistribution[
  //   BinomialDistribution[n, p],
  //   Distributed[p, BetaDistribution[α, β]]]
  // → BetaBinomialDistribution[α, β, n]
  if name == "ParameterMixtureDistribution"
    && args.len() == 2
    && let Expr::FunctionCall {
      name: dist_name,
      args: dist_args,
    } = &args[0]
    && dist_name == "BinomialDistribution"
    && dist_args.len() == 2
    && let Expr::FunctionCall {
      name: mix_name,
      args: mix_args,
    } = &args[1]
    && mix_name == "Distributed"
    && mix_args.len() == 2
    && let Expr::FunctionCall {
      name: param_dist_name,
      args: param_dist_args,
    } = &mix_args[1]
    && param_dist_name == "BetaDistribution"
    && param_dist_args.len() == 2
    && expr_to_string(&mix_args[0]) == expr_to_string(&dist_args[1])
  {
    return Ok(call(
      "BetaBinomialDistribution",
      vec![
        param_dist_args[0].clone(),
        param_dist_args[1].clone(),
        dist_args[0].clone(),
      ],
    ));
  }

  // CayleyGraph[group, opts…] — vertex i is the i-th of GroupElements, with
  // an edge i -> j for each generator g where element j = element i · g
  // (PermutationProduct), generator by generator, as wolframscript lists
  // them, and the edges colored by their generator.
  if name == "CayleyGraph" && !args.is_empty() {
    let elements = evaluate_function_call_ast("GroupElements", &args[..1])?;
    let generators = evaluate_function_call_ast("GroupGenerators", &args[..1])?;
    let (Expr::List(elements), Expr::List(generators)) =
      (&elements, &generators)
    else {
      return Ok(unevaluated(name, args));
    };
    let index: std::collections::HashMap<String, usize> = elements
      .iter()
      .enumerate()
      .map(|(i, e)| (expr_to_string(e), i + 1))
      .collect();
    let mut products = Vec::with_capacity(generators.len());
    for generator in generators {
      let mut row = Vec::with_capacity(elements.len());
      for element in elements {
        let product = evaluate_function_call_ast(
          "PermutationProduct",
          &[element.clone(), generator.clone()],
        )?;
        let Some(&j) = index.get(&expr_to_string(&product)) else {
          return Ok(unevaluated(name, args));
        };
        row.push(j);
      }
      products.push(row);
    }
    return crate::functions::finite_group_data::build_cayley_graph(
      elements.len(),
      &products,
      &args[1..],
    );
  }

  // PetersenGraph[] / PetersenGraph[n, k] / PetersenGraph[n, k, opts…] —
  // the generalized Petersen graph GP(n, k). wolframscript labels the
  // k-jump ring 1..n, the plain cycle n+1..2n, with spokes i—(n+i), and
  // lists the edges in ascending order. Defaults are (n=5, k=2).
  if name == "PetersenGraph"
    && let [n @ Expr::Integer(size), Expr::Integer(_), ..] = args
    && *size <= 2
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "PetersenGraph::inv: The argument {} in {} is not a valid greater than \
       2 argument.",
      &[n, &unevaluated(name, args)],
    ));
    return Ok(unevaluated(name, args));
  }
  if name == "PetersenGraph"
    && (args.is_empty()
      || matches!(&args[0], Expr::Integer(_))
        && (args.len() == 1
          || matches!(&args[1], Expr::Integer(_))
          || args[1..].iter().all(|a| matches!(a, Expr::Rule { .. }))))
  {
    let (n, k, opts_start) = match args.first() {
      None => (5usize, 2usize, 0),
      Some(Expr::Integer(n)) if *n > 0 => match args.get(1) {
        // Jumps around the ring count modulo its length.
        Some(Expr::Integer(k)) if *k > 0 && *k % *n != 0 => {
          (*n as usize, (*k % *n) as usize, 2)
        }
        _ => (*n as usize, 2, 1),
      },
      _ => {
        return Ok(unevaluated(name, args));
      }
    };
    let und = |a: usize, b: usize| {
      call(
        "UndirectedEdge",
        vec![Expr::Integer(a as i128), Expr::Integer(b as i128)],
      )
    };
    let mut pairs: std::collections::BTreeSet<(usize, usize)> =
      std::collections::BTreeSet::new();
    // Ring 1..n joined by k-step jumps (deduplicated for even n = 2k).
    for i in 0..n {
      let a = 1 + i;
      let b = 1 + (i + k) % n;
      if a != b {
        pairs.insert((a.min(b), a.max(b)));
      }
    }
    // Spokes i—(n+i).
    for i in 1..=n {
      pairs.insert((i, n + i));
    }
    // Plain cycle n+1—n+2—…—2n—n+1.
    for i in 0..n {
      let a = n + 1 + i;
      let b = n + 1 + (i + 1) % n;
      pairs.insert((a.min(b), a.max(b)));
    }
    let edges: Vec<Expr> = pairs.into_iter().map(|(a, b)| und(a, b)).collect();
    let vertices: Vec<Expr> =
      (1..=2 * n).map(|i| Expr::Integer(i as i128)).collect();
    let mut graph_args =
      vec![Expr::List(vertices.into()), Expr::List(edges.into())];
    let mut opts: Vec<Expr> = args[opts_start..]
      .iter()
      .filter(|a| matches!(a, Expr::Rule { .. }))
      .cloned()
      .collect();
    // The jump ring on the unit circle and the plain cycle on the circle
    // of radius 2, vertex i of each at angle 2 pi i / n clockwise from
    // the top — Wolfram's coordinates.
    if !opts.iter().any(|o| {
      matches!(o, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(p) if p == "VertexCoordinates"))
    }) {
      let point = |radius: f64, i: usize| {
        let t = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
        Expr::List(
          vec![Expr::Real(radius * t.sin()), Expr::Real(radius * t.cos())].into(),
        )
      };
      let coords: Vec<Expr> = (1..=n)
        .map(|i| point(1.0, i))
        .chain((1..=n).map(|i| point(2.0, i)))
        .collect();
      opts.push(rule_expr(
        id_expr("VertexCoordinates"),
        Expr::List(coords.into()),
      ));
      opts.sort_by_key(|o| match o {
        Expr::Rule { pattern, .. } => expr_to_string(pattern),
        _ => String::new(),
      });
    }
    graph_args.push(Expr::List(opts.into()));
    return Ok(call("Graph", graph_args));
  }

  // GraphPlot[edges] / GraphPlot[edges, opts…] / GraphPlot[adj_matrix] —
  // currently a thin alias for Graph that reuses Woxi's existing graph
  // rendering. LayeredGraphPlot and similar variants forward the same
  // way so they produce a `-Graphics-` placeholder matching wolframscript.
  // What is no graph, no list of edges and no adjacency matrix is
  // reported (a symbol waits for a value).
  if matches!(
    name,
    "GraphPlot"
      | "LayeredGraphPlot"
      | "GraphPlot3D"
      | "TreePlot"
      | "CommunityGraphPlot"
  ) && let Some(first) = args.first()
    && !is_graph_argument(first)
    && !matches!(first, Expr::Identifier(_))
    // (An adjacency matrix is rectangular.)
    && !matches!(first, Expr::List(rows)
      if !rows.is_empty() && rows.iter().all(|r| matches!((r, &rows[0]),
        (Expr::List(a), Expr::List(b)) if a.len() == b.len())))
    && !matches!(first, Expr::FunctionCall { name, .. }
      if name == "SparseArray" || name.ends_with("Graph"))
  {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "{name}::graph: A graph object is expected at position 1 in "
      )),
      crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
      crate::syntax::MessagePiece::Text(".".to_string()),
    ]));
    return Ok(unevaluated(name, args));
  }
  if matches!(
    name,
    "GraphPlot" | "LayeredGraphPlot" | "GraphPlot3D" | "TreePlot"
  ) && !args.is_empty()
  {
    // Options may arrive as one list of rules, which is not a position.
    let mut args = crate::functions::graphics::splice_option_lists(args);
    // A Combinatorica graph is laid out like the built-in graph with the
    // same vertices and edges.
    if let Some(g) =
      crate::functions::combinatorica_graph::to_system_graph(&args[0])
    {
      args[0] = g;
    }
    let args = &args[..];
    // `GraphPlot[{{u -> v, label}, …}]` attaches a label to each edge: the
    // pairs split into the plain edges and their `u -> v -> label` rules.
    let labeled = crate::functions::graph::split_labeled_edges(&args[0]);
    if name == "GraphPlot3D"
      && (matches!(&args[0], Expr::List(_))
        || matches!(&args[0], Expr::FunctionCall { name: n, .. } if n == "Graph"))
      && let Some(plot) = crate::functions::graph::graph_plot3d_ast(
        labeled.as_ref().map_or(&args[0], |(edges, _)| edges),
        &args[1..]
          .iter()
          .filter(|a| matches!(a, Expr::Rule { .. }))
          .cloned()
          .collect::<Vec<_>>(),
        labeled.as_ref().map_or(&[], |(_, labels)| &labels[..]),
      )?
    {
      return Ok(plot);
    }
    // Only forward when args[0] is a list of edges or an already-built
    // Graph[…]; otherwise keep the symbolic head (matches Woxi's
    // long-standing "stay unevaluated" wrapper behavior for opaque
    // arguments like a bare symbol).
    let looks_like_graph_input = match &args[0] {
      Expr::List(_) => true,
      Expr::FunctionCall { name: n, .. } => n == "Graph" || n == "SparseArray",
      _ => false,
    };
    if looks_like_graph_input {
      // `LayeredGraphPlot[g, pos, opts…]` / `TreePlot[g, pos, opts…]`:
      // the positional argument says which edge of the plot the roots go
      // on. It is not an option, so it is taken off here and turned into
      // the layered embedding the renderer understands.
      let layered = matches!(name, "LayeredGraphPlot" | "TreePlot");
      let positional: Vec<&Expr> = args[1..]
        .iter()
        .filter(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
        .collect();
      let literal_pos = positional.first().copied();
      let root_pos =
        literal_pos.and_then(crate::functions::graph::layer_direction);
      // `TreePlot[g, pos, v]` hangs the tree from vertex `v`. The older
      // two-argument form `TreePlot[g, v]` (which pre-Graph-object
      // Demonstrations use) names the root in the position slot instead;
      // wolframscript still accepts it when `v` is a vertex of `g`.
      let is_center = matches!(literal_pos, Some(Expr::Identifier(s)) if s == "Center" || s == "Automatic");
      // A symbol or a call in LayeredGraphPlot's position slot that names
      // no side.
      if name == "LayeredGraphPlot"
        && root_pos.is_none()
        && !is_center
        && let Some(pos @ (Expr::Identifier(_) | Expr::FunctionCall { .. })) =
          literal_pos
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "LayeredGraphPlot::rp2: The second argument ",
          pos,
          " of LayeredGraphPlot must be Top, Bottom, Left or Right.",
        ));
        return Ok(unevaluated(name, args));
      }
      let root_vertex = if name != "TreePlot" {
        None
      } else if root_pos.is_some() || is_center {
        positional.get(1).copied()
      } else {
        literal_pos
      };
      // `GraphPlot[{{u -> v, label}, …}]` attaches a label to each edge:
      // split the pairs into plain edges and an `EdgeLabels` option, which
      // the legacy `EdgeRenderingFunction` receives as its third argument.
      let (first_arg, edge_labels) =
        labeled.unwrap_or_else(|| (args[0].clone(), Vec::new()));
      let mut forwarded: Vec<Expr> = vec![first_arg];
      if !edge_labels.is_empty() {
        forwarded.push(rule_expr(
          id_expr("EdgeLabels"),
          Expr::List(edge_labels.into()),
        ));
      }
      // `LayerSizeFunction -> f` sizes the layers of the drawing; it
      // belongs to the layered embedding, not to the Graph.
      let is_layer_size = |a: &Expr| {
        matches!(a, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "LayerSizeFunction"))
      };
      let layer_size = args[1..].iter().rev().find_map(|a| match a {
        Expr::Rule { replacement, .. }
        | Expr::RuleDelayed { replacement, .. }
          if layered && is_layer_size(a) =>
        {
          Some(replacement.as_ref().clone())
        }
        _ => None,
      });
      forwarded.extend(
        args[1..]
          .iter()
          .filter(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
          .filter(|a| !(layered && is_layer_size(a)))
          // `GraphPlot` reads its legacy `VertexRenderingFunction` only
          // from an immediate rule: given as `VertexRenderingFunction :>
          // f` the setting is dropped, so the default vertices (and any
          // `VertexLabeling` labels) are drawn.
          .filter(|a| {
            !(name == "GraphPlot"
              && matches!(a, Expr::RuleDelayed { pattern, .. }
                if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "VertexRenderingFunction")))
          })
          .cloned(),
      );
      // `GraphPlot[g, Method -> "CircularEmbedding"]` names the embedding
      // the same way `Graph` does with `GraphLayout`, so the option is
      // renamed on the way through. An explicit `GraphLayout` wins.
      let has_layout = forwarded.iter().any(|o| {
        matches!(o, Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "GraphLayout"))
      });
      if !has_layout {
        for opt in &mut forwarded {
          if let Expr::Rule { pattern, .. } = opt
            && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Method")
          {
            **pattern = id_expr("GraphLayout");
          }
        }
      }
      // `PlotStyle -> s` styles the plot's edges (the legacy
      // `VertexRenderingFunction` draws the vertices on its own); an
      // explicit `EdgeStyle` wins. `Graph` has no `PlotStyle` option, so it
      // is taken off on the way through.
      let is_option = |o: &Expr, key: &str| {
        matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == key))
      };
      let plot_style = forwarded.iter().rev().find_map(|o| match o {
        Expr::Rule { replacement, .. }
        | Expr::RuleDelayed { replacement, .. }
          if is_option(o, "PlotStyle") =>
        {
          Some(replacement.as_ref().clone())
        }
        _ => None,
      });
      if let Some(style) = plot_style {
        forwarded.retain(|o| !is_option(o, "PlotStyle"));
        let automatic =
          matches!(&style, Expr::Identifier(s) if s == "Automatic");
        if !automatic && !forwarded.iter().any(|o| is_option(o, "EdgeStyle")) {
          forwarded.push(rule_expr(id_expr("EdgeStyle"), style));
        }
      }
      // `TreePlot[g, Center]` puts the root in the middle and the deeper
      // layers on circles around it, the root being the one vertex
      // nothing points at (else the graph center).
      let radial = name == "TreePlot"
        && matches!(literal_pos, Some(Expr::Identifier(s)) if s == "Center");
      if layered {
        let mut spec = vec![str_expr(if radial {
          "RadialEmbedding"
        } else {
          "LayeredDigraphEmbedding"
        })];
        let root = root_vertex.cloned().or_else(|| {
          if radial {
            crate::functions::graph::unique_source_vertex(&args[0])
          } else if name == "TreePlot" {
            // Without a single source to hang from, `TreePlot` roots the
            // drawing at the graph center and layers the other vertices
            // by their distance from it, whatever the edge directions.
            crate::functions::graph::tree_plot_center_root(&args[0])
          } else {
            None
          }
        });
        if let Some(v) = root {
          spec.push(rule_expr(str_expr("RootVertex"), v));
        }
        if let Some(f) = layer_size {
          spec.push(rule_expr(str_expr("LayerSizeFunction"), f));
        }
        if let Some(dir) = root_pos {
          spec.push(rule_expr(str_expr("Orientation"), id_expr(dir.symbol())));
        }
        forwarded
          .push(rule_expr(id_expr("GraphLayout"), Expr::List(spec.into())));
      }
      // `GraphPlot[m]` also accepts a bare adjacency matrix directly (unlike
      // plain `Graph[…]`, which needs `AdjacencyGraph[m]`): a list whose
      // entries are themselves lists, rather than edges (Rules or
      // Directed/UndirectedEdge), is unambiguously that matrix form.
      let matrix_graph = match &forwarded[0] {
        Expr::List(rows)
          if !rows.is_empty()
            && rows.iter().all(|r| matches!(r, Expr::List(_))) =>
        {
          crate::functions::graph::adjacency_matrix_to_graph(None, rows, false)
        }
        _ => None,
      };
      let graph_expr = if let Expr::FunctionCall {
        name: gn,
        args: gargs,
      } = &args[0]
        && gn == "Graph"
      {
        // The plot's own options apply on top of the graph's.
        let mut merged: Vec<Expr> = gargs.iter().cloned().collect();
        merged.extend(forwarded[1..].iter().cloned());
        call("Graph", merged)
      } else if let Some(Expr::FunctionCall { args: gargs, .. }) = &matrix_graph
      {
        let mut merged: Vec<Expr> = gargs.iter().cloned().collect();
        merged.extend(forwarded[1..].iter().cloned());
        call("Graph", merged)
      } else {
        unevaluated("Graph", &forwarded)
      };
      // Evaluate the embedded Graph so any rules/edges are normalized
      // into the canonical {vertex_list, edge_list, opts…} form, then
      // explicitly render to Graphics. Unlike plain `Graph[…]`, the
      // GraphPlot family is a visualization primitive and so should
      // print as the `-Graphics-` placeholder rather than the
      // `Graph[<n>, <m>]` data-structure summary.
      let evaluated = crate::evaluator::evaluate_expr_to_expr(&graph_expr)?;
      // A graph without vertices (`GraphPlot[{}]`, as an edge list built
      // by `Table`/`DeleteCases` can come out empty) is still drawn: an
      // empty picture, not the `Graph` data structure.
      if matches!(&evaluated, Expr::FunctionCall { name: en, args: eargs }
        if en == "Graph"
          && matches!(eargs.first(), Some(Expr::List(vs)) if vs.is_empty()))
      {
        return crate::evaluator::evaluate_expr_to_expr(&call(
          "Graphics",
          vec![Expr::List(Vec::new().into())],
        ));
      }
      // A second argument that is neither a position nor a vertex of the
      // graph is rejected. Numbers still pass: wolframscript hands them to
      // its legacy layout, which ignores them.
      if name == "TreePlot"
        && let Some(pos_arg) = literal_pos
        && root_pos.is_none()
        && !is_center
        && !matches!(
          pos_arg,
          Expr::Integer(_)
            | Expr::BigInteger(_)
            | Expr::Real(_)
            | Expr::BigFloat(..)
        )
        && !matches!(pos_arg, Expr::FunctionCall { name: rn, .. } if rn == "Rational")
        && !matches!(&evaluated, Expr::FunctionCall { name: en, args: eargs }
          if en == "Graph"
            && matches!(eargs.first(), Some(Expr::List(vs)) if vs.iter().any(|v| crate::evaluator::pattern_matching::expr_equal(v, pos_arg))))
      {
        let pos_str =
          crate::syntax::format_expr(pos_arg, crate::syntax::ExprForm::Output);
        crate::emit_message_with("TreePlot::rp", || {
          format!(
            "TreePlot::rp: The second argument {pos_str} of TreePlot must be one of Top, Bottom, Left, Right or Center."
          )
        });
        return Ok(unevaluated(name, args));
      }
      // A `Method` list carrying a suboption of the pre-version-6
      // implementation (`MaxIterations`, `"Rotation"`) makes Wolfram draw
      // with that implementation (see `pre_v6_graph_plot`).
      let option_value = |key: &str| {
        args[1..].iter().rev().find_map(|o| match o {
          Expr::Rule {
            pattern,
            replacement,
          }
          | Expr::RuleDelayed {
            pattern,
            replacement,
          } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == key) => {
            Some(replacement.as_ref().clone())
          }
          _ => None,
        })
      };
      if name == "GraphPlot"
        && let Some(method_opt) = option_value("Method")
        && let Expr::List(method) = &method_opt
        && method.iter().any(|o| {
          matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "MaxIterations")
              || matches!(pattern.as_ref(), Expr::String(n) if n == "Rotation"))
        })
        && let Expr::FunctionCall {
          name: en,
          args: eargs,
        } = &evaluated
        && en == "Graph"
        && eargs.len() >= 2
        && let (Expr::List(vertices), Expr::List(edges)) = (&eargs[0], &eargs[1])
      {
        let mut layout_args = vec![eargs[0].clone(), eargs[1].clone()];
        if let Some(m @ Expr::String(_)) = method.first() {
          layout_args.push(rule_expr(id_expr("GraphLayout"), m.clone()));
        }
        let plot = crate::functions::graph::graph_plot_ast(&layout_args, false)?;
        let coords: Option<Vec<(f64, f64)>> = match &plot {
          Expr::FunctionCall { name: pn, args: pargs } if pn == "Graphics" => {
            match pargs.first() {
              Some(Expr::FunctionCall { name: cn, args: cargs })
                if cn == "GraphicsComplex" =>
              {
                match cargs.first() {
                  Some(Expr::List(pts)) => pts
                    .iter()
                    .map(|p| match p {
                      Expr::List(xy) if xy.len() == 2 => Some((
                        crate::functions::math_ast::try_eval_to_f64(&xy[0])?,
                        crate::functions::math_ast::try_eval_to_f64(&xy[1])?,
                      )),
                      _ => None,
                    })
                    .collect(),
                  _ => None,
                }
              }
              _ => None,
            }
          }
          _ => None,
        };
        let labeling = matches!(option_value("VertexLabeling"), Some(Expr::Identifier(ref b)) if b == "True");
        let mut opts = vec![
          rule_expr(id_expr("FrameTicks"), id_expr("None")),
          rule_expr(id_expr("PlotRange"), id_expr("All")),
          rule_expr(
            id_expr("PlotRangePadding"),
            call1("Scaled", Expr::Real(0.1)),
          ),
          rule_expr(
            id_expr("AspectRatio"),
            option_value("AspectRatio").unwrap_or_else(|| id_expr("Automatic")),
          ),
        ];
        if let Some(size) = option_value("ImageSize") {
          opts.push(rule_expr(id_expr("ImageSize"), size));
        }
        if let Some(coords) = coords
          && let Some(plot) = crate::functions::graph::pre_v6_graph_plot(
            vertices, edges, &coords, labeling, opts,
          )
        {
          return Ok(plot);
        }
      }
      // A plain `GraphPlot` (no styling, labeling or rendering options)
      // evaluates to Wolfram's symbolic GraphicsComplex picture.
      let option_name = |o: &Expr| match o {
        Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
          match pattern.as_ref() {
            Expr::Identifier(n) => Some(n.clone()),
            _ => None,
          }
        }
        _ => None,
      };
      let directed_option = forwarded[1..].iter().find_map(|o| match o {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "DirectedEdges") => {
          Some(matches!(replacement.as_ref(), Expr::Identifier(b) if b == "True"))
        }
        _ => None,
      });
      if name == "GraphPlot"
        && let Expr::FunctionCall {
          name: en,
          args: eargs,
        } = &evaluated
        && en == "Graph"
        && eargs.len() >= 2
        && let Expr::List(edges) = &eargs[1]
        && eargs[2..].iter().chain(&forwarded[1..]).all(|o| {
          matches!(
            option_name(o).as_deref(),
            Some("GraphLayout" | "DirectedEdges" | "VertexCoordinates")
          )
        })
      {
        // Rules given directly plot undirected unless `DirectedEdges ->
        // True`; a Graph object keeps its own directedness.
        let directed = directed_option.unwrap_or_else(|| {
          matches!(&args[0], Expr::FunctionCall { name: gn, .. } if gn == "Graph")
            && edges.iter().any(|e| {
              crate::functions::graph::edge_endpoints(e)
                .is_some_and(|(_, _, d)| d)
            })
        });
        let plot = crate::functions::graph::graph_plot_ast(eargs, directed)?;
        if matches!(&plot, Expr::FunctionCall { name: pn, .. } if pn == "Graphics")
        {
          return Ok(plot);
        }
      }
      // `GraphPlot` and `TreePlot` draw the edges of a rule list as plain
      // lines unless `DirectedEdges -> True`; `LayeredGraphPlot` and a
      // Graph object keep their arrows.
      let plain_lines = matches!(name, "GraphPlot" | "TreePlot")
        && directed_option != Some(true)
        && !matches!(&args[0], Expr::FunctionCall { name: gn, .. } if gn == "Graph");
      if let Expr::FunctionCall {
        name: en,
        args: eargs,
      } = &evaluated
        && en == "Graph"
        && eargs.len() >= 2
        && let Ok(rendered) = {
          let mut a = eargs.to_vec();
          if plain_lines {
            a.push(rule_expr(id_expr("DirectedEdges"), id_expr("False")));
          }
          // `GraphPlot` draws in its own plot units, which the rendering
          // functions and any graphics `Show`n with it share.
          if name == "GraphPlot" {
            crate::functions::graph::graph_plot_render(&a)
          } else {
            crate::functions::graph::graph_ast(&a)
          }
        }
      {
        if let Expr::Graphics { svg, .. } = &rendered {
          crate::capture_graphics(svg);
        }
        return Ok(rendered);
      }
      return Ok(evaluated);
    }
  }

  // The gauges: AngularGauge[value, {min, max}, opts] (the range defaults
  // to {0, 1}), ClockGauge[time], HorizontalGauge / VerticalGauge[value(s),
  // {min, max}, opts] and ThermometerGauge[value, {min, max}, opts] draw as
  // the Graphics wolframscript returns (see `functions::gauges`).
  {
    use crate::functions::gauges;
    let gauge = match name {
      "AngularGauge" if !args.is_empty() => {
        Some(gauges::angular_gauge_ast(args)?)
      }
      "ClockGauge" => Some(gauges::clock_gauge_ast(args)?),
      "HorizontalGauge" | "VerticalGauge" if !args.is_empty() => {
        Some(gauges::linear_gauge_ast(args, name == "VerticalGauge")?)
      }
      "ThermometerGauge" if !args.is_empty() => {
        Some(gauges::thermometer_gauge_ast(args)?)
      }
      _ => None,
    };
    if let Some(gauge) = gauge {
      return Ok(gauge.unwrap_or_else(|| unevaluated(name, args)));
    }
  }

  // VoronoiMesh[{{x1,y1},{x2,y2},...}] → Voronoi tessellation as MeshRegion
  // Their options (`MeshCellStyle -> …`) are carried by the mesh region
  // they build.
  if name == "DelaunayMesh" || name == "VoronoiMesh" {
    let positional = args
      .iter()
      .position(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
      .unwrap_or(args.len());
    let (pos_args, opts) = args.split_at(positional);
    let accepted = if name == "DelaunayMesh" {
      pos_args.len() == 1
    } else {
      (1..=2).contains(&pos_args.len())
    };
    if accepted {
      let mesh = if name == "DelaunayMesh" {
        crate::functions::delaunay::delaunay_mesh_ast(pos_args)?
      } else {
        crate::functions::voronoi::voronoi_mesh_ast(pos_args)?
      };
      return Ok(match &mesh {
        Expr::FunctionCall {
          name: head,
          args: margs,
        } if head == "MeshRegion" && !opts.is_empty() => {
          let mut margs = margs.to_vec();
          margs.extend(opts.iter().cloned());
          call(head, margs)
        }
        Expr::FunctionCall { name: head, .. }
          if (head == "DelaunayMesh" || head == "VoronoiMesh")
            && !opts.is_empty() =>
        {
          unevaluated(name, args)
        }
        _ => mesh,
      });
    }
  }
  if name == "BoundaryDiscretizeRegion" && !args.is_empty() {
    return crate::functions::mesh_region::boundary_discretize_region_ast(args);
  }
  if name == "DiscretizeRegion" && !args.is_empty() {
    return crate::functions::fem2d::discretize_region_ast(args);
  }

  // HighlightMesh[mesh, spec, opts…] is the mesh carrying the highlights and
  // labels as `Properties` (which the renderer does not draw).
  if name == "HighlightMesh"
    && args.len() >= 2
    && args[2..]
      .iter()
      .all(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    && crate::functions::mesh_region::is_mesh_region(&args[0])
  {
    return highlight_mesh(args);
  }

  if name == "DiscretizeGraphics"
    && !args.is_empty()
    && let Some(mesh) =
      crate::functions::mesh_region::discretize_graphics_ast(args)
  {
    return evaluate_expr_to_expr(&mesh);
  }

  if name == "TriangulateMesh" && !args.is_empty() {
    return crate::functions::mesh_region::triangulate_mesh_ast(args);
  }

  // ConvexHullMesh[{{x1,y1},...}, opts...] → convex hull as a
  // BoundaryMeshRegion (2D or 3D), carrying any trailing options
  // (e.g. MeshCellStyle) through to the result.
  if name == "ConvexHullMesh" && !args.is_empty() {
    return crate::functions::convex_hull::convex_hull_mesh_ast(args);
  }

  // The legacy package's DistanceMatrix[data, DistanceFunction -> f] is the
  // built-in DistanceMatrix, with its own Automatic distance.
  if name == "HierarchicalClustering`DistanceMatrix"
    && (args.len() == 1 || args.len() == 2)
  {
    return hierarchical_clustering_distance_matrix(args);
  }

  // The legacy PlotLegends` package, once loaded.
  if name == "PlotLegends`ShowLegend"
    && package_loaded("PlotLegends`")
    && args.len() >= 2
  {
    return crate::functions::plot_legends_package::show_legend_ast(args);
  }
  // The legacy ComputationalGeometry` package, once loaded.
  if name.starts_with("ComputationalGeometry`")
    && package_loaded("ComputationalGeometry`")
  {
    use crate::functions::computational_geometry as cg;
    match name {
      "ComputationalGeometry`ConvexHull" if !args.is_empty() => {
        return cg::convex_hull_ast(args);
      }
      "ComputationalGeometry`ConvexHullArea" if args.len() == 1 => {
        return cg::convex_hull_area_ast(args);
      }
      _ => {}
    }
  }
  if name == "ComputationalGeometry`DelaunayTriangulation"
    && package_loaded("ComputationalGeometry`")
    && !args.is_empty()
  {
    return crate::functions::computational_geometry::delaunay_triangulation_ast(args);
  }
  if name == "ComputationalGeometry`VoronoiDiagram"
    && package_loaded("ComputationalGeometry`")
    && args.len() == 1
  {
    return crate::functions::computational_geometry::voronoi_diagram_ast(args);
  }
  if name == "ComputationalGeometry`DiagramPlot"
    && package_loaded("ComputationalGeometry`")
    && !args.is_empty()
  {
    return crate::functions::computational_geometry::diagram_plot_ast(args);
  }

  // ExpressionGraph[expr] → Graph of the expression tree;
  // ExpressionGraph[expr, n] down to level n, ExpressionGraph[expr, patt]
  // down to the parts that match.
  if name == "ExpressionGraph" && (args.len() == 1 || args.len() == 2) {
    let depth = match args.get(1) {
      Some(Expr::Integer(n)) => {
        let Ok(n) = usize::try_from(*n) else {
          crate::emit_message(&crate::syntax::format_message_slots(
            "ExpressionGraph::intnm: Non-negative machine-sized integer \
             expected at position 2 in {}.",
            &[&unevaluated(name, args)],
          ));
          return Ok(unevaluated(name, args));
        };
        n
      }
      _ => usize::MAX,
    };
    let leaf = args.get(1).filter(|a| !matches!(a, Expr::Integer(_)));

    fn walk(
      expr: &Expr,
      depth: usize,
      leaf: Option<&Expr>,
      vertices: &mut Vec<Expr>,
      edges: &mut Vec<Expr>,
    ) -> Expr {
      let id = Expr::Integer(vertices.len() as i128 + 1);
      vertices.push(id.clone());
      // Exact fractions and complex numbers are atoms.
      let atom = matches!(expr, Expr::FunctionCall { name, .. }
        if matches!(name.as_str(), "Rational" | "Complex"));
      if depth == 0
        || atom
        || leaf.is_some_and(|p| {
          crate::evaluator::pattern_matching::match_pattern(expr, p).is_some()
        })
      {
        return id;
      }
      if let crate::functions::expr_form::ExprForm::Composite {
        children, ..
      } = crate::functions::expr_form::decompose_expr(expr)
      {
        for child in &children {
          let at = edges.len();
          let to = walk(child, depth - 1, leaf, vertices, edges);
          edges.insert(at, call("UndirectedEdge", vec![id.clone(), to]));
        }
      }
      id
    }

    let (mut vertices, mut edges) = (Vec::new(), Vec::new());
    walk(&args[0], depth, leaf, &mut vertices, &mut edges);
    return Ok(call(
      "Graph",
      vec![Expr::List(vertices.into()), Expr::List(edges.into())],
    ));
  }

  // PlanarGraph[...] is treated as Graph[...] with GraphLayout -> "TutteEmbedding"
  if name == "PlanarGraph"
    && let [_, options @ ..] = args
    && options
      .iter()
      .all(|o| crate::syntax::is_rule_expr(o) || matches!(o, Expr::List(_)))
  {
    let mut graph = evaluate_function_call_ast("Graph", args)?;
    // Append {GraphLayout -> "TutteEmbedding"} option to the Graph args
    if let Expr::FunctionCall {
      name: ref gn,
      args: ref mut ga,
    } = graph
      && gn == "Graph"
    {
      ga.push(Expr::List(
        vec![rule_expr(
          id_expr("GraphLayout"),
          str_expr("TutteEmbedding"),
        )]
        .into(),
      ));
    }
    return Ok(graph);
  }

  // Graph[{rule1, rule2, ...}] or Graph[{edge1, edge2, ...}]
  // → Graph[{sorted vertices}, {DirectedEdge/UndirectedEdge[...], ...}]
  // `Graph[{}]` is the empty graph, `Graph[<0>, <0>]`.
  // `Graph[]` has nothing to build a graph from. (Not in the arity table:
  // trailing options make any count past 2 legal.)
  if name == "Graph" && args.is_empty() {
    crate::emit_message(
      "Graph::argt: Graph called with 0 arguments; 1 or 2 arguments are expected.",
    );
    return Ok(unevaluated(name, args));
  }
  if name == "Graph" && matches!(args, [Expr::List(items)] if items.is_empty())
  {
    return Ok(call(
      "Graph",
      vec![Expr::List(vec![].into()), Expr::List(vec![].into())],
    ));
  }
  // Three lists are none of the forms of a graph.
  if name == "Graph"
    && let [Expr::List(_), Expr::List(_), rest @ ..] = args
    && let Some(option) = rest.iter().find(|a| !is_graph_option(a))
  {
    // (The call is no graph and shows its arguments.)
    crate::emit_message(&format!(
      "Graph::nonopt: Options expected (instead of {}) beyond position 2 in \
       {name}[{}]. An option must be a rule or a list of rules.",
      expr_to_string(option),
      args
        .iter()
        .map(expr_to_string)
        .collect::<Vec<_>>()
        .join(", ")
    ));
    return Ok(unevaluated(name, args));
  }
  // After the vertices come edges and nothing else.
  if name == "Graph"
    && let [Expr::List(_), Expr::List(edges), ..] = args
    && crate::syntax::has_other_than_graph_edges(edges)
    && !edges.iter().all(|e| matches!(e, Expr::List(_)))
  {
    return Ok(unevaluated(name, args));
  }
  if name == "Graph" {
    // Normalize TwoWayRule[a, b] (produced by the `<->` operator) to
    // UndirectedEdge[a, b] inside edge lists so all downstream edge
    // handling stays uniform. Recursively rewrites through Lists and
    // Labeled wrappers.
    fn rewrite_two_way_rules(e: &Expr) -> Expr {
      match e {
        Expr::FunctionCall { name, args } if name == "TwoWayRule" => {
          Expr::FunctionCall {
            name: "UndirectedEdge".to_string(),
            args: args.clone(),
          }
        }
        Expr::FunctionCall { name, args }
          if name == "Labeled" && args.len() == 2 =>
        {
          call(
            "Labeled",
            vec![rewrite_two_way_rules(&args[0]), args[1].clone()],
          )
        }
        Expr::List(items) => {
          Expr::List(items.iter().map(rewrite_two_way_rules).collect())
        }
        other => other.clone(),
      }
    }
    let mut args_vec: Vec<Expr> =
      args.iter().map(rewrite_two_way_rules).collect();
    // `Graph[edges, {opt -> value, …}]`: the options given as one list.
    // A list of rules after a list could also be the edges of a vertex
    // list, so it is read as options only when the first list holds edges
    // and no rule starts at one of their endpoints.
    if let [Expr::List(edges), Expr::List(rules)] = args_vec.as_slice()
      && !edges.is_empty()
      && !rules.is_empty()
    {
      let endpoints: Option<Vec<Expr>> = edges
        .iter()
        .map(|e| {
          crate::functions::graph::edge_endpoints(e).map(|(u, v, _)| [u, v])
        })
        .collect::<Option<Vec<_>>>()
        .map(|pairs| pairs.into_iter().flatten().collect());
      if let Some(endpoints) = endpoints
        && rules.iter().all(|r| match r {
          Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
            matches!(pattern.as_ref(), Expr::Identifier(_))
              && !endpoints.iter().any(|v| {
                crate::evaluator::pattern_matching::expr_equal(v, pattern)
              })
          }
          _ => false,
        })
      {
        let options: Vec<Expr> = rules.to_vec();
        args_vec.truncate(1);
        args_vec.extend(options);
      }
    }
    // An edge list given as pairs of positive integers, `{{1, 2}, {2, 3}}`,
    // is a list of undirected edges (in the edge position only: a vertex
    // list of pairs stays a list of vertices).
    fn integer_pairs_as_edges(e: &Expr) -> Option<Expr> {
      let Expr::List(items) = e else {
        return None;
      };
      let positive = |x: &Expr| matches!(x, Expr::Integer(k) if *k > 0);
      if items.is_empty()
        || !items.iter().all(|it| {
          matches!(it, Expr::List(p) if p.len() == 2 && p.iter().all(positive))
        })
      {
        return None;
      }
      Some(Expr::List(
        items
          .iter()
          .map(|it| match it {
            Expr::List(p) => call("UndirectedEdge", p.to_vec()),
            other => other.clone(),
          })
          .collect(),
      ))
    }
    let edge_position = usize::from(
      args_vec.len() >= 2
        && matches!(&args_vec[0], Expr::List(_))
        && matches!(&args_vec[1], Expr::List(_)),
    );
    if let Some(edges) =
      args_vec.get(edge_position).and_then(integer_pairs_as_edges)
    {
      args_vec[edge_position] = edges;
    }
    let args: &[Expr] = &args_vec;

    // `Graph[g, opts…]` on an existing graph is that graph with the new
    // options merged in: one named again replaces the old value. `Graph[g]`
    // is `g` itself.
    if let Some(Expr::FunctionCall {
      name: inner_head,
      args: inner,
    }) = args.first()
      && inner_head == "Graph"
      && inner.len() >= 2
      && matches!(&inner[0], Expr::List(_))
      && matches!(&inner[1], Expr::List(_))
      && args[1..]
        .iter()
        .all(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    {
      if args.len() == 1 {
        return Ok(args[0].clone());
      }
      let option_name = |o: &Expr| match o {
        Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
          Some(crate::syntax::expr_to_string(pattern))
        }
        _ => None,
      };
      let new_names: Vec<Option<String>> =
        args[1..].iter().map(option_name).collect();
      let mut merged = vec![inner[0].clone(), inner[1].clone()];
      // Options a `Graph` restored via `Uncompress` keeps packed in a list
      for old in inner[2..].iter().flat_map(|o| match o {
        Expr::List(items) => items.to_vec(),
        other => vec![other.clone()],
      }) {
        if !new_names.contains(&option_name(&old)) {
          merged.push(old);
        }
      }
      merged.extend(args[1..].iter().cloned());
      // Re-made with new options, the graph records its layout as
      // `{"Dimension" -> 2, "VertexLayout" -> layout}` — just the
      // dimension when it had none — unless a layout is among the new
      // options.
      if !new_names.contains(&Some("GraphLayout".to_string())) {
        let dimension =
          || rule_expr(Expr::String("Dimension".to_string()), Expr::Integer(2));
        let position = merged
          .iter()
          .position(|o| option_name(o).as_deref() == Some("GraphLayout"));
        match position {
          Some(i) => {
            if let Expr::Rule { replacement, .. } = &merged[i]
              && let Expr::String(layout) = replacement.as_ref()
            {
              merged[i] = rule_expr(
                id_expr("GraphLayout"),
                Expr::List(
                  vec![
                    dimension(),
                    rule_expr(
                      Expr::String("VertexLayout".to_string()),
                      Expr::String(layout.clone()),
                    ),
                  ]
                  .into(),
                ),
              );
            }
          }
          None => merged.push(rule_expr(
            id_expr("GraphLayout"),
            Expr::List(vec![dimension()].into()),
          )),
        }
      }
      return evaluate_function_call_ast("Graph", &merged);
    }

    // Helper: check if expr is a graph edge (DirectedEdge/UndirectedEdge,
    // possibly wrapped in Labeled)
    fn is_graph_edge(e: &Expr) -> bool {
      let inner = match e {
        Expr::FunctionCall { name, args }
          if name == "Labeled" && args.len() == 2 =>
        {
          &args[0]
        }
        _ => e,
      };
      matches!(inner, Expr::FunctionCall { name, args }
        if (name == "UndirectedEdge" || name == "DirectedEdge")
          && matches!(args.len(), 2 | 3))
    }

    // Helper: extract vertices from an edge (possibly Labeled)
    fn edge_vertices(e: &Expr) -> Option<(&Expr, &Expr)> {
      let inner = match e {
        Expr::FunctionCall { name, args }
          if name == "Labeled" && args.len() == 2 =>
        {
          &args[0]
        }
        _ => e,
      };
      if let Expr::FunctionCall { args: eargs, .. } = inner
        && matches!(eargs.len(), 2 | 3)
      {
        Some((&eargs[0], &eargs[1]))
      } else {
        None
      }
    }

    // Collect options (Rule expressions) from args after the edge/vertex lists
    let options_start = if args.len() >= 2
      && matches!(&args[0], Expr::List(_))
      && matches!(&args[1], Expr::List(_))
    {
      2
    } else {
      1
    };
    if args[options_start.min(args.len())..]
      .iter()
      .any(|a| !is_graph_option(a))
      && matches!(args.first(), Some(Expr::List(_)))
    {
      return Ok(unevaluated(name, args));
    }
    let trailing_options: Vec<Expr> = args[options_start..]
      .iter()
      .filter(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
      .cloned()
      .collect();

    if options_start == 1
      && let Some(Expr::List(edges)) = args.first()
    {
      // Graph[{item1, item2, ...}, opts...] where each item is either
      // a Rule (a -> b, becomes DirectedEdge), a DirectedEdge, or an
      // UndirectedEdge (possibly wrapped in Labeled). Mixed lists are
      // supported — Wolfram accepts them too.
      let is_rule_edge = |e: &Expr| match e {
        Expr::Rule { .. } => true,
        Expr::FunctionCall { name, args } => {
          name == "Labeled"
            && args.len() == 2
            && matches!(&args[0], Expr::Rule { .. })
        }
        _ => false,
      };
      let all_edge_like =
        edges.iter().all(|e| is_rule_edge(e) || is_graph_edge(e));
      if all_edge_like && !edges.is_empty() {
        let mut vertex_set: Vec<Expr> = Vec::new();
        let mut out_edges: Vec<Expr> = Vec::with_capacity(edges.len());
        let push_vertex = |v: &Expr, set: &mut Vec<Expr>| {
          if !set.iter().any(|existing| {
            crate::evaluator::pattern_matching::expr_equal(existing, v)
          }) {
            set.push(v.clone());
          }
        };
        for e in edges {
          if let Expr::Rule {
            pattern,
            replacement,
          } = e
          {
            let src = (**pattern).clone();
            let dst = (**replacement).clone();
            push_vertex(&src, &mut vertex_set);
            push_vertex(&dst, &mut vertex_set);
            out_edges.push(call("DirectedEdge", vec![src, dst]));
          } else if let Expr::FunctionCall { name, args } = e
            && name == "Labeled"
            && let Expr::Rule {
              pattern,
              replacement,
            } = &args[0]
          {
            // `Labeled[a -> b, label]`: a labeled directed edge.
            let src = (**pattern).clone();
            let dst = (**replacement).clone();
            push_vertex(&src, &mut vertex_set);
            push_vertex(&dst, &mut vertex_set);
            out_edges.push(call(
              "Labeled",
              vec![call("DirectedEdge", vec![src, dst]), args[1].clone()],
            ));
          } else {
            if let Some((src, dst)) = edge_vertices(e) {
              push_vertex(src, &mut vertex_set);
              push_vertex(dst, &mut vertex_set);
            }
            out_edges.push(e.clone());
          }
        }
        // Vertices are kept in first-appearance order (matching
        // wolframscript's VertexList), not sorted.
        let mut result_args =
          vec![Expr::List(vertex_set.into()), Expr::List(out_edges.into())];
        result_args.extend(trailing_options);
        return Ok(call("Graph", result_args));
      }
    }

    // Graph[{vertices}, {edges}, opts...] — already normalized, pass through
    // with options preserved
    if args.len() >= 2
      && matches!(&args[0], Expr::List(_))
      && let Expr::List(edges) = &args[1]
    {
      // A rule edge `a -> b` in the explicit edge list is stored as
      // `DirectedEdge[a, b]`, exactly as in the vertex-less form above.
      fn rule_to_directed(e: &Expr) -> Expr {
        match e {
          Expr::Rule {
            pattern,
            replacement,
          } => call(
            "DirectedEdge",
            vec![(**pattern).clone(), (**replacement).clone()],
          ),
          Expr::FunctionCall { name, args }
            if name == "Labeled" && args.len() == 2 =>
          {
            call("Labeled", vec![rule_to_directed(&args[0]), args[1].clone()])
          }
          other => other.clone(),
        }
      }
      let mut new_args = args.to_vec();
      if edges.iter().any(|e| {
        matches!(e, Expr::Rule { .. })
          || matches!(e, Expr::FunctionCall { name, args }
            if name == "Labeled" && args.len() == 2
              && matches!(&args[0], Expr::Rule { .. }))
      }) {
        new_args[1] = Expr::List(edges.iter().map(rule_to_directed).collect());
      }
      // Edge endpoints missing from the vertex list become vertices too,
      // appended in the order the edges first name them.
      if let (Expr::List(vertices), Expr::List(edges)) =
        (&new_args[0], &new_args[1])
      {
        let vertex_name = |v: &Expr| {
          let v = match v {
            Expr::FunctionCall { name, args }
              if name == "Property" && args.len() == 2 =>
            {
              &args[0]
            }
            other => other,
          };
          crate::syntax::expr_to_string(crate::functions::graph::bare_vertex(v))
        };
        let mut known = std::collections::HashSet::new();
        let given: Vec<Expr> = vertices
          .iter()
          .filter(|v| known.insert(vertex_name(v)))
          .cloned()
          .collect();
        let repeated = given.len() < vertices.len();
        let mut extra: Vec<Expr> = Vec::new();
        for e in edges.iter().filter(|e| is_graph_edge(e)) {
          if let Some((u, v)) = edge_vertices(e) {
            for w in [u, v] {
              if known.insert(crate::syntax::expr_to_string(w)) {
                extra.push(w.clone());
              }
            }
          }
        }
        if repeated || !extra.is_empty() {
          let mut all = given;
          all.extend(extra);
          new_args[0] = Expr::List(all.into());
        }
      }
      return Ok(unevaluated(name, &new_args));
    }

    // Fall through: return as inert
    return Ok(unevaluated(name, args));
  }

  // FindGraphCommunities[g] → the communities of maximal modularity.
  if name == "FindGraphCommunities" && !args.is_empty() {
    return crate::functions::community_graph::find_graph_communities_ast(args);
  }

  // CommunityGraphPlot[g, communities?, opts…]
  if name == "CommunityGraphPlot" && !args.is_empty() {
    return crate::functions::community_graph::community_graph_plot_ast(args);
  }

  // FindCycle[graph | edgeList, kspec, n] → list of cycles (each a list of edges)
  if name == "FindCycle" && (1..=3).contains(&args.len()) {
    return crate::functions::graph::find_cycle_ast(args);
  }

  // ParametricRegion[f, {{u, a, b}, …}] → canonical {f, cond}, {vars} form
  if name == "ParametricRegion" && args.len() == 2 {
    return crate::functions::random_point::parametric_region_ast(args);
  }

  // RandomPoint[region[, n | {n1, …}]] → uniformly distributed point(s)
  if name == "RandomPoint" && (1..=2).contains(&args.len()) {
    return crate::functions::random_point::random_point_ast(args);
  }

  if name == "FindCurvePath" {
    return crate::functions::shortest_tour::find_curve_path_ast(args);
  }

  if let Some(result) =
    crate::functions::vector_field_plots::vector_field_plots_ast(name, args)
  {
    return result;
  }

  if let Some(result) =
    crate::functions::world_plot_package::world_plot_ast(name, args)
  {
    return result;
  }

  if let Some(result) =
    crate::functions::splines_package::splines_ast(name, args)
  {
    return result;
  }

  if name == "DifferenceRoot" {
    return crate::functions::difference_root::difference_root_ast(args);
  }

  // FindShortestTour[points[, s, t], opts] → {length, order}
  if name == "FindShortestTour" {
    return crate::functions::shortest_tour::find_shortest_tour_ast(args);
  }

  // `TetGenLink``: the convex hull of a 3D point set as points and
  // boundary triangles. Like every package function it is defined only once
  // the package is loaded.
  if name == "TetGenLink`TetGenConvexHull" && package_loaded("TetGenLink`") {
    return crate::functions::convex_hull::tetgen_convex_hull_ast(args);
  }

  // The legacy `Polytopes`` package: regular polygons with their vertices
  // on the unit circle (`Vertices`), and radii for unit edge length.
  // The functions are the package's own symbols, so a name read before the
  // package was loaded is a `Global`` one and stays unevaluated. `Triangle`
  // and `Square` are the System symbols, which the package's rules take too.
  if let Some(pname) = name.strip_prefix("Polytopes`")
    && package_loaded("Polytopes`")
    && matches!(
      pname,
      "Vertices"
        | "NumberOfVertices"
        | "NumberOfEdges"
        | "NumberOfFaces"
        | "Faces"
        | "InscribedRadius"
        | "CircumscribedRadius"
    )
    && let [Expr::Identifier(poly)] = args
    && let Some(n) = polytopes_polygon_sides(poly)
  {
    let n_e = Expr::Integer(n);
    let pi_over_n = call(
      "Times",
      vec![
        Expr::Identifier("Pi".to_string()),
        call("Power", vec![n_e.clone(), Expr::Integer(-1)]),
      ],
    );
    let value = match pname {
      "Vertices" => call(
        "Table",
        vec![
          Expr::List(
            vec![
              call(
                "Cos",
                vec![call(
                  "Times",
                  vec![
                    Expr::Integer(2),
                    Expr::Identifier("k$poly".to_string()),
                    pi_over_n.clone(),
                  ],
                )],
              ),
              call(
                "Sin",
                vec![call(
                  "Times",
                  vec![
                    Expr::Integer(2),
                    Expr::Identifier("k$poly".to_string()),
                    pi_over_n.clone(),
                  ],
                )],
              ),
            ]
            .into(),
          ),
          Expr::List(
            vec![Expr::Identifier("k$poly".to_string()), n_e.clone()].into(),
          ),
        ],
      ),
      "NumberOfVertices" | "NumberOfEdges" => n_e,
      "NumberOfFaces" => Expr::Integer(1),
      "Faces" => call("Range", vec![n_e]),
      "InscribedRadius" => call(
        "Power",
        vec![
          call(
            "Times",
            vec![Expr::Integer(2), call("Tan", vec![pi_over_n])],
          ),
          Expr::Integer(-1),
        ],
      ),
      _ => call(
        "Power",
        vec![
          call(
            "Times",
            vec![Expr::Integer(2), call("Sin", vec![pi_over_n])],
          ),
          Expr::Integer(-1),
        ],
      ),
    };
    return evaluate_expr_to_expr(&value);
  }

  // The domains `Vectors[n]` and `Matrices[{m, n}]` default to Complexes,
  // and a matrix domain carries its (empty) symmetry list.
  // A vector dimension is a positive integer, a symbol or a list of one.
  if name == "Vectors" && args.len() == 1 {
    if let Expr::List(dims) = &args[0]
      && dims.len() != 1
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Vectors::rankl: The list ",
        &args[0],
        " of dimensions for a vector must have length 1.",
      ));
      return Ok(unevaluated(name, args));
    }
    if crate::functions::predicate_ast::is_numeric_q(&args[0])
      && !matches!(&args[0], Expr::Integer(n) if *n > 0)
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Vectors::nodim: Invalid dimension specification ",
        &args[0],
        ".",
      ));
      return Ok(unevaluated(name, args));
    }
  }
  if name == "Vectors" && args.len() == 1 {
    return Ok(call(
      "Vectors",
      vec![args[0].clone(), Expr::Identifier("Complexes".to_string())],
    ));
  }
  // Matrices[dims, dom, sym]: a size n is {n, n}, and the domain may be
  // left out before a symmetry.
  if name == "Matrices" && matches!(args.len(), 1..=3) {
    let dims = match &args[0] {
      Expr::Integer(n) if *n > 0 => {
        Expr::List(vec![args[0].clone(), args[0].clone()].into())
      }
      Expr::List(dims) if dims.len() != 2 => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Matrices::rankl: The list ",
          &args[0],
          " of dimensions for a matrix must have length 2.",
        ));
        return Ok(unevaluated(name, args));
      }
      Expr::List(_) => args[0].clone(),
      d if crate::functions::predicate_ast::is_numeric_expr(d)
        || crate::functions::predicate_ast::is_numeric_q(d) =>
      {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "Matrices::dimsl: The first argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(d),
          crate::syntax::MessagePiece::Text(" of ".to_string()),
          crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
          crate::syntax::MessagePiece::Text(
            " should be a list of positive dimensions.".to_string(),
          ),
        ]));
        return Ok(unevaluated(name, args));
      }
      _ => return Ok(unevaluated(name, args)),
    };
    let is_domain = |e: &Expr| {
      matches!(e, Expr::Identifier(d) if matches!(d.as_str(),
        "Complexes" | "Reals" | "Integers" | "Rationals" | "Algebraics"))
    };
    let is_symmetry = |e: &Expr| {
      matches!(e, Expr::List(items) if items.is_empty())
        || matches!(e, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Symmetric" | "Antisymmetric" | "ZeroSymmetric"))
    };
    let (domain, symmetry) = match &args[1..] {
      [] => (None, None),
      [d] if is_domain(d) => (Some(d), None),
      [sym] => (None, Some(sym)),
      [d, sym] => (Some(d), Some(sym)),
      _ => unreachable!(),
    };
    if let Some(sym) = symmetry
      && !is_symmetry(sym)
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Matrices::symm: Invalid symmetry specification ",
        sym,
        ".",
      ));
      return Ok(unevaluated(name, args));
    }
    return Ok(call(
      "Matrices",
      vec![
        dims,
        domain
          .cloned()
          .unwrap_or_else(|| Expr::Identifier("Complexes".to_string())),
        symmetry
          .cloned()
          .unwrap_or_else(|| Expr::List(vec![].into())),
      ],
    ));
  }

  // FindHamiltonianCycle[graph] → length-1 list with one Hamiltonian cycle,
  // or {}; FindHamiltonianCycle[graph, k | All] → up to k of them.
  if name == "FindHamiltonianCycle" && matches!(args.len(), 1 | 2) {
    return crate::functions::graph::find_hamiltonian_cycle_ast(args);
  }

  // FindEulerianCycle[graph] → length-1 list with one Eulerian cycle, or {};
  // FindEulerianCycle[graph, k | All] → up to k of them.
  if name == "FindEulerianCycle" && matches!(args.len(), 1 | 2) {
    return crate::functions::graph::find_eulerian_cycle_ast(args);
  }

  // FindPostmanTour[graph] → length-1 list with one Chinese-postman route
  if name == "FindPostmanTour" && args.len() == 1 {
    return crate::functions::graph::find_postman_tour_ast(args);
  }

  // FindFundamentalCycles[graph | edgeList] → BFS fundamental cycle basis
  if name == "FindFundamentalCycles" {
    return crate::functions::graph::find_fundamental_cycles_ast(args);
  }

  // TransitiveClosureGraph[graph | edgeList] → graph with reachability edges
  if name == "TransitiveClosureGraph" && args.len() == 1 {
    return crate::functions::graph::transitive_closure_graph_ast(args);
  }

  // TransitiveReductionGraph[graph | edgeList] → minimal same-reachability graph
  if name == "TransitiveReductionGraph" && !args.is_empty() {
    return crate::functions::graph::transitive_reduction_graph_ast(args);
  }

  // ReverseGraph[graph] → graph with all directed edges reversed
  if name == "ReverseGraph" && !args.is_empty() && args.len() <= 2 {
    return crate::functions::graph::reverse_graph_ast(args);
  }

  if name == "DirectedGraph" && args.len() == 1 {
    return crate::functions::graph::directed_graph_ast(args);
  }

  // UndirectedGraph[graph] → the same graph with undirected, deduplicated edges
  if name == "UndirectedGraph" && args.len() == 1 {
    return crate::functions::graph::undirected_graph_ast(args);
  }

  if name == "CanonicalGraph" && args.len() == 1 {
    return crate::functions::graph::canonical_graph_ast(args);
  }

  if name == "SimpleGraph" && args.len() == 1 {
    return crate::functions::graph::simple_graph_ast(args);
  }

  // DirectedGraph[g, opts…] / UndirectedGraph[g, opts…]: the converted graph
  // with the options set on it, as `Graph[converted, opts…]` does. A list
  // of rules counts as its rules.
  if matches!(name, "DirectedGraph" | "UndirectedGraph" | "SimpleGraph")
    && args.len() >= 2
    && let Some(opts) = flatten_rule_args(&args[1..])
  {
    let converted = evaluate_function_call_ast(name, &args[..1])?;
    let had_layout = matches!(&converted, Expr::FunctionCall { args: ga, .. }
      if ga.iter().any(|o| matches!(o, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "GraphLayout"))));
    let mut graph_args = vec![converted];
    graph_args.extend(opts);
    let result = evaluate_function_call_ast("Graph", &graph_args)?;
    // Only `DirectedGraph` records the dimension of a layout-free graph.
    if name != "DirectedGraph"
      && !had_layout
      && let Expr::FunctionCall {
        name: head,
        args: ga,
      } = &result
      && head == "Graph"
    {
      let kept: Vec<Expr> = ga
        .iter()
        .filter(|o| {
          !matches!(o, Expr::Rule { pattern, replacement }
            if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "GraphLayout")
              && matches!(replacement.as_ref(), Expr::List(l) if l.len() == 1))
        })
        .cloned()
        .collect();
      return Ok(call("Graph", kept));
    }
    return Ok(result);
  }

  if name == "DirectedGraph"
    && let [graph, way] = args
    && matches!(graph, Expr::FunctionCall { name, .. } if name == "Graph")
    && !matches!(way, Expr::String(s) if matches!(
      s.as_str(),
      "Acyclic" | "Random"
    ))
    && !matches!(way, Expr::Identifier(_))
  {
    crate::emit_message(
      "DirectedGraph::inv: The argument 2 in DirectedGraph is not a valid \
       argument.",
    );
    return Ok(unevaluated(name, args));
  }

  // FindHamiltonianPath[graph] / [graph, s, t] → one Hamiltonian path
  if name == "FindHamiltonianPath" && (args.len() == 1 || args.len() == 3) {
    return crate::functions::graph::find_hamiltonian_path_ast(args);
  }

  // IncidenceGraph[m] / IncidenceGraph[vertices, m] → graph from an
  // incidence matrix
  if name == "IncidenceGraph" && !args.is_empty() && args.len() <= 2 {
    return crate::functions::graph::incidence_graph_ast(args);
  }

  // KirchhoffGraph[m] / KirchhoffGraph[vertices, m] → graph from a
  // Kirchhoff (Laplacian) matrix; trailing Graph options pass through
  if name == "KirchhoffGraph" && !args.is_empty() {
    return crate::functions::graph::kirchhoff_graph_ast(args);
  }

  // FindIndependentEdgeSet[graph] → maximum independent edge set
  if name == "FindIndependentEdgeSet" && args.len() == 1 {
    return crate::functions::graph::find_independent_edge_set_ast(args);
  }

  if name == "FindVertexCover" && args.len() == 1 {
    return crate::functions::knapsack::find_vertex_cover_ast(args);
  }
  if name == "KnapsackSolve" && args.len() == 2 {
    return crate::functions::knapsack::knapsack_solve_ast(args);
  }

  // FindIndependentVertexSet[graph] → {maximum independent vertex set}
  if name == "FindIndependentVertexSet" && (1..=3).contains(&args.len()) {
    return crate::functions::graph::find_independent_vertex_set_ast(args);
  }

  // VertexComponent[graph, v] → vertices that can reach v
  if name == "VertexComponent" && args.len() == 2 {
    return crate::functions::graph::vertex_component_ast(args);
  }
  if name == "VertexComponent" && args.len() == 3 {
    return crate::functions::graph::vertex_reach_component_ast(
      name, args, false,
    );
  }

  // WeightedAdjacencyGraph[wmat] → weighted graph (Infinity = no edge)
  if name == "WeightedAdjacencyGraph" && !args.is_empty() {
    return crate::functions::graph::weighted_adjacency_graph_ast(args);
  }

  // FindMinimumCostFlow[cmat, s, t] → minimum cost of a maximum flow
  if name == "FindMinimumCostFlow" && args.len() == 3 {
    return crate::functions::graph::find_minimum_cost_flow_ast(args);
  }

  // NearestNeighborGraph[points] → undirected k-nearest-neighbor graph
  if name == "NearestNeighborGraph" && (args.len() == 1 || args.len() == 2) {
    return crate::functions::graph::nearest_neighbor_graph_ast(args);
  }

  // FindShortestPath[graph, src, dst, opts...] → list of vertices on a
  // shortest weighted path (Dijkstra).
  if name == "FindShortestPath" && args.len() >= 3 {
    return crate::functions::graph::find_shortest_path_ast(args);
  }

  if name == "FindPath" && (3..=5).contains(&args.len()) {
    return crate::functions::graph::find_path_ast(args);
  }

  // EdgeList[Graph[vertices, edges]] → edges list
  if name == "EdgeList" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(vertices) = &gargs[0]
      && let Expr::List(edges) = &gargs[1]
      // A number is no edge.
      && !edges.iter().any(crate::functions::predicate_ast::is_numeric_q)
    {
      // A `Graph` pasted from a cached `NetworkGraphics` box (e.g. a
      // Demonstration embedding `GraphData[…]`'s output literally) stores
      // its edges in Mathematica's internal encoding rather than a plain
      // `UndirectedEdge`/`DirectedEdge` list — normalize that back to the
      // public form first.
      let edges =
        crate::functions::graph::normalize_internal_edge_list(vertices, edges)
          .map_or_else(|| edges.clone(), Into::into);
      return Ok(Expr::List(edges));
    }
    // Return unevaluated for non-graph input
    if matches!(&args[0], Expr::FunctionCall { name: g, .. } if g == "Graph") {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "EdgeList::graph: A graph object is expected at position 1 in ",
        &unevaluated(name, args),
        ".",
      ));
    }
    return Ok(unevaluated(name, args));
  }

  // EdgeList[graph, patt] keeps the edges matching the pattern, i.e.
  // Cases[EdgeList[graph], patt].
  if name == "EdgeList"
    && args.len() == 2
    && matches!(&args[0], Expr::FunctionCall { name: g, args: ga }
      if g == "Graph" && ga.len() >= 2)
  {
    let edge_list = crate::evaluator::evaluate_expr_to_expr(&call1(
      "EdgeList",
      args[0].clone(),
    ))?;
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Cases",
      vec![edge_list, args[1].clone()],
    ));
  }

  // VertexList[Graph[vertices, edges]] → vertices list
  if name == "VertexList" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(vertices) = &gargs[0]
    {
      // `Style[v, …]`, `Tooltip[v, tip]` and `Labeled[v, label]` only
      // annotate a vertex; the vertex itself is `v`.
      return Ok(Expr::List(
        vertices
          .iter()
          .map(|v| crate::functions::graph::bare_vertex(v).clone())
          .collect(),
      ));
    }
    return Ok(unevaluated(name, args));
  }

  // VertexList[graph, patt] keeps the vertices matching the pattern, i.e.
  // Cases[VertexList[graph], patt] (an integer is a literal-value pattern).
  if name == "VertexList"
    && args.len() == 2
    && matches!(&args[0], Expr::FunctionCall { name: g, args: ga }
      if g == "Graph" && ga.len() >= 2)
  {
    let vertex_list = crate::evaluator::evaluate_expr_to_expr(&call1(
      "VertexList",
      args[0].clone(),
    ))?;
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Cases",
      vec![vertex_list, args[1].clone()],
    ));
  }

  // Options after the changes to a graph belong to the graph.
  if matches!(name, "VertexDelete" | "VertexAdd" | "EdgeAdd")
    && args.len() > 2
    && args[2..].iter().all(|o| match o {
      Expr::List(items) => items.iter().all(crate::syntax::is_rule_expr),
      one => crate::syntax::is_rule_expr(one),
    })
    && let changed = evaluate_function_call_ast(name, &args[..2])?
    && let Expr::FunctionCall {
      name: ref head,
      args: ref parts,
    } = changed
    && head == "Graph"
  {
    let mut parts = parts.to_vec();
    for option in &args[2..] {
      match option {
        Expr::List(items) => parts.extend(items.iter().cloned()),
        one => parts.push(one.clone()),
      }
    }
    return Ok(call("Graph", parts));
  }

  // VertexDelete[Graph[vertices, edges], v | {v1, v2, ...}] →
  //   remove the given vertices and every edge incident to them.
  if name == "VertexDelete" && args.len() == 2 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(vertices) = &gargs[0]
      && let Expr::List(edges) = &gargs[1]
    {
      use crate::evaluator::pattern_matching::expr_equal;
      // A List second argument denotes several vertices to delete; any
      // other expression denotes a single vertex (which may itself be a
      // list-valued vertex name).
      let to_delete: Vec<Expr> = match &args[1] {
        Expr::List(vs) => vs.iter().cloned().collect(),
        other => vec![other.clone()],
      };
      // Every requested vertex must be present, otherwise emit the
      // VertexDelete::inv message (showing the original second argument)
      // and leave the expression unevaluated.
      let all_valid = to_delete
        .iter()
        .all(|d| vertices.iter().any(|v| expr_equal(v, d)));
      if !all_valid {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "VertexDelete::inv: The argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(" in ".to_string()),
          crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
          crate::syntax::MessagePiece::Text(
            " is not a valid vertex.".to_string(),
          ),
        ]));
        return Ok(unevaluated(name, args));
      }
      let is_deleted = |v: &Expr| to_delete.iter().any(|d| expr_equal(v, d));
      // Helper: extract the two endpoints of an edge (possibly Labeled).
      fn vd_edge_vertices(e: &Expr) -> Option<(&Expr, &Expr)> {
        let inner = match e {
          Expr::FunctionCall { name, args }
            if name == "Labeled" && args.len() == 2 =>
          {
            &args[0]
          }
          _ => e,
        };
        match inner {
          Expr::FunctionCall { args: eargs, .. }
            if matches!(eargs.len(), 2 | 3) =>
          {
            Some((&eargs[0], &eargs[1]))
          }
          Expr::Rule {
            pattern,
            replacement,
          } => Some((pattern.as_ref(), replacement.as_ref())),
          _ => None,
        }
      }
      let new_vertices: Vec<Expr> = vertices
        .iter()
        .filter(|v| !is_deleted(v))
        .cloned()
        .collect();
      let new_edges: Vec<Expr> = edges
        .iter()
        .filter(|e| match vd_edge_vertices(e) {
          Some((a, b)) => !is_deleted(a) && !is_deleted(b),
          None => true,
        })
        .cloned()
        .collect();
      let mut result_args = vec![
        Expr::List(new_vertices.into()),
        Expr::List(new_edges.into()),
      ];
      // Preserve any trailing graph options.
      result_args.extend(gargs[2..].iter().cloned());
      return Ok(call("Graph", result_args));
    }
    return Ok(unevaluated(name, args));
  }

  // VertexContract[Graph[...], {v1, v2, ...}] → merge the listed vertices into
  // the first one (v1). If any listed vertex is absent, wolframscript leaves
  // the graph unchanged.
  if name == "VertexContract" && args.len() == 2 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
    {
      let Expr::List(vertices) = &args[1] else {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "VertexContract::inv: The argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(" in ".to_string()),
          crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
          crate::syntax::MessagePiece::Text(
            " is not a valid set of vertices.".to_string(),
          ),
        ]));
        return Ok(unevaluated(name, args));
      };
      // Vertices that the graph does not have are left out. A list of lists
      // contracts one set after another.
      let known = |set: &[Expr], graph: &[Expr]| -> Vec<Expr> {
        let Some(Expr::List(present)) = graph.first() else {
          return Vec::new();
        };
        set
          .iter()
          .filter(|v| {
            present
              .iter()
              .any(|p| crate::evaluator::pattern_matching::expr_equal(p, v))
          })
          .cloned()
          .collect()
      };
      let sets: Vec<Vec<Expr>> = if vertices
        .iter()
        .any(|v| matches!(v, Expr::List(_)))
        && known(vertices, gargs).is_empty()
        || vertices.iter().any(|v| {
          matches!(v, Expr::List(_))
            && known(std::slice::from_ref(v), gargs).is_empty()
        }) {
        vertices
          .iter()
          .map(|v| match v {
            Expr::List(set) => set.to_vec(),
            other => vec![other.clone()],
          })
          .collect()
      } else {
        vec![vertices.to_vec()]
      };
      // (Sets that share a vertex are one.)
      let mut merged: Vec<Vec<Expr>> = Vec::new();
      for set in sets {
        let set = known(&set, gargs);
        let shares = |other: &Vec<Expr>| {
          other.iter().any(|v| {
            set
              .iter()
              .any(|w| crate::evaluator::pattern_matching::expr_equal(v, w))
          })
        };
        match merged.iter().position(shares) {
          Some(k) => merged[k].extend(set),
          None => merged.push(set),
        }
      }
      let mut graph = args[0].clone();
      for set in merged {
        let Expr::FunctionCall { args: parts, .. } = &graph else {
          break;
        };
        if let Some(contracted) =
          crate::functions::graph::contract_vertices_in_graph(parts, &set)
        {
          graph = contracted;
        }
      }
      return Ok(graph);
    }
    return Ok(unevaluated(name, args));
  }

  // EdgeContract[Graph[...], u <-> v] → contract a single existing edge,
  // equivalent to VertexContract[graph, {u, v}] but only when that edge is
  // present (otherwise the graph is returned unchanged). A multi-edge list
  // argument is left unevaluated.
  if name == "EdgeContract" && args.len() == 2 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(edges) = &gargs[1]
      && let Some((u, v, directed)) =
        crate::functions::graph::edge_endpoints(&args[1])
    {
      use crate::evaluator::pattern_matching::expr_equal;
      let edge_present = edges.iter().any(|e| {
        match crate::functions::graph::edge_endpoints(e) {
          Some((a, b, ed)) if ed == directed => {
            if directed {
              expr_equal(&a, &u) && expr_equal(&b, &v)
            } else {
              (expr_equal(&a, &u) && expr_equal(&b, &v))
                || (expr_equal(&a, &v) && expr_equal(&b, &u))
            }
          }
          _ => false,
        }
      });
      if edge_present {
        return Ok(
          crate::functions::graph::contract_vertices_in_graph(gargs, &[u, v])
            .unwrap_or_else(|| args[0].clone()),
        );
      }
      return Ok(args[0].clone());
    }
    return Ok(unevaluated(name, args));
  }

  // GraphDisjointUnion[g1, g2, ...] → disjoint union with vertices relabeled to
  // consecutive integers 1..N (each graph shifted by the running vertex count).
  if name == "GraphDisjointUnion"
    && let Some((graphs, options)) =
      crate::functions::graph::split_graph_operands(args, 1)
  {
    let parsed: Vec<(&[Expr], &[Expr])> = graphs
      .iter()
      .map(|g| {
        let Expr::FunctionCall { args: ga, .. } = g else {
          unreachable!()
        };
        let (Expr::List(v), Expr::List(e)) = (&ga[0], &ga[1]) else {
          unreachable!()
        };
        (&v[..], &e[..])
      })
      .collect();
    let result = crate::functions::graph::graph_disjoint_union(&parsed);
    // Trailing options (e.g. `GraphLayout -> …`) configure the result and
    // are appended to it as-is.
    if options.is_empty() {
      return Ok(result);
    }
    let Expr::FunctionCall { args: rargs, .. } = &result else {
      return Ok(result);
    };
    let mut graph_args = rargs.to_vec();
    graph_args.extend(options.iter().cloned());
    return Ok(call("Graph", graph_args));
  }

  // GraphReciprocity[Graph[verts, edges]] → fraction of directed edges that are
  // reciprocated. Edgeless, mixed, and multigraphs stay unevaluated (without the
  // not-yet-implemented note), matching wolframscript.
  if name == "GraphReciprocity" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(edges) = &gargs[1]
      && let Some(result) = crate::functions::graph::graph_reciprocity(edges)
    {
      return Ok(result);
    }
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && let Some(Expr::List(edges)) = gargs.get(1)
      && !edges.is_empty()
    {
      crate::emit_message(
        "GraphReciprocity::supp: Mixed graphs and multigraphs are not \
         supported.",
      );
    }
    return Ok(unevaluated(name, args));
  }

  // EdgeAdd[Graph[vertices, edges], e | {e1, e2, ...}] →
  //   append the given edge(s) to the graph and add any new endpoint
  //   vertices (in order of first appearance). A directed edge a -> b
  //   (Rule / DirectedEdge) is stored as DirectedEdge[a, b]; an undirected
  //   edge a <-> b (TwoWayRule / UndirectedEdge) is stored as
  //   UndirectedEdge[a, b]. Existing edges are kept, so re-adding an edge
  //   yields a multigraph (matching Wolfram).
  if name == "EdgeAdd" && args.len() == 2 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(vertices) = &gargs[0]
      && let Expr::List(edges) = &gargs[1]
    {
      use crate::evaluator::pattern_matching::expr_equal;
      // Normalize an edge specification to its canonical stored form,
      // returning the canonical edge and its two endpoints. Returns None
      // for anything that is not a valid edge specification.
      fn ea_canonical(e: &Expr) -> Option<(Expr, Expr, Expr)> {
        match e {
          Expr::Rule {
            pattern,
            replacement,
          } => Some((
            call(
              "DirectedEdge",
              vec![(**pattern).clone(), (**replacement).clone()],
            ),
            (**pattern).clone(),
            (**replacement).clone(),
          )),
          Expr::FunctionCall { name, args }
            if name == "DirectedEdge" && matches!(args.len(), 2 | 3)
              || name == "UndirectedEdge" && args.len() == 3 =>
          {
            Some((e.clone(), args[0].clone(), args[1].clone()))
          }
          Expr::FunctionCall { name, args }
            if (name == "UndirectedEdge" || name == "TwoWayRule")
              && args.len() == 2 =>
          {
            Some((
              call("UndirectedEdge", vec![args[0].clone(), args[1].clone()]),
              args[0].clone(),
              args[1].clone(),
            ))
          }
          _ => None,
        }
      }
      // A List second argument denotes several edges to add; any other
      // expression denotes a single edge.
      let to_add: Vec<Expr> = match &args[1] {
        Expr::List(es) => es.iter().cloned().collect(),
        other => vec![other.clone()],
      };
      // Every requested edge must be a valid edge specification, otherwise
      // emit the EdgeAdd::inv message and leave the expression unevaluated.
      if to_add.iter().any(|e| ea_canonical(e).is_none()) {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "EdgeAdd::inv: The argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(" in ".to_string()),
          crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
          crate::syntax::MessagePiece::Text(
            " is not a valid edge.".to_string(),
          ),
        ]));
        return Ok(unevaluated(name, args));
      }
      let mut new_vertices: Vec<Expr> = vertices.iter().cloned().collect();
      let mut new_edges: Vec<Expr> = edges.iter().cloned().collect();
      for e in &to_add {
        let (canon, a, b) = ea_canonical(e).unwrap();
        for v in [a, b] {
          if !new_vertices.iter().any(|x| expr_equal(x, &v)) {
            new_vertices.push(v);
          }
        }
        new_edges.push(canon);
      }
      let mut result_args = vec![
        Expr::List(new_vertices.into()),
        Expr::List(new_edges.into()),
      ];
      // Preserve any trailing graph options.
      result_args.extend(gargs[2..].iter().cloned());
      return Ok(call("Graph", result_args));
    }
    return Ok(unevaluated(name, args));
  }

  // EdgeDelete[Graph[vertices, edges], e | {e1, e2, ...}] →
  //   remove the given edges (one matching occurrence per requested edge).
  //   Vertices are preserved. A directed edge a -> b (or DirectedEdge[a, b])
  //   matches the stored edge with the same orientation; an undirected edge
  //   a <-> b (or UndirectedEdge[a, b]) matches regardless of endpoint order.
  if name == "EdgeDelete" && args.len() == 2 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(vertices) = &gargs[0]
      && let Expr::List(edges) = &gargs[1]
    {
      use crate::evaluator::pattern_matching::expr_equal;
      // Canonical representation of an edge for matching: (directed?, a, b).
      // For undirected edges the endpoints are stored sorted by string form
      // so that a <-> b and b <-> a compare equal.
      fn edge_key(e: &Expr) -> Option<(bool, Expr, Expr)> {
        match e {
          Expr::Rule {
            pattern,
            replacement,
          } => Some((true, (**pattern).clone(), (**replacement).clone())),
          Expr::FunctionCall { name, args }
            if name == "DirectedEdge" && matches!(args.len(), 2 | 3) =>
          {
            Some((true, args[0].clone(), args[1].clone()))
          }
          Expr::FunctionCall { name, args }
            if (name == "UndirectedEdge" || name == "TwoWayRule")
              && matches!(args.len(), 2 | 3) =>
          {
            Some((false, args[0].clone(), args[1].clone()))
          }
          _ => None,
        }
      }
      // An edge with a tag is another one than that without.
      fn edge_tag(e: &Expr) -> Option<&Expr> {
        match e {
          Expr::FunctionCall { args, .. } => args.get(2),
          _ => None,
        }
      }
      fn edge_matches(a: &Expr, b: &Expr) -> bool {
        let same_tag = match (edge_tag(a), edge_tag(b)) {
          (Some(a), Some(b)) => expr_equal(a, b),
          (a, b) => a.is_none() && b.is_none(),
        };
        if !same_tag {
          return false;
        }
        match (edge_key(a), edge_key(b)) {
          (Some((da, a1, a2)), Some((db, b1, b2))) => {
            if da != db {
              return false;
            }
            if da {
              expr_equal(&a1, &b1) && expr_equal(&a2, &b2)
            } else {
              (expr_equal(&a1, &b1) && expr_equal(&a2, &b2))
                || (expr_equal(&a1, &b2) && expr_equal(&a2, &b1))
            }
          }
          _ => false,
        }
      }
      // A List second argument denotes several edges to delete; any other
      // expression denotes a single edge.
      let to_delete: Vec<Expr> = match &args[1] {
        Expr::List(es) => es.iter().cloned().collect(),
        other => vec![other.clone()],
      };
      // Every requested edge must occur (with enough multiplicity) in the
      // graph, otherwise emit the EdgeDelete::inv message and leave the
      // expression unevaluated.
      let mut remaining: Vec<Option<Expr>> =
        edges.iter().cloned().map(Some).collect();
      let mut deleted_indices: Vec<usize> = Vec::new();
      let mut all_valid = true;
      for d in &to_delete {
        let mut found = false;
        for (i, slot) in remaining.iter_mut().enumerate() {
          if let Some(stored) = slot
            && edge_matches(stored, d)
          {
            *slot = None;
            deleted_indices.push(i);
            found = true;
            break;
          }
        }
        if !found {
          all_valid = false;
          break;
        }
      }
      if !all_valid || to_delete.iter().any(|d| edge_key(d).is_none()) {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "EdgeDelete::inv: The argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(" in ".to_string()),
          crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
          crate::syntax::MessagePiece::Text(
            " is not a valid edge.".to_string(),
          ),
        ]));
        return Ok(unevaluated(name, args));
      }
      let new_edges: Vec<Expr> = remaining.into_iter().flatten().collect();
      let mut result_args =
        vec![Expr::List(vertices.clone()), Expr::List(new_edges.into())];
      // Preserve any trailing graph options.
      result_args.extend(gargs[2..].iter().cloned());
      return Ok(call("Graph", result_args));
    }
    return Ok(unevaluated(name, args));
  }

  // VertexIndex[Graph[vertices, edges], v] → 1-based position of v in VertexList[g]
  if name == "VertexIndex" && args.len() == 2 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(vertices) = &gargs[0]
    {
      let target = expr_to_string(&args[1]);
      if let Some(pos) =
        vertices.iter().position(|v| expr_to_string(v) == target)
      {
        return Ok(Expr::Integer(pos as i128 + 1));
      }
      // Vertex not present: emit message and return unevaluated.
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("VertexIndex::inv: The argument {target} in "),
        &unevaluated(name, args),
        " is not a valid vertex.",
      ));
    }
    return Ok(unevaluated(name, args));
  }

  // IndexGraph[graph] or IndexGraph[graph, r] — reindex vertices to integers
  if (name == "IndexGraph")
    && (args.len() == 1 || args.len() == 2)
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let Expr::List(vertices) = &gargs[0]
    && let Expr::List(edges) = &gargs[1]
  {
    let start: i128 = if args.len() == 2 {
      if let Expr::Integer(n) = &args[1] {
        *n
      } else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "IndexGraph::int: Integer expected at position 2 in ",
          &unevaluated(name, args),
          ".",
        ));
        return Ok(unevaluated(name, args));
      }
    } else {
      1
    };

    // Build mapping from old vertex to new integer index
    let mut vertex_map = std::collections::HashMap::new();
    for (i, v) in vertices.iter().enumerate() {
      vertex_map.insert(expr_to_string(v), Expr::Integer(start + i as i128));
    }

    let new_vertices: Vec<Expr> = (0..vertices.len())
      .map(|i| Expr::Integer(start + i as i128))
      .collect();

    let new_edges: Vec<Expr> = edges
      .iter()
      .map(|e| {
        if let Expr::FunctionCall {
          name: ename,
          args: eargs,
        } = e
          && matches!(eargs.len(), 2 | 3)
        {
          let new_args: Vec<Expr> = eargs
            .iter()
            .map(|a| {
              vertex_map
                .get(&expr_to_string(a))
                .cloned()
                .unwrap_or_else(|| a.clone())
            })
            .collect();
          Expr::FunctionCall {
            name: ename.clone(),
            args: new_args.into(),
          }
        } else {
          e.clone()
        }
      })
      .collect();

    return Ok(call(
      "Graph",
      vec![
        Expr::List(new_vertices.into()),
        Expr::List(new_edges.into()),
      ],
    ));
  }

  // VertexAdd[graph, v] or VertexAdd[graph, {v1, v2, ...}] — add vertices to a graph
  if name == "VertexAdd"
    && args.len() == 2
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let Expr::List(vertices) = &gargs[0]
    && let Expr::List(edges) = &gargs[1]
  {
    let existing: std::collections::HashSet<String> =
      vertices.iter().map(expr_to_string).collect();
    let mut new_vertices = vertices.clone();

    let to_add = match &args[1] {
      Expr::List(vs) => vs.clone(),
      other => vec![other.clone()].into(),
    };

    for v in to_add {
      if !existing.contains(&expr_to_string(&v)) {
        new_vertices.push(v);
      }
    }

    return Ok(call(
      "Graph",
      vec![Expr::List(new_vertices), Expr::List(edges.clone())],
    ));
  }

  // GraphIntersection[g1, g2, ..., opts] — intersection of graphs (union
  // vertices, intersect edges). Trailing options configure the result and
  // are passed through as-is.
  if name == "GraphIntersection"
    && let Some((graph_args, options)) =
      crate::functions::graph::split_graph_operands(args, 2)
  {
    let graphs: Vec<(&crate::ExprList, &crate::ExprList)> = graph_args
      .iter()
      .map(|arg| {
        let Expr::FunctionCall { args: ga, .. } = arg else {
          unreachable!()
        };
        let (Expr::List(vs), Expr::List(es)) = (&ga[0], &ga[1]) else {
          unreachable!()
        };
        (vs, es)
      })
      .collect();

    // Union of all vertices (preserving order, no duplicates)
    let mut seen = std::collections::HashSet::new();
    let mut all_vertices = Vec::new();
    for (vs, _) in &graphs {
      for v in *vs {
        let key = expr_to_string(v);
        if seen.insert(key) {
          all_vertices.push(v.clone());
        }
      }
    }

    // Intersection of edges: keep only edges present in all graphs
    let (_, first_edges) = &graphs[0];
    let edge_sets: Vec<std::collections::HashSet<String>> = graphs[1..]
      .iter()
      .map(|(_, es)| es.iter().map(expr_to_string).collect())
      .collect();

    let common_edges: Vec<Expr> = first_edges
      .iter()
      .filter(|e| {
        let es = expr_to_string(e);
        edge_sets.iter().all(|set| set.contains(&es))
      })
      .cloned()
      .collect();

    let mut result_args = vec![
      Expr::List(all_vertices.into()),
      Expr::List(common_edges.into()),
    ];
    result_args.extend(options.iter().cloned());
    return Ok(call("Graph", result_args));
  }

  // EdgeQ[graph, edge] — True if edge exists in graph
  if name == "EdgeQ"
    && args.len() == 2
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let Expr::List(edges) = &gargs[1]
  {
    let edge_str = expr_to_string(&args[1]);
    let found = edges.iter().any(|e| expr_to_string(e) == edge_str);
    return Ok(bool_expr(found));
  }
  // What is no graph has no edges.
  if name == "EdgeQ"
    && args.len() == 2
    && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Graph")
  {
    return Ok(bool_expr(false));
  }

  // EdgeRules[graph] — the edges as a list of rules (undirected edges
  // become rules too), in edge-list order. Non-graphs emit ::graph.
  if name == "EdgeRules" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(edges) = &gargs[1]
    {
      let mut rules: Vec<Expr> = Vec::with_capacity(edges.len());
      for edge in edges {
        let (from, to) = match edge {
          Expr::FunctionCall { name, args: eargs }
            if (name == "DirectedEdge" || name == "UndirectedEdge")
              && matches!(eargs.len(), 2 | 3) =>
          {
            (eargs[0].clone(), eargs[1].clone())
          }
          Expr::Rule {
            pattern,
            replacement,
          } => ((**pattern).clone(), (**replacement).clone()),
          _ => {
            return Ok(unevaluated("EdgeRules", args));
          }
        };
        rules.push(rule_expr(from, to));
      }
      return Ok(Expr::List(rules.into()));
    }
    // A symbol waits silently for a graph.
    if matches!(&args[0], Expr::Identifier(_)) {
      return Ok(unevaluated("EdgeRules", args));
    }
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "EdgeRules::graph: A graph object is expected at position 1 in EdgeRules[",
      &args[0],
      "].",
    ));
    return Ok(unevaluated("EdgeRules", args));
  }

  // VertexQ[graph, vertex] — True if vertex is in graph. Anything that is
  // not a Graph in the first slot gives False (no message), like
  // wolframscript.
  if name == "VertexQ" && args.len() == 2 {
    let found = if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(vertices) = &gargs[0]
    {
      let vertex_str = expr_to_string(&args[1]);
      vertices.iter().any(|v| expr_to_string(v) == vertex_str)
    } else {
      false
    };
    return Ok(bool_expr(found));
  }

  // GraphQ[expr] — True iff expr is a valid Graph object
  if name == "GraphQ" && args.len() == 1 {
    // A valid edge is a 2-argument UndirectedEdge / DirectedEdge / Rule.
    fn is_valid_edge(e: &Expr) -> bool {
      match e {
        Expr::FunctionCall { name, args }
          if (name == "UndirectedEdge"
            || name == "DirectedEdge"
            || name == "Rule")
            && args.len() == 2 =>
        {
          true
        }
        // `a -> b` (parsed as a Rule node) denotes a directed edge.
        Expr::Rule { .. } => true,
        _ => false,
      }
    }
    let is_graph = if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    {
      gname == "Graph"
        && match gargs.as_slice() {
          // Graph[edges] — single list of valid edges
          [Expr::List(edges)] => edges.iter().all(is_valid_edge),
          // Graph[vertices, edges, ...] — vertices and edges lists,
          // every edge must be a valid edge expression
          [Expr::List(_vertices), Expr::List(edges), options @ ..] => {
            edges.iter().all(is_valid_edge)
              && options.iter().all(is_graph_option)
          }
          _ => false,
        }
    } else {
      false
    };
    return Ok(bool_expr(is_graph));
  }

  // Graph analysis helper: extract adjacency list from graph
  // UndirectedGraphQ[graph] — True if all edges are undirected
  if name == "UndirectedGraphQ" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(edges) = &gargs[1]
    {
      let all_undirected = edges.iter().all(|e| {
        matches!(e, Expr::FunctionCall { name, .. } if name == "UndirectedEdge")
      });
      return Ok(bool_expr(all_undirected));
    }
    return Ok(bool_expr(false));
  }

  // DirectedGraphQ[graph] — True if all edges are directed
  if name == "DirectedGraphQ" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(edges) = &gargs[1]
    {
      let all_directed = edges.iter().all(|e| {
        matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedEdge")
      });
      return Ok(bool_expr(all_directed));
    }
    return Ok(bool_expr(false));
  }

  // MixedGraphQ[graph] — True if the graph has both directed and undirected
  // edges.
  if name == "MixedGraphQ" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(edges) = &gargs[1]
    {
      let has_directed = edges.iter().any(|e| {
        matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedEdge")
      });
      let has_undirected = edges.iter().any(|e| {
        matches!(e, Expr::FunctionCall { name, .. } if name == "UndirectedEdge")
      });
      return Ok(bool_expr(has_directed && has_undirected));
    }
    return Ok(bool_expr(false));
  }

  // MultigraphQ[graph] — True if the graph has parallel edges (two edges with
  // the same endpoints and orientation, including repeated self-loops).
  // Directed u->v and v->u are distinct; undirected u<->v and v<->u are not.
  if name == "MultigraphQ" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(edges) = &gargs[1]
    {
      let mut seen: std::collections::HashSet<String> =
        std::collections::HashSet::new();
      let mut multi = false;
      for e in edges {
        if let Expr::FunctionCall { name: en, args: ea } = e
          && ea.len() == 2
        {
          let a = expr_to_string(&ea[0]);
          let b = expr_to_string(&ea[1]);
          let key = match en.as_str() {
            "DirectedEdge" => format!("D\0{a}\0{b}"),
            "UndirectedEdge" => {
              let (x, y) = if a <= b { (&a, &b) } else { (&b, &a) };
              format!("U\0{x}\0{y}")
            }
            _ => continue,
          };
          if !seen.insert(key) {
            multi = true;
            break;
          }
        }
      }
      return Ok(bool_expr(multi));
    }
    return Ok(bool_expr(false));
  }

  // WeightedGraphQ[graph] — True if the graph carries explicit edge or vertex
  // weights (an EdgeWeight/VertexWeight option set to something other than
  // Automatic).
  // VertexReplace / the weighted-kind predicates / the annotation readers and
  // writers all work on the Graph[vertices, edges, opts…] object.
  if name == "VertexReplace" && args.len() == 2 {
    return crate::functions::graph::vertex_replace_ast(args);
  }
  if matches!(name, "EdgeWeightedGraphQ" | "VertexWeightedGraphQ")
    && args.len() == 1
  {
    return crate::functions::graph::weighted_kind_q_ast(name, args);
  }
  // Symbols, numbers and strings carry no annotations.
  if name == "AnnotationValue" && args.len() == 2 && is_plain_atom(&args[0]) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "AnnotationValue::pvobj: ",
      &args[0],
      " is not an object with annotations.",
    ));
    return Ok(unevaluated(name, args));
  }
  if matches!(name, "AnnotationValue" | "PropertyValue") && args.len() == 2 {
    return crate::functions::graph::graph_annotation_ast(name, args);
  }
  if name == "AnnotationKeys" && args.len() == 1 {
    return crate::functions::graph::graph_annotation_keys_ast(args);
  }
  if name == "AnnotationDelete" && (args.len() == 1 || args.len() == 2) {
    return crate::functions::graph::graph_annotation_delete_ast(args);
  }
  if name == "SetProperty" && args.len() == 2 {
    return crate::functions::graph::graph_set_property_ast(args);
  }
  if name == "PropertyList" && args.len() == 1 {
    return crate::functions::graph::graph_property_list_ast(args);
  }
  if name == "EdgeTaggedGraph" && !args.is_empty() {
    return crate::functions::graph::edge_tagged_graph_ast(args);
  }
  if name == "EdgeTaggedGraphQ" && args.len() == 1 {
    return crate::functions::graph::edge_tagged_graph_q_ast(args);
  }
  if name == "EdgeTags" && args.len() == 1 {
    return crate::functions::graph::edge_tags_ast(args);
  }
  if name == "WeightedGraphQ" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
    {
      let has_weight = gargs.iter().any(|a| match a {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(),
          Expr::Identifier(s) if s == "EdgeWeight" || s == "VertexWeight") =>
        {
          !matches!(replacement.as_ref(),
            Expr::Identifier(s) if s == "Automatic")
        }
        _ => false,
      });
      return Ok(bool_expr(has_weight));
    }
    return Ok(bool_expr(false));
  }

  // TreeGraphQ[graph] — True if graph is a tree (connected, n-1 edges for n vertices)
  if name == "TreeGraphQ" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    {
      let n = vertices.len();
      // A tree has exactly n-1 edges and is connected
      if edges.len() + 1 != n {
        return Ok(bool_expr(false));
      }
      // Check connectivity via BFS/DFS
      let (pg_graph, _pg_idx) = build_undirected_graph(vertices, edges);
      let connected = is_connected_pg(&pg_graph);
      return Ok(bool_expr(connected));
    }
    return Ok(bool_expr(false));
  }

  // AcyclicGraphQ[graph] — True if graph has no cycles
  if name == "AcyclicGraphQ" && args.len() == 1 {
    return Ok(bool_expr(crate::functions::graph::acyclic_graph_q(
      &args[0],
    )));
  }

  // EulerianGraphQ[graph] — True if graph has an Eulerian circuit
  if name == "EulerianGraphQ" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    {
      let n = vertices.len();
      if n == 0 || edges.is_empty() {
        return Ok(bool_expr(n > 0));
      }

      let is_directed = edges.iter().any(|e| {
        matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedEdge")
      });

      if is_directed {
        // Directed: connected + every vertex has equal in-degree and out-degree
        let vertex_index: std::collections::HashMap<String, usize> = vertices
          .iter()
          .enumerate()
          .map(|(i, v)| (expr_to_string(v), i))
          .collect();
        let mut in_deg = vec![0usize; n];
        let mut out_deg = vec![0usize; n];
        for edge in edges {
          if let Expr::FunctionCall { args: eargs, .. } = edge
            && matches!(eargs.len(), 2 | 3)
          {
            let from_str = expr_to_string(&eargs[0]);
            let to_str = expr_to_string(&eargs[1]);
            if let (Some(&fi), Some(&ti)) =
              (vertex_index.get(&from_str), vertex_index.get(&to_str))
            {
              out_deg[fi] += 1;
              in_deg[ti] += 1;
            }
          }
        }
        let balanced = (0..n).all(|i| in_deg[i] == out_deg[i]);
        let connected = is_connected_pg(&{
          let (g, _) = build_undirected_graph(vertices, edges);
          g
        });
        return Ok(bool_expr(balanced && connected));
      }
      // Undirected: connected + all vertices have even degree
      let (pg_graph, _pg_idx) = build_undirected_graph(vertices, edges);
      let all_even = pg_graph
        .node_indices()
        .all(|ni| pg_graph.neighbors(ni).count() % 2 == 0);
      let connected = is_connected_pg(&pg_graph);
      return Ok(bool_expr(all_even && connected));
    }
    return Ok(bool_expr(false));
  }

  if matches!(
    name,
    "GraphDistance"
      | "GraphDistanceMatrix"
      | "VertexEccentricity"
      | "GraphDiameter"
      | "GraphRadius"
      | "GraphCenter"
      | "GraphPeriphery"
      | "EccentricityCentrality"
      | "ClosenessCentrality"
      | "RadialityCentrality"
      | "MeanGraphDistance"
      | "GraphLinkEfficiency"
  ) && !args.is_empty()
  {
    return match crate::functions::graph_distance::graph_distance_function(
      name, args,
    ) {
      Some(result) => crate::evaluator::evaluate_expr_to_expr(&result),
      None => Ok(unevaluated(name, args)),
    };
  }

  if name == "GraphAssortativity" && args.len() == 1 {
    return crate::functions::graph::graph_assortativity_ast(args);
  }

  if matches!(name, "AdjacencyList" | "IncidenceList" | "EdgeIndex")
    && (args.len() == 1 || args.len() == 2)
  {
    return crate::functions::graph::graph_accessor_ast(name, args);
  }

  if name == "HermiteDecomposition" && args.len() == 1 {
    return crate::functions::linear_algebra_ast::hermite_decomposition_ast(
      args,
    );
  }

  if matches!(
    name,
    "GlobalClusteringCoefficient"
      | "MeanClusteringCoefficient"
      | "GraphDensity"
      | "MeanDegreeConnectivity"
  ) && args.len() == 1
  {
    return crate::functions::graph::graph_metric_ast(name, args);
  }

  if name == "PlanarGraphQ" && args.len() == 1 {
    return crate::functions::graph::planar_graph_q_ast(args);
  }

  if name == "GraphHub" && (args.len() == 1 || args.len() == 2) {
    return crate::functions::graph::graph_hub_ast(args);
  }

  if name == "MeanNeighborDegree" && args.len() == 1 {
    return crate::functions::graph::mean_neighbor_degree_ast(args);
  }

  if matches!(
    name,
    "HamiltonianGraphQ"
      | "BipartiteGraphQ"
      | "CompleteGraphQ"
      | "LoopFreeGraphQ"
      | "PathGraphQ"
      | "EmptyGraphQ"
      | "SimpleGraphQ"
  ) && args.len() == 1
  {
    return crate::functions::graph::graph_predicate_ast(name, args);
  }

  if name == "NeighborhoodGraph" && (args.len() == 2 || args.len() == 3) {
    return crate::functions::graph::neighborhood_graph_ast(args);
  }

  if name == "Subgraph"
    && args.len() >= 2
    && args[2..]
      .iter()
      .all(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
  {
    return crate::functions::graph::subgraph_ast(args);
  }

  if name == "GraphElementData" {
    return crate::functions::graph::graph_element_data_ast(args);
  }

  if name == "HighlightGraph" && args.len() >= 2 {
    return crate::functions::graph::highlight_graph_ast(args);
  }

  if name == "ExampleData" && args.len() <= 2 {
    return crate::functions::example_data::example_data_ast(args);
  }

  if name == "LineGraph" && args.len() == 1 {
    return crate::functions::graph::line_graph_ast(args);
  }

  if name == "FindClique" && (1..=3).contains(&args.len()) {
    return crate::functions::graph::find_clique_ast(args);
  }

  if name == "KCoreComponents" && (args.len() == 2 || args.len() == 3) {
    return crate::functions::graph::k_core_components_ast(args);
  }

  if (name == "EdgeConnectivity" || name == "VertexConnectivity")
    && (args.len() == 1 || args.len() == 3)
  {
    return crate::functions::graph::connectivity_ast(name, args);
  }

  // The second argument of a centrality is the kind of edges that count, or
  // a number.
  if matches!(
    name,
    "DegreeCentrality" | "EigenvectorCentrality" | "PageRankCentrality"
  ) && let [graph @ Expr::FunctionCall { name: head, .. }, kind] = args
    && head == "Graph"
    && !super::arg_count::is_option_arg(kind)
    && match name {
      "PageRankCentrality" => {
        !crate::functions::predicate_ast::is_numeric_q(kind)
      }
      _ => !matches!(kind, Expr::String(s) if s == "In" || s == "Out"),
    }
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "{name}::inv: The argument {{}} in {{}} is not a valid {}.",
        if name == "PageRankCentrality" {
          "Parameter"
        } else {
          "parameter"
        }
      ),
      &[kind, &call(name, vec![graph.clone(), kind.clone()])],
    ));
    return Ok(unevaluated(name, args));
  }
  if name == "HITSCentrality"
    && let [graph @ Expr::FunctionCall { name: head, .. }, extra] = args
    && head == "Graph"
    && !super::arg_count::is_option_arg(extra)
  {
    let call = call(name, vec![graph.clone(), extra.clone()]);
    crate::emit_message(&crate::syntax::format_message_slots(
      "HITSCentrality::nonopt: Options expected (instead of {}) beyond \
       position 1 in {}. An option must be a rule or a list of rules.",
      &[extra, &call],
    ));
    return Ok(unevaluated(name, args));
  }
  // The centrality of outgoing edges is that of the reversed graph.
  if name == "EigenvectorCentrality"
    && let [graph, Expr::String(kind)] = args
    && (kind == "In" || kind == "Out")
  {
    let graph = if kind == "In" {
      graph.clone()
    } else {
      evaluate_function_call_ast("ReverseGraph", std::slice::from_ref(graph))?
    };
    return evaluate_function_call_ast(name, &[graph]);
  }

  // DegreeCentrality[graph] — degree centrality of each vertex
  if name == "DegreeCentrality"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    let (pg_graph, _) = build_undirected_graph(vertices, edges);
    // DegreeCentrality returns raw vertex degree (not normalized)
    let centralities: Vec<Expr> = pg_graph
      .node_indices()
      .map(|ni| Expr::Integer(pg_graph.neighbors(ni).count() as i128))
      .collect();
    return Ok(Expr::List(centralities.into()));
  }

  if let ("GraphComplement", [graph]) = (name, args)
    && let Some(complement) =
      crate::functions::graph::directed_graph_complement(graph)
  {
    return Ok(complement);
  }
  if let ("GraphPower", [graph, k]) = (name, args)
    && let Some(k) = expr_to_i128(k)
    && k >= 1
    && let Some(power) = crate::functions::graph::directed_graph_power(graph, k)
  {
    return Ok(power);
  }

  // GraphComplement[graph] — complement of a graph
  if name == "GraphComplement"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    let n = vertices.len();
    // Build set of existing edges
    let vertex_strs: Vec<String> =
      vertices.iter().map(expr_to_string).collect();
    let mut edge_set = std::collections::HashSet::new();
    for edge in edges {
      if let Expr::FunctionCall { args: eargs, .. } = edge
        && matches!(eargs.len(), 2 | 3)
      {
        let a = expr_to_string(&eargs[0]);
        let b = expr_to_string(&eargs[1]);
        edge_set.insert((a.clone(), b.clone()));
        edge_set.insert((b, a));
      }
    }
    // Build complement edges
    let mut comp_edges = Vec::new();
    for i in 0..n {
      for j in (i + 1)..n {
        if !edge_set.contains(&(vertex_strs[i].clone(), vertex_strs[j].clone()))
        {
          comp_edges.push(call(
            "UndirectedEdge",
            vec![vertices[i].clone(), vertices[j].clone()],
          ));
        }
      }
    }
    return Ok(call(
      "Graph",
      vec![Expr::List(vertices.clone()), Expr::List(comp_edges.into())],
    ));
  }

  // GraphUnion[g1, g2, ..., opts] — graph whose vertices are the (sorted)
  // union of the inputs' vertices and whose edges are the union of their
  // edges, kept in first-seen order without repetitions. Trailing options (e.g. `GraphLayout -> "CircularEmbedding"`)
  // configure the result and are passed through as-is.
  if name == "GraphUnion"
    && let Some((graphs, options)) =
      crate::functions::graph::split_graph_operands(args, 2)
  {
    let mut vertices: Vec<Expr> = Vec::new();
    let mut vertex_seen = std::collections::HashSet::new();
    let mut edges: Vec<Expr> = Vec::new();
    let mut edge_seen = std::collections::HashSet::new();
    for g in graphs {
      let Expr::FunctionCall { args: ga, .. } = g else {
        unreachable!()
      };
      if let Expr::List(vs) = &ga[0] {
        for v in vs {
          if vertex_seen.insert(expr_to_string(v)) {
            vertices.push(v.clone());
          }
        }
      }
      if let Expr::List(es) = &ga[1] {
        for edge in es {
          if let Some(key) = crate::functions::graph::edge_identity(edge)
            && edge_seen.insert(key)
          {
            edges.push(edge.clone());
          }
        }
      }
    }
    crate::functions::list_helpers_ast::stable_sort_by(
      &mut vertices,
      crate::functions::list_helpers_ast::canonical_cmp,
    );
    crate::functions::graph::order_mixed_edges(&mut edges);
    let mut graph_args =
      vec![Expr::List(vertices.into()), Expr::List(edges.into())];
    graph_args.extend(options.iter().cloned());
    return Ok(call("Graph", graph_args));
  }

  // GraphDifference[g1, g2] — g1 with the edges of g2 removed. Vertices and
  // surviving edges keep g1's order.
  if name == "GraphDifference"
    && args.len() == 2
    && let (
      Expr::FunctionCall { name: n1, args: a1 },
      Expr::FunctionCall { name: n2, args: a2 },
    ) = (&args[0], &args[1])
    && n1 == "Graph"
    && n2 == "Graph"
    && a1.len() >= 2
    && a2.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges1)) = (&a1[0], &a1[1])
    && let Expr::List(edges2) = &a2[1]
  {
    let edge_key = crate::functions::graph::edge_identity;
    let remove: std::collections::HashSet<(bool, String, String)> =
      edges2.iter().filter_map(edge_key).collect();
    let mut kept: Vec<Expr> = edges1
      .iter()
      .filter(|e| edge_key(e).is_none_or(|k| !remove.contains(&k)))
      .cloned()
      .collect();
    crate::functions::graph::order_mixed_edges(&mut kept);
    return Ok(call(
      "Graph",
      vec![Expr::List(vertices.clone()), Expr::List(kept.into())],
    ));
  }

  if let ("GraphPower", [Expr::FunctionCall { name: graph, .. }]) = (name, args)
    && graph == "Graph"
  {
    return evaluate_function_call_ast(
      name,
      &[args[0].clone(), Expr::Integer(1)],
    );
  }
  // GraphPower[graph, k] — connect every pair of distinct vertices whose
  // graph distance is at most k. Edges are listed in vertex-index order.
  if name == "GraphPower"
    && args.len() == 2
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    && let Some(k) = expr_to_i128(&args[1])
    && k >= 1
  {
    let n = vertices.len();
    let vertex_strs: Vec<String> =
      vertices.iter().map(expr_to_string).collect();
    // Index-based adjacency from the edge list.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for edge in edges {
      if let Expr::FunctionCall { args: eargs, .. } = edge
        && matches!(eargs.len(), 2 | 3)
        && let (Some(a), Some(b)) = (
          vertex_strs
            .iter()
            .position(|v| v == &expr_to_string(&eargs[0])),
          vertex_strs
            .iter()
            .position(|v| v == &expr_to_string(&eargs[1])),
        )
      {
        adj[a].push(b);
        adj[b].push(a);
      }
    }
    // BFS distance from each source, then connect pairs within distance k.
    let mut power_edges = Vec::new();
    for i in 0..n {
      let mut dist = vec![usize::MAX; n];
      dist[i] = 0;
      let mut queue = std::collections::VecDeque::from([i]);
      while let Some(u) = queue.pop_front() {
        for &w in &adj[u] {
          if dist[w] == usize::MAX {
            dist[w] = dist[u] + 1;
            queue.push_back(w);
          }
        }
      }
      for j in (i + 1)..n {
        if dist[j] != usize::MAX && (dist[j] as i128) <= k {
          power_edges.push(call(
            "UndirectedEdge",
            vec![vertices[i].clone(), vertices[j].clone()],
          ));
        }
      }
    }
    return Ok(call(
      "Graph",
      vec![Expr::List(vertices.clone()), Expr::List(power_edges.into())],
    ));
  }

  // VertexOutComponent[graph, v(, k)] — vertices reachable from v (following
  // directed edges forwards). VertexInComponent[graph, v(, k)] — vertices
  // that can reach v (following them backwards).
  if (name == "VertexOutComponent" || name == "VertexInComponent")
    && (args.len() == 2 || args.len() == 3)
  {
    return crate::functions::graph::vertex_reach_component_ast(
      name,
      args,
      name == "VertexOutComponent",
    );
  }

  // EigenvectorCentrality[graph] — principal eigenvector of the (undirected)
  // adjacency matrix, normalized so the entries sum to 1.
  if name == "EigenvectorCentrality"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    let n = vertices.len();
    if n == 0 {
      return Ok(Expr::List(vec![].into()));
    }
    let mut idx: std::collections::HashMap<String, usize> =
      std::collections::HashMap::new();
    for (i, v) in vertices.iter().enumerate() {
      idx.insert(expr_to_string(v), i);
    }
    let is_directed = edges.iter().any(|e| {
      matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedEdge")
    });

    if is_directed {
      // Directed eigenvector centrality is the Perron eigenvector of the
      // in-adjacency (a vertex is central if central vertices point to it),
      // supported only on the dominant strongly-connected component. Vertices
      // outside it — and every vertex of an acyclic graph — get 0.
      let mut in_adj = vec![vec![0.0_f64; n]; n];
      for e in edges {
        if let Some((u, v, _)) = crate::functions::graph::edge_endpoints(e)
          && let (Some(&i), Some(&j)) =
            (idx.get(&expr_to_string(&u)), idx.get(&expr_to_string(&v)))
        {
          in_adj[j][i] += 1.0; // edge i -> j is an in-edge to j
        }
      }
      // Strongly-connected components come from ConnectedComponents.
      let comps =
        evaluate_function_call_ast_inner("ConnectedComponents", args)?;
      let sccs: Vec<Vec<usize>> = match &comps {
        Expr::List(cs) => cs
          .iter()
          .filter_map(|c| match c {
            Expr::List(vs) => Some(
              vs.iter()
                .filter_map(|v| idx.get(&expr_to_string(v)).copied())
                .collect(),
            ),
            _ => None,
          })
          .collect(),
        _ => vec![],
      };
      // Perron eigenpair of each cyclic SCC; keep those of maximal eigenvalue.
      let mut best_lambda = 0.0_f64;
      let mut best: Vec<(Vec<usize>, Vec<f64>)> = Vec::new();
      for scc in &sccs {
        if scc.len() < 2 {
          continue;
        }
        let sub: Vec<Vec<f64>> = scc
          .iter()
          .map(|&ga| scc.iter().map(|&gb| in_adj[ga][gb]).collect())
          .collect();
        let (lambda, vec) = crate::functions::graph::perron_eigenpair(&sub);
        if lambda > best_lambda + 1e-9 {
          best_lambda = lambda;
          best = vec![(scc.clone(), vec)];
        } else if (lambda - best_lambda).abs() <= 1e-9 {
          best.push((scc.clone(), vec));
        }
      }
      let mut result = vec![0.0_f64; n];
      if best_lambda > 1e-9 {
        for (scc, vec) in &best {
          for (a, &g) in scc.iter().enumerate() {
            result[g] = vec[a];
          }
        }
        let total: f64 = result.iter().sum();
        if total != 0.0 {
          for x in &mut result {
            *x /= total;
          }
        }
      }
      return Ok(Expr::List(result.into_iter().map(Expr::Real).collect()));
    }

    let mut adj = vec![vec![0.0_f64; n]; n];
    for e in edges {
      if let Some((u, v, _directed)) =
        crate::functions::graph::edge_endpoints(e)
        && let (Some(&i), Some(&j)) =
          (idx.get(&expr_to_string(&u)), idx.get(&expr_to_string(&v)))
      {
        adj[i][j] += 1.0;
        if i != j {
          adj[j][i] += 1.0;
        }
      }
    }
    let centrality = crate::functions::graph::eigenvector_centrality(&adj);
    return Ok(Expr::List(centrality.into_iter().map(Expr::Real).collect()));
  }

  // KatzCentrality[graph, alpha] / KatzCentrality[graph, alpha, beta] —
  // solves (I - alpha A) x = beta * 1 (beta defaults to 1).
  if name == "KatzCentrality"
    && (args.len() == 2 || args.len() == 3)
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    && let Some(alpha) = crate::functions::math_ast::expr_to_f64(&args[1])
  {
    let n = vertices.len();
    // beta defaults to 1 for every vertex; a scalar third argument is used for
    // all vertices, and a length-n list gives a per-vertex bias vector.
    let beta: Vec<f64> = if args.len() == 3 {
      match &args[2] {
        Expr::List(bs) if bs.len() == n => {
          let vals: Option<Vec<f64>> = bs
            .iter()
            .map(crate::functions::math_ast::expr_to_f64)
            .collect();
          match vals {
            Some(v) => v,
            None => vec![1.0; n],
          }
        }
        other => {
          vec![crate::functions::math_ast::expr_to_f64(other).unwrap_or(1.0); n]
        }
      }
    } else {
      vec![1.0; n]
    };
    let mut idx: std::collections::HashMap<String, usize> =
      std::collections::HashMap::new();
    for (i, v) in vertices.iter().enumerate() {
      idx.insert(expr_to_string(v), i);
    }
    // Katz centrality solves x = alpha A^T x + beta, i.e. a vertex gains
    // centrality from its in-neighbors. Edge u -> v therefore contributes to
    // adj[v][u]; undirected edges contribute both ways.
    let mut adj = vec![vec![0.0_f64; n]; n];
    for e in edges {
      if let Some((u, v, directed)) = crate::functions::graph::edge_endpoints(e)
        && let (Some(&i), Some(&j)) =
          (idx.get(&expr_to_string(&u)), idx.get(&expr_to_string(&v)))
      {
        adj[j][i] += 1.0;
        if !directed && i != j {
          adj[i][j] += 1.0;
        }
      }
    }
    if let Some(centrality) =
      crate::functions::graph::katz_centrality(&adj, alpha, &beta)
    {
      return Ok(Expr::List(centrality.into_iter().map(Expr::Real).collect()));
    }
  }

  // PageRankCentrality[graph] / PageRankCentrality[graph, alpha] — PageRank
  // with damping factor alpha (default 0.85).
  if name == "PageRankCentrality"
    && (args.len() == 1 || args.len() == 2)
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    let alpha = if args.len() == 2 {
      crate::functions::math_ast::expr_to_f64(&args[1]).unwrap_or(0.85)
    } else {
      0.85
    };
    let n = vertices.len();
    let mut idx: std::collections::HashMap<String, usize> =
      std::collections::HashMap::new();
    for (i, v) in vertices.iter().enumerate() {
      idx.insert(expr_to_string(v), i);
    }
    let mut adj = vec![vec![0.0_f64; n]; n];
    for e in edges {
      if let Some((u, v, directed)) = crate::functions::graph::edge_endpoints(e)
        && let (Some(&i), Some(&j)) =
          (idx.get(&expr_to_string(&u)), idx.get(&expr_to_string(&v)))
        // A self-loop carries no rank, as in wolframscript: a vertex
        // whose only edge is one is dangling.
        && i != j
      {
        adj[i][j] += 1.0;
        // Only undirected edges contribute a reverse transition; directed
        // edges let PageRank flow one way.
        if !directed {
          adj[j][i] += 1.0;
        }
      }
    }
    if let Some(centrality) =
      crate::functions::graph::pagerank_centrality(&adj, alpha)
    {
      return Ok(Expr::List(centrality.into_iter().map(Expr::Real).collect()));
    }
  }

  // BetweennessCentrality[graph] — betweenness centrality for each vertex
  if name == "BetweennessCentrality"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    let edge_pairs = indexed_edges(vertices, edges);
    let (centrality, _) =
      crate::functions::graph::betweenness(vertices.len(), &edge_pairs);
    return Ok(Expr::List(centrality.into_iter().map(Expr::Real).collect()));
  }

  // EdgeBetweennessCentrality[graph] — betweenness for each edge (in EdgeList
  // order): the number of shortest paths over all vertex pairs through it.
  if name == "EdgeBetweennessCentrality"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    let edge_pairs = indexed_edges(vertices, edges);
    let eb = crate::functions::graph::edge_betweenness_centrality(
      vertices.len(),
      &edge_pairs,
    );
    return Ok(Expr::List(eb.into_iter().map(Expr::Real).collect()));
  }

  // LocalClusteringCoefficient[graph] — local clustering coefficient for each vertex
  if name == "LocalClusteringCoefficient"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    let n = vertices.len();
    // Directed graphs: fraction of in -> v -> out paths closed by a back arc.
    if let Some(local) =
      crate::functions::graph::directed_local_clustering(&args[0])
    {
      let coefficients: Vec<Expr> = local
        .into_iter()
        .map(|(closed, total)| {
          if total == 0 {
            Expr::Integer(0)
          } else {
            crate::evaluator::evaluate_expr_to_expr(&call(
              "Rational",
              vec![Expr::Integer(closed), Expr::Integer(total)],
            ))
            .unwrap_or(Expr::Integer(0))
          }
        })
        .collect();
      return Ok(Expr::List(coefficients.into()));
    }
    let (pg_graph, _pg_idx) = build_undirected_graph(vertices, edges);
    // Build neighbor sets for quick lookup
    let neighbor_sets: Vec<std::collections::HashSet<usize>> = (0..n)
      .map(|v| {
        pg_graph
          .neighbors(petgraph::graph::NodeIndex::new(v))
          .map(petgraph::prelude::NodeIndex::index)
          .collect()
      })
      .collect();

    let coefficients: Vec<Expr> = (0..n)
      .map(|v| {
        let k = pg_graph
          .neighbors(petgraph::graph::NodeIndex::new(v))
          .count();
        if k < 2 {
          return Expr::Integer(0);
        }
        let mut triangles = 0i128;
        let neighbors: Vec<usize> = pg_graph
          .neighbors(petgraph::graph::NodeIndex::new(v))
          .map(petgraph::prelude::NodeIndex::index)
          .collect();
        for i in 0..neighbors.len() {
          for j in (i + 1)..neighbors.len() {
            if neighbor_sets[neighbors[i]].contains(&neighbors[j]) {
              triangles += 1;
            }
          }
        }
        let mut possible = (k * (k - 1) / 2) as i128;
        if triangles == possible {
          Expr::Integer(1)
        } else if triangles == 0 {
          Expr::Integer(0)
        } else {
          (triangles, possible) = rat_reduce(triangles, possible);
          call(
            "Rational",
            vec![Expr::Integer(triangles), Expr::Integer(possible)],
          )
        }
      })
      .collect();
    return Ok(Expr::List(coefficients.into()));
  }

  // ChromaticPolynomial[graph, k] — chromatic polynomial of a graph
  if name == "ChromaticPolynomial"
    && args.len() == 2
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    let k = &args[1];
    let n = vertices.len();
    // A vertex next to itself has no color.
    if edges.iter().any(|edge| {
      matches!(edge, Expr::FunctionCall { args, .. }
        if args.len() >= 2 && expr_equal(&args[0], &args[1]))
    }) {
      return Ok(Expr::Integer(0));
    }

    // Build edge set as pairs of vertex indices
    let vertex_index: std::collections::HashMap<String, usize> = vertices
      .iter()
      .enumerate()
      .map(|(i, v)| (expr_to_string(v), i))
      .collect();
    let mut edge_pairs: Vec<(usize, usize)> = Vec::new();
    for edge in edges {
      if let Expr::FunctionCall { args: eargs, .. } = edge
        && matches!(eargs.len(), 2 | 3)
      {
        let from_str = expr_to_string(&eargs[0]);
        let to_str = expr_to_string(&eargs[1]);
        if let (Some(&fi), Some(&ti)) =
          (vertex_index.get(&from_str), vertex_index.get(&to_str))
        {
          let (a, b) = if fi < ti { (fi, ti) } else { (ti, fi) };
          edge_pairs.push((a, b));
        }
      }
    }
    // Deduplicate edges
    edge_pairs.sort_unstable();
    edge_pairs.dedup();

    // Compute chromatic polynomial coefficients using deletion-contraction
    let coeffs = chromatic_poly_coeffs(n, &edge_pairs);

    // Build polynomial expression in k
    let poly = poly_to_expr(&coeffs, k);
    return Ok(poly);
  }

  // ButterflyGraph[n, b] — the butterfly graph of order n and base b: the
  // vertex of level l and row r, which has n digits in base b, is
  // `(n + 1) r + l + 1`. It is joined to the vertices of the next level in the
  // rows that differ from r in digit l at most.
  if name == "ButterflyGraph"
    && let [Expr::Integer(_), base] = args
    && !super::arg_count::is_option_arg(base)
    && crate::functions::predicate_ast::is_numeric_q(base)
    && !matches!(base, Expr::Integer(1..))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ButterflyGraph::intpm: Positive machine-sized integer expected at \
       position 2 in ",
      &unevaluated(name, args),
      ".",
    ));
    return Ok(unevaluated(name, args));
  }
  if name == "ButterflyGraph"
    && let Some((order, base)) = match args {
      [Expr::Integer(n)] => Some((*n, 2)),
      [Expr::Integer(n), Expr::Integer(b @ 1..)] => Some((*n, *b)),
      _ => None,
    }
  {
    let rows = u32::try_from(order).ok().and_then(|n| base.checked_pow(n));
    let Some(rows) = rows.filter(|r| r * (order + 1) <= 1 << 22) else {
      return Ok(unevaluated(name, args));
    };
    let vertex = |level: i128, row: i128| (order + 1) * row + level + 1;
    let vertices: Vec<Expr> =
      (1..=(order + 1) * rows).map(Expr::Integer).collect();
    let mut edges = Vec::new();
    for row in 0..rows {
      let mut weight = rows;
      for level in 0..order {
        weight /= base;
        let without = row - (row / weight % base) * weight;
        for digit in 0..base {
          edges.push(call(
            "UndirectedEdge",
            vec![
              Expr::Integer(vertex(level, row)),
              Expr::Integer(vertex(level + 1, without + digit * weight)),
            ],
          ));
        }
      }
    }
    return Ok(call(
      "Graph",
      vec![Expr::List(vertices.into()), Expr::List(edges.into())],
    ));
  }

  // KnightTourGraph[m, n] — graph of knight moves on an m×n chessboard
  if name == "KnightTourGraph"
    && args.len() == 2
    && let Expr::Integer(m) = &args[0]
    && let Expr::Integer(n) = &args[1]
  {
    let m = *m as usize;
    let n = *n as usize;
    let total = m * n;
    let vertices: Vec<Expr> =
      (1..=total).map(|i| Expr::Integer(i as i128)).collect();
    let knight_moves: [(i32, i32); 8] = [
      (1, 2),
      (1, -2),
      (-1, 2),
      (-1, -2),
      (2, 1),
      (2, -1),
      (-2, 1),
      (-2, -1),
    ];
    let mut edges = Vec::new();
    for r in 0..m {
      for c in 0..n {
        let from = r * n + c + 1; // 1-indexed
        let mut reached: Vec<usize> = knight_moves
          .iter()
          .map(|&(dr, dc)| (r as i32 + dr, c as i32 + dc))
          .filter(|&(nr, nc)| {
            nr >= 0 && nr < m as i32 && nc >= 0 && nc < n as i32
          })
          .map(|(nr, nc)| nr as usize * n + nc as usize + 1)
          .filter(|&to| from < to)
          .collect();
        reached.sort_unstable();
        edges.extend(reached.into_iter().map(|to| {
          call(
            "UndirectedEdge",
            vec![Expr::Integer(from as i128), Expr::Integer(to as i128)],
          )
        }));
      }
    }
    return Ok(graph_with_layout(
      vertices,
      edges,
      unpacked_layout(layout_with(
        "GridEmbedding",
        "Dimension",
        int_list(&[n, m]),
      )),
    ));
  }

  // AdjacencyMatrix[Graph[{vertices}, {edges}]] — build adjacency matrix
  if name == "AdjacencyMatrix" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    {
      let n = vertices.len();
      if n == 0 {
        crate::emit_message(
          "AdjacencyMatrix::nadj: The null graph does not have an adjacency \
           matrix.",
        );
        return Ok(unevaluated(name, args));
      }
      // Build vertex-to-index mapping
      let vertex_index: std::collections::HashMap<String, usize> = vertices
        .iter()
        .enumerate()
        .map(|(i, v)| (expr_to_string(v), i))
        .collect();
      // Initialize n×n zero matrix
      let mut matrix = vec![vec![0i128; n]; n];
      for edge in edges {
        if let Expr::FunctionCall {
          name: ename,
          args: eargs,
        } = edge
          && matches!(eargs.len(), 2 | 3)
        {
          let from_str = expr_to_string(&eargs[0]);
          let to_str = expr_to_string(&eargs[1]);
          if let (Some(&fi), Some(&ti)) =
            (vertex_index.get(&from_str), vertex_index.get(&to_str))
          {
            // Parallel edges are counted.
            matrix[fi][ti] += 1;
            if ename == "UndirectedEdge" && fi != ti {
              matrix[ti][fi] += 1;
            }
          }
        }
      }
      return Ok(sparse_graph_matrix(&integer_rows(matrix), n, false));
    }
    return Ok(unevaluated(name, args));
  }

  // WeightedAdjacencyMatrix[Graph[{vertices}, {edges}, EdgeWeight -> {w...}]]
  // — n×n matrix whose (i,j) entry is the sum of the weights of all edges
  // from vertex i to vertex j (0 when no edge connects them). Directed edges
  // (Rule u->v or DirectedEdge[u,v]) contribute only to entry (u,v);
  // undirected edges (UndirectedEdge[u,v]) contribute to both (u,v) and (v,u),
  // except self-loops which contribute once. When EdgeWeight is absent (or has
  // fewer entries than edges) the missing weights default to 1, matching
  // wolframscript. Weights may be numbers or symbolic expressions; parallel
  // edges have their weights summed.
  if name == "WeightedAdjacencyMatrix" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    {
      let n = vertices.len();
      let vertex_index: std::collections::HashMap<String, usize> = vertices
        .iter()
        .enumerate()
        .map(|(i, v)| (expr_to_string(v), i))
        .collect();

      let weights = crate::functions::graph_distance::edge_weights(
        &gargs[2..],
        edges.len(),
      );

      // Accumulate the list of weight expressions contributed to each cell.
      let mut cells: Vec<Vec<Vec<Expr>>> = vec![vec![Vec::new(); n]; n];
      for (ei, edge) in edges.iter().enumerate() {
        let w = weights
          .as_ref()
          .map_or(Expr::Integer(1), |weights| weights[ei].clone());
        // Determine (from, to, directed?) for both edge spellings.
        let endpoints = match edge {
          Expr::FunctionCall {
            name: ename,
            args: eargs,
          } if matches!(eargs.len(), 2 | 3) => Some((
            expr_to_string(&eargs[0]),
            expr_to_string(&eargs[1]),
            ename == "DirectedEdge",
          )),
          Expr::Rule {
            pattern,
            replacement,
          } => Some((
            expr_to_string(pattern),
            expr_to_string(replacement),
            true, // Rules are directed
          )),
          _ => None,
        };
        if let Some((from_str, to_str, directed)) = endpoints
          && let (Some(&fi), Some(&ti)) =
            (vertex_index.get(&from_str), vertex_index.get(&to_str))
        {
          cells[fi][ti].push(w.clone());
          if !directed && fi != ti {
            cells[ti][fi].push(w);
          }
        }
      }

      // Collapse each cell's weight list into a single Expr: 0 when empty,
      // the lone weight when one edge, or a summed Plus[...] otherwise.
      let mut matrix: Vec<Vec<Expr>> = Vec::with_capacity(n);
      for row in cells {
        let mut out_row: Vec<Expr> = Vec::with_capacity(n);
        for ws in row {
          let entry = match ws.len() {
            0 => Expr::Integer(0),
            1 => ws.into_iter().next().unwrap(),
            _ => crate::evaluator::evaluate_expr_to_expr(&plus(ws))?,
          };
          out_row.push(entry);
        }
        matrix.push(out_row);
      }
      return Ok(sparse_graph_matrix(&matrix, n, false));
    }
    return Ok(unevaluated(name, args));
  }

  // IncidenceMatrix[Graph[{vertices}, {edges}]] — vertex-by-edge incidence matrix.
  // Rows are vertices (in vertex order), columns are edges (in edge order).
  // Undirected edge {u,v}: both endpoints get +1 (a self-loop yields 2).
  // Directed edge u->v: source gets -1, target gets +1; a directed self-loop
  // yields -2 (matching Wolfram's convention).
  if name == "IncidenceMatrix" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    {
      let n = vertices.len();
      let e = edges.len();
      let vertex_index: std::collections::HashMap<String, usize> = vertices
        .iter()
        .enumerate()
        .map(|(i, v)| (expr_to_string(v), i))
        .collect();
      // n×e zero matrix (rows = vertices, cols = edges)
      let mut matrix = vec![vec![0i128; e]; n];
      for (col, edge) in edges.iter().enumerate() {
        // Extract (from, to, directed?) for both edge spellings:
        // DirectedEdge/UndirectedEdge[u,v] and the directed Rule u->v.
        let endpoints = match edge {
          Expr::FunctionCall {
            name: ename,
            args: eargs,
          } if matches!(eargs.len(), 2 | 3) => Some((
            expr_to_string(&eargs[0]),
            expr_to_string(&eargs[1]),
            ename == "DirectedEdge",
          )),
          Expr::Rule {
            pattern,
            replacement,
          } => Some((
            expr_to_string(pattern),
            expr_to_string(replacement),
            true, // Rules are directed
          )),
          _ => None,
        };
        if let Some((from_str, to_str, directed)) = endpoints
          && let (Some(&fi), Some(&ti)) =
            (vertex_index.get(&from_str), vertex_index.get(&to_str))
        {
          if directed {
            if fi == ti {
              // directed self-loop
              matrix[fi][col] = -2;
            } else {
              matrix[fi][col] = -1;
              matrix[ti][col] = 1;
            }
          } else {
            // undirected edge (a self-loop naturally yields 2)
            matrix[fi][col] += 1;
            matrix[ti][col] += 1;
          }
        }
      }
      return Ok(sparse_graph_matrix(&integer_rows(matrix), e, false));
    }
    return Ok(unevaluated(name, args));
  }

  // KirchhoffMatrix[Graph[{vertices}, {edges}]] — the Laplacian (Kirchhoff)
  // matrix L = D - A, where D is the diagonal degree matrix (VertexDegree, i.e.
  // in-degree + out-degree for directed graphs) and A is the (directed)
  // adjacency matrix. For undirected edges {u,v} both endpoints contribute to
  // the degree and the adjacency entries A[u][v] and A[v][u]; for directed
  // edges u->v only the source's out-degree and A[u][v] are incremented while
  // the target still gains an in-degree count on the diagonal.
  if name == "KirchhoffMatrix" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    {
      let n = vertices.len();
      let vertex_index: std::collections::HashMap<String, usize> = vertices
        .iter()
        .enumerate()
        .map(|(i, v)| (expr_to_string(v), i))
        .collect();
      // adjacency[i][j] = 1 if an edge connects i to j (symmetric for
      // undirected edges). Parallel edges are collapsed, mirroring Woxi's
      // AdjacencyMatrix and wolframscript's KirchhoffMatrix on multigraphs.
      let mut adjacency = vec![vec![0i128; n]; n];
      let mut degree = vec![0i128; n];
      for edge in edges {
        // Extract (from, to, directed?) for both edge spellings:
        // DirectedEdge/UndirectedEdge[u,v] and the directed Rule u->v.
        let endpoints = match edge {
          Expr::FunctionCall {
            name: ename,
            args: eargs,
          } if matches!(eargs.len(), 2 | 3) => Some((
            expr_to_string(&eargs[0]),
            expr_to_string(&eargs[1]),
            ename == "DirectedEdge",
          )),
          Expr::Rule {
            pattern,
            replacement,
          } => Some((
            expr_to_string(pattern),
            expr_to_string(replacement),
            true, // Rules are directed
          )),
          _ => None,
        };
        if let Some((from_str, to_str, directed)) = endpoints
          && let (Some(&fi), Some(&ti)) =
            (vertex_index.get(&from_str), vertex_index.get(&to_str))
        {
          // Self-loops do not contribute to the Kirchhoff matrix at all
          // (wolframscript ignores them for both degree and adjacency).
          if fi == ti {
            continue;
          }
          // Collapse parallel edges: only the first edge between an ordered
          // pair contributes to the degree, mirroring wolframscript's
          // KirchhoffMatrix on multigraphs.
          if directed {
            if adjacency[fi][ti] == 0 {
              adjacency[fi][ti] = 1;
              // A directed edge adds out-degree to the source and
              // in-degree to the target.
              degree[fi] += 1;
              degree[ti] += 1;
            }
          } else if adjacency[fi][ti] == 0 {
            adjacency[fi][ti] = 1;
            adjacency[ti][fi] = 1;
            // An undirected edge contributes one to each endpoint's degree.
            degree[fi] += 1;
            degree[ti] += 1;
          }
        }
      }
      let mut matrix = vec![vec![0i128; n]; n];
      for i in 0..n {
        for j in 0..n {
          if i == j {
            matrix[i][j] = degree[i];
          } else {
            matrix[i][j] = -adjacency[i][j];
          }
        }
      }
      return Ok(sparse_graph_matrix(&integer_rows(matrix), n, true));
    }
    return Ok(unevaluated(name, args));
  }

  // ConnectedGraphQ[graph] — True if the graph is connected.
  // For undirected graphs this means a single connected component;
  // for directed graphs it means a single strongly connected component.
  // An empty graph (no vertices) is considered connected. Non-graph
  // arguments yield False.
  if name == "ConnectedGraphQ" && args.len() == 1 {
    let is_graph = matches!(&args[0], Expr::FunctionCall { name: gname, args: gargs }
      if gname == "Graph"
        && gargs.len() >= 2
        && matches!(gargs[0], Expr::List(_))
        && matches!(gargs[1], Expr::List(_)));
    if is_graph {
      // A graph is connected iff ConnectedComponents returns one component
      // (or zero components for the empty graph).
      let comps =
        evaluate_function_call_ast_inner("ConnectedComponents", args)?;
      if let Expr::List(comp_lists) = &comps {
        let connected = comp_lists.len() <= 1;
        return Ok(bool_expr(connected));
      }
    }
    return Ok(bool_expr(false));
  }

  // WeaklyConnectedGraphQ[g] — True iff the underlying undirected graph is
  // connected (edge directions ignored). Mirrors ConnectedGraphQ but counts
  // weakly-connected components. A non-graph argument is False.
  if name == "WeaklyConnectedGraphQ" && args.len() == 1 {
    let is_graph = matches!(&args[0], Expr::FunctionCall { name: gname, args: gargs }
      if gname == "Graph"
        && gargs.len() >= 2
        && matches!(gargs[0], Expr::List(_))
        && matches!(gargs[1], Expr::List(_)));
    if is_graph {
      let comps =
        evaluate_function_call_ast_inner("WeaklyConnectedComponents", args)?;
      if let Expr::List(comp_lists) = &comps {
        let connected = comp_lists.len() <= 1;
        return Ok(bool_expr(connected));
      }
    }
    return Ok(bool_expr(false));
  }

  // ConnectedComponents[Graph[{vertices}, {edges}]]
  // For undirected graphs: finds connected components (union-find)
  // For directed graphs: finds strongly connected components (Tarjan's)
  // With a second argument, those of vertices that match it or, for a list,
  // one of its elements.
  if matches!(name, "ConnectedComponents" | "WeaklyConnectedComponents")
    && let [graph, chosen] = args
  {
    let all = evaluate_function_call_ast(name, std::slice::from_ref(graph))?;
    let Expr::List(components) = &all else {
      return Ok(unevaluated(name, args));
    };
    let patterns = match chosen {
      Expr::List(items) => &items[..],
      one => std::slice::from_ref(one),
    };
    return Ok(Expr::List(
      components
        .iter()
        .filter(|component| match component {
          Expr::List(vertices) => vertices.iter().any(|v| {
            patterns.iter().any(|p| {
              crate::evaluator::pattern_matching::match_pattern(v, p).is_some()
            })
          }),
          _ => false,
        })
        .cloned()
        .collect(),
    ));
  }
  if name == "ConnectedComponents" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    {
      // Check if graph is directed or undirected. A Rule-form edge (a -> b)
      // is a directed edge in wolframscript, just like DirectedEdge[a, b];
      // only an explicit vertex list leaves edges in Rule form, so this must
      // be recognized or such graphs misroute to the undirected branch.
      let is_directed = edges.iter().any(|e| {
        matches!(e, Expr::FunctionCall { name, .. } if name == "DirectedEdge")
          || matches!(e, Expr::Rule { .. })
      });

      let comp_list = if is_directed {
        // Strongly connected components. Kosaraju gives the correct *within*-
        // component vertex order (matching wolframscript), while Tarjan visits
        // nodes in index order and returns components in reverse topological
        // order (sink component first) — wolframscript's *inter*-component
        // order. Combine them: take Kosaraju's components, then reorder them
        // to follow Tarjan's ordering. Never sort by size.
        let (pg_digraph, _) =
          crate::functions::graph::build_digraph(vertices, edges);
        let kosaraju = petgraph::algo::kosaraju_scc(&pg_digraph);
        let tarjan = petgraph::algo::tarjan_scc(&pg_digraph);
        // Rank each node by the position of its component in Tarjan's output.
        let mut tarjan_rank: std::collections::HashMap<usize, usize> =
          std::collections::HashMap::new();
        for (rank, comp) in tarjan.iter().enumerate() {
          for ni in comp {
            tarjan_rank.insert(ni.index(), rank);
          }
        }
        let mut components: Vec<(usize, Vec<Expr>)> = kosaraju
          .into_iter()
          .map(|comp| {
            let rank = comp.first().map_or(0, |ni| tarjan_rank[&ni.index()]);
            let verts = comp
              .into_iter()
              .map(|ni| vertices[ni.index()].clone())
              .collect();
            (rank, verts)
          })
          .collect();
        components.sort_by_key(|(rank, _)| *rank);
        components.into_iter().map(|(_, verts)| verts).collect()
      } else {
        // Undirected: use petgraph connected_components
        let (pg_graph, _) = build_undirected_graph(vertices, edges);
        let n = vertices.len();
        let num_comps = petgraph::algo::connected_components(&pg_graph);
        // Map each node to its component
        use petgraph::algo::dijkstra;
        let mut comp_id = vec![usize::MAX; n];
        let mut next_comp = 0;
        for i in 0..n {
          if comp_id[i] == usize::MAX {
            let cid = next_comp;
            next_comp += 1;
            let dists = dijkstra(
              &pg_graph,
              petgraph::graph::NodeIndex::new(i),
              None,
              |_| 1u32,
            );
            for (ni, _) in dists {
              comp_id[ni.index()] = cid;
            }
          }
        }
        let _ = num_comps;
        let mut components: Vec<Vec<Expr>> = vec![vec![]; next_comp];
        for (i, v) in vertices.iter().enumerate() {
          if comp_id[i] < next_comp {
            components[comp_id[i]].push(v.clone());
          }
        }
        components.retain(|c| !c.is_empty());
        // Sort components by size (largest first)
        components.sort_by_key(|b| std::cmp::Reverse(b.len()));
        components
      };

      return Ok(Expr::List(
        comp_list
          .into_iter()
          .map(|v| Expr::List(v.into()))
          .collect(),
      ));
    }
    return Ok(unevaluated(name, args));
  }

  // TopologicalSort[graph] — a topological ordering of a directed acyclic
  // graph's vertices: every directed edge u -> v has u appear before v.
  // WL's tie-break among simultaneously-ready vertices is not reproducible
  // (see conformance_gaps.md), but its orders are those of a depth-first
  // search: a vertex whose only successor has no other predecessor is
  // always directly followed by it (code that pairs each vertex with the
  // next one relies on this). Woxi gives the reverse postorder of a DFS
  // that starts from the vertices in VertexList order and follows edges
  // in edge-list order. A cyclic graph has no topological order, so the
  // call stays unevaluated, same as any other unmatched pattern.
  if name == "TopologicalSort" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    {
      let n = vertices.len();
      if edges.is_empty() {
        return Ok(gargs[0].clone());
      }
      let (pg_digraph, _) =
        crate::functions::graph::build_digraph(vertices, edges);
      // TopologicalSort is only defined for a DAG. An undirected edge
      // (weight == false) can't be oriented, so a graph carrying one has
      // no topological order — stay unevaluated rather than silently
      // dropping the constraint and reporting a bogus order.
      if pg_digraph.raw_edges().iter().any(|edge| !edge.weight) {
        return Ok(unevaluated(name, args));
      }
      let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
      for edge in pg_digraph.raw_edges() {
        adj[edge.source().index()].push(edge.target().index());
      }
      // 0 = unvisited, 1 = on the DFS stack, 2 = finished
      let mut state = vec![0u8; n];
      let mut postorder = Vec::with_capacity(n);
      let mut acyclic = true;
      'roots: for start in 0..n {
        if state[start] != 0 {
          continue;
        }
        state[start] = 1;
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        while let Some(&mut (u, ref mut next)) = stack.last_mut() {
          if let Some(&v) = adj[u].get(*next) {
            *next += 1;
            match state[v] {
              0 => {
                state[v] = 1;
                stack.push((v, 0));
              }
              1 => {
                acyclic = false;
                break 'roots;
              }
              _ => {}
            }
          } else {
            state[u] = 2;
            postorder.push(u);
            stack.pop();
          }
        }
      }
      let order: Vec<usize> = if acyclic {
        postorder.into_iter().rev().collect()
      } else {
        Vec::new()
      };
      if order.len() == n {
        return Ok(Expr::List(
          order.into_iter().map(|i| vertices[i].clone()).collect(),
        ));
      }
    }
    return Ok(unevaluated(name, args));
  }

  // ConnectedGraphComponents[graph] — returns subgraphs for each connected component
  if name == "ConnectedGraphComponents" && args.len() == 1 {
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let (Expr::List(_vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
    {
      // Get connected components as vertex lists by delegating to ConnectedComponents
      let comp_result =
        evaluate_function_call_ast_inner("ConnectedComponents", args)?;
      if let Expr::List(comp_lists) = &comp_result {
        let mut subgraphs = Vec::new();
        for comp in comp_lists {
          if let Expr::List(comp_verts) = comp {
            let vert_set: std::collections::HashSet<String> =
              comp_verts.iter().map(expr_to_string).collect();
            // Collect edges where both endpoints are in this component
            let sub_edges: Vec<Expr> = edges
              .iter()
              .filter(|e| {
                if let Expr::FunctionCall { args: eargs, .. } = e
                  && matches!(eargs.len(), 2 | 3)
                {
                  let from = expr_to_string(&eargs[0]);
                  let to = expr_to_string(&eargs[1]);
                  vert_set.contains(&from) && vert_set.contains(&to)
                } else {
                  false
                }
              })
              .cloned()
              .collect();
            subgraphs.push(call(
              "Graph",
              vec![
                Expr::List(comp_verts.clone()),
                Expr::List(sub_edges.into()),
              ],
            ));
          }
        }
        return Ok(Expr::List(subgraphs.into()));
      }
    }
    return Ok(unevaluated(name, args));
  }

  // WeaklyConnectedComponents[graph] — connected components ignoring edge direction
  if name == "WeaklyConnectedComponents"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(vertices), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    let n = vertices.len();
    // Treat all edges as undirected via build_ungraph
    let (pg_graph, _) = build_undirected_graph(vertices, edges);

    // Use petgraph dijkstra to find connected components
    let mut comp_id = vec![usize::MAX; n];
    let mut next_comp = 0;
    for i in 0..n {
      if comp_id[i] == usize::MAX {
        let cid = next_comp;
        next_comp += 1;
        let dists = petgraph::algo::dijkstra(
          &pg_graph,
          petgraph::graph::NodeIndex::new(i),
          None,
          |_| 1u32,
        );
        for (ni, _) in dists {
          comp_id[ni.index()] = cid;
        }
      }
    }
    let mut components: Vec<Vec<Expr>> = vec![vec![]; next_comp];
    for (i, v) in vertices.iter().enumerate() {
      if comp_id[i] < next_comp {
        components[comp_id[i]].push(v.clone());
      }
    }
    components.retain(|c| !c.is_empty());

    // Wolfram keeps undirected-graph component vertices in ascending vertex
    // order (`WeaklyConnectedComponents[CycleGraph[3]]` → `{{1, 2, 3}}`) but
    // reverses them for directed graphs (`{1 -> 2, 3 -> 4}` → `{{2, 1},
    // {4, 3}}`). Only reverse when at least one edge is directed.
    let directed = edges.iter().any(|e| {
      matches!(e, Expr::Rule { .. })
        || matches!(e, Expr::FunctionCall { name, .. }
          if name == "DirectedEdge" || name == "Rule")
    });
    if directed {
      for comp in &mut components {
        comp.reverse();
      }
    }
    components.sort_by_key(|b| std::cmp::Reverse(b.len()));
    return Ok(Expr::List(
      components
        .into_iter()
        .map(|v| Expr::List(v.into()))
        .collect(),
    ));
  }

  // StringExpression[...]: when all args are string literals, concatenate them
  if name == "StringExpression" {
    if args.iter().all(|a| matches!(a, Expr::String(_))) {
      let concatenated: String = args
        .iter()
        .map(|a| {
          if let Expr::String(s) = a {
            s.clone()
          } else {
            String::new()
          }
        })
        .collect();
      return Ok(Expr::String(concatenated));
    }
    return Ok(unevaluated(name, args));
  }

  // Triangle[] defaults to Triangle[{{0,0},{1,0},{0,1}}]
  if name == "Triangle" {
    if args.is_empty() {
      return Ok(call1(
        "Triangle",
        Expr::List(
          vec![
            Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into()),
            Expr::List(vec![Expr::Integer(1), Expr::Integer(0)].into()),
            Expr::List(vec![Expr::Integer(0), Expr::Integer(1)].into()),
          ]
          .into(),
        ),
      ));
    }
    return Ok(unevaluated(name, args));
  }

  // PathGraph[{v1, v2, ...}] — create a path graph connecting sequential vertices
  if name == "PathGraph"
    && args.len() == 1
    && let Expr::List(verts) = &args[0]
  {
    // Each vertex is passed once; only a cycle ends where it began.
    let distinct = crate::functions::list_helpers_ast::delete_duplicates_ast(
      &args[0], None,
    )?;
    let Expr::List(ref names) = distinct else {
      return Ok(unevaluated(name, args));
    };
    let closed = names.len() + 1 == verts.len()
      && names.len() >= 3
      && crate::evaluator::pattern_matching::expr_equal(
        &verts[0],
        &verts[verts.len() - 1],
      );
    if names.len() != verts.len() && !closed {
      crate::emit_message(&crate::syntax::format_message_slots(
        "PathGraph::inv: The argument {} in {} is not a valid specification \
         for a path.",
        &[&args[0], &unevaluated(name, args)],
      ));
      return Ok(unevaluated(name, args));
    }
    let mut edges = Vec::new();
    for pair in verts.windows(2) {
      edges.push(call("UndirectedEdge", pair.to_vec()));
    }
    return Ok(call(
      "Graph",
      vec![distinct.clone(), Expr::List(edges.into())],
    ));
  }

  // VertexCount[Graph[verts, edges]] — number of vertices
  if name == "VertexCount"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && !gargs.is_empty()
    && let Expr::List(verts) = &gargs[0]
  {
    return Ok(Expr::Integer(verts.len() as i128));
  }

  // VertexCount[graph, patt] counts the vertices matching the pattern, i.e.
  // Count[VertexList[graph], patt].
  if name == "VertexCount"
    && args.len() == 2
    && matches!(&args[0], Expr::FunctionCall { name: g, args: ga }
      if g == "Graph" && !ga.is_empty())
  {
    let vertex_list = crate::evaluator::evaluate_expr_to_expr(&call1(
      "VertexList",
      args[0].clone(),
    ))?;
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Count",
      vec![vertex_list, args[1].clone()],
    ));
  }

  // EdgeCount[Graph[verts, edges]] — number of edges
  if name == "EdgeCount"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let Expr::List(edges) = &gargs[1]
  {
    return Ok(Expr::Integer(edges.len() as i128));
  }

  // EdgeCount[graph, patt] counts the edges matching the pattern `patt`,
  // i.e. Count[EdgeList[graph], patt]. A bare head like `UndirectedEdge`
  // matches no edge (use `_UndirectedEdge` or `UndirectedEdge[_, _]`).
  if name == "EdgeCount"
    && args.len() == 2
    && matches!(&args[0], Expr::FunctionCall { name: g, args: ga }
      if g == "Graph" && ga.len() >= 2)
  {
    let edge_list = crate::evaluator::evaluate_expr_to_expr(&call1(
      "EdgeList",
      args[0].clone(),
    ))?;
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "Count",
      vec![edge_list, args[1].clone()],
    ));
  }

  // FindMaximumFlow[graph, source, sink] — maximum flow value
  if name == "FindMaximumFlow"
    && args.len() >= 3
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let Expr::List(verts) = &gargs[0]
    && let Expr::List(edges) = &gargs[1]
  {
    return Ok(find_maximum_flow_impl(
      verts, edges, &args[1], &args[2], args,
    ));
  }

  // VertexDegree[graph] or VertexDegree[graph, vertex] — vertex degree(s)
  if name == "VertexDegree"
    && (args.len() == 1 || args.len() == 2)
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let (Expr::List(verts), Expr::List(edges)) = (&gargs[0], &gargs[1])
  {
    // Count degree for each vertex
    let mut degrees = vec![0i128; verts.len()];
    for edge in edges {
      // (A loop ends at its vertex twice.)
      if let Some((from, to)) = edge_endpoints(edge) {
        for (idx, v) in verts.iter().enumerate() {
          let v = expr_to_string(v);
          degrees[idx] += i128::from(expr_to_string(&from) == v)
            + i128::from(expr_to_string(&to) == v);
        }
      }
    }
    if args.len() == 2 {
      // Single vertex
      let target = expr_to_string(&args[1]);
      for (idx, v) in verts.iter().enumerate() {
        if expr_to_string(v) == target {
          return Ok(Expr::Integer(degrees[idx]));
        }
      }
    } else {
      return Ok(Expr::List(degrees.into_iter().map(Expr::Integer).collect()));
    }
  }

  // VertexInDegree[g] or VertexInDegree[g, v] — number of incoming edges per
  // vertex. Accepts either a Graph[...] or a raw edge list {a -> b, ...}.
  // Directed edges (Rule / DirectedEdge) contribute to the in-degree of their
  // target only (a self-loop a -> a counts once). Undirected edges
  // (TwoWayRule / UndirectedEdge) contribute to the in-degree of both
  // endpoints (an undirected self-loop a <-> a counts twice). Vertices are
  // ordered as in VertexList[g].
  if name == "VertexInDegree" && (args.len() == 1 || args.len() == 2) {
    // Resolve (ordered vertices, edges) from a Graph[...] or a raw edge list.
    let resolved: Option<(Vec<Expr>, Vec<Expr>)> = match &args[0] {
      Expr::FunctionCall {
        name: gname,
        args: gargs,
      } if gname == "Graph"
        && gargs.len() >= 2
        && matches!(&gargs[0], Expr::List(_))
        && matches!(&gargs[1], Expr::List(_)) =>
      {
        if let (Expr::List(verts), Expr::List(edges)) = (&gargs[0], &gargs[1]) {
          Some((verts.to_vec(), edges.to_vec()))
        } else {
          None
        }
      }
      Expr::List(edges) => {
        // Raw edge list: derive vertices in first-appearance order.
        let mut verts: Vec<Expr> = Vec::new();
        let push = |v: &Expr, set: &mut Vec<Expr>| {
          if !set
            .iter()
            .any(|e| crate::evaluator::pattern_matching::expr_equal(e, v))
          {
            set.push(v.clone());
          }
        };
        let mut ok = !edges.is_empty();
        for e in edges {
          if let Some((src, dst)) = edge_endpoints(e) {
            push(&src, &mut verts);
            push(&dst, &mut verts);
          } else {
            ok = false;
            break;
          }
        }
        if ok {
          Some((verts, edges.to_vec()))
        } else {
          None
        }
      }
      _ => None,
    };

    if let Some((verts, edges)) = resolved {
      let mut indeg = vec![0i128; verts.len()];
      let vidx = |v: &Expr| -> Option<usize> {
        verts
          .iter()
          .position(|x| crate::evaluator::pattern_matching::expr_equal(x, v))
      };
      // In a mixed/directed graph (at least one directed edge) only directed
      // edges contribute to in-degree; undirected edges contribute nothing.
      // In a purely undirected graph every undirected edge contributes to the
      // in-degree of both endpoints (a self-loop counts twice).
      let has_directed = edges
        .iter()
        .any(|e| matches!(edge_endpoints_dir(e), Some((_, _, true))));
      for e in &edges {
        if let Some((src, dst, directed)) = edge_endpoints_dir(e) {
          if directed {
            if let Some(i) = vidx(&dst) {
              indeg[i] += 1;
            }
          } else if !has_directed {
            if crate::evaluator::pattern_matching::expr_equal(&src, &dst) {
              if let Some(i) = vidx(&src) {
                indeg[i] += 2;
              }
            } else {
              if let Some(i) = vidx(&src) {
                indeg[i] += 1;
              }
              if let Some(i) = vidx(&dst) {
                indeg[i] += 1;
              }
            }
          }
        }
      }
      if args.len() == 2 {
        if let Some(i) = vidx(&args[1]) {
          return Ok(Expr::Integer(indeg[i]));
        }
        // Vertex not in graph — leave unevaluated, like wolframscript.
      } else {
        return Ok(Expr::List(indeg.into_iter().map(Expr::Integer).collect()));
      }
    }
  }

  // VertexOutDegree[g] or VertexOutDegree[g, v] — number of outgoing edges per
  // vertex. Accepts either a Graph[...] or a raw edge list {a -> b, ...}.
  // Directed edges (Rule / DirectedEdge) contribute to the out-degree of their
  // source only (a self-loop a -> a counts once). Undirected edges
  // (TwoWayRule / UndirectedEdge) contribute to the out-degree of both
  // endpoints (an undirected self-loop a <-> a counts twice). Vertices are
  // ordered as in VertexList[g].
  if name == "VertexOutDegree" && (args.len() == 1 || args.len() == 2) {
    // Resolve (ordered vertices, edges) from a Graph[...] or a raw edge list.
    let resolved: Option<(Vec<Expr>, Vec<Expr>)> = match &args[0] {
      Expr::FunctionCall {
        name: gname,
        args: gargs,
      } if gname == "Graph"
        && gargs.len() >= 2
        && matches!(&gargs[0], Expr::List(_))
        && matches!(&gargs[1], Expr::List(_)) =>
      {
        if let (Expr::List(verts), Expr::List(edges)) = (&gargs[0], &gargs[1]) {
          Some((verts.to_vec(), edges.to_vec()))
        } else {
          None
        }
      }
      Expr::List(edges) => {
        // Raw edge list: derive vertices in first-appearance order.
        let mut verts: Vec<Expr> = Vec::new();
        let push = |v: &Expr, set: &mut Vec<Expr>| {
          if !set
            .iter()
            .any(|e| crate::evaluator::pattern_matching::expr_equal(e, v))
          {
            set.push(v.clone());
          }
        };
        let mut ok = !edges.is_empty();
        for e in edges {
          if let Some((src, dst)) = edge_endpoints(e) {
            push(&src, &mut verts);
            push(&dst, &mut verts);
          } else {
            ok = false;
            break;
          }
        }
        if ok {
          Some((verts, edges.to_vec()))
        } else {
          None
        }
      }
      _ => None,
    };

    if let Some((verts, edges)) = resolved {
      let mut outdeg = vec![0i128; verts.len()];
      let vidx = |v: &Expr| -> Option<usize> {
        verts
          .iter()
          .position(|x| crate::evaluator::pattern_matching::expr_equal(x, v))
      };
      // In a mixed/directed graph (at least one directed edge) only directed
      // edges contribute to out-degree; undirected edges contribute nothing.
      // In a purely undirected graph every undirected edge contributes to the
      // out-degree of both endpoints (a self-loop counts twice).
      let has_directed = edges
        .iter()
        .any(|e| matches!(edge_endpoints_dir(e), Some((_, _, true))));
      for e in &edges {
        if let Some((src, dst, directed)) = edge_endpoints_dir(e) {
          if directed {
            if let Some(i) = vidx(&src) {
              outdeg[i] += 1;
            }
          } else if !has_directed {
            if crate::evaluator::pattern_matching::expr_equal(&src, &dst) {
              if let Some(i) = vidx(&src) {
                outdeg[i] += 2;
              }
            } else {
              if let Some(i) = vidx(&src) {
                outdeg[i] += 1;
              }
              if let Some(i) = vidx(&dst) {
                outdeg[i] += 1;
              }
            }
          }
        }
      }
      if args.len() == 2 {
        if let Some(i) = vidx(&args[1]) {
          return Ok(Expr::Integer(outdeg[i]));
        }
        // Vertex not in graph — leave unevaluated, like wolframscript.
      } else {
        return Ok(Expr::List(outdeg.into_iter().map(Expr::Integer).collect()));
      }
    }
  }

  // FindGraphIsomorphism[g1, g2] — find vertex mapping between isomorphic graphs
  if name == "FindGraphIsomorphism"
    && (args.len() == 2 || args.len() == 3)
    && let Expr::FunctionCall {
      name: gname1,
      args: gargs1,
    } = &args[0]
    && gname1 == "Graph"
    && gargs1.len() >= 2
    && let (Expr::List(verts1), Expr::List(edges1)) = (&gargs1[0], &gargs1[1])
    && let Expr::FunctionCall {
      name: gname2,
      args: gargs2,
    } = &args[1]
    && gname2 == "Graph"
    && gargs2.len() >= 2
    && let (Expr::List(verts2), Expr::List(edges2)) = (&gargs2[0], &gargs2[1])
  {
    return find_graph_isomorphism_impl(verts1, edges1, verts2, edges2, args);
  }

  // IsomorphicGraphQ[g1, g2] — True iff a graph isomorphism exists, i.e. when
  // FindGraphIsomorphism returns a non-empty mapping.
  if name == "IsomorphicGraphQ"
    && args.len() == 2
    && let Expr::FunctionCall {
      name: gname1,
      args: gargs1,
    } = &args[0]
    && gname1 == "Graph"
    && gargs1.len() >= 2
    && let (Expr::List(verts1), Expr::List(edges1)) = (&gargs1[0], &gargs1[1])
    && let Expr::FunctionCall {
      name: gname2,
      args: gargs2,
    } = &args[1]
    && gname2 == "Graph"
    && gargs2.len() >= 2
    && let (Expr::List(verts2), Expr::List(edges2)) = (&gargs2[0], &gargs2[1])
  {
    let iso =
      find_graph_isomorphism_impl(verts1, edges1, verts2, edges2, args)?;
    let found = matches!(&iso, Expr::List(maps) if !maps.is_empty());
    return Ok(bool_expr(found));
  }
  // Any non-graph argument makes IsomorphicGraphQ False (matching wolframscript).
  if name == "IsomorphicGraphQ" && args.len() == 2 {
    return Ok(bool_expr(false));
  }
  // Without graphs to compare: none is a count error, and a lone call that
  // is no graph is reported (a symbol may stand for one).
  if name == "IsomorphicGraphQ" && args.is_empty() {
    crate::emit_message(
      "IsomorphicGraphQ::argm: IsomorphicGraphQ called with 0 arguments; 2 \
       or more arguments are expected.",
    );
    return Ok(unevaluated(name, args));
  }
  if name == "IsomorphicGraphQ"
    && let [only] = args
    && !matches!(only, Expr::Identifier(_))
    && !matches!(only, Expr::FunctionCall { name: head, .. }
      if head == "Graph")
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "IsomorphicGraphQ::graph: A graph object is expected at position 1 in ",
      &unevaluated(name, args),
      ".",
    ));
    return Ok(unevaluated(name, args));
  }

  if name == "FindSpanningTree" && !args.is_empty() {
    return Ok(
      crate::functions::graph_distance::find_spanning_tree(args)?
        .unwrap_or_else(|| unevaluated(name, args)),
    );
  }

  // GraphPropertyDistribution[property[g], Distributed[g, graphDist]]
  // Returns the probability distribution of a graph property over a graph distribution.
  if name == "GraphPropertyDistribution"
    && args.len() == 2
    && let Expr::FunctionCall {
      name: dname,
      args: dargs,
    } = &args[1]
    && dname == "Distributed"
    && dargs.len() == 2
  {
    let var = &dargs[0];
    let graph_dist = &dargs[1];
    let property = &args[0];

    // Extract graph distribution name and params
    if let Expr::FunctionCall {
      name: dist_name,
      args: dist_args,
    } = graph_dist
    {
      // Extract property name and check if the graph variable matches
      if let Expr::FunctionCall {
        name: prop_name,
        args: prop_args,
      } = property
      {
        let var_str = expr_to_string(var);
        let prop_var_matches =
          !prop_args.is_empty() && expr_to_string(&prop_args[0]) == var_str;
        // The vertices are 1 to n: no other number has a degree.
        let is_vertex = |v: &Expr, n: &Expr| match (v, n) {
          (Expr::Integer(v), Expr::Integer(n)) => (1..=*n).contains(v),
          (Expr::Integer(v), _) => *v >= 1,
          _ => !crate::functions::predicate_ast::is_numeric_q(v),
        };

        match (prop_name.as_str(), dist_name.as_str()) {
          // EdgeCount[g] with BernoulliGraphDistribution[n, p]
          // → BinomialDistribution[((-1 + n)*n)/2, p]
          ("EdgeCount", "BernoulliGraphDistribution")
            if prop_var_matches
              && prop_args.len() == 1
              && dist_args.len() == 2 =>
          {
            let n = &dist_args[0];
            let p = &dist_args[1];
            // Build ((-1 + n)*n)/2 — flatten Times to get correct parenthesization
            let n_minus_1 = plus(vec![Expr::Integer(-1), n.clone()]);
            let half = times(vec![
              call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
              n_minus_1,
              n.clone(),
            ]);
            return evaluate_expr_to_expr(&call(
              "BinomialDistribution",
              vec![half, p.clone()],
            ));
          }

          // VertexCount[g] with BernoulliGraphDistribution[n, p]
          // → DiscreteUniformDistribution[{n, n}]
          ("VertexCount", "BernoulliGraphDistribution")
            if prop_var_matches
              && prop_args.len() == 1
              && dist_args.len() == 2 =>
          {
            let n = &dist_args[0];
            return Ok(call(
              "DiscreteUniformDistribution",
              vec![Expr::List(vec![n.clone(), n.clone()].into())],
            ));
          }

          // VertexDegree[g, v] with BernoulliGraphDistribution[n, p]
          // → BinomialDistribution[-1 + n, p]
          ("VertexDegree", "BernoulliGraphDistribution")
            if prop_var_matches
              && prop_args.len() == 2
              && dist_args.len() == 2
              && is_vertex(&prop_args[1], &dist_args[0]) =>
          {
            let n = &dist_args[0];
            let p = &dist_args[1];
            let n_minus_1 = plus(vec![Expr::Integer(-1), n.clone()]);
            return evaluate_expr_to_expr(&call(
              "BinomialDistribution",
              vec![n_minus_1, p.clone()],
            ));
          }

          // EdgeCount[g] with UniformGraphDistribution[n, m]
          // → DiscreteUniformDistribution[{m, m}]
          ("EdgeCount", "UniformGraphDistribution")
            if prop_var_matches
              && prop_args.len() == 1
              && dist_args.len() == 2 =>
          {
            let m = &dist_args[1];
            return Ok(call(
              "DiscreteUniformDistribution",
              vec![Expr::List(vec![m.clone(), m.clone()].into())],
            ));
          }

          // VertexCount[g] with UniformGraphDistribution[n, m]
          // → DiscreteUniformDistribution[{n, n}]
          ("VertexCount", "UniformGraphDistribution")
            if prop_var_matches
              && prop_args.len() == 1
              && dist_args.len() == 2 =>
          {
            let n = &dist_args[0];
            return Ok(call(
              "DiscreteUniformDistribution",
              vec![Expr::List(vec![n.clone(), n.clone()].into())],
            ));
          }

          // VertexDegree[g, v] with UniformGraphDistribution[n, m]
          // → HypergeometricDistribution[m, -1 + n, ((-1 + n)*n)/2]
          ("VertexDegree", "UniformGraphDistribution")
            if prop_var_matches
              && prop_args.len() == 2
              && dist_args.len() == 2
              && is_vertex(&prop_args[1], &dist_args[0]) =>
          {
            let n = &dist_args[0];
            let m = &dist_args[1];
            let n_minus_1 = plus(vec![Expr::Integer(-1), n.clone()]);
            // Flatten Times to get correct parenthesization: ((-1 + n)*n)/2
            let half = times(vec![
              call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]),
              n_minus_1.clone(),
              n.clone(),
            ]);
            return evaluate_expr_to_expr(&call(
              "HypergeometricDistribution",
              vec![m.clone(), n_minus_1, half],
            ));
          }

          _ => {
            // Unknown property: return unevaluated with formal variable
            // e.g., g → \[FormalG] (Wolfram convention for placeholder variables)
            if let Expr::Identifier(var_name) = var {
              let formal_name = if var_name.len() == 1 {
                let ch = var_name.chars().next().unwrap();
                let formal_ch = ch.to_uppercase().next().unwrap_or(ch);
                format!("\\[Formal{formal_ch}]")
              } else {
                var_name.clone()
              };
              if formal_name != *var_name {
                let formal_var = Expr::Identifier(formal_name);
                // Replace var in the property and Distributed args
                fn replace_var(
                  expr: &Expr,
                  old: &str,
                  new_expr: &Expr,
                ) -> Expr {
                  match expr {
                    Expr::Identifier(name) if name == old => new_expr.clone(),
                    Expr::FunctionCall { name, args } => Expr::FunctionCall {
                      name: name.clone(),
                      args: args
                        .iter()
                        .map(|a| replace_var(a, old, new_expr))
                        .collect(),
                    },
                    Expr::List(items) => Expr::List(
                      items
                        .iter()
                        .map(|a| replace_var(a, old, new_expr))
                        .collect(),
                    ),
                    _ => expr.clone(),
                  }
                }
                let new_property = replace_var(property, var_name, &formal_var);
                let new_distributed =
                  call("Distributed", vec![formal_var, graph_dist.clone()]);
                return Ok(call(
                  "GraphPropertyDistribution",
                  vec![new_property, new_distributed],
                ));
              }
            }
          }
        }
      }
    }
  }

  // TuttePolynomial[graph, {x, y}] — apply the 1-arg function form to {x, y}.
  if name == "TuttePolynomial"
    && args.len() == 2
    && let Expr::List(xy) = &args[1]
    && xy.len() == 2
    && matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Graph")
  {
    let func =
      evaluate_function_call_ast("TuttePolynomial", &[args[0].clone()])?;
    let applied = Expr::CurriedCall {
      func: Box::new(func),
      args: vec![xy[0].clone(), xy[1].clone()],
    };
    return evaluate_expr_to_expr(&applied);
  }

  // TuttePolynomial[graph] — compute the Tutte polynomial via deletion-contraction
  if name == "TuttePolynomial"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
    && gname == "Graph"
    && gargs.len() >= 2
    && let Expr::List(verts) = &gargs[0]
    && let Expr::List(edges) = &gargs[1]
  {
    use std::collections::HashMap;

    type Poly = HashMap<(i32, i32), i128>;

    fn poly_add(a: &Poly, b: &Poly) -> Poly {
      let mut result = a.clone();
      for (k, v) in b {
        *result.entry(*k).or_insert(0) += v;
      }
      result.retain(|_, v| *v != 0);
      result
    }

    fn poly_mul_var(p: &Poly, var: u8) -> Poly {
      // var: 0 = x, 1 = y
      p.iter()
        .map(|(&(xp, yp), &c)| {
          if var == 0 {
            ((xp + 1, yp), c)
          } else {
            ((xp, yp + 1), c)
          }
        })
        .collect()
    }

    // Compute connected components count using BFS
    fn count_components(
      vertex_ids: &[usize],
      adj: &HashMap<usize, Vec<usize>>,
    ) -> usize {
      let mut visited = std::collections::HashSet::new();
      let mut components = 0;
      for &v in vertex_ids {
        if !visited.contains(&v) {
          components += 1;
          let mut stack = vec![v];
          while let Some(u) = stack.pop() {
            if visited.insert(u)
              && let Some(neighbors) = adj.get(&u)
            {
              for &n in neighbors {
                if !visited.contains(&n) {
                  stack.push(n);
                }
              }
            }
          }
        }
      }
      components
    }

    // Build adjacency for given edge set
    fn build_adj(edges: &[(usize, usize)]) -> HashMap<usize, Vec<usize>> {
      let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
      for &(u, v) in edges {
        adj.entry(u).or_default().push(v);
        adj.entry(v).or_default().push(u);
      }
      adj
    }

    fn tutte_poly(vertex_ids: &[usize], edges: &[(usize, usize)]) -> Poly {
      if edges.is_empty() {
        let mut p = Poly::new();
        p.insert((0, 0), 1);
        return p;
      }

      let (u, v) = edges[0];
      let rest = &edges[1..];

      // Check if it's a loop
      if u == v {
        // Loop: T(G) = y * T(G - e)
        let sub = tutte_poly(vertex_ids, rest);
        return poly_mul_var(&sub, 1);
      }

      // Check if it's a bridge: removing it increases components
      let adj_with = build_adj(edges);
      let comp_with = count_components(vertex_ids, &adj_with);
      let adj_without = build_adj(rest);
      let comp_without = count_components(vertex_ids, &adj_without);

      if comp_without > comp_with {
        // Bridge: T(G) = x * T(G / e)
        // Contract: merge v into u in remaining edges
        let contracted_edges: Vec<(usize, usize)> = rest
          .iter()
          .map(|&(a, b)| {
            let a2 = if a == v { u } else { a };
            let b2 = if b == v { u } else { b };
            (a2, b2)
          })
          .collect();
        let contracted_verts: Vec<usize> =
          vertex_ids.iter().copied().filter(|&x| x != v).collect();
        let sub = tutte_poly(&contracted_verts, &contracted_edges);
        poly_mul_var(&sub, 0)
      } else {
        // Regular edge: T(G) = T(G - e) + T(G / e)
        // Deletion
        let del = tutte_poly(vertex_ids, rest);
        // Contraction: merge v into u, keep self-loops (they contribute y terms)
        let contracted_edges: Vec<(usize, usize)> = rest
          .iter()
          .map(|&(a, b)| {
            let a2 = if a == v { u } else { a };
            let b2 = if b == v { u } else { b };
            (a2, b2)
          })
          .collect();
        let contracted_verts: Vec<usize> =
          vertex_ids.iter().copied().filter(|&x| x != v).collect();
        let con = tutte_poly(&contracted_verts, &contracted_edges);
        poly_add(&del, &con)
      }
    }

    // Convert graph vertices to indices
    let vert_strs: Vec<String> = verts.iter().map(expr_to_string).collect();
    let vertex_ids: Vec<usize> = (0..verts.len()).collect();
    let edge_pairs: Vec<(usize, usize)> = edges
      .iter()
      .filter_map(|e| {
        if let Expr::FunctionCall { args: eargs, .. } = e
          && matches!(eargs.len(), 2 | 3)
        {
          let a_str = expr_to_string(&eargs[0]);
          let b_str = expr_to_string(&eargs[1]);
          let a_idx = vert_strs.iter().position(|s| *s == a_str)?;
          let b_idx = vert_strs.iter().position(|s| *s == b_str)?;
          Some((a_idx, b_idx))
        } else {
          None
        }
      })
      .collect();

    let poly = tutte_poly(&vertex_ids, &edge_pairs);

    // Convert polynomial to Expr using Slot[1] for x, Slot[2] for y
    // Return as Function[{x, y}, poly_expr] using formal params
    let slot_x = Expr::Slot(1);
    let slot_y = Expr::Slot(2);

    // Build polynomial expression
    let mut terms: Vec<((i32, i32), i128)> = poly.into_iter().collect();
    terms.sort_by_key(|a| a.0);

    if terms.is_empty() {
      return Ok(Expr::Function {
        body: Box::new(Expr::Integer(0)),
      });
    }

    let mut term_exprs: Vec<Expr> = Vec::new();
    for &((xp, yp), coeff) in &terms {
      let mut factors: Vec<Expr> = Vec::new();
      if coeff != 1 || (xp == 0 && yp == 0) {
        factors.push(Expr::Integer(coeff));
      }
      if xp == 1 {
        factors.push(slot_x.clone());
      } else if xp > 1 {
        factors.push(pow(slot_x.clone(), Expr::Integer(xp as i128)));
      }
      if yp == 1 {
        factors.push(slot_y.clone());
      } else if yp > 1 {
        factors.push(pow(slot_y.clone(), Expr::Integer(yp as i128)));
      }
      let term = if factors.len() == 1 {
        factors.pop().unwrap()
      } else {
        times(factors)
      };
      term_exprs.push(term);
    }

    let poly_expr = if term_exprs.len() == 1 {
      term_exprs.pop().unwrap()
    } else {
      plus(term_exprs)
    };

    return Ok(Expr::Function {
      body: Box::new(poly_expr),
    });
  }

  // BoundedRegionQ[region] — test if a geometric region is bounded
  if name == "BoundedRegionQ"
    && args.len() == 1
    && let Expr::FunctionCall {
      name: rname,
      args: _,
    } = &args[0]
  {
    let result = match rname.as_str() {
      // Bounded regions
      "Disk" | "Ball" | "Rectangle" | "Cuboid" | "Polygon" | "Triangle"
      | "Line" | "BezierCurve" | "BSplineCurve" | "Circle" | "Sphere"
      | "Ellipsoid" | "Cone" | "Cylinder" | "Tetrahedron" | "Hexahedron"
      | "Prism" | "Pyramid" | "Point" | "Interval" | "Simplex"
      | "Parallelepiped" | "Annulus" | "StadiumShape" | "DiskSegment"
      | "SphericalShell" | "CapsuleShape" | "Torus" | "FilledTorus"
      | "Parallelogram" => Some(true),
      // Unbounded regions
      "HalfPlane" | "HalfSpace" | "InfiniteLine" | "InfinitePlane"
      | "HalfLine" | "ConicHullRegion" | "AffineHalfSpace" | "AffineSpace" => {
        Some(false)
      }
      _ => None,
    };
    if let Some(b) = result {
      return Ok(bool_expr(b));
    }
  }
  // What is no region is no bounded one.
  if name == "BoundedRegionQ"
    && args.len() == 1
    && matches!(
      evaluate_function_call_ast("RegionQ", args)?,
      Expr::Identifier(ref t) if t == "False"
    )
  {
    return Ok(bool_expr(false));
  }

  // RegionQ[expr] — True when expr is a geometric region (a call to a known
  // region head), False otherwise. A bare region symbol like `Disk` (no
  // arguments) is not a region.
  if name == "RegionQ" && args.len() == 1 {
    let is_region = matches!(&args[0], Expr::FunctionCall { name: rname, .. }
      if matches!(rname.as_str(),
        // Bounded primitives.
        "Disk" | "Ball" | "Rectangle" | "Cuboid" | "Polygon" | "Triangle"
        | "Line" | "BezierCurve" | "BSplineCurve" | "Circle" | "Sphere"
        | "Ellipsoid" | "Cone" | "Cylinder" | "Tetrahedron" | "Hexahedron"
        | "Prism" | "Pyramid" | "Point" | "Interval" | "Simplex"
        | "Parallelepiped" | "Annulus" | "StadiumShape" | "DiskSegment"
        | "SphericalShell" | "CapsuleShape" | "Torus" | "FilledTorus"
        | "Parallelogram" | "RegularPolygon"
        // Unbounded / affine regions.
        | "HalfPlane" | "HalfSpace" | "InfiniteLine" | "InfinitePlane"
        | "HalfLine" | "ConicHullRegion" | "AffineHalfSpace" | "AffineSpace"
        | "Hyperplane"
        // Derived / general regions.
        | "ImplicitRegion" | "EmptyRegion" | "FullRegion" | "MeshRegion"
        | "BoundaryMeshRegion" | "BooleanRegion" | "Region"));
    return Ok(bool_expr(is_region));
  }

  // A hyperplane given by its normal alone passes through the origin.
  if name == "Hyperplane"
    && let [normal @ Expr::List(items)] = args
    && !items.iter().all(|i| matches!(i, Expr::Integer(0)))
    && !items.iter().any(|i| matches!(i, Expr::List(_)))
  {
    return Ok(call(name, vec![normal.clone(), Expr::Integer(0)]));
  }
  // The abelian group of one cyclic factor is that cyclic group.
  if name == "AbelianGroup"
    && let [Expr::List(orders)] = args
  {
    match &orders[..] {
      [] => return Ok(call1("CyclicGroup", Expr::Integer(0))),
      [order @ Expr::Integer(n)] if *n >= 0 => {
        return Ok(call1("CyclicGroup", order.clone()));
      }
      _ => {}
    }
  }

  // MeshRegionQ[expr] / BoundaryMeshRegionQ[expr]: True only when expr is a
  // well-formed MeshRegion / BoundaryMeshRegion object (a coordinate list plus
  // at least one cell specification), False for anything else.
  if (name == "MeshRegionQ" || name == "BoundaryMeshRegionQ") && args.len() == 1
  {
    let head = if name == "MeshRegionQ" {
      "MeshRegion"
    } else {
      "BoundaryMeshRegion"
    };
    let ok = matches!(&args[0], Expr::FunctionCall { name: rname, args: rargs }
      if rname == head && rargs.len() >= 2
        && matches!(&rargs[0], Expr::List(coords) if !coords.is_empty()));
    return Ok(bool_expr(ok));
  }

  // FunctionContinuous[f, x] or FunctionContinuous[{f, cond}, x] or FunctionContinuous[f, {x, y, ...}]
  // A variable is a symbol or an indexed name, never a number, a string or
  // an arithmetic expression.
  if name == "FunctionContinuous" && (args.len() == 2 || args.len() == 3) {
    let vars: Vec<&Expr> = match &args[1] {
      Expr::List(items) => items.iter().collect(),
      v => vec![v],
    };
    if let Some(bad) = vars.into_iter().find(|v| {
      matches!(
        v,
        Expr::String(_) | Expr::BinaryOp { .. } | Expr::UnaryOp { .. }
      ) || crate::functions::predicate_ast::is_numeric_q(v)
        || matches!(v, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Plus" | "Times" | "Power"))
    }) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "FunctionContinuous::isvar: ",
        bad,
        " is not a valid scalar variable.",
      ));
      return Ok(unevaluated(name, args));
    }
  }
  // Without a condition the function has to be continuous everywhere.
  if name == "FunctionContinuous"
    && let [Expr::List(pair), rest @ ..] = args
    && let [function, Expr::Identifier(condition)] = pair.as_slice()
    && condition == "True"
    && !rest.is_empty()
  {
    let mut plain = args.to_vec();
    plain[0] = function.clone();
    let verdict = evaluate_function_call_ast(name, &plain)?;
    return Ok(if matches!(verdict, Expr::Identifier(_)) {
      verdict
    } else {
      unevaluated(name, args)
    });
  }
  if name == "FunctionContinuous" && (args.len() == 2 || args.len() == 3) {
    if matches!(&args[0], Expr::Identifier(s) if s == "Indeterminate") {
      return Ok(unevaluated(name, args));
    }
    // Nothing is known of a function without a definition.
    fn has_unknown_function(e: &Expr) -> bool {
      matches!(e, Expr::FunctionCall { name, args }
        if !crate::evaluator::functions::is_builtin_symbol(name)
          || name == "Sqrt" && args.len() != 1)
        || matches!(e, Expr::CurriedCall { .. })
        || crate::syntax::any_child(e, has_unknown_function)
    }
    if has_unknown_function(&args[0]) {
      return Ok(unevaluated(name, args));
    }
    // Helper: check if an expression is continuous over all reals w.r.t. given variables
    fn is_continuous_on_reals(expr: &Expr, vars: &[String]) -> Option<bool> {
      if matches!(expr, Expr::FunctionCall { .. })
        && !expr_mentions_vars(expr, vars)
        && !crate::functions::calculus_ast::is_nonfinite_result(expr)
      {
        return Some(true);
      }
      match expr {
        Expr::Integer(_)
        | Expr::Real(_)
        | Expr::BigInteger(_)
        | Expr::BigFloat(_, _)
        | Expr::Constant(_) => Some(true),
        // An infinite value is nowhere continuous.
        Expr::Identifier(s) if s == "Infinity" || s == "ComplexInfinity" => {
          Some(false)
        }
        // Continuous either way: as the identity when `s` is one of the
        // variables, and as a constant when it is not.
        Expr::Identifier(_) => Some(true),
        Expr::FunctionCall { name, args } => {
          match name.as_str() {
            // Everywhere-continuous elementary functions
            "Sin" | "Cos" | "Sinh" | "Cosh" | "Exp" | "Tanh" | "Sech"
            | "ArcTan" | "ArcSinh" | "Erf" | "Erfc" | "Sinc" => {
              if args.len() == 1 {
                is_continuous_on_reals(&args[0], vars)
              } else {
                None
              }
            }
            "Abs" | "RealAbs" | "Re" | "Im" | "Conjugate" | "Ramp"
            | "UnitTriangle" | "TriangleWave" | "HeavisideLambda"
            | "LogisticSigmoid" | "AiryAi" | "AiryBi" | "FresnelS"
            | "FresnelC" | "SinIntegral" | "Fibonacci" | "Haversine"
            | "Gudermannian" => {
              if args.len() == 1 {
                is_continuous_on_reals(&args[0], vars)
              } else {
                None
              }
            }
            "Clip" if !args.is_empty() => {
              if args[1..].iter().any(|a| expr_mentions_vars(a, vars)) {
                None
              } else {
                is_continuous_on_reals(&args[0], vars)
              }
            }
            "Max" | "Min" => {
              let parts: Vec<Option<bool>> = args
                .iter()
                .map(|a| is_continuous_on_reals(a, vars))
                .collect();
              if parts.contains(&Some(false)) {
                Some(false)
              } else {
                parts.iter().all(|p| *p == Some(true)).then_some(true)
              }
            }
            "Surd" if matches!(args.get(1), Some(Expr::Integer(n)) if *n > 0 && n % 2 == 1) => {
              is_continuous_on_reals(&args[0], vars)
            }
            // Steps, jumps and poles along the variable itself.
            "IntegerPart" | "FractionalPart" | "Mod" | "Quotient"
            | "UnitStep" | "HeavisideTheta" | "HeavisidePi" | "UnitBox"
            | "PrimePi" | "SawtoothWave" | "SquareWave" | "KroneckerDelta"
            | "DiracDelta" | "Zeta" | "ArcSin" | "ArcCot" | "Arg"
              if matches!(args.first(), Some(Expr::Identifier(s)) if vars.contains(s))
                && args[1..].iter().all(|a| {
                  !expr_mentions_vars(a, vars)
                    || matches!(a, Expr::Identifier(_))
                }) =>
            {
              Some(false)
            }
            // Functions not continuous on all reals
            "Tan" | "Cot" | "Sec" | "Csc" | "Log" | "Sqrt" | "Floor"
            | "Ceiling" | "Round" | "Sign" | "Coth" | "Csch"
              if args.len() == 1
                || matches!(
                  name.as_str(),
                  "Log" | "Floor" | "Ceiling" | "Round"
                ) && args.len() == 2 =>
            {
              if args.iter().any(|a| expr_mentions_vars(a, vars)) {
                Some(false)
              } else {
                Some(true)
              }
            }
            "Plus" | "Times" => {
              let mut all_true = true;
              for arg in args {
                match is_continuous_on_reals(arg, vars) {
                  Some(true) => {}
                  Some(false) => return Some(false),
                  None => all_true = false,
                }
              }
              if all_true { Some(true) } else { None }
            }
            "Power" if args.len() == 2 => {
              let base = &args[0];
              let exp = &args[1];
              let base_has_var = expr_mentions_vars(base, vars);
              let exp_has_var = expr_mentions_vars(exp, vars);

              if !base_has_var && !exp_has_var {
                return Some(true);
              }

              match exp {
                Expr::Integer(n) if *n >= 0 => {
                  is_continuous_on_reals(base, vars)
                }
                Expr::Integer(_) => {
                  if base_has_var {
                    Some(false)
                  } else {
                    Some(true)
                  }
                }
                Expr::FunctionCall {
                  name: rname,
                  args: rargs,
                } if rname == "Rational" && rargs.len() == 2 => {
                  if base_has_var {
                    Some(false)
                  } else {
                    Some(true)
                  }
                }
                _ => {
                  if !exp_has_var && !base_has_var {
                    Some(true)
                  } else {
                    None
                  }
                }
              }
            }
            "Rational" if args.len() == 2 => Some(true),
            "Gamma" if args.len() == 1 => {
              if expr_mentions_vars(&args[0], vars) {
                Some(false)
              } else {
                Some(true)
              }
            }
            "Gamma" if args.len() == 2 => {
              is_continuous_on_reals(&args[1], vars)
            }
            _ => None,
          }
        }
        Expr::BinaryOp { op, left, right } => match op {
          BinaryOperator::Plus
          | BinaryOperator::Minus
          | BinaryOperator::Times => {
            match (
              is_continuous_on_reals(left, vars),
              is_continuous_on_reals(right, vars),
            ) {
              (Some(true), Some(true)) => Some(true),
              (Some(false), _) | (_, Some(false)) => Some(false),
              _ => None,
            }
          }
          BinaryOperator::Divide => {
            let right_has_var = expr_mentions_vars(right, vars);
            if right_has_var {
              Some(false) // Division by expression with variable
            } else {
              is_continuous_on_reals(left, vars)
            }
          }
          BinaryOperator::Power => {
            let base_has_var = expr_mentions_vars(left, vars);
            let exp_has_var = expr_mentions_vars(right, vars);
            if !base_has_var && !exp_has_var {
              return Some(true);
            }
            if !base_has_var && exp_has_var {
              // constant^f(x) — continuous if f(x) is continuous (e.g. E^x)
              return is_continuous_on_reals(right, vars);
            }
            match right.as_ref() {
              Expr::Integer(n) if *n >= 0 => is_continuous_on_reals(left, vars),
              Expr::Integer(_) => {
                if base_has_var {
                  Some(false)
                } else {
                  Some(true)
                }
              }
              Expr::FunctionCall { name: rn, args: ra }
                if rn == "Rational" && ra.len() == 2 =>
              {
                if base_has_var {
                  Some(false)
                } else {
                  Some(true)
                }
              }
              _ => None,
            }
          }
          _ => None,
        },
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } => is_continuous_on_reals(operand, vars),
        _ => None,
      }
    }

    fn expr_mentions_vars(expr: &Expr, vars: &[String]) -> bool {
      match expr {
        Expr::Identifier(s) => vars.contains(s),
        Expr::Integer(_)
        | Expr::Real(_)
        | Expr::BigInteger(_)
        | Expr::BigFloat(_, _)
        | Expr::Constant(_) => false,
        Expr::FunctionCall { args, .. } => {
          args.iter().any(|a| expr_mentions_vars(a, vars))
        }
        Expr::List(items) => items.iter().any(|a| expr_mentions_vars(a, vars)),
        Expr::BinaryOp { left, right, .. } => {
          expr_mentions_vars(left, vars) || expr_mentions_vars(right, vars)
        }
        Expr::UnaryOp { operand, .. } => expr_mentions_vars(operand, vars),
        _ => true,
      }
    }

    fn is_continuous_on_positive(expr: &Expr, vars: &[String]) -> Option<bool> {
      match expr {
        Expr::Integer(_)
        | Expr::Real(_)
        | Expr::BigInteger(_)
        | Expr::BigFloat(_, _)
        | Expr::Constant(_) => Some(true),
        Expr::Identifier(_) => Some(true),
        Expr::FunctionCall { name, args } => match name.as_str() {
          "Sin" | "Cos" | "Sinh" | "Cosh" | "Exp" | "Tanh" | "Sech"
          | "ArcTan" | "ArcSinh" | "Erf" | "Erfc" | "Sinc" | "Abs"
          | "RealAbs" | "Log" | "Sqrt" => {
            if args.len() == 1 {
              is_continuous_on_positive(&args[0], vars)
            } else {
              None
            }
          }
          "Power" if args.len() == 2 => match &args[1] {
            Expr::Integer(n) if *n >= 0 => {
              is_continuous_on_positive(&args[0], vars)
            }
            Expr::Integer(_) => is_continuous_on_positive(&args[0], vars),
            Expr::FunctionCall { name: rn, args: ra }
              if rn == "Rational" && ra.len() == 2 =>
            {
              is_continuous_on_positive(&args[0], vars)
            }
            _ => None,
          },
          "Plus" | "Times" => {
            let mut all = true;
            for a in args {
              match is_continuous_on_positive(a, vars) {
                Some(true) => {}
                Some(false) => return Some(false),
                None => all = false,
              }
            }
            if all { Some(true) } else { None }
          }
          "Rational" if args.len() == 2 => Some(true),
          "Floor" | "Ceiling" | "Round" | "Sign" | "Tan" | "Cot" | "Sec"
          | "Csc" => {
            if args.iter().any(|a| expr_mentions_vars(a, vars)) {
              Some(false)
            } else {
              Some(true)
            }
          }
          _ => None,
        },
        Expr::BinaryOp { op, left, right } => match op {
          BinaryOperator::Plus
          | BinaryOperator::Minus
          | BinaryOperator::Times => {
            match (
              is_continuous_on_positive(left, vars),
              is_continuous_on_positive(right, vars),
            ) {
              (Some(true), Some(true)) => Some(true),
              (Some(false), _) | (_, Some(false)) => Some(false),
              _ => None,
            }
          }
          BinaryOperator::Divide => {
            // On positive domain, division is fine as long as both parts are continuous
            match (
              is_continuous_on_positive(left, vars),
              is_continuous_on_positive(right, vars),
            ) {
              (Some(true), Some(true)) => Some(true),
              (Some(false), _) | (_, Some(false)) => Some(false),
              _ => None,
            }
          }
          BinaryOperator::Power => {
            // On positive domain, all powers are continuous
            match (
              is_continuous_on_positive(left, vars),
              is_continuous_on_positive(right, vars),
            ) {
              (Some(true), Some(true)) => Some(true),
              (Some(false), _) | (_, Some(false)) => Some(false),
              _ => None,
            }
          }
          _ => None,
        },
        Expr::UnaryOp {
          op: UnaryOperator::Minus,
          operand,
        } => is_continuous_on_positive(operand, vars),
        _ => None,
      }
    }

    let (func_expr, condition) = match &args[0] {
      Expr::List(items) if items.len() == 2 => (&items[0], Some(&items[1])),
      other => (other, None),
    };

    let var_names: Vec<String> = match &args[1] {
      Expr::Identifier(s) => vec![s.clone()],
      Expr::List(items) => items
        .iter()
        .filter_map(|e| {
          if let Expr::Identifier(s) = e {
            Some(s.clone())
          } else {
            None
          }
        })
        .collect(),
      _ => vec![],
    };

    if !var_names.is_empty() {
      let is_positive_domain = condition.is_some_and(|cond| {
        // Check Comparison { operands: [x, 0], operators: [Greater] }
        if let Expr::Comparison {
          operands,
          operators,
        } = cond
          && operands.len() == 2
            && operators.len() == 1
            && matches!(operators[0], ComparisonOp::Greater | ComparisonOp::GreaterEqual)
            && matches!(&operands[0], Expr::Identifier(s) if var_names.contains(s))
            && matches!(&operands[1], Expr::Integer(0))
          {
            return true;
          }
        // Also check FunctionCall form (Greater[x, 0])
        if let Expr::FunctionCall { name: op, args: cargs } = cond
          && (op == "Greater" || op == "GreaterEqual")
            && cargs.len() == 2
            && matches!(&cargs[0], Expr::Identifier(s) if var_names.contains(s))
            && matches!(&cargs[1], Expr::Integer(0))
          {
            return true;
          }
        false
      });

      let result = if is_positive_domain {
        is_continuous_on_positive(func_expr, &var_names)
      } else if let Some(range) = condition {
        match &var_names[..] {
          [_]
            if is_continuous_on_reals(func_expr, &var_names) == Some(true) =>
          {
            Some(true)
          }
          [var] => continuous_within(func_expr, var, range)?,
          _ => None,
        }
      } else {
        is_continuous_on_reals(func_expr, &var_names)
      };

      if let Some(b) = result {
        let verdict = bool_expr(b);
        if args.len() > 2 {
          return Ok(verdict);
        }
        let mut conditions = Vec::new();
        return Ok(
          match parameter_conditions(func_expr, &var_names, &mut conditions) {
            None => verdict,
            Some(parameters) => {
              conditions
                .insert(0, call("Element", vec![parameters, id_expr("Reals")]));
              let condition = if conditions.len() == 1 {
                conditions.remove(0)
              } else {
                call("And", conditions)
              };
              let condition =
                crate::evaluator::evaluate_expr_to_expr(&condition)?;
              call("ConditionalExpression", vec![verdict, condition])
            }
          },
        );
      }
    }
  }

  // GraphEmbedding[graph] or GraphEmbedding[graph, method] — vertex coordinates
  if name == "GraphEmbedding" && (args.len() == 1 || args.len() == 2) {
    // Explicit `VertexCoordinates` are the embedding, exactly as given (a
    // list in vertex order, or `v -> {x, y}` rules; vertices a partial rule
    // list leaves out get the default layout's position)
    if args.len() == 1
      && let Expr::FunctionCall {
        name: gname,
        args: gargs,
      } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(verts) = &gargs[0]
      && let Some(spec) = gargs[2..]
        .iter()
        .flat_map(|o| match o {
          Expr::List(items) => items.to_vec(),
          other => vec![other.clone()],
        })
        .find_map(|o| match &o {
          Expr::Rule {
            pattern,
            replacement,
          } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "VertexCoordinates") => {
            Some(replacement.as_ref().clone())
          }
          _ => None,
        })
      && let Expr::List(items) = &spec
    {
      let is_point = |e: &Expr| matches!(e, Expr::List(p) if p.len() >= 2);
      if items.len() == verts.len() && items.iter().all(is_point) {
        return Ok(spec.clone());
      }
      let rules: Vec<(String, Expr)> = items
        .iter()
        .filter_map(|it| match it {
          Expr::Rule {
            pattern,
            replacement,
          } if is_point(replacement) => Some((
            crate::syntax::expr_to_string(pattern),
            (**replacement).clone(),
          )),
          _ => None,
        })
        .collect();
      if !rules.is_empty() && rules.len() == items.len() {
        let mut stripped = gargs.to_vec();
        stripped.retain(|o| {
          !matches!(o, Expr::Rule { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "VertexCoordinates"))
        });
        let fallback = evaluate_function_call_ast(
          "GraphEmbedding",
          &[call("Graph", stripped)],
        )?;
        let fallback_items = match &fallback {
          Expr::List(f) => f.to_vec(),
          _ => Vec::new(),
        };
        return Ok(Expr::List(
          verts
            .iter()
            .enumerate()
            .map(|(i, v)| {
              let key = crate::syntax::expr_to_string(v);
              rules
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, p)| p.clone())
                .or_else(|| fallback_items.get(i).cloned())
                .unwrap_or_else(|| {
                  Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())
                })
            })
            .collect(),
        ));
      }
    }
    if let Some(coords) = crate::functions::graph::planar_graph_embedding(args)
    {
      return Ok(coords);
    }
    if let Expr::FunctionCall {
      name: gname,
      args: gargs,
    } = &args[0]
      && gname == "Graph"
      && gargs.len() >= 2
      && let Expr::List(verts) = &gargs[0]
    {
      if verts.is_empty() {
        return Ok(Expr::List(vec![].into()));
      }
      // The positions the graph is drawn with (its `GraphLayout`, or the
      // automatic layout). `GraphEmbedding[g, layout]` lays it out with
      // `layout` in place of its own.
      let with_layout;
      let gargs = match args.get(1) {
        Some(layout) => {
          let mut owned: Vec<Expr> = gargs
            .iter()
            .filter(|opt| {
              !crate::evaluator::dispatch::list_operations::as_rule(opt)
                .is_some_and(|(p, _)| {
                  matches!(p, Expr::Identifier(n) if n == "GraphLayout")
                })
            })
            .cloned()
            .collect();
          owned.push(Expr::Rule {
            pattern: Box::new(Expr::Identifier("GraphLayout".to_string())),
            replacement: Box::new(layout.clone()),
          });
          with_layout = owned;
          &with_layout[..]
        }
        None => &gargs[..],
      };
      if let Some(pts) =
        crate::functions::graph::computed_graph_embedding(gargs)
      {
        let coords: Vec<Expr> = pts
          .into_iter()
          .map(|(x, y)| Expr::List(vec![Expr::Real(x), Expr::Real(y)].into()))
          .collect();
        return Ok(Expr::List(coords.into()));
      }
    }
    // Return unevaluated for non-graph input
    return Ok(unevaluated(name, args));
  }

  // SubstitutionSystem[rules, init] — one step, returning just the new state.
  if name == "SubstitutionSystem" && args.len() == 2 {
    let evolved = evaluate_function_call_ast(
      name,
      &[args[0].clone(), args[1].clone(), Expr::Integer(1)],
    )?;
    if let Expr::List(states) = &evolved
      && states.len() == 2
    {
      return Ok(states[1].clone());
    }
    return Ok(unevaluated(name, args));
  }

  // SubstitutionSystem[rules, init, n] — apply substitution rules iteratively.
  // `{n}` asks for the state at step n alone rather than the whole history,
  // `{tmin, tmax}` for steps tmin through tmax and `{tmin, tmax, dt}` for
  // every dt-th of them.
  if name == "SubstitutionSystem"
    && args.len() == 3
    && let Some((n_steps, first, stride)) = match &args[2] {
      Expr::Integer(n) => Some((*n, 0, 1)),
      Expr::List(spec) => {
        match spec
          .iter()
          .map(|e| match e {
            Expr::Integer(k) => Some(*k),
            _ => None,
          })
          .collect::<Option<Vec<i128>>>()
          .as_deref()
        {
          Some([n]) => Some((*n, *n, 1)),
          Some([lo, hi]) if lo >= &0 && lo <= hi => Some((*hi, *lo, 1)),
          Some([lo, hi, dt]) if lo >= &0 && lo <= hi && dt > &0 => {
            Some((*hi, *lo, *dt))
          }
          _ => None,
        }
      }
      _ => None,
    }
    && n_steps >= 0
  {
    let n = n_steps as usize;
    let finish = |history: Vec<Expr>| -> Expr {
      Expr::List(
        history
          .into_iter()
          .skip(first as usize)
          .step_by(stride as usize)
          .collect(),
      )
    };
    // Extract rules from either Expr::Rule or Expr::FunctionCall{name:"Rule",...}
    let extract_rules = |rule_list: &[Expr]| -> Vec<(Expr, Expr)> {
      let mut rules = Vec::new();
      for rule in rule_list {
        match rule {
          Expr::Rule {
            pattern,
            replacement,
          } => {
            rules.push((*pattern.clone(), *replacement.clone()));
          }
          Expr::FunctionCall {
            name: rn,
            args: rargs,
          } if rn == "Rule" && rargs.len() == 2 => {
            rules.push((rargs[0].clone(), rargs[1].clone()));
          }
          _ => {}
        }
      }
      rules
    };

    // Check if string mode or list mode
    if let Expr::String(init_str) = &args[1] {
      // String mode: rules map single chars to strings
      if let Expr::List(rule_list) = &args[0] {
        let raw_rules = extract_rules(rule_list);
        let mut rules: Vec<(char, String)> = Vec::new();
        for (from, to) in &raw_rules {
          if let (Expr::String(from_s), Expr::String(to_s)) = (from, to)
            && let Some(ch) = from_s.chars().next()
          {
            rules.push((ch, to_s.clone()));
          }
        }
        let mut history: Vec<Expr> = vec![Expr::String(init_str.clone())];
        let mut current = init_str.clone();
        for _ in 0..n {
          let mut next = String::new();
          for ch in current.chars() {
            if let Some((_from, to)) = rules.iter().find(|(f, _)| *f == ch) {
              next.push_str(to);
            } else {
              next.push(ch);
            }
          }
          current = next;
          history.push(Expr::String(current.clone()));
        }
        return Ok(finish(history));
      }
    } else if let Expr::List(init_list) = &args[1] {
      // 2D mode: every cell expands into its block and the blocks are glued
      // with `ArrayFlatten`, so an m x n grid whose cells expand to p x q
      // becomes (m*p) x (n*q). Blocks that do not tile leave that
      // `ArrayFlatten` unevaluated, and so does every later step.
      if let Expr::List(rule_list) = &args[0]
        && let Some(blocks) =
          two_d_substitution_blocks(&extract_rules(rule_list))
        && init_list.iter().all(|row| matches!(row, Expr::List(_)))
      {
        let block_of = |cell: &Expr| {
          let key = expr_to_string(cell);
          blocks
            .iter()
            .find(|(k, _)| *k == key)
            .map_or_else(|| cell.clone(), |(_, b)| b.clone())
        };
        let mut state = Expr::List(init_list.clone());
        let mut history: Vec<Expr> = vec![state.clone()];
        for _ in 0..n {
          let blocked = match &state {
            Expr::List(rows)
              if rows.iter().all(|r| matches!(r, Expr::List(_))) =>
            {
              Expr::List(
                rows
                  .iter()
                  .map(|row| match row {
                    Expr::List(cells) => {
                      Expr::List(cells.iter().map(block_of).collect())
                    }
                    other => other.clone(),
                  })
                  .collect(),
              )
            }
            other => other.clone(),
          };
          state = evaluate_function_call_ast(
            "ArrayFlatten",
            &[blocked, Expr::Integer(2)],
          )?;
          history.push(state.clone());
        }
        return Ok(finish(history));
      }
      // List mode: rules map elements to lists
      if let Expr::List(rule_list) = &args[0] {
        let raw_rules = extract_rules(rule_list);
        let mut rules: Vec<(String, Vec<Expr>)> = Vec::new();
        for (from, to) in &raw_rules {
          if let Expr::List(to_list) = to {
            rules.push((expr_to_string(from), to_list.to_vec()));
          }
        }
        let mut history: Vec<Expr> = vec![Expr::List(init_list.clone())];
        let mut current = init_list.clone();
        for _ in 0..n {
          let mut next: Vec<Expr> = Vec::new();
          for elem in &current {
            let elem_str = expr_to_string(elem);
            if let Some((_from, to)) =
              rules.iter().find(|(f, _)| *f == elem_str)
            {
              next.extend(to.clone());
            } else {
              next.push(elem.clone());
            }
          }
          current = next.into();
          history.push(Expr::List(current.clone()));
        }
        return Ok(finish(history));
      }
    }
  }

  // FileBaseName[File[path]] and FileExtension[File[path]] name the file
  // the same way the bare path does.
  if matches!(name, "FileBaseName" | "FileExtension")
    && let [
      Expr::FunctionCall {
        name: file,
        args: fa,
      },
    ] = args
    && file == "File"
    && let [path @ Expr::String(_)] = fa.as_slice()
  {
    return evaluate_function_call_ast(name, std::slice::from_ref(path));
  }

  // FileBaseName[path] — get file name without extension
  if name == "FileBaseName"
    && args.len() == 1
    && let Expr::String(path) = &args[0]
  {
    let base = std::path::Path::new(path)
      .file_stem()
      .and_then(|s| s.to_str())
      .unwrap_or("")
      .to_string();
    return Ok(Expr::String(base));
  }

  // FileExtension[path] — get file extension
  if name == "FileExtension"
    && args.len() == 1
    && let Expr::String(path) = &args[0]
  {
    let ext = std::path::Path::new(path)
      .extension()
      .and_then(|e| e.to_str())
      .unwrap_or("")
      .to_string();
    return Ok(Expr::String(ext));
  }

  // FileExistsQ[path] — check if file/directory exists
  if name == "FileExistsQ"
    && args.len() == 1
    && let Expr::String(path) = &args[0]
  {
    let exists = crate::vfs::exists(path);
    return Ok(bool_expr(exists));
  }
  // What is no file name names no file.
  if name == "FileExistsQ"
    && args.len() == 1
    && !matches!(&args[0], Expr::FunctionCall { name, .. }
      if name == "File" || name == "URL")
  {
    return Ok(bool_expr(false));
  }

  // FileInformation[path] — wolframscript returns `{}` when the file does
  // not exist; a populated list of properties when it does. Match the
  // not-found behavior; defer the populated-list shape until needed.
  if name == "FileInformation"
    && args.len() == 1
    && let Expr::String(path) = &args[0]
    && !crate::vfs::exists(path)
  {
    return Ok(Expr::List(vec![].into()));
  }

  // DeleteFile[path] or DeleteFile[{path1, path2, …}] — delete files.
  // wolframscript emits `DeleteFile::fdnfnd: Directory or file "<name>"
  // not found.` on the first missing entry and returns the `$Failed`
  // symbol (not `$Failed[]`).
  if name == "DeleteFile" && args.len() == 1 {
    let paths: Option<Vec<String>> = match &args[0] {
      Expr::String(s) => Some(vec![s.clone()]),
      Expr::List(items) => items
        .iter()
        .map(|it| match it {
          Expr::String(s) => Some(s.clone()),
          _ => None,
        })
        .collect(),
      _ => None,
    };
    if let Some(paths) = paths {
      for path in &paths {
        if std::fs::remove_file(crate::vfs::resolve(path)).is_err() {
          crate::emit_message(&crate::syntax::lay_out_quoted(
            format!(
              "DeleteFile::fdnfnd: Directory or file \"{path}\" not found."
            ),
            path,
          ));
          return Ok(fail_expr());
        }
      }
      return Ok(null_expr());
    }
    // Non-string / non-list-of-strings argument: emit the
    // wolframscript-style type-error message and leave the call
    // unevaluated.
    let arg_str = expr_to_string(&args[0]);
    crate::emit_message(&format!(
      "DeleteFile::strs: A string or nonempty list of strings is expected at position 1 in DeleteFile[{arg_str}]."
    ));
    return Ok(unevaluated("DeleteFile", args));
  }

  // RenameFile[source, dest] — rename/move a file
  if name == "RenameFile"
    && args.len() >= 2
    && let Expr::String(source) = &args[0]
    && let Expr::String(dest) = &args[1]
  {
    let Some(overwrite) = overwrite_target_option(&args[2..]) else {
      return Ok(unevaluated("RenameFile", args));
    };
    // The new name must not exist yet unless OverwriteTarget -> True.
    if crate::vfs::exists(source)
      && crate::vfs::exists(dest)
      && !may_overwrite("RenameFile", dest, overwrite)
    {
      return Ok(fail_expr());
    }
    match std::fs::rename(
      crate::vfs::resolve(source),
      crate::vfs::resolve(dest),
    ) {
      Ok(()) => return Ok(Expr::String(dest.clone())),
      Err(_e) => {
        // wolframscript reports the absolute path; resolve relative
        // paths against the current working directory so the message
        // matches exactly.
        let abs = crate::vfs::resolve(source).to_string_lossy().into_owned();
        crate::emit_message(&crate::syntax::lay_out_quoted(
          format!("RenameFile::fdnfnd: Directory or file \"{abs}\" not found."),
          &abs,
        ));
        return Ok(fail_expr());
      }
    }
  }

  // RenameDirectory[source, dest] — rename/move a directory (wolframscript
  // also renames plain files with it). Returns the absolute destination
  // path; missing sources emit `fdnfnd` with the absolute path, existing
  // destinations emit `eexist` with the path as given, and non-string
  // arguments stay unevaluated without a message.
  if name == "RenameDirectory" && args.len() == 2 {
    if let (Expr::String(source), Expr::String(dest)) = (&args[0], &args[1]) {
      let to_abs =
        |p: &str| crate::vfs::resolve(p).to_string_lossy().into_owned();
      if !crate::vfs::exists(source) {
        let abs = to_abs(source);
        crate::emit_message(&crate::syntax::lay_out_quoted(
          format!(
            "RenameDirectory::fdnfnd: Directory or file \"{abs}\" not found."
          ),
          &abs,
        ));
        return Ok(fail_expr());
      }
      if crate::vfs::exists(dest) {
        crate::emit_message(&format!(
          "RenameDirectory::eexist: {dest} already exists."
        ));
        return Ok(fail_expr());
      }
      match std::fs::rename(
        crate::vfs::resolve(source),
        crate::vfs::resolve(dest),
      ) {
        Ok(()) => return Ok(Expr::String(to_abs(dest))),
        Err(_) => return Ok(fail_expr()),
      }
    }
    return Ok(unevaluated("RenameDirectory", args));
  }

  // DeleteDirectory[path] — remove an empty directory. Mirror
  // wolframscript's error paths: non-string args emit `strs`, missing
  // directories emit `dirnf`, non-empty dirs emit `dirne`.
  if name == "DeleteDirectory" && args.len() == 1 {
    let path = if let Expr::String(s) = &args[0] {
      s.clone()
    } else {
      let arg_str = expr_to_string(&args[0]);
      crate::emit_message(&format!(
        "DeleteDirectory::strs: A string or nonempty list of strings is expected at position 1 in DeleteDirectory[{arg_str}]."
      ));
      return Ok(unevaluated("DeleteDirectory", args));
    };
    let resolved = crate::vfs::resolve(&path);
    if !resolved.exists() {
      crate::emit_message(&format!(
        "DeleteDirectory::dirnf: Directory {path} not found."
      ));
      return Ok(fail_expr());
    }
    match std::fs::remove_dir(&resolved) {
      Ok(()) => return Ok(null_expr()),
      Err(_) => {
        return Ok(fail_expr());
      }
    }
  }

  // CopyFile[source, dest] — copy a file
  if name == "CopyFile"
    && args.len() >= 2
    && let (Expr::String(source), Expr::String(dest)) = (&args[0], &args[1])
  {
    let Some(overwrite) = overwrite_target_option(&args[2..]) else {
      return Ok(unevaluated("CopyFile", args));
    };
    if !crate::vfs::exists(source) {
      // Match wolframscript's message, which reports the absolute path.
      let abs = crate::vfs::resolve(source).to_string_lossy().into_owned();
      crate::emit_message(&crate::syntax::lay_out_quoted(
        format!("CopyFile::fdnfnd: Directory or file \"{abs}\" not found."),
        &abs,
      ));
      return Ok(fail_expr());
    }
    if crate::vfs::exists(dest) && !may_overwrite("CopyFile", dest, overwrite) {
      return Ok(fail_expr());
    }
    match std::fs::copy(crate::vfs::resolve(source), crate::vfs::resolve(dest))
    {
      Ok(_) => return Ok(Expr::String(dest.clone())),
      Err(e) => {
        crate::emit_message(&format!("CopyFile::failed: {e}"));
        return Ok(fail_expr());
      }
    }
  }

  // CreateDirectory[path] — create a directory (including intermediate dirs)
  // CreateDirectory[] — create a temporary directory
  if name == "CreateDirectory" {
    if args.is_empty() {
      // Create a temporary directory. Every call makes a *new* one, as
      // Wolfram does: handing the same path back twice lets one caller
      // delete the directory another is still using — the failure that
      // showed up as `DirectoryQ[CreateDirectory[]]` reporting False.
      static NEXT_TEMP_DIR: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);
      let mut last_err = None;
      for _ in 0..1000 {
        let n =
          NEXT_TEMP_DIR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = crate::utils::temporary_directory().join(format!(
          "woxi_{}_{}",
          std::process::id(),
          n
        ));
        // `create_dir` fails rather than reusing an existing directory, so
        // a name left behind by an earlier run is skipped instead of shared.
        match std::fs::create_dir(&path) {
          Ok(()) => {
            return Ok(Expr::String(path.to_string_lossy().into_owned()));
          }
          Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
          Err(e) => {
            last_err = Some(e);
            break;
          }
        }
      }
      let message = last_err.map_or_else(
        || "no free directory name".to_string(),
        |e| e.to_string(),
      );
      crate::emit_message(&format!("CreateDirectory::failed: {message}"));
      return Ok(fail_expr());
    }
    if args.len() == 1 {
      if let Expr::String(path) = &args[0] {
        if crate::vfs::exists(path) {
          crate::emit_message(&format!(
            "CreateDirectory::eexist: {path} already exists."
          ));
          return Ok(fail_expr());
        }
        match std::fs::create_dir_all(crate::vfs::resolve(path)) {
          Ok(()) => return Ok(Expr::String(path.clone())),
          Err(e) => {
            crate::emit_message(&format!("CreateDirectory::failed: {e}"));
            return Ok(fail_expr());
          }
        }
      }
      // Non-string argument
      return Ok(fail_expr());
    }
  }

  // DeleteMissing takes only a list or an association, and a depth.
  if name == "DeleteMissing" && (1..=3).contains(&args.len()) {
    use crate::syntax::{MessagePiece, format_message_pieces};
    if !matches!(&args[0], Expr::List(_) | Expr::Association(_))
      && !matches!(&args[0], Expr::FunctionCall { name, .. }
        if name == "Dataset" || name == "Tabular")
    {
      crate::emit_message(&format_message_pieces(&[
        MessagePiece::Text("DeleteMissing::invrp: The argument ".to_string()),
        MessagePiece::Expr(&args[0]),
        MessagePiece::Text(
          " is not a valid Association or a list.".to_string(),
        ),
      ]));
      return Ok(unevaluated(name, args));
    }
    if let Some(level) = args.get(1)
      && !matches!(level, Expr::Integer(n) if *n >= 0)
      && !matches!(level, Expr::Identifier(i) if i == "Infinity")
    {
      crate::emit_message(&format_message_pieces(&[
        MessagePiece::Text(
          "DeleteMissing::arg2: The second argument ".to_string(),
        ),
        MessagePiece::Expr(level),
        MessagePiece::Text(
          " is expected to be a positive integer or Infinity.".to_string(),
        ),
      ]));
      return Ok(unevaluated(name, args));
    }
    if let Some(depth) = args.get(2)
      && !matches!(depth, Expr::Integer(n) if *n >= 0)
      && !matches!(depth, Expr::Identifier(i) if i == "Infinity")
    {
      crate::emit_message(&format_message_pieces(&[
        MessagePiece::Text(
          "DeleteMissing::arg3: The third argument ".to_string(),
        ),
        MessagePiece::Expr(depth),
        MessagePiece::Text(
          " is expected to be a non-negative integer or Infinity.".to_string(),
        ),
      ]));
      return Ok(unevaluated(name, args));
    }
  }
  // DeleteMissing[list, levelspec] drops the Missing elements at levels 1
  // through levelspec; DeleteMissing[list, levelspec, n] drops the
  // elements there that contain a Missing at depth up to n within them.
  if name == "DeleteMissing"
    && (args.len() == 2 || args.len() == 3)
    && matches!(&args[0], Expr::List(_) | Expr::Association(_))
  {
    let depth = |e: &Expr| -> Option<i128> {
      match e {
        Expr::Identifier(i) if i == "Infinity" => Some(i128::MAX),
        Expr::Integer(n) if *n >= 0 => Some(*n),
        _ => None,
      }
    };
    let (Some(levels), Some(within)) =
      (depth(&args[1]), args.get(2).map_or(Some(0), depth))
    else {
      return Ok(unevaluated(name, args));
    };
    fn is_missing(e: &Expr) -> bool {
      matches!(e, Expr::FunctionCall { name, .. } if name == "Missing")
    }
    fn has_missing(e: &Expr, within: i128) -> bool {
      is_missing(e)
        || within > 0
          && match e {
            Expr::List(items) => {
              items.iter().any(|i| has_missing(i, within - 1))
            }
            Expr::Association(pairs) => {
              pairs.iter().any(|(_, v)| has_missing(v, within - 1))
            }
            _ => false,
          }
    }
    fn prune(e: &Expr, levels: i128, within: i128) -> Expr {
      if levels <= 0 {
        return e.clone();
      }
      match e {
        Expr::List(items) => Expr::List(
          items
            .iter()
            .filter(|i| !has_missing(i, within))
            .map(|i| prune(i, levels - 1, within))
            .collect::<Vec<_>>()
            .into(),
        ),
        Expr::Association(pairs) => Expr::Association(
          pairs
            .iter()
            .filter(|(_, v)| !has_missing(v, within))
            .map(|(k, v)| (k.clone(), prune(v, levels - 1, within)))
            .collect(),
        ),
        other => other.clone(),
      }
    }
    return Ok(prune(&args[0], levels, within));
  }

  // DeleteMissing[list] — remove Missing[] elements from a list
  if name == "DeleteMissing" && args.len() == 1 {
    match &args[0] {
      Expr::List(items) => {
        let filtered: Vec<Expr> = items
            .iter()
            .filter(|item| {
              !matches!(item, Expr::FunctionCall { name, .. } if name == "Missing")
            })
            .cloned()
            .collect();
        return Ok(Expr::List(filtered.into()));
      }
      // On an association, drop key->value pairs whose value is Missing[...].
      Expr::Association(pairs) => {
        let filtered: Vec<(Expr, Expr)> = pairs
            .iter()
            .filter(|(_k, v)| {
              !matches!(v, Expr::FunctionCall { name, .. } if name == "Missing")
            })
            .cloned()
            .collect();
        return Ok(Expr::Association(filtered));
      }
      Expr::FunctionCall {
        name: ds_name,
        args: ds_args,
      } if ds_name == "Dataset" && ds_args.len() == 3 => {
        // DeleteMissing[Dataset[data, type, meta]]
        if let Expr::List(items) = &ds_args[0] {
          let filtered: Vec<Expr> = items
              .iter()
              .filter(|item| {
                !matches!(item, Expr::FunctionCall { name, .. } if name == "Missing")
              })
              .cloned()
              .collect();
          // Recompute type with AnyLength instead of fixed count
          let type_expr = delete_missing_type(&ds_args[1]);
          return Ok(call(
            "Dataset",
            vec![Expr::List(filtered.into()), type_expr, ds_args[2].clone()],
          ));
        }
        // Non-list data in Dataset: pass through
      }
      _ => {}
    }
  }

  // `OperatorApplied[f, 0]` waits for no arguments.
  if name == "OperatorApplied"
    && let [f, arity] = args
    && (matches!(arity, Expr::Integer(0))
      || matches!(arity, Expr::List(slots) if slots.is_empty()))
  {
    return crate::evaluator::function_application::apply_curried_call(f, &[]);
  }

  // PiecewiseExpand — expand certain functions into Piecewise form
  if name == "PiecewiseExpand" && (1..=3).contains(&args.len()) {
    return piecewise_expand(args).map(|e| {
      crate::functions::calculus_ast::normalize_piecewise_conditions(&e)
    });
  }

  // AdjacencyGraph[matrix, opts...] or AdjacencyGraph[vertices, matrix, opts...] — create graph from adjacency matrix
  if name == "AdjacencyGraph" && !args.is_empty() {
    return crate::functions::graph::adjacency_graph_ast(args);
  }

  // MovingAverage[list, r] — simple moving average with window size r.
  // MovingAverage[list, {w1, ..., wr}] — weighted moving average with
  // weights wi over a sliding window; denominator is Sum[wi].
  if name == "MovingAverage"
    && args.len() == 2
    && let Expr::List(items) = &args[0]
  {
    let n = items.len();
    // The data must be a vector or a matrix: rows of one length, or no
    // rows at all.
    let row_lengths: Vec<Option<usize>> = items
      .iter()
      .map(|e| match e {
        Expr::List(row) => Some(row.len()),
        _ => None,
      })
      .collect();
    let vector = row_lengths.iter().all(Option::is_none);
    let matrix = row_lengths.first().is_some_and(Option::is_some)
      && row_lengths.iter().all(|l| *l == row_lengths[0]);
    if !vector && !matrix {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "MovingAverage::vecmat: Argument ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[0]),
        crate::syntax::MessagePiece::Text(
          " at position 1 is neither a nonempty vector nor a nonempty matrix."
            .to_string(),
        ),
      ]));
      return Ok(unevaluated(name, args));
    }
    // The window is a size 1 ≤ r ≤ n or a nonempty weight vector no
    // longer than the data.
    let window_ok = match &args[1] {
      Expr::Integer(r) => *r >= 1 && *r <= n as i128,
      Expr::List(weights) => !weights.is_empty() && weights.len() <= n,
      _ => false,
    };
    if !window_ok {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "MovingAverage::arg2: The second argument ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text(format!(
          " must be a positive integer less than or equal to the length {n} of the first argument, or a vector of length less than or equal to the length of the first argument."
        )),
      ]));
      return Ok(unevaluated(name, args));
    }
    let (window, divisor) = match &args[1] {
      Expr::Integer(r) if *r >= 1 => {
        // Equivalent to weights {1, 1, ..., 1} of length r.
        (vec![Expr::Integer(1); *r as usize], Expr::Integer(*r))
      }
      Expr::List(weights) if !weights.is_empty() => {
        let sum = evaluate_expr_to_expr(&plus(
          weights.iter().cloned().collect::<Vec<_>>(),
        ))?;
        (weights.iter().cloned().collect::<Vec<_>>(), sum)
      }
      _ => {
        return Ok(unevaluated(name, args));
      }
    };
    let r = window.len();
    // Machine-real data with a plain window size: each window's sum is
    // folded directly in f64 (in Plus's order), skipping the per-window
    // Times/Plus expressions.
    if matches!(&args[1], Expr::Integer(_))
      && let Some(xs) = items
        .iter()
        .map(|e| match e {
          Expr::Real(x) => Some(*x),
          _ => None,
        })
        .collect::<Option<Vec<f64>>>()
    {
      let mut result = Vec::with_capacity(n - r + 1);
      for w in xs.windows(r) {
        let sum = crate::functions::math_ast::machine_real_total(w);
        if !sum.is_finite() {
          result.clear();
          break;
        }
        result.push(evaluate_expr_to_expr(&div2(
          Expr::Real(sum),
          divisor.clone(),
        ))?);
      }
      if result.len() == n - r + 1 {
        return Ok(Expr::List(result.into()));
      }
    }
    let mut result = Vec::with_capacity(n - r + 1);
    for i in 0..=(n - r) {
      // Build Sum[w_j * items[i + j]] for j = 0..r, then divide by divisor.
      let mut terms: Vec<Expr> = Vec::with_capacity(r);
      for j in 0..r {
        terms.push(times2(window[j].clone(), items[i + j].clone()));
      }
      let sum = plus(terms);
      let avg = div2(sum, divisor.clone());
      result.push(evaluate_expr_to_expr(&avg)?);
    }
    return Ok(Expr::List(result.into()));
  }

  // BSplineBasis[{d, {u0, ..., um}}, i, x] — the i-th B-spline basis function
  // of degree d on an explicit knot vector (Cox-de Boor recursion, exact for
  // exact input). The last non-empty knot span is closed on the right.
  if name == "BSplineBasis"
    && (args.len() == 2 || args.len() == 3)
    && let Expr::List(spec) = &args[0]
    && spec.len() == 2
    && let Expr::Integer(d) = &spec[0]
    && *d >= 0
    && let Expr::List(knots) = &spec[1]
  {
    let x_arg = args.last().unwrap();
    let i = if args.len() == 3 {
      crate::functions::math_ast::expr_to_i128(&args[1])
    } else {
      Some(0)
    };
    let knots_f: Option<Vec<f64>> = knots
      .iter()
      .map(crate::functions::math_ast::try_eval_to_f64)
      .collect();
    if let (Some(i), Some(knots_f), Some(xf)) = (
      i,
      knots_f,
      crate::functions::math_ast::try_eval_to_f64(x_arg),
    ) && i >= 0
      && knots_f.windows(2).all(|w| w[0] <= w[1])
      && (i as usize) + (*d as usize) + 1 < knots.len()
    {
      let result = bspline_basis_exact(
        i as usize,
        *d as usize,
        x_arg,
        xf,
        knots,
        &knots_f,
      )?;
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    return Ok(unevaluated("BSplineBasis", args));
  }

  // BSplineBasis[d, i, x] — the i-th uniform B-spline basis function of degree
  // d, and its 2-argument shorthand BSplineBasis[d, x] (i = 0). On the default
  // uniform knots this equals a shifted centered cardinal B-spline:
  //   BSplineBasis[d, i, x] = CardinalBSplineBasis[d, (d + 1) (x - 1/2) - i]
  // (verified against wolframscript). Delegating to CardinalBSplineBasis keeps
  // the exact-input path (BSplineBasis[3, 0, 1/2] = 2/3) and the exact integer
  // 0 outside the support. Index i must be a non-negative integer (i > d is
  // allowed and gives 0); a negative i emits invidx and stays unevaluated.
  if name == "BSplineBasis"
    && (args.len() == 2 || args.len() == 3)
    && let Expr::Integer(d) = &args[0]
    && *d >= 0
  {
    let x_arg = args.last().unwrap();
    let i = if args.len() == 3 {
      match crate::functions::math_ast::expr_to_i128(&args[1]) {
        Some(i) => i,
        None => return Ok(unevaluated("BSplineBasis", args)),
      }
    } else {
      0
    };
    // A symbolic coordinate stays unevaluated, like an exact irrational one.
    if !crate::functions::math_ast::is_number_literal(x_arg)
      || crate::functions::math_ast::try_eval_to_f64(x_arg).is_none()
    {
      return Ok(unevaluated("BSplineBasis", args));
    }
    // arg = (d + 1) * (x - 1/2) - i
    let half = call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]);
    let x_shift = crate::functions::math_ast::plus_ast(&[x_arg.clone(), half])?;
    let scaled =
      crate::functions::math_ast::times_ast(&[Expr::Integer(d + 1), x_shift])?;
    let arg =
      crate::functions::math_ast::plus_ast(&[scaled, Expr::Integer(-i)])?;
    return crate::evaluator::evaluate_expr_to_expr(&call(
      "CardinalBSplineBasis",
      vec![Expr::Integer(*d), arg],
    ));
  }

  // TimeValue[s, i] — the present value, TimeValue[s, i, 0].
  if name == "TimeValue" && args.len() == 2 {
    let result = evaluate_function_call_ast(
      "TimeValue",
      &[args[0].clone(), args[1].clone(), Expr::Integer(0)],
    )?;
    if matches!(&result, Expr::FunctionCall { name, .. } if name == "TimeValue")
    {
      return Ok(unevaluated("TimeValue", args));
    }
    return Ok(result);
  }

  // TimeValue[s, i, t] — time value of a present sum s at interest rate
  // i (per period) for t periods. Future value (t > 0) or present value
  // (t < 0): result = s * (1 + i)^t.
  if name == "TimeValue" && args.len() == 3 {
    let (s, i, t) = (&args[0], &args[1], &args[2]);
    // AnnuityDue pays at the start of each interval, so its value is the
    // annuity-immediate value grown by one payment interval:
    //   TimeValue[AnnuityDue[p, t, q], i, t0]
    //     = (1+i)^q * TimeValue[Annuity[p, t, q], i, t0]   (q defaults to 1)
    if let Expr::FunctionCall {
      name: ann_name,
      args: ann_args,
    } = s
      && ann_name == "AnnuityDue"
      && (ann_args.len() == 2 || ann_args.len() == 3)
    {
      let q = ann_args.get(2).cloned().unwrap_or(Expr::Integer(1));
      let ordinary = call(
        "TimeValue",
        vec![
          Expr::FunctionCall {
            name: "Annuity".to_string(),
            args: ann_args.clone(),
          },
          args[1].clone(),
          args[2].clone(),
        ],
      );
      let due = times(vec![
        pow(plus(vec![Expr::Integer(1), args[1].clone()]), q),
        ordinary,
      ]);
      let result = evaluate_expr_to_expr(&due)?;
      // Only commit when the inner annuity actually evaluated.
      if !expr_to_string(&result).contains("Annuity") {
        return Ok(result);
      }
      return Ok(unevaluated("TimeValue", args));
    }
    let s_scalar =
      matches!(s, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
        || matches!(s, Expr::FunctionCall { name, .. } if name == "Rational");
    let i_scalar =
      matches!(i, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
        || matches!(i, Expr::FunctionCall { name, .. } if name == "Rational");
    let t_scalar =
      matches!(t, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
        || matches!(t, Expr::FunctionCall { name, .. } if name == "Rational");
    // TimeValue[s, i, {date_later, date_earlier}] — date_later/date_earlier
    // are 3-element {y,m,d} lists. Convert to (date_later - date_earlier)
    // in years (using a simple 365.25-day proxy) and fall through to the
    // scalar formula.
    let date_diff_periods: Option<Expr> = if let Expr::List(dates) = t
      && dates.len() == 2
    {
      fn date_to_days(d: &Expr) -> Option<f64> {
        let Expr::List(parts) = d else {
          return None;
        };
        if parts.is_empty() || parts.len() > 6 {
          return None;
        }
        let to_f = |e: &Expr| -> Option<f64> {
          match e {
            Expr::Integer(n) => Some(*n as f64),
            Expr::Real(f) => Some(*f),
            _ => None,
          }
        };
        let y = to_f(&parts[0])?;
        let m = if parts.len() >= 2 {
          to_f(&parts[1])?
        } else {
          1.0
        };
        let dd = if parts.len() >= 3 {
          to_f(&parts[2])?
        } else {
          1.0
        };
        // Days from year 0 (rough; only the difference matters).
        Some(y * 365.25 + (m - 1.0) * 30.4375 + (dd - 1.0))
      }
      let d1 = date_to_days(&dates[0]);
      let d2 = date_to_days(&dates[1]);
      if let (Some(a), Some(b)) = (d1, d2) {
        Some(Expr::Real((a - b) / 365.25))
      } else {
        None
      }
    } else {
      None
    };
    let t_for_formula = date_diff_periods.as_ref().unwrap_or(t);
    // `s (1 + i)^t` needs none of its three parts to be a number: a
    // symbolic sum, rate or time all carry straight into the formula, so
    // `TimeValue[amount, rate, t]` is a function of `t` that can be
    // plotted or solved. Only the forms with a life of their own are held
    // back: an `Annuity`/`AnnuityDue` sum (its own blocks below) and a
    // date pair that did not convert to a period count.
    // The sums with a life of their own — an annuity's or a cashflow's
    // value is not the lump-sum formula — are handled by their own blocks.
    let s_is_special = matches!(
      s,
      Expr::FunctionCall { name, .. }
        if name == "Annuity" || name == "AnnuityDue" || name == "Cashflow"
    );
    let t_is_usable = !matches!(t_for_formula, Expr::List(_));
    // A list rate is a term structure — period-rate pairs or a yield
    // curve — with its own blocks further down, not something to raise to
    // the power of the term.
    let i_is_curve = matches!(i, Expr::List(_));
    let _ = (s_scalar, i_scalar);
    if !s_is_special && !i_is_curve && t_is_usable {
      let value = times(vec![
        s.clone(),
        pow(
          plus(vec![Expr::Integer(1), i.clone()]),
          t_for_formula.clone(),
        ),
      ]);
      return evaluate_expr_to_expr(&value);
    }

    // TimeValue[Annuity[{p, ip, fp}, tspan (, q)], i, t] — an annuity whose
    // first argument is a list carries, in addition to the level payment p,
    // an initial payment `ip` made at time 0 and a final payment `fp` made at
    // time tspan (a length-2 list omits `fp`). Its value at time t is
    //   V_t = (PV_annuity + ip + fp*(1+i)^-tspan) * (1+i)^t
    // where PV_annuity is the level-annuity present value using interval q
    // (q defaults to 1). Lists of length other than 2 or 3 stay unevaluated
    // (matching wolframscript). Handled before the scalar-payment blocks so
    // the list isn't threaded elementwise through the annuity formula.
    if let Expr::FunctionCall {
      name: ann_name,
      args: ann_args,
    } = s
      && ann_name == "Annuity"
      && (ann_args.len() == 2 || ann_args.len() == 3)
      && i_scalar
      && t_scalar
      && let Expr::List(pay) = &ann_args[0]
      && (pay.len() == 2 || pay.len() == 3)
    {
      let p = pay[0].clone();
      let ip = pay[1].clone();
      let fp = pay.get(2).cloned().unwrap_or(Expr::Integer(0));
      let tspan = ann_args[1].clone();
      let q = ann_args.get(2).cloned().unwrap_or(Expr::Integer(1));
      let one_plus_i = || plus(vec![Expr::Integer(1), i.clone()]);
      // (1+i)^-tspan
      let pow_neg_tspan = || pow(one_plus_i(), neg(tspan.clone()));
      // i_eff = (1+i)^q - 1
      let i_eff = plus(vec![pow(one_plus_i(), q), Expr::Integer(-1)]);
      // PV_annuity = p * (1 - (1+i)^-tspan) / i_eff
      let pv_annuity = times(vec![
        p,
        plus(vec![Expr::Integer(1), neg(pow_neg_tspan())]),
        pow(i_eff, Expr::Integer(-1)),
      ]);
      // fp * (1+i)^-tspan  (final payment discounted from time tspan)
      let fp_term = times(vec![fp, pow_neg_tspan()]);
      // PV_0 = PV_annuity + ip + fp_term
      let pv0 = plus(vec![pv_annuity, ip, fp_term]);
      // V_t = PV_0 * (1+i)^t
      let result = times(vec![pv0, pow(one_plus_i(), t.clone())]);
      return evaluate_expr_to_expr(&result);
    }

    // TimeValue[Annuity[pmt, n], i, t] — present value (t = 0) or general
    // time-shifted value of an n-period level annuity with payment pmt at
    // each period and interest rate i per period.
    //   PV  = pmt * (1 - (1+i)^-n) / i   (annuity-immediate)
    //   V_t = PV * (1+i)^t
    if let Expr::FunctionCall {
      name: ann_name,
      args: ann_args,
    } = s
      && ann_name == "Annuity"
      && ann_args.len() == 2
      && !matches!(&ann_args[0], Expr::List(_))
      && i_scalar
      && t_scalar
    {
      let pmt = ann_args[0].clone();
      let n = ann_args[1].clone();
      // (1 + i)^-n
      let pow_neg_n = pow(plus(vec![Expr::Integer(1), i.clone()]), neg(n));
      // 1 - (1+i)^-n
      let numer = plus(vec![Expr::Integer(1), neg(pow_neg_n)]);
      // PV = pmt * numer / i
      let pv = times(vec![pmt, numer, pow(i.clone(), Expr::Integer(-1))]);
      // V_t = PV * (1+i)^t
      let result = times(vec![
        pv,
        pow(plus(vec![Expr::Integer(1), i.clone()]), t.clone()),
      ]);
      return evaluate_expr_to_expr(&result);
    }

    // TimeValue[Annuity[pmt, tspan, q], i, t] — a level annuity with payment
    // pmt made at the end of every payment interval q over a total time span
    // tspan, valued with interest rate i per unit time. There are n = tspan/q
    // payments and the effective rate over one interval is i_eff = (1+i)^q - 1.
    // Because q*n = tspan, (1+i_eff)^-n = (1+i)^-tspan, so:
    //   PV  = pmt * (1 - (1+i)^-tspan) / ((1+i)^q - 1)   (annuity-immediate)
    //   V_t = PV * (1+i)^t
    // The 2-arg case is the q = 1 specialization of this formula.
    if let Expr::FunctionCall {
      name: ann_name,
      args: ann_args,
    } = s
      && ann_name == "Annuity"
      && ann_args.len() == 3
      && !matches!(&ann_args[0], Expr::List(_))
      && i_scalar
      && t_scalar
    {
      let pmt = ann_args[0].clone();
      let tspan = ann_args[1].clone();
      let q = ann_args[2].clone();
      let one_plus_i = || plus(vec![Expr::Integer(1), i.clone()]);
      // (1+i)^-tspan
      let pow_neg_tspan = pow(one_plus_i(), neg(tspan));
      // 1 - (1+i)^-tspan
      let numer = plus(vec![Expr::Integer(1), neg(pow_neg_tspan)]);
      // i_eff = (1+i)^q - 1
      let i_eff = plus(vec![pow(one_plus_i(), q), Expr::Integer(-1)]);
      // PV = pmt * numer / i_eff
      let pv = times(vec![pmt, numer, pow(i_eff, Expr::Integer(-1))]);
      // V_t = PV * (1+i)^t
      let result = times(vec![pv, pow(one_plus_i(), t.clone())]);
      return evaluate_expr_to_expr(&result);
    }

    // TimeValue[Cashflow[list], i, t].
    //   Cashflow[{c0, c1, ...}]          — amount c_k at time k, so the value
    //                                      is Sum[c_k * (1+i)^(t-k)].
    //   Cashflow[{{t0,c0}, {t1,c1}, ...}] — amount c_k at explicit time t_k,
    //                                      so the value is Sum[c_k * (1+i)^(t-t_k)].
    // A list whose elements are 2-element {time, amount} pairs must use the
    // explicit-time form; feeding a pair into the scalar formula would thread
    // it elementwise and return a list of values.
    if let Expr::FunctionCall {
      name: cf_name,
      args: cf_args,
    } = s
      && cf_name == "Cashflow"
      && cf_args.len() == 1
      && i_scalar
      && t_scalar
      && let Expr::List(flows) = &cf_args[0]
    {
      let is_pair = |e: &Expr| matches!(e, Expr::List(p) if p.len() == 2);
      let all_pairs = !flows.is_empty() && flows.iter().all(is_pair);
      let any_list = flows.iter().any(|e| matches!(e, Expr::List(_)));
      // Mixed or malformed sublist shapes are not valid cashflow specs; leave
      // the call unevaluated rather than producing a spurious list.
      if any_list && !all_pairs {
        return Ok(unevaluated("TimeValue", args));
      }
      let mut terms: Vec<Expr> = Vec::with_capacity(flows.len());
      for (k, c) in flows.iter().enumerate() {
        // time_k and amount_k depend on whether this is a {time, amount} pair.
        let (time_k, amount) = if all_pairs {
          match c {
            Expr::List(p) => (p[0].clone(), p[1].clone()),
            _ => unreachable!(),
          }
        } else {
          (Expr::Integer(k as i128), c.clone())
        };
        // exponent = t - time_k
        let exp = plus(vec![t.clone(), neg(time_k)]);
        terms.push(times(vec![
          amount,
          pow(plus(vec![Expr::Integer(1), i.clone()]), exp),
        ]));
      }
      let sum = plus(terms);
      return evaluate_expr_to_expr(&sum);
    }
    // TimeValue[s, {r1, r2, ..., rn}, t] with non-negative integer t and a
    // flat list of per-period rates: result = s * Prod_{k=1..t} (1 + r_k)
    // where r_k = rates[min(k, n) - 1] (the last rate is repeated when t > n).
    if s_scalar
      && let Expr::List(rates) = i
      && !rates.is_empty()
      && rates.iter().all(|r| {
        matches!(r, Expr::Integer(_) | Expr::Real(_))
          || matches!(r, Expr::FunctionCall { name, .. } if name == "Rational")
      })
      && let Expr::Integer(t_int) = t
      && *t_int >= 0
    {
      let t_usize = *t_int as usize;
      let n = rates.len();
      let mut factors: Vec<Expr> = Vec::with_capacity(t_usize + 1);
      factors.push(s.clone());
      for k in 1..=t_usize {
        let idx = (k - 1).min(n - 1);
        factors.push(plus(vec![Expr::Integer(1), rates[idx].clone()]));
      }
      let prod = times(factors);
      return evaluate_expr_to_expr(&prod);
    }

    // TimeValue[s, {{t_1, r_1}, {t_2, r_2}, ...}, t] — list of per-period
    // {time, rate} pairs. Each pair {t_k, r_k} says the rate r_k applies
    // for the period ending at time t_k. Going from t=0 backward to t<0:
    //   value(t) = s / Product[(1+r_k) for k where t_k > t]
    if s_scalar
      && let Expr::List(rates) = i
      && !rates.is_empty()
      && rates.iter().all(|r| {
        if let Expr::List(pair) = r
          && pair.len() == 2
        {
          let ok_t = matches!(&pair[0], Expr::Integer(_) | Expr::Real(_))
            || matches!(&pair[0], Expr::FunctionCall { name, .. } if name == "Rational");
          let ok_r = matches!(&pair[1], Expr::Integer(_) | Expr::Real(_))
            || matches!(&pair[1], Expr::FunctionCall { name, .. } if name == "Rational");
          ok_t && ok_r
        } else {
          false
        }
      })
      && let Some(t_f) = crate::functions::math_ast::try_eval_to_f64(t)
    {
      let mut factors: Vec<Expr> = vec![s.clone()];
      for r in rates {
        if let Expr::List(pair) = r {
          let tk =
            crate::functions::math_ast::try_eval_to_f64(&pair[0]).unwrap();
          // Apply this rate's discount factor for every pair whose
          // period boundary lies within [t, 0], i.e. tk >= t (with
          // the rate pair {tk, rk} representing the rate active for
          // the period ending at time tk).
          if tk >= t_f {
            factors.push(pow(
              plus(vec![Expr::Integer(1), pair[1].clone()]),
              Expr::Integer(-1),
            ));
          }
        }
      }
      let prod = times(factors);
      return evaluate_expr_to_expr(&prod);
    }

    // TimeValue[s, {t_1 -> r_1, ...}, {t_start, t_end}] — yield curve as
    // a rule list (r_k = spot rate at maturity t_k). Result =
    //   s * (1 + r(t_end - t_start))^-(t_end - t_start)
    // where r(maturity) is linearly interpolated between adjacent nodes.
    if s_scalar
      && let Expr::List(rules) = i
      && !rules.is_empty()
      && let Expr::List(span) = t
      && span.len() == 2
    {
      let mut nodes: Vec<(f64, f64)> = Vec::new();
      let mut ok = true;
      for r in rules {
        if let Expr::Rule {
          pattern,
          replacement,
        } = r
        {
          let tk = crate::functions::math_ast::try_eval_to_f64(pattern);
          let rk = crate::functions::math_ast::try_eval_to_f64(replacement);
          if let (Some(t_v), Some(r_v)) = (tk, rk) {
            nodes.push((t_v, r_v));
          } else {
            ok = false;
            break;
          }
        } else {
          ok = false;
          break;
        }
      }
      let t_start = crate::functions::math_ast::try_eval_to_f64(&span[0]);
      let t_end = crate::functions::math_ast::try_eval_to_f64(&span[1]);
      if ok && let (Some(t0), Some(t1)) = (t_start, t_end) {
        nodes.sort_by(|a, b| {
          a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
        });
        let maturity = t1 - t0;
        // Linearly interpolate the spot rate at `maturity` from the nodes.
        let rate = if let Some(exact) =
          nodes.iter().find(|n| (n.0 - maturity).abs() < 1e-12)
        {
          exact.1
        } else if maturity <= nodes[0].0 {
          nodes[0].1
        } else if maturity >= nodes.last().unwrap().0 {
          nodes.last().unwrap().1
        } else {
          let mut interp = nodes[0].1;
          for w in nodes.windows(2) {
            let (ta, ra) = w[0];
            let (tb, rb) = w[1];
            if maturity >= ta && maturity <= tb {
              let frac = (maturity - ta) / (tb - ta);
              interp = ra + frac * (rb - ra);
              break;
            }
          }
          interp
        };
        let value = times(vec![
          s.clone(),
          pow(
            plus(vec![Expr::Integer(1), Expr::Real(rate)]),
            Expr::Real(-maturity),
          ),
        ]);
        return evaluate_expr_to_expr(&value);
      }
    }
  }

  // CirclePoints[n] — n equally spaced points on the unit circle
  // AngleVector[theta] → {Cos[theta], Sin[theta]}
  // AngleVector[{r, theta}] → {r*Cos[theta], r*Sin[theta]}
  // AngleVector[{x, y}, theta] → {x + Cos[theta], y + Sin[theta]}
  // AngleVector[{x, y}, {r, theta}] → {x + r*Cos[theta], y + r*Sin[theta]}
  if name == "AngleVector" && (args.len() == 1 || args.len() == 2) {
    let (center, r, theta) = if args.len() == 1 {
      match &args[0] {
        Expr::List(items) if items.len() == 2 => {
          // AngleVector[{r, theta}]
          (None, Some(items[0].clone()), items[1].clone())
        }
        other => {
          // AngleVector[theta]
          (None, None, other.clone())
        }
      }
    } else {
      // args.len() == 2
      let center = match &args[0] {
        Expr::List(items) if items.len() == 2 => {
          Some((items[0].clone(), items[1].clone()))
        }
        _ => {
          return Ok(unevaluated(name, args));
        }
      };
      let (r, theta) = match &args[1] {
        Expr::List(items) if items.len() == 2 => {
          (Some(items[0].clone()), items[1].clone())
        }
        other => (None, other.clone()),
      };
      (center, r, theta)
    };

    let cos_expr = evaluate_expr_to_expr(&call1("Cos", theta.clone()))?;
    let sin_expr = evaluate_expr_to_expr(&call1("Sin", theta))?;

    // Apply radius if present
    let (x_comp, y_comp) = if let Some(r) = r {
      let rx = evaluate_expr_to_expr(&times2(r.clone(), cos_expr))?;
      let ry = evaluate_expr_to_expr(&times2(r, sin_expr))?;
      (rx, ry)
    } else {
      (cos_expr, sin_expr)
    };

    // Apply center offset if present
    let (final_x, final_y) = if let Some((cx, cy)) = center {
      let fx = evaluate_expr_to_expr(&plus2(cx, x_comp))?;
      let fy = evaluate_expr_to_expr(&plus2(cy, y_comp))?;
      (fx, fy)
    } else {
      (x_comp, y_comp)
    };

    return Ok(Expr::List(vec![final_x, final_y].into()));
  }

  // CirclePoints in its several forms:
  //   CirclePoints[n]                 — n points on the unit circle
  //   CirclePoints[r, n]              — radius r, default starting angle
  //   CirclePoints[{r, theta}, n]     — radius r, explicit starting angle
  //   CirclePoints[{cx, cy}, ..., n]  — the above translated to a center
  // SpherePoints[n]: n points spread over the unit sphere on the golden
  // spiral — z = -1 + (2k + 1)/(n + 2), longitude k times the golden
  // angle. For the n Wolfram places from a table of optimal arrangements
  // (2–12, 14, 16, …, 60) the call stays unevaluated.
  if name == "SpherePoints"
    && let [Expr::Integer(n)] = args
    && *n >= 1
    && *n <= 10_000_000
    && !matches!(
      *n,
      2..=12 | 14 | 16 | 18 | 20 | 22 | 24 | 30 | 32 | 40 | 55 | 60
    )
  {
    let n = *n;
    if n == 1 {
      return Ok(Expr::List(
        vec![Expr::List(
          vec![Expr::Real(1.0), Expr::Real(0.0), Expr::Real(0.0)].into(),
        )]
        .into(),
      ));
    }
    let golden = f64::midpoint(1.0, 5.0_f64.sqrt());
    let angle = 2.0 * std::f64::consts::PI * (1.0 - 1.0 / golden);
    let points: Vec<Expr> = (1..=n)
      .map(|k| {
        // The exact rational, rounded once.
        let z = (2 * k - n - 1) as f64 / (n + 2) as f64;
        let r = (1.0 - z * z).sqrt();
        let t = k as f64 * angle;
        Expr::List(
          vec![
            Expr::Real(r * t.cos()),
            Expr::Real(r * t.sin()),
            Expr::Real(z),
          ]
          .into(),
        )
      })
      .collect();
    return Ok(Expr::List(points.into()));
  }

  if name == "CirclePoints" && (1..=3).contains(&args.len()) {
    let unevaluated = || Ok(unevaluated("CirclePoints", args));
    // Wolfram spaces the points with `Range[Pi/n - Pi/2, 3 Pi/2 - Pi/n,
    // 2 Pi/n]`; a count past the machine integers is that Range's verdict:
    // `Range::range` (and the call stays) for an exact n, no points for a
    // machine real one.
    let huge = match args.last() {
      Some(Expr::Integer(n)) => *n >= 1 && i64::try_from(*n).is_err(),
      Some(Expr::BigInteger(n)) => n.sign() == num_bigint::Sign::Plus,
      Some(Expr::Real(r)) => *r >= i64::MAX as f64,
      _ => false,
    };
    if huge {
      let n = args.last().unwrap().clone();
      let pi = || id_expr("Pi");
      let range = evaluate_expr_to_expr(&call(
        "Range",
        vec![
          minus2(div2(pi(), n.clone()), div2(pi(), Expr::Integer(2))),
          minus2(
            div2(times2(Expr::Integer(3), pi()), Expr::Integer(2)),
            div2(pi(), n.clone()),
          ),
          div2(times2(Expr::Integer(2), pi()), n),
        ],
      ))?;
      return match range {
        Expr::List(_) => Ok(Expr::List(Vec::new().into())),
        _ => unevaluated(),
      };
    }
    // n is always the last argument: a positive number. A fractional n
    // still spaces the points 2 Pi/n apart, Floor[n] of them; a real n asks
    // for the machine-precision points.
    let (count, n_expr, numeric) = match args.last() {
      Some(Expr::Integer(0)) => return Ok(Expr::List(Vec::new().into())),
      Some(Expr::Integer(n)) if *n >= 1 => {
        crate::evaluator::reserve_memory(
          n.unsigned_abs() * 2 * std::mem::size_of::<Expr>() as u128,
        )?;
        (*n as usize, Expr::Integer(*n), false)
      }
      Some(Expr::Real(r)) if *r > 0.0 && r.is_finite() => {
        crate::evaluator::reserve_memory(
          (r.floor() * 2.0 * std::mem::size_of::<Expr>() as f64) as u128,
        )?;
        (r.floor() as usize, Expr::Real(*r), true)
      }
      Some(
        q @ Expr::FunctionCall {
          name: rational_head,
          args: qa,
        },
      ) if rational_head == "Rational"
        && qa.len() == 2
        && matches!((&qa[0], &qa[1]), (Expr::Integer(a), Expr::Integer(b)) if *a > 0 && *b > 0) =>
      {
        let (Expr::Integer(a), Expr::Integer(b)) = (&qa[0], &qa[1]) else {
          unreachable!()
        };
        ((a / b) as usize, q.clone(), false)
      }
      _ => return unevaluated(),
    };
    // Center (defaults to the origin) when the first arg is a coordinate pair
    // and there are 3 arguments total.
    let (center_x, center_y, radius_spec): (Expr, Expr, Option<&Expr>) =
      if args.len() == 3 {
        match &args[0] {
          Expr::List(c) if c.len() == 2 => {
            (c[0].clone(), c[1].clone(), Some(&args[1]))
          }
          _ => return unevaluated(),
        }
      } else {
        (Expr::Integer(0), Expr::Integer(0), args.first())
      };
    // Resolve radius and (optional explicit) starting angle.
    let (radius, theta): (Expr, Option<Expr>) = match radius_spec {
      // {r, theta}
      Some(Expr::List(rt)) if rt.len() == 2 => {
        (rt[0].clone(), Some(rt[1].clone()))
      }
      // scalar radius, default angle (only valid when given alongside n,
      // i.e. 2- or 3-arg forms)
      Some(r) if args.len() >= 2 && !matches!(r, Expr::List(_)) => {
        (r.clone(), None)
      }
      // bare CirclePoints[n]: unit radius, default angle
      _ if args.len() == 1 => (Expr::Integer(1), None),
      _ => return unevaluated(),
    };
    // Base angle theta0: explicit, or the default Pi/n - Pi/2 (summed in
    // this order, which fixes the last bit for a real n).
    let pi = || id_expr("Pi");
    let base = theta.unwrap_or_else(|| {
      minus2(div2(pi(), n_expr.clone()), div2(pi(), Expr::Integer(2)))
    });
    let base = evaluate_expr_to_expr(&base)?;
    let mut points = Vec::with_capacity(count);
    for k in 0..count {
      // angle_k = base + 2*k*Pi/n
      let angle = plus2(
        base.clone(),
        div2(times2(Expr::Integer(k as i128 * 2), pi()), n_expr.clone()),
      );
      // coordinate = center + radius * trig(angle)
      let coord = |trig: &str, c: &Expr| {
        plus2(
          c.clone(),
          times2(radius.clone(), call1(trig, angle.clone())),
        )
      };
      let x = evaluate_expr_to_expr(&coord("Cos", &center_x))?;
      let y = evaluate_expr_to_expr(&coord("Sin", &center_y))?;
      points.push(Expr::List(vec![x, y].into()));
    }
    let points = Expr::List(points.into());
    if numeric {
      return evaluate_expr_to_expr(&call1("N", points));
    }
    return Ok(points);
  }

  // Multicolumn[list, spec, opts] is the Grid it lays the items out in.
  if name == "Multicolumn"
    && !args.is_empty()
    && let Some(grid) = multicolumn_grid(args)
  {
    return Ok(grid);
  }

  // Key[k] is an operator form — return unevaluated (applied via CurriedCall)
  if name == "Key" {
    return Ok(unevaluated(name, args));
  }

  // Darker/Lighter fallback: return unevaluated if color couldn't be resolved
  if name == "Darker" || name == "Lighter" {
    return Ok(unevaluated(name, args));
  }

  // FunctionInterpolation[expr, {x, xmin, xmax}]
  if name == "FunctionInterpolation" && args.len() >= 2 {
    return Ok(function_interpolation_ast(args));
  }

  // PermutationProduct[Cycles[…], Cycles[…], …]
  // Compose permutations left-to-right (σ_1 applied first).
  if name == "PermutationProduct" {
    if args.len() == 1 {
      return Ok(args[0].clone());
    }
    if let Some(bad) = args.iter().find(|a| {
      let points = |c: &Expr| match c {
        Expr::List(points) => points.to_vec(),
        _ => Vec::new(),
      };
      let repeats = |cycles: &[Expr]| {
        let mut seen = std::collections::HashSet::new();
        !cycles
          .iter()
          .flat_map(points)
          .all(|p| seen.insert(expr_to_string(&p)))
      };
      matches!(a, Expr::FunctionCall { name, args }
        if name == "Cycles"
          && matches!(&args[..], [Expr::List(cycles)] if repeats(cycles)))
    }) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "PermutationProduct::perm: ",
        bad,
        " is not a valid permutation.",
      ));
      return Ok(unevaluated(name, args));
    }
    // Permutation-list arguments compose to a permutation list; Cycles
    // arguments compose to a Cycles object.
    if let Some(result) = compose_permutation_lists(args) {
      return Ok(result);
    }
    if let Some(result) = compose_cycles_args(args) {
      return Ok(result);
    }
    if let Some(bad) = args.iter().find(|a| {
      matches!(a, Expr::List(items)
        if items.iter().all(|i| matches!(i, Expr::Integer(_))))
        && compose_permutation_lists(std::slice::from_ref(a)).is_none()
    }) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "PermutationProduct::perm: ",
        bad,
        " is not a valid permutation.",
      ));
      return Ok(unevaluated(name, args));
    }
    if let Some(result) = simplify_symbolic_permutation_product(args) {
      return Ok(result);
    }
  }

  // Functions that return empty list
  if matches!(name, "SyntaxInformation" | "LaunchKernels") {
    return Ok(Expr::List(vec![].into()));
  }

  // FilePrint[path] — print the contents of a file
  if name == "FilePrint"
    && args.len() == 1
    && let Expr::String(path) = &args[0]
  {
    // A `"!command"` name prints the command's output rather than a file.
    #[cfg(not(target_arch = "wasm32"))]
    let read =
      match crate::evaluator::dispatch::io_functions::command_file_spec(path) {
        Some(command) => {
          crate::evaluator::dispatch::io_functions::run_command_capture(command)
            .ok_or(())
        }
        None => {
          std::fs::read_to_string(crate::vfs::resolve(path)).map_err(|_| ())
        }
      };
    #[cfg(target_arch = "wasm32")]
    let read =
      std::fs::read_to_string(crate::vfs::resolve(path)).map_err(|_| ());
    if let Ok(contents) = read {
      if !crate::is_quiet_print() {
        print!("{contents}");
      }
      crate::capture_stdout(contents.trim_end_matches('\n'));
      return Ok(null_expr());
    }
    crate::emit_message(&format!("General::noopen: Cannot open {path}."));
    return Ok(unevaluated("FilePrint", args));
  }

  // FileType[path] — return the type of a file/directory
  if name == "FileType"
    && args.len() == 1
    && let Expr::String(path) = &args[0]
  {
    let p = crate::vfs::resolve(path);
    let result = if !p.exists() {
      "None"
    } else if p.is_dir() {
      "Directory"
    } else if p.is_file() {
      "File"
    } else {
      "Special"
    };
    return Ok(id_expr(result));
  }

  // DirectoryQ[path] — check if path is a directory
  if name == "DirectoryQ" && args.len() == 1 {
    if let Expr::String(path) = &args[0] {
      let is_dir = crate::vfs::is_dir(path);
      return Ok(bool_expr(is_dir));
    }
    return Ok(bool_expr(false));
  }

  // FirstCase[x, y] returns Missing["NotFound"] when x is an atom
  if name == "FirstCase"
    && args.len() == 2
    && matches!(
      &args[0],
      Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
        | Expr::String(_)
        | Expr::Identifier(_)
    )
  {
    return Ok(call1("Missing", str_expr("NotFound")));
  }

  // Neural network layer/model functions return $Failed for invalid arguments
  if matches!(name, "TotalLayer" | "NetEncoder") {
    // TotalLayer takes no arguments but options.
    if name == "TotalLayer"
      && let n @ 1.. = args
        .iter()
        .filter(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
        .count()
    {
      let (tag, word) = if n == 1 {
        ("argr", "argument")
      } else {
        ("argrx", "arguments")
      };
      crate::emit_message(&format!(
        "TotalLayer::{tag}: TotalLayer called with {n} {word}; 0 arguments \
         are expected."
      ));
    }
    // An encoder is named by a string (or given as a list); anything else
    // is reported.
    if name == "NetEncoder"
      && !matches!(args.first(), Some(Expr::String(_) | Expr::List(_)))
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "NetEncoder::invargs: Invalid arguments given in ",
        &unevaluated(name, args),
        ".",
      ));
    }
    return Ok(fail_expr());
  }

  // Morphological operations: Opening, Closing, Erosion, Dilation —
  // require a kernel argument; emit Wolfram-style `argr` when missing.
  if matches!(name, "Opening" | "Closing" | "Erosion" | "Dilation")
    && args.len() == 1
  {
    crate::emit_message(&format!(
      "{name}::argr: {name} called with 1 argument; 2 arguments are expected."
    ));
    return Ok(unevaluated(name, args));
  }
  // Erosion / Dilation [array, r, Padding -> c]: the array is extended by
  // r cells of value c on every side before filtering, then cropped back.
  if matches!(name, "Erosion" | "Dilation")
    && args.len() == 3
    && matches!(&args[0], Expr::List(_))
    && let Expr::Integer(r) = &args[1]
    && *r >= 0
    && let Expr::Rule {
      pattern,
      replacement,
    } = &args[2]
    && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Padding")
    && matches!(replacement.as_ref(), Expr::Integer(_) | Expr::Real(_))
  {
    let padded = evaluate_function_call_ast(
      "ArrayPad",
      &[args[0].clone(), args[1].clone(), (**replacement).clone()],
    )?;
    if let Some(filtered) = morphological_op(name, &padded, &args[1]) {
      return evaluate_function_call_ast(
        "ArrayPad",
        &[filtered?, Expr::Integer(-*r)],
      );
    }
  }
  if matches!(name, "Opening" | "Closing" | "Erosion" | "Dilation")
    && args.len() == 2
  {
    // Erosion and Dilation of an array build their structuring element as
    // BoxMatrix[{r, …}], one r per array level, so a non-machine radius
    // fails there and leaves a kernel that cannot match the array.
    if matches!(name, "Erosion" | "Dilation")
      && let Expr::List(_) = &args[0]
      && (matches!(&args[1], Expr::Integer(r) if i64::try_from(*r).is_err())
        || matches!(&args[1], Expr::BigInteger(_)))
    {
      let depth =
        match crate::functions::list_helpers_ast::array_depth_ast(&args[0])? {
          Expr::Integer(d) => d.max(1) as usize,
          _ => 1,
        };
      let radii = Expr::List(vec![args[1].clone(); depth].into());
      if crate::evaluator::dispatch::linear_algebra_functions::check_kernel_size(
        "BoxMatrix",
        std::slice::from_ref(&radii),
        &radii,
      )
      .is_some()
      {
        crate::emit_message(&format!(
          "{name}::knlinv: The dimensions of the input and the kernel do not \
           match."
        ));
        return Ok(unevaluated(name, args));
      }
    }
    if let Some(result) = morphological_op(name, &args[0], &args[1]) {
      return result.map(|r| with_exact_values_of(&args[0], r));
    }
    // First arg isn't a list or image — match wolframscript's arg1 warning.
    if !matches!(&args[0], Expr::List(_) | Expr::Image { .. }) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::arg1: The first argument "),
        &args[0],
        " should be a rectangular array, image or video.",
      ));
      return Ok(unevaluated(name, args));
    }
  }

  // Formatting wrappers and symbolic heads that stay unevaluated
  if matches!(
    name,
    "DecimalForm"
      | "Proportional"
      | "NetGraph"
      | "AccountingForm"
      | "Before"
      | "ComplexityFunction"
      | "CompilationOptions"
      | "AbsoluteDashing"
      | "DataReversed"
      | "AxesEdge"
      | "TaggingRules"
      | "Rationals"
      | "File"
      | "DelaunayMesh"
      | "SystemsModelDelay"
      | "BoxData"
      | "TextData"
      // Notebook file structure: `Get` on a `.nb` file evaluates these and
      // they stay as written, like `Cell` and the other boxes.
      | "Notebook"
      | "CellGroupData"
      | "StyleData"
      | "ButtonBox"
      | "AdjustmentBox"
      | "DynamicModuleBox"
      | "FormBox"
      | "ComplexRegionPlot"
      | "LongRightArrow"
      | "GeoGridPosition"
      | "OpenerView"
      | "Ellipsoid"
      | "MaxStepSize"
      | "RadioButtonBar"
      | "StepMonitor"
      | "Thumbnail"
      | "TransformedRegion"
      | "HypoexponentialDistribution"
      | "FormulaLookup"
      | "HalfLine"
      | "LocatorAutoCreate"
      | "LegendFunction"
      | "RasterSize"
      | "TransformedField"
      | "GeoProjection"
      | "SoundVolume"
      | "GradientFilter"
      | "LaplacianFilter"
      | "RegionNearest"
      | "TildeTilde"
      | "NotebookClose"
      | "Failure"
      | "Success"
      | "Annuity"
      | "AnnuityDue"
      | "Cashflow"
      | "LineIndent"
      | "LayeredGraphPlot"
      | "WordCharacter"
      | "ReflectionTransform"
      | "ParameterMixtureDistribution"
      | "FindDistributionParameters"
      | "FindPath"
      | "FindPeaks"
      | "NProbability"
      | "Weights"
      | "WhitespaceCharacter"
      | "VerticalSlider"
      | "CycleGraph"
      | "OverDot"
      | "MaxPlotPoints"
      | "AnimationRepetitions"
      | "ARMAProcess"
      | "UndoTrackedVariables"
      | "VectorColorFunction"
      | "NotebookGet"
      | "Visible"
      | "TruncatedDistribution"
      | "CoefficientRules"
      | "PowersRepresentations"
      | "BarnesG"
      | "SequenceCases"
      | "EndOfLine"
      | "RowLines"
      | "DeleteContents"
      | "ColumnSpacings"
      | "CriterionFunction"
      | "IntervalMarkers"
      | "AnyOrder"
      | "IntervalMarkersStyle"
      | "HatchFilling"
      | "IncludeConstantBasis"
      | "HeaderLines"
      | "SelfLoopStyle"
      | "ScaleDivisions"
      | "ColumnAlignments"
      | "ExtentElementFunction"
      | "Subset"
      | "TargetUnits"
      | "RowSpacings"
      | "PassEventsUp"
      | "NormalsFunction"
      | "StartOfLine"
      | "LeftArrow"
      | "DotEqual"
      | "NumberMarks"
      | "MixedRadix"
      | "MixedRadixQuantity"
      | "XMLObject"
      | "UnderoverscriptBox"
      | "ForwardBackward"
  ) {
    return Ok(unevaluated(name, args));
  }

  // ClearSystemCache[] - no-op, returns Null
  if name == "ClearSystemCache" {
    return Ok(null_expr());
  }

  // XML`Parser`XMLGetString[xml] — minimal stub: return an expression
  // whose head is `XMLObject["Document"]`, so `Head[XML`Parser`XMLGetString[…]]`
  // matches the documented `XMLObject["Document"]`. The inner XML is
  // wrapped opaquely; full XML parsing is out of scope here. Well-
  // formedness is validated (balanced tags, no trailing content): if
  // the input is malformed, return `$Failed` to match wolframscript.
  if name == "XML`Parser`XMLGetString" && args.len() == 1 {
    if let Expr::String(s) = &args[0]
      && !is_well_formed_xml(s)
    {
      return Ok(fail_expr());
    }
    return Ok(Expr::CurriedCall {
      func: Box::new(call1("XMLObject", str_expr("Document"))),
      args: vec![Expr::List(vec![].into()), args[0].clone()],
    });
  }

  // Play[f, {t, tmin, tmax}, opts…] builds a sound object whose amplitude is
  // given by the function f of the time variable t (in seconds) over
  // [tmin, tmax]. wolframscript compiles f into a SampledSoundFunction; Woxi
  // cannot sample audio, so it wraps the inert Play expression in a Sound
  // object. That makes the result render as -Sound- and report Head -> Sound,
  // matching the REPL. The wrapped argument keeps the head `Play` (already
  // evaluated, so it stays inert inside Sound), which avoids re-dispatching
  // into an endless loop. Trailing options (`SampleRate -> r`, `PlayRange`, …)
  // ride along inside the wrapped call so the synthesis honors them.
  if let ("Play", [_, range, ..]) = (name, args)
    && !crate::syntax::is_rule_expr(range)
  {
    let range = match range {
      Expr::List(items) if items.len() > 1 => {
        let mut items = items.to_vec();
        for item in &mut items[1..] {
          *item = crate::evaluator::evaluate_expr_to_expr(item)?;
        }
        Expr::List(items.into())
      }
      other => other.clone(),
    };
    let bad_limit = match &range {
      Expr::List(items) if items.len() == 3 => items[1..]
        .iter()
        .find(|e| crate::functions::math_ast::try_eval_to_f64(e).is_none()),
      _ => {
        crate::emit_message(&crate::syntax::format_message_slots(
          "Play::pllim: Range specification {} is not of the form {x, xmin, \
           xmax}.",
          &[&range],
        ));
        return Ok(unevaluated(name, args));
      }
    };
    if let Some(bad) = bad_limit {
      crate::emit_message(&crate::syntax::format_message_slots(
        "Play::plln: Limiting value {} in {} is not a machine-sized real \
         number.",
        &[bad, &range],
      ));
      return Ok(unevaluated(name, args));
    }
  }
  if name == "Play"
    && let Some(Expr::List(range)) = args.get(1)
    && let Some(variable) = range.first()
    && range.len() == 3
    && crate::functions::predicate_ast::is_numeric_q(variable)
  {
    crate::emit_message(
      &crate::functions::list_helpers_ast::iterator_variable_message(
        name, variable,
      ),
    );
    return Ok(unevaluated(name, args));
  }
  if name == "Play"
    && args.len() >= 2
    && matches!(&args[1], Expr::List(items) if items.len() == 3)
  {
    // Everything past the iterator has to be an option — a rule or a list of
    // rules. A bare value there is reported as `nonopt` and leaves the call
    // unevaluated, like wolframscript.
    let is_option = |a: &Expr| match a {
      Expr::List(items) => items.iter().all(crate::syntax::is_rule_expr),
      other => crate::syntax::is_rule_expr(other),
    };
    if let Some(bad) = args[2..].iter().find(|a| !is_option(a)) {
      let unevaluated_call = unevaluated("Play", args);
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "Play::nonopt: Options expected (instead of ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(bad),
        crate::syntax::MessagePiece::Text(
          ") beyond position 2 in ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&unevaluated_call),
        crate::syntax::MessagePiece::Text(
          ". An option must be a rule or a list of rules.".to_string(),
        ),
      ]));
      return Ok(unevaluated_call);
    }
    let rate = args[2..].iter().rev().find_map(|option| {
      crate::functions::expr_form::rule_parts(option)
        .filter(
          |(key, _, _)| matches!(key, Expr::Identifier(s) if s == "SampleRate"),
        )
        .map(|(_, value, _)| value.clone())
    });
    if let Some(rate) = rate {
      let rate = crate::evaluator::evaluate_expr_to_expr(&rate)?;
      let valid = matches!(&rate, Expr::Integer(n) if *n > 0)
        || matches!(&rate, Expr::Identifier(s) if s == "Automatic")
        || matches!(&rate, Expr::FunctionCall { name, .. }
          if name == "Quantity")
        || matches!(&rate, Expr::Real(r) if *r > 0.0);
      if !valid {
        for _ in 0..3 {
          crate::emit_message(&crate::syntax::format_message_slots(
            "Play::srate: The sample rate should be a positive machine-sized \
             integer number or a Quantity representing frequency instead of \
             {}.",
            &[&rate],
          ));
        }
        return Ok(unevaluated("Play", args));
      }
    }
    // Play holds its arguments; the sound samples their values.
    let evaluated = args
      .iter()
      .map(crate::evaluator::evaluate_expr_to_expr)
      .collect::<Result<Vec<_>, _>>()?;
    return Ok(call("Sound", vec![unevaluated("Play", &evaluated)]));
  }

  // ListPlay[{a1, a2, …}, opts…] plays a list of amplitude levels as a sound.
  // wolframscript normalizes the amplitudes into [-1, 1] and wraps them in a
  // Sound[SampledSoundList[…]] object (sampled at 8000 Hz by default). Building
  // that same object makes the result render as -Sound-, report Head -> Sound,
  // and — in the visual hosts — play the normalized waveform.
  if name == "ListPlay"
    && !args.is_empty()
    && let Some(sound) = crate::functions::sound::list_play(args)
  {
    return Ok(sound);
  }

  // Audio`Waveform[shape, f, t, opts…] synthesizes a periodic waveform as an
  // Audio object (the sound player of the "Sounds of Waveforms" demo).
  if name == "Audio`Waveform"
    && let Some(audio) = crate::functions::sound::audio_waveform(args)
  {
    return Ok(audio);
  }

  // Check if the function is a known but unimplemented Wolfram Language function.
  // Some symbolic CAS objects (Root, RootSum, …) intentionally stay
  // unevaluated as their canonical form, so flagging them as
  // "unimplemented" is a false positive. Exclude that small set. Image3D
  // is similar: ImageQ classifies it without full Image3D support.
  if is_known_wolfram_function(name)
    && !matches!(
      name,
      "Root"
        | "RootSum"
        | "RootApproximant"
        | "Image3D"
        // ColorProfileData[icc, space, pcs] is an inert ICC profile, the
        // value of an image's ColorSpace option.
        | "ColorProfileData"
        | "CenteredInterval"
        | "BernoulliGraphDistribution"
        // TemplateObject/TemplateSlot/TemplateExpression are symbolic template
        // objects produced by StringTemplate/FileTemplate/XMLTemplate. They stay
        // unevaluated as their canonical form (consumed by TemplateApply), so
        // they are not "unimplemented".
        | "TemplateObject"
        | "TemplateSlot"
        | "TemplateExpression"
        // SymmetricGroup[n] is a symbolic group object whose canonical form
        // stays unevaluated (matching wolframscript). It is consumed by
        // GroupOrder/GroupGenerators/etc., so it is not "unimplemented".
        | "SymmetricGroup"
        // DihedralGroup[n] is likewise a symbolic group object consumed by
        // GroupOrder/GroupGenerators/GroupElements.
        | "DihedralGroup"
        // CyclicGroup[n] is likewise a symbolic group object consumed by
        // GroupOrder/GroupGenerators/GroupElements.
        | "CyclicGroup"
        // URL["…"] is a symbolic URL wrapper whose canonical form stays
        // unevaluated (matching wolframscript). It is consumed by
        // HTTPRequest/URLBuild-style functions, so it is not "unimplemented".
        | "URL"
        // HTTPResponse[body, meta, …] is the symbolic response object
        // produced by URLRead; it stays unevaluated as its canonical form,
        // so it is not "unimplemented".
        | "HTTPResponse"
        // KeyValuePattern[…] is a symbolic pattern object whose canonical form
        // stays unevaluated (matching wolframscript). It is consumed by the
        // pattern matcher (MatchQ/Cases/Replace/…), so it is not "unimplemented".
        | "KeyValuePattern"
        // Simplex/Annulus/Parallelepiped are symbolic geometric region
        // objects whose canonical form stays unevaluated (matching
        // wolframscript). They are consumed by region functions
        // (RegionDimension/RegionMeasure/…), so they are not "unimplemented".
        | "Simplex"
        | "Annulus"
        | "Parallelepiped"
        // Torus/FilledTorus/Parallelogram/HalfPlane/InfinitePlane are likewise
        // symbolic geometric regions consumed by the region functions.
        | "Torus"
        | "FilledTorus"
        | "Parallelogram"
        | "HalfPlane"
        | "InfinitePlane"
        // JoinedCurve/BSplineSurface/Raster3D/AxisObject are graphics
        // primitives: they stay unevaluated as their canonical form and are
        // consumed by the Graphics/Graphics3D renderers.
        | "JoinedCurve"
        | "BSplineSurface"
        | "Raster3D"
        | "AxisObject"
        // OperatorApplied[f, …] is a symbolic operator object that stays
        // unevaluated until applied to arguments via the curried form
        // OperatorApplied[f][x][y] (handled in parse_curry_form), so it is
        // not "unimplemented".
        | "OperatorApplied"
        // CurryApplied[f, n] is likewise a symbolic operator object applied
        // as CurryApplied[f, n][x1]…[xn] (handled in parse_curry_form).
        | "CurryApplied"
        // NearestTo[x, …] is the operator form of Nearest: it stays
        // unevaluated until applied as NearestTo[x][data] (handled in the
        // curried-call machinery), so it is not "unimplemented".
        | "NearestTo"
        // BooleanFunction[n, k] is a symbolic boolean-function object that
        // stays unevaluated until applied as BooleanFunction[n, k][b1, …, bk]
        // (handled in apply_curried_call), so it is not "unimplemented".
        | "BooleanFunction"
        // Notation/display wrapper heads stay unevaluated as their canonical
        // form in wolframscript (like Subscript/Superscript/Framed already do):
        // they describe how something is laid out, not a value to compute, so
        // flagging them as "unimplemented" is a false positive.
        | "Overscript"
        | "Underscript"
        | "Underoverscript"
        | "Underlined"
        | "Highlighted"
        | "Mouseover"
        | "Magnify"
        | "Shallow"
        // Magnification[s] is a size specification (`ImageSize ->
        // Magnification[1]` in a stored image's GraphicsBox); it stays
        // unevaluated in wolframscript.
        | "Magnification"
        // Geographic primitives consumed by GeoGraphics (rendered there);
        // they stay symbolic on their own, matching wolframscript, so they
        // are not "unimplemented".
        | "GeoMarker"
        | "GeoPath"
        | "GeoPolygon"
        | "GeoCircle"
        | "GeoDisk"
        // Ket/Bra are Dirac bra-ket notation objects; they stay symbolic until
        // consumed by the quantum framework, so they are not "unimplemented".
        | "Ket"
        | "Bra"
        // SwatchLegend[colors, labels, …] is a symbolic legend description
        // consumed by Legended (e.g. produced by PeriodicTablePlot["Phase"]);
        // it stays unevaluated as its canonical form, so it is not
        // "unimplemented".
        | "SwatchLegend"
        // Audio[data, …] is a symbolic audio object constructor. It stays
        // unevaluated as its canonical form and is consumed by AudioPlot,
        // so it is not "unimplemented". ShortTimeFourierData[…] is the
        // canonical data object produced by ShortTimeFourier.
        | "Audio"
        | "ShortTimeFourierData"
        // Wavelet family heads are symbolic constructor objects consumed by
        // the wavelet transforms, WaveletFilterCoefficients, and
        // WaveletPhi/WaveletPsi; the data objects and LiftingFilterData are
        // canonical forms produced by those functions.
        | "HaarWavelet"
        | "DaubechiesWavelet"
        | "SymletWavelet"
        | "CoifletWavelet"
        | "BattleLemarieWavelet"
        | "BiorthogonalSplineWavelet"
        | "ReverseBiorthogonalSplineWavelet"
        | "CDFWavelet"
        | "MeyerWavelet"
        | "ShannonWavelet"
        | "MexicanHatWavelet"
        | "GaborWavelet"
        | "DGaussianWavelet"
        | "MorletWavelet"
        | "PaulWavelet"
        | "DiscreteWaveletData"
        | "ContinuousWaveletData"
        | "LiftingFilterData"
        // Quiz/assessment objects. AssessmentFunction[spec] and
        // QuestionObject[q, assess] are symbolic constructor objects that stay
        // unevaluated until applied to a candidate answer (handled in
        // apply_curried_call), and AssessmentResultObject[<|…|>] is the graded
        // result they produce, so none of these are "unimplemented".
        | "AssessmentFunction"
        | "QuestionObject"
        | "AssessmentResultObject"
        // FittedModel[<|…|>] (from LinearModelFit/NonlinearModelFit) is a
        // symbolic constructor object that stays unevaluated until queried
        // for a property or applied at a point (handled by
        // `evaluate_fitted_model` in `function_application.rs`), so it is
        // not "unimplemented" — same pattern as AssessmentFunction above.
        | "FittedModel"
        // SurvivalModel[<|…|>] (from SurvivalModelFit) and its EventData
        // input are likewise inert objects, queried through
        // `apply_survival_model`.
        | "SurvivalModel"
        | "EventData"
        // More notation/display wrapper heads. Like Subscript/Framed, these
        // describe layout rather than a value to compute, so wolframscript
        // leaves them unevaluated as their canonical form.
        | "Subsuperscript"
        | "Tooltip"
        | "Interpretation"
        | "Invisible"
        | "MouseAppearance"
        | "Editable"
        | "Selectable"
        // Interactive control / view wrapper heads. In script mode (the
        // wolframscript -code reference) these stay unevaluated rather than
        // producing an interactive object, so they are not "unimplemented".
        | "Button"
        | "ActionMenu"
        | "Deploy"
        | "Deployed"
        | "ExpressionCell"
        | "Dynamic"
        | "DynamicWrapper"
        | "Setter"
        | "Slider"
        | "Toggler"
        | "Manipulator"
        | "ColorSlider"
        | "Opener"
        | "TabView"
        | "MenuView"
        | "SlideView"
        | "FlipView"
        // Further interactive control / animation / view heads from the
        // InteractiveManipulation guide. Like Slider/Toggler above, these
        // stay unevaluated as their canonical form in wolframscript's script
        // mode (they produce an interactive object only inside a notebook),
        // so flagging them as "unimplemented" is a false positive.
        | "Animate"
        | "Animator"
        | "ListAnimate"
        | "Trigger"
        | "SetterBar"
        | "ButtonBar"
        | "CheckboxBar"
        | "TogglerBar"
        | "RadioButton"
        | "ProgressIndicator"
        | "ClickPane"
        | "LocatorPane"
        | "PaneSelector"
        | "PopupView"
        | "ColorSetter"
        | "IntervalSlider"
        | "Slider2D"
        // Structured-array display wrappers produced by LUDecomposition (and
        // the other structured-matrix functions). Like the notation wrappers
        // above, these are canonical inert forms wrapping a
        // `StructuredArray`StructuredData[…]` object rather than a value to
        // compute, so flagging them as "unimplemented" is a false positive.
        | "LowerTriangularMatrix"
        | "UpperTriangularMatrix"
        | "PermutationMatrix"
        | "VandermondeMatrix"
        | "CauchyMatrix"
        | "BlockDiagonalMatrix"
        // Inert region forms produced by the region set operations: the
        // empty region and the Boolean combination they fall back to. A
        // ParametricRegion likewise stays as written (RandomPoint samples it).
        | "EmptyRegion"
        | "BooleanRegion"
        | "ParametricRegion"
        // Template elements: inert markers that TemplateApply expands, so
        // seeing them unevaluated is not a missing implementation.
        | "TemplateIf"
        | "TemplateSequence"
        // Inert typeset bars: `\[LeftBracketingBar]x\[RightBracketingBar]`
        // in input boxes parses to these and they stay unevaluated.
        | "BracketingBar"
        | "DoubleBracketingBar"
        // Array domains (`Element[v, Vectors[3, Reals]]`): inert symbolic
        // domain specifications, like `Reals` itself.
        | "Vectors"
        | "Matrices"
        // A sound primitive: inert data that `Sound` plays.
        | "SampledSoundList"
        | "SampledSoundFunction"
        // A kernel density estimate: PDF, CDF, Mean and Variance read it.
        | "SmoothKernelDistribution"
        // wolframscript's stored NearestFunction object: applying it runs
        // the `Nearest[…]` it records.
        | "NearestFunction"
        // Trained classifiers and their test-set measurements: applying
        // them classifies an example or reads a measure (see
        // `functions::classify`).
        | "ClassifierFunction"
        | "ClassifierMeasurementsObject"
        // The container Empirical-, Histogram- and KernelMixtureDistribution
        // evaluate to, read by PDF, CDF, Quantile and the moments.
        | "DataDistribution"
        // An element of a number field, c0 + c1 θ + …; N, RootReduce and
        // ToRadicals read it.
        | "AlgebraicNumber"
        // A biological sequence object: the String* family reads it.
        | "BioSequence"
        // A display wrapper for quantities; wolframscript's script mode
        // prints it as written (`QuantityForm[Quantity[3, Meters], …]`).
        | "QuantityForm"
        // A typesetting wrapper that only its box forms read (it stays as
        // written in script mode: `PolynomialForm[1 + 3*x + x^2]`).
        | "PolynomialForm"
        // A geographic styling directive: like `RGBColor` it stays as
        // written and only a renderer reads it (e.g. the `GeoBackground`
        // recorded in a saved GeoGraphics' options).
        | "GeoStyling"
        // An amount of an entity (`EntityInstance[entity, Quantity[…]]`):
        // inert data that EntityValue reads.
        | "EntityInstance"
        // What ConstantArray gives for symbolic dimensions.
        | "SymbolicOnesArray"
        | "SymbolicZerosArray"
    )
  {
    let args_str = args
      .iter()
      .map(expr_to_string)
      .collect::<Vec<_>>()
      .join(", ");
    let call_str = format!("{name}[{args_str}]");
    crate::capture_unimplemented_call(&call_str);
  }

  Ok(unknown_call(name, args))
}

/// An unknown function: the call stays as written. When this is the call
/// `evaluate_function_call_owned` made, it builds the result from the
/// arguments it owns; the placeholder returned here is discarded.
fn unknown_call(name: &str, args: &[Expr]) -> Expr {
  let key = (
    args.as_ptr() as usize,
    args.len(),
    name.as_ptr() as usize,
    crate::RECURSION_DEPTH.with(std::cell::Cell::get),
  );
  if !args.is_empty() && OWNED_FALLTHROUGH.with(std::cell::Cell::get) == key {
    OWNED_FALLTHROUGH_HIT.with(|c| c.set(true));
    return Expr::Integer(0);
  }
  unevaluated(name, args)
}

/// Extract RGB components from a color expression as (numerator, denominator) pairs.
/// Returns None if the expression is not a recognized color.
/// Lightweight XML well-formedness check used by `XML`Parser`XMLGetString`.
/// Accepts a single root element with balanced nested tags. Rejects
/// inputs with text outside the root element (such as trailing junk
/// after the closing tag), unbalanced tags, or empty content. Comments,
/// CDATA sections, processing instructions, and XML declarations are
/// recognized only at the document level. Not a conformant XML parser —
/// just enough to flag the obviously broken cases that should yield
/// `$Failed` to match wolframscript.
fn is_well_formed_xml(input: &str) -> bool {
  let bytes = input.as_bytes();
  let mut i = 0;
  let n = bytes.len();

  fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
      i += 1;
    }
    i
  }
  // Skip prolog: whitespace, XML declaration, processing instructions,
  // comments. Returns the new index, or None on malformed prolog.
  fn skip_prolog(b: &[u8], mut i: usize) -> Option<usize> {
    loop {
      i = skip_ws(b, i);
      if i >= b.len() || b[i] != b'<' {
        return Some(i);
      }
      // <?...?> declaration or PI
      if i + 1 < b.len() && b[i + 1] == b'?' {
        let end = b
          .windows(2)
          .enumerate()
          .skip(i + 2)
          .find(|(_, w)| w == b"?>");
        i = match end {
          Some((pos, _)) => pos + 2,
          None => return None,
        };
        continue;
      }
      // <!-- ... --> comment
      if b[i..].starts_with(b"<!--") {
        let end = b
          .windows(3)
          .enumerate()
          .skip(i + 4)
          .find(|(_, w)| w == b"-->");
        i = match end {
          Some((pos, _)) => pos + 3,
          None => return None,
        };
        continue;
      }
      // <!DOCTYPE...> — skip until matching '>'
      if b[i..].starts_with(b"<!") {
        let mut depth = 1;
        let mut j = i + 2;
        while j < b.len() && depth > 0 {
          match b[j] {
            b'<' => depth += 1,
            b'>' => depth -= 1,
            _ => {}
          }
          j += 1;
        }
        if depth != 0 {
          return None;
        }
        i = j;
        continue;
      }
      return Some(i);
    }
  }

  i = match skip_prolog(bytes, i) {
    Some(j) => j,
    None => return false,
  };
  if i >= n || bytes[i] != b'<' {
    return false;
  }

  // Parse a tag starting at `i` (which points to `<`). Returns
  // (end_index_after_>, kind) where kind is Open/Close/SelfClose/Other.
  // Open/Close also return the tag name.
  #[derive(PartialEq)]
  enum TagKind<'a> {
    Open(&'a [u8]),
    Close(&'a [u8]),
    SelfClose,
    Skip, // comment / PI / CDATA — no impact on tag stack
  }
  fn parse_tag(b: &[u8], i: usize) -> Option<(usize, TagKind<'_>)> {
    if i >= b.len() || b[i] != b'<' {
      return None;
    }
    // Comments
    if b[i..].starts_with(b"<!--") {
      let end = b
        .windows(3)
        .enumerate()
        .skip(i + 4)
        .find(|(_, w)| w == b"-->");
      return end.map(|(pos, _)| (pos + 3, TagKind::Skip));
    }
    // CDATA
    if b[i..].starts_with(b"<![CDATA[") {
      let end = b
        .windows(3)
        .enumerate()
        .skip(i + 9)
        .find(|(_, w)| w == b"]]>");
      return end.map(|(pos, _)| (pos + 3, TagKind::Skip));
    }
    // PI: <? ... ?>
    if i + 1 < b.len() && b[i + 1] == b'?' {
      let end = b
        .windows(2)
        .enumerate()
        .skip(i + 2)
        .find(|(_, w)| w == b"?>");
      return end.map(|(pos, _)| (pos + 2, TagKind::Skip));
    }
    // Closing tag </name>
    if i + 1 < b.len() && b[i + 1] == b'/' {
      let name_start = i + 2;
      let mut j = name_start;
      while j < b.len()
        && (b[j].is_ascii_alphanumeric()
          || b[j] == b'_'
          || b[j] == b':'
          || b[j] == b'-'
          || b[j] == b'.')
      {
        j += 1;
      }
      let name = &b[name_start..j];
      if name.is_empty() {
        return None;
      }
      // Skip whitespace then expect '>'
      let k = skip_ws(b, j);
      if k >= b.len() || b[k] != b'>' {
        return None;
      }
      return Some((k + 1, TagKind::Close(name)));
    }
    // Opening or self-closing tag: <name attrs...> or <name attrs.../>
    let name_start = i + 1;
    let mut j = name_start;
    while j < b.len()
      && (b[j].is_ascii_alphanumeric()
        || b[j] == b'_'
        || b[j] == b':'
        || b[j] == b'-'
        || b[j] == b'.')
    {
      j += 1;
    }
    let name = &b[name_start..j];
    if name.is_empty() {
      return None;
    }
    // Scan to '>' or '/>'. Track string quoting to skip '>' inside attribute values.
    let mut quote: Option<u8> = None;
    while j < b.len() {
      let c = b[j];
      match (quote, c) {
        (Some(q), x) if x == q => quote = None,
        (None, b'"' | b'\'') => quote = Some(c),
        (None, b'/') if j + 1 < b.len() && b[j + 1] == b'>' => {
          return Some((j + 2, TagKind::SelfClose));
        }
        (None, b'>') => {
          return Some((j + 1, TagKind::Open(name)));
        }
        _ => {}
      }
      j += 1;
    }
    None
  }

  // Read the root element (and everything inside it).
  let mut stack: Vec<&[u8]> = Vec::new();
  let Some((mut next, kind)) = parse_tag(bytes, i) else {
    return false;
  };
  match kind {
    TagKind::Open(name) => stack.push(name),
    TagKind::SelfClose => {
      // Single self-closing root tag is well-formed; jump past trailing
      // prolog-like content.
      i = next;
      return matches!(skip_prolog(bytes, i), Some(j) if j >= n);
    }
    _ => return false,
  }
  i = next;

  while !stack.is_empty() {
    if i >= n {
      return false; // unclosed tag
    }
    if bytes[i] != b'<' {
      // Text content — fine; advance to next '<'
      while i < n && bytes[i] != b'<' {
        i += 1;
      }
      continue;
    }
    let Some((j, k)) = parse_tag(bytes, i) else {
      return false;
    };
    match k {
      TagKind::Open(name) => {
        stack.push(name);
      }
      TagKind::Close(name) => {
        let top = match stack.last() {
          Some(t) => *t,
          None => return false,
        };
        if top != name {
          return false;
        }
        stack.pop();
      }
      TagKind::SelfClose | TagKind::Skip => {}
    }
    i = j;
    next = j;
    let _ = next;
  }

  // After the root element closes, only prolog-like trailing content
  // (whitespace, comments, PIs) is allowed.
  match skip_prolog(bytes, i) {
    Some(j) => j >= n,
    None => false,
  }
}

/// Build a petgraph UnGraph from Wolfram Graph vertices and edges.
/// Delegates to graph module.
/// The edges as `(i, j, directed)` vertex positions, skipping any whose
/// ends are not listed.
fn indexed_edges(
  vertices: &[Expr],
  edges: &[Expr],
) -> Vec<(usize, usize, bool)> {
  let idx: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (expr_to_string(v), i))
    .collect();
  edges
    .iter()
    .filter_map(|e| {
      let (u, v, directed) = crate::functions::graph::edge_endpoints(e)?;
      Some((
        *idx.get(&expr_to_string(&u))?,
        *idx.get(&expr_to_string(&v))?,
        directed,
      ))
    })
    .collect()
}

fn build_undirected_graph(
  vertices: &[Expr],
  edges: &[Expr],
) -> (
  petgraph::graph::UnGraph<usize, ()>,
  std::collections::HashMap<String, petgraph::graph::NodeIndex>,
) {
  crate::functions::graph::build_ungraph(vertices, edges)
}

/// Check if undirected graph is connected using petgraph.
fn is_connected_pg(graph: &petgraph::graph::UnGraph<usize, ()>) -> bool {
  if graph.node_count() == 0 {
    return true;
  }
  petgraph::algo::connected_components(graph) == 1
}

/// Evaluate Darker[color, amount] or Lighter[color, amount].
/// `is_darker` = true for Darker, false for Lighter.
fn evaluate_darker_lighter(args: &[Expr], is_darker: bool) -> Option<Expr> {
  // Lighter/Darker thread over a list of colors in the first argument.
  if let Expr::List(items) = &args[0] {
    let mapped: Option<Vec<Expr>> = items
      .iter()
      .map(|item| {
        let mut sub = args.to_vec();
        sub[0] = item.clone();
        evaluate_darker_lighter(&sub, is_darker)
      })
      .collect();
    return mapped.map(|v| Expr::List(v.into()));
  }
  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = &args[0]
  {
    let amount: f64 = if args.len() >= 2 {
      match &args[1] {
        Expr::Real(f) => *f,
        Expr::Integer(n) => *n as f64,
        Expr::FunctionCall { name, args: ra }
          if name == "Rational" && ra.len() == 2 =>
        {
          match (&ra[0], &ra[1]) {
            (Expr::Integer(n), Expr::Integer(d)) if *d != 0 => {
              *n as f64 / *d as f64
            }
            _ => return None,
          }
        }
        _ => return None,
      }
    } else {
      1.0 / 3.0
    };
    let ch = *channels as usize;
    let has_alpha = ch == 2 || ch == 4;
    let is_real32 = matches!(image_type, crate::syntax::ImageType::Real32);
    let new_data: Vec<f64> = data
      .iter()
      .enumerate()
      .map(|(i, &c)| {
        if has_alpha && (i % ch) == ch - 1 {
          return c;
        }
        if is_real32 {
          let c32 = (c as f32) as f64;
          let r = if is_darker {
            c32 * (1.0 - amount)
          } else {
            (c32 * (1.0 + amount)).min(1.0)
          };
          (r as f32) as f64
        } else if is_darker {
          c * (1.0 - amount)
        } else {
          (c * (1.0 + amount)).min(1.0)
        }
      })
      .collect();
    return Some(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: std::sync::Arc::new(new_data),
      image_type: *image_type,
    });
  }

  // The color blended with white or black, by an amount within 0 and 1.
  let amount = match args.get(1) {
    None => crate::functions::math_ast::make_rational(1, 3),
    Some(t) => {
      let value = crate::functions::math_ast::try_eval_to_f64(t)?;
      if value <= 0.0 {
        Expr::Integer(0)
      } else if value >= 1.0 {
        Expr::Integer(1)
      } else {
        t.clone()
      }
    }
  };
  let (color, opacity) = match &args[0] {
    Expr::FunctionCall { name, args: parts }
      if name == "Opacity" && parts.len() == 2 =>
    {
      (&parts[1], Some(parts[0].clone()))
    }
    color => (color, None),
  };
  let Expr::FunctionCall { name, args: parts } = color else {
    return None;
  };
  let channels = match name.as_str() {
    "GrayLevel" | "LABColor" | "LCHColor" | "LUVColor" | "XYZColor"
    | "RGBColor" | "Hue" => 3,
    "CMYKColor" => 4,
    _ => return None,
  };
  let (rgb, own_opacity) = match name.as_str() {
    "GrayLevel" => {
      let level = crate::functions::math_ast::try_eval_to_f64(parts.first()?)?;
      (vec![Expr::Real(level); 3], parts.get(1))
    }
    "RGBColor" => (parts[..].get(..3)?.to_vec(), parts.get(3)),
    _ => {
      let opaque = call(name, parts.iter().take(channels).cloned().collect());
      let converted = evaluate_function_call_ast(
        "ColorConvert",
        &[opaque, Expr::String("RGB".to_string())],
      )
      .ok()?;
      match &converted {
        Expr::FunctionCall { name, args: rgb } if name == "RGBColor" => {
          (rgb[..].get(..3)?.to_vec(), parts.get(channels))
        }
        _ => return None,
      }
    }
  };
  let target = call("RGBColor", vec![Expr::Integer(i128::from(!is_darker)); 3]);
  let blended = if matches!(amount, Expr::Integer(1)) {
    target
  } else {
    let ends = Expr::List(vec![call("RGBColor", rgb), target].into());
    evaluate_blend(&[ends, amount])?
  };
  // A machine-number amount at either end still gives machine numbers.
  let blended = if matches!(args.get(1), Some(Expr::Real(t)) if *t == 0.0 || *t == 1.0)
  {
    evaluate_function_call_ast("N", &[blended]).ok()?
  } else {
    blended
  };
  let Some(opacity) = opacity.or_else(|| own_opacity.cloned()) else {
    return Some(blended);
  };
  let Expr::FunctionCall { args: rgb, .. } = &blended else {
    return None;
  };
  let mut rgb = rgb.to_vec();
  rgb.push(opacity);
  Some(call("RGBColor", rgb))
}

/// Evaluate Blend[{c1, c2, ...}] or Blend[{c1, c2, ...}, t].
fn evaluate_blend(args: &[Expr]) -> Option<Expr> {
  // Named-scheme form: Blend["TemperatureMap", t] interpolates the stored
  // control points of the named ColorData gradient at t.
  if let Expr::String(scheme) = &args[0]
    && args.len() == 2
    && let Some(t) = crate::functions::math_ast::try_eval_to_f64(&args[1])
    && let Some((r, g, b)) =
      crate::functions::chart::sample_named_gradient(scheme, t)
  {
    return Some(call(
      "RGBColor",
      vec![Expr::Real(r), Expr::Real(g), Expr::Real(b)],
    ));
  }
  // A theme gradient blends its `LABColor` stops.
  if let Expr::String(scheme) = &args[0]
    && let Some(stops) = super::image_functions::theme_gradient_stops(scheme)
    && let Expr::List(stops) = &stops
  {
    return crate::functions::color_blend::blend_color_list(stops, args.get(1));
  }
  let colors = match &args[0] {
    Expr::List(items) if items.len() >= 2 => items,
    _ => return None,
  };

  // Image blend: linearly interpolate matching-shape Images per pixel.
  if colors.iter().all(|c| matches!(c, Expr::Image { .. })) {
    return blend_images(colors, args.get(1));
  }

  crate::functions::color_blend::blend_color_list(colors, args.get(1))
}

/// Blend a list of Images (already known to be all images) per-pixel.
/// `weight` is the optional `t` argument: missing means equal average.
fn blend_images(colors: &[Expr], weight: Option<&Expr>) -> Option<Expr> {
  let n = colors.len();
  let (w, h, ch, image_type) = match &colors[0] {
    Expr::Image {
      width,
      height,
      channels,
      image_type,
      ..
    } => (*width, *height, *channels, *image_type),
    _ => return None,
  };
  for c in colors {
    let Expr::Image {
      width,
      height,
      channels,
      ..
    } = c
    else {
      return None;
    };
    if *width != w || *height != h || *channels != ch {
      return None;
    }
  }
  let len = (w as usize) * (h as usize) * (ch as usize);
  let datas: Vec<&[f64]> = colors
    .iter()
    .map(|c| match c {
      Expr::Image { data, .. } => data.as_slice(),
      _ => unreachable!(),
    })
    .collect();

  let t = match weight {
    None => None,
    Some(e) => Some(crate::functions::math_ast::try_eval_to_f64(e)?),
  };

  // For weight=None: equal average. For weight=t with two images:
  // (1-t)*img0 + t*img1. For n>2: map t in [0,1] to the segment in
  // [(i)/(n-1), (i+1)/(n-1)] and interpolate the two adjacent images.
  let mut new_data = Vec::with_capacity(len);
  for i in 0..len {
    let v = match t {
      None => datas.iter().map(|d| d[i]).sum::<f64>() / n as f64,
      Some(t) if n == 2 => (1.0 - t) * datas[0][i] + t * datas[1][i],
      Some(t) => {
        let pos = t * (n as f64 - 1.0);
        let seg = (pos.floor() as usize).min(n - 2);
        let local = pos - seg as f64;
        (1.0 - local) * datas[seg][i] + local * datas[seg + 1][i]
      }
    };
    new_data.push(v);
  }
  Some(Expr::Image {
    color_space: None,
    display_size: None,
    width: w,
    height: h,
    channels: ch,
    data: std::sync::Arc::new(new_data),
    image_type,
  })
}

/// FunctionInterpolation[expr, {x, xmin, xmax}] — sample a function and build
/// an InterpolatingFunction with cubic spline interpolation.
fn function_interpolation_ast(args: &[Expr]) -> Expr {
  if let Expr::List(spec) = &args[1]
    && spec.len() == 3
    && let Expr::Identifier(var_name) = &spec[0]
  {
    // Force numeric evaluation of bounds
    let xmin_n = call1("N", spec[1].clone());
    let xmax_n = call1("N", spec[2].clone());
    let xmin_expr = crate::evaluator::evaluate_expr_to_expr(&xmin_n);
    let xmax_expr = crate::evaluator::evaluate_expr_to_expr(&xmax_n);
    if let (Ok(xmin_e), Ok(xmax_e)) = (&xmin_expr, &xmax_expr) {
      let xmin = match xmin_e {
        Expr::Integer(n) => Some(*n as f64),
        Expr::Real(f) => Some(*f),
        _ => None,
      };
      let xmax = match xmax_e {
        Expr::Integer(n) => Some(*n as f64),
        Expr::Real(f) => Some(*f),
        _ => None,
      };
      if let (Some(xmin), Some(xmax)) = (xmin, xmax) {
        let n_points = 65;
        let dx = (xmax - xmin) / (n_points - 1) as f64;
        let mut samples: Vec<(f64, (f64, f64))> = Vec::with_capacity(n_points);
        let body = &args[0];

        for i in 0..n_points {
          let x_val = xmin + i as f64 * dx;
          // The (held) expression is evaluated with the variable set, as in
          // a Block: a function of it that only computes for a number
          // (`f[c_?NumericQ]`, or a solver run whose result it reads off)
          // sees the number, and so does an expression held in a symbol.
          let sample = call(
            "Block",
            vec![
              Expr::List(
                vec![call(
                  "Set",
                  vec![Expr::Identifier(var_name.clone()), Expr::Real(x_val)],
                )]
                .into(),
              ),
              body.clone(),
            ],
          );
          if let Ok(y_expr) = crate::evaluator::evaluate_expr_to_expr(&sample) {
            // A complex-valued expression samples to complex values.
            let y_val = match &y_expr {
              Expr::Integer(n) => Some((*n as f64, 0.0)),
              Expr::Real(f) => Some((*f, 0.0)),
              _ => {
                crate::functions::math_ast::try_extract_complex_float(&y_expr)
              }
            };
            if let Some(y) = y_val {
              samples.push((x_val, y));
            }
          }
        }

        // Once any sample is complex, every value is stored in complex
        // form (`re + im*I`, real ones included), which is what marks the
        // interpolant as complex-valued for evaluation.
        let complex = samples.iter().any(|(_, (_, im))| *im != 0.0);
        let data_points: Vec<Expr> = samples
          .into_iter()
          .map(|(x, (re, im))| {
            let y = if complex {
              plus(vec![
                Expr::Real(re),
                times(vec![Expr::Real(im), Expr::Identifier("I".into())]),
              ])
            } else {
              Expr::Real(re)
            };
            Expr::List(vec![Expr::Real(x), y].into())
          })
          .collect();
        if data_points.len() >= 2 {
          let domain = Expr::List(
            vec![Expr::List(vec![Expr::Real(xmin), Expr::Real(xmax)].into())]
              .into(),
          );
          return call(
            "InterpolatingFunction",
            vec![domain, Expr::List(data_points.into()), Expr::Integer(3)],
          );
        }
      }
    }
  }
  unevaluated("FunctionInterpolation", args)
}

/// Compute chromatic polynomial coefficients via deletion-contraction.
/// Returns coefficients [c_0, c_1, ..., c_n] where P(k) = c_0 + c_1*k + ... + c_n*k^n.
fn chromatic_poly_coeffs(n: usize, edges: &[(usize, usize)]) -> Vec<i128> {
  if edges.is_empty() {
    // Empty graph (no edges): P(k) = k^n
    let mut coeffs = vec![0i128; n + 1];
    if n <= coeffs.len() {
      coeffs[n] = 1;
    }
    return coeffs;
  }

  // Pick an edge to delete/contract
  let (u, v) = edges[0];
  let remaining_edges: Vec<(usize, usize)> = edges[1..].to_vec();

  // Deletion: P(G-e, k) - remove the edge
  let del_coeffs = chromatic_poly_coeffs(n, &remaining_edges);

  // Contraction: P(G/e, k) - merge v into u, renumber vertices
  let mut contracted_edges: Vec<(usize, usize)> = Vec::new();
  for &(a, b) in &remaining_edges {
    let a2 = if a == v {
      u
    } else if a > v {
      a - 1
    } else {
      a
    };
    let b2 = if b == v {
      u
    } else if b > v {
      b - 1
    } else {
      b
    };
    if a2 != b2 {
      let (x, y) = if a2 < b2 { (a2, b2) } else { (b2, a2) };
      contracted_edges.push((x, y));
    }
  }
  contracted_edges.sort_unstable();
  contracted_edges.dedup();

  let con_coeffs = chromatic_poly_coeffs(n - 1, &contracted_edges);

  // P(G, k) = P(G-e, k) - P(G/e, k)
  let max_len = del_coeffs.len().max(con_coeffs.len());
  let mut result = vec![0i128; max_len];
  for (i, &c) in del_coeffs.iter().enumerate() {
    result[i] += c;
  }
  for (i, &c) in con_coeffs.iter().enumerate() {
    result[i] -= c;
  }
  result
}

/// Convert polynomial coefficients to an expression in variable k.
fn poly_to_expr(coeffs: &[i128], k: &Expr) -> Expr {
  let mut terms: Vec<Expr> = Vec::new();
  for (i, &c) in coeffs.iter().enumerate() {
    if c == 0 {
      continue;
    }
    let term = match i {
      0 => Expr::Integer(c),
      1 => {
        if c == 1 {
          k.clone()
        } else if c == -1 {
          times2(Expr::Integer(-1), k.clone())
        } else {
          times2(Expr::Integer(c), k.clone())
        }
      }
      _ => {
        let k_pow = pow2(k.clone(), Expr::Integer(i as i128));
        if c == 1 {
          k_pow
        } else if c == -1 {
          times2(Expr::Integer(-1), k_pow)
        } else {
          times2(Expr::Integer(c), k_pow)
        }
      }
    };
    terms.push(term);
  }

  if terms.is_empty() {
    return Expr::Integer(0);
  }

  // Build the polynomial via evaluation to get canonical form
  let sum = if terms.len() == 1 {
    terms.pop().unwrap()
  } else {
    plus(terms)
  };

  match crate::evaluator::evaluate_expr_to_expr(&sum) {
    Ok(result) => result,
    Err(_) => sum,
  }
}

/// 1D min/max filter with edge replication padding.
fn min_max_filter_1d(data: &[f64], radius: usize, use_min: bool) -> Vec<f64> {
  let n = data.len();
  let mut result = vec![0.0; n];
  for i in 0..n {
    let lo = i.saturating_sub(radius);
    let hi = if i + radius < n { i + radius } else { n - 1 };
    let mut val = data[lo];
    for j in (lo + 1)..=hi {
      if use_min {
        val = val.min(data[j]);
      } else {
        val = val.max(data[j]);
      }
    }
    result[i] = val;
  }
  result
}

/// 2D min/max filter with edge replication padding.
fn min_max_filter_2d(
  data: &[Vec<f64>],
  radius: usize,
  use_min: bool,
) -> Vec<Vec<f64>> {
  let nrows = data.len();
  if nrows == 0 {
    return vec![];
  }
  let ncols = data[0].len();
  let mut result = vec![vec![0.0; ncols]; nrows];
  for r in 0..nrows {
    for c in 0..ncols {
      let r_lo = r.saturating_sub(radius);
      let r_hi = if r + radius < nrows {
        r + radius
      } else {
        nrows - 1
      };
      let c_lo = c.saturating_sub(radius);
      let c_hi = if c + radius < ncols {
        c + radius
      } else {
        ncols - 1
      };
      let mut val = data[r_lo][c_lo];
      for ri in r_lo..=r_hi {
        for ci in c_lo..=c_hi {
          if use_min {
            val = val.min(data[ri][ci]);
          } else {
            val = val.max(data[ri][ci]);
          }
        }
      }
      result[r][c] = val;
    }
  }
  result
}

/// Helper to extract a numeric list from Expr::List
fn expr_list_to_f64(list: &[Expr]) -> Option<Vec<f64>> {
  list
    .iter()
    .map(crate::functions::math_ast::try_eval_to_f64)
    .collect()
}

/// Helper to extract a numeric 2D matrix from Expr::List(List(...))
/// A rectangular numeric matrix; None for a ragged one, which the
/// morphology passes would index out of bounds.
fn expr_matrix_to_f64(rows: &[Expr]) -> Option<Vec<Vec<f64>>> {
  let matrix: Vec<Vec<f64>> = rows
    .iter()
    .map(|row| {
      if let Expr::List(cols) = row {
        expr_list_to_f64(cols)
      } else {
        None
      }
    })
    .collect::<Option<_>>()?;
  let width = matrix.first().map_or(0, Vec::len);
  matrix.iter().all(|r| r.len() == width).then_some(matrix)
}

/// Morphological operations: Opening, Closing, Erosion, Dilation
fn morphological_op(
  name: &str,
  data_expr: &Expr,
  radius_expr: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  // Structuring-element form: the second argument is a 0/1 kernel matrix
  // (e.g. CrossMatrix[1]) rather than a scalar radius. Apply the kernel-based
  // morphology to a 2D array.
  if let (Expr::List(kitems), Expr::List(items)) = (radius_expr, data_expr)
    && !kitems.is_empty()
    && kitems.iter().all(|r| matches!(r, Expr::List(_)))
    && !items.is_empty()
    && items.iter().all(|r| matches!(r, Expr::List(_)))
  {
    let matrix = expr_matrix_to_f64(items)?;
    let kernel = expr_matrix_to_f64(kitems)?;
    let result = apply_morphological_kernel_2d(name, &matrix, &kernel);
    let is_int = items.iter().all(|row| {
      matches!(row, Expr::List(cols)
        if cols.iter().all(|e| matches!(e, Expr::Integer(_))))
    });
    let result_expr = result
      .into_iter()
      .map(|row| {
        Expr::List(
          row
            .into_iter()
            .map(|v| {
              if is_int {
                Expr::Integer(v as i128)
              } else {
                Expr::Real(v)
              }
            })
            .collect(),
        )
      })
      .collect();
    return Some(Ok(Expr::List(result_expr)));
  }

  // Structuring-element form on an image: apply the kernel-based morphology
  // to every channel (e.g. `Erosion[img, DiskMatrix[4]]`).
  let kernel_matrix = match radius_expr {
    Expr::List(kitems)
      if !kitems.is_empty()
        && kitems.iter().all(|r| matches!(r, Expr::List(_))) =>
    {
      Some(expr_matrix_to_f64(kitems)?)
    }
    _ => None,
  };

  let radius = match &kernel_matrix {
    Some(_) => 0,
    None => crate::functions::image_ast::clamp_radius(
      crate::functions::math_ast::try_eval_to_f64(radius_expr)?,
    ),
  };

  if let Expr::Image {
    color_space: _,
    display_size: _,
    width,
    height,
    channels,
    data,
    image_type,
  } = data_expr
  {
    let w = *width as usize;
    let h = *height as usize;
    let ch = *channels as usize;
    let mut new_data = vec![0.0; data.len()];
    for c_idx in 0..ch {
      let mut channel: Vec<Vec<f64>> = (0..h)
        .map(|y| (0..w).map(|x| data[(y * w + x) * ch + c_idx]).collect())
        .collect();
      channel = match &kernel_matrix {
        Some(kernel) => apply_morphological_kernel_2d(name, &channel, kernel),
        None => apply_morphological_2d(name, &channel, radius),
      };
      for y in 0..h {
        for x in 0..w {
          new_data[(y * w + x) * ch + c_idx] = channel[y][x];
        }
      }
    }
    return Some(Ok(Expr::Image {
      color_space: None,
      display_size: None,
      width: *width,
      height: *height,
      channels: *channels,
      data: std::sync::Arc::new(new_data),
      image_type: *image_type,
    }));
  }
  if kernel_matrix.is_some() {
    // A kernel matrix with a non-image, non-matrix first argument (the
    // matrix + matrix combination was already handled above).
    return None;
  }

  match data_expr {
    Expr::List(items) if !items.is_empty() => {
      // Check if it's a 2D matrix or 1D list
      if matches!(&items[0], Expr::List(_)) {
        // 2D case
        let matrix = expr_matrix_to_f64(items)?;
        let result = apply_morphological_2d(name, &matrix, radius);
        let is_int = items.iter().all(|row| {
          if let Expr::List(cols) = row {
            cols.iter().all(|e| matches!(e, Expr::Integer(_)))
          } else {
            false
          }
        });
        let result_expr = result
          .into_iter()
          .map(|row| {
            Expr::List(
              row
                .into_iter()
                .map(|v| {
                  if is_int {
                    Expr::Integer(v as i128)
                  } else {
                    Expr::Real(v)
                  }
                })
                .collect(),
            )
          })
          .collect();
        Some(Ok(Expr::List(result_expr)))
      } else {
        // 1D case
        let data = expr_list_to_f64(items)?;
        let result = apply_morphological_1d(name, &data, radius);
        let is_int = items.iter().all(|e| matches!(e, Expr::Integer(_)));
        let result_expr = result
          .into_iter()
          .map(|v| {
            if is_int {
              Expr::Integer(v as i128)
            } else {
              Expr::Real(v)
            }
          })
          .collect();
        Some(Ok(Expr::List(result_expr)))
      }
    }
    _ => None,
  }
}

fn apply_morphological_1d(name: &str, data: &[f64], radius: usize) -> Vec<f64> {
  match name {
    "Erosion" => min_max_filter_1d(data, radius, true),
    "Dilation" => min_max_filter_1d(data, radius, false),
    "Opening" => {
      let eroded = min_max_filter_1d(data, radius, true);
      min_max_filter_1d(&eroded, radius, false)
    }
    "Closing" => {
      let dilated = min_max_filter_1d(data, radius, false);
      min_max_filter_1d(&dilated, radius, true)
    }
    _ => data.to_vec(),
  }
}

/// One pass of kernel-based morphology. `use_min` selects erosion (min, the
/// structuring element is placed directly) versus dilation (max, the element
/// is reflected through its center). The element is truncated at the image
/// boundary — out-of-bounds samples are skipped, not counted — so an erosion
/// does not eat away the border (matching the scalar-radius behavior).
fn kernel_morph_pass(
  data: &[Vec<f64>],
  kernel: &[Vec<f64>],
  use_min: bool,
) -> Vec<Vec<f64>> {
  let h = data.len();
  let w = if h > 0 { data[0].len() } else { 0 };
  let kh = kernel.len();
  let kw = if kh > 0 { kernel[0].len() } else { 0 };
  let (cr, cc) = ((kh as i64 - 1) / 2, (kw as i64 - 1) / 2);
  let get = |r: i64, c: i64| -> Option<f64> {
    if r >= 0 && (r as usize) < h && c >= 0 && (c as usize) < w {
      Some(data[r as usize][c as usize])
    } else {
      None
    }
  };
  let mut out = vec![vec![0.0; w]; h];
  for (i, out_row) in out.iter_mut().enumerate() {
    for (j, cell) in out_row.iter_mut().enumerate() {
      let mut acc: Option<f64> = None;
      for (kr, krow) in kernel.iter().enumerate() {
        for (kc, &kv) in krow.iter().enumerate() {
          if kv != 0.0 {
            let dr = kr as i64 - cr;
            let dc = kc as i64 - cc;
            let (r, c) = if use_min {
              (i as i64 + dr, j as i64 + dc)
            } else {
              (i as i64 - dr, j as i64 - dc)
            };
            if let Some(v) = get(r, c) {
              acc = Some(match acc {
                None => v,
                Some(a) if use_min => a.min(v),
                Some(a) => a.max(v),
              });
            }
          }
        }
      }
      *cell = acc.unwrap_or(0.0);
    }
  }
  out
}

/// Kernel-based morphology dispatch: Erosion/Dilation are single passes,
/// Opening = erode then dilate, Closing = dilate then erode.
fn apply_morphological_kernel_2d(
  name: &str,
  data: &[Vec<f64>],
  kernel: &[Vec<f64>],
) -> Vec<Vec<f64>> {
  match name {
    "Erosion" => kernel_morph_pass(data, kernel, true),
    "Dilation" => kernel_morph_pass(data, kernel, false),
    "Opening" => {
      let eroded = kernel_morph_pass(data, kernel, true);
      kernel_morph_pass(&eroded, kernel, false)
    }
    "Closing" => {
      let dilated = kernel_morph_pass(data, kernel, false);
      kernel_morph_pass(&dilated, kernel, true)
    }
    _ => data.to_vec(),
  }
}

fn apply_morphological_2d(
  name: &str,
  data: &[Vec<f64>],
  radius: usize,
) -> Vec<Vec<f64>> {
  match name {
    "Erosion" => min_max_filter_2d(data, radius, true),
    "Dilation" => min_max_filter_2d(data, radius, false),
    "Opening" => {
      let eroded = min_max_filter_2d(data, radius, true);
      min_max_filter_2d(&eroded, radius, false)
    }
    "Closing" => {
      let dilated = min_max_filter_2d(data, radius, false);
      min_max_filter_2d(&dilated, radius, true)
    }
    _ => data.to_vec(),
  }
}

/// The `OverwriteTarget` option of `CopyFile` and `RenameFile`: `Some(None)`
/// for `Automatic`, `Some(Some(b))` for `True`/`False`, and `None` when an
/// option is unknown or invalid.
fn overwrite_target_option(opts: &[Expr]) -> Option<Option<bool>> {
  let (positional, opts) = split_trailing_options(opts);
  if !positional.is_empty() {
    return None;
  }
  let mut overwrite = None;
  for (name, value) in opts {
    overwrite = match (name.as_str(), &value) {
      ("OverwriteTarget", Expr::Identifier(v)) if v == "True" => Some(true),
      ("OverwriteTarget", Expr::Identifier(v)) if v == "False" => Some(false),
      ("OverwriteTarget", Expr::Identifier(v)) if v == "Automatic" => None,
      _ => return None,
    };
  }
  Some(overwrite)
}

/// Whether `func` may replace the existing file `dest`; reports why not
/// when it may not.
fn may_overwrite(func: &str, dest: &str, overwrite: Option<bool>) -> bool {
  match overwrite {
    Some(true) => true,
    Some(false) => {
      crate::emit_message(&format!(
        "{func}::filex: Cannot overwrite existing file {dest}."
      ));
      false
    }
    None => {
      crate::emit_message(&format!("{func}::eexist: {dest} already exists."));
      false
    }
  }
}

/// The capacities of a flow problem's edges or vertices: the setting of
/// the function's option, else the graph's own, else `default`. `None`
/// when a setting is not a list of one non-negative number per item.
fn flow_capacities(
  name: &str,
  call_opts: &[(String, Expr)],
  graph_opts: &[Expr],
  count: usize,
  default: f64,
) -> Option<(Vec<f64>, bool)> {
  let graph_setting = graph_opts.iter().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == name) => {
      Some(replacement.as_ref())
    }
    _ => None,
  });
  let setting = call_opts
    .iter()
    .find(|(n, _)| n == name)
    .map(|(_, v)| v)
    .filter(|v| !matches!(v, Expr::Identifier(a) if a == "Automatic"))
    .or(graph_setting);
  let Some(setting) = setting else {
    return Some((vec![default; count], true));
  };
  let Expr::List(items) = setting else {
    return None;
  };
  if items.len() != count {
    return None;
  }
  let mut exact = true;
  let caps = items
    .iter()
    .map(|c| {
      if !matches!(c, Expr::Integer(_)) {
        exact = false;
      }
      if crate::functions::predicate_ast::is_directed_infinity(c) {
        return Some(f64::INFINITY);
      }
      crate::functions::math_ast::try_eval_to_f64(c).filter(|v| *v >= 0.0)
    })
    .collect::<Option<Vec<f64>>>()?;
  Some((caps, exact))
}

/// FindMaximumFlow[g, s, t, opts]: the value of a maximum flow from `s` to
/// `t` (Edmonds–Karp). Undirected edges carry flow either way; a vertex
/// capacity limits the flow through the vertex (split into an in-node and an
/// out-node joined by an arc of that capacity).
fn find_maximum_flow_impl(
  verts: &[Expr],
  edges: &[Expr],
  source: &Expr,
  sink: &Expr,
  args: &[Expr],
) -> Expr {
  let vertex_idx = |v: &Expr| -> Option<usize> {
    let v = crate::functions::graph::unwrap_vertex_style(v).0;
    verts.iter().position(|vert| {
      crate::evaluator::pattern_matching::expr_equal(
        crate::functions::graph::unwrap_vertex_style(vert).0,
        v,
      )
    })
  };
  let (Some(s), Some(t)) = (vertex_idx(source), vertex_idx(sink)) else {
    return unevaluated("FindMaximumFlow", args);
  };
  // Nothing has to flow from a vertex to itself.
  if s == t && args.len() == 3 {
    return Expr::Integer(0);
  }
  let (positional, call_opts) = split_trailing_options(&args[3..]);
  if !positional.is_empty()
    || call_opts
      .iter()
      .any(|(n, _)| n != "EdgeCapacity" && n != "VertexCapacity")
  {
    return unevaluated("FindMaximumFlow", args);
  }
  let graph_opts: &[Expr] = match &args[0] {
    Expr::FunctionCall { args: gargs, .. } => &gargs[2..],
    _ => &[],
  };
  let n = verts.len();
  let Some((edge_caps, edges_exact)) =
    flow_capacities("EdgeCapacity", &call_opts, graph_opts, edges.len(), 1.0)
  else {
    return unevaluated("FindMaximumFlow", args);
  };
  let Some((vertex_caps, vertices_exact)) =
    flow_capacities("VertexCapacity", &call_opts, graph_opts, n, f64::INFINITY)
  else {
    return unevaluated("FindMaximumFlow", args);
  };

  // Node v enters at v and leaves at n + v.
  let size = 2 * n;
  let mut cap = vec![vec![0.0f64; size]; size];
  for v in 0..n {
    cap[v][n + v] = vertex_caps[v];
  }
  for (edge, c) in edges.iter().zip(&edge_caps) {
    let (edge, _, _) = crate::functions::graph::unwrap_edge_wrappers(edge);
    let Expr::FunctionCall { name, args: ends } = edge else {
      return unevaluated("FindMaximumFlow", args);
    };
    let (Some(a), Some(b)) = (
      ends.first().and_then(vertex_idx),
      ends.get(1).and_then(vertex_idx),
    ) else {
      return unevaluated("FindMaximumFlow", args);
    };
    // Self-loops carry no flow; parallel edges add up.
    if a == b {
      continue;
    }
    cap[n + a][b] += c;
    if name == "UndirectedEdge" {
      cap[n + b][a] += c;
    }
  }

  let (from, to) = (s, n + t);
  let mut total = 0.0;
  loop {
    // Breadth-first search for a shortest augmenting path.
    let mut parent = vec![usize::MAX; size];
    parent[from] = from;
    let mut queue = std::collections::VecDeque::from([from]);
    while let Some(u) = queue.pop_front() {
      for v in 0..size {
        if parent[v] == usize::MAX && cap[u][v] > 1e-12 {
          parent[v] = u;
          queue.push_back(v);
        }
      }
    }
    if parent[to] == usize::MAX {
      break;
    }
    let mut bottleneck = f64::INFINITY;
    let mut v = to;
    while v != from {
      bottleneck = bottleneck.min(cap[parent[v]][v]);
      v = parent[v];
    }
    if bottleneck.is_infinite() {
      return Expr::Identifier("Infinity".to_string());
    }
    let mut v = to;
    while v != from {
      let u = parent[v];
      cap[u][v] -= bottleneck;
      cap[v][u] += bottleneck;
      v = u;
    }
    total += bottleneck;
  }
  if edges_exact && vertices_exact {
    Expr::Integer(total.round() as i128)
  } else {
    Expr::Real(total)
  }
}

/// FindGraphIsomorphism implementation using backtracking
/// FindGraphIsomorphism using petgraph's VF2 algorithm
fn find_graph_isomorphism_impl(
  verts1: &[Expr],
  edges1: &[Expr],
  verts2: &[Expr],
  edges2: &[Expr],
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let n1 = verts1.len();
  let n2 = verts2.len();

  if n1 != n2 {
    return Ok(Expr::List(vec![].into()));
  }
  let n = n1;

  let max_count = if args.len() == 3 {
    match &args[2] {
      Expr::Identifier(s) if s == "All" => usize::MAX,
      Expr::Integer(k) if *k > 0 => *k as usize,
      _ => 1,
    }
  } else {
    1
  };

  // Build petgraph graphs (use DiGraph to handle both directed and undirected)
  let (pg1, _) = crate::functions::graph::build_digraph(verts1, edges1);
  let (pg2, _) = crate::functions::graph::build_digraph(verts2, edges2);

  // Check if graphs have undirected edges — if so, add reverse edges
  let has_undirected1 = edges1.iter().any(|e| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "UndirectedEdge")
  });
  let has_undirected2 = edges2.iter().any(|e| {
    matches!(e, Expr::FunctionCall { name, .. } if name == "UndirectedEdge")
  });

  // For undirected graphs, we need symmetric adjacency
  let mut g1 = pg1;
  let mut g2 = pg2;
  if has_undirected1 {
    let existing: Vec<_> = g1
      .edge_references()
      .map(|e| {
        use petgraph::visit::EdgeRef;
        (e.source(), e.target())
      })
      .collect();
    for (s, t) in existing {
      if !g1.contains_edge(t, s) {
        g1.add_edge(t, s, false);
      }
    }
  }
  if has_undirected2 {
    let existing: Vec<_> = g2
      .edge_references()
      .map(|e| {
        use petgraph::visit::EdgeRef;
        (e.source(), e.target())
      })
      .collect();
    for (s, t) in existing {
      if !g2.contains_edge(t, s) {
        g2.add_edge(t, s, false);
      }
    }
  }

  // Use petgraph's is_isomorphic for simple check, fall back to manual
  // backtracking for mapping extraction since subgraph_isomorphisms_iter
  // has complex lifetime requirements
  let mut results: Vec<Vec<usize>> = Vec::new();

  // Build adjacency matrices for backtracking search
  let mut adj1 = vec![vec![false; n]; n];
  let mut adj2 = vec![vec![false; n]; n];
  for edge_ref in g1.edge_references() {
    use petgraph::visit::EdgeRef;
    adj1[edge_ref.source().index()][edge_ref.target().index()] = true;
  }
  for edge_ref in g2.edge_references() {
    use petgraph::visit::EdgeRef;
    adj2[edge_ref.source().index()][edge_ref.target().index()] = true;
  }

  let deg1: Vec<usize> = (0..n)
    .map(|i| adj1[i].iter().filter(|&&b| b).count())
    .collect();
  let deg2: Vec<usize> = (0..n)
    .map(|i| adj2[i].iter().filter(|&&b| b).count())
    .collect();

  let mut mapping = vec![usize::MAX; n];
  let mut used = vec![false; n];

  fn backtrack(
    depth: usize,
    n: usize,
    adj1: &[Vec<bool>],
    adj2: &[Vec<bool>],
    deg1: &[usize],
    deg2: &[usize],
    mapping: &mut Vec<usize>,
    used: &mut Vec<bool>,
    results: &mut Vec<Vec<usize>>,
    max_count: usize,
  ) {
    if results.len() >= max_count {
      return;
    }
    if depth == n {
      results.push(mapping.clone());
      return;
    }
    for j in 0..n {
      if used[j] || deg1[depth] != deg2[j] {
        continue;
      }
      let mut consistent = true;
      for k in 0..depth {
        if adj1[depth][k] != adj2[j][mapping[k]]
          || adj1[k][depth] != adj2[mapping[k]][j]
        {
          consistent = false;
          break;
        }
      }
      if !consistent {
        continue;
      }
      mapping[depth] = j;
      used[j] = true;
      backtrack(
        depth + 1,
        n,
        adj1,
        adj2,
        deg1,
        deg2,
        mapping,
        used,
        results,
        max_count,
      );
      used[j] = false;
    }
  }

  backtrack(
    0,
    n,
    &adj1,
    &adj2,
    &deg1,
    &deg2,
    &mut mapping,
    &mut used,
    &mut results,
    max_count,
  );

  // Convert results to associations
  let assocs: Vec<Expr> = results
    .iter()
    .map(|m| {
      let rules: Vec<Expr> = (0..n)
        .map(|i| call("Rule", vec![verts1[i].clone(), verts2[m[i]].clone()]))
        .collect();
      call("Association", rules)
    })
    .collect();

  let result = Expr::List(assocs.into());
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// Built-in message template lookup.
/// Returns the canonical text for `sym::tag` when no user definition has
/// been installed. The `\`1\``, `\`2\`` placeholders are filled in by the
/// caller (or printed verbatim when the message is referenced directly,
/// matching wolframscript's behavior).
/// Parse a `Cycles[{{...}, {...}, ...}]` expression into a map from
/// element to image under the permutation.
fn cycles_expr_to_map(
  e: &Expr,
) -> Option<std::collections::HashMap<i128, i128>> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Cycles" || args.len() != 1 {
    return None;
  }
  let Expr::List(cycle_list) = &args[0] else {
    return None;
  };
  let mut map = std::collections::HashMap::new();
  for cycle in cycle_list {
    let Expr::List(c) = cycle else { return None };
    let mut ints: Vec<i128> = Vec::with_capacity(c.len());
    for entry in c {
      let Expr::Integer(n) = entry else { return None };
      ints.push(*n);
    }
    if ints.len() < 2 {
      continue;
    }
    let len = ints.len();
    for i in 0..len {
      map.insert(ints[i], ints[(i + 1) % len]);
    }
  }
  Some(map)
}

/// Convert a permutation (as a from→to map, omitting fixed points) into
/// canonical `Cycles[{{...}, ...}]` form: each cycle starts at its
/// smallest element, cycles are sorted by that smallest element, and
/// trivial cycles are dropped.
fn map_to_cycles_expr(map: &std::collections::HashMap<i128, i128>) -> Expr {
  let mut visited = std::collections::HashSet::<i128>::new();
  let mut cycles: Vec<Vec<i128>> = Vec::new();
  let mut keys: Vec<i128> = map.keys().copied().collect();
  keys.sort_unstable();
  for &start in &keys {
    if visited.contains(&start) {
      continue;
    }
    let mut cycle = Vec::new();
    let mut cur = start;
    loop {
      if visited.contains(&cur) {
        break;
      }
      visited.insert(cur);
      cycle.push(cur);
      let Some(&next) = map.get(&cur) else { break };
      if next == start {
        break;
      }
      cur = next;
    }
    if cycle.len() >= 2 {
      let min_idx = cycle
        .iter()
        .enumerate()
        .min_by_key(|(_, v)| *v)
        .map_or(0, |(i, _)| i);
      cycle.rotate_left(min_idx);
      cycles.push(cycle);
    }
  }
  cycles.sort_by_key(|c| c[0]);
  let cycle_exprs: Vec<Expr> = cycles
    .into_iter()
    .map(|c| Expr::List(c.into_iter().map(Expr::Integer).collect()))
    .collect();
  call1("Cycles", Expr::List(cycle_exprs.into()))
}

/// Compose a series of `Cycles[...]` permutations left-to-right
/// (σ₁ applied first, then σ₂, …). Returns None when any argument
/// is not in `Cycles[…]` form.
/// Compose permutations given as permutation lists (image lists). Returns
/// `Some(list)` only when every argument is a valid permutation list (a flat
/// list whose entries are exactly {1, ..., len}); otherwise `None` so the
/// caller can fall back to the `Cycles` path. Permutations are applied left to
/// right: `result[i] = pk[...p2[p1[i]]]`. Lists of differing lengths are
/// extended by fixed points beyond their length.
fn compose_permutation_lists(args: &[Expr]) -> Option<Expr> {
  // Empty input is the identity; leave it to the Cycles path (-> Cycles[{}]).
  if args.is_empty() {
    return None;
  }
  let mut perms: Vec<Vec<i128>> = Vec::with_capacity(args.len());
  for a in args {
    let Expr::List(items) = a else { return None };
    let mut p: Vec<i128> = Vec::with_capacity(items.len());
    for it in items {
      match it {
        Expr::Integer(n) if *n >= 1 => p.push(*n),
        _ => return None,
      }
    }
    if p.is_empty() {
      return None;
    }
    // Must be a permutation of {1, ..., len}.
    let mut sorted = p.clone();
    sorted.sort_unstable();
    if sorted
      .iter()
      .enumerate()
      .any(|(i, &v)| v != (i as i128) + 1)
    {
      return None;
    }
    perms.push(p);
  }
  let n = perms.iter().map(std::vec::Vec::len).max().unwrap_or(0);
  let mut result: Vec<Expr> = Vec::with_capacity(n);
  for i in 1..=n as i128 {
    let mut cur = i;
    for p in &perms {
      if cur >= 1 && (cur as usize) <= p.len() {
        cur = p[(cur - 1) as usize];
      }
      // Beyond this permutation's length the point is fixed.
    }
    result.push(Expr::Integer(cur));
  }
  Some(Expr::List(result.into()))
}

/// Parse a CSS-style hex color string into channel values in [0, 1].
/// Accepts `#` followed by exactly 3, 6, or 8 hex digits (case-insensitive):
/// 3 digits is the shorthand `#rgb` (each digit doubled), 6 is `#rrggbb`, and
/// 8 is `#rrggbbaa` with an alpha channel. Returns `None` for any other form.
fn parse_hex_color(s: &str) -> Option<Vec<f64>> {
  let hex = s.strip_prefix('#')?;
  if !hex.chars().all(|c| c.is_ascii_hexdigit()) {
    return None;
  }
  // Expand the 3-digit shorthand by doubling each digit (#abc -> #aabbcc).
  let expanded: String = match hex.len() {
    3 => hex.chars().flat_map(|c| [c, c]).collect(),
    6 | 8 => hex.to_string(),
    _ => return None,
  };
  let channels = expanded
    .as_bytes()
    .chunks(2)
    .map(|pair| {
      let byte =
        u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).ok();
      byte.map(|b| b as f64 / 255.0)
    })
    .collect::<Option<Vec<f64>>>()?;
  Some(channels)
}

fn compose_cycles_args(args: &[Expr]) -> Option<Expr> {
  let mut maps: Vec<std::collections::HashMap<i128, i128>> =
    Vec::with_capacity(args.len());
  for a in args {
    maps.push(cycles_expr_to_map(a)?);
  }
  let mut domain = std::collections::HashSet::<i128>::new();
  for m in &maps {
    for &k in m.keys() {
      domain.insert(k);
    }
  }
  let mut result = std::collections::HashMap::<i128, i128>::new();
  for &x in &domain {
    let mut cur = x;
    for m in &maps {
      cur = *m.get(&cur).unwrap_or(&cur);
    }
    if cur != x {
      result.insert(x, cur);
    }
  }
  Some(map_to_cycles_expr(&result))
}

pub(crate) fn builtin_message_text(
  sym: &Expr,
  tag: &Expr,
) -> Option<&'static str> {
  let sym_name = match sym {
    Expr::Identifier(s) => s.as_str(),
    _ => return None,
  };
  let tag_str = match tag {
    Expr::String(s) => s.as_str(),
    Expr::Identifier(s) => s.as_str(),
    _ => return None,
  };
  match (sym_name, tag_str) {
    ("General", "argr") => {
      Some("`1` called with 1 argument; `2` arguments are expected.")
    }
    ("General", "argx") => {
      Some("`1` called with `2` arguments; 1 argument is expected.")
    }
    ("General", "argt") => {
      Some("`1` called with `2` arguments; `3` or `4` arguments are expected.")
    }
    ("General", "argrx") => {
      Some("`1` called with `2` arguments; `3` arguments are expected.")
    }
    ("General", "argtu") => {
      Some("`1` called with 1 argument; `2` or `3` arguments are expected.")
    }
    ("General", "argb") => Some(
      "`1` called with `2` arguments; between `3` and `4` arguments are \
       expected.",
    ),
    ("General", "argbu") => Some(
      "`1` called with 1 argument; between `2` and `3` arguments are expected.",
    ),
    ("General", "argm") => {
      Some("`1` called with `2` arguments; `3` or more arguments are expected.")
    }
    ("General", "argmu") => {
      Some("`1` called with 1 argument; `2` or more arguments are expected.")
    }
    ("General", "argct") => Some("`1` called with `2` arguments."),
    ("General", "ivar") => Some("`1` is not a valid variable."),
    ("General", "optx") => Some("Unknown option `1` in `2`."),
    ("General", "nonopt") => Some(
      "Options expected (instead of `1`) beyond position `2` in `3`. An option \
       must be a rule or a list of rules.",
    ),
    ("General", "ovfl") => Some("Overflow occurred in computation."),
    ("General", "unfl") => Some("Underflow occurred in computation."),
    ("General", "indet") => Some("Indeterminate expression `1` encountered."),
    ("General", "infy") => Some("Infinite expression `1` encountered."),
    ("General", "string") => Some("String expected at position `1` in `2`."),
    ("General", "list") => Some("List expected at position `2` in `1`."),
    ("General", "int") => Some("Integer expected at position `2` in `1`."),
    ("General", "intm") => {
      Some("Machine-sized integer expected at position `2` in `1`.")
    }
    ("General", "intp") => {
      Some("Positive integer expected at position `2` in `1`.")
    }
    ("General", "intpm") => {
      Some("Positive machine-sized integer expected at position `2` in `1`.")
    }
    ("General", "normal") => {
      Some("Nonatomic expression expected at position `1` in `2`.")
    }
    ("General", "sym") => {
      Some("Argument `1` at position `2` is expected to be a symbol.")
    }
    ("General", "level") => {
      Some("Level specification `1` is not of the form n, {n} or {m, n}.")
    }
    ("General", "partw") => Some("Part `1` of `2` does not exist."),
    ("General", "wrsym") => Some("Symbol `1` is Protected."),
    ("General", "write") => Some("Tag `1` in `2` is Protected."),
    ("General", "tag") => {
      Some("Rule for `1` of `2` can only be attached to `3`.")
    }
    _ => None,
  }
}

// ─── BSplineFunction construction ──────────────────────────────────────
// Helpers that expand `BSplineFunction[points]` (a curve) or
// `BSplineFunction[array]` (a surface) into wolframscript's structured 9-arg
// representation. Evaluation of the resulting object lives in
// `function_application.rs`.

/// Is `e` a single control point, i.e. a list whose entries are all numbers?
fn bspline_is_point(e: &Expr) -> bool {
  matches!(e, Expr::List(coords)
    if !coords.is_empty()
      && coords
        .iter()
        .all(|c| crate::functions::math_ast::try_eval_to_f64(c).is_some()))
}

/// Convert a control point to a list of `Real` coordinates (for display).
fn bspline_point_to_real(e: &Expr) -> Expr {
  match e {
    Expr::List(coords) => Expr::List(
      coords
        .iter()
        .map(|c| {
          crate::functions::math_ast::try_eval_to_f64(c)
            .map_or_else(|| c.clone(), Expr::Real)
        })
        .collect(),
    ),
    _ => e.clone(),
  }
}

/// Clamped, uniform knot vector for `n` control points of degree `p`:
/// `p + 1` leading zeros, evenly-spaced interior knots, `p + 1` trailing ones.
fn bspline_clamped_knots(n: usize, p: usize) -> Vec<f64> {
  let mut knots = vec![0.0; p + 1];
  let segments = n - p; // interior knots = segments - 1
  for i in 1..segments {
    knots.push(i as f64 / segments as f64);
  }
  knots.extend(std::iter::repeat_n(1.0, p + 1));
  knots
}

fn bspline_real_list(values: &[f64]) -> Expr {
  Expr::List(values.iter().map(|&v| Expr::Real(v)).collect())
}

/// Is `e` a numeric scalar control value?
fn bspline_is_scalar(e: &Expr) -> bool {
  crate::functions::math_ast::try_eval_to_f64(e).is_some()
}

/// Convert a control value (a point or a bare number) to `Real`s.
fn bspline_value_to_real(e: &Expr) -> Expr {
  if bspline_is_scalar(e) {
    return crate::functions::math_ast::try_eval_to_f64(e)
      .map_or_else(|| e.clone(), Expr::Real);
  }
  bspline_point_to_real(e)
}

/// Per-dimension option value: a single value applies to every dimension, a
/// list gives one value per dimension.
fn bspline_per_dim<T: Clone>(
  value: &Expr,
  dim: usize,
  parse: impl Fn(&Expr) -> Option<T>,
) -> Option<Vec<T>> {
  match value {
    Expr::List(items) if items.len() == dim => {
      items.iter().map(&parse).collect()
    }
    Expr::List(_) => None,
    single => parse(single).map(|v| vec![v; dim]),
  }
}

/// Clamped, uniform knots for `n` control points of degree `p`, or the
/// periodic uniform knots of a closed spline whose `n` control points have
/// been wrapped by `p` extra points (`n` here is the wrapped count).
fn bspline_knots(n: usize, p: usize, closed: bool) -> Vec<f64> {
  if closed {
    let base = (n - p) as f64;
    (0..=(n + p))
      .map(|i| (i as f64 - p as f64) / base)
      .collect()
  } else {
    bspline_clamped_knots(n, p)
  }
}

/// Append the first `p` entries so the spline wraps around.
fn bspline_wrap(items: &[Expr], p: usize) -> Vec<Expr> {
  let mut out = items.to_vec();
  out.extend((0..p).map(|i| items[i % items.len()].clone()));
  out
}

/// Build the structured form for `BSplineFunction[top, d, opts]`. `top` is a
/// list of control values (a curve) or a grid of them (a surface); the values
/// are points or bare numbers (scalar-valued splines). `rest` holds an
/// optional leading parameter-dimension integer `d`, then options
/// (`SplineDegree`, `SplineClosed`; other options are accepted and ignored).
/// Returns `None` if the input is not understood, so the caller leaves the
/// call symbolic.
fn build_bspline_function(top: &[Expr], rest: &[Expr]) -> Option<Expr> {
  let (explicit_dim, opts) = match rest.first() {
    Some(Expr::Integer(d)) => (Some(*d as usize), &rest[1..]),
    _ => (None, rest),
  };
  let mut degree_opt: Option<&Expr> = None;
  let mut closed_opt: Option<&Expr> = None;
  let mut knots_opt: Option<&Expr> = None;
  for opt in opts {
    let Expr::Rule {
      pattern,
      replacement,
    } = opt
    else {
      return None;
    };
    match pattern.as_ref() {
      Expr::Identifier(n) if n == "SplineDegree" => {
        degree_opt = Some(replacement);
      }
      Expr::Identifier(n) if n == "SplineClosed" => {
        closed_opt = Some(replacement);
      }
      Expr::Identifier(n) if n == "SplineKnots" => {
        knots_opt = Some(replacement);
      }
      Expr::Identifier(n) if n == "Method" => {}
      _ => return None,
    }
  }

  let is_value = |e: &Expr| bspline_is_scalar(e) || bspline_is_point(e);
  let dim = match explicit_dim {
    Some(d @ (1 | 2)) => d,
    Some(_) => return None,
    None if top.iter().all(is_value) => 1,
    None => 2,
  };

  let degrees = match degree_opt {
    Some(v) => bspline_per_dim(v, dim, |e| match e {
      Expr::Integer(n) if *n >= 0 => Some(*n as usize),
      _ => None,
    })?,
    None => vec![3; dim],
  };
  let closed = match closed_opt {
    Some(v) => bspline_per_dim(v, dim, |e| match e {
      Expr::Identifier(n) if n == "True" => Some(true),
      Expr::Identifier(n) if n == "False" => Some(false),
      _ => None,
    })?,
    None => vec![false; dim],
  };

  // `SplineKnots -> {k1, k2}` (one numeric knot vector per direction, or a
  // bare vector for a curve) fixes the knots, and with them the degree:
  // `len - n - 1` for `n` control points.
  let explicit_knots: Option<Vec<Vec<f64>>> = match knots_opt {
    None => None,
    Some(Expr::String(s)) if s == "Clamped" => None,
    Some(v) => {
      let numeric = |e: &Expr| -> Option<Vec<f64>> {
        match e {
          Expr::List(ks) => ks
            .iter()
            .map(crate::functions::math_ast::try_eval_to_f64)
            .collect(),
          _ => None,
        }
      };
      let per_dim = match (dim, v) {
        (1, e) => vec![numeric(e)?],
        (_, Expr::List(items)) if items.len() == dim => {
          items.iter().map(numeric).collect::<Option<Vec<_>>>()?
        }
        _ => return None,
      };
      Some(per_dim)
    }
  };
  if explicit_knots.is_some() && closed.iter().any(|c| *c) {
    return None;
  }

  if dim == 1 {
    if !top.iter().all(is_value) {
      return None;
    }
    if let Some(ks) = &explicit_knots {
      let n = top.len();
      let p = ks[0].len().checked_sub(n + 1)?;
      let values: Vec<Expr> = top.iter().map(bspline_value_to_real).collect();
      return Some(bspline_structured(
        1,
        &[p],
        &closed,
        &[Expr::List(values.into())],
        &[ks[0].clone()],
      ));
    }
    let n = top.len();
    let p = if closed[0] {
      degrees[0].min(n)
    } else {
      degrees[0].min(n - 1)
    };
    let values: Vec<Expr> = top.iter().map(bspline_value_to_real).collect();
    let net = if closed[0] {
      bspline_wrap(&values, p)
    } else {
      values
    };
    let knots = bspline_knots(net.len(), p, closed[0]);
    return Some(bspline_structured(
      1,
      &[p],
      &closed,
      &[Expr::List(net.into())],
      &[knots],
    ));
  }

  // Surface: every element is a row of control values, all rows equal length.
  let rows: Vec<&[Expr]> = top
    .iter()
    .map(|row| match row {
      Expr::List(vals) if !vals.is_empty() && vals.iter().all(is_value) => {
        Some(vals.as_slice())
      }
      _ => None,
    })
    .collect::<Option<_>>()?;
  let n_u = rows.len();
  let n_v = rows[0].len();
  if rows.iter().any(|r| r.len() != n_v) {
    return None;
  }
  if let Some(ks) = &explicit_knots {
    let p_u = ks[0].len().checked_sub(n_u + 1)?;
    let p_v = ks[1].len().checked_sub(n_v + 1)?;
    let grid: Vec<Expr> = rows
      .iter()
      .map(|r| {
        Expr::List(
          r.iter()
            .map(bspline_value_to_real)
            .collect::<Vec<_>>()
            .into(),
        )
      })
      .collect();
    return Some(bspline_structured(
      2,
      &[p_u, p_v],
      &closed,
      &[Expr::List(grid.into())],
      &[ks[0].clone(), ks[1].clone()],
    ));
  }
  let p_u = if closed[0] {
    degrees[0].min(n_u)
  } else {
    degrees[0].min(n_u - 1)
  };
  let p_v = if closed[1] {
    degrees[1].min(n_v)
  } else {
    degrees[1].min(n_v - 1)
  };
  let mut grid: Vec<Expr> = rows
    .iter()
    .map(|r| {
      let row: Vec<Expr> = r.iter().map(bspline_value_to_real).collect();
      Expr::List(
        if closed[1] {
          bspline_wrap(&row, p_v)
        } else {
          row
        }
        .into(),
      )
    })
    .collect();
  if closed[0] {
    grid = bspline_wrap(&grid, p_u);
  }
  let knots_u = bspline_knots(grid.len(), p_u, closed[0]);
  let knots_v =
    bspline_knots(n_v + if closed[1] { p_v } else { 0 }, p_v, closed[1]);
  Some(bspline_structured(
    2,
    &[p_u, p_v],
    &closed,
    &[Expr::List(grid.into())],
    &[knots_u, knots_v],
  ))
}

/// Assemble the 9-argument structured `BSplineFunction[...]` expression.
fn bspline_structured(
  dim: usize,
  degrees: &[usize],
  closed: &[bool],
  net: &[Expr],
  knots: &[Vec<f64>],
) -> Expr {
  // The parameter domain runs from knot `p` to knot `n` of each direction
  // (`{0., 1.}` for the default knots).
  let ranges: Expr = Expr::List(
    (0..dim)
      .map(|d| {
        let k = &knots[d];
        let n = k.len().saturating_sub(degrees[d] + 1);
        let (lo, hi) = match (k.get(degrees[d]), k.get(n)) {
          (Some(&lo), Some(&hi)) => (lo, hi),
          _ => (0.0, 1.0),
        };
        Expr::List(vec![Expr::Real(lo), Expr::Real(hi)].into())
      })
      .collect(),
  );
  let degree_list: Expr =
    Expr::List(degrees.iter().map(|&d| Expr::Integer(d as i128)).collect());
  let closed: Expr = Expr::List(closed.iter().map(|&c| bool_expr(c)).collect());
  // Control nets can hold an image's worth of samples; shared lists make the
  // copies taken whenever the spline is applied or substituted into O(1).
  let mut net_slot: Vec<Expr> = net.to_vec();
  for slot in &mut net_slot {
    if let Expr::List(rows) = slot {
      for row in rows.iter_mut() {
        if let Expr::List(vals) = row {
          vals.share();
        }
      }
      rows.share();
    }
  }
  net_slot.push(id_expr("Automatic"));
  let knot_lists: Expr =
    Expr::List(knots.iter().map(|k| bspline_real_list(k)).collect());
  let zeros: Expr = Expr::List((0..dim).map(|_| Expr::Integer(0)).collect());
  call(
    "BSplineFunction",
    vec![
      Expr::Integer(dim as i128),
      ranges,
      degree_list,
      closed,
      Expr::List(net_slot.into()),
      knot_lists,
      zeros,
      id_expr("MachinePrecision"),
      str_expr("Unevaluated"),
    ],
  )
}

/// The `cell -> block` replacements of a 2D substitution system, keyed by the
/// cell's rendered form. Returns `None` unless every rule replaces a cell with
/// a non-empty rectangular block. Blocks may differ in size; whether they fit
/// together is for `ArrayFlatten` to decide.
fn two_d_substitution_blocks(
  rules: &[(Expr, Expr)],
) -> Option<Vec<(String, Expr)>> {
  let mut out: Vec<(String, Expr)> = Vec::new();
  for (from, to) in rules {
    let Expr::List(rows) = to else { return None };
    let mut width = None;
    for row in rows {
      let Expr::List(cells) = row else { return None };
      if cells.is_empty() || *width.get_or_insert(cells.len()) != cells.len() {
        return None;
      }
    }
    width?;
    out.push((expr_to_string(from), to.clone()));
  }
  (!out.is_empty()).then_some(out)
}

/// Collapse a `Piecewise` whose clause values are themselves `Piecewise` into
/// a single one: an inner clause survives under the conjunction of the two
/// conditions, and the inner default under the outer condition with every
/// inner condition negated. Conditions are put through `Reduce` so the merged
/// ranges come out as Wolfram writes them (`0 < x < 1` rather than
/// `x > 0 && x < 1`). Returns `None` when nothing is nested.
fn flatten_nested_piecewise(
  expr: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let as_piecewise = |e: &Expr| -> Option<(Vec<(Expr, Expr)>, Expr)> {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    if name != "Piecewise" || args.is_empty() || args.len() > 2 {
      return None;
    }
    let Expr::List(clauses) = &args[0] else {
      return None;
    };
    let mut out = Vec::with_capacity(clauses.len());
    for clause in clauses {
      let Expr::List(pair) = clause else {
        return None;
      };
      if pair.len() != 2 {
        return None;
      }
      out.push((pair[0].clone(), pair[1].clone()));
    }
    Some((out, args.get(1).cloned().unwrap_or(Expr::Integer(0))))
  };

  let Some((clauses, default)) = as_piecewise(expr) else {
    return Ok(None);
  };
  if !clauses.iter().any(|(v, _)| as_piecewise(v).is_some()) {
    return Ok(None);
  }

  let and = |parts: Vec<Expr>| -> Expr {
    if parts.len() == 1 {
      parts.into_iter().next().unwrap()
    } else {
      call("And", parts)
    }
  };
  let not = |c: &Expr| call1("Not", c.clone());

  let mut merged: Vec<(Expr, Expr)> = Vec::new();
  for (value, cond) in clauses {
    match as_piecewise(&value) {
      Some((inner, inner_default)) => {
        let mut negated = vec![cond.clone()];
        for (iv, ic) in &inner {
          merged.push((iv.clone(), and(vec![cond.clone(), ic.clone()])));
          negated.push(not(ic));
        }
        merged.push((inner_default, and(negated)));
      }
      None => merged.push((value, cond)),
    }
  }

  // Reduce each condition over its own free variables, dropping the clauses
  // that turn out to be unreachable.
  let mut simplified: Vec<Expr> = Vec::new();
  for (value, cond) in merged {
    let mut vars = Vec::new();
    collect_condition_symbols(&cond, &mut vars);
    let reduced = if vars.is_empty() {
      cond.clone()
    } else {
      evaluate_expr_to_expr(&call(
        "Reduce",
        vec![cond.clone(), Expr::List(vars.into())],
      ))
      .unwrap_or_else(|_| cond.clone())
    };
    if matches!(&reduced, Expr::Identifier(b) if b == "False") {
      continue;
    }
    simplified.push(Expr::List(vec![value, reduced].into()));
  }

  Ok(Some(evaluate_expr_to_expr(&call(
    "Piecewise",
    vec![Expr::List(simplified.into()), default],
  ))?))
}

/// Free symbols of a Piecewise condition, in first-appearance order, so it can
/// be handed to `Reduce`. Built-in constants and the booleans are skipped.
fn collect_condition_symbols(expr: &Expr, out: &mut Vec<Expr>) {
  if let Expr::Identifier(name) = expr {
    if matches!(
      name.as_str(),
      "True" | "False" | "Pi" | "E" | "I" | "Infinity" | "Indeterminate"
    ) {
      return;
    }
    if !out
      .iter()
      .any(|v| matches!(v, Expr::Identifier(n) if n == name))
    {
      out.push(expr.clone());
    }
    return;
  }
  match expr {
    Expr::Comparison { operands, .. } => {
      for o in operands {
        collect_condition_symbols(o, out);
      }
    }
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_condition_symbols(a, out);
      }
    }
    Expr::List(items) => {
      for i in items {
        collect_condition_symbols(i, out);
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      collect_condition_symbols(left, out);
      collect_condition_symbols(right, out);
    }
    Expr::UnaryOp { operand, .. } => collect_condition_symbols(operand, out),
    _ => {}
  }
}

/// Resolve the `/;` guards a definition's body evaluated to. `body /; test`
/// gives `Condition[body, test]`; a rule wrapped twice — the way Rubi's
/// step display does it, `(rhs /; cond) /; SimplifyFlag` — gives a nested
/// one. Each guard is tested in turn, outermost first; the body inside a
/// passing guard is evaluated, and a failing guard means the definition
/// does not apply (`None`).
fn unwrap_condition_guards(
  mut value: Expr,
) -> Result<Option<Expr>, InterpreterError> {
  loop {
    let Expr::FunctionCall { name, args } = &value else {
      return Ok(Some(value));
    };
    if name != "Condition" || args.len() != 2 {
      return Ok(Some(value));
    }
    match evaluate_expr_to_expr(&args[1])? {
      Expr::Identifier(ref s) if s == "True" => {
        value = crate::evaluator::take_return(evaluate_expr_to_expr(&args[0])?);
      }
      _ => return Ok(None),
    }
  }
}

/// The `Combinatorica\`` spelling of a graph function that the loaded
/// package makes available under its bare name.
fn combinatorica_graph_name(name: &str) -> &'static str {
  match name {
    "FromUnorderedPairs" => "Combinatorica`FromUnorderedPairs",
    "FromOrderedPairs" => "Combinatorica`FromOrderedPairs",
    "SetGraphOptions" => "Combinatorica`SetGraphOptions",
    "ToAdjacencyLists" => "Combinatorica`ToAdjacencyLists",
    "BreadthFirstTraversal" => "Combinatorica`BreadthFirstTraversal",
    "V" => "Combinatorica`V",
    "Neighborhood" => "Combinatorica`Neighborhood",
    "IsomorphicQ" => "Combinatorica`IsomorphicQ",
    "SpringEmbedding" => "Combinatorica`SpringEmbedding",
    "DegreeSequence" => "Combinatorica`DegreeSequence",
    "ToUnorderedPairs" => "Combinatorica`ToUnorderedPairs",
    "ConnectedComponents" => "Combinatorica`ConnectedComponents",
    "ToAdjacencyMatrix" => "Combinatorica`ToAdjacencyMatrix",
    "IncidenceMatrix" => "Combinatorica`IncidenceMatrix",
    "Edges" => "Combinatorica`Edges",
    "M" => "Combinatorica`M",
    "ShowGraph" => "Combinatorica`ShowGraph",
    "ShowLabeledGraph" => "Combinatorica`ShowLabeledGraph",
    "DeleteEdges" => "Combinatorica`DeleteEdges",
    "AddEdges" => "Combinatorica`AddEdges",
    "AllPairsShortestPath" => "Combinatorica`AllPairsShortestPath",
    "Vertices" => "Combinatorica`Vertices",
    _ => "Combinatorica`ShortestPath",
  }
}

/// Trees are drawn in layers growing down from vertex 1 unless the caller
/// picked a `GraphLayout` of their own.
/// `Graph[vertices, edges, {GraphLayout -> layout}]`: a named graph with
/// the embedding Wolfram gives it.
fn graph_with_layout(
  vertices: Vec<Expr>,
  edges: Vec<Expr>,
  layout: Expr,
) -> Expr {
  call(
    "Graph",
    vec![
      Expr::List(vertices.into()),
      Expr::List(edges.into()),
      Expr::List(vec![rule_expr(id_expr("GraphLayout"), layout)].into()),
    ],
  )
}

/// `{"VertexLayout" -> layout, "PackingLayout" -> None}`.
fn unpacked_layout(layout: Expr) -> Expr {
  Expr::List(
    vec![
      rule_expr(str_expr("VertexLayout"), layout),
      rule_expr(str_expr("PackingLayout"), id_expr("None")),
    ]
    .into(),
  )
}

/// `{name, key -> value}`: a layout with one sub-option.
fn layout_with(name: &str, key: &str, value: Expr) -> Expr {
  Expr::List(vec![str_expr(name), rule_expr(str_expr(key), value)].into())
}

fn int_list(values: &[usize]) -> Expr {
  Expr::List(values.iter().map(|&v| Expr::Integer(v as i128)).collect())
}

fn push_tree_layout(graph_args: &mut Vec<Expr>, options: &[Expr]) {
  let has_layout = options.iter().any(|o| {
    crate::evaluator::dispatch::list_operations::as_rule(o).is_some_and(
      |(p, _)| matches!(p, Expr::Identifier(n) if n == "GraphLayout"),
    )
  });
  if has_layout {
    return;
  }
  graph_args.push(Expr::Rule {
    pattern: Box::new(Expr::Identifier("GraphLayout".to_string())),
    replacement: Box::new(Expr::List(
      vec![
        Expr::String("LayeredEmbedding".to_string()),
        Expr::Rule {
          pattern: Box::new(Expr::String("RootVertex".to_string())),
          replacement: Box::new(Expr::Integer(1)),
        },
      ]
      .into(),
    )),
  });
}

/// Cox-de Boor recursion on `Expr` knots, so exact knots and an exact
/// parameter give an exact basis value. Span membership is decided on the
/// numeric values; the final non-empty span includes its right end.
fn bspline_basis_exact(
  i: usize,
  k: usize,
  x: &Expr,
  xf: f64,
  knots: &[Expr],
  kf: &[f64],
) -> Result<Expr, InterpreterError> {
  use crate::functions::math_ast::{plus_ast, times_ast};
  if k == 0 {
    let last = kf[kf.len() - 1];
    let inside = kf[i] <= xf && xf < kf[i + 1];
    let at_end = xf == last && kf[i] < kf[i + 1] && kf[i + 1] == last;
    return Ok(Expr::Integer(i128::from(inside || at_end)));
  }
  let mut terms = Vec::new();
  for (lo, hi, shift) in [(i, i + k, 0usize), (i + 1, i + k + 1, 1usize)] {
    let denom = kf[hi] - kf[lo];
    if denom <= 0.0 {
      continue;
    }
    let basis = bspline_basis_exact(i + shift, k - 1, x, xf, knots, kf)?;
    if matches!(basis, Expr::Integer(0)) {
      continue;
    }
    // Rising edge: (x - u_lo) / (u_hi - u_lo); falling edge: (u_hi - x) / (...)
    let numer = if shift == 0 {
      plus_ast(&[
        x.clone(),
        times_ast(&[Expr::Integer(-1), knots[lo].clone()])?,
      ])?
    } else {
      plus_ast(&[
        knots[hi].clone(),
        times_ast(&[Expr::Integer(-1), x.clone()])?,
      ])?
    };
    let span = plus_ast(&[
      knots[hi].clone(),
      times_ast(&[Expr::Integer(-1), knots[lo].clone()])?,
    ])?;
    let inv = call("Power", vec![span, Expr::Integer(-1)]);
    terms.push(times_ast(&[numer, inv, basis])?);
  }
  if terms.is_empty() {
    return Ok(Expr::Integer(0));
  }
  plus_ast(&terms)
}

/// Whether a literal slot of an overload (the `_dv<i> === literal` condition
/// of slot `i`) is given an argument that differs from its literal, with the
/// arguments taken in the order of the slots.
fn literal_slot_mismatch(conditions: &[Option<Expr>], args: &[Expr]) -> bool {
  conditions
    .iter()
    .zip(args)
    .enumerate()
    .any(|(i, (cond, arg))| {
      if let Some(Expr::Comparison {
        operands,
        operators,
      }) = cond
        && let [Expr::Identifier(slot), literal] = operands.as_slice()
        && matches!(operators.as_slice(), [ComparisonOp::SameQ])
        && slot.strip_prefix("_dv").and_then(|n| n.parse().ok()) == Some(i)
      {
        !crate::functions::boolean_ast::same_q_pair(arg, literal)
      } else {
        false
      }
    })
}

/// The user-defined rules of `name` tried on `args` in order; the value of
/// the first that matches. `try_orders` also tries every order of the
/// arguments (an Orderless head).
fn apply_user_overloads(
  name: &str,
  args: &[Expr],
  overloads: &[crate::evaluator::stored_rule::StoredRule],
  inline_opts_overloads: Option<&Vec<Option<Vec<Expr>>>>,
  has_orderless: bool,
) -> Result<Option<Expr>, InterpreterError> {
  let inline_opts_overloads = inline_opts_overloads.cloned();
  {
    for (
      overload_idx,
      (params, conditions, param_defaults, param_heads, blank_types, body_expr),
    ) in overloads
      .iter()
      .map(crate::evaluator::stored_rule::StoredRule::parts)
      .enumerate()
    {
      // Check if any parameter is a sequence pattern (BlankSequence/BlankNullSequence)
      let has_sequence_param = blank_types.iter().any(|&bt| bt >= 2);

      if has_sequence_param {
        // Variable-length argument matching for BlankSequence/BlankNullSequence
        // Count minimum required arguments: Blank=1, BlankSequence=1, BlankNullSequence=0
        let min_args: usize = blank_types
          .iter()
          .zip(param_defaults.iter())
          .map(|(&bt, d)| {
            // Optional params and BlankNullSequence (bt == 3) match zero
            // arguments; Blank and BlankSequence need at least one.
            usize::from(!(d.is_some() || bt == 3))
          })
          .sum();
        if args.len() < min_args {
          continue;
        }

        // Distribute args to params using backtracking for sequence patterns
        let repeat_names = repeat_check_names(params, conditions);
        let distribution = distribute_args_to_params(
          args,
          &repeat_names,
          blank_types,
          param_heads,
          param_defaults,
          0,
          &[],
        );
        let mut effective_args = match distribution {
          Some(dist) => {
            // Validate OptionsPattern slots: every arg landing in an
            // `__opts<i>` parameter must be a `Rule` / `RuleDelayed`, or
            // an arbitrarily nested `List` / `Sequence` of those (e.g.
            // `f[x, {n -> 4}]` and `f[x, {{{n -> 4}}}]` both bind a
            // single option). Without this check `r[arg_., OptionsPattern
            // [r]] := …` would accept `r[a, b]` (binding `__opts` to
            // `b`), but wolframscript leaves that call unevaluated since
            // `b` isn't an option container.
            fn is_option_container(e: &Expr) -> bool {
              match e {
                Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
                Expr::List(items) => items.iter().all(is_option_container),
                Expr::FunctionCall { name, args } if name == "Sequence" => {
                  args.iter().all(is_option_container)
                }
                _ => false,
              }
            }
            let mut opts_ok = true;
            for (i, param_args) in dist.iter().enumerate() {
              if params[i].starts_with("__opts")
                && !param_args.iter().all(is_option_container)
              {
                opts_ok = false;
                break;
              }
            }
            if !opts_ok {
              continue;
            }
            let mut eff = Vec::with_capacity(params.len());
            for (i, param_args) in dist.iter().enumerate() {
              if blank_types[i] >= 2 {
                if param_args.len() == 1 {
                  eff.push(param_args[0].clone());
                } else {
                  eff.push(call("Sequence", param_args.clone()));
                }
              } else if param_args.is_empty() {
                // Must be a default param
                match param_defaults[i].as_ref().and_then(resolve_param_default)
                {
                  Some(default) => eff.push(default),
                  None => break,
                }
              } else {
                eff.push(param_args[0].clone());
              }
            }
            if eff.len() != params.len() {
              continue;
            }
            eff
          }
          None => continue,
        };

        // A non-linear pattern (`f[i_, i_]`) only matches when its repeated
        // slots receive the same argument.
        if !crate::evaluator::pattern_matching::repeated_params_agree(
          params,
          &effective_args,
        ) {
          continue;
        }

        // Check conditions
        let mut conditions_met = true;
        let mut structural_bindings: Vec<(String, Expr)> = Vec::new();
        for cond_expr in conditions.iter().flatten() {
          if let Expr::FunctionCall {
            name: marker_name,
            args: marker_args,
          } = cond_expr
            && marker_name == "__StructuralPattern__"
            && marker_args.len() == 2
            && let Expr::Identifier(param_name) = &marker_args[0]
          {
            let pattern = &marker_args[1];
            if let Some(idx) = params.iter().position(|p| p == param_name) {
              if idx < effective_args.len() {
                // Canonicalize the expression to match the canonical pattern form
                let canonical_arg =
                  crate::evaluator::assignment::canonicalize_divide_in_expr(
                    &effective_args[idx],
                  );
                // Push positional parameter bindings as context so inner
                // Orderless matching can check compatibility (e.g. x_Symbol=r).
                let mut positional_ctx: Vec<(String, Expr)> = Vec::new();
                for (pi, param) in params.iter().enumerate() {
                  if pi == idx
                    || pi >= effective_args.len()
                    || param.starts_with("__sp")
                    || param.starts_with("_dv")
                  {
                    continue;
                  }
                  positional_ctx
                    .push((param.clone(), effective_args[pi].clone()));
                }
                // So do the bindings of the structural slots matched
                // before, so a repeated name (`h[{x_, y_}, y_ | x_]`) is one
                // variable.
                positional_ctx.extend(structural_bindings.iter().cloned());
                crate::evaluator::pattern_matching::push_match_context(
                  &positional_ctx,
                );
                let match_result = structural_slot_match(
                  &canonical_arg,
                  pattern,
                  blank_types[idx] >= 2,
                );
                crate::evaluator::pattern_matching::pop_match_context();
                if let Some(bindings) = match_result {
                  // Check consistency: structural bindings must not conflict
                  // with positional parameter bindings (skip the structural
                  // param itself and synthetic names)
                  let mut check = bindings.clone();
                  let mut consistent = true;
                  for (pi, param) in params.iter().enumerate() {
                    if pi == idx
                      || pi >= effective_args.len()
                      || param.starts_with("__sp")
                      || param.starts_with("_dv")
                    {
                      continue;
                    }
                    if !crate::evaluator::pattern_matching::merge_bindings(
                      &mut check,
                      vec![(param.clone(), effective_args[pi].clone())],
                    ) {
                      consistent = false;
                      break;
                    }
                  }
                  if !consistent {
                    conditions_met = false;
                    break;
                  }
                  // A name repeated across structural slots (`f[g[i_], g[i_]]`)
                  // must take the same value in each.
                  if !crate::evaluator::pattern_matching::merge_bindings(
                    &mut structural_bindings,
                    bindings,
                  ) {
                    conditions_met = false;
                    break;
                  }
                } else {
                  conditions_met = false;
                  break;
                }
              } else {
                conditions_met = false;
                break;
              }
            }
            continue;
          }
          // Build combined bindings for simultaneous substitution
          let mut all_bindings: Vec<(&str, &Expr)> = Vec::new();
          for (param, arg) in params.iter().zip(effective_args.iter()) {
            all_bindings.push((param.as_str(), arg));
          }
          for (bind_name, bind_val) in &structural_bindings {
            all_bindings.push((bind_name.as_str(), bind_val));
          }
          let substituted_cond = crate::syntax::substitute_pattern_bindings(
            cond_expr,
            &all_bindings,
          );
          match eval_dispatch_condition(
            cond_expr,
            &all_bindings,
            &substituted_cond,
          ) {
            Ok(Expr::Identifier(ref s)) if s == "True" => {}
            _ => {
              conditions_met = false;
              break;
            }
          }
        }
        if !conditions_met {
          continue;
        }
        // Substitute and evaluate body — use simultaneous substitution
        // to prevent parameter values from leaking into other arguments
        promote_lists_for_substitution(&mut effective_args);
        let substituted = {
          let mut all_bindings: Vec<(&str, &Expr)> = Vec::new();
          for (param, arg) in params.iter().zip(effective_args.iter()) {
            all_bindings.push((param.as_str(), arg));
          }
          for (bind_name, bind_val) in &structural_bindings {
            all_bindings.push((bind_name.as_str(), bind_val));
          }
          crate::syntax::substitute_pattern_bindings(body_expr, &all_bindings)
        };
        // Push option context if this overload uses OptionsPattern
        let inline_opts = inline_opts_overloads
          .as_ref()
          .and_then(|v| v.get(overload_idx))
          .and_then(|o| o.as_ref());
        // Below the frame of a top-level `OptionsPattern` slot, so that
        // frame pops first.
        let _nested_options = NestedOptionFrame::push(&structural_bindings);
        let opt_bindings =
          collect_option_bindings(name, params, &effective_args, inline_opts);
        if let Some(ref bindings) = opt_bindings {
          crate::OPTION_VALUE_CONTEXT.with(|ctx| {
            ctx.borrow_mut().push((name.to_string(), bindings.clone()));
          });
        }
        if is_identity_rewrite(name, args, &substituted) {
          // The rule rewrites the call to itself (`g[x_] := g[x]`), which
          // only `$IterationLimit` stops.
          if opt_bindings.is_some() {
            crate::OPTION_VALUE_CONTEXT.with(|ctx| {
              ctx.borrow_mut().pop();
            });
          }
          // A literal rule (every slot a `_dvN` literal) is a fixed point.
          let literal = structural_bindings.is_empty()
            && params.iter().all(|p| p.starts_with("_dv"));
          return Ok(Some(if literal {
            substituted
          } else {
            iteration_limit_exceeded()
          }));
        }
        let mut body = substituted;
        let result = loop {
          match evaluate_expr_to_expr_inner(&body) {
            Err(InterpreterError::TailCall(next)) => body = *next,
            result => break result,
          }
        };
        // A `Return[val]` that reaches the definition gives it its value.
        let result = result.map(crate::evaluator::take_return);
        // Pop option context
        if opt_bindings.is_some() {
          crate::OPTION_VALUE_CONTEXT.with(|ctx| {
            ctx.borrow_mut().pop();
          });
        }
        // If the body returned Condition[expr, test], evaluate the test
        // as a guard: True → return expr, otherwise this overload fails.
        {
          let value = result?;
          match unwrap_condition_guards(value)? {
            Some(value) => return Ok(Some(value)),
            None => continue, // condition not met, try next overload
          }
        }
      }

      // Count required params (those without defaults)
      let required_count =
        param_defaults.iter().filter(|d| d.is_none()).count();
      let total_count = params.len();

      // Accept if required_count <= args.len() <= total_count
      if args.len() < required_count || args.len() > total_count {
        continue;
      }

      // A literal slot (`f[a, 2] = …`) that the argument in its position
      // does not equal rules the overload out before anything is cloned or
      // bound: a head with thousands of literal definitions (the saved
      // `Subscript[…] = …` rules of a notebook) is otherwise scanned at
      // full cost on every call.
      let permutes = has_orderless && (2..=6).contains(&args.len());
      if !permutes
        && args.len() == total_count
        && literal_slot_mismatch(conditions, args)
      {
        continue;
      }

      // For Orderless functions, try different argument orderings when conditions
      // involve literal matching (SameQ). Generate permutations for small arg counts.
      let arg_orderings: Vec<Vec<Expr>> =
        if has_orderless && args.len() >= 2 && args.len() <= 6 {
          let mut perms = Vec::new();
          let mut indices: Vec<usize> = (0..args.len()).collect();
          loop {
            perms.push(indices.iter().map(|&i| args[i].clone()).collect());
            // Next permutation (Heap's algorithm inline)
            if !next_permutation(&mut indices) {
              break;
            }
          }
          perms
        } else {
          vec![args.to_vec()]
        };

      for perm_args in &arg_orderings {
        // Build the effective argument list by matching provided args to params.
        // Optional params are filled left-to-right; when there are fewer args than params,
        // optional params use their defaults starting from the leftmost optional param.
        let mut effective_args = if perm_args.len() == total_count {
          // All params provided - check head constraints
          let mut head_ok = true;
          for (i, arg) in perm_args.iter().enumerate() {
            if let Some(head) = &param_heads[i]
              && !crate::evaluator::pattern_matching::head_constraint_matches(
                &get_expr_head(arg),
                head,
              )
            {
              head_ok = false;
              break;
            }
          }
          if !head_ok {
            continue;
          }
          perm_args.clone()
        } else {
          // Fewer args than params - fill optional params with defaults
          let num_optional_to_default = total_count - perm_args.len();
          let mut effective = Vec::with_capacity(total_count);
          let mut arg_idx = 0;
          let mut defaults_used = 0;

          for i in 0..total_count {
            if param_defaults[i].is_some()
              && defaults_used < num_optional_to_default
            {
              let remaining_args = perm_args.len() - arg_idx;
              let remaining_required: usize = param_defaults[i + 1..]
                .iter()
                .filter(|d| d.is_none())
                .count();
              // An optional slot takes its default when there is nothing
              // left for it, or when the next argument does not fit — by
              // head, or by the pattern the slot records for itself.
              // `f[t_, p : _Symbol?TypeQ : Base, rest_List : {}]` called as
              // `f[t, {…}]` has to skip `p` rather than force `{…}` into it.
              let arg_fits = |arg: &Expr| {
                if let Some(head) = &param_heads[i]
                  && !crate::evaluator::pattern_matching::head_constraint_matches(&get_expr_head(arg), head)
                {
                  return false;
                }
                match conditions[i].as_ref() {
                  Some(Expr::FunctionCall {
                    name: marker,
                    args: marker_args,
                  }) if marker == "__StructuralPattern__"
                    && marker_args.len() == 2 =>
                  {
                    crate::evaluator::pattern_matching::match_pattern(
                      arg,
                      &marker_args[1],
                    )
                    .is_some()
                  }
                  _ => true,
                }
              };
              let should_default = remaining_args <= remaining_required
                || (arg_idx < perm_args.len()
                  && !arg_fits(&perm_args[arg_idx]));

              if should_default {
                let Some(resolved) =
                  param_defaults[i].as_ref().and_then(resolve_param_default)
                else {
                  break;
                };
                effective.push(resolved);
                defaults_used += 1;
              } else if arg_idx < perm_args.len() {
                if let Some(head) = &param_heads[i]
                  && !crate::evaluator::pattern_matching::head_constraint_matches(&get_expr_head(&perm_args[arg_idx]), head)
                {
                  break;
                }
                effective.push(perm_args[arg_idx].clone());
                arg_idx += 1;
              }
            } else if arg_idx < perm_args.len() {
              if let Some(head) = &param_heads[i]
                && !crate::evaluator::pattern_matching::head_constraint_matches(
                  &get_expr_head(&perm_args[arg_idx]),
                  head,
                )
              {
                break;
              }
              effective.push(perm_args[arg_idx].clone());
              arg_idx += 1;
            }
          }

          if effective.len() != total_count {
            continue; // this permutation doesn't match
          }
          effective
        };

        // A non-linear pattern (`f[i_, i_]`) only matches when its repeated
        // slots receive the same argument.
        if !crate::evaluator::pattern_matching::repeated_params_agree(
          params,
          &effective_args,
        ) {
          continue;
        }

        // Check all conditions (if any) by substituting params with args and evaluating
        let mut conditions_met = true;
        // Collect bindings from structural pattern matches for body substitution
        let mut structural_bindings: Vec<(String, Expr)> = Vec::new();
        // An Orderless argument can satisfy a structural pattern in more than
        // one way, and the rule's guard may accept only some of them:
        // `f[u_*x_] := … /; x > 0` has to read `3 q` as `u -> q, x -> 3`. The
        // matcher commits to a single reading, so when the guard turns that
        // one down, offer it the other orderings before giving up on the rule.
        // Reading 0 is the argument exactly as it stands, so a rule that fired
        // before still fires the same way, on the same binding.
        let readings =
          orderless_reading_count(conditions, params, &effective_args);
        for reading in 0..readings {
          conditions_met = true;
          structural_bindings.clear();
          for cond_expr in conditions.iter().flatten() {
            // Check for __StructuralPattern__ marker — use match_pattern instead of eval
            if let Expr::FunctionCall {
              name: marker_name,
              args: marker_args,
            } = cond_expr
              && marker_name == "__StructuralPattern__"
              && marker_args.len() == 2
              && let Expr::Identifier(param_name) = &marker_args[0]
            {
              let pattern = &marker_args[1];
              // Find the effective arg for this structural param
              if let Some(idx) = params.iter().position(|p| p == param_name) {
                if idx < effective_args.len() {
                  // Canonicalize the expression to match the canonical pattern form
                  // (e.g., BinaryOp::Divide → Times[..., Power[..., -1]])
                  let reread =
                    nth_orderless_reading(&effective_args[idx], reading);
                  let canonical_arg =
                    crate::evaluator::assignment::canonicalize_divide_in_expr(
                      &reread,
                    );
                  // Push positional parameter bindings as context so inner
                  // Orderless matching can check compatibility.
                  let mut positional_ctx: Vec<(String, Expr)> = Vec::new();
                  for (pi, param) in params.iter().enumerate() {
                    if pi == idx
                      || pi >= effective_args.len()
                      || param.starts_with("__sp")
                      || param.starts_with("_dv")
                    {
                      continue;
                    }
                    positional_ctx
                      .push((param.clone(), effective_args[pi].clone()));
                  }
                  // So do the bindings of the structural slots matched
                  // before, so a repeated name (`h[{x_, y_}, y_ | x_]`) is
                  // one variable.
                  positional_ctx.extend(structural_bindings.iter().cloned());
                  crate::evaluator::pattern_matching::push_match_context(
                    &positional_ctx,
                  );
                  let match_result = structural_slot_match(
                    &canonical_arg,
                    pattern,
                    blank_types[idx] >= 2,
                  );
                  crate::evaluator::pattern_matching::pop_match_context();
                  if let Some(bindings) = match_result {
                    // Check consistency: structural bindings must not conflict
                    // with positional parameter bindings (skip the structural
                    // param itself and synthetic names)
                    let mut check = bindings.clone();
                    let mut consistent = true;
                    for (pi, param) in params.iter().enumerate() {
                      if pi == idx
                        || pi >= effective_args.len()
                        || param.starts_with("__sp")
                        || param.starts_with("_dv")
                      {
                        continue;
                      }
                      if !crate::evaluator::pattern_matching::merge_bindings(
                        &mut check,
                        vec![(param.clone(), effective_args[pi].clone())],
                      ) {
                        consistent = false;
                        break;
                      }
                    }
                    if !consistent {
                      conditions_met = false;
                      break;
                    }
                    // A name repeated across structural slots (`f[g[i_], g[i_]]`)
                    // must take the same value in each.
                    if !crate::evaluator::pattern_matching::merge_bindings(
                      &mut structural_bindings,
                      bindings,
                    ) {
                      conditions_met = false;
                      break;
                    }
                  } else {
                    conditions_met = false;
                    break;
                  }
                } else {
                  conditions_met = false;
                  break;
                }
              }
              continue;
            }
            // Build combined bindings for simultaneous substitution
            let mut all_bindings: Vec<(&str, &Expr)> = Vec::new();
            for (param, arg) in params.iter().zip(effective_args.iter()) {
              all_bindings.push((param.as_str(), arg));
            }
            for (bind_name, bind_val) in &structural_bindings {
              all_bindings.push((bind_name.as_str(), bind_val));
            }
            let substituted_cond = crate::syntax::substitute_pattern_bindings(
              cond_expr,
              &all_bindings,
            );
            // Evaluate the condition - it must return True. A `?test` whose
            // test is a pure function can be stored as a FunctionCall whose
            // head is the function's *string form* (e.g. `#1 > 0 & [arg]`),
            // which doesn't reduce as a call; if the direct evaluation leaves
            // it unapplied, re-parse the string form (which yields a proper
            // application) and evaluate that — same approach MatchQ uses.
            let mut cond_ok = matches!(
              eval_dispatch_condition(
                cond_expr,
                &all_bindings,
                &substituted_cond
              ),
              Ok(Expr::Identifier(ref s)) if s == "True"
            );
            if !cond_ok
              && matches!(&substituted_cond, Expr::FunctionCall { name, .. }
              if !is_identifier_like(name))
            {
              cond_ok = matches!(
                crate::interpret(&expr_to_string(
                  &substituted_cond
                )),
                Ok(ref s) if s == "True"
              );
            }
            if !cond_ok {
              conditions_met = false;
              break;
            }
          }
          if conditions_met {
            break;
          }
        }
        if !conditions_met {
          continue; // try next permutation (or next overload if no more permutations)
        }
        // All conditions met - substitute parameters with arguments and evaluate body
        // Use simultaneous substitution to prevent variable name leakage
        promote_lists_for_substitution(&mut effective_args);
        let substituted = {
          let mut all_bindings: Vec<(&str, &Expr)> = Vec::new();
          for (param, arg) in params.iter().zip(effective_args.iter()) {
            all_bindings.push((param.as_str(), arg));
          }
          for (bind_name, bind_val) in &structural_bindings {
            all_bindings.push((bind_name.as_str(), bind_val));
          }
          crate::syntax::substitute_pattern_bindings(body_expr, &all_bindings)
        };
        // Push option context if this overload uses OptionsPattern
        let inline_opts2 = inline_opts_overloads
          .as_ref()
          .and_then(|v| v.get(overload_idx))
          .and_then(|o| o.as_ref());
        // Below the frame of a top-level `OptionsPattern` slot, so that
        // frame pops first.
        let _nested_options = NestedOptionFrame::push(&structural_bindings);
        let opt_bindings =
          collect_option_bindings(name, params, &effective_args, inline_opts2);
        if let Some(ref bindings) = opt_bindings {
          crate::OPTION_VALUE_CONTEXT.with(|ctx| {
            ctx.borrow_mut().push((name.to_string(), bindings.clone()));
          });
        }
        if is_identity_rewrite(name, args, &substituted) {
          // The rule rewrites the call to itself (`g[x_] := g[x]`), which
          // only `$IterationLimit` stops.
          if opt_bindings.is_some() {
            crate::OPTION_VALUE_CONTEXT.with(|ctx| {
              ctx.borrow_mut().pop();
            });
          }
          // A literal rule (every slot a `_dvN` literal) is a fixed point.
          let literal = structural_bindings.is_empty()
            && params.iter().all(|p| p.starts_with("_dv"));
          return Ok(Some(if literal {
            substituted
          } else {
            iteration_limit_exceeded()
          }));
        }
        let mut body = substituted;
        let result = loop {
          match evaluate_expr_to_expr_inner(&body) {
            Err(InterpreterError::TailCall(next)) => body = *next,
            result => break result,
          }
        };
        // A `Return[val]` that reaches the definition gives it its value.
        let result = result.map(crate::evaluator::take_return);
        // Pop option context
        if opt_bindings.is_some() {
          crate::OPTION_VALUE_CONTEXT.with(|ctx| {
            ctx.borrow_mut().pop();
          });
        }
        // If the body returned Condition[expr, test], evaluate the test
        // as a guard: True → return expr, otherwise this overload fails.
        {
          let value = result?;
          if let Some(value) = unwrap_condition_guards(value)? {
            return Ok(Some(value));
          }
          // condition not met, try next permutation
        }
      } // end permutation loop
      // No permutation matched; fall through to the next overload.
    }
  }
  Ok(None)
}

/// A Flat and Orderless head's rules applied to a selection of its
/// arguments: the first ordered selection, of the size of a fixed-arity
/// rule, that one of the rules matches is replaced by the rule's value and
/// the call is evaluated again with the remaining arguments.
fn apply_user_overloads_to_subsets(
  name: &str,
  args: &[Expr],
  overloads: &[crate::evaluator::stored_rule::StoredRule],
  inline_opts_overloads: Option<&Vec<Option<Vec<Expr>>>>,
) -> Result<Option<Expr>, InterpreterError> {
  let flat_orderless = |attr| {
    get_builtin_attributes(name).contains(attr)
      || crate::func_attrs_contains(name, attr)
  };
  if args.len() < 3
    || !flat_orderless(Attributes::Flat)
    || !flat_orderless(Attributes::Orderless)
  {
    return Ok(None);
  }
  let mut arities: Vec<usize> = overloads
    .iter()
    .map(crate::evaluator::stored_rule::StoredRule::parts)
    .filter(|(params, _, defaults, _, blank_types, _)| {
      blank_types.iter().all(|&bt| bt < 2)
        && defaults.iter().all(Option::is_none)
        && params.len() >= 2
        && params.len() < args.len()
    })
    .map(|(params, ..)| params.len())
    .collect();
  arities.sort_unstable();
  arities.dedup();
  for k in arities {
    // Ordered selections of k of the n arguments, bounded so a long sum
    // does not explode.
    let mut chosen: Vec<usize> = Vec::with_capacity(k);
    let mut tried = 0usize;
    fn next_selection(chosen: &mut Vec<usize>, n: usize, k: usize) -> bool {
      // Advance `chosen` to the next k-permutation of 0..n in
      // lexicographic order.
      if chosen.len() == k {
        // Increment the last position.
        while let Some(last) = chosen.pop() {
          let mut next = last + 1;
          while next < n && chosen.contains(&next) {
            next += 1;
          }
          if next < n {
            chosen.push(next);
            break;
          }
        }
        if chosen.is_empty() {
          return false;
        }
      }
      while chosen.len() < k {
        let mut next = 0;
        while chosen.contains(&next) {
          next += 1;
        }
        if next >= n {
          return false;
        }
        chosen.push(next);
      }
      true
    }
    let n = args.len();
    while next_selection(&mut chosen, n, k) {
      tried += 1;
      if tried > 5000 {
        break;
      }
      let selected: Vec<Expr> =
        chosen.iter().map(|&i| args[i].clone()).collect();
      if let Some(value) = apply_user_overloads(
        name,
        &selected,
        overloads,
        inline_opts_overloads,
        false,
      )? {
        let mut rest: Vec<Expr> = (0..n)
          .filter(|i| !chosen.contains(i))
          .map(|i| args[i].clone())
          .collect();
        rest.push(value);
        return evaluate_function_call_ast(name, &rest).map(Some);
      }
    }
  }
  Ok(None)
}

/// `HighlightMesh[mesh, spec, opts]`: the mesh with a `Properties` option
/// holding a `MeshCellHighlight` and a `MeshCellLabel` entry per cell named
/// (`{d, i}`, `{d, All}`) or per dimension (`{d, Default}`), the highlights
/// first, by dimension, each dimension's named cells before its default
/// (`Automatic` when only cells were named). `Labeled[spec, l]` labels,
/// `Style[spec, s]` styles; a bare spec gets the default highlight.
#[allow(clippy::unnecessary_wraps)]
fn highlight_mesh(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let mesh = &args[0];
  let lab = || {
    call(
      "LABColor",
      vec![
        Expr::Real(0.46955436271454654),
        Expr::Real(0.6458308777218053),
        Expr::Real(0.45400449528052444),
      ],
    )
  };
  let default_highlight = |d: i128, specific: bool| match d {
    0 => call(
      "Directive",
      vec![call1("AbsolutePointSize", Expr::Integer(5)), lab()],
    ),
    1 => call(
      "Directive",
      vec![
        call1("JoinForm", Expr::String("Round".to_string())),
        call1("AbsoluteThickness", Expr::Integer(3)),
        lab(),
      ],
    ),
    _ if specific => call(
      "Hue",
      vec![Expr::Real(0.125), Expr::Real(0.5), Expr::Real(0.95)],
    ),
    _ => call(
      "Directive",
      vec![
        lab(),
        call1(
          "EdgeForm",
          Expr::List(
            vec![call1("JoinForm", Expr::String("Round".to_string())), lab()]
              .into(),
          ),
        ),
      ],
    ),
  };
  let cell_count = |d: i128| -> usize {
    evaluate_expr_to_expr(&call(
      "MeshCellCount",
      vec![mesh.clone(), Expr::Integer(d)],
    ))
    .ok()
    .and_then(|c| expr_to_i128(&c))
    .map_or(0, |c| c.max(0) as usize)
  };
  // (property: 0 highlight / 1 label, dim, cell or None for the default,
  // value)
  let mut entries: Vec<(u8, i128, Option<i128>, Expr)> = Vec::new();
  // `value`: None for the default highlight of the cells named.
  fn walk(
    spec: &Expr,
    prop: u8,
    value: Option<&Expr>,
    out: &mut Vec<(u8, i128, Option<i128>, Option<Expr>)>,
    count: &dyn Fn(i128) -> usize,
  ) {
    match spec {
      Expr::FunctionCall { name, args }
        if name == "Labeled" && args.len() == 2 =>
      {
        walk(&args[0], 1, Some(&args[1]), out, count);
      }
      Expr::FunctionCall { name, args }
        if name == "Style" && args.len() == 2 =>
      {
        let style = if args.len() == 2 {
          args[1].clone()
        } else {
          call("Directive", args[1..].to_vec())
        };
        walk(&args[0], 0, Some(&style), out, count);
      }
      Expr::Integer(d) => out.push((prop, *d, None, value.cloned())),
      Expr::List(items) => match items.as_slice() {
        [Expr::Integer(d), Expr::Integer(i)] => {
          out.push((prop, *d, Some(*i), value.cloned()));
        }
        [Expr::Integer(d), Expr::Identifier(all)] if all == "All" => {
          for i in 1..=count(*d) {
            out.push((prop, *d, Some(i as i128), value.cloned()));
          }
        }
        [Expr::Integer(d), Expr::String(_)] => {
          out.push((prop, *d, None, value.cloned()));
        }
        _ => {
          for item in items {
            walk(item, prop, value, out, count);
          }
        }
      },
      _ => {}
    }
  }
  let mut raw: Vec<(u8, i128, Option<i128>, Option<Expr>)> = Vec::new();
  walk(&args[1], 0, None, &mut raw, &cell_count);
  for opt in &args[2..] {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = opt
    else {
      continue;
    };
    let prop = match pattern.as_ref() {
      Expr::Identifier(n) if n == "MeshCellHighlight" => 0,
      Expr::Identifier(n) if n == "MeshCellLabel" => 1,
      _ => continue,
    };
    let rules: Vec<&Expr> = match replacement.as_ref() {
      Expr::List(items) => items.iter().collect(),
      other => vec![other],
    };
    for rule in rules {
      if let Expr::Rule {
        pattern: lhs,
        replacement: rhs,
      } = rule
      {
        walk(lhs, prop, Some(rhs), &mut raw, &cell_count);
      }
    }
  }
  for (prop, d, cell, value) in raw {
    let value = value.unwrap_or_else(|| default_highlight(d, cell.is_some()));
    entries.push((prop, d, cell, value));
  }
  let mut rules = Vec::new();
  for prop in [0u8, 1] {
    let mut dims: Vec<i128> = entries
      .iter()
      .filter(|e| e.0 == prop)
      .map(|e| e.1)
      .collect();
    dims.sort_unstable();
    dims.dedup();
    let key = if prop == 0 {
      "MeshCellHighlight"
    } else {
      "MeshCellLabel"
    };
    for d in dims {
      let rule = |cell: Expr, value: Expr| {
        rule_expr(
          Expr::List(vec![Expr::Integer(d), cell].into()),
          rule_expr(id_expr(key), value),
        )
      };
      for e in entries.iter().filter(|e| e.0 == prop && e.1 == d) {
        if let Some(i) = e.2 {
          rules.push(rule(Expr::Integer(i), e.3.clone()));
        }
      }
      let default = entries
        .iter()
        .rfind(|e| e.0 == prop && e.1 == d && e.2.is_none())
        .map_or_else(|| id_expr("Automatic"), |e| e.3.clone());
      rules.push(rule(id_expr("Default"), default));
    }
  }
  let Expr::FunctionCall {
    name: mesh_head,
    args: mesh_args,
  } = mesh
  else {
    return Ok(mesh.clone());
  };
  let mut new_args: Vec<Expr> = mesh_args
    .iter()
    .filter(|a| {
      !matches!(a, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Properties"))
    })
    .cloned()
    .collect();
  if !rules.is_empty() {
    new_args.push(rule_expr(id_expr("Properties"), Expr::List(rules.into())));
  }
  Ok(call(mesh_head, new_args))
}

/// `Multicolumn[{e1, …}, spec, opts]` as the `Grid` wolframscript makes of
/// it: `n` columns (by default Ceiling[Sqrt[len]]), or `{rows, cols}` with
/// either Automatic, filled column by column (row by row for `Appearance
/// -> "Horizontal"`), padded with Null, the options followed by
/// `Alignment -> {Left, Baseline}`.
fn multicolumn_grid(args: &[Expr]) -> Option<Expr> {
  let Expr::List(items) = &args[0] else {
    return None;
  };
  let (spec, opts) = match args.get(1) {
    Some(Expr::Rule { .. }) | None => (None, &args[1..]),
    Some(s) => (Some(s), &args[2..]),
  };
  if !opts.iter().all(|o| matches!(o, Expr::Rule { .. })) {
    return None;
  }
  let len = items.len();
  // A count beyond the machine integers is left alone (wolframscript's
  // internal `PadRight`/`Partition` calls fail on it).
  let positive = |e: &Expr| match e {
    Expr::Integer(n) if (1..=i64::MAX as i128).contains(n) => Some(*n as usize),
    _ => None,
  };
  let auto = |e: &Expr| matches!(e, Expr::Identifier(a) if a == "Automatic");
  let (rows, cols) = match spec {
    None => {
      let cols = ((len as f64).sqrt().ceil() as usize).max(1);
      (len.div_ceil(cols).max(1), cols)
    }
    Some(Expr::List(rc)) if rc.len() == 2 => {
      match (positive(&rc[0]), positive(&rc[1])) {
        (Some(r), Some(c)) => (r, c),
        (Some(r), None) if auto(&rc[1]) => (r, len.div_ceil(r).max(1)),
        (None, Some(c)) if auto(&rc[0]) => (len.div_ceil(c).max(1), c),
        _ => return None,
      }
    }
    Some(n) => {
      let cols = positive(n)?;
      (len.div_ceil(cols).max(1), cols)
    }
  };
  // Each of the rows × cols cells is an expression.
  crate::evaluator::reserve_memory(
    (rows as u128)
      .saturating_mul(cols as u128)
      .saturating_mul(std::mem::size_of::<Expr>() as u128),
  )
  .ok()?;
  let horizontal = opts.iter().any(|o| {
    matches!(o, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Appearance")
        && matches!(replacement.as_ref(), Expr::String(s) if s == "Horizontal"))
  });
  let cell = |r: usize, c: usize| {
    let k = if horizontal {
      r * cols + c
    } else {
      c * rows + r
    };
    items.get(k).cloned().unwrap_or_else(|| id_expr("Null"))
  };
  let grid: Vec<Expr> = (0..rows)
    .map(|r| Expr::List((0..cols).map(|c| cell(r, c)).collect()))
    .collect();
  let mut grid_args = vec![Expr::List(grid.into())];
  grid_args.extend(
    opts
      .iter()
      .filter(|o| {
        !matches!(o, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Appearance"))
      })
      .cloned(),
  );
  grid_args.push(rule_expr(
    id_expr("Alignment"),
    Expr::List(vec![id_expr("Left"), id_expr("Baseline")].into()),
  ));
  Some(call("Grid", grid_args))
}

/// Whether a package has been loaded (`Get`/`Needs`) this session. Until it
/// is, its qualified names are plain symbols without definitions.
fn package_loaded(ctx: &str) -> bool {
  crate::packages_list().iter().any(|pkg| pkg == ctx)
}

/// `HierarchicalClustering`DistanceMatrix[data]`: the package's Automatic
/// distance is SquaredEuclideanDistance for numbers and numeric vectors,
/// EditDistance for strings and HammingDistance for boolean vectors; other
/// data has no automatic distance (`DistanceMatrix::amtd`). The diagonal is
/// an exact 0 whatever the data.
fn hierarchical_clustering_distance_matrix(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let name = "HierarchicalClustering`DistanceMatrix";
  let Expr::List(items) = &args[0] else {
    return Ok(unevaluated(name, args));
  };
  let given = match args.get(1) {
    None => None,
    Some(Expr::Rule {
      pattern,
      replacement,
    }) if matches!(pattern.as_ref(), Expr::Identifier(p) if p == "DistanceFunction") => {
      Some(replacement.as_ref().clone())
    }
    Some(_) => {
      crate::emit_message(
        "DistanceMatrix::argx: DistanceMatrix called with 2 arguments; 1 argument is expected.",
      );
      return Ok(unevaluated(name, args));
    }
  };
  let automatic = match &given {
    None => true,
    Some(Expr::Identifier(f)) => f == "Automatic",
    Some(_) => false,
  };
  let function = if automatic {
    let numeric = |e: &Expr| crate::functions::predicate_ast::is_numeric_q(e);
    let boolean = |e: &Expr| matches!(e, Expr::Identifier(b) if b == "True" || b == "False");
    let vectors: Option<Vec<&[Expr]>> = items
      .iter()
      .map(|e| match e {
        Expr::List(v) => Some(v.as_slice()),
        _ => None,
      })
      .collect();
    let same_length =
      |vs: &[&[Expr]]| vs.iter().all(|v| v.len() == vs[0].len());
    let chosen = if items.is_empty() {
      None
    } else if items.iter().all(numeric) {
      Some("SquaredEuclideanDistance")
    } else if items.iter().all(|e| matches!(e, Expr::String(_))) {
      Some("EditDistance")
    } else if let Some(vs) = vectors.filter(|vs| same_length(vs)) {
      if vs.iter().all(|v| v.iter().all(numeric)) {
        Some("SquaredEuclideanDistance")
      } else if vs.iter().all(|v| v.iter().all(boolean)) {
        Some("HammingDistance")
      } else {
        None
      }
    } else {
      None
    };
    if let Some(f) = chosen {
      Expr::Identifier(f.to_string())
    } else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "DistanceMatrix::amtd: DistanceMatrix is unable to automatically select an appropriate dissimilarity function for the input data ",
        &args[0],
        ".",
      ));
      return Ok(unevaluated(name, args));
    }
  } else {
    given.unwrap()
  };
  let matrix = crate::functions::list_helpers_ast::distance_matrix_ast(&[
    args[0].clone(),
    Expr::Rule {
      pattern: Box::new(Expr::Identifier("DistanceFunction".to_string())),
      replacement: Box::new(function),
    },
  ])?;
  let Expr::List(rows) = &matrix else {
    return Ok(unevaluated(name, args));
  };
  let rows: Vec<Expr> = rows
    .iter()
    .enumerate()
    .map(|(i, row)| match row {
      Expr::List(cells) => {
        let mut cells = cells.to_vec();
        if let Some(c) = cells.get_mut(i) {
          *c = Expr::Integer(0);
        }
        Expr::List(cells.into())
      }
      other => other.clone(),
    })
    .collect();
  Ok(Expr::List(rows.into()))
}

/// The number of sides of a `Polytopes`` polygon symbol: one of the
/// package's own, or the System `Triangle` and `Square`.
fn polytopes_polygon_sides(symbol: &str) -> Option<i128> {
  match symbol {
    "Triangle" | "System`Triangle" => return Some(3),
    "Square" | "System`Square" => return Some(4),
    _ => {}
  }
  let bare = symbol.strip_prefix("Polytopes`")?;
  Some(match bare {
    "Digon" => 2,
    "Pentagon" => 5,
    "Hexagon" => 6,
    "Heptagon" => 7,
    "Octagon" => 8,
    "Nonagon" => 9,
    "Decagon" => 10,
    "Undecagon" => 11,
    "Dodecagon" => 12,
    _ => return None,
  })
}

/// Option arguments as one flat list of rules — lists of rules are spliced
/// in — or None when one of them is not a rule.
fn flatten_rule_args(args: &[Expr]) -> Option<Vec<Expr>> {
  let mut out = Vec::new();
  for a in args {
    match a {
      Expr::Rule { .. } | Expr::RuleDelayed { .. } => out.push(a.clone()),
      Expr::List(items) => out.extend(flatten_rule_args(items)?),
      _ => return None,
    }
  }
  Some(out)
}

/// The weak components of a graph for `GraphUtilities\`WeakComponents`;
/// `None` when the argument is not a graph.
/// The vertices (in `VertexList` order) and edges of a graph given as a rule
/// list, a `Graph` or a Combinatorica graph, as the legacy graph packages
/// read them: each edge `(u, v, directed)`.
#[allow(clippy::type_complexity)]
fn package_graph(
  g: &Expr,
) -> Result<Option<(Vec<Expr>, Vec<(Expr, Expr, bool)>)>, InterpreterError> {
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  Ok(Some(match g {
    Expr::FunctionCall { name, .. } if name == "Combinatorica`Graph" => {
      let n = eval(call1("Combinatorica`V", g.clone()))?;
      let Expr::Integer(n) = n else { return Ok(None) };
      let Expr::List(ref pairs) =
        eval(call1("Combinatorica`ToUnorderedPairs", g.clone()))?
      else {
        return Ok(None);
      };
      let edges = pairs
        .iter()
        .filter_map(|p| match p {
          Expr::List(uv) if uv.len() == 2 => {
            Some((uv[0].clone(), uv[1].clone(), false))
          }
          _ => None,
        })
        .collect();
      ((1..=n).map(Expr::Integer).collect(), edges)
    }
    _ => {
      let graph = match g {
        Expr::List(_) => eval(call1("Graph", g.clone()))?,
        other => other.clone(),
      };
      let pair = (
        eval(call1("VertexList", graph.clone()))?,
        eval(call1("EdgeList", graph))?,
      );
      let (Expr::List(vs), Expr::List(es)) = &pair else {
        return Ok(None);
      };
      let edges = es
        .iter()
        .filter_map(|e| match e {
          Expr::FunctionCall { name, args }
            if (name == "DirectedEdge" || name == "UndirectedEdge")
              && args.len() >= 2 =>
          {
            Some((args[0].clone(), args[1].clone(), name == "DirectedEdge"))
          }
          Expr::Rule {
            pattern,
            replacement,
          } => Some(((**pattern).clone(), (**replacement).clone(), true)),
          _ => None,
        })
        .collect();
      (vs.to_vec(), edges)
    }
  }))
}

fn weak_components(g: &Expr) -> Result<Option<Expr>, InterpreterError> {
  let Some((vertices, edges)) = package_graph(g)? else {
    return Ok(None);
  };
  let key = crate::syntax::expr_to_string;
  let index: std::collections::HashMap<String, usize> = vertices
    .iter()
    .enumerate()
    .map(|(i, v)| (key(v), i))
    .collect();
  let mut parent: Vec<usize> = (0..vertices.len()).collect();
  fn find(p: &mut [usize], i: usize) -> usize {
    let mut r = i;
    while p[r] != r {
      r = p[r];
    }
    let mut j = i;
    while p[j] != r {
      let next = p[j];
      p[j] = r;
      j = next;
    }
    r
  }
  for (u, v, _) in &edges {
    if let (Some(&a), Some(&b)) = (index.get(&key(u)), index.get(&key(v))) {
      let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
      if ra != rb {
        parent[ra.max(rb)] = ra.min(rb);
      }
    }
  }
  let mut groups: Vec<(usize, Vec<Expr>)> = Vec::new();
  for (i, v) in vertices.iter().enumerate() {
    let r = find(&mut parent, i);
    match groups.iter_mut().find(|(root, _)| *root == r) {
      Some((_, members)) => members.push(v.clone()),
      None => groups.push((r, vec![v.clone()])),
    }
  }
  Ok(Some(Expr::List(
    groups
      .into_iter()
      .map(|(_, m)| Expr::List(m.into()))
      .collect(),
  )))
}

/// The Hamiltonian-cycle search behind `GraphUtilities\`HamiltonianCycles`:
/// a depth-first search from the first vertex over the symmetrized adjacency
/// matrix — in a directed graph each vertex tries its in-neighbors
/// (ascending), then its out-neighbors, a vertex only once — stopping after
/// `limit` cycles. A cycle is found once per orientation. The out-neighbors
/// of a rule list come in the order its rules give them (the package's sparse
/// matrix keeps that order); those of a `Graph`, Combinatorica graph or
/// matrix ascend.
fn hamiltonian_cycles(
  g: &Expr,
  limit: Option<usize>,
) -> Result<Option<Expr>, InterpreterError> {
  let is_matrix = |rows: &[Expr]| {
    !rows.is_empty()
      && rows
        .iter()
        .all(|r| matches!(r, Expr::List(c) if c.len() == rows.len()))
  };
  let (vertices, arcs): (Vec<Expr>, Vec<(usize, usize)>) = match g {
    Expr::List(rows) if is_matrix(rows) => {
      let mut arcs = Vec::new();
      for (i, row) in rows.iter().enumerate() {
        let Expr::List(row) = row else {
          return Ok(None);
        };
        for (j, x) in row.iter().enumerate() {
          let zero = matches!(x, Expr::Integer(0))
            || matches!(x, Expr::Real(r) if *r == 0.0);
          if !zero {
            arcs.push((i, j));
          }
        }
      }
      ((1..=rows.len() as i128).map(Expr::Integer).collect(), arcs)
    }
    _ => {
      let Some((vertices, edges)) = package_graph(g)? else {
        return Ok(None);
      };
      let key = crate::syntax::expr_to_string;
      let index: std::collections::HashMap<String, usize> = vertices
        .iter()
        .enumerate()
        .map(|(i, v)| (key(v), i))
        .collect();
      let mut arcs = Vec::new();
      for (u, v, directed) in &edges {
        let (Some(&a), Some(&b)) = (index.get(&key(u)), index.get(&key(v)))
        else {
          return Ok(None);
        };
        arcs.push((a, b));
        if !directed {
          arcs.push((b, a));
        }
      }
      (vertices, arcs)
    }
  };
  let rule_order = matches!(g, Expr::List(rows) if !is_matrix(rows));
  let n = vertices.len();
  if n == 0 {
    return Ok(Some(Expr::List(vec![].into())));
  }
  let mut ins = vec![Vec::new(); n];
  let mut outs = vec![Vec::new(); n];
  for &(a, b) in &arcs {
    if a != b {
      outs[a].push(b);
      ins[b].push(a);
    }
  }
  // A structurally symmetric matrix is searched as stored; any other is
  // first made symmetric as `Transpose[m] + m`, whose rows list the
  // transpose's (ascending) entries before the matrix's own.
  let symmetric = arcs.iter().all(|&(a, b)| a == b || outs[b].contains(&a));
  let adj: Vec<Vec<usize>> = (0..n)
    .map(|v| {
      let (mut i, mut o) = (ins[v].clone(), outs[v].clone());
      i.sort_unstable();
      if !rule_order {
        o.sort_unstable();
      }
      if symmetric {
        i.clear();
      }
      let mut list = Vec::new();
      for w in i.into_iter().chain(o) {
        if !list.contains(&w) {
          list.push(w);
        }
      }
      list
    })
    .collect();
  fn search(
    adj: &[Vec<usize>],
    path: &mut Vec<usize>,
    on_path: &mut [bool],
    limit: Option<usize>,
    found: &mut Vec<Vec<usize>>,
  ) {
    let last = path[path.len() - 1];
    if path.len() == adj.len() {
      if adj[last].contains(&path[0]) {
        found.push(path.clone());
      }
      return;
    }
    if !completable(adj, path, on_path) {
      return;
    }
    for &w in &adj[last] {
      if limit.is_some_and(|l| found.len() >= l) {
        return;
      }
      if !on_path[w] {
        on_path[w] = true;
        path.push(w);
        search(adj, path, on_path, limit, found);
        path.pop();
        on_path[w] = false;
      }
    }
  }
  // Whether the path can still close into a Hamiltonian cycle: with two or
  // more vertices left, each needs two neighbors among the remaining
  // vertices and the path's ends, and the remaining vertices must hang
  // together off the path's last vertex. Only dead branches are cut, so the
  // cycles still come out in search order.
  fn completable(adj: &[Vec<usize>], path: &[usize], on_path: &[bool]) -> bool {
    let (start, last) = (path[0], path[path.len() - 1]);
    let left = adj.len() - path.len();
    if left < 2 {
      return true;
    }
    // A vertex left with exactly two ways in or out must use both edges.
    // Another remaining vertex can take two such forced edges, but the
    // path's last vertex has one edge left to give (to the next vertex) and
    // its first vertex one (to the final vertex).
    let mut forced = vec![0u8; adj.len()];
    let mut open_ns: Vec<usize> = Vec::with_capacity(3);
    for (w, ns) in adj.iter().enumerate() {
      if on_path[w] {
        continue;
      }
      open_ns.clear();
      for &x in ns {
        if !on_path[x] || x == last || x == start {
          open_ns.push(x);
          if open_ns.len() > 2 {
            break;
          }
        }
      }
      match open_ns.len() {
        0 | 1 => return false,
        2 => {
          for &x in &open_ns {
            forced[x] += 1;
            let cap = if (x == last || x == start) && last != start {
              1
            } else {
              2
            };
            if forced[x] > cap {
              return false;
            }
          }
        }
        _ => {}
      }
    }
    two_connected(adj, on_path, start, last, left)
  }
  // The rest of the cycle is a path from `last` through every remaining
  // vertex to `start`, which exists only if those vertices together with the
  // two ends — joined by an extra edge `last`–`start` — are connected with no
  // cut vertex. Tarjan's lowpoint search, iterative.
  fn two_connected(
    adj: &[Vec<usize>],
    on_path: &[bool],
    start: usize,
    last: usize,
    left: usize,
  ) -> bool {
    let n = adj.len();
    let inside = |x: usize| !on_path[x] || x == start || x == last;
    let neighbors = |v: usize| {
      adj[v].iter().copied().filter(move |&x| inside(x)).chain(
        (v == last && last != start)
          .then_some(start)
          .into_iter()
          .chain((v == start && last != start).then_some(last)),
      )
    };
    let size = left + if last == start { 1 } else { 2 };
    let mut disc = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut parent = vec![usize::MAX; n];
    let mut time = 0;
    disc[last] = 0;
    low[last] = 0;
    time += 1;
    let mut root_children = 0;
    let mut stack: Vec<(usize, Vec<usize>, usize)> =
      vec![(last, neighbors(last).collect(), 0)];
    while let Some((v, ns, i)) = stack.last_mut() {
      let v = *v;
      if *i < ns.len() {
        let w = ns[*i];
        *i += 1;
        if disc[w] == usize::MAX {
          parent[w] = v;
          disc[w] = time;
          low[w] = time;
          time += 1;
          if v == last {
            root_children += 1;
          }
          let wn: Vec<usize> = neighbors(w).collect();
          stack.push((w, wn, 0));
        } else if w != parent[v] {
          low[v] = low[v].min(disc[w]);
        }
      } else {
        stack.pop();
        let p = parent[v];
        if p != usize::MAX {
          low[p] = low[p].min(low[v]);
          if p != last && low[v] >= disc[p] {
            return false;
          }
        }
      }
    }
    time == size && (size < 3 || root_children < 2)
  }
  let mut found = Vec::new();
  let mut on_path = vec![false; n];
  on_path[0] = true;
  search(&adj, &mut vec![0], &mut on_path, limit, &mut found);
  Ok(Some(Expr::List(
    found
      .into_iter()
      .map(|c| {
        Expr::List(
          c.into_iter()
            .map(|i| vertices[i].clone())
            .collect::<Vec<_>>()
            .into(),
        )
      })
      .collect::<Vec<_>>()
      .into(),
  )))
}

/// PermutationProduct with symbolic factors: adjacent `Cycles` factors are
/// composed, `p` next to `InversePermutation[p]` cancels, identities
/// (`Cycles[{}]`) drop out and a run of k equal factors becomes
/// `PermutationPower[p, k]`. Returns None when nothing simplifies.
fn simplify_symbolic_permutation_product(args: &[Expr]) -> Option<Expr> {
  let is_cycles = |e: &Expr| matches!(e, Expr::FunctionCall { name, args } if name == "Cycles" && args.len() == 1);
  let is_identity = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if name == "Cycles" && args.len() == 1
        && matches!(&args[0], Expr::List(c) if c.is_empty()))
      || matches!(e, Expr::List(items) if items.iter().enumerate().all(
        |(i, v)| matches!(v, Expr::Integer(n) if *n == i as i128 + 1)))
  };
  let inverse_of = |e: &Expr| -> Option<Expr> {
    match e {
      Expr::FunctionCall { name, args }
        if name == "InversePermutation" && args.len() == 1 =>
      {
        Some(args[0].clone())
      }
      Expr::FunctionCall { name, args }
        if name == "PermutationPower"
          && args.len() == 2
          && matches!(&args[1], Expr::Integer(-1)) =>
      {
        Some(args[0].clone())
      }
      _ => None,
    }
  };
  let cancels = |a: &Expr, b: &Expr| {
    inverse_of(b).is_some_and(|ib| expr_to_string(&ib) == expr_to_string(a))
      || inverse_of(a)
        .is_some_and(|ia| expr_to_string(&ia) == expr_to_string(b))
  };
  let mut out: Vec<Expr> = Vec::with_capacity(args.len());
  for a in args {
    if is_identity(a) {
      continue;
    }
    match out.last() {
      Some(last) if cancels(last, a) => {
        out.pop();
      }
      Some(last) if is_cycles(last) && is_cycles(a) => {
        let composed = compose_cycles_args(&[last.clone(), a.clone()])?;
        out.pop();
        if !is_identity(&composed) {
          out.push(composed);
        }
      }
      _ => out.push(a.clone()),
    }
  }
  // A run of k identical symbolic factors is PermutationPower[p, k].
  let mut merged: Vec<Expr> = Vec::with_capacity(out.len());
  let mut i = 0;
  while i < out.len() {
    let key = expr_to_string(&out[i]);
    let mut j = i + 1;
    while j < out.len() && expr_to_string(&out[j]) == key {
      j += 1;
    }
    if j - i >= 2 && !is_cycles(&out[i]) {
      merged.push(call(
        "PermutationPower",
        vec![out[i].clone(), Expr::Integer((j - i) as i128)],
      ));
    } else {
      merged.extend(out[i..j].iter().cloned());
    }
    i = j;
  }
  let mut out = merged;
  if out.len() == args.len() {
    return None;
  }
  Some(match out.len() {
    0 => call1("Cycles", Expr::List(vec![].into())),
    1 => out.pop().unwrap(),
    _ => call("PermutationProduct", out),
  })
}

/// The `Graph` a `GraphUtilities\`` function reads its argument as: a
/// `Graph[…]` itself, or a list of rules whose items may also be labeled
/// edges `{a -> b, label}` (the label is dropped). `None` for anything
/// else.
fn graph_utilities_graph(g: &Expr) -> Result<Option<Expr>, InterpreterError> {
  let is_rule = |e: &Expr| {
    matches!(e, Expr::Rule { .. })
      || matches!(e, Expr::FunctionCall { name, args }
        if name == "Rule" && args.len() == 2)
  };
  match g {
    Expr::FunctionCall { name, .. } if name == "Graph" => Ok(Some(g.clone())),
    Expr::List(items) => {
      let rules = items.iter().map(|item| match item {
        Expr::List(parts) if parts.len() == 2 && is_rule(&parts[0]) => {
          Some(parts[0].clone())
        }
        rule if is_rule(rule) => Some(rule.clone()),
        _ => None,
      });
      let Some(rules) = rules.collect::<Option<Vec<_>>>() else {
        return Ok(None);
      };
      let graph = crate::evaluator::evaluate_expr_to_expr(&call1(
        "Graph",
        Expr::List(rules.into()),
      ))?;
      Ok(
        matches!(&graph, Expr::FunctionCall { name, .. } if name == "Graph")
          .then_some(graph),
      )
    }
    _ => Ok(None),
  }
}

/// `{}`, `{{}}`, `{{}, {}}`, …: an empty list of options.
fn is_nested_empty_list(e: &Expr) -> bool {
  matches!(e, Expr::List(items) if items.iter().all(is_nested_empty_list))
}

/// The graph a list of edges makes, when it makes one. Vertex pairs and
/// wrapped edges (`Labeled[1 -> 2, "a"]`) count as edges like they do in
/// `Graph` itself.
fn graph_of_edge_list(e: &Expr) -> Option<Expr> {
  let Expr::List(items) = e else {
    return None;
  };
  let is_edge = |i: &Expr| {
    matches!(i, Expr::List(pair) if pair.len() == 2)
      || matches!(i, Expr::FunctionCall { name, .. } if matches!(
        name.as_str(),
        "Labeled" | "Style" | "Property" | "Tooltip" | "Annotation" | "Button"
      ))
      || is_graph_argument(&Expr::List(vec![i.clone()].into()))
  };
  if items.is_empty() || !items.iter().all(is_edge) {
    return None;
  }
  let graph = crate::quietly(|| {
    evaluate_function_call_ast("Graph", std::slice::from_ref(e))
  })
  .ok()?;
  // `Graph[{{1, 2}, …}]` that stays as written made nothing of its list.
  matches!(&graph, Expr::FunctionCall { name, args }
    if name == "Graph" && args.len() >= 2)
  .then_some(graph)
}

/// A graph function of a list of edges is that of the graph it makes
/// (`GraphDensity[{1 -> 2, 2 -> 3}]`). `None` when no argument is one or
/// the call stays unevaluated, which then shows the list as written.
fn call_with_graphs(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // FindShortestTour visits the elements of its list, and the components
  // read their edges themselves.
  if !is_graph_message_function(name)
    || matches!(
      name,
      "FindShortestTour" | "VertexInComponent" | "VertexOutComponent"
    )
  {
    return None;
  }
  // (The message shows the edges as they were given.)
  if name == "FindCycle"
    && let Some(message) =
      super::argument_messages::argument_message(name, args)
  {
    crate::emit_message(&message);
    return Some(Ok(unevaluated(name, args)));
  }
  // Lists of pairs are points or a matrix to these.
  let reads_pairs = !matches!(name, "FindSpanningTree" | "FindMinimumCostFlow");
  let holds_pairs = |e: &Expr| {
    matches!(e, Expr::List(items)
      if items.iter().any(|i| matches!(i, Expr::List(_))))
  };
  let convert = |e: &Expr| {
    (reads_pairs || !holds_pairs(e))
      .then(|| graph_of_edge_list(e))
      .flatten()
  };
  let mut with_graphs = args.to_vec();
  with_graphs[..1].iter_mut().for_each(|a| {
    if let Some(graph) = convert(a) {
      *a = graph;
    }
  });
  // These combine several graphs.
  if matches!(
    name,
    "GraphUnion"
      | "GraphIntersection"
      | "GraphDifference"
      | "GraphDisjointUnion"
      | "FindGraphIsomorphism"
  ) {
    for a in with_graphs.iter_mut().skip(1) {
      if let Some(graph) = convert(a) {
        *a = graph;
      }
    }
  }
  let changed = with_graphs.iter().zip(args).any(|(new, old)| {
    !matches!(old, Expr::FunctionCall { .. })
      && matches!(new, Expr::FunctionCall { name, .. } if name == "Graph")
  });
  if !changed {
    return None;
  }
  let result = match evaluate_function_call_ast(name, &with_graphs) {
    Ok(result) => result,
    Err(error) => return Some(Err(error)),
  };
  let stays = matches!(&result, Expr::FunctionCall { name: head, args }
    if head == name && args.len() == with_graphs.len());
  Some(Ok(if stays {
    unevaluated(name, args)
  } else {
    result
  }))
}

/// Graph functions that check their graph before their argument count.
const GRAPH_BEFORE_COUNT: &[&str] = &[
  "ConnectedGraphComponents",
  "DirectedGraph",
  "EdgeConnectivity",
  "EdgeContract",
  "FindGraphIsomorphism",
  "GraphDensity",
  "GraphHub",
  "GraphPower",
  "MeanClusteringCoefficient",
  "MeanGraphDistance",
  "PageRankCentrality",
  "ReverseGraph",
  "UndirectedGraph",
  "VertexConnectivity",
  "VertexContract",
];

/// The graph functions that report anything but a graph (or a list of
/// edges) as their first argument with `::graph`.
/// Whether `name` is one of [`GRAPH_MESSAGE_FUNCTIONS`]. Every call is
/// checked against them, so the list is looked up as a hash set.
fn is_graph_message_function(name: &str) -> bool {
  static SET: std::sync::LazyLock<rustc_hash::FxHashSet<&'static str>> =
    std::sync::LazyLock::new(|| {
      GRAPH_MESSAGE_FUNCTIONS.iter().copied().collect()
    });
  SET.contains(name)
}

const GRAPH_MESSAGE_FUNCTIONS: &[&str] = &[
  "CanonicalGraph",
  "FindHamiltonianPath",
  "LineGraph",
  "FindSpanningTree",
  "HighlightGraph",
  "NeighborhoodGraph",
  "VertexInComponent",
  "VertexOutComponent",
  "TransitiveReductionGraph",
  "AdjacencyList",
  "AdjacencyMatrix",
  "BetweennessCentrality",
  "ChromaticPolynomial",
  "ClosenessCentrality",
  "ConnectedComponents",
  "ConnectedGraphComponents",
  "DegreeCentrality",
  "EccentricityCentrality",
  "EdgeAdd",
  "EdgeBetweennessCentrality",
  "EdgeConnectivity",
  "EdgeContract",
  "EdgeCount",
  "EdgeDelete",
  "EdgeIndex",
  "EdgeList",
  "EdgeRules",
  "EdgeTags",
  "EigenvectorCentrality",
  "FindClique",
  "FindCycle",
  "FindGraphCommunities",
  "FindHamiltonianCycle",
  "FindPostmanTour",
  "FindEulerianCycle",
  "FindGraphIsomorphism",
  "Subgraph",
  "FindIndependentEdgeSet",
  "FindIndependentVertexSet",
  "FindMinimumCostFlow",
  "FindShortestPath",
  "FindShortestTour",
  "GlobalClusteringCoefficient",
  "GraphComplement",
  "GraphDisjointUnion",
  "GraphDistance",
  "GraphCenter",
  "GraphDiameter",
  "GraphDistanceMatrix",
  "GraphEmbedding",
  "GraphDifference",
  "GraphDensity",
  "GraphHub",
  "GraphIntersection",
  "GraphAssortativity",
  "GraphLinkEfficiency",
  "GraphPeriphery",
  "GraphPower",
  "GraphRadius",
  "GraphReciprocity",
  "IncidenceList",
  "IncidenceMatrix",
  "IndexGraph",
  "KCoreComponents",
  "KatzCentrality",
  "KirchhoffMatrix",
  "LocalClusteringCoefficient",
  "MeanClusteringCoefficient",
  "MeanDegreeConnectivity",
  "MeanGraphDistance",
  "MeanNeighborDegree",
  "PageRankCentrality",
  "RadialityCentrality",
  "TopologicalSort",
  "TransitiveClosureGraph",
  "TuttePolynomial",
  "GraphUnion",
  "ReverseGraph",
  "UndirectedGraph",
  "VertexAdd",
  "VertexComponent",
  "VertexConnectivity",
  "VertexContract",
  "VertexCount",
  "DirectedGraph",
  "SimpleGraph",
  "VertexDegree",
  "VertexDelete",
  "VertexEccentricity",
  "VertexInDegree",
  "VertexIndex",
  "VertexList",
  "VertexOutDegree",
  "VertexReplace",
  "WeaklyConnectedComponents",
  "WeightedAdjacencyMatrix",
];

/// The graph functions of `GRAPH_MESSAGE_FUNCTIONS` that also report a
/// symbol in place of their graph.
const SYMBOL_GRAPH_MESSAGE_FUNCTIONS: &[&str] = &[
  "ConnectedGraphComponents",
  "GraphComplement",
  "GraphDifference",
  "GraphDisjointUnion",
  "GraphIntersection",
  "GraphPower",
  "GraphUnion",
  "KirchhoffMatrix",
  "PageRankCentrality",
];

/// Anything but a graph where a graph belongs is `::graph` (a symbol only
/// for a few functions; the others wait for it to be defined), as in
/// wolframscript. A list is a graph when all of it are edges.
fn graph_argument_message(name: &str, args: &[Expr]) -> Option<Expr> {
  // The numbers of a Harary graph are known without its edges.
  if matches!(name, "EdgeCount" | "VertexCount")
    && let [
      Expr::FunctionCall {
        name: family,
        args: size,
      },
    ] = args
    && family == "HararyGraph"
    && let [k, n] = size.as_slice()
    && [(k, 2), (n, 1)].iter().all(|(e, least)| match e {
      Expr::Integer(v) => v >= least,
      Expr::Identifier(_) => true,
      _ => false,
    })
  {
    return Some(if name == "VertexCount" {
      n.clone()
    } else {
      crate::evaluator::evaluate_expr_to_expr(&call1(
        "Ceiling",
        div2(times2(k.clone(), n.clone()), Expr::Integer(2)),
      ))
      .ok()?
    });
  }

  if is_graph_message_function(name)
    && let Some(first) = args.first()
    && !is_graph_argument(first)
    // A pattern may still stand for a graph.
    && !matches!(
      first,
      Expr::Pattern { .. } | Expr::PatternTest { .. } | Expr::PatternOptional { .. }
    )
    && !matches!(first, Expr::FunctionCall { name, .. } if matches!(
      name.as_str(),
      "Blank" | "BlankSequence" | "BlankNullSequence" | "Pattern"
        | "PatternTest" | "Optional" | "Condition" | "Alternatives"
    ))
    // FindSpanningTree also takes {graph, vertex}.
    && !(name == "FindSpanningTree"
      && matches!(first, Expr::List(parts)
        if matches!(parts.as_slice(), [Expr::FunctionCall { name, .. }, _] if name == "Graph")))
    // FindMinimumCostFlow also takes a cost matrix.
    && !(name == "FindMinimumCostFlow"
      && matches!(first, Expr::List(rows)
        if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_)))))
    // FindShortestTour also takes a list of points, and checks its count
    // first.
    && !(name == "FindShortestTour"
      && (matches!(first, Expr::List(_))
        || !matches!(
          args.iter().take_while(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })).count(),
          1 | 3
        )))
    // The converters also take an adjacency matrix; their lists are
    // checked where they are read.
    && !(matches!(name, "DirectedGraph" | "UndirectedGraph")
      && matches!(first, Expr::List(_)))
    // Subgraph[g, vs, opts] and VertexReplace[g, rules, opts]: surplus
    // arguments that are no options leave the call alone.
    && !(matches!(name, "Subgraph" | "VertexReplace")
      && args.len() > 2
      && !args[2..].iter().all(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })))
    // `I` is a complex number and the infinities are DirectedInfinity
    // expressions, not symbols.
    && (!matches!(first, Expr::Identifier(n) | Expr::Constant(n)
          if !matches!(n.as_str(), "I" | "Infinity" | "ComplexInfinity"))
      || SYMBOL_GRAPH_MESSAGE_FUNCTIONS.contains(&name))
  {
    // GraphPower[g] is GraphPower[g, 1]; NeighborhoodGraph names only its
    // graph.
    let shown = if name == "GraphPower" && args.len() == 1 {
      unevaluated(name, &[first.clone(), Expr::Integer(1)])
    } else if name == "NeighborhoodGraph" {
      unevaluated(name, std::slice::from_ref(first))
    } else {
      unevaluated(name, args)
    };
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::graph: A graph object is expected at position 1 in "),
      &shown,
      ".",
    ));
    if name == "NeighborhoodGraph" {
      return Some(unevaluated(name, args));
    }
    return Some(shown);
  }
  None
}

/// A graph, or a list of edges (rules, edge heads or vertex pairs) that
/// stands for one.
fn is_graph_argument(e: &Expr) -> bool {
  match e {
    // (Lists followed by anything but options do not make a graph.)
    Expr::FunctionCall { name, args } if name == "Graph" => {
      let lists = args
        .iter()
        .take(2)
        .take_while(|a| matches!(a, Expr::List(_)))
        .count();
      // A lone list holds edges, not vertices.
      let is_atom = |e: &Expr| {
        matches!(
          e,
          Expr::Integer(_)
            | Expr::Real(_)
            | Expr::String(_)
            | Expr::Identifier(_)
            | Expr::Constant(_)
        )
      };
      // Nor does it hold any other call than edges and what wraps them.
      let is_other_call = crate::syntax::is_other_call_than_edge;
      let edges = lists > 1
        || matches!(&args[0], Expr::List(items)
        if !items.iter().any(|e| {
          is_atom(e) || is_other_call(e) || matches!(e, Expr::List(_))
        }));
      // A list of weights has one for each edge.
      let edge_count = match &args[lists.max(1) - 1] {
        Expr::List(items) => items.len(),
        _ => 0,
      };
      let weighted =
        !crate::syntax::graph_weights_mismatch(&args[lists..], edge_count);
      let connected = lists < 2
        || matches!(&args[1], Expr::List(items)
          if !crate::syntax::has_other_than_graph_edges(items));
      lists > 0
        && edges
        && connected
        && weighted
        && args[lists..].iter().all(is_graph_option)
    }
    Expr::FunctionCall { name, .. } => name == "Graph" || name == "Graph3D",
    Expr::List(items) => items.iter().all(|i| match i {
      Expr::Rule { .. } => true,
      Expr::FunctionCall { name, args } => {
        matches!(
          name.as_str(),
          "DirectedEdge" | "UndirectedEdge" | "TwoWayRule" | "Rule"
        ) && (2..=3).contains(&args.len())
      }
      _ => false,
    }),
    _ => false,
  }
}

/// A rule, or a list of rules.
fn is_graph_option(e: &Expr) -> bool {
  match e {
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
    Expr::List(items) => items.iter().all(is_graph_option),
    _ => false,
  }
}

/// The region of a region-measure call when it is plainly no region: a
/// number, string or constant, arithmetic, a relation, or an array of
/// numbers.
/// The measure of a region with a negative radius, which stays as it is, or
/// with a zero one, which is undefined.
fn degenerate_region_measure(name: &str, args: &[Expr]) -> Option<Expr> {
  if !matches!(
    name,
    "Area"
      | "Volume"
      | "ArcLength"
      | "Perimeter"
      | "SurfaceArea"
      | "RegionMeasure"
      | "RegionCentroid"
  ) {
    return None;
  }
  let [
    Expr::FunctionCall {
      name: shape,
      args: parts,
    },
  ] = args
  else {
    return None;
  };
  if matches!(shape.as_str(), "Rectangle" | "Cuboid")
    && let [Expr::List(low), Expr::List(high)] = &parts[..]
    && low.len() == high.len()
  {
    return flat_box_measure(name, low, high);
  }
  // An axis without a length.
  if let ("Cylinder" | "Cone", [Expr::List(axis), ..]) =
    (shape.as_str(), &parts[..])
    && let [from, to] = &axis[..]
    && crate::evaluator::expr_equal(from, to)
    && matches!(name, "Volume" | "RegionMeasure")
  {
    return Some(id_expr("Undefined"));
  }
  if !matches!(
    shape.as_str(),
    "Ball"
      | "Sphere"
      | "Disk"
      | "Circle"
      | "Cylinder"
      | "Cone"
      | "Annulus"
      | "SphericalShell"
      | "Ellipsoid"
      | "Torus"
  ) {
    return None;
  }
  let radii: Vec<&Expr> = match parts.get(1)? {
    Expr::List(items) => items.iter().collect(),
    r => vec![r],
  };
  let sign = |wanted: std::cmp::Ordering| {
    radii.iter().any(|r| {
      crate::functions::math_ast::try_eval_to_f64(r)
        .is_some_and(|v| v.total_cmp(&0.0) == wanted)
    })
  };
  // A single point counts as one.
  if name == "RegionMeasure"
    && shape == "Ball"
    && sign(std::cmp::Ordering::Equal)
  {
    return Some(Expr::Integer(1));
  }
  // An annulus is the same with its radii the other way around.
  if shape == "Annulus"
    && let [inner, outer] = radii[..]
    && let (Some(r), Some(s)) = (
      crate::functions::math_ast::try_eval_to_f64(inner),
      crate::functions::math_ast::try_eval_to_f64(outer),
    )
    && r > s
    && s >= 0.0
  {
    let mut swapped = parts.to_vec();
    swapped[1] = Expr::List(vec![outer.clone(), inner.clone()].into());
    return crate::evaluator::evaluate_function_call_ast(
      name,
      &[call(shape, swapped)],
    )
    .ok();
  }
  let undefined = Some(id_expr("Undefined"));
  if sign(std::cmp::Ordering::Less) {
    return if matches!(shape.as_str(), "Ellipsoid" | "Torus") {
      undefined
    } else {
      Some(unevaluated(name, args))
    };
  }
  let measures = matches!(
    (name, shape.as_str()),
    ("Volume", "Ball" | "Cylinder")
      | ("Area", "Disk")
      | ("ArcLength", "Circle")
  );
  if measures && sign(std::cmp::Ordering::Equal) {
    return undefined;
  }
  None
}

/// The measure of an axis-parallel box without an extent in one of its
/// directions: the product of its other sides in their own dimension, and
/// undefined in another.
fn flat_box_measure(name: &str, low: &[Expr], high: &[Expr]) -> Option<Expr> {
  let sides: Vec<Expr> = low
    .iter()
    .zip(high)
    .map(|(a, b)| {
      crate::evaluator::evaluate_expr_to_expr(&call1(
        "Abs",
        minus2(b.clone(), a.clone()),
      ))
    })
    .collect::<Result<_, _>>()
    .ok()?;
  let extents: Vec<Expr> = sides
    .iter()
    .filter(|s| !matches!(s, Expr::Integer(0)))
    .cloned()
    .collect();
  if extents.len() == sides.len() {
    return None;
  }
  let of_dimension = match name {
    "Volume" => 3,
    "Area" => 2,
    "ArcLength" => 1,
    "RegionMeasure"
      if extents
        .iter()
        .any(|s| !crate::functions::predicate_ast::is_numeric_q(s)) =>
    {
      let corner = |c: &[Expr]| Expr::List(c.to_vec().into());
      return Some(call1(
        name,
        call("Cuboid", vec![corner(low), corner(high)]),
      ));
    }
    "RegionMeasure" => extents.len(),
    "SurfaceArea" | "Perimeter" => usize::MAX,
    _ => return None,
  };
  if of_dimension != extents.len() {
    return Some(id_expr("Undefined"));
  }
  extents
    .iter()
    .all(crate::functions::predicate_ast::is_numeric_q)
    .then(|| crate::evaluator::evaluate_expr_to_expr(&times(extents)).ok())
    .flatten()
}

pub(crate) fn non_region_argument<'a>(
  name: &str,
  args: &'a [Expr],
) -> Option<&'a Expr> {
  // The first of several regions that is none.
  if matches!(name, "RegionEqual" | "RegionWithin") {
    return args
      .iter()
      .find_map(|a| non_region_argument("Area", std::slice::from_ref(a)));
  }
  let ((
    "Area"
    | "Volume"
    | "SurfaceArea"
    | "RegionBoundary"
    | "MomentOfInertia"
    | "Perimeter"
    | "ArcLength"
    | "RegionCentroid"
    | "RegionDimension"
    | "RegionEmbeddingDimension"
    | "PolygonCoordinates",
    [region],
  )
  | (
    "RegionMeasure"
    | "RegionConvert"
    | "SignedRegionDistance"
    | "RegionDistance"
    | "RegionBounds",
    [region] | [region, _],
  )
  | ("RegionMoment", [region, _])
  | ("Region", [region, ..])) = (name, args)
  else {
    return None;
  };
  fn numeric_array(e: &Expr) -> bool {
    match e {
      Expr::List(items) => !items.is_empty() && items.iter().all(numeric_array),
      other => crate::functions::predicate_ast::is_numeric_q(other),
    }
  }
  let plain = match region {
    // Infinities and Indeterminate are numbers, no regions.
    Expr::Identifier(s) => {
      matches!(s.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate")
    }
    Expr::Constant(_) | Expr::String(_) => true,
    Expr::Comparison { .. } => true,
    // (Region takes no empty point lists: `Region[{}]`, `Region[{{}}]`.)
    Expr::List(items) => {
      items.is_empty()
        || matches!(name, "RegionCentroid" | "RegionBounds")
        || (numeric_array(region)
          && !(name == "SurfaceArea"
            && items.iter().any(|i| matches!(i, Expr::List(_)))))
        || (name == "Region"
          && items
            .iter()
            .all(|i| matches!(i, Expr::List(v) if v.is_empty())))
    }
    // (An undefined function's call is no region either.)
    Expr::FunctionCall { name, .. } => {
      matches!(
        name.as_str(),
        "Plus"
          | "Times"
          | "Power"
          | "Rational"
          | "Missing"
          | "Text"
          | "Deploy"
          | "FindShortestCurve"
      ) || crate::functions::predicate_ast::is_numeric_function(name)
        || !crate::evaluator::functions::is_builtin_symbol(name)
    }
    Expr::BinaryOp { .. } => true,
    Expr::UnaryOp { .. } => true,
    // A pure function is no region either.
    Expr::Function { .. } | Expr::NamedFunction { .. } => true,
    other => crate::functions::list_helpers_ast::sorting::is_atomic_arg(other),
  };
  plain.then_some(region)
}

/// The message for an argument that has the wrong shape for `name`
/// (a number where a list of two bounds belongs, an atom where a list
/// does), as wolframscript reports it before computing anything.
fn argument_shape_message(name: &str, args: &[Expr]) -> Option<String> {
  use crate::functions::list_helpers_ast::sorting::is_atomic_arg;
  // An expression as a message quotes it: in OutputForm (`a + I b`, `2 x`),
  // kept on the message's line.
  let shown = |e: &Expr| {
    let typeset = crate::syntax::expr_to_output_form_2d(e);
    if typeset.contains('\n') {
      crate::syntax::format_expr(e, crate::syntax::ExprForm::Output)
    } else {
      typeset
    }
  };
  let call_text = || shown(&unevaluated(name, args));
  let symbol = |e: &Expr| {
    matches!(e, Expr::Identifier(n) | Expr::Constant(n)
      if !matches!(n.as_str(), "I" | "Infinity" | "ComplexInfinity"))
  };
  let pair = |e: &Expr| matches!(e, Expr::List(items) if items.len() == 2);
  // A complex number (or infinity) has no place between real bounds.
  let complex = |e: &Expr| {
    let nonreal = |e: &Expr| {
      crate::functions::predicate_ast::is_numeric_q(e)
        && crate::functions::math_ast::try_eval_to_f64(e).is_none()
    };
    match e {
      Expr::FunctionCall { name, args } if name == "DirectedInfinity" => {
        args.first().is_some_and(nonreal)
      }
      _ => nonreal(e),
    }
  };
  let no_variable = |e: &Expr| {
    crate::functions::predicate_ast::is_numeric_q(e)
      || matches!(e, Expr::Comparison { .. })
      || matches!(e, Expr::FunctionCall { name, .. }
        if name == "Plus" || name == "Times")
      || matches!(
        e,
        Expr::BinaryOp {
          op: BinaryOperator::Plus
            | BinaryOperator::Minus
            | BinaryOperator::Times
            | BinaryOperator::Divide,
          ..
        }
      )
  };
  match (name, args) {
    ("Clip", [value, bounds, rest @ ..]) if rest.len() <= 1 => {
      if complex(value) && !pair(bounds) || complex(bounds) {
        return Some(
          "Clip::ncompl: Symbolic or noncomplex numerical arguments are \
           expected."
            .to_string(),
        );
      }
      if !pair(bounds) {
        return Some(crate::syntax::format_message_slots(
          "Clip::rtwo: The argument {} at position 2 is expected to be a list \
           of a lower clip bound and an upper clip bound.",
          &[bounds],
        ));
      }
      if let [values] = rest
        && !pair(values)
      {
        return Some(format!(
          "Clip::vtwo: The argument {} at position 3 is expected to be a list \
           of a lower replacing value and an upper replacing value.",
          shown(values)
        ));
      }
      None
    }
    ("Diagonal", [m, ..])
      if !matches!(m, Expr::List(_))
        && !matches!(m, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "SparseArray" | "StructuredArray"
            | "SymmetrizedArray" | "QuantityArray")) =>
    {
      Some(format!(
        "Diagonal::list: List expected at position 1 in {}.",
        call_text()
      ))
    }
    // `SparseArray[Automatic, dims, default, data]` is the canonical form.
    ("SparseArray", [data, ..])
      if !matches!(
        data,
        Expr::List(_) | Expr::Rule { .. } | Expr::RuleDelayed { .. }
      ) && (args.len() != 4
        || !matches!(data, Expr::Identifier(a) if a == "Automatic"))
        && !matches!(data, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "SparseArray" | "StructuredArray"
            | "SymmetrizedArray" | "QuantityArray" | "Rule")) =>
    {
      Some(format!(
        "SparseArray::list: List expected at position 1 in {}.",
        call_text()
      ))
    }
    ("FindPermutation", [_] | [_, _]) => {
      let position = args.iter().position(is_atomic_arg)?;
      Some(format!(
        "FindPermutation::normal: Nonatomic expression expected at position \
         {} in {}.",
        position + 1,
        call_text()
      ))
    }
    ("Det", [m, opts @ ..])
      if opts.iter().all(|o| {
        matches!(
          o,
          Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
        )
      }) && (crate::functions::predicate_ast::is_numeric_q(m)
        && is_atomic_arg(m)
        || matches!(m, Expr::List(rows) if rows.is_empty()
          || !rows.iter().all(|r| matches!(r, Expr::List(c) if c.len() == rows.len())))) =>
    {
      Some(format!(
        "Det::matsq: Argument {} at position 1 is not a nonempty square \
         matrix.",
        shown(m)
      ))
    }
    ("Eliminate", [_, spec])
      if let Some(var) = match spec {
        Expr::List(items) => items.iter().find(|v| no_variable(v)),
        one => no_variable(one).then_some(one),
      } =>
    {
      Some(format!(
        "General::ivar: {} is not a valid variable.",
        shown(var)
      ))
    }
    ("ApartSquareFree", [_, var])
      if matches!(
        var,
        Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_)
      ) || matches!(var, Expr::FunctionCall { name, .. }
        if name == "Rational" || name == "Plus" || name == "Times")
        || matches!(
          var,
          Expr::BinaryOp {
            op: BinaryOperator::Plus
              | BinaryOperator::Minus
              | BinaryOperator::Times,
            ..
          }
        )
        || matches!(var, Expr::BinaryOp { op: BinaryOperator::Divide, left, .. }
          if !matches!(left.as_ref(), Expr::Integer(1)))
        || crate::functions::symbolic_sums::as_power(var).is_some_and(
          |(base, _)| {
            crate::functions::polynomial_ast::collect_additive_terms(&base)
              .len()
              > 1
          },
        ) =>
    {
      Some(format!(
        "General::ivar: {} is not a valid variable.",
        shown(var)
      ))
    }
    ("FromDigits", [digits] | [digits, _])
      if !matches!(digits, Expr::List(_) | Expr::String(_)) =>
    {
      Some(crate::syntax::format_message_with_expr(
        "FromDigits::nlst: The expression ",
        digits,
        " is not a list of digits or a string of valid digits.",
      ))
    }
    ("Interval", items)
      if items
        .iter()
        .any(|i| matches!(i, Expr::List(ends) if ends.len() != 2)) =>
    {
      Some(format!(
        "Interval::nvld: The form {} does not represent a valid interval.",
        call_text()
      ))
    }
    ("Join", [only]) if is_atomic_arg(only) => Some(format!(
      "Join::normal: Nonatomic expression expected at position 1 in {}.",
      call_text()
    )),
    ("ColumnForm", [only, ..]) if is_atomic_arg(only) => Some(format!(
      "ColumnForm::normal: Nonatomic expression expected at position 1 in {}.",
      call_text()
    )),
    (
      "Lighter" | "Darker",
      [color]
      | [
        color,
        Expr::Integer(_) | Expr::Real(_) | Expr::FunctionCall { .. },
      ],
    ) if matches!(color, Expr::Identifier(_) | Expr::Constant(_))
        || is_atomic_arg(color)
        || matches!(color, Expr::FunctionCall { name, .. }
          if name == "DirectedInfinity")
        || matches!(color, Expr::FunctionCall { name, .. }
          if name == "Directive")
        // A list of anything but colors and images.
        || matches!(color, Expr::List(items)
          if items.iter().any(|i| !is_color_or_image(i))) =>
    {
      Some(format!(
        "{name}::arg: {} should be a valid color directive, an image, a \
         video or a list of them.",
        shown(color)
      ))
    }
    ("MaximalBy" | "MinimalBy", [data, _, ..])
      if !matches!(data, Expr::List(_) | Expr::Association(_)) =>
    {
      Some(format!(
        "{name}::arg1: The first argument is expected to be a list or \
         association."
      ))
    }
    // (A list is threaded over.)
    ("MersennePrimeExponent" | "PerfectNumber", [n, ..])
      if !matches!(n, Expr::Integer(k) if *k > 0)
        && !matches!(n, Expr::List(_))
        && !matches!(n, Expr::BigInteger(k) if k.sign() == num_bigint::Sign::Plus) =>
    {
      Some(format!(
        "{name}::pintprm: Parameter {} at position 1 in {} is expected to \
         be a positive integer.",
        shown(n),
        call_text()
      ))
    }
    ("ReflectionTransform", [v, ..])
      if is_atomic_arg(v) && !symbol(v) && !matches!(v, Expr::String(_)) =>
    {
      Some(format!(
        "ReflectionTransform::inpv: {} is not a vector.",
        shown(v)
      ))
    }
    ("TrimmedMean" | "TrimmedVariance", [data])
      if matches!(data, Expr::FunctionCall { name, .. }
        if name == "DirectedInfinity")
        || matches!(data, Expr::Identifier(i) if i == "Infinity") =>
    {
      Some(format!(
        "{name}::arg1: The first argument {} is expected to be a real \
         numeric vector or matrix.",
        shown(data)
      ))
    }
    (
      "TrimmedMean" | "TrimmedVariance" | "WinsorizedMean"
      | "WinsorizedVariance",
      [data, rest @ ..],
    ) if rest.len() <= 1
      && !is_atomic_arg(data)
      && !symbol(data)
      && !matches!(data, Expr::List(_) | Expr::Association(_))
      && !matches!(data, Expr::FunctionCall { name, .. } if matches!(
        name.as_str(),
        "SparseArray" | "QuantityArray" | "NumericArray" | "Dataset"
          | "Tabular" | "TimeSeries" | "EventSeries" | "TemporalData"
          | "WeightedData" | "EventData" | "DirectedInfinity"
      ))
      && rest.first().is_none_or(|trim| {
        matches!(trim, Expr::List(_))
          || crate::functions::math_ast::try_eval_to_f64(trim)
            .is_some_and(|t| (0.0..0.5).contains(&t))
      }) =>
    {
      Some(crate::syntax::format_message_slots(
        &format!(
          "{name}::arg1: The first argument {{}} is expected to be a real \
           numeric vector or matrix."
        ),
        &[data],
      ))
    }
    ("Uncompress", [data, ..]) if !matches!(data, Expr::String(_)) => {
      Some(format!(
        "Uncompress::string: String expected at position 1 in {}.",
        call_text()
      ))
    }
    ("Update", [target, ..]) if !matches!(target, Expr::Identifier(_)) => {
      Some(format!(
        "Update::sym: Argument {} at position 1 is expected to be a symbol.",
        shown(target)
      ))
    }
    ("WignerD", [spec, ..]) => match spec {
      Expr::List(items) if items.len() == 3 => None,
      Expr::List(_) => Some(format!(
        "WignerD::list3: A list of length 3 is expected at position 1 in {}.",
        call_text()
      )),
      _ => Some(format!(
        "WignerD::list: List expected at position 1 in {}.",
        call_text()
      )),
    },
    ("ScalingMatrix", [scale, v])
      if !matches!(scale, Expr::List(_)) && is_atomic_arg(v) && !symbol(v) =>
    {
      Some(format!(
        "ScalingMatrix::inpv: {} is not a vector.",
        shown(v)
      ))
    }
    (
      "MinLimit" | "MaxLimit",
      [
        _,
        spec,
        Expr::Rule {
          pattern: option, ..
        },
      ],
    ) if !matches!(spec, Expr::Rule { .. } | Expr::List(_))
      && matches!(option.as_ref(), Expr::Identifier(o)
          if !matches!(o.as_str(), "Assumptions" | "Direction"
            | "GenerateConditions" | "Method" | "PerformanceGoal")) =>
    {
      Some(crate::syntax::format_message_slots(
        &format!("{name}::optx: Unknown option {{}} in {{}}."),
        &[option, &unevaluated(name, args)],
      ))
    }
    ("MinLimit" | "MaxLimit", [_, spec, ..])
      if let Expr::Rule { pattern, .. } = match spec {
        Expr::List(items) if items.len() == 1 => &items[0],
        one => one,
      } && !matches!(pattern.as_ref(), Expr::List(_))
        && crate::functions::calculus_ast::is_invalid_variable(pattern) =>
    {
      Some(crate::syntax::format_message_with_expr(
        &format!("{name}::ivar: "),
        pattern,
        " is not a valid variable.",
      ))
    }
    ("MinLimit" | "MaxLimit", [_, spec, ..])
      if !matches!(spec, Expr::Rule { .. } | Expr::List(_)) =>
    {
      Some(crate::syntax::format_message_slots(
        &format!(
          "{name}::lim: Limit specification {{}} is not of the form x -> x0."
        ),
        &[spec],
      ))
    }
    ("Pruning" | "Thinning", [first, ..])
      if !matches!(first, Expr::List(_)) =>
    {
      image_argument_message(name, first)
    }
    (
      "MorphologicalComponents"
      | "ComponentMeasurements"
      | "MaxDetect"
      | "MinDetect"
      | "ImageLines",
      [first, ..],
    )
    | ("ImageTrim", [first, _, ..]) => image_argument_message(name, first),
    (
      "GradientFilter"
      | "LaplacianFilter"
      | "GaussianFilter"
      | "GeometricMeanFilter"
      | "HarmonicMeanFilter",
      [first, _, ..],
    ) if !matches!(first, Expr::List(_)) => image_argument_message(name, first),
    // A list must be a full array.
    (
      "MeanFilter"
      | "MedianFilter"
      | "MinFilter"
      | "MaxFilter"
      | "CommonestFilter"
      | "StandardDeviationFilter"
      | "GradientFilter"
      | "LaplacianFilter"
      | "LaplacianGaussianFilter"
      | "GaussianFilter"
      | "GeometricMeanFilter"
      | "HarmonicMeanFilter"
      | "EntropyFilter"
      | "BilateralFilter"
      | "MeanShiftFilter"
      | "Dilation"
      | "Erosion"
      | "Opening"
      | "Closing",
      [first, _, ..],
    ) if crate::functions::calculus_ast::is_ragged(first) => {
      Some(crate::syntax::format_message_slots(
        &format!(
          "{name}::arg1: The first argument {{}} should be a rectangular \
           array, image or video."
        ),
        &[first],
      ))
    }
    ("FourierDCT" | "FourierDST", [_, kind])
      if !matches!(kind, Expr::Integer(1..=4))
        && !matches!(kind, Expr::String(t)
          if matches!(t.as_str(), "I" | "II" | "III" | "IV")) =>
    {
      let transform = if name == "FourierDCT" {
        "cosine"
      } else {
        "sine"
      };
      Some(format!(
        "{name}::fttype: The discrete {transform} transform type {} should \
         be 1, 2, 3 or 4.",
        shown(kind)
      ))
    }
    ("GaborMatrix", [radius, rest @ ..]) if rest.len() <= 2 => {
      let real = |e: &Expr| {
        crate::functions::predicate_ast::is_numeric_q(e)
          && crate::functions::math_ast::try_eval_to_f64(e).is_some()
      };
      let bad_radius = |r: &Expr| {
        Some(format!(
          "GaborMatrix::bdrad: The radius specification {} must be a \
           non-complex number or a nonempty list of non-complex numbers.",
          shown(r)
        ))
      };
      // `{r}` or `{r, σ}`: each entry is checked, the radius first.
      match radius {
        Expr::List(items) if items.is_empty() || items.len() > 2 => {
          Some(format!(
            "GaborMatrix::arg1: The first argument {} should be a single \
             non-complex radius, or a list of one or two items.",
            shown(radius)
          ))
        }
        Expr::List(items) if !real(&items[0]) => bad_radius(&items[0]),
        Expr::List(items) if items.len() == 2 && !real(&items[1]) => {
          Some(format!(
            "GaborMatrix::bdsigma: The standard deviation specification {} \
             must be a non-complex number or a nonempty list of non-complex \
             numbers.",
            shown(&items[1])
          ))
        }
        Expr::List(_) => None,
        r if !real(r) => bad_radius(r),
        _ => None,
      }
      .or_else(|| match rest.first() {
        Some(k) if !matches!(k, Expr::List(_)) && !real(k) => Some(format!(
          "GaborMatrix::badk: The direction {} should be a vector of real \
             numbers whose length is the rank of the desired GaborMatrix.",
          shown(k)
        )),
        _ => None,
      })
    }
    ("HighlightImage", [image, ..])
      if !matches!(image, Expr::Image { .. })
        && !matches!(image, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "Graphics" | "Graphics3D" | "Image3D")) =>
    {
      Some(crate::syntax::format_message_with_expr(
        "HighlightImage::imginv: Expecting an image or graphics instead of ",
        image,
        ".",
      ))
    }
    ("NRoots", [_, var, ..])
      if (!matches!(var, Expr::Identifier(_) | Expr::FunctionCall { .. })
        || crate::functions::symbolic_sums::as_power(var).is_some()
        || crate::functions::polynomial_ast::collect_additive_terms(var)
          .len()
          > 1)
        && args.get(2).is_none_or(|p| {
          crate::syntax::is_rule_expr(p)
            || crate::functions::math_ast::try_eval_to_f64(p).is_some()
        }) =>
    {
      Some(crate::syntax::format_message_with_expr(
        "General::ivar: ",
        var,
        " is not a valid variable.",
      ))
    }
    ("OutputResponse", [system, ..]) => {
      let model = |e: &Expr| {
        matches!(e, Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "TransferFunctionModel" | "StateSpaceModel"
            | "AffineStateSpaceModel" | "NonlinearStateSpaceModel"
            | "SystemModel"))
      };
      let culprit = match system {
        Expr::List(items) => items.iter().find(|e| !model(e))?,
        other if !model(other) => other,
        _ => return None,
      };
      Some(crate::syntax::format_message_with_expr(
        "OutputResponse::invsys: ",
        culprit,
        " is not a valid TransferFunctionModel, StateSpaceModel, \
         AffineStateSpaceModel or NonlinearStateSpaceModel.",
      ))
    }
    ("ShiftRegisterSequence", [spec, ..]) => match spec {
      Expr::Integer(n) if *n > 1 => None,
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_) => Some(crate::syntax::format_message_with_expr(
        "ShiftRegisterSequence::rlpec: ",
        spec,
        " is expected to be a polynomial; an integer n > 1; a pair \
         {n, taps}; or a triple {n, taps, f}.",
      )),
      Expr::Identifier(_) => Some(crate::syntax::format_message_with_expr(
        "ShiftRegisterSequence::nupi: ",
        spec,
        " is not a univariate polynomial function with integer coefficients \
         of degree greater than 1.",
      )),
      _ => None,
    },
    ("SmoothDensityHistogram" | "SmoothHistogram3D", [_, bandwidth, ..])
      if match bandwidth {
        Expr::Identifier(n) => n != "Automatic",
        // (A call names no bandwidth either.)
        Expr::FunctionCall { name: head, .. } => {
          name == "SmoothHistogram3D"
            && !matches!(head.as_str(), "Rule" | "RuleDelayed" | "Quantity")
        }
        Expr::Integer(_) | Expr::Real(_) | Expr::BigFloat(..) => {
          crate::functions::math_ast::try_eval_to_f64(bandwidth)
            .is_some_and(|b| b <= 0.0)
        }
        _ => false,
      } =>
    {
      Some(crate::syntax::format_message_with_expr(
        &format!("{name}::bwspc: The bandwidth specification "),
        bandwidth,
        " cannot be used as a fixed bandwidth or in an automatic bandwidth \
         selection method.",
      ))
    }
    (
      "BandstopFilter" | "BandpassFilter" | "LowpassFilter" | "HighpassFilter",
      [data, _, ..],
    ) if !matches!(data, Expr::List(_) | Expr::Image { .. })
      && !matches!(data, Expr::FunctionCall { name, .. }
        if matches!(name.as_str(), "Audio" | "Sound" | "Image3D" | "Video")) =>
    {
      Some(crate::syntax::format_message_with_expr(
        &format!(
          "{name}::data: Expecting an image, a sound, audio or a nonempty \
           array instead of "
        ),
        data,
        ".",
      ))
    }
    // Three arguments are no form of BoundingRegion: a first argument that
    // is not a list of points is what wolframscript reports.
    ("BoundingRegion", [region, _, _, ..])
      if !matches!(region, Expr::List(_)) =>
    {
      Some(crate::syntax::format_message_with_expr(
        "BoundingRegion::regl: The argument ",
        region,
        " should be a region or a list of points.",
      ))
    }
    ("ArrayFlatten", [array, rest @ ..])
      if let Some(rank) = match rest {
        [] => Some(2),
        [Expr::Integer(r)] => Some(*r),
        _ => None,
      } && (rest.is_empty() || !matches!(array, Expr::Identifier(_)))
        && matches!(
          crate::evaluator::evaluate_function_call_ast(
            "ArrayDepth",
            std::slice::from_ref(array),
          ),
          Ok(Expr::Integer(ref depth)) if *depth < rank
        ) =>
    {
      Some(crate::syntax::format_message_with_expr(
        "ArrayFlatten::depth: The ArrayDepth of the expression at position 1 \
         of ",
        &unevaluated(name, args),
        &format!(
          " must be at least equal to the specified rank {rank}. (The rank is \
           given by the optional second argument, which defaults to 2.)"
        ),
      ))
    }
    ("ArrayFlatten", [_, rank]) if !matches!(rank, Expr::Integer(r) if *r >= 0) =>
    {
      // Typeset like any message argument: a large real breaks the line
      // into its 2D `1. 10^300` form.
      Some(crate::syntax::format_message_with_expr(
        "ArrayFlatten::intnm: Non-negative machine-sized integer expected at \
         position 2 in ",
        &unevaluated(name, args),
        ".",
      ))
    }
    _ => None,
  }
}

/// The message for a first argument that is no image (nor graphics, nor
/// the array the function also takes), in the wording each image
/// function uses.
fn image_argument_message(name: &str, first: &Expr) -> Option<String> {
  use crate::functions::image_ast::{is_label_array, is_numeric_array};
  if matches!(first, Expr::Image { .. })
    || matches!(first, Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Graphics" | "Graphics3D" | "Video" | "Image3D"))
  {
    return None;
  }
  let image_and_labels = |e: &Expr| {
    matches!(e, Expr::List(items)
      if items.len() == 2 && matches!(items[0], Expr::Image { .. }))
  };
  let (accepted, prefix, suffix) = match name {
    "Pruning" | "Thinning" => (
      false,
      format!("{name}::labimginv: "),
      " is not a valid image nor label matrix.",
    ),
    // (A vector is no image: the array must be a matrix or deeper.)
    "MorphologicalComponents" => (
      is_numeric_array(first)
        && matches!(first, Expr::List(rows) if matches!(rows.first(), Some(Expr::List(_)))),
      format!(
        "{name}::imgvinv: Expecting an image, graphics or video instead of "
      ),
      ".",
    ),
    "ComponentMeasurements" => (
      is_label_array(first)
        || is_numeric_array(first)
        || image_and_labels(first),
      format!(
        "{name}::{} instead of ",
        if matches!(first, Expr::List(rows)
          if rows.iter().all(|r| matches!(r, Expr::List(_))))
        {
          "invsegs: Expecting a label matrix of machine integers"
        } else {
          "invarg1: Expecting a valid label matrix, an image or a list of \
           an image and a label matrix"
        }
      ),
      ".",
    ),
    // Nothing but an image will do.
    "ImageLines" | "ImageTrim" => (
      false,
      format!(
        "{name}::imgvinv: Expecting an image, graphics or video instead of "
      ),
      ".",
    ),
    // MaxDetect and MinDetect take any list.
    _ => (
      matches!(first, Expr::List(_)),
      format!("{name}::arg1: The first argument "),
      " should be a rectangular array, image or video.",
    ),
  };
  if accepted {
    return None;
  }
  Some(crate::syntax::format_message_with_expr(
    &prefix, first, suffix,
  ))
}

/// The arguments of an `Orderless` head in canonical order.
pub(crate) fn orderless_sorted(args: &[Expr]) -> Vec<Expr> {
  let mut sorted_args = args.to_vec();
  crate::functions::list_helpers_ast::stable_sort_by(
    &mut sorted_args,
    |a, b| {
      let ord = crate::functions::list_helpers_ast::compare_exprs(a, b);
      if ord > 0 {
        std::cmp::Ordering::Less
      } else if ord < 0 {
        std::cmp::Ordering::Greater
      } else {
        std::cmp::Ordering::Equal
      }
    },
  );
  sorted_args
}

/// A color directive or an image (or a list of them), as the color
/// adjusters take.
fn is_color_or_image(e: &Expr) -> bool {
  match e {
    Expr::Image { .. } => true,
    Expr::List(items) => items.iter().all(is_color_or_image),
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "RGBColor"
        | "GrayLevel"
        | "Hue"
        | "CMYKColor"
        | "XYZColor"
        | "LABColor"
        | "LUVColor"
        | "LCHColor"
        | "Image"
        | "Image3D"
        | "Graphics"
        | "Graphics3D"
        | "Video"
        | "Opacity"
        | "Directive"
    ),
    _ => false,
  }
}

/// A symbol, number or string: an atom that is no packed-array object.
fn is_plain_atom(e: &Expr) -> bool {
  matches!(
    e,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
      | Expr::Identifier(_)
      | Expr::Constant(_)
  ) || crate::functions::predicate_ast::is_atomic_number(e)
}

/// Whether `f` has no pole at a real `var` within `range`; `None` when that
/// cannot be told.
fn continuous_within(
  f: &Expr,
  var: &str,
  range: &Expr,
) -> Result<Option<bool>, InterpreterError> {
  // The functions whose zeros are the poles of `e`; what has to be positive
  // or at least 0 for it to be real joins `real`.
  fn poles(
    e: &Expr,
    var: &str,
    out: &mut Vec<Expr>,
    real: &mut Vec<(Expr, ComparisonOp)>,
  ) -> bool {
    if crate::functions::calculus_ast::is_constant_wrt(e, var) {
      return true;
    }
    if let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(e)
    {
      return match exponent {
        Expr::Integer(n) => {
          if n < 0 {
            out.push(base.clone());
          }
          poles(&base, var, out, real)
        }
        exponent
          if crate::functions::math_ast::expr_to_rational(&exponent)
            .is_some() =>
        {
          let least = if crate::functions::math_ast::try_eval_to_f64(&exponent)
            .is_some_and(|p| p < 0.0)
          {
            ComparisonOp::Greater
          } else {
            ComparisonOp::GreaterEqual
          };
          real.push((base.clone(), least));
          poles(&base, var, out, real)
        }
        exponent => {
          crate::functions::math_ast::try_eval_to_f64(&base)
            .is_some_and(|b| b > 0.0)
            && poles(&exponent, var, out, real)
        }
      };
    }
    match e {
      Expr::Identifier(_) => true,
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        out.push((**right).clone());
        poles(left, var, out, real) && poles(right, var, out, real)
      }
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus | BinaryOperator::Times,
        left,
        right,
      } => poles(left, var, out, real) && poles(right, var, out, real),
      Expr::UnaryOp { operand, .. } => poles(operand, var, out, real),
      Expr::FunctionCall { name, args } => {
        let zeros_of = match name.as_str() {
          "Tan" | "Sec" => Some("Cos"),
          "Cot" | "Csc" => Some("Sin"),
          "Coth" | "Csch" => Some("Sinh"),
          "Plus" | "Times" | "Sin" | "Cos" | "Sinh" | "Cosh" | "Tanh"
          | "Sech" | "ArcTan" | "ArcSinh" | "Erf" | "Erfc" | "Abs" => None,
          "Log" | "Sqrt" | "ArcSin" | "ArcCos" if args.len() == 1 => None,
          _ => return false,
        };
        if let Some(function) = zeros_of {
          out.push(call(function, args.to_vec()));
        }
        if let [one] = args.as_slice() {
          match name.as_str() {
            "Log" => real.push((one.clone(), ComparisonOp::Greater)),
            "Sqrt" => real.push((one.clone(), ComparisonOp::GreaterEqual)),
            "ArcSin" | "ArcCos" => real.push((
              crate::helpers::minus2(
                Expr::Integer(1),
                crate::helpers::pow2(one.clone(), Expr::Integer(2)),
              ),
              ComparisonOp::GreaterEqual,
            )),
            _ => {}
          }
        }
        args.iter().all(|a| poles(a, var, out, real))
      }
      _ => false,
    }
  }
  let mut denominators = Vec::new();
  let mut real = Vec::new();
  if !poles(f, var, &mut denominators, &mut real) {
    return Ok(None);
  }
  let broken = denominators
    .into_iter()
    .map(|denominator| (denominator, ComparisonOp::Equal))
    .chain(real.into_iter().map(|(e, least)| {
      let below = if least == ComparisonOp::Greater {
        ComparisonOp::LessEqual
      } else {
        ComparisonOp::Less
      };
      (e, below)
    }));
  for (value, relation) in broken {
    let zero = Expr::Comparison {
      operands: vec![value, Expr::Integer(0)],
      operators: vec![relation],
    };
    let reduced = crate::quietly(|| {
      evaluate_function_call_ast(
        "Reduce",
        &[
          call("And", vec![zero, range.clone()]),
          id_expr(var),
          id_expr("Reals"),
        ],
      )
    })?;
    match &reduced {
      Expr::Identifier(s) if s == "False" => {}
      Expr::FunctionCall { name, .. } if name == "Reduce" => return Ok(None),
      _ => return Ok(Some(false)),
    }
  }
  Ok(Some(true))
}

fn integer_rows(rows: Vec<Vec<i128>>) -> Vec<Vec<Expr>> {
  rows
    .into_iter()
    .map(|r| r.into_iter().map(Expr::Integer).collect())
    .collect()
}

/// A matrix of a graph as the sparse array that wolframscript gives, where a
/// row may name its diagonal element first.
fn sparse_graph_matrix(
  rows: &[Vec<Expr>],
  width: usize,
  diagonal_first: bool,
) -> Expr {
  let mut entries = Vec::new();
  for (i, row) in rows.iter().enumerate() {
    let mut order: Vec<usize> = (0..row.len()).collect();
    if diagonal_first {
      order.sort_by_key(|j| *j != i);
    }
    for j in order {
      if !matches!(row[j], Expr::Integer(0)) {
        entries.push((vec![i + 1, j + 1], row[j].clone()));
      }
    }
  }
  super::list_operations::build_sparse_array_csr(
    &[rows.len(), width],
    &Expr::Integer(0),
    &entries,
  )
}

/// Whether every element of a nested list is a real number.
/// `filtered`, whose numbers are some of those in the array `data`, with
/// their exact values when `data` is exact: `5/2` for 2.5.
fn with_exact_values_of(data: &Expr, filtered: Expr) -> Expr {
  fn leaves(e: &Expr, out: &mut Vec<(f64, Expr)>) -> bool {
    match e {
      Expr::List(items) => items.iter().all(|i| leaves(i, out)),
      other => match crate::functions::math_ast::try_eval_to_f64(other) {
        Some(value) if !crate::syntax::contains_inexact(other) => {
          out.push((value, other.clone()));
          true
        }
        _ => false,
      },
    }
  }
  fn exact(e: &Expr, known: &[(f64, Expr)]) -> Expr {
    match e {
      Expr::List(items) => {
        Expr::List(items.iter().map(|i| exact(i, known)).collect())
      }
      Expr::Real(v) => match known.iter().find(|(value, _)| value == v) {
        Some((_, number)) => number.clone(),
        None if v.fract() == 0.0 => Expr::Integer(*v as i128),
        None => e.clone(),
      },
      _ => e.clone(),
    }
  }
  let mut known = Vec::new();
  if matches!(data, Expr::List(_)) && leaves(data, &mut known) {
    exact(&filtered, &known)
  } else {
    filtered
  }
}

fn has_real_leaves(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().all(has_real_leaves),
    other => crate::functions::math_ast::try_eval_to_f64(other).is_some(),
  }
}

/// The symbols of `f` besides `vars` as alternatives, with what has to hold
/// for the parts of `f` in them alone to be real: `Log[a]` real, `1/a` with
/// `a != 0`. `None` without such symbols.
fn parameter_conditions(
  f: &Expr,
  vars: &[String],
  conditions: &mut Vec<Expr>,
) -> Option<Expr> {
  fn symbols(e: &Expr, vars: &[String], out: &mut Vec<String>) {
    match e {
      Expr::Identifier(s) => {
        if !vars.contains(s)
          && !out.contains(s)
          && !crate::evaluator::is_builtin_symbol(s)
        {
          out.push(s.clone());
        }
      }
      _ => crate::syntax::expr_children(e)
        .into_iter()
        .for_each(|c| symbols(c, vars, out)),
    }
  }
  fn walk(e: &Expr, vars: &[String], out: &mut Vec<Expr>) {
    for child in crate::syntax::expr_children(e) {
      walk(child, vars, out);
    }
    let free = vars
      .iter()
      .all(|v| crate::functions::calculus_ast::is_constant_wrt(e, v));
    let mut names = Vec::new();
    symbols(e, vars, &mut names);
    if !free || names.is_empty() {
      return;
    }
    let real = |e: &Expr| call("Element", vec![e.clone(), id_expr("Reals")]);
    let nonzero = |e: Expr| {
      let condition = Expr::Comparison {
        operands: vec![e.clone(), Expr::Integer(0)],
        operators: vec![ComparisonOp::NotEqual],
      };
      // `a + 1 != 0` reads `a != -1`.
      let solved = crate::quietly(|| {
        evaluate_function_call_ast(
          "Solve",
          &[
            Expr::Comparison {
              operands: vec![e, Expr::Integer(0)],
              operators: vec![ComparisonOp::Equal],
            },
            id_expr(&names[0]),
          ],
        )
      });
      if names.len() == 1
        && let Ok(Expr::List(solutions)) = &solved
        && let [Expr::List(rules)] = &solutions[..]
        && let [rule] = &rules[..]
        && let Some((_, value, _)) =
          crate::functions::expr_form::rule_parts(rule)
        && crate::functions::math_ast::expr_to_rational(value).is_some()
      {
        return Expr::Comparison {
          operands: vec![id_expr(&names[0]), value.clone()],
          operators: vec![ComparisonOp::NotEqual],
        };
      }
      condition
    };
    if let Some((base, exponent)) = crate::functions::symbolic_sums::as_power(e)
    {
      match &exponent {
        Expr::Integer(k) if *k < 0 => out.push(nonzero(base)),
        Expr::Integer(_) => {}
        _ => out.push(real(e)),
      }
      return;
    }
    if let Expr::FunctionCall { name, args } = e
      && let [argument] = args.as_slice()
    {
      let plain_nonzero = |head: &str| Expr::Comparison {
        operands: vec![call1(head, argument.clone()), Expr::Integer(0)],
        operators: vec![ComparisonOp::NotEqual],
      };
      match name.as_str() {
        "Log" | "ArcSin" | "ArcCos" | "ArcCosh" | "ArcTanh" => {
          out.push(real(e));
        }
        "Tan" | "Sec" => out.push(plain_nonzero("Cos")),
        "Cot" | "Csc" => out.push(plain_nonzero("Sin")),
        _ => {}
      }
    }
  }
  let mut names = Vec::new();
  symbols(f, vars, &mut names);
  if names.is_empty() {
    return None;
  }
  names.sort();
  walk(f, vars, conditions);
  let mut names: Vec<Expr> = names.iter().map(|n| id_expr(n)).collect();
  Some(if names.len() == 1 {
    names.remove(0)
  } else {
    call("Alternatives", names)
  })
}

/// `Max[…]` (or `Min[…]`) as a `Piecewise`. A number among the arguments
/// comes first and the others are compared with it directly: `{{3, x <= 3}}`
/// with `x` otherwise; next to 0 alone, the other argument has the piece.
fn extremum_pieces(args: &[Expr], greatest: bool) -> Expr {
  use crate::functions::predicate_ast::is_numeric_q;
  let (at_least, above, at_most) = if greatest {
    (
      ComparisonOp::GreaterEqual,
      ComparisonOp::Greater,
      ComparisonOp::LessEqual,
    )
  } else {
    (
      ComparisonOp::LessEqual,
      ComparisonOp::Less,
      ComparisonOp::GreaterEqual,
    )
  };
  let (numbers, others): (Vec<&Expr>, Vec<&Expr>) =
    args.iter().partition(|a| is_numeric_q(a));
  let piecewise = |pieces: Vec<(Expr, Expr)>, default: Expr| {
    call(
      "Piecewise",
      vec![
        Expr::List(
          pieces
            .into_iter()
            .map(|(value, condition)| Expr::List(vec![value, condition].into()))
            .collect(),
        ),
        default,
      ],
    )
  };
  if let [zero @ Expr::Integer(0)] = &numbers[..] {
    let between = |a: &Expr, b: &Expr, op| Expr::Comparison {
      operands: vec![minus2(a.clone(), b.clone()), Expr::Integer(0)],
      operators: vec![op],
    };
    let pieces = others
      .iter()
      .enumerate()
      .map(|(i, value)| {
        let mut conditions = vec![bounded(value, above, zero)];
        for (j, other) in others.iter().enumerate() {
          match j.cmp(&i) {
            std::cmp::Ordering::Less => {
              conditions.push(between(
                other,
                value,
                if greatest {
                  ComparisonOp::Less
                } else {
                  ComparisonOp::Greater
                },
              ));
            }
            std::cmp::Ordering::Equal => {}
            std::cmp::Ordering::Greater => {
              conditions.push(between(value, other, at_least));
            }
          }
        }
        let condition = match conditions.as_slice() {
          [one] => one.clone(),
          _ => call("And", conditions),
        };
        ((*value).clone(), condition)
      })
      .collect();
    return piecewise(pieces, (*zero).clone());
  }
  let own: Vec<&Expr> = numbers.iter().chain(&others).copied().collect();
  let pieces = own[..own.len() - 1]
    .iter()
    .enumerate()
    .map(|(i, value)| {
      let conditions = own
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != i)
        .map(
          |(_, other)| match (is_numeric_q(value), is_numeric_q(other)) {
            (true, false) => bounded(other, at_most, value),
            (false, true) => bounded(value, above, other),
            _ => Expr::Comparison {
              operands: vec![
                minus2((*value).clone(), (*other).clone()),
                Expr::Integer(0),
              ],
              operators: vec![at_least],
            },
          },
        )
        .collect::<Vec<_>>();
      let condition = match conditions.as_slice() {
        [one] => one.clone(),
        _ => call("And", conditions),
      };
      ((*value).clone(), condition)
    })
    .collect();
  piecewise(pieces, own[own.len() - 1].clone())
}

/// `e op bound` for a number `bound`, solved for the variable of a polynomial
/// `e` in one.
fn bounded(e: &Expr, op: ComparisonOp, bound: &Expr) -> Expr {
  let whole = Expr::Comparison {
    operands: vec![e.clone(), bound.clone()],
    operators: vec![op],
  };
  let mut names = std::collections::BTreeSet::new();
  crate::functions::assumed_sign::parameters(e, &mut names);
  let Some(var) = names.iter().next().filter(|_| names.len() == 1) else {
    return whole;
  };
  if let Some((slope, start)) = crate::functions::symbolic_sums::linear(e, var)
    && let Some((p, _)) = crate::functions::math_ast::expr_to_rational(&slope)
    && p != 0
  {
    let op = match op {
      _ if p > 0 => op,
      ComparisonOp::Less => ComparisonOp::Greater,
      ComparisonOp::LessEqual => ComparisonOp::GreaterEqual,
      ComparisonOp::Greater => ComparisonOp::Less,
      ComparisonOp::GreaterEqual => ComparisonOp::LessEqual,
      other => other,
    };
    return Expr::Comparison {
      operands: vec![id_expr(var), div2(minus2(bound.clone(), start), slope)],
      operators: vec![op],
    };
  }
  if crate::functions::polynomial_ast::is_polynomial(e, var)
    && !crate::syntax::contains_inexact(&whole)
    && let Ok(reduced) = crate::quietly(|| {
      crate::evaluator::evaluate_function_call_ast(
        "Reduce",
        &[whole.clone(), id_expr(var), id_expr("Reals")],
      )
    })
    && !crate::functions::dsolve_tools::mentions_head(&reduced, "Reduce")
    && !crate::functions::dsolve_tools::mentions_head(&reduced, "Root")
  {
    return reduced;
  }
  whole
}

/// `PiecewiseExpand` of `args[0]`, given the assumptions and the domain that
/// follow it, with the conditions as they come.
fn piecewise_expand(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // The optional second/third arguments are assumptions and a domain. Any
  // of them (other than Complexes) puts the expansion over the reals, which
  // is what unlocks Abs and Sign; the assumption then refines the result.
  let over_reals = args.len() > 1
    && !args[1..]
      .iter()
      .any(|a| matches!(a, Expr::Identifier(d) if d == "Complexes"));
  let refined = |expanded: Expr| -> Result<Expr, InterpreterError> {
    match args.get(1) {
      Some(assumption)
        if !matches!(assumption, Expr::Identifier(d)
            if d == "Reals" || d == "Complexes" || d == "True") =>
      {
        // (An assumption that is no condition is ignored without a word.)
        crate::quietly(|| {
          evaluate_expr_to_expr(&call(
            "Refine",
            vec![expanded, assumption.clone()],
          ))
        })
      }
      _ => Ok(expanded),
    }
  };

  // Rounding functions and waves of a linear argument over a bounded
  // interval take finitely many values; UnitBox and UnitTriangle expand
  // with or without one.
  if let Some(assum) = args.get(1)
    && let Some(pw) =
      crate::functions::piecewise_rounding::expand_rounding(&args[0], assum)?
  {
    return Ok(pw);
  }
  if args.len() == 1
    && let Some(pw) =
      crate::functions::piecewise_rounding::expand_unit_shape_plain(&args[0])?
  {
    return Ok(pw);
  }
  // A Piecewise itself takes its canonical form: disjoint conditions, the
  // greatest value (or 0) as the default.
  if args.len() == 1
    && let Expr::FunctionCall {
      name: pw,
      args: pargs,
    } = &args[0]
    && pw == "Piecewise"
    && (1..=2).contains(&pargs.len())
    && let Expr::List(pieces) = &pargs[0]
    && let Some(pairs) = pieces
      .iter()
      .map(|p| match p {
        Expr::List(pv) if pv.len() == 2 => Some((pv[0].clone(), pv[1].clone())),
        _ => None,
      })
      .collect::<Option<Vec<_>>>()
    && let Some(canonical) =
      crate::functions::calculus_ast::canonical_piecewise(
        &pairs,
        pargs.get(1).unwrap_or(&Expr::Integer(0)),
      )?
  {
    return Ok(canonical);
  }

  // A Piecewise nested inside another collapses into a single one.
  if let Some(flat) = flatten_nested_piecewise(&args[0])? {
    return refined(flat);
  }

  if let Expr::FunctionCall {
    name: fname,
    args: fargs,
  } = &args[0]
  {
    match fname.as_str() {
      "If" if fargs.len() == 3 => {
        let mut own = args.to_vec();
        own[0] = call(
          "Piecewise",
          vec![
            Expr::List(
              vec![Expr::List(vec![fargs[1].clone(), fargs[0].clone()].into())]
                .into(),
            ),
            fargs[2].clone(),
          ],
        );
        return piecewise_expand(&own);
      }
      // Parts of complex numbers have no pieces.
      "Re" | "Im" if fargs.len() == 1 => return Ok(args[0].clone()),
      // Abs and Sign only split over the reals.
      "Abs" if over_reals && fargs.len() == 1 => {
        let x = fargs[0].clone();
        let negative = Expr::Comparison {
          operands: vec![x.clone(), Expr::Integer(0)],
          operators: vec![ComparisonOp::Less],
        };
        let pw = call(
          "Piecewise",
          vec![
            Expr::List(
              vec![Expr::List(vec![neg1(x.clone()), negative].into())].into(),
            ),
            x,
          ],
        );
        return refined(evaluate_expr_to_expr(&pw)?);
      }
      "Sign" if over_reals && fargs.len() == 1 => {
        let x = fargs[0].clone();
        let cmp = |op: ComparisonOp| Expr::Comparison {
          operands: vec![x.clone(), Expr::Integer(0)],
          operators: vec![op],
        };
        let pw = call(
          "Piecewise",
          vec![
            Expr::List(
              vec![
                Expr::List(
                  vec![Expr::Integer(-1), cmp(ComparisonOp::Less)].into(),
                ),
                Expr::List(
                  vec![Expr::Integer(1), cmp(ComparisonOp::Greater)].into(),
                ),
              ]
              .into(),
            ),
            Expr::Integer(0),
          ],
        );
        return refined(evaluate_expr_to_expr(&pw)?);
      }
      "Min" | "Max" if fargs.len() >= 2 => {
        return evaluate_expr_to_expr(&extremum_pieces(fargs, fname == "Max"));
      }
      // KroneckerDelta[x, y] is 1 exactly when x - y == 0.
      "KroneckerDelta" if fargs.len() == 2 => {
        let cond = Expr::Comparison {
          operands: vec![
            minus2(fargs[0].clone(), fargs[1].clone()),
            Expr::Integer(0),
          ],
          operators: vec![ComparisonOp::Equal],
        };
        let pw = call(
          "Piecewise",
          vec![
            Expr::List(
              vec![Expr::List(vec![Expr::Integer(1), cond].into())].into(),
            ),
            Expr::Integer(0),
          ],
        );
        return evaluate_expr_to_expr(&pw);
      }
      "UnitStep" if fargs.len() == 1 => {
        let cond = Expr::Comparison {
          operands: vec![fargs[0].clone(), Expr::Integer(0)],
          operators: vec![ComparisonOp::GreaterEqual],
        };
        let pw = call(
          "Piecewise",
          vec![
            Expr::List(
              vec![Expr::List(vec![Expr::Integer(1), cond].into())].into(),
            ),
            Expr::Integer(0),
          ],
        );
        return evaluate_expr_to_expr(&pw);
      }
      // Ramp[x] = x for x >= 0, else 0.
      "Ramp" if fargs.len() == 1 => {
        let cond = Expr::Comparison {
          operands: vec![fargs[0].clone(), Expr::Integer(0)],
          operators: vec![ComparisonOp::GreaterEqual],
        };
        let pw = call(
          "Piecewise",
          vec![
            Expr::List(
              vec![Expr::List(vec![fargs[0].clone(), cond].into())].into(),
            ),
            Expr::Integer(0),
          ],
        );
        return evaluate_expr_to_expr(&pw);
      }
      // Boole[cond] = 1 when cond is True, else 0.
      "Boole" if fargs.len() == 1 => {
        let pw = call(
          "Piecewise",
          vec![
            Expr::List(
              vec![Expr::List(vec![Expr::Integer(1), fargs[0].clone()].into())]
                .into(),
            ),
            Expr::Integer(0),
          ],
        );
        return evaluate_expr_to_expr(&pw);
      }
      "Clip" if !fargs.is_empty() => {
        let x = fargs[0].clone();
        let (lo, hi) = if fargs.len() >= 2 {
          if let Expr::List(bounds) = &fargs[1] {
            if bounds.len() == 2 {
              (bounds[0].clone(), bounds[1].clone())
            } else {
              (Expr::Integer(-1), Expr::Integer(1))
            }
          } else {
            (Expr::Integer(-1), Expr::Integer(1))
          }
        } else {
          (Expr::Integer(-1), Expr::Integer(1))
        };
        let compare = |a: Expr, op: ComparisonOp, b: Expr| Expr::Comparison {
          operands: vec![a, b],
          operators: vec![op],
        };
        let zero = Expr::Integer(0);
        let number = crate::functions::predicate_ast::is_numeric_q;
        let mut cond_lo = compare(x.clone(), ComparisonOp::Less, lo.clone());
        let mut cond_hi = compare(x.clone(), ComparisonOp::Greater, hi.clone());
        // Below and above the bounds there may be other values.
        let (below, above) = match fargs.get(2) {
          Some(Expr::List(values)) if values.len() == 2 => {
            (values[0].clone(), values[1].clone())
          }
          _ => (lo.clone(), hi.clone()),
        };
        // A piece that is 0 joins what is left over.
        let is_zero = |e: &Expr| matches!(e, Expr::Integer(0));
        if number(&lo) && number(&hi) && is_zero(&below) != is_zero(&above) {
          let inside = Expr::Comparison {
            operands: vec![lo, x.clone(), hi],
            operators: vec![ComparisonOp::LessEqual, ComparisonOp::LessEqual],
          };
          let (value, condition) = if is_zero(&below) {
            (above, cond_hi)
          } else {
            (below, cond_lo)
          };
          let outer =
            (value, evaluate_expr_to_expr(&call1("Simplify", condition))?);
          let pairs = [outer, (x, inside)];
          if let Some(result) =
            crate::functions::calculus_ast::canonical_piecewise(&pairs, &zero)?
          {
            return Ok(result);
          }
          let cases: Vec<Expr> = pairs
            .into_iter()
            .map(|(v, c)| Expr::List(vec![v, c].into()))
            .collect();
          return evaluate_expr_to_expr(&call(
            "Piecewise",
            vec![Expr::List(cases.into()), zero],
          ));
        }
        if !number(&lo) && !number(&hi) {
          let left = minus2(lo, x.clone());
          cond_lo = compare(left.clone(), ComparisonOp::Greater, zero.clone());
          cond_hi = call(
            "And",
            vec![
              compare(minus2(hi, x.clone()), ComparisonOp::Less, zero.clone()),
              compare(left, ComparisonOp::LessEqual, zero),
            ],
          );
        }
        let (lo, hi) = (below, above);
        let pw = call(
          "Piecewise",
          vec![
            Expr::List(
              vec![
                Expr::List(vec![lo, cond_lo].into()),
                Expr::List(vec![hi, cond_hi].into()),
              ]
              .into(),
            ),
            x,
          ],
        );
        return evaluate_expr_to_expr(&pw);
      }
      _ => {}
    }
  }
  // Arithmetic over interval Piecewise parts folds into one Piecewise.
  if let Some(folded) =
    crate::functions::piecewise_combine::fold_piecewise(&args[0])?
  {
    return refined(folded);
  }
  // For functions that can't be expanded into Piecewise form,
  // return the argument unchanged (not wrapped in PiecewiseExpand).
  refined(args[0].clone())
}

/// The arguments of a solver over the numbers of one sign as ones over all
/// of them under a condition: over `PositiveIntegers` the unknowns are
/// integers from 1 on. `None` for other domains.
fn with_domain_of_one_sign(name: &str, args: &[Expr]) -> Option<Vec<Expr>> {
  use crate::syntax::ComparisonOp;
  let ("Reduce" | "Solve" | "SolveValues" | "FindInstance") = name else {
    return None;
  };
  let [condition, variables, Expr::Identifier(domain), rest @ ..] = args else {
    return None;
  };
  let (base, (operator, least)) =
    ["Integers", "Rationals", "Reals"].iter().find_map(|base| {
      let whole = *base == "Integers";
      let bound = match domain.strip_suffix(base)? {
        "Positive" if whole => (ComparisonOp::GreaterEqual, 1),
        "Negative" if whole => (ComparisonOp::LessEqual, -1),
        "Positive" => (ComparisonOp::Greater, 0),
        "Negative" => (ComparisonOp::Less, 0),
        "NonNegative" => (ComparisonOp::GreaterEqual, 0),
        "NonPositive" => (ComparisonOp::LessEqual, 0),
        _ => return None,
      };
      Some((*base, bound))
    })?;
  let unknowns = match variables {
    Expr::List(items) => items.to_vec(),
    one => vec![one.clone()],
  };
  if !unknowns.iter().all(|v| matches!(v, Expr::Identifier(_))) {
    return None;
  }
  let bounds = unknowns.into_iter().map(|v| Expr::Comparison {
    operands: vec![v, Expr::Integer(least)],
    operators: vec![operator],
  });
  let conditions = match condition {
    Expr::List(items) => items.iter().cloned().chain(bounds).collect(),
    one => std::iter::once(one.clone())
      .chain(bounds)
      .collect::<Vec<_>>(),
  };
  let mut over_base =
    vec![call("And", conditions), variables.clone(), id_expr(base)];
  over_base.extend(rest.iter().cloned());
  Some(over_base)
}
