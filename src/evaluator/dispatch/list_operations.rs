use super::*;
use crate::functions::list_helpers_ast;
use crate::functions::sequence_match;

/// Parse the `m` argument of NestWhile[f, x, test, m, ...]. Returns `All` for
/// the symbol `All`, `Last(n)` for a positive integer, and `None` otherwise.
/// Extract the function `f` from a `SameTest -> f` option, given as either a
/// bare `SameTest -> f` rule or a singleton list `{SameTest -> f}`.
fn same_test_option(opt: &Expr) -> Option<&Expr> {
  let rule = match opt {
    Expr::List(items) if items.len() == 1 => &items[0],
    other => other,
  };
  match rule {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "SameTest") => {
      Some(replacement)
    }
    _ => None,
  }
}

/// Whether `test[a, b]` evaluates to `True`.
fn same_test_true(test: &Expr, a: &Expr, b: &Expr) -> bool {
  matches!(
    list_helpers_ast::apply_func_to_two_args(test, a, b),
    Ok(Expr::Identifier(ref s)) if s == "True"
  )
}

/// True for an argument that is a concrete non-list value the list-difference
/// family (Differences, Ratios) must reject with ::listrp — any NumericQ atom
/// (numbers, I, Pi, Sin[2], …) plus strings, associations, and the booleans
/// True/False. Lists, bare symbols, and unknown function heads return false
/// (they are processed or left to evaluate further).
fn listrp_invalid_atom(e: &Expr) -> bool {
  match e {
    Expr::List(_) => false,
    Expr::String(_) | Expr::Association(_) => true,
    Expr::Identifier(s)
      if matches!(
        s.as_str(),
        "True"
          | "False"
          | "ComplexInfinity"
          | "Infinity"
          | "None"
          | "All"
          | "List"
          | "Integer"
          | "Real"
          | "Rational"
          | "Complex"
      ) || crate::functions::predicate_ast::is_numeric_function(s) =>
    {
      true
    }
    // The value of a numeric function (`Log[a]`) is a number, too.
    Expr::FunctionCall { name, .. }
      if !matches!(name.as_str(), "Plus" | "Times" | "Power")
        && crate::functions::predicate_ast::is_numeric_function(name) =>
    {
      true
    }
    _ => crate::functions::predicate_ast::is_numeric_q(e),
  }
}

/// `Differences` and `Ratios`: a concrete non-list value (a number,
/// string, association, boolean, rule, or NumericQ atom such as `Sin[2]`)
/// reports `::listrp`; bare symbols and unknown heads stay unevaluated, as
/// they may still become lists. The order spec is `n` or `{n1, n2, …}`, the
/// step `s` or `{s1, s2, …}`.
fn successive_call(
  op: list_helpers_ast::Successive,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let name = op.name();
  let report = |text: String| {
    let call = unevaluated(name, args);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &text, &call, ".",
    ));
    Ok(call)
  };
  if listrp_invalid_atom(&args[0])
    || matches!(&args[0], Expr::Rule { .. } | Expr::RuleDelayed { .. })
  {
    return report(format!(
      "{name}::listrp: List, SparseArray object or structured array \
       expected at position 1 in "
    ));
  }
  if !matches!(&args[0], Expr::List(_)) {
    return Ok(unevaluated(name, args));
  }
  let order =
    |e: &Expr| expr_to_i128(e).filter(|n| *n >= 0).map(|n| n as usize);
  let spec: Option<Vec<usize>> = match args.get(1) {
    None => Some(vec![1]),
    Some(Expr::List(items)) if !items.is_empty() => {
      items.iter().map(order).collect()
    }
    Some(Expr::List(_)) => None,
    Some(n) => order(n).map(|n| vec![n]),
  };
  let Some(spec) = spec else {
    return report(format!(
      "{name}::ilsmn: Single or list of non-negative machine-sized integers \
       expected at position 2 of "
    ));
  };
  let step = |e: &Expr| expr_to_i128(e).and_then(|s| i64::try_from(s).ok());
  let steps: Option<Vec<i64>> = match args.get(2) {
    None => Some(vec![1]),
    Some(Expr::List(items)) => items.iter().map(step).collect(),
    Some(s) => step(s).map(|s| vec![s; spec.len()]),
  };
  let Some(steps) = steps else {
    return report(format!(
      "{name}::ilsm: List of machine-sized integers expected at position 3 \
       in "
    ));
  };
  // A spec deeper than the array is `::depth` rather than a recursion into
  // the scalar elements.
  let depth = array_depth(&args[0]);
  if spec.len() > depth {
    let call = unevaluated(name, args);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::depth: Requested {} ", op.noun()),
      &args[1],
      &format!(" exceeds the array depth, {depth}, of the input."),
    ));
    return Ok(call);
  }
  list_helpers_ast::successive_ast(op, &args[0], &spec, &steps)
}

fn parse_nest_while_m(expr: &Expr) -> Option<list_helpers_ast::NestWhileM> {
  match expr {
    Expr::Identifier(s) if s == "All" => {
      Some(list_helpers_ast::NestWhileM::All)
    }
    Expr::Integer(n) if *n >= 1 => {
      Some(list_helpers_ast::NestWhileM::Last(*n as usize))
    }
    _ => None,
  }
}

/// Whether a sequence specification holds a machine real with an integer
/// value, at its top or inside a list or `UpTo`.
fn has_integral_real(e: &Expr) -> bool {
  match e {
    Expr::Real(f) => f.is_finite() && f.fract() == 0.0 && f.abs() < 9.0e15,
    Expr::List(items) => items.iter().any(has_integral_real),
    Expr::FunctionCall { name, args } if name == "UpTo" => {
      args.iter().any(has_integral_real)
    }
    _ => false,
  }
}

/// The specification with its integer-valued machine reals made integers.
fn integral_reals_to_integers(e: &Expr) -> Expr {
  match e {
    Expr::Real(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.0e15 => {
      Expr::Integer(*f as i128)
    }
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(integral_reals_to_integers)
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::FunctionCall { name, args } if name == "UpTo" => {
      crate::helpers::call(
        name,
        args.iter().map(integral_reals_to_integers).collect(),
      )
    }
    other => other.clone(),
  }
}

/// Validate the sequence-specification arguments of Take/Drop. On the
/// first argument that is not a valid spec shape, emits ::seqs naming
/// its position and returns the unevaluated call.
fn invalid_seq_spec(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  for (i, spec) in args.iter().enumerate().skip(1) {
    if !list_helpers_ast::seq_spec_shape_ok(spec) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!(
          "{}::seqs: Sequence specification (+n, -n, {{+n}}, {{-n}}, {{m, n}} or {{m, n, s}}) expected at position {} in ",
          name,
          i + 1
        ),
        &crate::to_display_precision(&unevaluated(name, args)),
        ".",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
  }
  None
}

/// Validate the optional third argument `n` of `MaximalBy`/`MinimalBy`, which
/// Wolfram requires to be a non-negative integer. Returns `Ok(n)` when valid,
/// or `Err(unevaluated)` after emitting `<name>::arg3` for anything else
/// (`All`, negative integers, non-integers, …).
/// `<name>::arg1` and the unevaluated call when the first argument of
/// MinimalBy/MaximalBy is no list or association (checked before the
/// count).
fn extremal_by_subject(name: &str, args: &[Expr]) -> Option<Expr> {
  if matches!(&args[0], Expr::List(_) | Expr::Association(_)) {
    return None;
  }
  crate::emit_message(&format!(
    "{name}::arg1: The first argument is expected to be a list or \
     association."
  ));
  Some(unevaluated(name, args))
}

fn extremal_by_count(name: &str, args: &[Expr]) -> Result<i128, Expr> {
  let arg3 = &args[2];
  let len = match &args[0] {
    Expr::List(items) => items.len() as i128,
    Expr::Association(pairs) => pairs.len() as i128,
    _ => i128::MAX,
  };
  let valid = match arg3 {
    // More elements than there are gives them all, with a warning.
    Expr::Integer(_) | Expr::BigInteger(_) => {
      expr_to_i128(arg3).filter(|k| *k >= 0).inspect(|k| {
        if *k > len {
          crate::emit_message(&format!(
            "{name}::dstlms: The requested number of elements {k} is \
             greater than the number of elements {len}. Only {len} elements \
             will be returned."
          ));
        }
      })
    }
    // UpTo[n] asks for n elements, or all there are when there are fewer.
    Expr::FunctionCall { name: up, args: ua }
      if up == "UpTo" && ua.len() == 1 =>
    {
      expr_to_i128(&ua[0]).filter(|k| *k >= 0).map(|k| k.min(len))
    }
    _ => None,
  };
  if let Some(n) = valid {
    Ok(n)
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::arg3: The third argument "),
      arg3,
      " is expected to be a non-negative integer.",
    ));
    Err(unevaluated(name, args))
  }
}

/// A non-negative machine-sized integer, or None.
fn nonneg_machine_int(e: &Expr) -> Option<i128> {
  match e {
    Expr::Integer(n) if (0..=i64::MAX as i128).contains(n) => Some(*n),
    _ => None,
  }
}

/// Resolve a count spec that may be a plain integer or `UpTo[n]`.
/// A plain integer is returned as-is; `UpTo[n]` is clamped to the length of
/// `list` (so "take up to n" never asks for more than is available).
fn count_or_upto(spec: &Expr, list: &Expr) -> Option<i128> {
  if let Some(n) = expr_to_i128(spec) {
    return Some(n);
  }
  if let Expr::FunctionCall { name, args } = spec
    && name == "UpTo"
    && args.len() == 1
    && let Some(n) = expr_to_i128(&args[0])
  {
    let len = match list {
      Expr::List(items) => items.len() as i128,
      Expr::Association(pairs) => pairs.len() as i128,
      _ => return Some(n),
    };
    return Some(n.min(len));
  }
  None
}

/// Validation outcome for a `TakeLargest`/`TakeSmallest` count spec.
enum TakeExtreme {
  /// A valid, in-range count of elements to take.
  Take(i128),
  /// The spec was invalid or exceeded the list; the message has already been
  /// emitted and this unevaluated call should be returned.
  Reject(Expr),
}

/// Validate the count spec of a two-argument `TakeLargest`/`TakeSmallest`
/// call over a plain list, emitting wolframscript's messages:
///   * `innfup` when the spec is not a non-negative integer, `Infinity`, or a
///     valid `UpTo[k]` (e.g. `-1`, `2.5`, `{2}`);
///   * `insuff` when more elements than the list holds are requested (a plain
///     integer larger than the length, or `Infinity`).
///     Returns `None` when the first argument is not a plain list, so the caller's
///     other paths (associations, operator forms) are left untouched.
fn validate_take_extreme(name: &str, args: &[Expr]) -> Option<TakeExtreme> {
  let Expr::List(items) = &args[0] else {
    return None;
  };
  // Entries like `Missing[…]` are not counted.
  let len = items
    .iter()
    .filter(|item| !list_helpers_ast::is_excluded_by_default(item))
    .count() as i128;
  let spec = &args[1];

  // UpTo[k] with a non-negative k clamps to the available length.
  if let Expr::FunctionCall {
    name: fname,
    args: fargs,
  } = spec
    && fname == "UpTo"
    && fargs.len() == 1
    && let Some(k) = expr_to_i128(&fargs[0])
    && k >= 0
  {
    return Some(TakeExtreme::Take(k.min(len)));
  }

  let reject = |suffix: String| -> TakeExtreme {
    let call = unevaluated(name, args);
    crate::emit_message(&format!("{name}::{suffix}"));
    TakeExtreme::Reject(call)
  };
  let reject_innfup = || -> TakeExtreme {
    let call = unevaluated(name, args);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "{name}::innfup: Non-negative integer, Infinity or valid UpTo \
         specification expected instead of "
      ),
      spec,
      ".",
    ));
    TakeExtreme::Reject(call)
  };

  if is_infinity_symbol(spec) {
    return Some(reject(format!(
      "insuff: Cannot take Infinity element(s) from a list of length {len}."
    )));
  }
  if let Some(n) = expr_to_i128(spec) {
    // A count must be a machine-sized integer.
    if n < 0 || n > i64::MAX as i128 {
      return Some(reject_innfup());
    }
    if n > len {
      return Some(reject(format!(
        "insuff: Cannot take {n} element(s) from a list of length {len}."
      )));
    }
    return Some(TakeExtreme::Take(n));
  }
  Some(reject_innfup())
}

/// Whether the expression is the symbol Infinity (or DirectedInfinity[1]).
fn is_infinity_symbol(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity")
    || matches!(e, Expr::FunctionCall { name, args }
      if name == "DirectedInfinity" && args.len() == 1
      && matches!(&args[0], Expr::Integer(1)))
}

/// Emit `<F>::intnm: Non-negative machine-sized integer expected at
/// position <pos> in <call>.` and return the unevaluated call.
fn intnm_message(name: &str, args: &[Expr], pos: usize) -> Expr {
  let call = unevaluated(name, args);
  use crate::syntax::MessagePiece;
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    MessagePiece::Text(format!(
      "{name}::intnm: Non-negative machine-sized integer expected at position {pos} in "
    )),
    MessagePiece::Expr(&call),
    MessagePiece::Text(".".to_string()),
  ]));
  call
}

/// Emit `<Parallel><F>::nopar1: <serial call> cannot be parallelized;
/// proceeding with sequential evaluation.` — what wolframscript reports for a
/// `Parallel*` call whose argument form has no parallel implementation.
fn emit_nopar1(name: &str, serial: &str, args: &[Expr]) {
  crate::emit_message_to_stdout(&format!(
    "{name}::nopar1: {} cannot be parallelized; proceeding with \
     sequential evaluation.",
    expr_to_string(&unevaluated(serial, args))
  ));
}

/// Split a trailing `SameTest -> f` option off an argument list
/// (FixedPoint / FixedPointList).
fn split_same_test_option(args: &[Expr]) -> (Vec<Expr>, Option<Expr>) {
  let same_test_value = |opt: &Expr| -> Option<Expr> {
    if let Expr::Rule {
      pattern,
      replacement,
    } = opt
      && matches!(pattern.as_ref(), Expr::Identifier(s) if s == "SameTest")
    {
      return Some(replacement.as_ref().clone());
    }
    if let Expr::FunctionCall { name, args: ra } = opt
      && (name == "Rule" || name == "RuleDelayed")
      && ra.len() == 2
      && matches!(&ra[0], Expr::Identifier(s) if s == "SameTest")
    {
      return Some(ra[1].clone());
    }
    None
  };
  match args.last().and_then(same_test_value) {
    Some(test) => (args[..args.len() - 1].to_vec(), Some(test)),
    None => (args.to_vec(), None),
  }
}

/// Whether an expression contains pattern elements (Blank, Pattern, etc.)
/// — the one pattern detector, so long forms like `Pattern[x, Blank[]]` from
/// a reloaded definition count too.
fn has_pattern_element(expr: &Expr) -> bool {
  crate::evaluator::pattern_matching::contains_pattern(expr)
}

/// Check if a pattern contains sequence-matching elements (BlankSequence, BlankNullSequence,
/// Repeated, RepeatedNull) that can match variable numbers of list elements.
fn has_sequence_pattern(expr: &Expr) -> bool {
  match expr {
    Expr::Pattern { blank_type, .. } => *blank_type >= 2,
    Expr::PatternTest { blank_type, .. } => *blank_type >= 2,
    // An optional element may match nothing, so it varies the length too.
    Expr::PatternOptional { .. } => true,
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "BlankSequence"
        | "BlankNullSequence"
        | "Repeated"
        | "RepeatedNull"
        | "Optional"
        | "PatternSequence"
    ),
    _ => false,
  }
}

/// A single SequenceReplace rule: the full match pattern (kept so bindings flow
/// through `match_pattern`), the inner list pattern elements (for length
/// calculation), and the optional replacement RHS.
struct SeqRule<'a> {
  match_pat: &'a Expr,
  sub: &'a [Expr],
  replacement: Option<&'a Expr>,
}

/// A bare list pattern used as a subsequence matcher, with no replacement.
/// Returns `None` unless the pattern is a list (possibly wrapped in
/// `Pattern[name, …]` / `Condition[…, test]`).
fn parse_seq_pattern(match_pat: &Expr) -> Option<SeqRule<'_>> {
  // Unwrap `Pattern[name, inner]` and `Condition[inner, test]` to reach the
  // underlying list pattern for length calculations.
  let mut list_pat = match_pat;
  loop {
    match list_pat {
      Expr::FunctionCall { name, args }
        if name == "Pattern" && args.len() == 2 =>
      {
        list_pat = &args[1];
      }
      Expr::FunctionCall { name, args }
        if name == "Condition" && args.len() == 2 =>
      {
        list_pat = &args[0];
      }
      _ => break,
    }
  }

  let sub = match list_pat {
    Expr::List(items) => items.as_ref(),
    _ => return None,
  };

  Some(SeqRule {
    match_pat,
    sub,
    replacement: None,
  })
}

/// Extract the list-pattern elements and replacement from a `lhs -> rhs` or
/// `lhs :> rhs` rule. Returns `None` if `arg` is not a rule whose LHS is a list
/// pattern (or a Pattern/Condition-wrapped list pattern).
fn parse_seq_rule(arg: &Expr) -> Option<SeqRule<'_>> {
  let (match_pat, replacement) = match arg {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => (pattern.as_ref(), Some(replacement.as_ref())),
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      (&args[0], Some(&args[1]))
    }
    _ => return None,
  };

  let mut rule = parse_seq_pattern(match_pat)?;
  rule.replacement = replacement;
  Some(rule)
}

/// Parse `ExcludedForms -> {pat1, pat2, ...}` into the list of patterns.
/// Returns `None` if the argument is not an `ExcludedForms` rule.
fn parse_excluded_forms(arg: &Expr) -> Option<Vec<Expr>> {
  let (lhs, rhs) = match arg {
    Expr::Rule {
      pattern,
      replacement,
    } => (pattern.as_ref(), replacement.as_ref()),
    Expr::FunctionCall { name, args } if name == "Rule" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    _ => return None,
  };
  match lhs {
    Expr::Identifier(s) if s == "ExcludedForms" => {}
    _ => return None,
  }
  match rhs {
    Expr::List(items) => Some(items.to_vec()),
    other => Some(vec![other.clone()]),
  }
}

/// Splice the children of `expr` at the given position vectors. Positions are
/// 1-based, may be negative (counted from the end), and apply at the level of
/// the position's last index. Used by FlattenAt.
/// Children of a node for FlattenAt traversal and splicing. Returns None
/// for expressions without parts (atoms and associations, which are not
/// integer-indexable here).
fn flatten_at_children(expr: &Expr) -> Option<Vec<Expr>> {
  use crate::functions::expr_form::{ExprForm, decompose_expr};
  match expr {
    Expr::List(items) => Some(items.to_vec()),
    Expr::FunctionCall { args, .. } => Some(args.to_vec()),
    Expr::CurriedCall { args, .. } => Some(args.clone()),
    Expr::Association(_) => None,
    other => match decompose_expr(other) {
      ExprForm::Composite { children, .. } => Some(children),
      ExprForm::Atom(_) => None,
    },
  }
}

fn flatten_at_rebuild(expr: &Expr, children: Vec<Expr>) -> Expr {
  use crate::functions::expr_form::{ExprForm, decompose_expr};
  match expr {
    Expr::List(_) => Expr::List(children.into()),
    Expr::FunctionCall { name, .. } => Expr::FunctionCall {
      name: name.clone(),
      args: children.into(),
    },
    Expr::CurriedCall { func, .. } => Expr::CurriedCall {
      func: func.clone(),
      args: children,
    },
    other => match decompose_expr(other) {
      ExprForm::Composite { head, .. } => Expr::FunctionCall {
        name: head,
        args: children.into(),
      },
      ExprForm::Atom(_) => other.clone(),
    },
  }
}

/// Apply validated flatten positions (paths into the original `expr`).
fn flatten_at_apply(expr: &Expr, positions: &[Vec<i128>]) -> Expr {
  let Some(children) = flatten_at_children(expr) else {
    return expr.clone();
  };
  let len = children.len() as i128;
  let mut groups: std::collections::HashMap<usize, Vec<Vec<i128>>> =
    std::collections::HashMap::default();
  let mut flatten_here: std::collections::HashSet<usize> =
    std::collections::HashSet::default();
  for pos in positions {
    if pos.is_empty() {
      continue;
    }
    let first = pos[0];
    let idx = if first < 0 { len + first + 1 } else { first };
    if idx < 1 || idx > len {
      continue;
    }
    let i = idx as usize;
    if pos.len() == 1 {
      flatten_here.insert(i);
    } else {
      groups.entry(i).or_default().push(pos[1..].to_vec());
    }
  }
  let mut result: Vec<Expr> = Vec::new();
  for (i, child) in children.iter().enumerate() {
    let idx = i + 1;
    let new_child = if let Some(deeper) = groups.get(&idx) {
      flatten_at_apply(child, deeper)
    } else {
      child.clone()
    };
    if flatten_here.contains(&idx) {
      match flatten_at_children(&new_child) {
        Some(parts) => result.extend(parts),
        None => result.push(new_child),
      }
    } else {
      result.push(new_child);
    }
  }
  flatten_at_rebuild(expr, result)
}

/// Unified FlattenAt: validates every position against the original
/// expression — ::psl for non-position specs, ::partw for missing parts,
/// ::flatp for parts without parts — aborting on the first failure, then
/// splices the parts at the surviving (deduplicated) positions.
fn flatten_at_unified(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("FlattenAt", args);
  let show =
    |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output);
  let subject = &args[0];
  let spec = &args[1];

  let strict_int = |e: &Expr| -> Option<i128> {
    match e {
      Expr::Integer(n) => Some(*n),
      Expr::BigInteger(n) => {
        use num_traits::ToPrimitive;
        n.to_i128()
      }
      _ => None,
    }
  };
  let psl = || {
    crate::emit_message(&format!(
      "FlattenAt::psl: Position specification {} in {} is not a machine-sized integer or a list of machine-sized integers.",
      show(spec),
      show(subject)
    ));
    Ok(original())
  };

  let positions: Vec<Vec<i128>> = match spec {
    Expr::List(items) if items.is_empty() => return Ok(subject.clone()),
    Expr::List(items) if items.iter().all(|e| matches!(e, Expr::List(_))) => {
      let mut multi = Vec::new();
      for item in items {
        let Expr::List(comps) = item else {
          unreachable!()
        };
        match comps.iter().map(strict_int).collect::<Option<Vec<i128>>>() {
          Some(path) if !path.is_empty() => multi.push(path),
          _ => return psl(),
        }
      }
      multi
    }
    Expr::List(items) => {
      match items.iter().map(strict_int).collect::<Option<Vec<i128>>>() {
        Some(path) => vec![path],
        None => return psl(),
      }
    }
    other => match strict_int(other) {
      Some(n) => vec![vec![n]],
      None => return psl(),
    },
  };

  // Validate every path against the original subject; the first failure
  // emits its message and leaves the whole call unevaluated. Parts that do
  // not exist are reported before those that cannot be flattened.
  let missing = |path: &[i128]| {
    let mut current = subject.clone();
    for comp in path.iter().take_while(|c| **c != 0) {
      let Some(children) = flatten_at_children(&current) else {
        return true;
      };
      let len = children.len() as i128;
      let index = if *comp < 0 { len + comp } else { comp - 1 };
      match usize::try_from(index).ok().and_then(|i| children.get(i)) {
        Some(child) => current = child.clone(),
        None => return true,
      }
    }
    false
  };
  let (absent, present): (Vec<_>, Vec<_>) =
    positions.iter().partition(|path| missing(path));
  for path in absent.into_iter().chain(present) {
    let path_expr = Expr::List(
      path
        .iter()
        .map(|n| Expr::Integer(*n))
        .collect::<Vec<_>>()
        .into(),
    );
    let mut current = subject.clone();
    let mut failed: Option<&str> = None;
    for (ci, comp) in path.iter().enumerate() {
      let is_last = ci == path.len() - 1;
      if *comp == 0 {
        // Position 0 is the head: it never has parts to flatten.
        current = match &current {
          Expr::CurriedCall { func, .. } => (**func).clone(),
          other => Expr::Identifier(
            crate::evaluator::pattern_matching::get_expr_head(other),
          ),
        };
        if is_last {
          failed = Some("flatp");
          break;
        }
        continue;
      }
      let Some(children) = flatten_at_children(&current) else {
        failed = Some("partw");
        break;
      };
      let len = children.len() as i128;
      let idx = if *comp < 0 { len + comp } else { comp - 1 };
      // The place in front of the first part is the head, which isn't
      // reached by counting from the end.
      if idx == -1 && is_last {
        let missing = Expr::Part {
          expr: Box::new(current.clone()),
          index: Box::new(Expr::Integer(*comp)),
        };
        crate::emit_message(&format!(
          "Part::partw: Part {comp} of {} does not exist.",
          show(&current)
        ));
        current = missing;
        failed = Some("flatp");
        break;
      }
      if idx < 0 || idx >= len {
        failed = Some("partw");
        break;
      }
      current = children[idx as usize].clone();
      if is_last && flatten_at_children(&current).is_none() {
        failed = Some("flatp");
        break;
      }
    }
    match failed {
      Some("partw") => {
        crate::emit_message(&format!(
          "FlattenAt::partw: Part {} of {} does not exist.",
          show(&path_expr),
          show(subject)
        ));
        return Ok(original());
      }
      Some("flatp") => {
        crate::emit_message(&crate::syntax::format_message_slots(
          "FlattenAt::flatp: Expression {} at position {} of {} has no parts \
           and cannot be flattened.",
          &[&current, &path_expr, subject],
        ));
        return Ok(original());
      }
      _ => {}
    }
  }

  // Deduplicate repeated paths, then splice.
  let mut seen: std::collections::HashSet<Vec<i128>> =
    std::collections::HashSet::default();
  let deduped: Vec<Vec<i128>> = positions
    .into_iter()
    .filter(|p| seen.insert(p.clone()))
    .collect();
  Ok(flatten_at_apply(subject, &deduped))
}

// ArrayFilter[f, array, r]: apply `f` to every radius-`r` block of a 1D list
// or 2D array. Boundaries are handled by replicating the edge elements, so
// every block has exactly 2r+1 elements per dimension, and the whole block
// (a List or List of Lists) is passed to `f`. Returns None for inputs not in
// the supported integer-radius 1D/2D shape (left unevaluated by the caller).
fn array_filter(
  f: &Expr,
  array: &Expr,
  radii: &[usize],
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::List(elems) = array else {
    return None;
  };
  if elems.is_empty() {
    return None;
  }
  let clamp =
    |k: i64, len: usize| -> usize { k.clamp(0, len as i64 - 1) as usize };
  // 2D when every row is a List of the same non-zero length.
  let row_len = |e: &Expr| match e {
    Expr::List(items) => Some(items.len()),
    _ => None,
  };
  let is_2d = row_len(&elems[0])
    .is_some_and(|w| w > 0 && elems.iter().all(|row| row_len(row) == Some(w)));
  if is_2d {
    let (ry, r) = match radii {
      [r] => (*r as i64, *r as i64),
      [ry, rx] => (*ry as i64, *rx as i64),
      _ => return None,
    };
    let h = elems.len();
    let w = row_len(&elems[0]).unwrap();
    let get = |y: usize, x: usize| match &elems[y] {
      Expr::List(row) => row[x].clone(),
      _ => unreachable!(),
    };
    let mut rows = Vec::with_capacity(h);
    for y in 0..h {
      let mut new_row = Vec::with_capacity(w);
      for x in 0..w {
        let mut block = Vec::with_capacity((2 * ry + 1) as usize);
        for dy in -ry..=ry {
          let yy = clamp(y as i64 + dy, h);
          let mut brow = Vec::with_capacity((2 * r + 1) as usize);
          for dx in -r..=r {
            brow.push(get(yy, clamp(x as i64 + dx, w)));
          }
          block.push(Expr::List(brow.into()));
        }
        match list_helpers_ast::apply_func_ast(f, &Expr::List(block.into())) {
          Ok(v) => new_row.push(v),
          Err(e) => return Some(Err(e)),
        }
      }
      rows.push(Expr::List(new_row.into()));
    }
    return Some(Ok(Expr::List(rows.into())));
  }
  // 1D path.
  let [r] = radii else {
    return None;
  };
  let r = *r as i64;
  let n = elems.len();
  let mut result = Vec::with_capacity(n);
  for i in 0..n {
    let mut block = Vec::with_capacity((2 * r + 1) as usize);
    for d in -r..=r {
      block.push(elems[clamp(i as i64 + d, n)].clone());
    }
    match list_helpers_ast::apply_func_ast(f, &Expr::List(block.into())) {
      Ok(v) => result.push(v),
      Err(e) => return Some(Err(e)),
    }
  }
  Some(Ok(Expr::List(result.into())))
}

// MaxDetect/MinDetect (1-arg): binary mask of regional extrema. A maximal run
// of equal values is a regional maximum (resp. minimum) when both
// out-of-run neighbors are strictly smaller (resp. larger); a run at the
// boundary treats the missing neighbor as satisfying the condition.
fn regional_extrema(values: &[f64], find_max: bool) -> Vec<Expr> {
  let n = values.len();
  let mut result = vec![Expr::Integer(0); n];
  let mut i = 0;
  while i < n {
    let mut j = i;
    while j + 1 < n && values[j + 1] == values[i] {
      j += 1;
    }
    let v = values[i];
    let beats = |x: f64| if find_max { x < v } else { x > v };
    let left_ok = i == 0 || beats(values[i - 1]);
    let right_ok = j + 1 == n || beats(values[j + 1]);
    if left_ok && right_ok {
      for slot in result.iter_mut().take(j + 1).skip(i) {
        *slot = Expr::Integer(1);
      }
    }
    i = j + 1;
  }
  result
}

/// Levels the extrema no higher (deeper) than `h`: the values lowered by `h`
/// grow back under the original ones (the h-maxima transform; for minima the
/// other way round).
fn suppress_extrema(
  values: &[Vec<f64>],
  h: f64,
  find_max: bool,
) -> Vec<Vec<f64>> {
  let sign = if find_max { 1.0 } else { -1.0 };
  let ceiling: Vec<Vec<f64>> = values
    .iter()
    .map(|row| row.iter().map(|v| sign * v).collect())
    .collect();
  let mut level: Vec<Vec<f64>> = ceiling
    .iter()
    .map(|row| row.iter().map(|v| v - h).collect())
    .collect();
  loop {
    let mut changed = false;
    for y in 0..level.len() {
      for x in 0..level[y].len() {
        let mut best = level[y][x];
        for row in &level[y.saturating_sub(1)..(y + 2).min(level.len())] {
          for v in &row[x.saturating_sub(1)..(x + 2).min(row.len())] {
            best = best.max(*v);
          }
        }
        let grown = best.min(ceiling[y][x]);
        if grown > level[y][x] {
          level[y][x] = grown;
          changed = true;
        }
      }
    }
    if !changed {
      break;
    }
  }
  for row in &mut level {
    for v in row {
      *v *= sign;
    }
  }
  level
}

/// Parse `items` as a rectangular numeric matrix (each element a non-empty
/// list of equal length of real numbers); None if the shape is irregular or a
/// value is non-numeric.
fn parse_numeric_matrix(items: &[Expr]) -> Option<Vec<Vec<f64>>> {
  let mut mat: Vec<Vec<f64>> = Vec::with_capacity(items.len());
  let mut ncols: Option<usize> = None;
  for it in items {
    let Expr::List(cells) = it else {
      return None;
    };
    if cells.is_empty() {
      return None;
    }
    let row: Vec<f64> = cells
      .iter()
      .map(expr_to_f64)
      .collect::<Option<Vec<f64>>>()?;
    match ncols {
      Some(nc) if nc != row.len() => return None,
      _ => ncols = Some(row.len()),
    }
    mat.push(row);
  }
  Some(mat)
}

/// 2-D regional extrema (MaxDetect / MinDetect on a matrix): a 0/1 mask marking
/// each 8-connected flat zone whose every external neighbor is strictly lower
/// (maxima) or strictly higher (minima) than the zone's value.
fn regional_extrema_2d(mat: &[Vec<f64>], find_max: bool) -> Expr {
  let h = mat.len();
  let w = mat[0].len();
  const OFF: [(i64, i64); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
  ];
  let mut zone = vec![vec![-1i64; w]; h];
  let mut mask = vec![vec![0i64; w]; h];
  let mut next_zone = 0i64;
  for y0 in 0..h {
    for x0 in 0..w {
      if zone[y0][x0] != -1 {
        continue;
      }
      let v = mat[y0][x0];
      let id = next_zone;
      next_zone += 1;
      // Flood-fill the equal-valued 8-connected flat zone.
      let mut cells = vec![(y0, x0)];
      zone[y0][x0] = id;
      let mut qi = 0;
      while qi < cells.len() {
        let (cy, cx) = cells[qi];
        qi += 1;
        for (dy, dx) in OFF {
          let ny = cy as i64 + dy;
          let nx = cx as i64 + dx;
          if ny < 0 || nx < 0 || ny >= h as i64 || nx >= w as i64 {
            continue;
          }
          let (ny, nx) = (ny as usize, nx as usize);
          if zone[ny][nx] == -1 && mat[ny][nx] == v {
            zone[ny][nx] = id;
            cells.push((ny, nx));
          }
        }
      }
      // A flat zone is an extremum unless an external neighbor beats it.
      let mut is_extremum = true;
      'scan: for &(cy, cx) in &cells {
        for (dy, dx) in OFF {
          let ny = cy as i64 + dy;
          let nx = cx as i64 + dx;
          if ny < 0 || nx < 0 || ny >= h as i64 || nx >= w as i64 {
            continue;
          }
          let (ny, nx) = (ny as usize, nx as usize);
          if zone[ny][nx] != id {
            let nv = mat[ny][nx];
            if (find_max && nv > v) || (!find_max && nv < v) {
              is_extremum = false;
              break 'scan;
            }
          }
        }
      }
      if is_extremum {
        for &(cy, cx) in &cells {
          mask[cy][cx] = 1;
        }
      }
    }
  }
  Expr::List(
    mask
      .into_iter()
      .map(|row| {
        Expr::List(
          row
            .into_iter()
            .map(|v| Expr::Integer(v as i128))
            .collect::<Vec<_>>()
            .into(),
        )
      })
      .collect::<Vec<_>>()
      .into(),
  )
}

// LongestOrderedSequence[list] / [list, p]: longest subsequence whose
// consecutive elements are "in order" per the comparator `p` (default
// non-decreasing). Uses an O(n^2) DP; ties resolve to the largest predecessor
// index and the largest end index, matching wolframscript. A string argument
// is processed character-wise and the result is rebuilt as a string.
fn longest_ordered_sequence(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let symbolic = || unevaluated("LongestOrderedSequence", args);
  // IgnoreCase -> True: a string is compared, and answered, in lower case
  // (`LongestOrderedSequence["dAbC", IgnoreCase -> True]` is "abc").
  if let Some(Expr::Rule {
    pattern,
    replacement,
  }) = args.last()
    && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "IgnoreCase")
  {
    let rest = &args[..args.len() - 1];
    return match (replacement.as_ref(), rest) {
      (Expr::Identifier(b), _) if b == "False" => {
        longest_ordered_sequence(rest)
      }
      (Expr::Identifier(b), [Expr::String(text)]) if b == "True" => {
        let original: Vec<char> = text.chars().collect();
        // Lower-case per character so positions stay aligned.
        let folded: Vec<Expr> = original
          .iter()
          .map(|c| Expr::String(c.to_lowercase().collect()))
          .collect();
        let idxs = longest_ordered_indices(&folded, None)?;
        Ok(Expr::String(
          idxs
            .iter()
            .filter_map(|&i| match &folded[i] {
              Expr::String(c) => Some(c.as_str()),
              _ => None,
            })
            .collect(),
        ))
      }
      _ => Ok(symbolic()),
    };
  }
  // A string is accepted only in the one-argument form; the two-argument form
  // requires a List. Anything else emits ::list and stays unevaluated.
  let (elements, is_string): (Vec<Expr>, bool) = match &args[0] {
    Expr::List(items) => (items.to_vec(), false),
    Expr::String(s) if args.len() == 1 => (
      s.chars().map(|c| Expr::String(c.to_string())).collect(),
      true,
    ),
    _ => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "LongestOrderedSequence::list: List expected at position 1 in ",
        &symbolic(),
        ".",
      ));
      return Ok(symbolic());
    }
  };
  let build = |idxs: &[usize]| -> Expr {
    if is_string {
      let s: String = idxs
        .iter()
        .map(|&i| match &elements[i] {
          Expr::String(c) => c.as_str(),
          _ => "",
        })
        .collect();
      Expr::String(s)
    } else {
      Expr::List(idxs.iter().map(|&i| elements[i].clone()).collect())
    }
  };
  // (The characters of a string are in the order of their codes.)
  let idxs = if is_string {
    let codes: Vec<Expr> = elements
      .iter()
      .map(|e| match e {
        Expr::String(c) => {
          Expr::Integer(c.chars().next().map_or(0, |c| c as i128))
        }
        other => other.clone(),
      })
      .collect();
    longest_ordered_indices(&codes, None)?
  } else {
    longest_ordered_indices(&elements, args.get(1))?
  };
  Ok(build(&idxs))
}

/// Indices of the longest subsequence of `elements` in order per the
/// comparator `p` (OrderedQ of the pair by default).
fn longest_ordered_indices(
  elements: &[Expr],
  p: Option<&Expr>,
) -> Result<Vec<usize>, InterpreterError> {
  let n = elements.len();
  if n == 0 {
    return Ok(Vec::new());
  }
  // True when (x, y) are in order per the comparator.
  let in_order = |x: &Expr, y: &Expr| -> Result<bool, InterpreterError> {
    let r = if let Some(p) = p {
      list_helpers_ast::apply_func_to_two_args(p, x, y)?
    } else {
      crate::evaluator::evaluate_function_call_ast(
        "OrderedQ",
        &[Expr::List(vec![x.clone(), y.clone()].into())],
      )?
    };
    // Only False breaks the order: a comparator that stays symbolic
    // (`f[3, 1]`) keeps the pair in order.
    Ok(!matches!(r, Expr::Identifier(ref s) if s == "False"))
  };
  let mut len = vec![1usize; n];
  let mut pred = vec![usize::MAX; n];
  for i in 0..n {
    for j in 0..i {
      if in_order(&elements[j], &elements[i])? && len[j] + 1 >= len[i] {
        len[i] = len[j] + 1;
        pred[i] = j;
      }
    }
  }
  // End at the largest index achieving the maximum length.
  let mut best = 0;
  for i in 1..n {
    if len[i] >= len[best] {
      best = i;
    }
  }
  let mut idxs = Vec::new();
  let mut cur = best;
  while cur != usize::MAX {
    idxs.push(cur);
    cur = pred[cur];
  }
  idxs.reverse();
  Ok(idxs)
}

// View a canonical tree node `Tree[data, children]` as (data, child subtrees).
// A leaf is `Tree[data, None]` (no children). Returns None if `e` is not a Tree.
/// The leaf subtrees of a tree, left to right. A tree with no children is
/// its own only leaf.
fn tree_leaves(e: &Expr) -> Option<Vec<Expr>> {
  let (_, children) = tree_node(e)?;
  if children.is_empty() {
    return Some(vec![e.clone()]);
  }
  let mut out = Vec::new();
  for c in &children {
    out.extend(tree_leaves(c)?);
  }
  Some(out)
}

/// The subtrees whose data matches `pattern`, bottom-up (children before
/// their parent), optionally restricted to a level. Returns the matches and
/// the height of `e`, mirroring `tree_count`.
fn tree_cases(
  e: &Expr,
  pattern: &Expr,
  depth: i128,
  bounds: Option<(i128, Option<i128>)>,
) -> Option<(Vec<Expr>, i128)> {
  let (data, children) = tree_node(e)?;
  let mut out = Vec::new();
  let mut height = 0;
  for c in &children {
    let (sub, h) = tree_cases(c, pattern, depth + 1, bounds)?;
    out.extend(sub);
    height = height.max(h + 1);
  }
  let in_level =
    bounds.is_none_or(|(lo, hi)| tree_level_in_spec(depth, height + 1, lo, hi));
  if in_level && list_helpers_ast::matches_pattern_ast(data, pattern) {
    out.push(e.clone());
  }
  Some((out, height))
}

/// Apply `func` to the data of every node bottom-up, for effect only.
fn tree_scan(func: &Expr, e: &Expr) -> Result<Option<()>, InterpreterError> {
  let Some((data, children)) = tree_node(e) else {
    return Ok(None);
  };
  for c in &children {
    if tree_scan(func, c)?.is_none() {
      return Ok(None);
    }
  }
  crate::evaluator::apply_function_to_arg(func, data)?;
  Ok(Some(()))
}

fn tree_node(e: &Expr) -> Option<(&Expr, Vec<&Expr>)> {
  if let Expr::FunctionCall { name, args } = e
    && name == "Tree"
    && args.len() == 2
  {
    let children = match &args[1] {
      Expr::List(cs) => cs.iter().collect(),
      Expr::Identifier(s) if s == "None" => Vec::new(),
      _ => return None,
    };
    return Some((&args[0], children));
  }
  None
}

/// Decompose an expression into (head, args) for `ExpressionTree`. Returns
/// None for atoms (which become leaves). `Rational`/`Complex` are atoms even
/// though they have a FunctionCall head.
fn expr_tree_decompose(e: &Expr) -> Option<(Expr, Vec<Expr>)> {
  // The infinities are DirectedInfinity expressions.
  if let crate::functions::expr_form::ExprForm::Composite { head, children } =
    crate::functions::expr_form::decompose_expr(e)
    && head == "DirectedInfinity"
  {
    return Some((Expr::Identifier(head), children));
  }
  match e {
    Expr::FunctionCall { name, .. }
      if name == "Rational" || name == "Complex" =>
    {
      None
    }
    Expr::FunctionCall { name, args } => {
      Some((Expr::Identifier(name.clone()), args.to_vec()))
    }
    Expr::List(items) => Some((id_expr("List"), items.to_vec())),
    Expr::CurriedCall { func, args } => Some(((**func).clone(), args.clone())),
    Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. }
    | Expr::Rule { .. }
    | Expr::RuleDelayed { .. } => {
      let (h, a) = crate::functions::expr_to_head_args(e)?;
      Some((Expr::Identifier(h), a))
    }
    _ => None,
  }
}

/// Build the canonical `Tree[...]` form of `expr` for `ExpressionTree`.
/// `structure` is one of "Heads" (default), "Subexpressions", "Atoms",
/// "HeadTrees" (see ExpressionTree docs).
fn build_expression_tree(e: &Expr, structure: &str) -> Expr {
  match expr_tree_decompose(e) {
    None => call("Tree", vec![e.clone(), id_expr("None")]),
    Some((head, args)) => {
      let children: Vec<Expr> = args
        .iter()
        .map(|a| build_expression_tree(a, structure))
        .collect();
      let data = match structure {
        "Subexpressions" => e.clone(),
        "Atoms" => null_expr(),
        // A compound head becomes its own tree; an atomic head stays as-is.
        "HeadTrees" if expr_tree_decompose(&head).is_some() => {
          build_expression_tree(&head, "HeadTrees")
        }
        _ => head, // "Heads", "HeadTrees" with atomic head
      };
      call("Tree", vec![data, Expr::List(children.into())])
    }
  }
}

/// Inverse of `ExpressionTree`: reconstruct the expression a `Tree` represents.
/// A leaf `Tree[data, None]` gives `data`; an internal node `Tree[head,
/// {children}]` gives `head[TreeExpression[child], …]`, evaluated. A `head`
/// that is itself a tree (the "HeadTrees" structure) is reconstructed too.
fn tree_to_expression(e: &Expr) -> Option<Expr> {
  let (data, children) = tree_node(e)?;
  if children.is_empty() {
    return Some(data.clone());
  }
  let child_exprs: Vec<Expr> = children
    .iter()
    .map(|c| tree_to_expression(c))
    .collect::<Option<_>>()?;
  let head = if tree_node(data).is_some() {
    tree_to_expression(data)?
  } else {
    data.clone()
  };
  let call = match &head {
    Expr::Identifier(name) => Expr::FunctionCall {
      name: name.clone(),
      args: child_exprs.into(),
    },
    _ => Expr::CurriedCall {
      func: Box::new(head),
      args: child_exprs,
    },
  };
  crate::evaluator::evaluate_expr_to_expr(&call).ok()
}

/// `TreeRules[tree]`: a leaf `Tree[x, None]` becomes `x`, and an inner node
/// `Tree[x, {children}]` becomes `x -> {tree_rules(child), …}`. So
/// `Tree[1, {Tree[2, None], Tree[3, {Tree[4, None]}]}]` → `1 -> {2, 3 -> {4}}`.
fn tree_rules(e: &Expr) -> Option<Expr> {
  let (data, children) = tree_node(e)?;
  if children.is_empty() {
    return Some(data.clone());
  }
  let child_rules: Vec<Expr> = children
    .iter()
    .map(|c| tree_rules(c))
    .collect::<Option<_>>()?;
  Some(rule_expr(data.clone(), Expr::List(child_rules.into())))
}

// Number of edges on the longest path from the root to a leaf (leaf → 0).
fn tree_depth(e: &Expr) -> Option<i128> {
  let (_data, children) = tree_node(e)?;
  if children.is_empty() {
    return Some(0);
  }
  let mut max = 0;
  for c in children {
    max = max.max(tree_depth(c)?);
  }
  Some(1 + max)
}

// Number of leaf nodes (a leaf counts as 1).
fn tree_leaf_count(e: &Expr) -> Option<i128> {
  let (_data, children) = tree_node(e)?;
  if children.is_empty() {
    return Some(1);
  }
  let mut total = 0;
  for c in children {
    total += tree_leaf_count(c)?;
  }
  Some(total)
}

// Total number of nodes in the tree (root + all descendants).
fn tree_size(e: &Expr) -> Option<i128> {
  let (_data, children) = tree_node(e)?;
  let mut total = 1;
  for c in children {
    total += tree_size(c)?;
  }
  Some(total)
}

// RootTree truncation: keep `e` down to level `n` (None = Infinity, no
// truncation). A node at or below the cutoff loses its children — an internal
// node becomes `Tree[data, {}]`, a leaf `Tree[data, None]` keeps its None.
fn root_tree(e: &Expr, depth: i128, n: Option<i128>) -> Expr {
  let Expr::FunctionCall { name, args } = e else {
    return e.clone();
  };
  if name != "Tree" || args.len() != 2 {
    return e.clone();
  }
  let truncate = n.is_some_and(|n| depth >= n);
  let new_children = match &args[1] {
    Expr::List(_) if truncate => Expr::List(vec![].into()),
    Expr::List(cs) => Expr::List(
      cs.iter()
        .map(|c| root_tree(c, depth + 1, n))
        .collect::<Vec<_>>()
        .into(),
    ),
    other => other.clone(), // None leaf stays a leaf
  };
  call("Tree", vec![args[0].clone(), new_children])
}

// Parse a TreeLevel/Level spec into (lo, hi) bounds, where `hi == None` means
// Infinity. A bare integer n means {1, n}; {n} means {n, n}; {n1, n2} is a
// range; Infinity means {1, Infinity}. Negative bounds count from the bottom.
fn parse_tree_level_spec(e: &Expr) -> Option<(i128, Option<i128>)> {
  let as_bound = |x: &Expr| -> Option<Option<i128>> {
    match x {
      Expr::Integer(n) => Some(Some(*n)),
      _ if is_infinity_symbol(x) => Some(None),
      _ => None,
    }
  };
  match e {
    Expr::Integer(n) => Some((1, Some(*n))),
    _ if is_infinity_symbol(e) => Some((1, None)),
    Expr::List(items) if items.len() == 1 => {
      if let Expr::Integer(n) = &items[0] {
        Some((*n, Some(*n)))
      } else {
        None
      }
    }
    Expr::List(items) if items.len() == 2 => {
      let lo = match &items[0] {
        Expr::Integer(n) => *n,
        _ => return None,
      };
      let hi = as_bound(&items[1])?;
      Some((lo, hi))
    }
    _ => None,
  }
}

// Does a node at top-depth `l` with subtree depth `dpt` (= height + 1) fall
// within the level bounds (`lo`, `hi`)? Non-negative bounds measure from the
// root via `l`; negative bounds measure from the leaves via `dpt`.
fn tree_level_in_spec(l: i128, dpt: i128, lo: i128, hi: Option<i128>) -> bool {
  let lower_ok = if lo >= 0 { l >= lo } else { dpt <= -lo };
  let upper_ok = match hi {
    None => true,
    Some(h) if h >= 0 => l <= h,
    Some(h) => dpt >= -h,
  };
  lower_ok && upper_ok
}

// Collect the subtrees whose level falls within (`lo`, `hi`), in post-order
// (descendants before their parent, left to right). Returns the node's height
// (0 for a leaf), or None if `e` is not a tree.
fn tree_level(
  e: &Expr,
  depth: i128,
  lo: i128,
  hi: Option<i128>,
  out: &mut Vec<Expr>,
) -> Option<i128> {
  let (_data, children) = tree_node(e)?;
  let mut height = 0;
  for child in &children {
    let ch = tree_level(child, depth + 1, lo, hi, out)?;
    height = height.max(ch + 1);
  }
  if tree_level_in_spec(depth, height + 1, lo, hi) {
    out.push(e.clone());
  }
  Some(height)
}

// Collect positions of nodes whose data matches `pattern`, in post-order
// (descendants before their parent, left to right). The root's position is the
// empty path. `path` accumulates the current 1-based child indices; each
// emitted position is an Expr::List of integers. When `bounds` is `Some`, only
// nodes within that level spec are collected. Returns the node's height
// (0 for a leaf), or None if `e` is not a tree (so the caller can emit ::tree).
fn tree_position(
  e: &Expr,
  pattern: &Expr,
  depth: i128,
  bounds: Option<(i128, Option<i128>)>,
  path: &mut Vec<Expr>,
  out: &mut Vec<Expr>,
) -> Option<i128> {
  let (data, children) = tree_node(e)?;
  let mut height = 0;
  for (i, child) in children.iter().enumerate() {
    path.push(Expr::Integer((i + 1) as i128));
    let h = tree_position(child, pattern, depth + 1, bounds, path, out)?;
    height = height.max(h + 1);
    path.pop();
  }
  let in_level =
    bounds.is_none_or(|(lo, hi)| tree_level_in_spec(depth, height + 1, lo, hi));
  if in_level && list_helpers_ast::matches_pattern_ast(data, pattern) {
    out.push(Expr::List(path.clone().into()));
  }
  Some(height)
}

// Replace the subtree at `path` (1-based child indices) with `value`,
// returning the rebuilt tree. Returns None if `path` runs out of range or
// descends into a leaf (so the caller leaves the tree unchanged).
fn tree_set_at(tree: &Expr, path: &[i128], value: &Expr) -> Option<Expr> {
  if path.is_empty() {
    return Some(value.clone());
  }
  let Expr::FunctionCall { name, args } = tree else {
    return None;
  };
  if name != "Tree" || args.len() != 2 {
    return None;
  }
  let Expr::List(children) = &args[1] else {
    return None; // leaf: cannot descend
  };
  let idx = path[0];
  if idx < 1 || idx as usize > children.len() {
    return None;
  }
  let i = (idx - 1) as usize;
  let replaced = tree_set_at(&children[i], &path[1..], value)?;
  let mut new_children: Vec<Expr> = children.to_vec();
  new_children[i] = replaced;
  Some(call(
    "Tree",
    vec![args[0].clone(), Expr::List(new_children.into())],
  ))
}

// Canonicalize a TreeReplacePart replacement value: a Tree stays as-is (it has
// already been canonicalized by evaluation), any other value becomes a leaf.
fn tree_replacement_value(v: &Expr) -> Expr {
  if matches!(v, Expr::FunctionCall { name, args }
    if name == "Tree" && args.len() == 2)
  {
    v.clone()
  } else {
    call("Tree", vec![v.clone(), id_expr("None")])
  }
}

// Interpret a TreeInsert/TreeDelete position spec, which may be a bare integer
// `n` (shorthand for `{n}`) or a list of integers, as a 1-based path.
fn tree_pos_to_path(e: &Expr) -> Option<Vec<i128>> {
  match e {
    Expr::Integer(n) => Some(vec![*n]),
    Expr::List(_) => tree_position_path(e),
    _ => None,
  }
}

// Resolve a (possibly negative) 1-based index against a list of length `len`.
// `extra` is the count of slots beyond the end that the index may address:
// insertion allows index `len + 1` (append), deletion only `len`. Negative
// indices count from the end (-1 = the last existing slot). Returns the
// 0-based slot, or None if out of range.
fn resolve_tree_index(idx: i128, len: i128, extra: i128) -> Option<usize> {
  let pos = if idx < 0 { len + idx + 1 + extra } else { idx };
  if pos < 1 || pos > len + extra {
    None
  } else {
    Some((pos - 1) as usize)
  }
}

// TreeInsert[tree, child, pos]: insert `child` (wrapped as a leaf when it is not
// already a Tree) among the children reached by `path`; the last index gives the
// 1-based sibling position (supporting append at `len + 1` and negative indices
// counting from the end). Returns None when the path runs out of range or
// descends into a leaf, so the caller leaves the expression unevaluated.
fn tree_insert_at(tree: &Expr, path: &[i128], value: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = tree else {
    return None;
  };
  if name != "Tree" || args.len() != 2 {
    return None;
  }
  let Expr::List(children) = &args[1] else {
    return None; // leaf: cannot insert
  };
  let len = children.len() as i128;
  let mut new_children: Vec<Expr> = children.to_vec();
  if path.len() == 1 {
    let slot = resolve_tree_index(path[0], len, 1)?;
    new_children.insert(slot, tree_replacement_value(value));
  } else {
    let i = resolve_tree_index(path[0], len, 0)?;
    new_children[i] = tree_insert_at(&children[i], &path[1..], value)?;
  }
  Some(call(
    "Tree",
    vec![args[0].clone(), Expr::List(new_children.into())],
  ))
}

// TreeDelete[tree, pos]: remove the child reached by `path` (the last index
// selects the sibling, the rest navigate into the children). The parent keeps a
// possibly-empty children list, so deleting a node's only child yields
// `Tree[data, {}]` rather than a leaf. Returns None on out-of-range or leaf
// descent.
fn tree_delete_at(tree: &Expr, path: &[i128]) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = tree else {
    return None;
  };
  if name != "Tree" || args.len() != 2 {
    return None;
  }
  let Expr::List(children) = &args[1] else {
    return None; // leaf: cannot delete
  };
  let len = children.len() as i128;
  let i = resolve_tree_index(path[0], len, 0)?;
  let mut new_children: Vec<Expr> = children.to_vec();
  if path.len() == 1 {
    new_children.remove(i);
  } else {
    new_children[i] = tree_delete_at(&children[i], &path[1..])?;
  }
  Some(call(
    "Tree",
    vec![args[0].clone(), Expr::List(new_children.into())],
  ))
}

// Destructure a rule `lhs -> rhs` (or :>) into its two parts. Also matches
// `Rule`/`RuleDelayed` written as a plain `FunctionCall` — the shape
// `Uncompress` reconstructs a stored rule as, rather than the dedicated
// `Expr::Rule`/`Expr::RuleDelayed` variant the parser produces for literal
// `->`/`:>` syntax.
pub(crate) fn as_rule(e: &Expr) -> Option<(&Expr, &Expr)> {
  match e {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => Some((pattern, replacement)),
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      Some((&args[0], &args[1]))
    }
    _ => None,
  }
}

// Navigate from `tree` along `path` (1-based child indices) to a subtree.
// Returns None if any index is out of range or steps into a leaf.
fn tree_navigate(tree: &Expr, path: &[i128]) -> Option<Expr> {
  if path.is_empty() {
    return Some(tree.clone());
  }
  let (_data, children) = tree_node(tree)?;
  let idx = path[0];
  if idx < 1 || idx as usize > children.len() {
    return None;
  }
  let child = children[(idx - 1) as usize];
  tree_navigate(child, &path[1..])
}

// Interpret an Expr::List of integers as a position path. Returns None if any
// element is not an integer.
fn tree_position_path(e: &Expr) -> Option<Vec<i128>> {
  if let Expr::List(items) = e {
    items
      .iter()
      .map(|x| match x {
        Expr::Integer(n) => Some(*n),
        _ => None,
      })
      .collect()
  } else {
    None
  }
}

// TreeMap[f, tree]: apply `func` to the data of every node, preserving the
// tree structure (the `None` leaf-marker is kept as-is). Returns Ok(None) if
// `e` is not a tree.
fn tree_map(func: &Expr, e: &Expr) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args } = e else {
    return Ok(None);
  };
  if name != "Tree" || args.len() != 2 || tree_node(e).is_none() {
    return Ok(None);
  }
  let new_data = list_helpers_ast::apply_func_ast(func, &args[0])?;
  let new_children = match &args[1] {
    Expr::List(cs) => {
      let mut mapped = Vec::with_capacity(cs.len());
      for c in cs {
        match tree_map(func, c)? {
          Some(x) => mapped.push(x),
          None => return Ok(None),
        }
      }
      Expr::List(mapped.into())
    }
    other => other.clone(), // None (leaf) or other spec kept verbatim
  };
  Ok(Some(call("Tree", vec![new_data, new_children])))
}

// Count nodes (root + all descendants) whose data matches `pattern`. When
// `bounds` is `Some`, only nodes within that level spec are counted. Returns
// (count, height) where height is 0 for a leaf, or None if `e` is not a tree.
fn tree_count(
  e: &Expr,
  pattern: &Expr,
  depth: i128,
  bounds: Option<(i128, Option<i128>)>,
) -> Option<(i128, i128)> {
  let (data, children) = tree_node(e)?;
  let mut count = 0;
  let mut height = 0;
  for c in &children {
    let (sub, h) = tree_count(c, pattern, depth + 1, bounds)?;
    count += sub;
    height = height.max(h + 1);
  }
  let in_level =
    bounds.is_none_or(|(lo, hi)| tree_level_in_spec(depth, height + 1, lo, hi));
  if in_level && list_helpers_ast::matches_pattern_ast(data, pattern) {
    count += 1;
  }
  Some((count, height))
}

// TreeFold[f, tree]: a leaf folds to its data; an inner node with data `d`
// and children `c1..cn` folds to f[d, {fold(c1), ..., fold(cn)}].
// Returns Ok(None) if `e` is not a tree.
fn tree_fold(func: &Expr, e: &Expr) -> Result<Option<Expr>, InterpreterError> {
  let Some((data, children)) = tree_node(e) else {
    return Ok(None);
  };
  if children.is_empty() {
    return Ok(Some(data.clone()));
  }
  let mut folded = Vec::with_capacity(children.len());
  for c in children {
    match tree_fold(func, c)? {
      Some(v) => folded.push(v),
      None => return Ok(None),
    }
  }
  let result = list_helpers_ast::apply_func_to_two_args(
    func,
    data,
    &Expr::List(folded.into()),
  )?;
  Ok(Some(result))
}

/// Extract (values, weights) from a canonical
/// `WeightedData[Automatic, {data, weights}]` object.
pub(crate) fn weighted_data_parts(e: &Expr) -> Option<(Vec<Expr>, Vec<Expr>)> {
  if let Expr::FunctionCall { name, args } = e
    && name == "WeightedData"
    && args.len() == 2
    && matches!(&args[0], Expr::Identifier(s) if s == "Automatic")
    && let Expr::List(pair) = &args[1]
    && pair.len() == 2
    && let (Expr::List(d), Expr::List(w)) = (&pair[0], &pair[1])
    && d.len() == w.len()
    && !d.is_empty()
  {
    return Some((d.to_vec(), w.to_vec()));
  }
  None
}

/// Reports a list with lists below the levels it is rectangular in.
fn report_ragged_array(name: &str, array: &Expr) {
  let mut level: Vec<&Expr> = vec![array];
  while level.iter().all(|e| matches!(e, Expr::List(_))) {
    let rows: Vec<&crate::ExprList> = level
      .iter()
      .filter_map(|e| match e {
        Expr::List(items) => Some(items),
        _ => None,
      })
      .collect();
    let Some(len) = rows.first().map(|r| r.len()).filter(|len| *len > 0) else {
      return;
    };
    if rows.iter().any(|r| r.len() != len) {
      break;
    }
    level = rows.into_iter().flat_map(|r| r.iter()).collect();
  }
  if level.iter().any(|e| matches!(e, Expr::List(_))) {
    crate::emit_message(&format!(
      "{name}::rect: Nonrectangular array encountered."
    ));
  }
}

/// Build `Plus[terms...]` and evaluate it.
fn eval_plus(terms: Vec<Expr>) -> Result<Expr, InterpreterError> {
  evaluate_expr_to_expr(&plus(terms))
}

/// Mean/Variance/StandardDeviation/Median of a WeightedData object, computed
/// exactly. The weighted mean is Σwᵢxᵢ/Σwᵢ and the (population) weighted
/// variance is Σwᵢ(xᵢ−μ)²/Σwᵢ. The weighted median is the smallest value, in
/// value order, whose cumulative weight reaches half the total.
fn weighted_data_stat(
  stat: &str,
  data: &[Expr],
  weights: &[Expr],
) -> Result<Expr, InterpreterError> {
  let total_w = eval_plus(weights.to_vec())?;
  // Weighted mean μ = Σ(wᵢ xᵢ) / Σwᵢ.
  let times = |a: Expr, b: Expr| times(vec![a, b]);
  let weighted_sum = eval_plus(
    data
      .iter()
      .zip(weights)
      .map(|(x, w)| times(w.clone(), x.clone()))
      .collect(),
  )?;
  let mean = evaluate_expr_to_expr(&div(weighted_sum, total_w.clone()))?;
  match stat {
    "Mean" => Ok(mean),
    "Variance" | "StandardDeviation" => {
      // Σ wᵢ (xᵢ − μ)².
      let diff = |x| call("Subtract", vec![x, mean.clone()]);
      let sq = |x| pow(x, Expr::Integer(2));
      let sq_sum = eval_plus(
        data
          .iter()
          .zip(weights)
          .map(|(x, w)| times(w.clone(), sq(diff(x.clone()))))
          .collect(),
      )?;
      let variance = evaluate_expr_to_expr(&div(sq_sum, total_w))?;
      if stat == "Variance" {
        Ok(variance)
      } else {
        evaluate_expr_to_expr(&call1("Sqrt", variance))
      }
    }
    "Median" => {
      // Sort (value, weight) by numeric value, then take the first value whose
      // running weight reaches half of the total.
      let val = |e: &Expr| -> f64 {
        crate::functions::math_ast::expr_to_f64(e)
          .or_else(|| {
            evaluate_expr_to_expr(&call1("N", e.clone()))
              .ok()
              .and_then(|n| crate::functions::math_ast::expr_to_f64(&n))
          })
          .unwrap_or(f64::INFINITY)
      };
      let mut pairs: Vec<(Expr, Expr, f64)> = data
        .iter()
        .zip(weights)
        .map(|(x, w)| (x.clone(), w.clone(), val(x)))
        .collect();
      pairs.sort_by(|a, b| {
        a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal)
      });
      let total = pairs
        .iter()
        .filter_map(|(_, w, _)| crate::functions::math_ast::expr_to_f64(w))
        .sum::<f64>();
      let half = total / 2.0;
      let mut cum = 0.0;
      for (x, w, _) in &pairs {
        cum += crate::functions::math_ast::expr_to_f64(w).unwrap_or(0.0);
        if cum >= half {
          return Ok(x.clone());
        }
      }
      Ok(pairs.last().map_or(Expr::Integer(0), |(x, _, _)| x.clone()))
    }
    _ => unreachable!(),
  }
}

/// Evaluate `result` when it was pulled out of a held expression.
///
/// Extracting a part of `Hold[1 + 1]` lifts the subexpression out of the
/// wrapper that was suppressing evaluation, so `First[Hold[1 + 1]]` is 2.
/// Results extracted from an ordinary expression are already evaluated, so
/// they are returned untouched rather than paying for a second traversal.
/// HoldRest keeps First's / Last's default argument unevaluated, so it is only
/// computed when there is no element to return (`First[{1, 2}, Print["x"]]`
/// prints nothing). Once it *is* the answer it has to evaluate.
fn evaluate_used_default(
  result: Expr,
  default: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  let render =
    |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Input);
  match default {
    Some(d) if render(&result) == render(d) => evaluate_expr_to_expr(&result),
    _ => Ok(result),
  }
}

fn evaluate_if_unheld(
  name: &str,
  source: &Expr,
  result: Expr,
) -> Result<Expr, InterpreterError> {
  // A call that declined to extract anything (and has already reported why)
  // must be left alone; re-evaluating it would just repeat the message.
  let render =
    |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Input);
  let declined = match &result {
    Expr::FunctionCall { name: n, args } if n == name => {
      args.first().is_some_and(|a| render(a) == render(source))
    }
    _ => false,
  };
  if declined || !crate::evaluator::core_eval::head_holds_arguments(source) {
    return Ok(result);
  }
  evaluate_expr_to_expr(&result)
}

/// Evaluate what a structural operation rebuilt under the head of a
/// non-list `source`, so `Take[a + b, 1]` is `a` rather than `Plus[a]`. A
/// holding head (`Hold[1 + 1, b]`) keeps its parts unevaluated, and a call
/// that declined to operate is left alone.
fn evaluate_rebuilt_head(
  name: &str,
  source: &Expr,
  result: Expr,
) -> Result<Expr, InterpreterError> {
  // A result with the function's own head is the call returned unevaluated,
  // unless it was rebuilt from a source with that head:
  // `Take[Take[1, 1], 1]` is `Take[1]`, evaluated to 1.
  let unevaluated = matches!(&result, Expr::FunctionCall { name: n, args }
  if n == name
    && (!matches!(source, Expr::FunctionCall { name: s, .. } if s == name)
      || args.first().is_some_and(|first| {
        crate::evaluator::pattern_matching::expr_equal(first, source)
      })));
  let rebuilt = !matches!(source, Expr::List(_) | Expr::Association(_))
    && !crate::functions::predicate_ast::is_atomic_number(source)
    && !unevaluated;
  if !rebuilt || crate::evaluator::core_eval::head_holds_arguments(source) {
    return Ok(result);
  }
  evaluate_expr_to_expr(&result)
}

/// A structural operation on an expression with a general head
/// (`RotateLeft[f[a, b]]`, `Accumulate[a - b]`) rearranges that head's
/// arguments, and the rebuilt expression is evaluated like any other:
/// `RotateLeft[BinCounts[x, {0, 3}]]` is `BinCounts[{0, 3}, x]` evaluated,
/// and `Accumulate[a - b]` is `2 a - b`. Lists and held heads stay as built.
fn evaluate_rebuilt(
  subject: &Expr,
  result: Expr,
) -> Result<Expr, InterpreterError> {
  let (
    Expr::FunctionCall { name: before, .. },
    Expr::FunctionCall { name: after, .. },
  ) = (subject, &result)
  else {
    return Ok(result);
  };
  if before != after || expr_to_string(subject) == expr_to_string(&result) {
    return Ok(result);
  }
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// The list a `NumericArray[data, type]` holds, for the operations that
/// report on the array rather than on the wrapper — `Dimensions`,
/// `ArrayDepth`, `Normal`. Returns None for anything else.
pub(crate) fn numeric_array_payload(expr: &Expr) -> Option<&Expr> {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "NumericArray"
        && args.len() == 2
        && matches!(&args[0], Expr::List(_)) =>
    {
      Some(&args[0])
    }
    _ => None,
  }
}

/// A `SparseArray` or a structured matrix.
fn is_array_object(e: &Expr) -> bool {
  list_helpers_ast::is_sparse_array_object(e)
    || crate::functions::linear_algebra_ast::is_structured_matrix(e)
}

fn contains_array_object(e: &Expr) -> bool {
  match e {
    e if is_array_object(e) => true,
    Expr::List(items) => items.iter().any(contains_array_object),
    _ => false,
  }
}

/// `e` with every array object inside its lists replaced by its dense form.
fn densify_nested_arrays(e: &Expr) -> Result<Expr, InterpreterError> {
  match e {
    e if is_array_object(e) => crate::evaluator::evaluate_function_call_ast(
      "Normal",
      std::slice::from_ref(e),
    ),
    Expr::List(items) => Ok(Expr::List(
      items
        .iter()
        .map(densify_nested_arrays)
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    )),
    other => Ok(other.clone()),
  }
}

/// `FirstPosition`, `FirstCase` and `SelectFirst` are `HoldRest` only so
/// that their default (the third argument) is evaluated just when it is
/// returned; every other argument is evaluated up front, as in Wolfram.
fn with_held_default(
  args: &[Expr],
  f: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let pending = Expr::Identifier("Internal`FirstDefaultPending".to_string());
  let mut prepared = Vec::with_capacity(args.len());
  // A `Heads -> …` option in the third slot is not a default.
  let holds_default = !matches!(args.get(2),
    Some(Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. })
      if matches!(pattern.as_ref(), Expr::Identifier(h) if h == "Heads"));
  for (i, arg) in args.iter().enumerate() {
    prepared.push(match i {
      0 => arg.clone(),
      2 if holds_default => pending.clone(),
      _ => crate::evaluator::evaluate_expr_to_expr(arg)?,
    });
  }
  let result = f(&prepared)?;
  if matches!(&result, Expr::Identifier(n) if n == "Internal`FirstDefaultPending")
  {
    return crate::evaluator::evaluate_expr_to_expr(&args[2]);
  }
  // An unevaluated call echoes the default as written.
  Ok(match args.get(2) {
    Some(default) if holds_default => {
      crate::functions::polynomial_ast::solve::substitute_expr(
        &result, &pending, default,
      )
    }
    _ => result,
  })
}

/// `BlockMap[f, list, n, d]`: `f` applied to every block of the partition of
/// `list` into blocks of size `n` (or `{n1, n2, …}` over the leading levels)
/// at offset `d`.
fn block_map_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let echo = || Ok(unevaluated("BlockMap", args));
  let positive = |e: &Expr| matches!(e, Expr::Integer(n) if (1..=i64::MAX as i128).contains(n));
  // An atom has no blocks, whatever their size.
  if args.len() > 3
    && matches!(&args[1], Expr::Integer(_) | Expr::Real(_) | Expr::String(_))
  {
    crate::emit_message(
      "BlockMap::ldep: The expression has insufficient depth 1.",
    );
    return echo();
  }
  for (i, spec) in args[2..].iter().enumerate() {
    let valid = match spec {
      Expr::List(sizes) => !sizes.is_empty() && sizes.iter().all(positive),
      // The last blocks may be shorter.
      Expr::FunctionCall { name, args: size }
        if i == 0 && name == "UpTo" && size.len() == 1 =>
      {
        positive(&size[0])
      }
      other => positive(other),
    };
    if !valid {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "BlockMap::ilsmp: The specified argument ",
        spec,
        " should be a single or a list of positive machine-sized integers.",
      ));
      return echo();
    }
  }
  let depth = |spec: &Expr| match spec {
    Expr::List(sizes) => sizes.len(),
    _ => 1,
  };
  let levels = depth(&args[2]);
  if !matches!(&args[1], Expr::List(_) | Expr::FunctionCall { .. }) {
    crate::emit_message(
      "BlockMap::ldep: The expression has insufficient depth 1.",
    );
    return echo();
  }
  if let Some(offset) = args.get(3)
    && matches!(offset, Expr::List(_))
    && depth(offset) != levels
  {
    crate::emit_message(&format!(
      "BlockMap::dncpat: The specified arguments {} and {} should have the same length.",
      crate::syntax::expr_to_output(&args[2]),
      crate::syntax::expr_to_output(offset)
    ));
    return echo();
  }
  // The array depth of the subject bounds the number of block levels.
  let dimensions = crate::evaluator::evaluate_function_call_ast(
    "Dimensions",
    std::slice::from_ref(&args[1]),
  )?;
  if let Expr::List(dims) = &dimensions
    && levels > dims.len().max(1)
  {
    crate::emit_message(&format!(
      "BlockMap::ndep: The length {levels} of the specified block size should not be greater than {}.",
      dims.len()
    ));
    return echo();
  }
  // Blocks under a head that takes no such arguments are no calls of it.
  let blocks = crate::quietly(|| {
    crate::evaluator::evaluate_function_call_ast("Partition", &args[1..])
  })?;
  // `Partition` keeps the head of its subject; the blocks are collected in
  // lists down to the last block level.
  fn apply(
    f: &Expr,
    blocks: &Expr,
    level: usize,
  ) -> Result<Expr, InterpreterError> {
    let items = match blocks {
      Expr::List(items) => items,
      Expr::FunctionCall { args, .. } => args,
      other => return Ok(other.clone()),
    };
    let mapped: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|b| {
        if level > 1 {
          apply(f, b, level - 1)
        } else {
          crate::evaluator::apply_function_to_arg(f, b)
        }
      })
      .collect();
    Ok(Expr::List(mapped?.into()))
  }
  apply(&args[0], &blocks, levels)
}

/// The overhang parameter of `Partition` for blocks of size `size` in its
/// plain form: `k` for `{k}` and `{{k}}`, `{kL, kR}` for `{{kL}, {kR}}`. `Err`
/// with the dimensions of the parameter and of the block when they differ,
/// `None` when there is nothing to rewrite.
fn partition_overhang(
  size: &Expr,
  overhang: &Expr,
) -> Option<Result<Expr, (usize, usize)>> {
  let rank = match size {
    Expr::List(sizes) => sizes.len(),
    _ => 1,
  };
  let Expr::List(sides) = overhang else {
    return None;
  };
  if !(1..=2).contains(&sides.len()) {
    return Some(Err((sides.len(), rank)));
  }
  let mut plain = Vec::with_capacity(sides.len());
  for side in sides {
    match side {
      Expr::List(each) if each.len() != rank => {
        return Some(Err((each.len(), rank)));
      }
      Expr::List(each) if rank == 1 => plain.push(each[0].clone()),
      other => plain.push(other.clone()),
    }
  }
  if let [both] = plain.as_slice() {
    return Some(Ok(if matches!(both, Expr::List(_)) {
      Expr::List(vec![both.clone(), both.clone()].into())
    } else {
      both.clone()
    }));
  }
  let plain = Expr::List(plain.into());
  (!crate::evaluator::expr_equal(&plain, overhang)).then_some(Ok(plain))
}

/// `head::lenarg`: a length is missing.
fn report_missing_length(head: &str) {
  crate::emit_message(&format!(
    "{head}::lenarg: {head} requires a length specification."
  ));
}

pub fn dispatch_list_operations(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  // The infinities are `DirectedInfinity` calls to the functions that take
  // their first argument apart: `Last[-Infinity]` is `-1`,
  // `Take[Infinity, 1]` is `Infinity`.
  if matches!(
    name,
    "First"
      | "Last"
      | "Rest"
      | "Most"
      | "Take"
      | "Drop"
      | "Sort"
      | "SortBy"
      | "RotateLeft"
      | "RotateRight"
      | "Append"
      | "Prepend"
      | "Insert"
      | "Delete"
      | "ReplacePart"
      | "Extract"
      | "Select"
      | "MapIndexed"
      | "MapAt"
      | "Reverse"
      | "Riffle"
      | "Partition"
      | "Flatten"
      | "Cases"
      | "DeleteCases"
      | "Position"
      | "Count"
      | "Level"
      | "Depth"
      | "Length"
      | "Scan"
  ) && let Some(first) = args.first()
    && let Some(children) =
      crate::functions::expr_form::infinity_children(first)
  {
    let mut directed = args.to_vec();
    directed[0] = Expr::FunctionCall {
      name: "DirectedInfinity".to_string(),
      args: children.into(),
    };
    return Some(
      crate::evaluator::evaluate_function_call_ast(name, &directed).and_then(
        |r| match &r {
          // Unevaluated: `SortBy[Infinity]` is an operator.
          Expr::FunctionCall { name: head, .. } if head == name => {
            Ok(unevaluated(name, args))
          }
          _ => crate::evaluator::evaluate_expr_to_expr(&r),
        },
      ),
    );
  }
  // The parallel functions' options (Method, DistributedContexts,
  // ProgressReporting) only steer how the work is spread over parallel
  // kernels, which never changes the result; Woxi evaluates sequentially.
  if (name.starts_with("Parallel") || matches!(name, "Parallelize" | "WaitAll"))
    && args.len() > 1
  {
    let (positional, opts) = super::split_trailing_options(args);
    if !opts.is_empty()
      && !positional.is_empty()
      && opts.iter().all(|(o, _)| {
        matches!(
          o.as_str(),
          "Method" | "DistributedContexts" | "ProgressReporting"
        )
      })
    {
      return Some(crate::evaluator::evaluate_function_call_ast(
        name, positional,
      ));
    }
  }
  // These walk the level-1 parts of their list argument; a SparseArray's
  // are its elements or rows, as `Part` gives them (`First[s]` is a sparse
  // row). Deeper level specs see the dense array.
  let list_position = match name {
    "First" | "Last" | "Select" | "Accumulate" => Some(0),
    "MapIndexed" if args.len() == 2 => Some(1),
    _ => None,
  };
  if let Some(k) = list_position
    && let Some(parts) =
      args.get(k).and_then(list_helpers_ast::sparse_array_parts)
  {
    let mut new_args = args.to_vec();
    new_args[k] = Expr::List(parts.into());
    return Some(crate::evaluator::evaluate_function_call_ast(
      name, &new_args,
    ));
  }
  if matches!(name, "Map" | "MapIndexed")
    && args.len() == 3
    && let Some(dense) = list_helpers_ast::densify_sparse_array(&args[1])
  {
    let mut new_args = args.to_vec();
    new_args[1] = dense;
    return Some(crate::evaluator::evaluate_function_call_ast(
      name, &new_args,
    ));
  }
  // `Thread[f[…, s, …]]` threads over a SparseArray's parts.
  if name == "Thread"
    && let Some(Expr::FunctionCall {
      name: head,
      args: inner,
    }) = args.first()
    && inner
      .iter()
      .any(|a| list_helpers_ast::sparse_array_background(a).is_some())
  {
    let threaded: Option<Vec<Expr>> = inner
      .iter()
      .map(|a| {
        if list_helpers_ast::sparse_array_background(a).is_some() {
          list_helpers_ast::sparse_array_parts(a).map(|p| Expr::List(p.into()))
        } else {
          Some(a.clone())
        }
      })
      .collect();
    if let Some(threaded) = threaded {
      let mut new_args = args.to_vec();
      new_args[0] = Expr::FunctionCall {
        name: head.clone(),
        args: threaded.into(),
      };
      return Some(crate::evaluator::evaluate_function_call_ast(
        name, &new_args,
      ));
    }
  }
  // An atom other than a symbol where a list or association belongs is
  // lsa, each one reported.
  if matches!(
    name,
    "ContainsAll"
      | "ContainsAny"
      | "ContainsNone"
      | "ContainsOnly"
      | "ContainsExactly"
  ) && (args.len() == 2 || args.len() == 3)
  {
    let bad: Vec<&Expr> = args[..2]
      .iter()
      .filter(|a| {
        list_helpers_ast::sorting::is_atomic_arg(a)
          && !matches!(a, Expr::Identifier(n) | Expr::Constant(n) if n != "I")
      })
      .collect();
    if !bad.is_empty() {
      for a in bad {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{name}::lsa: List or association expected instead of "),
          a,
          ".",
        ));
      }
      return Some(Ok(unevaluated(name, args)));
    }
  }
  // The set-membership predicates compare associations by their VALUES as sets
  // (like SubsetQ/DisjointQ), and either argument may be a list or association.
  // Convert association operands to their value lists and retry.
  if matches!(
    name,
    "ContainsAll"
      | "ContainsAny"
      | "ContainsNone"
      | "ContainsOnly"
      | "ContainsExactly"
  ) && (args.len() == 2 || args.len() == 3)
    && args[..2].iter().any(|a| matches!(a, Expr::Association(_)))
  {
    let converted: Vec<Expr> = args
      .iter()
      .enumerate()
      .map(|(i, a)| match a {
        Expr::Association(pairs) if i < 2 => {
          Expr::List(pairs.iter().map(|(_, v)| v.clone()).collect())
        }
        other => other.clone(),
      })
      .collect();
    return dispatch_list_operations(name, &converted);
  }

  if name == "Take"
    && let Some(Expr::FunctionCall {
      name: h,
      args: sa_args,
    }) = args.first()
    && h == "SparseArray"
    && let Some(result) =
      list_helpers_ast::sparse_array_take(sa_args, &args[1..])
  {
    return Some(result);
  }

  // (Levels that are not there are reported of the arrays as they are.)
  if name == "Flatten"
    && let [subject, levels @ Expr::List(groups)] = args
    && contains_array_object(subject)
    && let Some(levels_wanted) = groups
      .iter()
      .map(|group| match group {
        Expr::List(group) if !group.is_empty() => Some(group.to_vec()),
        _ => None,
      })
      .collect::<Option<Vec<_>>>()
    && let Ok(dense) = densify_nested_arrays(subject)
    && let depth = list_helpers_ast::flatten_together_depth(&dense, "List")
    && let Some(level) = levels_wanted
      .iter()
      .flatten()
      .find(|l| matches!(l, Expr::Integer(l) if *l > depth as i128))
    && levels_wanted
      .iter()
      .flatten()
      .all(|l| matches!(l, Expr::Integer(1..)))
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Flatten::fldep: Level {} specified in {} exceeds the levels, {}, \
       which can be flattened together in {}.",
      &[level, levels, &Expr::Integer(depth as i128), subject],
    ));
    return Some(Ok(unevaluated(name, args)));
  }

  // A list of SparseArray blocks (`ArrayFlatten[{{s, s}, {s, s}}]`,
  // `Flatten[{{s, s}}, {{1, 3}, {2, 4}}]`) is an array like any other: its
  // blocks are densified first, and a glued block array is sparse again.
  if (name == "ArrayFlatten"
    && args
      .first()
      .is_some_and(list_helpers_ast::is_sparse_array_object))
    || matches!(name, "Flatten" | "ArrayFlatten")
      && matches!(args.first(), Some(Expr::List(items)) if items.iter().any(contains_array_object))
  {
    let dense = match densify_nested_arrays(&args[0]) {
      Ok(d) => d,
      Err(e) => return Some(Err(e)),
    };
    let mut new_args = args.to_vec();
    new_args[0] = dense;
    let result = dispatch_list_operations(name, &new_args)?;
    // One dense block makes the whole array dense.
    let sparse = match &args[0] {
      Expr::List(rows) => !rows
        .iter()
        .filter_map(|row| match row {
          Expr::List(blocks) => Some(blocks),
          _ => None,
        })
        .flatten()
        .any(|block| {
          !matches!(block, Expr::Integer(0))
            && !list_helpers_ast::is_sparse_array_object(block)
            || crate::functions::linear_algebra_ast::is_structured_matrix(block)
        }),
      _ => true,
    };
    if name == "ArrayFlatten" && sparse {
      return Some(result.and_then(|r| {
        if matches!(&r, Expr::List(_)) {
          crate::evaluator::evaluate_function_call_ast("SparseArray", &[r])
        } else {
          Ok(r)
        }
      }));
    }
    return Some(result);
  }

  // Shape-preserving list operations that take a SparseArray as their first
  // argument return a SparseArray in wolframscript. Densify it via Normal, run
  // the operation on the dense elements, then re-wrap the list result as a
  // SparseArray. Without this the operation would mangle the SparseArray's
  // internal representation instead of its elements.
  // A matrix SparseArray transposes on its stored entries; densifying an
  // 8192 x 8192 array for it would take gigabytes.
  if name == "Transpose"
    && args.len() == 1
    && let Expr::FunctionCall { name: h, args: sa } = &args[0]
    && h == "SparseArray"
    && let [Expr::Identifier(auto), Expr::List(dims), background, csr] =
      sa.as_slice()
    && auto == "Automatic"
    && let [Expr::Integer(r), Expr::Integer(c)] = dims.as_slice()
    && *r > 0
    && *c > 0
  {
    let dims = [*r as usize, *c as usize];
    let entries: Vec<(Vec<usize>, Expr)> =
      list_helpers_ast::sparse_array_extract_rules(&dims, csr)
        .into_iter()
        .map(|(pos, v)| (vec![pos[1] as usize, pos[0] as usize], v))
        .collect();
    return Some(Ok(build_sparse_array_csr(
      &[dims[1], dims[0]],
      background,
      &entries,
    )));
  }

  if matches!(
    name,
    "Take"
      | "Drop"
      | "Most"
      | "Rest"
      | "Reverse"
      | "RotateLeft"
      | "RotateRight"
      | "Flatten"
      | "Append"
      | "Prepend"
      | "Insert"
      | "Delete"
      | "Partition"
      | "PadLeft"
      | "PadRight"
      | "ArrayPad"
      | "Diagonal"
      | "Transpose"
  ) && !args.is_empty()
    && matches!(&args[0], Expr::FunctionCall { name: h, .. } if h == "SparseArray")
  {
    let normal = match crate::evaluator::evaluate_function_call_ast(
      "Normal",
      &[args[0].clone()],
    ) {
      Ok(n) => n,
      Err(e) => return Some(Err(e)),
    };
    // An invalid SparseArray (positions that are not integers) does not
    // densify: Normal hands it back, redispatching it recursed forever, and
    // it is treated as the plain expression it is instead.
    if matches!(&normal, Expr::List(_)) {
      let mut new_args = args.to_vec();
      new_args[0] = normal;
      // A SparseArray operand that is spliced in as an element stands for
      // the list it represents, so `Append[vector, sparseRow]` is a ragged
      // list rather than a vector holding an opaque object.
      for a in new_args.iter_mut().skip(1) {
        if matches!(&*a, Expr::FunctionCall { name: h, .. } if h == "SparseArray")
          && let Ok(n @ Expr::List(_)) =
            crate::evaluator::evaluate_function_call_ast(
              "Normal",
              std::slice::from_ref(&*a),
            )
        {
          *a = n;
        }
      }
      let result = dispatch_list_operations(name, &new_args)?;
      return Some(result.and_then(|r| {
        // Only a full array goes back to sparse storage; a ragged result
        // (a row appended to a vector, say) stays the plain list it is.
        let is_array = matches!(&r, Expr::List(_))
          && matches!(
            crate::evaluator::evaluate_function_call_ast(
              "ArrayQ",
              std::slice::from_ref(&r),
            ),
            Ok(Expr::Identifier(ref t)) if t == "True"
          );
        if is_array {
          crate::evaluator::evaluate_function_call_ast("SparseArray", &[r])
        } else {
          Ok(r)
        }
      }));
    }
  }

  match name {
    // Map does not traverse a NumericArray: `Map::bnadis`, unevaluated.
    "Map" if args.len() >= 2 && numeric_array_payload(&args[1]).is_some() => {
      crate::emit_message(
        "Map::bnadis: The function Map does not currently support traversal of NumericArray objects. Consider using Normal to convert NumericArray objects to normal expressions before calling Map.",
      );
      return Some(Ok(unevaluated("Map", args)));
    }
    // An atom has nothing to share out: ParallelMap says so and maps
    // sequentially.
    "ParallelMap"
      if (2..=4).contains(&args.len())
        && matches!(
          &args[1],
          Expr::Integer(_)
            | Expr::BigInteger(_)
            | Expr::Real(_)
            | Expr::BigFloat(..)
            | Expr::String(_)
            | Expr::Identifier(_)
            | Expr::Constant(_)
        ) =>
    {
      crate::emit_message(
        "ParallelMap::nopar1a: This form of ParallelMap[\u{2026}] cannot be \
         parallelized; proceeding with sequential evaluation.",
      );
      return Some(crate::evaluator::evaluate_function_call_ast("Map", args));
    }
    "Map" | "ParallelMap" if args.len() == 2 => {
      return Some(list_helpers_ast::map_ast(&args[0], &args[1]));
    }
    "Map" | "ParallelMap" if args.len() == 3 => {
      return Some(list_helpers_ast::map_with_level_ast(
        &args[0], &args[1], &args[2],
      ));
    }
    // Map[f, expr, levelspec, Heads -> True|False]
    "Map" | "ParallelMap" if args.len() == 4 => {
      let heads = match &args[3] {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(h) if h == "Heads") => {
          match replacement.as_ref() {
            Expr::Identifier(v) if v == "True" => Some(true),
            Expr::Identifier(v) if v == "False" => Some(false),
            _ => None,
          }
        }
        _ => None,
      };
      return Some(match heads {
        Some(h) => list_helpers_ast::map_with_level_heads_ast(
          &args[0], &args[1], &args[2], h,
        ),
        None => Ok(unevaluated(name, args)),
      });
    }
    // MapAll[f, expr] is Map[f, expr, {0, Infinity}], with Heads -> h
    // passed on.
    "MapAll" if args.len() == 2 || args.len() == 3 => {
      let heads = match args.get(2).map(crate::functions::expr_form::rule_parts)
      {
        None => false,
        Some(Some((Expr::Identifier(lhs), Expr::Identifier(rhs), _)))
          if lhs == "Heads" && (rhs == "True" || rhs == "False") =>
        {
          rhs == "True"
        }
        _ => return Some(Ok(unevaluated("MapAll", args))),
      };
      let levels = Expr::List(
        vec![Expr::Integer(0), Expr::Identifier("Infinity".to_string())].into(),
      );
      return Some(list_helpers_ast::map_with_level_heads_ast(
        &args[0], &args[1], &levels, heads,
      ));
    }
    // A graph has no parts.
    "MapAt" if args.len() == 3 && is_graph_object(&args[1]) => {
      let position = match &args[2] {
        list @ Expr::List(_) => list.clone(),
        one => Expr::List(vec![one.clone()].into()),
      };
      crate::emit_message(&crate::syntax::format_message_slots(
        "MapAt::partw: Part {} of {} does not exist.",
        &[&position, &args[1]],
      ));
      return Some(Ok(unevaluated("MapAt", args)));
    }
    "ReplacePart" if args.len() == 2 && is_graph_object(&args[0]) => {
      return Some(Ok(args[0].clone()));
    }
    "MapAt" if args.len() == 3 => {
      return Some(list_helpers_ast::map_at_ast(&args[0], &args[1], &args[2]));
    }
    // ReplaceAt[expr, rules, pos] — apply `rules` to the parts of expr at
    // position pos, using the same position specification as Position/MapAt.
    // It is exactly MapAt[Replace[#, rules] &, expr, pos]: each targeted part
    // is transformed by the first matching rule (unmatched parts are left
    // unchanged). The 2-argument operator form ReplaceAt[rules, pos] is left
    // unevaluated here and resolved when applied to an expression.
    "ReplaceAt" if args.len() == 3 => {
      let replace_fn = Expr::Function {
        body: Box::new(call("Replace", vec![Expr::Slot(1), args[1].clone()])),
      };
      let result = list_helpers_ast::map_at_ast_named(
        "ReplaceAt",
        &replace_fn,
        &args[0],
        &args[2],
      );
      // On an invalid position MapAt returns itself unevaluated; surface the
      // original ReplaceAt call instead of leaking the delegate's head.
      return Some(result.map(|r| match &r {
        Expr::FunctionCall { name, .. } if name == "MapAt" => {
          unevaluated("ReplaceAt", args)
        }
        _ => r,
      }));
    }
    "SelectFirst" if args.len() >= 2 && args.len() <= 3 => {
      return Some(with_held_default(args, list_helpers_ast::select_first_ast));
    }
    // TakeList[list, seqs1, seqs2, ...] — split at level 1 by seqs1, then
    // split every group at level 2 by seqs2, ...: result[[i, j, …]] is the
    // block of the rows in chunk i restricted to the columns of chunk j, ….
    // The specifications of each level are a list.
    "TakeList"
      if let Some(bad) = args.get(1..).and_then(|specs| {
        specs.iter().find(|a| !matches!(a, Expr::List(_)))
      }) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "TakeList::splist: ",
        bad,
        " is not a list of sequence specifications.",
      ));
      return Some(Ok(unevaluated("TakeList", args)));
    }
    // Without specifications nothing is taken apart.
    "TakeList" if args.len() == 1 => {
      return Some(Ok(args[0].clone()));
    }
    "TakeList" if args.len() > 2 => {
      // What is no sequence specification at all is seen first, then whether
      // the elements can be cut, then the list itself.
      for (at, specs) in args[1..].iter().enumerate() {
        if let Expr::List(items) = specs
          && at > 0
          && let Some(bad) = items.iter().position(|s| {
            matches!(s, Expr::Identifier(n) if n != "All")
              || matches!(s, Expr::Real(_) | Expr::String(_))
          })
        {
          crate::emit_message(&crate::syntax::format_message_slots(
            &format!(
              "TakeList::seqs: Sequence specification (+n, -n, {{+n}}, \
               {{-n}}, {{m, n}} or {{m, n, s}}) expected at position {} in \
               {{}}.",
              bad + 1
            ),
            &[specs],
          ));
          return Some(Ok(unevaluated("TakeList", args)));
        }
      }
      if let (
        Expr::List(rows) | Expr::FunctionCall { args: rows, .. },
        [_, _, inner],
      ) = (&args[0], args)
        && matches!(inner, Expr::List(_))
        && rows.iter().any(|row| {
          !matches!(row, Expr::List(_) | Expr::FunctionCall { .. })
            || matches!(
              crate::quietly(|| evaluate_function_call_ast(
                "TakeList",
                &[row.clone(), inner.clone()],
              )),
              Ok(Expr::FunctionCall { ref name, .. }) if name == "TakeList"
            )
        })
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "TakeList::iseqs: Cannot take list {} of sequence specifications \
           at level 2 of {}.",
          &[inner, &args[0]],
        ));
        return Some(Ok(unevaluated("TakeList", args)));
      }
      let outer = match evaluate_function_call_ast(
        "TakeList",
        &[args[0].clone(), args[1].clone()],
      ) {
        Ok(r) => r,
        Err(e) => return Some(Err(e)),
      };
      let Expr::List(groups) = &outer else {
        return Some(Ok(unevaluated("TakeList", args)));
      };
      let depth = args.len() - 2;
      let mut new_groups = Vec::with_capacity(groups.len());
      for group in groups {
        let (head, elems) = match group {
          Expr::List(xs) => (None, xs),
          Expr::FunctionCall { name, args: xs } => (Some(name.clone()), xs),
          _ => return Some(Ok(unevaluated("TakeList", args))),
        };
        // Split every row by the remaining specifications ...
        let mut rows = Vec::with_capacity(elems.len());
        for elem in elems {
          if !matches!(elem, Expr::List(_) | Expr::FunctionCall { .. }) {
            crate::emit_message(&crate::syntax::format_message_pieces(&[
              crate::syntax::MessagePiece::Text(
                "TakeList::iseqs: Cannot take list ".to_string(),
              ),
              crate::syntax::MessagePiece::Expr(&args[2]),
              crate::syntax::MessagePiece::Text(
                " of sequence specifications at level 2 of ".to_string(),
              ),
              crate::syntax::MessagePiece::Expr(&args[0]),
              crate::syntax::MessagePiece::Text(".".to_string()),
            ]));
            return Some(Ok(unevaluated("TakeList", args)));
          }
          let mut inner_args = Vec::with_capacity(args.len() - 1);
          inner_args.push(elem.clone());
          inner_args.extend(args[2..].iter().cloned());
          match crate::quietly(|| {
            evaluate_function_call_ast("TakeList", &inner_args)
          }) {
            Ok(Expr::FunctionCall { ref name, .. }) if name == "TakeList" => {
              crate::emit_message(&crate::syntax::format_message_slots(
                "TakeList::iseqs: Cannot take list {} of sequence \
                 specifications at level 2 of {}.",
                &[&args[2], &args[0]],
              ));
              return Some(Ok(unevaluated("TakeList", args)));
            }
            Ok(r) => rows.push(r),
            Err(e) => return Some(Err(e)),
          }
        }
        // ... then gather the rows' pieces with the same chunk indices.
        match gather_take_list_blocks(&rows, depth, head.as_ref()) {
          Some(block) => new_groups.push(block),
          None => return Some(Ok(unevaluated("TakeList", args))),
        }
      }
      return Some(Ok(Expr::List(new_groups.into())));
    }
    "TakeList" if args.len() == 2 => {
      // Pull the children of args[0] and remember its head so each sublist
      // can be wrapped in the same head (List or any other symbol).
      let (head, items): (Option<String>, Vec<Expr>) = match &args[0] {
        Expr::List(xs) => (None, xs.to_vec()),
        Expr::FunctionCall { name, args: xs } => {
          (Some(name.clone()), xs.to_vec())
        }
        _ => {
          return Some(Ok(unevaluated("TakeList", args)));
        }
      };
      let Expr::List(specs) = &args[1] else {
        return Some(Ok(unevaluated("TakeList", args)));
      };
      let wrap = |slice: Vec<Expr>| -> Expr {
        match &head {
          None => Expr::List(slice.into()),
          Some(h) => Expr::FunctionCall {
            name: h.clone(),
            args: slice.into(),
          },
        }
      };
      // Unevaluated TakeList[...] result, reused by every error path.
      let unevaluated = unevaluated("TakeList", args);
      // An overrun (an integer spec demanding more than is left) aborts the
      // whole call with TakeList::iseqs, referencing the entire spec list and
      // the original input — matching wolframscript.
      let iseqs = || {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "TakeList::iseqs: Cannot take list ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(
            " of sequence specifications at level 1 of ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[0]),
          crate::syntax::MessagePiece::Text(".".to_string()),
        ]));
      };
      // Walk a (start, end) window over `items`, consuming front or back
      // depending on the sign / form of each spec.
      let mut start: usize = 0;
      let mut end: usize = items.len();
      let mut result: Vec<Expr> = Vec::with_capacity(specs.len());
      for (idx, spec) in specs.iter().enumerate() {
        let remaining = end - start;
        match spec {
          Expr::Integer(n) if *n >= 0 => {
            let n = *n as usize;
            if n > remaining {
              iseqs();
              return Some(Ok(unevaluated));
            }
            let chunk: Vec<Expr> = items[start..start + n].to_vec();
            start += n;
            result.push(wrap(chunk));
          }
          Expr::Integer(n) => {
            // n < 0: take last |n| of the remaining slice
            let k = (-*n) as usize;
            if k > remaining {
              iseqs();
              return Some(Ok(unevaluated));
            }
            let chunk: Vec<Expr> = items[end - k..end].to_vec();
            end -= k;
            result.push(wrap(chunk));
          }
          Expr::Identifier(s) if s == "All" => {
            let chunk: Vec<Expr> = items[start..end].to_vec();
            start = end;
            result.push(wrap(chunk));
          }
          Expr::FunctionCall {
            name: upto,
            args: uargs,
          } if upto == "UpTo" && uargs.len() == 1 => {
            let Some(m) = (match &uargs[0] {
              Expr::Integer(n) if *n >= 0 => Some(*n as usize),
              Expr::Identifier(s) if s == "Infinity" => Some(remaining),
              _ => None,
            }) else {
              if crate::functions::predicate_ast::is_numeric_q(&uargs[0]) {
                crate::emit_message(&crate::syntax::format_message_slots(
                  &format!(
                    "TakeList::seqs: Sequence specification (+n, -n, {{+n}}, \
                     {{-n}}, {{m, n}} or {{m, n, s}}) expected at position {} \
                     in {{}}.",
                    idx + 1
                  ),
                  &[&args[1]],
                ));
              }
              return Some(Ok(unevaluated));
            };
            let take = m.min(remaining);
            let chunk: Vec<Expr> = items[start..start + take].to_vec();
            start += take;
            result.push(wrap(chunk));
          }
          // List-form specs ({n}, {m, n}, {m, n, s}) are a valid Take grammar
          // that this window model doesn't implement yet; leave them
          // unevaluated rather than emit a spurious error.
          Expr::List(_) => {
            return Some(Ok(unevaluated));
          }
          // Any other atom is not a sequence specification: TakeList::seqs
          // reports the offending 1-based position, matching wolframscript.
          _ => {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              &format!(
                "TakeList::seqs: Sequence specification (+n, -n, {{+n}}, {{-n}}, {{m, n}} or {{m, n, s}}) expected at position {} in ",
                idx + 1
              ),
              &args[1],
              ".",
            ));
            return Some(Ok(unevaluated));
          }
        }
      }
      return Some(Ok(Expr::List(result.into())));
    }
    "FlattenAt" if args.len() == 1 => {
      // Operator form FlattenAt[pos] — return unevaluated for currying.
      return Some(Ok(unevaluated("FlattenAt", args)));
    }
    "FlattenAt" if args.len() == 2 => {
      return Some(flatten_at_unified(args));
    }
    // (The invalid `Cycles` has given its message.)
    "InversePermutation" | "PermutationPower"
      if matches!(args.first(), Some(Expr::FunctionCall { name, args: c })
        if name == "Cycles" && matches!(c.as_slice(), [Expr::List(_)]))
        && valid_cycles(&args[0]).is_none() =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "InversePermutation" if args.len() == 1 => {
      // A list of integers is a permutation list; one with symbolic
      // entries is inverted as its power -1, like any other permutation.
      if matches!(&args[0], Expr::List(items)
        if items.iter().all(|i| matches!(i, Expr::Integer(_))))
      {
        // A repeated image would leave a hole in the inverse, so the list
        // has to be a genuine permutation.
        if let Some(indices) =
          permutation_list_indices("InversePermutation", &args[0], true)
        {
          let mut inverse = vec![Expr::Integer(0); indices.len()];
          for (i, &image) in indices.iter().enumerate() {
            inverse[image] = Expr::Integer((i + 1) as i128);
          }
          return Some(Ok(Expr::List(inverse.into())));
        }
        return Some(Ok(unevaluated("InversePermutation", args)));
      }
      // InversePermutation[Cycles[{cycle1, cycle2, ...}]] — reverse each
      // cycle, rotate so its smallest element is first, drop fixed points,
      // and sort cycles by their smallest element.
      if let Expr::FunctionCall {
        name: cname,
        args: cargs,
      } = &args[0]
        && cname == "Cycles"
        && cargs.len() == 1
        && let Expr::List(cycle_list) = &cargs[0]
      {
        let mut out_cycles: Vec<Vec<i128>> =
          Vec::with_capacity(cycle_list.len());
        let mut valid = true;
        for cycle in cycle_list {
          let Expr::List(c) = cycle else {
            valid = false;
            break;
          };
          let mut ints: Vec<i128> = Vec::with_capacity(c.len());
          for e in c {
            if let Expr::Integer(n) = e {
              ints.push(*n);
            } else {
              valid = false;
              break;
            }
          }
          if !valid {
            break;
          }
          if ints.len() < 2 {
            continue;
          }
          ints.reverse();
          let min_idx = ints
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| *v)
            .map_or(0, |(i, _)| i);
          ints.rotate_left(min_idx);
          out_cycles.push(ints);
        }
        if valid {
          out_cycles.sort_by_key(|c| c[0]);
          let cycle_exprs: Vec<Expr> = out_cycles
            .into_iter()
            .map(|c| Expr::List(c.into_iter().map(Expr::Integer).collect()))
            .collect();
          return Some(Ok(call1("Cycles", Expr::List(cycle_exprs.into()))));
        }
      }
      // Any other permutation is inverted as its power -1.
      return Some(Ok(call(
        "PermutationPower",
        vec![args[0].clone(), Expr::Integer(-1)],
      )));
    }
    "MovingMedian" if args.len() == 2 => {
      use crate::functions::predicate_ast::is_numeric_q;
      // (A time series is left to its own rules.)
      let real_data =
        |e: &Expr| match e {
          Expr::List(items) => items.iter().all(is_numeric_q)
            || items.iter().all(
              |row| matches!(row, Expr::List(r) if r.iter().all(is_numeric_q)),
            ),
          Expr::FunctionCall { .. } => true,
          _ => false,
        };
      if !real_data(&args[0]) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "MovingMedian::arg1: The first argument ",
          &args[0],
          " must be a vector or matrix of real values.",
        ));
        return Some(Ok(unevaluated("MovingMedian", args)));
      }
      if let Expr::List(items) = &args[0]
        && !matches!(&args[1], Expr::Integer(n)
          if (1..=items.len() as i128).contains(n))
      {
        use crate::syntax::MessagePiece;
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(
            "MovingMedian::arg2: The second argument ".to_string(),
          ),
          MessagePiece::Expr(&args[1]),
          MessagePiece::Text(format!(
            " must be a positive integer less than or equal to the length {} \
             of the first argument.",
            items.len()
          )),
        ]));
        return Some(Ok(unevaluated("MovingMedian", args)));
      }
      if let Expr::List(items) = &args[0]
        && let Some(r) = match &args[1] {
          Expr::Integer(n) if *n >= 1 => Some(*n as usize),
          _ => None,
        }
      {
        let n = items.len();
        if r > n {
          crate::emit_message(&format!(
            "MovingMedian::arg2: The second argument {r} must be a positive integer less than or equal to the length {n} of the first argument."
          ));
          return Some(Ok(unevaluated("MovingMedian", args)));
        }
        let mut result = Vec::with_capacity(n - r + 1);
        for i in 0..=(n - r) {
          let window = Expr::List(items[i..i + r].to_vec().into());
          match list_helpers_ast::median_ast(&window) {
            Ok(val) => result.push(val),
            Err(e) => return Some(Err(e)),
          }
        }
        return Some(Ok(Expr::List(result.into())));
      }
    }
    // MovingMap[f, list, n] — apply f to each sublist of length n+1.
    // MovingMap[f, list, n, padding] — pad the data on the left by n elements
    // first, so every input position contributes a window and the result has
    // the same length as the input.
    "MovingMap" if args.len() == 3 || args.len() == 4 => {
      // A time series windows by time rather than by count.
      if let Some(result) =
        crate::functions::timeseries_ast::moving_map_series_ast(args)
      {
        return Some(result);
      }
      let no_series = matches!(
        &args[1],
        Expr::Identifier(_)
          | Expr::Integer(_)
          | Expr::Real(_)
          | Expr::BigInteger(_)
          | Expr::Constant(_)
          | Expr::String(_)
      );
      // A window that is no whole number reaches back to the elements within
      // it, from the first position that lies a full window in.
      let (width, aligned) = match &args[2] {
        Expr::List(spec) => match &spec[..] {
          [width] => (width, false),
          [width, Expr::Identifier(at), ..]
            if matches!(at.as_str(), "Left" | "Center" | "Right") =>
          {
            (width, true)
          }
          _ if no_series => return Some(Ok(no_time_series(&args[1]))),
          _ => {
            crate::emit_message(&crate::syntax::format_message_slots(
              "MovingMap::bdwndwspc: The window specification {} is invalid.",
              &[&args[2]],
            ));
            return Some(Ok(unevaluated("MovingMap", args)));
          }
        },
        width => (width, false),
      };
      let size = crate::functions::math_ast::try_eval_to_f64(width);
      if size.is_none_or(|w| w <= 0.0)
        && !matches!(width, Expr::FunctionCall { name, .. }
          if name == "Quantity")
      {
        return Some(Ok(if no_series {
          no_time_series(&args[1])
        } else {
          invalid_moving_window(width)
        }));
      }
      if no_series {
        return Some(Ok(no_time_series(&args[1])));
      }
      if args.len() == 3
        && let Expr::List(items) = &args[1]
        && let Some(w) = size.filter(|w| w.is_finite() && *w > 0.0)
        && (aligned || !matches!(width, Expr::Integer(_)))
      {
        let (reach, start) = (w.floor() as usize, w.ceil() as usize);
        return Some(
          (start..items.len())
            .map(|i| {
              crate::evaluator::function_application::apply_function_to_arg(
                &args[0],
                &Expr::List(items[i - reach..=i].to_vec().into()),
              )
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|values| Expr::List(values.into())),
        );
      }
      if let Expr::List(items) = &args[1]
        && let Some(n) = match &args[2] {
          // A negative width stays unevaluated (it used to wrap around).
          Expr::Integer(n) if *n >= 0 => usize::try_from(*n).ok(),
          // A single-element window spec {r} is the same as the scalar r for
          // a one-dimensional list, matching wolframscript.
          Expr::List(spec) if spec.len() == 1 => match &spec[0] {
            Expr::Integer(r) if *r >= 0 => usize::try_from(*r).ok(),
            _ => None,
          },
          _ => None,
        }
      {
        let items: Vec<Expr> = items.iter().cloned().collect();
        let windows = match args.get(3) {
          None => {
            if n >= items.len() {
              return Some(Ok(Expr::List(vec![].into())));
            }
            (0..(items.len() - n))
              .map(|i| items[i..=(i + n)].to_vec())
              .collect()
          }
          Some(padding) => {
            // One window of n + 1 elements per input position.
            if let Err(e) = crate::evaluator::reserve_nested_array(&[
              items.len(),
              n.saturating_add(1),
            ]) {
              return Some(Err(e));
            }
            moving_map_padded_windows(&items, n, padding)?
          }
        };
        let f = &args[0];
        let mut results = Vec::new();
        // Averages over windows of machine integers are machine numbers.
        let machine = matches!(f, Expr::Identifier(f) if matches!(
          f.as_str(),
          "Mean" | "Variance" | "StandardDeviation" | "GeometricMean"
            | "Kurtosis" | "Skewness"
        )) && args.len() == 3
          && items.iter().all(|i| matches!(i, Expr::Integer(_)));
        for window in windows {
          let sublist = Expr::List(window.into());
          // Apply f[sublist]; this handles named functions, pure functions
          // (`#[[1]] + #[[2]] &`), and explicit `Function[...]` alike.
          match crate::evaluator::function_application::apply_function_to_arg(
            f, &sublist,
          ) {
            Ok(Expr::Identifier(ref undefined))
              if machine && undefined == "Indeterminate" =>
            {
              results.push(call1("Missing", str_expr("ArithmeticException")));
            }
            Ok(val) if machine => results
              .push(crate::functions::math_ast::n_eval(&val).unwrap_or(val)),
            Ok(val) => results.push(val),
            Err(e) => return Some(Err(e)),
          }
        }
        return Some(Ok(Expr::List(results.into())));
      }
    }
    // ParallelSelect is the serial Select in Woxi (evaluated sequentially).
    "Select" | "Discard"
      if (2..=3).contains(&args.len())
        && matches!(&args[1], Expr::Rule { .. } | Expr::RuleDelayed { .. })
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "Dataset") =>
    {
      return Some(list_helpers_ast::select_properties_ast(name, args));
    }
    "Select" | "ParallelSelect" if args.len() == 2 => {
      return Some(list_helpers_ast::select_ast(&args[0], &args[1], None));
    }
    // Capping the number of matches is what the parallel form cannot do:
    // wolframscript reports `::nopar1` and evaluates the serial `Select`.
    "Select" | "ParallelSelect" if args.len() == 3 => {
      if name == "ParallelSelect" {
        emit_nopar1(name, "Select", args);
      }
      return Some(list_helpers_ast::select_ast(
        &args[0],
        &args[1],
        Some(&args[2]),
      ));
    }
    "Discard" if args.len() == 2 => {
      return Some(list_helpers_ast::discard_ast(&args[0], &args[1], None));
    }
    "Discard" if args.len() == 3 => {
      return Some(list_helpers_ast::discard_ast(
        &args[0],
        &args[1],
        Some(&args[2]),
      ));
    }
    "AllSameBy" if args.len() == 2 => {
      return Some(list_helpers_ast::all_same_by_ast(args));
    }
    "AllTrue" if args.len() == 2 || args.len() == 3 => {
      return Some(list_helpers_ast::all_true_ast(args));
    }
    "AllMatch" if (2..=3).contains(&args.len()) => {
      return Some(list_helpers_ast::all_match_ast(args));
    }
    "AllMatch" if args.len() == 1 => {
      // Operator form: return unevaluated for currying
      return Some(Ok(unevaluated("AllMatch", args)));
    }
    "AnyTrue" if args.len() == 2 || args.len() == 3 => {
      return Some(list_helpers_ast::any_true_ast(args));
    }
    "AnyMatch" if (2..=3).contains(&args.len()) => {
      return Some(list_helpers_ast::any_match_ast(args));
    }
    "AnyMatch" if args.len() == 1 => {
      // Operator form: return unevaluated for currying
      return Some(Ok(unevaluated("AnyMatch", args)));
    }
    "NoneTrue" if args.len() == 2 || args.len() == 3 => {
      return Some(list_helpers_ast::none_true_ast(args));
    }
    "Fold" if args.len() == 2 || args.len() == 3 => {
      if args.len() == 3 {
        return Some(list_helpers_ast::fold_ast(&args[0], &args[1], &args[2]));
      }
      // Fold[f, {a, b, c, ...}] = Fold[f, a, {b, c, ...}]
      // Also handles Fold[f, g[a, b, c, ...]] with arbitrary heads.
      let (items, head): (&[Expr], Option<&str>) = match &args[1] {
        Expr::List(items) => (items.as_slice(), None),
        Expr::FunctionCall { name, args: fargs } => {
          (fargs.as_slice(), Some(name.as_str()))
        }
        _ => {
          return Some(Ok(unevaluated("Fold", args)));
        }
      };
      if items.is_empty() {
        // Fold[f, {}] is unevaluated in Wolfram Language
        return Some(Ok(unevaluated("Fold", args)));
      }
      let init = items[0].clone();
      let rest = match head {
        Some(h) => unevaluated(h, &items[1..]),
        None => Expr::List(items[1..].to_vec().into()),
      };
      return Some(list_helpers_ast::fold_ast(&args[0], &init, &rest));
    }
    "FoldWhile" | "FoldWhileList" if (3..=6).contains(&args.len()) => {
      // FoldWhile[f, x, {a1, …}, test, m, n]  — full form
      // FoldWhile[f, list, test]  ==  FoldWhile[f, First[list], Rest[list], test]
      let func = &args[0];
      let echo = || Some(Ok(unevaluated(name, args)));
      // The 3-arg form takes the initial value from the head of the list.
      let (init, items, tail): (Expr, Vec<Expr>, &[Expr]) = if args.len() == 3 {
        let list_items: &[Expr] = match &args[1] {
          Expr::List(items) => items.as_slice(),
          Expr::FunctionCall { args: fargs, .. } => fargs.as_slice(),
          _ => return echo(),
        };
        if list_items.is_empty() {
          return echo();
        }
        (list_items[0].clone(), list_items[1..].to_vec(), &args[2..3])
      } else {
        let list_items: Vec<Expr> = match &args[2] {
          Expr::List(items) => items.to_vec(),
          Expr::FunctionCall { args: fargs, .. } => fargs.to_vec(),
          _ => return echo(),
        };
        (args[1].clone(), list_items, &args[3..])
      };
      // `tail` = [test, (m), (n)].
      let test = &tail[0];
      let m = if tail.len() >= 2 {
        match parse_nest_while_m(&tail[1]) {
          Some(m) => m,
          None => return echo(),
        }
      } else {
        list_helpers_ast::NestWhileM::Last(1)
      };
      let extra_n = if tail.len() == 3 {
        expr_to_i128(&tail[2]).unwrap_or(0)
      } else {
        0
      };
      let history = match list_helpers_ast::fold_while_history_ast(
        func, &init, &items, test, m, extra_n,
      ) {
        Ok(h) => h,
        Err(e) => return Some(Err(e)),
      };
      // FoldWhile reports where the fold stopped; FoldWhileList the way there.
      return Some(Ok(if name == "FoldWhileList" {
        Expr::List(history.into())
      } else {
        history.last().cloned().unwrap_or(init)
      }));
    }
    "GroupBy" if args.len() == 2 || args.len() == 3 => {
      // GroupBy needs a list (incl. list of rules) or an association as its
      // first argument; anything else emits ::list1 and stays unevaluated
      // (preserving all arguments), matching wolframscript.
      if !matches!(&args[0], Expr::List(_) | Expr::Association(_)) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "GroupBy::list1: The argument ",
          &args[0],
          " is not a valid list of Associations or rules or lists of rules.",
        ));
        return Some(Ok(unevaluated("GroupBy", args)));
      }
      let result = list_helpers_ast::group_by_ast(&args[0], &args[1]);
      if args.len() == 3 {
        // GroupBy[list, spec, reducer] — the reducer runs on the innermost
        // groups, which a `{f1, …, fk}` spec nests k levels deep.
        let depth = match &args[1] {
          Expr::List(specs) => specs.len(),
          _ => 1,
        };
        return Some(result.and_then(|grouped| {
          list_helpers_ast::reduce_groups_ast(&grouped, &args[2], depth)
        }));
      }
      return Some(result);
    }
    "SortBy" if args.len() == 2 => {
      return Some(list_helpers_ast::sort_by_ast(&args[0], &args[1]));
    }
    // SortBy[list, f, p] — order the keys f produces with the comparison
    // function p rather than canonically.
    "SortBy" if args.len() == 3 => {
      return Some(list_helpers_ast::sort_by_with_ordering_ast(
        &args[0], &args[1], &args[2],
      ));
    }
    "Ordering" if !args.is_empty() && args.len() <= 3 => {
      return Some(list_helpers_ast::ordering_ast(args));
    }
    "PositionLargest" if (1..=3).contains(&args.len()) => {
      return Some(list_helpers_ast::position_extreme_ast(args, true));
    }
    "PositionSmallest" if (1..=3).contains(&args.len()) => {
      return Some(list_helpers_ast::position_extreme_ast(args, false));
    }
    "OrderingBy" if (2..=4).contains(&args.len()) => {
      return Some(list_helpers_ast::ordering_by_ast(args));
    }
    "Nest" if args.len() == 3 => {
      let Some(n) = nonneg_machine_int(&args[2]) else {
        return Some(Ok(intnm_message(name, args, 3)));
      };
      return Some(list_helpers_ast::nest_ast(&args[0], &args[1], n));
    }
    "NestList" if args.len() == 3 => {
      let Some(n) = nonneg_machine_int(&args[2]) else {
        return Some(Ok(intnm_message(name, args, 3)));
      };
      return Some(list_helpers_ast::nest_list_ast(&args[0], &args[1], n));
    }
    "FixedPoint" if args.len() >= 2 => {
      // A trailing `SameTest -> f` option replaces the default SameQ
      // convergence test.
      let (pos, same_test) = split_same_test_option(args);
      if pos.len() > 3 {
        return Some(Ok(argument_count_refused(name, args)));
      }
      // The optional third argument accepts Infinity (the default) or a
      // non-negative machine integer; anything else emits ::intnm.
      let max_iter = if pos.len() == 3 {
        if is_infinity_symbol(&pos[2]) {
          None
        } else {
          match nonneg_machine_int(&pos[2]) {
            Some(n) => Some(n),
            None => return Some(Ok(intnm_message(name, args, 3))),
          }
        }
      } else {
        None
      };
      return Some(list_helpers_ast::fixed_point_ast(
        &pos[0],
        &pos[1],
        max_iter,
        same_test.as_ref(),
      ));
    }
    // ParallelCases is the serial Cases in Woxi (evaluated sequentially).
    "Cases" if args.len() >= 2 && args.len() <= 5 => {
      return Some(list_helpers_ast::cases_unified_ast(args));
    }
    "ParallelCases" if args.len() == 2 || args.len() == 3 => {
      return Some(list_helpers_ast::cases_unified_ast(args));
    }
    // A call the serial function itself cannot make sense of has nothing to
    // parallelize: wolframscript reports `::nopar1` and hands the arguments
    // to that serial function, which then stays unevaluated.
    "ParallelCases" | "ParallelSelect"
      if args.len() == 1 || (name == "ParallelCases" && args.len() > 3) =>
    {
      let serial = name.trim_start_matches("Parallel");
      emit_nopar1(name, serial, args);
      return Some(evaluate_function_call_ast(serial, args));
    }
    // FirstCase[list, pattern] or FirstCase[list, pattern, default]
    // FirstCase[list, pattern :> rhs] or FirstCase[list, pattern :> rhs, default]
    "FirstCase" if args.len() >= 2 && args.len() <= 5 => {
      return Some(with_held_default(args, list_helpers_ast::first_case_ast));
    }
    "Position" if args.len() >= 2 && args.len() <= 5 => {
      // Rendered graphics are searched through their symbolic form, so the
      // positions are the ones `Part` and `Extract` read.
      if let Some(symbolic) =
        crate::evaluator::part_extraction::graphics_symbolic_form(&args[0])
      {
        let mut new_args = args.to_vec();
        new_args[0] = symbolic;
        return Some(list_helpers_ast::position_unified_ast(&new_args));
      }
      return Some(list_helpers_ast::position_unified_ast(args));
    }
    "FirstPosition" if args.len() >= 2 => {
      return Some(with_held_default(
        args,
        list_helpers_ast::first_position_ast,
      ));
    }
    "MapIndexed" if args.len() == 2 => {
      return Some(list_helpers_ast::map_indexed_ast(&args[0], &args[1]));
    }
    "MapIndexed"
      if args.len() == 3
        && matches!(crate::functions::expr_form::rule_parts(&args[2]),
          Some((Expr::Identifier(o), _, _)) if o == "Heads") =>
    {
      return Some(list_helpers_ast::map_indexed_with_level_heads_ast(
        &args[0],
        &args[1],
        &Expr::List(vec![Expr::Integer(1)].into()),
        &args[2],
      ));
    }
    "MapIndexed" if args.len() == 3 => {
      return Some(list_helpers_ast::map_indexed_with_level_ast(
        &args[0], &args[1], &args[2],
      ));
    }
    "MapIndexed" if args.len() == 4 => {
      return Some(list_helpers_ast::map_indexed_with_level_heads_ast(
        &args[0], &args[1], &args[2], &args[3],
      ));
    }
    "Tally" if args.len() == 1 => {
      return Some(list_helpers_ast::tally_ast(&args[0]));
    }
    "Tally" if args.len() == 2 => {
      return Some(list_helpers_ast::tally_with_test_ast(&args[0], &args[1]));
    }
    "Counts" if args.len() == 1 => {
      return Some(list_helpers_ast::counts_ast(&args[0]));
    }
    "Counts" if args.len() == 2 => {
      return Some(list_helpers_ast::counts_with_keys_ast(&args[0], &args[1]));
    }
    "BinCounts" if !args.is_empty() => {
      return Some(list_helpers_ast::bin_counts_ast(args));
    }
    "BinLists" if !args.is_empty() => {
      return Some(list_helpers_ast::bin_lists_ast(args));
    }
    "HistogramList" if !args.is_empty() && args.len() <= 3 => {
      return Some(list_helpers_ast::histogram_list_ast(args));
    }
    "DeleteDuplicates" if args.len() == 1 => {
      return Some(list_helpers_ast::delete_duplicates_ast(&args[0], None));
    }
    "DeleteDuplicates" if args.len() == 2 => {
      return Some(list_helpers_ast::delete_duplicates_ast(
        &args[0],
        Some(&args[1]),
      ));
    }
    "Union" | "Intersection" | "Complement" => {
      // A rule or an operator form is a normal expression like any call
      // (`Intersection[a -> b, f[x]]` compares the heads Rule and f); a
      // `SameTest` option stays an option.
      let normal: Vec<Expr> = args
        .iter()
        .map(|a| match a {
          Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
            if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "SameTest") =>
          {
            a.clone()
          }
          // A complex number is an atom however it is spelled.
          _ if crate::functions::predicate_ast::is_atomic_number(a) => a.clone(),
          // An infinity is a DirectedInfinity call.
          _ if let Some(children) =
            crate::functions::expr_form::infinity_children(a) =>
          {
            Expr::FunctionCall {
              name: "DirectedInfinity".to_string(),
              args: children.into(),
            }
          }
          Expr::Rule { .. }
          | Expr::RuleDelayed { .. }
          | Expr::BinaryOp { .. }
          | Expr::UnaryOp { .. }
          | Expr::Comparison { .. }
          | Expr::Pattern { .. }
          | Expr::PatternOptional { .. } => {
            match crate::functions::list_helpers_ast::expr_children(a) {
              Some(children) => Expr::FunctionCall {
                name: crate::evaluator::pattern_matching::get_expr_head(a),
                args: children.into(),
              },
              None => a.clone(),
            }
          }
          _ => a.clone(),
        })
        .collect();
      let result = match name {
        "Union" => list_helpers_ast::union_ast(&normal),
        "Intersection" => list_helpers_ast::intersection_ast(&normal),
        _ => list_helpers_ast::complement_ast(&normal),
      };
      // A result under another head is evaluated like any new expression
      // (`Union[a -> b, c -> d]` is `Rule[a, b, c, d]`, which complains).
      return Some(match result {
        Ok(r @ Expr::FunctionCall { .. })
          if !matches!(&r, Expr::FunctionCall { name: n, .. } if n == name)
            && !normal.iter().any(|a| {
              crate::evaluator::pattern_matching::expr_equal(a, &r)
            }) =>
        {
          crate::evaluator::evaluate_expr_to_expr(&r)
        }
        // What comes back unchanged keeps the form it was written in.
        Ok(Expr::FunctionCall { name: ref n, .. }) if n == name => {
          Ok(unevaluated(name, args))
        }
        // (A call put together anew that looks the same is reported, too.)
        Ok(r) => list_helpers_ast::report_again(r).map(|r| {
          normal
            .iter()
            .position(|a| crate::evaluator::pattern_matching::expr_equal(a, &r))
            .map_or(r, |i| args[i].clone())
        }),
        other => other,
      });
    }
    "SymmetricDifference" if args.is_empty() => {
      return Some(Ok(Expr::List(vec![].into())));
    }
    "SymmetricDifference" => {
      return Some(list_helpers_ast::symmetric_difference_ast(args));
    }
    "UniqueElements" if args.len() == 1 || args.len() == 2 => {
      return Some(list_helpers_ast::unique_elements_ast(args));
    }
    "DeleteElements" if args.len() == 2 => {
      return Some(list_helpers_ast::delete_elements_ast(args));
    }
    "Dimensions" | "TensorDimensions" if args.len() == 1 || args.len() == 2 => {
      if name == "TensorDimensions" {
        report_ragged_array(name, &args[0]);
      }
      // A NumericArray reports on the array it holds, not on the two-element
      // `NumericArray[data, type]` wrapper.
      if let Some(payload) = numeric_array_payload(&args[0]) {
        let mut unwrapped = args.to_vec();
        unwrapped[0] = payload.clone();
        return Some(list_helpers_ast::dimensions_ast(&unwrapped));
      }
      // A structured-matrix wrapper (CauchyMatrix[…], BlockDiagonalMatrix[…],
      // …) reports the dimensions of the matrix it represents, not of the
      // wrapper expression.
      if let Some(dense) =
        crate::functions::linear_algebra_ast::structured_matrix_to_dense(
          &args[0],
        )
      {
        let mut densified = args.to_vec();
        densified[0] = dense;
        return Some(list_helpers_ast::dimensions_ast(&densified));
      }
      // A part that was not taken is a call of `Part`.
      if matches!(&args[0], Expr::Part { .. }) {
        let mut count = 1;
        let mut inner = &args[0];
        while let Expr::Part { expr, .. } = inner {
          count += 1;
          inner = expr;
        }
        let mut replaced = args.to_vec();
        replaced[0] = Expr::List(vec![Expr::Integer(0); count].into());
        return Some(list_helpers_ast::dimensions_ast(&replaced));
      }
      return Some(list_helpers_ast::dimensions_ast(args));
    }
    "Delete" if args.len() == 2 => {
      return Some(list_helpers_ast::delete_ast(args));
    }
    "Order" if args.len() == 2 => {
      // Order[e1, e2]: 1 if e1 < e2, -1 if e1 > e2, 0 if equal (canonical ordering)
      let result =
        crate::functions::list_helpers_ast::compare_exprs(&args[0], &args[1]);
      return Some(Ok(Expr::Integer(result as i128)));
    }
    "NumericalOrder" if args.len() == 2 => {
      // Like Order, but numerically comparable operands are compared by value:
      // NumericalOrder[2.5, 5/2] = 0 where Order[2.5, 5/2] = 1. Falls back to
      // canonical ordering when the operands are not numerically comparable.
      // Infinite quantities compare as the extremes of the real line.
      let try_eval_to_f64 = |e: &Expr| match e {
        Expr::Identifier(s) if s == "Infinity" => Some(f64::INFINITY),
        _ if expr_to_string(e) == "-Infinity" => Some(f64::NEG_INFINITY),
        _ => crate::functions::math_ast::try_eval_to_f64(e),
      };
      let result =
        match (try_eval_to_f64(&args[0]), try_eval_to_f64(&args[1])) {
          (Some(a), Some(b)) if a < b => 1,
          (Some(a), Some(b)) if a > b => -1,
          (Some(_), Some(_)) => 0,
          _ => crate::functions::list_helpers_ast::compare_exprs(
            &args[0], &args[1],
          ) as i128,
        };
      return Some(Ok(Expr::Integer(result)));
    }
    // LexicographicOrder[a, b] — true lexicographic order: Order of the first
    // non-coinciding element pair (element-wise first, then shorter-list-first
    // on a tie), unlike canonical Order which compares length first.
    // LexicographicOrder[a, b, p] uses the ordering function p on each pair.
    "LexicographicOrder" if args.len() == 2 || args.len() == 3 => {
      let as_elems = |e: &Expr| -> Vec<Expr> {
        match e {
          Expr::List(items) => items.to_vec(),
          other => vec![other.clone()],
        }
      };
      let a = as_elems(&args[0]);
      let b = as_elems(&args[1]);
      let mut result: i128 = 0;
      for (ai, bi) in a.iter().zip(b.iter()) {
        let o: i128 = if args.len() == 3 {
          match crate::functions::list_helpers_ast::apply_func_to_two_args(
            &args[2], ai, bi,
          ) {
            Ok(Expr::Integer(n)) => n,
            _ => 0,
          }
        } else {
          crate::functions::list_helpers_ast::compare_exprs(ai, bi) as i128
        };
        if o != 0 {
          result = o;
          break;
        }
      }
      if result == 0 {
        // On an element-wise tie the shorter list comes first.
        result = match a.len().cmp(&b.len()) {
          std::cmp::Ordering::Less => 1,
          std::cmp::Ordering::Greater => -1,
          std::cmp::Ordering::Equal => 0,
        };
      }
      return Some(Ok(Expr::Integer(result)));
    }
    // OrderedQ[h[e1, e2, …]] tests the arguments of any head, and an
    // association's values.
    "OrderedQ"
      if args.len() == 1
        && matches!(
          &args[0],
          Expr::FunctionCall { .. } | Expr::Association(_)
        ) =>
    {
      let elems: Vec<Expr> = match &args[0] {
        Expr::FunctionCall { args: items, .. } => items.to_vec(),
        Expr::Association(pairs) => {
          pairs.iter().map(|(_, v)| v.clone()).collect()
        }
        _ => unreachable!(),
      };
      return Some(list_helpers_ast::ordered_q_ast(&[Expr::List(
        elems.into(),
      )]));
    }
    "OrderedQ" if args.len() == 1 => {
      return Some(list_helpers_ast::ordered_q_ast(args));
    }
    // OrderedQ[list, p] — True iff p[e_i, e_{i+1}] does not return False for
    // every consecutive pair (a symbolic/non-False result counts as ordered).
    "OrderedQ" if args.len() == 2 => {
      let elems: Option<&[Expr]> = match &args[0] {
        Expr::List(items) => Some(items),
        Expr::FunctionCall { args: items, .. } => Some(items),
        _ => None,
      };
      if let Some(elems) = elems {
        let comparator = &args[1];
        let mut ordered = true;
        for pair in elems.windows(2) {
          let res = crate::functions::list_helpers_ast::apply_func_to_two_args(
            comparator, &pair[0], &pair[1],
          );
          if matches!(res, Ok(Expr::Identifier(ref s)) if s == "False") {
            ordered = false;
            break;
          }
        }
        return Some(Ok(bool_expr(ordered)));
      }
    }
    "DeleteAdjacentDuplicates" if args.len() == 1 || args.len() == 2 => {
      return Some(list_helpers_ast::delete_adjacent_duplicates_ast(args));
    }
    "Commonest" if !args.is_empty() && args.len() <= 2 => {
      return Some(list_helpers_ast::commonest_ast(args));
    }
    "CommonestFilter" if args.len() == 2 => {
      return Some(list_helpers_ast::commonest_filter_ast(args));
    }
    "ClusteringComponents" if args.len() == 1 => {
      return Some(list_helpers_ast::clustering_components_ast(&args[0]));
    }
    "ClusteringComponents" if args.len() == 2 => {
      return Some(list_helpers_ast::clustering_components_n_ast(
        &args[0], &args[1],
      ));
    }
    "FindClusters"
      if !args.is_empty()
        && args[1..]
          .iter()
          .filter(|a| {
            !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
          })
          .count()
          <= 1 =>
    {
      return Some(list_helpers_ast::find_clusters_ast_n(args));
    }
    "ComposeList" if args.len() == 2 => {
      return Some(list_helpers_ast::compose_list_ast(args));
    }
    "ContainsOnly" if args.len() == 2 || args.len() == 3 => {
      return Some(list_helpers_ast::contains_only_ast(args));
    }
    "Pick" if args.len() == 2 || args.len() == 3 => {
      return Some(
        list_helpers_ast::pick_ast(args)
          .and_then(|r| evaluate_rebuilt_head(name, &args[0], r)),
      );
    }
    "LengthWhile" if args.len() == 2 => {
      return Some(list_helpers_ast::length_while_ast(args));
    }
    "TakeLargestBy" if args.len() == 3 => {
      return Some(list_helpers_ast::take_largest_by_ast(args));
    }
    "TakeSmallestBy" if args.len() == 3 => {
      return Some(list_helpers_ast::take_smallest_by_ast(args));
    }

    // Additional AST-native list functions
    // `Table[expr]` — no iterator at all — is the degenerate case of the
    // multi-dimensional form and simply evaluates the body once, the way
    // wolframscript does (`Table[1 + 1]` is `2`, with no message).
    "Table" | "ParallelTable" if args.len() == 1 => {
      return Some(crate::evaluator::evaluate_expr_to_expr(&args[0]));
    }
    "Table" | "ParallelTable" if args.len() >= 2 => {
      // Bounds are evaluated once and shared by the check and the iteration.
      let shown = crate::shown_message_count();
      let mut evaluated =
        list_helpers_ast::table_evaluate_iterators(&args[1..]);
      let _settled = crate::SettledMessages::since(shown, &evaluated);
      // A count too large to run fails the call, which comes back with
      // every iterator evaluated and each bare count `n` as `{n}`.
      let count_too_large = evaluated.iter().any(|it| {
        list_helpers_ast::numeric_iterator_count(it)
          .is_some_and(|c| c >= i64::MAX as f64)
      });
      if count_too_large {
        for it in &mut evaluated {
          if !matches!(it, Expr::List(_)) {
            *it = Expr::List(vec![it.clone()].into());
          }
        }
      }
      // So does a bare `Infinity`, the one non-real count Wolfram reads as
      // `{Infinity}` (`::iterb`) rather than as a nonlist iterator.
      for it in &mut evaluated {
        if !matches!(it, Expr::List(_))
          && crate::functions::math_ast::try_eval_to_f64_with_infinity(it)
            == Some(f64::INFINITY)
        {
          *it = Expr::List(vec![it.clone()].into());
        }
      }
      let iters = list_helpers_ast::table_counted_iterators(evaluated.clone());
      // An iterator with non-numeric bounds leaves the whole call unevaluated
      // (matching wolframscript's ::iterb / ::nliter) rather than erroring.
      // (The bounds have reported what they had to, but for the number of
      // infinite steps.)
      let fails = || list_helpers_ast::table_iterator_failure(name, &iters);
      let failure = if iters.iter().any(list_helpers_ast::is_endless_range) {
        fails()
      } else {
        crate::quietly(fails)
      }
      .and_then(|(msg, idx)| {
        list_helpers_ast::iterator_failure_reports(&iters, idx, &msg)
          .map(|reports| (msg, idx, reports))
      });
      if let Some((msg, idx, reports)) = failure {
        // An inner iterator fails inside the loop: ParallelTable, having
        // handed the loop to Table, reports it as Table's and fails.
        if idx > 0 {
          let msg = if name == "ParallelTable" {
            msg.replacen("ParallelTable::", "Table::", 1)
          } else {
            msg
          };
          // (It shows the iterator as it is written.)
          let msg = match msg.split_once("::iterb: ") {
            Some((head, _)) => crate::syntax::format_message_with_expr(
              &format!("{head}::iterb: Iterator "),
              &args[idx + 1],
              " does not have appropriate bounds.",
            ),
            None => msg,
          };
          for _ in 0..reports {
            crate::emit_message(&msg);
          }
          if name == "ParallelTable" {
            return Some(Ok(fail_expr()));
          }
          let mut kept = vec![args[0].clone(), evaluated[0].clone()];
          kept.extend(args[2..].iter().cloned());
          return Some(Ok(unevaluated(name, &kept)));
        }
        if name == "Table"
          && msg.contains("::iterb:")
          && let Some(failure) =
            list_helpers_ast::inner_table_failure(&args[0], &iters[0])
        {
          return Some(Err(failure));
        }
        // Like Wolfram, the message quotes the iterator with its bounds
        // evaluated (`a = "x"` shows `{i, x, 3}`). A complex or infinite
        // bound is reported twice.
        // So is one that looks different once evaluated, as the call is
        // then a new one: `Table[x, {i, 1, a + 1}]`.
        let twice = list_helpers_ast::iterator_reported_twice(&iters[idx])
          || (name == "Table"
            && msg.contains("::iterb:")
            && !crate::evaluator::expr_equal(&evaluated[0], &args[1]));
        // ParallelTable falls back to Table, which reports the iterator:
        // a symbolic bound once for each, a non-real number by Table alone
        // (and only once).
        if name == "ParallelTable" {
          let infinite = match &iters[idx] {
            Expr::List(items) => items.iter().skip(1).any(|b| {
              crate::functions::math_ast::try_eval_to_f64_with_infinity(b)
                .is_some_and(f64::is_infinite)
            }),
            _ => false,
          };
          if !twice || infinite {
            crate::emit_message(&msg);
          }
          emit_nopar1(name, name, args);
          if !twice {
            return Some(evaluate_function_call_ast("Table", args));
          }
          crate::emit_message(&msg.replacen("ParallelTable::", "Table::", 1));
          let mut kept = vec![args[0].clone(), evaluated[0].clone()];
          kept.extend(args[2..].iter().cloned());
          return Some(Ok(unevaluated("Table", &kept)));
        }
        crate::emit_message(&msg);
        if twice {
          if list_helpers_ast::is_endless_range(&iters[idx]) {
            crate::emit_message(list_helpers_ast::ENDLESS_STEP);
          }
          crate::emit_message(&msg);
        }
        // The outermost iterator comes back evaluated, the inner ones as
        // written: `Table[x, {Ceiling[1/0]}]` is `Table[x, {ComplexInfinity}]`.
        let mut kept = vec![args[0].clone(), evaluated[0].clone()];
        if count_too_large {
          kept.extend(evaluated[1..].iter().cloned());
        } else {
          kept.extend(args[2..].iter().cloned());
        }
        return Some(Ok(unevaluated(name, &kept)));
      }
      // The result holds at least one element per value of the outermost
      // iterator (later bounds may depend on its variable).
      let cells = list_helpers_ast::numeric_iterator_count(&iters[0])
        .map_or(0.0, |c| c.max(0.0));
      if let Err(e) = crate::evaluator::reserve_memory(
        (cells * std::mem::size_of::<Expr>() as f64).min(u128::MAX as f64)
          as u128,
      ) {
        return Some(Err(e));
      }
      if iters.len() == 1 {
        return Some(list_helpers_ast::table_ast(&args[0], &iters[0]));
      }
      // Multi-dimensional Table: Table[expr, iter1, iter2, ...]
      return Some(list_helpers_ast::table_multi_ast(&args[0], &iters));
    }
    "MapThread" if args.len() == 2 || args.len() == 3 => {
      let level = if args.len() == 3 {
        match &args[2] {
          // Level 0 means "no threading": f is applied directly to the
          // top-level arguments (handled inside map_thread_ast).
          Expr::Integer(n) if *n >= 0 => Some(*n as usize),
          _ => return Some(Ok(intnm_message("MapThread", args, 3))),
        }
      } else {
        None
      };
      return Some(
        match list_helpers_ast::map_thread_ast(&args[0], &args[1], level) {
          Err(InterpreterError::EvaluationError(msg))
            if msg.contains("same length") =>
          {
            // wolframscript names the first offending pair and their
            // dimensions: ... at positions {2, 1} and {2, j} of <call>;
            // dimensions are d1 and dj.
            let lvl = level.unwrap_or(1);
            let dims_of = |e: &Expr| -> Vec<usize> {
              let mut out = Vec::new();
              let mut cur = e;
              for _ in 0..lvl {
                match cur {
                  Expr::List(items) => {
                    out.push(items.len());
                    match items.first() {
                      Some(first) => cur = first,
                      None => break,
                    }
                  }
                  _ => break,
                }
              }
              out
            };
            // The first *adjacent* pair with differing dimensions is
            // reported (wolframscript compares neighbors, not vs the
            // first element).
            let mismatch = if let Expr::List(tensors) = &args[1] {
              let all_dims: Vec<Vec<usize>> =
                tensors.iter().map(dims_of).collect();
              let mut found = None;
              'levels: for l in 0..lvl {
                for j in 1..all_dims.len() {
                  let da = all_dims[j - 1].get(l);
                  let db = all_dims[j].get(l);
                  if da != db
                    && let (Some(da), Some(db)) = (da, db)
                  {
                    found = Some((j, j + 1, *da, *db));
                    break 'levels;
                  }
                }
              }
              found
            } else {
              None
            };
            let call = unevaluated("MapThread", args);
            use crate::syntax::MessagePiece;
            let (before, after) = match mismatch {
              Some((i, j, da, db)) => (
                format!(
                  "MapThread::mptc: Incompatible dimensions of objects at positions {{2, {i}}} and {{2, {j}}} of "
                ),
                format!("; dimensions are {da} and {db}."),
              ),
              None => (
                "MapThread::mptc: Incompatible dimensions of objects in "
                  .to_string(),
                ".".to_string(),
              ),
            };
            crate::emit_message(&crate::syntax::format_message_pieces(&[
              MessagePiece::Text(before),
              MessagePiece::Expr(&call),
              MessagePiece::Text(after),
            ]));
            Ok(unevaluated("MapThread", args))
          }
          other => other,
        },
      );
    }
    "Downsample" if args.len() == 2 || args.len() == 3 => {
      if let Expr::List(items) = &args[0]
        && let Some(n) = expr_to_i128(&args[1])
        && n >= 1
      {
        let offset = if args.len() == 3 {
          expr_to_i128(&args[2]).unwrap_or(1)
        } else {
          1
        };
        let n = n as usize;
        let offset = (offset - 1).max(0) as usize;
        let result: Vec<Expr> =
          items.iter().skip(offset).step_by(n).cloned().collect();
        return Some(Ok(Expr::List(result.into())));
      }
      // One factor for each of the leading levels.
      if let [array @ Expr::List(_), Expr::List(factors)] = args
        && factors
          .iter()
          .all(|f| matches!(f, Expr::Integer(n) if *n > 0))
        && let Ok(Expr::List(ref dims)) =
          crate::evaluator::evaluate_function_call_ast(
            "Dimensions",
            std::slice::from_ref(array),
          )
        && dims.len() == factors.len()
      {
        let steps = factors.iter().map(|f| {
          call("Span", vec![Expr::Integer(1), id_expr("All"), f.clone()])
        });
        let mut part = vec![array.clone()];
        part.extend(steps);
        return Some(crate::evaluator::evaluate_expr_to_expr(&call(
          "Part", part,
        )));
      }
    }
    "BlockMap" if args.len() == 3 || args.len() == 4 => {
      return Some(block_map_ast(args));
    }
    // Partition[list, n, d, {kL, kR}, padding, h] wraps every output block in
    // the head h instead of List.
    "Partition"
      if args.len() >= 4
        && let Some(overhang) = partition_overhang(&args[1], &args[3]) =>
    {
      return match overhang {
        Ok(plain) => {
          let mut call = args.to_vec();
          call[3] = plain;
          dispatch_list_operations("Partition", &call)
        }
        Err((given, wanted)) => {
          crate::emit_message(&format!(
            "Partition::ohpdm: The {given}-dimensional overhang parameter \
             cannot indicate position in the {wanted}-dimensional block."
          ));
          Some(Ok(unevaluated("Partition", args)))
        }
      };
    }
    "Partition" if args.len() == 6 => {
      let Expr::Identifier(head) = &args[5] else {
        return Some(Ok(unevaluated("Partition", args)));
      };
      let _messages = crate::OperatorFormMessages::new(
        unevaluated("Partition", &args[..5]),
        unevaluated("Partition", args),
      );
      let partitioned = dispatch_list_operations("Partition", &args[..5])?;
      let Ok(Expr::List(blocks)) = &partitioned else {
        return Some(partitioned.map(|_| unevaluated("Partition", args)));
      };
      let rewrapped: Vec<Expr> = blocks
        .iter()
        .map(|b| match b {
          Expr::List(elems) => Expr::FunctionCall {
            name: head.clone(),
            args: elems.clone(),
          },
          other => other.clone(),
        })
        .collect();
      return Some(Ok(Expr::List(rewrapped.into())));
    }
    "Partition"
      if args.len() >= 2
        && args.len() <= 5
        && matches!(
          &args[0],
          Expr::BinaryOp {
            op: crate::syntax::BinaryOperator::Power,
            ..
          }
        ) =>
    {
      let Expr::BinaryOp { left, right, .. } = &args[0] else {
        unreachable!()
      };
      let mut plain = args.to_vec();
      plain[0] = Expr::FunctionCall {
        name: "Power".to_string(),
        args: vec![(**left).clone(), (**right).clone()].into(),
      };
      return dispatch_list_operations(name, &plain);
    }
    "Partition" if args.len() >= 2 && args.len() <= 5 => {
      // The subject must be nonatomic; its head is kept on the result.
      let (items, subject_head): (&[Expr], Option<&str>) = match &args[0] {
        Expr::List(items) => (items.as_slice(), None),
        Expr::FunctionCall {
          name: fc_name,
          args: fc_args,
        } => (fc_args.as_slice(), Some(fc_name.as_str())),
        _ => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Partition::npart: The expression ",
            &args[0],
            " cannot be partitioned.",
          ));
          return Some(Ok(unevaluated("Partition", args)));
        }
      };
      let uneval = || Some(Ok(unevaluated("Partition", args)));
      let ilsmp = |position: usize| {
        // With an offset, the size may be zero.
        let (tag, sign) = if position == 2 && args.len() > 2 {
          ("ilsmn", "non-negative")
        } else {
          ("ilsmp", "positive")
        };
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!(
            "Partition::{tag}: Single or list of {sign} machine-sized integers expected at position {position} of "
          ),
          &unevaluated("Partition", args),
          ".",
        ));
      };
      let positive_machine = |e: &Expr| -> Option<i128> {
        match e {
          Expr::Integer(n) if (1..=i64::MAX as i128).contains(n) => Some(*n),
          _ => None,
        }
      };
      if let (Expr::List(sizes), Some(Expr::List(offsets))) =
        (&args[1], args.get(2))
        && sizes.len() != offsets.len()
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "Partition::pttl: Partition arguments {} and {} must be the same \
           length (since both are lists).",
          &[&args[1], &args[2]],
        ));
        return uneval();
      }
      // Partition[list, UpTo[n]] / Partition[list, UpTo[n], d] — sublists
      // of up to n elements at offsets d (n by default); the trailing
      // sublists may be short.
      if (args.len() == 2
        || (args.len() == 3 && positive_machine(&args[2]).is_some()))
        && let Expr::FunctionCall {
          name: ut_name,
          args: ut_args,
        } = &args[1]
        && ut_name == "UpTo"
        && ut_args.len() == 1
        && let Some(n) = positive_machine(&ut_args[0])
      {
        let n_usize = n as usize;
        let d_usize = args
          .get(2)
          .and_then(positive_machine)
          .map_or(n_usize, |d| d as usize);
        let wrap = |elems: Vec<Expr>| -> Expr {
          match subject_head {
            Some(h) => call(h, elems),
            None => Expr::List(elems.into()),
          }
        };
        let mut chunks: Vec<Expr> = Vec::new();
        let mut i = 0usize;
        while i < items.len() {
          let end = (i + n_usize).min(items.len());
          chunks.push(wrap(items[i..end].to_vec()));
          i += d_usize;
        }
        return Some(Ok(wrap(chunks)));
      }
      // Degenerate block size 0 with an explicit positive offset d yields
      // Floor[Length/d] + 1 empty blocks (Partition[{1,2,3}, 0, 1] ->
      // {{}, {}, {}, {}}), matching Wolfram. The 2-argument form still errors.
      // An alignment leaves Ceiling[Length/d] of them.
      let no_elements = |e: &Expr| {
        matches!(e, Expr::Integer(0))
          || matches!(e, Expr::List(items)
            if matches!(items.as_slice(), [Expr::Integer(0)]))
      };
      if args.len() >= 3 && no_elements(&args[1]) {
        let Some(d) = positive_machine(&args[2]) else {
          ilsmp(3);
          return uneval();
        };
        let wrap = |elems: Vec<Expr>| -> Expr {
          match subject_head {
            Some(h) => call(h, elems),
            None => Expr::List(elems.into()),
          }
        };
        let length = items.len() as i128;
        let count = if args.len() == 3 {
          length / d + 1
        } else {
          (length + d - 1) / d
        };
        let blocks: Vec<Expr> = (0..count).map(|_| wrap(Vec::new())).collect();
        return Some(Ok(wrap(blocks)));
      }
      if let Some(n) = positive_machine(&args[1])
        && !matches!(args.get(2), Some(Expr::List(offsets))
          if offsets.len() > 1 && offsets.iter().all(|d| positive_machine(d).is_some()))
      {
        let d = if args.len() >= 3 {
          // A one-dimensional offset may be given as the list `{d}`.
          let offset = match &args[2] {
            Expr::List(ds) if ds.len() == 1 => positive_machine(&ds[0]),
            e => positive_machine(e),
          };
          if let Some(d) = offset {
            Some(d)
          } else {
            ilsmp(3);
            return uneval();
          }
        } else {
          None
        };
        // args[3] is alignment spec {kL, kR}, args[4] is pad element
        let (align, pad) = if args.len() == 5 {
          (Some(&args[3]), Some(&args[4]))
        } else if args.len() == 4 {
          (Some(&args[3]), None)
        } else {
          (None, None)
        };
        // Under a head other than List the pieces are new calls of that
        // head (`Times[-1, Sqrt[2]]` → `Times[Times[-1, Sqrt[2]]]`), which
        // evaluate like any other call.
        let partitioned =
          list_helpers_ast::partition_ast(&args[0], n, d, align, pad);
        if matches!(&args[0], Expr::FunctionCall { .. }) {
          return Some(partitioned.and_then(|r| evaluate_expr_to_expr(&r)));
        }
        return Some(partitioned);
      }
      // Multi-dimensional form: Partition[tensor, {n1, n2, ...}, d]
      // partitions each dimension in turn with block sizes `n_i` and a
      // uniform offset `d`.
      let per_dimension = match (positive_machine(&args[1]), args.get(2)) {
        (Some(_), Some(Expr::List(offsets))) => {
          Some(Expr::List(vec![args[1].clone(); offsets.len()].into()))
        }
        _ => None,
      };
      if let Expr::List(ns) = per_dimension.as_ref().unwrap_or(&args[1]) {
        let Some(sizes) =
          ns.iter().map(positive_machine).collect::<Option<Vec<_>>>()
        else {
          ilsmp(2);
          return uneval();
        };
        let offsets: Option<Vec<i128>> = if args.len() >= 3 {
          match &args[2] {
            Expr::List(ds) if ds.len() == sizes.len() => {
              ds.iter().map(positive_machine).collect()
            }
            e => positive_machine(e).map(|n| vec![n; sizes.len()]),
          }
        } else {
          Some(sizes.clone())
        };
        let Some(offsets) = offsets else {
          ilsmp(3);
          return uneval();
        };
        {
          // Depth check: a {n1, ..., nk} size spec needs a depth-k
          // rectangular object, else Partition::pdep
          let mut dims: Vec<usize> = match &args[0] {
            Expr::FunctionCall { name, args: parts }
              if !parts.iter().any(|p| {
                matches!(p, Expr::FunctionCall { name: inner, .. }
                  if inner == name)
              }) =>
            {
              vec![parts.len()]
            }
            _ => Vec::new(),
          };
          let mut cursor = &args[0];
          while let Expr::List(rows) = cursor {
            dims.push(rows.len());
            match rows.first() {
              Some(first)
                if rows.iter().all(|r| {
                  matches!(r, Expr::List(a) if matches!(first, Expr::List(b) if a.len() == b.len()))
                }) =>
              {
                cursor = first;
              }
              _ => break,
            }
          }
          if dims.len() < sizes.len() {
            let dims_expr = Expr::List(
              dims
                .iter()
                .map(|&d| Expr::Integer(d as i128))
                .collect::<Vec<_>>()
                .into(),
            );
            crate::emit_message(&crate::syntax::format_message_with_expr(
              &format!(
                "Partition::pdep: Depth {} requested in object with dimensions ",
                sizes.len()
              ),
              &dims_expr,
              ".",
            ));
            return Some(Ok(unevaluated("Partition", args)));
          }
          return Some(list_helpers_ast::partition_multi_dim_ast(
            &args[0],
            &sizes,
            &offsets,
            args.get(3),
            args.get(4),
          ));
        }
      }
      // Any other second argument is an invalid size spec. The message
      // displays an UpTo wrapper's content; the return keeps the wrapper.
      let mut display_args = args.to_vec();
      if let Expr::FunctionCall {
        name: ut_name,
        args: ut_args,
      } = &args[1]
        && ut_name == "UpTo"
        && ut_args.len() == 1
      {
        display_args[1] = ut_args[0].clone();
      }
      let (tag, sign) = if args.len() > 2 {
        ("ilsmn", "non-negative")
      } else {
        ("ilsmp", "positive")
      };
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!(
          "Partition::{tag}: Single or list of {sign} machine-sized integers expected at position 2 of "
        ),
        &call("Partition", display_args),
        ".",
      ));
      return uneval();
    }
    "Permutations" if !args.is_empty() && args.len() <= 2 => {
      return Some(list_helpers_ast::permutations_ast(args));
    }
    // `Combinatorica\`Cofactor[m, {i, j}]`: the signed minor
    // (-1)^(i + j) Det[m without row i and column j].
    "Combinatorica`Cofactor" if args.len() == 2 => {
      let uneval = || Ok(unevaluated(name, args));
      let (Expr::List(ij), true) = (
        &args[1],
        matches!(
          crate::evaluator::evaluate_expr_to_expr(&Expr::FunctionCall {
            name: "MatrixQ".to_string(),
            args: vec![args[0].clone()].into(),
          }),
          Ok(Expr::Identifier(ref t)) if t == "True"
        ),
      ) else {
        return Some(uneval());
      };
      let [Expr::Integer(i), Expr::Integer(j)] = ij.as_slice() else {
        return Some(uneval());
      };
      let call = |name: &str, args: Vec<Expr>| Expr::FunctionCall {
        name: name.to_string(),
        args: args.into(),
      };
      let minor = call(
        "Det",
        vec![call(
          "Drop",
          vec![
            args[0].clone(),
            Expr::List(vec![Expr::Integer(*i)].into()),
            Expr::List(vec![Expr::Integer(*j)].into()),
          ],
        )],
      );
      let sign = if (i + j) % 2 == 0 { 1 } else { -1 };
      return Some(crate::evaluator::evaluate_expr_to_expr(&call(
        "Times",
        vec![Expr::Integer(sign), minor],
      )));
    }
    // A size past the machine integers stays as it is (the package's own
    // iterators refuse it). A permutation rank may be any integer: it is
    // taken modulo n!.
    "Combinatorica`UnrankPermutation"
    | "Combinatorica`Partitions"
    | "Combinatorica`Permutations"
    | "Combinatorica`Derangements"
    | "Combinatorica`SymmetricGroup"
    | "Combinatorica`AlternatingGroup"
    | "Combinatorica`CyclicGroup"
    | "Combinatorica`DihedralGroup"
      if args
        .get(usize::from(name == "Combinatorica`UnrankPermutation")..)
        .unwrap_or_default()
        .iter()
        .any(|a| match a {
          Expr::Integer(n) => i64::try_from(*n).is_err(),
          Expr::BigInteger(_) => true,
          _ => false,
        }) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "Combinatorica`UnrankPermutation" if args.len() == 2 => {
      return Some(list_helpers_ast::combinatorica_unrank_permutation_ast(
        args,
      ));
    }
    "Combinatorica`Partitions" if args.len() == 1 => {
      return Some(crate::functions::math_ast::integer_partitions_ast(args));
    }
    "Combinatorica`NextPermutation" if args.len() == 1 => {
      return Some(list_helpers_ast::combinatorica_next_permutation_ast(args));
    }
    "Combinatorica`Permutations" if args.len() == 1 => {
      return Some(list_helpers_ast::combinatorica_permutations_ast(args));
    }
    "Combinatorica`RandomPermutation" if args.len() == 1 => {
      return Some(list_helpers_ast::combinatorica_random_permutation_ast(
        args,
      ));
    }
    "Combinatorica`StableMarriage" if args.len() == 2 => {
      return Some(list_helpers_ast::combinatorica_stable_marriage_ast(args));
    }
    "Combinatorica`RandomSubset" if args.len() == 1 => {
      return Some(list_helpers_ast::combinatorica_random_subset_ast(args));
    }
    "Combinatorica`FromCycles" if args.len() == 1 => {
      return Some(list_helpers_ast::combinatorica_from_cycles_ast(args));
    }
    "Combinatorica`PermutationWithCycle" if args.len() == 2 => {
      return Some(list_helpers_ast::combinatorica_permutation_with_cycle_ast(
        args,
      ));
    }
    "Combinatorica`ToCycles" if args.len() == 1 => {
      return Some(list_helpers_ast::combinatorica_to_cycles_ast(args));
    }
    "Combinatorica`Orbits" if args.len() == 2 => {
      return Some(list_helpers_ast::combinatorica_orbits_ast(args, false));
    }
    "Combinatorica`OrbitRepresentatives" if args.len() == 2 => {
      return Some(list_helpers_ast::combinatorica_orbits_ast(args, true));
    }
    "Combinatorica`RandomKSubset" if args.len() == 2 => {
      return Some(list_helpers_ast::combinatorica_random_k_subset_ast(args));
    }
    // `KSubsets[l, k]`: the k-element subsets, in Subsets' order.
    "Combinatorica`KSubsets" if args.len() == 2 => {
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Subsets",
        &[args[0].clone(), Expr::List(vec![args[1].clone()].into())],
      ));
    }
    "Combinatorica`KSetPartitions" if args.len() == 2 => {
      return Some(list_helpers_ast::combinatorica_k_set_partitions_ast(args));
    }
    "Combinatorica`Josephus" if args.len() == 2 => {
      return Some(list_helpers_ast::combinatorica_josephus_ast(args));
    }
    "Combinatorica`Tableaux" if args.len() == 1 => {
      return Some(list_helpers_ast::combinatorica_tableaux_ast(args));
    }
    "Combinatorica`NumberOfTableaux" if args.len() == 1 => {
      return Some(list_helpers_ast::combinatorica_number_of_tableaux_ast(
        args,
      ));
    }
    "Combinatorica`Backtrack" if (1..=4).contains(&args.len()) => {
      return Some(list_helpers_ast::combinatorica_backtrack_ast(args));
    }
    "Combinatorica`FromUnorderedPairs"
    | "Combinatorica`FromOrderedPairs"
    | "Combinatorica`SetGraphOptions"
    | "Combinatorica`V"
    | "Combinatorica`ToAdjacencyLists"
    | "Combinatorica`ConnectedComponents"
    | "Combinatorica`BreadthFirstTraversal"
    | "Combinatorica`Neighborhood"
    | "Combinatorica`IsomorphicQ"
    | "Combinatorica`SpringEmbedding"
    | "Combinatorica`DegreeSequence"
    | "Combinatorica`ToUnorderedPairs"
    | "Combinatorica`ShortestPath"
    | "Combinatorica`GraphDistanceMatrix"
    | "Combinatorica`RandomGraph"
    | "Combinatorica`ExactRandomGraph"
    | "Combinatorica`DeleteEdges"
    | "Combinatorica`CompleteGraph"
    | "Combinatorica`Cycle"
    | "Combinatorica`EmptyGraph"
    | "Combinatorica`AddEdges"
    | "Combinatorica`GridGraph"
    | "Combinatorica`BooleanAlgebra"
    | "Combinatorica`InduceSubgraph"
    | "Combinatorica`ListGraphs"
    | "Combinatorica`CodeToLabeledTree"
    | "Combinatorica`RandomTree"
    | "Combinatorica`RadialEmbedding"
    | "Combinatorica`ConnectedQ"
    | "Combinatorica`Vertices"
    | "Combinatorica`AllPairsShortestPath"
    | "Combinatorica`ShowGraph"
    | "Combinatorica`ShowLabeledGraph"
    | "Combinatorica`ToAdjacencyMatrix"
    | "Combinatorica`IncidenceMatrix"
    | "Combinatorica`Edges"
    | "Combinatorica`M" => {
      return Some(
        crate::functions::combinatorica_graph::combinatorica_graph_ast(
          name, args,
        ),
      );
    }
    "Combinatorica`SymmetricGroup"
    | "Combinatorica`AlternatingGroup"
    | "Combinatorica`CyclicGroup"
    | "Combinatorica`DihedralGroup"
      if args.len() == 1 =>
    {
      return Some(list_helpers_ast::combinatorica_group_ast(name, args));
    }
    "Combinatorica`Derangements" if args.len() == 1 => {
      return Some(list_helpers_ast::combinatorica_derangements_ast(args));
    }
    "Signature" if args.len() == 1 => {
      use crate::functions::list_helpers_ast::sorting::canonical_cmp;
      // Signature operates on any non-atomic expression: it treats the
      // level-1 parts (the arguments, regardless of head — `List`, `Cycles`,
      // `f`, …) as a sequence and returns the sign of the permutation that
      // canonically sorts them, or 0 if two parts are equal. `Rational`/
      // `Complex` are atoms despite their FunctionCall head, so they don't
      // qualify. Ordering uses the canonical Order (numeric, not string — so
      // `Signature[{10, 2}]` is -1, not the old string-compare 1).
      // (An association is atomic here, and so is a string.)
      let children = match &args[0] {
        Expr::Association(_) | Expr::String(_) => None,
        other => crate::functions::list_helpers_ast::expr_children(other),
      };
      if let Some(owned) = &children {
        let items: Vec<&Expr> = owned.iter().collect();
        let mut inversions: u64 = 0;
        for i in 0..items.len() {
          for j in (i + 1)..items.len() {
            match canonical_cmp(items[i], items[j]) {
              std::cmp::Ordering::Equal => return Some(Ok(Expr::Integer(0))),
              std::cmp::Ordering::Greater => inversions += 1,
              std::cmp::Ordering::Less => {}
            }
          }
        }
        return Some(Ok(Expr::Integer(if inversions.is_multiple_of(2) {
          1
        } else {
          -1
        })));
      }
      // Atomic argument (Integer, Real, String, Symbol, Rational, …): emit the
      // Wolfram `normal` message and leave the call unevaluated.
      let is_atom = crate::functions::predicate_ast::atom_q_ast(
        std::slice::from_ref(&args[0]),
      )
      .is_ok_and(|r| matches!(r, Expr::Identifier(ref s) if s == "True"));
      if is_atom {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Signature::normal: Nonatomic expression expected at position 1 in Signature[",
          &args[0],
          "].",
        ));
      }
      return Some(Ok(unevaluated("Signature", args)));
    }
    // Signature[list, p] counts the pairs that p does not decide with True
    // or False as inversions.
    "Signature" if args.len() == 2 => {
      let children = match &args[0] {
        Expr::Association(_) | Expr::String(_) => None,
        other => crate::functions::list_helpers_ast::expr_children(other),
      };
      let Some(items) = children else {
        if !matches!(&args[0], Expr::Pattern { .. }) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Signature::normal: Nonatomic expression expected at position 1 in ",
            &unevaluated("Signature", args),
            ".",
          ));
        }
        return Some(Ok(unevaluated("Signature", args)));
      };
      let mut inversions: u64 = 0;
      for (i, a) in items.iter().enumerate() {
        for b in &items[i + 1..] {
          let decided =
            match crate::functions::list_helpers_ast::apply_func_to_args(
              &args[1],
              &[a.clone(), b.clone()],
            ) {
              Ok(v) => {
                matches!(&v, Expr::Identifier(s) if s == "True" || s == "False")
              }
              Err(e) => return Some(Err(e)),
            };
          if decided {
            continue;
          }
          if crate::evaluator::pattern_matching::expr_equal(a, b) {
            return Some(Ok(Expr::Integer(0)));
          }
          inversions += 1;
        }
      }
      let sign = if inversions.is_multiple_of(2) { 1 } else { -1 };
      return Some(Ok(Expr::Integer(sign)));
    }
    "Subsets" if !args.is_empty() && args.len() <= 3 => {
      return Some(list_helpers_ast::subsets_ast(args));
    }
    // SubsetPosition[list, sub, n] gives the first n.
    "SubsetPosition"
      if (3..=4).contains(&args.len())
        && !matches!(
          &args[2],
          Expr::Rule { .. } | Expr::RuleDelayed { .. }
        ) =>
    {
      let limit = match &args[2] {
        Expr::Integer(n) if *n >= 0 => *n as usize,
        Expr::Identifier(s) if s == "Infinity" => usize::MAX,
        _ => {
          let held = unevaluated(name, args);
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "SubsetPosition::innf: Non-negative integer or Infinity \
             expected at position 3 in ",
            &held,
            ".",
          ));
          return Some(Ok(held));
        }
      };
      let mut without = args.to_vec();
      without.remove(2);
      return Some(evaluate_function_call_ast(name, &without).map(|all| {
        match &all {
          Expr::List(found) => {
            Expr::List(found.iter().take(limit).cloned().collect())
          }
          _ => unevaluated(name, args),
        }
      }));
    }
    "SubsetPosition" if args.len() == 2 => {
      return Some(list_helpers_ast::subset_position_ast(&args[0], &args[1]));
    }
    // Overlaps -> False keeps only the position lists that share no
    // position with one found earlier.
    "SubsetPosition"
      if args.len() == 3
        && let Some((Expr::Identifier(o), Expr::Identifier(v), _)) =
          crate::functions::expr_form::rule_parts(&args[2])
        && o == "Overlaps"
        && (v == "True" || v == "False") =>
    {
      let all = list_helpers_ast::subset_position_ast(&args[0], &args[1]);
      if v == "True" {
        return Some(all);
      }
      let found = match &all {
        Ok(Expr::List(found)) => found.to_vec(),
        _ => return Some(all),
      };
      let mut used: Vec<i128> = Vec::new();
      let mut kept: Vec<Expr> = Vec::new();
      for positions in &found {
        let Expr::List(ps) = positions else {
          return Some(all);
        };
        let Some(ps) = ps
          .iter()
          .map(|p| match p {
            Expr::Integer(i) => Some(*i),
            _ => None,
          })
          .collect::<Option<Vec<i128>>>()
        else {
          return Some(all);
        };
        if ps.iter().any(|p| used.contains(p)) {
          continue;
        }
        used.extend(ps);
        kept.push(positions.clone());
      }
      return Some(Ok(Expr::List(kept.into())));
    }
    "SubsetCases" if args.len() == 2 || args.len() == 3 => {
      let max_count = if args.len() == 3 {
        match &args[2] {
          Expr::Integer(n) if *n >= 0 => Some(*n as usize),
          Expr::Identifier(s) if s == "Infinity" => None,
          _ => {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "SubsetCases::innf: Non-negative integer or Infinity expected \
               at position 3 in ",
              &unevaluated(name, args),
              ".",
            ));
            return Some(Ok(unevaluated(name, args)));
          }
        }
      } else {
        None
      };
      return Some(list_helpers_ast::subset_cases_ast(
        &args[0], &args[1], max_count,
      ));
    }
    "SubsetCount" if args.len() == 2 => {
      if !matches!(&args[0], Expr::List(_)) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "SubsetCount::list: List expected at position 1 in ",
          &unevaluated(name, args),
          ".",
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      return Some(list_helpers_ast::subset_count_ast(&args[0], &args[1]));
    }
    "Subsequences" if !args.is_empty() && args.len() <= 2 => {
      return Some(list_helpers_ast::subsequences_ast(args));
    }
    // Subsequences[list, nspec, s]: the subsequences that Take picks by s.
    "Subsequences" if args.len() == 3 => {
      let all = match list_helpers_ast::subsequences_ast(&args[..2]) {
        Ok(all @ Expr::List(_)) => all,
        Ok(_) => return Some(Ok(unevaluated(name, args))),
        Err(e) => return Some(Err(e)),
      };
      let taken = crate::quietly(|| {
        crate::evaluator::evaluate_function_call_ast(
          "Take",
          &[all.clone(), args[2].clone()],
        )
      });
      if let Ok(Expr::List(_)) = taken {
        return Some(taken);
      }
      if matches!(&args[2], Expr::List(p)
        if matches!(p.as_slice(), [Expr::Integer(0)]))
      {
        return Some(Ok(Expr::List(vec![].into())));
      }
      let Expr::List(items) = &all else {
        unreachable!()
      };
      let span: Option<Vec<i128>> = match &args[2] {
        Expr::Integer(n) if *n >= 0 => Some(vec![1, *n, 1]),
        Expr::Integer(n) => Some(vec![*n, -1, 1]),
        Expr::List(parts) => {
          let given: Option<Vec<i128>> =
            parts.iter().map(expr_to_i128).collect();
          match given.as_deref() {
            Some([m]) => Some(vec![*m, *m, 1]),
            Some([m, n]) => Some(vec![*m, *n, 1]),
            Some([_, _, _]) => given,
            _ => None,
          }
        }
        _ => None,
      };
      if let Some(span) = span {
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "Subsequences::take: Not all elements were found when attempting \
             to take the sequence {{}} from {{}}, which has length {}.",
            items.len()
          ),
          &[
            &Expr::List(
              span
                .into_iter()
                .map(Expr::Integer)
                .collect::<Vec<_>>()
                .into(),
            ),
            &unevaluated(name, &args[..2]),
          ],
        ));
      }
      return Some(Ok(unevaluated(name, args)));
    }
    "Groupings" if args.len() == 2 => {
      return Some(list_helpers_ast::groupings_ast(args));
    }
    // Groupings[n, ops, h] puts h around each grouping.
    "Groupings" if args.len() == 3 => {
      return Some(match list_helpers_ast::groupings_ast(args) {
        Ok(Expr::List(ref groupings)) => groupings
          .iter()
          .map(|g| crate::evaluator::apply_function_to_arg(&args[2], g))
          .collect::<Result<Vec<_>, _>>()
          .map(|v| Expr::List(v.into())),
        other => other,
      });
    }
    "PeakDetect" if !args.is_empty() && args.len() <= 5 => {
      return Some(list_helpers_ast::peak_detect_ast(args));
    }
    "SparseArray" if !args.is_empty() => {
      let is_dimension = |e: &Expr| matches!(e, Expr::Integer(n) if *n >= 0);
      let valid_dimensions = |e: &Expr| match e {
        Expr::Identifier(s) if s == "Automatic" => true,
        Expr::List(dims) => dims.iter().all(is_dimension),
        _ => is_dimension(e),
      };
      if let [rules, dims, ..] = args
        && !matches!(rules, Expr::Identifier(s) if s == "Automatic")
        && !valid_dimensions(dims)
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "SparseArray::adims: Array dimension specification ",
          dims,
          " should be Automatic, a non-negative machine integer or a list of \
           non-negative machine integers.",
        ));
        return Some(Ok(unevaluated("SparseArray", args)));
      }
      // An integer position with an index past the machine integers names
      // no element of any array: SparseArray::posr, call unevaluated.
      if let Expr::List(rules) = &args[0]
        && let Some((lhs, depth)) = rules.iter().find_map(|r| match r {
          Expr::Rule { pattern, .. } => match pattern.as_ref() {
            Expr::List(pos)
              if pos.iter().all(|p| {
                matches!(p, Expr::Integer(_) | Expr::BigInteger(_))
              }) && pos.iter().any(
                |p| !matches!(p, Expr::Integer(i) if i64::try_from(*i).is_ok()),
              ) =>
            {
              Some((r, pos.len()))
            }
            _ => None,
          },
          _ => None,
        })
      {
        use crate::syntax::MessagePiece;
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(
            "SparseArray::posr: The left-hand side of ".into(),
          ),
          MessagePiece::Expr(lhs),
          MessagePiece::Text(" in ".into()),
          MessagePiece::Expr(&args[0]),
          MessagePiece::Text(format!(
            " is not a position or a pattern that will match the position \
               of an element in an array with depth {depth}."
          )),
        ]));
        return Some(Ok(Expr::FunctionCall {
          name: "SparseArray".into(),
          args: args.to_vec().into(),
        }));
      }
      // (Whether `i` is neither an index nor a pattern for one.)
      fn no_index(i: &Expr) -> bool {
        match i {
          Expr::Identifier(_) | Expr::Constant(_) | Expr::String(_) => true,
          Expr::Real(f) => f.fract() != 0.0,
          Expr::FunctionCall { name, args } => {
            matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational")
              && args
                .iter()
                .all(|a| matches!(a, Expr::Integer(_)) || no_index(a))
          }
          _ => false,
        }
      }
      // Without dimensions, the first position sets the depth of all.
      if args.len() == 1
        && let Expr::List(rules) = &args[0]
        && let depth = sparse_rules_rank(&rules.iter().collect::<Vec<_>>())
        && let Some((_, bad)) = rules.iter().enumerate().find(|(i, rule)| {
          let (Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }) =
            rule
          else {
            return false;
          };
          match pattern.as_ref() {
            Expr::Integer(p) => depth != 1 || *p == 0,
            Expr::List(p) => {
              p.iter().any(|i| {
                matches!(i, Expr::Integer(0))
                  || crate::functions::predicate_ast::is_complex_number(i)
                  || p.len() == depth && no_index(i)
              }) ||
              // (A sequence pattern may stand for any number of indices.)
              p.iter().all(|i| {
                matches!(i, Expr::Integer(_) | Expr::Real(_))
                  || matches!(i, Expr::Pattern { blank_type: 1, .. })
              }) && p.len() != depth
            }
            number => {
              is_number_literal(number)
                || *i > 0
                  && crate::functions::predicate_ast::is_numeric_q(number)
            }
          }
        })
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "SparseArray::posr: The left-hand side of {{}} in {{}} is not a \
             position or a pattern that will match the position of an element \
             in an array with depth {depth}."
          ),
          &[bad, &args[0]],
        ));
        return Some(Ok(unevaluated("SparseArray", args)));
      }
      // A number that counts nothing has the rank of a position, though.
      if let Expr::List(rules) = &args[0]
        && let Some(
          rule @ (Expr::Rule { pattern, .. }
          | Expr::RuleDelayed { pattern, .. }),
        ) = rules.first()
        && crate::functions::predicate_ast::is_complex_number(pattern)
        && let Some(place) = match args.get(1) {
          None => Some("depth 1".to_string()),
          Some(n @ Expr::Integer(_)) => {
            Some(format!("dimensions {{{}}}", expr_to_string(n)))
          }
          _ => None,
        }
      {
        let tag = if args.len() == 1 { "posr" } else { "posd" };
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "SparseArray::{tag}: The left-hand side of {{}} in {{}} is not a \
             position or a pattern that will match the position of an element \
             in an array with {place}."
          ),
          &[rule, &args[0]],
        ));
        return Some(Ok(unevaluated("SparseArray", args)));
      }
      // Nothing fits into no places.
      if args.len() == 2
        && matches!(args[1], Expr::Integer(0))
        && matches!(&args[0], Expr::List(rules)
          if rules.iter().all(crate::syntax::is_rule_expr))
      {
        return Some(Ok(Expr::List(Vec::new().into())));
      }
      // What is neither a position nor a pattern gives no rank either.
      if (args.len() == 1 || matches!(&args[1], Expr::Integer(_)))
        && let Expr::List(rules) = &args[0]
        && let Some(
          rule @ (Expr::Rule { pattern, .. }
          | Expr::RuleDelayed { pattern, .. }),
        ) = rules.first()
        && (matches!(pattern.as_ref(), Expr::Identifier(_))
          || crate::functions::predicate_ast::is_numeric_q(pattern)
            && !is_number_literal(pattern))
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          "SparseArray::pos: The left-hand side of {} in {} is not a position \
           or pattern that will match a position.",
          &[rule, &args[0]],
        ));
        return Some(Ok(unevaluated("SparseArray", args)));
      }
      if let Some(message) = sparse_array_list_value(&args[0]) {
        crate::emit_message(&message);
        return Some(Ok(unevaluated("SparseArray", args)));
      }
      // After a rule only rules can follow. (An earlier rule outside the
      // dimensions is reported first, below.)
      if let Expr::List(rules) = &args[0]
        && let Some(
          Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. },
        ) = rules.first()
        && let Some(at) =
          rules.iter().position(|r| !crate::syntax::is_rule_expr(r))
        && args.get(1).is_none_or(|dims| {
          let before = Expr::List(rules[..at].to_vec().into());
          sparse_array_misplaced_rule(&before, dims).is_none()
        })
        && let Some(place) = match args.get(1) {
          None => Some(format!(
            "depth {}",
            match pattern.as_ref() {
              Expr::List(indices) => indices.len(),
              _ => 1,
            }
          )),
          Some(Expr::Integer(n)) => Some(format!("dimensions {{{n}}}")),
          Some(dims @ Expr::List(_)) => {
            Some(format!("dimensions {}", expr_to_string(dims)))
          }
          _ => None,
        }
      {
        let before = Expr::List(rules[..at].to_vec().into());
        crate::emit_message(&crate::syntax::format_message_slots(
          "SparseArray::rule: {} in {} is not a replacement rule.",
          &[&rules[at], &before],
        ));
        let tag = if args.len() == 1 { "posr" } else { "posd" };
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "SparseArray::{tag}: The left-hand side of {{}} in {{}} is not a \
             position or a pattern that will match the position of an element \
             in an array with {place}."
          ),
          &[&rules[at], &args[0]],
        ));
        return Some(Ok(unevaluated("SparseArray", args)));
      }
      // Without room for an element the rules do nothing.
      if let [Expr::List(all), Expr::List(dims), rest @ ..] = args
        && dims.iter().any(|d| matches!(d, Expr::Integer(0)))
        && dims.iter().all(|d| matches!(d, Expr::Integer(0..)))
        && !all.is_empty()
        && all.iter().all(crate::syntax::is_rule_expr)
      {
        let mut empty =
          vec![Expr::List(vec![].into()), Expr::List(dims.clone())];
        empty.extend(rest.iter().cloned());
        return Some(list_helpers_ast::sparse_array_normalize_ast(&empty));
      }
      // A rule whose position cannot lie inside the given dimensions is
      // reported with SparseArray::posd and the call stays unevaluated.
      if args.len() >= 2
        && let Some(bad) = sparse_array_misplaced_rule(&args[0], &args[1])
      {
        use crate::syntax::MessagePiece;
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          MessagePiece::Text(
            "SparseArray::posd: The left-hand side of ".into(),
          ),
          MessagePiece::Expr(bad),
          MessagePiece::Text(" in ".into()),
          MessagePiece::Expr(&args[0]),
          MessagePiece::Text(
            " is not a position or a pattern that will match the position \
             of an element in an array with dimensions "
              .into(),
          ),
          MessagePiece::Expr(&sparse_array_message_dims(&args[0], &args[1])),
          MessagePiece::Text(".".into()),
        ]));
        return Some(Ok(Expr::FunctionCall {
          name: "SparseArray".into(),
          args: args.to_vec().into(),
        }));
      }
      // Normalize to canonical form: SparseArray[Automatic, dims, default, rules].
      // Use Normal[] to expand to a dense nested list.
      return Some(list_helpers_ast::sparse_array_normalize_ast(args));
    }
    "Normal" if args.len() == 1 => {
      // A conditional expression is stripped of its condition, wherever it
      // stands.
      if crate::functions::dsolve_tools::mentions_head(
        &args[0],
        "ConditionalExpression",
      ) {
        fn strip(e: &Expr) -> Expr {
          match e {
            Expr::FunctionCall { name, args }
              if name == "ConditionalExpression" && args.len() == 2 =>
            {
              strip(&args[0])
            }
            other => crate::syntax::map_children(other, &strip),
          }
        }
        return Some(evaluate_expr_to_expr(&call1("Normal", strip(&args[0]))));
      }
      // A series that could not be expanded is its function.
      if let Expr::FunctionCall { name, args: series } = &args[0]
        && name == "Series"
        && match series.as_slice() {
          // (An atom alone is no function.)
          [only] => {
            !crate::functions::list_helpers_ast::sorting::is_atomic_arg(only)
          }
          all => !all.is_empty(),
        }
      {
        return Some(Ok(series[0].clone()));
      }
      // An array that could not be made stays as written.
      if let Expr::FunctionCall { name, args: array } = &args[0]
        && name == "SparseArray"
        && let [rules, dims] = &array[..]
        && !matches!(rules, Expr::Identifier(_))
        && sparse_array_misplaced_rule(rules, dims).is_some()
      {
        return Some(Ok(args[0].clone()));
      }
      // Normal[RootSum[f, form]] writes the sum out over the roots.
      if let Expr::FunctionCall {
        name: head,
        args: sum,
      } = &args[0]
        && head == "RootSum"
      {
        match crate::functions::polynomial_ast::root_sum_terms(sum) {
          Ok(Some(terms)) => return Some(Ok(terms)),
          Ok(None) => {}
          Err(e) => return Some(Err(e)),
        }
      }
      // Normal[TemporalData[{p1, …}, tspec]] is the list of its paths.
      if let Some(paths) =
        crate::functions::timeseries_ast::temporal_data_normal(&args[0])
      {
        return Some(Ok(paths));
      }
      // Normal[QuantityArray[…]] is the explicit array of Quantity elements.
      if let Some(list) =
        crate::functions::quantity_ast::quantity_array_to_list(&args[0])
      {
        return Some(Ok(list));
      }
      // Normal[FittedModel[...]] extracts the fitted expression
      if let Expr::FunctionCall {
        name,
        args: fm_args,
      } = &args[0]
        && name == "FittedModel"
      {
        return Some(
          crate::functions::linear_algebra_ast::fitted_model_normal(fm_args),
        );
      }
      // Normal[LowerTriangularMatrix[…]] (and the other structured-matrix
      // wrappers produced by LUDecomposition) expands to the dense list.
      if let Some(dense) =
        crate::functions::linear_algebra_ast::structured_matrix_to_dense(
          &args[0],
        )
      {
        return Some(Ok(dense));
      }
      // Normal[NumericArray[list, type]] returns the underlying list
      // (`{{1,2},{3,4}}`), discarding the dtype tag — wolframscript does
      // the same.
      if let Expr::FunctionCall {
        name,
        args: na_args,
      } = &args[0]
        && name == "NumericArray"
        && (na_args.len() == 1 || na_args.len() == 2)
        && matches!(&na_args[0], Expr::List(_))
      {
        // (A machine number among them makes all of them machine numbers.)
        if na_args.len() == 1 && crate::syntax::contains_inexact(&na_args[0]) {
          return Some(crate::evaluator::evaluate_function_call_ast(
            "N",
            &na_args[..1],
          ));
        }
        return Some(Ok(na_args[0].clone()));
      }
      // Normal[ByteArray["base64"]] extracts the byte list
      if let Expr::FunctionCall {
        name,
        args: ba_args,
      } = &args[0]
        && name == "ByteArray"
        && ba_args.len() == 1
      {
        if let Expr::String(b64) = &ba_args[0] {
          use base64::Engine;
          let engine = base64::engine::general_purpose::STANDARD;
          if let Ok(decoded) = engine.decode(b64) {
            let bytes: Vec<Expr> =
              decoded.iter().map(|b| Expr::Integer(*b as i128)).collect();
            return Some(Ok(Expr::List(bytes.into())));
          }
        }
        // Fallback: if it's already a list (shouldn't happen but be safe)
        if let Expr::List(items) = &ba_args[0] {
          let valid = items
            .iter()
            .all(|b| matches!(b, Expr::Integer(n) if (0..=255).contains(n)));
          return Some(Ok(if valid {
            ba_args[0].clone()
          } else {
            args[0].clone()
          }));
        }
      }
      // Normal[SparseArray[...]] expands to a regular list
      if let Expr::FunctionCall {
        name,
        args: sa_args,
      } = &args[0]
        && name == "SparseArray"
      {
        // (One with a rule outside its dimensions stays.)
        if let [rules, dims, ..] = &sa_args[..]
          && sparse_array_misplaced_rule(rules, dims).is_some()
        {
          return Some(Ok(args[0].clone()));
        }
        return Some(list_helpers_ast::sparse_array_ast(sa_args));
      }
      // Normal[Dataset[data, ...]] extracts the data
      if let Some(data) =
        crate::functions::dataset_ast::dataset_contents(&args[0])
      {
        return Some(Ok(data));
      }
      // Normal[Tabular[data, ...]] extracts the data
      if let Expr::FunctionCall {
        name,
        args: tab_args,
      } = &args[0]
        && name == "Tabular"
        && !tab_args.is_empty()
      {
        // For column-oriented data (Association with list values), transpose to rows
        if let Expr::Association(pairs) = &tab_args[0]
          && !pairs.is_empty()
          && pairs.iter().all(|(_, v)| matches!(v, Expr::List(_)))
        {
          // Determine number of rows from the longest column
          let num_rows = pairs
            .iter()
            .map(|(_, v)| {
              if let Expr::List(items) = v {
                items.len()
              } else {
                0
              }
            })
            .max()
            .unwrap_or(0);
          // Build row-oriented associations
          let mut rows = Vec::new();
          for i in 0..num_rows {
            let mut row_pairs = Vec::new();
            for (k, v) in pairs {
              let val = if let Expr::List(items) = v {
                items.get(i).cloned().unwrap_or(call0("Missing"))
              } else {
                v.clone()
              };
              row_pairs.push((k.clone(), val));
            }
            rows.push(Expr::Association(row_pairs));
          }
          return Some(Ok(Expr::List(rows.into())));
        }
        return Some(Ok(tab_args[0].clone()));
      }
      // A list of structured matrices has each made dense.
      if let Expr::List(items) = &args[0]
        && items
          .iter()
          .any(crate::functions::linear_algebra_ast::is_structured_matrix)
      {
        return Some(
          items
            .iter()
            .map(|e| evaluate_expr_to_expr(&call1("Normal", e.clone())))
            .collect::<Result<Vec<_>, _>>()
            .map(|items| Expr::List(items.into())),
        );
      }
      // Every series inside an expression becomes its polynomial:
      // `E^SeriesData[…] * SeriesData[…]` (Stirling's series for Gamma).
      if !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "SeriesData")
        && contains_series_data(&args[0])
      {
        fn normalize(e: &Expr) -> Expr {
          if matches!(e, Expr::FunctionCall { name, args } if name == "SeriesData" && args.len() == 6)
          {
            return evaluate_expr_to_expr(&call1("Normal", e.clone()))
              .unwrap_or_else(|_| e.clone());
          }
          crate::syntax::map_children(e, &normalize)
        }
        return Some(evaluate_expr_to_expr(&normalize(&args[0])));
      }
      // Normal[SeriesData[x, x0, {c0, c1, ...}, nmin, nmax, den]]
      // => sum(c_i * (x - x0)^((nmin + i)/den), i=0..len-1)
      if let Expr::FunctionCall {
        name,
        args: sd_args,
      } = &args[0]
        && name == "SeriesData"
        && sd_args.len() == 6
      {
        let var = &sd_args[0];
        let x0 = &sd_args[1];
        let Expr::List(coeffs) = &sd_args[2] else {
          return Some(Ok(args[0].clone()));
        };
        let nmin = match &sd_args[3] {
          Expr::Integer(n) => *n,
          _ => return Some(Ok(args[0].clone())),
        };

        if coeffs.is_empty() {
          return Some(Ok(Expr::Integer(0)));
        }

        let is_zero_center = matches!(x0, Expr::Integer(0));
        // A series expanded at Infinity is a series in 1/x: the i-th term is
        // `c_i * x^(-(nmin + i))`. The base is just `x` and the exponents are
        // negated (handled where `power` is computed below).
        let is_infinity = matches!(x0, Expr::Identifier(s) if s == "Infinity");

        // Build the base expression: x, (-x0 + x), or x (at Infinity).
        let base = if is_zero_center || is_infinity {
          var.clone()
        } else {
          plus2(neg1(x0.clone()), var.clone())
        };

        // Build terms: c_i * base^(nmin + i). Recursively apply Normal to
        // any inner `SeriesData` coefficient so multivariate Series like
        // `Series[Exp[x-y], {x,0,2}, {y,0,2}] // Normal` collapse to a
        // genuine bivariate polynomial.
        let mut terms: Vec<Expr> = Vec::new();
        for (i, coeff) in coeffs.iter().enumerate() {
          if matches!(coeff, Expr::Integer(0)) {
            continue;
          }
          let coeff_normalized = if matches!(
            coeff,
            Expr::FunctionCall { name, args } if name == "SeriesData" && args.len() == 6
          ) {
            let inner = call1("Normal", coeff.clone());
            match evaluate_expr_to_expr(&inner) {
              Ok(v) => v,
              Err(e) => return Some(Err(e)),
            }
          } else {
            coeff.clone()
          };
          let raw_power = nmin + i as i128;
          let power = if is_infinity { -raw_power } else { raw_power };
          // Exponents are in units of 1/den: `{…}, 1, 5, 2` is a series in
          // half powers.
          let den = match &sd_args[5] {
            Expr::Integer(d) if *d > 1 => *d,
            _ => 1,
          };
          let exponent = if den == 1 {
            Expr::Integer(power)
          } else {
            crate::functions::math_ast::make_rational(power, den)
          };
          // base^power
          let base_pow = if power == 0 {
            None
          } else if power == den {
            Some(base.clone())
          } else {
            Some(pow2(base.clone(), exponent))
          };

          // Build c * x^n in Mathematica's canonical form:
          // Rational[-a,b]*x^n => -(a*x^n)/b  which prints as -(a*x^n)/b
          let term = match base_pow {
            None => coeff_normalized,
            Some(bp) => {
              // Evaluate the Times to get canonical form
              let t = times2(coeff_normalized, bp);
              match evaluate_expr_to_expr(&t) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
              }
            }
          };
          terms.push(term);
        }

        if terms.is_empty() {
          return Some(Ok(Expr::Integer(0)));
        }

        // At Infinity the terms are powers of 1/x; let the evaluator put them
        // in canonical Plus order (most-negative exponent first, matching
        // wolframscript). For a finite center the natural low-to-high build
        // order is already canonical, so keep it to avoid disturbing it.
        // So does a series with machine coefficients, whose `0.` terms and
        // negative reals the evaluated sum folds and signs (`2. - 3.*x^2`).
        // A Laurent series is not: the constant leads the negative powers
        // (`1 + x^(-1) + x`).
        // Nor is one with logarithms of the variable among its coefficients.
        // (Numbers such as `Log[3]` follow the powers of a sum.)
        if is_infinity
          || nmin < 0
          || (!is_zero_center && terms.len() > 1)
          || matches!(var, Expr::Identifier(v) if coeffs
            .iter()
            .any(|c| crate::functions::polynomial_ast::contains_var(c, v)))
          || coeffs.iter().any(|c| matches!(c, Expr::Real(_)))
        {
          let plus = plus(terms);
          return Some(evaluate_expr_to_expr(&plus));
        }

        // Combine the terms into one flat Plus, preserving their order (low
        // to high power). A nested binary chain would print the same but
        // address its parts wrongly: `Part[…, 1 ;; n]` would see only two
        // operands. A coefficient that is itself a sum is spliced in, as
        // the Flat Plus would.
        if terms.len() == 1 {
          return Some(Ok(terms.pop().unwrap()));
        }
        let mut flat: Vec<Expr> = Vec::with_capacity(terms.len());
        for term in terms {
          match &term {
            Expr::FunctionCall { name, args } if name == "Plus" => {
              flat.extend(args.iter().cloned());
            }
            _ => flat.push(term),
          }
        }
        return Some(Ok(plus(flat)));
      }
      // Normal[<|k -> v, ...|>] converts Association to List of rules.
      // A `RuleDelayed { pattern == key, replacement }` value is the marker
      // for an entry that was originally `key :> value`; preserve it as
      // `key :> value` in the output list.
      if let Expr::Association(pairs) = &args[0] {
        let rules: Vec<Expr> = pairs
          .iter()
          .map(|(k, v)| match v {
            Expr::RuleDelayed {
              pattern,
              replacement,
            } if crate::syntax::assoc_marker_matches(k, pattern) => {
              rule_delayed_expr(k.clone(), *replacement.clone())
            }
            _ => rule_expr(k.clone(), v.clone()),
          })
          .collect();
        return Some(Ok(Expr::List(rules.into())));
      }
      // Normal[FunctionCall{Association, args}] converts to List
      if let Expr::FunctionCall {
        name,
        args: assoc_args,
      } = &args[0]
        && name == "Association"
      {
        return Some(Ok(Expr::List(assoc_args.clone())));
      }
      // Normal[GraphicsComplex[pts, data]] substitutes point indices with
      // their coordinates in `data`, returning "an ordinary list of
      // graphics primitives and directives".
      if let Expr::FunctionCall {
        name,
        args: gc_args,
      } = &args[0]
        && name == "GraphicsComplex"
        && gc_args.len() >= 2
        && let Expr::List(pts) = &gc_args[0]
      {
        return Some(Ok(
          crate::functions::graphics::graphics_complex_to_normal_form(
            pts,
            &gc_args[1],
            &gc_args[2..],
          ),
        ));
      }
      // For other expressions, recursively densify Associations/SparseArrays
      // in the arguments, then re-evaluate so structural operations over the
      // densified pieces resolve — e.g. Normal[SparseArray[..] + SparseArray[..]]
      // densifies each to a list and then evaluates the `{..} + {..}` sum.
      let converted = normal_convert_associations(&args[0]);
      // Only re-evaluate when densification actually changed the expression,
      // to avoid disturbing the plain `Normal[expr]` (no Association/
      // SparseArray) pass-through.
      if expr_to_string(&converted) == expr_to_string(&args[0]) {
        return Some(Ok(converted));
      }
      return Some(Ok(evaluate_expr_to_expr(&converted).unwrap_or(converted)));
    }
    // Normal[expr, h] normalizes only objects whose head is h (or in the list
    // h), leaving everything else — including the values of an untouched
    // Association — as-is.
    "Normal" if args.len() == 2 => {
      let heads = normal_head_spec_names(&args[1]);
      // No head to convert leaves the expression as it is.
      if heads.is_empty() {
        // (Arrays are made dense and series their values whatever the second
        // argument, but for an array.)
        fn holds_array(e: &Expr) -> bool {
          match e {
            Expr::FunctionCall { name, .. } => name == "SparseArray",
            Expr::List(items) => items.iter().any(holds_array),
            _ => false,
          }
        }
        if !holds_array(&args[1])
          && (holds_array(&args[0])
            || crate::functions::timeseries_ast::series_pairs_of(&args[0])
              .is_some())
        {
          return Some(crate::evaluator::evaluate_function_call_ast(
            "Normal",
            &args[..1],
          ));
        }
        return Some(Ok(args[0].clone()));
      }
      return Some(Ok(normal_with_heads(&args[0], &heads)));
    }
    "First" if args.len() == 1 || args.len() == 2 => {
      let default = if args.len() == 2 {
        Some(&args[1])
      } else {
        None
      };
      return Some(
        list_helpers_ast::first_ast(&args[0], default)
          .and_then(|r| evaluate_if_unheld(name, &args[0], r))
          .and_then(|r| evaluate_used_default(r, default)),
      );
    }
    "Last" if args.len() == 1 || args.len() == 2 => {
      let default = if args.len() == 2 {
        Some(&args[1])
      } else {
        None
      };
      return Some(
        list_helpers_ast::last_ast(&args[0], default)
          .and_then(|r| evaluate_if_unheld(name, &args[0], r))
          .and_then(|r| evaluate_used_default(r, default)),
      );
    }
    "Rest" if args.len() == 1 => {
      return Some(list_helpers_ast::rest_ast(&args[0]));
    }
    "Most" if args.len() == 1 => {
      return Some(list_helpers_ast::most_ast(&args[0]));
    }
    // Take[expr] and Drop[expr] have no sequence specification, so they take
    // and drop nothing and give back the expression itself. (In particular
    // they are not operator forms — `Drop[1][list]` is `1[list]`.)
    "Take" | "Drop" if args.len() == 1 => {
      return Some(Ok(args[0].clone()));
    }
    // A graph is an atom without elements to take.
    "Take" | "Drop"
      if let [graph, Expr::Integer(n)] = args
        && *n != 0
        && matches!(graph, Expr::FunctionCall { name, .. } if name == "Graph")
        && crate::functions::predicate_ast::is_fully_atomic_object(graph) =>
    {
      let (from, to) = if *n > 0 { (1, *n) } else { (*n, -1) };
      list_helpers_ast::take_drop_message(name, from, to, graph);
      return Some(Ok(unevaluated(name, args)));
    }
    // A machine real with an integer value counts as that integer in a
    // sequence specification: `Take[list, 2.]` is `Take[list, 2]`.
    "Take" | "Drop"
      if args.len() >= 2 && args[1..].iter().any(has_integral_real) =>
    {
      let mut normalized = vec![args[0].clone()];
      normalized.extend(args[1..].iter().map(integral_reals_to_integers));
      if !normalized[1..].iter().any(has_integral_real) {
        return Some(crate::evaluator::evaluate_function_call_ast(
          name,
          &normalized,
        ));
      }
    }
    "Take" if args.len() >= 2 => {
      if let Some(r) = invalid_seq_spec(name, args) {
        return Some(r);
      }
      return Some(
        list_helpers_ast::take_multi_ast(&args[0], &args[1..])
          .and_then(|r| evaluate_rebuilt_head(name, &args[0], r)),
      );
    }
    "Drop" if args.len() == 2 => {
      if let Some(r) = invalid_seq_spec(name, args) {
        return Some(r);
      }
      return Some(
        list_helpers_ast::drop_ast(&args[0], &args[1])
          .and_then(|r| evaluate_rebuilt_head(name, &args[0], r)),
      );
    }
    "Drop" if args.len() == 3 => {
      if let Some(r) = invalid_seq_spec(name, args) {
        return Some(r);
      }
      return Some(list_helpers_ast::drop_multi_ast(
        &args[0], &args[1], &args[2],
      ));
    }
    "ArrayRules" if args.len() == 1 || args.len() == 2 => {
      // Structured matrices report the rules of the matrix they represent.
      if let Some(dense) =
        crate::functions::linear_algebra_ast::structured_matrix_to_dense(
          &args[0],
        )
      {
        let mut densified = args.to_vec();
        densified[0] = dense;
        return Some(array_rules_ast(&densified));
      }
      return Some(array_rules_ast(args));
    }
    // TakeDrop[list, spec] is {Take[list, spec], Drop[list, spec]} — but a
    // spec that does not fit is TakeDrop's own ::iseq, not the messages of
    // the two halves.
    "TakeDrop" if args.len() == 2 => {
      crate::push_quiet();
      let taken = list_helpers_ast::take_multi_ast(&args[0], &args[1..]);
      let dropped = list_helpers_ast::drop_ast(&args[0], &args[1]);
      crate::pop_quiet();
      let (taken, dropped) = match (taken, dropped) {
        (Ok(t), Ok(d)) => (t, d),
        (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
      };
      let refused = |e: &Expr, head: &str| matches!(e, Expr::FunctionCall { name, .. } if name == head);
      if refused(&taken, "Take") || refused(&dropped, "Drop") {
        let length = match &args[0] {
          Expr::List(items) => items.len(),
          Expr::FunctionCall { args: a, .. } => a.len(),
          _ => return Some(Ok(unevaluated("TakeDrop", args))),
        };
        if let Some(refused) = invalid_seq_spec("TakeDrop", args) {
          return Some(refused);
        }
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "TakeDrop::iseq: Invalid sequence specification ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(format!(
            " for an expression of length {length}."
          )),
        ]));
        return Some(Ok(unevaluated("TakeDrop", args)));
      }
      return Some(Ok(Expr::List(vec![taken, dropped].into())));
    }
    "ArrayFlatten" if args.len() == 1 => {
      return Some(Ok(array_flatten_ast(&args[0], args)));
    }
    // ArrayFlatten[a, r] glues a depth-2r block array. It is defined as
    // Flatten[a, {{1, r+1}, {2, r+2}, ..., {r, 2r}}]. r = 2 is the default,
    // whose dedicated path also pads scalar (e.g. 0) blocks; other ranks use
    // the level-spec Flatten equivalence.
    "ArrayFlatten" if args.len() == 2 => {
      let Some(r) = expr_to_i128(&args[1]).filter(|r| *r >= 1) else {
        return Some(Ok(unevaluated("ArrayFlatten", args)));
      };
      if r == 2 {
        return Some(Ok(array_flatten_ast(&args[0], args)));
      }
      let spec: Vec<Expr> = (1..=r)
        .map(|i| {
          Expr::List(vec![Expr::Integer(i), Expr::Integer(i + r)].into())
        })
        .collect();
      return Some(list_helpers_ast::flatten_unified_ast(&[
        args[0].clone(),
        Expr::List(spec.into()),
      ]));
    }
    "Flatten" if !args.is_empty() && args.len() <= 3 => {
      return Some(list_helpers_ast::flatten_unified_ast(args));
    }
    "Level" if args.len() >= 2 && args.len() <= 4 => {
      return Some(list_helpers_ast::level_unified_ast(args));
    }
    "Reverse" if args.len() == 1 => {
      return Some(list_helpers_ast::reverse_ast(&args[0]));
    }
    "Reverse" if args.len() == 2 => {
      return Some(list_helpers_ast::reverse_level_ast(&args[0], &args[1]));
    }
    // LexicographicSort[list, p] is Sort[list, LexicographicOrder[p]]: the
    // elements are compared position by position with the ordering p.
    "LexicographicSort" if args.len() == 2 => {
      if list_helpers_ast::is_atomic_arg(&args[0]) {
        list_helpers_ast::emit_nonatomic_normal_message(
          "LexicographicSort",
          args,
        );
        return Some(Ok(unevaluated("LexicographicSort", args)));
      }
      let order = Expr::Function {
        body: Box::new(call(
          "LexicographicOrder",
          vec![Expr::Slot(1), Expr::Slot(2), args[1].clone()],
        )),
      };
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Sort",
        &[args[0].clone(), order],
      ));
    }
    "LexicographicSort" if args.len() == 1 => {
      // Atomic arg: emit ::normal and stay unevaluated (matches Sort).
      if list_helpers_ast::is_atomic_arg(&args[0]) {
        list_helpers_ast::emit_nonatomic_normal_message(
          "LexicographicSort",
          args,
        );
        return Some(Ok(unevaluated("LexicographicSort", args)));
      }
      // LexicographicSort compares lists element by element (shorter lists are
      // NOT pulled to the front the way the canonical Sort does).
      return Some(list_helpers_ast::lexicographic_sort_ast(&args[0]));
    }
    "Sort" if args.len() == 1 && matches!(&args[0], Expr::Image { .. }) => {
      list_helpers_ast::emit_nonatomic_normal_message("Sort", args);
      return Some(Ok(unevaluated("Sort", args)));
    }
    "Sort" if args.len() == 1 => {
      return Some(list_helpers_ast::sort_ast(&args[0]));
    }
    "Sort" if args.len() == 2 => {
      // Sort[atom, p] is invalid: emit ::normal and stay unevaluated.
      if list_helpers_ast::is_atomic_arg(&args[0]) {
        list_helpers_ast::emit_nonatomic_normal_message("Sort", args);
        return Some(Ok(unevaluated("Sort", args)));
      }
      // Sort[assoc, p] - sort the association entries by their values using p,
      // mirroring Sort[assoc] (which orders by value). Keys ride along.
      if let Expr::Association(entries) = &args[0] {
        let comparator = args[1].clone();
        let mut take_left = |a: &(Expr, Expr), b: &(Expr, Expr)| {
          crate::functions::list_helpers_ast::comparator_keeps_order(
            &comparator,
            &a.1,
            &b.1,
          )
        };
        let sorted = match crate::functions::list_helpers_ast::wl_ordering_sort(
          entries,
          &mut take_left,
        ) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
        return Some(Ok(Expr::Association(sorted)));
      }
      // Sort[list, p] - sort using comparator p
      // p[a, b] returns True if a should come before b
      let (items, head_name) = match &args[0] {
        Expr::List(items) => (Some(items.clone()), None),
        Expr::FunctionCall { name, args } => {
          (Some(args.clone()), Some(name.clone()))
        }
        _ => (None, None),
      };
      if let Some(sorted) = items {
        let wrap = |items: Vec<Expr>| -> Expr {
          match &head_name {
            None => Expr::List(items.into()),
            Some(name) => Expr::FunctionCall {
              name: name.clone(),
              args: items.into(),
            },
          }
        };
        // Apply the comparator p[a, b] via the normal function-application
        // machinery (so Less/Greater, pure Functions like `#1 > #2 &`,
        // NamedFunctions and curried calls all work), through the merge order
        // wolframscript uses: the pair stays as it is unless p[a, b] is a
        // definite False. A symbolic non-Boolean result (`c < a`) leaves the
        // order alone — hence Sort[{c, a, b}, Less] is {c, a, b}, not the
        // canonical {a, b, c} — while a definite False swaps it.
        let comparator = args[1].clone();
        let mut take_left = |a: &Expr, b: &Expr| {
          crate::functions::list_helpers_ast::comparator_keeps_order(
            &comparator,
            a,
            b,
          )
        };
        let ordered = match crate::functions::list_helpers_ast::wl_ordering_sort(
          &sorted,
          &mut take_left,
        ) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
        return Some(Ok(wrap(ordered)));
      }
    }
    "ReverseSort" if args.len() == 1 || args.len() == 2 => {
      if let Some(call) = sort_atom_normal("ReverseSort", args) {
        return Some(Ok(call));
      }
      // An ordering function sorts by the opposite of its verdict.
      if let [subject, p] = args {
        let mut keeps = |a: &Expr, b: &Expr| {
          crate::functions::list_helpers_ast::apply_func_to_two_args(p, a, b)
            .map(|verdict| {
              !matches!(&verdict, Expr::Identifier(s) if s == "True")
                && !matches!(&verdict, Expr::Integer(1))
            })
        };
        let sorted = match subject {
          Expr::Association(pairs) => {
            crate::functions::list_helpers_ast::wl_ordering_sort(
              pairs,
              &mut |a: &(Expr, Expr), b: &(Expr, Expr)| keeps(&a.1, &b.1),
            )
            .map(Expr::Association)
          }
          Expr::List(items) => {
            crate::functions::list_helpers_ast::wl_ordering_sort(
              items, &mut keeps,
            )
            .map(|items| Expr::List(items.into()))
          }
          Expr::FunctionCall { name, args: items } => {
            crate::functions::list_helpers_ast::wl_ordering_sort(
              items, &mut keeps,
            )
            .and_then(|items| evaluate_expr_to_expr(&call(name, items)))
          }
          _ => Ok(unevaluated("ReverseSort", args)),
        };
        return Some(sorted);
      }
      // ReverseSort[list] sorts then reverses
      // (The arguments are evaluated already; evaluating them again would
      // repeat their messages.)
      // (Equal values of an association keep their order.)
      let turned = match args {
        [Expr::Association(pairs)] => {
          Some([Expr::Association(pairs.iter().rev().cloned().collect())])
        }
        _ => None,
      };
      let args = turned.as_ref().map_or(args, |t| &t[..]);
      let mut sorted =
        match crate::evaluator::evaluate_function_call_ast("Sort", args) {
          Ok(v) => v,
          Err(e) => return Some(Err(e)),
        };
      if let Expr::List(ref mut items) = sorted {
        items.reverse();
        return Some(Ok(Expr::List(std::mem::take(items))));
      }
      // On an association, Sort orders the pairs ascending by value; reverse
      // them so ReverseSort is descending by value.
      if let Expr::Association(ref mut pairs) = sorted {
        pairs.reverse();
        return Some(Ok(Expr::Association(std::mem::take(pairs))));
      }
      // Any other head is sorted and reversed alike: f[b, a] stays.
      if let Expr::FunctionCall { name, args: items } = &sorted
        && name != "Sort"
      {
        let mut items = items.to_vec();
        items.reverse();
        return Some(evaluate_expr_to_expr(&Expr::FunctionCall {
          name: name.clone(),
          args: items.into(),
        }));
      }
      return Some(Ok(sorted));
    }
    "List" => {
      // List[a, b, c] is equivalent to {a, b, c}
      return Some(Ok(Expr::List(args.to_vec().into())));
    }
    "Range" => {
      return Some(list_helpers_ast::range_ast(args));
    }
    // PowerRange[max] is PowerRange[1, max]: the powers of 10 up to max.
    "PowerRange" if args.len() == 1 => {
      return Some(list_helpers_ast::power_range_ast(
        &[Expr::Integer(1), args[0].clone()],
        args,
      ));
    }
    // PowerRange[a, b, r] with symbolic values: a, a r, a r^2, … up to the
    // power that equals b exactly (PowerRange[a, a^10, a] is {a, …, a^10}).
    "PowerRange"
      if args.len() == 3
        && !crate::functions::calculus_ast::is_infinity(&args[2])
        && args
          .iter()
          .any(|a| !crate::functions::predicate_ast::is_numeric_q(a)) =>
    {
      let target = expr_to_string(&args[1]);
      let mut terms = Vec::new();
      for k in 0..=1000i128 {
        let term = match crate::evaluator::evaluate_expr_to_expr(&call(
          "Times",
          vec![
            args[0].clone(),
            call("Power", vec![args[2].clone(), Expr::Integer(k)]),
          ],
        )) {
          Ok(t) => t,
          Err(e) => return Some(Err(e)),
        };
        let done = expr_to_string(&term) == target;
        terms.push(term);
        if done {
          return Some(Ok(Expr::List(terms.into())));
        }
      }
      return Some(list_helpers_ast::power_range_ast(args, args));
    }
    "PowerRange" if args.len() == 2 || args.len() == 3 => {
      return Some(list_helpers_ast::power_range_ast(args, args));
    }
    "Accumulate" if args.len() == 1 => {
      return Some(
        list_helpers_ast::accumulate_ast(&args[0])
          .and_then(|r| evaluate_rebuilt(&args[0], r)),
      );
    }
    "AnglePath" => {
      return Some(list_helpers_ast::angle_path_ast(args));
    }
    "AnglePath3D" if args.len() == 1 || args.len() == 2 => {
      return Some(list_helpers_ast::angle_path_3d_ast(args));
    }
    "FindPeaks" if (1..=5).contains(&args.len()) => {
      return Some(list_helpers_ast::find_peaks_ast(args));
    }
    "Differences" | "Ratios" if (1..=3).contains(&args.len()) => {
      let op = if name == "Ratios" {
        list_helpers_ast::Successive::Ratios
      } else {
        list_helpers_ast::Successive::Differences
      };
      return Some(successive_call(op, args));
    }
    "Scan" if args.len() == 2 => {
      return Some(list_helpers_ast::scan_ast(&args[0], &args[1]));
    }
    // Scan[f, expr, Heads -> h] and Scan[f, expr, levelspec, Heads -> h]
    // visit the parts Level[expr, levelspec, Heads -> h] lists.
    "Scan"
      if (args.len() == 3 || args.len() == 4)
        && matches!(
          crate::functions::expr_form::rule_parts(&args[args.len() - 1]),
          Some((Expr::Identifier(lhs), _, _)) if lhs == "Heads"
        ) =>
    {
      let levelspec = if args.len() == 4 {
        args[2].clone()
      } else {
        Expr::List(vec![Expr::Integer(1)].into())
      };
      let level_call = Expr::FunctionCall {
        name: "Level".to_string(),
        args: vec![args[1].clone(), levelspec, args[args.len() - 1].clone()]
          .into(),
      };
      return Some(match evaluate_expr_to_expr(&level_call) {
        Ok(Expr::List(ref items)) => {
          for item in items {
            if let Err(e) = list_helpers_ast::apply_func_ast(&args[0], item) {
              return Some(Err(e));
            }
          }
          Ok(Expr::Identifier("Null".to_string()))
        }
        Ok(_) => Ok(unevaluated("Scan", args)),
        Err(e) => Err(e),
      });
    }
    "Scan" if args.len() == 3 => {
      return Some(list_helpers_ast::scan_levelspec_ast(
        &args[0], &args[1], &args[2],
      ));
    }
    "SequenceFold" if args.len() == 3 || args.len() == 4 => {
      return Some(list_helpers_ast::sequence_fold_ast(args));
    }
    "SequenceFoldList" if args.len() == 3 || args.len() == 4 => {
      return Some(list_helpers_ast::sequence_fold_list_ast(args));
    }
    "FoldList" if args.len() == 2 || args.len() == 3 => {
      if args.len() == 3 {
        return Some(list_helpers_ast::fold_list_ast(
          &args[0], &args[1], &args[2],
        ));
      }
      // FoldList[f, {a, b, c, ...}] = FoldList[f, a, {b, c, ...}]
      // Also handles FoldList[f, g[a, b, c, ...]] with arbitrary heads.
      let (items, head): (&[Expr], Option<&str>) = match &args[1] {
        Expr::List(items) => (items.as_slice(), None),
        Expr::FunctionCall { name, args: fargs } => {
          (fargs.as_slice(), Some(name.as_str()))
        }
        _ => {
          return Some(Ok(unevaluated("FoldList", args)));
        }
      };
      if items.is_empty() {
        return Some(Ok(match head {
          Some(h) => call0(h),
          None => Expr::List(vec![].into()),
        }));
      }
      let init = items[0].clone();
      let rest = match head {
        Some(h) => unevaluated(h, &items[1..]),
        None => Expr::List(items[1..].to_vec().into()),
      };
      return Some(list_helpers_ast::fold_list_ast(&args[0], &init, &rest));
    }
    "FixedPointList" if args.len() >= 2 => {
      let (pos, same_test) = split_same_test_option(args);
      if pos.len() > 3 {
        return Some(Ok(argument_count_refused(name, args)));
      }
      let max_iter = if pos.len() == 3 {
        // The iteration bound must be a non-negative integer; anything else
        // (e.g. All) is rejected with intnm rather than silently ignored,
        // which would otherwise iterate without bound. Infinity is the
        // default.
        match expr_to_i128(&pos[2]) {
          _ if is_infinity_symbol(&pos[2]) => None,
          Some(n) if n >= 0 => Some(n),
          _ => {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "FixedPointList::intnm: Non-negative machine-sized integer expected at position 3 in ",
              &unevaluated("FixedPointList", args),
              ".",
            ));
            return Some(Ok(unevaluated("FixedPointList", args)));
          }
        }
      } else {
        None
      };
      return Some(list_helpers_ast::fixed_point_list_ast(
        &pos[0],
        &pos[1],
        max_iter,
        same_test.as_ref(),
      ));
    }
    "Transpose"
      if (args.len() == 1 || args.len() == 2)
        && matches!(&args[0], Expr::Association(_)) =>
    {
      return Some(Ok(list_helpers_ast::transpose_association(args)));
    }
    "Transpose" if args.len() == 1 => {
      return Some(match list_helpers_ast::transpose_ast(&args[0]) {
        // A ragged list, or one whose "rows" are not all lists, cannot be
        // transposed: emit Transpose::nmtx and stay unevaluated rather than
        // aborting with a hard error (matching wolframscript).
        Err(InterpreterError::EvaluationError(msg))
          if msg.contains("same length")
            || msg.contains("argument must be a matrix") =>
        {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Transpose::nmtx: The first two levels of ",
            &args[0],
            " cannot be transposed.",
          ));
          Ok(unevaluated("Transpose", args))
        }
        other => other,
      });
    }
    "Transpose" | "ConjugateTranspose" if args.len() == 2 => {
      if name == "Transpose"
        && let Expr::List(perm) = &args[1]
      {
        return Some(list_helpers_ast::transpose_perm_ast(&args[0], perm));
      }
      // An integer k rotates the d levels by (d - k) mod d: for a matrix,
      // odd k transposes and even k leaves it (wolframscript-verified).
      if name == "Transpose"
        && let Expr::Integer(k) = &args[1]
      {
        let d = crate::functions::list_helpers_ast::tensor_dims(&args[0]).len()
          as i128;
        if d == 0 {
          return Some(Ok(unevaluated(name, args)));
        }
        let r = (d - k).rem_euclid(d);
        let perm: Vec<Expr> = (0..d)
          .map(|j| Expr::Integer((j - r).rem_euclid(d) + 1))
          .collect();
        return Some(list_helpers_ast::transpose_perm_ast(&args[0], &perm));
      }
      // `m <-> n` swaps two levels.
      if name == "Transpose"
        && let Expr::FunctionCall {
          name: h,
          args: ends,
        } = &args[1]
        && h == "TwoWayRule"
        && ends.len() == 2
      {
        let spec_text = || {
          crate::syntax::format_expr(&args[1], crate::syntax::ExprForm::Output)
        };
        let mut levels = [0usize; 2];
        for (slot, e) in levels.iter_mut().zip(ends.iter()) {
          match e {
            Expr::Integer(n) if *n >= 1 => *slot = *n as usize,
            _ => {
              crate::emit_message(&crate::syntax::format_message_pieces(&[
                crate::syntax::MessagePiece::Text(
                  "Transpose::perm1: Entry ".to_string(),
                ),
                crate::syntax::MessagePiece::Expr(e),
                crate::syntax::MessagePiece::Text(format!(
                  " in permutation {} is not a positive machine integer.",
                  spec_text()
                )),
              ]));
              return Some(Ok(unevaluated(name, args)));
            }
          }
        }
        let dims = crate::functions::list_helpers_ast::tensor_dims(&args[0]);
        let d = levels[0].max(levels[1]);
        if d > dims.len() {
          let dims_expr = Expr::List(
            dims
              .iter()
              .map(|&n| Expr::Integer(n as i128))
              .collect::<Vec<_>>()
              .into(),
          );
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(format!(
              "Transpose::tperm2: Permutation implied by {} is longer than the dimensions ",
              spec_text()
            )),
            crate::syntax::MessagePiece::Expr(&dims_expr),
            crate::syntax::MessagePiece::Text(
              " of the expression.".to_string(),
            ),
          ]));
          return Some(Ok(unevaluated(name, args)));
        }
        let perm: Vec<Expr> = (1..=d)
          .map(|j| {
            let to = if j == levels[0] {
              levels[1]
            } else if j == levels[1] {
              levels[0]
            } else {
              j
            };
            Expr::Integer(to as i128)
          })
          .collect();
        return Some(list_helpers_ast::transpose_perm_ast(&args[0], &perm));
      }
      // Anything but a permutation, a level or `m <-> n` is no
      // permutation specification, whatever the first argument.
      if !matches!(&args[1], Expr::List(_) | Expr::Integer(_))
        && !matches!(&args[1], Expr::FunctionCall { name: h, .. } if h == "TwoWayRule")
      {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(format!(
            "{name}::permspec: Invalid permutation specification found at \
             position 2 in "
          )),
          crate::syntax::MessagePiece::Expr(&unevaluated(name, args)),
          crate::syntax::MessagePiece::Text(".".to_string()),
        ]));
        return Some(Ok(unevaluated(name, args)));
      }
    }
    // A symmetry generator `{perm, c}` transposes and scales by `c`; a
    // permutation in `Cycles` form is read as the list it stands for.
    "TensorTranspose"
      if args.len() == 2
        && matches!(&args[1], Expr::List(g)
          if g.len() == 2
            && matches!(&g[0], Expr::List(_) | Expr::FunctionCall { .. })
            && !crate::functions::predicate_ast::is_numeric_q(&g[0])
            && !matches!(&g[1], Expr::List(_))) =>
    {
      let Expr::List(g) = &args[1] else {
        unreachable!()
      };
      let transposed = match crate::evaluator::evaluate_function_call_ast(
        "TensorTranspose",
        &[args[0].clone(), g[0].clone()],
      ) {
        Ok(t) => t,
        Err(e) => return Some(Err(e)),
      };
      if matches!(&transposed, Expr::FunctionCall { name, .. } if name == "TensorTranspose")
      {
        return Some(Ok(unevaluated("TensorTranspose", args)));
      }
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Times",
        &[g[1].clone(), transposed],
      ));
    }
    "TensorTranspose"
      if args.len() == 2
        && matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Cycles") =>
    {
      let rank_of = || {
        crate::evaluator::evaluate_function_call_ast(
          "TensorRank",
          std::slice::from_ref(&args[0]),
        )
      };
      let rank = match crate::quietly(rank_of) {
        Ok(Expr::Integer(rank)) => rank,
        // (Rows of different lengths are elements.)
        _ if matches!(&args[0], Expr::List(_)) => {
          crate::emit_message(
            "TensorTranspose::rect: Nonrectangular array encountered.",
          );
          1
        }
        _ => return Some(Ok(unevaluated("TensorTranspose", args))),
      };
      let Expr::FunctionCall { args: cycles, .. } = &args[1] else {
        unreachable!()
      };
      if let Some(Expr::List(cycles)) = cycles.first()
        && cycles.iter().any(|cycle| {
          matches!(cycle, Expr::List(slots)
            if slots.iter().any(|s| matches!(s, Expr::Integer(k) if *k > rank)))
        })
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "TensorTranspose::ttrank: Permutation {{}} moves slots beyond \
             tensor rank {rank}."
          ),
          &[&args[1]],
        ));
        return Some(Ok(unevaluated("TensorTranspose", args)));
      }
      return Some(
        match crate::evaluator::evaluate_function_call_ast(
          "PermutationList",
          &[args[1].clone(), Expr::Integer(rank)],
        ) {
          Ok(perm @ Expr::List(_)) => {
            crate::evaluator::evaluate_function_call_ast(
              "TensorTranspose",
              &[args[0].clone(), perm],
            )
          }
          _ => Ok(unevaluated("TensorTranspose", args)),
        },
      );
    }
    // A symbolic tensor keeps the transposition, written out with the
    // default {2, 1}; the identity permutation leaves it alone.
    "TensorTranspose"
      if (args.len() == 1
        || (args.len() == 2
          && matches!(&args[1], Expr::List(p)
            if p.iter().all(|i| matches!(i, Expr::Integer(_))))))
        && matches!(
          &args[0],
          Expr::Identifier(_) | Expr::FunctionCall { .. }
        )
        && !crate::functions::predicate_ast::is_numeric_q(&args[0])
        && !matches!(&args[0], Expr::FunctionCall { name, .. }
          if matches!(name.as_str(), "SparseArray" | "StructuredArray"
            | "SymmetrizedArray" | "NumericArray")) =>
    {
      let perm = args.get(1).cloned().unwrap_or_else(|| {
        Expr::List(vec![Expr::Integer(2), Expr::Integer(1)].into())
      });
      let identity = matches!(&perm, Expr::List(p)
        if p.iter().enumerate().all(|(i, e)| matches!(e, Expr::Integer(k) if *k == i as i128 + 1)));
      return Some(Ok(if identity {
        args[0].clone()
      } else {
        unevaluated("TensorTranspose", &[args[0].clone(), perm])
      }));
    }
    "TensorTranspose" if args.len() == 1 || args.len() == 2 => {
      use list_helpers_ast::TensorTransposeResult;
      let perm: Option<Vec<Expr>> = if args.len() == 2 {
        if let Expr::List(perm) = &args[1] {
          Some(perm.to_vec())
        } else if matches!(&args[1], Expr::FunctionCall { name, .. }
          if name == "Cycles")
          && let Ok(Expr::List(perm)) = &crate::quietly(|| {
            evaluate_function_call_ast(
              "PermutationList",
              std::slice::from_ref(&args[1]),
            )
          })
        {
          Some(perm.to_vec())
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "TensorTranspose::symmperm: Invalid permutation or symmetry generator ",
            &args[1],
            ".",
          ));
          return Some(Ok(unevaluated("TensorTranspose", args)));
        }
      } else {
        None
      };
      let result =
        list_helpers_ast::tensor_transpose_ast(&args[0], perm.as_deref());
      if crate::functions::calculus_ast::is_ragged(&args[0]) {
        crate::emit_message(
          "TensorTranspose::rect: Nonrectangular array encountered.",
        );
      }
      return Some(Ok(match result {
        TensorTransposeResult::Ok(e) => e,
        TensorTransposeResult::RankError { rank } => {
          let perm_str = match perm {
            Some(_) => expr_to_string(&args[1]),
            None => "{2, 1}".to_string(),
          };
          crate::emit_message(&format!(
            "TensorTranspose::ttrank: Permutation {perm_str} moves slots beyond tensor rank {rank}."
          ));
          unevaluated("TensorTranspose", args)
        }
        TensorTransposeResult::SymmPerm => {
          crate::emit_message(&crate::syntax::format_message_slots(
            "TensorTranspose::symmperm: Invalid permutation or symmetry \
             generator {}.",
            &[&Expr::List(perm.unwrap_or_default().into())],
          ));
          unevaluated("TensorTranspose", args)
        }
      }));
    }
    "Diagonal" if args.len() == 1 || args.len() == 2 => {
      let offset = if args.len() == 2 {
        if let Expr::Integer(n) = &args[1] {
          *n as i64
        } else {
          crate::emit_message(&crate::syntax::format_message_slots(
            "Diagonal::intm: Machine-sized integer expected at position 2 \
             in {}.",
            &[&unevaluated("Diagonal", args)],
          ));
          return Some(Ok(unevaluated("Diagonal", args)));
        }
      } else {
        0
      };
      if let Expr::List(rows) = &args[0] {
        let mut result = Vec::new();
        // It ends at the first row that does not reach it.
        for (i, row) in rows.iter().enumerate() {
          let Ok(j) = usize::try_from(i as i64 + offset) else {
            continue;
          };
          match row {
            Expr::List(cols) if j < cols.len() => {
              result.push(cols[j].clone());
            }
            _ => break,
          }
        }
        return Some(Ok(Expr::List(result.into())));
      }
    }
    "Riffle" if args.len() == 2 || args.len() == 3 => {
      // A SparseArray first argument is riffled by its dense elements; the
      // result is a plain List (wolframscript does not keep it sparse).
      if list_helpers_ast::is_sparse_array_object(&args[0]) {
        let normal = match crate::evaluator::evaluate_function_call_ast(
          "Normal",
          &[args[0].clone()],
        ) {
          Ok(n) => n,
          Err(e) => return Some(Err(e)),
        };
        let mut new_args = args.to_vec();
        new_args[0] = normal;
        return Some(list_helpers_ast::riffle_unified_ast(&new_args));
      }
      return Some(list_helpers_ast::riffle_unified_ast(args));
    }
    "RotateLeft" | "RotateRight" if args.len() == 1 || args.len() == 2 => {
      return Some(
        list_helpers_ast::rotate_unified_ast(name, args)
          .and_then(|r| evaluate_rebuilt(&args[0], r)),
      );
    }
    "PadLeft" | "PadRight" if !args.is_empty() && args.len() <= 4 => {
      return Some(list_helpers_ast::pad_ast(name, args));
    }
    "Join" => {
      // SparseArray arguments join by their dense elements. Densify any sparse
      // argument, join, then re-wrap as a SparseArray only when every argument
      // was a SparseArray (a mixed join yields a plain List in wolframscript).
      let is_sparse = list_helpers_ast::is_sparse_array_object;
      let is_level_spec =
        args.len() >= 2 && matches!(&args[args.len() - 1], Expr::Integer(_));
      let arrays = if is_level_spec {
        &args[..args.len() - 1]
      } else {
        args
      };
      // A failed SparseArray construction is no array: with one present the
      // heads cannot match, and plain Join reports that on the original
      // arguments (Join::heads names SparseArray against SparseArray).
      let failed_sparse = |a: &Expr| {
        matches!(a, Expr::FunctionCall { name, .. } if name == "SparseArray")
          && !is_sparse(a)
      };
      if arrays.iter().any(is_sparse) && !arrays.iter().any(failed_sparse) {
        let all_sparse = arrays.iter().all(is_sparse);
        let mut dense = Vec::with_capacity(args.len());
        for a in args {
          if is_sparse(a) {
            match crate::evaluator::evaluate_function_call_ast(
              "Normal",
              std::slice::from_ref(a),
            ) {
              Ok(n) => dense.push(n),
              Err(e) => return Some(Err(e)),
            }
          } else {
            dense.push(a.clone());
          }
        }
        let joined = match dispatch_list_operations("Join", &dense) {
          Some(Ok(r)) => r,
          other => return other,
        };
        if all_sparse && matches!(&joined, Expr::List(_)) {
          return Some(crate::evaluator::evaluate_function_call_ast(
            "SparseArray",
            &[joined],
          ));
        }
        return Some(Ok(joined));
      }
      // Join[expr, n] — a single expression with a trailing positive-integer
      // level. Joining one expression yields that expression unchanged for any
      // valid level (no depth requirement), provided it is nonatomic. An atomic
      // first argument or a non-positive level leaves the call unevaluated.
      // (wolframscript: Join[{1,2}, 3] -> {1, 2}, Join[5, 2] -> Join[5, 2].)
      if args.len() == 2
        && let Expr::Integer(n) = &args[1]
      {
        if *n >= 1
          && matches!(&args[0], Expr::List(_) | Expr::FunctionCall { .. })
        {
          return Some(Ok(args[0].clone()));
        }
        return Some(Ok(unevaluated("Join", args)));
      }
      // Check if last argument is an integer level spec
      if args.len() >= 3
        && let Expr::Integer(n) = &args[args.len() - 1]
      {
        let Some(level) = usize::try_from(*n).ok().filter(|n| *n > 0) else {
          return Some(Ok(unevaluated("Join", args)));
        };
        let lists = &args[..args.len() - 1];
        return Some(list_helpers_ast::join_at_level_ast(lists, level));
      }
      return Some(list_helpers_ast::join_ast(args));
    }
    "Append" if args.len() == 2 => {
      return Some(list_helpers_ast::append_ast(&args[0], &args[1]));
    }
    "Prepend" if args.len() == 2 => {
      return Some(list_helpers_ast::prepend_ast(&args[0], &args[1]));
    }
    "DeleteDuplicatesBy" if args.len() == 2 => {
      return Some(list_helpers_ast::delete_duplicates_by_ast(
        &args[0], &args[1],
      ));
    }
    // WeightedData[data, weights] canonicalizes to the internal form
    // WeightedData[Automatic, {data, weights}] (matching wolframscript).
    "WeightedData" if args.len() == 2 => {
      // Already canonical: leave as-is.
      if weighted_data_parts(&unevaluated("WeightedData", args)).is_some() {
        return None;
      }
      if let (Expr::List(d), Expr::List(w)) = (&args[0], &args[1])
        && (d.len() != w.len()
          || w.iter().any(|w| {
            crate::functions::math_ast::try_eval_to_f64(w)
              .is_some_and(|w| w < 0.0)
          }))
      {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "WeightedData::wtmsg: The argument ",
          &args[1],
          " is not a valid weight specification.",
        ));
        return None;
      }
      if let (Expr::List(d), Expr::List(w)) = (&args[0], &args[1])
        && d.len() == w.len()
        && !d.is_empty()
      {
        let vals = vec![args[0].clone(), args[1].clone()];
        let data = vec![id_expr("Automatic"), Expr::List(vals.into())];
        return Some(Ok(call("WeightedData", data)));
      }
      return None;
    }
    // Mean/Variance/StandardDeviation/Median of a WeightedData object.
    "Mean" | "Variance" | "StandardDeviation" | "Median"
      if args.len() == 1 && weighted_data_parts(&args[0]).is_some() =>
    {
      let (data, weights) = weighted_data_parts(&args[0]).unwrap();
      return Some(weighted_data_stat(name, &data, &weights));
    }
    "Median"
      if matches!(args, [Expr::List(rows)]
        if crate::functions::math_ast::holds_only_empty_rows(rows)) =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    "Median" if args.len() == 1 => {
      // Median of an empirical DataDistribution is its 1/2 quantile
      if let Expr::FunctionCall { name: dn, args: da } = &args[0]
        && dn == "DataDistribution"
        && let Some(result) =
          crate::functions::quantile_distribution_closed_form(
            dn,
            da,
            &crate::functions::math_ast::make_rational(1, 2),
          )
      {
        return Some(Ok(result));
      }
      if let Expr::FunctionCall {
        name,
        args: parameters,
      } = &args[0]
        && match name.as_str() {
          "StudentTDistribution" | "WeibullDistribution" => {
            parameters.len() == 3
          }
          "FRatioDistribution"
          | "TriangularDistribution"
          | "MaxwellDistribution"
          | "LevyDistribution"
          | "KumaraswamyDistribution" => parameters.iter().any(|p| match p {
            Expr::List(range) => !range
              .iter()
              .all(crate::functions::predicate_ast::is_numeric_q),
            _ => !crate::functions::predicate_ast::is_numeric_q(p),
          }),
          _ => false,
        }
      {
        return Some(crate::evaluator::evaluate_function_call_ast(
          "Quantile",
          &[
            args[0].clone(),
            crate::functions::math_ast::make_rational(1, 2),
          ],
        ));
      }
      return Some(list_helpers_ast::median_ast(&args[0]));
    }
    "Count" if args.len() >= 2 && args.len() <= 4 => {
      return Some(list_helpers_ast::count_unified_ast(args));
    }
    "LongestOrderedSequence" if args.len() == 1 || args.len() == 2 => {
      return Some(longest_ordered_sequence(args));
    }
    // ArrayFilter[f, array, r]: apply f to every radius-r block of a list or
    // matrix (edges replicated). Non-integer radius / template forms are left
    // unevaluated.
    "ArrayFilter"
      if args.len() == 3
        && !matches!(&args[1], Expr::List(_))
        && list_helpers_ast::densify_sparse_array(&args[1]).is_none() =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ArrayFilter::array: ",
        &args[1],
        " must be a valid array.",
      ));
      return Some(Ok(unevaluated("ArrayFilter", args)));
    }
    "ArrayFilter" if args.len() == 3 => {
      let radii: Option<Vec<usize>> = match &args[2] {
        Expr::List(items) => items.to_vec(),
        one => vec![one.clone()],
      }
      .iter()
      .map(|r| expr_to_i128(r).and_then(|r| usize::try_from(r).ok()))
      .collect();
      let single = !matches!(&args[2], Expr::List(_));
      let short = matches!((&radii, &args[1]), (Some(r), Expr::List(rows))
        if r.len() == 1
          && !single
          && rows.iter().any(|row| matches!(row, Expr::List(_))));
      if !short
        && let Some(radii) = &radii
        && let Some(result) = array_filter(&args[0], &args[1], radii)
      {
        return Some(result);
      }
      if (radii.is_none() && single) || short {
        crate::emit_message(&crate::syntax::format_message_slots(
          "ArrayFilter::bdr: Invalid block size or template specification {}.",
          &[&args[2]],
        ));
      }
      return Some(Ok(unevaluated("ArrayFilter", args)));
    }
    // MaxDetect[list] / MinDetect[list]: regional-extrema mask of a numeric
    // list. The 2-argument h-maxima form is left for the morphology code.
    "MaxDetect" | "MinDetect"
      if args.len() == 2 && matches!(&args[0], Expr::List(_)) =>
    {
      // (Extrema of no height are all of them.)
      if !matches!(crate::functions::math_ast::try_eval_to_f64(&args[1]),
        Some(h) if h < 0.0)
        && let Some(h) = crate::functions::math_ast::try_eval_to_f64(&args[1])
        && h > 0.0
        && let Expr::List(items) = &args[0]
      {
        let find_max = name == "MaxDetect";
        if let Some(mat) = parse_numeric_matrix(items) {
          let flat = suppress_extrema(&mat, h, find_max);
          return Some(Ok(regional_extrema_2d(&flat, find_max)));
        }
        if let Some(values) =
          items.iter().map(expr_to_f64).collect::<Option<Vec<f64>>>()
        {
          let flat = suppress_extrema(&[values], h, find_max);
          return Some(Ok(Expr::List(
            regional_extrema(&flat[0], find_max).into(),
          )));
        }
        return Some(Ok(unevaluated(name, args)));
      }
      if matches!(crate::functions::math_ast::try_eval_to_f64(&args[1]),
        Some(h) if h == 0.0)
      {
        return dispatch_list_operations(name, &args[..1]);
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::invh: The height specification "),
        &args[1],
        " must be positive.",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    "MaxDetect" | "MinDetect" if args.len() == 1 => {
      if let Expr::List(items) = &args[0]
        && !items.is_empty()
      {
        // A rectangular numeric matrix uses 2-D (8-connected) detection.
        if let Some(mat) = parse_numeric_matrix(items) {
          return Some(Ok(regional_extrema_2d(&mat, name == "MaxDetect")));
        }
        // Otherwise a flat numeric list.
        if let Some(values) =
          items.iter().map(expr_to_f64).collect::<Option<Vec<f64>>>()
        {
          let mask = regional_extrema(&values, name == "MaxDetect");
          return Some(Ok(Expr::List(mask.into())));
        }
      }
      // Empty list, non-list, or non-numeric entries: leave unevaluated.
      if crate::functions::calculus_ast::is_ragged(&args[0]) {
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!(
            "{name}::arg1: The first argument {{}} should be a rectangular \
             array, image or video."
          ),
          &args.iter().collect::<Vec<_>>(),
        ));
      }
      return Some(Ok(unevaluated(name, args)));
    }
    // The third argument is the kind of array to make.
    "ConstantArray"
      if args.len() == 3
        && crate::functions::predicate_ast::is_numeric_q(&args[2]) =>
    {
      let is_size = |e: &Expr| matches!(e, Expr::Integer(n) if *n >= 0);
      let sizes = match &args[1] {
        Expr::List(sizes) => sizes.to_vec(),
        one => vec![one.clone()],
      };
      crate::emit_message(&if sizes.iter().all(is_size) {
        crate::syntax::format_message_slots(
          "ConstantArray::targ: Argument {} at position 3 should be a list \
           or sparse array.",
          &[&args[2]],
        )
      } else {
        crate::syntax::format_message_slots(
          "ConstantArray::ilsmn: Single or list of non-negative \
           machine-sized integers expected at position 2 of {}.",
          &[&unevaluated("ConstantArray", args)],
        )
      });
      return Some(Ok(unevaluated("ConstantArray", args)));
    }
    "ConstantArray" if args.len() == 2 => {
      return Some(list_helpers_ast::constant_array_ast(&args[0], &args[1]));
    }
    "NestWhile" if (3..=6).contains(&args.len()) => {
      // NestWhile[f, x, test]              — plain (m = 1)
      // NestWhile[f, x, test, m]           — m = number of recent values to
      //                                        pass to test (positive integer
      //                                        or `All`)
      // NestWhile[f, x, test, m, max]      — max is the maximum iteration cap
      // NestWhile[f, x, test, m, max, n]   — n extra iterations (or -|n|
      //                                        steps back) once test fails
      let m = if args.len() >= 4 {
        parse_nest_while_m(&args[3])?
      } else {
        list_helpers_ast::NestWhileM::Last(1)
      };
      let max_iter = if args.len() >= 5 {
        expr_to_i128(&args[4])
      } else {
        None
      };
      let extra_n = if args.len() == 6 {
        expr_to_i128(&args[5])?
      } else {
        0
      };
      return Some(list_helpers_ast::nest_while_ast(
        &args[0], &args[1], &args[2], m, max_iter, extra_n,
      ));
    }
    "NestWhileList" if (3..=6).contains(&args.len()) => {
      let m = if args.len() >= 4 {
        parse_nest_while_m(&args[3])?
      } else {
        list_helpers_ast::NestWhileM::Last(1)
      };
      let max_iter = if args.len() >= 5 {
        expr_to_i128(&args[4])
      } else {
        None
      };
      let extra_n = if args.len() == 6 {
        expr_to_i128(&args[5])?
      } else {
        0
      };
      return Some(list_helpers_ast::nest_while_list_ast(
        &args[0], &args[1], &args[2], m, max_iter, extra_n,
      ));
    }
    // An atom has nothing to thread over, and a head that is no symbol
    // matches no argument: the expression stays as it is.
    "Thread"
      if (2..=3).contains(&args.len())
        && (!matches!(
          &args[0],
          Expr::FunctionCall { .. }
            | Expr::List(_)
            | Expr::BinaryOp { .. }
            | Expr::UnaryOp { .. }
            | Expr::Comparison { .. }
            | Expr::CurriedCall { .. }
            | Expr::Rule { .. }
            | Expr::RuleDelayed { .. }
        ) || (args.len() == 2
          && !matches!(&args[1], Expr::Identifier(_)))) =>
    {
      return Some(Ok(args[0].clone()));
    }
    "Thread" if args.len() == 1 => {
      return Some(match list_helpers_ast::thread_ast(&args[0], None) {
        Err(InterpreterError::EvaluationError(msg))
          if msg.contains("same length") =>
        {
          crate::functions::list_helpers_ast::emit_thread_tdlen(&args[0]);
          Ok(args[0].clone())
        }
        other => other,
      });
    }
    "Thread" if args.len() == 2 => {
      let head = if let Expr::Identifier(head) = &args[1] {
        Some(head.as_str())
      } else {
        None
      };
      return Some(match list_helpers_ast::thread_ast(&args[0], head) {
        Err(InterpreterError::EvaluationError(msg))
          if msg.contains("same length") =>
        {
          crate::functions::list_helpers_ast::emit_thread_tdlen(&args[0]);
          Ok(args[0].clone())
        }
        other => other,
      });
    }
    // Thread[expr, h, n] / Thread[expr, h, {m, n}] — thread only over the
    // given argument positions (n means positions 1 through n), holding the
    // rest constant.
    "Thread" if args.len() == 3 => {
      let unevaluated = || Ok(unevaluated("Thread", args));
      let head = if let Expr::Identifier(h) = &args[1] {
        Some(h.as_str())
      } else {
        None
      };
      // The number of argument positions the spec refers to.
      let arg_count = match &args[0] {
        Expr::FunctionCall { args: fargs, .. } => fargs.len() as i128,
        Expr::List(items) => items.len() as i128,
        _ => 0,
      };
      // Parse the standard sequence spec (n, -n, {n}, {m, n}, {m, n, s},
      // All, None) into 1-based (lo, hi, step); negative entries count
      // from the end.
      let int = |e: &Expr| match e {
        Expr::Integer(v) => Some(*v),
        _ => None,
      };
      let spec: Option<(i128, i128, i128)> = match &args[2] {
        Expr::Identifier(s) if s == "All" => Some((1, arg_count, 1)),
        Expr::Identifier(s) if s == "None" => Some((1, 0, 1)),
        Expr::Integer(n) if *n >= 0 => Some((1, *n, 1)),
        Expr::Integer(n) => Some((*n, -1, 1)),
        Expr::List(items) => match items.as_slice() {
          [n] => int(n).map(|n| (n, n, 1)),
          [m, n] => int(m).zip(int(n)).map(|(m, n)| (m, n, 1)),
          [m, n, st] => match (int(m), int(n), int(st)) {
            (Some(m), Some(n), Some(st)) if st != 0 => Some((m, n, st)),
            _ => None,
          },
          _ => None,
        },
        _ => None,
      };
      let Some((lo, hi, step)) = spec else {
        return Some(unevaluated());
      };
      let resolve = |i: i128| if i < 0 { arg_count + 1 + i } else { i };
      let (lo, hi) = (resolve(lo), resolve(hi));
      // The positions must all exist among the expression's arguments.
      let empty = if step > 0 { lo > hi } else { lo < hi };
      if !empty && (lo < 1 || hi < 1 || lo > arg_count || hi > arg_count) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!(
            "Thread::tpos: Cannot thread over positions {lo} through {hi} in "
          ),
          &args[0],
          ".",
        ));
        return Some(unevaluated());
      }
      let mut positions: Vec<usize> = Vec::new();
      let mut i = lo;
      while !empty && (if step > 0 { i <= hi } else { i >= hi }) {
        positions.push(i as usize);
        i += step;
      }
      return Some(
        match list_helpers_ast::thread_ast_positions(
          &args[0],
          head,
          Some(&positions),
        ) {
          Err(InterpreterError::EvaluationError(msg))
            if msg.contains("same length") =>
          {
            crate::functions::list_helpers_ast::emit_thread_tdlen(&args[0]);
            Ok(args[0].clone())
          }
          other => other,
        },
      );
    }
    // Tree[data, children] — canonicalize each child that is not already a
    // Tree into a leaf Tree[child, None]. A leaf is Tree[data, None].
    "Tree" if args.len() == 2 => {
      let is_tree = |e: &Expr| {
        matches!(e, Expr::FunctionCall { name, args: ta }
          if name == "Tree" && ta.len() == 2
            && (matches!(&ta[1], Expr::List(_))
              || matches!(&ta[1], Expr::Identifier(n) if n == "None")))
      };
      if let Expr::List(children) = &args[1] {
        let canon: Vec<Expr> = children
          .iter()
          .map(|c| {
            if is_tree(c) {
              c.clone()
            } else {
              call("Tree", vec![c.clone(), id_expr("None")])
            }
          })
          .collect();
        return Some(Ok(call(
          "Tree",
          vec![args[0].clone(), Expr::List(canon.into())],
        )));
      }
      // Leaf (children given as None) or any other spec: keep as-is.
      return Some(Ok(unevaluated("Tree", args)));
    }
    // `Tree[{c1, c2, …}]` has no data at its root.
    "Tree" if args.len() == 1 && matches!(args[0], Expr::List(_)) => {
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Tree",
        &[null_expr(), args[0].clone()],
      ));
    }
    // `Tree[x]` of a non-list stays unevaluated without a message.
    "Tree" if args.len() == 1 && !matches!(args[0], Expr::List(_)) => {
      return Some(Ok(unevaluated("Tree", args)));
    }
    // Anything beyond `Tree[data, children]` must be options; a call whose
    // last argument is not one stays unevaluated with `Tree::nonopt`.
    "Tree"
      if args.len() > 2 && {
        fn is_option(e: &Expr) -> bool {
          match e {
            Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
            Expr::List(items) => items.iter().all(is_option),
            _ => false,
          }
        }
        !is_option(args.last().unwrap())
      } =>
    {
      let call = unevaluated("Tree", args);
      crate::emit_message(&crate::syntax::format_message_slots(
        "Tree::nonopt: Options expected (instead of {}) beyond position 2 in \
         {}. An option must be a rule or a list of rules.",
        &[&args[args.len() - 1], &call],
      ));
      return Some(Ok(call));
    }
    // TreeQ[expr] -> True iff expr is a valid Tree object (head Tree with two
    // arguments whose second is None or a list of valid Trees), else False.
    // Any non-Tree expression (number, symbol, list, graph, ...) is False.
    "TreeQ" if args.len() == 1 => {
      fn is_valid_tree(e: &Expr) -> bool {
        if let Expr::FunctionCall { name, args } = e
          && name == "Tree"
          && args.len() == 2
        {
          match &args[1] {
            Expr::Identifier(n) if n == "None" => true,
            Expr::List(children) => children.iter().all(is_valid_tree),
            _ => false,
          }
        } else {
          false
        }
      }
      return Some(Ok(bool_expr(is_valid_tree(&args[0]))));
    }
    // TreeData[Tree[d, _]] -> d ; TreeChildren[Tree[_, c]] -> c.
    "TreeData" | "TreeChildren" if args.len() == 1 => {
      if let Expr::FunctionCall { name: tn, args: ta } = &args[0]
        && tn == "Tree"
        && ta.len() == 2
        && tree_node(&args[0]).is_some()
      {
        return Some(Ok(if name == "TreeData" {
          ta[0].clone()
        } else {
          ta[1].clone()
        }));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::tree: Tree expected at position 1 in "),
        &unevaluated(name, args),
        ".",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    // ExpressionTree[expr] builds the canonical Tree form of expr; an optional
    // second argument selects the node-data structure ("Heads" (default),
    // "Subexpressions", "Atoms", "HeadTrees").
    "ExpressionTree" if args.len() == 1 || args.len() == 2 => {
      let structure = if args.len() == 2 {
        match &args[1] {
          Expr::String(s) => s.clone(),
          _ => String::new(),
        }
      } else {
        "Heads".to_string()
      };
      if !matches!(
        structure.as_str(),
        "Heads" | "HeadTrees" | "Subexpressions" | "Atoms"
      ) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "ExpressionTree::struct: ",
          &args[1],
          " is not a valid expression structure. Valid structures include \"HeadTrees\", \"Heads\", \"Subexpressions\" and \"Atoms\".",
        ));
        return Some(Ok(unevaluated("ExpressionTree", args)));
      }
      return Some(Ok(build_expression_tree(&args[0], &structure)));
    }
    // TreeExpression[tree] reconstructs the expression that the tree
    // represents — the inverse of ExpressionTree.
    "TreeExpression" if args.len() == 1 => {
      return Some(Ok(tree_to_expression(&args[0]).unwrap_or_else(|| {
        let call = unevaluated("TreeExpression", args);
        if matches!(&args[0], Expr::FunctionCall { name, .. }
            if name == "Tree")
        {
          crate::emit_message(&crate::syntax::format_message_slots(
            "TreeExpression::tree: Tree expected at position 1 in {}.",
            &[&call],
          ));
        }
        call
      })));
    }
    // TreeRules[tree] gives the nested-rule representation of a tree.
    "TreeRules" if args.len() == 1 => {
      if let Some(rules) = tree_rules(&args[0]) {
        return Some(Ok(rules));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "TreeRules::tree: Tree expected at position 1 in ",
        &unevaluated(name, args),
        ".",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    // RootTree[tree] gives the root truncated to level 0; RootTree[tree, n]
    // keeps the tree down to level n (n a non-negative integer or Infinity).
    "RootTree" if args.len() == 1 || args.len() == 2 => {
      let unevaluated = || unevaluated("RootTree", args);
      if tree_node(&args[0]).is_none() {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "RootTree::tree: Tree expected at position 1 in ",
          &unevaluated(),
          ".",
        ));
        return Some(Ok(unevaluated()));
      }
      let n: Option<i128> = if args.len() == 2 {
        match &args[1] {
          Expr::Integer(k) if *k >= 0 => Some(*k),
          e if is_infinity_symbol(e) => None,
          // Every level of a leaf is the leaf.
          Expr::Integer(_)
            if tree_node(&args[0]).is_some_and(|(_, c)| c.is_empty()) =>
          {
            None
          }
          Expr::Integer(_) => return Some(Ok(unevaluated())),
          level => {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "RootTree::level2: Level specification ",
              level,
              " is not a machine integer or Infinity.",
            ));
            return Some(Ok(unevaluated()));
          }
        }
      } else {
        Some(0)
      };
      return Some(Ok(root_tree(&args[0], 0, n)));
    }
    // TreeLeafQ[x]: True iff x is a leaf Tree[data, None]; False otherwise
    // (including non-trees and trees with a children list). No ::tree message.
    "TreeLeafQ" if args.len() == 1 => {
      let is_leaf = matches!(&args[0], Expr::FunctionCall { name: tn, args: ta }
        if tn == "Tree"
          && ta.len() == 2
          && matches!(&ta[1], Expr::Identifier(s) if s == "None"));
      return Some(Ok(bool_expr(is_leaf)));
    }
    // Structural recursions over a canonical Tree. Each emits ::tree and stays
    // unevaluated when given a non-tree (matching TreeData/TreeChildren).
    // The deepest level with a matching node.
    "TreeDepth" if args.len() == 2 => {
      fn deepest(e: &Expr, pattern: &Expr, level: i128) -> Option<i128> {
        let (data, children) = tree_node(e)?;
        let here =
          crate::evaluator::pattern_matching::match_pattern(data, pattern)
            .map(|_| level);
        children
          .into_iter()
          .filter_map(|c| deepest(c, pattern, level + 1))
          .max()
          .max(here)
      }
      return Some(Ok(match deepest(&args[0], &args[1], 0) {
        Some(level) => Expr::Integer(level),
        None => neg(id_expr("Infinity")),
      }));
    }
    "TreeDepth" | "TreeLeafCount" | "TreeSize" if args.len() == 1 => {
      let result = match name {
        "TreeDepth" => tree_depth(&args[0]),
        "TreeLeafCount" => tree_leaf_count(&args[0]),
        _ => tree_size(&args[0]),
      };
      if let Some(n) = result {
        return Some(Ok(Expr::Integer(n)));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::tree: Tree expected at position 1 in "),
        &unevaluated(name, args),
        ".",
      ));
      return Some(Ok(unevaluated(name, args)));
    }
    // TreeMap[f] operator form: kept symbolic so TreeMap[f][tree] can apply it.
    "TreeMap" if args.len() == 1 => {
      return Some(Ok(unevaluated("TreeMap", args)));
    }
    // TreeReplacePart[rules] operator form: kept symbolic so the curried call
    // TreeReplacePart[rules][tree] can apply it.
    "TreeReplacePart" if args.len() == 1 => {
      return Some(Ok(unevaluated("TreeReplacePart", args)));
    }
    // TreeReplacePart[tree, pos -> value] replaces the subtree at pos; a list
    // of rules applies them in order. A scalar value becomes a leaf. The root
    // position {} and out-of-range positions are silent no-ops.
    "TreeReplacePart" if args.len() == 2 => {
      let unevaluated = || unevaluated("TreeReplacePart", args);
      if tree_node(&args[0]).is_none() {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TreeReplacePart::tree: Tree expected at position 1 in ",
          &unevaluated(),
          ".",
        ));
        return Some(Ok(unevaluated()));
      }
      // Collect rules: a single rule, or a list of rules.
      let rules: Vec<&Expr> = match &args[1] {
        Expr::List(items)
          if !items.is_empty()
            && items.iter().all(|it| as_rule(it).is_some()) =>
        {
          items.iter().collect()
        }
        single if as_rule(single).is_some() => vec![single],
        _ => return Some(Ok(unevaluated())),
      };
      let mut current = args[0].clone();
      for rule in rules {
        let (pos, value) = as_rule(rule).unwrap();
        let Some(path) = tree_position_path(pos) else {
          continue; // non-integer position spec: skip
        };
        if path.is_empty() {
          continue; // the root position {} is a no-op
        }
        let canon = tree_replacement_value(value);
        // out-of-range positions leave the tree unchanged
        if let Some(updated) = tree_set_at(&current, &path, &canon) {
          current = updated;
        }
      }
      return Some(Ok(current));
    }
    // TreeInsert[tree, child, pos]: insert `child` at the position `pos` (the
    // last index selects the sibling slot, earlier indices navigate into the
    // children). A scalar child becomes a leaf. Out-of-range or leaf-descending
    // positions leave the expression unevaluated.
    "TreeInsert" if args.len() == 3 => {
      let unevaluated = || unevaluated("TreeInsert", args);
      if tree_node(&args[0]).is_none() {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TreeInsert::tree: Tree expected at position 1 in ",
          &unevaluated(),
          ".",
        ));
        return Some(Ok(unevaluated()));
      }
      let Some(path) = tree_pos_to_path(&args[2]) else {
        return Some(Ok(unevaluated()));
      };
      if path.is_empty() {
        return Some(Ok(unevaluated()));
      }
      if let Some(updated) = tree_insert_at(&args[0], &path, &args[1]) {
        return Some(Ok(updated));
      }
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "TreeInsert::ins: Cannot insert at position ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[2]),
        crate::syntax::MessagePiece::Text(" in ".to_string()),
        crate::syntax::MessagePiece::Expr(&args[0]),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
      return Some(Ok(unevaluated()));
    }
    // TreeDelete[tree, pos]: remove the subtree at `pos`. The root position {}
    // and out-of-range positions leave the expression unevaluated.
    "TreeDelete" if args.len() == 2 => {
      let unevaluated = || unevaluated("TreeDelete", args);
      if tree_node(&args[0]).is_none() {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TreeDelete::tree: Tree expected at position 1 in ",
          &unevaluated(),
          ".",
        ));
        return Some(Ok(unevaluated()));
      }
      let Some(path) = tree_pos_to_path(&args[1]) else {
        return Some(Ok(unevaluated()));
      };
      if path.is_empty() {
        return Some(Ok(unevaluated()));
      }
      match tree_delete_at(&args[0], &path) {
        Some(updated) => return Some(Ok(updated)),
        None => return Some(Ok(unevaluated())),
      }
    }
    // TreeLevel[tree, spec]: subtrees at the levels selected by spec, in
    // post-order (descendants before their parent).
    "TreeLevel" if args.len() == 2 => {
      let unevaluated = || unevaluated("TreeLevel", args);
      if tree_node(&args[0]).is_none() {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TreeLevel::tree: Tree expected at position 1 in ",
          &unevaluated(),
          ".",
        ));
        return Some(Ok(unevaluated()));
      }
      let Some((lo, hi)) = parse_tree_level_spec(&args[1]) else {
        return Some(Ok(unevaluated()));
      };
      let mut out = Vec::new();
      tree_level(&args[0], 0, lo, hi, &mut out);
      return Some(Ok(Expr::List(out.into())));
    }
    // TreeSelect[crit] operator form: kept symbolic so TreeSelect[crit][tree]
    // can apply it (handled in apply_curried_call).
    "TreeSelect" if args.len() == 1 => {
      return Some(Ok(unevaluated("TreeSelect", args)));
    }
    // TreeSelect[tree, crit] picks the subtrees (post-order, root included)
    // for which crit[subtree] is True. The optional third argument limits the
    // result to the first n; the four-argument form restricts to a level spec
    // first. n must be a non-negative integer or Infinity.
    "TreeSelect" if (2..=4).contains(&args.len()) => {
      let unevaluated = || unevaluated("TreeSelect", args);
      if tree_node(&args[0]).is_none() {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TreeSelect::tree: Tree expected at position 1 in ",
          &unevaluated(),
          ".",
        ));
        return Some(Ok(unevaluated()));
      }
      // Determine the level bounds and the count limit per arity.
      let (bounds, n_arg) = match args.len() {
        2 => ((0i128, None), None),
        3 => ((0i128, None), Some(&args[2])),
        _ => match parse_tree_level_spec(&args[2]) {
          Some(b) => (b, Some(&args[3])),
          None => return Some(Ok(unevaluated())),
        },
      };
      // Validate n (non-negative integer or Infinity) if present.
      let limit: Option<usize> = match n_arg {
        None => None,
        Some(Expr::Integer(k)) if *k >= 0 => Some(*k as usize),
        Some(e) if is_infinity_symbol(e) => None,
        Some(_) => {
          let mut rest = args.to_vec();
          let tree_str = "-Tree-".to_string();
          rest[0] = Expr::Identifier(tree_str);
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "TreeSelect::innf: Non-negative integer or Infinity expected at position -1 in ",
            &call("TreeSelect", rest),
            ".",
          ));
          return Some(Ok(unevaluated()));
        }
      };
      let (lo, hi) = bounds;
      let mut candidates = Vec::new();
      tree_level(&args[0], 0, lo, hi, &mut candidates);
      let mut selected = Vec::new();
      for sub in candidates {
        if limit.is_some_and(|n| selected.len() >= n) {
          break;
        }
        match list_helpers_ast::apply_func_ast(&args[1], &sub) {
          Ok(r) => {
            if matches!(&r, Expr::Identifier(s) if s == "True") {
              selected.push(sub);
            }
          }
          Err(e) => return Some(Err(e)),
        }
      }
      return Some(Ok(Expr::List(selected.into())));
    }
    // TreePosition[tree, patt]: positions of nodes whose data matches patt,
    // in post-order (descendants before parent); the root's position is {}.
    // The optional third argument restricts positions to a level spec.
    "TreePosition" if args.len() == 2 || args.len() == 3 => {
      let unevaluated = || unevaluated("TreePosition", args);
      let bounds = if args.len() == 3 {
        match parse_tree_level_spec(&args[2]) {
          Some(b) => Some(b),
          None => return Some(Ok(unevaluated())),
        }
      } else {
        None
      };
      let mut path = Vec::new();
      let mut out = Vec::new();
      if tree_position(&args[0], &args[1], 0, bounds, &mut path, &mut out)
        .is_some()
      {
        return Some(Ok(Expr::List(out.into())));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "TreePosition::tree: Tree expected at position 1 in ",
        &unevaluated(),
        ".",
      ));
      return Some(Ok(unevaluated()));
    }
    // TreeExtract[tree, pos]: extract the subtree(s) at position(s) `pos`.
    // A position is a list of 1-based child indices. `pos` is either a single
    // position ({i, j, ...}, all integers) giving one subtree, or a list of
    // positions ({{...}, {...}}) giving a list of subtrees ({} gives {}).
    "TreeExtract" if args.len() == 2 => {
      let unevaluated = || unevaluated("TreeExtract", args);
      // First argument must be a tree.
      if tree_node(&args[0]).is_none() {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TreeExtract::tree: Tree expected at position 1 in ",
          &unevaluated(),
          ".",
        ));
        return Some(Ok(unevaluated()));
      }
      // psl1 message uses the short `-Tree-` form for the tree.
      let psl1 = || {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "TreeExtract::psl1: Position specification ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(
            " in TreeExtract[-Tree-, ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text("] is not applicable.".to_string()),
        ]));
        unevaluated()
      };
      match &args[1] {
        Expr::List(elems) if elems.is_empty() => {
          return Some(Ok(Expr::List(vec![].into())));
        }
        // List of positions → list of subtrees.
        Expr::List(elems)
          if elems.iter().all(|e| matches!(e, Expr::List(_))) =>
        {
          let mut out = Vec::with_capacity(elems.len());
          for e in elems {
            match tree_position_path(e)
              .and_then(|p| tree_navigate(&args[0], &p))
            {
              Some(st) => out.push(st),
              None => return Some(Ok(psl1())),
            }
          }
          return Some(Ok(Expr::List(out.into())));
        }
        // Single position (all integers) → one subtree.
        Expr::List(elems)
          if elems.iter().all(|e| matches!(e, Expr::Integer(_))) =>
        {
          match tree_position_path(&args[1])
            .and_then(|p| tree_navigate(&args[0], &p))
          {
            Some(st) => return Some(Ok(st)),
            None => return Some(Ok(psl1())),
          }
        }
        _ => return Some(Ok(psl1())),
      }
    }
    // TreeMap[f, tree]: apply f to the data of every node.
    "TreeMap" if args.len() == 2 => match tree_map(&args[0], &args[1]) {
      Ok(Some(v)) => return Some(Ok(v)),
      Ok(None) => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TreeMap::tree: Tree expected at position 2 in ",
          &unevaluated("TreeMap", args),
          ".",
        ));
        return Some(Ok(unevaluated("TreeMap", args)));
      }
      Err(e) => return Some(Err(e)),
    },
    // TreeCount[tree, pattern]: count nodes whose data matches pattern.
    // TreeCount[tree, patt] counts all matching nodes; the optional third
    // argument restricts the count to the given level spec.
    // TreeLeaves[tree] — the leaf subtrees, left to right.
    "TreeLeaves" if args.len() == 1 => {
      if let Some(leaves) = tree_leaves(&args[0]) {
        return Some(Ok(Expr::List(leaves.into())));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "TreeLeaves::tree: Tree expected at position 1 in ",
        &unevaluated("TreeLeaves", args),
        ".",
      ));
      return Some(Ok(unevaluated("TreeLeaves", args)));
    }
    // TreeCases[tree, patt] — the subtrees whose data matches, bottom-up.
    "TreeCases" if args.len() == 2 || args.len() == 3 => {
      let unevaluated = || unevaluated("TreeCases", args);
      let bounds = if args.len() == 3 {
        match parse_tree_level_spec(&args[2]) {
          Some(b) => Some(b),
          None => return Some(Ok(unevaluated())),
        }
      } else {
        None
      };
      if let Some((matches, _)) = tree_cases(&args[0], &args[1], 0, bounds) {
        return Some(Ok(Expr::List(matches.into())));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "TreeCases::tree: Tree expected at position 1 in ",
        &unevaluated(),
        ".",
      ));
      return Some(Ok(unevaluated()));
    }
    // TreeScan[f, tree] — apply f to every node's data bottom-up, for effect.
    "TreeScan" if args.len() == 2 => match tree_scan(&args[0], &args[1]) {
      Ok(Some(())) => return Some(Ok(null_expr())),
      Ok(None) => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "TreeScan::tree: Tree expected at position 2 in ",
          &unevaluated("TreeScan", args),
          ".",
        ));
        return Some(Ok(unevaluated("TreeScan", args)));
      }
      Err(e) => return Some(Err(e)),
    },
    "TreeCount" if args.len() == 2 || args.len() == 3 => {
      let unevaluated = || unevaluated("TreeCount", args);
      let bounds = args.get(2).and_then(parse_tree_level_spec);
      let is_tree = tree_count(&args[0], &args[1], 0, None).is_some();
      if is_tree && args.len() == 3 && bounds.is_none() {
        return Some(Ok(unevaluated()));
      }
      if let Some((n, _)) = tree_count(&args[0], &args[1], 0, bounds) {
        return Some(Ok(Expr::Integer(n)));
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "TreeCount::tree: Tree expected at position 1 in ",
        &unevaluated(),
        ".",
      ));
      return Some(Ok(unevaluated()));
    }
    // TreeFold[f] is the operator form: keep it symbolic so the curried call
    // TreeFold[f][tree] can apply it (handled in apply_curried_call).
    "TreeFold" if args.len() == 1 => {
      return Some(Ok(unevaluated("TreeFold", args)));
    }
    // TreeFold[f, tree] folds f over the tree bottom-up; TreeFold[f] is the
    // operator form applied via the curried call TreeFold[f][tree].
    "TreeFold" if args.len() == 2 => match tree_fold(&args[0], &args[1]) {
      Ok(Some(v)) => return Some(Ok(v)),
      Ok(None) => {
        if matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Tree")
        {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "TreeFold::tree: Tree expected at position 2 in ",
            &unevaluated("TreeFold", args),
            ".",
          ));
        }
        return Some(Ok(unevaluated("TreeFold", args)));
      }
      Err(e) => return Some(Err(e)),
    },
    "Through" if args.len() == 1 => {
      return Some(list_helpers_ast::through_ast(&args[0], None));
    }
    "Through" if args.len() == 2 => {
      // Through[expr, h] - only apply if head of expr matches h
      let head_filter = expr_to_string(&args[1]);
      return Some(list_helpers_ast::through_ast(&args[0], Some(&head_filter)));
    }
    "Comap" if args.len() == 1 => {
      // Operator form: Comap[funs] stays symbolic until applied to an argument
      // via the curried form Comap[funs][x].
      return Some(Ok(unevaluated("Comap", args)));
    }
    "Comap" if args.len() == 2 => {
      return Some(list_helpers_ast::comap_ast(&args[0], &args[1], None));
    }
    "Comap" if args.len() == 3 => {
      return Some(list_helpers_ast::comap_ast(
        &args[0],
        &args[1],
        Some(&args[2]),
      ));
    }
    "ComapApply" if args.len() == 1 => {
      // Operator form: ComapApply[funs] stays symbolic until applied via the
      // curried form ComapApply[funs][args].
      return Some(Ok(unevaluated("ComapApply", args)));
    }
    "ComapApply" if args.len() == 2 => {
      return Some(list_helpers_ast::comap_apply_ast(&args[0], &args[1]));
    }
    // ComapApply[funs, args, Heads -> True] also applies the head of funs.
    "ComapApply"
      if args.len() == 3
        && matches!(
          crate::functions::expr_form::rule_parts(&args[2]),
          Some((Expr::Identifier(lhs), _, _)) if lhs == "Heads"
        ) =>
    {
      let applier = Expr::Function {
        body: Box::new(Expr::FunctionCall {
          name: "Apply".to_string(),
          args: vec![Expr::Slot(1), args[1].clone()].into(),
        }),
      };
      return Some(evaluate_function_call_ast(
        "Map",
        &[applier, args[0].clone(), args[2].clone()],
      ));
    }
    "Operate"
      if args.len() == 3
        && !matches!(&args[2], Expr::Integer(n) if *n >= 0) =>
    {
      return Some(Ok(intnm_message(name, args, 3)));
    }
    "Operate" if args.len() == 2 || args.len() == 3 => {
      let p = &args[0];
      let expr = &args[1];
      let n = if args.len() == 3 {
        expr_to_i128(&args[2]).unwrap_or(1)
      } else {
        1
      };
      // Operate[p, expr, 0] is p[expr], evaluated like any application.
      if n == 0 {
        let application = match p {
          Expr::Identifier(name) | Expr::Constant(name) => Expr::FunctionCall {
            name: name.clone(),
            args: vec![expr.clone()].into(),
          },
          _ => Expr::CurriedCall {
            func: Box::new(p.clone()),
            args: vec![expr.clone()],
          },
        };
        return Some(crate::evaluator::evaluate_expr_to_expr(&application));
      }
      // For n >= 1, we need to wrap the head at depth n.
      // For n == 1 (default): f[a, b] -> p[f][a, b]
      // When depth exceeds the expression's nesting (including atoms at any
      // depth), return the expression unchanged (matches wolframscript).
      //
      // Expressions like `f[a][b][c]` can arrive as a FunctionCall whose
      // `name` field is a literal string "f[a][b]" (the Woxi parser leaves
      // some deeply-nested calls in this form). Detect that shape and
      // re-parse the name so the recursion can peel the nesting correctly.
      fn decode_complex_head(name: &str) -> Option<Expr> {
        if !name.contains('[') {
          return None;
        }
        crate::syntax::string_to_expr(name).ok()
      }
      fn wrap_head_at_depth(expr: &Expr, p: &Expr, depth: i128) -> Expr {
        if depth == 0 {
          // Apply the operator p to the head. A bare symbol becomes the new
          // head `p[head]`; any other operator (pure function, Composition,
          // …) is applied as `p[head]` so it can actually reduce.
          match p {
            Expr::Identifier(name) | Expr::Constant(name) => {
              Expr::FunctionCall {
                name: name.clone(),
                args: vec![expr.clone()].into(),
              }
            }
            _ => Expr::CurriedCall {
              func: Box::new(p.clone()),
              args: vec![expr.clone()],
            },
          }
        } else {
          match expr {
            Expr::FunctionCall { name, args } => {
              let head_expr = decode_complex_head(name)
                .unwrap_or_else(|| Expr::Identifier(name.clone()));
              let wrapped_head = wrap_head_at_depth(&head_expr, p, depth - 1);
              Expr::CurriedCall {
                func: Box::new(wrapped_head),
                args: args.to_vec(),
              }
            }
            Expr::CurriedCall { func, args } => {
              let wrapped_func = wrap_head_at_depth(func, p, depth - 1);
              Expr::CurriedCall {
                func: Box::new(wrapped_func),
                args: args.clone(),
              }
            }
            // A list's head is `List`: Operate[p, {1, 2}] is p[List][1, 2].
            Expr::List(items) => Expr::CurriedCall {
              func: Box::new(wrap_head_at_depth(
                &Expr::Identifier("List".to_string()),
                p,
                depth - 1,
              )),
              args: items.to_vec(),
            },
            _ => expr.clone(),
          }
        }
      }
      // Evaluate so an applied operator (e.g. a pure function on the head)
      // reduces: Operate[D[#, x] &, f[x]] -> (D[f, x])[x] -> 0[x].
      let wrapped = wrap_head_at_depth(expr, p, n);
      return Some(crate::evaluator::evaluate_expr_to_expr(&wrapped));
    }
    // Without a length an operator remains, which is no operator for a list.
    "TakeLargest" | "TakeSmallest"
      if args.len() == 1 && matches!(args[0], Expr::List(_)) =>
    {
      report_missing_length(name);
      return Some(Ok(unevaluated(name, args)));
    }
    "TakeLargestBy" | "TakeSmallestBy"
      if args.len() == 2 && matches!(args[0], Expr::List(_)) =>
    {
      report_missing_length(name);
      return Some(Ok(unevaluated(name, args)));
    }
    "TakeLargest" if args.len() == 2 => {
      match validate_take_extreme("TakeLargest", args) {
        Some(TakeExtreme::Take(n)) => {
          return Some(list_helpers_ast::take_largest_ast(&args[0], n));
        }
        Some(TakeExtreme::Reject(call)) => return Some(Ok(call)),
        // Non-list first argument (association / operator form): fall back to
        // the previous spec parsing.
        None => {
          if let Some(n) = count_or_upto(&args[1], &args[0]) {
            return Some(list_helpers_ast::take_largest_ast(&args[0], n));
          }
        }
      }
    }
    // TakeLargest[list, n, p] ranks the elements with the ordering function p.
    "TakeLargest" | "TakeSmallest"
      if args.len() == 3
        && matches!(&args[0], Expr::List(_))
        && !crate::syntax::is_rule_expr(&args[2]) =>
    {
      if let (Expr::List(items), Expr::Integer(n)) = (&args[0], &args[1])
        && *n > items.len() as i128
      {
        crate::emit_message(&format!(
          "{name}::insuff: Cannot take {n} element(s) from a list of length \
           {}.",
          items.len()
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      if let Expr::List(items) = &args[0]
        && list_helpers_ast::take_by_count(name, &args[1], items.len())
          .is_none()
      {
        return Some(Ok(unevaluated(name, args)));
      }
      return dispatch_list_operations(
        &format!("{name}By"),
        &[
          args[0].clone(),
          Expr::Identifier("Identity".to_string()),
          args[1].clone(),
          args[2].clone(),
        ],
      );
    }
    "TakeLargest" if args.len() == 3 => {
      if let Some(n) = expr_to_i128(&args[1])
        && let Some(forms) = parse_excluded_forms(&args[2])
      {
        return Some(list_helpers_ast::take_largest_excluded_ast(
          &args[0], n, &forms,
        ));
      }
    }
    "TakeSmallest" if args.len() == 2 => {
      match validate_take_extreme("TakeSmallest", args) {
        Some(TakeExtreme::Take(n)) => {
          return Some(list_helpers_ast::take_smallest_ast(&args[0], n));
        }
        Some(TakeExtreme::Reject(call)) => return Some(Ok(call)),
        None => {
          if let Some(n) = count_or_upto(&args[1], &args[0]) {
            return Some(list_helpers_ast::take_smallest_ast(&args[0], n));
          }
        }
      }
    }
    "TakeSmallest" if args.len() == 3 => {
      if let Some(n) = expr_to_i128(&args[1])
        && let Some(forms) = parse_excluded_forms(&args[2])
      {
        return Some(list_helpers_ast::take_smallest_excluded_ast(
          &args[0], n, &forms,
        ));
      }
    }
    // MaximalBy[list, f, n, p] / MinimalBy[…, p] / TakeLargestBy[…, p] /
    // TakeSmallestBy[…, p]: the values f[e] are ranked with the ordering
    // function p (stable, so ties keep their order in the list).
    "MaximalBy" | "MinimalBy" | "TakeLargestBy" | "TakeSmallestBy"
      if args.len() == 4 && matches!(&args[0], Expr::List(_)) =>
    {
      let Expr::List(items) = &args[0] else {
        return None;
      };
      let n = if matches!(name, "TakeLargestBy" | "TakeSmallestBy") {
        match list_helpers_ast::take_by_count(name, &args[2], items.len()) {
          Some(n) => n,
          None => return Some(Ok(unevaluated(name, args))),
        }
      } else {
        match extremal_by_count(name, args) {
          Ok(n) => (n as usize).min(items.len()),
          Err(unevaluated) => return Some(Ok(unevaluated)),
        }
      };
      let keys = match items
        .iter()
        .map(|e| list_helpers_ast::apply_func_ast(&args[1], e))
        .collect::<Result<Vec<_>, _>>()
      {
        Ok(k) => k,
        Err(e) => return Some(Err(e)),
      };
      let largest = matches!(name, "MaximalBy" | "TakeLargestBy");
      let order = if largest {
        // p with its arguments swapped ranks the largest first.
        let swapped = vec![Expr::Slot(2), Expr::Slot(1)];
        Expr::Function {
          body: Box::new(match &args[3] {
            Expr::Identifier(p) => call(p, swapped),
            p => Expr::CurriedCall {
              func: Box::new(p.clone()),
              args: swapped,
            },
          }),
        }
      } else {
        args[3].clone()
      };
      let ordering = match list_helpers_ast::ordering_ast(&[
        Expr::List(keys.into()),
        id_expr("All"),
        order,
      ]) {
        Ok(Expr::List(ref o)) => o.to_vec(),
        Ok(_) => return Some(Ok(unevaluated(name, args))),
        Err(e) => return Some(Err(e)),
      };
      let picked: Vec<Expr> = ordering
        .iter()
        .take(n)
        .filter_map(|i| match i {
          Expr::Integer(i) => items.get(*i as usize - 1).cloned(),
          _ => None,
        })
        .collect();
      return Some(Ok(Expr::List(picked.into())));
    }
    "MinimalBy" if args.len() == 2 || args.len() == 3 => {
      if let Some(unevaluated) = extremal_by_subject("MinimalBy", args) {
        return Some(Ok(unevaluated));
      }
      let n = if args.len() == 3 {
        match extremal_by_count("MinimalBy", args) {
          Ok(n) => Some(n),
          Err(unevaluated) => return Some(Ok(unevaluated)),
        }
      } else {
        None
      };
      return Some(list_helpers_ast::minimal_by_ast(&args[0], &args[1], n));
    }
    "MaximalBy" if args.len() == 2 || args.len() == 3 => {
      if let Some(unevaluated) = extremal_by_subject("MaximalBy", args) {
        return Some(Ok(unevaluated));
      }
      let n = if args.len() == 3 {
        match extremal_by_count("MaximalBy", args) {
          Ok(n) => Some(n),
          Err(unevaluated) => return Some(Ok(unevaluated)),
        }
      } else {
        None
      };
      return Some(list_helpers_ast::maximal_by_ast(&args[0], &args[1], n));
    }
    "ArrayDepth"
      if args.len() == 2
        && matches!(&args[1], Expr::List(options) if options.is_empty()) =>
    {
      return dispatch_list_operations(name, &args[..1]);
    }
    "ArrayDepth" if args.len() == 1 => {
      let target = numeric_array_payload(&args[0]).unwrap_or(&args[0]);
      return Some(list_helpers_ast::array_depth_ast(target));
    }
    "Developer`ToPackedArray" => {
      return Some(list_helpers_ast::to_packed_array_ast(args));
    }
    // Woxi keeps no packed representation, so unpacking is the identity.
    "Developer`FromPackedArray" if args.len() == 1 => {
      return Some(Ok(args[0].clone()));
    }
    "ArrayComponents" if !args.is_empty() && args.len() <= 3 => {
      return Some(list_helpers_ast::array_components_ast(args));
    }
    // (The second argument holds assumptions about symbols.)
    "TensorRank"
      if args.len() == 1
        || args.len() == 2
          && (matches!(&args[1], Expr::List(a) if a.is_empty())
            || super::split_trailing_options(args).1.len() == 1) =>
    {
      report_ragged_array(name, &args[0]);
      return Some(list_helpers_ast::tensor_rank_ast(&args[0]));
    }
    "TensorSymmetry" if args.len() == 2 => {
      return Some(
        crate::functions::linear_algebra_ast::tensor_symmetry_of_slots_ast(
          args,
        ),
      );
    }
    "TensorSymmetry" if args.len() == 1 => {
      return Some(crate::functions::linear_algebra_ast::tensor_symmetry_ast(
        &args[0],
      ));
    }
    "TensorContract" if args.len() == 2 => {
      return Some(list_helpers_ast::tensor_contract_ast(args));
    }
    // A SparseArray is an array, a vector and a matrix just like its dense
    // form, so these predicates look at that form.
    "SparseArrayQ" if args.len() == 1 => {
      let is_sparse = matches!(&args[0], Expr::FunctionCall { name, args: sa }
        if name == "SparseArray"
          && sa.len() == 4
          && matches!(&sa[0], Expr::Identifier(s) if s == "Automatic"));
      return Some(Ok(bool_expr(is_sparse)));
    }
    "ArrayQ" | "VectorQ" | "MatrixQ"
      if !args.is_empty()
        && list_helpers_ast::densify_sparse_array(&args[0]).is_some() =>
    {
      let mut dense_args = args.to_vec();
      dense_args[0] = list_helpers_ast::densify_sparse_array(&args[0])?;
      return Some(crate::evaluator::evaluate_function_call_ast(
        name,
        &dense_args,
      ));
    }
    "ArrayQ" if !args.is_empty() && args.len() <= 3 => {
      let is_array = match list_helpers_ast::array_q_ast(&args[0]) {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
      };
      if !matches!(&is_array, Expr::Identifier(s) if s == "True") {
        return Some(Ok(is_array));
      }
      // Determine array depth.
      let depth = match list_helpers_ast::dimensions_ast(&[args[0].clone()]) {
        Ok(Expr::List(ref d)) => d.len(),
        _ => return Some(Ok(is_array)),
      };
      if args.len() >= 2 {
        // ArrayQ[expr, patt] - the depth must match patt (`2`, `_`,
        // `1 | 2`); a symbol or a Real matches no depth.
        let matches_depth = matches!(
          crate::evaluator::evaluate_function_call_ast(
            "MatchQ",
            &[Expr::Integer(depth as i128), args[1].clone()],
          ),
          Ok(Expr::Identifier(ref t)) if t == "True"
        );
        if !matches_depth {
          return Some(Ok(bool_expr(false)));
        }
      }
      if args.len() == 3 {
        // ArrayQ[expr, n, test] - every leaf at depth `n` must pass `test`
        let test = &args[2];
        let leaves_pass =
          list_helpers_ast::all_leaves_pass_test(&args[0], depth, test);
        return Some(Ok(bool_expr(leaves_pass)));
      }
      return Some(Ok(bool_expr(true)));
    }
    "VectorQ" if args.len() == 1 => {
      return Some(list_helpers_ast::vector_q_ast(&args[0]));
    }
    "VectorQ" if args.len() == 2 => {
      return Some(list_helpers_ast::vector_q_with_test_ast(
        &args[0], &args[1],
      ));
    }
    "MatrixQ" if args.len() == 1 => {
      return Some(list_helpers_ast::matrix_q_ast(&args[0]));
    }
    "MatrixQ" if args.len() == 2 => {
      return Some(list_helpers_ast::matrix_q_with_test_ast(
        &args[0], &args[1],
      ));
    }
    // ContainsAny[a, b] — some element of b is in a. With SameTest -> f,
    // membership uses f[a_elem, b_elem].
    "ContainsAny" if args.len() == 2 || args.len() == 3 => {
      if let (Expr::List(list1), Expr::List(list2)) = (&args[0], &args[1]) {
        if let Some(opt) = args.get(2) {
          let Some(test) = same_test_option(opt) else {
            return Some(Ok(unevaluated("ContainsAny", args)));
          };
          let result = list2
            .iter()
            .any(|y| list1.iter().any(|x| same_test_true(test, x, y)));
          return Some(Ok(bool_expr(result)));
        }
        let set1: std::collections::HashSet<String> =
          list1.iter().map(expr_to_string).collect();
        let result = list2.iter().any(|x| set1.contains(&expr_to_string(x)));
        return Some(Ok(bool_expr(result)));
      }
    }
    // ContainsAll[a, b] — every element of b is in a.
    "ContainsAll" if args.len() == 2 || args.len() == 3 => {
      if let (Expr::List(list1), Expr::List(list2)) = (&args[0], &args[1]) {
        if let Some(opt) = args.get(2) {
          let Some(test) = same_test_option(opt) else {
            return Some(Ok(unevaluated("ContainsAll", args)));
          };
          let result = list2
            .iter()
            .all(|y| list1.iter().any(|x| same_test_true(test, x, y)));
          return Some(Ok(bool_expr(result)));
        }
        let set1: std::collections::HashSet<String> =
          list1.iter().map(expr_to_string).collect();
        let result = list2.iter().all(|x| set1.contains(&expr_to_string(x)));
        return Some(Ok(bool_expr(result)));
      }
    }
    // ContainsNone[a, b] — no element of b is in a.
    "ContainsNone" if args.len() == 2 || args.len() == 3 => {
      if let (Expr::List(list1), Expr::List(list2)) = (&args[0], &args[1]) {
        if let Some(opt) = args.get(2) {
          let Some(test) = same_test_option(opt) else {
            return Some(Ok(unevaluated("ContainsNone", args)));
          };
          let result = !list2
            .iter()
            .any(|y| list1.iter().any(|x| same_test_true(test, x, y)));
          return Some(Ok(bool_expr(result)));
        }
        let set1: std::collections::HashSet<String> =
          list1.iter().map(expr_to_string).collect();
        let result = !list2.iter().any(|x| set1.contains(&expr_to_string(x)));
        return Some(Ok(bool_expr(result)));
      }
    }
    // ContainsExactly[list1, list2] — True if the two Lists contain exactly
    // the same elements as sets (duplicates ignored). With SameTest -> f
    // this is ContainsAll[a, b] && ContainsOnly[a, b] under f[a_elem, b_elem].
    "ContainsExactly" if args.len() == 2 || args.len() == 3 => {
      if let (Expr::List(list1), Expr::List(list2)) = (&args[0], &args[1]) {
        if let Some(opt) = args.get(2) {
          let Some(test) = same_test_option(opt) else {
            return Some(Ok(unevaluated("ContainsExactly", args)));
          };
          let all = list2
            .iter()
            .all(|y| list1.iter().any(|x| same_test_true(test, x, y)));
          let only = list1
            .iter()
            .all(|x| list2.iter().any(|y| same_test_true(test, x, y)));
          return Some(Ok(bool_expr(all && only)));
        }
        let set1: std::collections::HashSet<String> =
          list1.iter().map(expr_to_string).collect();
        let set2: std::collections::HashSet<String> =
          list2.iter().map(expr_to_string).collect();
        return Some(Ok(bool_expr(set1 == set2)));
      }
    }
    // ContainsExactly[list2] — operator form, returns a callable.
    "ContainsExactly" if args.len() == 1 => {
      return Some(Ok(unevaluated("ContainsExactly", args)));
    }
    "SquareMatrixQ" if args.len() == 1 => {
      let result = match &args[0] {
        Expr::List(rows) if !rows.is_empty() => {
          let nrows = rows.len();
          rows
            .iter()
            .all(|r| matches!(r, Expr::List(cols) if cols.len() == nrows))
        }
        // A sparse matrix: its recorded dimensions.
        Expr::FunctionCall { name, args: sa } if name == "SparseArray" => {
          matches!(sa.get(1), Some(Expr::List(d))
            if d.len() == 2 && matches!((&d[0], &d[1]), (Expr::Integer(a), Expr::Integer(b)) if a == b))
        }
        _ => false,
      };
      return Some(Ok(if result {
        bool_expr(true)
      } else {
        bool_expr(false)
      }));
    }
    "TakeWhile" if args.len() == 2 => {
      return Some(list_helpers_ast::take_while_ast(&args[0], &args[1]));
    }
    // Parallelize[expr] evaluates expr in parallel and returns the same result
    // as the sequential evaluation. Woxi runs single-threaded, so the argument
    // (already evaluated by the time it reaches here) is returned unchanged.
    // WaitAll[expr] waits for any asynchronous tasks in expr; with none
    // (the only case without a parallel kernel) it is the same identity.
    "Parallelize" | "WaitAll" if args.len() == 1 => {
      return Some(Ok(args[0].clone()));
    }

    // ParallelDo has no real parallel kernels in Woxi, so it evaluates
    // sequentially exactly like Do (matching the rest of the Parallel*
    // family, which are implemented as their sequential counterparts).
    // `Do[expr]` with no iterator evaluates its body once for the side
    // effects and returns Null, matching wolframscript.
    "Do" | "ParallelDo" if args.len() == 1 => {
      return Some(
        crate::evaluator::evaluate_expr_to_expr(&args[0]).map(|value| {
          // `Do[Return[v]]` is `v`.
          if matches!(&value, Expr::FunctionCall { name, .. } if name == "Return")
          {
            crate::evaluator::core_eval::take_return(value)
          } else {
            null_expr()
          }
        }),
      );
    }
    "Do" | "ParallelDo" if args.len() >= 2 => {
      // An iterator that counts past the machine integers is reported (twice,
      // as by Table) with its bounds evaluated, a bare count as `{n}`.
      let before = crate::shown_message_count();
      let mut shown = list_helpers_ast::table_preevaluate_iterators(&args[1..]);
      let _settled = crate::SettledMessages::since(before, &shown);
      let too_large = |it: &Expr| {
        list_helpers_ast::numeric_iterator_count(it)
          .is_some_and(|c| c >= i64::MAX as f64)
      };
      if let Some(idx) = shown.iter().position(too_large) {
        if !matches!(&shown[idx], Expr::List(_)) {
          shown[idx] = Expr::List(vec![shown[idx].clone()].into());
        }
        if let Some(msg) =
          list_helpers_ast::table_iterators_invalid(name, &shown[idx..=idx])
        {
          crate::emit_message(&msg);
          if list_helpers_ast::iterator_reported_twice(&shown[idx]) {
            crate::emit_message(&msg);
          }
        }
        let mut kept = vec![args[0].clone()];
        kept.extend(args[1..].iter().enumerate().map(|(i, a)| {
          if i == idx {
            shown[idx].clone()
          } else {
            a.clone()
          }
        }));
        return Some(Ok(unevaluated(name, &kept)));
      }
      // A non-numeric iterator bound leaves the whole call unevaluated
      // (matching wolframscript's ::iterb / ::nliter) rather than erroring.
      if let Some(msg) =
        list_helpers_ast::table_iterators_invalid(name, &args[1..])
      {
        // `{list}` repeats once per element; anything else is invalid.
        let iters = list_helpers_ast::table_preevaluate_iterators(&args[1..]);
        let failure = list_helpers_ast::table_iterator_failure(name, &iters);
        if let Some((_, idx)) = failure
          && idx > 0
        {
          // An inner iterator fails inside the loop, which never reaches
          // it when an earlier one runs no values. ParallelDo hands the
          // loop to Table, reports it as Table's and fails.
          let Some(reports) =
            list_helpers_ast::iterator_failure_reports(&iters, idx, &msg)
          else {
            return Some(Ok(null_expr()));
          };
          let shown = if name == "ParallelDo" {
            msg.replacen("ParallelDo::", "Table::", 1)
          } else {
            msg
          };
          for _ in 0..reports {
            crate::emit_message(&shown);
          }
          return Some(Ok(if name == "ParallelDo" {
            fail_expr()
          } else {
            unevaluated(name, args)
          }));
        }
        if failure.is_some() {
          // ParallelDo counts a nonlist iterator among the iterators, and
          // leaves a lone one to the serial loop.
          if name == "ParallelDo" && msg.contains("::nliter:") {
            if args.len() > 2 {
              crate::emit_message(&msg.replacen(
                " at position 2 ",
                " at position 1 ",
                1,
              ));
            }
          } else {
            crate::emit_message(&msg);
          }
          // A parallel loop that cannot run falls back to the serial one,
          // which reports the iterator again.
          if name == "ParallelDo" {
            emit_nopar1(name, name, args);
            return Some(evaluate_function_call_ast("Do", args));
          }
          return Some(Ok(unevaluated(name, args)));
        }
        let mut lowered = vec![args[0].clone()];
        lowered.extend(iters);
        return Some(crate::evaluator::core_eval::loop_result(
          if lowered.len() == 2 {
            list_helpers_ast::do_ast(&lowered[0], &lowered[1])
          } else {
            list_helpers_ast::do_multi_ast(&lowered[0], &lowered[1..])
          },
        ));
      }
      if args.len() == 2 {
        return Some(crate::evaluator::core_eval::loop_result(
          list_helpers_ast::do_ast(&args[0], &args[1]),
        ));
      }
      // Multi-iterator Do: Do[body, {i, ...}, {j, ...}, ...] is a single
      // construct in Wolfram. Break[] and Return[] exit the entire Do, not
      // just the innermost iterator, so we cannot lower it to nested Do
      // calls (each of which would catch Break/Return at its own level).
      return Some(crate::evaluator::core_eval::loop_result(
        list_helpers_ast::do_multi_ast(&args[0], &args[1..]),
      ));
    }
    "For" if args.len() == 3 || args.len() == 4 => {
      return Some(crate::evaluator::core_eval::loop_result(for_ast(args)));
    }
    "DeleteCases" if args.len() >= 2 && args.len() <= 5 => {
      return Some(
        list_helpers_ast::delete_cases_unified_ast(args)
          .and_then(|r| evaluate_rebuilt_head(name, &args[0], r)),
      );
    }
    "MinMax" if args.len() == 1 || args.len() == 2 => {
      // A lone value x is {Min[x], Max[x]}, as the list {x} gives.
      if !matches!(&args[0], Expr::List(_) | Expr::Association(_))
        && !matches!(&args[0], Expr::FunctionCall { name, .. } if name == "Interval")
      {
        let mut wrapped = args.to_vec();
        wrapped[0] = Expr::List(vec![args[0].clone()].into());
        return Some(list_helpers_ast::min_max_ast(&wrapped));
      }
      return Some(list_helpers_ast::min_max_ast(args));
    }
    // Indexed[expr, i]            ≡ Part[expr, i]     for a concrete List expr
    // Indexed[expr, {i, j, ...}]  ≡ Part[expr, i, j, ...]
    // Otherwise the call stays unevaluated, with the index normalized
    // into a singleton list (matching wolframscript's canonical form).
    // A number has no entries to index.
    "Indexed"
      if args.len() == 2
        && crate::functions::predicate_ast::is_numeric_q(&args[0])
        && crate::functions::list_helpers_ast::sorting::is_atomic_arg(
          &args[0],
        ) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Indexed::scal: ",
        &args[0],
        " is not a tensor.",
      ));
      return Some(Ok(unevaluated("Indexed", args)));
    }
    "Indexed" if args.len() == 2 => {
      // Collect the indices from the second arg. A non-list index is
      // treated as a single-element index list.
      let idx_specs: Vec<&Expr> = match &args[1] {
        Expr::List(items) => items.iter().collect(),
        other => vec![other],
      };
      if idx_specs.is_empty() {
        return Some(Ok(args[0].clone()));
      }
      // Validate every index is a nonzero integer; otherwise stay
      // unevaluated (the original unsimplified call).
      let mut ints: Vec<i128> = Vec::with_capacity(idx_specs.len());
      for spec in &idx_specs {
        match spec {
          Expr::Integer(n) if *n != 0 => ints.push(*n),
          Expr::Integer(_) => {
            crate::emit_message(
              "Indexed::ind: The index 0 is not a nonzero integer.",
            );
            return Some(Ok(unevaluated("Indexed", args)));
          }
          other if crate::functions::predicate_ast::is_numeric_q(other) => {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "Indexed::ind: The index ",
              other,
              " is not a nonzero integer.",
            ));
            return Some(Ok(unevaluated("Indexed", args)));
          }
          // The numbers before a symbolic index still lead into the data.
          _ => break,
        }
      }
      // Walk into the data one level per index. A non-List head means
      // we can't resolve concretely — fall back to canonical Indexed.
      let mut current = args[0].clone();
      let rest_of = |current: &Expr, done: usize| {
        call(
          "Indexed",
          vec![
            current.clone(),
            Expr::List(
              idx_specs[done..]
                .iter()
                .map(|e| (*e).clone())
                .collect::<Vec<_>>()
                .into(),
            ),
          ],
        )
      };
      for (done, n) in ints.iter().enumerate() {
        let Expr::List(items) = &current else {
          return Some(Ok(rest_of(&current, done)));
        };
        let len = items.len() as i128;
        let pos: i128 = if *n > 0 { *n - 1 } else { len + *n };
        if pos < 0 || pos >= len {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!("Indexed::partw: Part {n} of "),
            &current,
            " does not exist.",
          ));
          return Some(Ok(if done == 0 {
            unevaluated("Indexed", args)
          } else {
            rest_of(&current, done)
          }));
        }
        current = items[pos as usize].clone();
      }
      if ints.len() < idx_specs.len() {
        return Some(Ok(rest_of(&current, ints.len())));
      }
      return Some(Ok(current));
    }
    // `Part[expr]` (written `expr[[]]`) has no index to apply.
    "Part" if args.len() == 1 => {
      return Some(Ok(args[0].clone()));
    }
    "Part" if args.len() >= 2 => {
      // An evaluated first argument that is itself a part that could not be
      // taken (`x[[1]]`, x a symbol) is the expression `Part[x, 1]`, whose
      // parts are `x` and `1` — not the start of a longer `x[[1, 2]]`.
      let object = match &args[0] {
        Expr::Part { .. } => {
          crate::functions::list_helpers_ast::sorting::slot_as_call(&args[0])
            .unwrap_or_else(|| args[0].clone())
        }
        other => other.clone(),
      };
      let mut part_expr = Expr::Part {
        expr: Box::new(object),
        index: Box::new(args[1].clone()),
      };
      for idx in &args[2..] {
        part_expr = Expr::Part {
          expr: Box::new(part_expr),
          index: Box::new(idx.clone()),
        };
      }
      return Some(crate::evaluator::core_eval::evaluate_part_of_evaluated(
        &part_expr,
      ));
    }
    "Insert" if args.len() == 3 => {
      return Some(list_helpers_ast::insert_ast(&args[0], &args[1], &args[2]));
    }
    // ParallelArray is the serial Array (Woxi evaluates sequentially).
    "Array" | "ParallelArray" if args.len() >= 2 && args.len() <= 4 => {
      let valid_spec = match &args[1] {
        Expr::List(ns) => ns.iter().all(|e| nonneg_machine_int(e).is_some()),
        e => nonneg_machine_int(e).is_some(),
      };
      if !valid_spec {
        let call = unevaluated(name, args);
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!(
            "{name}::ilsmn: Single or list of non-negative machine-sized integers expected at position 2 of "
          ),
          &call,
          ".",
        ));
        return Some(Ok(call));
      }
      if let [_, Expr::List(sizes), Expr::List(origins), ..] = args
        && sizes.len() != origins.len()
      {
        crate::emit_message(&crate::syntax::format_message_slots(
          &format!("{name}::plen: {{}} and {{}} should have the same length."),
          &[&args[1], &args[2]],
        ));
        return Some(Ok(unevaluated(name, args)));
      }
      if args.len() == 2
        && let Some(n) = expr_to_i128(&args[1])
      {
        return Some(list_helpers_ast::array_ast(&args[0], n));
      }
      if matches!(&args[1], Expr::List(_)) || args.len() > 2 {
        return Some(list_helpers_ast::array_multi_ast(args));
      }
    }
    "Gather" if args.len() == 1 => {
      return Some(list_helpers_ast::gather_ast(&args[0]));
    }
    "Gather" if args.len() == 2 => {
      return Some(list_helpers_ast::gather_with_test_ast(&args[0], &args[1]));
    }
    "GatherBy" if args.len() == 2 => {
      return Some(list_helpers_ast::gather_by_ast(&args[1], &args[0]));
    }
    "Split" if args.len() == 1 || args.len() == 2 => {
      if args.len() == 1 {
        return Some(list_helpers_ast::split_ast(&args[0]));
      }
      return Some(list_helpers_ast::split_with_test_ast(&args[0], &args[1]));
    }
    "SplitBy" if args.len() == 2 => {
      return Some(list_helpers_ast::split_by_ast(&args[1], &args[0]));
    }
    "Extract" if args.len() == 2 || args.len() == 3 => {
      // Rendered graphics extract from their symbolic form, as Part does.
      if let Some(symbolic) =
        crate::evaluator::part_extraction::graphics_symbolic_form(&args[0])
      {
        let mut new_args = args.to_vec();
        new_args[0] = symbolic;
        return Some(list_helpers_ast::extract_unified_ast(&new_args));
      }
      return Some(
        list_helpers_ast::extract_unified_ast(args)
          .and_then(|r| evaluate_if_unheld(name, &args[0], r)),
      );
    }
    "Catenate" if args.len() == 1 => {
      return Some(list_helpers_ast::catenate_ast(&args[0]));
    }
    "ArrayReduce" if args.len() == 3 => {
      return Some(list_helpers_ast::array_reduce_ast(
        &args[0], &args[1], &args[2],
      ));
    }
    "FindRepeat" if (1..=3).contains(&args.len()) => {
      return Some(list_helpers_ast::find_repeat_ast(args));
    }
    "FindTransientRepeat" if args.len() == 2 || args.len() == 3 => {
      return Some(list_helpers_ast::find_transient_repeat_ast(args));
    }
    // At a level below the top, a SparseArray is the dense array.
    "Apply" | "MapApply"
      if (args.len() > 2 || (name == "MapApply" && args.len() == 2))
        && list_helpers_ast::sparse_array_background(&args[1]).is_some() =>
    {
      let Some(dense) = list_helpers_ast::densify_sparse_array(&args[1]) else {
        return Some(Ok(unevaluated(name, args)));
      };
      let mut new_args = args.to_vec();
      new_args[1] = dense;
      return Some(crate::evaluator::evaluate_expr_to_expr(
        &Expr::FunctionCall {
          name: name.to_string(),
          args: new_args.into(),
        },
      ));
    }
    "Apply" if args.len() == 2 => {
      return Some(list_helpers_ast::apply_ast(&args[0], &args[1]));
    }
    "Apply" if args.len() == 3 => {
      return Some(list_helpers_ast::apply_at_level_ast(
        &args[0], &args[1], &args[2],
      ));
    }
    // Apply[f, expr, levelspec, Heads -> True|False]
    "Apply" if args.len() == 4 => {
      let heads = match &args[3] {
        Expr::Rule {
          pattern,
          replacement,
        } if matches!(pattern.as_ref(), Expr::Identifier(h) if h == "Heads") => {
          match replacement.as_ref() {
            Expr::Identifier(v) if v == "True" => Some(true),
            Expr::Identifier(v) if v == "False" => Some(false),
            _ => None,
          }
        }
        _ => None,
      };
      return Some(match heads {
        Some(h) => list_helpers_ast::apply_at_level_heads_ast(
          &args[0], &args[1], &args[2], h,
        ),
        None => Ok(unevaluated(name, args)),
      });
    }
    "MapApply" if args.len() == 2 => {
      return Some(
        crate::evaluator::function_application::apply_map_apply_ast(
          &args[0], &args[1],
        ),
      );
    }
    // MapApply[f, expr, Heads -> True|False] is Apply[f, expr, {1}, Heads ->
    // …]: with Heads -> True the head's arguments are replaced as well.
    "MapApply" if args.len() == 3 => {
      if let Expr::Rule { pattern, .. } = &args[2]
        && matches!(pattern.as_ref(), Expr::Identifier(h) if h == "Heads")
      {
        return Some(crate::evaluator::evaluate_function_call_ast(
          "Apply",
          &[
            args[0].clone(),
            args[1].clone(),
            Expr::List(vec![Expr::Integer(1)].into()),
            args[2].clone(),
          ],
        ));
      }
    }
    "Identity" if args.len() == 1 => {
      return Some(list_helpers_ast::identity_ast(&args[0]));
    }
    // Setting[expr] is expr with every Dynamic[x, …] replaced by x and every
    // control (Slider[…], Checkbox[…], ColorSlider[…], …) by the setting it
    // holds, then evaluated: Setting[Dynamic[rs]] is rs's value. Boxes are
    // not controls: Setting[SliderBox[0.5]] stays as it is.
    // Setting[expr, n] is expr.
    "Setting" if args.len() == 2 && matches!(&args[1], Expr::Integer(_)) => {
      return Some(crate::evaluator::evaluate_function_call_ast(
        "Setting",
        &args[..1],
      ));
    }
    "Setting" if args.len() == 1 => {
      fn settle(e: &Expr) -> Expr {
        match e {
          Expr::FunctionCall { name, args } if !args.is_empty() => {
            match name.as_str() {
              // A Dynamic inside a Dynamic settles too:
              // Setting[Dynamic[f[Dynamic[a]]]] is f[a].
              "Dynamic" => settle(&args[0]),
              "Slider" | "VerticalSlider" | "Slider2D" | "IntervalSlider"
              | "Checkbox" | "CheckboxBar" | "InputField" | "PopupMenu"
              | "ActionMenu" | "SetterBar" | "RadioButtonBar" | "Toggler"
              | "TogglerBar" | "Opener" | "Manipulator" | "Animator"
              | "ColorSetter" | "ColorSlider" | "ProgressIndicator"
              | "LocatorPane" => settle(&args[0]),
              _ => Expr::FunctionCall {
                name: name.clone(),
                args: args.iter().map(settle).collect(),
              },
            }
          }
          Expr::List(items) => Expr::List(items.iter().map(settle).collect()),
          other => other.clone(),
        }
      }
      return Some(crate::evaluator::evaluate_expr_to_expr(&settle(&args[0])));
    }
    // Once[expr] / Once[expr, loc] evaluates expr once and returns the result.
    // Woxi is stateless per evaluation, so caching is a no-op: just unwrap the
    // (already-evaluated) argument.
    // (The location is read first: a string names a location type, and
    // anything else must be a PersistenceLocation.)
    "Once" if args.len() == 1 || args.len() == 2 => {
      if let Some(loc) = args.get(1) {
        let loc = match crate::evaluator::evaluate_expr_to_expr(loc) {
          Ok(l) => l,
          Err(e) => return Some(Err(e)),
        };
        match &loc {
          Expr::String(s)
            if !matches!(
              s.as_str(),
              "KernelSession"
                | "FrontEndSession"
                | "Notebook"
                | "Local"
                | "LocalShared"
                | "Cloud"
                | "Installation"
                | "ScriptSession"
            ) =>
          {
            crate::emit_message(&format!(
              "PersistenceLocation::unknown: Unknown persistence location \
               type {s}."
            ));
          }
          Expr::String(_) => {}
          Expr::FunctionCall { name, .. } if name == "PersistenceLocation" => {}
          other => {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              "PersistenceLocation::ploc: ",
              other,
              " is not a persistence location.",
            ));
          }
        }
      }
      return Some(crate::evaluator::evaluate_expr_to_expr(&args[0]));
    }
    // Composition[] -> Identity
    "Composition" if args.is_empty() => {
      return Some(Ok(id_expr("Identity")));
    }
    // Composition[f] -> f
    "Composition" if args.len() == 1 => {
      return Some(Ok(args[0].clone()));
    }
    // Composition[f, Composition[g, h], k] -> Composition[f, g, h, k]
    "Composition" if args.len() >= 2 => {
      let mut flat = Vec::new();
      for arg in args {
        if let Expr::FunctionCall { name: n, args: a } = arg
          && n == "Composition"
        {
          flat.extend(a.iter().cloned());
          continue;
        }
        flat.push(arg.clone());
      }
      // Composing geometric transforms multiplies their matrices, so the
      // chain collapses back to a single TransformationFunction.
      if let Some(folded) = compose_transformation_functions(&flat) {
        return Some(Ok(folded));
      }
      return Some(Ok(call("Composition", flat)));
    }
    // RightComposition[] -> Identity
    "RightComposition" if args.is_empty() => {
      return Some(Ok(id_expr("Identity")));
    }
    // RightComposition[f] -> f
    "RightComposition" if args.len() == 1 => {
      return Some(Ok(args[0].clone()));
    }
    // RightComposition[f, RightComposition[g, h], k] -> RightComposition[f, g, h, k]
    "RightComposition" if args.len() >= 2 => {
      let mut flat = Vec::new();
      for arg in args {
        if let Expr::FunctionCall { name: n, args: a } = arg
          && n == "RightComposition"
        {
          flat.extend(a.iter().cloned());
          continue;
        }
        flat.push(arg.clone());
      }
      // f /* g applies f first, so a chain of geometric transforms folds
      // to the same single TransformationFunction as the reversed
      // Composition.
      let reversed: Vec<Expr> = flat.iter().rev().cloned().collect();
      if let Some(folded) = compose_transformation_functions(&reversed) {
        return Some(Ok(folded));
      }
      return Some(Ok(call("RightComposition", flat)));
    }
    // With no list to range over, Outer[f] applies f to nothing.
    "Outer" if args.len() == 1 => {
      return Some(crate::evaluator::function_application::apply_curried_call(
        &args[0],
        &[],
      ));
    }
    "Outer" if args.len() >= 2 => {
      // Outer[f, list1, list2, ..., n] or Outer[f, list1, list2, ..., n1, n2, ...]
      // Detect trailing integer level specifications.
      let rest = &args[1..];
      // Count how many list args there are (at least 1).
      // Lists come first, then optional integer level specs at the end.
      // We need at least 1 list. Find where integers start from the end.
      let num_rest = rest.len();
      let mut num_level_args = 0;
      for i in (0..num_rest).rev() {
        if matches!(&rest[i], Expr::Integer(_)) {
          num_level_args += 1;
        } else {
          break;
        }
      }
      // Must have at least 1 list arg
      let num_lists = num_rest - num_level_args;
      if num_lists == 0 {
        num_level_args = 0; // all args are lists (integers can be list elements)
      }
      let (lists_in, level_args) = if num_level_args > 0 {
        (&rest[..num_lists], &rest[num_lists..])
      } else {
        (rest, &rest[0..0])
      };

      // Every argument ranged over must be nonatomic — Outer takes the parts
      // of each one, so an atom (a number, string or symbol) is reported.
      for (i, l) in lists_in.iter().enumerate() {
        let nonatomic = match l {
          Expr::List(_) => true,
          Expr::FunctionCall { name: h, .. } => {
            !matches!(h.as_str(), "Rational" | "Complex")
          }
          _ => false,
        };
        if !nonatomic {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            &format!(
              "Outer::normal: Nonatomic expression expected at position {} in ",
              i + 2
            ),
            &unevaluated("Outer", args),
            ".",
          ));
          return Some(Ok(unevaluated("Outer", args)));
        }
      }

      // All of them must share one head; the first mismatch is reported
      // against the head of the first argument.
      // Array objects count as lists here: wolframscript ranges over their
      // elements just like over a List.
      let head_of = |e: &Expr| match e {
        Expr::FunctionCall { name: h, .. }
          if !matches!(
            h.as_str(),
            "SparseArray"
              | "NumericArray"
              | "QuantityArray"
              | "StructuredArray"
          ) =>
        {
          h.clone()
        }
        _ => "List".to_string(),
      };
      if let Some(first) = lists_in.first() {
        let expected = head_of(first);
        if let Some((i, offender)) = lists_in
          .iter()
          .enumerate()
          .skip(1)
          .find(|(_, l)| head_of(l) != expected)
        {
          crate::emit_message(&format!(
            "Outer::heads: Heads {} and {} at positions {} and 2 are expected to be the same.",
            head_of(offender),
            expected,
            i + 2
          ));
          return Some(Ok(unevaluated("Outer", args)));
        }
      }

      // Parse level specs
      let levels: Vec<usize> = level_args
        .iter()
        .filter_map(|e| {
          if let Expr::Integer(n) = e {
            Some(*n as usize)
          } else {
            None
          }
        })
        .collect();

      // Convert any SparseArray argument to its Normal (dense-list) form so
      // Outer can treat it as a regular nested list. Wolfram handles the
      // mixed case `Outer[Times, SparseArray[...], {c, d}]` the same way.
      let mut had_sparse = false;
      let lists_owned: Vec<Expr> = lists_in
        .iter()
        .map(|e| {
          if let Expr::FunctionCall {
            name,
            args: sa_args,
          } = e
            && name == "SparseArray"
          {
            had_sparse = true;
            list_helpers_ast::sparse_array_ast(sa_args)
              .unwrap_or_else(|_| e.clone())
          } else {
            e.clone()
          }
        })
        .collect();

      let dense = list_helpers_ast::outer_ast_with_levels(
        &args[0],
        &lists_owned,
        &levels,
      );
      // For `Times` over any SparseArray input, wolframscript collapses the
      // result into a single SparseArray with default 0 (since Times[…, 0]
      // = 0 makes every product involving a zero default to zero).
      // Other heads keep the dense nested form.
      if had_sparse
        && matches!(&args[0], Expr::Identifier(s) if s == "Times")
        && let Ok(d) = &dense
        && let Some(sparse) =
          dense_to_sparse_array_with_default(d, &Expr::Integer(0))
      {
        return Some(Ok(sparse));
      }
      // For non-Times functions, when the LAST argument is a SparseArray,
      // wolframscript wraps the leaf level (corresponding to that last
      // SparseArray's dims) as SparseArray with the function applied.
      // Outer dense iteration is unchanged for the earlier args.
      if !lists_in.is_empty()
        && matches!(lists_in.last(), Some(Expr::FunctionCall { name, .. }) if name == "SparseArray")
        && !matches!(&args[0], Expr::Identifier(s) if s == "Times")
        && let Some(sparse_last) = lists_in.last()
        && let Some(sa_data) = parse_sparse_array_data(sparse_last)
        && let Some(nested) = build_outer_with_sparse_last(
          &args[0],
          &lists_owned[..lists_owned.len() - 1],
          &sa_data,
        )
      {
        return Some(Ok(nested));
      }
      return Some(dense);
    }
    "TensorProduct" if !args.is_empty() => {
      return Some(list_helpers_ast::tensor_product_ast(args));
    }
    "TensorExpand" if args.len() == 1 => {
      return Some(list_helpers_ast::tensor_expand_ast(&args[0]));
    }
    "Inner"
      if (3..=5).contains(&args.len())
        && let Some(held) = list_helpers_ast::inner_atomic_tensor(args) =>
    {
      return Some(Ok(held));
    }
    "Inner" if args.len() == 3 => {
      let plus = id_expr("Plus");
      // Left unevaluated, the call keeps the form it was written in.
      return Some(
        list_helpers_ast::inner_ast(&args[0], &args[1], &args[2], &plus).map(
          |result| match result {
            Expr::FunctionCall {
              ref name,
              args: ref held,
            } if name == "Inner"
              && held.len() == 4
              && matches!(&held[3], Expr::Identifier(p) if p == "Plus") =>
            {
              crate::helpers::unevaluated("Inner", args)
            }
            other => other,
          },
        ),
      );
    }
    "Inner" if args.len() == 4 => {
      return Some(list_helpers_ast::inner_ast(
        &args[0], &args[1], &args[2], &args[3],
      ));
    }
    // Inner[f, a, b, g, n] contracts the n-th index of `a` with the first
    // of `b`: `a` with that index moved last, under the ordinary Inner.
    "Inner" if args.len() == 5 => {
      let rank =
        match crate::functions::list_helpers_ast::array_depth_ast(&args[1]) {
          Ok(Expr::Integer(d)) if d >= 1 => d as usize,
          _ => return Some(Ok(crate::helpers::unevaluated("Inner", args))),
        };
      let n = match &args[4] {
        Expr::Integer(n) if *n >= 1 && (*n as usize) <= rank => *n as usize,
        level if !matches!(level, Expr::Integer(n) if *n >= 1) => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Inner::intpm: Positive machine-sized integer expected at \
             position 5 in ",
            &unevaluated("Inner", args),
            ".",
          ));
          return Some(Ok(unevaluated("Inner", args)));
        }
        level => {
          if let Ok(dims) = crate::evaluator::evaluate_function_call_ast(
            "Dimensions",
            &[args[1].clone()],
          ) {
            crate::emit_message(&crate::syntax::format_message_pieces(&[
              crate::syntax::MessagePiece::Text(
                "Inner::nolev: Level ".to_string(),
              ),
              crate::syntax::MessagePiece::Expr(level),
              crate::syntax::MessagePiece::Text(
                " is not available in ".to_string(),
              ),
              crate::syntax::MessagePiece::Expr(&args[1]),
              crate::syntax::MessagePiece::Text(" (dimensions ".to_string()),
              crate::syntax::MessagePiece::Expr(&dims),
              crate::syntax::MessagePiece::Text(").".to_string()),
            ]));
          }
          return Some(Ok(crate::helpers::unevaluated("Inner", args)));
        }
      };
      let permutation: Vec<Expr> = (1..=rank)
        .map(|k| {
          Expr::Integer(if k < n {
            k
          } else if k == n {
            rank
          } else {
            k - 1
          } as i128)
        })
        .collect();
      let moved = match crate::evaluator::evaluate_function_call_ast(
        "Transpose",
        &[args[1].clone(), Expr::List(permutation.into())],
      ) {
        Ok(m) => m,
        Err(e) => return Some(Err(e)),
      };
      return Some(list_helpers_ast::inner_ast(
        &args[0], &moved, &args[2], &args[3],
      ));
    }
    // ReplacePart[expr, rules, Heads -> h]: True lets position patterns
    // reach the heads (position 0).
    "ReplacePart"
      if args.len() == 3
        && matches!(&args[2], Expr::Rule { pattern, .. }
          if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Heads")) =>
    {
      let Expr::Rule { replacement, .. } = &args[2] else {
        return None;
      };
      let heads = match replacement.as_ref() {
        Expr::Identifier(b) if b == "True" => true,
        Expr::Identifier(b) if b == "False" || b == "Automatic" => false,
        _ => return None,
      };
      return Some(list_helpers_ast::replace_part_heads_ast(
        &args[0], &args[1], heads,
      ));
    }
    "ReplacePart" if args.len() == 2 => {
      return Some(list_helpers_ast::replace_part_ast(&args[0], &args[1]));
    }
    // ReplacePart[expr, new, pos] — the same replacement written the other way
    // round. Unlike the rule form it accepts only machine integers, so a
    // pattern position or an association key is rejected with ::psl, and a
    // position that does not exist is reported with ::partw rather than
    // silently skipped.
    "ReplacePart" if args.len() == 3 => {
      return Some(list_helpers_ast::replace_part_positional_ast(
        &args[0], &args[1], &args[2],
      ));
    }
    // ReplacePart[expr, new, pos, npos] — part `pos_k` becomes `new[[npos_k]]`.
    // The positions taken from the new part must be machine integers, a
    // list of them, or a list of such lists.
    "ReplacePart"
      if args.len() == 4 && {
        let int =
          |e: &Expr| matches!(e, Expr::Integer(n) if i64::try_from(*n).is_ok());
        let ints = |e: &Expr| matches!(e, Expr::List(l) if l.iter().all(int));
        !(int(&args[3])
          || ints(&args[3])
          || matches!(&args[3], Expr::List(l) if l.iter().all(ints)))
      } =>
    {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "ReplacePart::psl: Position specification ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&args[3]),
        crate::syntax::MessagePiece::Text(" in ".to_string()),
        crate::syntax::MessagePiece::Expr(&unevaluated("ReplacePart", args)),
        crate::syntax::MessagePiece::Text(
          " is not a machine-sized integer or a list of machine-sized \
           integers."
            .to_string(),
        ),
      ]));
      return Some(Ok(unevaluated("ReplacePart", args)));
    }
    "ReplacePart" if args.len() == 4 => {
      return Some(list_helpers_ast::replace_part_indexed_ast(
        &args[0], &args[1], &args[2], &args[3],
      ));
    }
    // Data alone make the function that looks points up in them.
    "Nearest"
      if crate::evaluator::function_application::is_nearest_function_head(
        args,
      ) =>
    {
      let recorded = unevaluated("Nearest", args);
      return Some(Ok(call1("NearestFunction", call1("Hold", recorded))));
    }
    "Nearest" if (2..=5).contains(&args.len()) => {
      return Some(nearest_ast(args));
    }
    "Classify" if !args.is_empty() => {
      return Some(crate::functions::classify::classify_ast(args));
    }
    "ClassifierMeasurements" if (2..=3).contains(&args.len()) => {
      return Some(crate::functions::classify::classifier_measurements_ast(
        args,
      ));
    }
    // ArrayPad[array, n] — pad with 0
    // ArrayPad[array, n, val] — pad with val
    // ArrayPad[array, {left, right}] — asymmetric padding
    // ArrayPad[array, {left, right}, val] — asymmetric padding with val
    // Negative padding trims elements
    // What is no list is no array to pad; it comes back as it is.
    "ArrayPad"
      if args.len() >= 2
        && !matches!(&args[0], Expr::List(_))
        && !list_helpers_ast::is_sparse_array_object(&args[0]) =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ArrayPad::arr: First argument ",
        &args[0],
        " to ArrayPad should be an array.",
      ));
      return Some(Ok(args[0].clone()));
    }
    "ArrayPad" if args.len() >= 2 && args.len() <= 3 => {
      return Some(array_pad_ast(args));
    }
    // ArrayPad[list, spec, "Extrapolated", InterpolationOrder -> k]
    "ArrayPad"
      if args.len() == 4
        && matches!(&args[2], Expr::String(s) if s == "Extrapolated")
        && matches!(
          crate::functions::expr_form::rule_parts(&args[3]),
          Some((Expr::Identifier(n), _, _)) if n == "InterpolationOrder"
        ) =>
    {
      return Some(array_pad_ast(args));
    }
    // ArrayReshape[list, {d1, d2, ...}] — reshape a flat list into given dimensions
    // ArrayReshape[list, dims, padding] — pad trailing slots with the given value(s)
    "ArrayReshape" if args.len() == 2 || args.len() == 3 => {
      return Some(array_reshape_ast(args));
    }
    // PositionIndex[list] — association mapping values to their positions
    "PositionIndex" if args.len() == 1 => {
      return Some(Ok(position_index_ast(&args[0])));
    }
    // The kernel and the list must be lists of the same tensor rank
    // (`ListConvolve::kldims`).
    "ListConvolve" | "ListCorrelate"
      if args.len() >= 2
        && {
          let array_like = |a: &Expr| {
            matches!(a, Expr::FunctionCall { name, .. }
            if name == "SparseArray" || name == "NumericArray")
          };
          let rank = |a: &Expr| {
            evaluate_expr_to_expr(&call1("ArrayDepth", a.clone())).ok()
          };
          !array_like(&args[0])
          && !array_like(&args[1])
          && (!matches!(&args[0], Expr::List(_))
            || !matches!(&args[1], Expr::List(_))
            || rank(&args[0]).is_none_or(|r| {
              !matches!((r, rank(&args[1])), (Expr::Integer(a), Some(Expr::Integer(b))) if a == b)
            }))
        } =>
    {
      use crate::syntax::MessagePiece;
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text(format!("{name}::kldims: The kernel ")),
        MessagePiece::Expr(&args[0]),
        MessagePiece::Text(" and list ".into()),
        MessagePiece::Expr(&args[1]),
        MessagePiece::Text(
          " are not both nonempty lists with the same tensor rank.".into(),
        ),
      ]));
      return Some(Ok(unevaluated(name, args)));
    }
    // A SparseArray or NumericArray kernel or list (`m/Total[m, 2]` of a
    // SparseArray stays sparse) is convolved as the list it stands for.
    "ListConvolve" | "ListCorrelate"
      if args.len() >= 2
        && args[..2].iter().any(|a| {
          matches!(a, Expr::FunctionCall { name, .. }
            if name == "SparseArray" || name == "NumericArray")
        }) =>
    {
      let mut dense = args.to_vec();
      let mut changed = false;
      for a in dense.iter_mut().take(2) {
        if let Expr::FunctionCall { name, args: na } = &*a
          && name == "NumericArray"
          && let Some(list @ Expr::List(_)) = na.first()
        {
          *a = list.clone();
          changed = true;
        } else if let Some(d) = list_helpers_ast::densify_sparse_array(a) {
          *a = d;
          changed = true;
        }
      }
      if changed {
        return dispatch_list_operations(name, &dense);
      }
    }
    // A kernel or list of numbers with a machine number among them is a
    // packed array to wolframscript, so all of its numbers are machine
    // numbers — and so are those of the other one, when it is all numbers
    // too: `ListConvolve[{1, 2}, {0., 0, 1}]` and `ListConvolve[{1., 2},
    // {0, 0, 1}]` are both `{0., 1.}`.
    "ListConvolve" | "ListCorrelate"
      if args.len() >= 2
        && let (Some(ker), Some(data)) =
          (numeric_array_kind(&args[0]), numeric_array_kind(&args[1]))
        && (ker.0 || data.0)
        && (ker.1 || data.1) =>
    {
      let mut packed = args.to_vec();
      for a in packed.iter_mut().take(2) {
        if let Ok(n) = evaluate_expr_to_expr(&call1("N", a.clone())) {
          *a = n;
        }
      }
      return dispatch_list_operations(name, &packed);
    }
    "ListConvolve" | "ListCorrelate"
      if args.len() >= 2
        && args[..2].iter().any(|a| {
          numeric_array_kind(a).is_some_and(|(machine, exact)| machine && exact)
        }) =>
    {
      let mut packed = args.to_vec();
      for a in packed.iter_mut().take(2) {
        if numeric_array_kind(a)
          .is_some_and(|(machine, exact)| machine && exact)
          && let Ok(n) = evaluate_expr_to_expr(&call1("N", a.clone()))
        {
          *a = n;
        }
      }
      return dispatch_list_operations(name, &packed);
    }
    "ListDeconvolve" if args.len() >= 2 => {
      return Some(crate::functions::list_deconvolve::list_deconvolve_ast(
        args,
      ));
    }
    // ListConvolve[kernel, list] — discrete convolution
    "ListConvolve" if args.len() == 2 => {
      return Some(list_conv_corr_ast(name, &args[0], &args[1], true));
    }
    // ListConvolve[ker, list, k] / [ker, list, {kL, kR}] — cyclic convolution
    // with an alignment (overhang) spec; an optional 4th argument supplies a
    // scalar padding used instead of cyclic wraparound.
    "ListConvolve" if (3..=6).contains(&args.len()) => {
      return Some(list_convolve_overhang(
        &args[0],
        &args[1],
        &args[2],
        args.get(3),
        args.get(4),
        args.get(5),
        args,
      ));
    }
    // ListCorrelate[kernel, list] — discrete cross-correlation
    "ListCorrelate" if args.len() == 2 => {
      return Some(list_conv_corr_ast(name, &args[0], &args[1], false));
    }
    // ListCorrelate[ker, list, k] / [ker, list, {kL, kR}] — cyclic
    // cross-correlation with an alignment (overhang) spec; an optional 4th
    // argument supplies a scalar padding used instead of cyclic wraparound.
    "ListCorrelate" if (3..=6).contains(&args.len()) => {
      return Some(list_correlate_overhang(
        &args[0],
        &args[1],
        &args[2],
        args.get(3),
        args.get(4),
        args.get(5),
        args,
      ));
    }
    // CountsBy[list, f] — count elements grouped by f
    "CountsBy" if args.len() == 2 => {
      if let Expr::List(ref elems) = args[0] {
        let f = &args[1];
        let mut keys: Vec<Expr> = Vec::new();
        let mut counts: Vec<i128> = Vec::new();
        for elem in elems {
          let key = crate::evaluator::apply_function_to_arg(f, elem)
            .unwrap_or_else(|_| elem.clone());
          let key_str = expr_to_string(&key);
          if let Some(pos) =
            keys.iter().position(|k| expr_to_string(k) == key_str)
          {
            counts[pos] += 1;
          } else {
            keys.push(key);
            counts.push(1);
          }
        }
        let pairs: Vec<(Expr, Expr)> = keys
          .into_iter()
          .zip(counts)
          .map(|(k, c)| (k, Expr::Integer(c)))
          .collect();
        return Some(Ok(Expr::Association(pairs)));
      }
      // Anything else is no list, and the message quotes the argument
      // alone.
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "CountsBy::list: List expected at position 1 in ",
        &args[0],
        ".",
      ));
      return Some(Ok(unevaluated("CountsBy", args)));
    }
    // FoldPair[f, x, {e1, …}] — like Fold, but f[state, ei] returns a pair
    // {emit, newState}; the result is the *last* emitted value. The 4-argument
    // form FoldPair[f, x, list, g] returns g applied to the final
    // {emit, newState} pair.
    // FoldPair[f, {a0, a1, ...}] == FoldPair[f, a0, {a1, ...}] (and likewise
    // for FoldPairList): the first list element seeds the initial state.
    // wolframscript's rule needs at least two elements (a0 and a1); a
    // zero- or one-element list leaves the 2-argument form unevaluated.
    // (The elements may come under any head, which the rest keeps.)
    "FoldPair" | "FoldPairList" if args.len() == 2 => {
      if let Expr::List(elems) | Expr::FunctionCall { args: elems, .. } =
        &args[1]
        && elems.len() >= 2
        && !crate::functions::list_helpers_ast::sorting::is_atomic_arg(&args[1])
      {
        let init = elems[0].clone();
        let rest = match &args[1] {
          Expr::FunctionCall { name: head, .. } => Expr::FunctionCall {
            name: head.clone(),
            args: elems[1..].to_vec().into(),
          },
          _ => Expr::List(elems[1..].to_vec().into()),
        };
        // The rest is a new call of the elements' head, which evaluates
        // (`JacobiAmplitude[__]` reports its argument count).
        let rest = if matches!(&rest, Expr::FunctionCall { .. }) {
          match evaluate_expr_to_expr(&rest) {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
          }
        } else {
          rest
        };
        let new_args = vec![args[0].clone(), init, rest];
        // A fold that stays unevaluated gives back the call as written.
        return Some(
          crate::evaluator::evaluate_function_call_ast(name, &new_args).map(
            |r| {
              if crate::evaluator::pattern_matching::expr_equal(
                &r,
                &unevaluated(name, &new_args),
              ) {
                unevaluated(name, args)
              } else {
                r
              }
            },
          ),
        );
      }
    }
    // FoldPair[f, y0, list(, g)] is the last element FoldPairList emits.
    "FoldPair"
      if (args.len() == 3 || args.len() == 4)
        && matches!(&args[2], Expr::List(_) | Expr::FunctionCall { .. }) =>
    {
      let (Expr::List(elems) | Expr::FunctionCall { args: elems, .. }) =
        &args[2]
      else {
        return None;
      };
      // FoldPair on an empty list stays unevaluated (matching wolframscript).
      if elems.is_empty() {
        return Some(Ok(unevaluated("FoldPair", args)));
      }
      return Some(match fold_pair_steps(args, elems) {
        Ok(FoldPairSteps::Emitted(mut results)) => Ok(
          results
            .pop()
            .unwrap_or_else(|| unevaluated("FoldPair", args)),
        ),
        // f did not return a length-2 list: emit FoldPair::pair and leave
        // unevaluated, matching wolframscript.
        Ok(FoldPairSteps::NotAPair { applied, result }) => {
          crate::emit_message(&crate::syntax::format_message_pieces(&[
            crate::syntax::MessagePiece::Text(
              "FoldPair::pair: Function application ".to_string(),
            ),
            crate::syntax::MessagePiece::Expr(&applied),
            crate::syntax::MessagePiece::Text(" returned ".to_string()),
            crate::syntax::MessagePiece::Expr(&result),
            crate::syntax::MessagePiece::Text(
              "; a list of two elements is expected.".to_string(),
            ),
          ]));
          Ok(unevaluated("FoldPair", args))
        }
        Err(e) => Err(e),
      });
    }
    // FoldPairList[f, x, list] — fold with pair output {emit, newState}.
    // FoldPairList[f, x, list, g] emits g applied to the whole {emit, newState}
    // pair instead of just the first element.
    // FoldPairList[f, y0, list] / FoldPairList[f, y0, list, g]: f[y, e]
    // gives {emitted, next y}; the 4-argument form emits g[{emitted, y}].
    // The elements may come from any head, as with Fold.
    "FoldPairList"
      if (args.len() == 3 || args.len() == 4)
        && matches!(&args[2], Expr::List(_) | Expr::FunctionCall { .. }) =>
    {
      let (Expr::List(elems) | Expr::FunctionCall { args: elems, .. }) =
        &args[2]
      else {
        return None;
      };
      // The emitted values keep the elements' head:
      // `FoldPairList[TakeDrop, {a, b, c}, h[1, 2]]` is `h[{a}, {b, c}]`.
      return Some(fold_pair_steps(args, elems).and_then(
        |steps| match steps {
          FoldPairSteps::Emitted(results) => match &args[2] {
            Expr::FunctionCall { name: head, .. } => {
              crate::evaluator::evaluate_function_call_ast(head, &results)
            }
            _ => Ok(Expr::List(results.into())),
          },
          // f did not return a pair: said so, and the call stays.
          FoldPairSteps::NotAPair { applied, result } => {
            crate::emit_message(&crate::syntax::format_message_pieces(&[
              crate::syntax::MessagePiece::Text(
                "FoldPairList::pair: Function application ".to_string(),
              ),
              crate::syntax::MessagePiece::Expr(&applied),
              crate::syntax::MessagePiece::Text(" returned ".to_string()),
              crate::syntax::MessagePiece::Expr(&result),
              crate::syntax::MessagePiece::Text(
                "; a list of two elements is expected.".to_string(),
              ),
            ]));
            Ok(unevaluated("FoldPairList", args))
          }
        },
      ));
    }
    // JoinAcross[alist, blist, keyspec, joinspec, KeyCollisionFunction -> f]
    // joins the associations of two lists whose join keys match.
    "JoinAcross" if args.len() >= 3 => {
      if let Some(result) = join_across(args) {
        return Some(result);
      }
    }
    // CountDistinct[list] — count unique elements
    // CountDistinct[list] counts distinct elements (an association's values);
    // CountDistinct[list, test] counts the elements DeleteDuplicates keeps
    // under that sameness test, which is not a transitive grouping:
    // CountDistinct[{1, 2, 3, 4, 5}, Abs[#1 - #2] < 2 &] is 3, not 1.
    "CountDistinct" if args.len() == 1 || args.len() == 2 => {
      // Any head's arguments count (CountDistinct[Hold[1 + 2, 2 + 1]]).
      let elems: Option<Vec<Expr>> = match &args[0] {
        Expr::List(elems) | Expr::FunctionCall { args: elems, .. } => {
          Some(elems.to_vec())
        }
        Expr::Association(pairs) => {
          Some(pairs.iter().map(|(_, v)| v.clone()).collect())
        }
        _ => None,
      };
      if let Some(elems) = elems {
        if let Some(test) = args.get(1) {
          let kept = list_helpers_ast::delete_duplicates_ast(
            &Expr::List(elems.into()),
            Some(test),
          );
          return Some(kept.map(|k| match &k {
            Expr::List(items) => Expr::Integer(items.len() as i128),
            _ => k,
          }));
        }
        let mut seen = std::collections::HashSet::new();
        for e in &elems {
          seen.insert(expr_to_string(e));
        }
        return Some(Ok(Expr::Integer(seen.len() as i128)));
      }
    }
    // CountDistinctBy[list, f] — count distinct values of f applied to each
    // element.
    // An association's values count.
    "CountDistinctBy"
      if args.len() == 2 && matches!(&args[0], Expr::Association(_)) =>
    {
      let Expr::Association(pairs) = &args[0] else {
        unreachable!()
      };
      let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
      return Some(evaluate_function_call_ast(
        name,
        &[Expr::List(values.into()), args[1].clone()],
      ));
    }
    "CountDistinctBy" if args.len() == 2 => {
      // Any head's arguments count, like CountDistinct's.
      if let Expr::List(elems) | Expr::FunctionCall { args: elems, .. } =
        &args[0]
      {
        let mut seen = std::collections::HashSet::new();
        for e in elems {
          let key = match list_helpers_ast::apply_func_ast(&args[1], e) {
            Ok(k) => k,
            Err(err) => return Some(Err(err)),
          };
          seen.insert(expr_to_string(&key));
        }
        return Some(Ok(Expr::Integer(seen.len() as i128)));
      }
    }
    "SequencePosition" if (2..=4).contains(&args.len()) => {
      return Some(sequence_match::sequence_position_ast(args));
    }
    "SequenceCases" if (2..=4).contains(&args.len()) => {
      return Some(sequence_match::sequence_cases_ast(args));
    }
    "SequenceSplit" if args.len() == 2 || args.len() == 3 => {
      return Some(sequence_match::sequence_split_ast(args));
    }
    "SequenceCount" if args.len() == 2 || args.len() == 3 => {
      return Some(sequence_match::sequence_count_ast(args));
    }
    "SequenceReplace" if args.len() == 2 || args.len() == 3 => {
      return Some(sequence_match::sequence_replace_ast(args));
    }
    // SubsetReplace[rule] — operator form, kept symbolic so it can later be
    // applied to a list (handled in function_application as f[rule][list]).
    "SubsetReplace" if args.len() == 1 => {
      return Some(Ok(unevaluated("SubsetReplace", args)));
    }
    // SubsetReplace[list, rule] — replace non-overlapping subsets (combinations,
    // not just contiguous runs) whose element values match a rule's LHS. Rules
    // are applied in the given order; within a rule, the k-element subsets (k =
    // the LHS list length) are enumerated in lexicographic order and matched
    // greedily, consuming their positions. The RHS is emitted at the smallest
    // position of each matched subset.
    // SubsetReplace[list, rules, n] performs at most n replacements.
    "SubsetReplace" if args.len() == 2 || args.len() == 3 => {
      let unevaluated = || unevaluated("SubsetReplace", args);
      let max_replacements: usize = match args.get(2) {
        None => usize::MAX,
        Some(Expr::Integer(n)) if *n >= 0 => *n as usize,
        Some(Expr::Identifier(s)) if s == "Infinity" => usize::MAX,
        Some(Expr::FunctionCall { name, args: a })
          if name == "DirectedInfinity"
            && a.len() == 1
            && matches!(a[0], Expr::Integer(1)) =>
        {
          usize::MAX
        }
        Some(_) => {
          let call = unevaluated();
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "SubsetReplace::innf: Non-negative integer or Infinity expected \
             at position 3 in ",
            &call,
            ".",
          ));
          return Some(Ok(call));
        }
      };
      let mut replacements_done: usize = 0;
      let Expr::List(list) = &args[0] else {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "SubsetReplace::list: List expected at position 1 in ",
          &unevaluated(),
          ".",
        ));
        return Some(Ok(unevaluated()));
      };

      // Collect the rules: a single rule, or a list of rules.
      let rule_exprs: Vec<&Expr> = match &args[1] {
        Expr::List(items)
          if !items.is_empty()
            && items.iter().all(|it| {
              matches!(it, Expr::Rule { .. } | Expr::RuleDelayed { .. })
                || matches!(it, Expr::FunctionCall { name, args }
                  if (name == "Rule" || name == "RuleDelayed") && args.len() == 2)
            }) =>
        {
          items.iter().collect()
        }
        single => vec![single],
      };
      let rules: Vec<SeqRule> = rule_exprs
        .iter()
        .filter_map(|r| parse_seq_rule(r))
        .collect();
      // Every rule must have a list LHS; otherwise leave it unevaluated.
      if rules.len() != rule_exprs.len() || rules.is_empty() {
        return Some(Ok(unevaluated()));
      }

      let n = list.len();
      let mut consumed = vec![false; n];
      // Replacement placed at the smallest position of each matched subset.
      let mut replacement_at: Vec<Option<Expr>> = vec![None; n];

      for rule in &rules {
        if replacements_done >= max_replacements {
          break;
        }
        let k = rule.sub.len();
        // Variable-length and zero-length list patterns are unsupported here;
        // a fixed k-element subset is required.
        if k == 0 || k > n || rule.sub.iter().any(has_sequence_pattern) {
          continue;
        }
        let has_pat = rule.sub.iter().any(has_pattern_element);
        // Literal elements are found one by one, wherever they stand.
        if !has_pat {
          let elements: Vec<String> = list.iter().map(expr_to_string).collect();
          let wanted: Vec<String> =
            rule.sub.iter().map(expr_to_string).collect();
          while replacements_done < max_replacements {
            let mut found: Vec<usize> = Vec::with_capacity(k);
            for element in &wanted {
              let Some(at) = (0..n).find(|i| {
                !consumed[*i] && !found.contains(i) && elements[*i] == *element
              }) else {
                break;
              };
              found.push(at);
            }
            if found.len() < k {
              break;
            }
            let values =
              Expr::List(found.iter().map(|&i| list[i].clone()).collect());
            let replaced = match rule.replacement {
              Some(replacement) => {
                match crate::evaluator::pattern_matching::instantiate_replacement(
                  replacement,
                  &[],
                ) {
                  Ok(None) => break,
                  Ok(Some(r)) => evaluate_expr_to_expr(&r).unwrap_or(values),
                  Err(_) => values,
                }
              }
              None => values,
            };
            // (It stands where the first of them was.)
            replacement_at[found[0]] = Some(replaced);
            for i in found {
              consumed[i] = true;
            }
            replacements_done += 1;
          }
          continue;
        }
        // Enumerate k-combinations of 0..n in lexicographic order.
        let mut combo: Vec<usize> = (0..k).collect();
        loop {
          if !combo.iter().any(|&idx| consumed[idx]) {
            let values =
              Expr::List(combo.iter().map(|&idx| list[idx].clone()).collect());
            let bindings = crate::evaluator::pattern_matching::match_pattern(
              &values,
              rule.match_pat,
            );
            if let Some(bindings) = bindings {
              let replaced = match rule.replacement {
                Some(repl) => {
                  match crate::evaluator::pattern_matching::instantiate_replacement(
                    repl, &bindings,
                  ) {
                    // A failing `/;` guard on the replacement: no match.
                    Ok(None) => None,
                    Ok(Some(r)) => {
                      Some(evaluate_expr_to_expr(&r).unwrap_or(values.clone()))
                    }
                    Err(_) => Some(values.clone()),
                  }
                }
                None => Some(values.clone()),
              };
              if let Some(replaced) = replaced {
                replacement_at[combo[0]] = Some(replaced);
                for &idx in &combo {
                  consumed[idx] = true;
                }
                replacements_done += 1;
                if replacements_done >= max_replacements {
                  break;
                }
              }
            }
          }
          // Advance to the next k-combination in lexicographic order; stop
          // once no position can be incremented (the last combination).
          let mut advanced = false;
          let mut i = k;
          while i > 0 {
            i -= 1;
            if combo[i] != i + n - k {
              combo[i] += 1;
              for j in i + 1..k {
                combo[j] = combo[j - 1] + 1;
              }
              advanced = true;
              break;
            }
          }
          if !advanced {
            break;
          }
        }
      }

      let mut result: Vec<Expr> = Vec::with_capacity(n);
      for i in 0..n {
        if let Some(rhs) = &replacement_at[i] {
          result.push(rhs.clone());
        } else if !consumed[i] {
          result.push(list[i].clone());
        }
      }
      return Some(Ok(Expr::List(result.into())));
    }
    // KeySortBy[assoc, f] — sort association by applying f to keys
    "KeySortBy"
      if args.len() == 2 && !matches!(&args[0], Expr::Association(_)) =>
    {
      let association = matches!(&args[0], Expr::List(items)
        if items.iter().all(crate::syntax::is_rule_expr))
      .then(|| {
        crate::evaluator::evaluate_function_call_ast("Association", &args[..1])
      });
      return Some(match association {
        Some(Ok(a @ Expr::Association(_))) => {
          crate::evaluator::evaluate_function_call_ast(
            name,
            &[a, args[1].clone()],
          )
        }
        Some(Err(e)) => Err(e),
        _ => {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "KeySortBy::invrl: The argument ",
            &args[0],
            " is not a valid Association or a list of rules.",
          ));
          Ok(unevaluated(name, args))
        }
      });
    }
    "KeySortBy" if args.len() == 2 => {
      if let Expr::Association(pairs) = &args[0] {
        let func = &args[1];
        // Compute the sort key for a key `k`. A list of functions
        // `{f1, …, fn}` yields the tuple `{f1[k], …, fn[k]}` for a
        // lexicographic multi-criteria sort; any other function is applied
        // directly. Both named and pure functions are supported.
        let apply =
          crate::evaluator::function_application::apply_function_to_arg;
        let key_of = |k: &Expr| -> Expr {
          if let Expr::List(funcs) = func {
            Expr::List(
              funcs
                .iter()
                .map(|f| apply(f, k).unwrap_or_else(|_| k.clone()))
                .collect(),
            )
          } else {
            apply(func, k).unwrap_or_else(|_| k.clone())
          }
        };
        // Sort by the computed key, breaking ties by the canonical order of
        // the key itself (matching SortBy, which orders by {f[x], x}).
        let mut indexed: Vec<(usize, Expr, Expr)> = pairs
          .iter()
          .enumerate()
          .map(|(i, (k, _))| (i, key_of(k), k.clone()))
          .collect();
        crate::functions::list_helpers_ast::stable_sort_by(
          &mut indexed,
          |a, b| {
            list_helpers_ast::canonical_cmp(&a.1, &b.1)
              .then_with(|| list_helpers_ast::canonical_cmp(&a.2, &b.2))
          },
        );
        let sorted_pairs: Vec<(Expr, Expr)> =
          indexed.iter().map(|(i, _, _)| pairs[*i].clone()).collect();
        return Some(Ok(Expr::Association(sorted_pairs)));
      }
    }

    // CenterArray[nspec]            ≡ CenterArray[1, nspec]
    // CenterArray[a, nspec]         centers a within an array of dimensions nspec
    // CenterArray[a, nspec, pad]    pads with `pad` instead of 0
    //
    // a is either a scalar or a nested rectangular list; nspec is an
    // Integer (1-D) or a list of Integers (multi-D). For each dimension,
    // left padding is floor((n - k)/2) and right padding is the rest, so
    // scalars in an even-length dimension sit just left of middle.
    // CenterArray[a, nspec, pad, SparseArray]: the same array as a
    // SparseArray whose background is the padding.
    "CenterArray"
      if args.len() == 4
        && matches!(&args[3], Expr::Identifier(h) if h == "SparseArray") =>
    {
      let dense = match crate::evaluator::evaluate_function_call_ast(
        "CenterArray",
        &args[..3],
      ) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
      };
      if !matches!(&dense, Expr::List(_)) {
        return Some(Ok(unevaluated("CenterArray", args)));
      }
      let dims = match crate::evaluator::evaluate_function_call_ast(
        "Dimensions",
        std::slice::from_ref(&dense),
      ) {
        Ok(d) => d,
        Err(e) => return Some(Err(e)),
      };
      return Some(crate::evaluator::evaluate_function_call_ast(
        "SparseArray",
        &[dense, dims, args[2].clone()],
      ));
    }
    "CenterArray" if (1..=3).contains(&args.len()) => {
      // Normalize to (a, nspec, pad).
      let (a, nspec, pad) = if args.len() == 1 {
        (Expr::Integer(1), args[0].clone(), Expr::Integer(0))
      } else if args.len() == 2 {
        (args[0].clone(), args[1].clone(), Expr::Integer(0))
      } else {
        (args[0].clone(), args[1].clone(), args[2].clone())
      };
      // A block shallower than the spec is wrapped up to its rank (a vector
      // in a matrix sits on the middle row); a deeper one keeps its own
      // lower dimensions.
      let block_rank = {
        let mut r = 0usize;
        let mut cur = &a;
        while let Expr::List(items) = cur {
          r += 1;
          match items.first() {
            Some(f) => cur = f,
            None => break,
          }
        }
        r
      };
      let spec_rank = match &nspec {
        Expr::List(items) => items.len(),
        _ => 1,
      };
      if block_rank > 0 && block_rank != spec_rank {
        let mut a2 = a.clone();
        let mut nspec2 = nspec.clone();
        if block_rank < spec_rank {
          for _ in block_rank..spec_rank {
            a2 = Expr::List(vec![a2].into());
          }
        } else {
          let mut spec: Vec<Expr> = match &nspec {
            Expr::List(items) => items.to_vec(),
            other => vec![other.clone()],
          };
          let mut cur = &a;
          let mut level = 0usize;
          while let Expr::List(items) = cur {
            if level >= spec_rank {
              spec.push(Expr::Integer(items.len() as i128));
            }
            level += 1;
            match items.first() {
              Some(f) => cur = f,
              None => break,
            }
          }
          nspec2 = Expr::List(spec.into());
        }
        return Some(crate::evaluator::evaluate_function_call_ast(
          "CenterArray",
          &[a2, nspec2, pad],
        ));
      }
      // Parse nspec into a list of dimension lengths.
      let dims: Vec<usize> = match &nspec {
        Expr::Integer(n) if *n >= 0 => vec![*n as usize],
        Expr::List(items) => {
          let mut out = Vec::with_capacity(items.len());
          let mut ok = true;
          for item in items {
            if let Expr::Integer(n) = item
              && *n >= 0
            {
              out.push(*n as usize);
            } else {
              ok = false;
              break;
            }
          }
          if !ok {
            return None;
          }
          out
        }
        _ => return None,
      };
      // Inspect the block's shape against the requested rank. A scalar
      // input is treated as a rank-0 block; lists must be exactly as
      // deeply nested as `dims` and rectangular at every level.
      fn block_shape(e: &Expr, depth: usize) -> Option<Vec<usize>> {
        if depth == 0 {
          if matches!(e, Expr::List(_)) {
            return None;
          }
          return Some(Vec::new());
        }
        let Expr::List(items) = e else {
          return None;
        };
        let mut shape = vec![items.len()];
        if items.is_empty() {
          shape.resize(depth.max(1), 0);
          return Some(shape);
        }
        let inner_shape = block_shape(&items[0], depth - 1)?;
        for child in items.iter().skip(1) {
          if block_shape(child, depth - 1).as_deref() != Some(&inner_shape) {
            return None;
          }
        }
        shape.extend(inner_shape);
        Some(shape)
      }
      // If a is a scalar (non-List), it's a rank-0 block. If a is a
      // list, we expect its rank to match `dims.len()`.
      let block_dims: Vec<usize> = if matches!(a, Expr::List(_)) {
        block_shape(&a, dims.len())?
      } else {
        vec![1; dims.len()]
      };
      // Per-dimension layout: how much to truncate from the block's
      // front (block_start), the effective block size after truncation
      // (effective_k), and how many pad cells go before/after the block
      // along this axis.
      struct Axis {
        block_start: usize,
        effective_k: usize,
        left_pad: usize,
      }
      let axes: Vec<Axis> = dims
        .iter()
        .zip(block_dims.iter())
        .map(|(d, k)| {
          if *k <= *d {
            Axis {
              block_start: 0,
              effective_k: *k,
              left_pad: (*d - *k) / 2,
            }
          } else {
            // Truncate the block; div_ceil matches wolframscript on
            // odd parity (CenterArray[{a,b,c}, 2] == {b, c}).
            Axis {
              block_start: (*k - *d).div_ceil(2),
              effective_k: *d,
              left_pad: 0,
            }
          }
        })
        .collect();
      // Fetch an element of the (possibly nested) block at a multi-index.
      fn fetch(block: &Expr, idx: &[usize]) -> Expr {
        if idx.is_empty() {
          return block.clone();
        }
        if let Expr::List(items) = block {
          return fetch(&items[idx[0]], &idx[1..]);
        }
        block.clone()
      }
      fn build(
        dims: &[usize],
        axes: &[Axis],
        block: &Expr,
        pad: &Expr,
        block_idx: &mut Vec<usize>,
        position: &mut Vec<usize>,
        is_scalar_block: bool,
      ) -> Expr {
        if dims.is_empty() {
          if is_scalar_block {
            return block.clone();
          }
          return fetch(block, block_idx);
        }
        let n = dims[0];
        let ax = &axes[0];
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
          if i >= ax.left_pad && i < ax.left_pad + ax.effective_k {
            block_idx.push(ax.block_start + (i - ax.left_pad));
            position.push(i);
            out.push(build(
              &dims[1..],
              &axes[1..],
              block,
              pad,
              block_idx,
              position,
              is_scalar_block,
            ));
            position.pop();
            block_idx.pop();
          } else {
            position.push(i);
            out.push(pad_block(&dims[1..], pad, position));
            position.pop();
          }
        }
        Expr::List(out.into())
      }
      // A padding given as an array is repeated from the first corner on; one
      // of fewer dimensions lies along the last ones.
      fn pad_block(
        dims: &[usize],
        pad: &Expr,
        position: &mut Vec<usize>,
      ) -> Expr {
        if dims.is_empty() {
          let rank = {
            let mut rank = 0;
            let mut inner = pad;
            while let Expr::List(items) = inner
              && let Some(first) = items.first()
            {
              rank += 1;
              inner = first;
            }
            rank
          };
          let mut cell = pad;
          for &i in &position[position.len().saturating_sub(rank)..] {
            match cell {
              Expr::List(items) if !items.is_empty() => {
                cell = &items[i % items.len()];
              }
              _ => break,
            }
          }
          return cell.clone();
        }
        let mut row = Vec::with_capacity(dims[0]);
        for i in 0..dims[0] {
          position.push(i);
          row.push(pad_block(&dims[1..], pad, position));
          position.pop();
        }
        Expr::List(row.into())
      }
      let is_scalar = !matches!(a, Expr::List(_));
      let mut block_idx = Vec::with_capacity(dims.len());
      return Some(Ok(build(
        &dims,
        &axes,
        &a,
        &pad,
        &mut block_idx,
        &mut Vec::new(),
        is_scalar,
      )));
    }
    // ReverseSortBy[list, f] — sort list in reverse order by applying f
    "ReverseSortBy" if args.len() == 2 || args.len() == 3 => {
      if let Some(call) = sort_atom_normal("ReverseSortBy", args) {
        return Some(Ok(call));
      }
      // ReverseSortBy[list, f] == Reverse[SortBy[list, f]] — this reuses
      // SortBy's stable, canonical, multi-criteria-aware key sorting (a list
      // of functions sorts by each in turn) and reverses the whole result, so
      // ties are reversed too (matching wolframscript).
      let sorted = match args.get(2) {
        Some(p) => {
          list_helpers_ast::sort_by_with_ordering_ast(&args[0], &args[1], p)
        }
        None => list_helpers_ast::sort_by_ast(&args[0], &args[1]),
      };
      return Some(sorted.map(|s| {
        if let Expr::List(items) = &s {
          Expr::List(items.iter().rev().cloned().collect::<Vec<_>>().into())
        } else if let Expr::Association(pairs) = &s {
          Expr::Association(pairs.iter().rev().cloned().collect())
        } else {
          s
        }
      }));
    }
    // IntersectingQ[list1, list2] — True if lists share any element
    "IntersectingQ" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::predicate_ast::intersecting_q_ast(args));
    }
    // DisjointQ[list1, list2] — True if lists share no common elements
    "DisjointQ" if args.len() == 2 || args.len() == 3 => {
      return Some(crate::functions::predicate_ast::disjoint_q_ast(args));
    }
    // FindPermutation[e1, e2] — find permutation that maps e1 to e2.
    // Accepts Lists or any two FunctionCalls with the same head.
    "FindPermutation" if args.len() == 1 => {
      // FindPermutation[list] is the permutation taking Sort[list] to list.
      let inner = call(
        "FindPermutation",
        vec![call1("Sort", args[0].clone()), args[0].clone()],
      );
      return Some(evaluate_expr_to_expr(&inner));
    }
    "FindPermutation" if args.len() == 2 => {
      // Pull `&[Expr]` from a List or from a FunctionCall, requiring both
      // sides to share the same head (List vs List, or head[..] vs head[..]).
      fn elements(expr: &Expr) -> Option<(Option<&str>, &[Expr])> {
        match expr {
          Expr::List(items) => Some((None, items)),
          Expr::FunctionCall { name, args } => {
            Some((Some(name.as_str()), args))
          }
          _ => None,
        }
      }
      let (left, right) = (elements(&args[0]), elements(&args[1]));
      if let (Some((hl, a)), Some((hr, b))) = (left, right)
        && hl == hr
        && a.len() == b.len()
      {
        let n = a.len();
        let a_strs: Vec<String> = a.iter().map(expr_to_string).collect();
        let b_strs: Vec<String> = b.iter().map(expr_to_string).collect();
        // Each element of the target is matched to a position not already
        // spoken for, so repeated elements pair up one to one instead of
        // all claiming the first match and leaving holes in the
        // permutation.
        let mut perm = vec![0usize; n];
        let mut used = vec![false; n];
        let mut valid = true;
        for (i, bs) in b_strs.iter().enumerate() {
          if let Some(pos) = a_strs
            .iter()
            .enumerate()
            .position(|(j, x)| !used[j] && x == bs)
          {
            used[pos] = true;
            perm[pos] = i + 1;
          } else {
            valid = false;
            break;
          }
        }
        if valid {
          // Convert to cycles notation
          let mut visited = vec![false; n];
          let mut cycles = Vec::new();
          for start in 0..n {
            if visited[start] || perm[start] == start + 1 {
              visited[start] = true;
              continue;
            }
            let mut cycle = Vec::new();
            let mut curr = start;
            while !visited[curr] {
              visited[curr] = true;
              cycle.push(Expr::Integer((curr + 1) as i128));
              curr = perm[curr] - 1;
            }
            if cycle.len() > 1 {
              cycles.push(Expr::List(cycle.into()));
            }
          }
          return Some(Ok(call1("Cycles", Expr::List(cycles.into()))));
        }
      }
      if left.is_some() && right.is_some() {
        crate::emit_message(&crate::syntax::format_message_slots(
          "FindPermutation::norel: Expressions {} and {} cannot be related \
           by a permutation.",
          &[&args[0], &args[1]],
        ));
      }
    }
    // KeyMemberQ[assoc, pattern] — True if some key matches the pattern;
    // KeyFreeQ is its negation.
    "KeyMemberQ" | "KeyFreeQ" if args.len() == 2 => {
      use crate::syntax::{MessagePiece, format_message_pieces};
      let member = name == "KeyMemberQ";
      let matches = |k: &Expr| {
        crate::functions::list_helpers_ast::matches_pattern_ast(k, &args[1])
      };
      let message = |tag: &str, text: &str, e: &Expr| {
        crate::emit_message(&format_message_pieces(&[
          MessagePiece::Text(format!("{name}::{tag}: The argument ")),
          MessagePiece::Expr(e),
          MessagePiece::Text(text.to_string()),
        ]));
        Some(Ok(unevaluated(name, args)))
      };
      match &args[0] {
        Expr::Association(pairs) => {
          let found = pairs.iter().any(|(k, _)| matches(k));
          return Some(Ok(bool_expr(found == member)));
        }
        // A list of rules is searched in order, up to the first part that
        // is no rule.
        Expr::List(items) => {
          for item in items {
            match item {
              Expr::Rule { pattern, .. }
              | Expr::RuleDelayed { pattern, .. } => {
                if matches(pattern) {
                  return Some(Ok(bool_expr(member)));
                }
              }
              other => {
                return message("invrk", " is not a valid rule.", other);
              }
            }
          }
          return Some(Ok(bool_expr(!member)));
        }
        other => {
          return message(
            "invas",
            " is not a valid Association or rule.",
            other,
          );
        }
      }
    }
    // Cycles[{cyc1, ...}] — canonicalize: drop length-1 cycles, rotate
    // each cycle to start with its smallest element, sort cycles by
    // that first element. Matches Mathematica's canonical form so
    // structurally distinct inputs like Cycles[{{4, 10, 2, 5}, {9}}]
    // and Cycles[{{2, 5, 4, 10}}] compare equal.
    "Cycles" if args.len() == 1 => {
      let held = unevaluated("Cycles", args);
      let refuse = |tag: &str, text: &str| {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("Cycles::{tag}: "),
          &held,
          text,
        ));
        Some(Ok(held.clone()))
      };
      let cycles = cycles_arg(&held);
      // (Symbols may still become points.)
      if cycles.is_none()
        && let Expr::List(items) = &args[0]
        && items.iter().all(|item| {
          use crate::evaluator::pattern_matching::is_number;
          let is_point = |p: &Expr| {
            is_number(p)
              || crate::functions::math_ast::expr_to_rational(p).is_some()
              || crate::functions::math_ast::try_extract_complex_exact(p)
                .is_some()
          };
          match item {
            Expr::List(points) => points.iter().all(is_point),
            point => is_point(point),
          }
        })
      {
        return refuse(
          "intpoint",
          " is expected to contain a list of lists of integers.",
        );
      }
      if let Some(cycles) = &cycles {
        if cycles.iter().flatten().any(|&point| point < 1) {
          return refuse(
            "pospoint",
            " contains integers that are not positive.",
          );
        }
        if valid_cycles(&held).is_none() {
          return refuse("reppoint", " contains repeated integers.");
        }
      }
      if let Some(cycles) = cycles {
        let mut canonical: Vec<Vec<i128>> = Vec::with_capacity(cycles.len());
        for cycle in &cycles {
          if cycle.len() <= 1 {
            continue;
          }
          // Rotate so the smallest element comes first.
          let (min_idx, _) =
            cycle.iter().enumerate().min_by_key(|(_, v)| **v).unwrap();
          let mut rotated: Vec<i128> = cycle[min_idx..].to_vec();
          rotated.extend_from_slice(&cycle[..min_idx]);
          canonical.push(rotated);
        }
        // Sort cycles by their first element.
        canonical.sort_by_key(|c| c[0]);
        let cycle_exprs: Vec<Expr> = canonical
          .into_iter()
          .map(|c| {
            Expr::List(
              c.into_iter().map(Expr::Integer).collect::<Vec<_>>().into(),
            )
          })
          .collect();
        return Some(Ok(call1("Cycles", Expr::List(cycle_exprs.into()))));
      }
    }

    // PermutationOrder[perm] — order (smallest n such that perm^n = identity)
    "PermutationOrder" if args.len() == 1 => {
      // Cycles[{cycle1, ...}] form: order is LCM of cycle lengths.
      if let Some(cycles) = valid_cycles(&args[0]) {
        let mut order: i128 = 1;
        for cycle in cycles {
          let len = cycle.len() as i128;
          if len > 0 {
            order = lcm_i128(order, len);
          }
        }
        return Some(Ok(Expr::Integer(order)));
      }
      if matches!(&args[0], Expr::List(_)) {
        // Permutation as list form: the order is the lcm of the cycle
        // lengths.
        let Some(indices) =
          permutation_list_indices("PermutationOrder", &args[0], true)
        else {
          return Some(Ok(unevaluated("PermutationOrder", args)));
        };
        let n = indices.len();
        let mut visited = vec![false; n];
        let mut order: i128 = 1;
        for start in 0..n {
          if visited[start] {
            continue;
          }
          let mut cycle_len: i128 = 0;
          let mut curr = start;
          while !visited[curr] {
            visited[curr] = true;
            cycle_len += 1;
            curr = indices[curr];
          }
          order = lcm_i128(order, cycle_len);
        }
        return Some(Ok(Expr::Integer(order)));
      }
    }
    // PermutationPower[perm, n] — apply permutation n times
    "PermutationPower" if args.len() == 2 => {
      if let (Expr::List(_), Some(n)) = (&args[0], expr_to_i128(&args[1])) {
        let Some(indices) =
          permutation_list_indices("PermutationPower", &args[0], true)
        else {
          return Some(Ok(unevaluated("PermutationPower", args)));
        };
        // Each cycle of length L advances by n mod L (n < 0 runs the
        // cycle backwards), so huge or negative powers need no inverse.
        let len = indices.len();
        let mut result = vec![0usize; len];
        let mut visited = vec![false; len];
        for start in 0..len {
          if visited[start] {
            continue;
          }
          let mut cycle = Vec::new();
          let mut curr = start;
          while !visited[curr] {
            visited[curr] = true;
            cycle.push(curr);
            curr = indices[curr];
          }
          let cycle_len = cycle.len();
          let shift = n.rem_euclid(cycle_len as i128) as usize;
          for (i, &pos) in cycle.iter().enumerate() {
            result[pos] = cycle[(i + shift) % cycle_len] + 1;
          }
        }
        let result_exprs: Vec<Expr> = result
          .into_iter()
          .map(|v| Expr::Integer(v as i128))
          .collect();
        return Some(Ok(Expr::List(result_exprs.into())));
      }
      // PermutationPower[Cycles[{...}], n] — apply cycle-form permutation n times,
      // returning canonical Cycles form.
      if let (
        Expr::FunctionCall {
          name: cname,
          args: cargs,
        },
        Some(n),
      ) = (&args[0], expr_to_i128(&args[1]))
        && cname == "Cycles"
        && cargs.len() == 1
        && let Expr::List(cycle_list) = &cargs[0]
      {
        let valid = cycle_list.iter().all(|cycle| {
          matches!(cycle, Expr::List(c)
            if c.iter().all(|e| matches!(e, Expr::Integer(v) if *v >= 1)))
        });
        if valid {
          // σ as a map over its support only: a point may be any machine
          // integer, so a dense table up to the largest one is not an
          // option (`Cycles[{{1, 2^62}}]`).
          let mut sigma: std::collections::BTreeMap<i128, i128> =
            std::collections::BTreeMap::new();
          for cycle in cycle_list {
            if let Expr::List(c) = cycle {
              let ints: Vec<i128> = c
                .iter()
                .filter_map(|e| match e {
                  Expr::Integer(v) => Some(*v),
                  _ => None,
                })
                .collect();
              if ints.len() >= 2 {
                for i in 0..ints.len() {
                  sigma.insert(ints[i], ints[(i + 1) % ints.len()]);
                }
              }
            }
          }
          // σ^n shifts each cycle by n mod its length (n < 0 runs it
          // backwards). Cycles come out rotated to their smallest point
          // first and sorted by it, the canonical Cycles form.
          let mut visited = std::collections::BTreeSet::new();
          let mut out_cycles: Vec<Vec<i128>> = Vec::new();
          for &start in sigma.keys() {
            if visited.contains(&start) {
              continue;
            }
            let mut cycle = Vec::new();
            let mut curr = start;
            while visited.insert(curr) {
              cycle.push(curr);
              curr = sigma[&curr];
            }
            let len = cycle.len();
            let shift = n.rem_euclid(len as i128) as usize;
            // The image of cycle[i] under σ^n is cycle[i + shift]; walk
            // those images to split the power into its own cycles.
            let image = |i: usize| (i + shift) % len;
            let mut seen = vec![false; len];
            for first in 0..len {
              if seen[first] {
                continue;
              }
              let mut sub = Vec::new();
              let mut i = first;
              while !seen[i] {
                seen[i] = true;
                sub.push(cycle[i]);
                i = image(i);
              }
              if sub.len() >= 2 {
                let min_idx = sub
                  .iter()
                  .enumerate()
                  .min_by_key(|(_, v)| **v)
                  .map_or(0, |(i, _)| i);
                sub.rotate_left(min_idx);
                out_cycles.push(sub);
              }
            }
          }
          out_cycles.sort_by_key(|c| c[0]);
          let cycle_exprs: Vec<Expr> = out_cycles
            .into_iter()
            .map(|c| Expr::List(c.into_iter().map(Expr::Integer).collect()))
            .collect();
          return Some(Ok(call1("Cycles", Expr::List(cycle_exprs.into()))));
        }
      }
    }
    // A list that is no permutation of 1..n has no length, support or
    // extremes.
    "PermutationLength" | "PermutationSupport" | "PermutationMax"
    | "PermutationMin"
      if args.len() == 1
        && matches!(&args[0], Expr::List(_))
        && permutation_list_indices(name, &args[0], false).is_none() =>
    {
      emit_permlist(name, &args[0]);
      return Some(Ok(unevaluated(name, args)));
    }
    // Neither have cycles with repeated points.
    "PermutationLength" | "PermutationSupport" | "PermutationMax"
    | "PermutationMin"
      if args.len() == 1
        && cycles_arg(&args[0]).is_some()
        && valid_cycles(&args[0]).is_none() =>
    {
      return Some(Ok(unevaluated(name, args)));
    }
    // PermutationLength[perm] — number of non-fixed points
    // Of a permutation group: the union of its generators' supports.
    "PermutationLength" | "PermutationSupport" | "PermutationMax"
    | "PermutationMin"
      if args.len() == 1
        && matches!(&args[0], Expr::FunctionCall { name: g, .. }
          if g == "PermutationGroup" || g.ends_with("Group")) =>
    {
      let gens = match crate::evaluator::evaluate_function_call_ast(
        "GroupGenerators",
        args,
      ) {
        Ok(g) => g,
        Err(e) => return Some(Err(e)),
      };
      let Expr::List(gens) = &gens else {
        return Some(Ok(unevaluated(name, args)));
      };
      let mut points: Vec<i128> = Vec::new();
      for g in gens {
        let support = match crate::evaluator::evaluate_function_call_ast(
          "PermutationSupport",
          std::slice::from_ref(g),
        ) {
          Ok(s) => s,
          Err(e) => return Some(Err(e)),
        };
        match &support {
          Expr::List(ps) => {
            for p in ps {
              match p {
                Expr::Integer(i) => points.push(*i),
                _ => return Some(Ok(unevaluated(name, args))),
              }
            }
          }
          _ => return Some(Ok(unevaluated(name, args))),
        }
      }
      points.sort_unstable();
      points.dedup();
      return Some(Ok(match name {
        "PermutationSupport" => {
          Expr::List(points.into_iter().map(Expr::Integer).collect())
        }
        "PermutationLength" => Expr::Integer(points.len() as i128),
        // A group moving no point has the extremes of Cycles[{}].
        "PermutationMax" => points
          .last()
          .map_or(Expr::Integer(0), |m| Expr::Integer(*m)),
        _ => points.first().map_or_else(
          || Expr::Identifier("Infinity".into()),
          |m| Expr::Integer(*m),
        ),
      }));
    }
    "PermutationLength" if args.len() == 1 => {
      // Cycles form: sum of cycle lengths (Cycles canonicalizes away
      // length-1 cycles, so every listed element is moved).
      if let Some(cycles) = cycles_arg(&args[0]) {
        let total: i128 = cycles.iter().map(|c| c.len() as i128).sum();
        return Some(Ok(Expr::Integer(total)));
      }
      if let Expr::List(perm) = &args[0] {
        let mut count: i128 = 0;
        for (i, p) in perm.iter().enumerate() {
          if let Expr::Integer(v) = p
            && *v as usize != i + 1
          {
            count += 1;
          }
        }
        return Some(Ok(Expr::Integer(count)));
      }
    }
    // PermutationListQ[list] — True if list is a valid permutation
    "PermutationListQ" if args.len() == 1 => {
      if let Expr::List(perm) = &args[0] {
        let n = perm.len();
        let mut seen = vec![false; n + 1];
        let mut valid = true;
        for p in perm {
          if let Expr::Integer(v) = p {
            let v = *v as usize;
            if v >= 1 && v <= n && !seen[v] {
              seen[v] = true;
            } else {
              valid = false;
              break;
            }
          } else {
            valid = false;
            break;
          }
        }
        return Some(Ok(bool_expr(valid)));
      }
      // Non-list input
      return Some(Ok(bool_expr(false)));
    }
    // (legacy 4-arg FoldWhileList arm, superseded above)
    "FoldWhileListLegacy" if args.len() == 4 => {
      if let Expr::List(items) = &args[2] {
        let f = &args[0];
        let mut acc = args[1].clone();
        let test = &args[3];
        let mut results = vec![acc.clone()];
        for item in items {
          // Build f[acc, item] and evaluate
          let call = match f {
            Expr::Identifier(name) => Expr::FunctionCall {
              name: name.clone(),
              args: vec![acc.clone(), item.clone()].into(),
            },
            Expr::Function { body } => {
              crate::syntax::apply_slots(f, body, &[acc.clone(), item.clone()])
            }
            _ => Expr::FunctionCall {
              name: expr_to_string(f),
              args: vec![acc.clone(), item.clone()].into(),
            },
          };
          let new_acc = evaluate_expr_to_expr(&call).unwrap_or(call);
          // Test the new value
          // Include the new value, then check the test.
          // If the test fails, we still include this value (Wolfram behavior).
          acc = new_acc;
          results.push(acc.clone());
          let test_result =
            apply_function_to_arg(test, &acc).unwrap_or(bool_expr(false));
          let test_str = expr_to_string(&test_result);
          if test_str != "True" {
            break;
          }
        }
        return Some(Ok(Expr::List(results.into())));
      }
    }
    // PermutationCyclesQ[Cycles[{...}]] — True if valid Cycles form
    "PermutationCyclesQ" if args.len() == 1 => {
      return Some(Ok(bool_expr(valid_cycles(&args[0]).is_some())));
    }
    // PermutationSupport[perm] — set of elements moved by the permutation
    "PermutationSupport" if args.len() == 1 => {
      // Cycles form: sorted union of integers across all cycles.
      if let Some(cycles) = cycles_arg(&args[0]) {
        let mut support: Vec<i128> = cycles.iter().flatten().copied().collect();
        support.sort_unstable();
        support.dedup();
        return Some(Ok(Expr::List(
          support
            .into_iter()
            .map(Expr::Integer)
            .collect::<Vec<_>>()
            .into(),
        )));
      }
      if matches!(&args[0], Expr::List(_)) {
        let Some(indices) =
          permutation_list_indices("PermutationSupport", &args[0], true)
        else {
          return Some(Ok(unevaluated("PermutationSupport", args)));
        };
        let support: Vec<Expr> = indices
          .iter()
          .enumerate()
          .filter(|&(i, &image)| image != i)
          .map(|(i, _)| Expr::Integer((i + 1) as i128))
          .collect();
        return Some(Ok(Expr::List(support.into())));
      }
    }
    // PermutationMax[perm] — largest element moved by the permutation
    "PermutationMax" if args.len() == 1 => {
      // Cycles form: max element across all cycles.
      if let Some(cycles) = cycles_arg(&args[0]) {
        let max_val = cycles.iter().flatten().copied().max();
        return Some(Ok(Expr::Integer(max_val.unwrap_or(0))));
      }
      if let Expr::List(perm) = &args[0] {
        let mut max_val: Option<i128> = None;
        for (i, p) in perm.iter().enumerate() {
          if let Expr::Integer(v) = p
            && *v as usize != i + 1
          {
            let idx = (i + 1) as i128;
            max_val = Some(max_val.map_or(idx, |m: i128| m.max(idx)));
          }
        }
        if let Some(m) = max_val {
          return Some(Ok(Expr::Integer(m)));
        }
        return Some(Ok(Expr::Integer(0)));
      }
    }
    // PermutationMin[perm] — smallest element moved by the permutation
    "PermutationMin" if args.len() == 1 => {
      // Cycles form: min element across all cycles.
      if let Some(cycles) = cycles_arg(&args[0]) {
        if let Some(min_val) = cycles.iter().flatten().copied().min() {
          return Some(Ok(Expr::Integer(min_val)));
        }
        // Empty Cycles → wolframscript returns Infinity (no moved points).
        return Some(Ok(id_expr("Infinity")));
      }
      if let Expr::List(perm) = &args[0] {
        let mut min_val: Option<i128> = None;
        for (i, p) in perm.iter().enumerate() {
          if let Expr::Integer(v) = p
            && *v as usize != i + 1
          {
            let idx = (i + 1) as i128;
            min_val = Some(min_val.map_or(idx, |m: i128| m.min(idx)));
          }
        }
        if let Some(m) = min_val {
          return Some(Ok(Expr::Integer(m)));
        }
        return Some(Ok(id_expr("Infinity")));
      }
    }
    // Splice[list] and Splice[list, head] — stay unevaluated; splicing is done
    // by the enclosing context (List evaluation or flatten_sequences).
    "Splice" if args.len() == 1 || args.len() == 2 => {
      return Some(Ok(unevaluated("Splice", args)));
    }
    // SubsetMap[f, list, positions] — apply f to the elements at `positions`
    // collectively and put the results back. `positions` may be:
    //   * a Span (`2 ;; 5`) or `All` → level-1 positions
    //   * a flat list of integers (`{2, 4}`) → separate level-1 positions
    //   * a list of position paths (`{{1,1},{2,2}}` or `{{2},{4}}`)
    //   * a Part-style multi-level spec (`{All, 2}`, `{1 ;; 2, 3}`) → the
    //     covered deep positions, in row-major order
    // The values of an association at some of its keys.
    "SubsetMap"
      if args.len() == 3
        && matches!(
          (&args[1], &args[2]),
          (Expr::Association(_), Expr::List(_))
        ) =>
    {
      return subset_map_association(args);
    }
    "SubsetMap" if args.len() == 3 => {
      if matches!(&args[1], Expr::List(_)) {
        let f = &args[0];
        let subject = &args[1];
        // A position, span or flat list of positions is taken with Part,
        // whose messages report what does not exist (`Part::take`,
        // `Part::partw`); SubsetMap then stays unevaluated.
        let part_spec = match &args[2] {
          Expr::Integer(_) => true,
          Expr::FunctionCall { name, .. } => name == "Span",
          Expr::List(items) => {
            items.iter().all(|i| matches!(i, Expr::Integer(_)))
          }
          _ => false,
        };
        if part_spec {
          let taken = crate::evaluator::evaluate_function_call_ast(
            "Part",
            &[subject.clone(), args[2].clone()],
          );
          if matches!(&taken, Ok(Expr::FunctionCall { name, .. }) if name == "Part")
            || matches!(&taken, Ok(Expr::Part { .. }))
            // (So it does for a span that holds nothing.)
            || matches!(&taken, Ok(Expr::List(none)) if none.is_empty())
              && !matches!(&args[2], Expr::List(_))
          {
            return Some(Ok(unevaluated("SubsetMap", args)));
          }
        }
        let paths = subsetmap_positions(subject, &args[2])?;
        // (A path that leads nowhere.)
        if !part_spec
          && paths
            .iter()
            .any(|p| p[..] != [0] && get_at_path(subject, p).is_none())
        {
          crate::emit_message(&crate::syntax::format_message_slots(
            "SubsetMap::psl1: Position specification {} in {} is not \
             applicable.",
            &[&args[2], &unevaluated("SubsetMap", args)],
          ));
          return Some(Ok(unevaluated("SubsetMap", args)));
        }
        // Extract the elements at those positions, in spec order.
        // (Position 0 is the head.)
        let subset: Vec<Expr> = paths
          .iter()
          .filter_map(|p| match p[..] {
            [0] => Some(Expr::Identifier("List".to_string())),
            _ => get_at_path(subject, p),
          })
          .collect();
        // Apply f to the extracted sublist (as a single list argument).
        let mapped =
          apply_function_to_arg(f, &Expr::List(subset.clone().into()))
            .unwrap_or_else(|_| unevaluated("SubsetMap", args));
        // The result must be a list of the same length as the extracted
        // sublist; otherwise SubsetMap can't put the elements back and emits
        // `newls`, leaving the call unevaluated (matching wolframscript).
        match &mapped {
          Expr::List(mapped_items)
            if mapped_items.len() == subset.len()
              && subset.len() == paths.len() =>
          {
            let mut result = subject.clone();
            let mut head = None;
            // (A repeated position takes the first of its values.)
            for (i, (path, val)) in
              paths.iter().zip(mapped_items.iter()).enumerate()
            {
              if paths[..i].contains(path) {
                continue;
              }
              if path[..] == [0] {
                head = Some(val);
              } else if let Some(updated) = set_at_path(&result, path, val) {
                result = updated;
              }
            }
            return Some(match (head, &result) {
              (Some(head), Expr::List(items)) => {
                crate::evaluator::function_application::apply_curried_call(
                  head, items,
                )
              }
              _ => Ok(result),
            });
          }
          _ => {
            crate::emit_message(&crate::syntax::format_message_with_expr(
              &format!(
                "SubsetMap::newls: The function {} does not give a list of the same length when applied to list ",
                crate::syntax::expr_to_message_form(f)
              ),
              &Expr::List(subset.into()),
              ".",
            ));
            return Some(Ok(unevaluated("SubsetMap", args)));
          }
        }
      }
    }
    // Assert — returns unevaluated (matches Wolfram default behavior without AssertTools package)
    _ => {}
  }
  None
}

/// `SubsetMap[f, assoc, {k1, k2, …}]` for keys (strings or `Key[k]`) and
/// positions.
fn subset_map_association(
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let [f, Expr::Association(pairs), Expr::List(keys)] = args else {
    return None;
  };
  let place = |spec: &Expr| -> Option<Result<usize, Expr>> {
    let key = match spec {
      Expr::String(_) => spec,
      Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
        &args[0]
      }
      Expr::Integer(n) => {
        let i = if *n < 0 {
          pairs.len() as i128 + n
        } else {
          n - 1
        };
        return usize::try_from(i).ok().filter(|i| *i < pairs.len()).map(Ok);
      }
      _ => return None,
    };
    Some(
      pairs
        .iter()
        .position(|(k, _)| crate::evaluator::expr_equal(k, key))
        .ok_or_else(|| key.clone()),
    )
  };
  let places: Vec<Result<usize, Expr>> =
    keys.iter().map(place).collect::<Option<_>>()?;
  let subset: Vec<Expr> = places
    .iter()
    .map(|place| match place {
      Ok(i) => pairs[*i].1.clone(),
      Err(key) => call(
        "Missing",
        vec![Expr::String("KeyAbsent".into()), key.clone()],
      ),
    })
    .collect();
  let list = Expr::List(subset.into());
  let mapped =
    match crate::evaluator::function_application::apply_function_to_arg(
      f, &list,
    ) {
      Ok(mapped) => mapped,
      Err(e) => return Some(Err(e)),
    };
  let stays = unevaluated("SubsetMap", args);
  match &mapped {
    Expr::List(values) if values.len() == places.len() => {
      let mut result = pairs.clone();
      // (A repeated key takes the first of its values, as a position does.)
      for at in (0..places.len()).rev() {
        match &places[at] {
          Ok(i) => result[*i].1 = values[at].clone(),
          Err(_) => return Some(Ok(stays)),
        }
      }
      Some(Ok(Expr::Association(result)))
    }
    _ => {
      crate::emit_message(&crate::syntax::format_message_slots(
        "SubsetMap::newls: The function {} does not give a list of the same \
         length when applied to list {}.",
        &[f, &list],
      ));
      Some(Ok(stays))
    }
  }
}

/// Expand a `Span[start, end, step]` (the parsed form of `start ;; end ;; step`)
/// into a list of 1-based positions within a list of length `len`. Supports
/// `All` and negative endpoints (counting from the end) and an optional step.
/// Returns None for non-integer / unsupported endpoints.
fn span_to_positions(span_args: &[Expr], len: usize) -> Option<Vec<usize>> {
  let len_i = len as i128;
  let resolve = |e: Option<&Expr>, default: i128| -> Option<i128> {
    match e {
      None => Some(default),
      Some(Expr::Integer(n)) => Some(if *n < 0 { len_i + n + 1 } else { *n }),
      Some(Expr::Identifier(s)) if s == "All" => Some(default),
      _ => None,
    }
  };
  let start = resolve(span_args.first(), 1)?;
  let end = resolve(span_args.get(1), len_i)?;
  let step = match span_args.get(2) {
    None => 1,
    Some(Expr::Integer(s)) if *s != 0 => *s,
    _ => return None,
  };

  let mut positions = Vec::new();
  let mut i = start;
  if step > 0 {
    while i <= end {
      if i >= 1 && i <= len_i {
        positions.push(i as usize);
      }
      i += step;
    }
  } else {
    while i >= end {
      if i >= 1 && i <= len_i {
        positions.push(i as usize);
      }
      i += step;
    }
  }
  Some(positions)
}

/// Length of a `List` expression (children count), or `None` for non-lists.
fn list_len_expr(e: &Expr) -> Option<usize> {
  match e {
    Expr::List(items) => Some(items.len()),
    _ => None,
  }
}

/// Fetch the 1-based child of a `List` (negative counts from the end).
fn list_child(e: &Expr, one_based: i128) -> Option<Expr> {
  if let Expr::List(items) = e {
    let n = items.len() as i128;
    let idx = if one_based < 0 {
      n + one_based
    } else {
      one_based - 1
    };
    if idx >= 0 && idx < n {
      return Some(items[idx as usize].clone());
    }
  }
  None
}

/// Follow a 1-based position path into nested `List`s.
fn get_at_path(e: &Expr, path: &[i128]) -> Option<Expr> {
  let mut cur = e.clone();
  for &p in path {
    cur = list_child(&cur, p)?;
  }
  Some(cur)
}

/// Return a copy of `e` with the element at `path` replaced by `val`.
fn set_at_path(e: &Expr, path: &[i128], val: &Expr) -> Option<Expr> {
  let Some((&head, rest)) = path.split_first() else {
    return Some(val.clone());
  };
  if let Expr::List(items) = e {
    let n = items.len() as i128;
    let idx = if head < 0 { n + head } else { head - 1 };
    if idx < 0 || idx >= n {
      return None;
    }
    let mut v = items.to_vec();
    let child = set_at_path(&v[idx as usize], rest, val)?;
    v[idx as usize] = child;
    return Some(Expr::List(v.into()));
  }
  None
}

/// Resolve a SubsetMap position specification into concrete 1-based position
/// paths (see the `"SubsetMap"` dispatch arm for the accepted spec forms).
fn subsetmap_positions(subject: &Expr, spec: &Expr) -> Option<Vec<Vec<i128>>> {
  match spec {
    // `All` selects every level-1 position.
    Expr::Identifier(s) if s == "All" => {
      let n = list_len_expr(subject)? as i128;
      Some((1..=n).map(|i| vec![i]).collect())
    }
    // A Span expands to the level-1 positions it covers.
    Expr::FunctionCall { name, args: sp } if name == "Span" => {
      let n = list_len_expr(subject)?;
      Some(
        span_to_positions(sp, n)?
          .into_iter()
          .map(|i| vec![i as i128])
          .collect(),
      )
    }
    // A bare integer is a single level-1 position.
    Expr::Integer(n) => Some(vec![vec![*n]]),
    // A flat list of integers: each is a separate level-1 position. (This is
    // where SubsetMap diverges from Part/Extract, which read `{2, 4}` as one
    // deep position.)
    Expr::List(items)
      if !items.is_empty()
        && items.iter().all(|e| matches!(e, Expr::Integer(_))) =>
    {
      Some(
        items
          .iter()
          .map(|e| match e {
            Expr::Integer(n) => vec![*n],
            _ => unreachable!(),
          })
          .collect(),
      )
    }
    // A list whose entries are all lists: each inner list is one position
    // path (`{{1,1},{2,2}}` deep, `{{2},{4}}` level-1).
    Expr::List(items) if items.iter().all(|e| matches!(e, Expr::List(_))) => {
      let mut paths = Vec::with_capacity(items.len());
      for item in items {
        let Expr::List(inner) = item else {
          unreachable!()
        };
        let mut path = Vec::with_capacity(inner.len());
        for c in inner {
          match c {
            Expr::Integer(n) => path.push(*n),
            _ => return None,
          }
        }
        paths.push(path);
      }
      Some(paths)
    }
    // Any other list is a Part-style multi-level spec (e.g. `{All, 2}`).
    Expr::List(items) => expand_part_spec(subject, &items.to_vec()),
    _ => None,
  }
}

/// Expand a Part-style multi-level position spec (each level being an
/// integer, `All`, a Span, or a list of integers) into the covered position
/// paths, in row-major order.
fn expand_part_spec(
  subject: &Expr,
  level_specs: &[Expr],
) -> Option<Vec<Vec<i128>>> {
  fn indices_at(node: &Expr, spec: &Expr) -> Option<Vec<i128>> {
    let n = list_len_expr(node)? as i128;
    let clamp = |k: i128| -> Option<i128> {
      let idx = if k < 0 { n + k + 1 } else { k };
      (idx >= 1 && idx <= n).then_some(idx)
    };
    match spec {
      Expr::Identifier(s) if s == "All" => Some((1..=n).collect()),
      Expr::Integer(k) => clamp(*k).map(|i| vec![i]),
      Expr::FunctionCall { name, args: sp } if name == "Span" => Some(
        span_to_positions(sp, n as usize)?
          .into_iter()
          .map(|i| i as i128)
          .collect(),
      ),
      Expr::List(ks) => {
        let mut out = Vec::with_capacity(ks.len());
        for k in ks {
          match k {
            Expr::Integer(k) => out.push(clamp(*k)?),
            _ => return None,
          }
        }
        Some(out)
      }
      _ => None,
    }
  }
  fn recurse(
    node: &Expr,
    specs: &[Expr],
    prefix: &mut Vec<i128>,
    out: &mut Vec<Vec<i128>>,
  ) -> Option<()> {
    let Some((first, rest)) = specs.split_first() else {
      out.push(prefix.clone());
      return Some(());
    };
    for i in indices_at(node, first)? {
      let child = list_child(node, i)?;
      prefix.push(i);
      recurse(&child, rest, prefix, out)?;
      prefix.pop();
    }
    Some(())
  }
  let mut out = Vec::new();
  recurse(subject, level_specs, &mut Vec::new(), &mut out)?;
  Some(out)
}

use crate::functions::math_ast::lcm_i128;

/// If `expr` is `Cycles[{{...}, {...}, ...}]` with all-integer cycles,
/// return each cycle as `Vec<i128>`. Returns `None` for any other shape
/// so callers can fall through to list-form handling.
/// The cycles of a valid `Cycles[{…}]` permutation (`PermutationCyclesQ`):
/// positive integer points, none repeated. Anything else is None.
pub fn valid_cycles(expr: &Expr) -> Option<Vec<Vec<i128>>> {
  let cycles = cycles_arg(expr)?;
  let mut seen = std::collections::HashSet::new();
  cycles
    .iter()
    .flatten()
    .all(|&v| v >= 1 && seen.insert(v))
    .then_some(cycles)
}

fn cycles_arg(expr: &Expr) -> Option<Vec<Vec<i128>>> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  if name != "Cycles" || args.len() != 1 {
    return None;
  }
  let Expr::List(cycles) = &args[0] else {
    return None;
  };
  let mut result = Vec::with_capacity(cycles.len());
  for cycle in cycles {
    let Expr::List(items) = cycle else {
      return None;
    };
    let mut nums = Vec::with_capacity(items.len());
    for item in items {
      if let Expr::Integer(n) = item {
        nums.push(*n);
      } else {
        return None;
      }
    }
    result.push(nums);
  }
  Some(result)
}

fn array_pad_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let arr = &args[0];
  let pad_val = if args.len() >= 3 {
    args[2].clone()
  } else {
    Expr::Integer(0)
  };
  let unevaluated = || unevaluated("ArrayPad", args);
  if matches!(&pad_val, Expr::String(s) if s == "Extrapolated") {
    return Ok(array_pad_extrapolated(args)?.unwrap_or_else(unevaluated));
  }
  // Named padding schemes: the array is extended along each padded
  // dimension by indexing back into it — "Periodic" (or "Cyclic") wraps
  // around, "Reflected" mirrors about the edge element, "Reversed" mirrors
  // including it, "Fixed" repeats the edge element.
  if let Expr::String(scheme) = &pad_val
    && matches!(
      scheme.as_str(),
      "Periodic" | "Cyclic" | "Reflected" | "Reversed" | "Fixed"
    )
  {
    let rank = match crate::evaluator::evaluate_function_call_ast(
      "ArrayDepth",
      std::slice::from_ref(arr),
    ) {
      Ok(Expr::Integer(r)) if r >= 1 => r as usize,
      _ => return Ok(unevaluated()),
    };
    let pair = |e: &Expr| match e {
      Expr::Integer(n) => Some((*n, *n)),
      Expr::List(lr) if lr.len() == 2 => match (&lr[0], &lr[1]) {
        (Expr::Integer(l), Expr::Integer(r)) => Some((*l, *r)),
        _ => None,
      },
      Expr::List(one) if one.len() == 1 => match &one[0] {
        Expr::Integer(n) => Some((*n, *n)),
        _ => None,
      },
      _ => None,
    };
    let specs: Vec<(i128, i128)> = match &args[1] {
      Expr::List(items)
        if !items.is_empty()
          && items.iter().all(|i| matches!(i, Expr::List(_))) =>
      {
        match items.iter().map(pair).collect::<Option<Vec<_>>>() {
          Some(v) => v,
          None => return Ok(unevaluated()),
        }
      }
      other => match pair(other) {
        Some(p) => vec![p; rank],
        None => return Ok(unevaluated()),
      },
    };
    fn pad(e: &Expr, specs: &[(i128, i128)], scheme: &str) -> Option<Expr> {
      let Some(&(left, right)) = specs.first() else {
        return Some(e.clone());
      };
      let Expr::List(items) = e else {
        return Some(e.clone());
      };
      let inner: Vec<Expr> = items
        .iter()
        .map(|i| pad(i, &specs[1..], scheme))
        .collect::<Option<_>>()?;
      let len = inner.len() as i128;
      if len == 0 || left.min(0) + len + right.min(0) < 0 {
        return None;
      }
      let index = |v: i128| -> i128 {
        match scheme {
          "Periodic" | "Cyclic" => v.rem_euclid(len),
          "Fixed" => v.clamp(0, len - 1),
          "Reversed" => {
            let j = v.rem_euclid(2 * len);
            if j < len { j } else { 2 * len - 1 - j }
          }
          _ if len == 1 => 0,
          _ => {
            let period = 2 * (len - 1);
            let j = v.rem_euclid(period);
            if j < len { j } else { period - j }
          }
        }
      };
      let out: Vec<Expr> = (0..left + len + right)
        .map(|p| inner[index(p - left) as usize].clone())
        .collect();
      Some(Expr::List(out.into()))
    }
    return Ok(pad(arr, &specs, scheme).unwrap_or_else(unevaluated));
  }
  // Try per-dimension form: {{m1, n1}, {m2, n2}, ...} or {{m1}, {m2}, ...}
  // where the spec list has length equal to the array's rank.
  if let Expr::List(spec_items) = &args[1]
    && spec_items.iter().all(|s| matches!(s, Expr::List(_)))
    && !spec_items.is_empty()
  {
    let mut per_dim: Vec<(i128, i128)> = Vec::with_capacity(spec_items.len());
    for s in spec_items {
      let Expr::List(inner) = s else {
        return Ok(unevaluated());
      };
      let pair = match inner.len() {
        1 => match &inner[0] {
          Expr::Integer(n) => (*n, *n),
          _ => return Ok(unevaluated()),
        },
        2 => match (&inner[0], &inner[1]) {
          (Expr::Integer(l), Expr::Integer(r)) => (*l, *r),
          _ => return Ok(unevaluated()),
        },
        _ => return Ok(unevaluated()),
      };
      per_dim.push(pair);
    }
    return pad_array_per_dim(arr, &per_dim, &pad_val);
  }

  // Parse padding spec: integer n or {left, right}
  let (left, right) = match &args[1] {
    Expr::Integer(n) => {
      let n = *n;
      (n, n)
    }
    Expr::List(items) if items.len() == 2 => {
      let l = match &items[0] {
        Expr::Integer(n) => *n,
        _ => return Ok(unevaluated()),
      };
      let r = match &items[1] {
        Expr::Integer(n) => *n,
        _ => return Ok(unevaluated()),
      };
      (l, r)
    }
    _ => return Ok(unevaluated()),
  };

  // A ragged list is padded only as deep as it is a full array: as a
  // vector, its rows left as they are ({{1, 2}, {3}} → {0, {1, 2}, {3}, 0}).
  if let Expr::List(items) = arr
    && items.iter().any(|i| matches!(i, Expr::List(_)))
    && left >= 0
    && right >= 0
    && !matches!(pad_val, Expr::List(_))
    && matches!(
      crate::evaluator::evaluate_function_call_ast(
        "ArrayDepth",
        std::slice::from_ref(arr),
      ),
      Ok(Expr::Integer(1))
    )
  {
    let mut padded = vec![pad_val.clone(); left as usize];
    padded.extend(items.iter().cloned());
    padded.extend(std::iter::repeat_n(pad_val.clone(), right as usize));
    return Ok(Expr::List(padded.into()));
  }

  pad_array(arr, left, right, &pad_val)
}

/// ArrayPad[list, n | {left, right}, "Extrapolated"(, InterpolationOrder ->
/// k)] for a one-dimensional list: each side continues the polynomial of
/// degree k (default 1, Infinity for all points) through the k + 1 elements
/// nearest to it. `None` for anything else.
fn array_pad_extrapolated(
  args: &[Expr],
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::List(items) = &args[0] else {
    return Ok(None);
  };
  if items.is_empty() || items.iter().any(|i| matches!(i, Expr::List(_))) {
    return Ok(None);
  }
  let (left, right) = match &args[1] {
    Expr::Integer(n) => (*n, *n),
    Expr::List(lr) if lr.len() == 2 => match (&lr[0], &lr[1]) {
      (Expr::Integer(l), Expr::Integer(r)) => (*l, *r),
      _ => return Ok(None),
    },
    Expr::List(one) if one.len() == 1 => match &one[0] {
      Expr::Integer(n) => (*n, *n),
      _ => return Ok(None),
    },
    _ => return Ok(None),
  };
  let len = items.len() as i128;
  let order = match args
    .get(3)
    .and_then(crate::functions::expr_form::rule_parts)
  {
    None => 1,
    Some((_, Expr::Integer(k), _)) if *k >= 0 => *k,
    Some((_, Expr::Identifier(i), _)) if i == "Infinity" => len - 1,
    Some(_) => return Ok(None),
  }
  .min(len - 1);
  // The interpolating polynomial through (t_j, y_j) at t, by Lagrange's
  // formula with exact weights.
  let extrapolate =
    |points: &[(i128, Expr)], t: i128| -> Result<Expr, InterpreterError> {
      let terms: Vec<Expr> = points
        .iter()
        .map(|(tj, yj)| {
          let (mut num, mut den) = (1i128, 1i128);
          for (tm, _) in points {
            if tm != tj {
              num *= t - tm;
              den *= tj - tm;
            }
          }
          times2(make_rational_expr(num, den), yj.clone())
        })
        .collect();
      evaluate_expr_to_expr(&call1("Expand", plus(terms)))
    };
  let k = order as usize;
  let first: Vec<(i128, Expr)> = items[..=k]
    .iter()
    .enumerate()
    .map(|(j, y)| (j as i128, y.clone()))
    .collect();
  let last: Vec<(i128, Expr)> = items[items.len() - 1 - k..]
    .iter()
    .enumerate()
    .map(|(j, y)| (len - 1 - k as i128 + j as i128, y.clone()))
    .collect();
  // A negative amount takes elements away.
  if left.min(0) + len + right.min(0) < 0 {
    return Ok(None);
  }
  let mut out = Vec::new();
  for t in -left..len + right {
    out.push(if t < 0 {
      extrapolate(&first, t)?
    } else if t < len {
      items[t as usize].clone()
    } else {
      extrapolate(&last, t)?
    });
  }
  Ok(Some(Expr::List(out.into())))
}

fn make_rational_expr(num: i128, den: i128) -> Expr {
  call("Rational", vec![Expr::Integer(num), Expr::Integer(den)])
}

/// Apply `(left, right)` padding per outer dimension. `per_dim[0]` pads the
/// outermost dim; remaining entries pad inner dims. If the spec is shorter
/// than the array's rank, inner dims are left unchanged.
fn pad_array_per_dim(
  arr: &Expr,
  per_dim: &[(i128, i128)],
  pad_val: &Expr,
) -> Result<Expr, InterpreterError> {
  if per_dim.is_empty() {
    return Ok(arr.clone());
  }
  let (left, right) = per_dim[0];
  let rest = &per_dim[1..];

  let Expr::List(items) = arr else {
    return Ok(arr.clone());
  };

  // First recursively pad each child along the remaining dimensions.
  let mut padded_children: Vec<Expr> = items
    .iter()
    .map(|item| pad_array_per_dim(item, rest, pad_val))
    .collect::<Result<Vec<_>, _>>()?;

  // Build a pad element for this dimension: a fully-zero block with the
  // shape of one padded child.
  let pad_block = if let Some(first) = padded_children.first() {
    zero_block_like(first, pad_val)
  } else {
    pad_val.clone()
  };

  // Add or trim entries at the front.
  if left >= 0 {
    let mut prefix: Vec<Expr> = vec![pad_block.clone(); left as usize];
    prefix.append(&mut padded_children);
    padded_children = prefix;
  } else {
    let trim = (-left) as usize;
    if trim < padded_children.len() {
      padded_children = padded_children[trim..].to_vec();
    } else {
      padded_children = vec![];
    }
  }

  // Add or trim entries at the back.
  if right >= 0 {
    for _ in 0..right {
      padded_children.push(pad_block.clone());
    }
  } else {
    let trim = (-right) as usize;
    if trim < padded_children.len() {
      padded_children.truncate(padded_children.len() - trim);
    } else {
      padded_children = vec![];
    }
  }

  Ok(Expr::List(padded_children.into()))
}

/// Build an Expr with the same nested-List shape as `template`, filled with `pad_val`.
fn zero_block_like(template: &Expr, pad_val: &Expr) -> Expr {
  match template {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|it| zero_block_like(it, pad_val))
        .collect::<Vec<_>>()
        .into(),
    ),
    _ => pad_val.clone(),
  }
}

fn pad_array(
  arr: &Expr,
  left: i128,
  right: i128,
  pad_val: &Expr,
) -> Result<Expr, InterpreterError> {
  match arr {
    Expr::List(items) => {
      // Check if this is a multi-dimensional array (items are lists)
      let is_nested = items.iter().all(|item| matches!(item, Expr::List(_)));

      if is_nested && !items.is_empty() {
        // Multi-dimensional: pad each sub-array, then add padding rows
        let mut padded_items: Vec<Expr> = items
          .iter()
          .map(|item| pad_array(item, left, right, pad_val))
          .collect::<Result<Vec<_>, _>>()?;

        // Figure out the width of padded sub-arrays
        let inner_len = if let Expr::List(inner) = &padded_items[0] {
          inner.len()
        } else {
          0
        };

        // Create padding row
        let pad_row = Expr::List(vec![pad_val.clone(); inner_len].into());

        // Add/remove rows at top and bottom
        if left >= 0 {
          let mut prefix = vec![pad_row.clone(); left as usize];
          prefix.append(&mut padded_items);
          padded_items = prefix;
        } else {
          let trim = (-left) as usize;
          if trim < padded_items.len() {
            padded_items = padded_items[trim..].to_vec();
          } else {
            padded_items = vec![];
          }
        }

        if right >= 0 {
          for _ in 0..right {
            padded_items.push(pad_row.clone());
          }
        } else {
          let trim = (-right) as usize;
          if trim < padded_items.len() {
            padded_items.truncate(padded_items.len() - trim);
          } else {
            padded_items = vec![];
          }
        }

        Ok(Expr::List(padded_items.into()))
      } else {
        // 1D array
        let mut result = items.clone();

        if left >= 0 {
          let mut prefix: Vec<Expr> = vec![pad_val.clone(); left as usize];
          prefix.extend(result.iter().cloned());
          result = prefix.into();
        } else {
          let trim = (-left) as usize;
          if trim < result.len() {
            result = result.slice(trim..);
          } else {
            result = crate::ExprList::new();
          }
        }

        if right >= 0 {
          for _ in 0..right {
            result.push(pad_val.clone());
          }
        } else {
          let trim = (-right) as usize;
          let cur_len = result.len();
          if trim < cur_len {
            result.truncate(cur_len - trim);
          } else {
            result = crate::ExprList::new();
          }
        }

        Ok(Expr::List(result))
      }
    }
    _ => Ok(call1("ArrayPad", arr.clone())),
  }
}

/// Convert Associations to Lists of rules within an expression.
/// Recurses into FunctionCall args and List items but not into Rule values,
/// matching Wolfram's Normal behavior.
/// The head-name string of `expr` for `Normal[expr, h]` matching.
fn normal_head_name(expr: &Expr) -> &str {
  match expr {
    Expr::Association(_) => "Association",
    Expr::List(_) => "List",
    Expr::FunctionCall { name, .. } => name,
    _ => "",
  }
}

/// Extract the requested head name(s) from the second argument of
/// `Normal[expr, h]`: either a single symbol or a list of symbols.
fn normal_head_spec_names(spec: &Expr) -> Vec<String> {
  match spec {
    Expr::List(items) => items
      .iter()
      .filter_map(|x| match x {
        Expr::Identifier(n) => Some(n.clone()),
        _ => None,
      })
      .collect(),
    Expr::Identifier(n) => vec![n.clone()],
    _ => Vec::new(),
  }
}

/// Shallowly normalize a matched object: an Association becomes its list of
/// rules (values untouched) and a SparseArray/NumericArray/ByteArray unwraps
/// to its dense/list payload. Other heads are returned unchanged.
fn normal_shallow(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, .. } if name == "SeriesData" => {
      crate::evaluator::evaluate_function_call_ast(
        "Normal",
        std::slice::from_ref(expr),
      )
      .unwrap_or_else(|_| expr.clone())
    }
    Expr::Association(pairs) => {
      let rules: Vec<Expr> = pairs
        .iter()
        .map(|(k, v)| match v {
          Expr::RuleDelayed {
            pattern,
            replacement,
          } if crate::syntax::assoc_marker_matches(k, pattern) => {
            rule_delayed_expr(k.clone(), *replacement.clone())
          }
          _ => rule_expr(k.clone(), v.clone()),
        })
        .collect();
      Expr::List(rules.into())
    }
    Expr::FunctionCall { name, args } if name == "Association" => {
      Expr::List(args.clone())
    }
    Expr::FunctionCall { name, args } if name == "SparseArray" => {
      list_helpers_ast::sparse_array_ast(args).unwrap_or_else(|_| expr.clone())
    }
    Expr::FunctionCall { name, args }
      if (name == "NumericArray" || name == "ByteArray") && args.len() == 1 =>
    {
      normal_convert_associations(&args[0])
    }
    _ => expr.clone(),
  }
}

/// `Normal[expr, heads]` — recursively normalize only objects whose head is in
/// `heads`. A matched object is converted shallowly (its contents are not
/// re-processed); otherwise recursion descends into List elements and ordinary
/// (non-hold) function arguments but not into the values of an unmatched
/// Association.
fn normal_with_heads(expr: &Expr, heads: &[String]) -> Expr {
  if heads.iter().any(|h| h == normal_head_name(expr)) {
    return normal_shallow(expr);
  }
  let is_hold = |name: &str| {
    matches!(
      name,
      "Hold"
        | "HoldForm"
        | "HoldComplete"
        | "HoldCompleteForm"
        | "HoldPattern"
        | "HoldAllComplete"
    )
  };
  match expr {
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|e| normal_with_heads(e, heads))
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::FunctionCall { name, args } if !is_hold(name) => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|e| normal_with_heads(e, heads))
        .collect::<Vec<_>>()
        .into(),
    },
    _ => expr.clone(),
  }
}

fn normal_convert_associations(expr: &Expr) -> Expr {
  match expr {
    Expr::Association(pairs) => {
      // See `Normal` dispatch: `RuleDelayed{pattern==key, replacement}` is the
      // marker for an originally-delayed entry.
      let rules: Vec<Expr> = pairs
        .iter()
        .map(|(k, v)| match v {
          Expr::RuleDelayed {
            pattern,
            replacement,
          } if crate::syntax::assoc_marker_matches(k, pattern) => {
            rule_delayed_expr(k.clone(), *replacement.clone())
          }
          _ => rule_expr(k.clone(), v.clone()),
        })
        .collect();
      Expr::List(rules.into())
    }
    Expr::FunctionCall { name, args } if name == "Association" => {
      Expr::List(args.clone())
    }
    // NumericArray / ByteArray unwrap to their underlying list payload.
    Expr::FunctionCall { name, args }
      if (name == "NumericArray" || name == "ByteArray") && args.len() == 1 =>
    {
      normal_convert_associations(&args[0])
    }
    // A SparseArray nested inside a container densifies, then we keep recursing
    // (Normal acts at all levels, so `Normal[{SparseArray[..], ..}]` returns a
    // list of dense lists — e.g. Normal[CoefficientArrays[...]]).
    // Only an evaluated SparseArray object densifies: a failed construction
    // (`SparseArray[{0 -> 1}, 2]`) "densifies" to itself, and recursing on
    // that never ends.
    Expr::FunctionCall { name, args }
      if name == "SparseArray"
        && list_helpers_ast::is_sparse_array_object(expr) =>
    {
      match list_helpers_ast::sparse_array_ast(args) {
        Ok(dense) => normal_convert_associations(&dense),
        Err(_) => Expr::FunctionCall {
          name: name.clone(),
          args: args.iter().map(normal_convert_associations).collect(),
        },
      }
    }
    // A nested SeriesData collapses to its polynomial via the full Normal path.
    Expr::FunctionCall { name, args }
      if name == "SeriesData" && args.len() == 6 =>
    {
      let normalized = call1("Normal", expr.clone());
      match evaluate_expr_to_expr(&normalized) {
        Ok(r) if expr_to_string(&r) != expr_to_string(expr) => {
          normal_convert_associations(&r)
        }
        _ => expr.clone(),
      }
    }
    // A nested GraphicsComplex resolves its point indices, so
    // `Normal[Graphics[GraphicsComplex[…]]]` holds plain primitives.
    Expr::FunctionCall { name, args }
      if name == "GraphicsComplex"
        && args.len() >= 2
        && matches!(args[0], Expr::List(_)) =>
    {
      let Expr::List(pts) = &args[0] else {
        unreachable!()
      };
      crate::functions::graphics::graphics_complex_to_normal_form(
        pts,
        &args[1],
        &args[2..],
      )
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(normal_convert_associations).collect(),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(normal_convert_associations).collect())
    }
    // A rendered plot normalizes its symbolic structure (which is what
    // `Cases`/`Part` look into) and keeps its rendering.
    Expr::Graphics {
      structure: Some(structure),
      ..
    } => {
      let mut result = expr.clone();
      if let Expr::Graphics {
        structure: Some(slot),
        ..
      } = &mut result
      {
        **slot = normal_convert_associations(structure);
      }
      result
    }
    _ => expr.clone(),
  }
}

/// ArrayFlatten[{{block11, block12, ...}, {block21, ...}, ...}]
/// Combines a matrix of sub-matrices (blocks) into a single matrix.
/// Scalar entries (e.g. 0) are expanded to zero/constant matrices
/// of the appropriate dimensions inferred from neighboring blocks.
///
/// Blocks that do not tile — two matrices of one block row with different
/// heights, or of one block column with different widths — leave the call
/// unevaluated with `ArrayFlatten::match`; a non-list emits
/// `ArrayFlatten::depth`. `call_args` is the call as written, for both.
fn array_flatten_ast(arg: &Expr, call_args: &[Expr]) -> Expr {
  let original = || unevaluated("ArrayFlatten", call_args);
  // arg should be a list of rows, where each row is a list of blocks (sub-matrices)
  let Expr::List(block_rows) = arg else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ArrayFlatten::depth: The ArrayDepth of the expression at position 1 \
       of ",
      &original(),
      " must be at least equal to the specified rank 2. (The rank is \
       given by the optional second argument, which defaults to 2.)",
    ));
    return original();
  };

  if block_rows.is_empty() {
    return Expr::List(vec![].into());
  }

  // First, determine the grid dimensions (number of block rows and columns)
  let n_block_rows = block_rows.len();
  let mut n_block_cols = 0;

  // Collect all blocks as raw expressions in a 2D grid
  let mut block_grid: Vec<Vec<&Expr>> = Vec::new();
  for block_row in block_rows {
    let Expr::List(blocks_in_row) = block_row else {
      return call1("ArrayFlatten", arg.clone());
    };
    if n_block_cols == 0 {
      n_block_cols = blocks_in_row.len();
    }
    block_grid.push(blocks_in_row.iter().collect());
  }

  // Helper: get the dimensions (rows, cols) of a block if it's a matrix
  fn block_dims(block: &Expr) -> Option<(usize, usize)> {
    match block {
      Expr::List(rows) => {
        if rows.is_empty() {
          return Some((0, 0));
        }
        match &rows[0] {
          Expr::List(cols) => Some((rows.len(), cols.len())),
          _ => None, // 1D list, not a matrix block
        }
      }
      _ => None, // Scalar
    }
  }

  // Determine the row height for each block-row and column width
  // for each block-column by scanning actual matrix blocks.
  let mut row_heights: Vec<Option<usize>> = vec![None; n_block_rows];
  let mut col_widths: Vec<Option<usize>> = vec![None; n_block_cols];

  let mismatch = |k: usize, index: usize| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text("ArrayFlatten::match: ".to_string()),
      crate::syntax::MessagePiece::Expr(&original()),
      crate::syntax::MessagePiece::Text(format!(
        " fails the matching condition for ArrayFlatten[a,n]: if b = a[[i_1,i_2,...,i_n]], c = a[[j_1,j_2,...,j_n]], Head[a] == Head[b] == Head[c], Length[Dimensions[b]] >= n, Length[Dimensions[c]] >= n and i_k = j_k, then Dimensions[b][[k]] must equal Dimensions[c][[k]]. Here the condition fails for k = {k} and i_k = j_k = {index}."
      )),
    ]));
    original()
  };
  for (i, row) in block_grid.iter().enumerate() {
    for (j, block) in row.iter().enumerate() {
      if let Some((h, w)) = block_dims(block) {
        if *row_heights[i].get_or_insert(h) != h {
          return mismatch(1, i + 1);
        }
        if j < n_block_cols && *col_widths[j].get_or_insert(w) != w {
          return mismatch(2, j + 1);
        }
      }
    }
  }

  // Default any undetermined dimension to 1
  let row_heights: Vec<usize> =
    row_heights.into_iter().map(|h| h.unwrap_or(1)).collect();
  let col_widths: Vec<usize> =
    col_widths.into_iter().map(|w| w.unwrap_or(1)).collect();

  // Parse each block into a matrix, expanding scalars to the
  // appropriate size
  let mut all_block_rows: Vec<Vec<Vec<Vec<Expr>>>> = Vec::new();

  for (i, row) in block_grid.iter().enumerate() {
    let mut parsed_blocks: Vec<Vec<Vec<Expr>>> = Vec::new();
    for (j, block) in row.iter().enumerate() {
      let matrix = match block {
        // (A vector is no block: it fills its place as a scalar does.)
        Expr::List(rows) if block_dims(block).is_some() => {
          let mut m: Vec<Vec<Expr>> = Vec::new();
          for r in rows {
            match r {
              Expr::List(cols) => m.push(cols.to_vec()),
              other => m.push(vec![other.clone()]),
            }
          }
          m
        }
        // Scalar: expand to a matrix of the right size filled
        // with this value (commonly 0)
        scalar => {
          let h = row_heights[i];
          let w = col_widths[j];
          vec![vec![(*scalar).clone(); w]; h]
        }
      };
      parsed_blocks.push(matrix);
    }
    all_block_rows.push(parsed_blocks);
  }

  // Build the result matrix by combining blocks
  let mut result: Vec<Vec<Expr>> = Vec::new();

  for block_row in &all_block_rows {
    if block_row.is_empty() {
      continue;
    }
    // Number of rows in this block-row (determined by first block)
    let n_rows = block_row[0].len();

    for r in 0..n_rows {
      let mut result_row: Vec<Expr> = Vec::new();
      for block in block_row {
        if r < block.len() {
          result_row.extend_from_slice(&block[r]);
        }
      }
      result.push(result_row);
    }
  }

  Expr::List(result.into_iter().map(|v| Expr::List(v.into())).collect())
}

thread_local! {
  /// The `DistanceFunction` in force for the `Nearest` call being evaluated.
  static NEAREST_DISTANCE_FUNCTION: std::cell::RefCell<Option<Expr>> =
    const { std::cell::RefCell::new(None) };
}

/// Distance between two expressions. Falls back to absolute scalar difference
/// and, for equal-length numeric lists, the Euclidean norm.
fn nearest_distance(a: &Expr, b: &Expr) -> Option<f64> {
  // A DistanceFunction replaces the built-in metric entirely.
  if let Some(f) = NEAREST_DISTANCE_FUNCTION.with(|slot| slot.borrow().clone())
  {
    let value = list_helpers_ast::apply_func_to_two_args(&f, a, b).ok()?;
    return expr_to_f64(&crate::evaluator::evaluate_expr_to_expr(&value).ok()?);
  }
  // Colors compare via Euclidean distance on their RGB triple.
  // `GrayLevel[g]` is treated as `RGBColor[g, g, g]`. Mixed
  // RGBColor↔GrayLevel comparisons work because both lift to a
  // 3-element float vector.
  if let (Some(ra), Some(rb)) = (color_to_rgb(a), color_to_rgb(b)) {
    let mut sum = 0.0;
    for (x, y) in ra.iter().zip(rb.iter()) {
      let dx = x - y;
      sum += dx * dx;
    }
    return Some(sum.sqrt());
  }
  match (a, b) {
    (Expr::List(va), Expr::List(vb)) if va.len() == vb.len() => {
      let mut sum = 0.0;
      for (x, y) in va.iter().zip(vb.iter()) {
        // Exact coordinates such as `1/Sqrt[2]` (from `CirclePoints`) are
        // measured by their numeric value, as scalars are.
        let real = |e: &Expr| {
          expr_to_f64(e).or_else(|| {
            crate::functions::math_ast::numeric_utils::try_eval_to_f64(e)
          })
        };
        let dx = real(x)? - real(y)?;
        sum += dx * dx;
      }
      Some(sum.sqrt())
    }
    // Strings compare via EditDistance (Wolfram's default string metric).
    (Expr::String(x), Expr::String(y)) => {
      Some(crate::functions::string_ast::levenshtein_str(x, y) as f64)
    }
    _ => {
      if let (Some(av), Some(bv)) = (expr_to_f64(a), expr_to_f64(b)) {
        return Some((av - bv).abs());
      }
      // Complex numbers are as far apart as their difference is long.
      let complex = |e: &Expr| {
        crate::functions::math_ast::numeric_utils::try_extract_complex_f64(e)
          .or_else(|| expr_to_f64(e).map(|x| (x, 0.0)))
      };
      let ((ar, ai), (br, bi)) = (complex(a)?, complex(b)?);
      Some((ar - br).hypot(ai - bi))
    }
  }
}

/// Lift a color expression to a 3-element RGB float vector.
/// Recognizes `RGBColor[r, g, b]`, `RGBColor[r, g, b, a]` (alpha
/// dropped), and `GrayLevel[g]` (mapped to `[g, g, g]`).
fn color_to_rgb(e: &Expr) -> Option<[f64; 3]> {
  if let Expr::FunctionCall { name, args } = e {
    if name == "RGBColor" && (args.len() == 3 || args.len() == 4) {
      let r = expr_to_f64(&args[0])?;
      let g = expr_to_f64(&args[1])?;
      let b = expr_to_f64(&args[2])?;
      return Some([r, g, b]);
    }
    if name == "GrayLevel" && (args.len() == 1 || args.len() == 2) {
      let g = expr_to_f64(&args[0])?;
      return Some([g, g, g]);
    }
  }
  None
}

/// Split `Nearest`'s trailing options off its positional arguments. Only the
/// slots past the data and the target can hold one: the data itself may be a
/// `points -> labels` rule, and the count spec is an integer, `All`, or a
/// two-element list — never a rule.
fn split_nearest_options(args: &[Expr]) -> (Vec<Expr>, Vec<Expr>) {
  let is_rule = |e: &Expr| {
    matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. })
      || matches!(e, Expr::FunctionCall { name, args }
        if (name == "Rule" || name == "RuleDelayed") && args.len() == 2)
  };
  let mut positional = Vec::with_capacity(args.len());
  let mut options = Vec::new();
  for (i, arg) in args.iter().enumerate() {
    let option = i >= 2
      && match arg {
        Expr::List(items) => !items.is_empty() && items.iter().all(&is_rule),
        other => is_rule(other),
      };
    if option {
      match arg {
        Expr::List(items) => options.extend(items.iter().cloned()),
        other => options.push(other.clone()),
      }
    } else {
      positional.push(arg.clone());
    }
  }
  (positional, options)
}

/// The `DistanceFunction` setting of a `Nearest` call, if it names one.
fn distance_function_option(options: &[Expr]) -> Option<Expr> {
  options.iter().find_map(|opt| {
    let (pattern, replacement) = match opt {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref()),
      Expr::FunctionCall { name, args }
        if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
      {
        (&args[0], &args[1])
      }
      _ => return None,
    };
    if !matches!(pattern, Expr::Identifier(n) if n == "DistanceFunction") {
      return None;
    }
    match replacement {
      Expr::Identifier(s) if s == "Automatic" => None,
      other => Some(other.clone()),
    }
  })
}

/// Nearest[list, x] - find elements of list nearest to x
/// Nearest[list, x, n] - find n nearest elements
/// Nearest[points -> values, x] - return the labels whose points are closest
///
/// `DistanceFunction -> f` measures with `f[element, target]` instead of the
/// built-in metric, which is what lets a named metric (`ManhattanDistance`),
/// a pure function, or `EditDistance` on strings choose the neighbor. The
/// remaining options are accepted and ignored.
fn nearest_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (positional, options) = split_nearest_options(args);
  let distance_function = distance_function_option(&options);
  if !options.is_empty() {
    if positional.len() < 2 {
      return Ok(unevaluated("Nearest", args));
    }
    // Re-enter without the options, carrying the metric through a thread-local
    // so every recursive path (per-target threading, the label views) uses it.
    return NEAREST_DISTANCE_FUNCTION.with(|slot| {
      let previous = slot.replace(distance_function);
      let result = nearest_ast(&positional);
      slot.replace(previous);
      result
    });
  }
  // Data that is not a list of points — including an empty list, which is
  // unusable rather than "nothing is near" — is reported and stood down on.
  // Woxi used to answer `{}` for the empty case and stay silent for the rest.
  let usable = match &args[0] {
    Expr::List(v) => !v.is_empty(),
    Expr::Rule { pattern, .. } => {
      matches!(pattern.as_ref(), Expr::List(v) if !v.is_empty())
    }
    _ => false,
  };
  if !usable {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Nearest::near1: ",
      &args[0],
      " is neither a list of real points nor a valid list \
       of rules.",
    ));
    return Ok(unevaluated("Nearest", args));
  }
  // View modes for the Rule form `points -> "Index" | "Distance" | "Element"`.
  #[derive(Clone, Copy, PartialEq)]
  enum View {
    Items,
    Index,
    Distance,
    Element,
  }
  fn prop_view(s: &str) -> Option<View> {
    match s {
      "Index" => Some(View::Index),
      "Distance" => Some(View::Distance),
      "Element" => Some(View::Element),
      _ => None,
    }
  }
  let mut view = View::Items;
  // When the Rule's RHS is a list of property names (e.g. {"Element",
  // "Index"}), each result becomes a list of those properties.
  let mut multi_props: Option<Vec<View>> = None;
  // Rule form: Nearest[points -> labels, target]. Distances are measured on
  // the `points` list, but the result is drawn from the matching `labels`.
  let (items_owned, labels): (Vec<Expr>, Option<Vec<Expr>>) = match &args[0] {
    Expr::Rule {
      pattern,
      replacement,
    } => {
      let pts = match pattern.as_ref() {
        Expr::List(v) => v.clone(),
        _ => {
          return Ok(unevaluated("Nearest", args));
        }
      };
      // points -> Automatic: label each point by its 1-based position, so the
      // result is the indices of the nearest points (same as the "Index" view).
      if matches!(replacement.as_ref(),
        Expr::Identifier(s) | Expr::Constant(s) if s == "Automatic")
      {
        view = View::Index;
        (pts.to_vec(), None)
      } else if let Expr::String(s) = replacement.as_ref() {
        match s.as_str() {
          "Index" => {
            view = View::Index;
            (pts.to_vec(), None)
          }
          "Distance" => {
            view = View::Distance;
            (pts.to_vec(), None)
          }
          "Element" => {
            view = View::Element;
            (pts.to_vec(), None)
          }
          _ => {
            return Ok(unevaluated("Nearest", args));
          }
        }
      } else if let Expr::List(plist) = replacement.as_ref()
        && !plist.is_empty()
        && let Some(views) = plist
          .iter()
          .map(|p| match p {
            Expr::String(s) => prop_view(s),
            _ => None,
          })
          .collect::<Option<Vec<View>>>()
      {
        // points -> {prop1, prop2, …}: multi-property result.
        multi_props = Some(views);
        (pts.to_vec(), None)
      } else {
        let lbls = match replacement.as_ref() {
          Expr::List(v) if v.len() == pts.len() => v.clone(),
          _ => {
            return Ok(unevaluated("Nearest", args));
          }
        };
        (pts.to_vec(), Some(lbls.to_vec()))
      }
    }
    Expr::List(v) => {
      // `{point1 -> label1, point2 -> label2, …}` is the list-of-rules
      // form: split into separate point and label vectors. If every
      // element is a `Rule` / `RuleDelayed`, treat this as the labeled
      // form so the result is drawn from the labels rather than the
      // points themselves.
      let all_rules = !v.is_empty()
        && v
          .iter()
          .all(|e| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. }));
      if all_rules {
        let mut pts = Vec::with_capacity(v.len());
        let mut lbls = Vec::with_capacity(v.len());
        for r in v {
          match r {
            Expr::Rule {
              pattern,
              replacement,
            }
            | Expr::RuleDelayed {
              pattern,
              replacement,
            } => {
              pts.push((**pattern).clone());
              lbls.push((**replacement).clone());
            }
            _ => unreachable!(),
          }
        }
        (pts, Some(lbls))
      } else {
        (v.to_vec(), None)
      }
    }
    _ => {
      return Ok(unevaluated("Nearest", args));
    }
  };
  let items = &items_owned;

  if items.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }

  // Multi-target form: when `target` is a List and each item in it
  // produces a valid distance against `items[0]`, recurse per-target
  // and return a list of results — `Nearest[items, {t1, t2, …}]` →
  // `{Nearest[items, t1], Nearest[items, t2], …}`. This handles e.g.
  // `Nearest[{colors…}, {Orange, Gray}]` where each target is itself
  // a color. We skip this branch when `target` matches `items[0]`
  // dimensionally as a single vector (the common scalar-list case).
  // A target list nested deeper threads level by level (`f[{{x}}]` is
  // `{{f[x]}}`).
  // Whether the target is a single point is decided by its shape, not by
  // measuring it: a metric may well accept a whole list of query points
  // (`ManhattanDistance[{0, 0}, {{0, 0}, {3, 2}}]` is the matrix norm of the
  // difference) or complain about it (`ChessboardDistance::bldim`).
  fn same_shape(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
      (Expr::List(x), Expr::List(y)) => {
        x.len() == y.len()
          && x.iter().zip(y.iter()).all(|(p, q)| same_shape(p, q))
      }
      (Expr::List(_), _) | (_, Expr::List(_)) => false,
      _ => true,
    }
  }
  fn threads_over(item: &Expr, target: &Expr) -> bool {
    match target {
      Expr::List(ts) => {
        !ts.is_empty()
          && !same_shape(item, target)
          && ts.iter().all(|t| {
            (same_shape(item, t)
              && crate::quietly(|| nearest_distance(item, t)).is_some())
              || threads_over(item, t)
          })
      }
      _ => false,
    }
  }
  if let Expr::List(targets) = &args[1]
    && threads_over(&items[0], &args[1])
  {
    let mut sub_args = args.to_vec();
    let mut results = Vec::with_capacity(targets.len());
    for t in targets {
      sub_args[1] = t.clone();
      results.push(nearest_ast(&sub_args)?);
    }
    return Ok(Expr::List(results.into()));
  }

  let target = &args[1];

  // Parse the optional third argument. Accepts:
  //   n            — up to n closest elements
  //   All          — all elements, sorted by distance
  //   {n, r}       — up to n elements within radius r
  //   {All, r}     — all elements within radius r
  let (n, radius) = if args.len() >= 3 {
    match &args[2] {
      Expr::Integer(k) => (Some(*k as usize), None),
      Expr::Identifier(s) if s == "All" || s == "Infinity" => (None, None),
      Expr::List(pair) if pair.len() == 2 => {
        let count = match &pair[0] {
          Expr::Integer(k) if *k >= 1 => Some(*k as usize),
          Expr::Identifier(s) if s == "All" || s == "Infinity" => None,
          _ => {
            return Ok(unevaluated("Nearest", args));
          }
        };
        let r = match expr_to_f64(&pair[1]) {
          Some(r) if r >= 0.0 => r,
          _ => {
            return Ok(unevaluated("Nearest", args));
          }
        };
        (count, Some(r))
      }
      _ => {
        return Ok(unevaluated("Nearest", args));
      }
    }
  } else {
    (Some(1), None) // default is just the single closest (and ties)
  };

  // Compute distance for each element (scalar or equal-length vector)
  let mut distances: Vec<(usize, f64)> = items
    .iter()
    .enumerate()
    .filter_map(|(i, item)| nearest_distance(item, target).map(|d| (i, d)))
    .collect();

  if distances.is_empty() {
    return Ok(unevaluated("Nearest", args));
  }

  // Sort by distance, then by original order for ties
  distances
    .sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

  // Apply the radius filter first, then the count limit.
  let filtered: Vec<&(usize, f64)> = match radius {
    Some(r) => distances
      .iter()
      .take_while(|(_, d)| *d <= r + 1e-15)
      .collect(),
    None => distances.iter().collect(),
  };

  let pick_single = |v: View, i: usize, d: f64| -> Expr {
    match v {
      View::Index => Expr::Integer((i + 1) as i128),
      View::Distance => Expr::Real(d),
      View::Element => items[i].clone(),
      View::Items => match &labels {
        Some(l) => l[i].clone(),
        None => items[i].clone(),
      },
    }
  };
  let pick = |i: usize, d: f64| -> Expr {
    match &multi_props {
      Some(views) => {
        Expr::List(views.iter().map(|v| pick_single(*v, i, d)).collect())
      }
      None => pick_single(view, i, d),
    }
  };

  match (args.len() >= 3, n) {
    // Bare 2-arg Nearest: return the tied-for-closest group. Only an exact
    // tie counts (wolframscript: `Nearest[{0.1, 0.3}, 0.2]` is `{0.3}`, the
    // machine distances differing in the last bit).
    (false, _) => {
      let min_dist = filtered[0].1;
      let result: Vec<Expr> = filtered
        .iter()
        .take_while(|(_, d)| *d == min_dist)
        .map(|(i, d)| pick(*i, *d))
        .collect();
      Ok(Expr::List(result.into()))
    }
    // Count limit provided (possibly together with a radius).
    (true, Some(k)) => {
      let result: Vec<Expr> =
        filtered.iter().take(k).map(|(i, d)| pick(*i, *d)).collect();
      Ok(Expr::List(result.into()))
    }
    // `All` (possibly together with a radius): keep everything that passed
    // the radius filter.
    (true, None) => {
      let result: Vec<Expr> =
        filtered.iter().map(|(i, d)| pick(*i, *d)).collect();
      Ok(Expr::List(result.into()))
    }
  }
}

/// Try to convert an Expr to f64 for distance computation
use crate::functions::math_ast::expr_to_f64;

fn array_reshape_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A SparseArray input is reshaped by its dense elements, not its internal
  // representation, so densify it via Normal first. The reshaped result is
  // re-wrapped as a SparseArray below to match wolframscript's head.
  let is_sparse = list_helpers_ast::is_sparse_array_object(&args[0]);
  if !is_sparse && !matches!(&args[0], Expr::List(_)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ArrayReshape::listrp: List, SparseArray object or structured array expected at position 1 in ",
      &unevaluated("ArrayReshape", args),
      ".",
    ));
    return Ok(unevaluated("ArrayReshape", args));
  }
  // The dimensions are one non-negative integer or a list of them. A zero
  // dimension is valid: the reshaped array has an empty axis there
  // (ArrayReshape[src, {2, 0}] = {{}, {}}).
  let dims: Option<Vec<usize>> = match &args[1] {
    Expr::Integer(n) if *n >= 0 => Some(vec![*n as usize]),
    Expr::List(items) => items
      .iter()
      .map(|item| match item {
        Expr::Integer(n) if *n >= 0 => Some(*n as usize),
        _ => None,
      })
      .collect(),
    _ => None,
  };
  let Some(dims) = dims else {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("ArrayReshape::ilsmn: Single or list of non-negative machine-sized integers expected at position ".to_string()),
crate::syntax::MessagePiece::Expr(&args[1]),
crate::syntax::MessagePiece::Text(" of ".to_string()),
crate::syntax::MessagePiece::Expr(&unevaluated("ArrayReshape", args)),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
    return Ok(unevaluated("ArrayReshape", args));
  };
  let source = if is_sparse {
    crate::evaluator::evaluate_function_call_ast("Normal", &[args[0].clone()])?
  } else {
    args[0].clone()
  };
  // Flatten the input list
  let flat = flatten_to_vec(&source);

  // Optional padding: a scalar or a list of elements to cycle through.
  // `ArrayReshape[list, dims, pad]` fills trailing slots with the padding
  // values, cycling through the list if needed. Defaults to `0`.
  let pad: Vec<Expr> = if args.len() >= 3 {
    match &args[2] {
      Expr::List(items) if !items.is_empty() => items.to_vec(),
      Expr::List(_) => vec![Expr::Integer(0)],
      other => vec![other.clone()],
    }
  } else {
    vec![Expr::Integer(0)]
  };

  // Empty dimensions reshape to a scalar: the first element, or the padding
  // when there is none (ArrayReshape[{1, 2}, {}] = 1, ArrayReshape[{}, {}]
  // = 0).
  if dims.is_empty() {
    return Ok(flat.first().cloned().unwrap_or_else(|| pad[0].clone()));
  }
  // Build the reshaped array, padding with `pad` if needed
  let mut idx = 0;
  let reshaped = build_reshaped(&flat, &dims, 0, &mut idx, &pad);
  // Preserve sparseness: SparseArray in → SparseArray out (matches WS).
  if is_sparse {
    return crate::evaluator::evaluate_function_call_ast(
      "SparseArray",
      &[reshaped],
    );
  }
  Ok(reshaped)
}

fn flatten_to_vec(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::List(items) => items.iter().flat_map(flatten_to_vec).collect(),
    _ => vec![expr.clone()],
  }
}

fn build_reshaped(
  flat: &[Expr],
  dims: &[usize],
  depth: usize,
  idx: &mut usize,
  pad: &[Expr],
) -> Expr {
  if depth == dims.len() - 1 {
    // Leaf level: collect dims[depth] elements
    let n = dims[depth];
    let mut row = Vec::with_capacity(n);
    for _ in 0..n {
      if *idx < flat.len() {
        row.push(flat[*idx].clone());
      } else {
        let pad_idx = (*idx - flat.len()) % pad.len();
        row.push(pad[pad_idx].clone());
      }
      *idx += 1;
    }
    Expr::List(row.into())
  } else {
    let n = dims[depth];
    let mut result = Vec::with_capacity(n);
    for _ in 0..n {
      result.push(build_reshaped(flat, dims, depth + 1, idx, pad));
    }
    Expr::List(result.into())
  }
}

/// `MovingMap::tsdata` and the failure that `MovingMap` returns for it.
fn no_time_series(data: &Expr) -> Expr {
  crate::emit_message(&crate::syntax::format_message_slots(
    "MovingMap::tsdata: The data {} could not be converted to a TimeSeries \
     object.",
    &[data],
  ));
  moving_map_failure("TimeSeriesData", "tsdata", data)
}

/// `MovingMap::wsizen` and the failure that `MovingMap` returns for it.
fn invalid_moving_window(window: &Expr) -> Expr {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "MovingMap::wsizen: Window size specification ",
    window,
    " is expected to be a positive numeric quantity or a positive integer \
     magnitude quantity with unit \"Events\".",
  ));
  moving_map_failure("WindowSizeNumeric", "wsizen", window)
}

/// The failure `tag` of `MovingMap` for the message `name` about `value`.
fn moving_map_failure(tag: &str, name: &str, value: &Expr) -> Expr {
  let template =
    call("MessageName", vec![id_expr("MovingMap"), str_expr(name)]);
  let pairs = vec![
    (
      str_expr("MessageTemplate"),
      Expr::RuleDelayed {
        pattern: Box::new(str_expr("MessageTemplate")),
        replacement: Box::new(template),
      },
    ),
    (
      str_expr("MessageParameters"),
      Expr::List(vec![value.clone()].into()),
    ),
  ];
  call("Failure", vec![str_expr(tag), Expr::Association(pairs)])
}

/// The windows `MovingMap[f, items, n, padding]` applies `f` to: one per input
/// position, each of length `n + 1`, taken from `items` extended `n` elements
/// to the left by `padding`.
///
/// `"Fixed"` repeats the first element, `"Periodic"` wraps around from the end,
/// `"Reflected"` mirrors about the first element, `None` leaves the leading
/// windows short, and anything else is used as a constant fill. Returns `None`
/// for an empty list, so the caller leaves the call unevaluated.
fn moving_map_padded_windows(
  items: &[Expr],
  n: usize,
  padding: &Expr,
) -> Option<Vec<Vec<Expr>>> {
  if items.is_empty() {
    return None;
  }
  let len = items.len();
  let named = match padding {
    Expr::String(s) | Expr::Identifier(s) => Some(s.as_str()),
    _ => None,
  };

  if named == Some("None") {
    // No fill: the first windows are simply shorter.
    return Some(
      (0..len)
        .map(|i| items[i.saturating_sub(n)..=i].to_vec())
        .collect(),
    );
  }

  // `pad[k]` is the element `k` places to the left of the data (k = 1..n).
  let pad = |k: usize| -> Expr {
    match named {
      Some("Fixed") => items[0].clone(),
      Some("Periodic") => {
        items[(len * n.div_ceil(len) + len - k) % len].clone()
      }
      // Mirror about the first element: a triangle wave over the data,
      // 1 -> items[1], 2 -> items[2], … turning around at either end.
      Some("Reflected") if len > 1 => {
        let period = 2 * (len - 1);
        let m = k % period;
        items[if m > len - 1 { period - m } else { m }].clone()
      }
      Some("Reflected") => items[0].clone(),
      _ => padding.clone(),
    }
  };

  let mut padded: Vec<Expr> = (1..=n).rev().map(pad).collect();
  padded.extend(items.iter().cloned());
  Some((0..len).map(|i| padded[i..=(i + n)].to_vec()).collect())
}

/// Fold a composition chain of `TransformationFunction[m]`s into the single
/// transform with the product matrix (leftmost applied last, so the matrices
/// multiply in the order given). Returns `None` unless every element is a
/// TransformationFunction, leaving mixed chains as an ordinary Composition.
fn compose_transformation_functions(parts: &[Expr]) -> Option<Expr> {
  let matrices: Vec<Expr> = parts
    .iter()
    .map(|p| match p {
      Expr::FunctionCall { name, args }
        if name == "TransformationFunction" && args.len() == 1 =>
      {
        Some(args[0].clone())
      }
      _ => None,
    })
    .collect::<Option<_>>()?;
  if matrices.len() < 2 {
    return None;
  }
  let size = |m: &Expr| match m {
    Expr::List(rows) => rows.len(),
    _ => 0,
  };
  if let Some(k) =
    (1..matrices.len()).find(|&k| size(&matrices[k - 1]) != size(&matrices[k]))
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "TransformationFunction::comp: {} and {} in Composition have \
       incompatible dimensions.",
      &[&parts[k - 1], &parts[k]],
    ));
    return None;
  }
  let product =
    crate::evaluator::evaluate_expr_to_expr(&call("Dot", matrices)).ok()?;
  matches!(product, Expr::List(_))
    .then(|| call1("TransformationFunction", product))
}

fn position_index_ast(expr: &Expr) -> Expr {
  // `PositionIndex[list]` indexes values by their integer positions;
  // `PositionIndex[assoc]` indexes the association's values by their keys.
  let pairs: Vec<(Expr, Expr)> = match expr {
    Expr::List(items) => items
      .iter()
      .enumerate()
      .map(|(i, item)| (Expr::Integer((i + 1) as i128), item.clone()))
      .collect(),
    Expr::Association(rules) => {
      rules.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    }
    other => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "PositionIndex::invrp: The argument ",
        other,
        " is not a valid Association or a list.",
      ));
      return call1("PositionIndex", expr.clone());
    }
  };

  // Build ordered map: value -> list of positions/keys, in order of the
  // value's first appearance.
  let mut map: Vec<(Expr, Vec<Expr>)> = Vec::new();
  for (pos, item) in pairs {
    let item_str = expr_to_string(&item);
    if let Some(entry) =
      map.iter_mut().find(|(k, _)| expr_to_string(k) == item_str)
    {
      entry.1.push(pos);
    } else {
      map.push((item, vec![pos]));
    }
  }

  // Convert to Association
  let rules: Vec<(Expr, Expr)> = map
    .into_iter()
    .map(|(key, positions)| (key, Expr::List(positions.into())))
    .collect();

  Expr::Association(rules)
}

/// Two-dimensional (valid, no-overhang) ListCorrelate / ListConvolve. Returns
/// `None` when either argument is not a rectangular matrix (so the caller falls
/// back to the 1-D path). For convolution the kernel is reversed in both
/// dimensions; the output has shape `(dr - kr + 1) × (dc - kc + 1)`.
/// `Plus @@ (Times @@@ pairs)` for machine reals and integers, evaluated
/// the way those calls would be, without building them: `0 x` is an exact
/// 0, integer products stay exact, and the exact part seeds the real fold
/// when the first term is exact (else it is added after the reals). `None`
/// for any other entry (or an integer overflow), which takes the symbolic
/// path.
fn machine_dot<'a>(
  pairs: impl Iterator<Item = (&'a Expr, &'a Expr)>,
) -> Option<Expr> {
  let mut exact: i128 = 0;
  let mut reals: Vec<f64> = Vec::new();
  let mut first_exact: Option<bool> = None;
  for (a, b) in pairs {
    let term_exact = match (a, b) {
      (Expr::Integer(0), Expr::Integer(_) | Expr::Real(_))
      | (Expr::Integer(_) | Expr::Real(_), Expr::Integer(0)) => true,
      (Expr::Integer(x), Expr::Integer(y)) => {
        exact = exact.checked_add(x.checked_mul(*y)?)?;
        true
      }
      (Expr::Real(x), Expr::Real(y)) => {
        reals.push(x * y);
        false
      }
      (Expr::Real(x), Expr::Integer(i)) | (Expr::Integer(i), Expr::Real(x)) => {
        reals.push(x * (*i as f64));
        false
      }
      _ => return None,
    };
    first_exact.get_or_insert(term_exact);
  }
  if reals.is_empty() {
    return Some(Expr::Integer(exact));
  }
  let seeded = first_exact == Some(true);
  let mut sum = if seeded { exact as f64 } else { 0.0 };
  let mut iter = reals.into_iter();
  if !seeded {
    sum = iter.next()?;
  }
  for r in iter {
    sum += r;
  }
  if !seeded && exact != 0 {
    sum += exact as f64;
  }
  Some(Expr::Real(sum))
}

fn try_2d_conv_corr(
  name: &str,
  ker: &[Expr],
  data: &[Expr],
  flip: bool,
) -> Option<Result<Expr, InterpreterError>> {
  fn as_matrix(rows: &[Expr]) -> Option<Vec<Vec<Expr>>> {
    let mut m = Vec::with_capacity(rows.len());
    let mut cols = None;
    for r in rows {
      let Expr::List(c) = r else { return None };
      // Rows must be flat (a 2-D array), and rectangular.
      if c.iter().any(|e| matches!(e, Expr::List(_))) {
        return None;
      }
      match cols {
        None => cols = Some(c.len()),
        Some(w) if w != c.len() => return None,
        _ => {}
      }
      m.push(c.to_vec());
    }
    if m.is_empty() { None } else { Some(m) }
  }
  let km = as_matrix(ker)?;
  let dm = as_matrix(data)?;
  let (kr, kc) = (km.len(), km[0].len());
  let (dr, dc) = (dm.len(), dm[0].len());
  if kr > dr {
    conv_corr_nlen(name);
    return Some(Ok(Expr::List(vec![].into())));
  }
  if kc > dc {
    conv_corr_nlen(name);
    let empty = Expr::List(vec![].into());
    return Some(Ok(Expr::List(vec![empty; dr - kr + 1].into())));
  }
  let (out_r, out_c) = (dr - kr + 1, dc - kc + 1);
  if kc == 0 {
    let zeros = Expr::List(vec![Expr::Integer(0); out_c].into());
    return Some(Ok(Expr::List(vec![zeros; out_r].into())));
  }
  let mut rows = Vec::with_capacity(out_r);
  for i in 0..out_r {
    let mut row = Vec::with_capacity(out_c);
    for j in 0..out_c {
      let kernel_at = |a: usize, b: usize| {
        if flip {
          &km[kr - 1 - a][kc - 1 - b]
        } else {
          &km[a][b]
        }
      };
      let (dm_ref, kernel_ref) = (&dm, &kernel_at);
      if let Some(v) = machine_dot((0..kr).flat_map(|a| {
        (0..kc).map(move |b| (kernel_ref(a, b), &dm_ref[i + a][j + b]))
      })) {
        row.push(v);
        continue;
      }
      let mut terms = Vec::with_capacity(kr * kc);
      for a in 0..kr {
        for b in 0..kc {
          terms.push(times(vec![
            kernel_at(a, b).clone(),
            dm[i + a][j + b].clone(),
          ]));
        }
      }
      let sum = plus(terms);
      match evaluate_expr_to_expr(&sum) {
        Ok(v) => row.push(v),
        Err(e) => return Some(Err(e)),
      }
    }
    rows.push(Expr::List(row.into()));
  }
  Some(Ok(Expr::List(rows.into())))
}

/// For a (nested) list of numbers: whether it holds a machine number and
/// whether it holds an exact one. `None` when it is not a list or has an
/// entry that is not a number.
fn numeric_array_kind(e: &Expr) -> Option<(bool, bool)> {
  fn scan(e: &Expr, acc: &mut (bool, bool)) -> Option<()> {
    match e {
      Expr::List(items) => items.iter().try_for_each(|i| scan(i, acc)),
      Expr::Real(_) => {
        acc.0 = true;
        Some(())
      }
      Expr::Integer(_) | Expr::BigInteger(_) => {
        acc.1 = true;
        Some(())
      }
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        acc.1 = true;
        Some(())
      }
      _ if crate::functions::math_ast::machine_complex_parts(e).is_some() => {
        acc.0 = true;
        Some(())
      }
      _ => None,
    }
  }
  if !matches!(e, Expr::List(_)) {
    return None;
  }
  let mut acc = (false, false);
  scan(e, &mut acc)?;
  Some(acc)
}

/// `ListConvolve[ker, list]` (`flip`, the kernel reversed) and
/// `ListCorrelate[ker, list]`: the kernel slid across the list without
/// overhang. A kernel longer than the list leaves no position for it —
/// `ListConvolve::nlen` and an empty result — while an empty kernel fits
/// `n + 1` times, each a sum of nothing.
fn list_conv_corr_ast(
  name: &str,
  kernel: &Expr,
  list: &Expr,
  flip: bool,
) -> Result<Expr, InterpreterError> {
  let (Expr::List(ker), Expr::List(data)) = (kernel, list) else {
    return Ok(call(name, vec![kernel.clone(), list.clone()]));
  };

  // Matrix arguments: 2-D convolution / correlation.
  if let Some(r) = try_2d_conv_corr(name, ker, data, flip) {
    return r;
  }

  let k = ker.len();
  let n = data.len();
  if k > n {
    conv_corr_nlen(name);
    return Ok(Expr::List(vec![].into()));
  }

  let out_len = n - k + 1;
  let mut result = Vec::with_capacity(out_len);
  let kernel_at = |j: usize| if flip { &ker[k - 1 - j] } else { &ker[j] };

  for i in 0..out_len {
    if k == 0 {
      result.push(Expr::Integer(0));
      continue;
    }
    if let Some(v) = machine_dot((0..k).map(|j| (kernel_at(j), &data[i + j]))) {
      result.push(v);
      continue;
    }
    let terms = (0..k)
      .map(|j| times(vec![kernel_at(j).clone(), data[i + j].clone()]))
      .collect();
    let sum = plus(terms);
    let evaluated = evaluate_expr_to_expr(&sum).unwrap_or(sum);
    result.push(evaluated);
  }

  Ok(Expr::List(result.into()))
}

/// `ListConvolve::nlen` / `ListCorrelate::nlen`: the kernel does not fit.
fn conv_corr_nlen(name: &str) {
  crate::emit_message(&format!(
    "{name}::nlen: The end conditions cannot be satisfied. A zero-length \
     list will be returned."
  ));
}

/// `ListConvolve[ker, list, {kL, kR}]` (and the `k` shorthand and optional
/// scalar padding). The overhang spec `{kL, kR}` aligns kernel element `kL`
/// with the first list element and `kR` with the last (kernel indices may be
/// negative, counting from the end). The output has length
/// `n + kR_pos - kL_pos`, and
/// `result[t] = sum_i ker[i] * list[t + kL_pos - i]`,
/// where out-of-range list indices wrap cyclically — or take the padding
/// value when a 4th argument is given.
/// The element at 1-based index `idx` of the data list conceptually extended
/// past both ends. With no padding argument the extension wraps cyclically
/// through the data; with a padding value it repeats that value; with a
/// padding *list* the extension cycles through its elements, aligned so that
/// index `i` takes element `(i - 1) mod L` — position n+1 of a 4-element list
/// therefore takes the first padding element when there are two of them and
/// the second when there are three.
fn correlate_element<'a>(
  data: &'a [Expr],
  idx: i128,
  padding: Option<&'a Expr>,
) -> &'a Expr {
  let n = data.len() as i128;
  if (1..=n).contains(&idx) {
    return &data[(idx - 1) as usize];
  }
  match padding {
    None => &data[(idx - 1).rem_euclid(n) as usize],
    Some(Expr::List(pads)) if !pads.is_empty() => {
      &pads[(idx - 1).rem_euclid(pads.len() as i128) as usize]
    }
    Some(p) => p,
  }
}

/// One output element of a (generalized) correlation: `h[g[k1, d1], …]`,
/// with the kernel entry first in each `g` call. `g` and `h` default to
/// Times and Plus.
fn correlate_combine(
  terms: Vec<(Expr, Expr)>,
  g: Option<&Expr>,
  h: Option<&Expr>,
) -> Expr {
  let apply = |f: Option<&Expr>, dflt: &str, args: Vec<Expr>| -> Expr {
    match f {
      Some(Expr::Identifier(name)) => Expr::FunctionCall {
        name: name.clone(),
        args: args.into(),
      },
      Some(other) => Expr::CurriedCall {
        func: Box::new(other.clone()),
        args,
      },
      None => call(dflt, args),
    }
  };
  let products: Vec<Expr> = terms
    .into_iter()
    .map(|(k, d)| apply(g, "Times", vec![k, d]))
    .collect();
  apply(h, "Plus", products)
}

/// True when either operand has list elements, i.e. the correlation would be
/// multi-dimensional. The overhang forms below are one-dimensional; a
/// multi-dimensional pair falls through to `correlate_convolve_overhang_nd`
/// instead (matching kernel/data rank, a per-dimension offset spec).
fn correlate_is_multidimensional(ker: &[Expr], data: &[Expr]) -> bool {
  let list = |e: &Expr| matches!(e, Expr::List(_));
  // (A list beside other elements is one element.)
  [ker, data]
    .iter()
    .any(|side| !side.is_empty() && side.iter().all(list))
}

/// Verify `expr` is a rectangular N-dimensional array of non-list leaves and
/// return its shape together with its elements flattened in row-major
/// order. `None` for anything ragged (rows of differing length at any
/// level) or not a list at all.
fn nd_shape_and_flatten(expr: &Expr) -> Option<(Vec<usize>, Vec<Expr>)> {
  fn dims_of(expr: &Expr) -> Option<Vec<usize>> {
    let Expr::List(items) = expr else { return None };
    if items.is_empty() {
      return Some(vec![0]);
    }
    let all_lists = items.iter().all(|e| matches!(e, Expr::List(_)));
    let any_list = items.iter().any(|e| matches!(e, Expr::List(_)));
    if any_list && !all_lists {
      return None;
    }
    if !all_lists {
      return Some(vec![items.len()]);
    }
    let mut sub: Option<Vec<usize>> = None;
    for it in items {
      let d = dims_of(it)?;
      match &sub {
        None => sub = Some(d),
        Some(prev) if *prev == d => {}
        _ => return None,
      }
    }
    let mut dims = vec![items.len()];
    dims.extend(sub.unwrap());
    Some(dims)
  }
  fn flatten_into(expr: &Expr, out: &mut Vec<Expr>) {
    if let Expr::List(items) = expr {
      for it in items {
        if matches!(it, Expr::List(_)) {
          flatten_into(it, out);
        } else {
          out.push(it.clone());
        }
      }
    }
  }
  let dims = dims_of(expr)?;
  let mut flat = Vec::new();
  flatten_into(expr, &mut flat);
  Some((dims, flat))
}

/// Row-major strides for an array of the given shape (last dimension varies
/// fastest).
fn nd_strides(dims: &[usize]) -> Vec<usize> {
  let mut strides = vec![1usize; dims.len()];
  for d in (0..dims.len().saturating_sub(1)).rev() {
    strides[d] = strides[d + 1] * dims[d + 1];
  }
  strides
}

/// Every 1-based multi-index into an array of the given shape, in row-major
/// order.
fn nd_multi_indices(dims: &[usize]) -> Vec<Vec<usize>> {
  let mut result = vec![vec![]];
  for &d in dims {
    let mut next = Vec::with_capacity(result.len() * d);
    for prefix in &result {
      for v in 1..=d {
        let mut p = prefix.clone();
        p.push(v);
        next.push(p);
      }
    }
    result = next;
  }
  result
}

/// Rebuild a flat row-major buffer into nested `Expr::List`s of the given
/// shape (the inverse of `nd_shape_and_flatten`).
fn nd_nest(flat: &[Expr], dims: &[usize]) -> Expr {
  if dims.len() <= 1 {
    return Expr::List(flat.to_vec().into());
  }
  let chunk = dims[1..].iter().product::<usize>().max(1);
  let rows: Vec<Expr> =
    flat.chunks(chunk).map(|c| nd_nest(c, &dims[1..])).collect();
  Expr::List(rows.into())
}

/// The data element at a (possibly out-of-range, per dimension) 1-based
/// multi-index, extended past the edges: cyclically when `padding` is
/// `None` (each out-of-range dimension wraps independently), or by
/// broadcasting the padding value (or tiling the padding array) whenever any
/// dimension is out of range.
fn nd_correlate_element(
  data_flat: &[Expr],
  strides: &[usize],
  dims: &[usize],
  idx: &[i128],
  padding: Option<&Expr>,
  pad_array: Option<&(Vec<usize>, Vec<Expr>)>,
) -> Expr {
  let out_of_range =
    idx.iter().zip(dims).any(|(&i, &n)| i < 1 || i > n as i128);
  if out_of_range {
    if let Some(pad) = pad_array {
      // A padding array tiles the plane: index `i` of each dimension takes
      // padding element `(i - 1) mod L`, as in the 1-D rule.
      let (pad_dims, pad_flat) = pad;
      let pad_strides = nd_strides(pad_dims);
      let mut flat = 0usize;
      for (d, &i) in idx.iter().enumerate() {
        flat +=
          (i - 1).rem_euclid(pad_dims[d] as i128) as usize * pad_strides[d];
      }
      return pad_flat[flat].clone();
    }
    if let Some(p) = padding {
      return p.clone();
    }
  }
  let mut flat = 0usize;
  for (d, &i) in idx.iter().enumerate() {
    let n = dims[d] as i128;
    let wrapped = (i - 1).rem_euclid(n) as usize;
    flat += wrapped * strides[d];
  }
  data_flat[flat].clone()
}

/// Fast path for the default `Plus[Times[k, d], …]` combination (see
/// [`machine_dot`]): building and evaluating a symbolic expression per
/// element dominates the cost on image-sized arrays.
fn nd_numeric_dot(
  terms: &[(Expr, Expr)],
  g: Option<&Expr>,
  h: Option<&Expr>,
) -> Option<Expr> {
  if g.is_some() || h.is_some() {
    return None;
  }
  machine_dot(terms.iter().map(|(k, d)| (k, d)))
}

/// General N-dimensional `ListCorrelate`/`ListConvolve` overhang form
/// (`reverse = true` for convolve) — the rank ≥ 2 case the 1-D-only
/// `list_correlate_overhang`/`list_convolve_overhang` above leave
/// unevaluated. Matches the periodic-boundary Demonstrations idiom
/// `ListCorrelate[{{0, 1}, {0, -1}}, matrix, {2, 2}]`: a kernel and array of
/// equal rank, with one offset entry per dimension (each a scalar or a
/// `{kL, kR}` pair, exactly like the 1-D spec but per axis). `None` when the
/// inputs don't fit this form (mismatched rank, a spec that isn't a
/// per-dimension list, a per-dimension padding array, an empty output
/// dimension, …), so the caller falls back to leaving the call unevaluated.
#[allow(clippy::too_many_arguments)]
fn correlate_convolve_overhang_nd(
  ker_dims: &[usize],
  ker_flat: &[Expr],
  data_dims: &[usize],
  data_flat: &[Expr],
  spec: &Expr,
  padding: Option<&Expr>,
  g: Option<&Expr>,
  h: Option<&Expr>,
  reverse: bool,
) -> Option<Expr> {
  let rank = ker_dims.len();
  if rank < 2 || data_dims.len() != rank {
    return None;
  }
  // A list padding must be a rectangular array of the same rank as the data;
  // it is tiled outwards from the data edges.
  let pad_array = match padding {
    Some(p @ Expr::List(_)) => {
      let (dims, flat) = nd_shape_and_flatten(p)?;
      if dims.len() != rank || dims.contains(&0) {
        return None;
      }
      Some((dims, flat))
    }
    _ => None,
  };

  let norm = |k: i128, m: usize| -> Option<usize> {
    let pos = if k < 0 { m as i128 + 1 + k } else { k };
    if (1..=m as i128).contains(&pos) {
      Some(pos as usize)
    } else {
      None
    }
  };
  let per_dim_spec: Vec<Expr> = match spec {
    Expr::Integer(_) => vec![spec.clone(); rank],
    Expr::List(items) if items.len() == rank => items.to_vec(),
    _ => return None,
  };
  let mut kl = vec![0usize; rank];
  let mut kr = vec![0usize; rank];
  for d in 0..rank {
    match &per_dim_spec[d] {
      Expr::Integer(k) => {
        let p = norm(*k, ker_dims[d])?;
        kl[d] = p;
        kr[d] = p;
      }
      Expr::List(items) if items.len() == 2 => {
        let (Expr::Integer(a), Expr::Integer(b)) = (&items[0], &items[1])
        else {
          return None;
        };
        kl[d] = norm(*a, ker_dims[d])?;
        kr[d] = norm(*b, ker_dims[d])?;
      }
      _ => return None,
    }
  }

  let out_dims_i: Vec<i128> = (0..rank)
    .map(|d| {
      let n = data_dims[d] as i128;
      if reverse {
        n + kr[d] as i128 - kl[d] as i128
      } else {
        n + kl[d] as i128 - kr[d] as i128
      }
    })
    .collect();
  if out_dims_i.iter().any(|&d| d <= 0) {
    return None;
  }
  let out_dims: Vec<usize> = out_dims_i.iter().map(|&d| d as usize).collect();

  let ker_strides = nd_strides(ker_dims);
  let data_strides = nd_strides(data_dims);
  let out_strides = nd_strides(&out_dims);
  let ker_multi_indices = nd_multi_indices(ker_dims);

  let mut out_flat = vec![Expr::Integer(0); out_dims.iter().product()];
  for t in nd_multi_indices(&out_dims) {
    let mut terms: Vec<(Expr, Expr)> = Vec::with_capacity(ker_flat.len());
    for i in &ker_multi_indices {
      let mut data_idx = vec![0i128; rank];
      for d in 0..rank {
        data_idx[d] = if reverse {
          t[d] as i128 + kl[d] as i128 - i[d] as i128
        } else {
          t[d] as i128 + i[d] as i128 - kl[d] as i128
        };
      }
      let ker_flat_idx: usize = i
        .iter()
        .enumerate()
        .map(|(d, &v)| (v - 1) * ker_strides[d])
        .sum();
      let data_val = nd_correlate_element(
        data_flat,
        &data_strides,
        data_dims,
        &data_idx,
        padding,
        pad_array.as_ref(),
      );
      terms.push((ker_flat[ker_flat_idx].clone(), data_val));
    }
    if reverse {
      terms.reverse();
    }
    let evaluated = if let Some(v) = nd_numeric_dot(&terms, g, h) {
      v
    } else {
      let sum = correlate_combine(terms, g, h);
      evaluate_expr_to_expr(&sum).unwrap_or(sum)
    };
    let out_flat_idx: usize = t
      .iter()
      .enumerate()
      .map(|(d, &v)| (v - 1) * out_strides[d])
      .sum();
    out_flat[out_flat_idx] = evaluated;
  }

  Some(nd_nest(&out_flat, &out_dims))
}

fn list_convolve_overhang(
  kernel: &Expr,
  list: &Expr,
  spec: &Expr,
  padding: Option<&Expr>,
  g: Option<&Expr>,
  h: Option<&Expr>,
  all_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("ListConvolve", all_args));
  let (Expr::List(ker), Expr::List(data)) = (kernel, list) else {
    return unevaluated();
  };
  let m = ker.len();
  let n = data.len();
  if m == 0 || n == 0 {
    return Ok(Expr::List(vec![].into()));
  }

  // Count a negative kernel index from the end. An index outside the kernel
  // shifts the alignment past it.
  let norm = |k: i128| -> Option<i128> {
    match k {
      0 => None,
      k if k < 0 => Some(m as i128 + 1 + k),
      k => Some(k),
    }
  };
  let (kl, kr) = match spec {
    Expr::Integer(k) => {
      let Some(p) = norm(*k) else {
        return unevaluated();
      };
      (p, p)
    }
    Expr::List(items) if items.len() == 2 => match (&items[0], &items[1]) {
      (Expr::Integer(a), Expr::Integer(b)) => match (norm(*a), norm(*b)) {
        (Some(a), Some(b)) => (a, b),
        _ => return unevaluated(),
      },
      _ => return unevaluated(),
    },
    Expr::List(items)
      if items.len() > 2 && !correlate_is_multidimensional(ker, data) =>
    {
      crate::emit_message(&format!(
        "ListConvolve::depth: The dimension {} of the overhang parameters exceeds the \
         rectangular rank of the kernel, 1.",
        items.len()
      ));
      return unevaluated();
    }
    _ => return unevaluated(),
  };
  if correlate_is_multidimensional(ker, data) {
    if let (Some((kd, kf)), Some((dd, df))) =
      (nd_shape_and_flatten(kernel), nd_shape_and_flatten(list))
      && let Some(result) = correlate_convolve_overhang_nd(
        &kd, &kf, &dd, &df, spec, padding, g, h, true,
      )
    {
      return Ok(result);
    }
    return unevaluated();
  }

  let out_len = n as i128 + kr - kl;
  if out_len <= 0 {
    // (Just no room for the kernel is no failure.)
    if out_len < 0 {
      crate::emit_message(
        "ListConvolve::nlen: The end conditions cannot be satisfied. A zero-length \
         list will be returned.",
      );
    }
    return Ok(Expr::List(vec![].into()));
  }

  let mut result = Vec::with_capacity(out_len as usize);
  for t in 1..=out_len {
    // Machine numbers under the default Times/Plus are summed directly
    // instead of building and evaluating an m-term `Plus` per element,
    // in the same data order as the symbolic path below.
    if g.is_none()
      && h.is_none()
      && let Some(v) = machine_dot((1..=m).rev().map(|i| {
        let idx = t + kl - i as i128;
        (&ker[i - 1], correlate_element(data, idx, padding))
      }))
    {
      result.push(v);
      continue;
    }
    let mut terms: Vec<(Expr, Expr)> = Vec::with_capacity(m);
    for i in 1..=m {
      let idx = t + kl - i as i128; // 1-based index into data
      terms.push((
        ker[i - 1].clone(),
        correlate_element(data, idx, padding).clone(),
      ));
    }
    // Convolution walks the kernel backwards over the data, and
    // wolframscript lists the terms in data order, which only shows up once
    // `g`/`h` are something other than Times and Plus.
    terms.reverse();
    let sum = correlate_combine(terms, g, h);
    result.push(evaluate_expr_to_expr(&sum).unwrap_or(sum));
  }
  Ok(Expr::List(result.into()))
}

/// `ListCorrelate[ker, list, {kL, kR}]` (and the `k` shorthand and optional
/// scalar padding). Like `ListConvolve` but the kernel is not reversed: the
/// overhang spec `{kL, kR}` aligns kernel element `kL` with the first list
/// element and `kR` with the last (indices may be negative, counting from
/// the end). The output has length `n + kL_pos - kR_pos`, and
/// `result[t] = sum_i ker[i] * list[t + i - kL_pos]`,
/// where out-of-range list indices wrap cyclically — or take the padding
/// value when a 4th argument is given.
fn list_correlate_overhang(
  kernel: &Expr,
  list: &Expr,
  spec: &Expr,
  padding: Option<&Expr>,
  g: Option<&Expr>,
  h: Option<&Expr>,
  all_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("ListCorrelate", all_args));
  let (Expr::List(ker), Expr::List(data)) = (kernel, list) else {
    return unevaluated();
  };
  let m = ker.len();
  let n = data.len();
  if m == 0 || n == 0 {
    return Ok(Expr::List(vec![].into()));
  }

  // Count a negative kernel index from the end. An index outside the kernel
  // shifts the alignment past it.
  let norm = |k: i128| -> Option<i128> {
    match k {
      0 => None,
      k if k < 0 => Some(m as i128 + 1 + k),
      k => Some(k),
    }
  };
  let (kl, kr) = match spec {
    Expr::Integer(k) => {
      let Some(p) = norm(*k) else {
        return unevaluated();
      };
      (p, p)
    }
    Expr::List(items) if items.len() == 2 => match (&items[0], &items[1]) {
      (Expr::Integer(a), Expr::Integer(b)) => match (norm(*a), norm(*b)) {
        (Some(a), Some(b)) => (a, b),
        _ => return unevaluated(),
      },
      _ => return unevaluated(),
    },
    Expr::List(items)
      if items.len() > 2 && !correlate_is_multidimensional(ker, data) =>
    {
      crate::emit_message(&format!(
        "ListCorrelate::depth: The dimension {} of the overhang parameters exceeds the \
         rectangular rank of the kernel, 1.",
        items.len()
      ));
      return unevaluated();
    }
    _ => return unevaluated(),
  };
  if correlate_is_multidimensional(ker, data) {
    if let (Some((kd, kf)), Some((dd, df))) =
      (nd_shape_and_flatten(kernel), nd_shape_and_flatten(list))
      && let Some(result) = correlate_convolve_overhang_nd(
        &kd, &kf, &dd, &df, spec, padding, g, h, false,
      )
    {
      return Ok(result);
    }
    return unevaluated();
  }

  let out_len = n as i128 + kl - kr;
  if out_len <= 0 {
    // (Just no room for the kernel is no failure.)
    if out_len < 0 {
      crate::emit_message(
        "ListCorrelate::nlen: The end conditions cannot be satisfied. A zero-length \
         list will be returned.",
      );
    }
    return Ok(Expr::List(vec![].into()));
  }

  let mut result = Vec::with_capacity(out_len as usize);
  for t in 1..=out_len {
    // Machine numbers under the default Times/Plus: sum them directly
    // (a 5000-element autocorrelation is 25 million products).
    if g.is_none()
      && h.is_none()
      && let Some(v) = machine_dot((1..=m).map(|i| {
        let idx = t + i as i128 - kl;
        (&ker[i - 1], correlate_element(data, idx, padding))
      }))
    {
      result.push(v);
      continue;
    }
    let mut terms: Vec<(Expr, Expr)> = Vec::with_capacity(m);
    for i in 1..=m {
      let idx = t + i as i128 - kl; // 1-based index into data
      terms.push((
        ker[i - 1].clone(),
        correlate_element(data, idx, padding).clone(),
      ));
    }
    let sum = correlate_combine(terms, g, h);
    result.push(evaluate_expr_to_expr(&sum).unwrap_or(sum));
  }
  Ok(Expr::List(result.into()))
}

/// ArrayRules[array] - returns non-default elements as position -> value rules
fn array_rules_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let default_val = if args.len() == 2 {
    args[1].clone()
  } else {
    Expr::Integer(0)
  };

  // Handle SparseArray[...] — normalize to canonical form and emit
  // sorted rules plus a trailing `{_, _, ...} -> default` pattern rule.
  if let Expr::FunctionCall {
    name,
    args: sa_args,
  } = &args[0]
    && name == "SparseArray"
    && !sa_args.is_empty()
  {
    let normalized =
      crate::functions::list_helpers_ast::sparse_array_normalize_ast(sa_args)?;
    if let Expr::FunctionCall { name: n2, args: na } = &normalized
      && n2 == "SparseArray"
      && na.len() == 4
      && matches!(&na[0], Expr::Identifier(s) if s == "Automatic")
    {
      let dims: Vec<usize> = match &na[1] {
        Expr::List(items) => items
          .iter()
          .filter_map(|it| match it {
            Expr::Integer(n) if *n >= 0 => Some(*n as usize),
            _ => None,
          })
          .collect(),
        _ => Vec::new(),
      };
      let depth = dims.len().max(1);
      // Against another background every element that differs is listed.
      if args.len() == 2 && !crate::evaluator::expr_equal(&args[1], &na[2]) {
        let dense = crate::evaluator::evaluate_function_call_ast(
          "Normal",
          std::slice::from_ref(&normalized),
        )?;
        if matches!(dense, Expr::List(_)) {
          return array_rules_ast(&[dense, args[1].clone()]);
        }
      }
      let sa_default = na[2].clone();
      // Extract (position, value) pairs from the CSR-form fourth argument.
      let extracted =
        crate::functions::list_helpers_ast::sparse_array_extract_rules(
          &dims, &na[3],
        );
      let mut rules: Vec<Expr> = extracted
        .into_iter()
        .map(|(pos, val)| {
          rule_expr(
            Expr::List(pos.into_iter().map(Expr::Integer).collect()),
            val,
          )
        })
        .collect();
      let blanks: Vec<Expr> = (0..depth)
        .map(|_| Expr::Pattern {
          name: String::new(),
          head: None,
          blank_type: 1,
        })
        .collect();
      rules.push(rule_expr(Expr::List(blanks.into()), sa_default));
      return Ok(Expr::List(rules.into()));
    }
    // Normalization failed — fall through to the default-value handling.
  }

  // Only a full (rectangular) array has rules; an atom is none.
  let rectangular = matches!(&args[0], Expr::List(_))
    && matches!(
      list_helpers_ast::array_q_ast(&args[0]),
      Ok(Expr::Identifier(ref t)) if t == "True"
    );
  if !rectangular {
    crate::emit_message("ArrayRules::rect: Nonrectangular array encountered.");
    return Ok(unevaluated("ArrayRules", args));
  }

  let mut rules: Vec<Expr> = Vec::new();

  fn collect_rules(
    expr: &Expr,
    indices: &mut Vec<i128>,
    rules: &mut Vec<Expr>,
    default_val: &Expr,
  ) {
    match expr {
      Expr::List(items) => {
        for (i, item) in items.iter().enumerate() {
          indices.push((i + 1) as i128);
          collect_rules(item, indices, rules, default_val);
          indices.pop();
        }
      }
      _ => {
        if expr_to_string(expr) != expr_to_string(default_val) {
          let pos =
            Expr::List(indices.iter().map(|&i| Expr::Integer(i)).collect());
          rules.push(rule_expr(pos, expr.clone()));
        }
      }
    }
  }

  let mut indices = Vec::new();
  collect_rules(&args[0], &mut indices, &mut rules, &default_val);

  // Add the default pattern rule: {_, _, ...} -> default
  let depth = array_depth(&args[0]);
  let blanks: Vec<Expr> = (0..depth)
    .map(|_| Expr::Pattern {
      name: String::new(),
      head: None,
      blank_type: 1,
    })
    .collect();
  rules.push(rule_expr(Expr::List(blanks.into()), default_val));

  Ok(Expr::List(rules.into()))
}

fn array_depth(expr: &Expr) -> usize {
  match expr {
    Expr::List(items) => {
      if items.is_empty() {
        1
      } else {
        1 + array_depth(&items[0])
      }
    }
    _ => 0,
  }
}

/// Convert a fully-dense nested-list `expr` into a `SparseArray[Automatic, …]`
/// with the given default value. Only used by Outer's `Times` collapse path
/// (cases 470 and 473), so the layout exactly matches wolframscript's
/// CSR-like inner form: `{1, {{rowPtr}, {colIndices…}}, {values…}}` for
/// rank ≥ 2 and `{1, {{0, count}, {{idx}…}}, {values…}}` for rank 1.
pub(crate) fn dense_to_sparse_array_with_default(
  expr: &Expr,
  default: &Expr,
) -> Option<Expr> {
  let dims = sparse_dims(expr)?;
  if dims.is_empty() {
    return None;
  }
  let background = list_helpers_ast::SparseBackground::new(default);
  let mut entries: Vec<(Vec<usize>, Expr)> = Vec::new();
  let mut idx_buf: Vec<usize> = Vec::with_capacity(dims.len());
  collect_non_default_entries(expr, &mut idx_buf, &mut entries, &background);
  Some(build_sparse_array_csr(&dims, default, &entries))
}

/// Walk a nested-list `expr`, collecting the dimension at each level.
/// Returns `None` if any sublist's length disagrees with its sibling — i.e.
/// the expression isn't a proper rectangular tensor and can't be sparsified.
fn sparse_dims(expr: &Expr) -> Option<Vec<usize>> {
  match expr {
    Expr::List(items) => {
      let mut dims = vec![items.len()];
      if items.is_empty() {
        return Some(dims);
      }
      let inner = sparse_dims(&items[0])?;
      for it in &items[1..] {
        let other = sparse_dims(it)?;
        if other != inner {
          return None;
        }
      }
      dims.extend(inner);
      Some(dims)
    }
    _ => Some(vec![]),
  }
}

fn collect_non_default_entries(
  expr: &Expr,
  idx: &mut Vec<usize>,
  out: &mut Vec<(Vec<usize>, Expr)>,
  background: &list_helpers_ast::SparseBackground,
) {
  if let Expr::List(items) = expr {
    for (i, it) in items.iter().enumerate() {
      idx.push(i + 1);
      collect_non_default_entries(it, idx, out, background);
      idx.pop();
    }
  } else if !list_helpers_ast::is_sparse_background(expr, background) {
    out.push((idx.clone(), expr.clone()));
  }
}

pub(crate) fn build_sparse_array_csr(
  dims: &[usize],
  default: &Expr,
  entries: &[(Vec<usize>, Expr)],
) -> Expr {
  let dims_list =
    Expr::List(dims.iter().map(|&d| Expr::Integer(d as i128)).collect());
  let k = dims.len();
  let n = dims[0];
  let make_array = |inner: Expr| {
    vec![
      id_expr("Automatic"),
      dims_list.clone(),
      default.clone(),
      inner,
    ]
  };
  let make_outer = |inner: Expr| call("SparseArray", make_array(inner));
  if entries.is_empty() {
    let row_ptr = if k == 1 {
      Expr::List(vec![Expr::Integer(0), Expr::Integer(0)].into())
    } else {
      Expr::List(vec![Expr::Integer(0); n + 1].into())
    };
    let inner = Expr::List(
      vec![
        Expr::Integer(1),
        Expr::List(vec![row_ptr, Expr::List(vec![].into())].into()),
        Expr::List(vec![].into()),
      ]
      .into(),
    );
    return make_outer(inner);
  }
  let mut sorted: Vec<(Vec<usize>, Expr)> = entries.to_vec();
  // (Within a row the elements keep the order they are given in.)
  if k > 1 {
    sorted.sort_by_key(|(at, _)| at[0]);
  }
  if k == 1 {
    let row_ptr = Expr::List(
      vec![Expr::Integer(0), Expr::Integer(sorted.len() as i128)].into(),
    );
    let col_indices = Expr::List(
      sorted
        .iter()
        .map(|(idx, _)| Expr::List(vec![Expr::Integer(idx[0] as i128)].into()))
        .collect(),
    );
    let values = Expr::List(sorted.iter().map(|(_, v)| v.clone()).collect());
    let inner = Expr::List(
      vec![
        Expr::Integer(1),
        Expr::List(vec![row_ptr, col_indices].into()),
        values,
      ]
      .into(),
    );
    return make_outer(inner);
  }
  let mut row_counts = vec![0i128; n];
  let mut col_indices_list: Vec<Expr> = Vec::with_capacity(sorted.len());
  let mut values_list: Vec<Expr> = Vec::with_capacity(sorted.len());
  for (idx, v) in &sorted {
    let row = idx[0] - 1;
    row_counts[row] += 1;
    let col_idx: Vec<Expr> =
      idx[1..].iter().map(|&i| Expr::Integer(i as i128)).collect();
    col_indices_list.push(Expr::List(col_idx.into()));
    values_list.push(v.clone());
  }
  let mut row_ptr = vec![Expr::Integer(0)];
  let mut acc = 0i128;
  for c in row_counts {
    acc += c;
    row_ptr.push(Expr::Integer(acc));
  }
  let inner = Expr::List(
    vec![
      Expr::Integer(1),
      Expr::List(
        vec![
          Expr::List(row_ptr.into()),
          Expr::List(col_indices_list.into()),
        ]
        .into(),
      ),
      Expr::List(values_list.into()),
    ]
    .into(),
  );
  make_outer(inner)
}

/// Parsed structure of a `SparseArray[Automatic, dims, default, payload]`
/// expression — used by Outer's nested-leaf path to apply the user
/// function to each non-default value while preserving the default-vs-
/// non-default distinction.
struct ParsedSparseArray {
  dims: Vec<usize>,
  default: Expr,
  /// Each entry: (1-based multi-index, value).
  entries: Vec<(Vec<usize>, Expr)>,
}

fn parse_sparse_array_data(expr: &Expr) -> Option<ParsedSparseArray> {
  let Expr::FunctionCall { name, args: sa } = expr else {
    return None;
  };
  if name != "SparseArray" {
    return None;
  }
  // Re-normalize so we always start from canonical 4-arg form.
  let canonical = list_helpers_ast::sparse_array_normalize_ast(sa).ok()?;
  let Expr::FunctionCall {
    name: cname,
    args: ca,
  } = &canonical
  else {
    return None;
  };
  if cname != "SparseArray" || ca.len() != 4 {
    return None;
  }
  if !matches!(&ca[0], Expr::Identifier(s) if s == "Automatic") {
    return None;
  }
  let dims: Vec<usize> = match &ca[1] {
    Expr::List(items) => {
      let mut d = Vec::with_capacity(items.len());
      for it in items {
        match it {
          Expr::Integer(n) if *n >= 0 => d.push(*n as usize),
          _ => return None,
        }
      }
      d
    }
    _ => return None,
  };
  let default = ca[2].clone();
  let raw_entries = list_helpers_ast::sparse_array_extract_rules(&dims, &ca[3]);
  let entries: Vec<(Vec<usize>, Expr)> = raw_entries
    .into_iter()
    .map(|(idx, v)| (idx.into_iter().map(|i| i as usize).collect(), v))
    .collect();
  Some(ParsedSparseArray {
    dims,
    default,
    entries,
  })
}

/// Build the `Outer[func, lists…, sa]` result where `sa` is the last
/// argument and stays as `SparseArray` at the leaves. Walks each dense
/// `lists` arg through every nest level (accumulating one scalar at each
/// leaf), then once all outer args have contributed a scalar, builds the
/// inner `SparseArray` with `func` applied to the accumulated values and
/// each entry/default of `sa`.
fn build_outer_with_sparse_last(
  func: &Expr,
  outer_lists: &[Expr],
  sa: &ParsedSparseArray,
) -> Option<Expr> {
  fn walk_arg(
    func: &Expr,
    arg: &Expr,
    accumulated: &mut Vec<Expr>,
    rest: &[Expr],
    sa: &ParsedSparseArray,
  ) -> Option<Expr> {
    if let Expr::List(items) = arg {
      let mut results = Vec::with_capacity(items.len());
      for it in items {
        results.push(walk_arg(func, it, accumulated, rest, sa)?);
      }
      Some(Expr::List(results.into()))
    } else {
      accumulated.push(arg.clone());
      let r = process_outer_args(func, rest, accumulated, sa);
      accumulated.pop();
      r
    }
  }

  fn process_outer_args(
    func: &Expr,
    rest: &[Expr],
    accumulated: &mut Vec<Expr>,
    sa: &ParsedSparseArray,
  ) -> Option<Expr> {
    if rest.is_empty() {
      return Some(build_inner_sparse(func, accumulated, sa));
    }
    walk_arg(func, &rest[0], accumulated, &rest[1..], sa)
  }

  let mut acc = Vec::with_capacity(outer_lists.len());
  process_outer_args(func, outer_lists, &mut acc, sa)
}

fn build_inner_sparse(
  func: &Expr,
  outer_vals: &[Expr],
  sa: &ParsedSparseArray,
) -> Expr {
  let func_name = match func {
    Expr::Identifier(s) => s.clone(),
    _ => expr_to_string(func),
  };
  let make_call = |trailing: Expr| {
    let mut call_args = Vec::with_capacity(outer_vals.len() + 1);
    call_args.extend(outer_vals.iter().cloned());
    call_args.push(trailing);
    let call = Expr::FunctionCall {
      name: func_name.clone(),
      args: call_args.into(),
    };
    crate::evaluator::evaluate_expr_to_expr(&call).unwrap_or(call)
  };
  let new_default = make_call(sa.default.clone());
  let new_entries: Vec<(Vec<usize>, Expr)> = sa
    .entries
    .iter()
    .map(|(idx, v)| (idx.clone(), make_call(v.clone())))
    .collect();
  build_sparse_array_csr(&sa.dims, &new_default, &new_entries)
}

/// `<head>::permlist` for a list that is no permutation.
fn emit_permlist(head: &str, list: &Expr) {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{head}::permlist: Invalid permutation list "),
    list,
    ".",
  ));
}

/// The zero-based images of a permutation list, or `None` for an argument
/// that names no permutation. A permutation list has to be a
/// rearrangement of `1..n`; a repeat, a zero or a value past the end used
/// to index straight off the end of the working vector. When every
/// element is an integer but the list is not a permutation, wolframscript
/// reports `<head>::permlist`, which `report` asks for; a list holding
/// anything else stays quiet.
pub fn permutation_list_indices(
  head: &str,
  expr: &Expr,
  report: bool,
) -> Option<Vec<usize>> {
  let Expr::List(items) = expr else {
    return None;
  };
  let mut values: Vec<i128> = Vec::with_capacity(items.len());
  for item in items {
    let Expr::Integer(value) = item else {
      return None;
    };
    values.push(*value);
  }
  let mut sorted = values.clone();
  sorted.sort_unstable();
  if sorted
    .iter()
    .enumerate()
    .any(|(i, &value)| value != i as i128 + 1)
  {
    if report {
      emit_permlist(head, expr);
    }
    return None;
  }
  Some(values.iter().map(|&value| (value - 1) as usize).collect())
}

fn contains_series_data(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == "SeriesData")
    || crate::syntax::expr_children(e)
      .into_iter()
      .any(contains_series_data)
}

/// The outcome of folding FoldPairList / FoldPair's step function.
enum FoldPairSteps {
  /// Every step returned a pair: the emitted elements (g applied to each
  /// pair when a fourth argument is given).
  Emitted(Vec<Expr>),
  /// A step returned something other than a pair.
  NotAPair { applied: Expr, result: Expr },
}

/// Fold `args[0]` over `elems` from `args[1]`, as FoldPairList does: each
/// step f[y, e] gives {emitted, next y}. Errors (including Throw) propagate.
fn fold_pair_steps(
  args: &[Expr],
  elems: &[Expr],
) -> Result<FoldPairSteps, InterpreterError> {
  let mut state = args[1].clone();
  let mut results = Vec::new();
  for elem in elems {
    let result =
      list_helpers_ast::apply_func_to_two_args(&args[0], &state, elem)?;
    let pair = match &result {
      Expr::List(pair) if pair.len() == 2 => pair.clone(),
      _ => {
        let applied = match &args[0] {
          Expr::Identifier(f) => Expr::FunctionCall {
            name: f.clone(),
            args: vec![state.clone(), elem.clone()].into(),
          },
          f => Expr::CurriedCall {
            func: Box::new(f.clone()),
            args: vec![state.clone(), elem.clone()],
          },
        };
        return Ok(FoldPairSteps::NotAPair { applied, result });
      }
    };
    let emitted = match args.get(3) {
      Some(g) => list_helpers_ast::apply_func_ast(g, &result)?,
      None => pair[0].clone(),
    };
    results.push(emitted);
    state = pair[1].clone();
  }
  Ok(FoldPairSteps::Emitted(results))
}

/// How `JoinAcross` decides whether two associations are joined.
enum JoinKeys {
  /// Pairs of a key in the left association and one in the right whose
  /// values must agree.
  Keys(Vec<(Expr, Expr)>),
  /// A predicate applied to both associations.
  Test(Expr),
}

/// A `JoinAcross` key: `Key[k]` stands for `k`, any other for itself.
fn join_key(e: &Expr) -> Option<Expr> {
  match e {
    Expr::String(_) => Some(e.clone()),
    Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
      Some(args[0].clone())
    }
    Expr::List(_) | Expr::Rule { .. } | Expr::Function { .. } => None,
    _ => Some(e.clone()),
  }
}

fn join_key_pair(e: &Expr) -> Option<(Expr, Expr)> {
  match e {
    Expr::Rule {
      pattern,
      replacement,
    } => Some((join_key(pattern)?, join_key(replacement)?)),
    _ => join_key(e).map(|k| (k.clone(), k)),
  }
}

fn assoc_lookup<'a>(
  entries: &'a [(Expr, Expr)],
  key: &Expr,
) -> Option<&'a Expr> {
  entries
    .iter()
    .find(|(k, _)| crate::functions::boolean_ast::same_q_pair(k, key))
    .map(|(_, v)| v)
}

/// JoinAcross[alist, blist, keyspec, joinspec, opts]. `None` leaves the call
/// unevaluated.
fn join_across(args: &[Expr]) -> Option<Result<Expr, InterpreterError>> {
  use crate::functions::boolean_ast::same_q_pair;
  let (positional, opts) = split_trailing_options(&args[2..]);
  let (keyspec, join_type) = match positional {
    [keyspec] => (keyspec, "Inner"),
    [keyspec, Expr::String(j)] => (keyspec, j.as_str()),
    // The keyspec may itself be a rule, which split_trailing_options takes
    // for an option.
    [] if args.len() >= 3 => match args.get(3) {
      Some(Expr::String(j)) => (&args[2], j.as_str()),
      _ => (&args[2], "Inner"),
    },
    _ => return None,
  };
  let opts = if positional.is_empty() {
    &opts[1..]
  } else {
    &opts[..]
  };
  if !matches!(join_type, "Inner" | "Left" | "Right" | "Outer") {
    crate::emit_message(&format!(
      "JoinAcross::jbspc: The join method {join_type} is not \"Inner\", \"Outer\", \"Left\" or \"Right\"."
    ));
    return None;
  }
  let mut collision = Expr::Identifier("Left".to_string());
  for (name, value) in opts {
    match name.as_str() {
      "KeyCollisionFunction" => collision = value.clone(),
      _ => return None,
    }
  }
  let rows = |e: &Expr| -> Option<Vec<Vec<(Expr, Expr)>>> {
    match e {
      Expr::List(items) => items
        .iter()
        .map(|a| match a {
          Expr::Association(entries) => Some(entries.clone()),
          _ => None,
        })
        .collect(),
      _ => None,
    }
  };
  let (left, right) = (rows(&args[0])?, rows(&args[1])?);
  let keys = match keyspec {
    Expr::List(items) => {
      JoinKeys::Keys(items.iter().map(join_key_pair).collect::<Option<_>>()?)
    }
    Expr::Rule { .. } | Expr::String(_) => {
      JoinKeys::Keys(vec![join_key_pair(keyspec)?])
    }
    Expr::FunctionCall { name, .. } if name == "Key" => {
      JoinKeys::Keys(vec![join_key_pair(keyspec)?])
    }
    // Any other expression that is a key of a row names it.
    key
      if left
        .iter()
        .chain(&right)
        .any(|row| assoc_lookup(row, key).is_some()) =>
    {
      JoinKeys::Keys(vec![(key.clone(), key.clone())])
    }
    f => JoinKeys::Test(f.clone()),
  };
  // Keys named alike on both sides that are joined on hold equal values,
  // so they never collide.
  let shared_join_keys: Vec<Expr> = match &keys {
    JoinKeys::Keys(pairs) => pairs
      .iter()
      .filter(|(a, b)| same_q_pair(a, b))
      .map(|(a, _)| a.clone())
      .collect(),
    JoinKeys::Test(_) => Vec::new(),
  };
  let is_shared = |k: &Expr| shared_join_keys.iter().any(|s| same_q_pair(s, k));

  let matches = |a: &[(Expr, Expr)],
                 b: &[(Expr, Expr)]|
   -> Result<bool, InterpreterError> {
    match &keys {
      JoinKeys::Keys(pairs) => Ok(pairs.iter().all(|(ka, kb)| {
        match (assoc_lookup(a, ka), assoc_lookup(b, kb)) {
          (Some(va), Some(vb)) => same_q_pair(va, vb),
          _ => false,
        }
      })),
      JoinKeys::Test(f) => {
        let r = list_helpers_ast::apply_func_to_two_args(
          f,
          &Expr::Association(a.to_vec()),
          &Expr::Association(b.to_vec()),
        )?;
        Ok(matches!(r, Expr::Identifier(ref t) if t == "True"))
      }
    }
  };

  let merge = |a: &[(Expr, Expr)],
               b: &[(Expr, Expr)]|
   -> Result<Expr, InterpreterError> {
    let mut out: Vec<(Expr, Expr)> = Vec::new();
    for (k, va) in a {
      match assoc_lookup(b, k) {
        Some(vb) if !is_shared(k) => match &collision {
          Expr::Identifier(c) if c == "Left" => {
            out.push((k.clone(), va.clone()));
          }
          Expr::Identifier(c) if c == "Right" => {
            out.push((k.clone(), vb.clone()));
          }
          Expr::Identifier(c) if c == "None" => {}
          f => {
            let new_keys = list_helpers_ast::apply_func_ast(f, k)?;
            let Expr::List(new_keys) = &new_keys else {
              return Ok(Expr::Identifier("$Failed".to_string()));
            };
            let [lk, rk] = new_keys.as_slice() else {
              return Ok(Expr::Identifier("$Failed".to_string()));
            };
            out.push((lk.clone(), va.clone()));
            out.push((rk.clone(), vb.clone()));
          }
        },
        _ => out.push((k.clone(), va.clone())),
      }
    }
    for (k, vb) in b {
      if assoc_lookup(a, k).is_none() {
        out.push((k.clone(), vb.clone()));
      }
    }
    Ok(Expr::Association(out))
  };

  // The keys of all rows of a side, which the unmatched rows of the other
  // are padded with.
  let keys_of = |rows: &[Vec<(Expr, Expr)>]| {
    let mut found: Vec<Expr> = Vec::new();
    for (k, _) in rows.iter().flatten() {
      if !found.iter().any(|r| same_q_pair(r, k)) {
        found.push(k.clone());
      }
    }
    found
  };
  let right_keys = keys_of(&right);
  let unmatched = || call1("Missing", str_expr("Unmatched"));
  let mut right_matched = vec![false; right.len()];

  let mut results = Vec::new();
  for a in &left {
    let mut matched = false;
    for (b, seen) in right.iter().zip(&mut right_matched) {
      match matches(a, b) {
        Ok(true) => {
          matched = true;
          *seen = true;
          match merge(a, b) {
            Ok(m) => results.push(m),
            Err(e) => return Some(Err(e)),
          }
        }
        Ok(false) => {}
        Err(e) => return Some(Err(e)),
      }
    }
    if !matched && matches!(join_type, "Left" | "Outer") {
      let mut row = a.clone();
      for k in &right_keys {
        if assoc_lookup(a, k).is_none() {
          row.push((k.clone(), unmatched()));
        }
      }
      results.push(Expr::Association(row));
    }
  }
  if matches!(join_type, "Right" | "Outer") {
    let left_keys = keys_of(&left);
    let from_right = matches!(&collision, Expr::Identifier(c) if c == "Right");
    for (b, _) in right.iter().zip(right_matched).filter(|(_, seen)| !seen) {
      let mut row: Vec<(Expr, Expr)> = left_keys
        .iter()
        .map(|k| {
          let value = assoc_lookup(b, k)
            .filter(|_| from_right || is_shared(k))
            .cloned()
            .unwrap_or_else(unmatched);
          (k.clone(), value)
        })
        .collect();
      for (k, v) in b {
        if !left_keys.iter().any(|l| same_q_pair(l, k)) {
          row.push((k.clone(), v.clone()));
        }
      }
      results.push(Expr::Association(row));
    }
  }
  Some(Ok(Expr::List(results.into())))
}

/// Regroup the per-row results of a multi-level `TakeList`: every row is
/// nested `depth` levels deep by chunk index; the result has the same chunk
/// nesting with, at each leaf, the rows' pieces wrapped in the group head.
/// `None` when the rows do not split into the same number of chunks.
fn gather_take_list_blocks(
  rows: &[Expr],
  depth: usize,
  head: Option<&String>,
) -> Option<Expr> {
  if depth == 0 {
    return Some(match head {
      None => Expr::List(rows.to_vec().into()),
      Some(name) => Expr::FunctionCall {
        name: name.clone(),
        args: rows.to_vec().into(),
      },
    });
  }
  let mut parts: Vec<&[Expr]> = Vec::with_capacity(rows.len());
  for row in rows {
    let Expr::List(xs) = row else {
      return None;
    };
    parts.push(xs);
  }
  let len = parts.first().map_or(0, |p| p.len());
  if parts.iter().any(|p| p.len() != len) {
    return None;
  }
  let mut out = Vec::with_capacity(len);
  for j in 0..len {
    let column: Vec<Expr> = parts.iter().map(|p| p[j].clone()).collect();
    out.push(gather_take_list_blocks(&column, depth - 1, head)?);
  }
  Some(Expr::List(out.into()))
}

/// The first rule of `SparseArray[rules, dims]` whose left-hand side cannot
/// match a position of an array with dimensions `dims`: a position list of
/// the wrong length, or an integer index outside `-d … -1, 1 … d`. Pattern
/// components (`_`, `i_`) and whole-position patterns are accepted.
pub(crate) fn sparse_array_misplaced_rule<'a>(
  rules: &'a Expr,
  dims: &Expr,
) -> Option<&'a Expr> {
  // A scalar dimension applies to every level of the positions:
  // `SparseArray[{{1, 1, 1} -> 1}, 4]` is 4×4×4.
  let scalar_dim = match dims {
    Expr::Integer(d) => Some(*d),
    _ => None,
  };
  let dims: Vec<i128> = match dims {
    Expr::Integer(d) => vec![*d],
    Expr::List(ds) => ds
      .iter()
      .map(|d| match d {
        Expr::Integer(d) => Some(*d),
        _ => None,
      })
      .collect::<Option<_>>()?,
    _ => return None,
  };
  // (An array without elements has no place for any of them.)
  if dims.contains(&0) {
    return None;
  }
  let rules: Vec<&Expr> = match rules {
    Expr::List(items) => items.iter().collect(),
    rule @ (Expr::Rule { .. } | Expr::RuleDelayed { .. }) => vec![rule],
    _ => return None,
  };
  let index_ok =
    |i: i128, d: i128| (1..=d).contains(&i) || (-d..=-1).contains(&i);
  // (A sum, a call or a plain symbol is no index, unless it is a pattern.)
  let no_position = |p: &Expr| match p {
    Expr::FunctionCall { name, .. } => match name.as_str() {
      "Plus" | "Times" | "Power" => {
        !crate::evaluator::pattern_matching::contains_pattern(p)
      }
      "Rational" | "Complex" => true,
      // Bands and patterns stand for positions.
      "Band"
      | "Condition"
      | "Alternatives"
      | "Pattern"
      | "Blank"
      | "BlankSequence"
      | "BlankNullSequence"
      | "PatternTest"
      | "Except"
      | "Repeated"
      | "RepeatedNull"
      | "HoldPattern"
      | "Verbatim"
      | "Optional"
      | "Shortest"
      | "Longest"
      | "PatternSequence"
      | "OrderlessPatternSequence" => false,
      _ => !crate::evaluator::is_known_wolfram_function(name),
    },
    _ => false,
  };
  let index_bad = |p: &Expr, d: i128| match p {
    Expr::Integer(i) => !index_ok(*i, d),
    Expr::Identifier(_)
    | Expr::String(_)
    | Expr::Real(_)
    | Expr::Constant(_) => true,
    Expr::FunctionCall { name, .. } if name != "Times" => no_position(p),
    e if crate::functions::predicate_ast::is_numeric_q(e) => true,
    Expr::FunctionCall { .. } => no_position(p),
    _ => false,
  };
  let rank = sparse_rules_rank(&rules);
  // A band starts and ends inside.
  let band_bad = |band: &[Expr]| {
    matches!(band.first(), Some(Expr::List(start))
      if start.iter().all(|p| matches!(p, Expr::Integer(_)))
        && !super::argument_messages::is_band_end(&band[0], &dims))
      || band
        .get(1)
        .is_some_and(|end| !super::argument_messages::is_band_end(end, &dims))
  };
  let position_bad = |position: &Expr| match position {
    Expr::FunctionCall { name, args }
      if name == "Band" && scalar_dim.is_none() =>
    {
      band_bad(args)
    }
    Expr::Integer(i) => dims.len() != 1 || !index_ok(*i, dims[0]) || rank > 1,
    // No other number is a position.
    e if crate::functions::predicate_ast::is_numeric_q(e) => true,
    Expr::List(position) if let Some(d) = scalar_dim => {
      position.len() != rank || position.iter().any(|p| index_bad(p, d))
    }
    Expr::Identifier(_) => true,
    Expr::FunctionCall { .. } => no_position(position),
    Expr::List(position) => {
      position.len() != dims.len()
        || position.iter().zip(&dims).any(|(p, d)| index_bad(p, *d))
    }
    _ => false,
  };
  rules.into_iter().find(|rule| {
    let (Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }) = rule
    else {
      return false;
    };
    match pattern.as_ref() {
      // `{pos1, pos2, ...} -> v` gives every listed position the value v,
      // so each position is checked on its own.
      Expr::List(positions)
        if !positions.is_empty()
          && positions.iter().all(|p| matches!(p, Expr::List(_))) =>
      {
        positions.iter().any(position_bad)
      }
      // No positions at all.
      Expr::List(positions) if positions.is_empty() => false,
      other => position_bad(other),
    }
  })
}

/// What is wrong with a list given as the value of a position: a single
/// position takes no list, and a list of positions takes one of its length.
fn sparse_array_list_value(rules: &Expr) -> Option<String> {
  // `{3, 1} -> {5, 6}` lists the positions of a vector.
  if let Expr::Rule {
    pattern,
    replacement,
  } = rules
    && let (Expr::List(positions), Expr::List(values)) =
      (pattern.as_ref(), replacement.as_ref())
    && positions.len() == values.len()
  {
    return None;
  }
  let rules: Vec<&Expr> = match rules {
    Expr::List(items) => items.iter().collect(),
    rule @ Expr::Rule { .. } => vec![rule],
    _ => return None,
  };
  rules.into_iter().find_map(|rule| {
    let Expr::Rule {
      pattern,
      replacement,
    } = rule
    else {
      return None;
    };
    let Expr::List(values) = replacement.as_ref() else {
      return None;
    };
    let is_index = |e: &Expr| matches!(e, Expr::Integer(_));
    let single = match pattern.as_ref() {
      Expr::Integer(_) => true,
      Expr::List(position) if position.iter().all(is_index) => {
        !position.is_empty()
      }
      Expr::List(positions)
        if positions
          .iter()
          .all(|p| matches!(p, Expr::List(p) if p.iter().all(is_index)))
          && positions.len() != values.len() =>
      {
        false
      }
      _ => return None,
    };
    Some(crate::syntax::format_message_slots(
      if single {
        "SparseArray::valnl: The value specified by the rule {} should not \
         be a List."
      } else {
        "SparseArray::rule1: The rule {} is not of the form indices -> \
         values."
      },
      &[rule],
    ))
  })
}

/// Whether an expression is a real number itself, not a constant like `Pi`.
fn is_number_literal(e: &Expr) -> bool {
  matches!(e, Expr::Real(_) | Expr::BigFloat(..))
    || crate::functions::math_ast::expr_to_rational(e).is_some()
}

/// The number of indices in the first explicit position of the rules of a
/// sparse array, which sets the rank when its dimension is a single number.
fn sparse_rules_rank(rules: &[&Expr]) -> usize {
  rules
    .iter()
    .find_map(|rule| match rule {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        match pattern.as_ref() {
          Expr::List(p) => match p.first() {
            // (A list of positions shares its values.)
            Some(Expr::List(first)) => Some(first.len()),
            _ => Some(p.len()),
          },
          Expr::Integer(_) => Some(1),
          _ => None,
        }
      }
      _ => None,
    })
    .unwrap_or(1)
}

fn is_graph_object(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if name == "Graph"
      && matches!(&args[..], [Expr::List(_), Expr::List(_), ..])
      || name == "BooleanFunction"
        && crate::functions::predicate_ast::is_fully_atomic_object(e))
}

/// The dimensions `SparseArray::posd` reports: a scalar dimension is
/// spelled out to the rank of the rules' positions (`{4, 4}`
/// for `{5, 1} -> 1` with dimension 4).
fn sparse_array_message_dims(rules: &Expr, dims: &Expr) -> Expr {
  let Expr::Integer(_) = dims else {
    return dims.clone();
  };
  let rank = match rules {
    Expr::List(rules) => sparse_rules_rank(&rules.iter().collect::<Vec<_>>()),
    rule => sparse_rules_rank(&[rule]),
  };
  Expr::List(vec![dims.clone(); rank].into())
}

/// `name::normal` for an atomic first argument of a sorting function,
/// reported under its own name (not the `Sort` it delegates to).
fn sort_atom_normal(name: &str, args: &[Expr]) -> Option<Expr> {
  // An association is atomic too, but sorts by value.
  let atom = !matches!(&args[0], Expr::Association(_))
    && matches!(
      crate::evaluator::evaluate_function_call_ast("AtomQ", &args[..1]),
      Ok(Expr::Identifier(ref t)) if t == "True"
    );
  if !atom {
    return None;
  }
  let call = unevaluated(name, args);
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{name}::normal: Nonatomic expression expected at position 1 in "),
    &call,
    ".",
  ));
  Some(call)
}

/// A call with more arguments than the function takes, reported with
/// `::argct`.
fn argument_count_refused(name: &str, args: &[Expr]) -> Expr {
  crate::emit_message(&format!(
    "{name}::argct: {name} called with {} arguments.",
    args.len()
  ));
  unevaluated(name, args)
}
