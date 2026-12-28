use super::*;
use std::cell::RefCell;

// Thread-local stack of accumulated bindings from outer FunctionCall arg loops.
// Used by Orderless matching with Optional patterns to check compatibility
// with already-bound variables from outer pattern contexts.
thread_local! {
  /// How many hold heads (`Hold`, `Defer`, …) the single-rule replacement
  /// walk is currently inside. A rule that fires in there has its
  /// right-hand side inserted as is: `Hold[f[1]] /. f[x_] :> g[x + 1]` is
  /// `Hold[g[1 + 1]]`, the evaluation being the held expression's to do.
  static REPLACE_HOLD_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
  static MATCH_CONTEXT: RefCell<Vec<Vec<(String, Expr)>>> = const { RefCell::new(Vec::new()) };
  /// Stack of LHS Condition expressions active during pattern matching.
  /// When the top of the stack is `Some`, `match_args_with_sequences`
  /// substitutes the current candidate bindings into the condition and
  /// evaluates it. A definite `False` triggers backtracking, while
  /// `True` or any unevaluated result (because some variables are still
  /// unbound at this recursion level) allows the match to propagate
  /// upward for a final check at the outermost level.
  ///
  /// Each entry records the evaluation depth (`crate::RECURSION_DEPTH`) at
  /// which it was pushed: only matching at that same depth belongs to the
  /// guarded pattern. Matching reached through a nested evaluation — the
  /// condition's own `MatchQ[h[a], h[__g]]`, a `PatternTest`, a sequence
  /// test — is an unrelated match and must not see the guard.
  /// The third field lists the guarded pattern's variable names the
  /// condition mentions: the condition is only tested once all of them are
  /// bound.
  static OUTER_LHS_CONDITION: RefCell<Vec<(Expr, usize, Vec<String>)>> = const { RefCell::new(Vec::new()) };
}

fn push_outer_lhs_condition(cond: Expr, pattern: &Expr) {
  let depth = crate::RECURSION_DEPTH.with(std::cell::Cell::get);
  let names = condition_variables(&cond, pattern);
  OUTER_LHS_CONDITION.with(|s| s.borrow_mut().push((cond, depth, names)));
}

/// The pattern variables of `pattern` that the condition `cond` mentions.
fn condition_variables(cond: &Expr, pattern: &Expr) -> Vec<String> {
  fn mentions(e: &Expr, name: &str) -> bool {
    match e {
      Expr::Identifier(n) => n == name,
      _ => crate::syntax::expr_children(e)
        .into_iter()
        .any(|c| mentions(c, name)),
    }
  }
  crate::evaluator::scoping::pattern_variable_names(pattern)
    .into_iter()
    .filter(|n| mentions(cond, n))
    .collect()
}

/// The bindings of `names`, in the order `bindings` holds them.
fn bindings_of(
  bindings: &[(String, Expr)],
  names: &[String],
) -> Vec<(String, Expr)> {
  bindings
    .iter()
    .filter(|(b, _)| names.contains(b))
    .cloned()
    .collect()
}

/// Returns `true` when an LHS Condition is active for the current match and
/// the current partial bindings make it definitively evaluate to `False`.
/// In that case the caller should skip this branch and continue
/// backtracking.
fn lhs_condition_definitely_fails(bindings: &[(String, Expr)]) -> bool {
  let cond = OUTER_LHS_CONDITION.with(|stack| {
    let depth = crate::RECURSION_DEPTH.with(std::cell::Cell::get);
    match stack.borrow().last() {
      Some((cond, pushed_at, names)) if *pushed_at == depth => {
        Some((cond.clone(), names.clone()))
      }
      _ => None,
    }
  });
  let Some((cond, names)) = cond else {
    return false;
  };
  // A pattern variable the condition needs is still unbound: evaluating
  // it now would test the bare symbol, not the value it will take.
  if names.iter().any(|n| !bindings.iter().any(|(b, _)| b == n)) {
    return false;
  }
  // The same candidate is tested once: wolframscript evaluates the
  // condition a single time per binding, so its side effects and messages
  // must not repeat when the final check reaches the same bindings.
  let relevant = bindings_of(bindings, &names);
  if condition_known_true(&cond, &relevant) {
    return false;
  }
  let Ok(evaluated) = apply_bindings(&cond, bindings) else {
    return false;
  };
  if matches!(evaluated, Expr::Identifier(ref s) if s == "True") {
    CONDITION_TRUE_CACHE.with(|c| *c.borrow_mut() = Some((cond, relevant)));
    return false;
  }
  matches!(evaluated, Expr::Identifier(ref s) if s == "False")
}

thread_local! {
  /// The outer condition and the bindings of its variables that the
  /// backtracking pre-check last found True.
  static CONDITION_TRUE_CACHE: RefCell<Option<(Expr, Vec<(String, Expr)>)>> =
    const { RefCell::new(None) };
}

/// Whether the pre-check already evaluated `cond` to True for exactly these
/// bindings of its variables.
fn condition_known_true(cond: &Expr, relevant: &[(String, Expr)]) -> bool {
  CONDITION_TRUE_CACHE.with(|c| {
    c.borrow()
      .as_ref()
      .is_some_and(|(cached, cached_bindings)| {
        expr_equal(cached, cond)
          && cached_bindings.len() == relevant.len()
          && cached_bindings
            .iter()
            .zip(relevant)
            .all(|(a, b)| a.0 == b.0 && expr_equal(&a.1, &b.1))
      })
  })
}

pub fn push_match_context(bindings: &[(String, Expr)]) {
  MATCH_CONTEXT.with(|ctx| ctx.borrow_mut().push(bindings.to_vec()));
}

pub fn pop_match_context() {
  MATCH_CONTEXT.with(|ctx| ctx.borrow_mut().pop());
}

/// Check if bindings are compatible with all outer context bindings.
fn bindings_compatible_with_context(bindings: &[(String, Expr)]) -> bool {
  MATCH_CONTEXT.with(|ctx| {
    let stack = ctx.borrow();
    for level in stack.iter() {
      for (name, val) in bindings {
        if name.is_empty() {
          continue;
        }
        if let Some((_, ctx_val)) = level.iter().find(|(n, _)| n == name)
          && !expr_equal(val, ctx_val)
        {
          return false;
        }
      }
    }
    true
  })
}

/// Whether a stored parameter name is a real pattern variable rather than one
/// of the synthetic slots the assignment machinery introduces (list-pattern
/// `_lp…`, structural-pattern `__sp…`, `__opts…`, upvalue `_up…`, and the
/// empty guard-only slots). Only real variables carry the repeated-name
/// constraint of a non-linear pattern.
pub(crate) fn is_named_pattern_param(name: &str) -> bool {
  !name.is_empty() && !name.starts_with('_')
}

/// Enforce the equality constraint of a non-linear pattern such as
/// `f[i_, i_]`: every position sharing a pattern-variable name must receive
/// the same argument. Wolfram only fires such a definition when the repeated
/// slots agree, so `f[1, 2]` must not match `f[i_, i_]`.
///
/// `params` and `args` are positional; trailing guard-only slots in `params`
/// (which have no argument) are ignored.
pub(crate) fn repeated_params_agree(params: &[String], args: &[Expr]) -> bool {
  let mut seen: Vec<(&str, &Expr)> = Vec::new();
  for (name, arg) in params.iter().zip(args.iter()) {
    if !is_named_pattern_param(name) {
      continue;
    }
    match seen.iter().find(|(n, _)| *n == name.as_str()) {
      Some((_, first)) => {
        if !expr_equal(first, arg) {
          return false;
        }
      }
      None => seen.push((name.as_str(), arg)),
    }
  }
  true
}

/// The set of position pairs a rule forces to be equal, as index pairs
/// `(i, j)` with `i < j` sharing a pattern-variable name. Used to order
/// non-linear definitions ahead of the structurally identical linear ones.
pub(crate) fn repeated_param_pairs(params: &[String]) -> Vec<(usize, usize)> {
  let mut pairs = Vec::new();
  for i in 0..params.len() {
    if !is_named_pattern_param(&params[i]) {
      continue;
    }
    for j in (i + 1)..params.len() {
      if params[i] == params[j] {
        pairs.push((i, j));
      }
    }
  }
  pairs
}

/// Merge new bindings into existing bindings, checking for consistency.
/// If a variable name already has a binding, the new value must be
/// structurally equal. Returns false if there is a conflict.
pub(crate) fn merge_bindings(
  existing: &mut Vec<(String, Expr)>,
  new: Vec<(String, Expr)>,
) -> bool {
  for (name, value) in new {
    if name.is_empty() {
      continue;
    }
    if let Some((_, existing_value)) =
      existing.iter_mut().find(|(n, _)| *n == name)
    {
      // Every `OptionsPattern[…]` slot reports the options it matched
      // under this reserved key. Several slots
      // (`f[{a : OptionsPattern[]}, {b : OptionsPattern[]}]`) don't
      // conflict: their options are pooled, the earlier slot's first.
      if name == "__OptionsPattern__" {
        if let (Expr::List(old), Expr::List(more)) = (&*existing_value, &value)
        {
          let mut pooled = old.to_vec();
          pooled.extend(more.iter().cloned());
          *existing_value = Expr::List(pooled.into());
        }
        continue;
      }
      if !expr_equal(existing_value, &value) {
        return false;
      }
      // Already bound to the same value, skip duplicate
    } else {
      existing.push((name, value));
    }
  }
  true
}

/// Drill into an association with one lookup per key — what
/// `assoc[k1, k2, …]` means, the same as `assoc[k1][k2]…`.
///
/// A key no association holds gives `Missing["KeyAbsent", key]`. Once the
/// value reached is no longer an association, the keys still to come apply
/// to it the way `f[a][b]` does, which is where the Wolfram Language leaves
/// them: `<|"a" -> {1, 2}|>["a", 3]` is `{1, 2}[3]`.
pub fn association_lookup_chain(pairs: &[(Expr, Expr)], keys: &[Expr]) -> Expr {
  lookup_chain_from(Expr::Association(pairs.to_vec()), keys).unwrap_or_else(
    || Expr::CurriedCall {
      func: Box::new(Expr::Association(pairs.to_vec())),
      args: keys.to_vec(),
    },
  )
}

/// [`association_lookup_chain`] continued from a value already in hand.
/// `None` when the keys go on past the innermost association, which leaves
/// the whole call as it is.
fn lookup_chain_from(mut current: Expr, keys: &[Expr]) -> Option<Expr> {
  for key in keys {
    let Expr::Association(items) = &current else {
      return None;
    };
    let key_str = expr_to_string(key);
    match items.iter().find(|(k, _)| expr_to_string(k) == key_str) {
      Some((k, value)) => {
        current =
          crate::functions::association_ast::assoc_entry_value(k, value);
      }
      None => {
        return Some(call("Missing", vec![str_expr("KeyAbsent"), key.clone()]));
      }
    }
  }
  Some(current)
}

/// How far [`association_nested_access`] got while the store was borrowed.
enum ChainStep {
  /// The symbol holds no association.
  NotAnAssociation,
  /// A key was absent; the index is the key that was missing.
  Missing(usize),
  /// A value was reached. `next` is the first key still to apply — the end
  /// of the chain normally, or where it stopped being an association.
  Value { value: Expr, next: usize },
  /// A delayed entry was reached. It has to be evaluated outside the
  /// borrow, then the keys from `next` on applied to what it yields.
  Delayed { key: Expr, value: Expr, next: usize },
}

/// Perform nested access on an association held by a symbol:
/// `assoc["a", "b"]` -> `assoc["a"]["b"]`.
///
/// The whole chain is walked inside the store, so only the value it ends on
/// is copied. A symbol's value is read on every call whose head is that
/// symbol, and an association can be large — a WLJS Notebook cell holds its
/// whole text, a `UObject` its icon image — so copying it to read one key
/// made every lookup cost the size of the whole thing.
pub fn association_nested_access(
  var_name: &str,
  keys: &[Expr],
) -> Result<Expr, InterpreterError> {
  let key_strs: Vec<String> = keys.iter().map(expr_to_string).collect();
  let step = ENV.with(|e| {
    let env = e.borrow();
    let Some(stored) = env.get(var_name) else {
      return ChainStep::NotAnAssociation;
    };
    // The first key is resolved against whichever of the two shapes the
    // store holds; from there on it is an ordinary expression walk. Keys of
    // the string-keyed shape are in input form (strings keep their quotes),
    // so they are parsed back rather than wrapped in an Identifier.
    let mut current: &Expr = match stored {
      StoredValue::Association(pairs) => {
        let Some(first) = key_strs.first() else {
          return ChainStep::NotAnAssociation;
        };
        match pairs.iter().find(|(k, _)| k == first) {
          Some((k, value)) => {
            let key = string_to_expr(k).unwrap_or(Expr::Identifier(k.clone()));
            if is_delayed_entry(&key, value) {
              return ChainStep::Delayed {
                key,
                value: value.clone(),
                next: 1,
              };
            }
            value
          }
          None => return ChainStep::Missing(0),
        }
      }
      StoredValue::ExprVal(value @ Expr::Association(_)) => value,
      _ => return ChainStep::NotAnAssociation,
    };
    // `StoredValue::Association` already consumed the first key.
    let start = usize::from(matches!(stored, StoredValue::Association(_)));
    let mut next = start;
    for (i, key_str) in key_strs.iter().enumerate().skip(start) {
      let Expr::Association(items) = current else {
        break;
      };
      match items.iter().find(|(k, _)| expr_to_string(k) == *key_str) {
        Some((k, value)) => {
          if is_delayed_entry(k, value) {
            return ChainStep::Delayed {
              key: k.clone(),
              value: value.clone(),
              next: i + 1,
            };
          }
          current = value;
          next = i + 1;
        }
        None => return ChainStep::Missing(i),
      }
    }
    ChainStep::Value {
      value: current.clone(),
      next,
    }
  });
  // The borrow is released before anything is evaluated: a delayed entry
  // (`a["k"] := …`) runs arbitrary code, which reads the store again.
  let whole_call = || {
    Ok(Expr::CurriedCall {
      func: Box::new(crate::evaluator::evaluate_expr_to_expr(
        &Expr::Identifier(var_name.to_string()),
      )?),
      args: keys.to_vec(),
    })
  };
  match step {
    ChainStep::NotAnAssociation => Err(InterpreterError::EvaluationError(
      format!("{var_name} is not an association"),
    )),
    ChainStep::Missing(i) => Ok(call(
      "Missing",
      vec![str_expr("KeyAbsent"), keys[i].clone()],
    )),
    ChainStep::Value { value, next } => {
      lookup_chain_from(value, &keys[next..]).map_or_else(whole_call, Ok)
    }
    ChainStep::Delayed { key, value, next } => {
      let current =
        crate::functions::association_ast::assoc_entry_value(&key, &value);
      lookup_chain_from(current, &keys[next..]).map_or_else(whole_call, Ok)
    }
  }
}

/// Does reading this entry mean evaluating it? `a["k"] := …` stores its
/// right-hand side behind a `key :> value` marker, and every lookup runs it.
fn is_delayed_entry(key: &Expr, value: &Expr) -> bool {
  matches!(
    value,
    Expr::RuleDelayed { pattern, .. }
      if crate::syntax::assoc_marker_matches(key, pattern)
  )
}

/// Check if a pattern Expr contains any Expr::Pattern nodes (named blanks like n_).
/// Whether `expr` holds anything that makes it a pattern rather than a
/// literal: a pattern object `contains_pattern` recognizes, or one of the
/// pattern heads that can stand among literal arguments.
pub(crate) fn has_pattern_construct(expr: &Expr) -> bool {
  if contains_pattern(expr) {
    return true;
  }
  if let Expr::FunctionCall { name, .. } = expr
    && matches!(
      name.as_str(),
      "PatternSequence"
        | "OrderlessPatternSequence"
        | "Verbatim"
        | "HoldPattern"
        | "KeyValuePattern"
        | "Condition"
        | "Longest"
        | "Shortest"
        | "Pattern"
    )
  {
    return true;
  }
  crate::syntax::expr_children(expr)
    .iter()
    .any(|c| has_pattern_construct(c))
}

pub fn contains_pattern(expr: &Expr) -> bool {
  match expr {
    Expr::Pattern { .. }
    | Expr::PatternOptional { .. }
    | Expr::PatternTest { .. } => true,
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      ..
    } => true,
    Expr::FunctionCall { name, .. } if name == "Alternatives" => true,
    // Sequence patterns count too — Repeated[p] / RepeatedNull[p] /
    // BlankSequence[] / BlankNullSequence[] let the pattern consume a
    // variable number of args without themselves being Expr::Pattern.
    // OptionsPattern[…] is also a sequence pattern (matches zero or more
    // Rule/RuleDelayed args).
    // Except[c] and PatternTest[p, f] constrain what matches without
    // necessarily holding a blank themselves — `Except[3]` and
    // `Except[0]?NumericQ` are patterns even though every argument is a
    // literal, so the head has to be recognized on its own.
    //
    // `Blank`/`Pattern`/`Optional` round out the FullForm a pattern
    // survives as once it has been through Mathematica's own dump-and-reload
    // (e.g. a `SaveDefinitions -> True` Manipulate's recovered
    // initialization): `x_` becomes `Pattern[x, Blank[]]`, `x_Integer`
    // becomes `Pattern[x, Blank[Integer]]`, and `x_Integer:1` becomes
    // `Optional[Pattern[x, Blank[Integer]], 1]`. Without recognizing these
    // names here, a compound custom-head pattern built entirely from them —
    // `GeneralCARule[Pattern[rule, Blank[]], Optional[Pattern[r,
    // Blank[Integer]], 1]]` — reports no pattern at all (every sub-call's
    // own args are themselves plain, unrecognized identifiers/calls), so the
    // caller treats the whole argument as a literal to `SameQ`-compare
    // instead of routing it through the structural matcher. The definition
    // then never matches anything and every call is left unevaluated.
    Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "Repeated"
          | "RepeatedNull"
          | "BlankSequence"
          | "BlankNullSequence"
          | "OptionsPattern"
          | "Except"
          | "PatternTest"
          | "Blank"
          | "Pattern"
          | "Optional"
      ) =>
    {
      true
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_pattern(left) || contains_pattern(right)
    }
    // A pattern as the head (`x_[t]`, `h_[3]`) is stored in the call's name,
    // and `x_'` keeps `x_` as a name; no symbol name contains `_`.
    Expr::FunctionCall { name, .. } if name.contains('_') => true,
    Expr::Identifier(name) if name.contains('_') => true,
    Expr::FunctionCall { args, .. } => args.iter().any(contains_pattern),
    Expr::CurriedCall { func, args } => {
      contains_pattern(func) || args.iter().any(contains_pattern)
    }
    Expr::List(items) => items.iter().any(contains_pattern),
    Expr::Comparison { operands, .. } => operands.iter().any(contains_pattern),
    Expr::UnaryOp { operand, .. } => contains_pattern(operand),
    // Patterns can appear inside Rule/RuleDelayed operands (e.g. the
    // `x_` in `KeyValuePattern[{"a" -> x_}]`) and inside Association
    // key/value pairs; recurse so these are detected.
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => contains_pattern(pattern) || contains_pattern(replacement),
    Expr::Association(pairs) => pairs
      .iter()
      .any(|(k, v)| contains_pattern(k) || contains_pattern(v)),
    _ => false,
  }
}

/// Try AST-based structural pattern matching for a single rule on an expression.
/// Returns Some(result) if the pattern matched and was replaced.
fn try_ast_pattern_replace(
  expr: &Expr,
  pattern: &Expr,
  replacement: &Expr,
  condition: Option<&str>,
) -> Result<Option<Expr>, InterpreterError> {
  stacker::maybe_grow(2 * 1024 * 1024, 4 * 1024 * 1024, || {
    try_ast_pattern_replace_impl(expr, pattern, replacement, condition)
  })
}

/// Rebuild a call from a (possibly rewritten) head and its recursed arguments.
/// ReplaceAll treats a compound's head as an ordinary subexpression, so a rule
/// like `x_Symbol :> f[x]` rewrites `h` inside `h[a]`. A symbol head keeps the
/// `FunctionCall` form; any other head becomes a `CurriedCall`, matching
/// Wolfram's `f[h][args]`.
pub(crate) fn rebuild_call_with_head(head: Expr, args: Vec<Expr>) -> Expr {
  if let Expr::Identifier(h) = &head {
    Expr::FunctionCall {
      name: h.clone(),
      args: args.into(),
    }
  } else {
    Expr::CurriedCall {
      func: Box::new(head),
      args,
    }
  }
}

/// Rebuild a rule under a new head, with its two parts replaced through as
/// well. `Rule -> List` turns `1 -> 2` into `{1, 2}`, `Rule -> f` into
/// `f[1, 2]`.
fn rule_with_new_head(
  parts: &[Expr],
  pattern_sym: &str,
  replacement: &Expr,
) -> Expr {
  let new_parts: Vec<Expr> = parts
    .iter()
    .map(|p| {
      try_symbol_replace_all(p, pattern_sym, replacement)
        .unwrap_or_else(|| p.clone())
    })
    .collect();
  build_with_head(new_parts, replacement)
}

/// `parts` under `replacement` as their head: `List` rebuilds a list, a
/// symbol a plain call, and anything else the curried form `(head)[parts]`.
/// The parts are used as given — no further replacement is run on them.
fn build_with_head(parts: Vec<Expr>, replacement: &Expr) -> Expr {
  match replacement {
    Expr::Identifier(head) if head == "List" => Expr::List(parts.into()),
    Expr::Identifier(head) => Expr::FunctionCall {
      name: head.clone(),
      args: parts.into(),
    },
    other => Expr::CurriedCall {
      func: Box::new(other.clone()),
      args: parts,
    },
  }
}

/// Multi-rule variant of head replacement: run the rules against a compound's
/// head symbol and return the rewritten head, or `None` when no rule matched
/// it. Literal `head -> x` rules are handled by the per-arm head loops that
/// call this; this covers blank patterns such as `x_Symbol :> f[x]`.
fn multi_replace_head(
  name: &str,
  rules: &RuleSet<'_>,
  held: bool,
) -> Result<Option<Expr>, InterpreterError> {
  let head = id_expr(name);
  let new_head = apply_replace_all_multi_ast_impl(&head, rules, held)?;
  if expr_equal(&new_head, &head) {
    Ok(None)
  } else {
    Ok(Some(new_head))
  }
}

/// Flatten a chain of same-operator `BinaryOp` nodes (a Flat operator such as
/// Plus or Times) into its operand list, e.g. `(a + b) + c` → `[a, b, c]`.
fn collect_flat_binary_operands(
  expr: &Expr,
  op: BinaryOperator,
  out: &mut Vec<Expr>,
) {
  if let Expr::BinaryOp {
    op: e_op,
    left,
    right,
  } = expr
    && *e_op == op
  {
    collect_flat_binary_operands(left, op, out);
    collect_flat_binary_operands(right, op, out);
  } else {
    out.push(expr.clone());
  }
}

fn try_ast_pattern_replace_impl(
  expr: &Expr,
  pattern: &Expr,
  replacement: &Expr,
  condition: Option<&str>,
) -> Result<Option<Expr>, InterpreterError> {
  // Check if pattern contains any Expr::Pattern nodes
  if !contains_pattern(pattern) {
    return Ok(None);
  }

  // First try matching the entire expression (top-level match). This still
  // lets a structured pattern like `Rational[a_, b_]` match the whole atom.
  if let Some(result) =
    try_ast_pattern_replace_single(expr, pattern, replacement, condition)?
  {
    return Ok(Some(result));
  }

  // Rational and Complex are atoms: their numerator/denominator and
  // real/imaginary parts are not subexpressions, so once the whole atom fails
  // to match we must not recurse into them (e.g. `1/2 /. x_Integer -> z`
  // stays `1/2`, not `z/z`).
  if is_replacement_atom(expr) {
    return Ok(None);
  }
  if matches!(expr, Expr::Graphics { .. }) {
    return replace_in_nested_graphic(expr);
  }

  // If top-level didn't match, recurse into sub-expressions. `recurse`
  // descends into one child, setting `matched` when that child changed.
  let recurse =
    |e: &Expr, matched: &mut bool| -> Result<Expr, InterpreterError> {
      Ok(
        match try_ast_pattern_replace(e, pattern, replacement, condition)? {
          Some(r) => {
            *matched = true;
            r
          }
          None => e.clone(),
        },
      )
    };
  match expr {
    Expr::List(items) => {
      let mut results = Vec::new();
      let mut any_matched = false;
      for item in items {
        results.push(recurse(item, &mut any_matched)?);
      }
      // The `List` head is itself a subexpression: `{a} /. x_Symbol :> f[x]`
      // becomes `f[List][f[a]]`. Keep the `List` node when the head is intact.
      let new_head = recurse(&id_expr("List"), &mut any_matched)?;
      if any_matched {
        Ok(Some(match new_head {
          Expr::Identifier(ref h) if h == "List" => Expr::List(results.into()),
          other => rebuild_call_with_head(other, results),
        }))
      } else {
        Ok(None)
      }
    }
    Expr::FunctionCall { name, args } => {
      let mut new_args = Vec::new();
      let mut any_matched = false;
      // A replacement inside an argument the head holds (Hold, HoldForm, a
      // HoldAll user head, Function, …) is left unevaluated.
      let holds_all = is_hold_head(name);
      let recursed: Result<(), InterpreterError> = (|| {
        for (i, arg) in args.iter().enumerate() {
          let holds = holds_all || crate::evaluator::holds_argument_at(name, i);
          if holds {
            REPLACE_HOLD_DEPTH.with(|d| d.set(d.get() + 1));
          }
          let result = recurse(arg, &mut any_matched);
          if holds {
            REPLACE_HOLD_DEPTH.with(|d| d.set(d.get() - 1));
          }
          new_args.push(result?);
        }
        Ok(())
      })();
      recursed?;
      // The head `name` is a subexpression too: `h[a] /. x_Symbol :> f[x]`
      // becomes `f[h][f[a]]`.
      let new_head =
        recurse(&Expr::Identifier(name.clone()), &mut any_matched)?;
      if any_matched {
        Ok(Some(rebuild_call_with_head(new_head, new_args)))
      } else {
        Ok(None)
      }
    }
    // Curried calls (e.g. `s[a][b][c]`) need the same descend-into-children
    // treatment as `FunctionCall`, otherwise patterns matching against the
    // outer curried structure can never fire on inner positions.
    Expr::CurriedCall { func, args } => {
      let mut any_matched = false;
      let new_func =
        match try_ast_pattern_replace(func, pattern, replacement, condition)? {
          Some(r) => {
            any_matched = true;
            r
          }
          None => (**func).clone(),
        };
      let mut new_args = Vec::new();
      for arg in args {
        if let Some(result) =
          try_ast_pattern_replace(arg, pattern, replacement, condition)?
        {
          new_args.push(result);
          any_matched = true;
        } else {
          new_args.push(arg.clone());
        }
      }
      if any_matched {
        // A head rewritten to a symbol makes an ordinary call:
        // `Defer[Int][u, x] /. Defer[Int] -> Int` is `Int[u, x]`.
        Ok(Some(rebuild_call_with_head(new_func, new_args)))
      } else {
        Ok(None)
      }
    }
    // Recurse into BinaryOp children. Inside a held expression (e.g.
    // `Hold[a + b]`) infix operators stay as `BinaryOp` nodes rather than the
    // normalized `Plus[...]` form, so the structural replacement must descend
    // here too, otherwise `Hold[a + b] /. x_ + y_ -> x*y` never fires.
    Expr::BinaryOp { op, left, right } => {
      // The matcher only handles `Plus[...]`-style FunctionCall values, not the
      // BinaryOp form a held operator keeps. Try matching the whole node via
      // its FunctionCall equivalent first (so `Hold[a + b] /. x_ + y_ -> x*y`
      // matches the `a + b`), then fall back to recursing into the children.
      // Flat operators (Plus/Times/And/Or) are flattened so a chain like
      // `a + b + c` matches `x_ + y_` as Plus[a, b, c] (x=a, y=b+c), the same
      // as the unheld form.
      let func_name = binary_op_to_func_name(*op);
      if !func_name.is_empty() {
        let args: Vec<Expr> = if func_name == "Plus" {
          crate::functions::expr_form::collect_additive_children(expr)
        } else if matches!(func_name, "Times" | "And" | "Or") {
          let mut operands = Vec::new();
          collect_flat_binary_operands(expr, *op, &mut operands);
          operands
        } else {
          vec![(**left).clone(), (**right).clone()]
        };
        let as_call = call(func_name, args);
        if let Some(result) = try_ast_pattern_replace_single(
          &as_call,
          pattern,
          replacement,
          condition,
        )? {
          return Ok(Some(result));
        }
        // A rule may target the operator's head symbol itself, e.g.
        // `Hold[a + b] /. Plus -> Times` → `Hold[a*b]`. Replace the head and,
        // as ReplaceAll processes every position, the operands too, then
        // rebuild as the corresponding FunctionCall.
        let head_sym = id_expr(func_name);
        if let Some(new_head) = try_ast_pattern_replace_single(
          &head_sym,
          pattern,
          replacement,
          condition,
        )? {
          let Expr::FunctionCall { args, .. } = &as_call else {
            unreachable!("as_call is a FunctionCall");
          };
          let new_args: Vec<Expr> = args
            .iter()
            .map(|a| {
              Ok(
                try_ast_pattern_replace(a, pattern, replacement, condition)?
                  .unwrap_or_else(|| a.clone()),
              )
            })
            .collect::<Result<_, InterpreterError>>()?;
          return Ok(Some(rebuild_call_with_head(new_head, new_args)));
        }
      }
      let mut any_matched = false;
      let new_left =
        match try_ast_pattern_replace(left, pattern, replacement, condition)? {
          Some(r) => {
            any_matched = true;
            r
          }
          None => (**left).clone(),
        };
      let new_right = match try_ast_pattern_replace(
        right,
        pattern,
        replacement,
        condition,
      )? {
        Some(r) => {
          any_matched = true;
          r
        }
        None => (**right).clone(),
      };
      if any_matched {
        Ok(Some(binop(*op, new_left, new_right)))
      } else {
        Ok(None)
      }
    }
    // ReplaceAll is structural: it must descend into the pattern and
    // replacement of a `Rule`/`RuleDelayed` subexpression, so e.g.
    // `{k -> 1.5} /. x_Real :> Round[x]` reaches the `1.5`.
    Expr::Rule {
      pattern: sub_pat,
      replacement: sub_rep,
    } => {
      let mut any = false;
      let np = recurse(sub_pat, &mut any)?;
      let nr = recurse(sub_rep, &mut any)?;
      let new_head = recurse(&id_expr("Rule"), &mut any)?;
      if any {
        Ok(Some(match new_head {
          Expr::Identifier(ref h) if h == "Rule" => rule_expr(np, nr),
          other => rebuild_call_with_head(other, vec![np, nr]),
        }))
      } else {
        Ok(None)
      }
    }
    Expr::RuleDelayed {
      pattern: sub_pat,
      replacement: sub_rep,
    } => {
      let mut any = false;
      let np = recurse(sub_pat, &mut any)?;
      let nr = recurse(sub_rep, &mut any)?;
      let new_head = recurse(&id_expr("RuleDelayed"), &mut any)?;
      if any {
        Ok(Some(match new_head {
          Expr::Identifier(ref h) if h == "RuleDelayed" => {
            rule_delayed_expr(np, nr)
          }
          other => rebuild_call_with_head(other, vec![np, nr]),
        }))
      } else {
        Ok(None)
      }
    }
    // `!x /. x_ -> ...` descends into the operand.
    Expr::UnaryOp { op, operand } => {
      let mut any = false;
      let no = recurse(operand, &mut any)?;
      if any {
        Ok(Some(Expr::UnaryOp {
          op: *op,
          operand: Box::new(no),
        }))
      } else {
        Ok(None)
      }
    }
    // A pure function holds its body.
    Expr::Function { body } => {
      let mut any = false;
      REPLACE_HOLD_DEPTH.with(|d| d.set(d.get() + 1));
      let nb = recurse(body, &mut any);
      REPLACE_HOLD_DEPTH.with(|d| d.set(d.get() - 1));
      let nb = nb?;
      if any {
        Ok(Some(Expr::Function { body: Box::new(nb) }))
      } else {
        Ok(None)
      }
    }
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      let mut any = false;
      REPLACE_HOLD_DEPTH.with(|d| d.set(d.get() + 1));
      let nb = recurse(body, &mut any);
      REPLACE_HOLD_DEPTH.with(|d| d.set(d.get() - 1));
      let nb = nb?;
      if any {
        Ok(Some(Expr::NamedFunction {
          params: params.clone(),
          body: Box::new(nb),
          bracketed: *bracketed,
        }))
      } else {
        Ok(None)
      }
    }
    // `<|k -> 1.5|> /. x_Real :> ...` descends into every value; the keys
    // are no parts of the association.
    Expr::Association(pairs) => {
      let mut any = false;
      let mut new_pairs = Vec::with_capacity(pairs.len());
      for (k, v) in pairs {
        let nv = recurse(v, &mut any)?;
        new_pairs.push((k.clone(), keep_delayed_key(k, v, nv)));
      }
      let new_head = recurse(&id_expr("Association"), &mut any)?;
      if any {
        Ok(Some(association_with_head(new_head, new_pairs)))
      } else {
        Ok(None)
      }
    }
    // A symbolic comparison stays unevaluated: it is the call
    // `Equal[a, b]` / `Inequality[a, Less, b, …]`, and `/.` descends into it
    // like into any call, its head included
    // (`{x[s] == 1} /. f_[s] :> f`, `(a == b) /. x_Symbol :> g[x]`).
    Expr::Comparison {
      operands,
      operators,
    } => {
      let (head, args) =
        crate::syntax::comparison_head_and_args(operands, operators);
      let call_form = Expr::FunctionCall {
        name: head,
        args: args.into(),
      };
      try_ast_pattern_replace_impl(&call_form, pattern, replacement, condition)
    }
    Expr::Part { expr: part, index } => {
      let mut any = false;
      let ne = recurse(part, &mut any)?;
      let ni = recurse(index, &mut any)?;
      if any {
        Ok(Some(Expr::Part {
          expr: Box::new(ne),
          index: Box::new(ni),
        }))
      } else {
        Ok(None)
      }
    }
    Expr::CompoundExpr(stmts) => {
      let mut any = false;
      let mut new_stmts = Vec::with_capacity(stmts.len());
      for st in stmts {
        new_stmts.push(recurse(st, &mut any)?);
      }
      if any {
        Ok(Some(Expr::CompoundExpr(new_stmts)))
      } else {
        Ok(None)
      }
    }
    _ => Ok(None),
  }
}

/// Check if a function has the OneIdentity attribute (builtin or user-defined).
/// Check if a symbol has the Protected attribute (builtin or user-defined).
pub fn is_symbol_protected(name: &str) -> bool {
  let builtin = get_builtin_attributes(name);
  let builtin_protected = builtin.contains(Attributes::Protected);
  // `Unprotect` records the removal in FUNC_ATTRS_REMOVED so the builtin's
  // baseline can be temporarily overridden without losing it.
  let removed = crate::func_attrs_removed_contains(name, Attributes::Protected);
  if builtin_protected && !removed {
    return true;
  }
  crate::func_attrs_contains(name, Attributes::Protected)
}

fn has_one_identity(name: &str) -> bool {
  let builtin = get_builtin_attributes(name);
  if builtin.contains(Attributes::OneIdentity) {
    return true;
  }
  crate::func_attrs_contains(name, Attributes::OneIdentity)
}

/// Look up a user-defined `Default[f, position]` (or position-less
/// `Default[f]`) value via the existing DownValue dispatch. Returns the
/// stored default if one was set with `Default[f, ...] = value`, or None
/// otherwise.
fn lookup_user_default(
  func_name: &str,
  position: usize,
  total_args: usize,
) -> Option<Expr> {
  // Try Default[f, position, total_args], Default[f, position], Default[f]
  // matching Wolfram's lookup chain.
  for default_args in [
    vec![
      id_expr(func_name),
      Expr::Integer(position as i128),
      Expr::Integer(total_args as i128),
    ],
    vec![id_expr(func_name), Expr::Integer(position as i128)],
    vec![id_expr(func_name)],
  ] {
    let call = call("Default", default_args);
    if let Ok(result) = crate::evaluator::evaluate_expr_to_expr(&call) {
      // If evaluation produced something other than the unevaluated form,
      // a user-defined Default fired.
      let call_str = expr_to_string(&call);
      let result_str = expr_to_string(&result);
      if result_str != call_str {
        return Some(result);
      }
    }
  }
  None
}

/// Map a BinaryOperator to the corresponding Wolfram Language function name.
fn binary_op_to_func_name(op: BinaryOperator) -> &'static str {
  match op {
    BinaryOperator::Plus => "Plus",
    BinaryOperator::Times => "Times",
    BinaryOperator::Power => "Power",
    BinaryOperator::And => "And",
    BinaryOperator::Or => "Or",
    _ => "",
  }
}

/// Try OneIdentity matching: when a pattern is f[args...] and f has OneIdentity,
/// match a non-f expression by filling in defaults for PatternOptional args
/// and matching the expression against the remaining required pattern slot.
fn try_one_identity_match(
  expr: &Expr,
  pat_name: &str,
  pat_args: &[Expr],
) -> Option<Vec<(String, Expr)>> {
  if !has_one_identity(pat_name) {
    return None;
  }

  // Separate args into optional (with defaults) and required patterns.
  // `optional_bindings` holds, per optional slot index, the bindings that
  // slot contributes when it is left out (its names bound to the default).
  let mut required_indices = Vec::new();
  let mut optional_bindings: Vec<(usize, Vec<(String, Expr)>)> = Vec::new();
  let mut all_optionals_have_default = true;

  let resolve_default = |i: usize, inline: Option<&Expr>| -> Option<Expr> {
    if let Some(d) = inline {
      return Some(d.clone());
    }
    // System-determined default (_.): use Default[f, position], then the
    // position-independent Default[f], then a user-set Default[f, ...].
    crate::evaluator::dispatch::builtin_default_value_at_position(
      pat_name,
      i + 1,
    )
    .or_else(|| crate::evaluator::dispatch::builtin_default_value(pat_name))
    .or_else(|| lookup_user_default(pat_name, i + 1, pat_args.len()))
  };

  for (i, arg) in pat_args.iter().enumerate() {
    let (names, inline_default) =
      if let Expr::PatternOptional { name, default, .. } = arg {
        (vec![name.clone()], default.as_deref())
      } else if let Some((inner, default)) = optional_call_parts(arg) {
        // A general `Optional[p, d]` slot (`x___:0`, `_?NumericQ:2`, …):
        // leaving it out binds every name in `p` to the default.
        let mut names = Vec::new();
        pattern_binding_names(inner, &mut names);
        (names, default)
      } else {
        required_indices.push(i);
        continue;
      };
    match resolve_default(i, inline_default) {
      Some(def) => optional_bindings.push((
        i,
        names
          .into_iter()
          .filter(|n| !n.is_empty())
          .map(|n| (n, def.clone()))
          .collect(),
      )),
      // `x_.` with no inline default and no Default[f] defined:
      // the optional cannot fire, so OneIdentity does not apply.
      None => all_optionals_have_default = false,
    }
  }

  // Per the Wolfram docs, OneIdentity only short-circuits a match when at
  // least one pattern slot has a default value (`x_:c` or `x_.`). Without
  // any such optional slot — or if any `x_.` has no resolvable default —
  // OneIdentity does not collapse the match.
  if optional_bindings.is_empty() || !all_optionals_have_default {
    return None;
  }

  let defaults_except = |skip: Option<usize>| -> Vec<(String, Expr)> {
    optional_bindings
      .iter()
      .filter(|(idx, _)| Some(*idx) != skip)
      .flat_map(|(_, b)| b.iter().cloned())
      .collect()
  };

  // OneIdentity: if there's exactly one required (non-optional) pattern slot,
  // try matching the expression against it
  if required_indices.len() == 1 {
    let req_pat = &pat_args[required_indices[0]];
    if let Some(mut req_bindings) = match_pattern(expr, req_pat)
      && merge_bindings(&mut req_bindings, defaults_except(None))
    {
      return Some(req_bindings);
    }
    return None;
  }

  // All slots optional (e.g. Times[a_., b_.]): pick one optional to take the
  // expression while every other optional uses its default.
  if required_indices.is_empty() {
    for (target_idx, target_arg) in pat_args.iter().enumerate() {
      let inner_pat = match target_arg {
        Expr::PatternOptional { name, head, .. } => Expr::Pattern {
          name: name.clone(),
          head: head.clone(),
          blank_type: 1,
        },
        _ => match optional_call_parts(target_arg) {
          Some((inner, _)) => inner.clone(),
          None => continue,
        },
      };
      if let Some(mut req_bindings) = match_pattern(expr, &inner_pat)
        && merge_bindings(&mut req_bindings, defaults_except(Some(target_idx)))
      {
        return Some(req_bindings);
      }
    }
  }

  None
}

/// Try to match a single expression against a structural pattern.
fn try_ast_pattern_replace_single(
  value: &Expr,
  pattern: &Expr,
  replacement: &Expr,
  condition: Option<&str>,
) -> Result<Option<Expr>, InterpreterError> {
  // Unwrap a `Condition[pat, test]` LHS into its inner pattern and an
  // additional guard expression. This makes /; on the pattern side and
  // Condition[...] on the LHS behave the same way.
  let (pattern, lhs_extra_cond_expr): (&Expr, Option<Expr>) = match pattern {
    Expr::FunctionCall { name, args }
      if name == "Condition" && args.len() == 2 =>
    {
      (&args[0], Some(args[1].clone()))
    }
    _ => (pattern, None),
  };

  // Combine the legacy string-based `condition` and the LHS Condition
  // guard into a single Expr we push onto OUTER_LHS_CONDITION so that
  // `match_args_with_sequences` can backtrack through sequence splits
  // that would make the condition False. `(p /; c) :> r` against
  // `{1, 2, 1}` would otherwise lock in the first split with `b=1, c=2`
  // and reject the rule even though `b=2, c=1` satisfies `b > c`.
  let combined_cond: Option<Expr> = match (condition, &lhs_extra_cond_expr) {
    (None, None) => None,
    (Some(s), None) => crate::syntax::string_to_expr(s).ok(),
    (None, Some(e)) => Some(e.clone()),
    (Some(s), Some(e)) => match crate::syntax::string_to_expr(s) {
      Ok(parsed) => Some(call("And", vec![parsed, e.clone()])),
      Err(_) => Some(e.clone()),
    },
  };

  struct CondGuard {
    pushed: bool,
  }
  impl Drop for CondGuard {
    fn drop(&mut self) {
      if self.pushed {
        OUTER_LHS_CONDITION.with(|s| {
          s.borrow_mut().pop();
        });
      }
    }
  }

  // First try normal structural match. `combined_cond` is only pushed onto
  // OUTER_LHS_CONDITION for the duration of this match (dropped right
  // after) — it must not still be on the stack once we evaluate the
  // condition below: if the condition calls a curried function (`f[a][b]`),
  // evaluating it triggers its own, unrelated pattern matching, which must
  // not see this condition still active — otherwise it reapplies our guard
  // to its own (differently bound) candidate and recurses into evaluating
  // the condition forever.
  let bindings_opt = {
    let _guard = CondGuard {
      pushed: combined_cond.is_some(),
    };
    if let Some(ref c) = combined_cond {
      push_outer_lhs_condition(c.clone(), pattern);
    }
    match match_pattern(value, pattern) {
      Some(bindings) => Some(bindings),
      None => {
        // Try OneIdentity matching as fallback
        if let Expr::FunctionCall {
          name: pat_name,
          args: pat_args,
        } = pattern
        {
          try_one_identity_match(value, pat_name, pat_args)
        } else {
          None
        }
      }
    }
  };

  if let Some(bindings) = bindings_opt {
    // Final outer check: paths that don't go through
    // `match_args_with_sequences` (e.g. single-Blank patterns) still
    // need the condition validated once all bindings are known.
    if let Some(ref c) = combined_cond {
      let evaluated = apply_bindings(c, &bindings)?;
      if !matches!(evaluated, Expr::Identifier(ref s) if s == "True") {
        return Ok(None);
      }
    }
    return instantiate_replacement(replacement, &bindings);
  }
  Ok(None)
}

/// Instantiate a rule's right-hand side once its pattern has matched:
/// substitute the bindings, evaluate, and honor a `/;` guard on the
/// replacement. `x_ :> body /; test` only applies when `test` comes out
/// True with the bindings in place; otherwise the rule is passed over as if
/// it had not matched (`None`). The guard may also sit inside the scoping
/// construct that binds its names — `x_ :> With[{y = x}, y^2 /; y > 2]` —
/// which evaluating the construct surfaces as a `Condition` result.
pub fn instantiate_replacement(
  replacement: &Expr,
  bindings: &[(String, Expr)],
) -> Result<Option<Expr>, InterpreterError> {
  let held = REPLACE_HOLD_DEPTH.with(std::cell::Cell::get) > 0;
  let result = apply_bindings_with(replacement, bindings, !held)?;
  if let Expr::FunctionCall { name, args } = &result
    && name == "Condition"
    && args.len() == 2
  {
    return match evaluate_expr_to_expr(&args[1])? {
      Expr::Identifier(ref t) if t == "True" => Ok(Some(if held {
        args[0].clone()
      } else {
        evaluate_expr_to_expr(&args[0])?
      })),
      _ => Ok(None),
    };
  }
  Ok(Some(result))
}

/// Extract the pattern Expr and optional /; condition string from a rule's pattern field.
/// Handles Expr::Raw("pattern_str /; condition_str") by parsing the pattern part
/// and returning the condition string separately.
fn extract_pattern_and_condition(pattern: &Expr) -> (Expr, Option<String>) {
  match pattern {
    Expr::Raw(s) if s.contains(" /; ") => {
      // Split on " /; " to get pattern and condition
      if let Some(idx) = s.find(" /; ") {
        let pattern_str = &s[..idx];
        let condition_str = &s[idx + 4..];
        if let Ok(pattern_expr) = crate::syntax::string_to_expr(pattern_str) {
          return (pattern_expr, Some(condition_str.to_string()));
        }
      }
      (pattern.clone(), None)
    }
    _ => (pattern.clone(), None),
  }
}

/// Apply Replace operation on AST - only matches at the top level (not subexpressions)
/// Replace[expr, rules] tries to apply rules only to the entire expression
/// Replace[expr, {{rule1}, {rule2}}] returns a list of results
pub fn apply_replace_ast(
  expr: &Expr,
  rules: &Expr,
) -> Result<Expr, InterpreterError> {
  let assoc_list;
  let rules = if matches!(rules, Expr::Association(_)) {
    assoc_list = association_to_rules(rules);
    &assoc_list
  } else {
    rules
  };
  // Check if rules is a list of rule-lists: Replace[x, {{x -> 1}, {x -> 2}}]
  if let Expr::List(outer_items) = rules
    && !outer_items.is_empty()
    && outer_items.iter().all(|item| matches!(item, Expr::List(_)))
  {
    // Each inner list is a set of rules to try
    let results: Result<Vec<Expr>, _> = outer_items
      .iter()
      .map(|rule_set| apply_replace_ast(expr, rule_set))
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  Ok(try_replace_top(expr, rules)?.unwrap_or_else(|| expr.clone()))
}

/// Apply a rule or list of rules to `expr` as a whole (not its parts), the
/// way `Replace` does. Returns `None` when no rule matches, so callers can
/// tell "no match" apart from a rule that rewrote `expr` to an equal value.
pub fn try_replace_top(
  expr: &Expr,
  rules: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let single;
  let items: &[Expr] = match rules {
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => {
      single = [rules.clone()];
      &single
    }
    Expr::List(items) => items,
    _ => return Ok(None),
  };
  for rule in items {
    let (Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    }) = rule
    else {
      continue;
    };
    let (pat_expr, condition) = extract_pattern_and_condition(pattern);
    let pat_expr = canonical_pattern(&pat_expr);
    if has_pattern_construct(&pat_expr) {
      if let Some(result) = try_ast_pattern_replace_single(
        expr,
        &pat_expr,
        replacement,
        condition.as_deref(),
      )? {
        return Ok(Some(result));
      }
      continue;
    }
    // Simple string-based matching at top level
    if expr_to_string(expr) == expr_to_string(&pat_expr)
      && crate::syntax::same_imaginary_units(expr, &pat_expr)
    {
      return Ok(Some((**replacement).clone()));
    }
  }
  Ok(None)
}

/// Apply Replace with level specification: Replace[expr, rules, levelspec]
/// Traverses the expression and applies rules at the specified levels.
/// Supports both positive levels (distance from root) and negative levels
/// (counted from the leaves: -1 = atoms, -2 = depth-2 subtrees, etc.).
pub fn apply_replace_with_level_ast(
  expr: &Expr,
  rules: &Expr,
  level_spec: &Expr,
  heads_on: bool,
) -> Result<Expr, InterpreterError> {
  // Parse level spec: n = {0, n}, {n} = exactly level n, {min, max} = range.
  // Negative endpoints are interpreted relative to the depth of the subtree.
  let level_val = |e: &Expr| -> Option<i64> {
    match e {
      Expr::Integer(n) => Some(*n as i64),
      Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
        Some(i64::MAX)
      }
      Expr::FunctionCall { name, args }
        if name == "Minus" && args.len() == 1 =>
      {
        if let Expr::Integer(n) = &args[0] {
          Some(-(*n as i64))
        } else {
          None
        }
      }
      _ => crate::evaluator::type_helpers::expr_to_i128(e).map(|n| n as i64),
    }
  };
  let (min_level, max_level) = match level_spec {
    // A bare integer levelspec `n` means levels {1, n} (1 through n), NOT
    // level 0. Replace's level-0 default only applies when no levelspec is
    // given; an explicit `0` yields the empty range {1, 0} (no replacement),
    // matching wolframscript.
    Expr::Integer(n) => (1i64, *n as i64),
    // `All` means every level including the head — equivalent to {0, Infinity}.
    Expr::Identifier(s) | Expr::Constant(s) if s == "All" => (0i64, i64::MAX),
    Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
      (1i64, i64::MAX)
    }
    Expr::List(items) if items.len() == 1 => {
      if let Some(n) = level_val(&items[0]) {
        (n, n)
      } else {
        return Ok(call(
          "Replace",
          vec![expr.clone(), rules.clone(), level_spec.clone()],
        ));
      }
    }
    Expr::List(items) if items.len() == 2 => {
      let min = level_val(&items[0]).unwrap_or(0);
      let max = level_val(&items[1]).unwrap_or(0);
      (min, max)
    }
    _ => match level_val(level_spec) {
      Some(n) => (0, n),
      None => {
        return Ok(call(
          "Replace",
          vec![expr.clone(), rules.clone(), level_spec.clone()],
        ));
      }
    },
  };

  let (result, _depth) =
    replace_at_depth(expr, rules, 0, min_level, max_level, heads_on)?;
  Ok(result)
}

/// With `Heads -> True`, the head of an expression at `pos_level` is a part
/// at `pos_level + 1`. Returns the head the rules replace it with, or `None`
/// when heads are off, the level is outside the range, or no rule applies.
fn replaced_head(
  head: &str,
  rules: &Expr,
  pos_level: i64,
  min_level: i64,
  max_level: i64,
  heads_on: bool,
) -> Result<Option<Expr>, InterpreterError> {
  let head_level = pos_level + 1;
  if !heads_on || head_level < min_level || head_level > max_level {
    return Ok(None);
  }
  let head_expr = Expr::Identifier(head.to_string());
  let replaced = apply_replace_ast(&head_expr, rules)?;
  Ok((!expr_equal(&replaced, &head_expr)).then_some(replaced))
}

/// Build `head[args]` for an arbitrary (possibly non-symbol) head.
pub fn call_with_head(head: Expr, args: Vec<Expr>) -> Expr {
  match &head {
    Expr::Identifier(name) if name == "List" => Expr::List(args.into()),
    Expr::Identifier(name) | Expr::Constant(name) => Expr::FunctionCall {
      name: name.clone(),
      args: args.into(),
    },
    _ => Expr::CurriedCall {
      func: Box::new(head),
      args,
    },
  }
}

/// Recursively apply Replace rules at the specified levels (bottom-up, like
/// Mathematica). Returns the rewritten expression along with its Mathematica
/// `Depth` (1 for atoms, 1 + max(child Depth) otherwise) so that negative
/// level endpoints can be evaluated.
fn replace_at_depth(
  expr: &Expr,
  rules: &Expr,
  pos_level: i64,
  min_level: i64,
  max_level: i64,
  heads_on: bool,
) -> Result<(Expr, i64), InterpreterError> {
  // First recurse into children, tracking the maximum child Depth so we can
  // compute Depth[expr] for negative-level matching.
  let (recursed, max_child_depth) = match expr {
    // Rational / Complex are atoms (Depth 1): do not recurse into their
    // parts. The rule can still match the whole atom at this node's level.
    _ if is_replacement_atom(expr) => (expr.clone(), 0),
    Expr::List(items) => {
      let mut mapped = Vec::with_capacity(items.len());
      let mut max_depth: i64 = 0;
      for item in items {
        let (e, d) = replace_at_depth(
          item,
          rules,
          pos_level + 1,
          min_level,
          max_level,
          heads_on,
        )?;
        max_depth = max_depth.max(d);
        mapped.push(e);
      }
      // With Heads -> True, a list's `List` head is a part one level down.
      let rebuilt = match replaced_head(
        "List", rules, pos_level, min_level, max_level, heads_on,
      )? {
        Some(head) => call_with_head(head, mapped),
        None => Expr::List(mapped.into()),
      };
      (rebuilt, max_depth)
    }
    Expr::FunctionCall { name, args } => {
      // With Heads -> True, also apply replace to the head symbol. The head
      // of a function call lives at the same position level as the args
      // (pos_level + 1 relative to the enclosing expression).
      let new_head =
        replaced_head(name, rules, pos_level, min_level, max_level, heads_on)?;
      let mut mapped = Vec::with_capacity(args.len());
      let mut max_depth: i64 = 0;
      for item in args {
        let (e, d) = replace_at_depth(
          item,
          rules,
          pos_level + 1,
          min_level,
          max_level,
          heads_on,
        )?;
        max_depth = max_depth.max(d);
        mapped.push(e);
      }
      let rebuilt = match new_head {
        Some(head) => call_with_head(head, mapped),
        None => Expr::FunctionCall {
          name: name.clone(),
          args: mapped.into(),
        },
      };
      (rebuilt, max_depth)
    }
    // The values of an association are its level-1 parts.
    Expr::Association(pairs) => {
      let mut mapped = Vec::with_capacity(pairs.len());
      let mut max_depth: i64 = 0;
      for (key, value) in pairs {
        let (e, d) = replace_at_depth(
          value,
          rules,
          pos_level + 1,
          min_level,
          max_level,
          heads_on,
        )?;
        max_depth = max_depth.max(d);
        mapped.push((key.clone(), e));
      }
      (Expr::Association(mapped), max_depth)
    }
    // `h[a][b]`: the arguments of the outer call are its parts.
    Expr::CurriedCall { func, args } => {
      let mut mapped = Vec::with_capacity(args.len());
      let mut max_depth: i64 = 0;
      for item in args {
        let (e, d) = replace_at_depth(
          item,
          rules,
          pos_level + 1,
          min_level,
          max_level,
          heads_on,
        )?;
        max_depth = max_depth.max(d);
        mapped.push(e);
      }
      (
        Expr::CurriedCall {
          func: func.clone(),
          args: mapped,
        },
        max_depth,
      )
    }
    // The dedicated operator variants (`a == b`, `a -> b`, `a - b`, `!a`,
    // `body &`) have the parts of their FullForm (`Equal[a, b]`, …). The
    // original node is kept when no part changed.
    _ => match crate::functions::list_helpers_ast::expr_to_head_args(expr) {
      Some((head, args)) => {
        let mut mapped = Vec::with_capacity(args.len());
        let mut max_depth: i64 = 0;
        let mut changed = false;
        for item in &args {
          let (e, d) = replace_at_depth(
            item,
            rules,
            pos_level + 1,
            min_level,
            max_level,
            heads_on,
          )?;
          max_depth = max_depth.max(d);
          changed |= !expr_equal(&e, item);
          mapped.push(e);
        }
        let new_head = replaced_head(
          &head, rules, pos_level, min_level, max_level, heads_on,
        )?;
        if let Some(new_head) = new_head {
          (call_with_head(new_head, mapped), max_depth)
        } else if changed {
          let rebuilt = match expr {
            // A comparison chain keeps its variant: its operands are the
            // parts of `Equal[a, b]`, or every other part of a mixed
            // chain's `Inequality[a, Less, b, LessEqual, c]`.
            Expr::Comparison {
              operands,
              operators,
            } if head != "Inequality"
              || mapped
                .iter()
                .zip(&args)
                .skip(1)
                .step_by(2)
                .all(|(new, old)| expr_equal(new, old)) =>
            {
              let step = if head == "Inequality" { 2 } else { 1 };
              debug_assert_eq!(mapped.len(), (operands.len() - 1) * step + 1);
              Expr::Comparison {
                operands: mapped.into_iter().step_by(step).collect(),
                operators: operators.clone(),
              }
            }
            _ => Expr::FunctionCall {
              name: head,
              args: mapped.into(),
            },
          };
          (rebuilt, max_depth)
        } else {
          (expr.clone(), max_depth)
        }
      }
      None => (expr.clone(), 0),
    },
  };

  let depth = 1 + max_child_depth; // Mathematica Depth (atoms = 1)
  let neg_level = -depth;

  // Check both endpoints against the appropriate axis (positive or negative).
  let min_ok = if min_level >= 0 {
    pos_level >= min_level
  } else {
    neg_level >= min_level
  };
  let max_ok = if max_level >= 0 {
    pos_level <= max_level
  } else {
    neg_level <= max_level
  };

  let result = if min_ok && max_ok {
    apply_replace_ast(&recursed, rules)?
  } else {
    recursed
  };

  Ok((result, depth))
}

/// Generate all ways to partition `n` elements into `k` non-empty contiguous
/// groups as a list of group sizes (each at least 1, summing to n).
fn contiguous_partition_sizes(n: usize, k: usize) -> Vec<Vec<usize>> {
  if k == 0 {
    return if n == 0 { vec![vec![]] } else { vec![] };
  }
  if k == 1 {
    return if n >= 1 { vec![vec![n]] } else { vec![] };
  }
  let mut result = Vec::new();
  for first in 1..=(n - (k - 1)) {
    for mut rest in contiguous_partition_sizes(n - first, k - 1) {
      rest.insert(0, first);
      result.push(rest);
    }
  }
  result
}

/// Generate all set partitions of indices 0..n into k non-empty groups,
/// preserving group identity (groups are ordered, elements within a group
/// preserve original order).
fn set_partitions(n: usize, k: usize) -> Vec<Vec<Vec<usize>>> {
  if k == 0 {
    return if n == 0 { vec![vec![]] } else { vec![] };
  }
  if n < k {
    return vec![];
  }
  if k == 1 {
    return vec![vec![(0..n).collect()]];
  }
  let mut result = Vec::new();
  let mut groups: Vec<Vec<usize>> = (0..k).map(|_| Vec::new()).collect();
  fn helper(
    i: usize,
    n: usize,
    k: usize,
    groups: &mut Vec<Vec<usize>>,
    result: &mut Vec<Vec<Vec<usize>>>,
  ) {
    if i == n {
      if groups.iter().all(|g| !g.is_empty()) {
        result.push(groups.clone());
      }
      return;
    }
    // Iterate groups in reverse to prefer placing elements in later (new)
    // groups first. This yields partitions with smaller leading groups
    // first — Wolfram's convention for Plus[x_, y_] matching Plus[a,b,c]
    // which prefers x=a, y=Plus[b,c] over x=Plus[a,b], y=c.
    let first_empty = groups.iter().position(std::vec::Vec::is_empty);
    for g in (0..k).rev() {
      // Symmetry-breaking: only place in group g if all earlier groups
      // are non-empty OR group g is the first empty group.
      if let Some(fe) = first_empty
        && g > fe
      {
        continue;
      }
      groups[g].push(i);
      helper(i + 1, n, k, groups, result);
      groups[g].pop();
    }
  }
  helper(0, n, k, &mut groups, &mut result);
  result
}

/// Try to match a Flat pattern against an expression where the pattern has
/// fewer args than the expression. Partitions expr_args into pat_args.len()
/// non-empty groups. Groups of size 1 are passed through (OneIdentity), larger
/// groups are wrapped in the Flat function.
fn try_flat_partition_match(
  pat_name: &str,
  pat_args: &[Expr],
  expr_args: &[Expr],
) -> Option<Vec<(String, Expr)>> {
  let has_orderless =
    crate::evaluator::listable::is_builtin_orderless(pat_name)
      || crate::func_attrs_contains(pat_name, Attributes::Orderless);
  let n = expr_args.len();
  let k = pat_args.len();
  // Several groupings can match, and they bind the pattern variables
  // differently: `Plus[p^2, -4 q r, -x^2]` against `a_ + b_.*x_^2` reads `x`
  // as `p` or as `x` depending on where the split falls. Prefer a grouping
  // whose bindings agree with what the caller has already bound — the second
  // argument of `f[a_ + b_.*x_^2, x_Symbol]` says which one `x` is — and keep
  // the first grouping that matched for when none of them does.
  let mut fallback: Option<Vec<(String, Expr)>> = None;
  if has_orderless {
    let partitions = set_partitions(n, k);
    for partition in partitions {
      // Try aligning each group to each pattern position (permutations of
      // partition order) — since partition groups are already a set
      // partition, also permute them.
      let group_count = partition.len();
      let perms = permutations_of_range(group_count);
      for perm in perms {
        let ordered: Vec<&Vec<usize>> =
          perm.iter().map(|&i| &partition[i]).collect();
        if let Some(b) =
          try_align_groups(pat_name, pat_args, expr_args, &ordered)
        {
          if bindings_compatible_with_context(&b) {
            return Some(b);
          }
          fallback.get_or_insert(b);
        }
      }
    }
  } else {
    let sizes_list = contiguous_partition_sizes(n, k);
    for sizes in sizes_list {
      let mut groups: Vec<Vec<usize>> = Vec::with_capacity(k);
      let mut cursor = 0;
      for &sz in &sizes {
        groups.push((cursor..cursor + sz).collect());
        cursor += sz;
      }
      let ordered: Vec<&Vec<usize>> = groups.iter().collect();
      if let Some(b) = try_align_groups(pat_name, pat_args, expr_args, &ordered)
      {
        if bindings_compatible_with_context(&b) {
          return Some(b);
        }
        fallback.get_or_insert(b);
      }
    }
  }
  fallback
}

fn permutations_of_range(n: usize) -> Vec<Vec<usize>> {
  let items: Vec<usize> = (0..n).collect();
  fn perm(items: &[usize]) -> Vec<Vec<usize>> {
    if items.len() <= 1 {
      return vec![items.to_vec()];
    }
    let mut result = Vec::new();
    for i in 0..items.len() {
      let rest: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|&(j, _)| j != i)
        .map(|(_, &x)| x)
        .collect();
      for mut p in perm(&rest) {
        p.insert(0, items[i]);
        result.push(p);
      }
    }
    result
  }
  perm(&items)
}

fn try_align_groups(
  pat_name: &str,
  pat_args: &[Expr],
  expr_args: &[Expr],
  groups: &[&Vec<usize>],
) -> Option<Vec<(String, Expr)>> {
  let mut bindings: Vec<(String, Expr)> = Vec::new();
  for (pi, group) in groups.iter().enumerate() {
    // BlankSequence/BlankNullSequence at this position binds to the entire
    // group as a `Sequence[...]` rather than receiving the group wrapped in
    // the Flat function head. Required so e.g. `n_Integer + s__Symbol +
    // rest_` matches `a + 2 + b + c + x*y` with `s = Sequence[a, b, c]`.
    if let Some(seq_info) = get_sequence_info(&pat_args[pi]) {
      let count = group.len();
      if count < seq_info.min_count {
        return None;
      }
      if let Some(max) = seq_info.max_count
        && count > max
      {
        return None;
      }
      let elements: Vec<Expr> =
        group.iter().map(|&i| expr_args[i].clone()).collect();
      // Type-filter every element against the optional head (e.g. `Symbol`
      // for `s__Symbol`).
      if let Some(head) = &seq_info.head {
        for e in &elements {
          let actual = match e {
            Expr::Identifier(_) => "Symbol".to_string(),
            Expr::Integer(_) | Expr::BigInteger(_) => "Integer".to_string(),
            Expr::Real(_) | Expr::BigFloat(_, _) => "Real".to_string(),
            Expr::String(_) => "String".to_string(),
            Expr::List(_) => "List".to_string(),
            Expr::FunctionCall { name, .. } => name.clone(),
            _ => String::new(),
          };
          if &actual != head {
            return None;
          }
        }
      }
      // Apply optional `?test` predicate to each element.
      if let Some(test) = &seq_info.test {
        for e in &elements {
          let test_call = Expr::FunctionCall {
            name: expr_to_string(test),
            args: vec![e.clone()].into(),
          };
          let result =
            crate::evaluator::evaluate_expr_to_expr(&test_call).ok()?;
          if !matches!(&result, Expr::Identifier(s) if s == "True") {
            return None;
          }
        }
      }
      // A sequence binds to Sequence[…] even when it matched a single
      // element, so that splicing it back keeps the flattening semantics.
      let value = call("Sequence", elements);
      if !seq_info.name.is_empty()
        && !merge_bindings(&mut bindings, vec![(seq_info.name, value)])
      {
        return None;
      }
      continue;
    }
    let eff = if group.len() == 1 {
      expr_args[group[0]].clone()
    } else {
      call(
        pat_name,
        group.iter().map(|&i| expr_args[i].clone()).collect(),
      )
    };
    push_match_context(&bindings);
    let r = match_pattern(&eff, &pat_args[pi]);
    pop_match_context();
    if !merge_bindings(&mut bindings, r?) {
      return None;
    }
  }
  Some(bindings)
}

/// Enumerate all Flat partition matches for `ReplaceList`. Tries every way
/// to partition `expr_args` into `pat_args.len()` non-empty groups (a group
/// of size 1 is passed through; larger groups are wrapped in the Flat head).
/// Emits bindings in Wolfram's canonical order: size tuples in lex order,
/// and within each size tuple, groups enumerated by combinations in lex order.
pub fn enumerate_flat_partition_matches(
  pat_name: &str,
  pat_args: &[Expr],
  expr_args: &[Expr],
) -> Vec<Vec<(String, Expr)>> {
  let n = expr_args.len();
  let k = pat_args.len();
  let mut out: Vec<Vec<(String, Expr)>> = Vec::new();
  if k == 0 || n < k {
    return out;
  }
  let has_orderless =
    crate::evaluator::listable::is_builtin_orderless(pat_name)
      || crate::func_attrs_contains(pat_name, Attributes::Orderless);
  // Iterate size tuples in lex order, then for each, enumerate
  // ordered index partitions and try the match.
  for sizes in size_tuples_lex(n, k) {
    // Without Orderless the arguments keep their order: each group is a
    // contiguous run, so `ReplaceList[a . b . c, x_ . y_ :> {x, y}]` only
    // splits as `{a, b . c}` and `{a . b, c}`.
    if !has_orderless {
      let mut groups: Vec<Vec<usize>> = Vec::with_capacity(k);
      let mut cursor = 0;
      for &sz in &sizes {
        groups.push((cursor..cursor + sz).collect());
        cursor += sz;
      }
      let refs: Vec<&Vec<usize>> = groups.iter().collect();
      if let Some(b) = try_align_groups(pat_name, pat_args, expr_args, &refs) {
        out.push(b);
      }
      continue;
    }
    let indices: Vec<usize> = (0..n).collect();
    enumerate_partitions_with_sizes(
      &indices,
      &sizes,
      0,
      &mut Vec::new(),
      &mut |groups: &[Vec<usize>]| {
        let refs: Vec<&Vec<usize>> = groups.iter().collect();
        if let Some(b) = try_align_groups(pat_name, pat_args, expr_args, &refs)
        {
          out.push(b);
        }
      },
    );
  }
  out
}

/// Enumerate all matches of an `Orderless` (but not `Flat`) head for
/// `ReplaceList`. Every pattern argument takes a disjoint subset of
/// `expr_args` (all arguments must be consumed); a subset keeps the
/// arguments' canonical order, so a sequence pattern like `z__` binds each
/// set of leftover arguments only once. Emits bindings in Wolfram's order:
/// size tuples in lex order, then subsets by combinations in lex order.
pub fn enumerate_orderless_matches(
  pat_args: &[Expr],
  expr_args: &[Expr],
) -> Vec<Vec<(String, Expr)>> {
  let n = expr_args.len();
  let k = pat_args.len();
  let mut out: Vec<Vec<(String, Expr)>> = Vec::new();
  if k == 0 {
    return out;
  }
  // Each slot takes 1 element unless it is a sequence pattern.
  let bounds: Vec<(usize, usize)> = pat_args
    .iter()
    .map(|p| match get_sequence_info(p) {
      Some(info) => (info.min_count, info.max_count.unwrap_or(n)),
      None => (1, 1),
    })
    .collect();
  let mut size_tuples: Vec<Vec<usize>> = Vec::new();
  fn sizes_rec(
    bounds: &[(usize, usize)],
    remaining: usize,
    cur: &mut Vec<usize>,
    acc: &mut Vec<Vec<usize>>,
  ) {
    if cur.len() == bounds.len() {
      if remaining == 0 {
        acc.push(cur.clone());
      }
      return;
    }
    let (lo, hi) = bounds[cur.len()];
    for s in lo..=hi.min(remaining) {
      cur.push(s);
      sizes_rec(bounds, remaining - s, cur, acc);
      cur.pop();
    }
  }
  sizes_rec(&bounds, n, &mut Vec::new(), &mut size_tuples);
  let indices: Vec<usize> = (0..n).collect();
  for sizes in size_tuples {
    enumerate_partitions_with_sizes(
      &indices,
      &sizes,
      0,
      &mut Vec::new(),
      &mut |groups: &[Vec<usize>]| {
        let mut bindings: Vec<(String, Expr)> = Vec::new();
        for (pi, group) in groups.iter().enumerate() {
          // Matching `{elems...}` against `{pat}` handles single and
          // sequence patterns (with heads, tests and conditions) uniformly.
          let elems = Expr::List(
            group
              .iter()
              .map(|&i| expr_args[i].clone())
              .collect::<Vec<_>>()
              .into(),
          );
          let pat = Expr::List(vec![pat_args[pi].clone()].into());
          push_match_context(&bindings);
          let r = match_pattern(&elems, &pat);
          pop_match_context();
          match r {
            Some(b) => {
              if !merge_bindings(&mut bindings, b) {
                return;
              }
            }
            None => return,
          }
        }
        out.push(bindings);
      },
    );
  }
  out
}

/// All size tuples (s_1, ..., s_k) with s_i >= 1 summing to n, in lex order.
fn size_tuples_lex(n: usize, k: usize) -> Vec<Vec<usize>> {
  if k == 0 {
    return if n == 0 { vec![vec![]] } else { vec![] };
  }
  if k == 1 {
    return if n >= 1 { vec![vec![n]] } else { vec![] };
  }
  let mut result = Vec::new();
  let max_first = n - (k - 1);
  for first in 1..=max_first {
    for mut rest in size_tuples_lex(n - first, k - 1) {
      rest.insert(0, first);
      result.push(rest);
    }
  }
  result
}

fn enumerate_partitions_with_sizes(
  remaining: &[usize],
  sizes: &[usize],
  depth: usize,
  groups: &mut Vec<Vec<usize>>,
  visit: &mut impl FnMut(&[Vec<usize>]),
) {
  if depth == sizes.len() {
    if remaining.is_empty() {
      visit(groups);
    }
    return;
  }
  let s = sizes[depth];
  let combos = combinations(remaining, s);
  for combo in combos {
    let combo_set: std::collections::HashSet<usize> =
      combo.iter().copied().collect();
    let rest: Vec<usize> = remaining
      .iter()
      .copied()
      .filter(|i| !combo_set.contains(i))
      .collect();
    groups.push(combo);
    enumerate_partitions_with_sizes(&rest, sizes, depth + 1, groups, visit);
    groups.pop();
  }
}

/// Find a subset of `sub_len` arguments from `args` at `indices` that matches the pattern args
/// when wrapped in a function call. Returns the matched indices and bindings.
fn find_orderless_subset_match(
  func_name: &str,
  args: &[Expr],
  indices: &[usize],
  pat_args: &[Expr],
  sub_len: usize,
) -> Option<(Vec<usize>, Vec<(String, Expr)>)> {
  // Generate all combinations of sub_len indices from the available indices
  let combos = combinations(indices, sub_len);
  for combo in combos {
    let sub_args: Vec<Expr> = combo.iter().map(|&i| args[i].clone()).collect();
    // Try all permutations of the selected subset against pattern args
    let perms = permutations(&sub_args);
    for perm in perms {
      let sub_expr = call(func_name, perm);
      if let Some(bindings) =
        match_pattern(&sub_expr, &unevaluated(func_name, pat_args))
      {
        return Some((combo, bindings));
      }
    }
  }
  None
}

/// Generate all combinations of k elements from the slice.
pub fn combinations(items: &[usize], k: usize) -> Vec<Vec<usize>> {
  if k == 0 {
    return vec![vec![]];
  }
  if items.len() < k {
    return vec![];
  }
  let mut result = Vec::new();
  for (i, &item) in items.iter().enumerate() {
    let rest = &items[i + 1..];
    for mut combo in combinations(rest, k - 1) {
      combo.insert(0, item);
      result.push(combo);
    }
  }
  result
}

/// Generate all permutations of a slice.
pub fn permutations(items: &[Expr]) -> Vec<Vec<Expr>> {
  if items.len() <= 1 {
    return vec![items.to_vec()];
  }
  let mut result = Vec::new();
  for i in 0..items.len() {
    let rest: Vec<Expr> = items
      .iter()
      .enumerate()
      .filter(|&(j, _)| j != i)
      .map(|(_, e)| e.clone())
      .collect();
    for mut perm in permutations(&rest) {
      perm.insert(0, items[i].clone());
      result.push(perm);
    }
  }
  result
}

/// The inner pattern and default of a general `Optional[p]` / `Optional[p, d]`
/// call. `canonicalize_pattern` lowers `Optional[x_, d]` to `PatternOptional`,
/// but anything richer than a named blank (`_?NumericQ : 2`,
/// `x : _Symbol | _Integer : 2`, …) stays in call form, so every place that
/// reasons about optional argument slots has to see both shapes.
pub fn optional_call_parts(pat: &Expr) -> Option<(&Expr, Option<&Expr>)> {
  match pat {
    Expr::FunctionCall { name, args }
      if name == "Optional" && (args.len() == 1 || args.len() == 2) =>
    {
      Some((&args[0], args.get(1)))
    }
    _ => None,
  }
}

/// Is `pat` an argument slot that may be omitted (either representation)?
pub fn is_optional_slot(pat: &Expr) -> bool {
  matches!(pat, Expr::PatternOptional { .. })
    || optional_call_parts(pat).is_some()
}

/// Every pattern variable bound inside `pat`, in first-seen order.
///
/// Used when an `Optional[…]` slot is omitted: Wolfram binds the names in the
/// skipped pattern to the default value without re-testing the pattern, so
/// `f[x : _?NumericQ : 2] := x^2` gives `f[] == 4` even though the default
/// never runs through `NumericQ`.
fn pattern_binding_names(pat: &Expr, out: &mut Vec<String>) {
  let push = |name: &String, out: &mut Vec<String>| {
    if !name.is_empty() && !out.contains(name) {
      out.push(name.clone());
    }
  };
  match pat {
    Expr::Pattern { name, .. }
    | Expr::PatternOptional { name, .. }
    | Expr::PatternTest { name, .. } => push(name, out),
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      if let Expr::Identifier(n) = &args[0] {
        push(n, out);
      }
      pattern_binding_names(&args[1], out);
    }
    Expr::FunctionCall { args, .. } => {
      for a in args {
        pattern_binding_names(a, out);
      }
    }
    Expr::List(items) => {
      for a in items {
        pattern_binding_names(a, out);
      }
    }
    Expr::BinaryOp { left, right, .. } => {
      pattern_binding_names(left, out);
      pattern_binding_names(right, out);
    }
    Expr::UnaryOp { operand, .. } => pattern_binding_names(operand, out),
    _ => {}
  }
}

/// Bindings produced when an optional slot is omitted: every pattern variable
/// inside it takes the default value.
fn bindings_for_omitted_optional(
  inner: &Expr,
  default: &Expr,
) -> Vec<(String, Expr)> {
  let mut names = Vec::new();
  pattern_binding_names(inner, &mut names);
  names.into_iter().map(|n| (n, default.clone())).collect()
}

/// Check if a pattern tree contains any optional argument slots.
fn pattern_contains_optional(pat: &Expr) -> bool {
  if optional_call_parts(pat).is_some() {
    return true;
  }
  match pat {
    Expr::PatternOptional { .. } => true,
    Expr::FunctionCall { args, .. } => {
      args.iter().any(pattern_contains_optional)
    }
    Expr::BinaryOp { left, right, .. } => {
      pattern_contains_optional(left) || pattern_contains_optional(right)
    }
    Expr::UnaryOp { operand, .. } => pattern_contains_optional(operand),
    _ => false,
  }
}

/// The order in which the Wolfram Language fills the slots of an Orderless
/// pattern: compound patterns, then optional blanks, then plain blanks —
/// each keeping its place among its kind.
fn wolfram_slot_order(pat_args: &[Expr]) -> Vec<usize> {
  let class = |p: &Expr| -> u8 {
    match p {
      Expr::PatternOptional { .. } => 1,
      Expr::FunctionCall { name, .. } if name == "Optional" => 1,
      Expr::Pattern { .. } | Expr::PatternTest { .. } => 2,
      Expr::FunctionCall { name, .. }
        if name == "Pattern" || name == "Blank" || name == "PatternTest" =>
      {
        2
      }
      Expr::Identifier(n) if n.starts_with('_') => 2,
      _ => 0,
    }
  };
  let mut order: Vec<usize> = (0..pat_args.len()).collect();
  order.sort_by_key(|&i| class(&pat_args[i]));
  order
}

/// Fill the slots of an Orderless pattern in the given order, each with
/// the first unused argument it matches, backtracking when a later slot
/// cannot be filled. With `prefer_context` only bindings agreeing with the
/// enclosing match are accepted.
#[allow(clippy::too_many_arguments)]
fn orderless_slot_search(
  pat_args: &[Expr],
  expr_args: &[Expr],
  order: &[usize],
  depth: usize,
  used: &mut [bool],
  bindings: &mut [(String, Expr)],
  prefer_context: bool,
) -> Option<Vec<(String, Expr)>> {
  if depth == order.len() {
    return Some(bindings.to_vec());
  }
  let pattern = &pat_args[order[depth]];
  for j in 0..expr_args.len() {
    if used[j] {
      continue;
    }
    push_match_context(bindings);
    let result = match_pattern(&expr_args[j], pattern);
    pop_match_context();
    let Some(found) = result else {
      continue;
    };
    let mut merged = bindings.to_vec();
    if !merge_bindings(&mut merged, found) {
      continue;
    }
    if prefer_context && !bindings_compatible_with_context(&merged) {
      continue;
    }
    used[j] = true;
    let deeper = orderless_slot_search(
      pat_args,
      expr_args,
      order,
      depth + 1,
      used,
      &mut merged,
      prefer_context,
    );
    used[j] = false;
    if deeper.is_some() {
      return deeper;
    }
  }
  None
}

/// The order in which a call's argument patterns are matched: the ones
/// without optionals first. They bind their variables unambiguously, and
/// those bindings then steer the readings of an optional-laden sibling —
/// `Int[(c_. + d_.*x_)^m_ Sin[e_. + f_.*x_], x_Symbol]` reads its first
/// argument with `x` already known to be the symbol. Matching in a
/// different order does not change what a match binds, only which of
/// several readings is found.
fn constrained_first_order(pat_args: &[Expr]) -> Vec<usize> {
  let mut order: Vec<usize> = (0..pat_args.len()).collect();
  order.sort_by_key(|&i| usize::from(pattern_contains_optional(&pat_args[i])));
  order
}

/// Try simple symbol replacement at the AST level.
/// Handles cases like `List -> Sequence` where `Expr::List` has head "List"
/// but doesn't contain the literal string "List" in its printed form `{...}`.
/// Returns `Some(new_expr)` if any replacement was made, `None` otherwise.
/// Whether the symbol `sym` might occur in `expr`, as a symbol or as the head
/// of a call. Shapes that hide names of their own (patterns, parameter
/// lists, unparsed text, rendered output) answer yes. Operator nodes are
/// only looked into, so for a built-in operator's name the answer means
/// nothing.
fn may_mention_symbol(expr: &Expr, sym: &str) -> bool {
  if is_array_atom(expr) {
    return false;
  }
  match expr {
    Expr::Identifier(name) => name == sym,
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(_, _)
    | Expr::String(_)
    | Expr::Slot(_)
    | Expr::SlotSequence(_)
    | Expr::Constant(_) => false,
    Expr::FunctionCall { name, args } => {
      name == sym || args.iter().any(|a| may_mention_symbol(a, sym))
    }
    // Rules do not reach the keys.
    Expr::Association(pairs) => {
      sym == "Association"
        || pairs.iter().any(|(_, v)| may_mention_symbol(v, sym))
    }
    Expr::List(_)
    | Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. }
    | Expr::Comparison { .. }
    | Expr::CurriedCall { .. }
    | Expr::Rule { .. }
    | Expr::RuleDelayed { .. }
    | Expr::CompoundExpr(_)
    | Expr::ReplaceAll { .. }
    | Expr::ReplaceRepeated { .. }
    | Expr::Map { .. }
    | Expr::Apply { .. }
    | Expr::MapApply { .. }
    | Expr::PrefixApply { .. }
    | Expr::Postfix { .. }
    | Expr::Part { .. }
    | Expr::Function { .. } => crate::syntax::expr_children(expr)
      .into_iter()
      .any(|c| may_mention_symbol(c, sym)),
    _ => true,
  }
}

/// The entry `k :> v` of an association is stored with the whole rule as its
/// value; the key in there is no more reachable for rules than any other.
fn keep_delayed_key(key: &Expr, old: &Expr, new: Expr) -> Expr {
  match (old, &new) {
    (
      Expr::RuleDelayed { pattern, .. },
      Expr::RuleDelayed { replacement, .. },
    ) if expr_equal(pattern, key) => {
      rule_delayed_expr(key.clone(), (**replacement).clone())
    }
    _ => new,
  }
}

/// `<|k -> v, …|>` with `head` in place of `Association`.
fn association_with_head(head: Expr, pairs: Vec<(Expr, Expr)>) -> Expr {
  if matches!(&head, Expr::Identifier(h) if h == "Association") {
    return Expr::Association(pairs);
  }
  let rules = pairs
    .into_iter()
    .map(|(k, v)| match &v {
      Expr::RuleDelayed { pattern, .. } if expr_equal(pattern, &k) => v,
      _ => rule_expr(k, v),
    })
    .collect();
  rebuild_call_with_head(head, rules)
}

fn try_symbol_replace_all(
  expr: &Expr,
  pattern_sym: &str,
  replacement: &Expr,
) -> Option<Expr> {
  if is_array_atom(expr) {
    return None;
  }
  match expr {
    // Direct symbol match: replace identifiers that match the pattern
    Expr::Identifier(name) if name == pattern_sym => Some(replacement.clone()),

    Expr::Graphics { .. } => replace_in_nested_graphic(expr).ok().flatten(),

    // List head replacement: List -> X turns {a,b} into X[a,b]
    Expr::List(items) if pattern_sym == "List" => {
      // Recurse into items first
      let new_items: Vec<Expr> = items
        .iter()
        .map(|item| {
          try_symbol_replace_all(item, pattern_sym, replacement)
            .unwrap_or_else(|| item.clone())
        })
        .collect();
      // Replace the head
      if let Expr::Identifier(new_head) = replacement {
        Some(Expr::FunctionCall {
          name: new_head.clone(),
          args: new_items.into(),
        })
      } else {
        // For non-symbol replacements, convert to FullForm-style
        let head_str = expr_to_string(replacement);
        Some(Expr::FunctionCall {
          name: head_str,
          args: new_items.into(),
        })
      }
    }

    // Recurse into List items (when pattern is not "List")
    Expr::List(items) => map_unchanged_lazily::<()>(items, |item| {
      Ok(try_symbol_replace_all(item, pattern_sym, replacement))
    })
    .unwrap_or(None)
    .map(|new_items| Expr::List(new_items.into())),

    // FunctionCall head replacement: f -> g turns f[a,b] into g[a,b]
    Expr::FunctionCall { name, args } => {
      let head_changed = name == pattern_sym;
      // Recurse into args
      let changed_args = map_unchanged_lazily::<()>(args, |arg| {
        Ok(try_symbol_replace_all(arg, pattern_sym, replacement))
      })
      .unwrap_or(None);
      let any_arg_changed = changed_args.is_some();
      let new_args = if head_changed || any_arg_changed {
        changed_args.unwrap_or_else(|| args.to_vec())
      } else {
        Vec::new()
      };
      if head_changed {
        match replacement {
          Expr::Identifier(new_head) => Some(Expr::FunctionCall {
            name: new_head.clone(),
            args: new_args.into(),
          }),
          // Non-symbol replacement: create CurriedCall (f -> expr turns f[a,b] into expr[a,b])
          _ => Some(Expr::CurriedCall {
            func: Box::new(replacement.clone()),
            args: new_args,
          }),
        }
      } else if any_arg_changed {
        Some(Expr::FunctionCall {
          name: name.clone(),
          args: new_args.into(),
        })
      } else {
        None
      }
    }

    // Recurse into BinaryOp (Plus, Times, Divide, Power, etc.)
    Expr::BinaryOp { op, left, right } => {
      // `a/b` is `Times[a, Power[b, -1]]`, so a `Divide` node answers to a
      // rule on either head even though it carries neither spelling. The
      // nesting the reader built is kept — `a/(b c) d` is
      // `Times[Times[a, Power[Times[b, c], -1]], d]`, not one flat product —
      // because `Times`'s Flat attribute only applies once it evaluates.
      if *op == BinaryOperator::Divide
        && matches!(pattern_sym, "Times" | "Power")
      {
        let new_left = try_symbol_replace_all(left, pattern_sym, replacement)
          .unwrap_or_else(|| left.as_ref().clone());
        let new_right = try_symbol_replace_all(right, pattern_sym, replacement)
          .unwrap_or_else(|| right.as_ref().clone());
        let power = |head: Expr| pow(head, Expr::Integer(-1));
        return Some(if pattern_sym == "Times" {
          build_with_head(vec![new_left, power(new_right)], replacement)
        } else {
          times2(
            new_left,
            build_with_head(vec![new_right, Expr::Integer(-1)], replacement),
          )
        });
      }
      // Head replacement: a rule targeting the operator's symbol (e.g.
      // `Plus -> Times`) rewrites a held `a + b` into `a*b`, mirroring the
      // FunctionCall-head case above. Flat operators are flattened first so
      // `a + b + c` maps to a single new head over all operands.
      let func_name = binary_op_to_func_name(*op);
      if !func_name.is_empty() && func_name == pattern_sym {
        let operands: Vec<Expr> =
          if matches!(func_name, "Plus" | "Times" | "And" | "Or") {
            let mut ops = Vec::new();
            collect_flat_binary_operands(expr, *op, &mut ops);
            ops
          } else {
            vec![left.as_ref().clone(), right.as_ref().clone()]
          };
        let new_operands: Vec<Expr> = operands
          .iter()
          .map(|a| {
            try_symbol_replace_all(a, pattern_sym, replacement)
              .unwrap_or_else(|| a.clone())
          })
          .collect();
        return Some(match replacement {
          Expr::Identifier(new_head) if new_head == "List" => {
            Expr::List(new_operands.into())
          }
          Expr::Identifier(new_head) => Expr::FunctionCall {
            name: new_head.clone(),
            args: new_operands.into(),
          },
          _ => Expr::CurriedCall {
            func: Box::new(replacement.clone()),
            args: new_operands,
          },
        });
      }
      let new_left = try_symbol_replace_all(left, pattern_sym, replacement);
      let new_right = try_symbol_replace_all(right, pattern_sym, replacement);
      if new_left.is_some() || new_right.is_some() {
        Some(binop(
          *op,
          new_left.unwrap_or_else(|| left.as_ref().clone()),
          new_right.unwrap_or_else(|| right.as_ref().clone()),
        ))
      } else {
        None
      }
    }

    // Recurse into UnaryOp (Minus, Not, etc.)
    Expr::UnaryOp { op, operand } => {
      try_symbol_replace_all(operand, pattern_sym, replacement).map(
        |new_operand| Expr::UnaryOp {
          op: *op,
          operand: Box::new(new_operand),
        },
      )
    }

    // Recurse into Rule
    Expr::Rule {
      pattern: pat,
      replacement: repl,
    } => {
      // A rule's own head answers to a head replacement, the way a
      // FunctionCall's does: `(1 -> 2) /. Rule -> List` is `{1, 2}`.
      if pattern_sym == "Rule" {
        return Some(rule_with_new_head(
          &[pat.as_ref().clone(), repl.as_ref().clone()],
          pattern_sym,
          replacement,
        ));
      }
      let new_pat = try_symbol_replace_all(pat, pattern_sym, replacement);
      let new_repl = try_symbol_replace_all(repl, pattern_sym, replacement);
      if new_pat.is_some() || new_repl.is_some() {
        Some(rule_expr(
          new_pat.unwrap_or_else(|| pat.as_ref().clone()),
          new_repl.unwrap_or_else(|| repl.as_ref().clone()),
        ))
      } else {
        None
      }
    }

    // Recurse into RuleDelayed
    Expr::RuleDelayed {
      pattern: pat,
      replacement: repl,
    } => {
      if pattern_sym == "RuleDelayed" {
        return Some(rule_with_new_head(
          &[pat.as_ref().clone(), repl.as_ref().clone()],
          pattern_sym,
          replacement,
        ));
      }
      let new_pat = try_symbol_replace_all(pat, pattern_sym, replacement);
      let new_repl = try_symbol_replace_all(repl, pattern_sym, replacement);
      if new_pat.is_some() || new_repl.is_some() {
        Some(rule_delayed_expr(
          new_pat.unwrap_or_else(|| pat.as_ref().clone()),
          new_repl.unwrap_or_else(|| repl.as_ref().clone()),
        ))
      } else {
        None
      }
    }

    // Recurse into CurriedCall
    Expr::CurriedCall { func, args } => {
      let new_func = try_symbol_replace_all(func, pattern_sym, replacement);
      let mut new_args = Vec::with_capacity(args.len());
      let mut any_arg_changed = false;
      for arg in args {
        if let Some(new_arg) =
          try_symbol_replace_all(arg, pattern_sym, replacement)
        {
          new_args.push(new_arg);
          any_arg_changed = true;
        } else {
          new_args.push(arg.clone());
        }
      }
      if new_func.is_some() || any_arg_changed {
        Some(Expr::CurriedCall {
          func: Box::new(new_func.unwrap_or_else(|| func.as_ref().clone())),
          args: new_args,
        })
      } else {
        None
      }
    }

    // Recurse into Part
    Expr::Part { expr: e, index } => {
      let new_expr = try_symbol_replace_all(e, pattern_sym, replacement);
      let new_index = try_symbol_replace_all(index, pattern_sym, replacement);
      if new_expr.is_some() || new_index.is_some() {
        Some(Expr::Part {
          expr: Box::new(new_expr.unwrap_or_else(|| e.as_ref().clone())),
          index: Box::new(new_index.unwrap_or_else(|| index.as_ref().clone())),
        })
      } else {
        None
      }
    }

    // A rule on the comparison's own head (`Equal -> List`) rewrites the
    // call form `Equal[a, b]` / `Inequality[a, Less, b, …]`.
    Expr::Comparison {
      operands,
      operators,
    } if crate::syntax::comparison_head_and_args(operands, operators).0
      == pattern_sym =>
    {
      let (_, args) =
        crate::syntax::comparison_head_and_args(operands, operators);
      let call_form = Expr::FunctionCall {
        name: pattern_sym.to_string(),
        args: args.into(),
      };
      try_symbol_replace_all(&call_form, pattern_sym, replacement)
    }

    // Recurse into Comparison
    Expr::Comparison {
      operands,
      operators,
    } => {
      let mut new_operands = Vec::with_capacity(operands.len());
      let mut any_changed = false;
      for operand in operands {
        if let Some(new_op) =
          try_symbol_replace_all(operand, pattern_sym, replacement)
        {
          new_operands.push(new_op);
          any_changed = true;
        } else {
          new_operands.push(operand.clone());
        }
      }
      if any_changed {
        Some(Expr::Comparison {
          operands: new_operands,
          operators: operators.clone(),
        })
      } else {
        None
      }
    }

    // Recurse into Association
    Expr::Association(pairs) => {
      let mut new_pairs = Vec::with_capacity(pairs.len());
      let mut any_changed = false;
      for (k, v) in pairs {
        let new_v = try_symbol_replace_all(v, pattern_sym, replacement);
        any_changed |= new_v.is_some();
        let new_v = new_v.unwrap_or_else(|| v.clone());
        new_pairs.push((k.clone(), keep_delayed_key(k, v, new_v)));
      }
      if pattern_sym == "Association" {
        Some(association_with_head(replacement.clone(), new_pairs))
      } else if any_changed {
        Some(Expr::Association(new_pairs))
      } else {
        None
      }
    }

    // Every remaining compound node: a symbol rule reaches inside these the
    // same way it reaches into a call's arguments. `CompoundExpr` and the
    // operator nodes below are what a package's stored definition bodies are
    // built from, so leaving them out silently skipped most of a rewritten
    // definition (`f[x] := (a; g[x])` kept its `g`).
    Expr::CompoundExpr(items) => {
      let mut new_items = Vec::with_capacity(items.len());
      let mut changed = false;
      for item in items {
        match try_symbol_replace_all(item, pattern_sym, replacement) {
          Some(new_item) => {
            new_items.push(new_item);
            changed = true;
          }
          None => new_items.push(item.clone()),
        }
      }
      changed.then(|| Expr::CompoundExpr(new_items))
    }
    Expr::ReplaceAll { expr: e, rules } => {
      let new_expr = try_symbol_replace_all(e, pattern_sym, replacement);
      let new_rules = try_symbol_replace_all(rules, pattern_sym, replacement);
      (new_expr.is_some() || new_rules.is_some()).then(|| Expr::ReplaceAll {
        expr: Box::new(new_expr.unwrap_or_else(|| (**e).clone())),
        rules: Box::new(new_rules.unwrap_or_else(|| (**rules).clone())),
      })
    }
    Expr::ReplaceRepeated { expr: e, rules } => {
      let new_expr = try_symbol_replace_all(e, pattern_sym, replacement);
      let new_rules = try_symbol_replace_all(rules, pattern_sym, replacement);
      (new_expr.is_some() || new_rules.is_some()).then(|| {
        Expr::ReplaceRepeated {
          expr: Box::new(new_expr.unwrap_or_else(|| (**e).clone())),
          rules: Box::new(new_rules.unwrap_or_else(|| (**rules).clone())),
        }
      })
    }
    Expr::Map { func, list } => {
      let new_func = try_symbol_replace_all(func, pattern_sym, replacement);
      let new_list = try_symbol_replace_all(list, pattern_sym, replacement);
      (new_func.is_some() || new_list.is_some()).then(|| Expr::Map {
        func: Box::new(new_func.unwrap_or_else(|| (**func).clone())),
        list: Box::new(new_list.unwrap_or_else(|| (**list).clone())),
      })
    }
    Expr::Apply { func, list } => {
      let new_func = try_symbol_replace_all(func, pattern_sym, replacement);
      let new_list = try_symbol_replace_all(list, pattern_sym, replacement);
      (new_func.is_some() || new_list.is_some()).then(|| Expr::Apply {
        func: Box::new(new_func.unwrap_or_else(|| (**func).clone())),
        list: Box::new(new_list.unwrap_or_else(|| (**list).clone())),
      })
    }
    Expr::MapApply { func, list } => {
      let new_func = try_symbol_replace_all(func, pattern_sym, replacement);
      let new_list = try_symbol_replace_all(list, pattern_sym, replacement);
      (new_func.is_some() || new_list.is_some()).then(|| Expr::MapApply {
        func: Box::new(new_func.unwrap_or_else(|| (**func).clone())),
        list: Box::new(new_list.unwrap_or_else(|| (**list).clone())),
      })
    }
    Expr::PrefixApply { func, arg } => {
      let new_func = try_symbol_replace_all(func, pattern_sym, replacement);
      let new_arg = try_symbol_replace_all(arg, pattern_sym, replacement);
      (new_func.is_some() || new_arg.is_some()).then(|| Expr::PrefixApply {
        func: Box::new(new_func.unwrap_or_else(|| (**func).clone())),
        arg: Box::new(new_arg.unwrap_or_else(|| (**arg).clone())),
      })
    }
    Expr::Postfix { expr: e, func } => {
      let new_expr = try_symbol_replace_all(e, pattern_sym, replacement);
      let new_func = try_symbol_replace_all(func, pattern_sym, replacement);
      (new_expr.is_some() || new_func.is_some()).then(|| Expr::Postfix {
        expr: Box::new(new_expr.unwrap_or_else(|| (**e).clone())),
        func: Box::new(new_func.unwrap_or_else(|| (**func).clone())),
      })
    }
    Expr::Function { body } => {
      try_symbol_replace_all(body, pattern_sym, replacement).map(|new_body| {
        Expr::Function {
          body: Box::new(new_body),
        }
      })
    }
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      try_symbol_replace_all(body, pattern_sym, replacement).map(|new_body| {
        Expr::NamedFunction {
          params: params.clone(),
          body: Box::new(new_body),
          bracketed: *bracketed,
        }
      })
    }
    // A blank's head restriction and a pattern's own name are ordinary
    // symbols in the expression: `x_obj /. obj -> t` is `x_t`, which is how
    // WLJS's `CreateUType` derives one object type's definitions from
    // another's. They are held here as plain strings rather than as
    // subexpressions, so the generic recursion above cannot see them.
    Expr::Pattern {
      name,
      head,
      blank_type,
    } => {
      let (new_name, new_head) =
        renamed_pattern_parts(name, head.as_deref(), pattern_sym, replacement)?;
      Some(Expr::Pattern {
        name: new_name,
        head: new_head,
        blank_type: *blank_type,
      })
    }
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => {
      let renamed =
        renamed_pattern_parts(name, head.as_deref(), pattern_sym, replacement);
      let new_test = try_symbol_replace_all(test, pattern_sym, replacement);
      let (new_name, new_head) =
        renamed.unwrap_or_else(|| (name.clone(), head.clone()));
      (new_name != *name || new_head != *head || new_test.is_some()).then(
        || Expr::PatternTest {
          name: new_name,
          head: new_head,
          blank_type: *blank_type,
          test: Box::new(new_test.unwrap_or_else(|| (**test).clone())),
        },
      )
    }
    Expr::PatternOptional {
      name,
      head,
      default,
    } => {
      let renamed =
        renamed_pattern_parts(name, head.as_deref(), pattern_sym, replacement);
      let new_default = default
        .as_ref()
        .and_then(|d| try_symbol_replace_all(d, pattern_sym, replacement));
      let (new_name, new_head) =
        renamed.unwrap_or_else(|| (name.clone(), head.clone()));
      (new_name != *name || new_head != *head || new_default.is_some()).then(
        || Expr::PatternOptional {
          name: new_name,
          head: new_head,
          default: new_default.map(Box::new).or_else(|| default.clone()),
        },
      )
    }
    _ => None,
  }
}

/// The name and head-restriction a pattern gets when `pattern_sym -> replacement`
/// is applied to it, or `None` when neither names `pattern_sym`. Only a symbol
/// can stand in, because both slots are stored as bare names.
fn renamed_pattern_parts(
  name: &str,
  head: Option<&str>,
  pattern_sym: &str,
  replacement: &Expr,
) -> Option<(String, Option<String>)> {
  let Expr::Identifier(new_symbol) = replacement else {
    return None;
  };
  let renames_name = name == pattern_sym;
  let renames_head = head == Some(pattern_sym);
  (renames_name || renames_head).then(|| {
    (
      if renames_name {
        new_symbol.clone()
      } else {
        name.to_string()
      },
      if renames_head {
        Some(new_symbol.clone())
      } else {
        head.map(str::to_string)
      },
    )
  })
}

/// Rewrite the elements of `items` with `f`, which answers `None` for an
/// element it leaves alone. Returns `None` when nothing changed, and
/// otherwise the new element list. Unchanged elements are only copied once
/// something actually changes, so a replacement that misses a large element
/// (an InterpolatingFunction's data table, say) does not pay to clone it.
fn map_unchanged_lazily<E>(
  items: &[Expr],
  mut f: impl FnMut(&Expr) -> Result<Option<Expr>, E>,
) -> Result<Option<Vec<Expr>>, E> {
  let mut out: Option<Vec<Expr>> = None;
  for (i, item) in items.iter().enumerate() {
    match f(item)? {
      Some(new_item) => out
        .get_or_insert_with(|| {
          let mut v = Vec::with_capacity(items.len());
          v.extend_from_slice(&items[..i]);
          v
        })
        .push(new_item),
      None => {
        if let Some(v) = out.as_mut() {
          v.push(item.clone());
        }
      }
    }
  }
  Ok(out)
}

/// Try Flat subsequence replacement. For a Flat function f, matches f[a,b] within f[a,b,c]
/// by trying contiguous subsequences. Recursively applies to subexpressions.
fn try_flat_replace_all(
  expr: &Expr,
  pattern: &Expr,
  replacement: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  if let Some(result) = try_flat_replace_here(expr, pattern, replacement)? {
    return Ok(Some(result));
  }
  match expr {
    Expr::FunctionCall { name, args } => Ok(
      map_unchanged_lazily(args, |arg| {
        try_flat_replace_all(arg, pattern, replacement)
      })?
      .map(|new_args| Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      }),
    ),
    Expr::List(items) => Ok(
      map_unchanged_lazily(items, |item| {
        try_flat_replace_all(item, pattern, replacement)
      })?
      .map(|new_items| Expr::List(new_items.into())),
    ),
    _ => Ok(None),
  }
}

/// Flat-attribute subsequence matching of `pattern` against the arguments
/// of `expr` itself (not of its subexpressions): `a x yp /. a yp -> w`
/// rewrites the `Times` to `w x`.
fn try_flat_replace_here(
  expr: &Expr,
  pattern: &Expr,
  replacement: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  match expr {
    Expr::FunctionCall { name, args } => {
      let has_flat = is_builtin_flat(name)
        || crate::func_attrs_contains(name, Attributes::Flat);
      if has_flat
        && let Expr::FunctionCall {
          name: pat_name,
          args: pat_args,
        } = pattern
        && pat_name == name
        && pat_args.len() < args.len()
      {
        let has_orderless = is_builtin_orderless(name)
          || crate::func_attrs_contains(name, Attributes::Orderless);
        if has_orderless {
          // For Flat+Orderless: try all combinations of sub_len args
          let sub_len = pat_args.len();
          let indices: Vec<usize> = (0..args.len()).collect();
          if let Some((matched_indices, bindings)) =
            find_orderless_subset_match(name, args, &indices, pat_args, sub_len)
            && let Some(replaced) =
              instantiate_replacement(replacement, &bindings)?
          {
            let mut new_args: Vec<Expr> = args
              .iter()
              .enumerate()
              .filter(|(i, _)| !matched_indices.contains(i))
              .map(|(_, a)| a.clone())
              .collect();
            new_args.push(replaced);
            if new_args.len() == 1 {
              return Ok(Some(new_args.into_iter().next().unwrap()));
            }
            return Ok(Some(Expr::FunctionCall {
              name: name.clone(),
              args: new_args.into(),
            }));
          }
        } else {
          // For Flat only: try contiguous subsequences. Without
          // OneIdentity, Wolfram treats each individual arg of the
          // Flat function as `head[arg]` ("f[Flat] treats f[x] as
          // f[f[x]]"). So when matching `r[x_, x_]` against
          // `r[b, b]`, we try the wrapped form `r[r[b], r[b]]` first
          // — that binds `x = r[b]` for `r[a, b, b, c] /. r[x_, x_]
          // -> rp[x]` → `r[a, rp[r[b]], c]`. The literal form is the
          // fallback so plain literal patterns like `f[a, b, c] /.
          // f[a, b] -> d` still match.
          let has_one_identity =
            crate::func_attrs_contains(name, Attributes::OneIdentity);
          let sub_len = pat_args.len();
          for start in 0..=(args.len() - sub_len) {
            let try_match =
              |sub_args: Vec<Expr>| -> Option<Vec<(String, Expr)>> {
                let sub_expr = Expr::FunctionCall {
                  name: name.clone(),
                  args: sub_args.into(),
                };
                match_pattern(&sub_expr, pattern)
              };
            let literal_args: Vec<Expr> = args[start..start + sub_len].to_vec();
            let mut bindings_opt: Option<Vec<(String, Expr)>> = None;
            if !has_one_identity {
              let wrapped: Vec<Expr> = literal_args
                .iter()
                .map(|a| Expr::FunctionCall {
                  name: name.clone(),
                  args: vec![a.clone()].into(),
                })
                .collect();
              bindings_opt = try_match(wrapped);
            }
            if bindings_opt.is_none() {
              bindings_opt = try_match(literal_args);
            }
            if let Some(bindings) = bindings_opt
              && let Some(replaced) =
                instantiate_replacement(replacement, &bindings)?
            {
              let mut new_args = args[..start].to_vec();
              new_args.push(replaced);
              new_args.extend_from_slice(&args[start + sub_len..]);
              if new_args.len() == 1 {
                return Ok(Some(new_args.into_iter().next().unwrap()));
              }
              return Ok(Some(Expr::FunctionCall {
                name: name.clone(),
                args: new_args.into(),
              }));
            }
          }
        }
      }
      Ok(None)
    }
    _ => Ok(None),
  }
}

/// Apply ReplaceAll operation on AST (expr /. rules)
/// Uses AST-based structural pattern matching for patterns containing blanks (n_, x_Head, etc.),
/// falls back to string-based matching for simple patterns.
/// Unwrap a top-level `HoldPattern[p]` from a pattern expression. HoldPattern
/// is transparent to matching — it only prevents evaluation of the wrapped
/// expression when parsing.
fn strip_hold_pattern(pattern: &Expr) -> Expr {
  canonicalize_pattern(pattern)
}

/// An Association used as a replacement-rules argument behaves as if it
/// were the list of its `key -> value` pairs (Wolfram accepts an
/// Association anywhere a list of rules is expected). Non-Association
/// expressions pass through unchanged so callers can use this
/// unconditionally.
fn association_to_rules(rules: &Expr) -> Expr {
  match rules {
    Expr::Association(pairs) => Expr::List(
      pairs
        .iter()
        .map(|(k, v)| rule_expr(k.clone(), v.clone()))
        .collect(),
    ),
    other => other.clone(),
  }
}

/// Canonicalize the left-hand side of every rule in `rules` (see
/// [`canonicalize_pattern`]), so the AST, Flat and string-based replacement
/// paths below all see the same pattern — a `HoldPattern[…]` left in place
/// would make the string path compare against the wrapper.
/// Whether `canonicalize_rules` would change anything: it rewrites only the
/// patterns, so a rule's replacement — often a large value such as an
/// NDSolve solution — is never walked.
fn rules_need_canonicalization(rules: &Expr) -> bool {
  match rules {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      needs_canonicalization(pattern)
    }
    Expr::List(items) => items.iter().any(rules_need_canonicalization),
    _ => false,
  }
}

fn canonicalize_rules(rules: &Expr) -> Expr {
  match rules {
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(canonicalize_pattern(pattern), *replacement.clone()),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(canonicalize_pattern(pattern), *replacement.clone()),
    Expr::List(items) => {
      Expr::List(items.iter().map(canonicalize_rules).collect())
    }
    other => other.clone(),
  }
}

fn is_interpolating_function(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == "InterpolatingFunction")
}

fn contains_interpolating_function(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      name == "InterpolatingFunction"
        || args.iter().any(contains_interpolating_function)
    }
    // The bulk of a large evaluated expression (a table of numbers) is
    // walked in place, without collecting each node's children first.
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::String(_)
    | Expr::Identifier(_) => false,
    Expr::List(items) => items.iter().any(contains_interpolating_function),
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .any(contains_interpolating_function),
  }
}

/// Swap every `InterpolatingFunction[…]` in `e` for a placeholder symbol
/// and remember the original in `held`.
fn shield_interpolating_functions(e: &Expr, held: &RefCell<Vec<Expr>>) -> Expr {
  if is_interpolating_function(e) {
    let mut held = held.borrow_mut();
    // Restoring copies it once per placeholder (`v[#] & /@ Range[0, 1000,
    // 0.1] /. sol`); shared, each copy is a pointer copy.
    let mut shared = e.clone();
    crate::evaluator::core_eval::share_large_lists(&mut shared, 0);
    held.push(shared);
    return Expr::Identifier(format!(
      "$InterpolatingFunctionHold{}$",
      held.len()
    ));
  }
  if contains_interpolating_function(e) {
    return crate::syntax::map_children(e, &|c| {
      shield_interpolating_functions(c, held)
    });
  }
  e.clone()
}

/// Shield the `InterpolatingFunction`s that rules substitute in (an NDSolve
/// solution `{x -> InterpolatingFunction[…]}`), but not a pattern that names
/// the head (`InterpolatingFunction[d_, __] :> d`), which has to stay a
/// pattern.
fn shield_rule_values(rules: &Expr, held: &RefCell<Vec<Expr>>) -> Expr {
  match rules {
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(
      *pattern.clone(),
      shield_interpolating_functions(replacement, held),
    ),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(
      *pattern.clone(),
      shield_interpolating_functions(replacement, held),
    ),
    Expr::List(items) => {
      Expr::List(items.iter().map(|r| shield_rule_values(r, held)).collect())
    }
    _ => shield_interpolating_functions(rules, held),
  }
}

fn held_interpolating_function(name: &str, held: &[Expr]) -> Option<Expr> {
  let n = name
    .strip_prefix("$InterpolatingFunctionHold")?
    .strip_suffix('$')?
    .parse::<usize>()
    .ok()?;
  held.get(n.checked_sub(1)?).cloned()
}

fn restore_interpolating_functions(e: &Expr, held: &[Expr]) -> Expr {
  match e {
    Expr::Identifier(name) => {
      held_interpolating_function(name, held).unwrap_or_else(|| e.clone())
    }
    // `f[x]` with a placeholder head is the stored function applied to `x`.
    Expr::FunctionCall { name, args }
      if let Some(func) = held_interpolating_function(name, held) =>
    {
      Expr::CurriedCall {
        func: Box::new(func),
        args: args
          .iter()
          .map(|a| restore_interpolating_functions(a, held))
          .collect(),
      }
    }
    _ => crate::syntax::map_children(e, &|c| {
      restore_interpolating_functions(c, held)
    }),
  }
}

/// Whether a rule with left-hand side `lhs` could match something inside an
/// `InterpolatingFunction`, whose arguments hold only numbers and lists. A
/// symbol or a call with a concrete head (`t`, `g[x_]`) cannot; numbers,
/// lists and bare patterns (`4`, `{a_, b_}`, `_Real`) can.
fn rule_can_reach_interpolation_data(lhs: &Expr) -> bool {
  match lhs {
    Expr::Identifier(s) => s == "List" || s == "InterpolatingFunction",
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "List"
        | "InterpolatingFunction"
        | "Pattern"
        | "Blank"
        | "BlankSequence"
        | "BlankNullSequence"
        | "Alternatives"
        | "Condition"
        | "PatternTest"
        | "Optional"
        | "Except"
        | "Verbatim"
        | "HoldPattern"
        | "Repeated"
        | "RepeatedNull"
        | "Longest"
        | "Shortest"
    ),
    _ => true,
  }
}

/// Whether any rule in `rules` could reach into an `InterpolatingFunction`'s
/// data; true for anything that is not plainly a (list of) rule(s).
fn rules_reach_interpolation_data(rules: &Expr) -> bool {
  match rules {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      rule_can_reach_interpolation_data(pattern)
    }
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      rule_can_reach_interpolation_data(&args[0])
    }
    Expr::List(items) => items.iter().any(rules_reach_interpolation_data),
    _ => true,
  }
}

/// A `Rule[a, b]` call left in call form (some list functions hand back
/// their elements unevaluated) is a rule all the same.
fn has_rule_call(rules: &Expr) -> bool {
  match rules {
    Expr::FunctionCall { name, args }
      if (name == "Rule" || name == "RuleDelayed") && args.len() == 2 =>
    {
      true
    }
    Expr::List(items) => items.iter().any(has_rule_call),
    _ => false,
  }
}

fn rule_calls_to_rules(rules: &Expr) -> Expr {
  match rules {
    Expr::FunctionCall { name, args } if name == "Rule" && args.len() == 2 => {
      rule_expr(args[0].clone(), args[1].clone())
    }
    Expr::FunctionCall { name, args }
      if name == "RuleDelayed" && args.len() == 2 =>
    {
      rule_delayed_expr(args[0].clone(), args[1].clone())
    }
    Expr::List(items) => {
      Expr::List(items.iter().map(rule_calls_to_rules).collect())
    }
    other => other.clone(),
  }
}

/// `expr /. rules`. A rule that can only match symbols or calls with a
/// concrete head finds nothing inside an `InterpolatingFunction`'s
/// tabulated data, so each one is set aside as a placeholder while such
/// rules run, instead of every replacement path walking, formatting and
/// copying thousands of points (sampling an NDSolve result through
/// `x[t] /. sol /. t -> 2.`). Any other rule reaches into the data as in
/// wolframscript: `Interpolation[{1, 4, 9, 16}] /. 4 -> 5` changes it.
pub fn apply_replace_all_ast(
  expr: &Expr,
  rules: &Expr,
) -> Result<Expr, InterpreterError> {
  let normalized;
  let rules = if has_rule_call(rules) {
    normalized = rule_calls_to_rules(rules);
    &normalized
  } else {
    rules
  };
  // The interpolations are shielded before anything else walks the
  // expression and the rules, so the walks below skip their data.
  if !contains_interpolating_function(expr)
    && !contains_interpolating_function(rules)
  {
    return apply_replace_all_canonical(expr, rules);
  }
  let held = RefCell::new(Vec::new());
  let shielded_expr = if rules_reach_interpolation_data(rules) {
    expr.clone()
  } else {
    shield_interpolating_functions(expr, &held)
  };
  let shielded_rules = shield_rule_values(rules, &held);
  let result = apply_replace_all_canonical(&shielded_expr, &shielded_rules)?;
  Ok(restore_interpolating_functions(&result, &held.borrow()))
}

/// `expr /. rules` once a held `a - b` is `Plus[a, Times[-1, b]]` (in a
/// HoldPattern as well), so rules see that tree. An expression no rule
/// changed comes back as written.
fn apply_replace_all_canonical(
  expr: &Expr,
  rules: &Expr,
) -> Result<Expr, InterpreterError> {
  use crate::functions::expr_form::{
    canonicalize_subtractions, contains_subtraction,
  };
  if contains_subtraction(expr) || contains_subtraction(rules) {
    let canonical = canonicalize_subtractions(expr);
    let rules = canonicalize_subtractions(rules);
    let result = apply_replace_all_ast_impl(&canonical, &rules)?;
    return Ok(if expr_equal(&result, &canonical) {
      expr.clone()
    } else {
      result
    });
  }
  apply_replace_all_ast_impl(expr, rules)
}

thread_local! {
  /// The rules of the `ReplaceAll`s in progress, innermost last.
  static NESTED_GRAPHIC_RULES: RefCell<Vec<Expr>> = const { RefCell::new(Vec::new()) };
}

/// Keeps `rules` on `NESTED_GRAPHIC_RULES` while it lives.
struct NestedGraphicRules;

impl NestedGraphicRules {
  fn push(rules: &Expr) -> Self {
    NESTED_GRAPHIC_RULES.with(|s| s.borrow_mut().push(rules.clone()));
    Self
  }
}

impl Drop for NestedGraphicRules {
  fn drop(&mut self) {
    NESTED_GRAPHIC_RULES.with(|s| {
      s.borrow_mut().pop();
    });
  }
}

/// A rendered graphic the replacement walkers met below the top of the
/// expression (`{plot, …} //. k -> 2`, the layers a Demonstration collects
/// for `Show`): rewritten the way a graphic at the top is, so the rules reach
/// the ticks, labels and primitives it remembers. `None` when nothing in it
/// changed.
fn replace_in_nested_graphic(
  graphic: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let Some(rules) = NESTED_GRAPHIC_RULES.with(|s| s.borrow().last().cloned())
  else {
    return Ok(None);
  };
  let replaced = apply_replace_all_ast(graphic, &rules)?;
  // Compared through `Debug`: a rendering prints as `-Graphics-` otherwise.
  Ok((format!("{replaced:?}") != format!("{graphic:?}")).then_some(replaced))
}

fn apply_replace_all_ast_impl(
  expr: &Expr,
  rules: &Expr,
) -> Result<Expr, InterpreterError> {
  let assoc_list;
  let rules = if matches!(rules, Expr::Association(_)) {
    assoc_list = association_to_rules(rules);
    &assoc_list
  } else {
    rules
  };
  let canonical;
  let rules = if rules_need_canonicalization(rules) {
    canonical = canonicalize_rules(rules);
    &canonical
  } else {
    rules
  };

  // `Graphics[Plot[…]]` — the wrapper a Demonstration writes when it
  // collects layers for a later `Show` — *is* the picture it wraps, but it
  // only becomes one when rendered. Render it first, so a rule naming one of
  // the picture's primitives reaches them rather than the unevaluated call.
  if let Expr::FunctionCall { name, args: gargs } = expr
    && (name == "Graphics" || name == "Graphics3D")
    && gargs.len() == 1
    && crate::functions::graphics::wraps_rendered_graphic(&gargs[0])
  {
    let gargs: Vec<Expr> = gargs.iter().cloned().collect();
    let rendered = if name == "Graphics" {
      crate::functions::graphics::graphics_ast(&gargs)
    } else {
      crate::functions::plot3d::graphics3d_ast(&gargs)
    };
    if let Ok(rendered @ Expr::Graphics { .. }) = rendered {
      return apply_replace_all_ast(&rendered, rules);
    }
  }

  // A rendered graphic is opaque to pattern replacement except for its
  // remembered symbolic `structure`: Wolfram's `plot /. Tooltip[x_, ___] :> x`
  // rewrites the graphic's content in place. The rendering (SVG) is kept;
  // only the structure is transformed so later structural access (`[[1]]`)
  // sees the replaced form. Without this, the graphic would be serialized to
  // its `-Graphics-` placeholder and fail to re-parse.
  if let Expr::Graphics {
    svg,
    is_3d,
    source,
    head,
    structure,
  } = expr
  {
    // Like any expression, the graphic as a whole is tried first:
    // `plot /. _Graphics -> 0` replaces the entire picture.
    if let Some(result) = try_replace_top(expr, rules)? {
      return Ok(result);
    }
    // A plot remembers its curve as sampled series rather than as symbolic
    // primitives, so a rule naming one of those primitives — the
    // Demonstrations idiom `plot /. L_Line :> {Red,
    // GeometricTransformation[L, …]}`, which mirrors a curve about a line —
    // would find nothing to match. Expand the series into the primitives the
    // plot stands for and rewrite those. A wrapper that only remembers the
    // picture it holds (`Graphics[Plot[…]]`) is redrawn from its rewritten
    // structure for the same reason.
    //
    // Only a rule that actually changed something replaces the picture:
    // everything else keeps the original rendering, so an unrelated rule
    // cannot quietly turn a plot into a bag of primitives.
    let symbolic = match (structure, source) {
      (Some(s), _) => Some(s.as_ref().clone()),
      (None, Some(source)) => {
        // `Plot`'s own renderer picks the height from `image_size` directly
        // (golden-ratio default or an explicit `AspectRatio`/`ImageSize ->
        // {w, h}`) rather than storing an `AspectRatio` rule in
        // `source.options`. Rebuilding a plain `Graphics[primitives, …]`
        // call from that data loses that shape: the generic renderer falls
        // back to fitting the primitives' own bounding box, which an
        // `Arrow` primitive (an idiom like `plot /. Line -> Arrow` for
        // flow-direction markers) can throw wildly off. Pin the aspect the
        // original plot actually rendered at unless the options already
        // fix it.
        let mut opts: Vec<Expr> = source.options.clone();
        if crate::functions::graphics::plot_options_need_aspect_ratio(
          &source.options,
        ) {
          opts.push(rule_expr(
            id_expr("AspectRatio"),
            Expr::Real(crate::functions::graphics::plot_source_aspect_ratio(
              source,
            )),
          ));
        }
        // The plot's own defaults that `source.options` (only the options
        // it was given) leaves out: its axes, and the padded range it drew.
        let named = |n: &str| {
          source.options.iter().any(|o| {
            matches!(o, Expr::Rule { pattern, .. }
              if crate::functions::graphics::option_name(pattern) == Some(n))
          })
        };
        if !*is_3d {
          if !named("Axes") && !named("Frame") {
            opts.push(rule_expr(id_expr("Axes"), id_expr("True")));
          }
          if !named("PlotRange") && !named("PlotRangePadding") {
            let pair = |(a, b): (f64, f64)| {
              Expr::List(vec![Expr::Real(a), Expr::Real(b)].into())
            };
            // A log axis is drawn in `Log` space, as its primitives are.
            let scaled =
              crate::functions::graphics::log_scaled_plot_source(source);
            opts.push(rule_expr(
              id_expr("PlotRange"),
              Expr::List(
                vec![pair(scaled.x_range), pair(scaled.y_range)].into(),
              ),
            ));
            opts.push(rule_expr(id_expr("PlotRangePadding"), id_expr("None")));
          }
        }
        Some(call(
          if *is_3d { "Graphics3D" } else { "Graphics" },
          std::iter::once(Expr::List(
            crate::functions::graphics::plot_source_primitives(source).into(),
          ))
          .chain(opts)
          .collect(),
        ))
      }
      (None, None) => None,
    };
    if let Some(symbolic) = symbolic {
      let replaced = apply_replace_all_ast(&symbolic, rules)?;
      // Compared through `Debug`, not InputForm: a nested rendering prints
      // as the placeholder `-Graphics-` either way, so InputForm cannot
      // tell a rewritten inner picture from the original one.
      if format!("{replaced:?}") != format!("{symbolic:?}")
        && let Expr::FunctionCall { name, args } = &replaced
        && (name == "Graphics" || name == "Graphics3D")
      {
        // `Graphics[…]` stays symbolic under ordinary evaluation, so the
        // renderer is called outright.
        let args: Vec<Expr> = args.iter().cloned().collect();
        let rendered = if name == "Graphics" {
          crate::functions::graphics::graphics_ast(&args)
        } else {
          crate::functions::plot3d::graphics3d_ast(&args)
        };
        if let Ok(rendered @ Expr::Graphics { .. }) = rendered {
          return Ok(rendered);
        }
      }
    }
    let new_structure = match structure {
      Some(s) => Some(Box::new(apply_replace_all_ast(s, rules)?)),
      None => None,
    };
    return Ok(Expr::Graphics {
      svg: svg.clone(),
      is_3d: *is_3d,
      source: source.clone(),
      head: head.clone(),
      structure: new_structure,
    });
  }

  // The walkers below treat a rendered graphic they reach inside `expr` as a
  // leaf; they hand it back here through `replace_in_nested_graphic`, which
  // needs the rules that are being applied.
  let _rules_guard = NestedGraphicRules::push(rules);

  // Try AST-based structural pattern matching first for single rules
  match rules {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      let stripped = strip_hold_pattern(pattern);
      let (pat_expr, condition) = extract_pattern_and_condition(&stripped);
      if contains_pattern(&pat_expr)
        && let Some(result) = try_ast_pattern_replace(
          expr,
          &pat_expr,
          replacement,
          condition.as_deref(),
        )?
      {
        return Ok(result);
      }
    }
    _ => {}
  }

  // Try Flat subsequence matching at AST level
  if let Expr::Rule {
    pattern,
    replacement,
  }
  | Expr::RuleDelayed {
    pattern,
    replacement,
  } = rules
  {
    if let Some(result) = try_flat_replace_all(expr, pattern, replacement)? {
      return Ok(result);
    }
    // The structural matchers are authoritative for a pattern rule: when
    // they found nothing to rewrite — including a match whose `/;` guard on
    // the replacement failed — the textual fallback below must not have a
    // second go, or `1 /. x_ :> 5 /; x > 2` would come out as the
    // unevaluated guard instead of `1`.
    let stripped = strip_hold_pattern(pattern);
    if !matches!(stripped, Expr::Raw(_)) && contains_pattern(&stripped) {
      return Ok(expr.clone());
    }
  }

  // Try AST-level symbol replacement (handles Expr::List head replacement for List -> X)
  if let Expr::Rule {
    pattern,
    replacement,
  }
  | Expr::RuleDelayed {
    pattern,
    replacement,
  } = rules
  {
    let stripped = strip_hold_pattern(pattern);
    // `I` is a number, not a symbol whose name is looked for: the one inside
    // `1 + I` is no part of that number.
    if matches!(&stripped, Expr::Identifier(s) if s == "I") {
      return apply_replace_all_multi_ast(expr, &[(&stripped, replacement)]);
    }
    if let Expr::Identifier(pat_sym) = &stripped {
      if let Some(result) = try_symbol_replace_all(expr, pat_sym, replacement) {
        return Ok(result);
      }
      // A user symbol that occurs nowhere has nothing to replace. Saying so
      // here spares the textual fallback below, which prints and reparses
      // the whole expression (half a second for `r /. q -> 1` on a
      // 455-term sum) only to rebuild it unchanged.
      if (!crate::evaluator::functions::is_builtin_symbol(pat_sym)
        || pat_sym == "SparseArray")
        && !may_mention_symbol(expr, pat_sym)
      {
        return Ok(expr.clone());
      }
    }
    // A rule whose left side is a literal expression rather than a pattern
    // (`r[t] -> h[t]/2`, the substitution a related-rates problem writes)
    // rewrites every subexpression equal to it. Without this the rewrite fell
    // through to the textual replacement below, which drops the brackets the
    // replacement needs: `π r[t]^2 h[t]/3 /. r[t] -> h[t]/2` came out as
    // `π h[t]^2/12` — the substituted radius silently lost its square.
    //
    // When nothing equals it, nothing is replaced: the textual fallback below
    // would find the digits of `3` inside the atomic integer `-3`
    // (`-3 /. 3 -> 2` came out as `-2`).
    if !matches!(stripped, Expr::Identifier(_)) && !contains_pattern(&stripped)
    {
      // `lit :> value /; test` applies only when the test holds (there are
      // no pattern variables to bind, so it is decided once).
      let replacement: &Expr = match replacement.as_ref() {
        Expr::FunctionCall { name, args }
          if name == "Condition" && args.len() == 2 =>
        {
          match evaluate_expr_to_expr(&args[1])? {
            Expr::Identifier(ref t) if t == "True" => &args[0],
            _ => return Ok(expr.clone()),
          }
        }
        other => other,
      };
      return Ok(
        replace_literal_subexpr(expr, &stripped, replacement)
          .unwrap_or_else(|| expr.clone()),
      );
    }
  }

  // Extract pattern and replacement strings for string-based matching
  let (pattern_str, replacement_str) = match rules {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => (expr_to_string(pattern), expr_to_string(replacement)),
    Expr::List(items) if !items.is_empty() => {
      // If the list is a "tree of rule sets" (every element is either a Rule
      // or a List that itself is a tree of rule sets), recurse: `expr /. {r1,
      // r2}` becomes `{expr /. r1, expr /. r2}`. A *flat* rule list is a
      // single rule set, not a tree — so only recurse when at least one
      // element is a List.
      fn is_rule_tree(e: &Expr) -> bool {
        match e {
          Expr::Rule { .. } | Expr::RuleDelayed { .. } => true,
          Expr::List(inner) => inner.iter().all(is_rule_tree),
          _ => false,
        }
      }
      let any_list_child =
        items.iter().any(|item| matches!(item, Expr::List(_)));
      if any_list_child && items.iter().all(is_rule_tree) {
        let results: Result<Vec<Expr>, _> = items
          .iter()
          .map(|sub_rules| apply_replace_all_ast(expr, sub_rules))
          .collect();
        return results.map(|v| Expr::List(v.into()));
      }
      // Multiple rules - apply at AST level for correctness and performance.
      // Collect (pattern_expr, replacement_expr) pairs.
      let rule_exprs: Vec<(&Expr, &Expr)> = items
        .iter()
        .filter_map(|rule| match rule {
          Expr::Rule {
            pattern,
            replacement,
          }
          | Expr::RuleDelayed {
            pattern,
            replacement,
          } => Some((pattern.as_ref(), replacement.as_ref())),
          _ => None,
        })
        .collect();
      return apply_replace_all_multi_ast(expr, &rule_exprs);
    }
    _ => return Ok(expr.clone()),
  };

  // Fall back to string-based function for simple patterns
  let expr_str = expr_to_string(expr);
  let result =
    apply_replace_all_direct(&expr_str, &pattern_str, &replacement_str)?;
  // A rendered graphic nested anywhere in `expr` (e.g. the unevaluated
  // `Part[chart, 1]` a Part extraction leaves behind when the chart has no
  // symbolic primitives to index, as PieChart's rasterized result doesn't)
  // serializes to the output-only placeholder `-Graphics-`, which cannot be
  // parsed back. Since the pattern found nothing to replace in `expr_str`
  // either (the placeholder hides any real content from the string search
  // just as it hides it from `string_to_expr`), the correct ReplaceAll
  // result is `expr` unchanged rather than a hard parse error.
  string_to_expr(&result).or_else(|err| {
    if result == expr_str {
      Ok(expr.clone())
    } else {
      Err(err)
    }
  })
}

/// Default maximum number of ReplaceRepeated scans, matching wolframscript's
/// `MaxIterations` default of 65536.
pub const REPLACE_REPEATED_DEFAULT_MAX: usize = 65536;

/// Apply ReplaceRepeated operation on AST (expr //. rules)
/// Applies ReplaceAll repeatedly until the expression stops changing.
pub fn apply_replace_repeated_ast(
  expr: &Expr,
  rules: &Expr,
) -> Result<Expr, InterpreterError> {
  apply_replace_repeated_ast_with_max(expr, rules, REPLACE_REPEATED_DEFAULT_MAX)
}

/// Apply ReplaceRepeated with an explicit `MaxIterations` bound. Applies
/// ReplaceAll repeatedly until the expression stops changing or the bound is
/// reached. When the bound is exhausted while the expression is still
/// changing, emits the `ReplaceRepeated::rrlim` message (matching
/// wolframscript) and returns the partially reduced result.
pub fn apply_replace_repeated_ast_with_max(
  expr: &Expr,
  rules: &Expr,
  max_iterations: usize,
) -> Result<Expr, InterpreterError> {
  // A list of rule lists (several solutions) is one replacement per list.
  if let Expr::List(sets) = rules
    && !sets.is_empty()
    && sets.iter().all(|r| matches!(r, Expr::List(_)))
  {
    let mut results = Vec::with_capacity(sets.len());
    for set in sets {
      results.push(apply_replace_repeated_ast_with_max(
        expr,
        set,
        max_iterations,
      )?);
    }
    return Ok(Expr::List(results.into()));
  }
  let mut current = expr.clone();
  let mut converged = false;
  for _ in 0..max_iterations {
    let next = apply_replace_all_ast(&current, rules)?;
    if expr_equal(&next, &current) {
      converged = true;
      break;
    }
    // Re-evaluate after substitution so e.g. 3^2 becomes 9
    current = evaluate_expr_to_expr(&next)?;
  }
  if !converged {
    // The iteration budget was exhausted (or was zero). Emit the rrlim
    // message only when another scan would still change the result, so a
    // result that is already a fixed point at the boundary stays quiet.
    let next = apply_replace_all_ast(&current, rules)?;
    if !expr_equal(&next, &current) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ReplaceRepeated::rrlim: Exiting after ",
        expr,
        &format!(" scanned {max_iterations} times."),
      ));
    }
  }
  Ok(current)
}

/// Replace every subexpression structurally equal to `target` with
/// `replacement`. `None` when `target` occurs nowhere, so the caller can fall
/// through to the other matching strategies.
fn replace_literal_subexpr(
  expr: &Expr,
  target: &Expr,
  replacement: &Expr,
) -> Option<Expr> {
  if is_array_atom(expr) && !expr_equal(expr, target) {
    return None;
  }
  let hit = std::cell::Cell::new(false);
  // `Derivative[1][y]` is stored flat as `Derivative[1, y]` (or curried, as
  // NDSolve builds it), and its application `y'[t]` as
  // `Derivative[1, y, t]`: a call that extends the target's arguments is the
  // target applied to the rest.
  let flat_target = flat_derivative(target);
  let derivative_arity = match flat_target.as_ref() {
    Some(Expr::FunctionCall { args, .. })
      if args.last().is_some_and(|f| !matches!(f, Expr::Integer(_))) =>
    {
      Some(args.len())
    }
    _ => None,
  };
  let result =
    crate::functions::string_ast::map_expr_tree(expr, &|node: &Expr| {
      if expr_equal(node, target) {
        hit.set(true);
        return Some(replacement.clone());
      }
      if matches!(node, Expr::Graphics { .. }) {
        let replaced = replace_in_nested_graphic(node).ok().flatten();
        hit.set(hit.get() || replaced.is_some());
        return Some(replaced.unwrap_or_else(|| node.clone()));
      }
      // The keys of an association are out of reach.
      if let Expr::Association(pairs) = node {
        let new_pairs = pairs
          .iter()
          .map(|(k, v)| {
            let new_v = replace_literal_subexpr(v, target, replacement);
            if new_v.is_some() {
              hit.set(true);
            }
            let new_v = new_v.unwrap_or_else(|| v.clone());
            (k.clone(), keep_delayed_key(k, v, new_v))
          })
          .collect();
        return Some(Expr::Association(new_pairs));
      }
      let (Some(k), Some(flat_target)) = (derivative_arity, &flat_target)
      else {
        return None;
      };
      let flat_node = flat_derivative(node)?;
      let Expr::FunctionCall { name, args } = &flat_node else {
        return None;
      };
      let head = Expr::FunctionCall {
        name: name.clone(),
        args: args[..k.min(args.len())].to_vec().into(),
      };
      if args.len() < k || !expr_equal(&head, flat_target) {
        return None;
      }
      hit.set(true);
      if args.len() == k {
        return Some(replacement.clone());
      }
      let rest: Vec<Expr> = args[k..]
        .iter()
        .map(|a| {
          replace_literal_subexpr(a, target, replacement)
            .unwrap_or_else(|| a.clone())
        })
        .collect();
      Some(match replacement {
        Expr::Identifier(f) => Expr::FunctionCall {
          name: f.clone(),
          args: rest.into(),
        },
        other => Expr::CurriedCall {
          func: Box::new(other.clone()),
          args: rest,
        },
      })
    });
  hit.get().then_some(result)
}

/// A `Derivative` in its flat form `Derivative[n…, f, args…]`, from either
/// that form or the curried `Derivative[n…][f][args…]`.
fn flat_derivative(e: &Expr) -> Option<Expr> {
  match e {
    Expr::FunctionCall { name, .. } if name == "Derivative" => Some(e.clone()),
    Expr::CurriedCall { func, args } => {
      let flat = flat_derivative(func)?;
      let Expr::FunctionCall { name, args: inner } = &flat else {
        return None;
      };
      let mut all: Vec<Expr> = inner.to_vec();
      all.extend(args.iter().cloned());
      Some(Expr::FunctionCall {
        name: name.clone(),
        args: all.into(),
      })
    }
    _ => None,
  }
}

/// The curried form `Derivative[n…][f][args…]` of a flat
/// `Derivative[n…, f, args…]` (orders, then the function, then any
/// arguments). `None` for any other shape.
fn curried_derivative(e: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "Derivative" {
    return None;
  }
  let orders = args
    .iter()
    .take_while(|a| matches!(a, Expr::Integer(_)))
    .count();
  if orders == 0 || orders >= args.len() {
    return None;
  }
  let head = Expr::CurriedCall {
    func: Box::new(Expr::FunctionCall {
      name: name.clone(),
      args: args[..orders].to_vec().into(),
    }),
    args: vec![args[orders].clone()],
  };
  let rest = &args[orders + 1..];
  Some(if rest.is_empty() {
    head
  } else {
    Expr::CurriedCall {
      func: Box::new(head),
      args: rest.to_vec(),
    }
  })
}

/// Check if two Expr values are structurally equal
pub fn expr_equal(a: &Expr, b: &Expr) -> bool {
  match (a, b) {
    (Expr::Integer(x), Expr::Integer(y)) => x == y,
    (Expr::Real(x), Expr::Real(y)) => x == y,
    (Expr::String(x), Expr::String(y)) => x == y,
    (Expr::Identifier(x), Expr::Identifier(y)) => x == y,
    (Expr::Slot(x), Expr::Slot(y)) => x == y,
    (Expr::SlotSequence(x), Expr::SlotSequence(y)) => x == y,
    (Expr::Constant(x), Expr::Constant(y)) => x == y,
    // Clones of one shared list are equal without looking inside (a plot
    // body holding an InterpolatingFunction's data is compared per sample).
    (Expr::List(xs), Expr::List(ys)) => {
      xs.same_shared(ys)
        || (xs.len() == ys.len()
          && xs.iter().zip(ys.iter()).all(|(x, y)| expr_equal(x, y)))
    }
    (
      Expr::FunctionCall { name: n1, args: a1 },
      Expr::FunctionCall { name: n2, args: a2 },
    ) => {
      n1 == n2
        && (a1.same_shared(a2)
          || (a1.len() == a2.len()
            && a1.iter().zip(a2.iter()).all(|(x, y)| expr_equal(x, y))))
    }
    // The operator nodes of a held or unevaluated expression compare
    // structurally too, so that two rule guards (`FreeQ[…] && LtQ[m, -1]`)
    // are told apart at the first differing node rather than by rendering
    // both to text.
    (
      Expr::BinaryOp {
        op: o1,
        left: l1,
        right: r1,
      },
      Expr::BinaryOp {
        op: o2,
        left: l2,
        right: r2,
      },
    ) => o1 == o2 && expr_equal(l1, l2) && expr_equal(r1, r2),
    (
      Expr::UnaryOp {
        op: o1,
        operand: x1,
      },
      Expr::UnaryOp {
        op: o2,
        operand: x2,
      },
    ) => o1 == o2 && expr_equal(x1, x2),
    (
      Expr::Comparison {
        operands: x1,
        operators: p1,
      },
      Expr::Comparison {
        operands: x2,
        operators: p2,
      },
    ) => {
      p1 == p2
        && x1.len() == x2.len()
        && x1.iter().zip(x2.iter()).all(|(x, y)| expr_equal(x, y))
    }
    (
      Expr::CurriedCall { func: f1, args: a1 },
      Expr::CurriedCall { func: f2, args: a2 },
    ) => {
      expr_equal(f1, f2)
        && a1.len() == a2.len()
        && a1.iter().zip(a2.iter()).all(|(x, y)| expr_equal(x, y))
    }
    // Functions, rules and the other operator nodes compare structurally
    // as well: rendering a pure function whose body holds a whole system of
    // equations (a `ParametricFunction` looked up in a cache per call) to
    // text cost far more than walking it.
    (
      Expr::Rule {
        pattern: p1,
        replacement: r1,
      },
      Expr::Rule {
        pattern: p2,
        replacement: r2,
      },
    )
    | (
      Expr::RuleDelayed {
        pattern: p1,
        replacement: r1,
      },
      Expr::RuleDelayed {
        pattern: p2,
        replacement: r2,
      },
    )
    | (
      Expr::ReplaceAll {
        expr: p1,
        rules: r1,
      },
      Expr::ReplaceAll {
        expr: p2,
        rules: r2,
      },
    )
    | (
      Expr::ReplaceRepeated {
        expr: p1,
        rules: r1,
      },
      Expr::ReplaceRepeated {
        expr: p2,
        rules: r2,
      },
    )
    | (Expr::Map { func: p1, list: r1 }, Expr::Map { func: p2, list: r2 })
    | (
      Expr::Apply { func: p1, list: r1 },
      Expr::Apply { func: p2, list: r2 },
    )
    | (
      Expr::MapApply { func: p1, list: r1 },
      Expr::MapApply { func: p2, list: r2 },
    )
    | (
      Expr::PrefixApply { func: p1, arg: r1 },
      Expr::PrefixApply { func: p2, arg: r2 },
    )
    | (
      Expr::Part {
        expr: p1,
        index: r1,
      },
      Expr::Part {
        expr: p2,
        index: r2,
      },
    ) => expr_equal(p1, p2) && expr_equal(r1, r2),
    (Expr::Function { body: b1 }, Expr::Function { body: b2 }) => {
      expr_equal(b1, b2)
    }
    (
      Expr::NamedFunction {
        params: p1,
        body: b1,
        bracketed: k1,
      },
      Expr::NamedFunction {
        params: p2,
        body: b2,
        bracketed: k2,
      },
    ) => p1 == p2 && k1 == k2 && expr_equal(b1, b2),
    (Expr::CompoundExpr(x1), Expr::CompoundExpr(x2)) => {
      x1.len() == x2.len()
        && x1.iter().zip(x2.iter()).all(|(x, y)| expr_equal(x, y))
    }
    (
      Expr::Pattern {
        name: n1,
        head: h1,
        blank_type: b1,
      },
      Expr::Pattern {
        name: n2,
        head: h2,
        blank_type: b2,
      },
    ) => n1 == n2 && h1 == h2 && b1 == b2,
    // Images have no useful textual form (`expr_to_string` reports the
    // `-Image-` display placeholder for every one of them), so the
    // catch-all below would treat any two images as equal regardless of
    // their pixel data. Compare the actual raster content instead.
    (
      Expr::Image {
        width: w1,
        height: h1,
        channels: c1,
        data: d1,
        image_type: t1,
        color_space: s1,
        display_size: _,
      },
      Expr::Image {
        width: w2,
        height: h2,
        channels: c2,
        data: d2,
        image_type: t2,
        color_space: s2,
        display_size: _,
      },
    ) => {
      w1 == w2
        && h1 == h2
        && c1 == c2
        && t1 == t2
        && s1 == s2
        && (std::sync::Arc::ptr_eq(d1, d2) || d1 == d2)
    }
    // Likewise every rendered graphic displays as `-Graphics-`; two
    // pictures are the same only when their renderings are.
    (
      Expr::Graphics {
        svg: s1,
        is_3d: d1,
        head: h1,
        ..
      },
      Expr::Graphics {
        svg: s2,
        is_3d: d2,
        head: h2,
        ..
      },
    ) => d1 == d2 && h1 == h2 && s1 == s2,
    // Two shapes whose heads plainly differ are unequal without rendering
    // them (a SubValue body compared against its call would otherwise
    // format every argument, a whole data list included, per call).
    _ if matches!(
      (cheap_head(a), cheap_head(b)),
      (Some(x), Some(y)) if x != y
    ) =>
    {
      false
    }
    // An atom never prints like a list, a curried call or an association
    // (a plot comparing `InterpolatingFunction[…][t]` with 0 would render
    // the function's whole table per sample).
    _ if (is_atom(a) && is_bracketed_compound(b))
      || (is_atom(b) && is_bracketed_compound(a)) =>
    {
      false
    }
    // A list in either representation is compared element by element (a
    // plot body's `{InterpolatingFunction[…], …}` against its evaluated
    // copy rendered every table per sample).
    (Expr::List(xs), Expr::FunctionCall { name, args })
    | (Expr::FunctionCall { name, args }, Expr::List(xs))
      if name == "List" =>
    {
      xs.len() == args.len()
        && xs.iter().zip(args.iter()).all(|(x, y)| expr_equal(x, y))
    }
    // A number never prints like a symbol, a string or a number of the
    // other kind (`1` against `1.`), and a symbol or a string never prints
    // like a compound expression.
    _ if (is_number(a) && is_name(b))
      || (is_number(b) && is_name(a))
      || (is_exact_number(a) && is_inexact_number(b))
      || (is_exact_number(b) && is_inexact_number(a))
      || (is_name(a) && is_structured(b))
      || (is_name(b) && is_structured(a)) =>
    {
      false
    }
    // A number against an expression that cannot print as one (it holds a
    // symbol or a call that is no arithmetic): `1` against
    // `-InterpolatingFunction[…][t]` rendered the whole table per sample.
    _ if (is_number(a) && !may_print_as_number(b))
      || (is_number(b) && !may_print_as_number(a)) =>
    {
      false
    }
    _ => {
      expr_to_string(a) == expr_to_string(b)
        && crate::syntax::same_imaginary_units(a, b)
    }
  }
}

/// Whether `e` may stand for a number atom: a number, or an operator node
/// on numbers alone, the form a parsed `-5` can take. A call such as a held
/// `Times[-1, 5]` is no number, as in wolframscript.
fn may_print_as_number(e: &Expr) -> bool {
  match e {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => true,
    Expr::BinaryOp { left, right, .. } => {
      may_print_as_number(left) && may_print_as_number(right)
    }
    Expr::UnaryOp { operand, .. } => may_print_as_number(operand),
    _ => false,
  }
}

fn is_exact_number(e: &Expr) -> bool {
  matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
}

fn is_inexact_number(e: &Expr) -> bool {
  matches!(e, Expr::Real(_) | Expr::BigFloat(..))
}

/// A machine or arbitrary-precision number atom.
pub(crate) fn is_number(e: &Expr) -> bool {
  is_exact_number(e) || is_inexact_number(e)
}

/// An expression that prints with brackets, operators or braces.
fn is_structured(e: &Expr) -> bool {
  matches!(
    e,
    Expr::FunctionCall { .. }
      | Expr::BinaryOp { .. }
      | Expr::UnaryOp { .. }
      | Expr::Comparison { .. }
      | Expr::CurriedCall { .. }
      | Expr::List(_)
      | Expr::Rule { .. }
      | Expr::RuleDelayed { .. }
      | Expr::Association(_)
  )
}

/// A symbol or string atom.
fn is_name(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(_) | Expr::Constant(_) | Expr::String(_))
}

fn is_atom(e: &Expr) -> bool {
  matches!(
    e,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
      | Expr::Identifier(_)
      | Expr::Constant(_)
  )
}

fn is_bracketed_compound(e: &Expr) -> bool {
  matches!(
    e,
    Expr::List(_) | Expr::CurriedCall { .. } | Expr::Association(_)
  )
}

/// The head of `e` when it is cheap to tell and is the same however `e` is
/// represented: a call's name, a single comparison's operator, `List`, a
/// rule, or a compound head (`f[a][b]`, written here as the empty name).
fn cheap_head(e: &Expr) -> Option<&str> {
  match e {
    Expr::FunctionCall { name, .. } => Some(name),
    Expr::List(_) => Some("List"),
    Expr::Rule { .. } => Some("Rule"),
    Expr::RuleDelayed { .. } => Some("RuleDelayed"),
    Expr::Comparison { operators, .. } if operators.len() == 1 => {
      Some(operators[0].head_name())
    }
    // An operator node prints like the call it stands for. A power of a
    // number is left out: `2^-1` prints like `Rational[1, 2]`.
    Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Power,
      left,
      ..
    } if !matches!(
      left.as_ref(),
      Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_)
    ) && !matches!(left.as_ref(), Expr::FunctionCall { name, .. } if name == "Rational") =>
    {
      Some("Power")
    }
    Expr::BinaryOp {
      op:
        crate::syntax::BinaryOperator::Plus | crate::syntax::BinaryOperator::Minus,
      ..
    } => Some("Plus"),
    // `CurriedCall` with a symbol head prints like the plain call.
    Expr::CurriedCall { func, .. } => match func.as_ref() {
      Expr::Identifier(name) => Some(name),
      Expr::Constant(_) => None,
      _ => Some(""),
    },
    _ => None,
  }
}

/// Sequence pattern info: name, head constraint, min/max count, optional test function.
struct SeqInfo {
  name: String,
  head: Option<String>,
  min_count: usize,
  max_count: Option<usize>, // None means unlimited
  test: Option<Box<Expr>>,
  /// For Repeated/RepeatedNull: the element pattern to match against each arg.
  element_pattern: Option<Box<Expr>>,
  /// Condition test to evaluate after the sequence is matched (for x__ /; cond patterns).
  condition: Option<Box<Expr>>,
  /// `Longest[…]` tries the longest split first; the default (and
  /// `Shortest[…]`) tries the shortest.
  greedy: bool,
}

/// Recognize `OptionsPattern[]` / `OptionsPattern[{a -> v1, …}]` and return
/// the optional default-rule list. Returns `None` when the pattern isn't an
/// OptionsPattern.
fn match_options_pattern(pat: &Expr) -> Option<Vec<Expr>> {
  if let Expr::FunctionCall { name, args } = pat
    && name == "OptionsPattern"
  {
    if args.is_empty() {
      return Some(vec![]);
    }
    let inner = &args[0];
    return Some(match inner {
      Expr::List(items) => items.to_vec(),
      Expr::Rule { .. } | Expr::RuleDelayed { .. } => vec![inner.clone()],
      _ => vec![],
    });
  }
  None
}

/// Merge `OptionsPattern[{defaults}]` defaults with explicit rules (the
/// explicit rules win on collisions). Among the explicit rules the first one
/// for a name wins, as `OptionValue` takes the first matching option:
/// `f[a -> 1, a -> 2]` sees `a` as 1. Returns the merged list as a plain
/// `Vec<Expr>` of `Rule[…]` / `RuleDelayed[…]` nodes.
fn merge_option_rules(defaults: &[Expr], explicit: &[Expr]) -> Vec<Expr> {
  fn rule_key(rule: &Expr) -> Option<String> {
    match rule {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        match pattern.as_ref() {
          Expr::Identifier(s) => Some(s.clone()),
          Expr::String(s) => Some(s.clone()),
          _ => None,
        }
      }
      _ => None,
    }
  }
  let mut result: Vec<Expr> = Vec::new();
  let mut explicit_keys: Vec<String> = Vec::new();
  let tagged = defaults
    .iter()
    .map(|r| (r, false))
    .chain(explicit.iter().map(|r| (r, true)));
  for (rule, is_explicit) in tagged {
    let key = rule_key(rule);
    if let Some(k) = key {
      if explicit_keys.contains(&k) {
        continue;
      }
      if is_explicit {
        explicit_keys.push(k.clone());
      }
      if let Some(slot) = result
        .iter_mut()
        .find(|r| rule_key(r).as_deref() == Some(&k))
      {
        *slot = rule.clone();
        continue;
      }
    }
    result.push(rule.clone());
  }
  result
}

/// Whether `pattern` is a `Repeated`, `RepeatedNull` or `PatternSequence`
/// (possibly named, or under `Longest`/`Shortest`) — the sequence patterns
/// that can stand in for a single expression outside a call.
fn is_standalone_sequence_pattern(pattern: &Expr) -> bool {
  match pattern {
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Repeated" | "RepeatedNull" => !args.is_empty() && args.len() <= 2,
      "PatternSequence" => true,
      "Pattern" if args.len() == 2 => is_standalone_sequence_pattern(&args[1]),
      "Longest" | "Shortest" if args.len() == 1 => {
        is_standalone_sequence_pattern(&args[0])
      }
      _ => false,
    },
    _ => false,
  }
}

/// The elements a standalone sequence pattern stands for inside a list:
/// a `PatternSequence[p1, p2, …]` spreads into its members (so that
/// `{1}` against `{_, _}` fails outright instead of re-entering the
/// standalone rule for ever), anything else is the one element it is.
fn sequence_pattern_elements(pattern: &Expr) -> Vec<Expr> {
  match pattern {
    Expr::FunctionCall { name, args } if name == "PatternSequence" => {
      args.iter().flat_map(sequence_pattern_elements).collect()
    }
    other => vec![other.clone()],
  }
}

/// Check if a pattern is a sequence pattern (BlankSequence or BlankNullSequence).
fn get_sequence_info(pattern: &Expr) -> Option<SeqInfo> {
  match pattern {
    // Longest[p] / Shortest[p] only choose which split to try first.
    Expr::FunctionCall { name, args }
      if (name == "Longest" || name == "Shortest") && args.len() == 1 =>
    {
      let mut inner = get_sequence_info(&args[0])?;
      inner.greedy = name == "Longest";
      Some(inner)
    }
    Expr::Pattern {
      name,
      head,
      blank_type,
    } if *blank_type >= 2 => {
      let min = usize::from(*blank_type == 2);
      Some(SeqInfo {
        name: name.clone(),
        head: head.clone(),
        min_count: min,
        max_count: None,
        test: None,
        element_pattern: None,
        condition: None,
        greedy: false,
      })
    }
    // Condition wrapping a sequence pattern: x__Integer /; test
    Expr::FunctionCall {
      name: cond_name,
      args: cond_args,
    } if cond_name == "Condition" && cond_args.len() == 2 => {
      // Recurse on the inner pattern and attach the condition
      let mut seq = get_sequence_info(&cond_args[0])?;
      seq.condition = Some(Box::new(cond_args[1].clone()));
      Some(seq)
    }
    // PatternTest with BlankSequence: x__?IntegerQ or __?IntegerQ
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } if *blank_type >= 2 => {
      let min = usize::from(*blank_type == 2);
      Some(SeqInfo {
        name: name.clone(),
        head: head.clone(),
        min_count: min,
        max_count: None,
        test: Some(test.clone()),
        element_pattern: None,
        condition: None,
        greedy: false,
      })
    }
    // BlankSequence[] or BlankSequence[h] as FunctionCall
    Expr::FunctionCall { name, args }
      if name == "BlankSequence" || name == "BlankNullSequence" =>
    {
      let head = if args.len() == 1 {
        if let Expr::Identifier(h) = &args[0] {
          Some(h.clone())
        } else {
          None
        }
      } else {
        None
      };
      let min = usize::from(name == "BlankSequence");
      Some(SeqInfo {
        name: String::new(),
        head,
        min_count: min,
        max_count: None,
        test: None,
        element_pattern: None,
        condition: None,
        greedy: false,
      })
    }
    // Pattern[name, Repeated[...]] / Pattern[name, RepeatedNull[...]]:
    // wrap the inner sequence info with the binding name so the matched
    // run gets captured under `name` as a Sequence (matches Wolfram).
    Expr::FunctionCall {
      name: pat_name,
      args: pat_args,
    } if pat_name == "Pattern"
      && pat_args.len() == 2
      && matches!(&pat_args[0], Expr::Identifier(_)) =>
    {
      let bind_name = match &pat_args[0] {
        Expr::Identifier(n) => n.clone(),
        _ => unreachable!(),
      };
      let mut inner = get_sequence_info(&pat_args[1])?;
      inner.name = bind_name;
      Some(inner)
    }
    // Repeated[pat] or Repeated[pat, {min, max}] — matches 1+ elements each matching pat
    // RepeatedNull[pat] or RepeatedNull[pat, {min, max}] — matches 0+ elements
    Expr::FunctionCall { name, args }
      if (name == "Repeated" || name == "RepeatedNull")
        && !args.is_empty()
        && args.len() <= 2 =>
    {
      // An invalid count never matches.
      let (min, max) =
        repeated_bounds(name, args.get(1)).unwrap_or((usize::MAX, None));

      Some(SeqInfo {
        name: String::new(),
        head: None,
        min_count: min,
        max_count: max,
        test: None,
        element_pattern: Some(Box::new(args[0].clone())),
        condition: None,
        greedy: false,
      })
    }
    _ => None,
  }
}

/// The least and the greatest number of repetitions of `Repeated[p, spec]`
/// and `RepeatedNull[p, spec]`: `n` stands for at most n, `{n}` for exactly
/// n and `{m, n}` for m up to n. The error is the message for an invalid
/// specification, up to the call it names.
pub(crate) fn repeated_bounds(
  name: &str,
  spec: Option<&Expr>,
) -> Result<(usize, Option<usize>), &'static str> {
  const RANGE: &str = "::range: Range specification in integers (max or \
                       {min, max}) expected at position 2 in ";
  let least = usize::from(name == "Repeated");
  let count = |e: &Expr| match e {
    Expr::Integer(n) if *n >= 0 => usize::try_from(*n).map_err(|_| RANGE),
    _ => Err(RANGE),
  };
  let upper = |e: &Expr| match e {
    Expr::Identifier(s) if s == "Infinity" => Ok(None),
    other => count(other).map(Some),
  };
  let (min, max) = match spec {
    None => return Ok((least, None)),
    Some(Expr::List(items)) => match &items[..] {
      [n] => (count(n)?, Some(count(n)?)),
      [m, n] => (count(m)?, upper(n)?),
      _ => return Err(RANGE),
    },
    Some(n) => (least, upper(n)?),
  };
  if max.is_some_and(|max| max < min) {
    return Err("::order: Range out of order in ");
  }
  Ok((min, max))
}

/// Reports the first `Repeated` in `pattern` with an invalid count.
pub(crate) fn report_invalid_repetition(pattern: &Expr) -> bool {
  if let Expr::FunctionCall { name, args } = pattern
    && matches!(
      name.as_str(),
      "Blank" | "BlankSequence" | "BlankNullSequence"
    )
    && args.len() > 1
  {
    crate::emit_message(&format!(
      "{name}::argt: {name} called with {} arguments; 0 or 1 arguments are \
       expected.",
      args.len()
    ));
    return true;
  }
  if let Expr::FunctionCall { name, args } = pattern
    && name == "Pattern"
    && args.len() == 2
    && matches!(
      args[0],
      Expr::Integer(_)
        | Expr::Real(_)
        | Expr::String(_)
        | Expr::BinaryOp { .. }
        | Expr::FunctionCall { .. }
    )
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Pattern::patvar: First element in pattern ",
      pattern,
      " is not a valid pattern name.",
    ));
    return true;
  }
  if let Expr::FunctionCall { name, args } = pattern
    && (name == "Repeated" || name == "RepeatedNull")
    && args.len() == 2
    && let Err(text) = repeated_bounds(name, args.get(1))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}{text}"),
      pattern,
      ".",
    ));
    return true;
  }
  crate::syntax::expr_children(pattern)
    .into_iter()
    .any(report_invalid_repetition)
}

/// Apply a PatternTest function to an expression, returning true if it passes.
fn apply_pattern_test(test: &Expr, elem: &Expr) -> bool {
  let test_result = match test {
    Expr::Identifier(func_name) => {
      let call = Expr::FunctionCall {
        name: func_name.clone(),
        args: vec![elem.clone()].into(),
      };
      evaluate_expr_to_expr(&call).ok()
    }
    Expr::Function { body } => {
      let substituted =
        crate::syntax::substitute_slots(body, std::slice::from_ref(elem));
      evaluate_expr_to_expr(&substituted).ok()
    }
    _ => {
      let call_str =
        format!("({})[{}]", expr_to_string(test), expr_to_string(elem));
      interpret(&call_str).ok().map(|r| {
        if r == "True" {
          bool_expr(true)
        } else {
          bool_expr(false)
        }
      })
    }
  };
  matches!(test_result, Some(Expr::Identifier(ref s)) if s == "True")
}

/// Compute the minimum number of expression args required by a slice of patterns.
fn min_args_for_patterns(pats: &[Expr]) -> usize {
  pats
    .iter()
    .map(|p| {
      if let Some(seq) = get_sequence_info(p) {
        seq.min_count
      } else {
        1 // Non-sequence patterns always need exactly 1 arg
      }
    })
    .sum()
}

/// Split an expression into head and arguments the way `FullForm` sees it,
/// so a literal head comparison also works for operator forms (`x^2` is
/// `Power[x, 2]`) and for Woxi's dedicated pattern variants (`x_` is
/// `Pattern[x, Blank[]]`). Returns `None` for atoms, which have no parts.
fn full_form_head_args(expr: &Expr) -> Option<(Expr, Vec<Expr>)> {
  match expr {
    Expr::FunctionCall { name, args } => {
      Some((Expr::Identifier(name.clone()), args.to_vec()))
    }
    Expr::List(items) => Some((id_expr("List"), items.to_vec())),
    // `h[a][b]`: the head is the compound `h[a]`.
    Expr::CurriedCall { func, args } => Some(((**func).clone(), args.clone())),
    // Patterns and everything else go through the canonical decomposition,
    // which knows that `x_` is `Pattern[x, Blank[]]` and `_` is `Blank[]`.
    Expr::Pattern { .. }
    | Expr::PatternTest { .. }
    | Expr::PatternOptional { .. } => {
      match crate::functions::expr_form::decompose_expr(expr) {
        crate::functions::expr_form::ExprForm::Composite { head, children } => {
          Some((Expr::Identifier(head), children))
        }
        crate::functions::expr_form::ExprForm::Atom(_) => None,
      }
    }
    _ => crate::functions::expr_to_head_args(expr)
      .map(|(h, a)| (Expr::Identifier(h), a)),
  }
}

/// `name : OptionsPattern[…]` as `(name, OptionsPattern[…])`.
fn named_options_pattern(pat: &Expr) -> Option<(&str, &Expr)> {
  if let Expr::FunctionCall { name, args } = pat
    && name == "Pattern"
    && args.len() == 2
    && let Expr::Identifier(var) = &args[0]
    && match_options_pattern(&args[1]).is_some()
  {
    Some((var.as_str(), &args[1]))
  } else {
    None
  }
}

/// Match a slice of expression args against a slice of pattern args,
/// handling BlankSequence (__) and BlankNullSequence (___) patterns
/// that can consume variable numbers of arguments.
/// Does this pattern consume a variable (or, for a named `PatternSequence`,
/// a fixed but not-one) number of arguments, so that the argument list has to
/// be matched by [`match_args_with_sequences`] rather than element by element?
fn acts_as_sequence(pattern: &Expr) -> bool {
  if get_sequence_info(pattern).is_some()
    || match_options_pattern(pattern).is_some()
    || named_options_pattern(pattern).is_some()
  {
    return true;
  }
  // OrderlessPatternSequence consumes a whole block of arguments, so the
  // argument list has to go through the sequence matcher.
  if matches!(pattern, Expr::FunctionCall { name, .. }
    if name == "OrderlessPatternSequence")
  {
    return true;
  }
  matches!(pattern, Expr::FunctionCall { name, args }
    if (name == "Pattern" || name == "PatternTest")
      && args.len() == 2
      && matches!(&args[usize::from(name == "Pattern")],
        Expr::FunctionCall { name: inner, .. } if inner == "PatternSequence"))
}

fn canonically_sorted(items: &[Expr]) -> Vec<Expr> {
  let mut sorted = items.to_vec();
  sorted.sort_by(|a, b| {
    crate::functions::list_helpers_ast::sorting::compare_exprs(b, a).cmp(&0)
  });
  sorted
}

/// `OrderlessPatternSequence[pats…]`, some of them sequences, followed by
/// `rest_pats`: the shortest block that the patterns match in some order.
fn match_orderless_block(
  expr_args: &[Expr],
  pats: &[Expr],
  rest_pats: &[Expr],
  prior: Option<&PriorBindings<'_>>,
) -> Option<Vec<(String, Expr)>> {
  for length in 0..=expr_args.len().min(7) {
    let block = canonically_sorted(&expr_args[..length]);
    for perm in index_permutations(length) {
      let ordered: Vec<Expr> = perm.iter().map(|i| block[*i].clone()).collect();
      let Some(mut bindings) = match_args_with_prior(&ordered, pats, prior)
      else {
        continue;
      };
      let next = PriorBindings {
        bindings: &bindings,
        parent: prior,
      };
      if let Some(rest) =
        match_args_with_prior(&expr_args[length..], rest_pats, Some(&next))
        && merge_bindings(&mut bindings, rest)
      {
        return Some(bindings);
      }
    }
  }
  None
}

/// All permutations of `0..n`, the identity first, in lexicographic order.
fn index_permutations(n: usize) -> Vec<Vec<usize>> {
  let mut current: Vec<usize> = (0..n).collect();
  let mut out = vec![current.clone()];
  loop {
    // Next lexicographic permutation.
    let Some(i) = (0..current.len().saturating_sub(1))
      .rev()
      .find(|&i| current[i] < current[i + 1])
    else {
      return out;
    };
    let j = (i + 1..current.len())
      .rev()
      .find(|&j| current[j] > current[i])
      .unwrap();
    current.swap(i, j);
    current[i + 1..].reverse();
    out.push(current.clone());
  }
}

/// Head, `PatternTest` and `Repeated`-element checks for one candidate split of
/// a sequence pattern, plus the binding for the pattern's own name. `None` when
/// this window of arguments cannot be what the pattern matches.
fn match_sequence_window(
  seq: &SeqInfo,
  window: &[Expr],
) -> Option<Vec<(String, Expr)>> {
  if let Some(ref h) = seq.head
    && !window.iter().all(|a| get_expr_head(a) == *h)
  {
    return None;
  }
  if let Some(ref test) = seq.test
    && !window.iter().all(|a| apply_pattern_test(test, a))
  {
    return None;
  }
  let mut bindings: Vec<(String, Expr)> = vec![];
  if let Some(ref elem_pat) = seq.element_pattern {
    for arg in window {
      let b = match_pattern(arg, elem_pat)?;
      if !merge_bindings(&mut bindings, b) {
        return None;
      }
    }
  }
  if !seq.name.is_empty() {
    let bound = match window.len() {
      0 => call0("Sequence"),
      1 => window[0].clone(),
      _ => unevaluated("Sequence", window),
    };
    bindings.insert(0, (seq.name.clone(), bound));
  }
  Some(bindings)
}

/// Index of the first `Longest[…]` / `Shortest[…]` sequence pattern that an
/// earlier sequence pattern would otherwise outrank.
///
/// Wolfram reads the wrapper as a preference on the *whole* match, not just on
/// the split tried first at that one position: `{a___, Longest[x__Integer],
/// b___}` picks the longest run of integers anywhere in the list, rather than
/// the longest run that happens to start where a left-to-right `a___` stopped.
/// So when such a pattern sits behind another sequence pattern it has to drive
/// the search instead of being driven by its neighbors.
fn ordering_sequence_index(pat_args: &[Expr]) -> Option<usize> {
  let idx = pat_args.iter().position(|p| {
    matches!(p, Expr::FunctionCall { name, args }
      if (name == "Longest" || name == "Shortest") && args.len() == 1)
      && get_sequence_info(p).is_some()
  })?;
  // With only fixed-width patterns in front of it the ordinary left-to-right
  // walk already arrives with a single possible split, so nothing outranks it.
  pat_args[..idx]
    .iter()
    .any(|p| get_sequence_info(p).is_some())
    .then_some(idx)
}

/// Match `pat_args` with the sequence pattern at `idx` choosing first: its
/// length is the primary key (longest or shortest, per its wrapper) and its
/// starting offset the secondary one, with the patterns on either side matched
/// against whatever each candidate window leaves them.
fn match_args_driven_by_sequence(
  expr_args: &[Expr],
  pat_args: &[Expr],
  idx: usize,
  prior: Option<&PriorBindings>,
) -> Option<Vec<(String, Expr)>> {
  let seq = get_sequence_info(&pat_args[idx])?;
  let (pre, post) = (&pat_args[..idx], &pat_args[idx + 1..]);
  let pre_min = min_args_for_patterns(pre);
  let post_min = min_args_for_patterns(post);
  let budget = expr_args.len().checked_sub(pre_min + post_min)?;
  let max_count = seq.max_count.unwrap_or(budget).min(budget);
  if max_count < seq.min_count {
    return None;
  }

  let counts: Box<dyn Iterator<Item = usize>> = if seq.greedy {
    Box::new((seq.min_count..=max_count).rev())
  } else {
    Box::new(seq.min_count..=max_count)
  };
  for count in counts {
    for start in pre_min..=(expr_args.len() - count - post_min) {
      let Some(mut bindings) =
        match_sequence_window(&seq, &expr_args[start..start + count])
      else {
        continue;
      };
      if conflicts_with_prior(prior, &bindings) {
        continue;
      }
      let window_prior = PriorBindings {
        bindings: &bindings,
        parent: prior,
      };
      let Some(pre_bindings) =
        match_args_with_prior(&expr_args[..start], pre, Some(&window_prior))
      else {
        continue;
      };
      if !merge_bindings(&mut bindings, pre_bindings) {
        continue;
      }
      let pre_prior = PriorBindings {
        bindings: &bindings,
        parent: prior,
      };
      let Some(post_bindings) = match_args_with_prior(
        &expr_args[start + count..],
        post,
        Some(&pre_prior),
      ) else {
        continue;
      };
      if !merge_bindings(&mut bindings, post_bindings) {
        continue;
      }
      if let Some(ref cond) = seq.condition {
        // `apply_bindings` evaluates the test; evaluating its result again
        // would repeat the test's messages.
        match apply_bindings(cond, &bindings) {
          Ok(Expr::Identifier(ref s)) if s == "True" => {}
          _ => continue,
        }
      }
      if lhs_condition_definitely_fails(&bindings) {
        continue;
      }
      return Some(bindings);
    }
  }
  None
}

fn match_args_with_sequences(
  expr_args: &[Expr],
  pat_args: &[Expr],
) -> Option<Vec<(String, Expr)>> {
  match_args_with_prior(expr_args, pat_args, None)
}

/// The bindings the patterns to the left of the current position already
/// made, as a chain of borrowed frames (one per recursion step) so that
/// passing them down costs no copying.
struct PriorBindings<'a> {
  bindings: &'a [(String, Expr)],
  parent: Option<&'a PriorBindings<'a>>,
}

/// Whether `bindings` gives a pattern variable a different value than the
/// patterns to its left already gave it (`z` in `{z_, w___, z_, u___}`).
fn conflicts_with_prior(
  prior: Option<&PriorBindings>,
  bindings: &[(String, Expr)],
) -> bool {
  let mut frame = prior;
  while let Some(f) = frame {
    for (name, value) in bindings {
      if name.is_empty() || name == "__OptionsPattern__" {
        continue;
      }
      if let Some((_, old)) = f.bindings.iter().find(|(n, _)| n == name)
        && !expr_equal(old, value)
      {
        return true;
      }
    }
    frame = f.parent;
  }
  false
}

/// `match_args_with_sequences` for the arguments right of a position whose
/// patterns already bound `prior`. A candidate split that contradicts those
/// bindings is rejected here, so the matcher backtracks to the next split
/// instead of returning one the caller can only throw away.
fn match_args_with_prior(
  expr_args: &[Expr],
  pat_args: &[Expr],
  prior: Option<&PriorBindings>,
) -> Option<Vec<(String, Expr)>> {
  // Base case: no more patterns
  if pat_args.is_empty() {
    return if expr_args.is_empty() {
      Some(vec![])
    } else {
      None
    };
  }

  if let Some(idx) = ordering_sequence_index(pat_args) {
    return match_args_driven_by_sequence(expr_args, pat_args, idx, prior);
  }

  let pat = &pat_args[0];
  let rest_pats = &pat_args[1..];

  // OrderlessPatternSequence[p1, …, pk] consumes the next k arguments in any
  // order: wolframscript matches `{OrderlessPatternSequence[2, 1], _}`
  // against {1, 2, 3} but not `{OrderlessPatternSequence[3, 1], _}`, so the
  // arguments it takes are the contiguous block at this position.
  if let Expr::FunctionCall {
    name,
    args: ordered_pats,
  } = pat
    && name == "OrderlessPatternSequence"
  {
    let k = ordered_pats.len();
    // With sequences among them, the patterns take a block of any length.
    if ordered_pats.iter().any(acts_as_sequence) {
      return match_orderless_block(expr_args, ordered_pats, rest_pats, prior);
    }
    if expr_args.len() < k || k > 8 {
      return None;
    }
    // (In canonical order: `{7, 2}` gives `x_, y_` the values 2 and 7.)
    let block = canonically_sorted(&expr_args[..k]);
    for perm in index_permutations(k) {
      let mut bindings: Vec<(String, Expr)> = Vec::new();
      let mut ok = true;
      for (slot, pat_index) in perm.iter().enumerate() {
        if let Some(b) = match_pattern(&block[*pat_index], &ordered_pats[slot])
        {
          if !merge_bindings(&mut bindings, b) {
            ok = false;
            break;
          }
        } else {
          ok = false;
          break;
        }
      }
      if !ok || conflicts_with_prior(prior, &bindings) {
        continue;
      }
      let next = PriorBindings {
        bindings: &bindings,
        parent: prior,
      };
      if let Some(rest) =
        match_args_with_prior(&expr_args[k..], rest_pats, Some(&next))
        && merge_bindings(&mut bindings, rest)
      {
        return Some(bindings);
      }
    }
    return None;
  }

  // OptionsPattern[defaults?] — consumes the remaining expr args (which
  // must all be Rule/RuleDelayed) and emits a sentinel binding under the
  // reserved key `__OptionsPattern__` so that `apply_bindings` can push
  // the merged option bindings onto OPTION_VALUE_CONTEXT before evaluating
  // the replacement (so `OptionValue[…]` lookups inside resolve).
  let named_options = named_options_pattern(pat);
  if let Some(opt_defaults) =
    match_options_pattern(named_options.map_or(pat, |(_, inner)| inner))
  {
    if !rest_pats.is_empty() {
      return None;
    }
    let mut explicit_rules: Vec<Expr> = Vec::new();
    for arg in expr_args {
      match arg {
        Expr::Rule { .. } | Expr::RuleDelayed { .. } => {
          explicit_rules.push(arg.clone());
        }
        _ => return None,
      }
    }
    let merged = merge_option_rules(&opt_defaults, &explicit_rules);
    let mut bindings =
      vec![("__OptionsPattern__".to_string(), Expr::List(merged.into()))];
    // `o : OptionsPattern[]` also names the options it consumed.
    if let Some((name, _)) = named_options {
      bindings.push((
        name.to_string(),
        Expr::FunctionCall {
          name: "Sequence".to_string(),
          args: explicit_rules.into(),
        },
      ));
    }
    return Some(bindings);
  }

  // `PatternSequence[p1, …, pk] ..` (and `...`) repeats a *group* of k
  // arguments: every consecutive block of k has to match p1, …, pk in turn.
  if let Expr::FunctionCall { name, args } = pat
    && (name == "Repeated" || name == "RepeatedNull")
    && (args.len() == 1 || args.len() == 2)
    && let Expr::FunctionCall {
      name: group_name,
      args: group,
    } = &args[0]
    && group_name == "PatternSequence"
    && !group.is_empty()
  {
    let k = group.len();
    let (min_reps, max_reps) = repeated_bounds(name, args.get(1)).ok()?;
    let mut max_reps = max_reps.unwrap_or(usize::MAX);
    let rest_min = min_args_for_patterns(rest_pats);
    let available = expr_args.len().checked_sub(rest_min)?;
    max_reps = max_reps.min(available / k);
    for reps in min_reps..=max_reps {
      let consumed = reps * k;
      let mut bindings: Vec<(String, Expr)> = vec![];
      let mut matched = true;
      for block in 0..reps {
        for (i, p) in group.iter().enumerate() {
          let step = match_pattern(&expr_args[block * k + i], p);
          if !step.is_some_and(|b| merge_bindings(&mut bindings, b)) {
            matched = false;
            break;
          }
        }
        if !matched {
          break;
        }
      }
      if !matched || conflicts_with_prior(prior, &bindings) {
        continue;
      }
      let next = PriorBindings {
        bindings: &bindings,
        parent: prior,
      };
      if let Some(rest) =
        match_args_with_prior(&expr_args[consumed..], rest_pats, Some(&next))
        && merge_bindings(&mut bindings, rest)
      {
        return Some(bindings);
      }
    }
    return None;
  }

  // `PatternSequence[p1, …, pk]?test` consumes k arguments matching p1, …,
  // pk, and the test has to hold for each of them, as for `__?test`.
  if let Expr::FunctionCall { name, args } = pat
    && name == "PatternTest"
    && args.len() == 2
    && let Expr::FunctionCall {
      name: seq_name,
      args: seq_pats,
    } = &args[0]
    && seq_name == "PatternSequence"
  {
    let k = seq_pats.len();
    if expr_args.len() < k {
      return None;
    }
    let mut bindings: Vec<(String, Expr)> = vec![];
    for (arg, p) in expr_args[..k].iter().zip(seq_pats.iter()) {
      let b = match_pattern(arg, p)?;
      if !merge_bindings(&mut bindings, b) {
        return None;
      }
      let verdict =
        crate::evaluator::evaluate_expr_to_expr(&Expr::CurriedCall {
          func: Box::new(args[1].clone()),
          args: vec![arg.clone()],
        })
        .ok()?;
      if !matches!(verdict, Expr::Identifier(ref t) if t == "True") {
        return None;
      }
    }
    if conflicts_with_prior(prior, &bindings) {
      return None;
    }
    let next = PriorBindings {
      bindings: &bindings,
      parent: prior,
    };
    let rest = match_args_with_prior(&expr_args[k..], rest_pats, Some(&next))?;
    if !merge_bindings(&mut bindings, rest) {
      return None;
    }
    return Some(bindings);
  }

  // `x : PatternSequence[p1, …, pk]` consumes exactly k arguments — matching
  // them one by one — and binds `x` to the Sequence of them. (An unnamed
  // PatternSequence has already been spliced into this list by
  // `canonicalize_pattern`.)
  if let Expr::FunctionCall { name, args } = pat
    && name == "Pattern"
    && args.len() == 2
    && let Expr::Identifier(bind_name) = &args[0]
    && let Expr::FunctionCall {
      name: seq_name,
      args: seq_pats,
    } = &args[1]
    && seq_name == "PatternSequence"
  {
    let k = seq_pats.len();
    if expr_args.len() < k {
      return None;
    }
    let mut bindings: Vec<(String, Expr)> = vec![];
    for (arg, p) in expr_args[..k].iter().zip(seq_pats.iter()) {
      let b = match_pattern(arg, p)?;
      if !merge_bindings(&mut bindings, b) {
        return None;
      }
    }
    let bound = match k {
      1 => expr_args[0].clone(),
      _ => unevaluated("Sequence", &expr_args[..k]),
    };
    if !merge_bindings(&mut bindings, vec![(bind_name.clone(), bound)]) {
      return None;
    }
    if conflicts_with_prior(prior, &bindings) {
      return None;
    }
    let next = PriorBindings {
      bindings: &bindings,
      parent: prior,
    };
    let rest = match_args_with_prior(&expr_args[k..], rest_pats, Some(&next))?;
    if !merge_bindings(&mut bindings, rest) {
      return None;
    }
    return Some(bindings);
  }

  if let Some(seq) = get_sequence_info(pat) {
    // Sequence pattern: try consuming different numbers of args
    let rest_min = min_args_for_patterns(rest_pats);
    let mut max_count = if expr_args.len() >= rest_min {
      expr_args.len() - rest_min
    } else {
      return None;
    };

    // Apply explicit max_count from Repeated[pat, {min, max}]
    if let Some(explicit_max) = seq.max_count
      && explicit_max < max_count
    {
      max_count = explicit_max;
    }

    if max_count < seq.min_count {
      return None;
    }

    let counts: Vec<usize> = if seq.greedy {
      (seq.min_count..=max_count).rev().collect()
    } else {
      (seq.min_count..=max_count).collect()
    };
    for count in counts {
      let Some(mut bindings) = match_sequence_window(&seq, &expr_args[..count])
      else {
        continue;
      };
      if conflicts_with_prior(prior, &bindings) {
        continue;
      }

      // Recursively match the rest
      let next = PriorBindings {
        bindings: &bindings,
        parent: prior,
      };
      let Some(rest_bindings) =
        match_args_with_prior(&expr_args[count..], rest_pats, Some(&next))
      else {
        continue;
      };
      if !merge_bindings(&mut bindings, rest_bindings) {
        continue;
      }
      // Check Condition if present
      if let Some(ref cond) = seq.condition {
        // `apply_bindings` evaluates the test; evaluating its result again
        // would repeat the test's messages.
        match apply_bindings(cond, &bindings) {
          Ok(Expr::Identifier(ref s)) if s == "True" => {}
          _ => continue,
        }
      }
      // Outer LHS Condition (`pat /; cond` or `Condition[pat, test]`):
      // backtrack to the next sequence split when the candidate bindings
      // make the condition definitively False.
      if lhs_condition_definitely_fails(&bindings) {
        continue;
      }
      return Some(bindings);
    }
    None
  } else {
    // Non-sequence pattern: must match exactly one expr arg
    if expr_args.is_empty() {
      return None;
    }
    if let Some(mut bindings) = match_pattern(&expr_args[0], pat)
      && !conflicts_with_prior(prior, &bindings)
      && let Some(rest_bindings) = match_args_with_prior(
        &expr_args[1..],
        rest_pats,
        Some(&PriorBindings {
          bindings: &bindings,
          parent: prior,
        }),
      )
      && merge_bindings(&mut bindings, rest_bindings)
    {
      if lhs_condition_definitely_fails(&bindings) {
        return None;
      }
      return Some(bindings);
    }
    None
  }
}

/// Rewrite the FullForm spellings of named and anonymous blanks —
/// `Pattern[x, Blank[]]`, `Pattern[x, Blank[h]]`, `BlankSequence[…]`,
/// `BlankNullSequence[…]` and a bare `Blank[…]` — into the pattern nodes the
/// `x_`, `x_h`, `x__`, `x___` and `_` shorthands parse to. Definitions
/// replayed from a `SaveDefinitions` cell are written this way, and must
/// replace (not sit beside) the equivalent short-form definition.
pub fn long_form_blanks_to_patterns(expr: &Expr) -> Expr {
  let blank = |e: &Expr| -> Option<(Option<String>, u8)> {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    let blank_type = match name.as_str() {
      "Blank" => 1,
      "BlankSequence" => 2,
      "BlankNullSequence" => 3,
      _ => return None,
    };
    match args.as_slice() {
      [] => Some((None, blank_type)),
      [Expr::Identifier(h)] => Some((Some(h.clone()), blank_type)),
      _ => None,
    }
  };
  if let Some((head, blank_type)) = blank(expr) {
    return Expr::Pattern {
      name: String::new(),
      head,
      blank_type,
    };
  }
  if let Expr::FunctionCall { name, args } = expr
    && name == "Pattern"
    && args.len() == 2
    && let Expr::Identifier(var) = &args[0]
    && let Some((head, blank_type)) = blank(&args[1])
  {
    return Expr::Pattern {
      name: var.clone(),
      head,
      blank_type,
    };
  }
  crate::syntax::map_children(expr, &long_form_blanks_to_patterns)
}

fn contains_long_form_blank(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, .. }
    if matches!(name.as_str(), "Blank" | "BlankSequence" | "BlankNullSequence"))
    || crate::syntax::expr_children(expr)
      .into_iter()
      .any(contains_long_form_blank)
}

/// `long_form_blanks_to_patterns`, skipped (no copy) when there is nothing
/// to rewrite.
pub fn with_short_form_blanks(expr: &Expr) -> std::borrow::Cow<'_, Expr> {
  if contains_long_form_blank(expr) {
    std::borrow::Cow::Owned(long_form_blanks_to_patterns(expr))
  } else {
    std::borrow::Cow::Borrowed(expr)
  }
}

/// Match a pattern against an expression, returning bindings if successful
/// Rewrite a pattern into the matcher's canonical form, once, before matching:
///
/// * `HoldPattern[p]` is transparent to matching, so it is dropped wherever it
///   appears (it only keeps `p` from evaluating when the rule was built);
/// * the explicit `Optional[p, d]` and `Optional[p]` forms become the same
///   `PatternOptional` node the `p : d` and `p.` shorthands parse to;
/// * `PatternSequence[p1, …]` is spliced into the argument (or element) list
///   that contains it, which is exactly what it means.
///
/// `x : PatternSequence[…]`, which binds the whole sequence to a name, keeps
/// its `Pattern[…]` wrapper and is left alone.
fn canonicalize_pattern(pattern: &Expr) -> Expr {
  // Splice PatternSequence[…] elements of an argument list into it.
  fn splice(items: &[Expr]) -> Vec<Expr> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
      match item {
        Expr::FunctionCall { name, args } if name == "PatternSequence" => {
          out.extend(args.iter().cloned());
        }
        other => out.push(other.clone()),
      }
    }
    out
  }

  // Heads whose arguments are not an argument sequence: a PatternSequence
  // inside them is one pattern object, not several (`Repeated[
  // PatternSequence[_, _]]` repeats a *pair*, and splicing it would turn it
  // into `Repeated[_, _]`, a repetition count).
  fn holds_one_pattern(name: &str) -> bool {
    matches!(
      name,
      "Repeated"
        | "RepeatedNull"
        | "Optional"
        | "Pattern"
        | "Condition"
        | "PatternTest"
        | "Longest"
        | "Shortest"
        | "Except"
        | "Verbatim"
        | "Alternatives"
        | "Blank"
        | "BlankSequence"
        | "BlankNullSequence"
    )
  }

  if let Some(symbolic) = rendered_graphics_pattern(pattern) {
    return canonicalize_pattern(&symbolic);
  }
  match pattern {
    // `Verbatim[expr]` matches `expr` literally, so nothing inside it is
    // rewritten: `Verbatim[HoldPattern[f[x_]]]` must still match the
    // `HoldPattern[f[x_]]` a `DownValues` rule holds.
    Expr::FunctionCall { name, .. } if name == "Verbatim" => pattern.clone(),
    Expr::FunctionCall { name, args }
      if name == "HoldPattern" && args.len() == 1 =>
    {
      canonicalize_pattern(&args[0])
    }
    // Optional[p] / Optional[p, default] over a simple blank pattern.
    Expr::FunctionCall { name, args }
      if name == "Optional" && (args.len() == 1 || args.len() == 2) =>
    {
      let default = args.get(1).map(|d| Box::new(canonicalize_pattern(d)));
      match &args[0] {
        Expr::Pattern {
          name: pname,
          head,
          blank_type: 1,
        } => Expr::PatternOptional {
          name: pname.clone(),
          head: head.clone(),
          default,
        },
        // Anything else (a sequence pattern, a compound pattern, …) keeps the
        // Optional wrapper; only its parts are canonicalized.
        _ => Expr::FunctionCall {
          name: name.clone(),
          args: args.iter().map(canonicalize_pattern).collect(),
        },
      }
    }
    // `Rule[a, b]` / `RuleDelayed[a, b]` spelled with their head names are
    // the same expression as `a -> b` / `a :> b`, which is the shape Woxi
    // stores a rule in. Reading them back to it is what lets a pattern
    // written the long way — `FixIntRule[RuleDelayed[lhs_, u_], x_]`, as
    // Rubi writes it — bind against a rule that was written the short way.
    Expr::FunctionCall { name, args } if name == "Rule" && args.len() == 2 => {
      rule_expr(
        canonicalize_pattern(&args[0]),
        canonicalize_pattern(&args[1]),
      )
    }
    Expr::FunctionCall { name, args }
      if name == "RuleDelayed" && args.len() == 2 =>
    {
      rule_delayed_expr(
        canonicalize_pattern(&args[0]),
        canonicalize_pattern(&args[1]),
      )
    }
    // `Pattern[x, body]` keeps its shape: splicing into it would destroy the
    // name/body pair.
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      Expr::FunctionCall {
        name: name.clone(),
        args: vec![args[0].clone(), canonicalize_pattern(&args[1])].into(),
      }
    }
    Expr::FunctionCall { name, args } if holds_one_pattern(name) => {
      Expr::FunctionCall {
        name: name.clone(),
        args: args.iter().map(canonicalize_pattern).collect(),
      }
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: splice(&args.iter().map(canonicalize_pattern).collect::<Vec<_>>())
        .into(),
    },
    Expr::List(items) => Expr::List(
      splice(&items.iter().map(canonicalize_pattern).collect::<Vec<_>>())
        .into(),
    ),
    other => other.clone(),
  }
}

/// The call a pattern like `Graphics3D[g_, opts___]` was written as.
/// `Graphics3D` evaluates its arguments into a rendering, but a rendering
/// whose remembered symbolic form holds patterns is a pattern for that form.
fn rendered_graphics_pattern(pattern: &Expr) -> Option<Expr> {
  if !matches!(pattern, Expr::Graphics { .. }) {
    return None;
  }
  crate::evaluator::part_extraction::graphics_symbolic_form(pattern)
    .filter(contains_pattern)
}

/// Does `pattern` contain anything `canonicalize_pattern` would rewrite?
/// Checked first so the common case avoids rebuilding the whole tree.
fn needs_canonicalization(pattern: &Expr) -> bool {
  match pattern {
    Expr::FunctionCall { name, .. } if name == "Verbatim" => false,
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "HoldPattern" | "Optional" | "PatternSequence"
      ) || (matches!(name.as_str(), "Rule" | "RuleDelayed") && args.len() == 2)
        || args.iter().any(needs_canonicalization)
    }
    Expr::List(items) => items.iter().any(needs_canonicalization),
    // Rules are checked through, so `expr /. HoldPattern[lhs] -> rhs` is
    // canonicalized as well.
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => needs_canonicalization(pattern) || needs_canonicalization(replacement),
    Expr::BinaryOp { left, right, .. } => {
      needs_canonicalization(left) || needs_canonicalization(right)
    }
    Expr::UnaryOp { operand, .. } => needs_canonicalization(operand),
    Expr::Graphics { .. } => rendered_graphics_pattern(pattern).is_some(),
    _ => false,
  }
}

/// `canonicalize_pattern`, skipped when there is nothing to rewrite.
fn canonical_pattern(pattern: &Expr) -> std::borrow::Cow<'_, Expr> {
  if needs_canonicalization(pattern) {
    std::borrow::Cow::Owned(canonicalize_pattern(pattern))
  } else {
    std::borrow::Cow::Borrowed(pattern)
  }
}

/// The head and arguments a pattern with a pattern head (`_[a, b]`) matches
/// against. Every expression has them, not only a `FunctionCall`: `{1, 2}`
/// is `List[1, 2]`, `"a" -> 1` is `Rule["a", 1]` and `a + b` is
/// `Plus[a, b]`, so `_[k_, v_]` matches all three.
fn head_and_args(expr: &Expr) -> Option<(Expr, Vec<Expr>)> {
  match expr {
    Expr::FunctionCall { name, args } => {
      Some((Expr::Identifier(name.clone()), args.to_vec()))
    }
    Expr::CurriedCall { func, args }
      if !matches!(func.as_ref(), Expr::CurriedCall { .. }) =>
    {
      Some(((**func).clone(), args.clone()))
    }
    Expr::List(items) => Some((id_expr("List"), items.to_vec())),
    Expr::Association(pairs) => Some((
      id_expr("Association"),
      pairs
        .iter()
        .map(|(key, value)| rule_expr(key.clone(), value.clone()))
        .collect(),
    )),
    Expr::Rule { .. }
    | Expr::RuleDelayed { .. }
    | Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. } => {
      let (head, args) =
        crate::functions::list_helpers_ast::expr_to_head_args(expr)?;
      Some((Expr::Identifier(head), args))
    }
    _ => None,
  }
}

pub fn match_pattern(
  expr: &Expr,
  pattern: &Expr,
) -> Option<Vec<(String, Expr)>> {
  let pattern = canonical_pattern(pattern);
  stacker::maybe_grow(2 * 1024 * 1024, 4 * 1024 * 1024, || {
    match_pattern_impl(expr, &pattern)
      .or_else(|| match_with_ordered_shared_sequences(expr, &pattern))
  })
}

/// Named `Longest[x___]` / `Shortest[x___]` sequence patterns that occur more
/// than once in `pattern`: `(name, head, min_count, greedy)`.
fn shared_ordered_sequences(
  pattern: &Expr,
) -> Vec<(String, Option<String>, usize, bool)> {
  fn collect(
    pat: &Expr,
    found: &mut Vec<(String, Option<String>, usize, bool, usize)>,
  ) {
    if let Expr::FunctionCall { name, args } = pat
      && (name == "Longest" || name == "Shortest")
      && args.len() == 1
      && let Expr::Pattern {
        name: var,
        head,
        blank_type,
      } = &args[0]
      && *blank_type >= 2
      && !var.is_empty()
    {
      match found.iter_mut().find(|f| f.0 == *var) {
        Some(entry) => entry.4 += 1,
        None => found.push((
          var.clone(),
          head.clone(),
          usize::from(*blank_type == 2),
          name == "Longest",
          1,
        )),
      }
      return;
    }
    for child in crate::syntax::expr_children(pat) {
      collect(child, found);
    }
  }
  let mut found = Vec::new();
  collect(pattern, &mut found);
  found
    .into_iter()
    .filter(|f| f.4 > 1)
    .map(|f| (f.0, f.1, f.2, f.3))
    .collect()
}

/// Replace every `Longest[var___]` / `Shortest[var___]` with `var` bound to
/// exactly `len` elements (`var : PatternSequence[_, …]`).
fn fix_sequence_length(
  pattern: &Expr,
  var: &str,
  head: Option<&String>,
  len: usize,
) -> Expr {
  if let Expr::FunctionCall { name, args } = pattern
    && (name == "Longest" || name == "Shortest")
    && args.len() == 1
    && matches!(&args[0], Expr::Pattern { name: n, .. } if n == var)
  {
    let blank = Expr::Pattern {
      name: String::new(),
      head: head.cloned(),
      blank_type: 1,
    };
    return call(
      "Pattern",
      vec![
        Expr::Identifier(var.to_string()),
        call("PatternSequence", vec![blank; len]),
      ],
    );
  }
  crate::syntax::map_children(pattern, &|c| {
    fix_sequence_length(c, var, head, len)
  })
}

/// The most elements any one list or call in `expr` holds — a bound on how
/// long a sequence pattern can usefully be.
fn max_arg_count(expr: &Expr) -> usize {
  let children = crate::syntax::expr_children(expr);
  children
    .iter()
    .map(|c| max_arg_count(c))
    .max()
    .unwrap_or(0)
    .max(children.len())
}

/// A named `Longest[x___]` that appears in several places has to take the
/// same value everywhere, so the longest split of the first occurrence is
/// not necessarily the one that works: `{{Longest[a___], b___},
/// {Longest[a___], c___}}` against `{{x, y}, {x, z}}` needs `a = {x}`. The
/// single-pass matcher only commits to each occurrence's preferred split, so
/// when it fails try each length for the shared sequence in turn (longest
/// first for `Longest`, shortest first for `Shortest`).
fn match_with_ordered_shared_sequences(
  expr: &Expr,
  pattern: &Expr,
) -> Option<Vec<(String, Expr)>> {
  // Most patterns hold no `Longest`/`Shortest` at all, and every failed
  // match lands here: rule them out without collecting anything.
  fn mentions_ordered_sequence(pat: &Expr) -> bool {
    matches!(pat, Expr::FunctionCall { name, .. }
      if name == "Longest" || name == "Shortest")
      || crate::syntax::any_child(pat, mentions_ordered_sequence)
  }
  if !mentions_ordered_sequence(pattern) {
    return None;
  }
  let shared = shared_ordered_sequences(pattern);
  let (var, head, min, greedy) = shared.first()?;
  let max = max_arg_count(expr);
  let lengths: Box<dyn Iterator<Item = usize>> = if *greedy {
    Box::new((*min..=max).rev())
  } else {
    Box::new(*min..=max)
  };
  for len in lengths {
    let fixed = fix_sequence_length(pattern, var, head.as_ref(), len);
    if let Some(found) = match_pattern(expr, &fixed) {
      return Some(found);
    }
  }
  None
}

/// Implements `KeyValuePattern[arg]` matching.
///
/// `arg` is normalized to a list of `key -> value` rules (a single rule or a
/// list of rules). The subject `expr` must be either an `Association` or a list
/// whose every element is a rule; otherwise the match fails. Each required rule
/// `ki -> vi` must find some (key, value) pair in the subject where `ki` matches
/// the key and `vi` matches the value (both as patterns). Matching is
/// order-independent and the subject may contain additional pairs.
fn match_key_value_pattern(
  expr: &Expr,
  arg: &Expr,
) -> Option<Vec<(String, Expr)>> {
  // Normalize the pattern argument into a list of (key_pattern, value_pattern).
  let required: Vec<(Expr, Expr)> = match arg {
    Expr::List(items) => {
      let mut reqs = Vec::with_capacity(items.len());
      for it in items {
        match it {
          Expr::Rule {
            pattern,
            replacement,
          }
          | Expr::RuleDelayed {
            pattern,
            replacement,
          } => reqs.push(((**pattern).clone(), (**replacement).clone())),
          // A non-rule element can never be found among the subject's
          // key/value pairs, so the pattern can never match.
          _ => return None,
        }
      }
      reqs
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => vec![((**pattern).clone(), (**replacement).clone())],
    _ => return None,
  };

  // Collect the subject's (key, value) pairs. The subject must be an
  // Association or a list whose every element is a rule.
  let subject: Vec<(Expr, Expr)> = match expr {
    Expr::Association(pairs) => pairs.clone(),
    Expr::List(items) => {
      let mut pairs = Vec::with_capacity(items.len());
      for it in items {
        match it {
          Expr::Rule {
            pattern,
            replacement,
          }
          | Expr::RuleDelayed {
            pattern,
            replacement,
          } => pairs.push(((**pattern).clone(), (**replacement).clone())),
          _ => return None,
        }
      }
      pairs
    }
    _ => return None,
  };

  // For each required rule, take the first subject pair left whose key and
  // value both match. An earlier choice is never revised.
  let mut used = vec![false; subject.len()];
  let mut bindings: Vec<(String, Expr)> = Vec::new();
  for (key_pat, val_pat) in &required {
    let mut found = false;
    for (i, (k, v)) in subject.iter().enumerate() {
      if !used[i]
        && let Some(kb) = match_pattern(k, key_pat)
        && let Some(vb) = match_pattern(v, val_pat)
      {
        let mut trial = bindings.clone();
        if merge_bindings(&mut trial, kb) && merge_bindings(&mut trial, vb) {
          bindings = trial;
          used[i] = true;
          found = true;
          break;
        }
      }
    }
    if !found {
      return None;
    }
  }
  Some(bindings)
}

/// Match `expr_args` against the longer `pat_args` by letting a subset of the
/// `Optional` slots take their defaults. The arguments fill the slots from the
/// left, so the optionals that fall back on their defaults are the *rightmost*
/// ones: `g[1]` against `g[x_ : 0, y_ : 0]` gives x = 1, y = 0.
fn match_with_omitted_optionals(
  pat_args: &[Expr],
  expr_args: &[Expr],
  pat_name: &str,
) -> Option<Vec<(String, Expr)>> {
  if pat_args.len() <= expr_args.len() {
    return None;
  }
  let missing = pat_args.len() - expr_args.len();
  let opt_positions: Vec<usize> = pat_args
    .iter()
    .enumerate()
    .filter(|(_, p)| is_optional_slot(p))
    .map(|(i, _)| i)
    .rev()
    .collect();
  if opt_positions.len() < missing {
    return None;
  }
  let mut skip_buf: Vec<usize> = Vec::with_capacity(missing);
  try_skip_optional_subsets(
    pat_args,
    expr_args,
    &opt_positions,
    missing,
    0,
    &mut skip_buf,
    pat_name,
  )
}

/// Try every way of choosing `missing` positions from `opt_positions` to
/// skip (take default value for); align the remaining pattern positions to
/// the expression args in order. Returns bindings on first successful match.
#[allow(clippy::too_many_arguments)]
fn try_skip_optional_subsets(
  pat_args: &[Expr],
  expr_args: &[Expr],
  opt_positions: &[usize],
  missing: usize,
  start: usize,
  skip_buf: &mut Vec<usize>,
  pat_name: &str,
) -> Option<Vec<(String, Expr)>> {
  if skip_buf.len() == missing {
    let skip: std::collections::HashSet<usize> =
      skip_buf.iter().copied().collect();
    let mut bindings: Vec<(String, Expr)> = Vec::new();
    let mut expr_iter = expr_args.iter();
    for (i, p) in pat_args.iter().enumerate() {
      if skip.contains(&i) {
        // General `Optional[p, d]` slot: bind every name inside `p` to the
        // default. Without an explicit default the slot cannot fire (there
        // is no `Default[f]` fallback for these richer forms in Wolfram
        // either), so the partial fill fails.
        if let Some((inner, default)) = optional_call_parts(p) {
          let d = default?;
          bindings.extend(bindings_for_omitted_optional(inner, d));
          continue;
        }
        if let Expr::PatternOptional { name, default, .. } = p {
          let def = match default {
            Some(d) => Some(*d.clone()),
            None => {
              crate::evaluator::dispatch::builtin_default_value_at_position(
                pat_name, i,
              )
              .or_else(|| {
                crate::evaluator::dispatch::builtin_default_value(pat_name)
              })
              .or_else(|| lookup_user_default(pat_name, i + 1, pat_args.len()))
            }
          };
          // `x_.` with no inline default and no Default[f] for this
          // position: the optional cannot fire, so the partial-fill attempt
          // fails (matching wolframscript's behavior of leaving f[x_,y_.]
          // unmatched against f[a] when Default[f] is unset).
          let d = def?;
          if !name.is_empty() {
            bindings.push((name.clone(), d));
          }
        }
        continue;
      }
      let e = expr_iter.next()?;
      push_match_context(&bindings);
      let result = match_pattern(e, p);
      pop_match_context();
      if !merge_bindings(&mut bindings, result?) {
        return None;
      }
    }
    return Some(bindings);
  }
  for (k, &pos) in opt_positions.iter().enumerate().skip(start) {
    skip_buf.push(pos);
    if let Some(b) = try_skip_optional_subsets(
      pat_args,
      expr_args,
      opt_positions,
      missing,
      k + 1,
      skip_buf,
      pat_name,
    ) {
      return Some(b);
    }
    skip_buf.pop();
  }
  None
}

/// The `Plus` / `Times` form of a subtraction or division node, or `None`
/// when the expression is already in canonical form.
fn canonical_arithmetic_form(expr: &Expr) -> Option<Expr> {
  if !matches!(
    expr,
    Expr::BinaryOp {
      op: BinaryOperator::Minus | BinaryOperator::Divide,
      ..
    } | Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Minus,
      ..
    }
  ) {
    return None;
  }
  let (head, args) =
    crate::functions::list_helpers_ast::expr_to_head_args(expr)?;
  // `a - b c` is `Plus[a, Times[-1, b, c]]` and `a - 2` is `Plus[a, -2]`:
  // the minus joins the product or the number it stands before.
  let args: Vec<Expr> = args.iter().map(join_minus).collect();
  let joined =
    join_minus(&crate::functions::expr_form::compose_expr(&head, &args));
  Some(joined)
}

/// `Times[-1, e]` with `e` a product or a number as a single product or
/// number; every other expression as it is.
fn join_minus(expr: &Expr) -> Expr {
  let factors = match expr {
    Expr::FunctionCall { name, args } if name == "Times" => args.to_vec(),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => vec![left.as_ref().clone(), right.as_ref().clone()],
    Expr::UnaryOp {
      op: crate::syntax::UnaryOperator::Minus,
      operand,
    } => vec![Expr::Integer(-1), operand.as_ref().clone()],
    _ => return expr.clone(),
  };
  let [Expr::Integer(-1), operand] = factors.as_slice() else {
    return expr.clone();
  };
  match operand {
    Expr::Integer(n) if *n != i128::MIN => Expr::Integer(-n),
    Expr::Real(x) => Expr::Real(-x),
    _ => match crate::functions::list_helpers_ast::expr_to_head_args(operand) {
      Some((head, inner)) if head == "Times" => {
        let mut joined = vec![Expr::Integer(-1)];
        joined.extend(inner);
        crate::helpers::call("Times", joined)
      }
      _ => expr.clone(),
    },
  }
}

fn match_pattern_impl(
  expr: &Expr,
  pattern: &Expr,
) -> Option<Vec<(String, Expr)>> {
  // `a - b` is `Plus[a, Times[-1, b]]`, `a / b` is `Times[a, Power[b, -1]]`
  // and `-a` is `Times[-1, a]` — the operators are notation, not heads of
  // their own (`!a` composes back into the operator node, so it is left
  // to the operator arms below). Evaluation rewrites
  // them, but a held expression keeps the operator node, so without this
  // `MatchQ[Hold[q - x^2], Hold[u_ + v_]]` would be False (and a rule base
  // read out of `DownValues` would stop matching subtractions).
  if let Some(canonical) = canonical_arithmetic_form(expr) {
    return match_pattern_impl(&canonical, pattern);
  }
  if let Some(canonical) = canonical_arithmetic_form(pattern) {
    return match_pattern_impl(expr, &canonical);
  }
  // A pattern spelled as a call (`Power[b_, e_]`, held by Condition or
  // Hold so it never became an operator node) matches an operator node
  // (`a^b`, a held `a + b`) with the same head: compare them as calls.
  if let Expr::FunctionCall { name: pat_name, .. } = pattern
    && let Expr::BinaryOp { op, .. } = expr
  {
    let func_name = binary_op_to_func_name(*op);
    if !func_name.is_empty() && func_name == pat_name {
      let operands: Vec<Expr> =
        if matches!(func_name, "Plus" | "Times" | "And" | "Or") {
          let mut ops = Vec::new();
          collect_flat_binary_operands(expr, *op, &mut ops);
          ops
        } else if let Expr::BinaryOp { left, right, .. } = expr {
          vec![left.as_ref().clone(), right.as_ref().clone()]
        } else {
          unreachable!()
        };
      return match_pattern_impl(&call(func_name, operands), pattern);
    }
  }
  // A rendered graphic stands for its symbolic `Graphics3D[prims, opts]`
  // form (the one `Part` reaches), so a pattern spelled as that call
  // (`Graphics3D[g_, opts___]`) matches against it and binds its parts.
  if let Expr::FunctionCall { name: pat_name, .. } = pattern
    && (pat_name == "Graphics" || pat_name == "Graphics3D")
    && matches!(expr, Expr::Graphics { .. })
    && let Some(symbolic) =
      crate::evaluator::part_extraction::graphics_symbolic_form(expr)
    && matches!(&symbolic, Expr::FunctionCall { name, .. } if name == pat_name)
  {
    return match_pattern_impl(&symbolic, pattern);
  }
  // HoldPattern[p] is transparent to pattern matching: it only prevents
  // evaluation of the wrapped expression when parsed, and the matcher
  // should treat it as if it were just `p`.
  if let Expr::FunctionCall { name, args } = pattern
    && name == "HoldPattern"
    && args.len() == 1
  {
    return match_pattern_impl(expr, &args[0]);
  }
  // A sequence pattern on its own (`_Rule..`, `RepeatedNull[_]`,
  // `r : PatternSequence[_, _]`) matches an expression as a one-element
  // sequence: `MatchQ[a -> 1, _Rule..]` is True. The list matcher already
  // runs a sequence against elements, so match `{expr}` against `{pattern}`.
  if is_standalone_sequence_pattern(pattern) {
    return match_pattern_impl(
      &Expr::List(vec![expr.clone()].into()),
      &Expr::List(sequence_pattern_elements(pattern).into()),
    );
  }
  // Longest[p] / Shortest[p] only pick which split of a sequence to try
  // first (handled where the sequence is matched); around anything else
  // they are transparent.
  if let Expr::FunctionCall { name, args } = pattern
    && (name == "Longest" || name == "Shortest")
    && args.len() == 1
  {
    return match_pattern_impl(expr, &args[0]);
  }
  // A `DirectedInfinity[…]` pattern should match the symbol forms Infinity,
  // -Infinity and ComplexInfinity by canonicalizing the subject to its
  // DirectedInfinity[direction] representation, so `Infinity /.
  // DirectedInfinity[d_] :> d` binds d = 1.
  if let Expr::FunctionCall { name, .. } = pattern
    && name == "DirectedInfinity"
    && !matches!(expr, Expr::FunctionCall { name: en, .. } if en == "DirectedInfinity")
    && let Some(canon) = directed_infinity_canonical(expr)
  {
    return match_pattern_impl(&canon, pattern);
  }
  // `Complex[re_, im_]` is the structural pattern for a complex *atom*, which
  // Woxi stores as `a + b I` rather than a `Complex[…]` call — so canonicalize
  // the subject before matching. Needed for guarded rules such as
  // `Complex[a_, b_] /; Abs[b] < 10^-4 :> a`, which strip round-off imaginary
  // parts from a numeric solve.
  if let Expr::FunctionCall { name, args } = pattern
    && name == "Complex"
    && args.len() == 2
    && !matches!(expr, Expr::FunctionCall { name: en, .. } if en == "Complex")
    && let Some(canon) = complex_atom_canonical(expr)
  {
    return match_pattern_impl(&canon, pattern);
  }
  // Rule/RuleDelayed have dedicated AST variants; canonicalize both sides
  // to FunctionCall form so structural patterns like `_ -> _` match rule
  // expressions.
  let rule_to_call = |e: &Expr| -> Option<Expr> {
    match e {
      Expr::Rule {
        pattern,
        replacement,
      } => Some(call(
        "Rule",
        vec![(**pattern).clone(), (**replacement).clone()],
      )),
      Expr::RuleDelayed {
        pattern,
        replacement,
      } => Some(call(
        "RuleDelayed",
        vec![(**pattern).clone(), (**replacement).clone()],
      )),
      _ => None,
    }
  };
  if let Some(p) = rule_to_call(pattern) {
    let canon_expr = rule_to_call(expr);
    return match_pattern_impl(canon_expr.as_ref().unwrap_or(expr), &p);
  }
  if matches!(pattern, Expr::FunctionCall { name, .. } if name == "Rule" || name == "RuleDelayed")
    && let Some(canon_expr) = rule_to_call(expr)
  {
    return match_pattern_impl(&canon_expr, pattern);
  }
  // Comparisons likewise: `a == b` is `Equal[a, b]` and `a < b <= c` is
  // `Inequality[a, Less, b, LessEqual, c]`, so `x == y_` and `Equal[_, z_]`
  // match the evaluated comparison.
  let comparison_to_call = |e: &Expr| -> Option<Expr> {
    match e {
      Expr::Comparison {
        operands,
        operators,
      } => {
        let (head, args) =
          crate::syntax::comparison_head_and_args(operands, operators);
        Some(call(&head, args))
      }
      _ => None,
    }
  };
  if let Some(p) = comparison_to_call(pattern) {
    let canon_expr = comparison_to_call(expr);
    return match_pattern_impl(canon_expr.as_ref().unwrap_or(expr), &p);
  }
  if matches!(pattern, Expr::FunctionCall { .. })
    && let Some(canon_expr) = comparison_to_call(expr)
  {
    return match_pattern_impl(&canon_expr, pattern);
  }
  match pattern {
    Expr::Pattern { name, head, .. } => {
      // Check head constraint if present
      if let Some(h) = head {
        let expr_head = get_expr_head(expr);
        if !head_constraint_matches(&expr_head, h) {
          return None;
        }
      }
      Some(vec![(name.clone(), expr.clone())])
    }
    // `Optional[p]` / `Optional[p, d]` in call form (the shapes
    // `canonicalize_pattern` leaves alone, e.g. `_?NumericQ : 2`). When a
    // value is present the default is irrelevant — match the inner pattern.
    Expr::FunctionCall { name, args }
      if name == "Optional" && (args.len() == 1 || args.len() == 2) =>
    {
      match_pattern_impl(expr, &args[0])
    }
    Expr::PatternOptional { name, head, .. } => {
      // When a value is present, PatternOptional matches like a regular Pattern
      if let Some(h) = head {
        let expr_head = get_expr_head(expr);
        if !head_constraint_matches(&expr_head, h) {
          return None;
        }
      }
      Some(vec![(name.clone(), expr.clone())])
    }
    Expr::PatternTest {
      name, head, test, ..
    } => {
      // _?test or x_?test or x_Head?test — matches if head matches and test[expr] is True
      // Check head constraint first
      if let Some(h) = head {
        let expr_head = get_expr_head(expr);
        if !head_constraint_matches(&expr_head, h) {
          return None;
        }
      }
      let test_result = match test.as_ref() {
        Expr::Identifier(func_name) => {
          let call = Expr::FunctionCall {
            name: func_name.clone(),
            args: vec![expr.clone()].into(),
          };
          evaluate_expr_to_expr(&call).ok()
        }
        Expr::Function { body } => {
          // Anonymous function: substitute slots in the body (not the Function wrapper)
          let substituted =
            crate::syntax::substitute_slots(body, std::slice::from_ref(expr));
          evaluate_expr_to_expr(&substituted).ok()
        }
        _ => {
          // General expression used as function: call (test)[expr]
          let call_str =
            format!("({})[{}]", expr_to_string(test), expr_to_string(expr));
          interpret(&call_str).ok().map(|r| {
            if r == "True" {
              bool_expr(true)
            } else {
              bool_expr(false)
            }
          })
        }
      };
      match test_result {
        Some(Expr::Identifier(ref s)) if s == "True" => {
          if name.is_empty() {
            Some(vec![])
          } else {
            Some(vec![(name.clone(), expr.clone())])
          }
        }
        _ => None,
      }
    }
    // Blank[] or Blank[h] as FunctionCall
    Expr::FunctionCall { name, args } if name == "Blank" => match args.len() {
      0 => Some(vec![]),
      1 => {
        if let Expr::Identifier(h) = &args[0] {
          let expr_head = get_expr_head(expr);
          if head_constraint_matches(&expr_head, h) {
            Some(vec![])
          } else {
            None
          }
        } else {
          None
        }
      }
      _ => None,
    },
    // Pattern[name, blank] as FunctionCall
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      let pattern_name = if let Expr::Identifier(n) = &args[0] {
        n.clone()
      } else {
        return None;
      };
      if let Some(mut bindings) = match_pattern(expr, &args[1]) {
        bindings.push((pattern_name, expr.clone()));
        Some(bindings)
      } else {
        None
      }
    }
    Expr::Identifier(name) if name.ends_with('_') => {
      // Blank pattern like x_
      let var_name = name.trim_end_matches('_');
      Some(vec![(var_name.to_string(), expr.clone())])
    }
    Expr::Identifier(name) if name.starts_with('_') && name.len() > 1 => {
      // Head-constrained blank: _Head matches expressions with head Head
      let head = &name[1..];
      let expr_head = get_expr_head(expr);
      if head_constraint_matches(&expr_head, head) {
        Some(vec![])
      } else {
        None
      }
    }
    Expr::Integer(n) => {
      if matches!(expr, Expr::Integer(m) if m == n) {
        Some(vec![])
      } else if let Expr::BigInteger(m) = expr {
        use num_traits::ToPrimitive;
        if m.to_i128() == Some(*n) {
          Some(vec![])
        } else {
          None
        }
      } else {
        None
      }
    }
    Expr::BigInteger(n) => {
      if let Expr::BigInteger(m) = expr {
        if m == n { Some(vec![]) } else { None }
      } else if let Expr::Integer(m) = expr {
        if BigInt::from(*m) == *n {
          Some(vec![])
        } else {
          None
        }
      } else {
        None
      }
    }
    Expr::Real(f) => {
      if matches!(expr, Expr::Real(g) if (f - g).abs() < f64::EPSILON) {
        Some(vec![])
      } else {
        None
      }
    }
    Expr::Identifier(name) => {
      if matches!(expr, Expr::Identifier(n) if n == name) {
        Some(vec![])
      } else {
        None
      }
    }
    Expr::String(s) => {
      if matches!(expr, Expr::String(t) if t == s) {
        Some(vec![])
      } else {
        None
      }
    }
    Expr::List(pat_items) => {
      if let Expr::List(expr_items) = expr {
        // Check if any pattern item is a sequence pattern
        let has_sequence = pat_items.iter().any(acts_as_sequence);
        if has_sequence {
          match_args_with_sequences(expr_items, pat_items)
        } else {
          if pat_items.len() != expr_items.len() {
            // `{x_, y_:0}` matches `{1}` just like `f[x_, y_:0]` matches `f[1]`.
            return match_with_omitted_optionals(pat_items, expr_items, "List");
          }
          let mut bindings = Vec::new();
          for (p, e) in pat_items.iter().zip(expr_items.iter()) {
            if !merge_bindings(&mut bindings, match_pattern(e, p)?) {
              return None;
            }
          }
          Some(bindings)
        }
      } else {
        None
      }
    }
    // An association pattern `<|k1 -> v1, …|>` matches an association with
    // as many entries, entry by entry in order: each key against its key
    // pattern and each value against its value pattern. (A pattern written
    // with a repeated key, `<|_ -> 1, _ -> 2|>`, has already collapsed to its
    // last entry, as any association does.)
    Expr::Association(pat_pairs) => {
      let Expr::Association(expr_pairs) = expr else {
        return None;
      };
      if pat_pairs.len() != expr_pairs.len() {
        return None;
      }
      let mut bindings = Vec::new();
      for ((pk, pv), (ek, ev)) in pat_pairs.iter().zip(expr_pairs.iter()) {
        // `k :> v` and `k -> v` entries do not match each other
        if is_delayed_entry(pk, pv) != is_delayed_entry(ek, ev) {
          return None;
        }
        if !merge_bindings(&mut bindings, match_pattern(ek, pk)?)
          || !merge_bindings(&mut bindings, match_pattern(ev, pv)?)
        {
          return None;
        }
      }
      Some(bindings)
    }
    // KeyValuePattern[{k1 -> v1, ...}] - matches an Association or a list of
    // rules that contains, for each rule `ki -> vi`, a key matching `ki` whose
    // value matches the pattern `vi`. Order-independent, subset (extra keys are
    // allowed). The single-rule form `KeyValuePattern[k -> v]` is also accepted.
    Expr::FunctionCall {
      name: pat_name,
      args: pat_args,
    } if pat_name == "KeyValuePattern" && pat_args.len() == 1 => {
      match_key_value_pattern(expr, &pat_args[0])
    }
    Expr::FunctionCall {
      name: pat_name,
      args: pat_args,
    } if pat_name == "Alternatives" && !pat_args.is_empty() => {
      // Alternatives as FunctionCall: try each alternative. One that binds
      // a name already bound differently in the enclosing pattern is passed
      // over for the next (`f[x_, y_, y_ | x_]` matches `f[1, 2, 1]`).
      for alt in pat_args {
        if let Some(b) = match_pattern(expr, alt)
          && bindings_compatible_with_context(&b)
        {
          return Some(b);
        }
      }
      None
    }
    // OptionsPattern[…] matched in a non-sequence position (e.g. as the
    // base of `(OptionsPattern[{}])^2`): matches a single `Rule` or
    // `RuleDelayed`. The matched rule is captured under the reserved
    // `__OptionsPattern__` key so `OptionValue[…]` lookups in the
    // replacement resolve against it.
    Expr::FunctionCall { name: pat_name, .. }
      if pat_name == "OptionsPattern"
        && match_options_pattern(pattern).is_some() =>
    {
      let opt_defaults = match_options_pattern(pattern).unwrap_or_default();
      match expr {
        Expr::Rule { .. } | Expr::RuleDelayed { .. } => {
          let merged =
            merge_option_rules(&opt_defaults, std::slice::from_ref(expr));
          Some(vec![(
            "__OptionsPattern__".to_string(),
            Expr::List(merged.into()),
          )])
        }
        // A list of rules, possibly nested and possibly empty, is a set of
        // options too: `MatchQ[{}, OptionsPattern[]]` is True.
        Expr::List(_) => {
          fn collect_rules(e: &Expr, out: &mut Vec<Expr>) -> bool {
            match e {
              Expr::Rule { .. } | Expr::RuleDelayed { .. } => {
                out.push(e.clone());
                true
              }
              Expr::List(items) => {
                items.iter().all(|item| collect_rules(item, out))
              }
              _ => false,
            }
          }
          let mut rules = Vec::new();
          if !collect_rules(expr, &mut rules) {
            return None;
          }
          let merged = merge_option_rules(&opt_defaults, &rules);
          Some(vec![(
            "__OptionsPattern__".to_string(),
            Expr::List(merged.into()),
          )])
        }
        _ => None,
      }
    }
    // Verbatim[expr] - matches literally, not treating contents as patterns
    Expr::FunctionCall {
      name: pat_name,
      args: pat_args,
    } if pat_name == "Verbatim" && pat_args.len() == 1 => {
      if expr_to_string(expr) == expr_to_string(&pat_args[0]) {
        Some(vec![])
      } else {
        None
      }
    }
    // Verbatim[h][a1, …] — a `Verbatim` wrapper in head position forces the
    // head to be compared literally instead of being read as a pattern, so
    // `Verbatim[Power][_, _]` matches `x^2` and `Verbatim[Pattern][_, _]`
    // matches `x_`. The arguments stay ordinary patterns.
    Expr::CurriedCall {
      func: pat_func,
      args: pat_args,
    } if matches!(pat_func.as_ref(),
          Expr::FunctionCall { name, args } if name == "Verbatim" && args.len() == 1) =>
    {
      let Expr::FunctionCall { args: v_args, .. } = pat_func.as_ref() else {
        return None;
      };
      let (expr_head, expr_args) = full_form_head_args(expr)?;
      if expr_to_string(&expr_head) != expr_to_string(&v_args[0]) {
        return None;
      }
      match_args_with_sequences(&expr_args, pat_args)
    }
    // PatternTest[p, f] — the general `p?f` form, where `p` is any pattern
    // rather than a blank (`Except[0]?NumericQ`, `Alternatives[1, 2]?IntegerQ`).
    // Blank forms are `Expr::PatternTest` and handled above.
    Expr::FunctionCall {
      name: pat_name,
      args: pat_args,
    } if pat_name == "PatternTest" && pat_args.len() == 2 => {
      let bindings = match_pattern(expr, &pat_args[0])?;
      if apply_pattern_test(&pat_args[1], expr) {
        Some(bindings)
      } else {
        None
      }
    }
    // Except[c] - matches anything that doesn't match c
    // Except[c, pattern] - matches pattern but not c
    Expr::FunctionCall {
      name: pat_name,
      args: pat_args,
    } if pat_name == "Except"
      && (pat_args.len() == 1 || pat_args.len() == 2) =>
    {
      if pat_args.len() == 2 {
        // Except[c, pattern]: pattern must match, c must NOT match
        if match_pattern(expr, &pat_args[0]).is_some() {
          None
        } else {
          match_pattern(expr, &pat_args[1])
        }
      } else if match_pattern(expr, &pat_args[0]).is_some() {
        None
      } else {
        Some(vec![])
      }
    }
    // Condition[pattern, test] - matches if pattern matches AND test evaluates to True
    Expr::FunctionCall {
      name: pat_name,
      args: pat_args,
    } if pat_name == "Condition" && pat_args.len() == 2 => {
      // Push the condition onto OUTER_LHS_CONDITION so that
      // `match_args_with_sequences` can backtrack through sequence
      // splits whose bindings make the test False (e.g. matching
      // `{a___, b_, c_, d___} /; b > c` against `{1, 2, 1}` must reject
      // the first split `b=1, c=2` and retry with `b=2, c=1`). This
      // must be popped again before the test itself is evaluated below:
      // if the test calls a curried function (`f[a][b]`), evaluating it
      // triggers its own, unrelated pattern matching, which must not see
      // this condition still on the stack — otherwise it reapplies our
      // guard to its own (differently bound) candidate and recurses into
      // evaluating the test forever.
      //
      // A named pattern (`g:{__h} /; Length[g] == 2`) only binds its name
      // once the whole inner pattern has matched. Testing the condition
      // against the partial bindings of a sequence split inside it would
      // evaluate it with `g` still unbound (`Length[g] == 2` is a definite
      // `False` there) and wrongly reject every split, so that case is left
      // to the final check below.
      let defers_to_final_check = matches!(
        &pat_args[0],
        Expr::FunctionCall { name, .. } if name == "Pattern"
      );
      // A pre-check verdict only stands for this match.
      CONDITION_TRUE_CACHE.with(|c| *c.borrow_mut() = None);
      let bindings = {
        if !defers_to_final_check {
          push_outer_lhs_condition(pat_args[1].clone(), &pat_args[0]);
        }
        struct G(bool);
        impl Drop for G {
          fn drop(&mut self) {
            if self.0 {
              OUTER_LHS_CONDITION.with(|s| {
                s.borrow_mut().pop();
              });
            }
          }
        }
        let _g = G(!defers_to_final_check);
        // First match the pattern part
        match_pattern(expr, &pat_args[0])
      };

      if let Some(bindings) = bindings {
        // Final outer check: paths that don't go through
        // `match_args_with_sequences` still need a top-level validation.
        // `apply_bindings` evaluates the test; evaluating its result again
        // would repeat the test's messages (`MatchQ[I, x_ /; x > 1]`), and
        // so would re-testing bindings the backtracking pre-check already
        // found True.
        let names = condition_variables(&pat_args[1], &pat_args[0]);
        let known =
          condition_known_true(&pat_args[1], &bindings_of(&bindings, &names));
        CONDITION_TRUE_CACHE.with(|c| *c.borrow_mut() = None);
        if known {
          return Some(bindings);
        }
        match apply_bindings(&pat_args[1], &bindings) {
          Ok(Expr::Identifier(ref s)) if s == "True" => Some(bindings),
          _ => None,
        }
      } else {
        None
      }
    }
    // The other direction: a pattern stored flattened (`Derivative[1, x_,
    // t]`, what `x_'[t]` normalizes to in a definition) against a call that
    // still reads curried, `Derivative[1][y][t]`.
    Expr::FunctionCall {
      name: pat_name,
      args: pat_args,
    } if pat_name == "Derivative"
      && pat_args.len() >= 2
      && matches!(expr, Expr::CurriedCall { .. })
      && let Some(flat) = flatten_curried_derivative(expr) =>
    {
      match_pattern(&flat, pattern)
    }
    Expr::FunctionCall {
      name: pat_name,
      args: pat_args,
    } => {
      // Head-pattern: the pattern's head is itself a blank/pattern, e.g.
      // `a_[b__]`. A symbol head never contains `_`, so this only fires for
      // genuine patterns. Bind the head pattern to the expression's head,
      // then match the argument patterns (sequences included). The subject is
      // either a `FunctionCall` (symbol head) or a single-level `CurriedCall`
      // (non-symbol head, e.g. the integer-headed `2[4, 5]`).
      let head_subject = head_and_args(expr);
      if pat_name.contains('_')
        && let Some((expr_head, expr_args)) = head_subject
      {
        let expr_args = expr_args.as_slice();
        // Build a proper Pattern node from the head string so any head
        // constraint (e.g. `b_Integer`) is honored, not just the name.
        let (hp_name, hp_head, hp_blank) =
          crate::evaluator::assignment::extract_pattern_info(
            &Expr::Identifier(pat_name.clone()),
          );
        let head_pattern = Expr::Pattern {
          name: hp_name,
          head: hp_head,
          blank_type: hp_blank,
        };
        if let Some(mut bindings) = match_pattern(&expr_head, &head_pattern) {
          let arg_bindings =
            if pat_args.iter().any(|p| get_sequence_info(p).is_some()) {
              match_args_with_sequences(expr_args, pat_args)
            } else if pat_args.len() == expr_args.len() {
              let mut bs: Vec<(String, Expr)> = Vec::new();
              let mut ok = true;
              for (e, p) in expr_args.iter().zip(pat_args.iter()) {
                push_match_context(&bs);
                let r = match_pattern(e, p);
                pop_match_context();
                if let Some(b) = r {
                  if !merge_bindings(&mut bs, b) {
                    ok = false;
                    break;
                  }
                } else {
                  ok = false;
                  break;
                }
              }
              if ok { Some(bs) } else { None }
            } else {
              None
            };
          if let Some(ab) = arg_bindings
            && merge_bindings(&mut bindings, ab)
          {
            return Some(bindings);
          }
        }
        return None;
      }
      if let Expr::FunctionCall {
        name: expr_name,
        args: expr_args,
      } = expr
      {
        if pat_name != expr_name {
          // Try OneIdentity collapse: when the pattern's head has
          // OneIdentity (e.g. Plus, Times) and at least one optional slot
          // can take a default, fall through to matching expr against the
          // single required slot. Without this, MatchQ[2*x, a_.+b_.*x_]
          // would always be False.
          return try_one_identity_match(expr, pat_name, pat_args);
        }
        // A pattern without pattern objects matches only an identical
        // expression (exactly: machine reals one ulp apart differ, unlike
        // for SameQ), whatever the head's attributes: `MatchQ[Hold[a + b],
        // Hold[b + a]]` is False although Plus is Orderless, and
        // `MatchQ[Hold[a && b && c], Hold[(a && b) && c]]` although And is
        // Flat.
        if (crate::evaluator::listable::is_builtin_orderless(pat_name)
          || crate::func_attrs_contains(pat_name, Attributes::Orderless)
          || crate::func_attrs_contains(pat_name, Attributes::Flat)
          || matches!(pat_name.as_str(), "Plus" | "Times" | "And" | "Or"))
          && !has_pattern_construct(pattern)
        {
          use crate::functions::expr_form::full_form_text;
          return (full_form_text(expr) == full_form_text(pattern))
            .then(Vec::new);
        }
        // Check if any pattern arg is a sequence pattern (or an
        // OptionsPattern slot, which acts like one — it consumes any
        // remaining Rule arguments).
        let has_sequence = pat_args.iter().any(acts_as_sequence);
        if has_sequence {
          // For Orderless functions (Plus, Times, …) with a sequence pattern
          // we need to try every permutation of the expression args, since
          // sequential matching alone won't find e.g. the BlankSequence-of-
          // Symbols partition of `Plus[a, 2, b, c, x*y]` against
          // `Plus[n_Integer, s__Symbol, rest_]`.
          let is_orderless =
            crate::evaluator::listable::is_builtin_orderless(pat_name)
              || crate::func_attrs_contains(pat_name, Attributes::Orderless);
          if is_orderless && expr_args.len() >= 2 {
            for perm in permutations(expr_args) {
              if let Some(b) = match_args_with_sequences(&perm, pat_args) {
                return Some(b);
              }
            }
            return None;
          }
          match_args_with_sequences(expr_args, pat_args)
        } else {
          if pat_args.len() != expr_args.len() {
            // Allow any subset of PatternOptional slots to take their
            // defaults when the expression has fewer args than the pattern.
            // Example: F[x] matches F[x_:0, y_] with x = 0 (default) and
            // y = x, or f[a] matches f[x_, y_:3] with y = 3.
            if let Some(b) =
              match_with_omitted_optionals(pat_args, expr_args, pat_name)
            {
              return Some(b);
            }
            // Flat pattern matching: when the function is Flat and the pattern
            // has fewer args than the expression, partition expr_args into
            // pat_args.len() non-empty groups; a group of size 1 stays as the
            // element (OneIdentity), a group of size > 1 is wrapped in the
            // Flat function. For Orderless, try all set partitions and group
            // permutations; for Flat-only, try contiguous partitions.
            if pat_args.len() < expr_args.len() && !pat_args.is_empty() {
              let has_flat =
                crate::evaluator::listable::is_builtin_flat(pat_name)
                  || crate::func_attrs_contains(pat_name, Attributes::Flat);
              if has_flat
                && let Some(b) =
                  try_flat_partition_match(pat_name, pat_args, expr_args)
              {
                return Some(b);
              }
            }
            return None;
          }
          // For Orderless functions (Times, Plus) the arguments are paired
          // up the way the Wolfram Language searches: compound argument
          // patterns first, then optional blanks, then plain blanks, each
          // taking the first unused argument it matches, backtracking when a
          // later slot cannot be filled. That is what makes `a_. + b_.*y_`
          // read `2 + 3 w` as `b -> 1, y -> 2, a -> 3 w`, and `d_.*x_` read
          // `3 x` as `d -> 3, x -> x`. When that order finds nothing — an
          // inner reading chosen early clashes with a sibling, as in
          // `(c_. + d_.*x_)^m_ s[x_]` against `(2 + 3 x)^5 s[x]` — the
          // constrained slots go first instead, so their bindings steer the
          // readings of the optional-laden ones.
          let is_orderless =
            crate::evaluator::listable::is_builtin_orderless(pat_name)
              || crate::func_attrs_contains(pat_name, Attributes::Orderless);
          if is_orderless
            && pat_args.len() >= 2
            && pat_args.len() == expr_args.len()
          {
            let wolfram = wolfram_slot_order(pat_args);
            let constrained = constrained_first_order(pat_args);
            let reversed: Vec<usize> = wolfram.iter().rev().copied().collect();
            let orders = [wolfram, constrained, reversed];
            for prefer_context in [true, false] {
              for order in &orders {
                let mut used = vec![false; expr_args.len()];
                let mut bindings = Vec::new();
                if let Some(b) = orderless_slot_search(
                  pat_args,
                  expr_args,
                  order,
                  0,
                  &mut used,
                  &mut bindings,
                  prefer_context,
                ) {
                  return Some(b);
                }
              }
            }
            None
          } else {
            let mut bindings = Vec::new();
            for i in constrained_first_order(pat_args) {
              let (p, e) = (&pat_args[i], &expr_args[i]);
              push_match_context(&bindings);
              let result = match_pattern(e, p);
              pop_match_context();
              if !merge_bindings(&mut bindings, result?) {
                return None;
              }
            }
            Some(bindings)
          }
        }
      } else {
        // Expression is not a FunctionCall with the same name;
        // try OneIdentity matching as fallback
        try_one_identity_match(expr, pat_name, pat_args)
      }
    }
    // CurriedCall pattern: match against a CurriedCall expression
    // recursively. `s[x_][y_][z_]` (a CurriedCall pattern) matches
    // `s[a][b][c]` by recursing on the inner func and aligning args.
    Expr::CurriedCall {
      func: pat_func,
      args: pat_args,
    } => {
      // Woxi keeps an evaluated `Derivative[n][f]` flattened as
      // `Derivative[n, f]` (and `Derivative[n][f][x]` as `Derivative[n, f,
      // x]`); a pattern written the curried way, `Derivative[1][x_]`, sees it
      // in that curried shape.
      if let Expr::FunctionCall { name, args } = expr
        && name == "Derivative"
        && args.len() >= 2
        && matches!(&args[0], Expr::Integer(_))
      {
        let mut curried = Expr::CurriedCall {
          func: Box::new(call("Derivative", vec![args[0].clone()])),
          args: vec![args[1].clone()],
        };
        if args.len() > 2 {
          curried = Expr::CurriedCall {
            func: Box::new(curried),
            args: args[2..].to_vec(),
          };
        }
        return match_pattern(&curried, pattern);
      }
      if let Expr::CurriedCall {
        func: expr_func,
        args: expr_args,
      } = expr
      {
        let mut bindings = match_pattern(expr_func, pat_func)?;
        // The arguments match like a call's: `Defer[Subst][__]` takes any
        // number of them.
        push_match_context(&bindings);
        let result = match_args_with_sequences(expr_args, pat_args);
        pop_match_context();
        let b = result?;
        if !merge_bindings(&mut bindings, b) {
          return None;
        }
        Some(bindings)
      } else if let Some((expr_head, expr_args)) = head_and_args(expr) {
        // A non-symbol head that is itself a pattern — `(Cos | Sin)[a_]`,
        // `Except[List][__]` — matches any expression whose head matches
        // it. (A head pattern spelled as a symbol, `h_[a_]`, is a
        // `FunctionCall` pattern and handled with the calls above.)
        let mut bindings = match_pattern(&expr_head, pat_func)?;
        push_match_context(&bindings);
        let result = match_args_with_sequences(&expr_args, pat_args);
        pop_match_context();
        let b = result?;
        if !merge_bindings(&mut bindings, b) {
          return None;
        }
        Some(bindings)
      } else {
        None
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left: alt_left,
      right: alt_right,
    } => {
      // Alternatives pattern: try each alternative, passing over one whose
      // bindings conflict with the enclosing pattern's.
      if let Some(b) = match_pattern(expr, alt_left)
        && bindings_compatible_with_context(&b)
      {
        return Some(b);
      }
      match_pattern(expr, alt_right)
    }
    // A held chain of a Flat operator is one call, `a + b + c` being
    // `Plus[a, b, c]`, while a parenthesized operand stays a call of its
    // own: `(a + b) + c` is `Plus[Plus[a, b], c]`. Matched operand by
    // operand, the two would be the same, and `x_ + y_` would bind `x` to
    // the chain's first part (`a + b`) rather than its first operand.
    // Spelled as the call, the pattern matches like an evaluated one; an
    // operator-node expression is turned into its call above.
    Expr::BinaryOp { op: pat_op, .. }
      if matches!(
        binary_op_to_func_name(*pat_op),
        "Plus" | "Times" | "And" | "Or"
      ) =>
    {
      let mut operands = Vec::new();
      collect_flat_binary_operands(pattern, *pat_op, &mut operands);
      match_pattern(expr, &call(binary_op_to_func_name(*pat_op), operands))
    }
    Expr::BinaryOp {
      op: pat_op,
      left: pat_left,
      right: pat_right,
    } => {
      if let Expr::BinaryOp {
        op: expr_op,
        left: expr_left,
        right: expr_right,
      } = expr
      {
        if pat_op != expr_op {
          return None;
        }
        let mut bindings = Vec::new();
        push_match_context(&bindings);
        let left_result = match_pattern(expr_left, pat_left);
        pop_match_context();
        if !merge_bindings(&mut bindings, left_result?) {
          return None;
        }
        push_match_context(&bindings);
        let right_result = match_pattern(expr_right, pat_right);
        pop_match_context();
        if !merge_bindings(&mut bindings, right_result?) {
          return None;
        }
        Some(bindings)
      } else {
        // Expression is not the same BinaryOp — it may be a FunctionCall
        // with the same head (e.g. Plus[a,b,c] vs BinaryOp{Plus, x_, y_}).
        // Convert BinaryOp pattern to a FunctionCall pattern and retry so
        // Flat partition matching and other FunctionCall-specific logic
        // (Orderless permutation, sequence patterns, etc.) applies.
        let func_name = binary_op_to_func_name(*pat_op);
        if func_name.is_empty() {
          None
        } else {
          if let Expr::FunctionCall {
            name: expr_name, ..
          } = expr
            && expr_name == func_name
          {
            let pat_as_call = call(
              func_name,
              vec![(**pat_left).clone(), (**pat_right).clone()],
            );
            if let Some(b) = match_pattern(expr, &pat_as_call) {
              return Some(b);
            }
          }
          try_one_identity_match(
            expr,
            func_name,
            &[*pat_left.clone(), *pat_right.clone()],
          )
        }
      }
    }
    Expr::UnaryOp {
      op: pat_op,
      operand: pat_operand,
    } => {
      if let Expr::UnaryOp {
        op: expr_op,
        operand: expr_operand,
      } = expr
      {
        if pat_op != expr_op {
          return None;
        }
        match_pattern(expr_operand, pat_operand)
      } else {
        None
      }
    }
    _ => {
      // For other patterns, check structural equality
      if expr_equal(expr, pattern) {
        Some(vec![])
      } else {
        None
      }
    }
  }
}

/// Get the head of an expression (for pattern matching with head constraints)
/// Canonical `DirectedInfinity[direction]` form of a directed-infinity symbol:
/// Infinity → DirectedInfinity[1], -Infinity → DirectedInfinity[-1],
/// ComplexInfinity → DirectedInfinity[]. Returns None for anything else (and
/// for an already-explicit DirectedInfinity[…], which needs no rewriting).
fn directed_infinity_canonical(expr: &Expr) -> Option<Expr> {
  let is_inf = |e: &Expr| matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity");
  let di = |dir: Vec<Expr>| call("DirectedInfinity", dir);
  match expr {
    Expr::Identifier(s) | Expr::Constant(s) if s == "Infinity" => {
      Some(di(vec![Expr::Integer(1)]))
    }
    Expr::Identifier(s) | Expr::Constant(s) if s == "ComplexInfinity" => {
      Some(di(vec![]))
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if is_inf(operand) => Some(di(vec![Expr::Integer(-1)])),
    // -Infinity = Times[-1, Infinity] (FunctionCall or BinaryOp form).
    Expr::FunctionCall { name, args }
      if name == "Times"
        && args.iter().any(is_inf)
        && args.iter().any(|a| matches!(a, Expr::Integer(-1))) =>
    {
      Some(di(vec![Expr::Integer(-1)]))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } if (is_inf(left) || is_inf(right))
      && (matches!(left.as_ref(), Expr::Integer(-1))
        || matches!(right.as_ref(), Expr::Integer(-1))) =>
    {
      Some(di(vec![Expr::Integer(-1)]))
    }
    _ => None,
  }
}

/// Rewrite a complex number to its `Complex[re, im]` FunctionCall form, the
/// shape a structural `Complex[…]` pattern matches against. Returns None for
/// anything without a nonzero imaginary part.
fn complex_atom_canonical(expr: &Expr) -> Option<Expr> {
  if !crate::functions::predicate_ast::is_complex_number(expr) {
    return None;
  }
  let part =
    |head: &str| evaluate_expr_to_expr(&call1(head, expr.clone())).ok();
  Some(call("Complex", vec![part("Re")?, part("Im")?]))
}

/// Whether an expression with head `expr_head` satisfies a `_h` head
/// constraint. With the Combinatorica package loaded its graphs are
/// `Combinatorica\`Graph[…]` objects that answer to the bare name, so
/// `g_Graph` accepts them.
pub(crate) fn head_constraint_matches(
  expr_head: &str,
  constraint: &str,
) -> bool {
  expr_head == constraint
    || (constraint == "Graph"
      && expr_head == "Combinatorica`Graph"
      && crate::context_path_contains("Combinatorica`"))
}

pub fn get_expr_head(expr: &Expr) -> String {
  // Check for complex numbers before general matching,
  // so that e.g. 2I (stored as Times[2, I]) is recognized as Complex
  if crate::functions::predicate_ast::is_complex_number(expr) {
    return "Complex".to_string();
  }
  // Infinity, -Infinity and ComplexInfinity are DirectedInfinity[…] objects,
  // so `_DirectedInfinity` matches them and `_Symbol` does not.
  if crate::functions::predicate_ast::is_directed_infinity(expr) {
    return "DirectedInfinity".to_string();
  }
  let result = match expr {
    Expr::Integer(_) | Expr::BigInteger(_) => "Integer",
    Expr::Real(_) | Expr::BigFloat(_, _) => "Real",
    Expr::String(_) => "String",
    Expr::List(_) => "List",
    // `Nearest[data, opts…]` stands for a NearestFunction, so `f_NearestFunction`
    // matches it and `Head` reports it as one.
    Expr::FunctionCall { name, args }
      if name == "Nearest"
        && crate::evaluator::function_application::is_nearest_function_head(
          args,
        ) =>
    {
      "NearestFunction"
    }
    Expr::FunctionCall { name, .. } => name
      .strip_prefix(super::assignment::FROZEN_HEAD)
      .unwrap_or(name.as_str()),
    Expr::Association(_) => "Association",
    Expr::BinaryOp { op, .. } => match op {
      BinaryOperator::Plus | BinaryOperator::Minus => "Plus",
      BinaryOperator::Times => "Times",
      BinaryOperator::Divide => "Times",
      BinaryOperator::Power => "Power",
      BinaryOperator::And => "And",
      BinaryOperator::Or => "Or",
      BinaryOperator::StringJoin => "StringJoin",
      BinaryOperator::Alternatives => "Alternatives",
    },
    Expr::UnaryOp { op, .. } => match op {
      UnaryOperator::Minus => "Times",
      UnaryOperator::Not => "Not",
    },
    Expr::Comparison {
      operands,
      operators,
    } => {
      return crate::syntax::comparison_head_and_args(operands, operators).0;
    }
    Expr::CompoundExpr(_) => "CompoundExpression",
    Expr::Rule { .. } => "Rule",
    Expr::RuleDelayed { .. } => "RuleDelayed",
    Expr::Map { .. } => "Map",
    Expr::Apply { .. } => "Apply",
    Expr::ReplaceAll { .. } => "ReplaceAll",
    Expr::ReplaceRepeated { .. } => "ReplaceRepeated",
    Expr::Function { .. } | Expr::NamedFunction { .. } => "Function",
    Expr::Part { .. } => "Part",
    // The head of a curried call `h[a][b]` is the compound `h[a]`, not a
    // symbol — return its rendered form so typed blanks like `_Symbol` or
    // `_h` do not spuriously match the whole expression.
    Expr::CurriedCall { func, .. } => return expr_to_string(func),
    Expr::Image { .. } | Expr::Graphics { .. } => {
      crate::functions::predicate_ast::rendered_object_head(expr)
        .unwrap_or("Symbol")
    }
    // A pattern held in an expression is a compound, not a symbol: `_Symbol`
    // matches the `t` of `t_` but not `t_` itself.
    Expr::Pattern {
      name, blank_type, ..
    } if name.is_empty() => match blank_type {
      2 => "BlankSequence",
      3 => "BlankNullSequence",
      _ => "Blank",
    },
    Expr::Pattern { .. } => "Pattern",
    Expr::PatternOptional { .. } => "Optional",
    Expr::PatternTest { .. } => "PatternTest",
    Expr::Slot(_) => "Slot",
    _ => "Symbol",
  };
  result.to_string()
}

/// Get the head of an expression from its string representation (for string-based pattern matching)
pub fn get_string_expr_head(expr: &str) -> String {
  let expr = expr.trim();
  if expr.starts_with('"') && expr.ends_with('"') {
    "String".to_string()
  } else if expr.starts_with('{') && expr.ends_with('}') {
    "List".to_string()
  } else if expr.starts_with("<|") && expr.ends_with("|>") {
    "Association".to_string()
  } else if expr.contains('[') && expr.ends_with(']') {
    // FunctionCall: extract the function name
    let bracket_pos = expr.find('[').unwrap();
    expr[..bracket_pos].to_string()
  } else if expr.contains('.') && expr.parse::<f64>().is_ok() {
    "Real".to_string()
  } else if expr.parse::<i64>().is_ok() {
    "Integer".to_string()
  } else {
    "Symbol".to_string()
  }
}

/// Apply bindings to a replacement expression
pub fn apply_bindings(
  replacement: &Expr,
  bindings: &[(String, Expr)],
) -> Result<Expr, InterpreterError> {
  apply_bindings_with(replacement, bindings, true)
}

/// Substitute `bindings` into `replacement` without evaluating the result.
pub fn substitute_bindings_unevaluated(
  replacement: &Expr,
  bindings: &[(String, Expr)],
) -> Result<Expr, InterpreterError> {
  apply_bindings_with(replacement, bindings, false)
}

/// `apply_bindings`, optionally leaving the substituted expression
/// unevaluated (for a replacement made inside a held expression).
fn apply_bindings_with(
  replacement: &Expr,
  bindings: &[(String, Expr)],
  evaluate: bool,
) -> Result<Expr, InterpreterError> {
  // Pull the `__OptionsPattern__` sentinel (set by `match_args_with_sequences`
  // when the pattern contained an OptionsPattern slot) out of the binding
  // list so it doesn't get substituted into the replacement; instead push
  // the captured option bindings onto OPTION_VALUE_CONTEXT for the duration
  // of evaluation so `OptionValue[name]` lookups in the replacement resolve.
  let mut opt_pairs: Vec<(String, Expr)> = Vec::new();
  let mut has_opts = false;
  let mut filtered_refs: Vec<(&str, &Expr)> =
    Vec::with_capacity(bindings.len());
  for (name, value) in bindings {
    if name == "__OptionsPattern__" {
      if let Expr::List(items) = value {
        has_opts = true;
        for rule in items {
          if let Expr::Rule {
            pattern,
            replacement: rule_rhs,
          }
          | Expr::RuleDelayed {
            pattern,
            replacement: rule_rhs,
          } = rule
          {
            let key = match pattern.as_ref() {
              Expr::Identifier(s) => Some(s.clone()),
              Expr::String(s) => Some(s.clone()),
              _ => None,
            };
            if let Some(k) = key {
              opt_pairs.push((k, *rule_rhs.clone()));
            }
          }
        }
      }
      continue;
    }
    filtered_refs.push((name.as_str(), value));
  }
  // A large list is shared before it is substituted: every occurrence of
  // its name then costs a pointer copy instead of a deep copy, and so does
  // every later evaluation that copies it (`pove[[k]]` in a loop).
  let shared: Vec<Expr>;
  if filtered_refs.iter().any(|(_, v)| {
    matches!(v, Expr::List(items) if items.len() >= 16 && !items.is_shared())
  }) {
    shared = filtered_refs
      .iter()
      .map(|(_, v)| {
        let mut v = (*v).clone();
        if let Expr::List(items) = &mut v
          && items.len() >= 16
        {
          items.share();
        }
        v
      })
      .collect();
    for (slot, value) in filtered_refs.iter_mut().zip(&shared) {
      slot.1 = value;
    }
  }
  let result =
    crate::syntax::substitute_pattern_bindings(replacement, &filtered_refs);
  if !evaluate {
    return Ok(result);
  }
  if has_opts {
    crate::OPTION_VALUE_CONTEXT.with(|ctx| {
      ctx.borrow_mut().push((String::new(), opt_pairs));
    });
    let evaluated = evaluate_expr_to_expr(&result);
    crate::OPTION_VALUE_CONTEXT.with(|ctx| {
      ctx.borrow_mut().pop();
    });
    return evaluated;
  }
  evaluate_expr_to_expr(&result)
}

/// Resolve an identifier to a function name if it's a variable holding a symbol.
/// Returns Some(resolved_name) if the variable holds a different identifier or Raw symbol name.
/// Returns None if the variable doesn't exist, holds the same name, or holds a non-identifier value.
pub fn resolve_identifier_to_func_name(name: &str) -> Option<String> {
  ENV.with(|e| {
    let env = e.borrow();
    match env.get(name) {
      Some(StoredValue::ExprVal(Expr::Identifier(resolved)))
        if resolved != name =>
      {
        Some(resolved.clone())
      }
      // A symbol read inside a package carries its context, so the stored
      // text of `cache = wcache` is `Foo\`Private\`wcache`; the backticks
      // are part of the name.
      Some(StoredValue::Raw(s))
        if s != name
          && !s.is_empty()
          && s
            .chars()
            .next()
            .is_some_and(|c| c.is_alphabetic() || c == '$')
          && s.chars().all(|c| {
            c.is_alphanumeric() || c == '_' || c == '$' || c == '`'
          })
          && !s.ends_with('`') =>
      {
        Some(s.clone())
      }
      _ => None,
    }
  })
}

/// Whether a rule that does not match `expr` as a whole finds nothing inside:
/// a rational or complex number, a sparse or a structured array.
fn is_replacement_atom(expr: &Expr) -> bool {
  crate::functions::predicate_ast::is_atomic_number(expr) || is_array_atom(expr)
}

/// A sparse or structured array, an atom for every rule.
fn is_array_atom(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { .. })
    && (crate::functions::list_helpers_ast::is_sparse_array_object(expr)
      || crate::functions::linear_algebra_ast::is_structured_matrix(expr))
}

/// Apply ReplaceAll with multiple rules at the AST level.
/// For each sub-expression, try each rule; the first matching rule wins.
/// If no rule matches the whole node, recurse into children.
fn apply_replace_all_multi_ast(
  expr: &Expr,
  rules: &[(&Expr, &Expr)],
) -> Result<Expr, InterpreterError> {
  apply_replace_all_multi_ast_impl(expr, &RuleSet::new(rules), false)
}

/// A rule list together with the set of heads its patterns demand, when they
/// all demand one. Every node of the expression being rewritten is offered
/// the whole list, so a Demonstration that builds one rewrite rule per
/// lattice site — thousands of `f[x_Integer, y_Integer] :> …` rules — pays a
/// full scan per node without this. `heads` lets a node whose head no rule
/// names skip the scan outright.
struct RuleSet<'a> {
  rules: &'a [(&'a Expr, &'a Expr)],
  heads: Option<std::collections::HashSet<&'a str>>,
  literals: Option<LiteralRuleIndex>,
}

/// The rules of a long list whose left side is a plain literal (see
/// `plain_literal_hash`), indexed by a hash of that literal. Such a rule
/// matches a node only when the node is the very same literal, so a node
/// offered the list looks its own hash up instead of trying every one of
/// them: substituting a `Fold`'s growing list of `x[i] -> value` solutions
/// into each next equation was quadratic without this. The hash only narrows
/// the rules down; the matcher still decides each one it leaves.
struct LiteralRuleIndex {
  /// Whether the rule at each position is indexed.
  indexed: Vec<bool>,
  /// The positions of the indexed rules, by their literal's hash, in order.
  by_hash: std::collections::HashMap<u64, Vec<usize>>,
}

/// Below this many plain literal rules an index costs more than it saves.
const LITERAL_INDEX_MIN_RULES: usize = 8;

impl LiteralRuleIndex {
  fn new(rules: &[(&Expr, &Expr)]) -> Option<Self> {
    let mut plain_heads = std::collections::HashMap::new();
    let mut indexed = vec![false; rules.len()];
    let mut by_hash: std::collections::HashMap<u64, Vec<usize>> =
      std::collections::HashMap::new();
    for (i, (pattern, _)) in rules.iter().enumerate() {
      if matches!(pattern, Expr::FunctionCall { .. })
        && let Some(hash) = plain_literal_hash(pattern, &mut plain_heads)
      {
        indexed[i] = true;
        by_hash.entry(hash).or_default().push(i);
      }
    }
    let count = indexed.iter().filter(|&&b| b).count();
    (count >= LITERAL_INDEX_MIN_RULES).then_some(Self { indexed, by_hash })
  }

  /// The positions of the indexed rules that can match `expr`: those whose
  /// literal hashes like it. A node that is no plain literal matches none.
  fn candidates(&self, expr: &Expr) -> &[usize] {
    if !matches!(expr, Expr::FunctionCall { .. }) {
      return &[];
    }
    plain_literal_hash(expr, &mut std::collections::HashMap::new())
      .and_then(|hash| self.by_hash.get(&hash))
      .map_or(&[], Vec::as_slice)
  }
}

/// A hash of `expr` when it is a plain literal: a call of a user symbol
/// without `Flat`, `Orderless` or `OneIdentity`, whose arguments are machine
/// integers, strings, user symbols or plain literals themselves. A pattern
/// that is such a literal matches only expressions that are the same
/// literal, which hash alike. `None` for anything else (a builtin head can
/// stand for several shapes, a real compares with a tolerance).
/// `plain_heads` remembers which call names qualify.
fn plain_literal_hash<'e>(
  expr: &'e Expr,
  plain_heads: &mut std::collections::HashMap<&'e str, bool>,
) -> Option<u64> {
  use std::hash::{Hash, Hasher};
  fn user_symbol(name: &str) -> bool {
    !name.is_empty()
      && !name.contains('_')
      && !crate::evaluator::functions::is_builtin_symbol(name)
  }
  fn feed<'e>(
    expr: &'e Expr,
    state: &mut std::collections::hash_map::DefaultHasher,
    plain_heads: &mut std::collections::HashMap<&'e str, bool>,
  ) -> bool {
    match expr {
      Expr::Integer(n) => {
        0u8.hash(state);
        n.hash(state);
        true
      }
      Expr::String(s) => {
        1u8.hash(state);
        s.hash(state);
        true
      }
      Expr::Identifier(name) if user_symbol(name) => {
        2u8.hash(state);
        name.hash(state);
        true
      }
      Expr::FunctionCall { name, args } => {
        let plain = *plain_heads.entry(name.as_str()).or_insert_with(|| {
          user_symbol(name)
            && !crate::func_attrs_contains(name, Attributes::Flat)
            && !crate::func_attrs_contains(name, Attributes::Orderless)
            && !crate::func_attrs_contains(name, Attributes::OneIdentity)
        });
        if !plain {
          return false;
        }
        3u8.hash(state);
        name.hash(state);
        args.len().hash(state);
        args.iter().all(|arg| feed(arg, state, plain_heads))
      }
      _ => false,
    }
  }
  let mut state = std::collections::hash_map::DefaultHasher::new();
  feed(expr, &mut state, plain_heads).then(|| state.finish())
}

/// A pattern that is a plain literal (see `plain_literal_hash`), ready to
/// rule out the many subexpressions a search offers it without running the
/// matcher on each: only an expression of the same shape and hash can be
/// the same literal.
pub(crate) struct PlainLiteral<'p> {
  pattern: &'p Expr,
}

impl<'p> PlainLiteral<'p> {
  pub(crate) fn of(pattern: &'p Expr) -> Option<Self> {
    plain_literal_hash(pattern, &mut std::collections::HashMap::new())
      .map(|_| Self { pattern })
  }

  /// Whether `expr` certainly does not match the literal: it is not built
  /// the same way from the same integers, strings, symbols and heads.
  pub(crate) fn cannot_match(&self, expr: &Expr) -> bool {
    fn same(literal: &Expr, expr: &Expr) -> bool {
      match (literal, expr) {
        (Expr::Integer(a), Expr::Integer(b)) => a == b,
        (Expr::String(a), Expr::String(b))
        | (Expr::Identifier(a), Expr::Identifier(b)) => a == b,
        (
          Expr::FunctionCall { name, args },
          Expr::FunctionCall {
            name: other,
            args: other_args,
          },
        ) => {
          name == other
            && args.len() == other_args.len()
            && args.iter().zip(other_args.iter()).all(|(a, b)| same(a, b))
        }
        _ => false,
      }
    }
    !same(self.pattern, expr)
  }
}

impl<'a> RuleSet<'a> {
  fn new(rules: &'a [(&'a Expr, &'a Expr)]) -> Self {
    Self {
      heads: required_rule_heads(rules),
      literals: LiteralRuleIndex::new(rules),
      rules,
    }
  }

  /// The rules that may match `expr` itself, in their order.
  fn rules_for(
    &self,
    expr: &Expr,
  ) -> impl Iterator<Item = &'a (&'a Expr, &'a Expr)> + '_ {
    let skip_all = self.cannot_match(expr);
    let candidates: &[usize] = match &self.literals {
      Some(index) if !skip_all => index.candidates(expr),
      _ => &[],
    };
    let rules: &'a [(&'a Expr, &'a Expr)] =
      if skip_all { &[] } else { self.rules };
    rules
      .iter()
      .enumerate()
      .filter_map(move |(i, rule)| match &self.literals {
        Some(index) if index.indexed[i] && !candidates.contains(&i) => None,
        _ => Some(rule),
      })
  }

  /// Whether no rule can possibly match `expr` itself, so the whole list may
  /// be skipped for this node. Only says so for the two shapes it can rule
  /// out with certainty: an atom, which carries no head for an `f[…]`
  /// pattern to match, and a call whose head no rule names. Every other
  /// shape (`{…}`, `a + b`, `a -> b`, …) can stand in for a call with some
  /// head, so it is never skipped.
  fn cannot_match(&self, expr: &Expr) -> bool {
    let Some(heads) = &self.heads else {
      return false;
    };
    // A complex number is stored as `a + b I` but has the head `Complex`,
    // which a `Complex[re_, im_]` pattern matches.
    if crate::functions::predicate_ast::is_complex_number(expr) {
      return !heads.contains("Complex");
    }
    match expr {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
      | Expr::Identifier(_)
      | Expr::Constant(_) => true,
      // A derivative is stored flat but is the curried
      // `Derivative[n][f][x]`.
      Expr::FunctionCall { name, .. } => {
        !heads.contains(name.as_str())
          && (name != "Derivative" || !heads.contains(CURRIED_HEAD))
      }
      Expr::CurriedCall { .. } => !heads.contains(CURRIED_HEAD),
      _ => false,
    }
  }
}

/// The pseudo-head a pattern with a compound head (`u[1][s]`) demands in a
/// `RuleSet`; no symbol can be spelled like it.
const CURRIED_HEAD: &str = "[curried]";

/// The heads the rules' patterns demand, when every one is a plain `f[…]`
/// call that can only match a call with that same head. `None` as soon as one
/// rule could match anything else — a bare symbol, a blank, a `Raw` pattern —
/// since then nothing can be ruled out from a node's head alone.
fn required_rule_heads<'a>(
  rules: &[(&'a Expr, &'a Expr)],
) -> Option<std::collections::HashSet<&'a str>> {
  let mut heads = std::collections::HashSet::new();
  for (pattern, _) in rules {
    // A `Condition[pat, test]` LHS demands whatever `pat` demands; the test
    // only narrows it further.
    let pattern = match pattern {
      Expr::FunctionCall { name, args }
        if name == "Condition" && args.len() == 2 =>
      {
        &args[0]
      }
      other => *other,
    };
    // A call with a compound head (`u[1][s]`, the unknowns of an NDSolve
    // system) can only match another such call: it demands the pseudo-head
    // `CURRIED_HEAD`, as long as its innermost head is no pattern.
    if let Expr::CurriedCall { func, .. } = pattern {
      let mut inner = func.as_ref();
      while let Expr::CurriedCall { func, .. } = inner {
        inner = func.as_ref();
      }
      match inner {
        Expr::FunctionCall { name, .. } if !is_pattern_head_name(name) => {
          heads.insert(CURRIED_HEAD);
          continue;
        }
        Expr::Identifier(_) => {
          heads.insert(CURRIED_HEAD);
          continue;
        }
        _ => return None,
      }
    }
    let Expr::FunctionCall { name, args } = pattern else {
      return None;
    };
    if is_pattern_head_name(name) {
      return None;
    }
    // An optional argument lets a pattern match an expression that is not a
    // call at all (`Plus[x_, y_.]` matches a bare `a`, as `Plus[a, 0]`), so
    // its head demands nothing.
    if args.iter().any(pattern_arg_is_optional) {
      return None;
    }
    heads.insert(name.as_str());
  }
  (!heads.is_empty()).then_some(heads)
}

/// Whether a call named `name` matches calls of more than one head: either
/// a pattern construct, or a pattern standing as the head itself (`_[t]`,
/// `x_[t]`), which is stored in the call's name (no symbol contains `_`).
fn is_pattern_head_name(name: &str) -> bool {
  is_pattern_construct_head(name) || name.contains('_')
}

/// Whether `name` heads a pattern construct rather than naming the head an
/// expression must have.
pub(crate) fn is_pattern_construct_head(name: &str) -> bool {
  matches!(
    name,
    "Blank"
      | "BlankSequence"
      | "BlankNullSequence"
      | "Pattern"
      | "PatternSequence"
      | "PatternTest"
      | "Optional"
      | "OptionsPattern"
      | "Alternatives"
      | "Except"
      | "Condition"
      | "HoldPattern"
      | "Verbatim"
      | "Longest"
      | "Shortest"
      | "Repeated"
      | "RepeatedNull"
      | "KeyValuePattern"
  )
}

/// Whether a pattern argument may be left out by the expression it matches.
fn pattern_arg_is_optional(arg: &Expr) -> bool {
  matches!(arg, Expr::PatternOptional { .. })
    || matches!(arg, Expr::FunctionCall { name, .. }
      if name == "Optional" || name == "OptionsPattern")
}

fn is_hold_head(name: &str) -> bool {
  matches!(
    name,
    "Hold"
      | "HoldComplete"
      | "HoldCompleteForm"
      | "HoldForm"
      | "HoldPattern"
      | "Defer"
  )
}

/// Internal: `held` is true when we are recursing inside a Hold/HoldComplete/
/// HoldForm/HoldPattern context. In that case the substituted RHS of a rule
/// must NOT be re-evaluated, so e.g. `Hold[x] /. {x :> y}` (with `y = 5`)
/// yields `Hold[y]` rather than `Hold[5]`.
fn apply_replace_all_multi_ast_impl(
  expr: &Expr,
  rules: &RuleSet<'_>,
  held: bool,
) -> Result<Expr, InterpreterError> {
  // Try each rule against the whole expression
  for (pattern, replacement) in rules.rules_for(expr) {
    // Handle Expr::Raw patterns (conditional patterns like n_ /; EvenQ[n])
    if let Expr::Raw(pat_str) = pattern
      && let Some(wolfram_pattern) = parse_wolfram_pattern(pat_str)
    {
      let expr_str = expr_to_string(expr);
      let repl_str = expr_to_string(replacement);
      if let Ok(Some(result_str)) =
        apply_wolfram_pattern(&expr_str, &wolfram_pattern, &repl_str)
      {
        let evaluated = evaluate_fullform(&result_str).unwrap_or(result_str);
        return string_to_expr(&evaluated);
      }
      continue;
    }
    // Unwrap a `Condition[pat, test]` LHS into pat + extra guard.
    let (eff_pattern, lhs_extra_cond): (&Expr, Option<&Expr>) = match pattern {
      Expr::FunctionCall { name, args }
        if name == "Condition" && args.len() == 2 =>
      {
        (&args[0], Some(&args[1]))
      }
      _ => (*pattern, None),
    };
    if let Some(bindings) = match_pattern(expr, eff_pattern) {
      // Use simultaneous substitution to prevent variable name leakage
      let binding_refs: Vec<(&str, &Expr)> = bindings
        .iter()
        .filter(|(name, _)| !name.is_empty())
        .map(|(name, val)| (name.as_str(), val))
        .collect();
      // LHS Condition test: substitute, evaluate, skip the rule if False.
      if let Some(test) = lhs_extra_cond {
        let substituted =
          crate::syntax::substitute_pattern_bindings(test, &binding_refs);
        match evaluate_expr_to_expr(&substituted) {
          Ok(t) if matches!(&t, Expr::Identifier(s) if s == "True") => {}
          _ => continue,
        }
      }
      let result =
        crate::syntax::substitute_pattern_bindings(replacement, &binding_refs);
      // Inside a Hold-like context the substituted RHS stays unevaluated.
      let evaluated = if held {
        result
      } else {
        evaluate_expr_to_expr(&result)?
      };
      // RHS Condition[expr, test] semantics: True → expr, anything else →
      // the rule is passed over.
      if let Expr::FunctionCall { name, args } = &evaluated
        && name == "Condition"
        && args.len() == 2
      {
        match evaluate_expr_to_expr(&args[1]) {
          Ok(t) if matches!(&t, Expr::Identifier(s) if s == "True") => {
            return if held {
              Ok(args[0].clone())
            } else {
              evaluate_expr_to_expr(&args[0])
            };
          }
          _ => continue,
        }
      }
      return Ok(evaluated);
    }
    // Flat-attribute subsequence matching: `Q[a, 1, b]` with `Q` flat is
    // matched against `Q[_Integer, _Symbol]` by treating Q as
    // associative — the same path the single-rule branch in
    // `apply_replace_all_ast` takes. Without this, `Q[a, 1, b] /.
    // Dispatch[{rule}]` (rules wrapped in a list) fell through silently
    // even though `Q[a, 1, b] /. rule` matched. Only this node's own
    // arguments are tried: its subexpressions are visited below, where
    // every other rule gets its turn as well.
    if let Some(result) = try_flat_replace_here(expr, pattern, replacement)? {
      return Ok(result);
    }
  }

  if matches!(expr, Expr::Graphics { .. }) {
    return Ok(
      replace_in_nested_graphic(expr)?.unwrap_or_else(|| expr.clone()),
    );
  }
  // Rational and Complex are atoms: their internal parts are not
  // subexpressions, so once no rule matched the whole atom, leave it as is.
  if is_replacement_atom(expr) {
    return Ok(expr.clone());
  }

  // No rule matched the whole expression — recurse into sub-expressions
  match expr {
    Expr::List(items) => {
      let new_items: Result<Vec<Expr>, _> = items
        .iter()
        .map(|item| apply_replace_all_multi_ast_impl(item, rules, held))
        .collect();
      let new_items = new_items?;
      // Check if any rule replaces the "List" head
      for (pattern, replacement) in rules.rules {
        if let Expr::Identifier(sym) = pattern
          && sym == "List"
        {
          let new_head = match replacement {
            Expr::Identifier(h) => h.clone(),
            _ => expr_to_string(replacement),
          };
          return Ok(Expr::FunctionCall {
            name: new_head,
            args: new_items.into(),
          });
        }
      }
      // Blank-pattern head rewrite: `{a} /. x_Symbol :> f[x]` → `f[List][f[a]]`.
      if let Some(new_head) = multi_replace_head("List", rules, held)? {
        return Ok(rebuild_call_with_head(new_head, new_items));
      }
      Ok(Expr::List(new_items.into()))
    }
    // A derivative is stored flat (`Derivative[2, u, x]`), but its parts
    // are those of `Derivative[2][u][x]`: the head `Derivative[2][u]` is
    // offered to the rules before the `u` inside it, as in wolframscript
    // (`u''[x] /. {u'' -> g, u -> h}` is `g[x]`).
    Expr::FunctionCall { name, .. }
      if name == "Derivative"
        && let Some(curried) = curried_derivative(expr) =>
    {
      let replaced = apply_replace_all_multi_ast_impl(&curried, rules, held)?;
      if held {
        Ok(replaced)
      } else {
        evaluate_expr_to_expr(&replaced)
      }
    }
    Expr::FunctionCall { name, args } => {
      // An argument a Hold attribute protects is as held as one inside
      // `Hold` itself: with `SetAttributes[g, HoldAll]`, `g[f[1, 2]] /. {f ->
      // Plus}` is `g[1 + 2]`, not `g[3]`. WLX leans on this — it rewrites
      // `StringJoinFake -> StringJoin` inside its own `HoldAll` wrapper and
      // expects the joins to stay unevaluated until the component runs.
      let new_args: Result<Vec<Expr>, _> = args
        .iter()
        .enumerate()
        .map(|(index, arg)| {
          let child_held = held
            || is_hold_head(name)
            || crate::evaluator::core_eval::holds_argument_at(name, index);
          apply_replace_all_multi_ast_impl(arg, rules, child_held)
        })
        .collect();
      let new_args = new_args?;
      // Check if any rule replaces the function head
      for (pattern, replacement) in rules.rules {
        if let Expr::Identifier(sym) = pattern
          && sym == name
        {
          // The renamed call is not evaluated here: the replacement is
          // structural and the whole result is evaluated once afterwards,
          // so a holding head the rules put around it still sees it as
          // written (`f[Hold[g], v] /. {f -> Set, Hold -> List}` assigns
          // to `g` rather than to its value).
          return match replacement {
            Expr::Identifier(h) => Ok(Expr::FunctionCall {
              name: h.clone(),
              args: new_args.into(),
            }),
            // Non-symbol replacement: create CurriedCall
            _ => Ok(Expr::CurriedCall {
              func: Box::new((*replacement).clone()),
              args: new_args,
            }),
          };
        }
      }
      // Blank-pattern head rewrite: `h[a] /. x_Symbol :> f[x]` → `f[h][f[a]]`.
      if let Some(new_head) = multi_replace_head(name, rules, held)? {
        return Ok(rebuild_call_with_head(new_head, new_args));
      }
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      })
    }
    Expr::BinaryOp { op, left, right } => {
      let new_left = apply_replace_all_multi_ast_impl(left, rules, held)?;
      let new_right = apply_replace_all_multi_ast_impl(right, rules, held)?;
      Ok(binop(*op, new_left, new_right))
    }
    // `!x /. {x -> True}` must descend into the operand like any other
    // compound expression.
    Expr::UnaryOp { op, operand } => {
      let new_operand = apply_replace_all_multi_ast_impl(operand, rules, held)?;
      Ok(Expr::UnaryOp {
        op: *op,
        operand: Box::new(new_operand),
      })
    }
    // Function[body] — `expr &` form. Body stays held (Function holds its
    // body via HoldAll), but `/.` is structural so we still recurse for
    // replacement.
    Expr::Function { body } => {
      let new_body = apply_replace_all_multi_ast_impl(body, rules, true)?;
      Ok(Expr::Function {
        body: Box::new(new_body),
      })
    }
    // Function[{params}, body] — recurse into body so rules like
    // `Function[{x}, C[1]] /. {C[1] -> 1}` produce `Function[{x}, 1]`.
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => {
      let new_body = apply_replace_all_multi_ast_impl(body, rules, true)?;
      Ok(Expr::NamedFunction {
        params: params.clone(),
        body: Box::new(new_body),
        bracketed: *bracketed,
      })
    }
    Expr::CurriedCall { func, args } => {
      let new_func = apply_replace_all_multi_ast_impl(func, rules, held)?;
      let new_args: Result<Vec<Expr>, _> = args
        .iter()
        .map(|arg| apply_replace_all_multi_ast_impl(arg, rules, held))
        .collect();
      // A head rewritten to a symbol makes an ordinary call.
      Ok(rebuild_call_with_head(new_func, new_args?))
    }
    Expr::Rule {
      pattern,
      replacement,
    } => {
      let new_pat = apply_replace_all_multi_ast_impl(pattern, rules, held)?;
      let new_rep = apply_replace_all_multi_ast_impl(replacement, rules, held)?;
      if let Some(new_head) = multi_replace_head("Rule", rules, held)? {
        return Ok(rebuild_call_with_head(new_head, vec![new_pat, new_rep]));
      }
      Ok(rule_expr(new_pat, new_rep))
    }
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      let new_pat = apply_replace_all_multi_ast_impl(pattern, rules, held)?;
      // RuleDelayed holds its RHS — recurse without re-evaluating after
      // substitution.
      let new_rep = apply_replace_all_multi_ast_impl(replacement, rules, true)?;
      if let Some(new_head) = multi_replace_head("RuleDelayed", rules, held)? {
        return Ok(rebuild_call_with_head(new_head, vec![new_pat, new_rep]));
      }
      Ok(rule_delayed_expr(new_pat, new_rep))
    }
    // `<|k -> v|> /. rules` descends into every value (not the keys).
    Expr::Association(pairs) => {
      let new_pairs: Result<Vec<(Expr, Expr)>, InterpreterError> = pairs
        .iter()
        .map(|(k, v)| {
          let new_v = apply_replace_all_multi_ast_impl(v, rules, held)?;
          Ok((k.clone(), keep_delayed_key(k, v, new_v)))
        })
        .collect();
      let new_head =
        apply_replace_all_multi_ast_impl(&id_expr("Association"), rules, held)?;
      Ok(association_with_head(new_head, new_pairs?))
    }
    // Symbolic comparisons (`y == x`, `a < b < c`) stay unevaluated: each
    // is its call form (`Equal[y, x]`, `Inequality[a, Less, b, Less, c]`),
    // which `/.` descends into, head included.
    Expr::Comparison {
      operands,
      operators,
    } => {
      let (head, args) =
        crate::syntax::comparison_head_and_args(operands, operators);
      let call_form = Expr::FunctionCall {
        name: head,
        args: args.into(),
      };
      let replaced = apply_replace_all_multi_ast_impl(&call_form, rules, held)?;
      // Untouched, it stays the comparison it was, so `//.` sees its fixed
      // point instead of a call form that evaluates back to the comparison.
      Ok(if expr_equal(&replaced, &call_form) {
        expr.clone()
      } else {
        replaced
      })
    }
    // A symbolic part extraction (`m[[1]]` with `m` undefined) keeps its
    // expression and index as ordinary subexpressions.
    Expr::Part { expr: part, index } => {
      let new_expr = apply_replace_all_multi_ast_impl(part, rules, held)?;
      let new_index = apply_replace_all_multi_ast_impl(index, rules, held)?;
      Ok(Expr::Part {
        expr: Box::new(new_expr),
        index: Box::new(new_index),
      })
    }
    // `(a; b) /. rules` descends into every statement.
    Expr::CompoundExpr(stmts) => {
      let new_stmts: Result<Vec<Expr>, _> = stmts
        .iter()
        .map(|s| apply_replace_all_multi_ast_impl(s, rules, held))
        .collect();
      Ok(Expr::CompoundExpr(new_stmts?))
    }
    // The application operators the parser keeps in a shape of their own.
    // A rule reaches into `f @@ list` as into any other call: WLX's `f @@
    // Join[…]`, held inside its own wrapper, is where the templating rewrite
    // `Hold2 -> Identity` has to land.
    Expr::Apply { func, list } => Ok(Expr::Apply {
      func: Box::new(apply_replace_all_multi_ast_impl(func, rules, held)?),
      list: Box::new(apply_replace_all_multi_ast_impl(list, rules, held)?),
    }),
    Expr::Map { func, list } => Ok(Expr::Map {
      func: Box::new(apply_replace_all_multi_ast_impl(func, rules, held)?),
      list: Box::new(apply_replace_all_multi_ast_impl(list, rules, held)?),
    }),
    Expr::MapApply { func, list } => Ok(Expr::MapApply {
      func: Box::new(apply_replace_all_multi_ast_impl(func, rules, held)?),
      list: Box::new(apply_replace_all_multi_ast_impl(list, rules, held)?),
    }),
    Expr::PrefixApply { func, arg } => Ok(Expr::PrefixApply {
      func: Box::new(apply_replace_all_multi_ast_impl(func, rules, held)?),
      arg: Box::new(apply_replace_all_multi_ast_impl(arg, rules, held)?),
    }),
    Expr::Postfix { expr: inner, func } => Ok(Expr::Postfix {
      expr: Box::new(apply_replace_all_multi_ast_impl(inner, rules, held)?),
      func: Box::new(apply_replace_all_multi_ast_impl(func, rules, held)?),
    }),
    Expr::ReplaceAll {
      expr: inner,
      rules: inner_rules,
    } => Ok(Expr::ReplaceAll {
      expr: Box::new(apply_replace_all_multi_ast_impl(inner, rules, held)?),
      rules: Box::new(apply_replace_all_multi_ast_impl(
        inner_rules,
        rules,
        held,
      )?),
    }),
    Expr::ReplaceRepeated {
      expr: inner,
      rules: inner_rules,
    } => Ok(Expr::ReplaceRepeated {
      expr: Box::new(apply_replace_all_multi_ast_impl(inner, rules, held)?),
      rules: Box::new(apply_replace_all_multi_ast_impl(
        inner_rules,
        rules,
        held,
      )?),
    }),
    // Atoms and other nodes without children — return unchanged
    _ => Ok(expr.clone()),
  }
}

/// `Derivative[n][f]` → `Derivative[n, f]` and `Derivative[n][f][x…]` →
/// `Derivative[n, f, x…]`, the flattened shape Woxi evaluates them to.
fn flatten_curried_derivative(expr: &Expr) -> Option<Expr> {
  let Expr::CurriedCall { func, args } = expr else {
    return None;
  };
  match func.as_ref() {
    Expr::FunctionCall { name, args: order }
      if name == "Derivative" && order.len() == 1 && args.len() == 1 =>
    {
      Some(call("Derivative", vec![order[0].clone(), args[0].clone()]))
    }
    inner @ Expr::CurriedCall { .. } => {
      let inner_flat = flatten_curried_derivative(inner)?;
      let Expr::FunctionCall { name, args: flat } = &inner_flat else {
        return None;
      };
      let mut flat = flat.to_vec();
      flat.extend(args.iter().cloned());
      Some(call(name, flat))
    }
    _ => None,
  }
}
