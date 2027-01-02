use super::distribution_forms::{Property, closed_form};
use super::*;
use crate::syntax::{ExprForm, format_expr};

/// If the first argument is a numeric scalar, emit
/// `<F>::rectt: Rectangular array expected at position 1 in <call>.`,
/// matching wolframscript for statistics functions (Mean, Median, Variance,
/// StandardDeviation, …) applied to a number. Non-numeric atoms (symbols,
/// strings, Infinity, True) and expressions stay unevaluated with no message.
pub fn emit_rectt_if_numeric(name: &str, args: &[Expr]) {
  if let Some(first) = args.first()
    && crate::functions::predicate_ast::is_numeric_q(first)
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::rectt: Rectangular array expected at position 1 in "),
      &unevaluated(name, args),
      ".",
    ));
  }
}

/// Dimensions of a rectangular nested-list array, or `None` if the list is
/// ragged or of mixed depth. Scalars have empty dimensions.
pub(crate) fn array_dimensions(e: &Expr) -> Option<Vec<usize>> {
  match e {
    Expr::List(items) => {
      if items.is_empty() {
        return Some(vec![0]);
      }
      let first = array_dimensions(&items[0])?;
      for it in items.iter().skip(1) {
        if array_dimensions(it)? != first {
          return None;
        }
      }
      let mut dims = Vec::with_capacity(first.len() + 1);
      dims.push(items.len());
      dims.extend(first);
      Some(dims)
    }
    _ => Some(Vec::new()),
  }
}

/// Whether all `rows` are lists of one length.
pub fn is_rectangular_rows(rows: &[Expr]) -> bool {
  let length = |r: &Expr| match r {
    Expr::List(items) => Some(items.len()),
    _ => None,
  };
  rows
    .first()
    .and_then(length)
    .is_some_and(|n| rows.iter().all(|r| length(r) == Some(n)))
}

/// Whether `e` is a rectangular array — a list whose elements all share the
/// same dimensions (recursively). Scalars are trivially rectangular.
fn is_rectangular_array(e: &Expr) -> bool {
  array_dimensions(e).is_some()
}

/// If `args[0]` is a non-rectangular list (ragged rows or mixed scalar/list
/// depth), emit `<F>::rectt: Rectangular array expected at position 1 in
/// <call>.` and return the unevaluated call. Returns `None` for a valid
/// rectangular array or a non-list argument.
fn rectt_if_ragged(name: &str, args: &[Expr]) -> Option<Expr> {
  if matches!(args.first(), Some(Expr::List(_)))
    && !is_rectangular_array(&args[0])
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::rectt: Rectangular array expected at position 1 in "),
      &unevaluated(name, args),
      ".",
    ));
    Some(unevaluated(name, args))
  } else {
    None
  }
}

/// Whether every leaf of a (possibly nested) list is a real number — used by
/// Median, which requires a rectangular array of real numbers (symbols and
/// complex values are rejected, but Pi, Sin[1], 1/2, 1.5 are accepted).
fn all_leaves_real_numeric(e: &Expr) -> bool {
  // A list of dates is ordered by time.
  let is_date = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "DateObject" | "TimeObject"))
  };
  match e {
    Expr::List(items) if !items.is_empty() && items.iter().all(is_date) => true,
    Expr::List(items) => items.iter().all(all_leaves_real_numeric),
    // A Quantity with a real magnitude is acceptable: Median sorts a list of
    // compatible quantities by magnitude.
    Expr::FunctionCall { name, args }
      if name == "Quantity" && args.len() == 2 =>
    {
      all_leaves_real_numeric(&args[0])
    }
    _ => {
      crate::functions::predicate_ast::is_numeric_q(e)
        && !crate::functions::predicate_ast::is_complex_number(e)
    }
  }
}

/// If `args[0]` is a list that is not a rectangular array of real numbers,
/// emit `<F>::rectn: A rectangular array of real numbers is expected at
/// position 1 in <call>.` and return the unevaluated call. Used by Median,
/// which is stricter than Mean (it rejects ragged arrays and symbolic /
/// complex entries). Returns `None` for a non-list argument.
pub fn rectn_if_not_real_rectangular(
  name: &str,
  args: &[Expr],
) -> Option<Expr> {
  if matches!(args.first(), Some(Expr::List(_)))
    && !(is_rectangular_array(&args[0]) && all_leaves_real_numeric(&args[0]))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "{name}::rectn: A rectangular array of real numbers is expected at position 1 in "
      ),
      &unevaluated(name, args),
      ".",
    ));
    Some(unevaluated(name, args))
  } else {
    None
  }
}

/// The refusal of the quantile family (`Quantile`, `Quartiles`, …,
/// `MedianDeviation`) for data that is no rectangular array of real numbers,
/// an association standing for its values.
pub fn quantile_data_refusal(name: &str, args: &[Expr]) -> Option<Expr> {
  let data = args.first()?;
  let values = match data {
    Expr::List(items) if !items.is_empty() => data.clone(),
    Expr::Association(pairs) if !pairs.is_empty() => {
      Expr::List(pairs.iter().map(|(_, v)| v.clone()).collect())
    }
    Expr::List(_) | Expr::Association(_) => return None,
    _ => {
      if !crate::functions::predicate_ast::is_numeric_q(data) {
        return None;
      }
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::rectt: Rectangular array expected at position 1 in "),
        &unevaluated(name, args),
        ".",
      ));
      return Some(unevaluated(name, args));
    }
  };
  if is_rectangular_array(&values) && all_leaves_real_numeric(&values) {
    return None;
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!(
      "{name}::rectn: A rectangular array of real numbers is expected at position 1 in "
    ),
    &unevaluated(name, args),
    ".",
  ));
  Some(unevaluated(name, args))
}

/// The refusal of `CentralMoment`, `Moment`, `Kurtosis` and `Skewness` for
/// data that is empty or not rectangular.
fn moment_data_refusal(name: &str, args: &[Expr]) -> Option<Expr> {
  let data = args.first()?;
  let standardized = matches!(name, "Kurtosis" | "Skewness");
  let refused = match data {
    Expr::List(items) => {
      (items.is_empty() && !standardized) || !is_rectangular_array(data)
    }
    _ => standardized && crate::functions::predicate_ast::is_numeric_q(data),
  };
  if !refused {
    return None;
  }
  let call = unevaluated(name, args);
  crate::emit_message(&if standardized {
    crate::syntax::format_message_with_expr(
      &format!("{name}::rectt: Rectangular array expected at position 1 in "),
      &call,
      ".",
    )
  } else {
    crate::syntax::format_message_with_expr(
      &format!("{name}::arg1: The first argument "),
      data,
      " is expected to be a vector, a matrix or a distribution.",
    )
  });
  Some(call)
}

/// Total[list] - Sum of all elements in a list
/// Total[list, n] - Sum across levels 1 through n
/// Total[list, {n}] - Sum at exactly level n
/// Split `Total`'s trailing options off its positional arguments. The level
/// spec is an integer, `Infinity`, or a list of level components — never a rule
/// — so a rule, or a list of rules, is an option. Without this any option at all
/// was read as a level spec and left the whole call unevaluated.
fn split_total_options(args: &[Expr]) -> (Vec<Expr>, Vec<Expr>) {
  let is_rule = |e: &Expr| {
    matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. })
      || matches!(e, Expr::FunctionCall { name, args }
        if (name == "Rule" || name == "RuleDelayed") && args.len() == 2)
  };
  let mut positional = Vec::with_capacity(args.len());
  let mut options = Vec::new();
  for (i, arg) in args.iter().enumerate() {
    let option = i >= 1
      && match arg {
        // (Past the level, an empty list is a list of no options.)
        Expr::List(items) => {
          (i >= 2 || !items.is_empty())
            && items.iter().all(|e| {
              is_rule(e)
                || i >= 2 && matches!(e, Expr::List(inner) if inner.is_empty())
            })
        }
        other => is_rule(other),
      };
    if option {
      match arg {
        Expr::List(items) => {
          options.extend(items.iter().filter(|e| is_rule(e)).cloned());
        }
        other => options.push(other.clone()),
      }
    } else {
      positional.push(arg.clone());
    }
  }
  (positional, options)
}

/// Which heads `Total` may descend through.
#[derive(Clone, Copy, PartialEq)]
enum AllowedHeads {
  /// The default: only `List` (and `Association`).
  ListsOnly,
  /// Any non-atomic head, so `Total[f[1, 2, 3], AllowedHeads -> All]` is 6.
  Any,
  /// A setting wolframscript refuses, such as a list of heads.
  Unsupported,
}

/// Read the `AllowedHeads` setting. `All` — or a bare head symbol, which
/// wolframscript also accepts — allows any head; `Automatic` and `None` are the
/// default. A list of heads is refused, as wolframscript refuses it.
fn allowed_heads_option(options: &[Expr]) -> AllowedHeads {
  for opt in options {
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
      _ => continue,
    };
    if !matches!(pattern, Expr::Identifier(n) if n == "AllowedHeads") {
      continue;
    }
    return match replacement {
      Expr::Identifier(s) if s == "All" => AllowedHeads::Any,
      Expr::Identifier(s) if s == "Automatic" || s == "None" => {
        AllowedHeads::ListsOnly
      }
      // A single head symbol is accepted; anything else (a list of them,
      // a number, …) is not.
      Expr::Identifier(_) => AllowedHeads::Any,
      _ => AllowedHeads::Unsupported,
    };
  }
  AllowedHeads::ListsOnly
}

pub fn total_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || {
    TOTAL_WRITTEN_CALL
      .with(|slot| slot.borrow().clone())
      .unwrap_or_else(|| unevaluated("Total", args))
  };
  // Options are not level specs. AllowedHeads changes which heads are
  // descended through; the rest do not change the answer here.
  {
    let (positional, options) = split_total_options(args);
    if !options.is_empty() || positional.len() < args.len() {
      let heads = allowed_heads_option(&options);
      if heads == AllowedHeads::Unsupported {
        return Ok(uneval());
      }
      let written = unevaluated("Total", args);
      return TOTAL_WRITTEN_CALL.with(|call| {
        let previous_call = call.replace(Some(written));
        let result = TOTAL_ANY_HEAD.with(|flag| {
          let previous_flag = flag.replace(heads == AllowedHeads::Any);
          let result = total_ast(&positional);
          flag.replace(previous_flag);
          result
        });
        call.replace(previous_call);
        result
      });
    }
  }
  // A wrong argument count leaves the call unevaluated (with a message),
  // matching wolframscript, rather than raising an evaluation error.
  if args.is_empty() {
    crate::emit_message(
      "Total::argt: Total called with 0 arguments; 1 or 2 arguments are expected.",
    );
    return Ok(uneval());
  }
  if args.len() > 2 {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "Total::nonopt: Options expected (instead of ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&args[2]),
      crate::syntax::MessagePiece::Text(") beyond position 2 in ".to_string()),
      crate::syntax::MessagePiece::Expr(&uneval()),
      crate::syntax::MessagePiece::Text(
        ". An option must be a rule or a list of rules.".to_string(),
      ),
    ]));
    return Ok(uneval());
  }

  // Trees and graphs are atoms.
  if let Expr::FunctionCall { name, .. } = &args[0]
    && matches!(name.as_str(), "Tree" | "Graph")
  {
    crate::functions::list_helpers_ast::sorting::emit_nonatomic_normal_message(
      "Total", args,
    );
    return Ok(uneval());
  }

  // Associations add up key by key, as in `Plus`.
  if let [Expr::List(items)] = args
    && items.iter().any(|i| matches!(i, Expr::Association(_)))
  {
    return crate::evaluator::evaluate_function_call_ast("Plus", items);
  }

  // A SparseArray argument is summed over its dense form.
  if let Expr::FunctionCall { name, args: sa } = &args[0]
    && name == "SparseArray"
  {
    let dense = crate::functions::list_helpers_ast::sparse_array_ast(sa)?;
    // Guard against re-entry if normalization left it as a SparseArray.
    if !matches!(&dense, Expr::FunctionCall { name, .. } if name == "SparseArray")
    {
      let mut new_args = args.to_vec();
      new_args[0] = dense;
      return total_ast(&new_args);
    }
    // One that could not be made is totaled as any other call.
    if args.len() == 1 {
      return crate::evaluator::evaluate_function_call_ast("Plus", sa);
    }
  }

  // The number of nested list levels of `e` — the maximum valid Total level.
  // A flat list {1, 2, 3} has depth 1; {{1, 2}, {3, 4}} has depth 2.
  fn list_total_depth(e: &Expr) -> usize {
    match e {
      _ if total_parts(e).is_some() => {
        let (_, items) = total_parts(e).expect("just checked");
        1 + items.iter().map(list_total_depth).max().unwrap_or(0)
      }
      Expr::Association(pairs) => {
        1 + pairs
          .iter()
          .map(|(_, v)| list_total_depth(v))
          .max()
          .unwrap_or(0)
      }
      _ => 0,
    }
  }

  // Resolve a level component to a usize, accepting `Infinity` and negative
  // levels (counted from the deepest level: -1 is the last level, matching
  // wolframscript — Total[{{1,2},{3,4}}, {-1}] sums the innermost lists).
  let depth = list_total_depth(&args[0]) as i64;
  // A single negative level above the top one is no level at all: nothing
  // is added (`Total[{1, 2}, {-3}]`).
  if let Some(Expr::List(items)) = args.get(1)
    && let [Expr::Integer(n)] = &items[..]
    && *n < 0
    && (*n as i64) + depth + 1 < 0
    && total_parts(&args[0]).is_some()
  {
    return Ok(
      if depth == 1 && matches!(&args[0], Expr::List(l) if l.is_empty()) {
        Expr::Integer(0)
      } else {
        args[0].clone()
      },
    );
  }
  // Nor are there levels down to one above it.
  if let Some(Expr::Integer(n)) = args.get(1)
    && *n < 0
    && *n + i128::from(depth) + 1 < 0
    && matches!(&args[0], Expr::List(_))
  {
    return Ok(args[0].clone());
  }
  let resolve_level = |e: &Expr| -> Option<usize> {
    if matches!(e, Expr::Identifier(s) if s == "Infinity") {
      return Some(usize::MAX);
    }
    let n = expr_to_num(e)? as i64;
    let r = if n >= 0 { n } else { depth + n + 1 };
    if r < 0 { None } else { Some(r as usize) }
  };

  // Parse level spec from second argument
  let level_spec = if args.len() == 2 {
    match &args[1] {
      // Total[list, {n}] - exact level n
      Expr::List(items) if items.len() == 1 => {
        if let Some(n) = resolve_level(&items[0]) {
          TotalLevelSpec::Exact(n)
        } else {
          return Ok(uneval());
        }
      }
      // Total[list, {n1, n2}] - sum across levels n1 through n2
      Expr::List(items) if items.len() == 2 => {
        if let (Some(n1), Some(n2)) =
          (resolve_level(&items[0]), resolve_level(&items[1]))
        {
          TotalLevelSpec::Range(n1, n2)
        } else {
          return Ok(uneval());
        }
      }
      // Total[list, Infinity]
      Expr::Identifier(s) if s == "Infinity" => {
        TotalLevelSpec::Through(usize::MAX)
      }
      // Total[list, n] - through level n
      _ => {
        if let Some(n) = resolve_level(&args[1]) {
          TotalLevelSpec::Through(n)
        } else {
          return Ok(uneval());
        }
      }
    }
  } else {
    TotalLevelSpec::Through(1)
  };

  // Adding rows of unequal length surfaces as an internal error from the
  // list-threading helper; turn it into Total::tllen (matching wolframscript)
  // and leave the call unevaluated instead of leaking the error.
  let tllen = |result: Result<Expr, InterpreterError>| match result {
    Err(InterpreterError::EvaluationError(ref m))
      if m == "Lists must have the same length" =>
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Total::tllen: Lists of unequal length in ",
        &args[0],
        " cannot be added.",
      ));
      Ok(uneval())
    }
    other => other,
  };

  // An empty top-level list totals to 0 (the additive identity) at every
  // positive level. Only a pure level-0 spec leaves it as the untouched {}.
  // (Nested empty lists are handled structurally by total_with_level — e.g.
  // Total[{{}}, {3}] stays {{}} — so this guard is restricted to the top.)
  if let Expr::List(items) = &args[0]
    && items.is_empty()
  {
    let untouched = matches!(
      level_spec,
      TotalLevelSpec::Exact(0) | TotalLevelSpec::Through(0)
    );
    return Ok(if untouched {
      args[0].clone()
    } else {
      Expr::Integer(0)
    });
  }

  match &args[0] {
    _ if total_parts(&args[0]).is_some() => {
      tllen(total_with_level(&args[0], &level_spec))
    }
    Expr::Association(pairs) => {
      let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
      tllen(total_with_level(&Expr::List(values.into()), &level_spec))
    }
    // Non-list, non-association argument. A numeric scalar (e.g. 5, Pi,
    // Sin[1], 1 + I) is its own total and is returned as-is — even with a
    // level spec. A String can never become a list, so Total emits
    // ::normal and stays unevaluated. Anything else (symbols, Infinity,
    // True, x + y, f[…], rules) stays unevaluated with no message, matching
    // wolframscript.
    other => {
      if crate::functions::predicate_ast::is_numeric_q(other) {
        Ok(other.clone())
      } else {
        if matches!(other, Expr::String(_)) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Total::normal: Nonatomic expression expected at position 1 in ",
            &uneval(),
            ".",
          ));
        }
        Ok(uneval())
      }
    }
  }
}

thread_local! {
  /// Whether the `Total` call being evaluated descends through any head.
  static TOTAL_ANY_HEAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
  /// The call as it was written, kept while the options are stripped off so an
  /// unevaluated result and any message still show them — wolframscript echoes
  /// `Total[f[1, 2], AllowedHeads -> None]`, not `Total[f[1, 2]]`.
  static TOTAL_WRITTEN_CALL: std::cell::RefCell<Option<Expr>> =
    const { std::cell::RefCell::new(None) };
}

/// The elements `Total` may descend into, and the head to rebuild the level
/// with. `None` means the expression is a leaf. Under `AllowedHeads -> All` any
/// non-atomic head qualifies, but `Rational` and `Complex` stay atoms — summing
/// `{1/2, 1/3}` must give 5/6, not walk into the rationals.
fn total_parts(expr: &Expr) -> Option<(Option<&str>, &[Expr])> {
  match expr {
    Expr::List(items) => Some((None, items)),
    Expr::FunctionCall { name, args }
      if TOTAL_ANY_HEAD.with(std::cell::Cell::get)
        && !crate::functions::list_helpers_ast::sorting::is_atomic_arg(
          expr,
        ) =>
    {
      Some((Some(name.as_str()), args))
    }
    _ => None,
  }
}

/// Rebuild a traversed level with the head it came from.
fn total_rebuild(head: Option<&str>, items: Vec<Expr>) -> Expr {
  match head {
    None => Expr::List(items.into()),
    Some(name) => call(name, items),
  }
}

pub enum TotalLevelSpec {
  Through(usize),      // sum levels 1..=n
  Exact(usize),        // sum at exactly level n
  Range(usize, usize), // sum levels n1..=n2 (collapsed together)
}

/// Sum a list at level 1 using Plus (Apply[Plus, list])
/// Handles nested lists by recursively adding element-wise.
fn total_sum_level1(items: &[Expr]) -> Result<Expr, InterpreterError> {
  if items.is_empty() {
    return Ok(Expr::Integer(0));
  }
  // Flat scalar lists sum in ONE Plus call so Wolfram's machine fold order
  // applies (exact terms coalesced, reals in list order, numerified
  // constants last): Total[{-7/5, Pi, 16., 89, 70}] → 176.74159265358978,
  // where a pairwise fold numericizes Pi too early → 176.7415926535898.
  if !items.iter().any(|i| matches!(i, Expr::List(_))) {
    return plus_ast(items);
  }
  let mut acc = items[0].clone();
  for item in &items[1..] {
    acc = add_exprs_recursive(&acc, item)?;
  }
  Ok(acc)
}

/// Recursively add two expressions, threading over lists element-wise
fn add_exprs_recursive(a: &Expr, b: &Expr) -> Result<Expr, InterpreterError> {
  match (a, b) {
    (Expr::List(la), Expr::List(lb)) if la.len() == lb.len() => {
      let results: Result<Vec<Expr>, _> = la
        .iter()
        .zip(lb.iter())
        .map(|(x, y)| add_exprs_recursive(x, y))
        .collect();
      Ok(Expr::List(results?.into()))
    }
    // Two lists of unequal length can't be added: raise the raw error so the
    // caller (Total) reports Total::tllen. Going through plus_ast here would
    // instead emit Thread::tdlen, which is wrong for Total.
    (Expr::List(_), Expr::List(_)) => Err(InterpreterError::EvaluationError(
      "Lists must have the same length".into(),
    )),
    _ => plus_ast(&[a.clone(), b.clone()]),
  }
}

/// Recursively apply Total with level spec
fn total_with_level(
  expr: &Expr,
  level_spec: &TotalLevelSpec,
) -> Result<Expr, InterpreterError> {
  match level_spec {
    TotalLevelSpec::Through(n) => total_through_level(expr, *n),
    TotalLevelSpec::Exact(n) => total_at_exact_level(expr, *n),
    TotalLevelSpec::Range(n1, n2) => total_range_levels(expr, *n1, *n2),
  }
}

/// Total[list, {n1, n2}] - sum across levels n1 through n2 (inclusive),
/// collapsing those levels into a scalar while preserving the structure
/// above n1 and (implicitly) below n2.
fn total_range_levels(
  expr: &Expr,
  n1: usize,
  n2: usize,
) -> Result<Expr, InterpreterError> {
  if n2 < n1 {
    return Ok(expr.clone());
  }
  if n1 <= 1 {
    // From the top level down to n2: same as summing levels 1..=n2.
    return total_through_level(expr, n2);
  }
  match total_parts(expr) {
    Some((head, items)) => {
      let processed: Vec<Expr> = items
        .iter()
        .map(|item| total_range_levels(item, n1 - 1, n2 - 1))
        .collect::<Result<Vec<_>, _>>()?;
      Ok(total_rebuild(head, processed))
    }
    None => Ok(expr.clone()),
  }
}

/// Total[list, n] - sum across levels 1 through n
/// Level 0 means no summing, level 1 means Apply[Plus, list], etc.
fn total_through_level(
  expr: &Expr,
  n: usize,
) -> Result<Expr, InterpreterError> {
  if n == 0 {
    return Ok(expr.clone());
  }
  match total_parts(expr) {
    Some((_, items)) => {
      // First, recursively process sublists for levels 2..n
      if n > 1 {
        let processed: Vec<Expr> = items
          .iter()
          .map(|item| total_through_level(item, n - 1))
          .collect::<Result<Vec<_>, _>>()?;
        total_sum_level1(&processed)
      } else {
        total_sum_level1(items)
      }
    }
    None => Ok(expr.clone()),
  }
}

/// Total[list, {n}] - sum at exactly level n
/// Level 1 = sum the outermost list, level 2 = sum each sublist, etc.
fn total_at_exact_level(
  expr: &Expr,
  n: usize,
) -> Result<Expr, InterpreterError> {
  if n == 0 {
    // Level 0 is the whole expression itself; nothing is summed.
    Ok(expr.clone())
  } else if n == 1 {
    // Sum at this level
    match total_parts(expr) {
      Some((_, items)) => total_sum_level1(items),
      None => Ok(expr.clone()),
    }
  } else {
    // Recurse into sublists, summing at the deeper level. The head is put back
    // so an exact level keeps the structure above it — with AllowedHeads -> All,
    // Total[f[1, g[2, 3]], {2}] is f[1, 5], not {1, 5}.
    match total_parts(expr) {
      Some((head, items)) => {
        let processed: Vec<Expr> = items
          .iter()
          .map(|item| total_at_exact_level(item, n - 1))
          .collect::<Result<Vec<_>, _>>()?;
        Ok(total_rebuild(head, processed))
      }
      None => Ok(expr.clone()),
    }
  }
}

/// Mean[list] - Arithmetic mean
/// For MixtureDistribution[{w1, …}, {d1, …}], combine a per-component quantity
/// `q(d_i)` (mean, PDF, CDF, …) into the weight-normalized sum
/// `Σ w_i q(d_i) / Σ w_i`. Returns None if the weights/components are malformed
/// or a component quantity can't be evaluated to a value (i.e. stays a
/// symbolic function call), so the caller leaves the whole thing unevaluated.
pub(crate) fn mixture_weighted_component_quantity(
  dargs: &[Expr],
  quantity: impl Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::List(weights) = &dargs[0] else {
    return Ok(None);
  };
  // Distribute the normalizing weight into every term — Σ (w_i/W) q(d_i) —
  // rather than dividing the summed numerator, so the result matches
  // wolframscript's form (e.g. `1/(2 Sqrt[2 Pi]) + …` instead of `(… )/2`).
  let inv_w = pow(plus(weights.to_vec()), Expr::Integer(-1));
  mixture_total(dargs, Some(&inv_w), quantity)
}

/// Σ s w_i q(d_i) for a mixture's arguments, with the factor `s`, if any, in
/// each term.
fn mixture_total(
  dargs: &[Expr],
  scale: Option<&Expr>,
  quantity: impl Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Option<Expr>, InterpreterError> {
  let (Expr::List(weights), Expr::List(dists)) = (&dargs[0], &dargs[1]) else {
    return Ok(None);
  };
  if weights.is_empty() || weights.len() != dists.len() {
    return Ok(None);
  }
  let mut terms: Vec<Expr> = Vec::with_capacity(weights.len());
  for (w, d) in weights.iter().zip(dists.iter()) {
    let q = quantity(d)?;
    // If the component quantity didn't resolve (still a Mean[…]/PDF[…] head),
    // bail so the mixture call stays unevaluated too.
    if matches!(&q, Expr::FunctionCall { name, .. }
      if name == "Mean" || name == "Variance" || name == "PDF" || name == "CDF")
    {
      return Ok(None);
    }
    let mut factors = vec![w.clone()];
    factors.extend(scale.cloned());
    factors.push(q);
    terms.push(times(factors));
  }
  let result = plus(terms);
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?))
}

/// Variance of MixtureDistribution via the law of total variance:
/// Var = Σ (w_i/W)(σ_i² + μ_i²) − (Σ (w_i/W) μ_i)².
fn mixture_variance(dargs: &[Expr]) -> Result<Option<Expr>, InterpreterError> {
  let (Expr::List(weights), Expr::List(dists)) = (&dargs[0], &dargs[1]) else {
    return Ok(None);
  };
  if weights.is_empty() || weights.len() != dists.len() {
    return Ok(None);
  }
  let resolved = |q: &Expr| {
    !matches!(q, Expr::FunctionCall { name, .. }
      if name == "Mean" || name == "Variance")
  };
  // Σ w_i (σ_i² + μ_i²) and Σ w_i μ_i.
  let mut ex2_terms: Vec<Expr> = Vec::with_capacity(weights.len());
  let mut mean_terms: Vec<Expr> = Vec::with_capacity(weights.len());
  for (w, d) in weights.iter().zip(dists.iter()) {
    let mu = mean_ast(std::slice::from_ref(d))?;
    let var = variance_ast(std::slice::from_ref(d))?;
    if !resolved(&mu) || !resolved(&var) {
      return Ok(None);
    }
    let mu2 = pow(mu.clone(), Expr::Integer(2));
    ex2_terms.push(times(vec![w.clone(), plus(vec![var, mu2])]));
    mean_terms.push(times(vec![w.clone(), mu]));
  }
  let w_total = plus(weights.to_vec());
  let inv_w = pow(w_total, Expr::Integer(-1));
  // E[X²] = (Σ w_i (σ_i²+μ_i²)) / W ; μ = (Σ w_i μ_i) / W.
  let ex2 = times(vec![plus(ex2_terms), inv_w.clone()]);
  let mean = times(vec![plus(mean_terms), inv_w]);
  let mean2 = pow(mean, Expr::Integer(2));
  let result = plus(vec![ex2, neg(mean2)]);
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?))
}

pub fn mean_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let [dist] = args
    && let Some(value) =
      crate::functions::math_ast::process_slices::moment(dist, false)
  {
    return Ok(value);
  }
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Mean expects exactly 1 argument".into(),
    ));
  }
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && let Some(r) =
      crate::functions::math_ast::extended_distributions::extended_property(
        "Mean", name, dargs, None,
      )
  {
    return r;
  }
  // Custom distributions: moments from Integrate / Sum of the pdf.
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "ProbabilityDistribution"
    && let Some((mean, _)) =
      crate::functions::math_ast::distributions::probability_distribution_mean_variance(dargs)?
  {
    return Ok(mean);
  }
  // A SparseArray argument is averaged over its dense form.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    return mean_ast(&[dense]);
  }
  // A ragged / mixed-depth list is not a rectangular array: emit ::rectt
  // and stay unevaluated rather than producing a bogus column-wise result.
  if let Some(uneval) = rectt_if_ragged("Mean", args) {
    return Ok(uneval);
  }
  match &args[0] {
    Expr::List(items) => {
      if items.is_empty() {
        return Ok(call1("Mean", Expr::List(vec![].into())));
      }
      // Try to compute exact integer sum first
      let mut int_sum: Option<i128> = Some(0);
      for item in items {
        match item {
          Expr::Integer(n) => {
            if let Some(s) = int_sum {
              int_sum = s.checked_add(*n);
            }
          }
          _ => {
            int_sum = None;
          }
        }
      }

      if let Some(sum) = int_sum {
        // All integers - return exact rational or integer
        let count = items.len() as i128;
        if sum % count == 0 {
          Ok(Expr::Integer(sum / count))
        } else {
          // Return as Rational
          let (num, denom) = rat_reduce(sum, count);
          Ok(call(
            "Rational",
            vec![Expr::Integer(num), Expr::Integer(denom)],
          ))
        }
      } else {
        // Check for list-of-lists (matrix) → compute column-wise mean
        if items.iter().all(|item| matches!(item, Expr::List(_))) {
          return mean_columnwise(items);
        }
        // A list of machine reals: wolframscript adds them left to right
        // and divides by the length — not Total's summation, which can
        // differ in the last bit (Mean[N[Range[10]/3]] is
        // 1.8333333333333333, Total[…]/10 1.8333333333333337).
        if items.iter().all(|item| matches!(item, Expr::Real(_))) {
          let mut sum = 0.0;
          for item in items {
            if let Expr::Real(x) = item {
              sum += x;
            }
          }
          // A sum past the machine range is taken by `Total` below, which
          // carries on with arbitrary-precision numbers.
          if sum.is_finite() {
            return Ok(Expr::Real(sum / items.len() as f64));
          }
        }
        // Compute as Total[list] / Length[list]. Total, not Plus[items...]:
        // Plus canonical-sorts its operands, changing the f64 summation
        // order for real entries (Mean[{23.1, 24.4, 21.8, 25.5}] must stay
        // exactly 23.7 like wolframscript's left-to-right Total).
        let sum_expr = call1("Total", Expr::List(items.clone()));
        let evaluated_sum = crate::evaluator::evaluate_expr_to_expr(&sum_expr)?;
        let n = items.len() as i128;
        // Mean divides a machine sum directly. Evaluating sum / n as a
        // symbolic quotient multiplies by the rounded reciprocal instead,
        // which can change the final bit for non-power-of-two lengths.
        if let Expr::Real(sum) = evaluated_sum {
          return Ok(Expr::Real(sum / n as f64));
        }
        // A rational sum folds to an exact rational (e.g. Mean[{1/4, 1/8}]
        // is 3/16, not the unevaluated quotient (3/8)/2)
        if let Some((num, den)) = expr_to_rational(&evaluated_sum)
          && let Some(full_den) = den.checked_mul(n)
        {
          return Ok(make_rational(num, full_den));
        }
        // Represent the mean as (sum) / n and evaluate it: a symbolic sum
        // like (a + b)/2 stays as-is (Plus does not distribute over Times),
        // while a Quantity sum collapses (Quantity[6, Meters]/2 →
        // Quantity[3, Meters]), matching wolframscript.
        crate::evaluator::evaluate_expr_to_expr(&div2(
          evaluated_sum,
          Expr::Integer(n),
        ))
      }
    }
    // Mean[ReliabilityDistribution[…]] = E[T] = Integrate[S(t), {t, 0,
    // Infinity}] for a nonnegative lifetime T with survival function S.
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "ReliabilityDistribution" => {
      if let Some(mean) = reliability_distribution_mean_exponential(dargs)? {
        return Ok(mean);
      }
      let t = id_expr("$WoxiReliabilityT$");
      match reliability_distribution_survival(dargs, &t)? {
        Some(s) => {
          let s = strip_nonneg_piecewise(&s, "$WoxiReliabilityT$");
          if let Some(mean) = reliability_mean_from_survival(&s, &t)? {
            Ok(mean)
          } else {
            crate::functions::calculus_ast::integrate_ast(&[
              s,
              Expr::List(vec![t, Expr::Integer(0), id_expr("Infinity")].into()),
            ])
          }
        }
        None => Ok(unevaluated("Mean", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if matches!(
      dist_name.as_str(),
      "NormalDistribution"
        | "UniformDistribution"
        | "ExponentialDistribution"
        | "ExpGammaDistribution"
        | "LogGammaDistribution"
        | "PoissonDistribution"
        | "PoissonConsulDistribution"
        | "SuzukiDistribution"
        | "MeixnerDistribution"
        | "BernoulliDistribution"
        | "SkellamDistribution"
        | "PolyaAeppliDistribution"
        | "BinomialDistribution"
        | "StableDistribution"
        | "GammaDistribution"
        | "ErlangDistribution"
        | "BetaDistribution"
        | "KumaraswamyDistribution"
        | "BatesDistribution"
        | "KDistribution"
        | "DavisDistribution"
        | "FisherZDistribution"
        | "PowerDistribution"
        | "PERTDistribution"
        | "StudentTDistribution"
        | "LogNormalDistribution"
        | "ChiDistribution"
        | "ChiSquareDistribution"
        | "ParetoDistribution"
        | "WeibullDistribution"
        | "FrechetDistribution"
        | "ExtremeValueDistribution"
        | "GompertzMakehamDistribution"
        | "HalfNormalDistribution"
        | "InverseGammaDistribution"
        | "HypoexponentialDistribution"
        | "CoxianDistribution"
        | "HyperexponentialDistribution"
        | "BeniniDistribution"
        | "HotellingTSquareDistribution"
        | "TukeyLambdaDistribution"
        | "TsallisQGaussianDistribution"
        | "VarianceGammaDistribution"
        | "HoytDistribution"
        | "CompoundPoissonDistribution"
        | "WakebyDistribution"
        | "VonMisesDistribution"
        | "InverseGaussianDistribution"
        | "LogisticDistribution"
        | "GeometricDistribution"
        | "LogSeriesDistribution"
        | "NakagamiDistribution"
        | "LogLogisticDistribution"
        | "CauchyDistribution"
        | "DiscreteUniformDistribution"
        | "LaplaceDistribution"
      | "SmoothKernelDistribution"
        | "RayleighDistribution"
        | "NegativeBinomialDistribution"
        | "ArcSinDistribution"
        | "PascalDistribution"
        | "DagumDistribution"
        | "HyperbolicDistribution"
        | "FRatioDistribution"
        | "NoncentralFRatioDistribution"
        | "UniformSumDistribution"
        | "BetaBinomialDistribution"
        | "BetaNegativeBinomialDistribution"
        | "BetaPrimeDistribution"
        | "NoncentralChiSquareDistribution"
        | "ExponentialPowerDistribution"
        | "RiceDistribution"
        | "MinStableDistribution"
        | "MaxStableDistribution"
        | "TriangularDistribution"
        | "MaxwellDistribution"
        | "MarchenkoPasturDistribution"
        | "WignerSemicircleDistribution"
        | "SechDistribution"
        | "BorelTannerDistribution"
        | "BenktanderGibratDistribution"
        | "GumbelDistribution"
        | "SkewNormalDistribution"
        | "ZipfDistribution"
        | "BenfordDistribution"
        | "BenktanderWeibullDistribution"
        | "SinghMaddalaDistribution"
        | "BirnbaumSaundersDistribution"
        | "LevyDistribution"
        | "LindleyDistribution"
        // Mean only: the symbolic Variance form factors as
        // (1 - ns/nt)*(-n + nt), but Woxi's Times canonicalization orders
        // those two factors the other way, diverging from wolframscript.
        | "HypergeometricDistribution"
        | "WaringYuleDistribution"
    ) =>
    {
      // Invalid parameters (e.g. BenktanderGibratDistribution[1, 2]) emit a
      // message and leave the call unevaluated, matching wolframscript;
      // they must not surface as an evaluation error.
      match distribution_mean_variance(dist_name, dargs) {
        Ok((mean, _)) => crate::evaluator::evaluate_expr_to_expr(&mean),
        Err(_) => Ok(unevaluated("Mean", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "JohnsonDistribution" => {
      match distribution_mean_variance(dist_name, dargs) {
        Ok((mean, _)) => crate::evaluator::evaluate_expr_to_expr(&mean),
        Err(_) => Ok(call(
          "Mean",
          vec![Expr::FunctionCall {
            name: dist_name.clone(),
            args: dargs.clone(),
          }],
        )),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if matches!(
      dist_name.as_str(),
      "TransformedDistribution"
        | "ParameterMixtureDistribution"
        | "OrderDistribution"
    ) =>
    {
      Ok(
        crate::functions::math_ast::derived_distributions::mean_and_variance(
          dist_name, dargs,
        )
        .map(|(mean, _)| mean)
        .filter(|m| !matches!(m, Expr::Identifier(n) if n == "Indeterminate"))
        .unwrap_or_else(|| unevaluated("Mean", args)),
      )
    }
    Expr::FunctionCall {
      name: dist_name, ..
    } if dist_name == "CensoredDistribution"
      && censored_mean_variance(&args[0])?.is_some() =>
    {
      Ok(
        censored_mean_variance(&args[0])?
          .expect("checked in the guard")
          .0,
      )
    }
    Expr::FunctionCall {
      name: dist_name, ..
    } if dist_name == "TruncatedDistribution"
      && truncated_mean_variance(&args[0])?.is_some() =>
    {
      Ok(
        truncated_mean_variance(&args[0])?
          .expect("checked in the guard")
          .0,
      )
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MixtureDistribution" && dargs.len() == 2 => {
      // Mean of a mixture is the weight-normalized average of the component
      // means: Σ w_i Mean[dist_i] / Σ w_i.
      let Expr::List(weights) = &dargs[0] else {
        return Ok(unevaluated("Mean", args));
      };
      match mixture_total(dargs, None, |d| mean_ast(std::slice::from_ref(d)))? {
        Some(total) => crate::evaluator::evaluate_expr_to_expr(&div2(
          total,
          plus(weights.to_vec()),
        )),
        None => Ok(unevaluated("Mean", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MultinomialDistribution" => {
      let (mean, _) = multinomial_mean_variance(dargs)?;
      Ok(mean)
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MultivariateHypergeometricDistribution" => {
      Ok(match multivariate_hypergeometric_mean_variance(dargs)? {
        Some((mean, _)) => mean,
        None => unevaluated("Mean", args),
      })
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MultivariateTDistribution" => {
      Ok(match multivariate_t_moment(dargs, "Mean")? {
        Some(value) => value,
        None => unevaluated("Mean", args),
      })
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "NegativeMultinomialDistribution" => {
      let (mean, _) = negative_multinomial_mean_variance(dargs)?;
      Ok(mean)
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "WishartMatrixDistribution" && dargs.len() == 2 => {
      // Invalid parameters have already emitted their message; the call
      // stays unevaluated.
      match wishart_mean_variance(dargs) {
        Ok((mean, _)) => Ok(mean),
        Err(_) => Ok(unevaluated("Mean", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "FirstPassageTimeDistribution" && dargs.len() == 2 => {
      match fptd_mean(dargs)? {
        Some(mean) => Ok(mean),
        None => Ok(unevaluated("Mean", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "StationaryDistribution" && dargs.len() == 1 => {
      // Mean of a Markov chain's stationary distribution: Σ k π_k.
      if let Expr::FunctionCall { name, args: mp } = &dargs[0]
        && name == "DiscreteMarkovProcess"
        && let Some(mean) = dmp_stationary_mean(mp)?
      {
        return Ok(mean);
      }
      Ok(unevaluated("Mean", args))
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "StandbyDistribution" && dargs.len() == 2 => {
      // Cold-standby lifetimes add, so component moments sum. (The
      // all-exponential case never reaches here — the constructor
      // rewrites it to HypoexponentialDistribution.)
      match standby_component_moments(dargs, mean_ast)? {
        Some(total) => Ok(total),
        None => Ok(unevaluated("Mean", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "DirichletDistribution" => {
      let (mean, _) = dirichlet_mean_variance(dargs)?;
      Ok(mean)
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MultivariatePoissonDistribution" => {
      let (mean, _) = multivariate_poisson_mean_variance(dargs)?;
      Ok(mean)
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "BinormalDistribution" => {
      // Mean[BinormalDistribution[{m1, m2}, …]] = {m1, m2}.
      match binormal_params(dargs) {
        Some((m1, m2, ..)) => Ok(Expr::List(vec![m1, m2].into())),
        None => Ok(unevaluated("Mean", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "QuantityDistribution" && dargs.len() == 2 => {
      // Mean[QuantityDistribution[dist, unit]] = Quantity[Mean[dist], unit]
      let inner_mean = mean_ast(&[dargs[0].clone()])?;
      Ok(call("Quantity", vec![inner_mean, dargs[1].clone()]))
    }
    Expr::Association(pairs) => {
      let values: Vec<Expr> = pairs.iter().map(|(_, v)| v.clone()).collect();
      mean_ast(&[Expr::List(values.into())])
    }
    // Random-process time slices delegate to their slice distribution.
    Expr::CurriedCall { func, args: targs } if targs.len() == 1 => {
      if let Expr::FunctionCall { name, args: dargs } = func.as_ref()
        && let Some(slice) = process_slice_distribution(name, dargs, &targs[0])
      {
        return mean_ast(&[slice]);
      }
      Ok(unevaluated("Mean", args))
    }
    _ => {
      emit_rectt_if_numeric("Mean", args);
      Ok(unevaluated("Mean", args))
    }
  }
}

/// The sum of a per-component moment (Mean or Variance) over the
/// components of StandbyDistribution[d1, {d2, …}]. Returns Ok(None) when
/// any component moment stays unevaluated, so the caller echoes the call.
fn standby_component_moments(
  dargs: &[Expr],
  moment: fn(&[Expr]) -> Result<Expr, InterpreterError>,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::List(rest) = &dargs[1] else {
    return Ok(None);
  };
  if rest.is_empty() {
    return Ok(None);
  }
  let mut components = vec![dargs[0].clone()];
  components.extend(rest.iter().cloned());
  let mut terms = Vec::with_capacity(components.len());
  for comp in &components {
    let m = moment(std::slice::from_ref(comp))?;
    // A moment that came back as the unevaluated call means the
    // component distribution is unsupported.
    if matches!(&m, Expr::FunctionCall { name, .. }
      if name == "Mean" || name == "Variance")
    {
      return Ok(None);
    }
    terms.push(m);
  }
  crate::evaluator::evaluate_expr_to_expr(&plus(terms)).map(Some)
}

/// Mean of columns in a list-of-lists (matrix)
fn mean_columnwise(rows: &[Expr]) -> Result<Expr, InterpreterError> {
  let row_vecs: Vec<&crate::ExprList> = rows
    .iter()
    .filter_map(|r| {
      if let Expr::List(items) = r {
        Some(items)
      } else {
        None
      }
    })
    .collect();
  if row_vecs.is_empty() {
    return Ok(call1("Mean", Expr::List(rows.to_vec().into())));
  }
  let ncols = row_vecs[0].len();
  let nrows = row_vecs.len();
  let mut col_means = Vec::new();
  for col in 0..ncols {
    let col_items: Vec<Expr> = row_vecs
      .iter()
      .map(|r| {
        if col < r.len() {
          r[col].clone()
        } else {
          Expr::Integer(0)
        }
      })
      .collect();
    let mean_result = mean_ast(&[Expr::List(col_items.into())])?;
    col_means.push(mean_result);
  }
  let _ = nrows; // used indirectly through mean_ast
  Ok(Expr::List(col_means.into()))
}

/// Variance[list] - Sample variance (unbiased, divides by n-1)
/// Variance[{1, 2, 3}] => 1
/// Variance[{1.0, 2.0, 3.0}] => 1.0
/// Whether `e` is a machine number, which makes anything computed from it
/// inexact. A Rational or a symbol keeps a statistic exact, so the two must
/// not be lumped together as "not an Integer".
fn is_inexact_number(e: &Expr) -> bool {
  matches!(e, Expr::Real(_) | Expr::BigFloat(..))
}

/// Whether a matrix has rows, but no columns (or an array of a higher rank
/// no elements).
pub(crate) fn holds_only_empty_rows(rows: &[Expr]) -> bool {
  !rows.is_empty()
    && rows.iter().all(|row| {
      matches!(row, Expr::List(items)
        if items.is_empty() || holds_only_empty_rows(items))
    })
}

/// The variance of `JohnsonDistribution["SU", g, d, m, s]`.
fn johnson_su_variance(g: &Expr, d: &Expr, s: &Expr) -> Expr {
  let int = Expr::Integer;
  let exp = |e: Expr| pow2(const_expr("E"), e);
  let twice = div2(times2(int(2), g.clone()), d.clone());
  let spread = pow2(d.clone(), int(-2));
  let last = div2(
    plus2(int(1), times(vec![int(4), d.clone(), g.clone()])),
    pow2(d.clone(), int(2)),
  );
  div2(
    times(vec![
      plus2(int(-1), exp(spread.clone())),
      plus(vec![
        exp(spread),
        times2(int(2), exp(twice.clone())),
        exp(last),
      ]),
      pow2(s.clone(), int(2)),
    ]),
    times2(int(4), exp(twice)),
  )
}

pub fn variance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let [dist] = args
    && let Some(value) =
      crate::functions::math_ast::process_slices::moment(dist, true)
  {
    return Ok(value);
  }
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Variance expects exactly 1 argument".into(),
    ));
  }
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && let Some(r) =
      crate::functions::math_ast::extended_distributions::extended_property(
        "Variance", name, dargs, None,
      )
  {
    return r;
  }
  // Custom distributions: moments from Integrate / Sum of the pdf.
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "ProbabilityDistribution"
    && let Some((_, variance)) =
      crate::functions::math_ast::distributions::probability_distribution_mean_variance(dargs)?
  {
    return Ok(variance);
  }
  // A SparseArray argument is handled via its dense form.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    return variance_ast(&[dense]);
  }
  if let Some(uneval) = rectt_if_ragged("Variance", args) {
    return Ok(uneval);
  }
  if let Some((_, variance)) = truncated_mean_variance(&args[0])? {
    return Ok(variance);
  }
  if let Some((_, variance)) = censored_mean_variance(&args[0])? {
    return Ok(variance);
  }
  match &args[0] {
    Expr::List(items) => {
      if items.len() < 2 || holds_only_empty_rows(items) {
        // A single-element list triggers the shlen message, but an empty
        // list returns unevaluated silently (matching wolframscript).
        if !items.is_empty() {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "Variance::shlen: The argument ",
            &args[0],
            " should have at least two elements.",
          ));
        }
        return Ok(call1("Variance", args[0].clone()));
      }
      // Try all-integer exact path (Integer and BigInteger). Computed in
      // BigInt so the squared deviations don't overflow i128.
      let mut all_int = true;
      let mut int_vals: Vec<BigInt> = Vec::new();
      let mut has_real = false;
      for item in items {
        match item {
          Expr::Integer(n) => int_vals.push(BigInt::from(*n)),
          Expr::BigInteger(n) => int_vals.push(n.clone()),
          Expr::Real(_) => {
            all_int = false;
            has_real = true;
            break;
          }
          _ => {
            all_int = false;
            break;
          }
        }
      }
      if all_int && !int_vals.is_empty() {
        // Exact: Variance = Sum[(xi - mean)^2] / (n-1)
        // = (n * Sum[xi^2] - (Sum[xi])^2) / (n * (n-1))
        let n = BigInt::from(int_vals.len() as i128);
        let sum: BigInt = int_vals.iter().sum();
        let sum_sq: BigInt = int_vals.iter().map(|x| x * x).sum();
        let numer = &n * &sum_sq - &sum * &sum;
        let denom = &n * (&n - BigInt::from(1));
        return Ok(make_rational_expr(&numer, &denom));
      }
      let _ = has_real;
      if !all_int {
        // Machine numbers make the variance inexact; a Rational or a symbol
        // keeps it exact, so only the former takes the float path — and its
        // result stays a Real even when it lands on a whole number.
        if items.iter().any(is_inexact_number) {
          let mut vals = Vec::new();
          let mut all_numeric = true;
          for item in items {
            if let Some(v) = expr_to_num(item) {
              vals.push(v);
            } else {
              all_numeric = false;
              break;
            }
          }
          if all_numeric && !vals.is_empty() {
            let n = vals.len() as f64;
            let mean = vals.iter().sum::<f64>() / n;
            let var =
              vals.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
            // Squares past the machine range are left to the general path,
            // whose arithmetic carries on with arbitrary-precision numbers.
            if var.is_finite() {
              return Ok(Expr::Real(var));
            }
          }
        }
        // Check for list-of-lists → compute column-wise
        if items.iter().all(|item| matches!(item, Expr::List(_))) {
          return variance_columnwise(items);
        }
        // Symbolic/complex path: compute Variance = Sum[Abs[xi - mean]^2] / (n-1)
        return variance_symbolic(items);
      }
      Ok(unevaluated("Variance", args))
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if matches!(
      dist_name.as_str(),
      "NormalDistribution"
        | "UniformDistribution"
        | "ExponentialDistribution"
        | "ExpGammaDistribution"
        | "LogGammaDistribution"
        | "PoissonDistribution"
        | "PoissonConsulDistribution"
        | "SuzukiDistribution"
        | "MeixnerDistribution"
        | "BernoulliDistribution"
        | "SkellamDistribution"
        | "PolyaAeppliDistribution"
        | "BinomialDistribution"
        | "StableDistribution"
        | "GammaDistribution"
        | "ErlangDistribution"
        | "BetaDistribution"
        | "KumaraswamyDistribution"
        | "BatesDistribution"
        | "KDistribution"
        | "DavisDistribution"
        | "FisherZDistribution"
        | "PowerDistribution"
        | "PERTDistribution"
        | "HypergeometricDistribution"
        | "StudentTDistribution"
        | "LogNormalDistribution"
        | "ChiDistribution"
        | "ChiSquareDistribution"
        | "ParetoDistribution"
        | "WeibullDistribution"
        | "FrechetDistribution"
        | "ExtremeValueDistribution"
        | "GompertzMakehamDistribution"
        | "HalfNormalDistribution"
        | "HypoexponentialDistribution"
        | "CoxianDistribution"
        | "HyperexponentialDistribution"
        | "BeniniDistribution"
        | "HotellingTSquareDistribution"
        | "TukeyLambdaDistribution"
        | "TsallisQGaussianDistribution"
        | "VarianceGammaDistribution"
        | "HoytDistribution"
        | "CompoundPoissonDistribution"
        | "WakebyDistribution"
        | "InverseGammaDistribution"
        | "InverseGaussianDistribution"
        | "LogisticDistribution"
        | "GeometricDistribution"
        | "LogSeriesDistribution"
        | "WaringYuleDistribution"
        | "NakagamiDistribution"
        | "LogLogisticDistribution"
        | "CauchyDistribution"
        | "DiscreteUniformDistribution"
        | "LaplaceDistribution"
        | "SmoothKernelDistribution"
        | "RayleighDistribution"
        | "NegativeBinomialDistribution"
        | "ArcSinDistribution"
        | "PascalDistribution"
        | "DagumDistribution"
        | "HyperbolicDistribution"
        | "FRatioDistribution"
        | "NoncentralFRatioDistribution"
        | "UniformSumDistribution"
        | "BetaBinomialDistribution"
        | "BetaNegativeBinomialDistribution"
        | "BetaPrimeDistribution"
        | "NoncentralChiSquareDistribution"
        | "ExponentialPowerDistribution"
        | "RiceDistribution"
        | "MinStableDistribution"
        | "MaxStableDistribution"
        | "TriangularDistribution"
        | "MaxwellDistribution"
        | "MarchenkoPasturDistribution"
        | "WignerSemicircleDistribution"
        | "SechDistribution"
        | "BorelTannerDistribution"
        | "BenktanderGibratDistribution"
        | "GumbelDistribution"
        | "SkewNormalDistribution"
        | "ZipfDistribution"
        | "BenfordDistribution"
        | "BenktanderWeibullDistribution"
        | "SinghMaddalaDistribution"
        | "BirnbaumSaundersDistribution"
        | "LevyDistribution"
        | "LindleyDistribution"
    ) =>
    {
      // Invalid parameters emit a message and leave the call unevaluated
      // (matching wolframscript), never an evaluation error.
      match distribution_mean_variance(dist_name, dargs) {
        Ok((_, variance)) => crate::evaluator::evaluate_expr_to_expr(&variance),
        Err(_) => Ok(unevaluated("Variance", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if matches!(
      dist_name.as_str(),
      "TransformedDistribution"
        | "ParameterMixtureDistribution"
        | "OrderDistribution"
    ) =>
    {
      Ok(
        crate::functions::math_ast::derived_distributions::mean_and_variance(
          dist_name, dargs,
        )
        .map(|(_, variance)| variance)
        .filter(|v| !matches!(v, Expr::Identifier(n) if n == "Indeterminate"))
        .unwrap_or_else(|| unevaluated("Variance", args)),
      )
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "JohnsonDistribution" => {
      if let [Expr::String(kind), g, d, _, s] = &dargs[..]
        && kind == "SU"
        && distribution_mean_variance(dist_name, dargs).is_ok()
      {
        return crate::evaluator::evaluate_expr_to_expr(&johnson_su_variance(
          g, d, s,
        ));
      }
      match distribution_mean_variance(dist_name, dargs) {
        Ok((_, variance)) => crate::evaluator::evaluate_expr_to_expr(&variance),
        Err(_) => Ok(call1(
          "Variance",
          Expr::FunctionCall {
            name: dist_name.clone(),
            args: dargs.clone(),
          },
        )),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MixtureDistribution" && dargs.len() == 2 => {
      // Law of total variance for a mixture:
      //   Var = Σ (w_i/W)(σ_i² + μ_i²) − (Σ (w_i/W) μ_i)²
      match mixture_variance(dargs)? {
        Some(v) => Ok(v),
        None => Ok(unevaluated("Variance", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MultinomialDistribution" => {
      let (_, variance) = multinomial_mean_variance(dargs)?;
      Ok(variance)
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MultivariateHypergeometricDistribution" => {
      Ok(match multivariate_hypergeometric_mean_variance(dargs)? {
        Some((_, variance)) => variance,
        None => unevaluated("Variance", args),
      })
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MultivariateTDistribution" => {
      Ok(match multivariate_t_moment(dargs, "Variance")? {
        Some(value) => value,
        None => unevaluated("Variance", args),
      })
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "NegativeMultinomialDistribution" => {
      let (_, variance) = negative_multinomial_mean_variance(dargs)?;
      Ok(variance)
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "WishartMatrixDistribution" && dargs.len() == 2 => {
      // Invalid parameters have already emitted their message; the call
      // stays unevaluated.
      match wishart_mean_variance(dargs) {
        Ok((_, variance)) => Ok(variance),
        Err(_) => Ok(unevaluated("Variance", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "FirstPassageTimeDistribution" && dargs.len() == 2 => {
      match fptd_variance(dargs)? {
        Some(variance) => Ok(variance),
        None => Ok(unevaluated("Variance", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "StandbyDistribution" && dargs.len() == 2 => {
      // Independent lifetimes add, so variances sum too.
      match standby_component_moments(dargs, variance_ast)? {
        Some(total) => Ok(total),
        None => Ok(unevaluated("Variance", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "DirichletDistribution" => {
      let (_, variance) = dirichlet_mean_variance(dargs)?;
      Ok(variance)
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "MultivariatePoissonDistribution" => {
      let (_, variance) = multivariate_poisson_mean_variance(dargs)?;
      Ok(variance)
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "BinormalDistribution" => {
      // Variance[BinormalDistribution[…, {s1, s2}, …]] = {s1^2, s2^2}.
      match binormal_params(dargs) {
        Some((_, _, s1, s2, _)) => {
          let sq = |s: Expr| pow2(s, Expr::Integer(2));
          crate::evaluator::evaluate_expr_to_expr(&Expr::List(
            vec![sq(s1), sq(s2)].into(),
          ))
        }
        None => Ok(unevaluated("Variance", args)),
      }
    }
    Expr::FunctionCall {
      name: dist_name,
      args: dargs,
    } if dist_name == "QuantityDistribution" && dargs.len() == 2 => {
      // Variance[QuantityDistribution[dist, unit]] = Quantity[Variance[dist], unit^2]
      let inner_var = variance_ast(&[dargs[0].clone()])?;
      let unit_sq = pow2(dargs[1].clone(), Expr::Integer(2));
      Ok(call("Quantity", vec![inner_var, unit_sq]))
    }
    // Random-process time slices delegate to their slice distribution.
    Expr::CurriedCall { func, args: targs } if targs.len() == 1 => {
      if let Expr::FunctionCall { name, args: dargs } = func.as_ref()
        && let Some(slice) = process_slice_distribution(name, dargs, &targs[0])
      {
        return variance_ast(&[slice]);
      }
      Ok(unevaluated("Variance", args))
    }
    _ => {
      emit_rectt_if_numeric("Variance", args);
      Ok(unevaluated("Variance", args))
    }
  }
}

/// Compute variance symbolically
fn variance_symbolic(items: &[Expr]) -> Result<Expr, InterpreterError> {
  let n = items.len();
  if n < 2 {
    return Err(InterpreterError::EvaluationError(
      "Variance: need at least 2 elements".into(),
    ));
  }
  // Variance[list] == Covariance[list, list], so reuse the symbolic covariance
  // closed form. It uses the Conjugate-based deviation product and matches
  // wolframscript's canonical output exactly — the factored
  // `((a - b)*(Conjugate[a] - Conjugate[b]))/2` for n == 2 and the expanded
  // `sum_i (n*x_i - sum x)*Conjugate[x_i] / (n*(n-1))` for n >= 3. (The earlier
  // `Sum[Abs[xi - mean]^2]/(n-1)` form was value-correct but left unsimplified
  // and used Abs[]^2 instead of z*Conjugate[z], diverging from wolframscript.)
  symbolic_covariance(items, items)
}

/// Variance of columns in a list-of-lists (matrix)
fn variance_columnwise(rows: &[Expr]) -> Result<Expr, InterpreterError> {
  let row_vecs: Vec<&crate::ExprList> = rows
    .iter()
    .filter_map(|r| {
      if let Expr::List(items) = r {
        Some(items)
      } else {
        None
      }
    })
    .collect();
  if row_vecs.is_empty() {
    return Ok(call1("Variance", Expr::List(rows.to_vec().into())));
  }
  let ncols = row_vecs[0].len();
  let mut col_vars = Vec::new();
  for col in 0..ncols {
    let col_items: Vec<Expr> = row_vecs
      .iter()
      .map(|r| {
        if col < r.len() {
          r[col].clone()
        } else {
          Expr::Integer(0)
        }
      })
      .collect();
    let var_result = variance_ast(&[Expr::List(col_items.into())])?;
    col_vars.push(var_result);
  }
  Ok(Expr::List(col_vars.into()))
}

/// StandardDeviation[list] - Sample standard deviation (Sqrt of Variance)
/// StandardDeviation[{1, 2, 3}] => 1
/// StandardDeviation[{1.0, 2.0, 3.0}] => 1.0
pub fn standard_deviation_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "StandardDeviation expects exactly 1 argument".into(),
    ));
  }
  // A SparseArray argument is handled via its dense form.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    return standard_deviation_ast(&[dense]);
  }
  if let Some(uneval) = rectt_if_ragged("StandardDeviation", args) {
    return Ok(uneval);
  }
  // Emit the StandardDeviation::shlen warning directly when the list has
  // fewer than two elements, instead of falling through to Variance's
  // warning. A single-element list triggers the message; an empty list
  // returns unevaluated silently (matching wolframscript).
  if let Expr::List(items) = &args[0]
    && (items.len() < 2 || holds_only_empty_rows(items))
  {
    if !items.is_empty() {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "StandardDeviation::shlen: The argument ",
        &args[0],
        " should have at least two elements.",
      ));
    }
    return Ok(unevaluated("StandardDeviation", args));
  }
  // A numeric scalar isn't a rectangular array: emit StandardDeviation::rectt
  // directly and stay unevaluated, rather than delegating to Variance below
  // (which would emit Variance::rectt instead).
  if crate::functions::predicate_ast::is_numeric_q(&args[0]) {
    emit_rectt_if_numeric("StandardDeviation", args);
    return Ok(unevaluated("StandardDeviation", args));
  }
  // StandardDeviation[BinormalDistribution[…, {s1, s2}, …]] = {s1, s2}. Return
  // the sigmas directly rather than Sqrt[s1^2], which Woxi cannot reduce for a
  // symbolic sigma of unknown sign.
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "BinormalDistribution"
    && let Some((_, _, s1, s2, _)) = binormal_params(dargs)
  {
    return Ok(Expr::List(vec![s1, s2].into()));
  }
  // For list-of-lists, the variance returns a list of column variances
  let var = variance_ast(args)?;
  // If variance returned unevaluated (e.g. for too-few elements), return unevaluated too
  if let Expr::FunctionCall { name, .. } = &var
    && name == "Variance"
  {
    return Ok(unevaluated("StandardDeviation", args));
  }
  match &var {
    Expr::List(items) => {
      // Apply Sqrt to each element
      let mut results = Vec::new();
      for item in items {
        results.push(sqrt_ast(std::slice::from_ref(item))?);
      }
      Ok(Expr::List(results.into()))
    }
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::Identifier(_)
    | Expr::FunctionCall { .. }
    | Expr::BinaryOp { .. } => {
      let is_dist = is_distribution_arg(&args[0]);
      // A Piecewise variance (StudentT/Pareto/FRatio, ...) takes the square
      // root branch-by-branch: Sqrt[Piecewise[{{v, c}}, d]] threads into
      // Piecewise[{{Sqrt[v], c}}, Sqrt[d]], matching wolframscript.
      if let Some(threaded) = thread_sqrt_into_piecewise(&var, is_dist)? {
        return Ok(threaded);
      }
      // For distribution arguments, extract even negative power factors from
      // the variance. Distribution parameters are always positive, so
      // Sqrt[a * p^(-2)] = Sqrt[a] / p (no Abs needed).
      // E.g. Variance = n*(1-p)/p^2 → SD = Sqrt[n*(1-p)] / p
      if is_dist && let Some(result) = try_sqrt_extract_denom_factors(&var)? {
        // Evaluate so a residual radical coefficient folds, e.g.
        // (b-a)*1/(2 Sqrt[6]) -> (b-a)/(2 Sqrt[6]).
        return crate::evaluator::evaluate_expr_to_expr(&result);
      }
      sqrt_ast(std::slice::from_ref(&var))
    }
    _ => {
      emit_rectt_if_numeric("StandardDeviation", args);
      Ok(unevaluated("StandardDeviation", args))
    }
  }
}

/// Check if expr is a distribution function call.
fn is_distribution_arg(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, .. }
  if matches!(name.as_str(),
    "NormalDistribution"
      | "UniformDistribution"
      | "ExponentialDistribution"
      | "PoissonDistribution"
      | "PoissonConsulDistribution"
      | "SuzukiDistribution"
      | "MeixnerDistribution"
      | "BernoulliDistribution"
      | "SkellamDistribution"
      | "PolyaAeppliDistribution"
      | "GammaDistribution"
      | "ErlangDistribution"
      | "BetaDistribution"
      | "KumaraswamyDistribution"
      | "PowerDistribution"
      | "PERTDistribution"
      | "StudentTDistribution"
      | "LogNormalDistribution"
      | "ChiDistribution"
      | "ChiSquareDistribution"
      | "ParetoDistribution"
      | "WeibullDistribution"
      | "GeometricDistribution"
      | "LogSeriesDistribution"
      | "NakagamiDistribution"
      | "LogLogisticDistribution"
      | "CauchyDistribution"
      | "DiscreteUniformDistribution"
      | "LaplaceDistribution"
      | "SmoothKernelDistribution"
      | "RayleighDistribution"
      | "NegativeBinomialDistribution"
      | "ArcSinDistribution"
      | "PascalDistribution"
      | "DagumDistribution"
      | "HyperbolicDistribution"
      | "NoncentralFRatioDistribution"
      | "UniformSumDistribution"
      | "BetaBinomialDistribution"
      | "BetaNegativeBinomialDistribution"
      | "BetaPrimeDistribution"
      | "NoncentralChiSquareDistribution"
      | "ExponentialPowerDistribution"
      | "RiceDistribution"
      | "MinStableDistribution"
      | "MaxStableDistribution"
      | "TriangularDistribution"
      | "MaxwellDistribution"
      | "MarchenkoPasturDistribution"
      | "WignerSemicircleDistribution"
      | "SechDistribution"
      | "BorelTannerDistribution"
      | "BenktanderGibratDistribution"
      | "GumbelDistribution"
      | "SkewNormalDistribution"
      | "ZipfDistribution"
      | "BenfordDistribution"
      | "BenktanderWeibullDistribution"
      | "SinghMaddalaDistribution"
      | "BinomialDistribution"
      | "JohnsonDistribution"
      | "BirnbaumSaundersDistribution"
  ))
}

/// Try to extract even power factors from a product and split the Sqrt.
/// Positive even powers come out of the radical into the numerator, negative
/// even powers into the denominator. Because this is only used for distribution
/// variances (whose parameters are positive), `Sqrt[x^2] = x` with no `Abs`.
/// E.g. `Sqrt[n*(1-p)*p^(-2)] → Sqrt[n*(1-p)]/p` and `Sqrt[sigma^2] → sigma`.
/// Returns None if there are no extractable factors.
/// Square root of a single (distribution) value: extract even-power factors
/// when `is_dist`, otherwise plain Sqrt.
fn sqrt_of_value(v: &Expr, is_dist: bool) -> Result<Expr, InterpreterError> {
  if is_dist && let Some(r) = try_sqrt_extract_denom_factors(v)? {
    return crate::evaluator::evaluate_expr_to_expr(&r);
  }
  sqrt_ast(std::slice::from_ref(v))
}

/// If `var` is a `Piecewise[{{v1, c1}, ...}, default]`, return the StandardDeviation
/// as `Piecewise[{{Sqrt[v1], c1}, ...}, Sqrt[default]]` (square root threaded
/// into every branch). Returns None for any other shape.
fn thread_sqrt_into_piecewise(
  var: &Expr,
  is_dist: bool,
) -> Result<Option<Expr>, InterpreterError> {
  let Expr::FunctionCall { name, args } = var else {
    return Ok(None);
  };
  if name != "Piecewise" || args.is_empty() {
    return Ok(None);
  }
  let Expr::List(pairs) = &args[0] else {
    return Ok(None);
  };
  let mut new_pairs: Vec<Expr> = Vec::with_capacity(pairs.len());
  for pair in pairs {
    let Expr::List(vc) = pair else {
      return Ok(None);
    };
    if vc.len() != 2 {
      return Ok(None);
    }
    let new_val = sqrt_of_value(&vc[0], is_dist)?;
    new_pairs.push(Expr::List(vec![new_val, vc[1].clone()].into()));
  }
  let default = if args.len() >= 2 {
    args[1].clone()
  } else {
    Expr::Integer(0)
  };
  let new_default = sqrt_of_value(&default, is_dist)?;
  let result =
    call("Piecewise", vec![Expr::List(new_pairs.into()), new_default]);
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?))
}

fn try_sqrt_extract_denom_factors(
  var: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::functions::polynomial_ast::{
    build_product, collect_multiplicative_factors,
  };
  // Build `base^half`, collapsing the exponent to a bare base when half == 1.
  let power_or_base = |base: Expr, half: i128| -> Expr {
    if half == 1 {
      base
    } else {
      pow2(base, Expr::Integer(half))
    }
  };

  let factors = collect_multiplicative_factors(var);
  // Factors that stay under the radical.
  let mut numerator_factors: Vec<Expr> = Vec::new();
  // Even powers pulled out of the radical, by sign of the original exponent.
  let mut pulled_numerator_factors: Vec<Expr> = Vec::new();
  let mut denominator_factors: Vec<Expr> = Vec::new();

  for f in &factors {
    // Normalize a factor to (base, exponent) when it is an integer power.
    let as_power: Option<(&Expr, i128)> = match f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left: base,
        right: exp,
      } => match exp.as_ref() {
        Expr::Integer(n) => Some((base.as_ref(), *n)),
        _ => None,
      },
      Expr::FunctionCall {
        name: pname,
        args: pargs,
      } if pname == "Power" && pargs.len() == 2 => match &pargs[1] {
        Expr::Integer(n) => Some((&pargs[0], *n)),
        _ => None,
      },
      _ => None,
    };

    match as_power {
      // x^(2n), n > 0: pull x^n out into the numerator.
      Some((base, n)) if n > 0 && n % 2 == 0 => {
        pulled_numerator_factors.push(power_or_base(base.clone(), n / 2));
      }
      // x^(-2n), n > 0: pull x^n out into the denominator.
      Some((base, n)) if n < 0 && n % 2 == 0 => {
        denominator_factors.push(power_or_base(base.clone(), -n / 2));
      }
      _ => numerator_factors.push(f.clone()),
    }
  }

  if denominator_factors.is_empty() && pulled_numerator_factors.is_empty() {
    return Ok(None);
  }

  let num_expr = if numerator_factors.is_empty() {
    Expr::Integer(1)
  } else if numerator_factors.len() == 1 {
    numerator_factors.remove(0)
  } else {
    build_product(numerator_factors)
  };

  let sqrt_num = sqrt_ast(&[num_expr])?;

  // Combine the pulled-out numerator factors with the residual radical.
  let numerator = if pulled_numerator_factors.is_empty() {
    sqrt_num
  } else {
    let pulled = if pulled_numerator_factors.len() == 1 {
      pulled_numerator_factors.remove(0)
    } else {
      build_product(pulled_numerator_factors)
    };
    // Drop a trivial Sqrt[1] = 1 factor.
    if matches!(sqrt_num, Expr::Integer(1)) {
      pulled
    } else {
      build_product(vec![pulled, sqrt_num])
    }
  };

  if denominator_factors.is_empty() {
    return Ok(Some(numerator));
  }

  let denom_expr = if denominator_factors.len() == 1 {
    denominator_factors.remove(0)
  } else {
    build_product(denominator_factors)
  };

  Ok(Some(div2(numerator, denom_expr)))
}

/// GeometricMean[list] - Geometric mean: (product of elements)^(1/n)
/// GeometricMean[{2, 8}] => 4
/// GeometricMean[{1.0, 2.0, 3.0}] => 1.8171205928321397
pub fn geometric_mean_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "GeometricMean expects exactly 1 argument".into(),
    ));
  }
  // A SparseArray argument is handled via its dense form.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    return geometric_mean_ast(&[dense]);
  }
  // A number or a ragged list is no rectangular array.
  if crate::functions::predicate_ast::is_numeric_q(&args[0])
    && !matches!(&args[0], Expr::List(_))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "GeometricMean::rectt: Rectangular array expected at position 1 in ",
      &unevaluated("GeometricMean", args),
      ".",
    ));
    return Ok(unevaluated("GeometricMean", args));
  }
  if let Some(held) = rectt_if_ragged("GeometricMean", args) {
    return Ok(held);
  }
  match &args[0] {
    Expr::List(items) => {
      // An empty list stays unevaluated (matching wolframscript) rather than
      // raising an error.
      if items.is_empty() {
        return Ok(unevaluated("GeometricMean", args));
      }
      // List-of-lists (matrix) → column-wise geometric mean.
      if items.iter().all(|item| matches!(item, Expr::List(_))) {
        return geometric_mean_columnwise(items);
      }
      let n = items.len() as i128;
      let has_real = items
        .iter()
        .any(|i| matches!(i, Expr::Real(_) | Expr::BigFloat(_, _)));
      // Exact path: if all elements are exact (integers or rationals),
      // compute product symbolically and return Power[product, 1/n]
      if !has_real && let Ok(ref prod) = times_ast(items) {
        let exponent = make_rational(1, n);
        return power_two(prod, &exponent);
      }
      // Float path
      let mut vals = Vec::new();
      for item in items {
        if let Some(v) = try_eval_to_f64(item) {
          vals.push(v);
        } else {
          return Ok(unevaluated("GeometricMean", args));
        }
      }
      let n_f = vals.len() as f64;
      let product: f64 = vals.iter().product();
      // A long list of samples under/overflows the running product (10^7
      // uniform reals multiply to 0.); average the logarithms instead.
      let result = if product.is_normal() || vals.iter().any(|v| *v <= 0.0) {
        product.powf(1.0 / n_f)
      } else {
        (vals.iter().map(|v| v.ln()).sum::<f64>() / n_f).exp()
      };
      // A Real element makes the result inexact even when it is a whole number
      // (GeometricMean[{4., 9}] = 6., not 6); num_to_expr would collapse it.
      Ok(if has_real {
        Expr::Real(result)
      } else {
        num_to_expr(result)
      })
    }
    _ => Ok(unevaluated("GeometricMean", args)),
  }
}

/// Column-wise GeometricMean for a list-of-lists (matrix) input.
fn geometric_mean_columnwise(rows: &[Expr]) -> Result<Expr, InterpreterError> {
  let row_vecs: Vec<&crate::ExprList> = rows
    .iter()
    .filter_map(|r| {
      if let Expr::List(items) = r {
        Some(items)
      } else {
        None
      }
    })
    .collect();
  if row_vecs.is_empty() {
    return Ok(call1("GeometricMean", Expr::List(rows.to_vec().into())));
  }
  let ncols = row_vecs[0].len();
  let mut col_means = Vec::with_capacity(ncols);
  for col in 0..ncols {
    let col_items: Vec<Expr> = row_vecs
      .iter()
      .map(|r| {
        if col < r.len() {
          r[col].clone()
        } else {
          Expr::Integer(0)
        }
      })
      .collect();
    col_means.push(geometric_mean_ast(&[Expr::List(col_items.into())])?);
  }
  Ok(Expr::List(col_means.into()))
}

/// HarmonicMean[list] - Harmonic mean: n / Sum[1/xi]
/// HarmonicMean[{1, 2, 3}] => 18/11
/// HarmonicMean[{1.0, 2.0, 3.0}] => 1.6363636363636365
pub fn harmonic_mean_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "HarmonicMean expects exactly 1 argument".into(),
    ));
  }
  // A SparseArray argument is handled via its dense form.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    return harmonic_mean_ast(&[dense]);
  }
  // The data is a nonempty vector or matrix.
  let vector_or_matrix = match &args[0] {
    Expr::List(items) if !items.is_empty() => {
      items.iter().all(|i| !matches!(i, Expr::List(_)))
        || (items.iter().all(|i| matches!(i, Expr::List(_)))
          && is_rectangular_array(&args[0]))
    }
    _ => false,
  };
  if !vector_or_matrix {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "HarmonicMean::vecmat1: Argument ",
      &args[0],
      " is neither a nonempty vector nor a nonempty matrix.",
    ));
    return Ok(unevaluated("HarmonicMean", args));
  }
  match &args[0] {
    Expr::List(items) => {
      // An empty list stays unevaluated (matching wolframscript).
      if items.is_empty() {
        return Ok(unevaluated("HarmonicMean", args));
      }
      // Try all-integer exact path using rational arithmetic
      let mut all_int = true;
      let mut int_vals: Vec<i128> = Vec::new();
      let mut has_real = false;
      for item in items {
        match item {
          Expr::Integer(n) => {
            // A zero element makes 1/x infinite, so the harmonic mean is 0.
            if *n == 0 {
              return Ok(Expr::Integer(0));
            }
            int_vals.push(*n);
          }
          Expr::Real(_) => {
            all_int = false;
            has_real = true;
            break;
          }
          _ => {
            all_int = false;
            break;
          }
        }
      }
      if all_int && !int_vals.is_empty() {
        // HarmonicMean = n / Sum[1/xi]
        // = n / (Sum[product/xi] / product)
        // = n * product / Sum[product/xi]
        // Use rational sum: Sum[1/xi] = numer/denom
        let n = int_vals.len() as i128;
        let mut sum_numer: i128 = 0;
        let mut sum_denom: i128 = 1;
        for &x in &int_vals {
          // Add 1/x to sum_numer/sum_denom
          // a/b + 1/x = (a*x + b) / (b*x)
          sum_numer = sum_numer * x + sum_denom;
          sum_denom *= x;
          // Simplify to avoid overflow
          (sum_numer, sum_denom) = rat_reduce(sum_numer, sum_denom);
        }
        // HarmonicMean = n / (sum_numer/sum_denom) = n * sum_denom / sum_numer
        let result_numer = n * sum_denom;
        let result_denom = sum_numer;
        return Ok(make_rational(result_numer, result_denom));
      }
      if has_real {
        // Float path
        let mut vals = Vec::new();
        for item in items {
          if let Some(v) = expr_to_num(item) {
            // A zero element gives an exact harmonic mean of 0.
            if v == 0.0 {
              return Ok(Expr::Integer(0));
            }
            vals.push(v);
          } else {
            return Ok(unevaluated("HarmonicMean", args));
          }
        }
        let n = vals.len() as f64;
        let sum_recip: f64 = vals.iter().map(|x| 1.0 / x).sum();
        return Ok(Expr::Real(n / sum_recip));
      }
      // List-of-lists (matrix) → column-wise harmonic mean.
      if items.iter().all(|item| matches!(item, Expr::List(_))) {
        return harmonic_mean_columnwise(items);
      }
      // Symbolic / mixed path: build n / Plus[1/x1, ..., 1/xn] and let
      // the evaluator simplify it. The output formatter renders 1/x as
      // x^(-1), which matches wolframscript's display form.
      harmonic_mean_symbolic(items)
    }
    _ => Ok(unevaluated("HarmonicMean", args)),
  }
}

/// HarmonicMean for symbolic or mixed numeric+symbolic lists:
/// builds `n / Plus[1/x1, ..., 1/xn]` and evaluates it. A single-element
/// list collapses to the element itself.
fn harmonic_mean_symbolic(items: &[Expr]) -> Result<Expr, InterpreterError> {
  if items.len() == 1 {
    return Ok(items[0].clone());
  }
  let recips: Vec<Expr> = items
    .iter()
    .map(|x| div2(Expr::Integer(1), x.clone()))
    .collect();
  let sum = crate::evaluator::evaluate_expr_to_expr(&plus(recips))?;
  let n = items.len() as i128;
  crate::evaluator::evaluate_expr_to_expr(&div2(Expr::Integer(n), sum))
}

/// Column-wise HarmonicMean for a list-of-lists (matrix) input.
fn harmonic_mean_columnwise(rows: &[Expr]) -> Result<Expr, InterpreterError> {
  let row_vecs: Vec<&crate::ExprList> = rows
    .iter()
    .filter_map(|r| {
      if let Expr::List(items) = r {
        Some(items)
      } else {
        None
      }
    })
    .collect();
  if row_vecs.is_empty() {
    return Ok(call1("HarmonicMean", Expr::List(rows.to_vec().into())));
  }
  let ncols = row_vecs[0].len();
  let mut col_means = Vec::with_capacity(ncols);
  for col in 0..ncols {
    let col_items: Vec<Expr> = row_vecs
      .iter()
      .map(|r| {
        if col < r.len() {
          r[col].clone()
        } else {
          Expr::Integer(0)
        }
      })
      .collect();
    col_means.push(harmonic_mean_ast(&[Expr::List(col_items.into())])?);
  }
  Ok(Expr::List(col_means.into()))
}

/// ContraharmonicMean[list] / ContraharmonicMean[list, p] — the Lehmer mean
/// `Total[list^p] / Total[list^(p-1)]` (default `p = 2`). With the default it
/// reduces to the usual contraharmonic mean `Total[list^2] / Total[list]`. The
/// element-wise Power and the columnwise Total handle nested lists, exact
/// rationals, reals, and symbolic entries uniformly.
pub fn contraharmonic_mean_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("ContraharmonicMean", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }
  // The first argument must be a non-empty list.
  match &args[0] {
    Expr::List(items) if !items.is_empty() => {}
    _ => return unevaluated(),
  }
  let list = &args[0];
  let p = if args.len() == 2 {
    // The exponent must be a scalar, not a list.
    if matches!(&args[1], Expr::List(_)) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ContraharmonicMean::scalar: Argument ",
        &args[1],
        " at position 2 is not a scalar.",
      ));
      return unevaluated();
    }
    args[1].clone()
  } else {
    Expr::Integer(2)
  };

  use crate::evaluator::evaluate_function_call_ast;
  let p_minus_1 =
    evaluate_function_call_ast("Subtract", &[p.clone(), Expr::Integer(1)])?;
  let numerator = evaluate_function_call_ast(
    "Total",
    &[evaluate_function_call_ast("Power", &[list.clone(), p])?],
  )?;
  let denominator = evaluate_function_call_ast(
    "Total",
    &[evaluate_function_call_ast(
      "Power",
      &[list.clone(), p_minus_1],
    )?],
  )?;
  evaluate_function_call_ast("Divide", &[numerator, denominator])
}

/// AbsoluteCorrelation[v1, v2] = Mean[v1 * Conjugate[v2]] — the uncentered
/// (second-moment) correlation of two equal-length vectors. The single-argument
/// form is AbsoluteCorrelation[v, v]. Mismatched lengths emit
/// AbsoluteCorrelation::vctmat. (The matrix form is left unevaluated.)
pub fn absolute_correlation_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  use crate::evaluator::evaluate_function_call_ast;
  let unevaluated = || Ok(unevaluated("AbsoluteCorrelation", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }
  // Single-argument form: AbsoluteCorrelation[v] == AbsoluteCorrelation[v, v].
  if args.len() == 1 {
    let result = absolute_correlation_ast(&[args[0].clone(), args[0].clone()])?;
    if matches!(&result, Expr::FunctionCall { name, .. } if name == "AbsoluteCorrelation")
    {
      return unevaluated();
    }
    return Ok(result);
  }

  let (Expr::List(xs), Expr::List(ys)) = (&args[0], &args[1]) else {
    return unevaluated();
  };

  // Matrix form: with two n×p / n×q matrices (rows are observations), the
  // result is the p×q matrix whose (i, j) entry is the mean over observations
  // of column_i times Conjugate[column_j], i.e. (Transpose[m1] . Conjugate[m2])
  // / n. AbsoluteCorrelation[m] uses m2 = m. Reuse Transpose/Dot/Conjugate so
  // the scalar division threads over the matrix.
  let xs_is_matrix =
    !xs.is_empty() && xs.iter().all(|e| matches!(e, Expr::List(_)));
  let ys_is_matrix =
    !ys.is_empty() && ys.iter().all(|e| matches!(e, Expr::List(_)));
  if xs_is_matrix && ys_is_matrix {
    if xs.len() != ys.len()
      || args.iter().any(crate::functions::calculus_ast::is_ragged)
    {
      crate::emit_message(
        "AbsoluteCorrelation::vctmat: The arguments to AbsoluteCorrelation are not a pair of vectors or a pair of matrices of equal length.",
      );
      return unevaluated();
    }
    let n = xs.len();
    let transpose_m1 =
      evaluate_function_call_ast("Transpose", &[args[0].clone()])?;
    let conj_m2 = evaluate_function_call_ast("Conjugate", &[args[1].clone()])?;
    let dot = evaluate_function_call_ast("Dot", &[transpose_m1, conj_m2])?;
    // Divide each entry directly by n rather than letting `matrix/n`
    // canonicalize to Times[matrix, 1/n]: the latter multiplies floats by the
    // rounded reciprocal and double-rounds, so a float entry would diverge from
    // wolframscript in the last ULP. A per-entry Divide matches it exactly.
    let n_expr = Expr::Integer(n as i128);
    if let Expr::List(rows) = &dot {
      let mut out_rows = Vec::with_capacity(rows.len());
      for row in rows {
        if let Expr::List(cells) = row {
          let mut out_cells = Vec::with_capacity(cells.len());
          for c in cells {
            out_cells.push(evaluate_function_call_ast(
              "Divide",
              &[c.clone(), n_expr.clone()],
            )?);
          }
          out_rows.push(Expr::List(out_cells.into()));
        } else {
          out_rows.push(evaluate_function_call_ast(
            "Divide",
            &[row.clone(), n_expr.clone()],
          )?);
        }
      }
      return Ok(Expr::List(out_rows.into()));
    }
    return evaluate_function_call_ast("Divide", &[dot, n_expr]);
  }
  // A pure vector pair has no nested lists at all; anything else (one matrix
  // and one vector, or ragged data) is an invalid argument pair.
  if xs.iter().any(|e| matches!(e, Expr::List(_)))
    || ys.iter().any(|e| matches!(e, Expr::List(_)))
  {
    crate::emit_message(
      "AbsoluteCorrelation::vctmat: The arguments to AbsoluteCorrelation are not a pair of vectors or a pair of matrices of equal length.",
    );
    return unevaluated();
  }
  if xs.is_empty() || xs.len() != ys.len() {
    crate::emit_message(
      "AbsoluteCorrelation::vctmat: The arguments to AbsoluteCorrelation are not a pair of vectors or a pair of matrices of equal length.",
    );
    return unevaluated();
  }

  // Σ x_i * Conjugate[y_i], divided by the length.
  let n = xs.len();
  let mut terms = Vec::with_capacity(n);
  for (x, y) in xs.iter().zip(ys.iter()) {
    let conj_y =
      evaluate_function_call_ast("Conjugate", std::slice::from_ref(y))?;
    terms.push(evaluate_function_call_ast("Times", &[x.clone(), conj_y])?);
  }
  let total = evaluate_function_call_ast("Plus", &terms)?;
  evaluate_function_call_ast("Divide", &[total, Expr::Integer(n as i128)])
}

/// Sample covariance of two equal-length scalar lists, computed symbolically
/// as `Sum[(x_i - meanx)*Conjugate[y_i - meany]] / (n - 1)`. The Conjugate on
/// the second argument matches Wolfram's (Hermitian) convention; for real data
/// it evaluates away. Works for both numeric and symbolic entries.
fn covariance_pair(xs: &[Expr], ys: &[Expr]) -> Result<Expr, InterpreterError> {
  if let (Some(xv), Some(yv)) =
    (machine_real_values(xs), machine_real_values(ys))
  {
    let (mx, my) = (machine_real_mean(&xv), machine_real_mean(&yv));
    let terms = xv
      .iter()
      .zip(&yv)
      .map(|(x, y)| (x - mx) * (y - my))
      .collect::<Vec<f64>>();
    if let Some(sum) = machine_real_plus(&terms) {
      return machine_real_quotient(sum, xv.len() - 1);
    }
  }
  let mean_x = mean_ast(&[Expr::List(xs.to_vec().into())])?;
  let mean_y = mean_ast(&[Expr::List(ys.to_vec().into())])?;

  let n = xs.len();
  let mut terms = Vec::with_capacity(n);
  for (x, y) in xs.iter().zip(ys.iter()) {
    let dx = minus2(x.clone(), mean_x.clone());
    let dy = minus2(y.clone(), mean_y.clone());
    let conj_dy = call1("Conjugate", dy);
    let product = times2(dx, conj_dy);
    let val = crate::evaluator::evaluate_expr_to_expr(&product)?;
    terms.push(val);
  }

  let sum_expr = plus(terms);
  let sum_val = crate::evaluator::evaluate_expr_to_expr(&sum_expr)?;
  let result = div2(sum_val, Expr::Integer((n - 1) as i128));
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// True when every entry of the list is a numeric scalar.
fn all_numeric_scalars(items: &[Expr]) -> bool {
  items.iter().all(|e| expr_to_num(e).is_some())
}

/// Symbolic covariance of two equal-length vectors, in wolframscript's
/// canonical form. The mean of `ys` drops out because the `xs`-deviations sum
/// to zero, so the result is `sum_i (n*x_i - sum x) * Conjugate[y_i]`
/// over `n*(n-1)`. For `n == 2` wolframscript factors this as
/// `((x0 - x1)*(Conjugate[y0] - Conjugate[y1]))/2`, so build that shape
/// directly; for `n >= 3` the expanded sum already matches.
fn symbolic_covariance(
  xs: &[Expr],
  ys: &[Expr],
) -> Result<Expr, InterpreterError> {
  let n = xs.len();
  let conj = |e: &Expr| call1("Conjugate", e.clone());
  let result = if n == 2 {
    let dx = minus2(xs[0].clone(), xs[1].clone());
    let dy = minus2(conj(&ys[0]), conj(&ys[1]));
    div2(times2(dx, dy), Expr::Integer(2))
  } else {
    let sum_x = unevaluated("Plus", xs);
    let mut terms = Vec::with_capacity(n);
    for (x, y) in xs.iter().zip(ys.iter()) {
      let coeff =
        minus2(times2(Expr::Integer(n as i128), x.clone()), sum_x.clone());
      terms.push(times2(coeff, conj(y)));
    }
    div2(plus(terms), Expr::Integer((n * (n - 1)) as i128))
  };
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// Covariance of two equal-length vectors: an exact numeric result when both
/// are numeric, otherwise the symbolic closed form.
fn covariance_two(xs: &[Expr], ys: &[Expr]) -> Result<Expr, InterpreterError> {
  if all_numeric_scalars(xs) && all_numeric_scalars(ys) {
    covariance_pair(xs, ys)
  } else {
    symbolic_covariance(xs, ys)
  }
}

/// Covariance[list1, list2] - sample covariance of two equal-length lists.
/// Covariance[matrix] - covariance matrix of the columns of an n×p matrix.
/// Report two data sets that are not lists of the same length. (A
/// distribution or a time series is a call and has rules of its own.)
fn refuse_unpaired_data(name: &str, args: &[Expr]) -> bool {
  let unpaired = match args {
    [Expr::List(a), Expr::List(b)] => {
      let ragged = |rows: &[Expr]| {
        rows.windows(2).any(|w| match (&w[0], &w[1]) {
          (Expr::List(x), Expr::List(y)) => x.len() != y.len(),
          _ => false,
        })
      };
      a.len() != b.len() || ragged(a) || ragged(b)
    }
    [a, b] => ![a, b]
      .iter()
      .any(|e| matches!(e, Expr::FunctionCall { .. })),
    _ => false,
  };
  if unpaired {
    crate::emit_message(&format!(
      "{name}::vctmat: The arguments to {name} are not a pair of vectors or a \
       pair of matrices of equal length."
    ));
  }
  unpaired
}

pub fn covariance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("Covariance", args));
  // Independent components do not covary.
  if let [dist] = args
    && let Some(components) = independent_components(dist)
  {
    let variances = components
      .iter()
      .map(|c| variance_ast(std::slice::from_ref(c)))
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_function_call_ast(
      "DiagonalMatrix",
      &[Expr::List(variances.into())],
    );
  }

  // Data needs two elements at least (shlen), and two data sets the same
  // length (vctmat).
  match args {
    [data]
      if !matches!(data, Expr::FunctionCall { .. })
        && !matches!(data, Expr::List(items) if items.len() >= 2) =>
    {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "Covariance::shlen: The argument ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(data),
        crate::syntax::MessagePiece::Text(
          " should have at least two elements.".to_string(),
        ),
      ]));
      return unevaluated();
    }
    [_, _] if refuse_unpaired_data("Covariance", args) => {
      return unevaluated();
    }
    _ => {}
  }

  // Covariance[DirichletDistribution[{α1, …}]] is the k×k moment matrix.
  if args.len() == 1
    && let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "DirichletDistribution"
  {
    return dirichlet_covariance(dargs);
  }

  if let [Expr::FunctionCall { name, args: dargs }] = args
    && name == "MultivariateTDistribution"
  {
    return Ok(match multivariate_t_moment(dargs, "Covariance")? {
      Some(value) => value,
      None => unevaluated()?,
    });
  }

  // Covariance[MultivariateHypergeometricDistribution[n, {m1, …}]] with M
  // the sum of the mi: n (M - n) (M mi - mi^2)/((M - 1) M^2) on the diagonal
  // and -n (M - n) mi mj/((M - 1) M^2) off it.
  if let [Expr::FunctionCall { name, args: dargs }] = args
    && name == "MultivariateHypergeometricDistribution"
    && let [n, Expr::List(sizes)] = &dargs[..]
    && !sizes.is_empty()
  {
    let total = plus(sizes.to_vec());
    let entry = |i: usize, j: usize| {
      let product = times2(sizes[i].clone(), sizes[j].clone());
      let part = if i == j {
        plus2(times2(total.clone(), sizes[i].clone()), neg(product))
      } else {
        neg(product)
      };
      crate::evaluator::evaluate_expr_to_expr(&div2(
        times(vec![n.clone(), plus2(total.clone(), neg(n.clone())), part]),
        times2(
          plus2(Expr::Integer(-1), total.clone()),
          pow2(total.clone(), Expr::Integer(2)),
        ),
      ))
    };
    return (0..sizes.len())
      .map(|i| {
        (0..sizes.len())
          .map(|j| entry(i, j))
          .collect::<Result<Vec<_>, _>>()
          .map(|row| Expr::List(row.into()))
      })
      .collect::<Result<Vec<_>, _>>()
      .map(|rows| Expr::List(rows.into()));
  }

  // Covariance[MultivariatePoissonDistribution[μ, {μ1, …}]]: the common
  // term μ is every off-diagonal entry, μ + μi the diagonal.
  // Covariance[MultinomialDistribution[n, {p1, …}]]: n (pi - pi^2) on the
  // diagonal and -n pi pj off it.
  if args.len() == 1
    && let Expr::FunctionCall { name, args: dargs } = &args[0]
    && matches!(
      name.as_str(),
      "MultivariatePoissonDistribution" | "MultinomialDistribution"
    )
    && dargs.len() == 2
    && let Expr::List(params) = &dargs[1]
    && !params.is_empty()
  {
    let poisson = name == "MultivariatePoissonDistribution";
    let common = &dargs[0];
    let entry = |i: usize, j: usize| -> Expr {
      match (poisson, i == j) {
        (true, true) => plus2(common.clone(), params[i].clone()),
        (true, false) => common.clone(),
        (false, true) => times2(
          common.clone(),
          plus2(
            params[i].clone(),
            neg(pow2(params[i].clone(), Expr::Integer(2))),
          ),
        ),
        (false, false) => times(vec![
          Expr::Integer(-1),
          common.clone(),
          params[i].clone(),
          params[j].clone(),
        ]),
      }
    };
    let k = params.len();
    let matrix = Expr::List(
      (0..k)
        .map(|i| Expr::List((0..k).map(|j| entry(i, j)).collect()))
        .collect(),
    );
    return crate::evaluator::evaluate_expr_to_expr(&matrix);
  }

  // Covariance[NegativeMultinomialDistribution[n, {p1, …}]] is the k×k
  // covariance matrix.
  if args.len() == 1
    && let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "NegativeMultinomialDistribution"
  {
    return negative_multinomial_covariance(dargs);
  }

  // Covariance[BinormalDistribution[…, {s1, s2}, rho]] is the 2×2 covariance
  // matrix {{s1^2, rho s1 s2}, {rho s1 s2, s2^2}}.
  if args.len() == 1
    && let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "BinormalDistribution"
    && let Some((_, _, s1, s2, rho)) = binormal_params(dargs)
  {
    let sq = |s: Expr| pow2(s, Expr::Integer(2));
    let off = times2(rho, times2(s1.clone(), s2.clone()));
    let matrix = Expr::List(
      vec![
        Expr::List(vec![sq(s1.clone()), off.clone()].into()),
        Expr::List(vec![off, sq(s2)].into()),
      ]
      .into(),
    );
    return crate::evaluator::evaluate_expr_to_expr(&matrix);
  }

  // Single-argument matrix form: covariance matrix of the columns.
  if args.len() == 1 {
    let Expr::List(rows) = &args[0] else {
      return unevaluated();
    };
    if rows.len() < 2 {
      return unevaluated();
    }
    // A flat vector is one variable, so its covariance is its variance
    // (covariance of the variable with itself).
    if rows.iter().all(|r| !matches!(r, Expr::List(_))) {
      return covariance_two(rows, rows);
    }
    let Some(cols) = transpose_rows(rows) else {
      return unevaluated();
    };
    // Build the symmetric p×p covariance matrix.
    let mut matrix_rows = Vec::with_capacity(cols.len());
    for ci in &cols {
      let mut row = Vec::with_capacity(cols.len());
      for cj in &cols {
        row.push(covariance_two(ci, cj)?);
      }
      matrix_rows.push(Expr::List(row.into()));
    }
    return Ok(Expr::List(matrix_rows.into()));
  }

  if args.len() != 2 {
    return unevaluated();
  }

  // Two-matrix cross-covariance: with two n×p / n×q data matrices (rows are
  // observations) the result is the p×q matrix whose (i, j) entry is the sample
  // covariance of column i of m1 with column j of m2.
  if let (Expr::List(m1), Expr::List(m2)) = (&args[0], &args[1])
    && m1.len() == m2.len()
    && m1.len() >= 2
    && m1.iter().all(|r| matches!(r, Expr::List(_)))
    && m2.iter().all(|r| matches!(r, Expr::List(_)))
  {
    let (Some(cols1), Some(cols2)) = (transpose_rows(m1), transpose_rows(m2))
    else {
      return unevaluated();
    };
    let mut matrix_rows = Vec::with_capacity(cols1.len());
    for ci in &cols1 {
      let mut row = Vec::with_capacity(cols2.len());
      for cj in &cols2 {
        row.push(covariance_two(ci, cj)?);
      }
      matrix_rows.push(Expr::List(row.into()));
    }
    return Ok(Expr::List(matrix_rows.into()));
  }

  let (xs, ys) = match (&args[0], &args[1]) {
    (Expr::List(xs), Expr::List(ys))
      if xs.len() == ys.len()
        && xs.len() >= 2
        && xs.iter().all(|e| !matches!(e, Expr::List(_)))
        && ys.iter().all(|e| !matches!(e, Expr::List(_))) =>
    {
      (xs, ys)
    }
    _ => return unevaluated(),
  };
  covariance_two(xs, ys)
}

/// Transpose a rectangular `rows` of `Expr::List` rows into a Vec of columns.
/// Returns None when rows are ragged.
fn transpose_rows(rows: &[Expr]) -> Option<Vec<Vec<Expr>>> {
  let row_vecs: Vec<&crate::ExprList> = rows
    .iter()
    .filter_map(|r| {
      if let Expr::List(items) = r {
        Some(items)
      } else {
        None
      }
    })
    .collect();
  if row_vecs.len() != rows.len() {
    return None;
  }
  let ncols = row_vecs[0].len();
  if row_vecs.iter().any(|r| r.len() != ncols) {
    return None;
  }
  let mut cols: Vec<Vec<Expr>> = vec![Vec::with_capacity(rows.len()); ncols];
  for r in row_vecs {
    for (i, cell) in r.iter().enumerate() {
      cols[i].push(cell.clone());
    }
  }
  Some(cols)
}

/// Correlation[list1, list2] - Pearson correlation coefficient
/// Average ranks (1-based) of a numeric list. Tied values share the mean of
/// the positions they occupy, so ranks stay exact (Integer or Rational).
/// Returns `None` if any element is non-numeric.
fn average_ranks(items: &[Expr]) -> Option<Vec<Expr>> {
  let n = items.len();
  let vals: Vec<f64> =
    items.iter().map(try_eval_to_f64).collect::<Option<_>>()?;
  let mut order: Vec<usize> = (0..n).collect();
  order.sort_by(|&a, &b| {
    vals[a]
      .partial_cmp(&vals[b])
      .unwrap_or(std::cmp::Ordering::Equal)
  });
  let mut ranks = vec![Expr::Integer(0); n];
  let mut i = 0;
  while i < n {
    let mut j = i;
    while j + 1 < n && vals[order[j + 1]] == vals[order[i]] {
      j += 1;
    }
    // Positions i+1 ..= j+1 (1-based); shared rank = mean of positions.
    let count = (j - i + 1) as i128;
    let sum_pos: i128 = ((i as i128 + 1)..=(j as i128 + 1)).sum();
    let rank = make_rational(sum_pos, count);
    for &idx in &order[i..=j] {
      ranks[idx] = rank.clone();
    }
    i = j + 1;
  }
  Some(ranks)
}

/// SpearmanRho[v1, v2] — Spearman rank-correlation coefficient: the Pearson
/// correlation of the average-rank vectors of the two equal-length numeric
/// lists. Mismatched lengths or non-numeric vectors emit the `::rctneqln`
/// message and stay unevaluated.
pub fn spearman_rho_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("SpearmanRho", args));
  let rctneqln = || {
    crate::emit_message(
      "SpearmanRho::rctneqln: The arguments to SpearmanRho are not a pair of vectors or matrices of equal length.",
    );
    unevaluated()
  };
  if args.len() != 2 {
    return unevaluated();
  }
  let (x, y) = match (&args[0], &args[1]) {
    (Expr::List(x), Expr::List(y)) if x.len() == y.len() && x.len() >= 2 => {
      (x, y)
    }
    _ => return rctneqln(),
  };
  let (Some(rx), Some(ry)) = (average_ranks(x), average_ranks(y)) else {
    return rctneqln();
  };
  let constant = |ranks: &[Expr]| {
    ranks
      .iter()
      .all(|r| crate::evaluator::pattern_matching::expr_equal(r, &ranks[0]))
  };
  if constant(&rx) || constant(&ry) {
    crate::emit_message(
      "SpearmanRho::zrvr: The input data has zero variance. The statistic \
       cannot be computed.",
    );
    return Ok(id_expr("Indeterminate"));
  }
  crate::evaluator::evaluate_function_call_ast(
    "Correlation",
    &[Expr::List(rx.into()), Expr::List(ry.into())],
  )
}

/// Sizes of the groups of equal values in `vals`.
fn tie_group_sizes(vals: &[f64]) -> Vec<i128> {
  let mut sorted = vals.to_vec();
  sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
  let mut sizes = Vec::new();
  let mut i = 0;
  while i < sorted.len() {
    let mut j = i;
    while j + 1 < sorted.len() && sorted[j + 1] == sorted[i] {
      j += 1;
    }
    sizes.push((j - i + 1) as i128);
    i = j + 1;
  }
  sizes
}

/// KendallTauTest[v1, v2] and KendallTauTest[v1, v2, "PValue"] — two-sided
/// p-value of the hypothesis that the paired samples are uncorrelated, from
/// the normal approximation of the concordance statistic C - D with the usual
/// correction for ties.
pub fn kendall_tau_test_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("KendallTauTest", args));
  if args.len() < 2 || args.len() > 3 {
    return unevaluated();
  }
  // A property is named by a string (or a list of strings): a symbol such
  // as `PValue` is not one (`KendallTauTest::invprp`).
  if let Some(prop) = args.get(2) {
    let names: Option<Vec<&str>> = match prop {
      Expr::String(s) => Some(vec![s.as_str()]),
      Expr::List(items) => items
        .iter()
        .map(|it| match it {
          Expr::String(s) => Some(s.as_str()),
          _ => None,
        })
        .collect(),
      _ => None,
    };
    let Some(names) = names else {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("KendallTauTest::invprp: The argument ".to_string()),
crate::syntax::MessagePiece::Expr(prop),
crate::syntax::MessagePiece::Text(" is not a valid property. Specify \"Properties\" to obtain a list of valid properties.".to_string()),
]));
      return unevaluated();
    };
    if names
      .iter()
      .any(|n| !matches!(*n, "PValue" | "TestStatistic"))
    {
      return unevaluated();
    }
    let base = kendall_tau_test_ast(&args[..2])?;
    if !matches!(base, Expr::Real(_)) {
      return unevaluated();
    }
    let value = |n: &str| -> Result<Expr, InterpreterError> {
      if n == "PValue" {
        Ok(base.clone())
      } else {
        kendall_tau_ast(&args[..2])
      }
    };
    return match prop {
      Expr::List(_) => Ok(Expr::List(
        names
          .iter()
          .map(|n| value(n))
          .collect::<Result<Vec<_>, _>>()?
          .into(),
      )),
      _ => value(names[0]),
    };
  }
  let (Expr::List(x), Expr::List(y)) = (&args[0], &args[1]) else {
    return unevaluated();
  };
  if x.len() != y.len() || x.len() < 2 {
    return unevaluated();
  }
  let (Some(xf), Some(yf)) = (
    x.iter().map(try_eval_to_f64).collect::<Option<Vec<f64>>>(),
    y.iter().map(try_eval_to_f64).collect::<Option<Vec<f64>>>(),
  ) else {
    return unevaluated();
  };
  let n = xf.len() as f64;
  let mut s = 0i64;
  for i in 0..xf.len() {
    for j in (i + 1)..xf.len() {
      let sx = (xf[j] - xf[i]).partial_cmp(&0.0);
      let sy = (yf[j] - yf[i]).partial_cmp(&0.0);
      if let (Some(sx), Some(sy)) = (sx, sy) {
        s += sx as i64 * sy as i64;
      }
    }
  }
  let moment = |sizes: &[i128], f: &dyn Fn(f64) -> f64| -> f64 {
    sizes.iter().map(|&t| f(t as f64)).sum()
  };
  let (tx, ty) = (tie_group_sizes(&xf), tie_group_sizes(&yf));
  let v0 = n * (n - 1.0) * (2.0 * n + 5.0);
  let vt = moment(&tx, &|t| t * (t - 1.0) * (2.0 * t + 5.0));
  let vu = moment(&ty, &|t| t * (t - 1.0) * (2.0 * t + 5.0));
  let t1 = moment(&tx, &|t| t * (t - 1.0));
  let u1 = moment(&ty, &|t| t * (t - 1.0));
  let t2 = moment(&tx, &|t| t * (t - 1.0) * (t - 2.0));
  let u2 = moment(&ty, &|t| t * (t - 1.0) * (t - 2.0));
  let mut var = (v0 - vt - vu) / 18.0 + t1 * u1 / (2.0 * n * (n - 1.0));
  if n > 2.0 {
    var += t2 * u2 / (9.0 * n * (n - 1.0) * (n - 2.0));
  }
  if var <= 0.0 {
    return unevaluated();
  }
  let z = s as f64 / var.sqrt();
  Ok(Expr::Real(super::numeric_utils::erfc_f64(
    z.abs() / std::f64::consts::SQRT_2,
  )))
}

/// KendallTau[v1, v2] — Kendall's rank-correlation coefficient τ_b for two
/// equal-length numeric vectors. Defined as
///   τ_b = (C - D) / Sqrt[(n0 - n1)(n0 - n2)]
/// where C and D are the counts of concordant and discordant pairs, n0 =
/// n(n-1)/2 is the total number of pairs, and n1, n2 are the tie corrections
/// Σ t(t-1)/2 over the groups of equal values in v1 and v2 respectively.
/// Exact (integer/rational) inputs yield an exact result; machine-real inputs
/// yield a machine-real result. Constant data (zero variance in either vector)
/// emits `KendallTau::zrvr` and returns Indeterminate.
pub fn kendall_tau_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("KendallTau", args));
  let rctneqln = || {
    crate::emit_message(
      "KendallTau::rctneqln: The arguments to KendallTau are not a pair of vectors or matrices of equal length.",
    );
    unevaluated()
  };
  if args.len() != 2 {
    return unevaluated();
  }
  let (x, y) = match (&args[0], &args[1]) {
    (Expr::List(x), Expr::List(y)) if x.len() == y.len() && x.len() >= 2 => {
      (x, y)
    }
    _ => return rctneqln(),
  };
  let (Some(xf), Some(yf)) = (
    x.iter().map(try_eval_to_f64).collect::<Option<Vec<f64>>>(),
    y.iter().map(try_eval_to_f64).collect::<Option<Vec<f64>>>(),
  ) else {
    return rctneqln();
  };
  let n = x.len();
  // Numerator: Σ_{i<j} sign(x_j - x_i) · sign(y_j - y_i) = C - D.
  let mut num: i128 = 0;
  for i in 0..n {
    for j in (i + 1)..n {
      let sx = (xf[j] - xf[i]).partial_cmp(&0.0);
      let sy = (yf[j] - yf[i]).partial_cmp(&0.0);
      if let (Some(sx), Some(sy)) = (sx, sy) {
        use std::cmp::Ordering::{Equal, Greater, Less};
        let sxi = match sx {
          Greater => 1i128,
          Less => -1,
          Equal => 0,
        };
        let syi = match sy {
          Greater => 1i128,
          Less => -1,
          Equal => 0,
        };
        num += sxi * syi;
      }
    }
  }
  // Tie correction Σ t(t-1)/2 over groups of equal values.
  let tie_sum = |vals: &[f64]| -> i128 {
    tie_group_sizes(vals).iter().map(|t| t * (t - 1) / 2).sum()
  };
  let n0 = (n as i128) * (n as i128 - 1) / 2;
  let n1 = tie_sum(&xf);
  let n2 = tie_sum(&yf);
  let denom_sq = (n0 - n1) * (n0 - n2);
  if denom_sq == 0 {
    crate::emit_message(
      "KendallTau::zrvr: The input data has zero variance. The statistic cannot be computed.",
    );
    return Ok(id_expr("Indeterminate"));
  }
  // Machine-real inputs give a machine-real result; otherwise stay exact.
  let is_real = x
    .iter()
    .chain(y.iter())
    .any(|e| matches!(e, Expr::Real(_) | Expr::BigFloat(_, _)));
  if is_real {
    return Ok(Expr::Real(num as f64 / (denom_sq as f64).sqrt()));
  }
  let expr = div(Expr::Integer(num), call1("Sqrt", Expr::Integer(denom_sq)));
  crate::evaluator::evaluate_expr_to_expr(&expr)
}

/// HoeffdingD[v1, v2] — Hoeffding's dependence statistic D, computed with
/// mid-ranks and the φ = 1/2 tie convention (Hollander & Wolfe):
///   D1 = Σ (Qi-1)(Qi-2),  D2 = Σ (Ri-1)(Ri-2)(Si-1)(Si-2),
///   D3 = Σ (Ri-2)(Si-2)(Qi-1),
///   D  = 30 ((n-2)(n-3) D1 + D2 - 2(n-2) D3) / (n(n-1)(n-2)(n-3)(n-4)).
/// Exact input gives an exact rational; machine reals give a Real. A single
/// n×k matrix gives the k×k matrix of column-pairwise D values, and two
/// matrices give the cross matrix. Lists shorter than 5 emit `::dtlnth`;
/// length mismatches and non-numeric data emit `::rctneqln`.
pub fn hoeffding_d_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("HoeffdingD", args));
  let rctneqln = || {
    crate::emit_message(
      "HoeffdingD::rctneqln: The arguments to HoeffdingD are not a pair of vectors or matrices of equal length.",
    );
    unevaluated()
  };
  let dtlnth = |pos: usize, arg: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "HoeffdingD::dtlnth: The argument ",
      arg,
      &format!(" at position {pos} is expected to have length greater than 5."),
    ));
    unevaluated()
  };

  // The two mid-rank/bivariate-rank statistics scale to integers: mid-ranks
  // are halves (×2) and the bivariate ranks Q are quarters (×4), so all
  // three sums are integers at a combined factor of 16.
  fn pair_d(xf: &[f64], yf: &[f64], exact: bool) -> Expr {
    let n = xf.len();
    let rank2 = |v: &[f64]| -> Vec<i128> {
      v.iter()
        .map(|&a| {
          let less = v.iter().filter(|&&b| b < a).count() as i128;
          let eq = v.iter().filter(|&&b| b == a).count() as i128; // incl. self
          2 * less + eq + 1
        })
        .collect()
    };
    let r2 = rank2(xf);
    let s2 = rank2(yf);
    // 2φ ∈ {2 (less), 1 (tie), 0 (greater)}; Q×4 = 4 + Σ (2φx)(2φy).
    let phi2 =
      |a: f64, b: f64| -> i128 { if a < b { 2 } else { i128::from(a == b) } };
    let q4: Vec<i128> = (0..n)
      .map(|i| {
        4 + (0..n)
          .filter(|&j| j != i)
          .map(|j| phi2(xf[j], xf[i]) * phi2(yf[j], yf[i]))
          .sum::<i128>()
      })
      .collect();
    let mut d1: i128 = 0;
    let mut d2: i128 = 0;
    let mut d3: i128 = 0;
    for i in 0..n {
      d1 += (q4[i] - 4) * (q4[i] - 8);
      d2 += (r2[i] - 2) * (r2[i] - 4) * (s2[i] - 2) * (s2[i] - 4);
      d3 += (r2[i] - 4) * (s2[i] - 4) * (q4[i] - 4);
    }
    let n = n as i128;
    let k = (n - 2) * (n - 3) * d1 + d2 - 2 * (n - 2) * d3;
    let den = 16 * n * (n - 1) * (n - 2) * (n - 3) * (n - 4);
    if exact {
      crate::evaluator::evaluate_expr_to_expr(&div(
        Expr::Integer(30 * k),
        Expr::Integer(den),
      ))
      .unwrap_or(Expr::Integer(0))
    } else {
      Expr::Real(30.0 * k as f64 / den as f64)
    }
  }
  let to_f64s = |v: &[Expr]| -> Option<Vec<f64>> {
    v.iter().map(try_eval_to_f64).collect()
  };
  let has_real = |v: &[Expr]| {
    v.iter()
      .any(|e| matches!(e, Expr::Real(_) | Expr::BigFloat(_, _)))
  };

  let is_matrix = |e: &Expr| matches!(e, Expr::List(rows) if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_))));
  match args {
    // One vector is paired with itself.
    [Expr::List(x)] if !is_matrix(&args[0]) => {
      let Some(xf) = to_f64s(x) else {
        return rctneqln();
      };
      if x.len() < 5 {
        return dtlnth(1, &args[0]);
      }
      Ok(pair_d(&xf, &xf, !has_real(x)))
    }
    // One n×k matrix → the k×k matrix of column-pairwise D values.
    [m] if is_matrix(m) => {
      let Expr::List(rows) = m else { unreachable!() };
      if rows.len() < 5 {
        return dtlnth(1, m);
      }
      let Some(cols) = transpose_rows(rows) else {
        return rctneqln();
      };
      let data: Option<Vec<(Vec<f64>, bool)>> = cols
        .iter()
        .map(|c| to_f64s(c).map(|f| (f, has_real(c))))
        .collect();
      let Some(data) = data else {
        return rctneqln();
      };
      let entries: Vec<Expr> = data
        .iter()
        .enumerate()
        .map(|(i, (ci, ri))| {
          Expr::List(
            data
              .iter()
              .enumerate()
              .map(|(j, (cj, rj))| {
                // A column depends on itself, ties or not.
                match (i == j, ri | rj) {
                  (true, false) => Expr::Integer(1),
                  (true, true) => Expr::Real(1.0),
                  (false, inexact) => pair_d(ci, cj, !inexact),
                }
              })
              .collect::<Vec<_>>()
              .into(),
          )
        })
        .collect();
      Ok(Expr::List(entries.into()))
    }
    // Two matrices → the cross matrix over both column sets.
    [m1, m2] if is_matrix(m1) && is_matrix(m2) => {
      let (Expr::List(rows1), Expr::List(rows2)) = (m1, m2) else {
        unreachable!()
      };
      if rows1.len() < 5 {
        return dtlnth(1, m1);
      }
      if rows2.len() < 5 {
        return dtlnth(2, m2);
      }
      if rows1.len() != rows2.len() {
        return rctneqln();
      }
      let (Some(cols1), Some(cols2)) =
        (transpose_rows(rows1), transpose_rows(rows2))
      else {
        return rctneqln();
      };
      let parse = |cols: &[Vec<Expr>]| -> Option<Vec<(Vec<f64>, bool)>> {
        cols
          .iter()
          .map(|c| to_f64s(c).map(|f| (f, has_real(c))))
          .collect()
      };
      let (Some(data1), Some(data2)) = (parse(&cols1), parse(&cols2)) else {
        return rctneqln();
      };
      let entries: Vec<Expr> = data1
        .iter()
        .map(|(ci, ri)| {
          Expr::List(
            data2
              .iter()
              .map(|(cj, rj)| pair_d(ci, cj, !(ri | rj)))
              .collect::<Vec<_>>()
              .into(),
          )
        })
        .collect();
      Ok(Expr::List(entries.into()))
    }
    // Two vectors → the scalar statistic.
    [Expr::List(x), Expr::List(y)] => {
      if x.len() < 5 {
        return dtlnth(1, &args[0]);
      }
      if y.len() < 5 {
        return dtlnth(2, &args[1]);
      }
      if x.len() != y.len() {
        return rctneqln();
      }
      let (Some(xf), Some(yf)) = (to_f64s(x), to_f64s(y)) else {
        return rctneqln();
      };
      Ok(pair_d(&xf, &yf, !(has_real(x) || has_real(y))))
    }
    [_] | [_, _] => rctneqln(),
    _ => unevaluated(),
  }
}

/// Shared argument plumbing for the two-sample rank statistics
/// GoodmanKruskalGamma and BlomqvistBeta: a vector pair gives the scalar, a
/// single n×k matrix the k×k column-pairwise matrix, and two matrices the
/// cross matrix. Length mismatches and non-numeric data emit `::rctneqln`;
/// other argument shapes stay silently unevaluated.
fn rank_statistic_forms(
  name: &str,
  args: &[Expr],
  pair: &dyn Fn(&[f64], &[f64], bool) -> Result<Expr, InterpreterError>,
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated(name, args));
  let rctneqln = || {
    crate::emit_message(&format!(
      "{name}::rctneqln: The arguments to {name} are not a pair of vectors or matrices of equal length.",
    ));
    unevaluated()
  };
  let to_f64s = |v: &[Expr]| -> Option<Vec<f64>> {
    v.iter().map(try_eval_to_f64).collect()
  };
  let has_real = |v: &[Expr]| {
    v.iter()
      .any(|e| matches!(e, Expr::Real(_) | Expr::BigFloat(_, _)))
  };
  let parse_cols = |rows: &[Expr]| -> Option<Vec<(Vec<f64>, bool)>> {
    // Rows without entries hold no variables: `{{}}`.
    let cols = transpose_rows(rows).filter(|c| !c.is_empty())?;
    cols
      .iter()
      .map(|c| to_f64s(c).map(|f| (f, has_real(c))))
      .collect()
  };
  let cross = |data1: &[(Vec<f64>, bool)],
               data2: &[(Vec<f64>, bool)]|
   -> Result<Expr, InterpreterError> {
    let mut out: Vec<Expr> = Vec::with_capacity(data1.len());
    for (ci, ri) in data1 {
      let mut row: Vec<Expr> = Vec::with_capacity(data2.len());
      for (cj, rj) in data2 {
        row.push(pair(ci, cj, !(ri | rj))?);
      }
      out.push(Expr::List(row.into()));
    }
    Ok(Expr::List(out.into()))
  };

  let is_matrix = |e: &Expr| matches!(e, Expr::List(rows) if !rows.is_empty() && rows.iter().all(|r| matches!(r, Expr::List(_))));
  match args {
    [m] if is_matrix(m) => {
      let Expr::List(rows) = m else { unreachable!() };
      match parse_cols(rows) {
        Some(data) => cross(&data, &data),
        None => rctneqln(),
      }
    }
    [m1, m2] if is_matrix(m1) && is_matrix(m2) => {
      let (Expr::List(rows1), Expr::List(rows2)) = (m1, m2) else {
        unreachable!()
      };
      if rows1.len() != rows2.len() {
        return rctneqln();
      }
      match (parse_cols(rows1), parse_cols(rows2)) {
        (Some(d1), Some(d2)) => cross(&d1, &d2),
        _ => rctneqln(),
      }
    }
    [Expr::List(x), Expr::List(y)] => {
      if x.len() != y.len() || x.is_empty() {
        return rctneqln();
      }
      match (to_f64s(x), to_f64s(y)) {
        (Some(xf), Some(yf)) => pair(&xf, &yf, !(has_real(x) || has_real(y))),
        _ => rctneqln(),
      }
    }
    // A vector goes with itself.
    [Expr::List(x)] if x.len() > 1 => match to_f64s(x) {
      Some(values) => pair(&values, &values, !has_real(x)),
      None => rctneqln(),
    },
    [_] | [_, _] => rctneqln(),
    _ => unevaluated(),
  }
}

/// GoodmanKruskalGamma[v1, v2] — Goodman and Kruskal's γ: (C - D)/(C + D)
/// over the concordant and discordant pairs, ignoring all ties. Exact input
/// gives an exact rational; machine reals give a Real. When no untied pairs
/// exist, emits `::zrvr` and returns Indeterminate.
pub fn goodman_kruskal_gamma_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let pair = |xf: &[f64], yf: &[f64], exact: bool| {
    let n = xf.len();
    // Note f64::signum(0.0) is 1.0, so ties need explicit comparisons.
    let sgn = |d: f64| -> i128 {
      if d > 0.0 {
        1
      } else if d < 0.0 {
        -1
      } else {
        0
      }
    };
    let mut num: i128 = 0;
    let mut den: i128 = 0;
    for i in 0..n {
      for j in (i + 1)..n {
        let s = sgn(xf[j] - xf[i]) * sgn(yf[j] - yf[i]);
        num += s;
        den += s.abs();
      }
    }
    if den == 0 {
      crate::emit_message(
        "GoodmanKruskalGamma::zrvr: The input data has zero variance. The statistic cannot be computed.",
      );
      return Ok(id_expr("Indeterminate"));
    }
    if exact {
      crate::evaluator::evaluate_expr_to_expr(&div(
        Expr::Integer(num),
        Expr::Integer(den),
      ))
    } else {
      Ok(Expr::Real(num as f64 / den as f64))
    }
  };
  rank_statistic_forms("GoodmanKruskalGamma", args, &pair)
}

/// BlomqvistBeta[v1, v2] — Blomqvist's medial correlation coefficient: the
/// correlation of the sign vectors around the medians,
///   β = Σ sgn(xi-mx) sgn(yi-my) / Sqrt[Σ sgn²(xi-mx) · Σ sgn²(yi-my)],
/// so points on one median line shrink the denominator (giving exact values
/// like 1/Sqrt[2]) and constant data divides 0/0, emitting Power::infy /
/// Infinity::indet with Indeterminate — all matching wolframscript.
pub fn blomqvist_beta_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let pair = |xf: &[f64], yf: &[f64], exact: bool| {
    let median = |v: &[f64]| -> f64 {
      let mut s = v.to_vec();
      s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
      let n = s.len();
      if n % 2 == 1 {
        s[n / 2]
      } else {
        f64::midpoint(s[n / 2 - 1], s[n / 2])
      }
    };
    let mx = median(xf);
    let my = median(yf);
    // Note f64::signum(0.0) is 1.0, so median points need explicit
    // comparisons.
    let sgn = |d: f64| -> i128 {
      if d > 0.0 {
        1
      } else if d < 0.0 {
        -1
      } else {
        0
      }
    };
    // The correlation of the signs, which need not add up to zero.
    let count = xf.len() as i128;
    let [mut xy, mut xx, mut yy, mut x_sum, mut y_sum] = [0i128; 5];
    for i in 0..xf.len() {
      let sx = sgn(xf[i] - mx);
      let sy = sgn(yf[i] - my);
      xy += sx * sy;
      xx += sx * sx;
      yy += sy * sy;
      x_sum += sx;
      y_sum += sy;
    }
    let num = count * xy - x_sum * y_sum;
    let a = count * xx - x_sum * x_sum;
    let b = count * yy - y_sum * y_sum;
    // Constant data divides 0 by Sqrt[0]; evaluating that through the
    // infix-division path reproduces wolframscript's Power::infy /
    // Infinity::indet messages and Indeterminate (the Divide head would
    // emit Divide::indet instead).
    if exact || a * b == 0 {
      crate::evaluator::evaluate_expr_to_expr(&div2(
        Expr::Integer(num),
        call1("Sqrt", Expr::Integer(a * b)),
      ))
    } else {
      Ok(Expr::Real(num as f64 / ((a * b) as f64).sqrt()))
    }
  };
  rank_statistic_forms("BlomqvistBeta", args, &pair)
}

/// Build the correlation matrix from a covariance matrix (a list of lists):
/// Corr[i, j] = Cov[i, j] / Sqrt[Cov[i, i] * Cov[j, j]]. Returns None if the
/// argument isn't a square numeric-or-symbolic covariance matrix.
fn correlation_from_covariance(cov_rows: &[Expr]) -> Option<Expr> {
  let n = cov_rows.len();
  let mut cov: Vec<Vec<Expr>> = Vec::with_capacity(n);
  for r in cov_rows {
    let Expr::List(row) = r else { return None };
    if row.len() != n {
      return None;
    }
    cov.push(row.to_vec());
  }
  let mut result = Vec::with_capacity(n);
  for i in 0..n {
    let mut row = Vec::with_capacity(n);
    for j in 0..n {
      // A variable correlates perfectly with itself; otherwise
      // Cov[i, j] / (Sqrt[Cov[i, i]] Sqrt[Cov[j, j]]).
      if i == j {
        row.push(Expr::Integer(1));
        continue;
      }
      let inv_sqrt = |v: &Expr| {
        pow(
          v.clone(),
          call("Rational", vec![Expr::Integer(-1), Expr::Integer(2)]),
        )
      };
      let entry = times(vec![
        cov[i][j].clone(),
        inv_sqrt(&cov[i][i]),
        inv_sqrt(&cov[j][j]),
      ]);
      row.push(crate::evaluator::evaluate_expr_to_expr(&entry).ok()?);
    }
    result.push(Expr::List(row.into()));
  }
  Some(Expr::List(result.into()))
}

/// Whether numeric data consists of at least two equal values.
fn is_constant_data(data: &[Expr]) -> bool {
  let values: Option<Vec<f64>> = data.iter().map(try_eval_to_f64).collect();
  data.len() >= 2
    && values.is_some_and(|v| v.iter().all(|x| *x == v[0]))
    && data.iter().all(|x| {
      contains_inexact_real(x)
        || contains_inexact_real(&data[0])
        || expr_to_string(x) == expr_to_string(&data[0])
    })
}

pub fn correlation_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // SparseArray arguments are handled via their dense forms.
  if args.iter().any(|a| {
    crate::functions::list_helpers_ast::densify_sparse_array(a).is_some()
  }) {
    let new_args: Vec<Expr> = args
      .iter()
      .map(|a| {
        crate::functions::list_helpers_ast::densify_sparse_array(a)
          .unwrap_or_else(|| a.clone())
      })
      .collect();
    return correlation_ast(&new_args);
  }
  if let [dist] = args
    && let Some(components) = independent_components(dist)
  {
    return crate::evaluator::evaluate_function_call_ast(
      "IdentityMatrix",
      &[Expr::Integer(components.len() as i128)],
    );
  }
  let uneval = || Ok(unevaluated("Correlation", args));
  if refuse_unpaired_data("Correlation", args) {
    return uneval();
  }
  // Single-argument form.
  if args.len() == 1 {
    if let Expr::List(items) = &args[0]
      && items.len() >= 2
    {
      // A data matrix → the p×p correlation matrix of its columns, which
      // equals Correlation[m, m].
      if items.iter().all(|r| matches!(r, Expr::List(_))) {
        // A constant column correlates with nothing.
        if let Some(columns) = transpose_rows(items)
          && columns.iter().any(|c| is_constant_data(c))
        {
          let mut rows = Vec::with_capacity(columns.len());
          for a in &columns {
            let mut row = Vec::with_capacity(columns.len());
            for b in &columns {
              row.push(if is_constant_data(a) || is_constant_data(b) {
                id_expr("Indeterminate")
              } else {
                correlation_ast(&[
                  Expr::List(a.clone().into()),
                  Expr::List(b.clone().into()),
                ])?
              });
            }
            rows.push(Expr::List(row.into()));
          }
          return Ok(Expr::List(rows.into()));
        }
        return correlation_ast(&[args[0].clone(), args[0].clone()]);
      }
      // A flat vector is one variable, so it correlates perfectly with itself.
      if items.iter().all(|r| !matches!(r, Expr::List(_))) {
        return Ok(Expr::Integer(1));
      }
    }
    // A distribution's correlation matrix is its normalized covariance
    // (Correlation[BinormalDistribution[rho]] = {{1, rho}, {rho, 1}}).
    if !matches!(&args[0], Expr::List(_)) {
      let cov = crate::evaluator::evaluate_function_call_ast(
        "Covariance",
        std::slice::from_ref(&args[0]),
      );
      if let Ok(Expr::List(ref rows)) = cov
        && !rows.is_empty()
        && rows.iter().all(|r| matches!(r, Expr::List(_)))
        && let Some(corr) = correlation_from_covariance(rows)
      {
        return Ok(corr);
      }
    }
    return uneval();
  }
  if args.len() != 2 {
    return uneval();
  }
  // Constant data has no standard deviation to divide by.
  let no_deviation = args.iter().any(|a| match a {
    Expr::List(items) => match transpose_rows(items) {
      Some(columns) => columns.iter().any(|c| is_constant_data(c)),
      None => is_constant_data(items),
    },
    _ => false,
  });
  if no_deviation {
    crate::emit_message(
      "Correlation::zerosd: The standard deviation for one or more vectors \
       or matrix columns is zero.",
    );
    return uneval();
  }
  // Matrix form: Correlation[A, B] for m×n A and m×p B → cross-correlation
  // matrix R[i, j] = Correlation(column_i(A), column_j(B)).
  if let (Expr::List(a_rows), Expr::List(b_rows)) = (&args[0], &args[1])
    && !a_rows.is_empty()
    && !b_rows.is_empty()
    && a_rows.len() == b_rows.len()
    && a_rows.iter().all(|r| matches!(r, Expr::List(_)))
    && b_rows.iter().all(|r| matches!(r, Expr::List(_)))
  {
    let a_cols = transpose_rows(a_rows);
    let b_cols = transpose_rows(b_rows);
    if let (Some(a_cols), Some(b_cols)) = (a_cols, b_cols) {
      let mut rows: Vec<Expr> = Vec::with_capacity(a_cols.len());
      for ai in &a_cols {
        let mut row: Vec<Expr> = Vec::with_capacity(b_cols.len());
        for bj in &b_cols {
          let entry = correlation_ast(&[
            Expr::List(ai.clone().into()),
            Expr::List(bj.clone().into()),
          ])?;
          row.push(entry);
        }
        rows.push(Expr::List(row.into()));
      }
      return Ok(Expr::List(rows.into()));
    }
  }
  let (xs, ys) = match (&args[0], &args[1]) {
    (Expr::List(xs), Expr::List(ys))
      if xs.len() == ys.len() && xs.len() >= 2 =>
    {
      (xs, ys)
    }
    _ => {
      return Ok(unevaluated("Correlation", args));
    }
  };
  // Require all elements to be numeric; otherwise leave unevaluated. A
  // BigInteger (an integer past i128, e.g. 10^40) is numeric even though
  // expr_to_num declines it — the exact covariance path below is BigInt-aware,
  // so admit it here rather than falling through to the unevaluated form.
  let is_numeric =
    |e: &Expr| expr_to_num(e).is_some() || matches!(e, Expr::BigInteger(_));
  let all_numeric = xs.iter().all(&is_numeric) && ys.iter().all(&is_numeric);
  // Exact complex data (`2 + I`, `3/2 - 2 I`) takes the exact covariance
  // path below, whose products conjugate the second argument.
  let is_exact_complex = |e: &Expr| {
    crate::functions::math_ast::try_extract_complex_exact_big(e).is_some()
  };
  let all_exact_complex =
    xs.iter().all(is_exact_complex) && ys.iter().all(is_exact_complex);
  if !all_numeric && !all_exact_complex {
    // Symbolic two-element vectors collapse to a clean closed form:
    //   r = (v0-v1)(Conj(w0)-Conj(w1)) /
    //       (Sqrt[(v0-v1)(Conj(v0)-Conj(v1))] * Sqrt[(w0-w1)(Conj(w0)-Conj(w1))])
    if xs.len() == 2
      && ys.len() == 2
      && !xs.iter().chain(ys.iter()).any(is_numeric)
    {
      let v0 = xs[0].clone();
      let v1 = xs[1].clone();
      let w0 = ys[0].clone();
      let w1 = ys[1].clone();
      let diff = |a: &Expr, b: &Expr| minus2(a.clone(), b.clone());
      let conj = |e: &Expr| call1("Conjugate", e.clone());
      let times = |a: Expr, b: Expr| times(vec![a, b]);
      let conj_diff = |a: &Expr, b: &Expr| minus2(conj(a), conj(b));
      let v_diff = diff(&v0, &v1);
      let w_diff = diff(&w0, &w1);
      let v_conj_diff = conj_diff(&v0, &v1);
      let w_conj_diff = conj_diff(&w0, &w1);
      let numer = times(v_diff.clone(), w_conj_diff.clone());
      let sqrt_v = call1("Sqrt", times(v_diff, v_conj_diff));
      let sqrt_w = call1("Sqrt", times(w_diff, w_conj_diff));
      let denom = times(sqrt_v, sqrt_w);
      // Return without re-evaluating to preserve the Times factor order
      // inside each Sqrt (which Woxi's canonical sort would otherwise
      // reorder differently than wolframscript for some variable names).
      return Ok(div2(numer, denom));
    }
    if crate::evaluator::expr_equal(&args[0], &args[1]) {
      return Ok(Expr::Integer(1));
    }
    let n = xs.len() as i128;
    let scaled = |a: &[Expr], b: &[Expr]| {
      crate::evaluator::evaluate_expr_to_expr(&times2(
        Expr::Integer(n * (n - 1)),
        covariance_two(a, b)?,
      ))
    };
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      scaled(xs, ys)?,
      times2(
        call1("Sqrt", scaled(xs, xs)?),
        call1("Sqrt", scaled(ys, ys)?),
      ),
    ));
  }
  // If any input is a machine-precision Real, fall through to a direct
  // f64 computation: the result is a machine number either way, and the
  // exact operation order matches wolframscript's floating-point output.
  let has_real = xs
    .iter()
    .chain(ys.iter())
    .any(|e| matches!(e, Expr::Real(_)));
  if has_real {
    let x_vals: Vec<f64> = xs.iter().map(|x| expr_to_num(x).unwrap()).collect();
    let y_vals: Vec<f64> = ys.iter().map(|y| expr_to_num(y).unwrap()).collect();
    let n = x_vals.len() as f64;
    let mean_x = x_vals.iter().sum::<f64>() / n;
    let mean_y = y_vals.iter().sum::<f64>() / n;
    let cov: f64 = x_vals
      .iter()
      .zip(y_vals.iter())
      .map(|(x, y)| (x - mean_x) * (y - mean_y))
      .sum();
    let var_x: f64 = x_vals.iter().map(|x| (x - mean_x).powi(2)).sum();
    let var_y: f64 = y_vals.iter().map(|y| (y - mean_y).powi(2)).sum();
    let denom = (var_x * var_y).sqrt();
    if denom == 0.0 {
      // Wolfram emits Correlation::zerosd and leaves the expression unevaluated.
      return Ok(unevaluated("Correlation", args));
    }
    return Ok(Expr::Real(cov / denom));
  }
  // All inputs are exact (Integer/Rational): compute symbolically.
  // r = Cov(x,y) / Sqrt[Cov(x,x) * Cov(y,y)]
  // The (n-1) divisors in each covariance cancel in the ratio, so this is
  // equivalent to the standard Pearson formula while reusing the symbolic
  // covariance implementation to preserve exact arithmetic.
  let cov_xy = covariance_ast(&[args[0].clone(), args[1].clone()])?;
  let var_x = covariance_ast(&[args[0].clone(), args[0].clone()])?;
  let var_y = covariance_ast(&[args[1].clone(), args[1].clone()])?;
  // Guard against zero variance (constant list): Wolfram emits
  // Correlation::zerosd and leaves the expression unevaluated.
  if let (Some(vx), Some(vy)) = (expr_to_num(&var_x), expr_to_num(&var_y))
    && (vx == 0.0 || vy == 0.0)
  {
    return Ok(unevaluated("Correlation", args));
  }
  let var_product = times2(var_x, var_y);
  let denom = call1("Sqrt", var_product);
  let result = div2(cov_xy, denom);
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// A distribution is any expression whose head ends in "Distribution".
fn as_distribution(expr: &Expr) -> Option<&Expr> {
  match expr {
    Expr::FunctionCall { name, .. } if name.ends_with("Distribution") => {
      Some(expr)
    }
    _ => None,
  }
}

/// Whether the symbol `sym` occurs anywhere in `expr`.
fn expr_has_symbol(expr: &Expr, sym: &str) -> bool {
  match expr {
    Expr::Identifier(s) => s == sym,
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| expr_has_symbol(a, sym))
    }
    Expr::List(items) => items.iter().any(|a| expr_has_symbol(a, sym)),
    Expr::BinaryOp { left, right, .. } => {
      expr_has_symbol(left, sym) || expr_has_symbol(right, sym)
    }
    Expr::UnaryOp { operand, .. } => expr_has_symbol(operand, sym),
    _ => false,
  }
}

/// An integration-variable name not occurring in the distribution.
fn fresh_moment_var(dist: &Expr) -> String {
  for c in ["x", "y", "z", "u", "w"] {
    if !expr_has_symbol(dist, c) {
      return c.to_string();
    }
  }
  "xMomentVar".to_string()
}

/// Raw moment E[x^n] of a distribution via Expectation. Returns None when the
/// Expectation cannot be evaluated in closed form.
fn distribution_raw_moment(
  dist: &Expr,
  n: i128,
  var: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let powered = pow2(id_expr(var), Expr::Integer(n));
  let distributed = call("Distributed", vec![id_expr(var), dist.clone()]);
  let exp = call("Expectation", vec![powered, distributed]);
  let result = crate::evaluator::evaluate_expr_to_expr(&exp)?;
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Expectation")
  {
    Ok(None)
  } else {
    Ok(Some(result))
  }
}

/// Moment[dist, n] / CentralMoment[dist, n] for a known distribution.
/// `central` selects between the raw moment E[x^n] and the central moment
/// E[(x - mean)^n]; the latter is assembled from raw moments by the binomial
/// theorem so the result stays exact. Returns None when unsupported.
/// The two parameters of `Head[a, b]`, or None.
fn two_params_of(dist: &Expr, head: &str) -> Option<(Expr, Expr)> {
  if let Expr::FunctionCall { name, args } = dist
    && name == head
    && args.len() == 2
  {
    Some((args[0].clone(), args[1].clone()))
  } else {
    None
  }
}

/// The single parameter of a one-argument distribution `head[p]`, or None.
fn one_param_of(dist: &Expr, head: &str) -> Option<Expr> {
  if let Expr::FunctionCall { name, args } = dist
    && name == head
    && args.len() == 1
  {
    Some(args[0].clone())
  } else {
    None
  }
}

/// Parameters `(a, b)` of a `SkellamDistribution[a, b]`, or None.
fn skellam_params(dist: &Expr) -> Option<(Expr, Expr)> {
  if let Expr::FunctionCall { name, args } = dist
    && name == "SkellamDistribution"
    && args.len() == 2
  {
    Some((args[0].clone(), args[1].clone()))
  } else {
    None
  }
}

fn fact_i128(n: i128) -> i128 {
  let mut r = 1i128;
  for i in 2..=n {
    r *= i;
  }
  r
}

/// Integer partitions of `n` into parts >= 2 (each part non-increasing).
fn partitions_min2(n: usize) -> Vec<Vec<usize>> {
  fn rec(
    n: usize,
    max: usize,
    cur: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
  ) {
    if n == 0 {
      out.push(cur.clone());
      return;
    }
    for part in (2..=max.min(n)).rev() {
      cur.push(part);
      rec(n - part, part, cur, out);
      cur.pop();
    }
  }
  let mut out = Vec::new();
  rec(n, n, &mut Vec::new(), &mut out);
  out
}

/// n-th central moment of `SkellamDistribution[a, b]` from its cumulants
/// `κ_j = a + (-1)^j b`: `μ_n = Σ_{λ ⊢ n, parts≥2} coef(λ) · Π_i κ_{λ_i}`,
/// where `coef(λ) = n!/(Π_i λ_i! · Π_v m_v!)` (the number of set partitions of
/// [n] with block sizes λ). Matches wolframscript's compact form.
fn skellam_central_moment(a: &Expr, b: &Expr, n: i128) -> Expr {
  if n == 0 {
    return Expr::Integer(1);
  }
  let kappa = |j: usize| -> Expr {
    if j.is_multiple_of(2) {
      plus2(a.clone(), b.clone())
    } else {
      minus2(a.clone(), b.clone())
    }
  };
  let mut terms: Vec<Expr> = Vec::new();
  for lambda in partitions_min2(n as usize) {
    // coef = n! / (Π part! · Π mult!)
    let mut denom = 1i128;
    for &p in &lambda {
      denom *= fact_i128(p as i128);
    }
    let mut counts: std::collections::HashMap<usize, i128> =
      std::collections::HashMap::new();
    for &p in &lambda {
      *counts.entry(p).or_insert(0) += 1;
    }
    for &m in counts.values() {
      denom *= fact_i128(m);
    }
    let coef = fact_i128(n) / denom;
    let mut factors = vec![Expr::Integer(coef)];
    for &p in &lambda {
      factors.push(kappa(p));
    }
    terms.push(times(factors));
  }
  if terms.is_empty() {
    return Expr::Integer(0);
  }
  plus(terms)
}

/// The moment of order `n` of a Gumbel or extreme value distribution, whose
/// cumulants are `b^k PolyGamma[k - 1, 1]`.
fn extreme_value_moment(dist: &Expr, n: i128, central: bool) -> Option<Expr> {
  let (a, b) = two_params_of(dist, "GumbelDistribution").or_else(|| {
    two_params_of(dist, "ExtremeValueDistribution").map(|(a, b)| (a, neg(b)))
  })?;
  if !(3..=60).contains(&n) {
    return None;
  }
  let binomial = |n: i128, k: i128| {
    call("Binomial", vec![Expr::Integer(n), Expr::Integer(k)])
  };
  // The moments of the standard form from its cumulants.
  let mut moments = vec![Expr::Integer(1), Expr::Integer(0)];
  for m in 2..=n {
    let terms = (2..=m)
      .map(|k| {
        times(vec![
          binomial(m - 1, k - 1),
          call("PolyGamma", vec![Expr::Integer(k - 1), Expr::Integer(1)]),
          moments[(m - k) as usize].clone(),
        ])
      })
      .collect();
    let sum = call1("Expand", plus(terms));
    moments.push(crate::evaluator::evaluate_expr_to_expr(&sum).ok()?);
  }
  let scaled = |k: i128| {
    let power = pow2(b.clone(), Expr::Integer(k));
    match &moments[k as usize] {
      Expr::FunctionCall { name, args } if name == "Plus" => plus(
        args
          .iter()
          .map(|t| times2(power.clone(), t.clone()))
          .collect(),
      ),
      one => times2(power, one.clone()),
    }
  };
  if central {
    return Some(scaled(n));
  }
  let mean = minus2(
    a,
    times2(b.clone(), crate::helpers::const_expr("EulerGamma")),
  );
  Some(plus(
    (0..=n)
      .map(|k| {
        let factor =
          times2(binomial(n, k), pow2(mean.clone(), Expr::Integer(n - k)));
        let moment = scaled(k);
        match &moment {
          Expr::FunctionCall { name, args } if name == "Plus" => plus(
            args
              .iter()
              .map(|t| times2(factor.clone(), t.clone()))
              .collect(),
          ),
          _ => times2(factor, moment.clone()),
        }
      })
      .collect(),
  ))
}

fn distribution_moment(
  dist: &Expr,
  n_expr: &Expr,
  central: bool,
) -> Result<Option<Expr>, InterpreterError> {
  let n = match expr_to_num(n_expr) {
    Some(v) if v >= 0.0 && v.fract() == 0.0 => v as i128,
    _ => return Ok(None),
  };
  if let Some(moment) = extreme_value_moment(dist, n, central) {
    return crate::evaluator::evaluate_expr_to_expr(&moment).map(Some);
  }
  let var = fresh_moment_var(dist);

  // A Laplace distribution centered at 0 has equal raw and central moments.
  let centered_laplace = two_params_of(dist, "LaplaceDistribution")
    .is_some_and(|(m, _)| matches!(m, Expr::Integer(0)));
  if !central && !centered_laplace {
    return distribution_raw_moment(dist, n, &var);
  }

  // Skellam central moments have a clean cumulant-based closed form for all n
  // (the generic Expectation-of-PDF path only closes for small n).
  if let Some((a, b)) = skellam_params(dist) {
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(
      &skellam_central_moment(&a, &b, n),
    )?));
  }

  // Laplace central moments are 0 for odd n and n!*b^n for even n. The generic
  // raw-moment path only closes for small n (E[x^k] needs incomplete Gammas),
  // so give the closed form directly. This lets Skewness reduce to 0 and
  // Kurtosis to 6.
  if let Some((_, b)) = two_params_of(dist, "LaplaceDistribution") {
    let result = if n.rem_euclid(2) == 1 {
      Expr::Integer(0)
    } else {
      times(vec![
        crate::helpers::call1("Factorial", Expr::Integer(n)),
        pow2(b, Expr::Integer(n)),
      ])
    };
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // The Cauchy distribution has no finite moments: every central moment of
  // order >= 1 is Indeterminate (the raw-moment path just fails to close, so
  // Skewness/Kurtosis would otherwise carry an unevaluated CentralMoment).
  if two_params_of(dist, "CauchyDistribution").is_some() {
    return Ok(Some(if n == 0 {
      Expr::Integer(1)
    } else {
      id_expr("Indeterminate")
    }));
  }

  // Logistic central moments are 0 for odd n and, for even n,
  //   (-1)^(n/2-1) * (2^n - 2) * BernoulliB[n] * Pi^n * b^n
  // (from the central MGF Pi t / Sin[Pi t]). The generic raw-moment path does
  // not close, so give the closed form directly; this lets Skewness reduce to
  // 0 and Kurtosis to 21/5.
  if let Some((_, b)) = two_params_of(dist, "LogisticDistribution") {
    let result = if n.rem_euclid(2) == 1 {
      Expr::Integer(0)
    } else {
      times(vec![
        // (-1)^(n/2 - 1)
        pow2(Expr::Integer(-1), Expr::Integer(n / 2 - 1)),
        // 2^n - 2 (kept symbolic so large n does not overflow)
        plus(vec![
          pow2(Expr::Integer(2), Expr::Integer(n)),
          Expr::Integer(-2),
        ]),
        call1("BernoulliB", Expr::Integer(n)),
        pow2(id_expr("Pi"), Expr::Integer(n)),
        pow2(b, Expr::Integer(n)),
      ])
    };
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // Uniform[{a, b}] is symmetric, with central moments 0 for odd n and
  //   (b - a)^n / (2^n * (n + 1))   for even n.
  // The generic raw-moment assembly leaves an un-collected polynomial mess, so
  // give the compact closed form directly (matching wolframscript, e.g. CM4 is
  // (-a + b)^4/80 and Kurtosis reduces to 9/5).
  if let Expr::FunctionCall { name, args } = dist
    && name == "UniformDistribution"
    && args.len() == 1
    && let Expr::List(bounds) = &args[0]
    && bounds.len() == 2
  {
    let (a, b) = (bounds[0].clone(), bounds[1].clone());
    let result = if n.rem_euclid(2) == 1 {
      Expr::Integer(0)
    } else {
      let diff = plus(vec![b, neg(a)]);
      let num = pow2(diff, Expr::Integer(n));
      // 2^n * (n + 1), kept symbolic so large n does not overflow.
      let denom = times(vec![
        pow2(Expr::Integer(2), Expr::Integer(n)),
        Expr::Integer(n + 1),
      ]);
      div2(num, denom)
    };
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  // Hyperbolic-secant central moments are 0 for odd n and, for even n,
  //   (-1)^(n/2) * EulerE[n] * s^n
  // (the even moments are the Euler numbers). This gives Skewness 0 and
  // Kurtosis 5.
  if let Some((_, s)) = two_params_of(dist, "SechDistribution") {
    let result = if n.rem_euclid(2) == 1 {
      Expr::Integer(0)
    } else {
      times(vec![
        pow2(Expr::Integer(-1), Expr::Integer(n / 2)),
        call1("EulerE", Expr::Integer(n)),
        pow2(s, Expr::Integer(n)),
      ])
    };
    return Ok(Some(crate::evaluator::evaluate_expr_to_expr(&result)?));
  }

  let mean = mean_ast(std::slice::from_ref(dist))?;
  // CentralMoment = Sum_{k=0}^n Binomial[n, k] (-mean)^(n-k) E[x^k]
  let mut terms = Vec::with_capacity((n + 1) as usize);
  for k in 0..=n {
    let Some(raw) = distribution_raw_moment(dist, k, &var)? else {
      return Ok(None);
    };
    let binom = Expr::Integer(crate::functions::binomial_coeff(n, k));
    // (-mean)^(n-k); guard the n==k case to avoid 0^0 when mean == 0.
    let neg_mean_pow = if n - k == 0 {
      Expr::Integer(1)
    } else {
      pow2(neg(mean.clone()), Expr::Integer(n - k))
    };
    terms.push(times(vec![binom, neg_mean_pow, raw]));
  }
  let sum = plus(terms);
  // Expand so symbolic-parameter results collapse to their reduced form
  // (e.g. the Normal third central moment cancels to 0, Poisson's to m).
  let expanded = call1("Expand", sum);
  Ok(Some(crate::evaluator::evaluate_expr_to_expr(&expanded)?))
}

/// MomentEvaluate[expr, source]: every formal moment `Moment[r]`,
/// `CentralMoment[r]`, `Cumulant[r]` or `FactorialMoment[r]` in `expr` is
/// replaced by its value for the data or distribution `source`.
pub fn moment_evaluate_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // The moments are taken of a distribution or a list of data only.
  if !matches!(&args[1], Expr::List(_))
    && !matches!(&args[1], Expr::FunctionCall { name, .. }
      if name.ends_with("Distribution"))
  {
    return Ok(crate::helpers::unevaluated("MomentEvaluate", args));
  }
  let order = id_expr("$MomentOrder");
  let rules: Vec<Expr> =
    ["Moment", "CentralMoment", "Cumulant", "FactorialMoment"]
      .iter()
      .map(|name| Expr::RuleDelayed {
        pattern: Box::new(call1(
          name,
          call("Pattern", vec![order.clone(), call("Blank", vec![])]),
        )),
        replacement: Box::new(call(name, vec![args[1].clone(), order.clone()])),
      })
      .collect();
  crate::evaluator::evaluate_function_call_ast(
    "ReplaceAll",
    &[args[0].clone(), Expr::List(rules.into())],
  )
}

/// CentralMoment[list, r] - r-th central moment of a numeric list
/// The values of a list made only of machine reals (e.g. `RandomReal`
/// data), for the direct `f64` statistics paths that keep 10^7-sample
/// inputs from building millions of intermediate expressions.
fn machine_real_values(items: &[Expr]) -> Option<Vec<f64>> {
  items
    .iter()
    .map(|e| match e {
      Expr::Real(r) => Some(*r),
      _ => None,
    })
    .collect()
}

/// Mean of machine reals exactly as `Mean` computes it: summed left to
/// right, then divided by the length.
fn machine_real_mean(xs: &[f64]) -> f64 {
  let mut sum = 0.0;
  for x in xs {
    sum += x;
  }
  sum / xs.len() as f64
}

/// The sum the evaluator gives for `Plus` over these machine reals (folded
/// in input order along `Plus`'s balanced tree). `None` for a non-finite
/// sum, which the general path handles.
fn machine_real_plus(terms: &[f64]) -> Option<f64> {
  let sum = machine_real_total(terms);
  sum.is_finite().then_some(sum)
}

/// `sum / n` evaluated as the general statistics paths do (`div2`).
fn machine_real_quotient(sum: f64, n: usize) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(&div2(
    Expr::Real(sum),
    Expr::Integer(n as i128),
  ))
}

pub fn central_moment_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(moment) = normal_moment_of_symbolic_order(args, true) {
    return crate::evaluator::evaluate_expr_to_expr(&moment);
  }
  // A SparseArray data argument is handled via its dense form. (This also
  // fixes Kurtosis/Skewness, which are computed from CentralMoment.)
  if let Some(first) = args.first()
    && let Some(dense) =
      crate::functions::list_helpers_ast::densify_sparse_array(first)
  {
    let mut new_args = args.to_vec();
    new_args[0] = dense;
    return central_moment_ast(&new_args);
  }
  // Distribution form: CentralMoment[dist, n].
  if let [dist, order] = args
    && let Some(property) = match order {
      Expr::Integer(2) => Some(Property::SecondCentralMoment),
      Expr::Integer(3) => Some(Property::ThirdCentralMoment),
      Expr::Integer(4) => Some(Property::FourthCentralMoment),
      _ => None,
    }
    && let Some(result) = closed_form(dist, &property)
  {
    return Ok(result);
  }
  if args.len() == 2
    && let Some(dist) = as_distribution(&args[0])
    && let Some(result) = distribution_moment(dist, &args[1], true)?
  {
    // The moments of the gamma family are written as products.
    let factored = match &args[0] {
      Expr::FunctionCall { name, .. } if name == "ChiSquareDistribution" => {
        "FactorTerms"
      }
      Expr::FunctionCall { name, .. } if name == "GammaDistribution" => {
        "Factor"
      }
      _ => return Ok(result),
    };
    if matches!(&args[1], Expr::Integer(_))
      && !crate::syntax::contains_inexact(&result)
    {
      return crate::evaluator::evaluate_function_call_ast(factored, &[result]);
    }
    return Ok(result);
  }

  if args.len() != 2 {
    return Ok(unevaluated("CentralMoment", args));
  }
  // Weighted data: Σ wᵢ (xᵢ − μ)^r / Σ wᵢ about the weighted mean μ.
  if let Some((data, weights)) =
    crate::evaluator::dispatch::list_operations::weighted_data_parts(&args[0])
  {
    let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
    let mean = eval(call1("Mean", args[0].clone()))?;
    let total = eval(plus(weights.clone()))?;
    let sum = eval(plus(
      data
        .iter()
        .zip(&weights)
        .map(|(x, w)| {
          times2(
            w.clone(),
            pow2(minus2(x.clone(), mean.clone()), args[1].clone()),
          )
        })
        .collect(),
    ))?;
    return eval(div2(sum, total));
  }
  if let Some(call) = moment_data_refusal("CentralMoment", args) {
    return Ok(call);
  }
  if let Some(one) = zeroth_machine_moment(args) {
    return Ok(one);
  }
  // A matrix reduces column-wise: the r-th central moment of each column.
  // (This also fixes Kurtosis/Skewness of a matrix, which build on it.)
  if let Expr::List(rows) = &args[0]
    && !rows.is_empty()
    && rows
      .iter()
      .all(|r| matches!(r, Expr::List(c) if !c.is_empty()))
  {
    let cols: Vec<&crate::ExprList> = rows
      .iter()
      .filter_map(|r| match r {
        Expr::List(c) => Some(c),
        _ => None,
      })
      .collect();
    let ncols = cols[0].len();
    if cols.iter().all(|c| c.len() == ncols) {
      let mut result = Vec::with_capacity(ncols);
      for j in 0..ncols {
        let column: Vec<Expr> = cols.iter().map(|c| c[j].clone()).collect();
        result.push(central_moment_ast(&[
          Expr::List(column.into()),
          args[1].clone(),
        ])?);
      }
      return Ok(Expr::List(result.into()));
    }
  }
  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Ok(unevaluated("CentralMoment", args));
    }
  };
  let r_expr = &args[1];
  if matches!(r_expr, Expr::List(_)) {
    return Ok(unevaluated("CentralMoment", args));
  }
  // The moments of order 0 and 1 are 1 and 0 for any data.
  match r_expr {
    Expr::Integer(0) => return Ok(Expr::Integer(1)),
    Expr::Integer(1) if !items.iter().any(contains_inexact_real) => {
      return Ok(Expr::Integer(0));
    }
    _ => {}
  }

  // Machine-real data with a positive integer order: fold directly in f64.
  if let Expr::Integer(order) = r_expr
    && *order >= 1
    && let Some(xs) = machine_real_values(items)
  {
    let mean = machine_real_mean(&xs);
    let terms: Vec<f64> =
      xs.iter().map(|x| wolfram_powi(x - mean, *order)).collect();
    if let Some(sum) = machine_real_plus(&terms) {
      return crate::evaluator::evaluate_expr_to_expr(&call(
        "Divide",
        vec![Expr::Real(sum), Expr::Integer(xs.len() as i128)],
      ));
    }
  }

  // The mean is taken off by adding the mean of the negated data, which
  // stays apart from a symbolic entry: `a + (-a - b)/2`.
  let negated: Result<Vec<Expr>, InterpreterError> = items
    .iter()
    .map(|item| crate::evaluator::evaluate_expr_to_expr(&neg(item.clone())))
    .collect();
  let negated_mean = mean_ast(&[Expr::List(negated?.into())])?;

  // Compute sum of (x_i - mean)^r symbolically
  let n = items.len();
  let mut terms = Vec::with_capacity(n);
  for item in items {
    // (item - mean)^r
    let diff = plus2(item.clone(), negated_mean.clone());
    let powered = pow2(diff, r_expr.clone());
    let val = crate::evaluator::evaluate_expr_to_expr(&powered)?;
    terms.push(val);
  }

  // Sum and divide by n, as one division like Mean (`Divide`, not the
  // reciprocal product `/` takes for a machine real).
  let sum_expr = plus(terms);
  let sum_val = crate::evaluator::evaluate_expr_to_expr(&sum_expr)?;
  let result = call("Divide", vec![sum_val, Expr::Integer(n as i128)]);
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// The cumulant of symbolic order `r`, where all of them are known.
fn general_cumulant(name: &str, params: &[Expr], r: &Expr) -> Option<Expr> {
  let case = |value: Expr, op: &str, order: i128| {
    Expr::List(
      vec![value, call(op, vec![r.clone(), Expr::Integer(order)])].into(),
    )
  };
  let cases = match (name, params) {
    ("PoissonDistribution", [m]) => vec![case(m.clone(), "GreaterEqual", 1)],
    ("NormalDistribution", [m, s]) => vec![
      case(m.clone(), "Equal", 1),
      case(pow2(s.clone(), Expr::Integer(2)), "Equal", 2),
    ],
    ("ExponentialDistribution", [l]) => vec![case(
      div2(
        call1("Factorial", minus2(r.clone(), Expr::Integer(1))),
        pow2(l.clone(), r.clone()),
      ),
      "GreaterEqual",
      1,
    )],
    _ => return None,
  };
  Some(call(
    "Piecewise",
    vec![Expr::List(cases.into()), Expr::Integer(0)],
  ))
}

/// The Cauchy distribution, also as a Student one, has not even a mean.
fn has_no_moments(dist: &Expr) -> bool {
  matches!(dist, Expr::FunctionCall { name, args } if matches!(
    (name.as_str(), &args[..]),
    ("CauchyDistribution", [_, _] | [])
      | ("StudentTDistribution", [Expr::Integer(1)])
  ))
}

/// Cumulant[list, r] - the r-th (sample) cumulant of the data in `list`.
///
/// Computed from the raw moments mu'_j = (1/n) Sum[x_i^j] via the standard
/// moment-cumulant recursion:
///     k_n = mu'_n - Sum_{m=1}^{n-1} Binomial[n-1, m-1] k_m mu'_{n-m}
/// All arithmetic is carried out symbolically so exact rational results are
/// preserved.
pub fn cumulant_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let symbolic = || Ok(unevaluated("Cumulant", args));
  if args.len() != 2 {
    return symbolic();
  }
  if has_no_moments(&args[0])
    && matches!(args[1], Expr::Integer(r) if (1..=64).contains(&r))
  {
    return Ok(id_expr("Indeterminate"));
  }
  // An order past the machine integers cannot be iterated to:
  // wolframscript's moment recursion reports its `Table` iterator (twice)
  // and the call stays unevaluated.
  if let Expr::Integer(_) | Expr::BigInteger(_) = &args[1]
    && !matches!(&args[1], Expr::Integer(r) if i64::try_from(*r).is_ok())
  {
    let positive = match &args[1] {
      Expr::Integer(r) => *r > 0,
      Expr::BigInteger(r) => r.sign() == num_bigint::Sign::Plus,
      _ => false,
    };
    if positive && matches!(&args[0], Expr::List(items) if !items.is_empty()) {
      for _ in 0..2 {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "Table::iterb: Iterator {Statistics`MomentOperationsDump`k, 2, "
              .to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[1]),
          crate::syntax::MessagePiece::Text(
            "} does not have appropriate bounds.".to_string(),
          ),
        ]));
      }
    }
    return symbolic();
  }
  // A Real order past the machine integers stays as it is, silently.
  if let Expr::Identifier(_) = &args[1]
    && let Expr::FunctionCall { name, args: params } = &args[0]
    && let Some(general) = general_cumulant(name, params, &args[1])
  {
    return crate::evaluator::evaluate_expr_to_expr(&general);
  }
  let r = match expr_to_num(&args[1]) {
    Some(r) if r >= 0.0 && r.fract() == 0.0 && r < i64::MAX as f64 => {
      r as usize
    }
    _ => return symbolic(),
  };
  if r == 0 {
    return Ok(Expr::Integer(0));
  }

  // Distribution form: Cumulant[dist, r] from the raw moments E[x^j].
  if let Some(dist) = as_distribution(&args[0]) {
    let var = fresh_moment_var(dist);
    let mut mu = Vec::with_capacity(r + 1);
    mu.push(Expr::Integer(0)); // index 0 unused
    for j in 1..=r {
      match distribution_raw_moment(dist, j as i128, &var)? {
        Some(m) => mu.push(m),
        None => return symbolic(),
      }
    }
    let result = cumulant_from_raw_moments(&mu, r)?;
    let expanded = call1("Expand", result);
    return crate::evaluator::evaluate_expr_to_expr(&expanded);
  }

  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => return symbolic(),
  };

  let n = items.len() as i128;
  let reals = machine_real_values(items);

  // raw_moment(j) = (1/n) Sum[x_i^j], evaluated symbolically/exactly.
  let raw_moment = |j: usize| -> Result<Expr, InterpreterError> {
    if let Some(xs) = &reals
      && let Some(sum) = machine_real_plus(
        &xs
          .iter()
          .map(|x| wolfram_powi(*x, j as i128))
          .collect::<Vec<f64>>(),
      )
    {
      return machine_real_quotient(sum, xs.len());
    }
    let mut terms = Vec::with_capacity(items.len());
    for item in items {
      let powered = pow2(item.clone(), Expr::Integer(j as i128));
      terms.push(crate::evaluator::evaluate_expr_to_expr(&powered)?);
    }
    let sum_expr = plus(terms);
    let div = div2(sum_expr, Expr::Integer(n));
    crate::evaluator::evaluate_expr_to_expr(&div)
  };

  // From the second one on the cumulants do not depend on the mean:
  // symbolic data is centered, with a vanishing first moment.
  if r >= 2
    && reals.is_none()
    && !items.iter().all(|i| expr_to_num(i).is_some())
  {
    let mut mu = vec![Expr::Integer(0), Expr::Integer(0)];
    for j in 2..=r {
      mu.push(central_moment_ast(&[
        args[0].clone(),
        Expr::Integer(j as i128),
      ])?);
    }
    return cumulant_from_raw_moments(&mu, r);
  }

  // Precompute raw moments mu'_1 .. mu'_r.
  let mut mu = Vec::with_capacity(r + 1);
  mu.push(Expr::Integer(0)); // index 0 unused
  for j in 1..=r {
    mu.push(raw_moment(j)?);
  }

  cumulant_from_raw_moments(&mu, r)
}

/// The r-th cumulant from raw moments mu[1..=r] via the recursion
///     k_n = mu'_n - Sum_{m=1}^{n-1} Binomial[n-1, m-1] k_m mu'_{n-m}
/// (mu[0] is an unused placeholder). All arithmetic stays symbolic.
fn cumulant_from_raw_moments(
  mu: &[Expr],
  r: usize,
) -> Result<Expr, InterpreterError> {
  let mut k: Vec<Expr> = Vec::with_capacity(r + 1);
  k.push(Expr::Integer(0)); // k[0] unused
  for nn in 1..=r {
    let mut acc = mu[nn].clone();
    for m in 1..nn {
      let binom =
        crate::functions::binomial_coeff((nn - 1) as i128, (m - 1) as i128);
      let term =
        times(vec![Expr::Integer(binom), k[m].clone(), mu[nn - m].clone()]);
      acc = minus2(acc, term);
      acc = crate::evaluator::evaluate_expr_to_expr(&acc)?;
    }
    k.push(acc);
  }
  Ok(k[r].clone())
}

/// Shared data handling for standardized moments. Constant samples have
/// undefined standardized moments without generating arithmetic messages.
fn standardized_moment_data(
  name: &str,
  data: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(data)
  {
    return Some(crate::evaluator::evaluate_function_call_ast(name, &[dense]));
  }
  let Expr::List(items) = data else {
    return None;
  };
  let short = items.len() == 1
    || (!items.is_empty()
      && items
        .iter()
        .all(|item| matches!(item, Expr::List(row) if row.is_empty())));
  if items.is_empty() || short {
    if short {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{name}::shlen: The argument "),
        data,
        " should have at least two elements.",
      ));
    }
    return Some(Ok(call1(name, data.clone())));
  }
  if let Expr::List(first) = &items[0]
    && items
      .iter()
      .all(|item| matches!(item, Expr::List(row) if row.len() == first.len()))
  {
    let results = (0..first.len())
      .map(|column| {
        let values = items
          .iter()
          .map(|item| {
            let Expr::List(row) = item else {
              unreachable!()
            };
            row[column].clone()
          })
          .collect();
        crate::evaluator::evaluate_function_call_ast(
          name,
          &[Expr::List(values)],
        )
      })
      .collect::<Result<Vec<_>, _>>();
    return Some(results.map(|values| Expr::List(values.into())));
  }
  if items
    .iter()
    .all(|item| crate::evaluator::pattern_matching::expr_equal(item, &items[0]))
  {
    return Some(Ok(id_expr("Indeterminate")));
  }
  None
}

/// Kurtosis[list] - CentralMoment[list, 4] / CentralMoment[list, 2]^2
/// `Skewness` and `Kurtosis` known without the moments: of multivariate
/// normal distributions, of the symmetric von Mises distribution, and of
/// noncentral F-ratio distributions with too few degrees of freedom.
fn known_shape_moment(which: &str, dist: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = dist else {
    return None;
  };
  let skewness = which == "Skewness";
  match (name.as_str(), &args[..]) {
    // The third moment exists for the normal limit alone.
    ("StableDistribution", [_, a, _, _, _]) => {
      Some(crate::functions::primitive_rules::form(
        "Piecewise[{{v$, a$ == 2}}, Indeterminate]",
        &[
          ("a$", a),
          ("v$", &Expr::Integer(if skewness { 0 } else { 3 })),
        ],
      ))
    }
    ("MultinormalDistribution", [Expr::List(mean), Expr::List(_)]) => {
      let each = Expr::Integer(if skewness { 0 } else { 3 });
      Some(Expr::List(vec![each; mean.len()].into()))
    }
    ("VonMisesDistribution", [_, _]) if skewness => Some(Expr::Integer(0)),
    // The location changes neither.
    ("FrechetDistribution", [a, b, _]) => {
      crate::evaluator::evaluate_function_call_ast(
        which,
        &[call("FrechetDistribution", vec![a.clone(), b.clone()])],
      )
      .ok()
    }
    ("SuzukiDistribution", [_, n]) => {
      let form = crate::syntax::string_to_expr(if skewness {
        "(2 Sqrt[Pi] (-6 E^n^2 + 3 E^(3 n^2) + Pi))/(4 E^n^2 - Pi)^(3/2)"
      } else {
        "(32 E^(6 n^2) + 24 E^n^2 Pi - 24 E^(3 n^2) Pi - 3 Pi^2)/\
         (4 E^n^2 - Pi)^2"
      })
      .ok()?;
      crate::evaluator::evaluate_expr_to_expr(
        &crate::syntax::substitute_variable(&form, "n", n),
      )
      .ok()
    }
    ("WaringYuleDistribution", [a] | [a, _]) => {
      let least = if skewness { 3 } else { 4 };
      let value = match (skewness, args.len()) {
        (true, 1) => "(Sqrt[a$ - 2] (1 + a$)^2)/((a$ - 3) a$)",
        (false, 1) => {
          "((a$ - 2) (11 + a$ (-6 + a$ (12 + a$))))/((a$ - 4) (a$ - 3) a$)"
        }
        (true, _) => {
          "((1 + a$) (-1 + a$ + 2 b$))/((a$ - 3) \
           Sqrt[(a$ b$ (-1 + a$ + b$))/(a$ - 2)])"
        }
        (false, _) => {
          "((a$ - 2) ((a$ - 1)^2 a$ (5 + a$) + 3 (a$ - 1) (2 + a$ + 3 a$^2) \
           b$ + 3 (2 + a$ + 3 a$^2) b$^2))/((a$ - 4) (a$ - 3) a$ b$ \
           (-1 + a$ + b$))"
        }
      };
      let b = args.get(1).cloned().unwrap_or(Expr::Integer(1));
      Some(crate::functions::primitive_rules::form(
        &format!("Piecewise[{{{{{value}, a$ > {least}}}}}, Indeterminate]"),
        &[("a$", a), ("b$", &b)],
      ))
    }
    ("NoncentralFRatioDistribution", [_, m, _]) => {
      let least = if skewness { 6.0 } else { 8.0 };
      try_eval_to_f64(m)
        .is_some_and(|m| m > 0.0 && m <= least)
        .then(|| id_expr("Indeterminate"))
    }
    _ => None,
  }
}

pub fn kurtosis_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("Kurtosis", args));
  }
  if let Some(call) = moment_data_refusal("Kurtosis", args) {
    return Ok(call);
  }
  if let Some(result) = multinomial_shape("Kurtosis", &args[0]) {
    return result;
  }
  if let Some(result) = standardized_moment_data("Kurtosis", &args[0]) {
    return result;
  }
  if let Some(value) = known_shape_moment("Kurtosis", &args[0]) {
    return Ok(value);
  }
  // Only data (a list) and distributions (calls) have moments.
  if !matches!(&args[0], Expr::List(_) | Expr::Association(_))
    && !matches!(&args[0], Expr::FunctionCall { name, .. }
    if name.ends_with("Distribution")
      || matches!(
        name.as_str(),
        "WeightedData" | "TimeSeries" | "TemporalData" | "EventData"
          | "SparseArray" | "QuantityArray" | "Dataset"
      ))
  {
    return Ok(unevaluated("Kurtosis", args));
  }
  // Skellam: Kurtosis = 3 + 1/(a+b). Built directly because the generic
  // moment-ratio Expand mangles the multi-parameter denominator.
  if let Some((a, b)) = skellam_params(&args[0]) {
    let a_plus_b = plus2(a, b);
    let result = plus2(Expr::Integer(3), div2(Expr::Integer(1), a_plus_b));
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  // PolyaAeppli: Kurtosis = 3 + (1 + 10 p + p^2)/((1 + p) t).
  if let Some((t, p)) = two_params_of(&args[0], "PolyaAeppliDistribution") {
    let num = plus2(
      plus2(Expr::Integer(1), times2(Expr::Integer(10), p.clone())),
      pow2(p.clone(), Expr::Integer(2)),
    );
    let den = times2(plus2(Expr::Integer(1), p), t);
    let result = plus2(Expr::Integer(3), div2(num, den));
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  // Geometric: Kurtosis = 3 + (6 - 6 p + p^2)/(1 - p).
  if let Some(p) = one_param_of(&args[0], "GeometricDistribution") {
    let num = plus2(
      plus2(Expr::Integer(6), times2(Expr::Integer(-6), p.clone())),
      pow2(p.clone(), Expr::Integer(2)),
    );
    let den = minus2(Expr::Integer(1), p);
    let result = plus2(Expr::Integer(3), div2(num, den));
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  // Negative-binomial family: Kurtosis = 3 + (6 - 6 p + p^2)/(scale (1 - p)),
  // scale = r (NegativeBinomial) or n (Pascal). Binomial has its own numerator.
  {
    let one_minus_p = |p: &Expr| minus2(Expr::Integer(1), p.clone());
    // 6 - 6 p + p^2
    let nb_num = |p: &Expr| {
      plus2(
        plus2(Expr::Integer(6), times2(Expr::Integer(-6), p.clone())),
        pow2(p.clone(), Expr::Integer(2)),
      )
    };
    let three_plus = |num, den| plus2(Expr::Integer(3), div2(num, den));
    if let Some((r, p)) =
      two_params_of(&args[0], "NegativeBinomialDistribution")
    {
      let result = three_plus(nb_num(&p), times2(one_minus_p(&p), r));
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    if let Some((n, p)) = two_params_of(&args[0], "PascalDistribution") {
      let result = three_plus(nb_num(&p), times2(n, one_minus_p(&p)));
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    if let Some((n, p)) = two_params_of(&args[0], "BinomialDistribution") {
      // 3 + (1 - 6 (1 - p) p)/(n (1 - p) p)
      let num = minus2(
        Expr::Integer(1),
        times(vec![Expr::Integer(6), one_minus_p(&p), p.clone()]),
      );
      let den = times(vec![n, one_minus_p(&p), p.clone()]);
      let result = three_plus(num, den);
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
  }
  if let Some(result) = closed_form(&args[0], &Property::Kurtosis) {
    return Ok(result);
  }
  let m4 = central_moment_ast(&[args[0].clone(), Expr::Integer(4)])?;
  // Without the moments there is no quotient to show.
  if matches!(&m4, Expr::FunctionCall { name, .. } if name == "CentralMoment") {
    return Ok(unevaluated("Kurtosis", args));
  }
  let m2 = central_moment_ast(&[args[0].clone(), Expr::Integer(2)])?;
  // Compute m4 / m2^2 symbolically
  let m2_squared = pow2(m2, Expr::Integer(2));
  let result = div2(m4, m2_squared);
  let result = maybe_expand_for_distribution(&args[0], result);
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// For distribution arguments, distribute the moment-ratio division so that
/// e.g. `(m + 3 m^2)/m^2` reduces to Wolfram's `3 + m^(-1)`. Numeric (list)
/// results are unaffected.
fn maybe_expand_for_distribution(arg: &Expr, result: Expr) -> Expr {
  if as_distribution(arg).is_some() {
    call1("Expand", result)
  } else {
    result
  }
}

/// Skewness[list] - CentralMoment[list, 3] / CentralMoment[list, 2]^(3/2)
pub fn skewness_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("Skewness", args));
  }
  if let Some(call) = moment_data_refusal("Skewness", args) {
    return Ok(call);
  }
  if let Some(result) = multinomial_shape("Skewness", &args[0]) {
    return result;
  }
  if let Some(result) = standardized_moment_data("Skewness", &args[0]) {
    return result;
  }
  if let Some(value) = known_shape_moment("Skewness", &args[0]) {
    return Ok(value);
  }
  // Only data (a list) and distributions (calls) have moments.
  if !matches!(&args[0], Expr::List(_) | Expr::Association(_))
    && !matches!(&args[0], Expr::FunctionCall { name, .. }
    if name.ends_with("Distribution")
      || matches!(
        name.as_str(),
        "WeightedData" | "TimeSeries" | "TemporalData" | "EventData"
          | "SparseArray" | "QuantityArray" | "Dataset"
      ))
  {
    return Ok(unevaluated("Skewness", args));
  }
  // Skellam: Skewness = (a-b)/(a+b)^(3/2). Built directly so the compact form
  // is preserved (the generic moment-ratio Expand would distribute it).
  if let Some((a, b)) = skellam_params(&args[0]) {
    let result = div2(
      minus2(a.clone(), b.clone()),
      pow2(plus2(a, b), div2(Expr::Integer(3), Expr::Integer(2))),
    );
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  // PolyaAeppli: Skewness = (1 + 4 p + p^2)/((1 + p) Sqrt[(1 + p) t]).
  if let Some((t, p)) = two_params_of(&args[0], "PolyaAeppliDistribution") {
    let one_plus_p = plus2(Expr::Integer(1), p.clone());
    let num = plus2(
      plus2(Expr::Integer(1), times2(Expr::Integer(4), p.clone())),
      pow2(p, Expr::Integer(2)),
    );
    let sqrt = call1("Sqrt", times2(one_plus_p.clone(), t));
    let den = times2(one_plus_p, sqrt);
    let result = div2(num, den);
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  // The gamma family is as skewed as its shape says, whatever its scale:
  // 2/Sqrt[a].
  if let Some((shape, _)) = two_params_of(&args[0], "GammaDistribution")
    .or_else(|| two_params_of(&args[0], "ErlangDistribution"))
  {
    let result = div2(Expr::Integer(2), call1("Sqrt", shape));
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  if one_param_of(&args[0], "ExponentialDistribution").is_some() {
    return Ok(Expr::Integer(2));
  }
  // Beta: Skewness = 2 (b - a) Sqrt[1 + a + b]/(Sqrt[a] Sqrt[b] (2 + a + b)).
  if let Some((a, b)) = two_params_of(&args[0], "BetaDistribution") {
    let sum = |n: i128| plus(vec![Expr::Integer(n), a.clone(), b.clone()]);
    let result = div2(
      times(vec![
        Expr::Integer(2),
        minus2(b.clone(), a.clone()),
        call1("Sqrt", sum(1)),
      ]),
      times(vec![
        call1("Sqrt", a.clone()),
        call1("Sqrt", b.clone()),
        sum(2),
      ]),
    );
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  // Geometric: Skewness = (2 - p)/Sqrt[1 - p]. Built directly to preserve the
  // compact form (the generic moment ratio leaves CentralMoment unevaluated).
  if let Some(p) = one_param_of(&args[0], "GeometricDistribution") {
    let sqrt = call1("Sqrt", minus2(Expr::Integer(1), p.clone()));
    let result = div2(minus2(Expr::Integer(2), p), sqrt);
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  // Negative-binomial family: Skewness = (2 - p)/Sqrt[scale (1 - p)], with the
  // scale being r (NegativeBinomial) or n (Pascal). Binomial has the (1 - 2 p)
  // form. Built directly so the compact shapes are preserved.
  {
    let sqrt = |e| call1("Sqrt", e);
    let one_minus_p = |p: &Expr| minus2(Expr::Integer(1), p.clone());
    if let Some((r, p)) =
      two_params_of(&args[0], "NegativeBinomialDistribution")
    {
      let result = div2(
        minus2(Expr::Integer(2), p.clone()),
        sqrt(times2(one_minus_p(&p), r)),
      );
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    if let Some((n, p)) = two_params_of(&args[0], "PascalDistribution") {
      let result = div2(
        minus2(Expr::Integer(2), p.clone()),
        sqrt(times2(n, one_minus_p(&p))),
      );
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    if let Some((n, p)) = two_params_of(&args[0], "BinomialDistribution") {
      let num = minus2(Expr::Integer(1), times2(Expr::Integer(2), p.clone()));
      let scale = times(vec![n, one_minus_p(&p), p.clone()]);
      let result = div2(num, sqrt(scale));
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
  }
  if let Some(result) = closed_form(&args[0], &Property::Skewness) {
    return Ok(result);
  }
  let m3 = central_moment_ast(&[args[0].clone(), Expr::Integer(3)])?;
  if matches!(&m3, Expr::FunctionCall { name, .. } if name == "CentralMoment") {
    return Ok(unevaluated("Skewness", args));
  }
  let m2 = central_moment_ast(&[args[0].clone(), Expr::Integer(2)])?;
  // Skewness = m3 * m2^(-3/2). For a numeric list wolframscript evaluates the
  // reciprocal power *directly* (m2^(-3/2) via powf(-1.5)), not as the two-step
  // 1/m2^(3/2); for machine-real moments those differ by one ULP. Build the
  // m3 * m2^(-3/2) form for lists so the value matches wolframscript
  // (Skewness[{1.1, 1.2, 1.4, 2.1, 2.4}] == 0.4070412816074878), while
  // distributions keep the m3 / m2^(3/2) shape their symbolic output relies on.
  let moments_inexact =
    matches!(&m2, Expr::Real(_)) || matches!(&m3, Expr::Real(_));
  let result = if moments_inexact {
    let m2_pow = pow2(
      m2,
      call("Rational", vec![Expr::Integer(-3), Expr::Integer(2)]),
    );
    times2(m3, m2_pow)
  } else {
    // Compute m3 / m2^(3/2) symbolically
    let m2_pow = pow2(m2, div2(Expr::Integer(3), Expr::Integer(2)));
    maybe_expand_for_distribution(&args[0], div2(m3, m2_pow))
  };
  crate::evaluator::evaluate_expr_to_expr(&result)
}

/// RootMeanSquare[list] - Sqrt[Mean[list^2]]
/// RootMeanSquare[{1, 2, 3}] => Sqrt[14/3]
/// RootMeanSquare[{1.0, 2.0, 3.0}] => 2.160246899469287
pub fn root_mean_square_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RootMeanSquare expects exactly 1 argument".into(),
    ));
  }
  // A SparseArray argument is handled via its dense form.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    return root_mean_square_ast(&[dense]);
  }
  // A matrix (list of lists) is reduced column-wise: RootMeanSquare[data] =
  // Sqrt[Mean[data^2]], where the element-wise square and column-wise Mean
  // give one value per column.
  if let Expr::List(items) = &args[0]
    && !items.is_empty()
    && items.iter().all(|r| matches!(r, Expr::List(_)))
  {
    let squared = pow(args[0].clone(), Expr::Integer(2));
    let mean = call1("Mean", squared);
    let sqrt = call1("Sqrt", mean);
    return crate::evaluator::evaluate_expr_to_expr(&sqrt);
  }
  match &args[0] {
    Expr::List(items) => {
      // An empty list stays unevaluated (matching wolframscript).
      if items.is_empty() {
        return Ok(unevaluated("RootMeanSquare", args));
      }
      // Try all-integer exact path
      let mut all_int = true;
      let mut int_vals: Vec<i128> = Vec::new();
      let mut has_real = false;
      for item in items {
        match item {
          Expr::Integer(n) => int_vals.push(*n),
          Expr::Real(_) => {
            all_int = false;
            has_real = true;
            break;
          }
          _ => {
            all_int = false;
            break;
          }
        }
      }
      if all_int && !int_vals.is_empty() {
        let n = int_vals.len() as i128;
        let sum_sq: i128 = int_vals.iter().map(|x| x * x).sum();
        // RMS = Sqrt[sum_sq / n]
        let (numer, denom) = rat_reduce(sum_sq, n);
        // Check if numer/denom is a perfect square
        if denom == 1 {
          let root = (numer as f64).sqrt() as i128;
          if root * root == numer {
            return Ok(Expr::Integer(root));
          }
          // Evaluate so the radical is reduced (e.g. Sqrt[8] -> 2 Sqrt[2]).
          return crate::evaluator::evaluate_expr_to_expr(&make_sqrt(
            Expr::Integer(numer),
          ));
        }
        // Sqrt[Rational[numer, denom]], evaluated so it reduces to Wolfram's
        // form (e.g. Sqrt[25/2] -> 5/Sqrt[2]).
        return crate::evaluator::evaluate_expr_to_expr(&make_sqrt(
          make_rational(numer, denom),
        ));
      }
      if items.iter().any(is_inexact_number) {
        let mut vals = Vec::new();
        for item in items {
          if let Some(v) = expr_to_num(item) {
            vals.push(v);
          } else {
            return Ok(unevaluated("RootMeanSquare", args));
          }
        }
        let n = vals.len() as f64;
        let mean_sq = vals.iter().map(|x| x * x).sum::<f64>() / n;
        return Ok(Expr::Real(mean_sq.sqrt()));
      }
      let _ = has_real;
      // Exact but not all whole — a Rational among them, say. Sqrt of the
      // mean square, evaluated so the radical reduces the way Wolfram writes
      // it.
      let squares: Vec<Expr> = items
        .iter()
        .map(|item| pow(item.clone(), Expr::Integer(2)))
        .collect();
      let mean_square = div(plus(squares), Expr::Integer(items.len() as i128));
      Ok(crate::evaluator::evaluate_expr_to_expr(&make_sqrt(
        mean_square,
      ))?)
    }
    _ => Ok(unevaluated("RootMeanSquare", args)),
  }
}

/// Floor of a rational number num/den
pub fn rational_floor(num: i128, den: i128) -> i128 {
  if den == 0 {
    return 0; // shouldn't happen, caller checks
  }
  // Normalize sign so den > 0
  let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
  if num >= 0 {
    num / den
  } else {
    // For negative: floor division
    (num - den + 1) / den
  }
}

/// Ceiling of a rational number num/den
pub fn rational_ceil(num: i128, den: i128) -> i128 {
  if den == 0 {
    return 0;
  }
  let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
  if num >= 0 {
    (num + den - 1) / den
  } else {
    num / den
  }
}

/// Quantile[list, q] - the q-th quantile of the list
/// Quantile[list, {q1, q2, ...}] - multiple quantiles
pub fn quantile_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 && args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "Quantile expects 2 or 3 arguments".into(),
    ));
  }
  // A SparseArray data argument is handled via its dense form.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    let mut new_args = args.to_vec();
    new_args[0] = dense;
    return quantile_ast(&new_args);
  }
  // A truncated distribution maps the requested quantile onto the base
  // distribution's scale.
  if args.len() == 2
    && let Some(value) =
      truncated_distribution_value("Quantile", &args[0], &args[1])?
  {
    return Ok(value);
  }
  // A censored distribution clamps the base quantile to the range.
  if args.len() == 2
    && let Some(value) =
      censored_distribution_value("Quantile", &args[0], &args[1])?
  {
    return Ok(value);
  }
  // The probability q must lie in [0, 1]. A numeric q outside that range is
  // always rejected with nquan (rather than silently computing a clamped
  // result). For plain data a symbolic q is also rejected, whereas a
  // distribution accepts a symbolic q (yielding a ConditionalExpression).
  let q_invalid = |e: &Expr, data_is_list: bool| -> bool {
    match try_eval_to_f64(e) {
      Some(v) => !(0.0..=1.0).contains(&v),
      None => data_is_list || crate::functions::predicate_ast::is_numeric_q(e),
    }
  };
  let data_is_list = matches!(&args[0], Expr::List(_));
  let invalid = match &args[1] {
    Expr::List(ps) => ps.iter().any(|p| q_invalid(p, data_is_list)),
    other => q_invalid(other, data_is_list),
  };
  if invalid && !data_is_list {
    // A distribution has no quantile there; the others of a list do.
    return match &args[1] {
      Expr::List(ps) => Ok(Expr::List(
        ps.iter()
          .map(|p| {
            let mut one = args.to_vec();
            one[1] = p.clone();
            quantile_ast(&one)
          })
          .collect::<Result<_, _>>()?,
      )),
      _ => Ok(unevaluated("Quantile", args)),
    };
  }
  if invalid {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "Quantile::nquan: The Quantile specification ",
      &args[1],
      " should be a number or a list of numbers between 0 and 1.",
    ));
    return Ok(unevaluated("Quantile", args));
  }
  // The parameters are a 2 x 2 matrix or a pair of real numbers.
  if let Some(parameters) = args.get(2)
    && !matches!(&args[0], Expr::FunctionCall { name, .. }
      if name.ends_with("Distribution"))
  {
    let real_pair = |e: &Expr| {
      matches!(e, Expr::List(p) if p.len() == 2
        && p.iter().all(|v| try_eval_to_f64(v).is_some()))
    };
    let valid = real_pair(parameters)
      || matches!(parameters, Expr::List(rows)
        if rows.len() == 2 && rows.iter().all(real_pair));
    if !valid {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Quantile::parm: The Quantile parameters ",
        parameters,
        " should be given as a 2 x 2 matrix of real numbers \
         {{a,b},{c,d}} or as a pair of real plot point parameters {a,b}.",
      ));
      return Ok(unevaluated("Quantile", args));
    }
  }
  // ErlangDistribution[k, λ] == GammaDistribution[k, 1/λ]
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "ErlangDistribution"
    && dargs.len() == 2
  {
    let gamma = call("GammaDistribution", erlang_gamma_dargs(dargs)?);
    let mut new_args = args.to_vec();
    new_args[0] = gamma;
    return quantile_ast(&new_args);
  }
  // Extended parametrizations; a list of probabilities maps elementwise.
  if args.len() == 2
    && let Expr::FunctionCall { name, args: dargs } = &args[0]
    && crate::functions::math_ast::extended_distributions::is_extended_form(
      name,
      dargs.len(),
    )
  {
    if let Expr::List(qs) = &args[1] {
      let values = qs
        .iter()
        .map(|q| quantile_ast(&[args[0].clone(), q.clone()]))
        .collect::<Result<Vec<_>, _>>()?;
      return Ok(Expr::List(values.into()));
    }
    if let Some(r) =
      crate::functions::math_ast::extended_distributions::extended_property(
        "Quantile",
        name,
        dargs,
        Some(&args[1]),
      )
    {
      return r;
    }
  }
  if args.len() == 2
    && !matches!(&args[1], Expr::List(_))
    && let Expr::FunctionCall { name, args: dargs } = &args[0]
    && let Some(r) =
      crate::functions::math_ast::numeric_distributions::numeric_distribution_property(
        "Quantile", name, dargs, &args[1],
      )
  {
    return r;
  }
  if args.len() == 2
    && let Expr::FunctionCall { name, args: dargs } = &args[0]
    && let Some(value) =
      super::symbolic_quantiles::symbolic_quantile(name, dargs, &args[1])
  {
    return Ok(value);
  }
  // Quantile[WakebyDistribution[...], q] — quantile-defined form.
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "WakebyDistribution"
    && args.len() == 2
    && !matches!(&args[1], Expr::List(_))
  {
    return wakeby_quantile(dargs, &args[1]);
  }
  // Quantile[dist, {p1, p2, ...}] for a distribution head threads over the
  // probability list (the second argument of Quantile is always a scalar
  // probability, so a list there always means "evaluate at each").
  if args.len() == 2
    && matches!(&args[0], Expr::FunctionCall { .. })
    && let Expr::List(ps) = &args[1]
  {
    let results: Result<Vec<Expr>, InterpreterError> = ps
      .iter()
      .map(|p| quantile_ast(&[args[0].clone(), p.clone()]))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // 3-argument parametric form Quantile[list, q, {{a,b},{c,d}}] (Hyndman-Fan).
  // The parameter list must be {{a,b},{c,d}} with exact numeric entries; the
  // 2-argument form is the special case {{0,0},{1,0}}.
  if args.len() == 3 {
    let params = match &args[2] {
      Expr::List(rows)
        if rows.len() == 2
          && matches!(&rows[0], Expr::List(r) if r.len() == 2)
          && matches!(&rows[1], Expr::List(r) if r.len() == 2) =>
      {
        let (Expr::List(r0), Expr::List(r1)) = (&rows[0], &rows[1]) else {
          unreachable!()
        };
        (r0[0].clone(), r0[1].clone(), r1[0].clone(), r1[1].clone())
      }
      // A bare pair of "plot point" parameters {a, b} is shorthand for
      // {{a, b}, {0, 1}}.
      Expr::List(pair)
        if pair.len() == 2
          && pair.iter().all(|e| try_eval_to_f64(e).is_some()) =>
      {
        (
          pair[0].clone(),
          pair[1].clone(),
          Expr::Integer(0),
          Expr::Integer(1),
        )
      }
      _ => {
        return Ok(unevaluated("Quantile", args));
      }
    };
    let items = match &args[0] {
      Expr::List(items) if !items.is_empty() => items,
      _ => {
        return Ok(unevaluated("Quantile", args));
      }
    };
    let mut sorted: Vec<&Expr> = items.iter().collect();
    sorted.sort_by(|a, b| {
      if let Some(order) =
        crate::functions::list_helpers_ast::sorting::exact_real_cmp(a, b)
      {
        return order;
      }
      try_eval_to_f64(a)
        .partial_cmp(&try_eval_to_f64(b))
        .unwrap_or(std::cmp::Ordering::Equal)
    });
    let (a, b, c, d) = params;
    if let Expr::List(qs) = &args[1] {
      let results: Result<Vec<Expr>, _> = qs
        .iter()
        .map(|q| quantile_parametric(&sorted, q, &a, &b, &c, &d))
        .collect();
      return Ok(Expr::List(results?.into()));
    }
    return quantile_parametric(&sorted, &args[1], &a, &b, &c, &d);
  }
  // Quantile[dist, q] for a distribution — first try closed-form heads,
  // then fall back to the numerical CDF-inversion for ProbabilityDistribution.
  if let Expr::FunctionCall { name, args: dargs } = &args[0] {
    if let Some(result) =
      quantile_distribution_closed_form(name, dargs, &args[1])
    {
      return Ok(result);
    }
    if let Some(result) = quantile_distribution_numeric(name, dargs, &args[1])?
    {
      return Ok(result);
    }
  }
  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Ok(unevaluated("Quantile", args));
    }
  };

  // Sort the items numerically
  let mut sorted: Vec<&Expr> = items.iter().collect();
  sorted.sort_by(|a, b| {
    if let Some(order) =
      crate::functions::list_helpers_ast::sorting::exact_real_cmp(a, b)
    {
      return order;
    }
    let fa = try_eval_to_f64(a);
    let fb = try_eval_to_f64(b);
    fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal)
  });

  // Handle list of quantiles
  if let Expr::List(qs) = &args[1] {
    let results: Vec<Expr> =
      qs.iter().map(|q| quantile_single(&sorted, q)).collect();
    return Ok(Expr::List(results.into()));
  }

  Ok(quantile_single(&sorted, &args[1]))
}

fn quantile_single(sorted: &[&Expr], q: &Expr) -> Expr {
  let n = sorted.len();
  // Default Quantile uses Type 1 (inverse of CDF)
  // Index = Ceiling[q * n]
  let q_val = match q {
    Expr::Integer(n) => *n as f64,
    Expr::Real(f) => *f,
    Expr::FunctionCall { name, args: rargs }
      if name == "Rational" && rargs.len() == 2 =>
    {
      if let (Expr::Integer(num), Expr::Integer(den)) = (&rargs[0], &rargs[1]) {
        *num as f64 / *den as f64
      } else {
        return call(
          "Quantile",
          vec![
            Expr::List(sorted.iter().copied().cloned().collect()),
            q.clone(),
          ],
        );
      }
    }
    _ if let Some(value) = try_eval_to_f64(q) => value,
    _ => {
      return call(
        "Quantile",
        vec![
          Expr::List(sorted.iter().copied().cloned().collect()),
          q.clone(),
        ],
      );
    }
  };

  let idx = (q_val * n as f64).ceil() as usize;
  let idx = idx.max(1).min(n);
  sorted[idx - 1].clone()
}

/// Hyndman-Fan parametric quantile Quantile[list, q, {{a,b},{c,d}}].
/// With s = Sort[list] and n = Length[list]:
///   x = a + (n + b) q,  k = Floor[x],  frac = x - k
///   frac == 0 → s[[clamp(k)]]
///   else      → s[[clamp(k)]] + (c + d frac) (s[[clamp(k+1)]] - s[[clamp(k)]])
/// where clamp pins indices to [1, n]. All arithmetic runs through the
/// evaluator so exact rationals stay exact and machine reals propagate.
fn quantile_parametric(
  sorted: &[&Expr],
  q: &Expr,
  a: &Expr,
  b: &Expr,
  c: &Expr,
  d: &Expr,
) -> Result<Expr, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as ev;
  let plus = |x: Expr, y: Expr| plus(vec![x, y]);
  let times = |x: Expr, y: Expr| times(vec![x, y]);
  // q must be numeric (Integer, Rational, or Real); otherwise leave symbolic.
  if try_eval_to_f64(q).is_none() {
    return Ok(call(
      "Quantile",
      vec![
        Expr::List(sorted.iter().copied().cloned().collect()),
        q.clone(),
        Expr::List(
          vec![
            Expr::List(vec![a.clone(), b.clone()].into()),
            Expr::List(vec![c.clone(), d.clone()].into()),
          ]
          .into(),
        ),
      ],
    ));
  }
  let n = sorted.len() as i128;
  // x = a + (n + b) * q
  let nb = ev(&plus(Expr::Integer(n), b.clone()))?;
  let x = ev(&plus(a.clone(), times(nb, q.clone())))?;
  // k = Floor[x]
  let k_expr = ev(&call1("Floor", x.clone()))?;
  let k = match &k_expr {
    Expr::Integer(v) => *v,
    other => try_eval_to_f64(other).map_or(0, |f| f.floor() as i128),
  };
  // frac = x - k
  let frac = ev(&plus(x, Expr::Integer(-k)))?;
  let frac_is_zero = matches!(&frac, Expr::Integer(0))
    || matches!(&frac, Expr::Real(f) if *f == 0.0);
  let clamp = |i: i128| -> usize { i.max(1).min(n) as usize };
  let lo_idx = clamp(k);
  let lo = sorted[lo_idx - 1].clone();
  if frac_is_zero {
    return Ok(lo);
  }
  let hi_idx = clamp(k + 1);
  // At the boundaries (x <= 1 or x >= n) the clamped lower and upper indices
  // coincide, so the result is exactly that data element — there is no
  // interpolation and the (inexact) fractional part of x must not leak in.
  // wolframscript keeps e.g. Quantile[{1,2,3,4}, 0.9, {{1/2,0},{0,1}}] = 4
  // (exact), not 4., because lo + w*(hi - lo) collapses to lo when hi == lo.
  if hi_idx == lo_idx {
    return Ok(lo);
  }
  let hi = sorted[hi_idx - 1].clone();
  // w = c + d * frac. When d is exactly zero there is no interpolation, so
  // the weight is just c — and the (inexact) fractional part of x must not
  // leak into the result. wolframscript keeps e.g.
  // Quantile[{1,2,3,4,5}, 0.5, {{0,0},{1,0}}] = 3 (exact), not 3., because
  // the d*frac term drops out entirely rather than producing 0.*0.5 = 0.
  let w = if matches!(d, Expr::Integer(0)) {
    c.clone()
  } else {
    ev(&plus(c.clone(), times(d.clone(), frac)))?
  };
  // result = lo + w * (hi - lo)
  let diff = ev(&plus(hi, times(Expr::Integer(-1), lo.clone())))?;
  ev(&plus(lo, times(w, diff)))
}

// ─── Moment ──────────────────────────────────────────────────────────

/// `Mean`, `Variance` or `Covariance` of a multivariate Student distribution:
/// the location above one degree of freedom, and `n/(n - 2)` times the scale
/// matrix above two.
fn multivariate_t_moment(
  dargs: &[Expr],
  which: &str,
) -> Result<Option<Expr>, InterpreterError> {
  let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e);
  let Some((location, scale, n)) =
    super::distributions::multivariate_t_parameters(dargs)
  else {
    return Ok(None);
  };
  let (value, least) = if which == "Mean" {
    (Expr::List(location.into()), 1)
  } else {
    let of = if which == "Variance" {
      call1("Diagonal", scale)
    } else {
      scale
    };
    let factor = div2(n.clone(), plus2(Expr::Integer(-2), n.clone()));
    let value = if crate::functions::math_ast::try_eval_to_f64(&n)
      .is_some_and(|n| n <= 2.0)
    {
      id_expr("Indeterminate")
    } else {
      eval(&times2(factor, of))?
    };
    (value, 2)
  };
  eval(&call(
    "Piecewise",
    vec![
      Expr::List(
        vec![Expr::List(
          vec![
            value,
            Expr::Comparison {
              operands: vec![n, Expr::Integer(least)],
              operators: vec![ComparisonOp::Greater],
            },
          ]
          .into(),
        )]
        .into(),
      ),
      id_expr("Indeterminate"),
    ],
  ))
  .map(Some)
}

/// The moments of a normal distribution of an order that is no number: one
/// form for even orders, another for the rest.
fn normal_moment_of_symbolic_order(
  args: &[Expr],
  central: bool,
) -> Option<Expr> {
  let [dist, r] = args else {
    return None;
  };
  if matches!(r, Expr::List(_) | Expr::String(_))
    || matches!(r, Expr::Identifier(s)
      if matches!(s.as_str(), "Infinity" | "ComplexInfinity" | "Indeterminate"))
    || crate::functions::predicate_ast::is_numeric_q(r)
  {
    return None;
  }
  let (m, s) = two_params_of(dist, "NormalDistribution")?;
  let int = Expr::Integer;
  let half = |e: Expr| div2(e, int(2));
  let double_factorial = |e: Expr| call1("Factorial2", e);
  let even = Expr::Comparison {
    operands: vec![call("Mod", vec![r.clone(), int(2)]), int(0)],
    operators: vec![ComparisonOp::Equal],
  };
  let at_even = times2(
    pow2(s.clone(), r.clone()),
    double_factorial(plus2(int(-1), r.clone())),
  );
  let (piece, condition, rest) = if central {
    let nonnegative = Expr::Comparison {
      operands: vec![r.clone(), int(0)],
      operators: vec![ComparisonOp::GreaterEqual],
    };
    (at_even, call("And", vec![even, nonnegative]), int(0))
  } else if matches!(m, Expr::Integer(0)) {
    (at_even, even, int(0))
  } else {
    let z = neg1(half(div2(pow2(m.clone(), int(2)), pow2(s.clone(), int(2)))));
    let confluent =
      |a: Expr, b: Expr| call("Hypergeometric1F1", vec![a, b, z.clone()]);
    (
      times2(at_even, confluent(neg1(half(r.clone())), half(int(1)))),
      even,
      times(vec![
        m,
        pow2(s, plus2(int(-1), r.clone())),
        double_factorial(r.clone()),
        confluent(half(plus2(int(1), neg1(r.clone()))), half(int(3))),
      ]),
    )
  };
  Some(call(
    "Piecewise",
    vec![
      Expr::List(vec![Expr::List(vec![piece, condition].into())].into()),
      rest,
    ],
  ))
}

/// Moment[data, r] — the r-th raw moment: Sum[x_i^r] / n.
pub fn moment_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("Moment", args));
  }
  if has_no_moments(&args[0]) && matches!(args[1], Expr::Integer(r) if r > 0) {
    return Ok(id_expr("Indeterminate"));
  }

  // The mixed moment of independent components is the product of theirs.
  if let Some(components) = independent_components(&args[0]) {
    let Expr::List(orders) = &args[1] else {
      return Ok(unevaluated("Moment", args));
    };
    if orders.len() != components.len() {
      return Ok(unevaluated("Moment", args));
    }
    let factors = components
      .into_iter()
      .zip(orders)
      .map(|(c, order)| moment_ast(&[c, order.clone()]))
      .collect::<Result<Vec<_>, _>>()?;
    return crate::evaluator::evaluate_function_call_ast("Times", &factors);
  }
  if let Some(moment) = normal_moment_of_symbolic_order(args, false) {
    return crate::evaluator::evaluate_expr_to_expr(&moment);
  }
  // The moments of a chi-square distribution are rising factorials.
  if let Some(k) = one_param_of(&args[0], "ChiSquareDistribution")
    && !crate::syntax::contains_inexact(&k)
  {
    match &args[1] {
      Expr::Integer(r @ 1..=64)
        if !crate::functions::predicate_ast::is_numeric_q(&k) =>
      {
        let product = times(
          (0..*r)
            .map(|i| plus2(Expr::Integer(2 * i), k.clone()))
            .collect(),
        );
        return crate::evaluator::evaluate_function_call_ast(
          "Factor",
          &[product],
        );
      }
      Expr::Identifier(n)
        if !matches!(n.as_str(), "Infinity" | "Indeterminate") =>
      {
        return crate::evaluator::evaluate_expr_to_expr(&times2(
          pow2(Expr::Integer(2), args[1].clone()),
          call(
            "Pochhammer",
            vec![div2(k, Expr::Integer(2)), args[1].clone()],
          ),
        ));
      }
      _ => {}
    }
  }
  // Distribution form: Moment[dist, n] = E[x^n].
  if let Some(dist) = as_distribution(&args[0])
    && let Some(result) = distribution_moment(dist, &args[1], false)?
  {
    return Ok(result);
  }

  if let Some(call) = moment_data_refusal("Moment", args) {
    return Ok(call);
  }
  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => {
      return Ok(unevaluated("Moment", args));
    }
  };

  let r = &args[1];

  // Machine-real data with an integer order: the mean of the powers in f64.
  if let Expr::Integer(order) = r
    && let Some(xs) = machine_real_values(items)
  {
    let powers: Vec<f64> =
      xs.iter().map(|x| wolfram_powi(*x, *order)).collect();
    if powers.iter().all(|p| p.is_finite()) {
      return Ok(Expr::Real(machine_real_mean(&powers)));
    }
  }

  if let Some(one) = zeroth_machine_moment(args) {
    return Ok(one);
  }
  // Raise each element to power r and evaluate, then compute mean
  let mut powered = Vec::with_capacity(items.len());
  for x in items {
    let p =
      crate::evaluator::evaluate_expr_to_expr(&pow(x.clone(), r.clone()))?;
    powered.push(p);
  }

  let powered_list = Expr::List(powered.into());
  mean_ast(&[powered_list])
}

/// The moment of order 0 of data with machine numbers, `1.` (one for each
/// column of a matrix).
fn zeroth_machine_moment(args: &[Expr]) -> Option<Expr> {
  let [Expr::List(data), order] = args else {
    return None;
  };
  if data.is_empty()
    || !data
      .iter()
      .any(crate::functions::math_ast::contains_inexact_real)
    || crate::syntax::any_child(&args[0], |e| matches!(e, Expr::BigFloat(..)))
  {
    return None;
  }
  let zero = |e: &Expr| matches!(e, Expr::Integer(0));
  match (order, &data[0]) {
    (Expr::List(orders), Expr::List(first))
      if orders.len() == first.len() && orders.iter().all(zero) =>
    {
      Some(Expr::Real(1.0))
    }
    (order, Expr::List(first)) if zero(order) => {
      Some(Expr::List(vec![Expr::Real(1.0); first.len()].into()))
    }
    (order, _) if zero(order) => Some(Expr::Real(1.0)),
    _ => None,
  }
}

/// FactorialMoment[data, r] — the r-th factorial moment:
/// Mean of the falling factorials FactorialPower[x_i, r].
/// FactorialMoment[{{x1, y1, ...}, ...}, {r1, r2, ...}] — multivariate:
/// mean of the products of per-coordinate falling factorials.
/// Closed-form factorial moment E[X(X-1)...(X-r+1)] for the standard discrete
/// distributions, in wolframscript's printed form. Returns None for orders or
/// distributions without a clean closed form here.
fn factorial_moment_of_distribution(
  name: &str,
  dargs: &[Expr],
  r: i128,
) -> Option<Expr> {
  match (name, dargs) {
    // Poisson: E[X^(r)] = lambda^r (the defining property).
    ("PoissonDistribution", [lam]) => Some(pow2(lam.clone(), Expr::Integer(r))),
    // Bernoulli: X in {0,1}, so X(X-1)... = 0 for r >= 2.
    ("BernoulliDistribution", [p]) => Some(match r {
      0 => Expr::Integer(1),
      1 => p.clone(),
      _ => Expr::Integer(0),
    }),
    // Geometric: r! (1/p - 1)^r, printed by Wolfram as r! (-1 + p^(-1))^r.
    ("GeometricDistribution", [p]) => {
      let base =
        plus(vec![Expr::Integer(-1), pow2(p.clone(), Expr::Integer(-1))]);
      // Factorial[r] is left to the evaluator: r! leaves i128 past r = 33.
      Some(times(vec![
        crate::helpers::call1("Factorial", Expr::Integer(r)),
        pow2(base, Expr::Integer(r)),
      ]))
    }
    // Binomial: the falling factorial n(n-1)...(n-r+1) times p^r. Wolfram
    // prints the falling factorial as the product of (i - n) factors, e.g.
    // r=2 -> -((1 - n)*n*p^2), r=3 -> (1 - n)*(2 - n)*n*p^3.
    ("BinomialDistribution", [n, p]) => {
      if r == 0 {
        return Some(Expr::Integer(1));
      }
      let mut factors: Vec<Expr> = Vec::new();
      // (1 - n)*(2 - n)*...*((r-1) - n)
      for i in 1..r {
        factors.push(plus(vec![Expr::Integer(i), neg(n.clone())]));
      }
      factors.push(n.clone());
      factors.push(pow2(p.clone(), Expr::Integer(r)));
      let product = times(factors);
      // Each (i - n) flips a sign relative to the falling factorial n(n-1)...,
      // so (r-1) such factors contribute (-1)^(r-1).
      Some(if (r - 1).rem_euclid(2) == 1 {
        neg1(product)
      } else {
        product
      })
    }
    _ => None,
  }
}

/// Whether `name` appears anywhere in `expr` as an identifier.
fn factorial_moment_uses_var(expr: &Expr, name: &str) -> bool {
  match expr {
    Expr::Identifier(n) => n == name,
    Expr::BinaryOp { left, right, .. } => {
      factorial_moment_uses_var(left, name)
        || factorial_moment_uses_var(right, name)
    }
    Expr::UnaryOp { operand, .. } => factorial_moment_uses_var(operand, name),
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| factorial_moment_uses_var(a, name))
    }
    Expr::List(items) => {
      items.iter().any(|a| factorial_moment_uses_var(a, name))
    }
    _ => false,
  }
}

/// General distribution factorial moment via the defining expectation
/// E[X(X-1)...(X-r+1)]. Returns `Ok(None)` when the expectation stays
/// symbolic (unresolved), so the caller can fall through.
fn factorial_moment_via_expectation(
  dist: &Expr,
  r: i128,
) -> Result<Option<Expr>, InterpreterError> {
  // Pick a dummy variable that does not clash with a distribution parameter.
  let var = ["x", "y", "z", "t", "w", "u", "v"]
    .into_iter()
    .find(|c| !factorial_moment_uses_var(dist, c))
    .unwrap_or("x")
    .to_string();
  let var_expr = Expr::Identifier(var.clone());

  // Falling factorial x(x-1)...(x-r+1); the empty product (r = 0) is 1.
  let falling = if r == 0 {
    Expr::Integer(1)
  } else {
    let mut factors: Vec<Expr> = Vec::with_capacity(r as usize);
    for i in 0..r {
      factors.push(if i == 0 {
        var_expr.clone()
      } else {
        plus(vec![var_expr.clone(), Expr::Integer(-i)])
      });
    }
    times(factors)
  };

  // Expand into a monomial sum so Expectation resolves each moment exactly.
  let polynomial =
    crate::evaluator::evaluate_expr_to_expr(&call1("Expand", falling))?;

  let distributed = call("Distributed", vec![var_expr, dist.clone()]);
  // Route through the main evaluator (rather than calling expectation_ast
  // directly) so the exact symbolic-moment path is taken instead of the
  // numerical-integration fallback.
  let result = crate::evaluator::evaluate_expr_to_expr(&call(
    "Expectation",
    vec![polynomial, distributed],
  ))?;

  // If Expectation could not resolve, it returns an Expectation[...] call.
  if matches!(&result, Expr::FunctionCall { name, .. } if name == "Expectation")
  {
    return Ok(None);
  }
  Ok(Some(result))
}

/// The factorial moment of a Laplace distribution, the falling factorial
/// at its mean and its even derivatives times the central moments, or of a
/// uniform one, a sum of the moments as quotients.
fn symmetric_factorial_moment(
  name: &str,
  parameters: &[Expr],
  r: i128,
) -> Result<Option<Expr>, InterpreterError> {
  use crate::evaluator::evaluate_expr_to_expr as ev;
  if !(1..=12).contains(&r) {
    return Ok(None);
  }
  let falling = |x: &Expr| -> Expr {
    times(
      (0..r)
        .map(|i| {
          if i == 0 {
            x.clone()
          } else {
            plus2(x.clone(), Expr::Integer(-i))
          }
        })
        .collect(),
    )
  };
  match (name, parameters) {
    ("LaplaceDistribution", [mean @ Expr::Identifier(mu), scale]) => {
      let mut terms = vec![falling(mean)];
      for k in 1..=r / 2 {
        let derivative = ev(&call(
          "Expand",
          vec![call(
            "D",
            vec![
              ev(&call1("Expand", falling(mean)))?,
              Expr::List(vec![id_expr(mu), Expr::Integer(2 * k)].into()),
            ],
          )],
        ))?;
        terms.push(ev(&call1(
          "Expand",
          times2(derivative, pow2(scale.clone(), Expr::Integer(2 * k))),
        ))?);
      }
      ev(&plus(terms)).map(Some)
    }
    ("UniformDistribution", [Expr::List(ends)])
      if ends.len() == 2
        && !ends
          .iter()
          .any(crate::functions::predicate_ast::is_numeric_q) =>
    {
      let (a, b) = (&ends[0], &ends[1]);
      let x = id_expr("Woxi`moment");
      let coefficients =
        ev(&call("CoefficientList", vec![falling(&x), x.clone()]))?;
      let Expr::List(ref coefficients) = coefficients else {
        return Ok(None);
      };
      let width = plus2(neg(a.clone()), b.clone());
      let mut terms = Vec::new();
      for (k, c) in coefficients.iter().enumerate().skip(1) {
        let n = k as i128 + 1;
        let moment = if k == 1 {
          div2(plus2(a.clone(), b.clone()), Expr::Integer(2))
        } else {
          let power = |e: &Expr| pow2(e.clone(), Expr::Integer(n));
          div2(
            plus2(neg(power(a)), power(b)),
            times2(Expr::Integer(n), width.clone()),
          )
        };
        terms.push(ev(&times2(c.clone(), moment))?);
      }
      ev(&plus(terms)).map(Some)
    }
    _ => Ok(None),
  }
}

pub fn factorial_moment_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("FactorialMoment", args);
  if args.len() != 2 {
    return Ok(uneval());
  }

  // Distribution factorial moment E[X(X-1)...(X-r+1)] for a non-negative
  // integer order r.
  if let Expr::FunctionCall {
    name: dist_name,
    args: dargs,
  } = &args[0]
    && let Expr::Integer(r) = &args[1]
    && *r >= 0
  {
    // Prefer the printed closed form for the standard discrete distributions.
    if let Some(result) = factorial_moment_of_distribution(dist_name, dargs, *r)
    {
      return crate::evaluator::evaluate_expr_to_expr(&result);
    }
    // Without one of the moments there is no factorial moment either.
    if *r > 0 && (has_no_moments(&args[0]) || dist_name == "LevyDistribution") {
      return Ok(id_expr("Indeterminate"));
    }
    if let Some(result) = symmetric_factorial_moment(dist_name, dargs, *r)? {
      return Ok(result);
    }
    // General fallback for any other distribution (continuous or discrete):
    // E[X(X-1)...(X-r+1)] = Expectation[FallingFactorial(x, r), x ~ dist].
    // The falling factorial is expanded into a monomial sum first so that
    // Expectation resolves each moment exactly rather than via numerical
    // integration.
    if dist_name.ends_with("Distribution")
      && let Some(result) = factorial_moment_via_expectation(&args[0], *r)?
    {
      return Ok(result);
    }
  }

  let items = match &args[0] {
    Expr::List(items) if !items.is_empty() => items,
    _ => return Ok(uneval()),
  };

  if let Some(one) = zeroth_machine_moment(args) {
    return Ok(one);
  }
  // The falling factorial x(x-1)...(x-r+1). Built explicitly as a product so a
  // symbolic base expands (e.g. FactorialPower[a, 2] -> (-1 + a)*a), matching
  // wolframscript's FactorialMoment output; a plain FactorialPower[a, 2] call
  // would stay unevaluated. Non-integer or negative orders fall back to
  // FactorialPower, which handles them (or stays symbolic).
  let is_high = |r: &Expr| matches!(r, Expr::Integer(r) if *r >= 5);
  let keeps_powers = match &args[1] {
    Expr::List(orders) => orders.iter().any(is_high),
    order => is_high(order),
  };
  let factorial_power = |x: &Expr, r: &Expr| {
    // (From the fifth on, those of symbols stay `FactorialPower`s.)
    if let Expr::Integer(rr) = r
      && *rr >= 0
      && (!keeps_powers || crate::functions::predicate_ast::is_numeric_q(x))
    {
      if *rr == 0 {
        return Ok(Expr::Integer(1));
      }
      // One factor per step, as wolframscript builds the product too.
      crate::evaluator::reserve_memory(
        rr.unsigned_abs() * std::mem::size_of::<Expr>() as u128,
      )?;
      let factors: Vec<Expr> = (0..*rr)
        .map(|k| {
          if k == 0 {
            x.clone()
          } else {
            plus(vec![x.clone(), Expr::Integer(-k)])
          }
        })
        .collect();
      return crate::evaluator::evaluate_expr_to_expr(&times(factors));
    }
    crate::evaluator::evaluate_expr_to_expr(&call(
      "FactorialPower",
      vec![x.clone(), r.clone()],
    ))
  };

  let mut terms = Vec::with_capacity(items.len());
  match &args[1] {
    // Multivariate order {r1, ..., rm}: data points must be lists of
    // matching length
    Expr::List(orders) => {
      for item in items {
        let coords = match item {
          Expr::List(coords) if coords.len() == orders.len() => coords,
          _ => return Ok(uneval()),
        };
        let mut factors = Vec::with_capacity(coords.len());
        for (x, r) in coords.iter().zip(orders.iter()) {
          factors.push(factorial_power(x, r)?);
        }
        terms.push(crate::evaluator::evaluate_expr_to_expr(&times(factors))?);
      }
    }
    r => {
      for x in items {
        terms.push(factorial_power(x, r)?);
      }
    }
  }

  mean_ast(&[Expr::List(terms.into())])
}

/// MeanDeviation[list] - mean absolute deviation from the mean
pub fn mean_deviation_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let ragged = matches!(&args[0], Expr::List(items) if !items.is_empty())
    && !is_rectangular_array(&args[0]);
  if ragged || crate::functions::predicate_ast::is_numeric_q(&args[0]) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "MeanDeviation::rectt: Rectangular array expected at position 1 in ",
      &unevaluated("MeanDeviation", args),
      ".",
    ));
    return Ok(unevaluated("MeanDeviation", args));
  }
  if let Expr::List(items) = &args[0] {
    if items.is_empty() {
      crate::emit_message(
        "MeanDeviation::vecmat1: Argument {} is neither a nonempty vector nor a \
         nonempty matrix.",
      );
      return Ok(Expr::FunctionCall {
        name: "MeanDeviation".to_string(),
        args: args.to_vec().into(),
      });
    }
    if let Some(xs) = machine_real_values(items) {
      let mean = machine_real_mean(&xs);
      if let Some(sum) = machine_real_plus(
        &xs.iter().map(|x| (x - mean).abs()).collect::<Vec<f64>>(),
      ) {
        return machine_real_quotient(sum, xs.len());
      }
    }
    // Compute mean
    let mean_expr = mean_ast(&[args[0].clone()])?;
    // Compute sum of |xi - mean|
    let n = items.len() as i128;
    let mut abs_devs = Vec::new();
    for item in items {
      let diff = minus2(item.clone(), mean_expr.clone());
      let abs_diff = call1("Abs", diff);
      abs_devs.push(abs_diff);
    }
    let sum = plus(abs_devs);
    let result = div2(sum, Expr::Integer(n));
    crate::evaluator::evaluate_expr_to_expr(&result)
  } else {
    Ok(unevaluated("MeanDeviation", args))
  }
}

/// MedianDeviation[list] - median absolute deviation from the median
pub fn median_deviation_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Expr::List(items) = &args[0] {
    if items.is_empty() {
      crate::emit_message(
        "MedianDeviation::vecmat1: Argument {} is neither a nonempty vector nor a \
         nonempty matrix.",
      );
      return Ok(Expr::FunctionCall {
        name: "MedianDeviation".to_string(),
        args: args.to_vec().into(),
      });
    }
    // Compute median
    let median_expr = crate::functions::list_helpers_ast::median_ast(&args[0])?;
    // Compute absolute deviations |xi - median|
    let mut abs_devs = Vec::new();
    for item in items {
      let diff = minus2(item.clone(), median_expr.clone());
      let abs_diff = call1("Abs", diff);
      abs_devs.push(crate::evaluator::evaluate_expr_to_expr(&abs_diff)?);
    }
    // Return median of the absolute deviations
    let devs_list = Expr::List(abs_devs.into());
    crate::functions::list_helpers_ast::median_ast(&devs_list)
  } else {
    Ok(unevaluated("MedianDeviation", args))
  }
}

// ─── LocationTest ─────────────────────────────────────────────────────

/// LocationTest[data] - test if mean is 0 (one-sample t-test, returns p-value)
/// LocationTest[data, mu0] - test if mean is mu0
/// LocationTest[data, mu0, "PValue"] - returns p-value
/// LocationTest[data, mu0, "TestStatistic"] - returns t-statistic
/// LocationTest[data, mu0, "TestDataTable"] - returns test data table
/// LocationTest[{data1, data2}, mu0] - two-sample t-test
pub fn location_test_ast(full_args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Trailing option rules (`VerifyTestAssumptions -> None`, …) do not change
  // a t-test's numbers; only the leading arguments are read.
  let positional = full_args
    .iter()
    .position(|a| crate::functions::expr_form::rule_parts(a).is_some())
    .unwrap_or(full_args.len());
  let args = &full_args[..positional];
  if args.is_empty() {
    // A rule alone is the data, and no sample.
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "LocationTest::rctndm1: The argument ",
      &full_args[0],
      " at position 1 should be a \
       rectangular array of real numbers with length greater than the \
       dimension of the array or two such arrays of equal dimensionality.",
    ));
    return Ok(unevaluated("LocationTest", full_args));
  }
  if args.len() > 3 {
    return Ok(unevaluated("LocationTest", full_args));
  }
  let (_, opts) = crate::evaluator::dispatch::split_trailing_options(
    &full_args[positional..],
  );
  let Some(settings) = HypothesisTestSettings::parse(&opts) else {
    return Ok(unevaluated("LocationTest", full_args));
  };

  // Parse mu0 (second argument, default 0)
  let mu0 = if args.len() >= 2 {
    match &args[1] {
      Expr::Identifier(s) if s == "Automatic" => 0.0,
      other => {
        if let Some(v) = try_eval_to_f64(other) {
          v
        } else {
          return Ok(unevaluated("LocationTest", full_args));
        }
      }
    }
  } else {
    0.0
  };

  // Parse property (third argument, default "PValue"); a list of them gives
  // the list of their values.
  let properties: Vec<String> = if args.len() == 3 {
    match &args[2] {
      Expr::String(s) => vec![s.clone()],
      // No property at all is the default one.
      Expr::List(items) if items.is_empty() => vec!["PValue".to_string()],
      Expr::List(items) => {
        let names: Option<Vec<String>> = items
          .iter()
          .map(|p| match p {
            Expr::String(s) => Some(s.clone()),
            _ => None,
          })
          .collect();
        match names {
          Some(names) => names,
          None => return Ok(unevaluated("LocationTest", full_args)),
        }
      }
      _ => {
        return Ok(unevaluated("LocationTest", full_args));
      }
    }
  } else {
    vec!["PValue".to_string()]
  };

  // Determine one-sample vs two-sample
  let data = &args[0];
  let sample = |items: &[Expr]| -> Option<Vec<f64>> {
    let vals = extract_numeric_list_flat(items).ok()?;
    (vals.len() >= 2).then_some(vals)
  };
  let statistic = match data {
    // Two-sample t-test: {{...}, {...}}
    Expr::List(items)
      if items.len() == 2
        && matches!(&items[0], Expr::List(_))
        && matches!(&items[1], Expr::List(_)) =>
    {
      let (Expr::List(a), Expr::List(b)) = (&items[0], &items[1]) else {
        unreachable!()
      };
      sample(a)
        .zip(sample(b))
        .map(|(v1, v2)| two_sample_t_test(&v1, &v2, mu0))
    }
    // One-sample t-test
    Expr::List(items) => sample(items).map(|v| one_sample_t_test(&v, mu0)),
    _ => None,
  };
  let Some((t_stat, df)) = statistic else {
    // Data that is no sample of real numbers, or too short a one.
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "LocationTest::rctndm1: The argument ",
      data,
      " at position 1 should be a \
       rectangular array of real numbers with length greater than the \
       dimension of the array or two such arrays of equal dimensionality.",
    ));
    return Ok(unevaluated("LocationTest", full_args));
  };
  let values: Vec<Expr> = properties
    .iter()
    .map(|p| format_location_test_result(t_stat, df, p, "T", &settings))
    .collect();
  Ok(match &args.get(2) {
    Some(Expr::List(items)) if !items.is_empty() => Expr::List(values.into()),
    _ => values.into_iter().next().unwrap(),
  })
}

fn extract_numeric_list_flat(
  items: &[Expr],
) -> Result<Vec<f64>, InterpreterError> {
  let mut vals = Vec::with_capacity(items.len());
  for item in items {
    if let Some(v) = try_eval_to_f64(item) {
      vals.push(v);
    } else {
      return Err(InterpreterError::EvaluationError(
        "LocationTest: all elements must be numeric".into(),
      ));
    }
  }
  Ok(vals)
}

/// The arithmetic mean of a sample.
fn sample_mean(sample: &[f64]) -> f64 {
  sample.iter().sum::<f64>() / sample.len() as f64
}

/// The unbiased (n - 1) sample variance.
fn sample_variance(sample: &[f64]) -> f64 {
  let n = sample.len() as f64;
  let mean = sample_mean(sample);
  sample.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
}

fn one_sample_t_test(data: &[f64], mu0: f64) -> (f64, f64) {
  let n = data.len() as f64;
  let mean = sample_mean(data);
  let se = (sample_variance(data) / n).sqrt();
  let t = if se == 0.0 {
    if (mean - mu0).abs() == 0.0 {
      0.0
    } else {
      f64::INFINITY
    }
  } else {
    (mean - mu0) / se
  };
  (t, n - 1.0)
}

fn two_sample_t_test(data1: &[f64], data2: &[f64], mu0: f64) -> (f64, f64) {
  let n1 = data1.len() as f64;
  let n2 = data2.len() as f64;
  let mean1 = sample_mean(data1);
  let mean2 = sample_mean(data2);
  let var1 = sample_variance(data1);
  let var2 = sample_variance(data2);
  let se = (var1 / n1 + var2 / n2).sqrt();
  let t = if se == 0.0 {
    let diff = mean1 - mean2 - mu0;
    if diff.abs() == 0.0 {
      0.0
    } else {
      f64::INFINITY
    }
  } else {
    (mean1 - mean2 - mu0) / se
  };
  // Welch-Satterthwaite degrees of freedom
  let num = (var1 / n1 + var2 / n2).powi(2);
  let denom =
    (var1 / n1).powi(2) / (n1 - 1.0) + (var2 / n2).powi(2) / (n2 - 1.0);
  let df = if denom == 0.0 { 1.0 } else { num / denom };
  (t, df)
}

/// The `AlternativeHypothesis` of a hypothesis test.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Alternative {
  Unequal,
  Greater,
  Less,
}

/// The options of a hypothesis test that steer its p-value and conclusion.
pub(crate) struct HypothesisTestSettings {
  /// `SignificanceLevel`, the cutoff for rejecting the null hypothesis.
  pub alpha: f64,
  /// `AlternativeHypothesis`.
  pub alternative: Alternative,
}

impl HypothesisTestSettings {
  /// The settings among `opts`; options that do not change the results
  /// (`VerifyTestAssumptions`, …) are passed over. `None` for an invalid
  /// setting.
  pub(crate) fn parse(opts: &[(String, Expr)]) -> Option<Self> {
    let mut out = HypothesisTestSettings {
      alpha: 0.05,
      alternative: Alternative::Unequal,
    };
    for (name, value) in opts {
      match name.as_str() {
        "SignificanceLevel" => {
          if !matches!(value, Expr::Identifier(a) if a == "Automatic") {
            out.alpha =
              try_eval_to_f64(value).filter(|a| *a > 0.0 && *a < 1.0)?;
          }
        }
        "AlternativeHypothesis" => {
          out.alternative = match value {
            Expr::String(a) if a == "Unequal" => Alternative::Unequal,
            Expr::String(a) if a == "Greater" => Alternative::Greater,
            Expr::String(a) if a == "Less" => Alternative::Less,
            _ => return None,
          }
        }
        _ => {}
      }
    }
    Some(out)
  }

  /// "Reject" or "Do not reject", comparing p-value `p` with the level.
  pub(crate) fn short_conclusion(&self, p: f64) -> Expr {
    str_expr(if p < self.alpha {
      "Reject"
    } else {
      "Do not reject"
    })
  }
}

/// The "TestConclusion" of a hypothesis test, the nested `Row` WL builds:
/// `Row[{"The null hypothesis that ", hypothesis, "is rejected at the ",
/// Row[{5, " percent level "}], Row[{"based on the ", test, " test."}]}]`.
/// `hypothesis` is the test's own `Row` (ending in a space), `percent` the
/// significance level times 100.
pub(crate) fn hypothesis_test_conclusion(
  hypothesis: Expr,
  rejected: bool,
  percent: Expr,
  test: &str,
) -> Expr {
  let row = |items: Vec<Expr>| call("Row", vec![Expr::List(items.into())]);
  row(vec![
    str_expr("The null hypothesis that "),
    hypothesis,
    str_expr(if rejected {
      "is rejected at the "
    } else {
      "is not rejected at the "
    }),
    row(vec![percent, str_expr(" percent level ")]),
    row(vec![
      str_expr("based on the "),
      str_expr(test),
      str_expr(" test."),
    ]),
  ])
}

/// The tables of a hypothesis test ("TestDataTable", "PValueTable", …):
/// `Style[Grid[{{"", headers…}, {test, values…}, …}, …], "DialogStyle"]`,
/// one row per test after the header row.
pub(crate) fn hypothesis_test_table(
  headers: &[&str],
  rows: Vec<(String, Vec<Expr>)>,
) -> Expr {
  let mut header = vec![str_expr("")];
  header.extend(headers.iter().map(|h| str_expr(h)));
  let mut grid_rows = vec![Expr::List(header.into())];
  for (name, values) in rows {
    let mut row = vec![str_expr(&name)];
    row.extend(values);
    grid_rows.push(Expr::List(row.into()));
  }
  let rule = |name: &str, value: Expr| {
    crate::helpers::rule_expr(Expr::Identifier(name.to_string()), value)
  };
  let at_second = || {
    Expr::List(
      vec![crate::helpers::rule_expr(
        Expr::Integer(2),
        call("GrayLevel", vec![Expr::Real(0.7)]),
      )]
      .into(),
    )
  };
  let grid = call(
    "Grid",
    vec![
      Expr::List(grid_rows.into()),
      rule(
        "Alignment",
        Expr::List(
          vec![
            Expr::Identifier("Left".to_string()),
            Expr::Identifier("Automatic".to_string()),
          ]
          .into(),
        ),
      ),
      rule(
        "Dividers",
        Expr::List(vec![at_second(), at_second()].into()),
      ),
      rule("Spacings", Expr::Identifier("Automatic".to_string())),
    ],
  );
  call("Style", vec![grid, str_expr("DialogStyle")])
}

/// The p-value of a t statistic under the alternative hypothesis.
fn t_test_p_value_for(t_stat: f64, df: f64, alternative: Alternative) -> f64 {
  let two_sided = t_test_p_value(t_stat, df);
  let in_direction = match alternative {
    Alternative::Unequal => return two_sided,
    Alternative::Greater => t_stat > 0.0,
    Alternative::Less => t_stat < 0.0,
  };
  if in_direction {
    two_sided / 2.0
  } else {
    1.0 - two_sided / 2.0
  }
}

fn format_location_test_result(
  t_stat: f64,
  df: f64,
  property: &str,
  test_name: &str,
  settings: &HypothesisTestSettings,
) -> Expr {
  let t_test_p_value =
    |t_stat, df| t_test_p_value_for(t_stat, df, settings.alternative);
  match property {
    "TestStatistic" => Expr::Real(t_stat),
    "PValue" => {
      let p = t_test_p_value(t_stat, df);
      Expr::Real(p)
    }
    "ShortTestConclusion" => {
      settings.short_conclusion(t_test_p_value(t_stat, df))
    }
    "TestDataTable" => {
      let p = t_test_p_value(t_stat, df);
      hypothesis_test_table(
        &["Statistic", "P\u{2010}Value"],
        vec![(
          test_name.to_string(),
          vec![Expr::Real(t_stat), Expr::Real(p)],
        )],
      )
    }
    "PValueTable" => {
      let p = t_test_p_value(t_stat, df);
      hypothesis_test_table(
        &["P\u{2010}Value"],
        vec![(test_name.to_string(), vec![Expr::Real(p)])],
      )
    }
    _ => {
      // Default to PValue for unknown properties
      let p = t_test_p_value(t_stat, df);
      Expr::Real(p)
    }
  }
}

// ─── HypothesisTesting` (legacy compatibility package) ────────────────
//
// `MeanTest` / `MeanDifferenceTest` are the `Statistics`HypothesisTests`` /
// `HypothesisTesting`` compatibility-package tests that older notebooks
// reach for after `Needs["HypothesisTesting`"]`. Unlike the modern
// `LocationTest`, which returns a single requested property, they answer
// with a *rule* — `HypothesisTesting`OneSidedPValue -> p`, or
// `HypothesisTesting`TwoSidedPValue -> p` under `TwoSided -> True` — so
// callers pull the number out with `property /. MeanTest[…]`. Both share
// their t statistic and degrees of freedom with `LocationTest`, so the two
// never drift apart.

/// The options each legacy function declares, in the order `Options[f]`
/// lists them once the package is loaded. `ConfidenceLevel` and
/// `SignificanceLevel` are `System`` symbols; the rest live in the package.
pub const LEGACY_OPTIONS: &[(&str, &[&str])] = &[
  ("ChiSquareCI", &["ConfidenceLevel"]),
  ("ChiSquarePValue", &["HypothesisTesting`TwoSided"]),
  ("FRatioCI", &["ConfidenceLevel"]),
  ("FRatioPValue", &["HypothesisTesting`TwoSided"]),
  (
    "MeanCI",
    &["ConfidenceLevel", "HypothesisTesting`KnownVariance"],
  ),
  (
    "MeanDifferenceCI",
    &[
      "ConfidenceLevel",
      "HypothesisTesting`KnownVariance",
      "HypothesisTesting`EqualVariances",
    ],
  ),
  (
    "MeanDifferenceTest",
    &[
      "HypothesisTesting`FullReport",
      "HypothesisTesting`KnownVariance",
      "HypothesisTesting`EqualVariances",
      "SignificanceLevel",
      "HypothesisTesting`TwoSided",
    ],
  ),
  (
    "MeanTest",
    &[
      "HypothesisTesting`FullReport",
      "HypothesisTesting`KnownVariance",
      "SignificanceLevel",
      "HypothesisTesting`TwoSided",
    ],
  ),
  ("NormalCI", &["ConfidenceLevel"]),
  ("NormalPValue", &["HypothesisTesting`TwoSided"]),
  ("StudentTCI", &["ConfidenceLevel"]),
  ("StudentTPValue", &["HypothesisTesting`TwoSided"]),
  ("VarianceCI", &["ConfidenceLevel"]),
  ("VarianceRatioCI", &["ConfidenceLevel"]),
];

/// The package's default setting of a legacy option.
fn legacy_option_default(option: &str) -> Expr {
  match option {
    "ConfidenceLevel" => Expr::Real(0.95),
    "HypothesisTesting`KnownVariance" | "SignificanceLevel" => id_expr("None"),
    _ => id_expr("False"),
  }
}

/// `Options[f]` of a legacy function as the package defines it, e.g.
/// `{ConfidenceLevel -> 0.95, KnownVariance -> None}` for `MeanCI`.
pub fn legacy_default_options(short_name: &str) -> Option<Vec<Expr>> {
  let (_, options) = LEGACY_OPTIONS
    .iter()
    .find(|(name, _)| *name == short_name)?;
  Some(
    options
      .iter()
      .map(|option| rule_expr(id_expr(option), legacy_option_default(option)))
      .collect(),
  )
}

/// The option settings the legacy functions share. An option is recognized
/// by its symbol, context included: a `KnownVariance` read before the package
/// was loaded is `Global`KnownVariance`, which the package ignores.
#[derive(Default)]
struct LegacyTestOptions {
  two_sided: bool,
  full_report: bool,
  equal_variances: bool,
  /// `KnownVariance -> v` (or `-> {v1, v2}`). When set, the statistic is
  /// standard normal instead of Student t and no variance is estimated from
  /// the sample.
  known_variance: Option<Vec<f64>>,
  /// `ConfidenceLevel -> c` of the interval functions.
  confidence_level: Option<f64>,
  /// `SignificanceLevel -> a` of the tests; the setting as given.
  significance_level: Option<Expr>,
}

fn legacy_option_flag(value: &Expr) -> Option<bool> {
  match value {
    Expr::Identifier(s) if s == "True" => Some(true),
    Expr::Identifier(s) if s == "False" => Some(false),
    _ => None,
  }
}

/// Read the trailing option rules of the legacy function `short_name`. The
/// first setting of an option wins, then the function's current `Options`.
/// Rules for options the function does not declare are ignored, as the
/// package does; the tests (`report_unknown`) report each with `::optx`.
/// `None` when an argument is not a rule or a setting is invalid, which makes
/// the caller report `::badargs` and stay unevaluated.
fn parse_legacy_options(
  short_name: &str,
  opts: &[Expr],
  report_unknown: bool,
) -> Option<LegacyTestOptions> {
  let declared = LEGACY_OPTIONS
    .iter()
    .find(|(name, _)| *name == short_name)
    .map_or(&[][..], |(_, options)| *options);
  let current = crate::FUNC_OPTIONS
    .with(|m| {
      m.borrow()
        .get(&format!("HypothesisTesting`{short_name}"))
        .cloned()
    })
    .or_else(|| legacy_default_options(short_name))
    .unwrap_or_default();

  let mut parsed = LegacyTestOptions::default();
  let mut seen: Vec<&str> = Vec::new();
  for (index, opt) in opts.iter().chain(current.iter()).enumerate() {
    let explicit = index < opts.len();
    let (lhs, rhs, _) = crate::functions::expr_form::rule_parts(opt)?;
    let option = match lhs {
      Expr::Identifier(s) => declared.iter().find(|d| **d == s.as_str()),
      _ => None,
    };
    let Some(option) = option else {
      if explicit && report_unknown {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{short_name}::optx: Unknown option "),
          opt,
          &format!(" in {short_name}."),
        ));
      }
      continue;
    };
    if seen.contains(option) {
      continue;
    }
    seen.push(option);
    match *option {
      "HypothesisTesting`TwoSided" => {
        parsed.two_sided = legacy_option_flag(rhs)?;
      }
      "HypothesisTesting`FullReport" => {
        parsed.full_report = legacy_option_flag(rhs)?;
      }
      "HypothesisTesting`EqualVariances" => {
        parsed.equal_variances = legacy_option_flag(rhs)?;
      }
      "HypothesisTesting`KnownVariance" => {
        parsed.known_variance = match rhs {
          Expr::Identifier(s) if s == "None" => None,
          Expr::List(items) => Some(extract_numeric_list_flat(items).ok()?),
          other => Some(vec![try_eval_to_f64(other)?]),
        }
      }
      "ConfidenceLevel" => {
        let level = try_eval_to_f64(rhs)?;
        if !(0.0..1.0).contains(&level) {
          return None;
        }
        parsed.confidence_level = Some(level);
      }
      "SignificanceLevel" => {
        parsed.significance_level =
          (!matches!(rhs, Expr::Identifier(s) if s == "None"))
            .then(|| rhs.clone());
      }
      _ => {}
    }
  }
  Some(parsed)
}

/// The verdict a legacy test appends under `SignificanceLevel -> a`:
/// `"Reject null hypothesis at significance level" -> a` unless the p-value
/// exceeds `a`, evaluated through `If` like the package's own expression (so
/// a symbolic level or a list of p-values stays an `If`).
fn legacy_significance_rule(
  p_value: &Expr,
  level: &Expr,
) -> Result<Expr, InterpreterError> {
  let verdict =
    |text: &str| rule_expr(Expr::String(text.into()), level.clone());
  crate::evaluator::evaluate_expr_to_expr(&call(
    "If",
    vec![
      call("Greater", vec![p_value.clone(), level.clone()]),
      verdict("Fail to reject null hypothesis at significance level"),
      verdict("Reject null hypothesis at significance level"),
    ],
  ))
}

/// A legacy test's answer: the p-value rule alone, or a list with the
/// `FullReport` table before it and the `SignificanceLevel` verdict after it.
fn legacy_test_answer(
  report: Option<Expr>,
  p_name: &str,
  p_value: Expr,
  significance_level: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  let verdict = significance_level
    .map(|level| legacy_significance_rule(&p_value, level))
    .transpose()?;
  let p_rule = legacy_rule(p_name, p_value);
  if report.is_none() && verdict.is_none() {
    return Ok(p_rule);
  }
  let parts: Vec<Expr> =
    report.into_iter().chain([p_rule]).chain(verdict).collect();
  Ok(Expr::List(parts.into()))
}

/// The samples a legacy test's data argument describes: a flat list of
/// numbers is one sample, a matrix is one sample per *column* (its rows are
/// observations of several variables), which is what makes the package's
/// tests answer with a list of p-values. The flag says which of the two it
/// was, since that decides whether the result is a number or a list.
fn legacy_test_samples(data: &Expr) -> Option<(Vec<Vec<f64>>, bool)> {
  let Expr::List(items) = data else {
    return None;
  };
  if items.is_empty() {
    return None;
  }
  if items.iter().all(|item| matches!(item, Expr::List(_))) {
    let rows = items
      .iter()
      .map(|row| match row {
        Expr::List(cells) => extract_numeric_list_flat(cells).ok(),
        _ => None,
      })
      .collect::<Option<Vec<_>>>()?;
    let width = rows[0].len();
    if width == 0 || rows.iter().any(|row| row.len() != width) {
      return None;
    }
    let columns = (0..width)
      .map(|j| rows.iter().map(|row| row[j]).collect())
      .collect();
    Some((columns, true))
  } else {
    Some((vec![extract_numeric_list_flat(items).ok()?], false))
  }
}

/// The one-sided p-value of a statistic: the tail of its distribution beyond
/// the observed value, in whichever direction the sample landed. `df` is the
/// Student t degrees of freedom, or `None` for the standard normal a
/// `KnownVariance` setting selects.
fn legacy_one_sided_p(stat: f64, df: Option<f64>) -> Option<f64> {
  if stat.is_nan() {
    return None;
  }
  Some(match df {
    Some(df) => t_test_p_value(stat, df) / 2.0,
    None => erfc_f64(stat.abs() / std::f64::consts::SQRT_2) / 2.0,
  })
}

/// `(mean - mu0) / standardError`, with the degenerate zero-spread sample
/// mapped the way the package's `0/0` and `x/0` do: indeterminate when the
/// sample sits exactly on the hypothesized value, infinite otherwise.
fn legacy_statistic(difference: f64, standard_error: f64) -> f64 {
  if standard_error == 0.0 {
    if difference == 0.0 {
      f64::NAN
    } else {
      difference.signum() * f64::INFINITY
    }
  } else {
    difference / standard_error
  }
}

fn legacy_rule(head: &str, value: Expr) -> Expr {
  rule_expr(id_expr(head), value)
}

/// `General::obsfun`, which the package issues the first time each of its
/// obsolete tests is used in a session and never again.
fn legacy_obsolete_warning(function: &str, successor: &str) {
  let first = crate::OBSOLETE_WARNED
    .with(|m| m.borrow_mut().insert(function.to_string()));
  if first {
    crate::emit_message(&format!(
      "General::obsfun: The function {function} is now obsolete and has been \
       superseded by {successor}."
    ));
  }
}

/// The head of a legacy test's p-value rule.
fn legacy_p_value_name(two_sided: bool) -> &'static str {
  if two_sided {
    "HypothesisTesting`TwoSidedPValue"
  } else {
    "HypothesisTesting`OneSidedPValue"
  }
}

fn legacy_p_value_expr(p: Option<f64>, two_sided: bool) -> Expr {
  match p {
    Some(p) => Expr::Real(if two_sided { 2.0 * p } else { p }),
    None => id_expr("Indeterminate"),
  }
}

/// `FullReport -> TableForm[{{location, statistic, distribution}}, …]`, the
/// single-row summary table the legacy tests prepend to their p-value rule
/// under `FullReport -> True`. `location_heading` is `"Mean"` for `MeanTest`
/// and `"MeanDiff"` for `MeanDifferenceTest`.
fn legacy_full_report_rule(
  location: Expr,
  statistic: Expr,
  df: Option<f64>,
  location_heading: &str,
) -> Expr {
  let distribution = match df {
    Some(df) => call1("StudentTDistribution", num_to_expr(df)),
    None => call(
      "NormalDistribution",
      vec![Expr::Integer(0), Expr::Integer(1)],
    ),
  };
  let headings = Expr::List(
    vec![
      id_expr("None"),
      Expr::List(
        vec![
          str_expr(location_heading),
          str_expr("TestStat"),
          str_expr("Distribution"),
        ]
        .into(),
      ),
    ]
    .into(),
  );
  let table = call(
    "TableForm",
    vec![
      Expr::List(
        vec![Expr::List(vec![location, statistic, distribution].into())].into(),
      ),
      legacy_rule("TableHeadings", headings),
    ],
  );
  legacy_rule("HypothesisTesting`FullReport", table)
}

/// `HypothesisTesting`MeanTest[data, mu0, opts]` — the legacy one-sample
/// mean test. `data` is a list of observations, or a matrix whose columns
/// are tested independently.
pub fn hypothesis_testing_mean_test_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  legacy_obsolete_warning("MeanTest", "LocationTest");
  let unevaluated_call = || unevaluated("HypothesisTesting`MeanTest", args);
  let badargs = || {
    crate::emit_message(
      "MeanTest::badargs: Incorrect number or type of arguments.",
    );
    unevaluated("HypothesisTesting`MeanTest", args)
  };

  if args.len() < 2 {
    return Ok(badargs());
  }
  let Some(options) = parse_legacy_options("MeanTest", &args[2..], true) else {
    return Ok(badargs());
  };
  let Some((samples, vectorized)) = legacy_test_samples(&args[0]) else {
    return Ok(badargs());
  };

  // `mu0` is one value, or one per column of a matrix argument.
  let mu0 = match &args[1] {
    Expr::List(items) => match extract_numeric_list_flat(items) {
      Ok(values) if values.len() == samples.len() => values,
      _ => return Ok(unevaluated_call()),
    },
    other => match try_eval_to_f64(other) {
      Some(value) => vec![value; samples.len()],
      // A symbolic `mu0` (including `Automatic`) leaves the package building
      // a symbolic Piecewise; Woxi keeps the call unevaluated instead.
      None => return Ok(unevaluated_call()),
    },
  };

  let n = samples[0].len() as f64;
  let variances = match &options.known_variance {
    Some(known) if known.len() == 1 => vec![known[0]; samples.len()],
    Some(known) if known.len() == samples.len() => known.clone(),
    Some(_) => return Ok(badargs()),
    None => {
      if n < 2.0 {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "Variance::shlen: The argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[0]),
          crate::syntax::MessagePiece::Text(
            " should have at least two elements.".to_string(),
          ),
        ]));
        crate::emit_message(
          "MeanTest::novar: Unable to estimate variance from the sample.",
        );
        return Ok(unevaluated_call());
      }
      samples.iter().map(|s| sample_variance(s)).collect()
    }
  };
  let df = options.known_variance.is_none().then_some(n - 1.0);

  let mut means = Vec::with_capacity(samples.len());
  let mut statistics = Vec::with_capacity(samples.len());
  let mut p_values = Vec::with_capacity(samples.len());
  for (j, sample) in samples.iter().enumerate() {
    let mean = sample_mean(sample);
    let statistic = legacy_statistic(mean - mu0[j], (variances[j] / n).sqrt());
    means.push(Expr::Real(mean));
    statistics.push(if statistic.is_nan() {
      id_expr("Indeterminate")
    } else {
      Expr::Real(statistic)
    });
    p_values.push(legacy_p_value_expr(
      legacy_one_sided_p(statistic, df),
      options.two_sided,
    ));
  }

  let collect = |values: Vec<Expr>| -> Expr {
    if vectorized {
      Expr::List(values.into())
    } else {
      values.into_iter().next().unwrap_or(Expr::Integer(0))
    }
  };
  let report = options.full_report.then(|| {
    legacy_full_report_rule(collect(means), collect(statistics), df, "Mean")
  });
  legacy_test_answer(
    report,
    legacy_p_value_name(options.two_sided),
    collect(p_values),
    options.significance_level.as_ref(),
  )
}

/// `HypothesisTesting`MeanCI[data, opts]` — the legacy confidence interval
/// for a mean, `{lower, upper}` (one pair per column of a matrix argument).
/// Student t based unless `KnownVariance` selects the normal distribution;
/// `ConfidenceLevel` defaults to 0.95.
pub fn hypothesis_testing_mean_ci_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let badargs = || {
    crate::emit_message(
      "MeanCI::badargs: Incorrect number or type of arguments.",
    );
    unevaluated("HypothesisTesting`MeanCI", args)
  };
  if args.is_empty() {
    return Ok(badargs());
  }
  let Some(options) = parse_legacy_options("MeanCI", &args[1..], false) else {
    return Ok(badargs());
  };
  let Some((samples, vectorized)) = legacy_test_samples(&args[0]) else {
    return Ok(badargs());
  };

  let n = samples[0].len() as f64;
  let variances = match &options.known_variance {
    Some(known) if known.len() == 1 => vec![known[0]; samples.len()],
    Some(known) if known.len() == samples.len() => known.clone(),
    Some(_) => return Ok(badargs()),
    None => {
      if n < 2.0 {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "Variance::shlen: The argument ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&args[0]),
          crate::syntax::MessagePiece::Text(
            " should have at least two elements.".to_string(),
          ),
        ]));
        return Ok(unevaluated("HypothesisTesting`MeanCI", args));
      }
      samples.iter().map(|s| sample_variance(s)).collect()
    }
  };

  let level = options.confidence_level.unwrap_or(0.95);
  let tail = Expr::Real(1.0 - (1.0 - level) / 2.0);
  let distribution = match options.known_variance {
    Some(_) => call(
      "NormalDistribution",
      vec![Expr::Integer(0), Expr::Integer(1)],
    ),
    None => call1("StudentTDistribution", num_to_expr(n - 1.0)),
  };
  let critical = crate::evaluator::evaluate_expr_to_expr(&call(
    "Quantile",
    vec![distribution, tail],
  ))?;
  let Some(critical) = try_eval_to_f64(&critical) else {
    return Ok(unevaluated("HypothesisTesting`MeanCI", args));
  };

  let intervals: Vec<Expr> = samples
    .iter()
    .zip(&variances)
    .map(|(sample, variance)| {
      let mean = sample_mean(sample);
      let half_width = critical * (variance / n).sqrt();
      Expr::List(
        vec![Expr::Real(mean - half_width), Expr::Real(mean + half_width)]
          .into(),
      )
    })
    .collect();
  Ok(if vectorized {
    Expr::List(intervals.into())
  } else {
    intervals.into_iter().next().unwrap_or(Expr::Integer(0))
  })
}

/// `HypothesisTesting`MeanDifferenceTest[list1, list2, diff0, opts]` — the
/// legacy two-sample test of `mean1 - mean2 == diff0`. Welch's unequal
/// variances by default, pooled under `EqualVariances -> True`.
pub fn hypothesis_testing_mean_difference_test_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  legacy_obsolete_warning("MeanDifferenceTest", "LocationTest");
  let unevaluated_call =
    || unevaluated("HypothesisTesting`MeanDifferenceTest", args);
  let badargs = || {
    crate::emit_message(
      "MeanDifferenceTest::badargs: Incorrect number or type of arguments.",
    );
    unevaluated("HypothesisTesting`MeanDifferenceTest", args)
  };

  if args.len() < 3 {
    return Ok(badargs());
  }
  let Some(options) =
    parse_legacy_options("MeanDifferenceTest", &args[3..], true)
  else {
    return Ok(badargs());
  };
  // Only plain samples: the package's own matrix handling is broken (it
  // builds a StudentTDistribution over a list of degrees of freedom).
  let (Some((first, false)), Some((second, false))) =
    (legacy_test_samples(&args[0]), legacy_test_samples(&args[1]))
  else {
    return Ok(badargs());
  };
  let (data1, data2) = (&first[0], &second[0]);
  let Some(diff0) = try_eval_to_f64(&args[2]) else {
    return Ok(unevaluated_call());
  };

  let (n1, n2) = (data1.len() as f64, data2.len() as f64);
  let difference = sample_mean(data1) - sample_mean(data2) - diff0;

  let (statistic, df) = if let Some(known) = &options.known_variance {
    let (v1, v2) = match known.len() {
      1 => (known[0], known[0]),
      2 => (known[0], known[1]),
      _ => return Ok(badargs()),
    };
    (
      legacy_statistic(difference, (v1 / n1 + v2 / n2).sqrt()),
      None,
    )
  } else {
    if n1 < 2.0 || n2 < 2.0 {
      crate::emit_message(
        "MeanDifferenceTest::novar: Unable to estimate variance from the \
         sample.",
      );
      return Ok(unevaluated_call());
    }
    if options.equal_variances {
      let pooled = ((n1 - 1.0) * sample_variance(data1)
        + (n2 - 1.0) * sample_variance(data2))
        / (n1 + n2 - 2.0);
      let standard_error = (pooled * (1.0 / n1 + 1.0 / n2)).sqrt();
      (
        legacy_statistic(difference, standard_error),
        Some(n1 + n2 - 2.0),
      )
    } else {
      // Welch–Satterthwaite, shared with LocationTest's two-sample branch.
      let (statistic, df) = two_sample_t_test(data1, data2, diff0);
      (statistic, Some(df))
    }
  };

  let report = options.full_report.then(|| {
    legacy_full_report_rule(
      Expr::Real(sample_mean(data1) - sample_mean(data2)),
      if statistic.is_nan() {
        id_expr("Indeterminate")
      } else {
        Expr::Real(statistic)
      },
      df,
      "MeanDiff",
    )
  });
  legacy_test_answer(
    report,
    legacy_p_value_name(options.two_sided),
    legacy_p_value_expr(legacy_one_sided_p(statistic, df), options.two_sided),
    options.significance_level.as_ref(),
  )
}

fn t_test_p_value(t_stat: f64, df: f64) -> f64 {
  // Two-tailed p-value: p = I(df/(df+t^2), df/2, 1/2)
  if t_stat.is_infinite() {
    return 0.0;
  }
  let x = df / (df + t_stat * t_stat);
  regularized_beta_inc(x, df / 2.0, 0.5)
}

// ─── Likelihood ───────────────────────────────────────────────────────

/// Likelihood[dist, {x1, x2, ...}] - product of PDF[dist, xi] for each xi
pub fn likelihood_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("Likelihood", args));
  }

  let dist = &args[0];
  // `EventData[times, censoring]`: a right-censored time (indicator 1)
  // contributes the survival probability past it rather than the density.
  let (data, censored): (Vec<Expr>, Vec<bool>) = match &args[1] {
    Expr::List(data) => (data.to_vec(), vec![false; data.len()]),
    Expr::FunctionCall { name, args: ev } if name == "EventData" => {
      match ev.as_ref() {
        [Expr::List(times)] => (times.to_vec(), vec![false; times.len()]),
        [Expr::List(times), Expr::List(flags)]
          if times.len() == flags.len()
            && flags.iter().all(|f| matches!(f, Expr::Integer(0 | 1))) =>
        {
          (
            times.to_vec(),
            flags
              .iter()
              .map(|f| matches!(f, Expr::Integer(1)))
              .collect(),
          )
        }
        _ => return Ok(unevaluated("Likelihood", args)),
      }
    }
    _ => return Ok(unevaluated("Likelihood", args)),
  };

  if data.is_empty() {
    return Ok(Expr::Integer(1));
  }

  // Check if all data is numeric (for forcing numerical evaluation)
  let all_numeric = data.iter().all(|x| try_eval_to_f64(x).is_some());

  // The distances of a Laplace distribution as `d Sign[d]`.
  if let Expr::FunctionCall {
    name,
    args: parameters,
  } = dist
    && name == "LaplaceDistribution"
    && let [m, b] = &parameters[..]
    && censored.iter().all(|c| !c)
    && !(all_numeric
      && [m, b].into_iter().all(|p| try_eval_to_f64(p).is_some()))
  {
    let distances = data
      .iter()
      .map(|x| {
        let d = minus2(x.clone(), m.clone());
        neg1(times2(d.clone(), call1("Sign", d)))
      })
      .collect();
    return crate::evaluator::evaluate_expr_to_expr(&div2(
      pow2(const_expr("E"), div2(plus(distances), b.clone())),
      pow2(
        times2(Expr::Integer(2), b.clone()),
        Expr::Integer(data.len() as i128),
      ),
    ));
  }

  // Compute PDF[dist, xi] (or SurvivalFunction[dist, xi]) for each point
  let mut pdf_values = Vec::with_capacity(data.len());
  for (xi, &is_censored) in data.iter().zip(&censored) {
    let pdf_expr = call(
      if is_censored {
        "SurvivalFunction"
      } else {
        "PDF"
      },
      vec![dist.clone(), xi.clone()],
    );
    let pdf_val = crate::evaluator::evaluate_expr_to_expr(&pdf_expr)?;
    pdf_values.push(pdf_val);
  }

  // Multiply them: Times[pdf1, pdf2, ...]
  let product = if pdf_values.len() == 1 {
    pdf_values.into_iter().next().unwrap()
  } else {
    let product_expr = times(pdf_values);
    crate::evaluator::evaluate_expr_to_expr(&product_expr)?
  };

  // If all data is numeric, try to evaluate the result numerically
  if all_numeric {
    if let Some(val) = try_eval_to_f64(&product) {
      return Ok(num_to_expr(val));
    }
    // Try N[product]
    let n_expr = call1("N", product.clone());
    if let Ok(result) = crate::evaluator::evaluate_expr_to_expr(&n_expr)
      && try_eval_to_f64(&result).is_some()
    {
      return Ok(result);
    }
  }
  Ok(product)
}

// ─── PearsonChiSquareTest ─────────────────────────────────────────────

/// `PearsonChiSquareTest[data, dist, property]`. A fully specified `dist`
/// is DistributionFitTest's Pearson test; without one (or `Automatic`) the
/// data are tested against the normal distribution fitted to them by
/// maximum likelihood, which costs two degrees of freedom.
pub fn pearson_chi_square_test_ast(
  all_args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let (args, opts) =
    crate::evaluator::dispatch::split_trailing_options(all_args);
  if args.is_empty() || args.len() > 3 {
    return Ok(unevaluated("PearsonChiSquareTest", all_args));
  }
  if super::distribution_fit_test::invalid_test_data(
    "PearsonChiSquareTest",
    &args[0],
  ) {
    return Ok(unevaluated("PearsonChiSquareTest", all_args));
  }
  if args.len() >= 2
    && !matches!(&args[1], Expr::Identifier(s) if s == "Automatic")
  {
    return super::named_fit_test_ast("PearsonChiSquareTest", all_args);
  }
  let settings = match opts.as_slice() {
    [] => HypothesisTestSettings::parse(&[]),
    [(name, _)] if name == "SignificanceLevel" => {
      HypothesisTestSettings::parse(&opts)
    }
    _ => None,
  };
  let Some(settings) = settings else {
    return Ok(unevaluated("PearsonChiSquareTest", all_args));
  };
  let Expr::List(items) = &args[0] else {
    return Ok(unevaluated("PearsonChiSquareTest", all_args));
  };
  let Some(data) = items
    .iter()
    .map(try_eval_to_f64)
    .collect::<Option<Vec<f64>>>()
  else {
    return Ok(unevaluated("PearsonChiSquareTest", all_args));
  };
  if data.len() < 2 {
    return Ok(unevaluated("PearsonChiSquareTest", all_args));
  }
  let n = data.len() as f64;
  let mean = data.iter().sum::<f64>() / n;
  let sd = (data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
  let dist = Expr::FunctionCall {
    name: "NormalDistribution".to_string(),
    args: vec![Expr::Real(mean), Expr::Real(sd)].into(),
  };
  let Some((statistic, p_value)) =
    super::pearson_chi_square_fitted(&args[0], &dist, 2)
  else {
    return Ok(unevaluated("PearsonChiSquareTest", all_args));
  };
  match args.get(2) {
    None => Ok(Expr::Real(p_value)),
    Some(Expr::String(p)) if p == "PValue" => Ok(Expr::Real(p_value)),
    Some(Expr::String(p)) if p == "TestStatistic" => Ok(Expr::Real(statistic)),
    Some(Expr::String(p)) if p == "ShortTestConclusion" => {
      Ok(settings.short_conclusion(p_value))
    }
    _ => Ok(unevaluated("PearsonChiSquareTest", all_args)),
  }
}

// ─── Longitude / Latitude ─────────────────────────────────────────────

/// A list holding a list is a list of locations, each looked up on its own
/// (so a stray coordinate in it is reported by itself, and leaves the whole
/// call unevaluated).
fn map_over_locations(
  name: &str,
  arg: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::List(items) = arg else {
    return None;
  };
  if !items.iter().any(|e| matches!(e, Expr::List(_))) {
    return None;
  }
  let mut values = Vec::with_capacity(items.len());
  for item in items {
    let value = match crate::evaluator::evaluate_function_call_ast(
      name,
      std::slice::from_ref(item),
    ) {
      Ok(value) => value,
      Err(e) => return Some(Err(e)),
    };
    // (The first one that is no location ends the look.)
    if matches!(&value, Expr::FunctionCall { name: n, .. } if n == name) {
      return Some(Ok(unevaluated(name, std::slice::from_ref(arg))));
    }
    values.push(value);
  }
  Some(Ok(Expr::List(values.into())))
}

/// Longitude[GeoPosition[{lat, lon}]] or Longitude[{lat, lon}] → Quantity[lon, "AngularDegrees"]
pub fn longitude_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("Longitude", args));
  }
  if let Some(each) = map_over_locations("Longitude", &args[0]) {
    return each;
  }
  let coords = extract_geo_coords(&args[0]);
  match coords {
    Some((_, lon)) => {
      Ok(call("Quantity", vec![lon, str_expr("AngularDegrees")]))
    }
    None => Ok(unevaluated("Longitude", args)),
  }
}

/// Latitude[GeoPosition[{lat, lon}]] or Latitude[{lat, lon}] → Quantity[lat, "AngularDegrees"]
pub fn latitude_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("Latitude", args));
  }
  if let Some(each) = map_over_locations("Latitude", &args[0]) {
    return each;
  }
  let coords = extract_geo_coords(&args[0]);
  match coords {
    Some((lat, _)) => {
      Ok(call("Quantity", vec![lat, str_expr("AngularDegrees")]))
    }
    None => Ok(unevaluated("Latitude", args)),
  }
}

/// Extract (lat, lon) from GeoPosition[{lat, lon}] or {lat, lon}
fn extract_geo_coords(expr: &Expr) -> Option<(Expr, Expr)> {
  match expr {
    Expr::List(items) if items.len() >= 2 => {
      Some((items[0].clone(), items[1].clone()))
    }
    Expr::FunctionCall { name, args }
      if name == "GeoPosition" && args.len() == 1 =>
    {
      if let Expr::List(items) = &args[0]
        && items.len() >= 2
      {
        return Some((items[0].clone(), items[1].clone()));
      }
      None
    }
    _ => None,
  }
}

/// LatitudeLongitude[GeoPosition[{lat, lon}]] → {Quantity[lat, "AngularDegrees"], Quantity[lon, "AngularDegrees"]}
pub fn latitude_longitude_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("LatitudeLongitude", args));
  }
  match extract_geo_coords(&args[0]) {
    Some((lat, lon)) => Ok(Expr::List(
      vec![
        call("Quantity", vec![lat, str_expr("AngularDegrees")]),
        call("Quantity", vec![lon, str_expr("AngularDegrees")]),
      ]
      .into(),
    )),
    None => Ok(unevaluated("LatitudeLongitude", args)),
  }
}

// ─── GroupGenerators ──────────────────────────────────────────────────

/// The order of a named Mathieu group (0-argument formal group heads).
fn mathieu_order(name: &str) -> Option<i128> {
  match name {
    "MathieuGroupM11" => Some(7920),
    "MathieuGroupM12" => Some(95_040),
    "MathieuGroupM22" => Some(443_520),
    "MathieuGroupM23" => Some(10_200_960),
    "MathieuGroupM24" => Some(244_823_040),
    _ => None,
  }
}

/// The canonical generators of a named Mathieu group, exactly as
/// wolframscript returns them from GroupGenerators.
fn mathieu_generators(name: &str) -> Option<Vec<Vec<Vec<i128>>>> {
  match name {
    "MathieuGroupM11" => Some(vec![
      vec![vec![2, 10], vec![4, 11], vec![5, 7], vec![8, 9]],
      vec![vec![1, 4, 3, 8], vec![2, 5, 6, 9]],
    ]),
    "MathieuGroupM12" => Some(vec![
      vec![vec![1, 4], vec![3, 10], vec![5, 11], vec![6, 12]],
      vec![
        vec![1, 8, 9],
        vec![2, 3, 4],
        vec![5, 12, 11],
        vec![6, 10, 7],
      ],
    ]),
    "MathieuGroupM22" => Some(vec![
      vec![
        vec![1, 13],
        vec![2, 8],
        vec![3, 16],
        vec![4, 12],
        vec![6, 22],
        vec![7, 17],
        vec![9, 10],
        vec![11, 14],
      ],
      vec![
        vec![1, 22, 3, 21],
        vec![2, 18, 4, 13],
        vec![5, 12],
        vec![6, 11, 7, 15],
        vec![8, 14, 20, 10],
        vec![17, 19],
      ],
    ]),
    "MathieuGroupM23" => Some(vec![
      vec![
        vec![1, 2],
        vec![3, 4],
        vec![7, 8],
        vec![9, 10],
        vec![13, 14],
        vec![15, 16],
        vec![19, 20],
        vec![21, 22],
      ],
      vec![
        vec![1, 16, 11, 3],
        vec![2, 9, 21, 12],
        vec![4, 5, 8, 23],
        vec![6, 22, 14, 18],
        vec![13, 20],
        vec![15, 17],
      ],
    ]),
    "MathieuGroupM24" => Some(vec![
      vec![
        vec![1, 4],
        vec![2, 7],
        vec![3, 17],
        vec![5, 13],
        vec![6, 9],
        vec![8, 15],
        vec![10, 19],
        vec![11, 18],
        vec![12, 21],
        vec![14, 16],
        vec![20, 24],
        vec![22, 23],
      ],
      vec![
        vec![1, 4, 6],
        vec![2, 21, 14],
        vec![3, 9, 15],
        vec![5, 18, 10],
        vec![13, 17, 16],
        vec![19, 24, 23],
      ],
    ]),
    _ => None,
  }
}

fn mathieu_generators_expr(name: &str) -> Option<Expr> {
  let gens = mathieu_generators(name)?;
  Some(Expr::List(
    gens
      .into_iter()
      .map(|cycles| {
        call1(
          "Cycles",
          Expr::List(
            cycles
              .into_iter()
              .map(|c| {
                Expr::List(
                  c.into_iter().map(Expr::Integer).collect::<Vec<_>>().into(),
                )
              })
              .collect::<Vec<_>>()
              .into(),
          ),
        )
      })
      .collect::<Vec<_>>()
      .into(),
  ))
}

/// GroupGenerators[group] - return a list of generators for the given group
pub fn group_generators_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Ok(unevaluated("GroupGenerators", args));
  }

  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && name == "AbelianGroup"
    && gargs.len() == 1
    && let Some(factors) = abelian_factors(&gargs[0])
  {
    return Ok(abelian_group_generators(&factors));
  }

  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && gargs.is_empty()
    && let Some(gens) = mathieu_generators_expr(name)
  {
    return Ok(gens);
  }

  // GroupGenerators[PermutationGroup[{gens}]] → the same generator list.
  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && name == "PermutationGroup"
    && gargs.len() == 1
    && matches!(&gargs[0], Expr::List(_))
  {
    return Ok(gargs[0].clone());
  }

  match &args[0] {
    Expr::FunctionCall { name, args: gargs } if gargs.len() == 1 => {
      // Symmetric/Cyclic/Alternating groups accept n = 0 (trivial group);
      // DihedralGroup requires a positive degree in wolframscript.
      let min_n = i128::from(name == "DihedralGroup");
      let n = match &gargs[0] {
        Expr::Integer(n) if *n >= min_n => *n as usize,
        _ => {
          return Ok(unevaluated("GroupGenerators", args));
        }
      };
      match name.as_str() {
        "SymmetricGroup" => Ok(symmetric_group_generators(n)),
        "CyclicGroup" => Ok(cyclic_group_generators(n)),
        "DihedralGroup" => Ok(dihedral_group_generators(n)),
        "AlternatingGroup" => Ok(alternating_group_generators(n)),
        _ => Ok(unevaluated("GroupGenerators", args)),
      }
    }
    _ => Ok(unevaluated("GroupGenerators", args)),
  }
}

/// Extract non-negative-integer factors {n1, n2, ...} from an AbelianGroup arg.
fn abelian_factors(expr: &Expr) -> Option<Vec<usize>> {
  if let Expr::List(items) = expr {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
      if let Expr::Integer(n) = item
        && *n >= 0
        && let Ok(n) = usize::try_from(*n)
      {
        out.push(n.max(1));
      } else {
        return None;
      }
    }
    Some(out)
  } else {
    None
  }
}

fn abelian_group_generators(factors: &[usize]) -> Expr {
  let mut gens = Vec::new();
  let mut start: i128 = 1;
  for &ni in factors {
    if ni >= 2 {
      let slots: Vec<i128> = (start..start + ni as i128).collect();
      gens.push(make_cycles(slots));
    }
    start += ni as i128;
  }
  Expr::List(gens.into())
}

/// GroupOrder[group] - the number of elements in a group.
pub fn group_order_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GroupOrder", args);
  if args.len() != 1 {
    return Ok(unevaluated());
  }
  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && gargs.is_empty()
    && let Some(order) = mathieu_order(name)
  {
    return Ok(Expr::Integer(order));
  }
  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && gargs.len() == 1
  {
    if name == "AbelianGroup"
      && let Some(factors) = abelian_factors(&gargs[0])
    {
      let order: i128 = factors.iter().map(|&n| n as i128).product();
      return Ok(Expr::Integer(order));
    }
    {
      // Symmetric/Cyclic/Alternating groups accept n = 0 (trivial group,
      // order 1); DihedralGroup requires a positive degree.
      let min_n = i128::from(name == "DihedralGroup");
      if let Expr::Integer(n) = &gargs[0]
        && *n >= min_n
      {
        let n = *n;
        return Ok(match name.as_str() {
          "CyclicGroup" => Expr::Integer(n.max(1)),
          "SymmetricGroup" => Expr::Integer((1..=n).product()),
          "AlternatingGroup" => {
            if n <= 1 {
              Expr::Integer(1)
            } else {
              Expr::Integer((1..=n).product::<i128>() / 2)
            }
          }
          "DihedralGroup" => {
            if n == 1 {
              Expr::Integer(2)
            } else {
              Expr::Integer(2 * n)
            }
          }
          _ => unevaluated(),
        });
      }
    }
  }
  // PermutationGroup[{gens}]: the order is the number of generated elements.
  if let Expr::FunctionCall { name, .. } = &args[0]
    && name == "PermutationGroup"
  {
    let elems = group_elements_ast(std::slice::from_ref(&args[0]))?;
    if let Expr::List(gelems) = &elems {
      return Ok(Expr::Integer(gelems.len() as i128));
    }
  }
  Ok(unevaluated())
}

/// GroupElements[group] - list of all elements in a group as cycle notation.
pub fn group_elements_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GroupElements", args);
  // GroupElements[group, {positions…}] - the elements at the given 1-based
  // positions of the full element list, in the given order (negative positions
  // count from the end; out-of-range positions emit GroupElements::lrank).
  if args.len() == 2 {
    let Expr::List(positions) = &args[1] else {
      return Ok(unevaluated());
    };
    let mut idxs: Vec<i128> = Vec::with_capacity(positions.len());
    for p in positions {
      let Expr::Integer(v) = p else {
        return Ok(unevaluated());
      };
      idxs.push(*v);
    }
    let elems_expr = group_elements_ast(std::slice::from_ref(&args[0]))?;
    let Expr::List(elems) = &elems_expr else {
      return Ok(unevaluated());
    };
    let n = elems.len() as i128;
    let mut selected: Vec<Expr> = Vec::with_capacity(idxs.len());
    for &p in &idxs {
      let idx0 = if p > 0 && p <= n {
        (p - 1) as usize
      } else if p < 0 && -p <= n {
        (n + p) as usize
      } else {
        crate::emit_message(&format!(
          "GroupElements::lrank: Rank {p} is incompatible with group of order {n}."
        ));
        return Ok(unevaluated());
      };
      selected.push(elems[idx0].clone());
    }
    return Ok(Expr::List(selected.into()));
  }
  if args.len() != 1 {
    return Ok(unevaluated());
  }
  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && name == "AbelianGroup"
    && gargs.len() == 1
    && let Some(factors) = abelian_factors(&gargs[0])
  {
    return abelian_group_elements(&factors);
  }
  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && gargs.len() == 1
    && let Some((elements, _)) = named_group_elements(name, &gargs[0])?
  {
    return Ok(elements);
  }
  // PermutationGroup[{gen1, gen2, …}] — the group generated by the given
  // permutations. Enumerate its elements by closing the generators under
  // composition.
  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && name == "PermutationGroup"
    && gargs.len() == 1
    && let Expr::List(generators) = &gargs[0]
    && let Some(elems) = permutation_group_elements(generators)
  {
    return Ok(elems);
  }
  Ok(unevaluated())
}

/// GroupElements[PermutationGroup[{gens}]] — every element of the group
/// generated by the permutation generators `gens` (each in `Cycles` form), in
/// lexicographic image-list order (matching wolframscript). None when a
/// generator is not a valid `Cycles` object or the group is too large to
/// enumerate.
fn permutation_group_elements(generators: &[Expr]) -> Option<Expr> {
  permutation_group_closure(&Expr::List(generators.to_vec().into()))
    .map(|(elements, _)| Expr::List(elements.into()))
}

/// Image of a single point `p` under a permutation given in cycle notation
/// `Cycles[{{…}, …}]`. Points not moved by any cycle are fixed.
fn apply_cycles_to_point(cycles: &Expr, p: i128) -> i128 {
  if let Expr::FunctionCall { name, args } = cycles
    && name == "Cycles"
    && args.len() == 1
    && let Expr::List(cyclist) = &args[0]
  {
    for cyc in cyclist {
      if let Expr::List(items) = cyc {
        for (i, it) in items.iter().enumerate() {
          if let Expr::Integer(v) = it
            && *v == p
            && let Expr::Integer(next) = &items[(i + 1) % items.len()]
          {
            return *next;
          }
        }
      }
    }
  }
  p
}

/// The moved points (support) of a permutation given in cycle notation.
fn cycles_support(cycles: &Expr) -> Vec<i128> {
  let mut pts = Vec::new();
  if let Expr::FunctionCall { name, args } = cycles
    && name == "Cycles"
    && args.len() == 1
    && let Expr::List(cyclist) = &args[0]
  {
    for cyc in cyclist {
      if let Expr::List(items) = cyc {
        for it in items {
          if let Expr::Integer(v) = it {
            pts.push(*v);
          }
        }
      }
    }
  }
  pts
}

/// Whether two permutations in cycle notation are equal as functions: they
/// must agree on every point in the union of their supports (all other points
/// are fixed by both).
fn perms_equal(p: &Expr, q: &Expr) -> bool {
  let mut support = cycles_support(p);
  support.extend(cycles_support(q));
  support.sort_unstable();
  support.dedup();
  support
    .iter()
    .all(|&pt| apply_cycles_to_point(p, pt) == apply_cycles_to_point(q, pt))
}

/// GroupElementQ[group, perm] - True if the permutation `perm` (given in cycle
/// notation) is an element of `group`. A non-permutation `perm` emits the
/// `GroupElementQ::perm` message and stays unevaluated; a group that
/// GroupElements cannot expand also stays unevaluated.
pub fn group_element_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GroupElementQ", args);
  if args.len() != 2 {
    return Ok(unevaluated());
  }
  // The second argument must be a permutation in cycle notation, and the
  // first a group; both are reported.
  let mut bad = false;
  if !matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Cycles") {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "GroupElementQ::perm: ",
      &args[1],
      " is not a valid permutation.",
    ));
    bad = true;
  }
  if !matches!(&args[0], Expr::FunctionCall { name, .. } if name.contains("Group"))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "GroupElementQ::grp: ",
      &args[0],
      " is not a valid group.",
    ));
    bad = true;
  }
  if bad {
    return Ok(unevaluated());
  }
  // Expand the group into its elements; leave unevaluated if GroupElements
  // does not know how to enumerate it.
  let elems = group_elements_ast(std::slice::from_ref(&args[0]))?;
  let Expr::List(gelems) = &elems else {
    return Ok(unevaluated());
  };
  let found = gelems.iter().any(|g| perms_equal(&args[1], g));
  Ok(bool_expr(found))
}

/// GroupElementPosition[group, perm] - the 1-based position of the permutation
/// `perm` in `GroupElements[group]`. A non-permutation `perm` leaves the call
/// unevaluated; a permutation that is not in the group emits the
/// `GroupElementPosition::noin` message and stays unevaluated.
pub fn group_element_position_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GroupElementPosition", args);
  if args.len() != 2 {
    return Ok(unevaluated());
  }
  if !matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Cycles") {
    return Ok(unevaluated());
  }
  let elems = group_elements_ast(std::slice::from_ref(&args[0]))?;
  let Expr::List(gelems) = &elems else {
    return Ok(unevaluated());
  };
  if let Some(i) = gelems.iter().position(|g| perms_equal(&args[1], g)) {
    Ok(Expr::Integer(i as i128 + 1))
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "GroupElementPosition::noin: Permutation ",
      &args[1],
      " does not belong to group.",
    ));
    Ok(unevaluated())
  }
}

/// GroupOrbits[group, {points…}] - the orbits of the given seed points under
/// the group action. Each orbit is the sorted set of images of a seed under
/// every group element; duplicate orbits are removed and the result is sorted
/// lexicographically (independent of the seed order), matching wolframscript.
pub fn group_orbits_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GroupOrbits", args);
  if args.len() != 2 {
    return Ok(unevaluated());
  }
  // Seed points must be a flat list of integers.
  let Expr::List(points) = &args[1] else {
    return Ok(unevaluated());
  };
  let mut seeds: Vec<i128> = Vec::with_capacity(points.len());
  // What is no integer is moved by nothing.
  let mut fixed: Vec<Expr> = Vec::new();
  for p in points {
    match p {
      Expr::Integer(v) => seeds.push(*v),
      other => fixed.push(other.clone()),
    }
  }
  fixed.sort_by(crate::functions::list_helpers_ast::canonical_cmp);
  // Group elements as a list of Cycles; anything else leaves the call
  // unevaluated (e.g. groups GroupElements does not expand).
  let elems = group_elements_ast(std::slice::from_ref(&args[0]))?;
  let Expr::List(gelems) = &elems else {
    return Ok(unevaluated());
  };

  let orbit_of = |p: i128| -> Vec<i128> {
    let mut set: std::collections::BTreeSet<i128> =
      std::collections::BTreeSet::new();
    for g in gelems {
      set.insert(apply_cycles_to_point(g, p));
    }
    set.into_iter().collect()
  };

  // Collect the distinct orbits of the seeds, then sort them.
  let mut orbits: Vec<Vec<i128>> = Vec::new();
  for &p in &seeds {
    let orb = orbit_of(p);
    // (A point that nothing moves counts as often as it is given.)
    if orb.len() == 1 || !orbits.contains(&orb) {
      orbits.push(orb);
    }
  }
  orbits.sort();

  let mut result: Vec<Expr> = orbits
    .into_iter()
    .map(|o| {
      Expr::List(o.into_iter().map(Expr::Integer).collect::<Vec<_>>().into())
    })
    .collect();
  // (Other numbers take their place among the first points.)
  for p in fixed {
    let value = crate::functions::math_ast::try_eval_to_f64(&p);
    let place = value.and_then(|v| {
      result.iter().position(|orbit| {
        matches!(orbit, Expr::List(points)
          if points
            .first()
            .and_then(crate::functions::math_ast::try_eval_to_f64)
            .is_none_or(|first| v < first))
      })
    });
    let orbit = Expr::List(vec![p].into());
    result.insert(place.unwrap_or(result.len()), orbit);
  }
  Ok(Expr::List(result.into()))
}

/// GroupElements[AlternatingGroup[n]] - all even permutations of {1, ..., n}
/// in canonical cycle notation, ordered lexicographically by their image list
/// (i.e. by PermutationList), matching wolframscript.
fn alternating_group_elements(n: usize) -> Expr {
  // n <= 1: the trivial group, just the identity Cycles[{}].
  if n <= 1 {
    return Expr::List(vec![make_cycles_multi(Vec::new())].into());
  }
  // Enumerate all permutations of {1, ..., n} in lexicographic image order,
  // keeping only the even ones (sign +1).
  let mut image: Vec<i128> = (1..=n as i128).collect();
  let mut elements: Vec<Expr> = Vec::new();
  loop {
    if permutation_is_even(&image) {
      elements.push(images_to_cycles(&image));
    }
    if !next_permutation(&mut image) {
      break;
    }
  }
  Expr::List(elements.into())
}

/// Whether the permutation given as a 1-based image list is even (sign +1).
fn permutation_is_even(image: &[i128]) -> bool {
  let n = image.len();
  let mut visited = vec![false; n];
  let mut transpositions = 0usize;
  for start in 0..n {
    if visited[start] {
      continue;
    }
    let mut len = 0usize;
    let mut cur = start;
    while !visited[cur] {
      visited[cur] = true;
      cur = (image[cur] - 1) as usize;
      len += 1;
    }
    // A cycle of length L contributes (L - 1) transpositions.
    transpositions += len - 1;
  }
  transpositions.is_multiple_of(2)
}

/// In-place next lexicographic permutation of `image`; returns false when the
/// sequence is already the last (descending) permutation.
fn next_permutation(image: &mut [i128]) -> bool {
  let n = image.len();
  if n < 2 {
    return false;
  }
  let mut i = n - 1;
  while i > 0 && image[i - 1] >= image[i] {
    i -= 1;
  }
  if i == 0 {
    return false;
  }
  let mut j = n - 1;
  while image[j] <= image[i - 1] {
    j -= 1;
  }
  image.swap(i - 1, j);
  image[i..].reverse();
  true
}

/// Convert a permutation given as an image list (`image[i-1]` is the image of
/// point `i`, 1-based values) into canonical `Cycles[{...}]` form: each cycle
/// starts at its smallest element, cycles are ordered by that smallest element,
/// and fixed points are dropped.
fn images_to_cycles(image: &[i128]) -> Expr {
  let n = image.len();
  let mut visited = vec![false; n];
  let mut cycles: Vec<Vec<i128>> = Vec::new();
  for start in 0..n {
    if visited[start] {
      continue;
    }
    let mut cycle = Vec::new();
    let mut cur = start;
    loop {
      visited[cur] = true;
      cycle.push((cur + 1) as i128);
      cur = (image[cur] - 1) as usize;
      if cur == start {
        break;
      }
    }
    if cycle.len() >= 2 {
      cycles.push(cycle);
    }
  }
  // Each cycle already starts at its smallest element (we enter cycles at the
  // smallest unvisited point) and cycles are produced in ascending order.
  make_cycles_multi(cycles)
}

/// GroupElements[DihedralGroup[n]] - all 2n symmetries of a regular n-gon as
/// permutations of {1, ..., m}, in canonical cycle notation, ordered exactly
/// as wolframscript does (lexicographically by image list).
fn dihedral_group_elements(n: usize) -> Expr {
  // Point set and base permutations match wolframscript's conventions:
  // - DihedralGroup[1] acts on 2 points: identity and the swap (1 2).
  // - DihedralGroup[2] acts on 4 points: the Klein four-group {e,(12),(34),(12)(34)}.
  // - DihedralGroup[n>=3] acts on n points as the symmetries of a regular n-gon.
  let mut elements: Vec<Vec<i128>> = Vec::new();
  if n == 1 {
    elements.push(vec![1, 2]); // identity
    elements.push(vec![2, 1]); // reflection
  } else if n == 2 {
    // Klein four-group acting on {1,2,3,4}.
    for image in [
      vec![1, 2, 3, 4],
      vec![2, 1, 3, 4],
      vec![1, 2, 4, 3],
      vec![2, 1, 4, 3],
    ] {
      elements.push(image);
    }
  } else {
    // Rotation r: i -> (i mod n) + 1. Reflection s: fixes 1, reverses 2..n.
    let rotate = |image: &[i128]| -> Vec<i128> {
      // Apply r after the given permutation: r(image[i]).
      image.iter().map(|&v| (v % n as i128) + 1).collect()
    };
    // Build identity image.
    let identity: Vec<i128> = (1..=n as i128).collect();
    // Reflection image: s(1)=1, s(i)=n+2-i for i>=2.
    let reflection: Vec<i128> = (1..=n as i128)
      .map(|i| if i == 1 { 1 } else { n as i128 + 2 - i })
      .collect();
    // Rotations r^k and reflections r^k . s for k = 0..n-1.
    let mut cur_rot = identity.clone();
    let mut cur_ref = reflection.clone();
    for _ in 0..n {
      elements.push(cur_rot.clone());
      elements.push(cur_ref.clone());
      cur_rot = rotate(&cur_rot);
      cur_ref = rotate(&cur_ref);
    }
  }
  // Sort elements lexicographically by their image list (wolframscript order).
  elements.sort();
  elements.dedup();
  let cycle_exprs: Vec<Expr> =
    elements.iter().map(|img| images_to_cycles(img)).collect();
  Expr::List(cycle_exprs.into())
}

/// The elements of AbelianGroup[factors], after claiming their memory:
/// the group order times the degree (the sum of the factors) entries.
fn abelian_group_elements(factors: &[usize]) -> Result<Expr, InterpreterError> {
  let order = factors
    .iter()
    .fold(1u128, |acc, &f| acc.saturating_mul(f as u128));
  let degree = factors
    .iter()
    .fold(0u128, |acc, &f| acc.saturating_add(f as u128));
  crate::evaluator::reserve_memory(
    order
      .saturating_mul(degree.max(1))
      .saturating_mul(std::mem::size_of::<Expr>() as u128),
  )?;
  Ok(abelian_group_elements_unclaimed(factors))
}

fn abelian_group_elements_unclaimed(factors: &[usize]) -> Expr {
  // Slot ranges per factor: slot_starts[i] is the first slot of factor i.
  let mut slot_starts: Vec<i128> = Vec::with_capacity(factors.len());
  let mut start: i128 = 1;
  for &ni in factors {
    slot_starts.push(start);
    start += ni as i128;
  }

  // Iterate (k_1, ..., k_m) in lex order with the rightmost varying fastest.
  let mut powers = vec![0usize; factors.len()];
  let mut elements = Vec::new();
  loop {
    let mut cycles_for_element: Vec<Vec<i128>> = Vec::new();
    for (i, &ni) in factors.iter().enumerate() {
      let k = powers[i];
      if k == 0 || ni < 2 {
        continue;
      }
      let s = slot_starts[i];
      let slots: Vec<i128> = (s..s + ni as i128).collect();
      cycles_for_element.extend(cyclic_power_cycles(&slots, k));
    }
    elements.push(make_cycles_multi(cycles_for_element));

    // Increment the odometer from the right.
    if factors.is_empty() {
      break;
    }
    let mut idx = factors.len();
    let mut carried = true;
    while idx > 0 && carried {
      idx -= 1;
      powers[idx] += 1;
      if powers[idx] >= factors[idx] {
        powers[idx] = 0;
      } else {
        carried = false;
      }
    }
    if carried {
      break;
    }
  }
  Expr::List(elements.into())
}

/// Compute the disjoint-cycle decomposition of the k-th power of a single
/// cyclic permutation acting on `slots` (treated in order). Returns an empty
/// vec for the identity (k % n == 0).
fn cyclic_power_cycles(slots: &[i128], k: usize) -> Vec<Vec<i128>> {
  let n = slots.len();
  if n == 0 || k.is_multiple_of(n) {
    return Vec::new();
  }
  let mut visited = vec![false; n];
  let mut cycles = Vec::new();
  for start in 0..n {
    if visited[start] {
      continue;
    }
    let mut cycle = Vec::new();
    let mut i = start;
    loop {
      visited[i] = true;
      cycle.push(slots[i]);
      i = (i + k) % n;
      if i == start {
        break;
      }
    }
    if cycle.len() > 1 {
      cycles.push(cycle);
    }
  }
  cycles
}

fn make_cycles(cycle: Vec<i128>) -> Expr {
  call1(
    "Cycles",
    Expr::List(
      vec![Expr::List(cycle.into_iter().map(Expr::Integer).collect())].into(),
    ),
  )
}

fn make_cycles_multi(cycles: Vec<Vec<i128>>) -> Expr {
  call1(
    "Cycles",
    Expr::List(
      cycles
        .into_iter()
        .map(|c| Expr::List(c.into_iter().map(Expr::Integer).collect()))
        .collect(),
    ),
  )
}

fn symmetric_group_generators(n: usize) -> Expr {
  // S_0 and S_1 are trivial: no generators.
  if n <= 1 {
    return Expr::List(vec![].into());
  }
  // S_2 is generated by the single transposition (1 2); the n-cycle would
  // coincide with it, so wolframscript returns just {Cycles[{{1, 2}}]}.
  if n == 2 {
    return Expr::List(vec![make_cycles(vec![1, 2])].into());
  }
  let transposition = make_cycles(vec![1, 2]);
  let n_cycle: Vec<i128> = (1..=n as i128).collect();
  let rotation = make_cycles(n_cycle);
  Expr::List(vec![transposition, rotation].into())
}

fn cyclic_group_generators(n: usize) -> Expr {
  // C_0 and C_1 are trivial: no generators.
  if n <= 1 {
    return Expr::List(vec![].into());
  }
  let n_cycle: Vec<i128> = (1..=n as i128).collect();
  Expr::List(vec![make_cycles(n_cycle)].into())
}

fn dihedral_group_generators(n: usize) -> Expr {
  if n <= 1 {
    // DihedralGroup[1] has order 2: a single reflection swapping points 1 and 2.
    return Expr::List(vec![make_cycles(vec![1, 2])].into());
  }
  if n == 2 {
    return Expr::List(
      vec![make_cycles(vec![1, 2]), make_cycles(vec![3, 4])].into(),
    );
  }

  // Reflection: for even n pairs (i, n+1-i); for odd n pairs (i, n+2-i) for i>=2
  let mut reflection_cycles = Vec::new();
  if n.is_multiple_of(2) {
    for i in 1..=(n / 2) {
      reflection_cycles.push(vec![i as i128, (n + 1 - i) as i128]);
    }
  } else {
    // Odd n: element 1 is fixed, pairs are (2,n), (3,n-1), ...
    for i in 2..=n.div_ceil(2) {
      reflection_cycles.push(vec![i as i128, (n + 2 - i) as i128]);
    }
  }
  let reflection = make_cycles_multi(reflection_cycles);
  let n_cycle: Vec<i128> = (1..=n as i128).collect();
  let rotation = make_cycles(n_cycle);
  Expr::List(vec![reflection, rotation].into())
}

fn alternating_group_generators(n: usize) -> Expr {
  // A_0, A_1 and A_2 are trivial: no generators.
  if n <= 2 {
    return Expr::List(vec![].into());
  }
  if n == 3 {
    return Expr::List(vec![make_cycles(vec![1, 2, 3])].into());
  }
  let three_cycle = make_cycles(vec![1, 2, 3]);
  let second_gen = if n % 2 == 1 {
    make_cycles((1..=n as i128).collect())
  } else {
    make_cycles((2..=n as i128).collect())
  };
  Expr::List(vec![three_cycle, second_gen].into())
}

// ─── CovarianceFunction[ARMAProcess[...], s, t] ───────────────────────

/// The values of a time series: the elements of a list of numbers and
/// symbolic expressions as they are, otherwise [`series_values`].
fn scalar_series(data: &Expr) -> Option<Vec<Expr>> {
  match data {
    Expr::List(items)
      if !items.is_empty()
        && !items.iter().any(|e| {
          matches!(
            e,
            Expr::List(_)
              | Expr::String(_)
              | Expr::Association(_)
              | Expr::Rule { .. }
              | Expr::RuleDelayed { .. }
          )
        }) =>
    {
      Some(items.to_vec())
    }
    _ => series_values(data),
  }
}

/// CovarianceFunction[data, h] gives the sample autocovariance of a numeric
/// time series at lag `h`:
///   γ(h) = (1/n) · Σ_{t=1}^{n-|h|} (x_t − x̄)(x_{t+|h|} − x̄),  n = Length[data].
/// (Note the 1/n normalization, not 1/(n−h).) The autocovariance is symmetric,
/// so negative lags equal their magnitude. A lag whose magnitude is not less
/// than the series length emits `CovarianceFunction::bdlag` and stays
/// unevaluated. Returns `None` for non-numeric data or a non-integer lag so the
/// caller leaves the call unevaluated.
pub fn covariance_function_data(
  data: &Expr,
  lag: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let Expr::Integer(h) = lag else {
    return None;
  };
  let h = *h;
  // A list of `{time, value}` pairs (or a temporal object) is estimated
  // from its values; any other numeric list is used as it is.
  let items = scalar_series(data)?;
  let items = &items[..];
  let n = items.len();
  // The lag magnitude must be strictly less than the series length.
  if h.unsigned_abs() >= n as u128 {
    return Some(Ok(call(
      "CovarianceFunction",
      vec![data.clone(), lag.clone()],
    )));
  }
  let mean = match mean_ast(&[Expr::List(items.to_vec().into())]) {
    Ok(m) => m,
    Err(e) => return Some(Err(e)),
  };
  let dev = |x: &Expr| minus2(x.clone(), mean.clone());
  let h_us = h.unsigned_abs() as usize;
  let mut terms = Vec::new();
  for t in 0..(n - h_us) {
    terms.push(times2(dev(&items[t]), dev(&items[t + h_us])));
  }
  let sum = plus(terms);
  let result = div2(sum, Expr::Integer(n as i128));
  Some(crate::evaluator::evaluate_expr_to_expr(&result))
}

/// `name[data, spec]` for the correlation functions of a time series at a lag
/// specification that is no single admissible integer: `{h}` runs from 0 (a
/// partial correlation from 1) to `h`, `{h1, h2}` and `{h1, h2, dh}` between
/// their ends. `None` for a single lag in range, and for anything but data.
pub fn lag_range_ast(name: &str, args: &[Expr]) -> Option<Expr> {
  let [data, spec] = args else {
    return None;
  };
  let partial = name == "PartialCorrelationFunction";
  let values = if partial {
    series_values(data)?
  } else {
    scalar_series(data)?
  };
  let n = values.len() as i128;
  if n == 0 {
    return None;
  }
  let valid = |h: i128| h.abs() < n && !(partial && h == 0);
  let range = |from: i128, to: i128, step: i128| -> Option<Vec<i128>> {
    if step == 0 || !valid(to) || !valid(from) {
      return None;
    }
    let step = if (to - from) * step < 0 { -step } else { step };
    let mut lags = Vec::new();
    let mut h = from;
    while (step > 0 && h <= to) || (step < 0 && h >= to) {
      if !(partial && h == 0) {
        lags.push(h);
      }
      h += step;
    }
    Some(lags)
  };
  let lags = match spec {
    Expr::Integer(h) if valid(*h) => return None,
    Expr::List(bounds) => match &bounds[..] {
      [Expr::Integer(to)] => {
        let from = i128::from(partial);
        if *to < 0 {
          range(*to, -from, 1)
        } else {
          range(from, *to, 1)
        }
      }
      [Expr::Integer(from), Expr::Integer(to)] => range(*from, *to, 1),
      [Expr::Integer(from), Expr::Integer(to), Expr::Integer(step)] => {
        range(*from, *to, *step)
      }
      _ => None,
    },
    _ => None,
  };
  let Some(lags) = lags else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{name}::bdlag: The lag specification "),
      spec,
      if partial {
        " should be a symbol, a nonzero integer with magnitude less than the \
         length of the data or a range specification indicating such integers."
      } else {
        " should be a symbol, an integer with magnitude less than the length \
         of the data or a range specification indicating such integers."
      },
    ));
    return Some(unevaluated(name, args));
  };
  Some(Expr::List(
    lags
      .into_iter()
      .map(|h| call(name, vec![data.clone(), Expr::Integer(h)]))
      .collect(),
  ))
}

/// AbsoluteCorrelationFunction[data, hspec] — the non-centered second
/// moment estimate Σ x_t x_(t+|h|) / n (plain products, no conjugation —
/// wolframscript-verified on complex data). hspec is an integer lag,
/// {hmax} (lags 0..hmax), or {h1, h2} (lags h1..h2); a lag magnitude at
/// or beyond the data length emits bdlag.
pub fn absolute_correlation_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("AbsoluteCorrelationFunction", args));
  if args.len() != 2 {
    return unevaluated();
  }
  let Expr::List(items) = &args[0] else {
    return unevaluated();
  };
  if scalar_series(&args[0]).is_none_or(|values| values.len() != items.len())
    || items.is_empty()
  {
    return unevaluated();
  }
  let n = items.len();
  let Expr::Integer(h) = &args[1] else {
    return unevaluated();
  };
  let h = h.unsigned_abs() as usize;
  if h >= n {
    return unevaluated();
  }
  let terms: Vec<Expr> = (0..(n - h))
    .map(|t| times2(items[t].clone(), items[t + h].clone()))
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&div2(
    plus(terms),
    Expr::Integer(n as i128),
  ))
}

/// CovarianceFunction[proc, s, t] gives the autocovariance Cov[X_s, X_t]
/// for the stochastic process `proc`. This implementation handles
/// ARMA(p, q) processes for (p, q) ∈ {(1,0), (0,1), (1,1)}, returning
/// a closed-form expression that matches wolframscript.
pub fn covariance_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Ok(unevaluated("CovarianceFunction", args));
  }
  if let Some(result) = process_covariance(&args[0], &args[1], &args[2]) {
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  if let Some(result) = arma_covariance(&args[0], &args[1], &args[2]) {
    // Re-evaluate so the inner Times/Divide combine into canonical
    // negative-power form. Without this, the printer renders sub-terms
    // as the parser's literal `Times[-1, x/y]` instead of `-((x*y)/z)`.
    return crate::evaluator::evaluate_expr_to_expr(&result);
  }
  Ok(unevaluated("CovarianceFunction", args))
}

/// CovarianceFunction[proc, t1, t2] closed forms for the directly
/// parameterized random processes (all wolframscript-verified).
fn process_covariance(proc: &Expr, t1: &Expr, t2: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = proc else {
    return None;
  };
  let neg = |a: Expr| times2(Expr::Integer(-1), a);
  let sq = |a: &Expr| pow2(a.clone(), Expr::Integer(2));
  let min = call("Min", vec![t1.clone(), t2.clone()]);
  let max = call("Max", vec![t1.clone(), t2.clone()]);
  match (name.as_str(), args.as_slice()) {
    ("WienerProcess", [_, sp]) => Some(times2(sq(sp), min)),
    ("PoissonProcess", [l]) => Some(times2(l.clone(), min)),
    ("BinomialProcess", [pp]) => Some(times2(
      times2(plus2(Expr::Integer(1), neg(pp.clone())), pp.clone()),
      min,
    )),
    ("RandomWalkProcess", [_] | [_, _]) => {
      let step = call1(
        "Variance",
        Expr::CurriedCall {
          func: Box::new(proc.clone()),
          args: vec![Expr::Integer(1)],
        },
      );
      Some(times2(step, min))
    }
    // Only equal times covary for the independent-step processes.
    ("BernoulliProcess", [pp]) => {
      let value = times2(plus2(Expr::Integer(1), neg(pp.clone())), pp.clone());
      let cond = Expr::Comparison {
        operands: vec![t1.clone(), t2.clone()],
        operators: vec![ComparisonOp::Equal],
      };
      Some(call(
        "Piecewise",
        vec![
          Expr::List(vec![Expr::List(vec![value, cond].into())].into()),
          Expr::Integer(0),
        ],
      ))
    }
    ("WhiteNoiseProcess", [dist]) => {
      let var = variance_ast(std::slice::from_ref(dist)).ok()?;
      if matches!(&var, Expr::FunctionCall { name, .. } if name == "Variance") {
        return None;
      }
      Some(times2(
        var,
        call("DiscreteDelta", vec![plus2(neg(t1.clone()), t2.clone())]),
      ))
    }
    // Stationary Ornstein-Uhlenbeck: s^2 E^(-th |t1 - t2|) / (2 th).
    ("OrnsteinUhlenbeckProcess", [_, sp, th]) => {
      let decay = pow2(
        const_expr("E"),
        times2(th.clone(), call1("Abs", plus2(t1.clone(), neg(t2.clone())))),
      );
      Some(div2(
        sq(sp),
        times2(times2(Expr::Integer(2), decay), th.clone()),
      ))
    }
    // Brownian bridge: s^2 (tb - Max)(Min - ta)/(tb - ta).
    ("BrownianBridgeProcess", [sp, Expr::List(p1), Expr::List(p2)])
      if p1.len() == 2 && p2.len() == 2 =>
    {
      let (ta, tb) = (&p1[0], &p2[0]);
      Some(div2(
        times2(
          times2(sq(sp), plus2(tb.clone(), neg(max))),
          plus2(neg(ta.clone()), min),
        ),
        plus2(neg(ta.clone()), tb.clone()),
      ))
    }
    // Geometric Brownian motion:
    // x0^2 E^(m (t1 + t2)) (E^(s^2 Min) - 1).
    ("GeometricBrownianMotionProcess", [m, sp, x0]) => {
      let growth = pow2(
        const_expr("E"),
        times2(m.clone(), plus2(t1.clone(), t2.clone())),
      );
      let bump = plus2(
        Expr::Integer(-1),
        pow2(const_expr("E"), times2(sq(sp), min)),
      );
      Some(times2(times2(growth, bump), sq(x0)))
    }
    _ => None,
  }
}

/// BiweightMidvariance[data] / BiweightMidvariance[data, c] — the robust
/// dispersion estimate
///   n Σ_{|u|<1} (x - M)^2 (1 - u^2)^4 / (Σ_{|u|<1} (1 - u^2)(1 - 5 u^2))^2
/// with u = (x - M)/(c MAD), M the median, MAD the median absolute
/// deviation, and default c = 9 (formula hand-verified against
/// wolframscript's exact rationals). MAD == 0 gives Indeterminate.
pub fn biweight_midvariance_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("BiweightMidvariance", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }
  let Expr::List(items) = &args[0] else {
    return unevaluated();
  };
  if items.is_empty() || !all_numeric_scalars(items) {
    return unevaluated();
  }
  let c = match args.get(1) {
    None => Expr::Integer(9),
    Some(e) if try_eval_to_f64(e).is_some() => e.clone(),
    _ => return unevaluated(),
  };
  let ev = crate::evaluator::evaluate_expr_to_expr;
  let median = ev(&call1("Median", args[0].clone()))?;
  // Machine-real data: the same sums, accumulated directly in f64.
  if let (Some(xs), Some(cf), Expr::Real(med)) =
    (machine_real_values(items), try_eval_to_f64(&c), &median)
  {
    let med = *med;
    let deviations: Vec<Expr> =
      xs.iter().map(|x| Expr::Real((x - med).abs())).collect();
    let mad = ev(&call1("Median", Expr::List(deviations.into())))?;
    let Some(mad) = try_eval_to_f64(&mad) else {
      return unevaluated();
    };
    if mad == 0.0 {
      return Ok(id_expr("Indeterminate"));
    }
    let scale = cf * mad;
    let (mut num, mut den) = (Vec::new(), Vec::new());
    for x in &xs {
      let dev = x - med;
      let u = dev / scale;
      if u.abs() >= 1.0 {
        continue;
      }
      let one_minus = 1.0 - u * u;
      num.push(dev * dev * wolfram_powi(one_minus, 4));
      den.push(one_minus * (1.0 - 5.0 * u * u));
    }
    if den.is_empty() {
      return Ok(id_expr("Indeterminate"));
    }
    if let (Some(num), Some(den)) =
      (machine_real_plus(&num), machine_real_plus(&den))
    {
      return ev(&div2(
        times2(Expr::Integer(xs.len() as i128), Expr::Real(num)),
        pow2(Expr::Real(den), Expr::Integer(2)),
      ));
    }
  }
  let deviations: Vec<Expr> = items
    .iter()
    .map(|x| call1("Abs", minus2(x.clone(), median.clone())))
    .collect();
  let mad = ev(&call1("Median", Expr::List(deviations.into())))?;
  match try_eval_to_f64(&mad) {
    Some(v) if v != 0.0 => {}
    Some(_) => return Ok(id_expr("Indeterminate")),
    None => return unevaluated(),
  }
  let scale = times2(c, mad);
  let mut num_terms: Vec<Expr> = Vec::new();
  let mut den_terms: Vec<Expr> = Vec::new();
  for x in items {
    let dev = minus2(x.clone(), median.clone());
    let u = ev(&div2(dev.clone(), scale.clone()))?;
    let Some(u_f) = try_eval_to_f64(&u) else {
      return unevaluated();
    };
    if u_f.abs() >= 1.0 {
      continue;
    }
    let u2 = pow2(u.clone(), Expr::Integer(2));
    let one_minus = minus2(Expr::Integer(1), u2.clone());
    num_terms.push(times2(
      pow2(dev, Expr::Integer(2)),
      pow2(one_minus.clone(), Expr::Integer(4)),
    ));
    den_terms.push(times2(
      one_minus,
      minus2(Expr::Integer(1), times2(Expr::Integer(5), u2)),
    ));
  }
  if den_terms.is_empty() {
    return Ok(id_expr("Indeterminate"));
  }
  let total = |ts: Vec<Expr>| plus(ts);
  ev(&div2(
    times2(Expr::Integer(items.len() as i128), total(num_terms)),
    pow2(total(den_terms), Expr::Integer(2)),
  ))
}

/// CorrelationFunction[proc, t1, t2] closed forms (Cov normalized by the
/// slice standard deviations), in wolframscript's display shapes.
pub fn process_correlation(proc: &Expr, t1: &Expr, t2: &Expr) -> Option<Expr> {
  // A weakly stationary ARMA-family process correlates by the lag alone.
  if extract_arma_params(proc).is_some() {
    let result = match (t1, t2) {
      (Expr::Integer(s), Expr::Integer(t)) => {
        arma_family_correlation(proc, t - s)
      }
      _ => arma_symbolic_correlation(proc, t1, t2),
    };
    return result.and_then(Result::ok);
  }
  let Expr::FunctionCall { name, args } = proc else {
    return None;
  };
  let neg = |a: Expr| times2(Expr::Integer(-1), a);
  let sq = |a: &Expr| pow2(a.clone(), Expr::Integer(2));
  let min = call("Min", vec![t1.clone(), t2.clone()]);
  match (name.as_str(), args.as_slice()) {
    // The scale cancels for all three counting/Brownian cases.
    ("WienerProcess" | "RandomWalkProcess", [_, _])
    | ("PoissonProcess" | "BinomialProcess" | "RandomWalkProcess", [_]) => {
      Some(div2(min, call1("Sqrt", times2(t1.clone(), t2.clone()))))
    }
    ("OrnsteinUhlenbeckProcess", [_, _, th]) => Some(pow2(
      const_expr("E"),
      neg(times2(
        th.clone(),
        call1("Abs", plus2(t1.clone(), neg(t2.clone()))),
      )),
    )),
    ("BernoulliProcess", [_]) => {
      Some(call("KroneckerDelta", vec![t1.clone(), t2.clone()]))
    }
    ("WhiteNoiseProcess", [_]) => Some(call(
      "DiscreteDelta",
      vec![plus2(neg(t1.clone()), t2.clone())],
    )),
    // The bridge numerator is the covariance numerator expanded via
    // Max + Min == t1 + t2 and Max Min == t1 t2.
    ("BrownianBridgeProcess", [_, Expr::List(p1), Expr::List(p2)])
      if p1.len() == 2 && p2.len() == 2 =>
    {
      let (ta, tb) = (&p1[0], &p2[0]);
      let numer = plus2(
        plus2(
          neg(times2(t1.clone(), t2.clone())),
          times2(
            ta.clone(),
            plus2(plus2(t1.clone(), t2.clone()), neg(tb.clone())),
          ),
        ),
        times2(plus2(neg(ta.clone()), tb.clone()), min),
      );
      let leg = |t: &Expr| {
        call1(
          "Sqrt",
          times2(
            plus2(t.clone(), neg(ta.clone())),
            plus2(neg(t.clone()), tb.clone()),
          ),
        )
      };
      Some(div2(numer, times2(leg(t1), leg(t2))))
    }
    ("GeometricBrownianMotionProcess", [_, sp, _]) => {
      let bump = |arg: Expr| {
        plus2(
          Expr::Integer(-1),
          pow2(const_expr("E"), times2(sq(sp), arg)),
        )
      };
      Some(div2(
        bump(min),
        times2(
          call1("Sqrt", bump(t1.clone())),
          call1("Sqrt", bump(t2.clone())),
        ),
      ))
    }
    _ => None,
  }
}

/// AbsoluteCorrelationFunction[proc, t1, t2] closed forms
/// (Mean[t1] Mean[t2] + Cov[t1, t2]) in wolframscript's display shapes.
pub fn process_absolute_correlation(
  proc: &Expr,
  t1: &Expr,
  t2: &Expr,
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = proc else {
    return None;
  };
  let neg = |a: Expr| times2(Expr::Integer(-1), a);
  let sq = |a: &Expr| pow2(a.clone(), Expr::Integer(2));
  let min = call("Min", vec![t1.clone(), t2.clone()]);
  match (name.as_str(), args.as_slice()) {
    ("WienerProcess", [m, sp]) => Some(plus2(
      times2(times2(sq(m), t1.clone()), t2.clone()),
      times2(sq(sp), min),
    )),
    ("PoissonProcess", [l]) => Some(plus2(
      times2(times2(sq(l), t1.clone()), t2.clone()),
      times2(l.clone(), min),
    )),
    ("BinomialProcess", [pp]) => Some(plus2(
      times2(times2(sq(pp), t1.clone()), t2.clone()),
      times2(
        times2(plus2(Expr::Integer(1), neg(pp.clone())), pp.clone()),
        min,
      ),
    )),
    ("OrnsteinUhlenbeckProcess", [m, sp, th]) => {
      let decay = pow2(
        const_expr("E"),
        times2(th.clone(), call1("Abs", plus2(t1.clone(), neg(t2.clone())))),
      );
      Some(plus2(
        sq(m),
        div2(sq(sp), times2(times2(Expr::Integer(2), decay), th.clone())),
      ))
    }
    // wolframscript reports the plain covariance here (no mean-squared
    // term) — replicated.
    ("WhiteNoiseProcess", [dist]) => {
      let var = variance_ast(std::slice::from_ref(dist)).ok()?;
      if matches!(&var, Expr::FunctionCall { name, .. } if name == "Variance") {
        return None;
      }
      Some(times2(
        var,
        call("DiscreteDelta", vec![plus2(neg(t1.clone()), t2.clone())]),
      ))
    }
    ("BernoulliProcess", [pp]) => {
      let eq = Expr::Comparison {
        operands: vec![t1.clone(), t2.clone()],
        operators: vec![ComparisonOp::Equal],
      };
      let ne = Expr::Comparison {
        operands: vec![t1.clone(), t2.clone()],
        operators: vec![ComparisonOp::NotEqual],
      };
      Some(call(
        "Piecewise",
        vec![
          Expr::List(
            vec![
              Expr::List(vec![pp.clone(), eq].into()),
              Expr::List(vec![sq(pp), ne].into()),
            ]
            .into(),
          ),
          Expr::Integer(0),
        ],
      ))
    }
    ("GeometricBrownianMotionProcess", [m, sp, x0]) => Some(times2(
      pow2(
        const_expr("E"),
        plus2(
          times2(m.clone(), plus2(t1.clone(), t2.clone())),
          times2(sq(sp), min),
        ),
      ),
      sq(x0),
    )),
    ("BrownianBridgeProcess", [sp, Expr::List(p1), Expr::List(p2)])
      if p1.len() == 2 && p2.len() == 2 =>
    {
      let (ta, a) = (&p1[0], &p1[1]);
      let (tb, b) = (&p2[0], &p2[1]);
      let span = plus2(neg(ta.clone()), tb.clone());
      let mean_at = |t: &Expr| {
        plus2(
          a.clone(),
          div2(
            times2(
              plus2(neg(a.clone()), b.clone()),
              plus2(t.clone(), neg(ta.clone())),
            ),
            span.clone(),
          ),
        )
      };
      let mean_product = times2(mean_at(t1), mean_at(t2));
      let cov = times2(
        sq(sp),
        plus2(
          div2(
            plus2(
              neg(times2(t1.clone(), t2.clone())),
              times2(
                ta.clone(),
                plus2(plus2(t1.clone(), t2.clone()), neg(tb.clone())),
              ),
            ),
            span,
          ),
          min,
        ),
      );
      Some(plus2(mean_product, cov))
    }
    _ => None,
  }
}

/// Extract `(ar_list, ma_list, variance)` from an `ARMAProcess[...]` call,
/// stripping a leading scalar constant if present.
pub(crate) fn extract_arma_params(
  proc: &Expr,
) -> Option<(Vec<Expr>, Vec<Expr>, Expr)> {
  let (name, args) = match proc {
    Expr::FunctionCall { name, args } => (name.as_str(), args),
    _ => return None,
  };
  // `ARProcess[{a…}, v]` and `MAProcess[{b…}, v]` (each with an optional
  // leading constant) are the ARMA process with no terms of the other kind.
  if matches!(name, "ARProcess" | "MAProcess") {
    let (coefficients, v) = match args.as_slice() {
      [Expr::List(coefficients), v] => (coefficients, v),
      [c, Expr::List(coefficients), v] if !matches!(c, Expr::List(_)) => {
        (coefficients, v)
      }
      _ => return None,
    };
    // A vector process (matrix coefficients) is not a scalar ARMA one.
    if coefficients.iter().any(|c| matches!(c, Expr::List(_))) {
      return None;
    }
    let coefficients: Vec<Expr> = coefficients.to_vec();
    return Some(if name == "ARProcess" {
      (coefficients, Vec::new(), v.clone())
    } else {
      (Vec::new(), coefficients, v.clone())
    });
  }
  if name != "ARMAProcess" {
    return None;
  }
  let a: Vec<Expr> = args.iter().cloned().collect();
  // Strip optional leading scalar constant: ARMAProcess[c, ar, ma, v, …].
  let rest: &[Expr] = if !a.is_empty() && matches!(&a[0], Expr::List(_)) {
    &a[..]
  } else if a.len() >= 4 && matches!(&a[1], Expr::List(_)) {
    &a[1..]
  } else {
    return None;
  };
  if rest.len() < 3 {
    return None;
  }
  let ar = match &rest[0] {
    Expr::List(xs) => xs.iter().cloned().collect(),
    _ => return None,
  };
  let ma = match &rest[1] {
    Expr::List(xs) => xs.iter().cloned().collect(),
    _ => return None,
  };
  Some((ar, ma, rest[2].clone()))
}

pub(crate) fn arma_covariance(proc: &Expr, s: &Expr, t: &Expr) -> Option<Expr> {
  let (ar, ma, sigma2) = extract_arma_params(proc)?;
  // An `ARProcess`/`MAProcess` at integer times is evaluated lag by lag;
  // the symbolic closed forms below are in `ARMAProcess`'s own shapes, and
  // serve every head at symbolic times.
  let integer_times = matches!((s, t), (Expr::Integer(_), Expr::Integer(_)));
  if integer_times
    && !matches!(proc, Expr::FunctionCall { name, .. } if name == "ARMAProcess")
  {
    return arma_covariance_at_lag(&ar, &ma, &sigma2, s, t);
  }
  arma_covariance_closed_form(&ar, &ma, &sigma2, s, t)
    .or_else(|| arma_covariance_at_lag(&ar, &ma, &sigma2, s, t))
}

/// The symbolic autocovariance of an AR(1), MA(1) or ARMA(1, 1) process.
fn arma_covariance_closed_form(
  ar: &[Expr],
  ma: &[Expr],
  sigma2: &Expr,
  s: &Expr,
  t: &Expr,
) -> Option<Expr> {
  match (ar.len(), ma.len()) {
    (1, 0) => Some(cov_ar1(&ar[0], sigma2, s, t)),
    (0, 1) => Some(cov_ma1(&ma[0], sigma2, s, t)),
    (1, 1) => Some(cov_arma11(&ar[0], &ma[0], sigma2, s, t)),
    _ => None,
  }
}

/// The autocovariance γ(|t - s|) of a stationary ARMA(p, q) process with
/// numeric coefficients at integer times. With the MA(∞) weights
/// ψ_0 = 1, ψ_k = b_k + Σ a_i ψ_{k-i}, the lags h = 0…p satisfy
///   γ(h) - Σ_i a_i γ(|h - i|) = v Σ_{j=h}^{q} b_j ψ_{j-h}   (b_0 = 1),
/// a linear system for γ(0…p); later lags follow by the same recurrence.
fn arma_covariance_at_lag(
  ar: &[Expr],
  ma: &[Expr],
  v: &Expr,
  s: &Expr,
  t: &Expr,
) -> Option<Expr> {
  let (Expr::Integer(s), Expr::Integer(t)) = (s, t) else {
    return None;
  };
  let numeric = |e: &Expr| crate::functions::predicate_ast::is_numeric_q(e);
  if !ar.iter().chain(ma).all(numeric) || !numeric(v) {
    return None;
  }
  let lag = (t - s).unsigned_abs() as usize;
  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let (p, q) = (ar.len(), ma.len());
  // b_0 = 1, b_1…b_q.
  let b = |j: usize| -> Expr {
    if j == 0 {
      Expr::Integer(1)
    } else {
      ma.get(j - 1).cloned().unwrap_or(Expr::Integer(0))
    }
  };
  let mut psi: Vec<Expr> = Vec::with_capacity(q + 1);
  for k in 0..=q {
    let mut terms = vec![b(k)];
    for i in 1..=k.min(p) {
      terms.push(times2(ar[i - 1].clone(), psi[k - i].clone()));
    }
    psi.push(eval(plus(terms))?);
  }
  let rhs = |h: usize| -> Option<Expr> {
    if h > q {
      return Some(Expr::Integer(0));
    }
    let terms: Vec<Expr> =
      (h..=q).map(|j| times2(b(j), psi[j - h].clone())).collect();
    eval(times2(v.clone(), plus(terms)))
  };
  // γ(0…p) from the linear system.
  let mut rows = Vec::with_capacity(p + 1);
  let mut rhs_vec = Vec::with_capacity(p + 1);
  for h in 0..=p {
    let mut row = vec![Expr::Integer(0); p + 1];
    row[h] = Expr::Integer(1);
    for i in 1..=p {
      let m = h.abs_diff(i);
      row[m] = eval(minus2(row[m].clone(), ar[i - 1].clone()))?;
    }
    rows.push(Expr::List(row.into()));
    rhs_vec.push(rhs(h)?);
  }
  let solved = eval(call(
    "LinearSolve",
    vec![Expr::List(rows.into()), Expr::List(rhs_vec.into())],
  ))?;
  let Expr::List(ref gamma) = solved else {
    return None;
  };
  let mut gamma: Vec<Expr> = gamma.to_vec();
  if gamma.len() != p + 1 {
    return None;
  }
  while gamma.len() <= lag {
    let h = gamma.len();
    let mut terms = vec![rhs(h)?];
    for i in 1..=p {
      terms.push(times2(ar[i - 1].clone(), gamma[h - i].clone()));
    }
    gamma.push(eval(plus(terms))?);
  }
  Some(gamma[lag].clone())
}

/// Evaluate `e` once so Times/Divide chains collapse into the canonical
/// form Woxi prints. Piecewise leaves unevaluated branches alone when
/// the condition stays symbolic, so we have to do this before nesting.
fn eval_once(e: Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(&e).unwrap_or(e)
}

// ─── AST builder helpers ────────────────────────────────────────────────

fn cf_plus(xs: Vec<Expr>) -> Expr {
  plus(xs)
}
fn cf_times(xs: Vec<Expr>) -> Expr {
  times(xs)
}
fn cf_pow(b: Expr, e: Expr) -> Expr {
  pow(b, e)
}
fn cf_div(n: Expr, d: Expr) -> Expr {
  div2(n, d)
}
fn cf_neg(x: Expr) -> Expr {
  cf_times(vec![Expr::Integer(-1), x])
}
fn cf_abs(x: Expr) -> Expr {
  call1("Abs", x)
}
fn cf_abs_diff(s: &Expr, t: &Expr) -> Expr {
  cf_abs(cf_plus(vec![s.clone(), cf_neg(t.clone())]))
}

// ─── AR(1): (a^|s-t| σ²) / (1 - a²) ─────────────────────────────────────

fn cov_ar1(a: &Expr, sigma2: &Expr, s: &Expr, t: &Expr) -> Expr {
  let numerator =
    cf_times(vec![cf_pow(a.clone(), cf_abs_diff(s, t)), sigma2.clone()]);
  let denominator = cf_plus(vec![
    Expr::Integer(1),
    cf_neg(cf_pow(a.clone(), Expr::Integer(2))),
  ]);
  cf_div(numerator, denominator)
}

// ─── MA(1): Piecewise[{{bσ², |s-t|==1}, {(1+b²)σ², |s-t|==0}}, 0] ──────

fn cov_ma1(b: &Expr, sigma2: &Expr, s: &Expr, t: &Expr) -> Expr {
  let lag = cf_abs_diff(s, t);
  let case1 = Expr::List(
    vec![
      cf_times(vec![b.clone(), sigma2.clone()]),
      Expr::Comparison {
        operands: vec![lag.clone(), Expr::Integer(1)],
        operators: vec![ComparisonOp::Equal],
      },
    ]
    .into(),
  );
  let case0 = Expr::List(
    vec![
      cf_times(vec![
        cf_plus(vec![Expr::Integer(1), cf_pow(b.clone(), Expr::Integer(2))]),
        sigma2.clone(),
      ]),
      Expr::Comparison {
        operands: vec![lag.clone(), Expr::Integer(0)],
        operators: vec![ComparisonOp::Equal],
      },
    ]
    .into(),
  );
  call(
    "Piecewise",
    vec![Expr::List(vec![case1, case0].into()), Expr::Integer(0)],
  )
}

// ─── ARMA(1, 1) ─────────────────────────────────────────────────────────
//
// γ(h>0) = -((a^(h-1) * (a + b + a²b + ab²) * σ²) / ((a-1)(a+1)))
// γ(0)   = -(bσ²/a) - ((a + b + a²b + ab²)σ²) / ((a-1) a (a+1))

fn arma11_top_poly(a: &Expr, b: &Expr) -> Expr {
  // a + b + a^2*b + a*b^2
  cf_plus(vec![
    a.clone(),
    b.clone(),
    cf_times(vec![cf_pow(a.clone(), Expr::Integer(2)), b.clone()]),
    cf_times(vec![a.clone(), cf_pow(b.clone(), Expr::Integer(2))]),
  ])
}

fn cov_arma11(a: &Expr, b: &Expr, sigma2: &Expr, s: &Expr, t: &Expr) -> Expr {
  let lag = cf_abs_diff(s, t);
  let top_poly = arma11_top_poly(a, b);

  // Nonzero-lag branch numerator: a^(-1 + lag) * top_poly * σ²
  let nonzero_num = cf_times(vec![
    cf_pow(a.clone(), cf_plus(vec![Expr::Integer(-1), lag.clone()])),
    top_poly.clone(),
    sigma2.clone(),
  ]);
  // Denominator: (-1 + a) * (1 + a)
  let nonzero_den = cf_times(vec![
    cf_plus(vec![Expr::Integer(-1), a.clone()]),
    cf_plus(vec![Expr::Integer(1), a.clone()]),
  ]);
  let nonzero_value = eval_once(cf_neg(cf_div(nonzero_num, nonzero_den)));

  // Zero-lag (default) value: -(bσ²/a) - (top_poly σ²)/((-1+a) a (1+a))
  let default_term1 = eval_once(cf_neg(cf_div(
    cf_times(vec![b.clone(), sigma2.clone()]),
    a.clone(),
  )));
  let default_denom = cf_times(vec![
    cf_plus(vec![Expr::Integer(-1), a.clone()]),
    a.clone(),
    cf_plus(vec![Expr::Integer(1), a.clone()]),
  ]);
  let default_term2 = eval_once(cf_neg(cf_div(
    cf_times(vec![top_poly, sigma2.clone()]),
    default_denom,
  )));
  let default_value = eval_once(cf_plus(vec![default_term1, default_term2]));

  let case = Expr::List(
    vec![
      nonzero_value,
      Expr::Comparison {
        operands: vec![lag, Expr::Integer(0)],
        operators: vec![ComparisonOp::Greater],
      },
    ]
    .into(),
  );
  call(
    "Piecewise",
    vec![Expr::List(vec![case].into()), default_value],
  )
}

// ─── PowerExpand ──────────────────────────────────────────────────────

// ─── CharacteristicFunction ──────────────────────────────────────────

/// CharacteristicFunction[dist, t] — E[e^(i t X)] for the supported
/// distribution constructors.
///
/// Templates whose evaluated form round-trips to wolframscript's print
/// are built and evaluated; the NormalDistribution[m, s] and
/// UniformDistribution forms are returned as raw structures because the
/// evaluator's canonical ordering would reshuffle them (e.g.
/// E^(-1/2*(s^2*t^2) + I*m*t) instead of E^(I*m*t - (s^2*t^2)/2)).
pub fn characteristic_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("CharacteristicFunction", args);
  if args.len() != 2 {
    return Ok(uneval());
  }
  let t = args[1].clone();

  // Identifier (not Constant): the output formatter's imaginary-unit
  // special cases match Identifier("I")
  let i_unit = || id_expr("I");
  let e_sym = || id_expr("E");
  // E^(I*t) and E^(I*c*t)
  let e_it = |factors: Vec<Expr>| {
    let mut f = vec![i_unit()];
    f.extend(factors);
    f.push(t.clone());
    pow2(e_sym(), times(f))
  };

  let (dist_name, dargs) = match &args[0] {
    Expr::FunctionCall { name, args } => (name.as_str(), args.as_slice()),
    _ => return Ok(uneval()),
  };

  // Raw templates only make sense while everything stays symbolic
  // (parameter lists like UniformDistribution's {a, b} count when all
  // their elements are symbols)
  fn is_symbolic_param(e: &Expr) -> bool {
    match e {
      Expr::Identifier(_) => true,
      Expr::List(items) => {
        items.iter().all(|i| matches!(i, Expr::Identifier(_)))
      }
      _ => false,
    }
  }
  let symbolic =
    matches!(&t, Expr::Identifier(_)) && dargs.iter().all(is_symbolic_param);

  let template: Option<(Expr, bool)> = match (dist_name, dargs) {
    // E^(-1/2*t^2)
    ("NormalDistribution", []) => Some((
      pow2(
        e_sym(),
        times(vec![
          make_rational(-1, 2),
          pow2(t.clone(), Expr::Integer(2)),
        ]),
      ),
      false,
    )),
    // E^(I*m*t - (s^2*t^2)/2)
    ("NormalDistribution", [m, s]) => Some((
      pow2(
        e_sym(),
        plus(vec![
          times(vec![i_unit(), m.clone(), t.clone()]),
          neg1(div2(
            times(vec![
              pow2(s.clone(), Expr::Integer(2)),
              pow2(t.clone(), Expr::Integer(2)),
            ]),
            Expr::Integer(2),
          )),
        ]),
      ),
      true,
    )),
    // a/(a - I*t)
    ("ExponentialDistribution", [a]) => Some((
      div2(
        a.clone(),
        plus(vec![
          a.clone(),
          times(vec![Expr::Integer(-1), i_unit(), t.clone()]),
        ]),
      ),
      false,
    )),
    // E^((-1 + E^(I*t))*m)
    ("PoissonDistribution", [m]) => Some((
      pow2(
        e_sym(),
        times(vec![plus(vec![Expr::Integer(-1), e_it(vec![])]), m.clone()]),
      ),
      false,
    )),
    // 1 - p + E^(I*t)*p
    ("BernoulliDistribution", [p]) => Some((
      plus(vec![
        Expr::Integer(1),
        neg(p.clone()),
        times(vec![e_it(vec![]), p.clone()]),
      ]),
      false,
    )),
    // (1 - p + E^(I*t)*p)^n
    ("BinomialDistribution", [n, p]) => Some((
      pow2(
        plus(vec![
          Expr::Integer(1),
          neg(p.clone()),
          times(vec![e_it(vec![]), p.clone()]),
        ]),
        n.clone(),
      ),
      false,
    )),
    // p/(1 - E^(I*t)*(1 - p))
    ("GeometricDistribution", [p]) => Some((
      div2(
        p.clone(),
        plus(vec![
          Expr::Integer(1),
          times(vec![
            Expr::Integer(-1),
            e_it(vec![]),
            plus(vec![Expr::Integer(1), neg(p.clone())]),
          ]),
        ]),
      ),
      false,
    )),
    // (p/(1 - E^(I*t)*(1 - p)))^n
    ("NegativeBinomialDistribution", [n, p]) => Some((
      pow2(
        div2(
          p.clone(),
          plus(vec![
            Expr::Integer(1),
            times(vec![
              Expr::Integer(-1),
              e_it(vec![]),
              plus(vec![Expr::Integer(1), neg(p.clone())]),
            ]),
          ]),
        ),
        n.clone(),
      ),
      false,
    )),
    // b*E^(I*m*t)*Pi*t*Csch[b*Pi*t]
    ("LogisticDistribution", [m, b]) => Some((
      times(vec![
        b.clone(),
        e_it(vec![m.clone()]),
        id_expr("Pi"),
        t.clone(),
        call1("Csch", times(vec![b.clone(), id_expr("Pi"), t.clone()])),
      ]),
      true,
    )),
    // E^(I*a*t)*Gamma[1 + I*b*t]
    ("GumbelDistribution", [a, b]) => Some((
      times(vec![
        e_it(vec![a.clone()]),
        call1(
          "Gamma",
          plus(vec![
            Expr::Integer(1),
            times(vec![i_unit(), b.clone(), t.clone()]),
          ]),
        ),
      ]),
      true,
    )),
    // (1 - I*b*t)^(-a) — raw: the evaluator's canonical Times order
    // would print b*I*t
    ("GammaDistribution", [a, b]) => Some((
      pow2(
        plus(vec![
          Expr::Integer(1),
          neg1(times(vec![i_unit(), b.clone(), t.clone()])),
        ]),
        neg1(a.clone()),
      ),
      true,
    )),
    // (-I*(-1 + E^(I*t)))/t
    ("UniformDistribution", []) => Some((
      div2(
        times(vec![
          neg1(i_unit()),
          plus(vec![Expr::Integer(-1), e_it(vec![])]),
        ]),
        t.clone(),
      ),
      false,
    )),
    // (-I*(-E^(I*a*t) + E^(I*b*t)))/((-a + b)*t)
    ("UniformDistribution", [Expr::List(bounds)]) if bounds.len() == 2 => {
      let (a, b) = (bounds[0].clone(), bounds[1].clone());
      Some((
        div2(
          times(vec![
            neg1(i_unit()),
            plus(vec![neg1(e_it(vec![a.clone()])), e_it(vec![b.clone()])]),
          ]),
          times(vec![plus(vec![neg1(a), b]), t.clone()]),
        ),
        true,
      ))
    }
    // (-4*(E^(I/2*a*t) - E^(I/2*b*t))^2)/((a - b)^2*t^2) — the symmetric
    // two-argument triangular distribution.
    ("TriangularDistribution", [Expr::List(bounds)]) if bounds.len() == 2 => {
      let (a, b) = (bounds[0].clone(), bounds[1].clone());
      let e_half = |v: &Expr| {
        pow2(
          e_sym(),
          div2(
            times(vec![i_unit(), v.clone(), t.clone()]),
            Expr::Integer(2),
          ),
        )
      };
      let diff = plus(vec![e_half(&a), neg1(e_half(&b))]);
      let num = times(vec![Expr::Integer(-4), pow2(diff, Expr::Integer(2))]);
      let den = times(vec![
        pow2(plus(vec![a.clone(), neg1(b.clone())]), Expr::Integer(2)),
        pow2(t.clone(), Expr::Integer(2)),
      ]);
      // Evaluate so the exponent canonicalizes to I/2*a*t (matching
      // wolframscript) rather than the raw (I*a*t)/2.
      Some((div2(num, den), false))
    }
    // (1 - 2*I*t)^(-k/2)
    ("ChiSquareDistribution", [k]) => Some((
      pow2(
        plus(vec![
          Expr::Integer(1),
          times(vec![Expr::Integer(-2), i_unit(), t.clone()]),
        ]),
        div2(neg1(k.clone()), Expr::Integer(2)),
      ),
      false,
    )),
    // Hypergeometric1F1[a, a + b, I*t]
    ("BetaDistribution", [a, b]) => Some((
      call(
        "Hypergeometric1F1",
        vec![
          a.clone(),
          plus(vec![a.clone(), b.clone()]),
          times(vec![i_unit(), t.clone()]),
        ],
      ),
      false,
    )),
    // E^(I*m*t)/(1 + b^2*t^2)
    ("LaplaceDistribution", [m, b]) => Some((
      div2(
        e_it(vec![m.clone()]),
        plus(vec![
          Expr::Integer(1),
          times(vec![
            pow2(b.clone(), Expr::Integer(2)),
            pow2(t.clone(), Expr::Integer(2)),
          ]),
        ]),
      ),
      true,
    )),
    // Log[1 - E^(I*t)*p]/Log[1 - p]
    ("LogSeriesDistribution", [p]) => Some((
      div2(
        call(
          "Log",
          vec![plus(vec![
            Expr::Integer(1),
            times(vec![Expr::Integer(-1), e_it(vec![]), p.clone()]),
          ])],
        ),
        call("Log", vec![plus(vec![Expr::Integer(1), neg(p.clone())])]),
      ),
      true,
    )),
    // E^(I*a*t - b*t*Sign[t]). Cauchy has no MGF, but its characteristic
    // function is well defined (b t Sign[t] = b |t|).
    ("CauchyDistribution", [a, b]) => Some((
      pow2(
        e_sym(),
        plus(vec![
          times(vec![i_unit(), a.clone(), t.clone()]),
          times(vec![
            Expr::Integer(-1),
            b.clone(),
            t.clone(),
            call1("Sign", t.clone()),
          ]),
        ]),
      ),
      true,
    )),
    // E^(-t*Sign[t]) for the standard Cauchy (a = 0, b = 1).
    ("CauchyDistribution", []) => Some((
      pow2(
        e_sym(),
        times(vec![Expr::Integer(-1), t.clone(), call1("Sign", t.clone())]),
      ),
      true,
    )),
    _ => None,
  };

  match template {
    // Raw templates print in wolframscript's exact form; evaluating
    // them would re-canonicalize. With numeric arguments fall back to
    // evaluation so e.g. CharacteristicFunction[NormalDistribution[], 0]
    // folds to 1.
    Some((expr, raw)) if raw && symbolic => Ok(expr),
    Some((expr, _)) => crate::evaluator::evaluate_expr_to_expr(&expr),
    None => Ok(uneval()),
  }
}

// ─── MomentGeneratingFunction ────────────────────────────────────────

/// MomentGeneratingFunction[dist, t] — E[e^(t X)] for the supported
/// distribution constructors. Structurally the CharacteristicFunction with
/// the imaginary unit dropped (MGF(t) = CF(-I t)), but Wolfram canonicalizes
/// the MGF forms differently, so the templates are built to match its print.
pub fn moment_generating_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("MomentGeneratingFunction", args);
  if args.len() != 2 {
    return Ok(uneval());
  }
  let t = args[1].clone();

  let e_sym = || id_expr("E");
  // E^t and E^(c*t)
  let e_t = |factors: Vec<Expr>| {
    if factors.is_empty() {
      pow2(e_sym(), t.clone())
    } else {
      let mut f = factors;
      f.push(t.clone());
      pow2(e_sym(), times(f))
    }
  };
  // 1 - p, written as Plus[1, Times[-1, p]]
  let one_minus = |p: &Expr| plus(vec![Expr::Integer(1), neg(p.clone())]);

  let (dist_name, dargs) = match &args[0] {
    Expr::FunctionCall { name, args } => (name.as_str(), args.as_slice()),
    _ => return Ok(uneval()),
  };

  fn is_symbolic_param(e: &Expr) -> bool {
    match e {
      Expr::Identifier(_) => true,
      Expr::List(items) => {
        items.iter().all(|i| matches!(i, Expr::Identifier(_)))
      }
      _ => false,
    }
  }
  let symbolic =
    matches!(&t, Expr::Identifier(_)) && dargs.iter().all(is_symbolic_param);

  let template: Option<(Expr, bool)> = match (dist_name, dargs) {
    // E^(t^2/2)
    ("NormalDistribution", []) => Some((
      pow2(
        e_sym(),
        div2(pow2(t.clone(), Expr::Integer(2)), Expr::Integer(2)),
      ),
      false,
    )),
    // E^(m*t + (s^2*t^2)/2)
    ("NormalDistribution", [m, s]) => Some((
      pow2(
        e_sym(),
        plus(vec![
          times(vec![m.clone(), t.clone()]),
          div2(
            times(vec![
              pow2(s.clone(), Expr::Integer(2)),
              pow2(t.clone(), Expr::Integer(2)),
            ]),
            Expr::Integer(2),
          ),
        ]),
      ),
      true,
    )),
    // a/(a - t)
    ("ExponentialDistribution", [a]) => Some((
      div2(a.clone(), plus(vec![a.clone(), neg(t.clone())])),
      false,
    )),
    // E^((-1 + E^t)*m)
    ("PoissonDistribution", [m]) => Some((
      pow2(
        e_sym(),
        times(vec![plus(vec![Expr::Integer(-1), e_t(vec![])]), m.clone()]),
      ),
      true,
    )),
    // 1 - p + E^t*p
    ("BernoulliDistribution", [p]) => Some((
      plus(vec![
        Expr::Integer(1),
        neg(p.clone()),
        times(vec![e_t(vec![]), p.clone()]),
      ]),
      false,
    )),
    // (1 + (-1 + E^t)*p)^n
    ("BinomialDistribution", [n, p]) => Some((
      pow2(
        plus(vec![
          Expr::Integer(1),
          times(vec![plus(vec![Expr::Integer(-1), e_t(vec![])]), p.clone()]),
        ]),
        n.clone(),
      ),
      true,
    )),
    // p/(1 - E^t*(1 - p))
    ("GeometricDistribution", [p]) => Some((
      div2(
        p.clone(),
        plus(vec![
          Expr::Integer(1),
          times(vec![Expr::Integer(-1), e_t(vec![]), one_minus(p)]),
        ]),
      ),
      true,
    )),
    // (p/(1 - E^t*(1 - p)))^n
    ("NegativeBinomialDistribution", [n, p]) => Some((
      pow2(
        div2(
          p.clone(),
          plus(vec![
            Expr::Integer(1),
            times(vec![Expr::Integer(-1), e_t(vec![]), one_minus(p)]),
          ]),
        ),
        n.clone(),
      ),
      true,
    )),
    // E^(m*t)/Sinc[b*Pi*t]
    ("LogisticDistribution", [m, b]) => Some((
      div2(
        e_t(vec![m.clone()]),
        call1("Sinc", times(vec![b.clone(), id_expr("Pi"), t.clone()])),
      ),
      true,
    )),
    // (1 - b*t)^(-a)
    ("GammaDistribution", [a, b]) => Some((
      pow2(
        plus(vec![
          Expr::Integer(1),
          neg1(times(vec![b.clone(), t.clone()])),
        ]),
        neg1(a.clone()),
      ),
      true,
    )),
    // E^(a*t)*Gamma[1 + b*t]
    ("GumbelDistribution", [a, b]) => Some((
      times(vec![
        e_t(vec![a.clone()]),
        call1(
          "Gamma",
          plus(vec![Expr::Integer(1), times(vec![b.clone(), t.clone()])]),
        ),
      ]),
      true,
    )),
    // (-1 + E^t)/t
    ("UniformDistribution", []) => Some((
      div2(plus(vec![Expr::Integer(-1), e_t(vec![])]), t.clone()),
      false,
    )),
    // (-E^(a*t) + E^(b*t))/((-a + b)*t)
    ("UniformDistribution", [Expr::List(bounds)]) if bounds.len() == 2 => {
      let (a, b) = (bounds[0].clone(), bounds[1].clone());
      Some((
        div2(
          plus(vec![neg1(e_t(vec![a.clone()])), e_t(vec![b.clone()])]),
          times(vec![plus(vec![neg1(a), b]), t.clone()]),
        ),
        true,
      ))
    }
    // (4*(E^((a*t)/2) - E^((b*t)/2))^2)/((a - b)^2*t^2) — symmetric triangular.
    ("TriangularDistribution", [Expr::List(bounds)]) if bounds.len() == 2 => {
      let (a, b) = (bounds[0].clone(), bounds[1].clone());
      let e_half = |v: &Expr| {
        pow2(
          e_sym(),
          div2(times(vec![v.clone(), t.clone()]), Expr::Integer(2)),
        )
      };
      let diff = plus(vec![e_half(&a), neg1(e_half(&b))]);
      let num = times(vec![Expr::Integer(4), pow2(diff, Expr::Integer(2))]);
      let den = times(vec![
        pow2(plus(vec![a.clone(), neg1(b.clone())]), Expr::Integer(2)),
        pow2(t.clone(), Expr::Integer(2)),
      ]);
      Some((div2(num, den), true))
    }
    // (1 - 2*t)^(-k/2)
    ("ChiSquareDistribution", [k]) => Some((
      pow2(
        plus(vec![
          Expr::Integer(1),
          times(vec![Expr::Integer(-2), t.clone()]),
        ]),
        div2(neg1(k.clone()), Expr::Integer(2)),
      ),
      false,
    )),
    // Hypergeometric1F1[a, a + b, t]
    ("BetaDistribution", [a, b]) => Some((
      call(
        "Hypergeometric1F1",
        vec![a.clone(), plus(vec![a.clone(), b.clone()]), t.clone()],
      ),
      false,
    )),
    // Student-t and Cauchy have no moment-generating function (the defining
    // integral diverges), so Wolfram returns Indeterminate for every t.
    ("StudentTDistribution", [_]) | ("CauchyDistribution", [_, _]) => {
      Some((id_expr("Indeterminate"), false))
    }
    // E^(m*t)/(1 - b^2*t^2)
    ("LaplaceDistribution", [m, b]) => Some((
      div2(
        e_t(vec![m.clone()]),
        plus(vec![
          Expr::Integer(1),
          neg1(times(vec![
            pow2(b.clone(), Expr::Integer(2)),
            pow2(t.clone(), Expr::Integer(2)),
          ])),
        ]),
      ),
      true,
    )),
    // Log[1 - E^t*p]/Log[1 - p]
    ("LogSeriesDistribution", [p]) => Some((
      div2(
        call(
          "Log",
          vec![plus(vec![
            Expr::Integer(1),
            times(vec![Expr::Integer(-1), e_t(vec![]), p.clone()]),
          ])],
        ),
        call("Log", vec![plus(vec![Expr::Integer(1), neg(p.clone())])]),
      ),
      true,
    )),
    _ => None,
  };

  match template {
    Some((expr, raw)) if raw && symbolic => Ok(expr),
    Some((expr, _)) => crate::evaluator::evaluate_expr_to_expr(&expr),
    None => Ok(uneval()),
  }
}

// ─── CumulantGeneratingFunction ──────────────────────────────────────

/// View `e` as a power, returning (base, exponent) for either the BinaryOp or
/// FunctionCall spelling of Power.
fn as_power_pair(e: &Expr) -> Option<(&Expr, &Expr)> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left, right)),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((&args[0], &args[1]))
    }
    _ => None,
  }
}

fn is_e_base(e: &Expr) -> bool {
  matches!(e, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
}

/// The Log of a single MGF factor, using the structural rules
///   E^X → X,  base^(-a) → -(a Log[base]),  base^exp → exp Log[base],
///   otherwise → Log[f].
fn cgf_term(f: &Expr) -> Expr {
  let log = |e: Expr| call1("Log", e);
  if let Some((base, exp)) = as_power_pair(f) {
    if is_e_base(base) {
      exp.clone()
    } else if let Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } = exp
    {
      neg1(times(vec![(**operand).clone(), log(base.clone())]))
    } else {
      times(vec![exp.clone(), log(base.clone())])
    }
  } else {
    log(f.clone())
  }
}

/// CumulantGeneratingFunction[dist, t] = Log[MomentGeneratingFunction[...]],
/// simplified the way Wolfram prints it. For most distributions this is a
/// structural transform of the MGF:
///   E^X        → X
///   base^(-a)  → -(a Log[base])
///   base^exp   → exp Log[base]
///   otherwise  → Log[mgf]
/// Geometric and the two-parameter Uniform are canonicalized differently by
/// Wolfram, so they get explicit templates.
pub fn cumulant_generating_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("CumulantGeneratingFunction", args);
  if args.len() != 2 {
    return Ok(uneval());
  }
  let t = args[1].clone();

  let e_sym = || id_expr("E");
  let log = |e: Expr| call1("Log", e);

  let (dist_name, dargs) = match &args[0] {
    Expr::FunctionCall { name, args } => (name.as_str(), args.as_slice()),
    _ => return Ok(uneval()),
  };

  fn is_symbolic_param(e: &Expr) -> bool {
    match e {
      Expr::Identifier(_) => true,
      Expr::List(items) => {
        items.iter().all(|i| matches!(i, Expr::Identifier(_)))
      }
      _ => false,
    }
  }
  let symbolic =
    matches!(&t, Expr::Identifier(_)) && dargs.iter().all(is_symbolic_param);

  // Distributions whose CGF is NOT a clean structural transform of the MGF.
  let special: Option<Expr> = match (dist_name, dargs) {
    // -t - Log[1 - (1 - E^(-t))/p]
    ("GeometricDistribution", [p]) => Some(plus(vec![
      neg1(t.clone()),
      neg1(log(plus(vec![
        Expr::Integer(1),
        neg1(div2(
          plus(vec![Expr::Integer(1), neg1(pow2(e_sym(), neg1(t.clone())))]),
          p.clone(),
        )),
      ]))),
    ])),
    // a*t + Log[(-1 + E^((-a + b)*t))/((-a + b)*t)]
    ("LogisticDistribution", [m, b]) => Some(minus2(
      times2(m.clone(), t.clone()),
      log(call1(
        "Sinc",
        times(vec![b.clone(), const_expr("Pi"), t.clone()]),
      )),
    )),
    ("GumbelDistribution", [a, b]) => Some(plus2(
      times2(a.clone(), t.clone()),
      call1(
        "LogGamma",
        plus2(Expr::Integer(1), times2(b.clone(), t.clone())),
      ),
    )),
    ("UniformDistribution", [Expr::List(bounds)]) if bounds.len() == 2 => {
      let (a, b) = (bounds[0].clone(), bounds[1].clone());
      let span = || plus(vec![neg1(a.clone()), b.clone()]);
      let span_t = || times(vec![span(), t.clone()]);
      Some(plus(vec![
        times(vec![a.clone(), t.clone()]),
        log(div2(
          plus(vec![Expr::Integer(-1), pow2(e_sym(), span_t())]),
          span_t(),
        )),
      ]))
    }
    _ => None,
  };
  if let Some(expr) = special {
    return if symbolic {
      Ok(expr)
    } else {
      crate::evaluator::evaluate_expr_to_expr(&expr)
    };
  }

  // General case: derive from the MGF.
  let mgf = moment_generating_function_ast(args)?;
  if matches!(&mgf, Expr::FunctionCall { name, .. }
    if name == "MomentGeneratingFunction")
  {
    return Ok(uneval());
  }
  // A distribution with no MGF (e.g. Cauchy, Student-t) also has no CGF:
  // Log[Indeterminate] is Indeterminate.
  if matches!(&mgf, Expr::Identifier(s) if s == "Indeterminate") {
    return Ok(id_expr("Indeterminate"));
  }
  // Split an E^X / den quotient the way Wolfram does, so the exponential
  // prefactor becomes a linear term: Log[E^(m t)/(1 - b^2 t^2)] ->
  // m t - Log[1 - b^2 t^2]. A quotient without an exponential numerator (e.g.
  // Exponential's a/(a - t)) is left as a single Log.
  let num_is_e_power = matches!(&mgf, Expr::BinaryOp {
    op: BinaryOperator::Divide, left, ..
  } if as_power_pair(left).is_some_and(|(base, _)| is_e_base(base)));
  let cgf = if num_is_e_power
    && let Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } = &mgf
  {
    plus(vec![cgf_term(left), neg1(cgf_term(right))])
  } else {
    cgf_term(&mgf)
  };

  if symbolic {
    Ok(cgf)
  } else {
    crate::evaluator::evaluate_expr_to_expr(&cgf)
  }
}

// ─── Factorial / Central MomentGeneratingFunction ────────────────────

/// FactorialMomentGeneratingFunction[dist, t] — E[t^X], which is the
/// MomentGeneratingFunction evaluated at Log[t].
pub fn factorial_moment_generating_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("FactorialMomentGeneratingFunction", args);
  // (Impossible parameters are not reported here.)
  if args.len() != 2
    || crate::quietly(|| {
      super::distribution_parameters::reject_bad_distribution_params(&args[0])
    })
  {
    return Ok(uneval());
  }
  let log_t = call1("Log", args[1].clone());
  // Symbolic NormalDistribution keeps E^(m Log[t] + (s^2 Log[t]^2)/2)
  // unfolded like wolframscript (evaluation would extract t^m; both
  // engines only do that folding for numeric m).
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "NormalDistribution"
    && dargs.len() == 2
    && matches!(&args[1], Expr::Identifier(_))
    && dargs.iter().all(|d| matches!(d, Expr::Identifier(_)))
  {
    let (m, sd) = (dargs[0].clone(), dargs[1].clone());
    let sq = |e: Expr| pow2(e, Expr::Integer(2));
    return Ok(pow2(
      id_expr("E"),
      plus(vec![
        times(vec![m, log_t.clone()]),
        div2(times(vec![sq(sd), sq(log_t)]), Expr::Integer(2)),
      ]),
    ));
  }
  let mgf = moment_generating_function_ast(&[args[0].clone(), log_t])?;
  if matches!(&mgf, Expr::FunctionCall { name, .. }
    if name == "MomentGeneratingFunction")
  {
    return Ok(uneval());
  }
  crate::evaluator::evaluate_expr_to_expr(&mgf)
}

/// CentralMomentGeneratingFunction[dist, t] — E[e^(t (X - mean))], i.e.
/// E^(-t Mean[dist]) times the MomentGeneratingFunction.
pub fn central_moment_generating_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("CentralMomentGeneratingFunction", args);
  // (Impossible parameters are not reported here.)
  if args.len() != 2
    || crate::quietly(|| {
      super::distribution_parameters::reject_bad_distribution_params(&args[0])
    })
  {
    return Ok(uneval());
  }
  let mgf = moment_generating_function_ast(args)?;
  if matches!(&mgf, Expr::FunctionCall { name, .. }
    if name == "MomentGeneratingFunction")
  {
    return Ok(uneval());
  }
  let mean = crate::evaluator::evaluate_expr_to_expr(&call(
    "Mean",
    vec![args[0].clone()],
  ))?;
  if matches!(&mean, Expr::FunctionCall { name, .. } if name == "Mean") {
    return Ok(uneval());
  }
  let damp_exponent = crate::evaluator::evaluate_expr_to_expr(&times(vec![
    Expr::Integer(-1),
    mean.clone(),
    args[1].clone(),
  ]))?;
  // UniformDistribution keeps wolframscript's numerator order
  // (-E^(a t) + E^(b t)); a re-evaluated product would resort it.
  if let Expr::FunctionCall { name, args: dargs } = &args[0]
    && name == "UniformDistribution"
    && dargs.len() == 1
    && let Expr::List(minmax) = &dargs[0]
    && minmax.len() == 2
  {
    let (a, b) = (minmax[0].clone(), minmax[1].clone());
    let symbolic = matches!(&args[1], Expr::Identifier(_))
      && minmax.iter().all(|d| matches!(d, Expr::Identifier(_)));
    let e_pow = |e: Expr| pow2(id_expr("E"), e);
    let half = call("Rational", vec![Expr::Integer(1), Expr::Integer(2)]);
    let t = args[1].clone();
    let expr = div2(
      plus(vec![
        times(vec![
          Expr::Integer(-1),
          e_pow(times(vec![a.clone(), t.clone()])),
        ]),
        e_pow(times(vec![b.clone(), t.clone()])),
      ]),
      times(vec![
        plus(vec![neg(a.clone()), b.clone()]),
        e_pow(times(vec![half, plus(vec![a, b]), t.clone()])),
        t,
      ]),
    );
    return if symbolic {
      Ok(expr)
    } else {
      crate::evaluator::evaluate_expr_to_expr(&expr)
    };
  }
  // E-power MGFs combine exponents in wolframscript's order: the MGF
  // exponent first, then -mean*t. Returned raw — re-evaluation would
  // merge the terms in a different order.
  let e_exponent = match &mgf {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Identifier(b) if b == "E")
      || matches!(left.as_ref(), Expr::Constant(c) if c == "E") =>
    {
      Some((**right).clone())
    }
    Expr::FunctionCall { name, args: pargs }
      if name == "Power"
        && pargs.len() == 2
        && (matches!(&pargs[0], Expr::Identifier(b) if b == "E")
          || matches!(&pargs[0], Expr::Constant(c) if c == "E")) =>
    {
      Some(pargs[1].clone())
    }
    _ => None,
  };
  if let Some(expo) = e_exponent {
    if matches!(damp_exponent, Expr::Integer(0)) {
      return Ok(mgf);
    }
    let raw = plus(vec![expo, damp_exponent]);
    // Keep wolframscript's exponent order (MGF exponent first, then
    // -mean*t) unless evaluation cancels terms — then use the
    // simplified exponent (e.g. the Normal case collapses to
    // (s^2 t^2)/2).
    let plus_len = |e: &Expr| -> usize {
      match e {
        Expr::FunctionCall { name, args } if name == "Plus" => args.len(),
        Expr::BinaryOp {
          op: BinaryOperator::Plus,
          ..
        } => 2,
        _ => 1,
      }
    };
    let evaluated = crate::evaluator::evaluate_expr_to_expr(&raw)?;
    let exponent = if plus_len(&evaluated) < plus_len(&raw) {
      evaluated
    } else {
      raw
    };
    return Ok(pow2(id_expr("E"), exponent));
  }
  let damp = pow2(id_expr("E"), damp_exponent);
  crate::evaluator::evaluate_expr_to_expr(&times(vec![damp, mgf]))
}

// ─── CorrelationFunction ─────────────────────────────────────────────

/// The values of a scalar time series handed to the estimators
/// (`CorrelationFunction`, `CovarianceFunction`,
/// `PartialCorrelationFunction`): a list of real numbers, a list of
/// `{time, value}` pairs (one path of `Normal[TemporalData[…]]`), or the
/// first path of a `TimeSeries`/`TemporalData` object. `None` for anything
/// else, including an empty series.
pub fn series_values(data: &Expr) -> Option<Vec<Expr>> {
  let is_numeric = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::Real(_))
      || matches!(e, Expr::FunctionCall { name, .. } if name == "Rational")
  };
  let values: Vec<Expr> = match data {
    Expr::List(items) if items.iter().all(is_numeric) => items.to_vec(),
    Expr::List(items) => items
      .iter()
      .map(|item| match item {
        Expr::List(pair) if pair.len() == 2 && is_numeric(&pair[0]) => {
          Some(pair[1].clone())
        }
        _ => None,
      })
      .collect::<Option<Vec<Expr>>>()?,
    Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "TemporalData" | "TimeSeries") =>
    {
      crate::functions::timeseries_ast::temporal_paths(data)?
        .into_iter()
        .next()?
        .into_iter()
        .map(|(_, v)| v)
        .collect()
    }
    _ => return None,
  };
  (!values.is_empty() && values.iter().all(is_numeric)).then_some(values)
}

/// `CorrelationFunction[proc, h]` for an ARMA-family process with numeric
/// coefficients: the autocovariance at lag `h` over the variance. `None`
/// when `proc` is no such process.
fn arma_family_correlation(
  proc: &Expr,
  lag: i128,
) -> Option<Result<Expr, InterpreterError>> {
  extract_arma_params(proc)?;
  let gamma = |h: i128| {
    arma_covariance(proc, &Expr::Integer(0), &Expr::Integer(h))
      .and_then(|g| crate::evaluator::evaluate_expr_to_expr(&g).ok())
      .filter(crate::functions::predicate_ast::is_numeric_q)
  };
  let (g0, gh) = (gamma(0)?, gamma(lag.abs())?);
  Some(crate::evaluator::evaluate_expr_to_expr(&div2(gh, g0)))
}

/// `CorrelationFunction[proc, s, t]` of an ARMA-family process at symbolic
/// times (`CorrelationFunction[proc, h]` is the times `h` and 0): the
/// closed-form autocovariance γ(s, t) over γ(0), for the process shapes
/// `arma_covariance_closed_form` covers.
fn arma_symbolic_correlation(
  proc: &Expr,
  s: &Expr,
  t: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let (ar, ma, sigma2) = extract_arma_params(proc)?;
  let zero = Expr::Integer(0);
  let gh = arma_covariance_closed_form(&ar, &ma, &sigma2, s, t)?;
  let g0 = arma_covariance_closed_form(&ar, &ma, &sigma2, &zero, &zero)?;
  let g0 = crate::evaluator::evaluate_expr_to_expr(&g0).ok()?;
  Some(crate::evaluator::evaluate_expr_to_expr(&div2(gh, g0)))
}

/// PartialCorrelationFunction[data, h] / PartialCorrelationFunction[proc, h]
/// — the partial autocorrelation at lag h ≥ 1: the last coefficient φ(h, h)
/// of the best linear predictor of order h, found from the autocorrelations
/// ρ(1…h) by the Durbin–Levinson recursion
///   φ(k, k) = (ρ(k) − Σ_j φ(k−1, j) ρ(k−j)) / (1 − Σ_j φ(k−1, j) ρ(j)),
///   φ(k, j) = φ(k−1, j) − φ(k, k) φ(k−1, k−j)        (j = 1…k−1).
/// `data` is any series `CorrelationFunction` estimates from, `proc` an
/// ARMA-family process with numeric coefficients.
pub fn partial_correlation_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("PartialCorrelationFunction", args);
  let [series, Expr::Integer(h)] = args else {
    return Ok(uneval());
  };
  let is_process = extract_arma_params(series).is_some();
  if *h == 0 || *h < 0 && is_process {
    return Ok(uneval());
  }
  // The correlation at a lag and its negative agree.
  let h = &h.abs();
  let values = if is_process {
    None
  } else {
    match series_values(series) {
      Some(values) => Some(Expr::List(values.into())),
      None => return Ok(uneval()),
    }
  };
  let mut rho: Vec<Expr> = Vec::with_capacity(*h as usize);
  for k in 1..=*h {
    let r = match &values {
      Some(values) => {
        correlation_function_ast(&[values.clone(), Expr::Integer(k)])?
      }
      None => match arma_family_correlation(series, k) {
        Some(r) => r?,
        None => return Ok(uneval()),
      },
    };
    if matches!(&r, Expr::Identifier(name) if name == "Indeterminate") {
      return Ok(r);
    }
    if !crate::functions::predicate_ast::is_numeric_q(&r) {
      return Ok(uneval());
    }
    rho.push(r);
  }

  // Machine-precision autocorrelations recurse in plain floating point.
  if rho.iter().all(|r| matches!(r, Expr::Real(_)))
    && let Some(r) = rho.iter().map(expr_to_num).collect::<Option<Vec<f64>>>()
  {
    let mut phi: Vec<f64> = Vec::new();
    for k in 0..r.len() {
      let num = r[k] - (0..k).map(|j| phi[j] * r[k - 1 - j]).sum::<f64>();
      let den = 1.0 - (0..k).map(|j| phi[j] * r[j]).sum::<f64>();
      let last = num / den;
      let mut next: Vec<f64> =
        (0..k).map(|j| phi[j] - last * phi[k - 1 - j]).collect();
      next.push(last);
      phi = next;
    }
    return Ok(Expr::Real(*phi.last().unwrap()));
  }

  let eval = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e);
  let mut phi: Vec<Expr> = Vec::new();
  for k in 0..rho.len() {
    let mut num = vec![rho[k].clone()];
    let mut den = vec![Expr::Integer(1)];
    for j in 0..k {
      num.push(neg(times(vec![phi[j].clone(), rho[k - 1 - j].clone()])));
      den.push(neg(times(vec![phi[j].clone(), rho[j].clone()])));
    }
    let den = eval(plus(den))?;
    let is_zero = matches!(&den, Expr::Integer(0))
      || matches!(&den, Expr::Real(v) if *v == 0.0);
    if is_zero {
      return Ok(id_expr("Indeterminate"));
    }
    let last = eval(div2(plus(num), den))?;
    let mut next = Vec::with_capacity(k + 1);
    for j in 0..k {
      next.push(eval(plus(vec![
        phi[j].clone(),
        neg(times(vec![last.clone(), phi[k - 1 - j].clone()])),
      ]))?);
    }
    next.push(last);
    phi = next;
  }
  Ok(phi.pop().unwrap())
}

/// CorrelationFunction[data, k] — the sample autocorrelation at lag k:
/// Sum[(x_i - mean)(x_{i+|k|} - mean)] / Sum[(x_i - mean)^2].
/// Symmetric in the lag sign; |k| must be smaller than the data length
/// (wolframscript emits CorrelationFunction::bdlag otherwise).
pub fn correlation_function_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("CorrelationFunction", args);
  if args.len() != 2 {
    return Ok(uneval());
  }
  let k = match &args[1] {
    Expr::Integer(k) => *k,
    // At a symbolic lag, an ARMA-family process with a closed-form
    // autocovariance correlates as γ(h)/γ(0).
    h if !crate::functions::predicate_ast::is_numeric_q(h) => {
      return match arma_symbolic_correlation(&args[0], h, &Expr::Integer(0)) {
        Some(rho) => rho,
        None => Ok(uneval()),
      };
    }
    _ => return Ok(uneval()),
  };
  // CorrelationFunction[proc, h] of an ARMA-family process: γ(h)/γ(0).
  if let Some(rho) = arma_family_correlation(&args[0], k) {
    return rho;
  }
  let Some(values) = scalar_series(&args[0]) else {
    return Ok(uneval());
  };
  let data = &values;
  let n = data.len() as i128;
  if k.abs() >= n {
    return Ok(uneval());
  }
  let lag = k.unsigned_abs() as usize;

  // Complex and symbolic values: over the sum of the squares of the
  // absolute values of the deviations.
  if data.iter().any(|x| expr_to_num(x).is_none()) {
    let eval = |e: &Expr| crate::evaluator::evaluate_expr_to_expr(e);
    let mean = mean_ast(&[Expr::List(values.clone().into())])?;
    let dev = |x: &Expr| minus2(x.clone(), mean.clone());
    let products = (0..data.len() - lag)
      .map(|i| times2(dev(&data[i]), dev(&data[i + lag])))
      .collect();
    let total = plus(data.clone());
    let squares = data
      .iter()
      .map(|x| {
        let scaled =
          plus2(times2(Expr::Integer(n), x.clone()), neg(total.clone()));
        times2(call1("Expand", scaled), call1("Conjugate", x.clone()))
      })
      .collect();
    let squares = eval(&plus(squares))?;
    if matches!(squares, Expr::Integer(0)) {
      return Ok(id_expr("Indeterminate"));
    }
    return eval(&div2(
      times2(Expr::Integer(n), eval(&plus(products))?),
      squares,
    ));
  }

  // Machine-precision data: the same sums in plain floating point, which
  // keeps a long series (and the many lags of a partial correlation) fast.
  if data.iter().any(|x| matches!(x, Expr::Real(_)))
    && let Some(xs) = data.iter().map(expr_to_num).collect::<Option<Vec<f64>>>()
  {
    let mean = xs.iter().sum::<f64>() / xs.len() as f64;
    let numerator: f64 = (0..xs.len() - lag)
      .map(|i| (xs[i] - mean) * (xs[i + lag] - mean))
      .sum();
    let denominator: f64 = xs.iter().map(|x| (x - mean) * (x - mean)).sum();
    if denominator == 0.0 {
      return Ok(id_expr("Indeterminate"));
    }
    return Ok(Expr::Real(numerator / denominator));
  }

  let mean = mean_ast(&[Expr::List(values.clone().into())])?;
  let dev = |x: &Expr| plus(vec![x.clone(), neg(mean.clone())]);
  let sum = |terms: Vec<Expr>| -> Result<Expr, InterpreterError> {
    crate::evaluator::evaluate_expr_to_expr(&plus(terms))
  };
  let len = data.len();
  let num_terms: Vec<Expr> = (0..len - lag)
    .map(|i| times(vec![dev(&data[i]), dev(&data[i + lag])]))
    .collect();
  let den_terms: Vec<Expr> =
    data.iter().map(|x| times(vec![dev(x), dev(x)])).collect();
  let numerator = sum(num_terms)?;
  let denominator = sum(den_terms)?;

  // Constant data: 0/0 — wolframscript returns a bare Indeterminate
  // without the Power::infy/Infinity::indet messages a literal division
  // would emit
  let is_zero = matches!(&denominator, Expr::Integer(0))
    || matches!(&denominator, Expr::Real(v) if *v == 0.0);
  if is_zero {
    return Ok(id_expr("Indeterminate"));
  }

  crate::evaluator::evaluate_expr_to_expr(&div2(numerator, denominator))
}

/// ZTest[data] / ZTest[data, var] / ZTest[data, var, mu0] /
/// ZTest[data, var, mu0, "property"] - two-sided one-sample z-test.
/// The second argument is the KNOWN VARIANCE (Automatic or omitted
/// estimates the sample variance); the p-value is
/// Erfc[|z|/Sqrt[2]] with z = (mean - mu0)/Sqrt[var/n]. Properties:
/// "PValue" (default) and "TestStatistic".
pub fn ztest_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("ZTest", args);
  if args.is_empty() || args.len() > 4 {
    return Ok(uneval());
  }
  let bad_data = |args: &[Expr]| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ZTest::rctndm1: The argument ",
      &args[0],
      " at position 1 should be a rectangular array of real numbers with length greater than the dimension of the array or two such arrays of equal dimensionality.",
    ));
    Ok(unevaluated("ZTest", args))
  };
  let data: Vec<f64> = match &args[0] {
    Expr::List(items) if items.len() >= 2 => {
      match items
        .iter()
        .map(try_eval_to_f64)
        .collect::<Option<Vec<f64>>>()
      {
        Some(v) => v,
        None => return bad_data(args),
      }
    }
    _ => return bad_data(args),
  };
  let n = data.len() as f64;
  let mean = data.iter().sum::<f64>() / n;
  let variance = match args.get(1) {
    None => None,
    Some(Expr::Identifier(s)) if s == "Automatic" => None,
    Some(e) => match try_eval_to_f64(e) {
      Some(v) if v > 0.0 => Some(v),
      _ => return Ok(uneval()),
    },
  }
  .unwrap_or_else(|| {
    data.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)
  });
  let mu0 = match args.get(2) {
    None => 0.0,
    Some(e) => match try_eval_to_f64(e) {
      Some(v) => v,
      None => return Ok(uneval()),
    },
  };
  let z = (mean - mu0) / (variance / n).sqrt();
  match args.get(3) {
    None => Ok(Expr::Real(erfc_cf(z.abs() / std::f64::consts::SQRT_2))),
    Some(Expr::String(p)) if p == "PValue" => {
      Ok(Expr::Real(erfc_cf(z.abs() / std::f64::consts::SQRT_2)))
    }
    Some(Expr::String(p)) if p == "TestStatistic" => Ok(Expr::Real(z)),
    _ => Ok(uneval()),
  }
}

/// FisherRatioTest[data] / FisherRatioTest[data, sigma0^2] /
/// FisherRatioTest[data, sigma0^2, "property"] - one-sample variance
/// test. The statistic is Total[(x - mean)^2]/sigma0^2 (chi-square
/// with n-1 degrees of freedom under the null) and the p-value is the
/// two-sided 2 Min[F[T], 1 - F[T]]. A non-positive or non-numeric
/// second argument emits FisherRatioTest::sigmnt.
pub fn fisher_ratio_test_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("FisherRatioTest", args);
  if args.is_empty() || args.len() > 3 {
    return Ok(uneval());
  }
  let bad_data = |args: &[Expr]| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FisherRatioTest::vctnln1: The argument ",
      &args[0],
      " at position 1 should be a vector of real numbers with length greater than 1 or a list containing two such vectors.",
    ));
    Ok(unevaluated("FisherRatioTest", args))
  };
  let data: Vec<f64> = match &args[0] {
    Expr::List(items) if items.len() >= 2 => {
      match items
        .iter()
        .map(try_eval_to_f64)
        .collect::<Option<Vec<f64>>>()
      {
        Some(v) => v,
        None => return bad_data(args),
      }
    }
    _ => return bad_data(args),
  };
  let sigma2 = match args.get(1) {
    None => 1.0,
    Some(e) => match try_eval_to_f64(e) {
      Some(v) if v > 0.0 => v,
      _ => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "FisherRatioTest::sigmnt: The argument ",
          &args[1],
          " should be a positive number.",
        ));
        return Ok(uneval());
      }
    },
  };
  let n = data.len() as f64;
  let mean = data.iter().sum::<f64>() / n;
  let t = data.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / sigma2;
  match args.get(2) {
    None => {}
    Some(Expr::String(p)) if p == "PValue" => {}
    Some(Expr::String(p)) if p == "TestStatistic" => {
      return Ok(Expr::Real(t));
    }
    _ => return Ok(uneval()),
  }
  // Two-sided p-value from the chi-square(n-1) CDF
  let upper = gamma_regularized_numeric((n - 1.0) / 2.0, t / 2.0);
  let lower = 1.0 - upper;
  Ok(Expr::Real(2.0 * lower.min(upper)))
}

/// GroupElements[CyclicGroup[n]] - the n rotations, ordered by power of the
/// generator (which coincides with lexicographic image-list order).
fn cyclic_group_elements(n: usize) -> Expr {
  if n <= 1 {
    return Expr::List(vec![make_cycles_multi(Vec::new())].into());
  }
  let mut elements = Vec::with_capacity(n);
  for k in 0..n {
    let image: Vec<i128> = (0..n).map(|i| ((i + k) % n + 1) as i128).collect();
    elements.push(images_to_cycles(&image));
  }
  Expr::List(elements.into())
}

/// GroupElements[SymmetricGroup[n]] - all n! permutations in lexicographic
/// image-list order, matching wolframscript.
fn symmetric_group_elements(n: usize) -> Expr {
  if n <= 1 {
    return Expr::List(vec![make_cycles_multi(Vec::new())].into());
  }
  let mut image: Vec<i128> = (1..=n as i128).collect();
  let mut elements: Vec<Expr> = Vec::new();
  loop {
    elements.push(images_to_cycles(&image));
    if !next_permutation(&mut image) {
      break;
    }
  }
  Expr::List(elements.into())
}

/// Cycle lengths (excluding fixed points) of a `Cycles[{{...}, ...}]` expr.
/// Returns None when the expr is not a well-formed Cycles object.
fn cycles_expr_lengths(e: &Expr) -> Option<Vec<usize>> {
  if let Expr::FunctionCall { name, args } = e
    && name == "Cycles"
    && args.len() == 1
    && let Expr::List(cycles) = &args[0]
  {
    let mut lengths = Vec::with_capacity(cycles.len());
    for c in cycles {
      if let Expr::List(points) = c {
        lengths.push(points.len());
      } else {
        return None;
      }
    }
    Some(lengths)
  } else {
    None
  }
}

/// CycleIndexPolynomial[group, {x1, x2, ...}] - the cycle index polynomial
/// (1/|G|) * Sum over elements of Prod x_l^(number of l-cycles), counting
/// fixed points as 1-cycles. Variables beyond the supplied list are 1
/// (matching wolframscript).
pub fn cycle_index_polynomial_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let uneval = || unevaluated("CycleIndexPolynomial", args);
  if args.len() != 2 {
    return Ok(uneval());
  }
  let call_str = || {
    format_expr(&unevaluated("CycleIndexPolynomial", args), ExprForm::Output)
  };

  // Resolve the group to (element list, degree of the action)
  let resolved: Option<(Expr, usize)> = match &args[0] {
    Expr::FunctionCall { name, args: gargs } if gargs.len() == 1 => {
      match name.as_str() {
        "CyclicGroup" | "SymmetricGroup" | "AlternatingGroup"
        | "DihedralGroup" => {
          // The action's degree is n itself here, 0 included.
          named_group_elements(name, &gargs[0])?.map(|(elements, degree)| {
            let zero = matches!(&gargs[0], Expr::Integer(0));
            (elements, if zero { 0 } else { degree })
          })
        }
        "AbelianGroup" => match abelian_factors(&gargs[0]) {
          Some(factors) => {
            let elements = abelian_group_elements(&factors)?;
            Some((elements, factors.iter().sum()))
          }
          None => None,
        },
        "PermutationGroup" => permutation_group_closure(&gargs[0])
          .map(|(elements, degree)| (Expr::List(elements.into()), degree)),
        _ => None,
      }
    }
    _ => None,
  };
  let Some((elements, degree)) = resolved else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "CycleIndexPolynomial::grp: ",
      &args[0],
      " is not a valid group.",
    ));
    return Ok(uneval());
  };
  let Expr::List(vars) = &args[1] else {
    crate::emit_message(&format!(
      "CycleIndexPolynomial::list: List expected at position 2 in {}.",
      call_str()
    ));
    return Ok(uneval());
  };
  let Expr::List(element_list) = &elements else {
    return Ok(uneval());
  };
  let order = element_list.len() as i128;
  if order == 0 {
    return Ok(uneval());
  }
  // The trivial group moves nothing.
  if order == 1 {
    return Ok(Expr::Integer(1));
  }
  // `DihedralGroup[1]` swaps two points.
  let degree = element_list
    .iter()
    .filter_map(cycles_expr_lengths)
    .map(|lengths| lengths.iter().sum())
    .fold(degree, usize::max);

  // Aggregate cycle types: counts of (multiplicity per cycle length)
  let mut type_counts: std::collections::BTreeMap<Vec<usize>, i128> =
    std::collections::BTreeMap::default();
  for e in element_list {
    let Some(lengths) = cycles_expr_lengths(e) else {
      return Ok(uneval());
    };
    let moved: usize = lengths.iter().sum();
    let mut mult = vec![0usize; degree + 1];
    if degree >= moved {
      mult[1] += degree - moved; // fixed points are 1-cycles
    }
    for l in lengths {
      if l <= degree {
        mult[l] += 1;
      }
    }
    *type_counts.entry(mult).or_insert(0) += 1;
  }

  let var_for =
    |k: usize| -> Expr { vars.get(k - 1).cloned().unwrap_or(Expr::Integer(1)) };
  let terms: Vec<Expr> = type_counts
    .into_iter()
    .map(|(mult, count)| {
      let mut factors: Vec<Expr> = vec![call(
        "Rational",
        vec![Expr::Integer(count), Expr::Integer(order)],
      )];
      for (k, &m) in mult.iter().enumerate().skip(1) {
        if m == 0 {
          continue;
        }
        let base = var_for(k);
        factors.push(if m == 1 {
          base
        } else {
          pow2(base, Expr::Integer(m as i128))
        });
      }
      times(factors)
    })
    .collect();
  crate::evaluator::evaluate_expr_to_expr(&plus(terms))
}

/// Expand PermutationGroup generators into the full group via BFS closure.
/// Returns the elements (as Cycles exprs, ordered lexicographically by
/// image list) and the degree (largest moved point among the generators).
fn permutation_group_closure(gens: &Expr) -> Option<(Vec<Expr>, usize)> {
  const MAX_CLOSURE_DEGREE: i128 = 1_000_000;
  let Expr::List(gen_list) = gens else {
    return None;
  };
  // Degree: largest point appearing in any generator
  let mut degree = 0usize;
  let mut gen_lengths: Vec<Vec<Vec<usize>>> = Vec::new();
  for g in gen_list {
    // Positive points, none repeated: `Cycles[{{0, 4}}]` indexed an image
    // list at -1, and `Cycles[{{1, 2, 1}}]` is no permutation (the closure
    // never finished).
    crate::evaluator::dispatch::valid_cycles(g)?;
    if let Expr::FunctionCall { name, args } = g
      && name == "Cycles"
      && args.len() == 1
      && let Expr::List(cycles) = &args[0]
    {
      let mut parsed = Vec::new();
      for c in cycles {
        if let Expr::List(points) = c {
          let mut cyc = Vec::with_capacity(points.len());
          for p in points {
            // Every image list is `degree` long, so like the element
            // count below, the degree is capped for this brute-force
            // closure (a point of 2^64 used to wrap to 0).
            if let Expr::Integer(v) = p
              && (1..=MAX_CLOSURE_DEGREE).contains(v)
            {
              degree = degree.max(*v as usize);
              cyc.push(*v as usize);
            } else {
              return None;
            }
          }
          parsed.push(cyc);
        } else {
          return None;
        }
      }
      gen_lengths.push(parsed);
    } else {
      return None;
    }
  }
  // Generators as image lists over 1..degree
  let to_image = |cycles: &[Vec<usize>]| -> Vec<usize> {
    let mut image: Vec<usize> = (1..=degree).collect();
    for cyc in cycles {
      for w in 0..cyc.len() {
        image[cyc[w] - 1] = cyc[(w + 1) % cyc.len()];
      }
    }
    image
  };
  let gen_images: Vec<Vec<usize>> =
    gen_lengths.iter().map(|c| to_image(c)).collect();
  let identity: Vec<usize> = (1..=degree).collect();
  let mut seen: std::collections::BTreeSet<Vec<usize>> =
    std::collections::BTreeSet::new();
  seen.insert(identity.clone());
  let mut queue = std::collections::VecDeque::new();
  queue.push_back(identity);
  while let Some(cur) = queue.pop_front() {
    for g in &gen_images {
      // compose: apply cur first, then g
      let next: Vec<usize> = cur.iter().map(|&v| g[v - 1]).collect();
      if seen.insert(next.clone()) {
        if seen.len() > 200_000 {
          return None;
        }
        queue.push_back(next);
      }
    }
  }
  let elements: Vec<Expr> = seen
    .into_iter()
    .map(|image| {
      let image_i128: Vec<i128> = image.iter().map(|&v| v as i128).collect();
      images_to_cycles(&image_i128)
    })
    .collect();
  Some((elements, degree))
}

/// Convert a Cycles expression into a 1-based image list over 1..n.
fn cycles_to_image(e: &Expr, n: usize) -> Option<Vec<usize>> {
  let mut image: Vec<usize> = (1..=n).collect();
  if let Expr::FunctionCall { name, args } = e
    && name == "Cycles"
    && args.len() == 1
    && let Expr::List(cycles) = &args[0]
  {
    for c in cycles {
      let Expr::List(points) = c else {
        return None;
      };
      let pts: Vec<usize> = points
        .iter()
        .map(|p| match p {
          Expr::Integer(v) if *v >= 1 && (*v as usize) <= n => {
            Some(*v as usize)
          }
          _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
      for w in 0..pts.len() {
        image[pts[w] - 1] = pts[(w + 1) % pts.len()];
      }
    }
    Some(image)
  } else {
    None
  }
}

/// The elements of a supported group as (image lists, degree), in the
/// same order GroupElements uses.
fn group_element_images(
  group: &Expr,
) -> Result<Option<(Vec<Vec<usize>>, usize)>, InterpreterError> {
  Ok(
    group_element_images_claimed(group)?
      .and_then(|(images, degree)| images.map(|images| (images, degree))),
  )
}

/// [`group_element_images`] with the element enumeration's memory claimed
/// first; the inner `None` is an element that has no image list.
#[allow(clippy::type_complexity)]
fn group_element_images_claimed(
  group: &Expr,
) -> Result<Option<(Option<Vec<Vec<usize>>>, usize)>, InterpreterError> {
  // Each factor n_i of an AbelianGroup acts as an n_i-cycle on its own
  // block of slots, so the permutation degree is the sum of the factors.
  let abelian =
    |factors: Vec<usize>| -> Result<(Expr, usize), InterpreterError> {
      let elements = abelian_group_elements(&factors)?;
      Ok((elements, factors.iter().sum::<usize>().max(1)))
    };
  if let Expr::FunctionCall { name, args } = group
    && args.len() == 1
    && let Some((elements, degree)) = match name.as_str() {
      "AbelianGroup" => abelian_factors(&args[0]).map(abelian).transpose()?,
      _ => named_group_elements(name, &args[0])?,
    }
  {
    let Expr::List(items) = &elements else {
      return Ok(None);
    };
    let images = items
      .iter()
      .map(|e| cycles_to_image(e, degree))
      .collect::<Option<Vec<_>>>();
    return Ok(Some((images, degree)));
  }
  Ok(group_element_images_other(group).map(|(i, d)| (Some(i), d)))
}

/// The elements of the groups other than the four named families.
fn group_element_images_other(
  group: &Expr,
) -> Option<(Vec<Vec<usize>>, usize)> {
  if let Expr::FunctionCall { name, args } = group
    && args.len() == 1
    && name == "PermutationGroup"
  {
    let (elements, degree) = permutation_group_closure(&args[0])?;
    let images = elements
      .iter()
      .map(|e| cycles_to_image(e, degree))
      .collect::<Option<Vec<_>>>()?;
    return Some((images, degree));
  }
  None
}

/// The elements of CyclicGroup, SymmetricGroup, AlternatingGroup or
/// DihedralGroup[n] and the degree of their action (at least 1), after
/// claiming the memory the enumeration takes: order x degree entries, so
/// CyclicGroup[2^63] or SymmetricGroup[25] fail with General::nomem instead
/// of overflowing a capacity or running for ever. None for another head or
/// an n out of range.
fn named_group_elements(
  name: &str,
  n: &Expr,
) -> Result<Option<(Expr, usize)>, InterpreterError> {
  let min_n = i128::from(name == "DihedralGroup");
  let Expr::Integer(n) = n else {
    return Ok(None);
  };
  if *n < min_n {
    return Ok(None);
  }
  let big = *n as u128;
  let factorial = || (2..=big).try_fold(1u128, u128::checked_mul);
  let order = match name {
    "CyclicGroup" => Some(big),
    "SymmetricGroup" => factorial(),
    "AlternatingGroup" => factorial().map(|f| f.div_ceil(2)),
    "DihedralGroup" => big.checked_mul(2),
    _ => return Ok(None),
  }
  .unwrap_or(u128::MAX);
  crate::evaluator::reserve_memory(
    order
      .saturating_mul(big.max(1))
      .saturating_mul(std::mem::size_of::<Expr>() as u128),
  )?;
  let n = *n as usize;
  let elements = match name {
    "CyclicGroup" => cyclic_group_elements(n),
    "SymmetricGroup" => symmetric_group_elements(n),
    "AlternatingGroup" => alternating_group_elements(n),
    _ => dihedral_group_elements(n),
  };
  Ok(Some((elements, n.max(1))))
}

/// Whether an expression is shaped like a group object (for ::grp messages).
fn looks_like_group(e: &Expr) -> bool {
  matches!(
    e,
    Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "SymmetricGroup"
          | "AlternatingGroup"
          | "CyclicGroup"
          | "DihedralGroup"
          | "AbelianGroup"
          | "PermutationGroup"
      )
  )
}

/// GroupMultiplicationTable[g] — entry (i, j) is the position (in
/// GroupElements order) of the product of elements i and j (left-to-right
/// composition, as in PermutationProduct).
pub fn group_multiplication_table_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GroupMultiplicationTable", args);
  let Some((images, _)) = group_element_images(&args[0])? else {
    if !looks_like_group(&args[0]) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "GroupMultiplicationTable::grp: ",
        &args[0],
        " is not a valid group.",
      ));
    }
    return Ok(unevaluated());
  };
  let index: std::collections::HashMap<&Vec<usize>, usize> = images
    .iter()
    .enumerate()
    .map(|(i, img)| (img, i + 1))
    .collect();
  let mut rows = Vec::with_capacity(images.len());
  for a in &images {
    let mut row = Vec::with_capacity(images.len());
    for b in &images {
      // apply a, then b
      let product: Vec<usize> = a.iter().map(|&v| b[v - 1]).collect();
      match index.get(&product) {
        Some(&i) => row.push(Expr::Integer(i as i128)),
        None => return Ok(unevaluated()),
      }
    }
    rows.push(Expr::List(row.into()));
  }
  Ok(Expr::List(rows.into()))
}

/// GroupStabilizer[g, {p1, ...}] — the pointwise stabilizer subgroup.
/// Supported for the named groups, matching wolframscript's canonical
/// generator choices (SymmetricGroup: transposition + full cycle on the
/// remaining points; AlternatingGroup: consecutive 3-cycles; Cyclic and
/// Dihedral: the at-most-one nontrivial fixing element). The generic
/// PermutationGroup form follows wolframscript's internal Schreier-Sims
/// generator selection and is not replicated.
pub fn group_stabilizer_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("GroupStabilizer", args);
  if !looks_like_group(&args[0]) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "GroupStabilizer::grp: ",
      &args[0],
      " is not a valid group.",
    ));
    return Ok(unevaluated());
  }
  let Expr::List(pt_items) = &args[1] else {
    return Ok(unevaluated());
  };
  // The empty point list stabilizes nothing: the whole group
  if pt_items.is_empty() {
    return Ok(args[0].clone());
  }
  let mut pts: Vec<usize> = Vec::new();
  // Points that no element moves do not matter.
  let mut other = false;
  for p in pt_items {
    match p {
      Expr::Integer(v) if *v >= 1 => pts.push(*v as usize),
      Expr::Integer(_) => {}
      _ => other = true,
    }
  }
  let small = match &args[0] {
    Expr::FunctionCall { name, args: n }
      if matches!(name.as_str(), "CyclicGroup" | "DihedralGroup") =>
    {
      matches!(n.first(), Some(Expr::Integer(n))
        if pts.iter().all(|p| *p as i128 > *n))
    }
    _ => pts.is_empty(),
  };
  if small {
    if !other {
      return Ok(args[0].clone());
    }
    let generators = crate::evaluator::evaluate_function_call_ast(
      "GroupGenerators",
      &args[..1],
    )?;
    return Ok(call1("PermutationGroup", generators));
  }
  let permutation_group =
    |gens: Vec<Expr>| call1("PermutationGroup", Expr::List(gens.into()));
  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && gargs.len() == 1
    && let Expr::Integer(n) = &gargs[0]
    && *n >= 0
  {
    // The points left over, which the generators below are built from.
    crate::evaluator::reserve_memory(
      (*n as u128).saturating_mul(std::mem::size_of::<Expr>() as u128),
    )?;
    let n = *n as usize;
    let remaining: Vec<i128> = (1..=n as i128)
      .filter(|v| !pts.contains(&(*v as usize)))
      .collect();
    match name.as_str() {
      "SymmetricGroup" => {
        let mut gens = Vec::new();
        if remaining.len() >= 2 {
          gens.push(make_cycles(vec![remaining[0], remaining[1]]));
        }
        if remaining.len() >= 3 {
          gens.push(make_cycles(remaining.clone()));
        }
        return Ok(permutation_group(gens));
      }
      "AlternatingGroup" => {
        let mut gens = Vec::new();
        for w in remaining.windows(3) {
          gens.push(make_cycles(w.to_vec()));
        }
        return Ok(permutation_group(gens));
      }
      "CyclicGroup" | "DihedralGroup" => {
        // Enumerate and keep the (at most one) nontrivial element fixing
        // every point
        if let Some((images, _)) = group_element_images(&args[0])? {
          let mut gens = Vec::new();
          for img in &images {
            let fixes = pts.iter().all(|&p| p > img.len() || img[p - 1] == p);
            let identity = img.iter().enumerate().all(|(i, &v)| v == i + 1);
            if fixes && !identity {
              let img_i128: Vec<i128> =
                img.iter().map(|&v| v as i128).collect();
              gens.push(images_to_cycles(&img_i128));
            }
          }
          return Ok(permutation_group(gens));
        }
      }
      _ => {}
    }
  }
  // PermutationGroup: the stabilizer is computed by enumeration when its
  // generator choice is forced (at most one nontrivial element);
  // wolframscript's generator selection for larger stabilizers follows
  // its internal Schreier-Sims chains and is not replicated.
  if let Expr::FunctionCall { name, args: gargs } = &args[0]
    && name == "PermutationGroup"
    && gargs.len() == 1
    && let Some((images, _)) = group_element_images(&args[0])?
  {
    let fixing: Vec<&Vec<usize>> = images
      .iter()
      .filter(|img| pts.iter().all(|&p| p > img.len() || img[p - 1] == p))
      .collect();
    if fixing.len() <= 2 {
      let gens: Vec<Expr> = fixing
        .iter()
        .filter(|img| img.iter().enumerate().any(|(i, &v)| v != i + 1))
        .map(|img| {
          let img_i128: Vec<i128> = img.iter().map(|&v| v as i128).collect();
          images_to_cycles(&img_i128)
        })
        .collect();
      return Ok(permutation_group(gens));
    }
  }
  Ok(unevaluated())
}

/// Symbolic ErlangB: wolframscript returns the closed Gamma form
/// `a^c/(E^a*Gamma[1 + c, a])` guarded by a Piecewise over the parameter
/// domain (`Element[c, Integers] && c > 0` for a symbolic server count,
/// `Element[a, Reals] && a > 0` for symbolic traffic). Numeric-invalid
/// arguments keep the numeric path's ::intp/::posprm behavior; strings and
/// lists echo silently. (ErlangC's symbolic closed form is a two-branch
/// Piecewise with mixed-strictness Inequality conditions and stays
/// unevaluated.)
fn erlang_b_symbolic(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let plausible_symbol = |e: &Expr| {
    !matches!(e, Expr::String(_) | Expr::List(_))
      && try_eval_to_f64(e).is_none()
  };
  let c_num = try_eval_to_f64(&args[0]);
  let a_num = try_eval_to_f64(&args[1]);
  // Both numeric → exact numeric path; non-scalar symbolic shapes echo.
  if c_num.is_some() && a_num.is_some() {
    return None;
  }
  if (c_num.is_none() && !plausible_symbol(&args[0]))
    || (a_num.is_none() && !plausible_symbol(&args[1]))
  {
    return None;
  }
  // A numeric server count must be a positive integer (else ::intp fires
  // in the numeric path even when the traffic is symbolic).
  if let Some(cv) = c_num
    && (cv.fract() != 0.0 || cv < 1.0)
  {
    return None;
  }
  // Numeric traffic must be positive, matching the numeric path's message.
  if let Some(av) = a_num
    && av <= 0.0
  {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!("{name}::posprm: Parameter ")),
      crate::syntax::MessagePiece::Expr(&args[1]),
      crate::syntax::MessagePiece::Text(format!(" at position 2 in {name}[")),
      crate::syntax::MessagePiece::Expr(&args[0]),
      crate::syntax::MessagePiece::Text(", ".to_string()),
      crate::syntax::MessagePiece::Expr(&args[1]),
      crate::syntax::MessagePiece::Text(
        "] is expected to be positive.".to_string(),
      ),
    ]));
    return Some(Ok(unevaluated(name, args)));
  }
  let (c, a) = (args[0].clone(), args[1].clone());
  // a^c * E^(-a) / Gamma[1 + c, a]
  let body = times(vec![
    pow(a.clone(), c.clone()),
    pow(const_expr("E"), neg(a.clone())),
    pow(
      call(
        "Gamma",
        vec![plus(vec![Expr::Integer(1), c.clone()]), a.clone()],
      ),
      Expr::Integer(-1),
    ),
  ]);
  let body = match crate::evaluator::evaluate_expr_to_expr(&body) {
    Ok(b) => b,
    Err(e) => return Some(Err(e)),
  };
  // Domain conditions in wolframscript's order: Element[c, Integers],
  // Element[a, Reals], a > 0, c > 0 (each only for the symbolic slot).
  let integers = || id_expr("Integers");
  let reals = || id_expr("Reals");
  let positive = |e: &Expr| Expr::Comparison {
    operands: vec![e.clone(), Expr::Integer(0)],
    operators: vec![ComparisonOp::Greater],
  };
  let mut conds: Vec<Expr> = Vec::new();
  if c_num.is_none() {
    conds.push(call("Element", vec![c.clone(), integers()]));
  }
  if a_num.is_none() {
    conds.push(call("Element", vec![a.clone(), reals()]));
    conds.push(positive(&a));
  }
  if c_num.is_none() {
    conds.push(positive(&c));
  }
  let cond = if conds.len() == 1 {
    conds.pop().unwrap()
  } else {
    call("And", conds)
  };
  Some(Ok(call(
    "Piecewise",
    vec![
      Expr::List(vec![Expr::List(vec![body, cond].into())].into()),
      id_expr("Indeterminate"),
    ],
  )))
}

/// ErlangB[c, a] / ErlangC[c, a] — the Erlang blocking and waiting
/// probabilities for c servers and offered traffic a, computed exactly over
/// the rationals (machine reals convert via their exact binary fractions
/// and round back). ErlangC clamps to 1 for a >= c and gives 0 for a = 0;
/// ErlangB requires a > 0 (::posprm). A non-positive-integer numeric c
/// emits ::intp. Symbolic ErlangB arguments produce the Piecewise Gamma
/// closed form via `erlang_b_symbolic`; symbolic ErlangC stays unevaluated.
fn erlang_common(
  name: &str,
  args: &[Expr],
  waiting: bool,
) -> Result<Expr, InterpreterError> {
  #[derive(Clone, Copy)]
  struct Q {
    n: i128,
    d: i128,
  }
  fn qg(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
      (a, b) = (b, a % b);
    }
    a.max(1)
  }
  impl Q {
    fn new(mut n: i128, mut d: i128) -> Option<Self> {
      if d == 0 {
        return None;
      }
      if d < 0 {
        n = n.checked_neg()?;
        d = d.checked_neg()?;
      }
      let g = qg(n.abs(), d);
      Some(Self { n: n / g, d: d / g })
    }
    fn add(self, o: Self) -> Option<Self> {
      Self::new(
        self
          .n
          .checked_mul(o.d)?
          .checked_add(o.n.checked_mul(self.d)?)?,
        self.d.checked_mul(o.d)?,
      )
    }
    fn mul(self, o: Self) -> Option<Self> {
      Self::new(self.n.checked_mul(o.n)?, self.d.checked_mul(o.d)?)
    }
    fn div(self, o: Self) -> Option<Self> {
      Self::new(self.n.checked_mul(o.d)?, self.d.checked_mul(o.n)?)
    }
  }

  let unevaluated = || Ok(unevaluated(name, args));
  if args.len() != 2 {
    return unevaluated();
  }
  // Symbolic ErlangB arguments take the closed-Gamma-form path.
  if !waiting && let Some(r) = erlang_b_symbolic(name, args) {
    return r;
  }
  // c: a positive machine integer; other numerics emit ::intp, symbols
  // stay unevaluated.
  let c = match &args[0] {
    Expr::Integer(n) if *n >= 1 && *n <= 1_000 => *n as u32,
    other if try_eval_to_f64(other).is_some() => {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "{name}::intp: Positive integer expected at position 1 in {name}["
        )),
        crate::syntax::MessagePiece::Expr(&args[0]),
        crate::syntax::MessagePiece::Text(", ".to_string()),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text("].".to_string()),
      ]));
      return unevaluated();
    }
    _ => return unevaluated(),
  };
  let positive_expected = || {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "{name}::posprm: Parameter {{}} at position 2 in {{}} is expected to \
         be positive."
      ),
      &[&args[1], &crate::helpers::unevaluated(name, args)],
    ));
  };
  // Exact traffic that is no rational number, or a symbol.
  if !contains_inexact_real(&args[1])
    && crate::functions::math_ast::expr_to_rational(&args[1]).is_none()
  {
    let traffic = &args[1];
    if crate::functions::predicate_ast::is_numeric_q(traffic) {
      return match try_eval_to_f64(traffic) {
        Some(value) if value > 0.0 => {
          erlang_of_exact_traffic(c, traffic, value, waiting)
        }
        _ => {
          positive_expected();
          unevaluated()
        }
      };
    }
    if waiting && matches!(traffic, Expr::Identifier(_)) {
      return Ok(crate::functions::primitive_rules::form(
        "Piecewise[{{0, a$ == 0}, {(1 + ((c$ - a$)*E^a$*Gamma[c$, a$])/a$^c$)^(-1), \
         Element[a$, Reals] && 0 < a$ < c$}, {1, Element[a$, Reals] && c$ <= a$}}, \
         Indeterminate]",
        &[("c$", &Expr::Integer(c as i128)), ("a$", traffic)],
      ));
    }
  }
  // a: exact or machine-real traffic.
  let mut is_real = false;
  let a: Q = match &args[1] {
    Expr::Integer(n) => match Q::new(*n, 1) {
      Some(q) => q,
      None => return unevaluated(),
    },
    Expr::FunctionCall { name: rn, args: ra }
      if rn == "Rational" && ra.len() == 2 =>
    {
      match (&ra[0], &ra[1]) {
        (Expr::Integer(p), Expr::Integer(q)) => match Q::new(*p, *q) {
          Some(q) => q,
          None => return unevaluated(),
        },
        _ => return unevaluated(),
      }
    }
    Expr::Real(v) if v.is_finite() => {
      is_real = true;
      // Exact binary fraction of the double.
      let bits = v.to_bits();
      let sign = if bits >> 63 == 0 { 1i128 } else { -1 };
      let exp = ((bits >> 52) & 0x7ff) as i64;
      let frac = (bits & ((1u64 << 52) - 1)) as i128;
      let (m, e2) = if exp == 0 {
        (frac, -1074i64)
      } else {
        (frac + (1i128 << 52), exp - 1075)
      };
      let q = if *v == 0.0 {
        Q::new(0, 1)
      } else if (0..70).contains(&e2) {
        Q::new(sign * (m << e2), 1)
      } else if e2 < 0 && e2 > -100 {
        Q::new(sign * m, 1i128 << (-e2))
      } else {
        None
      };
      match q {
        Some(q) => q,
        None => return unevaluated(),
      }
    }
    _ => return unevaluated(),
  };

  // Positivity: ErlangB needs a > 0; ErlangC accepts a = 0 (giving 0).
  if a.n < 0 || (!waiting && a.n == 0) {
    positive_expected();
    return unevaluated();
  }

  let finish = |q: Q| -> Expr {
    if is_real {
      Expr::Real(q.n as f64 / q.d as f64)
    } else if q.d == 1 {
      Expr::Integer(q.n)
    } else {
      call("Rational", vec![Expr::Integer(q.n), Expr::Integer(q.d)])
    }
  };
  if waiting {
    // Unstable queue (a >= c): the waiting probability is 1.
    if a.n >= a.d.saturating_mul(c as i128) {
      return Ok(finish(Q { n: 1, d: 1 }));
    }
    if a.n == 0 {
      return Ok(finish(Q { n: 0, d: 1 }));
    }
  }

  // Terms t_k = a^k/k! built incrementally; overflow bails unevaluated.
  let compute = || -> Option<Q> {
    let mut term = Q { n: 1, d: 1 };
    let mut partial = Q { n: 1, d: 1 }; // Σ_{k<c} a^k/k!, built below
    for k in 1..=c {
      term = term.mul(a)?.div(Q::new(k as i128, 1)?)?;
      if k < c {
        partial = partial.add(term)?;
      }
    }
    // term is now a^c/c!.
    if waiting {
      // C = t·c/(c-a) / (Σ_{k<c} + t·c/(c-a))
      let factor = Q::new(c as i128, 1)?
        .div(Q::new(c as i128, 1)?.add(Q { n: -a.n, d: a.d })?)?;
      let top = term.mul(factor)?;
      top.div(partial.add(top)?)
    } else {
      // B = t / (Σ_{k<c} + t)
      term.div(partial.add(term)?)
    }
  };
  match compute() {
    Some(q) => Ok(finish(q)),
    None => unevaluated(),
  }
}

/// The Erlang formulas for `c` servers under a traffic given exactly, such
/// as `Sqrt[2]`.
fn erlang_of_exact_traffic(
  c: u32,
  traffic: &Expr,
  value: f64,
  waiting: bool,
) -> Result<Expr, InterpreterError> {
  if waiting && value >= c as f64 {
    return Ok(Expr::Integer(1));
  }
  // The chances of k < c busy servers and of c, up to a common factor.
  let weight = |k: u32| {
    div2(
      pow2(traffic.clone(), Expr::Integer(k as i128)),
      call1("Factorial", Expr::Integer(k as i128)),
    )
  };
  let below = plus((0..c).map(weight).collect());
  let servers = Expr::Integer(c as i128);
  let top = if waiting {
    div2(
      times2(weight(c), servers.clone()),
      minus2(servers, traffic.clone()),
    )
  } else {
    weight(c)
  };
  let quotient = div2(top.clone(), plus2(below.clone(), top.clone()));
  let reciprocal =
    pow2(plus2(Expr::Integer(1), div2(below, top)), Expr::Integer(-1));
  let mut simplest: Option<(usize, Expr)> = None;
  for form in [reciprocal, quotient] {
    let form =
      crate::evaluator::evaluate_expr_to_expr(&call1("FullSimplify", form))?;
    let size = expr_to_string(&form).len();
    if simplest.as_ref().is_none_or(|(best, _)| size < *best) {
      simplest = Some((size, form));
    }
  }
  Ok(simplest.expect("two forms were tried").1)
}

pub fn erlang_b_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  erlang_common("ErlangB", args, false)
}

pub fn erlang_c_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  erlang_common("ErlangC", args, true)
}

/// CentralFeature[data] — the element minimizing the total distance to all
/// other elements, matching wolframscript: homogeneous numeric scalars
/// (including complex, as 2D points) use Euclidean distance, equal-length
/// numeric vectors use Euclidean distance, strings use EditDistance, and
/// everything else falls back to the discrete equality metric. Ties pick
/// the earliest element. Rule forms ({k...} -> {v...} or {k -> v, ...})
/// return the value belonging to the central key.
pub fn central_feature_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let uneval = || Ok(unevaluated("CentralFeature", args));

  if args.is_empty() {
    crate::emit_message(
      "CentralFeature::argx: CentralFeature called with 0 arguments; 1 argument is expected.",
    );
    return uneval();
  }
  for extra in &args[1..] {
    let is_opt = matches!(
      extra,
      Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
    );
    if !is_opt {
      let call = unevaluated("CentralFeature", args);
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "CentralFeature::nonopt: Options expected (instead of ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(extra),
        crate::syntax::MessagePiece::Text(
          ") beyond position 1 in ".to_string(),
        ),
        crate::syntax::MessagePiece::Expr(&call),
        crate::syntax::MessagePiece::Text(
          ". An option must be a rule or a list of rules.".to_string(),
        ),
      ]));
      return uneval();
    }
  }

  let data = &args[0];
  // Wrapped data forms Woxi does not model (e.g. WeightedData) stay
  // silently unevaluated instead of wrongly emitting `near1`.
  if matches!(data, Expr::FunctionCall { name, .. } if name == "WeightedData") {
    return uneval();
  }
  let near1 = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "CentralFeature::near1: ",
      data,
      " is neither a list of real points nor a valid list of rules.",
    ));
  };

  let (keys, values): (Vec<Expr>, Vec<Expr>) = match data {
    Expr::Rule {
      pattern,
      replacement,
    } => match (pattern.as_ref(), replacement.as_ref()) {
      (Expr::List(k), Expr::List(v)) if k.len() == v.len() && !k.is_empty() => {
        (k.to_vec(), v.to_vec())
      }
      _ => {
        near1();
        return uneval();
      }
    },
    Expr::List(items) if !items.is_empty() => {
      if items.iter().all(|it| matches!(it, Expr::Rule { .. })) {
        items
          .iter()
          .map(|it| {
            let Expr::Rule {
              pattern,
              replacement,
            } = it
            else {
              unreachable!()
            };
            ((**pattern).clone(), (**replacement).clone())
          })
          .unzip()
      } else {
        (items.to_vec(), items.to_vec())
      }
    }
    _ => {
      near1();
      return uneval();
    }
  };

  let idx = central_feature_index(&keys);
  Ok(values[idx].clone())
}

/// Index of the element with the smallest total distance to the others
/// (earliest wins ties), using the automatic metric described above.
fn central_feature_index(keys: &[Expr]) -> usize {
  use crate::functions::list_helpers_ast::expr_to_complex_parts;

  let n = keys.len();
  if n == 1 {
    return 0;
  }

  let numeric_parts = |e: &Expr| -> Option<(f64, f64)> {
    if let Some(p) = expr_to_complex_parts(e) {
      return Some(p);
    }
    let evaluated =
      crate::evaluator::evaluate_expr_to_expr(&call1("N", e.clone())).ok()?;
    expr_to_complex_parts(&evaluated)
  };

  // Distance matrix column sums for whichever metric applies.
  let sums: Vec<f64> = if let Some(points) = keys
    .iter()
    .map(numeric_parts)
    .collect::<Option<Vec<(f64, f64)>>>(
  ) {
    // Numeric scalars (complex values are 2D points).
    (0..n)
      .map(|i| {
        (0..n)
          .map(|j| {
            let dr = points[i].0 - points[j].0;
            let di = points[i].1 - points[j].1;
            (dr * dr + di * di).sqrt()
          })
          .sum()
      })
      .collect()
  } else if let Some(vectors) = keys
    .iter()
    .map(|e| match e {
      Expr::List(items) if !items.is_empty() => items
        .iter()
        .map(|c| {
          numeric_parts(c).and_then(|(re, im)| (im == 0.0).then_some(re))
        })
        .collect::<Option<Vec<f64>>>(),
      _ => None,
    })
    .collect::<Option<Vec<Vec<f64>>>>()
    .filter(|vs| vs.iter().all(|v| v.len() == vs[0].len()))
  {
    // Equal-length real vectors: Euclidean distance.
    (0..n)
      .map(|i| {
        (0..n)
          .map(|j| {
            vectors[i]
              .iter()
              .zip(vectors[j].iter())
              .map(|(a, b)| (a - b) * (a - b))
              .sum::<f64>()
              .sqrt()
          })
          .sum()
      })
      .collect()
  } else if keys.iter().all(|e| matches!(e, Expr::String(_))) {
    // Strings: EditDistance.
    let strings: Vec<&str> = keys
      .iter()
      .map(|e| {
        let Expr::String(s) = e else { unreachable!() };
        s.as_str()
      })
      .collect();
    (0..n)
      .map(|i| {
        (0..n)
          .map(|j| edit_distance_chars(strings[i], strings[j]) as f64)
          .sum()
      })
      .collect()
  } else {
    // Discrete equality metric.
    let reprs: Vec<String> = keys.iter().map(expr_to_string).collect();
    (0..n)
      .map(|i| (0..n).filter(|&j| reprs[i] != reprs[j]).count() as f64)
      .collect()
  };

  let mut best = 0usize;
  for (i, s) in sums.iter().enumerate() {
    if *s < sums[best] {
      best = i;
    }
  }
  best
}

/// Levenshtein distance over Unicode scalar values.
fn edit_distance_chars(a: &str, b: &str) -> usize {
  let a: Vec<char> = a.chars().collect();
  let b: Vec<char> = b.chars().collect();
  let mut prev: Vec<usize> = (0..=b.len()).collect();
  let mut curr = vec![0usize; b.len() + 1];
  for (i, ca) in a.iter().enumerate() {
    curr[0] = i + 1;
    for (j, cb) in b.iter().enumerate() {
      let cost = usize::from(ca != cb);
      curr[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(curr[j] + 1);
    }
    std::mem::swap(&mut prev, &mut curr);
  }
  prev[b.len()]
}

/// Which extreme values `trimmed_statistic_ast` removes and what it does
/// with them.
#[derive(Clone, Copy, PartialEq)]
pub enum Extremes {
  /// Drop them, as `TrimmedMean` and `TrimmedVariance` do.
  Trim,
  /// Replace them with the nearest value that survives, as
  /// `WinsorizedMean` and `WinsorizedVariance` do.
  Winsorize,
}

/// `TrimmedMean`, `TrimmedVariance`, `WinsorizedMean` and
/// `WinsorizedVariance` are one computation: sort the data, take
/// `Floor[f n]` values off each end — dropping them or replacing them
/// with the nearest survivor — and average or take the variance of what
/// is left. The fraction defaults to `0.05`, may be given as a single
/// number below `1/2` or as a pair summing to below `1`, and anything
/// else is reported as `<head>::arg2`. A matrix is reduced column by
/// column. The variance heads need two values to work with and report
/// `<head>::insffnt` when trimming leaves fewer.
pub fn trimmed_statistic_ast(
  head: &str,
  args: &[Expr],
  extremes: Extremes,
  variance: bool,
) -> Result<Expr, InterpreterError> {
  // A SparseArray argument is handled via its dense form.
  if let Some(dense) =
    crate::functions::list_helpers_ast::densify_sparse_array(&args[0])
  {
    let mut dense_args = args.to_vec();
    dense_args[0] = dense;
    return trimmed_statistic_ast(head, &dense_args, extremes, variance);
  }
  let uneval = || Ok(unevaluated(head, args));
  let Expr::List(elems) = &args[0] else {
    // Without data the fraction is still checked.
    let real = |e: &Expr| crate::functions::math_ast::try_eval_to_f64(e);
    let valid = match args.get(1) {
      None => true,
      Some(Expr::List(pair)) if pair.len() == 2 => {
        matches!((real(&pair[0]), real(&pair[1])),
          (Some(a), Some(b)) if a >= 0.0 && b >= 0.0 && a + b < 1.0)
      }
      Some(f) => matches!(real(f), Some(v) if (0.0..0.5).contains(&v)),
    };
    if !valid {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(format!(
          "{head}::arg2: The second argument "
        )),
        crate::syntax::MessagePiece::Expr(&args[1]),
        crate::syntax::MessagePiece::Text(
          " is expected to be a non-negative number less than 0.5 or a list \
           of two non-negative numbers that sum to less than 1."
            .to_string(),
        ),
      ]));
    }
    return uneval();
  };
  if elems.is_empty() {
    return uneval();
  }

  // Resolve the fraction into the number of values taken off each end.
  let count = |fraction: f64, n: usize| (fraction * n as f64).floor() as usize;
  let arg2 = || {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text(format!("{head}::arg2: The second argument ")),
crate::syntax::MessagePiece::Expr(&args[1]),
crate::syntax::MessagePiece::Text(" is expected to be a non-negative number less than 0.5 or a list of two non-negative numbers that sum to less than 1.".to_string()),
]));
  };
  let n = elems.len();
  let (low, high) = match args.get(1) {
    None => (count(0.05, n), count(0.05, n)),
    Some(Expr::List(fractions)) if fractions.len() == 2 => {
      let (Some(first), Some(second)) = (
        try_eval_to_f64(&fractions[0]),
        try_eval_to_f64(&fractions[1]),
      ) else {
        arg2();
        return uneval();
      };
      if first < 0.0 || second < 0.0 || first + second >= 1.0 {
        arg2();
        return uneval();
      }
      (count(first, n), count(second, n))
    }
    Some(spec) => {
      let Some(fraction) = try_eval_to_f64(spec) else {
        arg2();
        return uneval();
      };
      if !(0.0..0.5).contains(&fraction) {
        arg2();
        return uneval();
      }
      (count(fraction, n), count(fraction, n))
    }
  };
  if low + high >= n {
    return uneval();
  }

  // A matrix is reduced one column at a time, so that a column too short
  // to have a variance reports rather than falling back on threading.
  if let Some(columns) = numeric_columns(elems) {
    let mut results = Vec::with_capacity(columns.len());
    for column in columns {
      let column_args = [Expr::List(column.into()), args_fraction(args)];
      let reduced = trimmed_statistic_ast(
        head,
        &column_args[..if args.len() > 1 { 2 } else { 1 }],
        extremes,
        variance,
      )?;
      if matches!(&reduced, Expr::FunctionCall { name, .. } if name == head) {
        return uneval();
      }
      results.push(reduced);
    }
    return Ok(Expr::List(results.into()));
  }

  if head.starts_with("Trimmed")
    && elems.iter().any(|e| try_eval_to_f64(e).is_none())
    && !elems.iter().all(|e| matches!(e, Expr::List(_)))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::arg1: The first argument "),
      &args[0],
      " is expected to be a real numeric vector or matrix.",
    ));
    return uneval();
  }
  let mut sorted: Vec<Expr> = elems.to_vec();
  sorted.sort_by(|a, b| {
    let (a, b) = (
      try_eval_to_f64(a).unwrap_or(0.0),
      try_eval_to_f64(b).unwrap_or(0.0),
    );
    a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
  });
  let sample: Vec<Expr> = match extremes {
    Extremes::Trim => sorted[low..n - high].to_vec(),
    Extremes::Winsorize => {
      let (lowest, highest) =
        (sorted[low].clone(), sorted[n - high - 1].clone());
      let mut winsorized = sorted;
      for value in winsorized.iter_mut().take(low) {
        *value = lowest.clone();
      }
      for value in winsorized.iter_mut().skip(n - high) {
        *value = highest.clone();
      }
      winsorized
    }
  };

  if variance {
    if sample.len() < 2 {
      crate::emit_message(&format!(
        "{head}::insffnt: There is insufficient data to proceed with the \
         computation."
      ));
      return uneval();
    }
    return variance_ast(&[Expr::List(sample.into())]);
  }
  let total = unevaluated("Plus", &sample);
  let mean = div2(total, Expr::Integer(sample.len() as i128));
  crate::evaluator::evaluate_expr_to_expr(&mean)
}

/// The rows of `elems` as columns, if every element is a list and they all
/// have the same non-zero length. `None` for a flat list of values.
fn numeric_columns(elems: &[Expr]) -> Option<Vec<Vec<Expr>>> {
  let mut rows = Vec::with_capacity(elems.len());
  for element in elems {
    let Expr::List(row) = element else {
      return None;
    };
    rows.push(row);
  }
  let width = rows.first()?.len();
  if width == 0 || rows.iter().any(|row| row.len() != width) {
    return None;
  }
  Some(
    (0..width)
      .map(|column| rows.iter().map(|row| row[column].clone()).collect())
      .collect(),
  )
}

/// The fraction argument of a `Trimmed*`/`Winsorized*` call, or a
/// placeholder when the call has none.
fn args_fraction(args: &[Expr]) -> Expr {
  args.get(1).cloned().unwrap_or(Expr::Integer(0))
}

/// A quantile of the named distribution (evaluated through `Quantile`).
fn legacy_quantile(dist: Expr, p: f64) -> Option<f64> {
  let q = crate::evaluator::evaluate_expr_to_expr(&call(
    "Quantile",
    vec![dist, Expr::Real(p)],
  ))
  .ok()?;
  try_eval_to_f64(&q)
}

/// `{lo, hi}` as a machine-number interval.
fn legacy_interval(lo: f64, hi: f64) -> Expr {
  Expr::List(vec![Expr::Real(lo), Expr::Real(hi)].into())
}

/// The `HypothesisTesting`` confidence intervals besides `MeanCI`:
/// `StudentTCI[mean, se, dof]`, `NormalCI[mean, sd]`, `ChiSquareCI[var,
/// dof]`, `FRatioCI[ratio, n1, n2]`, `VarianceCI[data]`,
/// `VarianceRatioCI[data1, data2]` and `MeanDifferenceCI[data1, data2]`
/// (Welch's interval unless `EqualVariances -> True`, normal under
/// `KnownVariance`), each at `ConfidenceLevel` (0.95 by default).
pub fn hypothesis_testing_ci_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated_call = || Ok(unevaluated(name, args));
  let short = name.trim_start_matches("HypothesisTesting`");
  let positional = args
    .iter()
    .take_while(|a| crate::functions::expr_form::rule_parts(a).is_none())
    .count();
  let Some(options) = parse_legacy_options(short, &args[positional..], false)
  else {
    return unevaluated_call();
  };
  let level = options.confidence_level.unwrap_or(0.95);
  let (lo_p, hi_p) = ((1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0);
  let num = |i: usize| args.get(i).and_then(try_eval_to_f64);
  let sample = |i: usize| match args.get(i).and_then(legacy_test_samples) {
    Some((s, false)) if s[0].len() >= 2 => Some(s[0].clone()),
    _ => None,
  };
  let student = |mean: f64, se: f64, dof: f64| {
    let t =
      legacy_quantile(call1("StudentTDistribution", Expr::Real(dof)), hi_p)?;
    Some(legacy_interval(mean - se * t, mean + se * t))
  };
  let normal = |mean: f64, sd: f64| {
    let z = legacy_quantile(
      call(
        "NormalDistribution",
        vec![Expr::Integer(0), Expr::Integer(1)],
      ),
      hi_p,
    )?;
    Some(legacy_interval(mean - sd * z, mean + sd * z))
  };
  let chi_square = |var: f64, dof: f64| {
    let dist = || call1("ChiSquareDistribution", Expr::Real(dof));
    let (q_hi, q_lo) = (
      legacy_quantile(dist(), hi_p)?,
      legacy_quantile(dist(), lo_p)?,
    );
    Some(legacy_interval(dof * var / q_hi, dof * var / q_lo))
  };
  let f_ratio = |ratio: f64, n1: f64, n2: f64| {
    let dist =
      || call("FRatioDistribution", vec![Expr::Real(n1), Expr::Real(n2)]);
    let (q_hi, q_lo) = (
      legacy_quantile(dist(), hi_p)?,
      legacy_quantile(dist(), lo_p)?,
    );
    Some(legacy_interval(ratio / q_hi, ratio / q_lo))
  };
  let result = match (short, positional) {
    ("StudentTCI", 3) => student(
      num(0).unwrap_or(f64::NAN),
      num(1).unwrap_or(f64::NAN),
      num(2).unwrap_or(f64::NAN),
    ),
    ("NormalCI", 2) => {
      normal(num(0).unwrap_or(f64::NAN), num(1).unwrap_or(f64::NAN))
    }
    ("ChiSquareCI", 2) => {
      chi_square(num(0).unwrap_or(f64::NAN), num(1).unwrap_or(f64::NAN))
    }
    ("FRatioCI", 3) => f_ratio(
      num(0).unwrap_or(f64::NAN),
      num(1).unwrap_or(f64::NAN),
      num(2).unwrap_or(f64::NAN),
    ),
    ("VarianceCI", 1) => sample(0)
      .and_then(|s| chi_square(sample_variance(&s), s.len() as f64 - 1.0)),
    ("VarianceRatioCI", 2) => match (sample(0), sample(1)) {
      (Some(a), Some(b)) => f_ratio(
        sample_variance(&a) / sample_variance(&b),
        a.len() as f64 - 1.0,
        b.len() as f64 - 1.0,
      ),
      _ => None,
    },
    ("MeanDifferenceCI", 2) => match (sample(0), sample(1)) {
      (Some(a), Some(b)) => {
        let (n1, n2) = (a.len() as f64, b.len() as f64);
        let diff = sample_mean(&a) - sample_mean(&b);
        match &options.known_variance {
          Some(known) => {
            let (v1, v2) = match known.as_slice() {
              [v] => (*v, *v),
              [v1, v2] => (*v1, *v2),
              _ => return unevaluated_call(),
            };
            normal(diff, (v1 / n1 + v2 / n2).sqrt())
          }
          None if options.equal_variances => {
            let pooled = ((n1 - 1.0) * sample_variance(&a)
              + (n2 - 1.0) * sample_variance(&b))
              / (n1 + n2 - 2.0);
            student(
              diff,
              (pooled * (1.0 / n1 + 1.0 / n2)).sqrt(),
              n1 + n2 - 2.0,
            )
          }
          None => {
            let (_, dof) = two_sample_t_test(&a, &b, 0.0);
            let se =
              (sample_variance(&a) / n1 + sample_variance(&b) / n2).sqrt();
            student(diff, se, dof)
          }
        }
      }
      _ => None,
    },
    _ => None,
  };
  match result {
    Some(interval) => Ok(interval),
    None => unevaluated_call(),
  }
}

/// The `HypothesisTesting`` p-value functions `NormalPValue[x]`,
/// `StudentTPValue[x, dof]`, `ChiSquarePValue[x, dof]` and
/// `FRatioPValue[x, n1, n2]`: the smaller tail probability at `x`, as
/// `OneSidedPValue -> p`, or twice it as `TwoSidedPValue -> 2 p` under
/// `TwoSided -> True`.
pub fn hypothesis_testing_p_value_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated_call = || Ok(unevaluated(name, args));
  let short = name.trim_start_matches("HypothesisTesting`");
  let positional = args
    .iter()
    .take_while(|a| crate::functions::expr_form::rule_parts(a).is_none())
    .count();
  let Some(options) = parse_legacy_options(short, &args[positional..], false)
  else {
    return unevaluated_call();
  };
  let nums: Option<Vec<f64>> =
    args[..positional].iter().map(try_eval_to_f64).collect();
  let Some(nums) = nums else {
    return unevaluated_call();
  };
  let dist = match (short, nums.as_slice()) {
    ("NormalPValue", [_]) => call(
      "NormalDistribution",
      vec![Expr::Integer(0), Expr::Integer(1)],
    ),
    ("StudentTPValue", [_, dof]) => {
      call1("StudentTDistribution", Expr::Real(*dof))
    }
    ("ChiSquarePValue", [_, dof]) => {
      call1("ChiSquareDistribution", Expr::Real(*dof))
    }
    ("FRatioPValue", [_, n1, n2]) => {
      call("FRatioDistribution", vec![Expr::Real(*n1), Expr::Real(*n2)])
    }
    _ => return unevaluated_call(),
  };
  let cdf = crate::evaluator::evaluate_expr_to_expr(&call(
    "CDF",
    vec![dist, Expr::Real(nums[0])],
  ))?;
  let Some(cdf) = try_eval_to_f64(&cdf) else {
    return unevaluated_call();
  };
  let p = cdf.min(1.0 - cdf);
  Ok(legacy_rule(
    legacy_p_value_name(options.two_sided),
    legacy_p_value_expr(Some(p), options.two_sided),
  ))
}
