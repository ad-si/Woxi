use super::*;

/// Report a `With`/`Module`/`Block` whose local variable specification is not
/// a List (`With[y, 3]`), and hand back the unevaluated call like Wolfram.
fn non_list_local_spec(head: &str, args: &[Expr], spec: &Expr) -> Expr {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{head}::lvlist: Local variable specification "),
    spec,
    " is not a List.",
  ));
  unevaluated_with_spec(head, args, spec)
}

/// The unevaluated echo of a malformed scoping call.
///
/// `Evaluate[…]` in the specification argument has already been resolved by
/// [`resolve_var_spec`], and Wolfram echoes the call with that *resolved*
/// specification in place: `With[Evaluate[{pivot -> 9}], pivot + 1]` comes
/// back as `With[{pivot -> 9}, pivot + 1]`, not with the `Evaluate` still
/// wrapped around it.
fn unevaluated_with_spec(head: &str, args: &[Expr], spec: &Expr) -> Expr {
  let mut echo = args.to_vec();
  if let Some(first) = echo.first_mut() {
    *first = spec.clone();
  }
  unevaluated(head, &echo)
}

/// `Evaluate[…]` escapes any surrounding `Hold` attribute, including the
/// local-variable-specification argument of `Module`/`Block`/`With` (which
/// is otherwise held unevaluated like the body). `Block[Evaluate[{f, g}],
/// body]` is a common Wolfram Demonstrations idiom: it substitutes the
/// *current values* of already-bound control variables — e.g. `f` holding
/// `Sin` — before localizing those values' own symbols, which is what lets
/// the body's `HoldForm` show an application like `Sin[…]` without
/// simplifying it. Without unwrapping `Evaluate` here, that spec is passed
/// through literally and rejected as "not a List".
fn resolve_var_spec(vars_expr: &Expr) -> Result<Expr, InterpreterError> {
  let resolved =
    match crate::evaluator::core_eval::evaluate_wrapper_args(vars_expr) {
      Some([vars]) => evaluate_expr_to_expr(vars)?,
      _ => vars_expr.clone(),
    };
  // The FullForm spelling `List[x, y = 1]` is the same list as `{x, y = 1}`
  // but arrives (held) as an ordinary call.
  Ok(match &resolved {
    Expr::FunctionCall { name, args } if name == "List" => {
      Expr::List(args.clone())
    }
    _ => resolved,
  })
}

/// One local of a scoping construct: the symbol it binds, its initializer
/// (`None` for a bare `x`, which only `Module` and `Block` allow) and
/// whether that initializer was delayed (`x := v`, which stays unevaluated).
struct LocalVar {
  name: String,
  init: Option<Expr>,
  delayed: bool,
}

/// A malformed entry in a local variable specification, in the vocabulary of
/// Wolfram's messages.
enum LocalSpecError {
  /// `Module[{5}, …]` — neither a symbol nor an assignment to one.
  NotSymbol(Expr),
  /// `With[{x}, …]` — `With` gives every variable a value.
  NeedsValue(Expr),
  /// `Module[{x[1] = 3}, …]` — an assignment, but not to a symbol.
  /// Boxed so this variant does not blow up the size of every `Result`.
  BadAssignment { item: Box<Expr>, target: Box<Expr> },
  /// `Module[{x, x}, …]` — the same name twice.
  Duplicate(String),
}

impl LocalSpecError {
  /// Emit the message under `head` (`Module`, `Block` or `With`), quoting the
  /// whole specification the way Wolfram does.
  fn emit(&self, head: &str, spec: &Expr) {
    use crate::syntax::format_message_slots as slots;
    let message = match self {
      Self::NotSymbol(item) => slots(
        &format!(
          "{head}::lvsym: Local variable specification {{}} contains {{}}, which is not \
         a symbol or an assignment to a symbol."
        ),
        &[spec, item],
      ),
      Self::NeedsValue(item) => slots(
        &format!(
          "{head}::lvws: Variable {{}} in local variable specification {{}} requires a \
         value."
        ),
        &[item, spec],
      ),
      Self::BadAssignment { item, target } => slots(
        &format!(
          "{head}::lvset: Local variable specification {{}} contains {{}}, which is an \
         assignment to {{}}; only assignments to symbols are allowed."
        ),
        &[spec, item, target],
      ),
      Self::Duplicate(name) => slots(
        &format!(
          "{head}::dup: Duplicate local variable {{}} found in local variable \
         specification {{}}."
        ),
        &[&crate::helpers::id_expr(name), spec],
      ),
    };
    crate::emit_message(&message);
  }
}

/// Split `x = v` / `x := v` into target and value, whichever way the parser
/// spelled the assignment.
///
/// A *rule* is not an assignment: `With[{x -> 9}, …]` is as malformed as
/// `With[{x}, …]` (Wolfram reports `With::lvws`, `Module::lvsym`), so
/// `x -> v` is deliberately not accepted here. Substituting through it
/// anyway silently made a rule-valued variable act like a binding — the
/// shape `With[Evaluate[{binding}], …]` produces when `binding` happens
/// to hold a rule instead of the intended assignment.
fn as_local_assignment(item: &Expr) -> Option<(&Expr, &Expr, bool)> {
  match item {
    Expr::FunctionCall { name, args }
      if (name == "Set" || name == "SetDelayed") && args.len() == 2 =>
    {
      Some((&args[0], &args[1], name == "SetDelayed"))
    }
    _ => None,
  }
}

/// Validate a local variable specification the way Wolfram does — left to
/// right, reporting only the first offending entry. Every entry must be a
/// symbol or an assignment to a symbol, no name may repeat, and when
/// `needs_value` is set (`With`) a bare symbol is rejected too.
fn parse_local_vars(
  items: &[Expr],
  needs_value: bool,
) -> Result<Vec<LocalVar>, LocalSpecError> {
  let mut vars: Vec<LocalVar> = Vec::new();
  for item in items {
    // `Expr::Raw` is unparsed fallback text ("x = 5") that substitution can
    // leave behind; re-parse it rather than rejecting it.
    let item = &match item {
      Expr::Raw(s) => string_to_expr(s.trim()).unwrap_or_else(|_| item.clone()),
      other => other.clone(),
    };
    let var = if let Some((target, value, delayed)) = as_local_assignment(item)
    {
      // Built-in constants (`E`, `Pi`) are symbols and may be localized.
      let (Expr::Identifier(name) | Expr::Constant(name)) = target else {
        return Err(LocalSpecError::BadAssignment {
          item: Box::new(item.clone()),
          target: Box::new(target.clone()),
        });
      };
      LocalVar {
        name: name.clone(),
        init: Some(value.clone()),
        delayed,
      }
    } else if let Expr::Identifier(name) | Expr::Constant(name) = item {
      if needs_value {
        return Err(LocalSpecError::NeedsValue(item.clone()));
      }
      LocalVar {
        name: name.clone(),
        init: None,
        delayed: false,
      }
    } else if needs_value {
      // `With` reports every non-assignment as a missing value, even a
      // number: `With[{3, x}, …]` says "Variable 3 … requires a value".
      return Err(LocalSpecError::NeedsValue(item.clone()));
    } else {
      return Err(LocalSpecError::NotSymbol(item.clone()));
    };
    if vars.iter().any(|v| v.name == var.name) {
      return Err(LocalSpecError::Duplicate(var.name));
    }
    vars.push(var);
  }
  Ok(vars)
}

/// AST-based Module implementation to avoid interpret() recursion
pub fn module_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    // Wolfram's own wording for each count; the call stays unevaluated.
    let message = match args.len() {
      0 => "Module::argm: Module called with 0 arguments; 2 or more arguments are expected.".to_string(),
      1 => "Module::argmu: Module called with 1 argument; 2 or more arguments are expected.".to_string(),
      n => format!(
        "Module::argrx: Module called with {n} arguments; 2 arguments are expected."
      ),
    };
    crate::emit_message(&message);
    return Ok(crate::helpers::unevaluated("Module", args));
  }

  let vars_expr = &args[0];
  let body_expr = &args[1];
  let resolved_vars = resolve_var_spec(vars_expr)?;

  // Parse variable declarations from the first argument (should be a List)
  let local_vars = match &resolved_vars {
    Expr::List(items) => match parse_local_vars(items, false) {
      Ok(vars) => vars,
      Err(err) => {
        err.emit("Module", &resolved_vars);
        return Ok(unevaluated_with_spec("Module", args, &resolved_vars));
      }
    },
    _ => return Ok(non_list_local_spec("Module", args, &resolved_vars)),
  };

  // Module scopes lexically: each local is renamed to a fresh var$n
  // symbol throughout the body, so a global function called from the
  // body sees the untouched global symbol (Block, by contrast, rebinds
  // dynamically). Initializers evaluate first, in the enclosing scope
  // and before any renaming — Module[{a = 1, b = a}, ...] takes the
  // OUTER a for b.
  let mut init_values: Vec<(Option<Expr>, Vec<String>)> = Vec::new();
  for var in &local_vars {
    let shown = crate::shown_message_count();
    let init = match (&var.init, var.delayed) {
      // `Module[{x := f[]}, …]` keeps the right-hand side unevaluated, the
      // way SetDelayed does; it is evaluated when the body reads `x`.
      (Some(expr), false) => Some(evaluate_expr_to_expr(expr)?),
      (Some(expr), true) => Some(expr.clone()),
      (None, _) => None,
    };
    init_values.push((init, crate::messages_shown_since(shown)));
  }
  let local_names: Vec<String> =
    local_vars.iter().map(|v| v.name.clone()).collect();
  let (mut body_owned, shadowed) =
    shield_nested_scopes(body_expr, &local_names);
  for (var, (init, messages)) in local_vars.iter().zip(init_values) {
    let var_name = &var.name;
    let fresh = crate::functions::scoping::unique_symbol(var_name);
    body_owned = crate::syntax::rename_symbol(&body_owned, var_name, &fresh);
    if let Some(value) = init {
      // The fresh symbol is globally unique, so the binding needs no
      // cleanup — and definitions or closures escaping the Module keep
      // working, like Wolfram's Temporary module variables.
      let value = crate::evaluator::assignment::own_value_expr(&value);
      ENV.with(|e| {
        e.borrow_mut_own_value(&fresh)
          .insert(fresh.clone(), StoredValue::ExprVal(value))
      });
      crate::evaluator::assignment::note_own_value_messages(&fresh, messages);
    }
  }
  let body_owned = restore_shadowed_names(body_owned, &shadowed);
  let body_expr = &body_owned;

  // Evaluate body. (A `Return[val]` stands: the definition around takes its
  // value, and so does the top level.)
  let result = evaluate_expr_to_expr(body_expr);

  // Handle Condition in body: evaluate test while locals are still in scope

  match &result {
    Ok(Expr::FunctionCall { name, args })
      if name == "Condition" && args.len() == 2 =>
    {
      match evaluate_expr_to_expr(&args[1]) {
        Ok(Expr::Identifier(ref s)) if s == "True" => {
          evaluate_expr_to_expr(&args[0])
        }
        Ok(test_val) => Ok(call("Condition", vec![args[0].clone(), test_val])),
        Err(e) => Err(e),
      }
    }
    _ => result,
  }
}

/// AST-based Block implementation - dynamic scoping (like Module but without unique symbols).
/// Block[{x = 1, y}, body] - variables are localized but use their original names.
pub fn block_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(result) =
    crate::evaluator::dispatch::arg_count::check_arg_count("Block", args)
  {
    return result;
  }

  let vars_expr = &args[0];
  let body_expr = &args[1];
  let resolved_vars = resolve_var_spec(vars_expr)?;

  // Parse variable declarations (same as Module)
  let local_vars = match &resolved_vars {
    Expr::List(items) => match parse_local_vars(items, false) {
      Ok(vars) => vars,
      Err(err) => {
        err.emit("Block", &resolved_vars);
        return Ok(unevaluated_with_spec("Block", args, &resolved_vars));
      }
    },
    _ => return Ok(non_list_local_spec("Block", args, &resolved_vars)),
  };

  // Take every value each local stands for and set up the new ones.
  //
  // Block localizes the whole symbol, not just its own value: inside
  // `Block[{f}, …]` an `f[x_] := …` defined outside is gone, `Attributes[f]`
  // is `{}`, and `f::msg` is unset — which is what lets a package temporarily
  // neutralize a function (`Block[{Simp}, SetAttributes[Simp, HoldAll]; …]`
  // in Rubi) instead of running it.
  let mut prev: Vec<crate::evaluator::symbol_values::SymbolValues> = Vec::new();
  let shown = crate::shown_message_count();
  let mut initial_values: Vec<Expr> = Vec::new();

  for var in &local_vars {
    let var_name = &var.name;
    // Evaluate the initializer with the *previous* binding still active (so
    // `Block[{x = n+2, n}, ...]` sees the outer `n`). A delayed `x := v`
    // keeps its right-hand side unevaluated.
    let init = match &var.init {
      Some(expr) if var.delayed => Some(expr.clone()),
      Some(expr) => Some(evaluate_expr_to_expr(expr)?),
      None => None,
    };
    prev.push(crate::evaluator::symbol_values::take_symbol_values(
      var_name,
    ));
    if let Some(evaluated) = init {
      let evaluated = crate::evaluator::assignment::own_value_expr(&evaluated);
      if crate::shown_message_count() > shown {
        initial_values.push(evaluated.clone());
      }
      ENV.with(|e| {
        e.borrow_mut_own_value(var_name)
          .insert(var_name.clone(), StoredValue::ExprVal(evaluated))
      });
    }
  }

  // Evaluate body. (Like Module, Block leaves a `Return[val]` standing.)
  let _settled = crate::SettledMessages::since(shown, &initial_values);
  let result = evaluate_expr_to_expr(body_expr);

  // Handle Condition in body: evaluate test while locals are still in scope
  let result = match &result {
    Ok(Expr::FunctionCall { name, args })
      if name == "Condition" && args.len() == 2 =>
    {
      match evaluate_expr_to_expr(&args[1]) {
        Ok(Expr::Identifier(ref s)) if s == "True" => {
          evaluate_expr_to_expr(&args[0])
        }
        Ok(test_val) => Ok(call("Condition", vec![args[0].clone(), test_val])),
        Err(e) => Err(e),
      }
    }
    _ => result,
  };

  // Restore previous definitions (even if body returned an error), innermost
  // local first so nested Blocks on the same symbol unwind in order.
  for saved in prev.into_iter().rev() {
    crate::evaluator::symbol_values::restore_symbol_values(saved);
  }

  // The value a Block returns is evaluated once more, now that the localized
  // symbols mean what they did outside: `n = 10; Block[{n}, n]` is 10, even
  // though the body — where `n` has no value — evaluated to the bare symbol.
  // Only a result that still names a local can change, and a `Return[…]`
  // wrapper must survive as the literal value it stands for. Whether it
  // names one is what `FreeQ` counts, asked for all the locals in one walk:
  // a Block with many locals returning a large graphic would otherwise
  // search (and rebuild) that graphic once per local.
  let local_names: Vec<&str> =
    local_vars.iter().map(|v| v.name.as_str()).collect();
  match &result {
    Ok(value)
      if !matches!(value, Expr::FunctionCall { name, .. } if name == "Return")
        && crate::functions::predicate_ast::mentions_any_symbol(
          value,
          &local_names,
        ) =>
    {
      evaluate_expr_to_expr(value)
    }
    _ => result,
  }
}

/// `BlockRandom[expr]` — evaluate `expr` with the global random generator
/// state localized, so a `SeedRandom[…]` call inside `expr` does not affect
/// the random sequence seen after `BlockRandom` returns.
///
/// `BlockRandom[expr, RandomSeeding -> spec]` additionally seeds the localized
/// generator before evaluating the body: `Inherited` (the default) keeps the
/// ambient state, `Automatic` reseeds non-reproducibly, and an integer or
/// string is handed to `SeedRandom`, making the block reproducible.
pub fn block_random_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    crate::emit_message(
      "BlockRandom::argx: BlockRandom called with 0 arguments; 1 argument \
       is expected.",
    );
    return Ok(crate::helpers::unevaluated("BlockRandom", args));
  }

  // Everything past the body must be an option rule (or a list of rules).
  fn rule_parts(opt: &Expr) -> Option<(&Expr, &Expr)> {
    match opt {
      Expr::Rule {
        pattern,
        replacement,
      } => Some((pattern.as_ref(), replacement.as_ref())),
      Expr::FunctionCall { name, args }
        if name == "Rule" && args.len() == 2 =>
      {
        Some((&args[0], &args[1]))
      }
      _ => None,
    }
  }
  // The last argument that is neither a rule nor a list of rules is named
  // whole (`{x, 0, 1}`, not its `x`).
  fn is_option(e: &Expr) -> bool {
    rule_parts(e).is_some()
      || matches!(e, Expr::List(items) if items.iter().all(is_option))
  }
  let mut options: Vec<(String, &Expr)> = Vec::new();
  for arg in args[1..]
    .iter()
    .rev()
    .find(|a| !is_option(a))
    .into_iter()
    .chain(&args[1..])
  {
    let flat: Vec<&Expr> = match arg {
      Expr::List(items) if is_option(arg) => items.iter().collect(),
      other => vec![other],
    };
    for opt in flat {
      if let Some((Expr::Identifier(name), value)) = rule_parts(opt) {
        options.push((name.clone(), value));
      } else {
        crate::emit_message(&crate::syntax::format_message_pieces(&[
          crate::syntax::MessagePiece::Text(
            "BlockRandom::nonopt: Options expected (instead of ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(opt),
          crate::syntax::MessagePiece::Text(
            ") beyond position 1 in ".to_string(),
          ),
          crate::syntax::MessagePiece::Expr(&unevaluated("BlockRandom", args)),
          crate::syntax::MessagePiece::Text(
            ". An option must be a rule or a list of rules.".to_string(),
          ),
        ]));
        return Ok(unevaluated("BlockRandom", args));
      }
    }
  }
  if let Some((name, _)) = options.iter().find(|(n, _)| n != "RandomSeeding") {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("BlockRandom::optx: Unknown option {name} in "),
      &unevaluated("BlockRandom", args),
      ".",
    ));
    return Ok(unevaluated("BlockRandom", args));
  }

  let saved = crate::snapshot_rng_state();
  // Seed the localized generator, if asked. Anything that is neither
  // Inherited/Automatic nor a SeedRandom-compatible seed falls back to the
  // default (inherited) seeding after a message, matching wolframscript.
  if let Some((_, spec)) = options.iter().find(|(n, _)| n == "RandomSeeding") {
    let seeded = match spec {
      Expr::Identifier(s) if s == "Inherited" => Ok(()),
      Expr::Identifier(s) if s == "Automatic" => {
        crate::functions::math_ast::seed_random_ast(&[]).map(|_| ())
      }
      Expr::Integer(_) | Expr::String(_) => {
        crate::functions::math_ast::seed_random_ast(std::slice::from_ref(spec))
          .map(|_| ())
      }
      _ => Err(InterpreterError::EvaluationError(String::new())),
    };
    if seeded.is_err() {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "BlockRandom::seeding: The value of the option RandomSeeding -> ",
        spec,
        " is \
         not Automatic, Inherited, an integer, string or valid \
         RandomGeneratorState expression. Using the default seeding for \
         BlockRandom instead.",
      ));
    }
  }
  let result = evaluate_expr_to_expr(&args[0]);
  crate::restore_rng_state(saved);
  result
}

/// Valid domain names for Element[]
const VALID_DOMAINS: &[&str] = &[
  "Primes",
  "Integers",
  "Rationals",
  "Algebraics",
  "Reals",
  "Complexes",
  "Booleans",
  "PositiveReals",
  "PositiveIntegers",
  "NonNegativeReals",
  "NonNegativeIntegers",
  "NegativeReals",
  "NegativeIntegers",
];

/// Known real-valued constants (parsed as Constant or Identifier)
const REAL_CONSTANTS: &[&str] = &[
  "Pi",
  "E",
  "Degree",
  "EulerGamma",
  "GoldenRatio",
  "Catalan",
  "Khinchin",
  "Glaisher",
];

/// Constants known to be irrational (so not in Rationals).
const IRRATIONAL_CONSTANTS: &[&str] = &["Pi", "E", "Degree", "GoldenRatio"];
/// Constants known to be transcendental (so not in Algebraics).
const TRANSCENDENTAL_CONSTANTS: &[&str] = &["Pi", "E", "Degree"];
/// Constants known to be algebraic (so in Algebraics).
const ALGEBRAIC_CONSTANTS: &[&str] = &["GoldenRatio"];

/// A literal rational number: an integer or `Rational[p, q]`.
fn is_rational_literal(e: &Expr) -> bool {
  matches!(e, Expr::Integer(_) | Expr::BigInteger(_))
    || matches!(e, Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2)
}

/// A non-integer literal rational, i.e. `Rational[p, q]` (always stored in
/// lowest terms with q != 1).
fn is_non_integer_rational(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if name == "Rational" && args.len() == 2)
}

/// Check if an expression is a member of a given domain
fn is_member_of_domain(expr: &Expr, domain: &str) -> Option<bool> {
  // Infinity, -Infinity and ComplexInfinity are DirectedInfinity objects, not
  // members of any number domain (Reals, Integers, Complexes, …). Without this
  // guard Infinity matches the real/complex constant arms below.
  if crate::functions::predicate_ast::is_directed_infinity(expr) {
    return Some(false);
  }
  match domain {
    "Integers" => match expr {
      Expr::Integer(_) | Expr::BigInteger(_) => Some(true),
      Expr::Real(f) => Some(*f == f.floor() && f.is_finite()),
      // Rational[n, d] with d != 1 is not an integer
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        match (&args[0], &args[1]) {
          (Expr::Integer(_), Expr::Integer(1)) => Some(true),
          (Expr::Integer(_), Expr::Integer(_)) => Some(false),
          _ => None,
        }
      }
      // Known constants like Pi, E are not integers
      Expr::Constant(c) if REAL_CONSTANTS.contains(&c.as_str()) => Some(false),
      Expr::Identifier(name) if name == "I" => Some(false),
      _ => None,
    },
    "Primes" => match expr {
      Expr::Integer(n) => {
        Some(*n >= 2 && crate::functions::math_ast::is_prime_i128(*n))
      }
      Expr::Real(_) => Some(false),
      Expr::Constant(_) => Some(false),
      _ => None,
    },
    "Rationals" => match expr {
      Expr::Integer(_) | Expr::BigInteger(_) => Some(true),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        Some(true)
      }
      // Known irrational constants (Pi, E, Degree, GoldenRatio); other
      // constants (EulerGamma, Catalan, …) have open irrationality and stay
      // unevaluated.
      Expr::Constant(c) | Expr::Identifier(c)
        if IRRATIONAL_CONSTANTS.contains(&c.as_str()) =>
      {
        Some(false)
      }
      // The imaginary unit is not real, hence not rational.
      Expr::Identifier(name) if name == "I" => Some(false),
      // A surviving radical Power[rational, non-integer rational] is
      // irrational (perfect powers are already simplified to integers).
      // Radicals are stored as a Power BinaryOp.
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if is_rational_literal(left) && is_non_integer_rational(right) => {
        Some(false)
      }
      _ => None,
    },
    "Reals" => match expr {
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_) => Some(true),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        Some(true)
      }
      // Known real constants
      Expr::Constant(c) if REAL_CONSTANTS.contains(&c.as_str()) => Some(true),
      Expr::Identifier(name) if REAL_CONSTANTS.contains(&name.as_str()) => {
        Some(true)
      }
      Expr::Identifier(name) if name == "I" => Some(false),
      _ => {
        // Exact complex with nonzero imaginary part → not real.
        if let Some((_, (im, _))) =
          crate::functions::math_ast::try_extract_complex_exact(expr)
          && im != 0
        {
          return Some(false);
        }
        // Real-valued NumericQ expressions (Sqrt[2], Log[2], Pi^2, sums of
        // reals, …) are real.
        if crate::functions::math_ast::is_real_valued(expr) {
          return Some(true);
        }
        // A numeric expression with a nonzero imaginary part (e.g.
        // Sqrt[-2] = I Sqrt[2]) is not real.
        if let Some((_, im)) =
          crate::functions::math_ast::try_extract_complex_f64(expr)
          && im != 0.0
        {
          return Some(false);
        }
        // Not real though it shows no `I`: `ArcSin[2]`, `(-1)^(1/3)`.
        if crate::functions::math_ast::has_nonreal_numeric_value(expr) {
          return Some(false);
        }
        None
      }
    },
    "Complexes" => match expr {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(_, _) => Some(true),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        Some(true)
      }
      // Known constants are complex numbers too
      Expr::Constant(c) if REAL_CONSTANTS.contains(&c.as_str()) => Some(true),
      Expr::Identifier(name) if REAL_CONSTANTS.contains(&name.as_str()) => {
        Some(true)
      }
      Expr::Identifier(name) if name == "I" => Some(true),
      _ => {
        // Any value that evaluates to a number — real (Sqrt[2], Log[2]) or
        // complex (I Sqrt[2]) — is a complex number.
        if crate::functions::math_ast::try_extract_complex_exact(expr).is_some()
          || crate::functions::math_ast::is_real_valued(expr)
          || crate::functions::math_ast::try_extract_complex_f64(expr)
            .is_some_and(|(re, im)| re.is_finite() && im.is_finite())
          || crate::functions::math_ast::has_nonreal_numeric_value(expr)
        {
          Some(true)
        } else {
          None
        }
      }
    },
    "Booleans" => match expr {
      Expr::Identifier(name) if name == "True" || name == "False" => Some(true),
      _ => crate::functions::predicate_ast::is_numeric_q(expr).then_some(false),
    },
    "Algebraics" => match expr {
      Expr::Integer(_) | Expr::BigInteger(_) => Some(true),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        Some(true)
      }
      // The imaginary unit and known algebraic constants are algebraic.
      Expr::Identifier(name) if name == "I" => Some(true),
      Expr::Constant(c) | Expr::Identifier(c)
        if ALGEBRAIC_CONSTANTS.contains(&c.as_str()) =>
      {
        Some(true)
      }
      // Known transcendental constants are not algebraic.
      Expr::Constant(c) | Expr::Identifier(c)
        if TRANSCENDENTAL_CONSTANTS.contains(&c.as_str()) =>
      {
        Some(false)
      }
      // A radical Power[rational, rational] (e.g. Sqrt[2], 2^(1/3)) is
      // algebraic. Radicals are stored as a Power BinaryOp.
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if is_rational_literal(left) && is_rational_literal(right) => {
        Some(true)
      }
      _ => None,
    },
    "PositiveReals" => match expr {
      Expr::Integer(n) => Some(*n > 0),
      Expr::Real(f) => Some(*f > 0.0 && f.is_finite()),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          Some((*n > 0 && *d > 0) || (*n < 0 && *d < 0))
        } else {
          None
        }
      }
      Expr::Constant(c) if REAL_CONSTANTS.contains(&c.as_str()) => Some(true),
      Expr::Identifier(name) if REAL_CONSTANTS.contains(&name.as_str()) => {
        Some(true)
      }
      _ => None,
    },
    "PositiveIntegers" => match expr {
      Expr::Integer(n) => Some(*n > 0),
      Expr::Real(f) => Some(*f > 0.0 && *f == f.floor() && f.is_finite()),
      _ => None,
    },
    "NonNegativeReals" => match expr {
      Expr::Integer(n) => Some(*n >= 0),
      Expr::Real(f) => Some(*f >= 0.0 && f.is_finite()),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          Some((*n >= 0 && *d > 0) || (*n <= 0 && *d < 0))
        } else {
          None
        }
      }
      Expr::Constant(c) if REAL_CONSTANTS.contains(&c.as_str()) => Some(true),
      Expr::Identifier(name) if REAL_CONSTANTS.contains(&name.as_str()) => {
        Some(true)
      }
      _ => None,
    },
    "NonNegativeIntegers" => match expr {
      Expr::Integer(n) => Some(*n >= 0),
      Expr::Real(f) => Some(*f >= 0.0 && *f == f.floor() && f.is_finite()),
      _ => None,
    },
    "NegativeReals" => match expr {
      Expr::Integer(n) => Some(*n < 0),
      Expr::Real(f) => Some(*f < 0.0 && f.is_finite()),
      Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2 =>
      {
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          Some((*n < 0 && *d > 0) || (*n > 0 && *d < 0))
        } else {
          None
        }
      }
      _ => None,
    },
    "NegativeIntegers" => match expr {
      Expr::Integer(n) => Some(*n < 0),
      Expr::Real(f) => Some(*f < 0.0 && *f == f.floor() && f.is_finite()),
      _ => None,
    },
    _ => None,
  }
}

/// Element[x, domain] - Test or assert domain membership
/// `a | b | c` as the one flat `Alternatives[a, b, c]` it evaluates to (a
/// single alternative stands alone). A nested binary chain would be as deep
/// as the list is long, and re-evaluating `Element` over a 1600-variable list
/// (`Thread[vars \[Element] Integers]` in an integer program) then exceeds
/// `$RecursionLimit`.
fn flat_alternatives(mut alts: Vec<Expr>) -> Expr {
  if alts.len() == 1 {
    return alts.pop().unwrap();
  }
  call("Alternatives", alts)
}

pub fn element_ast(x: &Expr, domain: &Expr) -> Result<Expr, InterpreterError> {
  // `Vectors[n, dom]` and `Matrices[{m, n}, dom]`: a list of that shape
  // whose entries lie in `dom` (Complexes when not given).
  if let Expr::FunctionCall { name, args } = domain
    && (name == "Vectors" || name == "Matrices")
    && matches!(args.len(), 1..=3)
  {
    let inner = args
      .get(1)
      .cloned()
      .unwrap_or_else(|| Expr::Identifier("Complexes".to_string()));
    let Expr::List(rows) = x else {
      return Ok(call("Element", vec![x.clone(), domain.clone()]));
    };
    let entries: Option<Vec<Expr>> = if name == "Vectors" {
      let n = match &args[0] {
        Expr::Integer(n) => Some(*n),
        _ => None,
      };
      (n.is_none_or(|n| rows.len() as i128 == n)
        && !rows.iter().any(|r| matches!(r, Expr::List(_))))
      .then(|| rows.to_vec())
    } else {
      let dims: Option<(i128, i128)> = match &args[0] {
        Expr::List(d) => match d.as_slice() {
          [Expr::Integer(m), Expr::Integer(n)] => Some((*m, *n)),
          _ => None,
        },
        _ => None,
      };
      let mut flat = Vec::new();
      let mut ok = dims.is_none_or(|(m, _)| rows.len() as i128 == m);
      for r in rows {
        match r {
          Expr::List(cells)
            if dims.is_none_or(|(_, n)| cells.len() as i128 == n)
              && !cells.iter().any(|c| matches!(c, Expr::List(_))) =>
          {
            flat.extend(cells.iter().cloned());
          }
          _ => ok = false,
        }
      }
      ok.then_some(flat)
    };
    return match entries {
      None => Ok(bool_expr(false)),
      Some(e) => element_ast(&Expr::List(e.into()), &inner),
    };
  }
  let domain_name = match domain {
    Expr::Identifier(name) => name.as_str(),
    _ => {
      return Ok(call("Element", vec![x.clone(), domain.clone()]));
    }
  };

  // Any other symbol is a domain Element knows nothing about; only the
  // singular spelling of a number domain (`Integer` for `Integers`) is
  // reported, the way wolframscript does.
  if !VALID_DOMAINS.contains(&domain_name) {
    if matches!(
      domain_name,
      "Integer" | "Real" | "Complex" | "Rational" | "Prime"
    ) {
      crate::emit_message(&format!(
        "Element::bset: The second argument {domain_name} of Element should be one of: Primes, Integers, Rationals, Algebraics, Reals, Complexes or Booleans."
      ));
    }
    return Ok(call("Element", vec![x.clone(), domain.clone()]));
  }

  // Handle Alternatives: Element[a | b | c, dom]. `a | b | c` evaluates to a
  // flat Alternatives[...] FunctionCall, but held/explicit forms may still be
  // a nested BinaryOp — accept both.
  let is_alternatives = matches!(
    x,
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      ..
    }
  ) || matches!(x, Expr::FunctionCall { name, .. } if name == "Alternatives");
  if is_alternatives {
    let alts: Vec<Expr> = collect_alternatives(x)
      .into_iter()
      .map(|alt| without_unit_factors(&alt, domain_name).unwrap_or(alt))
      .collect();
    let mut remaining = Vec::new();
    for alt in &alts {
      match is_member_of_domain(alt, domain_name) {
        Some(true) => {} // Known member, skip
        Some(false) => {
          return Ok(bool_expr(false));
        }
        None => remaining.push(alt.clone()),
      }
    }
    if remaining.is_empty() {
      return Ok(bool_expr(true));
    }
    return Ok(call(
      "Element",
      vec![flat_alternatives(remaining), domain.clone()],
    ));
  }

  // Handle lists: Element[{a, b, c}, dom] → Element[a | b | c, dom]
  if let Expr::List(items) = x {
    if items.is_empty() {
      return Ok(bool_expr(true));
    }
    // Convert list to Alternatives and recurse
    return element_ast(&flat_alternatives(items.to_vec()), domain);
  }

  if let Some(reduced) = without_unit_factors(x, domain_name) {
    return element_ast(&reduced, domain);
  }

  // Element[Plus[a, b, c, ...], Reals] / Integers / Rationals: drop any
  // summands already known to be in the domain — the remainder is in the
  // domain iff the original sum is. If everything drops out, the result is
  // True; if a single term remains, re-emit `Element[term, dom]`.
  if matches!(
    domain_name,
    "Reals" | "Integers" | "Rationals" | "Algebraics"
  ) && let Expr::FunctionCall { name, args } = x
    && name == "Plus"
    && args.len() >= 2
  {
    let mut remaining: Vec<Expr> = Vec::new();
    let mut any_dropped = false;
    let mut conflict = false;
    for a in args {
      match is_member_of_domain(a, domain_name) {
        Some(true) => any_dropped = true,
        Some(false) => {
          conflict = true;
          remaining.push(a.clone());
        }
        None => remaining.push(a.clone()),
      }
    }
    if !any_dropped && !conflict {
      // No simplification possible; fall through.
    } else if remaining.is_empty() {
      return Ok(bool_expr(true));
    } else if any_dropped && !conflict {
      let reduced = if remaining.len() == 1 {
        remaining.into_iter().next().unwrap()
      } else {
        plus(remaining)
      };
      return element_ast(&reduced, domain);
    }
  }

  // Simple case: check single element
  match is_member_of_domain(x, domain_name) {
    Some(true) => Ok(bool_expr(true)),
    Some(false) => Ok(bool_expr(false)),
    // An exact real number of known sign (`Sqrt[6]`, `Pi - 3`) settles the
    // sign-restricted real domains.
    None
      if matches!(
        domain_name,
        "PositiveReals"
          | "NegativeReals"
          | "NonNegativeReals"
          | "NonPositiveReals"
      ) && is_member_of_domain(x, "Reals") == Some(true)
        && crate::functions::predicate_ast::is_numeric_q(x) =>
    {
      match crate::functions::math_ast::try_eval_to_f64(x) {
        Some(v) if v != 0.0 => Ok(bool_expr(match domain_name {
          "PositiveReals" | "NonNegativeReals" => v > 0.0,
          _ => v < 0.0,
        })),
        _ => Ok(call("Element", vec![x.clone(), domain.clone()])),
      }
    }
    None => Ok(call("Element", vec![x.clone(), domain.clone()])),
  }
}

/// `x` without the numeric factors that do not matter for whether it is in
/// the domain: `2 x` is real when `x` is.
fn without_unit_factors(x: &Expr, domain: &str) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = x else {
    return None;
  };
  if name != "Times"
    || !matches!(domain, "Reals" | "Integers" | "Rationals" | "Algebraics")
  {
    return None;
  }
  let unit = |f: &Expr| {
    if domain == "Integers" {
      matches!(f, Expr::Integer(-1))
    } else {
      crate::functions::predicate_ast::is_numeric_q(f)
        && is_member_of_domain(f, domain) == Some(true)
        && crate::functions::math_ast::try_eval_to_f64(f)
          .is_some_and(|v| v != 0.0)
    }
  };
  let rest: Vec<Expr> = args.iter().filter(|f| !unit(f)).cloned().collect();
  if rest.is_empty() || rest.len() == args.len() {
    return None;
  }
  Some(match <[Expr; 1]>::try_from(rest) {
    Ok([single]) => single,
    Err(rest) => call("Times", rest),
  })
}

/// NotElement[x, domain] - Test non-membership of an expression in a mathematical domain
pub fn not_element_ast(
  x: &Expr,
  domain: &Expr,
) -> Result<Expr, InterpreterError> {
  let result = element_ast(x, domain)?;
  match &result {
    Expr::Identifier(name) if name == "True" => Ok(bool_expr(false)),
    Expr::Identifier(name) if name == "False" => Ok(bool_expr(true)),
    _ => {
      // Element returned unevaluated, so NotElement stays unevaluated too
      let x = match &result {
        Expr::FunctionCall { name, args }
          if name == "Element" && args.len() == 2 =>
        {
          &args[0]
        }
        _ => x,
      };
      Ok(call("NotElement", vec![x.clone(), domain.clone()]))
    }
  }
}

/// Collect all alternatives from a nested Alternatives expression
fn collect_alternatives(expr: &Expr) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left,
      right,
    } => {
      let mut result = collect_alternatives(left);
      result.extend(collect_alternatives(right));
      result
    }
    // `a | b | c` evaluates to a flat Alternatives[...] FunctionCall.
    Expr::FunctionCall { name, args } if name == "Alternatives" => {
      args.iter().flat_map(collect_alternatives).collect()
    }
    _ => vec![expr.clone()],
  }
}

/// AST-based Assuming: Assuming[assum, body]
/// Evaluates body with $Assumptions set to assum.
pub fn assuming_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if let Some(result) =
    crate::evaluator::dispatch::arg_count::check_arg_count("Assuming", args)
  {
    return result;
  }

  // The assumption holds together with those of an enclosing Assuming.
  let assumption = evaluate_expr_to_expr(&args[0])?;
  let outer = if ENV.with(|e| e.borrow().contains_key("$Assumptions")) {
    evaluate_expr_to_expr(&Expr::Identifier("$Assumptions".to_string()))?
  } else {
    Expr::Identifier("True".to_string())
  };
  if expr_to_string(&outer) == expr_to_string(&assumption) {
    return evaluate_expr_to_expr(&args[1]);
  }
  let mut parts = match &assumption {
    Expr::List(items) => items.to_vec(),
    single => vec![single.clone()],
  };
  parts.push(outer);
  let joined = evaluate_expr_to_expr(&call("And", parts))?;
  with_assumptions(&assumption, &joined, &args[1])
}

/// Evaluates `body` with `assumption` in place of any other: what the
/// `Assumptions` option of a function does.
pub fn assuming_only(
  assumption: &Expr,
  body: &Expr,
) -> Result<Expr, InterpreterError> {
  let assumption = evaluate_expr_to_expr(assumption)?;
  with_assumptions(&assumption, &assumption, body)
}

/// Evaluates `body` with `$Assumptions` set to `all`, of which `assumption`
/// is the new part.
fn with_assumptions(
  assumption: &Expr,
  all: &Expr,
  body: &Expr,
) -> Result<Expr, InterpreterError> {
  let prev = ENV.with(|e| e.borrow().get("$Assumptions").cloned());
  let val = expr_to_string(all);
  ENV.with(|e| {
    e.borrow_mut()
      .insert("$Assumptions".to_string(), StoredValue::Raw(val))
  });

  // If the assumption is a simple equality `var == value` (or a List of
  // such), AND the body contains an Integrate/Sum/Product/Limit (where
  // wolframscript's ConditionalExpression handling would specialize the
  // result), substitute `var → value` in the body before evaluating.
  // Matches wolframscript: `Assuming[n == 1, Integrate[x^n, {x, 0, 1}]]`
  // returns `1/2`. Cases like `Assuming[n == 1, x^n]` keep `x^n`
  // because wolframscript also doesn't substitute there.
  let body = if contains_assumption_consumer(body) {
    apply_assumption_substitutions(body, assumption)
  } else {
    body.clone()
  };

  // Evaluate the body expression
  let result = evaluate_expr_to_expr(&body);

  // Restore previous $Assumptions (even if body returned an error)
  ENV.with(|e| {
    let mut env = e.borrow_mut();
    if let Some(v) = prev {
      env.insert("$Assumptions".to_string(), v);
    } else {
      env.remove("$Assumptions");
    }
  });

  result
}

/// Does `expr` contain a function whose result depends on
/// `$Assumptions` (Integrate / Sum / Product / Limit)? Used as a guard
/// before specializing the body of `Assuming`, so `Assuming[n == 1, x^n]`
/// keeps `x^n` (matching wolframscript) while
/// `Assuming[n == 1, Integrate[x^n, ...]]` substitutes.
fn contains_assumption_consumer(expr: &Expr) -> bool {
  fn is_consumer(name: &str) -> bool {
    matches!(
      name,
      "Integrate" | "Sum" | "Product" | "Limit" | "MaxLimit" | "MinLimit"
    )
  }
  match expr {
    Expr::FunctionCall { name, args } => {
      is_consumer(name) || args.iter().any(contains_assumption_consumer)
    }
    Expr::List(items) => items.iter().any(contains_assumption_consumer),
    Expr::BinaryOp { left, right, .. } => {
      contains_assumption_consumer(left) || contains_assumption_consumer(right)
    }
    Expr::UnaryOp { operand, .. } => contains_assumption_consumer(operand),
    Expr::Comparison { operands, .. } => {
      operands.iter().any(contains_assumption_consumer)
    }
    _ => false,
  }
}

/// Walk `assumption` looking for equality assumptions of the form
/// `Equal[symbol, value]` (parsed as Comparison or FunctionCall, with
/// optional List wrapper for conjunctions) and substitute each
/// `symbol → value` in `body`. Used by `assuming_ast` to specialize an
/// integration / sum / etc. before evaluating it.
fn apply_assumption_substitutions(body: &Expr, assumption: &Expr) -> Expr {
  fn extract_equalities(a: &Expr, out: &mut Vec<(String, Expr)>) {
    match a {
      // List of assumptions: walk each entry.
      Expr::List(items) => {
        for item in items {
          extract_equalities(item, out);
        }
      }
      // And[…] (sometimes from `&&`): walk each clause.
      Expr::FunctionCall { name, args } if name == "And" => {
        for arg in args {
          extract_equalities(arg, out);
        }
      }
      // FullForm Equal[var, value]
      Expr::FunctionCall { name, args }
        if name == "Equal" && args.len() == 2 =>
      {
        if let Expr::Identifier(var) = &args[0] {
          out.push((var.clone(), args[1].clone()));
        }
      }
      // Parsed `var == value` is `Comparison { operands: [var, value],
      // operators: [Equal] }` (not a FunctionCall).
      Expr::Comparison {
        operands,
        operators,
      } if operands.len() == 2
        && operators.len() == 1
        && operators[0] == ComparisonOp::Equal =>
      {
        if let Expr::Identifier(var) = &operands[0] {
          out.push((var.clone(), operands[1].clone()));
        }
      }
      _ => {}
    }
  }
  let mut pairs: Vec<(String, Expr)> = Vec::new();
  extract_equalities(assumption, &mut pairs);
  let mut result = body.clone();
  for (var, value) in &pairs {
    result = crate::syntax::substitute_variable(&result, var, value);
  }
  result
}

/// FilterRules[{rules...}, keys] - filter rules by matching keys
pub fn filter_rules_ast(
  rules: &Expr,
  keys: &Expr,
) -> Result<Expr, InterpreterError> {
  // A list of rules, or a single rule; anything else is `rep`, naming the
  // first item that is no rule.
  let is_rule =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let single;
  let rule_list = match rules {
    Expr::List(items) => items,
    rule if is_rule(rule) => {
      single = vec![rule.clone()].into();
      &single
    }
    _ => &vec![rules.clone()].into(),
  };
  if let Some(bad) = rule_list.iter().find(|r| !is_rule(r)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "FilterRules::rep: ",
      bad,
      " is not a valid replacement rule.",
    ));
    return Ok(call("FilterRules", vec![rules.clone(), keys.clone()]));
  }

  // `Except[keys]` keeps the rules whose left-hand sides match none of
  // `keys` (a name, a pattern or a list of them).
  let (keys, keep_matching) = match keys {
    Expr::FunctionCall { name, args }
      if name == "Except" && args.len() == 1 =>
    {
      (&args[0], false)
    }
    _ => (keys, true),
  };

  // The keys: names or patterns the left-hand sides are matched with; a
  // rule among them (an options list, `Options[f]`) stands for its name.
  let key_items: Vec<Expr> = match keys {
    Expr::List(items) => items.to_vec(),
    _ => vec![keys.clone()],
  };
  let keys: Vec<Expr> = key_items
    .iter()
    .map(|k| match k {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        pattern.as_ref().clone()
      }
      other => other.clone(),
    })
    .collect();
  // An option name is the same written as a symbol or as a string.
  let name_of = |e: &Expr| match e {
    Expr::String(s) => s.clone(),
    other => expr_to_string(other),
  };
  let key_names: Vec<String> = keys.iter().map(name_of).collect();
  let matches_key = |lhs: &Expr| -> bool {
    let name = name_of(lhs);
    key_names.contains(&name)
      || keys.iter().any(|k| {
        crate::evaluator::pattern_matching::contains_pattern(k)
          && matches!(
            crate::evaluator::evaluate_function_call_ast(
              "MatchQ",
              &[lhs.clone(), k.clone()],
            ),
            Ok(Expr::Identifier(ref t)) if t == "True"
          )
      })
  };

  let mut result = Vec::new();
  for rule in rule_list {
    let lhs = match rule {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        pattern.as_ref()
      }
      Expr::FunctionCall { name, args }
        if (name == "Rule" || name == "RuleDelayed") && !args.is_empty() =>
      {
        &args[0]
      }
      _ => continue,
    };
    if matches_key(lhs) == keep_matching {
      result.push(rule.clone());
    }
  }

  Ok(Expr::List(result.into()))
}

/// AST-based For loop: For[init, test, incr, body]
pub fn for_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 3 || args.len() > 4 {
    return Err(InterpreterError::EvaluationError(format!(
      "For expects 3 or 4 arguments; {} given",
      args.len()
    )));
  }

  let init = &args[0];
  let test = &args[1];
  let incr = &args[2];
  let body = args.get(3);

  // Mirror the While safety cap. Wolframscript has no For iteration limit;
  // we set a very high one so practical scripts run unhindered while a true
  // infinite loop still terminates eventually rather than hanging the host.
  const MAX_ITERATIONS: usize = 1_000_000_000;

  // Evaluate the initialization
  evaluate_expr_to_expr(init)?;

  let mut iterations = 0;
  loop {
    // Evaluate the test condition (`Break[]` and `Continue[]` in it are no
    // `True`: they end the loop).
    let test_result = match evaluate_expr_to_expr(test) {
      Err(InterpreterError::BreakSignal | InterpreterError::ContinueSignal) => {
        break;
      }
      other => other?,
    };
    match test_result {
      Expr::Identifier(ref s) if s == "True" => {}
      Expr::Identifier(ref s) if s == "False" => break,
      _ => break,
    }

    // Evaluate the body (if provided). Return[val] inside the body
    // exits the loop and yields the literal `Return[val]` symbolic
    // expression — wolframscript renders it as `Return[val]` in
    // InputForm; interpret()'s top-level display unwraps it.
    if let Some(body) = body {
      match evaluate_expr_to_expr(body) {
        Ok(val) if crate::evaluator::is_literal_return(&val) => {
          return Ok(val);
        }
        Ok(_) => {}
        Err(InterpreterError::BreakSignal) => break,
        Err(InterpreterError::ContinueSignal) => {}
        Err(e) => return Err(e),
      }
    }

    // Evaluate the increment
    match evaluate_expr_to_expr(incr) {
      Err(InterpreterError::BreakSignal) => break,
      Err(InterpreterError::ContinueSignal) => {}
      other => {
        other?;
      }
    }

    iterations += 1;
    if iterations >= MAX_ITERATIONS {
      return Err(InterpreterError::EvaluationError(
        "For: maximum iterations exceeded".into(),
      ));
    }
  }

  Ok(null_expr())
}

/// AST-based With implementation - substitutes bindings into body before evaluation.
/// With[{x = val, y = val2}, body] replaces x and y in body with evaluated values.
pub fn with_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // With[{x = 1}, {y = x + 1}, …, body] scopes each specification inside the
  // ones before it, so it is exactly the nested form
  // With[{x = 1}, With[{y = x + 1}, …, body]]. Desugaring keeps a single
  // implementation for every arity, and makes the unevaluated form of a
  // malformed specification nest the way wolframscript's does.
  if args.len() > 2 {
    let inner = call("With", args[1..].to_vec());
    return with_ast(&[args[0].clone(), inner]);
  }

  let vars_expr = &args[0];
  let body_expr = &args[1];
  let resolved_vars = resolve_var_spec(vars_expr)?;

  // Parse variable declarations from the first argument (should be a List)
  let shown = crate::shown_message_count();
  let bindings: Vec<(String, Expr)> = match &resolved_vars {
    Expr::List(items) => {
      let locals = match parse_local_vars(items, true) {
        Ok(vars) => vars,
        Err(err) => {
          err.emit("With", &resolved_vars);
          return Ok(unevaluated_with_spec("With", args, &resolved_vars));
        }
      };
      let mut vars = Vec::new();
      for var in locals {
        // `With[{x := v}, …]` substitutes `v` unevaluated.
        let init = var.init.unwrap_or(null_expr());
        let mut val = if var.delayed {
          init
        } else {
          evaluate_expr_to_expr(&init)?
        };
        // Shared once here, so every place the body mentions the local
        // gets a pointer copy of a large array instead of the array.
        share_large_lists(&mut val, 0);
        vars.push((var.name, val));
      }
      vars
    }
    _ => return Ok(non_list_local_spec("With", args, &resolved_vars)),
  };

  // Substitute all bindings into the body simultaneously
  // to prevent variable name leakage across bindings
  let binding_refs: Vec<(&str, &Expr)> = bindings
    .iter()
    .map(|(name, val)| (name.as_str(), val))
    .collect();
  let local_names: Vec<String> =
    bindings.iter().map(|(name, _)| name.clone()).collect();
  let (shielded, shadowed) = shield_nested_scopes(body_expr, &local_names);
  let mut substituted = restore_shadowed_names(
    crate::syntax::substitute_variables(&shielded, &binding_refs),
    &shadowed,
  );
  // Large arrays in the body are shared, so the loops and functions that
  // copy it (Table, Map) copy pointers.
  share_large_lists(&mut substituted, 0);

  let _settled = (crate::shown_message_count() > shown).then(|| {
    let values: Vec<Expr> = bindings.iter().map(|(_, v)| v.clone()).collect();
    crate::SettledMessages::since(shown, &values)
  });

  // Evaluate the substituted body.
  evaluate_expr_to_expr(&substituted)
}

/// Marker error from [`set_part_deep`] for a specification that reaches past
/// an atom. The caller turns it into `Set::partd`, which names the
/// assignment's left-hand side (`a[[1]]`) rather than the value it ran out
/// of depth on, so the message can only be built there.
pub const PART_SET_TOO_DEEP: &str = "Set::partd";

/// The `Set::partw` a Part assignment reports when the position exists in
/// neither direction. Already spelled the way wolframscript prints it, so
/// the caller only has to emit it.
fn part_set_no_such_part(index: &Expr, target: &Expr) -> InterpreterError {
  InterpreterError::EvaluationError(format!(
    "Set::partw: Part {} of {} does not exist.",
    crate::syntax::format_expr(index, crate::syntax::ExprForm::Output),
    crate::syntax::format_expr(target, crate::syntax::ExprForm::Output)
  ))
}

/// Recursively set a value at a path of indices within an Expr.
/// Supports lists and FunctionCall arguments (e.g., Grid[[1, row, col]]).
/// Supports Span indices (e.g., `A[[;;, 2]] = {6, 7}`).
///
/// The expression is stored the way it was rebuilt, without being evaluated
/// again — just as wolframscript does. Reading the symbol is what evaluates
/// it, which is why `eval_part_base` evaluates a stored value before taking
/// a part of it.
pub fn set_part_deep(
  expr: &mut Expr,
  indices: &[Expr],
  value: &Expr,
) -> Result<(), InterpreterError> {
  if indices.is_empty() {
    *expr = value.clone();
    return Ok(());
  }

  // An atom has no parts to assign into. A rational and a complex number
  // are atoms too, so `a = 1/2; a[[1]] = 9` must not rewrite the stored
  // `Rational[1, 2]` into `Rational[9, 2]`.
  if crate::evaluator::part_extraction::is_atomic_number_expr(expr) {
    return Err(InterpreterError::EvaluationError(
      PART_SET_TOO_DEEP.to_string(),
    ));
  }

  // A rendered graphic is assigned into through the `Graphics[…]`
  // expression it stands for (`p[[1]] = p[[1]] /. …` on a `ListPlot`).
  if matches!(expr, Expr::Graphics { .. })
    && let Some(symbolic) =
      crate::evaluator::part_extraction::graphics_symbolic_form(expr)
  {
    *expr = symbolic;
  }

  // Part 0 of a call with a compound head is that head: `p[q][1][[0, 1]] = z`
  // assigns into `p[q]`.
  if let Expr::CurriedCall { func, args } = expr
    && matches!(&indices[0], Expr::Integer(0))
  {
    let mut head = func.as_ref().clone();
    set_part_deep(&mut head, &indices[1..], value)?;
    *expr =
      crate::evaluator::pattern_matching::call_with_head(head, args.clone());
    return Ok(());
  }

  // A call with a compound head (`s[a][3, 1, 2]`) is assigned into under a
  // placeholder symbol head, which gets the real head back afterwards.
  if let Expr::CurriedCall { func, args } = expr {
    const PLACEHOLDER: &str = "Woxi`Private`$CompoundHead";
    let func = func.as_ref().clone();
    let mut call = Expr::FunctionCall {
      name: PLACEHOLDER.to_string(),
      args: std::mem::take(args).into(),
    };
    let result = set_part_deep(&mut call, indices, value);
    *expr = match call {
      Expr::FunctionCall { ref name, ref args } if name == PLACEHOLDER => {
        Expr::CurriedCall {
          func: Box::new(func),
          args: args.to_vec(),
        }
      }
      other => other,
    };
    return result;
  }

  // An operator form (`a -> b`, `x + y`, `a == b`, …) is a call of its head
  // like any other; spell it as one so its parts can be assigned.
  if !matches!(
    expr,
    Expr::List(_) | Expr::FunctionCall { .. } | Expr::Association(_)
  ) && let crate::functions::expr_form::ExprForm::Composite {
    head,
    children,
  } = crate::functions::expr_form::decompose_expr(expr)
    && !head.contains('[')
  {
    *expr = Expr::FunctionCall {
      name: head,
      args: children.into(),
    };
  }

  // Handle `All` index (a[[All]] = ...) — equivalent to Span[1, All].
  // Threads the assignment over every position in the current list.
  if matches!(&indices[0], Expr::Identifier(s) | Expr::Constant(s) if s == "All")
  {
    let len = match expr {
      Expr::List(items) => items.len(),
      Expr::FunctionCall { args, .. } => args.len(),
      _ => {
        return Err(InterpreterError::EvaluationError(
          "Part assignment: cannot apply All to this expression".into(),
        ));
      }
    };
    let rhs_items = match value {
      Expr::List(items) if items.len() == len => Some(items.clone()),
      _ => None,
    };
    for i in 0..len {
      let elem_value = match &rhs_items {
        Some(items) => items[i].clone(),
        None => value.clone(),
      };
      let inner = match expr {
        Expr::List(items) => &mut items[i],
        Expr::FunctionCall { args, .. } => &mut args[i],
        _ => unreachable!(),
      };
      set_part_deep(inner, &indices[1..], &elem_value)?;
    }
    return Ok(());
  }

  // Handle Span index (e.g., 1;;n, ;;, 1;;-1) by threading the assignment
  // over each selected position in the current list.
  if let Expr::FunctionCall { name, args } = &indices[0]
    && name == "Span"
  {
    let len = match expr {
      Expr::List(items) => items.len() as i64,
      Expr::FunctionCall { args, .. } => args.len() as i64,
      _ => {
        return Err(InterpreterError::EvaluationError(
          "Part assignment: cannot apply Span to this expression".into(),
        ));
      }
    };
    let positions = resolve_span(args, len)?;
    // Match wolframscript: a List of the same length as the selection
    // distributes element-wise; any other RHS (scalar, or list with
    // different length) is broadcast as a whole to each position.
    let rhs_items = match value {
      Expr::List(items) if items.len() == positions.len() => {
        Some(items.clone())
      }
      _ => None,
    };
    for (i, &pos) in positions.iter().enumerate() {
      let actual_idx = (pos - 1) as usize;
      let elem_value = match &rhs_items {
        Some(items) => &items[i],
        None => value,
      };
      let inner = match expr {
        Expr::List(items) => &mut items[actual_idx],
        Expr::FunctionCall { args, .. } => &mut args[actual_idx],
        _ => unreachable!(),
      };
      set_part_deep(inner, &indices[1..], elem_value)?;
    }
    return Ok(());
  }

  // Handle List index (e.g., a[[{1, 3}]] = ...): assign to each selected
  // position. When the RHS is a List of the same length, distribute its
  // elements; otherwise broadcast the entire RHS to every position.
  if let Expr::List(index_items) = &indices[0] {
    let len = match expr {
      Expr::List(items) => items.len() as i64,
      Expr::FunctionCall { args, .. } => args.len() as i64,
      _ => {
        return Err(InterpreterError::EvaluationError(
          "Part assignment: cannot apply list index to this expression".into(),
        ));
      }
    };
    let mut positions = Vec::with_capacity(index_items.len());
    for item in index_items {
      let n = match item {
        Expr::Integer(n) => *n as i64,
        Expr::BigInteger(n) => {
          use num_traits::ToPrimitive;
          n.to_i64().ok_or_else(|| {
            InterpreterError::EvaluationError(
              "Part assignment: index too large".into(),
            )
          })?
        }
        _ => {
          return Err(InterpreterError::EvaluationError(
            "Part assignment: index must be an integer".into(),
          ));
        }
      };
      let actual_idx = if n < 0 { len + n } else { n - 1 };
      if actual_idx < 0 || actual_idx >= len {
        let shown = if n < 0 { n + len + 1 } else { n };
        return Err(part_set_no_such_part(&Expr::Integer(shown as i128), expr));
      }
      positions.push(actual_idx as usize);
    }
    let distribute =
      matches!(value, Expr::List(items) if items.len() == positions.len());
    for (i, &actual_idx) in positions.iter().enumerate() {
      let elem_value: Expr = if distribute {
        if let Expr::List(items) = value {
          items[i].clone()
        } else {
          unreachable!()
        }
      } else {
        value.clone()
      };
      let inner = match expr {
        Expr::List(items) => &mut items[actual_idx],
        Expr::FunctionCall { args, .. } => &mut args[actual_idx],
        _ => unreachable!(),
      };
      set_part_deep(inner, &indices[1..], &elem_value)?;
    }
    return Ok(());
  }

  // Association assignment: an integer position selects the n-th value
  // (mirroring the Part read semantics), while a key selects the value for
  // that key (appending a new entry when the key is absent).
  if let Expr::Association(pairs) = expr {
    use num_traits::ToPrimitive;
    // `Key[k]` names the key `k` itself, even an integer one.
    let (key, explicit_key) = match &indices[0] {
      Expr::FunctionCall { name, args } if name == "Key" && args.len() == 1 => {
        (&args[0], true)
      }
      other => (other, false),
    };
    let pos = match key {
      _ if explicit_key => None,
      Expr::Integer(n) => Some(*n as i64),
      Expr::BigInteger(n) => n.to_i64(),
      _ => None,
    };
    if let Some(n) = pos {
      let len = pairs.len() as i64;
      let actual_idx = if n < 0 { len + n } else { n - 1 };
      if actual_idx < 0 || actual_idx >= len {
        // (A position from the end is shown counted from the front.)
        let shown = if n < 0 { n + len + 1 } else { n };
        return Err(part_set_no_such_part(
          &Expr::Integer(shown as i128),
          &Expr::Association(pairs.clone()),
        ));
      }
      return set_part_deep(
        &mut pairs[actual_idx as usize].1,
        &indices[1..],
        value,
      );
    }
    // Key-based index: match on the string form (quote-insensitive).
    let key_cmp = expr_to_string(key).trim_matches('"').to_string();
    if let Some(pair) = pairs
      .iter_mut()
      .find(|(k, _)| expr_to_string(k).trim_matches('"') == key_cmp)
    {
      return set_part_deep(&mut pair.1, &indices[1..], value);
    }
    // Absent key: append it when this is the final index; descending deeper
    // into a key that does not exist is an error (matching wolframscript).
    if indices.len() == 1 {
      pairs.push((key.clone(), value.clone()));
      return Ok(());
    }
    return Err(InterpreterError::EvaluationError(format!(
      "Part::partw: Part {key_cmp} of association does not exist."
    )));
  }

  let idx = match &indices[0] {
    Expr::Integer(n) => *n as i64,
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      n.to_i64().ok_or_else(|| {
        InterpreterError::EvaluationError(
          "Part assignment: index too large".into(),
        )
      })?
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "Part assignment: index must be an integer".into(),
      ));
    }
  };

  // Only a list and a function call have positions to descend into; every
  // other value is an atom, so the specification is longer than its depth.
  let len = match &*expr {
    Expr::List(items) => items.len() as i64,
    Expr::FunctionCall { args, .. } => args.len() as i64,
    _ => {
      return Err(InterpreterError::EvaluationError(
        PART_SET_TOO_DEEP.to_string(),
      ));
    }
  };
  // Part 0 is the head: assigning to it re-heads the expression.
  if idx == 0 {
    if indices.len() > 1 {
      return Err(InterpreterError::EvaluationError(
        PART_SET_TOO_DEEP.to_string(),
      ));
    }
    set_part_head(expr, value);
    return Ok(());
  }
  let actual_idx = if idx < 0 { len + idx } else { idx - 1 };
  if actual_idx < 0 || actual_idx >= len {
    return Err(part_set_no_such_part(&indices[0], expr));
  }
  let actual_idx = actual_idx as usize;
  let inner = match expr {
    Expr::List(items) => &mut items[actual_idx],
    Expr::FunctionCall { args, .. } => &mut args[actual_idx],
    _ => unreachable!("the length match already rejected every other form"),
  };
  set_part_deep(inner, &indices[1..], value)
}

/// `expr[[0]] = h` — replace the head, keeping the arguments. A list becomes
/// an `h[…]` call and `h = List` turns a call back into a list, matching
/// wolframscript, where `{1, 2}` is just `List[1, 2]`. Any expression may be
/// a head there, so `f[1, 2][[0]] = 5` really does yield `5[1, 2]`, and a
/// compound one (`p[q]`) stays the expression it is.
fn set_part_head(expr: &mut Expr, value: &Expr) {
  let args = match expr {
    Expr::List(items) => items.to_vec(),
    Expr::FunctionCall { args, .. } => args.to_vec(),
    _ => unreachable!("only a list or a call reaches the head assignment"),
  };
  *expr =
    crate::evaluator::pattern_matching::call_with_head(value.clone(), args);
}

/// Resolve a Span[start, end] (or Span[start, end, step]) over a sequence of
/// `len` elements into the list of 1-based positions it selects.
fn resolve_span(args: &[Expr], len: i64) -> Result<Vec<i64>, InterpreterError> {
  let to_pos = |e: &Expr, default: i64| -> Result<i64, InterpreterError> {
    match e {
      Expr::Integer(n) => {
        let n = *n as i64;
        Ok(if n < 0 { len + n + 1 } else { n })
      }
      Expr::Identifier(s) if s == "All" => Ok(default),
      _ => Err(InterpreterError::EvaluationError(
        "Part assignment: unsupported Span endpoint".into(),
      )),
    }
  };
  let (start, end, step) = match args.len() {
    2 => (to_pos(&args[0], 1)?, to_pos(&args[1], len)?, 1i64),
    3 => {
      let step_val = match &args[2] {
        Expr::Integer(n) => *n as i64,
        _ => {
          return Err(InterpreterError::EvaluationError(
            "Part assignment: unsupported Span step".into(),
          ));
        }
      };
      (to_pos(&args[0], 1)?, to_pos(&args[1], len)?, step_val)
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "Part assignment: malformed Span".into(),
      ));
    }
  };
  if step == 0 {
    return Err(InterpreterError::EvaluationError(
      "Part assignment: Span step cannot be zero".into(),
    ));
  }
  let mut positions = Vec::new();
  let mut p = start;
  if step > 0 {
    while p <= end {
      if p < 1 || p > len {
        return Err(InterpreterError::EvaluationError(format!(
          "Part::partw: Part {p} of list does not exist."
        )));
      }
      positions.push(p);
      p += step;
    }
  } else {
    while p >= end {
      if p < 1 || p > len {
        return Err(InterpreterError::EvaluationError(format!(
          "Part::partw: Part {p} of list does not exist."
        )));
      }
      positions.push(p);
      p += step;
    }
  }
  Ok(positions)
}

/// Wolfram's renaming of nested scopes: before the locals of a Module or
/// With are substituted into its body, every scoping construct inside the
/// body that mentions one of them — a `Function`, a definition or rule
/// with patterns, an inner Module/With/Block — gets its own variables
/// renamed `x` → `x$`, so a value the variable has outside (a Manipulate
/// control, a Block) cannot leak in: `Module[{a}, Hold[f[t_] = D[a[t], t]]]`
/// is `Hold[f[t$_] = D[a$n[t$], t$]]`. Constructs that mention no local
/// are left as written.
///
/// An inner construct that rebinds a local shadows it: that local is not
/// substituted inside, and when no other local reaches the construct it is
/// left exactly as written (`With[{x = 1}, Hold[f[x_] -> x]]` stays
/// `Hold[f[x_] -> x]`). Since the callers substitute by plain renaming,
/// such shadowing names are hidden under a sentinel spelling here and
/// must be restored with [`restore_shadowed_names`] once the locals have
/// been substituted.
pub(crate) fn shield_nested_scopes(
  expr: &Expr,
  locals: &[String],
) -> (Expr, Vec<String>) {
  let mut shadowed = Vec::new();
  let out = shield_nested_scopes_rec(expr, locals, &mut shadowed);
  shadowed.sort();
  shadowed.dedup();
  (out, shadowed)
}

/// Rename, inside `expr`, the pattern variables of every immediate rule or
/// assignment (`->`, `=`, `^=`) that mentions one of `names` (`x` → `x$`).
///
/// For code run under `Block[{x = …}, …]` that stands in for lexical
/// scoping: Wolfram localizes a Manipulate's controls lexically, so in
/// `Entity["Isotope", x_] -> x` the rule's own `x` shadows the control and
/// its right side stays the bare symbol. Under a Block the right side would
/// evaluate to the control's value instead.
///
/// The same lexical scoping renames the pattern variables of a nested rule
/// or assignment that mentions a control at all (see
/// [`shield_nested_scopes`]): with a control `n`, `f[t_] = g[n, t]` is
/// stored as `f[t$_] = g[n, t$]`, so a value the global `t` happens to hold
/// (a loop counter, say) does not leak into the right side.
///
/// Delayed forms (`:>`, `:=`) and `Function` substitute their variables
/// lexically and need no renaming. Returns None when no rule needed
/// renaming.
pub(crate) fn shield_rules_rebinding(
  expr: &Expr,
  names: &[String],
) -> Option<Expr> {
  let changed = std::cell::Cell::new(false);
  let out = shield_rules_rebinding_rec(expr, names, &changed);
  changed.get().then_some(out)
}

fn shield_rules_rebinding_rec(
  expr: &Expr,
  names: &[String],
  changed: &std::cell::Cell<bool>,
) -> Expr {
  if !mentions_any_symbol(expr, names) {
    return expr.clone();
  }
  // `expr` mentions a control (checked above), so every pattern variable
  // of an eager rule at this node is renamed.
  let rebound = |lhs: &Expr| -> Vec<String> {
    let mut pats = Vec::new();
    collect_pattern_names(lhs, &mut pats);
    pats.sort();
    pats.dedup();
    pats
  };
  let eager_lhs = match expr {
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Rule" | "Set" | "UpSet")
        && args.len() == 2 =>
    {
      Some(&args[0])
    }
    Expr::Rule { pattern, .. } => Some(pattern.as_ref()),
    _ => None,
  };
  let renamed;
  let expr = match eager_lhs.map(rebound) {
    Some(pats) if !pats.is_empty() => {
      let mut e = expr.clone();
      for p in &pats {
        e = rename_scoped_symbol(&e, p, &format!("{p}$"));
      }
      changed.set(true);
      renamed = e;
      &renamed
    }
    _ => expr,
  };
  crate::syntax::map_children(expr, &|c| {
    shield_rules_rebinding_rec(c, names, changed)
  })
}

/// The spelling a shadowing name hides under while the enclosing locals are
/// substituted. The private-use character cannot occur in a parsed symbol.
fn shadow_sentinel(name: &str) -> String {
  format!("{name}\u{F0000}")
}

/// Undo the sentinel spelling [`shield_nested_scopes`] gave to the names
/// that inner scoping constructs bind and that shadow a local.
pub(crate) fn restore_shadowed_names(expr: Expr, shadowed: &[String]) -> Expr {
  shadowed.iter().fold(expr, |e, name| {
    crate::syntax::rename_symbol(&e, &shadow_sentinel(name), name)
  })
}

fn shield_nested_scopes_rec(
  expr: &Expr,
  all_locals: &[String],
  shadowed: &mut Vec<String>,
) -> Expr {
  // Nothing to shield where no local is mentioned; the copy keeps shared
  // lists shared.
  if !mentions_any_symbol(expr, all_locals) {
    return expr.clone();
  }
  // Block scopes dynamically: its variables are the global symbols
  // themselves, so a Module around it never renames them
  // (`Module[{m}, Block[{a}, {a -> m}]]` is `{a -> 1}` for `m = 1`).
  let dynamic =
    matches!(expr, Expr::FunctionCall { name, .. } if name == "Block");
  let bound = if dynamic {
    None
  } else {
    scope_bound_names(expr)
  };
  // Locals the construct rebinds are shadowed inside it: they neither
  // reach it nor get substituted there.
  // A condition in a rule's pattern scopes only the names its own pattern
  // binds: in `g[n_, i_ /; i < n] := …` the test's `n` is not the rule's
  // `n_` but the enclosing local, which therefore still reaches it.
  let leaked: Vec<String> = match rule_lhs(expr) {
    Some(lhs) => {
      let candidates: Vec<String> = bound
        .iter()
        .flatten()
        .filter(|n| all_locals.contains(n))
        .cloned()
        .collect();
      condition_free_names(lhs, &candidates)
    }
    None => Vec::new(),
  };
  let shadowing: Vec<String> = bound
    .iter()
    .flatten()
    .filter(|n| all_locals.contains(n) && !leaked.contains(n))
    .cloned()
    .collect();
  let narrowed: Vec<String>;
  let locals: &[String] = if shadowing.is_empty() {
    all_locals
  } else {
    narrowed = all_locals
      .iter()
      .filter(|n| !shadowing.contains(n))
      .cloned()
      .collect();
    &narrowed
  };
  // An inner Module/With/Block counts as reached only through its body:
  // a local in an initializer is substituted outside the inner scope.
  // A rule or definition is reached through its right side or a condition
  // or test in its pattern — not through a plain left-hand side:
  // `Module[{h}, h[y_] = y]` keeps `y`, `f[y_ /; y > h] := y` renames it.
  let rule_reached = |lhs: &Expr, rhs: &Expr| {
    mentions_any_symbol(rhs, locals) || pattern_tests_mention(lhs, locals)
  };
  let reached = match expr {
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Module" | "With" | "Block")
        && !args.is_empty() =>
    {
      args[1..].iter().any(|a| mentions_any_symbol(a, locals))
    }
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Set"
          | "SetDelayed"
          | "UpSet"
          | "UpSetDelayed"
          | "Rule"
          | "RuleDelayed"
      ) && args.len() == 2 =>
    {
      rule_reached(&args[0], &args[1])
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_reached(pattern, replacement),
    _ => mentions_any_symbol(expr, locals),
  } || !leaked.is_empty();
  if !reached && !shadowing.is_empty() {
    // Only shadowed: leave the construct as written, hiding the shadowing
    // names from the substitution that follows.
    shadowed.extend(shadowing.iter().cloned());
    let hide = |e: &Expr| {
      shadowing.iter().fold(e.clone(), |e, name| {
        crate::syntax::rename_symbol(&e, name, &shadow_sentinel(name))
      })
    };
    // An inner Module/With's initializers belong to the enclosing scope
    // (`With[{x = 5}, With[{x = x + 1}, x]]` reads the outer `x`), so only
    // its declared names and body are hidden; the initializers are still
    // shielded and substituted.
    if let Expr::FunctionCall { name, args } = expr
      && matches!(name.as_str(), "Module" | "With")
      && let Some(Expr::List(vars)) = args.first()
    {
      let new_vars: Vec<Expr> = vars
        .iter()
        .map(|v| match v {
          Expr::FunctionCall {
            name: set,
            args: sa,
          } if (set == "Set" || set == "SetDelayed") && sa.len() == 2 => {
            Expr::FunctionCall {
              name: set.clone(),
              args: vec![
                hide(&sa[0]),
                shield_nested_scopes_rec(&sa[1], all_locals, shadowed),
              ]
              .into(),
            }
          }
          other => hide(other),
        })
        .collect();
      let mut new_args = vec![Expr::List(new_vars.into())];
      new_args.extend(args[1..].iter().map(&hide));
      return Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      };
    }
    return hide(expr);
  }
  if let Some(bound) = bound
    && reached
  {
    let rename_all = |e: &Expr| {
      let mut e = e.clone();
      for name in &bound {
        // A name that already ends in `$` is left alone (`x$1` still
        // becomes `x$1$`).
        // …unless it is itself one of the locals being substituted: an
        // inner binding of the same name must still shadow it.
        if !name.ends_with('$') || all_locals.contains(name) {
          e = rename_scoped_symbol(&e, name, &format!("{name}$"));
        }
      }
      e
    };
    // An inner Module/With/Block's initializers belong to the enclosing
    // scope (`Table[With[{i = i}, …], {i, 4}]` reads the table's `i`), so
    // only the declared names and the body are renamed.
    let renamed = match expr {
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Module" | "With" | "Block")
          && let Some(Expr::List(vars)) = args.first() =>
      {
        let new_vars: Vec<Expr> = vars
          .iter()
          .map(|v| match v {
            Expr::FunctionCall {
              name: set,
              args: sa,
            } if (set == "Set" || set == "SetDelayed") && sa.len() == 2 => {
              Expr::FunctionCall {
                name: set.clone(),
                args: vec![rename_all(&sa[0]), sa[1].clone()].into(),
              }
            }
            other => rename_all(other),
          })
          .collect();
        let mut new_args = vec![Expr::List(new_vars.into())];
        new_args.extend(args[1..].iter().map(&rename_all));
        Expr::FunctionCall {
          name: name.clone(),
          args: new_args.into(),
        }
      }
      _ => rename_all(expr),
    };
    let shadowed_cell = std::cell::RefCell::new(std::mem::take(shadowed));
    let out = crate::syntax::map_children(&renamed, &|c| {
      shield_nested_scopes_rec(c, locals, &mut shadowed_cell.borrow_mut())
    });
    *shadowed = shadowed_cell.into_inner();
    return out;
  }
  let shadowed_cell = std::cell::RefCell::new(std::mem::take(shadowed));
  let out = crate::syntax::map_children(expr, &|c| {
    shield_nested_scopes_rec(c, all_locals, &mut shadowed_cell.borrow_mut())
  });
  *shadowed = shadowed_cell.into_inner();
  out
}

/// The left-hand side of a rule or assignment, or None for anything else.
fn rule_lhs(expr: &Expr) -> Option<&Expr> {
  match expr {
    Expr::FunctionCall { name, args }
      if matches!(
        name.as_str(),
        "Set"
          | "SetDelayed"
          | "UpSet"
          | "UpSetDelayed"
          | "Rule"
          | "RuleDelayed"
      ) && args.len() == 2 =>
    {
      Some(&args[0])
    }
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      Some(pattern.as_ref())
    }
    _ => None,
  }
}

/// Those of `candidates` that a condition (`/;`) inside the pattern `lhs`
/// mentions without its own pattern binding them. A condition scopes only
/// the names of the pattern it guards, so in `f[n_, i_ /; i < n]` the
/// test's `n` is free: it is not the sibling `n_`.
fn condition_free_names(lhs: &Expr, candidates: &[String]) -> Vec<String> {
  fn walk(e: &Expr, candidates: &[String], out: &mut Vec<String>) {
    if let Expr::FunctionCall { name, args } = e
      && name == "Condition"
      && args.len() == 2
    {
      let own = pattern_variable_names(&args[0]);
      for c in candidates {
        if !own.contains(c)
          && !out.contains(c)
          && mentions_any_symbol(&args[1], std::slice::from_ref(c))
        {
          out.push(c.clone());
        }
      }
      walk(&args[0], candidates, out);
      return;
    }
    for child in crate::syntax::expr_children(e) {
      walk(child, candidates, out);
    }
  }
  let mut out = Vec::new();
  if !candidates.is_empty() {
    walk(lhs, candidates, &mut out);
  }
  out
}

/// Rename the variable `old` to `new` in `expr` the way a scoping
/// construct renames the variables of a rule or assignment it reaches:
/// everywhere, except inside a condition in the rule's pattern whose own
/// pattern does not bind `old` (there `old` is free, see
/// [`condition_free_names`]). Anything that is not a rule is renamed
/// throughout.
fn rename_scoped_symbol(expr: &Expr, old: &str, new: &str) -> Expr {
  fn rename_lhs(e: &Expr, old: &str, new: &str) -> Expr {
    if let Expr::FunctionCall { name, args } = e
      && name == "Condition"
      && args.len() == 2
    {
      let binds = pattern_variable_names(&args[0]).iter().any(|n| n == old);
      let test = if binds {
        crate::syntax::rename_symbol(&args[1], old, new)
      } else {
        args[1].clone()
      };
      return Expr::FunctionCall {
        name: name.clone(),
        args: vec![rename_lhs(&args[0], old, new), test].into(),
      };
    }
    let target = [old.to_string()];
    if condition_free_names(e, &target).is_empty() {
      return crate::syntax::rename_symbol(e, old, new);
    }
    // A node holding such a condition: rename the node's own head, then
    // its children one by one.
    let mapped = crate::syntax::map_children(e, &|c| rename_lhs(c, old, new));
    match &mapped {
      Expr::FunctionCall { name, args } if name == old => Expr::FunctionCall {
        name: new.to_string(),
        args: args.clone(),
      },
      _ => mapped,
    }
  }
  let Some(lhs) = rule_lhs(expr) else {
    return crate::syntax::rename_symbol(expr, old, new);
  };
  if condition_free_names(lhs, &[old.to_string()]).is_empty() {
    return crate::syntax::rename_symbol(expr, old, new);
  }
  let lhs = rename_lhs(lhs, old, new);
  match expr {
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: vec![lhs, crate::syntax::rename_symbol(&args[1], old, new)].into(),
    },
    Expr::Rule { replacement, .. } => Expr::Rule {
      pattern: Box::new(lhs),
      replacement: Box::new(crate::syntax::rename_symbol(
        replacement,
        old,
        new,
      )),
    },
    Expr::RuleDelayed { replacement, .. } => Expr::RuleDelayed {
      pattern: Box::new(lhs),
      replacement: Box::new(crate::syntax::rename_symbol(
        replacement,
        old,
        new,
      )),
    },
    _ => crate::syntax::rename_symbol(expr, old, new),
  }
}

/// The variables a scoping construct binds, or None for anything else.
/// Whether a condition (`/;`) or pattern test (`?`) inside the pattern
/// `lhs` mentions one of `locals`.
fn pattern_tests_mention(lhs: &Expr, locals: &[String]) -> bool {
  match lhs {
    Expr::PatternTest { test, .. } => mentions_any_symbol(test, locals),
    Expr::FunctionCall { name, args }
      if (name == "Condition" || name == "PatternTest") && args.len() == 2 =>
    {
      mentions_any_symbol(&args[1], locals)
        || pattern_tests_mention(&args[0], locals)
    }
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| pattern_tests_mention(a, locals))
    }
    Expr::List(items) => items.iter().any(|a| pattern_tests_mention(a, locals)),
    Expr::BinaryOp { left, right, .. } => {
      pattern_tests_mention(left, locals)
        || pattern_tests_mention(right, locals)
    }
    _ => false,
  }
}

fn scope_bound_names(expr: &Expr) -> Option<Vec<String>> {
  let mut names = Vec::new();
  match expr {
    Expr::NamedFunction { params, .. } => names.extend(params.iter().cloned()),
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      collect_pattern_names(pattern, &mut names);
    }
    Expr::FunctionCall { name, args } if args.len() >= 2 => match name.as_str()
    {
      "Function" => match &args[0] {
        // `Function[Null, body]` names no variable (its slots are `#`).
        Expr::Identifier(x) if x == "Null" => return None,
        Expr::Identifier(x) => names.push(x.clone()),
        Expr::List(xs) => names.extend(xs.iter().filter_map(|x| match x {
          Expr::Identifier(n) => Some(n.clone()),
          _ => None,
        })),
        _ => return None,
      },
      "Set" | "SetDelayed" | "UpSet" | "UpSetDelayed" | "Rule"
      | "RuleDelayed" => {
        collect_pattern_names(&args[0], &mut names);
      }
      "Module" | "With" | "Block" => {
        let Expr::List(vars) = &args[0] else {
          return None;
        };
        for v in vars {
          match v {
            Expr::Identifier(n) | Expr::Constant(n) => names.push(n.clone()),
            Expr::FunctionCall { name, args }
              if (name == "Set" || name == "SetDelayed")
                && !args.is_empty() =>
            {
              if let Expr::Identifier(n) | Expr::Constant(n) = &args[0] {
                names.push(n.clone());
              }
            }
            _ => {}
          }
        }
      }
      _ => return None,
    },
    _ => return None,
  }
  names.dedup();
  (!names.is_empty()).then_some(names)
}

/// Every pattern variable name (`x` of `x_`) anywhere in `expr`.
pub fn pattern_variable_names(expr: &Expr) -> Vec<String> {
  let mut out = Vec::new();
  collect_pattern_names(expr, &mut out);
  out
}

fn collect_pattern_names(expr: &Expr, out: &mut Vec<String>) {
  match expr {
    Expr::Pattern { name, .. }
    | Expr::PatternTest { name, .. }
    | Expr::PatternOptional { name, .. }
      if !name.is_empty() =>
    {
      if !out.contains(name) {
        out.push(name.clone());
      }
    }
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      if let Expr::Identifier(n) = &args[0]
        && !out.contains(n)
      {
        out.push(n.clone());
      }
      collect_pattern_names(&args[1], out);
    }
    // A pattern as the head (`h_[___]`, `h_Symbol[x_]`) is stored in the
    // call's name; its variable is the part before the first `_`.
    Expr::FunctionCall { name, args }
      if name.find('_').is_some_and(|i| i > 0) =>
    {
      let var = &name[..name.find('_').unwrap()];
      if !out.iter().any(|n| n == var) {
        out.push(var.to_string());
      }
      for arg in args {
        collect_pattern_names(arg, out);
      }
    }
    _ => {
      for child in crate::syntax::expr_children(expr) {
        collect_pattern_names(child, out);
      }
    }
  }
}

fn mentions_any_symbol(expr: &Expr, names: &[String]) -> bool {
  match expr {
    Expr::List(items) if crate::evaluator::is_shared_inert_list(items) => false,
    Expr::Identifier(n) | Expr::Constant(n) => names.contains(n),
    Expr::FunctionCall { name, .. } if names.contains(name) => true,
    _ => crate::syntax::expr_children(expr)
      .into_iter()
      .any(|c| mentions_any_symbol(c, names)),
  }
}
