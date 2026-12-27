//! `Enclose` and the `Confirm*` family — Wolfram's structured error handling.
//!
//! A `Confirm*` that is not satisfied throws its `Failure[…]` object to the
//! nearest enclosing `Enclose`, which returns it (or hands it to a handler).
//! The throw rides on the ordinary `Throw`/`Catch` machinery under a reserved
//! tag, so an unrelated user `Catch` cannot intercept it.

use super::*;
use std::cell::Cell;

thread_local! {
  /// How many `Enclose` calls are currently evaluating on this thread. A
  /// `Confirm*` with none around it has nowhere to throw to and reports
  /// `::confirmnotag` instead.
  static ENCLOSE_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// The reserved tag a confirmation failure is thrown with. The backtick-free
/// name cannot be typed as a symbol, so no user `Catch` can name it.
const CONFIRMATION_TAG: &str = "System`Private`ConfirmationFailure";

pub fn inside_enclose() -> bool {
  ENCLOSE_DEPTH.with(std::cell::Cell::get) > 0
}

/// Runs `body` with the `Enclose` depth raised, restoring it even when the
/// body throws.
pub fn with_enclose_scope<T>(body: impl FnOnce() -> T) -> T {
  ENCLOSE_DEPTH.with(|d| d.set(d.get() + 1));
  let result = body();
  ENCLOSE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
  result
}

fn failure(tag: &str, pairs: Vec<(&str, Expr)>) -> Expr {
  let assoc = Expr::Association(
    pairs.into_iter().map(|(k, v)| (str_expr(k), v)).collect(),
  );
  call("Failure", vec![str_expr(tag), assoc])
}

/// The `Failure[…]` a `Confirm*` throws, carrying the same keys wolframscript
/// puts there so `Enclose[…, "prop"]` and `f["prop"]` see the same data.
fn confirmation_failure(
  kind: &str,
  template: &str,
  parameters: Vec<Expr>,
  expression: Expr,
  information: Expr,
  extra: Vec<(&str, Expr)>,
) -> Expr {
  let mut pairs = vec![
    ("MessageTemplate", str_expr(template)),
    ("MessageParameters", Expr::List(parameters.into())),
    ("ConfirmationType", str_expr(kind)),
    ("Expression", expression),
    ("Information", information),
  ];
  pairs.extend(extra);
  failure("ConfirmationFailed", pairs)
}

/// The failure a `Confirm*` returns when it is evaluated outside any
/// `Enclose`: wolframscript reports `::confirmnotag` and hands back a failure
/// describing the call rather than throwing.
pub fn no_enclose_failure(name: &str, held_call: Expr) -> Expr {
  crate::emit_message(&format!(
    "{name}::confirmnotag: {name} has no tag or surrounding Enclose."
  ));
  failure(
    "confirmnotag",
    vec![
      (
        "MessageTemplate",
        call("MessageName", vec![id_expr(name), str_expr("confirmnotag")]),
      ),
      ("MessageParameters", Expr::List(vec![id_expr(name)].into())),
      ("HeldInput", call1("Hold", held_call)),
    ],
  )
}

/// Values `Confirm` treats as failures.
pub fn is_failure_value(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) if s == "$Failed" || s == "$Aborted")
    || matches!(e, Expr::FunctionCall { name, .. }
      if name == "Failure" || name == "Missing")
}

/// Throwing form: the value on success, or an `Err` carrying the failure to
/// the enclosing `Enclose`.
pub fn throw_failure(f: Expr) -> InterpreterError {
  InterpreterError::ThrowValue(
    Box::new(f),
    Some(Box::new(id_expr(CONFIRMATION_TAG))),
  )
}

/// Whether a held expression mentions one of the `Confirm*` functions.
pub fn contains_confirmation(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, .. } if name.starts_with("Confirm"))
    || crate::syntax::expr_children(expr)
      .into_iter()
      .any(contains_confirmation)
}

/// True when a caught `Throw` is one of ours.
pub fn is_confirmation_throw(tag: &Option<Box<Expr>>) -> bool {
  matches!(tag.as_deref(), Some(Expr::Identifier(s)) if s == CONFIRMATION_TAG)
}

/// `Confirm[expr]` / `Confirm[expr, info]`.
pub fn confirm_failure(value: &Expr, information: Expr) -> Expr {
  let has_info = !matches!(&information, Expr::Identifier(s) if s == "Null");
  let (template, parameters) = if has_info {
    (expr_to_output(&information), Vec::new())
  } else {
    ("`` encountered.".to_string(), vec![value.clone()])
  };
  confirmation_failure(
    "Confirm",
    &template,
    parameters,
    value.clone(),
    information,
    Vec::new(),
  )
}

/// `ConfirmBy[expr, f]`.
pub fn confirm_by_failure(value: &Expr, f: &Expr, information: Expr) -> Expr {
  confirmation_failure(
    "ConfirmBy",
    "``[``] did not return True.",
    vec![f.clone(), value.clone()],
    value.clone(),
    information,
    vec![("Function", f.clone())],
  )
}

/// `ConfirmMatch[expr, patt]`.
pub fn confirm_match_failure(
  value: &Expr,
  pattern: &Expr,
  information: Expr,
) -> Expr {
  confirmation_failure(
    "ConfirmMatch",
    "`` does not match ``.",
    vec![value.clone(), pattern.clone()],
    value.clone(),
    information,
    vec![("Pattern", pattern.clone())],
  )
}

/// `ConfirmAssert[test]` — the held test rides along so the failure can show
/// what was asserted.
pub fn confirm_assert_failure(
  held: &Expr,
  evaluated: &Expr,
  information: Expr,
) -> Expr {
  let delayed = |key: &str, value: Expr| Expr::RuleDelayed {
    pattern: Box::new(str_expr(key)),
    replacement: Box::new(value),
  };
  failure(
    "ConfirmationFailed",
    vec![
      ("MessageTemplate", str_expr("Assertion `` failed.")),
      (
        "MessageParameters",
        delayed(
          "MessageParameters",
          Expr::List(vec![call1("HoldForm", held.clone())].into()),
        ),
      ),
      ("ConfirmationType", str_expr("ConfirmAssert")),
      ("Expression", delayed("Expression", evaluated.clone())),
      ("Information", information),
      ("Test", delayed("Test", evaluated.clone())),
      ("HeldTest", call1("Hold", held.clone())),
    ],
  )
}

/// `Failure[tag, assoc]["prop"]` — the tag, the formatted message, the
/// standard property list, or any key stored in the association.
pub fn failure_property(args: &[Expr], property: &str) -> Option<Expr> {
  let [tag, Expr::Association(pairs)] = args else {
    return None;
  };
  let lookup = |key: &str| -> Option<Expr> {
    pairs
      .iter()
      .find(|(k, _)| matches!(k, Expr::String(s) if s == key))
      .map(|(_, v)| v.clone())
  };
  match property {
    "Tag" => Some(tag.clone()),
    // Everything the failure can answer: the properties every failure has,
    // plus whatever keys its own association carries, sorted.
    "Properties" => {
      let mut names: Vec<String> = [
        "HeldMessageTemplate",
        "Message",
        "MessageName",
        "MessageTemplate",
        "StyledMessage",
        "Tag",
      ]
      .iter()
      .map(std::string::ToString::to_string)
      .collect();
      for (k, _) in pairs {
        if let Expr::String(key) = k
          && !names.contains(key)
        {
          names.push(key.clone());
        }
      }
      names.sort();
      Some(Expr::List(
        names.iter().map(|p| str_expr(p)).collect::<Vec<_>>().into(),
      ))
    }
    "Message" => {
      let template = match lookup("MessageTemplate") {
        Some(Expr::String(ref s)) => s.clone(),
        _ => {
          return Some(call(
            "Missing",
            vec![str_expr("NotAvailable"), str_expr(property)],
          ));
        }
      };
      let parameters = match lookup("MessageParameters") {
        Some(Expr::List(ref items)) => items.to_vec(),
        _ => Vec::new(),
      };
      Some(Expr::String(fill_template(&template, &parameters)))
    }
    _ => Some(lookup(property).unwrap_or_else(|| {
      call(
        "Missing",
        vec![str_expr("NotAvailable"), str_expr(property)],
      )
    })),
  }
}

/// Substitute the ``` `` ``` slots of a message template with the parameters,
/// in order. A template with more slots than parameters leaves the extras.
fn fill_template(template: &str, parameters: &[Expr]) -> String {
  let mut out = String::with_capacity(template.len());
  let mut rest = template;
  let mut next = parameters.iter();
  while let Some(at) = rest.find("``") {
    out.push_str(&rest[..at]);
    match next.next() {
      Some(p) => out.push_str(&expr_to_output(p)),
      None => out.push_str("``"),
    }
    rest = &rest[at + 2..];
  }
  out.push_str(rest);
  out
}

// ---------------------------------------------------------------------------
// Success, Exception
// ---------------------------------------------------------------------------

/// `Success[tag, assoc]["prop"]` — a plain lookup in the association. Unlike
/// `Failure`, `Success` has no computed properties at all: `"Tag"` and
/// `"Message"` are absent keys unless the association happens to hold them,
/// and a missing key reports `KeyAbsent` rather than `NotAvailable`.
pub fn success_property(args: &[Expr], property: &str) -> Option<Expr> {
  let [_tag, Expr::Association(pairs)] = args else {
    return None;
  };
  // "Properties" lists the association's own keys, in the order written.
  if property == "Properties" {
    return Some(Expr::List(
      pairs
        .iter()
        .filter_map(|(k, _)| match k {
          Expr::String(s) => Some(str_expr(s)),
          _ => None,
        })
        .collect::<Vec<_>>()
        .into(),
    ));
  }
  Some(
    pairs
      .iter()
      .find(|(k, _)| matches!(k, Expr::String(s) if s == property))
      .map_or_else(
        || call("Missing", vec![str_expr("KeyAbsent"), str_expr(property)]),
        |(_, v)| v.clone(),
      ),
  )
}

/// `Exception[tags, assoc]["prop"]` — like `Success` a lookup, but an absent
/// key reports `NotAvailable`, as `Failure` does.
pub fn exception_property(args: &[Expr], property: &str) -> Option<Expr> {
  let [_tags, Expr::Association(pairs)] = args else {
    return None;
  };
  Some(
    pairs
      .iter()
      .find(|(k, _)| matches!(k, Expr::String(s) if s == property))
      .map_or_else(
        || {
          call(
            "Missing",
            vec![str_expr("NotAvailable"), str_expr(property)],
          )
        },
        |(_, v)| v.clone(),
      ),
  )
}

/// A usable exception tag: a string or a symbol. Anything else has to go
/// through the untagged-exception path.
fn is_exception_tag(e: &Expr) -> bool {
  matches!(e, Expr::String(_) | Expr::Identifier(_))
}

/// True for an already-canonical `Exception[{tags…}, <|…|>]`.
fn is_canonical_exception(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if name == "Exception"
      && args.len() == 2
      && matches!(&args[0], Expr::List(_))
      && matches!(&args[1], Expr::Association(_)))
}

fn exception_object(tags: Vec<Expr>, payload: Option<Expr>) -> Expr {
  let mut pairs: Vec<(Expr, Expr)> = Vec::new();
  if let Some(p) = payload {
    pairs.push((str_expr("ExceptionPayload"), p));
  }
  pairs.push((str_expr("ExceptionValidated"), id_expr("True")));
  pairs.push((str_expr("ExceptionSystemVersion"), str_expr("1")));
  call(
    "Exception",
    vec![Expr::List(tags.into()), Expr::Association(pairs)],
  )
}

/// The exception wolframscript builds when the specification is not a tag:
/// a fully-formed `ErrorHandlingException` describing the refusal.
fn untagged_exception(spec: &Expr) -> Expr {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "Exception::untagged: The construction of the untagged exception from \
     general expression ",
    spec,
    " is not supported. Please provide some exception \
     tag.",
  ));
  let pairs: Vec<(Expr, Expr)> = vec![
    (str_expr("ErrorType"), str_expr("UnttaggedExceptionPayload")),
    (
      str_expr("ExceptionFailureTag"),
      str_expr("ErrorHandlingError"),
    ),
    (str_expr("FailingFunction"), id_expr("Exception")),
    (str_expr("FailingPayload"), spec.clone()),
    // A delayed entry: the association convention is to store the value as
    // a RuleDelayed keyed by itself, which is what renders as `:>`.
    (
      str_expr("MessageTemplate"),
      rule_delayed_expr(
        str_expr("MessageTemplate"),
        call(
          "MessageName",
          vec![id_expr("Exception"), str_expr("untagged")],
        ),
      ),
    ),
    (
      str_expr("MessageParameters"),
      Expr::List(vec![spec.clone()].into()),
    ),
    (str_expr("ExceptionValidated"), id_expr("True")),
    (str_expr("ExceptionSystemVersion"), str_expr("1")),
  ];
  call(
    "Exception",
    vec![
      Expr::List(vec![str_expr("ErrorHandlingException")].into()),
      Expr::Association(pairs),
    ],
  )
}

/// `Exception[spec]` / `Exception[spec, payload]` — canonicalize to
/// `Exception[{tags…}, <|…|>]`. Re-wrapping an exception is a no-op.
pub fn exception_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // wolframscript echoes a bare `Exception[]` without complaining.
  if args.is_empty() {
    return Ok(unevaluated("Exception", args));
  }
  if args.len() == 1 && is_canonical_exception(&args[0]) {
    return Ok(args[0].clone());
  }
  let spec = &args[0];
  let tags: Option<Vec<Expr>> = match spec {
    Expr::List(items) if items.iter().all(is_exception_tag) => {
      Some(items.to_vec())
    }
    e if is_exception_tag(e) => Some(vec![e.clone()]),
    _ => None,
  };
  let Some(tags) = tags else {
    return Ok(untagged_exception(spec));
  };
  Ok(exception_object(tags, args.get(1).cloned()))
}

/// `ExceptionQ[expr]` — True for a canonical exception. `ExceptionQ[expr, t]`
/// additionally requires `t` to be one of its tags.
pub fn exception_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let mut ok = is_canonical_exception(&args[0]);
  // Asking whether something that is no exception has a type: Wolfram
  // reports the type (whatever it is) as invalid.
  if !ok && args.len() == 2 {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ExceptionQ::invpars: Symbol, string, or a (mixed) list of symbols and \
       strings expected as the second (optional) argument, instead got ",
      &args[1],
      ".",
    ));
    return Ok(unevaluated("ExceptionQ", args));
  }
  if ok && args.len() == 2 {
    let Expr::FunctionCall { args: eargs, .. } = &args[0] else {
      unreachable!("checked by is_canonical_exception")
    };
    let Expr::List(tags) = &eargs[0] else {
      unreachable!("checked by is_canonical_exception")
    };
    ok = tags
      .iter()
      .any(|t| expr_to_string(t) == expr_to_string(&args[1]));
  }
  Ok(bool_expr(ok))
}

/// `ExceptionTypes[]` — the registry of exception types, which starts empty
/// and has no registration interface yet, so it is always empty.
pub fn exception_types_ast(_args: &[Expr]) -> Result<Expr, InterpreterError> {
  Ok(Expr::List(Vec::new().into()))
}

/// `ExceptionTypeRegisteredQ[sym]` — nothing is registered, so always False.
pub fn exception_type_registered_q_ast(
  _args: &[Expr],
) -> Result<Expr, InterpreterError> {
  Ok(bool_expr(false))
}
