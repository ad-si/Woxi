//! AST-native string functions.
//!
//! These functions work directly with `Expr` AST nodes, avoiding string round-trips.

use super::*;
use crate::functions::regex_engine::{
  Captures, Error as RegexError, WoxiRegex,
};
use crate::syntax::MessagePiece;
use num_bigint::Sign;
use std::cell::RefCell;
use std::collections::HashMap;

thread_local! {
  // Compiled-regex cache so tight loops calling `StringCases` /
  // `StringSplit` / `StringReplace` etc. with the same pattern don't pay
  // regex compilation cost on every iteration. `WoxiRegex` clones are
  // cheap (the compiled state is Arc'd internally) so the cache value type
  // is just the compiled regex. Capped to bound memory; on overflow we drop the
  // entire cache rather than maintain an LRU — the workloads we care
  // about reuse a handful of patterns at a time.
  static REGEX_CACHE: RefCell<HashMap<String, WoxiRegex>> =
    RefCell::new(HashMap::new());
}

/// Return a compiled regex for `pat`, reusing a cached copy when one
/// exists. Identical pattern strings always produce identical compiled
/// regexes, so caching is observationally indistinguishable from
/// recompiling — only faster.
fn compile_regex(pat: &str) -> Result<WoxiRegex, RegexError> {
  REGEX_CACHE.with(|c| {
    if let Some(re) = c.borrow().get(pat) {
      return Ok(re.clone());
    }
    let re = WoxiRegex::new(&relax_redundant_escapes(pat))?;
    let mut cache = c.borrow_mut();
    if cache.len() >= 256 {
      cache.clear();
    }
    cache.insert(pat.to_string(), re.clone());
    Ok(re)
  })
}

/// Drop backslashes that escape a character needing no escape.
///
/// The Wolfram Language's `RegularExpression` is PCRE, where a backslash
/// before any non-word character simply means that character — `\<`, `\!`
/// and `\-` are all just themselves, and real-world patterns escape
/// liberally (`"\\<\\!\\-\\-([^\\!|\\<|\\>]*)\\>"` for an HTML comment).
/// Rust's regex crate rejects those escapes instead, so strip the backslash
/// where it carries no meaning and keep it where it does: before an
/// alphanumeric (`\d`, `\b`, `\Q`) or a genuine metacharacter.
fn relax_redundant_escapes(pat: &str) -> String {
  const MEANINGFUL: &str = "\\.^$*+?()[]{}|-";
  let mut out = String::with_capacity(pat.len());
  let mut chars = pat.chars();
  while let Some(ch) = chars.next() {
    if ch != '\\' {
      out.push(ch);
      continue;
    }
    match chars.next() {
      None => out.push(ch),
      Some(next)
        if next.is_ascii_alphanumeric()
          || next == '_'
          || MEANINGFUL.contains(next) =>
      {
        out.push(ch);
        out.push(next);
      }
      // A backslash before anything else is redundant in PCRE; Rust's
      // regex would reject it, so pass the character through alone.
      Some(next) => out.push(next),
    }
  }
  out
}

/// Helper to extract a string from an Expr
fn expr_to_str(expr: &Expr) -> std::string::String {
  match expr {
    Expr::String(s) => s.clone(),
    Expr::Identifier(s) => s.clone(),
    Expr::Integer(n) => n.to_string(),
    Expr::BigInteger(n) => n.to_string(),
    Expr::Real(f) => crate::syntax::format_real(*f),
    _ => {
      // Try to get string representation
      let s = expr_to_string(expr);
      // If it's a quoted string, strip the quotes
      if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        s[1..s.len() - 1].to_string()
      } else {
        s
      }
    }
  }
}

/// Helper to get integer from Expr
fn expr_to_int(expr: &Expr) -> Result<i128, InterpreterError> {
  match expr {
    Expr::Integer(n) => Ok(*n),
    Expr::BigInteger(n) => {
      use num_traits::ToPrimitive;
      n.to_i128().ok_or_else(|| {
        InterpreterError::EvaluationError(
          "Integer too large for this operation".into(),
        )
      })
    }
    Expr::Real(f) if f.fract() == 0.0 => Ok(*f as i128),
    _ => Err(InterpreterError::EvaluationError(
      "Expected integer argument".into(),
    )),
  }
}

/// StringLength[s] - returns the length of a string
pub fn string_length_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "StringLength expects exactly 1 argument".into(),
    ));
  }
  // StringLength threads over lists of strings.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|e| string_length_ast(std::slice::from_ref(e)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  if let Expr::String(s) = &args[0] {
    return Ok(Expr::Integer(s.chars().count() as i128));
  }
  // Non-string argument: emit message and return unevaluated (matches wolframscript).
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "StringLength::string: String expected at position 1 in ",
    &unevaluated("StringLength", args),
    ".",
  ));
  Ok(unevaluated("StringLength", args))
}

/// StringTake[s, n] - first n chars; StringTake[s, -n] - last n chars;
/// StringTake[s, {m, n}] - chars m through n; StringTake[s, {n}] - nth char
/// Emit StringTake::take / StringDrop::drop for an invalid position range.
fn string_take_drop_message(fname: &str, from: i128, to: i128, s: &str) {
  let (tag, verb) = if fname == "StringTake" {
    ("take", "take")
  } else {
    ("drop", "drop")
  };
  crate::emit_message(&crate::syntax::lay_out_quoted(
    format!(
      "{fname}::{tag}: Cannot {verb} positions {from} through {to} in \"{s}\"."
    ),
    s,
  ));
}

/// Emit the `<fname>::seqs: Sequence specification … expected at position 2`
/// message, rendering the call in OutputForm.
fn emit_seqs(fname: &str, args: &[Expr]) {
  crate::emit_message(&crate::syntax::format_message_pieces(&[
    crate::syntax::MessagePiece::Text(format!(
      "{fname}::seqs: Sequence specification (+n, -n, {{+n}}, {{-n}}, {{m, n}} or {{m, n, s}}) expected at position 2 in "
    )),
    crate::syntax::MessagePiece::Expr(&unevaluated(fname, args)),
    crate::syntax::MessagePiece::Text(".".to_string()),
  ]));
}

fn emit_ambgsntx(fname: &str) {
  crate::emit_message(&format!(
    "{fname}::ambgsntx: Warning: interpreting list of integers as a list of \
     sequence specifications."
  ));
}

/// True for a specification that cannot be a span at all: four or more
/// entries, every one an integer.
fn is_ambiguous_int_list(spec: &Expr) -> bool {
  matches!(spec, Expr::List(elems)
  if elems.len() >= 4
    && elems.iter().all(|e| {
      crate::functions::list_helpers_ast::expr_to_i128(e).is_some()
    }))
}

/// Re-read a list of integers as a list of independent sequence
/// specifications: `StringTake[s, {n1, n2, …}]` is
/// `{StringTake[s, n1], StringTake[s, n2], …}`. Each element keeps its own
/// out-of-range reporting, so a bad one is left unevaluated in place.
fn list_of_specs(
  fname: &str,
  subject: &Expr,
  elems: &crate::expr_list::ExprList,
  warn: bool,
) -> Result<Expr, InterpreterError> {
  if warn {
    emit_ambgsntx(fname);
  }
  let results: Result<Vec<Expr>, InterpreterError> = elems
    .iter()
    .map(|e| take_drop_once(fname, &[subject.clone(), e.clone()]))
    .collect();
  Ok(Expr::List(results?.into()))
}

/// Emit the `<fname>::strse: A string or list of strings is expected at
/// position 1 in <call>.` message, rendering the call in OutputForm.
fn emit_strse(fname: &str, args: &[Expr]) {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!(
      "{fname}::strse: A string or list of strings is expected at position 1 in "
    ),
    &with_written_patterns(fname, args),
    ".",
  ));
}

/// `nonopt` for the pattern of a string operator beyond its one argument.
pub(crate) fn emit_operator_options(fname: &str, args: &[Expr]) {
  let shown = with_written_patterns(fname, args);
  let Expr::FunctionCall { args: written, .. } = &shown else {
    return;
  };
  crate::emit_message(&crate::syntax::format_message_slots(
    &format!(
      "{fname}::nonopt: Options expected (instead of {{}}) beyond position 1 \
       in {{}}. An option must be a rule or a list of rules."
    ),
    &[&written[1], &shown],
  ));
}

/// The call as messages show it, with string patterns written `a~~_`.
fn with_written_patterns(name: &str, args: &[Expr]) -> Expr {
  unevaluated(
    name,
    &args
      .iter()
      .map(|a| match a {
        Expr::FunctionCall { name, .. } if name == "StringExpression" => {
          Expr::Raw(string_pattern_message_form(a))
        }
        other => other.clone(),
      })
      .collect::<Vec<_>>(),
  )
}

/// Is `e` a valid string subject: a string, or a list whose elements are all
/// strings? (An empty list counts as valid.)
fn is_string_subject(e: &Expr) -> bool {
  match e {
    Expr::String(_) => true,
    Expr::List(items) => items.iter().all(|i| matches!(i, Expr::String(_))),
    _ => false,
  }
}

/// What a `String*` function accepts as its first argument.
enum StringSubject {
  /// A string or a list of strings (the function threads over the list).
  Threaded,
  /// A single string only.
  Single,
  /// A list (of anything) — `StringRiffle`.
  ListOfParts,
}

/// The first-argument requirement of `name` when called with `argc` arguments,
/// for the functions that must refuse a non-string subject. `None` means the
/// call is not one of those (an operator form, say) and is left alone.
fn string_subject_kind(name: &str, argc: usize) -> Option<StringSubject> {
  use StringSubject::{ListOfParts, Single, Threaded};
  Some(match name {
    "StringCases" | "StringCount" | "StringDelete" | "StringPadLeft"
    | "StringPadRight" | "StringPart" | "StringPosition"
    | "StringReplaceList" | "StringReplace" | "StringSplit"
      if argc >= 2 =>
    {
      Threaded
    }
    "StringFreeQ" | "StringMatchQ" | "StringStartsQ" | "StringEndsQ"
    | "StringContainsQ"
      if (2..=3).contains(&argc) =>
    {
      Threaded
    }
    "StringInsert" if argc == 3 => Threaded,
    "StringTakeDrop" if argc == 2 => Threaded,
    "StringTrim" if (1..=2).contains(&argc) => Threaded,
    "Capitalize" if (1..=2).contains(&argc) => Threaded,
    "Decapitalize" if argc == 1 => Threaded,
    "StringRotateLeft" | "StringRotateRight" if (1..=2).contains(&argc) => {
      Single
    }
    "StringReplacePart" if argc == 3 => Single,
    "StringPartition" if (2..=3).contains(&argc) => Single,
    "StringRepeat" if argc >= 2 => Single,
    "StringToByteArray" if argc == 1 => Single,
    "StringRiffle" if argc >= 1 => ListOfParts,
    _ => return None,
  })
}

/// Refuse a first argument that is not a string subject, the way
/// wolframscript does, instead of silently coercing it to its printed form
/// (`StringDelete[foo, "a"]` must not return `"foo"`). Returns the
/// unevaluated call after emitting the message, or `None` when the argument
/// is acceptable.
pub fn guard_string_subject(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  let kind = string_subject_kind(name, args.len())?;
  let first = args.first()?;
  // StringPart reports a specification that is no position at all
  // (`1 + I`) before it looks at the subject.
  if name == "StringPart"
    && args.len() == 2
    && !matches!(
      &args[1],
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::List(_)
    )
    && !matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Span")
  {
    return None;
  }
  let (ok, message) = match kind {
    StringSubject::Threaded => (
      is_string_subject(first),
      "strse: A string or list of strings is expected at position 1",
    ),
    StringSubject::Single => (
      matches!(first, Expr::String(_)),
      "string: String expected at position 1",
    ),
    StringSubject::ListOfParts => (
      matches!(first, Expr::List(_)),
      "list: List expected at position 1",
    ),
  };
  if ok {
    return None;
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{name}::{message} in "),
    &with_written_patterns(name, args),
    ".",
  ));
  Some(Ok(unevaluated(name, args)))
}

/// Whether `name` takes a string pattern (or rules of them) as its second
/// argument.
fn takes_string_pattern(name: &str) -> bool {
  matches!(
    name,
    "StringMatchQ"
      | "StringCases"
      | "StringCount"
      | "StringPosition"
      | "StringSplit"
      | "StringFreeQ"
      | "StringContainsQ"
      | "StringStartsQ"
      | "StringEndsQ"
      | "StringDelete"
      | "StringReplace"
      | "StringReplaceList"
      | "StringTrim"
  )
}

/// Whether a `PatternTest` test is one the regular expressions know as a
/// character class.
fn is_character_class_test(test: &Expr) -> bool {
  match test {
    Expr::Identifier(t) => matches!(
      t.as_str(),
      "LetterQ" | "DigitQ" | "UpperCaseQ" | "LowerCaseQ"
    ),
    // What `resolve_character_tests` makes of any other test.
    Expr::FunctionCall { name, args } if name == "StringMatchQ" => {
      matches!(args.as_slice(), [Expr::FunctionCall { name, args }]
        if name == "RegularExpression"
          && matches!(args.as_slice(), [Expr::String(class)]
            if class.starts_with("(?-i:[") || class == "[^\\s\\S]"))
    }
    _ => false,
  }
}

/// A string-pattern call with every test that is no known character class
/// (`_?(# == "a" &)`) decided. A test applies to one character at a time,
/// so it stands for the class of the subject's characters that pass it.
/// `None` when the pattern holds no such test.
pub fn resolve_character_tests(
  name: &str,
  args: &[Expr],
) -> Result<Option<Vec<Expr>>, InterpreterError> {
  fn has_test(e: &Expr) -> bool {
    match e {
      Expr::PatternTest {
        head: None, test, ..
      } => !is_character_class_test(test),
      Expr::FunctionCall { name, .. } if name == "PatternTest" => true,
      Expr::FunctionCall { args, .. } => args.iter().any(has_test),
      Expr::List(items) => items.iter().any(has_test),
      Expr::BinaryOp { left, right, .. } => has_test(left) || has_test(right),
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        has_test(pattern)
      }
      _ => false,
    }
  }
  fn characters(e: &Expr, out: &mut Vec<char>) {
    match e {
      Expr::String(s) => out.extend(s.chars()),
      Expr::List(items) => items.iter().for_each(|i| characters(i, out)),
      _ => {}
    }
  }
  fn passes(test: &Expr, c: char) -> Result<bool, InterpreterError> {
    let test = crate::evaluator::evaluate_expr_to_expr(test)?;
    let passed = crate::functions::list_helpers_ast::apply_func_ast(
      &test,
      &Expr::String(c.to_string()),
    )?;
    Ok(matches!(&passed, Expr::Identifier(t) if t == "True"))
  }
  /// The blank `name_` (`name__`, …) over the given characters.
  fn blank_over(name: &str, blank_type: u8, chars: &[char]) -> Expr {
    // Letter case is the test's business, not that of IgnoreCase.
    let class = if chars.is_empty() {
      "[^\\s\\S]".to_string()
    } else {
      let mut class = String::new();
      for c in chars {
        class.push_str(&format!("\\x{{{:X}}}", *c as u32));
      }
      format!("(?-i:[{class}])")
    };
    Expr::PatternTest {
      name: name.to_string(),
      head: None,
      blank_type,
      test: Box::new(call1(
        "StringMatchQ",
        call1("RegularExpression", Expr::String(class)),
      )),
    }
  }
  /// `inner ? test` for a pattern other than a blank: alternatives are
  /// tested one by one, a literal character by character.
  fn resolve_tested(
    inner: &Expr,
    test: &Expr,
    chars: &[char],
  ) -> Result<Expr, InterpreterError> {
    let each = |items: &[Expr]| {
      items
        .iter()
        .map(|i| resolve_tested(i, test, chars))
        .collect::<Result<Vec<_>, _>>()
    };
    Ok(match inner {
      Expr::String(s) => {
        for c in s.chars() {
          if !passes(test, c)? {
            return Ok(blank_over("", 1, &[]));
          }
        }
        inner.clone()
      }
      Expr::List(items) => Expr::List(each(items)?.into()),
      Expr::FunctionCall { name, args } if name == "Alternatives" => {
        call(name, each(args)?)
      }
      Expr::BinaryOp {
        op: BinaryOperator::Alternatives,
        left,
        right,
      } => Expr::BinaryOp {
        op: BinaryOperator::Alternatives,
        left: Box::new(resolve_tested(left, test, chars)?),
        right: Box::new(resolve_tested(right, test, chars)?),
      },
      Expr::Identifier(_) => {
        let mut kept = Vec::new();
        for &c in chars {
          let matched =
            string_match_q_ast(&[Expr::String(c.to_string()), inner.clone()])?;
          if matches!(&matched, Expr::Identifier(t) if t == "True")
            && passes(test, c)?
          {
            kept.push(c);
          }
        }
        blank_over("", 1, &kept)
      }
      other => call("PatternTest", vec![other.clone(), test.clone()]),
    })
  }
  fn resolve(e: &Expr, chars: &[char]) -> Result<Expr, InterpreterError> {
    let all = |items: &[Expr]| {
      items
        .iter()
        .map(|i| resolve(i, chars))
        .collect::<Result<Vec<_>, _>>()
    };
    Ok(match e {
      Expr::PatternTest {
        name,
        head: None,
        blank_type,
        test,
      } if !is_character_class_test(test) => {
        let mut kept = Vec::new();
        for &c in chars {
          if passes(test, c)? {
            kept.push(c);
          }
        }
        blank_over(name, *blank_type, &kept)
      }
      Expr::FunctionCall { name, args }
        if name == "PatternTest" && args.len() == 2 =>
      {
        resolve_tested(&args[0], &args[1], chars)?
      }
      Expr::FunctionCall { name, args } => call(name, all(args)?),
      Expr::List(items) => Expr::List(all(items)?.into()),
      Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
        op: *op,
        left: Box::new(resolve(left, chars)?),
        right: Box::new(resolve(right, chars)?),
      },
      Expr::Rule {
        pattern,
        replacement,
      } => Expr::Rule {
        pattern: Box::new(resolve(pattern, chars)?),
        replacement: replacement.clone(),
      },
      Expr::RuleDelayed {
        pattern,
        replacement,
      } => Expr::RuleDelayed {
        pattern: Box::new(resolve(pattern, chars)?),
        replacement: replacement.clone(),
      },
      other => other.clone(),
    })
  }
  if !takes_string_pattern(name) || args.len() < 2 || !has_test(&args[1]) {
    return Ok(None);
  }
  let mut chars = Vec::new();
  characters(&args[0], &mut chars);
  let mut seen = std::collections::HashSet::new();
  chars.retain(|c| seen.insert(*c));
  let mut resolved = args.to_vec();
  resolved[1] = resolve(&args[1], &chars)?;
  Ok(Some(resolved))
}

/// A string function given a pattern that is no string pattern (`f[x]`,
/// `5 | "a"`, `_String`, a bare symbol) reports `StringExpression::invld`
/// and stays unevaluated, rather than matching nothing.
pub fn guard_string_pattern(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !takes_string_pattern(name) {
    return None;
  }
  let pattern = args.get(1)?;
  // (An option in its place is none that could be wrong.)
  if name != "StringCount"
    && let [
      _,
      Expr::Rule {
        pattern: option, ..
      },
    ] = args
    && matches!(option.as_ref(), Expr::Identifier(o)
      if matches!(o.as_str(), "IgnoreCase" | "Overlaps"))
  {
    return Some(if name == "StringSplit" {
      crate::evaluator::evaluate_function_call_ast(name, &args[..1])
    } else {
      Ok(unevaluated(name, args))
    });
  }
  let tops: Vec<&Expr> = match pattern {
    Expr::List(items) => items.iter().collect(),
    other => vec![other],
  };
  // Replacements take rules only: anything else is their own `srep`.
  let replaces = matches!(name, "StringReplace" | "StringReplaceList");
  for top in tops {
    let lhs = match top {
      Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
        pattern.as_ref()
      }
      _ if replaces => continue,
      other => other,
    };
    if crate::evaluator::pattern_matching::report_invalid_repetition(lhs) {
      return Some(Ok(unevaluated(name, args)));
    }
    if let Some(bad) = invalid_string_pattern_element(lhs) {
      let show = string_pattern_message_form;
      // Functions that test one pattern name the whole list.
      let (bad, top) = if matches!(pattern, Expr::List(_))
        && matches!(
          name,
          "StringDelete"
            | "StringMatchQ"
            | "StringFreeQ"
            | "StringContainsQ"
            | "StringStartsQ"
            | "StringEndsQ"
        ) {
        (pattern, pattern)
      } else if name == "StringCount" && crate::syntax::is_rule_expr(top) {
        (top, top)
      } else {
        (bad, top)
      };
      // (Whatever has no `~~` in it is laid out as in any other message.)
      let plain = |e: &Expr| {
        !crate::functions::dsolve_tools::mentions_head(e, "StringExpression")
          && !crate::functions::dsolve_tools::mentions_head(e, "Alternatives")
          && !crate::evaluator::pattern_matching::contains_pattern(e)
          && !matches!(e, Expr::List(_))
      };
      crate::emit_message(
        &if plain(bad) && plain(top) && name != "StringDelete" {
          crate::syntax::format_message_slots(
            "StringExpression::invld: Element {} is not a valid string or \
           pattern element in {}.",
            &[bad, top],
          )
        } else {
          format!(
            "StringExpression::invld: Element {} is not a valid string or \
           pattern element in {}.",
            show(bad),
            // (Deleting is replacing by an empty string.)
            if name == "StringDelete" {
              format!("{} -> ", show(top))
            } else {
              show(top)
            }
          )
        },
      );
      return Some(Ok(unevaluated(name, args)));
    }
  }
  None
}

/// How a message shows a string pattern: `StringExpression` infix as
/// `a~~b`, an `Alternatives` with `(…)` around such parts.
fn string_pattern_message_form(e: &Expr) -> String {
  let is_se = |e: &Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "StringExpression");
  match e {
    Expr::FunctionCall { name, args } if name == "StringExpression" => args
      .iter()
      .map(string_pattern_message_form)
      .collect::<Vec<_>>()
      .join("~~"),
    Expr::FunctionCall { name, args }
      if name == "Alternatives" && args.iter().any(is_se) =>
    {
      args
        .iter()
        .map(|a| {
          let text = string_pattern_message_form(a);
          if is_se(a) { format!("({text})") } else { text }
        })
        .collect::<Vec<_>>()
        .join(" | ")
    }
    Expr::Rule {
      pattern,
      replacement,
    } if is_se(pattern) => format!(
      "{} -> {}",
      string_pattern_message_form(pattern),
      crate::syntax::format_expr(replacement, crate::syntax::ExprForm::Output)
    ),
    Expr::RuleDelayed {
      pattern,
      replacement: delayed,
    } if is_se(pattern) => format!(
      "{} :> {}",
      string_pattern_message_form(pattern),
      crate::syntax::format_expr(delayed, crate::syntax::ExprForm::Output)
    ),
    _ => crate::syntax::format_expr(e, crate::syntax::ExprForm::Output),
  }
}

/// The element wolframscript names when `e` is no valid string pattern:
/// the offending part of a `StringExpression`, otherwise the outermost
/// element around it.
fn invalid_string_pattern_element(e: &Expr) -> Option<&Expr> {
  if is_valid_string_pattern(e) {
    return None;
  }
  let children: Vec<&Expr> = match e {
    Expr::FunctionCall { name, args } if name == "StringExpression" => {
      return args.iter().find_map(invalid_string_pattern_element);
    }
    Expr::FunctionCall { args, .. } => args.iter().collect(),
    Expr::BinaryOp { left, right, .. } => vec![left.as_ref(), right.as_ref()],
    _ => vec![],
  };
  // A nested StringExpression is searched; any other bad part is the
  // whole element.
  match children.into_iter().find(|c| !is_valid_string_pattern(c)) {
    Some(c @ Expr::FunctionCall { name, .. }) if name == "StringExpression" => {
      invalid_string_pattern_element(c)
    }
    _ => Some(e),
  }
}

/// Whether `e` can stand in a string pattern. Shapes not recognized as
/// wrong (operators Woxi keeps in other forms) count as valid.
fn is_valid_string_pattern(e: &Expr) -> bool {
  let all = |args: &[Expr]| args.iter().all(is_valid_string_pattern);
  match e {
    // (A repetition has a pattern and one range.)
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Repeated" | "RepeatedNull")
        && args.len() > 2 =>
    {
      false
    }
    Expr::String(_) => true,
    Expr::Identifier(name) => matches!(
      name.as_str(),
      "DigitCharacter"
        | "LetterCharacter"
        | "WhitespaceCharacter"
        | "Whitespace"
        | "WordCharacter"
        | "PunctuationCharacter"
        | "HexadecimalCharacter"
        | "NumberString"
        | "StartOfString"
        | "EndOfString"
        | "StartOfLine"
        | "EndOfLine"
        | "WordBoundary"
        | "_"
        | "__"
        | "___"
    ),
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::Constant(_)
    | Expr::BinaryOp {
      op:
        BinaryOperator::Plus
        | BinaryOperator::Times
        | BinaryOperator::Power
        | BinaryOperator::Divide
        | BinaryOperator::Minus,
      ..
    } => false,
    Expr::Pattern { head, .. } | Expr::PatternTest { head, .. } => {
      head.is_none()
    }
    Expr::PatternOptional { .. } => false,
    Expr::List(items) => all(items),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "StringExpression" | "Alternatives" | "PatternSequence" => all(args),
      "Pattern" | "PatternTest" | "Condition" if args.len() == 2 => {
        let inner = if name == "Pattern" {
          &args[1]
        } else {
          &args[0]
        };
        is_valid_string_pattern(inner)
      }
      "Repeated" | "RepeatedNull" | "Shortest" | "Longest"
        if !args.is_empty() =>
      {
        is_valid_string_pattern(&args[0])
      }
      "Except" if args.len() == 1 || args.len() == 2 => all(args),
      "Blank" | "BlankSequence" | "BlankNullSequence" => args.is_empty(),
      "RegularExpression" => {
        matches!(args.as_slice(), [Expr::String(_)])
      }
      "Verbatim" | "CharacterRange" | "DatePattern" => true,
      _ => false,
    },
    _ => true,
  }
}

/// The functions comparing two sequences (`EditDistance`, …) take two
/// strings or two lists; any other pair stays unevaluated, silently.
pub fn guard_sequence_pair(
  name: &str,
  args: &[Expr],
) -> Option<Result<Expr, InterpreterError>> {
  if !matches!(
    name,
    "EditDistance"
      | "DamerauLevenshteinDistance"
      | "NeedlemanWunschSimilarity"
      | "SmithWatermanSimilarity"
      | "LongestCommonSubsequence"
      | "LongestCommonSequence"
  ) || args.len() < 2
  {
    return None;
  }
  match (&args[0], &args[1]) {
    (Expr::String(_), Expr::String(_)) | (Expr::List(_), Expr::List(_)) => None,
    _ => Some(Ok(unevaluated(name, args))),
  }
}

/// `StringTake`/`StringDrop`. What of several extractions could not be done
/// is evaluated once more in the resulting list, and reports so again.
fn string_take_drop(
  fname: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  fn report_again(fname: &str, parts: &Expr) -> Result<(), InterpreterError> {
    match parts {
      Expr::List(parts) => {
        parts.iter().try_for_each(|part| report_again(fname, part))
      }
      Expr::FunctionCall { name, args } if name == fname => {
        take_drop_once(fname, args).map(|_| ())
      }
      _ => Ok(()),
    }
  }
  let result = take_drop_once(fname, args)?;
  if matches!(result, Expr::List(_)) {
    report_again(fname, &result)?;
  }
  Ok(result)
}

/// Shared StringTake/StringDrop engine, mirroring the Take/Drop position
/// conventions: scalar n / -n, {i}, {i, j}, {i, j, step}, All, None,
/// UpTo[n]. The adjacent reversed range {i, i-1} is an empty take /
/// no-op drop; anything further reversed or out of range emits the
/// take/drop message and stays unevaluated, as do non-string arguments
/// (::strse).
fn take_drop_once(
  fname: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated(fname, args);
  // Thread over a list of strings. The ambiguity warning belongs to the call
  // as a whole, so it is emitted here and suppressed for the elements.
  if let Expr::List(items) = &args[0] {
    // Only a flat list of strings is threaded over.
    if !items.iter().all(|i| matches!(i, Expr::String(_))) {
      emit_strse(fname, args);
      return Ok(unevaluated());
    }
    let ambiguous = fname == "StringTake" && is_ambiguous_int_list(&args[1]);
    if ambiguous {
      emit_ambgsntx(fname);
    }
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let inner = [item.clone(), args[1].clone()];
        if ambiguous {
          let Expr::List(elems) = &args[1] else {
            unreachable!("checked by is_ambiguous_int_list")
          };
          list_of_specs(fname, &inner[0], elems, false)
        } else {
          take_drop_once(fname, &inner)
        }
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let Expr::String(s) = &args[0] else {
    emit_strse(fname, args);
    return Ok(unevaluated());
  };
  let chars: Vec<char> = s.chars().collect();
  let len = chars.len() as i128;
  let is_take = fname == "StringTake";
  let take = |from: usize, to: usize, step: i128| -> Expr {
    // 1-based inclusive positions, already validated
    if is_take {
      let mut out = String::new();
      let mut i = from as i128;
      while (step > 0 && i <= to as i128) || (step < 0 && i >= to as i128) {
        out.push(chars[(i - 1) as usize]);
        i += step;
      }
      Expr::String(out)
    } else {
      let mut keep: Vec<bool> = vec![true; chars.len()];
      let mut i = from as i128;
      while (step > 0 && i <= to as i128) || (step < 0 && i >= to as i128) {
        keep[(i - 1) as usize] = false;
        i += step;
      }
      Expr::String(
        chars
          .iter()
          .zip(&keep)
          .filter(|(_, k)| **k)
          .map(|(c, _)| c)
          .collect(),
      )
    }
  };
  let empty_or_all = |empty: bool| -> Expr {
    if empty == is_take {
      // empty take or full drop -> ""
      Expr::String(String::new())
    } else {
      Expr::String(s.clone())
    }
  };

  match &args[1] {
    Expr::Identifier(name) if name == "All" => {
      // take everything / drop everything
      Ok(if is_take {
        Expr::String(s.clone())
      } else {
        Expr::String(String::new())
      })
    }
    Expr::Identifier(name) if name == "None" => {
      // take nothing / drop nothing
      Ok(if is_take {
        Expr::String(String::new())
      } else {
        Expr::String(s.clone())
      })
    }
    // (Only positions to take are given as a list of specifications.)
    Expr::List(elems)
      if !is_take && elems.iter().any(|e| matches!(e, Expr::List(_))) =>
    {
      emit_seqs(fname, args);
      Ok(unevaluated())
    }
    // A list of sub-specifications returns a list
    Expr::List(elems) if elems.iter().any(|e| matches!(e, Expr::List(_))) => {
      let results: Result<Vec<Expr>, InterpreterError> = elems
        .iter()
        .map(|e| take_drop_once(fname, &[args[0].clone(), e.clone()]))
        .collect();
      Ok(Expr::List(results?.into()))
    }
    // `{}` is an empty sequence specification: take nothing / drop nothing.
    Expr::List(elems) if elems.is_empty() => Ok(empty_or_all(true)),
    // `{k}` is the one-position span `{k, k}`.
    Expr::List(elems) if (1..=3).contains(&elems.len()) => {
      let nums: Option<Vec<i128>> = elems
        .iter()
        .map(crate::functions::list_helpers_ast::expr_to_i128)
        .collect();
      let Some(nums) = nums else {
        return Ok(unevaluated());
      };
      let (m, n) = (nums[0], *nums.get(1).unwrap_or(&nums[0]));
      let step = if nums.len() == 3 { nums[2] } else { 1 };
      // A zero step is not a usable span. `StringTake` then re-reads the list
      // as a list of separate specifications; `StringDrop` refuses.
      if step == 0 {
        if is_take {
          return list_of_specs(fname, &args[0], elems, false);
        }
        emit_seqs(fname, args);
        return Ok(unevaluated());
      }
      // The positions list Take would pick from a list of this length.
      if let Some(positions) =
        crate::functions::list_helpers_ast::step_range_positions(
          len, m, n, step,
        )
      {
        let picked: std::collections::HashSet<usize> =
          positions.iter().copied().collect();
        Ok(Expr::String(if is_take {
          positions.iter().map(|&i| chars[i]).collect()
        } else {
          chars
            .iter()
            .enumerate()
            .filter(|(i, _)| !picked.contains(i))
            .map(|(_, c)| c)
            .collect()
        }))
      } else {
        string_take_drop_message(fname, m, n, s);
        Ok(unevaluated())
      }
    }
    Expr::FunctionCall {
      name: up_name,
      args: up_args,
    } if up_name == "UpTo" && up_args.len() == 1 => {
      match crate::functions::list_helpers_ast::expr_to_i128(&up_args[0]) {
        Some(k) if k >= 0 => {
          let count = k.min(len);
          if count == 0 {
            Ok(empty_or_all(true))
          } else {
            Ok(take(1, count as usize, 1))
          }
        }
        _ => Ok(unevaluated()),
      }
    }
    // Four or more entries cannot be a span at all. `StringTake` reads them
    // as separate specifications (warning that it is doing so); `StringDrop`
    // refuses.
    Expr::List(elems)
      if elems.len() >= 4
        && elems.iter().all(|e| {
          crate::functions::list_helpers_ast::expr_to_i128(e).is_some()
        }) =>
    {
      if is_take {
        return list_of_specs(fname, &args[0], elems, true);
      }
      emit_seqs(fname, args);
      Ok(unevaluated())
    }
    other => {
      let Some(count) = crate::functions::list_helpers_ast::expr_to_i128(other)
      else {
        return Ok(unevaluated());
      };
      if count.unsigned_abs() > len.unsigned_abs() {
        let (from, to) = if count >= 0 { (1, count) } else { (count, -1) };
        string_take_drop_message(fname, from, to, s);
        return Ok(unevaluated());
      }
      if count == 0 {
        return Ok(empty_or_all(true));
      }
      if count > 0 {
        Ok(take(1, count as usize, 1))
      } else {
        Ok(take((len + count + 1) as usize, len as usize, 1))
      }
    }
  }
}

/// Convert a `Span[i, j]` / `Span[i, j, k]` spec into the equivalent list form
/// `{i, j}` / `{i, j, k}` that StringTake/StringDrop already understand. A
/// missing/`All` start becomes 1 and a missing/`All` end becomes -1. Returns
/// None for non-Span or non-integer (symbolic) bounds.
fn span_to_list_arg(span: &Expr) -> Option<Expr> {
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
  let mut list = vec![bound(&args[0], 1)?, bound(&args[1], -1)?];
  if args.len() == 3 {
    match &args[2] {
      Expr::Integer(_) => list.push(args[2].clone()),
      _ => return None,
    }
  }
  Some(Expr::List(list.into()))
}

/// The result for a span: where nothing could be taken it stays a span.
fn with_span_kept(name: &str, taken: Expr, args: &[Expr]) -> Expr {
  match taken {
    Expr::FunctionCall {
      name: ref head,
      args: ref kept,
    } if head == name && kept.len() == 2 => {
      call(name, vec![kept[0].clone(), args[1].clone()])
    }
    Expr::List(ref items) => Expr::List(
      items
        .iter()
        .map(|i| with_span_kept(name, i.clone(), args))
        .collect::<Vec<_>>()
        .into(),
    ),
    other => other,
  }
}

pub fn string_take_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("StringTake", args));
  }
  // StringTake[s, i;;j] — a Span spec maps to the {i, j} list form.
  if let Some(list) = span_to_list_arg(&args[1]) {
    return string_take_drop("StringTake", &[args[0].clone(), list])
      .map(|taken| with_span_kept("StringTake", taken, args));
  }
  string_take_drop("StringTake", args)
}

/// StringDrop[s, n] - drop first n chars; StringDrop[s, -n] - drop last n chars
/// StringDrop[s, {n}] - drop nth character; StringDrop[s, {m, n}] - drop chars m through n
pub fn string_drop_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Ok(unevaluated("StringDrop", args));
  }
  // StringDrop[s, i;;j] — a Span spec maps to the {i, j} list form.
  if let Some(list) = span_to_list_arg(&args[1]) {
    return string_take_drop("StringDrop", &[args[0].clone(), list])
      .map(|taken| with_span_kept("StringDrop", taken, args));
  }
  string_take_drop("StringDrop", args)
}

/// StringJoin[s1, s2, ...] or StringJoin[{s1, s2, ...}] - concatenates strings
pub fn string_join_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // StringJoin[] with no arguments is the empty string (matches wolframscript);
  // this also lets `StringJoin @@ {}` fold cleanly to "".
  if args.is_empty() {
    return Ok(Expr::String(String::new()));
  }

  // StringJoin is Flat: nested StringJoin and lists collapse into a single
  // flat sequence of leaves. Build that leaf sequence so validation, message
  // positions, and the unevaluated result all match wolframscript.
  fn flatten_leaves(expr: &Expr, out: &mut Vec<Expr>) {
    match expr {
      Expr::List(items) => {
        for item in items {
          flatten_leaves(item, out);
        }
      }
      Expr::FunctionCall { name, args } if name == "StringJoin" => {
        for a in args {
          flatten_leaves(a, out);
        }
      }
      Expr::BinaryOp {
        op: BinaryOperator::StringJoin,
        left,
        right,
      } => {
        flatten_leaves(left, out);
        flatten_leaves(right, out);
      }
      _ => out.push(expr.clone()),
    }
  }
  let mut flat = Vec::new();
  for arg in args {
    flatten_leaves(arg, &mut flat);
  }
  // Adjacent strings are joined and empty strings dropped before the
  // leaves are validated: StringJoin["a", "b", x] is StringJoin["ab", x].
  let mut leaves: Vec<Expr> = Vec::with_capacity(flat.len());
  for leaf in flat {
    if let Expr::String(s) = &leaf {
      if s.is_empty() {
        continue;
      }
      if let Some(Expr::String(prev)) = leaves.last_mut() {
        prev.push_str(s);
        continue;
      }
    }
    leaves.push(leaf);
  }
  if leaves.is_empty() {
    return Ok(Expr::String(String::new()));
  }

  // Validate: every leaf must be a string. wolframscript emits one
  // StringJoin::string message per non-string leaf (with its 1-based position
  // in the flat sequence), subject to the standard General::stop suppression
  // after three, then returns the flat StringJoin unevaluated.
  let non_string: Vec<usize> = leaves
    .iter()
    .enumerate()
    .filter(|(_, l)| !matches!(l, Expr::String(_)))
    .map(|(i, _)| i + 1)
    .collect();
  if !non_string.is_empty() {
    // Format as infix: leaves joined by `<>`, dropping the enclosing quotes of
    // each string leaf — so StringJoin["U", 2] renders as `U<>2` — and
    // bracketing a leaf that binds no tighter than `<>` (`a<>(-1)`).
    use crate::syntax::MessagePiece;
    let mut infix: Vec<MessagePiece> = Vec::new();
    for (i, leaf) in leaves.iter().enumerate() {
      if i > 0 {
        infix.push(MessagePiece::Text("<>".to_string()));
      }
      match leaf {
        Expr::String(s) => infix.push(MessagePiece::Text(s.clone())),
        _ if crate::syntax::bracketed_display_operand(leaf, 600) => {
          infix.push(MessagePiece::Text("(".to_string()));
          infix.push(MessagePiece::Expr(leaf));
          infix.push(MessagePiece::Text(")".to_string()));
        }
        _ => infix.push(MessagePiece::Expr(leaf)),
      }
    }
    // A single leaf has no infix form.
    if leaves.len() == 1 {
      infix.insert(0, MessagePiece::Text("StringJoin[".to_string()));
      infix.push(MessagePiece::Text("]".to_string()));
    }
    for pos in non_string {
      let mut pieces = vec![MessagePiece::Text(format!(
        "StringJoin::string: String expected at position {pos} in "
      ))];
      pieces.extend(infix.iter().cloned());
      pieces.push(MessagePiece::Text(".".to_string()));
      crate::emit_message(&crate::syntax::format_message_pieces(&pieces));
    }
    return Ok(call("StringJoin", leaves));
  }

  // Every leaf is a string now: the flattened sequence is the result, at
  // any list depth (`StringJoin[{{"a", "b"}, {"c"}}]` is "abc").
  let joined: String = leaves
    .iter()
    .map(|leaf| match leaf {
      Expr::String(s) => s.as_str(),
      _ => unreachable!("non-string leaves were returned above"),
    })
    .collect();
  Ok(Expr::String(joined))
}

/// Extract IgnoreCase option from rule arguments (args after the delimiter)
/// (the first one given counts).
fn extract_ignore_case(options: &[Expr]) -> bool {
  options
    .iter()
    .find_map(|option| match option {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "IgnoreCase") => {
        Some(
          matches!(replacement.as_ref(), Expr::Identifier(s) if s == "True"),
        )
      }
      _ => None,
    })
    .unwrap_or(false)
}

/// Check if an Expr is a RegularExpression[pattern] and extract the pattern string
/// Whether a string pattern is a plain literal (a `String`, or a list whose
/// every element is a `String`). Such patterns use exact substring matching
/// rather than the regex converter, avoiding metacharacter surprises.
fn is_literal_string_pattern(expr: &Expr) -> bool {
  match expr {
    Expr::String(_) => true,
    Expr::List(items) => items.iter().all(|it| matches!(it, Expr::String(_))),
    _ => false,
  }
}

fn extract_regex_pattern(expr: &Expr) -> Option<String> {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "RegularExpression" && args.len() == 1 =>
    {
      if let Expr::String(pat) = &args[0] {
        Some(pat.clone())
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Trim leading and trailing empty strings from a split result,
/// matching Wolfram's StringSplit behavior (interior empty strings are preserved).
fn trim_empty_strings(parts: &[Expr]) -> Vec<Expr> {
  let is_empty = |e: &Expr| matches!(e, Expr::String(s) if s.is_empty());
  let start = parts
    .iter()
    .position(|e| !is_empty(e))
    .unwrap_or(parts.len());
  let end = parts
    .iter()
    .rposition(|e| !is_empty(e))
    .map_or(0, |i| i + 1);
  if start >= end {
    return Vec::new();
  }
  parts[start..end].to_vec()
}

/// StringSplit[s] - splits by whitespace; StringSplit[s, delim] - splits by delimiter
/// StringSplit[s, RegularExpression[pat]] - splits by regex pattern
/// Options: IgnoreCase -> True/False
/// Build a regex for the LHS of a `StringSplit` rule delimiter. Returns the
/// regex source plus, for a named pattern `name : sub`, the captured name so
/// the replacement can reference the actual matched delimiter.
fn split_delim_regex(
  lhs: &Expr,
) -> Result<(String, Option<String>), InterpreterError> {
  // Named pattern: Pattern[name, sub]
  if let Expr::FunctionCall { name, args } = lhs
    && name == "Pattern"
    && args.len() == 2
    && let Expr::Identifier(var) = &args[0]
  {
    let (re, _) = split_delim_regex(&args[1])?;
    return Ok((re, Some(var.clone())));
  }
  // Literal string delimiter.
  if let Expr::String(d) = lhs {
    return Ok((regex::escape(d), None));
  }
  // List of delimiters → alternation, longest source first so that overlapping
  // literals (e.g. {"::", ":"}) prefer the longer match.
  if let Expr::List(items) = lhs {
    let mut alts: Vec<String> = Vec::new();
    for it in items {
      let (re, _) = split_delim_regex(it)?;
      alts.push(format!("(?:{re})"));
    }
    alts.sort_by_key(|b| std::cmp::Reverse(b.len()));
    return Ok((alts.join("|"), None));
  }
  // The implicitly named blanks — `x_`, `x__`, `x_?test` — bind their name to
  // the matched delimiter just like the explicit `x : patt` form above.
  if let Expr::Pattern { name, .. } | Expr::PatternTest { name, .. } = lhs
    && !name.is_empty()
    && let Some(p) =
      extract_regex_pattern(lhs).or_else(|| string_pattern_to_regex(lhs))
  {
    return Ok((p, Some(name.clone())));
  }
  // Character classes / string patterns (DigitCharacter, RegularExpression…).
  if let Some(p) = extract_regex_pattern(lhs) {
    return Ok((p, None));
  }
  if let Some(p) = string_pattern_to_regex(lhs) {
    return Ok((p, None));
  }
  // Fallback: treat as a literal string.
  Ok((regex::escape(&expr_to_str(lhs)), None))
}

/// Compute the replacement expression for a matched delimiter. A plain string
/// RHS is used verbatim; otherwise the captured name (if any) is substituted
/// with the matched text and the result evaluated.
fn split_replacement_value(
  rhs: &Expr,
  cap_name: Option<&str>,
  matched: &str,
) -> Result<Expr, InterpreterError> {
  if let Expr::String(r) = rhs {
    return Ok(Expr::String(r.clone()));
  }
  if let Some(name) = cap_name {
    let substituted =
      crate::syntax::substitute_variable(rhs, name, &str_expr(matched));
    // Identity capture (`x : patt :> x`) needs no evaluation.
    if let Expr::String(_) = substituted {
      return Ok(substituted);
    }
    return crate::evaluator::evaluate_expr_to_expr(&substituted);
  }
  crate::evaluator::evaluate_expr_to_expr(rhs)
}

/// `StringSplit[s, patt -> repl]` / `patt :> repl`, and lists mixing such
/// rules with bare delimiters: split on every left-hand side and keep the
/// (replaced) delimiters between the pieces. A delimiter given without a
/// right-hand side inserts nothing. Where two delimiters match at the same
/// place the earlier one in the list wins, even if it matches less text —
/// `StringSplit["ab", {"a" -> 1, "ab" -> 2}]` is `{1, "b"}`.
///
/// Leading and trailing empty *text* segments are dropped, but only when no
/// explicit maximum number of pieces was requested; internal empties (between
/// adjacent delimiters) are always preserved.
fn string_split_with_replacement(
  s: &str,
  rules: &[(&Expr, Option<&Expr>)],
  max_parts: Option<usize>,
  ignore_case: bool,
) -> Result<Expr, InterpreterError> {
  // The empty string has no pieces and no delimiters — unless a count (or
  // All) asks for every piece, empty ones included.
  if s.is_empty() && max_parts.is_none() {
    return Ok(Expr::List(Vec::new().into()));
  }
  let mut compiled: Vec<(WoxiRegex, Option<String>, Option<&Expr>)> =
    Vec::with_capacity(rules.len());
  for (lhs, rhs) in rules {
    let (pat, cap_name) = split_delim_regex(lhs)?;
    let pat = if ignore_case {
      format!("(?i){pat}")
    } else {
      pat
    };
    let re = compile_regex(&pat).map_err(|e| {
      InterpreterError::EvaluationError(format!(
        "Invalid regular expression: {e}"
      ))
    })?;
    compiled.push((re, cap_name, *rhs));
  }

  let mut result: Vec<Expr> = Vec::new();
  let mut last = 0usize;
  let mut splits = 0usize;
  loop {
    if let Some(n) = max_parts
      && splits + 1 >= n
    {
      break; // stop after n-1 splits → at most n text pieces
    }
    // Earliest match across all rules; ties go to the earlier rule.
    let mut best: Option<(usize, usize, usize)> = None;
    for (idx, (re, _, _)) in compiled.iter().enumerate() {
      let mut from = last;
      while let Some(m) = re.find_at(s, from) {
        if m.start() < m.end() {
          if best.is_none_or(|(start, _, _)| m.start() < start) {
            best = Some((m.start(), m.end(), idx));
          }
          break;
        }
        // Skip zero-width matches rather than looping on them.
        match s[m.end()..].chars().next() {
          Some(c) => from = m.end() + c.len_utf8(),
          None => break,
        }
      }
    }
    let Some((start, end, idx)) = best else { break };
    result.push(str_expr(&s[last..start]));
    let (_, cap_name, rhs) = &compiled[idx];
    if let Some(rhs) = rhs {
      result.push(split_replacement_value(
        rhs,
        cap_name.as_deref(),
        &s[start..end],
      )?);
    }
    last = end;
    splits += 1;
  }
  result.push(str_expr(&s[last..]));

  if max_parts.is_none() {
    // Drop a leading / trailing empty *text* segment.
    if let Some(Expr::String(t)) = result.last()
      && t.is_empty()
      && result.len() > 1
    {
      result.pop();
    }
    if let Some(Expr::String(t)) = result.first()
      && t.is_empty()
      && result.len() > 1
    {
      result.remove(0);
    }
  }
  Ok(Expr::List(result.into()))
}

pub fn string_split_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "StringSplit expects at least 1 argument".into(),
    ));
  }
  // Thread over list of strings in the first argument.
  if let Expr::List(items) = &args[0]
    && items.iter().all(|it| matches!(it, Expr::String(_)))
  {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut call = vec![item.clone()];
        call.extend(args[1..].iter().cloned());
        string_split_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // Anything that is not a string (or the list of strings handled above) is
  // invalid: Wolfram emits StringSplit::strse referencing the whole call and
  // leaves it unevaluated, rather than coercing the value to a string.
  if !matches!(&args[0], Expr::String(_)) {
    let unevaluated = unevaluated("StringSplit", args);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "StringSplit::strse: A string or list of strings is expected at position 1 in ",
      &unevaluated,
      ".",
    ));
    return Ok(unevaluated);
  }
  let s = expr_to_str(&args[0]);

  // 1-argument form: split by whitespace, removing empty strings
  if args.len() == 1 {
    let parts: Vec<Expr> = s.split_whitespace().map(str_expr).collect();
    return Ok(Expr::List(parts.into()));
  }

  // Extract max parts (3rd arg if integer) and options from remaining args
  // `All` keeps every piece, the empty ones at either end included — like
  // an unlimited count of pieces.
  let (max_parts, option_start) = if args.len() >= 3 {
    match &args[2] {
      Expr::Integer(n) => (Some(*n as usize), 3),
      Expr::Identifier(a) if a == "All" => (Some(usize::MAX), 3),
      _ => (None, 2),
    }
  } else {
    (None, 2)
  };
  let ignore_case = extract_ignore_case(&args[option_start..]);

  // Delimiter given as a rule `patt -> repl` / `patt :> repl`, or as a list
  // that contains at least one such rule: split on the left-hand sides and
  // keep the (replaced) delimiters interleaved between the pieces. A list of
  // bare delimiters keeps the plain literal path below.
  fn as_rule(e: &Expr) -> Option<(&Expr, Option<&Expr>)> {
    match e {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => Some((pattern.as_ref(), Some(replacement.as_ref()))),
      _ => None,
    }
  }
  let rules: Vec<(&Expr, Option<&Expr>)> = match &args[1] {
    e if as_rule(e).is_some() => vec![as_rule(e).unwrap()],
    Expr::List(items) if items.iter().any(|it| as_rule(it).is_some()) => items
      .iter()
      .map(|it| as_rule(it).unwrap_or((it, None)))
      .collect(),
    _ => Vec::new(),
  };
  if !rules.is_empty() {
    return string_split_with_replacement(&s, &rules, max_parts, ignore_case);
  }

  // Conditional delimiter: `patt /; test`. Split on each span where the inner
  // pattern matches and the `/;` test (with captures substituted) is True,
  // dropping empty pieces like Wolfram's default StringSplit.
  if let Expr::FunctionCall { name, args: cargs } = &args[1]
    && name == "Condition"
    && cargs.len() == 2
    && let Some((regex_str, _)) = string_pattern_to_regex_with_state(&cargs[0])
  {
    let test = &cargs[1];
    let pat = if ignore_case {
      format!("(?i){regex_str}")
    } else {
      regex_str
    };
    let re = compile_regex(&pat).map_err(|e| {
      InterpreterError::EvaluationError(format!(
        "Invalid regular expression: {e}"
      ))
    })?;
    let mut parts: Vec<Expr> = Vec::new();
    let mut current = String::new();
    let mut i = 0;
    while i < s.len() {
      let mut is_delim = false;
      if let Some(caps) = re.captures_at(&s, i)
        && let Some(m) = caps.get(0)
        && m.start() == i
        && !m.as_str().is_empty()
      {
        let test_sub = substitute_captures(test, &caps);
        let test_val = crate::evaluator::evaluate_expr_to_expr(&test_sub)?;
        if matches!(&test_val, Expr::Identifier(t) if t == "True") {
          if !current.is_empty() {
            parts.push(Expr::String(std::mem::take(&mut current)));
          }
          i += m.len();
          is_delim = true;
        }
      }
      if !is_delim {
        let ch = s[i..].chars().next().unwrap();
        current.push(ch);
        i += ch.len_utf8();
      }
    }
    if !current.is_empty() {
      parts.push(Expr::String(current));
    }
    return Ok(Expr::List(parts.into()));
  }

  // Check if the delimiter is a RegularExpression or string pattern. Plain
  // string literals (and lists of them) use the literal-delimiter path below;
  // any non-literal delimiter — a bare pattern, or a list that contains one
  // (e.g. {DigitCharacter}) — goes through the pattern → regex converter.
  let (regex_from_pattern, split_constraints): (
    Option<String>,
    Vec<(String, String)>,
  ) = if let Some(p) = extract_regex_pattern(&args[1]) {
    (Some(p), Vec::new())
  } else if !is_literal_string_pattern(&args[1]) {
    match string_pattern_to_regex_with_state(&args[1]) {
      Some((p, c)) => (Some(p), c),
      None => (None, Vec::new()),
    }
  } else if let Some(alternation) = literal_alternation_with_empty(&args[1]) {
    (Some(alternation), Vec::new())
  } else {
    (None, Vec::new())
  };
  if let Some(pat) = regex_from_pattern {
    let regex_pat = if ignore_case {
      format!("(?i){pat}")
    } else {
      pat
    };
    let re = compile_regex(&regex_pat).map_err(|e| {
      InterpreterError::EvaluationError(format!(
        "Invalid regular expression: {e}"
      ))
    })?;
    let parts: Vec<Expr> = if !split_constraints.is_empty() {
      // Delimiter has a back-reference (`x_ ~~ x_`): the `regex` crate's
      // `split` can't enforce it, so split on constraint-satisfying spans.
      let spans = find_constraint_spans(&re, &split_constraints, &s, false);
      let mut pieces: Vec<Expr> = Vec::new();
      let mut last = 0usize;
      for (splits, (start, end)) in spans.into_iter().enumerate() {
        if let Some(n) = max_parts
          && splits + 1 >= n
        {
          break;
        }
        pieces.push(str_expr(&s[last..start]));
        last = end;
      }
      pieces.push(str_expr(&s[last..]));
      pieces
    } else if let Some(n) = max_parts {
      re.splitn(&s, n).into_iter().map(str_expr).collect()
    } else {
      re.split(&s).into_iter().map(str_expr).collect()
    };
    // Leading/trailing empty pieces are only dropped when no explicit
    // maximum number of pieces was requested.
    let parts = if max_parts.is_none() {
      no_lone_empty_piece(trim_empty_strings(&parts))
    } else {
      parts
    };
    return Ok(Expr::List(parts.into()));
  }

  // Collect delimiters: either a single string or a list of strings
  let delims: Vec<String> = match &args[1] {
    Expr::List(items) => {
      let mut ds = Vec::new();
      for item in items {
        ds.push(expr_to_str(item));
      }
      ds
    }
    _ => vec![expr_to_str(&args[1])],
  };

  let parts: Vec<Expr> = if delims.len() == 1 {
    if ignore_case {
      let re = regex::RegexBuilder::new(&regex::escape(&delims[0]))
        .case_insensitive(true)
        .build()
        .map_err(|e| {
          InterpreterError::EvaluationError(format!("Regex error: {e}"))
        })?;
      if let Some(n) = max_parts {
        re.splitn(&s, n).map(str_expr).collect()
      } else {
        re.split(&s).map(str_expr).collect()
      }
    } else if let Some(n) = max_parts {
      s.splitn(n, &delims[0]).map(str_expr).collect()
    } else {
      s.split(&delims[0]).map(str_expr).collect()
    }
  } else {
    // Split by multiple delimiters: scan left to right, trying the longest
    // delimiter match first. Once `max_parts - 1` pieces have been emitted,
    // stop splitting so the final piece keeps the original remainder verbatim
    // (mirroring `splitn`), matching wolframscript.
    let mut sorted_delims = delims.clone();
    sorted_delims.sort_by_key(|b| std::cmp::Reverse(b.len()));
    // Byte offsets into `s` (always on char boundaries), so each step is
    // O(delimiter length) rather than re-collecting the remainder.
    let mut result = Vec::new();
    let mut piece_start = 0;
    let mut i = 0;
    while i < s.len() {
      if let Some(n) = max_parts
        && result.len() == n - 1
      {
        break;
      }
      let remaining = &s[i..];
      if let Some(d) = sorted_delims
        .iter()
        .find(|d| !d.is_empty() && remaining.starts_with(d.as_str()))
      {
        result.push(str_expr(&s[piece_start..i]));
        i += d.len();
        piece_start = i;
      } else {
        i += remaining.chars().next().map_or(1, char::len_utf8);
      }
    }
    result.push(str_expr(&s[piece_start..]));
    result
  };
  // Leading/trailing empty pieces are only dropped when no explicit maximum
  // number of pieces was requested.
  let parts = if max_parts.is_none() {
    no_lone_empty_piece(trim_empty_strings(&parts))
  } else {
    parts
  };
  Ok(Expr::List(parts.into()))
}

/// Without a count of pieces an empty string splits into none at all:
/// `StringSplit["", "a"]` is `{}`, but `StringSplit["", "a", 2]` is `{""}`.
fn no_lone_empty_piece(parts: Vec<Expr>) -> Vec<Expr> {
  if matches!(parts.as_slice(), [Expr::String(p)] if p.is_empty()) {
    Vec::new()
  } else {
    parts
  }
}

/// Literal delimiters among which is the empty string, as a regular
/// expression alternating them in the order given. The empty delimiter
/// matches at every position, the two ends included, like an empty regular
/// expression: `StringSplit["ab", "", All]` is `{"", "a", "b", ""}`.
fn literal_alternation_with_empty(delims: &Expr) -> Option<String> {
  let delims: Vec<String> = match delims {
    Expr::List(items) => items.iter().map(expr_to_str).collect(),
    other => vec![expr_to_str(other)],
  };
  if !delims.iter().any(String::is_empty) {
    return None;
  }
  Some(
    delims
      .iter()
      .map(|d| regex::escape(d))
      .collect::<Vec<_>>()
      .join("|"),
  )
}

/// StringStartsQ[s, prefix] - checks if string starts with prefix
pub fn string_starts_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "StringStartsQ expects 2 or 3 arguments".into(),
    ));
  }
  // Thread over list of strings in the first argument.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut call = vec![item.clone()];
        call.extend(args[1..].iter().cloned());
        string_starts_q_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let s = expr_to_str(&args[0]);
  let ignore_case = has_ignore_case_option(args);

  // Try regex-based pattern first
  if let Some((regex_pat, constraints)) =
    string_pattern_to_regex_with_state(&args[1])
  {
    let full_pat = if ignore_case {
      format!("(?i)^(?:{regex_pat})")
    } else {
      format!("^(?:{regex_pat})")
    };
    let re = compile_regex(&full_pat).map_err(|e| {
      InterpreterError::EvaluationError(format!("Invalid pattern: {e}"))
    })?;
    let result = full_match_with_constraints(&re, &constraints, &s);
    return Ok(bool_expr(result));
  }

  let prefix = expr_to_str(&args[1]);
  let result = if ignore_case {
    s.to_lowercase().starts_with(&prefix.to_lowercase())
  } else {
    s.starts_with(&prefix)
  };
  Ok(bool_expr(result))
}

/// StringEndsQ[s, suffix] - checks if string ends with suffix
pub fn string_ends_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "StringEndsQ expects 2 or 3 arguments".into(),
    ));
  }
  // Thread over list of strings in the first argument.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut call = vec![item.clone()];
        call.extend(args[1..].iter().cloned());
        string_ends_q_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let s = expr_to_str(&args[0]);
  let ignore_case = has_ignore_case_option(args);

  // Try regex-based pattern first
  if let Some((regex_pat, constraints)) =
    string_pattern_to_regex_with_state(&args[1])
  {
    let full_pat = if ignore_case {
      format!("(?i)(?:{regex_pat})$")
    } else {
      format!("(?:{regex_pat})$")
    };
    let re = compile_regex(&full_pat).map_err(|e| {
      InterpreterError::EvaluationError(format!("Invalid pattern: {e}"))
    })?;
    let result = full_match_with_constraints(&re, &constraints, &s);
    return Ok(bool_expr(result));
  }

  let suffix = expr_to_str(&args[1]);
  let result = if ignore_case {
    s.to_lowercase().ends_with(&suffix.to_lowercase())
  } else {
    s.ends_with(&suffix)
  };
  Ok(bool_expr(result))
}

/// StringContainsQ[s, sub] - checks if string contains substring
/// StringContainsQ[s, sub, IgnoreCase -> True] - case-insensitive
pub fn string_contains_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "StringContainsQ expects 2 or 3 arguments".into(),
    ));
  }
  // Thread over list of strings in the first argument.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut call = vec![item.clone()];
        call.extend(args[1..].iter().cloned());
        string_contains_q_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let s = expr_to_str(&args[0]);
  let ignore_case = has_ignore_case_option(args);

  // Every string contains the empty pattern: StringContainsQ["", ""] and
  // StringContainsQ["ab", ""] are True (wolframscript-verified;
  // differential fuzzer, seed 11333804031743244357).
  if matches!(&args[1], Expr::String(sub) if sub.is_empty()) {
    return Ok(bool_expr(true));
  }

  // Try regex-based pattern first
  if let Some(compiled) = compile_string_pattern(&args[1], ignore_case) {
    let (re, constraints) = compiled?;
    let present =
      !find_constraint_spans(&re, &constraints, &s, false).is_empty();
    return Ok(bool_expr(present));
  }

  let sub = expr_to_str(&args[1]);
  let result = if ignore_case {
    s.to_lowercase().contains(&sub.to_lowercase())
  } else {
    s.contains(&sub)
  };
  Ok(bool_expr(result))
}

/// Check if args contain IgnoreCase -> True option
fn has_ignore_case_option(args: &[Expr]) -> bool {
  extract_ignore_case(args.get(2..).unwrap_or_default())
}

/// StringReplace[s, pattern -> replacement] - replaces occurrences
/// StringReplace[s, {rule1, rule2, ...}] - applies multiple rules
/// Expand regex capture-group backreferences in a RegularExpression
/// replacement string: `$0` is the whole match, `$1`…`$n` (and `${n}`) the
/// numbered groups. A `$` not followed by a digit or `{` (including `$$`) is
/// left verbatim, matching Wolfram.
fn expand_dollar_replacement(template: &str, caps: &Captures) -> String {
  let mut out = String::new();
  let mut chars = template.chars().peekable();
  while let Some(c) = chars.next() {
    if c != '$' {
      out.push(c);
      continue;
    }
    match chars.peek() {
      Some('{') => {
        chars.next(); // consume '{'
        let mut num = String::new();
        let mut closed = false;
        for d in chars.by_ref() {
          if d == '}' {
            closed = true;
            break;
          }
          num.push(d);
        }
        if let (true, Ok(n)) = (closed, num.parse::<usize>()) {
          if let Some(g) = caps.get(n) {
            out.push_str(g.as_str());
          }
        } else {
          out.push_str("${");
          out.push_str(&num);
          if closed {
            out.push('}');
          }
        }
      }
      Some(d) if d.is_ascii_digit() => {
        let mut num = String::new();
        while let Some(&d) = chars.peek() {
          if d.is_ascii_digit() {
            num.push(d);
            chars.next();
          } else {
            break;
          }
        }
        if let Ok(n) = num.parse::<usize>()
          && let Some(g) = caps.get(n)
        {
          out.push_str(g.as_str());
        }
      }
      // A lone `$` (or `$$`, `$x`, …) is literal.
      _ => out.push('$'),
    }
  }
  out
}

/// Expand `$0`/`$1`/… regex backreferences in every string literal within an
/// expression (used for StringCases RegularExpression transforms).
fn expand_dollar_in_expr(expr: &Expr, caps: &Captures) -> Expr {
  match expr {
    Expr::String(s) => Expr::String(expand_dollar_replacement(s, caps)),
    _ => crate::syntax::map_children(expr, &|child| {
      expand_dollar_in_expr(child, caps)
    }),
  }
}

pub fn string_replace_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 4 {
    return Err(InterpreterError::EvaluationError(
      "StringReplace expects 2 to 4 arguments".into(),
    ));
  }

  // The optional replacement limit is the first integer after the rules; the
  // `IgnoreCase -> True` option may appear as a trailing argument.
  let max_replacements = args[2..].iter().find_map(|a| match a {
    Expr::Integer(n) => Some(*n as usize),
    _ => None,
  });
  let ignore_case = has_ignore_case_option(args);

  // The subject (position 1) must be a string or a list of strings. A
  // non-string — or a list containing a non-string — makes wolframscript emit
  // StringReplace::strse and return the call unevaluated, rather than coercing
  // the argument to its textual form (e.g. `StringReplace[xyz, "a" -> "x"]`).
  if !is_string_subject(&args[0]) {
    emit_strse("StringReplace", args);
    return Ok(unevaluated("StringReplace", args));
  }
  // A rule in the place of the limit is one only if it is the option.
  if args.get(2).is_some_and(|a| {
    matches!(a, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
      if !matches!(pattern.as_ref(), Expr::Identifier(o)
        if matches!(o.as_str(), "IgnoreCase" | "MetaCharacters")))
  }) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "StringReplace::innf: Non-negative integer or Infinity expected at \
       position 3 in ",
      &unevaluated("StringReplace", args),
      ".",
    ));
    return Ok(unevaluated("StringReplace", args));
  }

  // Every rule must be a rule: `StringReplace::srep` names the first that
  // is not, and the call stays unevaluated.
  let is_rule =
    |r: &Expr| matches!(r, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let bad_rule = match &args[1] {
    Expr::List(rules) => rules.iter().find(|r| !is_rule(r)),
    rule => (!is_rule(rule)).then_some(rule),
  };
  if let Some(bad) = bad_rule {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "StringReplace::srep: ",
      bad,
      " is not a valid string replacement rule.",
    ));
    return Ok(unevaluated("StringReplace", args));
  }

  // Handle list of strings as first arg
  if let Expr::List(strings) = &args[0] {
    let mut results = Vec::new();
    for s_expr in strings {
      let mut new_args = vec![s_expr.clone()];
      new_args.extend_from_slice(&args[1..]);
      results.push(string_replace_ast(&new_args)?);
    }
    return Ok(Expr::List(results.into()));
  }

  let s = expr_to_str(&args[0]);

  /// A replacement rule: either a simple literal pattern or a regex pattern.
  enum ReplaceRule {
    Simple {
      pattern: String,
      replacement: String,
    },
    Regex {
      regex: WoxiRegex,
      replacement: String,
      /// Whether `$0`/`$1`/… in the replacement expand to regex capture
      /// groups. Only RegularExpression patterns do this; a plain literal
      /// pattern (e.g. compiled for IgnoreCase) keeps `$n` verbatim.
      expand_dollar: bool,
      /// Back-reference constraints (repeated pattern names must capture equal
      /// substrings), e.g. from `x_ ~~ x_`. Empty for literal/regex patterns.
      constraints: Vec<(String, String)>,
    },
    /// Regex pattern with a delayed replacement expression (RuleDelayed).
    /// Captured named groups are substituted into the expression before evaluation.
    /// `condition` is the optional `/;` test (`patt /; test`): when present,
    /// the captured names are substituted into it and it must evaluate to
    /// `True` for the match to apply.
    RegexDelayed {
      regex: WoxiRegex,
      replacement_expr: Expr,
      condition: Option<Expr>,
      /// Back-reference constraints (see `Regex::constraints`).
      constraints: Vec<(String, String)>,
      /// Whether `$0`/`$1`/… in the replacement expand to capture groups.
      /// Only a RegularExpression pattern has them; a literal or symbolic
      /// string pattern leaves `$1` alone.
      expand_dollar: bool,
    },
  }

  fn extract_rule(
    expr: &Expr,
    ignore_case: bool,
  ) -> Result<ReplaceRule, InterpreterError> {
    let (pattern_expr, replacement_expr, is_delayed) = match expr {
      Expr::Rule {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), false),
      Expr::RuleDelayed {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref(), true),
      _ => {
        return Err(InterpreterError::EvaluationError(
          "StringReplace: rules must be of the form pattern -> replacement"
            .into(),
        ));
      }
    };

    // A non-string replacement (e.g. `"b" -> 5`) must be preserved as an
    // expression rather than coerced to text, so that the final result becomes
    // a StringExpression. Such rules are routed through the RegexDelayed path
    // (which keeps the replacement as an Expr) even when they are immediate
    // Rules — a constant Expr simply evaluates to itself for each match.
    let replacement_is_string = matches!(replacement_expr, Expr::String(_));

    // Unwrap a `/;` condition on the pattern: `patt /; test` parses to
    // `Condition[patt, test]`. A conditional pattern must evaluate its test
    // for each candidate match, so route it through `RegexDelayed` (with the
    // test attached) regardless of the replacement's shape.
    if let Expr::FunctionCall { name, args } = pattern_expr
      && name == "Condition"
      && args.len() == 2
    {
      let inner_pattern = &args[0];
      let test = &args[1];
      let (regex_str, constraints) =
        string_pattern_to_regex_with_state(inner_pattern).ok_or_else(|| {
          InterpreterError::EvaluationError(
            "StringReplace: unsupported conditional pattern".into(),
          )
        })?;
      let regex_str = if ignore_case {
        format!("(?i){regex_str}")
      } else {
        regex_str
      };
      let re = compile_regex(&regex_str).map_err(|e| {
        InterpreterError::EvaluationError(format!(
          "StringReplace: invalid pattern regex: {e}"
        ))
      })?;
      return Ok(ReplaceRule::RegexDelayed {
        regex: re,
        replacement_expr: replacement_expr.clone(),
        condition: Some(test.clone()),
        constraints,
        expand_dollar: false,
      });
    }

    // For simple string literals, use direct matching. A delayed rule (:>)
    // still has to evaluate its RHS for each match, so compile the escaped
    // literal as a regex and route it through RegexDelayed. With IgnoreCase,
    // compile the escaped literal as a case-insensitive regex instead.
    if let Expr::String(pat_str) = pattern_expr {
      // The empty string matches between every two characters and at both
      // ends (`StringReplace["ab", "" -> "-"]` is `-a-b-`), which only the
      // regex paths model.
      if is_delayed || !replacement_is_string {
        let prefix = if ignore_case { "(?i)" } else { "" };
        let re =
          compile_regex(&format!("{}{}", prefix, regex::escape(pat_str)))
            .map_err(|e| {
              InterpreterError::EvaluationError(format!(
                "StringReplace: invalid pattern regex: {e}"
              ))
            })?;
        return Ok(ReplaceRule::RegexDelayed {
          regex: re,
          replacement_expr: replacement_expr.clone(),
          condition: None,
          constraints: Vec::new(),
          expand_dollar: false,
        });
      }
      let replacement = expr_to_str(replacement_expr);
      if ignore_case || pat_str.is_empty() {
        let prefix = if ignore_case { "(?i)" } else { "" };
        let re = compile_regex(&format!("{prefix}{}", regex::escape(pat_str)))
          .map_err(|e| {
            InterpreterError::EvaluationError(format!(
              "StringReplace: invalid pattern regex: {e}"
            ))
          })?;
        return Ok(ReplaceRule::Regex {
          regex: re,
          replacement,
          expand_dollar: false,
          constraints: Vec::new(),
        });
      }
      return Ok(ReplaceRule::Simple {
        pattern: pat_str.clone(),
        replacement,
      });
    }

    // For complex patterns (Alternatives, StringExpression, etc.), use regex
    if let Some((regex_str, constraints)) =
      string_pattern_to_regex_with_state(pattern_expr)
    {
      let regex_str = if ignore_case {
        format!("(?i){regex_str}")
      } else {
        regex_str
      };
      let re = compile_regex(&regex_str).map_err(|e| {
        InterpreterError::EvaluationError(format!(
          "StringReplace: invalid pattern regex: {e}"
        ))
      })?;

      // Delayed rules (:>) evaluate their RHS for each match (after
      // substituting any named captures), so route them through RegexDelayed
      // even when the pattern has no capture groups — otherwise a constant
      // RHS like `LetterCharacter :> ToUpperCase["x"]` is inserted unevaluated.
      // A *plain-string* RHS is constant, so the delayed/immediate distinction
      // is moot: route it like a Rule below so `$1`/`$2` backreferences expand
      // (RegularExpression["(a)(b)"] :> "$2$1" -> "ba", matching wolframscript).
      // A RegularExpression pattern is what gives `$1`… their meaning, and
      // the expansion happens before the right-hand side is evaluated —
      // `RegularExpression["(b)"] :> "<" <> "$1" <> ">"` gives "<b>".
      let from_regular_expression = matches!(
        pattern_expr,
        Expr::FunctionCall { name, .. } if name == "RegularExpression"
      );
      if !replacement_is_string {
        return Ok(ReplaceRule::RegexDelayed {
          regex: re,
          replacement_expr: replacement_expr.clone(),
          condition: None,
          constraints,
          expand_dollar: from_regular_expression,
        });
      }

      // For Rule (->), also substitute captured names into the replacement
      // as strings before returning
      if re.capture_names().iter().flatten().next().is_some() {
        return Ok(ReplaceRule::RegexDelayed {
          regex: re,
          replacement_expr: replacement_expr.clone(),
          condition: None,
          constraints,
          expand_dollar: from_regular_expression,
        });
      }

      let replacement = expr_to_str(replacement_expr);
      return Ok(ReplaceRule::Regex {
        regex: re,
        replacement,
        // Regex capture-group backreferences ($1, $2, …) are a
        // RegularExpression feature.
        expand_dollar: matches!(
          pattern_expr,
          Expr::FunctionCall { name, .. } if name == "RegularExpression"
        ),
        constraints,
      });
    }

    // Fallback: try expr_to_str for identifiers etc.
    let pat_str = expr_to_str(pattern_expr);
    let replacement = expr_to_str(replacement_expr);
    if ignore_case && !pat_str.is_empty() {
      let re = compile_regex(&format!("(?i){}", regex::escape(&pat_str)))
        .map_err(|e| {
          InterpreterError::EvaluationError(format!(
            "StringReplace: invalid pattern regex: {e}"
          ))
        })?;
      return Ok(ReplaceRule::Regex {
        regex: re,
        replacement,
        expand_dollar: false,
        constraints: Vec::new(),
      });
    }
    Ok(ReplaceRule::Simple {
      pattern: pat_str,
      replacement,
    })
  }

  // Collect all rules into a vec
  let rules: Vec<ReplaceRule> = match &args[1] {
    Expr::List(rule_list) => {
      let mut v = Vec::new();
      for rule in rule_list {
        v.push(extract_rule(rule, ignore_case)?);
      }
      v
    }
    rule => vec![extract_rule(rule, ignore_case)?],
  };

  // Scan-based replacement: scan left-to-right, at each position try each rule.
  //
  // The result is a list of ordered segments: runs of literal/string text are
  // accumulated into `buffer`, while a delayed replacement whose RHS evaluates
  // to a *non-string* (e.g. `n :> StringLength[n]` yielding an integer) flushes
  // the buffer and is pushed as its own segment. Adjacent strings coalesce
  // naturally because they share the same buffer. The caller joins an
  // all-string result into a single String, or wraps a mixed result in
  // StringExpression — matching wolframscript, which returns e.g.
  // StringReplace["abc", "b" -> 5] = StringExpression["a", 5, "c"].
  fn scan_replace(
    s: &str,
    rules: &[ReplaceRule],
    max: Option<usize>,
  ) -> Result<Vec<Expr>, InterpreterError> {
    let mut segments: Vec<Expr> = Vec::new();
    let mut buffer = String::new();
    let mut count = 0usize;
    let mut i = 0;
    // The first rule, in the order given, that matches at `pos`: the length
    // it matches (possibly zero) and its replacement.
    fn match_at(
      s: &str,
      rules: &[ReplaceRule],
      pos: usize,
    ) -> Result<Option<(usize, Expr)>, InterpreterError> {
      for rule in rules {
        match rule {
          ReplaceRule::Simple {
            pattern,
            replacement,
          } => {
            if s[pos..].starts_with(pattern.as_str()) {
              return Ok(Some((
                pattern.len(),
                Expr::String(replacement.clone()),
              )));
            }
          }
          ReplaceRule::Regex {
            regex,
            replacement,
            expand_dollar,
            constraints,
          } => {
            // Use captures_at on the full string so anchors like ^ and \b can
            // inspect surrounding characters. Require the match to start
            // exactly at position pos.
            if let Some(caps) = regex.captures_at(s, pos)
              && let Some(m) = caps.get(0)
              && m.start() == pos
              && caps_satisfy_constraints(&caps, constraints)
            {
              let text = if *expand_dollar {
                expand_dollar_replacement(replacement, &caps)
              } else {
                replacement.clone()
              };
              return Ok(Some((m.len(), Expr::String(text))));
            }
          }
          ReplaceRule::RegexDelayed {
            regex,
            replacement_expr,
            condition,
            constraints,
            expand_dollar,
          } => {
            if let Some(caps) = regex.captures_at(s, pos)
              && let Some(m) = caps.get(0)
              && m.start() == pos
              && caps_satisfy_constraints(&caps, constraints)
            {
              // A `/;` condition must hold for this match. Substitute the
              // captured names into it and evaluate; skip the rule otherwise.
              if let Some(cond) = condition {
                let cond_sub = substitute_captures(cond, &caps);
                let cond_val =
                  crate::evaluator::evaluate_expr_to_expr(&cond_sub)?;
                if !matches!(&cond_val, Expr::Identifier(t) if t == "True") {
                  continue;
                }
              }
              // Substitute named captures into the replacement expr, and the
              // numbered backreferences before it is evaluated.
              let mut substituted =
                substitute_captures(replacement_expr, &caps);
              if *expand_dollar {
                substituted = expand_dollar_in_expr(&substituted, &caps);
              }
              let evaluated =
                crate::evaluator::evaluate_expr_to_expr(&substituted)?;
              return Ok(Some((m.len(), evaluated)));
            }
          }
        }
      }
      Ok(None)
    }
    // Scan every position, the end of the string included, where only an
    // empty match (`""`, `WordBoundary`, `EndOfString`) can occur. An empty
    // match inserts its replacement and keeps the character after it
    // (`StringReplace["ab", "" -> "-"]` is `-a-b-`).
    while i <= s.len() {
      let found = if max.is_some_and(|m| count >= m) {
        None
      } else {
        match_at(s, rules, i)?
      };
      if let Some((len, replacement)) = found {
        count += 1;
        // A string replacement joins the running buffer; any other flushes
        // the buffer and becomes its own segment, so the final result is a
        // StringExpression rather than a coerced string.
        if let Expr::String(rs) = &replacement {
          buffer.push_str(rs);
        } else {
          if !buffer.is_empty() {
            segments.push(Expr::String(std::mem::take(&mut buffer)));
          }
          segments.push(replacement);
        }
        if len > 0 {
          i += len;
          continue;
        }
      }
      let Some(ch) = s[i..].chars().next() else {
        break;
      };
      buffer.push(ch);
      i += ch.len_utf8();
    }
    if !buffer.is_empty() {
      segments.push(Expr::String(buffer));
    }
    Ok(segments)
  }

  Ok(join_replacement_segments(scan_replace(
    &s,
    &rules,
    max_replacements,
  )?))
}

/// StringReplaceList[s, rules] / StringReplaceList[s, rules, n]
///
/// One result per *individual* match: the whole subject with just that single
/// match replaced. The matches are enumerated exactly the way `Overlaps -> All`
/// reports them — every span at every start position from left to right, with
/// the rules tried in their written order within one start position — so a
/// variable-length pattern contributes one result per length it can take:
/// `StringReplaceList["abcd", __ -> "X"]` is
/// `{X, Xd, Xcd, Xbcd, aX, aXd, aXcd, abX, abXd, abcX}`. `n` keeps only the
/// first `n` results.
pub fn string_replace_list_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let call = || unevaluated("StringReplaceList", args);

  // The optional count limit. `Infinity` means unlimited; an option rule (or a
  // list of them) in the third slot is not a count. Anything else is refused.
  let mut max_results = usize::MAX;
  match args.get(2) {
    None => {}
    Some(Expr::Integer(n)) if *n >= 0 => max_results = *n as usize,
    Some(Expr::Identifier(id)) if id == "Infinity" => {}
    Some(Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)) => {}
    Some(_) => {
      crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("StringReplaceList::innf: Non-negative integer or Infinity expected at position 3 in ".to_string()),
crate::syntax::MessagePiece::Expr(&call()),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
      return Ok(call());
    }
  }

  // A list of strings gives one result list per string.
  if let Expr::List(items) = &args[0] {
    let mut per_string = Vec::with_capacity(items.len());
    for item in items {
      let mut inner = args.to_vec();
      inner[0] = item.clone();
      per_string.push(string_replace_list_ast(&inner)?);
    }
    return Ok(Expr::List(per_string.into()));
  }
  let s = expr_to_str(&args[0]);

  // An empty rule list leaves the subject alone.
  if matches!(&args[1], Expr::List(items) if items.is_empty()) {
    return Ok(args[0].clone());
  }
  // Every rule has to be a replacement rule. wolframscript names the *last*
  // offending element in the message and leaves the call unevaluated.
  let is_rule =
    |e: &Expr| matches!(e, Expr::Rule { .. } | Expr::RuleDelayed { .. });
  let offender = match &args[1] {
    Expr::List(items) => items.iter().rev().find(|i| !is_rule(i)),
    other if !is_rule(other) => Some(other),
    _ => None,
  };
  if let Some(offender) = offender {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "StringReplaceList::srep: ",
      offender,
      " is not a valid string replacement rule.",
    ));
    return Ok(call());
  }
  let Some(rules) = extract_cases_rules(&args[1]) else {
    return Ok(call());
  };

  let ignore_case = has_ignore_case_option(args);
  let mut results: Vec<Expr> = Vec::with_capacity(max_results.min(16));
  for m in all_rule_matches(&s, &rules, ignore_case, max_results)? {
    let mut substituted = substitute_captures(m.rhs, &m.caps);
    if m.expand_dollar {
      substituted = expand_dollar_in_expr(&substituted, &m.caps);
    }
    let replacement = crate::evaluator::evaluate_expr_to_expr(&substituted)?;
    // The result is the subject with only this match replaced. Empty flanks
    // are dropped so a non-string replacement gives StringExpression[5, "bc"]
    // rather than StringExpression["", 5, "bc"].
    let (bs, be) = m.span;
    let segments: Vec<Expr> =
      [str_expr(&s[..bs]), replacement, str_expr(&s[be..])]
        .into_iter()
        .filter(|seg| !matches!(seg, Expr::String(t) if t.is_empty()))
        .collect();
    results.push(join_replacement_segments(segments));
  }
  Ok(Expr::List(results.into()))
}

/// Coalesce the ordered segments a replacement produced into its result. An
/// all-string result (the common case) joins into a single String; a result
/// containing any non-string segment stays a `StringExpression`, matching
/// wolframscript's `StringReplace["abc", "b" -> 5]` =
/// `StringExpression["a", 5, "c"]`.
fn join_replacement_segments(segments: Vec<Expr>) -> Expr {
  if segments.iter().any(|e| !matches!(e, Expr::String(_))) {
    return call("StringExpression", segments);
  }
  let mut joined = String::new();
  for seg in &segments {
    if let Expr::String(s) = seg {
      joined.push_str(s);
    }
  }
  Expr::String(joined)
}

/// ToUpperCase[s] - converts string to uppercase
pub fn to_upper_case_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ToUpperCase expects exactly 1 argument".into(),
    ));
  }
  // Thread over lists (including nested lists) like Wolfram does.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| to_upper_case_ast(std::slice::from_ref(item)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // Only a string is transformed. Any other expression (number, symbol, …)
  // stays unevaluated — wolframscript emits no message and leaves the call as
  // is (e.g. ToUpperCase[x] echoes, it does not uppercase the symbol name).
  if let Expr::String(s) = &args[0] {
    return Ok(Expr::String(s.to_uppercase()));
  }
  Ok(unevaluated("ToUpperCase", args))
}

/// ToLowerCase[s] - converts string to lowercase
pub fn to_lower_case_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "ToLowerCase expects exactly 1 argument".into(),
    ));
  }
  // Thread over lists (including nested lists) like Wolfram does.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| to_lower_case_ast(std::slice::from_ref(item)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // Only a string is transformed; any other expression stays unevaluated.
  if let Expr::String(s) = &args[0] {
    return Ok(Expr::String(s.to_lowercase()));
  }
  Ok(unevaluated("ToLowerCase", args))
}

/// Characters[s] - converts string to list of characters
pub fn characters_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Characters expects exactly 1 argument".into(),
    ));
  }
  // Thread over lists like Wolfram does.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| characters_ast(std::slice::from_ref(item)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // Only a string yields a character list. Any other expression (number,
  // symbol, compound expression) stays unevaluated — wolframscript accepts
  // only a string or a list of strings and emits no message otherwise.
  if let Expr::String(s) = &args[0] {
    let chars: Vec<Expr> =
      s.chars().map(|c| Expr::String(c.to_string())).collect();
    return Ok(Expr::List(chars.into()));
  }
  Ok(unevaluated("Characters", args))
}

/// StringRiffle[list] or StringRiffle[list, sep] or StringRiffle[list, {left, sep, right}]
/// or StringRiffle[list, sep_outer, sep_inner, ...] for nested lists.
pub fn string_riffle_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "StringRiffle expects at least 1 argument".into(),
    ));
  }

  // The separators are strings or {left, separator, right} triples of
  // them, checked before the list.
  for (i, sep) in args.iter().enumerate().skip(1) {
    let valid = match sep {
      Expr::String(_) => true,
      Expr::List(parts) => {
        parts.len() == 3 && parts.iter().all(|p| matches!(p, Expr::String(_)))
      }
      _ => false,
    };
    if !valid {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!(
          "StringRiffle::string: String expected at position {} in ",
          i + 1
        ),
        &crate::helpers::unevaluated("StringRiffle", args),
        ".",
      ));
      return Ok(crate::helpers::unevaluated("StringRiffle", args));
    }
  }
  // A non-list first argument reports StringRiffle::list and stays
  // unevaluated (see guard_string_subject); aborting the evaluation here
  // would kill the whole script.
  if let Some(refused) = guard_string_subject("StringRiffle", args) {
    return refused;
  }

  // Build the effective separator list. If none provided, use defaults
  // matching the nesting depth of the input: innermost " ", then "\n",
  // then "\n\n", "\n\n\n", ...
  let owned_default_seps: Vec<Expr>;
  let sep_slice: &[Expr] = if args.len() == 1 {
    let depth = list_depth(&args[0]);
    owned_default_seps = (0..depth)
      .rev()
      .map(|i| match i {
        0 => str_expr(" "),
        n => Expr::String("\n".repeat(n)),
      })
      .collect();
    &owned_default_seps
  } else {
    &args[1..]
  };

  let result = string_riffle_recursive(&args[0], sep_slice)?;
  Ok(Expr::String(result))
}

/// Returns the maximum nesting depth of Lists in `expr`.
/// A non-list has depth 0; `{a, b}` (atoms) has depth 1; `{{a}}` has depth 2.
fn list_depth(expr: &Expr) -> usize {
  match expr {
    Expr::List(items) => 1 + items.iter().map(list_depth).max().unwrap_or(0),
    _ => 0,
  }
}

/// Renders `expr` as a plain string, stripping quotes from string children.
/// Lists are rendered as `{a, b, c}` with elements separated by `", "`.
fn expr_to_plain_string(expr: &Expr) -> String {
  match expr {
    Expr::List(items) => {
      let parts: Vec<String> = items.iter().map(expr_to_plain_string).collect();
      format!("{{{}}}", parts.join(", "))
    }
    _ => expr_to_str(expr),
  }
}

/// Recursively riffle `expr` using `seps` as the separator stack from outer
/// to inner. When `seps` runs out, non-list elements are stringified and
/// list elements are rendered with plain list notation.
fn string_riffle_recursive(
  expr: &Expr,
  seps: &[Expr],
) -> Result<String, InterpreterError> {
  match expr {
    Expr::List(items) if !seps.is_empty() => {
      // Parse the current separator: either a string or a {left, sep, right}
      // triple.
      let (left, sep, right) = match &seps[0] {
        Expr::List(triple) if triple.len() == 3 => (
          expr_to_str(&triple[0]),
          expr_to_str(&triple[1]),
          expr_to_str(&triple[2]),
        ),
        other => (String::new(), expr_to_str(other), String::new()),
      };
      let rest = &seps[1..];
      let parts: Result<Vec<String>, _> = items
        .iter()
        .map(|it| string_riffle_recursive(it, rest))
        .collect();
      Ok(format!("{}{}{}", left, parts?.join(&sep), right))
    }
    _ => Ok(expr_to_plain_string(expr)),
  }
}

/// StringPosition[s, sub] - find all positions of substring
pub fn string_position_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "StringPosition expects at least 2 arguments".into(),
    ));
  }

  // Thread over a list of strings in the first argument.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|s| {
        let mut call = vec![s.clone()];
        call.extend(args[1..].iter().cloned());
        string_position_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  let s = expr_to_str(&args[0]);
  // Trailing arguments: an optional count limit (Integer) and/or an
  // `Overlaps -> True | False | All` option. StringPosition reports
  // overlapping matches by default.
  let mut max_results: Option<usize> = None;
  let overlaps = parse_overlaps_option(&args[2..], Overlaps::Yes);
  for a in &args[2..] {
    if !matches!(a, Expr::Rule { .. })
      && let Ok(n) = expr_to_int(a)
    {
      max_results = Some(n as usize);
    }
  }
  // Every pattern of a list matches for itself; at one start the matches come
  // in the order of the patterns, and equal ones are all listed.
  if let Expr::List(patterns) = &args[1]
    && patterns.len() > 1
  {
    let mut found: Vec<(i128, Expr)> = Vec::new();
    for pattern in patterns {
      let mut call = vec![args[0].clone(), pattern.clone()];
      call.extend(
        args[2..]
          .iter()
          .filter(|a| {
            crate::syntax::is_rule_expr(a)
              && (overlaps != Overlaps::No
                || !matches!(crate::functions::expr_form::rule_parts(a),
                  Some((Expr::Identifier(o), ..)) if o == "Overlaps"))
          })
          .cloned(),
      );
      let Expr::List(ref spans) = string_position_ast(&call)? else {
        return Ok(unevaluated("StringPosition", args));
      };
      for span in spans {
        if let Expr::List(ends) = span
          && let Some(Expr::Integer(start)) = ends.first()
        {
          found.push((*start, span.clone()));
        }
      }
    }
    found.sort_by_key(|(start, _)| *start);
    if overlaps == Overlaps::No {
      // The first match at each start that is past the one before.
      let mut next = 1;
      found.retain(|(start, span)| {
        let keep = *start >= next;
        if keep
          && let Expr::List(ends) = span
          && let Some(Expr::Integer(end)) = ends.get(1)
        {
          next = end + 1;
        }
        keep
      });
    }
    found.truncate(max_results.unwrap_or(usize::MAX));
    return Ok(Expr::List(
      found
        .into_iter()
        .map(|(_, span)| span)
        .collect::<Vec<_>>()
        .into(),
    ));
  }
  // IgnoreCase -> True makes the pattern match regardless of case: the regex
  // path gets the `(?i)` flag and the literal path compares case-folded.
  let ignore_case = has_ignore_case_option(args);

  // Resolve the pattern to a regex. Plain string literals (and lists of
  // them) use the exact literal path below; RegularExpression and every other
  // string pattern (character classes, Alternatives, `_?test`, lists
  // containing patterns, …) go through the shared pattern → regex converter.
  let (regex_pat, pat_constraints): (Option<String>, Vec<(String, String)>) =
    if let Some(rp) = extract_regex_pattern(&args[1]) {
      (Some(rp), Vec::new())
    } else if is_literal_string_pattern(&args[1]) {
      (None, Vec::new())
    } else if let Some((rp, c)) = string_pattern_to_regex_with_state(&args[1]) {
      (Some(rp), c)
    } else {
      (None, Vec::new())
    };

  let s_chars: Vec<char> = s.chars().collect();
  // For each match: (start_index_0based, length_in_chars)
  let mut raw_matches: Vec<(usize, usize)> = Vec::new();

  // Bare conditional pattern: `patt /; test`. Match the inner pattern at each
  // position and keep the span only when the `/;` test (with captures
  // substituted in) evaluates to True.
  if let Expr::FunctionCall { name, args: cargs } = &args[1]
    && name == "Condition"
    && cargs.len() == 2
    && let Some((regex_str, _)) = string_pattern_to_regex_with_state(&cargs[0])
  {
    let test = &cargs[1];
    let pat = if ignore_case {
      format!("(?i){regex_str}")
    } else {
      regex_str
    };
    if let Ok(re) = compile_regex(&pat) {
      for start_char in 0..s_chars.len() {
        let byte_offset: usize =
          s_chars[..start_char].iter().map(|c| c.len_utf8()).sum();
        if let Some(caps) = re.captures_at(&s, byte_offset)
          && let Some(m) = caps.get(0)
          && m.start() == byte_offset
          && !m.as_str().is_empty()
        {
          let test_sub = substitute_captures(test, &caps);
          let test_val = crate::evaluator::evaluate_expr_to_expr(&test_sub)?;
          if matches!(&test_val, Expr::Identifier(t) if t == "True") {
            raw_matches.push((start_char, m.as_str().chars().count()));
          }
        }
      }
    }
  } else if let Some(pat) = regex_pat.as_ref() {
    // Regex-based matching: find all overlapping matches
    let pat = if ignore_case {
      format!("(?i){pat}")
    } else {
      pat.clone()
    };
    if overlaps == Overlaps::All {
      // Every match at every start position, already in report order.
      let byte_to_char: std::collections::HashMap<usize, usize> = s
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(s.len()))
        .enumerate()
        .map(|(ci, bi)| (bi, ci))
        .collect();
      let spans = all_overlap_spans(&pat, &pat_constraints, &s)?;
      let mut positions = Vec::new();
      for (bs, be) in spans {
        if let Some(max) = max_results
          && positions.len() >= max
        {
          break;
        }
        let start = byte_to_char[&bs];
        let end = byte_to_char[&be];
        positions.push(Expr::List(
          vec![
            Expr::Integer((start + 1) as i128),
            Expr::Integer(end as i128),
          ]
          .into(),
        ));
      }
      return Ok(Expr::List(positions.into()));
    }
    if let Ok(re) = compile_regex(&pat) {
      // Every start position, the end of the string included, matched in
      // the context of the whole string (so `WordBoundary` sees the
      // character before it). An empty match counts too, as in
      // wolframscript: `StringPosition["ab", StartOfString]` is {{1, 0}}.
      let mut byte_offset = 0usize;
      for start_char in 0..=s_chars.len() {
        if let Some(caps) = re.captures_at(&s, byte_offset)
          && let Some(m) = caps.get(0)
          && m.start() == byte_offset
          && caps_satisfy_constraints(&caps, &pat_constraints)
        {
          let match_chars = m.as_str().chars().count();
          raw_matches.push((start_char, match_chars));
        }
        if let Some(c) = s_chars.get(start_char) {
          byte_offset += c.len_utf8();
        }
      }
    }
  } else {
    // Literal substring matching
    let subs: Vec<String> = match &args[1] {
      Expr::List(items) => {
        let mut v = Vec::with_capacity(items.len());
        for it in items {
          v.push(expr_to_str(it));
        }
        v
      }
      _ => vec![expr_to_str(&args[1])],
    };

    for sub in &subs {
      if sub.is_empty() {
        // An empty pattern matches (with length 0) before every character and
        // once after the last, giving the n+1 positions {i, i-1} — matching
        // wolframscript's `StringPosition["ab", ""]` -> {{1,0},{2,1},{3,2}}.
        for i in 0..=s_chars.len() {
          raw_matches.push((i, 0));
        }
        continue;
      }
      let sub_chars: Vec<char> = sub.chars().collect();
      if sub_chars.len() > s_chars.len() {
        continue;
      }
      for i in 0..=s_chars.len() - sub_chars.len() {
        let mut matched = true;
        for (j, &sub_char) in sub_chars.iter().enumerate() {
          let c = s_chars[i + j];
          let eq = c == sub_char
            || (ignore_case && c.to_lowercase().eq(sub_char.to_lowercase()));
          if !eq {
            matched = false;
            break;
          }
        }
        if matched {
          raw_matches.push((i, sub_chars.len()));
        }
      }
    }
  }

  // Sort by start position, then by length, and drop duplicates so that
  // multiple alternatives matching at the same span don't yield repeats.
  raw_matches.sort_unstable();
  raw_matches.dedup();

  // `Overlaps -> False` keeps matches greedily left-to-right, skipping any
  // that begin before the end of the previously kept match.
  if !overlaps.overlapping() {
    let mut filtered: Vec<(usize, usize)> = Vec::new();
    let mut next_start = 0usize;
    for (start, len) in raw_matches {
      if start >= next_start {
        filtered.push((start, len));
        next_start = start + len;
      }
    }
    raw_matches = filtered;
  }

  let mut positions = Vec::new();
  for (start, len) in raw_matches {
    if let Some(max) = max_results
      && positions.len() >= max
    {
      break;
    }
    let s1 = (start + 1) as i128;
    let e1 = (start + len) as i128;
    positions.push(Expr::List(
      vec![Expr::Integer(s1), Expr::Integer(e1)].into(),
    ));
  }

  Ok(Expr::List(positions.into()))
}

/// StringMatchQ[s, pattern] - test if string matches pattern
/// StringMatchQ[s, pattern, IgnoreCase -> True] - case-insensitive
pub fn string_match_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "StringMatchQ expects 2 or 3 arguments".into(),
    ));
  }

  // Thread over a list of strings: StringMatchQ[{s1, s2, ...}, pat]
  // returns {StringMatchQ[s1, pat], StringMatchQ[s2, pat], ...}.
  if let Expr::List(items) = &args[0] {
    let mut result: Vec<Expr> = Vec::with_capacity(items.len());
    for item in items {
      let mut sub_args: Vec<Expr> = Vec::with_capacity(args.len());
      sub_args.push(item.clone());
      sub_args.extend(args[1..].iter().cloned());
      result.push(string_match_q_ast(&sub_args)?);
    }
    return Ok(Expr::List(result.into()));
  }

  let ignore_case = has_ignore_case_option(args);
  let s = if ignore_case {
    expr_to_str(&args[0]).to_lowercase()
  } else {
    expr_to_str(&args[0])
  };

  // Conditional pattern: `patt /; test`. The whole string must match the
  // inner pattern, and the `/;` test (with the named captures substituted
  // in) has to evaluate to True.
  if let Expr::FunctionCall { name, args: cargs } = &args[1]
    && name == "Condition"
    && cargs.len() == 2
    && let Some((regex_str, constraints)) =
      string_match_pattern_to_regex_with_state(&cargs[0])
  {
    let case_flag = if ignore_case { "(?i)" } else { "" };
    let re =
      compile_regex(&format!("{case_flag}^(?:{regex_str})$")).map_err(|e| {
        InterpreterError::EvaluationError(format!(
          "Invalid string pattern: {e}"
        ))
      })?;
    // Match against the original string so the captures keep their case.
    let original = expr_to_str(&args[0]);
    let Some(caps) = re.captures(&original) else {
      return Ok(bool_expr(false));
    };
    if !caps_satisfy_constraints(&caps, &constraints) {
      return Ok(bool_expr(false));
    }
    let test_sub = substitute_captures(&cargs[1], &caps);
    let test_val = crate::evaluator::evaluate_expr_to_expr(&test_sub)?;
    return Ok(bool_expr(
      matches!(&test_val, Expr::Identifier(t) if t == "True"),
    ));
  }

  // Try pattern-based matching (DigitCharacter, LetterCharacter, Repeated, etc.)
  if let Some((regex_str, constraints)) =
    string_match_pattern_to_regex_with_state(&args[1])
  {
    let case_flag = if ignore_case { "(?i)" } else { "" };
    let full_regex = format!("{case_flag}^(?:{regex_str})$");
    let re = compile_regex(&full_regex).map_err(|e| {
      InterpreterError::EvaluationError(format!("Invalid string pattern: {e}"))
    })?;
    let result = full_match_with_constraints(&re, &constraints, &s);
    return Ok(bool_expr(result));
  }

  // Try RegularExpression pattern
  if let Some(pat) = extract_regex_pattern(&args[1]) {
    let case_flag = if ignore_case { "(?i)" } else { "" };
    let full_regex = format!("{case_flag}^(?:{pat})$");
    let re = compile_regex(&full_regex).map_err(|e| {
      InterpreterError::EvaluationError(format!("Invalid regex: {e}"))
    })?;
    return Ok(bool_expr(re.is_match(&s)));
  }

  // Fall back to string-based wildcard matching
  let pattern_str = if ignore_case {
    expr_to_str(&args[1]).to_lowercase()
  } else {
    expr_to_str(&args[1])
  };
  let matches = wildcard_match(&s, &pattern_str);
  Ok(bool_expr(matches))
}

/// Simple wildcard matching
fn wildcard_match(s: &str, pattern: &str) -> bool {
  let s_chars: Vec<char> = s.chars().collect();
  let p_chars: Vec<char> = pattern.chars().collect();

  fn is_non_uppercase(c: char) -> bool {
    !c.is_ascii_uppercase()
  }

  fn match_helper(s: &[char], p: &[char]) -> bool {
    match (s.is_empty(), p.is_empty()) {
      (true, true) => true,
      (_, true) => false,
      (true, false) => p.iter().all(|&c| c == '*'),
      (false, false) => match p[0] {
        '*' => match_helper(s, &p[1..]) || match_helper(&s[1..], p),
        '@' => {
          if !is_non_uppercase(s[0]) {
            return false;
          }
          match_helper(&s[1..], &p[1..]) || match_helper(&s[1..], p)
        }
        c => s[0] == c && match_helper(&s[1..], &p[1..]),
      },
    }
  }

  match_helper(&s_chars, &p_chars)
}

/// StringReverse[s] - reverse the string
pub fn string_reverse_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "StringReverse expects exactly 1 argument".into(),
    ));
  }
  // Thread over lists (including nested lists) like Wolfram does.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| string_reverse_ast(std::slice::from_ref(item)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // Only a string is reversed. Any other expression emits StringReverse::string
  // and stays unevaluated (matching Wolfram, which reports the offending value
  // as `StringReverse[value]` at position 1).
  if let Expr::String(s) = &args[0] {
    return Ok(Expr::String(s.chars().rev().collect()));
  }
  let unevaluated = unevaluated("StringReverse", args);
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "StringReverse::string: String expected at position 1 in ",
    &unevaluated,
    ".",
  ));
  Ok(unevaluated)
}

/// StringRepeat[s, n] - repeat string n times
pub fn string_repeat_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "StringRepeat expects 2 or 3 arguments".into(),
    ));
  }
  let s = expr_to_str(&args[0]);
  // Both counts have to be whole and not negative; zero is allowed and
  // gives the empty string, despite what the message calls for.
  let count = |position: usize| -> Option<usize> {
    let value = expr_to_int(&args[position - 1])
      .ok()
      .filter(|n| *n >= 0 && i64::try_from(*n).is_ok());
    if value.is_none() {
      use crate::syntax::MessagePiece;
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        MessagePiece::Text(format!(
          "StringRepeat::intp: Positive integer expected at position \
           {position} in "
        )),
        MessagePiece::Expr(&unevaluated("StringRepeat", args)),
        MessagePiece::Text(".".into()),
      ]));
    }
    value.map(|n| n as usize)
  };
  let Some(n) = count(2) else {
    return Ok(unevaluated("StringRepeat", args));
  };
  crate::evaluator::reserve_memory(s.len() as u128 * n as u128)?;
  let repeated = s.repeat(n);
  if args.len() == 3 {
    // Third argument is the length to truncate to.
    let Some(max_len) = count(3) else {
      return Ok(unevaluated("StringRepeat", args));
    };
    let truncated: String = repeated.chars().take(max_len).collect();
    Ok(Expr::String(truncated))
  } else {
    Ok(Expr::String(repeated))
  }
}

/// StringTrim[s] or StringTrim[s, patt] - trim whitespace or pattern
/// Whether a string pattern holds a `Condition`.
fn pattern_has_condition(pattern: &Expr) -> bool {
  match pattern {
    Expr::FunctionCall { name, args } => {
      name == "Condition" || args.iter().any(pattern_has_condition)
    }
    Expr::List(items) => items.iter().any(pattern_has_condition),
    Expr::BinaryOp { left, right, .. } => {
      pattern_has_condition(left) || pattern_has_condition(right)
    }
    _ => false,
  }
}

/// A `StringTrim` pattern with every condition decided on its own: the
/// pattern it guards where the test is True, `None` where nothing matches.
fn resolve_trim_conditions(
  pattern: &Expr,
) -> Result<Option<Expr>, InterpreterError> {
  let alternatives = |items: &[Expr]| -> Result<Vec<Expr>, InterpreterError> {
    let mut kept = Vec::with_capacity(items.len());
    for item in items {
      kept.extend(resolve_trim_conditions(item)?);
    }
    Ok(kept)
  };
  match pattern {
    Expr::FunctionCall { name, args }
      if name == "Condition" && args.len() == 2 =>
    {
      let test = crate::evaluator::evaluate_expr_to_expr(&args[1])?;
      if matches!(&test, Expr::Identifier(s) if s == "True") {
        resolve_trim_conditions(&args[0])
      } else {
        Ok(None)
      }
    }
    Expr::List(items) => Ok(Some(Expr::List(alternatives(items)?.into()))),
    Expr::FunctionCall { name, args } if name == "Alternatives" => {
      Ok(Some(Expr::List(alternatives(args)?.into())))
    }
    Expr::FunctionCall { name, args } => {
      let kept = alternatives(args)?;
      Ok((kept.len() == args.len()).then(|| call(name, kept)))
    }
    Expr::BinaryOp { op, left, right } => {
      let (l, r) = (
        resolve_trim_conditions(left)?,
        resolve_trim_conditions(right)?,
      );
      if matches!(op, BinaryOperator::Alternatives) {
        return Ok(Some(Expr::List(l.into_iter().chain(r).collect())));
      }
      Ok(l.zip(r).map(|(l, r)| Expr::BinaryOp {
        op: *op,
        left: Box::new(l),
        right: Box::new(r),
      }))
    }
    other => Ok(Some(other.clone())),
  }
}

pub fn string_trim_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "StringTrim expects 1 or 2 arguments".into(),
    ));
  }
  // Thread over list of strings in the first argument.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut call = vec![item.clone()];
        call.extend(args[1..].iter().cloned());
        string_trim_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let s = expr_to_str(&args[0]);

  // A condition is tested without the pattern's variables, as wolframscript
  // does: `x_ /; True` is `x_`, `x_ /; x == "a"` matches nothing.
  if let Some(pattern) = args.get(1)
    && pattern_has_condition(pattern)
  {
    return match resolve_trim_conditions(pattern)? {
      Some(pattern) => string_trim_ast(&[args[0].clone(), pattern]),
      None => Ok(str_expr(&s)),
    };
  }

  if args.len() == 1 {
    Ok(str_expr(s.trim()))
  } else if matches!(&args[1], Expr::List(items) if items.is_empty()) {
    // No alternatives match nothing: nothing is trimmed.
    Ok(str_expr(&s))
  } else if let Expr::String(patt) = &args[1] {
    // Plain string literal: strip one occurrence from each end
    let trimmed = s.strip_prefix(patt.as_str()).unwrap_or(&s);
    let trimmed = trimmed.strip_suffix(patt.as_str()).unwrap_or(trimmed);
    Ok(str_expr(trimmed))
  } else if let Some((regex_pat, constraints)) =
    string_pattern_to_regex_with_state(&args[1])
  {
    // String pattern (Repeated, Whitespace, etc.): use regex, stripping a
    // leading and a trailing match only when it satisfies any back-reference
    // constraints (`x_ ~~ x_`).
    let start_re =
      compile_regex(&format!("^(?:{regex_pat})")).map_err(|e| {
        InterpreterError::EvaluationError(format!("Invalid pattern: {e}"))
      })?;
    let end_re = compile_regex(&format!("(?:{regex_pat})$")).map_err(|e| {
      InterpreterError::EvaluationError(format!("Invalid pattern: {e}"))
    })?;
    let after_start = if let Some(caps) = start_re.captures(&s)
      && let Some(m) = caps.get(0)
      && !m.as_str().is_empty()
      && caps_satisfy_constraints(&caps, &constraints)
    {
      s[m.end()..].to_string()
    } else {
      s.clone()
    };
    let trimmed = if let Some(caps) = end_re.captures(&after_start)
      && let Some(m) = caps.get(0)
      && !m.as_str().is_empty()
      && caps_satisfy_constraints(&caps, &constraints)
    {
      after_start[..m.start()].to_string()
    } else {
      after_start
    };
    Ok(Expr::String(trimmed))
  } else {
    // A pattern no regular expression expresses (`x_?test`): the longest
    // match at the start, then the longest one that ends the rest.
    let matches = |text: &str| -> Result<Option<Vec<(i128, i128)>>, _> {
      let positions = string_position_ast(&[
        str_expr(text),
        args[1].clone(),
        Expr::Rule {
          pattern: Box::new(id_expr("Overlaps")),
          replacement: Box::new(id_expr("All")),
        },
      ])?;
      let Expr::List(positions) = &positions else {
        return Ok::<Option<Vec<(i128, i128)>>, InterpreterError>(None);
      };
      Ok(
        positions
          .iter()
          .map(|p| match p {
            Expr::List(ends) => match ends.as_slice() {
              [Expr::Integer(a), Expr::Integer(b)] => Some((*a, *b)),
              _ => None,
            },
            _ => None,
          })
          .collect(),
      )
    };
    let Some(found) = matches(&s)? else {
      return Ok(unevaluated("StringTrim", args));
    };
    let head = found
      .iter()
      .filter(|(from, _)| *from == 1)
      .map(|(_, to)| *to)
      .max()
      .unwrap_or(0);
    let rest: String = s.chars().skip(head.max(0) as usize).collect();
    let len = rest.chars().count() as i128;
    let tail = matches(&rest)?
      .unwrap_or_default()
      .iter()
      .filter(|(from, to)| *to == len && from <= to)
      .map(|(from, _)| *from)
      .min()
      .unwrap_or(len + 1);
    Ok(Expr::String(rest.chars().take(tail as usize - 1).collect()))
  }
}

/// Substitute named captures into an expression, replacing pattern variable
/// identifiers with matched string values. Every node kind is walked (a
/// curried head such as `"101"[x, y]`, a part, a rule, …), so no capture is
/// left behind as a bare symbol.
fn substitute_captures(expr: &Expr, captures: &Captures) -> Expr {
  match expr {
    Expr::Identifier(name) => {
      if let Some(m) = regex_capture_name(name)
        .as_deref()
        .and_then(|group| captures.name(group))
      {
        str_expr(m.as_str())
      } else {
        expr.clone()
      }
    }
    _ => crate::syntax::map_children(expr, &|child| {
      substitute_captures(child, captures)
    }),
  }
}

/// Convert a string literal of a `StringMatchQ` pattern using Wolfram's
/// metacharacter shorthand: `*` matches any sequence and `@` matches
/// one-or-more non-uppercase characters. A backslash makes a following `*` or
/// `@` literal; every other character (including a lone backslash) is matched
/// literally.
fn string_metachars_to_regex(s: &str) -> String {
  let mut result = String::new();
  let mut chars = s.chars().peekable();
  while let Some(ch) = chars.next() {
    match ch {
      '\\' if matches!(chars.peek(), Some('*' | '@')) => {
        let escaped = chars.next().unwrap();
        result.push_str(&regex::escape(&escaped.to_string()));
      }
      '*' => result.push_str(".*"),
      '@' => result.push_str("[^A-Z]+"),
      _ => result.push_str(&regex::escape(&ch.to_string())),
    }
  }
  result
}

/// Append `?` to every greedy quantifier in `regex` so repetition matches
/// the shortest substring. Skips quantifiers that are already lazy, leaves a
/// standalone `?` (optional) untouched, and never touches escaped literals
/// (e.g. `\*` / `\+`, which are literal characters, not quantifiers).
fn make_non_greedy(regex: &str) -> String {
  let bytes = regex.as_bytes();
  let mut out = String::with_capacity(bytes.len() + 4);
  let mut i = 0;
  while i < bytes.len() {
    let b = bytes[i];
    if b == b'\\' && i + 1 < bytes.len() {
      // Escaped character: copy the backslash and its target verbatim; the
      // escaped char is a literal, never a quantifier.
      out.push('\\');
      out.push(bytes[i + 1] as char);
      i += 2;
      continue;
    }
    out.push(b as char);
    let next = bytes.get(i + 1).copied();
    let make_lazy = match b {
      b'+' | b'*' => next != Some(b'?'),
      b'}' => {
        // Only quantifier `{..}` (not a literal brace) should be lazy.
        // Determine if we're closing a quantifier by scanning backward to
        // the matching `{` and ensuring the content is digits/commas.
        let mut j = i;
        let mut found_open = false;
        while j > 0 {
          j -= 1;
          let c = bytes[j];
          if c == b'{' {
            found_open = true;
            break;
          }
          if !(c.is_ascii_digit() || c == b',') {
            break;
          }
        }
        found_open && next != Some(b'?')
      }
      _ => false,
    };
    if make_lazy {
      out.push('?');
    }
    i += 1;
  }
  out
}

/// Compute the set-difference of two regex character classes (`base \ excluded`)
/// when both are simple bracket forms like `[a-zA-Z0-9\p{L}]`. Returns a
/// regex string representing only the atoms present in `base` but not in
/// `excluded`. Returns None if either side is not a single bracket class.
fn char_class_difference(excluded: &str, base: &str) -> Option<String> {
  let parse = |s: &str| -> Option<Vec<String>> {
    let body = s.strip_prefix('[').and_then(|s| s.strip_suffix(']'))?;
    if body.starts_with('^') {
      // Negated classes are not currently supported here.
      return None;
    }
    let mut atoms: Vec<String> = Vec::new();
    let chars: Vec<char> = body.chars().collect();
    let mut i = 0;
    while i < chars.len() {
      let c = chars[i];
      if c == '\\' && i + 1 < chars.len() {
        // Escape sequence: \p{L}, \w, \d, \s, \\, etc.
        let next = chars[i + 1];
        if next == 'p' || next == 'P' {
          // \p{...} — capture through closing brace.
          let mut j = i + 2;
          if j < chars.len() && chars[j] == '{' {
            while j < chars.len() && chars[j] != '}' {
              j += 1;
            }
            if j < chars.len() {
              j += 1; // include }
              atoms.push(chars[i..j].iter().collect());
              i = j;
              continue;
            }
          }
          atoms.push(format!("\\{next}"));
          i += 2;
          continue;
        }
        atoms.push(format!("\\{next}"));
        i += 2;
        continue;
      }
      // Range like a-z?
      if i + 2 < chars.len() && chars[i + 1] == '-' && chars[i + 2] != ']' {
        atoms.push(format!("{}-{}", c, chars[i + 2]));
        i += 3;
        continue;
      }
      atoms.push(c.to_string());
      i += 1;
    }
    Some(atoms)
  };

  let excluded_atoms = parse(excluded)?;
  let base_atoms = parse(base)?;
  let kept: Vec<String> = base_atoms
    .into_iter()
    .filter(|a| !excluded_atoms.contains(a))
    .collect();
  if kept.is_empty() {
    return Some(r"(?!.)".to_string());
  }
  Some(format!("[{}]", kept.join("")))
}

/// Encode a Wolfram pattern-variable name as a Rust regex named-capture
/// identifier (`[A-Za-z_][A-Za-z0-9_]*`). Characters outside that set —
/// notably the `$` in Module-renamed variables like `x$12` — and `_` itself
/// are escaped as `_<hex>_`, so distinct names stay distinct and the same
/// name always maps to the same group. Returns `None` for names that can't
/// be encoded (non-ASCII), which fall back to a non-capturing group.
fn regex_capture_name(name: &str) -> Option<String> {
  let mut chars = name.chars();
  match chars.next() {
    Some(c) if c.is_ascii_alphabetic() || c == '$' => {}
    _ => return None,
  }
  let mut out = String::with_capacity(name.len() + 2);
  for c in name.chars() {
    if c.is_ascii_alphanumeric() {
      out.push(c);
    } else if c.is_ascii() {
      out.push_str(&format!("_{:x}_", c as u32));
    } else {
      return None;
    }
  }
  Some(out)
}

/// Tracks pattern-variable bindings while translating a Wolfram string
/// pattern to a regex. Repeated pattern names are realized as Wolfram-style
/// back-references: the second occurrence reuses the first occurrence's
/// regex body (so e.g. `x : WordCharacter .. ~~ "-" ~~ x_` matches the same
/// run on both sides of the dash), and the resulting (orig, dup) capture-name
/// pair is recorded so callers can post-filter matches whose captures don't
/// actually agree.
struct PatternState {
  /// Maps a pattern name to the regex body of its first occurrence.
  first_body: std::collections::HashMap<String, String>,
  /// Counter used to name duplicate captures uniquely (`name__dupN`).
  dup_counter: usize,
  /// Pairs `(original_capture_name, duplicate_capture_name)` whose captures
  /// must compare equal for the overall match to be accepted.
  constraints: Vec<(String, String)>,
  /// Whether string literals use the `*`/`@` metacharacter shorthand. Only
  /// `StringMatchQ` patterns do; every other string function matches string
  /// literals verbatim.
  wildcards: bool,
}

impl PatternState {
  fn new() -> Self {
    Self {
      first_body: std::collections::HashMap::new(),
      dup_counter: 0,
      constraints: Vec::new(),
      wildcards: false,
    }
  }
}

/// Public entry point: builds the regex and discards any back-reference
/// constraints (callers that need them should use
/// `string_pattern_to_regex_with_state` instead).
fn string_pattern_to_regex(expr: &Expr) -> Option<String> {
  string_pattern_to_regex_with_state(expr).map(|(s, _)| s)
}

/// Like `string_pattern_to_regex` but also returns the list of `(orig, dup)`
/// capture-name pairs that must agree for a regex match to be considered a
/// real Wolfram pattern match.
fn string_pattern_to_regex_with_state(
  expr: &Expr,
) -> Option<(String, Vec<(String, String)>)> {
  pattern_to_regex_with_state(expr, PatternState::new())
}

/// Like `string_pattern_to_regex_with_state`, but for a `StringMatchQ`
/// pattern, whose string literals use the `*`/`@` metacharacter shorthand
/// wherever they occur (`"a*" | "b*"`, `x : "a*"`, `"a*" ~~ _`, …).
fn string_match_pattern_to_regex_with_state(
  expr: &Expr,
) -> Option<(String, Vec<(String, String)>)> {
  let mut state = PatternState::new();
  state.wildcards = true;
  pattern_to_regex_with_state(expr, state)
}

fn pattern_to_regex_with_state(
  expr: &Expr,
  mut state: PatternState,
) -> Option<(String, Vec<(String, String)>)> {
  let regex = string_pattern_to_regex_inner(expr, &mut state)?;
  // Enable the "dot matches newline" flag so blanks (`.`, `.+`, `.*`) and `*`
  // span newlines, matching Wolfram string patterns — e.g. Shortest[___]
  // stripping a multi-line block comment.
  Some((format!("(?s){regex}"), state.constraints))
}

/// Wrap a regex body in a named capture group. On a repeated name, reuse the
/// first occurrence's regex body (so the duplicate matches the *same* shape
/// as the original) and record a constraint that the captured substrings
/// must compare equal — emulating Wolfram's pattern back-references on top
/// of the Rust `regex` crate, which has no native backreference support.
fn maybe_named_group(
  name: &str,
  body: &str,
  state: &mut PatternState,
) -> String {
  let Some(group) = regex_capture_name(name) else {
    return format!("(?:{body})");
  };
  let name = group.as_str();
  if let Some(first_body) = state.first_body.get(name).cloned() {
    let dup_name = format!("{}__dup{}", name, state.dup_counter);
    state.dup_counter += 1;
    state.constraints.push((name.to_string(), dup_name.clone()));
    format!("(?P<{dup_name}>{first_body})")
  } else {
    state.first_body.insert(name.to_string(), body.to_string());
    format!("(?P<{name}>{body})")
  }
}

/// Do the regex `caps` satisfy all back-reference `constraints` — i.e. every
/// repeated Wolfram pattern name (`x_ ~~ … ~~ x_`) captured equal substrings?
/// The `regex` crate has no native backreferences, so `maybe_named_group`
/// records these `(orig, dup)` capture-name pairs and matching sites verify
/// them here. A missing capture (optional group didn't participate) is treated
/// as satisfied.
fn caps_satisfy_constraints(
  caps: &Captures,
  constraints: &[(String, String)],
) -> bool {
  constraints.iter().all(|(orig, dup)| {
    match (caps.name(orig), caps.name(dup)) {
      (Some(a), Some(b)) => a.as_str() == b.as_str(),
      _ => true,
    }
  })
}

/// The regex source for a string-pattern expression (with the `(?i)`
/// case-insensitivity flag applied when requested) plus its back-reference
/// constraints. Returns `None` when `expr` is not a recognized string pattern.
fn string_pattern_regex_source(
  expr: &Expr,
  ignore_case: bool,
) -> Option<(String, Vec<(String, String)>)> {
  let (regex_str, constraints) = string_pattern_to_regex_with_state(expr)?;
  Some((
    if ignore_case {
      format!("(?i){regex_str}")
    } else {
      regex_str
    },
    constraints,
  ))
}

/// Compile a string-pattern expression to a regex plus its back-reference
/// constraints, applying the `(?i)` case-insensitivity flag when requested.
/// Returns `None` when `expr` is not a recognized string pattern.
fn compile_string_pattern(
  expr: &Expr,
  ignore_case: bool,
) -> Option<Result<(WoxiRegex, Vec<(String, String)>), InterpreterError>> {
  let (regex_str, constraints) =
    string_pattern_regex_source(expr, ignore_case)?;
  Some(
    compile_regex(&regex_str)
      .map(|re| (re, constraints))
      .map_err(|e| {
        InterpreterError::EvaluationError(format!(
          "Invalid string pattern: {e}"
        ))
      }),
  )
}

/// Is `expr` something `ReadString` accepts as a terminator?
///
/// wolframscript takes a string, an `Alternatives` or `StringExpression` of
/// any parts, a blank, and a character class, but refuses a bare anchor or
/// repeat: `ReadString[s, StartOfLine ~~ "c"]` reads, `ReadString[s,
/// StartOfLine]` reports `ReadString::iterm`. The head is what decides —
/// `EndOfLine` alone is refused, `EndOfLine | "\r"` is not.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn is_read_terminator(expr: &Expr) -> bool {
  match expr {
    Expr::String(_) => true,
    Expr::Identifier(name) | Expr::Constant(name) => matches!(
      name.as_str(),
      "DigitCharacter"
        | "LetterCharacter"
        | "WordCharacter"
        | "WhitespaceCharacter"
        | "HexadecimalCharacter"
        | "PunctuationCharacter"
    ),
    Expr::Pattern { .. } => true,
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "StringExpression"
        | "Alternatives"
        | "Blank"
        | "BlankSequence"
        | "BlankNullSequence"
    ),
    _ => false,
  }
}

/// The byte range of the first match of the string pattern `pattern` inside
/// `text`, searching from `from`. `None` when it does not match.
///
/// Anchors are resolved against the whole of `text`, not against the tail
/// being searched, so a `StartOfLine` in the pattern means a real line start.
/// `ReadString` uses this to stop at a pattern terminator.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn first_string_pattern_match(
  text: &str,
  from: usize,
  pattern: &Expr,
) -> Option<std::ops::Range<usize>> {
  let (re, constraints) = compile_string_pattern(pattern, false)?.ok()?;
  let mut i = from;
  loop {
    let caps = re.captures_at(text, i)?;
    let m = caps.get(0)?;
    if caps_satisfy_constraints(&caps, &constraints) {
      return Some(m.range());
    }
    // Step one character past this match's start and look again.
    let next = text[m.start()..].chars().next().map(char::len_utf8)?;
    i = m.start() + next;
    if i > text.len() {
      return None;
    }
  }
}

/// Find all non-empty match spans (byte ranges) of `re` in `s` that satisfy the
/// back-reference `constraints`. Scans left to right; with `overlapping` it
/// advances one character past each match start, otherwise past the whole
/// match. This is the constraint-aware analog of `re.find_iter`.
fn find_constraint_spans(
  re: &WoxiRegex,
  constraints: &[(String, String)],
  s: &str,
  overlapping: bool,
) -> Vec<(usize, usize)> {
  let mut spans = Vec::new();
  let mut i = 0;
  while i < s.len() {
    // The search reports the leftmost match at or after `i`, so no match
    // starts between `i` and it: jump there instead of retrying every
    // character, which was quadratic on a long text with sparse matches
    // (seconds for one `StringContainsQ` on a 500 kB string). No match at
    // all ends the scan.
    let Some(caps) = re.captures_at(s, i) else {
      break;
    };
    let Some(m) = caps.get(0) else {
      break;
    };
    if m.start() > i {
      i = m.start();
      continue;
    }
    let ch = s[i..].chars().next().unwrap();
    if !m.as_str().is_empty() && caps_satisfy_constraints(&caps, constraints) {
      spans.push((m.start(), m.end()));
      i = if overlapping {
        i + ch.len_utf8()
      } else {
        m.end()
      };
    } else {
      i += ch.len_utf8();
    }
  }
  spans
}

/// `find_constraint_spans`, also reporting empty matches — at every
/// position, the end of the string included, and right after a non-empty
/// match — as wolframscript's StringCount does:
/// `StringCount[" a", WordBoundary]` is 2, `StringCount["abc", x___]` 2.
fn find_spans_with_empty(
  re: &WoxiRegex,
  constraints: &[(String, String)],
  s: &str,
  overlapping: bool,
) -> Vec<(usize, usize)> {
  let mut spans = Vec::new();
  let mut i = 0;
  // The search reports the leftmost match at or after `i`, so no match
  // starts between `i` and it: jump there instead of retrying every
  // character (quadratic on a long text with sparse matches). No match at
  // all ends the scan.
  while let Some(caps) = re.captures_at(s, i) {
    let Some(m) = caps.get(0) else {
      break;
    };
    if m.start() > i {
      i = m.start();
      continue;
    }
    let matched = caps_satisfy_constraints(&caps, constraints)
      .then(|| (m.start(), m.end()));
    let step = s[i..].chars().next().map_or(0, char::len_utf8);
    if let Some((start, end)) = matched {
      spans.push((start, end));
      i = if overlapping || end == start {
        i + step
      } else {
        end
      };
      if end == start && step == 0 {
        break;
      }
    } else {
      if step == 0 {
        break;
      }
      i += step;
    }
    if i > s.len() {
      break;
    }
  }
  spans
}

/// The three settings of the `Overlaps` option shared by the string and
/// sequence matching functions.
///
/// * `No` (`Overlaps -> False`) — keep matches greedily left to right, each
///   one starting after the previous match ends.
/// * `Yes` (`Overlaps -> True`) — report the preferred match at every start
///   position, so matches may overlap.
/// * `All` (`Overlaps -> All`) — report *every* match at every start position,
///   not just the preferred one.
///
/// The default differs per function: `StringPosition`/`SequencePosition` report
/// overlapping matches by default, `StringCases`/`StringCount`/`SequenceCases`/
/// `SequenceCount` do not.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Overlaps {
  No,
  Yes,
  All,
}

impl Overlaps {
  /// True when matches may start before the previous one ends.
  pub(crate) fn overlapping(self) -> bool {
    self != Self::No
  }
}

/// Read the `Overlaps -> …` option out of the trailing arguments (which may
/// also hold a count limit or other options), falling back to `default`.
/// Unrecognized settings are ignored, as wolframscript ignores them too.
pub(crate) fn parse_overlaps_option(
  args: &[Expr],
  default: Overlaps,
) -> Overlaps {
  let mut mode = default;
  let mut visit = |arg: &Expr| {
    if let Expr::Rule {
      pattern,
      replacement,
    } = arg
      && matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Overlaps")
      && let Expr::Identifier(v) = replacement.as_ref()
    {
      match v.as_str() {
        "False" => mode = Overlaps::No,
        "True" => mode = Overlaps::Yes,
        "All" => mode = Overlaps::All,
        _ => {}
      }
    }
  };
  for arg in args {
    match arg {
      Expr::List(items) => items.iter().for_each(&mut visit),
      other => visit(other),
    }
  }
  mode
}

/// `pat` wrapped so that it only matches a slice in its entirety — the probe
/// `all_overlap_spans` uses to discover every match length at a start position.
fn anchored_regex(pat: &str) -> Result<WoxiRegex, InterpreterError> {
  compile_regex(&format!("\\A(?:{pat})\\z")).map_err(|e| {
    InterpreterError::EvaluationError(format!("Invalid string pattern: {e}"))
  })
}

/// Every span the pattern `pat` can match in `s`, in the order wolframscript's
/// `Overlaps -> All` reports them: grouped by start position from left to
/// right, and within one start position ordered by the pattern's own
/// preference.
///
/// `Overlaps -> All` asks for all matches rather than the one preferred match
/// per start position, so the single span the regex engine returns is not
/// enough — every candidate end position has to be probed with the pattern
/// anchored at both ends. The engine's preferred span then fixes the order
/// within a start position: longest first when the preferred span is the
/// longest candidate (greedy quantifiers, `Alternatives` written long to
/// short), shortest first otherwise (`Shortest[…]`, alternatives written short
/// to long).
///
/// Returned spans are byte ranges and may be empty, because `___` matches the
/// empty string at every character boundary including the one past the last
/// character. Zero-width assertions other than a leading `StartOfString` or a
/// trailing `EndOfString` (notably `WordBoundary`) are evaluated against the
/// probed slice rather than the whole string.
fn all_overlap_spans(
  pat: &str,
  constraints: &[(String, String)],
  s: &str,
) -> Result<Vec<(usize, usize)>, InterpreterError> {
  let re = compile_regex(pat).map_err(|e| {
    InterpreterError::EvaluationError(format!("Invalid string pattern: {e}"))
  })?;
  let anchored = anchored_regex(pat)?;
  // `\A` / `\z` in the pattern itself would match at the edges of every probed
  // slice, so honor them by pinning the start / end position instead.
  let mut body = pat;
  while let Some(rest) = body.strip_prefix("(?") {
    // Skip leading bare flag groups like `(?s)` / `(?i)`; a `(?:`/`(?s:` group
    // is part of the pattern proper and must stay.
    match rest.find(')') {
      Some(end) if !rest[..end].contains(':') => body = &rest[end + 1..],
      _ => break,
    }
  }
  let pinned_start = body.starts_with("\\A");
  let pinned_end = body.ends_with("\\z");

  let mut bounds: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
  bounds.push(s.len());

  let mut spans: Vec<(usize, usize)> = Vec::new();
  for (bi, &start) in bounds.iter().enumerate() {
    if pinned_start && start != 0 {
      break;
    }
    // Candidate lengths, ascending.
    let mut lens: Vec<usize> = Vec::new();
    for &end in &bounds[bi..] {
      if pinned_end && end != s.len() {
        continue;
      }
      if full_match_with_constraints(&anchored, constraints, &s[start..end]) {
        lens.push(end - start);
      }
    }
    if lens.is_empty() {
      continue;
    }
    let preferred = re
      .captures_at(s, start)
      .filter(|caps| caps_satisfy_constraints(caps, constraints))
      .and_then(|caps| caps.get(0))
      .filter(|m| m.start() == start)
      .map(|m| m.end() - start);
    // The preferred length comes first; when it is the longest candidate the
    // pattern is greedy, so the rest follow descending.
    if preferred != Some(lens[0]) {
      lens.reverse();
    }
    spans.extend(lens.into_iter().map(|len| (start, start + len)));
  }
  Ok(spans)
}

/// One match of one rule, as `Overlaps -> All` enumerates them.
struct RuleMatch<'a> {
  /// Byte range of the matched substring within the subject.
  span: (usize, usize),
  /// Captures of the match, for substituting the rule's right-hand side.
  caps: Captures<'a>,
  /// The rule's right-hand side.
  rhs: &'a Expr,
  /// Whether `$0`/`$1`/… in the right-hand side expand (`RegularExpression`).
  expand_dollar: bool,
}

/// Every match of every rule in `rules`, in the order `Overlaps -> All`
/// reports them: grouped by start position from left to right, with the rules
/// tried in their written order within one start position. At most `limit`
/// matches are returned.
///
/// `rules` holds the `(pattern regex, back-reference constraints, right-hand
/// side, expand `$n`)` tuples that `extract_cases_rules` produces.
fn all_rule_matches<'a>(
  s: &'a str,
  rules: &'a [(String, Vec<(String, String)>, Expr, bool)],
  ignore_case: bool,
  limit: usize,
) -> Result<Vec<RuleMatch<'a>>, InterpreterError> {
  // Per rule: the both-ends-anchored probe and the spans it matches.
  let mut per_rule = Vec::with_capacity(rules.len());
  for (pat, constraints, rhs, expand_dollar) in rules {
    let pat = if ignore_case {
      format!("(?i){pat}")
    } else {
      pat.clone()
    };
    per_rule.push((
      anchored_regex(&pat)?,
      all_overlap_spans(&pat, constraints, s)?,
      rhs,
      *expand_dollar,
    ));
  }
  let mut out: Vec<RuleMatch<'a>> = Vec::new();
  for start in s.char_indices().map(|(i, _)| i).chain([s.len()]) {
    for (anchored, spans, rhs, expand_dollar) in &per_rule {
      for &(bs, be) in spans.iter().filter(|(bs, _)| *bs == start) {
        if out.len() >= limit {
          return Ok(out);
        }
        // The span came from this very probe, so it always matches again; the
        // second pass is only to recover the capture groups.
        let Some(caps) = anchored.captures(&s[bs..be]) else {
          continue;
        };
        out.push(RuleMatch {
          span: (bs, be),
          caps,
          rhs,
          expand_dollar: *expand_dollar,
        });
      }
    }
  }
  Ok(out)
}

/// True if `re` (anchored with `^…$` by the caller) matches all of `s` while
/// satisfying the back-reference `constraints`.
fn full_match_with_constraints(
  re: &WoxiRegex,
  constraints: &[(String, String)],
  s: &str,
) -> bool {
  match re.captures(s) {
    Some(caps) => caps_satisfy_constraints(&caps, constraints),
    None => false,
  }
}

/// True if `re` is a regex body that matches exactly one character — either
/// a single non-metacharacter, or a backslash escape of one character. Used
/// by `Except[c]` to lift the inner pattern into a negated character class
/// (`[^c]`), which composes with `..` quantifiers in the Rust `regex` crate
/// without requiring look-around.
fn is_single_char_atom(re: &str) -> bool {
  let mut chars = re.chars();
  match (chars.next(), chars.next(), chars.next()) {
    (Some(c), None, _) => !"\\^$.|?*+()[]{}".contains(c),
    (Some('\\'), Some(_), None) => true,
    _ => false,
  }
}

/// Convert a Wolfram string pattern expression to a regex pattern string.
/// Returns None if the expression is not a recognized string pattern.
/// The regex for one DatePattern element name, or None for strings that
/// are not element names (they match literally). Ranges are purely
/// numeric — wolframscript accepts "31/4" and "2/30" (no calendar logic)
/// but rejects month 13, day 32, hour 24, minute/second 60.
fn date_pattern_element_regex(name: &str) -> Option<&'static str> {
  // The alternatives run longest first: the engine takes the leftmost one
  // that matches, so `0?[1-9]` ahead of `[12][0-9]` would read only the "1"
  // of a day written "15".
  Some(match name {
    "Year" => "[0-9]{1,4}",
    "Month" => "(?:1[0-2]|0?[1-9])",
    "Day" => "(?:3[01]|[12][0-9]|0?[1-9])",
    "Hour" | "Hour24" => "(?:2[0-3]|1[0-9]|0?[0-9])",
    "Hour12" => "(?:1[0-2]|0?[1-9])",
    "Minute" => "(?:[0-5]?[0-9])",
    "Second" => "(?:[0-5]?[0-9])",
    // Case-insensitive, longest alternatives first so StringCases
    // captures full names.
    "DayName" => {
      "(?i:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun)"
    }
    "MonthName" => {
      "(?i:january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)"
    }
    _ => return None,
  })
}

/// DatePattern[{e1, e2, …}] / DatePattern[{…}, sep] as a regex. Element
/// names become their field regexes; other strings match literally. A
/// single separator (the default class [/-.:], or the given pattern)
/// is required between two adjacent field elements — never next to a
/// literal (wolframscript-verified: "2024-01/05" matches Year/Month/Day,
/// "2024--01--05" and "2024 01 05" do not).
fn date_pattern_to_regex(
  args: &crate::ExprList,
  seen: &mut PatternState,
) -> Option<String> {
  if args.is_empty() || args.len() > 2 {
    return None;
  }
  let Expr::List(items) = &args[0] else {
    return None;
  };
  if items.is_empty() {
    return None;
  }
  let sep = match args.get(1) {
    None => "[/\\-.:]".to_string(),
    Some(sep_pat) => string_pattern_to_regex_inner(sep_pat, seen)?,
  };
  let mut out = String::new();
  let mut prev_was_element = false;
  for item in items {
    let Expr::String(s) = item else {
      return None;
    };
    if let Some(field) = date_pattern_element_regex(s) {
      if prev_was_element {
        out.push_str(&sep);
      }
      out.push_str(field);
      prev_was_element = true;
    } else {
      out.push_str(&regex::escape(s));
      prev_was_element = false;
    }
  }
  Some(out)
}

fn string_pattern_to_regex_inner(
  expr: &Expr,
  seen: &mut PatternState,
) -> Option<String> {
  Some(match expr {
    // A string literal matches literally (so e.g. `"/*" ~~ Shortest[___] ~~
    // "*/"` matches a literal `/*…*/`), except in StringMatchQ patterns,
    // where `*` and `@` are wildcards.
    Expr::String(s) if seen.wildcards => string_metachars_to_regex(s),
    Expr::String(s) => regex::escape(s),

    // Character class patterns and blank patterns
    Expr::Identifier(name) => match name.as_str() {
      "DigitCharacter" => "[0-9]".to_string(),
      "LetterCharacter" => "[a-zA-Z\\p{L}]".to_string(),
      "WhitespaceCharacter" => "\\s".to_string(),
      "Whitespace" => "\\s+".to_string(),
      // Wolfram's `WordCharacter` matches only ASCII letters and digits
      // (verified by `StringMatchQ["ö", WordCharacter]` → False), so don't
      // include the broader `\p{L}` Unicode-letter class here.
      "WordCharacter" => "[a-zA-Z0-9]".to_string(),
      // PunctuationCharacter matches any Unicode punctuation character
      // (general category P) plus the ASCII symbol characters
      // `$ + < = > ^ ` | ~` (which Unicode classifies as symbols, not
      // punctuation, but Wolfram treats as punctuation). Verified against
      // wolframscript across the BMP.
      "PunctuationCharacter" => "(?:\\p{P}|[$+<=>^`|~])".to_string(),
      "HexadecimalCharacter" => "[0-9a-fA-F]".to_string(),
      // NumberString matches an optional leading sign followed by digits
      // with an optional decimal point, or a leading-decimal form like `.5`
      // (no exponent — Wolfram treats `1e5` as two number strings).
      "NumberString" => "[+-]?(?:[0-9]+\\.?[0-9]*|\\.[0-9]+)".to_string(),
      "_" => ".".to_string(), // Blank: any single character
      "__" => ".+".to_string(), // BlankSequence: one or more characters
      "___" => ".*".to_string(), // BlankNullSequence: zero or more characters
      // Position anchors — StringMatchQ already anchors at both ends, so these
      // collapse to empty matches there, but inside patterns used with
      // StringCases/StringReplace they bind to regex anchors.
      "StartOfString" => "\\A".to_string(),
      "EndOfString" => "\\z".to_string(),
      "StartOfLine" => "(?m:^)".to_string(),
      "EndOfLine" => "(?m:$)".to_string(),
      "WordBoundary" => "\\b".to_string(),
      _ => return None,
    },

    // Blank/BlankSequence/BlankNullSequence as Pattern AST nodes
    Expr::Pattern {
      name,
      head: None,
      blank_type,
    } => {
      let inner = match blank_type {
        1 => ".",  // Blank: any single character
        2 => ".+", // BlankSequence: one or more characters
        3 => ".*", // BlankNullSequence: zero or more characters
        _ => return None,
      };
      if name.is_empty() {
        inner.to_string()
      } else {
        maybe_named_group(name, inner, seen)
      }
    }

    // A blank with a character-class predicate test, e.g. `_?LetterQ`,
    // `x_?DigitQ`, `__?UpperCaseQ`. Map the known single-character predicates
    // to the matching regex character class; the blank type controls the
    // repetition (Blank → one char, BlankSequence → one or more, etc.).
    Expr::PatternTest {
      name,
      head: None,
      blank_type,
      test,
    } => {
      let class = match test.as_ref() {
        Expr::Identifier(t) => match t.as_str() {
          "LetterQ" => "[a-zA-Z\\p{L}]",
          "DigitQ" => "[0-9]",
          "UpperCaseQ" => "[A-Z\\p{Lu}]",
          "LowerCaseQ" => "[a-z\\p{Ll}]",
          _ => return None,
        },
        // The characters `resolve_character_tests` found to pass.
        Expr::FunctionCall { name, args } if name == "StringMatchQ" => {
          match args.as_slice() {
            [Expr::FunctionCall { name, args }]
              if name == "RegularExpression" =>
            {
              match args.as_slice() {
                [Expr::String(class)] => class.as_str(),
                _ => return None,
              }
            }
            _ => return None,
          }
        }
        _ => return None,
      };
      let inner = match blank_type {
        1 => class.to_string(),
        2 => format!("{class}+"),
        3 => format!("{class}*"),
        _ => return None,
      };
      if name.is_empty() {
        inner
      } else {
        maybe_named_group(name, &inner, seen)
      }
    }

    // `name : pattern` parses as `Pattern[name, pattern]` — wrap the
    // inner regex in a named capture group so a downstream rule's RHS
    // can refer back to the matched substring.
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      let inner = string_pattern_to_regex_inner(&args[1], seen)?;
      if let Expr::Identifier(var) = &args[0] {
        maybe_named_group(var, &inner, seen)
      } else {
        format!("(?:{inner})")
      }
    }

    // Alternatives as BinaryOp (e.g. pat1 | pat2)
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left,
      right,
    } => {
      let l = string_pattern_to_regex_inner(left, seen)?;
      let r = string_pattern_to_regex_inner(right, seen)?;
      format!("(?:{l}|{r})")
    }

    // Verbatim["s"] is the literal string, wildcards included.
    Expr::FunctionCall { name, args }
      if name == "Verbatim" && matches!(args.as_slice(), [Expr::String(_)]) =>
    {
      let Expr::String(text) = &args[0] else {
        unreachable!()
      };
      regex::escape(text)
    }
    // Alternatives[pat1, pat2, ...] = pat1 | pat2 | ...
    Expr::FunctionCall { name, args }
      if name == "Alternatives" && !args.is_empty() =>
    {
      let parts: Option<Vec<String>> = args
        .iter()
        .map(|a| string_pattern_to_regex_inner(a, seen))
        .collect();
      format!("(?:{})", parts?.join("|"))
    }

    // A list {pat1, pat2, ...} in a string-pattern context is treated as
    // Alternatives[pat1, pat2, ...].
    Expr::List(items) if !items.is_empty() => {
      let parts: Option<Vec<String>> = items
        .iter()
        .map(|a| string_pattern_to_regex_inner(a, seen))
        .collect();
      format!("(?:{})", parts?.join("|"))
    }

    // DatePattern[{elements…}] / DatePattern[{…}, sep] — date fields with
    // separators.
    Expr::FunctionCall { name, args } if name == "DatePattern" => {
      date_pattern_to_regex(args, seen)?
    }

    // StringExpression[pat1, pat2, ...] = pat1 ~~ pat2 ~~ ...
    // PatternSequence[pat1, …] means the same thing in a string pattern: the
    // parts follow one another.
    Expr::FunctionCall { name, args }
      if (name == "StringExpression" || name == "PatternSequence")
        && !args.is_empty() =>
    {
      let parts: Option<Vec<String>> = args
        .iter()
        .map(|a| string_pattern_to_regex_inner(a, seen))
        .collect();
      parts?.join("")
    }

    // Repeated[pat] = pat.. (one or more), and either with a count
    Expr::FunctionCall { name, args }
      if name == "Repeated" && (args.len() == 1 || args.len() == 2)
        || name == "RepeatedNull" && args.len() == 2 =>
    {
      // Wolfram parses `x : pat..` as `Pattern[x, Repeated[pat]]` — `..`
      // binds tighter than `:`. Our parser produces `Repeated[Pattern[x,
      // pat]]` instead. The two are equivalent under matching, but only
      // the outer-Pattern shape captures the *whole* run as `x` rather
      // than just the last single-char match. Rewrite the inner pattern
      // by lifting the named Pattern out so the named capture spans all
      // repetitions.
      let (capture_name, inner_pat) = match &args[0] {
        Expr::FunctionCall {
          name: pn,
          args: pargs,
        } if pn == "Pattern" && pargs.len() == 2 => {
          if let Expr::Identifier(var) = &pargs[0] {
            (Some(var.clone()), &pargs[1])
          } else {
            (None, &args[0])
          }
        }
        _ => (None, &args[0]),
      };
      let base = string_pattern_to_regex_inner(inner_pat, seen)?;
      let body = if args.len() == 1 {
        format!("(?:{base})+")
      } else {
        let (min, max) = crate::evaluator::pattern_matching::repeated_bounds(
          name,
          args.get(1),
        )
        .ok()?;
        let quantifier = match max {
          Some(max) if max == min => format!("{{{min}}}"),
          Some(max) => format!("{{{min},{max}}}"),
          None => format!("{{{min},}}"),
        };
        format!("(?:{base}){quantifier}")
      };
      match capture_name {
        Some(var) => maybe_named_group(&var, &body, seen),
        None => body,
      }
    }

    // RepeatedNull[pat] = pat... (zero or more)
    Expr::FunctionCall { name, args }
      if name == "RepeatedNull" && args.len() == 1 =>
    {
      let (capture_name, inner_pat) = match &args[0] {
        Expr::FunctionCall {
          name: pn,
          args: pargs,
        } if pn == "Pattern" && pargs.len() == 2 => {
          if let Expr::Identifier(var) = &pargs[0] {
            (Some(var.clone()), &pargs[1])
          } else {
            (None, &args[0])
          }
        }
        _ => (None, &args[0]),
      };
      let base = string_pattern_to_regex_inner(inner_pat, seen)?;
      let body = format!("(?:{base})*");
      match capture_name {
        Some(var) => maybe_named_group(&var, &body, seen),
        None => body,
      }
    }

    // RegularExpression["pattern"] - use the regex directly
    Expr::FunctionCall { name, args }
      if name == "RegularExpression" && args.len() == 1 =>
    {
      if let Expr::String(re_str) = &args[0] {
        // The converted pattern runs under `(?s)` so that blanks span
        // newlines, but a PCRE `.` never matches a newline: scope the flag
        // off for the user's regex (`RegularExpression["<.+>"]` stays on
        // one line).
        format!("(?-s:{re_str})")
      } else {
        return None;
      }
    }

    // Shortest[pat] — match the shortest substring (non-greedy).
    Expr::FunctionCall { name, args }
      if name == "Shortest" && args.len() == 1 =>
    {
      let constraints_before = seen.constraints.len();
      let inner = string_pattern_to_regex_inner(&args[0], seen)?;
      if seen.constraints.len() > constraints_before {
        // A duplicate-name back-reference inside Shortest would conflict
        // with non-greedy semantics: the engine would commit to a shortest
        // match that fails the equality post-filter and never try the
        // longer match where both captures agree. Skip the non-greedy
        // rewrite here — the equality constraint already pins down the
        // unique valid match length.
        inner
      } else {
        make_non_greedy(&inner)
      }
    }

    // Longest[pat] — default greedy match; equivalent to pat itself.
    Expr::FunctionCall { name, args }
      if name == "Longest" && args.len() == 1 =>
    {
      string_pattern_to_regex_inner(&args[0], seen)?
    }

    // Except[pattern] — negate a single-character class. Only meaningful
    // when the inner pattern translates to a character-class regex like
    // `[...]` (Except matches exactly one non-matching character).
    Expr::FunctionCall { name, args }
      if name == "Except" && args.len() == 1 =>
    {
      let inner = string_pattern_to_regex_inner(&args[0], seen)?;
      // If the inner regex is already a character class, negate it.
      if let Some(stripped) = inner.strip_prefix('[')
        && let Some(body) = stripped.strip_suffix(']')
      {
        if let Some(neg_body) = body.strip_prefix('^') {
          // Double negation — just drop the ^.
          return Some(format!("[{neg_body}]"));
        }
        return Some(format!("[^{body}]"));
      }
      // Single-character literal (e.g. `]` → `\]`, `a` → `a`): lift into
      // a negated character class so that `Except[c]..` quantifies as
      // `[^c]+` instead of `(?:(?!c).)+`. The Rust `regex` crate has no
      // look-around, so this is the only shape that composes with `..`
      // / `...` quantifiers without errors.
      if is_single_char_atom(&inner) {
        return Some(format!("[^{inner}]"));
      }
      // Otherwise fall back to a regex negative lookahead + any char.
      format!("(?:(?!{inner}).)")
    }

    // Except[c, base] — match `base` but not `c`. The Rust `regex` crate
    // does not support look-around, so realize the set difference at the
    // character-class level: parse both regex character classes into atoms
    // (single chars, ranges, escape classes) and drop any atom from `base`
    // that also appears in `excluded`.
    Expr::FunctionCall { name, args }
      if name == "Except" && args.len() == 2 =>
    {
      let excluded = string_pattern_to_regex_inner(&args[0], seen)?;
      let base = string_pattern_to_regex_inner(&args[1], seen)?;
      char_class_difference(&excluded, &base)?
    }

    _ => return None,
  })
}

/// StringCases[s, patt] - find all substrings matching pattern
pub fn string_cases_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "StringCases expects at least 2 arguments".into(),
    ));
  }
  // A list of strings gives one list of matches per string, so
  // StringCases[{"aba", "cd"}, "a"] is {{"a", "a"}, {}} rather than a single
  // flattened list.
  if let Expr::List(items) = &args[0] {
    let mut per_string = Vec::with_capacity(items.len());
    for item in items {
      let mut rest = args.to_vec();
      rest[0] = item.clone();
      per_string.push(string_cases_ast(&rest)?);
    }
    return Ok(Expr::List(per_string.into()));
  }
  let s = expr_to_str(&args[0]);

  // Parse the optional trailing arguments: a max-count (Integer/Infinity)
  // and/or an `Overlaps -> True | All` option (default: non-overlapping).
  let mut max_count: usize = usize::MAX;
  let mode = parse_overlaps_option(&args[2..], Overlaps::No);
  let overlaps = mode.overlapping();
  for a in &args[2..] {
    match a {
      Expr::Integer(n) if *n >= 0 => max_count = *n as usize,
      Expr::Identifier(id) if id == "Infinity" => max_count = usize::MAX,
      _ => {}
    }
  }
  // IgnoreCase -> True makes every pattern match case-insensitively; it is
  // applied by prefixing the compiled regexes with the `(?i)` flag.
  let ignore_case = has_ignore_case_option(args);
  let with_ci = |pat: &str| -> String {
    if ignore_case {
      format!("(?i){pat}")
    } else {
      pat.to_string()
    }
  };

  // Rule or list of rules: at each position, try each rule's LHS pattern;
  // on a match, emit the (capture-substituted) RHS and advance past it.
  if let Some(rules) = extract_cases_rules(&args[1]) {
    let mut compiled: Vec<(WoxiRegex, Vec<(String, String)>, Expr, bool)> =
      Vec::with_capacity(rules.len());
    for (pat, constraints, rhs, expand_dollar) in &rules {
      let re = compile_regex(&with_ci(pat)).map_err(|e| {
        InterpreterError::EvaluationError(format!(
          "Invalid string pattern: {e}"
        ))
      })?;
      compiled.push((re, constraints.clone(), rhs.clone(), *expand_dollar));
    }

    if mode == Overlaps::All {
      // Every match of every rule at every start position; each one emits its
      // rule's (capture-substituted) right-hand side.
      let mut result: Vec<Expr> = Vec::new();
      for m in all_rule_matches(&s, &rules, ignore_case, max_count)? {
        let mut substituted = substitute_captures(m.rhs, &m.caps);
        if m.expand_dollar {
          substituted = expand_dollar_in_expr(&substituted, &m.caps);
        }
        result.push(crate::evaluator::evaluate_expr_to_expr(&substituted)?);
      }
      return Ok(Expr::List(result.into()));
    }

    let mut result: Vec<Expr> = Vec::new();
    let mut i = 0;
    while i < s.len() && result.len() < max_count {
      let mut matched = false;
      for (re, constraints, rhs, expand_dollar) in &compiled {
        if let Some(caps) = re.captures_at(&s, i)
          && let Some(m) = caps.get(0)
          && m.start() == i
          && !m.as_str().is_empty()
          && constraints.iter().all(|(orig, dup)| {
            match (caps.name(orig), caps.name(dup)) {
              (Some(a), Some(b)) => a.as_str() == b.as_str(),
              _ => true,
            }
          })
        {
          let mut substituted = substitute_captures(rhs, &caps);
          if *expand_dollar {
            substituted = expand_dollar_in_expr(&substituted, &caps);
          }
          let evaluated =
            crate::evaluator::evaluate_expr_to_expr(&substituted)?;
          result.push(evaluated);
          // Overlapping matches advance one character past the start; the
          // default skips the whole matched substring.
          if overlaps {
            let ch = s[i..].chars().next().unwrap();
            i += ch.len_utf8();
          } else {
            i += m.len();
          }
          matched = true;
          break;
        }
      }
      if !matched {
        let ch = s[i..].chars().next().unwrap();
        i += ch.len_utf8();
      }
    }
    return Ok(Expr::List(result.into()));
  }

  // Bare conditional pattern: `patt /; test`. Match the inner pattern, then
  // require the `/;` test (with the captured names substituted in) to evaluate
  // to True before emitting the matched substring.
  if let Expr::FunctionCall { name, args: cargs } = &args[1]
    && name == "Condition"
    && cargs.len() == 2
    && let Some((regex_str, constraints)) =
      string_pattern_to_regex_with_state(&cargs[0])
  {
    let test = &cargs[1];
    let re = compile_regex(&with_ci(&regex_str)).map_err(|e| {
      InterpreterError::EvaluationError(format!("Invalid string pattern: {e}"))
    })?;
    let mut out: Vec<Expr> = Vec::new();
    let mut i = 0;
    while i < s.len() && out.len() < max_count {
      let mut matched = false;
      if let Some(caps) = re.captures_at(&s, i)
        && let Some(m) = caps.get(0)
        && m.start() == i
        && !m.as_str().is_empty()
        && constraints.iter().all(|(orig, dup)| {
          match (caps.name(orig), caps.name(dup)) {
            (Some(a), Some(b)) => a.as_str() == b.as_str(),
            _ => true,
          }
        })
      {
        let test_sub = substitute_captures(test, &caps);
        let test_val = crate::evaluator::evaluate_expr_to_expr(&test_sub)?;
        if matches!(&test_val, Expr::Identifier(t) if t == "True") {
          out.push(str_expr(m.as_str()));
          if overlaps {
            let ch = s[i..].chars().next().unwrap();
            i += ch.len_utf8();
          } else {
            i += m.len();
          }
          matched = true;
        }
      }
      if !matched {
        let ch = s[i..].chars().next().unwrap();
        i += ch.len_utf8();
      }
    }
    return Ok(Expr::List(out.into()));
  }

  // Try pattern-based matching first
  if let Some((regex_str, constraints)) =
    string_pattern_to_regex_with_state(&args[1])
  {
    let re = compile_regex(&with_ci(&regex_str)).map_err(|e| {
      InterpreterError::EvaluationError(format!("Invalid string pattern: {e}"))
    })?;
    let matches: Vec<Expr> = if mode == Overlaps::All {
      // Every match at every start position, not just the preferred one.
      all_overlap_spans(&with_ci(&regex_str), &constraints, &s)?
        .into_iter()
        .take(max_count)
        .map(|(bs, be)| str_expr(&s[bs..be]))
        .collect()
    } else if overlaps {
      // Overlapping: emit a match for every char start position where the
      // (anchored) pattern matches, satisfying any back-reference constraints.
      let mut out: Vec<Expr> = Vec::new();
      for (idx, _) in s.char_indices() {
        if out.len() >= max_count {
          break;
        }
        if let Some(caps) = re.captures_at(&s, idx)
          && let Some(m) = caps.get(0)
          && m.start() == idx
          && !m.as_str().is_empty()
          && constraints.iter().all(|(orig, dup)| {
            match (caps.name(orig), caps.name(dup)) {
              (Some(a), Some(b)) => a.as_str() == b.as_str(),
              _ => true,
            }
          })
        {
          out.push(str_expr(m.as_str()));
        }
      }
      out
    } else if constraints.is_empty() {
      re.find_iter(&s)
        .into_iter()
        .take(max_count)
        .map(|m| str_expr(m.as_str()))
        .collect()
    } else {
      // Non-overlapping match with back-reference constraints. Scan position
      // by position (like the rules branch above) so that when the match at
      // one start fails its constraints, the next start is still tried —
      // `captures_iter` would instead greedily consume those characters and
      // skip a valid later match (e.g. miss the "ff" in "abcdeff").
      let mut out: Vec<Expr> = Vec::new();
      let mut i = 0;
      while i < s.len() && out.len() < max_count {
        if let Some(caps) = re.captures_at(&s, i)
          && let Some(m) = caps.get(0)
          && m.start() == i
          && !m.as_str().is_empty()
          && constraints.iter().all(|(orig, dup)| {
            match (caps.name(orig), caps.name(dup)) {
              (Some(a), Some(b)) => a.as_str() == b.as_str(),
              _ => true,
            }
          })
        {
          out.push(str_expr(m.as_str()));
          i += m.len();
        } else {
          let ch = s[i..].chars().next().unwrap();
          i += ch.len_utf8();
        }
      }
      out
    };
    return Ok(Expr::List(matches.into()));
  }

  // Fall back to literal string matching. Under IgnoreCase, search case-
  // insensitively and emit the actual matched substring (which may differ
  // from the pattern in case).
  let patt = expr_to_str(&args[1]);
  if ignore_case && !patt.is_empty() {
    let re =
      compile_regex(&format!("(?i){}", regex::escape(&patt))).map_err(|e| {
        InterpreterError::EvaluationError(format!(
          "Invalid string pattern: {e}"
        ))
      })?;
    let matches: Vec<Expr> = re
      .find_iter(&s)
      .into_iter()
      .take(max_count)
      .map(|m| str_expr(m.as_str()))
      .collect();
    return Ok(Expr::List(matches.into()));
  }

  let mut matches = Vec::new();
  let mut start = 0;
  while let Some(pos) = s[start..].find(&patt) {
    matches.push(Expr::String(patt.clone()));
    if matches.len() >= max_count {
      break;
    }
    // Overlapping advances one character past the match start.
    start = if overlaps {
      let match_start = start + pos;
      match_start + s[match_start..].chars().next().map_or(1, char::len_utf8)
    } else {
      start + pos + patt.len()
    };
  }

  Ok(Expr::List(matches.into()))
}

/// Extract a list of (pattern_regex, back_reference_constraints,
/// replacement_expr) tuples from a rule or list of rules. Returns None if
/// the expression is not a rule or rule list, or if any pattern cannot be
/// converted to a regex.
fn extract_cases_rules(
  expr: &Expr,
) -> Option<Vec<(String, Vec<(String, String)>, Expr, bool)>> {
  fn one(e: &Expr) -> Option<(String, Vec<(String, String)>, Expr, bool)> {
    let (pat, rep) = match e {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => (pattern.as_ref(), replacement.as_ref()),
      _ => return None,
    };
    let (regex_str, constraints) = string_pattern_to_regex_with_state(pat)?;
    // RegularExpression patterns expand $0/$1/… in the replacement.
    let expand_dollar = matches!(
      pat,
      Expr::FunctionCall { name, .. } if name == "RegularExpression"
    );
    Some((regex_str, constraints, rep.clone(), expand_dollar))
  }
  match expr {
    Expr::Rule { .. } | Expr::RuleDelayed { .. } => Some(vec![one(expr)?]),
    Expr::List(items)
      if !items.is_empty()
        && items.iter().all(|i| {
          matches!(i, Expr::Rule { .. } | Expr::RuleDelayed { .. })
        }) =>
    {
      let mut v = Vec::with_capacity(items.len());
      for it in items {
        v.push(one(it)?);
      }
      Some(v)
    }
    _ => None,
  }
}

/// ToString[expr] - convert expression to string
/// Render `NumberForm[x, n]` to a string: a real `x` is rounded to `n`
/// significant figures and shown with a trailing decimal point and no padding
/// zeros (`3.14`, `3.`, `1200.`); an integer `x` is shown unchanged.
/// Whether `NumberForm[x, n]` requests fewer significant figures than the
/// number has integer digits, triggering Wolfram's `NumberForm::reqsigz`
/// warning. Only applies in the fixed-notation range: a value whose original
/// decimal exponent `m0 = floor(log10(|x|))` is `>= 6` renders in scientific
/// notation (mantissa fits `n`) and never warns. Otherwise the number has
/// `m0 + 1` integer digits, so `n <= m0` means `n` cannot cover them all.
/// Threads element-wise over a list argument.
fn number_form_reqsigz(x: &Expr, n: i64) -> bool {
  match x {
    Expr::Real(f) if *f != 0.0 && n >= 1 => {
      let m0 = f.abs().log10().floor() as i64;
      m0 < 6 && n <= m0
    }
    Expr::List(items) => items.iter().any(|e| number_form_reqsigz(e, n)),
    _ => false,
  }
}

fn number_form_to_string(x: &Expr, n: i64) -> Option<String> {
  // Integer argument: shown unchanged, ignoring the precision.
  if let Expr::Integer(i) = x {
    return Some(i.to_string());
  }
  let f = match x {
    Expr::Real(f) => *f,
    _ => return None,
  };
  if n < 1 {
    return None;
  }
  if f == 0.0 {
    return Some("0.".to_string());
  }
  let neg = f < 0.0;
  let ax = f.abs();
  let m = ax.log10().floor() as i64;
  // Round to n significant figures.
  let factor = 10f64.powi((n - 1 - m) as i32);
  let rounded = (ax * factor).round() / factor;
  // Rounding can bump the magnitude (e.g. 9.99 -> 10), so recompute it.
  let m2 = if rounded == 0.0 {
    0
  } else {
    rounded.log10().floor() as i64
  };
  let decimals = (n - 1 - m2).max(0) as usize;
  let mut s = format!("{rounded:.decimals$}");
  if s.contains('.') {
    // Drop padding zeros but keep the trailing point (3.00 -> 3.).
    while s.ends_with('0') {
      s.pop();
    }
  } else {
    s.push('.');
  }
  Some(if neg { format!("-{s}") } else { s })
}

/// Render the `n`-significant-figure form of `NumberForm[x, n]` (and the
/// single-argument `NumberForm[x]`, where `n = 6`). A real whose decimal
/// exponent is `>= 6` or `<= -6` (|x| >= 10^6 or |x| < 10^-5) switches to 2D
/// scientific notation, matching wolframscript's default ExponentFunction;
/// integers and in-range reals use the fixed-notation renderer.
fn number_form_render(x: &Expr, n: i64) -> Option<String> {
  let (mantissa, exp) = number_form_parts(x, n)?;
  Some(sci_parts_to_2d_string(&mantissa, exp))
}

/// Decompose `NumberForm[x, n]` (and single-argument `NumberForm[x]`, where
/// `n = 6`) into a mantissa string and optional base-10 exponent. A real whose
/// decimal exponent (of the value rounded to `n` significant figures) is `>= 6`
/// or `<= -6` switches to scientific notation (matching wolframscript's default
/// ExponentFunction) and yields a `Some(exp)`; integers and in-range reals
/// render in fixed notation with a `None` exponent.
pub(crate) fn number_form_parts(
  x: &Expr,
  n: i64,
) -> Option<(String, Option<i64>)> {
  // An arbitrary-precision number shows at most the digits its precision
  // claims, in scientific notation outside `10^-5 <= |x| < 10^6`.
  if let Expr::BigFloat(digits, prec) = x
    && n >= 1
  {
    let n = n.min(crate::bigfloat_shown_digits(digits, *prec) as i64);
    let (_, _, exp) = bigfloat_scientific_digits(digits, n)?;
    if exp >= 6 || exp <= -6 {
      return scientific_form_parts(x, n);
    }
    let (sign, body) = match digits.strip_prefix('-') {
      Some(rest) => ("-", rest),
      None => ("", digits.as_str()),
    };
    return Some((
      format!("{sign}{}", crate::round_significant(body, n as usize)),
      None,
    ));
  }
  if let Expr::Real(f) = x
    && *f != 0.0
    && n >= 1
  {
    let ax = f.abs();
    let m0 = ax.log10().floor() as i64;
    // Use the exponent of the value rounded to n significant figures, so
    // e.g. 999999.9 rounding up to 10^6 is detected as out of range.
    let factor = 10f64.powi((n - 1 - m0) as i32);
    let rounded = (ax * factor).round() / factor;
    let m = if rounded == 0.0 {
      0
    } else {
      rounded.log10().floor() as i64
    };
    if m >= 6 || m <= -6 {
      return scientific_form_parts(x, n);
    }
  }
  let rounded = match x {
    Expr::Real(f) => Expr::Real(round_shortest_digits(*f, n.max(1) as usize)),
    _ => x.clone(),
  };
  Some((number_form_to_string(&rounded, n)?, None))
}

/// Render `NumberForm[x, {n, f}]` as a `(mantissa, exponent)` pair. A real
/// whose magnitude (rounded to `n` significant digits) lies outside
/// `10^-5 ≤ |x| < 10^6` switches to scientific notation with `f` decimals in
/// the mantissa, like the one-argument form; in range the fixed
/// `f`-decimal-places renderer is used and the exponent is `None`.
pub(crate) fn number_form_fixed_parts(
  x: &Expr,
  n: i64,
  f: i64,
) -> Option<(String, Option<i64>)> {
  if let Expr::Real(v) = x
    && *v != 0.0
    && v.is_finite()
    && n >= 1
    && f >= 0
  {
    let ax = v.abs();
    let m0 = ax.log10().floor() as i64;
    // Exponent of the value rounded to `n` significant digits, so 999999.9
    // rounding up to 10^6 counts as out of range. An `Infinity` digit
    // budget takes the value as it is.
    let rounded = if n == i64::MAX {
      ax
    } else {
      let factor = 10f64.powi((n - 1 - m0) as i32);
      (ax * factor).round() / factor
    };
    let m = if rounded == 0.0 || !rounded.is_finite() {
      m0
    } else {
      rounded.log10().floor() as i64
    };
    if m >= 6 || m <= -6 {
      // The mantissa shows `n` significant digits, padded with zeros out to
      // `f` decimals (`NumberForm[1.2345*^20, {3, 3}]` is 1.230 × 10^20).
      let shown = if rounded.is_finite() && rounded != 0.0 {
        rounded.copysign(*v)
      } else {
        *v
      };
      let formatted = format!("{shown:.prec$e}", prec = f as usize);
      let (mantissa, exp_raw) = formatted.split_once('e')?;
      let exp: i64 = exp_raw.parse().ok()?;
      let mantissa = if f == 0 {
        format!("{mantissa}.")
      } else {
        mantissa.to_string()
      };
      return Some((mantissa, if exp == 0 { None } else { Some(exp) }));
    }
  }
  Some((number_form_fixed_to_string(x, n, f)?, None))
}

/// The significant-digit budget `n` of a `NumberForm[x, {n, f}]` spec:
/// an integer, or `Infinity` for "every digit of the integer part".
pub(crate) fn number_form_digit_budget(n: &Expr) -> Option<i64> {
  match n {
    Expr::Integer(n) => i64::try_from(*n).ok(),
    Expr::Identifier(id) | Expr::Constant(id) if id == "Infinity" => {
      Some(i64::MAX)
    }
    _ => None,
  }
}

/// Group a digit string into blocks of `block`, counting from the RIGHT (used
/// for the integer part), joined by `sep`. E.g. ("1234567", 3, ",") -> "1,234,567".
fn group_digits_from_right(digits: &str, block: usize, sep: &str) -> String {
  let chars: Vec<char> = digits.chars().collect();
  if chars.is_empty() {
    return String::new();
  }
  let mut groups: Vec<String> = Vec::new();
  let mut i = chars.len();
  while i > 0 {
    let start = i.saturating_sub(block);
    groups.push(chars[start..i].iter().collect());
    i = start;
  }
  groups.reverse();
  groups.join(sep)
}

/// Group a digit string into blocks of `block`, counting from the LEFT (used
/// for the fractional part), joined by `sep`. E.g. ("23457", 3, " ") -> "234 57".
fn group_digits_from_left(digits: &str, block: usize, sep: &str) -> String {
  let chars: Vec<char> = digits.chars().collect();
  if chars.is_empty() {
    return String::new();
  }
  let mut groups: Vec<String> = Vec::new();
  let mut i = 0;
  while i < chars.len() {
    let end = (i + block).min(chars.len());
    groups.push(chars[i..end].iter().collect());
    i = end;
  }
  groups.join(sep)
}

/// Decompose `ScientificForm[x]` / `ScientificForm[x, n]` into its mantissa
/// string and (optional) base-10 exponent. The exponent is `None` when the
/// value renders without a `× 10^e` factor (integer argument, or an exponent of
/// zero). This drives both the `ToString` 2D text renderer and the box-form
/// renderer used by the Playground/Studio SVG output.
/// The mantissa and exponent `ScientificForm[x, spec]` or
/// `EngineeringForm[x, spec]` shows. `spec` is the digit specification: none
/// (six digits), `n` digits, or `{n, f}` for at most `n` digits with at most
/// `f` of them to the right of the decimal point.
pub(crate) fn exponent_form_parts(
  head: &str,
  x: &Expr,
  spec: Option<&Expr>,
) -> Option<(String, Option<i64>)> {
  let engineering = head == "EngineeringForm";
  let n = match spec {
    None => 6,
    Some(Expr::Integer(n)) => i64::try_from(*n).ok()?,
    Some(Expr::List(pair)) if pair.len() == 2 => {
      let n = number_form_digit_budget(&pair[0])?;
      let Expr::Integer(f) = &pair[1] else {
        return None;
      };
      let f = i64::try_from(*f).ok().filter(|f| *f >= 0)?;
      // Digits the mantissa has left of its decimal point: one in
      // scientific notation, one to three in engineering notation.
      let integer_digits = match x {
        Expr::Real(v) if engineering && *v != 0.0 && v.is_finite() => {
          v.abs().log10().floor().rem_euclid(3.0) as i64 + 1
        }
        _ => 1,
      };
      n.min(integer_digits.saturating_add(f))
    }
    Some(_) => return None,
  };
  // An arbitrary-precision number shows every digit its precision claims
  // by default, and never more than those.
  let n = match x {
    Expr::BigFloat(digits, prec) => {
      let shown = crate::bigfloat_shown_digits(digits, *prec) as i64;
      if spec.is_none() { shown } else { n.min(shown) }
    }
    _ => n,
  };
  if engineering {
    engineering_form_parts(x, n)
  } else {
    scientific_form_parts(x, n)
  }
}

/// The sign, the `n` significant digits (rounded half-up, keeping trailing
/// zeros) and the base-10 exponent of the leading digit of an
/// arbitrary-precision number's digit string. `None` for zero.
fn bigfloat_scientific_digits(
  digits: &str,
  n: i64,
) -> Option<(bool, String, i64)> {
  let n = n.max(1) as usize;
  let (neg, body) = match digits.strip_prefix('-') {
    Some(rest) => (true, rest),
    None => (false, digits),
  };
  let rounded = crate::round_significant(body, n);
  let (int_s, frac_s) = rounded.split_once('.').unwrap_or((&rounded, ""));
  let all: Vec<char> = int_s.chars().chain(frac_s.chars()).collect();
  let first = all.iter().position(|c| *c != '0')?;
  let exp = int_s.len() as i64 - 1 - first as i64;
  let mut sig: String = all[first..].iter().take(n).collect();
  while sig.len() < n {
    sig.push('0');
  }
  Some((neg, sig, exp))
}

pub(crate) fn scientific_form_parts(
  x: &Expr,
  n: i64,
) -> Option<(String, Option<i64>)> {
  // Integer argument: shown unchanged, ignoring the precision.
  if let Expr::Integer(i) = x {
    return Some((i.to_string(), None));
  }
  if let Expr::BigFloat(digits, _) = x {
    let (neg, sig, exp) = bigfloat_scientific_digits(digits, n)?;
    let sign = if neg { "-" } else { "" };
    // Without an exponent the number keeps its places when rounding carries
    // it to ten: `ScientificForm[9.996`20, 3]` is `10.0`.
    let before_rounding =
      bigfloat_scientific_digits(digits, digits.len() as i64)
        .map_or(exp, |(_, _, e)| e);
    if exp == 1 && before_rounding == 0 && !sig[1..].contains(|c| c != '0') {
      let zeros = "0".repeat(sig.len().saturating_sub(2));
      return Some((format!("{sign}10.{zeros}"), None));
    }
    let mantissa = format!("{sign}{}.{}", &sig[..1], &sig[1..]);
    return Some((mantissa, (exp != 0).then_some(exp)));
  }
  let v = match x {
    Expr::Real(f) => *f,
    _ => return None,
  };
  let n = if n < 1 { 1 } else { n };
  let prec = (n - 1) as usize;
  // Rust's `{:e}` formatter produces a normalized mantissa (one nonzero digit
  // before the point) and renormalizes after rounding (9.9995e3 -> 1.00000e4).
  let formatted = format!("{v:.prec$e}");
  let (mantissa_raw, exp_raw) = formatted.split_once('e')?;
  let exp: i64 = exp_raw.parse().ok()?;
  // Drop padding zeros from the fractional part but keep the trailing point.
  let mantissa = match mantissa_raw.split_once('.') {
    Some((int_part, frac_part)) => {
      format!("{}.{}", int_part, frac_part.trim_end_matches('0'))
    }
    None => format!("{mantissa_raw}."),
  };
  if exp == 0 {
    return Some((mantissa, None));
  }
  Some((mantissa, Some(exp)))
}

/// Render a `(mantissa, exponent)` decomposition as the 2D text form used under
/// `ToString`: the exponent sits as a superscript on the line above the
/// `mantissa × 10` line. A `None` exponent collapses to just the mantissa.
fn sci_parts_to_2d_string(mantissa: &str, exp: Option<i64>) -> String {
  match exp {
    None => mantissa.to_string(),
    Some(e) => {
      let line2 = format!("{mantissa} \u{00d7} 10");
      let indent = " ".repeat(line2.chars().count());
      format!("{indent}{e}\n{line2}")
    }
  }
}

/// Render `NumberForm[x, n, ExponentFunction -> f]` / `ScientificForm[...]`:
/// take the value's base-10 exponent (after rounding to `n` significant
/// figures), pass it through `f`, and re-express the number as
/// `mantissa × 10^e'` with that exponent. `f` returning `Null` (or an exponent
/// of 0) suppresses the `× 10` factor, leaving just the mantissa. Integer `x`
/// is shown unchanged.
fn number_form_exponent_function_to_string(
  x: &Expr,
  n: i64,
  f: &Expr,
) -> Option<String> {
  // Integers are displayed verbatim, ignoring the exponent function.
  if let Expr::Integer(i) = x {
    return Some(i.to_string());
  }
  let v = match x {
    Expr::Real(r) => *r,
    _ => return None,
  };
  if v == 0.0 {
    return None;
  }
  let n = if n < 1 { 1 } else { n };
  let neg = v < 0.0;
  let av = v.abs();
  let e = rounded_decimal_exponent(v, n)?;
  // Null suppresses the exponent: fall back to the plain number rendering.
  let Some(e_prime) = chosen_exponent(f, e)? else {
    return number_form_render(x, n);
  };

  // Mantissa at the chosen exponent, keeping n significant figures total.
  let decimals = (n - 1 - e + e_prime).max(0) as usize;
  let mant_val = av / 10f64.powi(e_prime as i32);
  let mant_str = format!("{mant_val:.decimals$}");
  // Trim trailing fractional zeros but keep the decimal point.
  let mant_trimmed = match mant_str.split_once('.') {
    Some((int_part, frac)) => {
      format!("{}.{}", int_part, frac.trim_end_matches('0'))
    }
    None => format!("{mant_str}."),
  };
  let mant_final = if neg {
    format!("-{mant_trimmed}")
  } else {
    mant_trimmed
  };
  let exp_opt = if e_prime == 0 { None } else { Some(e_prime) };
  Some(sci_parts_to_2d_string(&mant_final, exp_opt))
}

/// The base-10 exponent of `v` once rounded to `n` significant figures
/// (9.99 at n = 2 renormalizes to 1.0×10^1, so the exponent is 1). Zero
/// has exponent 0.
fn rounded_decimal_exponent(v: f64, n: i64) -> Option<i64> {
  if v == 0.0 {
    return Some(0);
  }
  let formatted = format!("{:.*e}", (n.max(1) - 1) as usize, v.abs());
  formatted.split_once('e')?.1.parse().ok()
}

/// The exponent an `ExponentFunction` `f` picks for a number whose natural
/// base-10 exponent is `e`: `Some(Some(k))` for an integer `k`,
/// `Some(None)` when `f` returns `Null` (no `× 10` factor at all), and
/// `None` when it returns anything else.
fn chosen_exponent(f: &Expr, e: i64) -> Option<Option<i64>> {
  let applied = crate::functions::list_helpers_ast::apply_func_ast(
    f,
    &Expr::Integer(e as i128),
  )
  .ok()?;
  let applied =
    crate::evaluator::evaluate_expr_to_expr(&applied).unwrap_or(applied);
  match &applied {
    Expr::Identifier(s) if s == "Null" => Some(None),
    Expr::Integer(k) => Some(Some(i64::try_from(*k).ok()?)),
    _ => None,
  }
}

/// Render `NumberForm[x, spec, ExponentFunction -> f, opts…]` (and the
/// `PaddedForm`/`AccountingForm` variants): `f` picks the exponent `e'`
/// from the natural one, and the mantissa `x / 10^e'` is laid out with the
/// same digit spec, padding and sign options as a plain number, so
/// `NumberForm[-2., {5, 4}, NumberSigns -> {"-", "+"}, ExponentFunction ->
/// (# &)]` reads `-2.0000 × 10^0`. An exponent `f` returns is always shown,
/// even 0; `Null` writes the number without one. Integers are shown as
/// they are, and lists thread element-wise.
fn number_form_exponent_function_family(
  head: &str,
  inner: &[Expr],
) -> Option<String> {
  let f = inner.iter().find_map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(s)
      if s == "ExponentFunction") =>
    {
      Some(replacement.as_ref())
    }
    _ => None,
  })?;
  let positional: Vec<&Expr> = inner
    .iter()
    .filter(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .collect();
  let (&value, spec) = match positional.as_slice() {
    [value] => (value, None),
    [value, spec] => (value, Some(*spec)),
    _ => return None,
  };
  // Significant figures that decide the natural exponent.
  let digits = match spec {
    None => 6,
    Some(Expr::Integer(n)) => i64::try_from(*n).ok()?,
    Some(Expr::List(parts)) if parts.len() == 2 => {
      number_form_digit_budget(&parts[0])?
    }
    Some(_) => return None,
  }
  .clamp(1, 17);
  let opts = number_form_options(head, inner);
  render_form_threaded(value, |x| match x {
    Expr::Integer(i) => Some(i.to_string()),
    Expr::Real(v) if v.is_finite() => {
      let e = rounded_decimal_exponent(*v, digits)?;
      match chosen_exponent(f, e)? {
        None => {
          let plain = NumberFormOptions {
            suppress_exponent: true,
            ..opts.clone()
          };
          number_form_family_scalar(head, x, spec, &plain)
        }
        Some(k) => {
          let mantissa = Expr::Real(v / 10f64.powi(i32::try_from(k).ok()?));
          let shown = number_form_family_scalar(head, &mantissa, spec, &opts)?;
          // A mantissa that itself needed an exponent line cannot carry
          // a second one.
          if shown.contains('\n') {
            return None;
          }
          Some(sci_parts_to_2d_string(&shown, Some(k)))
        }
      }
    }
    _ => None,
  })
}

/// Horizontally concatenate multi-line text blocks, bottom-aligned: their last
/// lines share a baseline and shorter blocks are padded with blank lines on top.
/// Each block's lines are right-padded to the block's own max width so columns
/// stay aligned (e.g. an exponent sitting above its mantissa).
fn hcat_2d_blocks(blocks: &[String]) -> String {
  let split: Vec<Vec<&str>> =
    blocks.iter().map(|b| b.lines().collect()).collect();
  let height = split.iter().map(std::vec::Vec::len).max().unwrap_or(0);
  let widths: Vec<usize> = split
    .iter()
    .map(|lines| lines.iter().map(|l| l.chars().count()).max().unwrap_or(0))
    .collect();
  let mut out_lines: Vec<String> = Vec::with_capacity(height);
  for row in 0..height {
    let mut line = String::new();
    for (bi, lines) in split.iter().enumerate() {
      let top_pad = height - lines.len();
      let cell = if row >= top_pad {
        lines[row - top_pad]
      } else {
        ""
      };
      line.push_str(cell);
      line
        .push_str(&" ".repeat(widths[bi].saturating_sub(cell.chars().count())));
    }
    out_lines.push(line.trim_end().to_string());
  }
  out_lines.join("\n")
}

/// Build the 2D text rendering of a list of already-rendered (possibly
/// multi-line) element strings: `{elem, elem, ...}` with the braces and commas
/// on the baseline, matching wolframscript's `ScientificForm[{...}]` output.
fn list_form_2d_string(elems: &[String]) -> String {
  let mut blocks: Vec<String> = Vec::with_capacity(elems.len() * 2 + 2);
  blocks.push("{".to_string());
  for (i, e) in elems.iter().enumerate() {
    if i > 0 {
      blocks.push(", ".to_string());
    }
    blocks.push(e.clone());
  }
  blocks.push("}".to_string());
  hcat_2d_blocks(&blocks)
}

/// Apply a single-value 2D form renderer to an argument, threading over a list
/// (these display forms are Listable). Returns `None` if any element is one the
/// renderer leaves unhandled.
fn render_form_threaded<F>(arg: &Expr, render: F) -> Option<String>
where
  F: Fn(&Expr) -> Option<String>,
{
  if let Expr::List(items) = arg {
    let parts: Option<Vec<String>> = items.iter().map(&render).collect();
    Some(list_form_2d_string(&parts?))
  } else {
    render(arg)
  }
}

/// Decompose `EngineeringForm[x]` / `EngineeringForm[x, n]` into its mantissa
/// string and (optional) base-10 exponent — like [`scientific_form_parts`] but
/// the exponent is forced to a multiple of 3 (mantissa in `[1, 1000)`).
pub(crate) fn engineering_form_parts(
  x: &Expr,
  n: i64,
) -> Option<(String, Option<i64>)> {
  // Integer argument: shown unchanged, ignoring the precision.
  if let Expr::Integer(i) = x {
    return Some((i.to_string(), None));
  }
  if let Expr::BigFloat(digits, _) = x {
    // An arbitrary-precision mantissa keeps its significant trailing zeros.
    let (neg, mut sig, e) = bigfloat_scientific_digits(digits, n)?;
    let shift = e.rem_euclid(3);
    let int_len = (shift + 1) as usize;
    while sig.len() < int_len {
      sig.push('0');
    }
    let (ip, fp) = sig.split_at(int_len);
    let sign = if neg { "-" } else { "" };
    let eng_exp = e - shift;
    return Some((
      format!("{sign}{ip}.{fp}"),
      (eng_exp != 0).then_some(eng_exp),
    ));
  }
  let v = match x {
    Expr::Real(f) => *f,
    _ => return None,
  };
  let n = if n < 1 { 1 } else { n };
  let prec = (n - 1) as usize;
  // Scientific decomposition (normalized mantissa, renormalized after rounding).
  let formatted = format!("{v:.prec$e}");
  let (mantissa_raw, exp_raw) = formatted.split_once('e')?;
  let e: i64 = exp_raw.parse().ok()?;
  // Engineering exponent is the largest multiple of 3 not exceeding `e`; the
  // mantissa's decimal point shifts right by `shift` places accordingly.
  let shift = e.rem_euclid(3);
  let eng_exp = e - shift;
  let neg = mantissa_raw.starts_with('-');
  let body = mantissa_raw.trim_start_matches('-');
  let mut digits: String = body.chars().filter(|c| *c != '.').collect();
  let int_len = (shift + 1) as usize;
  while digits.len() < int_len {
    digits.push('0');
  }
  let (ip, fp) = digits.split_at(int_len);
  let fp = fp.trim_end_matches('0');
  let mantissa = if fp.is_empty() {
    format!("{ip}.")
  } else {
    format!("{ip}.{fp}")
  };
  let mantissa = if neg {
    format!("-{mantissa}")
  } else {
    mantissa
  };
  if eng_exp == 0 {
    return Some((mantissa, None));
  }
  Some((mantissa, Some(eng_exp)))
}

/// Render `NumberForm[x, {n, f}]`: a real `x` shown with exactly `f` digits
/// after the decimal point (zero-padded), e.g. `3.0 -> 3.00`. An integer `x`
/// is shown unchanged.
/// `NumberForm[x, {n, f}]` digits: at most `n` significant digits, padded
/// with zeros to `f` places after the point — `{4, 3}` turns 12.345678 into
/// "12.350" and `{4, 2}` turns 123456.7 into "123500.00".
fn number_form_fixed_to_string(x: &Expr, n: i64, f: i64) -> Option<String> {
  if let Expr::Integer(i) = x {
    return Some(i.to_string());
  }
  let val = match x {
    Expr::Real(v) => *v,
    _ => return None,
  };
  if f < 0 || n < 0 || !val.is_finite() {
    return None;
  }
  // The digits are those of the magnitude, and a negative value keeps its
  // sign in front: `NumberForm[-1.17539, {5, 3}]` is -1.175, as under
  // `ToString` (the rounding below works on the digits alone and would
  // otherwise drop the sign).
  // Wolfram has no negative zero: a machine `-0.` shows as 0.000.
  let val = if val == 0.0 { 0.0 } else { val };
  if val < 0.0 {
    return number_form_fixed_to_string(&Expr::Real(-val), n, f)
      .map(|s| format!("-{s}"));
  }
  let f = f as usize;
  // Decimal places the significant-digit budget leaves; the rounding may
  // carry into a new leading digit (9.996 → 10.0), which then only has to
  // be re-checked once.
  let places = |v: f64| -> i64 {
    if v == 0.0 {
      f as i64
    } else {
      // `n` is i64::MAX for `{Infinity, f}`.
      (n - 1)
        .saturating_sub(v.abs().log10().floor() as i64)
        .min(f as i64)
    }
  };
  // `v` is a magnitude, rounded half up on its shortest decimal digits the
  // way wolframscript does: 5.25 → 5.3 and 1.005 → 1.01 (Rust's formatting
  // would round the first to even and the second by its binary value).
  let round_to = |v: f64, d: i64| -> f64 {
    let sci = format!("{v:e}");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i64 = exp.parse().unwrap_or(0);
    let digits: Vec<u8> = mantissa
      .bytes()
      .filter(u8::is_ascii_digit)
      .map(|b| b - b'0')
      .collect();
    // Digits kept: those before the point plus `d` after it.
    let keep = exp + 1 + d;
    if keep < 0 {
      return 0.0;
    }
    let keep = keep as usize;
    if keep >= digits.len() {
      return v;
    }
    let mut kept: Vec<u8> = digits[..keep].to_vec();
    let mut scale = exp + 1 - keep as i64;
    if digits[keep] >= 5 {
      let mut i = kept.len();
      loop {
        if i == 0 {
          kept.insert(0, 1);
          break;
        }
        i -= 1;
        if kept[i] == 9 {
          kept[i] = 0;
        } else {
          kept[i] += 1;
          break;
        }
      }
    }
    if kept.is_empty() {
      return 0.0;
    }
    let text: String = kept.iter().map(|d| (b'0' + d) as char).collect();
    if scale == 0 {
      return text.parse().unwrap_or(v);
    }
    let sign = if scale < 0 { "-" } else { "" };
    scale = scale.abs();
    format!("{text}e{sign}{scale}").parse().unwrap_or(v)
  };
  let mut d = places(val);
  let mut rounded = round_to(val, d);
  let d2 = places(rounded);
  if d2 < d {
    d = d2;
    rounded = round_to(val, d);
  }
  let shown = d.max(0) as usize;
  let mut s = format!("{rounded:.shown$}");
  if f > shown {
    if shown == 0 {
      s.push('.');
    }
    s.push_str(&"0".repeat(f - shown));
  }
  // `{:.0}` omits the decimal point; NumberForm keeps a trailing one (3.).
  if f == 0 {
    s.push('.');
  }
  Some(s)
}

/// Default (one-argument) `DecimalForm` rendering of a real: always decimal
/// notation, keeping the full integer part and rounding the fraction to machine
/// precision (~6 significant figures). `1234567.89 -> 1234568.`, `0.0001 ->
/// 0.0001`.
/// Number of digits to the left of the decimal point in the magnitude of a
/// real or integer value (always at least 1, so e.g. `0.5` counts as one).
/// Returns `None` for non-numeric expressions.
fn integer_digit_count(magnitude: &Expr) -> Option<i64> {
  let f = match magnitude {
    Expr::Integer(i) => i.unsigned_abs() as f64,
    Expr::Real(f) => f.abs(),
    _ => return None,
  };
  if f < 1.0 {
    Some(1)
  } else {
    Some(f.log10().floor() as i64 + 1)
  }
}

fn decimal_form_default(f: f64) -> String {
  if f == 0.0 {
    return "0.".to_string();
  }
  let neg = f < 0.0;
  let ax = f.abs();
  // From 10^16 up every machine real is an integer, and wolframscript shows
  // its shortest digits padded with zeros — 2.9732*^23 is
  // 297320000000000000000000., not the binary value 297319999999999989514240.
  if ax >= 1e16 && ax.is_finite() {
    let digits = format!("{ax}");
    return if neg {
      format!("-{digits}.")
    } else {
      format!("{digits}.")
    };
  }
  let m = ax.log10().floor() as i64;
  // Decimal places implied by 6 significant figures; never negative, so the
  // integer part is always shown in full.
  let decimals = (6 - 1 - m).max(0) as usize;
  let factor = 10f64.powi(decimals as i32);
  let rounded = (ax * factor).round() / factor;
  let mut s = format!("{rounded:.decimals$}");
  if s.contains('.') {
    while s.ends_with('0') {
      s.pop();
    }
  } else {
    s.push('.');
  }
  if neg { format!("-{s}") } else { s }
}

/// Render an integer in the given base (2..=36) using lowercase digits, keeping
/// a leading `-` for negatives. `255` in base 16 → `ff`, `-255` → `-ff`.
fn integer_to_base_string(n: i128, base: i128) -> String {
  if n == 0 {
    return "0".to_string();
  }
  const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
  let neg = n < 0;
  let mut value = n.unsigned_abs();
  let base = base as u128;
  let mut out: Vec<u8> = Vec::new();
  while value > 0 {
    out.push(DIGITS[(value % base) as usize]);
    value /= base;
  }
  if neg {
    out.push(b'-');
  }
  out.reverse();
  String::from_utf8(out).unwrap()
}

/// The digit string `BaseForm[x, b]` displays — for an integer, a real,
/// or an arbitrary-precision real (which shows as many base-`b` digits as
/// its own precision justifies).
pub(crate) fn base_form_digits(value: &Expr, base: i128) -> Option<String> {
  match value {
    Expr::Integer(n) => Some(integer_to_base_string(*n, base)),
    // A machine real displays six significant decimal digits, so it shows
    // the base-`b` equivalent of those.
    Expr::Real(x) => real_to_base_string(*x, base, 6.0),
    // An arbitrary-precision real keeps all of its digits: converting
    // through an f64 would cut it back to 53 bits.
    Expr::BigFloat(digits, precision) => {
      decimal_string_to_base_string(digits, base, *precision)
    }
    _ => None,
  }
}

/// Render the decimal digit string of an arbitrary-precision real in base
/// `b`, exactly, to as many base-`b` digits as `decimal_digits` of
/// precision justify. The conversion runs on big integers so none of the
/// stored digits are lost on the way.
fn decimal_string_to_base_string(
  decimal: &str,
  base: i128,
  decimal_digits: f64,
) -> Option<String> {
  use num_traits::{Signed, Zero};

  const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
  if !(2..=36).contains(&base) {
    return None;
  }
  let decimal = crate::functions::math_ast::numerical::plain_bigfloat_digits(
    decimal.trim(),
  );
  let (neg, decimal) = match decimal.strip_prefix('-') {
    Some(rest) => (true, rest),
    None => (false, &*decimal),
  };
  let (int_str, frac_str) = match decimal.split_once('.') {
    Some((i, f)) => (i, f),
    None => (decimal, ""),
  };
  if !int_str
    .chars()
    .chain(frac_str.chars())
    .all(|c| c.is_ascii_digit())
  {
    return None;
  }
  let numerator: BigInt = format!("{int_str}{frac_str}").parse().ok()?;
  let denominator = BigInt::from(10u32).pow(frac_str.len() as u32);
  let big_base = BigInt::from(base);

  let magnitude = format!("{int_str}.{frac_str}0").parse::<f64>().ok();
  let frac_count = fraction_digit_count(magnitude, base, decimal_digits);

  let mut int_part = &numerator / &denominator;
  let mut remainder = &numerator % &denominator;
  let mut int_digits: Vec<u8> = Vec::new();
  while int_part.is_positive() {
    let d = (&int_part % &big_base).to_string().parse::<usize>().ok()?;
    int_digits.push(DIGITS[d]);
    int_part /= &big_base;
  }
  int_digits.reverse();

  let mut frac_digits: Vec<u8> = Vec::new();
  // Unlike a machine real, an arbitrary-precision one keeps its trailing
  // zeros: they are digits its precision vouches for.
  while (frac_digits.len() as i64) < frac_count {
    remainder *= &big_base;
    let d = (&remainder / &denominator)
      .to_string()
      .parse::<usize>()
      .ok()?;
    remainder %= &denominator;
    frac_digits.push(DIGITS[d.min(base as usize - 1)]);
  }
  // Round the last digit from what remains; a tie rounds down, as for
  // machine reals.
  if !remainder.is_zero() && remainder * 2 > denominator {
    round_up_base_digits(&mut int_digits, &mut frac_digits, base);
  }

  let int_out = if int_digits.is_empty() {
    "0".to_string()
  } else {
    String::from_utf8(int_digits).ok()?
  };
  let frac_out = String::from_utf8(frac_digits).ok()?;
  let sign = if neg { "-" } else { "" };
  Some(if frac_out.is_empty() {
    format!("{sign}{int_out}.")
  } else {
    format!("{sign}{int_out}.{frac_out}")
  })
}

/// How many base-`b` digits after the point `BaseForm` shows for a real of
/// magnitude `x` carrying `decimal_digits` of precision: its accuracy in
/// that base, rounded down. In base 2, `N[Sqrt[2], 20]` (accuracy ≈ 65.9
/// bits) and `N[Sqrt[7], 20]` (≈ 65.0 bits) both show 65 fraction digits,
/// and `0.1` (6 displayed digits, ≈ 23.3 bits) shows 23.
fn fraction_digit_count(
  x: Option<f64>,
  base: i128,
  decimal_digits: f64,
) -> i64 {
  let b = base as f64;
  let precision = decimal_digits * 10f64.ln() / b.ln();
  let magnitude = match x {
    Some(x) if x.is_finite() && x > 0.0 => x.ln() / b.ln(),
    _ => 0.0,
  };
  (precision - magnitude).floor().max(0.0) as i64
}

/// Add one unit in the last place to a base-`base` digit string split at
/// the point, carrying through the fraction into the integer part.
fn round_up_base_digits(
  int_digits: &mut Vec<u8>,
  frac_digits: &mut [u8],
  base: i128,
) {
  const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
  let bump = |digit: &mut u8| -> bool {
    let d = DIGITS.iter().position(|c| c == digit).unwrap_or(0);
    if d + 1 < base as usize {
      *digit = DIGITS[d + 1];
      false
    } else {
      *digit = DIGITS[0];
      true
    }
  };
  let mut carry = true;
  for digit in frac_digits.iter_mut().rev() {
    if !carry {
      break;
    }
    carry = bump(digit);
  }
  for digit in int_digits.iter_mut().rev() {
    if !carry {
      break;
    }
    carry = bump(digit);
  }
  if carry {
    int_digits.insert(0, DIGITS[1]);
  }
}

/// Render a real `x` in base `b`, to as many base-`b` digits as the
/// number's precision justifies: a machine real shows the base-`b`
/// equivalent of its 6 displayed significant decimal digits, an
/// arbitrary-precision one the equivalent of its own precision. Trailing
/// zeros are dropped, so a value that terminates in that base prints
/// short (`3.5` in base 2 is `11.1`).
fn real_to_base_string(
  x: f64,
  base: i128,
  decimal_digits: f64,
) -> Option<String> {
  if !x.is_finite() || !(2..=36).contains(&base) {
    return None;
  }
  const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
  let b = base as f64;
  let frac_count = fraction_digit_count(Some(x.abs()), base, decimal_digits);
  let neg = x < 0.0;
  let mut value = x.abs();

  // Integer part first, most significant digit last.
  let mut int_digits: Vec<u8> = Vec::new();
  let mut int_part = value.trunc();
  value -= int_part;
  while int_part >= 1.0 {
    let d = (int_part % b) as usize;
    int_digits.push(DIGITS[d]);
    int_part = (int_part / b).trunc();
  }
  int_digits.reverse();

  // Fraction digits, as many as the number's accuracy justifies; the
  // last one is rounded from what remains. A tie rounds *down*, which is
  // what Wolfram shows for a value whose tail is exactly half a unit in
  // the last place (`BaseForm[1.5, 3]` is `1.111111111111`, not `…112`).
  let mut frac_digits: Vec<u8> = Vec::new();
  while (frac_digits.len() as i64) < frac_count && value != 0.0 {
    value *= b;
    let d = value.trunc() as usize;
    value -= value.trunc();
    frac_digits.push(DIGITS[d.min(base as usize - 1)]);
  }
  if value > 0.5 {
    round_up_base_digits(&mut int_digits, &mut frac_digits, base);
  }

  while frac_digits.last() == Some(&b'0') {
    frac_digits.pop();
  }
  let int_str = if int_digits.is_empty() {
    "0".to_string()
  } else {
    String::from_utf8(int_digits).ok()?
  };
  let frac_str = String::from_utf8(frac_digits).ok()?;
  let sign = if neg { "-" } else { "" };
  Some(if frac_str.is_empty() {
    format!("{sign}{int_str}.")
  } else {
    format!("{sign}{int_str}.{frac_str}")
  })
}

/// Render `TableForm[matrix]` (or a 1D vector) as the aligned text grid that
/// Wolfram produces under `ToString`. Columns are left-aligned and padded to
/// the widest cell in the column.
/// Returns `None` for arguments that are not lists.
fn table_form_to_string(arg: &Expr) -> Option<String> {
  text_table(arg, (1, 3), false)
}

/// Lay a matrix (or a vector, one element per row) out as text with
/// `row_gap` blank lines between its rows and `col_gap` spaces between its
/// left-aligned columns. Each column is as wide as its widest cell, or all
/// are as wide as the widest cell anywhere when `uniform`. Trailing
/// whitespace is trimmed from every line.
fn text_table(
  data: &Expr,
  (row_gap, col_gap): (usize, usize),
  uniform: bool,
) -> Option<String> {
  let Expr::List(items) = data else {
    return None;
  };
  let row_sep = "\n".repeat(row_gap + 1);
  // A matrix is a non-empty list whose every element is itself a list.
  let is_matrix =
    !items.is_empty() && items.iter().all(|it| matches!(it, Expr::List(_)));
  // The lines of a cell, a fraction over three.
  let block = |cell: &Expr| -> Vec<String> {
    crate::syntax::expr_to_output_form_2d(cell)
      .split('\n')
      .map(str::to_string)
      .collect()
  };
  let width =
    |cell: &[String]| cell.iter().map(|l| l.chars().count()).max().unwrap_or(0);
  if !is_matrix {
    let cells: Vec<String> = items
      .iter()
      .map(|item| {
        block(item)
          .iter()
          .map(|line| line.trim_end())
          .collect::<Vec<_>>()
          .join("\n")
      })
      .collect();
    return Some(cells.join(&row_sep));
  }
  let rows: Vec<Vec<Vec<String>>> = items
    .iter()
    .map(|row| match row {
      Expr::List(cells) => cells.iter().map(block).collect(),
      _ => vec![],
    })
    .collect();
  let ncols = rows.iter().map(Vec::len).max().unwrap_or(0);
  let mut widths = vec![0usize; ncols];
  for row in &rows {
    for (widest, cell) in widths.iter_mut().zip(row) {
      *widest = (*widest).max(width(cell));
    }
  }
  if uniform {
    let widest = widths.iter().copied().max().unwrap_or(0);
    widths.fill(widest);
  }
  let col_sep = " ".repeat(col_gap);
  let lines: Vec<String> = rows
    .iter()
    .map(|row| {
      // The cells of a row stand on its last line.
      let height = row.iter().map(Vec::len).max().unwrap_or(1);
      (0..height)
        .map(|i| {
          let padded: Vec<String> = row
            .iter()
            .zip(&widths)
            .map(|(cell, width)| {
              let line = (i + cell.len())
                .checked_sub(height)
                .map_or("", |at| cell[at].as_str());
              let pad = width.saturating_sub(line.chars().count());
              format!("{line}{}", " ".repeat(pad))
            })
            .collect();
          padded.join(&col_sep).trim_end().to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
    })
    .collect();
  Some(lines.join(&row_sep))
}

/// The `{row gap, column gap}` that `TableSpacing` gives a table laid out
/// as text: the number of blank lines between rows and of spaces between
/// columns. `Automatic` is `{1, 3}`; a level that a number or a shorter list
/// leaves out gets no blank line or a single space, so `3` is `{3, 1}`. The
/// columns are never set closer than one space by a single number. `None`
/// when `opts` holds anything other than option rules, or a `TableSpacing`
/// that is no such spacing (an `Automatic` inside a list included), so the
/// caller can leave the expression as written.
fn text_table_spacing(opts: &[Expr]) -> Option<(usize, usize)> {
  let gap = |e: &Expr| match e {
    Expr::Integer(n) => usize::try_from(*n).ok(),
    Expr::Real(x) if (0.0..1e6).contains(x) => Some(x.round() as usize),
    _ => None,
  };
  let mut spacing = (1, 3);
  for opt in opts {
    let Expr::Rule {
      pattern,
      replacement,
    } = opt
    else {
      if crate::syntax::is_rule_expr(opt) {
        continue;
      }
      return None;
    };
    if !matches!(pattern.as_ref(), Expr::Identifier(n) if n == "TableSpacing") {
      continue;
    }
    spacing = match replacement.as_ref() {
      Expr::List(items) => match items.as_slice() {
        [] => (0, 1),
        [r] => (gap(r)?, 1),
        [r, c, ..] => (gap(r)?, gap(c)?),
      },
      Expr::Identifier(s) if s == "Automatic" => (1, 3),
      other => (gap(other)?, 1),
    };
  }
  Some(spacing)
}

/// Render `MatrixForm[matrix, opts…]` (given its arguments) to a text grid.
/// Unlike `TableForm` (which sizes each column independently), every cell is
/// padded to a single uniform width — the widest cell anywhere in the
/// matrix. A flat vector renders as a single column, one element per row.
pub(crate) fn matrix_form_to_string(args: &[Expr]) -> Option<String> {
  let (data, opts) = args.split_first()?;
  text_table(data, text_table_spacing(opts)?, true)
}

/// Recursively remove `HoldForm[x]` wrappers, replacing each with its content.
/// HoldForm is transparent in OutputForm (so `ToString[HoldForm[1 + 1]]` is
/// `1 + 1` and `ToString[f[HoldForm[a + b]]]` is `f[a + b]`), but it is kept in
/// InputForm and the bare REPL echo — hence the stripping happens only in
/// ToString's OutputForm paths, not in the shared formatters. The content is
/// structurally re-emitted (never re-evaluated), so the held form is preserved.
fn strip_hold_form(e: &Expr) -> Expr {
  match e {
    Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "HoldForm" | "HoldCompleteForm")
        && args.len() == 1 =>
    {
      strip_hold_form(&args[0])
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(strip_hold_form).collect::<Vec<_>>().into(),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(strip_hold_form).collect::<Vec<_>>().into())
    }
    Expr::BinaryOp { op, left, right } => {
      binop(*op, strip_hold_form(left), strip_hold_form(right))
    }
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(strip_hold_form(operand)),
    },
    other => other.clone(),
  }
}

/// The text of a number form with too many arguments of which the first is no
/// digit specification either: the call itself.
fn unusable_number_form(name: &str, args: &[Expr]) -> Option<String> {
  let positional = args
    .iter()
    .filter(|a| !crate::syntax::is_rule_expr(a))
    .count();
  if positional < 3
    || crate::quietly(|| with_valid_digit_spec(name, args)).is_none()
  {
    return None;
  }
  let shown: Vec<String> = args.iter().map(expr_to_output).collect();
  Some(format!("{name}[{}]", shown.join(", ")))
}

/// Reports the forms in `e` that have more or fewer arguments than one:
/// `CForm[1, 2]`.
fn report_form_arguments(e: &Expr, as_input: bool) {
  if let Expr::FunctionCall { name, args } = e {
    match name.as_str() {
      // (Input form shows these two as they are.)
      "InputForm" | "FullForm" | "TableForm" | "MatrixForm" if as_input => {}
      "TableForm" | "MatrixForm" if args.is_empty() => {}
      "InputForm" | "FullForm" | "TableForm" | "MatrixForm" => {
        let is_options = |a: &Expr| match a {
          Expr::List(items) => items.iter().all(crate::syntax::is_rule_expr),
          one => crate::syntax::is_rule_expr(one),
        };
        if args.is_empty() {
          crate::emit_message(&format!(
            "{name}::argx: {name} called with 0 arguments; 1 argument is \
             expected."
          ));
        } else if let Some(bad) = args[1..].iter().rfind(|a| !is_options(a)) {
          crate::emit_message(&crate::syntax::format_message_slots(
            &format!(
              "{name}::nonopt: Options expected (instead of {{}}) beyond \
               position 1 in {{}}. An option must be a rule or a list of \
               rules."
            ),
            &[bad, e],
          ));
        } else {
          crate::evaluator::dispatch::unknown_options::check_unknown_options(
            name, args,
          );
        }
      }
      "CForm" | "FortranForm" | "TeXForm" | "MathMLForm" | "OutputForm"
      | "StandardForm" | "TraditionalForm"
        if args.len() != 1 =>
      {
        crate::emit_message(&format!(
          "{name}::argx: {name} called with {} arguments; 1 argument is \
           expected.",
          args.len()
        ));
      }
      "NumberForm" | "ScientificForm" | "EngineeringForm"
      | "AccountingForm" | "PaddedForm"
        if args.iter().skip(2).any(|a| !crate::syntax::is_rule_expr(a)) =>
      {
        crate::emit_message(&format!(
          "{name}::argct: {name} called with {} arguments.",
          args.len()
        ));
      }
      "BaseForm" if args.len() == 1 => {
        crate::emit_message(
          "BaseForm::argr: BaseForm called with 1 argument; 2 arguments are \
           expected.",
        );
      }
      "BaseForm" if args.len() > 2 => {
        crate::emit_message(&format!(
          "BaseForm::argrx: BaseForm called with {} arguments; 2 arguments \
           are expected.",
          args.len()
        ));
      }
      _ => args.iter().for_each(|a| report_form_arguments(a, as_input)),
    }
  } else if let Expr::List(items) = e {
    items
      .iter()
      .for_each(|a| report_form_arguments(a, as_input));
  }
}

/// `InputForm[e, NumberMarks -> …]` without its option: the numbers in `e`
/// carry their marks where it says so.
fn with_number_marks(e: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  let [shown, option] = args.as_slice() else {
    return None;
  };
  let Expr::Rule {
    pattern,
    replacement,
  } = option
  else {
    return None;
  };
  if name != "InputForm"
    || !matches!(pattern.as_ref(), Expr::Identifier(n) if n == "NumberMarks")
  {
    return None;
  }
  if matches!(replacement.as_ref(), Expr::Identifier(b) if b == "True") {
    // Every machine number is written the way `FullForm` writes it.
    if crate::syntax::contains_inexact(shown) {
      let Expr::Real(_) = shown else {
        return None;
      };
      return Some(call1("FullForm", shown.clone()));
    }
  }
  Some(call1("InputForm", shown.clone()))
}

pub fn to_string_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let _text = crate::syntax::AsText::new();
  // The forms take one argument, which only shows once they are written out.
  let marked;
  let args = if let Some((first, rest)) = args.split_first() {
    report_form_arguments(
      first,
      matches!(rest.first(), Some(Expr::Identifier(f)) if f == "InputForm"),
    );
    // `NumberMarks` says how machine numbers are written.
    if let Some(plain) = with_number_marks(first) {
      marked = std::iter::once(plain)
        .chain(rest.iter().cloned())
        .collect::<Vec<_>>();
      &marked[..]
    } else {
      args
    }
  } else {
    args
  };
  // Trailing options other than FormatType (CharacterEncoding, PageWidth,
  // …) are taken off; only CharacterEncoding changes the text.
  let option_name = |a: &Expr| match a {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      match pattern.as_ref() {
        Expr::Identifier(n) | Expr::String(n) if n != "FormatType" => {
          Some(n.clone())
        }
        _ => None,
      }
    }
    _ => None,
  };
  let mut positional = args.len();
  while positional > 1 && option_name(&args[positional - 1]).is_some() {
    positional -= 1;
  }
  // The format types ToString accepts (found by trying every output,
  // box and print form in wolframscript; FullForm, TreeForm, NumberForm
  // and the like are refused).
  const FORMAT_TYPES: &[&str] = &[
    "CForm",
    "FortranForm",
    "InputForm",
    "MathMLForm",
    "OutputForm",
    "ScriptForm",
    "StandardForm",
    "TeXForm",
    "TextForm",
    "TraditionalForm",
  ];
  if args.len() >= 2
    && !matches!(&args[1], Expr::Rule { .. } | Expr::RuleDelayed { .. })
  {
    let valid = matches!(&args[1], Expr::Identifier(f) if FORMAT_TYPES.contains(&f.as_str()));
    if !valid {
      // An expression in a format is shown in it.
      let mut inner = None;
      let formatted = match &args[1] {
        Expr::FunctionCall { name, args: shown }
          if shown.len() == 1
            && matches!(
              name.as_str(),
              "InputForm" | "FullForm" | "CForm" | "FortranForm" | "TeXForm"
            ) =>
        {
          if name == "FullForm" {
            Some(crate::functions::expr_form::render_full_form(&shown[0]))
          } else if matches!(name.as_str(), "OutputForm") {
            None
          } else {
            match to_string_ast(&[shown[0].clone(), id_expr(name)])? {
              Expr::String(ref text) => Some(text.clone()),
              _ => None,
            }
          }
        }
        // So is a number in one of the forms for numbers.
        Expr::FunctionCall { name, args: shown }
          if matches!(
            name.as_str(),
            "NumberForm"
              | "DecimalForm"
              | "ScientificForm"
              | "EngineeringForm"
              | "AccountingForm"
              | "PaddedForm"
              | "PercentForm"
              | "BaseForm"
              | "StandardForm"
              | "TraditionalForm"
              | "OutputForm"
              | "TreeForm"
          ) =>
        {
          match (name.as_str(), shown.len()) {
            ("BaseForm", 0 | 1) => {
              crate::emit_message(&format!(
                "BaseForm::argr: BaseForm called with {} argument{}; 2 \
                 arguments are expected.",
                shown.len(),
                if shown.len() == 1 { "" } else { "s" },
              ));
              None
            }
            (_, 0) => {
              crate::emit_message(&format!(
                "{name}::argm: {name} called with 0 arguments; 1 or more \
                 arguments are expected."
              ));
              None
            }
            ("BaseForm", _) => None,
            _ => {
              inner = Some(&shown[0]);
              let printed = if matches!(
                name.as_str(),
                "StandardForm" | "TraditionalForm" | "TreeForm" | "OutputForm"
              ) {
                &shown[0]
              } else {
                &args[1]
              };
              match to_string_ast(std::slice::from_ref(printed))? {
                Expr::String(ref text) if !text.contains('\n') => {
                  Some(text.clone())
                }
                _ => None,
              }
            }
          }
        }
        _ => None,
      };
      crate::emit_message(&match formatted {
        Some(text) => {
          format!("ToString::fmtval: {text} is not a valid format type.")
        }
        None => crate::syntax::format_message_with_expr(
          "ToString::fmtval: ",
          inner.unwrap_or(&args[1]),
          " is not a valid format type.",
        ),
      });
      return Ok(unevaluated("ToString", args));
    }
  }
  let encoding = args[positional..].iter().find_map(|a| match a {
    Expr::Rule { replacement, .. }
      if option_name(a).as_deref() == Some("CharacterEncoding") =>
    {
      Some(replacement.as_ref().clone())
    }
    _ => None,
  });
  // A few heads print differently under ToString than in the bare
  // script-mode echo (`MessageName` is the one that matters); the renderers
  // tell the two apart by this flag.
  let input_form =
    matches!(args.get(1), Some(Expr::Identifier(f)) if f == "InputForm");
  let result = crate::syntax::rendering_for_to_string(|| {
    if input_form {
      to_string_ast_inner(&args[..positional])
    } else {
      crate::syntax::rendering_to_string_output(|| {
        to_string_ast_inner(&args[..positional])
      })
    }
  })?;
  Ok(match (&result, encoding) {
    (Expr::String(text), Some(encoding)) => {
      Expr::String(encode_to_string_text(text, &encoding, input_form))
    }
    _ => result,
  })
}

/// Apply ToString's CharacterEncoding to the rendered `text`. Under
/// InputForm, None, "ASCII" and "PrintableASCII" spell every non-ASCII
/// character as its `\[Name]` (or `\:xxxx`) escape; "UTF8" spells it as
/// its UTF-8 bytes, one character each.
fn encode_to_string_text(
  text: &str,
  encoding: &Expr,
  input_form: bool,
) -> String {
  let name = match encoding {
    Expr::Identifier(n) | Expr::String(n) => n.as_str(),
    _ => return text.to_string(),
  };
  match name {
    "None" | "ASCII" | "PrintableASCII" if input_form => {
      crate::syntax::ascii_character_escapes(text).into_owned()
    }
    "UTF8" | "UTF-8" => text
      .bytes()
      .map(|b| char::from_u32(b as u32).unwrap_or('?'))
      .collect(),
    _ => text.to_string(),
  }
}

fn to_string_ast_inner(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "ToString expects 1 or 2 arguments".into(),
    ));
  }

  // ToString holds nothing, so an `Unevaluated[…]` written as its own argument
  // loses the wrapper and only the content is printed: `ToString[Unevaluated[
  // 1 + 1], InputForm]` is "1 + 1". A wrapper further in (`{0, Unevaluated[
  // 1 + 1], 9}`) is part of the expression and prints as itself.
  // `FormatType -> form` names the form as an option: `ToString[x,
  // FormatType -> TraditionalForm]` is `ToString[x, TraditionalForm]`.
  let args: Vec<Expr> = std::iter::once(crate::evaluator::strip_unevaluated(
    &args[0],
  ))
  .chain(args[1..].iter().map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "FormatType")
      && matches!(replacement.as_ref(), Expr::Identifier(_)) =>
    {
      replacement.as_ref().clone()
    }
    other => other.clone(),
  }))
  .collect();
  let args = &args[..];

  // `HoldForm` prints as its bare content in OutputForm, so a held form
  // wrapper (`ToString[HoldForm[TraditionalForm[Limit[f, x -> 1]]]]`) is
  // typeset exactly like the unheld wrapper, with its content still
  // unevaluated: the `Limit` stays a `lim` rather than its value.
  let is_output_form = args.len() == 1
    || matches!(&args[1], Expr::Identifier(f) if f == "OutputForm");
  if is_output_form
    && let Expr::FunctionCall { name, args: held } = &args[0]
    && name == "HoldForm"
    && held.len() == 1
    && let Expr::FunctionCall {
      name: form,
      args: form_args,
    } = &held[0]
    && form_args.len() == 1
    && matches!(
      form.as_str(),
      "TraditionalForm" | "StandardForm" | "TeXForm" | "MathMLForm"
    )
  {
    let mut unheld = args.to_vec();
    unheld[0] = held[0].clone();
    return to_string_ast_inner(&unheld);
  }

  // When the requested form is structural InputForm, display-directive
  // wrappers (TableForm, Column, BaseForm, NumberForm, AccountingForm,
  // DecimalForm, PaddedForm) are NOT rendered to their 2D text form — they
  // keep the symbolic head, matching wolframscript:
  // `ToString[Column[{1,2,3}], InputForm]` -> "Column[{1, 2, 3}]". The
  // InputForm branch further down handles this via expr_to_input_form.
  let is_input_form = args.len() == 2
    && matches!(&args[1], Expr::Identifier(f) if f == "InputForm");
  // TeXForm must not take the 2D-OutputForm intercepts below (e.g. Subscript):
  // it is rendered by the dedicated TeX path further down. TraditionalForm
  // is the same story — it typesets into boxes rather than into 2D text, so
  // a display wrapper has to reach its own box rule instead of being
  // flattened to text on the way.
  // (`is_tex_form` reads as "a form that typesets" — the name predates
  // TraditionalForm joining it.)
  let is_tex_form = args.len() == 2
    && matches!(&args[1], Expr::Identifier(f) if
      f == "TeXForm" || f == "TraditionalForm");

  // `StandardForm` typesets into boxes, so a `Style` keeps its `StyleBox`
  // (the size, weight and color) instead of being flattened to its content.
  let is_standard_form = args.len() == 2
    && matches!(&args[1], Expr::Identifier(f) if f == "StandardForm");
  // Every form that typesets into boxes (TeXForm, TraditionalForm,
  // StandardForm) skips the 2D-OutputForm text intercepts below, so e.g.
  // `ToString[Subscript[x, 2], StandardForm]` reaches the box path and is
  // `\!\(\*SubscriptBox[x, 2]\)` rather than the two-line text "x\n 2".
  let typesets = is_tex_form || is_standard_form;

  // TableForm[matrix] — render as an aligned text grid (left-aligned columns
  // padded to the widest cell, three-space separators, blank line between rows).
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "TableForm"
    && !is_input_form
    && !typesets
    && let Some((data, opts)) = inner_args.split_first()
    && opts.iter().all(|opt| {
      matches!(opt, Expr::Rule { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(n) if n == "TableSpacing"))
    })
    && let Some(spacing) = text_table_spacing(opts)
    && let Some(rendered) = text_table(data, spacing, false)
  {
    return Ok(Expr::String(rendered));
  }

  // Grid[matrix] — under ToString, wolframscript renders Grid exactly like
  // TableForm (left-aligned columns padded to the widest cell, three-space
  // separators, blank line between rows). Only the bare one-argument form is
  // handled; option arguments (Frame, alignment, ...) fall through.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "Grid"
    && !is_input_form
    && !typesets
    && inner_args.len() == 1
    && let Some(rendered) = table_form_to_string(&inner_args[0])
  {
    return Ok(Expr::String(rendered));
  }

  // MatrixForm[matrix] — like TableForm but with a single uniform column width
  // (the widest cell anywhere in the matrix) rather than per-column widths.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "MatrixForm"
    && !is_input_form
    && !typesets
    && let Some(rendered) = matrix_form_to_string(inner_args)
  {
    return Ok(Expr::String(rendered));
  }

  // Column[{e1, e2, ...}] / ColumnForm[{e1, e2, ...}] — stack the elements one
  // per line (single newline). Trailing alignment/option arguments do not
  // affect the plain-text form. Column keeps its symbolic head under InputForm;
  // ColumnForm (the legacy directive) renders to text under every form.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && ((name == "Column" && !is_input_form && !typesets)
      || (name == "ColumnForm"
        && !typesets
        && crate::syntax::has_column_alignments(inner_args)))
    && !inner_args.is_empty()
    && let Expr::List(items) = &inner_args[0]
  {
    let lines: Vec<String> = items
      .iter()
      .map(crate::syntax::expr_to_output_form_2d)
      .collect();
    return Ok(Expr::String(lines.join("\n")));
  }

  // A base that is none is reported when it is displayed.
  if let Expr::FunctionCall { name, args: parts } = &args[0]
    && name == "BaseForm"
    && !is_input_form
    && let [_, base] = &parts[..]
    && !matches!(base, Expr::Integer(2..=36))
  {
    crate::emit_message(&if matches!(base, Expr::Integer(1..)) {
      crate::syntax::format_message_slots(
        "BaseForm::basf: Requested base {} should be an integer between 2 \
         and 36.",
        &[base],
      )
    } else {
      crate::syntax::format_message_slots(
        "BaseForm::intpm: Positive machine-sized integer expected at \
         position 2 in {}.",
        &[&args[0]],
      )
    });
  }

  // BaseForm[n, b] — render the integer n in base b with the base shown as a
  // subscript on the line below (e.g. `ff` over `  16`). Base 10 shows no
  // subscript. Negative numbers keep their sign on the digit line.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "BaseForm"
    && !is_input_form
    && inner_args.len() == 2
    && let Expr::Integer(b) = &inner_args[1]
    && (2..=36).contains(b)
    && let Some(digits) = base_form_digits(&inner_args[0], *b)
  {
    let rendered = if *b == 10 {
      digits
    } else {
      let indent = " ".repeat(digits.chars().count());
      format!("{digits}\n{indent}{b}")
    };
    return Ok(Expr::String(rendered));
  }

  // Style[content, directives...] — the directives (font size, weight, color)
  // are display-only and carry no plain-text form, so ToString renders just
  // the inner content. Recurse through ToString (preserving any explicit form
  // argument) so a nested display wrapper such as `NumberForm` still resolves,
  // e.g. `ToString[Style[NumberForm[50., {3, 1}], 18]]` -> "50.0". InputForm
  // and TeXForm keep the literal `Style[...]` head and fall through.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "Style"
    && !is_input_form
    && !typesets
    && !inner_args.is_empty()
  {
    let mut recursed = args.to_vec();
    recursed[0] = inner_args[0].clone();
    return to_string_ast(&recursed);
  }

  // Row[{e1, e2, ...}] / Row[{e1, e2, ...}, sep] — concatenate the elements
  // (joining with `sep` when given). Each element is rendered through ToString
  // so nested display wrappers resolve, matching wolframscript's
  // `ToString[Row[{NumberForm[50., {3, 1}], " pct"}]]` -> "50.0 pct".
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "Row"
    && !is_input_form
    && !typesets
    && !inner_args.is_empty()
    && let Expr::List(items) = &inner_args[0]
  {
    let render = |e: &Expr| -> String {
      let mut recursed = args.to_vec();
      recursed[0] = e.clone();
      match to_string_ast(&recursed) {
        Ok(Expr::String(ref s)) => s.clone(),
        Ok(other) => expr_to_output(&other),
        Err(_) => expr_to_output(e),
      }
    };
    // A rule in separator position is an option (`BaseStyle -> 20`), not
    // a separator.
    let separator = (inner_args.len() >= 2
      && !crate::syntax::is_rule_expr(&inner_args[1]))
    .then(|| (render(&inner_args[1]), inner_args[1].clone()));
    let mut parts: Vec<(String, Expr)> = Vec::new();
    for (i, item) in items.iter().enumerate() {
      if i > 0
        && let Some(sep) = &separator
      {
        parts.push(sep.clone());
      }
      parts.push((render(item), item.clone()));
    }
    // A part laid out over several lines (a fraction) is set beside the
    // others on its baseline rather than having its lines glued on.
    let joined = if parts.iter().any(|(text, _)| text.contains('\n')) {
      crate::syntax::hconcat_output_form_parts(&parts)
    } else {
      parts.into_iter().map(|(text, _)| text).collect()
    };
    return Ok(Expr::String(joined));
  }

  // Quantity[m, unit] — the two string conversions spell the unit out
  // ("3 meters") or abbreviate it ("3 m"); the script-mode echo keeps the
  // `Quantity[3, Meters]` wrapper, so only this path renders words.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "Quantity"
    && !is_input_form
    && !typesets
    && let Some(rendered) = quantity_to_text(inner_args, false)
  {
    return Ok(Expr::String(rendered));
  }

  // A list holding a quantity renders element-wise, so the units inside it
  // are spelled out too: `{1 meter, 2 feet}`.
  if let Expr::List(items) = &args[0]
    && !is_input_form
    && !typesets
    && items.iter().any(contains_quantity)
  {
    let parts: Vec<String> = items
      .iter()
      .map(|e| {
        let mut recursed = args.to_vec();
        recursed[0] = e.clone();
        match to_string_ast(&recursed) {
          Ok(Expr::String(ref s)) => s.clone(),
          _ => to_string_default_form(e),
        }
      })
      .collect();
    return Ok(Expr::String(format!("{{{}}}", parts.join(", "))));
  }

  // NumberForm[x, n], PaddedForm[x, {n, f}], AccountingForm[x] and every
  // option combination they take (NumberPoint, NumberSeparator, DigitBlock,
  // NumberPadding, NumberSigns, SignPadding) go through one renderer, so the
  // three heads cannot drift apart.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && matches!(
      name.as_str(),
      "NumberForm" | "PaddedForm" | "AccountingForm"
    )
    && !is_input_form
    && !typesets
    && !inner_args.is_empty()
    && let Some(rendered) = unusable_number_form(name, inner_args)
      .or_else(|| number_form_family_to_string(name, inner_args))
  {
    return Ok(Expr::String(rendered));
  }

  // ScientificForm[x, n, ExponentFunction -> f] — apply a custom exponent
  // function that re-expresses the number as mantissa × 10^e'. (NumberForm
  // with one is handled by `number_form_family_to_string` above.)
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "ScientificForm"
    && !is_input_form
    && let Some(f) = inner_args.iter().find_map(|a| match a {
      Expr::Rule {
        pattern,
        replacement,
      } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "ExponentFunction") => {
        Some(replacement.as_ref())
      }
      _ => None,
    })
  {
    let positional: Vec<&Expr> = inner_args
      .iter()
      .filter(|a| !matches!(a, Expr::Rule { .. }))
      .collect();
    if let Some(&x) = positional.first() {
      let n = match positional.get(1) {
        Some(Expr::Integer(n)) => *n as i64,
        _ => 6,
      };
      if let Some(rendered) = render_form_threaded(x, |x| {
        number_form_exponent_function_to_string(x, n, f)
      }) {
        return Ok(Expr::String(rendered));
      }
    }
  }

  // ScientificForm[x] / ScientificForm[x, n] — scientific (mantissa × 10^exp)
  // rendering. Default 6 significant figures; the exponent is shown as a
  // superscript on the line above. Exponent 0 collapses to just the mantissa.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "ScientificForm"
    && !is_input_form
    && !is_standard_form
    && let Some(rendered) = exponent_form_to_string(name, inner_args)
  {
    return Ok(Expr::String(rendered));
  }

  // EngineeringForm[x] / EngineeringForm[x, n] — like ScientificForm but the
  // exponent is forced to a multiple of 3 (mantissa in [1, 1000)).
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "EngineeringForm"
    && !is_input_form
    && !is_standard_form
    && let Some(rendered) = exponent_form_to_string(name, inner_args)
  {
    return Ok(Expr::String(rendered));
  }

  // DecimalForm[x] / DecimalForm[x, n] — decimal (non-scientific) rendering.
  // The one-argument form keeps the integer part exact and rounds the fraction
  // to machine precision; the two-argument form rounds to n significant
  // figures. Both always use decimal notation and keep the minus sign.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "DecimalForm"
    && !is_input_form
    && (inner_args.len() == 1 || inner_args.len() == 2)
  {
    let rendered = match inner_args.get(1) {
      None => match &inner_args[0] {
        Expr::Integer(i) => Some(i.to_string()),
        Expr::Real(f) => {
          // From 2^53 up the integer digits are more than machine precision.
          if f.abs() >= 2f64.powi(53) {
            crate::emit_message(
              "DecimalForm::reqsigz: Requested number precision is lower \
               than number of digits shown; padding with zeros.",
            );
          }
          Some(decimal_form_default(*f))
        }
        _ => None,
      },
      Some(Expr::Integer(n @ 1..)) => {
        number_form_to_string(&inner_args[0], *n as i64)
      }
      // Without digits asked for in any sense they are the usual ones.
      Some(specification) => {
        if !matches!(specification, Expr::Integer(0)) {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "DecimalForm::iprf: Formatting specification ",
            specification,
            " should be a positive integer or a pair of positive integers.",
          ));
        }
        match &inner_args[0] {
          Expr::Real(f) => Some(decimal_form_default(*f)),
          other => Some(crate::syntax::expr_to_output(other)),
        }
      }
    };
    if let Some(rendered) = rendered {
      // DecimalForm drops a trailing decimal point when there is no
      // fractional part (wolframscript: `1234568.` -> `1234568`).
      let rendered = rendered
        .strip_suffix('.')
        .map(str::to_string)
        .unwrap_or(rendered);
      return Ok(Expr::String(rendered));
    }
  }

  // PaddedForm[expr, n] / PaddedForm[expr, {n, f}] — right-aligned
  // number rendering (width n+1 for the integer spec, n+2 for {n, f},
  // reserving sign/decimal-point columns like wolframscript). The
  // NumberPadding -> {p1, p2} option replaces the left padding character
  // (e.g. "0" for zero-padded fields), with the sign column filling like
  // the NumberForm NumberPadding handling above. A BaseForm[x, b] inner
  // value pads the base-b digit string and keeps the subscript base line.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "PaddedForm"
    && !is_input_form
    && inner_args.len() >= 2
  {
    let positional: Vec<&Expr> = inner_args
      .iter()
      .filter(|a| !matches!(a, Expr::Rule { .. }))
      .collect();
    if positional.len() == 2 {
      let lpad = number_padding_left(inner_args);
      let rpad = number_padding_right(inner_args);
      if let Some((digits, base)) =
        padded_base_form_digits(positional[0], positional[1], &lpad)
      {
        let rendered = if base == 10 {
          digits
        } else {
          let indent = " ".repeat(digits.chars().count());
          format!("{digits}\n{indent}{base}")
        };
        return Ok(Expr::String(rendered));
      }
      if let Some(rendered) =
        padded_form_to_string(positional[0], positional[1], &lpad, &rpad)
      {
        return Ok(Expr::String(rendered));
      }
    }
  }

  // If the expression is MathMLForm[inner], produce MathML regardless of form argument
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "MathMLForm"
    && inner_args.len() == 1
  {
    let mathml = expr_to_mathml(&inner_args[0]);
    // InputForm includes trailing newline; default/OutputForm does not
    let is_input_form = args.len() == 2
      && matches!(&args[1], Expr::Identifier(f) if f == "InputForm");
    if is_input_form {
      return Ok(Expr::String(mathml));
    }
    return Ok(str_expr(mathml.trim_end_matches('\n')));
  }

  // If the expression is StandardForm[inner], produce box form representation
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "StandardForm"
    && inner_args.len() == 1
  {
    // The same boxes `ToString[inner, StandardForm]` gives, except that
    // a lone atom still sits in a `RowBox` of its own.
    let boxed =
      to_string_ast_inner(&[inner_args[0].clone(), id_expr("StandardForm")])?;
    let prefix = format!("{BOX_START}{BOX_OPEN}{BOX_SEP}");
    if let Expr::String(text) = &boxed
      && let Some(inner) = text
        .strip_prefix(prefix.as_str())
        .and_then(|rest| rest.strip_suffix(BOX_CLOSE))
      && !inner.contains("Box[")
    {
      return Ok(Expr::String(format!(
        "{prefix}RowBox[{{{inner}}}]{BOX_CLOSE}"
      )));
    }
    return Ok(boxed);
  }

  // If the expression is TraditionalForm[inner], produce \!\(\*FormBox[boxes, TraditionalForm]\)
  // using the same box escape notation as StandardForm but wrapped in FormBox.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "TraditionalForm"
    && inner_args.len() == 1
  {
    // Use Unicode box markers (like StandardForm) so that:
    // - OutputForm renders as DisplayForm[FormBox[..., TraditionalForm]]
    // - InputForm renders as \!\(\*FormBox[..., TraditionalForm]\)
    // The number boxes keep every digit and their precision marker, as in
    // `ToString[expr, TraditionalForm]`; only a typeset display rounds them.
    return Ok(Expr::String(traditional_form_box_escape(
      &inner_args[0],
      true,
    )));
  }

  // If the expression is TeXForm[inner], produce TeX representation.
  // When the inner expression's head has user-defined MakeBoxes or
  // Format rules, route through the box AST (so user delimiters like
  // `<~` / `~>` surface in the rendered TeX), otherwise use the
  // direct expression-to-TeX path.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "TeXForm"
    && inner_args.len() == 1
  {
    let inner = &inner_args[0];
    // `TeXForm[InputForm[expr]]` renders the InputForm string of `expr`
    // (with user `Format[…, InputForm]` rules applied) inside `\text{…}`,
    // with `{` / `}` escaped using TeX's `$\{$` / `$\}$` braces.
    if let Expr::FunctionCall {
      name: ifname,
      args: ifargs,
    } = inner
      && ifname == "InputForm"
      && ifargs.len() == 1
    {
      let formatted = crate::evaluator::dispatch::complex_and_special::apply_format_recursively(
        &ifargs[0],
        "InputForm",
      );
      // Use OutputForm-style rendering (strings without surrounding
      // quotes), then escape `{` / `}` using TeX's `$\{$` / `$\}$`.
      let input_text = expr_to_output(&formatted);
      let escaped = input_text.replace('{', "$\\{$").replace('}', "$\\}$");
      return Ok(Expr::String(format!("\\text{{{escaped}}}")));
    }
    if let Expr::FunctionCall { name: head, .. } = inner {
      let has_format = crate::evaluator::assignment::FORMAT_VALUES
        .with(|m| m.borrow().contains_key(head));
      let has_user_mb = crate::FUNC_DEFS.with(|m| {
        m.borrow().get("MakeBoxes").is_some_and(|entries| {
          entries.iter().any(|rule| {
            let conditions = &rule.1;
            // User MakeBoxes patterns like `MakeBoxes[F[x__], fmt_]`
            // are stored as `__StructuralPattern__[__sp0, F[x__]]` in
            // the conditions of the first slot. Check whether any
            // entry's structural pattern matches the inner head.
            conditions.first().is_some_and(|cond| {
              matches!(
                cond,
                Some(Expr::FunctionCall { name: cn, args: ca })
                  if cn == "__StructuralPattern__"
                  && ca.len() == 2
                  && matches!(
                    &ca[1],
                    Expr::FunctionCall { name: pn, .. } if pn == head
                  )
              )
            })
          })
        })
      });
      if has_format || has_user_mb {
        // Pass `TeXForm` as the target so the Format pre-check in
        // MakeBoxes only fires on `Format[…, TeXForm]` rules. User
        // MakeBoxes patterns use `fmt_` and match any form, so they
        // still apply.
        let mb_call =
          call("MakeBoxes", vec![inner.clone(), id_expr("TeXForm")]);
        let previous = TEX_BOXES.with(|c| c.replace(true));
        let boxes = crate::evaluator::evaluate_expr_to_expr(&mb_call);
        TEX_BOXES.with(|c| c.set(previous));
        if let Ok(box_ast) = boxes {
          return Ok(Expr::String(box_ast_to_tex(&box_ast)));
        }
      }
    }
    return Ok(Expr::String(expr_to_tex(inner)));
  }

  // If the expression is OutputForm[inner], produce the OutputForm-rendered
  // text (e.g. `f'[x]` for derivative prime notation). Mirrors what
  // wolframscript prints when ToString unwraps the form wrapper.
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "OutputForm"
    && inner_args.len() == 1
  {
    return Ok(Expr::String(crate::syntax::expr_to_output_form_2d(
      &inner_args[0],
    )));
  }

  // `ToString[InputForm[expr]]` (single arg, default OutputForm rendering)
  // unwraps the InputForm head and renders the inner expression in
  // InputForm — wolframscript prints `a + b`, not `InputForm[a + b]`,
  // because the outer form is OutputForm and `InputForm[x]`'s OutputForm
  // is the InputForm of x.
  //
  // For the 2-arg form `ToString[InputForm[expr], InputForm]` the target
  // is structural InputForm, which keeps the `InputForm[…]` head visible
  // (`"InputForm[a + b]"`). Skip this unwrap path in that case; the
  // 2-arg branch below renders the wrapped expression via
  // `expr_to_input_form`, which preserves the wrapper.
  if args.len() == 1
    && let Expr::FunctionCall {
      name,
      args: inner_args,
    } = &args[0]
    && name == "InputForm"
    && inner_args.len() == 1
  {
    let formatted =
      crate::evaluator::dispatch::complex_and_special::apply_format_recursively(
        &inner_args[0],
        "InputForm",
      );
    return Ok(Expr::String(crate::syntax::expr_to_input_form(&formatted)));
  }

  // If the expression is FortranForm[inner], produce Fortran representation
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "FortranForm"
    && inner_args.len() == 1
  {
    return Ok(Expr::String(expr_to_fortran(&inner_args[0])));
  }

  // If the expression is CForm[inner], produce C representation
  if let Expr::FunctionCall {
    name,
    args: inner_args,
  } = &args[0]
    && name == "CForm"
    && inner_args.len() == 1
  {
    return Ok(Expr::String(expr_to_c(&inner_args[0])));
  }

  // Check for form argument
  if args.len() == 2
    && let Expr::Identifier(form) = &args[1]
  {
    match form.as_str() {
      "InputForm" => {
        // If the expression is CForm[inner], produce C code instead
        if let Expr::FunctionCall {
          name,
          args: inner_args,
        } = &args[0]
          && name == "CForm"
          && inner_args.len() == 1
        {
          return Ok(Expr::String(expr_to_c(&inner_args[0])));
        }
        // InputForm: infix operators + quoted strings. Apply
        // user-defined `Format[head[…], InputForm]` rules bottom-up
        // first so e.g. `Format[F[x_, y_], InputForm] := {F[x], "In"}`
        // surfaces in the printed text.
        let formatted =
          crate::evaluator::dispatch::complex_and_special::apply_format_recursively(
            &args[0],
            "InputForm",
          );
        let s = crate::syntax::expr_to_input_form(&formatted);
        return Ok(Expr::String(s));
      }
      "TeXForm" => {
        return Ok(Expr::String(expr_to_tex(&args[0])));
      }
      "CForm" => {
        return Ok(Expr::String(expr_to_c(&args[0])));
      }
      "FortranForm" => {
        return Ok(Expr::String(expr_to_fortran(&args[0])));
      }
      "OutputForm" => {
        // Apply user-defined `Format[head[…], OutputForm]` rules
        // bottom-up before rendering, matching wolframscript.
        let formatted = strip_hold_form(
          &crate::evaluator::dispatch::complex_and_special::apply_format_recursively(
            &args[0],
            "OutputForm",
          ),
        );
        let formatted =
          crate::functions::list_helpers_ast::summarize_array_objects(
            &formatted,
          );
        let s = crate::syntax::expr_to_output_form_2d(&formatted);
        return Ok(Expr::String(s));
      }
      "TraditionalForm" => {
        // Typeset into TraditionalForm boxes and hand them back in the
        // box-syntax escape notation `\!\(\*FormBox[…, TraditionalForm]\)`,
        // the same way `ToString[expr, StandardForm]` returns its boxes —
        // a String that displays as the typeset expression rather than as
        // its own source. `Sin[x]` becomes
        // `RowBox[{"sin", "(", "x", ")"}]`, a quotient a `FractionBox`.
        // Like wolframscript, the number boxes keep every digit and their
        // precision marker (`"0.7967806891350713`"`, `"2.`4."`); the
        // typeset display rounds them to what a front end shows.
        return Ok(Expr::String(traditional_form_box_escape(&args[0], true)));
      }
      "StandardForm" => {
        // Build the box AST via MakeBoxes (which dispatches user-defined
        // Format / MakeBoxes rules), then encode it using Wolfram's
        // box-syntax escape characters (`\!\(\*…\)`). The resulting
        // String displays as `DisplayForm[…]` in OutputForm — matching
        // what wolframscript prints for `ToString[expr, StandardForm]`.
        let make_boxes_call =
          call("MakeBoxes", vec![args[0].clone(), id_expr("StandardForm")]);
        let box_ast = crate::evaluator::evaluate_expr_to_expr(&make_boxes_call)
          .unwrap_or_else(|_| args[0].clone());
        let box_inner_text = linear_syntax_box_text(&box_ast);
        return Ok(Expr::String(format!(
          "{BOX_START}{BOX_OPEN}{BOX_SEP}{box_inner_text}{BOX_CLOSE}"
        )));
      }
      _ => {}
    }
  }
  // Other forms: fall through to default (OutputForm-like) behavior

  // ToString[FullForm[expr]] returns the structural FullForm string of `expr`,
  // matching wolframscript: `ToString[FullForm[(a*Sqrt[x])^-1]]` →
  // `Times[Power[a, -1], Power[x, Rational[-1, 2]]]`.
  if args.len() == 1
    && let Expr::FunctionCall {
      name,
      args: inner_args,
    } = &args[0]
    && name == "FullForm"
    && inner_args.len() == 1
  {
    return Ok(Expr::String(crate::functions::expr_form::full_form_text(
      &inner_args[0],
    )));
  }

  // Special case: StringForm["template", args...] → substitute placeholders
  if let Expr::FunctionCall {
    name,
    args: sf_args,
  } = &args[0]
    && name == "StringForm"
    && !sf_args.is_empty()
    && let Expr::String(template) = &sf_args[0]
  {
    // Each argument is rendered through ToString itself so a nested display
    // wrapper resolves, matching wolframscript's
    // `ToString[StringForm["v = ``", NumberForm[4.123, {5, 2}]]]` -> "v = 4.12".
    let render = |e: &Expr| -> String {
      let mut recursed = args.to_vec();
      recursed[0] = e.clone();
      match to_string_ast(&recursed) {
        Ok(Expr::String(ref s)) => s.clone(),
        Ok(other) => expr_to_output(&other),
        Err(_) => expr_to_output(e),
      }
    };
    return Ok(Expr::String(format_string_form_laid_out(
      template,
      &sf_args[1..],
      render,
    )));
  }

  // Arbitrary-precision numbers: ToString drops the `\`p` precision marker
  // and returns the decimal expansion rounded (not truncated) to `p`
  // significant figures, matching wolframscript: `ToString[N[Pi, 5]]` is
  // "3.1416" (not "3.1415") and `ToString[N[999/1000, 2]]` is "1.0".
  if let Expr::BigFloat(digits, prec) = &args[0] {
    let text = format_bigfloat_for_to_string(digits, *prec);
    // In scientific form the exponent is set raised, as for a machine real.
    return Ok(Expr::String(if text.contains("*^") {
      crate::syntax::expr_to_output_form_2d(&Expr::Raw(text))
    } else {
      text
    }));
  }

  // Default (no form or unrecognized form): OutputForm.
  // Resolve any nested form wrappers (TeXForm, CForm, FortranForm) first,
  // matching wolframscript behavior where ToString extracts form conversions.
  // Then truncate machine-precision Reals to 6 significant digits — Wolfram's
  // ToString default for `Real` values, which is *not* the same as the REPL
  // /Print display (those keep full f64 precision). The default form IS
  // OutputForm, so the 2D renderer applies: `ToString[3/4]` is the
  // three-line `3` / `-` / `4`, and `ToString[x^2]` puts the exponent on
  // its own line (wolframscript-verified; differential fuzzer, seed
  // 1783530056735545937).
  let resolved = strip_hold_form(&resolve_form_wrappers(&args[0]));
  let truncated = truncate_machine_reals_for_to_string(&resolved);
  let truncated =
    crate::functions::list_helpers_ast::summarize_array_objects(&truncated);
  let s = crate::syntax::expr_to_output_form_2d(&truncated);
  Ok(Expr::String(s))
}

/// Format `expr` the way `ToString[expr]` (default OutputForm) does:
/// machine-precision Reals are shown at 6 significant digits (so the f64
/// noise in e.g. `0.47000000000000003` renders as `0.47`). Used for chart
/// labels, which Wolfram typesets in OutputForm rather than full precision.
pub fn to_string_default_form(expr: &Expr) -> String {
  expr_to_output(&truncate_machine_reals_for_to_string(expr))
}

/// Round a machine-precision Real to 6 significant decimal digits — the
/// width wolframscript uses for `ToString[real]` on a default
/// (MachinePrecision) Real. Returns NaN/inf unchanged; 0.0 stays 0.0.
fn round_real_to_6_sig_digits(f: f64) -> f64 {
  if f == 0.0 || !f.is_finite() {
    return f;
  }
  round_shortest_digits(f, 6)
}

/// `f` rounded to `n` significant digits the way wolframscript rounds for
/// display: half up on its shortest decimal digits, not on the binary value
/// behind them — 0.1234565 (binary 0.12345649999…) shows as 0.123457.
/// (Multiplying by 10^k instead would add error of its own: 1.5e10 would
/// come back as 1.4999999999999998e10.)
pub(crate) fn round_shortest_digits(f: f64, n: usize) -> f64 {
  if f == 0.0 || !f.is_finite() || n == 0 {
    return f;
  }
  let shortest = format!("{:e}", f.abs());
  let (mantissa, exponent) =
    shortest.split_once('e').unwrap_or((&shortest, "0"));
  let digits: Vec<u8> = mantissa.bytes().filter(u8::is_ascii_digit).collect();
  if digits.len() <= n {
    return f;
  }
  let mut kept: u128 = digits[..n]
    .iter()
    .fold(0, |acc, d| acc * 10 + u128::from(d - b'0'));
  if digits[n] >= b'5' {
    kept += 1;
  }
  let exponent: i64 = exponent.parse().unwrap_or(0) - (n as i64 - 1);
  let magnitude: f64 = format!("{kept}e{exponent}").parse().unwrap_or(f.abs());
  if f < 0.0 { -magnitude } else { magnitude }
}

/// Render an arbitrary-precision number the way `ToString` does: drop the
/// `` `p `` precision marker and round (not truncate) the decimal expansion
/// to `p` significant figures — matching wolframscript: `ToString[N[Pi, 5]]`
/// is "3.1416" (not "3.1415") and `ToString[N[999/1000, 2]]` is "1.0".
fn format_bigfloat_for_to_string(digits: &str, prec: f64) -> String {
  let trimmed = digits.trim();
  let (sign, body) = if let Some(rest) = trimmed.strip_prefix('-') {
    ("-", rest)
  } else {
    ("", trimmed)
  };
  let prec_digits = if prec > 0.0 {
    crate::bigfloat_shown_digits(body, prec) as i64
  } else {
    prec.round() as i64
  };
  // A zero without a digit, `0.`, unless that is all there is to it.
  if prec < 0.0 && prec > -1.0 && body == "0" {
    return "0.".to_string();
  }
  // Compact storage (`d.ddd…e<exponent>`): round the mantissa and keep the
  // exponent, renormalizing when the rounding carries into a new digit.
  if let Some((mantissa, exponent)) =
    crate::functions::math_ast::numerical::split_compact_digits(body)
  {
    if prec_digits <= 0 {
      return format!("{sign}{mantissa}*^{exponent}");
    }
    let keep = prec_digits as usize;
    let fixed = crate::round_significant(mantissa, keep);
    let (int_part, frac_part) =
      fixed.split_once('.').unwrap_or((fixed.as_str(), ""));
    let all: String = format!("{int_part}{frac_part}")
      .chars()
      .take(keep)
      .collect();
    let (first, rest) = all.split_at(1);
    let exponent = exponent + int_part.len() as i64 - 1;
    return format!("{sign}{first}.{rest}*^{exponent}");
  }
  if prec_digits > 0 {
    let fixed = crate::round_significant(body, prec_digits as usize);
    let text =
      scientific_if_out_of_range(&fixed, prec_digits as usize).unwrap_or(fixed);
    format!("{sign}{text}")
  } else {
    // Non-positive precision (e.g. an accuracy form): keep the digits.
    format!("{sign}{body}")
  }
}

/// A rounded fixed-point expansion (`"3846153846153846000."`) rewritten as
/// `mantissa*^exponent` when wolframscript writes it in scientific form:
/// from 10^6 up, below 10^-5, and wherever the integer part has more
/// digits than the precision (`N[10^6/3, 5]` is `3.3333*^5`). The
/// mantissa keeps `precision` significant digits.
fn scientific_if_out_of_range(fixed: &str, precision: usize) -> Option<String> {
  let (int_part, frac_part) = fixed.split_once('.').unwrap_or((fixed, ""));
  let (exponent, significant): (i64, String) =
    if int_part.trim_start_matches('0').is_empty() {
      let zeros = frac_part.bytes().take_while(|b| *b == b'0').count();
      if zeros == frac_part.len() {
        return None;
      }
      (-(zeros as i64) - 1, frac_part[zeros..].to_string())
    } else {
      let int_part = int_part.trim_start_matches('0');
      (int_part.len() as i64 - 1, format!("{int_part}{frac_part}"))
    };
  let out_of_range =
    !(-5..6).contains(&exponent) || exponent + 1 > precision as i64;
  if !out_of_range {
    return None;
  }
  let digits: String = significant.chars().take(precision.max(1)).collect();
  let (first, rest) = digits.split_at(1);
  Some(format!("{first}.{rest}*^{exponent}"))
}

/// Recursively replace each `Expr::Real(f)` in `expr` with its
/// 6-sig-digit-rounded counterpart, so the default ToString path
/// emits e.g. `15.8406` for the f64 value `15.840646417884168`. Each
/// `Expr::BigFloat` is rendered the same way a top-level BigFloat argument
/// to `ToString` is (backtick marker dropped, rounded to its precision) —
/// otherwise a BigFloat nested inside a List or FunctionCall would print
/// its raw InputForm digits with the marker still attached, e.g.
/// `ToString[{N[Pi, 5]}]` would wrongly be "{3.1415926535897932385`5.}"
/// instead of "{3.1416}".
fn truncate_machine_reals_for_to_string(expr: &Expr) -> Expr {
  round_reals_for_display(expr, true)
}

/// `expr` with every machine-precision Real rounded to the 6 significant
/// digits a front end displays it with, as a typeset (`TraditionalForm`)
/// formula shows `0.15749838632650906` as `0.157498`. Arbitrary-precision
/// numbers keep their digits.
pub(crate) fn round_machine_reals_for_display(expr: &Expr) -> Expr {
  round_reals_for_display(expr, false)
}

/// Round the machine Reals in `expr` to their display width and, with
/// `bigfloats`, spell arbitrary-precision numbers as `ToString` does.
fn round_reals_for_display(expr: &Expr, bigfloats: bool) -> Expr {
  // Every inexact number shows at its display width, wherever it sits:
  // inside comparisons (`x > 6.92078`), rules, associations and pure
  // function bodies just as in plain calls and lists.
  map_expr_tree(expr, &|e| match e {
    // A subnormal number has no machine neighbor with its six digits, so
    // they are spelled out (`4.94066*^-324`).
    Expr::Real(f) if f.is_subnormal() => {
      let text = format!("{f:.5e}");
      let (mantissa, exponent) = text.split_once('e')?;
      let mantissa = mantissa.trim_end_matches('0');
      Some(Expr::Raw(format!("{mantissa}*^{exponent}")))
    }
    Expr::Real(f) => Some(Expr::Real(round_real_to_6_sig_digits(*f))),
    Expr::BigFloat(digits, prec) if bigfloats => {
      Some(Expr::Raw(format_bigfloat_for_to_string(digits, *prec)))
    }
    // `map_expr_tree` stops at function bodies (slot scoping); display
    // rounding has no scope, so recurse into them here.
    Expr::Function { body } => Some(Expr::Function {
      body: Box::new(round_reals_for_display(body, bigfloats)),
    }),
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => Some(Expr::NamedFunction {
      params: params.clone(),
      body: Box::new(round_reals_for_display(body, bigfloats)),
      bracketed: *bracketed,
    }),
    // A number-display form already fixes the digits it shows
    // (`NumberForm[x, 9]` keeps nine), so its number is left untouched.
    Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "NumberForm"
          | "ScientificForm"
          | "EngineeringForm"
          | "PaddedForm"
          | "AccountingForm"
          | "DecimalForm"
      ) =>
    {
      Some(e.clone())
    }
    _ => None,
  })
}

/// Recursively replace TeXForm/CForm/FortranForm wrappers with their converted
/// string representation. This matches wolframscript behavior where ToString
/// extracts the converted form from nested wrappers.
pub(crate) fn resolve_form_wrappers(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args } if args.len() == 1 => match name.as_str()
    {
      "FullForm" | "InputForm" | "StandardForm" | "TraditionalForm" => {
        let text = if name == "FullForm" {
          to_string_ast(std::slice::from_ref(expr))
        } else {
          to_string_ast(&[args[0].clone(), id_expr(name)])
        };
        match text {
          // (A symbol alone is a row of boxes.)
          Ok(Expr::String(ref text))
            if name == "StandardForm"
              && matches!(args[0], Expr::Identifier(_) | Expr::String(_)) =>
          {
            let Some(inner) = text
              .strip_prefix(&format!("{BOX_START}{BOX_OPEN}{BOX_SEP}"))
              .and_then(|t| t.strip_suffix(BOX_CLOSE))
            else {
              return Expr::Identifier(text.clone());
            };
            Expr::Identifier(format!(
              "{BOX_START}{BOX_OPEN}{BOX_SEP}RowBox[{{{inner}}}]{BOX_CLOSE}"
            ))
          }
          Ok(Expr::String(ref text)) if !text.contains('\n') => {
            Expr::Identifier(text.clone())
          }
          _ => resolve_nested_string_forms(expr),
        }
      }
      "OutputForm" => resolve_form_wrappers(&args[0]),
      "TeXForm" => Expr::Identifier(expr_to_tex(&args[0])),
      "CForm" => Expr::Identifier(expr_to_c(&args[0])),
      "FortranForm" => Expr::Identifier(expr_to_fortran(&args[0])),
      _ => resolve_nested_string_forms(expr),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(resolve_form_wrappers).collect())
    }
    _ => resolve_nested_string_forms(expr),
  }
}

/// Fill in every `StringForm` nested inside `expr` (as an element of a list
/// or an argument of a call), as OutputForm does when it formats the
/// enclosing expression: `ToString[{StringForm["(``, ``)", 1, 2], x}]` is
/// "{(1, 2), x}", not the raw `StringForm[…]` call.
fn resolve_nested_string_forms(expr: &Expr) -> Expr {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "StringForm"
        && let Some(Expr::String(template)) = args.first() =>
    {
      let render = |e: &Expr| -> String {
        match to_string_ast(std::slice::from_ref(e)) {
          Ok(Expr::String(ref s)) => s.clone(),
          Ok(other) => expr_to_output(&other),
          Err(_) => expr_to_output(e),
        }
      };
      Expr::Raw(format_string_form_laid_out(template, &args[1..], render))
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(resolve_form_wrappers).collect(),
    },
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => {
      crate::syntax::map_children(expr, &resolve_form_wrappers)
    }
    _ => expr.clone(),
  }
}

/// `expr` with every number in it as `BaseForm[number, base]`, in the shape its
/// text has: with fractions as quotients and signs in front.
pub(crate) fn numbers_in_base(expr: &Expr, base: i128) -> Expr {
  use crate::functions::math_ast::{expr_to_rational, make_rational};
  let shown = |n: &Expr| call("BaseForm", vec![n.clone(), Expr::Integer(base)]);
  let negated = |e: Expr| Expr::UnaryOp {
    op: UnaryOperator::Minus,
    operand: Box::new(e),
  };
  let quotient = |a: Expr, b: Expr| Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left: Box::new(a),
    right: Box::new(b),
  };
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => return shown(expr),
    // (The order of a derivative is no number to show.)
    Expr::CurriedCall { func, args } => {
      return Expr::CurriedCall {
        func: func.clone(),
        args: args.iter().map(|a| numbers_in_base(a, base)).collect(),
      };
    }
    Expr::FunctionCall { name, args }
      if name == "Derivative" && args.len() > 2 =>
    {
      let count = args
        .iter()
        .take_while(|a| matches!(a, Expr::Integer(_)))
        .count();
      return call(
        name,
        args
          .iter()
          .enumerate()
          .map(|(i, a)| {
            if i <= count {
              a.clone()
            } else {
              numbers_in_base(a, base)
            }
          })
          .collect(),
      );
    }
    Expr::FunctionCall { name, args }
      if name == "Complex"
        && let [re, im] = &args[..] =>
    {
      let imaginary = times2(numbers_in_base(im, base), id_expr("I"));
      return if matches!(re, Expr::Integer(0)) {
        imaginary
      } else {
        plus2(numbers_in_base(re, base), imaginary)
      };
    }
    _ => {}
  }
  if let Some((p, q)) = expr_to_rational(expr)
    && p != i128::MIN
  {
    let fraction =
      quotient(shown(&Expr::Integer(p.abs())), shown(&Expr::Integer(q)));
    return if p < 0 { negated(fraction) } else { fraction };
  }
  if let Some((inner, exponent)) =
    crate::functions::symbolic_sums::as_power(expr)
    && !matches!(exponent, Expr::Integer(1))
  {
    let inner_shown = numbers_in_base(&inner, base);
    return match expr_to_rational(&exponent) {
      Some((-1, 1)) => quotient(shown(&Expr::Integer(1)), inner_shown),
      Some((1, 2)) => pow2(inner_shown, exponent),
      Some((-1, 2)) => quotient(
        shown(&Expr::Integer(1)),
        pow2(inner_shown, make_rational(1, 2)),
      ),
      _ => pow2(inner_shown, numbers_in_base(&exponent, base)),
    };
  }
  let factors =
    crate::functions::polynomial_ast::collect_multiplicative_factors(expr);
  if factors.len() > 1 {
    let (mut above, mut below) = (Vec::new(), Vec::new());
    let mut negative = false;
    for factor in &factors {
      if let Some((p, q)) = expr_to_rational(factor)
        && p != i128::MIN
      {
        negative ^= p < 0;
        if p.abs() != 1 {
          above.push(shown(&Expr::Integer(p.abs())));
        }
        if q != 1 {
          below.push(shown(&Expr::Integer(q)));
        }
        continue;
      }
      if let Some((inner, exponent)) =
        crate::functions::symbolic_sums::as_power(factor)
        && let Some((p, q)) = expr_to_rational(&exponent)
        && p < 0
        && p != i128::MIN
      {
        below.push(numbers_in_base(&pow2(inner, make_rational(-p, q)), base));
        continue;
      }
      above.push(numbers_in_base(factor, base));
    }
    let product = |mut parts: Vec<Expr>| match parts.len() {
      0 => shown(&Expr::Integer(1)),
      1 => parts.remove(0),
      _ => times(parts),
    };
    let whole = if below.is_empty() {
      product(above)
    } else {
      quotient(product(above), product(below))
    };
    return if negative { negated(whole) } else { whole };
  }
  crate::syntax::map_children(expr, &|e| numbers_in_base(e, base))
}

/// Convert a Wolfram expression to LaTeX (TeX) notation.
/// Render a box AST (typically the result of `MakeBoxes[expr,
/// StandardForm]`) as TeX. Used by `ToString[TeXForm[expr]]` when the
/// expression's head has user-defined MakeBoxes or Format rules so
/// custom box delimiters (`<~`, `~>`, etc.) surface in the rendered
/// TeX.
fn box_ast_to_tex(expr: &Expr) -> String {
  if let Some(plain_box) = crate::functions::graphics::script_template_box(expr)
  {
    return box_ast_to_tex(&plain_box);
  }
  fn tex_special_chars(s: &str) -> String {
    s.replace('~', "\\sim ")
  }
  match expr {
    Expr::String(s) => {
      // Box-element strings whose contents are wrapped in literal `"`
      // characters represent user-supplied Wolfram strings — wrap
      // their unquoted contents in `\text{…}`. Strings ending in a
      // backtick (the precision/accuracy marker on Real / BigFloat
      // box elements) drop the trailing `\``. Everything else gets
      // TeX special-character translation (notably `~` → `\sim `).
      if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        format!("\\text{{{}}}", &s[1..s.len() - 1])
      } else if let Some(stripped) = s.strip_suffix('`') {
        tex_special_chars(stripped)
      } else {
        tex_special_chars(s)
      }
    }
    Expr::FunctionCall { name, args }
      if name == "RowBox" && args.len() == 1 =>
    {
      if let Expr::List(items) = &args[0] {
        items.iter().map(box_ast_to_tex).collect::<String>()
      } else {
        box_ast_to_tex(&args[0])
      }
    }
    Expr::FunctionCall { name, args }
      if name == "FractionBox"
        && crate::functions::graphics::is_fraction_box_args(args) =>
    {
      format!(
        "\\frac{{{}}}{{{}}}",
        box_ast_to_tex(&args[0]),
        box_ast_to_tex(&args[1])
      )
    }
    Expr::FunctionCall { name, args }
      if name == "SqrtBox" && !args.is_empty() =>
    {
      format!("\\sqrt{{{}}}", box_ast_to_tex(&args[0]))
    }
    Expr::FunctionCall { name, args }
      if name == "SuperscriptBox" && args.len() == 2 =>
    {
      format!(
        "{}^{{{}}}",
        box_ast_to_tex(&args[0]),
        box_ast_to_tex(&args[1])
      )
    }
    Expr::FunctionCall { name, args }
      if name == "SubscriptBox" && args.len() == 2 =>
    {
      format!(
        "{}_{{{}}}",
        box_ast_to_tex(&args[0]),
        box_ast_to_tex(&args[1])
      )
    }
    _ => expr_to_tex(expr),
  }
}

/// Render a BigFloat digit string at exactly `prec` significant digits. Used
/// by TeX/C/Fortran rendering where the precision-tag suffix isn't shown but
/// the digit count should still reflect the stored precision. `digits` is
/// e.g. `-14.` or `3.14`; `prec` is the significant-digit count. Returns
/// `-14.0` for `("-14.", 3.0)`.
fn pad_bigfloat_to_precision(digits: &str, prec: f64) -> String {
  let prec_target = prec.round().max(0.0) as usize;
  if prec_target == 0 {
    return digits.to_string();
  }
  let (sign, rest) = if let Some(r) = digits.strip_prefix('-') {
    ("-", r)
  } else {
    ("", digits)
  };
  format!("{sign}{}", crate::round_significant(rest, prec_target))
}

/// The rows of `items` when it is a matrix for TeX purposes: every element is
/// a list, they all have the same length, and that length is not zero. (Their
/// entries may be anything, including lists — `{{{1, 2}}, {{3, 4}}}` is a
/// one-column array of two lists.)
fn tex_matrix_rows(items: &[Expr]) -> Option<Vec<Vec<Expr>>> {
  if items.is_empty() {
    return None;
  }
  let mut rows = Vec::with_capacity(items.len());
  for item in items {
    let Expr::List(row) = item else {
      return None;
    };
    rows.push(row.to_vec());
  }
  let width = rows[0].len();
  if width == 0 || rows.iter().any(|r| r.len() != width) {
    return None;
  }
  Some(rows)
}

thread_local! {
  /// Set by the sum renderer just before it renders a term, and consumed by
  /// the product renderer: a negated `Star` term of a sum is written
  /// without brackets (`a-\frac{1}{2}*f(x)`), while on its own it is
  /// `-\left(\frac{1}{2}*f(x)\right)`.
  static TEX_SUM_TERM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
  /// Set while the contents of a `HoldForm` are rendered: a held expression
  /// is shown exactly as written, so its sums and products keep their
  /// argument order instead of being rearranged for display.
  static TEX_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
  /// Nesting depth of `expr_to_tex`. Only the outermost call applies the
  /// user's `Format[…, TraditionalForm]` rules and trims the result.
  static TEX_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether the expression being rendered sits inside a `HoldForm`.
fn tex_held() -> bool {
  TEX_HELD.with(std::cell::Cell::get)
}

/// Render an expression as TeX, the way `TeXForm` does.
///
/// wolframscript typesets through `TraditionalForm`, so a user-defined
/// `Format[head[…], TraditionalForm]` rule shapes the output (Rubi's `Int`
/// shows as an integral sign); the rules are applied once, to the whole
/// expression, before rendering. The result is trimmed at the end only —
/// every TeX control word is written with a trailing space (`\pi `), which
/// wolframscript keeps inside the string and drops at its end.
pub fn expr_to_tex(expr: &Expr) -> String {
  struct Depth;
  impl Drop for Depth {
    fn drop(&mut self) {
      TEX_DEPTH.with(|d| d.set(d.get() - 1));
    }
  }
  let outermost = TEX_DEPTH.with(|d| {
    let depth = d.get();
    d.set(depth + 1);
    depth == 0
  });
  let _depth = Depth;
  if !outermost {
    return expr_to_tex_inner(expr);
  }
  use crate::evaluator::dispatch::complex_and_special as forms;
  let formatted = if forms::has_format_rules() {
    Some(forms::apply_format_recursively(expr, "TraditionalForm"))
  } else {
    None
  };
  let was_held = TEX_HELD.with(|h| h.replace(false));
  let out = expr_to_tex_inner(formatted.as_ref().unwrap_or(expr));
  TEX_HELD.with(|h| h.set(was_held));
  out.trim_end().to_string()
}

fn expr_to_tex_inner(expr: &Expr) -> String {
  // Only a product consumes the "term of a sum" flag; any other node
  // clears it so it cannot leak into a nested product.
  let is_product = matches!(
    expr,
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } | Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      ..
    }
  ) || matches!(expr, Expr::FunctionCall { name, args }
      if name == "Times" && args.len() >= 2);
  if !is_product {
    TEX_SUM_TERM.with(|f| f.set(false));
  }
  // HoldForm[x] is a display wrapper; render its content transparently —
  // but as written, without the reordering an evaluated sum gets.
  if let Expr::FunctionCall { name, args } = expr
    && matches!(name.as_str(), "HoldForm" | "HoldCompleteForm")
    && args.len() == 1
  {
    let was_held = TEX_HELD.with(|h| h.replace(true));
    let out = expr_to_tex(&args[0]);
    TEX_HELD.with(|h| h.set(was_held));
    return out;
  }
  // OutputForm[x] renders the content to its OutputForm text first, then
  // TeXForm wraps that in `\text{…}`. Wolfram prints
  // `b // OutputForm // TeXForm` as `\text{b}`.
  if let Expr::FunctionCall { name, args } = expr
    && name == "OutputForm"
    && args.len() == 1
  {
    let rendered = crate::syntax::expr_to_output_form_2d(&args[0]);
    return format!("\\text{{{rendered}}}");
  }
  match expr {
    Expr::Integer(n) => n.to_string(),
    Expr::BigInteger(n) => n.to_string(),
    Expr::Real(f) => tex_real(*f),
    Expr::BigFloat(digits, prec) => tex_bigfloat(expr, digits, *prec),
    Expr::String(s) => format!("\\text{{{}}}", tex_escape_text(s)),
    // Raw is the rendered output of OutputForm / 2d boxes — treat as text.
    Expr::Raw(s) => format!("\\text{{{s}}}"),
    Expr::Identifier(name) | Expr::Constant(name) => tex_identifier(name),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => tex_product(expr),
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => format!("\\neg {}", tex_logic_operand(operand, "Not", 40)),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      TEX_SUM_TERM.with(|f| f.set(true));
      let l = expr_to_tex(left);
      TEX_SUM_TERM.with(|f| f.set(true));
      let r = expr_to_tex(right);
      TEX_SUM_TERM.with(|f| f.set(false));
      // Check if right side starts with minus to avoid x+-y
      if r.starts_with('-') {
        format!("{l}{r}")
      } else {
        format!("{l}+{r}")
      }
    }
    // A held `a - b` is written as it stands: the subtrahend is bracketed
    // when it is a sum (`a-(b-c)`), and `a - -b` keeps both signs.
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      TEX_SUM_TERM.with(|f| f.set(true));
      let l = expr_to_tex(left);
      TEX_SUM_TERM.with(|f| f.set(true));
      let r = expr_to_tex(right);
      TEX_SUM_TERM.with(|f| f.set(false));
      let r = if is_tex_sum(right) { tex_paren(&r) } else { r };
      format!("{l}-{r}")
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times | BinaryOperator::Divide,
      ..
    } => tex_product(expr),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => tex_power(left, right),
    Expr::BinaryOp {
      op: BinaryOperator::And,
      left,
      right,
    } => format!(
      "{}\\land {}",
      tex_logic_operand(left, "And", 20),
      tex_logic_operand(right, "And", 20)
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Or,
      left,
      right,
    } => format!(
      "{}\\lor {}",
      tex_logic_operand(left, "Or", 20),
      tex_logic_operand(right, "Or", 20)
    ),
    Expr::BinaryOp {
      op: BinaryOperator::StringJoin,
      left,
      right,
    } => format!("{} \\diamond {}", expr_to_tex(left), expr_to_tex(right)),
    Expr::BinaryOp {
      op: BinaryOperator::Alternatives,
      left,
      right,
    } => format!("{} | {}", expr_to_tex(left), expr_to_tex(right)),
    Expr::Comparison {
      operands,
      operators,
    } => {
      let mut result = expr_to_tex(&operands[0]);
      for (i, op) in operators.iter().enumerate() {
        let op_tex = match op {
          ComparisonOp::Equal => "=",
          ComparisonOp::NotEqual => "\\neq ",
          ComparisonOp::Less => "<",
          ComparisonOp::LessEqual => "\\leq ",
          ComparisonOp::Greater => ">",
          ComparisonOp::GreaterEqual => "\\geq ",
          ComparisonOp::SameQ => "===",
          ComparisonOp::UnsameQ => "=!=",
        };
        result.push_str(op_tex);
        if i + 1 < operands.len() {
          result.push_str(&expr_to_tex(&operands[i + 1]));
        }
      }
      result
    }
    Expr::List(items) => {
      // A rectangular list of non-empty rows is typeset as an array; anything
      // else (a vector, a ragged list, empty rows) keeps the brace form.
      if tex_matrix_rows(items).is_some()
        && let Some(array) = tex_array_body(expr, false)
      {
        return format!("\\left(\n{array}\n\\right)");
      }
      let parts: Vec<String> = items.iter().map(expr_to_tex).collect();
      tex_braces(&parts.join(","))
    }
    Expr::FunctionCall { name, args } => tex_function_call(name, args),
    // Patterns are typeset as text, with the blanks escaped for TeX:
    // `x_` is `\text{x$\_$}`, `d_Integer` is `\text{d$\_$Integer}`.
    Expr::Pattern {
      name,
      head,
      blank_type,
    } => tex_pattern_text(name, head.as_deref(), *blank_type),
    Expr::PatternOptional {
      name,
      head,
      default,
    } => match default {
      Some(default) => format!(
        "{}:{}",
        tex_pattern_text(name, head.as_deref(), 1),
        expr_to_tex(default)
      ),
      None => format!("\\text{{{}$\\_$.}}", tex_escape_text(name)),
    },
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => format!(
      "{}?{}",
      tex_pattern_text(name, head.as_deref(), *blank_type),
      expr_to_tex(test)
    ),
    // wolframscript writes the arrow tight on its left: `x\to y` — unless
    // the left side ends in a macro, which needs the separating space
    // (`\alpha \to y`).
    Expr::Rule {
      pattern,
      replacement,
    } => format!(
      "{}\\to {}",
      tex_arrow_lhs(pattern),
      expr_to_tex(replacement)
    ),
    // A delayed rule keeps the colon of `:>`: `x:\to y`.
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => format!(
      "{}:\\to {}",
      tex_arrow_lhs(pattern),
      expr_to_tex(replacement)
    ),
    // An association is bracketed with the private-use code points
    // wolframscript uses for `<|` and `|>`.
    Expr::Association(pairs) => {
      let parts: Vec<String> = pairs
        .iter()
        .map(|(k, v)| match v {
          Expr::RuleDelayed { replacement, .. } => {
            format!("{}:\\to {}", tex_arrow_lhs(k), expr_to_tex(replacement))
          }
          _ => format!("{}\\to {}", tex_arrow_lhs(k), expr_to_tex(v)),
        })
        .collect();
      format!("\\unicode{{f113}}{}\\unicode{{f114}}", parts.join(","))
    }
    Expr::CurriedCall { func, args } => {
      // `Inactive[f][x…]` typesets like the active call, except that an
      // inactive product shows its `\times`.
      if let Expr::FunctionCall { name, args: inner } = func.as_ref()
        && name == "Inactive"
        && inner.len() == 1
        && let Expr::Identifier(head) = &inner[0]
      {
        if head == "Times" {
          return args
            .iter()
            .map(expr_to_tex)
            .collect::<Vec<_>>()
            .join("\\times ");
        }
        return tex_function_call(head, args);
      }
      // Derivative[orders…][f]  -> f', f'', f^{(n)}, …
      if let Expr::FunctionCall { name, args: orders } = func.as_ref()
        && name == "Derivative"
        && args.len() == 1
      {
        return tex_derivative(orders, &args[0], None);
      }
      // Derivative[orders…][f][x…]  -> f'(x), f''(x), f^{(n)}(x), …
      if let Expr::CurriedCall {
        func: inner_func,
        args: inner_args,
      } = func.as_ref()
        && let Expr::FunctionCall { name, args: orders } = inner_func.as_ref()
        && name == "Derivative"
        && inner_args.len() == 1
      {
        return tex_derivative(orders, &inner_args[0], Some(args));
      }
      // `f[a][b]` is `f(a)(b)`; a compound head is bracketed first:
      // `f[a][b][c]` is `(f(a)(b))(c)` and `(a b)[c]` is `(a b)(c)`.
      let head = match func.as_ref() {
        Expr::CurriedCall { .. }
        | Expr::BinaryOp { .. }
        | Expr::UnaryOp { .. } => tex_paren(&expr_to_tex(func)),
        Expr::FunctionCall { name, args: inner }
          if matches!(name.as_str(), "Plus" | "Times") && inner.len() >= 2 =>
        {
          tex_paren(&expr_to_tex(func))
        }
        _ => expr_to_tex(func),
      };
      format!("{head}{}", tex_paren_list(args))
    }
    _ => expr_to_output(expr),
  }
}

/// The TeX text of a pattern: the name, the blanks written as `$\_$` and an
/// optional head, all inside `\text{…}` as wolframscript writes it.
fn tex_pattern_text(name: &str, head: Option<&str>, blanks: u8) -> String {
  let blanks = "\\_".repeat(usize::from(blanks.max(1)));
  format!(
    "\\text{{{}${blanks}${}}}",
    tex_escape_text(name),
    head.map_or_default(tex_escape_text)
  )
}

/// Whether rendered TeX is "tall" — holds a fraction, radical, script,
/// stacked accent or derivative prime — so that the delimiters around it
/// need `\left…\right` sizing. Text runs (`\text{x$\_$}`) are ignored:
/// their contents are typeset as words, not as mathematics.
fn tex_is_tall(inner: &str) -> bool {
  let mut rest = inner;
  let mut stripped = String::with_capacity(inner.len());
  while let Some(start) = rest.find("\\text{") {
    stripped.push_str(&rest[..start]);
    let body = &rest[start + "\\text{".len()..];
    let mut depth = 1usize;
    let mut end = body.len();
    for (i, c) in body.char_indices() {
      match c {
        '{' => depth += 1,
        '}' => {
          depth -= 1;
          if depth == 0 {
            end = i + 1;
            break;
          }
        }
        _ => {}
      }
    }
    rest = &body[end..];
  }
  stripped.push_str(rest);
  ["\\frac", "\\sqrt", "\\overset", "\\underset", "^", "_", "'"]
    .iter()
    .any(|marker| stripped.contains(marker))
}

/// Wrap rendered TeX in a delimiter pair, sized with `\left…\right` when
/// the content is tall: `f(x)` but `f\left(\frac{a}{b}\right)`.
fn tex_wrap(inner: &str, open: &str, close: &str) -> String {
  if tex_is_tall(inner) {
    format!("\\left{open}{inner}\\right{close}")
  } else {
    format!("{open}{inner}{close}")
  }
}

/// Parenthesize rendered TeX, sizing the parentheses to the content.
fn tex_paren(inner: &str) -> String {
  tex_wrap(inner, "(", ")")
}

/// Square-bracket rendered TeX, sizing the brackets to the content.
fn tex_bracket(inner: &str) -> String {
  tex_wrap(inner, "[", "]")
}

/// Brace rendered TeX as a list, sizing the braces to the content.
fn tex_braces(inner: &str) -> String {
  tex_wrap(inner, "\\{", "\\}")
}

/// A script (sub- or superscript) needs braces only when it is more than
/// one character: `^n` but `^{n+1}`.
fn tex_script_group(tex: &str) -> String {
  if tex.chars().count() == 1 {
    tex.to_string()
  } else {
    format!("{{{tex}}}")
  }
}

/// The body of an integral, sum, product or derivative: a sum is bracketed
/// (`\int (a+b) \, dx`, `\int \left(\frac{a}{b}+c\right) \, dx`), anything
/// else stands as it is.
fn tex_summand(body: &Expr) -> String {
  let tex = expr_to_tex(body);
  if is_tex_sum(body) {
    tex_paren(&tex)
  } else {
    tex
  }
}

/// A function's argument list, comma-separated inside sized parentheses.
fn tex_paren_list(args: &[Expr]) -> String {
  tex_paren(&args.iter().map(expr_to_tex).collect::<Vec<_>>().join(","))
}

/// The factors a product is made of, in writing order, as `Times` would
/// hold them: nested products are flattened, a division contributes its
/// divisor as a reciprocal power, and a unary minus contributes a `-1`.
/// `inverted` collects the factors of a divisor.
fn product_factors(expr: &Expr, inverted: bool, out: &mut Vec<Expr>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      product_factors(left, inverted, out);
      product_factors(right, inverted, out);
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      product_factors(left, inverted, out);
      product_factors(right, !inverted, out);
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      out.push(Expr::Integer(-1));
      product_factors(operand, inverted, out);
    }
    Expr::FunctionCall { name, args } if name == "Times" => {
      for arg in args {
        product_factors(arg, inverted, out);
      }
    }
    _ if !inverted => out.push(expr.clone()),
    // A divisor that is itself a power flips its exponent's sign; anything
    // else becomes a reciprocal.
    Expr::FunctionCall { name, args }
      if name == "Power"
        && args.len() == 2
        && matches!(&args[1], Expr::Integer(_)) =>
    {
      let Expr::Integer(n) = &args[1] else {
        unreachable!()
      };
      out.push(pow(args[0].clone(), Expr::Integer(-n)));
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } if matches!(right.as_ref(), Expr::Integer(_)) => {
      let Expr::Integer(n) = right.as_ref() else {
        unreachable!()
      };
      out.push(pow(left.as_ref().clone(), Expr::Integer(-n)));
    }
    _ => out.push(pow(expr.clone(), Expr::Integer(-1))),
  }
}

/// Render a product written with infix operators (`a b / c`, `-x`) through
/// the same path as an evaluated `Times`, so it becomes one fraction with
/// its sign in front.
fn tex_product(expr: &Expr) -> String {
  let mut factors = Vec::new();
  product_factors(expr, false, &mut factors);
  tex_times_nary_with(&factors, false)
}

/// The terms of a sum written with infix operators or as a `Plus` call, in
/// writing order; a subtrahend arrives negated.
fn sum_terms(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      left,
      right,
    } => {
      sum_terms(left, out);
      sum_terms(right, out);
    }
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      left,
      right,
    } => {
      sum_terms(left, out);
      out.push(neg(right.as_ref().clone()));
    }
    Expr::FunctionCall { name, args } if name == "Plus" => {
      out.extend(args.iter().cloned());
    }
    Expr::FunctionCall { name, args } if name == NEGATED_SUM => {
      let mut inner = Vec::new();
      sum_terms(&args[0], &mut inner);
      out.extend(inner.into_iter().map(neg));
    }
    _ => out.push(expr.clone()),
  }
}

/// Whether an expression is a sum (`a + b`, `a - b`, `Plus[a, b]`).
fn is_tex_sum(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    }
  ) || matches!(expr, Expr::FunctionCall { name, args }
      if (name == "Plus" && args.len() >= 2)
        || (name == NEGATED_SUM && args.len() == 1))
}

/// A private wrapper the product renderer puts around a sum that absorbs
/// the product's minus sign (`-(a + b) c` → `(-a-b) c`); it never leaves
/// the renderer.
const NEGATED_SUM: &str = "TeX`NegatedSum";

/// A sum with its sign flipped, term by term: `-(a + b)` is `-a-b`, the way
/// wolframscript distributes a minus over a held sum.
fn tex_negated_sum(sum: &Expr) -> String {
  let mut terms = Vec::new();
  sum_terms(sum, &mut terms);
  let negated: Vec<Expr> = terms.into_iter().map(neg).collect();
  tex_function_call("Plus", &negated)
}

/// Convert an identifier to its TeX representation.
/// Wrap already-rendered TeX in a delimiter pair (`\lfloor`/`\rfloor`, `|`/`|`,
/// `\|`/`\|`, …). wolframscript sizes the delimiters with `\left…\right` when
/// the content is "tall" — a fraction, radical, superscript or subscript —
/// (Floor[x/2] → `\left\lfloor \frac{x}{2}\right\rfloor`) and uses the plain
/// delimiters otherwise (Floor[x] → `\lfloor x\rfloor`).
fn tex_delimited(inner: &str, ldelim: &str, rdelim: &str) -> String {
  // The closing delimiter is written with a trailing space, like a control
  // word (`| x| `, `\lfloor x\rfloor `); the end of the output is trimmed.
  if tex_is_tall(inner) {
    format!("\\left{ldelim} {inner}\\right{rdelim} ")
  } else {
    format!("{ldelim} {inner}{rdelim} ")
  }
}

/// The superscript a `Direction` option puts on a one-sided limit point:
/// `"FromAbove"` and `Direction -> -1` approach from the right (`^+`),
/// `"FromBelow"` and `Direction -> 1` from the left (`^-`).
fn tex_limit_direction(option: &Expr) -> Option<&'static str> {
  let Expr::Rule {
    pattern,
    replacement,
  } = option
  else {
    return None;
  };
  if !matches!(pattern.as_ref(), Expr::Identifier(n) if n == "Direction") {
    return None;
  }
  match replacement.as_ref() {
    Expr::String(s) if s == "FromAbove" => Some("^+"),
    Expr::String(s) if s == "FromBelow" => Some("^-"),
    Expr::Integer(-1) => Some("^+"),
    Expr::Integer(1) => Some("^-"),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } if matches!(operand.as_ref(), Expr::Integer(1)) => Some("^+"),
    _ => None,
  }
}

/// TeX rendering of a machine real. wolframscript typesets the DISPLAY form
/// (six significant figures), writing a large magnitude as
/// `1.23457\times 10^6`. A magnitude below `1e-5` is the one case it gives
/// up on: it prints the InputForm text — precision backtick, `*^` and all —
/// inside a `\text{…}`.
fn tex_real(f: f64) -> String {
  if !f.is_finite() {
    return crate::syntax::format_real(f);
  }
  let parts = crate::functions::graphics::machine_real_display_parts(f);
  match parts.exponent {
    None => parts.mantissa,
    Some(exponent) if exponent > 0 => {
      // TeX braces are only needed once the exponent has more than one
      // character: `10^6` but `10^{10}`.
      let exponent = exponent.to_string();
      if exponent.len() == 1 {
        format!("{}\\times 10^{}", parts.mantissa, exponent)
      } else {
        format!("{}\\times 10^{{{}}}", parts.mantissa, exponent)
      }
    }
    Some(_) => {
      let raw = crate::syntax::format_real(f);
      match raw.split_once("*^") {
        Some((mantissa, exponent)) => format!(
          "\\text{{{mantissa}$\\grave{{ }}$*${{}}^{{\\wedge}}${exponent}}}"
        ),
        None => raw,
      }
    }
  }
}

/// TeX rendering of a precision-tagged BigFloat: its decimal digits (no
/// precision marker), padded with trailing zeros to show all `prec`
/// significant digits (`-14.`3` → `-14.0`). As for a machine real, a
/// magnitude from `10^6` on is written `1.50\times 10^6`, and one below
/// `10^-5` as its InputForm text inside a `\text{…}`.
fn tex_bigfloat(expr: &Expr, digits: &str, prec: f64) -> String {
  let (sign, abs) = match digits.strip_prefix('-') {
    Some(rest) => ("-", rest),
    None => ("", digits),
  };
  let (mantissa, shift) =
    crate::functions::math_ast::numerical::split_compact_digits(abs)
      .unwrap_or((abs, 0));
  let (int_part, frac_part) =
    mantissa.split_once('.').unwrap_or((mantissa, ""));
  let int_trim = int_part.trim_start_matches('0');
  // The significant digits and the decimal exponent of the first of them.
  let (sig, exponent) = if int_trim.is_empty() {
    let frac_trim = frac_part.trim_start_matches('0');
    let zeros = (frac_part.len() - frac_trim.len()) as i64;
    (frac_trim.to_string(), -(zeros + 1))
  } else {
    (format!("{int_trim}{frac_part}"), int_trim.len() as i64 - 1)
  };
  let exponent = exponent + shift;
  if sig.is_empty() || (-5..=5).contains(&exponent) {
    return pad_bigfloat_to_precision(digits, prec);
  }
  if exponent < -5 {
    let text = crate::syntax::expr_to_input_form(expr)
      .replace('`', "$\\grave{ }$")
      .replace('^', "${}^{\\wedge}$");
    return format!("\\text{{{text}}}");
  }
  let n = (prec.round().max(1.0)) as usize;
  let lead: String = sig.chars().take(n + 2).collect();
  let scaled = format!("{}.{}", &lead[..1], &lead[1..]);
  let mut rounded = crate::round_significant(&scaled, n);
  let mut exponent = exponent;
  // Rounding up may carry into a new leading digit (`9.99` → `10.0`).
  if rounded.starts_with("10") {
    let all: String = rounded.chars().filter(char::is_ascii_digit).collect();
    rounded = format!("1.{}", &all[1..n.max(1)]);
    exponent += 1;
  }
  let exponent = exponent.to_string();
  if exponent.len() == 1 {
    format!("{sign}{rounded}\\times 10^{exponent}")
  } else {
    format!("{sign}{rounded}\\times 10^{{{exponent}}}")
  }
}

/// Whether a term is a numeric multiple of `I` — the imaginary half of a
/// complex number (`I`, `2 I`, `-3.5 I`).
fn is_imaginary_term(expr: &Expr) -> bool {
  match expr {
    Expr::Identifier(name) | Expr::Constant(name) => name == "I",
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => is_imaginary_term(operand),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      (is_imaginary_term(left) && is_tex_number(right))
        || (is_tex_number(left) && is_imaginary_term(right))
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() == 2 => {
      (is_imaginary_term(&args[0]) && is_tex_number(&args[1]))
        || (is_tex_number(&args[0]) && is_imaginary_term(&args[1]))
    }
    _ => false,
  }
}

/// Whether a term is a plain number for the purpose of the complex-atom test.
fn is_tex_number(expr: &Expr) -> bool {
  matches!(
    expr,
    Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_) | Expr::BigFloat(..)
  )
}

/// The TeX of a complex number written as its two halves. wolframscript
/// separates a NON-NEGATIVE machine-real real part from the sign of the
/// imaginary part with a thin space: `2.\, +3.5 i`, but `-2.-3.5 i`.
fn tex_complex_atom(re: &Expr, im: &Expr) -> String {
  let re_tex = expr_to_tex(re);
  let im_tex = expr_to_tex(im);
  let thin_space = matches!(re, Expr::Real(f) if *f >= 0.0);
  let separator = if thin_space { "\\, " } else { "" };
  if let Some(rest) = im_tex.strip_prefix('-') {
    format!("{re_tex}{separator}-{rest}")
  } else {
    format!("{re_tex}{separator}+{im_tex}")
  }
}

/// A TeX subscript operand: braces only when it is more than one character
/// (`\gamma _1` but `\gamma _{10}`).
fn tex_subscript_arg(expr: &Expr) -> String {
  let rendered = expr_to_tex(expr);
  if rendered.chars().count() == 1 {
    rendered
  } else {
    format!("{{{rendered}}}")
  }
}

/// Escape the characters wolframscript protects inside a `\text{…}` run:
/// each is written as its own inline-math group (`a_b` → `a$\_$b`).
fn tex_escape_text(text: &str) -> String {
  let mut out = String::with_capacity(text.len());
  for c in text.chars() {
    match c {
      '_' | '#' | '$' | '%' | '&' | '{' | '}' => {
        out.push_str(&format!("${}{}$", '\\', c));
      }
      '^' => out.push_str("${}^{\\wedge}$"),
      '~' => out.push_str("$\\sim $"),
      '<' | '>' => out.push_str(&format!("${c}$")),
      other => out.push(other),
    }
  }
  out
}

/// An exponent's TeX. wolframscript writes a simple quotient inline up in the
/// superscript (`x^{3/2}`, `e^{-x/2}`) instead of stacking it, as long as
/// neither half is a sum and the denominator is a single token.
fn tex_exponent(exp: &Expr) -> String {
  let rendered = expr_to_tex(exp);
  let (sign, body) = match rendered.strip_prefix('-') {
    Some(rest) => ("-", rest),
    None => ("", rendered.as_str()),
  };
  let Some(rest) = body.strip_prefix("\\frac{") else {
    return rendered;
  };
  let Some((numerator, rest)) = rest.split_once("}{") else {
    return rendered;
  };
  let Some(denominator) = rest.strip_suffix('}') else {
    return rendered;
  };
  let simple = |part: &str| {
    !part.contains('{')
      && !part.contains('}')
      && !part.contains('+')
      && !part.contains('-')
  };
  // A negative quotient only goes inline when its denominator is a number:
  // wolframscript writes `e^{-x/2}` but `x^{-\frac{a}{b}}`.
  let numeric_denominator = denominator.chars().all(|c| c.is_ascii_digit());
  if simple(numerator)
    && simple(denominator)
    && !denominator.contains(' ')
    && (sign.is_empty() || numeric_denominator)
  {
    format!("{sign}{numerator}/{denominator}")
  } else {
    rendered
  }
}

/// The positive counterpart of a NUMERIC negative exponent (`-3/2` → `3/2`),
/// or `None` when the exponent is not a negative number. Used to move the
/// power into a denominator the way wolframscript does.
fn negated_numeric_exponent(exp: &Expr) -> Option<Expr> {
  match exp {
    Expr::BigInteger(n) if n.sign() == num_bigint::Sign::Minus => {
      Some(Expr::BigInteger(-n))
    }
    Expr::FunctionCall { name, args }
      if name == "Rational"
        && args.len() == 2
        && matches!(&args[0], Expr::Integer(n) if *n < 0) =>
    {
      let Expr::Integer(n) = &args[0] else {
        return None;
      };
      Some(call("Rational", vec![Expr::Integer(-n), args[1].clone()]))
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if matches!(left.as_ref(), Expr::Integer(n) if *n < 0)
      && matches!(right.as_ref(), Expr::Integer(_)) =>
    {
      let Expr::Integer(n) = left.as_ref() else {
        return None;
      };
      Some(div2(Expr::Integer(-n), *right.clone()))
    }
    _ => None,
  }
}

/// The left side of a rule arrow, with the space a trailing TeX macro needs
/// before the following control word.
fn tex_arrow_lhs(expr: &Expr) -> String {
  let mut rendered = expr_to_tex(expr);
  if ends_with_tex_macro(&rendered) {
    rendered.push(' ');
  }
  rendered
}

fn tex_identifier(name: &str) -> String {
  let shown = if name.contains('`') {
    crate::evaluator::contexts::display_name(name)
  } else {
    name.to_string()
  };
  let tex = tex_identifier_bare(&shown);
  // wolframscript writes every control word with a trailing space (`\pi `,
  // `\alpha `) so the character after it can never be read as part of the
  // name; the space is only dropped at the very end of the output.
  if ends_with_tex_macro(&tex) {
    format!("{tex} ")
  } else {
    tex
  }
}

fn tex_identifier_bare(name: &str) -> String {
  match name {
    "Pi" => "\\pi".to_string(),
    "E" => "e".to_string(),
    "I" => "i".to_string(),
    "Infinity" => "\\infty".to_string(),
    "True" => "\\text{True}".to_string(),
    "False" => "\\text{False}".to_string(),
    // Single ASCII letter identifiers stay as-is
    s if s.len() == 1 => s.to_string(),
    // Lower-case Greek NAMES carry the macro; the capitalized spellings are
    // ordinary symbols in wolframscript (`Alpha` → `\text{Alpha}`), so only
    // the lower-case ones are listed here.
    "alpha" => "\\alpha".to_string(),
    "beta" => "\\beta".to_string(),
    "gamma" => "\\gamma".to_string(),
    "delta" => "\\delta".to_string(),
    "epsilon" => "\\epsilon".to_string(),
    "zeta" => "\\zeta".to_string(),
    "eta" => "\\eta".to_string(),
    "theta" => "\\theta".to_string(),
    "iota" => "\\iota".to_string(),
    "kappa" => "\\kappa".to_string(),
    "lambda" => "\\lambda".to_string(),
    "mu" => "\\mu".to_string(),
    "nu" => "\\nu".to_string(),
    "xi" => "\\xi".to_string(),
    "omicron" => "o".to_string(),
    "pi" => "\\pi".to_string(),
    "rho" => "\\rho".to_string(),
    "sigma" => "\\sigma".to_string(),
    "tau" => "\\tau".to_string(),
    "upsilon" => "\\upsilon".to_string(),
    "phi" => "\\phi".to_string(),
    "chi" => "\\chi".to_string(),
    "psi" => "\\psi".to_string(),
    "omega" => "\\omega".to_string(),
    // Greek CHARACTERS (\[Alpha] and friends) carry the macro too. The
    // capitals that look like Latin letters render as that letter.
    s if s.chars().count() == 1 => match s.chars().next().unwrap() {
      '\u{03b1}' => "\\alpha".to_string(),
      '\u{03b2}' => "\\beta".to_string(),
      '\u{03b3}' => "\\gamma".to_string(),
      '\u{03b4}' => "\\delta".to_string(),
      '\u{03f5}' => "\\epsilon".to_string(),
      '\u{03b5}' => "\\varepsilon".to_string(),
      '\u{03b6}' => "\\zeta".to_string(),
      '\u{03b7}' => "\\eta".to_string(),
      '\u{03b8}' => "\\theta".to_string(),
      '\u{03d1}' => "\\vartheta".to_string(),
      '\u{03b9}' => "\\iota".to_string(),
      '\u{03ba}' => "\\kappa".to_string(),
      '\u{03f0}' => "\\varkappa".to_string(),
      '\u{03bb}' => "\\lambda".to_string(),
      '\u{03bc}' => "\\mu".to_string(),
      '\u{03bd}' => "\\nu".to_string(),
      '\u{03be}' => "\\xi".to_string(),
      '\u{03bf}' => "o".to_string(),
      '\u{03c0}' => "\\pi".to_string(),
      '\u{03d6}' => "\\varpi".to_string(),
      '\u{03c1}' => "\\rho".to_string(),
      '\u{03f1}' => "\\varrho".to_string(),
      '\u{03c3}' => "\\sigma".to_string(),
      '\u{03c2}' => "\\varsigma".to_string(),
      '\u{03c4}' => "\\tau".to_string(),
      '\u{03c5}' => "\\upsilon".to_string(),
      '\u{03d5}' => "\\phi".to_string(),
      '\u{03c6}' => "\\varphi".to_string(),
      '\u{03c7}' => "\\chi".to_string(),
      '\u{03c8}' => "\\psi".to_string(),
      '\u{03c9}' => "\\omega".to_string(),
      '\u{0393}' => "\\Gamma".to_string(),
      '\u{0394}' => "\\Delta".to_string(),
      '\u{0398}' => "\\Theta".to_string(),
      '\u{039b}' => "\\Lambda".to_string(),
      '\u{039e}' => "\\Xi".to_string(),
      '\u{03a0}' => "\\Pi".to_string(),
      '\u{03a3}' => "\\Sigma".to_string(),
      '\u{03a5}' => "\\Upsilon".to_string(),
      '\u{03a6}' => "\\Phi".to_string(),
      '\u{03a8}' => "\\Psi".to_string(),
      '\u{03a9}' => "\\Omega".to_string(),
      // The capitals spelled with a Latin lookalike.
      '\u{0391}' => "A".to_string(),
      '\u{0392}' => "B".to_string(),
      '\u{0395}' => "E".to_string(),
      '\u{0396}' => "Z".to_string(),
      '\u{0397}' => "H".to_string(),
      '\u{0399}' => "I".to_string(),
      '\u{039a}' => "K".to_string(),
      '\u{039c}' => "M".to_string(),
      '\u{039d}' => "N".to_string(),
      '\u{039f}' => "O".to_string(),
      '\u{03a1}' => "P".to_string(),
      '\u{03a4}' => "T".to_string(),
      '\u{03a7}' => "X".to_string(),
      other => format!("\\text{{{other}}}"),
    },
    // Multi-letter identifiers get \text{}
    s => format!("\\text{{{s}}}"),
  }
}

/// Handle binary multiplication in TeX (space-separated).
/// Delegates to `tex_times_nary` for fraction handling.
/// Check if an expression is Power[base, negative_integer]
/// and return (base, positive_exponent) if so.
fn as_neg_int_power(expr: &Expr) -> Option<(&Expr, i128)> {
  match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      if let Expr::Integer(n) = &args[1]
        && *n < 0
      {
        return Some((&args[0], -n));
      }
      None
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => {
      if let Expr::Integer(n) = right.as_ref()
        && *n < 0
      {
        return Some((left.as_ref(), -n));
      }
      // Also handle UnaryOp Minus wrapping an integer
      if let Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } = right.as_ref()
        && let Expr::Integer(n) = operand.as_ref()
        && *n > 0
      {
        return Some((left.as_ref(), *n));
      }
      None
    }
    _ => None,
  }
}

/// Render a denominator factor: base^exp with exp omitted if 1.
/// Uses plain parens `(...)` for compound bases (matching wolframscript),
/// and only wraps in parens when exponent > 1.
fn tex_denom_factor(base: &Expr, pos_exp: i128) -> String {
  if pos_exp == 1 {
    // No parens needed in denominator when exponent is 1
    expr_to_tex(base)
  } else if matches!(base, Expr::FunctionCall { name, args }
    if args.len() == 1 && !matches!(name.as_str(), "Plus" | "Times"))
  {
    // A function power keeps its usual shape: `\log ^2(x)`, `f(x)^2`.
    tex_power(base, &Expr::Integer(pos_exp))
  } else {
    let exp_str = pos_exp.to_string();
    if exp_str.len() == 1 {
      format!("{}^{}", tex_parens_plain(base), exp_str)
    } else {
      format!("{}^{{{}}}", tex_parens_plain(base), exp_str)
    }
  }
}

/// Wrap compound expressions in plain parens `(...)` for use in
/// denominators (matching wolframscript style, not `\left(\right)`).
fn tex_parens_plain(expr: &Expr) -> String {
  let needs_parens = match expr {
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => true,
    Expr::FunctionCall { name, args } if args.len() >= 2 => {
      matches!(name.as_str(), "Plus" | "Times")
    }
    _ => false,
  };
  if needs_parens {
    tex_paren(&expr_to_tex(expr))
  } else {
    expr_to_tex(expr)
  }
}

/// The cofunction that writes the reciprocal of a trigonometric function:
/// `1/Sin[u]` is `Csc[u]`, `1/Sec[u]` is `Cos[u]`.
fn tex_reciprocal_trig(base: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = base else {
    return None;
  };
  if args.len() != 1 {
    return None;
  }
  let cofunction = match name.as_str() {
    "Sin" => "Csc",
    "Csc" => "Sin",
    "Cos" => "Sec",
    "Sec" => "Cos",
    "Tan" => "Cot",
    "Cot" => "Tan",
    "Sinh" => "Csch",
    "Csch" => "Sinh",
    "Cosh" => "Sech",
    "Sech" => "Cosh",
    "Tanh" => "Coth",
    "Coth" => "Tanh",
    _ => return None,
  };
  Some(call1(cofunction, args[0].clone()))
}

/// The quotient function a numerator and a reciprocal (already turned into
/// its cofunction) collapse into: `Cos[u] Csc[u]` is `Cot[u]`, `Sin[u]
/// Sec[u]` is `Tan[u]`, and likewise for the hyperbolic pair.
fn tex_trig_quotient(numer: &Expr, reciprocal: &Expr) -> Option<Expr> {
  let (
    Expr::FunctionCall { name: n, args: na },
    Expr::FunctionCall { name: r, args: ra },
  ) = (numer, reciprocal)
  else {
    return None;
  };
  if na.len() != 1
    || ra.len() != 1
    || !crate::evaluator::pattern_matching::expr_equal(&na[0], &ra[0])
  {
    return None;
  }
  let quotient = match (n.as_str(), r.as_str()) {
    ("Cos", "Csc") => "Cot",
    ("Sin", "Sec") => "Tan",
    ("Cosh", "Csch") => "Coth",
    ("Sinh", "Sech") => "Tanh",
    _ => return None,
  };
  Some(call1(quotient, na[0].clone()))
}

/// `Power[base, -p/q]` split into the base and the positive exponent.
fn negative_power_parts(expr: &Expr) -> Option<(&Expr, Expr)> {
  let (base, exp) = match expr {
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (&args[0], &args[1])
    }
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref(), right.as_ref()),
    _ => return None,
  };
  match tex_rational_parts(exp) {
    Some((p, q)) if p < 0 && q > 1 => Some((
      base,
      call("Rational", vec![Expr::Integer(-p), Expr::Integer(q)]),
    )),
    _ => None,
  }
}

/// The integer numerator and denominator of a rational literal, whether it
/// is stored as `Rational[p, q]` or as the parsed quotient `p/q`.
fn tex_rational_parts(expr: &Expr) -> Option<(i128, i128)> {
  match expr {
    Expr::FunctionCall { name, args }
      if name == "Rational" && args.len() == 2 =>
    {
      match (&args[0], &args[1]) {
        (Expr::Integer(p), Expr::Integer(q)) => Some((*p, *q)),
        _ => None,
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => match (left.as_ref(), right.as_ref()) {
      (Expr::Integer(p), Expr::Integer(q)) => Some((*p, *q)),
      _ => None,
    },
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => tex_rational_parts(operand).map(|(p, q)| (-p, q)),
    _ => None,
  }
}

/// The box weight of a power: a radical for a root, a fraction for a
/// negative exponent, a script otherwise (see `tex_box_weight`).
fn tex_power_weight(base: &Expr, exp: &Expr) -> usize {
  let base = tex_box_weight(base);
  match (exp, tex_rational_parts(exp)) {
    (Expr::Integer(n), _) if *n < 0 => 2 + base,
    (_, Some((p, _))) => {
      if p < 0 {
        2 + base
      } else {
        1 + base
      }
    }
    (exp, None) => 1 + base + tex_box_weight(exp),
  }
}

/// A rough count of the boxes wolframscript's TraditionalForm would build
/// for an expression: one for each row, script, radical or bracket, two for
/// a fraction, none for an atom. It decides whether a rational coefficient
/// folds into a fraction with its factor (`\frac{f(x^2)}{2}`, weight 2) or
/// stays beside it (`\frac{1}{2} \log \left(1+x^2\right)`, weight 3).
fn tex_box_weight(expr: &Expr) -> usize {
  let sum_of = |items: &[Expr]| items.iter().map(tex_box_weight).sum::<usize>();
  match expr {
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..)
    | Expr::Identifier(_)
    | Expr::Constant(_)
    | Expr::String(_) => 0,
    Expr::List(items) => 1 + sum_of(items),
    Expr::UnaryOp { operand, .. } => 1 + tex_box_weight(operand),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => 2 + tex_box_weight(left) + tex_box_weight(right),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => tex_power_weight(left, right),
    Expr::BinaryOp { left, right, .. } => {
      1 + tex_box_weight(left) + tex_box_weight(right)
    }
    // `f(x)'` is a script on the row of the call; `f'(x)` a script on `f`
    // in a row.
    Expr::CurriedCall { func, args } if matches!(func.as_ref(), Expr::FunctionCall { name, .. } if name == "Derivative") => {
      1 + sum_of(args)
    }
    Expr::CurriedCall { func, args }
      if matches!(func.as_ref(), Expr::CurriedCall { func: inner, .. }
        if matches!(inner.as_ref(), Expr::FunctionCall { name, .. } if name == "Derivative")) =>
    {
      2 + sum_of(args)
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Rational" => 2,
      "Complex" => 1,
      "Power" if args.len() == 2 => tex_power_weight(&args[0], &args[1]),
      // `x'` is a script on `x`; `f'(x)` a script on `f` in a row.
      "Derivative" if args.len() == 2 => 1 + tex_box_weight(&args[1]),
      "Derivative" if args.len() > 2 => 2 + sum_of(&args[2..]),
      "Plus" | "Times" | "Star" | "Sqrt" | "Abs" => 1 + sum_of(args),
      // A style wrapper adds no box structure of its own: `Style[a, Red]`
      // weighs what `a` does, so `Style[a, Red]/2` stacks like `a/2`.
      "Style" if !args.is_empty() => tex_box_weight(&args[0]),
      // A `Row[{…}]` is one row of its items, like a product's.
      "Row" if matches!(args.first(), Some(Expr::List(_))) => {
        let Some(Expr::List(items)) = args.first() else {
          unreachable!()
        };
        1 + sum_of(items)
      }
      // An inverse function is written with a script on its name
      // (`\tan ^{-1}`), one box more than a plain call.
      "ArcSin" | "ArcCos" | "ArcTan" | "ArcCot" | "ArcSec" | "ArcCsc"
      | "ArcSinh" | "ArcCosh" | "ArcTanh" | "ArcCoth" | "ArcSech"
      | "ArcCsch" => 2 + sum_of(args),
      // A call with several arguments is a row of rows, with separators.
      _ if args.len() >= 2 => 3 + sum_of(args),
      _ => 1 + sum_of(args),
    },
    Expr::CurriedCall { func, args } => 1 + tex_box_weight(func) + sum_of(args),
    _ => 1,
  }
}

/// The box weight (see `tex_box_weight`) of the factors a rational
/// coefficient multiplies. Several factors form one more row, and a sum
/// among them is bracketed. TraditionalForm (and so TeXForm) folds the
/// coefficient into one fraction with factors of weight at most 2 (one
/// less behind a minus): `\frac{\log (x)}{2}` but `\frac{1}{2} \log (2-2 u)`
/// and `-\frac{1}{2} \sin (2 x)`. The imaginary unit of a complex
/// coefficient (`Complex[0, -1/2] Sqrt[3]`) is part of the coefficient, not
/// a factor of its own: `-\frac{i \sqrt{3}}{2}` like `-\frac{\sqrt{3}}{2}`.
pub(crate) fn rational_coefficient_factors_weight(rest: &[Expr]) -> usize {
  let is_imaginary_unit = |f: &Expr| {
    matches!(f, Expr::Identifier(s) | Expr::Constant(s) if s == "I")
      || matches!(f, Expr::FunctionCall { name, args }
        if name == "Complex"
          && matches!(args.as_slice(), [Expr::Integer(0), Expr::Integer(1)]))
  };
  if rest.iter().any(is_imaginary_unit) {
    let real: Vec<Expr> = rest
      .iter()
      .filter(|f| !is_imaginary_unit(f))
      .cloned()
      .collect();
    return rational_coefficient_factors_weight(&real);
  }
  match rest {
    [] => 0,
    [only] => tex_box_weight(only),
    many => {
      1 + many
        .iter()
        .map(|f| tex_box_weight(f) + usize::from(is_tex_sum(f)))
        .sum::<usize>()
    }
  }
}

/// Handle n-ary Times in TeX, splitting into \frac when negative-integer
/// Power factors are present (matching Wolfram TeXForm).
fn tex_times_nary(args: &[Expr]) -> String {
  // Only an evaluated, flat `Times[-1, sum, …]` distributes its sign over
  // the sum (see below); a product written with operators never does.
  let flat_minus_one = args.len() >= 3
    && args.iter().any(|a| matches!(a, Expr::Integer(-1)))
    && args.iter().any(is_tex_sum);
  tex_times_nary_with(args, flat_minus_one)
}

fn tex_times_nary_with(args: &[Expr], distribute_sign: bool) -> String {
  let sum_term = TEX_SUM_TERM.with(|f| f.replace(false));
  let tex_needs_product_parens = |arg: &Expr| -> bool {
    is_tex_sum(arg)
      || matches!(arg, Expr::FunctionCall { name, args }
        if name == "Star" && args.len() >= 2)
  };

  // Every negative numeric factor contributes its sign to the front of the
  // product and stays behind as its magnitude; a `-1` (also what a unary
  // minus contributes) vanishes: `a (-b) c` is `-a b c`, `-2 x/3` is
  // `-\frac{2 x}{3}`. A `1` left over from `1/2 Sin[x]` is dropped too.
  // Nested products and quotients among the arguments are spliced in as
  // factors (`Times[-1, Times[-1, c]]` is `c`).
  let mut flat: Vec<Expr> = Vec::with_capacity(args.len());
  for arg in args {
    product_factors(arg, false, &mut flat);
  }
  let args: &[Expr] = &flat;
  let mut negate = false;
  let mut from_minus_one = false;
  let mut owned: Vec<Expr> = Vec::with_capacity(args.len());
  for arg in args {
    match arg {
      Expr::Integer(-1) => {
        negate = !negate;
        from_minus_one = true;
      }
      Expr::Integer(n) if *n < 0 => {
        negate = !negate;
        from_minus_one = false;
        owned.push(Expr::Integer(-n));
      }
      Expr::Real(f) if *f < 0.0 => {
        negate = !negate;
        from_minus_one = false;
        owned.push(Expr::Real(-f));
      }
      _ => owned.push(arg.clone()),
    }
  }
  // A written `p/q …` (`-4/3 Star[…]`, `1/2 Sin[x]`, `x/2`) carries its
  // numerator and denominator as separate factors; gather them into the
  // rational coefficient an evaluated product would hold, so both render
  // alike.
  if let Some(q_pos) = owned.iter().position(|f| {
    matches!(f, Expr::FunctionCall { name, args }
      if name == "Power" && args.len() == 2
        && matches!(&args[0], Expr::Integer(q) if *q > 1)
        && matches!(&args[1], Expr::Integer(-1)))
  }) {
    let removed = owned.remove(q_pos);
    let Expr::FunctionCall { args: pw, .. } = &removed else {
      unreachable!()
    };
    let Expr::Integer(q) = pw[0] else {
      unreachable!()
    };
    let p = match owned.first() {
      Some(Expr::Integer(p)) => {
        let p = *p;
        owned.remove(0);
        p
      }
      _ => 1,
    };
    owned.insert(
      0,
      call("Rational", vec![Expr::Integer(p), Expr::Integer(q)]),
    );
  }
  if owned.len() > 1 {
    owned.retain(|f| !matches!(f, Expr::Integer(1)));
  }
  if owned.is_empty() {
    owned.push(Expr::Integer(1));
  }
  // An evaluated product's `-1` factor is distributed over its sum factor,
  // as wolframscript shows `Times[-1, Plus[a, b], c]`: `c (-a-b)`. Only a
  // bare `-1` in a flat product with further factors does this; `-2 (a +
  // b)` keeps its coefficient, and a held `-(b + c) d` or `-(b + c)` stays
  // as written.
  if negate
    && from_minus_one
    && distribute_sign
    && let Some(pos) = owned.iter().position(is_tex_sum)
  {
    let sum = owned[pos].clone();
    owned[pos] = call1(NEGATED_SUM, sum);
    negate = false;
  }
  let factors: &[Expr] = &owned;

  // A leading rational coefficient p/q (q > 1) is folded into the fraction —
  // wolframscript renders `Sqrt[x]/2` as `\frac{\sqrt{x}}{2}`, not
  // `\frac{1}{2}\sqrt{x}`, and `2 x/(3 y)` as `\frac{2 x}{3 y}` — unless the
  // rest of the product is "large": several factors, or one factor whose
  // typeset boxes are too many for wolframscript's taste (see
  // `tex_box_weight`). Then the coefficient stays a separate `\frac{p}{q}`:
  // `(1/2)(a+b)c` → `\frac{1}{2} c (a+b)`, `(3x^2-1)/2` →
  // `\frac{1}{2} \left(3 x^2-1\right)`. Other denominator factors always
  // fold everything into one fraction (`\frac{a+b}{3 c}`).
  let mut rat_num: Option<i128> = None; // |p|, folded into the numerator
  let mut rat_den: Option<i128> = None; // q, folded into the denominator
  let mut leading_rational: Option<&Expr> = None;
  let factors: &[Expr] = if let Some(
    first @ Expr::FunctionCall { name, args: ra },
  ) = factors.first()
    && name == "Rational"
    && ra.len() == 2
    && let (Expr::Integer(p), Expr::Integer(q)) = (&ra[0], &ra[1])
    && q.abs() > 1
  {
    let rest = &factors[1..];
    let other_denominators = rest.iter().any(|f| {
      as_neg_int_power(f).is_some() || negative_power_parts(f).is_some()
    });
    let weight = rational_coefficient_factors_weight(rest);
    let fold =
      other_denominators || weight + usize::from(negate != (*p < 0)) <= 2;
    if fold {
      if *p < 0 {
        negate = !negate;
      }
      rat_num = Some(p.abs());
      rat_den = Some(q.abs());
      rest
    } else {
      // Keep the coefficient as a standalone \frac{p}{q} factor.
      leading_rational = Some(first);
      rest
    }
  } else {
    factors
  };

  // Partition remaining factors into numerator factors and denominator factors
  let mut numer_args: Vec<&Expr> = Vec::new();
  let mut denom: Vec<(String, bool)> = Vec::new(); // (tex, is a bare sum)
  if let Some(d) = rat_den {
    denom.push((d.to_string(), false));
  }
  // A reciprocal trigonometric function is written as its cofunction in
  // the numerator, in place: `1/Sin[x]` is `\csc (x)`, `Sec[x]/Sin[x]` is
  // `\csc (x) \sec (x)`.
  let mut numer_owned: Vec<Expr> = Vec::new();
  for arg in factors {
    if let Some((base, pos_exp)) = as_neg_int_power(arg) {
      if let Some(cofunction) = tex_reciprocal_trig(base) {
        numer_owned.push(if pos_exp == 1 {
          cofunction
        } else {
          pow(cofunction, Expr::Integer(pos_exp))
        });
        continue;
      }
      denom.push((
        tex_denom_factor(base, pos_exp),
        pos_exp == 1 && is_tex_sum(base),
      ));
    } else if let Some((base, positive)) = negative_power_parts(arg) {
      // `x^(-1/2)` is a denominator `\sqrt{x}`.
      denom.push((tex_power(base, &positive), false));
    } else {
      numer_owned.push(arg.clone());
    }
  }
  // `Cos[x]/Sin[x]` is `\cot (x)`: a cofunction next to the function it
  // complements collapses into the quotient function.
  let mut i = 0;
  while i < numer_owned.len() {
    let partner = (0..numer_owned.len()).filter(|&j| j != i).find_map(|j| {
      tex_trig_quotient(&numer_owned[j], &numer_owned[i]).map(|q| (j, q))
    });
    if let Some((j, quotient)) = partner {
      let keep = i.min(j);
      numer_owned.remove(i.max(j));
      numer_owned[keep] = quotient;
      i = 0;
    } else {
      i += 1;
    }
  }
  numer_args.extend(numer_owned.iter());
  // A sum among several denominator factors needs its parentheses back:
  // `\frac{1}{3 (1+x)}`, while alone it is `\frac{1}{1+x}`.
  let denom: Vec<String> = if denom.len() > 1 {
    denom
      .into_iter()
      .map(|(tex, is_sum)| if is_sum { tex_paren(&tex) } else { tex })
      .collect()
  } else {
    denom.into_iter().map(|(tex, _)| tex).collect()
  };
  // wolframscript moves the symbols and powers of an evaluated product in
  // front of a parenthesized sum that has no constant term: `(a+b) c` is
  // `c (a+b)` and `x (a+b) c` is `c x (a+b)`, while the polynomial `(x+1) y`
  // keeps its order. A held product keeps its written order.
  let constant_free_sum = |e: &Expr| {
    // `(a+b)^2` counts like `a+b`.
    let e = match e {
      Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2 =>
      {
        &args[0]
      }
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        ..
      } => left.as_ref(),
      other => other,
    };
    if !is_tex_sum(e) {
      return false;
    }
    let mut terms = Vec::new();
    sum_terms(e, &mut terms);
    !terms.iter().any(|t| {
      matches!(t, Expr::Integer(_) | Expr::Real(_))
        || tex_rational_parts(t).is_some()
    })
  };
  if !tex_held()
    && let Some(first_sum) =
      numer_args.iter().position(|a| constant_free_sum(a))
  {
    let (before, after) = numer_args.split_at(first_sum);
    let is_atom = |e: &&Expr| {
      matches!(
        e,
        Expr::Integer(_)
          | Expr::Real(_)
          | Expr::Identifier(_)
          | Expr::Constant(_)
      ) || matches!(e, Expr::FunctionCall { name, args }
        if name == "Power" && args.len() == 2
          && matches!(&args[0], Expr::Identifier(_) | Expr::Constant(_)))
        || matches!(e, Expr::BinaryOp { op: BinaryOperator::Power, left, .. }
          if matches!(left.as_ref(), Expr::Identifier(_) | Expr::Constant(_)))
    };
    let moved: Vec<&Expr> = after.iter().copied().filter(is_atom).collect();
    if !moved.is_empty() {
      let mut reordered: Vec<&Expr> = before.to_vec();
      reordered.extend(moved);
      reordered.extend(after.iter().copied().filter(|e| !is_atom(e)));
      numer_args = reordered;
    }
  }

  // A `Plus`/`Minus` factor in a multi-factor product needs parentheses, e.g.
  // `a (b+c)`. A lone numerator factor (the whole numerator of a fraction, or
  // a single product term) is already grouped by its brace, so it must not.
  // A folded integer coefficient (rat_num > 1) or a standalone \frac coefficient
  // counts as another factor for this decision.
  let extra_lead =
    matches!(rat_num, Some(n) if n > 1) || leading_rational.is_some();
  let multi = numer_args.len() > 1 || (extra_lead && !numer_args.is_empty());
  let mut numer: Vec<String> = Vec::new();
  if let Some(r) = leading_rational {
    numer.push(expr_to_tex(r));
  } else if let Some(n) = rat_num
    && n > 1
  {
    numer.push(n.to_string());
  }
  numer.extend(numer_args.iter().map(|arg| {
    let tex = expr_to_tex(arg);
    // A negated lone factor is bracketed when it is a `Star` (`-(a*b)`;
    // except as a term of a sum) or, in a held expression, a sum with no
    // fraction to sit in: `-(b+c)`, but `-\frac{b+c}{d}`.
    let negated_alone = !multi
      && negate
      && (matches!(arg, Expr::FunctionCall { name, args }
          if name == "Star" && args.len() >= 2 && !sum_term)
        || (denom.is_empty() && is_tex_sum(arg)));
    if (multi || negated_alone) && tex_needs_product_parens(arg) {
      tex_paren(&tex)
    } else {
      tex
    }
  }));

  let sign = if negate { "-" } else { "" };

  if denom.is_empty() {
    // No denominator factors — simple product
    let body = numer.join(" ");
    format!("{sign}{body}")
  } else {
    let numer_tex = if numer.is_empty() {
      "1".to_string()
    } else {
      numer.join(" ")
    };
    let denom_tex = denom.join(" ");
    format!("{sign}\\frac{{{numer_tex}}}{{{denom_tex}}}")
  }
}

/// Handle power expressions in TeX
fn tex_power(base: &Expr, exp: &Expr) -> String {
  // Special case: Power[x, 1/2] → \sqrt{x}
  if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left,
    right,
  } = exp
    && matches!(left.as_ref(), Expr::Integer(1))
    && matches!(right.as_ref(), Expr::Integer(2))
  {
    return format!("\\sqrt{{{}}}", expr_to_tex(base));
  }
  // Power[x, Rational[1, 2]] → \sqrt{x}
  if let Expr::FunctionCall { name, args } = exp
    && name == "Rational"
    && args.len() == 2
  {
    if matches!(&args[0], Expr::Integer(1))
      && matches!(&args[1], Expr::Integer(2))
    {
      return format!("\\sqrt{{{}}}", expr_to_tex(base));
    }
    if matches!(&args[0], Expr::Integer(1)) {
      return format!(
        "\\sqrt[{}]{{{}}}",
        expr_to_tex(&args[1]),
        expr_to_tex(base)
      );
    }
  }

  // Negative integer exponent: Power[x, -n] → \frac{1}{x^n} — except for a
  // trigonometric function, whose reciprocal is its cofunction:
  // `1/Sin[x]` is `\csc (x)`, `1/Sin[x]^2` is `\csc ^2(x)`.
  if let Expr::Integer(n) = exp
    && *n < 0
  {
    if let Some(cofunction) = tex_reciprocal_trig(base) {
      return if *n == -1 {
        expr_to_tex(&cofunction)
      } else {
        tex_power(&cofunction, &Expr::Integer(-n))
      };
    }
    return format!("\\frac{{1}}{{{}}}", tex_denom_factor(base, -n));
  }
  // A negative rational exponent moves into the denominator as well:
  // `x^(-3/2)` → `\frac{1}{x^{3/2}}`, `x^(-1/2)` → `\frac{1}{\sqrt{x}}`.
  if let Some(positive) = negated_numeric_exponent(exp) {
    return format!("\\frac{{1}}{{{}}}", tex_power(base, &positive));
  }

  // Powers of trig/hyperbolic/log functions move the exponent onto the
  // function name: Sin[x]^2 -> \sin ^2(x), Sech[x]^2 -> \text{sech}^2(x).
  // (Inverse trig like ArcSin is excluded — it keeps the trailing ^2.)
  if let Expr::FunctionCall { name, args } = base
    && args.len() == 1
  {
    let exp_tex = expr_to_tex(exp);
    let exp_grp = if exp_tex.chars().count() == 1 {
      exp_tex
    } else {
      format!("{{{exp_tex}}}")
    };
    let arg = expr_to_tex(&args[0]);
    if matches!(
      name.as_str(),
      "Sin"
        | "Cos"
        | "Tan"
        | "Cot"
        | "Sec"
        | "Csc"
        | "Sinh"
        | "Cosh"
        | "Tanh"
        | "Coth"
        | "Log"
    ) {
      return format!("\\{} ^{}({})", name.to_lowercase(), exp_grp, arg);
    }
    if matches!(name.as_str(), "Sech" | "Csch") {
      return format!("\\text{{{}}}^{}({})", name.to_lowercase(), exp_grp, arg);
    }
  }

  let mut base_tex = tex_base_with_parens(base);
  let exp_tex = tex_exponent(exp);
  // A base that ends in a TeX macro needs a space before the caret, or the
  // caret would be read as part of the macro name: `\pi ^2`.
  if ends_with_tex_macro(&base_tex) {
    base_tex.push(' ');
  }

  // Single-character exponents don't need braces in Wolfram TeXForm
  if exp_tex.chars().count() == 1 {
    format!("{base_tex}^{exp_tex}")
  } else {
    format!("{base_tex}^{{{exp_tex}}}")
  }
}

/// Whether rendered TeX ends with a control word (`\pi`, `\infty`, …), which
/// must be separated from a following `^` or `_`.
fn ends_with_tex_macro(tex: &str) -> bool {
  let trailing_letters: String = tex
    .chars()
    .rev()
    .take_while(char::is_ascii_alphabetic)
    .collect();
  if trailing_letters.is_empty() {
    return false;
  }
  tex[..tex.len() - trailing_letters.len()].ends_with('\\')
}

/// Wrap base in parens if needed for power
fn tex_base_with_parens(base: &Expr) -> String {
  let needs_parens = match base {
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => true,
    Expr::FunctionCall { name, args } if args.len() >= 2 => {
      matches!(name.as_str(), "Plus" | "Times")
    }
    _ => false,
  };
  if needs_parens {
    tex_paren(&expr_to_tex(base))
  } else {
    expr_to_tex(base)
  }
}

/// Render a matrix (list of equal-length row lists) as a LaTeX `array`
/// environment. Returns `None` when the argument is not a list of row lists.
/// The LaTeX array body of a table-like argument, or `None` when the argument
/// is not a list at all.
///
/// A proper matrix keeps its rows. Otherwise `pad_ragged` decides: TableForm
/// and Grid pad short rows with `\text{}` up to the widest row, while
/// MatrixForm lays the elements out in a single column (so a ragged
/// `{{1, 2}, {3}}` becomes one column of `\{1,2\}` and `\{3\}`).
fn tex_array_body(expr: &Expr, pad_ragged: bool) -> Option<String> {
  let Expr::List(items) = expr else {
    return None;
  };
  let rows: Vec<Vec<String>> = if let Some(matrix) = tex_matrix_rows(items) {
    matrix
      .iter()
      .map(|row| row.iter().map(expr_to_tex).collect())
      .collect()
  } else {
    let all_rows: Option<Vec<Vec<Expr>>> = items
      .iter()
      .map(|i| match i {
        Expr::List(row) => Some(row.to_vec()),
        _ => None,
      })
      .collect();
    let widest = all_rows
      .as_ref()
      .and_then(|rows| rows.iter().map(Vec::len).max())
      .unwrap_or(0);
    match all_rows {
      Some(rows) if pad_ragged && widest > 0 => rows
        .iter()
        .map(|row| {
          let mut cells: Vec<String> = row.iter().map(expr_to_tex).collect();
          cells.resize(widest, "\\text{}".to_string());
          cells
        })
        .collect(),
      // A single column: one cell per element.
      _ => items.iter().map(|i| vec![expr_to_tex(i)]).collect(),
    }
  };
  let ncols = rows.first().map_or(1, Vec::len);
  let lines: Vec<String> = rows
    .iter()
    .map(|r| format!(" {} \\\\", r.join(" & ")))
    .collect();
  let col_spec: String =
    std::iter::repeat_n("c", ncols).collect::<Vec<_>>().join("");
  Some(format!(
    "\\begin{{array}}{{{}}}\n{}\n\\end{{array}}",
    col_spec,
    lines.join("\n")
  ))
}

/// Render a derivative `Derivative[orders…][f]` (optionally applied to
/// `applied` arguments) in TeX. Single orders 1 and 2 use prime marks, higher
/// or multiple orders use the `f^{(n)}` / `f^{(n1,n2)}` superscript notation.
fn tex_derivative(
  orders: &[Expr],
  f: &Expr,
  applied: Option<&[Expr]>,
) -> String {
  let suffix = if orders.len() == 1 {
    match &orders[0] {
      Expr::Integer(1) => "'".to_string(),
      Expr::Integer(2) => "''".to_string(),
      other => format!("^{{({})}}", expr_to_tex(other)),
    }
  } else {
    let os: Vec<String> = orders.iter().map(expr_to_tex).collect();
    format!("^{{({})}}", os.join(","))
  };
  let mut s = format!("{}{}", expr_to_tex(f), suffix);
  if let Some(a) = applied {
    let args_tex: Vec<String> = a.iter().map(expr_to_tex).collect();
    s.push_str(&format!("({})", args_tex.join(",")));
  }
  s
}

/// Classify a logical operator for TeX parenthesization, returning
/// `(kind, precedence)` for And/Or/Xor/Implies/Not (higher binds tighter).
fn tex_logic_op(expr: &Expr) -> Option<(&'static str, u8)> {
  match expr {
    Expr::FunctionCall { name, args } => match name.as_str() {
      "And" if args.len() >= 2 => Some(("And", 20)),
      "Or" if args.len() >= 2 => Some(("Or", 20)),
      "Xor" if args.len() >= 2 => Some(("Xor", 20)),
      "Implies" if args.len() == 2 => Some(("Implies", 10)),
      "Not" if args.len() == 1 => Some(("Not", 40)),
      _ => None,
    },
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      ..
    } => Some(("Not", 40)),
    Expr::BinaryOp {
      op: BinaryOperator::And,
      ..
    } => Some(("And", 20)),
    Expr::BinaryOp {
      op: BinaryOperator::Or,
      ..
    } => Some(("Or", 20)),
    _ => None,
  }
}

/// Render a logical operand, parenthesizing it per Wolfram's TeXForm rules:
/// a child of strictly lower precedence is wrapped, as is an equal-precedence
/// child of a different kind (mixing And/Or/Xor) or any Implies under Implies.
fn tex_logic_operand(
  child: &Expr,
  parent_kind: &str,
  parent_prec: u8,
) -> String {
  let inner = expr_to_tex(child);
  if let Some((ck, cp)) = tex_logic_op(child) {
    let paren = cp < parent_prec
      || (cp == parent_prec && (ck != parent_kind || parent_kind == "Implies"));
    if paren {
      return format!("({inner})");
    }
  }
  inner
}

/// Render an operand atomically, wrapping compound expressions (sums,
/// products, …) in parentheses. Atoms and genuine function calls render
/// bare; arithmetic-operator heads (Plus/Times/…) are parenthesized.
fn tex_atom_or_paren(expr: &Expr) -> String {
  let inner = expr_to_tex(expr);
  let atomic = match expr {
    Expr::Integer(_)
    | Expr::Real(_)
    | Expr::Identifier(_)
    | Expr::Constant(_)
    | Expr::String(_) => true,
    Expr::FunctionCall { name, .. } => !matches!(
      name.as_str(),
      "Plus" | "Times" | "Subtract" | "Divide" | "Power"
    ),
    _ => false,
  };
  if atomic { inner } else { tex_paren(&inner) }
}

/// Render an operand for a postfix operator (factorial), parenthesizing
/// additive/multiplicative compounds but NOT powers (which bind tighter than
/// the operator): (n+1)! and (2 x)! but x^2!.
fn tex_postfix_arg(expr: &Expr) -> String {
  let inner = expr_to_tex(expr);
  let needs = match expr {
    Expr::BinaryOp {
      op:
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide,
      ..
    } => true,
    Expr::FunctionCall { name, .. } => {
      matches!(name.as_str(), "Plus" | "Times" | "Subtract" | "Divide")
    }
    _ => false,
  };
  if needs { tex_paren(&inner) } else { inner }
}

/// Render a subscript index, wrapping it in braces only when multi-character.
fn tex_sub(expr: &Expr) -> String {
  let s = expr_to_tex(expr);
  if s.chars().count() == 1 {
    s
  } else {
    format!("{{{s}}}")
  }
}

/// Map a domain symbol to its blackboard-bold TeX set, for Element[_, dom].
fn tex_set_domain(expr: &Expr) -> Option<&'static str> {
  if let Expr::Identifier(d) = expr {
    return match d.as_str() {
      "Reals" => Some("\\mathbb{R}"),
      "Integers" => Some("\\mathbb{Z}"),
      "Complexes" => Some("\\mathbb{C}"),
      "Rationals" => Some("\\mathbb{Q}"),
      "Primes" => Some("\\mathbb{P}"),
      _ => None,
    };
  }
  None
}

/// Handle function calls in TeX
fn tex_function_call(name: &str, args: &[Expr]) -> String {
  match name {
    // Logical operators (infix) with precedence-aware parenthesization.
    "And" if args.len() >= 2 => args
      .iter()
      .map(|a| tex_logic_operand(a, "And", 20))
      .collect::<Vec<_>>()
      .join("\\land "),
    "Or" if args.len() >= 2 => args
      .iter()
      .map(|a| tex_logic_operand(a, "Or", 20))
      .collect::<Vec<_>>()
      .join("\\lor "),
    "Xor" if args.len() >= 2 => args
      .iter()
      .map(|a| tex_logic_operand(a, "Xor", 20))
      .collect::<Vec<_>>()
      .join("\\veebar "),
    "Implies" if args.len() == 2 => format!(
      "{}\\Rightarrow {}",
      tex_logic_operand(&args[0], "Implies", 10),
      tex_logic_operand(&args[1], "Implies", 10)
    ),
    // Set membership: Element[x, Reals] -> x\in \mathbb{R}.
    "Element" if args.len() == 2 && tex_set_domain(&args[1]).is_some() => {
      let dom = tex_set_domain(&args[1]).unwrap();
      let lhs = if matches!(
        &args[0],
        Expr::BinaryOp {
          op: BinaryOperator::Alternatives,
          ..
        }
      ) {
        tex_paren_list(&args[0..=0]).clone()
      } else {
        expr_to_tex(&args[0])
      };
      format!("{lhs}\\in {dom}")
    }
    // Max/Min/GCD use LaTeX operator names; LCM is plain text.
    "Max" if !args.is_empty() => format!("\\max {}", tex_paren_list(args)),
    "Min" if !args.is_empty() => format!("\\min {}", tex_paren_list(args)),
    "GCD" if !args.is_empty() => format!("\\gcd {}", tex_paren_list(args)),
    "LCM" if !args.is_empty() => {
      format!("\\text{{lcm}}{}", tex_paren_list(args))
    }
    // Mod[a, b] -> (a \bmod b), parenthesizing compound operands.
    "Mod" if args.len() == 2 => format!(
      "({} \\bmod {})",
      tex_atom_or_paren(&args[0]),
      tex_atom_or_paren(&args[1])
    ),
    // Norm[v] -> \| v\| (vector bars).
    "Norm" if args.len() == 1 => {
      tex_delimited(&expr_to_tex(&args[0]), "\\|", "\\|")
    }
    // Factorial2[n] -> n!! (typeset as \text{!!}).
    "Factorial2" if args.len() == 1 => {
      format!("{}\\text{{!!}}", tex_postfix_arg(&args[0]))
    }
    // Bessel functions -> J_n(x), Y_n(x), I_n(x), K_n(x).
    "BesselJ" | "BesselY" | "BesselI" | "BesselK" if args.len() == 2 => {
      format!(
        "{}_{}{}",
        &name[6..7],
        tex_sub(&args[0]),
        tex_paren_list(&args[1..=1])
      )
    }
    // LegendreP[n, x] -> P_n(x).
    "LegendreP" if args.len() == 2 => {
      format!("P_{}{}", tex_sub(&args[0]), tex_paren_list(&args[1..=1]))
    }
    // Subscripted families: index in a subscript, optional applied argument.
    // Fibonacci[n] -> F_n, Fibonacci[n, x] -> F_n(x); SphericalBesselJ[n, x]
    // -> j_n(x); ExpIntegralE[n, x] -> E_n(x).
    "Fibonacci" | "LucasL" | "SphericalBesselJ" | "SphericalBesselY"
    | "ExpIntegralE" | "BernoulliB" | "EulerE"
      if (1..=2).contains(&args.len()) =>
    {
      let letter = match name {
        "Fibonacci" => "F",
        "LucasL" => "L",
        "SphericalBesselJ" => "j",
        "SphericalBesselY" => "y",
        "BernoulliB" => "B",
        _ => "E",
      };
      if args.len() == 1 {
        format!("{}_{}", letter, tex_sub(&args[0]))
      } else {
        format!(
          "{}_{}{}",
          letter,
          tex_sub(&args[0]),
          tex_paren_list(&args[1..=1])
        )
      }
    }
    // HarmonicNumber[n] -> H_n; HarmonicNumber[n, r] -> H_n^{(r)}.
    "HarmonicNumber" if args.len() == 1 => format!("H_{}", tex_sub(&args[0])),
    "HarmonicNumber" if args.len() == 2 => {
      format!("H_{}^{{({})}}", tex_sub(&args[0]), expr_to_tex(&args[1]))
    }
    // Pochhammer[a, n] -> (a)_n.
    "Pochhammer" if args.len() == 2 => {
      format!("({})_{}", expr_to_tex(&args[0]), tex_sub(&args[1]))
    }
    // Surd[x, n] -> \sqrt[n]{x} (also covers CubeRoot, which folds to Surd).
    "Surd" if args.len() == 2 => format!(
      "\\sqrt[{}]{{{}}}",
      expr_to_tex(&args[1]),
      expr_to_tex(&args[0])
    ),
    // Matrix/linear-algebra notation. Transpose/Inverse parenthesize a
    // compound base; Det uses determinant bars (like Abs).
    "Transpose" if args.len() == 1 => {
      format!("{}^T", tex_atom_or_paren(&args[0]))
    }
    "ConjugateTranspose" if args.len() == 1 => {
      format!("{}^{{\\dagger }}", tex_atom_or_paren(&args[0]))
    }
    // With a permutation the mark carries it: `m^{T:\{2,1\}}`.
    "Transpose" | "ConjugateTranspose" if args.len() == 2 => {
      let mark = if name == "Transpose" {
        "T"
      } else {
        "\\dagger "
      };
      format!(
        "{}^{{{mark}:{}}}",
        tex_atom_or_paren(&args[0]),
        expr_to_tex(&args[1])
      )
    }
    "Inverse" if args.len() == 1 => {
      format!("{}^{{-1}}", tex_atom_or_paren(&args[0]))
    }
    "Det" if args.len() == 1 => format!("| {}|", expr_to_tex(&args[0])),
    "Arg" if args.len() == 1 => {
      format!("\\arg {}", tex_paren_list(&args[0..=0]))
    }
    // Norm[v, p] -> \| v\| _p (the 1-arg form is handled above).
    "Norm" if args.len() == 2 => {
      format!("\\| {}\\| _{}", expr_to_tex(&args[0]), tex_sub(&args[1]))
    }
    // Stirling numbers: S_n^{(k)} and \mathcal{S}_n^{(k)}.
    "StirlingS1" if args.len() == 2 => {
      format!("S_{}^{{({})}}", tex_sub(&args[0]), expr_to_tex(&args[1]))
    }
    "StirlingS2" if args.len() == 2 => format!(
      "\\mathcal{{S}}_{}^{{({})}}",
      tex_sub(&args[0]),
      expr_to_tex(&args[1])
    ),
    // Multinomial[a, b, c, ...] -> (a+b+c;a,b,c) (>=3 args; 2 folds to Binomial).
    "Multinomial" if args.len() >= 3 => {
      let parts: Vec<String> = args.iter().map(expr_to_tex).collect();
      format!("({};{})", parts.join("+"), parts.join(","))
    }
    // Integral/error special functions with conventional abbreviations.
    "Erfi" if args.len() == 1 => {
      format!("\\text{{erfi}}{}", tex_paren_list(&args[0..=0]))
    }
    "FresnelC" if args.len() == 1 => {
      format!("C{}", tex_paren_list(&args[0..=0]))
    }
    "FresnelS" if args.len() == 1 => {
      format!("S{}", tex_paren_list(&args[0..=0]))
    }
    "ExpIntegralEi" if args.len() == 1 => {
      format!("\\text{{Ei}}{}", tex_paren_list(&args[0..=0]))
    }
    "LogIntegral" if args.len() == 1 => {
      format!("\\text{{li}}{}", tex_paren_list(&args[0..=0]))
    }
    "SinIntegral" if args.len() == 1 => {
      format!("\\text{{Si}}{}", tex_paren_list(&args[0..=0]))
    }
    "CosIntegral" if args.len() == 1 => {
      format!("\\text{{Ci}}{}", tex_paren_list(&args[0..=0]))
    }
    "Gudermannian" if args.len() == 1 => {
      format!("\\text{{gd}}{}", tex_paren_list(&args[0..=0]))
    }
    "Haversine" if args.len() == 1 => {
      format!("\\text{{hav}}{}", tex_paren_list(&args[0..=0]))
    }
    "AiryAi" if args.len() == 1 => {
      format!("\\text{{Ai}}{}", tex_paren_list(&args[0..=0]))
    }
    "AiryBi" if args.len() == 1 => {
      format!("\\text{{Bi}}{}", tex_paren_list(&args[0..=0]))
    }
    "AiryAiPrime" if args.len() == 1 => {
      format!("\\text{{Ai}}'{}", tex_paren_list(&args[0..=0]))
    }
    "AiryBiPrime" if args.len() == 1 => {
      format!("\\text{{Bi}}'{}", tex_paren_list(&args[0..=0]))
    }
    "InverseErf" if args.len() == 1 => {
      format!("\\text{{erf}}^{{-1}}{}", tex_paren_list(&args[0..=0]))
    }
    "InverseErfc" if args.len() == 1 => {
      format!("\\text{{erfc}}^{{-1}}{}", tex_paren_list(&args[0..=0]))
    }
    // Single-letter special functions: EllipticK/E -> K(m)/E(m),
    // ProductLog -> W(x), HypergeometricU -> U(a,b,x), LerchPhi -> \Phi (...).
    "EllipticK" if args.len() == 1 => {
      format!("K{}", tex_paren_list(&args[0..=0]))
    }
    "EllipticE" if args.len() == 1 => {
      format!("E{}", tex_paren_list(&args[0..=0]))
    }
    "ProductLog" if args.len() == 1 => {
      format!("W{}", tex_paren_list(&args[0..=0]))
    }
    "HypergeometricU" if args.len() == 3 => format!(
      "U({},{},{})",
      expr_to_tex(&args[0]),
      expr_to_tex(&args[1]),
      expr_to_tex(&args[2])
    ),
    "LerchPhi" if args.len() == 3 => format!(
      "\\Phi ({},{},{})",
      expr_to_tex(&args[0]),
      expr_to_tex(&args[1]),
      expr_to_tex(&args[2])
    ),
    // PolyLog[s, x] -> \text{Li}_s(x).
    "PolyLog" if args.len() == 2 => format!(
      "\\text{{Li}}_{}{}",
      tex_sub(&args[0]),
      tex_paren_list(&args[1..=1])
    ),
    // Accent functions: OverHat -> \hat{x}, etc.
    "OverHat" | "OverTilde" | "OverDot" | "UnderBar" if args.len() == 1 => {
      let acc = match name {
        "OverHat" => "hat",
        "OverTilde" => "tilde",
        "OverDot" => "dot",
        _ => "underline",
      };
      format!("\\{}{{{}}}", acc, expr_to_tex(&args[0]))
    }
    // PolyGamma[n, x] -> \psi ^{(n)}(x).
    "PolyGamma" if args.len() == 2 => format!(
      "\\psi ^{{({})}}{}",
      expr_to_tex(&args[0]),
      tex_paren_list(&args[1..=1])
    ),
    // DiracDelta / HeavisideTheta -> \delta (x) / \theta (x).
    "DiracDelta" if args.len() == 1 => {
      format!("\\delta {}", tex_paren_list(&args[0..=0]))
    }
    "HeavisideTheta" if args.len() == 1 => {
      format!("\\theta {}", tex_paren_list(&args[0..=0]))
    }
    // OverBar[x] -> \bar{x}.
    "OverBar" if args.len() == 1 => {
      format!("\\bar{{{}}}", expr_to_tex(&args[0]))
    }
    // Vector products: Cross -> a\times b, Dot -> a.b, CenterDot -> a\cdot b.
    "Cross" if args.len() >= 2 => args
      .iter()
      .map(expr_to_tex)
      .collect::<Vec<_>>()
      .join("\\times "),
    "Dot" if args.len() >= 2 => {
      args.iter().map(expr_to_tex).collect::<Vec<_>>().join(".")
    }
    "CenterDot" if args.len() >= 2 => args
      .iter()
      .map(expr_to_tex)
      .collect::<Vec<_>>()
      .join("\\cdot "),
    // Other binary infix operators with dedicated LaTeX symbols.
    "CircleTimes" | "CirclePlus" | "CircleDot" | "Wedge" | "Vee"
    | "SmallCircle" | "Diamond" | "Tilde" | "TildeTilde" | "Proportional"
      if args.len() >= 2 =>
    {
      let sep = match name {
        "CircleTimes" => "\\otimes ",
        "CirclePlus" => "\\oplus ",
        "CircleDot" => "\\odot ",
        "Wedge" => "\\wedge ",
        "Vee" => "\\vee ",
        "SmallCircle" => "\\circ ",
        "Diamond" => "\\diamond ",
        "Tilde" => "\\sim ",
        "TildeTilde" => "\\approx ",
        _ => "\\propto ",
      };
      args.iter().map(expr_to_tex).collect::<Vec<_>>().join(sep)
    }
    // Binary-only relation operators (the n-ary forms fall through to the
    // bracket fallback, matching wolframscript). Only the operators with a
    // working evaluated/OutputForm representation are handled here.
    "CircleMinus" | "Backslash" | "LeftArrow" if args.len() == 2 => {
      let sep = match name {
        "CircleMinus" => "\\ominus ",
        "Backslash" => "\\backslash ",
        _ => "\\leftarrow ", // LeftArrow
      };
      format!("{}{}{}", expr_to_tex(&args[0]), sep, expr_to_tex(&args[1]))
    }
    // AngleBracket[a, b, ...] -> \langle a,b,...\rangle.
    "AngleBracket" if !args.is_empty() => format!(
      "\\langle {}\\rangle",
      args.iter().map(expr_to_tex).collect::<Vec<_>>().join(",")
    ),
    // UnitStep -> \theta (x); Sinc -> \text{sinc}(x).
    "UnitStep" if !args.is_empty() => {
      format!("\\theta {}", tex_paren_list(args))
    }
    "Sinc" if args.len() == 1 => {
      format!("\\text{{sinc}}{}", tex_paren_list(&args[0..=0]))
    }
    // KroneckerDelta[i, j, ...] -> \delta _{i,j,...}.
    "KroneckerDelta" if !args.is_empty() => format!(
      "\\delta _{{{}}}",
      args.iter().map(expr_to_tex).collect::<Vec<_>>().join(",")
    ),
    // Single-order Derivative[order, f, applied…] (the parser flattens
    // Derivative[n][f][x] into this form). The bare Derivative[n, m, …]
    // operator keeps an integer second argument and falls through.
    "Derivative"
      if args.len() >= 2 && !matches!(&args[1], Expr::Integer(_)) =>
    {
      let applied = if args.len() > 2 {
        Some(&args[2..])
      } else {
        None
      };
      tex_derivative(&args[0..1], &args[1], applied)
    }
    // Trig functions
    "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" if args.len() == 1 => {
      let fn_tex = format!("\\{}", name.to_lowercase());
      format!("{} {}", fn_tex, tex_paren_list(&args[0..=0]))
    }
    // Inverse trig
    "ArcSin" if args.len() == 1 => {
      format!("\\sin ^{{-1}}{}", tex_paren_list(&args[0..=0]))
    }
    "ArcCos" if args.len() == 1 => {
      format!("\\cos ^{{-1}}{}", tex_paren_list(&args[0..=0]))
    }
    "ArcTan" if args.len() == 1 => {
      format!("\\tan ^{{-1}}{}", tex_paren_list(&args[0..=0]))
    }
    // Remaining inverse trig (the primitives have a LaTeX command name).
    "ArcCot" | "ArcSec" | "ArcCsc" if args.len() == 1 => {
      format!(
        "\\{} ^{{-1}}{}",
        name[3..].to_lowercase(),
        tex_paren_list(&args[0..=0])
      )
    }
    // Hyperbolic functions: sinh/cosh/tanh/coth are LaTeX primitives,
    // sech/csch are rendered with \text{}.
    "Sinh" | "Cosh" | "Tanh" | "Coth" if args.len() == 1 => {
      format!("\\{} {}", name.to_lowercase(), tex_paren_list(&args[0..=0]))
    }
    "Sech" | "Csch" if args.len() == 1 => {
      format!(
        "\\text{{{}}}{}",
        name.to_lowercase(),
        tex_paren_list(&args[0..=0])
      )
    }
    // Inverse hyperbolic functions.
    "ArcSinh" | "ArcCosh" | "ArcTanh" | "ArcCoth" if args.len() == 1 => {
      format!(
        "\\{} ^{{-1}}{}",
        name[3..].to_lowercase(),
        tex_paren_list(&args[0..=0])
      )
    }
    "ArcSech" | "ArcCsch" if args.len() == 1 => {
      format!(
        "\\text{{{}}}^{{-1}}{}",
        name[3..].to_lowercase(),
        tex_paren_list(&args[0..=0])
      )
    }
    // Special functions with dedicated LaTeX notation.
    "Sign" if args.len() == 1 => {
      format!("\\text{{sgn}}{}", tex_paren_list(&args[0..=0]))
    }
    "Gamma" if !args.is_empty() => {
      let inner: Vec<String> = args.iter().map(expr_to_tex).collect();
      format!("\\Gamma {}", tex_paren(&inner.join(",")))
    }
    "Zeta" if args.len() == 1 || args.len() == 2 => {
      format!("\\zeta {}", tex_paren_list(args))
    }
    // The Stieltjes constants carry their index as a subscript.
    "StieltjesGamma" if args.len() == 1 => {
      format!("\\gamma _{}", tex_subscript_arg(&args[0]))
    }
    // Gauss hypergeometric function: `\, _2F_1(a,b;c;x)`.
    "Hypergeometric2F1" if args.len() == 4 => format!(
      "\\, _2F_1({},{};{};{})",
      expr_to_tex(&args[0]),
      expr_to_tex(&args[1]),
      expr_to_tex(&args[2]),
      expr_to_tex(&args[3])
    ),
    // Set operations.
    "Union" if args.len() >= 2 => args
      .iter()
      .map(expr_to_tex)
      .collect::<Vec<_>>()
      .join("\\cup "),
    "Intersection" if args.len() >= 2 => args
      .iter()
      .map(expr_to_tex)
      .collect::<Vec<_>>()
      .join("\\cap "),
    "Subset" if args.len() == 2 => format!(
      "{}\\subset {}",
      expr_to_tex(&args[0]),
      expr_to_tex(&args[1])
    ),
    "SubsetEqual" if args.len() == 2 => format!(
      "{}\\subseteq {}",
      expr_to_tex(&args[0]),
      expr_to_tex(&args[1])
    ),
    // Quantifiers put the bound variable under the sign.
    "ForAll" if args.len() == 2 => format!(
      "\\forall _{}{}",
      tex_subscript_arg(&args[0]),
      expr_to_tex(&args[1])
    ),
    "Exists" if args.len() == 2 => format!(
      "\\exists _{}{}",
      tex_subscript_arg(&args[0]),
      expr_to_tex(&args[1])
    ),
    // The remaining logical connectives.
    "Equivalent" if args.len() >= 2 => args
      .iter()
      .map(|a| tex_logic_operand(a, "Equivalent", 20))
      .collect::<Vec<_>>()
      .join("\\unicode{29e6}"),
    "Nand" if args.len() >= 2 => args
      .iter()
      .map(|a| tex_logic_operand(a, "Nand", 20))
      .collect::<Vec<_>>()
      .join("\\barwedge "),
    "Nor" if args.len() >= 2 => args
      .iter()
      .map(|a| tex_logic_operand(a, "Nor", 20))
      .collect::<Vec<_>>()
      .join("\\bar{\\vee}"),
    n if n == NEGATED_SUM && args.len() == 1 => tex_negated_sum(&args[0]),
    // `e:_` is the named blank `e_`.
    "Pattern"
      if args.len() == 2
        && matches!(&args[0], Expr::Identifier(_))
        && matches!(&args[1], Expr::Pattern { name, .. } if name.is_empty()) =>
    {
      let Expr::Identifier(n) = &args[0] else {
        unreachable!()
      };
      let Expr::Pattern {
        head, blank_type, ..
      } = &args[1]
      else {
        unreachable!()
      };
      tex_pattern_text(n, head.as_deref(), *blank_type)
    }
    // Star[a, b] is the infix `a*b`; Rubi shows a distributed coefficient
    // with it.
    "Star" if args.len() >= 2 => {
      args.iter().map(expr_to_tex).collect::<Vec<_>>().join("*")
    }
    // Overscript[x, o] / Underscript[x, u] stack the script on the base.
    "Overscript" if args.len() == 2 => format!(
      "\\overset{{{}}}{{{}}}",
      expr_to_tex(&args[1]),
      expr_to_tex(&args[0])
    ),
    "Underscript" if args.len() == 2 => format!(
      "\\underset{{{}}}{{{}}}",
      expr_to_tex(&args[1]),
      expr_to_tex(&args[0])
    ),
    // Display wrappers that only affect styling render their content.
    "Style" if !args.is_empty() => expr_to_tex(&args[0]),
    "Defer" | "Inactive" if args.len() == 1 => expr_to_tex(&args[0]),
    // Row concatenates its items, with the optional separator between them.
    "Row" if !args.is_empty() => {
      let items: Vec<String> = match &args[0] {
        Expr::List(items) => items.iter().map(expr_to_tex).collect(),
        other => vec![expr_to_tex(other)],
      };
      // A string separator is written literally, not as a `\text{…}` run.
      let separator = match args.get(1) {
        Some(Expr::String(text)) => text.clone(),
        Some(other) if crate::syntax::is_rule_expr(other) => String::new(),
        Some(other) => expr_to_tex(other),
        None => String::new(),
      };
      items.join(&separator)
    }
    // Infix joins its operands with the operator, a string written
    // literally, `Infix[f[a, b]]` with `\sim`: `a \sim f\sim  b`. An operand
    // binding no tighter than the operator is bracketed, `(a+b)*c`.
    "Infix"
      if args.len() <= 2
        && let Some(layout) = crate::syntax::infix_layout(args) =>
    {
      use crate::syntax::{InfixOperator, OperatorPosition};
      let (separator, precedence) = match &layout.operator {
        InfixOperator::Head(head) => (
          format!(
            " \\sim {}\\sim  ",
            expr_to_tex(&Expr::Identifier(head.clone()))
          ),
          crate::syntax::INFIX_DEFAULT_PRECEDENCE as f64,
        ),
        InfixOperator::Given(op) => (
          match op {
            Expr::String(text) => text.clone(),
            other => expr_to_tex(other),
          },
          crate::syntax::box_operator_token_precedence(
            op,
            OperatorPosition::Infix,
          ),
        ),
      };
      layout
        .operands
        .iter()
        .map(|operand| {
          let text = expr_to_tex(operand);
          if crate::evaluator::dispatch::complex_and_special::operator_form_operand_bracketed(
            operand, precedence,
          ) {
            format!("({text})")
          } else {
            text
          }
        })
        .collect::<Vec<_>>()
        .join(&separator)
    }
    // Column stacks its items in a left-aligned array.
    "Column" if !args.is_empty() => {
      let items: Vec<String> = match &args[0] {
        Expr::List(items) => items.iter().map(expr_to_tex).collect(),
        other => vec![expr_to_tex(other)],
      };
      let mut out = String::from("\\begin{array}{l}\n");
      for item in items {
        out.push_str(&format!(" {item} \\\\\n"));
      }
      out.push_str("\\end{array}");
      out
    }
    // Underoverscript[base, under, over] stacks both scripts on the base.
    "Underoverscript" if args.len() == 3 => format!(
      "\\underset{{{}}}{{\\overset{{{}}}{{{}}}}}",
      expr_to_tex(&args[1]),
      expr_to_tex(&args[2]),
      expr_to_tex(&args[0])
    ),
    "Re" if args.len() == 1 => {
      format!("\\Re{}", tex_paren_list(&args[0..=0]))
    }
    "Im" if args.len() == 1 => {
      format!("\\Im{}", tex_paren_list(&args[0..=0]))
    }
    "Erf" if args.len() == 1 => {
      format!("\\text{{erf}}{}", tex_paren_list(&args[0..=0]))
    }
    "Erfc" if args.len() == 1 => {
      format!("\\text{{erfc}}{}", tex_paren_list(&args[0..=0]))
    }
    "Beta" if args.len() == 2 => {
      format!("B({},{})", expr_to_tex(&args[0]), expr_to_tex(&args[1]))
    }
    // Conjugate: postfix star, parenthesizing compound arguments.
    "Conjugate" if args.len() == 1 => {
      format!("{}^*", tex_atom_or_paren(&args[0]))
    }
    // Log
    "Log" if args.len() == 1 => {
      format!("\\log {}", tex_paren_list(&args[0..=0]))
    }
    "Log" if args.len() == 2 => {
      format!(
        "\\log _{{{}}}{}",
        expr_to_tex(&args[0]),
        tex_paren_list(&args[1..=1])
      )
    }
    // Sqrt
    "Sqrt" if args.len() == 1 => {
      format!("\\sqrt{{{}}}", expr_to_tex(&args[0]))
    }
    // Abs
    "Abs" if args.len() == 1 => tex_delimited(&expr_to_tex(&args[0]), "|", "|"),
    // Rational
    "Rational" if args.len() == 2 => {
      // Pull a leading minus out of the fraction: -3/4 -> -\frac{3}{4}.
      let num = expr_to_tex(&args[0]);
      let den = expr_to_tex(&args[1]);
      if let Some(rest) = num.strip_prefix('-') {
        format!("-\\frac{{{rest}}}{{{den}}}")
      } else {
        format!("\\frac{{{num}}}{{{den}}}")
      }
    }
    // Plus (n-ary) — use Wolfram canonical order but move pure numeric
    // constants to the end (matching Wolfram's TeXForm convention),
    // then rotate so a non-negative term leads (avoid starting with -z+x, prefer x-z)
    "Plus" if !args.is_empty() => {
      let tex_term = |term: &Expr| {
        TEX_SUM_TERM.with(|f| f.set(true));
        let t = expr_to_tex(term);
        TEX_SUM_TERM.with(|f| f.set(false));
        t
      };
      // A held sum is shown as written: no constants-last reordering and
      // no rotation to a leading positive term.
      if tex_held() {
        let mut result = String::new();
        for (i, term) in args.iter().enumerate() {
          let t = tex_term(term);
          if i > 0 && !t.starts_with('-') {
            result.push('+');
          }
          result.push_str(&t);
        }
        return result;
      }
      // Partition into symbolic and numeric terms, keeping relative order.
      // A numeric multiple of `I` counts as numeric: wolframscript treats a
      // complex number as one atom, so it trails the symbolic terms just as
      // a plain number does.
      let mut symbolic: Vec<&Expr> = Vec::new();
      let mut numeric: Vec<&Expr> = Vec::new();
      // The named constants (`Pi`, `E`) trail the symbolic terms just as
      // the numbers do: `x+\pi `, `1+e`; an imaginary term comes last of
      // all (`\pi +i`).
      let mut imaginary: Vec<&Expr> = Vec::new();
      // A sum of numeric constants alone (`4 + Sqrt[3]`) has no variable
      // term to put first, so it keeps its canonical order: `4+\sqrt{3}`.
      let all_constant = args.iter().all(
        crate::evaluator::dispatch::complex_and_special::tf_is_constant_term,
      );
      for arg in args {
        if is_imaginary_term(arg) {
          imaginary.push(arg);
        } else if all_constant
          || matches!(arg, Expr::Integer(_) | Expr::Real(_) | Expr::Constant(_))
          || matches!(arg, Expr::Identifier(s) if s == "Pi" || s == "E")
        {
          numeric.push(arg);
        } else {
          symbolic.push(arg);
        }
      }
      numeric.extend(imaginary);
      // Real part and imaginary part together form one complex atom, printed
      // in that order and bracketed when other terms surround it.
      let complex_unit = match numeric.as_slice() {
        [re, im]
          if !is_imaginary_term(re)
            && is_imaginary_term(im)
            && !symbolic.is_empty() =>
        {
          Some(format!("({})", tex_complex_atom(re, im)))
        }
        [re, im] if !is_imaginary_term(re) && is_imaginary_term(im) => {
          Some(tex_complex_atom(re, im))
        }
        _ => None,
      };
      let reordered_args: Vec<&Expr> = if complex_unit.is_some() {
        symbolic.clone()
      } else {
        symbolic.iter().copied().chain(numeric).collect()
      };
      let mut tex_strs: Vec<String> =
        reordered_args.iter().map(|a| tex_term(a)).collect();
      if let Some(unit) = complex_unit {
        tex_strs.push(unit);
      }
      // Find first non-negative term to lead with
      let lead = tex_strs
        .iter()
        .position(|s| !s.starts_with('-'))
        .unwrap_or(0);
      let reordered: Vec<&str> = tex_strs[lead..]
        .iter()
        .chain(tex_strs[..lead].iter())
        .map(std::string::String::as_str)
        .collect();
      let mut result = reordered[0].to_string();
      for t in reordered.iter().skip(1) {
        if t.starts_with('-') {
          result.push_str(t);
        } else {
          result.push('+');
          result.push_str(t);
        }
      }
      result
    }
    // Times (n-ary)
    "Times" if args.len() >= 2 => tex_times_nary(args),
    // Power
    "Power" if args.len() == 2 => tex_power(&args[0], &args[1]),
    // Exp
    "Exp" if args.len() == 1 => {
      format!("e^{{{}}}", expr_to_tex(&args[0]))
    }
    // Factorial
    "Factorial" if args.len() == 1 => {
      format!("{}!", tex_postfix_arg(&args[0]))
    }
    // Sum
    "Sum" if args.len() == 2 => {
      if let Expr::List(bounds) = &args[1]
        && bounds.len() >= 3
      {
        return format!(
          "\\sum _{{{}={}}}^{} {}",
          expr_to_tex(&bounds[0]),
          expr_to_tex(&bounds[1]),
          tex_script_group(&expr_to_tex(&bounds[2])),
          tex_summand(&args[0])
        );
      }
      format!("\\text{{Sum}}{}", tex_paren_list(args))
    }
    // Product
    "Product" if args.len() == 2 => {
      if let Expr::List(bounds) = &args[1]
        && bounds.len() >= 3
      {
        return format!(
          "\\prod _{{{}={}}}^{} {}",
          expr_to_tex(&bounds[0]),
          expr_to_tex(&bounds[1]),
          tex_script_group(&expr_to_tex(&bounds[2])),
          tex_summand(&args[0])
        );
      }
      format!("\\text{{Product}}{}", tex_paren_list(args))
    }
    // Integrate
    "Integrate" if args.len() == 2 => {
      // TeX convention: a single-character subscript/superscript needs no
      // braces (e.g. `\int_a^b` vs `\int_{ab}^{...}`), matching wolframscript.
      fn brace_if_needed(s: &str) -> String {
        if s.chars().count() == 1 {
          s.to_string()
        } else {
          format!("{{{s}}}")
        }
      }
      if let Expr::List(bounds) = &args[1]
        && bounds.len() == 3
      {
        return format!(
          "\\int_{}^{} {} \\, d{}",
          brace_if_needed(&expr_to_tex(&bounds[1])),
          brace_if_needed(&expr_to_tex(&bounds[2])),
          tex_summand(&args[0]),
          expr_to_tex(&bounds[0])
        );
      }
      // Indefinite integral
      format!(
        "\\int {} \\, d{}",
        tex_summand(&args[0]),
        expr_to_tex(&args[1])
      )
    }
    // Derivative
    "D" if args.len() == 2 => {
      format!(
        "\\frac{{\\partial {}}}{{\\partial {}}}",
        tex_summand(&args[0]),
        expr_to_tex(&args[1])
      )
    }
    // Limit. wolframscript sets the limit point under an upright `lim`, and
    // marks a one-sided limit with a superscript sign on the point:
    // `\underset{x\to 0^+}{\text{lim}}f(x)`.
    "Limit" if args.len() == 2 || args.len() == 3 => {
      if let Expr::Rule {
        pattern,
        replacement,
      } = &args[1]
      {
        let side = args.get(2).and_then(tex_limit_direction).unwrap_or("");
        return format!(
          "\\underset{{{}\\to {}{}}}{{\\text{{lim}}}}{}",
          expr_to_tex(pattern),
          expr_to_tex(replacement),
          side,
          expr_to_tex(&args[0])
        );
      }
      format!(
        "\\text{{Limit}}({}, {})",
        expr_to_tex(&args[0]),
        expr_to_tex(&args[1])
      )
    }
    // MatrixForm — a parenthesized LaTeX array. A non-list argument is
    // transparent: `MatrixForm[x] // TeXForm` is just `x`.
    "MatrixForm" if args.len() == 1 => match tex_array_body(&args[0], false) {
      Some(arr) => format!("\\left(\n{arr}\n\\right)"),
      None => expr_to_tex(&args[0]),
    },
    // TableForm — a bare LaTeX array (no surrounding parentheses).
    "TableForm" if args.len() == 1 => match tex_array_body(&args[0], true) {
      Some(arr) => arr,
      None => expr_to_tex(&args[0]),
    },
    // Grid needs a list of rows; anything else stays as text (in brackets,
    // unlike the other heads).
    "Grid" if args.len() == 1 => {
      let rows_of_lists = matches!(&args[0], Expr::List(items)
        if !items.is_empty()
          && items.iter().all(|i| matches!(i, Expr::List(_))));
      match tex_array_body(&args[0], true).filter(|_| rows_of_lists) {
        Some(arr) => arr,
        None => format!("\\text{{Grid}}[{}]", expr_to_tex(&args[0])),
      }
    }
    // Piecewise[{{v1, c1}, …}, default] -> a LaTeX cases environment.
    "Piecewise" if !args.is_empty() => {
      if let Expr::List(cases) = &args[0] {
        let mut rows: Vec<String> = Vec::new();
        let mut closed = false;
        for case in cases {
          if let Expr::List(pair) = case
            && pair.len() == 2
          {
            let cond = expr_to_tex(&pair[1]);
            closed = cond == "\\text{True}";
            rows.push(format!(" {} & {}", expr_to_tex(&pair[0]), cond));
          }
        }
        // Wolfram always shows the catch-all; append the default (2nd arg, or
        // 0) with a True condition unless an explicit True case already closed.
        if !closed {
          let def = args.get(1).map_or_else(|| "0".to_string(), expr_to_tex);
          rows.push(format!(" {def} & \\text{{True}}"));
        }
        format!("\\begin{{cases}}\n{}\n\\end{{cases}}", rows.join(" \\\\\n"))
      } else {
        format!("\\text{{Piecewise}}{}", tex_paren_list(args))
      }
    }
    // Complex
    "Complex" if args.len() == 2 => {
      let re = expr_to_tex(&args[0]);
      let im = expr_to_tex(&args[1]);
      format!("{re}+{im} i")
    }
    // Subscript[x, i, j, ...] -> x_{i, j, ...}
    "Subscript" if args.len() >= 2 => {
      let base = expr_to_tex(&args[0]);
      let idx_tex: Vec<String> = args[1..].iter().map(expr_to_tex).collect();
      if args.len() == 2 {
        let s = &idx_tex[0];
        if s.chars().count() == 1 {
          format!("{base}_{s}")
        } else {
          format!("{base}_{{{s}}}")
        }
      } else {
        format!("{}_{{{}}}", base, idx_tex.join(", "))
      }
    }
    // Superscript[x, n] -> x^n or x^{n}
    "Superscript" if args.len() == 2 => {
      let base = expr_to_tex(&args[0]);
      let exp = expr_to_tex(&args[1]);
      if exp.chars().count() == 1 {
        format!("{base}^{exp}")
      } else {
        format!("{base}^{{{exp}}}")
      }
    }
    // Subsuperscript[x, b, c] -> x_b^c (with brace wrapping for multi-char parts)
    "Subsuperscript" if args.len() == 3 => {
      let base = expr_to_tex(&args[0]);
      let sub = expr_to_tex(&args[1]);
      let sup = expr_to_tex(&args[2]);
      let sub_part = if sub.chars().count() == 1 {
        format!("_{sub}")
      } else {
        format!("_{{{sub}}}")
      };
      let sup_part = if sup.chars().count() == 1 {
        format!("^{sup}")
      } else {
        format!("^{{{sup}}}")
      };
      format!("{base}{sub_part}{sup_part}")
    }
    // Floor[x] -> \lfloor x\rfloor, Ceiling[x] -> \lceil x\rceil.
    "Floor" if args.len() == 1 => {
      tex_delimited(&expr_to_tex(&args[0]), "\\lfloor", "\\rfloor")
    }
    "Ceiling" if args.len() == 1 => {
      tex_delimited(&expr_to_tex(&args[0]), "\\lceil", "\\rceil")
    }
    // Binomial[n, k] -> \binom{n}{k}.
    "Binomial" if args.len() == 2 => {
      format!(
        "\\binom{{{}}}{{{}}}",
        expr_to_tex(&args[0]),
        expr_to_tex(&args[1])
      )
    }
    // Default rendering. wolframscript keeps WL square brackets for a built-in
    // function that has no special TeX rule (Round[x] -> \text{Round}[x],
    // Quotient[a, b] -> \text{Quotient}[a, b]), but renders an unknown/user
    // function with math parentheses (f[x] -> f(x), myf[x] -> \text{myf}(x)).
    _ => {
      let args_tex: Vec<String> = args.iter().map(expr_to_tex).collect();
      // A package symbol is written by its short name while its context is
      // on `$ContextPath` (`Int`, not `Rubi`Int`).
      let shown = crate::evaluator::contexts::display_name(name);
      let name = shown.as_str();
      if crate::evaluator::get_builtin_function_info(name).is_some() {
        format!("\\text{{{}}}{}", name, tex_bracket(&args_tex.join(",")))
      } else {
        let head = if name.chars().count() == 1 {
          name.to_string()
        } else {
          format!("\\text{{{name}}}")
        };
        format!("{}{}", head, tex_paren(&args_tex.join(",")))
      }
    }
  }
}

// ====================================================================
// MathML generation
// ====================================================================

/// Convert a Wolfram expression to MathML (presentation MathML).
/// Returns the complete `<math>...</math>` block with proper indentation.
fn expr_to_mathml(expr: &Expr) -> String {
  let inner = mathml_inner(expr, 1);
  format!("<math>\n{inner}\n</math>\n")
}

/// Render a single expression as a MathML fragment at the given indentation depth.
fn mathml_inner(expr: &Expr, depth: usize) -> String {
  let indent = " ".repeat(depth);

  match expr {
    // Numbers
    Expr::Integer(n) => format!("{indent}<mn>{n}</mn>"),
    Expr::BigInteger(n) => format!("{indent}<mn>{n}</mn>"),
    Expr::Real(f) => {
      format!("{}<mn>{}</mn>", indent, crate::syntax::format_real(*f))
    }

    // Strings
    Expr::String(s) => format!("{}<ms>{}</ms>", indent, mathml_escape(s)),

    // Identifiers and constants
    Expr::Identifier(name) | Expr::Constant(name) => {
      format!("{}<mi>{}</mi>", indent, mathml_identifier(name))
    }

    // Unary minus
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      let inner = mathml_inner(operand, depth + 1);
      format!(
        "{}<mrow>\n{}<mo>-</mo>\n{}\n{}</mrow>",
        indent,
        " ".repeat(depth + 1),
        inner,
        indent
      )
    }

    // Binary operators
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus => {
        let l = mathml_inner(left, depth + 1);
        let r = mathml_inner(right, depth + 1);
        format!(
          "{}<mrow>\n{}\n{}<mo>+</mo>\n{}\n{}</mrow>",
          indent,
          l,
          " ".repeat(depth + 1),
          r,
          indent
        )
      }
      BinaryOperator::Minus => {
        let l = mathml_inner(left, depth + 1);
        let r = mathml_inner(right, depth + 1);
        format!(
          "{}<mrow>\n{}\n{}<mo>-</mo>\n{}\n{}</mrow>",
          indent,
          l,
          " ".repeat(depth + 1),
          r,
          indent
        )
      }
      BinaryOperator::Times => {
        let l = mathml_inner(left, depth + 1);
        let r = mathml_inner(right, depth + 1);
        format!(
          "{}<mrow>\n{}\n{}<mo>&#8290;</mo>\n{}\n{}</mrow>",
          indent,
          l,
          " ".repeat(depth + 1),
          r,
          indent
        )
      }
      BinaryOperator::Divide => {
        let l = mathml_inner(left, depth + 1);
        let r = mathml_inner(right, depth + 1);
        format!("{indent}<mfrac>\n{l}\n{r}\n{indent}</mfrac>")
      }
      BinaryOperator::Power => {
        if let Some(sqrt_arg) = crate::functions::is_sqrt(expr) {
          let b = mathml_inner(sqrt_arg, depth + 1);
          return format!("{indent}<msqrt>\n{b}\n{indent}</msqrt>");
        }
        let b = mathml_inner(left, depth + 1);
        let e = mathml_inner(right, depth + 1);
        format!("{indent}<msup>\n{b}\n{e}\n{indent}</msup>")
      }
      _ => {
        // Fallback: render as operator
        let op_str = format!("{op:?}");
        let l = mathml_inner(left, depth + 1);
        let r = mathml_inner(right, depth + 1);
        format!(
          "{}<mrow>\n{}\n{}<mo>{}</mo>\n{}\n{}</mrow>",
          indent,
          l,
          " ".repeat(depth + 1),
          op_str,
          r,
          indent
        )
      }
    },

    // Lists
    Expr::List(items) => mathml_list(items, depth),

    // Function calls
    Expr::FunctionCall { name, args } => {
      mathml_function_call(name, args, depth)
    }

    // Fallback: render via output form
    _ => {
      let s = expr_to_output(expr);
      format!("{}<mi>{}</mi>", indent, mathml_escape(&s))
    }
  }
}

fn mathml_escape(s: &str) -> String {
  s.replace('&', "&amp;")
    .replace('<', "&lt;")
    .replace('>', "&gt;")
}

fn mathml_identifier(name: &str) -> &str {
  match name {
    "Pi" => "&#960;",
    "E" => "&#8519;",
    "I" => "&#8520;",
    "Infinity" | "DirectedInfinity" => "&#8734;",
    _ => name,
  }
}

fn mathml_list(items: &[Expr], depth: usize) -> String {
  let indent = " ".repeat(depth);
  let inner_indent = " ".repeat(depth + 1);
  let inner2_indent = " ".repeat(depth + 2);

  // Build comma-separated items inside {  }
  let mut parts = Vec::new();
  for (i, item) in items.iter().enumerate() {
    parts.push(mathml_inner(item, depth + 2));
    if i + 1 < items.len() {
      parts.push(format!("{inner2_indent}<mo>,</mo>"));
    }
  }

  format!(
    "{}<mrow>\n{}<mo>{{</mo>\n{}<mrow>\n{}\n{}</mrow>\n{}<mo>}}</mo>\n{}</mrow>",
    indent,
    inner_indent,
    inner_indent,
    parts.join("\n"),
    inner_indent,
    inner_indent,
    indent
  )
}

fn mathml_function_call(name: &str, args: &[Expr], depth: usize) -> String {
  let indent = " ".repeat(depth);
  let inner = " ".repeat(depth + 1);

  match name {
    // Rational
    "Rational" if args.len() == 2 => {
      let n = mathml_inner(&args[0], depth + 1);
      let d = mathml_inner(&args[1], depth + 1);
      format!("{indent}<mfrac>\n{n}\n{d}\n{indent}</mfrac>")
    }

    // Power
    "Power" if args.len() == 2 => {
      // Power[x, Rational[1, 2]] → Sqrt
      if let Expr::FunctionCall { name: rn, args: ra } = &args[1]
        && rn == "Rational"
        && ra.len() == 2
        && matches!(&ra[0], Expr::Integer(1))
        && matches!(&ra[1], Expr::Integer(2))
      {
        let b = mathml_inner(&args[0], depth + 1);
        return format!("{indent}<msqrt>\n{b}\n{indent}</msqrt>");
      }
      let b = mathml_inner(&args[0], depth + 1);
      let e = mathml_inner(&args[1], depth + 1);
      format!("{indent}<msup>\n{b}\n{e}\n{indent}</msup>")
    }

    // Sqrt
    "Sqrt" if args.len() == 1 => {
      let b = mathml_inner(&args[0], depth + 1);
      format!("{indent}<msqrt>\n{b}\n{indent}</msqrt>")
    }

    // Plus (n-ary)
    "Plus" if !args.is_empty() => {
      let mut parts = Vec::new();
      parts.push(mathml_inner(&args[0], depth + 1));
      for arg in args.iter().skip(1) {
        // Check if argument has a leading minus (Times[-1, ...])
        let is_neg = matches!(arg,
          Expr::FunctionCall { name: n, args: a }
            if n == "Times" && !a.is_empty() && matches!(&a[0], Expr::Integer(-1))
        ) || matches!(arg, Expr::Integer(n) if *n < 0)
          || matches!(
            arg,
            Expr::UnaryOp {
              op: UnaryOperator::Minus,
              ..
            }
          );

        if is_neg {
          parts.push(format!("{inner}<mo>-</mo>"));
          // Render the negated form
          match arg {
            Expr::FunctionCall { name: n, args: a }
              if n == "Times"
                && a.len() >= 2
                && matches!(&a[0], Expr::Integer(-1)) =>
            {
              if a.len() == 2 {
                parts.push(mathml_inner(&a[1], depth + 1));
              } else {
                parts.push(mathml_function_call("Times", &a[1..], depth + 1));
              }
            }
            Expr::Integer(n) if *n < 0 => {
              parts.push(format!("{}<mn>{}</mn>", inner, -n));
            }
            Expr::UnaryOp {
              op: UnaryOperator::Minus,
              operand,
            } => {
              parts.push(mathml_inner(operand, depth + 1));
            }
            _ => parts.push(mathml_inner(arg, depth + 1)),
          }
        } else {
          parts.push(format!("{inner}<mo>+</mo>"));
          parts.push(mathml_inner(arg, depth + 1));
        }
      }
      format!("{}<mrow>\n{}\n{}</mrow>", indent, parts.join("\n"), indent)
    }

    // Times (n-ary)
    "Times" if args.len() >= 2 => {
      // Check for leading -1
      if matches!(&args[0], Expr::Integer(-1)) {
        let rest = &args[1..];
        if rest.len() == 1 {
          let r = mathml_inner(&rest[0], depth + 1);
          return format!(
            "{indent}<mrow>\n{inner}<mo>-</mo>\n{r}\n{indent}</mrow>"
          );
        }
        let r = mathml_function_call("Times", rest, depth + 1);
        return format!(
          "{indent}<mrow>\n{inner}<mo>-</mo>\n{r}\n{indent}</mrow>"
        );
      }
      let mut parts = Vec::new();
      parts.push(mathml_inner(&args[0], depth + 1));
      for arg in args.iter().skip(1) {
        parts.push(format!("{inner}<mo>&#8290;</mo>"));
        parts.push(mathml_inner(arg, depth + 1));
      }
      format!("{}<mrow>\n{}\n{}</mrow>", indent, parts.join("\n"), indent)
    }

    // Trig functions (lowercase in MathML)
    "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc" | "Log" | "Exp"
      if args.len() == 1 =>
    {
      let fn_name = name.to_lowercase();
      let a = mathml_inner(&args[0], depth + 1);
      format!(
        "{indent}<mrow>\n{inner}<mi>{fn_name}</mi>\n{inner}<mo>&#8289;</mo>\n{inner}<mo>(</mo>\n{a}\n{inner}<mo>)</mo>\n{indent}</mrow>"
      )
    }

    // Complex
    "Complex" if args.len() == 2 => {
      let re = mathml_inner(&args[0], depth + 1);
      let im = mathml_inner(&args[1], depth + 1);
      format!(
        "{indent}<mrow>\n{re}\n{inner}<mo>+</mo>\n{im}\n{inner}<mo>&#8290;</mo>\n{inner}<mi>&#8520;</mi>\n{indent}</mrow>"
      )
    }

    // Default: render as function application
    _ => {
      let args_inner: Vec<String> =
        args.iter().map(|a| mathml_inner(a, depth + 1)).collect();
      let mut parts = Vec::new();
      for (i, a) in args_inner.iter().enumerate() {
        parts.push(a.clone());
        if i + 1 < args_inner.len() {
          parts.push(format!("{inner}<mo>,</mo>"));
        }
      }
      format!(
        "{}<mrow>\n{}<mi>{}</mi>\n{}<mo>&#8289;</mo>\n{}<mo>(</mo>\n{}\n{}<mo>)</mo>\n{}</mrow>",
        indent,
        inner,
        mathml_escape_str(name),
        inner,
        inner,
        parts.join("\n"),
        inner,
        indent
      )
    }
  }
}

fn mathml_escape_str(s: &str) -> String {
  s.replace('&', "&amp;")
    .replace('<', "&lt;")
    .replace('>', "&gt;")
}

// ====================================================================
// StandardForm box representation
// ====================================================================

// Wolfram private-use Unicode characters for box syntax.
// These are used internally in strings; InputForm converts them to \!, \(, \*, \).
/// Render a box tree the way the box-syntax escape notation spells it:
/// in `FullForm` — a box option is `Rule[lhs, rhs]`, a tag function is
/// `Function[NumberForm[Slot[1], 3]]` and a machine real carries its
/// backtick (`1.5\``) — except that a list keeps its braces and a string
/// its characters, matching
/// wolframscript's `ToString[Style[…], TraditionalForm]`.
pub fn linear_syntax_box_text(expr: &Expr) -> String {
  let parts = |args: &[Expr]| -> String {
    args
      .iter()
      .map(linear_syntax_box_text)
      .collect::<Vec<_>>()
      .join(", ")
  };
  match expr {
    Expr::Rule {
      pattern,
      replacement,
    } => format!(
      "Rule[{}, {}]",
      linear_syntax_box_text(pattern),
      linear_syntax_box_text(replacement)
    ),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => format!(
      "RuleDelayed[{}, {}]",
      linear_syntax_box_text(pattern),
      linear_syntax_box_text(replacement)
    ),
    // A template's argument list is spelled out as a call:
    // `TemplateBox[List["a", "b"], "RowDefault"]`.
    Expr::FunctionCall { name, args }
      if name == "TemplateBox"
        && let Some((Expr::List(items), rest)) = args.split_first() =>
    {
      let mut text = format!("TemplateBox[List[{}]", parts(items));
      for arg in rest {
        text.push_str(", ");
        text.push_str(&linear_syntax_box_text(arg));
      }
      text.push(']');
      text
    }
    Expr::FunctionCall { name, args } => {
      format!("{name}[{}]", parts(args))
    }
    Expr::List(items) => format!("{{{}}}", parts(items)),
    // A box string keeps its characters (`"π"`, not FullForm's `"\[Pi]"`).
    Expr::String(_) => crate::syntax::expr_to_input_form(expr),
    other => crate::functions::expr_form::full_form_text(other),
  }
}

/// `expr` typeset into TraditionalForm boxes and wrapped in the box-syntax
/// escape markers `\!\(\*FormBox[…, TraditionalForm]\)` — the single
/// source for every place a `TraditionalForm[…]` turns into box text
/// (`ToString[…, TraditionalForm]`, `ToString[TraditionalForm[…]]`, and a
/// `TraditionalForm[…]` inside InputForm text). `as_text` selects the boxes
/// that must read back as the expression (see
/// `expr_to_box_form_traditional_text`); without it they are the ones Woxi's
/// own renderers typeset from the string's markers.
pub fn traditional_form_box_escape(expr: &Expr, as_text: bool) -> String {
  use crate::evaluator::dispatch::complex_and_special::{
    apply_format_recursively, expr_to_box_form_traditional,
    expr_to_box_form_traditional_text,
  };
  let formatted = apply_format_recursively(expr, "TraditionalForm");
  let boxes = if as_text {
    expr_to_box_form_traditional_text(&formatted)
  } else {
    expr_to_box_form_traditional(&formatted)
  };
  let box_text = linear_syntax_box_text(&boxes);
  format!(
    "{BOX_START}{BOX_OPEN}{BOX_SEP}FormBox[{box_text}, TraditionalForm]{BOX_CLOSE}"
  )
}

pub const BOX_START: char = '\u{f7c1}'; // \!
pub const BOX_OPEN: char = '\u{f7c9}'; // \(
pub const BOX_SEP: char = '\u{f7c8}'; // \*
pub const BOX_CLOSE: char = '\u{f7c0}'; // \)
pub const BOX_OVER: char = '\u{f7c7}'; // \&

/// One piece of a string that mixes literal text with inline box segments.
/// `is_box` marks a piece whose `text` is a bare box-expression source such
/// as `SubscriptBox[p, 0]`; a literal piece keeps the original characters.
pub struct InlineBoxSegment {
  pub text: String,
  pub is_box: bool,
}

/// Split a string on the inline linear-syntax box segments a notebook
/// FrontEnd typesets: `\!\(\*SubscriptBox[\(p\), \(0\)]\)`, stored as the
/// private-use markers `BOX_START BOX_OPEN BOX_SEP … BOX_CLOSE`. A control
/// label like `"value to test against \!\(\*SubscriptBox[\(p\), \(0\)]\)"`
/// splits into the prose and the box expression, so each can be rendered on
/// its own terms.
///
/// A box segment's text has every marker removed and the box-element quotes
/// unwrapped (`SubscriptBox["p", "0"]` → `SubscriptBox[p, 0]`), which is
/// both what OutputForm displays inside `DisplayForm[…]` and what the
/// notebook box-to-InputForm converter accepts.
///
/// `\!\(…\)` *without* the `\*` marker is full 2D linear syntax (`\!\(a +
/// b\)`) rather than a box expression; parsing that needs a linear-syntax
/// parser, so it stays a literal segment.
pub fn split_inline_boxes(s: &str) -> Vec<InlineBoxSegment> {
  split_inline_boxes_with(s, false)
}

/// Like [`split_inline_boxes`], but a box segment keeps the quotes of string
/// atoms made only of bracket punctuation (`RowBox[{sin, "(", x, ")"}]`),
/// so a reader of the segment can tell them from the segment's own
/// structure.
pub fn split_inline_boxes_keeping_punctuation(
  s: &str,
) -> Vec<InlineBoxSegment> {
  split_inline_boxes_with(s, true)
}

fn split_inline_boxes_with(
  s: &str,
  keep_punct_quotes: bool,
) -> Vec<InlineBoxSegment> {
  let chars: Vec<char> = s.chars().collect();
  let mut segments: Vec<InlineBoxSegment> = Vec::new();
  let mut literal = String::new();
  let mut i = 0;
  while i < chars.len() {
    // A box segment is `BOX_START BOX_OPEN BOX_SEP … BOX_CLOSE`, where the
    // closing marker is the one that balances the opening one.
    if let Some(end) = inline_box_segment_end(&chars, i) {
      if !literal.is_empty() {
        segments.push(InlineBoxSegment {
          text: std::mem::take(&mut literal),
          is_box: false,
        });
      }
      // The segment's own top level is a group too: text after its box
      // (`\!\(\*SuperscriptBox[…] - 1\)`) belongs in the same row.
      segments.push(InlineBoxSegment {
        text: strip_box_markup(
          &group_items_as_row(&rowify_mixed_groups(&chars[i + 2..end])),
          keep_punct_quotes,
        ),
        is_box: true,
      });
      i = end + 1;
      continue;
    }
    literal.push(chars[i]);
    i += 1;
  }
  if !literal.is_empty() {
    segments.push(InlineBoxSegment {
      text: literal,
      is_box: false,
    });
  }
  segments
}

/// Rewrite every `\(…\)` group that mixes several items — box code and
/// literal text side by side, as in `\(\*OverscriptBox[…] × \*OverscriptBox[…]\)`
/// — into one `RowBox[{…}]`, so the items stay together in reading order
/// instead of the bare text between boxes being lost to the box parser.
/// A group holding a single item is left alone.
fn rowify_mixed_groups(chars: &[char]) -> Vec<char> {
  let mut out: Vec<char> = Vec::with_capacity(chars.len());
  let mut i = 0;
  while i < chars.len() {
    if chars[i] == BOX_OPEN
      && let Some(close) = matching_box_close(chars, i)
    {
      let inner = rowify_mixed_groups(&chars[i + 1..close]);
      out.push(BOX_OPEN);
      out.extend(group_items_as_row(&inner));
      out.push(BOX_CLOSE);
      i = close + 1;
    } else {
      out.push(chars[i]);
      i += 1;
    }
  }
  out
}

/// The content of one `\(…\)` group, wrapped in `RowBox[{…}]` when it holds
/// more than one item (see [`rowify_mixed_groups`]).
fn group_items_as_row(inner: &[char]) -> Vec<char> {
  // A text run keeps the spacing written around it next to a box
  // (`\(\*SuperscriptBox[…] + 4\)` reads `x² + 4`, the way `\(x - 1\)`
  // keeps its own), and loses only the padding at the group's two edges.
  fn flush_text(text: &mut String, items: &mut Vec<String>, at_end: bool) {
    let mut t = text.as_str();
    if items.is_empty() {
      t = t.trim_start();
    }
    if at_end {
      t = t.trim_end();
    }
    if !t.trim().is_empty() {
      items.push(format!("\"{t}\""));
    }
    text.clear();
  }
  let mut items: Vec<String> = Vec::new();
  let mut text = String::new();
  let mut i = 0;
  while i < inner.len() {
    if inner[i] == BOX_SEP {
      flush_text(&mut text, &mut items, false);
      // A box item runs through its head and the bracket pair that closes it.
      let start = i + 1;
      let mut j = start;
      let mut depth = 0usize;
      let mut in_str = false;
      while j < inner.len() {
        match inner[j] {
          // A nested group is one argument of the box, whatever brackets
          // it holds: a `\(]\)` base is a typeset bracket, not the end of
          // the box's own argument list.
          BOX_OPEN if !in_str => {
            if let Some(close) = matching_box_close(inner, j) {
              j = close + 1;
              continue;
            }
          }
          '"' => in_str = !in_str,
          '[' if !in_str => depth += 1,
          ']' if !in_str => {
            depth = depth.saturating_sub(1);
            if depth == 0 {
              j += 1;
              break;
            }
          }
          _ => {}
        }
        j += 1;
      }
      items.push(inner[start..j].iter().collect());
      i = j;
    } else {
      text.push(inner[i]);
      i += 1;
    }
  }
  flush_text(&mut text, &mut items, true);
  if items.len() < 2 {
    return inner.to_vec();
  }
  format!("{BOX_SEP}RowBox[{{{}}}]", items.join(", "))
    .chars()
    .collect()
}

/// The index of the marker closing the inline box segment
/// (`BOX_START BOX_OPEN BOX_SEP … BOX_CLOSE`) that starts at `start`, or
/// `None` when no such segment starts there.
pub fn inline_box_segment_end(chars: &[char], start: usize) -> Option<usize> {
  if chars.get(start) == Some(&BOX_START)
    && chars.get(start + 1) == Some(&BOX_OPEN)
    && chars.get(start + 2) == Some(&BOX_SEP)
  {
    matching_box_close(chars, start + 1)
  } else {
    None
  }
}

/// Index of the `BOX_CLOSE` that balances the `BOX_OPEN` at `open`, or None
/// when the segment is unterminated.
pub(crate) fn matching_box_close(chars: &[char], open: usize) -> Option<usize> {
  let mut depth = 0usize;
  for (offset, c) in chars[open..].iter().enumerate() {
    match *c {
      BOX_OPEN => depth += 1,
      BOX_CLOSE => {
        depth -= 1;
        if depth == 0 {
          return Some(open + offset);
        }
      }
      _ => {}
    }
  }
  None
}

/// Whether the content of a `\(…\)` group is nothing but words separated by
/// spaces — no nested box code, brackets, quotes or backslashes — and so
/// reads as literal text. A minus sign set off by plain (unescaped) spaces
/// (`\(1 - a\)`) is the infix operator of a typeset difference, not a
/// hyphen joining words, so such a group stays an expression.
fn is_spaced_plain_text(chars: &[char]) -> bool {
  if has_spaced_minus_operator(chars) {
    return false;
  }
  let text = unescape_box_spaces(chars);
  text.chars().any(char::is_whitespace)
    && text.chars().any(char::is_alphanumeric)
    && text.chars().all(|c| {
      c.is_alphanumeric() || c.is_whitespace() || "'.,:;!?-".contains(c)
    })
}

/// Whether a `-` in the raw group text stands alone between two spaces
/// that are token separators rather than linear-syntax escaped spaces
/// (`\ `), as in `1 - a`.
fn has_spaced_minus_operator(chars: &[char]) -> bool {
  (1..chars.len().saturating_sub(1)).any(|i| {
    chars[i] == '-'
      && chars[i - 1] == ' '
      && chars[i + 1] == ' '
      && (i < 2 || chars[i - 2] != '\\')
  })
}

/// Whether a text atom is an infix operator set off by spaces from what
/// sits beside it (` + 4`, ` = `, `- 1 `): padding at an edge and an
/// operator sign, with nothing but digits, letters and spaces besides.
fn is_padded_operator_text(chars: &[char]) -> bool {
  let padded = chars.first().is_some_and(|c| *c == ' ')
    || chars.last().is_some_and(|c| *c == ' ');
  padded
    && chars.iter().any(|c| "+-=<>*/×·±−≤≥≠".contains(*c))
    && chars.iter().all(|c| {
      c.is_alphanumeric()
        || *c == ' '
        || *c == '.'
        || "+-=<>*/×·±−≤≥≠".contains(*c)
    })
}

/// The text of a box group with each linear-syntax escaped space (`\ `)
/// turned into the plain space it stands for. Grouping markers of nested
/// plain-text groups (`\(2, \(-2\)\)`) are dropped: they only delimit text.
fn unescape_box_spaces(chars: &[char]) -> String {
  chars
    .iter()
    .filter(|c| **c != BOX_OPEN && **c != BOX_CLOSE)
    .collect::<String>()
    .replace("\\ ", " ")
}

/// Whether a group sits alone in an argument slot of box source: `out` (the
/// source written so far) ends at a `[` or `,` and `rest` (what follows the
/// group) starts at a `,` or `]`.
fn is_box_argument_slot(out: &str, rest: &[char]) -> bool {
  let opens = matches!(out.trim_end().chars().last(), Some('[' | ','));
  let closes =
    matches!(rest.iter().find(|c| !c.is_whitespace()), Some(',' | ']'));
  opens && closes
}

/// Drop the grouping markers inside a box segment and unwrap the quotes
/// around its elements, keeping `\"` and `\\` escapes as literal characters.
///
/// A box segment spells a list of boxes `List[…]` where displaying it shows
/// `{…}` — the segment is box *source*, and what it displays is the box
/// expression it parses into.
fn strip_box_markup(chars: &[char], keep_punct_quotes: bool) -> String {
  let mut out = String::with_capacity(chars.len());
  // One entry per `[` still open, set for the ones a `List` head opened.
  // Only the box source's own brackets count — a box holding text keeps
  // whatever it says.
  let mut brackets: Vec<bool> = Vec::new();
  let mut in_box_text = false;
  let mut i = 0;
  while i < chars.len() {
    match chars[i] {
      // A group holding only bracket punctuation (`\()\)`, a closing
      // parenthesis typeset on its own) is a text atom, not box source:
      // stripped bare it would unbalance the surrounding box expression,
      // so it keeps quotes.
      BOX_OPEN
        if !in_box_text
          && let Some(close) = matching_box_close(chars, i)
          && close > i + 1
          && chars[i + 1..close].iter().all(|c| "()[]{},".contains(*c)) =>
      {
        out.push('"');
        out.extend(&chars[i + 1..close]);
        out.push('"');
        i = close + 1;
        continue;
      }
      // An empty group (`\(\)`, the script slot left blank in
      // `SubscriptBox[\(S\), \(\)]`) is an empty text atom: stripped
      // bare, the missing argument would be read as `Null`.
      BOX_OPEN
        if !in_box_text
          && matching_box_close(chars, i) == Some(i + 1)
          && is_box_argument_slot(&out, &chars[i + 2..]) =>
      {
        out.push_str("\"\"");
        i += 2;
        continue;
      }
      // A group holding only spaces (`\(\ \)`, the blank base a
      // `SuperscriptBox` hangs a prefix script on) is a space token, not
      // nothing: stripped bare, the box would lose its base and the gap
      // it typesets.
      BOX_OPEN
        if !in_box_text
          && let Some(close) = matching_box_close(chars, i)
          && close > i + 1
          && chars[i + 1..close].iter().all(|&c| c == ' ') =>
      {
        out.push_str("\" \"");
        i = close + 1;
        continue;
      }
      // A group of plain words (`\(my\ height\)`) is text, not an
      // expression: stripped bare, the gap between the words would parse as
      // a product (`my*height`).
      BOX_OPEN
        if !in_box_text
          && let Some(close) = matching_box_close(chars, i)
          && is_spaced_plain_text(&chars[i + 1..close]) =>
      {
        out.push('"');
        out.push_str(&unescape_box_spaces(&chars[i + 1..close]));
        out.push('"');
        i = close + 1;
        continue;
      }
      BOX_OPEN | BOX_CLOSE | BOX_SEP | BOX_START => {}
      // A quoted atom made only of bracket punctuation (`"("` in
      // `RowBox[{"sin", "(", "x", ")"}]`) keeps its quotes, like the
      // `\()\)` group above: bare, its brackets and commas would be read as
      // the surrounding box source's own structure. A quoted blank (`" "`
      // in `RowBox[{"a", " ", "x"}]`, the gap of a typeset product) keeps
      // its quotes for the same reason as the `\(\ \)` group above. So does
      // an operator set off by spaces next to a box (` + 4` after the
      // `SuperscriptBox` in `\(\*SuperscriptBox[…] + 4\)`): bare, the
      // padding would be lost and `+ 4` read as the number `+4`.
      '"'
        if keep_punct_quotes
          && !in_box_text
          && let Some(len) = chars[i + 1..].iter().position(|&c| c == '"')
          && len > 0
          && (chars[i + 1..i + 1 + len]
            .iter()
            .all(|c| "()[]{},".contains(*c))
            || chars[i + 1..i + 1 + len].iter().all(|&c| c == ' ')
            || is_padded_operator_text(&chars[i + 1..i + 1 + len])) =>
      {
        out.extend(&chars[i..i + len + 2]);
        i += len + 2;
        continue;
      }
      '"' => in_box_text = !in_box_text,
      '\\' if matches!(chars.get(i + 1), Some('"' | '\\')) => {
        out.push(chars[i + 1]);
        i += 2;
        continue;
      }
      'L'
        if !in_box_text
          && chars[i..].starts_with(&['L', 'i', 's', 't', '['])
          && !chars[..i].last().is_some_and(|c| c.is_alphanumeric()) =>
      {
        brackets.push(true);
        out.push('{');
        i += 5;
        continue;
      }
      '[' if !in_box_text => {
        brackets.push(false);
        out.push('[');
      }
      ']' if !in_box_text => out.push(if brackets.pop().unwrap_or(false) {
        '}'
      } else {
        ']'
      }),
      c => out.push(c),
    }
    i += 1;
  }
  out
}

/// Convert a Wolfram expression to its StandardForm box representation.
/// Returns a string using private-use Unicode box markers internally.
/// In InputForm these render as `\!\(\*RowBox[{"..."}]\)`;
/// in OutputForm they render as `DisplayForm[RowBox[{...}]]`.
pub fn expr_to_box_form(expr: &Expr) -> String {
  let box_str = expr_to_boxes(expr);
  // If the result is NOT already a box (RowBox, FractionBox, etc.), wrap in RowBox
  if box_str.contains("Box[") {
    format!("{BOX_START}{BOX_OPEN}{BOX_SEP}{box_str}{BOX_CLOSE}")
  } else {
    format!("{BOX_START}{BOX_OPEN}{BOX_SEP}RowBox[{{{box_str}}}]{BOX_CLOSE}")
  }
}

/// Convert an expression to its box form representation.
/// All atoms are string-quoted to match Wolfram's box format.
pub fn expr_to_boxes(expr: &Expr) -> String {
  match expr {
    // Simple atoms — all quoted in box form
    Expr::Integer(n) => format!("\"{n}\""),
    Expr::BigInteger(n) => format!("\"{n}\""),
    Expr::Real(f) => format!("\"{}\"", crate::syntax::format_real(*f)),
    Expr::String(s) => {
      format!("\"\\\"{}\\\"\"", escape_box_text(s))
    }
    Expr::Identifier(name) | Expr::Constant(name) => format!("\"{name}\""),

    // Unary minus
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      format!("RowBox[{{\"-\", {}}}]", expr_to_boxes(operand))
    }

    // Binary operators
    Expr::BinaryOp { op, left, right } => match op {
      BinaryOperator::Plus => {
        format!(
          "RowBox[{{{}, \"+\", {}}}]",
          expr_to_boxes(left),
          expr_to_boxes(right)
        )
      }
      BinaryOperator::Minus => {
        format!(
          "RowBox[{{{}, \"-\", {}}}]",
          expr_to_boxes(left),
          expr_to_boxes(right)
        )
      }
      BinaryOperator::Times => {
        format!(
          "RowBox[{{{}, \" \", {}}}]",
          expr_to_boxes(left),
          expr_to_boxes(right)
        )
      }
      BinaryOperator::Divide => {
        format!(
          "FractionBox[{}, {}]",
          expr_to_boxes(left),
          expr_to_boxes(right)
        )
      }
      BinaryOperator::Power => {
        if let Some(sqrt_arg) = crate::functions::is_sqrt(expr) {
          return format!("SqrtBox[{}]", expr_to_boxes(sqrt_arg));
        }
        format!(
          "SuperscriptBox[{}, {}]",
          expr_to_boxes(left),
          expr_to_boxes(right)
        )
      }
      _ => {
        let op_str = match op {
          BinaryOperator::And => "&&",
          BinaryOperator::Or => "||",
          BinaryOperator::StringJoin => "<>",
          BinaryOperator::Alternatives => "|",
          _ => "?",
        };
        format!(
          "RowBox[{{{}, \"{}\", {}}}]",
          expr_to_boxes(left),
          op_str,
          expr_to_boxes(right)
        )
      }
    },

    // Lists
    Expr::List(items) => {
      let mut parts = vec!["\"{\"".to_string()];
      if !items.is_empty() {
        let inner: Vec<String> = items.iter().map(expr_to_boxes).collect();
        parts.push(format!("RowBox[{{{}}}]", inner.join(", \",\", ")));
      }
      parts.push("\"}\"".to_string());
      format!("RowBox[{{{}}}]", parts.join(", "))
    }

    // Function calls
    Expr::FunctionCall { name, args } => box_function_call(name, args),

    // Fallback
    _ => expr_to_output(expr),
  }
}

/// Escape `s` for the box-source layer, where a box is delimited by `"` and
/// a literal newline would break the source across lines.
fn escape_box_text(s: &str) -> String {
  s.replace('\\', "\\\\")
    .replace('"', "\\\"")
    .replace('\n', "\\n")
}

/// The boxes for `-term` when `term` is negative, so a `Plus` can join it
/// with a `-` instead of `+ -`. `None` when the term is not negative.
fn negated_term_boxes(arg: &Expr) -> Option<String> {
  match arg {
    Expr::Integer(n) if *n < 0 => Some(format!("\"{}\"", -n)),
    Expr::Real(f) if *f < 0.0 => {
      Some(format!("\"{}\"", crate::syntax::format_real(-f)))
    }
    Expr::FunctionCall { name, args } if name == "Times" && args.len() >= 2 => {
      let positive_first = match &args[0] {
        Expr::Integer(-1) => None,
        Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-n)),
        Expr::Real(f) if *f < 0.0 => Some(Expr::Real(-f)),
        _ => return None,
      };
      let rest: Vec<Expr> = positive_first
        .into_iter()
        .chain(args[1..].iter().cloned())
        .collect();
      Some(if rest.len() == 1 {
        expr_to_boxes(&rest[0])
      } else {
        box_function_call("Times", &rest)
      })
    }
    _ => None,
  }
}

fn box_function_call(name: &str, args: &[Expr]) -> String {
  match name {
    // `Infix[{a, b}, "+"]` is the row `a + b`; a string operator contributes
    // its text rather than a quoted literal.
    "Infix"
      if args.len() <= 2
        && let Some(layout) = crate::syntax::infix_layout(args) =>
    {
      let quoted = |s: &str| format!("\"{}\"", escape_box_text(s));
      let separator: Vec<String> = match &layout.operator {
        crate::syntax::InfixOperator::Head(head) => {
          vec![
            quoted(" "),
            quoted("~"),
            quoted(head),
            quoted("~"),
            quoted(" "),
          ]
        }
        crate::syntax::InfixOperator::Given(Expr::String(s)) => vec![quoted(s)],
        crate::syntax::InfixOperator::Given(op) => vec![expr_to_boxes(op)],
      };
      let mut parts = Vec::new();
      for (i, operand) in layout.operands.iter().enumerate() {
        if i > 0 {
          parts.extend(separator.iter().cloned());
        }
        parts.push(expr_to_boxes(operand));
      }
      format!("RowBox[{{{}}}]", parts.join(", "))
    }
    // `Row` typesets through one of the FrontEnd's row templates rather than
    // as a function call — the parts are laid out side by side, and the
    // separator (when there is one) travels with them inside the template.
    "Row"
      if (1..=2).contains(&args.len()) && matches!(args[0], Expr::List(_)) =>
    {
      let Expr::List(items) = &args[0] else {
        unreachable!("guarded by the match arm")
      };
      let parts = items.iter().map(expr_to_boxes);
      let (template, elements): (&str, Vec<String>) = match args.get(1) {
        // A string separator is carried twice: first as the text it draws,
        // then as the string literal it was written as.
        Some(sep @ Expr::String(text)) => (
          "RowWithSeparators",
          [format!("\"{}\"", escape_box_text(text)), expr_to_boxes(sep)]
            .into_iter()
            .chain(parts)
            .collect(),
        ),
        // Any other separator is a box of its own, and the template's name
        // loses its plural.
        Some(sep) => (
          "RowWithSeparator",
          std::iter::once(expr_to_boxes(sep)).chain(parts).collect(),
        ),
        None => ("RowDefault", parts.collect()),
      };
      format!("TemplateBox[List[{}], \"{template}\"]", elements.join(", "))
    }

    // ScientificForm / EngineeringForm typeset as `mantissa × 10^exp`; the
    // plain-number cases fall through to the generic call rendering.
    "ScientificForm" | "EngineeringForm"
      if (1..=2).contains(&args.len())
        && matches!(
          args.get(1),
          None | Some(Expr::Integer(1..) | Expr::List(_))
        ) =>
    {
      match exponent_form_parts(name, &args[0], args.get(1)) {
        Some((mantissa, Some(exp))) => format!(
          "RowBox[{{\"{mantissa}\", \"×\", SuperscriptBox[\"10\", \"{exp}\"]}}]"
        ),
        Some((mantissa, None)) => format!("\"{mantissa}\""),
        None => expr_to_boxes(&args[0]),
      }
    }

    // Rational → FractionBox
    "Rational" if args.len() == 2 => {
      format!(
        "FractionBox[{}, {}]",
        expr_to_boxes(&args[0]),
        expr_to_boxes(&args[1])
      )
    }

    // Power → SuperscriptBox
    "Power" if args.len() == 2 => {
      // Power[x, Rational[1, 2]] → SqrtBox
      if let Expr::FunctionCall { name: rn, args: ra } = &args[1]
        && rn == "Rational"
        && ra.len() == 2
        && matches!(&ra[0], Expr::Integer(1))
        && matches!(&ra[1], Expr::Integer(2))
      {
        return format!("SqrtBox[{}]", expr_to_boxes(&args[0]));
      }
      format!(
        "SuperscriptBox[{}, {}]",
        expr_to_boxes(&args[0]),
        expr_to_boxes(&args[1])
      )
    }

    // Sqrt → SqrtBox
    "Sqrt" if args.len() == 1 => {
      format!("SqrtBox[{}]", expr_to_boxes(&args[0]))
    }

    // Plus → RowBox with + separators
    "Plus" if !args.is_empty() => {
      let mut parts = Vec::new();
      parts.push(expr_to_boxes(&args[0]));
      for arg in args.iter().skip(1) {
        // A term with a negative leading coefficient joins with `-` and
        // loses the sign, so `Plus[-5, Times[-5, x]]` reads `-5 - 5 x`
        // rather than `-5 + -5 x`. A coefficient of exactly -1 disappears
        // entirely (`-x`, not `-1 x`).
        if let Some(positive) = negated_term_boxes(arg) {
          parts.push("\"-\"".to_string());
          parts.push(positive);
        } else {
          parts.push("\"+\"".to_string());
          parts.push(expr_to_boxes(arg));
        }
      }
      format!("RowBox[{{{}}}]", parts.join(", "))
    }

    // Times → RowBox with space separators, or FractionBox for fractions
    "Times" if args.len() >= 2 => {
      // Leading -1
      if matches!(&args[0], Expr::Integer(-1)) {
        if args.len() == 2 {
          return format!("RowBox[{{\"-\", {}}}]", expr_to_boxes(&args[1]));
        }
        let rest = box_function_call("Times", &args[1..]);
        return format!("RowBox[{{\"-\", {rest}}}]");
      }
      // Check for fraction form: Times[..., Power[den, -1]]
      let full_expr = unevaluated("Times", args);
      let (num, den) =
        crate::functions::polynomial_ast::together::extract_num_den(&full_expr);
      if !matches!(&den, Expr::Integer(1)) {
        return format!(
          "FractionBox[{}, {}]",
          expr_to_boxes(&num),
          expr_to_boxes(&den)
        );
      }
      let parts: Vec<String> = args.iter().map(expr_to_boxes).collect();
      format!("RowBox[{{{}}}]", parts.join(", \" \", "))
    }

    // `HoldForm[expr]` draws exactly as `expr` does — real Wolfram's
    // `MakeBoxes[HoldForm[expr], _]` is `TagBox[MakeBoxes[expr, _],
    // HoldForm]` — so it must not fall to the generic function-application
    // case below, which would box it as the literal text `HoldForm[…]`.
    // That literal text is what a Demonstration's `TraditionalForm[
    // HoldForm[f[t]]]` plot label boxed to before this case existed: once
    // embedded in a `FormBox[…, TraditionalForm]` box-escape and read back
    // (as Woxi Studio's Manipulate widget does with its body every frame),
    // the reader had no function call left to typeset traditionally, only
    // the flattened text.
    "HoldForm" | "HoldCompleteForm" if args.len() == 1 => {
      format!("TagBox[{}, {name}]", expr_to_boxes(&args[0]))
    }

    // `PolynomialForm[p, opts]` sets `p` in standard order unless
    // `TraditionalOrder -> True` asks for the descending one, tagged with
    // the wrapper: `TagBox[…, PolynomialForm[#1, TraditionalOrder -> True] &]`.
    "PolynomialForm"
      if !args.is_empty()
        && args[1..].iter().all(|a| matches!(a, Expr::Rule { .. })) =>
    {
      use crate::evaluator::dispatch::complex_and_special as forms;
      let body = if forms::polynomial_form_order(&args[1..]) == Some(true) {
        forms::tf_descending_sum(&args[0])
          .map_or_else(|| expr_to_boxes(&args[0]), |sum| expr_to_boxes(&sum))
      } else {
        expr_to_boxes(&args[0])
      };
      let tag = forms::polynomial_form_tag(&args[1..]);
      format!(
        "TagBox[{body}, {}]",
        crate::syntax::expr_to_input_form(&tag)
      )
    }

    // Default: function application
    _ => {
      let args_boxes: Vec<String> = args.iter().map(expr_to_boxes).collect();
      format!(
        "RowBox[{{\"{}[\", {}, \"]\"}}]",
        name,
        args_boxes.join(", \",\", ")
      )
    }
  }
}

/// Format a StringForm expression by substituting placeholders.
/// `template` is the format string, `values` are the arguments to substitute.
/// `` `` `` placeholders are replaced sequentially, `` `n` `` with the nth argument.
/// Out-of-range indices leave the placeholder literal in the output and
/// emit a StringForm::sfr warning, matching wolframscript.
pub(crate) fn format_string_form(template: &str, values: &[Expr]) -> String {
  format_string_form_with(template, values, expr_to_output)
}

/// Fill a message's template slots — the same `` `` `` / `` `n` ``
/// placeholders `StringForm` uses, which is what a message text is.
///
/// A slot with no argument to fill it stays literal *and stays quiet*: the
/// message being reported is the news, and `StringForm::sfr` on top of it
/// would only describe the template.
///
/// Each value is laid out in 2D OutputForm, as wolframscript prints message
/// arguments: `Message[f::x, 1/2]` sets the fraction's numerator and
/// denominator above and below the message line.
/// `prefix` (the `sym::tag: ` head) is laid out on the same baseline.
pub(crate) fn format_message_template(
  prefix: &str,
  template: &str,
  values: &[Expr],
) -> String {
  let mut pieces = vec![MessagePiece::Text(prefix.to_string())];
  pieces.extend(slot_pieces(template, values, false));
  crate::syntax::format_message_pieces(&pieces)
}

/// `format_string_form`, rendering each substituted value with `fmt` instead
/// of always using `OutputForm` text. A graphic's `PlotLabel ->
/// StringForm["…", args]` typesets its arguments the same as everything
/// else in the label (so `NumberForm`/`Power`/etc. render properly), unlike
/// `Print`/`ToString`'s plain OutputForm text.
pub(crate) fn format_string_form_with(
  template: &str,
  values: &[Expr],
  fmt: impl Fn(&Expr) -> String,
) -> String {
  format_slots(template, values, fmt, true)
}

/// `ToString` of a `StringForm`: the template's literal runs and the values
/// its slots pick (each rendered with `render`) side by side. When one of
/// them spans several lines they are laid out as blocks on a common
/// baseline, as OutputForm does: `StringForm["a`1`b\nc", 1/2]` sets the
/// fraction around the line and indents `c` to the column `b` starts in.
fn format_string_form_laid_out(
  template: &str,
  values: &[Expr],
  render: impl Fn(&Expr) -> String,
) -> String {
  let pieces: Vec<MessagePiece> = slot_pieces(template, values, true)
    .into_iter()
    .map(|piece| match piece {
      MessagePiece::Expr(e) => {
        let text = render(e);
        if text.contains('\n') {
          MessagePiece::Expr(e)
        } else {
          MessagePiece::Text(text)
        }
      }
      text @ MessagePiece::Text(_) => text,
    })
    .collect();
  let multi_line = pieces.iter().any(|p| match p {
    MessagePiece::Text(t) => t.contains('\n'),
    MessagePiece::Expr(_) => true,
  });
  if multi_line {
    crate::syntax::lay_out_pieces(&pieces)
  } else {
    pieces
      .into_iter()
      .map(|p| match p {
        MessagePiece::Text(t) => t,
        MessagePiece::Expr(_) => unreachable!(),
      })
      .collect()
  }
}

/// The parts a `StringForm` typesets: its template's literal runs as strings
/// and, between them, the values its slots pick — the items of the `Row`
/// the filled template reads as. Empty literal runs are left out.
pub(crate) fn string_form_parts(template: &str, values: &[Expr]) -> Vec<Expr> {
  slot_pieces(template, values, false)
    .into_iter()
    .filter_map(|piece| match piece {
      MessagePiece::Text(t) if t.is_empty() => None,
      MessagePiece::Text(t) => Some(Expr::String(t)),
      MessagePiece::Expr(e) => Some(e.clone()),
    })
    .collect()
}

/// Substitute `` `` `` / `` `n` `` slots, warning with `StringForm::sfr` on
/// an out-of-range one only when `warn` is set.
fn format_slots(
  template: &str,
  values: &[Expr],
  fmt: impl Fn(&Expr) -> String,
  warn: bool,
) -> String {
  slot_pieces(template, values, warn)
    .iter()
    .map(|piece| match piece {
      MessagePiece::Text(t) => t.clone(),
      MessagePiece::Expr(e) => fmt(e),
    })
    .collect()
}

/// Split a template into its literal text and the values its slots pick.
fn slot_pieces<'a>(
  template: &str,
  values: &'a [Expr],
  warn: bool,
) -> Vec<MessagePiece<'a>> {
  let mut pieces: Vec<MessagePiece<'a>> = Vec::new();
  let mut result = String::new();
  let mut push_value = |result: &mut String, value: &'a Expr| {
    pieces.push(MessagePiece::Text(std::mem::take(result)));
    pieces.push(MessagePiece::Expr(value));
  };
  let chars: Vec<char> = template.chars().collect();
  let len = chars.len();
  let mut i = 0;
  // Last slot consumed by any placeholder (`` or `n`). The next `` picks
  // up at last_index + 1. Starts at 0 so the first `` pulls arg 1.
  let mut last_index: i64 = 0;

  while i < len {
    if chars[i] == '`' {
      // Check for `` (sequential placeholder)
      if i + 1 < len && chars[i + 1] == '`' {
        let idx = last_index + 1;
        if idx >= 1 && (idx as usize) <= values.len() {
          push_value(&mut result, &values[(idx - 1) as usize]);
        } else {
          // Out of range — keep the `` literal and warn.
          result.push('`');
          result.push('`');
          if warn {
            crate::emit_message(&crate::syntax::lay_out_quoted(
              format!(
                "StringForm::sfr: Item {} requested in \"{}\" out of \
                 range; {} items available.",
                idx,
                template,
                values.len()
              ),
              template,
            ));
          }
        }
        last_index = idx;
        i += 2;
        continue;
      }
      // Check for `n` or `-n` (indexed placeholder; negative indices are
      // always out-of-range and emit StringForm::sfr).
      let num_start = i + 1;
      let mut end = num_start;
      if end < len && chars[end] == '-' {
        end += 1;
      }
      let digits_start = end;
      while end < len && chars[end].is_ascii_digit() {
        end += 1;
      }
      if end > digits_start && end < len && chars[end] == '`' {
        let signed: i64 = chars[num_start..end]
          .iter()
          .collect::<String>()
          .parse()
          .unwrap_or(0);
        if signed >= 1 && (signed as usize) <= values.len() {
          let idx = signed as usize;
          push_value(&mut result, &values[idx - 1]);
        } else {
          // Out of range — keep the `n` placeholder literal and warn.
          result.push('`');
          result.extend(chars[num_start..end].iter());
          result.push('`');
          if warn {
            crate::emit_message(&crate::syntax::lay_out_quoted(
              format!(
                "StringForm::sfr: Item {} requested in \"{}\" out of \
                 range; {} items available.",
                signed,
                template,
                values.len()
              ),
              template,
            ));
          }
        }
        // Numbered placeholders also update last_index so the next `` is
        // relative to the most recent numbered reference.
        last_index = signed;
        i = end + 1;
        continue;
      }
    }
    result.push(chars[i]);
    i += 1;
  }
  pieces.push(MessagePiece::Text(result));
  pieces
}

/// The value of option `name` among a template's trailing option rules.
fn template_option<'a>(opts: &'a [Expr], name: &str) -> Option<&'a Expr> {
  opts.iter().rev().find_map(|o| match o {
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(n) if n == name) => {
      Some(replacement.as_ref())
    }
    _ => None,
  })
}

/// Apply `f` to `x` and evaluate.
fn apply_and_evaluate(f: &Expr, x: Expr) -> Result<Expr, InterpreterError> {
  crate::evaluator::evaluate_expr_to_expr(
    &crate::evaluator::pattern_matching::rebuild_call_with_head(
      f.clone(),
      vec![x],
    ),
  )
}

/// ToExpression[s] / ToExpression[s, form] / ToExpression[s, form, h]
/// - Parse and evaluate `s` as code. `form` (InputForm, StandardForm, ...)
///   is accepted but the parser is the same regardless.
/// - With `h`, apply `h` to the evaluated expression before returning.
pub fn to_expression_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  to_expression_ast_as(args, "ToExpression")
}

/// `to_expression_ast` with the symbol that owns the `sntxi` / `sntx` syntax
/// messages made explicit. `Input[]` reuses the whole parse-and-evaluate
/// path but reports syntax problems as `Syntax::…`, the way the reader does.
pub fn to_expression_ast_as(
  args: &[Expr],
  message_symbol: &str,
) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "ToExpression expects 1 to 3 arguments".into(),
    ));
  }
  // The interpretation format is InputForm or a box form.
  if args.len() >= 2
    && !matches!(&args[1], Expr::Identifier(f) if matches!(
      f.as_str(),
      "InputForm" | "StandardForm" | "TraditionalForm" | "TeXForm"
        | "MathMLForm"
    ))
  {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{message_symbol}::interpfmt: "),
      &args[1],
      " is not a valid interpretation format. Valid interpretation formats \
       include InputForm and any member of $BoxForms.",
    ));
    return Ok(unevaluated("ToExpression", args));
  }
  // Only a string can be read in InputForm.
  if args.len() >= 2
    && !matches!(&args[0], Expr::String(_))
    && matches!(&args[1], Expr::Identifier(f) if f == "InputForm")
  {
    crate::emit_message(&format!(
      "{message_symbol}::notstr: The format type InputForm is valid only for \
       string input."
    ));
    return Ok(unevaluated("ToExpression", args));
  }
  // Wrappers around boxes read as the boxes they hold: `BoxData[b]` and
  // `StyleBox[b, …]` as `b`, `TagBox[b, f]` as `f[b]`.
  if let Expr::FunctionCall { name, args: inner } = &args[0]
    && !inner.is_empty()
    && matches!(name.as_str(), "BoxData" | "StyleBox" | "TagBox")
  {
    let mut unwrapped = args.to_vec();
    unwrapped[0] = inner[0].clone();
    let value = to_expression_ast_as(&unwrapped, message_symbol)?;
    return match (name.as_str(), inner.get(1)) {
      ("TagBox", Some(tag)) if args.len() < 3 => {
        crate::evaluator::evaluate_expr_to_expr(
          &crate::evaluator::pattern_matching::rebuild_call_with_head(
            tag.clone(),
            vec![value],
          ),
        )
      }
      _ => Ok(value),
    };
  }
  // A compound expression that is no box is not input at all.
  let is_box = matches!(&args[0], Expr::FunctionCall { name, .. }
    if name.ends_with("Box"));
  let atomic = matches!(
    crate::evaluator::evaluate_function_call_ast(
      "AtomQ",
      std::slice::from_ref(&args[0])
    ),
    Ok(Expr::Identifier(ref t)) if t == "True"
  );
  if !is_box && !atomic {
    use crate::syntax::MessagePiece;
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      MessagePiece::Text(format!("{message_symbol}::notstrbox: ")),
      MessagePiece::Expr(&args[0]),
      MessagePiece::Text(
        " is not a string or a box. ToExpression can only interpret strings \
         or boxes as Wolfram Language input."
          .to_string(),
      ),
    ]));
    return Ok(fail_expr());
  }
  // ToExpression[InterpretationBox[boxes, expr]] returns the interpreted
  // expression directly (the second argument), evaluated. This matches
  // wolframscript: `ToExpression[InterpretationBox["Four", 4]]` → 4.
  if let Expr::FunctionCall {
    name,
    args: ib_args,
  } = &args[0]
    && name == "InterpretationBox"
    && ib_args.len() == 2
  {
    let interpreted = crate::evaluator::evaluate_expr_to_expr(&ib_args[1])?;
    if args.len() == 3 {
      let wrapped = crate::evaluator::pattern_matching::rebuild_call_with_head(
        args[2].clone(),
        vec![interpreted],
      );
      return crate::evaluator::evaluate_expr_to_expr(&wrapped);
    }
    return Ok(interpreted);
  }
  // An image's typeset boxes read back as the `Image` they show. The
  // pixel data is taken as it is, never written out as text: a raster
  // read from a notebook holds a `NumericArray`, whose text form is only
  // a summary of its dimensions.
  if let Some(image) = image_box_to_expr(&args[0]) {
    let image = match args.get(2) {
      Some(h) => crate::evaluator::pattern_matching::rebuild_call_with_head(
        h.clone(),
        vec![image],
      ),
      None => image,
    };
    return crate::evaluator::evaluate_expr_to_expr(&image);
  }
  // ToExpression[GraphicsBox[…]] reads the drawing boxes back as the
  // `Graphics` they typeset (CircleBox → Circle, LineBox → Line, …), and
  // a `Graphics3DBox` as its `Graphics3D` (SphereBox → Sphere, …).
  if let Some(text) = graphics_box_to_input(&args[0]) {
    let mut text_args = vec![Expr::String(text)];
    if let Some(h) = args.get(2) {
      text_args.push(Expr::Identifier("InputForm".to_string()));
      text_args.push(h.clone());
    }
    return to_expression_ast_as(&text_args, message_symbol);
  }
  // Typesetting boxes (SqrtBox["x"], SuperscriptBox["x", "3"], RowBox[…])
  // read as the input text they stand for.
  if matches!(&args[0], Expr::FunctionCall { name, .. } if box_input_head(name))
    && let Some(text) = boxes_to_input(&args[0])
  {
    let mut text_args = vec![Expr::String(text)];
    if let Some(h) = args.get(2) {
      text_args.push(Expr::Identifier("InputForm".to_string()));
      text_args.push(h.clone());
    }
    return to_expression_ast_as(&text_args, message_symbol);
  }
  let s = expr_to_str(&args[0]);
  // Empty (or whitespace-only) input is Null, not a value.
  if s.trim().is_empty() {
    return Ok(null_expr());
  }
  // The input is parsed once and the statements reused below; a long data
  // literal costs far more to parse than to evaluate.
  let statements = parse_program_statements(&s);
  // Syntactically invalid input yields $Failed with a Wolfram syntax message
  // (sntxi/sntx), rather than leaking the internal parser error.
  if let Some(msg) =
    to_expression_syntax_error(&s, message_symbol, statements.is_some())
  {
    // (A string without an end fails without a message.)
    if !msg.is_empty() {
      crate::emit_message(&msg);
    }
    return Ok(fail_expr());
  }
  // Three-argument form ToExpression[str, form, h]: wrap the *parsed but
  // unevaluated* expression with head `h`, then evaluate `h[parsed]`. This
  // lets a holding head keep its argument unevaluated — e.g.
  // ToExpression["1+1", InputForm, Hold] is Hold[1 + 1], not Hold[2].
  if args.len() == 3 {
    // The parse is read like any other input: its symbols resolve against
    // the contexts open now (`MakeExpression["Int[u]"]` with `Rubi\`` on
    // `$ContextPath` names `Rubi\`Int`, not a fresh `Global\`Int`).
    let parsed = crate::evaluator::contexts::rewrite(&match statements {
      Some(statements) => statements_to_expr(statements),
      None => parse_program_to_expr(&s)?,
    });
    // The head need not be a symbol: WLX wraps its interpolations with
    // `FakeHold @* ToString`, and `Composition[…][parsed]` is a call of a
    // compound head, not of a symbol spelled `"FakeHold @* ToString"`.
    let wrapped = crate::evaluator::pattern_matching::rebuild_call_with_head(
      args[2].clone(),
      vec![parsed],
    );
    return crate::evaluator::evaluate_expr_to_expr(&wrapped);
  }
  // Multi-statement input (e.g. "2\n3" or "2; 3") evaluates each statement
  // in order and returns the last result, matching Wolfram semantics.
  match statements {
    Some(statements) => {
      let mut last = null_expr();
      let mut index = 0;
      while index < statements.len() {
        // Text turned into an expression is read now, so its symbols
        // resolve against the contexts open now.
        let expr = crate::evaluator::contexts::rewrite(&statements[index]);
        index += 1;
        match crate::evaluator::evaluate_expr_to_expr(&expr) {
          Ok(value) => last = value,
          Err(InterpreterError::GotoSignal(tag)) => {
            match crate::evaluator::find_label_index(&statements, &tag) {
              Some(label) => index = label + 1,
              None => return Err(InterpreterError::GotoSignal(tag)),
            }
          }
          Err(e) => return Err(e),
        }
      }
      Ok(last)
    }
    None => parse_and_evaluate_program(&s),
  }
}

/// Box heads `boxes_to_input` reads.
pub(crate) fn box_input_head(name: &str) -> bool {
  matches!(
    name,
    "RowBox"
      | "SqrtBox"
      | "RadicalBox"
      | "FractionBox"
      | "SuperscriptBox"
      | "SubscriptBox"
      | "SubsuperscriptBox"
      | "OverscriptBox"
      | "UnderscriptBox"
      | "UnderoverscriptBox"
  )
}

/// The input text a box expression stands for: `SqrtBox["x"]` is
/// `Sqrt[(x)]`, `SuperscriptBox["x", "3"]` is `Power[(x),(3)]`, and a
/// `RowBox` joins its parts. `None` for a box this does not read.
/// The unevaluated `Image[data, type, opts…]` that the typeset boxes of an
/// image stand for: `GraphicsBox[TagBox[RasterBox[data, rect, …],
/// BoxForm`ImageTag[type, opts…], …], …]`. `None` for any other box.
fn image_box_to_expr(e: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name != "GraphicsBox" {
    return None;
  }
  let Some(Expr::FunctionCall {
    name: tag_head,
    args: tag_args,
  }) = args.first()
  else {
    return None;
  };
  if tag_head != "TagBox" {
    return None;
  }
  let (image_type, image_opts) =
    tag_args.iter().skip(1).find_map(|t| match t {
      Expr::FunctionCall { name, args } if name == "BoxForm`ImageTag" => {
        args.split_first()
      }
      _ => None,
    })?;
  let Some(Expr::FunctionCall {
    name: raster_head,
    args: raster_args,
  }) = tag_args.first()
  else {
    return None;
  };
  if raster_head != "RasterBox" {
    return None;
  }
  let mut data = raster_args.first()?.clone();
  // An image is typeset with its rectangle's y axis flipped
  // (`{{0, h}, {w, 0}}`), so its rows are stored top to bottom as `Image`
  // reads them; a rectangle the usual way up stores them bottom to top.
  let corner_y = |c: &Expr| match c {
    Expr::List(p) if p.len() == 2 => {
      crate::functions::graphics::expr_to_f64(&p[1])
    }
    _ => None,
  };
  if let Some(Expr::List(corners)) = raster_args.get(1)
    && corners.len() == 2
    && let (Some(y0), Some(y1)) = (corner_y(&corners[0]), corner_y(&corners[1]))
    && y0 < y1
  {
    data = Expr::FunctionCall {
      name: "Reverse".into(),
      args: vec![data].into(),
    };
  }
  // The raster is always interleaved (`{h, w, c}`); under the tag's
  // `Interleaving -> False` the constructor reads channels first.
  let channel_first = image_opts.iter().any(|o| {
    matches!(o, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(k) if k == "Interleaving")
        && matches!(replacement.as_ref(), Expr::Identifier(v) if v == "False"))
  });
  if channel_first {
    let rank3 = match &data {
      Expr::List(rows) => matches!(rows.first(),
        Some(Expr::List(cols)) if matches!(cols.first(), Some(Expr::List(_)))),
      _ => true,
    };
    if rank3 {
      data = Expr::FunctionCall {
        name: "Transpose".into(),
        args: vec![
          data,
          Expr::List(
            vec![Expr::Integer(2), Expr::Integer(3), Expr::Integer(1)].into(),
          ),
        ]
        .into(),
      };
    }
  }
  let mut image_args = vec![data, image_type.clone()];
  image_args.extend(
    image_opts
      .iter()
      .filter(|o| matches!(o, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
      .cloned(),
  );
  Some(Expr::FunctionCall {
    name: "Image".into(),
    args: image_args.into(),
  })
}

/// The input text of a `GraphicsBox[…]`/`Graphics3DBox[…]`: the
/// `Graphics`/`Graphics3D` expression its drawing boxes typeset.
fn graphics_box_to_input(e: &Expr) -> Option<String> {
  match e {
    Expr::FunctionCall { name, .. }
      if name == "GraphicsBox" || name == "Graphics3DBox" =>
    {
      // InputForm, not OutputForm: an OutputForm `NumericArray[<208,360,3>,
      // …]` (the payload of a decompressed `RasterBox`) or an unquoted
      // option string would not parse back.
      Some(crate::notebook::box_source_to_graphics_expr(
        &crate::syntax::expr_to_input_form(e),
      ))
    }
    _ => None,
  }
}

/// Joins the input text of a `RowBox`'s elements. Each element is a token
/// of its own, so two that would run together into one name (`"#"` next to
/// `SuperscriptBox[…]`, `"x"` next to `"2"`) are kept apart by a space:
/// the juxtaposition is a product, not the slot `#Power` or the symbol `x2`.
fn join_row_box_tokens(parts: &[String]) -> String {
  let word_end = |c: char| c.is_alphanumeric() || matches!(c, '$' | '#' | '`');
  let word_start = |c: char| c.is_alphanumeric() || matches!(c, '$' | '`');
  let mut out = String::new();
  for part in parts {
    if out.chars().next_back().is_some_and(word_end)
      && part.chars().next().is_some_and(word_start)
    {
      out.push(' ');
    }
    out.push_str(part);
  }
  out
}

pub(crate) fn boxes_to_input(e: &Expr) -> Option<String> {
  // A picture typed into an input line (`x = <picture>` stores it as
  // `RowBox[{"x", "=", Graphics3DBox[…]}]`) reads as the graphics it shows.
  if let Some(text) = graphics_box_to_input(e) {
    return Some(format!("({text})"));
  }
  let Expr::FunctionCall { name, args } = e else {
    return match e {
      Expr::String(s) => Some(s.clone()),
      // A number or symbol standing in a box (`RowBox[{"g", "[", 1,
      // "]"}]`) is itself, as in wolframscript.
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::Identifier(_) => {
        Some(format!("({})", crate::syntax::expr_to_input_form(e)))
      }
      _ => None,
    };
  };
  let parts: Vec<String> = match name.as_str() {
    "RowBox" => {
      let [Expr::List(items)] = args.as_slice() else {
        return None;
      };
      let parts = items
        .iter()
        .map(boxes_to_input)
        .collect::<Option<Vec<_>>>()?;
      return Some(join_row_box_tokens(&parts));
    }
    // Styling inside a row (a bold word, a comment set in a plain font)
    // reads as the boxes it styles; the style options are no input.
    "StyleBox" => return boxes_to_input(args.first()?),
    // `TemplateBox[{}, "Reals"]` is the domain ℝ stands for.
    "TemplateBox"
      if let [Expr::List(slots), Expr::String(domain), ..] =
        args.as_slice()
        && slots.is_empty()
        && crate::functions::graphics::number_domain_glyph(domain)
          .is_some() =>
    {
      return Some(domain.clone());
    }
    _ => args
      .iter()
      .map(boxes_to_input)
      .collect::<Option<Vec<_>>>()?,
  };
  let call = |head: &str, ps: &[String]| {
    format!(
      "{head}[{}]",
      ps.iter()
        .map(|p| format!("({p})"))
        .collect::<Vec<_>>()
        .join(",")
    )
  };
  Some(match (name.as_str(), parts.as_slice()) {
    ("SqrtBox", [_]) => call("Sqrt", &parts),
    ("RadicalBox", [a, n]) => format!("Power[({a}),1/({n})]"),
    ("FractionBox", [a, b]) => format!("(({a})/({b}))"),
    ("SuperscriptBox", [_, _]) => call("Power", &parts),
    ("SubscriptBox", [_, _]) => call("Subscript", &parts),
    ("SubsuperscriptBox", [a, b, c]) => {
      format!("Power[Subscript[({a}),({b})],({c})]")
    }
    ("OverscriptBox", [_, _]) => call("Overscript", &parts),
    ("UnderscriptBox", [_, _]) => call("Underscript", &parts),
    ("UnderoverscriptBox", [_, _, _]) => call("Underoverscript", &parts),
    _ => return None,
  })
}

/// Parse `src` as a Wolfram program and return the (unevaluated) expression
/// for its single top-level statement. Multiple `;`-separated statements
/// become a `CompoundExpression`. Used by the three-argument ToExpression
/// form so a holding head receives the unevaluated parse.
pub(crate) fn parse_program_to_expr(
  src: &str,
) -> Result<Expr, InterpreterError> {
  match parse_program_statements(src) {
    Some(statements) => Ok(statements_to_expr(statements)),
    None => crate::syntax::string_to_expr(&normalize_line_ends(src)),
  }
}

/// `src` with `\r\n` and lone `\r` line ends read as `\n`.
fn normalize_line_ends(src: &str) -> String {
  if src.contains('\r') {
    src.replace("\r\n", "\n").replace('\r', "\n")
  } else {
    src.to_string()
  }
}

/// The unevaluated top-level statements of `src` when the program grammar
/// accepts it and it has at least one. A trailing `;` ends an empty
/// statement, so the program is a `CompoundExpression` whose last part is
/// `Null` — `ToExpression["a := 1;", InputForm, Hold]` is `Hold[a := 1; ]`,
/// not `Hold[a := 1]`. WLX reads a `.wlx` file statement by statement this
/// way and matches on the trailing `Null` to find the names to localize.
fn parse_program_statements(src: &str) -> Option<Vec<Expr>> {
  use crate::Rule;
  let normalized = normalize_line_ends(src);
  let preprocessed = crate::normalize_source(&normalized);
  let program = crate::parse(&preprocessed).ok()?.next()?;
  if program.as_rule() != Rule::Program {
    return None;
  }
  // Every alternative of the grammar's `Statement` rule must be kept, not
  // just `Expression`. A definition whose left side carries a pattern
  // (`f[x_] := …`) parses as `FunctionDefinition`.
  let mut exprs: Vec<Expr> = program
    .into_inner()
    .filter(|node| crate::is_statement_rule(node.as_rule()))
    .map(crate::syntax::read_expr)
    .collect();
  if exprs.is_empty() {
    return None;
  }
  if without_trailing_comments(&normalized).ends_with(';') {
    exprs.push(null_expr());
  }
  Some(exprs)
}

/// `src` without blanks and comments at its end (`x = 3; (* note *)`).
fn without_trailing_comments(src: &str) -> &str {
  let mut rest = src.trim_end();
  while rest.ends_with("*)") {
    let mut depth = 0;
    let bytes = rest.as_bytes();
    let mut i = bytes.len();
    let start = loop {
      if i < 2 {
        return rest;
      }
      match &bytes[i - 2..i] {
        b"*)" => depth += 1,
        b"(*" => depth -= 1,
        _ => {
          i -= 1;
          continue;
        }
      }
      i -= 2;
      if depth == 0 {
        break i;
      }
    };
    rest = rest[..start].trim_end();
  }
  rest
}

/// One statement as itself; several as their `CompoundExpression`.
fn statements_to_expr(mut statements: Vec<Expr>) -> Expr {
  if statements.len() == 1 {
    statements.pop().unwrap()
  } else {
    call("CompoundExpression", statements)
  }
}

/// If `src` is not syntactically valid Wolfram input, return the message
/// `ToExpression` emits for it: `sntxi` for an incomplete expression (the
/// parse failed at end of input) or `sntx` for invalid syntax elsewhere.
/// Returns `None` when the input parses — it may still fail at evaluation
/// time, which is handled by the normal evaluation path.
/// `program_parsed` says the program grammar already accepted `src`.
fn to_expression_syntax_error(
  src: &str,
  symbol: &str,
  program_parsed: bool,
) -> Option<String> {
  use crate::Rule;
  let normalized = normalize_line_ends(src);
  let preprocessed = crate::insert_statement_separators(normalized.trim());
  // A `\!\(\*boxes\)` escape is read along with the source around it, so box
  // source the reader rejects is a syntax error even though the grammar
  // happily takes the escape as a token.
  if let Some(escape) = crate::syntax::double_escaped_box_escape(&normalized) {
    return Some(crate::syntax::lay_out_quoted(
      format!("{symbol}::sntx: Invalid syntax in or before \"{escape}\"."),
      &escape,
    ));
  }
  for text in codes_in_strings(&normalized) {
    crate::emit_message(text);
  }
  let misplaced = scan_for_syntax_error(&normalized);
  if let Some(ScannedError::Code(text)) = misplaced {
    return Some(text.to_string());
  }
  // (The reader reports the digits themselves.)
  if let Some(ScannedError::Number(end)) = misplaced {
    return Some(invalid_syntax_message(symbol, &normalized, end));
  }
  // The program grammar accepts it -> syntactically valid.
  if program_parsed {
    return None;
  }
  if let Ok(mut pairs) = crate::parse(&preprocessed)
    && pairs.next().is_some_and(|p| p.as_rule() == Rule::Program)
  {
    return None;
  }
  // The single-expression fallback accepts it -> valid.
  if crate::syntax::string_to_expr(&normalized).is_ok() {
    return None;
  }
  match misplaced {
    Some(ScannedError::Token(end)) => {
      return Some(invalid_syntax_message(symbol, &normalized, end));
    }
    Some(ScannedError::OpenString) => return Some(String::new()),
    Some(ScannedError::OpenBracket) => {
      return Some(format!(
        "{symbol}::sntxi: Incomplete expression; more input is needed."
      ));
    }
    _ => {}
  }
  // A bracket is no message tag: `a::(x)`.
  if let Some(end) = bracket_as_tag(&normalized) {
    return Some(invalid_syntax_message(symbol, &normalized, end));
  }
  // Both paths failed: classify the parse error by where it occurred.
  let offset = match crate::parse(&preprocessed) {
    Err(e) => {
      use pest::error::InputLocation;
      match e.location {
        InputLocation::Pos(p) => p,
        InputLocation::Span((s, _)) => s,
      }
    }
    Ok(_) => return None,
  };
  if offset >= preprocessed.trim_end().len() {
    Some(format!(
      "{symbol}::sntxi: Incomplete expression; more input is needed."
    ))
  } else {
    let bytes = preprocessed.as_bytes();
    let mut start = offset;
    while bytes.get(start).is_some_and(u8::is_ascii_whitespace) {
      start += 1;
    }
    const OPERATORS: [&str; 30] = [
      "//.", "//@", "@@@", "===", "=!=", "^:=", "...", "/@", "@@", "//", "/.",
      "/;", "->", ":>", ":=", "^=", "==", "!=", "<=", ">=", "&&", "||", "<>",
      "~~", "/*", "@*", "+=", "-=", "..", ";;",
    ];
    let rest = &preprocessed[start..];
    let width = OPERATORS
      .iter()
      .find(|op| rest.starts_with(**op))
      .map(|op| op.len())
      .or_else(|| rest.chars().next().map(char::len_utf8))
      .unwrap_or(0);
    Some(invalid_syntax_message(symbol, &preprocessed, start + width))
  }
}

/// The position after the first `(` or `{` that stands where the tag of a
/// message should, outside of strings.
fn bracket_as_tag(src: &str) -> Option<usize> {
  let bytes = src.as_bytes();
  let (mut inside, mut i) = (false, 0);
  while i < bytes.len() {
    match bytes[i] {
      b'"' => inside = !inside,
      b'\\' => i += 1,
      b':' if !inside && bytes.get(i + 1) == Some(&b':') => {
        i += 2;
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
          i += 1;
        }
        if matches!(bytes.get(i), Some(b'(' | b'{')) {
          return Some(i + 1);
        }
        continue;
      }
      _ => {}
    }
    i += 1;
  }
  None
}

/// What a look at the brackets, strings and numbers of a source finds wrong.
enum ScannedError {
  /// A token out of place, by the position after it.
  Token(usize),
  /// A number whose digits do not fit its base, by the position after it.
  Number(usize),
  /// A character given by too few digits, with its message.
  Code(&'static str),
  OpenString,
  OpenBracket,
}

/// The message for a character code at the start of `src` (after the
/// backslash) with too few digits: `\:6`.
fn short_character_code(src: &[u8]) -> Option<&'static str> {
  let (digits, text) = match src.first()? {
    b':' => (
      4,
      "Syntax::snthex: 4 hexadecimal digits are required after \\: to \
       construct a 16-bit character.",
    ),
    b'.' => (
      2,
      "Syntax::sntoct2: 2 hexadecimal digits are required after \\. to \
       construct an 8-bit character.",
    ),
    _ => return None,
  };
  let given = src[1..]
    .iter()
    .take(digits)
    .take_while(|b| b.is_ascii_hexdigit())
    .count();
  (given < digits).then_some(text)
}

/// The messages for the character codes with too few digits in the strings
/// of `src`, where they stay as they are written.
fn codes_in_strings(src: &str) -> Vec<&'static str> {
  let bytes = src.as_bytes();
  let (mut inside, mut i, mut found) = (false, 0, Vec::new());
  while i < bytes.len() {
    match bytes[i] {
      b'"' => inside = !inside,
      b'\\' => {
        i += 1;
        if inside {
          found.extend(short_character_code(&bytes[i.min(bytes.len())..]));
        }
      }
      _ => {}
    }
    i += 1;
  }
  found
}

/// Whether `src` has a number with digits its base does not have.
pub(crate) fn has_invalid_number(src: &str) -> bool {
  matches!(scan_for_syntax_error(src), Some(ScannedError::Number(_)))
}

/// The first bracket, comma or number in `src` that cannot be where it is.
fn scan_for_syntax_error(src: &str) -> Option<ScannedError> {
  let bytes = src.as_bytes();
  let mut open: Vec<u8> = Vec::new();
  let mut i = 0;
  while i < bytes.len() {
    match bytes[i] {
      b'"' => {
        i += 1;
        while i < bytes.len() && bytes[i] != b'"' {
          i += if bytes[i] == b'\\' { 2 } else { 1 };
        }
        if i >= bytes.len() {
          return Some(ScannedError::OpenString);
        }
      }
      b'(' if bytes.get(i + 1) == Some(&b'*') => {
        let mut depth = 1;
        i += 2;
        while i < bytes.len() && depth > 0 {
          match (bytes[i], bytes.get(i + 1)) {
            (b'(', Some(b'*')) => {
              depth += 1;
              i += 2;
            }
            (b'*', Some(b')')) => {
              depth -= 1;
              i += 2;
            }
            _ => i += 1,
          }
        }
        continue;
      }
      // (Linear syntax and named characters have brackets of their own.)
      b'\\' => {
        i += 1;
        if let Some(text) = short_character_code(&bytes[i.min(bytes.len())..]) {
          return Some(ScannedError::Code(text));
        }
        if bytes.get(i) == Some(&b'[') {
          while i < bytes.len() && bytes[i] != b']' {
            i += 1;
          }
        }
      }
      b'<' if bytes.get(i + 1) == Some(&b'|') => {
        open.push(b'|');
        i += 1;
      }
      b'|' if bytes.get(i + 1) == Some(&b'>') && open.last() == Some(&b'|') => {
        open.pop();
        i += 1;
      }
      bracket @ (b'(' | b'[' | b'{') => open.push(bracket),
      bracket @ (b')' | b']' | b'}') => {
        let matching = match bracket {
          b')' => b'(',
          b']' => b'[',
          _ => b'{',
        };
        if open.pop() != Some(matching) {
          return Some(ScannedError::Token(i + 1));
        }
      }
      b',' if open.last() == Some(&b'(') => {
        return Some(ScannedError::Token(i + 1));
      }
      digit
        if digit.is_ascii_digit()
          && (i == 0
            || !(bytes[i - 1].is_ascii_alphanumeric()
              || matches!(bytes[i - 1], b'.' | b'$' | b'`'))) =>
      {
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
          i += 1;
        }
        if bytes[i..].starts_with(b"^^") {
          let base = src[start..i].parse::<u32>().unwrap_or(u32::MAX);
          i += 2;
          let digits = i;
          while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.')
          {
            i += 1;
          }
          if i > digits
            && (!(2..=36).contains(&base)
              || !src[digits..i].chars().all(|c| c == '.' || c.is_digit(base)))
          {
            return Some(ScannedError::Number(i));
          }
        }
        continue;
      }
      _ => {}
    }
    i += 1;
  }
  (!open.is_empty()).then_some(ScannedError::OpenBracket)
}

/// `sntx` with the line of `src` the error is in, and a mark below the
/// character at `end`, where the offending token is over.
fn invalid_syntax_message(symbol: &str, src: &str, end: usize) -> String {
  let end = end.min(src.len());
  let start = src[..end].rfind('\n').map_or(0, |at| at + 1);
  let stop = src[end..].find('\n').map_or(src.len(), |at| end + at);
  let line = src[start..stop].trim_start();
  let before = line.len() - (stop - end);
  let mut line = line.trim_end().to_string();
  let lead = format!("{symbol}::sntx: Invalid syntax in or before \"");
  let column = src[stop - (stop - end) - before..end].chars().count();
  while line.chars().count() <= column {
    line.push(' ');
  }
  let indent = " ".repeat(lead.chars().count() + column);
  format!("{lead}{line}\".\n{indent}^")
}

/// Parse `src` as a Wolfram program and evaluate every top-level
/// Expression statement in order, returning the last result.
/// Falls back to `string_to_expr` + evaluate for inputs the parser treats as
/// a single expression.
fn parse_and_evaluate_program(src: &str) -> Result<Expr, InterpreterError> {
  use crate::Rule;
  let normalized = if src.contains('\r') {
    src.replace("\r\n", "\n").replace('\r', "\n")
  } else {
    src.to_string()
  };
  // Insert `;` at top-level newline boundaries so the grammar treats
  // lines as distinct statements instead of implicit multiplication.
  let preprocessed = crate::insert_statement_separators(normalized.trim());
  if let Ok(mut pairs) = crate::parse(&preprocessed)
    && let Some(program) = pairs.next()
    && program.as_rule() == Rule::Program
  {
    let mut last: Option<Expr> = None;
    // Every alternative of the grammar's `Statement` rule must be handled,
    // not just `Expression`. A definition whose left side carries a pattern
    // (`f[x_] := …`) parses as `FunctionDefinition`, and skipping that node
    // silently threw the definition away.
    for node in program.into_inner() {
      if crate::is_statement_rule(node.as_rule()) {
        // Text turned into an expression is read now, so its symbols
        // resolve against the contexts open now.
        let expr =
          crate::evaluator::contexts::rewrite(&crate::syntax::read_expr(node));
        last = Some(crate::evaluator::evaluate_expr_to_expr(&expr)?);
      }
    }
    if let Some(v) = last {
      return Ok(v);
    }
  }
  // Fallback path for inputs the program grammar rejected.
  let parsed = crate::evaluator::contexts::rewrite(
    &crate::syntax::string_to_expr(&normalized)?,
  );
  crate::evaluator::evaluate_expr_to_expr(&parsed)
}

/// StringPadLeft[s, n] or StringPadLeft[s, n, pad] - pad string on left
/// Outcome of the one-argument `StringPad{Left,Right}[{s1, …}]` form.
enum PadOneArg {
  /// Pad every string to the longest one's length; delegate to the 2-arg form
  /// with these arguments.
  Rewrite(Vec<Expr>),
  /// An empty list pads to itself.
  Empty,
  /// The argument is not a list of strings (`::strlist`).
  Invalid,
}

/// Classify the single argument of `StringPad{Left,Right}[arg]`.
fn string_pad_one_arg(args: &[Expr]) -> PadOneArg {
  let [Expr::List(items)] = args else {
    return PadOneArg::Invalid;
  };
  if items.is_empty() {
    return PadOneArg::Empty;
  }
  if !items.iter().all(|e| matches!(e, Expr::String(_))) {
    return PadOneArg::Invalid;
  }
  let max_len = items
    .iter()
    .filter_map(|e| match e {
      Expr::String(s) => Some(s.chars().count()),
      _ => None,
    })
    .max()
    .unwrap_or(0);
  PadOneArg::Rewrite(vec![args[0].clone(), Expr::Integer(max_len as i128)])
}

/// Emit `<name>::strlist` for a one-argument call whose argument is not a list
/// of strings, and return the unevaluated call.
fn string_pad_strlist(name: &str, args: &[Expr]) -> Expr {
  let call = unevaluated(name, args);
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{name}::strlist: List of strings expected at position 1 in "),
    &call,
    ".",
  ));
  call
}

/// Validate the length argument (position 2) of StringPadLeft/StringPadRight:
/// it must be a non-negative machine integer. On failure, emits the ::intnm
/// message and returns the unevaluated call (matching wolframscript) rather
/// than raising an error.
fn string_pad_length(name: &str, args: &[Expr]) -> Result<usize, Expr> {
  match &args[1] {
    Expr::Integer(n) if *n >= 0 => Ok(*n as usize),
    _ => {
      let call = unevaluated(name, args);
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!(
          "{name}::intnm: Non-negative machine-sized integer expected at position 2 in "
        ),
        &call,
        ".",
      ));
      Err(call)
    }
  }
}

pub fn string_pad_left_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // StringPadLeft[{s1, …}] pads each string to the longest one's length.
  if args.len() == 1 {
    return match string_pad_one_arg(args) {
      PadOneArg::Rewrite(rewritten) => string_pad_left_ast(&rewritten),
      PadOneArg::Empty => Ok(Expr::List(vec![].into())),
      PadOneArg::Invalid => Ok(string_pad_strlist("StringPadLeft", args)),
    };
  }
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "StringPadLeft expects 2 or 3 arguments".into(),
    ));
  }

  // The padding (3rd argument) must be a non-empty string. Wolfram emits
  // StringPadLeft::stringnz and returns the call unevaluated for anything
  // else (empty string, a number, a list), even when the result would be a
  // pure truncation, so validate before threading or padding.
  // (An invalid length is reported first.)
  if args.len() == 3
    && let Err(call) = string_pad_length("StringPadLeft", args)
  {
    return Ok(call);
  }
  if args.len() == 3 && !matches!(&args[2], Expr::String(p) if !p.is_empty()) {
    let call = unevaluated("StringPadLeft", args);
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("StringPadLeft::stringnz: String of non-zero length expected at position 3 in ".to_string()),
crate::syntax::MessagePiece::Expr(&call),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
    return Ok(call);
  }

  // The length (2nd argument) must be a non-negative integer.
  let target_len = match string_pad_length("StringPadLeft", args) {
    Ok(n) => n,
    Err(call) => return Ok(call),
  };

  // Thread over list of strings in the first argument.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|s| {
        let mut call = vec![s.clone()];
        call.extend(args[1..].iter().cloned());
        string_pad_left_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  let s = expr_to_str(&args[0]);
  let pad_str = if args.len() == 3 {
    expr_to_str(&args[2])
  } else {
    " ".to_string()
  };

  let char_count = s.chars().count();
  if char_count >= target_len {
    Ok(Expr::String(
      s.chars().skip(char_count - target_len).collect(),
    ))
  } else {
    // Wolfram fills entire target with right-aligned repeating pad,
    // then overlays the original string at the right end
    let pad_len = pad_str.chars().count();
    let offset = (pad_len - (target_len % pad_len)) % pad_len;
    let pad_needed = target_len - char_count;
    let padding: String = pad_str
      .chars()
      .cycle()
      .skip(offset)
      .take(pad_needed)
      .collect();
    Ok(Expr::String(format!("{padding}{s}")))
  }
}

/// StringPadRight[s, n] or StringPadRight[s, n, pad] - pad string on right
pub fn string_pad_right_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // StringPadRight[{s1, …}] pads each string to the longest one's length.
  if args.len() == 1 {
    return match string_pad_one_arg(args) {
      PadOneArg::Rewrite(rewritten) => string_pad_right_ast(&rewritten),
      PadOneArg::Empty => Ok(Expr::List(vec![].into())),
      PadOneArg::Invalid => Ok(string_pad_strlist("StringPadRight", args)),
    };
  }
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "StringPadRight expects 2 or 3 arguments".into(),
    ));
  }

  // The padding (3rd argument) must be a non-empty string. Wolfram emits
  // StringPadRight::stringnz and returns the call unevaluated for anything
  // else (empty string, a number, a list), even when the result would be a
  // pure truncation, so validate before threading or padding.
  // (An invalid length is reported first.)
  if args.len() == 3
    && let Err(call) = string_pad_length("StringPadRight", args)
  {
    return Ok(call);
  }
  if args.len() == 3 && !matches!(&args[2], Expr::String(p) if !p.is_empty()) {
    let call = unevaluated("StringPadRight", args);
    crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("StringPadRight::stringnz: String of non-zero length expected at position 3 in ".to_string()),
crate::syntax::MessagePiece::Expr(&call),
crate::syntax::MessagePiece::Text(".".to_string()),
]));
    return Ok(call);
  }

  // The length (2nd argument) must be a non-negative integer.
  let target_len = match string_pad_length("StringPadRight", args) {
    Ok(n) => n,
    Err(call) => return Ok(call),
  };

  // Thread over list of strings in the first argument.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|s| {
        let mut call = vec![s.clone()];
        call.extend(args[1..].iter().cloned());
        string_pad_right_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  let s = expr_to_str(&args[0]);
  let pad_str = if args.len() == 3 {
    expr_to_str(&args[2])
  } else {
    " ".to_string()
  };

  let char_count = s.chars().count();
  if char_count >= target_len {
    Ok(Expr::String(s.chars().take(target_len).collect()))
  } else {
    // Wolfram fills entire target with left-aligned repeating pad,
    // then overlays the original string at the left end
    let pad_len = pad_str.chars().count();
    let offset = char_count % pad_len;
    let pad_needed = target_len - char_count;
    let padding: String = pad_str
      .chars()
      .cycle()
      .skip(offset)
      .take(pad_needed)
      .collect();
    Ok(Expr::String(format!("{s}{padding}")))
  }
}

/// InsertLinebreaks[s] / InsertLinebreaks[s, n] — wrap `s` so each line is at
/// most `n` characters (default 78). Greedy word wrap: words are kept whole
/// where they fit, packed onto a line separated by single spaces; a word longer
/// than `n` is hard-broken every `n` characters. Line breaks already in `s`
/// are kept, each line wrapped on its own. The number of characters is
/// counted by Unicode code point.
pub fn insert_linebreaks_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("InsertLinebreaks", args));
  if args.is_empty() || args.len() > 2 {
    return unevaluated();
  }
  let s = match &args[0] {
    Expr::String(s) => s.clone(),
    _ => return unevaluated(),
  };
  // The width must be a positive integer; wolframscript leaves the call
  // unevaluated (with an ::intp message) otherwise.
  let n = match args.get(1) {
    None => 78usize,
    // A width past usize is wider than any string.
    Some(Expr::Integer(n)) if *n > 0 => {
      usize::try_from(*n).unwrap_or(usize::MAX)
    }
    Some(Expr::BigInteger(n)) if n.sign() == num_bigint::Sign::Plus => {
      usize::MAX
    }
    Some(_) => return unevaluated(),
  };

  let mut lines: Vec<String> = Vec::new();
  let mut current = String::new();
  let mut line_has_word = false;

  // Place a single (space-delimited) word, hard-breaking it when it does not
  // fit on an empty line.
  fn place_word(
    word: &str,
    n: usize,
    lines: &mut Vec<String>,
    current: &mut String,
    line_has_word: &mut bool,
  ) {
    if *line_has_word {
      let need = current.chars().count() + 1 + word.chars().count();
      if need <= n {
        current.push(' ');
        current.push_str(word);
        return;
      }
      // Does not fit: finish the current line and retry on a fresh one.
      lines.push(std::mem::take(current));
      *line_has_word = false;
    }
    // Empty line: hard-break any prefix that exceeds the width.
    let mut rest: String = word.to_string();
    while rest.chars().count() > n {
      let head: String = rest.chars().take(n).collect();
      lines.push(head);
      rest = rest.chars().skip(n).collect();
    }
    *current = rest;
    *line_has_word = true;
  }

  // A line break already in the string ends its line: each line is wrapped
  // on its own, so a line that fits is kept whole.
  for (i, line) in s.split('\n').enumerate() {
    if i > 0 {
      lines.push(std::mem::take(&mut current));
      line_has_word = false;
    }
    for word in line.split(' ') {
      place_word(word, n, &mut lines, &mut current, &mut line_has_word);
    }
  }
  lines.push(current);
  Ok(Expr::String(lines.join("\n")))
}

/// StringCount[s, sub] - count occurrences of substring or pattern
pub fn string_count_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "StringCount expects at least 2 arguments".into(),
    ));
  }

  // Thread over list of strings in the first argument, preserving any options.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|s| {
        let mut call = vec![s.clone()];
        call.extend(args[1..].iter().cloned());
        string_count_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  let s = expr_to_str(&args[0]);
  let ignore_case = has_ignore_case_option(args);
  let mode = parse_overlaps_option(&args[2..], Overlaps::No);
  let overlaps = mode.overlapping();

  // The empty pattern matches at every character boundary:
  // StringCount["ab", ""] = 3, StringCount["", ""] = 1
  // (wolframscript-verified; differential fuzzer, seed
  // 8863040114037283151).
  if matches!(&args[1], Expr::String(sub) if sub.is_empty()) {
    return Ok(Expr::Integer(s.chars().count() as i128 + 1));
  }

  // A conditional pattern (`patt /; test`) needs per-match evaluation of the
  // test; delegate to StringCases (which handles it) and count the matches.
  if let Expr::FunctionCall { name, .. } = &args[1]
    && name == "Condition"
  {
    let cases = string_cases_ast(args)?;
    if let Expr::List(items) = &cases {
      return Ok(Expr::Integer(items.len() as i128));
    }
  }

  // Try regex-based pattern first (handles RegularExpression, string patterns,
  // lists-of-patterns as alternatives, etc.)
  if let Some((pat, constraints)) =
    string_pattern_regex_source(&args[1], ignore_case)
  {
    let count = if mode == Overlaps::All {
      all_overlap_spans(&pat, &constraints, &s)?.len()
    } else {
      let re = compile_regex(&pat).map_err(|e| {
        InterpreterError::EvaluationError(format!(
          "Invalid string pattern: {e}"
        ))
      })?;
      find_spans_with_empty(&re, &constraints, &s, overlaps).len()
    };
    return Ok(Expr::Integer(count as i128));
  }

  // Fallback to plain string matching.
  let sub = expr_to_str(&args[1]);
  if sub.is_empty() {
    // The empty pattern matches at every character boundary:
    // StringCount["ab", ""] = 3, StringCount["", ""] = 1
    // (wolframscript-verified; differential fuzzer, seed
    // 8863040114037283151).
    return Ok(Expr::Integer(s.chars().count() as i128 + 1));
  }
  let (hay, needle) = if ignore_case {
    (s.to_lowercase(), sub.to_lowercase())
  } else {
    (s.clone(), sub.clone())
  };
  let count = if overlaps {
    count_overlapping_substring(&hay, &needle)
  } else {
    hay.matches(&needle).count()
  };
  Ok(Expr::Integer(count as i128))
}

/// Count overlapping occurrences of `needle` in `hay` — one per start position
/// (in chars) where `needle` occurs.
fn count_overlapping_substring(hay: &str, needle: &str) -> usize {
  if needle.is_empty() {
    return 0;
  }
  let mut count = 0;
  for (i, _) in hay.char_indices() {
    if hay[i..].starts_with(needle) {
      count += 1;
    }
  }
  count
}

/// StringFreeQ[s, sub] - check if string does NOT contain substring or pattern
/// StringFreeQ[s, sub, IgnoreCase -> True] - case-insensitive
pub fn string_free_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "StringFreeQ expects 2 or 3 arguments".into(),
    ));
  }

  // Thread over a list of strings in the first argument (matches wolframscript).
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|s| {
        let mut call = vec![s.clone()];
        call.extend(args[1..].iter().cloned());
        string_free_q_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }

  let s = expr_to_str(&args[0]);
  let ignore_case = has_ignore_case_option(args);

  // No string is free of the empty pattern: StringFreeQ["", ""] is False
  // (wolframscript-verified).
  if matches!(&args[1], Expr::String(sub) if sub.is_empty()) {
    return Ok(bool_expr(false));
  }

  // Try regex-based pattern first
  if let Some(compiled) = compile_string_pattern(&args[1], ignore_case) {
    let (re, constraints) = compiled?;
    let present =
      !find_constraint_spans(&re, &constraints, &s, false).is_empty();
    return Ok(bool_expr(!present));
  }

  let sub = expr_to_str(&args[1]);
  let contains = if ignore_case {
    s.to_lowercase().contains(&sub.to_lowercase())
  } else {
    s.contains(&sub)
  };
  Ok(bool_expr(!contains))
}

/// `$CharacterEncoding::charcode` for an encoding that is no name.
pub fn check_character_encoding(encoding: &Expr) {
  if !matches!(encoding, Expr::String(_))
    && !matches!(encoding, Expr::Identifier(s) if s == "None")
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "$CharacterEncoding::charcode: {} is not a valid character encoding. \
       Possible settings are the names given by $CharacterEncodings or None.",
      &[encoding],
    ));
  }
}

/// ToCharacterCode[s] - converts a string to a list of character codes
pub fn to_character_code_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "ToCharacterCode expects 1 or 2 arguments".into(),
    ));
  }

  // Encoding selector: "UTF8" / "UTF-8" returns the byte sequence for each
  // character; any ASCII-compatible encoding like "ISO8859-1" returns the
  // codepoints directly.
  let encoding = args.get(1).map(|e| match e {
    Expr::String(s) => s.clone(),
    _ => expr_to_string(e),
  });
  let is_utf8 = encoding.as_deref().is_some_and(|e| {
    let e = e.replace('-', "").to_ascii_lowercase();
    e == "utf8"
  });

  if let Some(e) = args.get(1) {
    check_character_encoding(e);
  }

  // A known encoding gives the bytes of each character in it (None for
  // one it lacks); without one the codes are the characters' own.
  let charset = encoding.as_deref().and_then(ByteCharset::from_name);
  let codes_for = |s: &str| -> Vec<Expr> {
    if is_utf8 {
      s.as_bytes()
        .iter()
        .map(|b| Expr::Integer(*b as i128))
        .collect()
    } else if let Some(charset) = charset {
      charset.character_codes(s)
    } else {
      s.chars().map(|c| Expr::Integer(c as i128)).collect()
    }
  };

  // Handle list of strings — all elements must be strings (or lists of
  // strings, handled recursively). Non-string atoms trigger a
  // ToCharacterCode::strse warning and the call returns unevaluated.
  if let Expr::List(items) = &args[0] {
    if !items.iter().all(|i| matches!(i, Expr::String(_))) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "ToCharacterCode::strse: A string or list of strings is \
         expected at position 1 in ",
        &unevaluated("ToCharacterCode", args),
        ".",
      ));
      return Ok(unevaluated("ToCharacterCode", args));
    }
    let mut results = Vec::new();
    for item in items {
      let s = expr_to_str(item);
      results.push(Expr::List(codes_for(&s).into()));
    }
    return Ok(Expr::List(results.into()));
  }
  // Single-argument form: only accept actual strings; everything else
  // returns unevaluated with the strse warning.
  if !matches!(&args[0], Expr::String(_)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ToCharacterCode::strse: A string or list of strings is \
       expected at position 1 in ",
      &unevaluated("ToCharacterCode", args),
      ".",
    ));
    return Ok(unevaluated("ToCharacterCode", args));
  }
  let s = expr_to_str(&args[0]);
  Ok(Expr::List(codes_for(&s).into()))
}

/// FromCharacterCode[n] or FromCharacterCode[{n1, n2, ...}] - converts character codes to a string
pub fn from_character_code_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "FromCharacterCode expects exactly 1 argument".into(),
    ));
  }

  let held = || {
    Ok(Expr::FunctionCall {
      name: "FromCharacterCode".to_string(),
      args: args.to_vec().into(),
    })
  };
  // The character of an integer code; `Err(true)` for an integer that is no
  // character code, `Err(false)` for anything else.
  let char_of = |e: &Expr| -> Result<char, bool> {
    let code = match e {
      Expr::Integer(n) => *n,
      Expr::BigInteger(_) => return Err(true),
      _ => return Err(false),
    };
    u32::try_from(code)
      .ok()
      .and_then(char::from_u32)
      .ok_or(true)
  };
  let not_unicode = |position: usize, list: &Expr| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "FromCharacterCode::notunicode: A character code, which should be a non-negative integer less than 1114112, is expected at position {position} in "
      )),
      crate::syntax::MessagePiece::Expr(list),
      crate::syntax::MessagePiece::Text(".".to_string()),
    ]));
  };

  if let Expr::List(codes) = &args[0]
    && !codes.iter().any(|c| matches!(c, Expr::List(_)))
    && let Some(at) = codes.iter().position(|c| char_of(c).is_err())
  {
    not_unicode(at + 1, &args[0]);
    return Ok(crate::helpers::unevaluated("FromCharacterCode", args));
  }
  match &args[0] {
    single @ (Expr::Integer(_) | Expr::BigInteger(_)) => {
      if let Ok(c) = char_of(single) {
        Ok(Expr::String(c.to_string()))
      } else {
        let machine_non_negative = matches!(single, Expr::Integer(n) if (0..=i64::MAX as i128).contains(n));
        if machine_non_negative {
          not_unicode(1, &Expr::List(vec![single.clone()].into()));
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "FromCharacterCode::intnm: Non-negative machine-sized integer \
           expected at position 1 in FromCharacterCode[",
            single,
            "].",
          ));
        }
        held()
      }
    }
    Expr::List(items) => {
      // Check if this is a list of lists (nested)
      if !items.is_empty() && matches!(&items[0], Expr::List(_)) {
        let mut results = Vec::new();
        for item in items {
          // Inside a list of lists a code that is not an integer at all is
          // reported too.
          if let Expr::List(codes) = item
            && let Some(i) = codes.iter().position(|c| {
              !matches!(c, Expr::Integer(_) | Expr::BigInteger(_))
            })
          {
            not_unicode(i + 1, item);
            return held();
          }
          let sub_result = from_character_code_ast(std::slice::from_ref(item))?;
          if matches!(&sub_result, Expr::FunctionCall { name, .. } if name == "FromCharacterCode")
          {
            return held();
          }
          results.push(sub_result);
        }
        return Ok(Expr::List(results.into()));
      }
      let mut result = String::new();
      for (i, item) in items.iter().enumerate() {
        match char_of(item) {
          Ok(c) => result.push(c),
          Err(true) => {
            not_unicode(i + 1, &args[0]);
            return held();
          }
          Err(false) => return held(),
        }
      }
      Ok(Expr::String(result))
    }
    _ => held(),
  }
}

/// CharacterRange[c1, c2] - generates a list of characters from c1 to c2
pub fn character_range_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "CharacterRange expects exactly 2 arguments".into(),
    ));
  }

  // Both endpoints are character codes (non-negative integers) or both are
  // one-character strings: CharacterRange[97, 99] and
  // CharacterRange["a", "c"] are {"a", "b", "c"}. Anything else is
  // CharacterRange::argtype.
  let code = |e: &Expr| match e {
    Expr::Integer(n) if *n >= 0 => Some(true),
    Expr::BigInteger(n) if n.sign() != Sign::Minus => Some(true),
    Expr::String(s) if s.chars().count() == 1 => Some(false),
    _ => None,
  };
  let kinds = (code(&args[0]), code(&args[1]));
  let (Some(numeric), Some(numeric_end)) = kinds else {
    return Ok(character_range_argtype(args));
  };
  if numeric != numeric_end {
    return Ok(character_range_argtype(args));
  }
  let endpoint = |e: &Expr| -> Option<u32> {
    match e {
      Expr::Integer(n) => u32::try_from(*n).ok(),
      Expr::String(s) => s.chars().next().map(|c| c as u32),
      _ => None,
    }
  };
  match (endpoint(&args[0]), endpoint(&args[1])) {
    (Some(start), Some(end)) if end <= 0x10FFFF => {
      if start > end {
        return Ok(Expr::List(vec![].into()));
      }
      let chars: Vec<Expr> = (start..=end)
        .filter_map(char::from_u32)
        .map(|c| Expr::String(c.to_string()))
        .collect();
      Ok(Expr::List(chars.into()))
    }
    // Codes past Unicode are each FromCharacterCode's to refuse.
    _ => {
      let big = |e: &Expr| match e {
        Expr::Integer(n) => BigInt::from(*n),
        Expr::BigInteger(n) => n.clone(),
        _ => BigInt::from(0),
      };
      let (start, end) = (big(&args[0]), big(&args[1]));
      if start > end {
        return Ok(Expr::List(vec![].into()));
      }
      use num_traits::ToPrimitive;
      let count = (&end - &start + 1u32).to_u128().unwrap_or(u128::MAX);
      crate::evaluator::reserve_memory(
        count.saturating_mul(std::mem::size_of::<Expr>() as u128),
      )?;
      let mut codes = Vec::with_capacity(count as usize);
      let mut code = start;
      while code <= end {
        let n = match code.to_i128() {
          Some(n) => Expr::Integer(n),
          None => Expr::BigInteger(code.clone()),
        };
        codes.push(from_character_code_ast(&[n])?);
        code += 1u32;
      }
      Ok(Expr::List(codes.into()))
    }
  }
}

/// `CharacterRange::argtype`, and the call left unevaluated.
fn character_range_argtype(args: &[Expr]) -> Expr {
  crate::emit_message(&crate::syntax::format_message_pieces(&[
crate::syntax::MessagePiece::Text("CharacterRange::argtype: Arguments ".to_string()),
crate::syntax::MessagePiece::Expr(&args[0]),
crate::syntax::MessagePiece::Text(" and ".to_string()),
crate::syntax::MessagePiece::Expr(&args[1]),
crate::syntax::MessagePiece::Text(" of CharacterRange should be either non-negative integers or one-character strings.".to_string()),
]));
  unevaluated("CharacterRange", args)
}

/// Encode the absolute value of an i128/BigInt-backed integer as a
/// Wolfram-compatible Base64 string. The alphabet (in digit-value order
/// 0..63) is `A-Z`, `a-z`, `0-9`, `+`, `/`; the sign of the input is
/// dropped, matching Wolfram's `IntegerString[n, "Base64"]`.
fn integer_to_base64_string(n: &Expr) -> Result<String, InterpreterError> {
  const ALPHABET: &[u8] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let abs_big = match n {
    Expr::BigInteger(b) => match b.sign() {
      Sign::Minus => -b,
      _ => b.clone(),
    },
    _ => BigInt::from(expr_to_int(n)?.unsigned_abs()),
  };
  if abs_big == BigInt::from(0) {
    return Ok("A".to_string());
  }
  let mut val = abs_big;
  let base = BigInt::from(64);
  let mut digits: Vec<u8> = Vec::new();
  while val > BigInt::from(0) {
    let rem = &val % &base;
    let d = rem
      .to_string()
      .parse::<usize>()
      .expect("remainder fits in usize");
    digits.push(ALPHABET[d]);
    val /= &base;
  }
  digits.reverse();
  Ok(String::from_utf8(digits).expect("ASCII alphabet"))
}

/// `IntegerString[n, "Roman"]`, as wolframscript writes it: the sign is
/// dropped, 0 is `N`, numbers below 5000 are plain (4000 is `MMMM`), and a
/// larger number puts its thousands under a vinculum — an overscript bar,
/// written as the linear box syntax `\!\(\(\"IX\"\)\&_\)` — keeping in the
/// plain tail the thousands that `M`, or `V` under the bar, cannot take
/// over (906915 is overlined CMV, then MCMXV). Bars nest for millions.
fn integer_to_roman_string(n: i128) -> String {
  let groups = roman_groups(n.unsigned_abs());
  let mut out = String::new();
  for (level, text) in groups {
    if level == 0 {
      out.push_str(&text);
      continue;
    }
    // \(\"text\"\)\&_, then \(\( … \)\)\&_ per further bar.
    let mut boxed = format!("{BOX_OPEN}\"{text}\"{BOX_CLOSE}{BOX_OVER}_");
    for _ in 1..level {
      boxed =
        format!("{BOX_OPEN}{BOX_OPEN}{boxed}{BOX_CLOSE}{BOX_CLOSE}{BOX_OVER}_");
    }
    out.push(BOX_START);
    out.push(BOX_OPEN);
    out.push_str(&boxed);
    out.push(BOX_CLOSE);
  }
  out
}

/// The Roman numeral of `n` as (number of bars, text) groups, most
/// significant first.
fn roman_groups(n: u128) -> Vec<(usize, String)> {
  if n == 0 {
    return vec![(0, "N".to_string())];
  }
  if n < 5000 {
    return vec![(0, plain_roman(n))];
  }
  let thousands_digit = (n / 1000) % 10;
  let kept_thousands = match thousands_digit {
    0..=4 => thousands_digit,
    5..=8 => thousands_digit - 5,
    _ => 0,
  };
  let tail = n % 1000 + kept_thousands * 1000;
  let mut groups: Vec<(usize, String)> = roman_groups((n - tail) / 1000)
    .into_iter()
    .map(|(level, text)| (level + 1, text))
    .collect();
  if tail > 0 {
    groups.push((0, plain_roman(tail)));
  }
  groups
}

/// The subtractive form, with as many `M`s as the thousands need.
fn plain_roman(mut n: u128) -> String {
  let table: &[(u128, &str)] = &[
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
  ];
  let mut out = String::new();
  for (v, s) in table {
    while n >= *v {
      out.push_str(s);
      n -= *v;
    }
  }
  out
}

/// IntegerString[n] or IntegerString[n, base] or IntegerString[n, base, length] - convert integer to string
pub fn integer_string_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "IntegerString expects 1, 2, or 3 arguments".into(),
    ));
  }

  // Position 1 must be an integer, whatever the base or numeric system;
  // explicit non-integer numbers (even integral reals like 2., rationals,
  // complex numbers) emit ::int, symbols and constants stay silent.
  if !matches!(&args[0], Expr::Integer(_) | Expr::BigInteger(_)) {
    let is_explicit_non_integer =
      matches!(&args[0], Expr::Real(_) | Expr::BigFloat(..))
        || matches!(&args[0], Expr::FunctionCall { name, args }
        if name == "Rational" && args.len() == 2)
        || crate::functions::predicate_ast::is_complex_number(&args[0]);
    if is_explicit_non_integer {
      // The call is quoted in 2D, so a rational is set as a fraction.
      crate::emit_message(&crate::syntax::message_with_expr_2d(
        "IntegerString::int: Integer expected at position 1 in ",
        &unevaluated("IntegerString", args),
        ".",
      ));
    }
    return Ok(unevaluated("IntegerString", args));
  }

  // Wolfram accepts a named "numeric system" as the base, e.g.
  // `IntegerString[n, "Base64"]`. Handle the named forms before the
  // generic integer-base path so the string isn't rejected by
  // `expr_to_int`.
  if args.len() >= 2
    && let Expr::String(name) = &args[1]
  {
    let result = match name.as_str() {
      "Base64" => integer_to_base64_string(&args[0])?,
      "Roman" => {
        let Some(s) = expr_to_int(&args[0]).ok().map(integer_to_roman_string)
        else {
          // An integer beyond 128 bits.
          return Ok(unevaluated("IntegerString", args));
        };
        s
      }
      _ => {
        crate::emit_message(&format!(
          "IntegerString::numsys: Invalid numeric system {name}."
        ));
        return Ok(unevaluated("IntegerString", args));
      }
    };
    return Ok(Expr::String(result));
  }

  let unevaluated = || unevaluated("IntegerString", args);
  let show =
    |e: &Expr| crate::syntax::format_expr(e, crate::syntax::ExprForm::Output);

  // Position 2: an explicit base outside 2..36 emits ::basf; symbolic
  // bases stay silently unevaluated.
  let base: u32 = if args.len() >= 2 {
    match &args[1] {
      Expr::Integer(b) if (2..=36).contains(b) => *b as u32,
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..) => {
        crate::emit_message(&format!(
          "IntegerString::basf: Requested base {} should be an integer between 2 and 36.",
          show(&args[1])
        ));
        return Ok(unevaluated());
      }
      _ => return Ok(unevaluated()),
    }
  } else {
    10
  };

  // IntegerString uses absolute value (drops sign). Handle BigInteger
  // directly via num-bigint's to_str_radix; fall back to i128 for
  // smaller integers.
  let mut result = if let Expr::BigInteger(n) = &args[0] {
    match n.sign() {
      Sign::Minus => (-n).to_str_radix(base),
      _ => n.to_str_radix(base),
    }
  } else {
    let n = expr_to_int(&args[0])?;
    let abs_n = n.unsigned_abs();
    if abs_n == 0 {
      "0".to_string()
    } else {
      let mut val = abs_n;
      let mut digits = String::new();
      while val > 0 {
        let digit = (val % base as u128) as u32;
        digits.push(char::from_digit(digit, base).unwrap());
        val /= base as u128;
      }
      digits.chars().rev().collect()
    }
  };

  // If length is specified, pad or truncate
  if args.len() == 3 {
    let target_len = expr_to_int(&args[2])? as usize;
    if result.len() < target_len {
      // Pad with zeros on the left
      let padding: String =
        std::iter::repeat_n('0', target_len - result.len()).collect();
      result = format!("{padding}{result}");
    } else if result.len() > target_len {
      // Truncate from the left (keep rightmost digits)
      result = result[result.len() - target_len..].to_string();
    }
  }

  Ok(Expr::String(result))
}

// ─── Alphabet ──────────────────────────────────────────────────────

/// Alphabet[] / Alphabet[language] - Returns the list of lowercase letters
/// for the named language, defaulting to English.
pub fn alphabet_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let lang: Option<&str> = match args.first() {
    None => None,
    Some(Expr::String(s)) => Some(s.as_str()),
    Some(_) => {
      return Ok(unevaluated("Alphabet", args));
    }
  };

  // Some of the alphabets are known by their letters only.
  if let [Expr::String(alphabet), _] = args
    && matches!(alphabet.as_str(), "Norwegian" | "Cyrillic")
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Alphabet::noalpha: The alphabet {} is not known or not available.",
      &[&args[0]],
    ));
    return Ok(unevaluated("Alphabet", args));
  }
  // The table holds no properties of an alphabet.
  if let [_, property @ Expr::String(name)] = args {
    if name != "Lowercase" && name != "Uppercase" {
      crate::emit_message(&crate::syntax::format_message_slots(
        "Alphabet::noprop: The property {} is not known or not available.",
        &[property],
      ));
    }
    return Ok(unevaluated("Alphabet", args));
  }

  let ascii: Vec<Expr> =
    ('a'..='z').map(|c| Expr::String(c.to_string())).collect();

  let chars_to_list = |s: &str| -> Vec<Expr> {
    s.chars().map(|c| Expr::String(c.to_string())).collect()
  };

  let letters: Vec<Expr> = match lang {
    None
    | Some(
      "English" | "French" | "German" | "Italian" | "Dutch" | "Portuguese"
      | "Latin",
    ) => ascii,
    Some("Spanish") => chars_to_list("abcdefghijklmnñopqrstuvwxyz"),
    Some("Swedish" | "Finnish") => {
      chars_to_list("abcdefghijklmnopqrstuvwxyzåäö")
    }
    Some("Norwegian" | "Danish") => {
      chars_to_list("abcdefghijklmnopqrstuvwxyzæøå")
    }
    Some("Polish") => [
      "a", "ą", "b", "c", "ć", "d", "e", "ę", "f", "g", "h", "i", "j", "k",
      "l", "ł", "m", "n", "ń", "o", "ó", "p", "r", "s", "ś", "t", "u", "w",
      "y", "z", "ź", "ż",
    ]
    .iter()
    .map(|s| str_expr(s))
    .collect(),
    Some("Russian") => chars_to_list("абвгдеёжзийклмнопрстуфхцчшщъыьэюя"),
    // Pan-Cyrillic: superset covering several national alphabets (Russian,
    // Ukrainian, Serbian, …) including combined graphemes like з́ and с́.
    // Matches wolframscript's list, so Alphabet["Russian"] ≠ Alphabet["Cyrillic"].
    Some("Cyrillic") => [
      "а", "б", "в", "г", "ґ", "д", "ђ", "ѓ", "е", "ё", "є", "ж", "з", "з́",
      "ѕ", "и", "і", "ї", "й", "ј", "к", "л", "љ", "м", "н", "њ", "о", "п",
      "р", "с", "с́", "т", "ћ", "ќ", "у", "ў", "ф", "х", "ц", "ч", "џ", "ш",
      "щ", "ъ", "ы", "ь", "э", "ю", "я",
    ]
    .into_iter()
    .map(str_expr)
    .collect(),
    Some("Greek") => chars_to_list("αβγδεζηθικλμνξοπρστυφχψω"),
    Some(_) => {
      crate::emit_message(&crate::syntax::format_message_slots(
        "Alphabet::noalpha: The alphabet {} is not known or not available.",
        &[&args[0]],
      ));
      return Ok(unevaluated("Alphabet", args));
    }
  };
  Ok(Expr::List(letters.into()))
}

// ─── FromLetterNumber / LetterNumber ──────────────────────────────

/// FromLetterNumber[n] - give the nth letter of the English alphabet.
/// Out-of-range or 0 returns a space character.
/// Negative numbers wrap cyclically (e.g., -1 -> z).
/// Works with lists of integers too.
pub fn from_letter_number_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Two-argument form: FromLetterNumber[n, alphabet] indexes into the named
  // alphabet (1-based, negative counts from the end), with out-of-range or 0
  // giving a space — the same convention as the English default.
  if args.len() == 2 {
    let unevaluated = || Ok(unevaluated("FromLetterNumber", args));
    let alphabet = alphabet_ast(std::slice::from_ref(&args[1]))?;
    let Expr::List(letters) = &alphabet else {
      if matches!(&args[1], Expr::String(_)) {
        return Ok(unknown_alphabet("FromLetterNumber", &args[1]));
      }
      return unevaluated();
    };
    let len = letters.len() as i128;
    let from_index = |n: i128| -> Expr {
      let pos = if (1..=len).contains(&n) {
        n
      } else if (-len..=-1).contains(&n) {
        len + n + 1
      } else {
        return str_expr(" ");
      };
      letters[(pos - 1) as usize].clone()
    };
    return match &args[0] {
      Expr::Integer(n) => Ok(from_index(*n)),
      Expr::List(items)
        if items.iter().all(|i| matches!(i, Expr::Integer(_))) =>
      {
        let results: Vec<Expr> = items
          .iter()
          .map(|item| match item {
            Expr::Integer(n) => from_index(*n),
            other => other.clone(),
          })
          .collect();
        Ok(Expr::List(results.into()))
      }
      _ => unevaluated(),
    };
  }

  fn letter_from_int(n: i128) -> Expr {
    // Valid range: 1..=26 for positive, -26..=-1 for negative
    // Everything else (0, >26, <-26) returns space
    let pos = if (1..=26).contains(&n) {
      n as u8 // 1..=26
    } else if (-26..=-1).contains(&n) {
      (26 + n + 1) as u8 // -1->26, -2->25, ..., -26->1
    } else {
      return str_expr(" ");
    };
    let ch = (b'a' + pos - 1) as char;
    Expr::String(ch.to_string())
  }

  match &args[0] {
    Expr::Integer(n) => Ok(letter_from_int(*n)),
    Expr::List(items)
      if items.iter().all(|i| matches!(i, Expr::Integer(_))) =>
    {
      Ok(Expr::List(
        items
          .iter()
          .map(|item| match item {
            Expr::Integer(n) => letter_from_int(*n),
            _ => unreachable!(),
          })
          .collect::<Vec<_>>()
          .into(),
      ))
    }
    // Anything else is reported (twice, as Wolfram does) and the call is
    // left with its default alphabet filled in.
    other => {
      let message = format!(
        "FromLetterNumber::nlst: The argument {} is not an integer or a list \
         of integers.",
        crate::syntax::format_expr(other, crate::syntax::ExprForm::Output)
      );
      crate::emit_message(&message);
      crate::emit_message(&message);
      Ok(unevaluated(
        "FromLetterNumber",
        &[other.clone(), Expr::String("English".into())],
      ))
    }
  }
}

/// The value of `head` for a letter of an alphabet nobody knows.
fn unknown_alphabet(head: &str, alphabet: &Expr) -> Expr {
  crate::emit_message(&crate::syntax::format_message_slots(
    &format!("{head}::nalph: The alphabet {{}} is not known or not available."),
    &[alphabet],
  ));
  call1("Missing", str_expr("NotAvailable"))
}

/// Position of a character in the requested alphabet (1-indexed, 0 if not
/// present). Supports English (default), Greek, Cyrillic, Russian.
fn alphabet_position(ch: char, alphabet: &str) -> i128 {
  match alphabet {
    "English" | "" => {
      let lower = ch.to_ascii_lowercase();
      if lower.is_ascii_lowercase() {
        (lower as i128) - ('a' as i128) + 1
      } else {
        0
      }
    }
    "Greek" => {
      // Lowercase Greek letters α(U+03B1)..ω(U+03C9) with final sigma ς
      // mapped to the same position as σ. Uppercase is normalized to lower.
      let c = ch as u32;
      // Uppercase Α..Ω (U+0391..U+03A9); convert to lowercase equivalent.
      let lower_code = if (0x0391..=0x03A9).contains(&c) {
        c + 0x20 // Α -> α etc.
      } else {
        c
      };
      // Standard 24-letter ordering:
      // α β γ δ ε ζ η θ ι κ λ μ ν ξ ο π ρ σ(ς) τ υ φ χ ψ ω
      match lower_code {
        0x03B1 => 1,           // α
        0x03B2 => 2,           // β
        0x03B3 => 3,           // γ
        0x03B4 => 4,           // δ
        0x03B5 => 5,           // ε
        0x03B6 => 6,           // ζ
        0x03B7 => 7,           // η
        0x03B8 => 8,           // θ
        0x03B9 => 9,           // ι
        0x03BA => 10,          // κ
        0x03BB => 11,          // λ
        0x03BC => 12,          // μ
        0x03BD => 13,          // ν
        0x03BE => 14,          // ξ
        0x03BF => 15,          // ο
        0x03C0 => 16,          // π
        0x03C1 => 17,          // ρ
        0x03C2 | 0x03C3 => 18, // ς, σ
        0x03C4 => 19,          // τ
        0x03C5 => 20,          // υ
        0x03C6 => 21,          // φ
        0x03C7 => 22,          // χ
        0x03C8 => 23,          // ψ
        0x03C9 => 24,          // ω
        _ => 0,
      }
    }
    other => {
      let letter = Expr::String(ch.to_lowercase().collect());
      match alphabet_ast(&[str_expr(other)]) {
        Ok(Expr::List(ref letters)) => letters
          .iter()
          .position(|l| {
            crate::evaluator::pattern_matching::expr_equal(l, &letter)
          })
          .map_or(0, |i| i as i128 + 1),
        _ => 0,
      }
    }
  }
}

/// LetterNumber["c"] - give the position of a letter in the English alphabet.
/// LetterNumber["c", "Greek"] - position in the Greek alphabet.
/// Returns 0 for non-letter characters.
pub fn letter_number_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let alphabet = match args.get(1) {
    Some(Expr::String(s)) => s.clone(),
    // A list of alphabets is threaded over.
    Some(Expr::List(alphabets)) => {
      return alphabets
        .iter()
        .map(|a| letter_number_ast(&[args[0].clone(), a.clone()]))
        .collect::<Result<Vec<_>, _>>()
        .map(|v| Expr::List(v.into()));
    }
    // No alphabet: the argument is checked first, then the alphabet.
    Some(other) => {
      if matches!(&args[0], Expr::String(_)) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "LetterNumber::nalph: The alphabet ",
          other,
          " is not known or not available.",
        ));
      } else if !matches!(&args[0], Expr::List(_)) {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "LetterNumber::nas: The argument ",
          &args[0],
          " is not a string.",
        ));
      }
      return Ok(unevaluated("LetterNumber", args));
    }
    None => "English".to_string(),
  };
  match &args[0] {
    Expr::String(s) => {
      if args.len() == 2
        && !matches!(alphabet_ast(&[str_expr(&alphabet)])?, Expr::List(_))
      {
        return Ok(unknown_alphabet("LetterNumber", &args[1]));
      }
      let chars: Vec<char> = s.chars().collect();
      if chars.len() == 1 {
        Ok(Expr::Integer(alphabet_position(chars[0], &alphabet)))
      } else {
        // For multi-character strings, return a list
        let results: Vec<Expr> = chars
          .iter()
          .map(|ch| Expr::Integer(alphabet_position(*ch, &alphabet)))
          .collect();
        Ok(Expr::List(results.into()))
      }
    }
    Expr::List(items) => {
      let results: Result<Vec<Expr>, InterpreterError> = items
        .iter()
        .map(|item| {
          // Threaded calls name the alphabet: LetterNumber[0, "English"].
          letter_number_ast(&[item.clone(), Expr::String(alphabet.clone())])
        })
        .collect();
      Ok(Expr::List(results?.into()))
    }
    other => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "LetterNumber::nas: The argument ",
        other,
        " is not a string.",
      ));
      Ok(unevaluated("LetterNumber", args))
    }
  }
}

// ─── CharacterName ─────────────────────────────────────────────────

/// The Wolfram Language character name of `c`, or `None` when there is no
/// known name (non-ASCII / unmapped). Letters and digits are algorithmic;
/// space and ASCII punctuation use the fixed `Raw*` names.
fn character_name(c: char) -> Option<String> {
  if c.is_ascii_uppercase() {
    return Some(format!("LatinCapitalLetter{c}"));
  }
  if c.is_ascii_lowercase() {
    return Some(format!("LatinSmallLetter{}", c.to_ascii_uppercase()));
  }
  if c.is_ascii_digit() {
    const WORDS: [&str; 10] = [
      "Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight",
      "Nine",
    ];
    return Some(format!("Digit{}", WORDS[(c as usize) - ('0' as usize)]));
  }
  let raw = match c {
    '\t' => "RawTab",
    '\n' => "NewLine",
    '\r' => "RawReturn",
    '\u{1b}' => "RawEscape",
    ' ' => "RawSpace",
    '!' => "RawExclamation",
    '"' => "RawDoubleQuote",
    '#' => "RawNumberSign",
    '$' => "RawDollar",
    '%' => "RawPercent",
    '&' => "RawAmpersand",
    '\'' => "RawQuote",
    '(' => "RawLeftParenthesis",
    ')' => "RawRightParenthesis",
    '*' => "RawStar",
    '+' => "RawPlus",
    ',' => "RawComma",
    '-' => "RawDash",
    '.' => "RawDot",
    '/' => "RawSlash",
    ':' => "RawColon",
    ';' => "RawSemicolon",
    '<' => "RawLess",
    '=' => "RawEqual",
    '>' => "RawGreater",
    '?' => "RawQuestion",
    '@' => "RawAt",
    '[' => "RawLeftBracket",
    '\\' => "RawBackslash",
    ']' => "RawRightBracket",
    '^' => "RawWedge",
    '_' => "RawUnderscore",
    '`' => "RawBackquote",
    '{' => "RawLeftBrace",
    '|' => "RawVerticalBar",
    '}' => "RawRightBrace",
    '~' => "RawTilde",
    _ => return None,
  };
  Some(raw.to_string())
}

/// CharacterName[c] — the character name of a single character (String), the
/// character with the given character code (Integer), or a list of names for a
/// multi-character string. Unmapped characters leave the call unevaluated.
pub fn character_name_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("CharacterName", args));
  let not_available = || Expr::FunctionCall {
    name: "Missing".to_string(),
    args: vec![Expr::String("NotAvailable".to_string())].into(),
  };
  match &args[0] {
    // A code point without a name (or no code point at all) is missing.
    Expr::Integer(n) => Ok(
      u32::try_from(*n)
        .ok()
        .and_then(char::from_u32)
        .and_then(character_name)
        .map_or_else(not_available, Expr::String),
    ),
    Expr::BigInteger(_) => Ok(not_available()),
    Expr::List(items) => Ok(Expr::List(
      items
        .iter()
        .map(|item| character_name_ast(std::slice::from_ref(item)))
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    )),
    Expr::String(s) => {
      let chars: Vec<char> = s.chars().collect();
      if chars.is_empty() {
        return unevaluated();
      }
      let names: Option<Vec<String>> =
        chars.iter().map(|c| character_name(*c)).collect();
      match names {
        Some(names) if chars.len() == 1 => Ok(Expr::String(names[0].clone())),
        Some(names) => {
          Ok(Expr::List(names.into_iter().map(Expr::String).collect()))
        }
        None => unevaluated(),
      }
    }
    other => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "CharacterName::nac: The argument ",
        other,
        " is not a character or a string.",
      ));
      Ok(not_available())
    }
  }
}

// ─── LetterQ ───────────────────────────────────────────────────────

/// LetterQ[string] - True if string consists entirely of letters
/// A character-class test of a non-string: `F::string` and the call kept.
fn string_expected(name: &str, args: &[Expr]) -> Expr {
  let call = Expr::FunctionCall {
    name: name.to_string(),
    args: args.to_vec().into(),
  };
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("{name}::string: String expected at position 1 in "),
    &call,
    ".",
  ));
  call
}

pub fn letter_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "LetterQ expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::String(s) => {
      let result = s.chars().all(char::is_alphabetic);
      Ok(bool_expr(result))
    }
    _ => Ok(string_expected("LetterQ", args)),
  }
}

// ─── UpperCaseQ ────────────────────────────────────────────────────

/// UpperCaseQ[string] - True if string consists entirely of uppercase letters
pub fn upper_case_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "UpperCaseQ expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::String(s) => {
      let result = s.chars().all(|c| c.is_alphabetic() && c.is_uppercase());
      Ok(bool_expr(result))
    }
    _ => Ok(string_expected("UpperCaseQ", args)),
  }
}

// ─── LowerCaseQ ────────────────────────────────────────────────────

/// LowerCaseQ[string] - True if string consists entirely of lowercase letters
pub fn lower_case_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "LowerCaseQ expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::String(s) => {
      let result = s.chars().all(|c| c.is_alphabetic() && c.is_lowercase());
      Ok(bool_expr(result))
    }
    _ => Ok(string_expected("LowerCaseQ", args)),
  }
}

// ─── PrintableASCIIQ ───────────────────────────────────────────────

/// PrintableASCIIQ[string] - True if every character is printable ASCII
/// (character codes 32 through 126 inclusive; the empty string is True).
/// Threads over a flat list of strings, returning a list of booleans.
/// A non-string argument — or a list that is not entirely strings — emits
/// the `::strse` message and stays unevaluated.
pub fn printable_ascii_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("PrintableASCIIQ", args);
  let strse = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "PrintableASCIIQ::strse: A string or list of strings is expected at position 1 in ",
      &unevaluated(),
      ".",
    ));
  };
  let is_printable =
    |s: &str| s.chars().all(|c| (32..=126).contains(&(c as u32)));

  match &args[0] {
    Expr::String(s) => Ok(bool_expr(is_printable(s))),
    Expr::List(items) if items.iter().all(|e| matches!(e, Expr::String(_))) => {
      let results: Vec<Expr> = items
        .iter()
        .map(|e| match e {
          Expr::String(s) => bool_expr(is_printable(s)),
          _ => unreachable!(),
        })
        .collect();
      Ok(Expr::List(results.into()))
    }
    _ => {
      strse();
      Ok(unevaluated())
    }
  }
}

// ─── StringInsert ──────────────────────────────────────────────────

/// StringInsert[string, snew, n] - inserts snew at position n in string
/// Map a 1-based `StringInsert` position `n` (positive = before the n-th
/// character, negative = counted from the end) into a 0-based insertion index
/// for a string of length `len`. Valid positions are `1..=len+1` and
/// `-(len+1)..=-1`; anything else (including 0 and out-of-range values) yields
/// `None`, which callers turn into an unevaluated result.
fn string_insert_index(n: i128, len: i128) -> Option<usize> {
  if (1..=len + 1).contains(&n) {
    Some((n - 1) as usize)
  } else if (-(len + 1)..=-1).contains(&n) {
    Some((len + 1 + n) as usize)
  } else {
    None
  }
}

/// Emit `StringInsert::ins` for an out-of-range position and return the
/// unevaluated call, matching wolframscript.
fn string_insert_invalid(args: &[Expr], pos: i128) -> Expr {
  crate::emit_message(&crate::syntax::format_message_with_expr(
    &format!("StringInsert::ins: Cannot insert at position {pos} in "),
    &args[0],
    ".",
  ));
  unevaluated("StringInsert", args)
}

pub fn string_insert_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "StringInsert expects exactly 3 arguments".into(),
    ));
  }

  // The inserted text (position 2) must be a single string. A list or any
  // other expression there emits StringInsert::string and stays unevaluated,
  // matching wolframscript (checked before the list-of-strings first-argument
  // form, so the message reports the whole original call).
  if !matches!(&args[1], Expr::String(_)) {
    let call = unevaluated("StringInsert", args);
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "StringInsert::string: String expected at position 2 in ",
      &call,
      ".",
    ));
    return Ok(call);
  }

  // Positions are machine integers, alone or in a list; a list names its
  // offending element by index.
  let machine =
    |e: &Expr| matches!(e, Expr::Integer(n) if i64::try_from(*n).is_ok());
  let bad = match &args[2] {
    Expr::List(ps) => ps
      .iter()
      .position(|p| !machine(p))
      .map(|i| (Expr::Integer(i as i128 + 1), args[2].clone())),
    p if !machine(p) => Some((p.clone(), unevaluated("StringInsert", args))),
    _ => None,
  };
  let sequence = matches!(&args[0], Expr::FunctionCall { name, .. }
    if name == "BioSequence");
  if let Some((what, place)) = bad.filter(|_| !sequence) {
    crate::emit_message(&crate::syntax::format_message_slots(
      "StringInsert::psl: Position specification {} in {} is not a \
       machine-sized integer or a list of machine-sized integers.",
      &[&what, &place],
    ));
    return Ok(unevaluated("StringInsert", args));
  }

  // Handle list of strings as first argument
  if let Expr::List(strings) = &args[0] {
    let mut results = Vec::new();
    for s_expr in strings {
      let new_args = vec![s_expr.clone(), args[1].clone(), args[2].clone()];
      results.push(string_insert_ast(&new_args)?);
    }
    return Ok(Expr::List(results.into()));
  }

  let s = expr_to_str(&args[0]);
  let insert = expr_to_str(&args[1]);

  // Handle list of positions
  if let Expr::List(positions) = &args[2] {
    let mut pos_list: Vec<i128> = Vec::new();
    for p in positions {
      pos_list.push(expr_to_int(p)?);
    }

    let chars: Vec<char> = s.chars().collect();
    let len = chars.len() as i128;

    // Convert all positions to 0-based indices. If any position is out of
    // range the whole call stays unevaluated (with a ::ins message for the
    // first offending position), matching wolframscript.
    let mut abs_positions: Vec<usize> = Vec::new();
    for &n in &pos_list {
      match string_insert_index(n, len) {
        Some(pos) => abs_positions.push(pos),
        None => return Ok(string_insert_invalid(args, n)),
      }
    }

    // Sort positions in ascending order
    abs_positions.sort_unstable();

    // Build result by inserting at each position, adjusting for previous insertions
    let mut result = String::new();
    let mut last = 0;
    for (i, &pos) in abs_positions.iter().enumerate() {
      let adjusted_pos = pos;
      if adjusted_pos > last {
        result.extend(&chars[last..adjusted_pos.min(chars.len())]);
      }
      result.push_str(&insert);
      last = adjusted_pos;
      let _ = i;
    }
    if last < chars.len() {
      result.extend(&chars[last..]);
    }
    return Ok(Expr::String(result));
  }

  let n = expr_to_int(&args[2])?;

  let chars: Vec<char> = s.chars().collect();
  let len = chars.len() as i128;

  // Positive n inserts before the n-th character, negative counts from the
  // end. Out-of-range positions leave the call unevaluated.
  let Some(pos) = string_insert_index(n, len) else {
    return Ok(string_insert_invalid(args, n));
  };

  let mut result: String = chars[..pos].iter().collect();
  result.push_str(&insert);
  result.extend(&chars[pos..]);
  Ok(Expr::String(result))
}

// ─── StringReplacePart ─────────────────────────────────────────────

/// StringReplacePart["string", "new", {m, n}] - replace characters m through n
/// StringReplacePart["string", "new", {{m1,n1},{m2,n2},...}] - replace multiple ranges
/// StringReplacePart["string", {"s1","s2",...}, {{m1,n1},{m2,n2},...}] - different replacements
pub fn string_replace_part_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 3 {
    return Err(InterpreterError::EvaluationError(
      "StringReplacePart expects exactly 3 arguments".into(),
    ));
  }

  let s = expr_to_str(&args[0]);
  let chars: Vec<char> = s.chars().collect();
  let len = chars.len() as i128;

  // The span {m, n} (1-based, negative from the end) as the half-open range
  // of the characters it replaces; {m, m - 1} inserts before character m.
  let resolve_span = |m: i128, n: i128| -> Option<(usize, usize)> {
    let start = if m > 0 { m - 1 } else { len + m };
    let end = if n >= 0 { n } else { len + n + 1 };
    (m != 0 && 0 <= start && start <= end && end <= len)
      .then_some((start as usize, end as usize))
  };

  // A span the string does not have is reported and the call left alone; it
  // used to raise a hard error, which took the whole evaluation down.
  let repart = |m: i128, n: i128| {
    crate::emit_message(&crate::syntax::lay_out_quoted(
      format!(
        "StringReplacePart::repart: Cannot replace positions {m} through {n} in \
       \"{s}\"."
      ),
      &s,
    ));
  };

  // Parse a range {m, n} into (start, end), 0-based half-open. `None` means the
  // span is unusable and the message has already been emitted.
  let parse_range = |elems: &[Expr]| -> Option<(usize, usize)> {
    if elems.len() != 2 {
      return None;
    }
    let m = expr_to_int(&elems[0]).ok()?;
    let n = expr_to_int(&elems[1]).ok()?;
    let span = resolve_span(m, n);
    if span.is_none() {
      repart(m, n);
    }
    span
  };

  // Determine ranges and replacements
  match &args[2] {
    // A bare index `n` stands for the span `{1, n}`, or `{n, -1}` counted from
    // the end: StringReplacePart["abc", "x", 2] is "xc".
    other if !matches!(other, Expr::List(_)) && expr_to_int(other).is_ok() => {
      let n = expr_to_int(other)?;
      let span = if n < 0 { [n, -1] } else { [1, n] };
      let span = Expr::List(span.map(Expr::Integer).to_vec().into());
      let mut rewritten = args.to_vec();
      rewritten[2] = span;
      let value = string_replace_part_ast(&rewritten)?;
      // The rewritten call reports against its own span; hand back the call as
      // written when it declined.
      if matches!(&value, Expr::FunctionCall { name, .. } if name == "StringReplacePart")
      {
        return Ok(unevaluated("StringReplacePart", args));
      }
      Ok(value)
    }
    // Single range: {m, n}
    Expr::List(elems)
      if elems.len() == 2 && !matches!(&elems[0], Expr::List(_)) =>
    {
      let Some((start, end)) = parse_range(elems) else {
        return Ok(unevaluated("StringReplacePart", args));
      };
      let replacement = match &args[1] {
        Expr::List(strings) if strings.len() == 1 => expr_to_str(&strings[0]),
        one => expr_to_str(one),
      };
      let mut result = String::new();
      result.extend(&chars[..start]);
      result.push_str(&replacement);
      result.extend(&chars[end..]);
      Ok(Expr::String(result))
    }
    // Multiple ranges: {{m1,n1}, {m2,n2}, ...}
    Expr::List(ranges) => {
      let mut range_vec: Vec<(usize, usize)> = Vec::new();
      for range in ranges {
        if let Expr::List(elems) = range {
          let Some(span) = parse_range(elems) else {
            return Ok(unevaluated("StringReplacePart", args));
          };
          range_vec.push(span);
        } else {
          return Ok(unevaluated("StringReplacePart", args));
        }
      }

      // Get replacements (single string or list of strings)
      let replacements: Vec<String> = if let Expr::List(repls) = &args[1] {
        if repls.len() != range_vec.len() {
          return Ok(unevaluated("StringReplacePart", args));
        }
        repls.iter().map(expr_to_str).collect::<Vec<_>>()
      } else {
        let r = expr_to_str(&args[1]);
        vec![r; range_vec.len()]
      };

      // A range that overlaps an earlier one is reported and left out.
      let mut indexed: Vec<((usize, usize), &str)> = Vec::new();
      for (i, (&(start, end), repl)) in
        range_vec.iter().zip(&replacements).enumerate()
      {
        if indexed.iter().any(|&((s, e), _)| start < e && s < end) {
          crate::emit_message(&crate::syntax::format_message_slots(
            "StringReplacePart::ovlp: Position {} overlaps previous \
             positions; new string {} will not be inserted.",
            &[&ranges[i], &Expr::String(repl.clone())],
          ));
          continue;
        }
        indexed.push(((start, end), repl.as_str()));
      }
      indexed.sort_by_key(|&((start, _), _)| start);

      // Build result
      let mut result = String::new();
      let mut pos = 0;
      for ((start, end), repl) in &indexed {
        if *start > pos {
          result.extend(&chars[pos..*start]);
        }
        result.push_str(repl);
        pos = *end;
      }
      if pos < chars.len() {
        result.extend(&chars[pos..]);
      }
      Ok(Expr::String(result))
    }
    _ => Ok(unevaluated("StringReplacePart", args)),
  }
}

// ─── StringDelete ──────────────────────────────────────────────────

/// StringDelete[string, sub] - deletes all occurrences of sub from string
pub fn string_delete_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "StringDelete expects at least 2 arguments".into(),
    ));
  }
  // Thread over list of strings in the first argument, preserving options.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut call = vec![item.clone()];
        call.extend(args[1..].iter().cloned());
        string_delete_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let s = expr_to_str(&args[0]);
  let ignore_case = has_ignore_case_option(args);

  // Deleting is replacing every match of the pattern with the empty string.
  // Reuse the shared string-pattern → regex conversion so character classes
  // (DigitCharacter, …), blanks, alternation lists, and string literals all
  // work, matching StringReplace[s, patt -> ""].
  if let Some(compiled) = compile_string_pattern(&args[1], ignore_case) {
    let (re, constraints) = compiled?;
    // Delete every non-overlapping match honoring back-reference constraints
    // (`x_ ~~ x_`); keep the text between them.
    let spans = find_constraint_spans(&re, &constraints, &s, false);
    let mut out = String::with_capacity(s.len());
    let mut last = 0usize;
    for (start, end) in spans {
      out.push_str(&s[last..start]);
      last = end;
    }
    out.push_str(&s[last..]);
    return Ok(Expr::String(out));
  }

  // Fallback: plain substring deletion (single pattern or list of literals).
  if let Expr::List(items) = &args[1] {
    let mut result = s;
    for item in items {
      let sub = expr_to_str(item);
      result = result.replace(&sub, "");
    }
    return Ok(Expr::String(result.clone()));
  }
  let sub = expr_to_str(&args[1]);
  Ok(Expr::String(s.replace(&sub, "")))
}

// ─── Capitalize ────────────────────────────────────────────────────

/// Capitalize[string] - capitalizes the first letter of the string
/// The articles, conjunctions and prepositions that a title leaves in lower
/// case between its first and last word.
const TITLE_MINOR_WORDS: &[&str] = &[
  "a",
  "about",
  "above",
  "across",
  "after",
  "against",
  "along",
  "although",
  "among",
  "an",
  "and",
  "around",
  "as",
  "at",
  "because",
  "before",
  "behind",
  "below",
  "beneath",
  "beside",
  "between",
  "beyond",
  "but",
  "by",
  "down",
  "during",
  "except",
  "for",
  "from",
  "if",
  "in",
  "inside",
  "into",
  "like",
  "near",
  "nor",
  "of",
  "off",
  "on",
  "onto",
  "or",
  "out",
  "outside",
  "over",
  "past",
  "per",
  "since",
  "so",
  "than",
  "that",
  "the",
  "though",
  "through",
  "throughout",
  "till",
  "to",
  "toward",
  "under",
  "until",
  "up",
  "upon",
  "via",
  "vs",
  "when",
  "while",
  "with",
  "within",
  "without",
  "yet",
];

pub fn capitalize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "Capitalize expects 1 or 2 arguments".into(),
    ));
  }
  // Thread over a list of strings, preserving the optional type argument.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| {
        let mut call = vec![item.clone()];
        call.extend(args[1..].iter().cloned());
        capitalize_ast(&call)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let s = expr_to_str(&args[0]);

  // Capitalize the first character of a whitespace-delimited word.
  let cap_word = |w: &str| -> String {
    let mut chars = w.chars();
    match chars.next() {
      Some(c) => format!("{}{}", c.to_uppercase(), chars.as_str()),
      None => String::new(),
    }
  };

  // The two-argument form selects which words to capitalize.
  if args.len() == 2 {
    let kind = match &args[1] {
      Expr::String(k) => k.clone(),
      _ => expr_to_string(&args[1]),
    };
    if !matches!(
      kind.as_str(),
      "AllWords" | "FirstWord" | "LongWords" | "TitleCase"
    ) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Capitalize::nform: Argument ",
        &args[1],
        " is not \"AllWords\", \"FirstWord\", \"LongWords\" or \"TitleCase\".",
      ));
      return Ok(unevaluated("Capitalize", args));
    }
    // Rebuild the string, capitalizing the selected words while preserving
    // the original whitespace runs.
    let mut result = String::new();
    let mut word_idx = 0usize;
    let last_word = split_keep_whitespace(&s)
      .iter()
      .filter(|(is_ws, _)| !is_ws)
      .count()
      .saturating_sub(1);
    for (is_ws, seg) in split_keep_whitespace(&s) {
      if is_ws {
        result.push_str(&seg);
      } else {
        if kind == "TitleCase" {
          let minor = word_idx != 0
            && word_idx != last_word
            && TITLE_MINOR_WORDS.contains(&seg.as_str());
          result.push_str(&if minor {
            seg.clone()
          } else {
            seg.split('-').map(cap_word).collect::<Vec<_>>().join("-")
          });
          word_idx += 1;
          continue;
        }
        let cap = match kind.as_str() {
          "AllWords" => true,
          "FirstWord" => word_idx == 0,
          "LongWords" => seg.chars().count() > 3,
          _ => unreachable!(),
        };
        result.push_str(&if cap { cap_word(&seg) } else { seg.clone() });
        word_idx += 1;
      }
    }
    return Ok(Expr::String(result));
  }

  // One-argument form: capitalize only the first character of the string.
  Ok(Expr::String(cap_word(&s)))
}

/// Split a string into alternating (is_whitespace, segment) runs, preserving
/// the original characters so they can be rejoined unchanged.
fn split_keep_whitespace(s: &str) -> Vec<(bool, String)> {
  let mut out: Vec<(bool, String)> = Vec::new();
  for c in s.chars() {
    let is_ws = c.is_whitespace();
    match out.last_mut() {
      Some((last_ws, run)) if *last_ws == is_ws => run.push(c),
      _ => out.push((is_ws, c.to_string())),
    }
  }
  out
}

// ─── Decapitalize ──────────────────────────────────────────────────

/// Decapitalize[string] - lowercases the first letter of the string
pub fn decapitalize_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "Decapitalize expects exactly 1 argument".into(),
    ));
  }
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|item| decapitalize_ast(std::slice::from_ref(item)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let s = expr_to_str(&args[0]);
  if s.is_empty() {
    return Ok(Expr::String(s));
  }
  let mut chars = s.chars();
  let first = chars.next().unwrap().to_lowercase().to_string();
  let rest: String = chars.collect();
  Ok(Expr::String(format!("{first}{rest}")))
}

// ─── DigitQ ────────────────────────────────────────────────────────

/// DigitQ[string] - True if string consists entirely of digits
pub fn digit_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "DigitQ expects exactly 1 argument".into(),
    ));
  }
  match &args[0] {
    Expr::String(s) => {
      let result = s.chars().all(|c| c.is_ascii_digit());
      Ok(bool_expr(result))
    }
    _ => Ok(string_expected("DigitQ", args)),
  }
}

/// EditDistance[s1, s2] - Levenshtein distance between two strings.
/// Also accepts lists of items, and an optional IgnoreCase -> True rule.
/// The Levenshtein distance of two strings, by characters. Nearest over a
/// word list asks this for every word, so ASCII strings of up to 64 bytes
/// take Myers' bit-parallel algorithm (one pass, no table).
pub fn levenshtein_str(a: &str, b: &str) -> usize {
  if a.is_ascii() && b.is_ascii() {
    let (p, t) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let (p, t) = (p.as_bytes(), t.as_bytes());
    if p.is_empty() {
      return t.len();
    }
    if p.len() <= 64 {
      let m = p.len();
      let mut peq = [0u64; 256];
      for (i, &c) in p.iter().enumerate() {
        peq[c as usize] |= 1 << i;
      }
      let (mut pv, mut mv) = (u64::MAX, 0u64);
      let mut score = m;
      let high = 1u64 << (m - 1);
      for &c in t {
        let eq = peq[c as usize];
        let xv = eq | mv;
        let xh = (((eq & pv).wrapping_add(pv)) ^ pv) | eq;
        let mut ph = mv | !(xh | pv);
        let mut mh = pv & xh;
        if ph & high != 0 {
          score += 1;
        }
        if mh & high != 0 {
          score -= 1;
        }
        ph = (ph << 1) | 1;
        mh <<= 1;
        pv = mh | !(xv | ph);
        mv = ph & xv;
      }
      return score;
    }
    return levenshtein_table(p, t);
  }
  let (x, y): (Vec<char>, Vec<char>) =
    (a.chars().collect(), b.chars().collect());
  levenshtein_table(&x, &y)
}

fn levenshtein_table<T: PartialEq>(a: &[T], b: &[T]) -> usize {
  let mut row: Vec<usize> = (0..=b.len()).collect();
  for (i, x) in a.iter().enumerate() {
    let mut diagonal = row[0];
    row[0] = i + 1;
    for (j, y) in b.iter().enumerate() {
      let above = row[j + 1];
      row[j + 1] = (above + 1)
        .min(row[j] + 1)
        .min(diagonal + usize::from(x != y));
      diagonal = above;
    }
  }
  row[b.len()]
}

pub fn edit_distance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "EditDistance expects at least 2 arguments".into(),
    ));
  }
  let ignore_case = extract_ignore_case(&args[2..]);

  fn to_tokens(expr: &Expr, lower: bool) -> std::vec::Vec<std::string::String> {
    match expr {
      Expr::String(s) => {
        let s = if lower { s.to_lowercase() } else { s.clone() };
        s.chars().map(|c| c.to_string()).collect()
      }
      Expr::List(items) => items.iter().map(expr_to_output).collect(),
      _ => {
        let s = expr_to_str(expr);
        let s = if lower { s.to_lowercase() } else { s };
        s.chars().map(|c| c.to_string()).collect()
      }
    }
  }

  // Levenshtein distance with one row of the table kept.
  fn levenshtein<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
      let mut diagonal = row[0];
      row[0] = i + 1;
      for (j, y) in b.iter().enumerate() {
        let above = row[j + 1];
        row[j + 1] = (above + 1)
          .min(row[j] + 1)
          .min(diagonal + usize::from(x != y));
        diagonal = above;
      }
    }
    row[b.len()]
  }
  // Two strings compare character by character (Nearest over a word list
  // asks this for every word).
  if let (Expr::String(x), Expr::String(y)) = (&args[0], &args[1]) {
    return Ok(Expr::Integer(if ignore_case {
      levenshtein_str(&x.to_lowercase(), &y.to_lowercase())
    } else {
      levenshtein_str(x, y)
    } as i128));
  }
  let a = to_tokens(&args[0], ignore_case);
  let b = to_tokens(&args[1], ignore_case);
  Ok(Expr::Integer(levenshtein(&a, &b) as i128))
}

/// Tokenize an alignment argument: a string into its characters, a list into
/// its (output-formatted) elements.
fn alignment_tokens(expr: &Expr) -> std::vec::Vec<std::string::String> {
  match expr {
    Expr::String(s) => s.chars().map(|c| c.to_string()).collect(),
    Expr::List(items) => items.iter().map(expr_to_output).collect(),
    _ => {
      let s = expr_to_str(expr);
      s.chars().map(|c| c.to_string()).collect()
    }
  }
}

/// Options of NeedlemanWunschSimilarity / SmithWatermanSimilarity:
/// `GapPenalty -> g` (a real number, default 0), `IgnoreCase -> True|False`
/// and `SimilarityRules -> {{a, b} -> s, …}` (the score of aligning a with b,
/// patterns allowed, in place of the default +1 for a match and -1 for a
/// mismatch). Returns `None` for any other option or value.
struct AlignmentOptions {
  gap: f64,
  ignore_case: bool,
  rules: Vec<(Expr, f64)>,
}

impl AlignmentOptions {
  /// The score of aligning token `a` (from the first sequence) with `b`:
  /// the first rule whose left side matches `{a, b}` (or `{b, a}`).
  fn score(&self, a: &str, b: &str) -> f64 {
    let pair = |x: &str, y: &str| {
      Expr::List(
        vec![Expr::String(x.to_string()), Expr::String(y.to_string())].into(),
      )
    };
    for candidate in [pair(a, b), pair(b, a)] {
      for (lhs, s) in &self.rules {
        if crate::evaluator::pattern_matching::match_pattern(&candidate, lhs)
          .is_some()
        {
          return *s;
        }
      }
    }
    if a == b { 1.0 } else { -1.0 }
  }
}

fn alignment_similarity_options(opts: &[Expr]) -> Option<AlignmentOptions> {
  let mut options = AlignmentOptions {
    gap: 0.0,
    ignore_case: false,
    rules: Vec::new(),
  };
  for opt in opts {
    let (Expr::Identifier(name), value, _) =
      crate::functions::expr_form::rule_parts(opt)?
    else {
      return None;
    };
    match name.as_str() {
      "GapPenalty" => {
        options.gap = crate::functions::math_ast::try_eval_to_f64(value)?;
      }
      "IgnoreCase" => {
        options.ignore_case = match value {
          Expr::Identifier(v) if v == "True" => true,
          Expr::Identifier(v) if v == "False" => false,
          _ => return None,
        }
      }
      "SimilarityRules" => {
        let Expr::List(rules) = value else {
          return None;
        };
        for rule in rules {
          let (lhs @ Expr::List(pair), score, _) =
            crate::functions::expr_form::rule_parts(rule)?
          else {
            return None;
          };
          if pair.len() != 2 {
            return None;
          }
          let score = crate::functions::math_ast::try_eval_to_f64(score)?;
          options.rules.push((lhs.clone(), score));
        }
      }
      _ => return None,
    }
  }
  Some(options)
}

/// The alignment score of token sequences `a` and `b` with affine gaps: a
/// run of L gap characters costs `gap + L` (each character against a gap
/// scores -1 and opening the run costs the GapPenalty). Global
/// (Needleman–Wunsch) or local (Smith–Waterman, cells floored at 0 and the
/// best cell taken) by `local`; Gotoh's three-table recurrence.
fn affine_alignment_score(
  a: &[String],
  b: &[String],
  options: &AlignmentOptions,
  local: bool,
) -> f64 {
  let (n, m) = (a.len(), b.len());
  let open = options.gap + 1.0;
  let extend = 1.0;
  let neg = f64::NEG_INFINITY;
  // h: best ending anywhere; e: ending in a gap in `a` (consuming b);
  // f: ending in a gap in `b` (consuming a).
  let mut h = vec![vec![0f64; m + 1]; n + 1];
  let mut e = vec![vec![neg; m + 1]; n + 1];
  let mut f = vec![vec![neg; m + 1]; n + 1];
  if !local {
    for i in 1..=n {
      f[i][0] = -(options.gap + i as f64);
      h[i][0] = f[i][0];
    }
    for j in 1..=m {
      e[0][j] = -(options.gap + j as f64);
      h[0][j] = e[0][j];
    }
  }
  let mut best = 0f64;
  for i in 1..=n {
    for j in 1..=m {
      e[i][j] = (h[i][j - 1] - open).max(e[i][j - 1] - extend);
      f[i][j] = (h[i - 1][j] - open).max(f[i - 1][j] - extend);
      let diag = h[i - 1][j - 1] + options.score(&a[i - 1], &b[j - 1]);
      let mut v = diag.max(e[i][j]).max(f[i][j]);
      if local {
        v = v.max(0.0);
        best = best.max(v);
      }
      h[i][j] = v;
    }
  }
  if local { best } else { h[n][m] }
}

/// The tokens of both alignment arguments, lower-cased for IgnoreCase.
fn alignment_token_pair(
  args: &[Expr],
  ignore_case: bool,
) -> (Vec<String>, Vec<String>) {
  let tokens = |e: &Expr| {
    let t = alignment_tokens(e);
    if ignore_case && matches!(e, Expr::String(_)) {
      t.into_iter().map(|c| c.to_lowercase()).collect()
    } else {
      t
    }
  };
  (tokens(&args[0]), tokens(&args[1]))
}

/// NeedlemanWunschSimilarity[s1, s2] - global sequence-alignment score with the
/// default scoring (match +1, mismatch -1, each gap character -1). When one input is
/// empty, wolframscript returns the length of the other. The options
/// GapPenalty, IgnoreCase and SimilarityRules are supported.
pub fn needleman_wunsch_similarity_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Some(options) =
    alignment_similarity_options(args.get(2..).unwrap_or(&[]))
  else {
    return Ok(unevaluated("NeedlemanWunschSimilarity", args));
  };
  let (gap, ignore_case) = (options.gap, options.ignore_case);
  if args.len() < 2 {
    return Ok(unevaluated("NeedlemanWunschSimilarity", args));
  }
  let (a, b) = alignment_token_pair(args, ignore_case);
  let (n, m) = (a.len(), b.len());
  if n == 0 || m == 0 {
    // Only the default scoring's empty-input value is known.
    if gap != 0.0 || !options.rules.is_empty() {
      return Ok(unevaluated("NeedlemanWunschSimilarity", args));
    }
    return Ok(Expr::Real(n.max(m) as f64));
  }
  Ok(Expr::Real(affine_alignment_score(&a, &b, &options, false)))
}

/// SmithWatermanSimilarity[s1, s2] - local sequence-alignment score with the
/// default scoring (match +1, mismatch -1, each gap character -1). Cell scores are
/// floored at 0 and the result is the maximum cell value. The options
/// GapPenalty, IgnoreCase and SimilarityRules are supported.
pub fn smith_waterman_similarity_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Some(options) =
    alignment_similarity_options(args.get(2..).unwrap_or(&[]))
  else {
    return Ok(unevaluated("SmithWatermanSimilarity", args));
  };
  let (gap, ignore_case) = (options.gap, options.ignore_case);
  if args.len() < 2 {
    return Ok(unevaluated("SmithWatermanSimilarity", args));
  }
  let (a, b) = alignment_token_pair(args, ignore_case);
  let _ = gap;
  Ok(Expr::Real(affine_alignment_score(&a, &b, &options, true)))
}

/// DamerauLevenshteinDistance[s1, s2] - like Levenshtein distance but also
/// allows a single transposition of two adjacent characters as a unit cost.
/// Also accepts lists of items (compared by equality).
pub fn damerau_levenshtein_distance_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "DamerauLevenshteinDistance expects at least 2 arguments".into(),
    ));
  }
  let ignore_case = extract_ignore_case(&args[2..]);

  fn to_tokens(expr: &Expr, lower: bool) -> std::vec::Vec<std::string::String> {
    match expr {
      Expr::String(s) => {
        let s = if lower { s.to_lowercase() } else { s.clone() };
        s.chars().map(|c| c.to_string()).collect()
      }
      Expr::List(items) => items.iter().map(expr_to_output).collect(),
      _ => {
        let s = expr_to_str(expr);
        let s = if lower { s.to_lowercase() } else { s };
        s.chars().map(|c| c.to_string()).collect()
      }
    }
  }

  let a = to_tokens(&args[0], ignore_case);
  let b = to_tokens(&args[1], ignore_case);
  let n = a.len();
  let m = b.len();

  // True (unrestricted) Damerau-Levenshtein distance, matching Wolfram. Unlike
  // the Optimal String Alignment variant — which forbids editing any substring
  // more than once and so over-counts cases like "ca" -> "abc" (3 vs 2) — this
  // uses a last-occurrence table so a transposition can interleave with other
  // edits. The matrix is offset by +1 so the algorithm's logical index -1 maps
  // to row/column 0, which holds the "infinity" border (max_dist).
  let max_dist = n + m;
  let mut d = vec![vec![0usize; m + 2]; n + 2];
  d[0][0] = max_dist;
  for i in 0..=n {
    d[i + 1][0] = max_dist; // logical d[i][-1]
    d[i + 1][1] = i; // logical d[i][0]
  }
  for j in 0..=m {
    d[0][j + 1] = max_dist; // logical d[-1][j]
    d[1][j + 1] = j; // logical d[0][j]
  }
  // Last row (1-based) at which each token last appeared in `a`; 0 = never.
  let mut last_seen: std::collections::HashMap<String, usize> =
    std::collections::HashMap::new();
  for i in 1..=n {
    // Column (1-based) of the last token in `b` matched so far in this row.
    let mut db = 0usize;
    for j in 1..=m {
      let k = *last_seen.get(&b[j - 1]).unwrap_or(&0);
      let l = db;
      let cost = if a[i - 1] == b[j - 1] {
        db = j;
        0
      } else {
        1
      };
      // Index mapping: logical d[x][y] is stored at d[x+1][y+1].
      let transposition = d[k][l] + (i - k - 1) + 1 + (j - l - 1);
      d[i + 1][j + 1] = (d[i][j] + cost) // substitution
        .min(d[i + 1][j] + 1) // insertion
        .min(d[i][j + 1] + 1) // deletion
        .min(transposition);
    }
    last_seen.insert(a[i - 1].clone(), i);
  }
  Ok(Expr::Integer(d[n + 1][m + 1] as i128))
}

/// The (start index in `a`, start index in `b`, length) of the longest
/// contiguous run of tokens common to `a` and `b`. Among runs of the maximal
/// length, prefer the earliest occurrence in the longer input (the first
/// input when their lengths tie), then the earliest in the other input. Returns
/// (0, 0, 0) when there is no common token.
fn longest_common_run(a: &[String], b: &[String]) -> (usize, usize, usize) {
  let n = a.len();
  let m = b.len();
  let mut dp = vec![vec![0usize; m + 1]; n + 1];
  let mut max_len = 0usize;
  let mut end_i = 0usize; // end position in `a`
  let mut end_j = 0usize; // end position in `b`
  for i in 1..=n {
    for j in 1..=m {
      if a[i - 1] == b[j - 1] {
        dp[i][j] = dp[i - 1][j - 1] + 1;
        // At equal lengths, end positions and start positions have the
        // same ordering. Wolfram scans the longer input first on ties.
        let position = if n >= m { (i, j) } else { (j, i) };
        let best_position = if n >= m {
          (end_i, end_j)
        } else {
          (end_j, end_i)
        };
        let better = dp[i][j] > max_len
          || (dp[i][j] == max_len && position < best_position);
        if better {
          max_len = dp[i][j];
          end_i = i;
          end_j = j;
        }
      }
    }
  }
  (end_i - max_len, end_j - max_len, max_len)
}

/// Token sequences for LongestCommonSubsequence-family functions: a string's
/// characters or a list's elements (compared by their output form).
fn lcs_tokens(expr: &Expr) -> Option<Vec<String>> {
  match expr {
    Expr::List(items) => Some(items.iter().map(expr_to_output).collect()),
    Expr::String(s) => Some(s.chars().map(|c| c.to_string()).collect()),
    _ => None,
  }
}

/// LongestCommonSubsequence[s1, s2] — Wolfram's LongestCommonSubsequence
/// returns the longest *contiguous* match. Strings yield the matching
/// substring; lists yield the matching sublist of elements.
pub fn longest_common_subsequence_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LongestCommonSubsequence expects exactly 2 arguments".into(),
    ));
  }

  // List inputs compare whole elements and return the matching sublist.
  if let (Expr::List(l1), Expr::List(l2)) = (&args[0], &args[1]) {
    let t1: Vec<String> = l1.iter().map(expr_to_output).collect();
    let t2: Vec<String> = l2.iter().map(expr_to_output).collect();
    let (start, _, len) = longest_common_run(&t1, &t2);
    let sub: Vec<Expr> = l1[start..start + len].to_vec();
    return Ok(Expr::List(sub.into()));
  }

  let s1 = expr_to_str(&args[0]);
  let s2 = expr_to_str(&args[1]);
  let chars1: Vec<char> = s1.chars().collect();
  let chars2: Vec<char> = s2.chars().collect();
  let t1: Vec<String> = chars1
    .iter()
    .map(std::string::ToString::to_string)
    .collect();
  let t2: Vec<String> = chars2
    .iter()
    .map(std::string::ToString::to_string)
    .collect();
  let (start, _, len) = longest_common_run(&t1, &t2);
  let result: String = chars1[start..start + len].iter().collect();
  Ok(Expr::String(result))
}

/// LongestCommonSubsequencePositions[s1, s2] — the 1-indexed inclusive
/// {start, end} spans of the longest common contiguous run within each
/// argument: `{{start1, end1}, {start2, end2}}`. Returns `{}` when there is
/// no common element.
pub fn longest_common_subsequence_positions_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LongestCommonSubsequencePositions expects exactly 2 arguments".into(),
    ));
  }
  let (Some(t1), Some(t2)) = (lcs_tokens(&args[0]), lcs_tokens(&args[1]))
  else {
    return Ok(unevaluated("LongestCommonSubsequencePositions", args));
  };
  let (start1, start2, len) = longest_common_run(&t1, &t2);
  if len == 0 {
    return Ok(Expr::List(vec![].into()));
  }
  let span = |start: usize| {
    Expr::List(
      vec![
        Expr::Integer((start + 1) as i128),
        Expr::Integer((start + len) as i128),
      ]
      .into(),
    )
  };
  Ok(Expr::List(vec![span(start1), span(start2)].into()))
}

/// LongestCommonSequence[s1, s2] — the longest *noncontiguous* common
/// subsequence (classic LCS dynamic programming), distinct from Wolfram's
/// contiguous LongestCommonSubsequence. Strings yield the matching characters
/// as a string; lists yield the matching sublist of elements. Returns an empty
/// string/list when there is no common element.
pub fn longest_common_sequence_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LongestCommonSequence expects exactly 2 arguments".into(),
    ));
  }

  // List inputs compare whole elements and return the matching sublist.
  if let (Expr::List(l1), Expr::List(l2)) = (&args[0], &args[1]) {
    let t1: Vec<String> = l1.iter().map(expr_to_output).collect();
    let t2: Vec<String> = l2.iter().map(expr_to_output).collect();
    let sub: Vec<Expr> = lcs_index_pairs(&t1, &t2)
      .iter()
      .map(|&(i, _)| l1[i].clone())
      .collect();
    return Ok(Expr::List(sub.into()));
  }

  let s1 = expr_to_str(&args[0]);
  let s2 = expr_to_str(&args[1]);
  let chars1: Vec<char> = s1.chars().collect();
  let chars2: Vec<char> = s2.chars().collect();
  let t1: Vec<String> = chars1
    .iter()
    .map(std::string::ToString::to_string)
    .collect();
  let t2: Vec<String> = chars2
    .iter()
    .map(std::string::ToString::to_string)
    .collect();
  let result: String = lcs_index_pairs(&t1, &t2)
    .iter()
    .map(|&(i, _)| chars1[i])
    .collect();
  Ok(Expr::String(result))
}

/// Index pairs (into the first and second sequence) forming the longest
/// common subsequence. Backtracking prefers moving up (decreasing the first
/// index) on ties, matching Wolfram's choice among equal-length results.
fn lcs_index_pairs(t1: &[String], t2: &[String]) -> Vec<(usize, usize)> {
  let m = t1.len();
  let n = t2.len();
  let mut l = vec![vec![0usize; n + 1]; m + 1];
  for i in 1..=m {
    for j in 1..=n {
      l[i][j] = if t1[i - 1] == t2[j - 1] {
        l[i - 1][j - 1] + 1
      } else {
        l[i - 1][j].max(l[i][j - 1])
      };
    }
  }
  let mut idx = Vec::new();
  let (mut i, mut j) = (m, n);
  while i > 0 && j > 0 {
    if t1[i - 1] == t2[j - 1] {
      idx.push((i - 1, j - 1));
      i -= 1;
      j -= 1;
    } else if l[i - 1][j] >= l[i][j - 1] {
      i -= 1;
    } else {
      j -= 1;
    }
  }
  idx.reverse();
  idx
}

/// LongestCommonSequencePositions[s1, s2] — the 1-indexed inclusive
/// {start, end} spans in each argument covering the longest *noncontiguous*
/// common sequence (the positions of what LongestCommonSequence returns):
/// `{spans1, spans2}`. Consecutive matched positions merge into one span.
/// Returns `{}` when there is no common element.
pub fn longest_common_sequence_positions_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "LongestCommonSequencePositions expects exactly 2 arguments".into(),
    ));
  }
  // Wolfram only evaluates for two strings or two lists; mixed or other
  // argument types stay unevaluated.
  let (t1, t2) = match (&args[0], &args[1]) {
    (Expr::String(_), Expr::String(_)) | (Expr::List(_), Expr::List(_)) => {
      (lcs_tokens(&args[0]).unwrap(), lcs_tokens(&args[1]).unwrap())
    }
    _ => {
      return Ok(unevaluated("LongestCommonSequencePositions", args));
    }
  };
  let pairs = lcs_index_pairs(&t1, &t2);
  if pairs.is_empty() {
    return Ok(Expr::List(vec![].into()));
  }
  // Group each side's (sorted) indices into maximal runs of consecutive
  // positions, emitted as 1-indexed inclusive {start, end} spans.
  let spans = |indices: Vec<usize>| {
    let mut result: Vec<Expr> = Vec::new();
    let mut start = indices[0];
    let mut prev = indices[0];
    for &i in &indices[1..] {
      if i != prev + 1 {
        result.push(Expr::List(
          vec![
            Expr::Integer((start + 1) as i128),
            Expr::Integer((prev + 1) as i128),
          ]
          .into(),
        ));
        start = i;
      }
      prev = i;
    }
    result.push(Expr::List(
      vec![
        Expr::Integer((start + 1) as i128),
        Expr::Integer((prev + 1) as i128),
      ]
      .into(),
    ));
    Expr::List(result.into())
  };
  let idx1: Vec<usize> = pairs.iter().map(|&(i, _)| i).collect();
  let idx2: Vec<usize> = pairs.iter().map(|&(_, j)| j).collect();
  Ok(Expr::List(vec![spans(idx1), spans(idx2)].into()))
}

/// SequenceAlignment[s1, s2] — aligns two strings using Needleman-Wunsch
/// Returns a list of matching segments and {diff1, diff2} pairs.
pub fn sequence_alignment_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "SequenceAlignment expects at least 2 arguments".into(),
    ));
  }

  // MergeDifferences -> False keeps each differing position as its own pair
  // instead of merging adjacent mismatches into one.
  let merge_differences = !args[2..].iter().any(|opt| {
    matches!(
      opt,
      Expr::Rule { pattern, replacement }
        if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "MergeDifferences")
          && matches!(replacement.as_ref(), Expr::Identifier(s) if s == "False")
    )
  });

  // Handle both strings and lists. For lists we keep the original elements
  // (`orig1`/`orig2`) so segments can be emitted as element sublists rather
  // than concatenated strings; `chars1`/`chars2` are only used for comparison.
  let (is_string, chars1, chars2, orig1, orig2) = match (&args[0], &args[1]) {
    (Expr::String(s1), Expr::String(s2)) => {
      let c1: Vec<String> = s1.chars().map(|c| c.to_string()).collect();
      let c2: Vec<String> = s2.chars().map(|c| c.to_string()).collect();
      (true, c1, c2, Vec::<Expr>::new(), Vec::<Expr>::new())
    }
    (Expr::List(l1), Expr::List(l2)) => {
      let c1: Vec<String> = l1.iter().map(expr_to_output).collect();
      let c2: Vec<String> = l2.iter().map(expr_to_output).collect();
      let o1: Vec<Expr> = l1.iter().cloned().collect();
      let o2: Vec<Expr> = l2.iter().cloned().collect();
      (false, c1, c2, o1, o2)
    }
    _ => {
      return Ok(unevaluated("SequenceAlignment", args));
    }
  };

  let n = chars1.len();
  let m = chars2.len();

  // Needleman-Wunsch DP with match=1, mismatch=-1, gap=-1
  let mut dp = vec![vec![0i64; m + 1]; n + 1];
  for i in 0..=n {
    dp[i][0] = -(i as i64);
  }
  for j in 0..=m {
    dp[0][j] = -(j as i64);
  }
  for i in 1..=n {
    for j in 1..=m {
      let match_score = if chars1[i - 1] == chars2[j - 1] {
        1
      } else {
        -1
      };
      dp[i][j] = (dp[i - 1][j - 1] + match_score)
        .max(dp[i - 1][j] - 1)
        .max(dp[i][j - 1] - 1);
    }
  }

  // Traceback
  let mut aligned1: Vec<Option<usize>> = Vec::new(); // index into chars1 or None for gap
  let mut aligned2: Vec<Option<usize>> = Vec::new(); // index into chars2 or None for gap
  let (mut i, mut j) = (n, m);
  while i > 0 || j > 0 {
    if i > 0 && j > 0 {
      let match_score = if chars1[i - 1] == chars2[j - 1] {
        1
      } else {
        -1
      };
      if dp[i][j] == dp[i - 1][j - 1] + match_score {
        aligned1.push(Some(i - 1));
        aligned2.push(Some(j - 1));
        i -= 1;
        j -= 1;
        continue;
      }
    }
    if i > 0 && dp[i][j] == dp[i - 1][j] - 1 {
      aligned1.push(Some(i - 1));
      aligned2.push(None);
      i -= 1;
    } else {
      aligned1.push(None);
      aligned2.push(Some(j - 1));
      j -= 1;
    }
  }
  aligned1.reverse();
  aligned2.reverse();

  // Emit a segment from indices into the first (`from_first`) or second
  // sequence: a concatenated string for string input, a sublist of the
  // original elements for list input.
  let make_seg = |idxs: &[usize], from_first: bool| -> Expr {
    if is_string {
      let src = if from_first { &chars1 } else { &chars2 };
      Expr::String(idxs.iter().map(|&x| src[x].clone()).collect::<String>())
    } else {
      let src = if from_first { &orig1 } else { &orig2 };
      Expr::List(
        idxs
          .iter()
          .map(|&x| src[x].clone())
          .collect::<Vec<_>>()
          .into(),
      )
    }
  };

  // Build result segments
  let mut result: Vec<Expr> = Vec::new();
  let mut k = 0;
  let len = aligned1.len();

  while k < len {
    if let (Some(i1), Some(j1)) = (aligned1[k], aligned2[k])
      && chars1[i1] == chars2[j1]
    {
      // Matching segment (both sides identical, so emit one piece).
      let mut idxs = vec![i1];
      k += 1;
      while k < len
        && aligned1[k].is_some()
        && aligned2[k].is_some()
        && chars1[aligned1[k].unwrap()] == chars2[aligned2[k].unwrap()]
      {
        idxs.push(aligned1[k].unwrap());
        k += 1;
      }
      result.push(make_seg(&idxs, true));
      continue;
    }
    // A run of differing columns becomes one {removed, inserted} pair. With
    // MergeDifferences -> True (the default) the whole run merges; with
    // False a run of substitutions and a run of gaps stay separate pairs:
    // "abxcd" vs "aycd" is {"a", {"bx", "y"}, "cd"} by default but
    // {"a", {"b", ""}, {"x", "y"}, "cd"} with False.
    let is_match = |k: usize| match (aligned1[k], aligned2[k]) {
      (Some(a), Some(b)) => chars1[a] == chars2[b],
      _ => false,
    };
    let is_gap = |k: usize| aligned1[k].is_none() || aligned2[k].is_none();
    let run_gap = is_gap(k);
    let mut idx1 = Vec::new();
    let mut idx2 = Vec::new();
    while k < len && !is_match(k) && (merge_differences || is_gap(k) == run_gap)
    {
      if let Some(i1) = aligned1[k] {
        idx1.push(i1);
      }
      if let Some(j1) = aligned2[k] {
        idx2.push(j1);
      }
      k += 1;
    }
    result.push(Expr::List(
      vec![make_seg(&idx1, true), make_seg(&idx2, false)].into(),
    ));
  }

  Ok(Expr::List(result.into()))
}

/// StringPart[s, n] - nth character; StringPart[s, {n1,n2,...}] - multiple characters
pub fn string_part_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "StringPart expects exactly 2 arguments".into(),
    ));
  }
  // A list of strings is handled string by string.
  if let Expr::List(items) = &args[0] {
    let mut per_string = Vec::with_capacity(items.len());
    for item in items {
      let part = string_part_ast(&[item.clone(), args[1].clone()])?;
      // What can be no part at all is no part of any of them.
      let is_part = matches!(
        &args[1],
        Expr::Integer(_) | Expr::List(_) | Expr::BigInteger(_)
      ) || matches!(&args[1], Expr::FunctionCall { name, .. }
          if name == "Span" || name == "UpTo")
        || matches!(&args[1], Expr::Identifier(s) if s == "All");
      if !is_part
        && matches!(&part, Expr::FunctionCall { name, .. } if name == "StringPart")
      {
        return Ok(unevaluated("StringPart", args));
      }
      per_string.push(part);
    }
    return Ok(Expr::List(per_string.into()));
  }
  // A span (`1 ;; 6`, `-1 ;; 1 ;; -2`) picks the characters Part picks
  // from the list of them.
  if matches!(&args[1], Expr::FunctionCall { name, .. } if name == "Span")
    && let Expr::String(_) = &args[0]
  {
    let chars =
      crate::evaluator::evaluate_function_call_ast("Characters", &args[..1])?;
    let picked = crate::quietly(|| {
      crate::evaluator::evaluate_function_call_ast(
        "Part",
        &[chars, args[1].clone()],
      )
    })?;
    if matches!(picked, Expr::List(_)) {
      return Ok(picked);
    }
    if let Expr::FunctionCall { args: bounds, .. } = &args[1]
      && let [from, to, ..] = &bounds[..]
    {
      crate::emit_message(&crate::syntax::format_message_slots(
        "StringPart::take: Cannot take positions {} through {} in {}.",
        &[from, to, &args[0]],
      ));
    }
    return Ok(unevaluated("StringPart", args));
  }
  let s = expr_to_str(&args[0]);
  let chars: Vec<char> = s.chars().collect();
  let len = chars.len() as i128;

  fn resolve_index(n: i128, len: i128) -> Option<usize> {
    let idx = if n > 0 { n - 1 } else { len + n };
    if idx < 0 || idx >= len {
      return None;
    }
    Some(idx as usize)
  }

  // An out-of-range position emits ::partw and leaves the call
  // unevaluated (a recoverable condition in wolframscript, not an
  // evaluation abort). The message shows the offending position spec —
  // the single index, or the whole list when any of its entries is bad.
  let partw_unevaluated = || {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "StringPart::partw: Part ",
      &args[1],
      &format!(" of {s} does not exist."),
    ));
    unevaluated("StringPart", args)
  };

  // A specification that is not a position at all -- a symbol, a real --
  // is a different complaint from one that is simply out of range.
  let pkspec1_unevaluated = || {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "StringPart::pkspec1: The expression ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(&args[1]),
      crate::syntax::MessagePiece::Text(
        " cannot be used as a part specification.".to_string(),
      ),
    ]));
    unevaluated("StringPart", args)
  };

  if let Expr::List(indices) = &args[1] {
    // Inside a list, anything unusable is reported as the whole list
    // not existing rather than as a bad specification.
    let mut result = Vec::new();
    for idx_expr in indices {
      let Ok(n) = expr_to_int(idx_expr) else {
        return Ok(partw_unevaluated());
      };
      let Some(idx) = resolve_index(n, len) else {
        return Ok(partw_unevaluated());
      };
      result.push(Expr::String(chars[idx].to_string()));
    }
    Ok(Expr::List(result.into()))
  } else {
    let Ok(n) = expr_to_int(&args[1]) else {
      return Ok(pkspec1_unevaluated());
    };
    let Some(idx) = resolve_index(n, len) else {
      return Ok(partw_unevaluated());
    };
    Ok(Expr::String(chars[idx].to_string()))
  }
}

/// StringTakeDrop[s, n] - returns {StringTake[s,n], StringDrop[s,n]}
pub fn string_take_drop_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 2 {
    return Err(InterpreterError::EvaluationError(
      "StringTakeDrop expects exactly 2 arguments".into(),
    ));
  }
  // Each string of a list gets its own {taken, dropped} pair, so
  // StringTakeDrop[{"ab"}, 1] is {{"a", "b"}} — not the pair of threaded
  // StringTake / StringDrop results.
  if let Expr::List(items) = &args[0] {
    let mut per_string = Vec::with_capacity(items.len());
    for item in items {
      per_string.push(string_take_drop_ast(&[item.clone(), args[1].clone()])?);
    }
    return Ok(Expr::List(per_string.into()));
  }
  let (taken, dropped) = crate::quietly(|| {
    Ok::<_, InterpreterError>((string_take_ast(args)?, string_drop_ast(args)?))
  })?;
  let left = |e: &Expr, head: &str| matches!(e, Expr::FunctionCall { name, .. } if name == head);
  if left(&taken, "StringTake") || left(&dropped, "StringDrop") {
    let number = crate::functions::list_helpers_ast::expr_to_i128;
    let span = match &args[1] {
      Expr::List(items) => match items.as_slice() {
        [m] => number(m).map(|m| (m, m)),
        [m, n, ..] => number(m).zip(number(n)),
        [] => None,
      },
      one => number(one).map(|n| if n < 0 { (n, -1) } else { (1, n) }),
    };
    match (&args[0], span) {
      (Expr::String(s), Some((m, n))) => crate::emit_message(&format!(
        "StringTakeDrop::take: Cannot take positions {m} through {n} in {s}."
      )),
      (Expr::String(_), None) => emit_seqs("StringTakeDrop", args),
      _ => emit_strse("StringTakeDrop", args),
    }
    return Ok(unevaluated("StringTakeDrop", args));
  }
  Ok(Expr::List(vec![taken, dropped].into()))
}

/// HammingDistance[s1, s2] - number of positions where characters differ.
/// Also accepts an IgnoreCase -> True option.
pub fn hamming_distance_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() < 2 {
    return Err(InterpreterError::EvaluationError(
      "HammingDistance expects at least 2 arguments".into(),
    ));
  }
  if let Some(extra) = args[2..].iter().find(|e| {
    !matches!(
      e,
      Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::List(_)
    )
  }) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "HammingDistance::nonopt: Options expected (instead of ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(extra),
      crate::syntax::MessagePiece::Text(") beyond position 2 in ".to_string()),
      crate::syntax::MessagePiece::Expr(&unevaluated("HammingDistance", args)),
      crate::syntax::MessagePiece::Text(
        ". An option must be a rule or a list of rules.".to_string(),
      ),
    ]));
    return Ok(unevaluated("HammingDistance", args));
  }
  // Two strings compare characters (IgnoreCase applies); two vectors compare
  // elements with SameQ (IgnoreCase does not reach string elements). Any
  // other pairing — mixed kinds, nested lists, non-string atoms — stays
  // unevaluated without a message.
  let distance: Option<usize> = match (&args[0], &args[1]) {
    (Expr::String(s1), Expr::String(s2)) => {
      let ignore_case = extract_ignore_case(&args[2..]);
      let (s1, s2) = if ignore_case {
        (s1.to_lowercase(), s2.to_lowercase())
      } else {
        (s1.clone(), s2.clone())
      };
      let chars1: Vec<char> = s1.chars().collect();
      let chars2: Vec<char> = s2.chars().collect();
      (chars1.len() == chars2.len()).then(|| {
        chars1
          .iter()
          .zip(chars2.iter())
          .filter(|(a, b)| a != b)
          .count()
      })
    }
    (Expr::List(v1), Expr::List(v2)) => {
      if v1
        .iter()
        .chain(v2.iter())
        .any(|e| matches!(e, Expr::List(_)))
      {
        return Ok(unevaluated("HammingDistance", args));
      }
      (v1.len() == v2.len()).then(|| {
        v1.iter()
          .zip(v2.iter())
          .filter(|(a, b)| {
            !matches!(
              crate::functions::boolean_ast::same_q_ast(&[
                (*a).clone(),
                (*b).clone()
              ]),
              Ok(Expr::Identifier(ref t)) if t == "True"
            )
          })
          .count()
      })
    }
    _ => return Ok(unevaluated("HammingDistance", args)),
  };

  if let Some(d) = distance {
    Ok(Expr::Integer(d as i128))
  } else {
    // Recoverable in wolframscript: ::idim plus the unevaluated call, not
    // an evaluation abort.
    crate::emit_message(&format!(
      "HammingDistance::idim: {} and {} must have the same length.",
      expr_to_str(&args[0]),
      expr_to_str(&args[1])
    ));
    Ok(unevaluated("HammingDistance", args))
  }
}

/// Tokenize a string into words the way TextWords/WordCounts do: split on
/// whitespace, then trim leading and trailing non-alphanumeric characters from
/// each token (internal hyphens/apostrophes are kept, e.g. "YT-1300",
/// "don't"). Empty results (pure punctuation) are dropped.
pub fn text_word_tokens(s: &str) -> Vec<String> {
  s.split_whitespace()
    .map(|tok| tok.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
    .filter(|w| !w.is_empty())
    .collect()
}

// ─── DeleteStopwords ──────────────────────────────────────────────

/// The default English stopword list: articles, pronouns, prepositions,
/// conjunctions, and forms of common auxiliary/modal verbs.
static STOPWORDS: LazyLock<std::collections::HashSet<&'static str>> =
  LazyLock::new(|| {
    [
      "a",
      "about",
      "above",
      "after",
      "again",
      "against",
      "all",
      "am",
      "an",
      "and",
      "any",
      "are",
      "aren't",
      "as",
      "at",
      "be",
      "because",
      "been",
      "before",
      "being",
      "below",
      "between",
      "both",
      "but",
      "by",
      "can",
      "can't",
      "cannot",
      "could",
      "couldn't",
      "did",
      "didn't",
      "do",
      "does",
      "doesn't",
      "doing",
      "don't",
      "down",
      "during",
      "each",
      "few",
      "for",
      "from",
      "further",
      "had",
      "hadn't",
      "has",
      "hasn't",
      "have",
      "haven't",
      "having",
      "he",
      "he'd",
      "he'll",
      "he's",
      "her",
      "here",
      "here's",
      "hers",
      "herself",
      "him",
      "himself",
      "his",
      "how",
      "how's",
      "i",
      "i'd",
      "i'll",
      "i'm",
      "i've",
      "if",
      "in",
      "into",
      "is",
      "isn't",
      "it",
      "it's",
      "its",
      "itself",
      "let's",
      "me",
      "more",
      "most",
      "mustn't",
      "my",
      "myself",
      "no",
      "nor",
      "not",
      "of",
      "off",
      "on",
      "once",
      "only",
      "or",
      "other",
      "ought",
      "our",
      "ours",
      "ourselves",
      "out",
      "over",
      "own",
      "same",
      "shan't",
      "she",
      "she'd",
      "she'll",
      "she's",
      "should",
      "shouldn't",
      "so",
      "some",
      "such",
      "than",
      "that",
      "that's",
      "the",
      "their",
      "theirs",
      "them",
      "themselves",
      "then",
      "there",
      "there's",
      "these",
      "they",
      "they'd",
      "they'll",
      "they're",
      "they've",
      "this",
      "those",
      "through",
      "to",
      "too",
      "under",
      "until",
      "up",
      "very",
      "was",
      "wasn't",
      "we",
      "we'd",
      "we'll",
      "we're",
      "we've",
      "were",
      "weren't",
      "what",
      "what's",
      "when",
      "when's",
      "where",
      "where's",
      "which",
      "while",
      "who",
      "who's",
      "whom",
      "why",
      "why's",
      "with",
      "won't",
      "would",
      "wouldn't",
      "you",
      "you'd",
      "you'll",
      "you're",
      "you've",
      "your",
      "yours",
      "yourself",
      "yourselves",
    ]
    .into_iter()
    .collect()
  });

fn is_stopword(word: &str) -> bool {
  let trimmed = word.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'');
  !trimmed.is_empty() && STOPWORDS.contains(trimmed.to_lowercase().as_str())
}

/// DeleteStopwords[text] - deletes stopwords ("the", "a", "of", ...) from a
/// string or a list of words. Membership is case-insensitive.
///
/// In a string only the *words* go; everything between them — spaces and
/// punctuation alike — stays exactly where it was, so a deleted word leaves
/// its surrounding whitespace behind: `"the cat sat on the mat"` becomes
/// `" cat sat   mat"`, matching wolframscript.
///
/// Anything that is not a string or a list of strings (an association of
/// word counts, a number, …) is a `DeleteStopwords::strse` error.
pub fn delete_stopwords_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  fn strse(args: &[Expr]) -> Expr {
    let call = unevaluated("DeleteStopwords", args);
    crate::emit_message_to_stdout(&crate::syntax::format_message_with_expr(
      "DeleteStopwords::strse: A string or list of strings is expected at position 1 in ",
      &call,
      ".",
    ));
    call
  }
  match &args[0] {
    Expr::String(s) => {
      let is_word_char = |c: char| c.is_alphanumeric() || c == '\'';
      let mut out = String::with_capacity(s.len());
      let mut word = String::new();
      let flush = |word: &mut String, out: &mut String| {
        if !word.is_empty() {
          if !is_stopword(word) {
            out.push_str(word);
          }
          word.clear();
        }
      };
      for ch in s.chars() {
        if is_word_char(ch) {
          word.push(ch);
        } else {
          flush(&mut word, &mut out);
          out.push(ch);
        }
      }
      flush(&mut word, &mut out);
      Ok(Expr::String(out))
    }
    Expr::List(items) => {
      if !items.iter().all(|i| matches!(i, Expr::String(_))) {
        return Ok(strse(args));
      }
      let kept: Vec<Expr> = items
        .iter()
        .filter(|item| !matches!(item, Expr::String(s) if is_stopword(s)))
        .cloned()
        .collect();
      Ok(Expr::List(kept.into()))
    }
    _ => Ok(strse(args)),
  }
}

/// WordCounts[s] - counts of words; WordCounts[s, n] - counts of word n-grams
/// (keyed by lists of n words). Sorted by count descending, then by last
/// occurrence descending, matching wolframscript.
/// WordFrequency[text, word] - the fraction of words in `text` equal to
/// `word` (a Real). `word` may be a list, giving an association of fractions.
/// Case-sensitive by default; `IgnoreCase -> True` folds case.
pub fn word_frequency_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || Ok(unevaluated("WordFrequency", args));
  let s = expr_to_str(&args[0]);
  let ignore_case = extract_ignore_case(&args[2..]);
  let words = text_word_tokens(&s);
  let total = words.len();
  // The third argument asks for each spelling of the words on its own.
  match args.get(2) {
    None => {}
    Some(e) if crate::syntax::is_rule_expr(e) => {}
    Some(Expr::String(kind)) if kind == "CaseVariants" => {
      let targets: Vec<&Expr> = match &args[1] {
        Expr::List(items) => items.iter().collect(),
        one => vec![one],
      };
      let mut spellings: Vec<(String, usize)> = Vec::new();
      for target in targets {
        let Expr::String(target) = target else {
          return unevaluated();
        };
        for w in &words {
          if w.to_lowercase() != target.to_lowercase() {
            continue;
          }
          match spellings.iter_mut().find(|(s, _)| s == w) {
            Some(found) => found.1 += 1,
            None => spellings.push((w.clone(), 1)),
          }
        }
      }
      return Ok(Expr::Association(
        spellings
          .into_iter()
          .map(|(w, n)| (Expr::String(w), Expr::Real(n as f64 / total as f64)))
          .collect(),
      ));
    }
    Some(_) => {
      crate::emit_message(
        "WordFrequency::arg3: The third argument is expected to be a \
         string: \"CaseVariants\".",
      );
      return unevaluated();
    }
  }

  let frequency = |target: &str| -> f64 {
    if total == 0 {
      return 0.0;
    }
    let count = words
      .iter()
      .filter(|w| {
        if ignore_case {
          w.to_lowercase() == target.to_lowercase()
        } else {
          w.as_str() == target
        }
      })
      .count();
    count as f64 / total as f64
  };

  match &args[1] {
    Expr::String(word) => Ok(Expr::Real(frequency(word))),
    Expr::List(items) => {
      let mut pairs = Vec::with_capacity(items.len());
      for item in items {
        match item {
          Expr::String(w) => {
            pairs.push((Expr::String(w.clone()), Expr::Real(frequency(w))));
          }
          _ => return unevaluated(),
        }
      }
      Ok(Expr::Association(pairs))
    }
    _ => unevaluated(),
  }
}

pub fn word_counts_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // A string, or a list of strings counted one by one; a count of n-grams
  // that is an integer. Anything else is `::arg1`/`::arg2`, each reported.
  let text_ok = match &args[0] {
    Expr::String(_) => true,
    Expr::List(items) => items.iter().all(|i| matches!(i, Expr::String(_))),
    _ => false,
  };
  let count_ok = args.get(1).is_none_or(|n| matches!(n, Expr::Integer(_)));
  if !text_ok {
    crate::emit_message(
      "WordCounts::arg1: String or list of strings expected in position 1.",
    );
  }
  if !count_ok {
    crate::emit_message(
      "WordCounts::arg2: Positive integer expected in position 2.",
    );
  }
  if !text_ok || !count_ok {
    return Ok(unevaluated("WordCounts", args));
  }
  if let Expr::List(items) = &args[0] {
    return Ok(Expr::List(
      items
        .iter()
        .map(|item| {
          let mut one = args.to_vec();
          one[0] = item.clone();
          word_counts_ast(&one)
        })
        .collect::<Result<_, _>>()?,
    ));
  }
  let s = expr_to_str(&args[0]);
  let n = if args.len() == 2 {
    let n = expr_to_int(&args[1])?;
    if n < 1 {
      return Ok(Expr::Association(Vec::new()));
    }
    // Single words are counted as words, not as one-word lists.
    (n > 1).then_some(n as usize)
  } else {
    None
  };

  let words = text_word_tokens(&s);

  // Build the units to count: single words, or n-grams as word lists.
  // Each unit carries a dedup key (the joined words) and its display Expr.
  let units: Vec<(String, Expr)> = match n {
    None => words
      .iter()
      .map(|w| (w.clone(), Expr::String(w.clone())))
      .collect(),
    Some(n) => {
      if words.len() < n {
        Vec::new()
      } else {
        (0..=words.len() - n)
          .map(|i| {
            let gram = &words[i..i + n];
            let key = gram.join("\u{0}");
            let list = Expr::List(
              gram.iter().map(|w| Expr::String(w.clone())).collect(),
            );
            (key, list)
          })
          .collect()
      }
    }
  };

  // Count, tracking count and last position, preserving first display Expr.
  let mut counts: Vec<(Expr, i128, usize)> = Vec::new();
  let mut seen: std::collections::HashMap<String, usize> =
    std::collections::HashMap::new();
  for (pos, (key, disp)) in units.into_iter().enumerate() {
    if let Some(&idx) = seen.get(&key) {
      counts[idx].1 += 1;
      counts[idx].2 = pos;
    } else {
      seen.insert(key, counts.len());
      counts.push((disp, 1, pos));
    }
  }
  // Sort by count descending, then by last position descending.
  counts.sort_by(|a, b| b.1.cmp(&a.1).then(b.2.cmp(&a.2)));
  Ok(Expr::Association(
    counts
      .into_iter()
      .map(|(disp, count, _)| (disp, Expr::Integer(count)))
      .collect(),
  ))
}

/// Build an association of n-gram counts in first-occurrence order (the order
/// Counts uses), as the two-argument CharacterCounts/LetterCounts forms do.
fn ngram_counts(grams: Vec<String>) -> Expr {
  let mut counts: Vec<(String, i128)> = Vec::new();
  let mut seen: std::collections::HashMap<String, usize> =
    std::collections::HashMap::new();
  for g in grams {
    if let Some(&idx) = seen.get(&g) {
      counts[idx].1 += 1;
    } else {
      seen.insert(g.clone(), counts.len());
      counts.push((g, 1));
    }
  }
  Expr::Association(
    counts
      .into_iter()
      .map(|(g, n)| (Expr::String(g), Expr::Integer(n)))
      .collect(),
  )
}

/// Sliding window n-grams (length `n`) over a slice of characters.
fn char_ngrams(chars: &[char], n: usize) -> Vec<String> {
  if n == 0 || chars.len() < n {
    return Vec::new();
  }
  (0..=chars.len() - n)
    .map(|i| chars[i..i + n].iter().collect())
    .collect()
}

/// CharacterCounts[s, n] - counts of length-n character n-grams (sliding window
/// over all characters), in first-occurrence order.
pub fn character_counts_ngram_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // Thread over a list of strings: each string gets its own n-gram counts.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|s| character_counts_ngram_ast(&[s.clone(), args[1].clone()]))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let s = expr_to_str(&args[0]);
  // The n-gram length has to be a positive whole number; note that this
  // message names no call.
  let Some(n) = expr_to_int(&args[1]).ok().filter(|n| *n >= 1) else {
    crate::emit_message(
      "CharacterCounts::arg2: Positive integer expected in position 2.",
    );
    return Ok(unevaluated("CharacterCounts", args));
  };
  if n == 1 {
    return character_counts_ast(&args[0..1]);
  }
  let chars: Vec<char> = s.chars().collect();
  Ok(ngram_counts(char_ngrams(&chars, n as usize)))
}

/// LetterCounts[s] - association of letter (alphabetic) frequencies, sorted by
/// count descending then by last position descending.
pub fn letter_counts_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Thread over a list of strings: LetterCounts[{s1, …}] = {LetterCounts[s1], …}.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|s| letter_counts_ast(std::slice::from_ref(s)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  Ok(letter_counts_of(&expr_to_str(&args[0]), &[]))
}

/// Counts of the letters of `s`, plus the characters `extra`, sorted by
/// count descending then by last first-occurrence.
fn letter_counts_of(s: &str, extra: &[char]) -> Expr {
  // Count letters preserving first-occurrence order.
  let mut counts: Vec<(char, i128)> = Vec::new();
  let mut seen: std::collections::HashMap<char, usize> =
    std::collections::HashMap::new();
  for ch in s.chars() {
    if ch.is_alphabetic() || extra.contains(&ch) {
      if let Some(&idx) = seen.get(&ch) {
        counts[idx].1 += 1;
      } else {
        seen.insert(ch, counts.len());
        counts.push((ch, 1));
      }
    }
  }
  // Sort by frequency descending, breaking ties by reverse first-occurrence
  // (reverse, then stable-sort), matching CharacterCounts and wolframscript.
  counts.reverse();
  counts.sort_by_key(|c| std::cmp::Reverse(c.1));
  Expr::Association(
    counts
      .into_iter()
      .map(|(ch, count)| (Expr::String(ch.to_string()), Expr::Integer(count)))
      .collect(),
  )
}

/// LetterCounts[s, n] - counts of length-n letter n-grams. Non-letter
/// characters break the sliding window (n-grams never span them), in
/// first-occurrence order.
pub fn letter_counts_ngram_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  // An n-gram length that is no positive integer refuses the call before
  // any threading; anything but a single string is then refused too.
  // So does a third argument that is no list of single characters.
  let bad_length = expr_to_int(&args[1]).ok().is_none_or(|n| n < 1);
  let bad_letters = args.get(2).is_some_and(|c| {
    !matches!(c, Expr::List(items) if items.iter().all(
      |i| matches!(i, Expr::String(s) if s.chars().count() == 1)))
  });
  if bad_length || bad_letters {
    if !matches!(&args[0], Expr::String(_)) {
      crate::emit_message(
        "LetterCounts::arg1: String or list of strings expected in position 1.",
      );
    }
    if bad_length {
      crate::emit_message(
        "LetterCounts::arg2: Positive integer expected in position 2.",
      );
    }
    if bad_letters {
      crate::emit_message(
        "LetterCounts::arg3: List of characters expected in position 3.",
      );
    }
    return Ok(unevaluated("LetterCounts", args));
  }
  // Thread over a list of strings: each string gets its own n-gram counts.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|s| {
        let mut one = args.to_vec();
        one[0] = s.clone();
        letter_counts_ngram_ast(&one)
      })
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  // LetterCounts[s, n, {"c1", …}]: the single characters ci count as
  // letters too.
  let extra: Vec<char> = match args.get(2) {
    None => Vec::new(),
    Some(Expr::List(items)) => {
      let mut chars = Vec::with_capacity(items.len());
      for item in items {
        let Expr::String(c) = item else {
          return Ok(unevaluated("LetterCounts", args));
        };
        let mut it = c.chars();
        let (Some(ch), None) = (it.next(), it.next()) else {
          return Ok(unevaluated("LetterCounts", args));
        };
        chars.push(ch);
      }
      chars
    }
    Some(_) => return Ok(unevaluated("LetterCounts", args)),
  };
  let s = expr_to_str(&args[0]);
  // The n-gram length has to be a positive whole number; note that this
  // message names no call.
  let Some(n) = expr_to_int(&args[1]).ok().filter(|n| *n >= 1) else {
    return Ok(unevaluated("LetterCounts", args));
  };
  if n == 1 {
    return Ok(letter_counts_of(&s, &extra));
  }
  let n = n as usize;
  let mut grams: Vec<String> = Vec::new();
  // Split into maximal runs of alphabetic characters and take n-grams in each.
  let mut run: Vec<char> = Vec::new();
  let flush = |run: &mut Vec<char>, grams: &mut Vec<String>| {
    if !run.is_empty() {
      grams.extend(char_ngrams(run, n));
      run.clear();
    }
  };
  for c in s.chars() {
    if c.is_alphabetic() || extra.contains(&c) {
      run.push(c);
    } else {
      flush(&mut run, &mut grams);
    }
  }
  flush(&mut run, &mut grams);
  Ok(ngram_counts(grams))
}

/// CharacterCounts[s] - association of character frequencies, sorted by frequency descending
pub fn character_counts_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "CharacterCounts expects exactly 1 argument".into(),
    ));
  }
  // Thread over a list of strings: one association per string.
  if let Expr::List(items) = &args[0] {
    let results: Result<Vec<Expr>, InterpreterError> = items
      .iter()
      .map(|s| character_counts_ast(std::slice::from_ref(s)))
      .collect();
    return Ok(Expr::List(results?.into()));
  }
  let s = expr_to_str(&args[0]);

  // Count characters preserving first-occurrence order
  let mut counts: Vec<(char, i128)> = Vec::new();
  let mut seen: std::collections::HashMap<char, usize> =
    std::collections::HashMap::new();
  for c in s.chars() {
    if let Some(&idx) = seen.get(&c) {
      counts[idx].1 += 1;
    } else {
      seen.insert(c, counts.len());
      counts.push((c, 1));
    }
  }

  // Sort by frequency descending, then by reverse first-occurrence for ties
  // (reverse the list, then stable-sort by frequency descending)
  counts.reverse();
  counts.sort_by_key(|c| std::cmp::Reverse(c.1));

  let items: Vec<(Expr, Expr)> = counts
    .into_iter()
    .map(|(c, n)| (Expr::String(c.to_string()), Expr::Integer(n)))
    .collect();
  Ok(Expr::Association(items))
}

/// RemoveDiacritics[s] - remove diacritical marks from string
pub fn remove_diacritics_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(
      "RemoveDiacritics expects exactly 1 argument".into(),
    ));
  }
  let s = expr_to_str(&args[0]);
  Ok(Expr::String(strip_diacritics(&s)))
}

/// Remove the diacritics of every character: NFD-decompose, then drop the
/// combining marks (Unicode category Mn).
pub fn strip_diacritics(s: &str) -> String {
  use unicode_normalization::UnicodeNormalization;
  s.nfd().filter(|c| !is_combining_mark(*c)).collect()
}

/// The lower-case letters of `Alphabet[lang]`, or `None` for a language
/// without a known alphabet.
pub fn language_alphabet(lang: &str) -> Option<Vec<char>> {
  let letters = crate::evaluator::evaluate_function_call_ast(
    "Alphabet",
    &[Expr::String(lang.to_string())],
  )
  .ok()?;
  let Expr::List(items) = &letters else {
    return None;
  };
  let mut out = Vec::with_capacity(items.len());
  for item in items {
    let Expr::String(l) = item else {
      return None;
    };
    let mut chars = l.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else {
      return None;
    };
    out.push(c);
  }
  if out.is_empty() { None } else { Some(out) }
}

/// RemoveDiacritics[s, Language -> lang]: letters of the language's own
/// alphabet (such as the Spanish ñ) keep their marks.
pub fn remove_diacritics_language_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let lang = match crate::functions::expr_form::rule_parts(&args[1]) {
    Some((Expr::Identifier(opt), Expr::String(lang), _))
      if opt == "Language" =>
    {
      lang
    }
    _ => return Ok(unevaluated("RemoveDiacritics", args)),
  };
  let Expr::String(s) = &args[0] else {
    return Ok(unevaluated("RemoveDiacritics", args));
  };
  let Some(alphabet) = language_alphabet(lang) else {
    return Ok(unevaluated("RemoveDiacritics", args));
  };
  let result: String = s
    .chars()
    .map(|c| {
      let in_alphabet = c.to_lowercase().all(|l| alphabet.contains(&l));
      if in_alphabet {
        c.to_string()
      } else {
        strip_diacritics(&c.to_string())
      }
    })
    .collect();
  Ok(Expr::String(result))
}

/// Check if a character is a Unicode combining mark (category Mn/Mc/Me)
fn is_combining_mark(c: char) -> bool {
  let cp = c as u32;
  // Combining Diacritical Marks: U+0300..U+036F
  // Combining Diacritical Marks Extended: U+1AB0..U+1AFF
  // Combining Diacritical Marks Supplement: U+1DC0..U+1DFF
  // Combining Diacritical Marks for Symbols: U+20D0..U+20FF
  // Combining Half Marks: U+FE20..U+FE2F
  (0x0300..=0x036F).contains(&cp)
    || (0x1AB0..=0x1AFF).contains(&cp)
    || (0x1DC0..=0x1DFF).contains(&cp)
    || (0x20D0..=0x20FF).contains(&cp)
    || (0xFE20..=0xFE2F).contains(&cp)
}

/// StringRotateLeft[s] or StringRotateLeft[s, n] - rotate characters left
pub fn string_rotate_left_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "StringRotateLeft expects 1 or 2 arguments".into(),
    ));
  }
  let s = expr_to_str(&args[0]);
  let n = if args.len() == 2 {
    if let Ok(n) = expr_to_int(&args[1]) {
      n
    } else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "StringRotateLeft::int: Integer expected at position 2 in ",
        &unevaluated("StringRotateLeft", args),
        ".",
      ));
      return Ok(unevaluated("StringRotateLeft", args));
    }
  } else {
    1
  };

  let chars: Vec<char> = s.chars().collect();
  if chars.is_empty() {
    return Ok(Expr::String(s));
  }

  let len = chars.len();
  let shift = ((n % len as i128) + len as i128) as usize % len;
  let mut result: Vec<char> = Vec::with_capacity(len);
  result.extend_from_slice(&chars[shift..]);
  result.extend_from_slice(&chars[..shift]);
  Ok(Expr::String(result.into_iter().collect()))
}

/// StringRotateRight[s] or StringRotateRight[s, n] - rotate characters right
pub fn string_rotate_right_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "StringRotateRight expects 1 or 2 arguments".into(),
    ));
  }
  let s = expr_to_str(&args[0]);
  let n = if args.len() == 2 {
    if let Ok(n) = expr_to_int(&args[1]) {
      n
    } else {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "StringRotateRight::int: Integer expected at position 2 in ",
        &unevaluated("StringRotateRight", args),
        ".",
      ));
      return Ok(unevaluated("StringRotateRight", args));
    }
  } else {
    1
  };

  // Rotate right by n = rotate left by -n
  let chars: Vec<char> = s.chars().collect();
  if chars.is_empty() {
    return Ok(Expr::String(s));
  }

  let len = chars.len();
  let shift = ((-(n % len as i128) % len as i128) + len as i128) as usize % len;
  let mut result: Vec<char> = Vec::with_capacity(len);
  result.extend_from_slice(&chars[shift..]);
  result.extend_from_slice(&chars[..shift]);
  Ok(Expr::String(result.into_iter().collect()))
}

/// Letters a language sorts as letters of their own, as (letter, primary
/// weight) pairs. The weights are those of `collation_key`, so a weight just
/// above `'z' * 4` places the letter after z, and `'n' * 4 + 1` places it
/// between n and o. Variants that share a primary weight (Swedish ä and æ)
/// are told apart by the secondary key.
fn collation_tailoring(lang: &str) -> Option<Vec<(char, u32)>> {
  let after_z = 'z' as u32 * 4;
  match lang {
    "English" => Some(Vec::new()),
    "Swedish" => Some(vec![
      ('å', after_z + 1),
      ('ä', after_z + 2),
      ('æ', after_z + 2),
      ('ö', after_z + 3),
      ('ø', after_z + 3),
    ]),
    "Spanish" => Some(vec![('ñ', 'n' as u32 * 4 + 1)]),
    _ => None,
  }
}

/// Collation key of `s`: letters compared case- and accent-blind first
/// (ligatures expanded, æ as ae), then by their accents, then by case with
/// lower case first.
fn collation_key(
  s: &str,
  tailoring: &[(char, u32)],
) -> (Vec<u32>, Vec<u32>, Vec<u8>) {
  let (mut primary, mut secondary, mut tertiary) =
    (Vec::new(), Vec::new(), Vec::new());
  for c in s.chars() {
    let lower: String = c.to_lowercase().collect();
    tertiary.push(u8::from(c.is_uppercase()));
    secondary.extend(lower.chars().map(|l| l as u32));
    let mut lc = lower.chars();
    if let (Some(l), None) = (lc.next(), lc.next())
      && let Some(&(_, w)) = tailoring.iter().find(|(t, _)| *t == l)
    {
      primary.push(w);
      continue;
    }
    for b in strip_diacritics(&lower).chars() {
      let expanded: &[char] = match b {
        'æ' => &['a', 'e'],
        'œ' => &['o', 'e'],
        'ß' => &['s', 's'],
        'ø' => &['o'],
        'đ' => &['d'],
        'ł' => &['l'],
        _ => std::slice::from_ref(&b),
      };
      primary.extend(expanded.iter().map(|&e| e as u32 * 4));
    }
  }
  (primary, secondary, tertiary)
}

/// AlphabeticSort[list] / AlphabeticSort[list, lang]: alphabetical order of
/// strings with lower case before upper case (the "LowerFirst" case ordering
/// of English, Swedish and Spanish), using the language's own letters.
pub fn alphabetic_sort_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let lang = match args {
    [_] => "English",
    [_, Expr::String(lang)] => lang.as_str(),
    [_, Expr::List(_) | Expr::Integer(_) | Expr::Real(_)] => "",
    _ => return Ok(unevaluated("AlphabeticSort", args)),
  };
  let Some(tailoring) = collation_tailoring(lang) else {
    crate::emit_message(&crate::syntax::format_message_slots(
      "AlphabeticSort::nalph: The alphabet {} is not known or not available.",
      &[&args[1]],
    ));
    return Ok(unevaluated("AlphabeticSort", args));
  };
  match &args[0] {
    Expr::List(items) => {
      let mut keyed: Vec<_> = items
        .iter()
        .map(|item| {
          let text = match item {
            Expr::String(s) => s.clone(),
            other => expr_to_string(other),
          };
          (collation_key(&text, &tailoring), item.clone())
        })
        .collect();
      keyed.sort_by(|a, b| a.0.cmp(&b.0));
      Ok(Expr::List(keyed.into_iter().map(|(_, e)| e).collect()))
    }
    // A non-list (such as an undefined symbol) stays unevaluated.
    _ => Ok(unevaluated("AlphabeticSort", args)),
  }
}

/// Hash[s] or Hash[s, type] or Hash[s, type, format]
/// Standard IEEE 802.3 CRC-32 (the zlib/PNG variant, polynomial 0xEDB88320).
fn crc32(data: &[u8]) -> u32 {
  let mut crc: u32 = 0xFFFF_FFFF;
  for &byte in data {
    crc ^= byte as u32;
    for _ in 0..8 {
      crc = if crc & 1 != 0 {
        (crc >> 1) ^ 0xEDB8_8320
      } else {
        crc >> 1
      };
    }
  }
  !crc
}

/// Adler-32 checksum (RFC 1950).
fn adler32(data: &[u8]) -> u32 {
  const MOD: u32 = 65521;
  let mut a: u32 = 1;
  let mut b: u32 = 0;
  for &byte in data {
    a = (a + byte as u32) % MOD;
    b = (b + a) % MOD;
  }
  (b << 16) | a
}

/// MD2 message digest (RFC 1319). Returns the 16-byte digest.
fn md2(data: &[u8]) -> [u8; 16] {
  // S-table: a fixed permutation of 0..255 derived from the digits of pi.
  const S: [u8; 256] = [
    41, 46, 67, 201, 162, 216, 124, 1, 61, 54, 84, 161, 236, 240, 6, 19, 98,
    167, 5, 243, 192, 199, 115, 140, 152, 147, 43, 217, 188, 76, 130, 202, 30,
    155, 87, 60, 253, 212, 224, 22, 103, 66, 111, 24, 138, 23, 229, 18, 190,
    78, 196, 214, 218, 158, 222, 73, 160, 251, 245, 142, 187, 47, 238, 122,
    169, 104, 121, 145, 21, 178, 7, 63, 148, 194, 16, 137, 11, 34, 95, 33, 128,
    127, 93, 154, 90, 144, 50, 39, 53, 62, 204, 231, 191, 247, 151, 3, 255, 25,
    48, 179, 72, 165, 181, 209, 215, 94, 146, 42, 172, 86, 170, 198, 79, 184,
    56, 210, 150, 164, 125, 182, 118, 252, 107, 226, 156, 116, 4, 241, 69, 157,
    112, 89, 100, 113, 135, 32, 134, 91, 207, 101, 230, 45, 168, 2, 27, 96, 37,
    173, 174, 176, 185, 246, 28, 70, 97, 105, 52, 64, 126, 15, 85, 71, 163, 35,
    221, 81, 175, 58, 195, 92, 249, 206, 186, 197, 234, 38, 44, 83, 13, 110,
    133, 40, 132, 9, 211, 223, 205, 244, 65, 129, 77, 82, 106, 220, 55, 200,
    108, 193, 171, 250, 36, 225, 123, 8, 12, 189, 177, 74, 120, 136, 149, 139,
    227, 99, 232, 109, 233, 203, 213, 254, 59, 0, 29, 57, 242, 239, 183, 14,
    102, 88, 208, 228, 166, 119, 114, 248, 235, 117, 75, 10, 49, 68, 80, 180,
    143, 237, 31, 26, 219, 153, 141, 51, 159, 17, 131, 20,
  ];

  // Pad so the length is a multiple of 16; the pad byte equals the pad length.
  let mut msg = data.to_vec();
  let pad = 16 - (msg.len() % 16);
  msg.extend(std::iter::repeat_n(pad as u8, pad));

  // Append the 16-byte checksum.
  let mut checksum = [0u8; 16];
  let mut l = 0u8;
  for block in msg.chunks(16) {
    for j in 0..16 {
      let c = block[j];
      checksum[j] ^= S[(c ^ l) as usize];
      l = checksum[j];
    }
  }
  msg.extend_from_slice(&checksum);

  // Compute the digest from the 48-byte state X.
  let mut x = [0u8; 48];
  for block in msg.chunks(16) {
    for j in 0..16 {
      x[16 + j] = block[j];
      x[32 + j] = x[16 + j] ^ x[j];
    }
    let mut t = 0u8;
    for j in 0..18 {
      for k in 0..48 {
        x[k] ^= S[t as usize];
        t = x[k];
      }
      t = t.wrapping_add(j as u8);
    }
  }

  let mut out = [0u8; 16];
  out.copy_from_slice(&x[0..16]);
  out
}

pub fn hash_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 3 {
    return Err(InterpreterError::EvaluationError(
      "Hash expects 1, 2, or 3 arguments".into(),
    ));
  }

  let hash_type = if args.len() >= 2 {
    expr_to_str(&args[1])
  } else {
    "Expression".to_string()
  };

  // For the default Expression hash, hash the expression's InputForm representation
  if hash_type == "Expression" {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let repr = expr_to_string(&args[0]);
    let mut hasher = DefaultHasher::new();
    repr.hash(&mut hasher);
    let h = hasher.finish();
    return Ok(Expr::Integer(h as i128));
  }

  // A `ByteArray` is hashed over its bytes, so it gives the same digest as
  // the string of those bytes; anything else is hashed over how it prints.
  let data = match byte_array_bytes(&args[0]) {
    Some(bytes) => bytes,
    None => expr_to_str(&args[0]).into_bytes(),
  };

  let format = if args.len() == 3 {
    expr_to_str(&args[2])
  } else {
    "Integer".to_string()
  };

  if let Some(format) = args.get(2)
    && !matches!(format, Expr::String(_) | Expr::Identifier(_))
  {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Hash::nas: The argument {} is not a string.",
      &[format],
    ));
    return Ok(unevaluated("Hash", args));
  }

  let Some(hex_string) = hash_bytes(&data, &hash_type) else {
    crate::emit_message(&format!(
      "Hash::invhash: {hash_type} is not a valid Hash specification."
    ));
    return Ok(unevaluated("Hash", args));
  };
  if let Some(result) = format_digest(&hex_string, &format) {
    Ok(result)
  } else {
    crate::emit_message(&format!("Hash::uform: Invalid hash format {format}."));
    Ok(unevaluated("Hash", args))
  }
}

/// The digest of `data` as a hex string, or `None` when the algorithm is not
/// one wolframscript names.
pub fn hash_bytes(data: &[u8], hash_type: &str) -> Option<String> {
  let hex = |digest: &[u8]| -> String {
    use std::fmt::Write;
    digest.iter().fold(String::new(), |mut out, b| {
      let _ = write!(out, "{b:02x}");
      out
    })
  };
  let hex_string = match hash_type {
    "MD2" => hex(&md2(data)),
    "MD4" => {
      use md4::Digest;
      hex(&md4::Md4::digest(data))
    }
    "MD5" => {
      use md5::Digest;
      hex(&md5::Md5::digest(data))
    }
    "SHA" | "SHA1" => {
      use sha1::Digest;
      hex(&sha1::Sha1::digest(data))
    }
    "SHA224" => {
      use sha2::Digest;
      hex(&sha2::Sha224::digest(data))
    }
    "SHA256" => {
      use sha2::Digest;
      hex(&sha2::Sha256::digest(data))
    }
    "SHA384" => {
      use sha2::Digest;
      hex(&sha2::Sha384::digest(data))
    }
    "SHA512" => {
      use sha2::Digest;
      hex(&sha2::Sha512::digest(data))
    }
    "SHA3-224" => {
      use sha3::Digest;
      hex(&sha3::Sha3_224::digest(data))
    }
    "SHA3-256" => {
      use sha3::Digest;
      hex(&sha3::Sha3_256::digest(data))
    }
    "SHA3-384" => {
      use sha3::Digest;
      hex(&sha3::Sha3_384::digest(data))
    }
    "SHA3-512" => {
      use sha3::Digest;
      hex(&sha3::Sha3_512::digest(data))
    }
    // The pre-standard Keccak padding, which Ethereum kept.
    "Keccak256" => {
      use sha3::Digest;
      hex(&sha3::Keccak256::digest(data))
    }
    "RIPEMD160" => {
      use ripemd::Digest;
      hex(&ripemd::Ripemd160::digest(data))
    }
    // The Bitcoin address digest: RIPEMD160 of the SHA256.
    "RIPEMD160SHA256" => {
      use ripemd::Digest;
      hex(&ripemd::Ripemd160::digest(
        <sha2::Sha256 as ripemd::Digest>::digest(data),
      ))
    }
    "CRC32" => format!("{:08x}", crc32(data)),
    "Adler32" => format!("{:08x}", adler32(data)),
    _ => return None,
  };
  Some(hex_string)
}

/// A hex digest written the way one of wolframscript's hash formats asks for,
/// or `None` when the format is not one of them.
pub fn format_digest(hex_string: &str, format: &str) -> Option<Expr> {
  // Raw digest bytes, recovered from the hex string.
  let bytes: Vec<u8> = (0..hex_string.len())
    .step_by(2)
    .filter_map(|i| u8::from_str_radix(&hex_string[i..i + 2], 16).ok())
    .collect();

  match format {
    "HexString" => Some(str_expr(hex_string)),
    "Base64Encoding" => {
      use base64::Engine;
      let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
      Some(Expr::String(b64))
    }
    // A Woxi ByteArray stores its bytes as an internal base64 string.
    "ByteArray" => {
      use base64::Engine;
      let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
      Some(call1("ByteArray", Expr::String(b64)))
    }
    // The integer, zero-padded to the fixed width of the digest size — the
    // number of decimal digits of 256^nbytes (matching wolframscript).
    "DecimalString" => {
      let n =
        BigInt::parse_bytes(hex_string.as_bytes(), 16).unwrap_or_default();
      let width = BigInt::from(256u32)
        .pow(bytes.len() as u32)
        .to_string()
        .len();
      Some(Expr::String(format!("{n:0>width$}")))
    }
    "Integer" => {
      let n =
        BigInt::parse_bytes(hex_string.as_bytes(), 16).unwrap_or_default();
      use num_traits::ToPrimitive;
      Some(match n.to_i128() {
        Some(i) => Expr::Integer(i),
        None => Expr::BigInteger(n),
      })
    }
    _ => None,
  }
}

/// Compress[expr] — compresses an expression into a base64-encoded string
pub fn compress_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(format!(
      "Compress expects 1 argument, got {}",
      args.len()
    )));
  }
  // Compress[Unevaluated[expr]] compresses expr as written.
  let evaluated = match &args[0] {
    Expr::FunctionCall { name, args: inner }
      if name == "Unevaluated" && inner.len() == 1 =>
    {
      inner[0].clone()
    }
    other => crate::evaluator::evaluate_expr_to_expr(other)?,
  };
  let repr = expr_to_string(&evaluated);

  use flate2::Compression;
  use flate2::write::ZlibEncoder;
  use std::io::Write;

  let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
  encoder.write_all(repr.as_bytes()).map_err(|e| {
    InterpreterError::EvaluationError(format!("Compress failed: {e}"))
  })?;
  let compressed = encoder.finish().map_err(|e| {
    InterpreterError::EvaluationError(format!("Compress failed: {e}"))
  })?;

  use base64::Engine;
  let encoded = base64::engine::general_purpose::STANDARD.encode(&compressed);
  Ok(Expr::String(format!("1:eJx{encoded}")))
}

/// Inflate a `"1:..."` compressed string to raw bytes, accepting both
/// wolframscript's standard layout (`"1:"` + base64 of the zlib stream) and
/// woxi's own legacy layout (`"1:eJx"` + base64 of the zlib stream). The
/// standard layout is tried first; on failure the legacy `eJx` literal is
/// stripped and the remainder retried.
fn inflate_compressed(s: &str) -> Result<Vec<u8>, InterpreterError> {
  use base64::Engine;
  use flate2::read::ZlibDecoder;
  use std::io::Read;

  // Compressed strings may be line-wrapped and carry leading/trailing
  // whitespace (e.g. inside a multi-line `CompressedData["..."]`); strip all
  // whitespace before locating the prefix and base64-decoding.
  let cleaned: String = s.chars().filter(|c| !c.is_whitespace()).collect();
  let body = cleaned.strip_prefix("1:").ok_or_else(|| {
    InterpreterError::EvaluationError(
      "Uncompress: invalid compressed data".to_string(),
    )
  })?;

  let try_inflate = |b64: &str| -> Option<Vec<u8>> {
    let decoded = base64::engine::general_purpose::STANDARD.decode(b64).ok()?;
    let mut out = Vec::new();
    ZlibDecoder::new(&decoded[..]).read_to_end(&mut out).ok()?;
    Some(out)
  };

  if let Some(bytes) = try_inflate(body) {
    return Ok(bytes);
  }
  if let Some(rest) = body.strip_prefix("eJx")
    && let Some(bytes) = try_inflate(rest)
  {
    return Ok(bytes);
  }
  Err(InterpreterError::EvaluationError(
    "Uncompress: invalid compressed data".to_string(),
  ))
}

/// Turn a `"1:..."` compressed string into the original expression. Handles
/// wolframscript's binary `!boR` serialization (packed arrays, nested
/// expressions) as well as woxi's text serialization.
fn decompress_to_expr(s: &str) -> Result<Expr, InterpreterError> {
  decompress_to_expr_with(s, true)
}

/// The compressed expression, evaluated or (for `Uncompress[s, h]`) not.
fn decompress_to_expr_with(
  s: &str,
  evaluate: bool,
) -> Result<Expr, InterpreterError> {
  let bytes = inflate_compressed(s)?;

  if let Some(expr) = crate::functions::wl_serialize::deserialize(&bytes) {
    // A packed pixel payload `RawArray[type, data]` holds nothing to
    // evaluate: it is the `NumericArray` it stands for, built without
    // copying a megapixel image through the evaluator.
    let mut expr = expr;
    if let Expr::FunctionCall { name, args } = &mut expr
      && name == "RawArray"
      && matches!(args.as_slice(), [Expr::String(_), Expr::List(_)])
    {
      let data = args.pop_back().unwrap_or(Expr::Integer(0));
      let dtype = args.pop_back().unwrap_or(Expr::Integer(0));
      return Ok(crate::helpers::call("NumericArray", vec![data, dtype]));
    }
    // The payload is an ordinary expression and evaluates like one — a
    // Demonstrations texture arrives as `Image[CompressedData[…]]` whose
    // payload is `RawArray[type, data]`, and `Image` needs the
    // `NumericArray` that evaluates to, not the legacy head.
    if !evaluate {
      return Ok(expr);
    }
    return Ok(crate::evaluator::evaluate_expr_to_expr(&expr).unwrap_or(expr));
  }

  let text = String::from_utf8(bytes).map_err(|e| {
    InterpreterError::EvaluationError(format!("Uncompress decode failed: {e}"))
  })?;
  let parsed = crate::syntax::string_to_expr(&text).map_err(|e| {
    InterpreterError::EvaluationError(format!("Uncompress parse failed: {e}"))
  })?;
  if evaluate {
    crate::evaluator::evaluate_expr_to_expr(&parsed)
  } else {
    Ok(parsed)
  }
}

/// Uncompress[str] — decompresses a string produced by Compress
pub fn uncompress_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // Uncompress[s, h] wraps the expression in h before it is evaluated.
  if args.len() == 2 {
    let Expr::String(s) = &args[0] else {
      return Ok(unevaluated("Uncompress", args));
    };
    let raw = match decompress_to_expr_with(s, false) {
      Err(e) if is_corrupt_compressed(&e) => {
        return Ok(uncompress_corrupt(s, args));
      }
      other => other?,
    };
    let wrapped = match &args[1] {
      Expr::Identifier(h) => call(h, vec![raw]),
      h => Expr::CurriedCall {
        func: Box::new(h.clone()),
        args: vec![raw],
      },
    };
    return crate::evaluator::evaluate_expr_to_expr(&wrapped);
  }
  if args.len() != 1 {
    return Err(InterpreterError::EvaluationError(format!(
      "Uncompress expects 1 argument, got {}",
      args.len()
    )));
  }
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&args[0])?;
  let s = match &evaluated {
    Expr::String(s) => s.clone(),
    _ => {
      return Ok(call1("Uncompress", evaluated));
    }
  };
  match decompress_to_expr(&s) {
    Err(e) if is_corrupt_compressed(&e) => Ok(uncompress_corrupt(&s, args)),
    other => other,
  }
}

fn is_corrupt_compressed(e: &InterpreterError) -> bool {
  matches!(e, InterpreterError::EvaluationError(m)
    if m == "Uncompress: invalid compressed data")
}

/// `Uncompress::corrupt` for a string that holds no compressed expression;
/// the call stays unevaluated.
fn uncompress_corrupt(s: &str, args: &[Expr]) -> Expr {
  crate::emit_message(&crate::syntax::lay_out_quoted(
    format!(
      "Uncompress::corrupt: Compressed data \"{s}\" is corrupt and does not \
     represent an expression."
    ),
    s,
  ));
  unevaluated("Uncompress", args)
}

/// CompressedData[str] — inert form holding a compressed expression; evaluates
/// to the original expression (like `Uncompress`).
pub fn compressed_data_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated("CompressedData", args));
  }
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&args[0])?;
  match &evaluated {
    Expr::String(s) => match decompress_to_expr(s) {
      Err(e) if is_corrupt_compressed(&e) => {
        crate::emit_message(&crate::syntax::lay_out_quoted(
          format!(
            "CompressedData::corrupt: Compressed data \"{s}\" is corrupt and \
           does not represent an expression."
          ),
          s,
        ));
        Ok(unevaluated("CompressedData", args))
      }
      other => other,
    },
    other => {
      let mut held = args.to_vec();
      held[0] = other.clone();
      let held = unevaluated("CompressedData", &held);
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "CompressedData::string: String expected at position 1 in ",
        &held,
        ".",
      ));
      Ok(held)
    }
  }
}

/// Extract text content for ReadList from the first argument.
/// Handles:
/// - StringToStream["text"] → returns the text
/// - "filename" → reads the file (CLI only)
fn readlist_get_text(source: &Expr) -> Result<String, InterpreterError> {
  match source {
    // StringToStream["text"] → use text directly
    Expr::FunctionCall { name, args }
      if name == "StringToStream" && args.len() == 1 =>
    {
      if let Expr::String(s) = &args[0] {
        Ok(s.clone())
      } else {
        Err(InterpreterError::EvaluationError(
          "StringToStream expects a string argument".into(),
        ))
      }
    }
    // InputStream[name, id] — look up in stream registry
    Expr::FunctionCall { name, args }
      if name == "InputStream" && args.len() == 2 =>
    {
      crate::evaluator::dispatch::io_functions::readlist_inputstream(args)
    }
    // String path → read file. In the browser the host-registered virtual
    // file store (set_virtual_file) replaces the filesystem.
    #[cfg(target_arch = "wasm32")]
    Expr::String(path) => match crate::wasm::virtual_file(path) {
      Some(bytes) => String::from_utf8(bytes).map_err(|_| {
        InterpreterError::EvaluationError(format!(
          "ReadList: \"{}\" is not valid UTF-8 text",
          path
        ))
      }),
      None => Err(InterpreterError::EvaluationError(format!(
        "ReadList::noopen: Cannot open {}.",
        path
      ))),
    },
    // A `"!command"` spec reads the output of an external command instead
    // of a file.
    #[cfg(not(target_arch = "wasm32"))]
    Expr::String(path) => {
      let content =
        match crate::evaluator::dispatch::io_functions::command_file_spec(path)
        {
          Some(command) => {
            crate::evaluator::dispatch::io_functions::run_command_capture(
              command,
            )
          }
          None => std::fs::read_to_string(crate::vfs::resolve(path)).ok(),
        };
      content.ok_or_else(|| {
        InterpreterError::EvaluationError(format!(
          "ReadList::noopen: Cannot open {path}."
        ))
      })
    }
    _ => Err(InterpreterError::EvaluationError(
      "ReadList expects a filename string or StringToStream[\"text\"]".into(),
    )),
  }
}

/// ReadList[source] or ReadList[source, type] or ReadList[source, type, n]
/// How `Read` and `ReadList` split text into records and words.
pub(crate) struct TextReadOptions {
  /// `WordSeparators`; record separators separate words too.
  word_separators: Vec<String>,
  /// `RecordSeparators`.
  record_separators: Vec<String>,
  /// `NullWords -> True` keeps the empty words between repeated separators.
  null_words: bool,
  /// `NullRecords -> True` keeps the empty records between repeated
  /// separators.
  null_records: bool,
  /// `TokenWords`: delimiters that are words of their own.
  token_words: Vec<String>,
  /// `RecordLists -> True` (ReadList only) groups what each record gives.
  pub record_lists: bool,
}

impl Default for TextReadOptions {
  fn default() -> Self {
    TextReadOptions {
      word_separators: vec![" ".to_string(), "\t".to_string()],
      record_separators: vec![
        "\r\n".to_string(),
        "\n".to_string(),
        "\r".to_string(),
      ],
      null_words: false,
      null_records: false,
      token_words: Vec::new(),
      record_lists: false,
    }
  }
}

/// A word or record read from text, with the record it lies in and the
/// byte offset just after it.
pub(crate) struct ReadToken {
  pub text: String,
  pub record: usize,
  pub end: usize,
}

impl TextReadOptions {
  /// The options of a `Read` (or, with `list`, `ReadList`) call; `None`
  /// when one of them is unknown or has an invalid setting.
  pub(crate) fn parse(opts: &[(String, Expr)], list: bool) -> Option<Self> {
    let mut out = TextReadOptions::default();
    let strings = |v: &Expr| -> Option<Vec<String>> {
      match v {
        Expr::Identifier(n) if n == "None" => Some(Vec::new()),
        Expr::String(s) => Some(vec![s.clone()]),
        Expr::List(items) => items
          .iter()
          .map(|i| match i {
            Expr::String(s) if !s.is_empty() => Some(s.clone()),
            _ => None,
          })
          .collect(),
        _ => None,
      }
    };
    let flag = |v: &Expr| match v {
      Expr::Identifier(b) if b == "True" => Some(true),
      Expr::Identifier(b) if b == "False" => Some(false),
      _ => None,
    };
    for (name, value) in opts {
      match name.as_str() {
        "WordSeparators" => out.word_separators = strings(value)?,
        "RecordSeparators" => out.record_separators = strings(value)?,
        "TokenWords" => out.token_words = strings(value)?,
        "NullWords" => out.null_words = flag(value)?,
        "NullRecords" => out.null_records = flag(value)?,
        "RecordLists" if list => out.record_lists = flag(value)?,
        _ => return None,
      }
    }
    // Longer separators are tried first, so "\r\n" is one separator.
    for seps in [
      &mut out.word_separators,
      &mut out.record_separators,
      &mut out.token_words,
    ] {
      seps.sort_by_key(|s| std::cmp::Reverse(s.len()));
    }
    Some(out)
  }

  /// Keeps empty records, as `Find` and `FindList` do.
  #[cfg(not(target_arch = "wasm32"))]
  pub(crate) fn keep_null_records(&mut self) {
    self.null_records = true;
  }

  /// Whether `NullWords -> True` is in effect.
  pub(crate) fn null_words(&self) -> bool {
    self.null_words
  }

  /// Whether `NullRecords -> True` is in effect.
  pub(crate) fn null_records(&self) -> bool {
    self.null_records
  }

  /// The `WordSeparators` in effect.
  pub(crate) fn word_separators(&self) -> &[String] {
    &self.word_separators
  }

  /// The records of `text` from byte `start` on, as (start, end, next)
  /// offsets: the record spans start..end and the following one starts at
  /// next.
  pub(crate) fn record_spans(
    &self,
    text: &str,
    start: usize,
  ) -> Vec<(usize, usize, usize)> {
    let mut spans = Vec::new();
    let mut record_start = start;
    let mut i = start;
    while i < text.len() {
      if let Some(sep) = self
        .record_separators
        .iter()
        .find(|s| text[i..].starts_with(s.as_str()))
      {
        spans.push((record_start, i, i + sep.len()));
        i += sep.len();
        record_start = i;
      } else {
        i += text[i..].chars().next().map_or(1, char::len_utf8);
      }
    }
    if record_start < text.len() {
      spans.push((record_start, text.len(), text.len()));
    }
    if !self.null_records {
      spans.retain(|(s, e, _)| s < e);
    }
    spans
  }

  /// The records of `text` from byte `start` on.
  pub(crate) fn records(&self, text: &str, start: usize) -> Vec<ReadToken> {
    self
      .record_spans(text, start)
      .into_iter()
      .enumerate()
      .map(|(record, (s, e, next))| ReadToken {
        text: text[s..e].to_string(),
        record,
        end: next,
      })
      .collect()
  }

  /// The words of `text` from byte `start` on.
  pub(crate) fn words(&self, text: &str, start: usize) -> Vec<ReadToken> {
    let mut out = Vec::new();
    for (record, (s, e, _)) in
      self.record_spans(text, start).into_iter().enumerate()
    {
      let mut word_start = s;
      let mut i = s;
      let push =
        |out: &mut Vec<ReadToken>, from: usize, to: usize, keep_empty| {
          if from < to || keep_empty {
            out.push(ReadToken {
              text: text[from..to].to_string(),
              record,
              end: to,
            });
          }
        };
      while i < e {
        let rest = &text[i..e];
        if let Some(tok) = self
          .token_words
          .iter()
          .find(|t| rest.starts_with(t.as_str()))
        {
          push(&mut out, word_start, i, false);
          push(&mut out, i, i + tok.len(), true);
          i += tok.len();
          word_start = i;
        } else if let Some(sep) = self
          .word_separators
          .iter()
          .find(|w| rest.starts_with(w.as_str()))
        {
          push(&mut out, word_start, i, self.null_words);
          i += sep.len();
          word_start = i;
        } else {
          i += rest.chars().next().map_or(1, char::len_utf8);
        }
      }
      push(&mut out, word_start, e, false);
    }
    out
  }
}

/// A number token read as an integer or a real.
fn read_number_token(token: &str) -> Option<Expr> {
  if let Ok(n) = token.parse::<i128>() {
    Some(Expr::Integer(n))
  } else {
    token.parse::<f64>().ok().map(Expr::Real)
  }
}

/// What is wrong with a `Read`/`ReadList` format specification, if anything.
pub(crate) enum ReadFormatError {
  /// `::readf`: this leaf is no valid format.
  Invalid(Expr),
  /// `::readx`: the specification has no leaves at all (`ComplexInfinity`).
  Empty,
}

/// Check a `Read`/`ReadList` format specification as wolframscript does:
/// every leaf of the expression, whatever heads hold it (`{Word, Number}`,
/// `Hold[Expression]`, even `f[Word]`), must be a read type or its name as
/// a string. So `Hold[x]` names `x` and `Infinity`
/// (`DirectedInfinity[1]`) names `1`.
pub(crate) fn check_read_format(spec: &Expr) -> Option<ReadFormatError> {
  let valid = |leaf: &Expr| match leaf {
    Expr::Identifier(t) | Expr::String(t) => is_read_type_name(t),
    _ => false,
  };
  match spec {
    Expr::Identifier(t) if t == "Infinity" || t == "ComplexInfinity" => {}
    Expr::Identifier(_) | Expr::String(_) => {
      return (!valid(spec)).then(|| ReadFormatError::Invalid(spec.clone()));
    }
    _ => {}
  }
  let level = Expr::FunctionCall {
    name: "Level".to_string(),
    args: vec![spec.clone(), Expr::List(vec![Expr::Integer(-1)].into())].into(),
  };
  match &crate::evaluator::evaluate_expr_to_expr(&level) {
    Ok(Expr::List(leaves)) if leaves.is_empty() => {
      if matches!(spec, Expr::List(_)) {
        None
      } else {
        Some(ReadFormatError::Empty)
      }
    }
    Ok(Expr::List(leaves)) => leaves
      .iter()
      .find(|leaf| !valid(leaf))
      .map(|leaf| ReadFormatError::Invalid(leaf.clone())),
    _ => Some(ReadFormatError::Invalid(spec.clone())),
  }
}

fn is_read_type_name(name: &str) -> bool {
  matches!(
    name,
    "Expression"
      | "String"
      | "Number"
      | "Real"
      | "Character"
      | "Byte"
      | "Word"
      | "Record"
  )
}

/// A read format with the read types written as strings (`"Word"`, which
/// wolframscript accepts) turned into the symbols.
pub(crate) fn normalize_read_format(spec: &Expr) -> Expr {
  match spec {
    Expr::String(t) if is_read_type_name(t) => Expr::Identifier(t.clone()),
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(normalize_read_format)
        .collect::<Vec<_>>()
        .into(),
    ),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(normalize_read_format)
        .collect::<Vec<_>>()
        .into(),
    },
    other => other.clone(),
  }
}

/// Emit the message for a bad format of `caller` (`Read` or `ReadList`);
/// true when the read has to stop there.
pub(crate) fn report_read_format(caller: &str, spec: &Expr) -> bool {
  match check_read_format(spec) {
    None => false,
    Some(ReadFormatError::Invalid(leaf)) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{caller}::readf: "),
        &leaf,
        " is not a valid format specification.",
      ));
      true
    }
    Some(ReadFormatError::Empty) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{caller}::readx: "),
        spec,
        " reads no entries.",
      ));
      true
    }
  }
}

pub fn read_list_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (mut positional, opts) =
    crate::evaluator::dispatch::split_trailing_options(args);
  // A trailing `{}` is an empty list of options.
  if positional.len() == 3
    && matches!(&positional[2], Expr::List(l) if l.is_empty())
  {
    positional = &positional[..2];
  }
  if positional.is_empty() || positional.len() > 3 {
    return Ok(unevaluated("ReadList", args));
  }
  let Some(read_opts) = TextReadOptions::parse(&opts, true) else {
    return Ok(unevaluated("ReadList", args));
  };

  // Determine the read type (default: Expression)
  let default_type = id_expr("Expression");
  let read_type = if positional.len() >= 2 {
    &positional[1]
  } else {
    &default_type
  };
  // Arguments are checked as wolframscript does, the count first, then the
  // format, then the source; each leaves the call unevaluated.
  let stream_max = match positional.get(2) {
    None => Some(None),
    Some(Expr::Integer(n)) if (0..=i64::MAX as i128).contains(n) => {
      Some(Some(*n as usize))
    }
    Some(_) => None,
  };
  let Some(max_count) = stream_max else {
    let formatted_args = args
      .iter()
      .map(crate::syntax::expr_to_output)
      .collect::<Vec<_>>()
      .join(", ");
    crate::emit_message(&format!(
      "ReadList::intnm: Non-negative machine-sized integer expected at position 3 in ReadList[{formatted_args}]."
    ));
    return Ok(unevaluated("ReadList", args));
  };
  if report_read_format("ReadList", read_type) {
    return Ok(unevaluated("ReadList", args));
  }
  let normalized_type = normalize_read_format(read_type);
  let read_type = &normalized_type;
  let is_source = match &positional[0] {
    Expr::String(_) => true,
    Expr::FunctionCall { name, args } => {
      (name == "InputStream" || name == "OutputStream") && args.len() == 2
        || name == "StringToStream" && args.len() == 1
    }
    _ => false,
  };
  if !is_source {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "ReadList::stream: ",
      &positional[0],
      " is not a string, SocketObject, InputStream[ ] or OutputStream[ ].",
    ));
    return Ok(unevaluated("ReadList", args));
  }
  // An open stream is read from where it stands, one Read at a time, and
  // left at the end: ReadList is exactly Read repeated.
  let stream_id = match &positional[0] {
    Expr::FunctionCall { name, args }
      if name == "InputStream" && args.len() == 2 =>
    {
      match &args[1] {
        Expr::Integer(id) => usize::try_from(*id).ok(),
        _ => None,
      }
    }
    _ => None,
  };
  if let (Some(id), Some(max)) = (stream_id, stream_max)
    && !read_opts.record_lists
    && let Some(result) =
      crate::evaluator::dispatch::io_functions::read_list_from_stream(
        id, read_type, &read_opts, max,
      )
  {
    return Ok(result);
  }

  let text = match readlist_get_text(&positional[0]) {
    Ok(text) => text,
    Err(InterpreterError::EvaluationError(message))
      if message.starts_with("ReadList::noopen") =>
    {
      crate::emit_message(&message);
      return Ok(Expr::Identifier("$Failed".to_string()));
    }
    Err(e) => return Err(e),
  };
  // Any other source is read the same way, from its start.
  if !read_opts.record_lists
    && let Some(max) = stream_max
  {
    let source = match &positional[0] {
      Expr::String(path) => path.clone(),
      _ => format!("StringToStream[{text}]"),
    };
    return Ok(
      crate::evaluator::dispatch::io_functions::read_list_text(
        &text, 0, read_type, &read_opts, max, &source,
      )
      .0,
    );
  }

  // Handle composite types like {Word, Word}
  if let Expr::List(types) = read_type {
    return Ok(read_list_record(&text, types, max_count));
  }

  let type_name = match read_type {
    Expr::Identifier(s) => s.as_str(),
    _ => "Expression",
  };

  // Words, numbers and records come from the separators in the options,
  // tagged with their record for `RecordLists`.
  let tagged: Option<Vec<(usize, Expr)>> = match type_name {
    "Word" => Some(
      read_opts
        .words(&text, 0)
        .into_iter()
        .map(|t| (t.record, Expr::String(t.text)))
        .collect(),
    ),
    "Record" => Some(
      read_opts
        .records(&text, 0)
        .into_iter()
        .map(|t| (t.record, Expr::String(t.text)))
        .collect(),
    ),
    // Non-numeric tokens are skipped.
    "Number" => Some(
      read_opts
        .words(&text, 0)
        .into_iter()
        .filter_map(|t| read_number_token(&t.text).map(|n| (t.record, n)))
        .collect(),
    ),
    _ => None,
  };
  if let Some(mut tagged) = tagged {
    if let Some(max) = max_count {
      tagged.truncate(max);
    }
    if !read_opts.record_lists {
      return Ok(Expr::List(
        tagged
          .into_iter()
          .map(|(_, e)| e)
          .collect::<Vec<_>>()
          .into(),
      ));
    }
    let mut groups: Vec<(usize, Vec<Expr>)> = Vec::new();
    for (record, e) in tagged {
      match groups.last_mut() {
        Some((r, items)) if *r == record => items.push(e),
        _ => groups.push((record, vec![e])),
      }
    }
    return Ok(Expr::List(
      groups
        .into_iter()
        .map(|(_, items)| Expr::List(items.into()))
        .collect::<Vec<_>>()
        .into(),
    ));
  }

  let mut results = Vec::new();

  match type_name {
    "String" => {
      // Each line is a string
      for line in text.lines() {
        if let Some(max) = max_count
          && results.len() >= max
        {
          break;
        }
        results.push(str_expr(line));
      }
    }
    // "Expression", and any unrecognized type, is read as an expression.
    _ => {
      // Parse and evaluate each line as a Wolfram expression
      for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
          continue;
        }
        if let Some(max) = max_count
          && results.len() >= max
        {
          break;
        }
        if let Ok(expr) = crate::syntax::string_to_expr(trimmed) {
          match crate::evaluator::evaluate_expr_to_expr(&expr) {
            Ok(val) => results.push(val),
            Err(_) => results.push(expr),
          }
        } else {
          // If parsing fails, skip
        }
      }
    }
  }

  Ok(Expr::List(results.into()))
}

/// Handle ReadList with record types like {Word, Word}
fn read_list_record(
  text: &str,
  types: &[Expr],
  max_count: Option<usize>,
) -> Expr {
  let mut results = Vec::new();

  for line in text.lines() {
    let trimmed = line.trim();
    if trimmed.is_empty() {
      continue;
    }
    if let Some(max) = max_count
      && results.len() >= max
    {
      break;
    }

    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let mut record = Vec::new();

    for (i, type_spec) in types.iter().enumerate() {
      let type_name = match type_spec {
        Expr::Identifier(s) => s.as_str(),
        _ => "Expression",
      };
      let token = tokens.get(i).unwrap_or(&"");
      match type_name {
        "Word" => record.push(str_expr(token)),
        "Number" => {
          if let Ok(n) = token.parse::<i128>() {
            record.push(Expr::Integer(n));
          } else if let Ok(f) = token.parse::<f64>() {
            record.push(Expr::Real(f));
          } else {
            record.push(id_expr(token));
          }
        }
        "String" => record.push(str_expr(token)),
        _ => {
          if let Ok(expr) = crate::syntax::string_to_expr(token) {
            if let Ok(val) = crate::evaluator::evaluate_expr_to_expr(&expr) {
              record.push(val);
            } else {
              record.push(expr);
            }
          }
        }
      }
    }

    results.push(Expr::List(record.into()));
  }

  Expr::List(results.into())
}

/// Convert an expression to C language format
/// Flatten a (possibly nested) Times tree — represented either as
/// FunctionCall{Times} or chained BinaryOp::Times — into a flat factor list.
fn flatten_times(expr: &Expr, out: &mut Vec<Expr>) {
  match expr {
    Expr::FunctionCall { name, args } if name == "Times" => {
      for a in args {
        flatten_times(a, out);
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      flatten_times(left, out);
      flatten_times(right, out);
    }
    _ => out.push(expr.clone()),
  }
}

/// Render a single Times factor for C/Fortran output, parenthesizing
/// additive (Plus/Minus) factors so the surrounding product stays correct.
fn c_like_factor(expr: &Expr, fortran: bool) -> String {
  let s = if fortran {
    expr_to_fortran(expr)
  } else {
    expr_to_c(expr)
  };
  if matches!(expr, Expr::FunctionCall { name, .. } if name == "Plus")
    || matches!(
      expr,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      }
    )
  {
    format!("({s})")
  } else {
    s
  }
}

/// Render a Times expression as a C/Fortran fraction with correct
/// numerator/denominator grouping. Factors with a negative integer power and
/// the denominator of a Rational coefficient move below the division bar;
/// a leading -1 coefficient becomes a unary minus. `fortran` selects backend.
fn c_like_times(args: &[Expr], fortran: bool) -> String {
  let render = |e: &Expr| {
    if fortran {
      expr_to_fortran(e)
    } else {
      expr_to_c(e)
    }
  };
  // A leading -1 coefficient renders as a unary minus over the rest.
  let (neg, factors): (bool, &[Expr]) =
    if args.len() > 1 && matches!(&args[0], Expr::Integer(-1)) {
      (true, &args[1..])
    } else {
      (false, args)
    };

  let mut num: Vec<String> = Vec::new();
  let mut den: Vec<String> = Vec::new();
  for a in factors {
    // Negative integer power -> denominator factor with positive exponent
    // (as_neg_int_power already returns the positive exponent).
    if let Some((base, e)) = as_neg_int_power(a) {
      if e == 1 {
        den.push(c_like_factor(base, fortran));
      } else {
        let pos = pow(base.clone(), Expr::Integer(e));
        den.push(render(&pos));
      }
      continue;
    }
    // Rational coefficient p/q -> p above (unless 1), q. below the bar.
    if let Expr::FunctionCall { name, args: ra } = a
      && name == "Rational"
      && ra.len() == 2
      && let (Expr::Integer(p), Expr::Integer(q)) = (&ra[0], &ra[1])
    {
      if *p != 1 {
        num.push(p.to_string());
      }
      den.push(format!("{q}."));
      continue;
    }
    num.push(c_like_factor(a, fortran));
  }

  let group = |v: &[String]| -> String {
    if v.len() > 1 {
      format!("({})", v.join("*"))
    } else {
      v.join("*")
    }
  };
  let compound = !den.is_empty() || num.len() > 1;
  let body = if den.is_empty() {
    if num.is_empty() {
      "1".to_string()
    } else {
      num.join("*")
    }
  } else {
    let num_s = if num.is_empty() {
      "1".to_string()
    } else {
      group(&num)
    };
    format!("{}/{}", num_s, group(&den))
  };
  if neg && compound {
    format!("-({body})")
  } else if neg {
    format!("-{body}")
  } else {
    body
  }
}

/// Is `expr` the exact rational `n/d` used as an exponent?
fn is_rational_exponent(expr: &Expr, n: i128, d: i128) -> bool {
  matches!(expr, Expr::FunctionCall { name, args }
    if name == "Rational"
      && args.len() == 2
      && matches!(&args[0], Expr::Integer(a) if *a == n)
      && matches!(&args[1], Expr::Integer(b) if *b == d))
}

/// A comparison. A single relation is infix (`a < b`, or `a.lt.b` in Fortran);
/// a chain of two or more becomes the function form `Less(a,b,c)`.
fn c_like_comparison(
  operands: &[Expr],
  operators: &[ComparisonOp],
  render: &dyn Fn(&Expr) -> String,
  fortran: bool,
) -> String {
  let head = |op: &ComparisonOp| match op {
    ComparisonOp::Equal => "Equal",
    ComparisonOp::NotEqual => "Unequal",
    ComparisonOp::Less => "Less",
    ComparisonOp::LessEqual => "LessEqual",
    ComparisonOp::Greater => "Greater",
    ComparisonOp::GreaterEqual => "GreaterEqual",
    ComparisonOp::SameQ => "SameQ",
    ComparisonOp::UnsameQ => "UnsameQ",
  };
  if operators.len() != 1 {
    let name = operators.first().map_or("Equal", head);
    let parts: Vec<String> = operands.iter().map(render).collect();
    return format!("{}({})", name, parts.join(","));
  }
  let infix = match (&operators[0], fortran) {
    (ComparisonOp::Equal, false) => " == ",
    (ComparisonOp::NotEqual, false) => " != ",
    (ComparisonOp::Less, false) => " < ",
    (ComparisonOp::LessEqual, false) => " <= ",
    (ComparisonOp::Greater, false) => " > ",
    (ComparisonOp::GreaterEqual, false) => " >= ",
    (ComparisonOp::Equal, true) => ".eq.",
    (ComparisonOp::NotEqual, true) => ".ne.",
    (ComparisonOp::Less, true) => ".lt.",
    (ComparisonOp::LessEqual, true) => ".le.",
    (ComparisonOp::Greater, true) => ".gt.",
    (ComparisonOp::GreaterEqual, true) => ".ge.",
    (op, _) => {
      let parts: Vec<String> = operands.iter().map(render).collect();
      return format!("{}({})", head(op), parts.join(","));
    }
  };
  let parts: Vec<String> = operands.iter().map(render).collect();
  parts.join(infix)
}

/// A machine real the way CForm and FortranForm print it: plain decimal while
/// the decimal exponent stays within ±6, and `<mantissa>e<exp>` outside that
/// (`1000000.` is `1.e6`, `0.000001` is `1.e-6`).
fn c_like_real(value: f64) -> String {
  let plain = |v: f64| -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
      s
    } else {
      format!("{s}.")
    }
  };
  if value == 0.0 || !value.is_finite() {
    return plain(value);
  }
  let exponent = value.abs().log10().floor() as i32;
  if (-6..6).contains(&exponent) {
    return plain(value);
  }
  let scientific = format!("{value:e}");
  match scientific.split_once('e') {
    Some((mantissa, exp)) if !mantissa.contains('.') => {
      format!("{mantissa}.e{exp}")
    }
    _ => scientific,
  }
}

/// Is this term a negated one, so that the sum should read `a - b` rather than
/// `a + -b`? Returns the term without its sign when it is.
fn negated_term(expr: &Expr) -> Option<Expr> {
  match expr {
    Expr::Integer(n) if *n < 0 => Some(Expr::Integer(-n)),
    Expr::Real(f) if *f < 0.0 => Some(Expr::Real(-f)),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => Some((**operand).clone()),
    Expr::FunctionCall { name, args }
      if name == "Times" && !args.is_empty() =>
    {
      let head = negated_term(&args[0])?;
      let mut rest: Vec<Expr> = vec![head];
      rest.extend(args[1..].iter().cloned());
      // A leading coefficient of -1 disappears entirely: -x, not -1*x.
      if matches!(rest[0], Expr::Integer(1)) && rest.len() > 1 {
        rest.remove(0);
      }
      Some(if rest.len() == 1 {
        rest.remove(0)
      } else {
        times(rest)
      })
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => {
      let head = negated_term(left)?;
      Some(if matches!(head, Expr::Integer(1)) {
        (**right).clone()
      } else {
        times2(head, *right.clone())
      })
    }
    _ => None,
  }
}

/// Join the terms of a sum, turning a negated term into a subtraction.
fn c_like_plus(args: &[Expr], render: &dyn Fn(&Expr) -> String) -> String {
  let mut out = String::new();
  for (i, term) in args.iter().enumerate() {
    match (i, negated_term(term)) {
      (0, _) => out.push_str(&render(term)),
      (_, Some(positive)) => {
        out.push_str(" - ");
        out.push_str(&render(&positive));
      }
      (_, None) => {
        out.push_str(" + ");
        out.push_str(&render(term));
      }
    }
  }
  out
}

/// The direction of `Infinity`, `-Infinity`, `ComplexInfinity` or
/// `DirectedInfinity[…]`, which both forms print as `DirectedInfinity(dir)`.
fn c_like_infinity(expr: &Expr) -> Option<String> {
  match expr {
    Expr::Identifier(n) | Expr::Constant(n) if n == "Infinity" => {
      Some("DirectedInfinity(1)".to_string())
    }
    Expr::Identifier(n) if n == "ComplexInfinity" => {
      Some("DirectedInfinity()".to_string())
    }
    _ if crate::functions::math_ast::is_neg_infinity(expr) => {
      Some("DirectedInfinity(-1)".to_string())
    }
    _ => None,
  }
}

/// The real and imaginary parts of an explicitly numeric complex expression.
fn c_like_complex_parts(expr: &Expr) -> Option<(Expr, Expr)> {
  let (re, im) =
    crate::evaluator::dispatch::complex_and_special::split_real_imag_symbolic(
      expr,
    )?;
  let numeric = |e: &Expr| {
    matches!(e, Expr::Integer(_) | Expr::Real(_) | Expr::BigInteger(_))
      || matches!(e, Expr::UnaryOp { operand, .. }
        if matches!(operand.as_ref(), Expr::Integer(_) | Expr::Real(_)))
  };
  if matches!(im, Expr::Integer(0)) || !numeric(&re) || !numeric(&im) {
    return None;
  }
  Some((re, im))
}

pub fn expr_to_c(expr: &Expr) -> String {
  if let Some(infinity) = c_like_infinity(expr) {
    return infinity;
  }
  if let Some((re, im)) = c_like_complex_parts(expr) {
    return format!("Complex({},{})", expr_to_c(&re), expr_to_c(&im));
  }
  match expr {
    Expr::Integer(n) => n.to_string(),
    Expr::BigInteger(n) => n.to_string(),
    Expr::Real(f) => c_like_real(*f),
    Expr::String(s) => format!("\"{s}\""),
    Expr::Identifier(name) => name.clone(),
    Expr::Constant(name) => name.clone(),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" => c_like_plus(args, &expr_to_c),
      "Times" => {
        let mut factors = Vec::new();
        flatten_times(expr, &mut factors);
        c_like_times(&factors, false)
      }
      // C spells these as operators rather than calls.
      "And" => args.iter().map(expr_to_c).collect::<Vec<_>>().join(" && "),
      "Or" => args.iter().map(expr_to_c).collect::<Vec<_>>().join(" || "),
      "Not" if args.len() == 1 => format!("!{}", expr_to_c(&args[0])),
      "Mod" if args.len() == 2 => {
        format!("{} % {}", expr_to_c(&args[0]), expr_to_c(&args[1]))
      }
      "Power" if args.len() == 2 => {
        if matches!(&args[1], Expr::Integer(-1)) {
          format!("1/{}", c_paren(&args[0]))
        } else if is_rational_exponent(&args[1], 1, 2) {
          format!("Sqrt({})", expr_to_c(&args[0]))
        } else if is_rational_exponent(&args[1], -1, 2) {
          format!("1/Sqrt({})", expr_to_c(&args[0]))
        } else {
          format!("Power({},{})", expr_to_c(&args[0]), expr_to_c(&args[1]))
        }
      }
      "Rational" if args.len() == 2 => {
        // CForm evaluates exact rationals to machine-precision decimals.
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          let s = format!("{}", *n as f64 / *d as f64);
          if s.contains('.') || s.contains('e') || s.contains('E') {
            s
          } else {
            format!("{s}.")
          }
        } else {
          format!("{}/{}", expr_to_c(&args[0]), c_paren(&args[1]))
        }
      }
      _ => format!("{}({})", name, c_args(args)),
    },
    Expr::BinaryOp { op, left, right } => {
      let l = expr_to_c(left);
      let r = expr_to_c(right);
      match op {
        BinaryOperator::Plus => format!("{l} + {r}"),
        BinaryOperator::Minus => format!("{l} - {r}"),
        BinaryOperator::Times => {
          let mut factors = Vec::new();
          flatten_times(expr, &mut factors);
          c_like_times(&factors, false)
        }
        BinaryOperator::Divide => format!("{l}/{r}"),
        BinaryOperator::Power => {
          if matches!(right.as_ref(), Expr::Integer(-1)) {
            format!("1/{}", c_paren(left))
          } else if is_rational_exponent(right, 1, 2) {
            format!("Sqrt({})", expr_to_c(left))
          } else if is_rational_exponent(right, -1, 2) {
            format!("1/Sqrt({})", expr_to_c(left))
          } else {
            format!("Power({l},{r})")
          }
        }
        _ => format!("{op:?}({l},{r})"),
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      format!("-{}", c_paren(operand))
    }
    Expr::List(items) => {
      let parts: Vec<String> = items.iter().map(expr_to_c).collect();
      format!("List({})", parts.join(","))
    }
    // `f[a][b]` is `f(a)(b)`; this also covers Derivative[n][f][x].
    Expr::CurriedCall { func, args } => {
      format!("{}({})", expr_to_c(func), c_args(args))
    }
    Expr::Comparison {
      operands,
      operators,
    } => c_like_comparison(operands, operators, &expr_to_c, false),
    // Rational numbers are FunctionCall{name:"Rational", args:[num, den]}
    // but they get evaluated before reaching here, so this pattern is rare
    _ => expr_to_string(expr),
  }
}

/// Add parentheses for C output if needed
fn c_paren(expr: &Expr) -> String {
  let s = expr_to_c(expr);
  match expr {
    Expr::FunctionCall { name, .. } if name == "Plus" => format!("({s})"),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      ..
    } => format!("({s})"),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      ..
    } => format!("({s})"),
    _ => s,
  }
}

/// Format C function arguments
fn c_args(args: &[Expr]) -> String {
  args.iter().map(expr_to_c).collect::<Vec<_>>().join(",")
}

/// Convert an expression to Fortran language format
pub fn expr_to_fortran(expr: &Expr) -> String {
  if let Some(infinity) = c_like_infinity(expr) {
    return infinity;
  }
  if let Some((re, im)) = c_like_complex_parts(expr) {
    return format!("({},{})", expr_to_fortran(&re), expr_to_fortran(&im));
  }
  match expr {
    Expr::Integer(n) => n.to_string(),
    Expr::BigInteger(n) => n.to_string(),
    Expr::Real(f) => c_like_real(*f),
    Expr::String(s) => format!("\"{s}\""),
    Expr::Identifier(name) => name.clone(),
    Expr::Constant(name) => name.clone(),
    Expr::FunctionCall { name, args } => match name.as_str() {
      "Plus" => c_like_plus(args, &expr_to_fortran),
      "Times" => {
        let mut factors = Vec::new();
        flatten_times(expr, &mut factors);
        c_like_times(&factors, true)
      }
      // Fortran spells the logical operators between dots.
      "And" => args
        .iter()
        .map(expr_to_fortran)
        .collect::<Vec<_>>()
        .join(".and."),
      "Or" => args
        .iter()
        .map(expr_to_fortran)
        .collect::<Vec<_>>()
        .join(".or."),
      "Not" if args.len() == 1 => {
        format!(".not.{}", expr_to_fortran(&args[0]))
      }
      "Power" if args.len() == 2 => fortran_power(&args[0], &args[1]),
      "Rational" if args.len() == 2 => {
        // Wolfram FortranForm evaluates rationals to decimal
        if let (Expr::Integer(n), Expr::Integer(d)) = (&args[0], &args[1]) {
          let val = *n as f64 / *d as f64;
          let s = format!("{val}");
          // Ensure decimal point
          if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            format!("{s}.")
          } else {
            s
          }
        } else {
          format!("{}./{}", expr_to_fortran(&args[0]), fortran_paren(&args[1]))
        }
      }
      _ => format!("{}({})", name, fortran_args(args)),
    },
    Expr::BinaryOp { op, left, right } => {
      // Power[x, Rational[1, 2]] → Sqrt(x) in Fortran
      if matches!(op, BinaryOperator::Power)
        && let Some(sqrt_arg) = crate::functions::is_sqrt(expr)
      {
        return format!("Sqrt({})", expr_to_fortran(sqrt_arg));
      }
      let l = expr_to_fortran(left);
      let r = expr_to_fortran(right);
      match op {
        BinaryOperator::Plus => format!("{l} + {r}"),
        BinaryOperator::Minus => format!("{l} - {r}"),
        BinaryOperator::Times => {
          let mut factors = Vec::new();
          flatten_times(expr, &mut factors);
          c_like_times(&factors, true)
        }
        BinaryOperator::Divide => format!("{l}/{r}"),
        BinaryOperator::Power => fortran_power(left, right),
        _ => format!("{op:?}({l},{r})"),
      }
    }
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => {
      format!("-{}", fortran_paren(operand))
    }
    Expr::UnaryOp {
      op: UnaryOperator::Not,
      operand,
    } => {
      format!(".not.{}", expr_to_fortran(operand))
    }
    Expr::List(items) => {
      let parts: Vec<String> = items.iter().map(expr_to_fortran).collect();
      format!("List({})", parts.join(","))
    }
    // `f[a][b]` is `f(a)(b)`; this also covers Derivative[n][f][x].
    Expr::CurriedCall { func, args } => {
      format!("{}({})", expr_to_fortran(func), fortran_args(args))
    }
    Expr::Comparison {
      operands,
      operators,
    } => c_like_comparison(operands, operators, &expr_to_fortran, true),
    _ => expr_to_string(expr),
  }
}

/// `base**exponent`, with the parentheses Fortran needs: `**` binds tighter
/// than anything but an atom, so a compound or negative exponent — and a base
/// that is itself a sum, product, quotient or power — has to be wrapped.
/// An exponent of -1 (or -1/2) is written as a reciprocal instead.
fn fortran_power(base: &Expr, exponent: &Expr) -> String {
  if is_rational_exponent(exponent, 1, 2) {
    return format!("Sqrt({})", expr_to_fortran(base));
  }
  if is_rational_exponent(exponent, -1, 2) {
    return format!("1/Sqrt({})", expr_to_fortran(base));
  }
  if matches!(exponent, Expr::Integer(-1)) {
    return format!("1/{}", fortran_paren(base));
  }
  // `**` is right-associative, so a Power exponent needs no parentheses; a
  // sum, product or negative one does.
  let exponent_needs_parens = matches!(exponent, Expr::FunctionCall { name, .. }
      if matches!(name.as_str(), "Plus" | "Times"))
    || matches!(
      exponent,
      Expr::BinaryOp {
        op: BinaryOperator::Plus
          | BinaryOperator::Minus
          | BinaryOperator::Times
          | BinaryOperator::Divide,
        ..
      }
    )
    || matches!(
      exponent,
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        ..
      }
    )
    || matches!(exponent, Expr::Integer(n) if *n < 0)
    || matches!(exponent, Expr::Real(f) if *f < 0.0);
  let exponent_text = expr_to_fortran(exponent);
  let base_needs_parens = !matches!(
    base,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::Identifier(_)
      | Expr::Constant(_)
  ) && !matches!(base, Expr::FunctionCall { name, .. }
      if !matches!(name.as_str(), "Plus" | "Times" | "Power" | "Rational"));
  format!(
    "{}**{}",
    if base_needs_parens {
      format!("({})", expr_to_fortran(base))
    } else {
      expr_to_fortran(base)
    },
    if exponent_needs_parens {
      format!("({exponent_text})")
    } else {
      exponent_text
    }
  )
}

/// Add parentheses for Fortran output if needed
fn fortran_paren(expr: &Expr) -> String {
  let s = expr_to_fortran(expr);
  match expr {
    Expr::FunctionCall { name, .. } if name == "Plus" => format!("({s})"),
    Expr::BinaryOp {
      op: BinaryOperator::Plus,
      ..
    } => format!("({s})"),
    Expr::BinaryOp {
      op: BinaryOperator::Minus,
      ..
    } => format!("({s})"),
    Expr::Integer(n) if *n < 0 => format!("({s})"),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      ..
    } => format!("({s})"),
    _ => s,
  }
}

/// Format Fortran function arguments
fn fortran_args(args: &[Expr]) -> String {
  args
    .iter()
    .map(expr_to_fortran)
    .collect::<Vec<_>>()
    .join(",")
}

/// Rebuild an expression tree, applying `f` to every node. When `f` returns
/// `Some(replacement)` the node (and its subtree) is replaced; otherwise the
/// node is rebuilt with its children transformed. Mirrors the variant coverage
/// of `substitute_slot_zero_with_self` so slot-bearing template expressions are
/// fully rewritten — in particular it does **not** descend into `Function` /
/// `NamedFunction` bodies, whose slots belong to the inner function. Callers
/// that need those (e.g. display rounding, which has no scope) handle the two
/// variants in `f` themselves.
pub(crate) fn map_expr_tree(
  expr: &Expr,
  f: &dyn Fn(&Expr) -> Option<Expr>,
) -> Expr {
  if let Some(replacement) = f(expr) {
    return replacement;
  }
  let go = |e: &Expr| map_expr_tree(e, f);
  match expr {
    Expr::List(items) => Expr::List(items.iter().map(go).collect()),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(go).collect(),
    },
    // A head mapped to a symbol makes an ordinary call:
    // `Defer[Int][u, x]` with `Defer[Int]` → `Int` is `Int[u, x]`.
    Expr::CurriedCall { func, args } => {
      let func = go(func);
      if let Expr::Identifier(name) = &func {
        Expr::FunctionCall {
          name: name.clone(),
          args: args.iter().map(go).collect(),
        }
      } else {
        Expr::CurriedCall {
          func: Box::new(func),
          args: args.iter().map(go).collect(),
        }
      }
    }
    Expr::BinaryOp { op, left, right } => binop(*op, go(left), go(right)),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(go(operand)),
    },
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands.iter().map(go).collect(),
      operators: operators.clone(),
    },
    Expr::CompoundExpr(items) => {
      Expr::CompoundExpr(items.iter().map(go).collect())
    }
    Expr::Association(items) => {
      Expr::Association(items.iter().map(|(k, v)| (go(k), go(v))).collect())
    }
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(go(pattern), go(replacement)),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(go(pattern), go(replacement)),
    Expr::PrefixApply { func, arg } => Expr::PrefixApply {
      func: Box::new(go(func)),
      arg: Box::new(go(arg)),
    },
    Expr::Postfix { expr: e, func } => Expr::Postfix {
      expr: Box::new(go(e)),
      func: Box::new(go(func)),
    },
    Expr::Map { func, list } => Expr::Map {
      func: Box::new(go(func)),
      list: Box::new(go(list)),
    },
    Expr::Apply { func, list } => Expr::Apply {
      func: Box::new(go(func)),
      list: Box::new(go(list)),
    },
    Expr::MapApply { func, list } => Expr::MapApply {
      func: Box::new(go(func)),
      list: Box::new(go(list)),
    },
    Expr::ReplaceAll { expr: e, rules } => Expr::ReplaceAll {
      expr: Box::new(go(e)),
      rules: Box::new(go(rules)),
    },
    Expr::ReplaceRepeated { expr: e, rules } => Expr::ReplaceRepeated {
      expr: Box::new(go(e)),
      rules: Box::new(go(rules)),
    },
    Expr::Part { expr: e, index } => Expr::Part {
      expr: Box::new(go(e)),
      index: Box::new(go(index)),
    },
    // Pure-function bodies and the remaining structural nodes.
    other => crate::syntax::map_children(other, &go),
  }
}

/// Convert anonymous-function slots into `TemplateSlot` markers inside an
/// embedded `<* … *>` expression: `#`/`#1` → `TemplateSlot[1]` and the named
/// `#key` (parsed as `Slot["key"]`) → `TemplateSlot[key]`.
fn slots_to_template_slots(expr: &Expr) -> Expr {
  map_expr_tree(expr, &|e| match e {
    // The slots of a pure function are its own.
    Expr::Function { .. } => Some(e.clone()),
    Expr::Slot(n) => {
      Some(call("TemplateSlot", vec![Expr::Integer(*n as i128)]))
    }
    Expr::FunctionCall { name, args } if name == "Slot" && args.len() == 1 => {
      let key = match &args[0] {
        // Named slots use a string key (`TemplateSlot["name"]`).
        Expr::String(s) => Expr::String(s.clone()),
        Expr::Integer(n) => Expr::Integer(*n),
        other => other.clone(),
      };
      Some(call1("TemplateSlot", key))
    }
    _ => None,
  })
}

/// Parse the body of an embedded `<* … *>` template expression into an `Expr`
/// with its slots converted to `TemplateSlot` markers. Returns `None` if the
/// body is empty or fails to parse.
fn parse_template_expression(body: &str) -> Option<Expr> {
  let body = body.trim();
  if body.is_empty() {
    return None;
  }
  crate::syntax::string_to_expr(body)
    .ok()
    .map(|parsed| slots_to_template_slots(&parsed))
}

/// What the slots of a template are filled from.
#[derive(Clone, Copy)]
struct TemplateArguments<'a> {
  /// The arguments a numbered slot counts.
  positional: &'a [Expr],
  /// Further arguments whose associations fill named slots.
  more: &'a [Expr],
  /// The function inserted values go through.
  insertion: Option<&'a Expr>,
}

/// Parse a template string into the `TemplateObject` parts list: a list of
/// literal `String` segments, `TemplateSlot[key]` markers, and
/// `TemplateExpression[expr]` nodes. A `` `name` `` slot becomes
/// `TemplateSlot["name"]`, a `` `1` `` slot becomes `TemplateSlot[1]`, and a
/// blank slot is numbered by its place among all slots. A `<* expr *>` section
/// becomes `TemplateExpression[expr]` with `#`/`#key` slot references
/// rewritten to `TemplateSlot`. An unterminated backtick or `<*` is literal
/// text, and adjacent markers have an empty string between them. The error is
/// the offset of a `<* … *>` section that is no expression.
fn parse_template_parts(template: &str) -> Result<Vec<Expr>, usize> {
  let mut parts: Vec<Expr> = Vec::new();
  let mut slots: i128 = 0;
  let mut literal_from = 0;
  let mut push = |literal: &str, marker: Option<Expr>| {
    if !literal.is_empty() || (marker.is_some() && !parts.is_empty()) {
      parts.push(str_expr(literal));
    }
    parts.extend(marker);
  };
  let mut i = 0;
  while let Some(found) = template[i..].find(['`', '<']) {
    let at = i + found;
    let rest = &template[at..];
    if let Some(section) = rest.strip_prefix("<*") {
      let Some(len) = section.find("*>") else {
        i = at + 1;
        continue;
      };
      let expr = parse_template_expression(&section[..len]).ok_or(at)?;
      push(
        &template[literal_from..at],
        Some(call1("TemplateExpression", expr)),
      );
      i = at + 2 + len + 2;
      literal_from = i;
    } else if let Some(section) = rest.strip_prefix('`')
      && let Some(len) = section.find('`')
    {
      let key = &section[..len];
      slots += 1;
      let key = if key.trim().is_empty() {
        Expr::Integer(slots)
      } else if key.bytes().all(|b| b.is_ascii_digit())
        && let Ok(n) = key.parse::<i128>()
      {
        Expr::Integer(n)
      } else {
        str_expr(key)
      };
      push(
        &template[literal_from..at],
        Some(call1("TemplateSlot", key)),
      );
      i = at + 1 + len + 1;
      literal_from = i;
    } else {
      i = at + 1;
    }
  }
  push(&template[literal_from..], None);
  Ok(parts)
}

/// Build the `TemplateObject` of a template string: `rest` are the arguments
/// after the string (bound arguments and options), which come before the
/// default options that `head` (`StringTemplate` or `XMLTemplate`) adds. The
/// result renders identically to wolframscript, e.g.
/// `TemplateObject[{Hello , TemplateSlot[name]}, CombinerFunction -> StringJoin,
/// InsertionFunction -> TextString, MetaInformation -> <||>]`.
pub fn build_template_object(
  head: &str,
  template: &str,
  rest: &[Expr],
) -> Expr {
  let parts = match parse_template_parts(template) {
    Ok(parts) => parts,
    Err(offset) => {
      let before = &template[..offset];
      let line = before.matches('\n').count() + 1;
      let column = before
        .rsplit('\n')
        .next()
        .map_or(0, |l| l.chars().count())
        .max(1);
      crate::emit_message(&format!(
        "{head}::badexpr: Syntax error on TemplateExpression at line {line} \
         column {column}."
      ));
      return fail_expr();
    }
  };
  let defaults = [
    ("CombinerFunction", id_expr("StringJoin")),
    (
      "InsertionFunction",
      if head == "XMLTemplate" {
        str_expr("HTMLFragment")
      } else {
        id_expr("TextString")
      },
    ),
    ("MetaInformation", Expr::Association(Vec::new())),
  ];
  let mut object_args: Vec<Expr> = vec![Expr::List(parts.into())];
  object_args.extend(rest.iter().cloned());
  let given = template_options(rest);
  report_unknown_template_options(head, given);
  for (name, value) in defaults {
    if template_option(given, name).is_none() {
      object_args.push(rule_expr(id_expr(name), value));
    }
  }
  call("TemplateObject", object_args)
}

/// Whether templates take an option of this name.
fn is_template_option(name: &str) -> bool {
  matches!(
    name,
    "CombinerFunction" | "InsertionFunction" | "MetaInformation"
  )
}

/// Report the options `head` was given that templates do not take.
fn report_unknown_template_options(head: &str, options: &[Expr]) {
  let named: Vec<(String, Expr)> = options
    .iter()
    .filter_map(template_option_name)
    .map(|name| (name, Expr::Integer(0)))
    .collect();
  report_unknown_options(head, &named, is_template_option);
}

/// The trailing options of a template's arguments.
fn template_options(args: &[Expr]) -> &[Expr] {
  let n = args
    .iter()
    .rev()
    .take_while(|a| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .count();
  &args[args.len() - n..]
}

/// The name an option rule sets.
fn template_option_name(option: &Expr) -> Option<String> {
  match option {
    Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. } => {
      match pattern.as_ref() {
        Expr::Identifier(n) | Expr::String(n) => Some(n.clone()),
        _ => None,
      }
    }
    _ => None,
  }
}

/// `StringTemplate[text, args, opts]` and `XMLTemplate[…]`: the template
/// object of a string or of the text in a file, one per element of a list.
/// Anything else stays.
pub fn string_template_ast(
  head: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let Some(source) = args.first() else {
    return Ok(unevaluated(head, args));
  };
  let positional = args.len() - template_options(args).len();
  if positional > 2 {
    return Ok(unevaluated(head, args));
  }
  match source {
    Expr::String(text) => Ok(build_template_object(head, text, &args[1..])),
    Expr::List(items) => Ok(Expr::List(
      items
        .iter()
        .map(|item| {
          let mut each = args.to_vec();
          each[0] = item.clone();
          string_template_ast(head, &each)
        })
        .collect::<Result<Vec<_>, _>>()?
        .into(),
    )),
    #[cfg(not(target_arch = "wasm32"))]
    Expr::FunctionCall { name, args: file } if name == "File" => {
      let [Expr::String(path)] = &file[..] else {
        return Ok(unevaluated(head, args));
      };
      Ok(file_template(head, path, &args[1..]))
    }
    _ => Ok(unevaluated(head, args)),
  }
}

/// The template object of the text in the file `path`.
#[cfg(not(target_arch = "wasm32"))]
pub fn file_template(head: &str, path: &str, rest: &[Expr]) -> Expr {
  // Relative paths resolve against the virtual working directory.
  if let Ok(text) = std::fs::read_to_string(crate::vfs::resolve(path)) {
    return build_template_object(head, &text, rest);
  }
  crate::emit_message_to_stdout(&crate::syntax::lay_out_quoted(
    format!("{head}::fnfnd: File \"{path}\" not found."),
    path,
  ));
  fail_expr()
}

/// The bound value for a `TemplateSlot[key]`: an integer key counts the
/// positional arguments (0 is their head `List`); any other key is looked up
/// in the associations among the arguments.
fn template_slot_value(
  key: &Expr,
  args: &TemplateArguments,
) -> Result<Option<Expr>, InterpreterError> {
  if let Expr::Integer(n) = key {
    return Ok(match usize::try_from(*n) {
      Ok(0) => Some(id_expr("List")),
      Ok(n) => args.positional.get(n - 1).cloned(),
      Err(_) => None,
    });
  }
  let found = args.positional.iter().chain(args.more).find_map(|item| {
    let Expr::Association(pairs) = item else {
      return None;
    };
    pairs
      .iter()
      .find(|(k, _)| crate::evaluator::pattern_matching::expr_equal(k, key))
      .map(|(_, value)| value)
  });
  match found {
    // A delayed value is evaluated afresh on every use.
    Some(Expr::RuleDelayed { replacement, .. }) => {
      crate::evaluator::evaluate_expr_to_expr(replacement).map(Some)
    }
    other => Ok(other.cloned()),
  }
}

/// Insert a value into a template: through the insertion function in force.
fn template_insert(
  value: Expr,
  insertion: Option<&Expr>,
) -> Result<Expr, InterpreterError> {
  match insertion {
    // HTML text: markup characters of anything but a string are escaped.
    Some(Expr::String(f)) if f == "HTMLFragment" => Ok(match value {
      Expr::String(_) => value,
      ref ratio if crate::functions::polynomial_ast::is_rational(ratio) => {
        Expr::String(expr_to_string(ratio))
      }
      other => match text_string_ast(&[other])? {
        Expr::String(ref text) => Expr::String(
          text
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;"),
        ),
        text => text,
      },
    }),
    Some(f) => apply_and_evaluate(f, value),
    None => Ok(value),
  }
}

/// Whether `e` holds a `TemplateSlot`, `TemplateExpression`, `TemplateIf`
/// or another of the template heads that applying a template fills.
fn contains_template_part(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args } => {
      name.starts_with("Template") || args.iter().any(contains_template_part)
    }
    Expr::List(items) => items.iter().any(contains_template_part),
    Expr::Association(pairs) => pairs
      .iter()
      .any(|(k, v)| contains_template_part(k) || contains_template_part(v)),
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => contains_template_part(pattern) || contains_template_part(replacement),
    Expr::BinaryOp { left, right, .. } => {
      contains_template_part(left) || contains_template_part(right)
    }
    Expr::UnaryOp { operand, .. } => contains_template_part(operand),
    Expr::Comparison { operands, .. } => {
      operands.iter().any(contains_template_part)
    }
    _ => false,
  }
}

/// TemplateApply[template, args, opts]: fill the slots of a template string,
/// a `TemplateObject` or any expression with template parts in it. The
/// arguments are the elements of a list or one single argument.
pub fn template_apply_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let Some(template) = args.first() else {
    return Ok(unevaluated("TemplateApply", args));
  };
  // A rule for a string key is an argument, not an option.
  let options = template_options(&args[1..]);
  let options = &options[options
    .iter()
    .take_while(|o| {
      matches!(o, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::String(_)))
    })
    .count()..];
  let positional = &args[..args.len() - options.len()];
  if let Expr::String(text) = template {
    // The template string's own defaults give way to the options here.
    let known: Vec<Expr> = options
      .iter()
      .filter(|o| {
        template_option_name(o).is_some_and(|n| is_template_option(&n))
      })
      .cloned()
      .collect();
    let mut with_object = args.to_vec();
    with_object[0] = build_template_object("StringTemplate", text, &known);
    return template_apply_ast(&with_object);
  }
  if positional.len() > 2 {
    return Ok(unevaluated("TemplateApply", args));
  }
  let given: Vec<Expr> = match positional.get(1) {
    None => Vec::new(),
    Some(Expr::List(items)) => items.to_vec(),
    Some(single) => vec![single.clone()],
  };
  template_apply(template, &given, options)
}

/// Fill `template` with `given`; `options` are what `TemplateApply` was
/// called with, which the template's own options override.
pub fn template_apply(
  template: &Expr,
  given: &[Expr],
  options: &[Expr],
) -> Result<Expr, InterpreterError> {
  let failed = |bad: &Expr| {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "TemplateApply::malformed: Invalid template argument ",
      bad,
      "",
    ));
    Ok(fail_expr())
  };
  if matches!(template, Expr::Identifier(f) if f == "$Failed") {
    return Ok(template.clone());
  }
  let is_object = matches!(template, Expr::FunctionCall { name, .. }
    if name == "TemplateObject");
  let (body, bound, own): (&Expr, Option<&Expr>, &[Expr]) = match template {
    Expr::FunctionCall { name, args } if name == "TemplateObject" => {
      let own = template_options(args);
      match &args[..args.len() - own.len()] {
        [body] => (body, None, own),
        [body, bound] => (body, Some(bound), own),
        _ => return failed(template),
      }
    }
    // Without template parts there is nothing to fill: the expression,
    // already evaluated, comes back as it is.
    other if !contains_template_part(other) => return Ok(other.clone()),
    other => (other, None, &[]),
  };
  // A list of rules in the place of the bound arguments holds options.
  let listed: &[Expr] = match bound {
    Some(Expr::List(items))
      if !items.is_empty() && template_options(items).len() == items.len() =>
    {
      items
    }
    _ => &[],
  };
  // Unknown options are reported by each of the two option lookups.
  for _ in 0..if is_object { 2 } else { 0 } {
    report_unknown_template_options("TemplateObject", listed);
    report_unknown_template_options("TemplateApply", options);
  }
  let option = |name: &str| {
    template_option(listed, name)
      .or_else(|| template_option(own, name))
      .or_else(|| template_option(options, name))
  };
  let bound: Option<Vec<Expr>> = match bound {
    None => None,
    Some(Expr::List(items)) => Some(items.to_vec()),
    Some(single) => Some(vec![single.clone()]),
  };
  // Bound arguments take the numbered slots; named ones they leave out are
  // still looked up in the arguments given.
  let arguments = match &bound {
    Some(bound) => TemplateArguments {
      positional: bound,
      more: given,
      insertion: option("InsertionFunction"),
    },
    None => TemplateArguments {
      positional: given,
      more: &[],
      insertion: option("InsertionFunction"),
    },
  };
  let mut parts = match expand_template_parts(body, &arguments)? {
    Ok(parts) => parts,
    Err(bad) => return failed(&bad),
  };
  let filled = if parts.len() == 1 {
    parts.remove(0)
  } else {
    // Nothing left, or several spliced pieces, is a Sequence.
    call("Sequence", parts)
  };
  match option("CombinerFunction").filter(|_| is_object) {
    Some(combiner) => apply_and_evaluate(combiner, filled),
    None => crate::evaluator::evaluate_expr_to_expr(&filled),
  }
}

/// StringPartition[string, n] partitions string into non-overlapping substrings of length n.
/// StringPartition[string, n, d] partitions with offset d.
pub fn string_partition_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("StringPartition", args);
  // A non-string first argument stays unevaluated.
  let s = match &args[0] {
    Expr::String(s) => s.clone(),
    _ => return Ok(unevaluated()),
  };
  // The block size (position 2) must be a positive machine integer; anything
  // else (0, negative, non-integer, symbolic) emits ::intpm and leaves the
  // call unevaluated — matching wolframscript, rather than raising an error.
  // `UpTo[n]` takes blocks of n characters, or the fewer that remain at
  // the end (`StringPartition["abcdefg", UpTo[3]]` is `{abc, def, g}`).
  // With an offset, the block need only not be negative, and is looked at
  // first.
  let count = match &args[1] {
    Expr::FunctionCall { name, args: up }
      if name == "UpTo" && up.len() == 1 =>
    {
      &up[0]
    }
    n => n,
  };
  let bad_offset = args
    .get(2)
    .is_some_and(|d| !matches!(d, Expr::Integer(d) if *d > 0));
  if args.len() >= 3
    && !matches!(count, Expr::Integer(n) if *n > 0 || *n == 0 && bad_offset)
  {
    if !matches!(count, Expr::Integer(0)) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "StringPartition::intnm: Non-negative machine-sized integer expected \
         at position 2 in ",
        &unevaluated(),
        ".",
      ));
    }
    return Ok(unevaluated());
  }
  let (n, up_to) = match &args[1] {
    // (An offset out of place is reported first.)
    _ if bad_offset => (1, false),
    Expr::Integer(n) if *n > 0 && *n <= i64::MAX as i128 => {
      (*n as usize, false)
    }
    Expr::FunctionCall { name, args: up }
      if name == "UpTo"
        && up.len() == 1
        && matches!(&up[0], Expr::Integer(n) if *n > 0 && *n <= i64::MAX as i128) =>
    {
      let Expr::Integer(n) = &up[0] else {
        return Ok(unevaluated());
      };
      (*n as usize, true)
    }
    _ => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "StringPartition::intpm: Positive machine-sized integer expected at position 2 in ",
        &unevaluated(),
        ".",
      ));
      return Ok(unevaluated());
    }
  };
  // The offset (position 3) must likewise be a positive integer; it defaults
  // to the block size.
  let d = if args.len() >= 3 {
    match &args[2] {
      Expr::Integer(d) if *d > 0 => *d as usize,
      _ => {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "StringPartition::intp: Positive integer expected at position 3 in ",
          &unevaluated(),
          ".",
        ));
        return Ok(unevaluated());
      }
    }
  } else {
    n
  };

  let chars: Vec<char> = s.chars().collect();
  let mut parts = Vec::new();
  let mut i = 0;
  while i + n <= chars.len() || (up_to && i < chars.len()) {
    let end = (i + n).min(chars.len());
    let part: String = chars[i..end].iter().collect();
    parts.push(Expr::String(part));
    i += d;
  }
  Ok(Expr::List(parts.into()))
}

// ─── DictionaryWordQ ──────────────────────────────────────────────

use std::sync::LazyLock;

/// The bundled word list in its original case and dictionary order.
static DICTIONARY_LIST: LazyLock<Vec<String>> = LazyLock::new(|| {
  use flate2::read::GzDecoder;
  use std::io::Read;

  let compressed = woxi_data::DICTIONARY_WORDS_TXT_GZ;
  let mut decoder = GzDecoder::new(compressed);
  let mut text = String::new();
  decoder
    .read_to_string(&mut text)
    .expect("Failed to decompress dictionary");

  text.lines().map(str::to_string).collect()
});

/// The bundled words keyed by their lower-case form.
static DICTIONARY_WORDS: LazyLock<
  std::collections::HashMap<String, Vec<&'static str>>,
> = LazyLock::new(|| {
  let mut map: std::collections::HashMap<String, Vec<&'static str>> =
    std::collections::HashMap::new();
  for w in DICTIONARY_LIST.iter() {
    map.entry(w.to_lowercase()).or_default().push(w.as_str());
  }
  map
});

/// Whether s is a dictionary word: an entry as written, capitalized or in
/// all capitals ("hello", "Hello", "HELLO"), but not a capitalized entry in
/// lower case ("paris") unless case is ignored.
fn is_dictionary_word(s: &str, ignore_case: bool) -> bool {
  let Some(entries) = DICTIONARY_WORDS.get(&s.to_lowercase()) else {
    return false;
  };
  ignore_case
    || entries.iter().any(|w| {
      let mut chars = w.chars();
      let capitalized: String = chars
        .next()
        .map_or_default(|c| c.to_uppercase().chain(chars).collect());
      s == *w || s == capitalized || s == w.to_uppercase()
    })
}

/// The `IgnoreCase -> True | False` and `Language -> "English"` options of
/// the dictionary functions: `Some(ignore_case)`, or `None` for anything
/// else (another language has no bundled dictionary).
fn dictionary_options(opts: &[Expr]) -> Option<bool> {
  let mut ignore_case = false;
  for opt in opts {
    let Expr::Rule {
      pattern,
      replacement,
    } = opt
    else {
      return None;
    };
    match (pattern.as_ref(), replacement.as_ref()) {
      (Expr::Identifier(n), Expr::Identifier(v)) if n == "IgnoreCase" => {
        match v.as_str() {
          "True" => ignore_case = true,
          "False" => ignore_case = false,
          _ => return None,
        }
      }
      (Expr::Identifier(n), Expr::String(l))
        if n == "Language" && l == "English" => {}
      _ => return None,
    }
  }
  Some(ignore_case)
}

/// DictionaryLookup[patt] - all dictionary words matching the string pattern
/// DictionaryLookup[patt, n] - at most the first n matches
/// DictionaryLookup[] - the whole word list
pub fn dictionary_lookup_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let split = args
    .iter()
    .position(|a| matches!(a, Expr::Rule { .. }))
    .unwrap_or(args.len());
  let (positional, opts) = args.split_at(split);
  let Some(ignore_case) = dictionary_options(opts) else {
    return Ok(unevaluated("DictionaryLookup", args));
  };
  if positional.len() > 2 {
    return Ok(unevaluated("DictionaryLookup", args));
  }
  let novalid = |e: &Expr| {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "DictionaryLookup::novalid: Element ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(e),
      crate::syntax::MessagePiece::Text(
        " is not a valid string or pattern element in DictionaryLookup[]"
          .to_string(),
      ),
    ]));
    Ok(unevaluated("DictionaryLookup", args))
  };
  // A {"language", patt} pair names the dictionary; only English is here.
  let patt = match positional.first() {
    Some(pair @ Expr::List(items))
      if items.len() == 2 && matches!(&items[0], Expr::String(_)) =>
    {
      if !is_valid_string_pattern(&items[1]) {
        return novalid(pair);
      }
      if let Expr::String(lang) = &items[0]
        && lang != "English"
      {
        crate::emit_message(&format!(
          "DictionaryLookup::nodict: The dictionary {lang} is not available."
        ));
        return Ok(Expr::List(vec![].into()));
      }
      Some(items[1].clone())
    }
    // No alternatives at all look up every word.
    Some(Expr::List(items)) if items.is_empty() => None,
    Some(p) if !is_valid_string_pattern(p) => {
      if let Expr::FunctionCall { .. } = p {
        let bad = invalid_string_pattern_element(p).unwrap_or(p);
        crate::emit_message(&format!(
          "StringExpression::invld: Element {} is not a valid string or \
           pattern element in {}.",
          string_pattern_message_form(bad),
          string_pattern_message_form(p)
        ));
        return Ok(unevaluated("DictionaryLookup", args));
      }
      return novalid(p);
    }
    Some(p) => Some(p.clone()),
    None => None,
  };
  let limit = match positional.get(1) {
    None => None,
    Some(Expr::Integer(n)) if *n >= 0 => Some(*n as usize),
    Some(_) => return Ok(unevaluated("DictionaryLookup", args)),
  };
  let case_option = Expr::Rule {
    pattern: Box::new(Expr::Identifier("IgnoreCase".to_string())),
    replacement: Box::new(bool_expr(ignore_case)),
  };
  let mut out = Vec::new();
  for word in DICTIONARY_LIST.iter() {
    if limit.is_some_and(|n| out.len() >= n) {
      break;
    }
    let keep = match &patt {
      None => true,
      Some(p) => matches!(
        string_match_q_ast(&[
          Expr::String(word.clone()),
          p.clone(),
          case_option.clone()
        ])?,
        Expr::Identifier(ref t) if t == "True"
      ),
    };
    if keep {
      out.push(Expr::String(word.clone()));
    }
  }
  Ok(Expr::List(out.into()))
}

/// DictionaryWordQ[string] - True if string is a dictionary word
pub fn dictionary_word_q_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  if args.is_empty() {
    return Err(InterpreterError::EvaluationError(
      "DictionaryWordQ expects 1 argument".into(),
    ));
  }
  let Some(ignore_case) = dictionary_options(&args[1..]) else {
    return Ok(unevaluated("DictionaryWordQ", args));
  };
  match &args[0] {
    Expr::String(s) => Ok(bool_expr(
      s.is_empty() || is_dictionary_word(s, ignore_case),
    )),
    _ => Ok(unevaluated("DictionaryWordQ", args)),
  }
}

/// URLEncode[string] - percent-encode a string for use in URLs
pub fn url_encode_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (positional, opts) =
    crate::evaluator::dispatch::split_trailing_options(args);
  let (Ok(charset), [arg]) = (character_encoding_option(&opts), positional)
  else {
    return Ok(unevaluated("URLEncode", args));
  };
  url_encode_with(arg, charset.unwrap_or(ByteCharset::Utf8))
    .map(|r| r.unwrap_or_else(|| unevaluated("URLEncode", args)))
}

fn url_encode_with(
  arg: &Expr,
  charset: ByteCharset,
) -> Result<Option<Expr>, InterpreterError> {
  let evaluated = crate::evaluator::evaluate_expr_to_expr(arg)?;
  Ok(Some(match &evaluated {
    Expr::String(s) => Expr::String(percent_encode_with(s, charset)),
    Expr::Integer(n) => Expr::String(n.to_string()),
    Expr::Real(f) => Expr::String(format!("{f}")),
    Expr::BigFloat(digits, _) => Expr::String(
      crate::functions::math_ast::numerical::plain_bigfloat_digits(digits)
        .into_owned(),
    ),
    Expr::Identifier(id) if id == "None" => Expr::String(String::new()),
    Expr::FunctionCall { name, .. } if name == "Missing" => {
      Expr::String(String::new())
    }
    Expr::List(items) => {
      // Thread over lists, whose every element has to encode
      // (`URLEncode[{a -> 1}]` stays as it is).
      let mut encoded = Vec::with_capacity(items.len());
      for item in items {
        let Some(e) = url_encode_with(item, charset)? else {
          return Ok(None);
        };
        encoded.push(e);
      }
      Expr::List(encoded.into())
    }
    _ => return Ok(None),
  }))
}

/// URLDecode[string] - decode a percent-encoded URL string
pub fn url_decode_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (positional, opts) =
    crate::evaluator::dispatch::split_trailing_options(args);
  let (Ok(charset), [arg]) = (character_encoding_option(&opts), positional)
  else {
    return Ok(unevaluated("URLDecode", args));
  };
  let charset = charset.unwrap_or(ByteCharset::Utf8);
  fn decode(e: &Expr, charset: ByteCharset) -> Option<Expr> {
    match e {
      Expr::String(s) => Some(Expr::String(percent_decode_with(
        &s.replace('+', " "),
        charset,
      ))),
      Expr::List(items) => Some(Expr::List(
        items
          .iter()
          .map(|item| decode(item, charset))
          .collect::<Option<Vec<_>>>()?
          .into(),
      )),
      _ => None,
    }
  }
  let evaluated = crate::evaluator::evaluate_expr_to_expr(arg)?;
  Ok(
    decode(&evaluated, charset)
      .unwrap_or_else(|| unevaluated("URLDecode", args)),
  )
}

/// Render a query key/value to its string form before percent-encoding.
/// Strings pass through verbatim; True/False lower-case (matching WL); other
/// atoms use their standard textual form.
fn query_stringify(e: &Expr) -> String {
  match e {
    Expr::String(s) => s.clone(),
    Expr::Identifier(id) if id == "True" => "true".to_string(),
    Expr::Identifier(id) if id == "False" => "false".to_string(),
    _ => expr_to_string(e),
  }
}

/// A query key or value encoded the way URLQueryEncode does (spaces as `+`,
/// unlike URLEncode which emits "%20").
pub fn url_query_component(s: &str) -> String {
  url_query_component_with(s, ByteCharset::Utf8)
}

/// A query key or value encoded like `url_query_component`, with the bytes of
/// the given character encoding.
pub(crate) fn url_query_component_with(
  s: &str,
  charset: ByteCharset,
) -> String {
  percent_encode_with(s, charset).replace("%20", "+")
}

/// One `key=value` pair of a URL query; a `None` value is a key alone.
pub(crate) type QueryPair = (String, Option<String>);

/// The values a query parameter stands for: lists are flattened into
/// repeated parameters, `None` and `Missing` are a key without a value and
/// a `URL` contributes its address.
fn query_values(v: &Expr, out: &mut Vec<Option<String>>) {
  match v {
    Expr::List(items) => items.iter().for_each(|i| query_values(i, out)),
    Expr::Identifier(id) if id == "None" || id == "Missing" => out.push(None),
    Expr::FunctionCall { name, .. } if name == "Missing" => out.push(None),
    Expr::FunctionCall { name, args } if name == "URL" && args.len() == 1 => {
      out.push(Some(query_stringify(&args[0])));
    }
    other => out.push(Some(query_stringify(other))),
  }
}

/// The query pairs of an association or a list of rules, or `None` when
/// `e` is neither.
pub(crate) fn query_pairs(e: &Expr) -> Option<Vec<QueryPair>> {
  let entries: Vec<(&Expr, &Expr)> = match e {
    Expr::Association(entries) => entries.iter().map(|(k, v)| (k, v)).collect(),
    Expr::List(items) => items
      .iter()
      .map(|item| match item {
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
      .collect::<Option<_>>()?,
    _ => return None,
  };
  let mut pairs = Vec::new();
  for (k, v) in entries {
    let key = query_stringify(k);
    let mut values = Vec::new();
    query_values(v, &mut values);
    pairs.extend(values.into_iter().map(|v| (key.clone(), v)));
  }
  Some(pairs)
}

/// The `"SortQueries"` and `"RemoveEmptyQueries"` options shared by
/// `URLQueryEncode`, `URLQueryDecode` and `URLBuild`, taken out of `opts`.
pub(crate) fn take_query_options(
  opts: &mut Vec<(String, Expr)>,
) -> (bool, bool) {
  let mut flag = |name: &str| -> bool {
    match opts.iter().position(|(o, _)| o == name) {
      Some(i) => {
        let (_, v) = opts.remove(i);
        matches!(v, Expr::Identifier(ref t) if t == "True")
      }
      None => false,
    }
  };
  let sort_queries = flag("SortQueries");
  let remove_empty = flag("RemoveEmptyQueries");
  (sort_queries, remove_empty)
}

/// Applies `"RemoveEmptyQueries"` (drop pairs without a value or with an
/// empty one) and `"SortQueries"` (order the pairs by key).
pub(crate) fn arrange_query_pairs(
  pairs: &mut Vec<QueryPair>,
  sort_queries: bool,
  remove_empty: bool,
) {
  if remove_empty {
    pairs.retain(|(_, v)| v.as_deref().is_some_and(|v| !v.is_empty()));
  }
  if sort_queries {
    // A stable sort keeps the values of a repeated key in order;
    // wolfram_string_order is 1 when a comes first, -1 when b does.
    pairs.sort_by(|(a, _), (b, _)| {
      crate::functions::list_helpers_ast::wolfram_string_order(b, a).cmp(&0)
    });
  }
}

/// The query string of `pairs`, percent-encoded with `charset`.
pub(crate) fn encode_query_pairs(
  pairs: &[QueryPair],
  charset: ByteCharset,
) -> String {
  pairs
    .iter()
    .map(|(k, v)| {
      let key = url_query_component_with(k, charset);
      match v {
        Some(v) => format!("{key}={}", url_query_component_with(v, charset)),
        None => key,
      }
    })
    .collect::<Vec<_>>()
    .join("&")
}

/// The pairs of a query string; a parameter without `=` has an empty value.
pub(crate) fn decode_query_pairs(s: &str) -> Vec<(String, String)> {
  if s.is_empty() {
    return Vec::new();
  }
  // Query components separate "+" as space, so restore that before percent
  // decoding (a literal "+" arrives percent-encoded as "%2B").
  let decode = |part: &str| percent_decode(&part.replace('+', " "));
  s.split('&')
    .map(|segment| {
      let (raw_key, raw_val) = segment.split_once('=').unwrap_or((segment, ""));
      (decode(raw_key), decode(raw_val))
    })
    .collect()
}

/// URLQueryEncode[assoc | {rules...}] - build a URL query string.
pub fn url_query_encode_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (positional, mut opts) =
    crate::evaluator::dispatch::split_trailing_options(args);
  let (sort_queries, remove_empty) = take_query_options(&mut opts);
  let (Ok(charset), [arg]) = (character_encoding_option(&opts), positional)
  else {
    return Ok(unevaluated("URLQueryEncode", args));
  };
  let charset = charset.unwrap_or(ByteCharset::Utf8);
  let evaluated = crate::evaluator::evaluate_expr_to_expr(arg)?;
  let Some(mut pairs) = query_pairs(&evaluated) else {
    return Ok(unevaluated("URLQueryEncode", args));
  };
  arrange_query_pairs(&mut pairs, sort_queries, remove_empty);
  Ok(Expr::String(encode_query_pairs(&pairs, charset)))
}

/// URLQueryDecode[string] - parse a URL query string into a list of rules.
/// `OptionValue::nodef` for each option `known` rejects: functions that
/// read their options through `OptionValue` report an unknown one this way
/// and carry on without it.
fn report_unknown_options(
  head: &str,
  opts: &[(String, Expr)],
  known: impl Fn(&str) -> bool,
) {
  for (name, _) in opts {
    if !known(name) {
      crate::emit_message(&format!(
        "OptionValue::nodef: Unknown option {name} for {head}."
      ));
    }
  }
}

pub fn url_query_decode_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let (positional, mut opts) =
    crate::evaluator::dispatch::split_trailing_options(args);
  let (sort_queries, remove_empty) = take_query_options(&mut opts);
  // Any other option is reported and ignored.
  report_unknown_options("URLQueryDecode", &opts, |_| false);
  let [arg] = positional else {
    return Ok(unevaluated("URLQueryDecode", args));
  };
  let evaluated = crate::evaluator::evaluate_expr_to_expr(arg)?;
  if matches!(&evaluated, Expr::Identifier(s) if s == "None") {
    return Ok(Expr::List(vec![].into()));
  }
  let Expr::String(s) = &evaluated else {
    return Ok(unevaluated("URLQueryDecode", args));
  };
  let mut pairs: Vec<QueryPair> = decode_query_pairs(s)
    .into_iter()
    .map(|(k, v)| (k, Some(v)))
    .collect();
  arrange_query_pairs(&mut pairs, sort_queries, remove_empty);
  let rules = pairs
    .into_iter()
    .map(|(k, v)| {
      rule_expr(Expr::String(k), Expr::String(v.unwrap_or_default()))
    })
    .collect::<Vec<_>>();
  Ok(Expr::List(rules.into()))
}

/// Where wolframscript puts a byte an encoding gives no character: the
/// private-use character U+F200 + byte, which encodes back to nothing.
const UNDEFINED_BYTE_BASE: u32 = 0xF200;

/// The characters of the bytes 0x80–0xFF in MacintoshRoman, as
/// wolframscript's table has them — the classic Mac OS Roman set, with ¤
/// rather than € at 0xDB, Greek μ and Δ, ◇ at 0xD7 and U+FDFF for the Apple
/// logo.
const MACINTOSH_ROMAN_HIGH: [u32; 128] = [
  0x00C4, 0x00C5, 0x00C7, 0x00C9, 0x00D1, 0x00D6, 0x00DC, 0x00E1, 0x00E0,
  0x00E2, 0x00E4, 0x00E3, 0x00E5, 0x00E7, 0x00E9, 0x00E8, 0x00EA, 0x00EB,
  0x00ED, 0x00EC, 0x00EE, 0x00EF, 0x00F1, 0x00F3, 0x00F2, 0x00F4, 0x00F6,
  0x00F5, 0x00FA, 0x00F9, 0x00FB, 0x00FC, 0x2020, 0x00B0, 0x00A2, 0x00A3,
  0x00A7, 0x2022, 0x00B6, 0x00DF, 0x00AE, 0x00A9, 0x2122, 0x00B4, 0x00A8,
  0x2260, 0x00C6, 0x00D8, 0x221E, 0x00B1, 0x2264, 0x2265, 0x00A5, 0x03BC,
  0x2202, 0x2211, 0x220F, 0x03C0, 0x222B, 0x00AA, 0x00BA, 0x03A9, 0x00E6,
  0x00F8, 0x00BF, 0x00A1, 0x00AC, 0x221A, 0x0192, 0x2248, 0x0394, 0x00AB,
  0x00BB, 0x2026, 0x00A0, 0x00C0, 0x00C3, 0x00D5, 0x0152, 0x0153, 0x2013,
  0x2014, 0x201C, 0x201D, 0x2018, 0x2019, 0x00F7, 0x25C7, 0x00FF, 0x0178,
  0x2215, 0x00A4, 0x2039, 0x203A, 0xFB01, 0xFB02, 0x2021, 0x00B7, 0x201A,
  0x201E, 0x2030, 0x00C2, 0x00CA, 0x00C1, 0x00CB, 0x00C8, 0x00CD, 0x00CE,
  0x00CF, 0x00CC, 0x00D3, 0x00D4, 0xFDFF, 0x00D2, 0x00DA, 0x00DB, 0x00D9,
  0x0131, 0x02C6, 0x02DC, 0x00AF, 0x02D8, 0x02D9, 0x02DA, 0x00B8, 0x02DD,
  0x02DB, 0x02C7,
];

/// The characters of the bytes 0x80–0x9F in WindowsANSI (code page 1252);
/// the five bytes it leaves undefined are U+F200 + byte. From 0xA0 on the
/// code page agrees with ISO Latin-1.
const WINDOWS_ANSI_C1: [u32; 32] = [
  0x20AC, 0xF281, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6,
  0x2030, 0x0160, 0x2039, 0x0152, 0xF28D, 0x017D, 0xF28F, 0xF290, 0x2018,
  0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161,
  0x203A, 0x0153, 0xF29D, 0x017E, 0x0178,
];

/// A character encoding, as named by `CharacterEncoding` or the encoding
/// argument of `ToCharacterCode`, `FromCharacterCode`, `ByteArrayToString`
/// and `StringToByteArray`.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ByteCharset {
  Utf8,
  Latin1,
  Ascii,
  PrintableAscii,
  MacintoshRoman,
  WindowsAnsi,
}

impl ByteCharset {
  /// The encoding a `CharacterEncoding` value names, if it is one of these.
  pub(crate) fn from_name(name: &str) -> Option<Self> {
    Some(match name {
      "UTF-8" | "UTF8" => Self::Utf8,
      "ISOLatin1" | "ISO8859-1" => Self::Latin1,
      "ASCII" => Self::Ascii,
      "PrintableASCII" => Self::PrintableAscii,
      "MacintoshRoman" => Self::MacintoshRoman,
      "WindowsANSI" => Self::WindowsAnsi,
      _ => return None,
    })
  }

  /// The character code a byte stands for in a single-byte encoding.
  fn byte_char(self, b: u8) -> u32 {
    let undefined = UNDEFINED_BYTE_BASE + u32::from(b);
    match self {
      Self::Utf8 | Self::Latin1 => u32::from(b),
      Self::Ascii if b < 0x80 => u32::from(b),
      Self::PrintableAscii if matches!(b, b'\n' | b'\r' | 0x20..=0x7E) => {
        u32::from(b)
      }
      Self::Ascii | Self::PrintableAscii => undefined,
      _ if b < 0x80 => u32::from(b),
      Self::MacintoshRoman => MACINTOSH_ROMAN_HIGH[usize::from(b - 0x80)],
      Self::WindowsAnsi if b < 0xA0 => WINDOWS_ANSI_C1[usize::from(b - 0x80)],
      Self::WindowsAnsi => u32::from(b),
    }
  }

  /// The byte a character is in a single-byte encoding, if it has one.
  fn char_byte(self, c: char) -> Option<u8> {
    let code = c as u32;
    (0..=255u8).find(|&b| {
      let mapped = self.byte_char(b);
      mapped == code && mapped != UNDEFINED_BYTE_BASE + u32::from(b)
    })
  }

  /// The bytes of `c`, or `None` when the encoding has none for it.
  fn encode_char(self, c: char) -> Option<Vec<u8>> {
    match self {
      Self::Utf8 => {
        let mut buf = [0u8; 4];
        Some(c.encode_utf8(&mut buf).as_bytes().to_vec())
      }
      _ => self.char_byte(c).map(|b| vec![b]),
    }
  }

  /// The character codes `ToCharacterCode[s, encoding]` gives: the bytes of
  /// each character, `None` for one the encoding cannot represent.
  pub(crate) fn character_codes(self, s: &str) -> Vec<Expr> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.chars() {
      match self.encode_char(c) {
        Some(bytes) => {
          out.extend(bytes.into_iter().map(|b| Expr::Integer(i128::from(b))));
        }
        None => out.push(Expr::Identifier("None".to_string())),
      }
    }
    out
  }

  /// The bytes of `s`, falling back to UTF-8 for a character the encoding
  /// has no byte for.
  pub(crate) fn encode(self, s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.chars() {
      if let Some(bytes) = self.encode_char(c) {
        out.extend(bytes);
      } else {
        let mut buf = [0u8; 4];
        out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
      }
    }
    out
  }

  /// The bytes of `s`, or the first character the encoding cannot
  /// represent.
  pub(crate) fn encode_strict(self, s: &str) -> Result<Vec<u8>, char> {
    let mut out = Vec::with_capacity(s.len());
    for c in s.chars() {
      out.extend(self.encode_char(c).ok_or(c)?);
    }
    Ok(out)
  }

  /// Decode bytes quietly.
  pub(crate) fn decode(self, bytes: &[u8]) -> String {
    let codes: Vec<u32> = bytes.iter().map(|b| u32::from(*b)).collect();
    self.decode_codes(&codes, false)
  }

  /// Decode bytes the way `ByteArrayToString` does, reporting each byte
  /// sequence that is not UTF-8.
  pub(crate) fn decode_reporting(self, bytes: &[u8]) -> String {
    let codes: Vec<u32> = bytes.iter().map(|b| u32::from(*b)).collect();
    self.decode_codes(&codes, true)
  }

  /// Decode character codes the way `FromCharacterCode[codes, encoding]`
  /// does: codes below 256 are bytes in the encoding, larger ones are
  /// characters already. In UTF-8, a sequence that does not decode is
  /// reported (when `report`), its first byte kept as the character of that
  /// code, and decoding resumes right after it. Structurally sound
  /// sequences decode even when overlong, as in wolframscript.
  pub(crate) fn decode_codes(self, codes: &[u32], report: bool) -> String {
    let push = |out: &mut String, code: u32| {
      out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
    };
    let mut out = String::with_capacity(codes.len());
    if self != Self::Utf8 {
      for &code in codes {
        match u8::try_from(code) {
          Ok(b) => push(&mut out, self.byte_char(b)),
          Err(_) => push(&mut out, code),
        }
      }
      return out;
    }
    let continuation = |c: u32| (0x80..=0xBF).contains(&c);
    let mut i = 0;
    while i < codes.len() {
      let lead = codes[i];
      let (need, initial) = match lead {
        0..=0x7F | 0x100.. => {
          push(&mut out, lead);
          i += 1;
          continue;
        }
        0xC0..=0xDF => (1, lead & 0x1F),
        0xE0..=0xEF => (2, lead & 0x0F),
        0xF0..=0xF7 => (3, lead & 0x07),
        _ => (0, 0),
      };
      let mut got = 0;
      while got < need
        && i + 1 + got < codes.len()
        && continuation(codes[i + 1 + got])
      {
        got += 1;
      }
      if need > 0 && got == need {
        let code = codes[i + 1..=i + need]
          .iter()
          .fold(initial, |acc, c| (acc << 6) | (c & 0x3F));
        push(&mut out, code);
        i += need + 1;
        continue;
      }
      if report {
        // The bytes tried: the lead, its continuations, and the byte that
        // broke the sequence, if there was one.
        let end = (i + got + 2).min(codes.len());
        let end = if need == 0 { i + 1 } else { end };
        let shown = codes[i..end]
          .iter()
          .map(u32::to_string)
          .collect::<Vec<_>>()
          .join(", ");
        crate::emit_message(&format!(
          "$CharacterEncoding::utf8: The byte sequence {{{shown}}} could not be \
           interpreted as a character in the UTF-8 character encoding."
        ));
      }
      push(&mut out, lead);
      i += 1;
    }
    out
  }
}

/// The `CharacterEncoding` option among trailing options: `Ok(None)` when it
/// is absent, `Err(())` when an option is not CharacterEncoding or names an
/// unsupported encoding.
pub(crate) fn character_encoding_option(
  opts: &[(String, Expr)],
) -> Result<Option<ByteCharset>, ()> {
  let mut found = None;
  for (name, value) in opts {
    match (name.as_str(), value) {
      ("CharacterEncoding", Expr::String(enc)) => {
        found = Some(ByteCharset::from_name(enc).ok_or(())?);
      }
      _ => return Err(()),
    }
  }
  Ok(found)
}

fn percent_encode_with(s: &str, charset: ByteCharset) -> String {
  let mut result = String::with_capacity(s.len() * 3);
  for byte in &charset.encode(s) {
    match *byte {
      // Unreserved characters (RFC 3986): ALPHA / DIGIT / "-" / "." / "_" / "~"
      b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
        result.push(*byte as char);
      }
      _ => {
        result.push('%');
        result.push_str(&format!("{byte:02X}"));
      }
    }
  }
  result
}

pub(crate) fn percent_decode(s: &str) -> String {
  percent_decode_with(s, ByteCharset::Utf8)
}

fn percent_decode_with(s: &str, charset: ByteCharset) -> String {
  let mut result = Vec::new();
  let bytes = s.as_bytes();
  let mut i = 0;
  while i < bytes.len() {
    if bytes[i] == b'%'
      && i + 2 < bytes.len()
      && let Ok(byte) = u8::from_str_radix(&s[i + 1..i + 3], 16)
    {
      result.push(byte);
      i += 3;
      continue;
    }
    result.push(bytes[i]);
    i += 1;
  }
  charset.decode(&result)
}

/// StringToByteArray[string] - convert a string to a ByteArray (UTF-8 encoding)
/// StringToByteArray[string, encoding] - encoded in that encoding
pub fn string_to_byte_array_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "StringToByteArray expects 1 or 2 arguments".into(),
    ));
  }
  let Expr::String(s) = &args[0] else {
    return Ok(unevaluated("StringToByteArray", args));
  };
  let charset = match args.get(1) {
    None => ByteCharset::Utf8,
    Some(Expr::String(name)) => match ByteCharset::from_name(name) {
      Some(charset) => charset,
      None => return Ok(unevaluated("StringToByteArray", args)),
    },
    Some(_) => return Ok(unevaluated("StringToByteArray", args)),
  };
  let bytes = match charset.encode_strict(s) {
    Ok(bytes) => bytes,
    Err(c) => {
      let Some(Expr::String(name)) = args.get(1) else {
        unreachable!("UTF-8 encodes every character")
      };
      crate::emit_message(&format!(
        "StringToByteArray::notinenc: The character '{c}' (code point {}) \
         cannot be represented in character encoding {name}.",
        c as u32
      ));
      return Ok(unevaluated("StringToByteArray", args));
    }
  };
  use base64::Engine;
  let engine = base64::engine::general_purpose::STANDARD;
  let b64 = engine.encode(&bytes);
  Ok(call1("ByteArray", Expr::String(b64)))
}

/// ByteArrayToString[bytearray] - convert a ByteArray to a string (UTF-8 decoding)
/// ByteArrayToString[bytearray, encoding] - decoded in that encoding
pub fn byte_array_to_string_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  if args.is_empty() || args.len() > 2 {
    return Err(InterpreterError::EvaluationError(
      "ByteArrayToString expects 1 or 2 arguments".into(),
    ));
  }
  // Extract bytes from ByteArray
  if let Expr::FunctionCall {
    name,
    args: ba_args,
  } = &args[0]
    && name == "ByteArray"
    && ba_args.len() == 1
  {
    let bytes: Vec<u8> = match &ba_args[0] {
      Expr::String(b64) => {
        use base64::Engine;
        let engine = base64::engine::general_purpose::STANDARD;
        engine.decode(b64).unwrap_or_default()
      }
      Expr::List(items) => items
        .iter()
        .filter_map(|item| {
          if let Expr::Integer(n) = item {
            Some(*n as u8)
          } else {
            None
          }
        })
        .collect(),
      _ => {
        return Ok(unevaluated("ByteArrayToString", args));
      }
    };
    // The encoding decides how the bytes read; one Woxi does not know
    // leaves the call unevaluated.
    let charset = match args.get(1) {
      None => ByteCharset::Utf8,
      Some(Expr::String(name)) => match ByteCharset::from_name(name) {
        Some(charset) => charset,
        None => return Ok(unevaluated("ByteArrayToString", args)),
      },
      Some(_) => return Ok(unevaluated("ByteArrayToString", args)),
    };
    return Ok(Expr::String(charset.decode_reporting(&bytes)));
  }
  crate::emit_message(&crate::syntax::format_message_with_expr(
    "ByteArrayToString::barray: ",
    &args[0],
    " is not a ByteArray object or {}.",
  ));
  Ok(unevaluated("ByteArrayToString", args))
}

/// Extract the bytes of a ByteArray, which stores its data either as a base64
/// string or as a list of integer byte values.
pub fn byte_array_bytes(expr: &Expr) -> Option<Vec<u8>> {
  if let Expr::FunctionCall { name, args } = expr
    && name == "ByteArray"
    && args.len() == 1
  {
    use base64::Engine;
    let engine = base64::engine::general_purpose::STANDARD;
    return match &args[0] {
      Expr::String(b64) => engine.decode(b64).ok(),
      Expr::List(items) => items
        .iter()
        .map(|e| match e {
          Expr::Integer(n) if (0..=255).contains(n) => Some(*n as u8),
          _ => None,
        })
        .collect(),
      _ => None,
    };
  }
  None
}

/// The encodings of `BaseEncode` and `BaseDecode`.
#[derive(Clone, Copy)]
enum BaseEncoding {
  Base16,
  Base64,
  Base85,
}

/// The encoding named at position 2 (`"Base64"` by default). `None` when
/// there is no such encoding, which is reported.
fn base_encoding(function: &str, args: &[Expr]) -> Option<BaseEncoding> {
  let name = match args.get(1) {
    None => return Some(BaseEncoding::Base64),
    Some(Expr::String(name)) => name,
    Some(other) => {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{function}::strx: String expected instead of "),
        other,
        ".",
      ));
      return None;
    }
  };
  match name.as_str() {
    "Base16" => Some(BaseEncoding::Base16),
    "Base64" => Some(BaseEncoding::Base64),
    "Base85ASCII" => Some(BaseEncoding::Base85),
    _ => {
      crate::emit_message(&format!(
        "{function}::invbase: Expecting \"Base16\", \"Base64\" or \
         \"Base85ASCII\" instead of {name}."
      ));
      None
    }
  }
}

/// ASCII85: four bytes are five digits in base 85, counted from `!`, and four
/// zero bytes are `z`. A shorter group at the end drops as many digits as it
/// lacks bytes.
fn base85_encode(bytes: &[u8]) -> String {
  let mut encoded = String::new();
  for group in bytes.chunks(4) {
    let mut padded = [0; 4];
    padded[..group.len()].copy_from_slice(group);
    let mut value = u32::from_be_bytes(padded);
    if value == 0 && group.len() == 4 {
      encoded.push('z');
      continue;
    }
    let mut digits = [0; 5];
    for digit in digits.iter_mut().rev() {
      *digit = b'!' + (value % 85) as u8;
      value /= 85;
    }
    encoded.extend(
      digits[..=group.len()]
        .iter()
        .map(|digit| char::from(*digit)),
    );
  }
  encoded
}

fn base85_decode(text: &str) -> Option<Vec<u8>> {
  let mut bytes = Vec::new();
  let mut group = Vec::new();
  let decode = |group: &[u8], bytes: &mut Vec<u8>| {
    let digit = |i: usize| u32::from(group.get(i).copied().unwrap_or(84));
    let value =
      (0..5).try_fold(0u32, |v, i| v.checked_mul(85)?.checked_add(digit(i)))?;
    bytes.extend(&value.to_be_bytes()[..group.len() - 1]);
    Some(())
  };
  for c in text.bytes().filter(|c| !c.is_ascii_whitespace()) {
    match c {
      b'z' if group.is_empty() => bytes.extend([0; 4]),
      b'!'..=b'u' => {
        group.push(c - b'!');
        if group.len() == 5 {
          decode(&group, &mut bytes)?;
          group.clear();
        }
      }
      _ => return None,
    }
  }
  match group.len() {
    0 => {}
    // A single digit holds no byte.
    1 => return None,
    _ => decode(&group, &mut bytes)?,
  }
  Some(bytes)
}

fn base16_decode(text: &str) -> Option<Vec<u8>> {
  let digits = text
    .chars()
    .map(|c| c.to_digit(16))
    .collect::<Option<Vec<u32>>>()?;
  digits
    .len()
    .is_multiple_of(2)
    .then(|| digits.chunks(2).map(|d| (d[0] * 16 + d[1]) as u8).collect())
}

/// BaseEncode[ByteArray[...], encoding] — a ByteArray as text, in Base64
/// unless another encoding is named.
pub fn base_encode_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use base64::Engine;
  let unevaluated = || Ok(unevaluated("BaseEncode", args));
  let Some(bytes) = byte_array_bytes(&args[0]) else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BaseEncode::barray: ",
      &args[0],
      " is not a ByteArray object.",
    ));
    return unevaluated();
  };
  let Some(encoding) = base_encoding("BaseEncode", args) else {
    return unevaluated();
  };
  Ok(Expr::String(match encoding {
    BaseEncoding::Base16 => {
      const DIGITS: [char; 16] = [
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D',
        'E', 'F',
      ];
      let digit = |d: u8| DIGITS[usize::from(d)];
      bytes
        .iter()
        .flat_map(|b| [digit(b >> 4), digit(b & 15)])
        .collect()
    }
    BaseEncoding::Base64 => {
      base64::engine::general_purpose::STANDARD.encode(&bytes)
    }
    BaseEncoding::Base85 => base85_encode(&bytes),
  }))
}

/// BaseDecode["string", encoding] — decode a string to a ByteArray.
pub fn base_decode_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  use base64::Engine;
  let unevaluated = || Ok(unevaluated("BaseDecode", args));
  let Expr::String(text) = &args[0] else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "BaseDecode::strx: String expected instead of ",
      &args[0],
      ".",
    ));
    return unevaluated();
  };
  let Some(encoding) = base_encoding("BaseDecode", args) else {
    return unevaluated();
  };
  let engine = base64::engine::general_purpose::STANDARD;
  let (bytes, name) = match encoding {
    BaseEncoding::Base16 => (base16_decode(text), "Base16"),
    BaseEncoding::Base64 => (engine.decode(text).ok(), "Base64"),
    BaseEncoding::Base85 => (base85_decode(text), "Base85ASCII"),
  };
  if let Some(bytes) = bytes {
    // Base64 is Woxi's representation of a ByteArray.
    Ok(call1("ByteArray", Expr::String(engine.encode(bytes))))
  } else {
    crate::emit_message(&format!(
      "BaseDecode::decfail: Failed to decode {text} as {name}."
    ));
    unevaluated()
  }
}

/// How much of `source` is correct syntax, in characters: all of it, or two
/// more than there are when something has to follow (`SyntaxLength["1+"]` is
/// 4), or the characters before the error.
pub fn syntax_length(source: &str) -> usize {
  let length = |s: &str| s.chars().count();
  if source.trim().is_empty() || crate::parse(source).is_ok() {
    return length(source);
  }
  // Scan for what is still open at the end.
  let mut closers = String::new();
  let mut chars = source.chars().peekable();
  let mut comments = 0;
  let mut in_string = false;
  while let Some(c) = chars.next() {
    let next = chars.peek().copied();
    if in_string {
      if c == '\\' {
        chars.next();
      }
      in_string = c != '"';
      continue;
    }
    match c {
      '(' if next == Some('*') => {
        chars.next();
        comments += 1;
      }
      '*' if comments > 0 && next == Some(')') => {
        chars.next();
        comments -= 1;
      }
      _ if comments > 0 => {}
      '"' => in_string = true,
      '(' => closers.insert(0, ')'),
      '[' => closers.insert(0, ']'),
      '{' => closers.insert(0, '}'),
      ')' | ']' | '}' if closers.starts_with(c) => {
        closers.remove(0);
      }
      _ => {}
    }
  }
  if in_string || comments > 0 {
    return length(source);
  }
  let continues = ["", " x"].iter().any(|operand| {
    crate::parse(&format!("{source}{operand}{closers}")).is_ok()
  });
  if continues {
    return length(source) + 2;
  }
  // The longest beginning that is correct or can be continued.
  let mut end = source.len();
  while let Some((i, _)) = source[..end].char_indices().next_back() {
    end = i;
    let beginning = &source[..end];
    if syntax_length(beginning) >= length(beginning) {
      return length(beginning);
    }
  }
  0
}

/// TextSentences["string"] — split a string into sentences.
/// TextSentences["string", n] — first n sentences.
///
/// Rule-based segmentation approximating Wolfram's NLP behavior:
/// a sentence ends at a run of `.`/`!`/`?` (plus any closing quotes or
/// brackets) followed by whitespace or end of input — unless the run is
/// an ellipsis or the preceding token is an abbreviation.
pub fn text_sentences_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = |args: &[Expr]| unevaluated("TextSentences", args);

  if args.is_empty() || args.len() > 2 {
    return Ok(unevaluated(args));
  }
  // Both arguments are checked, the text first.
  let limit = match args.get(1) {
    None => Ok(None),
    Some(Expr::Integer(n)) if *n >= 1 => Ok(Some(*n as usize)),
    Some(_) => Err(()),
  };
  let arg2 = || {
    crate::emit_message(
      "TextSentences::arg2: Positive integer expected at position 2.",
    );
  };
  let Expr::String(text) = &args[0] else {
    crate::emit_message(
      "TextSentences::arg1: String or ContentObject expected at position 1.",
    );
    if limit.is_err() {
      arg2();
    }
    return Ok(unevaluated(args));
  };
  let Ok(limit) = limit else {
    arg2();
    return Ok(unevaluated(args));
  };

  let mut sentences: Vec<Expr> = split_sentences(text)
    .into_iter()
    .map(Expr::String)
    .collect();
  if let Some(n) = limit {
    sentences.truncate(n);
  }
  Ok(Expr::List(sentences.into()))
}

fn split_sentences(text: &str) -> Vec<String> {
  let chars: Vec<char> = text.chars().collect();
  let mut sentences = Vec::new();
  let mut start = 0usize;
  let mut i = 0usize;

  while i < chars.len() {
    if !matches!(chars[i], '.' | '!' | '?') {
      i += 1;
      continue;
    }

    // Collect the terminator run (e.g. ".", "?!", "...")
    let run_start = i;
    while i < chars.len() && matches!(chars[i], '.' | '!' | '?') {
      i += 1;
    }
    let run_len = i - run_start;
    let all_dots = chars[run_start..i].iter().all(|&c| c == '.');

    // Include closing quotes/brackets in the sentence
    while i < chars.len()
      && matches!(
        chars[i],
        '"' | '\'' | '\u{201d}' | '\u{2019}' | ')' | ']' | '}'
      )
    {
      i += 1;
    }
    let boundary_end = i;

    // A boundary needs trailing whitespace or end of input
    // (so decimals like "5.50" never split)
    if boundary_end < chars.len() && !chars[boundary_end].is_whitespace() {
      continue;
    }
    // An ellipsis does not end a sentence
    if all_dots && run_len >= 3 {
      continue;
    }
    // Abbreviations (only relevant for a single ".") do not end a sentence
    if all_dots
      && run_len == 1
      && is_abbreviation(&chars[..run_start], &chars[boundary_end..])
    {
      continue;
    }

    let sentence: String = chars[start..boundary_end].iter().collect();
    let sentence = sentence.trim();
    if !sentence.is_empty() {
      sentences.push(sentence.to_string());
    }
    start = boundary_end;
  }

  // Trailing text without a terminator is its own sentence
  let rest: String = chars[start..].iter().collect();
  let rest = rest.trim();
  if !rest.is_empty() {
    sentences.push(rest.to_string());
  }

  sentences
}

/// Decide whether the token directly before a `.` is an abbreviation.
/// `before` is everything up to (not including) the period;
/// `after` is everything after the boundary (starting at the whitespace).
fn is_abbreviation(before: &[char], after: &[char]) -> bool {
  // Token immediately preceding the period (letters and internal periods)
  let mut tok_start = before.len();
  while tok_start > 0 && !before[tok_start - 1].is_whitespace() {
    tok_start -= 1;
  }
  let token: String = before[tok_start..].iter().collect();
  // Strip leading quotes/brackets from the token
  let token = token
    .trim_start_matches(['"', '\'', '\u{201c}', '\u{2018}', '(', '[', '{']);

  if token.is_empty() {
    return false;
  }

  // Tokens with internal periods: U.S.A, p.m, a.m, e.g, i.e, ...
  if token.contains('.') {
    return true;
  }
  // Single-letter initials: "J. Smith"
  if token.chars().count() == 1 && token.chars().all(char::is_alphabetic) {
    return true;
  }
  // Titles and common abbreviations that never end a sentence
  const ALWAYS: &[&str] = &[
    "Mr", "Mrs", "Ms", "Dr", "Prof", "Rev", "Gen", "Sen", "Rep", "Sgt", "Col",
    "Capt", "Lt", "Mt", "St", "vs", "cf", "al",
  ];
  if ALWAYS.contains(&token) {
    return true;
  }
  // Abbreviations that only continue when followed by a number
  // ("No. 5", "Fig. 3", "Eq. 2")
  const BEFORE_NUMBER: &[&str] = &["No", "Fig", "Eq", "Sec", "Ch", "pp", "p"];
  if BEFORE_NUMBER.contains(&token) {
    let next = after.iter().find(|c| !c.is_whitespace());
    return matches!(next, Some(c) if c.is_ascii_digit());
  }

  false
}

/// Whether the expression is (or contains) a `Quantity`.
fn contains_quantity(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, .. } if name == "Quantity" => true,
    Expr::FunctionCall { args, .. } => args.iter().any(contains_quantity),
    Expr::List(items) => items.iter().any(contains_quantity),
    _ => false,
  }
}

/// Render `Quantity[magnitude, unit]` as text. `abbreviated` picks the
/// `TextString` form (which also applies the TextString number rules to the
/// magnitude); otherwise the unit is spelled out, as `ToString` writes it.
pub(crate) fn quantity_to_text(
  args: &[Expr],
  abbreviated: bool,
) -> Option<String> {
  if args.len() != 2 {
    return None;
  }
  let (magnitude, unit) = (&args[0], &args[1]);
  let is_one = matches!(magnitude, Expr::Integer(1));
  let magnitude_text = if abbreviated {
    text_string_render(magnitude)
      .unwrap_or_else(|| text_string_to_string_form(magnitude))
  } else {
    // The full ToString path, so an exact fraction keeps its 2D layout.
    text_string_to_string_form(magnitude)
  };
  let unit_text = crate::functions::quantity_ast::quantity_unit_text(
    unit,
    is_one,
    abbreviated,
  )?;
  use crate::functions::quantity_ast::UnitText;
  Some(match unit_text {
    UnitText::Prefix(p) => format!("{p}{magnitude_text}"),
    UnitText::PrefixWords(p, words) => {
      format!("{p}{magnitude_text} {words}")
    }
    UnitText::Suffix(s) => format!("{magnitude_text}{s}"),
    UnitText::Words(words) => {
      // A magnitude that spans several lines (a fraction) carries the unit on
      // its baseline: "1250" over "---- feet" over "381".
      let lines: Vec<&str> = magnitude_text.split('\n').collect();
      if lines.len() > 1 {
        let bar = lines
          .iter()
          .position(|l| {
            !l.trim().is_empty() && l.trim().chars().all(|c| c == '-')
          })
          .unwrap_or(lines.len() - 1);
        lines
          .iter()
          .enumerate()
          .map(|(i, l)| {
            if i == bar {
              format!("{l} {words}")
            } else {
              (*l).to_string()
            }
          })
          .collect::<Vec<_>>()
          .join("\n")
      } else {
        format!("{magnitude_text} {words}")
      }
    }
  })
}

/// `TextString[expr]` — the human-readable text form. Numbers differ from
/// `ToString`: every approximate real is written in full decimal (never
/// `1.23457*^6`), a real whose integer part is shorter than six digits keeps a
/// fractional digit (`2.` is "2.0"), and an exact numeric expression that is
/// not a bare symbol is numericized to six significant digits (`1/3` is
/// "0.333333", `Sqrt[2]` is "1.41421", while `Pi` stays "Pi").
pub fn text_string_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  // The first argument is the subject, even if it is a rule.
  let (_, opts) = crate::evaluator::dispatch::split_trailing_options(
    args.get(1..).unwrap_or(&[]),
  );
  let positional = &args[..args.len() - opts.len()];
  // An option TextString does not take is reported and ignored.
  let known = |name: &str| {
    matches!(
      name,
      "AssociationFormat"
        | "BooleanStrings"
        | "DateFormat"
        | "ElidedForms"
        | "ListFormat"
        | "MissingString"
        | "TimeFormat"
        | "TimeZone"
    )
  };
  let opts: Vec<(String, Expr)> = if let [_] = positional {
    report_unknown_options("TextString", &opts, known);
    opts.into_iter().filter(|(name, _)| known(name)).collect()
  } else {
    opts
  };
  let text_opts = match (positional, opts.is_empty()) {
    ([_], true) => TextStringOptions::default(),
    ([_], false) => match TextStringOptions::parse(&opts) {
      Some(o) => o,
      None => return to_string_ast(args),
    },
    _ => return to_string_ast(args),
  };
  let expr = &positional[0];
  let previous = TEXT_STRING_OPTIONS.with(|o| o.replace(text_opts));
  let rendered = text_string_render(expr);
  TEXT_STRING_OPTIONS.with(|o| o.replace(previous));
  match rendered {
    Some(rendered) => Ok(Expr::String(rendered)),
    None => to_string_ast(std::slice::from_ref(expr)),
  }
}

/// Which expressions `TextString` abbreviates to `head[…]`
/// (`ElidedForms`).
#[derive(Clone)]
enum ElidedForms {
  /// Expressions without an obvious textual form, such as graphics.
  Automatic,
  /// Every compound expression.
  All,
  /// Expressions with one of these heads.
  Heads(Vec<String>),
}

/// The formatting options of `TextString`.
#[derive(Clone)]
struct TextStringOptions {
  /// `ListFormat -> {left, sep, right}`.
  list: [String; 3],
  /// `AssociationFormat -> {left, sep, right, arrow}`.
  association: [String; 4],
  /// `BooleanStrings -> {true, false}`.
  booleans: [String; 2],
  /// `MissingString -> s`; `None` stands for `Automatic` (the reason).
  missing: Option<String>,
  elided: ElidedForms,
}

impl Default for TextStringOptions {
  fn default() -> Self {
    let s = |v: &str| v.to_string();
    TextStringOptions {
      list: [s("{"), s(", "), s("}")],
      association: [s("<|"), s(", "), s("|>"), s(" -> ")],
      booleans: [s("True"), s("False")],
      missing: Some(String::new()),
      elided: ElidedForms::Automatic,
    }
  }
}

impl TextStringOptions {
  /// The options of a `TextString` call, or `None` when one of them is not
  /// a valid setting.
  fn parse(opts: &[(String, Expr)]) -> Option<Self> {
    let mut out = TextStringOptions::default();
    let automatic =
      |v: &Expr| matches!(v, Expr::Identifier(a) if a == "Automatic");
    fn strings<const N: usize>(v: &Expr) -> Option<[String; N]> {
      let Expr::List(items) = v else { return None };
      let strs: Vec<String> = items
        .iter()
        .map(|i| match i {
          Expr::String(s) => Some(s.clone()),
          _ => None,
        })
        .collect::<Option<_>>()?;
      strs.try_into().ok()
    }
    for (name, value) in opts {
      match name.as_str() {
        "ListFormat" if automatic(value) => {}
        "ListFormat" => out.list = strings(value)?,
        "AssociationFormat" if automatic(value) => {}
        "AssociationFormat" => out.association = strings(value)?,
        "BooleanStrings" => out.booleans = strings(value)?,
        "MissingString" => {
          out.missing = match value {
            Expr::String(s) => Some(s.clone()),
            v if automatic(v) => None,
            _ => return None,
          }
        }
        "ElidedForms" => {
          out.elided = match value {
            v if automatic(v) => ElidedForms::Automatic,
            Expr::Identifier(a) if a == "All" => ElidedForms::All,
            Expr::Identifier(a) if a == "None" => {
              ElidedForms::Heads(Vec::new())
            }
            Expr::Identifier(h) => ElidedForms::Heads(vec![h.clone()]),
            Expr::List(items) => ElidedForms::Heads(
              items
                .iter()
                .map(|i| match i {
                  Expr::Identifier(h) => Some(h.clone()),
                  _ => None,
                })
                .collect::<Option<_>>()?,
            ),
            _ => return None,
          }
        }
        _ => return None,
      }
    }
    Some(out)
  }

  /// Whether a compound expression with head `head` is shown as `head[…]`.
  fn elides(&self, head: &str) -> bool {
    match &self.elided {
      ElidedForms::Automatic => {
        matches!(
          head,
          "Graphics"
            | "Graphics3D"
            | "Image"
            | "Image3D"
            | "Dataset"
            | "Failure"
            | "Sound"
        )
      }
      ElidedForms::All => true,
      ElidedForms::Heads(heads) => heads.iter().any(|h| h == head),
    }
  }
}

thread_local! {
  /// The options of the `TextString` call being rendered.
  static TEXT_STRING_OPTIONS: std::cell::RefCell<TextStringOptions> =
    std::cell::RefCell::new(TextStringOptions::default());
}

/// The `TextString` rendering of a real: full decimal notation, with a
/// fractional digit kept when the integer part is shorter than the six
/// significant digits of machine display (`100.` is "100.0", `123456.` stays
/// "123456.").
fn text_string_real(f: f64) -> String {
  // From 10^16 up TextString keeps six significant digits, padded with
  // zeros (9.87654321*^20 is "987654000000000000000.").
  if f.abs() >= 1e16 && f.is_finite() {
    return decimal_form_default(round_shortest_digits(f, 6));
  }
  let mut s = decimal_form_default(f);
  if s.ends_with('.')
    && s
      .trim_start_matches('-')
      .trim_end_matches('.')
      .chars()
      .count()
      < 6
  {
    s.push('0');
  }
  s
}

/// The numeric value of an expression that `TextString` numericizes. A bare
/// symbol is left alone (`Pi`, `E`, `GoldenRatio` print as themselves) and so
/// is anything `N` cannot reduce to a machine real.
fn text_string_numeric_value(expr: &Expr) -> Option<f64> {
  if matches!(expr, Expr::Identifier(_) | Expr::Constant(_)) {
    return None;
  }
  match crate::evaluator::evaluate_function_call_ast(
    "N",
    std::slice::from_ref(expr),
  ) {
    Ok(Expr::Real(f)) => Some(f),
    _ => None,
  }
}

/// The `TextString` form of a list element or association entry: anything the
/// number rules do not cover keeps its ordinary `ToString` rendering, so
/// `TextString[{1/2, Pi}]` is "{0.5, Pi}".
fn text_string_part(expr: &Expr) -> String {
  text_string_render(expr).unwrap_or_else(|| text_string_to_string_form(expr))
}

/// The ordinary `ToString` rendering of an expression, used wherever
/// `TextString` has no rule of its own.
fn text_string_to_string_form(expr: &Expr) -> String {
  match to_string_ast(std::slice::from_ref(expr)) {
    Ok(Expr::String(ref s)) => s.clone(),
    _ => to_string_default_form(expr),
  }
}

fn text_string_render(expr: &Expr) -> Option<String> {
  match expr {
    // Exact integers keep every digit.
    Expr::Integer(i) => return Some(i.to_string()),
    Expr::BigInteger(i) => return Some(i.to_string()),
    Expr::Real(f) => return Some(text_string_real(*f)),
    Expr::String(s) => return Some(s.clone()),
    Expr::List(items) => {
      let parts: Vec<String> = items.iter().map(text_string_part).collect();
      let [l, sep, r] = TEXT_STRING_OPTIONS.with(|o| o.borrow().list.clone());
      return Some(format!("{l}{}{r}", parts.join(&sep)));
    }
    Expr::Association(pairs) => {
      let [l, sep, r, arrow] =
        TEXT_STRING_OPTIONS.with(|o| o.borrow().association.clone());
      let parts: Vec<String> = pairs
        .iter()
        .map(|(k, v)| {
          format!("{}{arrow}{}", text_string_part(k), text_string_part(v))
        })
        .collect();
      return Some(format!("{l}{}{r}", parts.join(&sep)));
    }
    Expr::Identifier(b) if b == "True" || b == "False" => {
      let [t, f] = TEXT_STRING_OPTIONS.with(|o| o.borrow().booleans.clone());
      return Some(if b == "True" { t } else { f });
    }
    Expr::FunctionCall { name, .. }
      if TEXT_STRING_OPTIONS.with(|o| o.borrow().elides(name)) =>
    {
      return Some(format!("{name}[\u{2026}]"));
    }
    // An extended-precision number keeps every digit it carries.
    Expr::BigFloat(..) => return Some(text_string_to_string_form(expr)),
    // A missing value contributes nothing to the text.
    // `MissingString -> Automatic` shows the reason instead.
    Expr::FunctionCall { name, args } if name == "Missing" => {
      return Some(
        match TEXT_STRING_OPTIONS.with(|o| o.borrow().missing.clone()) {
          Some(s) => s,
          None => args.first().map_or_default(text_string_part),
        },
      );
    }
    // A quantity abbreviates its unit: "3 m".
    Expr::FunctionCall { name, args } if name == "Quantity" => {
      return quantity_to_text(args, true);
    }
    // `TextString` does not apply format rules, so a held `Definition[sym]`
    // reads as the call itself rather than as the definition text.
    Expr::FunctionCall { name, args }
      if (name == "Definition" || name == "FullDefinition")
        && args.len() == 1
        && matches!(&args[0], Expr::Identifier(_)) =>
    {
      return Some(format!("{}[{}]", name, text_string_part(&args[0])));
    }
    _ => {}
  }

  // Real and undirected infinities print as the symbol.
  let direction = crate::functions::expr_form::infinity_children(expr);
  if !TEXT_STRING_HELD.get()
    && direction
      .as_deref()
      .is_some_and(|d| matches!(d, [] | [Expr::Integer(1 | -1)]))
  {
    let negative = matches!(
      crate::evaluator::evaluate_function_call_ast(
        "Sign",
        std::slice::from_ref(expr),
      ),
      Ok(Expr::Integer(-1))
    );
    return Some(if negative { "-\u{221e}" } else { "\u{221e}" }.to_string());
  }

  // A complex number shows both parts, the imaginary one always as a real and
  // its sign carried by the operator: `2 + 3 I` is "2 + 3.0i".
  if crate::functions::predicate_ast::is_complex_number(expr) {
    let part = |head: &str| {
      crate::evaluator::evaluate_function_call_ast(
        head,
        std::slice::from_ref(expr),
      )
      .ok()
    };
    if let (Some(re), Some(im)) = (part("Re"), part("Im"))
      && let Some(im_value) = text_string_numeric_value(&im).or(match im {
        Expr::Integer(i) => Some(i as f64),
        Expr::Real(f) => Some(f),
        _ => None,
      })
      && let Some(re_text) = match (&re, &im) {
        // An approximate complex prints both parts as reals, so `-1.5 I`
        // (whose real part is the exact 0 here) shows "0.0 - 1.5i".
        (Expr::Integer(i), Expr::Real(_)) => Some(text_string_real(*i as f64)),
        _ => text_string_render(&re),
      }
    {
      let sign = if im_value < 0.0 { "-" } else { "+" };
      return Some(format!(
        "{re_text} {sign} {}i",
        text_string_real(im_value.abs())
      ));
    }
  }

  // Any other exact numeric expression is numericized, unless it is held.
  if !TEXT_STRING_HELD.get()
    && crate::functions::predicate_ast::is_numeric_q(expr)
    && let Some(value) = text_string_numeric_value(expr)
  {
    return Some(text_string_real(value));
  }
  text_string_compound(expr)
}

thread_local! {
  /// Whether the rendered expression sits inside a held head, where
  /// `TextString` shows `Hold[1/3]` as it is written instead of numericized.
  static TEXT_STRING_HELD: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}

/// `TextString` of a compound expression: the call form of its head and
/// parts (`a + b` is "Plus[a, b]"), each part again in its text form. `None`
/// for the heads that have a layout of their own.
fn text_string_compound(expr: &Expr) -> Option<String> {
  let held_part = |held: bool, part: &Expr| {
    let previous = TEXT_STRING_HELD.replace(held || TEXT_STRING_HELD.get());
    let text = text_string_part(part);
    TEXT_STRING_HELD.set(previous);
    text
  };
  let joined = |held: bool, parts: &[Expr]| {
    parts
      .iter()
      .map(|part| held_part(held, part))
      .collect::<Vec<_>>()
      .join(", ")
  };
  match expr {
    Expr::Identifier(symbol) => {
      return symbol.rsplit_once('`').map(|(_, name)| name.to_string());
    }
    Expr::Constant(_) | Expr::Raw(_) => return None,
    Expr::Rule {
      pattern,
      replacement,
    } => {
      return Some(format!(
        "{} -> {}",
        text_string_part(pattern),
        text_string_part(replacement)
      ));
    }
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      return Some(format!(
        "{} :> {}",
        text_string_part(pattern),
        held_part(true, replacement)
      ));
    }
    Expr::CurriedCall { func, args } => {
      return Some(format!(
        "{}[{}]",
        text_string_part(func),
        joined(false, args)
      ));
    }
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      ("HoldForm" | "HoldCompleteForm", [held]) => {
        return Some(held_part(true, held));
      }
      ("Row", [Expr::List(items)]) => {
        return Some(items.iter().map(text_string_part).collect());
      }
      ("Row", [Expr::List(items), separator]) => {
        let parts: Vec<String> = items.iter().map(text_string_part).collect();
        return Some(parts.join(&text_string_part(separator)));
      }
      ("Column", [Expr::List(items)]) => {
        let parts: Vec<String> = items.iter().map(text_string_part).collect();
        return Some(parts.join("\n"));
      }
      (
        "NumberForm" | "PaddedForm" | "ScientificForm" | "EngineeringForm"
        | "AccountingForm" | "DecimalForm" | "PercentForm" | "BaseForm",
        [value, ..],
      ) => {
        // `ScientificForm` writes its power of ten in line.
        if name == "ScientificForm"
          && let Some((mantissa, exponent)) = text_string_to_string_form(expr)
            .split_once('\n')
            .and_then(|(power, line)| {
              let mantissa = line.split_whitespace().next()?;
              Some((mantissa.to_string(), power.trim().to_string()))
            })
        {
          return Some(format!("{mantissa}*10^{exponent}"));
        }
        // The base of `BaseForm` is a subscript, on the line below.
        if name == "BaseForm" && !matches!(value, Expr::List(_)) {
          return text_string_to_string_form(expr)
            .lines()
            .next()
            .map(str::to_string);
        }
        return (!crate::functions::predicate_ast::is_numeric_q(value)
          && !matches!(value, Expr::List(_)))
        .then(|| text_string_part(value));
      }
      ("DateObject" | "TimeObject", [_, ..]) => {
        // A date shows its time of day whatever its granularity.
        let date = if name == "DateObject" {
          call1("DateList", expr.clone())
        } else {
          expr.clone()
        };
        return match crate::evaluator::evaluate_expr_to_expr(&call1(
          "DateString",
          date,
        )) {
          Ok(Expr::String(ref text)) => Some(text.clone()),
          _ => None,
        };
      }
      ("URL", [Expr::String(address)]) => return Some(address.clone()),
      ("Entity", _) => return None,
      ("SparseArray" | "ByteArray" | "NumericArray" | "Graph", _) => {
        return Some("\u{2026}".to_string());
      }
      _ => {}
    },
    _ => {}
  }
  let (head, parts) = match expr {
    Expr::FunctionCall { name, args } => (name.clone(), args.to_vec()),
    // Held, `-Infinity` is still the product it was typed as.
    _ if crate::functions::calculus_ast::is_negative_infinity(expr) => (
      "Times".to_string(),
      vec![Expr::Integer(-1), id_expr("Infinity")],
    ),
    _ => match crate::functions::list_helpers_ast::expr_to_head_args(expr) {
      Some(call) => call,
      None => match crate::functions::expr_form::decompose_expr(expr) {
        crate::functions::expr_form::ExprForm::Composite { head, children } => {
          (head, children)
        }
        crate::functions::expr_form::ExprForm::Atom(_) => return None,
      },
    },
  };
  let held = matches!(
    head.as_str(),
    "Hold" | "HoldComplete" | "HoldPattern" | "Defer" | "Function"
  );
  let head = head.rsplit('`').next().unwrap_or(&head).to_string();
  Some(format!("{head}[{}]", joined(held, &parts)))
}

/// The options shared by the `NumberForm` display family (`NumberForm`,
/// `PaddedForm`, `AccountingForm`). Parsed once by `number_form_options` so
/// every head applies them the same way.
#[derive(Clone)]
pub(crate) struct NumberFormOptions {
  /// `NumberPoint` — the string standing in for the decimal point.
  point: String,
  /// `NumberSeparator[[1]]` — between integer-side digit blocks.
  int_sep: String,
  /// `NumberSeparator[[2]]` — between fractional-side digit blocks.
  frac_sep: String,
  /// `DigitBlock` — digits per block, `None` for one unbroken run.
  block: Option<usize>,
  /// `NumberPadding[[1]]` — fills the integer field to its width.
  lpad: String,
  /// `NumberPadding[[2]]` — fills the fraction past its significant digits.
  rpad: String,
  /// `NumberSigns -> {neg, pos}` as `(prefix, suffix)` pairs. A plain
  /// string is a prefix with an empty suffix; the defaults are `{"-", ""}`,
  /// or `{{"(", ")"}, ""}` for AccountingForm. The widest prefix sets the
  /// sign column and the widest suffix the closing column of a padded field.
  neg_sign: (String, String),
  pos_sign: (String, String),
  /// `SignPadding` — True puts the sign before the padding, False (the
  /// default) keeps it next to the digits.
  sign_padding: bool,
  /// `ExponentFunction -> (Null &)` — an exponent function that returns
  /// `Null` for every exponent means "never use scientific notation", so
  /// the number is written out in full.
  suppress_exponent: bool,
}

/// Parse the `NumberForm`-family options out of a display-form argument list.
/// The padding defaults differ per head: `PaddedForm` pads the integer field
/// with spaces, `NumberForm` does not pad it at all, and `AccountingForm`
/// pads neither side (so `AccountingForm[12.345, {5, 2}]` is "12.35", not
/// "12.35" padded out to the field).
/// The value a `NumberForm` / `PaddedForm` / `AccountingForm` displays
/// unchanged because there is no number in it to format: these wrappers
/// only rewrite numbers, so `NumberForm[Subscript["6c", "36"], Infinity]`
/// typesets exactly like the subscript it wraps. A `BaseForm` value is left
/// to the dedicated base-form paths.
pub fn number_form_numberless_value<'a>(
  head: &str,
  args: &'a [Expr],
) -> Option<&'a Expr> {
  fn has_number(e: &Expr) -> bool {
    match e {
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..) => true,
      Expr::String(_) | Expr::Identifier(_) | Expr::Constant(_) => false,
      Expr::List(items) => items.iter().any(has_number),
      Expr::FunctionCall { name, args } => {
        name == "BaseForm" || args.iter().any(has_number)
      }
      // Anything else (an operator form, a rule, …) may hold a number.
      _ => true,
    }
  }
  if !matches!(head, "NumberForm" | "PaddedForm" | "AccountingForm") {
    return None;
  }
  let value = args.first()?;
  if matches!(value, Expr::String(_) | Expr::List(_)) || has_number(value) {
    return None;
  }
  Some(value)
}

/// The `BaseForm[x, b]` that `NumberForm[BaseForm[x, b], Infinity, opts…]`
/// shows unchanged: unlimited precision keeps every base-b digit, so the
/// number typesets exactly like the bare `BaseForm` (digits with a
/// subscripted base). A nested `NumberForm[…, Infinity]` of the same kind
/// is seen through. `None` when a `NumberFormat` or an exponent-choosing
/// `ExponentFunction` takes over the formatting.
pub fn number_form_unlimited_base_form<'a>(
  head: &str,
  args: &'a [Expr],
) -> Option<&'a Expr> {
  if head != "NumberForm" {
    return None;
  }
  let positional: Vec<&Expr> = args
    .iter()
    .filter(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .collect();
  let [value, Expr::Identifier(spec)] = positional.as_slice() else {
    return None;
  };
  if spec != "Infinity" {
    return None;
  }
  // An outer `NumberForm[…, Infinity]` around one that already keeps every
  // digit (a formatting helper applied twice) changes nothing.
  let value: &Expr = match value {
    Expr::FunctionCall {
      name,
      args: inner_args,
    } if name == "NumberForm" => {
      number_form_unlimited_base_form(name, inner_args)?
    }
    _ => value,
  };
  if !matches!(value, Expr::FunctionCall { name, args }
    if name == "BaseForm" && args.len() == 2)
  {
    return None;
  }
  let has_option = |opt: &str| {
    args.iter().any(|a| {
      matches!(a, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(s) if s == opt))
    })
  };
  if has_option("NumberFormat")
    || (has_option("ExponentFunction") && !exponent_function_suppresses(args))
  {
    return None;
  }
  Some(value)
}

/// Whether an `ExponentFunction` option maps every exponent to `Null` —
/// Wolfram's way of asking for a number to be written out rather than put
/// in scientific notation. Probed at two exponents, which tells a
/// constant `(Null &)` apart from a function that picks one.
fn exponent_function_suppresses(args: &[Expr]) -> bool {
  let Some(f) = args.iter().find_map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(s)
      if s == "ExponentFunction") =>
    {
      Some(replacement.as_ref())
    }
    _ => None,
  }) else {
    return false;
  };
  [0i128, 12].iter().all(|&e| {
    crate::functions::list_helpers_ast::apply_func_ast(f, &Expr::Integer(e))
      .ok()
      .map(|applied| {
        crate::evaluator::evaluate_expr_to_expr(&applied).unwrap_or(applied)
      })
      .is_some_and(|v| matches!(&v, Expr::Identifier(s) if s == "Null"))
  })
}

pub(crate) fn number_form_options(
  head: &str,
  args: &[Expr],
) -> NumberFormOptions {
  let mut opts = NumberFormOptions {
    point: ".".to_string(),
    int_sep: ",".to_string(),
    frac_sep: " ".to_string(),
    block: None,
    lpad: if head == "PaddedForm" { " " } else { "" }.to_string(),
    rpad: if head == "AccountingForm" { "" } else { "0" }.to_string(),
    neg_sign: if head == "AccountingForm" {
      ("(".to_string(), ")".to_string())
    } else {
      ("-".to_string(), String::new())
    },
    pos_sign: (String::new(), String::new()),
    sign_padding: false,
    suppress_exponent: exponent_function_suppresses(args),
  };
  let text = |e: &Expr| match e {
    Expr::String(s) => Some(s.clone()),
    _ => None,
  };
  for a in args {
    let Expr::Rule {
      pattern,
      replacement,
    } = a
    else {
      continue;
    };
    let Expr::Identifier(opt) = pattern.as_ref() else {
      continue;
    };
    match opt.as_str() {
      "NumberPoint" => {
        if let Some(p) = text(replacement) {
          opts.point = p;
        }
      }
      "NumberSeparator" => match replacement.as_ref() {
        Expr::String(s) => {
          opts.int_sep.clone_from(s);
          opts.frac_sep.clone_from(s);
        }
        Expr::List(items) if items.len() == 2 => {
          if let Some(s) = text(&items[0]) {
            opts.int_sep = s;
          }
          if let Some(s) = text(&items[1]) {
            opts.frac_sep = s;
          }
        }
        _ => {}
      },
      "DigitBlock" => {
        if let Expr::Integer(n) = replacement.as_ref()
          && *n >= 1
        {
          opts.block = Some(*n as usize);
        }
      }
      // A single string pads both the integer and the fraction side, so
      // `NumberPadding -> ""` drops the trailing zeros (`2.` not `2.000`).
      "NumberPadding" => match replacement.as_ref() {
        Expr::String(s) => {
          opts.lpad.clone_from(s);
          opts.rpad.clone_from(s);
        }
        Expr::List(pad) if pad.len() == 2 => {
          if let Some(s) = text(&pad[0]) {
            opts.lpad = s;
          }
          if let Some(s) = text(&pad[1]) {
            opts.rpad = s;
          }
        }
        _ => {}
      },
      "NumberSigns" => {
        // Each sign is a prefix string or a `{prefix, suffix}` pair.
        let sign_pair = |e: &Expr| match e {
          Expr::String(s) => Some((s.clone(), String::new())),
          Expr::List(pair) if pair.len() == 2 => {
            Some((text(&pair[0])?, text(&pair[1])?))
          }
          _ => None,
        };
        if let Expr::List(signs) = replacement.as_ref()
          && signs.len() == 2
          && let (Some(neg), Some(pos)) =
            (sign_pair(&signs[0]), sign_pair(&signs[1]))
        {
          opts.neg_sign = neg;
          opts.pos_sign = pos;
        } else {
          crate::emit_message(&crate::syntax::format_message_slots(
            &format!(
              "{head}::nsgn: The value for option NumberSigns -> {{}} should be \
               a pair of strings or two pairs of strings."
            ),
            &[replacement.as_ref()],
          ));
        }
      }
      "SignPadding" => {
        opts.sign_padding =
          matches!(replacement.as_ref(), Expr::Identifier(s) if s == "True");
      }
      _ => {}
    }
  }
  opts
}

/// Separators a full digit field of `digits` columns receives at this block
/// size. They widen the padded field, so `PaddedForm[123456, 8, DigitBlock ->
/// 3]` reserves 8 digit columns plus the two separators that a full field
/// would carry.
fn digit_block_separators(digits: usize, block: Option<usize>) -> usize {
  match block {
    Some(b) if b >= 1 && digits >= 1 => (digits - 1) / b,
    _ => 0,
  }
}

/// Render one scalar of the `NumberForm` display family with its options
/// applied. `spec` is the positional precision argument (`n`, `{n, f}` or
/// none). Returns None when the value is not a machine number, when the spec
/// is malformed, or when the number renders in scientific notation and the
/// caller must fall back to the 2D form.
fn number_form_family_scalar(
  head: &str,
  value: &Expr,
  spec: Option<&Expr>,
  opts: &NumberFormOptions,
) -> Option<String> {
  let (neg, magnitude) = match value {
    Expr::Integer(i) => (*i < 0, Expr::Integer(i.abs())),
    Expr::Real(f) => (*f < 0.0, Expr::Real(f.abs())),
    // An arbitrary-precision real shows no more digits under a fixed
    // `{n, f}` spec than a machine one holds, so it is laid out the same way
    // (the f64 payload of `BigFloat` is its precision, not its value).
    Expr::BigFloat(digits, prec) if matches!(spec, Some(Expr::Integer(_))) => {
      let magnitude = digits.strip_prefix('-').unwrap_or(digits);
      (
        digits.starts_with('-'),
        Expr::BigFloat(magnitude.to_string(), *prec),
      )
    }
    Expr::BigFloat(digits, _)
      if matches!(spec, Some(Expr::List(parts)) if parts.len() == 2
        && matches!(&parts[0], Expr::Integer(n) if *n <= 15)) =>
    {
      let v = digits.parse::<f64>().ok()?;
      (v < 0.0, Expr::Real(v.abs()))
    }
    _ => return None,
  };
  let is_integer = matches!(magnitude, Expr::Integer(_));
  // The fixed `{n, f}` spec is the only one that pads the fraction; the
  // significant-figure specs render the value as-is.
  let fixed = match spec {
    Some(Expr::List(parts)) if parts.len() == 2 => {
      match (&parts[0], &parts[1]) {
        (n, Expr::Integer(f)) if *f >= 0 => {
          Some((number_form_digit_budget(n).filter(|n| *n >= 0)?, *f as i64))
        }
        _ => return None,
      }
    }
    _ => None,
  };
  // Body digits, and the exponent when the value goes to scientific notation.
  let (body, exp) = match (fixed, spec) {
    (Some((n, f)), _) => {
      if head == "AccountingForm" || opts.suppress_exponent {
        (number_form_fixed_to_string(&magnitude, n, f)?, None)
      } else {
        number_form_fixed_parts(&magnitude, n, f)?
      }
    }
    (None, Some(Expr::Integer(n))) => {
      if head == "AccountingForm" || opts.suppress_exponent {
        // AccountingForm never switches to scientific notation.
        (number_form_to_string(&magnitude, *n as i64)?, None)
      } else {
        let (mantissa, exp) = number_form_parts(&magnitude, *n as i64)?;
        (mantissa, exp)
      }
    }
    (None, None) => {
      if head == "AccountingForm" || opts.suppress_exponent {
        match &magnitude {
          Expr::Integer(i) => (i.to_string(), None),
          Expr::Real(f) => (decimal_form_default(*f), None),
          _ => return None,
        }
      } else {
        let (mantissa, exp) = number_form_parts(&magnitude, 6)?;
        (mantissa, exp)
      }
    }
    (None, Some(_)) => return None,
  };

  // `had_point` keeps the decimal point in place even when every fractional
  // digit turns out to be padding (`NumberForm[50., {3, 1}]` is "50.0").
  let (int_digits, mut frac_digits, had_point) = match body.split_once('.') {
    Some((ip, fp)) => (ip.to_string(), fp.to_string(), true),
    None => (body.clone(), String::new(), false),
  };
  // The sign's prefix leads the digits; its suffix (AccountingForm's
  // closing bracket) sits right after the significant fractional digits,
  // before any padding.
  let (sign, close) = if neg { &opts.neg_sign } else { &opts.pos_sign };
  let (sign, close) = (sign.clone(), close.as_str());
  // A padded field reserves as many columns for the sign (and for its
  // suffix) as the widest of the negative and positive ones needs.
  let sign_cols = opts
    .neg_sign
    .0
    .chars()
    .count()
    .max(opts.pos_sign.0.chars().count());
  let close_cols = opts
    .neg_sign
    .1
    .chars()
    .count()
    .max(opts.pos_sign.1.chars().count());
  // Past the value's significant fractional digits the right NumberPadding
  // string fills the remaining slots, so an empty one suppresses the trailing
  // zeros that the fixed rendering produced. A sign suffix keeps extra slots
  // for itself (AccountingForm's closing bracket).
  let mut fill = String::new();
  // An integer ignores the fractional spec entirely: no point, no padding.
  if let Some((_, f)) = fixed.filter(|_| !is_integer) {
    let slots = f as usize + close_cols;
    // A scientific mantissa keeps all `f` decimals (`1.000 × 10^-7`).
    let keep = if exp.is_some() {
      frac_digits.chars().count()
    } else {
      frac_digits.trim_end_matches('0').chars().count()
    };
    frac_digits = frac_digits.chars().take(keep).collect();
    if !opts.rpad.is_empty() {
      let mut used = keep + close.chars().count();
      while used < slots {
        fill.push_str(&opts.rpad);
        used += 1;
      }
    }
  }

  // Digit blocks, then the decimal point stand-in.
  let int_body = match opts.block {
    Some(b) => group_digits_from_right(&int_digits, b, &opts.int_sep),
    None => int_digits.clone(),
  };
  if let Some(b) = opts.block
    && !frac_digits.is_empty()
  {
    frac_digits = group_digits_from_left(&frac_digits, b, &opts.frac_sep);
  }

  // In scientific notation the 2D form is assembled straight from the
  // mantissa, which PaddedForm[x, {n, f}] still pads to its n digit
  // columns plus a sign and a point column ("  1.94 × 10^-23").
  if let Some(e) = exp {
    let mut mantissa = format!("{sign}{int_body}");
    if had_point || !frac_digits.is_empty() {
      mantissa.push_str(&opts.point);
      mantissa.push_str(&frac_digits);
    }
    if head == "PaddedForm"
      && let Some((n, _)) = fixed
    {
      mantissa =
        pad_left(&mantissa, n.max(0) as usize + sign_cols + 1, &opts.lpad);
    }
    return Some(sci_parts_to_2d_string(&mantissa, Some(e)));
  }

  let point = if had_point || !frac_digits.is_empty() {
    opts.point.clone()
  } else {
    String::new()
  };
  let tail = format!("{point}{frac_digits}{close}{fill}");

  // Field widths. A significant-figure spec pads the whole rendering to
  // n digit columns plus a sign column (and a column for the decimal point);
  // the fixed `{n, f}` spec pads the integer field only, since the fraction
  // already occupies its f columns. Digit-block separators widen the field by
  // the number a full field would carry.
  let (field, padded_part) = match (fixed, spec) {
    (Some((n, f)), _) => {
      // The integer field spans the n - f digit columns the fraction leaves
      // over, plus a sign column; an integer value keeps all n columns.
      let digits = if is_integer {
        n.max(0) as usize
      } else {
        (n - f).max(0) as usize
      };
      (
        digits + sign_cols + digit_block_separators(digits, opts.block),
        int_body.clone(),
      )
    }
    (None, Some(Expr::Integer(n))) => {
      let digits = (*n).max(0) as usize;
      let has_point = had_point && !is_integer;
      (
        digits
          + sign_cols
          + usize::from(has_point)
          + digit_block_separators(digits, opts.block),
        format!("{int_body}{tail}"),
      )
    }
    _ => {
      let text = format!("{int_body}{tail}");
      // A field of its own width still has the column of the sign.
      let field = if head == "PaddedForm" {
        text.chars().count() + sign_cols
      } else {
        0
      };
      return Some(pad_left(&format!("{sign}{text}"), field, &opts.lpad));
    }
  };

  // A value wider than the requested field widens it, but the sign columns
  // stay reserved.
  let field = field.max(padded_part.chars().count() + sign_cols);
  // With SignPadding the sign leads the padding; by default it stays next to
  // the digits, so the padding fills the columns before it.
  let padded = if opts.sign_padding && !sign.is_empty() {
    let inner = pad_left(
      &padded_part,
      field.saturating_sub(sign.chars().count()),
      &opts.lpad,
    );
    format!("{sign}{inner}")
  } else {
    pad_left(&format!("{sign}{padded_part}"), field, &opts.lpad)
  };
  Some(if fixed.is_some() {
    format!("{padded}{tail}")
  } else {
    padded
  })
}

/// Whether the `NumberFormat` option is the identity on the mantissa, i.e.
/// `(#1 &)` or `(# &)`, which leaves a plain number as its default digits.
fn number_format_is_identity(args: &[Expr]) -> bool {
  args.iter().any(|a| {
    matches!(a, Expr::Rule { pattern, replacement }
      if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "NumberFormat")
        && matches!(replacement.as_ref(),
          Expr::Function { body } if matches!(body.as_ref(), Expr::Slot(1))))
  })
}

/// `NumberFormat -> f` on a number that is written without an exponent:
/// `f` receives the formatted mantissa, the base `"10"` and an empty
/// exponent string, and what it returns is the text shown. Anything with an
/// exponent line (or an `ExponentFunction` that picks one) is left alone.
fn number_format_option_to_string(
  head: &str,
  inner: &[Expr],
) -> Option<String> {
  let is_option = |a: &Expr, name: &str| {
    matches!(a, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(s) if s == name))
  };
  let format = inner.iter().find_map(|a| match a {
    Expr::Rule {
      pattern,
      replacement,
    } if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "NumberFormat") =>
    {
      Some(replacement.as_ref())
    }
    _ => None,
  })?;
  if inner.iter().any(|a| is_option(a, "ExponentFunction"))
    && !exponent_function_suppresses(inner)
  {
    return None;
  }
  let plain: Vec<Expr> = inner
    .iter()
    .filter(|a| !is_option(a, "NumberFormat"))
    .cloned()
    .collect();
  let mantissa = number_form_family_to_string(head, &plain)?;
  if mantissa.contains('\n') || mantissa.contains("*^") {
    return None;
  }
  let applied = crate::functions::list_helpers_ast::apply_func_to_args(
    format,
    &[
      Expr::String(mantissa),
      Expr::String("10".to_string()),
      Expr::String(String::new()),
    ],
  )
  .ok()?;
  let evaluated = crate::evaluator::evaluate_expr_to_expr(&applied).ok()?;
  match to_string_ast(std::slice::from_ref(&evaluated)) {
    Ok(Expr::String(ref rendered)) => Some(rendered.clone()),
    _ => None,
  }
}

/// Render `NumberForm[…]`, `PaddedForm[…]` or `AccountingForm[…]` (options
/// included) to its plain-text form. Lists thread element-wise, non-numeric
/// arguments render as the expression itself (wolframscript shows
/// `NumberForm[Pi, 5]` as "Pi"), and the `ExponentFunction`/`NumberFormat`
/// options are left to their dedicated renderers.
pub(crate) fn number_form_family_to_string(
  head: &str,
  inner: &[Expr],
) -> Option<String> {
  if let Some(valid) = with_valid_digit_spec(head, inner) {
    return number_form_family_to_string(head, &valid);
  }
  // As text a styled number is just the number: `NumberForm[Style[2.5,
  // Bold], {4, 2}]` is "2.50".
  if let Some(Expr::FunctionCall { name, args }) = inner.first()
    && name == "Style"
    && !args.is_empty()
  {
    let mut unstyled = inner.to_vec();
    unstyled[0] = args[0].clone();
    return number_form_family_to_string(head, &unstyled);
  }
  // A wrapper around another wrapper (`AccountingForm[NumberForm[x, {12, 2}],
  // 12]`) formats the innermost number with the inner wrapper's own spec and
  // options; the outer arguments only fill in what the inner one left out.
  if let Some(Expr::FunctionCall {
    name: inner_head,
    args: inner_args,
  }) = inner.first()
    && matches!(
      inner_head.as_str(),
      "NumberForm"
        | "PaddedForm"
        | "AccountingForm"
        | "ScientificForm"
        | "EngineeringForm"
    )
  {
    let is_rule =
      |a: &Expr| matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. });
    let inner_positional = inner_args.iter().filter(|a| !is_rule(a)).count();
    let mut merged: Vec<Expr> = inner_args.to_vec();
    if inner_positional < 2 {
      merged.extend(
        inner[1..]
          .iter()
          .filter(|a| !is_rule(a))
          .take(2 - inner_positional)
          .cloned(),
      );
    }
    merged.extend(inner[1..].iter().filter(|a| is_rule(a)).cloned());
    // An inner `ScientificForm`/`EngineeringForm` keeps its notation (and
    // any `ExponentFunction`) while the outer wrapper supplies the digit
    // count it left out: `NumberForm[ScientificForm[0.000123456], 3]` is
    // "1.23 × 10^-4".
    if matches!(inner_head.as_str(), "ScientificForm" | "EngineeringForm") {
      let merged_call = Expr::FunctionCall {
        name: inner_head.clone(),
        args: merged.into(),
      };
      return match to_string_ast(&[merged_call]) {
        Ok(Expr::String(ref s)) if !s.starts_with(inner_head.as_str()) => {
          Some(s.clone())
        }
        _ => None,
      };
    }
    // The inner wrapper alone decides how the number is laid out, its sign
    // included: `AccountingForm[NumberForm[-1234.5, {12, 2}], 12]` is
    // "-1234.50", not "(1234.50)".
    return number_form_family_to_string(inner_head, &merged);
  }
  let positional: Vec<&Expr> = inner
    .iter()
    .filter(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .collect();
  if positional.is_empty() || positional.len() > 2 {
    return None;
  }
  // The padding is a string or two of them. Anything else leaves the number
  // without its form.
  if let Some(padding) = inner.iter().find(|a| {
    crate::functions::expr_form::rule_parts(a).is_some_and(
      |(option, value, _)| {
        matches!(option, Expr::Identifier(s) if s == "NumberPadding")
          && !matches!(value, Expr::String(_))
          && !matches!(value, Expr::List(pair) if pair.len() == 2
          && pair.iter().all(|p| matches!(p, Expr::String(_))))
      },
    )
  }) {
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "{head}::npad: The value for option {{}} should be a string or a \
         pair of strings."
      ),
      &[padding],
    ));
    let head = if head == "PaddedForm" {
      "NumberForm"
    } else {
      head
    };
    return number_form_family_to_string(
      head,
      std::slice::from_ref(positional[0]),
    );
  }
  // `NumberForm[BaseForm[x, b], n, NumberFormat -> (#1 &), …]` writes the
  // bare base-b digits: the identity format drops the subscripted base, the
  // field is `NumberPadding`-padded to n + 1 columns and `DigitBlock` groups
  // the digits from the right.
  if head == "NumberForm"
    && let Some(&value) = positional.first()
    && matches!(value, Expr::FunctionCall { name, .. } if name == "BaseForm")
    && let Some(spec) = positional.get(1).copied()
    && number_format_is_identity(inner)
  {
    let opts = number_form_options(head, inner);
    let (digits, _) = padded_base_form_digits(value, spec, &opts.lpad)?;
    return Some(match opts.block {
      Some(b) => group_digits_from_right(&digits, b, &opts.int_sep),
      None => digits,
    });
  }
  // A `NumberFormat`, or an `ExponentFunction` that actually chooses an
  // exponent, is rendered by the dedicated custom-format path. One that
  // only suppresses the exponent is handled here, since everything else
  // about the number is formatted as usual.
  let has_custom_format = inner.iter().any(|a| {
    matches!(a, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(s)
        if s == "NumberFormat"))
  }) || (inner.iter().any(|a| {
    matches!(a, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(s)
        if s == "ExponentFunction"))
  }) && !exponent_function_suppresses(inner));
  if has_custom_format {
    if inner.iter().any(|a| {
      matches!(a, Expr::Rule { pattern, .. } | Expr::RuleDelayed { pattern, .. }
        if matches!(pattern.as_ref(), Expr::Identifier(s) if s == "NumberFormat"))
    }) {
      return number_format_option_to_string(head, inner);
    }
    return number_form_exponent_function_family(head, inner);
  }
  let value = positional[0];
  let spec = positional.get(1).copied();
  let opts = number_form_options(head, inner);

  // `Infinity` keeps every digit there is.
  let all_digits = Expr::Integer(match value {
    Expr::Real(_) => 16,
    _ => 1000,
  });
  let spec = match spec {
    Some(Expr::Identifier(s))
      if s == "Infinity"
        && matches!(
          value,
          Expr::Integer(_)
            | Expr::BigInteger(_)
            | Expr::Real(_)
            | Expr::BigFloat(..)
        ) =>
    {
      Some(&all_digits)
    }
    spec => spec,
  };

  // A list renders element-wise; `list_form_2d_string` lifts a 2D exponent
  // line above the whole list rather than breaking it mid-element.
  if let Expr::List(_) = value {
    let options: Vec<Expr> = inner
      .iter()
      .filter(|a| matches!(a, Expr::Rule { .. }))
      .cloned()
      .collect();
    return render_form_threaded(value, |e| {
      let mut one = vec![e.clone()];
      if let Some(spec) = spec {
        one.push(spec.clone());
      }
      one.extend(options.iter().cloned());
      number_form_family_to_string(head, &one)
    });
  }

  // A `BaseForm` value keeps its own (subscripted) rendering, padded by the
  // dedicated PaddedForm path.
  if matches!(value, Expr::FunctionCall { name, .. } if name == "BaseForm") {
    // With unlimited precision (`NumberForm[BaseForm[x, b], Infinity]`) every
    // base-b digit is shown, which is exactly the plain `BaseForm` rendering.
    if head == "NumberForm"
      && let Ok(Expr::String(ref rendered)) =
        to_string_ast(std::slice::from_ref(value))
    {
      return Some(rendered.clone());
    }
    return None;
  }

  // Requesting fewer significant figures than the number has integer digits
  // pads them with zeros, which wolframscript reports.
  if let Some(Expr::List(parts)) = spec
    && head != "AccountingForm"
    && let [Expr::Integer(n), Expr::Integer(_)] = parts.as_slice()
    && number_form_reqsigz(value, *n as i64)
  {
    crate::emit_message(&format!(
      "{head}::reqsigz: Requested number precision is lower than number of \
       digits shown; padding with zeros.",
    ));
  }
  if let Some(Expr::List(parts)) = spec
    && head == "AccountingForm"
    && let [Expr::Integer(n), ..] = parts.as_slice()
    && integer_digit_count(value).is_some_and(|d| (*n as i64) < d)
  {
    crate::emit_message(&format!(
      "{head}::reqsigz: Requested number precision is lower than number of \
       digits shown; padding with zeros.",
    ));
  }
  // Without a precision AccountingForm shows every integer digit of a
  // machine real, which is more than machine precision from 2^53 up.
  if spec.is_none()
    && head == "AccountingForm"
    && matches!(value, Expr::Real(f) if f.abs() >= 2f64.powi(53))
  {
    crate::emit_message(&format!(
      "{head}::reqsigz: Requested number precision is lower than number of \
       digits shown; padding with zeros.",
    ));
  }
  if let Some(Expr::Integer(n)) = spec {
    let reqsigz = if head == "AccountingForm" {
      integer_digit_count(value).is_some_and(|d| (*n as i64) < d)
    } else {
      number_form_reqsigz(value, *n as i64)
    };
    if reqsigz {
      crate::emit_message(&format!(
        "{head}::reqsigz: Requested number precision is lower than number of \
         digits shown; padding with zeros.",
      ));
    }
  }

  if let Some(rendered) = number_form_family_scalar(head, value, spec, &opts) {
    return Some(rendered);
  }

  // A complex number is formatted part by part, with the sign of the
  // imaginary part written as the operator joining them:
  // `PaddedForm[0.35355 + 0.35355 I, {4, 3}]` is " 0.354 +  0.354 I".
  if let Some((re, im)) =
    crate::functions::math_ast::try_extract_complex_float(value)
    && im != 0.0
    && !matches!(value, Expr::Integer(_) | Expr::Real(_))
  {
    let part = |v: f64| {
      number_form_family_scalar(head, &Expr::Real(v), spec, &opts)
        .unwrap_or_else(|| crate::syntax::format_real(v))
    };
    return Some(format!(
      "{} {} {} I",
      part(re),
      if im < 0.0 { "-" } else { "+" },
      part(im.abs())
    ));
  }
  // Anything that is not a machine number renders as itself: wolframscript
  // shows `NumberForm[Pi, 5]` as "Pi" and `NumberForm[3/4]` as the 2D
  // fraction, dropping the wrapper.
  if matches!(
    value,
    Expr::Integer(_)
      | Expr::Real(_)
      | Expr::BigInteger(_)
      | Expr::BigFloat(_, _)
  ) {
    return None;
  }
  // A symbolic expression is formatted number by number: the wrapper applies
  // to the approximate reals *inside* `expr`, so
  // `NumberForm[0.370991 x - 0.927478 y, {4, 3}]` reads `0.371 x - 0.927 y`.
  let formatted = number_form_family_inner(head, spec, &opts, value);
  match to_string_ast(std::slice::from_ref(&formatted)) {
    Ok(Expr::String(ref rendered)) => Some(rendered.clone()),
    _ => None,
  }
}

/// Rewrite every machine real inside `expr` as the text the
/// `NumberForm`/`PaddedForm`/`AccountingForm` wrapper gives it, leaving the
/// surrounding structure alone so it still prints as an expression. A
/// negative coefficient becomes an explicit `-1` factor of its product,
/// which is what the sum printer looks for to write `a - b` rather than
/// `a + -b`.
fn number_form_family_inner(
  head: &str,
  spec: Option<&Expr>,
  opts: &NumberFormOptions,
  expr: &Expr,
) -> Expr {
  // The formatted text of a real, as a verbatim token.
  let formatted = |v: f64| -> Option<Expr> {
    number_form_family_scalar(head, &Expr::Real(v), spec, opts).map(Expr::Raw)
  };
  // Split a product's factors, pulling a negative leading real out as `-1`.
  let product_factors = |factors: &[Expr]| -> Option<Vec<Expr>> {
    let Expr::Real(f) = factors.first()? else {
      return None;
    };
    if *f >= 0.0 {
      return None;
    }
    let mut out = vec![Expr::Integer(-1), formatted(-f)?];
    out.extend(
      factors[1..]
        .iter()
        .map(|a| number_form_family_inner(head, spec, opts, a)),
    );
    Some(out)
  };
  let recurse = |a: &Expr| number_form_family_inner(head, spec, opts, a);
  match expr {
    Expr::Real(f) => formatted(*f).unwrap_or_else(|| expr.clone()),
    Expr::FunctionCall { name, args } if name == "Times" => {
      let args = product_factors(args)
        .unwrap_or_else(|| args.iter().map(recurse).collect());
      Expr::FunctionCall {
        name: name.clone(),
        args: args.into(),
      }
    }
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      left,
      right,
    } => match product_factors(&[(**left).clone(), (**right).clone()]) {
      Some(args) => times(args),
      None => times2(recurse(left), recurse(right)),
    },
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(recurse).collect::<Vec<_>>().into(),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(recurse).collect::<Vec<_>>().into())
    }
    Expr::BinaryOp { op, left, right } => {
      binop(*op, recurse(left), recurse(right))
    }
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(recurse(operand)),
    },
    _ => expr.clone(),
  }
}

/// The arguments of a number form with a usable digit specification: one
/// that is none is dropped, reported as `iprf` unless it is an integer or
/// `{}`. `None` when the arguments can stay as they are.
pub(crate) fn with_valid_digit_spec(
  head: &str,
  inner: &[Expr],
) -> Option<Vec<Expr>> {
  let at = 1
    + inner.iter().skip(1).position(|a| {
      !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. })
    })?;
  let positive = |e: &Expr| matches!(e, Expr::Integer(n) if *n > 0);
  let natural = |e: &Expr| matches!(e, Expr::Integer(n) if *n >= 0);
  let (usable, reported) = match &inner[at] {
    Expr::Integer(n) if *n > 0 => return None,
    Expr::Integer(_) => (None, false),
    Expr::Identifier(s)
      if s == "Automatic" || s == "Infinity" && head != "PaddedForm" =>
    {
      return None;
    }
    Expr::List(items) => match &items[..] {
      [] => (None, false),
      [n] => (positive(n).then(|| n.clone()), true),
      items if items.iter().any(|i| matches!(i, Expr::List(_))) => (None, true),
      [n, f] if positive(n) && natural(f) => return None,
      [Expr::Identifier(n), f]
        if n == "Infinity" && natural(f) && head != "PaddedForm" =>
      {
        return None;
      }
      [n, f, ..] if positive(n) && natural(f) => {
        (Some(Expr::List(vec![n.clone(), f.clone()].into())), false)
      }
      [_, f @ Expr::Integer(places), ..] if *places >= 0 => {
        // As many digits as the number takes.
        let digits = match inner.first() {
          Some(Expr::Real(x)) if x.is_finite() && *x != 0.0 => {
            (x.abs().log10().floor() as i128 + 1).max(1) + places
          }
          _ => 6,
        };
        (
          Some(Expr::List(vec![Expr::Integer(digits), f.clone()].into())),
          true,
        )
      }
      [n, _] if positive(n) => (Some(n.clone()), true),
      _ => (None, true),
    },
    _ => (None, true),
  };
  if reported {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::iprf: Formatting specification "),
      &inner[at],
      " should be a positive integer or a pair of positive integers.",
    ));
  }
  let mut valid = inner.to_vec();
  match usable {
    Some(spec) => valid[at] = spec,
    None => {
      valid.remove(at);
    }
  }
  // (The number itself keeps six digits.)
  if reported && let Some(Expr::Real(x)) = valid.first() {
    valid[0] = Expr::Real(round_shortest_digits(*x, 6));
  }
  Some(valid)
}

/// Render `ScientificForm[…]` / `EngineeringForm[…]`, honoring the shared
/// `NumberForm` options that apply to a mantissa (`NumberPoint`, `DigitBlock`
/// and `NumberSeparator`). Both heads take an optional precision argument and
/// thread over lists.
fn exponent_form_to_string(head: &str, inner: &[Expr]) -> Option<String> {
  if let Some(valid) = with_valid_digit_spec(head, inner) {
    return exponent_form_to_string(head, &valid);
  }
  let positional: Vec<&Expr> = inner
    .iter()
    .filter(|a| !matches!(a, Expr::Rule { .. } | Expr::RuleDelayed { .. }))
    .collect();
  if positional.is_empty() || positional.len() > 2 {
    return None;
  }
  // The exponent-function renderer has its own path.
  if inner.iter().any(|a| {
    matches!(a, Expr::Rule { pattern, .. }
      if matches!(pattern.as_ref(), Expr::Identifier(s)
        if s == "ExponentFunction" || s == "NumberFormat"))
  }) {
    return None;
  }
  let spec = positional.get(1).copied();
  let all_digits = Expr::Integer(16);
  let spec = match spec {
    Some(Expr::Identifier(s)) if s == "Infinity" => Some(&all_digits),
    spec => spec,
  };
  if !matches!(spec, None | Some(Expr::Integer(_) | Expr::List(_))) {
    return None;
  }
  // An engineering mantissa has one to three integer digits (123.456 ×
  // 10^6); asking for fewer pads them with zeros, which wolframscript
  // reports.
  if head == "EngineeringForm"
    && let Some(n) = match spec {
      Some(Expr::Integer(n)) => Some(*n as i64),
      Some(Expr::List(parts)) => match &parts[..] {
        [Expr::Integer(n), Expr::Integer(_)] => Some(*n as i64),
        _ => None,
      },
      _ => None,
    }
    && let Expr::Real(f) = positional[0]
    && *f != 0.0
    && f.is_finite()
    && n < f.abs().log10().floor().rem_euclid(3.0) as i64 + 1
  {
    crate::emit_message(
      "EngineeringForm::reqsigz: Requested number precision is lower than \
       number of digits shown; padding with zeros.",
    );
  }
  let opts = number_form_options(head, inner);
  render_form_threaded(positional[0], |x| {
    let (mantissa, exp) = exponent_form_parts(head, x, spec)?;
    let mantissa = apply_mantissa_options(&mantissa, &opts);
    Some(sci_parts_to_2d_string(&mantissa, exp))
  })
}

/// Apply the digit-block and decimal-point options to an already rendered
/// mantissa string.
pub(crate) fn apply_mantissa_options(
  mantissa: &str,
  opts: &NumberFormOptions,
) -> String {
  // The `NumberSigns` prefix leads the mantissa and its suffix follows it.
  let ((sign, close), body) = match mantissa.strip_prefix('-') {
    Some(rest) => (&opts.neg_sign, rest),
    None => (&opts.pos_sign, mantissa),
  };
  let (int_part, frac_part) = match body.split_once('.') {
    Some((ip, fp)) => (ip.to_string(), Some(fp.to_string())),
    None => (body.to_string(), None),
  };
  let int_part = match opts.block {
    Some(b) => group_digits_from_right(&int_part, b, &opts.int_sep),
    None => int_part,
  };
  match frac_part {
    None => format!("{sign}{int_part}{close}"),
    Some(fp) => {
      let fp = match opts.block {
        Some(b) if !fp.is_empty() => {
          group_digits_from_left(&fp, b, &opts.frac_sep)
        }
        _ => fp,
      };
      format!("{sign}{int_part}{}{fp}{close}", opts.point)
    }
  }
}

/// Render PaddedForm[value, spec] as wolframscript's padded string.
/// Integer spec n: right-aligned to width n + 1. List spec {n, f}:
/// rounded to f decimals (with trailing zeros) and right-aligned to
/// width n + 2. None for non-numeric values or malformed specs.
/// The `(left, right)` strings of a `NumberPadding` rule in a display-form
/// argument list: `{p1, p2}` gives each side, and a single string pads both.
/// A missing side is `None`.
fn number_padding_rule(args: &[Expr]) -> (Option<String>, Option<String>) {
  for a in args {
    if let Expr::Rule {
      pattern,
      replacement,
    } = a
      && matches!(pattern.as_ref(), Expr::Identifier(s) if s == "NumberPadding")
    {
      return match replacement.as_ref() {
        Expr::String(p) => (Some(p.clone()), Some(p.clone())),
        Expr::List(pad) => {
          let side = |i: usize| match pad.get(i) {
            Some(Expr::String(p)) => Some(p.clone()),
            _ => None,
          };
          (side(0), side(1))
        }
        _ => (None, None),
      };
    }
  }
  (None, None)
}

/// The left NumberPadding string of a display-form argument list, or " "
/// when absent.
fn number_padding_left(args: &[Expr]) -> String {
  number_padding_rule(args)
    .0
    .unwrap_or_else(|| " ".to_string())
}

/// The right NumberPadding string of a display-form argument list, or "0"
/// when absent. This pads the fractional part past the value's significant
/// digits, so an explicit "" suppresses trailing zeros (e.g.
/// `PaddedForm[1.5, {4, 2}, NumberPadding -> {"0", ""}]` -> "001.5" rather
/// than "001.50").
fn number_padding_right(args: &[Expr]) -> String {
  number_padding_rule(args)
    .1
    .unwrap_or_else(|| "0".to_string())
}

/// Left-pad `body` to `width` columns with the padding string `lpad`
/// (one copy per missing column, so an empty `lpad` disables padding).
fn pad_left(body: &str, width: usize, lpad: &str) -> String {
  let count = width.saturating_sub(body.chars().count());
  format!("{}{}", lpad.repeat(count), body)
}

/// Right-align an integer's digit string into a padded field. A column is always
/// reserved for the sign (filled by the pad character, matching the verified
/// NumberForm NumberPadding behavior), and the digit field widens past `n`
/// when the number has more digits, so e.g. `123` with n=2 renders as ` 123`
/// (width 4).
fn pad_integer_body(body: &str, n: usize, lpad: &str) -> String {
  let num_digits = body.trim_start_matches('-').chars().count();
  pad_left(body, n.max(num_digits) + 1, lpad)
}

/// Padded digits of `PaddedForm[BaseForm[x, b], n]`: the base-b digit string
/// of the integer `x`, left-padded to n + 1 columns with `lpad` exactly like
/// the decimal integer field. Returns `(padded_digits, base)`; None when the
/// value is not an integer BaseForm or the spec is malformed. A `{n, f}` spec
/// pads to its integer part (integers ignore the fractional spec).
fn padded_base_form_digits(
  value: &Expr,
  spec: &Expr,
  lpad: &str,
) -> Option<(String, i128)> {
  let Expr::FunctionCall { name, args } = value else {
    return None;
  };
  if name != "BaseForm" || args.len() != 2 {
    return None;
  }
  let (Expr::Integer(x), Expr::Integer(b)) = (&args[0], &args[1]) else {
    return None;
  };
  if !(2..=36).contains(b) {
    return None;
  }
  let n = match spec {
    Expr::Integer(n) if *n >= 0 => *n,
    Expr::Identifier(s) if s == "Infinity" => 0,
    Expr::List(parts) if parts.len() == 2 => match &parts[0] {
      Expr::Integer(n) if *n >= 0 => *n,
      _ => return None,
    },
    _ => return None,
  };
  let digits = integer_to_base_string(*x, *b);
  Some((pad_integer_body(&digits, n as usize, lpad), *b))
}

/// Padded digits of a full `PaddedForm[BaseForm[x, b], spec, opts…]` argument
/// list, honoring a `NumberPadding` option. Returns `(padded_digits, base)`;
/// None when the arguments are not the BaseForm-in-PaddedForm shape.
pub fn padded_form_base_parts(args: &[Expr]) -> Option<(String, i128)> {
  let positional: Vec<&Expr> = args
    .iter()
    .filter(|a| !matches!(a, Expr::Rule { .. }))
    .collect();
  if positional.len() != 2 {
    return None;
  }
  let lpad = number_padding_left(args);
  padded_base_form_digits(positional[0], positional[1], &lpad)
}

fn padded_form_to_string(
  value: &Expr,
  spec: &Expr,
  lpad: &str,
  rpad: &str,
) -> Option<String> {
  // A list pads each element with the same spec and renders as `{e1, e2, ...}`.
  if let Expr::List(items) = value {
    let parts: Option<Vec<String>> = items
      .iter()
      .map(|e| padded_form_to_string(e, spec, lpad, rpad))
      .collect();
    return Some(format!("{{{}}}", parts?.join(", ")));
  }
  match spec {
    Expr::Integer(n) if *n >= 0 => match value {
      Expr::Integer(i) => {
        Some(pad_integer_body(&i.to_string(), *n as usize, lpad))
      }
      Expr::BigInteger(i) => {
        Some(pad_integer_body(&i.to_string(), *n as usize, lpad))
      }
      _ => {
        // Reals/rationals: render via output form, padded to width n+1.
        crate::functions::math_ast::expr_to_num(value)?;
        let body = expr_to_output(value);
        Some(pad_left(&body, (*n as usize) + 1, lpad))
      }
    },
    Expr::List(parts) if parts.len() == 2 => {
      if let (Expr::Integer(n), Expr::Integer(f)) = (&parts[0], &parts[1])
        && *n >= 0
        && *f >= 0
      {
        match value {
          // An integer ignores the fractional spec: it is shown as an integer
          // padded to width n+1, never with a spurious decimal part.
          Expr::Integer(i) => {
            Some(pad_integer_body(&i.to_string(), *n as usize, lpad))
          }
          Expr::BigInteger(i) => {
            Some(pad_integer_body(&i.to_string(), *n as usize, lpad))
          }
          _ => {
            let v = crate::functions::math_ast::expr_to_num(value)?;
            let f_usize = *f as usize;
            let n_usize = *n as usize;
            let rounded = format!("{v:.f_usize$}");
            if let Some(dot) = rounded.find('.') {
              let int_str = &rounded[..dot];
              let frac_str = &rounded[dot + 1..];
              // Significant fractional digits = the fractional string minus
              // trailing zeros (which are padding). The remaining slots are
              // filled with the right NumberPadding string (default "0"), so
              // an empty `rpad` suppresses trailing zeros entirely. When
              // `rpad` is "0" this reproduces the plain fixed-precision form.
              let keep = frac_str.trim_end_matches('0').chars().count();
              let mut frac_out = frac_str[..keep].to_string();
              for _ in keep..f_usize {
                frac_out.push_str(rpad);
              }
              // The integer field spans n - f digit columns (at least the one
              // a leading `0` or digit needs) plus one sign column,
              // left-padded with `lpad`; the fractional part follows the
              // decimal point and shrinks as trailing digits are dropped.
              let int_field = n_usize.saturating_sub(f_usize).max(1) + 1;
              let padded_int = pad_left(int_str, int_field, lpad);
              Some(format!("{padded_int}.{frac_out}"))
            } else {
              Some(pad_left(&rounded, n_usize + 2, lpad))
            }
          }
        }
      } else {
        None
      }
    }
    _ => None,
  }
}

/// StringExtract[s, n], StringExtract[s, {n1, ...}],
/// StringExtract[s, "delim" -> n, ...] — extract whitespace-separated
/// fields, or fields split by the given delimiters with chained rules
/// drilling into nested fields. Out-of-range positions give
/// Missing[PartAbsent, n]; invalid specifications emit ::patt.
enum Pos {
  One(i64),
  Many(Vec<i64>),
  /// A span `i ;; j` of block positions (end `None` means `All`/open).
  Range(i64, Option<i64>),
}

pub fn string_extract_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let unevaluated = || unevaluated("StringExtract", args);
  // A list of strings maps the extraction over its elements, once a trial
  // on the empty string has shown the specification to be valid.
  if let Expr::List(items) = &args[0]
    && items.iter().all(|item| matches!(item, Expr::String(_)))
  {
    let mut trial = args.to_vec();
    trial[0] = str_expr("");
    if matches!(string_extract_ast(&trial)?, Expr::FunctionCall { ref name, .. }
      if name == "StringExtract")
    {
      return Ok(unevaluated());
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
      let mut sub_args = args.to_vec();
      sub_args[0] = item.clone();
      out.push(string_extract_ast(&sub_args)?);
    }
    return Ok(Expr::List(out.into()));
  }
  let s = if let Expr::String(s) = &args[0] {
    s.clone()
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "StringExtract::strse: A string or list of strings is expected at position 1 in ",
      &unevaluated(),
      ".",
    ));
    return Ok(unevaluated());
  };
  // StringExtract[s, patt -> All] with a pattern separator is
  // StringSplit[s, patt].
  if let [
    _,
    Expr::Rule {
      pattern,
      replacement,
    },
  ] = args
    && !matches!(pattern.as_ref(), Expr::String(_))
    && matches!(replacement.as_ref(), Expr::Identifier(a) if a == "All")
  {
    return crate::evaluator::evaluate_function_call_ast(
      "StringSplit",
      &[args[0].clone(), (**pattern).clone()],
    );
  }
  // Parse the spec list: each step is (delimiter, positions)
  let parse_pos = |e: &Expr| -> Option<Pos> {
    match e {
      // All blocks.
      Expr::Identifier(a) if a == "All" => Some(Pos::Range(1, None)),
      Expr::Integer(n) => Some(Pos::One(*n as i64)),
      Expr::List(items) => {
        let mut v = Vec::with_capacity(items.len());
        for i in items {
          match i {
            Expr::Integer(n) => v.push(*n as i64),
            _ => return None,
          }
        }
        Some(Pos::Many(v))
      }
      // A span `i ;; j` selects a contiguous range of blocks. Only the
      // two-argument form is supported; a stepped span `i ;; j ;; k` is
      // rejected (matching Wolfram's ::patt behavior).
      Expr::FunctionCall { name, args }
        if name == "Span" && args.len() == 2 =>
      {
        let start = match &args[0] {
          Expr::Integer(n) => *n as i64,
          Expr::Identifier(a) if a == "All" => 1,
          _ => return None,
        };
        let end = match &args[1] {
          Expr::Integer(n) => Some(*n as i64),
          Expr::Identifier(a) if a == "All" => None,
          _ => return None,
        };
        Some(Pos::Range(start, end))
      }
      _ => None,
    }
  };
  let mut steps: Vec<(Option<String>, Pos)> = Vec::new();
  for spec in &args[1..] {
    match spec {
      Expr::Rule {
        pattern,
        replacement,
      } => {
        let delim = if let Expr::String(d) = pattern.as_ref() {
          d.clone()
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "StringExtract::patt: ",
            spec,
            " is not a valid extraction specification.",
          ));
          return Ok(unevaluated());
        };
        if let Some(p) = parse_pos(replacement) {
          steps.push((Some(delim), p));
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "StringExtract::patt: ",
            spec,
            " is not a valid extraction specification.",
          ));
          return Ok(unevaluated());
        }
      }
      other => {
        if let Some(p) = parse_pos(other) {
          steps.push((None, p));
        } else {
          crate::emit_message(&crate::syntax::format_message_with_expr(
            "StringExtract::patt: ",
            other,
            " is not a valid extraction specification.",
          ));
          return Ok(unevaluated());
        }
      }
    }
  }

  // Several bare positions: whitespace separates the lowest level, newlines
  // the next, and one more newline each level up.
  if steps.len() > 1 && steps.iter().all(|(d, _)| d.is_none()) {
    let m = steps.len();
    for (i, step) in steps.iter_mut().enumerate() {
      let level = m - 1 - i;
      if level > 0 {
        step.0 = Some("\n".repeat(level));
      }
    }
  }
  // Split into fields (default: whitespace runs; explicit delimiter:
  // literal split with empty fields dropped, like StringSplit)
  let split = |text: &str, delim: &Option<String>| -> Vec<String> {
    match delim {
      None => text.split_whitespace().map(str::to_string).collect(),
      Some(d) => text
        .split(d.as_str())
        .filter(|f| !f.is_empty())
        .map(str::to_string)
        .collect(),
    }
  };
  let pick = |fields: &[String], n: i64| -> Result<String, Expr> {
    // Position 0 is the head of the list of blocks.
    if n == 0 {
      return Err(id_expr("List"));
    }
    let len = fields.len() as i64;
    let idx = if n > 0 { n - 1 } else { len + n };
    if idx >= 0 && idx < len {
      Ok(fields[idx as usize].clone())
    } else {
      Err(call(
        "Missing",
        vec![str_expr("PartAbsent"), Expr::Integer(n as i128)],
      ))
    }
  };

  // Apply the steps recursively; a list of positions yields a list at
  // that level, and later steps map over it.
  fn apply_steps(
    item: &Expr,
    steps: &[(Option<String>, Pos)],
    split: &dyn Fn(&str, &Option<String>) -> Vec<String>,
    pick: &dyn Fn(&[String], i64) -> Result<String, Expr>,
  ) -> Expr {
    let Some((delim, pos)) = steps.first() else {
      return item.clone();
    };
    match item {
      Expr::List(items) => Expr::List(
        items
          .iter()
          .map(|i| apply_steps(i, steps, split, pick))
          .collect::<Vec<_>>()
          .into(),
      ),
      Expr::String(text) => {
        let fields = split(text, delim);
        let one = |n: i64| match pick(&fields, n) {
          Ok(f) => apply_steps(&Expr::String(f), &steps[1..], split, pick),
          Err(m) => m,
        };
        match pos {
          Pos::One(n) => one(*n),
          Pos::Many(ns) => {
            Expr::List(ns.iter().map(|&n| one(n)).collect::<Vec<_>>().into())
          }
          Pos::Range(start, end) => {
            // Resolve each endpoint (negatives count from the end) and
            // clamp both into [1, len]; an empty/reversed range yields {}.
            let len = fields.len() as i64;
            // Nothing is left right behind the last field.
            if end.is_none() && *start == len + 1 {
              return Expr::List(vec![].into());
            }
            let resolve = |n: i64| -> i64 {
              let r = if n > 0 {
                n
              } else if n < 0 {
                len + n + 1
              } else {
                0
              };
              r.max(1).min(len)
            };
            let lo = resolve(*start);
            let hi = match end {
              Some(e) => resolve(*e),
              None => len,
            };
            let mut out = Vec::new();
            if len > 0 && lo <= hi {
              for idx in lo..=hi {
                out.push(one(idx));
              }
            }
            Expr::List(out.into())
          }
        }
      }
      other => other.clone(),
    }
  }
  Ok(apply_steps(&Expr::String(s), &steps, &split, &pick))
}

/// A template with the values given to names in place of their slots.
fn with_named_slots(body: &Expr, named: &[(Expr, Expr)]) -> Expr {
  match body {
    Expr::FunctionCall { name, args }
      if name == "TemplateSlot"
        && let [key] = args.as_slice()
        && let Some((_, value)) = named
          .iter()
          .find(|(k, _)| crate::evaluator::expr_equal(k, key)) =>
    {
      call1("TemplateExpression", value.clone())
    }
    _ => crate::syntax::map_children(body, &|c| with_named_slots(c, named)),
  }
}

/// Expand one node of an expression template into the pieces it contributes.
/// Most nodes give exactly one piece; `TemplateIf` with a false condition
/// gives none and `TemplateSequence` gives one per element, which is what lets
/// them splice into the surrounding list. The inner error is a malformed
/// template part.
type TemplateParts = Result<Vec<Expr>, Expr>;

/// Unwrap the pieces of a nested expansion or hand its malformed part on.
macro_rules! template_pieces {
  ($expansion:expr) => {
    match $expansion? {
      Ok(parts) => parts,
      Err(bad) => return Ok(Err(bad)),
    }
  };
}

fn expand_template_parts(
  expr: &Expr,
  args: &TemplateArguments,
) -> Result<TemplateParts, InterpreterError> {
  let raw = TemplateArguments {
    insertion: None,
    ..*args
  };
  let one = |e: Expr| Ok(Ok(vec![e]));
  let all = |items: &[Expr]| -> Result<TemplateParts, InterpreterError> {
    let mut expanded = Vec::with_capacity(items.len());
    for item in items {
      expanded.extend(template_pieces!(expand_template_parts(item, args)));
    }
    Ok(Ok(expanded))
  };
  match expr {
    Expr::FunctionCall { name, args: parts } => match name.as_str() {
      // TemplateSlot[key, InsertionFunction -> f, DefaultValue -> d]
      "TemplateSlot" => {
        let (positional, opts) = split_template_options(parts);
        let first = Expr::Integer(1);
        let key = match positional {
          [] => &first,
          [key] => key,
          _ => return Ok(Err(expr.clone())),
        };
        if !matches!(
          key,
          Expr::Integer(_) | Expr::String(_) | Expr::Identifier(_)
        ) {
          return Ok(Err(expr.clone()));
        }
        let value = match template_slot_value(key, args)? {
          Some(value) => value,
          None => match template_option(opts, "DefaultValue") {
            Some(default) => default.clone(),
            None => call("Missing", vec![str_expr("SlotAbsent"), key.clone()]),
          },
        };
        one(template_insert(
          value,
          template_option(opts, "InsertionFunction").or(args.insertion),
        )?)
      }
      // The body is filled in with the plain values, then evaluated.
      "TemplateExpression" if parts.len() == 1 => {
        let filled = template_pieces!(expand_template_parts(&parts[0], &raw));
        let Some(body) = filled.into_iter().next() else {
          return Ok(Ok(Vec::new()));
        };
        one(template_insert(
          crate::evaluator::evaluate_expr_to_expr(&body)?,
          args.insertion,
        )?)
      }
      // TemplateIf[cond, t, f, InsertionFunction -> g]: the condition sees
      // the plain values.
      "TemplateIf"
        if matches!(split_template_options(parts).0.len(), 2 | 3) =>
      {
        let (positional, opts) = split_template_options(parts);
        let condition =
          template_pieces!(expand_template_parts(&positional[0], &raw));
        let Some(condition) = condition.into_iter().next() else {
          return Ok(Ok(Vec::new()));
        };
        let holds = matches!(
          crate::evaluator::evaluate_expr_to_expr(&condition)?,
          Expr::Identifier(ref b) if b == "True"
        );
        let clause = match (holds, positional.get(2)) {
          (true, _) => &positional[1],
          (false, Some(otherwise)) => otherwise,
          (false, None) => return Ok(Ok(Vec::new())),
        };
        expand_template_parts(
          clause,
          &TemplateArguments {
            insertion: template_option(opts, "InsertionFunction")
              .or(args.insertion),
            ..*args
          },
        )
      }
      // Each element of the list becomes the slot-1 argument for one copy of
      // the body.
      "TemplateSequence" if parts.len() == 2 => {
        let items = template_pieces!(expand_template_parts(&parts[1], &raw));
        let items = match items.first() {
          Some(items) => crate::evaluator::evaluate_expr_to_expr(items)?,
          None => return Ok(Ok(Vec::new())),
        };
        // (What is no list has no elements.)
        let Expr::List(items) = &items else {
          return Ok(Ok(Vec::new()));
        };
        let mut out = Vec::new();
        for item in items {
          out.extend(template_pieces!(expand_template_parts(
            &parts[0],
            &TemplateArguments {
              positional: std::slice::from_ref(item),
              more: &[],
              insertion: args.insertion,
            },
          )));
        }
        Ok(Ok(out))
      }
      // The slots of the body named by the rules are filled first.
      "TemplateWith" if parts.len() == 2 => {
        let rules = match &parts[0] {
          Expr::List(rules) => rules.to_vec(),
          one => vec![one.clone()],
        };
        let mut named = Vec::new();
        for rule in &rules {
          if let Some((key, value, _)) =
            crate::functions::expr_form::rule_parts(rule)
          {
            let filled = template_pieces!(expand_template_parts(value, &raw));
            if let Some(value) = filled.into_iter().next() {
              named.push((
                key.clone(),
                crate::evaluator::evaluate_expr_to_expr(&value)?,
              ));
            }
          }
        }
        expand_template_parts(&with_named_slots(&parts[1], &named), args)
      }
      "TemplateIf" | "TemplateSequence" | "TemplateExpression"
      | "TemplateWith" => Ok(Err(expr.clone())),
      _ => one(Expr::FunctionCall {
        name: name.clone(),
        args: template_pieces!(all(parts)).into(),
      }),
    },
    Expr::List(items) => one(Expr::List(template_pieces!(all(items)).into())),
    // Operator forms carry slots too, so a condition like
    // `TemplateSlot[1] > 3` is filled before it is tested. An operand is
    // exactly one expression: a vanishing part leaves the original there.
    other => {
      let malformed = std::cell::RefCell::new(None);
      let error = std::cell::RefCell::new(None);
      let mapped =
        crate::syntax::map_children(
          other,
          &|child| match expand_template_parts(child, args) {
            Ok(Ok(parts)) => {
              parts.into_iter().next().unwrap_or_else(|| child.clone())
            }
            Ok(Err(bad)) => {
              malformed.replace(Some(bad));
              child.clone()
            }
            Err(e) => {
              error.replace(Some(e));
              child.clone()
            }
          },
        );
      if let Some(e) = error.into_inner() {
        return Err(e);
      }
      if let Some(bad) = malformed.into_inner() {
        return Ok(Err(bad));
      }
      one(mapped)
    }
  }
}

/// Split trailing `Rule` options off a template element's arguments.
fn split_template_options(parts: &[Expr]) -> (&[Expr], &[Expr]) {
  let options = template_options(parts);
  parts.split_at(parts.len() - options.len())
}

/// `Snippet[text, "words"]`: the words of the text in a row, with those asked
/// for highlighted; nothing without any of them.
fn snippet_of_words(text: &str, words: &str) -> Expr {
  let wanted: Vec<String> =
    words.split_whitespace().map(str::to_lowercase).collect();
  let mut row = Vec::new();
  let mut found = false;
  for word in text.split_whitespace() {
    if !row.is_empty() {
      row.push(str_expr(" "));
    }
    row.push(if wanted.contains(&word.to_lowercase()) {
      found = true;
      call1("Highlighted", str_expr(word))
    } else {
      str_expr(word)
    });
  }
  Expr::List(if found {
    vec![call1("Row", Expr::List(row.into()))].into()
  } else {
    vec![].into()
  })
}

/// `Snippet[text]` / `Snippet[text, spec]` — the opening lines of a text, each
/// cut to 80 characters. The spec selects lines the way `Take` selects
/// elements: a count from the front, a negative count from the end, or a span.
pub fn snippet_ast(args: &[Expr]) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("Snippet", args);
  if args.is_empty() || args.len() > 2 {
    return Ok(original());
  }
  if args.len() == 2
    && (!matches!(args[0], Expr::String(_))
      || matches!(args[1], Expr::Identifier(_)))
  {
    return Ok(original());
  }
  let Expr::String(text) = &args[0] else {
    crate::emit_message(
      "Snippet::invcnt: Content should be string, File, URL, or valid \
       ContentObject.",
    );
    return Ok(fail_expr());
  };
  let lines: Vec<&str> = text.split('\n').collect();
  let count = lines.len() as i128;
  let clamp = |i: i128| -> usize { i.clamp(0, count) as usize };
  // Which lines the spec asks for, as a half-open range.
  let range: (usize, usize) = match args.get(1) {
    None => (0, clamp(1)),
    Some(Expr::Integer(n)) if *n > 0 => (0, clamp(*n)),
    Some(Expr::Integer(n)) if *n < 0 => (clamp(count + n), clamp(count)),
    Some(spec) => {
      let span = match spec {
        Expr::FunctionCall { name, args: parts }
          if name == "Span" && parts.len() == 2 =>
        {
          Some((parts[0].clone(), parts[1].clone()))
        }
        _ => None,
      };
      if let Some((from, to)) = span {
        let start = match &from {
          Expr::Integer(i) if *i > 0 => clamp(i - 1),
          Expr::Integer(i) if *i < 0 => clamp(count + i),
          Expr::Identifier(s) if s == "All" => 0,
          _ => return Ok(original()),
        };
        let end = match &to {
          Expr::Integer(i) if *i > 0 => clamp(*i),
          Expr::Integer(i) if *i < 0 => clamp(count + i + 1),
          Expr::Identifier(s) if s == "All" => clamp(count),
          _ => return Ok(original()),
        };
        (start, end.max(start))
      } else {
        if matches!(spec, Expr::Identifier(s) if s == "All")
          || matches!(spec, Expr::List(items) if !items.is_empty()
            && items.iter().all(|w| matches!(w, Expr::String(_))))
        {
          return Ok(original());
        }
        if let Expr::String(words) = spec {
          return Ok(snippet_of_words(text, words));
        }
        crate::emit_message(&crate::syntax::format_message_with_expr(
          "Snippet::invspec: Specification ",
          spec,
          " should be an integer or Span.",
        ));
        return Ok(fail_expr());
      }
    }
  };
  let snippet: Vec<String> = lines[range.0..range.1]
    .iter()
    .map(|line| line.chars().take(80).collect())
    .collect();
  Ok(Expr::String(snippet.join("\n")))
}

// ---------------------------------------------------------------------------
// CharacterNormalize
// ---------------------------------------------------------------------------

/// The five normalization forms wolframscript accepts, in the order its
/// messages list them.
const NORMALIZATION_FORMS: [&str; 5] =
  ["NFC", "NFD", "NFKC", "NFKCCasefold", "NFKD"];

/// Full case folding of one character (Unicode `CaseFolding.txt`, statuses
/// `C` + `F`). Characters that fold to themselves are absent from the table.
fn full_case_fold(c: char) -> Option<&'static str> {
  let table = crate::functions::unicode_casefold_data::CASE_FOLDING;
  table
    .binary_search_by_key(&(c as u32), |(cp, _)| *cp)
    .ok()
    .map(|i| table[i].1)
}

fn is_default_ignorable(c: char) -> bool {
  let cp = c as u32;
  crate::functions::unicode_casefold_data::DEFAULT_IGNORABLE
    .binary_search_by(|(lo, hi)| {
      if cp < *lo {
        std::cmp::Ordering::Greater
      } else if cp > *hi {
        std::cmp::Ordering::Less
      } else {
        std::cmp::Ordering::Equal
      }
    })
    .is_ok()
}

/// Apply one normalization form to a string. `NFKCCasefold` is the derived
/// `NFKC_Casefold` mapping: drop the default-ignorable characters, then
/// `NFKC`, full case fold, and `NFKC` again.
fn normalize_with(text: &str, form: &str) -> String {
  use unicode_normalization::UnicodeNormalization;
  match form {
    "NFC" => text.nfc().collect(),
    "NFD" => text.nfd().collect(),
    "NFKC" => text.nfkc().collect(),
    "NFKD" => text.nfkd().collect(),
    "NFKCCasefold" => {
      let stripped: String =
        text.chars().filter(|c| !is_default_ignorable(*c)).collect();
      let compat: String = stripped.nfkc().collect();
      let folded: String = compat
        .chars()
        .flat_map(|c| match full_case_fold(c) {
          Some(f) => f.chars().collect::<Vec<_>>(),
          None => vec![c],
        })
        .collect();
      folded.nfkc().collect()
    }
    _ => text.to_string(),
  }
}

/// Levenshtein distance, used to decide whether a mistyped form name is close
/// enough to a real one for wolframscript's "Did you mean …" suggestion.
fn edit_distance(a: &str, b: &str) -> usize {
  let a: Vec<char> = a.chars().collect();
  let b: Vec<char> = b.chars().collect();
  let mut prev: Vec<usize> = (0..=b.len()).collect();
  let mut cur = vec![0usize; b.len() + 1];
  for i in 1..=a.len() {
    cur[0] = i;
    for j in 1..=b.len() {
      let sub = prev[j - 1] + usize::from(a[i - 1] != b[j - 1]);
      cur[j] = sub.min(prev[j] + 1).min(cur[j - 1] + 1);
    }
    std::mem::swap(&mut prev, &mut cur);
  }
  prev[b.len()]
}

/// The form wolframscript suggests for an unrecognized specification: the
/// closest name whose edit distance is within `Ceiling[len / 3]` of the text
/// the user wrote, ties going to the earlier name in the canonical order.
fn suggested_form(text: &str) -> Option<&'static str> {
  let threshold = text.chars().count().div_ceil(3);
  NORMALIZATION_FORMS
    .iter()
    .map(|f| (edit_distance(text, f), *f))
    .filter(|(d, _)| *d <= threshold)
    .min_by_key(|(d, _)| *d)
    .map(|(_, f)| f)
}

/// CharacterNormalize[string | {strings…}, form] — convert characters to the
/// given Unicode normalization form ("NFC", "NFD", "NFKC", "NFKD", or
/// "NFKCCasefold").
pub fn character_normalize_ast(
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let original = || unevaluated("CharacterNormalize", args);

  // The text is validated first: wolframscript reports only `::nlpstr` when
  // both arguments are unusable.
  let texts: Vec<String> = match &args[0] {
    Expr::String(s) => vec![s.clone()],
    // A list of strings normalizes elementwise. The empty list is accepted
    // and returned unchanged, despite what the message below claims.
    Expr::List(items) if items.iter().all(|e| matches!(e, Expr::String(_))) => {
      items
        .iter()
        .map(|e| match e {
          Expr::String(s) => s.clone(),
          _ => unreachable!("checked above"),
        })
        .collect()
    }
    _ => {
      crate::emit_message(
        "CharacterNormalize::nlpstr: String or non-empty list of strings \
         expected at position 1.",
      );
      return Ok(original());
    }
  };

  let form = match &args[1] {
    Expr::String(s) if NORMALIZATION_FORMS.contains(&s.as_str()) => s.clone(),
    other => {
      // Strings show quoted in the message; anything else in OutputForm.
      let shown = match other {
        Expr::String(s) => format!("\"{s}\""),
        _ => expr_to_output(other),
      };
      let text = match other {
        Expr::String(s) => s.clone(),
        _ => expr_to_output(other),
      };
      let listing = |skip: Option<&str>| {
        let names: Vec<String> = NORMALIZATION_FORMS
          .iter()
          .filter(|f| Some(**f) != skip)
          .map(|f| format!("\"{f}\""))
          .collect();
        let (last, rest) = names.split_last().expect("five forms");
        format!("{}, and {}", rest.join(", "), last)
      };
      match suggested_form(&text) {
        Some(best) => crate::emit_message(&format!(
          "CharacterNormalize::elmntavsl: {} is not an available \
           normalization type. Did you mean \"{}\" instead? Possible \
           normalization types also include {}.",
          shown,
          best,
          listing(Some(best))
        )),
        None => crate::emit_message(&format!(
          "CharacterNormalize::elmntavl: {} is not an available \
           normalization type. Possible normalization types include {}.",
          shown,
          listing(None)
        )),
      }
      return Ok(original());
    }
  };

  let mut normalized =
    texts.iter().map(|t| Expr::String(normalize_with(t, &form)));
  if matches!(&args[0], Expr::String(_)) {
    return Ok(normalized.next().expect("one string"));
  }
  Ok(Expr::List(normalized.collect::<Vec<_>>().into()))
}

thread_local! {
  /// Set while `TeXForm` asks the `MakeBoxes` rules for boxes, so that
  /// `MakeBoxes[…, TeXForm]` is not refused there as it is when written.
  pub(crate) static TEX_BOXES: std::cell::Cell<bool> =
    const { std::cell::Cell::new(false) };
}
