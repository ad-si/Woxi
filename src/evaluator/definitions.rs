//! The definitions of a symbol as they were given, for everything that lists
//! or writes them: `DownValues`, `Definition`, `FullDefinition` and `Save`.

use super::assignment::{
  DELAYED_OWN_VALUES, FORMAT_VALUES, N_VALUES, SUB_VALUES,
  conditional_own_values,
};
use super::contexts;
use super::stored_rule::StoredRule;
use super::{Attributes, get_builtin_attributes};
use crate::helpers::{call, call1, id_expr, rule_delayed_expr, rule_expr};
use crate::syntax::Expr;
use std::collections::HashSet;

/// One definition, `lhs := rhs` or (not `delayed`) `lhs = rhs`, each side
/// with the `/;` guards written on it.
#[derive(Clone)]
pub(crate) struct WrittenRule {
  pub lhs: Expr,
  pub rhs: Expr,
  pub delayed: bool,
}

impl WrittenRule {
  /// `HoldPattern[lhs] -> rhs` for a definition made with `=`.
  fn to_given_rule(&self) -> Expr {
    if self.delayed {
      return self.to_rule();
    }
    rule_expr(call1("HoldPattern", self.lhs.clone()), self.rhs.clone())
  }

  /// `HoldPattern[lhs] :> rhs`, as `DownValues` and its relatives list it.
  pub(crate) fn to_rule(&self) -> Expr {
    rule_delayed_expr(call1("HoldPattern", self.lhs.clone()), self.rhs.clone())
  }
}

/// The DownValues of `sym`: those for literal arguments in canonical order,
/// then the others in the order they are tried.
pub(crate) fn down_values(sym: &str) -> Vec<WrittenRule> {
  let mut literal: Vec<WrittenRule> = crate::MEMO_VALUES.with(|m| {
    m.borrow().get(sym).map_or_default(|cache| {
      cache
        .values()
        .map(|(args, value)| WrittenRule {
          lhs: call(sym, args.clone()),
          rhs: value.clone(),
          delayed: false,
        })
        .collect()
    })
  });
  let rules: Vec<StoredRule> =
    crate::FUNC_DEFS.with(|m| m.borrow().get(sym).cloned().unwrap_or_default());
  literal.extend(rules.iter().filter_map(|rule| rule.written().cloned()));
  literal_rules_first(literal)
}

/// Put rules without patterns in the order `Sort` gives their left sides.
fn sort_by_lhs(rules: &mut [WrittenRule]) {
  crate::functions::list_helpers_ast::stable_sort_by(rules, |a, b| {
    crate::functions::list_helpers_ast::compare_exprs(&b.lhs, &a.lhs).cmp(&0)
  });
}

/// `rules` as Wolfram lists them: those without patterns first, sorted, and
/// then the others in the order they are tried in.
fn literal_rules_first(rules: Vec<WrittenRule>) -> Vec<WrittenRule> {
  let (others, mut literal): (Vec<_>, Vec<_>) =
    rules.into_iter().partition(|rule| {
      super::assignment::is_condition_call(&rule.lhs)
        || crate::evaluator::pattern_matching::contains_pattern(&rule.lhs)
    });
  sort_by_lhs(&mut literal);
  literal.extend(others);
  literal
}

pub(crate) fn sub_values(sym: &str) -> Vec<WrittenRule> {
  literal_rules_first(SUB_VALUES.with(|m| {
    m.borrow().get(sym).map_or_default(|rules| {
      rules
        .iter()
        .map(|(_, _, written)| (**written).clone())
        .collect()
    })
  }))
}

pub(crate) fn up_values(sym: &str) -> Vec<WrittenRule> {
  tagged_rules(sym, false)
}

/// The rules made by `sym /: lhs := rhs`: those for `MakeBoxes` (`of_boxes`),
/// which are format values, or the up values.
fn tagged_rules(sym: &str, of_boxes: bool) -> Vec<WrittenRule> {
  literal_rules_first(crate::UPVALUES.with(|m| {
    m.borrow().get(sym).map_or_default(|rules| {
      rules
        .iter()
        .filter(|(outer, ..)| (outer == "MakeBoxes") == of_boxes)
        .map(|(.., lhs, rhs, delayed)| WrittenRule {
          lhs: lhs.clone(),
          rhs: rhs.clone(),
          delayed: *delayed,
        })
        .collect()
    })
  }))
}

pub(crate) fn n_values(sym: &str) -> Vec<WrittenRule> {
  literal_rules_first(N_VALUES.with(|m| {
    m.borrow().get(sym).map_or_default(|rules| {
      rules
        .iter()
        .map(|(lhs, rhs, delayed)| WrittenRule {
          lhs: lhs.clone(),
          rhs: rhs.clone(),
          delayed: *delayed,
        })
        .collect()
    })
  }))
}

/// The rules of `head` that are really values of `sym`: `Default[sym, …]`
/// for `Default`, `sym::name` for `MessageName`.
fn borrowed_values(head: &str, sym: &str) -> Vec<WrittenRule> {
  let mut rules: Vec<WrittenRule> = crate::FUNC_DEFS.with(|m| {
    m.borrow().get(head).map_or_default(|rules| {
      rules
        .iter()
        .filter_map(StoredRule::written)
        .filter(|rule| {
          matches!(&rule.lhs, Expr::FunctionCall { args, .. }
            if matches!(args.first(), Some(Expr::Identifier(s)) if s == sym))
        })
        .cloned()
        .collect()
    })
  });
  sort_by_lhs(&mut rules);
  rules
}

/// The rules `Default[sym, …] = value` made.
pub(crate) fn user_default_values(sym: &str) -> Vec<WrittenRule> {
  borrowed_values("Default", sym)
}

pub(crate) fn messages(sym: &str) -> Vec<WrittenRule> {
  borrowed_values("MessageName", sym)
}

/// The own values of `sym`: the conditional ones in the order they are
/// tried, then the one that always applies.
pub(crate) fn own_values(sym: &str) -> Vec<WrittenRule> {
  let value = match crate::ENV.with(|e| e.borrow().get(sym).cloned()) {
    None => return Vec::new(),
    Some(crate::StoredValue::ExprVal(value)) => value,
    Some(crate::StoredValue::Raw(text)) => {
      crate::syntax::string_to_expr(&text).unwrap_or(Expr::Raw(text))
    }
    Some(crate::StoredValue::Association(items)) => Expr::Association(
      items
        .iter()
        .map(|(key, value)| {
          let key = crate::syntax::string_to_expr(key)
            .unwrap_or_else(|_| Expr::Identifier(key.clone()));
          (key, value.clone())
        })
        .collect(),
    ),
  };
  let delayed = DELAYED_OWN_VALUES.with(|m| {
    m.borrow().get(sym).is_some_and(|given| {
      crate::evaluator::pattern_matching::expr_equal(given, &value)
    })
  });
  let values = match conditional_own_values(&value) {
    Some((conditional, fallback)) => {
      conditional.into_iter().chain(fallback).collect()
    }
    None => vec![value],
  };
  // `x = 2 /; test` is kept as `(2 /; test) /; True`, so that the guard
  // stays part of the value.
  let given = |value: Expr| match &value {
    Expr::FunctionCall { name, args }
      if name == "Condition"
        && args.len() == 2
        && matches!(&args[1], Expr::Identifier(t) if t == "True")
        && matches!(&args[0], Expr::FunctionCall { name, .. }
          if name == "Condition") =>
    {
      args[0].clone()
    }
    _ => value,
  };
  values
    .into_iter()
    .map(|value| if delayed { value } else { given(value) })
    .map(|rhs| WrittenRule {
      lhs: id_expr(sym),
      rhs,
      delayed,
    })
    .collect()
}

/// The attributes `sym` has now: those it was given and the built-in ones
/// that were not taken away.
pub(crate) fn attributes_of(sym: &str) -> Attributes {
  let mut attributes = get_builtin_attributes(sym);
  if let Some(removed) =
    crate::FUNC_ATTRS_REMOVED.with(|m| m.borrow().get(sym).copied())
  {
    attributes.remove(removed.to_u32());
  }
  if let Some(given) = crate::FUNC_ATTRS.with(|m| m.borrow().get(sym).copied())
  {
    attributes.add(given.to_u32());
  }
  attributes
}

/// `expr` in InputForm with every symbol under the name that reads back.
fn text(expr: &Expr) -> String {
  crate::syntax::expr_to_string_visible(expr)
}

/// A `;`-sequence needs parentheses: it binds weaker than the assignment.
fn rhs_text(rhs: &Expr) -> String {
  let text = text(rhs);
  if crate::syntax::assignment_rhs_needs_parens(rhs) {
    format!("({text})")
  } else {
    text
  }
}

/// The paragraphs of a definition listing, and the expressions in them.
#[derive(Default)]
struct Listing {
  paragraphs: Vec<String>,
  exprs: Vec<Expr>,
}

impl Listing {
  fn add(&mut self, prefix: &str, lhs: &str, up: bool, rule: &WrittenRule) {
    let op = match (up, rule.delayed) {
      (false, false) => "=",
      (false, true) => ":=",
      (true, false) => "^=",
      (true, true) => "^:=",
    };
    let rhs = rhs_text(&rule.rhs);
    self.paragraphs.push(format!("{prefix}{lhs} {op} {rhs}"));
    self.exprs.push(rule.lhs.clone());
    self.exprs.push(rule.rhs.clone());
  }

  fn add_rule(&mut self, rule: &WrittenRule) {
    self.add("", &text(&rule.lhs), false, rule);
  }
}

/// Everything defined for `sym`, in the order Wolfram lists it. The messages
/// are only listed by `FullDefinition` and `Save`.
fn listing(sym: &str, with_messages: bool) -> Listing {
  let printed = contexts::display_name(sym);
  let tag = format!("{printed} /: ");
  let mut out = Listing::default();
  let attributes = attributes_of(sym);
  if !attributes.is_empty() {
    out.paragraphs.push(format!(
      "Attributes[{printed}] = {{{}}}",
      attributes.to_vec().join(", ")
    ));
  }
  // What a ReadProtected symbol does is not shown.
  if !attributes.contains(Attributes::ReadProtected) {
    for rule in own_values(sym).iter().chain(&sub_values(sym)) {
      out.add_rule(rule);
    }
    for rule in &up_values(sym) {
      list_tagged(sym, &tag, rule, &mut out);
    }
    for rule in &down_values(sym) {
      out.add_rule(rule);
    }
    for rule in &n_values(sym) {
      let of_symbol = matches!(&rule.lhs, Expr::FunctionCall { args, .. }
        if matches!(args.first(), Some(Expr::Identifier(_))));
      let prefix = if of_symbol { tag.as_str() } else { "" };
      out.add(prefix, &text(&rule.lhs), false, rule);
    }
    list_formats(sym, &tag, &mut out);
  }
  if let Some(value) = builtin_default_value(sym) {
    out
      .paragraphs
      .push(format!("Default[{printed}] := {value}"));
  }
  let mut defaults = Listing::default();
  for rule in &user_default_values(sym) {
    let of_symbol = matches!(&rule.lhs, Expr::FunctionCall { args, .. }
      if args.len() == 1);
    let prefix = if of_symbol { "" } else { tag.as_str() };
    defaults.add(prefix, &text(&rule.lhs), false, rule);
  }
  // `FullDefinition` follows up on the symbols in the options first.
  out.paragraphs.append(&mut defaults.paragraphs);
  list_options(sym, &printed, &mut out);
  out.exprs.append(&mut defaults.exprs);
  if with_messages {
    for rule in &messages(sym) {
      out.add(&tag, &text(&rule.lhs), false, rule);
    }
  }
  out
}

/// Built-in DefaultValues, e.g. `Default[Plus] := 0`.
fn builtin_default_value(sym: &str) -> Option<&'static str> {
  match sym {
    "Plus" => Some("0"),
    "Times" => Some("1"),
    _ => None,
  }
}

/// The options of `sym` and whether they were given with `:=`.
pub(crate) fn options_of(sym: &str) -> Option<(Vec<Expr>, bool)> {
  if let Some(options) =
    crate::FUNC_OPTIONS.with(|m| m.borrow().get(sym).cloned())
  {
    let delayed =
      crate::FUNC_OPTIONS_DELAYED.with(|m| m.borrow().contains(sym));
    return Some((options, delayed));
  }
  // Wolfram shows built-in options with `:=` for a ReadProtected symbol
  // (`D`, `Integrate`) and with `=` otherwise (`Solve`, `Reduce`).
  let options =
    super::dispatch::predicate_functions::builtin_default_options(sym);
  let delayed = get_builtin_attributes(sym).contains(Attributes::ReadProtected);
  (!options.is_empty()).then_some((options, delayed))
}

fn list_options(sym: &str, printed: &str, out: &mut Listing) {
  let Some((options, delayed)) = options_of(sym) else {
    return;
  };
  let rule = WrittenRule {
    lhs: id_expr(sym),
    rhs: Expr::List(options.into()),
    delayed,
  };
  out.add("", &format!("Options[{printed}]"), false, &rule);
}

/// One stored format rule and how Wolfram keeps it: a rule for every form
/// also as one of `MakeBoxes`, one for a box form only as that.
struct FormatRule {
  form: String,
  written: WrittenRule,
}

impl FormatRule {
  fn in_boxes(&self) -> Option<WrittenRule> {
    let (form, pattern) = match self.form.as_str() {
      // A guard on the left side keeps the rule out of the boxes.
      "" if matches!(&self.written.lhs, Expr::FunctionCall { name, .. }
        if name == "Condition") =>
      {
        return None;
      }
      "" => (
        id_expr("FormatType"),
        Expr::Pattern {
          name: "FormatType".to_string(),
          head: None,
          blank_type: 1,
        },
      ),
      "StandardForm" | "TraditionalForm" => {
        (id_expr(&self.form), id_expr(&self.form))
      }
      _ => return None,
    };
    Some(WrittenRule {
      lhs: call("MakeBoxes", vec![self.written.lhs.clone(), pattern]),
      rhs: call("Format", vec![self.written.rhs.clone(), form]),
      delayed: self.written.delayed,
    })
  }

  fn in_text(&self) -> Option<&WrittenRule> {
    (!matches!(self.form.as_str(), "StandardForm" | "TraditionalForm"))
      .then_some(&self.written)
  }

  fn is_literal(&self) -> bool {
    !crate::evaluator::pattern_matching::contains_pattern(&self.written.lhs)
  }
}

fn format_rules(sym: &str) -> Vec<FormatRule> {
  FORMAT_VALUES.with(|m| {
    m.borrow().get(sym).map_or_default(|rules| {
      rules
        .iter()
        .map(|(form, _, _, written)| FormatRule {
          form: form.clone(),
          written: (**written).clone(),
        })
        .collect()
    })
  })
}

/// The FormatValues of `sym` as Wolfram lists them.
pub(crate) fn format_values(sym: &str) -> Vec<WrittenRule> {
  let (literal, others): (Vec<_>, Vec<_>) = format_rules(sym)
    .into_iter()
    .partition(FormatRule::is_literal);
  let mut out = Vec::new();
  for rule in &literal {
    out.extend(rule.in_text().cloned());
    out.extend(rule.in_boxes());
  }
  out.extend(others.iter().filter_map(FormatRule::in_boxes));
  out.extend(tagged_rules(sym, true));
  out.extend(others.iter().filter_map(FormatRule::in_text).cloned());
  out
}

/// A rule of `sym` made by `sym /: lhs := rhs`.
fn list_tagged(sym: &str, tag: &str, rule: &WrittenRule, out: &mut Listing) {
  // `^=` gives the rule to every symbol in the arguments.
  if super::assignment::only_upvalue_tag(&rule.lhs, sym) {
    out.add("", &text(&rule.lhs), true, rule);
  } else {
    out.add(tag, &text(&rule.lhs), false, rule);
  }
}

fn list_formats(sym: &str, tag: &str, out: &mut Listing) {
  let in_text = |rule: &FormatRule, out: &mut Listing| {
    let Some(written) = rule.in_text() else {
      return;
    };
    // The guard of `Format[pattern] /; test` goes outside of `Format`.
    let (mut pattern, mut guards) = (&written.lhs, String::new());
    while let Expr::FunctionCall { name, args } = pattern
      && name == "Condition"
      && args.len() == 2
    {
      guards = format!(" /; {}{guards}", text(&args[1]));
      pattern = &args[0];
    }
    let pattern = text(pattern);
    // `Format[pattern]` is `Format[pattern, OutputForm]`.
    if matches!(rule.form.as_str(), "" | "OutputForm") {
      let guarded = !guards.is_empty();
      out.add("", &format!("Format[{pattern}]{guards}"), guarded, written);
    } else {
      let lhs = format!("Format[{pattern}, {}]{guards}", rule.form);
      out.add(tag, &lhs, false, written);
    }
  };
  let in_boxes = |rule: &FormatRule, out: &mut Listing| {
    if let Some(boxes) = rule.in_boxes() {
      let every_form = rule.form.is_empty();
      let prefix = if every_form { "" } else { tag };
      out.add(prefix, &text(&boxes.lhs), every_form, &boxes);
    }
  };
  let (literal, others): (Vec<_>, Vec<_>) = format_rules(sym)
    .into_iter()
    .partition(FormatRule::is_literal);
  for rule in &literal {
    in_text(rule, out);
    in_boxes(rule, out);
  }
  for rule in &others {
    in_boxes(rule, out);
  }
  for rule in &tagged_rules(sym, true) {
    list_tagged(sym, tag, rule, out);
  }
  for rule in &others {
    in_text(rule, out);
  }
}

const PARAGRAPH_BREAK: &str = "\n \n";

/// The text `Definition[sym, …]` displays, empty where nothing is defined.
fn definition_text(symbols: &[String]) -> String {
  let paragraphs: Vec<String> = symbols
    .iter()
    .flat_map(|sym| listing(&contexts::resolve_existing(sym), false).paragraphs)
    .collect();
  paragraphs.join(PARAGRAPH_BREAK)
}

/// The text `FullDefinition[sym, …]` displays and `Save` writes: the
/// definitions of the symbols and of all they refer to.
pub(crate) fn full_definition_text(symbols: &[String]) -> String {
  let mut paragraphs = Vec::new();
  let mut seen = HashSet::new();
  for sym in symbols {
    let sym = contexts::resolve_existing(sym);
    if !seen.insert(sym.clone()) {
      continue;
    }
    // Symbols still to list, the next one last: those a symbol mentions
    // come right after it.
    let mut pending = vec![sym];
    let mut is_asked_for = true;
    while let Some(sym) = pending.pop() {
      if !is_asked_for && !seen.insert(sym.clone()) {
        continue;
      }
      if is_asked_for || contexts::is_user_symbol(&sym) {
        let listed = listing(&sym, true);
        paragraphs.extend(listed.paragraphs);
        let mut mentioned = Vec::new();
        for expr in &listed.exprs {
          mentioned.extend(contexts::symbols_in(expr));
        }
        pending.extend(mentioned.into_iter().rev());
      }
      is_asked_for = false;
    }
  }
  paragraphs.join(PARAGRAPH_BREAK)
}

/// What `Language`ExtendedDefinition` lists about a symbol.
pub(crate) const DEFINITION_SECTIONS: [&str; 9] = [
  "OwnValues",
  "SubValues",
  "UpValues",
  "DownValues",
  "NValues",
  "FormatValues",
  "DefaultValues",
  "Messages",
  "Attributes",
];

/// `Language`DefinitionList[HoldForm[sym] -> {OwnValues -> …, …}, …]` for the
/// symbols, and if `full` also for all that their definitions refer to.
pub(crate) fn definition_list(symbols: &[String], full: bool) -> Expr {
  let mut entries = Vec::new();
  let mut seen = HashSet::new();
  let mut pending: Vec<String> = symbols
    .iter()
    .rev()
    .map(|sym| contexts::resolve_existing(sym))
    .collect();
  while let Some(sym) = pending.pop() {
    if !contexts::is_user_symbol(&sym) || !seen.insert(sym.clone()) {
      continue;
    }
    let mut mentioned = Vec::new();
    let mut sections = Vec::new();
    for section in DEFINITION_SECTIONS {
      let rules = match section {
        "OwnValues" => own_values(&sym),
        "SubValues" => sub_values(&sym),
        "UpValues" => up_values(&sym),
        "DownValues" => down_values(&sym),
        "NValues" => n_values(&sym),
        "FormatValues" => format_values(&sym),
        "DefaultValues" => {
          let mut rules = user_default_values(&sym);
          rules.extend(options_of(&sym).map(|(options, delayed)| {
            WrittenRule {
              lhs: call1("Options", id_expr(&sym)),
              rhs: Expr::List(options.into()),
              delayed,
            }
          }));
          rules
        }
        "Messages" => messages(&sym),
        _ => Vec::new(),
      };
      for rule in &rules {
        let local = local_names(rule);
        mentioned.extend(
          contexts::symbols_in(&rule.lhs)
            .into_iter()
            .chain(contexts::symbols_in(&rule.rhs))
            .filter(|name| !local.contains(name)),
        );
      }
      let value = match (section, rules.as_slice()) {
        ("Attributes", _) => Expr::List(
          attributes_of(&sym)
            .to_vec()
            .into_iter()
            .map(id_expr)
            .collect(),
        ),
        // Wolfram does not put the only own value in a list.
        ("OwnValues", [value]) if !value.delayed => value.to_rule(),
        ("OwnValues" | "FormatValues", _) => {
          Expr::List(rules.iter().map(WrittenRule::to_rule).collect())
        }
        _ => Expr::List(rules.iter().map(WrittenRule::to_given_rule).collect()),
      };
      sections.push(rule_expr(id_expr(section), value));
    }
    entries.push(rule_expr(
      call1("HoldForm", id_expr(&sym)),
      Expr::List(sections.into()),
    ));
    if full {
      pending.extend(mentioned.into_iter().rev());
    }
  }
  call("Language`DefinitionList", entries)
}

/// The names that mean nothing outside of the rule: its pattern variables
/// and those of the scoping constructs in it.
fn local_names(rule: &WrittenRule) -> HashSet<String> {
  fn scoped(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
      Expr::FunctionCall { name, args }
        if matches!(
          name.as_str(),
          "Module" | "Block" | "With" | "DynamicModule"
        ) =>
      {
        if let Some(Expr::List(variables)) = args.first() {
          out.extend(variables.iter().filter_map(|variable| {
            let variable = match variable {
              Expr::FunctionCall { args, .. } => args.first()?,
              other => other,
            };
            match variable {
              Expr::Identifier(name) => Some(name.clone()),
              _ => None,
            }
          }));
        }
      }
      Expr::NamedFunction { params, .. } => {
        out.extend(params.iter().cloned());
      }
      _ => {}
    }
    for child in crate::syntax::expr_children(expr) {
      scoped(child, out);
    }
  }
  let mut names: HashSet<String> =
    super::scoping::pattern_variable_names(&rule.lhs)
      .into_iter()
      .collect();
  scoped(&rule.rhs, &mut names);
  names
}

/// The symbols an argument of `Save` or `DumpSave` names, added to `out`:
/// a symbol, its name, a name pattern, a context (with the contexts in it)
/// or a list of these. `Err` is the first part that is none of them.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn named_symbols(
  spec: &Expr,
  out: &mut Vec<String>,
) -> Result<(), Expr> {
  match spec {
    Expr::Identifier(name) | Expr::Constant(name) => out.push(name.clone()),
    Expr::List(items) => {
      for item in items {
        named_symbols(item, out)?;
      }
    }
    Expr::String(name) if name.ends_with('`') => {
      let context = contexts::expand_alias(name);
      let mut full_names: Vec<String> = contexts::known_symbols()
        .into_iter()
        .filter(|(of, _)| of.starts_with(&context))
        .map(|(of, name)| contexts::full_name(&of, &name))
        .collect();
      full_names.sort();
      out.extend(full_names);
    }
    Expr::String(name) if name.contains(['*', '@']) => out.extend(
      contexts::names_matching(name)
        .iter()
        .map(|name| contexts::resolve_existing(name)),
    ),
    Expr::String(name) => out.push(contexts::resolve_existing(name)),
    other => return Err(other.clone()),
  }
  Ok(())
}

/// The text of `Definition[sym, …]` or `FullDefinition[sym, …]`, which stay
/// as they are and only print as the definitions. `None` for anything else.
pub(crate) fn displayed_definitions(expr: &Expr) -> Option<String> {
  let Expr::FunctionCall { name, args } = expr else {
    return None;
  };
  let full = match name.as_str() {
    "Definition" => false,
    "FullDefinition" => true,
    _ => return None,
  };
  let symbols: Option<Vec<String>> = args
    .iter()
    .map(|arg| match arg {
      Expr::Identifier(sym) | Expr::Constant(sym) | Expr::String(sym) => {
        Some(sym.clone())
      }
      _ => None,
    })
    .collect();
  let symbols = symbols.filter(|symbols| !symbols.is_empty())?;
  Some(if full {
    full_definition_text(&symbols)
  } else {
    definition_text(&symbols)
  })
}
