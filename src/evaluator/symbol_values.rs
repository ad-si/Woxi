//! Taking a symbol's definitions away and (optionally) putting them back.
//!
//! Wolfram's `Block[{s}, …]` localizes *everything* `s` stands for, not just
//! its own value: down-, sub-, up-, n- and format values, options, messages
//! and attributes all disappear for the duration of the body and come back
//! when it exits. `Block[{Hold}, Hold[1 + 1]]` is `Hold[2]` because even
//! `Hold`'s `HoldAll` is gone while the block runs.
//!
//! `ClearAll[s]` needs the same removal without the putting-back, so both go
//! through [`take_symbol_values`]; only `Block` keeps the snapshot and calls
//! [`restore_symbol_values`].

use super::*;

use super::assignment::{
  DELAYED_OWN_VALUES, FORMAT_VALUES, N_VALUES, SUB_VALUES, SubValueRules,
  install_sub_value, note_delayed_own_value, pattern_canonical_string,
  store_format_rule,
};
use super::stored_rule::{StoredRule as FuncDef, insert_down_value};

/// One `UPVALUES` entry: `(outer_func, params, conditions, defaults, heads,
/// body, original_lhs, original_body, delayed)`.
pub(crate) type UpValue = (
  String,
  Vec<String>,
  Vec<Option<Expr>>,
  Vec<Option<Expr>>,
  Vec<Option<String>>,
  Expr,
  Expr,
  Expr,
  bool,
);

/// Heads that hold other symbols' values: `f::msg` is a `MessageName`
/// DownValue and `Default[f, …]` a `Default` one, but both belong to `f`.
const BORROWED_HEADS: [&str; 2] = ["MessageName", "Default"];

/// Whether a DownValue stored under `head` is really one of `sym`'s values.
fn belongs_to(head: &str, sym: &str, def: &FuncDef) -> bool {
  match head {
    "MessageName" => {
      crate::evaluator::assignment::is_message_of(sym, &def.0, &def.1)
    }
    _ => def.written().is_some_and(|rule| {
      matches!(&rule.lhs, Expr::FunctionCall { args, .. }
        if matches!(args.first(), Some(Expr::Identifier(s)) if s == sym))
    }),
  }
}

/// Every definition a symbol had, as taken out of the global stores.
///
/// Restoring writes each field back over whatever the body left behind, so a
/// definition made inside a `Block` is dropped exactly as Wolfram drops it.
#[derive(Default)]
pub(crate) struct SymbolValues {
  name: String,
  own: Option<crate::StoredValue>,
  /// The value as `sym := value` gave it, if it was given that way.
  own_delayed: Option<Expr>,
  down: Option<Vec<FuncDef>>,
  memo: Option<std::collections::HashMap<String, (Vec<Expr>, Expr)>>,
  attrs: Option<Attributes>,
  attrs_removed: Option<Attributes>,
  options: Option<Vec<Expr>>,
  options_delayed: bool,
  opts_inline: Option<Vec<Option<Vec<Expr>>>>,
  format: Option<Vec<super::assignment::FormatValue>>,
  sub: Option<SubValueRules>,
  n: Option<Vec<(Expr, Expr, bool)>>,
  up: Option<Vec<UpValue>>,
  /// The mirrored copies an UpValue installs in the outer head's DownValues,
  /// grouped by that head.
  up_mirrors: Vec<(String, Vec<FuncDef>)>,
  /// `MessageName` / `Default` DownValues that name this symbol.
  borrowed: Vec<(String, Vec<FuncDef>)>,
}

super::saved_state::saved_struct!(SymbolValues {
  name,
  own,
  own_delayed,
  down,
  memo,
  attrs,
  attrs_removed,
  options,
  options_delayed,
  opts_inline,
  format,
  sub,
  n,
  up,
  up_mirrors,
  borrowed,
});

impl SymbolValues {
  pub(crate) fn name(&self) -> &str {
    &self.name
  }

  /// Whether a `Format` rule is for `form`.
  pub(crate) fn has_format(&self, form: &str) -> bool {
    let rules = self.format.iter().flatten();
    rules.clone().any(|(of, ..)| of == form)
  }
}

/// Everything `sym` is defined to be, copied.
pub(crate) fn symbol_values(sym: &str) -> SymbolValues {
  fn entry<V: Clone + 'static>(
    store: &'static std::thread::LocalKey<
      crate::epoch::EpochCell<std::collections::HashMap<String, V>>,
    >,
    sym: &str,
  ) -> Option<V> {
    store.with(|m| m.borrow().get(sym).cloned())
  }
  let up: Option<Vec<UpValue>> = entry(&crate::UPVALUES, sym);
  let mut up_mirrors = Vec::new();
  for (outer_func, params, _, _, _, body, ..) in up.iter().flatten() {
    let body_str = expr_to_string(body);
    let rules: Vec<FuncDef> = crate::FUNC_DEFS.with(|m| {
      m.borrow().get(outer_func).map_or_default(|rules| {
        rules
          .iter()
          .filter(|d| {
            d.written().is_none()
              && &d.0 == params
              && expr_to_string(&d.5) == body_str
          })
          .cloned()
          .collect()
      })
    });
    up_mirrors.push((outer_func.clone(), rules));
  }
  let borrowed = crate::FUNC_DEFS.with(|m| {
    let defs = m.borrow();
    let of_symbol = |head: &&str| {
      let rules = defs.get(*head)?;
      let mine: Vec<FuncDef> = rules
        .iter()
        .filter(|d| belongs_to(head, sym, d))
        .cloned()
        .collect();
      (!mine.is_empty()).then(|| ((*head).to_string(), mine))
    };
    BORROWED_HEADS.iter().filter_map(of_symbol).collect()
  });
  SymbolValues {
    name: sym.to_string(),
    own: ENV.with(|e| e.borrow().get(sym).cloned()),
    own_delayed: DELAYED_OWN_VALUES.with(|m| m.borrow().get(sym).cloned()),
    down: entry(&crate::FUNC_DEFS, sym)
      .map(|rules| {
        rules
          .into_iter()
          .filter(|d| d.written().is_some())
          .collect()
      })
      .filter(|rules: &Vec<FuncDef>| !rules.is_empty()),
    memo: entry(&crate::MEMO_VALUES, sym),
    attrs: entry(&crate::FUNC_ATTRS, sym),
    attrs_removed: entry(&crate::FUNC_ATTRS_REMOVED, sym),
    options: entry(&crate::FUNC_OPTIONS, sym),
    options_delayed: crate::FUNC_OPTIONS_DELAYED
      .with(|m| m.borrow().contains(sym)),
    opts_inline: entry(&crate::FUNC_OPTS_INLINE, sym),
    format: entry(&FORMAT_VALUES, sym),
    sub: entry(&SUB_VALUES, sym),
    n: entry(&N_VALUES, sym),
    up,
    up_mirrors,
    borrowed,
  }
}

/// Add the definitions in `saved` to what the symbol is defined to be now. A
/// rule replaces the one it has for the same left-hand side.
pub(crate) fn install_symbol_values(mut saved: SymbolValues) {
  let sym = saved.name.clone();
  let now = symbol_values(&sym);
  if let Some(value) = saved.own {
    restore_own_value(&sym, Some(value));
    note_delayed_own_value(&sym, saved.own_delayed.as_ref());
  }
  // Nothing to merge with is the usual case, and the fast one: the rules are
  // in the right order already.
  match now.down {
    None => restore_map_entry(&crate::FUNC_DEFS, &sym, saved.down),
    Some(_) => {
      for rule in saved.down.into_iter().flatten() {
        if rule.written().is_some() {
          insert_down_value(&sym, rule, false);
        }
      }
    }
  }
  if let Some(memo) = saved.memo {
    crate::MEMO_VALUES
      .with(|m| m.borrow_mut().entry(sym.clone()).or_default().extend(memo));
  }
  restore_map_entry(&crate::FUNC_ATTRS, &sym, saved.attrs);
  restore_map_entry(&crate::FUNC_ATTRS_REMOVED, &sym, saved.attrs_removed);
  if saved.options.is_some() {
    crate::FUNC_OPTIONS_DELAYED.with(|m| {
      let mut delayed = m.borrow_mut();
      if saved.options_delayed {
        delayed.insert(sym.clone());
      } else {
        delayed.remove(&sym);
      }
    });
  }
  restore_map_entry(&crate::FUNC_OPTIONS, &sym, saved.options);
  restore_map_entry(&crate::FUNC_OPTS_INLINE, &sym, saved.opts_inline);
  match now.sub {
    None => restore_map_entry(&SUB_VALUES, &sym, saved.sub),
    Some(mut rules) => {
      for (lhs, body, written) in
        saved.sub.into_iter().flat_map(SubValueRules::into_rules)
      {
        install_sub_value(&mut rules, lhs, body, (*written).clone());
      }
      restore_map_entry(&SUB_VALUES, &sym, Some(rules));
    }
  }
  match now.format {
    None => restore_map_entry(&FORMAT_VALUES, &sym, saved.format),
    Some(_) => {
      for (form, lhs, body, written) in saved.format.into_iter().flatten() {
        store_format_rule(sym.clone(), &form, lhs, body, (*written).clone());
      }
    }
  }
  let same = |a: &Expr, b: &Expr| {
    pattern_canonical_string(a) == pattern_canonical_string(b)
  };
  if let Some(mut rules) = saved.n.take() {
    let mut kept = now.n.unwrap_or_default();
    kept.retain(|(old, ..)| !rules.iter().any(|(new, ..)| same(old, new)));
    rules.append(&mut kept);
    restore_map_entry(&N_VALUES, &sym, Some(rules));
  }
  if let Some(mut rules) = saved.up.take() {
    let mut kept = now.up.unwrap_or_default();
    kept.retain(|old| !rules.iter().any(|new| same(&old.6, &new.6)));
    rules.append(&mut kept);
    restore_map_entry(&crate::UPVALUES, &sym, Some(rules));
  }
  for (head, rules) in saved.up_mirrors {
    add_up_mirrors(head, rules);
  }
  for (head, rules) in saved.borrowed {
    for rule in rules {
      insert_down_value(&head, rule, false);
    }
  }
}

/// Put copies of up values among the rules of their outer head, replacing
/// those with the same left side. They are tried before its own rules.
fn add_up_mirrors(head: String, mirrors: Vec<FuncDef>) {
  crate::FUNC_DEFS.with(|m| {
    let mut map = m.borrow_mut();
    let rules = map.entry(head).or_default();
    rules.retain(|old| {
      old.written().is_some()
        || !mirrors.iter().any(|new| new.has_same_lhs(old))
    });
    let end = rules.iter().take_while(|d| d.written().is_none()).count();
    rules.splice(end..end, mirrors);
  });
}

/// Remove the DownValues of `sym`, but not the copies of other symbols' up
/// values among them.
fn take_down_values(sym: &str) -> Option<Vec<FuncDef>> {
  let mut rules = take_entry(&crate::FUNC_DEFS, sym)?;
  let own =
    rules.split_off(rules.iter().take_while(|d| d.written().is_none()).count());
  if !rules.is_empty() {
    restore_map(&crate::FUNC_DEFS, sym, Some(rules));
  }
  (!own.is_empty()).then_some(own)
}

/// Remove the rules of `sym` — what `Clear` forgets — and hand them back: its
/// own, down, sub, up, N and format values, but not its attributes, options,
/// defaults and messages.
pub(crate) fn take_values(sym: &str) -> SymbolValues {
  let mut saved = SymbolValues {
    name: sym.to_string(),
    ..Default::default()
  };
  saved.own = take_own_value(sym);
  saved.own_delayed = DELAYED_OWN_VALUES.with(|m| m.borrow().get(sym).cloned());
  note_delayed_own_value(sym, None);
  saved.down = take_down_values(sym);
  saved.memo = take_entry(&crate::MEMO_VALUES, sym);
  saved.opts_inline = take_entry(&crate::FUNC_OPTS_INLINE, sym);
  saved.format = take_entry(&FORMAT_VALUES, sym);
  saved.sub = take_entry(&SUB_VALUES, sym);
  saved.n = take_entry(&N_VALUES, sym);

  // An UpValue is stored twice: under its tag symbol, and mirrored into the
  // outer head's DownValues so dispatch finds it. Take both halves.
  saved.up = take_entry(&crate::UPVALUES, sym);
  if let Some(up_defs) = &saved.up {
    for (outer_func, params, _, _, _, body, ..) in up_defs {
      let body_str = expr_to_string(body);
      let pulled = crate::FUNC_DEFS.with(|m| {
        let mut map = m.borrow_mut();
        let Some(entries) = map.get_mut(outer_func) else {
          return Vec::new();
        };
        let matches =
          |d: &FuncDef| &d.0 == params && expr_to_string(&d.5) == body_str;
        if !entries.iter().any(matches) {
          return Vec::new();
        }
        let (mine, rest): (Vec<FuncDef>, Vec<FuncDef>) =
          std::mem::take(entries).into_iter().partition(matches);
        *entries = rest;
        mine
      });
      if !pulled.is_empty() {
        saved.up_mirrors.push((outer_func.clone(), pulled));
      }
    }
  }

  saved
}

/// Remove everything `sym` is defined to be and hand it back.
///
/// The symbol is left as bare as a never-mentioned name: `Attributes[sym]`
/// reports `{}` afterwards, which for a builtin means masking its default
/// attributes through `FUNC_ATTRS_REMOVED`.
pub(crate) fn take_symbol_values(sym: &str) -> SymbolValues {
  let mut saved = take_values(sym);
  saved.attrs = take_entry(&crate::FUNC_ATTRS, sym);
  (saved.options, saved.options_delayed) = take_options(sym);

  // `f::msg` and `Default[f, …]` hang off another head's DownValues but are
  // f's values, so they go too.
  for head in BORROWED_HEADS {
    let mine = take_borrowed_values(head, sym);
    if !mine.is_empty() {
      saved.borrowed.push((head.to_string(), mine));
    }
  }

  // Attributes last: a builtin has no FUNC_ATTRS entry to remove, so its
  // defaults have to be masked explicitly for `Attributes[sym]` to be `{}`.
  saved.attrs_removed = take_entry(&crate::FUNC_ATTRS_REMOVED, sym);
  let builtin = get_builtin_attributes(sym);
  if !builtin.is_empty() {
    crate::FUNC_ATTRS_REMOVED.with(|m| {
      let mut removed = m.borrow_mut();
      let mask = builtin.to_u32();
      removed
        .entry(sym.to_string())
        .and_modify(|a| (*a).add(mask))
        .or_insert(Attributes::new(mask));
    });
  }

  saved
}

fn take_options(sym: &str) -> (Option<Vec<Expr>>, bool) {
  let delayed = crate::FUNC_OPTIONS_DELAYED
    .with(|m| m.borrow().contains(sym) && m.borrow_mut().remove(sym));
  (take_entry(&crate::FUNC_OPTIONS, sym), delayed)
}

/// The rules of `sym` that are stored under `head`, one of `BORROWED_HEADS`.
fn take_borrowed_values(head: &str, sym: &str) -> Vec<FuncDef> {
  crate::FUNC_DEFS.with(|m| {
    if !m
      .borrow()
      .get(head)
      .is_some_and(|entries| entries.iter().any(|d| belongs_to(head, sym, d)))
    {
      return Vec::new();
    }
    let mut map = m.borrow_mut();
    let Some(entries) = map.get_mut(head) else {
      return Vec::new();
    };
    let (mine, rest): (Vec<FuncDef>, Vec<FuncDef>) = std::mem::take(entries)
      .into_iter()
      .partition(|d| belongs_to(head, sym, d));
    *entries = rest;
    mine
  })
}

/// Forget what `DefaultValues[sym]` lists: the defaults and the options.
pub(crate) fn clear_default_values(sym: &str) {
  take_borrowed_values("Default", sym);
  take_options(sym);
}

/// `expr` with every symbol whose value depends on one of `vars` replaced by
/// that value.
///
/// The numeric functions evaluate their argument once with the variables
/// symbolic and then put numbers in for them. A held part of the result can
/// hide a dependence: `If[t > 0, g$1, -g$1]`, where the Module variable
/// `g$1` has the value `t^2`. Wolfram binds `t` as Block does, which the
/// value of `g$1` sees; a substitution has to see it written out.
pub(crate) fn with_dependent_values(
  expr: &crate::syntax::Expr,
  vars: &[String],
) -> crate::syntax::Expr {
  use crate::syntax::{Expr, expr_children, substitute_variable};
  fn symbols(e: &Expr, out: &mut Vec<String>) {
    if let Expr::Identifier(name) = e {
      if !out.contains(name) {
        out.push(name.clone());
      }
      return;
    }
    for child in expr_children(e) {
      symbols(child, out);
    }
  }
  /// The value of `name` with its own dependences written out, when it
  /// leads to one of `vars`.
  fn dependent_value(
    name: &str,
    vars: &[String],
    active: &mut Vec<String>,
  ) -> Option<Expr> {
    if active.iter().any(|a| a == name) {
      return None;
    }
    let value = ENV.with(|e| match e.borrow().get(name) {
      Some(crate::StoredValue::ExprVal(value)) => Some(value.clone()),
      Some(crate::StoredValue::Raw(text)) => {
        crate::syntax::string_to_expr(text).ok()
      }
      _ => None,
    })?;
    active.push(name.to_string());
    let (expanded, depends) = expand(&value, vars, active);
    active.pop();
    depends.then_some(expanded)
  }
  fn expand(
    e: &Expr,
    vars: &[String],
    active: &mut Vec<String>,
  ) -> (Expr, bool) {
    let mut names = Vec::new();
    symbols(e, &mut names);
    let mut depends = false;
    let mut result = e.clone();
    for name in names {
      if vars.contains(&name) {
        depends = true;
      } else if let Some(value) = dependent_value(&name, vars, active) {
        depends = true;
        result = substitute_variable(&result, &name, &value);
      }
    }
    (result, depends)
  }
  if vars.is_empty() {
    return expr.clone();
  }
  expand(expr, vars, &mut Vec::new()).0
}

/// The variables of iterators or search specifications (`{x, 0, 1}`, `x`,
/// `{{x, 1}, {y, 2}}`, `{x, y}`).
pub(crate) fn specified_variables(
  specs: &[crate::syntax::Expr],
) -> Vec<String> {
  use crate::syntax::Expr;
  fn collect(e: &Expr, out: &mut Vec<String>) {
    match e {
      Expr::Identifier(name) => out.push(name.clone()),
      Expr::List(items) => match items.as_slice() {
        [Expr::Identifier(name), rest @ ..]
          if !rest.iter().all(|r| matches!(r, Expr::Identifier(_))) =>
        {
          out.push(name.clone());
        }
        all => all.iter().for_each(|i| collect(i, out)),
      },
      _ => {}
    }
  }
  let mut out = Vec::new();
  for spec in specs {
    collect(spec, &mut out);
  }
  out
}

/// Remove only `sym`'s own value (`sym = …`) and hand it back, leaving its
/// down-, sub- and other values in place.
///
/// This is how an iterator-like variable is kept symbolic while an
/// expression mentioning it evaluates (NDSolve's independent variable):
/// unlike `Block`, a definition such as `t[i_][t_] := …` must keep working.
pub(crate) fn take_own_value(sym: &str) -> Option<crate::StoredValue> {
  ENV.with(|e| {
    if e.borrow().contains_key(sym) {
      e.borrow_mut_own_value(sym).remove(sym)
    } else {
      None
    }
  })
}

/// Put back the own value [`take_own_value`] took, discarding one assigned in
/// the meantime.
pub(crate) fn restore_own_value(sym: &str, value: Option<crate::StoredValue>) {
  ENV.with(|e| match value {
    Some(v) => {
      e.borrow_mut_own_value(sym).insert(sym.to_string(), v);
    }
    None => {
      if e.borrow().contains_key(sym) {
        e.borrow_mut_own_value(sym).remove(sym);
      }
    }
  });
}

/// Put back what [`take_symbol_values`] took, discarding whatever was defined
/// in the meantime.
pub(crate) fn restore_symbol_values(saved: SymbolValues) {
  let sym = saved.name.as_str();

  ENV.with(|e| match saved.own {
    Some(value) => {
      e.borrow_mut_own_value(sym).insert(sym.to_string(), value);
    }
    None => {
      if e.borrow().contains_key(sym) {
        e.borrow_mut_own_value(sym).remove(sym);
      }
    }
  });
  note_delayed_own_value(sym, saved.own_delayed.as_ref());
  take_down_values(sym);
  if let Some(rules) = saved.down {
    crate::FUNC_DEFS.with(|m| {
      m.borrow_mut()
        .entry(sym.to_string())
        .or_default()
        .extend(rules);
    });
  }
  restore_map(&crate::MEMO_VALUES, sym, saved.memo);
  restore_map(&crate::FUNC_ATTRS, sym, saved.attrs);
  restore_map(&crate::FUNC_ATTRS_REMOVED, sym, saved.attrs_removed);
  restore_map(&crate::FUNC_OPTIONS, sym, saved.options);
  restore_map(&crate::FUNC_OPTS_INLINE, sym, saved.opts_inline);
  restore_map(&FORMAT_VALUES, sym, saved.format);
  restore_map(&SUB_VALUES, sym, saved.sub);
  restore_map(&N_VALUES, sym, saved.n);
  restore_map(&crate::UPVALUES, sym, saved.up);

  crate::FUNC_OPTIONS_DELAYED.with(|m| {
    if m.borrow().contains(sym) != saved.options_delayed {
      let mut set = m.borrow_mut();
      if saved.options_delayed {
        set.insert(sym.to_string());
      } else {
        set.remove(sym);
      }
    }
  });

  for (head, entries) in saved.borrowed {
    crate::FUNC_DEFS.with(|m| {
      let mut map = m.borrow_mut();
      let slot = map.entry(head.clone()).or_default();
      slot.retain(|d| !belongs_to(&head, sym, d));
      slot.extend(entries);
    });
  }
  for (head, mirrors) in saved.up_mirrors {
    add_up_mirrors(head, mirrors);
  }
}

/// Reinstate (or clear) a symbol's entry in one of the definition maps.
fn restore_map<V: 'static>(
  store: &'static std::thread::LocalKey<
    crate::epoch::EpochCell<std::collections::HashMap<String, V>>,
  >,
  sym: &str,
  value: Option<V>,
) {
  store.with(|m| match value {
    Some(v) => {
      m.borrow_mut().insert(sym.to_string(), v);
    }
    // Nothing to clear leaves the store, and with it the definitions
    // epoch, as it was.
    None => {
      if m.borrow().contains_key(sym) {
        m.borrow_mut().remove(sym);
      }
    }
  });
}

/// Set a symbol's entry in one of the definition maps, if there is a value.
fn restore_map_entry<V: 'static>(
  store: &'static std::thread::LocalKey<
    crate::epoch::EpochCell<std::collections::HashMap<String, V>>,
  >,
  sym: &str,
  value: Option<V>,
) {
  if value.is_some() {
    restore_map(store, sym, value);
  }
}

/// Take a symbol's entry out of one of the definition maps. A symbol without
/// one leaves the map untouched, and with it the definitions epoch (see
/// `crate::epoch`): localizing the index of a `Sum` or `Table` must not make
/// every large value evaluate anew.
fn take_entry<V: 'static>(
  store: &'static std::thread::LocalKey<
    crate::epoch::EpochCell<std::collections::HashMap<String, V>>,
  >,
  sym: &str,
) -> Option<V> {
  store.with(|m| {
    if m.borrow().contains_key(sym) {
      m.borrow_mut().remove(sym)
    } else {
      None
    }
  })
}
