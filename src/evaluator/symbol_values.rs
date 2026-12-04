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

/// One `FUNC_DEFS` entry: `(params, conditions, defaults, head_constraints,
/// blank_types, body)`.
pub(crate) type FuncDef = (
  Vec<String>,
  Vec<Option<Expr>>,
  Vec<Option<Expr>>,
  Vec<Option<String>>,
  Vec<u8>,
  Expr,
);

/// One `UPVALUES` entry: `(outer_func, params, conditions, defaults, heads,
/// body, original_lhs, original_body)`.
type UpValue = (
  String,
  Vec<String>,
  Vec<Option<Expr>>,
  Vec<Option<Expr>>,
  Vec<Option<String>>,
  Expr,
  Expr,
  Expr,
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
    _ => def.0.first().is_some_and(|p| p == sym),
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
  down: Option<Vec<FuncDef>>,
  memo: Option<std::collections::HashMap<String, (Vec<Expr>, Expr)>>,
  attrs: Option<Attributes>,
  attrs_removed: Option<Attributes>,
  options: Option<Vec<Expr>>,
  options_delayed: bool,
  opts_inline: Option<Vec<Option<Vec<Expr>>>>,
  format: Option<Vec<(String, Expr, Expr)>>,
  sub: Option<Vec<(Expr, Expr)>>,
  n: Option<Vec<(Expr, Expr)>>,
  up: Option<Vec<UpValue>>,
  /// The mirrored copies an UpValue installs in the outer head's DownValues,
  /// grouped by that head.
  up_mirrors: Vec<(String, Vec<FuncDef>)>,
  /// `MessageName` / `Default` DownValues that name this symbol.
  borrowed: Vec<(String, Vec<FuncDef>)>,
}

/// Remove everything `sym` is defined to be and hand it back.
///
/// The symbol is left as bare as a never-mentioned name: `Attributes[sym]`
/// reports `{}` afterwards, which for a builtin means masking its default
/// attributes through `FUNC_ATTRS_REMOVED`.
pub(crate) fn take_symbol_values(sym: &str) -> SymbolValues {
  let mut saved = SymbolValues {
    name: sym.to_string(),
    ..Default::default()
  };

  saved.own = ENV.with(|e| {
    if e.borrow().contains_key(sym) {
      e.borrow_mut_own_value(sym).remove(sym)
    } else {
      None
    }
  });
  saved.down = take_entry(&crate::FUNC_DEFS, sym);
  saved.memo = take_entry(&crate::MEMO_VALUES, sym);
  saved.attrs = take_entry(&crate::FUNC_ATTRS, sym);
  saved.options = take_entry(&crate::FUNC_OPTIONS, sym);
  saved.options_delayed = crate::FUNC_OPTIONS_DELAYED.with(|m| {
    if m.borrow().contains(sym) {
      m.borrow_mut().remove(sym)
    } else {
      false
    }
  });
  saved.opts_inline = take_entry(&crate::FUNC_OPTS_INLINE, sym);
  saved.format = take_entry(&crate::evaluator::assignment::FORMAT_VALUES, sym);
  saved.sub = take_entry(&crate::evaluator::assignment::SUB_VALUES, sym);
  saved.n = take_entry(&crate::evaluator::assignment::N_VALUES, sym);

  // `f::msg` and `Default[f, …]` hang off another head's DownValues but are
  // f's values, so they go too.
  for head in BORROWED_HEADS {
    let mine = crate::FUNC_DEFS.with(|m| {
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
    });
    if !mine.is_empty() {
      saved.borrowed.push((head.to_string(), mine));
    }
  }

  // An UpValue is stored twice: under its tag symbol, and mirrored into the
  // outer head's DownValues so dispatch finds it. Take both halves.
  saved.up = take_entry(&crate::UPVALUES, sym);
  if let Some(up_defs) = &saved.up {
    for (outer_func, params, _, _, _, body, _, _) in up_defs {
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
  restore_map(&crate::FUNC_DEFS, sym, saved.down);
  restore_map(&crate::MEMO_VALUES, sym, saved.memo);
  restore_map(&crate::FUNC_ATTRS, sym, saved.attrs);
  restore_map(&crate::FUNC_ATTRS_REMOVED, sym, saved.attrs_removed);
  restore_map(&crate::FUNC_OPTIONS, sym, saved.options);
  restore_map(&crate::FUNC_OPTS_INLINE, sym, saved.opts_inline);
  restore_map(
    &crate::evaluator::assignment::FORMAT_VALUES,
    sym,
    saved.format,
  );
  restore_map(&crate::evaluator::assignment::SUB_VALUES, sym, saved.sub);
  restore_map(&crate::evaluator::assignment::N_VALUES, sym, saved.n);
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
  for (head, entries) in saved.up_mirrors {
    crate::FUNC_DEFS
      .with(|m| m.borrow_mut().entry(head).or_default().extend(entries));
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
