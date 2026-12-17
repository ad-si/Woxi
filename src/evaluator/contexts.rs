//! Wolfram Language contexts: read-time symbol resolution.
//!
//! In the Wolfram Language a symbol's name is resolved *when it is read*,
//! not when it is evaluated. A bare `foo` is looked up in each context on
//! `$ContextPath` in turn; the first context that already has a symbol of
//! that name wins, and when none does the symbol is created in `$Context`.
//! That single rule is what makes the package idiom work:
//!
//! ```wolfram
//! BeginPackage["P`"]        (* $Context = P`, path = {P`, System`} *)
//! pub::usage = "…";         (* creates P`pub — nothing else has "pub" *)
//! Begin["`Private`"]        (* $Context = P`Private`, path unchanged *)
//! priv[] := 1               (* creates P`Private`priv — private *)
//! pub[] := priv[] + 1       (* "pub" is found on the path → P`pub *)
//! End[]
//! EndPackage[]              (* P` joins $ContextPath → pub is visible *)
//! ```
//!
//! Woxi keeps one flat symbol store, so a resolved symbol is represented by
//! its full name: `P`Private`priv`. Symbols in `Global`` keep their short
//! name as their key — that is what the store has always held, so nothing
//! changes for code that never opens a context. Resolution is therefore a
//! no-op until a `Begin`/`BeginPackage` moves `$Context` or `$ContextPath`
//! away from its default, which [`contexts_active`] reports.
//!
//! Symbols that ship with the language stay unqualified: they are `System``
//! symbols, and Woxi implements them in one namespace.

use super::*;
use std::cell::RefCell;
use std::collections::HashSet;

thread_local! {
  /// Every symbol created so far, by full name (`Global`` symbols by their
  /// short name). Merely mentioning a symbol creates it, which is what
  /// lets a later mention in another context find it.
  static SYMBOL_TABLE: RefCell<HashSet<String>> = RefCell::new(HashSet::new());
}

/// Forget every symbol created in a context — used when the session resets.
pub fn clear_symbol_table() {
  SYMBOL_TABLE.with(|t| t.borrow_mut().clear());
}

/// Record a symbol that spells its own context out (`a`foo`). Merely
/// mentioning such a name brings its context into being, so
/// `Contexts["a`*"]` lists `a`` even in a session that never opened a
/// package — which is where the contexts machinery otherwise stays out of
/// the way entirely.
pub fn note_qualified_symbol(name: &str) {
  if name.contains('`') && !name.starts_with('`') && is_user_symbol(name) {
    create_symbol(&expand_alias(name));
  }
}

/// Drop a symbol from the table — `Remove` makes a symbol stop existing.
pub fn forget_symbol(full_name: &str) {
  SYMBOL_TABLE.with(|t| t.borrow_mut().remove(full_name));
}

/// The full names of all symbols created in a context so far.
pub fn created_symbols() -> Vec<String> {
  SYMBOL_TABLE.with(|t| t.borrow().iter().cloned().collect())
}

/// Whether any context construct is in play. While `$Context` is `Global``
/// and `$ContextPath` is its default, every symbol resolves to itself and
/// the whole mechanism stays out of the way.
pub fn contexts_active() -> bool {
  if crate::contexts_are_default() {
    return false;
  }
  crate::current_context() != "Global`"
    || crate::current_context_path()
      != vec!["System`".to_string(), "Global`".to_string()]
    || crate::has_context_aliases()
}

/// Expand a `$ContextAliases` prefix: with `mp`` aliased to `MyPkg``, the
/// name `mp`Foo` is read as `MyPkg`Foo`. Only the first segment is an alias,
/// and the rest of the name rides along — `mp`Sub`Foo` becomes
/// `MyPkg`Sub`Foo`. A name that no alias claims comes back unchanged.
pub fn expand_alias(name: &str) -> String {
  if !crate::has_context_aliases() {
    return name.to_string();
  }
  let Some(first) = name.find('`') else {
    return name.to_string();
  };
  // A name that starts with a backtick is relative to `$Context`; there is no
  // leading segment for an alias to match.
  if first == 0 {
    return name.to_string();
  }
  let prefix = &name[..=first];
  crate::context_aliases()
    .into_iter()
    .find(|(alias, _)| alias == prefix)
    .map_or_else(
      || name.to_string(),
      |(_, target)| format!("{target}{}", &name[first + 1..]),
    )
}

thread_local! {
  /// The contexts an input unit is being *read* against, when that differs
  /// from the ones open right now — everything on one line resolves against
  /// the state at the start of the line, even the statements that a
  /// `BeginPackage` earlier on the same line has since changed.
  static READ_CONTEXT: crate::epoch::EpochCell<Vec<(String, Vec<String>)>> =
    const { crate::epoch::EpochCell::new(Vec::new()) };
}

/// The contexts to resolve against: the ones the current input unit is being
/// read with, or simply the ones open now.
pub fn read_context() -> (String, Vec<String>) {
  READ_CONTEXT
    .with(|r| r.borrow().last().cloned())
    .unwrap_or_else(|| {
      (crate::current_context(), crate::current_context_path())
    })
}

/// Resolves symbols against a saved `$Context`/`$ContextPath` pair for as
/// long as it is alive.
pub struct ReadContext;

impl ReadContext {
  pub fn install(saved: &(String, Vec<String>)) -> Self {
    READ_CONTEXT.with(|r| r.borrow_mut().push(saved.clone()));
    Self
  }
}

impl Drop for ReadContext {
  fn drop(&mut self) {
    READ_CONTEXT.with(|r| {
      r.borrow_mut().pop();
    });
  }
}

/// Report every `$ContextAliases` entry that cannot do its job.
///
/// An alias claims a context name for itself, so a context that already holds
/// symbols of its own becomes unreachable once its name is an alias, and one
/// that is on `$ContextPath` would be searched under a name that no longer
/// means it. The Wolfram Language warns about both, and re-checks the whole
/// mapping every time it changes — so a warning repeats until the entry that
/// caused it is taken back out.
pub fn validate_aliases() {
  let path = crate::current_context_path();
  let symbols = known_symbols();
  for (alias, target) in crate::context_aliases() {
    if path.contains(&alias) {
      crate::emit_message_to_stdout(&format!(
        "$ContextAliases::cxconflict: Warning: the alias {alias} -> {target} \
         conflicts with the value of $ContextPath."
      ));
    }
    if symbols.iter().any(|(context, _)| *context == alias) {
      crate::emit_message_to_stdout(&format!(
        "$ContextAliases::cxinuse: Warning: Symbols already exist in the \
         context {alias}. These symbols will not be able to be accessed \
         while {alias} is in $ContextAliases."
      ));
    }
  }
}

/// Record `alias` as standing for `target` in `$ContextAliases`.
pub fn set_alias(alias: &str, target: &str) {
  crate::set_context_alias(alias, Some(target));
  validate_aliases();
}

/// The store key for `name` in `context`. `Global`` symbols are keyed by
/// their short name, the way Woxi has always stored them.
fn key_for(context: &str, name: &str) -> String {
  if context == "Global`" {
    name.to_string()
  } else {
    format!("{context}{name}")
  }
}

/// The storage key for an already-qualified name: `Global`x` is stored as
/// plain `x`, everything else under its full name.
fn key_for_full_name(full: &str) -> String {
  key_for(&context_of(full), short_name(full))
}

/// The context a resolved symbol belongs to — the part up to and including
/// its last backtick, or `Global`` for an unqualified user symbol.
pub fn context_of(full_name: &str) -> String {
  match full_name.rfind('`') {
    Some(last) => full_name[..=last].to_string(),
    None => "Global`".to_string(),
  }
}

/// The short name of a resolved symbol: everything after its last backtick.
pub fn short_name(full_name: &str) -> &str {
  match full_name.rfind('`') {
    Some(last) => &full_name[last + 1..],
    None => full_name,
  }
}

/// Whether `name` is an ordinary user symbol — one that resolution applies
/// to. Symbols that ship with the language are `System`` symbols and keep
/// their short name, and so do the `$…` system variables.
pub(crate) fn is_user_symbol(name: &str) -> bool {
  // A `$`-prefixed name is a symbol like any other — `$state` written inside
  // a package belongs to that package's private context, not to `Global``.
  // The built-in check below is what keeps `$Context`, `$Path` and the rest
  // of the system variables out of every context they are mentioned in.
  if name.is_empty() {
    return false;
  }
  if !name
    .starts_with(|c: char| c.is_ascii_alphabetic() || c == '`' || c == '$')
  {
    return false;
  }
  // A pattern variable arrives with its blank suffix stripped, but a stray
  // `_` (or a slot) is not a symbol name.
  if name.contains(['_', '#', '%']) {
    return false;
  }
  // A name that spells out a context of its own (or a relative one) is a
  // symbol of that context whatever its short name: `Foo`Info`$Version`
  // is the package's, not the system variable, and `Foo`Print` is not the
  // built-in `Print`.
  if name.contains('`') && !name.starts_with("System`") {
    return true;
  }
  let bare = short_name(name);
  if is_system_variable_name(bare) {
    return false;
  }
  !is_builtin_symbol(bare) && get_builtin_attributes(bare).is_empty()
}

/// Whether a `Global`` symbol of this name is in use (created, or carrying
/// a value or definition) — what `Unique` must not hand out again.
pub fn global_symbol_in_use(name: &str) -> bool {
  symbol_exists(name) || symbol_exists(&format!("Global`{name}"))
}

/// Whether a symbol with this full name exists — either created in a
/// context or already carrying a definition from before contexts came into
/// play (Woxi's stores are keyed the same way).
fn symbol_exists(full_name: &str) -> bool {
  if SYMBOL_TABLE.with(|t| t.borrow().contains(full_name)) {
    return true;
  }
  // A store that is mid-update is borrowed mutably by the evaluator; a
  // lookup that lands there (rendering a message while a value is being
  // assigned, say) reads it as "not here" rather than panicking. Every such
  // symbol is in the table anyway once it has been read.
  crate::ENV.with(|e| e.try_borrow().is_ok_and(|m| m.contains_key(full_name)))
    || crate::FUNC_DEFS
      .with(|m| m.try_borrow().is_ok_and(|m| m.contains_key(full_name)))
    || crate::FUNC_ATTRS
      .with(|m| m.try_borrow().is_ok_and(|m| m.contains_key(full_name)))
    || crate::MEMO_VALUES
      .with(|m| m.try_borrow().is_ok_and(|m| m.contains_key(full_name)))
    || crate::UPVALUES
      .with(|m| m.try_borrow().is_ok_and(|m| m.contains_key(full_name)))
}

/// Record `full_name` as created, reporting `::shdw` when the same short
/// name now lives in more than one context — the symbol just created
/// shadows (or is shadowed by) the others.
///
/// Only contexts that can actually shadow are counted: those on
/// `$ContextPath` and `Global``, which every session returns to. A package's
/// private context is on neither — not even while it is the current context
/// — so `P`Private`flag` created next to a `Global`flag` is not a clash, and
/// neither is `Global`priv` alongside `P`Private`priv`. (wolframscript
/// reports `P`x` created inside `BeginPackage["P`"]` next to a `Global`x`,
/// where `P`` is on the path, but stays silent for `P`Private`x`.)
pub(crate) fn create_symbol(full_name: &str) {
  let is_new =
    SYMBOL_TABLE.with(|t| t.borrow_mut().insert(full_name.to_string()));
  if !is_new {
    return;
  }
  let bare = short_name(full_name);
  let own_context = context_of(full_name);
  let mut visible = crate::current_context_path();
  visible.push("Global`".to_string());
  if !visible.contains(&own_context) {
    return;
  }
  let mut others: Vec<String> = visible
    .into_iter()
    .filter(|context| {
      *context != own_context && symbol_exists(&key_for(context, bare))
    })
    .collect();
  others.sort();
  others.dedup();
  if others.is_empty() {
    return;
  }
  let contexts = std::iter::once(own_context.clone())
    .chain(others)
    .collect::<Vec<_>>()
    .join(", ");
  crate::emit_message_to_stdout(&format!(
    "{bare}::shdw: Symbol {bare} appears in multiple contexts {{{contexts}}}; \
     definitions in context {own_context} may shadow or be shadowed by other \
     definitions."
  ));
}

/// Resolve a name as the Wolfram Language does when it reads it: the first
/// context on `$ContextPath` that already has the symbol wins, otherwise it
/// is created in `$Context`.
/// Whether `name` is spelled like a symbol `Unique`/`Module` generate
/// (`$12`, `x$12`).
fn generated_style_name(name: &str) -> bool {
  name.rsplit_once('$').is_some_and(|(_, digits)| {
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
  })
}

/// The symbol a bare built-in name reads as when a context ahead of
/// `System`` on `$ContextPath` has a symbol of that name: the package's
/// symbol shadows the built-in. `Combinatorica`RandomTree`, once it exists
/// with the package on the path, is what a bare `RandomTree` names — and
/// how it prints, so code printed and read back keeps calling it.
fn package_shadow(name: &str) -> Option<String> {
  if name.contains('`') {
    return None;
  }
  crate::current_context_path()
    .into_iter()
    .take_while(|context| context != "System`")
    .filter(|context| context != "Global`")
    .map(|context| key_for(&context, name))
    .find(|key| SYMBOL_TABLE.with(|t| t.borrow().contains(key)))
}

pub fn resolve(name: &str) -> String {
  // A name like `$22` or `x$7` read in (the objects a notebook's saved
  // definitions restore) exists from now on, so `Unique` and `Module` never
  // hand it out as a fresh symbol. Other names are only tracked once
  // contexts are in play.
  if generated_style_name(name) && !name.contains('`') {
    SYMBOL_TABLE.with(|t| {
      if !t.borrow().contains(name) {
        t.borrow_mut().insert(name.to_string());
      }
    });
  }
  // `Global`x` is the plain `x` even with no package open — that is the key
  // Woxi stores an unqualified symbol under, and `x === Global`x` is True.
  if let Some(bare) = name.strip_prefix("Global`")
    && !bare.contains('`')
  {
    return bare.to_string();
  }
  if !contexts_active() {
    // With no package open a relative name lives under `Global``:
    // `` `a`b `` is `Global`a`b`.
    return match name.strip_prefix('`') {
      // (`` `a `` is `Global`a`, which is stored as the plain `a`.)
      Some(relative) if is_user_symbol(name) && !relative.contains('`') => {
        relative.to_string()
      }
      Some(relative) if is_user_symbol(name) => format!("Global`{relative}"),
      _ => {
        // A name that spells its context out exists from the moment it is
        // read — before anything on its line runs — so a package opened
        // later on that line finds it (`BeginPackage["Foo`"]; …;
        // EndPackage[]; ToExpression["Int"] === Foo`Int`).
        note_qualified_symbol(name);
        name.to_string()
      }
    };
  }
  if !is_user_symbol(name) {
    return package_shadow(name).unwrap_or_else(|| name.to_string());
  }
  // A name that starts with a backtick is relative to the current context;
  // one that already carries a context is absolute.
  if let Some(relative) = name.strip_prefix('`') {
    let full = format!("{}{relative}", read_context().0);
    create_symbol(&full);
    return full;
  }
  if name.contains('`') {
    // `Global`x` names the same symbol as a bare `x`, which is the key Woxi
    // stores an unqualified symbol under — so a package reading
    // `Global`$Flag` finds the value the script set before it was loaded.
    let full = key_for_full_name(&expand_alias(name));
    create_symbol(&full);
    return full;
  }
  let (current, path) = read_context();
  for context in path {
    let key = key_for(&context, name);
    if symbol_exists(&key) {
      return key;
    }
  }
  let key = key_for(&current, name);
  create_symbol(&key);
  key
}

/// The symbol a name refers to right now, without creating one. Renderers
/// print a symbol under its visible short name, so anything that looks state
/// up from a rendered name has to map it back first.
pub fn resolve_existing(name: &str) -> String {
  if !contexts_active() {
    return name.to_string();
  }
  if !is_user_symbol(name) {
    return package_shadow(name).unwrap_or_else(|| name.to_string());
  }
  if name.contains('`') {
    return key_for_full_name(&expand_alias(name));
  }
  crate::current_context_path()
    .into_iter()
    .map(|context| key_for(&context, name))
    .find(|key| symbol_exists(key))
    .unwrap_or_else(|| name.to_string())
}

/// How a resolved symbol is written: its short name where that reads back
/// as the same symbol, its full name otherwise. `P`pub` prints as `pub`
/// while `P`` is on `$ContextPath`, and as `P`pub` once it is not.
pub fn display_name(full_name: &str) -> String {
  // A `Global`` symbol is stored under its short name, which is how it
  // prints — unless reading that name back now finds another context's
  // symbol: `ClusterFlatten` read on the line that loads
  // `HierarchicalClustering`` prints as `Global`ClusterFlatten`.
  if !full_name.contains('`') {
    if contexts_active()
      && is_user_symbol(full_name)
      && resolve_existing(full_name) != full_name
    {
      return format!("Global`{full_name}");
    }
    return full_name.to_string();
  }
  // A context name (`System``) is not a symbol: it has no short name.
  if full_name.ends_with('`') {
    return full_name.to_string();
  }
  let bare = short_name(full_name);
  if context_of(full_name) == "System`" {
    return bare.to_string();
  }
  // The short name is enough wherever reading it back names this very
  // symbol: the first context on `$ContextPath` that has it, or — when none
  // does — the current context, where reading the name would create it.
  // The symbol being printed exists by definition, even when Woxi made it
  // without the symbol table (a package emulated natively, such as
  // `Combinatorica`Graph`).
  let read_back = crate::current_context_path()
    .into_iter()
    .map(|ctx| key_for(&ctx, bare))
    .find(|key| key == full_name || symbol_exists(key))
    .unwrap_or_else(|| key_for(&crate::current_context(), bare));
  if read_back == full_name {
    bare.to_string()
  } else {
    full_name.to_string()
  }
}

/// Every symbol `Names`/`Contexts` can see, as `(context, short name)`.
/// Built-ins are `System`` symbols; symbols created in a context carry it
/// in their name; everything else in the stores is a `Global`` symbol.
pub fn known_symbols() -> Vec<(String, String)> {
  let mut symbols: Vec<(String, String)> = Vec::new();
  for builtin in all_builtin_symbol_names() {
    symbols.push(("System`".to_string(), builtin.to_string()));
  }
  for name in created_symbols()
    .into_iter()
    .chain(crate::get_defined_names())
    .chain(message_symbols())
  {
    // `$…` variables and the stores Woxi keeps under a built-in's name
    // (message texts live under `MessageName`) are `System`` symbols, not
    // user symbols in `Global``.
    if !is_user_symbol(&name) {
      continue;
    }
    symbols.push((context_of(&name), short_name(&name).to_string()));
  }
  symbols.sort();
  symbols.dedup();
  symbols
}

/// The symbol names a Wolfram name pattern selects, in `Names` order.
///
/// The pattern is matched in two parts: everything up to the last backtick
/// selects the context, the rest selects the symbol. A pattern without a
/// backtick looks in the contexts on `$ContextPath`, which is why `"List*"`
/// finds the built-ins (they are `System`` symbols) and `"S`*"` does not
/// reach into `S`Private``. A leading `$ContextAliases` alias names the
/// context it stands for, here as anywhere else. `*` matches any run of
/// characters, `@` one or more lowercase letters (so `"List@"` matches
/// `Listable` and `Listen`, but not `List` itself).
///
/// `Names`, `Protect` and `Unprotect` all select names this way.
pub fn names_matching(pattern: &str) -> Vec<String> {
  names_matching_case(pattern, false)
}

/// `names_matching`, optionally ignoring the case of the symbol names
/// (Names[…, IgnoreCase -> True]).
pub fn names_matching_case(pattern: &str, ignore_case: bool) -> Vec<String> {
  names_matching_with(pattern, ignore_case, true)
}

/// `names_matching_case`, where a context alias in the pattern stands for
/// its context only when `resolve_aliases` is set
/// (Names[…, ResolveContextAliases -> False] takes it literally).
pub fn names_matching_with(
  pattern: &str,
  ignore_case: bool,
  resolve_aliases: bool,
) -> Vec<String> {
  let pattern = &if resolve_aliases {
    expand_alias(pattern)
  } else {
    pattern.to_string()
  };
  let (context_pattern, name_pattern) = match pattern.rfind('`') {
    Some(last) => (
      Some(pattern[..=last].to_string()),
      pattern[last + 1..].to_string(),
    ),
    None => (None, pattern.clone()),
  };
  let to_regex = |glob: &str, ignore_case: bool| {
    regex::Regex::new(&format!(
      "{}^{}$",
      if ignore_case { "(?i)" } else { "" },
      regex::escape(glob)
        .replace("\\*", ".*")
        .replace('@', "[a-z]+")
    ))
  };
  let name_regex = to_regex(&name_pattern, ignore_case);
  let (Ok(name_re), Some(context_re)) = (
    name_regex,
    match &context_pattern {
      None => Some(None),
      Some(ctx) => to_regex(ctx, false).ok().map(Some),
    },
  ) else {
    return Vec::new();
  };
  let path = crate::current_context_path();
  let mut names: Vec<String> = known_symbols()
    .into_iter()
    .filter(|(context, name)| {
      name_re.is_match(name)
        && match &context_re {
          Some(re) => re.is_match(context),
          None => path.contains(context),
        }
    })
    .map(|(context, name)| display_name(&full_name(&context, &name)))
    .collect();
  names.sort_by_key(|n| name_sort_key(n));
  names.dedup();
  names
}

/// The order the Wolfram Language lists symbol names in: case-insensitive,
/// with `$` sorting after the letters (`zz1`, `zzA`, `zzb`, `zz$`).
pub fn name_sort_key(name: &str) -> String {
  name
    .chars()
    .map(|c| match c {
      '$' => '\u{7f}',
      other => other.to_ascii_lowercase(),
    })
    .collect()
}

/// The symbols that carry a message (`f::usage = "…"`). Messages are filed
/// as `MessageName` down-values rather than under the symbol itself, so a
/// symbol that only declares a usage — the way a package exports one — has
/// to be read back out of them.
fn message_symbols() -> Vec<String> {
  let defs = crate::FUNC_DEFS
    .with(|m| m.try_borrow().map(|d| d.get("MessageName").cloned()));
  let Ok(Some(defs)) = defs else {
    return Vec::new();
  };
  let mut symbols = Vec::new();
  for (params, conds, ..) in
    defs.iter().map(super::stored_rule::StoredRule::parts)
  {
    for cond in conds {
      if let Some(Expr::Comparison {
        operands,
        operators,
      }) = cond
        && operators.len() == 1
        && matches!(operators[0], ComparisonOp::SameQ)
        && operands.len() == 2
        && matches!(&operands[0], Expr::Identifier(p) if params.first() == Some(p))
        && let Expr::Identifier(symbol) = &operands[1]
      {
        symbols.push(symbol.clone());
      }
    }
  }
  symbols
}

/// The store key a `(context, short name)` pair names.
pub fn full_name(context: &str, name: &str) -> String {
  key_for(context, name)
}

/// Resolve every symbol in `expr`, as reading the expression would.
///
/// Definitions store the rewritten body, so a package's private helpers stay
/// reachable from the package's own functions after the context is left —
/// exactly as they do in the Wolfram Language, where the names in a stored
/// definition were resolved when the definition was read.
pub fn rewrite(expr: &Expr) -> Expr {
  // Runs even with no package open: `Global`x` has to collapse to the plain
  // `x` it names either way, and `resolve` is where that happens.
  map_symbols(expr, &resolve)
}

/// Rewrite `expr` the way it should be *written*: every symbol under the
/// short name that reads back as it, and its full name otherwise.
pub fn to_display(expr: &Expr) -> Expr {
  map_symbols(expr, &display_name)
}

/// The names of the symbols in `expr`, in the order they occur.
pub(crate) fn symbols_in(expr: &Expr) -> Vec<String> {
  let names = std::cell::RefCell::new(Vec::new());
  map_symbols(expr, &|name| {
    names.borrow_mut().push(name.to_string());
    name.to_string()
  });
  names.into_inner()
}

/// The head of a call, resolved — including when that head is itself a
/// pattern.
///
/// `F_[u_, test_]` keeps its whole head, blank and all, in the call's name
/// string, and the plain symbol mapping refuses anything with a `_` in it. So
/// a package that writes `f[F_[u_, t_]] := g[F]` used to bind the head under
/// the bare name `F` while `g[F]` asked for `Pkg`Private`F`, and the head
/// variable came back unsubstituted. Map the symbol inside the pattern and
/// keep the blank (and any head constraint) around it.
fn resolve_call_head(name: &str, f: &dyn Fn(&str) -> String) -> String {
  let Some(blank_at) = name.find('_') else {
    return f(name);
  };
  let (var, rest) = name.split_at(blank_at);
  // A leading `_` is an anonymous head (`_[a, b]`) or one of the internal
  // `__…__` placeholder names: no symbol of its own to map.
  if var.is_empty() {
    return name.to_string();
  }
  let blanks_len = rest.len() - rest.trim_start_matches('_').len();
  let (blanks, constraint) = rest.split_at(blanks_len);
  let constraint = if constraint.is_empty() {
    String::new()
  } else {
    f(constraint)
  };
  format!("{}{blanks}{constraint}", f(var))
}

/// Apply `f` to every symbol name in `expr` — heads, bare symbols, pattern
/// variables and named-function parameters alike.
fn map_symbols(expr: &Expr, f: &dyn Fn(&str) -> String) -> Expr {
  let resolve = |name: &String| f(name);
  let sub = |e: &Expr| map_symbols(e, f);
  let boxed = |e: &Expr| Box::new(map_symbols(e, f));
  match expr {
    Expr::Identifier(name) => Expr::Identifier(resolve(name)),
    Expr::Constant(name) => Expr::Constant(name.clone()),
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: resolve_call_head(name, f),
      args: args.iter().map(sub).collect(),
    },
    Expr::List(items) => Expr::List(items.iter().map(sub).collect()),
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: boxed(left),
      right: boxed(right),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: boxed(operand),
    },
    Expr::Comparison {
      operands,
      operators,
    } => Expr::Comparison {
      operands: operands.iter().map(sub).collect(),
      operators: operators.clone(),
    },
    Expr::CompoundExpr(items) => {
      Expr::CompoundExpr(items.iter().map(sub).collect())
    }
    Expr::Association(pairs) => {
      Expr::Association(pairs.iter().map(|(k, v)| (sub(k), sub(v))).collect())
    }
    Expr::Rule {
      pattern,
      replacement,
    } => Expr::Rule {
      pattern: boxed(pattern),
      replacement: boxed(replacement),
    },
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => Expr::RuleDelayed {
      pattern: boxed(pattern),
      replacement: boxed(replacement),
    },
    Expr::ReplaceAll { expr, rules } => Expr::ReplaceAll {
      expr: boxed(expr),
      rules: boxed(rules),
    },
    Expr::ReplaceRepeated { expr, rules } => Expr::ReplaceRepeated {
      expr: boxed(expr),
      rules: boxed(rules),
    },
    Expr::Map { func, list } => Expr::Map {
      func: boxed(func),
      list: boxed(list),
    },
    Expr::Apply { func, list } => Expr::Apply {
      func: boxed(func),
      list: boxed(list),
    },
    Expr::MapApply { func, list } => Expr::MapApply {
      func: boxed(func),
      list: boxed(list),
    },
    Expr::PrefixApply { func, arg } => Expr::PrefixApply {
      func: boxed(func),
      arg: boxed(arg),
    },
    Expr::Postfix { expr, func } => Expr::Postfix {
      expr: boxed(expr),
      func: boxed(func),
    },
    Expr::Part { expr, index } => Expr::Part {
      expr: boxed(expr),
      index: boxed(index),
    },
    Expr::CurriedCall { func, args } => Expr::CurriedCall {
      func: boxed(func),
      args: args.iter().map(sub).collect(),
    },
    Expr::Function { body } => Expr::Function { body: boxed(body) },
    Expr::NamedFunction {
      params,
      body,
      bracketed,
    } => Expr::NamedFunction {
      params: params.iter().map(resolve).collect(),
      body: boxed(body),
      bracketed: *bracketed,
    },
    // A pattern's name is a symbol of its own — `f[x_]` inside a package
    // creates that package's `x`. Its head is a type test (`_Integer`) and
    // resolves like any other symbol.
    Expr::Pattern {
      name,
      head,
      blank_type,
    } => Expr::Pattern {
      name: resolve(name),
      head: head.as_ref().map(resolve),
      blank_type: *blank_type,
    },
    Expr::PatternOptional {
      name,
      head,
      default,
    } => Expr::PatternOptional {
      name: resolve(name),
      head: head.as_ref().map(resolve),
      default: default.as_ref().map(|d| boxed(d)),
    },
    Expr::PatternTest {
      name,
      head,
      blank_type,
      test,
    } => Expr::PatternTest {
      name: resolve(name),
      head: head.as_ref().map(resolve),
      blank_type: *blank_type,
      test: boxed(test),
    },
    other => other.clone(),
  }
}
