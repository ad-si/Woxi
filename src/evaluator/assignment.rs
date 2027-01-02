use super::definitions::WrittenRule;
use super::stored_rule::{RuleParts, StoredRule, insert_down_value};
use super::*;
use std::cell::Cell;

thread_local! {
  /// When set, `set_delayed_ast` appends new rules to FUNC_DEFS in source
  /// order instead of inserting by pattern specificity. Used by
  /// `set_downvalues_from_rules` so `DownValues[f] := {...}` preserves the
  /// caller's ordering, matching Wolfram.
  static SUPPRESS_SPECIFICITY_SORT: Cell<bool> = const { Cell::new(false) };

  /// Names of forms registered via `Format[expr, FORM] := …` that should
  /// appear in `$PrintForms` (and `$OutputForms`) in addition to the
  /// builtin defaults. Insertion order is preserved.
  pub static USER_PRINT_FORMS: crate::epoch::EpochCell<Vec<String>> =
    const { crate::epoch::EpochCell::new(Vec::new()) };

  /// Format rules registered via `Format[pat, FORM] := body`, keyed by the
  /// head symbol of `pat`. Stored as `(form_name, lhs_pattern, rhs_body,
  /// definition)`, for each form in the order they are tried.
  pub static FORMAT_VALUES: crate::epoch::EpochCell<
    std::collections::HashMap<String, Vec<FormatValue>>,
  > = crate::epoch::EpochCell::new(std::collections::HashMap::new());

  /// SubValue rules registered via `f[a][b] := …` (and deeper curried
  /// forms), keyed by the outermost head symbol `f`. Stored as
  /// `(lhs_curried_call, rhs_body)` pairs in source order, with the
  /// definition each came from.
  pub static SUB_VALUES: crate::epoch::EpochCell<
    std::collections::HashMap<String, Vec<SubValue>>,
  > = crate::epoch::EpochCell::new(std::collections::HashMap::new());

  /// NValue rules registered via `N[sym, …] := …` / `N[sym, …] = …`,
  /// keyed by the symbol that the `N` head wraps. Stored as
  /// `(lhs_pattern, rhs_body, delayed)` in source order, where
  /// `lhs_pattern` is the canonical
  /// `N[sym, {MachinePrecision, MachinePrecision}]` form Wolfram
  /// reports under `NValues`.
  pub static N_VALUES: crate::epoch::EpochCell<
    std::collections::HashMap<String, Vec<(Expr, Expr, bool)>>,
  > = crate::epoch::EpochCell::new(std::collections::HashMap::new());

  /// The messages that evaluating the value of `x = value` showed: reading
  /// `x` does not repeat them.
  static OWN_VALUE_MESSAGES: std::cell::RefCell<
    std::collections::HashMap<String, Vec<String>>,
  > = std::cell::RefCell::new(std::collections::HashMap::new());

  /// The symbols defined with `x := value`, with that value. An own value
  /// itself does not tell which of `=` and `:=` gave it.
  pub static DELAYED_OWN_VALUES: crate::epoch::EpochCell<
    std::collections::HashMap<String, Expr>,
  > = crate::epoch::EpochCell::new(std::collections::HashMap::new());
}

pub(crate) type FormatValue = (String, Expr, Expr, std::rc::Rc<WrittenRule>);
pub(crate) type SubValue = (Expr, Expr, std::rc::Rc<WrittenRule>);

/// If `expr` is a pattern with a head constraint (e.g. `_Q`, `x_Q`, `Blank[Q]`,
/// `Pattern[x, Blank[Q]]`), return that head symbol so it can be used as the
/// tag in an UpSet/UpSetDelayed assignment. Returns None otherwise.
fn pattern_head_tag(expr: &Expr) -> Option<String> {
  match expr {
    Expr::Pattern { head: Some(h), .. }
    | Expr::PatternTest { head: Some(h), .. } => Some(h.clone()),
    Expr::FunctionCall { name, args }
      if (name == "Blank"
        || name == "BlankSequence"
        || name == "BlankNullSequence")
        && args.len() == 1 =>
    {
      if let Expr::Identifier(h) = &args[0] {
        Some(h.clone())
      } else {
        None
      }
    }
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      pattern_head_tag(&args[1])
    }
    // The FullForm `PatternTest[Pattern[r, Blank[h]], test]` (as a
    // SaveDefinitions dump writes `r_h?test`) is tagged by `h` too.
    Expr::FunctionCall { name, args }
      if (name == "PatternTest" || name == "Condition") && args.len() == 2 =>
    {
      pattern_head_tag(&args[0])
    }
    _ => None,
  }
}

/// Return the head symbol of a `Format` LHS pattern so the rule can be keyed
/// in `FORMAT_VALUES`. For `F[x_]` returns `Some("F")`; for a bare symbol
/// returns the symbol name. Returns None for unrecognized shapes.
fn format_pattern_head(pat: &Expr) -> Option<String> {
  match pat {
    Expr::Identifier(s) => Some(s.clone()),
    // `Format[HoldPattern[Dist[u_, v_, _]], TraditionalForm] := …` files
    // under `Dist`: the wrapper only keeps the pattern from evaluating.
    Expr::FunctionCall { name, args }
      if name == "HoldPattern" && args.len() == 1 =>
    {
      format_pattern_head(&args[0])
    }
    Expr::FunctionCall { name, .. } => Some(name.clone()),
    _ => None,
  }
}

/// `Longest[p]` / `Shortest[p]` around a definition's parameter only choose
/// which split of a sequence to try first; the parameter itself is `p`.
fn unwrap_longest_shortest(arg: &Expr) -> &Expr {
  match arg {
    Expr::FunctionCall { name, args }
      if (name == "Longest" || name == "Shortest") && args.len() == 1 =>
    {
      unwrap_longest_shortest(&args[0])
    }
    other => other,
  }
}

pub fn register_user_print_form(name: &str) {
  const BUILTIN: &[&str] = &[
    "InputForm",
    "OutputForm",
    "TextForm",
    "CForm",
    "FortranForm",
    "ScriptForm",
    "MathMLForm",
    "TeXForm",
    "StandardForm",
    "TraditionalForm",
  ];
  if BUILTIN.contains(&name) {
    return;
  }
  USER_PRINT_FORMS.with(|v| {
    let mut v = v.borrow_mut();
    if !v.iter().any(|s| s == name) {
      v.push(name.to_string());
    }
  });
}

fn suppress_specificity_sort() -> bool {
  SUPPRESS_SPECIFICITY_SORT.with(std::cell::Cell::get)
}

/// Walk an expression and wrap each `Rule`/`RuleDelayed` pattern (LHS) in
/// `HoldPattern[…]` so subsequent evaluation doesn't strip the LHS shape.
/// Used by NValues/UpValues/etc. assignment to mirror Wolfram's behavior of
/// implicitly wrapping rule LHSs (Wolfram returns `{HoldPattern[N[b, MachinePrecision]] :> 2}`
/// for `NValues[b] := {N[b, MachinePrecision] :> 2}`).
fn wrap_rule_lhs_in_holdpattern(expr: &Expr) -> Expr {
  fn already_held(p: &Expr) -> bool {
    matches!(p, Expr::FunctionCall { name, args }
      if (name == "HoldPattern" || name == "Verbatim") && args.len() == 1)
  }
  fn wrap_pattern(p: &Expr) -> Expr {
    if already_held(p) {
      p.clone()
    } else {
      call1("HoldPattern", p.clone())
    }
  }
  match expr {
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(wrap_pattern(pattern), *replacement.clone()),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(wrap_pattern(pattern), *replacement.clone()),
    Expr::List(items) => {
      Expr::List(items.iter().map(wrap_rule_lhs_in_holdpattern).collect())
    }
    _ => expr.clone(),
  }
}

/// Resolve a function name through the environment to pick up Module-scoped
/// unique symbols.  When Module[{f}, …] creates a unique symbol like `f$1` and
/// stores it in the environment as `ENV["f"] = Raw("f$1")`, DownValue
/// definitions on `f` (i.e. `f[x_] := …`) must be stored under the resolved
/// name `f$1` so that subsequent calls (which evaluate `f` → `f$1`) can find
/// them.
fn resolve_func_name(name: &str) -> String {
  ENV.with(|e| {
    if let Some(StoredValue::Raw(val)) = e.borrow().get(name) {
      // Only resolve if the stored value looks like a Module-generated
      // unique symbol (contains '$')
      if val.contains('$') {
        return val.clone();
      }
    }
    name.to_string()
  })
}

/// The expression stored as a symbol's OwnValue for the value `value`.
///
/// OwnValues of the form `Condition[body, test]` mean a guarded definition
/// (`z /; test := body`), so a value that is itself a `Condition`
/// (`z = (t /; t > 0)`) is stored under an always-true guard of its own and
/// reads back unchanged.
pub(crate) fn own_value_expr(value: &Expr) -> Expr {
  match value {
    Expr::FunctionCall { name, args }
      if name == "Condition" && args.len() == 2 =>
    {
      call("Condition", vec![value.clone(), bool_expr(true)])
    }
    _ => value.clone(),
  }
}

/// Whether the body of a rule decides with a `/;` if the rule applies, see
/// [`body_guards`].
fn body_has_condition(body: &Expr) -> bool {
  !body_guards(body).is_empty()
}

/// Whether two rules have the same left-hand side up to the names of their
/// pattern variables — `f[x_]` and `f[y_]`, or `f[x_] /; x > 0` and
/// `f[y_] /; y > 0` — so that the newer one replaces the older (wolframscript
/// keeps one DownValue per left-hand side). A guarded rule only replaces a
/// rule with the same guard; it never replaces an unguarded one, and vice
/// versa.
pub(crate) fn same_rule_lhs(a: &RuleParts, b: &RuleParts) -> bool {
  let (pa, ca, da, ha, bta, ba) = a;
  let (pb, cb, db, hb, btb, bb) = b;
  if pa.len() != pb.len() || ha != hb || bta != btb {
    return false;
  }
  let va = canonical_rule_vars(pa, ca);
  let vb = canonical_rule_vars(pb, cb);
  let names = RenamedNames { a: &va, b: &vb };
  if !pa.iter().zip(pb.iter()).all(|(x, y)| names.same(x, y)) {
    return false;
  }
  let same_opt = |x: &Option<Expr>, y: &Option<Expr>| match (x, y) {
    (Some(x), Some(y)) => names.same_expr(x, y),
    (None, None) => true,
    _ => false,
  };
  if da.len() != db.len()
    || !da.iter().zip(db.iter()).all(|(x, y)| same_opt(x, y))
  {
    return false;
  }
  let ga = rule_guards(ca, ba);
  let gb = rule_guards(cb, bb);
  ga.len() == gb.len()
    && ga.iter().all(|(wa, ta)| {
      gb.iter().any(|(wb, tb)| {
        wa.len() == wb.len()
          && wa
            .iter()
            .zip(wb.iter())
            .all(|((na, xa), (nb, xb))| na == nb && names.same_expr(xa, xb))
          && names.same_expr(ta, tb)
      })
    })
}

/// A rule's pattern variables in order of first occurrence: the parameters',
/// then those named inside structural slot patterns (`a[{v1_, v2_}, v2_]`
/// and `a[{v1_, v2_}, v1_]` are different rules). Two rules are compared
/// with each variable standing for its position in this list.
pub(crate) fn canonical_rule_vars(
  params: &[String],
  conds: &[Option<Expr>],
) -> Vec<String> {
  let mut seen: Vec<String> = Vec::new();
  let inner = conds
    .iter()
    .flatten()
    .flat_map(crate::evaluator::scoping::pattern_variable_names);
  for p in params
    .iter()
    .filter(|p| !p.is_empty())
    .cloned()
    .chain(inner)
  {
    if !seen.contains(&p) {
      seen.push(p);
    }
  }
  seen
}

/// One guard of a rule. A guard in the body is kept inside the
/// With/Module/Block that binds the names it uses — `With[{k = …}, b /; t]`
/// guards with `With[{k = …}, t]` — so it is the chain of `(scoping head,
/// its variable list)` wrappers and the test.
pub(crate) type RuleGuard<'a> = (Vec<(&'a str, &'a Expr)>, &'a Expr);

/// The guards of a rule: its condition slots plus those of the body.
pub(crate) fn rule_guards<'a>(
  conds: &'a [Option<Expr>],
  body: &'a Expr,
) -> Vec<RuleGuard<'a>> {
  let mut guards: Vec<RuleGuard<'a>> =
    conds.iter().flatten().map(|c| (Vec::new(), c)).collect();
  guards.extend(body_guards(body));
  guards
}

/// Every `/;` that can make a rule with this body not apply: on the body
/// itself, on the body inside another `/;`, on that of a scoping construct
/// and on the last expression of a sequence.
fn body_guards(body: &Expr) -> Vec<RuleGuard<'_>> {
  let mut guards = Vec::new();
  let mut wrappers = Vec::new();
  let mut body = body;
  loop {
    body = match body {
      Expr::FunctionCall { name, args }
        if name == "Condition" && args.len() == 2 =>
      {
        guards.push((wrappers.clone(), &args[1]));
        &args[0]
      }
      Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "With" | "Module" | "Block")
          && args.len() == 2 =>
      {
        wrappers.push((name.as_str(), &args[0]));
        &args[1]
      }
      Expr::CompoundExpr(steps) if !steps.is_empty() => &steps[steps.len() - 1],
      _ => return guards,
    };
  }
}

/// Compares two expressions up to a renaming of pattern variables: a name
/// in `a` matches a name in `b` when both are the same canonical variable
/// (same position in their rule's variable list) or both are the same
/// non-variable symbol.
pub(crate) struct RenamedNames<'a> {
  a: &'a [String],
  b: &'a [String],
}

impl RenamedNames<'_> {
  /// The place of a canonical variable in its rule's list.
  pub(crate) fn position(names: &[String], name: &str) -> Option<usize> {
    names.iter().position(|v| v == name)
  }

  fn same(&self, x: &str, y: &str) -> bool {
    match (Self::position(self.a, x), Self::position(self.b, y)) {
      (Some(i), Some(j)) => i == j,
      (None, None) => x == y,
      _ => false,
    }
  }

  fn same_opt(&self, x: Option<&str>, y: Option<&str>) -> bool {
    match (x, y) {
      (Some(x), Some(y)) => self.same(x, y),
      (None, None) => true,
      _ => false,
    }
  }

  fn same_all(&self, xs: &[Expr], ys: &[Expr]) -> bool {
    xs.len() == ys.len()
      && xs.iter().zip(ys.iter()).all(|(x, y)| self.same_expr(x, y))
  }

  fn same_expr(&self, x: &Expr, y: &Expr) -> bool {
    use Expr as E;
    match (x, y) {
      (E::Integer(p), E::Integer(q)) => p == q,
      (E::BigInteger(p), E::BigInteger(q)) => p == q,
      (E::Real(p), E::Real(q)) => p.to_bits() == q.to_bits(),
      (E::BigFloat(p, pp), E::BigFloat(q, qp)) => {
        p == q && pp.to_bits() == qp.to_bits()
      }
      (E::String(p), E::String(q)) | (E::Raw(p), E::Raw(q)) => p == q,
      (E::Identifier(p), E::Identifier(q))
      | (E::Constant(p), E::Constant(q)) => self.same(p, q),
      (E::Slot(p), E::Slot(q)) | (E::SlotSequence(p), E::SlotSequence(q)) => {
        p == q
      }
      (E::List(p), E::List(q)) => self.same_all(p, q),
      (
        E::FunctionCall { name: n, args: p },
        E::FunctionCall { name: m, args: q },
      ) => self.same(n, m) && self.same_all(p, q),
      (
        E::BinaryOp {
          op: o,
          left: l1,
          right: r1,
        },
        E::BinaryOp {
          op: p,
          left: l2,
          right: r2,
        },
      ) => o == p && self.same_expr(l1, l2) && self.same_expr(r1, r2),
      (
        E::UnaryOp { op: o, operand: a1 },
        E::UnaryOp { op: p, operand: a2 },
      ) => o == p && self.same_expr(a1, a2),
      (
        E::Comparison {
          operands: a1,
          operators: o1,
        },
        E::Comparison {
          operands: a2,
          operators: o2,
        },
      ) => o1 == o2 && self.same_all(a1, a2),
      (E::CompoundExpr(p), E::CompoundExpr(q)) => self.same_all(p, q),
      (E::Association(p), E::Association(q)) => {
        p.len() == q.len()
          && p.iter().zip(q.iter()).all(|((k1, v1), (k2, v2))| {
            self.same_expr(k1, k2) && self.same_expr(v1, v2)
          })
      }
      (
        E::Rule {
          pattern: p1,
          replacement: r1,
        },
        E::Rule {
          pattern: p2,
          replacement: r2,
        },
      )
      | (
        E::RuleDelayed {
          pattern: p1,
          replacement: r1,
        },
        E::RuleDelayed {
          pattern: p2,
          replacement: r2,
        },
      )
      | (
        E::ReplaceAll {
          expr: p1,
          rules: r1,
        },
        E::ReplaceAll {
          expr: p2,
          rules: r2,
        },
      )
      | (
        E::ReplaceRepeated {
          expr: p1,
          rules: r1,
        },
        E::ReplaceRepeated {
          expr: p2,
          rules: r2,
        },
      )
      | (E::Map { func: p1, list: r1 }, E::Map { func: p2, list: r2 })
      | (E::Apply { func: p1, list: r1 }, E::Apply { func: p2, list: r2 })
      | (
        E::MapApply { func: p1, list: r1 },
        E::MapApply { func: p2, list: r2 },
      )
      | (
        E::PrefixApply { func: p1, arg: r1 },
        E::PrefixApply { func: p2, arg: r2 },
      )
      | (
        E::Postfix { expr: p1, func: r1 },
        E::Postfix { expr: p2, func: r2 },
      )
      | (
        E::Part {
          expr: p1,
          index: r1,
        },
        E::Part {
          expr: p2,
          index: r2,
        },
      ) => self.same_expr(p1, p2) && self.same_expr(r1, r2),
      (
        E::CurriedCall { func: f1, args: a1 },
        E::CurriedCall { func: f2, args: a2 },
      ) => self.same_expr(f1, f2) && self.same_all(a1, a2),
      (E::Function { body: b1 }, E::Function { body: b2 }) => {
        self.same_expr(b1, b2)
      }
      (
        E::NamedFunction {
          params: p1,
          body: b1,
          bracketed: k1,
        },
        E::NamedFunction {
          params: p2,
          body: b2,
          bracketed: k2,
        },
      ) => {
        k1 == k2
          && p1.len() == p2.len()
          && p1.iter().zip(p2.iter()).all(|(x, y)| self.same(x, y))
          && self.same_expr(b1, b2)
      }
      (
        E::Pattern {
          name: n1,
          head: h1,
          blank_type: t1,
        },
        E::Pattern {
          name: n2,
          head: h2,
          blank_type: t2,
        },
      ) => {
        t1 == t2
          && self.same(n1, n2)
          && self.same_opt(h1.as_deref(), h2.as_deref())
      }
      (
        E::PatternOptional {
          name: n1,
          head: h1,
          default: d1,
        },
        E::PatternOptional {
          name: n2,
          head: h2,
          default: d2,
        },
      ) => {
        self.same(n1, n2)
          && self.same_opt(h1.as_deref(), h2.as_deref())
          && match (d1, d2) {
            (Some(d1), Some(d2)) => self.same_expr(d1, d2),
            (None, None) => true,
            _ => false,
          }
      }
      (
        E::PatternTest {
          name: n1,
          head: h1,
          blank_type: t1,
          test: x1,
        },
        E::PatternTest {
          name: n2,
          head: h2,
          blank_type: t2,
          test: x2,
        },
      ) => {
        t1 == t2
          && self.same(n1, n2)
          && self.same_opt(h1.as_deref(), h2.as_deref())
          && self.same_expr(x1, x2)
      }
      // Images and rendered graphics hold no pattern variables.
      (E::Image { .. }, E::Image { .. })
      | (E::Graphics { .. }, E::Graphics { .. }) => {
        expr_to_string(x) == expr_to_string(y)
      }
      _ => false,
    }
  }
}

/// Whether a stored per-parameter condition marks a genuine literal-argument
/// definition (e.g. `f[0]`, stored as `param === value`). The synthetic
/// `Length[_lp] === N` guard emitted for list patterns also uses `SameQ` but
/// is NOT a literal-argument marker, so it is excluded — otherwise an
/// all-blank list rule like `f[{a_, b_}]` would be treated as a literal
/// definition and wrongly jump ahead of more specific overloads.
/// The literal arguments of a rule whose every condition is a literal-argument
/// SameQ (`f[3, a] := …` lowers to `_dv0 === 3`, `_dv1 === a`), or `None` when
/// the rule has a pattern argument or a guard.
pub(crate) fn literal_rule_args(
  params: &[String],
  conditions: &[Option<Expr>],
) -> Option<Vec<Expr>> {
  if conditions.is_empty() || conditions.len() != params.len() {
    return None;
  }
  conditions
    .iter()
    .map(|c| match c {
      Some(c @ Expr::Comparison { operands, .. })
        if operands.len() == 2 && condition_is_literal_arg(params, c) =>
      {
        Some(operands[1].clone())
      }
      _ => None,
    })
    .collect()
}

/// Drop the `Set` value stored for `func[args…]` (kept in `MEMO_VALUES`), so
/// that a later `func[args…] := …` for the same literal left-hand side
/// replaces it, as one definition replaces another in Wolfram.
fn forget_memo_value(func_name: &str, args: &[Expr]) {
  crate::MEMO_VALUES.with(|m| {
    let mut map = m.borrow_mut();
    if let Some(cache) = map.get_mut(func_name) {
      cache.remove(&crate::definition_memo_key(args));
    }
  });
}

pub(crate) fn condition_is_literal_arg(params: &[String], c: &Expr) -> bool {
  let Expr::Comparison {
    operators,
    operands,
  } = c
  else {
    return false;
  };
  // A literal-argument condition compares one of the rule's own parameter
  // slots against the value it has to be (`_dv0 === 3`, from `f[3] := …`).
  // A `/;` guard that happens to be a `===` — `f[F_[u_]] := … /; F ===
  // Condition`, how Rubi writes most of its rule rewriters — talks about a
  // pattern variable, not a slot, and must not be mistaken for one: a
  // literal-argument rule is hoisted to the front of the DownValues, which
  // would silently reorder rules whose order the package depends on.
  let names_a_slot = matches!(
    operands.first(),
    Some(Expr::Identifier(name)) if params.iter().any(|p| p == name)
  );
  names_a_slot && operators.iter().any(|op| matches!(op, ComparisonOp::SameQ))
}

/// Compute a specificity score for a pattern rule based on its conditions,
/// blank types, and head constraints. Lower score = more specific = should be
/// tried first. Ordering: literal (SameQ) > head-constrained Blank > Blank >
/// BlankSequence > BlankNullSequence.
///
/// `body` is the rule's RHS; a whole-rule `/;` guard (stored as a
/// `Condition[body, test]` wrapper) makes the rule more specific, matching
/// Wolfram, where a guarded rule like `f[n_Integer, _] := 0 /; n < 0` is tried
/// before an unguarded but otherwise-more-specific rule like
/// `f[n_Integer, r_Integer] := …`.
fn pattern_specificity_score(
  params: &[String],
  blank_types: &[u8],
  heads: &[Option<String>],
  conditions: &[Option<Expr>],
  body: &Expr,
) -> u32 {
  // Literal-argument definitions (e.g. `f[0]`) are most specific. One
  // literal among blanks (`f[l_, None, o___]`) only counts as one more
  // constraint below, or it would tie with `f[{}, None, o___]` and leave
  // the order to the definitions'.
  if has_only_literals(params, conditions) {
    return 0;
  }
  // Use the maximum blank_type as primary score (higher = less specific),
  // counting the blanks nested inside structural argument patterns too:
  // `f[{x_, y__}]` is more general than `f[{x_, y_, z_}]`, as in Wolfram.
  fn nested_max_blank(e: &Expr) -> u8 {
    let own = match e {
      Expr::Pattern { blank_type, .. } => *blank_type,
      Expr::FunctionCall { name, .. } if name == "BlankSequence" => 2,
      Expr::FunctionCall { name, .. } if name == "BlankNullSequence" => 3,
      // A list pattern with a sequence element (`{x_, y__}`) is stored as
      // a minimum length, `Length[_lp] >= n`.
      Expr::Comparison {
        operands,
        operators,
      } if operators.first()
        == Some(&crate::syntax::ComparisonOp::GreaterEqual)
        && matches!(operands.first(),
          Some(Expr::FunctionCall { name, .. }) if name == "Length") =>
      {
        // `{___}` takes any list, `{__}` leaves out the empty one.
        if matches!(operands.get(1), Some(Expr::Integer(0))) {
          3
        } else {
          2
        }
      }
      _ => 0,
    };
    let nested = crate::syntax::expr_children(e)
      .into_iter()
      .map(nested_max_blank)
      .fold(own, u8::max);
    // What follows the first entries of a list (`y___` in `{x_, y___}`):
    // the length of the list already tells how general the pattern is.
    let is_list_rest = matches!(e, Expr::FunctionCall { name, args }
      if name == "MatchQ"
        && matches!(args.first(), Some(Expr::FunctionCall { name, .. })
          if name == "Drop"));
    if is_list_rest { nested.min(2) } else { nested }
  }
  // A slot holding a structure (`{a, ___}`, `g[x_]`) is more specific than
  // a plain blank in that slot however general the blanks inside it are:
  // `f[{a, ___}]` is tried before `f[_]`, as in Wolfram. So a structured
  // slot ranks below a plain `Blank` (`3 * nested < 10`), and its nested
  // blanks only order structured slots among themselves.
  let slot_level = (0..blank_types.len())
    .map(|i| {
      let nested = conditions
        .get(i)
        .and_then(Option::as_ref)
        .map_or(0, nested_max_blank) as u32;
      let structured = params
        .get(i)
        .is_some_and(|p| p.starts_with("_lp") || p.starts_with("__sp"));
      if structured {
        nested * 3
      } else {
        (blank_types[i] as u32).max(nested) * 10
      }
    })
    .max();
  // Conditions past the slots are whole-rule guards.
  let guard_level = conditions
    .iter()
    .skip(blank_types.len())
    .flatten()
    .map(nested_max_blank)
    .max()
    .unwrap_or(0) as u32
    * 10;
  let level = slot_level.unwrap_or(10).max(guard_level);
  // Head constraints make a pattern more specific (subtract 1 for each)
  let head_bonus = heads.iter().filter(|h| h.is_some()).count() as u32;
  // Each stored constraint clause makes the rule more specific. A plain guard
  // or `PatternTest` slot counts once; a list pattern bundles several real
  // constraints (per-element `MatchQ[Part[_lp, i], …]` guards + any `/;`
  // guard) into one `And[…]` slot, so we count the meaningful clauses inside
  // it — the synthetic `Length[_lp] === N` check does not count. This makes a
  // `{0, x_}` rule more specific than an all-blank `{a_, b_}` rule regardless
  // of definition order, matching Wolfram.
  let cond_bonus: u32 = conditions
    .iter()
    .flatten()
    .map(count_specificity_clauses)
    .sum();
  // A whole-rule `/;` guard left on the body (non-list rules) adds specificity.
  let rule_cond_bonus = u32::from(body_has_condition(body));
  // A slot repeating a name bound elsewhere on the left-hand side
  // (`a[{v1_List, v2_List}, v2_]`) is constrained like a headed one: it is
  // not less specific than `a[{v1_List, v2_List}, v3_List]`, so the
  // definitions keep their order, as in wolframscript.
  let structural_names: Vec<String> = conditions
    .iter()
    .flatten()
    .flat_map(crate::evaluator::scoping::pattern_variable_names)
    .collect();
  let repeat_bonus = params
    .iter()
    .enumerate()
    .filter(|(i, p)| {
      heads.get(*i).is_some_and(Option::is_none)
        && crate::evaluator::pattern_matching::is_named_pattern_param(p)
        && (structural_names.contains(p)
          || params.iter().filter(|q| q == p).count() > 1)
    })
    .count() as u32;
  // Score: higher blank_type dominates, head/condition constraints reduce score
  // So does a structure in one slot beside plain blanks in others.
  let structure_bonus = if level >= 10 {
    params
      .iter()
      .zip(conditions)
      .filter(|(p, c)| {
        p.starts_with("_lp")
          && c
            .as_ref()
            .is_some_and(|c| count_specificity_clauses(c) == 0)
      })
      .count() as u32
  } else {
    0
  };
  level.saturating_sub(
    head_bonus + cond_bonus + rule_cond_bonus + repeat_bonus + structure_bonus,
  )
}

/// Whether every argument of a rule is a literal (`f[0, "a"]`).
fn has_only_literals(params: &[String], conditions: &[Option<Expr>]) -> bool {
  !conditions.is_empty()
    && conditions.iter().all(|c| {
      c.as_ref()
        .is_some_and(|c| condition_is_literal_arg(params, c))
    })
}

/// Whether a rule carries a user-written `/;` guard, as opposed to only the
/// synthetic conditions the definition reader derives from its arguments
/// (literal `SameQ` checks, list-destructuring `MatchQ`/`Length` tests and
/// `__StructuralPattern__` markers).
fn has_explicit_guard(
  params: &[String],
  conditions: &[Option<Expr>],
  body: &Expr,
) -> bool {
  body_has_condition(body)
    || conditions.iter().enumerate().any(|(i, c)| {
      c.as_ref().is_some_and(|c| {
        !params.get(i).is_some_and(|p| p.starts_with("_lp"))
          && !condition_is_literal_arg(params, c)
          && !matches!(c, Expr::FunctionCall { name, .. }
            if name == "__StructuralPattern__")
      })
    })
}

/// Whether two guard expressions are the same expression, node for node.
/// Both come from the same reader, so a difference in representation is a
/// difference in the guard; unlike `expr_equal` this never renders the
/// operands to text, which matters when it runs for every pair of Rubi's
/// seven thousand rules.
fn guards_equal(a: &Expr, b: &Expr) -> bool {
  let all = |xs: &[Expr], ys: &[Expr]| {
    xs.len() == ys.len()
      && xs.iter().zip(ys.iter()).all(|(x, y)| guards_equal(x, y))
  };
  match (a, b) {
    (Expr::Integer(x), Expr::Integer(y)) => x == y,
    (Expr::BigInteger(x), Expr::BigInteger(y)) => x == y,
    (Expr::Real(x), Expr::Real(y)) => x == y,
    (Expr::String(x), Expr::String(y)) => x == y,
    (Expr::Identifier(x), Expr::Identifier(y)) => x == y,
    (Expr::Constant(x), Expr::Constant(y)) => x == y,
    (Expr::Slot(x), Expr::Slot(y)) => x == y,
    (Expr::List(xs), Expr::List(ys)) => all(xs, ys),
    (
      Expr::FunctionCall { name: n1, args: a1 },
      Expr::FunctionCall { name: n2, args: a2 },
    ) => n1 == n2 && all(a1, a2),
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
    ) => o1 == o2 && guards_equal(l1, l2) && guards_equal(r1, r2),
    (
      Expr::UnaryOp {
        op: o1,
        operand: x1,
      },
      Expr::UnaryOp {
        op: o2,
        operand: x2,
      },
    ) => o1 == o2 && guards_equal(x1, x2),
    (
      Expr::Comparison {
        operands: x1,
        operators: p1,
      },
      Expr::Comparison {
        operands: x2,
        operators: p2,
      },
    ) => p1 == p2 && all(x1, x2),
    (
      Expr::CurriedCall { func: f1, args: a1 },
      Expr::CurriedCall { func: f2, args: a2 },
    ) => guards_equal(f1, f2) && all(a1, a2),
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
    (
      Expr::PatternOptional {
        name: n1,
        head: h1,
        default: d1,
      },
      Expr::PatternOptional {
        name: n2,
        head: h2,
        default: d2,
      },
    ) => {
      n1 == n2
        && h1 == h2
        && match (d1, d2) {
          (Some(x), Some(y)) => guards_equal(x, y),
          (None, None) => true,
          _ => false,
        }
    }
    (
      Expr::PatternTest {
        name: n1,
        head: h1,
        blank_type: b1,
        test: t1,
      },
      Expr::PatternTest {
        name: n2,
        head: h2,
        blank_type: b2,
        test: t2,
      },
    ) => n1 == n2 && h1 == h2 && b1 == b2 && guards_equal(t1, t2),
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
    ) => guards_equal(p1, p2) && guards_equal(r1, r2),
    (Expr::Function { body: b1 }, Expr::Function { body: b2 }) => {
      guards_equal(b1, b2)
    }
    _ => false,
  }
}

/// Whether `slot_patterns` can rebuild a rule's argument patterns: it
/// cannot for list-destructuring and option-pattern slots.
pub(crate) fn slots_reconstructible(params: &[String]) -> bool {
  !params
    .iter()
    .any(|p| p.starts_with("_lp") || p.starts_with("__opts"))
}

/// The argument patterns of a stored rule, rebuilt from its slots: a
/// structural slot carries its pattern in a `__StructuralPattern__` marker, a
/// literal slot its value in a `SameQ` guard, and a plain slot is a blank
/// with its head, blank type and default. `None` for the slot kinds whose
/// constraints are not reconstructible here (list destructuring, option
/// patterns).
fn slot_patterns(
  params: &[String],
  heads: &[Option<String>],
  blank_types: &[u8],
  conditions: &[Option<Expr>],
  defaults: &[Option<Expr>],
) -> Option<Vec<Expr>> {
  let mut out = Vec::with_capacity(heads.len());
  for i in 0..heads.len() {
    let name = params.get(i)?;
    if name.is_empty() {
      continue; // a guard-only slot
    }
    if name.starts_with("_lp") || name.starts_with("__opts") {
      return None;
    }
    let cond = conditions.get(i).and_then(|c| c.as_ref());
    if let Some(Expr::FunctionCall { name: cn, args }) = cond
      && cn == "__StructuralPattern__"
      && args.len() == 2
    {
      out.push(args[1].clone());
      continue;
    }
    if (name.starts_with("_dv") || name.starts_with("_up"))
      && let Some(Expr::Comparison {
        operands,
        operators,
      }) = cond
      && operands.len() == 2
      && matches!(operators.as_slice(), [ComparisonOp::SameQ])
    {
      out.push(operands[1].clone());
      continue;
    }
    // An anonymous blank is stored under a made-up name.
    let name = if name.starts_with(ANONYMOUS_BLANK) {
      String::new()
    } else {
      name.clone()
    };
    let head = heads.get(i).cloned().flatten();
    let blank_type = blank_types.get(i).copied().unwrap_or(1);
    out.push(match defaults.get(i).and_then(|d| d.as_ref()) {
      Some(default) => Expr::PatternOptional {
        name: name.clone(),
        head,
        default: Some(Box::new(default.clone())),
      },
      None => Expr::Pattern {
        name: name.clone(),
        head,
        blank_type,
      },
    });
  }
  Some(out)
}

/// Whether the rule with argument patterns `a` matches a strict subset of what
/// the rule with patterns `b` matches: `b` matches `a`'s patterns with their
/// variables frozen, and `a` does not match `b`'s the same way.
/// `Some(false)` when they are equivalent, `None` when `b` does not cover
/// `a` at all.
fn structural_subsumes(a: &[Expr], b: &[Expr]) -> Option<bool> {
  let covers = |wide: &[Expr], narrow: &[Expr]| {
    let wide = call(
      "Woxi`RuleShape",
      wide.iter().map(accept_frozen).collect::<Vec<_>>(),
    );
    frozen_instances(narrow).is_some_and(|instances| {
      instances.into_iter().all(|instance| {
        crate::evaluator::pattern_matching::match_pattern(
          &call("Woxi`RuleShape", instance),
          &wide,
        )
        .is_some()
      })
    })
  };
  covers(b, a).then(|| !covers(a, b))
}

/// Argument lists that stand for all those which `patterns` match: one with
/// the variables frozen (see [`freeze`]), or several of different length if
/// sequence blanks and optional arguments are among them. `None` if no such
/// lists can be told, as for `x_..`.
fn frozen_instances(patterns: &[Expr]) -> Option<Vec<Vec<Expr>>> {
  let mut instances = match freeze_patterns(patterns) {
    Some(frozen) => vec![frozen],
    None => (0..=2)
      .map(|extra| freeze_sequences(patterns, extra))
      .collect::<Option<_>>()?,
  };
  let required: Vec<Expr> = patterns
    .iter()
    .filter(|p| {
      !matches!(p, Expr::PatternOptional { .. })
        && crate::evaluator::pattern_matching::optional_call_parts(p).is_none()
    })
    .cloned()
    .collect();
  if required.len() < patterns.len() {
    instances.extend(frozen_instances(&required)?);
  }
  Some(instances)
}

/// The patterns frozen as in [`freeze_patterns`], with every sequence blank
/// standing for `extra` more arguments than it needs (for `extra` = 1, `y__`
/// becomes `y1, y2` and `y___` becomes `y1`).
fn freeze_sequences(patterns: &[Expr], extra: usize) -> Option<Vec<Expr>> {
  fn splice(items: &[Expr]) -> Vec<Expr> {
    items
      .iter()
      .flat_map(|item| match item {
        Expr::FunctionCall { name, args } if name == "Sequence" => splice(args),
        Expr::FunctionCall { name, args } => vec![call(name, splice(args))],
        Expr::List(items) => vec![Expr::List(splice(items).into())],
        _ => vec![item.clone()],
      })
      .collect()
  }
  let unnamed = Cell::new(0usize);
  let single_blanks =
    |name: &str, head: Option<String>, blank_type: u8, test: Option<&Expr>| {
      let base = if name.is_empty() {
        unnamed.set(unnamed.get() + 1);
        format!("seq{}", unnamed.get())
      } else {
        name.to_string()
      };
      let needed = usize::from(blank_type == 2);
      let blank = |i: usize| match test {
        Some(test) => Expr::PatternTest {
          name: format!("{base}{i}"),
          head: head.clone(),
          blank_type: 1,
          test: Box::new(test.clone()),
        },
        None => Expr::Pattern {
          name: format!("{base}{i}"),
          head: head.clone(),
          blank_type: 1,
        },
      };
      Some(call("Sequence", (1..=needed + extra).map(blank).collect()))
    };
  // `BlankSequence[h]` and `BlankNullSequence[h]` written as calls.
  let called = |e: &Expr| match e {
    Expr::FunctionCall { name, args } => {
      let blank_type = match name.as_str() {
        "BlankSequence" => 2,
        "BlankNullSequence" => 3,
        _ => return None,
      };
      match &args[..] {
        [Expr::Identifier(head)] => Some((Some(head.clone()), blank_type)),
        _ => Some((None, blank_type)),
      }
    }
    _ => None,
  };
  let expanded: Vec<Expr> = patterns
    .iter()
    .map(|p| {
      crate::functions::string_ast::map_expr_tree(
        p,
        &|node: &Expr| match node {
          Expr::Pattern {
            name,
            head,
            blank_type,
          } if *blank_type > 1 => {
            single_blanks(name, head.clone(), *blank_type, None)
          }
          Expr::PatternTest {
            name,
            head,
            blank_type,
            test,
          } if *blank_type > 1 => {
            single_blanks(name, head.clone(), *blank_type, Some(test))
          }
          Expr::FunctionCall { name, args }
            if name == "Pattern" && args.len() == 2 =>
          {
            let Expr::Identifier(name) = &args[0] else {
              return None;
            };
            let (head, blank_type) = called(&args[1])?;
            single_blanks(name, head, blank_type, None)
          }
          _ => {
            let (head, blank_type) = called(node)?;
            single_blanks("", head, blank_type, None)
          }
        },
      )
    })
    .collect();
  freeze_patterns(&splice(&expanded))
}

/// The patterns with every pattern variable replaced by an expression of its
/// own that stands for anything the variable matches, so that another pattern
/// can be matched against them. A sequence blank stands for any number of
/// arguments, which one expression cannot represent, so such patterns are not
/// frozen.
fn freeze_patterns(patterns: &[Expr]) -> Option<Vec<Expr>> {
  let unnamed = Cell::new(0usize);
  patterns.iter().map(|p| freeze(p, &unnamed)).collect()
}

/// What precedes the head of a frozen `x_h`: `_h` matches an expression with
/// this head, but no pattern like `h[___]` does.
pub(crate) const FROZEN_HEAD: &str = "Woxi`FrozenHead`";

/// The frozen form of `pattern`. `x_` becomes `Woxi`Frozen[x]`, `x_h` becomes
/// `Woxi`FrozenHead`h[x]`, and the tests of `x_h?t` follow as in `h[x, t]`, where
/// [`accept_frozen`] looks for them. Only `x_Symbol` is a symbol. The same
/// variable freezes to the same expression, so a pattern that repeats it
/// (`x_` twice in `(c_.+d_.*x_)^m_ sin[e_.+f_.*x_]`) can still be matched by
/// another that repeats it too.
fn freeze(pattern: &Expr, unnamed: &Cell<usize>) -> Option<Expr> {
  let unsound = Cell::new(false);
  let nested = |inner: &Expr| {
    let frozen = freeze(inner, unnamed);
    unsound.set(unsound.get() || frozen.is_none());
    frozen
  };
  let variable =
    |name: &str, head: Option<&str>, blank_type: u8, test: Option<&Expr>| {
      unsound.set(unsound.get() || blank_type > 1);
      let symbol = if name.is_empty() {
        unnamed.set(unnamed.get() + 1);
        format!("Woxi`Frozen`blank{}", unnamed.get())
      } else {
        format!("Woxi`Frozen`{name}")
      };
      let symbol = Expr::Identifier(symbol);
      if head == Some("Symbol") {
        return Some(symbol);
      }
      let mut parts = vec![symbol];
      parts.extend(test.cloned());
      Some(match head {
        Some(head) => call(&format!("{FROZEN_HEAD}{head}"), parts),
        None => call("Woxi`Frozen", parts),
      })
    };
  let blank_head = |args: &[Expr]| match args {
    [Expr::Identifier(head)] => Some(head.clone()),
    _ => None,
  };
  let frozen =
    crate::functions::string_ast::map_expr_tree(pattern, &|node: &Expr| {
      match node {
        Expr::Pattern {
          name,
          head,
          blank_type,
        } => variable(name, head.as_deref(), *blank_type, None),
        Expr::PatternOptional { name, head, .. } => {
          variable(name, head.as_deref(), 1, None)
        }
        Expr::PatternTest {
          name,
          head,
          blank_type,
          test,
        } => variable(name, head.as_deref(), *blank_type, Some(test)),
        Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
          ("Pattern", [Expr::Identifier(name), inner]) => match inner {
            Expr::Pattern {
              name: inner_name,
              head,
              blank_type,
            } if inner_name.is_empty() => {
              variable(name, head.as_deref(), *blank_type, None)
            }
            Expr::FunctionCall { name: blank, args } if blank == "Blank" => {
              variable(name, blank_head(args).as_deref(), 1, None)
            }
            _ => nested(inner),
          },
          ("Blank", _) => variable("", blank_head(args).as_deref(), 1, None),
          ("Optional", [inner, ..]) => nested(inner),
          // What passes a condition is among what the pattern matches.
          ("Condition", [inner, _]) => nested(inner),
          ("PatternTest", [inner, test]) => match nested(inner)? {
            Expr::FunctionCall { ref name, ref args }
              if matches!(args.first(), Some(Expr::Identifier(x))
              if x.starts_with("Woxi`Frozen`")) =>
            {
              let mut parts = args.to_vec();
              parts.push(test.clone());
              Some(call(name, parts))
            }
            untested => Some(untested),
          },
          ("BlankSequence" | "BlankNullSequence", _) => {
            unsound.set(true);
            None
          }
          _ => None,
        },
        _ => None,
      }
    });
  (!unsound.get()).then_some(frozen)
}

/// The pattern with its tests changed to pass also on a frozen variable that
/// is under the same test, see [`freeze`].
fn accept_frozen(pattern: &Expr) -> Expr {
  let widened = |test: &Expr| Expr::Function {
    body: Box::new(call(
      "Or",
      vec![
        call(
          "MemberQ",
          vec![Expr::Slot(1), call("Verbatim", vec![test.clone()])],
        ),
        Expr::CurriedCall {
          func: Box::new(test.clone()),
          args: vec![Expr::Slot(1)],
        },
      ],
    )),
  };
  crate::functions::string_ast::map_expr_tree(
    pattern,
    &|node: &Expr| match node {
      Expr::PatternTest {
        name,
        head,
        blank_type,
        test,
      } => Some(Expr::PatternTest {
        name: name.clone(),
        head: head.clone(),
        blank_type: *blank_type,
        test: Box::new(widened(test)),
      }),
      Expr::FunctionCall { name, args }
        if name == "PatternTest" && args.len() == 2 =>
      {
        Some(call(
          "PatternTest",
          vec![accept_frozen(&args[0]), widened(&args[1])],
        ))
      }
      _ => None,
    },
  )
}

/// Split a rule's stored arrays into its argument positions (head + blank type)
/// and its guard expressions, for partial-order comparison. Appended guard-only
/// slots (empty param name, line ~2149) contribute a guard but not a position;
/// a real position whose condition slot holds a `/;` guard contributes both a
/// position and a guard. `__StructuralPattern__` markers are structural, not
/// guards. The `/;` conditions of the body also contribute guards.
pub(crate) fn rule_positions_and_guards<'a>(
  params: &[String],
  heads: &'a [Option<String>],
  blank_types: &[u8],
  conditions: &'a [Option<Expr>],
  defaults: &[Option<Expr>],
  body: &'a Expr,
) -> (Vec<RulePosition<'a>>, Vec<&'a Expr>) {
  let mut positions = Vec::new();
  let mut guards = Vec::new();
  for i in 0..heads.len() {
    let cond = conditions.get(i).and_then(|c| c.as_ref());
    let is_guard_slot =
      params.get(i).is_some_and(std::string::String::is_empty);
    if is_guard_slot {
      if let Some(c) = cond {
        guards.push(c);
      }
      continue;
    }
    let is_optional = defaults.get(i).is_some_and(std::option::Option::is_some);
    positions.push((heads[i].as_ref(), blank_types[i], is_optional));
    if let Some(c) = cond {
      let is_structural_marker = matches!(
        c,
        Expr::FunctionCall { name, .. } if name == "__StructuralPattern__"
      );
      if !is_structural_marker {
        guards.push(c);
      }
    }
  }
  // A whole-rule `/;` guard sits in a condition slot past the last position.
  for cond in conditions.iter().skip(heads.len()).flatten() {
    guards.push(cond);
  }
  guards.extend(body_guards(body).into_iter().map(|(_, test)| test));
  (positions, guards)
}

/// One argument position of a rule: its head, its blank type and whether it
/// has a default.
type RulePosition<'a> = (Option<&'a String>, u8, bool);

/// Whether every argument list that the positions `a` accept is also accepted
/// by the positions `b`, by number and heads of the arguments: each position
/// of `a` has to be taken by one of `b`, in order. A bare `f[x_]` is covered
/// by `f[x_, y_:0]` and by `f[x__]`, which accept more arguments too.
fn positions_cover(b: &[RulePosition], a: &[RulePosition]) -> bool {
  // The fewest arguments a position stands for, and whether more than one.
  let fewest = |&(_, blank_type, optional): &RulePosition| {
    usize::from(!optional && blank_type < 3)
  };
  let is_sequence = |&(_, blank_type, _): &RulePosition| blank_type > 1;
  let Some((wide, b_rest)) = b.split_first() else {
    return a.is_empty();
  };
  let head_covers =
    |narrow: &RulePosition| wide.0.is_none() || wide.0 == narrow.0;
  if is_sequence(wide) {
    let mut taken_at_least = 0;
    for taken in 0..=a.len() {
      if taken > 0 {
        let narrow = &a[taken - 1];
        if !head_covers(narrow) {
          return false;
        }
        taken_at_least += fewest(narrow);
      }
      if taken_at_least >= fewest(wide) && positions_cover(b_rest, &a[taken..])
      {
        return true;
      }
    }
    return false;
  }
  if let Some((narrow, a_rest)) = a.split_first()
    && !is_sequence(narrow)
    && fewest(narrow) >= fewest(wide)
    && head_covers(narrow)
    && positions_cover(b_rest, a_rest)
  {
    return true;
  }
  fewest(wide) == 0 && positions_cover(b_rest, a)
}

/// Whether some constraints of a rule are opaque conditions: those of a
/// list-destructuring (`_lp`) or a structural (`__sp`) parameter.
pub(crate) fn is_structurally_stored(
  params: &[String],
  conds: &[Option<Expr>],
) -> bool {
  params
    .iter()
    .any(|p| p.starts_with("_lp") || p.starts_with("__sp"))
    || conds.iter().flatten().any(|c| {
      matches!(c, Expr::FunctionCall { name, .. } if name == "__StructuralPattern__")
    })
}

/// Partial order on rules: returns true when rule `a`'s match set is a strict
/// subset of rule `b`'s, i.e. `a` is strictly more specific and must be tried
/// before `b`. Returns false when the two rules are incomparable (neither match
/// set contains the other), in which case the caller preserves definition
/// order — matching Wolfram, where e.g. `f[n_Integer, _] := 0 /; n < 0` and
/// `f[n_Integer, r_Integer] := …` are incomparable (a guarded but structurally
/// looser rule vs an unguarded but structurally tighter one) and fire in the
/// order they were entered.
#[allow(clippy::too_many_arguments)]
pub fn rule_dominates(
  a_params: &[String],
  a_heads: &[Option<String>],
  a_bt: &[u8],
  a_conds: &[Option<Expr>],
  a_defaults: &[Option<Expr>],
  a_body: &Expr,
  b_params: &[String],
  b_heads: &[Option<String>],
  b_bt: &[u8],
  b_conds: &[Option<Expr>],
  b_defaults: &[Option<Expr>],
  b_body: &Expr,
) -> bool {
  // Some patterns encode their constraints as opaque conditions the
  // position/guard split below cannot compare structurally:
  //   * list-destructuring patterns (`f[{a_, b_}]`) → `MatchQ`/`Length`
  //     conditions on a single `_lp` param;
  //   * nested structural patterns (`f[g[x_]]`) → a `__StructuralPattern__`
  //     marker condition on a `__sp` param.
  // For those, fall back to the linear specificity score (`score(a) < score(b)`
  // ⇔ `a` is more specific), preserving their established ordering.
  let has_guard =
    |gs: &[&Expr], g: &Expr| gs.iter().any(|h| guards_equal(h, g));
  let (a_pos, a_guards) = rule_positions_and_guards(
    a_params, a_heads, a_bt, a_conds, a_defaults, a_body,
  );
  let (b_pos, b_guards) = rule_positions_and_guards(
    b_params, b_heads, b_bt, b_conds, b_defaults, b_body,
  );
  if is_structurally_stored(a_params, a_conds)
    || is_structurally_stored(b_params, b_conds)
  {
    // A nested structural pattern (`f[g[x_]]`, most of Rubi's 7000 rules)
    // is compared the way the language does it: `a` is more specific than
    // `b` when `b`'s pattern matches `a`'s with `a`'s variables frozen and
    // not the other way round, and `a` keeps every guard `b` has. Two rules
    // this cannot relate — and every pair whose guards differ — stay in
    // definition order. Only list-destructuring rules, whose constraints
    // live in opaque `MatchQ` conditions, still fall back to the linear
    // specificity score.
    if slots_reconstructible(a_params) && slots_reconstructible(b_params) {
      // Guards are compared first: they differ between most pairs of
      // rules, and rebuilding the patterns is what costs.
      if b_guards.iter().any(|g| !has_guard(&a_guards, g)) {
        return false;
      }
      let a_extra_guard = a_guards.iter().any(|g| !has_guard(&b_guards, g));
      let (Some(a_args), Some(b_args)) = (
        slot_patterns(a_params, a_heads, a_bt, a_conds, a_defaults),
        slot_patterns(b_params, b_heads, b_bt, b_conds, b_defaults),
      ) else {
        return false;
      };
      return match structural_subsumes(&a_args, &b_args) {
        Some(strictly) => strictly || a_extra_guard,
        None => false,
      };
    }
    // A `/;` guard on `b` that `a` lacks means `a` accepts inputs `b`
    // rejects, so `a` cannot be the more specific rule whatever its blanks
    // score — the guarded rule keeps its place ahead of it.
    if has_explicit_guard(b_params, b_conds, b_body)
      && !has_explicit_guard(a_params, a_conds, a_body)
    {
      return false;
    }
    let a_score =
      pattern_specificity_score(a_params, a_bt, a_heads, a_conds, a_body);
    // Definitions for different numbers of arguments have nothing in common;
    // only one without any pattern still goes ahead.
    let fixed = |bt: &[u8], defaults: &[Option<Expr>]| {
      bt.iter().all(|b| *b <= 1) && defaults.iter().all(Option::is_none)
    };
    if !has_only_literals(a_params, a_conds)
      && a_params.len() != b_params.len()
      && fixed(a_bt, a_defaults)
      && fixed(b_bt, b_defaults)
    {
      return false;
    }
    return a_score
      < pattern_specificity_score(b_params, b_bt, b_heads, b_conds, b_body);
  }
  if !positions_cover(&b_pos, &a_pos) {
    return false;
  }
  let mut strictly_tighter = !positions_cover(&a_pos, &b_pos);
  // Repeated pattern variables are an equality constraint between positions,
  // so a non-linear rule (`f[i_, i_]`) matches a strict subset of the linear
  // rule with the same shape (`f[j_, k_]`) and must be tried first. Every pair
  // `b` forces equal, `a` must force equal too.
  let a_pairs =
    crate::evaluator::pattern_matching::repeated_param_pairs(a_params);
  let b_pairs =
    crate::evaluator::pattern_matching::repeated_param_pairs(b_params);
  for pair in &b_pairs {
    if !a_pairs.contains(pair) {
      return false;
    }
  }
  if a_pairs.iter().any(|p| !b_pairs.contains(p)) {
    strictly_tighter = true;
  }
  // Every guard of `b` must also guard `a`, else `a` accepts inputs `b` rejects.
  // Compare guards by their string form (Expr has no PartialEq).
  let a_guard_strs: Vec<String> =
    a_guards.iter().map(|g| expr_to_string(g)).collect();
  let b_guard_strs: Vec<String> =
    b_guards.iter().map(|g| expr_to_string(g)).collect();
  for g in &b_guard_strs {
    if !a_guard_strs.contains(g) {
      return false;
    }
  }
  let a_has_extra_guard =
    a_guard_strs.iter().any(|g| !b_guard_strs.contains(g));
  // Strict subset only: identical rules don't dominate, so order is preserved.
  strictly_tighter || a_has_extra_guard
}

/// Count the meaningful constraint clauses inside a stored condition, recursing
/// through `And[…]`. The synthetic `Length[_lp] === N` length check emitted for
/// list patterns is structural, not a specificity constraint, so it is
/// excluded; everything else (element `MatchQ` guards, `/;` guard expressions,
/// `PatternTest` checks) counts once.
fn count_specificity_clauses(c: &Expr) -> u32 {
  match c {
    Expr::FunctionCall { name, args } if name == "And" => {
      args.iter().map(count_specificity_clauses).sum()
    }
    // A list-element `MatchQ[Part[_lp, i], pat]` guard only adds specificity
    // when `pat` actually constrains (literal / head / nested); a bare-blank
    // guard is always True and is emitted purely to preserve the name.
    // The trailing sequence's `MatchQ[Drop[_lp, k], {pat}]` constrains
    // exactly when `pat` does.
    Expr::FunctionCall { name, args }
      if name == "MatchQ"
        && args.len() == 2
        && matches!(&args[0], Expr::FunctionCall { name: d, .. } if d == "Drop")
        && matches!(&args[1], Expr::List(items) if items.len() == 1) =>
    {
      let Expr::List(items) = &args[1] else {
        unreachable!()
      };
      u32::from(element_needs_match_check(&items[0]))
    }
    Expr::FunctionCall { name, args }
      if name == "MatchQ" && args.len() == 2 =>
    {
      u32::from(element_needs_match_check(&args[1]))
    }
    Expr::Comparison {
      operators,
      operands,
    } if operators.iter().any(|op| matches!(op, ComparisonOp::SameQ))
      && matches!(
        operands.first(),
        Some(Expr::FunctionCall { name, .. }) if name == "Length"
      ) =>
    {
      // The empty list `{}` is a literal: its length check is all the
      // constraint there is. For a list with elements the elements' own
      // checks count instead.
      u32::from(matches!(operands.get(1), Some(Expr::Integer(0))))
    }
    // `{_, __}` asks for one entry more than `{__}`.
    Expr::Comparison {
      operators,
      operands,
    } if operators.first() == Some(&ComparisonOp::GreaterEqual)
      && matches!(
        operands.first(),
        Some(Expr::FunctionCall { name, .. }) if name == "Length"
      ) =>
    {
      match operands.get(1) {
        Some(Expr::Integer(n)) if *n > 1 => (*n - 1).min(3) as u32,
        _ => 0,
      }
    }
    // A nested structural pattern (`f[g[x_]]`) is stored as
    // `__StructuralPattern__[param, patternAST]`. Score it by how constrained
    // the pattern AST is, so a tighter inner pattern (`g[x_Integer]`) outranks a
    // looser one (`g[x_]`). Never drop below 1, the historical flat count, so a
    // structural pattern stays more specific than a bare blank.
    Expr::FunctionCall { name, args }
      if name == "__StructuralPattern__" && args.len() == 2 =>
    {
      count_pattern_specificity(&args[1]).max(1)
    }
    _ => 1,
  }
}

/// Count the constraining features of a (structural) pattern AST: each fixed
/// head symbol, each head-typed / tested pattern node, and each literal atom
/// makes the pattern more specific. Used to rank nested structural patterns
/// (`g[x_]` vs `g[x_Integer]`) against each other.
fn count_pattern_specificity(pat: &Expr) -> u32 {
  match pat {
    // A bare blank constrains nothing; a head-typed blank constrains the head.
    Expr::Pattern { head, .. } | Expr::PatternOptional { head, .. } => {
      u32::from(head.is_some())
    }
    // `x_?test` carries a test (and possibly a head).
    Expr::PatternTest { head, .. } => 1 + u32::from(head.is_some()),
    // A fixed head symbol (`g[…]`) is itself a constraint; recurse into args.
    Expr::FunctionCall { args, .. } => {
      1 + args.iter().map(count_pattern_specificity).sum::<u32>()
    }
    Expr::BinaryOp { left, right, .. } => {
      1 + count_pattern_specificity(left) + count_pattern_specificity(right)
    }
    Expr::UnaryOp { operand, .. } => 1 + count_pattern_specificity(operand),
    Expr::List(items) => {
      1 + items.iter().map(count_pattern_specificity).sum::<u32>()
    }
    // A rule inside a pattern (`f[lhs_ :> G_[list_, u_]]`, how a package that
    // rewrites its own DownValues spells the rules it takes apart) is as
    // structured as anything else: score what is on either side of it, or a
    // deeply nested rule pattern would rank no tighter than a bare `lhs_ :> u_`.
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      1 + count_pattern_specificity(pattern)
        + count_pattern_specificity(replacement)
    }
    Expr::Comparison { operands, .. } => {
      1 + operands.iter().map(count_pattern_specificity).sum::<u32>()
    }
    // A bare blank (`_`, `__`, `___`, or a pattern placeholder) constrains
    // nothing; a concrete literal or symbol is maximally specific at that slot.
    Expr::Identifier(s) => u32::from(!s.starts_with('_')),
    _ => 1,
  }
}

/// Collect all operands for an associative binary operator (Plus, Times, Alternatives),
/// flattening nested applications of the same operator.
fn collect_binary_children(
  expr: &Expr,
  target_op: BinaryOperator,
) -> Vec<Expr> {
  match expr {
    Expr::BinaryOp { op, left, right } if *op == target_op => {
      let mut parts = collect_binary_children(left, target_op);
      parts.extend(collect_binary_children(right, target_op));
      parts
    }
    _ => vec![expr.clone()],
  }
}

/// The name of an argument slot for a blank without a name (`_`, `_h`) is
/// this followed by its position. Only a slot that merely holds a guard has
/// no name at all.
const ANONYMOUS_BLANK: &str = "_blank";

/// The name under which the `position`-th argument pattern is stored.
pub(crate) fn slot_name(pattern_name: &str, position: usize) -> String {
  if pattern_name.is_empty() {
    format!("{ANONYMOUS_BLANK}{position}")
  } else {
    pattern_name.to_string()
  }
}

/// Whether `name` is a synthetic parameter slot invented while lowering a
/// definition (list destructuring, structural patterns, options, pattern
/// tests, upvalue/downvalue placeholders) rather than a pattern variable the
/// user wrote. Synthetic names already carry their slot index, so they never
/// repeat and must never be mistaken for a repeated pattern variable.
/// How many arguments a pattern can stand for, as the blank type a
/// definition slot records: 1 for exactly one, 2 for one or more
/// (`Repeated`, a multi-element `PatternSequence`), 3 for zero or more
/// (`RepeatedNull`, `BlankNullSequence`). A named body such as
/// `r : (_Rule | _RuleDelayed)...` has to claim every argument its
/// sequence admits, not the single one a plain named slot takes.
pub fn pattern_blank_type(pattern: &Expr) -> u8 {
  match pattern {
    Expr::Pattern { blank_type, .. } | Expr::PatternTest { blank_type, .. } => {
      *blank_type
    }
    Expr::Identifier(name) if name.starts_with('_') => {
      name.chars().take_while(|c| *c == '_').count().min(3) as u8
    }
    Expr::FunctionCall { name, args } => match name.as_str() {
      "BlankSequence" => 2,
      "BlankNullSequence" | "RepeatedNull" => 3,
      // `Repeated[p, {0, n}]` admits an empty run.
      "Repeated" => match args.get(1) {
        Some(Expr::List(spec))
          if spec.len() == 2 && matches!(spec[0], Expr::Integer(0)) =>
        {
          3
        }
        _ => 2,
      },
      "PatternSequence" => match args.len() {
        0 => 3,
        1 => pattern_blank_type(&args[0]),
        _ => 2,
      },
      "Longest" | "Shortest" | "Condition" | "HoldPattern"
        if !args.is_empty() =>
      {
        pattern_blank_type(&args[0])
      }
      "Pattern" if args.len() == 2 => pattern_blank_type(&args[1]),
      "Alternatives" => args.iter().map(pattern_blank_type).max().unwrap_or(1),
      _ => 1,
    },
    _ => 1,
  }
}

fn is_synthetic_param(name: &str) -> bool {
  name.is_empty()
    || name.starts_with(ANONYMOUS_BLANK)
    || name.starts_with("_lp")
    || name.starts_with("__sp")
    || name.starts_with("__opts")
    || name.starts_with("__pt")
    || name.starts_with("_dv")
    || name.starts_with("_up")
}

/// Constrain a definition whose argument list repeats a pattern variable
/// (`f[i_, i_] := …`). Wolfram reads the repeat as a constraint — every
/// occurrence has to bind the *same* expression, so `f[1, 2]` does not match
/// `f[i_, i_]` at all — but dispatch binds parameters positionally, which on
/// its own just lets the later slot shadow the earlier one.
///
/// Rather than re-implement the equality test, the repeated slots are re-keyed
/// to synthetic `__sp…` parameters carrying a `__StructuralPattern__`
/// condition. Dispatch already runs those through the canonical pattern
/// matcher and drops the rule when the bindings it produces disagree with the
/// positional ones — which is exactly the repeated-variable check.
///
/// The first occurrence keeps the user's name, so the body still sees the
/// bound value. Must run before a body-level `/;` guard is parked in the first
/// free condition slot, since it claims the repeated slots' condition slots.
pub fn constrain_repeated_params(
  params: &mut [String],
  conditions: &mut [Option<Expr>],
  heads: &[Option<String>],
  blank_types: &[u8],
) {
  let mut seen: Vec<String> = Vec::new();
  for i in 0..params.len() {
    let name = params[i].clone();
    if is_synthetic_param(&name) {
      continue;
    }
    if !seen.contains(&name) {
      seen.push(name);
      continue;
    }
    // A repeated slot only ever holds a structural-pattern condition of its
    // own (a `?test`); reuse that pattern so the test survives, otherwise
    // rebuild the plain `name_`/`name_Head` pattern from the slot.
    let pattern = match conditions.get(i).and_then(|c| c.as_ref()) {
      Some(Expr::FunctionCall {
        name: marker,
        args: marker_args,
      }) if marker == "__StructuralPattern__" && marker_args.len() == 2 => {
        marker_args[1].clone()
      }
      _ => Expr::Pattern {
        name,
        head: heads.get(i).cloned().flatten(),
        blank_type: blank_types.get(i).copied().unwrap_or(1),
      },
    };
    let synthetic = format!("__sp{i}");
    conditions[i] = Some(call(
      "__StructuralPattern__",
      vec![Expr::Identifier(synthetic.clone()), pattern],
    ));
    params[i] = synthetic;
  }
}

/// A pattern node of a left-hand side and the key of the placeholder that
/// stands in for it. Equal nodes share one, so `x_ + x_` still adds up, but
/// `d_` and `d_.`, or `_Symbol` and `_Integer`, are told apart.
struct PatternVar {
  key: String,
  node: Expr,
}

impl PatternVar {
  fn name(&self) -> &str {
    pattern_node_name(&self.node).unwrap_or_default()
  }
}

/// The variable a blank, optional blank or blank with a test binds: `""` for
/// an anonymous one, `None` for any other expression.
fn pattern_node_name(expr: &Expr) -> Option<&str> {
  match expr {
    Expr::Pattern { name, .. }
    | Expr::PatternOptional { name, .. }
    | Expr::PatternTest { name, .. } => Some(name),
    _ => None,
  }
}

/// `expr` spelled with its pattern variables renamed in order of
/// appearance, so two left-hand sides that differ only in those names
/// (`G[t_].m[]`, `G[s_].m[]`) spell alike.
pub(crate) fn pattern_canonical_string(expr: &Expr) -> String {
  let mut renamed = expr.clone();
  let vars = collect_pattern_vars(expr);
  for (i, var) in vars.iter().enumerate() {
    renamed =
      crate::syntax::rename_symbol(&renamed, var.name(), &format!("\u{1}p{i}"));
  }
  expr_to_string(&renamed)
}

/// Whether a pattern variable of `lhs_args[i]` also appears in another
/// argument (`h[{x_, y_}, y_ | x_]`): the Part-accessor lowering of a list
/// pattern names its elements apart from the other parameters, so such a
/// list is matched structurally, where a repeated name is one variable.
fn shares_pattern_names(lhs_args: &[Expr], i: usize) -> bool {
  let own = crate::evaluator::scoping::pattern_variable_names(&lhs_args[i]);
  !own.is_empty()
    && lhs_args.iter().enumerate().any(|(j, other)| {
      j != i
        && crate::evaluator::scoping::pattern_variable_names(other)
          .iter()
          .any(|n| own.contains(n))
    })
}

fn collect_pattern_vars(expr: &Expr) -> Vec<PatternVar> {
  let mut vars = Vec::new();
  collect_pattern_vars_inner(expr, &mut vars);
  vars
}

fn collect_pattern_vars_inner(expr: &Expr, vars: &mut Vec<PatternVar>) {
  if let Some(name) = pattern_node_name(expr)
    && !vars.iter().any(|var| guards_equal(&var.node, expr))
  {
    let same_name = vars.iter().filter(|var| var.name() == name).count();
    let key = if same_name == 0 {
      name.to_string()
    } else {
      format!("{name}$${same_name}")
    };
    vars.push(PatternVar {
      key,
      node: expr.clone(),
    });
  }
  match expr {
    Expr::PatternOptional {
      default: Some(default),
      ..
    } => collect_pattern_vars_inner(default, vars),
    Expr::PatternTest { test, .. } => collect_pattern_vars_inner(test, vars),
    Expr::BinaryOp { left, right, .. } => {
      collect_pattern_vars_inner(left, vars);
      collect_pattern_vars_inner(right, vars);
    }
    Expr::UnaryOp { operand, .. } => {
      collect_pattern_vars_inner(operand, vars);
    }
    Expr::FunctionCall { args, .. } => {
      for a in args {
        collect_pattern_vars_inner(a, vars);
      }
    }
    Expr::Rule {
      pattern,
      replacement,
    }
    | Expr::RuleDelayed {
      pattern,
      replacement,
    } => {
      collect_pattern_vars_inner(pattern, vars);
      collect_pattern_vars_inner(replacement, vars);
    }
    Expr::List(items) => {
      for item in items {
        collect_pattern_vars_inner(item, vars);
      }
    }
    _ => {}
  }
}

/// Replace pattern variables with placeholder identifiers in an expression.
/// Returns the substituted expression.
fn replace_patterns_with_placeholders(
  expr: &Expr,
  vars: &[PatternVar],
) -> Expr {
  match expr {
    Expr::Pattern { .. }
    | Expr::PatternOptional { .. }
    | Expr::PatternTest { .. } => vars
      .iter()
      .find(|var| guards_equal(&var.node, expr))
      .map_or_else(
        || expr.clone(),
        |var| Expr::Identifier(format!("__patvar{}__", var.key)),
      ),
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      replace_patterns_with_placeholders(left, vars),
      replace_patterns_with_placeholders(right, vars),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(replace_patterns_with_placeholders(operand, vars)),
    },
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| replace_patterns_with_placeholders(a, vars))
        .collect(),
    },
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(
      replace_patterns_with_placeholders(pattern, vars),
      replace_patterns_with_placeholders(replacement, vars),
    ),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(
      replace_patterns_with_placeholders(pattern, vars),
      replace_patterns_with_placeholders(replacement, vars),
    ),
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| replace_patterns_with_placeholders(a, vars))
        .collect(),
    ),
    _ => expr.clone(),
  }
}

/// Replace placeholder identifiers back with the pattern nodes.
fn replace_placeholders_with_patterns(
  expr: &Expr,
  vars: &[PatternVar],
) -> Expr {
  match expr {
    Expr::Identifier(name) => name
      .strip_prefix("__patvar")
      .and_then(|s| s.strip_suffix("__"))
      .and_then(|key| vars.iter().find(|var| var.key == key))
      .map_or_else(|| expr.clone(), |var| var.node.clone()),
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      replace_placeholders_with_patterns(left, vars),
      replace_placeholders_with_patterns(right, vars),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(replace_placeholders_with_patterns(operand, vars)),
    },
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args
        .iter()
        .map(|a| replace_placeholders_with_patterns(a, vars))
        .collect(),
    },
    Expr::Rule {
      pattern,
      replacement,
    } => rule_expr(
      replace_placeholders_with_patterns(pattern, vars),
      replace_placeholders_with_patterns(replacement, vars),
    ),
    Expr::RuleDelayed {
      pattern,
      replacement,
    } => rule_delayed_expr(
      replace_placeholders_with_patterns(pattern, vars),
      replace_placeholders_with_patterns(replacement, vars),
    ),
    Expr::List(items) => Expr::List(
      items
        .iter()
        .map(|a| replace_placeholders_with_patterns(a, vars))
        .collect(),
    ),
    _ => expr.clone(),
  }
}

/// Whether `expr` calls an assignment-family function (`Set`, `SetDelayed`,
/// `AddTo`, …) anywhere in its tree. `normalize_structural_pattern` evaluates
/// a placeholder-substituted copy of the pattern to canonicalize benign
/// arithmetic identities (`1/x_` → `x_^-1`); running that same evaluation on
/// a pattern like `f[a_ = b_]` (the `HoldFirst` "let"-binding idiom used by
/// held-argument code) would actually perform the placeholder assignment and
/// collapse `Set[placeholder_a, placeholder_b]` down to just its right-hand
/// side, permanently losing the left pattern variable (`a_`) from the stored
/// pattern. Skip canonicalization for such patterns instead — they have no
/// arithmetic normal form to look for.
fn contains_mutating_head(expr: &Expr) -> bool {
  match expr {
    Expr::FunctionCall { name, args } => {
      matches!(
        name.as_str(),
        "Set"
          | "SetDelayed"
          | "UpSet"
          | "UpSetDelayed"
          | "TagSet"
          | "TagSetDelayed"
          | "TagUnset"
          | "Unset"
          | "AddTo"
          | "SubtractFrom"
          | "TimesBy"
          | "DivideBy"
          | "Increment"
          | "Decrement"
          | "PreIncrement"
          | "PreDecrement"
      ) || args.iter().any(contains_mutating_head)
    }
    Expr::BinaryOp { left, right, .. } => {
      contains_mutating_head(left) || contains_mutating_head(right)
    }
    Expr::UnaryOp { operand, .. } => contains_mutating_head(operand),
    Expr::List(items) => items.iter().any(contains_mutating_head),
    Expr::CurriedCall { func, args } => {
      contains_mutating_head(func) || args.iter().any(contains_mutating_head)
    }
    Expr::Part { expr, index } => {
      contains_mutating_head(expr) || contains_mutating_head(index)
    }
    _ => false,
  }
}

/// Whether the `index`-th argument of a call to `head` is held by the
/// head's attributes. Such an argument on a definition's left-hand side is
/// stored as written rather than evaluated: with `q` HoldFirst, `q[n] := 2`
/// defines `q[n]`, not `q[3]`, and `Steps[Int[e_, x_]] := …` keeps the
/// `Int[…]` pattern even though `Int` has rules of that shape.
/// A pattern element that is a call of an ordinary head holding patterns
/// (`children[{x__}]`), as opposed to a blank or a literal.
fn is_call_pattern(p: &Expr) -> bool {
  matches!(p, Expr::FunctionCall { name, .. }
  if !matches!(
    name.as_str(),
    "Pattern" | "Blank" | "BlankSequence" | "BlankNullSequence"
      | "PatternTest" | "Condition" | "Optional" | "Alternatives"
      | "Except" | "Repeated" | "RepeatedNull" | "HoldPattern" | "Verbatim"
  )) && crate::evaluator::pattern_matching::contains_pattern(p)
}

/// A definition's left-hand side as wolframscript quotes it when the head
/// refuses the definition: its arguments evaluated, except those the head
/// holds and those holding patterns (`Sin[Range[2]] := 1` names
/// `Sin[{1, 2}]`).
/// The protected head of a symbol's value, and the value, if that is no symbol
/// but a number, a string or a call of a protected function.
pub(crate) fn protected_value(symbol: &str) -> Option<(String, Expr)> {
  let has_value = crate::ENV.with(|env| env.borrow().contains_key(symbol));
  if !has_value {
    return None;
  }
  let value = evaluate_expr_to_expr(&id_expr(symbol)).ok()?;
  let head = match &value {
    Expr::Integer(_) | Expr::BigInteger(_) => "Integer".to_string(),
    Expr::Real(_) | Expr::BigFloat(..) => "Real".to_string(),
    Expr::String(_) => "String".to_string(),
    Expr::Function { .. } => "Function".to_string(),
    Expr::List(_)
    | Expr::Rule { .. }
    | Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. }
    | Expr::Comparison { .. } => {
      crate::evaluator::pattern_matching::get_expr_head(&value)
    }
    Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "Rational" | "Complex"
      ) =>
    {
      name.clone()
    }
    _ => return None,
  };
  Some((head, value))
}

/// [`protected_value`] of the head of a call, and the call with it in place.
pub(crate) fn protected_value_call(
  symbol: &str,
  lhs: &Expr,
) -> Option<(String, Expr)> {
  let (head, value) = protected_value(symbol)?;
  let evaluated = lhs_with_evaluated_args(lhs);
  let Expr::FunctionCall { args, .. } = &evaluated else {
    return None;
  };
  Some((
    head,
    Expr::CurriedCall {
      func: Box::new(value),
      args: args.to_vec(),
    },
  ))
}

fn lhs_with_evaluated_args(lhs: &Expr) -> Expr {
  let Expr::FunctionCall { name, args } = lhs else {
    return lhs.clone();
  };
  let args: Vec<Expr> = args
    .iter()
    .enumerate()
    .map(|(i, a)| {
      if lhs_slot_is_held(name, i)
        || crate::evaluator::pattern_matching::contains_pattern(a)
      {
        a.clone()
      } else {
        evaluate_expr_to_expr(a).unwrap_or_else(|_| a.clone())
      }
    })
    .collect();
  Expr::FunctionCall {
    name: name.clone(),
    args: args.into(),
  }
}

pub(crate) fn lhs_slot_is_held(head: &str, index: usize) -> bool {
  use crate::evaluator::Attributes as A;
  let has = |attr: u32| {
    crate::func_attrs_contains(head, attr)
      || (crate::evaluator::get_builtin_attributes(head).contains(attr)
        && !crate::func_attrs_removed_contains(head, attr))
  };
  has(A::HoldAll)
    || has(A::HoldAllComplete)
    || (index == 0 && has(A::HoldFirst))
    || (index > 0 && has(A::HoldRest))
}

/// Normalize a structural pattern by evaluating it with placeholder variables.
/// E.g., `1/x_` (BinaryOp Divide) → `Power[x_, -1]` (canonical form).
fn normalize_structural_pattern(pattern: &Expr) -> Expr {
  let vars = collect_pattern_vars(pattern);
  if vars.is_empty() || contains_mutating_head(pattern) {
    return pattern.clone();
  }
  let with_placeholders = replace_patterns_with_placeholders(pattern, &vars);
  // Canonicalizing is Woxi's own bookkeeping, not something the program
  // asked for: `f[Module[vars_, body_]] := …` would otherwise evaluate
  // `Module[<placeholder>, <placeholder>]` and report `Module::lvlist`
  // about a local-variable list the source never wrote.
  crate::push_quiet();
  let evaluated = evaluate_expr_to_expr(&with_placeholders);
  crate::pop_quiet();
  match evaluated {
    Ok(evaluated) => {
      // Convert BinaryOp::Divide to canonical Times[..., Power[..., -1]] form
      // so that patterns match regardless of how the expression was written
      // (e.g., 1/(a*b) vs (a*b)^-1 should both match the same pattern).
      // This is done before replacing placeholders back, since the arithmetic
      // functions (power_two, times_ast) need plain symbols, not pattern nodes.
      let evaluated = canonicalize_divide_in_expr(&evaluated);
      let result = replace_placeholders_with_patterns(&evaluated, &vars);
      // For Orderless functions (Times, Plus), reorder top-level args so
      // PatternOptional args come last. This ensures non-optional patterns
      // match earlier canonical args (e.g., numbers before symbols),
      // following Wolfram's convention for Orderless matching.
      reorder_orderless_pattern_args(result)
    }
    Err(_) => pattern.clone(), // fallback to raw pattern
  }
}

/// Recursively convert BinaryOp::Divide to canonical Times[num, Power[den, -1]]
/// form. Uses power_two/times_ast so nested structures are properly distributed
/// (e.g., 1/(a*Sqrt[b]) → Times[Power[a,-1], Power[b,-1/2]]).
pub fn canonicalize_divide_in_expr(expr: &Expr) -> Expr {
  match expr {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let left = canonicalize_divide_in_expr(left);
      let right = canonicalize_divide_in_expr(right);
      match crate::functions::math_ast::power_two(&right, &Expr::Integer(-1)) {
        Ok(den_inv) => {
          if matches!(left, Expr::Integer(1)) {
            den_inv
          } else {
            crate::functions::math_ast::times_ast(&[left.clone(), den_inv])
              .unwrap_or_else(|_| div2(left, right))
          }
        }
        Err(_) => div2(left, right),
      }
    }
    // A holding head (`HoldForm[x_/0]`) keeps its contents as written: they
    // are matched against equally unevaluated input, and computing pieces
    // of them (`Power[0, -1]`) would report messages the program never
    // asked for.
    Expr::FunctionCall { .. }
      if crate::evaluator::core_eval::head_holds_arguments(expr) =>
    {
      expr.clone()
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(canonicalize_divide_in_expr).collect(),
    },
    Expr::BinaryOp { op, left, right } => binop(
      *op,
      canonicalize_divide_in_expr(left),
      canonicalize_divide_in_expr(right),
    ),
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(canonicalize_divide_in_expr(operand)),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(canonicalize_divide_in_expr).collect())
    }
    other => other.clone(),
  }
}

/// For FunctionCall patterns of Orderless functions, move PatternOptional
/// args to the end so non-optional patterns get matched first.
fn reorder_orderless_pattern_args(pattern: Expr) -> Expr {
  if let Expr::FunctionCall { name, args } = &pattern {
    let is_orderless = crate::evaluator::listable::is_builtin_orderless(name);
    if is_orderless
      && args.len() >= 2
      && args
        .iter()
        .any(|a| matches!(a, Expr::PatternOptional { .. }))
    {
      let mut sorted_args = args.clone();
      sorted_args
        .sort_by_key(|a| i32::from(matches!(a, Expr::PatternOptional { .. })));
      return Expr::FunctionCall {
        name: name.clone(),
        args: sorted_args,
      };
    }
  }
  pattern
}

#[allow(clippy::if_not_else)]
pub fn get_attributes(expr: &Expr) -> Option<u32> {
  // Extract attribute names from the value
  let attr_exprs = match expr {
    Expr::List(items) => items.clone(),
    _ => vec![expr.clone()].into(),
  };

  let mut valid_attrs = 0u32;
  let mut has_error = false;
  for attr_expr in &attr_exprs {
    if let Expr::Identifier(attr_name) = attr_expr {
      let mask_val = Attributes::mask(attr_name);
      if mask_val != Attributes::None {
        valid_attrs |= mask_val;
      } else {
        // Unknown attribute — emit warning
        crate::emit_message(&format!(
          "Attributes::attnf: {attr_name} is not a known attribute."
        ));
        has_error = true;
      }
    } else {
      // Non-symbol attribute — emit warning
      let attr_str = crate::syntax::expr_to_output(attr_expr);
      crate::emit_message(&format!(
        "Attributes::attnf: {attr_str} is not a known attribute."
      ));
      has_error = true;
    }
  }

  if has_error {
    return None;
  }
  Some(valid_attrs)
}

/// Helper for Attributes[f] = value / Attributes[f] := value
/// Extracts attribute symbols from value, validates, and sets them on the symbol.
fn set_attributes_from_value(sym_name: &str, rhs_value: &Expr) -> Expr {
  // A symbol is locked when it was given `Locked` or is a locked built-in.
  let builtin = get_builtin_attributes(sym_name);
  let is_locked = crate::func_attrs_contains(sym_name, Attributes::Locked)
    || builtin.contains(Attributes::Locked);
  if is_locked {
    crate::emit_message(&format!(
      "Attributes::locked: Symbol {sym_name} is locked."
    ));
    return rhs_value.clone();
  }

  let Some(valid_attrs) = get_attributes(rhs_value) else {
    return rhs_value.clone();
  };

  // The assignment replaces every attribute, built-in ones included:
  // `Attributes[PlotRange] = {ReadProtected}` leaves PlotRange with only
  // ReadProtected. Built-in attributes missing from the new list are
  // recorded as removed, the way `ClearAttributes` records them.
  let attr = Attributes::new(valid_attrs);
  crate::FUNC_ATTRS.with(|m| {
    m.borrow_mut().insert(sym_name.to_string(), attr);
  });
  let dropped = builtin.to_u32() & !valid_attrs;
  crate::FUNC_ATTRS_REMOVED.with(|m| {
    let mut removed = m.borrow_mut();
    if dropped == 0 {
      removed.remove(sym_name);
    } else {
      removed.insert(sym_name.to_string(), Attributes::new(dropped));
    }
  });

  rhs_value.clone()
}

/// Install a `Language`DefinitionList` — what
/// `Language`ExtendedFullDefinition[sym]` returns — replaying each section
/// through the assignment that owns it (`DownValues[s] = …`,
/// `Attributes[s] = …`, and so on), so nothing about how a definition is
/// stored is duplicated here.
fn set_extended_full_definition(
  fallback: &str,
  value: &Expr,
) -> Result<(), InterpreterError> {
  let entries: Vec<Expr> = match value {
    Expr::FunctionCall { name, args } if name == "Language`DefinitionList" => {
      args.to_vec()
    }
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  for entry in entries {
    let (target, sections) = match &entry {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => (symbol_named_by(pattern, fallback), (**replacement).clone()),
      _ => continue,
    };
    let Expr::List(section_rules) = &sections else {
      continue;
    };
    // Install in the order `DEFINITION_SECTIONS` lists, not the order the
    // list happens to carry, so that the attributes, which may protect the
    // symbol, come last.
    for head in crate::evaluator::definitions::DEFINITION_SECTIONS {
      for section in section_rules {
        let (Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        }) = section
        else {
          continue;
        };
        if !matches!(&**pattern, Expr::Identifier(n) if n == head) {
          continue;
        }
        let section_lhs = call1(head, Expr::Identifier(target.clone()));
        set_ast(&section_lhs, replacement)?;
      }
    }
  }
  Ok(())
}

/// The symbol an entry of a `Language`DefinitionList` belongs to: the one
/// its `HoldForm[sym] -> …` key names, or `fallback` when the key is not in
/// that shape.
fn symbol_named_by(key: &Expr, fallback: &str) -> String {
  match key {
    Expr::Identifier(name) => name.clone(),
    Expr::FunctionCall { name, args }
      if (name == "HoldForm" || name == "HoldPattern") && args.len() == 1 =>
    {
      symbol_named_by(&args[0], fallback)
    }
    _ => fallback.to_string(),
  }
}

/// Remove every upvalue tagged on `sym`. Each rule lives in two places:
/// `UPVALUES[sym]` (for introspection) and `FUNC_DEFS[outer_head]` (where
/// dispatch looks), so both have to be dropped. Used by `UpValues[sym] =.`
/// and by `UpValues[sym] = rules`, which replaces the list rather than
/// adding to it. The rules for `MakeBoxes` are format values and stay.
pub(crate) fn clear_upvalues_of(sym: &str) {
  clear_tagged_rules_of(sym, false);
}

/// Remove the rules for `MakeBoxes` tagged on `sym` (`of_boxes`) or all
/// others.
fn clear_tagged_rules_of(sym: &str, of_boxes: bool) {
  let up_defs = crate::UPVALUES.with(|m| {
    let mut map = m.borrow_mut();
    let Some(rules) = map.remove(sym) else {
      return Vec::new();
    };
    let (removed, kept): (Vec<_>, Vec<_>) = rules
      .into_iter()
      .partition(|(outer, ..)| (outer == "MakeBoxes") == of_boxes);
    if !kept.is_empty() {
      map.insert(sym.to_string(), kept);
    }
    removed
  });
  for (outer_func, params, _, _, _, body, ..) in &up_defs {
    let body_str = expr_to_string(body);
    crate::FUNC_DEFS.with(|m| {
      if let Some(entry) = m.borrow_mut().get_mut(outer_func) {
        entry.retain(|rule| {
          let (p, _, _, _, _, b) = rule.parts();
          !(p == params && expr_to_string(b) == body_str)
        });
      }
    });
  }
}

/// Install `rules` as the upvalues of `sym`, replaying each as
/// `sym /: lhs := rhs` so the upvalue dispatch picks it up. This is what
/// `UpValues[sym] = rules` does, and what makes copying one symbol's
/// definitions onto another (`UpValues[b] = UpValues[a] /. a -> b`) work.
fn set_upvalues_from_rules(
  sym: &str,
  value: &Expr,
) -> Result<Expr, InterpreterError> {
  let rules: Vec<Expr> = match value {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  let tag = id_expr(sym);
  // The assignment names the whole list, so what was there before goes.
  clear_upvalues_of(sym);
  for rule in &rules {
    let (pattern, body) = match rule {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } => ((**pattern).clone(), (**replacement).clone()),
      _ => continue,
    };
    let pattern_lhs = match &pattern {
      Expr::FunctionCall { name, args }
        if name == "HoldPattern" && args.len() == 1 =>
      {
        args[0].clone()
      }
      other => other.clone(),
    };
    tag_set_delayed_ast(&tag, &pattern_lhs, &body, false)?;
  }
  Ok(null_expr())
}

/// Install `rules` as the own value of `sym` — the single
/// `HoldPattern[sym] :> value` rule `OwnValues` reports.
/// Report a value that is no list of rules where `head[sym] = value` needs
/// one.
fn refuses_rule_list(head: &str, sym: &str, value: &Expr) -> bool {
  let target = call1(head, id_expr(sym));
  let Expr::List(items) = value else {
    if crate::syntax::is_rule_expr(value) {
      return false;
    }
    crate::emit_message(&crate::syntax::format_message_slots(
      &format!(
        "{head}::vlist: Cannot set {{}} to {{}}; value must be a list of rules."
      ),
      &[&target, value],
    ));
    return true;
  };
  let Some(bad) = items.iter().find(|i| !crate::syntax::is_rule_expr(i)) else {
    return false;
  };
  crate::emit_message(&crate::syntax::format_message_slots(
    &format!(
      "{head}::vrule: Cannot set {{}} to {{}}; value contains {{}}, which is \
       not a rule."
    ),
    &[&target, value, bad],
  ));
  true
}

/// `a["x"]["y", "z"]` for a symbol `a` that holds an association as the
/// entry `a["x", "y", "z"]` of it.
fn association_path(lhs: &Expr) -> Option<Expr> {
  // (A number or string on the way takes no entry.)
  if let Expr::CurriedCall { func, .. } = lhs
    && matches!(
      evaluate_expr_to_expr(func),
      Ok(Expr::Integer(_) | Expr::Real(_) | Expr::String(_))
    )
  {
    return None;
  }
  let mut keys: Vec<Expr> = Vec::new();
  let mut inner = lhs;
  while let Expr::CurriedCall { func, args } = inner {
    keys.splice(0..0, args.iter().cloned());
    inner = func.as_ref();
  }
  let Expr::FunctionCall { name, args } = inner else {
    return None;
  };
  keys.splice(0..0, args.iter().cloned());
  matches!(
    evaluate_expr_to_expr(&Expr::Identifier(name.clone())),
    Ok(Expr::Association(_))
  )
  .then(|| crate::helpers::call(name, keys))
}

/// A key on the way to the entry to set that the association lacks.
fn report_missing_key(head: &str, key: &Expr) {
  crate::emit_message(&crate::syntax::format_message_slots(
    &format!("{head}::kval: The value for the key {{}} does not exist."),
    &[key],
  ));
}

fn set_ownvalues_from_rules(
  sym: &str,
  value: &Expr,
) -> Result<Expr, InterpreterError> {
  let rules: Vec<Expr> = match value {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  // The assignment names the whole list, so an empty one leaves the symbol
  // with no own value at all.
  crate::ENV.with(|e| e.borrow_mut().remove(sym));
  // Only a rule for the symbol itself says anything about its value.
  let names_symbol = |pattern: &Expr| match pattern {
    Expr::FunctionCall { name, args } if name == "HoldPattern" => {
      matches!(args.as_slice(), [Expr::Identifier(s)] if s == sym)
    }
    Expr::Identifier(s) => s == sym,
    // (A rule given evaluated holds the value the symbol had.)
    _ => false,
  };
  for rule in &rules {
    let replacement = match rule {
      Expr::Rule {
        pattern,
        replacement,
      }
      | Expr::RuleDelayed {
        pattern,
        replacement,
      } if names_symbol(pattern) => (**replacement).clone(),
      _ => continue,
    };
    set_ast(&id_expr(sym), &replacement)?;
  }
  Ok(null_expr())
}

/// Helper for `DownValues[f] = rules` / `DownValues[f] := rules` (and the
/// SubValues variant): unpack each Rule/RuleDelayed in `rhs` (`HoldPattern`
/// wrappers are stripped) and replay it as an individual `lhs := rhs` so
/// the rules get installed in FUNC_DEFS via the regular SetDelayed path.
/// Iteration order is preserved (no specificity sorting), matching Wolfram.
/// Empty out what `DownValues[f] = …` / `SubValues[f] = …` is about to
/// replace, and report whether `set_downvalues_from_rules` still has to clear
/// `f`'s `FUNC_DEFS` itself.
///
/// The two lists live in different stores. `SubValues` are kept in
/// `SUB_VALUES`, so that is what an assignment to them replaces — and it must
/// leave `FUNC_DEFS` alone, or installing a definition list section by
/// section (`Language`ExtendedFullDefinition[f] = …`) would have its
/// SubValues wipe the DownValues installed a moment earlier.
fn clear_replaced_values<'a>(
  values_head: &str,
  sym_name: &'a str,
) -> Option<&'a str> {
  if values_head == "SubValues" {
    SUB_VALUES.with(|m| {
      m.borrow_mut().remove(sym_name);
    });
    return None;
  }
  Some(sym_name)
}

/// `clear_head` is the symbol whose `FUNC_DEFS` entry this assignment
/// replaces — `DownValues[f] = …`. Its rules name `f` themselves, so it is
/// only needed for the case that carries none: `DownValues[f] = {}`, which
/// has to clear `f` all the same. Everything whose rules live somewhere else
/// passes `None`: `SubValues[f] = …` installs into `SUB_VALUES`, and
/// `DefaultValues[f] = …` installs `Default[f, …]` rules that belong to
/// `Default` — clearing `f`'s `FUNC_DEFS` for either would throw away the
/// DownValues it never touched.
fn set_downvalues_from_rules(
  rhs: &Expr,
  clear_head: Option<&str>,
) -> Result<Expr, InterpreterError> {
  let rules: Vec<Expr> = match rhs {
    Expr::List(items) => items.to_vec(),
    other => vec![other.clone()],
  };
  // Collect the head symbols touched by these rules and clear their existing
  // FUNC_DEFS so the new list replaces (rather than augments) old definitions.
  let mut touched_heads: Vec<String> = Vec::new();
  if let Some(head) = clear_head {
    touched_heads.push(head.to_string());
  }
  // Without one the rules are stored among those of other symbols.
  for rule in rules.iter().filter(|_| clear_head.is_some()) {
    let Some((pat, _, _)) = crate::functions::expr_form::rule_parts(rule)
    else {
      continue;
    };
    let unwrapped = match pat {
      Expr::FunctionCall { name, args }
        if name == "HoldPattern" && args.len() == 1 =>
      {
        args[0].clone()
      }
      _ => pat.clone(),
    };
    if let Expr::FunctionCall { name, .. } = &unwrapped
      && !touched_heads.contains(name)
    {
      touched_heads.push(name.clone());
    }
  }
  for head in &touched_heads {
    // The up values of other symbols stay, they are no values of `head`.
    crate::FUNC_DEFS.with(|m| {
      if let Some(rules) = m.borrow_mut().get_mut(head) {
        rules.retain(|rule| rule.written().is_none());
      }
    });
    // A literal-argument definition (`f[1] = 42`, and the `f[x_] := f[x] = …`
    // memoization idiom) is kept in `MEMO_VALUES` rather than `FUNC_DEFS`.
    // `DownValues[f]` reports those too and dispatch reads them first, so an
    // assignment that replaces the whole list has to replace them as well —
    // otherwise `DownValues[f] = {}` leaves behind the very definitions it
    // was asked to clear, and a non-empty assignment is shadowed by stale
    // ones.
    crate::MEMO_VALUES.with(|m| {
      m.borrow_mut().remove(head);
    });
  }

  // Replay each rule in given order with specificity sorting disabled so
  // FUNC_DEFS preserves the caller's listing order.
  let prev = SUPPRESS_SPECIFICITY_SORT.with(|c| c.replace(true));
  let result = (|| -> Result<(), InterpreterError> {
    for rule in &rules {
      let Some((pat, body, is_delayed)) =
        crate::functions::expr_form::rule_parts(rule)
      else {
        continue;
      };
      let lhs = match pat {
        Expr::FunctionCall { name, args }
          if name == "HoldPattern" && args.len() == 1 =>
        {
          args[0].clone()
        }
        _ => pat.clone(),
      };
      // Rule (`->`) on the RHS replays as Set (literal-match LHS); only
      // RuleDelayed (`:>`) replays as SetDelayed (pattern-match LHS).
      // This matters when the LHS contains plain identifiers that should
      // remain literal (e.g. `Default[g] -> 3` in `DefaultValues[g] = …`).
      if is_delayed {
        set_delayed_ast(&lhs, body)?;
      } else {
        set_ast(&lhs, body)?;
      }
    }
    Ok(())
  })();
  SUPPRESS_SPECIFICITY_SORT.with(|c| c.set(prev));
  result?;
  Ok(rhs.clone())
}

/// Helper for Options[f] = value — set options for symbol f
fn set_options_from_value(sym_name: &str, rhs_value: &Expr) -> Expr {
  // Extract rules from the value
  let rules = match rhs_value {
    Expr::List(items) => items.clone(),
    _ => vec![rhs_value.clone()].into(),
  };

  crate::FUNC_OPTIONS.with(|m| {
    m.borrow_mut().insert(sym_name.to_string(), rules.to_vec());
  });

  rhs_value.clone()
}

/// Returns true if `expr` mentions the symbol `name` anywhere in its tree.
/// Used by the `var = var <> rhs` fast path to refuse in-place mutation
/// when the right-hand side reads the variable being assigned (which
/// would otherwise observe the half-mutated state).
fn expr_references_identifier(expr: &Expr, name: &str) -> bool {
  match expr {
    Expr::Identifier(s) | Expr::Constant(s) => s == name,
    Expr::FunctionCall { args, .. } => {
      args.iter().any(|a| expr_references_identifier(a, name))
    }
    Expr::BinaryOp { left, right, .. } => {
      expr_references_identifier(left, name)
        || expr_references_identifier(right, name)
    }
    Expr::UnaryOp { operand, .. } => expr_references_identifier(operand, name),
    Expr::List(items) => {
      items.iter().any(|a| expr_references_identifier(a, name))
    }
    Expr::CurriedCall { func, args } => {
      expr_references_identifier(func, name)
        || args.iter().any(|a| expr_references_identifier(a, name))
    }
    Expr::Part { expr, index } => {
      expr_references_identifier(expr, name)
        || expr_references_identifier(index, name)
    }
    _ => false,
  }
}

/// Whether `lhs` is `Default[e, …]` for an `e` that cannot have a default
/// value, which is reported.
fn reports_default_of_no_symbol(lhs: &Expr) -> bool {
  let no_symbol = matches!(lhs, Expr::FunctionCall { name, args }
  if name == "Default"
    && matches!(args.first(), Some(
      Expr::Integer(_)
        | Expr::Real(_)
        | Expr::List(_)
        | Expr::FunctionCall { .. }
    )));
  if no_symbol {
    crate::emit_message(&crate::syntax::format_message_slots(
      "Default::fnsym: The first argument in {} is not a symbol or a string \
       naming a symbol.",
      &[lhs],
    ));
  }
  no_symbol
}

/// AST-based Set implementation to handle Part assignment on associations and lists
/// The left-hand side of an assignment, evaluated as far as wolframscript
/// does before it is stored. (`Symbol["x"]` is none: `Symbol` is protected.)
fn normalize_symbol_lhs(lhs: &Expr) -> Expr {
  // `List[a, b]` built by a rewrite (`h[g] /. h -> List`) is the same
  // target list as a written `{a, b}`.
  if let Expr::FunctionCall { name, args } = lhs
    && name == "List"
  {
    return normalize_symbol_lhs(&Expr::List(
      args.iter().cloned().collect::<Vec<_>>().into(),
    ));
  }
  let mut lhs = crate::evaluator::pattern_matching::with_short_form_blanks(lhs)
    .into_owned();
  // A string names the symbol: `Default["f"]` is `Default[f]`.
  if let Expr::FunctionCall { name, args } = &lhs
    && name == "Default"
    && let Some(Expr::String(symbol)) = args.first()
    && symbol.starts_with(|c: char| c.is_alphabetic() || c == '$')
    && symbol
      .chars()
      .all(|c| c.is_alphanumeric() || matches!(c, '$' | '`'))
  {
    let mut named = args.to_vec();
    named[0] = Expr::Identifier(symbol.clone());
    lhs = call("Default", named);
  }
  // `f[Sequence[a__]]` is `f[a__]`: the left-hand side is evaluated far
  // enough to splice sequences into its head's arguments.
  let lhs = match &lhs {
    Expr::FunctionCall { name, args }
      if args.iter().any(
        |a| matches!(a, Expr::FunctionCall { name, .. } if name == "Sequence"),
      ) =>
    {
      let mut spliced = Vec::with_capacity(args.len());
      for a in args {
        match a {
          Expr::FunctionCall {
            name: n,
            args: inner,
          } if n == "Sequence" => {
            spliced.extend(inner.iter().cloned());
          }
          other => spliced.push(other.clone()),
        }
      }
      Expr::FunctionCall {
        name: name.clone(),
        args: spliced.into(),
      }
    }
    _ => lhs,
  };
  evaluate_lhs_head(lhs)
}

/// The head of an assignment's left-hand side is evaluated: with `g = f`,
/// `g[x_] := x^2` defines `f[x_]`, and with `g = h[1]` it defines the
/// SubValue `h[1][x_]`. A head that is bound to anything else (a number, an
/// association, …) is left as written for the later checks to report.
/// A `Condition` wrapper (`g[x_] /; test := …`) is looked through.
fn evaluate_lhs_head(lhs: Expr) -> Expr {
  let Expr::FunctionCall { name, args } = &lhs else {
    return lhs;
  };
  if name == "Condition" && args.len() == 2 {
    let target = evaluate_lhs_head(args[0].clone());
    return call("Condition", vec![target, args[1].clone()]);
  }
  match resolve_head_value(name) {
    Some(Expr::Identifier(ref head)) if head != name => Expr::FunctionCall {
      name: head.clone(),
      args: args.clone(),
    },
    Some(head @ (Expr::FunctionCall { .. } | Expr::CurriedCall { .. }))
      if !matches!(&head, Expr::FunctionCall { name: h, .. }
        if get_builtin_attributes(h).contains(Attributes::Protected)) =>
    {
      Expr::CurriedCall {
        func: Box::new(head),
        args: args.iter().cloned().collect(),
      }
    }
    _ => lhs,
  }
}

/// Does an assignment `name[…] := …` define a rule on some other head,
/// because `name` itself is bound to a symbol or a call?
pub fn lhs_head_is_rebound(name: &str) -> bool {
  let probe = Expr::FunctionCall {
    name: name.to_string(),
    args: Vec::new().into(),
  };
  !matches!(&evaluate_lhs_head(probe),
    Expr::FunctionCall { name: n, .. } if n == name)
}

/// Follow a chain of symbol-to-symbol values (`g = f`, `f = k`) from `name`
/// to the expression it finally stands for. `None` when `name` has no value.
fn resolve_head_value(name: &str) -> Option<Expr> {
  let mut current = crate::variable_value(name)?;
  // A bounded walk guards against a cycle of symbols bound to each other.
  for _ in 0..64 {
    match &current {
      Expr::Identifier(next) if next != name => {
        match crate::variable_value(next) {
          Some(value) if !matches!(&value, Expr::Identifier(v) if v == next) => {
            current = value;
          }
          _ => return Some(current),
        }
      }
      _ => return Some(current),
    }
  }
  Some(current)
}

/// Split `a : f[x_]` into the alias `a` and the call `f[x_]` it names.
fn unwrap_named_lhs(lhs: &Expr) -> Option<(&str, &Expr)> {
  if let Expr::FunctionCall { name, args } = lhs
    && name == "Pattern"
    && args.len() == 2
    && let Expr::Identifier(alias) = &args[0]
    && matches!(args[1], Expr::FunctionCall { .. })
  {
    return Some((alias, &args[1]));
  }
  None
}

/// Rewrite every named pattern in `expr` to the symbol it binds, turning a
/// left-hand side such as `f[n_Integer]` into the value `f[n]` it matched.
fn pattern_vars_to_values(expr: &Expr) -> Expr {
  match expr {
    Expr::Pattern { name, .. }
    | Expr::PatternOptional { name, .. }
    | Expr::PatternTest { name, .. } => Expr::Identifier(name.clone()),
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      pattern_vars_to_values(&args[0])
    }
    Expr::FunctionCall { name, args } => Expr::FunctionCall {
      name: name.clone(),
      args: args.iter().map(pattern_vars_to_values).collect(),
    },
    Expr::List(items) => {
      Expr::List(items.iter().map(pattern_vars_to_values).collect())
    }
    _ => expr.clone(),
  }
}

/// The symbol an assignment ultimately writes to: `a`, `a[[1]]`, `a[k]` and
/// `a[[1, 2]]` all target `a`.
fn assignment_target_symbol(lhs: &Expr) -> Option<&str> {
  match lhs {
    Expr::Identifier(name) | Expr::Constant(name) => Some(name),
    Expr::Part { expr, .. } => assignment_target_symbol(expr),
    Expr::FunctionCall { name, args } if name == "Part" && !args.is_empty() => {
      assignment_target_symbol(&args[0])
    }
    Expr::FunctionCall { name, .. } => Some(name),
    _ => None,
  }
}

/// Re-checks `$ContextAliases` once the assignment that touched it is done.
struct AliasCheck(bool);

impl Drop for AliasCheck {
  fn drop(&mut self) {
    if self.0 {
      crate::evaluator::contexts::validate_aliases();
    }
  }
}

/// Give a `$…` system variable that only has a built-in default an entry in
/// the variable store, so that a *part* assignment has something to modify.
///
/// The Wolfram Language keeps these values as own-values, so
/// `$ContextAliases["c`"] = "Long`"` extends the association the variable
/// already holds. Woxi computes the defaults on demand instead, and without
/// this the assignment would fall through to defining a down-value. Only
/// container defaults are seeded — a scalar one (`$Assumptions` is `True`)
/// has no part to assign to, and wolframscript reports that as an error on
/// the value rather than on the variable.
fn seed_system_variable(name: &str) {
  if !name.starts_with('$')
    || crate::ENV.with(|e| e.borrow().contains_key(name))
  {
    return;
  }
  let Some(value) = crate::evaluator::listable::get_system_variable(name)
  else {
    return;
  };
  let stored = match &value {
    Expr::Association(items) => StoredValue::Association(
      items
        .iter()
        .map(|(k, v)| (expr_to_string(k), v.clone()))
        .collect(),
    ),
    Expr::List(_) => StoredValue::ExprVal(value.clone()),
    _ => return,
  };
  crate::ENV.with(|e| e.borrow_mut().insert(name.to_string(), stored));
}

/// Heads whose `head[sym, …] = value` assignment is redirected into a
/// per-symbol storage slot (NValues, Messages, Format rules, Options, …).
/// wolframscript permits these even though the head itself is Protected,
/// so the Protected check must skip them.
fn is_value_redirect_head(name: &str) -> bool {
  matches!(
    name,
    "Attributes"
      | "Default"
      | "DefaultValues"
      | "DownValues"
      | "Format"
      | "FormatValues"
      | "MessageName"
      | "Messages"
      | "N"
      // `NumericQ[a] = True` declares `a` numeric — wolframscript accepts
      // it even though NumericQ is Protected.
      | "NumericQ"
      | "NValues"
      | "Options"
      | "OwnValues"
      | "SubValues"
      | "SyntaxInformation"
      | "UpValues"
  )
}

/// True when `name` carries a Protected attribute that has not been lifted by
/// `Unprotect`, for the purpose of guarding a `head[…] = rhs` definition.
fn is_downvalue_head_protected(name: &str) -> bool {
  if is_value_redirect_head(name) {
    return false;
  }
  let was_unprotected =
    crate::func_attrs_removed_contains(name, Attributes::Protected);
  if was_unprotected {
    return false;
  }
  get_builtin_attributes(name).contains(Attributes::Protected)
    || crate::func_attrs_contains(name, Attributes::Protected)
}

/// The head of `e`, where a fraction is a `Rational`, `2 I` is `Complex` and
/// an expression kept as an operator has the head of its call.
fn written_head(e: &Expr) -> String {
  if crate::functions::predicate_ast::is_numeric_q(e)
    && let Ok(value) = evaluate_expr_to_expr(e)
  {
    if crate::functions::predicate_ast::is_complex_number(&value) {
      return "Complex".to_string();
    }
    if !matches!(value, Expr::Integer(_) | Expr::BigInteger(_))
      && crate::functions::math_ast::expr_to_rational(&value).is_some()
    {
      return "Rational".to_string();
    }
  }
  match crate::functions::predicate_ast::head_ast(std::slice::from_ref(e)) {
    Ok(Expr::Identifier(ref head)) => head.clone(),
    _ => crate::evaluator::pattern_matching::get_expr_head(e),
  }
}

/// The head of the number, string, list or arithmetic expression that `lhs`
/// applies to something, as in `(a + b)[x]`.
fn protected_operator_tag(lhs: &Expr) -> Option<String> {
  let mut inner = lhs;
  while let Expr::CurriedCall { func, .. } = inner {
    inner = func;
  }
  match inner {
    Expr::Identifier(_) | Expr::CurriedCall { .. } => return None,
    Expr::FunctionCall { name, .. }
      if !matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "Rational" | "Complex" | "List"
      ) =>
    {
      // (Definitions for a protected symbol, unless it was unprotected.)
      return is_symbol_protected(name).then(|| name.clone());
    }
    _ => {}
  }
  let head = written_head(inner);
  get_builtin_attributes(&head)
    .contains(Attributes::Protected)
    .then_some(head)
}

/// The left-hand side `a - b/c` of an assignment as a sum, product or power
/// whose arguments are evaluated and in order, the way the messages about it
/// show it.
pub(crate) fn evaluated_arithmetic_lhs(lhs: &Expr) -> Expr {
  fn collect(e: &Expr, head: &str, out: &mut Vec<Expr>) {
    use BinaryOperator as B;
    match (head, e) {
      (
        "Plus",
        Expr::BinaryOp {
          op: op @ (B::Plus | B::Minus),
          left,
          right,
        },
      ) => {
        collect(left, head, out);
        if matches!(op, B::Minus) {
          out.push(neg((**right).clone()));
        } else {
          collect(right, head, out);
        }
      }
      (
        "Times",
        Expr::BinaryOp {
          op: op @ (B::Times | B::Divide),
          left,
          right,
        },
      ) => {
        // (A product is flattened on the left alone: `y c` with `y = a b`
        // is `(a b) c`.)
        collect(left, head, out);
        if matches!(op, B::Divide) {
          out.push(pow((**right).clone(), Expr::Integer(-1)));
        } else {
          out.push((**right).clone());
        }
      }
      _ => out.push(e.clone()),
    }
  }
  let Expr::BinaryOp { op, left, right } = lhs else {
    return lhs_with_evaluated_args(lhs);
  };
  let (head, mut args) = match op {
    BinaryOperator::Plus | BinaryOperator::Minus => ("Plus", Vec::new()),
    BinaryOperator::Times | BinaryOperator::Divide => ("Times", Vec::new()),
    BinaryOperator::Power => {
      ("Power", vec![(**left).clone(), (**right).clone()])
    }
    _ => return lhs.clone(),
  };
  if head != "Power" {
    collect(lhs, head, &mut args);
  }
  let mut args: Vec<Expr> = args
    .iter()
    .map(|a| {
      if crate::evaluator::pattern_matching::contains_pattern(a) {
        a.clone()
      } else {
        evaluate_expr_to_expr(a).unwrap_or_else(|_| a.clone())
      }
    })
    .collect();
  if head != "Power" {
    // Fractions come apart above: `5/2 b` is `Rational[5, 2] b`.
    let (numbers, mut others): (Vec<Expr>, Vec<Expr>) = args
      .iter()
      .cloned()
      .partition(|a| crate::functions::math_ast::expr_to_rational(a).is_some());
    if head == "Times"
      && numbers.len() > 1
      && numbers.iter().any(|n| !matches!(n, Expr::Integer(_)))
      && let Ok(number) = evaluate_expr_to_expr(&call("Times", numbers))
    {
      others.insert(0, number);
      args = others;
    }
    if head == "Times" && args.len() > 1 {
      args.retain(|a| !matches!(a, Expr::Integer(1)));
    }
    // (`I` orders among the numbers by its real part 0.)
    let imaginary = |e: &Expr| matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "I");
    crate::functions::list_helpers_ast::sort_by_tolerant(
      &mut args,
      |a: &Expr, b: &Expr| {
        let value = crate::functions::math_ast::try_eval_to_f64;
        let zero = std::cmp::Ordering::Equal;
        match (imaginary(a), imaginary(b), value(a), value(b)) {
          (true, false, _, Some(v)) => 0.0.partial_cmp(&v).unwrap_or(zero),
          (false, true, Some(v), _) => v.partial_cmp(&0.0).unwrap_or(zero),
          _ => crate::functions::list_helpers_ast::sorting::canonical_cmp(a, b),
        }
      },
    );
  }
  match <[Expr; 1]>::try_from(args) {
    Ok([single]) => single,
    Err(args) => call(head, args),
  }
}

/// Every symbol an assignment's left-hand side could carry upvalues under:
/// the head at the bottom of its call/part chain — `UObject[sym]["key"]` is
/// reached through `UObject` — and the symbols that head's arguments name,
/// which is where `obj /: Set[f[obj], v_] := …` attaches.
fn assignment_upvalue_tags(part: &Expr) -> Vec<String> {
  let mut tags: Vec<String> = Vec::new();
  let mut current = part;
  loop {
    match current {
      Expr::Identifier(name) => {
        tags.push(name.clone());
        break;
      }
      Expr::FunctionCall { name, args } => {
        tags.push(name.clone());
        for arg in args {
          let named = match arg {
            Expr::Identifier(inner) => inner.clone(),
            Expr::FunctionCall { name: inner, .. } => inner.clone(),
            _ => continue,
          };
          if !tags.contains(&named) {
            tags.push(named);
          }
        }
        break;
      }
      Expr::CurriedCall { func, .. } => current = func,
      Expr::Part { expr, .. } => current = expr,
      _ => break,
    }
  }
  tags
}

/// Try the upvalues an assignment's left-hand side carries.
/// `sym /: Set[sym[k_], v_] := …` is how a package gives `obj[key] = value`
/// a meaning of its own — the shape every object system written in the
/// Wolfram Language uses for field assignment. The Wolfram Language
/// consults these before carrying the assignment out; Woxi keeps `Set` and
/// `SetDelayed` off the function-call path, so they are tried here.
///
/// `head` is `"Set"` or `"SetDelayed"`; `rhs` is what it is about to store.
fn try_assignment_upvalue(
  head: &str,
  lhs: &Expr,
  rhs: &Expr,
) -> UpvalueOutcome {
  // Both sides of the assignment are level-1 parts of it, so both carry
  // tags: WLX writes `ImportComponent /: SetDelayed[symbol_,
  // ImportComponent[args_, opts___]] := …` to give `tpl := ImportComponent[…]`
  // a meaning of its own, and the only symbol that names is on the right.
  let mut tags = assignment_upvalue_tags(lhs);
  for tag in assignment_upvalue_tags(rhs) {
    if !tags.contains(&tag) {
      tags.push(tag);
    }
  }
  let has_candidate = tags.iter().any(|tag| {
    crate::UPVALUES.with(|m| {
      m.borrow()
        .get(tag)
        .is_some_and(|entries| entries.iter().any(|(f, ..)| f == head))
    })
  });
  if !has_candidate {
    return UpvalueOutcome::NotClaimed(None);
  }
  // `Set` evaluates its right-hand side before anything else sees it, so the
  // upvalue matches — and binds — the value rather than the expression. Bound
  // to the expression, every use of the pattern variable in the body would
  // evaluate it again: `T /: Set[n_Symbol, o_T] := (o; o; o)` would build
  // three objects where wolframscript builds one, and the one it stored would
  // not be the one it went on to write into.
  let evaluated = if head == "Set" {
    match evaluate_expr_to_expr(rhs) {
      Ok(value) => Some(value),
      Err(e) => return UpvalueOutcome::Claimed(Err(e)),
    }
  } else {
    None
  };
  let rhs = evaluated.as_ref().unwrap_or(rhs);
  if let Some(evaluated) = &evaluated {
    for tag in assignment_upvalue_tags(evaluated) {
      if !tags.contains(&tag) {
        tags.push(tag);
      }
    }
  }
  let actual = call(head, vec![lhs.clone(), rhs.clone()]);
  for tag in tags {
    let Some(entries) = crate::UPVALUES.with(|m| m.borrow().get(&tag).cloned())
    else {
      continue;
    };
    for (outer_func, .., original_lhs, original_body, _) in &entries {
      if outer_func != head {
        continue;
      }
      if let Some(bindings) =
        crate::evaluator::pattern_matching::match_pattern(&actual, original_lhs)
      {
        return UpvalueOutcome::Claimed(
          crate::evaluator::pattern_matching::apply_bindings(
            original_body,
            &bindings,
          ),
        );
      }
    }
  }
  UpvalueOutcome::NotClaimed(evaluated)
}

/// What [`try_assignment_upvalue`] found.
enum UpvalueOutcome {
  /// An upvalue claimed the assignment; this is its result.
  Claimed(Result<Expr, InterpreterError>),
  /// No upvalue matched. Carries the right-hand side's value when it had to
  /// be worked out, so that the assignment does not evaluate it a second
  /// time — a right-hand side with a side effect would run twice.
  NotClaimed(Option<Expr>),
}

fn is_sparse_array(expr: &Expr) -> bool {
  matches!(expr, Expr::FunctionCall { name, .. } if name == "SparseArray")
}

/// `sa[[i, j]] = v` on a `SparseArray`: densify, assign, and re-sparsify
/// against the same background so the value stays a `SparseArray`.
fn set_part_sparse(
  expr: &mut Expr,
  indices: &[Expr],
  value: &Expr,
) -> Result<(), InterpreterError> {
  use crate::functions::{densify_sparse_array, sparse_array_background};
  if let Some(sparse) = set_part_sparse_in_place(expr, indices, value) {
    *expr = sparse;
    return Ok(());
  }
  let (Some(mut dense), Some(background)) =
    (densify_sparse_array(expr), sparse_array_background(expr))
  else {
    return set_part_deep(expr, indices, value);
  };
  set_part_deep(&mut dense, indices, value)?;
  if let Some(sparse) =
    crate::evaluator::dispatch::list_operations::dense_to_sparse_array_with_default(
      &dense,
      &background,
    )
  {
    *expr = sparse;
  }
  Ok(())
}

/// `sa[[i, j…]] = v` on a canonical `SparseArray` with an integer or
/// integer-span index per dimension, done on the stored entries alone: the
/// array is never densified (an 8192 × 8192 preconditioner would be 67
/// million elements). `None` for anything else, which the dense path does.
fn set_part_sparse_in_place(
  expr: &Expr,
  indices: &[Expr],
  value: &Expr,
) -> Option<Expr> {
  let Expr::FunctionCall { args, .. } = expr else {
    return None;
  };
  let [Expr::Identifier(auto), Expr::List(dims), background, csr] =
    args.as_slice()
  else {
    return None;
  };
  if auto != "Automatic" || dims.len() != indices.len() {
    return None;
  }
  let dims: Vec<usize> = dims
    .iter()
    .map(|d| match d {
      Expr::Integer(n) if *n > 0 => Some(*n as usize),
      _ => None,
    })
    .collect::<Option<_>>()?;
  // The positions each index selects, and whether it is a single one.
  let position = |k: &Expr, len: usize| -> Option<usize> {
    let Expr::Integer(k) = k else { return None };
    let k = if *k < 0 { len as i128 + 1 + *k } else { *k };
    (1..=len as i128).contains(&k).then_some(k as usize)
  };
  let mut axes: Vec<(Vec<usize>, bool)> = Vec::with_capacity(dims.len());
  for (index, &len) in indices.iter().zip(&dims) {
    match index {
      Expr::Integer(_) => axes.push((vec![position(index, len)?], true)),
      Expr::Identifier(a) if a == "All" => {
        axes.push(((1..=len).collect(), false));
      }
      Expr::FunctionCall { name, args }
        if name == "Span" && args.len() == 2 =>
      {
        let from = position(&args[0], len)?;
        let to = match &args[1] {
          Expr::Identifier(a) if a == "All" => len,
          other => position(other, len)?,
        };
        if to < from {
          return None;
        }
        axes.push(((from..=to).collect(), false));
      }
      _ => return None,
    }
  }
  let mut entries: std::collections::BTreeMap<Vec<usize>, Expr> =
    crate::functions::list_helpers_ast::sparse_array_extract_rules(&dims, csr)
      .into_iter()
      .map(|(pos, v)| (pos.into_iter().map(|p| p as usize).collect(), v))
      .collect();
  let background_str = crate::syntax::expr_to_string(background);
  // The value at one combination of the selected positions: indexed along
  // the spanned axes when it is a list of their shape, else broadcast.
  fn value_at(value: &Expr, picks: &[usize]) -> Option<Expr> {
    let mut v = value;
    for &i in picks {
      match v {
        Expr::List(items) => v = items.get(i)?,
        _ => return Some(v.clone()),
      }
    }
    Some(v.clone())
  }
  let mut counters = vec![0usize; axes.len()];
  loop {
    let pos: Vec<usize> = axes
      .iter()
      .zip(&counters)
      .map(|((ps, _), &c)| ps[c])
      .collect();
    let picks: Vec<usize> = axes
      .iter()
      .zip(&counters)
      .filter(|((_, single), _)| !single)
      .map(|(_, &c)| c)
      .collect();
    let v = value_at(value, &picks)?;
    if matches!(v, Expr::List(_)) {
      // A value deeper than the selection: leave it to the dense path.
      return None;
    }
    if crate::syntax::expr_to_string(&v) == background_str {
      entries.remove(&pos);
    } else {
      entries.insert(pos, v);
    }
    // Next combination, last axis fastest.
    let mut axis = axes.len();
    loop {
      if axis == 0 {
        let entries: Vec<(Vec<usize>, Expr)> = entries.into_iter().collect();
        return Some(
          crate::evaluator::dispatch::list_operations::build_sparse_array_csr(
            &dims, background, &entries,
          ),
        );
      }
      axis -= 1;
      counters[axis] += 1;
      if counters[axis] < axes[axis].0.len() {
        break;
      }
      counters[axis] = 0;
    }
  }
}

/// Report a Part assignment that could not be carried out, the way
/// wolframscript does, and answer whether the failure was one of those: a
/// specification that runs past an atom is `Set::partd` and names the
/// left-hand side itself (`a[[1,2]]`, spelled without spaces), while a
/// position the expression does not have is `Set::partw`, which
/// [`set_part_deep`] already worded. Either way the symbol keeps its value.
/// Anything else is not a Part failure and the caller carries on.
fn emit_part_set_failure(
  err: &InterpreterError,
  var_name: &str,
  indices: &[Expr],
) -> bool {
  let InterpreterError::EvaluationError(message) = err else {
    return false;
  };
  if message == crate::evaluator::scoping::PART_SET_TOO_DEEP {
    let spec = indices
      .iter()
      .map(|i| crate::syntax::format_expr(i, crate::syntax::ExprForm::Output))
      .collect::<Vec<_>>()
      .join(",");
    emit_part_message(&format!(
      "Set::partd: Part specification {var_name}[[{spec}]] is longer than depth of object."
    ));
    return true;
  }
  if message.starts_with("Set::partw:") {
    emit_part_message(message);
    return true;
  }
  false
}

thread_local! {
  /// Set while `assign_part` serves a `:=`: its messages are
  /// `SetDelayed::…`, and whether one was given decides its `$Failed`.
  static DELAYED_PART_ASSIGNMENT: std::cell::Cell<(bool, bool)> =
    const { std::cell::Cell::new((false, false)) };
}

/// Emit a `Set::…` part-assignment message, as `SetDelayed::…` under `:=`.
fn emit_part_message(message: &str) {
  let (delayed, _) = DELAYED_PART_ASSIGNMENT.with(std::cell::Cell::get);
  if delayed {
    DELAYED_PART_ASSIGNMENT.with(|c| c.set((true, true)));
    let renamed = message.strip_prefix("Set::").map_or_else(
      || message.to_string(),
      |rest| format!("SetDelayed::{rest}"),
    );
    crate::emit_message(&renamed);
  } else {
    crate::emit_message(message);
  }
}

/// Per-argument pattern analysis shared by `Set` (`f[patt…] = rhs`) and
/// `SetDelayed` (`f[patt…] := body`) when installing a DownValue: for each
/// argument of the left-hand side, the dispatch parameter name, the
/// condition (if any) a call must satisfy to match, the head/blank
/// constraint used for specificity ordering and default value, and — for a
/// `{…}` list pattern — the leaf pattern variable's `Part[…]` accessor into
/// the bound list parameter. `SetDelayed` applies those substitutions to the
/// unevaluated body before storing it; `Set` applies them to the right-hand
/// side before evaluating it once (see `set_ast`), so a variable nested
/// inside a list pattern (`f[z_, {{b1_, t1_}, …}] = …`) is destructured the
/// same way under either assignment form.
///
/// `exempt_default_slot0` controls one historical divergence between the
/// two forms that predates this shared helper and is kept as-is rather than
/// unified: under `SetDelayed`, slot 0 of `Default[sym, …] := …` is stored
/// as a bare, condition-free parameter named `sym` (not a `_dv0`/SameQ
/// pair), so `Block`'s save/restore and `Definition`/`ClearAll` — which
/// find a symbol's definitions by literal `params.first() == sym` — see it.
/// `DefaultValues[sym]`'s own lookup instead scans for a `SameQ` *condition*
/// naming the slot, which only the `_dv0`/SameQ form provides — the form
/// `Set`'s `Default[sym, n] = v` has always stored slot 0 as. Pass `true`
/// from `set_delayed_ast`, `false` from `set_ast`, to keep each form's
/// existing consumers working.
/// The native `PatternTest` node for a call-form `PatternTest[p, test]`
/// whose tested pattern `p` is a plain (possibly named) blank.
fn native_pattern_test(arg: &Expr) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = arg else {
    return None;
  };
  if name != "PatternTest" || args.len() != 2 {
    return None;
  }
  let tested = evaluate_expr_to_expr(&args[0]).ok()?;
  match crate::evaluator::pattern_functions::evaluate_pattern_test_ast(&[
    tested,
    args[1].clone(),
  ]) {
    Ok(node @ Expr::PatternTest { .. }) => Some(node),
    _ => None,
  }
}

#[allow(clippy::type_complexity)]
fn downvalue_arg_info(
  func_name: &String,
  lhs_args: &[Expr],
  exempt_default_slot0: bool,
) -> Result<
  (
    Vec<String>,
    Vec<Option<Expr>>,
    Vec<Option<Expr>>,
    Vec<Option<String>>,
    Vec<u8>,
    Vec<(String, Expr)>,
    Option<Vec<Expr>>,
    Vec<Expr>,
  ),
  InterpreterError,
> {
  let mut params: Vec<String> = Vec::new();
  let mut conditions: Vec<Option<Expr>> = Vec::new();
  let mut defaults: Vec<Option<Expr>> = Vec::new();
  let mut heads: Vec<Option<String>> = Vec::new();
  let mut blank_types: Vec<u8> = Vec::new();
  // List-pattern destructuring substitutions: each leaf pattern variable maps
  // to the `Part[…]` / `Sequence@@Drop[…]` expression that extracts its value
  // from the bound list parameter. Nested list patterns contribute deeper
  // `Part` paths (see `collect_list_pattern_bindings`).
  let mut body_substitutions: Vec<(String, Expr)> = Vec::new();
  let mut inline_opts_defaults: Option<Vec<Expr>> = None;
  // The arguments as a definition shows them: those without patterns
  // evaluated.
  let mut written_args: Vec<Expr> = Vec::with_capacity(lhs_args.len());

  for (i, arg) in lhs_args.iter().enumerate() {
    written_args.push(arg.clone());
    let arg = unwrap_longest_shortest(arg);
    // `Optional[p, d]` in call form — the shape a default written on
    // anything richer than a named blank parses to (`x_?NumericQ : 2`,
    // `x : _Symbol | _Integer : 2`, …). The slot itself is described by
    // `p`, so describe that and attach the default afterwards; the
    // `PatternOptional` node (`x_ : 2`) keeps its own handling below.
    let (arg, optional_default) =
      match crate::evaluator::pattern_matching::optional_call_parts(arg) {
        Some((inner, default)) => {
          (unwrap_longest_shortest(inner), default.cloned())
        }
        None => (arg, None),
      };
    // `PatternTest[Pattern[n, Blank[]], test]` in call form (the FullForm
    // of `n_?test`) describes the same slot as the native `n_?test` node.
    let native_test = native_pattern_test(arg);
    let arg = native_test.as_ref().unwrap_or(arg);
    // The left-hand side's arguments are evaluated (once), so one that
    // computes a pattern defines that pattern: `p = x_; f[p] = …` is
    // `f[x_] = …`, and `f[Map[Pattern[#, _] &, {a, b}]] = …` is
    // `f[{a_, b_}] = …`. Any other value is a literal for the arms below.
    let is_exempt_default =
      exempt_default_slot0 && func_name == "Default" && i == 0;
    let evaluated = if matches!(
      arg,
      Expr::Identifier(_) | Expr::FunctionCall { .. } | Expr::List(_)
    ) && !matches!(arg, Expr::Identifier(name) if name.contains('_'))
      && !is_exempt_default
      && !crate::evaluator::pattern_matching::contains_pattern(arg)
      && !lhs_slot_is_held(func_name, i)
    {
      Some(evaluate_expr_to_expr(arg)?)
    } else {
      None
    };
    if let Some(evaluated) = &evaluated {
      written_args[i] = evaluated.clone();
    }
    let arg = evaluated.as_ref().unwrap_or(arg);
    let slot_start = params.len();
    match arg {
      // OptionsPattern[] or OptionsPattern[{defaults...}] — matches zero or more Rule arguments
      Expr::FunctionCall {
        name: fn_name,
        args: op_args,
      } if fn_name == "OptionsPattern" => {
        let param_name = format!("__opts{i}");
        params.push(param_name);
        conditions.push(None);
        defaults.push(None);
        heads.push(None);
        blank_types.push(3); // BlankNullSequence - matches 0 or more args
        // Extract inline defaults from OptionsPattern[{a -> a0, ...}] or
        // a single OptionsPattern[a -> a0]
        if op_args.len() == 1 {
          inline_opts_defaults = inline_option_defaults(&op_args[0]);
        }
      }
      // A list without any pattern in it is a literal argument like any
      // other, evaluated first: `Do[f[{i, 1}] = i, {i, 3}]` defines
      // f[{1, 1}], f[{2, 1}] and f[{3, 1}]. Taken as a list pattern, its
      // symbols became pattern variables, so one rule f[{i, 1}] matched
      // every pair and the last value won.
      Expr::List(_)
        if !crate::evaluator::pattern_matching::contains_pattern(arg)
          && !lhs_slot_is_held(func_name, i) =>
      {
        let param_name = format!("_dv{i}");
        conditions.push(Some(Expr::Comparison {
          operands: vec![
            Expr::Identifier(param_name.clone()),
            evaluate_expr_to_expr(arg)?,
          ],
          operators: vec![ComparisonOp::SameQ],
        }));
        params.push(param_name);
        blank_types.push(1);
        defaults.push(None);
        heads.push(None);
      }
      // List pattern: {x_Integer, y_Integer} — destructure a list argument.
      // Supports a trailing BlankSequence (`__`) or BlankNullSequence (`___`)
      // element, which relaxes the length check and (for named sequence
      // elements) binds the sequence variable to the matching tail.
      Expr::List(patterns)
        if list_pattern_needs_structural_match(
          func_name, lhs_args, i, patterns,
        ) =>
      {
        // An element like `x_ = expr_` (the `HoldFirst` "let"-binding
        // idiom, e.g. `myLet[{x_ = expr_}, x_] := expr`) must never be
        // decomposed via `build_list_pattern_match`'s Part accessors:
        // reconstructing `Part[{x = expr}, 1]` and evaluating it like
        // ordinary code would actually perform the assignment. Route it
        // through the structural-pattern matcher instead — it binds `x`
        // and `expr` by walking the held argument's structure, never
        // evaluating it.
        let param_name = format!("__sp{i}");
        conditions.push(Some(call(
          "__StructuralPattern__",
          vec![
            Expr::Identifier(param_name.clone()),
            Expr::List(patterns.clone()),
          ],
        )));
        params.push(param_name);
        defaults.push(None);
        heads.push(None);
        blank_types.push(1);
      }
      Expr::List(patterns) => {
        let param_name = format!("_lp{i}");
        // The combined condition checks the list length and that each
        // constrained element (literal, head-constrained, or nested) matches
        // its sub-pattern; the bindings extract each leaf variable.
        let (combined_cond, bindings) =
          build_list_pattern_match(patterns, &param_name);
        conditions.push(Some(combined_cond));
        body_substitutions.extend(bindings);
        params.push(param_name);
        defaults.push(None);
        heads.push(Some("List".to_string()));
        blank_types.push(1);
      }
      // PatternTest: x_?test or x_Head?test — store as structural pattern
      // to preserve the test condition during dispatch.
      Expr::PatternTest {
        name,
        head,
        blank_type,
        ..
      } => {
        let param_name = if name.is_empty() {
          format!("__sp{i}")
        } else {
          name.clone()
        };
        conditions.push(Some(call(
          "__StructuralPattern__",
          vec![Expr::Identifier(param_name.clone()), arg.clone()],
        )));
        params.push(param_name);
        defaults.push(None);
        heads.push(head.clone());
        blank_types.push(*blank_type);
      }
      // `Pattern[name, body]` (long-form named pattern, e.g.
      // `Pattern[levelspec, _?LevelQ]` ≡ `levelspec_?LevelQ`). Re-attach
      // the name onto the inner pattern body so PatternTest/Blank handling
      // sees it as a named pattern rather than an anonymous structural one.
      Expr::FunctionCall {
        name: pat_fn,
        args: pat_args,
      } if pat_fn == "Pattern"
        && pat_args.len() == 2
        && matches!(&pat_args[0], Expr::Identifier(_)) =>
      {
        let pname = match &pat_args[0] {
          Expr::Identifier(s) => s.clone(),
          _ => unreachable!(),
        };
        match &pat_args[1] {
          Expr::PatternTest {
            head,
            blank_type,
            test,
            ..
          } => {
            let normalized = Expr::PatternTest {
              name: pname.clone(),
              head: head.clone(),
              blank_type: *blank_type,
              test: test.clone(),
            };
            conditions.push(Some(call(
              "__StructuralPattern__",
              vec![Expr::Identifier(pname.clone()), normalized],
            )));
            params.push(pname);
            defaults.push(None);
            heads.push(head.clone());
            blank_types.push(*blank_type);
          }
          // `Pattern[name, OptionsPattern[…]]` — named OptionsPattern
          // (e.g. `opt:OptionsPattern[]`) matches zero or more Rule
          // arguments. The slot keeps the `__opts{i}` synthetic name so
          // the option-bindings collector recognizes it, and the
          // user-visible name is rewritten to that slot in the body, so
          // `f[opts : OptionsPattern[]] := {opts}` splices the options
          // it matched — the idiom for passing them on whole.
          Expr::FunctionCall {
            name: opn,
            args: op_args,
          } if opn == "OptionsPattern" => {
            let param_name = format!("__opts{i}");
            body_substitutions
              .push((pname, Expr::Identifier(param_name.clone())));
            params.push(param_name);
            conditions.push(None);
            defaults.push(None);
            heads.push(None);
            blank_types.push(3); // BlankNullSequence — 0 or more
            if op_args.len() == 1 {
              inline_opts_defaults = inline_option_defaults(&op_args[0]);
            }
          }
          // `Pattern[name, {p1, p2, ...}]` — named list pattern.
          // Bind `name` to the entire list (via the param itself) AND
          // destructure inner elements. An element containing a mutating
          // head (`x_ = expr_`) skips the Part-accessor decomposition for
          // the same reason as the unnamed list-pattern case above.
          // A sequence with elements after it (`s : {___, a_, b_}`) has no
          // fixed positions either.
          Expr::List(patterns)
            if list_pattern_needs_structural_match(
              func_name, lhs_args, i, patterns,
            ) =>
          {
            conditions.push(Some(call(
              "__StructuralPattern__",
              vec![
                Expr::Identifier(pname.clone()),
                // The whole `s : {…}`, so the rule prints with its name.
                arg.clone(),
              ],
            )));
            params.push(pname);
            defaults.push(None);
            heads.push(None);
            blank_types.push(1);
          }
          Expr::List(patterns) => {
            let (combined_cond, bindings) =
              build_list_pattern_match(patterns, &pname);
            conditions.push(Some(combined_cond));
            body_substitutions.extend(bindings);
            params.push(pname);
            defaults.push(None);
            heads.push(Some("List".to_string()));
            blank_types.push(1);
          }
          // `Pattern[name, _]` / `Pattern[name, _Head]` — plain named
          // blank, fast path.
          Expr::Identifier(n) if n.starts_with('_') => {
            let (_, head, blank_type) = extract_pattern_info(arg);
            params.push(pname);
            conditions.push(None);
            defaults.push(None);
            heads.push(head);
            blank_types.push(blank_type);
          }
          Expr::FunctionCall { name: bn, .. }
            if bn == "Blank"
              || bn == "BlankSequence"
              || bn == "BlankNullSequence" =>
          {
            let (_, head, blank_type) = extract_pattern_info(arg);
            params.push(pname);
            conditions.push(None);
            defaults.push(None);
            heads.push(head);
            blank_types.push(blank_type);
          }
          // Any other body (Alternatives, Except, nested patterns, …)
          // must keep its constraint: store the whole Pattern[name,
          // body] as a structural pattern matched at dispatch time —
          // previously the constraint was silently dropped, so
          // s[x : (_Integer | _Real)] matched any argument at all.
          // A sequence body (`r : (_Rule)..`) spans as many arguments
          // as its run takes, so the slot is recorded as a sequence.
          _ => {
            conditions.push(Some(call(
              "__StructuralPattern__",
              vec![Expr::Identifier(pname.clone()), arg.clone()],
            )));
            params.push(pname);
            defaults.push(None);
            heads.push(None);
            blank_types.push(pattern_blank_type(arg));
          }
        }
      }
      // A bare symbol with no `_` in this slot (e.g. `f[j_, Np]` where
      // `Np` already holds a value, from `Np = Npp - 1` inside a Module)
      // is not a pattern at all — WL requires an explicit `_` to
      // introduce a pattern variable, so a plain symbol here is evaluated
      // to its current value and matched literally, the same as a
      // numeric literal (`f[j_, 5]`). Without this, the symbol became an
      // unconstrained second wildcard slot indistinguishable in
      // specificity from a fully generic `f[j_, k_]` overload, so the
      // wrong rule could fire and return `Null` instead of the intended
      // literal-argument overload.
      //
      // Exempt slot 0 of `Default[sym, …] := …`: that's the redirected
      // storage for `sym`'s DefaultValues (see `belongs_to` in
      // symbol_values.rs and `definition_text` in
      // dispatch/complex_and_special.rs), both of which identify "this
      // Default entry is sym's" by literal name — `params.first() ==
      // sym` — rather than by evaluating a condition. Turning that slot
      // into a `_dv0`/SameQ pair would hide the entry from
      // `Definition[sym]`, `ClearAll[sym]`, and `Block`'s save/restore.
      Expr::Identifier(name)
        if !(name.contains('_')
          || (exempt_default_slot0 && func_name == "Default" && i == 0)) =>
      {
        let param_name = format!("_dv{i}");
        let eval_arg = if lhs_slot_is_held(func_name, i) {
          arg.clone()
        } else {
          evaluate_expr_to_expr(arg)?
        };
        conditions.push(Some(Expr::Comparison {
          operands: vec![Expr::Identifier(param_name.clone()), eval_arg],
          operators: vec![ComparisonOp::SameQ],
        }));
        params.push(param_name);
        blank_types.push(1);
        defaults.push(None);
        heads.push(None);
      }
      // Simple pattern: x_ or x_Head
      _ => {
        let (pat_name, head, blank_type) = extract_pattern_info(arg);
        // Check for anonymous pattern identifiers (_, __, ___)
        let is_anonymous_pattern = pat_name.is_empty()
          && head.is_none()
          && matches!(arg, Expr::Identifier(name) if name.starts_with('_'));
        if is_anonymous_pattern {
          let param_name = format!("{ANONYMOUS_BLANK}{i}");
          params.push(param_name);
          conditions.push(None);
          blank_types.push(blank_type);
        } else if pat_name.is_empty() && head.is_none() {
          // A pattern-looking argument can still evaluate down to a plain
          // literal (`0 _` is `0`, as in `f[0 Blank[], m_] := …`), in which
          // case it is a literal slot, exactly as if `0` had been written.
          let collapsed =
            if crate::evaluator::pattern_matching::contains_pattern(arg)
              && !lhs_slot_is_held(func_name, i)
            {
              evaluate_expr_to_expr(arg).ok().filter(|v| {
                !crate::evaluator::pattern_matching::contains_pattern(v)
              })
            } else {
              None
            };
          let arg = collapsed.as_ref().unwrap_or(arg);
          if crate::evaluator::pattern_matching::contains_pattern(arg) {
            // Structural pattern (e.g., 1/x_, a_ + b_) — normalize and store
            // the pattern AST in a __StructuralPattern__ marker for dispatch-time matching.
            // A held slot keeps the pattern exactly as written.
            let param_name = format!("__sp{i}");
            let normalized = if lhs_slot_is_held(func_name, i) {
              arg.clone()
            } else {
              normalize_structural_pattern(arg)
            };
            conditions.push(Some(call(
              "__StructuralPattern__",
              vec![Expr::Identifier(param_name.clone()), normalized],
            )));
            params.push(param_name);
            // A sequence pattern (`___`) spans however many arguments it
            // admits, not the single one a plain structural slot takes.
            blank_types.push(pattern_blank_type(arg));
          } else {
            // Literal value (not a pattern) — create a SameQ condition
            // e.g., f[1] := ... should only match when arg === 1
            let param_name = format!("_dv{i}");
            let eval_arg = if lhs_slot_is_held(func_name, i) {
              arg.clone()
            } else {
              evaluate_expr_to_expr(arg)?
            };
            conditions.push(Some(Expr::Comparison {
              operands: vec![Expr::Identifier(param_name.clone()), eval_arg],
              operators: vec![ComparisonOp::SameQ],
            }));
            params.push(param_name);
            blank_types.push(1);
          }
        } else {
          params.push(slot_name(&pat_name, i));
          conditions.push(None);
          blank_types.push(blank_type);
        }
        // Carry inline default through; if `arg` is `x_.` (PatternOptional
        // with no inline default), store `Default[func]` as a deferred
        // placeholder so dispatch can pull a user-set Default[f] at call
        // time (matching Wolfram's `f[x_.] := ...` + `Default[f] = c`).
        let default_for_slot = match arg {
          Expr::PatternOptional {
            default: Some(d), ..
          } => Some((**d).clone()),
          Expr::PatternOptional { default: None, .. } => Some(call(
            "Default",
            vec![
              Expr::Identifier(func_name.clone()),
              Expr::Integer((i + 1) as i128),
            ],
          )),
          _ => None,
        };
        defaults.push(default_for_slot);
        heads.push(head);
      }
    }
    if let Some(d) = optional_default {
      for slot in defaults.iter_mut().skip(slot_start) {
        *slot = Some(d.clone());
      }
    }
    // A pattern is normalized (`1/x_` is `x_^(-1)`) where it was stored
    // whole; one with a default or a preference for its length is stored
    // without it.
    if let [param] = &params[slot_start..]
      && let Some(Some(condition)) = conditions.get(slot_start)
    {
      match condition {
        Expr::Comparison { operands, .. }
          if condition_is_literal_arg(&params[slot_start..], condition) =>
        {
          written_args[i] = operands[1].clone();
        }
        Expr::FunctionCall { name, args }
          if name == "__StructuralPattern__"
            && matches!(&args[0], Expr::Identifier(p) if p == param)
            && std::ptr::eq(arg, &raw const lhs_args[i]) =>
        {
          written_args[i] = args[1].clone();
        }
        _ => {}
      }
    }
  }

  Ok((
    params,
    conditions,
    defaults,
    heads,
    blank_types,
    body_substitutions,
    inline_opts_defaults,
    written_args,
  ))
}

/// The value a part assignment stores: the evaluated right-hand side for
/// `=`, the right-hand side as written for `:=`.
fn part_assignment_rhs(
  rhs: &Expr,
  delayed: bool,
) -> Result<Expr, InterpreterError> {
  if delayed {
    Ok(rhs.clone())
  } else {
    evaluate_expr_to_expr(rhs)
  }
}

/// `var[[indices]] = rhs`, or `var[[indices]] := rhs` with `delayed`.
/// The defaults an `OptionsPattern[spec]` names: a list of rules, or one
/// rule on its own (`OptionsPattern["range" -> {1, 2}]`).
fn inline_option_defaults(spec: &Expr) -> Option<Vec<Expr>> {
  match spec {
    Expr::List(rules) => Some(rules.to_vec()),
    // A symbol names the function whose Options are the defaults
    // (`OptionsPattern[Plot]` in some other function's definition); they
    // are looked up when the rule is applied.
    Expr::Rule { .. } | Expr::RuleDelayed { .. } | Expr::Identifier(_) => {
      Some(vec![spec.clone()])
    }
    _ => None,
  }
}

/// The symbol and keys of a chained single-key lookup `a[k1][k2]…[kn]` with
/// at least two keys.
fn chained_key_target(lhs: &Expr) -> Option<(&str, Vec<&Expr>)> {
  let mut keys = Vec::new();
  let mut current = lhs;
  while let Expr::CurriedCall { func, args } = current {
    let [key] = args.as_slice() else {
      return None;
    };
    keys.push(key);
    current = func.as_ref();
  }
  let Expr::FunctionCall { name, args } = current else {
    return None;
  };
  let [key] = args.as_slice() else {
    return None;
  };
  if keys.is_empty() {
    return None;
  }
  keys.push(key);
  keys.reverse();
  Some((name.as_str(), keys))
}

/// What an assignment to `a[k1]…[kn]` of an association `a` is about when
/// `a[k1]…` is no association: that value applied to the last key.
fn target_in_value(lhs: &Expr) -> Result<Option<Expr>, InterpreterError> {
  let Expr::CurriedCall { func, args } = lhs else {
    return Ok(None);
  };
  let value = evaluate_expr_to_expr(func)?;
  Ok(match value {
    Expr::Association(_) => None,
    Expr::Identifier(ref name) => Some(Expr::FunctionCall {
      name: name.clone(),
      args: args.clone().into(),
    }),
    other => Some(Expr::CurriedCall {
      func: Box::new(other),
      args: args.clone(),
    }),
  })
}

fn assign_part(
  lhs: &Expr,
  rhs: &Expr,
  delayed: bool,
) -> Result<Expr, InterpreterError> {
  // Flatten nested Part to get base variable and list of indices. A
  // bracket group followed by another parses as the `Part[base, …]` call
  // form (see `apply_part_group`), so `m[[1]][[2]] = v` reaches here with
  // a call at its base; the two readings agree for the single positions
  // an assignment target names, so walk through it as well.
  let mut indices = Vec::new();
  let mut current = lhs;
  loop {
    match current {
      Expr::Part { expr, index } => {
        indices.push(index.as_ref().clone());
        current = expr.as_ref();
      }
      Expr::FunctionCall { name, args }
        if name == "Part" && args.len() >= 2 =>
      {
        for idx in args[1..].iter().rev() {
          indices.push(idx.clone());
        }
        current = &args[0];
      }
      _ => break,
    }
  }
  indices.reverse();

  let var_name = match current {
    Expr::Identifier(name) => name.clone(),
    // A value, not a variable, at the base (`{1, 2, 3}[[1]] = 5`, or `#`
    // filled in by a pure function): nothing is assigned, and the right
    // side is the result.
    base => {
      let shown = crate::evaluator::evaluate_expr_to_expr(base)
        .unwrap_or_else(|_| base.clone());
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("{}::setps: ", if delayed { "SetDelayed" } else { "Set" }),
        &shown,
        " in the part assignment is not a symbol.",
      ));
      return if delayed {
        Ok(Expr::Identifier("$Failed".to_string()))
      } else {
        crate::evaluator::evaluate_expr_to_expr(rhs)
      };
    }
  };

  // Check Protected attribute
  if is_symbol_protected(&var_name) {
    let rhs_value = part_assignment_rhs(rhs, delayed)?;
    emit_part_message(&format!("Part::wrsym: Symbol {var_name} is Protected."));
    return Ok(rhs_value);
  }

  seed_system_variable(&var_name);

  // Evaluate indices
  let mut eval_indices = Vec::new();
  for idx in &indices {
    crate::evaluator::part_extraction::push_part_index(
      &mut eval_indices,
      evaluate_expr_to_expr(idx)?,
    );
  }

  // Evaluate the RHS
  let rhs_value = part_assignment_rhs(rhs, delayed)?;

  // A machine real with an integral value is a valid position in a part
  // assignment (`u[[2., 1.]] = 1`, as wolframscript accepts); any other
  // real is rejected with Set::pkspec1 and leaves the target unchanged.
  for idx in &mut eval_indices {
    if let Expr::Real(r) = idx {
      if r.fract() == 0.0 && r.abs() < 1e15 {
        *idx = Expr::Integer(*r as i128);
      } else {
        emit_part_message(&format!(
          "Set::pkspec1: The expression {} cannot be used as a part specification.",
          crate::syntax::expr_to_string(idx)
        ));
        return Ok(rhs_value);
      }
    }
  }

  if let Some(bad) = eval_indices
    .iter()
    .find(|i| crate::evaluator::part_extraction::is_malformed_key(i))
  {
    emit_part_message(&crate::syntax::format_message_slots(
      "Set::pspec1: Part specification {} is not applicable.",
      &[bad],
    ));
    return Ok(rhs_value);
  }

  // Part assignment into a variable bound to an Association (stored in the
  // string-keyed `StoredValue::Association` form). Convert it to an
  // `Expr::Association`, apply the assignment via `set_part_deep` — which
  // handles integer positions, keys, and deeply-nested targets uniformly —
  // then store the result back. This covers `myHash[["key"]] = v`,
  // `myHash[[1]] = v` (n-th value by position), and deep paths such as
  // `a[["x", "n"]] = v`.
  let is_assoc = crate::ENV.with(|e| {
    let env = e.borrow();
    matches!(env.get(&var_name), Some(StoredValue::Association(_)))
  });
  if is_assoc {
    let mut assoc_expr = crate::ENV.with(|e| {
      let env = e.borrow();
      match env.get(&var_name) {
        Some(StoredValue::Association(items)) => {
          let pairs: Vec<(Expr, Expr)> = items
            .iter()
            .map(|(k, v)| {
              (
                string_to_expr(k).unwrap_or_else(|_| Expr::String(k.clone())),
                v.clone(),
              )
            })
            .collect();
          Expr::Association(pairs)
        }
        _ => unreachable!("is_assoc guarantees a stored Association"),
      }
    });
    if let Err(err) = set_part_deep(&mut assoc_expr, &eval_indices, &rhs_value)
    {
      if emit_part_set_failure(&err, &var_name, &eval_indices) {
        return Ok(rhs_value);
      }
      return Err(err);
    }
    let new_value = match &assoc_expr {
      Expr::Association(items) => StoredValue::Association(
        items
          .iter()
          .map(|(k, v)| (expr_to_string(k), v.clone()))
          .collect(),
      ),
      // The whole association was replaced by a non-association value.
      other => StoredValue::ExprVal(other.clone()),
    };
    crate::ENV.with(|e| {
      e.borrow_mut_own_value(&var_name)
        .insert(var_name.clone(), new_value)
    });
    crate::evaluator::part_extraction::note_part_assigned(&var_name);
    return Ok(rhs_value);
  }

  // General Part assignment: modify in-place if ExprVal, otherwise parse/modify/store
  let modified_in_place = crate::ENV.with(|e| {
    let mut env = e.borrow_mut_own_value(&var_name);
    if let Some(StoredValue::ExprVal(expr)) = env.get_mut(&var_name) {
      if is_sparse_array(expr) {
        return set_part_sparse(expr, &eval_indices, &rhs_value);
      }
      // Modify directly in place — no clone needed
      set_part_deep(expr, &eval_indices, &rhs_value)
    } else {
      Err(InterpreterError::EvaluationError("not ExprVal".into()))
    }
  });
  match &modified_in_place {
    Ok(()) => {
      crate::evaluator::part_extraction::note_part_assigned(&var_name);
      return Ok(rhs_value);
    }
    // A value that is there but has no such part reports its own message
    // and stays as it was; anything else falls through to the paths below.
    Err(err) => {
      if emit_part_set_failure(err, &var_name, &eval_indices) {
        return Ok(rhs_value);
      }
    }
  }

  // Fallback: parse stored string, modify, store back as ExprVal
  let stored_str = crate::ENV.with(|e| {
    let env = e.borrow();
    match env.get(&var_name) {
      Some(StoredValue::Raw(s)) => Some(s.clone()),
      _ => None,
    }
  });
  if let Some(stored_str) = stored_str {
    let mut stored_expr =
      string_to_expr(&stored_str).unwrap_or(Expr::Raw(stored_str));
    if let Err(err) = set_part_deep(&mut stored_expr, &eval_indices, &rhs_value)
    {
      if emit_part_set_failure(&err, &var_name, &eval_indices) {
        return Ok(rhs_value);
      }
      return Err(err);
    }
    crate::ENV.with(|e| {
      e.borrow_mut_own_value(&var_name)
        .insert(var_name.clone(), StoredValue::ExprVal(stored_expr))
    });
    crate::evaluator::part_extraction::note_part_assigned(&var_name);
    return Ok(rhs_value);
  }

  // What cannot be a part specification is reported whatever the target.
  if let Some(bad) = eval_indices.iter().find(|i| !is_part_specification(i)) {
    let template = if matches!(bad, Expr::String(_)) {
      "Set::pspec1: Part specification {} is not applicable."
    } else {
      "Set::pkspec1: The expression {} cannot be used as a part specification."
    };
    emit_part_message(&crate::syntax::format_message_slots(template, &[bad]));
    return Ok(rhs_value);
  }

  // Matching wolframscript: if the target has no value at all, emit a
  // 'Set::noval' warning and return the RHS (the assignment is a no-op).
  emit_part_message(&format!(
    "Set::noval: Symbol {var_name} in part assignment does not have an immediate value."
  ));
  Ok(rhs_value)
}

/// Whether `e` can name parts: a position, `All`, a span or a list of
/// positions. (A string is one only for an association.)
fn is_part_specification(e: &Expr) -> bool {
  match e {
    Expr::List(items) => items.iter().all(is_part_specification),
    Expr::Identifier(s) => matches!(s.as_str(), "All" | "None"),
    Expr::Constant(_) | Expr::String(_) => false,
    Expr::FunctionCall { name, .. } => {
      matches!(name.as_str(), "Span" | "Key" | "UpTo")
    }
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => false,
    _ => true,
  }
}

/// The symbol whose NValues hold `N[target, …]`: a bare symbol, or the
/// head of a call (`N[f[1]] = v` is an NValue of `f`).
fn n_value_tag(lhs_args: &[Expr]) -> Option<String> {
  if lhs_args.is_empty() || lhs_args.len() > 2 {
    return None;
  }
  match &lhs_args[0] {
    Expr::Identifier(name) => Some(name.clone()),
    Expr::FunctionCall { name, .. } => Some(name.clone()),
    _ => None,
  }
}

/// Store `N[target] → rhs` (or `N[target, p] → rhs`) under the target's
/// NValues with the canonical left side Wolfram reports: `N[target]` is
/// `N[target, {MachinePrecision, MachinePrecision}]` and a numeric `p`
/// becomes `N[target, {p., Infinity}]`. A same-LHS rule is replaced. False
/// for a target whose symbol is protected, which is reported.
fn store_n_value(
  lhs_args: &[Expr],
  rhs: Expr,
  delayed: bool,
) -> Result<bool, InterpreterError> {
  // `N` holds nothing, so the target evaluates first: with `F[x_] = G[x]`
  // in effect, `N[F[x_]] = v` is an NValue of `G`.
  let target = match &lhs_args[0] {
    call @ Expr::FunctionCall { .. }
      if crate::evaluator::pattern_matching::contains_pattern(call) =>
    {
      normalize_structural_pattern(call)
    }
    call @ (Expr::FunctionCall { .. } | Expr::BinaryOp { .. }) => {
      evaluate_expr_to_expr(call)?
    }
    other => other.clone(),
  };
  let mut lhs_args = lhs_args.to_vec();
  lhs_args[0] = target;
  let lhs_args = &lhs_args[..];
  let prec_part = if lhs_args.len() == 2 {
    let prec_eval = evaluate_expr_to_expr(&lhs_args[1])?;
    match &prec_eval {
      Expr::Integer(n) => {
        Expr::List(vec![Expr::Real(*n as f64), id_expr("Infinity")].into())
      }
      Expr::Real(_) => {
        Expr::List(vec![prec_eval.clone(), id_expr("Infinity")].into())
      }
      // A non-numeric precision (`N[a, p_?test] := …`) is kept verbatim,
      // mirroring Wolfram's HoldPattern round-trip.
      _ => prec_eval,
    }
  } else {
    Expr::List(
      vec![id_expr("MachinePrecision"), id_expr("MachinePrecision")].into(),
    )
  };
  let canonical_lhs = call("N", vec![lhs_args[0].clone(), prec_part]);
  let protected = match &lhs_args[0] {
    Expr::Identifier(name) | Expr::Constant(name) => {
      is_symbol_protected(name).then(|| name.clone())
    }
    target => protected_operator_tag(target),
  };
  if let Some(tag) = protected {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!(
        "{}::write: Tag {tag} in ",
        if delayed { "SetDelayed" } else { "Set" }
      ),
      &canonical_lhs,
      " is Protected.",
    ));
    return Ok(false);
  }
  let Some(tag) = n_value_tag(lhs_args) else {
    return Ok(true);
  };
  N_VALUES.with(|m| {
    let mut map = m.borrow_mut();
    let entries = map.entry(tag).or_default();
    entries.retain(|(lhs_p, ..)| {
      !crate::evaluator::pattern_matching::expr_equal(lhs_p, &canonical_lhs)
    });
    entries.push((canonical_lhs, rhs, delayed));
  });
  Ok(true)
}

pub fn set_ast(lhs: &Expr, rhs: &Expr) -> Result<Expr, InterpreterError> {
  let lhs = &normalize_symbol_lhs(lhs);
  // `Evaluate[target] = value` (also written `target // Evaluate = value`)
  // forces the otherwise held left-hand side to evaluate first, then assigns
  // to whatever it produced — e.g. a list of `sol[i]` targets.
  let evaluate_target =
    match crate::evaluator::core_eval::evaluate_wrapper_args(lhs) {
      Some([target]) => Some(target),
      _ => None,
    };
  if let Some(target) = evaluate_target {
    let target = evaluate_expr_to_expr(target)?;
    return set_ast(&target, rhs);
  }
  // Unwrap Condition on LHS: f[x_] /; test = body is parsed as
  // Set[Condition[f[x_], test], body]. Extract the pattern and condition.
  let (lhs, lhs_condition) = if let Expr::FunctionCall { name, args } = lhs
    && name == "Condition"
    && args.len() == 2
  {
    (&args[0], Some(&args[1]))
  } else {
    (lhs, None)
  };
  // `f[x_] /; test = value` is a rule of its own, tried before the
  // unconditional `f[x_] = …` and kept apart from it: the value is computed
  // now and stored as the conditional rule's body.
  if let Some(lhs_condition) = lhs_condition
    && matches!(lhs, Expr::FunctionCall { name, .. }
      if !matches!(name.as_str(), "Condition" | "Pattern" | "HoldPattern"))
  {
    let value = evaluate_expr_to_expr(rhs)?;
    let conditional =
      call("Condition", vec![lhs.clone(), lhs_condition.clone()]);
    store_definition(&conditional, &value, false)?;
    return Ok(value);
  }

  // Assigning `$ContextAliases`, whole or by key, re-checks the mapping the
  // way the Wolfram Language does — the warnings belong after the assignment
  // has landed, so they ride on the way out of every return path here.
  let _alias_check = AliasCheck(
    assignment_target_symbol(lhs).is_some_and(|s| s == "$ContextAliases"),
  );

  // An upvalue on `Set` claims the assignment before it is carried out.
  let evaluated_rhs = match try_assignment_upvalue("Set", lhs, rhs) {
    UpvalueOutcome::Claimed(result) => return result,
    UpvalueOutcome::NotClaimed(value) => value,
  };
  let rhs = evaluated_rhs.as_ref().unwrap_or(rhs);
  if reports_default_of_no_symbol(lhs) {
    return evaluate_expr_to_expr(rhs);
  }

  // Handle Entity property mutation: Entity["type", "name"]["property"] = value
  if let Expr::CurriedCall { func, args } = lhs
    && let Expr::FunctionCall {
      name,
      args: entity_args,
    } = func.as_ref()
    && name == "Entity"
    && entity_args.len() == 2
  {
    return crate::functions::entity_ast::entity_property_set(
      entity_args,
      args,
      rhs,
    );
  }

  // Single-bracket Part assignment on an existing Association:
  //   a[k] = v   when `a` is bound to an Association
  // Wolfram allows this as an alias for `a[[k]] = v` (mutate-by-key).
  // We match only when `a` already holds an Association so that
  // SubValue / DownValue definitions like `f[k_] := ...` still work.
  if let Expr::FunctionCall {
    name: head_name,
    args: head_args,
  } = lhs
    && !head_args.is_empty()
  {
    seed_system_variable(head_name);
    if crate::symbol_holds_association(head_name) {
      let keys = head_args
        .iter()
        .map(evaluate_expr_to_expr)
        .collect::<Result<Vec<_>, _>>()?;
      let rhs_value = evaluate_expr_to_expr(rhs)?;
      match crate::set_association_path(head_name, &keys, rhs_value.clone()) {
        crate::KeyPath::Set => return Ok(rhs_value),
        crate::KeyPath::Missing(key) => {
          report_missing_key("Set", &key);
          return Ok(rhs_value);
        }
        crate::KeyPath::NoAssociation => {}
      }
    }
  }

  // Chained key assignment into nested Associations:
  //   a[k1][k2]…[kn] = v   when `a` is bound to an Association
  // is `a[[Key[k1], Key[k2], …, Key[kn]]] = v`.
  if let Some((root, keys)) = chained_key_target(lhs)
    && crate::symbol_holds_association(root)
  {
    if let Some(target) = target_in_value(lhs)? {
      return set_ast(&target, rhs);
    }
    let mut part_args = vec![Expr::Identifier(root.to_string())];
    part_args.extend(keys.into_iter().map(|k| call("Key", vec![k.clone()])));
    return assign_part(&call("Part", part_args), rhs, false);
  }

  // Handle Part assignment: var[[indices]] = value
  if matches!(lhs, Expr::Part { .. })
    || matches!(lhs, Expr::FunctionCall { name, args } if name == "Part" && args.len() >= 2)
  {
    return assign_part(lhs, rhs, false);
  }

  // Handle simple identifier assignment: x = value
  // Constants like Pi/E parse as `Expr::Constant`, but at the top level
  // they should still be assignable (subject to the Protected check),
  // matching wolframscript's `Pi = 4` → emits Set::wrsym and returns 4.
  if let Expr::Identifier(var_name) | Expr::Constant(var_name) = lhs {
    // Whatever the symbol held, it is replaced by an evaluated right-hand
    // side, so nothing is left over from a Part assignment or a `:=`.
    let forget_old_value = || {
      note_delayed_own_value(var_name, None);
      crate::evaluator::part_extraction::forget_part_assigned(var_name);
    };
    // Fast path for `var = var <> rhs` when the RHS evaluates to a string
    // and `var` already holds a string. Mutates the stored String in
    // place so a tight `Do[s = s <> c, …]` accumulator stays linear in
    // total work instead of paying an O(N) copy on every iteration.
    if let Expr::BinaryOp {
      op: BinaryOperator::StringJoin,
      left,
      right,
    } = rhs
      && let Expr::Identifier(left_name) = left.as_ref()
      && left_name == var_name
      && !expr_references_identifier(right, var_name)
      && !is_symbol_protected(var_name)
    {
      let evaluated_right = evaluate_expr_to_expr(right)?;
      if let Expr::String(rhs_str) = &evaluated_right {
        let mutated = ENV.with(|e| -> Option<Expr> {
          let mut env = e.borrow_mut();
          if let Some(StoredValue::ExprVal(Expr::String(current))) =
            env.get_mut(var_name)
          {
            current.push_str(rhs_str);
            Some(Expr::String(current.clone()))
          } else {
            None
          }
        });
        if let Some(result) = mutated {
          forget_old_value();
          return Ok(result);
        }
        // Variable wasn't yet bound to a String — fall through to the
        // generic path so the right-hand side is computed normally and
        // assigned (e.g. first-time assignment from "" <> "x").
      }
    }

    let shown = crate::shown_message_count();
    let mut rhs_value = evaluate_expr_to_expr(rhs)?;

    // Check Protected attribute
    if is_symbol_protected(var_name) {
      emit_part_message(&format!(
        "Set::wrsym: Symbol {var_name} is Protected."
      ));
      return Ok(rhs_value);
    }
    forget_old_value();
    let messages = crate::messages_shown_since(shown);
    note_own_value_messages(var_name, messages);

    // `$MessageList` (once unprotected) takes the list as its contents, and
    // the messages issued afterwards are appended to it.
    if var_name == "$MessageList"
      && let Expr::List(items) = &rhs_value
    {
      crate::set_message_list_entries(items);
      return Ok(rhs_value);
    }

    // Check if RHS is an association
    if let Expr::Association(items) = &rhs_value {
      let pairs: Vec<(String, Expr)> = items
        .iter()
        .map(|(k, v)| {
          // Use expr_to_string for keys to preserve type info
          // (e.g. Expr::String("x") → "\"x\"", Expr::Identifier("x") → "x")
          (expr_to_string(k), v.clone())
        })
        .collect();
      ENV.with(|e| {
        e.borrow_mut_own_value(var_name)
          .insert(var_name.clone(), StoredValue::Association(pairs))
      });
    } else if let Some((re, im)) =
      crate::functions::math_ast::machine_complex_shape(&rhs_value)
      && matches!(&rhs_value, Expr::BinaryOp { .. })
    {
      // A machine-complex number built infix (`0.3 - 0.8*I`) is stored in
      // the `Plus[re, Times[im, I]]` form reading its text back would
      // evaluate to, without re-parsing that text on every read — which
      // dominated complex iteration loops.
      ENV.with(|e| {
        e.borrow_mut_own_value(var_name).insert(
          var_name.clone(),
          StoredValue::ExprVal(
            crate::functions::math_ast::normalized_machine_complex(re, im),
          ),
        )
      });
    } else if !matches!(
      &rhs_value,
      Expr::Identifier(_) | Expr::Integer(_) | Expr::Constant(_)
    ) {
      // Store every compound value as ExprVal for a faithful roundtrip.
      // Big numbers too: as text, every read of `x = 10^8092733` parsed its
      // eight million digits again (quadratic in the length).
      // A machine real is kept as a value too: its text (`6.328*^-7`) is
      // not a literal the reader's fast path takes, so every read of the
      // symbol went through the full parser.
      // Text does not survive one: rules lose parentheses (`(p /; c) :> b`
      // would reparse as `Condition[p, RuleDelayed[c, b]]`), and a rendered
      // graphic inside an unevaluated `Part` prints as `-Graphics-`, which
      // does not parse at all.
      // Shared first, so the stored value and the one returned are a
      // single copy of a large array instead of two.
      crate::evaluator::core_eval::share_large_lists(&mut rhs_value, 0);
      // The value is stored as already evaluated, as Wolfram's evaluation
      // timestamps have it: reading the symbol again before anything
      // changes must not evaluate it (and repeat the messages of a call that
      // stayed unevaluated) again.
      if let Expr::FunctionCall { args: items, .. } | Expr::List(items) =
        &mut rhs_value
      {
        items.share();
      }
      let stored = own_value_expr(&rhs_value);
      ENV.with(|e| {
        e.borrow_mut_own_value(var_name)
          .insert(var_name.clone(), StoredValue::ExprVal(stored))
      });
      // A value that mentions the symbol it is assigned to is out of date
      // the moment the assignment lands, so it is not stamped: reading
      // `x = f[x]` re-evaluates `f[x]` and recurses until $RecursionLimit,
      // as in wolframscript.
      if let Expr::FunctionCall { args: items, .. } | Expr::List(items) =
        &rhs_value
        && (crate::evaluator::core_eval::is_shared_inert_list(items)
          || !crate::syntax::mentions_symbol(&rhs_value, var_name))
      {
        // A value that mentions only protected symbols stays evaluated
        // across later assignments to other symbols (an accumulator
        // `list = Append[list, item]` read between the assignments of the
        // loop around it), exactly as one verified on a later read does.
        items.mark_evaluated(
          if crate::evaluator::core_eval::mentions_only_protected_symbols(
            &rhs_value,
          ) {
            crate::epoch::current_protected_epoch()
          } else {
            crate::epoch::current_epoch()
          },
          crate::evaluator::core_eval::owner_tag(&rhs_value),
        );
      }
    } else {
      // A symbol keeps its context: `cache = wcache` inside a package has to
      // store `Pkg\`Private\`wcache`, not the `wcache` it prints as, or
      // reading the value back names a different (undefined) symbol.
      let stored = match &rhs_value {
        Expr::Identifier(symbol) => symbol.clone(),
        other => expr_to_string(other),
      };
      ENV.with(|e| {
        e.borrow_mut_own_value(var_name)
          .insert(var_name.clone(), StoredValue::Raw(stored))
      });
    }

    return Ok(rhs_value);
  }

  // `PropertyValue[{sym, item}, property] = value` stores the property in
  // the graph or mesh region `sym` holds: sym = SetProperty[{sym, item},
  // property -> value].
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "PropertyValue"
    && lhs_args.len() == 2
    && let Expr::List(target) = &lhs_args[0]
    && target.len() == 2
    && let Expr::Identifier(sym_name) = &target[0]
    && let Expr::Identifier(_) = &lhs_args[1]
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    let current = evaluate_expr_to_expr(&target[0])?;
    let item = evaluate_expr_to_expr(&target[1])?;
    let updated = evaluate_expr_to_expr(&crate::helpers::call(
      "SetProperty",
      vec![
        Expr::List(vec![current, item].into()),
        Expr::Rule {
          pattern: Box::new(lhs_args[1].clone()),
          replacement: Box::new(rhs_value.clone()),
        },
      ],
    ))?;
    if !matches!(&updated, Expr::FunctionCall { name, .. } if name == "SetProperty")
    {
      evaluate_expr_to_expr(&crate::helpers::call(
        "Set",
        vec![Expr::Identifier(sym_name.clone()), updated],
      ))?;
      return Ok(rhs_value);
    }
  }

  // Handle Options[f] = value — set options on symbol f
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "Options"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym_name) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    let result = set_options_from_value(sym_name, &rhs_value);
    // Plain `=` clears any prior `:=` marker so Definition emits the
    // matching operator on subsequent reads.
    crate::FUNC_OPTIONS_DELAYED.with(|m| {
      m.borrow_mut().remove(sym_name);
    });
    return Ok(result);
  }

  // `N[target, …] = value`: stored under the NValues of the target's
  // symbol, not as a DownValue of `N`.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "N"
    && (1..=2).contains(&lhs_args.len())
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    store_n_value(lhs_args, rhs_value.clone(), false)?;
    return Ok(rhs_value);
  }

  // Handle Attributes[f] = value — set attributes on symbol f
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "Attributes"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym_name) | Expr::Constant(sym_name) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    return Ok(set_attributes_from_value(sym_name, &rhs_value));
  }

  // Handle DownValues[sym] = rules / SubValues[sym] = rules: replay each
  // rule as an individual `lhs := rhs` so the global FUNC_DEFS table picks
  // up the function definitions used during dispatch.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && (func_name == "DownValues" || func_name == "SubValues")
    && lhs_args.len() == 1
    && let Expr::Identifier(sym_name) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    if refuses_rule_list(func_name, sym_name, &rhs_value) {
      return Ok(rhs_value);
    }
    let clear_head = clear_replaced_values(func_name, sym_name);
    return set_downvalues_from_rules(&rhs_value, clear_head);
  }

  // Handle `Language`ExtendedFullDefinition[sym] = defs` — install every
  // kind of definition the `Language`DefinitionList` carries. Each entry
  // names the symbol it belongs to, so `defs /. a -> b` retargets the whole
  // set at `b`; the `sym` on the left is only a fallback for an entry that
  // does not name one.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && matches!(
      func_name.as_str(),
      "Language`ExtendedDefinition" | "Language`ExtendedFullDefinition"
    )
    && lhs_args.len() == 1
    && let Expr::Identifier(fallback) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    set_extended_full_definition(fallback, &rhs_value)?;
    return Ok(rhs_value);
  }

  // Handle UpValues[sym] = rules — replay each as `sym /: lhs := rhs`.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "UpValues"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    if !refuses_rule_list(func_name, sym, &rhs_value) {
      set_upvalues_from_rules(sym, &rhs_value)?;
    }
    return Ok(rhs_value);
  }

  // `DownValues[sym, 8] = rules` defines nothing.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && matches!(
      func_name.as_str(),
      "DownValues" | "OwnValues" | "UpValues" | "SubValues"
    )
    && lhs_args.len() > 1
  {
    crate::emit_message(&format!(
      "{func_name}::argx: {func_name} called with {} arguments; 1 argument is \
       expected.",
      lhs_args.len()
    ));
    return evaluate_expr_to_expr(rhs);
  }

  // Handle OwnValues[sym] = rules — the value the single rule carries
  // becomes the symbol's value.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "OwnValues"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    if !refuses_rule_list(func_name, sym, &rhs_value) {
      set_ownvalues_from_rules(sym, &rhs_value)?;
    }
    return Ok(rhs_value);
  }

  // Handle DefaultValues[sym] = rules — same machinery as DownValues but
  // the rules' LHS is `Default[sym, ...]`. set_downvalues_from_rules
  // already replays each Rule/RuleDelayed via set_delayed_ast, which
  // routes Default[sym, n] = v through the regular Default DownValue
  // path so OptionValue / Default[sym] lookups find it.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "DefaultValues"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    crate::evaluator::symbol_values::clear_default_values(sym);
    return set_downvalues_from_rules(&rhs_value, None);
  }

  // Handle Messages[sym] = rules — replace all message DownValues for
  // `sym` (entries on `MessageName` whose first slot SameQ-matches sym)
  // with the rules in the RHS list. Each rule like `sym::tag :> "text"`
  // (i.e. `RuleDelayed[MessageName[sym, tag], "text"]`) is replayed via
  // SetDelayed so it lands as a regular MessageName DownValue.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "Messages"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym_name) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    if refuses_rule_list(func_name, sym_name, &rhs_value) {
      return Ok(rhs_value);
    }
    // Filter MessageName DownValues, keeping only entries whose slot-0
    // SameQ literal does NOT equal `sym_name`.
    crate::FUNC_DEFS.with(|m| {
      let mut map = m.borrow_mut();
      if let Some(defs) = map.get_mut("MessageName") {
        defs.retain(|rule| {
          let (params, conds, ..) = rule.parts();
          let slot0_literal = conds.iter().find_map(|c| {
            if let Some(Expr::Comparison {
              operands,
              operators,
            }) = c
              && operators.len() == 1
              && matches!(operators[0], ComparisonOp::SameQ)
              && operands.len() == 2
              && let Expr::Identifier(name) = &operands[0]
              && !params.is_empty()
              && name == &params[0]
            {
              Some(operands[1].clone())
            } else {
              None
            }
          });
          !matches!(&slot0_literal,
            Some(Expr::Identifier(s)) if s == sym_name)
        });
      }
    });
    // Replay each rule as an individual SetDelayed/Set so the rule LHS
    // re-installs as a MessageName DownValue.
    let rule_items: Vec<Expr> = match &rhs_value {
      Expr::List(items) => items.to_vec(),
      _ => vec![],
    };
    for item in &rule_items {
      let (pat, body, is_delayed) = match item {
        Expr::Rule {
          pattern,
          replacement,
        } => ((**pattern).clone(), (**replacement).clone(), false),
        Expr::RuleDelayed {
          pattern,
          replacement,
        } => ((**pattern).clone(), (**replacement).clone(), true),
        _ => continue,
      };
      let unwrapped = match &pat {
        Expr::FunctionCall { name: pn, args: pa }
          if pn == "HoldPattern" && pa.len() == 1 =>
        {
          pa[0].clone()
        }
        _ => pat.clone(),
      };
      if is_delayed {
        set_delayed_ast(&unwrapped, &body)?;
      } else {
        set_ast(&unwrapped, &body)?;
      }
    }
    return Ok(rhs_value);
  }

  if matches!(lhs, Expr::FunctionCall { name, args }
    if name == "FormatValues" && args.len() == 1)
  {
    let value = evaluate_expr_to_expr(rhs)?;
    assign_format_values(lhs, &value)?;
    return Ok(value);
  }
  // `Format[pattern] = value` is `Format[pattern] := value` with the value
  // computed now.
  if matches!(lhs, Expr::FunctionCall { name, args }
    if name == "Format" && matches!(args.len(), 1 | 2))
  {
    let value = evaluate_expr_to_expr(rhs)?;
    store_definition(lhs, &value, false)?;
    return Ok(value);
  }

  // Handle NValues[sym] = rules / NValues[sym] := rules — store
  // the rule list directly into N_VALUES under sym, stripping any
  // outer HoldPattern wrappers so the LHS round-trips. Each rule's
  // pattern is kept verbatim (Wolfram does the same: arbitrary
  // user-written LHS patterns flow through `NValues[sym] = …`).
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "NValues"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym_name) = &lhs_args[0]
  {
    let wrapped_rhs = wrap_rule_lhs_in_holdpattern(rhs);
    let rhs_value = evaluate_expr_to_expr(&wrapped_rhs)?;
    if refuses_rule_list(func_name, sym_name, &rhs_value) {
      return Ok(rhs_value);
    }
    let rule_items: Vec<Expr> = match &rhs_value {
      Expr::List(items) => items.to_vec(),
      _ => vec![],
    };
    let mut entries: Vec<(Expr, Expr, bool)> = Vec::new();
    for item in &rule_items {
      let (pat, rep) = match item {
        Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        } => ((**pattern).clone(), (**replacement).clone()),
        _ => continue,
      };
      let unwrapped_pat = match &pat {
        Expr::FunctionCall { name: pn, args: pa }
          if pn == "HoldPattern" && pa.len() == 1 =>
        {
          pa[0].clone()
        }
        _ => pat.clone(),
      };
      entries.push((unwrapped_pat, rep, true));
    }
    N_VALUES.with(|m| {
      let mut map = m.borrow_mut();
      map.insert(sym_name.clone(), entries);
    });
    return Ok(rhs_value);
  }

  // Handle DownValues: f[val1, val2, ...] = rhs
  // Store as a function definition with literal-match conditions
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
  {
    // Resolve Module-scoped unique symbols (e.g. f → f$1)
    let func_name = &resolve_func_name(func_name);

    // An argument that is no valid pattern is reported and matches nothing.
    crate::evaluator::pattern_matching::report_invalid_repetition(lhs);
    // A symbol that stands for `2.5` or `a + b` names no function.
    if let Some((head, shown)) = protected_value_call(func_name, lhs) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("Set::write: Tag {head} in "),
        &shown,
        " is Protected.",
      ));
      let value = evaluate_expr_to_expr(rhs)?;
      return Ok(value);
    }

    // A DownValue may not be attached to a Protected head — wolframscript
    // emits `Set::write` (naming the tag and the whole left-hand side) and
    // returns the right-hand side without storing anything.
    if is_downvalue_head_protected(func_name) {
      let rhs_value = evaluate_expr_to_expr(rhs)?;
      // (Laid out in 2D, so named for the assignment that is made.)
      let tag = if DELAYED_PART_ASSIGNMENT.with(std::cell::Cell::get).0 {
        "SetDelayed"
      } else {
        "Set"
      };
      emit_part_message(&crate::syntax::format_message_with_expr(
        &format!("{tag}::write: Tag {func_name} in "),
        &lhs_with_evaluated_args(lhs),
        " is Protected.",
      ));
      return Ok(rhs_value);
    }

    // Build param names, dispatch conditions, and (for a `{…}` list-pattern
    // argument) body substitutions — the same per-argument analysis
    // `set_delayed_ast` uses, so a pattern variable nested inside a list
    // argument (`f[z_, {{b1_, t1_}, …}] = …`) is destructured here too,
    // rather than being swallowed whole into one unmatched synthetic
    // parameter (which left it unbound in the stored rule).
    let (
      mut params,
      mut conditions,
      defaults,
      heads,
      blank_types,
      body_substitutions,
      _inline_opts_defaults,
      written_args,
    ) = downvalue_arg_info(func_name, lhs_args, false)?;

    // Evaluate the right-hand side once, exactly as written — the pattern
    // variables nested inside a list argument (`b1`, `t1`, …) are still
    // free, unbound symbols at this point (the same as a top-level pattern
    // variable would be), so this must run *before* the list-destructuring
    // substitutions below: substituting first would evaluate `Part[…]` on
    // the synthetic list parameter while it is still unbound, which is not
    // a valid Part (it has no list to index yet) and would raise a spurious
    // `Part::partd` message. Apply the substitutions to the already
    // *evaluated* result instead — the `Set` counterpart of how
    // `set_delayed_ast` applies them to its (unevaluated) body — so a
    // destructured leaf variable reads back as the `Part[…]` accessor into
    // the bound list parameter rather than a bare, never-substituted symbol.
    let rhs_value_raw = evaluate_expr_to_expr(rhs)?;
    let written = WrittenRule {
      lhs: call(func_name.as_str(), written_args),
      rhs: rhs_value_raw.clone(),
      delayed: false,
    };
    let rhs_value = body_substitutions.iter().fold(
      rhs_value_raw,
      |acc, (name, replacement)| {
        crate::syntax::substitute_variable(&acc, name, replacement)
      },
    );

    constrain_repeated_params(
      &mut params,
      &mut conditions,
      &heads,
      &blank_types,
    );

    // Pure literal-argument definition `f[lit, …] = value` (every argument is
    // a literal matched by SameQ, no pattern blanks) — the memoization idiom
    // `f[x_] := f[x] = …`. Store it in the O(1) MEMO_VALUES cache rather than
    // accumulating thousands of FUNC_DEFS overloads (which made memoized
    // recursion O(n²) under linear dispatch). DownValues merges these back.
    // Only divert genuine user-defined functions to the memoization cache.
    // Builtin heads (NumericQ[a]=True, MessageName/`f::usage`, Format, Default,
    // Options, N, …) keep their literal definitions in FUNC_DEFS, where the
    // dedicated builtin lookups read them directly; routing those aside would
    // break NumericQ value declarations, usage messages, etc. The memoization
    // idiom (`f[x_] := f[x] = …`) only ever applies to user functions.
    let is_builtin_head =
      !get_builtin_attributes(func_name.as_str()).is_empty();
    // Every condition must be a literal-argument SameQ (`_dvN === value`) —
    // not just any `===` comparison shape. A `{…}` list-pattern argument
    // (including the trivial no-variables case, `f[{}] = …`) also lowers to
    // a `SameQ` comparison here (`Length[_lpN] === 0`), but that condition
    // names a derived expression, not the parameter slot itself, so
    // `condition_is_literal_arg`'s stricter check (operand 0 is exactly
    // `Identifier(params[i])`) is required to tell the two apart; the
    // looser check previously here treated `Length[_lpN] === 0` as if `0`
    // were the call's actual argument, corrupting the memoized key.
    let all_literal_sameq = !is_builtin_head
      // The cache is read first, but up values precede any definition.
      && !super::stored_rule::has_up_values(func_name)
      && !conditions.is_empty()
      && conditions.iter().all(|c| {
        c.as_ref()
          .is_some_and(|c| condition_is_literal_arg(&params, c))
      });
    if all_literal_sameq {
      let mut arg_exprs = Vec::with_capacity(conditions.len());
      for c in &conditions {
        if let Some(Expr::Comparison { operands, .. }) = c
          && operands.len() == 2
        {
          arg_exprs.push(operands[1].clone());
        }
      }
      if arg_exprs.len() == conditions.len() {
        // Shared, so every read of `f[lit]` copies a pointer and sees the
        // mark of an earlier read that found the value fully evaluated.
        let mut rhs_value = rhs_value;
        crate::evaluator::core_eval::share_large_lists(&mut rhs_value, 0);
        // So is a delayed definition for the same literal arguments
        // (`f[1] := 2; f[1] = 3` leaves only `f[1] = 3`).
        crate::FUNC_DEFS.with(|m| {
          if let Some(entry) = m.borrow_mut().get_mut(func_name.as_str()) {
            entry.retain(|rule| {
              let (p, c, ..) = rule.parts();
              literal_rule_args(p, c).is_none_or(|stored| {
                stored.len() != arg_exprs.len()
                  || !stored.iter().zip(&arg_exprs).all(|(a, b)| {
                    crate::evaluator::pattern_matching::expr_equal(a, b)
                  })
              })
            });
          }
        });
        crate::MEMO_VALUES.with(|m| {
          let mut map = m.borrow_mut();
          let cache = map.entry(func_name.clone()).or_default();
          cache.insert(
            crate::definition_memo_key(&arg_exprs),
            (arg_exprs, rhs_value.clone()),
          );
        });
        // Like a symbol's value, the value is stored as already evaluated:
        // reading `f[lit]` before anything changes must not put a long
        // result through `Times` and `Plus` term by term again. Not one
        // that mentions `f` itself (`f[1] = g[f[1]]` recurses when read),
        // nor one the list destructuring above rewrote.
        if body_substitutions.is_empty()
          && let Expr::FunctionCall { args: items, .. } | Expr::List(items) =
            &rhs_value
          && items.is_shared()
          && !crate::syntax::mentions_symbol(&rhs_value, func_name)
        {
          items.mark_evaluated(
            if crate::evaluator::core_eval::mentions_only_protected_symbols(
              &rhs_value,
            ) {
              crate::epoch::current_protected_epoch()
            } else {
              crate::epoch::current_epoch()
            },
            crate::evaluator::core_eval::owner_tag(&rhs_value),
          );
        }
        return Ok(rhs_value);
      }
    }

    insert_down_value(
      func_name,
      StoredRule::new((
        params,
        conditions,
        defaults,
        heads,
        blank_types,
        rhs_value.clone(),
      ))
      .written_as(written),
      suppress_specificity_sort(),
    );

    return Ok(rhs_value);
  }

  // Handle destructuring assignment: {a, b, c} = {1, 2, 3}
  if let Expr::List(lhs_items) = lhs {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    if let Expr::List(rhs_items) = &rhs_value {
      if lhs_items.len() == rhs_items.len() {
        for (l, r) in lhs_items.iter().zip(rhs_items.iter()) {
          set_ast(l, r)?;
        }
        // Re-evaluate the RHS in the post-assignment environment so
        // references to the freshly-bound variables resolve to their
        // new values. Wolfram returns the RHS-after-substitution:
        //   {a, b, {c, {d}}} = {1, 2, {{c1, c2}, {a}}}
        //     → {1, 2, {{c1, c2}, {1}}}
        // (the trailing `{a}` becomes `{1}` because `a` was just
        // bound to 1).
        return evaluate_expr_to_expr(&rhs_value);
      }
      emit_part_message(&format!(
        "Set::shape: Lists {} and {} are not the same shape.",
        expr_to_string(lhs),
        expr_to_string(&rhs_value)
      ));
    } else {
      emit_part_message(&format!(
        "Set::shape: Lists {} and {} are not the same shape.",
        expr_to_string(lhs),
        expr_to_string(&rhs_value)
      ));
    }
    return Ok(rhs_value);
  }

  // SubValue form: `f[a][b] = rhs` (also deeper nestings like `f[a][b][c]`).
  // Mathematica stores these under SubValues[f] and they fire when exactly
  // `f[a][b]` is evaluated. `set_delayed_ast` already installs a genuine
  // subvalue rule for `:=`; mirror that here for `=`, evaluating the
  // right-hand side immediately (as any other `Set` does) rather than
  // storing it as a held body — this is what lets curried DownValue-style
  // definitions like `f[1][{x_,y_}] = {x-y,x+y}/2.` (the Demonstrations
  // idiom for a family of point-transform functions) actually fire on
  // later calls instead of leaving them unevaluated.
  if let Expr::CurriedCall { .. } = lhs {
    let evaluated_lhs = evaluated_curried_lhs(lhs)?;
    if matches!(evaluated_lhs, Expr::FunctionCall { .. }) {
      return set_ast(&evaluated_lhs, rhs);
    }
    if has_pattern_head(&evaluated_lhs) {
      let rhs_value = evaluate_expr_to_expr(rhs)?;
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "Set::nosym: ",
        &evaluated_lhs,
        " does not contain a symbol to attach a rule to.",
      ));
      return Ok(rhs_value);
    }
    let outer_head = if let Expr::CurriedCall { func, .. } = &evaluated_lhs {
      let mut inner = func.as_ref();
      loop {
        match inner {
          Expr::CurriedCall { func: f2, .. } => inner = f2.as_ref(),
          Expr::FunctionCall { name, .. } => break Some(name.clone()),
          _ => break None,
        }
      }
    } else {
      None
    };
    if let Some(path) = association_path(lhs) {
      return set_ast(&path, rhs);
    }
    if let Some(tag) = protected_operator_tag(&evaluated_lhs) {
      let rhs_value = evaluate_expr_to_expr(rhs)?;
      emit_part_message(&crate::syntax::format_message_with_expr(
        &format!("Set::write: Tag {tag} in "),
        &evaluated_lhs,
        " is Protected.",
      ));
      return Ok(rhs_value);
    }
    if let Some(head) = outer_head {
      let rhs_value = evaluate_expr_to_expr(rhs)?;
      SUB_VALUES.with(|m| {
        let mut m = m.borrow_mut();
        let rules = m.entry(head).or_default();
        let written = WrittenRule {
          lhs: evaluated_lhs.clone(),
          rhs: rhs_value.clone(),
          delayed: false,
        };
        install_sub_value(rules, evaluated_lhs, rhs_value.clone(), written);
      });
      return Ok(rhs_value);
    }
  }

  // A `Times` chain on the LHS most often isn't an attempt at real
  // algebra — it's two statements a missing `;` glued together (e.g.
  // `While[…]\nvecLEN = Length[vecBASIS];` parses as
  // `Times[While[…], vecLEN] = Length[vecBASIS]` since `=` binds looser
  // than implicit multiplication). `Set` holds its first argument but
  // still evaluates that argument's own arguments, so wolframscript runs
  // every factor (the `While` included, for its side effects) and only
  // then rejects the assignment itself with `Set::write` — naming the
  // Protected `Times` tag and the *evaluated* left-hand side, e.g.
  // `Tag Times in Null vecLEN is Protected.` Nothing is assigned: the
  // target keeps whatever value it had, and `Set` returns the right-hand
  // side.
  if let Expr::BinaryOp {
    op: BinaryOperator::Times,
    ..
  } = lhs
  {
    // wolframscript evaluates the right-hand side first (`Set` is
    // HoldFirst, so only the left-hand side waits), which is observable
    // when a factor has side effects: in `q = 0; While[q < 3, q++] z = q`
    // the `q` on the right is still 0.
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    // The factors are sorted (Times is Orderless) but neither multiplied
    // out nor flattened: `8 50. Sin[x] = 3` names `8 50. Sin[x]`, and with
    // `y = a b`, `y c = 1` names `(a b) c`.
    emit_part_message(&crate::syntax::format_message_with_expr(
      "Set::write: Tag Times in ",
      &evaluated_arithmetic_lhs(lhs),
      " is Protected.",
    ));
    return Ok(rhs_value);
  }

  // A LHS built from an operator like `+`, `*`, `^` (e.g. `2 x = 5`,
  // written without a separating `;` after a prior statement so the
  // parser reads it as `Times[prior, x] = 5`) attempts to install a
  // DownValue on the corresponding built-in (`Plus`, `Times`, `Power`,
  // …), which is Protected. wolframscript doesn't abort the
  // calculation for this — it emits `Set::write` (naming the tag and
  // the whole left-hand side) and returns the right-hand side, leaving
  // the assignment un-done. Mirror `set_delayed_ast`'s handling of the
  // same shape for `:=` so a stray missing semicolon doesn't take down
  // everything after it.
  if let Expr::BinaryOp { op, .. } = lhs {
    use BinaryOperator as B;
    let tag = match op {
      B::Plus | B::Minus => Some("Plus"),
      B::Times | B::Divide => Some("Times"),
      B::Power => Some("Power"),
      _ => None,
    };
    if let Some(t) = tag
      && get_builtin_attributes(t).contains(Attributes::Protected)
    {
      let rhs_value = evaluate_expr_to_expr(rhs)?;
      emit_part_message(&crate::syntax::format_message_with_expr(
        &format!("Set::write: Tag {t} in "),
        &evaluated_arithmetic_lhs(lhs),
        " is Protected.",
      ));
      return Ok(rhs_value);
    }
  }

  // Any other operator node on the LHS (`a /. b = 1`, `(f & ) = 1`, …)
  // names a Protected built-in head, and a number or string is a raw object:
  // wolframscript rejects both with a message and returns the right-hand
  // side, without aborting the surrounding computation.
  let raw = matches!(
    lhs,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
  );
  let head = crate::evaluator::pattern_matching::get_expr_head(lhs);
  if raw || get_builtin_attributes(&head).contains(Attributes::Protected) {
    let rhs_value = evaluate_expr_to_expr(rhs)?;
    crate::emit_message(&if raw {
      crate::syntax::format_message_slots(
        "Set::setraw: Cannot assign to raw object {}.",
        &[lhs],
      )
    } else {
      crate::syntax::format_message_with_expr(
        &format!("Set::write: Tag {head} in "),
        &lhs_with_evaluated_args(lhs),
        " is Protected.",
      )
    });
    return Ok(rhs_value);
  }

  Err(InterpreterError::EvaluationError(
    "First argument of Set must be an identifier, part extract, or function call".into(),
  ))
}

/// Evaluate the non-pattern arguments of a curried assignment LHS like
/// `Y[Np][t_]`, at every level of the chain, leaving pattern arguments
/// (`t_`, `x_Integer`, …) untouched. Mirrors how a plain `f[a] := body`
/// already evaluates a literal, non-pattern argument before storing the
/// rule (see the `SameQ` condition built for that case above) — the
/// curried form needs the same treatment so `n = 5; Y[n][t_] := 1` keys
/// the stored rule on `Y[5]`, not on the symbol `n`.
fn evaluate_curried_lhs_non_pattern_parts(
  expr: &Expr,
) -> Result<Expr, InterpreterError> {
  match expr {
    Expr::CurriedCall { func, args } => {
      let new_func = evaluate_curried_lhs_non_pattern_parts(func)?;
      let mut new_args = Vec::with_capacity(args.len());
      for a in args {
        if crate::evaluator::pattern_matching::contains_pattern(a) {
          new_args.push(a.clone());
        } else {
          new_args.push(evaluate_expr_to_expr(a)?);
        }
      }
      Ok(Expr::CurriedCall {
        func: Box::new(new_func),
        args: new_args,
      })
    }
    Expr::FunctionCall { name, args } => {
      let mut new_args = Vec::with_capacity(args.len());
      for a in args {
        if crate::evaluator::pattern_matching::contains_pattern(a) {
          new_args.push(a.clone());
        } else {
          new_args.push(evaluate_expr_to_expr(a)?);
        }
      }
      Ok(Expr::FunctionCall {
        name: name.clone(),
        args: new_args.into(),
      })
    }
    other => Ok(other.clone()),
  }
}

/// What the left-hand side `f[a][b]` of an assignment names once its head is
/// evaluated: after `f[x_] := g[x]` the definition `f[x_][y_] := …` belongs
/// to `g[x_][y_]`. Only heads of symbols that are not built in can have such
/// values.
pub(crate) fn evaluated_curried_lhs(
  lhs: &Expr,
) -> Result<Expr, InterpreterError> {
  let parts = evaluate_curried_lhs_non_pattern_parts(lhs)?;
  let mut inner = &parts;
  while let Expr::CurriedCall { func, .. } = inner {
    inner = func;
  }
  match inner {
    Expr::FunctionCall { name, .. }
      if !crate::evaluator::functions::is_builtin_symbol(name) => {}
    _ => return Ok(parts),
  }
  let Expr::CurriedCall { func, args } = &parts else {
    return Ok(parts);
  };
  let head = evaluate_expr_to_expr(func)?;
  Ok(match &head {
    Expr::Identifier(symbol) | Expr::Constant(symbol) => {
      call(symbol, args.clone())
    }
    _ => Expr::CurriedCall {
      func: Box::new(head),
      args: args.clone(),
    },
  })
}

/// The pattern at the bottom of a curried left-hand side: `(x_)[y_]` has no
/// symbol a rule could be attached to.
fn has_pattern_head(lhs: &Expr) -> bool {
  let mut inner = lhs;
  while let Expr::CurriedCall { func, .. } = inner {
    inner = func;
  }
  !matches!(inner, Expr::FunctionCall { name, .. } if name != "Pattern" && name != "Blank")
    && crate::evaluator::pattern_matching::contains_pattern(inner)
    && matches!(
      crate::evaluator::pattern_matching::get_expr_head(inner).as_str(),
      "Pattern" | "Blank"
    )
}

/// The body stored for a delayed definition `lhs := Evaluate[inner]`: the
/// evaluated `inner`, since `Evaluate` forces evaluation inside the held
/// right-hand side. Any other body is returned unchanged.
pub fn evaluate_forced_body(body: Expr) -> Result<Expr, InterpreterError> {
  match crate::evaluator::core_eval::evaluate_wrapper_args(&body) {
    Some([inner]) => evaluate_expr_to_expr(inner),
    _ => Ok(body),
  }
}

/// Handle SetDelayed[f[patterns...], body] — stores a function definition.
/// This handles cases that the PEG FunctionDefinition rule doesn't parse,
/// such as list-pattern arguments: f[{x_Integer, y_Integer}] := body.
pub fn set_delayed_ast(
  lhs: &Expr,
  body: &Expr,
) -> Result<Expr, InterpreterError> {
  store_definition(lhs, body, true)
}

/// [`set_delayed_ast`], which also stores the definitions `Set` hands it
/// with the value already computed; those are not `delayed`.
fn store_definition(
  lhs: &Expr,
  body: &Expr,
  delayed: bool,
) -> Result<Expr, InterpreterError> {
  let lhs = &normalize_symbol_lhs(lhs);
  // `s[[i]] := rhs` puts `rhs` unevaluated into that position; the symbol's
  // value evaluates it whenever it is used.
  if matches!(lhs, Expr::Part { .. })
    || matches!(lhs, Expr::FunctionCall { name, args } if name == "Part" && args.len() >= 2)
  {
    DELAYED_PART_ASSIGNMENT.with(|c| c.set((true, false)));
    let result = assign_part(lhs, body, true);
    let (_, failed) = DELAYED_PART_ASSIGNMENT.with(std::cell::Cell::get);
    DELAYED_PART_ASSIGNMENT.with(|c| c.set((false, false)));
    result?;
    return Ok(Expr::Identifier(
      if failed { "$Failed" } else { "Null" }.to_string(),
    ));
  }
  if reports_default_of_no_symbol(lhs) {
    return Ok(Expr::Identifier("$Failed".to_string()));
  }
  // A number or string is a raw object, and a slot has the Protected head
  // Slot: nothing is defined.
  if matches!(
    lhs,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
  ) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "SetDelayed::setraw: Cannot assign to raw object ",
      lhs,
      ".",
    ));
    return Ok(Expr::Identifier("$Failed".to_string()));
  }
  if matches!(lhs, Expr::Slot(_)) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "SetDelayed::write: Tag Slot in ",
      lhs,
      " is Protected.",
    ));
    return Ok(Expr::Identifier("$Failed".to_string()));
  }
  let body = &evaluate_forced_body(body.clone())?;
  // An upvalue on `SetDelayed` claims the definition before it is stored —
  // the delayed counterpart of the `Set` check in `set_ast`.
  if let UpvalueOutcome::Claimed(result) =
    try_assignment_upvalue("SetDelayed", lhs, body)
  {
    return result;
  }
  // `{l1, l2, …} := {r1, r2, …}` defines each pair (unevaluated, so the
  // right-hand side must be written as a list of the same length).
  if let Expr::List(targets) = lhs {
    if let Expr::List(values) = body
      && values.len() == targets.len()
    {
      for (target, value) in targets.iter().zip(values.iter()) {
        set_delayed_ast(target, value)?;
      }
      return Ok(null_expr());
    }
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "SetDelayed::shape: Lists ".to_string(),
      ),
      crate::syntax::MessagePiece::Expr(lhs),
      crate::syntax::MessagePiece::Text(" and ".to_string()),
      crate::syntax::MessagePiece::Expr(body),
      crate::syntax::MessagePiece::Text(" are not the same shape.".to_string()),
    ]));
    return Ok(Expr::Identifier("$Failed".to_string()));
  }
  // `N[target, …] := body` is an NValue of the target's symbol; the body
  // is evaluated each time the rule fires.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "N"
    && (1..=2).contains(&lhs_args.len())
  {
    return Ok(if store_n_value(lhs_args, body.clone(), delayed)? {
      null_expr()
    } else {
      id_expr("$Failed")
    });
  }

  if let Some((root, _)) = chained_key_target(lhs)
    && crate::symbol_holds_association(root)
    && let Some(target) = target_in_value(lhs)?
  {
    return set_delayed_ast(&target, body);
  }

  // Single-bracket part assignment on an existing Association:
  //   a[k] := v   when `a` is bound to an Association
  // The delayed counterpart of the `Set` branch in `set_ast`. A symbol
  // holding an association gains a key rather than a DownValue, even when
  // the key is written as a pattern — `s[n_Integer] := n + 100` stores the
  // entry `n_Integer :> n + 100`, which no `s[5]` lookup ever matches.
  if let Expr::FunctionCall {
    name: head_name,
    args: head_args,
  } = lhs
    && let [.., last] = head_args.as_slice()
  {
    seed_system_variable(head_name);
    if crate::symbol_holds_association(head_name) {
      let keys = head_args
        .iter()
        .map(evaluate_expr_to_expr)
        .collect::<Result<Vec<_>, _>>()?;
      // The value carries the `key :> value` marker so every lookup
      // evaluates it afresh, the way a delayed entry is meant to.
      let entry =
        rule_delayed_expr(keys.last().unwrap_or(last).clone(), body.clone());
      match crate::set_association_path(head_name, &keys, entry) {
        crate::KeyPath::Set => return Ok(null_expr()),
        crate::KeyPath::Missing(key) => {
          report_missing_key("SetDelayed", &key);
          return Ok(fail_expr());
        }
        crate::KeyPath::NoAssociation => {}
      }
    }
  }

  // Early reject: `a + b := c` / `a * b := c` / `a^b := c` etc.
  // attempt to install DownValues on the corresponding built-in
  // (`Plus`, `Times`, `Power`, …) which are Protected.
  // wolframscript emits `SetDelayed::write: Tag <op> in <lhs> is
  // Protected.` and returns `$Failed`. Detect the BinaryOp head
  // here so the message and return value match.
  if let Expr::BinaryOp { op, .. } = lhs {
    use BinaryOperator as B;
    let tag = match op {
      B::Plus | B::Minus => Some("Plus"),
      B::Times | B::Divide => Some("Times"),
      B::Power => Some("Power"),
      _ => None,
    };
    if let Some(t) = tag
      && get_builtin_attributes(t).contains(Attributes::Protected)
    {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("SetDelayed::write: Tag {t} in "),
        &evaluated_arithmetic_lhs(lhs),
        " is Protected.",
      ));
      return Ok(fail_expr());
    }
  }

  // Unwrap nested Conditions on LHS:
  //   f[x_] /; a /; b := body → SetDelayed[Condition[Condition[f[x_], a], b], body]
  // Collect each condition and keep unwrapping until the LHS is no longer a Condition.
  let mut lhs_stripped = lhs;
  let mut lhs_conditions: Vec<Expr> = Vec::new();
  while let Expr::FunctionCall { name, args } = lhs_stripped {
    if name == "Condition" && args.len() == 2 {
      lhs_conditions.push(args[1].clone());
      lhs_stripped = &args[0];
    } else {
      break;
    }
  }
  // The conditions appear in reverse order (outermost first), so reverse to
  // get the left-to-right source order.
  lhs_conditions.reverse();
  let lhs = lhs_stripped;

  // Unwrap nested Conditions on RHS:
  //   f[x_] := body /; a /; b → SetDelayed[f[x_], Condition[Condition[body, a], b]]
  let mut body_stripped = body;
  let mut rhs_conditions: Vec<Expr> = Vec::new();
  while let Expr::FunctionCall { name, args } = body_stripped {
    if name == "Condition" && args.len() == 2 {
      rhs_conditions.push(args[1].clone());
      body_stripped = &args[0];
    } else {
      break;
    }
  }
  rhs_conditions.reverse();
  // The definition with its guards where they were given, for `head`.
  let written = |head: Expr| WrittenRule {
    lhs: with_conditions(head, &lhs_conditions),
    rhs: with_conditions(body_stripped.clone(), &rhs_conditions),
    delayed,
  };
  let body = body_stripped;

  // A named left-hand side, `a : f[x_] := body`, defines `f` (not `Pattern`)
  // and binds `a` to the matched call in `body`.
  let body_with_alias;
  let mut named = None;
  let (lhs, body) = match unwrap_named_lhs(lhs) {
    Some((alias, inner)) => {
      named = Some(alias);
      let matched = pattern_vars_to_values(inner);
      body_with_alias =
        crate::syntax::substitute_variable(body, alias, &matched);
      (inner, &body_with_alias)
    }
    None => (lhs, body),
  };

  // Combine all conditions into a single And[..] expression.
  let mut all_conditions: Vec<Expr> = Vec::new();
  all_conditions.extend(lhs_conditions.iter().cloned());
  all_conditions.extend(rhs_conditions.iter().cloned());
  let combined = match all_conditions.len() {
    0 => None,
    1 => Some(all_conditions.into_iter().next().unwrap()),
    _ => Some(call("And", all_conditions)),
  };
  let body_condition = combined.as_ref();

  // Handle Attributes[f] := value — set attributes on symbol f
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "Attributes"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym_name) | Expr::Constant(sym_name) = &lhs_args[0]
  {
    // SetDelayed still evaluates the RHS for Attributes
    let rhs_value = evaluate_expr_to_expr(body)?;
    // SetDelayed returns Null, or $Failed where the value names no
    // attributes.
    let known = crate::quietly(|| get_attributes(&rhs_value)).is_some();
    let result = set_attributes_from_value(sym_name, &rhs_value);
    if !known || matches!(&result, Expr::Identifier(s) if s == "$Failed") {
      return Ok(fail_expr());
    }
    return Ok(null_expr());
  }

  if matches!(lhs, Expr::FunctionCall { name, args }
    if name == "FormatValues" && args.len() == 1)
  {
    let value = evaluate_expr_to_expr(body)?;
    assign_format_values(lhs, &value)?;
    return Ok(null_expr());
  }

  // Handle `NValues[sym] := rules` — same store as the Set form,
  // but SetDelayed returns Null at top level.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "NValues"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym_name) = &lhs_args[0]
  {
    let wrapped_body = wrap_rule_lhs_in_holdpattern(body);
    let rhs_value = evaluate_expr_to_expr(&wrapped_body)?;
    let rule_items: Vec<Expr> = match &rhs_value {
      Expr::List(items) => items.to_vec(),
      _ => vec![],
    };
    let mut entries: Vec<(Expr, Expr, bool)> = Vec::new();
    for item in &rule_items {
      let (pat, rep) = match item {
        Expr::Rule {
          pattern,
          replacement,
        }
        | Expr::RuleDelayed {
          pattern,
          replacement,
        } => ((**pattern).clone(), (**replacement).clone()),
        _ => continue,
      };
      let unwrapped_pat = match &pat {
        Expr::FunctionCall { name: pn, args: pa }
          if pn == "HoldPattern" && pa.len() == 1 =>
        {
          pa[0].clone()
        }
        _ => pat.clone(),
      };
      entries.push((unwrapped_pat, rep, true));
    }
    N_VALUES.with(|m| {
      let mut map = m.borrow_mut();
      map.insert(sym_name.clone(), entries);
    });
    return Ok(null_expr());
  }

  // `Format[expr, FORM] := …` (or its UpSet/UpSetDelayed cousins) registers
  // FORM in `$PrintForms`/`$OutputForms` and stores the rule under
  // `FormatValues[head]` where `head` is the head symbol of `expr`.
  // The 1-arg form `Format[expr] := …` stores under `FormatValues[head]`
  // with the empty form name `""`, which `box_subexpr_via_user_rules`
  // treats as "applies to every form".
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "Format"
    && (lhs_args.len() == 1 || lhs_args.len() == 2)
  {
    let form_name = if lhs_args.len() == 2 {
      if let Expr::Identifier(name) = &lhs_args[1] {
        Some(name.clone())
      } else {
        None
      }
    } else {
      Some(String::new())
    };
    if let Some(form_name) = form_name {
      if !form_name.is_empty() {
        register_user_print_form(&form_name);
      }
      if let Some(head) = format_pattern_head(&lhs_args[0]) {
        let body = match body_condition {
          Some(cond) => call("Condition", vec![body.clone(), cond.clone()]),
          None => body.clone(),
        };
        store_format_rule(
          head,
          &form_name,
          lhs_args[0].clone(),
          body,
          written(lhs_args[0].clone()),
        );
      }
      return Ok(null_expr());
    }
  }

  // Handle DownValues[sym] := rules / SubValues[sym] := rules: replay each
  // rule via set_delayed_ast so dispatch picks them up.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && (func_name == "DownValues" || func_name == "SubValues")
    && lhs_args.len() == 1
    && let Expr::Identifier(sym_name) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(body)?;
    let clear_head = clear_replaced_values(func_name, sym_name);
    set_downvalues_from_rules(&rhs_value, clear_head)?;
    return Ok(null_expr());
  }

  // Handle Options[f] := rules — same as Options[f] = rules (SetDelayed
  // still evaluates the RHS to extract the rule list, which doesn't depend
  // on f's later state). OptionValue then looks up via FUNC_OPTIONS.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "Options"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym_name) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(body)?;
    set_options_from_value(sym_name, &rhs_value);
    crate::FUNC_OPTIONS_DELAYED.with(|m| {
      m.borrow_mut().insert(sym_name.clone());
    });
    return Ok(null_expr());
  }

  // Handle UpValues[sym] := rules — same as `UpValues[sym] = rules`.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "UpValues"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(body)?;
    return set_upvalues_from_rules(sym, &rhs_value);
  }

  // Handle OwnValues[sym] := rules — same as `OwnValues[sym] = rules`.
  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
    && func_name == "OwnValues"
    && lhs_args.len() == 1
    && let Expr::Identifier(sym) = &lhs_args[0]
  {
    let rhs_value = evaluate_expr_to_expr(body)?;
    return set_ownvalues_from_rules(sym, &rhs_value);
  }

  if let Expr::FunctionCall {
    name: func_name,
    args: lhs_args,
  } = lhs
  {
    // Resolve Module-scoped unique symbols (e.g. f → f$1)
    let func_name = &resolve_func_name(func_name);

    // An argument that is no valid pattern is reported and matches nothing.
    crate::evaluator::pattern_matching::report_invalid_repetition(lhs);
    // A symbol that stands for `2.5` or `a + b` names no function.
    if let Some((head, shown)) = protected_value_call(func_name, lhs) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("SetDelayed::write: Tag {head} in "),
        &shown,
        " is Protected.",
      ));
      return Ok(fail_expr());
    }

    // A DownValue may not be attached to a Protected head, whether the
    // attribute is built in (`Sin`, `C`, …) or was set by `Protect`.
    // wolframscript emits `SetDelayed::write` (not `::wrsym`) naming the
    // tag and the whole left-hand side, and returns `$Failed`.
    // Heads with a redirected per-symbol storage mechanism (NValues,
    // Messages, Format rules, …) are exempt — see
    // `is_value_redirect_head`.
    if is_downvalue_head_protected(func_name) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("SetDelayed::write: Tag {func_name} in "),
        &lhs_with_evaluated_args(lhs),
        " is Protected.",
      ));
      return Ok(fail_expr());
    }

    let (
      mut params,
      mut conditions,
      defaults,
      heads,
      blank_types,
      body_substitutions,
      inline_opts_defaults,
      written_args,
    ) = downvalue_arg_info(func_name, lhs_args, true)?;
    let head = call(func_name.as_str(), written_args);
    let written = written(match named {
      Some(alias) => call("Pattern", vec![id_expr(alias), head]),
      None => head,
    });

    // Apply all list-destructuring substitutions to an expression: each
    // element name is replaced with `Part[param, idx+1]`, except a named
    // trailing sequence pattern (`y___` or `y__`) which becomes
    // `Sequence@@Drop[param, idx]` so the body can splice in the tail.
    // Used for both the rule body AND any body-level `/;` guard, so a guard
    // like `… /; n1 > n2` over destructured elements is checked against the
    // bound `Part[_lp, i]` values rather than unbound symbols.
    let apply_list_substitutions = |expr: &Expr| -> Expr {
      let mut out = expr.clone();
      for (name, replacement) in &body_substitutions {
        out = crate::syntax::substitute_variable(&out, name, replacement);
      }
      out
    };
    let final_body = apply_list_substitutions(body);
    let body_condition_sub = body_condition.map(apply_list_substitutions);

    constrain_repeated_params(
      &mut params,
      &mut conditions,
      &heads,
      &blank_types,
    );

    // A body-level `/;` guard belongs to the whole rule, not to any one
    // argument, so it gets a condition slot of its own past the end of
    // `params` rather than borrowing a parameter's. Dispatch reads the
    // conditions as a set (`conditions.iter().flatten()`), so the guard is
    // checked either way; keeping it out of the parameter slots is what lets
    // the rule print — and replay through `DownValues[f] = …` — carrying its
    // guard, and what keeps it from being mistaken for a parameter the call
    // has to supply an argument for.
    if let Some(body_cond) = body_condition_sub.as_ref() {
      conditions.push(Some(body_cond.clone()));
    }

    // A delayed definition replaces an immediate one (`f[1] = 2; f[1] := 3`)
    // for the same literal arguments.
    if let Some(args) = literal_rule_args(&params, &conditions) {
      forget_memo_value(func_name, &args);
    }

    let position = insert_down_value(
      func_name,
      StoredRule::new((
        params,
        conditions,
        defaults,
        heads,
        blank_types,
        final_body,
      ))
      .written_as(written),
      // DownValues[f] := {...} keeps the order of the list.
      suppress_specificity_sort(),
    );

    crate::FUNC_DEFS.with(|m| {
      let defs = m.borrow();
      let rule_count = defs.get(func_name.as_str()).map_or(0, Vec::len);
      // Store inline OptionsPattern defaults, keeping in sync with FUNC_DEFS entries
      crate::FUNC_OPTS_INLINE.with(|oi| {
        let mut inline_map = oi.borrow_mut();
        let inline_entry =
          inline_map.entry(func_name.clone()).or_insert_with(Vec::new);
        // Ensure the inline_entry has the same length as the FUNC_DEFS entry
        while inline_entry.len() < rule_count {
          inline_entry.push(None);
        }
        // Set the inline defaults for this overload at the correct position
        if let Some(ref opts) = inline_opts_defaults {
          inline_entry[position] = Some(opts.clone());
        }
      });
    });

    return Ok(null_expr());
  }

  // Handle simple identifier assignment: a := expr (OwnValues)
  // Constants like Pi/E parse as `Expr::Constant` but are assignment
  // targets just like identifiers (subject to the Protected check).
  if let Expr::Identifier(var_name) | Expr::Constant(var_name) = lhs {
    if is_symbol_protected(var_name) {
      crate::emit_message(&format!(
        "SetDelayed::wrsym: Symbol {var_name} is Protected."
      ));
      // wolframscript returns `$Failed` (not `Null`) from a rejected
      // `SetDelayed`, unlike `Set`, which returns its right-hand side.
      return Ok(fail_expr());
    }
    // A `/; cond` clause (from the LHS or the RHS) makes a conditional own
    // value, `Condition[body, cond]`, re-checked at every access. A symbol
    // keeps all of them, in the order they were given (one with the same
    // condition is replaced), ahead of its unconditional value:
    // `x := {}; x := {1} /; c == 1; x := {2} /; c == 2` tries the two
    // guards and falls back to `{}`. See `conditional_own_values`.
    let existing = ENV.with(|e| match e.borrow().get(var_name) {
      Some(StoredValue::ExprVal(v)) => Some(v.clone()),
      _ => None,
    });
    let (mut rules, mut fallback) = match existing.as_ref() {
      Some(v) => match conditional_own_values(v) {
        Some((rules, fallback)) => (rules, fallback),
        None if is_condition_call(v) => (vec![v.clone()], None),
        None => (Vec::new(), Some(v.clone())),
      },
      None => (Vec::new(), None),
    };
    match body_condition {
      Some(cond) => {
        let rule = call("Condition", vec![body.clone(), cond.clone()]);
        let key = expr_to_string(cond);
        match rules.iter_mut().find(|r| {
          matches!(r, Expr::FunctionCall { args, .. }
            if expr_to_string(&args[1]) == key)
        }) {
          Some(slot) => *slot = rule,
          None => rules.push(rule),
        }
      }
      None => fallback = Some(body.clone()),
    }
    let stored = if rules.is_empty() {
      fallback.unwrap_or_else(|| body.clone())
    } else if rules.len() == 1 && fallback.is_none() {
      rules.remove(0)
    } else {
      let mut args = vec![Expr::List(rules.into())];
      args.extend(fallback);
      call(CONDITIONAL_OWN_VALUES, args)
    };
    // Store the unevaluated body — it will be re-evaluated each time the symbol is accessed
    note_delayed_own_value(var_name, delayed.then_some(&stored));
    ENV.with(|e| {
      e.borrow_mut_own_value(var_name)
        .insert(var_name.clone(), StoredValue::ExprVal(stored))
    });
    return Ok(null_expr());
  }

  // SubValue form: f[a][b] := rhs (also deeper nestings like f[a][b][c])
  // Mathematica stores these under SubValues[f] and they fire when exactly
  // f[a][b] is evaluated. Record the rule keyed by the outermost head so
  // `SubValues[f]` can return them.
  //
  // Like any other assignment LHS, the parts of `f[a][b]` that are not
  // themselves patterns get evaluated before the rule is stored — this is
  // what lets `n = 5; Y[n][t_] := 1` define a downvalue for `Y[5]` (a common
  // idiom for building an indexed family of functions), rather than storing
  // a rule keyed on the literal symbol `n`, which could never fire.
  if let Expr::CurriedCall { .. } = lhs {
    let evaluated_lhs = evaluated_curried_lhs(lhs)?;
    if matches!(evaluated_lhs, Expr::FunctionCall { .. }) {
      let conditional = match body_condition {
        Some(cond) => {
          call("Condition", vec![evaluated_lhs.clone(), cond.clone()])
        }
        None => evaluated_lhs.clone(),
      };
      return store_definition(&conditional, body, delayed);
    }
    if has_pattern_head(&evaluated_lhs) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        "SetDelayed::nosym: ",
        &evaluated_lhs,
        " does not contain a symbol to attach a rule to.",
      ));
      return Ok(fail_expr());
    }
    let outer_head = if let Expr::CurriedCall { func, .. } = &evaluated_lhs {
      let mut inner = func.as_ref();
      loop {
        match inner {
          Expr::CurriedCall { func: f2, .. } => inner = f2.as_ref(),
          Expr::FunctionCall { name, .. } => break Some(name.clone()),
          _ => break None,
        }
      }
    } else {
      None
    };
    if let Some(tag) = protected_operator_tag(&evaluated_lhs) {
      crate::emit_message(&crate::syntax::format_message_with_expr(
        &format!("SetDelayed::write: Tag {tag} in "),
        &evaluated_lhs,
        " is Protected.",
      ));
      return Ok(fail_expr());
    }
    if let Some(head) = outer_head {
      // The `/;` guard (from either side) wraps the stored body, which the
      // lookup checks with the bindings in place.
      let stored_body = match body_condition {
        Some(cond) => call("Condition", vec![body.clone(), cond.clone()]),
        None => body.clone(),
      };
      SUB_VALUES.with(|m| {
        let mut m = m.borrow_mut();
        let rules = m.entry(head).or_default();
        let written = written(evaluated_lhs.clone());
        install_sub_value(rules, evaluated_lhs, stored_body, written);
      });
      return Ok(null_expr());
    }
  }

  // Any other operator node names a protected head.
  let head = written_head(lhs);
  if get_builtin_attributes(&head).contains(Attributes::Protected) {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("SetDelayed::write: Tag {head} in "),
      lhs,
      " is Protected.",
    ));
    return Ok(fail_expr());
  }

  // Fallback: return symbolic form
  Ok(call("SetDelayed", vec![lhs.clone(), body.clone()]))
}

/// The head a symbol's own value is stored under when it has more than one
/// rule: `Internal`ConditionalOwnValues[{Condition[b1, c1], …}, fallback]`,
/// the conditional rules in the order they are tried and the optional
/// unconditional value.
pub(crate) const CONDITIONAL_OWN_VALUES: &str = "Internal`ConditionalOwnValues";

/// Remember the messages that evaluating the new value of a symbol showed.
pub(crate) fn note_own_value_messages(name: &str, messages: Vec<String>) {
  if !messages.is_empty() {
    OWN_VALUE_MESSAGES
      .with(|m| m.borrow_mut().insert(name.to_string(), messages));
  }
}

/// The messages that evaluating the current value of a symbol showed.
pub(crate) fn own_value_messages(name: &str) -> Vec<String> {
  OWN_VALUE_MESSAGES.with(|m| m.borrow().get(name).cloned().unwrap_or_default())
}

/// Remember that `name := value` gave the own value, or with no `value` that
/// the next one is given by `name = …`.
pub(crate) fn note_delayed_own_value(name: &str, value: Option<&Expr>) {
  OWN_VALUE_MESSAGES.with(|m| m.borrow_mut().remove(name));
  DELAYED_OWN_VALUES.with(|m| match value {
    Some(value) => {
      m.borrow_mut_unversioned()
        .insert(name.to_string(), value.clone());
    }
    None => {
      if m.borrow().contains_key(name) {
        m.borrow_mut_unversioned().remove(name);
      }
    }
  });
}

/// The conditional rules and the fallback of a stored own value written
/// with `CONDITIONAL_OWN_VALUES`.
pub(crate) fn conditional_own_values(
  stored: &Expr,
) -> Option<(Vec<Expr>, Option<Expr>)> {
  match stored {
    Expr::FunctionCall { name, args }
      if name == CONDITIONAL_OWN_VALUES && !args.is_empty() =>
    {
      let Expr::List(rules) = &args[0] else {
        return None;
      };
      Some((rules.to_vec(), args.get(1).cloned()))
    }
    _ => None,
  }
}

fn with_conditions(expr: Expr, conditions: &[Expr]) -> Expr {
  conditions.iter().fold(expr, |expr, condition| {
    call("Condition", vec![expr, condition.clone()])
  })
}

pub(crate) fn is_condition_call(e: &Expr) -> bool {
  matches!(e, Expr::FunctionCall { name, args }
    if name == "Condition" && args.len() == 2)
}

/// The rule `MakeBoxes[p, form] := Format[b, form]` as the one for `Format`
/// it is made from: `Format[p, form]`, or `Format[p]` where `form` is the
/// pattern `FormatType_`, and `b`.
fn format_of_boxes(lhs: &Expr, body: &Expr) -> Option<(Expr, Expr)> {
  let call_args = |e: &Expr, head: &str| match e {
    Expr::FunctionCall { name, args } if name == head && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    _ => None,
  };
  let (pattern, form) = call_args(lhs, "MakeBoxes")?;
  let (body, body_form) = call_args(body, "Format")?;
  let Expr::Identifier(body_form) = &body_form else {
    return None;
  };
  let args = match &form {
    Expr::Identifier(form) if form == body_form => {
      vec![pattern, Expr::Identifier(form.clone())]
    }
    Expr::Pattern {
      name, head: None, ..
    } if name == body_form => vec![pattern],
    _ => return None,
  };
  Some((call("Format", args), body))
}

/// Store `lhs ^:= body` or `sym /: lhs := body` (with `=`, if not `delayed`)
/// like `lhs := body`, where `lhs` is `Format[p]`, `N[p]`, `Default[p]`, … (or
/// the `MakeBoxes[…]` a `Format` rule is also listed as) with or without a
/// guard. Those belong to the symbol that `p` is for and are no up values.
/// `false` for any other left-hand side, and where they would not belong to
/// `tag`.
fn store_as_value_of_argument(
  lhs: &Expr,
  body: &Expr,
  delayed: bool,
  tag: Option<&str>,
) -> Result<bool, InterpreterError> {
  let boxes = format_of_boxes(lhs, body);
  let (lhs, body) = match &boxes {
    Some((lhs, body)) => (lhs, body),
    None => (lhs, body),
  };
  let mut target = lhs;
  while is_condition_call(target)
    && let Expr::FunctionCall { args, .. } = target
  {
    target = &args[0];
  }
  let Expr::FunctionCall { name, args } = target else {
    return Ok(false);
  };
  let takes = match name.as_str() {
    "Format" | "N" | "Default" => 1..=2,
    "MessageName" => 2..=3,
    "Options" | "Attributes" => 1..=1,
    _ => return Ok(false),
  };
  if !takes.contains(&args.len()) {
    return Ok(false);
  }
  let Some(head) = format_pattern_head(&args[0]) else {
    return Ok(false);
  };
  if tag.is_some_and(|tag| tag != head) {
    return Ok(false);
  }
  store_definition(lhs, body, delayed)?;
  Ok(true)
}

/// `FormatValues[sym] = rules`, where `lhs` is that call and the rules are
/// as [`super::definitions::format_values`] lists them. `false` for any other
/// left-hand side.
fn assign_format_values(
  lhs: &Expr,
  rules: &Expr,
) -> Result<bool, InterpreterError> {
  let Expr::FunctionCall { name, args } = lhs else {
    return Ok(false);
  };
  let [Expr::Identifier(sym)] = args.as_slice() else {
    return Ok(false);
  };
  if name != "FormatValues" {
    return Ok(false);
  }
  FORMAT_VALUES.with(|m| m.borrow_mut().remove(sym));
  clear_tagged_rules_of(sym, true);
  let Expr::List(rules) = rules else {
    return Ok(true);
  };
  for rule in rules {
    let Some((pattern, body, delayed)) =
      crate::functions::expr_form::rule_parts(rule)
    else {
      continue;
    };
    let pattern = match pattern {
      Expr::FunctionCall { name, args }
        if name == "HoldPattern" && args.len() == 1 =>
      {
        &args[0]
      }
      other => other,
    };
    if let Some((lhs, body)) = format_of_boxes(pattern, body) {
      // The boxes for every form come with the rule for the text.
      if matches!(&lhs, Expr::FunctionCall { args, .. } if args.len() == 2) {
        store_definition(&lhs, &body, delayed)?;
      }
      continue;
    }
    let mut pattern = pattern;
    let mut conditions = Vec::new();
    while is_condition_call(pattern)
      && let Expr::FunctionCall { args, .. } = pattern
    {
      conditions.insert(0, args[1].clone());
      pattern = &args[0];
    }
    let format = match pattern {
      Expr::FunctionCall { name, .. } if name == "Format" => pattern.clone(),
      Expr::FunctionCall { name, .. } if name == "MakeBoxes" => {
        let lhs = with_conditions(pattern.clone(), &conditions);
        tag_set_delayed_ast(&id_expr(sym), &lhs, body, !delayed)?;
        continue;
      }
      _ => call("Format", vec![pattern.clone()]),
    };
    store_definition(&with_conditions(format, &conditions), body, delayed)?;
  }
  Ok(true)
}

/// Add the rule of `Format[lhs, form] := body` to the FormatValues of `head`,
/// in the order SubValues are kept in too: the most specific first.
pub(crate) fn store_format_rule(
  head: String,
  form: &str,
  lhs: Expr,
  body: Expr,
  written: WrittenRule,
) {
  // Comparing rules can evaluate, so the table is not borrowed meanwhile.
  let mut rules: Vec<FormatValue> =
    FORMAT_VALUES.with(|m| m.borrow_mut().remove(&head).unwrap_or_default());
  let (mut same_form, mut others): (Vec<_>, Vec<_>) =
    rules.drain(..).partition(|(f, ..)| *f == form);
  let mut of_form: Vec<SubValue> =
    same_form.drain(..).map(|(_, l, b, w)| (l, b, w)).collect();
  install_sub_value(&mut of_form, lhs, body, written);
  others.extend(
    of_form
      .into_iter()
      .map(|(l, b, w)| (form.to_string(), l, b, w)),
  );
  FORMAT_VALUES.with(|m| m.borrow_mut().insert(head, others));
}

/// Add the SubValue rule `lhs :> body` (`f[a][b] := …`) to `rules`.
///
/// Redefining the same pattern replaces the old rule in place — matching
/// `DownValues`, and how a Demonstration's Manipulate body re-evaluates on
/// every control change, redefining each SubValue with an identical LHS on
/// every one of those re-evaluations. A condition makes a rule of its own:
/// `f[a_][t_] := 1 /; a > 0` and `f[a_][t_] := -1` both stay.
///
/// A new rule goes in front of the first rule it strictly specializes, the
/// way wolframscript orders them: `f[h[r_]][x_]` defined after `f[r_][x_]`
/// is still tried first, and so is a guarded `f[a_][x_] := … /; test`
/// after an unguarded `f[a_][x_]`. A rule whose guard the new one lacks
/// keeps its place.
pub(crate) fn install_sub_value(
  rules: &mut Vec<SubValue>,
  mut lhs: Expr,
  mut body: Expr,
  written: WrittenRule,
) {
  let written = std::rc::Rc::new(written);
  // Every call looks the rules up by copying them; a body holding a table
  // (an InterpolatingFunction's, say) is copied in O(1) once it is shared.
  crate::evaluator::core_eval::share_large_lists(&mut lhs, 0);
  crate::evaluator::core_eval::share_large_lists(&mut body, 0);
  let lhs_str = expr_to_string(&lhs);
  let condition = rhs_condition(&body);
  // Atoms that differ in place tell two left-hand sides apart without
  // printing every stored one.
  if let Some(idx) = rules.iter().position(|(l, b, _)| {
    !crate::evaluator::function_application::literal_atoms_differ(&lhs, l)
      && expr_to_string(l) == lhs_str
      && rhs_condition(b) == condition
  }) {
    rules[idx] = (lhs, body, written);
    return;
  }
  let groups = curried_argument_groups(&lhs);
  let position = groups.as_ref().and_then(|new_groups| {
    rules.iter().position(|(l, b, _)| {
      let guard_kept = match rhs_condition(b) {
        Some(g) => condition.as_ref() == Some(&g),
        None => true,
      };
      // A pattern-free rule with other atoms in place covers nothing new.
      let disjoint =
        crate::evaluator::function_application::literal_atoms_differ(&lhs, l)
          && !crate::evaluator::pattern_matching::contains_pattern(l);
      guard_kept
        && !disjoint
        && curried_argument_groups(l).is_some_and(|old_groups| {
          match structural_subsumes(new_groups, &old_groups) {
            Some(true) => true,
            // The same pattern with a guard the old rule lacks
            Some(false) => condition.is_some() && rhs_condition(b).is_none(),
            None => false,
          }
        })
    })
  });
  match position {
    Some(idx) => rules.insert(idx, (lhs, body, written)),
    None => rules.push((lhs, body, written)),
  }
}

/// The argument lists of a curried call `f[a…][b…]…`, outermost head's
/// first, each wrapped as one `Woxi`Group[…]` so whole left-hand sides can be
/// compared by [`structural_subsumes`].
fn curried_argument_groups(lhs: &Expr) -> Option<Vec<Expr>> {
  let mut groups = Vec::new();
  let mut cur = lhs;
  loop {
    match cur {
      Expr::CurriedCall { func, args } => {
        groups.push(call("Woxi`Group", args.clone()));
        cur = func;
      }
      Expr::FunctionCall { args, .. } => {
        groups.push(call("Woxi`Group", args.to_vec()));
        break;
      }
      _ => return None,
    }
  }
  groups.reverse();
  Some(groups)
}

/// The test of a right-hand side written `rhs /; test`, rendered.
fn rhs_condition(body: &Expr) -> Option<String> {
  match body {
    Expr::FunctionCall { name, args }
      if name == "Condition" && args.len() == 2 =>
    {
      Some(expr_to_string(&args[1]))
    }
    _ => None,
  }
}

/// Whether a list-pattern element needs an explicit `MatchQ` guard at
/// dispatch. A bare blank (`x_`, `_`, `x__`, `x___`) with no head constraint
/// matches anything, so no guard is needed. Anything else — a head-constrained
/// pattern (`x_Integer`), a literal (`0`, `"s"`), a `PatternTest`, or a nested
/// structural pattern — must be verified against the actual element.
fn element_needs_match_check(pat: &Expr) -> bool {
  match pat {
    Expr::Pattern { head, .. } => head.is_some(),
    Expr::PatternOptional { head, .. } => head.is_some(),
    _ => true,
  }
}

/// The `Part[base, idx+1]` / `Sequence@@Drop[base, idx]` expression that
/// extracts list element `idx` (0-based) from `base`. A trailing
/// `BlankSequence`/`BlankNullSequence` element binds to the spliced tail.
fn list_element_accessor(
  base: &Expr,
  idx: usize,
  is_trailing_seq: bool,
) -> Expr {
  if is_trailing_seq {
    call(
      "Apply",
      vec![
        id_expr("Sequence"),
        call("Drop", vec![base.clone(), Expr::Integer(idx as i128)]),
      ],
    )
  } else {
    call("Part", vec![base.clone(), Expr::Integer((idx + 1) as i128)])
  }
}

/// Recursively collect the variable bindings for a list pattern. `base` is the
/// expression that yields the current (sub)list — the param identifier at the
/// top level, a `Part[…]` deeper down. Each leaf named pattern maps to the
/// accessor expression that extracts its value; a nested list pattern recurses
/// so `{{a_, b_}, c_}` binds `a`, `b`, `c`. Structural validation is handled
/// separately by the element `MatchQ` guards, so this only produces bindings.
fn collect_list_pattern_bindings(
  patterns: &[Expr],
  base: &Expr,
  out: &mut Vec<(String, Expr)>,
) {
  let n = patterns.len();
  for (idx, pat) in patterns.iter().enumerate() {
    let (_, _, bt) = extract_pattern_info(pat);
    let is_trailing_seq = idx + 1 == n && bt >= 2;
    let accessor = list_element_accessor(base, idx, is_trailing_seq);
    if is_trailing_seq {
      let (name, _, _) = extract_pattern_info(pat);
      if !name.is_empty() {
        out.push((name, accessor));
      }
      continue;
    }
    collect_element_bindings(pat, &accessor, out);
  }
}

// Pattern-language heads describe *how* to match rather than *what* shape to
// match. Their arguments do not sit at fixed positions of the matched
// expression, so `collect_element_bindings` must not index into them.
use crate::evaluator::pattern_matching::is_pattern_construct_head;

/// Bindings contributed by the element pattern `pat`, whose matched value is
/// reached by `accessor`. Recurses through nested list patterns *and* through
/// constructor patterns (`f[p1, p2, …]`), so `g[{h[a_, b_]}] := …` binds `a`
/// and `b` the same way `g[{{a_, b_}}] := …` does.
fn collect_element_bindings(
  pat: &Expr,
  accessor: &Expr,
  out: &mut Vec<(String, Expr)>,
) {
  match pat {
    Expr::List(inner) => collect_list_pattern_bindings(inner, accessor, out),
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      // `x : sub` — bind `x` to the whole element, then keep destructuring
      // `sub` at the same position.
      if let Expr::Identifier(n) = &args[0] {
        out.push((n.clone(), accessor.clone()));
      }
      collect_element_bindings(&args[1], accessor, out);
    }
    // `sub /; test` and `HoldPattern[sub]` wrap without moving the position.
    Expr::FunctionCall { name, args }
      if (name == "Condition" || name == "HoldPattern") && !args.is_empty() =>
    {
      collect_element_bindings(&args[0], accessor, out);
    }
    // A constructor pattern: argument `j` of the pattern lines up with part
    // `j` of the matched expression. The element's `MatchQ` guard has already
    // established that the shapes agree by the time the body reads these.
    Expr::FunctionCall { name, args } if !is_pattern_construct_head(name) => {
      // A head pattern (`p_[n_]`) binds `p` to the head of the element.
      if name.contains('_') {
        let (head_name, _, _) =
          extract_pattern_info(&Expr::Identifier(name.clone()));
        if !head_name.is_empty() {
          out.push((head_name, call("Head", vec![accessor.clone()])));
        }
      }
      let n = args.len();
      // A sequence pattern (`__`/`___`) absorbs an unknown number of
      // arguments: everything before it still counts from the front, and
      // everything after it counts from the back. With more than one
      // sequence no position is pinned down at all, so nothing is bound.
      let seqs: Vec<usize> = args
        .iter()
        .enumerate()
        .filter(|(_, a)| extract_pattern_info(a).2 >= 2)
        .map(|(j, _)| j)
        .collect();
      if seqs.len() > 1 {
        return;
      }
      let seq = seqs.first().copied();
      for (j, arg) in args.iter().enumerate() {
        let index = match seq {
          Some(k) if j == k => {
            // The sequence variable itself spans a run of arguments. Only a
            // trailing one has a form the body can read back — the tail of
            // the expression, spliced in as a `Sequence`.
            if k + 1 == n {
              let (seq_name, _, _) = extract_pattern_info(arg);
              if !seq_name.is_empty() {
                out.push((
                  seq_name,
                  call(
                    "Apply",
                    vec![
                      id_expr("Sequence"),
                      call(
                        "Drop",
                        vec![accessor.clone(), Expr::Integer(k as i128)],
                      ),
                    ],
                  ),
                ));
              }
            }
            continue;
          }
          Some(k) if j > k => -((n - j) as i128),
          _ => (j + 1) as i128,
        };
        let arg_accessor =
          call("Part", vec![accessor.clone(), Expr::Integer(index)]);
        collect_element_bindings(arg, &arg_accessor, out);
      }
    }
    // A bare symbol without a blank is a literal element (`f[{a, b}]`), not
    // a pattern variable, so it must stay untouched in the body.
    Expr::Identifier(n) if !n.contains('_') => {}
    _ => {
      let (name, _, _) = extract_pattern_info(pat);
      if !name.is_empty() {
        out.push((name, accessor.clone()));
      }
    }
  }
}

/// Whether the list pattern in argument slot `i` must go through the
/// structural matcher instead of the `Length`/`Part` lowering — shared by
/// the unnamed (`{…}`) and named (`s : {…}`) list-pattern cases so the two
/// cannot drift apart.
fn list_pattern_needs_structural_match(
  func_name: &str,
  lhs_args: &[Expr],
  i: usize,
  patterns: &[Expr],
) -> bool {
  shares_pattern_names(lhs_args, i)
    || patterns.iter().enumerate().any(|(idx, p)| {
      contains_mutating_head(p)
        || crate::evaluator::pattern_matching::is_optional_slot(p)
        || is_options_or_repeated_element(p)
        || is_ordered_or_inner_sequence(p, idx + 1 < patterns.len())
        || holds_inner_sequence(p)
        // A PatternSequence element (tested or named) spans several
        // elements, which the per-element Part accessors cannot express.
        || matches!(p, Expr::FunctionCall { name, args }
          if name == "PatternSequence"
            || ((name == "PatternTest" || name == "Pattern")
              && args.iter().any(|a| matches!(a,
                Expr::FunctionCall { name: inner, .. }
                  if inner == "PatternSequence"))))
        // A held argument keeps its parts unevaluated; reading a call
        // like `children[{x__}]` back out of it through Part would
        // evaluate it.
        || (lhs_slot_is_held(func_name, i) && is_call_pattern(p))
    })
}

/// A list-pattern element that consumes a variable number of elements without
/// being a plain trailing blank sequence — `OptionsPattern[]`, `p..`, `p...`,
/// each optionally named (`o : OptionsPattern[]`). The `Length`/`Part`
/// lowering cannot express these, so such lists use the structural matcher.
/// A list-pattern element that the positional `Part` accessors cannot
/// express: a `Longest[…]` / `Shortest[…]` wrapper, or a sequence pattern
/// (`x__`, `x___`) with more elements after it, whose extent depends on
/// where the rest of the list matches.
fn is_ordered_or_inner_sequence(p: &Expr, has_following: bool) -> bool {
  match p {
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      is_ordered_or_inner_sequence(&args[1], has_following)
    }
    Expr::FunctionCall { name, .. }
      if name == "Longest" || name == "Shortest" =>
    {
      true
    }
    Expr::Pattern { blank_type, .. } | Expr::PatternTest { blank_type, .. } => {
      has_following && *blank_type >= 2
    }
    _ => false,
  }
}

/// Whether a call or a list within the element pattern `p` has a sequence
/// pattern in front of other arguments that has a name, or several of them:
/// `foo[a__, z_]`, `foo[__, __, z_]`. Where those end is not known before
/// the whole is matched.
fn holds_inner_sequence(p: &Expr) -> bool {
  let args = match p {
    Expr::List(items) => items,
    Expr::FunctionCall { name, args } if !is_pattern_construct_head(name) => {
      args
    }
    Expr::FunctionCall { args, .. } => {
      return args.iter().any(holds_inner_sequence);
    }
    _ => return false,
  };
  let sequences: Vec<(usize, String)> = args
    .iter()
    .enumerate()
    .filter_map(|(i, a)| {
      let (name, _, blanks) = extract_pattern_info(a);
      (blanks >= 2).then_some((i, name))
    })
    .collect();
  sequences.len() > 1
    || sequences
      .iter()
      .any(|(i, name)| i + 1 < args.len() && !name.is_empty())
    || args.iter().any(holds_inner_sequence)
}

fn is_options_or_repeated_element(p: &Expr) -> bool {
  match p {
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      is_options_or_repeated_element(&args[1])
    }
    Expr::FunctionCall { name, .. } => {
      matches!(
        name.as_str(),
        "OptionsPattern" | "Repeated" | "RepeatedNull"
      )
    }
    _ => false,
  }
}

/// Build the dispatch condition and body bindings for a list pattern argument
/// bound to the parameter `base_name`. The condition verifies the list length
/// plus a `MatchQ[Part[base, i], …]` guard for every constrained element
/// (literal, head-constrained, or nested), and the bindings extract each leaf
/// pattern variable (recursing into nested lists).
fn build_list_pattern_match(
  patterns: &[Expr],
  base_name: &str,
) -> (Expr, Vec<(String, Expr)>) {
  let base = id_expr(base_name);
  // Detect a trailing sequence pattern (BlankSequence or BlankNullSequence).
  let (trailing_seq, trailing_seq_blank) =
    patterns.last().map_or((false, 0), |p| {
      let (_, _, bt) = extract_pattern_info(p);
      (bt >= 2, bt)
    });
  // Length condition:
  // - All single-element patterns (`x_`): Length === N.
  // - Trailing `__` (BlankSequence): Length >= N (consumes ≥1).
  // - Trailing `___` (BlankNullSequence): Length >= N-1 (consumes ≥0).
  let len_cmp = if !trailing_seq {
    (ComparisonOp::SameQ, patterns.len() as i128)
  } else if trailing_seq_blank == 2 {
    (ComparisonOp::GreaterEqual, patterns.len() as i128)
  } else {
    (ComparisonOp::GreaterEqual, (patterns.len() - 1) as i128)
  };
  let mut rule_conds: Vec<Expr> = vec![Expr::Comparison {
    operands: vec![call1("Length", base.clone()), Expr::Integer(len_cmp.1)],
    operators: vec![len_cmp.0],
  }];
  let last_pat_idx = patterns.len().saturating_sub(1);
  for (eidx, pat) in patterns.iter().enumerate() {
    // The trailing sequence element matches the (length-checked) tail; it has
    // no single Part to test against. A constrained one (`__String`,
    // `__?test`) is matched against the tail as a whole, so `{__String}`
    // takes `{"a", "b"}` and not `{x}`.
    if trailing_seq && eidx == last_pat_idx {
      let constrained = match pat {
        Expr::PatternTest { .. } => true,
        other => extract_pattern_info(other).1.is_some(),
      };
      // A named one is kept on record too (always True when unconstrained,
      // like the bare-blank element guards below), so `DownValues` can show
      // `{x_, y__}` rather than an anonymous `__`.
      if constrained || !extract_pattern_info(pat).0.is_empty() {
        rule_conds.push(call(
          "MatchQ",
          vec![
            call("Drop", vec![base.clone(), Expr::Integer(eidx as i128)]),
            Expr::List(vec![pat.clone()].into()),
          ],
        ));
      }
      continue;
    }
    // Emit a `MatchQ` guard for every element. For a constrained element
    // (literal/head/nested) it enforces the match; for a bare blank it is
    // always True but keeps the element's surface pattern (and name) on record
    // so `DownValues` can reconstruct the original `{…}` pattern. Specificity
    // scoring (`count_specificity_clauses`) ignores the always-true ones.
    rule_conds.push(call(
      "MatchQ",
      vec![list_element_accessor(&base, eidx, false), pat.clone()],
    ));
  }
  let mut bindings = Vec::new();
  collect_list_pattern_bindings(patterns, &base, &mut bindings);
  let (repeat_guards, bindings) = list_pattern_repeat_guards(bindings);
  rule_conds.extend(repeat_guards);
  let combined = if rule_conds.len() == 1 {
    rule_conds.pop().unwrap()
  } else {
    call("And", rule_conds)
  };
  (combined, bindings)
}

/// The `SameQ` guards implied by a pattern variable that a list pattern binds
/// more than once (`f[{a_, a_}] := …`): every occurrence has to see the same
/// element, so `f[{1, 2}]` must not match. The per-element `MatchQ` guards
/// above check each element in isolation and cannot express that.
///
/// Returns one guard per repeated occurrence, comparing its element accessor
/// against the first occurrence's, plus the deduplicated bindings (the body
/// reads each name from the position it was first bound at).
fn list_pattern_repeat_guards(
  bindings: Vec<(String, Expr)>,
) -> (Vec<Expr>, Vec<(String, Expr)>) {
  let mut guards = Vec::new();
  let mut first: Vec<(String, Expr)> = Vec::new();
  for (name, accessor) in bindings {
    if let Some((_, prev)) = first.iter().find(|(n, _)| n == &name) {
      guards.push(Expr::Comparison {
        operands: vec![prev.clone(), accessor],
        operators: vec![ComparisonOp::SameQ],
      });
    } else {
      first.push((name, accessor));
    }
  }
  (guards, first)
}

/// Extract a pattern name, optional head constraint, and blank type from a pattern expression.
/// Returns (name, head, blank_type) where blank_type is:
///   1 = Blank (_), 2 = BlankSequence (__), 3 = BlankNullSequence (___)
/// e.g., x_Integer -> ("x", Some("Integer"), 1), x__ -> ("x", None, 2)
pub fn extract_pattern_info(expr: &Expr) -> (String, Option<String>, u8) {
  match expr {
    // AST Pattern node: Pattern { name: "x", head: Some("Integer"), blank_type: 1 }
    Expr::Pattern {
      name,
      head,
      blank_type,
    } => (name.clone(), head.clone(), *blank_type),
    // AST PatternOptional node: x_:default or x_Head:default
    Expr::PatternOptional { name, head, .. } => (name.clone(), head.clone(), 1),
    // AST PatternTest node: x_?test or x_Head?test
    Expr::PatternTest {
      name,
      head,
      blank_type,
      ..
    } => (name.clone(), head.clone(), *blank_type),
    Expr::Identifier(name) => {
      // Could be a pattern like "x_Integer", "x_", "x__", "x___" in text form
      if let Some(pos) = name.find('_') {
        let pat_name = name[..pos].to_string();
        let rest = &name[pos..];
        // Count consecutive underscores (1=Blank, 2=BlankSequence, 3=BlankNullSequence)
        let num_underscores = rest.chars().take_while(|c| *c == '_').count();
        let blank_type = num_underscores.min(3) as u8;
        let head_str = &rest[num_underscores..];
        if head_str.is_empty() {
          (pat_name, None, blank_type)
        } else {
          (pat_name, Some(head_str.to_string()), blank_type)
        }
      } else {
        (name.clone(), None, 1)
      }
    }
    Expr::FunctionCall { name, args }
      if name == "Pattern" && args.len() == 2 =>
    {
      // Pattern[name, Blank[head]], Pattern[name, BlankSequence[head]], Pattern[name, BlankNullSequence[head]]
      // Any other body (`Repeated`, `Except`, `Alternatives`, …) is not a
      // plain named blank: it is left for the structural-pattern handling.
      if let Expr::Identifier(pat_name) = &args[0]
        && let Expr::FunctionCall {
          name: blank_name,
          args: blank_args,
        } = &args[1]
        && matches!(
          blank_name.as_str(),
          "Blank" | "BlankSequence" | "BlankNullSequence"
        )
      {
        let blank_type = match blank_name.as_str() {
          "Blank" => 1,
          "BlankSequence" => 2,
          "BlankNullSequence" => 3,
          _ => 1,
        };
        let head = blank_args.first().and_then(|a| {
          if let Expr::Identifier(h) = a {
            Some(h.clone())
          } else {
            None
          }
        });
        return (pat_name.clone(), head, blank_type);
      }
      (String::new(), None, 1)
    }
    // `PatternTest[p, test]` in call form — the FullForm shape of `p?test`
    // (e.g. a Demonstration's saved `SaveDefinitions` box dump writes
    // `a_?NumericQ` as `PatternTest[Pattern[a, Blank[]], NumericQ]` rather
    // than the sugar-parsed native `PatternTest` node). The test doesn't
    // change what a nested list pattern binds or where, so recurse into the
    // tested pattern for its name/head/blank_type.
    Expr::FunctionCall { name, args }
      if name == "PatternTest" && args.len() == 2 =>
    {
      extract_pattern_info(&args[0])
    }
    _ => {
      // Structural patterns (e.g., BinaryOp containing patterns) are not
      // simple named patterns — return empty to signal special handling.
      (String::new(), None, 1)
    }
  }
}

/// The wrappers a pattern may sit inside without moving any deeper: they
/// name the pattern, restrict it or say how greedily to match it, but the
/// expression they match still has the same head. `obj /: f[x:obj[_]] := …`
/// and `obj /: f[obj[_]?q] := …` are both tagged where Wolfram can find
/// them again; `Optional`, `Except`, `PatternSequence` and `Alternatives`
/// are *not* in this list, because Wolfram rejects them too.
fn strip_pattern_wrappers(arg: &Expr) -> &Expr {
  match arg {
    Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(
          name.as_str(),
          "HoldPattern"
            | "Verbatim"
            | "Longest"
            | "Shortest"
            | "Repeated"
            | "RepeatedNull"
        ) =>
    {
      strip_pattern_wrappers(&args[0])
    }
    // `Repeated[p, spec]`, `p /; test` and `p?test` all keep `p` first.
    Expr::FunctionCall { name, args }
      if args.len() == 2
        && matches!(
          name.as_str(),
          "Pattern" | "PatternTest" | "Condition" | "Repeated" | "RepeatedNull"
        ) =>
    {
      strip_pattern_wrappers(&args[usize::from(name == "Pattern")])
    }
    other => other,
  }
}

/// Whether an argument of a tagged assignment's left-hand side names `tag`
/// somewhere the assignment can find it again: as itself, as its own head
/// however many calls deep the head chain runs (`UObj[s_Symbol][k_String]`
/// is tagged `UObj`), or as the head a blank restricts to (`f[x_obj]`).
/// A tag buried in an argument's *arguments* does not count.
fn argument_carries_tag(tag: &str, arg: &Expr) -> bool {
  let arg = strip_pattern_wrappers(arg);
  if pattern_head_tag(arg).as_deref() == Some(tag) {
    return true;
  }
  match arg {
    Expr::Identifier(name) | Expr::FunctionCall { name, .. } => name == tag,
    Expr::CurriedCall { func, .. } => argument_carries_tag(tag, func),
    _ => false,
  }
}

/// Whether `lhs` mentions `tag` shallowly enough for `tag /: lhs := rhs` to
/// store a rule that dispatch will look for — see [`argument_carries_tag`].
fn tag_is_reachable(tag: &str, lhs: &Expr) -> bool {
  // `tag /: lhs /; test := rhs` is tagged by the same rule as `lhs` alone.
  if let Expr::FunctionCall { name, args } = lhs
    && name == "Condition"
    && args.len() == 2
  {
    return tag_is_reachable(tag, &args[0]);
  }
  match &normalize_lhs_for_upset(lhs) {
    Expr::FunctionCall { name, args } => {
      name == tag || args.iter().any(|arg| argument_carries_tag(tag, arg))
    }
    // A list, a comparison and the operators the parser keeps in a shape of
    // their own are all calls of their head; their parts are its arguments.
    Expr::List(items) => {
      items.iter().any(|item| argument_carries_tag(tag, item))
    }
    Expr::Comparison { operands, .. } => operands
      .iter()
      .any(|operand| argument_carries_tag(tag, operand)),
    Expr::BinaryOp { left, right, .. } => {
      argument_carries_tag(tag, left) || argument_carries_tag(tag, right)
    }
    Expr::UnaryOp { operand, .. } => argument_carries_tag(tag, operand),
    other => argument_carries_tag(tag, other),
  }
}

/// Handle TagSetDelayed[tag, lhs, rhs] — stores an upvalue definition.
/// When evaluate_rhs is true, acts as TagSet (evaluates the RHS first).
pub fn tag_set_delayed_ast(
  tag: &Expr,
  lhs: &Expr,
  body: &Expr,
  evaluate_rhs: bool,
) -> Result<Expr, InterpreterError> {
  // `Pattern[x, Blank[]]` (as a SaveDefinitions dump writes it) is `x_`, so
  // the rule replaces the short-form one instead of sitting beside it.
  let lhs = &crate::evaluator::pattern_matching::with_short_form_blanks(lhs)
    .into_owned();
  let tag_name = if let Expr::Identifier(s) = tag {
    s.clone()
  } else {
    let head = if evaluate_rhs {
      "TagSet"
    } else {
      "TagSetDelayed"
    };
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::sym: Argument "),
      tag,
      " at position 1 is expected to be a symbol.",
    ));
    return Ok(crate::helpers::unevaluated(
      head,
      &[tag.clone(), lhs.clone(), body.clone()],
    ));
  };

  let body = if evaluate_rhs {
    evaluate_expr_to_expr(body)?
  } else {
    body.clone()
  };

  if store_as_value_of_argument(lhs, &body, !evaluate_rhs, Some(&tag_name))? {
    return Ok(if evaluate_rhs { body } else { null_expr() });
  }

  // The tag has to sit where a rule stored under it can be found again: at
  // the head of the left-hand side, or in one of its arguments. Anything
  // deeper — `obj /: Set[f[obj], v_] := …`, where `obj` is an argument of
  // an argument — has nowhere to hang the rule, and nothing is defined.
  if !tag_is_reachable(&tag_name, lhs) {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(format!(
        "{}::tagpos: Tag {tag_name} in ",
        if evaluate_rhs {
          "TagSet"
        } else {
          "TagSetDelayed"
        }
      )),
      crate::syntax::MessagePiece::Expr(lhs),
      crate::syntax::MessagePiece::Text(
        " is too deep for an assigned rule to be found.".to_string(),
      ),
    ]));
    return Ok(if evaluate_rhs { body } else { fail_expr() });
  }

  let original_body = body.clone();
  // Extract Condition from body: Condition[actual_body, test] → (actual_body, Some(test))
  let (body, body_condition) = if let Expr::FunctionCall { name, args } = &body
    && name == "Condition"
    && args.len() == 2
  {
    (args[0].clone(), Some(args[1].clone()))
  } else {
    (body, None)
  };

  // Unwrap Condition from LHS: x + y_ /; y > -2 is parsed as
  // Condition[Plus[x, y_], Greater[y, -2]]. Extract the inner LHS and condition.
  // Keep original_lhs for UPVALUES display (includes the Condition wrapper).
  let original_lhs = lhs;
  let (lhs, lhs_condition) = if let Expr::FunctionCall { name, args } = lhs
    && name == "Condition"
    && args.len() == 2
  {
    (&args[0], Some(&args[1]))
  } else {
    (lhs, None)
  };

  // Extract outer function name and args from the LHS
  // Handles FunctionCall directly, and converts BinaryOp/UnaryOp/Comparison
  // to their canonical function call form (e.g. Plus[a, b] for a + b).
  let (outer_func, lhs_args): (String, Vec<Expr>) = match lhs {
    Expr::FunctionCall { name, args } => (name.clone(), args.to_vec()),
    Expr::BinaryOp { op, left, right } => {
      let (name, args) = match op {
        BinaryOperator::Plus => ("Plus", collect_binary_children(lhs, *op)),
        BinaryOperator::Times => ("Times", collect_binary_children(lhs, *op)),
        BinaryOperator::Alternatives => {
          ("Alternatives", collect_binary_children(lhs, *op))
        }
        BinaryOperator::Minus => (
          "Plus",
          vec![
            left.as_ref().clone(),
            times2(Expr::Integer(-1), *right.clone()),
          ],
        ),
        BinaryOperator::Divide => (
          "Times",
          vec![
            left.as_ref().clone(),
            pow2(*right.clone(), Expr::Integer(-1)),
          ],
        ),
        BinaryOperator::Power => {
          ("Power", vec![left.as_ref().clone(), right.as_ref().clone()])
        }
        BinaryOperator::And => {
          ("And", vec![left.as_ref().clone(), right.as_ref().clone()])
        }
        BinaryOperator::Or => {
          ("Or", vec![left.as_ref().clone(), right.as_ref().clone()])
        }
        BinaryOperator::StringJoin => (
          "StringJoin",
          vec![left.as_ref().clone(), right.as_ref().clone()],
        ),
      };
      (name.to_string(), args)
    }
    // A list is a call of `List`, so `obj /: {obj, x_} = 3` hangs its rule
    // on `List` the way `obj /: f[obj, x_] = 3` hangs one on `f`. A
    // comparison is a call of `Equal` and its relatives the same way.
    Expr::List(items) => ("List".to_string(), items.to_vec()),
    Expr::Comparison {
      operands,
      operators,
    } => crate::syntax::comparison_head_and_args(operands, operators),
    Expr::UnaryOp { op, operand } => {
      let (name, args) = match op {
        UnaryOperator::Minus => {
          ("Times", vec![Expr::Integer(-1), operand.as_ref().clone()])
        }
        UnaryOperator::Not => ("Not", vec![operand.as_ref().clone()]),
      };
      (name.to_string(), args)
    }
    _ => {
      return Err(InterpreterError::EvaluationError(
        "TagSetDelayed: second argument must be a function call".into(),
      ));
    }
  };

  // Process each argument in the LHS to extract patterns
  let mut params = Vec::new();
  let mut conditions: Vec<Option<Expr>> = Vec::new();
  let mut defaults: Vec<Option<Expr>> = Vec::new();
  let mut heads: Vec<Option<String>> = Vec::new();
  let mut blank_types: Vec<u8> = Vec::new();
  let final_body = body.clone();

  for (i, arg) in lhs_args.iter().enumerate() {
    let arg = unwrap_longest_shortest(arg);
    // A compound argument (`R[tag_]` in `R /: R[tag_].delete[] := …`) is
    // matched structurally, binding its pattern variables to the parts of the
    // actual argument. (Taking it apart by position instead put `R[x][[1]]`
    // in the body where `tag` stood, and a held position such as
    // `axis[tag] =.` never evaluated that to `x`.)
    {
      // Check if this argument is actually a pattern (contains _ or is a Pattern node)
      // Plain identifiers like `x` are literal symbols, not patterns.
      let is_pattern = match arg {
        Expr::Identifier(name) => name.contains('_'),
        Expr::Pattern { .. } | Expr::PatternOptional { .. } => true,
        _ => crate::evaluator::pattern_matching::contains_pattern(arg),
      };
      if is_pattern {
        let (pat_name, head, blank_type) = extract_pattern_info(arg);
        // A sequence (`v___h`) takes a run of the call's arguments.
        blank_types.push(blank_type);
        // A `?test` is part of what the argument must match: such a pattern
        // takes the structural path too, or the test would be dropped and
        // `c_?NumericQ` would accept anything.
        let has_test = matches!(arg, Expr::PatternTest { .. })
          || matches!(arg, Expr::FunctionCall { name, .. } if name == "PatternTest");
        if (pat_name.is_empty() && head.is_none()) || has_test {
          let param_name = format!("_up{i}");
          if crate::evaluator::pattern_matching::contains_pattern(arg) {
            // A structural pattern — `UObject[s_Symbol][k_String]` in
            // `UObject /: Set[UObject[s_Symbol][k_String], v_] := …`. Store
            // the pattern itself so dispatch matches against it and binds
            // its variables; without it the slot would accept anything and
            // the rule would claim every `Set`.
            conditions.push(Some(call(
              "__StructuralPattern__",
              vec![
                Expr::Identifier(param_name.clone()),
                normalize_structural_pattern(arg),
              ],
            )));
          } else {
            // A bare `_` — no constraint to record.
            conditions.push(None);
          }
          params.push(param_name);
        } else {
          params.push(slot_name(&pat_name, i));
          conditions.push(None);
        }
        heads.push(head);
      } else {
        // Literal argument — must match exactly via SameQ
        let param_name = format!("_up{i}");
        let eval_arg = evaluate_expr_to_expr(arg)?;
        conditions.push(Some(Expr::Comparison {
          operands: vec![Expr::Identifier(param_name.clone()), eval_arg],
          operators: vec![ComparisonOp::SameQ],
        }));
        params.push(param_name);
        defaults.push(None);
        heads.push(None);
        blank_types.push(1);
        continue;
      }
      defaults.push(None);
    }
  }

  // Attach any conditions from the LHS (/;) or body to condition slots.
  // What a structural pattern binds is known only once the dispatcher has
  // matched it, after the slot conditions; with such a slot the condition
  // stays on the body instead (`rhs /; test`), whose guard is checked with
  // every variable bound — as Wolfram reads `lhs := rhs /; test`.
  let has_structural = conditions.iter().any(|c| {
    matches!(c, Some(Expr::FunctionCall { name, .. })
      if name == "__StructuralPattern__")
  });
  let mut final_body = final_body;
  for extra_cond in lhs_condition.into_iter().chain(body_condition.as_ref()) {
    if has_structural {
      final_body = call("Condition", vec![final_body, extra_cond.clone()]);
      continue;
    }
    let mut attached = false;
    for c in &mut conditions {
      if c.is_none() {
        *c = Some(extra_cond.clone());
        attached = true;
        break;
      }
    }
    if !attached && !conditions.is_empty() {
      // All slots have conditions - combine with first non-SameQ one using And
      let combine_idx = conditions
        .iter()
        .position(|c| {
          !matches!(
            c,
            Some(Expr::Comparison { operators, .. })
            if operators.iter().any(|op| matches!(op, ComparisonOp::SameQ))
          )
        })
        .unwrap_or(0);
      let existing = conditions[combine_idx].take().unwrap();
      conditions[combine_idx] =
        Some(call("And", vec![existing, extra_cond.clone()]));
    } else if !attached {
      // No condition slots at all — add a new one
      conditions.push(Some(extra_cond.clone()));
      params.push(String::new());
      defaults.push(None);
      heads.push(None);
    }
  }

  blank_types.resize(params.len(), 1);
  // The copy under the outer head, where the rule is looked up.
  let position = super::stored_rule::insert_down_value(
    &outer_func,
    StoredRule::new((
      params.clone(),
      conditions.clone(),
      defaults.clone(),
      heads.clone(),
      blank_types,
      final_body.clone(),
    )),
    false,
  );
  // Whether the copy of an up value comes after the new one's.
  let is_later = |other: &super::symbol_values::UpValue| {
    let (func, params, _, _, _, body, ..) = other;
    *func == outer_func && {
      let body = expr_to_string(body);
      crate::FUNC_DEFS.with(|m| {
        m.borrow().get(&outer_func).is_some_and(|rules| {
          rules[position + 1..]
            .iter()
            .take_while(|rule| rule.is_up_value())
            .any(|rule| rule.0 == *params && expr_to_string(&rule.5) == body)
        })
      })
    }
  };

  // Store in UPVALUES for introspection and cleanup, in the same order.
  // If an upvalue with the same original LHS already exists, replace it —
  // the same up to the names of its pattern variables, as Wolfram compares
  // (`G /: G[t_].m[] := 1; G /: G[s_].m[] := 2` leaves one rule).
  // Use original_lhs (with Condition wrapper) for display purposes.
  let lhs_str = pattern_canonical_string(original_lhs);
  crate::UPVALUES.with(|m| {
    let mut defs = m.borrow_mut();
    let entry = defs.entry(tag_name).or_insert_with(Vec::new);
    let new = (
      outer_func.clone(),
      params,
      conditions,
      defaults,
      heads,
      final_body,
      original_lhs.clone(),
      original_body,
      !evaluate_rhs,
    );
    if let Some(pos) =
      entry.iter().position(|(_, _, _, _, _, _, orig_lhs, ..)| {
        pattern_canonical_string(orig_lhs) == lhs_str
      })
    {
      entry[pos] = new;
    } else {
      let at = entry.iter().position(is_later).unwrap_or(entry.len());
      entry.insert(at, new);
    }
  });

  if evaluate_rhs {
    Ok(body)
  } else {
    Ok(null_expr())
  }
}

/// TagUnset[tag, lhs] — removes an upvalue definition for tag.
/// g /: f[g[x_]] =. removes the upvalue stored for g under f.
pub fn tag_unset_ast(tag: &Expr, lhs: &Expr) -> Result<Expr, InterpreterError> {
  let tag_name = if let Expr::Identifier(s) = tag {
    s.clone()
  } else {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      "TagUnset::sym: Argument ",
      tag,
      " at position 1 is expected to be a symbol.",
    ));
    return Ok(crate::helpers::unevaluated(
      "TagUnset",
      &[tag.clone(), lhs.clone()],
    ));
  };

  let failed = |message: String| {
    crate::emit_message(&message);
    Ok(id_expr("$Failed"))
  };
  if matches!(
    lhs,
    Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::Real(_)
      | Expr::BigFloat(..)
      | Expr::String(_)
  ) {
    return failed(crate::syntax::format_message_with_expr(
      "TagUnset::usraw: Cannot unset raw object ",
      lhs,
      ".",
    ));
  }
  if !crate::syntax::mentions_symbol(lhs, &tag_name)
    && !crate::functions::dsolve_tools::mentions_head(lhs, &tag_name)
  {
    return failed(crate::syntax::format_message_slots(
      "TagUnset::tagnf: Tag {} not found in {}.",
      &[tag, lhs],
    ));
  }
  // Of a curried call only the head itself and the last arguments are
  // looked at for a rule.
  if let Expr::CurriedCall { func, args } = lhs {
    let mut head = func.as_ref();
    while let Expr::CurriedCall { func, .. } = head {
      head = func.as_ref();
    }
    let carries = |e: &Expr| {
      matches!(e, Expr::FunctionCall { name, .. } if *name == tag_name)
        || matches!(e, Expr::Identifier(name) if *name == tag_name)
    };
    if !carries(head) && !args.iter().any(carries) {
      return failed(crate::syntax::format_message_slots(
        "TagUnset::tagpos: Tag {} in {} is too deep for an assigned rule to \
         be found.",
        &[tag, lhs],
      ));
    }
  }
  // The tag of its own call: an ordinary definition.
  if matches!(lhs, Expr::FunctionCall { name, .. } if *name == tag_name)
    && crate::FUNC_DEFS.with(|m| m.borrow().contains_key(&tag_name))
  {
    return evaluate_expr_to_expr(&call("Unset", vec![lhs.clone()]));
  }
  let outer_func = match lhs {
    Expr::FunctionCall { name, .. } => name.clone(),
    Expr::CurriedCall { func, .. } => {
      if let Expr::FunctionCall { name, .. } = func.as_ref() {
        name.clone()
      } else {
        return Ok(null_expr());
      }
    }
    _ => return Ok(null_expr()),
  };

  let lhs_str = expr_to_string(lhs);

  // Remove matching entries from UPVALUES
  let removed = crate::UPVALUES.with(|m| {
    let mut defs = m.borrow_mut();
    let mut removed_entries = Vec::new();
    if let Some(entry) = defs.get_mut(&tag_name) {
      entry.retain(
        |(_of, rule_params, _conds, _defaults, _heads, body, orig_lhs, ..)| {
          let orig_lhs_str = expr_to_string(orig_lhs);
          if orig_lhs_str == lhs_str {
            removed_entries.push((rule_params.clone(), expr_to_string(body)));
            false
          } else {
            true
          }
        },
      );
      if entry.is_empty() {
        defs.remove(&tag_name);
      }
    }
    removed_entries
  });

  // Also remove from FUNC_DEFS
  if !removed.is_empty() {
    crate::FUNC_DEFS.with(|m| {
      if let Some(entry) = m.borrow_mut().get_mut(&outer_func) {
        for (params, body_str) in &removed {
          entry.retain(|rule| {
            let (p, _, _, _, _, b) = rule.parts();
            !(p == params && expr_to_string(b) == *body_str)
          });
        }
      }
    });
  } else if matches!(lhs, Expr::FunctionCall { .. }) {
    return failed(crate::syntax::format_message_slots(
      "TagUnset::norep: Assignment on {} for {} not found.",
      &[tag, lhs],
    ));
  }

  Ok(null_expr())
}

/// Convert parser-level BinaryOp/UnaryOp/Comparison nodes that may appear on
/// an UpSet-like LHS (e.g. `a + b ^= rhs`) into the equivalent FunctionCall,
/// so the UpSet/UpSetDelayed handlers can extract head + args uniformly.
fn normalize_lhs_for_upset(lhs: &Expr) -> Expr {
  match lhs {
    Expr::BinaryOp {
      op:
        BinaryOperator::Plus
        | BinaryOperator::Minus
        | BinaryOperator::Times
        | BinaryOperator::Divide
        | BinaryOperator::Power,
      ..
    } => evaluated_arithmetic_lhs(lhs),
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => call("Times", vec![Expr::Integer(-1), (**operand).clone()]),
    Expr::BinaryOp { .. }
    | Expr::UnaryOp { .. }
    | Expr::Rule { .. }
    | Expr::RuleDelayed { .. } => call(
      &written_head(lhs),
      crate::functions::list_helpers_ast::expr_children(lhs)
        .unwrap_or_else(|| vec![lhs.clone()]),
    ),
    Expr::Comparison {
      operands,
      operators,
    } if operators.windows(2).all(|w| w[0] == w[1]) => {
      call(&written_head(lhs), operands.clone())
    }
    // A list is a `List[…]` call, whose elements give the tags.
    Expr::List(items) => call("List", items.to_vec()),
    // The arguments of a call are evaluated, but for the patterns.
    Expr::FunctionCall { name, .. }
      if !matches!(
        name.as_str(),
        "Condition" | "HoldPattern" | "Format" | "N" | "MakeBoxes"
      ) =>
    {
      // (Of a sum with a pattern, `x_ + 0`, too.)
      let evaluated = lhs_with_evaluated_args(lhs);
      let Expr::FunctionCall { name, args } = &evaluated else {
        return evaluated;
      };
      let simplified = |a: &Expr| match a {
        Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => {
          evaluate_expr_to_expr(a).unwrap_or_else(|_| a.clone())
        }
        _ => a.clone(),
      };
      call(name, args.iter().map(simplified).collect())
    }
    _ => lhs.clone(),
  }
}

/// Whether `lhs ^= …` would define something for `sym` and nothing else.
pub(crate) fn only_upvalue_tag(lhs: &Expr, sym: &str) -> bool {
  let mut target = lhs;
  while is_condition_call(target)
    && let Expr::FunctionCall { args, .. } = target
  {
    target = &args[0];
  }
  matches!(&normalize_lhs_for_upset(target), Expr::FunctionCall { args, .. }
    if upvalue_tags(args) == [sym])
}

/// The symbols an `UpSet`/`UpSetDelayed` left-hand side attaches its rule
/// to: every argument that is a symbol, a call headed by one, or a pattern
/// restricted to a head (`_Q`, or `Pattern[c, Blank[Q]]` written in
/// FullForm), and the head of any other atom or list. Unrestricted
/// patterns (`r_`, `Pattern[r, Blank[]]`, `opts:OptionsPattern[]`) name no
/// symbol and are skipped.
fn upvalue_tags(lhs_args: &[Expr]) -> Vec<String> {
  let mut tags: Vec<String> = Vec::new();
  for arg in lhs_args {
    let tag =
      pattern_head_tag(arg).or_else(|| match strip_pattern_wrappers(arg) {
        Expr::Identifier(s) if s == "I" => Some("Complex".to_string()),
        Expr::Identifier(s) => Some(s.clone()),
        Expr::FunctionCall { name, .. }
          if !matches!(
            name.as_str(),
            "Blank"
              | "BlankSequence"
              | "BlankNullSequence"
              | "OptionsPattern"
              | "Optional"
              | "Alternatives"
              | "Except"
              | "PatternSequence"
              | "Pattern"
          ) =>
        {
          Some(written_head(arg))
        }
        Expr::FunctionCall { .. } => None,
        // (A complex number, a fraction or a product kept as an operator.)
        number @ (Expr::BinaryOp { .. }
        | Expr::UnaryOp { .. }
        | Expr::Constant(_)) => Some(written_head(number)),
        // An atom or a list names its (protected) head: `k[1] ^= v`
        // tries the tag Integer.
        atom @ (Expr::Integer(_)
        | Expr::BigInteger(_)
        | Expr::Real(_)
        | Expr::BigFloat(..)
        | Expr::String(_)
        | Expr::List(_)
        | Expr::Rule { .. }
        | Expr::RuleDelayed { .. }) => {
          Some(crate::evaluator::pattern_matching::get_expr_head(atom))
        }
        _ => None,
      });
    if let Some(tag) = tag
      && !tags.contains(&tag)
    {
      tags.push(tag);
    }
  }
  tags
}

/// The tags of `lhs`'s upvalue that can take the rule. A protected tag
/// (`Integer` in `k[1]`, `Sin` in `k[Sin[x]]`) gets `head::write`, and a
/// left side with no tag at all `head::nosym`.
fn writable_upvalue_tags(
  head: &str,
  lhs: &Expr,
  lhs_args: &[Expr],
) -> Vec<String> {
  // (A symbol that stands for a number is shown as that number.)
  let shown = match lhs {
    Expr::FunctionCall { name, .. } => {
      protected_value_call(name, lhs).map(|(_, shown)| shown)
    }
    _ => None,
  };
  let lhs = shown.as_ref().unwrap_or(lhs);
  let tags = upvalue_tags(lhs_args);
  if tags.is_empty() {
    crate::emit_message(&crate::syntax::format_message_with_expr(
      &format!("{head}::nosym: "),
      lhs,
      " does not contain a symbol to attach a rule to.",
    ));
  }
  tags
    .into_iter()
    .filter(|tag| {
      let protected =
        crate::evaluator::pattern_matching::is_symbol_protected(tag);
      if protected {
        crate::emit_message(&crate::syntax::format_message_with_expr(
          &format!("{head}::write: Tag {tag} in "),
          lhs,
          " is Protected.",
        ));
      }
      !protected
    })
    .collect()
}

/// UpSet[lhs, rhs] — automatically assigns upvalues to all symbols in the arguments of lhs.
/// f[g] ^= 5 stores an upvalue for g such that f[g] evaluates to 5.
pub fn upset_ast(lhs: &Expr, rhs: &Expr) -> Result<Expr, InterpreterError> {
  // A pattern (`x_Integer`) names no symbol a rule could be attached to;
  // the value is still the right-hand side.
  if matches!(lhs, Expr::Pattern { .. }) {
    let value = evaluate_expr_to_expr(rhs)?;
    writable_upvalue_tags("UpSet", lhs, &[]);
    return Ok(value);
  }
  // Normalize parser-level BinaryOp/UnaryOp into FunctionCall so expressions
  // like `a + b ^= 2` (parsed as Plus[a, b] via BinaryOp) can serve as LHS.
  let normalized_lhs = normalize_lhs_for_upset(lhs);
  let (lhs_head, lhs_args) =
    if let Expr::FunctionCall { name, args } = &normalized_lhs {
      (name.clone(), args.clone())
    } else {
      // Atomic LHS (e.g. `a ^= 3`): wolframscript emits UpSet::normal and
      // leaves the call unevaluated. Match that behavior rather than
      // aborting with an InterpreterError.
      crate::emit_message(&crate::syntax::format_message_pieces(&[
        crate::syntax::MessagePiece::Text(
          "UpSet::normal: Nonatomic expression expected at position 1 in "
            .to_string(),
        ),
        crate::syntax::MessagePiece::Expr(lhs),
        crate::syntax::MessagePiece::Text(" ^= ".to_string()),
        crate::syntax::MessagePiece::Expr(rhs),
        crate::syntax::MessagePiece::Text(".".to_string()),
      ]));
      return Ok(call("UpSet", vec![lhs.clone(), rhs.clone()]));
    };
  let lhs = &normalized_lhs;

  // Evaluate the RHS
  let eval_rhs = evaluate_expr_to_expr(rhs)?;

  // `Format[sym] ^= value` goes to FormatValues, not UpValues.
  if store_as_value_of_argument(lhs, &eval_rhs, false, None)? {
    return Ok(eval_rhs);
  }

  // `N[target, …] ^= value` goes to NValues, not UpValues — the same
  // store as `N[target, …] = value`.
  if lhs_head == "N" && n_value_tag(&lhs_args).is_some() {
    store_n_value(&lhs_args, eval_rhs.clone(), false)?;
    return Ok(eval_rhs);
  }

  // Store upvalue for each writable tag; a protected one is reported.
  for tag in writable_upvalue_tags("UpSet", lhs, &lhs_args) {
    tag_set_delayed_ast(&Expr::Identifier(tag), lhs, &eval_rhs, true)?;
  }

  // UpSet returns the evaluated RHS
  Ok(eval_rhs)
}

/// UpSetDelayed[lhs, rhs] — like UpSet but with delayed evaluation (RHS not evaluated).
/// f[g] ^:= body stores a delayed upvalue for g such that f[g] evaluates body each time.
pub fn upset_delayed_ast(
  lhs: &Expr,
  rhs: &Expr,
) -> Result<Expr, InterpreterError> {
  if store_as_value_of_argument(lhs, rhs, true, None)? {
    return Ok(null_expr());
  }
  // `lhs /; test ^:= rhs` attaches to the tags of `lhs` itself.
  if let Expr::FunctionCall { name, args } = lhs
    && name == "Condition"
    && args.len() == 2
  {
    let inner = normalize_lhs_for_upset(&args[0]);
    let Expr::FunctionCall {
      args: inner_args, ..
    } = &inner
    else {
      return Ok(call("UpSetDelayed", vec![lhs.clone(), rhs.clone()]));
    };
    let lhs = call("Condition", vec![inner.clone(), args[1].clone()]);
    let tags = writable_upvalue_tags("UpSetDelayed", &lhs, inner_args);
    for tag in &tags {
      tag_set_delayed_ast(&Expr::Identifier(tag.clone()), &lhs, rhs, false)?;
    }
    if tags.is_empty() {
      return Ok(Expr::Identifier("$Failed".to_string()));
    }
    return Ok(null_expr());
  }
  // A pattern (`x_Integer`) names no symbol a rule could be attached to.
  if matches!(lhs, Expr::Pattern { .. }) {
    writable_upvalue_tags("UpSetDelayed", lhs, &[]);
    return Ok(Expr::Identifier("$Failed".to_string()));
  }
  let normalized_lhs = normalize_lhs_for_upset(lhs);
  let (_, lhs_args) = if let Expr::FunctionCall { name, args } = &normalized_lhs
  {
    (name.clone(), args.clone())
  } else {
    crate::emit_message(&crate::syntax::format_message_pieces(&[
      crate::syntax::MessagePiece::Text(
        "UpSetDelayed::normal: Nonatomic expression expected at position 1 in "
          .to_string(),
      ),
      crate::syntax::MessagePiece::Expr(lhs),
      crate::syntax::MessagePiece::Text(" ^:= ".to_string()),
      crate::syntax::MessagePiece::Expr(rhs),
      crate::syntax::MessagePiece::Text(".".to_string()),
    ]));
    return Ok(call("UpSetDelayed", vec![lhs.clone(), rhs.clone()]));
  };
  let lhs = &normalized_lhs;

  let tags = writable_upvalue_tags("UpSetDelayed", lhs, &lhs_args);
  // Store delayed upvalue for each tag (evaluate_rhs=false for delayed)
  for tag in &tags {
    tag_set_delayed_ast(&Expr::Identifier(tag.clone()), lhs, rhs, false)?;
  }

  // UpSetDelayed returns Null, or $Failed when no tag could be written.
  if tags.is_empty() {
    return Ok(Expr::Identifier("$Failed".to_string()));
  }
  Ok(null_expr())
}

/// Whether a `MessageName` down-value is a message declared on `sym`.
///
/// The stored rule matches any symbol (`MessageName[s_, "tag"]`) and pins the
/// symbol down in a `SameQ` condition, so the owner is read off that
/// condition rather than off the parameter slot.
pub fn is_message_of(
  sym: &str,
  params: &[String],
  conds: &[Option<Expr>],
) -> bool {
  conds.iter().any(|c| {
    matches!(c, Some(Expr::Comparison { operands, operators })
      if operators.len() == 1
        && matches!(operators[0], ComparisonOp::SameQ)
        && operands.len() == 2
        && matches!(&operands[0], Expr::Identifier(name)
          if params.first() == Some(name))
        && matches!(&operands[1], Expr::Identifier(s) if s == sym))
  })
}
