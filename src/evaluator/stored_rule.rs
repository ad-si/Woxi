//! The DownValues of a symbol as they are stored, shared and summarized, so
//! that adding one to a long list of them copies and compares little.

use super::assignment::{
  RenamedNames, canonical_rule_vars, condition_is_literal_arg,
  is_structurally_stored, rule_dominates, rule_guards,
  rule_positions_and_guards, same_rule_lhs, slots_reconstructible,
};
use crate::syntax::{Expr, expr_to_string};
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

/// Parameter names, per-slot conditions (a body guard may sit in an extra
/// slot past the parameters), defaults, heads, blank types (1 = `Blank`,
/// 2 = `BlankSequence`, 3 = `BlankNullSequence`) and body.
pub(crate) type RuleParts = (
  Vec<String>,
  Vec<Option<Expr>>,
  Vec<Option<Expr>>,
  Vec<Option<String>>,
  Vec<u8>,
  Expr,
);

/// One stored DownValue. Cloning it copies a pointer.
#[derive(Clone)]
pub(crate) struct StoredRule {
  parts: Rc<RuleParts>,
  /// Equal for rules with the same left-hand side.
  lhs_key: u64,
  /// Hashes of the rule's guards, taken of their text.
  guards: Rc<[u64]>,
  /// One bit for each of `guards`: most rules differ in them already.
  guard_bits: u64,
  /// Whether a literal argument (`f[3]`) is among the conditions.
  has_literal_argument: bool,
  /// How `rule_dominates` compares the rule, see there.
  stored_structurally: bool,
  slots_reconstructible: bool,
}

impl std::ops::Deref for StoredRule {
  type Target = RuleParts;

  fn deref(&self) -> &RuleParts {
    &self.parts
  }
}

impl StoredRule {
  pub(crate) fn new(parts: RuleParts) -> Self {
    let (params, conditions, defaults, heads, blank_types, body) = &parts;
    let (_, guards) = rule_positions_and_guards(
      params,
      heads,
      blank_types,
      conditions,
      defaults,
      body,
    );
    let guards: Rc<[u64]> = guards
      .iter()
      .map(|guard| {
        let mut hasher = FxHasher::default();
        expr_to_string(guard).hash(&mut hasher);
        hasher.finish()
      })
      .collect();
    Self {
      lhs_key: lhs_key(&parts),
      guard_bits: guards.iter().fold(0, |bits, hash| bits | 1 << (hash >> 58)),
      guards,
      has_literal_argument: conditions
        .iter()
        .flatten()
        .any(|c| condition_is_literal_arg(params, c)),
      stored_structurally: is_structurally_stored(params, conditions),
      slots_reconstructible: slots_reconstructible(params),
      parts: Rc::new(parts),
    }
  }

  pub(crate) fn parts(&self) -> &RuleParts {
    &self.parts
  }

  /// Whether both rules have the same left-hand side up to the names of
  /// their pattern variables — `f[x_]` and `f[y_]`, or `f[x_] /; x > 0` and
  /// `f[y_] /; y > 0`.
  fn has_same_lhs(&self, other: &Self) -> bool {
    self.lhs_key == other.lhs_key && same_rule_lhs(self, other)
  }

  /// `false` only if this rule is not more specific than `other`: unless
  /// the two are compared by their specificity scores, it then lacks one of
  /// the guards of `other`.
  fn may_dominate(&self, other: &Self) -> bool {
    let scored = (self.stored_structurally || other.stored_structurally)
      && !(self.slots_reconstructible && other.slots_reconstructible);
    scored
      || other.guard_bits & !self.guard_bits == 0
        && other.guards.iter().all(|guard| self.guards.contains(guard))
  }

  fn dominates(&self, other: &Self) -> bool {
    let (p, c, d, h, bt, b) = self.parts();
    let (op, oc, od, oh, obt, ob) = other.parts();
    rule_dominates(p, h, bt, c, d, b, op, oh, obt, oc, od, ob)
  }
}

/// Store `rule` among the DownValues of `symbol` and return its position. A
/// rule with the same left-hand side is replaced in place. Otherwise the new
/// one goes in front of the first that it is strictly more specific than —
/// rules that are not comparable keep the order they were given in — or to
/// the end if `in_given_order`.
pub(crate) fn insert_down_value(
  symbol: &str,
  rule: StoredRule,
  in_given_order: bool,
) -> usize {
  // Comparing two rules *matches patterns*, and matching evaluates — a `/;`
  // guard, a `?test` — and evaluation reads the definition table back, so
  // it must not stay borrowed meanwhile.
  let next_candidate = |from: usize| {
    crate::FUNC_DEFS.with(|m| {
      let defs = m.borrow();
      let rules = defs.get(symbol)?;
      (from..rules.len())
        .find(|&i| {
          rule.has_literal_argument && !rules[i].has_literal_argument
            || rule.may_dominate(&rules[i])
        })
        .map(|i| (i, rules[i].clone()))
    })
  };
  let mut position = None;
  if !in_given_order {
    let mut from = 0;
    while let Some((i, stored)) = next_candidate(from) {
      // Literal arguments go before patterns.
      if rule.has_literal_argument && !stored.has_literal_argument
        || rule.dominates(&stored)
      {
        position = Some(i);
        break;
      }
      from = i + 1;
    }
  }
  crate::FUNC_DEFS.with(|m| {
    let mut defs = m.borrow_mut();
    let rules = defs.entry(symbol.to_string()).or_default();
    let position = match rules.iter().position(|r| r.has_same_lhs(&rule)) {
      Some(old) => {
        rules.remove(old);
        old
      }
      None => position.unwrap_or(rules.len()),
    };
    // A guard evaluated above could itself have changed the rules.
    let position = position.min(rules.len());
    rules.insert(position, rule);
    position
  })
}

/// A key that agrees for rules which [`same_rule_lhs`] finds the same.
fn lhs_key(rule: &RuleParts) -> u64 {
  let (params, conditions, defaults, heads, blank_types, body) = rule;
  let names = canonical_rule_vars(params, conditions);
  let mut key = LhsKey {
    names: &names,
    hasher: FxHasher::default(),
  };
  for param in params {
    key.name(param);
  }
  heads.hash(&mut key.hasher);
  blank_types.hash(&mut key.hasher);
  for default in defaults {
    default.is_some().hash(&mut key.hasher);
    if let Some(default) = default {
      key.expr(default);
    }
  }
  for (wrappers, test) in rule_guards(conditions, body) {
    wrappers.len().hash(&mut key.hasher);
    key.expr(test);
  }
  key.hasher.finish()
}

struct LhsKey<'a> {
  names: &'a [String],
  hasher: FxHasher,
}

impl LhsKey<'_> {
  /// A pattern variable counts by its position, see [`RenamedNames`].
  fn name(&mut self, name: &str) {
    match RenamedNames::position(self.names, name) {
      Some(i) => i.hash(&mut self.hasher),
      None => name.hash(&mut self.hasher),
    }
  }

  fn all(&mut self, items: &[Expr]) {
    items.len().hash(&mut self.hasher);
    for item in items {
      self.expr(item);
    }
  }

  /// Parts this does not know only count by their kind.
  fn expr(&mut self, e: &Expr) {
    std::mem::discriminant(e).hash(&mut self.hasher);
    match e {
      Expr::Integer(n) => n.hash(&mut self.hasher),
      Expr::String(s) => s.hash(&mut self.hasher),
      Expr::Identifier(name) | Expr::Constant(name) => self.name(name),
      Expr::List(items) => self.all(items),
      Expr::FunctionCall { name, args } => {
        self.name(name);
        self.all(args);
      }
      Expr::BinaryOp { op, left, right } => {
        std::mem::discriminant(op).hash(&mut self.hasher);
        self.expr(left);
        self.expr(right);
      }
      Expr::UnaryOp { operand, .. } => self.expr(operand),
      Expr::Comparison { operands, .. } => self.all(operands),
      _ => {}
    }
  }
}
