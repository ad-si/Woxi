//! Memory of the integrands `Integrate` found no primitive for.
//!
//! Integration by parts and the changes of variable reach the same integrand
//! along many paths, so a search that fails would refuse it again and again.
//! Within one outermost `Integrate` each is searched once.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::syntax::{Expr, expr_to_string};

/// Which search refused the integrand.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Search {
  /// The integration rules.
  Rules,
  /// All of `Integrate`, called for the integrand in a new variable.
  Reentry,
}

/// How deep integration by parts and the changes of variable are nested.
/// A search with less depth left finds no more than one with more.
#[derive(Clone, Copy)]
pub struct Depths {
  pub by_parts: u32,
  pub substitution: u32,
}

/// What a verdict depends on besides the depths.
#[derive(PartialEq, Eq, Hash)]
struct Refused {
  search: Search,
  /// The exact tree: the rules tell apart forms that print alike.
  integrand: String,
  var: String,
  assumptions: String,
}

#[derive(Default)]
struct Memory {
  nesting: u32,
  refused: HashMap<Refused, Vec<Depths>>,
}

thread_local! {
  static MEMORY: RefCell<Memory> = RefCell::default();
}

/// Held while an `Integrate` runs. The outermost one forgets the refusals
/// when it ends, as later definitions may change the verdict.
pub struct Nesting(());

impl Nesting {
  pub fn enter() -> Self {
    MEMORY.with_borrow_mut(|m| m.nesting += 1);
    Self(())
  }
}

impl Drop for Nesting {
  fn drop(&mut self) {
    MEMORY.with_borrow_mut(|m| {
      m.nesting -= 1;
      if m.nesting == 0 {
        m.refused.clear();
      }
    });
  }
}

/// `find()`, a primitive of `f` in `var`, or `None` right away when the same
/// search already failed with at least as much depth left.
pub fn unless_refused(
  search: Search,
  f: &Expr,
  var: &str,
  depths: Depths,
  find: impl FnOnce() -> Option<Expr>,
) -> Option<Expr> {
  let _nesting = Nesting::enter();
  let assumptions = crate::evaluator::evaluate_expr_to_expr(&Expr::Identifier(
    "$Assumptions".to_string(),
  ));
  let key = Refused {
    search,
    integrand: format!("{f:?}"),
    var: var.to_string(),
    assumptions: assumptions.map_or_default(|a| expr_to_string(&a)),
  };
  let known = MEMORY.with_borrow(|m| {
    m.refused.get(&key).is_some_and(|seen| {
      seen.iter().any(|d| {
        d.by_parts <= depths.by_parts && d.substitution <= depths.substitution
      })
    })
  });
  if known {
    return None;
  }
  let found = find();
  if found.is_none() {
    MEMORY.with_borrow_mut(|m| {
      m.refused.entry(key).or_default().push(depths);
    });
  }
  found
}

#[cfg(test)]
mod tests {
  use super::*;

  fn at(by_parts: u32, substitution: u32) -> Depths {
    Depths {
      by_parts,
      substitution,
    }
  }

  /// Runs a search for `y` that ends in `found`; says whether it ran at all.
  fn searches(search: Search, depths: Depths, found: Option<Expr>) -> bool {
    let mut ran = false;
    let y = Expr::Identifier("y".to_string());
    unless_refused(search, &y, "y", depths, || {
      ran = true;
      found
    });
    ran
  }

  #[test]
  fn a_refused_integrand_is_searched_again_only_with_more_depth_left() {
    let _outermost = Nesting::enter();
    assert!(searches(Search::Rules, at(1, 1), None));
    assert!(!searches(Search::Rules, at(1, 1), None));
    assert!(!searches(Search::Rules, at(2, 1), None));
    assert!(searches(Search::Rules, at(2, 0), None));
    assert!(searches(Search::Rules, at(0, 2), None));
    assert!(searches(Search::Reentry, at(1, 1), None));
  }

  #[test]
  fn a_primitive_is_not_taken_for_a_refusal() {
    let _outermost = Nesting::enter();
    assert!(searches(Search::Rules, at(0, 0), Some(Expr::Integer(1))));
    assert!(searches(Search::Rules, at(0, 0), None));
  }

  #[test]
  fn refusals_are_forgotten_after_the_outermost_integral() {
    {
      let _outermost = Nesting::enter();
      assert!(searches(Search::Rules, at(0, 0), None));
      drop(Nesting::enter());
      assert!(!searches(Search::Rules, at(0, 0), None));
    }
    assert!(searches(Search::Rules, at(0, 0), None));
  }
}
