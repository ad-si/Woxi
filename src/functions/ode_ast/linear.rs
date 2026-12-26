//! Collection of linear terms in compiled `NDSolve` residuals.
//!
//! A discretized PDE's residual is, mostly, a weighted sum of all the state
//! variables written as a nest of products and sums: a differentiation
//! matrix times the unknowns, scaled by a coefficient, with the boundary
//! unknowns replaced by further such sums. [`collect`] folds the constants,
//! distributes them over the sums and merges the terms of each variable, so
//! that what is left of the nest is one [`NExpr::Linear`] dot product.

use super::*;
use std::collections::BTreeMap;

/// Expressions with fewer nodes than this are left as they are written.
const MIN_NODES: usize = 64;

/// A sum with fewer variables than this is kept as an ordinary `Add`.
const MIN_TERMS: usize = 4;

/// `expr` with its linear parts collected, when it is large enough for that
/// to pay off.
pub(super) fn collect(expr: NExpr) -> NExpr {
  if has_nodes(&expr, &mut { MIN_NODES }) {
    LinearForm::of(expr).into_expr()
  } else {
    expr
  }
}

/// Whether `e` has at least `budget` arithmetic nodes.
fn has_nodes(e: &NExpr, budget: &mut usize) -> bool {
  *budget = budget.saturating_sub(1);
  *budget == 0
    || match e {
      NExpr::Add(items) | NExpr::Mul(items) => {
        items.iter().any(|c| has_nodes(c, budget))
      }
      NExpr::Pow(a, b) | NExpr::Fn2(_, a, b) => {
        has_nodes(a, budget) || has_nodes(b, budget)
      }
      NExpr::Neg(a) | NExpr::Fn1(_, a) => has_nodes(a, budget),
      _ => false,
    }
}

/// `constant + Σ coefficient·variable + Σ coefficient·expression`.
#[derive(Default)]
struct LinearForm {
  constant: f64,
  variables: BTreeMap<usize, f64>,
  rest: Vec<(f64, NExpr)>,
}

impl LinearForm {
  fn constant(constant: f64) -> Self {
    Self {
      constant,
      ..Self::default()
    }
  }

  fn opaque(e: NExpr) -> Self {
    Self {
      rest: vec![(1.0, e)],
      ..Self::default()
    }
  }

  /// `e` as a constant when it is a finite one, and opaque otherwise: an
  /// infinite or undefined constant is not to be distributed over a sum.
  fn folded(e: NExpr) -> Self {
    let value = e.eval(&[]);
    if value.is_finite() {
      Self::constant(value)
    } else {
      Self::opaque(e)
    }
  }

  fn as_constant(&self) -> Option<f64> {
    (self.variables.is_empty() && self.rest.is_empty()).then_some(self.constant)
  }

  fn of(e: NExpr) -> Self {
    match e {
      NExpr::Const(c) if c.is_finite() => Self::constant(c),
      NExpr::Var(i) => Self {
        variables: BTreeMap::from([(i, 1.0)]),
        ..Self::default()
      },
      NExpr::Neg(a) => Self::of(*a).scaled(-1.0),
      NExpr::Add(items) => {
        let mut sum = Self::default();
        for item in items {
          let term = Self::of(item);
          sum.constant += term.constant;
          for (i, c) in term.variables {
            *sum.variables.entry(i).or_insert(0.0) += c;
          }
          sum.rest.extend(term.rest);
        }
        sum
      }
      NExpr::Mul(items) => {
        let mut scale = 1.0;
        let mut factors: Vec<Self> = Vec::new();
        for item in items {
          let factor = Self::of(item);
          match factor.as_constant() {
            Some(c) => scale *= c,
            None => factors.push(factor),
          }
        }
        if !scale.is_finite() {
          let mut all = vec![NExpr::Const(scale)];
          all.extend(factors.into_iter().map(Self::into_expr));
          return Self::opaque(NExpr::Mul(all));
        }
        match factors.len() {
          0 => Self::constant(scale),
          1 => factors.remove(0).scaled(scale),
          _ => Self {
            rest: vec![(
              scale,
              NExpr::Mul(factors.into_iter().map(Self::into_expr).collect()),
            )],
            ..Self::default()
          },
        }
      }
      NExpr::Pow(a, b) => {
        let (a, b) = (Self::of(*a), Self::of(*b));
        let constant = a.as_constant().is_some() && b.as_constant().is_some();
        let e = NExpr::Pow(Box::new(a.into_expr()), Box::new(b.into_expr()));
        if constant {
          Self::folded(e)
        } else {
          Self::opaque(e)
        }
      }
      NExpr::Fn1(f, a) => {
        let a = Self::of(*a);
        let constant = a.as_constant().is_some();
        let e = NExpr::Fn1(f, Box::new(a.into_expr()));
        if constant {
          Self::folded(e)
        } else {
          Self::opaque(e)
        }
      }
      NExpr::Fn2(f, a, b) => Self::opaque(NExpr::Fn2(
        f,
        Box::new(Self::of(*a).into_expr()),
        Box::new(Self::of(*b).into_expr()),
      )),
      other => Self::opaque(other),
    }
  }

  /// A term multiplied by zero stays when it is an expression: its value
  /// may be infinite or undefined, which the product must still report.
  fn scaled(mut self, k: f64) -> Self {
    self.constant *= k;
    for c in self.variables.values_mut() {
      *c *= k;
    }
    for (c, _) in &mut self.rest {
      *c *= k;
    }
    self
  }

  fn into_expr(self) -> NExpr {
    let mut terms: Vec<NExpr> = Vec::new();
    let mut constant = self.constant;
    let variables: Vec<(usize, f64)> = self
      .variables
      .into_iter()
      .filter(|(_, c)| *c != 0.0)
      .collect();
    if variables.len() >= MIN_TERMS {
      terms.push(NExpr::Linear {
        constant,
        terms: variables,
      });
      constant = 0.0;
    } else {
      terms.extend(variables.into_iter().map(|(i, c)| times(c, NExpr::Var(i))));
    }
    terms.extend(self.rest.into_iter().map(|(c, e)| times(c, e)));
    if constant != 0.0 || terms.is_empty() {
      terms.push(NExpr::Const(constant));
    }
    if terms.len() == 1 {
      terms.remove(0)
    } else {
      NExpr::Add(terms)
    }
  }
}

fn times(c: f64, e: NExpr) -> NExpr {
  if c == 1.0 {
    return e;
  }
  if c == -1.0 {
    return NExpr::Neg(Box::new(e));
  }
  match e {
    NExpr::Mul(mut items) => {
      items.insert(0, NExpr::Const(c));
      NExpr::Mul(items)
    }
    e => NExpr::Mul(vec![NExpr::Const(c), e]),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn mul(c: f64, e: NExpr) -> NExpr {
    NExpr::Mul(vec![NExpr::Const(c), e])
  }

  /// `Σ (i + k)·v_i` over the first `n` variables.
  fn weighted(n: usize, k: f64) -> NExpr {
    NExpr::Add((0..n).map(|i| mul(i as f64 + k, NExpr::Var(i))).collect())
  }

  #[test]
  fn nested_sums_become_one_dot_product() {
    // 4/5 Σ (i + 1) v_i - 2 (Σ (i + 3) v_i + 7)
    let expr = NExpr::Add(vec![
      NExpr::Mul(vec![
        NExpr::Const(4.0),
        NExpr::Pow(Box::new(NExpr::Const(5.0)), Box::new(NExpr::Const(-1.0))),
        weighted(12, 1.0),
      ]),
      NExpr::Neg(Box::new(mul(
        2.0,
        NExpr::Add(vec![weighted(12, 3.0), NExpr::Const(7.0)]),
      ))),
    ]);
    let vars: Vec<f64> = (0..12).map(|i| f64::from(i).sin()).collect();
    let direct = expr.eval(&vars);
    let collected = collect(expr);
    assert!(matches!(&collected, NExpr::Linear { constant, terms }
        if *constant == -14.0 && terms.len() == 12));
    assert!((collected.eval(&vars) - direct).abs() < 1e-12);
  }

  #[test]
  fn nonlinear_terms_keep_their_value() {
    // Σ v_i + 3 v_0 v_1 - Sin[Σ 2 v_i] / v_2
    let expr = NExpr::Add(vec![
      weighted(14, 0.5),
      NExpr::Mul(vec![NExpr::Const(3.0), NExpr::Var(0), NExpr::Var(1)]),
      NExpr::Neg(Box::new(NExpr::Mul(vec![
        NExpr::Fn1(f64::sin, Box::new(mul(2.0, weighted(14, 1.0)))),
        NExpr::Pow(Box::new(NExpr::Var(2)), Box::new(NExpr::Const(-1.0))),
      ]))),
    ]);
    let vars: Vec<f64> = (0..14).map(|i| 0.3 + f64::from(i).cos()).collect();
    let direct = expr.eval(&vars);
    let collected = collect(expr);
    assert!((collected.eval(&vars) - direct).abs() < 1e-12);
    // The variables read are still visible to the mass matrix.
    let mut read = Vec::new();
    assert!(collected.collect_vars_from(0, &mut read));
    read.sort_unstable();
    read.dedup();
    assert_eq!(read, (0..14).collect::<Vec<_>>());
  }

  #[test]
  fn a_zero_multiple_of_a_singular_term_stays_undefined() {
    let expr = NExpr::Add(vec![
      weighted(30, 1.0),
      mul(
        0.0,
        NExpr::Pow(Box::new(NExpr::Var(0)), Box::new(NExpr::Const(-1.0))),
      ),
    ]);
    assert!(collect(expr).eval(&[0.0; 30]).is_nan());
  }
}
