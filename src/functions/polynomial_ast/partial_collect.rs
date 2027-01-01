//! The last step of `Simplify` on a sum that does not factor as a whole:
//! some of its terms are collected, `1 - x + a x` to `1 + (-1 + a) x` and
//! `a x + a y + b x` to `b x + a (x + y)`.
//!
//! Which of the possible forms Wolfram finds was read off its answers:
//! terms are collected in a power whose coefficient has a numeric part, or
//! in the first symbol of the sum, and a first term that shares no symbol
//! with the others is set apart when these have a common factor. The answer
//! for `1 + a x + b x` is the input.

use super::simplify::{collect_variables, wl_simplify_count};
use super::{collect_additive_terms, collect_multiplicative_factors};
use crate::functions::math_ast::{expr_to_rational, gcd_i128};
use crate::functions::symbolic_sums::as_power;
use crate::helpers::{pow2, times};
use crate::syntax::{BinaryOperator, Expr, expr_to_string};

/// A term `n/d` times powers of different bases.
#[derive(Clone)]
struct Term {
  number: (i128, i128),
  factors: Vec<Factor>,
}

/// `base^exponent`; a power with a symbolic exponent is a base of its own.
#[derive(Clone)]
struct Factor {
  key: String,
  base: Expr,
  exponent: i128,
}

/// The longest sum that is looked at.
const MOST_TERMS: usize = 24;

fn as_factor(e: &Expr) -> Factor {
  let (base, exponent) = match as_power(e) {
    Some((base, Expr::Integer(n))) => (base, n),
    _ => (e.clone(), 1),
  };
  Factor {
    key: expr_to_string(&base),
    base,
    exponent,
  }
}

impl Term {
  fn of(e: &Expr) -> Term {
    let mut number = (1, 1);
    let mut factors = Vec::new();
    for f in collect_multiplicative_factors(e) {
      match expr_to_rational(&f) {
        Some((n, d)) => number = (number.0 * n, number.1 * d),
        // `E^(a + b)` is `E^a E^b`.
        None => match as_power(&f) {
          Some((base, exponent))
            if crate::functions::predicate_ast::is_numeric_q(&base) =>
          {
            let parts = collect_additive_terms(&exponent);
            if parts
              .iter()
              .any(crate::functions::predicate_ast::is_numeric_q)
            {
              factors.push(as_factor(&f));
            } else {
              factors.extend(
                parts.into_iter().map(|p| as_factor(&pow2(base.clone(), p))),
              );
            }
          }
          _ => factors.push(as_factor(&f)),
        },
      }
    }
    Term { number, factors }
  }

  fn expr(&self) -> Expr {
    let (n, d) = self.number;
    let mut parts: Vec<Expr> = self
      .factors
      .iter()
      .map(|f| {
        if f.exponent == 1 {
          f.base.clone()
        } else {
          pow2(f.base.clone(), Expr::Integer(f.exponent))
        }
      })
      .collect();
    if (n, d) != (1, 1) || parts.is_empty() {
      parts.insert(0, crate::functions::math_ast::make_rational(n, d));
    }
    if parts.len() == 1 {
      parts.remove(0)
    } else {
      times(parts)
    }
  }

  fn exponent(&self, key: &str) -> Option<i128> {
    self
      .factors
      .iter()
      .find(|f| f.key == key)
      .map(|f| f.exponent)
  }

  fn without(&self, factor: &Factor) -> Term {
    let mut rest = self.clone();
    for f in &mut rest.factors {
      if f.key == factor.key {
        f.exponent -= factor.exponent;
      }
    }
    rest.factors.retain(|f| f.exponent != 0);
    rest
  }

  fn symbols(&self) -> std::collections::HashSet<String> {
    let mut out = std::collections::HashSet::new();
    for f in &self.factors {
      collect_variables(&f.base, &mut out);
    }
    out
  }
}

fn is_symbolic(f: &Factor) -> bool {
  !crate::functions::predicate_ast::is_numeric_q(&f.base)
}

fn evaluated_sum(terms: &[Expr]) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(&crate::helpers::plus(terms.to_vec()))
    .ok()
}

fn count(terms: &[Expr]) -> i64 {
  evaluated_sum(terms).map_or(i64::MAX, |e| wl_simplify_count(&e))
}

fn exprs(terms: &[Term]) -> Vec<Expr> {
  terms.iter().map(Term::expr).collect()
}

/// The factors and the integer that all of `terms` share.
fn common_factor(terms: &[Term]) -> Term {
  let (first, rest) = terms.split_first().expect("a sum has terms");
  let factors: Vec<Factor> = first
    .factors
    .iter()
    .filter(|f| is_symbolic(f))
    .filter_map(|f| {
      let exponent = rest.iter().try_fold(f.exponent, |least, t| {
        t.exponent(&f.key).map(|e| e.min(least))
      })?;
      (exponent > 0).then(|| Factor {
        exponent,
        ..f.clone()
      })
    })
    .collect();
  let whole = terms.iter().all(|t| t.number.1 == 1);
  let mut integer = 1;
  if whole {
    integer = terms.iter().fold(0, |g, t| gcd_i128(g, t.number.0)).abs();
    // `-(1 + a) x`, and `-((-1 + a) x)` for `x - a x`.
    let negative = terms.iter().filter(|t| t.number.0 < 0).count();
    let shared = |t: &Term| {
      factors
        .iter()
        .fold(t.clone(), |rest, f: &Factor| rest.without(f))
    };
    let only_number = terms
      .iter()
      .filter(|t| t.number.0 > 0)
      .all(|t| shared(t).factors.is_empty());
    if negative > 0 && only_number {
      integer = -integer;
    }
  }
  Term {
    number: (integer.max(-i128::MAX), 1),
    factors,
  }
}

/// The product of what `terms` share and the collected rest.
fn factored_out(terms: &[Term]) -> Expr {
  let common = common_factor(terms);
  let with_common = |common: &Term| over_common(terms, common);
  if common.number.0 >= 0 || terms.iter().all(|t| t.number.0 < 0) {
    return with_common(&common);
  }
  // `-((-1 + a) x)`, but `(3 - 2 a) x`.
  let mut positive = common.clone();
  positive.number.0 = -positive.number.0;
  let (negative, positive) = (with_common(&common), with_common(&positive));
  if count_term(positive.clone()) < count_term(negative.clone()) {
    positive
  } else {
    negative
  }
}

fn over_common(terms: &[Term], common: &Term) -> Expr {
  let rest: Vec<Term> = terms
    .iter()
    .map(|t| {
      let mut rest = common
        .factors
        .iter()
        .fold(t.clone(), |rest, f| rest.without(f));
      if common.number.0 != 0 && rest.number.1 == 1 {
        rest.number.0 /= common.number.0;
      }
      rest
    })
    .collect();
  let mut parts = collect_multiplicative_factors(&common.expr());
  parts.push(crate::helpers::plus(collected(&rest)));
  times(parts)
}

/// Collects the terms of a sum, see the module's description.
fn collected(terms: &[Term]) -> Vec<Expr> {
  if terms.len() < 2 {
    return exprs(terms);
  }
  // `c + a x + b x`, whose first term has nothing to do with the others.
  if let Some((first, rest)) = terms.split_first()
    && rest.len() > 1
    && !first.factors.is_empty()
    && !common_factor(rest).factors.is_empty()
  {
    let own = first.symbols();
    if rest.iter().all(|t| t.symbols().is_disjoint(&own)) {
      return vec![first.expr(), factored_out(rest)];
    }
  }
  let (mut out, rest) = by_numeric_coefficients(terms);
  out.extend(by_first_symbol(&rest));
  out
}

/// The terms with a power whose coefficient has a numeric part, collected
/// in it, and the other terms.
fn by_numeric_coefficients(terms: &[Term]) -> (Vec<Expr>, Vec<Term>) {
  let mut bare: Vec<Factor> = terms
    .iter()
    .filter_map(|t| match &t.factors[..] {
      // (`2^n + 2^n c` stays.)
      [f]
        if is_symbolic(f)
          && as_power(&f.base)
            .is_none_or(|(b, _)| expr_to_rational(&b).is_none()) =>
      {
        Some(f.clone())
      }
      _ => None,
    })
    .collect();
  bare.sort_by(|a, b| a.key.cmp(&b.key));
  let mut left = terms.to_vec();
  let mut groups: Vec<Vec<Term>> = Vec::new();
  for f in bare {
    let (with, without): (Vec<Term>, Vec<Term>) = left
      .iter()
      .cloned()
      .partition(|t| t.exponent(&f.key) == Some(f.exponent));
    if with.len() > 1 {
      groups.push(with);
      left = without;
    }
  }
  let gain = |group: &Vec<Term>| {
    count(&exprs(group)) - 1 - count_term(factored_out(group))
  };
  let gains: Vec<i64> = groups.iter().map(gain).collect();
  let all = !groups.is_empty() && gains.iter().sum::<i64>() >= 0;
  let mut out = Vec::new();
  for (group, gain) in groups.into_iter().zip(gains) {
    if all || gain > 0 {
      out.push(factored_out(&group));
    } else {
      left.extend(group);
    }
  }
  (out, left)
}

fn count_term(e: Expr) -> i64 {
  count(&[e])
}

/// The terms with the first symbol, or with the same function, collected in
/// it, and the same for the other terms.
fn by_first_symbol(terms: &[Term]) -> Vec<Expr> {
  if terms.len() < 2 {
    return exprs(terms);
  }
  let first = terms
    .iter()
    .flat_map(|t| &t.factors)
    .filter(|f| matches!(f.base, Expr::Identifier(_)) && is_symbolic(f))
    .min_by(|a, b| a.key.cmp(&b.key));
  let Some(first) = first else {
    return exprs(terms);
  };
  let (with, without): (Vec<Term>, Vec<Term>) = terms
    .iter()
    .cloned()
    .partition(|t| t.exponent(&first.key).is_some());
  let same_power = with
    .iter()
    .all(|t| t.exponent(&first.key) == Some(first.exponent));
  let mut out = if with.len() > 1 && same_power {
    let product = factored_out(&with);
    if count_term(product.clone()) < count(&exprs(&with)) {
      vec![product]
    } else {
      exprs(&with)
    }
  } else {
    let function = with
      .iter()
      .flat_map(|t| &t.factors)
      .find(|f| {
        matches!(f.base, Expr::FunctionCall { .. })
          && as_power(&f.base).is_none()
          && is_symbolic(f)
          && terms
            .iter()
            .filter(|t| t.exponent(&f.key) == Some(f.exponent))
            .count()
            > 1
      })
      .cloned();
    if let Some(f) = function {
      let (with, without): (Vec<Term>, Vec<Term>) = terms
        .iter()
        .cloned()
        .partition(|t| t.exponent(&f.key) == Some(f.exponent));
      let product = factored_out(&with);
      if count_term(product.clone()) < count(&exprs(&with)) {
        let mut out = vec![product];
        out.extend(by_first_symbol(&without));
        return out;
      }
    }
    exprs(&with)
  };
  out.extend(by_first_symbol(&without));
  out
}

fn is_function(e: &Expr) -> bool {
  as_power(e).is_none() && matches!(e, Expr::FunctionCall { .. })
}

/// `(-1 + E^a)/(a E^a)` as `(1 - E^(-a))/a` where that is shorter.
pub(super) fn with_negative_exponentials(e: &Expr) -> Option<Expr> {
  let (numerator, denominator) = if collect_additive_terms(e).len() == 2 {
    super::together::extract_num_den(&super::together::together_expr(e))
  } else {
    super::together::extract_num_den(e)
  };
  let mut below = collect_multiplicative_factors(&denominator);
  let at = below.iter().position(|f| {
    as_power(f).is_some_and(|(base, exponent)| {
      crate::functions::predicate_ast::is_numeric_q(&base)
        && !crate::functions::predicate_ast::is_numeric_q(&exponent)
    })
  })?;
  let (base, exponent) = as_power(&below.remove(at))?;
  let mut above = collect_multiplicative_factors(&numerator);
  let sum = above
    .iter()
    .position(|f| collect_additive_terms(f).len() > 1)?;
  let inverse = pow2(base, crate::helpers::neg1(exponent));
  // The terms without the exponential stay together: `(1 + a)/E^a`.
  let (with, without): (Vec<Expr>, Vec<Expr>) =
    collect_additive_terms(&above[sum])
      .into_iter()
      .partition(|t| {
        crate::evaluator::evaluate_expr_to_expr(&crate::helpers::times2(
          t.clone(),
          inverse.clone(),
        ))
        .is_ok_and(|q| wl_simplify_count(&q) < wl_simplify_count(t))
      });
  let polynomial = |t: &Expr| {
    collect_multiplicative_factors(t)
      .iter()
      .all(|f| expr_to_rational(f).is_some() || !is_function(f))
  };
  if with.is_empty()
    || without.is_empty()
    || (below.iter().all(|f| expr_to_rational(f).is_some())
      && without.len() > 1)
    || !without.iter().all(polynomial)
  {
    return None;
  }
  let over = |parts: Vec<Expr>, sign: i128| {
    let rest = crate::evaluator::evaluate_function_call_ast(
      "Expand",
      &[times(vec![
        Expr::Integer(sign),
        crate::helpers::plus(parts),
      ])],
    )
    .ok()?;
    crate::evaluator::evaluate_expr_to_expr(&times(vec![
      Expr::Integer(sign),
      rest,
      inverse.clone(),
    ]))
    .ok()
  };
  let mut terms = vec![];
  for t in with {
    terms.push(
      crate::evaluator::evaluate_expr_to_expr(&crate::helpers::times2(
        t,
        inverse.clone(),
      ))
      .ok()?,
    );
  }
  [1, -1]
    .into_iter()
    .filter_map(|sign| {
      let mut terms = terms.clone();
      terms.push(over(without.clone(), sign)?);
      above[sum] = crate::helpers::plus(terms);
      crate::evaluator::evaluate_expr_to_expr(&crate::helpers::div2(
        times(above.clone()),
        times(below.clone()),
      ))
      .ok()
    })
    .min_by_key(wl_simplify_count)
    .filter(|shorter| wl_simplify_count(shorter) < wl_simplify_count(e))
}

/// Whether `e` is a sum of products of symbols and sums with integer
/// coefficients, `1 + (a + b) x`.
pub(super) fn is_integer_sum(e: &Expr) -> bool {
  let terms = collect_additive_terms(e);
  let whole = |f: &Expr| {
    let base = as_power(f).map_or_else(|| f.clone(), |(base, _)| base);
    matches!(f, Expr::Integer(_))
      || matches!(base, Expr::Identifier(_))
        && !crate::functions::predicate_ast::is_numeric_q(&base)
      || is_integer_sum(&base)
  };
  terms.len() > 1
    && matches!(
      e,
      Expr::BinaryOp {
        op: BinaryOperator::Plus | BinaryOperator::Minus,
        ..
      } | Expr::FunctionCall { .. }
    )
    && terms
      .iter()
      .all(|t| collect_multiplicative_factors(t).iter().all(whole))
}

/// `e`, or its numerator, with some terms of a sum collected where that
/// makes it no longer.
pub(super) fn partially_collected(e: &Expr) -> Option<Expr> {
  let (numerator, denominator) = super::together::extract_num_den(e);
  let factors = collect_multiplicative_factors(&numerator);
  let sums: Vec<usize> = (0..factors.len())
    .filter(|i| collect_additive_terms(&factors[*i]).len() > 1)
    .collect();
  let [at] = sums[..] else {
    return None;
  };
  if crate::syntax::contains_inexact(e) {
    return None;
  }
  let terms = collect_additive_terms(&factors[at]);
  if terms.len() > MOST_TERMS {
    return None;
  }
  let terms: Vec<Term> = terms.iter().map(Term::of).collect();
  if !terms.iter().flat_map(|t| &t.factors).any(is_symbolic) {
    return None;
  }
  if terms
    .iter()
    .flat_map(|t| &t.factors)
    .any(|f| f.exponent < 0)
  {
    return None;
  }
  let common = common_factor(&terms).factors;
  let sum = if common.is_empty() {
    if terms.len() < 3 {
      return None;
    }
    evaluated_sum(&collected(&terms))?
  } else {
    // (Other products are found before.)
    let exponential = |f: &Factor| {
      as_power(&f.base)
        .is_some_and(|(b, _)| crate::functions::predicate_ast::is_numeric_q(&b))
    };
    if !common.iter().any(exponential) {
      return None;
    }
    crate::evaluator::evaluate_expr_to_expr(&factored_out(&terms)).ok()?
  };
  if wl_simplify_count(&sum) > wl_simplify_count(&factors[at])
    || crate::evaluator::expr_equal(&sum, &factors[at])
  {
    return None;
  }
  let mut parts = factors;
  parts[at] = sum;
  let numerator = if parts.len() == 1 {
    parts.remove(0)
  } else {
    times(parts)
  };
  crate::evaluator::evaluate_expr_to_expr(&crate::helpers::div2(
    numerator,
    denominator,
  ))
  .ok()
}
