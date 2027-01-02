//! The Gaussian-integer content of polynomials with complex coefficients.
//!
//! `Together`, `Cancel` and `FactorTerms` take the common divisor of the
//! coefficients out of a sum, and with it a unit (`I` or `-I`) such that the
//! leading coefficient lies in the first quadrant: `2 I x + 4` is
//! `2 I (x - 2 I)`. The leading term is the one with the highest power of the
//! variable that appears first.
use super::*;
use crate::functions::math_ast::{expr_to_rational, try_extract_complex_exact};
use crate::functions::symbolic_sums::as_power;

/// A Gaussian integer.
type Gaussian = (i128, i128);

/// A coefficient with the powers it belongs to: base and exponent `p/q`.
type Term = (Gaussian, Vec<(Expr, i128, i128)>);

fn norm((a, b): Gaussian) -> Option<i128> {
  a.checked_mul(a)?.checked_add(b.checked_mul(b)?)
}

fn multiply((a, b): Gaussian, (c, d): Gaussian) -> Option<Gaussian> {
  Some((
    a.checked_mul(c)?.checked_sub(b.checked_mul(d)?)?,
    a.checked_mul(d)?.checked_add(b.checked_mul(c)?)?,
  ))
}

/// The Gaussian integer nearest to `x/y`.
fn nearest_quotient(x: Gaussian, y: Gaussian) -> Option<Gaussian> {
  let n = norm(y)?;
  let (re, im) = multiply(x, (y.0, -y.1))?;
  let round = |v: i128| (v + n / 2).div_euclid(n);
  Some((round(re), round(im)))
}

fn divisor(mut x: Gaussian, mut y: Gaussian) -> Option<Gaussian> {
  while y != (0, 0) {
    let q = nearest_quotient(x, y)?;
    let (re, im) = multiply(q, y)?;
    (x, y) = (y, (x.0 - re, x.1 - im));
  }
  Some(x)
}

fn number((re, im): Gaussian) -> Expr {
  if im == 0 {
    return Expr::Integer(re);
  }
  call("Complex", vec![Expr::Integer(re), Expr::Integer(im)])
}

/// Whether `e` has an exact complex number in it.
fn is_complex(e: &Expr) -> bool {
  match e {
    Expr::Constant(c) | Expr::Identifier(c) => c == "I",
    Expr::FunctionCall { name, .. } if name == "Complex" => true,
    _ => crate::syntax::expr_children(e).into_iter().any(is_complex),
  }
}

/// A term as its coefficient, a Gaussian integer, and the powers in it.
/// `None` for fractional or inexact coefficients and symbolic exponents.
fn powers_of(term: &Expr) -> Option<Term> {
  let mut coefficient = (1, 0);
  let mut powers = Vec::new();
  for factor in collect_multiplicative_factors(term) {
    if let Some(((a, 1), (b, 1))) = try_extract_complex_exact(&factor) {
      coefficient = multiply(coefficient, (a, b))?;
      continue;
    }
    let (base, exponent) =
      as_power(&factor).unwrap_or((factor.clone(), Expr::Integer(1)));
    let (p, q) = expr_to_rational(&exponent)?;
    powers.push((base, p, q));
  }
  Some((coefficient, powers))
}

/// The unit times the content of the sum `e`, and what is left of it.
/// `None` where nothing comes out or `e` has other coefficients. The powers of
/// `main` count first for the leading term.
fn content(e: &Expr, main: Option<&Expr>) -> Option<(Gaussian, Expr)> {
  let mut terms: Vec<Expr> = Vec::new();
  let mut parts: Vec<Term> = Vec::new();
  for term in collect_additive_terms(e) {
    let (coefficient, powers) = powers_of(&term)?;
    // (`x + I x` is one term.)
    let same = parts.iter_mut().find(|(_, others)| {
      others.len() == powers.len()
        && others.iter().zip(&powers).all(|(a, b)| {
          (a.1, a.2) == (b.1, b.2) && crate::evaluator::expr_equal(&a.0, &b.0)
        })
    });
    if let Some((sum, _)) = same {
      *sum = (
        sum.0.checked_add(coefficient.0)?,
        sum.1.checked_add(coefficient.1)?,
      );
    } else {
      terms.push(term);
      parts.push((coefficient, powers));
    }
  }
  if terms.len() < 2 {
    return None;
  }
  let mut common = (0, 0);
  for (coefficient, _) in &parts {
    common = divisor(common, *coefficient)?;
  }
  // The leading term.
  let mut variables: Vec<&Expr> = main.into_iter().collect();
  for (base, _, _) in parts.iter().flat_map(|(_, powers)| powers) {
    if !variables
      .iter()
      .any(|v| crate::evaluator::expr_equal(v, base))
    {
      variables.push(base);
    }
  }
  let degrees = |powers: &[(Expr, i128, i128)]| -> Vec<f64> {
    variables
      .iter()
      .map(|v| {
        powers
          .iter()
          .filter(|(base, _, _)| crate::evaluator::expr_equal(base, v))
          .map(|(_, p, q)| *p as f64 / *q as f64)
          .sum()
      })
      .collect()
  };
  let (leading, _) = parts.iter().max_by(|(_, a), (_, b)| {
    degrees(a)
      .partial_cmp(&degrees(b))
      .unwrap_or(std::cmp::Ordering::Equal)
  })?;
  // The associate of the divisor that turns it into the first quadrant.
  let quotient = |x: Gaussian, y: Gaussian| -> Option<Gaussian> {
    let q = nearest_quotient(x, y)?;
    (multiply(q, y)? == x).then_some(q)
  };
  let common = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    .into_iter()
    .filter_map(|unit| multiply(unit, common))
    .find(|divisor| {
      quotient(*leading, *divisor).is_some_and(|(re, im)| re > 0 && im >= 0)
    })?;
  let rest = terms
    .iter()
    .zip(&parts)
    .map(|(term, (coefficient, _))| {
      let numeric = |f: &Expr| try_extract_complex_exact(f).is_some();
      let mut factors: Vec<Expr> = collect_multiplicative_factors(term)
        .into_iter()
        .filter(|f| !numeric(f))
        .collect();
      factors.insert(0, number(quotient(*coefficient, common)?));
      Some(times(factors))
    })
    .collect::<Option<Vec<_>>>()?;
  let rest = crate::evaluator::evaluate_expr_to_expr(&plus(rest)).ok()?;
  Some((common, rest))
}

/// Whether `e` has a root of a number (`Sqrt[2]`).
fn has_numeric_root(e: &Expr) -> bool {
  as_power(e).is_some_and(|(base, exponent)| {
    expr_to_rational(&base).is_some()
      && expr_to_rational(&exponent).is_some_and(|(_, q)| q != 1)
  }) || crate::syntax::expr_children(e)
    .into_iter()
    .any(has_numeric_root)
}

fn is_number(e: &Expr) -> bool {
  try_extract_complex_exact(e).is_some()
}

/// The numerator or denominator of a fraction with what was taken out of it:
/// `constant` over `divided`, a multiplier for the fraction.
struct Side {
  factors: Vec<Expr>,
  constant: Gaussian,
  divided: i128,
  found: bool,
}

/// The factors of one side, those with something to take out changed. To
/// divide by a number, the fraction is multiplied by its conjugate over its
/// norm.
fn side(
  e: &Expr,
  below: bool,
  combined: bool,
  main: Option<&Expr>,
) -> Option<Side> {
  let mut out = Side {
    factors: Vec::new(),
    constant: (1, 0),
    divided: 1,
    found: false,
  };
  for factor in collect_multiplicative_factors(e) {
    let (base, exponent) = match as_power(&factor) {
      Some((base, Expr::Integer(k @ 1..))) => (base, k),
      _ => (factor.clone(), 1),
    };
    let taken = content(&base, main)
      .filter(|(c, _)| c.1 != 0 || (below && combined && *c == (-1, 0)));
    let Some((taken, rest)) = taken else {
      out.factors.push(factor);
      continue;
    };
    out.found = true;
    let step = if below { (taken.0, -taken.1) } else { taken };
    for _ in 0..exponent {
      out.constant = multiply(out.constant, step)?;
      if below {
        out.divided = out.divided.checked_mul(norm(taken)?)?;
      }
    }
    out.factors.push(if exponent == 1 {
      rest
    } else {
      pow2(rest, Expr::Integer(exponent))
    });
  }
  Some(out)
}

/// `value`, a fraction over a common denominator, with the units and
/// divisors taken out of its sums. `combined` tells that the denominator is
/// one of several fractions that were added: then the numerator only takes
/// up what leaves the denominator.
pub fn normalized(
  value: &Expr,
  combined: bool,
  main: Option<&Expr>,
) -> Option<Expr> {
  if !is_complex(value) || crate::syntax::contains_inexact(value) {
    return None;
  }
  let (numerator, denominator) = super::together::extract_num_den(value);
  let below = side(&denominator, true, combined, main)?;
  let factors = collect_multiplicative_factors(&numerator);
  let sums = factors
    .iter()
    .filter(|f| collect_additive_terms(f).len() > 1)
    .count();
  let plain = expr_to_rational(&denominator).is_some();
  let above = if combined || plain && has_numeric_root(&numerator) {
    None
  } else {
    side(&numerator, false, combined, main)
  };
  let total = |above: Option<&Side>| {
    above.map_or(Some(below.constant), |a| {
      multiply(a.constant, below.constant)
    })
  };
  // A unit in front of several factors is no gain, unless it is real or
  // comes from a power.
  let single = factors.iter().filter(|f| !is_number(f)).count() == 1
    || factors.iter().any(|f| {
      as_power(f).is_some_and(|(base, k)| {
        matches!(k, Expr::Integer(2..)) && content(&base, main).is_some()
      })
    });
  let above = above.filter(|a| {
    a.found && (single || total(Some(a)).is_some_and(|(_, im)| im == 0))
  });
  if !below.found && above.is_none() {
    return None;
  }
  let constant = total(above.as_ref())?;
  let divided = below.divided;
  let above = above.map_or_else(|| vec![numerator.clone()], |a| a.factors);
  let below = below.factors;
  let constant = crate::evaluator::evaluate_expr_to_expr(&div2(
    number(constant),
    Expr::Integer(divided),
  ))
  .ok()?;
  let above = if combined && sums == 1 {
    vec![
      crate::evaluator::evaluate_function_call_ast(
        "Expand",
        &[times2(constant, numerator)],
      )
      .ok()?,
    ]
  } else {
    let mut all = vec![constant];
    all.extend(above);
    all
  };
  let mut factors = above;
  factors.extend(below.into_iter().map(|f| match as_power(&f) {
    Some((base, Expr::Integer(k))) => pow2(base, Expr::Integer(-k)),
    _ => pow2(f, Expr::Integer(-1)),
  }));
  crate::evaluator::evaluate_expr_to_expr(&times(factors)).ok()
}

/// Whether fractions with symbolic denominators are added in `e`.
pub fn adds_fractions(e: &Expr) -> bool {
  let terms = collect_additive_terms(e);
  terms.len() > 1
    && terms.iter().any(|term| {
      let (_, denominator) = super::together::extract_num_den(term);
      !crate::functions::predicate_ast::is_numeric_q(&denominator)
    })
}

/// `result`, what `name` made of `argument`, with the units and divisors
/// taken out where `name` does so.
pub fn with_content_taken_out(
  name: &str,
  argument: &Expr,
  result: Expr,
) -> Expr {
  if !is_complex(&result) {
    return result;
  }
  // The powers of an exponential count as those of a variable.
  if matches!(name, "Together" | "Cancel")
    && let Some(taken) = super::cancel::cancel_exponentials(&result)
  {
    return taken;
  }
  if let (
    Expr::Comparison {
      operands: arguments,
      ..
    },
    Expr::Comparison {
      operands,
      operators,
    },
  ) = (argument, &result)
    && arguments.len() == operands.len()
  {
    return Expr::Comparison {
      operands: arguments
        .iter()
        .zip(operands)
        .map(|(a, r)| with_content_taken_out(name, a, r.clone()))
        .collect(),
      operators: operators.clone(),
    };
  }
  if let (Expr::List(arguments), Expr::List(results)) = (argument, &result)
    && arguments.len() == results.len()
  {
    return Expr::List(
      arguments
        .iter()
        .zip(results.iter())
        .map(|(a, r)| with_content_taken_out(name, a, r.clone()))
        .collect(),
    );
  }
  let (_, denominator) = super::together::extract_num_den(&result);
  let whole = matches!(denominator, Expr::Integer(1));
  let terms = collect_additive_terms(&result);
  let taken = match name {
    "Together" => normalized(&result, adds_fractions(argument), None),
    "FactorTerms" => normalized(&result, false, None),
    // A fraction without a numerator stays, and so does a polynomial.
    "Cancel"
      if !whole
        && terms.len() == 1
        && !matches!(
          super::together::extract_num_den(argument).0,
          Expr::Integer(1)
        ) =>
    {
      normalized(&result, false, None)
    }
    "Factor" if expr_to_rational(&denominator).is_none() => {
      normalized(&result, false, None)
    }
    "Apart" if !whole || terms.len() > 1 => {
      // (Over the last of the variables.)
      let mut variables = std::collections::HashSet::new();
      super::collect_variables(&result, &mut variables);
      variables.remove("I");
      let main = variables.into_iter().max().map(Expr::Identifier);
      let taken: Vec<Expr> = terms
        .iter()
        .map(|t| {
          let (_, below) = super::together::extract_num_den(t);
          (!matches!(below, Expr::Integer(_)))
            .then(|| normalized(t, false, main.as_ref()))
            .flatten()
            .unwrap_or_else(|| t.clone())
        })
        .collect();
      crate::evaluator::evaluate_expr_to_expr(&plus(taken)).ok()
    }
    _ => None,
  };
  taken.unwrap_or(result)
}
