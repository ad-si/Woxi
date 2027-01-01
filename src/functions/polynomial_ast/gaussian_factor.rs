//! Factors of polynomials with complex coefficients, over the Gaussian
//! integers.
//!
//! `Factor`, `Cancel`, `Together` and `PolynomialGCD` work over `Q(I)` as
//! soon as `I` appears in what they are given: `x^2 + I x + 2` is
//! `(-I + x) (2 I + x)`. Polynomials in one variable are split by Trager's
//! algorithm (the factors of a norm over the rationals give those over the
//! field). Polynomials in several are mapped to one variable by Kronecker's
//! substitution, and the factors found there are put together again.
use super::factor::quadratic_field::{self as qf, Elt};
use super::*;
use crate::functions::math_ast::bigint_to_expr;
use crate::functions::predicate_ast::is_numeric_q;
use crate::functions::symbolic_sums::as_power;
use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};
use std::collections::BTreeMap;

/// The field: `Q(Sqrt[-1])`.
const D: i128 = -1;
/// The highest degree of a polynomial in one variable that is split.
const MOST_DEGREE: usize = 80;
/// The most factors in one variable that are put together.
const MOST_PARTS: usize = 14;

/// A polynomial: the exponents of the variables with the coefficients.
type Sparse = BTreeMap<Vec<u32>, Elt>;

/// A polynomial over `Q(I)` with the variables of its exponents.
struct Polynomial {
  variables: Vec<Expr>,
  terms: Sparse,
}

/// `constant`, and the factors with their multiplicities: primitive over the
/// Gaussian integers, with a leading coefficient in the first quadrant.
struct Factored {
  constant: Elt,
  factors: Vec<(Sparse, i128)>,
}

fn element(re: BigInt, im: BigInt, denominator: BigInt) -> Elt {
  (qf::rat(re, denominator.clone()), qf::rat(im, denominator))
}

fn one() -> Elt {
  element(BigInt::one(), BigInt::zero(), BigInt::one())
}

/// An exact complex number as an element of the field.
fn number(e: &Expr) -> Option<Elt> {
  let terms = collect_additive_terms(e);
  if terms.len() > 1 {
    return terms
      .iter()
      .try_fold(qf::zero(), |sum, t| Some(qf::add(&sum, &number(t)?)));
  }
  let factors = collect_multiplicative_factors(e);
  if factors.len() > 1 {
    return factors
      .iter()
      .try_fold(one(), |all, f| Some(qf::mul(D, &all, &number(f)?)));
  }
  let rational = crate::functions::math_ast::expr_to_big_rational;
  if let Some((n, d)) = rational(e) {
    return Some(element(n, BigInt::zero(), d));
  }
  match e {
    Expr::Identifier(s) | Expr::Constant(s) if s == "I" => {
      Some(element(BigInt::zero(), BigInt::one(), BigInt::one()))
    }
    Expr::FunctionCall { name, args }
      if name == "Complex" && args.len() == 2 =>
    {
      let (re, im) = (rational(&args[0])?, rational(&args[1])?);
      Some((qf::rat(re.0, re.1), qf::rat(im.0, im.1)))
    }
    _ => None,
  }
}

/// Whether the imaginary unit or a complex number is in `e`.
pub(crate) fn has_complex_number(e: &Expr) -> bool {
  match e {
    Expr::Identifier(s) | Expr::Constant(s) => s == "I",
    Expr::FunctionCall { name, .. } if name == "Complex" => true,
    _ => crate::syntax::expr_children(e)
      .into_iter()
      .any(has_complex_number),
  }
}

/// The variables of `e`: everything raised to an integer power that is no
/// number. `None` for radicals, inexact numbers and symbolic exponents.
fn collect_variables(e: &Expr, out: &mut Vec<Expr>) -> Option<()> {
  for term in collect_additive_terms(e) {
    for factor in collect_multiplicative_factors(&term) {
      if number(&factor).is_some() {
        continue;
      }
      let (base, exponent) =
        as_power(&factor).unwrap_or((factor.clone(), Expr::Integer(1)));
      if !matches!(exponent, Expr::Integer(1..))
        || is_numeric_q(&base)
        || matches!(&base, Expr::List(_) | Expr::Comparison { .. })
      {
        return None;
      }
      if !out.iter().any(|v| crate::evaluator::expr_equal(v, &base)) {
        out.push(base);
      }
    }
  }
  Some(())
}

/// The expanded polynomial `e` in the given variables.
fn sparse(e: &Expr, variables: &[Expr]) -> Option<Sparse> {
  let mut terms = Sparse::new();
  for term in collect_additive_terms(e) {
    let mut coefficient = one();
    let mut exponents = vec![0u32; variables.len()];
    for factor in collect_multiplicative_factors(&term) {
      if let Some(n) = number(&factor) {
        coefficient = qf::mul(D, &coefficient, &n);
        continue;
      }
      let (base, exponent) =
        as_power(&factor).unwrap_or((factor.clone(), Expr::Integer(1)));
      let Expr::Integer(k) = exponent else {
        return None;
      };
      let at = variables
        .iter()
        .position(|v| crate::evaluator::expr_equal(v, &base))?;
      exponents[at] += u32::try_from(k).ok()?;
    }
    add_term(&mut terms, exponents, &coefficient);
  }
  Some(terms)
}

fn add_term(terms: &mut Sparse, exponents: Vec<u32>, coefficient: &Elt) {
  let sum = match terms.get(&exponents) {
    Some(before) => qf::add(before, coefficient),
    None => coefficient.clone(),
  };
  if qf::is_zero(&sum) {
    terms.remove(&exponents);
  } else {
    terms.insert(exponents, sum);
  }
}

/// The polynomials of several expressions in the variables of all of them.
fn polynomials(expressions: &[&Expr]) -> Option<Vec<Polynomial>> {
  let expanded: Vec<Expr> = expressions
    .iter()
    .map(|e| expand_and_combine(e))
    .map(|e| crate::quietly(|| crate::evaluator::evaluate_expr_to_expr(&e)))
    .collect::<Result<_, _>>()
    .ok()?;
  let mut variables = Vec::new();
  for e in &expanded {
    collect_variables(e, &mut variables)?;
  }
  crate::functions::list_helpers_ast::stable_sort_by(
    &mut variables,
    crate::functions::list_helpers_ast::canonical_cmp,
  );
  expanded
    .iter()
    .map(|e| {
      Some(Polynomial {
        variables: variables.clone(),
        terms: sparse(e, &variables)?,
      })
    })
    .collect()
}

fn product(a: &Sparse, b: &Sparse) -> Sparse {
  let mut out = Sparse::new();
  for (ea, ca) in a {
    for (eb, cb) in b {
      let exponents = ea.iter().zip(eb).map(|(x, y)| x + y).collect();
      add_term(&mut out, exponents, &qf::mul(D, ca, cb));
    }
  }
  out
}

/// `a/b` where `b` divides `a`.
fn quotient(a: &Sparse, b: &Sparse) -> Option<Sparse> {
  let (lead, lead_coefficient) = b.last_key_value()?;
  let inverse = qf::inv(D, lead_coefficient);
  let mut rest = a.clone();
  let mut out = Sparse::new();
  while let Some((exponents, coefficient)) = rest.last_key_value() {
    let shift: Vec<u32> = exponents
      .iter()
      .zip(lead)
      .map(|(x, y)| x.checked_sub(*y))
      .collect::<Option<_>>()?;
    let factor = qf::mul(D, coefficient, &inverse);
    for (eb, cb) in b {
      let at = eb.iter().zip(&shift).map(|(x, y)| x + y).collect();
      add_term(&mut rest, at, &qf::neg(&qf::mul(D, &factor, cb)));
    }
    out.insert(shift, factor);
  }
  Some(out)
}

fn scaled(p: &Sparse, by: &Elt) -> Sparse {
  p.iter()
    .map(|(e, c)| (e.clone(), qf::mul(D, c, by)))
    .collect()
}

fn common_multiple(a: &BigInt, b: &BigInt) -> BigInt {
  a / crate::functions::math_ast::gcd_bigint(a, b) * b
}

/// A Gaussian integer.
type Gaussian = (BigInt, BigInt);

fn nearest_quotient(x: &Gaussian, y: &Gaussian) -> Gaussian {
  let norm = &y.0 * &y.0 + &y.1 * &y.1;
  let re = &x.0 * &y.0 + &x.1 * &y.1;
  let im = &x.1 * &y.0 - &x.0 * &y.1;
  let round = |v: BigInt| {
    let top: BigInt = v * 2 + &norm;
    let bottom: BigInt = &norm * BigInt::from(2);
    let quotient = &top / &bottom;
    if top.is_negative() && &quotient * &bottom != top {
      quotient - 1
    } else {
      quotient
    }
  };
  (round(re), round(im))
}

fn divisor(mut x: Gaussian, mut y: Gaussian) -> Gaussian {
  while !y.0.is_zero() || !y.1.is_zero() {
    let q = nearest_quotient(&x, &y);
    let rest = (
      &x.0 - (&q.0 * &y.0 - &q.1 * &y.1),
      &x.1 - (&q.0 * &y.1 + &q.1 * &y.0),
    );
    (x, y) = (y, rest);
  }
  x
}

/// The unit that turns `z` into the first quadrant.
fn quadrant_unit(z: &Elt) -> Elt {
  let units = [(1, 0), (0, 1), (-1, 0), (0, -1)];
  units
    .into_iter()
    .map(|(a, b)| element(BigInt::from(a), BigInt::from(b), BigInt::one()))
    .find(|unit| {
      let (re, im) = qf::mul(D, z, unit);
      re.0.is_positive() && !im.0.is_negative()
    })
    .unwrap_or_else(one)
}

/// The associate of `p` that is primitive over the Gaussian integers and
/// leads with a coefficient in the first quadrant.
fn primitive(p: &Sparse) -> Sparse {
  let mut denominator = BigInt::one();
  for (re, im) in p.values() {
    for (_, d) in [re, im] {
      denominator = common_multiple(&denominator, d);
    }
  }
  let mut common: Gaussian = (BigInt::zero(), BigInt::zero());
  for (re, im) in p.values() {
    let whole = |(n, d): &qf::Rat| n * (&denominator / d);
    common = divisor(common, (whole(re), whole(im)));
  }
  let by = element(common.0, common.1, denominator);
  let p = scaled(p, &qf::inv(D, &by));
  let Some((_, lead)) = p.last_key_value() else {
    return p;
  };
  let unit = quadrant_unit(lead);
  scaled(&p, &unit)
}

/// The irreducible factors over `Q` of a polynomial with rational
/// coefficients.
fn rational_factors(p: &qf::Poly) -> Option<Vec<qf::Poly>> {
  let variable = Expr::Identifier("gaussian$t".to_string());
  let mut denominator = BigInt::one();
  for (re, im) in p {
    if !im.0.is_zero() {
      return None;
    }
    denominator = common_multiple(&denominator, &re.1);
  }
  let sum = crate::helpers::plus(
    p.iter()
      .enumerate()
      .filter(|(_, c)| !qf::is_zero(c))
      .map(|(k, (re, _))| {
        times2(
          bigint_to_expr(&re.0 * (&denominator / &re.1)),
          pow2(variable.clone(), Expr::Integer(k as i128)),
        )
      })
      .collect(),
  );
  let sum = crate::evaluator::evaluate_expr_to_expr(&sum).ok()?;
  let listed = factor_list_ast(&[sum]).ok()?;
  let Expr::List(pairs) = &listed else {
    return None;
  };
  let variables = [variable];
  let mut out = Vec::new();
  for pair in pairs {
    let Expr::List(pair) = pair else {
      return None;
    };
    let factor = sparse(&pair[0], &variables)?;
    if factor.keys().all(|e| e[0] == 0) {
      continue;
    }
    out.push(dense(&factor));
  }
  Some(out)
}

/// A polynomial in one variable as the list of its coefficients.
fn dense(p: &Sparse) -> qf::Poly {
  let degree = p.keys().map(|e| e[0] as usize).max().unwrap_or(0);
  let mut out = vec![qf::zero(); degree + 1];
  for (e, c) in p {
    out[e[0] as usize] = c.clone();
  }
  out
}

fn from_dense(p: &qf::Poly) -> Sparse {
  p.iter()
    .enumerate()
    .filter(|(_, c)| !qf::is_zero(c))
    .map(|(k, c)| (vec![k as u32], c.clone()))
    .collect()
}

/// The monic irreducible factors over `Q(I)` of a polynomial in one
/// variable, with their multiplicities.
fn split_univariate(p: &qf::Poly) -> Option<Vec<(qf::Poly, u32)>> {
  if p.len() > MOST_DEGREE + 1 {
    return None;
  }
  let monic = |p: &qf::Poly| -> qf::Poly {
    let inverse = qf::inv(D, p.last().expect("nonzero polynomial"));
    p.iter().map(|c| qf::mul(D, c, &inverse)).collect()
  };
  let mut out = Vec::new();
  for (part, multiplicity) in super::factor::square_free_parts(D, &monic(p)) {
    let multiplicity = multiplicity as u32;
    if part.len() == 2 {
      out.push((part, multiplicity));
      continue;
    }
    // A shift along the imaginary axis whose norm has no repeated factor.
    let shift =
      |s: i128| element(BigInt::zero(), BigInt::from(s), BigInt::one());
    let (s, shifted, norm) = (0..40).find_map(|s| {
      let shifted = qf::shift(D, &part, &shift(-s));
      let norm = qf::pmul(D, &shifted, &qf::conjugate(&shifted));
      let common = qf::gcd(D, &norm, &qf::derivative(D, &norm));
      (common.len() == 1).then_some((s, shifted, norm))
    })?;
    for factor in rational_factors(&norm)? {
      let common = qf::gcd(D, &shifted, &factor);
      if common.len() > 1 {
        out.push((monic(&qf::shift(D, &common, &shift(s))), multiplicity));
      }
    }
  }
  Some(out)
}

/// The irreducible factors of `p` up to constants, one for each time it
/// divides `p`.
fn split(p: &Sparse) -> Option<Vec<Sparse>> {
  let count = p.keys().next()?.len();
  let degrees: Vec<u32> = (0..count)
    .map(|i| p.keys().map(|e| e[i]).max().unwrap_or(0))
    .collect();
  let mut out = Vec::new();
  // The powers of the variables in every term.
  let mut rest = p.clone();
  for i in 0..count {
    let common = p.keys().map(|e| e[i]).min().unwrap_or(0);
    if common > 0 {
      let mut exponents = vec![0; count];
      exponents[i] = 1;
      let variable: Sparse = [(exponents, one())].into_iter().collect();
      out.extend(std::iter::repeat_n(variable, common as usize));
      rest = rest
        .into_iter()
        .map(|(mut e, c)| {
          e[i] -= common;
          (e, c)
        })
        .collect();
    }
  }
  if rest.len() == 1 {
    return Some(out);
  }
  let used: Vec<usize> = (0..count)
    .filter(|i| degrees[*i] > 0 && rest.keys().any(|e| e[*i] > 0))
    .collect();
  // One variable.
  if let [only] = used[..] {
    let single: Sparse = rest
      .iter()
      .map(|(e, c)| (vec![e[only]], c.clone()))
      .collect();
    for (factor, multiplicity) in split_univariate(&dense(&single))? {
      let factor: Sparse = from_dense(&factor)
        .into_iter()
        .map(|(e, c)| {
          let mut exponents = vec![0; count];
          exponents[only] = e[0];
          (exponents, c)
        })
        .collect();
      out.extend(std::iter::repeat_n(factor, multiplicity as usize));
    }
    return Some(out);
  }
  // Terms of one degree: the last variable is 1 and comes back after.
  let total = |e: &Vec<u32>| e.iter().sum::<u32>();
  let degree = rest.keys().map(total).max()?;
  if rest.keys().all(|e| total(e) == degree) {
    let last = *used.last()?;
    let reduced: Sparse = rest
      .iter()
      .map(|(e, c)| {
        let mut e = e.clone();
        e[last] = 0;
        (e, c.clone())
      })
      .collect();
    for factor in split(&reduced)? {
      let degree = factor.keys().map(total).max()?;
      out.push(
        factor
          .into_iter()
          .map(|(mut e, c)| {
            e[last] = degree - total(&e);
            (e, c)
          })
          .collect(),
      );
    }
    return Some(out);
  }
  // Kronecker's substitution.
  let bases: Vec<usize> = used
    .iter()
    .map(|i| rest.keys().map(|e| e[*i]).max().unwrap_or(0) as usize + 1)
    .collect();
  let size = bases
    .iter()
    .try_fold(1usize, |size, b| size.checked_mul(*b))
    .filter(|size| *size <= MOST_DEGREE)?;
  let mut single = vec![qf::zero(); size];
  for (e, c) in &rest {
    let mut at = 0;
    let mut weight = 1;
    for (i, base) in used.iter().zip(&bases) {
      at += e[*i] as usize * weight;
      weight *= base;
    }
    single[at] = c.clone();
  }
  while single.last().is_some_and(qf::is_zero) {
    single.pop();
  }
  let mut parts: Vec<qf::Poly> = Vec::new();
  for (factor, multiplicity) in split_univariate(&single)? {
    parts.extend(std::iter::repeat_n(factor, multiplicity as usize));
  }
  if parts.len() > MOST_PARTS {
    return None;
  }
  let back = |p: &qf::Poly| -> Sparse {
    from_dense(p)
      .into_iter()
      .map(|(e, c)| {
        let mut at = e[0] as usize;
        let mut exponents = vec![0; count];
        for (i, base) in used.iter().zip(&bases) {
          exponents[*i] = (at % base) as u32;
          at /= base;
        }
        (exponents, c)
      })
      .collect()
  };
  let mut size = 1;
  'sizes: while 2 * size <= parts.len() {
    crate::evaluator::check_limits().ok()?;
    for mask in 1u32..(1 << parts.len()) {
      // (Every set of parts once; the first part is in one of the two.)
      if mask.count_ones() as usize != size {
        continue;
      }
      let chosen = parts
        .iter()
        .enumerate()
        .filter(|(i, _)| mask & (1 << i) != 0)
        .map(|(_, p)| p)
        .fold(vec![one()], |all, p| qf::pmul(D, &all, p));
      let candidate = back(&chosen);
      if let Some(left) = quotient(&rest, &candidate) {
        out.push(candidate);
        rest = left;
        let mut i = 0;
        parts.retain(|_| {
          i += 1;
          mask & (1 << (i - 1)) == 0
        });
        continue 'sizes;
      }
    }
    size += 1;
  }
  out.push(rest);
  Some(out)
}

/// `p` as a constant times its normalized irreducible factors.
fn factored(p: &Polynomial) -> Option<Factored> {
  let mut factors: Vec<(Sparse, i128)> = Vec::new();
  let (_, lead) = p.terms.last_key_value()?;
  let mut constant = lead.clone();
  for factor in split(&p.terms)? {
    let factor = primitive(&factor);
    if factor.len() == 1 && factor.keys().all(|e| e.iter().all(|k| *k == 0)) {
      continue;
    }
    let (_, lead) = factor.last_key_value()?;
    constant = qf::mul(D, &constant, &qf::inv(D, lead));
    match factors.iter_mut().find(|(f, _)| *f == factor) {
      Some((_, multiplicity)) => *multiplicity += 1,
      None => factors.push((factor, 1)),
    }
  }
  Some(Factored { constant, factors })
}

fn element_expr((re, im): &Elt) -> Expr {
  let rational = |(n, d): &qf::Rat| {
    if d.is_one() {
      bigint_to_expr(n.clone())
    } else {
      call(
        "Rational",
        vec![bigint_to_expr(n.clone()), bigint_to_expr(d.clone())],
      )
    }
  };
  if im.0.is_zero() {
    return rational(re);
  }
  call("Complex", vec![rational(re), rational(im)])
}

fn expression(p: &Sparse, variables: &[Expr]) -> Expr {
  let sum = crate::helpers::plus(
    p.iter()
      .map(|(exponents, c)| {
        let mut factors = vec![element_expr(c)];
        factors.extend(
          exponents
            .iter()
            .zip(variables)
            .filter(|(k, _)| **k > 0)
            .map(|(k, v)| pow2(v.clone(), Expr::Integer(i128::from(*k)))),
        );
        times(factors)
      })
      .collect(),
  );
  crate::evaluator::evaluate_expr_to_expr(&sum).unwrap_or(sum)
}

/// A unit `I` or `-I` in front goes into a factor whose last term becomes
/// positive, or comes into the first quadrant: `I (-I + x) (I + x)` is `(1 + I x) (I + x)`.
fn place_unit(f: &mut Factored, variables: &[Expr]) {
  let unit = qf::inv(D, &quadrant_unit(&f.constant));
  if unit.1.0.is_zero() {
    return;
  }
  let positive = |p: &Sparse| {
    p.first_key_value().is_some_and(|(_, c)| {
      let (re, im) = qf::mul(D, c, &unit);
      re.0.is_positive() && !im.0.is_negative()
    })
  };
  let chosen = f
    .factors
    .iter()
    .enumerate()
    .filter(|(_, (p, multiplicity))| {
      *multiplicity == 1 && p.len() > 1 && positive(p)
    })
    .max_by(|(_, (a, _)), (_, (b, _))| {
      crate::functions::list_helpers_ast::canonical_cmp(
        &expression(a, variables),
        &expression(b, variables),
      )
    })
    .map(|(i, _)| i);
  if let Some(i) = chosen {
    f.factors[i].0 = scaled(&f.factors[i].0, &unit);
    f.constant = qf::mul(D, &f.constant, &qf::inv(D, &unit));
  }
}

fn product_expression(f: &Factored, variables: &[Expr]) -> Option<Expr> {
  let mut parts = vec![element_expr(&f.constant)];
  parts.extend(f.factors.iter().map(|(p, multiplicity)| {
    pow2(expression(p, variables), Expr::Integer(*multiplicity))
  }));
  crate::evaluator::evaluate_expr_to_expr(&times(parts)).ok()
}

/// The factors of the polynomial `e` over the Gaussian integers, when it has
/// any. The factors of a product are taken one by one.
pub(super) fn split_over_gaussian_integers(e: &Expr) -> Option<Expr> {
  let parts: Vec<(Expr, i128)> = collect_multiplicative_factors(e)
    .into_iter()
    .map(|f| match as_power(&f) {
      Some((base, Expr::Integer(k @ 1..))) => (base, k),
      _ => (f, 1),
    })
    .collect();
  let polynomials =
    polynomials(&parts.iter().map(|(base, _)| base).collect::<Vec<_>>())?;
  let variables = &polynomials[0].variables;
  let sums = polynomials.iter().filter(|p| p.terms.len() > 1).count();
  if sums == 0 {
    return None;
  }
  let mut all = Factored {
    constant: one(),
    factors: Vec::new(),
  };
  for (p, (_, power)) in polynomials.iter().zip(&parts) {
    let f = factored(p)?;
    if f.constant != one() {
      if *power > 4096 {
        return None;
      }
      for _ in 0..*power {
        all.constant = qf::mul(D, &all.constant, &f.constant);
      }
    }
    for (factor, multiplicity) in f.factors {
      let multiplicity = multiplicity.checked_mul(*power)?;
      match all.factors.iter_mut().find(|(g, _)| *g == factor) {
        Some((_, m)) => *m = m.checked_add(multiplicity)?,
        None => all.factors.push((factor, multiplicity)),
      }
    }
  }
  let unit = qf::inv(D, &quadrant_unit(&all.constant));
  if matches!(&all.factors[..], [(_, 1)]) && all.constant == unit {
    return None;
  }
  place_unit(&mut all, variables);
  product_expression(&all, variables)
}

/// The greatest common divisor of polynomials of which one has a complex
/// number in it.
pub(super) fn gaussian_gcd(expressions: &[Expr]) -> Option<Expr> {
  if !expressions.iter().any(has_complex_number) {
    return None;
  }
  let polynomials = polynomials(&expressions.iter().collect::<Vec<_>>())?;
  let variables = &polynomials[0].variables;
  if variables.is_empty() || polynomials.iter().any(|p| p.terms.is_empty()) {
    return None;
  }
  let (common, _) = common_factor(&polynomials)?;
  // The common divisor of the coefficients.
  let mut content: Gaussian = (BigInt::zero(), BigInt::zero());
  for (re, im) in polynomials.iter().flat_map(|p| p.terms.values()) {
    if !re.1.is_one() || !im.1.is_one() {
      content = (BigInt::one(), BigInt::zero());
      break;
    }
    content = divisor(content, (re.0.clone(), im.0.clone()));
  }
  let content = element(content.0, content.1, BigInt::one());
  let content = qf::mul(D, &content, &quadrant_unit(&content));
  Some(expression(&scaled(&common, &content), variables))
}

/// The product of the factors that all the polynomials have, and whether
/// there is any.
fn common_factor(polynomials: &[Polynomial]) -> Option<(Sparse, bool)> {
  let count = polynomials[0].variables.len();
  let all = polynomials
    .iter()
    .map(|p| {
      if p.terms.len() == 1 && p.terms.keys().all(|e| e.iter().all(|k| *k == 0))
      {
        return Some(Vec::new());
      }
      factored(p).map(|f| f.factors)
    })
    .collect::<Option<Vec<_>>>()?;
  let mut common: Sparse = [(vec![0; count], one())].into_iter().collect();
  let mut found = false;
  for (factor, multiplicity) in &all[0] {
    let times = all[1..]
      .iter()
      .map(|other| {
        other
          .iter()
          .find(|(f, _)| f == factor)
          .map_or(0, |(_, m)| *m)
      })
      .min()
      .unwrap_or(*multiplicity)
      .min(*multiplicity);
    for _ in 0..times {
      found = true;
      common = product(&common, factor);
    }
  }
  Some((common, found))
}

/// A fraction with a complex number in it without the factors that its
/// numerator and denominator have in common over the Gaussian integers.
/// With `together` the denominator is left in factors. `None` when there is
/// none.
pub(super) fn cancel_gaussian(
  numerator: &Expr,
  denominator: &Expr,
  together: bool,
) -> Option<(Expr, Expr)> {
  if !has_complex_number(numerator) && !has_complex_number(denominator) {
    return None;
  }
  let pair = polynomials(&[numerator, denominator])?;
  if pair.iter().any(|p| p.terms.is_empty()) {
    return None;
  }
  let (common, found) = common_factor(&pair)?;
  if !found {
    return None;
  }
  let variables = &pair[0].variables;
  let above = quotient(&pair[0].terms, &common)?;
  let below = quotient(&pair[1].terms, &common)?;
  let bottom = expression(&below, variables);
  let bottom = if together && below.len() > 1 {
    split_over_gaussian_integers(&bottom).unwrap_or(bottom)
  } else {
    bottom
  };
  Some((expression(&above, variables), bottom))
}

/// A polynomial, or a fraction of two, in its factors over the Gaussian
/// integers. `None` when neither part has any.
pub(super) fn factored_fraction(
  e: &Expr,
) -> Option<Result<Expr, InterpreterError>> {
  let (numerator, denominator) = super::together::extract_num_den(e);
  if matches!(denominator, Expr::Integer(1)) {
    return split_over_gaussian_integers(e).map(Ok);
  }
  if is_numeric_q(&denominator) {
    return split_over_gaussian_integers(&numerator)
      .map(|n| crate::evaluator::evaluate_expr_to_expr(&div2(n, denominator)));
  }
  let cancelled = cancel_gaussian(&numerator, &denominator, false);
  let (above, below) = cancelled.clone().unwrap_or((numerator, denominator));
  let top = split_over_gaussian_integers(&above);
  let bottom = split_over_gaussian_integers(&below);
  if cancelled.is_none() && top.is_none() && bottom.is_none() {
    return None;
  }
  Some(crate::evaluator::evaluate_expr_to_expr(&div2(
    top.unwrap_or(above),
    bottom.unwrap_or(below),
  )))
}
