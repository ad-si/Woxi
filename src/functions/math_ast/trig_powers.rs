//! Sums of circular or hyperbolic functions of multiples of one argument
//! that are a single product of powers: `(3 Cos[x] + Cos[3 x])/4` is
//! `Cos[x]^3`.

use crate::functions::math_ast::{expr_to_rational, make_rational};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::{call1, pow2, times, times2};
use crate::syntax::Expr;

type Fraction = (i128, i128);

fn reduced(n: i128, d: i128) -> Fraction {
  let g = crate::functions::math_ast::gcd_i128(n, d).abs().max(1);
  let g = if d < 0 { -g } else { g };
  (n / g, d / g)
}

fn add(a: Fraction, b: Fraction) -> Option<Fraction> {
  let n = a.0.checked_mul(b.1)?.checked_add(b.0.checked_mul(a.1)?)?;
  Some(reduced(n, a.1.checked_mul(b.1)?))
}

/// The Chebyshev polynomials T_m and U_(m - 1) by powers of the cosine.
fn chebyshev(m: usize) -> Option<(Vec<i128>, Vec<i128>)> {
  let next = |a: &[i128], b: &[i128]| -> Option<Vec<i128>> {
    let mut out = vec![0i128; b.len() + 1];
    for (i, c) in b.iter().enumerate() {
      out[i + 1] = c.checked_mul(2)?;
    }
    for (i, c) in a.iter().enumerate() {
      out[i] = out[i].checked_sub(*c)?;
    }
    Some(out)
  };
  let (mut t0, mut t1) = (vec![1], vec![0, 1]);
  let (mut u0, mut u1) = (vec![0], vec![1]);
  for _ in 0..m {
    (t0, t1) = (t1.clone(), next(&t0, &t1)?);
    (u0, u1) = (u1.clone(), next(&u0, &u1)?);
  }
  Some((t0, u0))
}

/// `(a, b, k)` with the polynomial being `k c^a (1 - c^2)^b`.
fn as_monomial(polynomial: &[Fraction]) -> Option<(usize, usize, Fraction)> {
  let low = polynomial.iter().position(|c| c.0 != 0)?;
  let high = polynomial.iter().rposition(|c| c.0 != 0)?;
  if (high - low) % 2 == 1 {
    return None;
  }
  let b = (high - low) / 2;
  let k = polynomial[low];
  let mut binomial = 1i128;
  for i in 0..=2 * b {
    let expected = if i % 2 == 1 {
      0
    } else {
      let j = (i / 2) as i128;
      if j > 0 {
        binomial = binomial.checked_mul(b as i128 - j + 1)? / j;
      }
      if j % 2 == 0 { binomial } else { -binomial }
    };
    if polynomial[low + i] != reduced(k.0.checked_mul(expected)?, k.1) {
      return None;
    }
  }
  Some((low, b, k))
}

/// The sum as such a product. The argument of the functions in it is that of
/// which all are multiples, or with `halved` half of it where only cosines
/// of even multiples occur, as in `1 - Cos[4 x]`, `2 Sin[2 x]^2`; without it
/// always the one with the coefficient 1.
pub(crate) fn trig_sum_as_powers(sum: &Expr, halved: bool) -> Option<Expr> {
  let sum =
    crate::evaluator::evaluate_expr_to_expr(&call1("Expand", sum.clone()))
      .ok()?;
  let terms = collect_additive_terms(&sum);
  if !(2..=20).contains(&terms.len()) {
    return None;
  }
  let mut argument: Option<Expr> = None;
  let mut hyperbolic: Option<bool> = None;
  // The sine terms and the others, by multiple.
  let mut parts: Vec<(bool, i128, Fraction)> = Vec::new();
  for term in &terms {
    let mut coefficient = (1, 1);
    let mut function = None;
    for factor in collect_multiplicative_factors(term) {
      if let Some((n, d)) = expr_to_rational(&factor) {
        coefficient =
          reduced(n.checked_mul(coefficient.0)?, d.checked_mul(coefficient.1)?);
      } else if function.replace(factor).is_some() {
        return None;
      }
    }
    let Some(function) = function else {
      parts.push((false, 0, coefficient));
      continue;
    };
    let Expr::FunctionCall { name, args } = &function else {
      return None;
    };
    let [inner] = args.as_slice() else {
      return None;
    };
    let (sine, is_hyperbolic) = match name.as_str() {
      "Sin" => (true, false),
      "Cos" => (false, false),
      "Sinh" => (true, true),
      "Cosh" => (false, true),
      _ => return None,
    };
    if *hyperbolic.get_or_insert(is_hyperbolic) != is_hyperbolic {
      return None;
    }
    let mut multiple = 1i128;
    let mut rest = Vec::new();
    for factor in collect_multiplicative_factors(inner) {
      match factor {
        Expr::Integer(n) if n > 0 => multiple = multiple.checked_mul(n)?,
        factor if expr_to_rational(&factor).is_some() => return None,
        factor => rest.push(factor),
      }
    }
    let rest = crate::evaluator::evaluate_expr_to_expr(&times(rest)).ok()?;
    if crate::functions::predicate_ast::is_numeric_q(&rest)
      || multiple > 40
      || argument
        .as_ref()
        .is_some_and(|a| !crate::evaluator::expr_equal(a, &rest))
    {
      return None;
    }
    argument = Some(rest);
    parts.push((sine, multiple, coefficient));
  }
  let (argument, hyperbolic) = (argument?, hyperbolic?);
  let common = parts.iter().fold(0, |g, (_, m, _)| {
    crate::functions::math_ast::gcd_i128(g, *m)
  });
  let sine = parts[0].0;
  if parts.iter().any(|p| p.0 != sine) {
    return None;
  }
  let units = if halved {
    vec![common, common / 2]
  } else {
    vec![1]
  };
  for unit in units {
    if unit == 0 || common % unit != 0 {
      continue;
    }
    let mut polynomial = vec![(0i128, 1i128); 42];
    for (_, multiple, coefficient) in &parts {
      let (t, u) = chebyshev((multiple / unit) as usize)?;
      for (i, c) in if sine { u } else { t }.into_iter().enumerate() {
        polynomial[i] = add(
          polynomial[i],
          reduced(c.checked_mul(coefficient.0)?, coefficient.1),
        )?;
      }
    }
    let Some((cosines, pairs, k)) = as_monomial(&polynomial) else {
      continue;
    };
    let x = times2(Expr::Integer(unit), argument.clone());
    let sines = 2 * pairs + usize::from(sine);
    // cosh^2 - 1 is sinh^2, where 1 - cos^2 is sin^2.
    let sign = if hyperbolic && pairs % 2 == 1 { -1 } else { 1 };
    let power = |name: &str, n: usize| {
      pow2(call1(name, x.clone()), Expr::Integer(n as i128))
    };
    let (cos, sin) = if hyperbolic {
      ("Cosh", "Sinh")
    } else {
      ("Cos", "Sin")
    };
    return crate::evaluator::evaluate_expr_to_expr(&times(vec![
      make_rational(sign * k.0, k.1),
      power(cos, cosines),
      power(sin, sines),
    ]))
    .ok();
  }
  None
}
