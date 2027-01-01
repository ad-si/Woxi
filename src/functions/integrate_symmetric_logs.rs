//! Logarithms of an integral that a substitution `u = x^k` gives as one.
//!
//! The integral of `x^(k - 1) g(x^k)` is one of `g` over `k`, so the factors
//! that `x^k` splits into stay together: `1/(x - x^3)` integrates to
//! `Log[x] - Log[1 - x^2]/2`, not to logarithms of `1 - x` and `1 + x`.

use crate::functions::polynomial_ast::coefficient::collect_additive_terms;
use crate::functions::polynomial_ast::collect_multiplicative_factors;
use crate::functions::polynomial_ast::together::extract_num_den;
use crate::functions::symbolic_sums::as_power;
use crate::helpers::*;
use crate::syntax::Expr;

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

/// The exponents of `var` in the terms of a polynomial with numbers as
/// coefficients, lowest first.
fn exponents(e: &Expr, var: &str) -> Option<Vec<i128>> {
  let Expr::List(ref coefficients) = eval(&call(
    "CoefficientList",
    vec![call1("Expand", e.clone()), id_expr(var)],
  ))?
  else {
    return None;
  };
  coefficients
    .iter()
    .all(|c| crate::functions::math_ast::expr_to_rational(c).is_some())
    .then(|| {
      (0..)
        .zip(coefficients.iter())
        .filter(|(_, c)| !matches!(c, Expr::Integer(0)))
        .map(|(n, _)| n)
        .collect()
    })
}

/// The largest `k` for which `f dx` is a rational function of `x^k` times
/// `d(x^k)`, with whether `f` has a polynomial part. `None` unless `k > 1`.
fn substituted_power(f: &Expr, var: &str) -> Option<(i128, bool)> {
  // (Constant factors make no difference.)
  let product = if collect_additive_terms(f).len() > 1 {
    &eval(&call1("Factor", f.clone()))?
  } else {
    f
  };
  let factors: Vec<Expr> = collect_multiplicative_factors(product)
    .into_iter()
    .filter(|e| !crate::functions::calculus_ast::is_constant_wrt(e, var))
    .collect();
  let whole = eval(&call1("Together", times(factors)))?;
  let (numerator, denominator) = extract_num_den(&whole);
  let above = exponents(&numerator, var)?;
  let below = exponents(&denominator, var)?;
  let (&a, &b) = (above.first()?, below.first()?);
  let gaps = above
    .iter()
    .map(|e| e - a)
    .chain(below.iter().map(|e| e - b));
  let k = gaps
    .chain([a - b + 1])
    .fold(0, crate::functions::math_ast::gcd_i128);
  (k > 1).then(|| (k, above.last() >= below.last()))
}

/// `coefficient Log[argument]`.
fn log_term(term: &Expr) -> Option<(Expr, Expr)> {
  let mut argument = None;
  let mut rest = Vec::new();
  for factor in collect_multiplicative_factors(term) {
    match &factor {
      Expr::FunctionCall { name, args }
        if name == "Log" && args.len() == 1 && argument.is_none() =>
      {
        argument = Some(args[0].clone());
      }
      _ => rest.push(factor),
    }
  }
  Some((eval(&times(rest))?, argument?))
}

struct Substitution<'a> {
  var: &'a str,
  k: i128,
  /// Whether the leading coefficients of the logarithms are positive, not
  /// their constants.
  monic: bool,
}

impl Substitution<'_> {
  /// The product of `factors` as a polynomial in `x^k`.
  fn product(&self, factors: &[Expr]) -> Option<Expr> {
    let product = eval(&call1("Expand", times(factors.to_vec())))?;
    let powers = exponents(&product, self.var)?;
    (powers.len() > 1 && powers.iter().all(|e| e % self.k == 0))
      .then_some(product)
  }

  /// A factor of a logarithm: its sign only adds a constant. The constant is
  /// positive where partial fractions in `x^k` were taken, and the leading
  /// coefficient otherwise.
  fn signed(&self, product: Expr, monic: bool) -> Option<Expr> {
    let Expr::List(ref coefficients) = eval(&call(
      "CoefficientList",
      vec![product.clone(), id_expr(self.var)],
    ))?
    else {
      return None;
    };
    let decisive = if monic {
      coefficients.last()?
    } else {
      coefficients.first()?
    };
    let (n, _) = crate::functions::math_ast::expr_to_rational(decisive)?;
    if n < 0 {
      eval(&call1("Expand", neg1(product)))
    } else {
      Some(product)
    }
  }

  /// The terms of a sum with the logarithms of equal coefficients whose
  /// arguments multiply to a polynomial in `x^k` as one.
  fn merged(&self, terms: &[Expr]) -> Option<Expr> {
    let mut others = Vec::new();
    let mut logs: Vec<(Expr, Vec<Expr>)> = Vec::new();
    for term in terms {
      let Some((coefficient, argument)) =
        log_term(term).filter(|(_, a)| exponents(a, self.var).is_some())
      else {
        others.push(term.clone());
        continue;
      };
      match logs
        .iter_mut()
        .find(|(c, _)| crate::evaluator::expr_equal(c, &coefficient))
      {
        Some((_, arguments)) => arguments.push(argument),
        None => logs.push((coefficient, vec![argument])),
      }
    }
    let mut changed = false;
    // One logarithm alone needs no partial fractions.
    let monic = self.monic
      || logs.len() == 1
        && logs[0].1.len() > 1
        && self.product(&logs[0].1).is_some()
        && !logs[0].1.iter().any(|a| matches!(a, Expr::Identifier(_)));
    for (coefficient, mut arguments) in logs {
      if arguments.len() > 6 {
        return None;
      }
      while !arguments.is_empty() {
        // The smallest set with the first argument whose product will do.
        let mut sets: Vec<u32> = (0..1u32 << (arguments.len() - 1))
          .map(|rest| rest << 1 | 1)
          .collect();
        sets.sort_by_key(|set| set.count_ones());
        let found = sets.into_iter().filter(|set| *set != 1).find_map(|set| {
          let chosen: Vec<Expr> = (0..)
            .zip(&arguments)
            .filter(|(i, _)| set >> i & 1 == 1)
            .map(|(_, a)| a.clone())
            .collect();
          Some((set, self.signed(self.product(&chosen)?, monic)?))
        });
        let first = &arguments[0];
        let (set, argument) = match found {
          Some(found)
            if self.product(std::slice::from_ref(first)).is_none() =>
          {
            changed = true;
            found
          }
          _ => (1, first.clone()),
        };
        others.push(times2(coefficient.clone(), call1("Log", argument)));
        let mut index = 0;
        arguments.retain(|_| {
          index += 1;
          set >> (index - 1) & 1 == 0
        });
      }
    }
    changed.then(|| plus(others))
  }

  fn rewritten(&self, e: &Expr) -> Option<Expr> {
    match e {
      Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
        let factors = collect_multiplicative_factors(&args[0]);
        // (One logarithm of a product keeps its sign.)
        return if factors.len() > 1 {
          Some(call1("Log", self.product(&factors)?))
        } else {
          None
        };
      }
      Expr::List(_) | Expr::Rule { .. } => return None,
      _ => {}
    }
    let terms = collect_additive_terms(e);
    if terms.len() > 1 {
      return self.merged(&terms);
    }
    // The factors of a denominator belong together in the same way.
    if let Some((base, exponent)) = as_power(e)
      && matches!(exponent, Expr::Integer(..0))
    {
      let factors = collect_multiplicative_factors(&base);
      return if factors.len() > 1 {
        Some(pow2(self.product(&factors)?, exponent))
      } else {
        None
      };
    }
    let factors = collect_multiplicative_factors(e);
    let (simple, rest): (Vec<Expr>, Vec<Expr>) =
      factors.into_iter().partition(|f| {
        as_power(f).is_some_and(|(base, exponent)| {
          matches!(exponent, Expr::Integer(-1))
            && collect_additive_terms(&base).len() > 1
        })
      });
    if simple.len() > 1 {
      let bases: Vec<Expr> = simple
        .iter()
        .filter_map(|f| as_power(f).map(|(base, _)| base))
        .collect();
      let mut product = rest;
      product.push(pow2(self.product(&bases)?, Expr::Integer(-1)));
      return Some(times(product));
    }
    None
  }
}

/// `primitive`, an integral of `f`, with the logarithms merged.
pub fn with_symmetric_logs(
  f: &Expr,
  var: &str,
  primitive: &Expr,
) -> Option<Expr> {
  if !crate::functions::dsolve_tools::mentions_head(primitive, "Log")
    && as_power(primitive).is_some()
    || crate::syntax::contains_inexact(f)
    || crate::functions::dsolve_tools::mentions_head(primitive, "Integrate")
    || !crate::functions::polynomial_ast::contains_var(f, var)
  {
    return None;
  }
  let splits = |e: &Expr| {
    crate::syntax::expr_to_string(e)
      .matches(&format!("{var})"))
      .count()
      > 1
      || crate::syntax::expr_to_string(e).matches("Log[").count() > 1
  };
  if !splits(primitive) {
    return None;
  }
  let (k, improper) = crate::quietly(|| substituted_power(f, var))?;
  let substitution = Substitution {
    var,
    k,
    monic: improper || collect_additive_terms(f).len() > 1,
  };
  let rewritten = crate::quietly(|| {
    crate::functions::string_ast::map_expr_tree(primitive, &|e| {
      substitution.rewritten(e)
    })
  });
  eval(&rewritten)
}

/// `value`, an integral of a rational function between rational numbers,
/// with its logarithms of numbers as one where that is shorter:
/// `2 Log[2] - Log[3]` is `Log[4/3]`.
pub fn with_one_log(f: &Expr, range: &[Expr], value: &Expr) -> Option<Expr> {
  use crate::functions::math_ast::{expr_to_big_rational, expr_to_rational};
  use num_bigint::BigInt;
  use num_traits::One;
  let [Expr::Identifier(var), low, high] = range else {
    return None;
  };
  let bound = |e: &Expr| {
    expr_to_rational(e).is_some()
      || crate::functions::calculus_ast::is_infinity(e)
      || crate::functions::calculus_ast::is_negative_infinity(e)
  };
  if !bound(low)
    || !bound(high)
    || crate::syntax::expr_to_string(value).matches("Log[").count() < 2
  {
    return None;
  }
  let whole = eval(&call1("Together", f.clone()))?;
  let (numerator, denominator) = extract_num_den(&whole);
  exponents(&numerator, var)?;
  exponents(&denominator, var)?;
  let mut constants = Vec::new();
  let mut logs: Vec<((i128, i128), (BigInt, BigInt))> = Vec::new();
  for term in collect_additive_terms(&eval(&call1("Expand", value.clone()))?) {
    if expr_to_rational(&term).is_some() {
      constants.push(term);
      continue;
    }
    let (coefficient, argument) = log_term(&term)?;
    logs.push((
      expr_to_rational(&coefficient)?,
      expr_to_big_rational(&argument).filter(|(n, d)| n.sign() == d.sign())?,
    ));
  }
  let gcd = crate::functions::math_ast::gcd_i128;
  let q = logs.iter().fold(1, |m, ((_, d), _)| m / gcd(m, *d) * d);
  let powers: Vec<i128> = logs.iter().map(|((n, d), _)| n * (q / d)).collect();
  if powers.iter().any(|p| p.abs() > 256) {
    return None;
  }
  let common = powers.iter().fold(0, |g, p| gcd(g, *p)).max(1);
  // `outside/q Log[…]`.
  let form = |outside: i128| {
    let (mut above, mut below) = (BigInt::one(), BigInt::one());
    for (power, (_, (n, d))) in powers.iter().zip(&logs) {
      let size = (power / outside).unsigned_abs() as u32;
      let (n, d) = if *power > 0 { (n, d) } else { (d, n) };
      above *= n.pow(size);
      below *= d.pow(size);
    }
    let sign = if above < below {
      std::mem::swap(&mut above, &mut below);
      -1
    } else {
      1
    };
    let number = crate::functions::math_ast::bigint_to_expr;
    let log = call1("Log", div2(number(above), number(below)));
    let coefficient =
      crate::functions::math_ast::make_rational(sign * outside, q);
    let mut terms = constants.clone();
    terms.push(times2(coefficient, log));
    eval(&plus(terms))
  };
  let count = crate::functions::polynomial_ast::simplify::wl_simplify_count;
  // (A whole multiple goes into the logarithm: `Log[64/27]`.)
  form(if q == 1 { 1 } else { common }).filter(|one| count(one) <= count(value))
}
