//! Sums with machine numbers in fractions and products, written the way
//! Wolfram leaves them: every number inexact, leading coefficients in front.

use super::*;
use crate::functions::symbolic_sums::as_power;
use crate::syntax::contains_inexact;

/// The number and the rest of a term.
fn number_and_rest(term: &Expr) -> Option<(Expr, Expr)> {
  let (numbers, rest): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(term)
      .into_iter()
      .partition(|f| {
        matches!(f, Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_))
          || matches!(f, Expr::FunctionCall { name, .. } if name == "Rational")
      });
  let number = crate::evaluator::evaluate_expr_to_expr(&times(numbers)).ok()?;
  let rest = crate::evaluator::evaluate_expr_to_expr(&times(rest)).ok()?;
  Some((number, rest))
}

fn value(number: &Expr) -> Option<f64> {
  crate::functions::math_ast::try_eval_to_f64(number)
}

fn is_one(e: &Expr) -> bool {
  matches!(e, Expr::Integer(1))
}

fn held_product(factors: Vec<Expr>) -> Expr {
  match factors.len() {
    0 => Expr::Integer(1),
    1 => factors.into_iter().next().expect("one factor"),
    _ => unevaluated("Times", &factors),
  }
}

/// The base and the degree of a term in a sum of one variable or kernel.
fn base_and_degree(rest: &Expr) -> (Expr, i128) {
  match as_power(rest) {
    Some((base, Expr::Integer(n))) if n > 0 => (base, n),
    _ => (rest.clone(), 1),
  }
}

/// `sum` with inexact numbers: `1 + 3*x` is `1. + 3.*x`. With `lead`, the
/// leading coefficient of a sum in one variable is taken out and returned;
/// `everywhere` writes the coefficient of every term.
fn machine_sum(
  sum: &Expr,
  lead: bool,
  everywhere: bool,
) -> Option<(Option<f64>, Expr)> {
  let terms = collect_additive_terms(sum)
    .iter()
    .map(number_and_rest)
    .collect::<Option<Vec<_>>>()?;
  let mut leading: Option<(Expr, i128, Expr)> = None;
  let mut univariate = true;
  for (number, rest) in &terms {
    if is_one(rest) {
      continue;
    }
    let (base, degree) = base_and_degree(rest);
    match &leading {
      Some((b, d, _)) => {
        if !crate::evaluator::expr_equal(b, &base)
          || matches!(rest, Expr::FunctionCall { name, .. } if name == "Times")
        {
          univariate = false;
        }
        if degree > *d {
          leading = Some((base, degree, number.clone()));
        }
      }
      None => leading = Some((base, degree, number.clone())),
    }
  }
  let (_, _, coefficient) = leading?;
  let taken = (lead && univariate && (everywhere || !is_one(&coefficient)))
    .then_some(coefficient);
  let divisor = match &taken {
    Some(c) => value(c)?,
    None => 1.0,
  };
  let exact_lead = !matches!(&taken, Some(Expr::Real(_)));
  let written = terms
    .into_iter()
    .map(|(number, rest)| {
      let quotient = value(&number)? / divisor;
      Some(if is_one(&rest) {
        Expr::Real(quotient)
      } else if quotient == 1.0
        && !everywhere
        && exact_lead
        && !matches!(number, Expr::Real(_))
      {
        rest
      } else {
        unevaluated("Times", &[Expr::Real(quotient), rest])
      })
    })
    .collect::<Option<Vec<_>>>()?;
  let taken = match &taken {
    Some(c) => Some(value(c)?),
    None => None,
  };
  Some((taken, unevaluated("Plus", &written)))
}

struct Product {
  coefficient: f64,
  number: bool,
  factors: Vec<Expr>,
}

fn machine_product(e: &Expr, lead: bool, everywhere: bool) -> Option<Product> {
  let mut product = Product {
    coefficient: 1.0,
    number: false,
    factors: Vec::new(),
  };
  for factor in collect_multiplicative_factors(e) {
    if let Some(v) = matches!(
      factor,
      Expr::Integer(_) | Expr::BigInteger(_) | Expr::Real(_)
    )
    .then(|| value(&factor))
    .flatten()
    {
      if !is_one(&factor) {
        product.coefficient *= v;
        product.number = true;
      }
      continue;
    }
    let (base, exponent) = match as_power(&factor) {
      Some((base, Expr::Integer(n))) if n > 0 => (base, n),
      _ => (factor.clone(), 1),
    };
    if collect_additive_terms(&base).len() < 2 {
      product.factors.push(factor);
      continue;
    }
    let (taken, sum) = machine_sum(&base, lead, everywhere)?;
    if let Some(c) = taken {
      product.coefficient *= c.powi(i32::try_from(exponent).ok()?);
      product.number = true;
    }
    product.factors.push(if exponent == 1 {
      sum
    } else {
      unevaluated("Power", &[sum, Expr::Integer(exponent)])
    });
  }
  Some(product)
}

/// A polynomial with machine numbers and exact fractions, combined: every
/// number is inexact and the leading coefficient in front, `3/2 + 0.4*x` is
/// `0.4*(3.75 + 1.*x)`. `None` without either.
pub(super) fn machine_sum_of_fractions(e: &Expr) -> Option<Expr> {
  let terms = collect_additive_terms(e);
  if terms.len() < 2
    || !contains_inexact(e)
    || super::real_powers::has_real_powers(e)
  {
    return None;
  }
  let numbered = terms
    .iter()
    .map(number_and_rest)
    .collect::<Option<Vec<_>>>()?;
  if !numbered.iter().any(
    |(n, _)| matches!(n, Expr::FunctionCall { name, .. } if name == "Rational"),
  ) || numbered
    .iter()
    .any(|(_, rest)| !is_one(&super::together::extract_num_den(rest).1))
  {
    return None;
  }
  let (taken, sum) = machine_sum(e, true, false)?;
  if let Some(c) = taken {
    return Some(held_product(vec![Expr::Real(c), sum]));
  }
  // In several variables the first coefficient is in front.
  let (first, _) = numbered.iter().find(|(_, rest)| !is_one(rest))?;
  let lead = value(first)?;
  let written = numbered
    .iter()
    .map(|(n, rest)| {
      let quotient = value(n)? / lead;
      let exact = quotient == 1.0
        && !matches!(n, Expr::Real(_))
        && !matches!(first, Expr::Real(_));
      Some(if is_one(rest) {
        Expr::Real(quotient)
      } else if exact {
        rest.clone()
      } else {
        unevaluated("Times", &[Expr::Real(quotient), rest.clone()])
      })
    })
    .collect::<Option<Vec<_>>>()?;
  Some(held_product(vec![
    Expr::Real(lead),
    unevaluated("Plus", &written),
  ]))
}

/// A combined fraction with machine numbers, or `None` when it has none or
/// no sum: `(1.5 + 2*x)/(1 + x)` is `(2.*(0.75 + x))/(1. + x)`, and
/// `x/(1.5 + 3*x)` is `(0.3333333333333333*x)/(0.5 + x)`.
pub(crate) fn machine_fraction(e: &Expr) -> Option<Expr> {
  if !contains_inexact(e) || super::real_powers::has_real_powers(e) {
    return None;
  }
  let (num, den) = super::together::extract_num_den(e);
  let has_sum = |e: &Expr| {
    collect_multiplicative_factors(e).iter().any(|f| {
      let base = as_power(f).map_or_else(|| f.clone(), |(base, _)| base);
      collect_additive_terms(&base).len() > 1
    })
  };
  let sum_above = has_sum(&num);
  let sum_below = has_sum(&den);
  if !sum_below && (!sum_above || matches!(den, Expr::Integer(1))) {
    return None;
  }
  let mut above = machine_product(&num, true, false)?;
  let below = machine_product(&den, !sum_above, false)?;
  if below.number {
    above.coefficient /= below.coefficient;
    above.number = true;
  }
  if above.number {
    above.factors.insert(0, Expr::Real(above.coefficient));
  }
  if below.factors.is_empty() {
    return Some(held_product(above.factors));
  }
  let below = held_product(below.factors);
  if above.factors.is_empty() {
    return Some(match as_power(&below) {
      Some((base, Expr::Integer(n))) => {
        unevaluated("Power", &[base, Expr::Integer(-n)])
      }
      _ => unevaluated("Power", &[below, Expr::Integer(-1)]),
    });
  }
  Some(div2(held_product(above.factors), below))
}

/// A product of powers of polynomials in one variable with machine numbers,
/// each factored by `factor`; `None` for anything else.
pub(super) fn machine_factors(
  e: &Expr,
  factor: impl Fn(&Expr) -> Result<Expr, InterpreterError>,
) -> Result<Option<Expr>, InterpreterError> {
  let factors = collect_multiplicative_factors(e);
  let mut variables = std::collections::HashSet::new();
  super::simplify::collect_variables(e, &mut variables);
  let positive_power = |f: &Expr| match as_power(f) {
    Some((base, Expr::Integer(n))) => (n > 0).then_some((base, n)),
    Some(_) => None,
    None => Some((f.clone(), 1)),
  };
  let Some(powers) = factors
    .iter()
    .map(positive_power)
    .collect::<Option<Vec<_>>>()
  else {
    return Ok(None);
  };
  let is_sum = |e: &Expr| collect_additive_terms(e).len() > 1;
  if !contains_inexact(e)
    || variables.len() != 1
    || !variables.iter().all(|v| is_polynomial(e, v))
    || (powers.len() == 1 && powers[0].1 == 1)
    || !powers.iter().any(|(base, _)| is_sum(base))
  {
    return Ok(None);
  }
  let mut coefficient = 1.0;
  let mut written: Vec<(Expr, i128)> = Vec::new();
  for (base, exponent) in powers {
    let parts = if is_sum(&base) {
      collect_multiplicative_factors(&factor(&base)?)
    } else {
      vec![base]
    };
    for part in parts {
      let (mut part, inner) = positive_power(&part).unwrap_or((part, 1));
      // (Exact factors become inexact with the others.)
      if is_sum(&part)
        && !contains_inexact(&part)
        && let Some((Some(taken), monic)) = machine_sum(&part, true, true)
      {
        let Ok(n) = i32::try_from(inner * exponent) else {
          return Ok(None);
        };
        coefficient *= taken.powi(n);
        part = monic;
      }
      if let Some(v) = value(&part) {
        let Ok(n) = i32::try_from(inner * exponent) else {
          return Ok(None);
        };
        coefficient *= v.powi(n);
      } else {
        written.push((part, inner * exponent));
      }
    }
  }
  let mut result = vec![Expr::Real(coefficient)];
  let mut factors: Vec<Expr> = written
    .into_iter()
    .map(|(base, n)| {
      if n == 1 {
        base
      } else {
        unevaluated("Power", &[base, Expr::Integer(n)])
      }
    })
    .collect();
  crate::functions::list_helpers_ast::stable_sort_by(&mut factors, |a, b| {
    crate::functions::list_helpers_ast::compare_exprs(b, a).cmp(&0)
  });
  result.extend(factors);
  Ok(Some(unevaluated("Times", &result)))
}

/// A polynomial in one variable with machine numbers as a multiple of its
/// monic form: `2.*x^2 - 2` is `2.*(-1. + 1.*x^2)`.
pub(super) fn machine_monic(e: &Expr) -> Option<Expr> {
  let mut variables = std::collections::HashSet::new();
  super::simplify::collect_variables(e, &mut variables);
  if variables.len() != 1
    || !variables.iter().all(|v| is_polynomial(e, v))
    || collect_additive_terms(e).len() < 2
  {
    return None;
  }
  let (taken, sum) = machine_sum(e, true, true)?;
  Some(unevaluated("Times", &[Expr::Real(taken?), sum]))
}

/// The partial fractions of a machine-number polynomial in one variable over
/// a linear one: `(x + 1.5)/(3 - 2 x)` is `-0.5 - 1.5/(-1.5 + 1.*x)`.
pub(crate) fn machine_linear_apart(
  e: &Expr,
  variable: Option<&Expr>,
) -> Option<Expr> {
  if !contains_inexact(e) {
    return None;
  }
  let (num, den) = super::together::extract_num_den(e);
  let var = super::find_single_variable(&den)?;
  if variable.is_some_and(|v| !matches!(v, Expr::Identifier(n) if *n == var)) {
    return None;
  }
  let coefficients = |p: &Expr| -> Option<Vec<f64>> {
    if !is_polynomial(p, &var) {
      return None;
    }
    let list = crate::evaluator::evaluate_function_call_ast(
      "CoefficientList",
      &[p.clone(), Expr::Identifier(var.clone())],
    )
    .ok()?;
    match &list {
      Expr::List(items) => items.iter().map(value).collect(),
      _ => None,
    }
  };
  let below = coefficients(&den)?;
  let [offset, slope] = below[..] else {
    return None;
  };
  let mut rest = coefficients(&num)?;
  // The denominator is monic, and synthetic division by it gives the
  // polynomial part.
  let shift = offset / slope;
  let mut quotient = vec![0.0; rest.len().saturating_sub(1)];
  for c in &mut rest {
    *c /= slope;
  }
  for i in (1..rest.len()).rev() {
    quotient[i - 1] = rest[i];
    rest[i - 1] -= shift * rest[i];
  }
  let x = Expr::Identifier(var);
  let mut terms: Vec<Expr> = quotient
    .into_iter()
    .enumerate()
    .filter(|(_, c)| *c != 0.0)
    .map(|(i, c)| match i {
      0 => Expr::Real(c),
      1 => unevaluated("Times", &[Expr::Real(c), x.clone()]),
      _ => unevaluated(
        "Times",
        &[Expr::Real(c), pow2(x.clone(), Expr::Integer(i as i128))],
      ),
    })
    .collect();
  let remainder = *rest.first()?;
  if remainder != 0.0 {
    let monic = unevaluated(
      "Plus",
      &[
        Expr::Real(shift),
        unevaluated("Times", &[Expr::Real(1.0), x]),
      ],
    );
    terms.push(unevaluated(
      "Times",
      &[
        Expr::Real(remainder),
        unevaluated("Power", &[monic, Expr::Integer(-1)]),
      ],
    ));
  }
  Some(match terms.len() {
    0 => Expr::Real(0.0),
    1 => terms.remove(0),
    _ => unevaluated("Plus", &terms),
  })
}
