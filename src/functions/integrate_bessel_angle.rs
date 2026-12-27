//! Bessel's integrals over an angle: `Cos`, `Sin` and `E^` of `k Cos[x]` or
//! `k Sin[x]` over a range of whole quarter periods.
//!
//! The part of the integrand that is even in `k` contributes
//! `Pi/2 BesselJ[0, k]` (`BesselI` for `E^(k Cos[x])`) in every quarter, the
//! odd part `Pi/2 StruveH[0, k]` (`StruveL`) with the sign that the inner
//! function has there. So every range is a count of quarters. `BesselJ` is
//! stated for a real `k`, which the assumptions settle or the result demands.

use std::collections::BTreeSet;

use crate::functions::assumed_sign::{
  AssumedSigns, mentions_imaginary_unit, parameters,
};
use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::integrate_kernels::{
  as_power, conditional, convergence_condition, evaluate, is_e, is_zero,
  linear, negated,
};
use crate::functions::math_ast::{
  expr_to_i128, make_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::{ComparisonOp, Expr};

/// `coefficient Cos[slope x + offset]`, or `Sin` instead of `Cos`.
struct Wave {
  coefficient: Expr,
  is_sine: bool,
  slope: Expr,
  offset: Expr,
}

fn wave(e: &Expr, var: &str) -> Option<Wave> {
  let (constant, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(&evaluate(e))
      .into_iter()
      .partition(|f| is_constant_wrt(f, var));
  let [Expr::FunctionCall { name, args }] = &dependent[..] else {
    return None;
  };
  if args.len() != 1 || !matches!(name.as_str(), "Sin" | "Cos") {
    return None;
  }
  let (slope, offset) = linear(&args[0], var)?;
  Some(Wave {
    coefficient: evaluate(&times(constant)),
    is_sine: name == "Sin",
    slope,
    offset,
  })
}

/// `angle/(Pi/2)` when that is an integer.
fn quarters(angle: Expr) -> Option<i128> {
  expr_to_i128(&evaluate(&call1(
    "Together",
    div2(times2(Expr::Integer(2), angle), const_expr("Pi")),
  )))
}

/// How many quarter periods a range covers, and in how many more of them the
/// inner function is positive than negative; `None` where the range does not
/// consist of quarters from one zero or extremum to the next.
struct Quarters {
  all: Option<i128>,
  signed: Option<i128>,
}

impl Quarters {
  fn of(w: &Wave, lo: &Expr, hi: &Expr) -> Option<Quarters> {
    let count =
      quarters(times2(w.slope.clone(), minus2(hi.clone(), lo.clone())))?;
    let start = plus2(times2(w.slope.clone(), lo.clone()), w.offset.clone());
    let Some(start) = quarters(start) else {
      // The even part has the period Pi, and the odd one cancels over 2 Pi.
      return Some(Quarters {
        all: (count % 2 == 0).then_some(count),
        signed: (count % 4 == 0).then_some(0),
      });
    };
    let first = if count < 0 { start + count } else { start };
    // Whole periods cancel.
    let signed: i128 = (0..count.abs() % 4)
      .map(|i| {
        let quarter = (first + i).rem_euclid(4);
        let positive = if w.is_sine {
          quarter < 2
        } else {
          quarter % 3 == 0
        };
        if positive { 1 } else { -1 }
      })
      .sum();
    Some(Quarters {
      all: Some(count),
      signed: Some(signed * count.signum()),
    })
  }
}

fn is_number(e: &Expr) -> bool {
  let mut names = BTreeSet::new();
  parameters(e, &mut names);
  names.is_empty()
}

/// `k` without the sign of a negative numeric factor, and whether it had one.
fn without_sign(k: Expr) -> (Expr, bool) {
  let numbers: Vec<Expr> = collect_multiplicative_factors(&k)
    .into_iter()
    .filter(is_number)
    .collect();
  let negative = !numbers.is_empty()
    && try_eval_to_f64(&evaluate(&times(numbers))).is_some_and(|v| v < 0.0);
  if negative {
    (negated(&k), true)
  } else {
    (k, false)
  }
}

/// The condition that the sum `e` is real, by its imaginary part.
fn real_sum(e: &Expr) -> Expr {
  let split = |t: &Expr| {
    let (numbers, symbols): (Vec<Expr>, Vec<Expr>) =
      collect_multiplicative_factors(t)
        .into_iter()
        .partition(is_number);
    (evaluate(&times(numbers)), evaluate(&times(symbols)))
  };
  let terms: Vec<(Expr, Expr)> = collect_additive_terms(e)
    .iter()
    .filter(|t| !is_number(t))
    .map(split)
    .collect();
  let im =
    |c: &Expr, m: &Expr| evaluate(&times2(c.clone(), call1("Im", m.clone())));
  let is_one = |c: &Expr| matches!(c, Expr::Integer(1));
  let (left, right) = match &terms[..] {
    [(_, m)] => return convergence_condition(m, 0),
    [(a, m), (b, n)] if is_one(a) && !is_one(b) => {
      (im(a, m), im(&negated(b), n))
    }
    _ => (
      evaluate(&plus(terms.iter().map(|(c, m)| im(c, m)).collect())),
      Expr::Integer(0),
    ),
  };
  Expr::Comparison {
    operands: vec![left, right],
    operators: vec![ComparisonOp::Equal],
  }
}

/// `k` as the argument of `BesselJ[0, k]`, which is even in it, and the
/// conditions for it to be real. With `even` it is written with `Abs` where
/// its sign is open.
fn real_argument(k: &Expr, even: bool) -> (Expr, Vec<Expr>) {
  if is_number(k) || crate::functions::integrate_poles::options().unconditional
  {
    return (k.clone(), vec![]);
  }
  let facts = AssumedSigns::active();
  let (known, open): (Vec<Expr>, Vec<Expr>) = collect_multiplicative_factors(k)
    .into_iter()
    .partition(|f| is_number(f) || facts.sign(f).is_some());
  if open.is_empty() {
    return (k.clone(), vec![]);
  }
  let product = evaluate(&times(open.clone()));
  let is_sum = open.len() == 1 && collect_additive_terms(&product).len() > 1;
  let conditions = if facts.is_real(&product) {
    vec![]
  } else if is_sum {
    vec![real_sum(&product)]
  } else {
    vec![convergence_condition(&product, 0)]
  };
  let written = if even && (is_sum || matches!(product, Expr::Identifier(_))) {
    let mut factors = known;
    factors.push(call1("Abs", product));
    evaluate(&times(factors))
  } else {
    k.clone()
  };
  (written, conditions)
}

/// The integral of `f` over `(lo, hi)` by Bessel's integrals, `None` for an
/// integrand or range of another kind.
pub fn bessel_angle_integral(
  f: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  let (outer, inner) = match f {
    Expr::FunctionCall { name, args }
      if args.len() == 1 && matches!(name.as_str(), "Cos" | "Sin") =>
    {
      (name.as_str(), args[0].clone())
    }
    _ => match as_power(f)? {
      (base, exponent) if is_e(base) => ("Exp", exponent),
      _ => return None,
    },
  };
  let w = wave(&inner, var)?;
  if is_zero(&w.slope) || is_zero(&w.coefficient) {
    return None;
  }
  let range = Quarters::of(&w, lo, hi)?;

  // E^(I k Cos[x]) is a combination of the circular functions.
  let turned = evaluate(&times2(neg(id_expr("I")), w.coefficient.clone()));
  let circular = outer != "Exp" || !mentions_imaginary_unit(&turned);
  let k = if outer == "Exp" && circular {
    turned
  } else {
    w.coefficient.clone()
  };
  if mentions_imaginary_unit(&k) && !is_number(&k) {
    return None;
  }
  let (k, flipped) = without_sign(k);
  let even = if outer == "Sin" { 0 } else { range.all? };
  let mut odd = if outer == "Cos" { 0 } else { range.signed? };
  if flipped {
    odd = -odd;
  }
  if even == 0 && odd == 0 {
    return Some(Expr::Integer(0));
  }

  let (argument, conditions) = if circular && even != 0 {
    real_argument(&k, odd == 0)
  } else {
    (k, vec![])
  };
  // Common factors of the two counts go in front of the sum.
  let common = crate::functions::math_ast::gcd_i128(even, odd);
  let part = |head: &str, count: i128, factor: Option<Expr>| {
    let value = call(head, vec![Expr::Integer(0), argument.clone()]);
    let mut factors = vec![Expr::Integer(count / common)];
    factors.extend(factor);
    factors.push(value);
    times(factors)
  };
  let mut parts = Vec::new();
  if even != 0 {
    let head = if circular { "BesselJ" } else { "BesselI" };
    parts.push(part(head, even, None));
  }
  if odd != 0 {
    let head = if circular { "StruveH" } else { "StruveL" };
    let factor = (outer == "Exp" && circular).then(|| id_expr("I"));
    parts.push(part(head, odd, factor));
  }
  let scale = div2(make_rational(common, 2), w.slope.clone());
  let value = evaluate(&times(vec![scale, const_expr("Pi"), plus(parts)]));
  Some(conditional(value, conditions))
}
