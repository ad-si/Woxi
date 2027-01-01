//! Primitives of powers times an arc tangent, of Airy functions, and of
//! rational functions of a power of the variable.

use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::integrate_kernels::{
  as_power, evaluate, is_zero, linear, multiply,
};
use crate::functions::math_ast::{expr_to_rational, make_rational};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
};
use crate::helpers::*;
use crate::syntax::{Expr, expr_to_string};

/// A product as `constant x^power other^exponent`, with one other factor.
struct Moment {
  constant: Expr,
  power: i128,
  other: Expr,
  exponent: i128,
}

fn moment(expr: &Expr, var: &str) -> Option<Moment> {
  let mut constants = Vec::new();
  let mut power = 0;
  let mut other = None;
  for factor in collect_multiplicative_factors(expr) {
    if is_constant_wrt(&factor, var) {
      constants.push(factor);
      continue;
    }
    let (base, exponent) = match as_power(&factor) {
      Some((base, Expr::Integer(n))) if n > 0 => (base.clone(), n),
      Some(_) => return None,
      None => (factor.clone(), 1),
    };
    if matches!(&base, Expr::Identifier(name) if name == var) {
      power += exponent;
    } else if other.is_none() && matches!(base, Expr::FunctionCall { .. }) {
      other = Some((base, exponent));
    } else {
      return None;
    }
  }
  let (other, exponent) = other?;
  Some(Moment {
    constant: evaluate(&times(constants)),
    power,
    other,
    exponent,
  })
}

/// The coefficients of a polynomial in `var`, lowest first.
fn coefficients(e: &Expr, var: &str) -> Option<Vec<Expr>> {
  if !crate::functions::polynomial_ast::is_polynomial(e, var) {
    return None;
  }
  match &evaluate(&call("CoefficientList", vec![e.clone(), id_expr(var)])) {
    Expr::List(items) if items.iter().all(|c| is_constant_wrt(c, var)) => {
      Some(items.to_vec())
    }
    _ => None,
  }
}

/// `∫ c x^n ArcTan[z] dx` and `∫ c x^n ArcTan[u, v] dx` for linear `u`, `v`
/// and `z = v/u`. With `q = u^2 + v^2` the arc tangent has the derivative
/// `k/q` for a constant `k`, and `x^(n + 1)/q` divides into a polynomial and
/// a remainder that integrates to a logarithm and the arc tangent again.
pub(crate) fn arc_tangent_moment(expr: &Expr, var: &str) -> Option<Expr> {
  let m = moment(expr, var)?;
  let Expr::FunctionCall { name, args } = &m.other else {
    return None;
  };
  if name != "ArcTan" || m.exponent != 1 || m.power > 30 {
    return None;
  }
  let (u, v) = match args.as_slice() {
    [u, v] => (u.clone(), v.clone()),
    [z] => {
      // The rules for plain arc tangents write these their own way.
      let (slope, offset) =
        linear(z, var).unwrap_or((Expr::Integer(0), Expr::Integer(0)));
      let numeric = crate::functions::predicate_ast::is_numeric_q;
      if matches!(z, Expr::Identifier(_))
        || m.power < 2
          && numeric(&slope)
          && numeric(&offset)
          && !is_zero(&slope)
      {
        return None;
      }
      let joined = evaluate(&call1("Together", z.clone()));
      (
        evaluate(&call1("Denominator", joined.clone())),
        evaluate(&call1("Numerator", joined)),
      )
    }
    _ => return None,
  };
  let (u1, u0) = linear(&u, var)?;
  let (v1, v0) = linear(&v, var)?;
  let expand = |e: Expr| evaluate(&call1("Expand", e));
  let k = expand(minus2(
    times2(u0.clone(), v1.clone()),
    times2(v0.clone(), u1.clone()),
  ));
  let q = expand(plus2(
    pow2(u.clone(), Expr::Integer(2)),
    pow2(v.clone(), Expr::Integer(2)),
  ));
  let [q0, q1, q2] = &coefficients(&q, var)?[..] else {
    return None;
  };
  if is_zero(&k) || is_zero(q2) {
    return None;
  }
  // x^(n + 1) = s q + r1 x + r0, from the top down.
  let mut rest = vec![Expr::Integer(0); m.power as usize + 1];
  rest.push(Expr::Integer(1));
  let mut quotient = Vec::new();
  for i in (2..rest.len()).rev() {
    let c = expand(div2(rest[i].clone(), q2.clone()));
    for (j, q) in [(1, q1), (2, q0)] {
      rest[i - j] =
        expand(minus2(rest[i - j].clone(), times2(c.clone(), q.clone())));
    }
    quotient.push((i as i128 - 2, c));
  }
  let (r0, r1) = (rest[0].clone(), rest[1].clone());
  let n1 = Expr::Integer(m.power + 1);
  let x = |p: i128| pow2(id_expr(var), Expr::Integer(p));
  let mut terms =
    vec![div2(times2(x(m.power + 1), m.other.clone()), n1.clone())];
  let minus_k = evaluate(&div2(neg(k), n1.clone()));
  for (p, c) in quotient {
    terms.push(times(vec![
      minus_k.clone(),
      div2(c, Expr::Integer(p + 1)),
      x(p + 1),
    ]));
  }
  let half = evaluate(&div2(r1, times2(Expr::Integer(2), q2.clone())));
  terms.push(times(vec![minus_k, half.clone(), call1("Log", q.clone())]));
  let angle = match args.as_slice() {
    [_] => m.other.clone(),
    // Written with the variable below, unless it is shifted.
    _ if contains_var(&u, var) && is_zero(&u0) => call1("ArcTan", div2(v, u)),
    _ => neg(call1("ArcTan", div2(u, v))),
  };
  let share = expand(div2(minus2(times2(half, q1.clone()), r0), n1));
  terms.push(times2(share, angle));
  let terms = terms
    .into_iter()
    .map(|t| multiply(&m.constant, &evaluate(&t)))
    .collect();
  Some(evaluate(&plus(terms)))
}

/// `∫ c x^n F[a x + b] dx` for an Airy function or its derivative, from
/// `F''[t] = t F[t]`, and `∫ F[a x]^2 dx`.
pub(crate) fn airy_primitive(expr: &Expr, var: &str) -> Option<Expr> {
  let m = moment(expr, var)?;
  let Expr::FunctionCall { name, args } = &m.other else {
    return None;
  };
  let [argument] = args.as_slice() else {
    return None;
  };
  let first_kind = name.starts_with("AiryAi");
  let (function, prime) = match name.as_str() {
    "AiryAi" | "AiryAiPrime" => ("AiryAi", "AiryAiPrime"),
    "AiryBi" | "AiryBiPrime" => ("AiryBi", "AiryBiPrime"),
    _ => return None,
  };
  let (a, b) = linear(argument, var)?;
  if is_zero(&a) {
    return None;
  }
  let x = || id_expr(var);
  let of = |head: &str| call1(head, argument.clone());
  let over = |e: Expr, p: i128| div2(e, pow2(a.clone(), Expr::Integer(p)));
  let primitive = match (m.power, m.exponent) {
    (0, 1) if name == prime => over(of(function), 1),
    _ if name == prime => return None,
    (0, 1) => airy_hypergeometric(argument, &a, &b, var, first_kind),
    (1, 1) if is_zero(&b) => over(of(prime), 2),
    (2, 1) if is_zero(&b) => {
      minus2(over(times2(x(), of(prime)), 2), over(of(function), 3))
    }
    (0, 2) if is_zero(&b) => {
      let square = |head: &str| pow2(of(head), Expr::Integer(2));
      minus2(times2(x(), square(function)), over(square(prime), 1))
    }
    _ => return None,
  };
  Some(evaluate(&times2(m.constant, primitive)))
}

/// `∫ AiryAi[a x + b] dx` (`AiryBi` when not of the `first_kind`), from the
/// two halves of the Maclaurin series.
fn airy_hypergeometric(
  argument: &Expr,
  a: &Expr,
  b: &Expr,
  var: &str,
  first_kind: bool,
) -> Expr {
  let int = Expr::Integer;
  let third = |n: i128| make_rational(n, 3);
  let gamma = |n: i128| call1("Gamma", third(n));
  let three_to = |n: i128, d: i128| pow2(int(3), make_rational(n, d));
  let cube = div2(evaluate(&pow2(argument.clone(), int(3))), int(9));
  let half = |n: i128, d: [i128; 2]| {
    call(
      "HypergeometricPFQ",
      vec![
        Expr::List(vec![third(n)].into()),
        Expr::List(vec![third(d[0]), third(d[1])].into()),
        cube.clone(),
      ],
    )
  };
  let (even, odd) = (half(1, [2, 4]), half(2, [4, 5]));
  let below = || vec![gamma(2), gamma(4), gamma(5)];
  let x = || id_expr(var);
  if !is_zero(b) {
    let t = || argument.clone();
    let sum = |c: Expr, d: Expr| {
      plus2(
        times(vec![c, gamma(1), gamma(5), even.clone()]),
        times(vec![d, t(), pow2(gamma(2), int(2)), odd.clone()]),
      )
    };
    let (sum, scale) = if first_kind {
      (
        neg(times2(
          t(),
          sum(times2(int(-3), three_to(1, 3)), three_to(2, 3)),
        )),
        int(27),
      )
    } else {
      (
        times2(t(), sum(three_to(2, 3), int(1))),
        times2(int(3), three_to(5, 6)),
      )
    };
    let mut denominator = vec![scale, a.clone()];
    denominator.extend(below());
    return div2(sum, times(denominator));
  }
  let numeric = expr_to_rational(a).is_some_and(|r| r != (1, 1));
  if first_kind && numeric {
    return minus2(
      div2(
        times(vec![x(), gamma(1), even]),
        times(vec![int(3), three_to(2, 3), gamma(2), gamma(4)]),
      ),
      div2(
        times(vec![a.clone(), pow2(x(), int(2)), gamma(2), odd]),
        times(vec![int(9), three_to(1, 3), gamma(4), gamma(5)]),
      ),
    );
  }
  let sum = |c: Expr, d: Expr| {
    times2(
      x(),
      plus2(
        times(vec![c, gamma(1), gamma(5), even.clone()]),
        times(vec![d, a.clone(), x(), pow2(gamma(2), int(2)), odd.clone()]),
      ),
    )
  };
  let (top, mut denominator) = if first_kind {
    (
      neg(sum(int(-3), three_to(1, 3))),
      vec![int(9), three_to(2, 3)],
    )
  } else {
    (sum(three_to(2, 3), int(1)), vec![int(3), three_to(5, 6)])
  };
  denominator.extend(below());
  div2(top, times(denominator))
}

/// `∫ c x^n AiryAi[x] dx` over a half line or the whole line.
pub(crate) fn airy_moment(
  expr: &Expr,
  var: &str,
  low: &Expr,
  high: &Expr,
) -> Option<Expr> {
  use crate::functions::calculus_ast::{is_infinity, is_negative_infinity};
  let m = moment(expr, var)?;
  let Expr::FunctionCall { name, args } = &m.other else {
    return None;
  };
  if name != "AiryAi"
    || m.exponent != 1
    || !matches!(args.as_slice(), [Expr::Identifier(v)] if v == var)
  {
    return None;
  }
  let value = match m.power {
    0 if is_zero(low) && is_infinity(high) => make_rational(1, 3),
    0 if is_negative_infinity(low) && is_zero(high) => make_rational(2, 3),
    0 if is_negative_infinity(low) && is_infinity(high) => Expr::Integer(1),
    1 if is_zero(low) && is_infinity(high) => pow2(
      times2(
        pow2(Expr::Integer(3), make_rational(1, 3)),
        call1("Gamma", make_rational(1, 3)),
      ),
      Expr::Integer(-1),
    ),
    _ => return None,
  };
  Some(evaluate(&times2(m.constant, value)))
}

/// The exponents of the terms of a polynomial with coefficients free of
/// `var`.
fn exponents(e: &Expr, var: &str) -> Option<Vec<i128>> {
  Some(
    coefficients(e, var)?
      .iter()
      .enumerate()
      .filter(|(_, c)| !is_zero(c))
      .map(|(i, _)| i as i128)
      .collect(),
  )
}

/// `x^-j p` in terms of `u = x^g`.
fn in_power(p: &Expr, var: &str, j: i128, g: i128, u: &str) -> Option<Expr> {
  let terms = coefficients(p, var)?
    .into_iter()
    .enumerate()
    .filter(|(_, c)| !is_zero(c))
    .map(|(i, c)| {
      let e = (i as i128 - j) / g;
      times2(c, pow2(id_expr(u), Expr::Integer(e)))
    })
    .collect();
  Some(plus(terms))
}

/// Whether a primitive with the roots of a polynomial can be avoided for
/// this one by integrating in `x^2`: `x/(x^4 + x^2 + 1)`.
pub(crate) fn is_in_quadratic_of_square(expr: &Expr, var: &str) -> bool {
  let joined = evaluate(&call1("Together", expr.clone()));
  let below = evaluate(&call1("Denominator", joined));
  exponents(&below, var).is_some_and(|e| e == [0, 2, 4])
    && in_power(&below, var, 0, 2, var)
      .and_then(|q| coefficients(&q, var))
      .is_some_and(|c| {
        let [c, b, a] = &c[..] else {
          return false;
        };
        let discriminant = evaluate(&minus2(
          pow2(b.clone(), Expr::Integer(2)),
          times(vec![Expr::Integer(4), a.clone(), c.clone()]),
        ));
        matches!(discriminant, Expr::Integer(..0))
      })
}

/// `∫ x^(g - 1) h(x^g) dx = ∫ h(u) du/g` for a rational function `h` with
/// a primitive that needs no sum over roots.
pub(crate) fn rational_in_power(expr: &Expr, var: &str) -> Option<Expr> {
  if crate::syntax::contains_inexact(expr) {
    return None;
  }
  let joined = evaluate(&call1("Together", expr.clone()));
  let above = evaluate(&call1("Numerator", joined.clone()));
  let below = evaluate(&call1("Denominator", joined));
  let (top, bottom) = (exponents(&above, var)?, exponents(&below, var)?);
  let (a, b) = (*top.first()?, *bottom.first()?);
  // `x R` is a function of `x^g`.
  let g = top
    .iter()
    .map(|e| e - a)
    .chain(bottom.iter().map(|e| e - b))
    .chain([a - b + 1])
    .fold(0, crate::functions::math_ast::gcd_i128);
  if g < 2 {
    return None;
  }
  let u = "$PowerVariable";
  let integrand = evaluate(&call1(
    "Together",
    times(vec![
      in_power(&above, var, a, g, u)?,
      pow2(in_power(&below, var, b, g, u)?, Expr::Integer(-1)),
      pow2(id_expr(u), Expr::Integer((a - b + 1) / g - 1)),
    ]),
  ));
  let primitive = crate::functions::calculus_ast::integrate(&integrand, u)?;
  let text = expr_to_string(&primitive);
  if text.contains("RootSum") || text.contains("Integrate") {
    return None;
  }
  // `Log[x^g]` is `g Log[x]`.
  let logarithm = rule_expr(
    call1("Log", id_expr(u)),
    times2(Expr::Integer(g), call1("Log", id_expr(var))),
  );
  let primitive = evaluate(&call("ReplaceAll", vec![primitive, logarithm]));
  let in_x = crate::syntax::substitute_variable(
    &primitive,
    u,
    &pow2(id_expr(var), Expr::Integer(g)),
  );
  let terms = collect_additive_terms(&evaluate(&call1("Expand", in_x)))
    .into_iter()
    .map(|t| evaluate(&div2(t, Expr::Integer(g))))
    .collect();
  Some(evaluate(&plus(terms)))
}
