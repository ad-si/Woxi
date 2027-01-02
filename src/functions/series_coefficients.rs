//! `SeriesCoefficient[f, {x, x0, n}]` for a symbolic index `n`: rational
//! functions by partial fractions, sums, multiples and shifts by a power of
//! `x`, waves, and binomial series with a symbolic exponent.

use super::*;
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
};
use crate::functions::symbolic_sums::as_power;
use crate::syntax::substitute_variable;

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn ev(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

/// The indices a coefficient is given for.
#[derive(Clone, Copy, PartialEq)]
enum Condition {
  /// All from the start on.
  All,
  /// `n > 0`.
  Positive,
  /// The odd ones.
  Odd,
}

/// The coefficient `value` for `n >= start`, with other values at a few
/// smaller indices.
struct Coefficient {
  value: Expr,
  condition: Condition,
  start: i128,
  exceptions: Vec<(i128, Expr)>,
}

/// The coefficients of a polynomial `e` in `x`, the constant first.
fn polynomial(e: &Expr, x: &str) -> Option<Vec<Expr>> {
  let is_polynomial = ev(&call("PolynomialQ", vec![e.clone(), id_expr(x)]))?;
  if !matches!(&is_polynomial, Expr::Identifier(t) if t == "True") {
    return None;
  }
  match ev(&call("CoefficientList", vec![e.clone(), id_expr(x)]))? {
    Expr::List(ref items) => Some(items.to_vec()),
    _ => None,
  }
}

/// `c (n + k - 1)!/((k - 1)! n!) r^n`, the coefficient of `c/(1 - r x)^k`.
fn geometric(c: &Expr, r: &Expr, k: i128, n: &str) -> Expr {
  let rising = (1..k).map(|j| plus2(id_expr(n), int(j)));
  let factorial: i128 = (1..k).product();
  let mut factors = vec![
    c.clone(),
    pow2(r.clone(), id_expr(n)),
    pow2(int(factorial), int(-1)),
  ];
  factors.extend(rising);
  times(factors)
}

/// The coefficient of a single pole: the polynomial multiplied out, but for
/// alternating signs.
fn single_pole(term: &Expr) -> Option<Expr> {
  let factors = collect_multiplicative_factors(&ev(term)?);
  let is_sum =
    |e: &&Expr| matches!(e, Expr::FunctionCall { name, .. } if name == "Plus");
  if factors.iter().filter(is_sum).count() < 2 {
    return ev(&call1("Simplify", term.clone()));
  }
  let alternates = factors.iter().any(|f| {
    matches!(as_power(f), Some((Expr::Integer(-1), ref e))
      if !matches!(e, Expr::Integer(_)))
  });
  if alternates {
    return ev(term);
  }
  let (sums, mut others): (Vec<Expr>, Vec<Expr>) =
    factors.into_iter().partition(|f| is_sum(&f));
  others.push(ev(&call1("Expand", times(sums)))?);
  ev(&times(others))
}

fn rational(f: &Expr, x: &str, n: &str) -> Option<Coefficient> {
  let f = ev(&call1("Together", f.clone()))?;
  let numerator = polynomial(&ev(&call1("Numerator", f.clone()))?, x)?;
  let below = ev(&call1("Denominator", f.clone()))?;
  let denominator = polynomial(&below, x)?;
  if denominator.len() < 2 || matches!(denominator[0], Expr::Integer(0)) {
    return None;
  }
  if let [a, Expr::Integer(p), Expr::Integer(q)] = &denominator[..]
    && let Expr::Integer(a) = a
  {
    let disc = p * p - 4 * a * q;
    let square = disc >= 0 && {
      let r = (disc as f64).sqrt().round() as i128;
      r * r == disc
    };
    if !square {
      // Known sequences only.
      let value = match (&numerator[..], (a, p, q)) {
        ([Expr::Integer(0), c], (1, -1, -1)) => {
          times2(c.clone(), call1("Fibonacci", id_expr(n)))
        }
        ([Expr::Integer(0), c], (-1, 1, 1)) => {
          times2(neg1(c.clone()), call1("Fibonacci", id_expr(n)))
        }
        ([c], (1, p, 1)) => times2(
          c.clone(),
          call(
            "ChebyshevU",
            vec![id_expr(n), crate::functions::math_ast::make_rational(-p, 2)],
          ),
        ),
        _ => return None,
      };
      return Some(Coefficient {
        value: ev(&value)?,
        condition: Condition::All,
        start: 0,
        exceptions: vec![],
      });
    }
  }
  let parts = ev(&call("Apart", vec![f, id_expr(x)]))?;
  let mut whole: Vec<Expr> = Vec::new();
  let mut terms = Vec::new();
  for term in collect_additive_terms(&parts) {
    if let Some(p) = polynomial(&term, x) {
      for (i, c) in p.iter().enumerate() {
        if whole.len() <= i {
          whole.push(int(0));
        }
        whole[i] = plus2(whole[i].clone(), c.clone());
      }
      continue;
    }
    let mut constant = Vec::new();
    let mut pole = None;
    for factor in collect_multiplicative_factors(&term) {
      if !contains_var(&factor, x) {
        constant.push(factor);
        continue;
      }
      let (base, Expr::Integer(m)) = as_power(&factor)? else {
        return None;
      };
      let [a, b] = <[Expr; 2]>::try_from(polynomial(&base, x)?).ok()?;
      if m >= 0 || matches!(a, Expr::Integer(0)) || pole.is_some() {
        return None;
      }
      pole = Some((a, b, -m));
    }
    let (a, b, k) = pole?;
    let opposite = ev(&neg1(b.clone()))?;
    let is_number =
      |e: &Expr| crate::functions::math_ast::expr_to_rational(e).is_some();
    if is_number(&b) && !is_number(&a) {
      // a^(-k - n) (-b)^n, the sign with the parameter: `1/((-a)^n*a)`.
      let one = matches!(b, Expr::Integer(1));
      let (inside, scale) = if one {
        (neg1(a.clone()), int(1))
      } else {
        (a.clone(), opposite)
      };
      constant.push(pow2(a, int(-k)));
      constant.push(pow2(inside, neg1(id_expr(n))));
      terms.push(geometric(&times(constant), &scale, k, n));
      continue;
    }
    constant.push(pow2(a.clone(), int(-k)));
    let ratio = ev(&div2(opposite, a))?;
    terms.push(geometric(&times(constant), &ratio, k, n));
  }
  let value = match &terms[..] {
    [one] => single_pole(one)?,
    _ => ev(&call1("Simplify", plus(terms)))?,
  };
  let mut exceptions = Vec::new();
  for (i, c) in whole.iter().enumerate() {
    let at = substitute_variable(&value, n, &int(i as i128));
    exceptions.push((i as i128, ev(&call1("Simplify", plus2(at, c.clone())))?));
  }
  Some(Coefficient {
    value,
    condition: Condition::All,
    start: whole.len() as i128,
    exceptions,
  })
}

/// The series of the functions with one closed form, `c^n`-scaled.
fn elementary(f: &Expr, x: &str, n: &str) -> Option<Coefficient> {
  let whole = |value: Expr| {
    Some(Coefficient {
      value,
      condition: Condition::All,
      start: 0,
      exceptions: vec![],
    })
  };
  let index = || id_expr(n);
  if let Expr::FunctionCall { name, args } = f
    && matches!(name.as_str(), "Sin" | "Cos")
    && args.len() == 1
  {
    let p = polynomial(&args[0], x)?;
    let [Expr::Integer(0), rate] = &p[..] else {
      return None;
    };
    let turn = |k: Expr| pow2(id_expr("I"), k);
    let sign = pow2(int(-1), index());
    let factorial = pow2(call1("Factorial", index()), int(-1));
    let half = crate::functions::math_ast::make_rational(1, 2);
    let scale = pow2(rate.clone(), index());
    return whole(ev(&if name == "Sin" {
      times(vec![
        half,
        id_expr("I"),
        scale,
        turn(index()),
        plus2(int(-1), sign),
        factorial,
      ])
    } else {
      times(vec![
        half,
        scale,
        turn(index()),
        plus2(int(1), sign),
        factorial,
      ])
    })?);
  }
  // The odd powers over n, alternating for `ArcTan`.
  if let Expr::FunctionCall { name, args } = f
    && matches!(name.as_str(), "ArcTan" | "ArcTanh")
    && args.len() == 1
  {
    let p = polynomial(&args[0], x)?;
    let [Expr::Integer(0), rate] = &p[..] else {
      return None;
    };
    let over = |e: Expr| ev(&div2(e, index()));
    if name == "ArcTan" && matches!(rate, Expr::Integer(1)) {
      let turn = |sign: i128| pow2(times2(int(sign), id_expr("I")), index());
      return Some(Coefficient {
        value: over(times(vec![
          crate::functions::math_ast::make_rational(1, 2),
          id_expr("I"),
          minus2(turn(-1), turn(1)),
        ]))?,
        condition: Condition::Positive,
        start: 1,
        exceptions: vec![],
      });
    }
    return Some(Coefficient {
      value: over(if name == "ArcTan" {
        times2(
          neg1(id_expr("I")),
          pow2(times2(rate.clone(), id_expr("I")), index()),
        )
      } else {
        pow2(rate.clone(), index())
      })?,
      condition: Condition::Odd,
      start: 0,
      exceptions: vec![],
    });
  }
  let (base, exponent) = as_power(f)?;
  if matches!(&base, Expr::Constant(e) if e == "E") {
    let p = polynomial(&exponent, x)?;
    let [a, b] = &p[..] else {
      return None;
    };
    return whole(ev(&times(vec![
      pow2(base.clone(), a.clone()),
      pow2(b.clone(), index()),
      pow2(call1("Factorial", index()), int(-1)),
    ]))?);
  }
  if contains_var(&exponent, x) || matches!(exponent, Expr::Integer(_)) {
    return None;
  }
  let p = polynomial(&base, x)?;
  let [Expr::Integer(1), b] = &p[..] else {
    return None;
  };
  whole(ev(&times2(
    pow2(b.clone(), index()),
    call("Binomial", vec![exponent, index()]),
  ))?)
}

fn coefficient(f: &Expr, x: &str, n: &str) -> Option<Coefficient> {
  if let Some(c) = elementary(f, x, n) {
    return Some(c);
  }
  // x^m g and c g.
  let mut shift = 0;
  let mut constant = Vec::new();
  let mut rest = Vec::new();
  for factor in collect_multiplicative_factors(f) {
    if !contains_var(&factor, x) {
      constant.push(factor);
    } else if matches!(&factor, Expr::Identifier(v) if v == x) {
      shift += 1;
    } else if let Some((ref base, Expr::Integer(m))) = as_power(&factor)
      && matches!(base, Expr::Identifier(v) if v == x)
      && m > 0
    {
      shift += m;
    } else {
      rest.push(factor);
    }
  }
  if let [g] = &rest[..]
    && (shift > 0 || !constant.is_empty())
    && let Some(c) = elementary(g, x, n)
    && c.condition == Condition::All
  {
    let value = if shift > 0 {
      substitute_variable(&c.value, n, &plus2(int(-shift), id_expr(n)))
    } else {
      c.value
    };
    constant.push(value);
    return Some(Coefficient {
      value: ev(&times(constant))?,
      condition: Condition::All,
      start: shift,
      exceptions: vec![],
    });
  }
  if let Some(c) = rational(f, x, n) {
    return Some(c);
  }
  // A sum of series that all start at zero.
  let terms = collect_additive_terms(f);
  if terms.len() < 2 {
    return None;
  }
  let mut values = Vec::new();
  for term in &terms {
    let c = coefficient(term, x, n)?;
    if c.start != 0 || c.condition != Condition::All {
      return None;
    }
    values.push(c.value);
  }
  Some(Coefficient {
    value: ev(&call1("Simplify", plus(values)))?,
    condition: Condition::All,
    start: 0,
    exceptions: vec![],
  })
}

/// `SeriesCoefficient[f, {x, x0, n}]` as a `Piecewise` in `n`.
/// The coefficients of a sum of powers of `x` (of one factor each), by
/// value. Away from 0 only those of linear ones are written out.
fn finitely_many(f: &Expr, x: &str, center: &Expr, n: &str) -> Option<Expr> {
  let constant = !contains_var(f, x);
  let at_zero = matches!(center, Expr::Integer(0));
  if !constant && (contains_var(f, n) || contains_var(center, x)) {
    return None;
  }
  let f = match f {
    exact if !crate::syntax::contains_inexact(exact) => f.clone(),
    machine => ev(&call("Rationalize", vec![machine.clone(), int(0)]))?,
  };
  let f = if constant || at_zero {
    f
  } else {
    // (A power alone is given by a binomial.)
    let coefficients = polynomial(&f, x)?;
    if coefficients.len() > 2 && collect_additive_terms(&f).len() < 2 {
      let degree = int(coefficients.len() as i128 - 1);
      let value = ev(&times(vec![
        coefficients.last()?.clone(),
        pow2(center.clone(), minus2(degree.clone(), id_expr(n))),
        call("Binomial", vec![degree.clone(), id_expr(n)]),
      ]))?;
      let range = call(
        "Inequality",
        vec![
          int(0),
          id_expr("LessEqual"),
          id_expr(n),
          id_expr("LessEqual"),
          degree,
        ],
      );
      let case = Expr::List(vec![value, range].into());
      return Some(call(
        "Piecewise",
        vec![Expr::List(vec![case].into()), int(0)],
      ));
    }
    ev(&call1(
      "Expand",
      substitute_variable(&f, x, &plus2(id_expr(x), center.clone())),
    ))?
  };
  if matches!(f, Expr::Integer(0)) {
    return Some(int(0));
  }
  // (Values with the indices that have them.)
  let mut rows: Vec<(Expr, Vec<i128>)> = Vec::new();
  let mut seen = Vec::new();
  for term in collect_additive_terms(&f) {
    let mut factors = Vec::new();
    let mut index = 0;
    for factor in collect_multiplicative_factors(&term) {
      match as_power(&factor) {
        Some((Expr::Identifier(ref b), Expr::Integer(p))) if b == x => {
          index += p;
        }
        _ if matches!(&factor, Expr::Identifier(b) if b == x) => index += 1,
        _ if contains_var(&factor, x) => return None,
        _ => factors.push(factor),
      }
    }
    seen.push(index);
    let value = ev(&times(factors))?;
    match rows
      .iter_mut()
      .find(|(other, _)| crate::evaluator::expr_equal(other, &value))
    {
      Some((_, indices)) => indices.push(index),
      None => rows.push((value, vec![index])),
    }
  }
  // (Coefficients of several terms are sums.)
  seen.sort_unstable();
  if !constant && seen.windows(2).any(|w| w[0] == w[1]) {
    return None;
  }
  if constant {
    rows = vec![(f, vec![0])];
  }
  crate::functions::list_helpers_ast::stable_sort_by(&mut rows, |a, b| {
    crate::functions::list_helpers_ast::sorting::canonical_cmp(&a.0, &b.0)
  });
  let compare = |op: ComparisonOp, bound: i128| Expr::Comparison {
    operands: vec![id_expr(n), int(bound)],
    operators: vec![op],
  };
  let rows: Vec<Expr> = rows
    .into_iter()
    .map(|(value, mut at)| {
      at.sort_unstable();
      let (first, last) = (at[0], at[at.len() - 1]);
      let condition = if at.len() > 2 && last - first + 1 == at.len() as i128 {
        let (low, op, high) = if first == 0 {
          (0, "LessEqual", last)
        } else {
          (first - 1, "Less", last + 1)
        };
        call(
          "Inequality",
          vec![int(low), id_expr(op), id_expr(n), id_expr(op), int(high)],
        )
      } else if let [only] = at[..] {
        compare(ComparisonOp::Equal, only)
      } else {
        call(
          "Or",
          at.iter()
            .map(|i| compare(ComparisonOp::Equal, *i))
            .collect(),
        )
      };
      Expr::List(vec![value, condition].into())
    })
    .collect();
  Some(call("Piecewise", vec![Expr::List(rows.into()), int(0)]))
}

pub(crate) fn symbolic_index(f: &Expr, spec: &Expr) -> Option<Expr> {
  let Expr::List(parts) = spec else {
    return None;
  };
  let [Expr::Identifier(x), center, Expr::Identifier(n)] = parts.as_slice()
  else {
    return None;
  };
  if let Some(finite) = finitely_many(f, x, center, n) {
    return Some(finite);
  }
  if !contains_var(f, x) || contains_var(f, n) || contains_var(center, x) {
    return None;
  }
  let f = if matches!(center, Expr::Integer(0)) {
    f.clone()
  } else {
    ev(&substitute_variable(
      f,
      x,
      &plus2(id_expr(x), center.clone()),
    ))?
  };
  let c = coefficient(&f, x, n)?;
  let row = |value: Expr, head: &str, at: i128| {
    Expr::List(vec![value, call(head, vec![id_expr(n), int(at)])].into())
  };
  let mut rows = Vec::new();
  for (i, value) in &c.exceptions {
    if !matches!(value, Expr::Integer(0)) {
      rows.push(row(value.clone(), "Equal", *i));
    }
  }
  rows.push(if c.condition == Condition::Odd {
    let odd =
      call("Equal", vec![call("Mod", vec![id_expr(n), int(2)]), int(1)]);
    let start = call("GreaterEqual", vec![id_expr(n), int(0)]);
    Expr::List(vec![c.value, call("And", vec![odd, start])].into())
  } else if c.condition == Condition::Positive {
    row(c.value, "Greater", 0)
  } else if c.exceptions.is_empty() {
    row(c.value, "GreaterEqual", c.start)
  } else {
    row(c.value, "Greater", c.start - 1)
  });
  ev(&call("Piecewise", vec![Expr::List(rows.into()), int(0)]))
}
