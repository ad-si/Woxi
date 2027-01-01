//! Closed forms of convergent sums up to infinity: rational summands by
//! their poles, alternating ones too, p-series, and cosines and sines over
//! a power of the index.

use super::symbolic_sums::{
  PartialFractions, as_int, as_power, by, eval, int, is_int, linear,
  polynomial, ratio,
};
use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::math_ast::{expr_to_rational, try_eval_to_f64};
use crate::functions::polynomial_ast::collect_multiplicative_factors;
use crate::helpers::*;
use crate::syntax::{Expr, substitute_index_variable};

/// How many terms at the start of a sum may be written out.
const MAX_HEAD: i128 = 50;

/// `Sum[f, {var, min, Infinity}]`.
pub(super) fn infinite_sum(f: &Expr, var: &str, min: i128) -> Option<Expr> {
  if min.abs() > MAX_HEAD {
    return None;
  }
  // The index counts from 0.
  let shifted = eval(&substitute_index_variable(
    f,
    var,
    &plus2(id_expr(var), int(min)),
  ))?;
  let split = Summand::of(&shifted, var)?;
  if split.rest.is_empty() {
    return None;
  }
  if let Some(sum) = power_series(&split, var) {
    return Some(sum);
  }
  let sum = wave_sum(&split, var).or_else(|| rational_sum(&split, var, min))?;
  eval(&times2(split.constant, sum))
}

/// `Sum[c n^k/(α n + β)^s, {n, min, Infinity}]`, also with alternating signs,
/// for a symbolic exponent: values of the zeta functions.
pub(super) fn zeta_series(f: &Expr, var: &str, min: i128) -> Option<Expr> {
  use crate::functions::polynomial_ast::{
    collect_additive_terms, collect_multiplicative_factors,
  };
  let terms = collect_additive_terms(&by("Expand", f.clone())?);
  if min < 0 || terms.len() > 8 {
    return None;
  }
  let f = &eval(f)?;
  if let [_, _, ..] = &terms[..] {
    let sums: Option<Vec<Expr>> =
      terms.iter().map(|t| zeta_series(t, var, min)).collect();
    return eval(&plus(sums?));
  }
  let mut constant = Vec::new();
  let mut sign: Option<Expr> = None;
  let mut power: Option<(Expr, Expr)> = None;
  for factor in collect_multiplicative_factors(f) {
    if is_constant_wrt(&factor, var) {
      constant.push(factor);
      continue;
    }
    let (mut base, mut exponent) = as_power(&factor)?;
    // `(n^s)^-1`.
    if as_int(&exponent).is_some()
      && let Some((inner, power)) = as_power(&base)
    {
      base = inner;
      exponent = eval(&times2(exponent, power))?;
    }
    if is_int(&base, -1) && sign.is_none() {
      let (slope, offset) = linear(&exponent, var)?;
      if as_int(&slope)?.rem_euclid(2) != 1 {
        return None;
      }
      sign = Some(pow(int(-1), int(as_int(&offset)?.rem_euclid(2))));
    } else if power.is_none()
      && is_constant_wrt(&exponent, var)
      && !crate::functions::predicate_ast::is_numeric_q(&exponent)
    {
      power = Some((base, eval(&times2(int(-1), exponent))?));
    } else {
      return None;
    }
  }
  let (base, s) = power?;
  let (slope, offset) = linear(&base, var)?;
  let zeta = || call1("Zeta", s.clone());
  let reciprocal = |k: i128| pow(int(k), times2(int(-1), s.clone()));
  let constant = eval(&times(constant))?;
  if let Some(sign) = sign {
    let constant = eval(&times2(constant, sign))?;
    let slope = as_int(&slope)?;
    let offset = as_int(&offset)?;
    let two_to_s = pow(int(2), s.clone());
    let sum = match (slope, offset, min) {
      (1, 1, 0) => times(vec![reciprocal(2), plus2(int(-2), two_to_s), zeta()]),
      (1, 0, 1) => times(vec![
        int(-1),
        reciprocal(2),
        plus2(int(-2), two_to_s),
        zeta(),
      ]),
      (1, 0, 2) => minus2(
        int(1),
        times2(
          minus2(int(1), pow(int(2), minus2(int(1), s.clone()))),
          zeta(),
        ),
      ),
      (2, 1, 0) => times2(
        pow(int(2), times2(int(-2), s.clone())),
        minus2(
          call("Zeta", vec![s.clone(), ratio(1, 4)]),
          call("Zeta", vec![s.clone(), ratio(3, 4)]),
        ),
      ),
      _ => return None,
    };
    return eval(&times2(constant, sum));
  }
  let sum = match (as_int(&slope), as_int(&offset)) {
    (Some(1), Some(b)) => {
      let first = b + min;
      match first {
        1 => zeta(),
        2.. if b == 0 && first <= MAX_HEAD || first == 2 => {
          let mut terms: Vec<Expr> =
            (1..first).map(|k| times2(int(-1), reciprocal(k))).collect();
          terms.push(zeta());
          plus(terms)
        }
        3.. => call("Zeta", vec![s.clone(), int(first)]),
        _ => return None,
      }
    }
    (Some(2), Some(1)) if min == 0 => {
      times2(minus2(int(1), reciprocal(2)), zeta())
    }
    (Some(2), Some(-1)) if min == 1 => times(vec![
      reciprocal(2),
      plus2(int(-1), pow(int(2), s.clone())),
      zeta(),
    ]),
    // A symbolic multiple comes out only when it is alone.
    (_, Some(0)) if min == 1 && expr_to_rational(&slope).is_some() => {
      times2(pow(slope, times2(int(-1), s.clone())), zeta())
    }
    (Some(1), None)
      if !crate::functions::predicate_ast::is_numeric_q(&offset) =>
    {
      call(
        "HurwitzZeta",
        vec![s.clone(), eval(&plus2(offset, int(min)))?],
      )
    }
    _ => return None,
  };
  eval(&times2(constant, sum))
}

/// `Sum[f, {var, -Infinity, Infinity}]` of a rational function.
pub(super) fn bilateral_sum(f: &Expr, var: &str) -> Option<Expr> {
  if let Some(fractions) = PartialFractions::of(f, var) {
    return two_sided_pole_sum(&fractions);
  }
  let mirrored = eval(&substitute_index_variable(f, var, &neg(id_expr(var))))?;
  let up = infinite_sum(f, var, 0)?;
  let down = infinite_sum(&mirrored, var, 1)?;
  by("Together", plus2(up, down))
}

/// `Σ 1/(n + s) = Pi Cot[Pi s]` and its derivative over all integers.
fn two_sided_pole_sum(fractions: &PartialFractions) -> Option<Expr> {
  if !is_int(&fractions.polynomial, 0) {
    return None;
  }
  let mut terms = Vec::new();
  let mut simple = Vec::new();
  for pole in &fractions.poles {
    if as_int(&pole.shift).is_some() {
      return None;
    }
    let turn = eval(&times2(const_expr("Pi"), pole.shift.clone()))?;
    let value = match pole.order {
      1 => {
        simple.push(pole.residue.clone());
        times2(const_expr("Pi"), call1("Cot", turn))
      }
      2 => pow(times2(const_expr("Pi"), call1("Csc", turn)), int(2)),
      _ => return None,
    };
    terms.push(times2(pole.residue.clone(), value));
  }
  if !is_int(&by("Together", plus(simple))?, 0) {
    return None;
  }
  by("Together", eval(&plus(terms))?)
}

/// A summand without its constant factors and its sign `(-1)^k`.
struct Summand {
  constant: Expr,
  alternating: bool,
  rest: Vec<Expr>,
}

impl Summand {
  fn of(f: &Expr, var: &str) -> Option<Self> {
    let mut constants = Vec::new();
    let mut alternating = false;
    let mut rest = Vec::new();
    for factor in collect_multiplicative_factors(f) {
      if is_constant_wrt(&factor, var) {
        constants.push(factor);
        continue;
      }
      if let Some((base, e)) = as_power(&factor)
        && is_int(&base, -1)
      {
        let (slope, offset) = linear(&e, var)?;
        alternating ^= as_int(&slope)? % 2 != 0;
        constants.push(pow(int(-1), offset));
        continue;
      }
      rest.push(factor);
    }
    Some(Self {
      constant: eval(&times(constants))?,
      alternating,
      rest,
    })
  }
}

/// `Σ 1/(a k + b)^s` for an `s` that is no integer, by `Zeta`.
fn power_series(split: &Summand, var: &str) -> Option<Expr> {
  let [factor] = &split.rest[..] else {
    return None;
  };
  let (base, e) = as_power(factor)?;
  if !is_constant_wrt(&e, var) || as_int(&e).is_some() {
    return None;
  }
  let s = eval(&neg(e))?;
  let limit = if split.alternating { 0.0 } else { 1.0 };
  if try_eval_to_f64(&s)? <= limit {
    return None;
  }
  let (a, b) = linear(&base, var)?;
  let (p, q) = expr_to_rational(&eval(&div2(b, a.clone()))?)?;
  if p <= 0 || q > 2 || p > MAX_HEAD || (q == 2 && split.alternating) {
    return None;
  }
  let zeta = || call1("Zeta", s.clone());
  let two = |e: Expr| pow(int(2), e);
  // From the first term on: over 1, 2, 3, … or over 1/2, 3/2, ….
  let whole = if split.alternating {
    // DirichletEta[s]
    times2(minus2(int(1), two(minus2(int(1), s.clone()))), zeta())
  } else if q == 2 {
    times2(minus2(two(s.clone()), int(1)), zeta())
  } else {
    zeta()
  };
  let start = if q == 2 { 1 } else { q };
  let mut terms = vec![whole];
  let mut sign = 1;
  let mut place = start;
  while place < p {
    terms.push(times2(int(-sign), pow(ratio(place, q), neg(s.clone()))));
    if split.alternating {
      sign = -sign;
    }
    place += q;
  }
  let scale = times(vec![
    int(sign),
    split.constant.clone(),
    pow(a, neg(s.clone())),
  ]);
  if p == start && (split.alternating || q == 2) {
    let zeta = zeta();
    let factor = div2(plus(terms), zeta.clone());
    return by(
      "Together",
      times2(by("Expand", times2(scale, eval(&factor)?))?, zeta),
    );
  }
  let sum = eval(&times2(scale, plus(terms)))?;
  by("Expand", sum)
}

/// `Σ Cos[k x + c]/(k + 1)^s` and the like by `PolyLog`: an integer power of
/// the index alone, from 1 on.
fn wave_sum(split: &Summand, var: &str) -> Option<Expr> {
  let [first, second] = &split.rest[..] else {
    return None;
  };
  let (wave, other) = if as_power(first).is_some() {
    (second, first)
  } else {
    (first, second)
  };
  let Expr::FunctionCall { name, args } = wave else {
    return None;
  };
  if !matches!(name.as_str(), "Cos" | "Sin") || args.len() != 1 {
    return None;
  }
  let (base, e) = as_power(other)?;
  let s = -as_int(&e)?;
  let (a, b) = linear(&base, var)?;
  let (step, offset) = linear(&args[0], var)?;
  // The place `k + 1` in both.
  if s < 1
    || !is_int(&eval(&div2(b, a.clone()))?, 1)
    || !is_int(&by("Expand", minus2(step.clone(), offset))?, 0)
  {
    return None;
  }
  let sine = name == "Sin";
  let scale = pow(a, int(-s));
  let sign = if split.alternating { -1 } else { 1 };
  // Σ (-1)^k … from 0 starts with a plus sign.
  let scale = times2(int(sign), scale);
  let wave = |turn: i128| {
    times2(
      int(sign),
      pow(
        const_expr("E"),
        times(vec![int(turn), id_expr("I"), step.clone()]),
      ),
    )
  };
  if s == 1 {
    if split.alternating {
      return None;
    }
    if let Some(x) = try_eval_to_f64(&step) {
      // The sawtooth (Pi - x)/2.
      if !sine || x <= 0.0 || x >= std::f64::consts::TAU {
        return None;
      }
      return eval(&times(vec![
        scale,
        by("Together", div2(minus2(const_expr("Pi"), step), int(2)))?,
      ]));
    }
    let up = eval(&wave(1))?;
    let first = call1("Log", minus2(int(1), up.clone()));
    let second = call1("Log", div2(plus2(int(-1), up.clone()), up));
    let sum = if sine {
      times(vec![ratio(1, 2), id_expr("I"), minus2(first, second)])
    } else {
      times2(ratio(1, 2), minus2(neg(first), second))
    };
    return eval(&times2(scale, sum));
  }
  let polylog = |turn: i128| call("PolyLog", vec![int(s), wave(turn)]);
  let sum = if sine {
    times(vec![
      ratio(1, 2),
      id_expr("I"),
      minus2(polylog(-1), polylog(1)),
    ])
  } else {
    times2(ratio(1, 2), plus2(polylog(-1), polylog(1)))
  };
  eval(&times2(scale, sum))
}

// ---- rational summands ----------------------------------------------------

/// The sum of a rational function over `k = 0, 1, 2, …`.
fn rational_sum(split: &Summand, var: &str, min: i128) -> Option<Expr> {
  let f = eval(&times(split.rest.clone()))?;
  let together = by("Together", f.clone())?;
  let numerator =
    polynomial(&by("Expand", by("Numerator", together.clone())?)?, var)?;
  let denominator =
    polynomial(&by("Expand", by("Denominator", together)?)?, var)?;
  let decay = i128::from(!split.alternating) + 1;
  if (denominator.len() as i128) < numerator.len() as i128 + decay {
    return None;
  }
  if let Some(fractions) = PartialFractions::of(&f, var) {
    return if is_int(&fractions.polynomial, 0) {
      pole_sum(&fractions, split.alternating, min)
    } else {
      None
    };
  }
  if split.alternating {
    return alternating_quadratic_sum(&numerator, &denominator);
  }
  // Cube roots of unity among the poles: wolframscript sums over all roots.
  if denominator.len() > 3
    && denominator.len() < 7
    && split.rest.len() == 1
    && has_cube_root_of_unity(&denominator, var)
    && let Some(sum) = root_object_sum(&numerator, &denominator, var)
  {
    return Some(sum);
  }
  quadratic_sum(&f, var, min)
    .or_else(|| fourth_root_sum(&numerator, &denominator, var))
    .or_else(|| root_object_sum(&numerator, &denominator, var))
}

/// Whether a polynomial has a factor `(k + m)^2 + (k + m) + 1`.
fn has_cube_root_of_unity(coefficients: &[Expr], var: &str) -> bool {
  let terms = coefficients
    .iter()
    .enumerate()
    .map(|(i, c)| times2(c.clone(), pow(id_expr(var), int(i as i128))))
    .collect();
  let Some(factored) = by("Factor", plus(terms)) else {
    return false;
  };
  collect_multiplicative_factors(&factored)
    .iter()
    .any(|factor| {
      let Some([c, b, a]) =
        polynomial(factor, var).and_then(|c| <[Expr; 3]>::try_from(c).ok())
      else {
        return false;
      };
      matches!((as_int(&c), as_int(&b), as_int(&a)), (Some(c), Some(b), Some(1))
      if b % 2 != 0 && 4 * c - b * b == 3)
    })
}

/// Linear poles: `Σ c/(k + s)^j`.
fn pole_sum(
  fractions: &PartialFractions,
  alternating: bool,
  min: i128,
) -> Option<Expr> {
  let mut terms = Vec::new();
  let mut symbolic = false;
  let mut simple = Vec::new();
  for pole in &fractions.poles {
    let place = expr_to_rational(&pole.shift);
    if place.is_some_and(|(p, q)| q == 1 && p <= 0) {
      return None;
    }
    symbolic |= place.is_none();
    if pole.order == 1 {
      simple.push(pole.residue.clone());
    }
    let value = if alternating {
      alternating_zeta(pole.order, &pole.shift)?
    } else if let Some((first, steps)) = place
      .is_none()
      .then(|| first_of_class(fractions, pole))
      .flatten()
    {
      // Symbolic places an integer apart share one function.
      let mut parts = vec![hurwitz_zeta(pole.order, &first)?];
      for j in 0..steps {
        parts.push(neg(pow(plus2(first.clone(), int(j)), int(-pole.order))));
      }
      plus(parts)
    } else if pole.order == 2
      && let Some((p, q @ (3 | 6))) = place
      && fractions.poles.iter().any(|other| {
        other.order == 2
          && expr_to_rational(&other.shift)
            .is_some_and(|(r, s)| s == q && (r + p) % q == 0)
      })
    {
      // PolyGamma[1, 1 - x] = Pi^2/Sin[Pi x]^2 - PolyGamma[1, x]
      let r = p.rem_euclid(q);
      let mut parts = if 2 * r > q {
        vec![
          times2(
            if q == 3 { ratio(4, 3) } else { int(4) },
            pow(const_expr("Pi"), int(2)),
          ),
          neg(hurwitz_zeta(2, &ratio(q - r, q))?),
        ]
      } else {
        vec![hurwitz_zeta(2, &ratio(r, q))?]
      };
      for j in 0..p.div_euclid(q) {
        parts.push(neg(pow(ratio(r + j * q, q), int(-2))));
      }
      plus(parts)
    } else {
      hurwitz_zeta(pole.order, &pole.shift)?
    };
    terms.push(times2(pole.residue.clone(), value));
  }
  // Simple poles converge only together.
  if !alternating && !is_int(&by("Together", plus(simple))?, 0) {
    return None;
  }
  // One alternating pole whose value is a quotient as it stands.
  if alternating
    && min == 0
    && let [pole] = &fractions.poles[..]
    && (pole.order > 1
      || expr_to_rational(&pole.shift).is_some_and(|(p, q)| p < q && q == 4))
  {
    return by("Together", plus(terms));
  }
  let sum = by("Expand", plus(terms))?;
  let whole = by("Together", sum.clone())?;
  if symbolic {
    return by("Factor", whole);
  }
  // Poles at consecutive integers leave a rational number behind the
  // constant: `-1 + Pi^2/6`, but `(-9 + 2*Pi^2)/24`.
  let mut places: Vec<_> = fractions
    .poles
    .iter()
    .filter_map(|p| expr_to_rational(&p.shift))
    .collect();
  places.sort_unstable();
  places.dedup();
  let consecutive = places.iter().all(|p| p.1 == 1)
    && places
      .iter()
      .zip(places.iter().skip(1))
      .all(|(a, b)| b.0 - a.0 == 1);
  let zeta = crate::functions::math_ast::expr_contains_head(&sum, "Zeta");
  let expanded = if alternating {
    min == 0 || places.len() > 1
  } else {
    (consecutive || matches!(places[..], [(_, 2)])) && !zeta
  };
  Some(if expanded { sum } else { whole })
}

/// The first place of a symbolic pole's class `a, a + 1, …` and the steps to
/// the pole from there.
fn first_of_class(
  fractions: &PartialFractions,
  pole: &super::symbolic_sums::Pole,
) -> Option<(Expr, i128)> {
  fractions
    .poles
    .iter()
    .filter_map(|other| {
      let gap =
        by("Together", minus2(pole.shift.clone(), other.shift.clone()))?;
      Some((other.shift.clone(), as_int(&gap)?))
    })
    .filter(|(_, gap)| (1..=MAX_HEAD).contains(gap))
    .max_by_key(|(_, gap)| *gap)
}

/// `Σ 1/(k + s)^j`; for `j = 1` without its divergent part and
/// `EulerGamma`'s cancellation left to the caller: `-PolyGamma[0, s]`.
fn hurwitz_zeta(order: i128, shift: &Expr) -> Option<Expr> {
  let Some((p, q)) = expr_to_rational(shift) else {
    return polygamma(order, shift.clone());
  };
  if p <= 0 || p > MAX_HEAD * q {
    return polygamma(order, shift.clone());
  }
  if order == 1 {
    return match super::symbolic_sums::digamma_at(p, q) {
      Some(value) => Some(neg(value)),
      None => polygamma(order, shift.clone()),
    };
  }
  let (whole, r) = ((p - 1).div_euclid(q), (p - 1).rem_euclid(q) + 1);
  let first = match (r, q, order) {
    (_, 1, _) => call1("Zeta", int(order)),
    (1, 2, _) => times2(
      minus2(pow(int(2), int(order)), int(1)),
      call1("Zeta", int(order)),
    ),
    (1 | 3, 4, 2) => plus2(
      pow(const_expr("Pi"), int(2)),
      times2(int(if r == 1 { 8 } else { -8 }), id_expr("Catalan")),
    ),
    _ => return polygamma(order, shift.clone()),
  };
  let mut terms = vec![first];
  for j in 0..whole {
    terms.push(neg(pow(ratio(r + j * q, q), int(-order))));
  }
  eval(&plus(terms))
}

/// `Σ 1/(k + s)^j = (-1)^j/(j - 1)! PolyGamma[j - 1, s]`.
fn polygamma(order: i128, shift: Expr) -> Option<Expr> {
  let sign = if order % 2 == 0 { 1 } else { -1 };
  let factorial = call1("Factorial", int(order - 1));
  eval(&times(vec![
    int(sign),
    pow(factorial, int(-1)),
    call("PolyGamma", vec![int(order - 1), shift]),
  ]))
}

/// `Σ (-1)^k/(k + s)^j` for a rational `s`, where it has an elementary value.
pub(crate) fn rational_alternating_zeta(
  order: i128,
  shift: &Expr,
) -> Option<Expr> {
  let (_, q) = expr_to_rational(shift)?;
  if order < 1 || (order > 1 && q > 2) {
    return None;
  }
  by("Together", alternating_zeta(order, shift)?)
}

/// `Σ (-1)^k/(k + s)^j`, from the even and the odd terms.
fn alternating_zeta(order: i128, shift: &Expr) -> Option<Expr> {
  let halves = [
    eval(&div2(shift.clone(), int(2)))?,
    by("Together", div2(plus2(shift.clone(), int(1)), int(2)))?,
  ];
  let scale = pow(int(2), int(-order));
  if let Some((p, q)) = expr_to_rational(shift) {
    // Over the integers and halves the values are elementary.
    if p <= 0 || p > MAX_HEAD * q {
      return None;
    }
    let (whole, r) = ((p - 1).div_euclid(q), (p - 1).rem_euclid(q) + 1);
    let first = match (r, q, order) {
      (_, 1, _) => call1("DirichletEta", int(order)),
      (1, 2, 2) => times2(int(4), id_expr("Catalan")),
      (1, 2, _) if order % 2 == 1 => {
        times2(pow(int(2), int(order)), call1("DirichletBeta", int(order)))
      }
      (1 | 3, 4, 1) => div2(
        plus2(
          const_expr("Pi"),
          times2(
            int(2),
            call1(
              "Log",
              plus2(
                int(if r == 1 { 1 } else { -1 }),
                crate::functions::math_ast::make_sqrt(int(2)),
              ),
            ),
          ),
        ),
        crate::functions::math_ast::make_sqrt(int(2)),
      ),
      (_, _, 1) => {
        let at = |p: i128| {
          let g = gcd(p, 2 * q);
          super::symbolic_sums::digamma_at(p / g, 2 * q / g)
        };
        div2(minus2(at(r + q)?, at(r)?), int(2))
      }
      _ => times2(
        scale,
        minus2(
          call("Zeta", vec![int(order), ratio(r, 2 * q)]),
          call("Zeta", vec![int(order), ratio(r + q, 2 * q)]),
        ),
      ),
    };
    // Each step to the next place turns the sign.
    let mut terms = vec![first];
    for j in 0..whole {
      let sign = if j % 2 == 0 { -1 } else { 1 };
      terms.push(times2(int(sign), pow(ratio(r + j * q, q), int(-order))));
    }
    let sign = if whole % 2 == 0 { 1 } else { -1 };
    return eval(&times2(int(sign), plus(terms)));
  }
  if order == 1 {
    return Some(call(
      "HurwitzLerchPhi",
      vec![int(-1), int(1), shift.clone()],
    ));
  }
  let [even, odd] = halves;
  eval(&times2(
    scale,
    minus2(
      call("HurwitzZeta", vec![int(order), even]),
      call("HurwitzZeta", vec![int(order), odd]),
    ),
  ))
}

fn gcd(a: i128, b: i128) -> i128 {
  if b == 0 { a } else { gcd(b, a % b) }
}

/// `Σ (-1)^k (a k + b)/(k^2 + p k + q)` for a numerator that is even about an
/// integer center `-p/2` or odd about one of half an integer.
fn alternating_quadratic_sum(
  numerator: &[Expr],
  denominator: &[Expr],
) -> Option<Expr> {
  let [c, b, a] = denominator else {
    return None;
  };
  let scale = |e: &Expr| by("Together", div2(e.clone(), a.clone()));
  let p = as_int(&scale(b)?).filter(|p| p.abs() <= 2 * MAX_HEAD)?;
  let square = by("Together", minus2(scale(c)?, ratio(p * p, 4)))?;
  let (constant, slope) = match numerator {
    [b] => (scale(b)?, int(0)),
    [b, a] => (scale(b)?, scale(a)?),
    _ => return None,
  };
  // `slope k + constant == slope (k + p/2) + rest`
  let rest = by(
    "Together",
    minus2(constant, times2(slope.clone(), ratio(p, 2))),
  )?;
  let odd = p % 2 != 0;
  if !is_int(if odd { &rest } else { &slope }, 0) {
    return None;
  }
  let negative = try_eval_to_f64(&square).map_or_else(
    || crate::functions::math_ast::strip_negation(&square).is_some(),
    |x| x < 0.0,
  );
  let size = if negative {
    eval(&neg(square.clone()))?
  } else {
    square.clone()
  };
  let root = by(
    "PowerExpand$Inner",
    crate::functions::math_ast::make_sqrt(size),
  )?;
  let pi = || const_expr("Pi");
  let head = match (odd, negative) {
    (true, false) => "Sech",
    (true, true) => "Sec",
    (false, false) => "Csch",
    (false, true) => "Csc",
  };
  let wave = call1(head, times2(pi(), root.clone()));
  // The term at the place `t/2` from the center.
  let at = |twice: i128| {
    let place = ratio(twice, 2);
    let square = plus2(times2(place.clone(), place.clone()), square.clone());
    div2(if odd { place } else { int(1) }, square)
  };
  let turned = |steps: i128, e: Expr| if steps % 2 == 0 { e } else { neg(e) };
  // From the center on: half of the sum over all places.
  let (start, half) = if odd {
    (1, times(vec![ratio(1, 2), pi(), wave]))
  } else {
    let all = times(vec![
      int(if negative { -1 } else { 1 }),
      pi(),
      wave,
      pow(root, int(-1)),
    ]);
    (0, times2(ratio(1, 2), plus2(all, at(0))))
  };
  let mut terms = vec![half];
  for t in (start..p).step_by(2) {
    terms.push(turned((t - start) / 2 + 1, at(t)));
  }
  for t in (p..start).step_by(2) {
    terms.push(turned((t - start) / 2, at(t)));
  }
  let sum = turned((p - start) / 2, plus(terms));
  by("Together", times2(if odd { slope } else { rest }, sum))
}

/// Linear and quadratic denominators: `Σ (a k + b)/(k^2 + p k + q)^j`.
fn quadratic_sum(f: &Expr, var: &str, min: i128) -> Option<Expr> {
  let apart = eval(&call("Apart", vec![f.clone(), id_expr(var)]))?;
  let mut linear_terms = Vec::new();
  let mut terms = Vec::new();
  let mut poles: Vec<QuadraticPole> = Vec::new();
  // The residues of the simple poles, whose sum has to vanish.
  let mut residues = Vec::new();
  for term in crate::functions::polynomial_ast::collect_additive_terms(&apart) {
    let denominator = by("Denominator", term.clone())?;
    let mut place = None;
    for factor in collect_multiplicative_factors(&denominator) {
      if is_constant_wrt(&factor, var) {
        continue;
      }
      let (base, e) =
        as_power(&factor).unwrap_or_else(|| (factor.clone(), int(1)));
      if place.is_some() {
        return None;
      }
      place = Some((polynomial(&base, var)?, as_int(&e)?));
    }
    let (coefficients, order) = place?;
    match &coefficients[..] {
      [_, _] => linear_terms.push(term),
      [c, b, a] => {
        let scale = |e: &Expr| eval(&div2(e.clone(), a.clone()));
        let (p, q) = (scale(b)?, scale(c)?);
        let square = plus(vec![
          pow2_of(var),
          times2(p.clone(), id_expr(var)),
          q.clone(),
        ]);
        let numerator = polynomial(
          &by("Cancel", times2(term, pow(square, int(order))))?,
          var,
        )?;
        let (constant, slope) = match &numerator[..] {
          [b] => (b.clone(), int(0)),
          [b, a] => (b.clone(), a.clone()),
          _ => return None,
        };
        // a k + b = a (2 k + p)/2 + (b - a p/2)
        let half = eval(&div2(slope, int(2)))?;
        let constant = by(
          "Together",
          minus2(constant, times2(half.clone(), p.clone())),
        )?;
        if order == 1 {
          residues.push(times2(int(2), half.clone()));
        }
        // k^2 + p k + q = (k + p/2)^2 + square
        let square =
          by("Together", minus2(q, pow(div2(p.clone(), int(2)), int(2))))?;
        poles.push(QuadraticPole {
          twice_center: p,
          square,
          order,
          constant,
          half,
        });
      }
      _ => return None,
    }
  }
  if poles.is_empty() {
    return None;
  }
  if linear_terms.is_empty()
    && let [pole] = &poles[..]
    && let Some(sum) = cube_root_pole(pole, min)
  {
    return Some(sum);
  }
  for i in 0..poles.len() {
    // Pairs an integer apart share their PolyGamma terms.
    let first = poles
      .iter()
      .filter(|other| {
        crate::evaluator::expr_equal(&other.square, &poles[i].square)
          && other.order == 1
          && !is_int(&other.half, 0)
      })
      .filter_map(|other| as_int(&other.twice_center))
      .filter(|p| {
        as_int(&poles[i].twice_center).is_some_and(|own| (own - p) % 2 == 0)
      })
      .min();
    terms.push(quadratic_pole(&poles[i], first)?);
  }
  for term in &linear_terms {
    let fractions = PartialFractions::of(term, var)?;
    for pole in &fractions.poles {
      if expr_to_rational(&pole.shift).is_some_and(|(p, q)| q == 1 && p <= 0) {
        return None;
      }
      if pole.order == 1 {
        residues.push(pole.residue.clone());
      }
      terms.push(times2(
        pole.residue.clone(),
        hurwitz_zeta(pole.order, &pole.shift)?,
      ));
    }
  }
  if !is_int(&by("Together", plus(residues))?, 0) {
    return None;
  }
  let sum = eval(&plus(terms))?;
  by("Together", sum)
}

fn pow2_of(var: &str) -> Expr {
  pow(id_expr(var), int(2))
}

/// `(constant + half (2 k + p))/((k + p/2)^2 + square)^order`
struct QuadraticPole {
  twice_center: Expr,
  square: Expr,
  order: i128,
  constant: Expr,
  half: Expr,
}

/// `Σ 1/(n^2 ± n + 1)` by the cube roots of -1, as `Solve` writes its poles.
fn cube_root_pole(pole: &QuadraticPole, min: i128) -> Option<Expr> {
  let sign = as_int(&pole.twice_center)? - 2 * min;
  if sign.abs() != 1
    || pole.order != 1
    || !is_int(&pole.half, 0)
    || expr_to_rational(&pole.square) != Some((3, 4))
  {
    return None;
  }
  let at = |sign: i128, power: i128| {
    call(
      "PolyGamma",
      vec![
        int(0),
        plus2(int(min), times2(int(sign), pow(int(-1), ratio(power, 3)))),
      ],
    )
  };
  eval(&times(vec![
    pole.constant.clone(),
    int(-sign),
    id_expr("I"),
    minus2(at(sign, 1), at(-sign, 2)),
    pow(crate::functions::math_ast::make_sqrt(int(3)), int(-1)),
  ]))
}

/// The sum over one quadratic pole, the divergent part of a simple one left
/// out. `first` is the twice center its `PolyGamma` terms are to be at.
fn quadratic_pole(pole: &QuadraticPole, first: Option<i128>) -> Option<Expr> {
  let QuadraticPole {
    twice_center: p,
    square,
    order,
    constant,
    half,
  } = pole;
  let order = *order;
  let mut terms = Vec::new();
  let first = first.map_or_else(|| p.clone(), int);
  let center = eval(&div2(first.clone(), int(2)))?;
  // Its roots are -(center ∓ I Sqrt[square]).
  let radius = crate::functions::math_ast::make_sqrt(square.clone());
  let radius = by("PowerExpand$Inner", radius)?;
  let ends = |sign: i128| {
    eval(&plus2(
      center.clone(),
      times(vec![int(sign), id_expr("I"), radius.clone()]),
    ))
  };
  if !is_int(half, 0) {
    if order != 1 {
      return None;
    }
    let psi = |place: Expr| call("PolyGamma", vec![int(0), place]);
    let mut pair = vec![psi(ends(-1)?), psi(ends(1)?)];
    // PolyGamma[0, z + 1] = PolyGamma[0, z] + 1/z
    if let (Some(from), Some(to)) = (as_int(&first), as_int(p)) {
      for place in (from..to).step_by(2) {
        pair.push(div2(
          int(place),
          plus2(pow(ratio(place, 2), int(2)), square.clone()),
        ));
      }
    }
    terms.push(times2(neg(half.clone()), plus(pair)));
  }
  if is_int(constant, 0) {
    return eval(&plus(terms));
  }
  let value = match expr_to_rational(p) {
    Some((p, 1)) => central_sum(p, square, order)?,
    // The roots lie on no symmetric line of the index.
    _ if order == 1 => {
      let psi = |place: Expr| call("PolyGamma", vec![int(0), place]);
      times(vec![
        id_expr("I"),
        pow(times2(int(2), radius.clone()), int(-1)),
        minus2(psi(ends(-1)?), psi(ends(1)?)),
      ])
    }
    _ => return None,
  };
  terms.push(times2(constant.clone(), value));
  eval(&plus(terms))
}

/// `Σ_{k≥0} 1/((k + p/2)^2 + square)^order` for an integer `p`.
fn central_sum(p: i128, square: &Expr, order: i128) -> Option<Expr> {
  if !(1..=2).contains(&order) || p.abs() > 2 * MAX_HEAD {
    return None;
  }
  let negative = try_eval_to_f64(square).map_or_else(
    || {
      p % 2 != 0 || crate::functions::math_ast::strip_negation(square).is_some()
    },
    |x| x < 0.0,
  );
  let size = if negative {
    eval(&neg(square.clone()))?
  } else {
    square.clone()
  };
  let root = by(
    "PowerExpand$Inner",
    crate::functions::math_ast::make_sqrt(size.clone()),
  )?;
  let turn = eval(&times2(const_expr("Pi"), root.clone()))?;
  let even = p % 2 == 0;
  let head = match (even, negative) {
    (true, false) => "Coth",
    (true, true) => "Cot",
    (false, false) => "Tanh",
    (false, true) => "Tan",
  };
  // Over all integers (or half-integers): Pi Coth[Pi q]/q, Pi Tanh[Pi q]/q;
  // a negative square has the circular functions, the cotangent with a
  // minus sign.
  let wave = call1(head, turn.clone());
  let sign = if head == "Cot" { -1 } else { 1 };
  let both = if order == 1 {
    times(vec![int(sign), const_expr("Pi"), wave, pow(root, int(-1))])
  } else {
    // -d/d(square) of that.
    if negative {
      return None;
    }
    let (dual, sign) = if even { ("Csch", 1) } else { ("Sech", -1) };
    times2(
      pow(times2(int(2), square.clone()), int(-1)),
      plus2(
        times(vec![const_expr("Pi"), wave, pow(root, int(-1))]),
        times(vec![
          int(sign),
          pow(const_expr("Pi"), int(2)),
          pow(call1(dual, turn), int(2)),
        ]),
      ),
    )
  };
  // Half of it, the middle term counted once, belongs to k ≥ 0 at p = 0
  // (p = 1); the places before p/2 are taken off, those after it added.
  let at = |twice: i128| {
    pow(
      plus2(pow(ratio(twice, 2), int(2)), square.clone()),
      int(-order),
    )
  };
  let mut terms = vec![times2(ratio(1, 2), both)];
  let start = if even {
    terms.push(times2(ratio(1, 2), at(0)));
    0
  } else {
    1
  };
  let mut place = start;
  while place < p {
    terms.push(neg(at(place)));
    place += 2;
  }
  let mut place = p;
  while place < start {
    terms.push(at(place));
    place += 2;
  }
  eval(&plus(terms))
}

/// `Σ k^(2 j)/(k^4 + c)` by the cotangents at the fourth roots of `-c`.
fn fourth_root_sum(
  numerator: &[Expr],
  denominator: &[Expr],
  var: &str,
) -> Option<Expr> {
  // Back to the index in which the denominator has no cubic term.
  let [_, _, _, cubic, lead] = denominator else {
    return None;
  };
  let start = expr_to_rational(&eval(&div2(
    cubic.clone(),
    times2(int(4), lead.clone()),
  ))?)?;
  let (start, 1) = start else {
    return None;
  };
  if !(0..=MAX_HEAD).contains(&start) {
    return None;
  }
  let back = |coefficients: &[Expr]| {
    let k = minus2(id_expr(var), int(start));
    let terms = coefficients
      .iter()
      .enumerate()
      .map(|(i, c)| times2(c.clone(), pow(k.clone(), int(i as i128))))
      .collect();
    polynomial(&by("Expand", plus(terms))?, var)
  };
  let (top, bottom) = (back(numerator)?, back(denominator)?);
  let [c, z1, z2, z3, lead] = &bottom[..] else {
    return None;
  };
  if ![z1, z2, z3].into_iter().all(|z| is_int(z, 0)) {
    return None;
  }
  let c = eval(&div2(c.clone(), lead.clone()))?;
  let (cn, cd) = expr_to_rational(&c)?;
  // A biquadrate times 4 splits over the rationals.
  if cn <= 0 || cd != 1 {
    return None;
  }
  let (scale, power) = match &top[..] {
    [a] => (a.clone(), 0),
    [z, zero, a] if is_int(z, 0) && is_int(zero, 0) => (a.clone(), 2),
    _ => return None,
  };
  let scale = eval(&div2(scale, lead.clone()))?;
  let first = eval(&pow(int(-cn), ratio(1, 4)))?;
  let second = eval(&times2(
    pow(int(-1), ratio(3, 4)),
    pow(int(cn), ratio(1, 4)),
  ))?;
  let part = |r: Expr| {
    times(vec![
      pow(r.clone(), int(power + 1)),
      const_expr("Pi"),
      call1("Cot", times2(const_expr("Pi"), r)),
    ])
  };
  // Σ_{k≥1}, times 4 c.
  let mut terms = vec![part(first), part(second)];
  if power == 0 {
    terms.push(int(-2));
  }
  let mut parts = vec![times2(pow(int(4 * cn), int(-1)), plus(terms))];
  let at = |k: i128| div2(int(k.pow(power as u32)), int(k.pow(4) + cn));
  if start == 0 {
    parts.push(at(0));
  }
  for k in 1..start {
    parts.push(neg(at(k)));
  }
  by("Together", eval(&times2(scale, plus(parts)))?)
}

/// Simple poles at the roots of a polynomial that are no radicals of degree
/// 2: `-RootSum[d, n PolyGamma[0, -#]/d' &]`.
fn root_object_sum(
  numerator: &[Expr],
  denominator: &[Expr],
  var: &str,
) -> Option<Expr> {
  let integers = |coefficients: &[Expr]| {
    coefficients.iter().map(as_int).collect::<Option<Vec<_>>>()
  };
  let (numerator, denominator) = (integers(numerator)?, integers(denominator)?);
  // No pole on the way.
  if (0..=MAX_HEAD).any(|k| {
    denominator
      .iter()
      .rev()
      .try_fold(0i128, |acc, c| acc.checked_mul(k)?.checked_add(*c))
      .is_none_or(|v| v == 0)
  }) {
    return None;
  }
  let sum = crate::functions::calculus_ast::sum_over_simple_poles(
    &numerator,
    &denominator,
    var,
    |root| call("PolyGamma", vec![int(0), neg(root)]),
  )?;
  eval(&neg(sum))
}
