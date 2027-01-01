//! Power series summed up to infinity: hypergeometric terms by their
//! parameters, rational terms by `PolyLog` and its kin, recurrences, waves,
//! Dirichlet series, zeta values and telescoping terms.

use super::symbolic_sums::{
  PartialFractions, as_int, as_power, by, eval, infinite_sum, int, is_int,
  linear, polynomial, ratio, symbolic_product,
};
use crate::functions::calculus_ast::{is_constant_wrt, is_nonfinite_result};
use crate::functions::math_ast::{
  contains_inexact_real, expr_contains_head, expr_to_rational, make_sqrt,
  strip_negation, try_eval_to_f64,
};
use crate::functions::polynomial_ast::collect_multiplicative_factors;
use crate::helpers::*;
use crate::syntax::{Expr, substitute_index_variable};

/// How many terms at the start of a sum may be written out.
const MAX_HEAD: i128 = 50;
/// Formal argument of a series whose derivatives are taken.
const FORMAL: &str = "System`Private`z";

/// Which of two equal forms a caller writes: `Sum` has exponentials for waves
/// with symbolic arguments, `GeneratingFunction` the real form.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Waves {
  Exponential,
  Real,
}

/// `scale base^n Π factor^power`
struct Series {
  scale: Expr,
  base: Expr,
  rest: Vec<(Expr, i128)>,
}

impl Series {
  fn of(f: &Expr, var: &str) -> Option<Self> {
    let mut scale = Vec::new();
    let mut base = Vec::new();
    let mut rest = Vec::new();
    for factor in collect_multiplicative_factors(f) {
      if is_constant_wrt(&factor, var) {
        scale.push(factor);
        continue;
      }
      if let Some((b, e)) = as_power(&factor) {
        if is_constant_wrt(&b, var) {
          let (slope, offset) = linear(&e, var)?;
          base.push(pow(b.clone(), slope));
          scale.push(pow(b, offset));
          continue;
        }
        if let Some(power) = as_int(&e) {
          rest.push((b, power));
          continue;
        }
      }
      rest.push((factor, 1));
    }
    Some(Self {
      scale: eval(&times(scale))?,
      base: eval(&times(base))?,
      rest,
    })
  }

  /// The argument of a factor `head[argument]`.
  fn call_at(factor: &Expr, head: &str) -> Option<Expr> {
    match factor {
      Expr::FunctionCall { name, args } if name == head && args.len() == 1 => {
        Some(args[0].clone())
      }
      _ => None,
    }
  }

  /// Take the reciprocal factorial of the index out of the factors.
  fn take_inverse_factorial(&mut self, var: &str) -> bool {
    let at = self.rest.iter().position(|(factor, power)| {
      *power == -1
        && Self::call_at(factor, "Factorial").is_some_and(|a| is_var(&a, var))
    });
    if let Some(at) = at {
      self.rest.remove(at);
    }
    at.is_some()
  }
}

/// `Sum[f, {var, min, Infinity}]` for an `f` with the index in an exponent,
/// a factorial or a special function.
pub(crate) fn generating_sum(
  f: &Expr,
  var: &str,
  min: i128,
  waves: Waves,
) -> Option<Expr> {
  if !(0..=MAX_HEAD).contains(&min) {
    return None;
  }
  telescoping_sum(f, var, min).or_else(|| {
    let series = Series::of(f, var)?;
    if series.rest.is_empty() {
      return None;
    }
    let from_zero = || {
      sequence_series(&series, var, waves)
        .or_else(|| wave_series(&series, var, waves))
        .and_then(|sum| without_head(sum, f, var, 0, min))
    };
    dirichlet_sum(&series, f, var, min)
      .or_else(|| harmonic_sum(&series, var, min))
      .or_else(|| zeta_sum(&series, var, min))
      .or_else(from_zero)
      .or_else(|| wave_logarithm(&series, var, min))
      .or_else(|| rational_series(&series, var, min))
      .or_else(|| hypergeometric_series(&series, f, var, min))
  })
}

fn is_var(e: &Expr, var: &str) -> bool {
  matches!(e, Expr::Identifier(name) if name == var)
}

fn at(f: &Expr, var: &str, value: &Expr) -> Option<Expr> {
  eval(&substitute_index_variable(f, var, value))
}

fn is_negative(e: &Expr) -> bool {
  match try_eval_to_f64(e) {
    Some(value) => value < 0.0,
    None => strip_negation(e).is_some(),
  }
}

/// `z^(1/k)`, the root of a square taken without its sign.
fn root(z: &Expr, k: i128) -> Option<Expr> {
  by("PowerExpand$Inner", eval(&pow(z.clone(), ratio(1, k)))?)
}

/// Whether a series of this radius converges at `z`; a symbolic argument
/// stands for one inside.
fn inside(z: &Expr, radius: f64) -> bool {
  match by("Abs", z.clone()).and_then(|size| try_eval_to_f64(&size)) {
    Some(size) => size < radius,
    None => true,
  }
}

/// Take the terms `from ≤ var < min` off a sum.
fn without_head(
  sum: Expr,
  f: &Expr,
  var: &str,
  from: i128,
  min: i128,
) -> Option<Expr> {
  if min <= from {
    return Some(sum);
  }
  let mut terms = vec![sum];
  for k in from..min {
    let term = at(f, var, &int(k))?;
    if is_nonfinite_result(&term) {
      return None;
    }
    if !is_int(&term, 0) {
      terms.push(neg(term));
    }
  }
  if terms.len() == 1 {
    return terms.pop();
  }
  by("Together", plus(terms))
}

/// `Σ P(k) c_k z^k = P(z d/dz) Σ c_k z^k`
fn with_polynomial(
  coefficients: &[Expr],
  z: &Expr,
  series: impl Fn(&Expr) -> Option<Expr>,
) -> Option<Expr> {
  let formal = id_expr(FORMAL);
  let mut term = series(&formal)?;
  let mut terms = Vec::new();
  for (i, c) in coefficients.iter().enumerate() {
    if i > 0 {
      let slope = eval(&call("D", vec![term, formal.clone()]))?;
      term = by("Together", times2(formal.clone(), slope))?;
    }
    terms.push(times2(c.clone(), term.clone()));
  }
  by("Together", at(&plus(terms), FORMAL, z)?)
}

// ---- telescoping ---------------------------------------------------------

fn telescoping_sum(f: &Expr, var: &str, min: i128) -> Option<Expr> {
  if let Some(argument) = Series::call_at(f, "ArcTan") {
    return arc_tangent_sum(&argument, var, min);
  }
  if let Some(argument) = Series::call_at(f, "Log") {
    return logarithm_sum(&argument, var, min);
  }
  let terms = crate::functions::polynomial_ast::collect_additive_terms(f);
  let [first, second] = &terms[..] else {
    return None;
  };
  let next = plus2(id_expr(var), int(1));
  for (u, v) in [(first, second), (second, first)] {
    // f = u(n) - u(n + 1)
    let shifted = at(u, var, &next)?;
    if is_int(&by("Together", plus2(shifted, v.clone()))?, 0) {
      let limit = eval(&call(
        "Limit",
        vec![u.clone(), rule_expr(id_expr(var), id_expr("Infinity"))],
      ))?;
      if is_nonfinite_result(&limit) || !is_constant_wrt(&limit, var) {
        return None;
      }
      return eval(&minus2(at(u, var, &int(min))?, limit));
    }
  }
  None
}

/// `ArcTan[r]` as `ArcTan[u(n + d)] - ArcTan[u(n)]` for a linear `u`.
fn arc_tangent_sum(r: &Expr, var: &str, min: i128) -> Option<Expr> {
  let inverse = by("Together", pow(r.clone(), int(-1)))?;
  let coefficients = polynomial(&inverse, var)?;
  let [c, b, a] = &coefficients[..] else {
    return None;
  };
  for d in 1..=6 {
    // 1/r = (1 + u (u + a d))/(a d) with u = slope n + offset
    let slope = eval(&times2(int(d), a.clone()))?;
    let step = eval(&times2(int(d), slope.clone()))?;
    if !try_eval_to_f64(&slope).is_some_and(|s| s > 0.0) {
      return None;
    }
    let offset = eval(&div2(
      minus2(times2(int(d), b.clone()), step.clone()),
      int(2),
    ))?;
    let constant = div2(
      plus(vec![
        int(1),
        pow(offset.clone(), int(2)),
        times2(offset.clone(), step.clone()),
      ]),
      step,
    );
    if !is_int(&by("Together", minus2(constant, c.clone()))?, 0) {
      continue;
    }
    let mut terms = vec![times2(ratio(d, 2), const_expr("Pi"))];
    for j in 0..d {
      let u = plus2(times2(slope.clone(), int(min + j)), offset.clone());
      terms.push(neg(call1("ArcTan", eval(&u)?)));
    }
    return by("Together", plus(terms));
  }
  None
}

/// The logarithm of the product of positive terms.
fn logarithm_sum(r: &Expr, var: &str, min: i128) -> Option<Expr> {
  const SAMPLES: i128 = 60;
  let positive = (min..min + SAMPLES).all(|n| {
    at(r, var, &int(n))
      .and_then(|value| try_eval_to_f64(&value))
      .is_some_and(|value| value > 0.0)
  });
  if !positive {
    return None;
  }
  let whole = by("Together", r.clone())?;
  let product = symbolic_product(&whole, var, &int(min), &id_expr("Infinity"))?;
  if !try_eval_to_f64(&product).is_some_and(|value| value > 0.0) {
    return None;
  }
  by("PowerExpand$Inner", call1("Log", product))
}

// ---- Dirichlet series ----------------------------------------------------

/// `Σ a(n)/n^s` for an arithmetic function, and the `s` from which on it
/// converges.
fn dirichlet_series(
  factor: &Expr,
  power: i128,
  var: &str,
  s: &Expr,
) -> Option<(Expr, f64)> {
  let zeta = |e: Expr| call1("Zeta", e);
  let double = || times2(int(2), s.clone());
  let Expr::FunctionCall { name, args } = factor else {
    return None;
  };
  if !args.last().is_some_and(|a| is_var(a, var)) {
    // Abs[MoebiusMu[n]] = MoebiusMu[n]^2
    return (name == "Abs"
      && Series::call_at(&args[0], "MoebiusMu")
        .is_some_and(|a| is_var(&a, var)))
    .then(|| (div2(zeta(s.clone()), zeta(double())), 1.0));
  }
  Some(match (name.as_str(), args.len(), power) {
    ("MoebiusMu", 1, 1) => (pow(zeta(s.clone()), int(-1)), 0.999),
    ("MoebiusMu", 1, 2) => (div2(zeta(s.clone()), zeta(double())), 1.0),
    ("LiouvilleLambda", 1, 1) => (div2(zeta(double()), zeta(s.clone())), 0.999),
    ("EulerPhi", 1, 1) => {
      (div2(zeta(minus2(s.clone(), int(1))), zeta(s.clone())), 2.0)
    }
    ("DivisorSigma", 2, 1 | 2) => {
      let k = &args[0];
      let abscissa = match try_eval_to_f64(k) {
        Some(k) => 1.0 + f64::max(power as f64 * k, 0.0),
        None => 1.0,
      };
      let less = |j: i128| zeta(minus2(s.clone(), times2(int(j), k.clone())));
      let sum = if power == 1 {
        times2(zeta(s.clone()), less(1))
      } else {
        times(vec![
          zeta(s.clone()),
          pow(less(1), int(2)),
          less(2),
          pow(zeta(minus2(double(), times2(int(2), k.clone()))), int(-1)),
        ])
      };
      (sum, abscissa)
    }
    ("DirichletCharacter", 3, 1) => (
      call(
        "DirichletL",
        vec![args[0].clone(), args[1].clone(), s.clone()],
      ),
      1.0,
    ),
    ("MangoldtLambda", 1, 1) if try_eval_to_f64(s).is_none() => {
      (neg(div2(zeta_derivative(1, s), zeta(s.clone()))), 1.0)
    }
    // Zeta'[2] = Pi^2/6 (EulerGamma + Log[2 Pi] - 12 Log[Glaisher])
    ("Log", 1, 1) if is_int(s, 2) => (
      times(vec![
        ratio(-1, 6),
        pow(const_expr("Pi"), int(2)),
        plus(vec![
          id_expr("EulerGamma"),
          call1("Log", int(2)),
          times2(int(-12), call1("Log", id_expr("Glaisher"))),
          call1("Log", const_expr("Pi")),
        ]),
      ]),
      1.0,
    ),
    ("Log", 1, k) if k > 0 => (
      times2(int(if k % 2 == 0 { 1 } else { -1 }), zeta_derivative(k, s)),
      1.0,
    ),
    _ => return None,
  })
}

fn zeta_derivative(k: i128, s: &Expr) -> Expr {
  Expr::CurriedCall {
    func: Box::new(Expr::CurriedCall {
      func: Box::new(call1("Derivative", int(k))),
      args: vec![id_expr("Zeta")],
    }),
    args: vec![s.clone()],
  }
}

/// Split the powers of the index off: `n^-s` and what is left.
fn index_power(
  series: &Series,
  var: &str,
) -> Option<(Expr, Vec<(Expr, i128)>)> {
  let mut s = Vec::new();
  let mut others = Vec::new();
  for (factor, power) in &series.rest {
    match as_power(factor) {
      _ if is_var(factor, var) => s.push(int(-power)),
      Some((b, e)) if is_var(&b, var) && is_constant_wrt(&e, var) => {
        s.push(times2(int(-power), e));
      }
      _ => others.push((factor.clone(), *power)),
    }
  }
  Some((eval(&plus(s))?, others))
}

fn dirichlet_sum(
  series: &Series,
  f: &Expr,
  var: &str,
  min: i128,
) -> Option<Expr> {
  if min < 1 || !is_int(&series.base, 1) {
    return None;
  }
  let (s, others) = index_power(series, var)?;
  let [(factor, power)] = &others[..] else {
    return None;
  };
  let (sum, abscissa) = dirichlet_series(factor, *power, var, &s)?;
  if try_eval_to_f64(&s).is_some_and(|s| s <= abscissa) {
    return None;
  }
  let sum = eval(&times2(series.scale.clone(), sum))?;
  without_head(sum, f, var, 1, min)
}

/// `DirichletTransform[f, var, s]`
pub(crate) fn dirichlet_transform(
  f: &Expr,
  var: &str,
  s: &Expr,
) -> Option<Expr> {
  if !is_constant_wrt(s, var) {
    return None;
  }
  let expanded = by("Expand", f.clone())?;
  let mut terms = Vec::new();
  for term in
    crate::functions::polynomial_ast::collect_additive_terms(&expanded)
  {
    let series = Series::of(&term, var)?;
    let (own, others) = index_power(&series, var)?;
    let s = eval(&plus2(own, s.clone()))?;
    let sum = match (&others[..], as_int(&series.base)) {
      ([], Some(1)) => call1("Zeta", s),
      ([], Some(-1)) => times2(
        plus2(int(-1), pow(int(2), minus2(int(1), s.clone()))),
        call1("Zeta", s),
      ),
      ([(factor, 1)], Some(1))
        if [
          "MoebiusMu",
          "LiouvilleLambda",
          "EulerPhi",
          "DirichletCharacter",
        ]
        .iter()
        .any(|head| expr_contains_head(factor, head))
          || matches!(factor, Expr::FunctionCall { name, args }
            if name == "DivisorSigma" && as_int(&args[0]).is_some()) =>
      {
        dirichlet_series(factor, 1, var, &s)?.0
      }
      _ => return None,
    };
    terms.push(times2(series.scale, sum));
  }
  eval(&plus(terms))
}

// ---- harmonic numbers and zeta values ------------------------------------

/// `Σ_{n≥1} H_n z^n/n^q` and `Σ H_n z^n/n!`
fn harmonic_sum(series: &Series, var: &str, min: i128) -> Option<Expr> {
  if min > 1 {
    return None;
  }
  let (q, others) = index_power(series, var)?;
  let q = as_int(&q)?;
  let harmonic = |e: &Expr| {
    Series::call_at(e, "HarmonicNumber").is_some_and(|a| is_var(&a, var))
  };
  let z = &series.base;
  let sum = match &others[..] {
    [(h, 1)] if harmonic(h) && min == 1 && q == 1 && !is_int(z, 1) => {
      if !inside(z, 1.0) && !is_int(z, -1) {
        return None;
      }
      plus2(
        div2(pow(call1("Log", minus2(int(1), z.clone())), int(2)), int(2)),
        call("PolyLog", vec![int(2), z.clone()]),
      )
    }
    [(h, 1)]
      if harmonic(h) && min == 1 && is_int(z, 1) && (2..40).contains(&q) =>
    {
      let zeta = |s: i128| call1("Zeta", int(s));
      let mut terms = vec![times2(ratio(q + 2, 2), zeta(q + 1))];
      for k in 1..q - 1 {
        terms.push(times(vec![ratio(-1, 2), zeta(k + 1), zeta(q - k)]));
      }
      let form = if q % 2 == 0 { "Expand" } else { "Together" };
      return by(form, times2(series.scale.clone(), plus(terms)));
    }
    // `Σ (-1)^k H_k/k^q` for an even `q`.
    [(h, 1)]
      if harmonic(h)
        && min == 1
        && is_int(z, -1)
        && (2..40).contains(&q)
        && q % 2 == 0 =>
    {
      let zeta = |s: i128| call1("Zeta", int(s));
      let eta =
        |s: i128| times2(minus2(int(1), pow(int(2), int(1 - s))), zeta(s));
      let mut terms = vec![
        times2(ratio(1, 2), zeta(q + 1)),
        times2(ratio(-(q + 1), 2), eta(q + 1)),
      ];
      for j in 1..q / 2 {
        terms.push(times2(eta(2 * j), zeta(q + 1 - 2 * j)));
      }
      return by("Expand", times2(series.scale.clone(), plus(terms)));
    }
    [(a, i), (b, j)] if q == 0 => {
      let (h, factorial) = if harmonic(a) { (a, b) } else { (b, a) };
      if !harmonic(h)
        || (*i, *j) != if harmonic(a) { (1, -1) } else { (-1, 1) }
        || !Series::call_at(factorial, "Factorial")
          .is_some_and(|a| is_var(&a, var))
        || !try_eval_to_f64(z).is_some_and(|z| z > 0.0)
      {
        return None;
      }
      times2(
        pow(const_expr("E"), z.clone()),
        plus(vec![
          id_expr("EulerGamma"),
          call1("Log", z.clone()),
          neg(call1("ExpIntegralEi", neg(z.clone()))),
        ]),
      )
    }
    _ => return None,
  };
  eval(&times2(series.scale.clone(), sum))
}

/// `Σ_n (Zeta[p n + q] - 1) z^n` by the inner sum over `k^-(p n + q)`, the
/// index of which is counted first; `Zeta[p n + q]` has the term `k = 1` too.
fn zeta_sum(series: &Series, var: &str, min: i128) -> Option<Expr> {
  const INNER: &str = "System`Private`k";
  let (reciprocal, others) = index_power(series, var)?;
  let reciprocal = as_int(&reciprocal)?;
  let [(factor, 1)] = &others[..] else {
    return None;
  };
  let zeta_at = |e: &Expr| linear(&Series::call_at(e, "Zeta")?, var);
  let (first, (p, q)) = if let Some(argument) = zeta_at(factor) {
    (1, argument)
  } else {
    let terms =
      crate::functions::polynomial_ast::collect_additive_terms(factor);
    let [a, b] = &terms[..] else { return None };
    let zeta = if is_int(a, -1) {
      b
    } else if is_int(b, -1) {
      a
    } else {
      return None;
    };
    (2, zeta_at(zeta)?)
  };
  let (p, q) = (as_int(&p)?, as_int(&q)?);
  if !(1..=4).contains(&p) || p * min + q < 2 {
    return None;
  }
  let z = &series.base;
  if !inside(z, (first as f64).powi(p as i32)) {
    return None;
  }
  let k = |e: i128| pow(id_expr(INNER), int(e));
  let summand = match reciprocal {
    // Σ_{n≥min} (z/k^p)^n
    0 => div2(
      times2(pow(z.clone(), int(min)), k(p - q - p * min)),
      minus2(k(p), z.clone()),
    ),
    1 if min == 1 && q == 0 => {
      let r = by("Together", minus2(int(1), times2(z.clone(), k(-p))))?;
      let sum = logarithm_sum(&r, INNER, first)?;
      return eval(&neg(times2(series.scale.clone(), sum)));
    }
    _ => return None,
  };
  let sum = infinite_sum(&eval(&summand)?, INNER, &int(first))?;
  eval(&times2(series.scale.clone(), sum))
}

// ---- recurrences and orthogonal polynomials ------------------------------

/// The generating function of one sequence, from the index 0 on, a polynomial
/// of the index as a further factor.
fn sequence_series(series: &Series, var: &str, waves: Waves) -> Option<Expr> {
  let mut coefficients: Option<Expr> = None;
  let mut others = Vec::new();
  for (factor, power) in &series.rest {
    if *power > 0
      && crate::functions::polynomial_ast::is_polynomial(factor, var)
    {
      let factor = pow(factor.clone(), int(*power));
      coefficients = Some(match coefficients {
        Some(c) => times2(c, factor),
        None => factor,
      });
    } else {
      others.push((factor.clone(), *power));
    }
  }
  let mut series = Series {
    scale: series.scale.clone(),
    base: series.base.clone(),
    rest: others,
  };
  let exponential = series.take_inverse_factorial(var);
  let [(factor, 1)] = &series.rest[..] else {
    return None;
  };
  let z = &series.base;
  let generating =
    |z: &Expr| sequence_function(factor, var, z, exponential, waves);
  if !inside(z, sequence_radius(factor, var, exponential)?) {
    return None;
  }
  let sum = match coefficients {
    None => generating(z)?,
    Some(p) => {
      let coefficients = polynomial(&eval(&p)?, var)?;
      with_polynomial(&coefficients, z, generating)?
    }
  };
  eval(&times2(series.scale.clone(), sum))
}

fn sequence_radius(factor: &Expr, var: &str, exponential: bool) -> Option<f64> {
  let Expr::FunctionCall { name, args } = factor else {
    return None;
  };
  Some(match name.as_str() {
    "Fibonacci" | "LucasL" if args.len() == 1 && !exponential => {
      let (p, _) = linear(&args[0], var)?;
      let p = as_int(&p).filter(|p| (1..=20).contains(p))?;
      let golden = f64::midpoint(1.0, 5f64.sqrt());
      golden.powi(-(p as i32))
    }
    // `F_n(c)` grows like the larger root of `t^2 = c t + 1`.
    "Fibonacci" | "LucasL"
      if args.len() == 2 && !exponential && is_var(&args[0], var) =>
    {
      let c = crate::functions::math_ast::try_eval_to_f64(&args[1])?.abs();
      2.0 / (c + c.hypot(2.0))
    }
    "BernoulliB" if exponential => std::f64::consts::TAU,
    "HermiteH" if exponential => f64::INFINITY,
    "CatalanNumber" if !exponential => 0.25,
    "HarmonicNumber" | "LegendreP" | "ChebyshevT" | "ChebyshevU"
    | "LaguerreL"
      if !exponential =>
    {
      1.0
    }
    _ => return None,
  })
}

fn sequence_function(
  factor: &Expr,
  var: &str,
  z: &Expr,
  exponential: bool,
  waves: Waves,
) -> Option<Expr> {
  let Expr::FunctionCall { name, args } = factor else {
    return None;
  };
  let z = || z.clone();
  let square = || pow(z(), int(2));
  if let ("Fibonacci" | "LucasL", [_, c]) = (name.as_str(), &args[..]) {
    if matches!(c, Expr::FunctionCall { name, .. } if name == "Rational") {
      let numerator = if name == "Fibonacci" {
        neg(z())
      } else {
        plus2(int(-2), times2(c.clone(), z()))
      };
      return by(
        "Together",
        div2(
          numerator,
          plus(vec![int(-1), times2(c.clone(), z()), square()]),
        ),
      );
    }
    return eval(&if name == "Fibonacci" {
      neg(div2(
        z(),
        plus(vec![int(-1), times2(c.clone(), z()), square()]),
      ))
    } else {
      div2(
        plus2(int(-2), times2(c.clone(), z())),
        plus2(int(-1), times2(z(), plus2(c.clone(), z()))),
      )
    });
  }
  if name == "Fibonacci" || name == "LucasL" {
    // F(p k + q): the recurrence x^2 = L_p x - (-1)^p
    let (p, q) = linear(&args[0], var)?;
    let (p, q) = (as_int(&p)?, as_int(&q)?);
    let of = |head: &str, n: i128| eval(&call1(head, int(n)));
    let (first, second) = (of(name, q)?, of(name, p + q)?);
    let lucas = of("LucasL", p)?;
    let sign = int(if p % 2 == 0 { 1 } else { -1 });
    return by(
      "Together",
      div2(
        plus2(
          first.clone(),
          times2(z(), minus2(second, times2(lucas.clone(), first))),
        ),
        plus(vec![
          int(1),
          neg(times2(lucas, z())),
          times2(sign, square()),
        ]),
      ),
    );
  }
  let index = args.first().filter(|a| is_var(a, var))?;
  debug_assert!(is_var(index, var));
  let wave_square = |x: &Expr| {
    plus(vec![int(1), square(), times(vec![int(-2), z(), x.clone()])])
  };
  let less_one = || minus2(int(1), z());
  let form = match (name.as_str(), &args[1..], exponential) {
    // 2/(1 + Sqrt[1 - 4 z]), rationalized for a number
    ("CatalanNumber", [], false) => {
      let root = make_sqrt(eval(&minus2(int(1), times2(int(4), z())))?);
      if try_eval_to_f64(&z()).is_some() {
        by(
          "Together",
          by("Expand", div2(minus2(int(1), root), times2(int(2), z())))?,
        )?
      } else {
        div2(int(2), plus2(int(1), root))
      }
    }
    ("HarmonicNumber", [], false) => {
      div2(call1("Log", less_one()), plus2(int(-1), z()))
    }
    ("HarmonicNumber", [r], false) => {
      div2(call("PolyLog", vec![r.clone(), z()]), less_one())
    }
    ("LegendreP", [x], false) => pow(wave_square(x), ratio(-1, 2)),
    ("ChebyshevU", [x], false) => pow(wave_square(x), int(-1)),
    ("ChebyshevT", [x], false) => {
      div2(minus2(int(1), times2(z(), x.clone())), wave_square(x))
    }
    ("LaguerreL", [x], false) if waves == Waves::Exponential => {
      let inverse = pow(z(), int(-1));
      times2(
        pow(
          const_expr("E"),
          div2(x.clone(), minus2(int(1), inverse.clone())),
        ),
        pow(times2(plus2(int(-1), inverse), z()), int(-1)),
      )
    }
    ("LaguerreL", [x], false) => div2(
      pow(
        const_expr("E"),
        div2(times2(z(), x.clone()), plus2(int(-1), z())),
      ),
      less_one(),
    ),
    ("HermiteH", [x], true) => pow(
      const_expr("E"),
      minus2(times(vec![int(2), z(), x.clone()]), square()),
    ),
    ("BernoulliB", [], true) => {
      div2(z(), plus2(int(-1), pow(const_expr("E"), z())))
    }
    _ => return None,
  };
  eval(&form)
}

// ---- waves ---------------------------------------------------------------

/// The one factor `Cos[a n + b]` or `Sin[a n + b]`.
fn wave_of(series: &Series, var: &str) -> Option<(bool, Expr, Expr)> {
  let [(factor, 1)] = &series.rest[..] else {
    return None;
  };
  let (cosine, argument) = match Series::call_at(factor, "Cos") {
    Some(argument) => (true, argument),
    None => (false, Series::call_at(factor, "Sin")?),
  };
  let (a, b) = linear(&argument, var)?;
  Some((cosine, a, b))
}

/// `Σ_{n≥0} z^n Cos[a n + b]`, over `n!` too.
fn wave_series(series: &Series, var: &str, waves: Waves) -> Option<Expr> {
  let mut series = Series {
    scale: series.scale.clone(),
    base: series.base.clone(),
    rest: series.rest.clone(),
  };
  let exponential = series.take_inverse_factorial(var);
  let (cosine, a, b) = wave_of(&series, var)?;
  let z = || series.base.clone();
  let head = if cosine { "Cos" } else { "Sin" };
  let sum = if exponential {
    // The part of E^(z E^(I a) + I b)
    times2(
      pow(const_expr("E"), times2(z(), call1("Cos", a.clone()))),
      call1(head, plus2(times2(z(), call1("Sin", a)), b)),
    )
  } else if !inside(&series.base, 1.0) {
    return None;
  } else if waves == Waves::Real
    || (try_eval_to_f64(&series.base).is_some()
      && try_eval_to_f64(&a).is_some()
      && try_eval_to_f64(&b).is_some())
  {
    let turned = call1(head, minus2(b.clone(), a.clone()));
    by(
      "Together",
      div2(
        minus2(call1(head, b), times2(z(), turned)),
        plus(vec![
          int(1),
          pow(z(), int(2)),
          times(vec![int(-2), z(), call1("Cos", a)]),
        ]),
      ),
    )?
  } else {
    let turn =
      |e: &Expr| eval(&pow(const_expr("E"), times2(id_expr("I"), e.clone())));
    let e = turn(&a)?;
    if is_int(&b, 0) {
      // Over (E^(I a) - z) (E^(I a) z - 1), both without fractions
      let (p, q) = expr_to_rational(&z())
        .map_or_else(|| (z(), int(1)), |(p, q)| (int(p), int(q)));
      let square = by("Expand", pow(e.clone(), int(2)))?;
      let numerator = if cosine {
        plus(vec![
          times(vec![int(-2), q.clone(), e.clone()]),
          p.clone(),
          times2(p.clone(), square),
        ])
      } else {
        times(vec![id_expr("I"), p.clone(), plus2(int(-1), square)])
      };
      let first = minus2(times2(q.clone(), e.clone()), p.clone());
      let second = plus2(neg(q.clone()), times2(p, e));
      div2(times2(q, numerator), times(vec![int(2), first, second]))
    } else {
      let part = |sign: i128| {
        Some(div2(
          pow(turn(&b)?, int(sign)),
          minus2(int(1), times2(z(), pow(e.clone(), int(sign)))),
        ))
      };
      let (up, down) = (part(1), part(-1));
      let whole = if cosine {
        div2(plus2(up?, down?), int(2))
      } else {
        times(vec![ratio(-1, 2), id_expr("I"), minus2(up?, down?)])
      };
      by("Together", whole)?
    }
  };
  eval(&times2(series.scale.clone(), sum))
}

/// `Σ_{n≥1} z^n Cos[a n]/n = -Re Log[1 - z E^(I a)]`
fn wave_logarithm(series: &Series, var: &str, min: i128) -> Option<Expr> {
  let (s, others) = index_power(series, var)?;
  if min != 1
    || !is_int(&s, 1)
    || !inside(&series.base, 1.0)
    || is_int(&series.base, 1)
  {
    return None;
  }
  let waves = Series {
    scale: series.scale.clone(),
    base: series.base.clone(),
    rest: others,
  };
  let (cosine, a, b) = wave_of(&waves, var)?;
  if !is_int(&b, 0) {
    return None;
  }
  let part = |sign: i128| {
    let turn = pow(
      const_expr("E"),
      times(vec![int(sign), id_expr("I"), a.clone()]),
    );
    let inner = eval(&minus2(int(1), times2(series.base.clone(), turn)))?;
    Some(call1("Log", by("Together", inner)?))
  };
  let sum = if cosine {
    times2(ratio(-1, 2), plus2(part(-1)?, part(1)?))
  } else {
    times(vec![
      ratio(-1, 2),
      id_expr("I"),
      minus2(part(-1)?, part(1)?),
    ])
  };
  by("Together", times2(series.scale.clone(), sum))
}

// ---- rational terms ------------------------------------------------------

/// `Σ_{k≥0} z^k/(k + a)^s`
fn lerch(z: &Expr, s: &Expr, a: &Expr) -> Option<Expr> {
  let order = as_int(s);
  let place = expr_to_rational(a);
  if place.is_some_and(|(p, _)| p <= 0 || p > 1000) {
    return None;
  }
  // From an earlier place on, `steps` terms are taken off.
  let from = |whole: Expr, first: Expr, steps: i128| {
    let mut terms = vec![whole];
    for j in 0..steps {
      terms.push(neg(times2(
        pow(z.clone(), int(j)),
        pow(plus2(first.clone(), int(j)), neg(s.clone())),
      )));
    }
    div2(plus(terms), pow(z.clone(), int(steps)))
  };
  Some(match (order, place) {
    (_, Some((m, 1))) => {
      let whole = if order == Some(1) {
        neg(call1("Log", minus2(int(1), z.clone())))
      } else {
        call("PolyLog", vec![s.clone(), z.clone()])
      };
      from(div2(whole, z.clone()), int(1), m - 1)
    }
    (Some(1), Some((p, 2))) => {
      let w = root(z, 2)?;
      let whole = div2(times2(int(2), call1("ArcTanh", w.clone())), w);
      from(whole, ratio(1, 2), p / 2)
    }
    (Some(1), Some(_)) => div2(
      call(
        "Hypergeometric2F1",
        vec![
          a.clone(),
          int(1),
          eval(&plus2(int(1), a.clone()))?,
          z.clone(),
        ],
      ),
      a.clone(),
    ),
    (_, Some(_)) => call("LerchPhi", vec![z.clone(), s.clone(), a.clone()]),
    (_, None) => call("HurwitzLerchPhi", vec![z.clone(), s.clone(), a.clone()]),
  })
}

/// `Σ_{k≥0} z^k/(k! (k + a))`; for `a = 0` from 1 on.
fn exponential_pole(z: &Expr, a: &Expr) -> Option<Expr> {
  let exp = |e: Expr| pow(const_expr("E"), e);
  Some(match expr_to_rational(a) {
    Some((0, _)) => match try_eval_to_f64(z) {
      Some(_) => plus(vec![
        neg(id_expr("EulerGamma")),
        call1("ExpIntegralEi", z.clone()),
        neg(call1("Log", call1("Abs", z.clone()))),
      ]),
      None => plus(vec![
        neg(id_expr("EulerGamma")),
        neg(call("Gamma", vec![int(0), neg(z.clone())])),
        neg(call1("Log", neg(z.clone()))),
      ]),
    },
    // The integral of t^(m - 1) E^(z t) over the unit interval
    Some((m, 1)) if (1..=20).contains(&m) => {
      let factorial = (1..m).product::<i128>();
      let mut head = Vec::new();
      let mut term = int(1);
      for j in 0..m {
        if j > 0 {
          term = eval(&div2(times2(term, neg(z.clone())), int(j)))?;
        }
        head.push(term.clone());
      }
      let head = by("Expand", neg(plus(head)))?;
      let whole = plus2(int(1), times2(exp(z.clone()), head));
      div2(times2(int(factorial), whole), pow(neg(z.clone()), int(m)))
    }
    Some((1, 2)) => {
      let w = root(z, 2)?;
      div2(
        times2(make_sqrt(const_expr("Pi")), call1("Erfi", w.clone())),
        w,
      )
    }
    None => div2(
      call("Gamma", vec![a.clone(), int(0), neg(z.clone())]),
      pow(neg(z.clone()), a.clone()),
    ),
    _ => return None,
  })
}

/// `Σ_{n≥min} R(n) z^n` and `Σ R(n) z^n/n!` for a rational `R`.
fn rational_series(series: &Series, var: &str, min: i128) -> Option<Expr> {
  let mut factorials = 0;
  let mut factors = Vec::new();
  for (factor, power) in &series.rest {
    if let Some(argument) = Series::call_at(factor, "Factorial") {
      let (slope, offset) = linear(&argument, var)?;
      let offset = as_int(&offset).filter(|b| (0..=6).contains(b))?;
      if !is_int(&slope, 1) || *power != -1 || factorials > 0 {
        return None;
      }
      factorials += 1;
      // (n + b)! = (n + 1) … (n + b) n!
      for j in 1..=offset {
        factors.push(pow(plus2(id_expr(var), int(j)), int(-1)));
      }
      continue;
    }
    factors.push(pow(factor.clone(), int(*power)));
  }
  let z = &series.base;
  if factorials == 0 {
    if !inside(z, 1.0) || is_int(z, 1) || is_int(z, -1) {
      return None;
    }
    // One power of no integer order: x^n/(n + a)^s
    if let [(factor, 1)] = &series.rest[..]
      && let Some((b, e)) = as_power(factor)
      && is_constant_wrt(&e, var)
      && as_int(&e).is_none()
    {
      let (slope, offset) = linear(&b, var)?;
      let place = eval(&plus2(int(min), div2(offset, slope.clone())))?;
      let sum = lerch(z, &eval(&neg(e.clone()))?, &place)?;
      return eval(&times(vec![
        series.scale.clone(),
        pow(slope, e),
        pow(z.clone(), int(min)),
        sum,
      ]));
    }
  }
  let r = eval(&times(factors))?;
  // The geometric index counts from 0, the one under a factorial stays.
  let first = if factorials == 0 { min } else { 0 };
  let r = at(&r, var, &plus2(id_expr(var), int(first)))?;
  let fractions = PartialFractions::of(&r, var)?;
  if fractions.poles.is_empty() {
    return None;
  }
  let mut terms = Vec::new();
  if !is_int(&fractions.polynomial, 0) {
    let coefficients = polynomial(&fractions.polynomial, var)
      .unwrap_or_else(|| vec![fractions.polynomial.clone()]);
    let whole = |z: &Expr| {
      eval(&if factorials == 0 {
        pow(minus2(int(1), z.clone()), int(-1))
      } else {
        pow(const_expr("E"), z.clone())
      })
    };
    terms.push(with_polynomial(&coefficients, z, whole)?);
    if factorials > 0 {
      for k in 0..min {
        terms.push(neg(div2(
          times2(
            at(&fractions.polynomial, var, &int(k))?,
            pow(z.clone(), int(k)),
          ),
          call1("Factorial", int(k)),
        )));
      }
    }
  }
  for pole in &fractions.poles {
    let sum = if factorials == 0 {
      lerch(z, &int(pole.order), &pole.shift)?
    } else {
      if pole.order != 1 {
        return None;
      }
      let own = as_int(&pole.shift) == Some(0);
      if own && min < 1 {
        return None;
      }
      let mut parts = vec![exponential_pole(z, &pole.shift)?];
      for k in i128::from(own)..min {
        parts.push(neg(div2(
          pow(z.clone(), int(k)),
          times2(
            call1("Factorial", int(k)),
            plus2(int(k), pole.shift.clone()),
          ),
        )));
      }
      plus(parts)
    };
    terms.push(times2(pole.residue.clone(), sum));
  }
  let power = pow(z.clone(), int(first));
  let sum = eval(&times(vec![series.scale.clone(), power, plus(terms)]))?;
  if fractions.poles.len() == 1 && !expr_contains_head(&sum, "Plus") {
    return Some(sum);
  }
  by("Together", sum)
}

// ---- hypergeometric terms ------------------------------------------------

/// The ratio of a term to the one before: `z Π (n + top)/Π (n + bottom)`.
#[derive(Default)]
struct Ratio {
  scale: Vec<Expr>,
  top: Vec<Expr>,
  bottom: Vec<Expr>,
}

impl Ratio {
  /// Multiply by the ratio of `(argument)!^power`.
  fn factorial(
    &mut self,
    argument: &Expr,
    power: i128,
    var: &str,
  ) -> Option<()> {
    if is_constant_wrt(argument, var) {
      return Some(());
    }
    let (slope, offset) = linear(argument, var)?;
    let slope = as_int(&slope).filter(|a| (1..=6).contains(&a.abs()))?;
    let mut places = Vec::new();
    for j in 0..slope.abs() {
      // (a n + b + 1) … (a n + b + a), or over (b - m n) … (b - m n - m + 1)
      let shift = if slope > 0 { j + 1 } else { -j };
      places.push(eval(&div2(plus2(offset.clone(), int(shift)), int(slope)))?);
    }
    self.scale.push(pow(int(slope), int(slope * power)));
    let over = (power > 0) == (slope > 0);
    for _ in 0..power.abs() {
      if over {
        &mut self.top
      } else {
        &mut self.bottom
      }
      .extend(places.iter().cloned());
    }
    Some(())
  }

  fn factor(&mut self, factor: &Expr, power: i128, var: &str) -> Option<()> {
    if let Expr::FunctionCall { name, args } = factor {
      match (name.as_str(), &args[..]) {
        ("Factorial", [u]) => return self.factorial(u, power, var),
        ("Gamma", [u]) => {
          return self.factorial(
            &eval(&plus2(int(-1), u.clone()))?,
            power,
            var,
          );
        }
        ("Binomial", [u, v]) => {
          self.factorial(u, power, var)?;
          self.factorial(v, -power, var)?;
          let rest = eval(&minus2(u.clone(), v.clone()))?;
          return self.factorial(&rest, -power, var);
        }
        ("Pochhammer", [a, v]) => {
          let end = eval(&plus(vec![int(-1), a.clone(), v.clone()]))?;
          self.factorial(&end, power, var)?;
          let start = eval(&plus2(int(-1), a.clone()))?;
          return self.factorial(&start, -power, var);
        }
        ("CatalanNumber", [v]) => {
          // (2 v)!/(v! (v + 1)!)
          self.factorial(&eval(&times2(int(2), v.clone()))?, power, var)?;
          self.factorial(v, -power, var)?;
          return self.factorial(
            &eval(&plus2(int(1), v.clone()))?,
            -power,
            var,
          );
        }
        ("Factorial2", [u]) => {
          let (slope, offset) = linear(u, var)?;
          let slope =
            as_int(&slope).filter(|a| (2..=6).contains(a) && a % 2 == 0)?;
          self.scale.push(pow(int(slope), int(slope / 2 * power)));
          for j in 1..=slope / 2 {
            let place =
              eval(&div2(plus2(offset.clone(), int(2 * j)), int(slope)))?;
            for _ in 0..power.abs() {
              if power > 0 {
                &mut self.top
              } else {
                &mut self.bottom
              }
              .push(place.clone());
            }
          }
          return Some(());
        }
        _ => {}
      }
    }
    let factored = by("Factor", factor.clone())?;
    for part in collect_multiplicative_factors(&factored) {
      if is_constant_wrt(&part, var) {
        continue;
      }
      let (b, e) = as_power(&part).unwrap_or((part, int(1)));
      let e = as_int(&e)? * power;
      let (slope, offset) = linear(&b, var)?;
      let place = eval(&div2(offset, slope))?;
      let next = eval(&plus2(int(1), place.clone()))?;
      let (over, under) = if e > 0 { (next, place) } else { (place, next) };
      for _ in 0..e.abs() {
        self.top.push(over.clone());
        self.bottom.push(under.clone());
      }
    }
    Some(())
  }

  /// Cancel equal places and count the index from `start`.
  fn reduced(&self, start: i128) -> Option<(Vec<Expr>, Vec<Expr>)> {
    let mut bottom = self.bottom.clone();
    let mut top = Vec::new();
    for a in &self.top {
      let equal = bottom.iter().position(|b| {
        by("Together", minus2(a.clone(), b.clone()))
          .is_some_and(|gap| is_int(&gap, 0))
      });
      match equal {
        Some(i) => {
          bottom.remove(i);
        }
        None => top.push(a.clone()),
      }
    }
    let shifted = |places: Vec<Expr>| -> Option<Vec<Expr>> {
      places
        .into_iter()
        .map(|p| eval(&plus2(p, int(start))))
        .collect()
    };
    let (mut top, mut bottom) = (shifted(top)?, shifted(bottom)?);
    // The k! of the series is one of the places below.
    match bottom.iter().position(|b| is_int(b, 1)) {
      Some(i) => {
        bottom.remove(i);
      }
      None => top.push(int(1)),
    }
    top.sort_by(compare_places);
    bottom.sort_by(compare_places);
    Some((top, bottom))
  }
}

fn compare_places(a: &Expr, b: &Expr) -> std::cmp::Ordering {
  match (try_eval_to_f64(a), try_eval_to_f64(b)) {
    (Some(a), Some(b)) => a.total_cmp(&b),
    (Some(_), None) => std::cmp::Ordering::Less,
    (None, Some(_)) => std::cmp::Ordering::Greater,
    (None, None) => std::cmp::Ordering::Equal,
  }
}

fn hypergeometric_series(
  series: &Series,
  f: &Expr,
  var: &str,
  min: i128,
) -> Option<Expr> {
  const MAX_ZEROS: i128 = 6;
  let mut ratio = Ratio::default();
  for (factor, power) in &series.rest {
    if power.abs() > 6 {
      return None;
    }
    ratio.factor(factor, *power, var)?;
  }
  let z = eval(&times2(series.base.clone(), times(ratio.scale.clone())))?;
  let finite = |n: i128| {
    at(f, var, &int(n)).is_some_and(|term| !is_nonfinite_result(&term))
  };
  let from = if (0..min).all(finite) { 0 } else { min };
  let mut start = from;
  let mut first = at(f, var, &int(start))?;
  while is_int(&first, 0) {
    start += 1;
    if start > from + MAX_ZEROS {
      return None;
    }
    first = at(f, var, &int(start))?;
  }
  if is_nonfinite_result(&first) {
    return None;
  }
  let (top, bottom) = ratio.reduced(start)?;
  let ends = |place: &Expr| as_int(place).is_some_and(|p| p <= 0);
  if top.iter().chain(&bottom).any(ends) || !converges(&top, &bottom, &z) {
    return None;
  }
  let sum = closed_form(&top, &bottom, &z)
    .or_else(|| general_form(&top, &bottom, &z))?;
  let sum = by("Together", eval(&times2(first, sum))?)?;
  without_head(sum, f, var, from, min)
}

fn converges(top: &[Expr], bottom: &[Expr], z: &Expr) -> bool {
  if top.len() != bottom.len() + 1 {
    return top.len() <= bottom.len();
  }
  if inside(z, 1.0) {
    return true;
  }
  // On the unit circle by the excess of the parameters
  let excess = minus2(plus(bottom.to_vec()), plus(top.to_vec()));
  let excess = eval(&excess).and_then(|e| try_eval_to_f64(&e));
  match (as_int(z), excess) {
    (Some(1), Some(excess)) => excess > 0.0,
    (Some(-1), Some(excess)) => excess > -1.0,
    // 2^a is the sum of the binomials of a symbolic a.
    (Some(1 | -1), None) => true,
    _ => false,
  }
}

/// The value `pFq[top, bottom, z]` with exact arguments evaluates to by
/// itself.
pub(crate) fn elementary_hypergeometric(
  top: &[Expr],
  bottom: &[Expr],
  z: &Expr,
) -> Option<Expr> {
  if top
    .iter()
    .chain(bottom)
    .any(|place| expr_to_rational(place).is_none())
    || contains_inexact_real(z)
    || !converges(top, bottom, z)
  {
    return None;
  }
  let sorted = |places: &[Expr]| {
    let mut places = places.to_vec();
    places.sort_by(compare_places);
    places
  };
  let (top, bottom) = (sorted(top), sorted(bottom));
  crate::quietly(|| {
    let form = table_form(&top, &bottom, z)?;
    if expr_to_rational(z).is_some() && bottom.len() < top.len() {
      return by("Together", form);
    }
    Some(form)
  })
}

/// Elementary and classical values of `pFq[top, bottom, z]`.
fn closed_form(top: &[Expr], bottom: &[Expr], z: &Expr) -> Option<Expr> {
  match (top, bottom) {
    ([], []) => return Some(pow(const_expr("E"), z.clone())),
    ([a], []) => {
      let gap = eval(&minus2(int(1), z.clone()))?;
      return eval(&pow(gap, neg(a.clone())));
    }
    _ => {}
  }
  if let Some(form) = table_form(top, bottom, z) {
    return Some(form);
  }
  let w = || root(z, 2);
  if let ([], [b]) = (top, bottom)
    && expr_to_rational(b).is_none_or(|(_, q)| q == 1)
  {
    // b = m + 1: m! z^(-m/2) BesselI[m, 2 Sqrt[z]]
    let m = eval(&plus2(int(-1), b.clone()))?;
    let (head, w) = if is_negative(z) {
      ("BesselJ", root(&eval(&neg(z.clone()))?, 2)?)
    } else {
      ("BesselI", w()?)
    };
    return eval(&times(vec![
      call1("Factorial", m.clone()),
      pow(w.clone(), neg(m.clone())),
      call(head, vec![m, times2(int(2), w)]),
    ]));
  }
  if let ([a, b], [c]) = (top, bottom)
    && is_int(z, 1)
  {
    // Gauss
    let gamma = |e: Expr| Some(call1("Gamma", eval(&e)?));
    let less = |e: &Expr| minus2(c.clone(), e.clone());
    return eval(&div2(
      times2(gamma(c.clone())?, gamma(minus2(less(a), b.clone()))?),
      times2(gamma(less(a))?, gamma(less(b))?),
    ));
  }
  contiguous_form(top, bottom, z)
}

/// The forms of `closed_form` for rational parameters in order.
fn table_form(top: &[Expr], bottom: &[Expr], z: &Expr) -> Option<Expr> {
  const HALF: (i128, i128) = (1, 2);
  const ONE: (i128, i128) = (1, 1);
  const TWO: (i128, i128) = (2, 1);
  const THREE_HALVES: (i128, i128) = (3, 2);
  let exp = |e: Expr| pow(const_expr("E"), e);
  let less_one = || minus2(int(1), z.clone());
  // Sqrt[1 - x/4] is Sqrt[4 - x]/2.
  let root_less = || root(&by("Together", less_one())?, 2);
  let places = |places: &[Expr]| -> Option<Vec<(i128, i128)>> {
    places.iter().map(expr_to_rational).collect()
  };
  let w = || root(z, 2);
  let root_pi = || make_sqrt(const_expr("Pi"));
  if let (Some(above), Some(below)) = (places(top), places(bottom)) {
    let form = match (&above[..], &below[..]) {
      ([], &[HALF]) => Some(call1("Cosh", times2(int(2), w()?))),
      ([], &[THREE_HALVES]) => {
        let twice = times2(int(2), w()?);
        Some(div2(call1("Sinh", twice.clone()), twice))
      }
      (&[ONE], &[THREE_HALVES]) => Some(div2(
        times(vec![root_pi(), exp(z.clone()), call1("Erf", w()?)]),
        times2(int(2), w()?),
      )),
      (&[ONE], &[HALF]) => Some(plus2(
        int(1),
        times(vec![root_pi(), w()?, exp(z.clone()), call1("Erf", w()?)]),
      )),
      (&[HALF, ONE], &[THREE_HALVES]) => {
        Some(div2(call1("ArcTanh", w()?), w()?))
      }
      (&[ONE, ONE], &[TWO]) => {
        Some(neg(div2(call1("Log", less_one()), z.clone())))
      }
      (&[HALF, HALF], &[THREE_HALVES]) => {
        Some(div2(call1("ArcSin", w()?), w()?))
      }
      (&[ONE, ONE], &[THREE_HALVES]) => {
        Some(div2(call1("ArcSin", w()?), times2(w()?, root_less()?)))
      }
      (&[ONE, ONE], &[HALF]) => {
        let part = div2(times2(w()?, call1("ArcSin", w()?)), root_less()?);
        Some(neg(div2(plus2(int(1), part), plus2(int(-1), z.clone()))))
      }
      (&[HALF, ONE], &[TWO]) => Some(div2(
        times2(int(-2), plus2(int(-1), root_less()?)),
        z.clone(),
      )),
      (&[HALF, HALF], &[ONE]) => Some(div2(
        times2(int(2), call1("EllipticK", z.clone())),
        const_expr("Pi"),
      )),
      (&[ONE, ONE, ONE], &[THREE_HALVES, TWO]) => {
        Some(div2(pow(call1("ArcSin", w()?), int(2)), z.clone()))
      }
      (&[(-1, 2), HALF], &[ONE]) => Some(div2(
        times2(int(2), call1("EllipticE", z.clone())),
        const_expr("Pi"),
      )),
      (&[HALF], &[THREE_HALVES]) => Some(div2(
        times2(root_pi(), call1("Erfi", w()?)),
        times2(int(2), w()?),
      )),
      (&[HALF], &[THREE_HALVES, THREE_HALVES]) => {
        let twice = times2(int(2), w()?);
        Some(div2(call1("SinhIntegral", twice.clone()), twice))
      }
      (&[ONE, ONE], &[TWO, TWO]) => {
        Some(div2(exponential_pole(z, &int(0))?, z.clone()))
      }
      ([ONE, ONE, ONE, ..], [TWO, TWO, ..])
        if above.len() == below.len() + 1
          && above.iter().all(|a| *a == ONE)
          && below.iter().all(|b| *b == TWO) =>
      {
        Some(div2(
          call("PolyLog", vec![int(below.len() as i128), z.clone()]),
          z.clone(),
        ))
      }
      ([], _) => exponential_section(&below, z),
      _ => None,
    };
    return eval(&form?);
  }
  None
}

/// `(b + m)_k/(b)_k` is a polynomial of the index: a place above that is a
/// positive integer past one below goes over to `z d/dz`.
fn contiguous_form(top: &[Expr], bottom: &[Expr], z: &Expr) -> Option<Expr> {
  const MAX_GAP: i128 = 4;
  for (i, a) in top.iter().enumerate() {
    let below = bottom.iter().map(Some).chain([None]);
    for (j, b) in below.enumerate() {
      let place = b.cloned().unwrap_or_else(|| int(1));
      let gap = by("Together", minus2(a.clone(), place.clone()));
      let Some(gap) = gap
        .and_then(|gap| as_int(&gap))
        .filter(|gap| (1..=MAX_GAP).contains(gap))
      else {
        continue;
      };
      let (mut top, mut bottom) = (top.to_vec(), bottom.to_vec());
      if b.is_some() {
        top.remove(i);
        bottom.remove(j);
      } else {
        // The k! of the series stays, against a 1 above.
        top[i] = int(1);
      }
      top.sort_by(compare_places);
      let index = id_expr(FORMAL);
      let steps = |from: &Expr| {
        times(
          (0..gap)
            .map(|r| plus2(from.clone(), int(r)))
            .collect::<Vec<_>>(),
        )
      };
      let shifted = plus2(index, place.clone());
      let p = by("Expand", div2(steps(&shifted), steps(&place)))?;
      let coefficients = polynomial(&p, FORMAL)?;
      if let Some(form) =
        with_polynomial(&coefficients, z, |z| closed_form(&top, &bottom, z))
      {
        return Some(form);
      }
    }
  }
  None
}

/// `Σ_k r^(m k + j)/(m k + j)!` for `m = 3, 4`, as `0F(m-1)`.
fn exponential_section(below: &[(i128, i128)], z: &Expr) -> Option<Expr> {
  let negative = is_negative(z);
  let size = if negative { neg(z.clone()) } else { z.clone() };
  let exp = |e: Expr| pow(const_expr("E"), e);
  let (m, j, sum, r) = match below {
    [(1, 3), (2, 3)] | [(2, 3), (4, 3)] | [(4, 3), (5, 3)] => {
      let j = match below[0] {
        (1, 3) => 0,
        (2, 3) => 1,
        _ => 2,
      };
      let r = root(&eval(&times2(int(27), size))?, 3)?;
      let r = if negative { eval(&neg(r))? } else { r };
      let turn = minus2(
        times(vec![ratio(1, 2), make_sqrt(int(3)), r.clone()]),
        times2(ratio(2 * j, 3), const_expr("Pi")),
      );
      let sum = plus2(
        exp(r.clone()),
        times(vec![
          int(2),
          exp(times2(ratio(-1, 2), r.clone())),
          call1("Cos", eval(&turn)?),
        ]),
      );
      (3, j, sum, r)
    }
    [_, _, _] => {
      let j = match below {
        [(1, 4), (1, 2), (3, 4)] => 0,
        [(1, 2), (3, 4), (5, 4)] => 1,
        [(3, 4), (5, 4), (3, 2)] => 2,
        [(5, 4), (3, 2), (7, 4)] => 3,
        _ => return None,
      };
      let r = root(&eval(&times2(int(256), size))?, 4)?;
      if negative {
        if j > 0 {
          return None;
        }
        let part = div2(r, make_sqrt(int(2)));
        return Some(times2(call1("Cos", part.clone()), call1("Cosh", part)));
      }
      let (circular, hyperbolic) = if j % 2 == 0 {
        ("Cos", "Cosh")
      } else {
        ("Sin", "Sinh")
      };
      let sum = times2(
        int(2),
        plus2(
          times2(int(if j < 2 { 1 } else { -1 }), call1(circular, r.clone())),
          call1(hyperbolic, r.clone()),
        ),
      );
      (4, j, sum, r)
    }
    _ => return None,
  };
  Some(div2(
    times2(int((1..=j).product()), sum),
    times2(int(m), pow(r, int(j))),
  ))
}

/// The hypergeometric function itself.
fn general_form(top: &[Expr], bottom: &[Expr], z: &Expr) -> Option<Expr> {
  let (head, args) = match (top, bottom) {
    ([], [b]) => ("Hypergeometric0F1", vec![b.clone(), z.clone()]),
    ([a], [b]) => ("Hypergeometric1F1", vec![a.clone(), b.clone(), z.clone()]),
    ([a, b], [c]) => (
      "Hypergeometric2F1",
      vec![a.clone(), b.clone(), c.clone(), z.clone()],
    ),
    _ => (
      "HypergeometricPFQ",
      vec![
        Expr::List(top.to_vec().into()),
        Expr::List(bottom.to_vec().into()),
        z.clone(),
      ],
    ),
  };
  eval(&call(head, args))
}
