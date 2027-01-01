//! Definite integrals of powers, logarithms and exponentials.
//!
//! An integrand on `(0, 1)` made of powers and `Log[x]`, and one on the
//! half-line made of powers, exponentials and waves, are the same thing by
//! `x = E^-y`. Without a denominator in the exponential the integral is a
//! sum of (regularized) gamma functions; with one it is expanded in a
//! geometric series and summed.

use crate::functions::assumed_sign::{AssumedSigns, mentions_imaginary_unit};
use crate::functions::calculus_ast::{is_constant_wrt, is_infinity};
use crate::functions::dsolve_tools::{
  coefficients, ev, eval, exponential, is_zero, mentions_head, simplify,
  together,
};
use crate::functions::math_ast::{expr_to_rational, make_rational};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
};
use crate::functions::symbolic_sums::{as_int, as_power, infinite_sum, linear};
use crate::helpers::*;
use crate::syntax::{Expr, map_children, substitute_variable};

/// The highest power brought up to complete a denominator to `1 -+ t^m`.
const MAX_PERIOD: i128 = 12;
/// The highest power of a variable or logarithm handled.
const MAX_POWER: i128 = 12;

/// The variable of the half-line, `E^-y` and the index of a series.
const Y: &str = "Integrate`y";
const T: &str = "Integrate`t";
const K: &str = "Integrate`k";

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn expanded(e: Expr) -> Expr {
  ev("Expand", vec![e])
}

fn unary<'a>(e: &'a Expr, head: &str) -> Option<&'a Expr> {
  match e {
    Expr::FunctionCall { name, args } if name == head && args.len() == 1 => {
      Some(&args[0])
    }
    _ => None,
  }
}

fn is_var(e: &Expr, var: &str) -> bool {
  matches!(e, Expr::Identifier(v) if v == var)
}

fn is_e(e: &Expr) -> bool {
  matches!(e, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
}

/// The integral of `f` over `(0, 1)` or `(0, Infinity)`, `None` for one of
/// another kind.
pub(crate) fn series_integral(
  f: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  if !is_zero(lo)
    || is_constant_wrt(f, var)
    || crate::syntax::contains_inexact(f)
    || mentions_imaginary_unit(f)
    || crate::functions::integrate_poles::options().principal_value
  {
    return None;
  }
  let unit = matches!(hi, Expr::Integer(1));
  if !unit && !is_infinity(hi) {
    return None;
  }
  crate::quietly(|| {
    let (constant, rest): (Vec<Expr>, Vec<Expr>) =
      collect_multiplicative_factors(f)
        .into_iter()
        .partition(|g| is_constant_wrt(g, var));
    let f = eval(&times(rest));
    let value = if unit {
      over_unit_interval(&f, var)
    } else {
      over_half_line(&substitute_variable(&f, var, &id_expr(Y)))
        .or_else(|| logarithm_over_half_line(&f, var))
        .or_else(|| frullani(&f, var))
    }?;
    if crate::functions::calculus_ast::is_nonfinite_result(&value) {
      return None;
    }
    let mut constant = constant;
    constant.push(value);
    Some(eval(&times(constant)))
  })
}

/// `E^-y` for `var` in `f`, the logarithms of its powers turned linear.
/// `None` where `f` has another function of `var`.
fn by_exponential(f: &Expr, var: &str) -> Option<Expr> {
  if is_constant_wrt(f, var) {
    return Some(f.clone());
  }
  if is_var(f, var) {
    return Some(exponential(neg(id_expr(Y))));
  }
  if let Some((base, n)) = as_power(f)
    && is_var(&base, var)
    && is_constant_wrt(&n, var)
  {
    return Some(exponential(neg(times2(n, id_expr(Y)))));
  }
  if let Some(u) = unary(f, "Log") {
    if is_var(u, var) {
      return Some(neg(id_expr(Y)));
    }
    if let Some((base, n)) = as_power(u)
      && is_var(&base, var)
      && expr_to_rational(&n).is_some()
    {
      return Some(eval(&neg(times2(n, id_expr(Y)))));
    }
  }
  match f {
    Expr::BinaryOp { .. } | Expr::UnaryOp { .. } => {}
    Expr::FunctionCall { name, .. }
      if matches!(
        name.as_str(),
        "Plus" | "Times" | "Power" | "Sqrt" | "Log" | "Cos" | "Sin"
      ) => {}
    _ => return None,
  }
  let whole = std::cell::Cell::new(true);
  let out = map_children(f, &|c| {
    if let Some(e) = by_exponential(c, var) {
      e
    } else {
      whole.set(false);
      c.clone()
    }
  });
  whole.get().then_some(out)
}

fn over_unit_interval(f: &Expr, var: &str) -> Option<Expr> {
  if let Some(g) = by_exponential(f, var) {
    let g = eval(&times2(g, exponential(neg(id_expr(Y)))));
    if let Some(value) = over_half_line(&g) {
      return Some(value);
    }
  }
  by_power_series(f, var)
}

/// The hyperbolic functions in `e` by exponentials.
fn without_hyperbolics(e: &Expr) -> Expr {
  let e = map_children(e, &without_hyperbolics);
  if let Expr::FunctionCall { name, args } = &e
    && args.len() == 1
  {
    let up = || exponential(args[0].clone());
    let down = || exponential(neg(args[0].clone()));
    let sum = || plus2(up(), down());
    let difference = || minus2(up(), down());
    return match name.as_str() {
      "Sinh" => div2(difference(), int(2)),
      "Cosh" => div2(sum(), int(2)),
      "Tanh" => div2(difference(), sum()),
      "Coth" => div2(sum(), difference()),
      "Sech" => div2(int(2), sum()),
      "Csch" => div2(int(2), difference()),
      _ => e,
    };
  }
  e
}

/// `coefficient y^power Log[y]^logs E^(-rate y)` times `Cos` or `Sin` of
/// `frequency y`.
#[derive(Clone)]
struct Term {
  coefficient: Expr,
  power: Expr,
  logs: i128,
  rate: Expr,
  frequency: Expr,
  sine: bool,
}

/// The terms of an expanded sum.
fn terms_of(e: &Expr) -> Option<Vec<Term>> {
  let e = if mentions_head(e, "Sin") || mentions_head(e, "Cos") {
    ev("TrigReduce", vec![e.clone()])
  } else {
    e.clone()
  };
  collect_additive_terms(&expanded(e))
    .iter()
    .map(term_of)
    .collect()
}

fn term_of(e: &Expr) -> Option<Term> {
  let mut constants = Vec::new();
  let mut powers = Vec::new();
  let mut rates = Vec::new();
  let mut term = Term {
    coefficient: int(1),
    power: int(0),
    logs: 0,
    rate: int(0),
    frequency: int(0),
    sine: false,
  };
  for g in collect_multiplicative_factors(e) {
    if is_constant_wrt(&g, Y) {
      constants.push(g);
      continue;
    }
    if is_var(&g, Y) {
      powers.push(int(1));
      continue;
    }
    if unary(&g, "Log").is_some_and(|u| is_var(u, Y)) {
      term.logs += 1;
      continue;
    }
    if let Some(u) = unary(&g, "Cos").or_else(|| unary(&g, "Sin")) {
      let (b, offset) = linear(u, Y)?;
      if !is_zero(&offset) || !is_zero(&term.frequency) {
        return None;
      }
      term.frequency = b;
      term.sine = unary(&g, "Sin").is_some();
      continue;
    }
    let (base, n) = as_power(&g)?;
    if is_e(&base) {
      let (r, offset) = linear(&n, Y)?;
      rates.push(neg(r));
      constants.push(exponential(offset));
    } else if is_var(&base, Y) && is_constant_wrt(&n, Y) {
      powers.push(n);
    } else if unary(&base, "Log").is_some_and(|u| is_var(u, Y)) {
      term.logs += as_int(&n).filter(|n| *n > 0)?;
    } else {
      return None;
    }
  }
  if term.logs > MAX_POWER {
    return None;
  }
  term.coefficient = eval(&times(constants));
  term.power = eval(&plus(powers));
  term.rate = eval(&plus(rates));
  Some(term)
}

/// The rates of the exponentials in `e`.
fn exponential_rates(e: &Expr, out: &mut Vec<Expr>) -> Option<()> {
  if let Some((base, n)) = as_power(e)
    && is_e(&base)
    && contains_var(&n, Y)
  {
    let (r, _) = linear(&n, Y)?;
    out.push(r);
    return Some(());
  }
  for c in crate::syntax::expr_children(e) {
    exponential_rates(c, out)?;
  }
  Some(())
}

/// `E^(r y)` as the power `-r/unit` of the symbol `T`.
fn in_powers(e: &Expr, unit: &Expr) -> Expr {
  if let Some((base, n)) = as_power(e)
    && is_e(&base)
    && let Some((r, offset)) = linear(&n, Y)
  {
    return times2(
      exponential(offset),
      pow2(id_expr(T), eval(&neg(div2(r, unit.clone())))),
    );
  }
  map_children(e, &|c| in_powers(c, unit))
}

/// The greatest rate all of `rates` are integer multiples of.
fn common_rate(rates: &[Expr], facts: &AssumedSigns) -> Option<Expr> {
  let first = rates.first()?;
  let mut content = (0i128, 1i128);
  for r in rates {
    let (p, q) = expr_to_rational(&eval(&div2(r.clone(), first.clone())))?;
    let den = q / gcd(q, content.1) * content.1;
    let num = gcd(p * (den / q), content.0 * (den / content.1));
    content = (num, den);
  }
  let unit = eval(&times2(make_rational(content.0, content.1), first.clone()));
  match facts.sign(&unit)? {
    1 => Some(unit),
    -1 => Some(eval(&neg(unit))),
    _ => None,
  }
}

fn gcd(a: i128, b: i128) -> i128 {
  if b == 0 { a.abs() } else { gcd(b, a % b) }
}

/// `(sign, period, order, cofactor)` with
/// `cofactor/(1 - sign var^period)^order == 1/den`.
fn geometric(den: &Expr, var: &str) -> Option<(i128, i128, usize, Expr)> {
  if !coefficients(den, var)?
    .iter()
    .all(|c| expr_to_rational(c).is_some())
  {
    return None;
  }
  let Expr::List(ref factors) = ev("FactorList", vec![den.clone()]) else {
    return None;
  };
  let order = factors
    .iter()
    .filter_map(|f| match f {
      Expr::List(pair) if contains_var(&pair[0], var) => {
        usize::try_from(as_int(&pair[1])?).ok()
      }
      _ => None,
    })
    .max()?;
  for period in 1..=MAX_PERIOD {
    for sign in [1, -1] {
      let whole = expanded(pow2(
        minus2(int(1), times2(int(sign), pow2(id_expr(var), int(period)))),
        int(order as i128),
      ));
      let args =
        |head| ev(head, vec![whole.clone(), den.clone(), id_expr(var)]);
      if is_zero(&args("PolynomialRemainder")) {
        return Some((sign, period, order, args("PolynomialQuotient")));
      }
    }
  }
  None
}

/// The integrand in `u = y^p` where that is the only power of `y` in its
/// exponents.
fn by_power_of_variable(f: &Expr) -> Option<Expr> {
  fn powers(e: &Expr, out: &mut Vec<(i128, i128)>) -> Option<()> {
    if let Some((base, n)) = as_power(e)
      && is_e(&base)
      && contains_var(&n, Y)
    {
      let mut found = (0, 1);
      for g in collect_multiplicative_factors(&n) {
        if contains_var(&g, Y) {
          let (_, p) = power_of(&g, Y)?;
          found = expr_to_rational(&p)?;
        }
      }
      out.push(found);
      return Some(());
    }
    for c in crate::syntax::expr_children(e) {
      powers(c, out)?;
    }
    Some(())
  }
  let mut found = Vec::new();
  powers(f, &mut found)?;
  let (p, q) = *found.first()?;
  if (p, q) == (1, 1)
    || p <= 0
    || found.iter().any(|r| *r != (p, q))
    || mentions_head(f, "Sin")
    || mentions_head(f, "Cos")
  {
    return None;
  }
  let inverse = make_rational(q, p);
  let f = replaced(
    f,
    &call1("Log", id_expr(Y)),
    &times2(inverse.clone(), id_expr(K)),
  );
  let g = substitute_variable(&f, Y, &pow2(id_expr(Y), inverse.clone()));
  let g = times(vec![
    g,
    inverse.clone(),
    pow2(id_expr(Y), minus2(inverse, int(1))),
  ]);
  let g = ev("PowerExpand$Inner", vec![eval(&g)]);
  Some(eval(&substitute_variable(&g, K, &call1("Log", id_expr(Y)))))
}

/// `∫_0^∞ f` for powers, waves and a rational function of exponentials.
fn over_half_line(f: &Expr) -> Option<Expr> {
  let f = &without_hyperbolics(f);
  let f = by_power_of_variable(f).unwrap_or_else(|| f.clone());
  let facts = AssumedSigns::active();
  if let Some(terms) = terms_of(&f) {
    return by_gamma_functions(&terms, &facts);
  }
  let mut rates = Vec::new();
  exponential_rates(&f, &mut rates)?;
  let unit = common_rate(&rates, &facts)?;
  if mentions_head(&f, "Log") {
    // Back to the unit interval for a logarithm of exponentials.
    let g = in_powers(&f, &unit);
    let y = neg(div2(call1("Log", id_expr(T)), unit.clone()));
    let g = substitute_variable(&g, Y, &y);
    let g = eval(&div2(g, times2(unit, id_expr(T))));
    return by_power_series(&g, T);
  }
  let quotient = together(in_powers(&f, &unit));
  let den = expanded(ev("Denominator", vec![quotient.clone()]));
  let num = ev("Numerator", vec![quotient]);
  // The denominator is a power of `y` times a polynomial in `T`.
  let (own, den): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(&ev("Factor", vec![den]))
      .into_iter()
      .partition(|g| contains_var(g, Y));
  let den = expanded(times(den));
  let list = coefficients(&den, T)?;
  let shift = list.iter().position(|c| !is_zero(c))?;
  let den = expanded(div2(den, pow2(id_expr(T), int(shift as i128))));
  let (sign, period, order, cofactor) = geometric(&den, T)?;
  let num = eval(&div2(times2(num, cofactor), times(own)));
  let num = eval(&substitute_variable(
    &expanded(num),
    T,
    &exponential(neg(id_expr(Y))),
  ));
  let mut parts = Vec::new();
  let k = || id_expr(K);
  for t in terms_of(&num)? {
    if t.logs > 0 {
      return None;
    }
    let first = eval(&minus2(t.rate.clone(), int(shift as i128)));
    let (p, q) = expr_to_rational(&first)?;
    if p <= 0 || q == 0 {
      return None;
    }
    let rate = times2(unit.clone(), plus2(times2(int(period), k()), first));
    let gamma = eval(&plus2(t.power.clone(), int(1)));
    let transform = if is_zero(&t.frequency) {
      if facts.sign(&gamma)? != 1 {
        return None;
      }
      times2(call1("Gamma", gamma.clone()), pow2(rate, neg(gamma)))
    } else {
      // The transform of a wave, differentiated for every power.
      let n = as_int(&t.power).filter(|n| (0..=MAX_POWER).contains(n))?;
      let square =
        plus2(pow2(id_expr(Y), int(2)), pow2(t.frequency.clone(), int(2)));
      let numerator = if t.sine {
        t.frequency.clone()
      } else {
        id_expr(Y)
      };
      let mut transform = div2(numerator, square);
      for _ in 0..n {
        transform = eval(&neg(call("D", vec![transform, id_expr(Y)])));
      }
      substitute_variable(&transform, Y, &rate)
    };
    parts.push(times2(t.coefficient, transform));
  }
  let mut weight = Vec::new();
  if sign < 0 {
    weight.push(pow2(int(-1), k()));
  }
  for i in 1..order as i128 {
    weight.push(div2(plus2(k(), int(i)), int(i)));
  }
  weight.push(plus(parts));
  let value = infinite_sum(&eval(&times(weight)), K, &int(0))?;
  finished(&value)
}

/// Whether `f` has a negative power of `Log[var]`.
pub(crate) fn divides_by_logarithm(f: &Expr, var: &str) -> bool {
  collect_multiplicative_factors(f).iter().any(|g| {
    as_power(g).is_some_and(|(base, n)| {
      unary(&base, "Log").is_some_and(|u| is_var(u, var))
        && as_int(&n).is_some_and(|n| n < 0)
    })
  })
}

/// A value without a remaining sum or hypergeometric function, simplified.
fn finished(value: &Expr) -> Option<Expr> {
  if ["Sum", "Integrate", "Limit", "HypergeometricPFQ"]
    .iter()
    .any(|h| mentions_head(value, h))
    || contains_var(value, K)
  {
    return None;
  }
  let terms = without_roots_in_logarithms(&reflected_zetas(value));
  let simplified = simplify(terms.clone());
  let size = |e: &Expr| ev("LeafCount", vec![e.clone()]);
  let shorter = matches!((size(&terms), size(&simplified)),
    (Expr::Integer(a), Expr::Integer(b)) if a <= b);
  let hyperbolic = ["Csch", "Coth", "Sech", "Tanh"]
    .iter()
    .any(|h| mentions_head(&terms, h));
  Some(if shorter && !hyperbolic {
    terms
  } else {
    simplified
  })
}

/// The terms of a sum, `c Log[m^k]` for a fraction `c` as `c k Log[m]`.
fn without_roots_in_logarithms(value: &Expr) -> Expr {
  let terms = collect_additive_terms(&expanded(value.clone()))
    .into_iter()
    .map(|t| {
      let fraction = collect_multiplicative_factors(&t)
        .iter()
        .any(|g| expr_to_rational(g).is_some_and(|r| r.1 != 1));
      if fraction { with_prime_powers(&t) } else { t }
    })
    .collect();
  eval(&plus(terms))
}

/// The pairs `Zeta[n, q] + (-1)^n Zeta[n, 1 - q]` in a sum by the derivatives
/// of the cotangent.
fn reflected_zetas(value: &Expr) -> Expr {
  let mut rest = Vec::new();
  let mut zetas: Vec<(i128, (i128, i128), Expr)> = Vec::new();
  let mut polygammas = false;
  for t in collect_additive_terms(&expanded(value.clone())) {
    let mut factors = collect_multiplicative_factors(&t);
    let found = factors.iter().position(|g| {
      matches!(g, Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Zeta" | "PolyGamma") && args.len() == 2)
    });
    let Some(i) = found else {
      rest.push(t);
      continue;
    };
    let zeta = factors.remove(i);
    let Expr::FunctionCall { name, args } = &zeta else {
      return value.clone();
    };
    match (as_int(&args[0]), expr_to_rational(&args[1])) {
      (Some(n), Some(q)) if n >= 2 && name == "Zeta" => {
        zetas.push((n, q, eval(&times(factors))));
      }
      // `PolyGamma[n - 1, q] == (-1)^n (n - 1)! Zeta[n, q]`
      (Some(m), Some(q)) if m >= 1 && name == "PolyGamma" => {
        polygammas = true;
        factors.push(int(if m % 2 == 0 { -1 } else { 1 }));
        factors.push(call1("Factorial", int(m)));
        zetas.push((m + 1, q, eval(&times(factors))));
      }
      _ => rest.push(t),
    }
  }
  while let Some((n, (p, q), c)) = zetas.pop() {
    let mirror = eval(&times2(int(if n % 2 == 0 { 1 } else { -1 }), c.clone()));
    let partner = zetas.iter().position(|(m, r, d)| {
      *m == n && *r == (q - p, q) && crate::evaluator::expr_equal(d, &mirror)
    });
    let Some(i) = partner else {
      let at = make_rational(p, q);
      rest.push(if polygammas {
        times(vec![
          int(if n % 2 == 0 { 1 } else { -1 }),
          pow2(call1("Factorial", int(n - 1)), int(-1)),
          c,
          call("PolyGamma", vec![int(n - 1), at]),
        ])
      } else {
        times2(c, call("Zeta", vec![int(n), at]))
      });
      continue;
    };
    zetas.remove(i);
    let pi = || const_expr("Pi");
    let mut cotangent = times2(pi(), call1("Cot", times2(pi(), id_expr(Y))));
    for _ in 1..n {
      cotangent = ev("D", vec![cotangent, id_expr(Y)]);
    }
    rest.push(times(vec![
      int(if n % 2 == 0 { -1 } else { 1 }),
      c,
      pow2(call1("Factorial", int(n - 1)), int(-1)),
      eval(&substitute_variable(&cotangent, Y, &make_rational(p, q))),
    ]));
  }
  eval(&plus(rest))
}

/// The harmonic number `H_n`.
fn harmonic(n: i128) -> Expr {
  eval(&call1("HarmonicNumber", int(n)))
}

/// `∫_0^∞` of terms without a denominator: each the finite part of a gamma
/// function, whose poles cancel where the sum is regular at 0.
fn by_gamma_functions(terms: &[Term], facts: &AssumedSigns) -> Option<Expr> {
  if terms.iter().any(|t| t.logs > 0) {
    let parts = terms
      .iter()
      .map(|t| gamma_with_logarithms(t, facts))
      .collect::<Option<Vec<_>>>()?;
    return Some(match parts.as_slice() {
      [one] => one.clone(),
      _ => simplify(plus(parts)),
    });
  }
  let mut singular = false;
  // The coefficients of `y^-p` at 0.
  let mut at_zero: Vec<Vec<Expr>> = vec![Vec::new(); MAX_POWER as usize + 1];
  let mut real = Vec::new();
  for t in terms {
    if as_int(&t.power).is_none() {
      let n = eval(&plus2(t.power.clone(), int(1)));
      if !is_zero(&t.frequency)
        || facts.sign(&n)? != 1
        || facts.sign(&t.rate)? != 1
      {
        return None;
      }
      real.push(times(vec![
        t.coefficient.clone(),
        call1("Gamma", n.clone()),
        pow2(t.rate.clone(), neg(n)),
      ]));
      continue;
    }
    let n = as_int(&t.power).filter(|n| n.abs() <= MAX_POWER)?;
    let damped = match facts.sign(&t.rate)? {
      1 => true,
      0 => false,
      _ => return None,
    };
    let b = &t.frequency;
    let wave = !is_zero(b);
    if !damped && (n > -1 || (!wave && n > -2)) {
      return None;
    }
    if n >= 0 {
      let z = plus2(t.rate.clone(), times2(id_expr("I"), b.clone()));
      let value = div2(
        times2(t.coefficient.clone(), call1("Factorial", int(n))),
        pow2(z, int(n + 1)),
      );
      real.push(part(value, wave, t.sine));
      continue;
    }
    singular = true;
    let m = -n;
    let z = eval(&plus2(t.rate.clone(), times2(id_expr("I"), b.clone())));
    for j in 0..m {
      let power = if j == 0 {
        int(1)
      } else {
        pow2(neg(z.clone()), int(j))
      };
      let value = times(vec![
        t.coefficient.clone(),
        power,
        pow2(call1("Factorial", int(j)), int(-1)),
      ]);
      at_zero[(m - j) as usize].push(part(value, wave, t.sine));
    }
    if !damped && !wave {
      continue;
    }
    let sign = if wave { facts.sign(b)? } else { 1 };
    let size = if !damped {
      eval(&times2(int(sign.into()), b.clone()))
    } else if wave {
      eval(&plus2(
        pow2(t.rate.clone(), int(2)),
        pow2(b.clone(), int(2)),
      ))
    } else {
      t.rate.clone()
    };
    let modulus = if damped && wave {
      div2(call1("Log", size), int(2))
    } else {
      call1("Log", size)
    };
    let angle = if !wave {
      int(0)
    } else if damped {
      call1("ArcTan", div2(b.clone(), t.rate.clone()))
    } else {
      times2(make_rational(sign.into(), 2), const_expr("Pi"))
    };
    // `(-1)^m/(m - 1)! z^(m - 1) (Log[z] - H[m - 1])`, split into its real
    // and imaginary parts.
    let factor = times(vec![
      int(if m % 2 == 0 { 1 } else { -1 }),
      t.coefficient.clone(),
      pow2(call1("Factorial", int(m - 1)), int(-1)),
      if m == 1 { int(1) } else { pow2(z, int(m - 1)) },
    ]);
    let factor = eval(&factor);
    let re = part(factor.clone(), true, false);
    let im = part(factor, true, true);
    let modulus = minus2(modulus, harmonic(m - 1));
    // The transform of a sine is minus the imaginary part.
    real.push(if t.sine {
      minus2(times2(im, modulus), times2(re, angle))
    } else {
      plus2(times2(re, modulus), times2(im, angle))
    });
  }
  if singular
    && at_zero
      .into_iter()
      .any(|c| !c.is_empty() && !is_zero(&simplify(plus(c))))
  {
    return None;
  }
  Some(logarithms_joined(&expanded(plus(real))))
}

/// The real part of `value`, minus the imaginary one for a sine; `value`
/// itself without a wave.
fn part(value: Expr, wave: bool, sine: bool) -> Expr {
  if !wave {
    return eval(&value);
  }
  let value = eval(&call1(
    "ComplexExpand",
    call1(if sine { "Im" } else { "Re" }, value),
  ));
  if sine { eval(&neg(value)) } else { value }
}

/// `∫_0^∞ y^s Log[y]^n E^(-c y)` by the derivatives of the gamma function.
fn gamma_with_logarithms(t: &Term, facts: &AssumedSigns) -> Option<Expr> {
  if !is_zero(&t.frequency) || facts.sign(&t.rate)? != 1 {
    return None;
  }
  let s = eval(&plus2(t.power.clone(), int(1)));
  if facts.sign(&s)? != 1 {
    return None;
  }
  let sigma = id_expr(Y);
  // The derivatives over `rate^-s Gamma[s]`.
  let slope = minus2(
    call("PolyGamma", vec![int(0), sigma]),
    call1("Log", t.rate.clone()),
  );
  let mut value = int(1);
  for _ in 0..t.logs {
    value = eval(&plus2(
      ev("D", vec![value.clone(), id_expr(Y)]),
      times2(value, slope.clone()),
    ));
  }
  let value = ev(
    "FunctionExpand",
    vec![eval(&substitute_variable(&value, Y, &s))],
  );
  let gamma = eval(&call1("Gamma", s.clone()));
  let value = if as_int(&gamma) == Some(1) && as_int(&t.rate) == Some(1) {
    expanded(value)
  } else {
    simplify(value)
  };
  let factor = times(vec![
    t.coefficient.clone(),
    pow2(t.rate.clone(), neg(s)),
    gamma,
  ]);
  if as_int(&eval(&factor)) == Some(1) {
    return Some(value);
  }
  let denominator = ev("Denominator", vec![value.clone()]);
  let (value, number) = if as_int(&denominator).is_some() {
    let numerator = ev("Numerator", vec![value]);
    (numerator, pow2(denominator, int(-1)))
  } else {
    (value, int(1))
  };
  Some(
    match crate::functions::polynomial_ast::cheaper_negated(&value) {
      Some(negated) => eval(&neg(eval(&times(vec![factor, number, negated])))),
      None => eval(&times(vec![factor, number, value])),
    },
  )
}

/// The logarithms of positive integers in a sum as a single one, the sum
/// simplified.
fn logarithms_joined(e: &Expr) -> Expr {
  let mut rest = Vec::new();
  let mut product = (1i128, 1i128);
  let mut denominator = 1i128;
  let mut found: Vec<((i128, i128), (i128, i128))> = Vec::new();
  for t in collect_additive_terms(e) {
    let factors = collect_multiplicative_factors(&t);
    let logarithm = factors.iter().find_map(|g| {
      unary(g, "Log")
        .and_then(expr_to_rational)
        .filter(|r| r.0 > 0)
    });
    let number = eval(&times(
      factors
        .iter()
        .filter(|g| unary(g, "Log").is_none())
        .cloned()
        .collect(),
    ));
    match (logarithm, expr_to_rational(&number)) {
      (Some(of), Some(c)) if factors.len() <= 2 => {
        denominator = denominator / gcd(denominator, c.1) * c.1;
        found.push((of, c));
      }
      _ => rest.push(t),
    }
  }
  let mut whole = true;
  let mut shared = found
    .iter()
    .fold(0, |g, (_, c)| gcd(g, c.0 * (denominator / c.1)));
  for ((p, q), c) in &found {
    let n = c.0 * (denominator / c.1) / shared.max(1);
    let (p, q) = if n < 0 { (*q, *p) } else { (*p, *q) };
    let n = u32::try_from(n.abs()).unwrap_or(u32::MAX);
    match (
      p.checked_pow(n).and_then(|p| p.checked_mul(product.0)),
      q.checked_pow(n).and_then(|q| q.checked_mul(product.1)),
    ) {
      (Some(p), Some(q)) => product = (p, q),
      _ => whole = false,
    }
  }
  if found.is_empty() || !whole {
    return logarithm_of_quotient(e).unwrap_or_else(|| simplify(e.clone()));
  }
  // The common integer goes into the logarithm as well.
  // (A fraction of a single one stays in front: `(3*Log[3])/4`.)
  if (denominator == 1 || found.len() > 1 || !rest.is_empty())
    && let Some(power) = u32::try_from(shared).ok().and_then(|n| {
      Some((product.0.checked_pow(n)?, product.1.checked_pow(n)?))
    })
  {
    product = power;
    shared = 1;
  }
  let sign = if product.0 < product.1 {
    product = (product.1, product.0);
    -1
  } else {
    1
  };
  let logarithm = call1("Log", make_rational(product.0, product.1));
  let number = make_rational(sign * shared, denominator);
  if let [only] = &rest[..]
    && let Some((p, q)) =
      expr_to_rational(&eval(&div2(only.clone(), const_expr("Pi"))))
  {
    let whole = denominator / gcd(denominator, q) * q;
    let power = shared * (whole / denominator);
    let logarithm = match u32::try_from(power).ok().and_then(|n| {
      Some((product.0.checked_pow(n)?, product.1.checked_pow(n)?))
    }) {
      Some((p, q)) => call1("Log", make_rational(p, q)),
      None => times2(int(power), logarithm),
    };
    return eval(&div2(
      plus2(
        times2(int(p * (whole / q)), const_expr("Pi")),
        times2(int(sign), logarithm),
      ),
      int(whole),
    ));
  }
  let logarithm = eval(&times2(number, logarithm));
  if rest.is_empty() {
    return logarithm;
  }
  eval(&plus2(simplify(plus(rest)), logarithm))
}

/// `c Log[p] - c Log[q]` as `c Log[p/q]`.
fn logarithm_of_quotient(e: &Expr) -> Option<Expr> {
  let terms = collect_additive_terms(e);
  let [first, second] = terms.as_slice() else {
    return None;
  };
  let split = |t: &Expr| -> Option<(Expr, Expr)> {
    let (logs, rest): (Vec<Expr>, Vec<Expr>) =
      collect_multiplicative_factors(t)
        .into_iter()
        .partition(|g| unary(g, "Log").is_some());
    let [log] = logs.as_slice() else {
      return None;
    };
    Some((eval(&times(rest)), unary(log, "Log")?.clone()))
  };
  let ((c, p), (d, q)) = (split(first)?, split(second)?);
  is_zero(&eval(&plus2(c.clone(), d)))
    .then(|| eval(&times2(c, call1("Log", div2(p, q)))))
}

/// `∫_0^∞ (g[a x] - g[b x])/x = (g[0] - g[Infinity]) Log[b/a]`.
fn frullani(f: &Expr, var: &str) -> Option<Expr> {
  let product = expanded(times2(f.clone(), id_expr(var)));
  let terms = collect_additive_terms(&product);
  let [first, second] = terms.as_slice() else {
    return None;
  };
  if !is_zero(&eval(&plus2(
    substitute_variable(first, var, &int(1)),
    substitute_variable(second, var, &int(1)),
  ))) {
    let facts = AssumedSigns::active();
    for (p, q) in slopes(first, var).into_iter().zip(slopes(second, var)) {
      if facts.sign(&p)? != 1 || facts.sign(&q)? != 1 {
        return None;
      }
      let scaled = substitute_variable(
        first,
        var,
        &div2(times2(q.clone(), id_expr(var)), p.clone()),
      );
      if !is_zero(&simplify(plus2(scaled, second.clone()))) {
        continue;
      }
      let end = |at: Expr| {
        ev("Limit", vec![first.clone(), rule_expr(id_expr(var), at)])
      };
      let change = eval(&minus2(end(int(0)), end(id_expr("Infinity"))));
      if mentions_head(&change, "Limit")
        || crate::functions::calculus_ast::is_nonfinite_result(&change)
        || mentions_head(&change, "Interval")
      {
        return None;
      }
      let (change, ratio) =
        if crate::functions::math_ast::strip_negation(&change).is_some() {
          (neg(change), div2(p, q))
        } else {
          (change, div2(q, p))
        };
      return Some(eval(&times2(change, call1("Log", ratio))));
    }
  }
  None
}

/// The slopes of the linear arguments of functions in `e`.
fn slopes(e: &Expr, var: &str) -> Vec<Expr> {
  if let Expr::FunctionCall { args, .. } = e
    && args.len() == 1
    && let Some((a, b)) = linear(&args[0], var)
    && is_zero(&b)
  {
    return vec![a];
  }
  crate::syntax::expr_children(e)
    .into_iter()
    .flat_map(|c| slopes(c, var))
    .collect()
}

/// `∫_0^∞ R[x] Log[x]^n` for a rational `R`: the residues of
/// `R[z] P[Log[-z]]` with `P[l - I Pi] - P[l + I Pi] = l^n`, or for a pole
/// at 1 the two sides of it over the unit interval.
fn logarithm_over_half_line(f: &Expr, var: &str) -> Option<Expr> {
  let mut n = 0;
  let mut rest = Vec::new();
  for g in collect_multiplicative_factors(f) {
    let (base, power) = as_power(&g).unwrap_or((g.clone(), int(1)));
    if unary(&base, "Log").is_some_and(|u| is_var(u, var)) {
      n += as_int(&power).filter(|p| (1..=MAX_POWER).contains(p))?;
    } else {
      rest.push(g);
    }
  }
  if n == 0 {
    return None;
  }
  let r = together(times(rest));
  let den = expanded(ev("Denominator", vec![r.clone()]));
  let num = expanded(ev("Numerator", vec![r.clone()]));
  // A fractional power of `x` is an integer one of `x^(1/q)`.
  let half = eval(&call1("Sqrt", id_expr(var)));
  if coefficients(&den, var).is_none() || coefficients(&num, var).is_none() {
    let square = pow2(id_expr(var), int(2));
    let r = ev(
      "PowerExpand$Inner",
      vec![substitute_variable(&r, var, &square)],
    );
    let r = together(times(vec![r, int(2), id_expr(var)]));
    if !mentions_head(&r, "Power") || crate::evaluator::expr_equal(&r, &half) {
      return None;
    }
    let g = times(vec![
      pow2(times2(int(2), call1("Log", id_expr(var))), int(n)),
      r.clone(),
    ]);
    coefficients(&ev("Denominator", vec![r.clone()]), var)?;
    coefficients(&ev("Numerator", vec![r]), var)?;
    return logarithm_over_half_line(&eval(&g), var);
  }
  let degree = |e: &Expr| coefficients(e, var).map(|c| c.len());
  if degree(&num)? + 1 >= degree(&den)? {
    return None;
  }
  if crate::functions::math_ast::expr_contains_head(&r, "Log")
    || is_zero(&eval(&substitute_variable(&den, var, &int(0))))
  {
    return None;
  }
  let mut names = std::collections::BTreeSet::new();
  crate::functions::assumed_sign::parameters(&den, &mut names);
  names.remove(var);
  names
    .is_empty()
    .then(|| by_two_sides(&r, n, var))
    .flatten()
    .or_else(|| by_logarithmic_residues(&r, &den, n, var))
}

/// `∫_0^∞ R[x] Log[x]^n` over the unit interval, the other side of 1 turned
/// over.
fn by_two_sides(r: &Expr, n: i128, var: &str) -> Option<Expr> {
  let outer = times(vec![
    int(if n % 2 == 0 { 1 } else { -1 }),
    substitute_variable(r, var, &pow2(id_expr(var), int(-1))),
    pow2(id_expr(var), int(-2)),
  ]);
  let whole = ev("Factor", vec![together(plus2(r.clone(), outer))]);
  if is_zero(&whole) {
    return Some(int(0));
  }
  let logs = pow2(call1("Log", id_expr(var)), int(n));
  over_unit_interval(&eval(&times2(whole, logs)), var)
}

/// `∫_0^∞ R[x] Log[x]^n` by the residues of `R[z] P[Log[-z]]` with
/// `P[l - I Pi] - P[l + I Pi] == l^n`, for factors `x + r` and `x^2 + c` of
/// the denominator.
fn by_logarithmic_residues(
  r: &Expr,
  den: &Expr,
  n: i128,
  var: &str,
) -> Option<Expr> {
  let facts = AssumedSigns::active();
  let Expr::List(ref factors) = ev("FactorList", vec![den.clone()]) else {
    return None;
  };
  // `-1/(n + 1)` times the series of `Pi D/Sin[Pi D]` applied to `l^(n + 1)`.
  let l = eval(&call1("Log", neg(id_expr(var))));
  let mut p = Vec::new();
  for j in 0..=(n + 1) / 2 {
    let weight = times(vec![
      int(if j % 2 == 0 { -1 } else { 1 }),
      int(2),
      minus2(pow2(int(2), int(2 * j - 1)), int(1)),
      call1("BernoulliB", int(2 * j)),
      pow2(const_expr("Pi"), int(2 * j)),
      call("Binomial", vec![int(n + 1), int(2 * j)]),
    ]);
    let power = n + 1 - 2 * j;
    p.push(times2(
      weight,
      if power == 0 {
        int(1)
      } else {
        pow2(l.clone(), int(power))
      },
    ));
  }
  let p = eval(&div2(plus(p), int(-(n + 1))));
  let mut sum = Vec::new();
  for entry in factors {
    let Expr::List(pair) = entry else {
      return None;
    };
    let order = as_int(&pair[1])?;
    let c = coefficients(&pair[0], var)?;
    let roots = match c.as_slice() {
      [_] => continue,
      [b, a] => {
        let root = eval(&neg(div2(b.clone(), a.clone())));
        (facts.sign(&root)? < 0).then(|| vec![root])?
      }
      [c, b, a] if is_zero(b) => {
        let square = eval(&div2(c.clone(), a.clone()));
        (facts.sign(&square)? > 0).then_some(())?;
        let height = simplify(call1("Sqrt", square));
        [1, -1]
          .map(|s| eval(&times(vec![int(s), id_expr("I"), height.clone()])))
          .to_vec()
      }
      _ => return None,
    };
    for root in roots {
      let mut g = times(vec![
        ev(
          "Cancel",
          vec![times2(
            r.clone(),
            pow2(minus2(id_expr(var), root.clone()), int(order)),
          )],
        ),
        p.clone(),
        pow2(call1("Factorial", int(order - 1)), int(-1)),
      ]);
      if mentions_imaginary_unit(&root) {
        // (`Cancel` keeps `x^2 + c` apart from `x - I Sqrt[c]`.)
        let other = minus2(id_expr(var), eval(&neg(root.clone())));
        let whole = times2(r.clone(), pow2(pair[0].clone(), int(order)));
        g = times(vec![
          ev("Cancel", vec![together(whole)]),
          pow2(other, int(-order)),
          pow2(c[2].clone(), int(-order)),
          p.clone(),
          pow2(call1("Factorial", int(order - 1)), int(-1)),
        ]);
      }
      for _ in 1..order {
        g = ev("D", vec![g, id_expr(var)]);
      }
      // `Log[-root]` of a root `+-I h` is `Log[h] -+ I Pi/2`.
      let g = replaced(&g, &l, &id_expr(Y));
      let logarithm = if mentions_imaginary_unit(&root) {
        let height = eval(&times2(neg(imaginary_unit()), root.clone()));
        let sign = i128::from(facts.sign(&height)?);
        minus2(
          call1("Log", eval(&times2(int(sign), height))),
          times(vec![
            make_rational(sign, 2),
            imaginary_unit(),
            const_expr("Pi"),
          ]),
        )
      } else {
        call1("Log", eval(&neg(root.clone())))
      };
      let g = substitute_variable(&g, var, &root);
      sum.push(eval(&substitute_variable(
        &g,
        Y,
        &with_prime_powers(&logarithm),
      )));
    }
  }
  finished(&expanded(plus(sum)))
}

fn imaginary_unit() -> Expr {
  id_expr("I")
}

/// `e` with `new` for every `old`.
fn replaced(e: &Expr, old: &Expr, new: &Expr) -> Expr {
  if crate::evaluator::expr_equal(e, old) {
    return new.clone();
  }
  map_children(e, &|c| replaced(c, old, new))
}

/// `n Log[m]` for the logarithm of a perfect power `m^n`.
fn with_prime_powers(e: &Expr) -> Expr {
  if let Some((p, 1)) = unary(e, "Log").and_then(expr_to_rational) {
    for n in (2..=64u32).rev() {
      let m = (p as f64).powf(1.0 / f64::from(n)).round() as i128;
      if m > 1 && m.checked_pow(n) == Some(p) {
        return times2(int(n.into()), call1("Log", int(m)));
      }
    }
  }
  map_children(e, &with_prime_powers)
}

/// The coefficients `a[k]` of a series `sum a[k] x^(step k + first)` of a
/// function of `x`, from `k = from` on.
struct Series {
  coefficient: Expr,
  step: Expr,
  first: Expr,
  from: i128,
}

fn power_of(e: &Expr, var: &str) -> Option<(i128, Expr)> {
  let mut sign = 1;
  let mut power = None;
  for g in collect_multiplicative_factors(e) {
    if as_int(&g) == Some(-1) {
      sign = -sign;
    } else if is_var(&g, var) && power.is_none() {
      power = Some(int(1));
    } else if let Some((base, n)) = as_power(&g)
      && is_var(&base, var)
      && power.is_none()
      && expr_to_rational(&n).is_some_and(|r| r.0 > 0)
    {
      power = Some(n);
    } else {
      return None;
    }
  }
  Some((sign, power?))
}

/// The series of a special function of `+-x^p`.
fn series_of(e: &Expr, var: &str) -> Option<Series> {
  let k = || id_expr(K);
  let alternating = |sign: i128, e: Expr| {
    if sign < 0 {
      times2(pow2(int(-1), k()), e)
    } else {
      e
    }
  };
  let odd = || plus2(times2(int(2), k()), int(1));
  let binomial = || {
    div2(
      call("Binomial", vec![times2(int(2), k()), k()]),
      pow2(int(4), k()),
    )
  };
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  if name == "Log" && args.len() == 1 {
    // `Log[1 -+ x^p]`
    let (sign, step) = power_of(&eval(&minus2(int(1), args[0].clone())), var)?;
    return Some(Series {
      coefficient: neg(alternating(sign, pow2(k(), int(-1)))),
      step,
      first: int(0),
      from: 1,
    });
  }
  if name == "PolyLog" && args.len() == 2 {
    let n = as_int(&args[0]).filter(|n| *n > 0)?;
    let (sign, step) = power_of(&args[1], var)?;
    return Some(Series {
      coefficient: alternating(sign, pow2(k(), int(-n))),
      step,
      first: int(0),
      from: 1,
    });
  }
  let [u] = &args[..] else {
    return None;
  };
  let (sign, p) = power_of(u, var)?;
  let twice = eval(&times2(int(2), p.clone()));
  let (coefficient, step, first) = match name.as_str() {
    "ArcTan" | "ArcTanh" | "ArcSin" | "ArcSinh" => {
      let alternate = if name == "ArcTan" || name == "ArcSinh" {
        -1
      } else {
        1
      };
      let weight = if name == "ArcSin" || name == "ArcSinh" {
        binomial()
      } else {
        int(1)
      };
      let c = alternating(alternate, div2(weight, odd()));
      (times2(int(sign), c), twice, p)
    }
    "EllipticK" | "EllipticE" => {
      let mut c =
        div2(times2(const_expr("Pi"), pow2(binomial(), int(2))), int(2));
      if name == "EllipticE" {
        c = div2(c, minus2(int(1), times2(int(2), k())));
      }
      (alternating(sign, c), p, int(0))
    }
    _ => return None,
  };
  Some(Series {
    coefficient,
    step,
    first,
    from: 0,
  })
}

/// The logarithms of products and quotients of `x` and `1 -+ x^m` as sums.
fn split_logarithms(e: &Expr, var: &str) -> Expr {
  let e = &map_children(e, &|c| split_logarithms(c, var));
  if let Some(u) = unary(e, "Log")
    && contains_var(u, var)
    && series_of(e, var).is_none()
    && !is_var(u, var)
    && let Expr::List(ref factors) = ev("FactorList", vec![u.clone()])
  {
    let mut parts = Vec::new();
    for entry in factors {
      let Expr::List(pair) = entry else {
        return e.clone();
      };
      let at_zero = eval(&substitute_variable(&pair[0], var, &int(0)));
      let factor = match as_int(&at_zero) {
        Some(-1) => {
          parts.push(times2(
            pair[1].clone(),
            times2(id_expr("I"), const_expr("Pi")),
          ));
          expanded(neg(pair[0].clone()))
        }
        _ => pair[0].clone(),
      };
      parts.push(times2(pair[1].clone(), call1("Log", factor)));
    }
    let whole = eval(&plus(parts));
    // The signs of an even number of factors cancel.
    let turns = mentions_imaginary_unit(&whole);
    if !turns {
      return whole;
    }
    if let Expr::FunctionCall { name, args } = &whole
      && name == "Plus"
    {
      let real: Vec<Expr> = args
        .iter()
        .filter(|t| !mentions_imaginary_unit(t))
        .cloned()
        .collect();
      return eval(&plus(real));
    }
  }
  e.clone()
}

/// `∫_0^1` of a power, powers of `Log[x]` and one or two functions with a
/// power series.
fn by_power_series(f: &Expr, var: &str) -> Option<Expr> {
  if let Some(value) = elliptic_moment(f, var) {
    return Some(value);
  }
  let f = expanded(split_logarithms(f, var));
  // The terms by the powers of the logarithm and their special functions.
  let mut groups: Vec<(Vec<Expr>, Expr)> = Vec::new();
  let mut plain = Vec::new();
  for t in collect_additive_terms(&f) {
    let mut logs = 0;
    let mut power = Vec::new();
    let mut constants = Vec::new();
    let mut special = Vec::new();
    for g in collect_multiplicative_factors(&t) {
      let (base, n) = as_power(&g).unwrap_or((g.clone(), int(1)));
      if is_constant_wrt(&g, var) {
        constants.push(g);
      } else if is_var(&base, var) && expr_to_rational(&n).is_some() {
        power.push(n);
      } else if unary(&base, "Log").is_some_and(|u| is_var(u, var)) {
        logs += as_int(&n).filter(|n| (1..=MAX_POWER).contains(n))?;
      } else {
        for _ in 0..as_int(&n).filter(|n| (1..=2).contains(n))? {
          special.push(base.clone());
        }
      }
    }
    if special.is_empty() {
      plain.push(t);
      continue;
    }
    let s = match special.as_slice() {
      [one] => series_of(one, var)?,
      [a, b] if crate::evaluator::expr_equal(a, b) => {
        square_of_logarithm(a, var)?
      }
      _ => return None,
    };
    let exponent = plus2(
      plus(power),
      plus(vec![
        times2(s.step.clone(), id_expr(K)),
        s.first.clone(),
        int(1),
      ]),
    );
    let first = eval(&substitute_variable(&exponent, K, &int(s.from)));
    if expr_to_rational(&first)?.0 <= 0 {
      return None;
    }
    let summand = times(vec![
      times(constants),
      s.coefficient,
      int(if logs % 2 == 0 { 1 } else { -1 }),
      call1("Factorial", int(logs)),
      pow2(exponent, int(-logs - 1)),
    ]);
    // Sums from the same index are taken together.
    match groups.iter_mut().find(|g| as_int(&g.1) == Some(s.from)) {
      Some(g) => g.0.push(summand),
      None => groups.push((vec![summand], int(s.from))),
    }
  }
  if groups.is_empty() {
    return None;
  }
  let mut parts = Vec::new();
  if !plain.is_empty() {
    let range = Expr::List(vec![id_expr(var), int(0), int(1)].into());
    parts.push(ev("Integrate", vec![plus(plain), range]));
  }
  for (summands, from) in groups {
    let whole = eval(&plus(summands.clone()));
    let value = infinite_sum(&whole, K, &from).or_else(|| {
      let each = collect_additive_terms(&expanded(whole.clone()))
        .iter()
        .map(|s| infinite_sum(s, K, &from))
        .collect::<Option<Vec<_>>>()?;
      Some(plus(each))
    })?;
    parts.push(value);
  }
  finished(&plus(parts))
}

/// `∫_0^1 x^s EllipticK[x^p]` and with `EllipticE`, by the moments `K_n` of
/// the modulus `k`, `n^2 K_n == 1 + (n - 1)^2 K_(n - 2)`.
fn elliptic_moment(f: &Expr, var: &str) -> Option<Expr> {
  let mut power = (0, 1);
  let mut found = None;
  for g in collect_multiplicative_factors(f) {
    if let Some(u) = unary(&g, "EllipticK").or_else(|| unary(&g, "EllipticE")) {
      let (sign, p) = power_of(u, var)?;
      if sign < 0 || found.is_some() {
        return None;
      }
      found = Some((unary(&g, "EllipticE").is_some(), expr_to_rational(&p)?));
      continue;
    }
    let (base, n) = as_power(&g).unwrap_or((g.clone(), int(1)));
    if !is_var(&base, var) {
      return None;
    }
    power = expr_to_rational(&n)?;
  }
  let (second, (p, q)) = found?;
  // `x = k^(2/p)`
  let n = eval(&minus2(
    times2(
      make_rational(2 * q, p),
      make_rational(power.0 + power.1, power.1),
    ),
    int(1),
  ));
  let n = as_int(&n).filter(|n| (0..=60).contains(n))?;
  let mut moment = if n % 2 == 0 {
    times2(int(2), id_expr("Catalan"))
  } else {
    int(1)
  };
  for m in (n % 2 + 2..=n).step_by(2) {
    moment = eval(&div2(
      plus2(int(1), times2(int((m - 1) * (m - 1)), moment)),
      int(m * m),
    ));
  }
  if second {
    moment = div2(plus2(int(1), moment), int(n + 2));
  }
  Some(expanded(times2(make_rational(2 * q, p), moment)))
}

/// `Log[1 -+ x^p]^2 = 2 sum (+-1)^k H[k - 1]/k x^(p k)`.
fn square_of_logarithm(e: &Expr, var: &str) -> Option<Series> {
  unary(e, "Log")?;
  let mut s = series_of(e, var)?;
  s.coefficient = expanded(times(vec![
    int(-2),
    s.coefficient,
    minus2(
      call1("HarmonicNumber", id_expr(K)),
      pow2(id_expr(K), int(-1)),
    ),
  ]));
  Some(s)
}
