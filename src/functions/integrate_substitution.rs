//! Antiderivatives by a change of variable.
//!
//! What the rule tables of `Integrate` leave open is rewritten in another
//! variable `u` and integrated there: `u = x^(1/q)` for roots of `x`,
//! `u = Log[x]`, `u = ArcSin[x]`, `u = Tan[x/2]` for rational functions of
//! sine and cosine, and `u = g[x]` whenever the integrand is `h[g[x]] g'[x]`.
//! A few special functions have known primitives.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::math_ast::expr_to_rational;
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, is_polynomial,
};
use crate::helpers::*;
use crate::syntax::{
  BinaryOperator, Expr, UnaryOperator, expr_children, expr_to_string,
  substitute_variable,
};

/// Nested changes of variable.
const MAX_DEPTH: u32 = 3;
/// Inner functions tried as the new variable.
const MAX_KERNELS: usize = 8;
/// The highest root and power handled.
const MAX_DEGREE: i128 = 24;

thread_local! {
  static DEPTH: Cell<u32> = const { Cell::new(0) };
  /// Searches in progress, one inside the other.
  static SEARCHES: Cell<u32> = const { Cell::new(0) };
  /// What found no primitive during the outermost search, with the nesting
  /// depths (of substitutions, of integrations by parts) it was tried at.
  static FAILED: RefCell<HashMap<String, Vec<(u32, u32)>>> =
    RefCell::new(HashMap::new());
}

/// Run the search for a primitive of `f`, unless the same one already failed
/// within the outermost search with at least as much depth left. The rules
/// reach one integrand along many paths, and each failure is as expensive as
/// all searches nested in it.
pub(crate) fn unless_failed(
  search: &str,
  f: &Expr,
  var: &str,
  parts_depth: u32,
  run: impl FnOnce() -> Option<Expr>,
) -> Option<Expr> {
  struct Nested;
  impl Drop for Nested {
    fn drop(&mut self) {
      let outer = SEARCHES.with(Cell::get) - 1;
      SEARCHES.with(|n| n.set(outer));
      if outer == 0 {
        FAILED.with(|failed| failed.borrow_mut().clear());
      }
    }
  }
  SEARCHES.with(|n| n.set(n.get() + 1));
  let _nested = Nested;
  let key = format!("{search} {var} {}", expr_to_string(f));
  let depth = DEPTH.with(Cell::get);
  let failed_before = FAILED.with(|failed| {
    failed.borrow().get(&key).is_some_and(|at| {
      at.iter()
        .any(|&(d, parts)| d <= depth && parts <= parts_depth)
    })
  });
  if failed_before {
    return None;
  }
  let found = run();
  if found.is_none() {
    FAILED.with(|failed| {
      failed
        .borrow_mut()
        .entry(key)
        .or_default()
        .push((depth, parts_depth));
    });
  }
  found
}

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

fn apply(head: &str, e: Expr) -> Option<Expr> {
  eval(&call1(head, e))
}

fn same(a: &Expr, b: &Expr) -> bool {
  crate::evaluator::expr_equal(a, b)
}

/// The base and exponent of a power, `Sqrt[b]` and `1/b` included.
fn power(e: &Expr) -> Option<(Expr, Expr)> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left.as_ref().clone(), right.as_ref().clone())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some((args[0].clone(), make_half()))
    }
    _ => None,
  }
}

fn make_half() -> Expr {
  call("Rational", vec![Expr::Integer(1), Expr::Integer(2)])
}

/// Rebuild `e` with `replace` applied to every part from the top down.
fn rewrite(e: &Expr, replace: &dyn Fn(&Expr) -> Option<Expr>) -> Expr {
  if let Some(new) = replace(e) {
    return new;
  }
  match e {
    Expr::FunctionCall { name, args } => {
      call(name, args.iter().map(|a| rewrite(a, replace)).collect())
    }
    Expr::BinaryOp { op, left, right } => Expr::BinaryOp {
      op: *op,
      left: Box::new(rewrite(left, replace)),
      right: Box::new(rewrite(right, replace)),
    },
    Expr::UnaryOp { op, operand } => Expr::UnaryOp {
      op: *op,
      operand: Box::new(rewrite(operand, replace)),
    },
    other => other.clone(),
  }
}

/// The primitive of `f` in `u`, if `Integrate` finds one, with a numeric
/// factor multiplied into a sum: `2 (u - ArcTan[u])` is `2 u - 2 ArcTan[u]`.
fn primitive(f: &Expr, u: &str) -> Option<Expr> {
  let parts_depth = crate::functions::calculus_ast::by_parts_depth();
  unless_failed("Integrate", f, u, parts_depth, || full_primitive(f, u))
}

fn full_primitive(f: &Expr, u: &str) -> Option<Expr> {
  let found = eval(&call("Integrate", vec![f.clone(), id_expr(u)]))?;
  if mentions(&found, "Integrate") || mentions(&found, "RootSum") {
    return None;
  }
  without_constants(&distributed(found), u)
}

/// The sum without the terms free of `u`, which an antiderivative may drop.
fn without_constants(e: &Expr, u: &str) -> Option<Expr> {
  let terms = collect_additive_terms(e);
  if terms.len() < 2 {
    return Some(e.clone());
  }
  eval(&plus(
    terms
      .into_iter()
      .filter(|t| !is_constant_wrt(t, u))
      .collect(),
  ))
}

/// `c Log[p + q u] - c Log[p - q u]` as `2 c ArcTanh[q u/p]`.
fn with_area_tangents(e: &Expr, u: &str) -> Expr {
  let mut terms = collect_additive_terms(e);
  // `(coefficient, constant term, slope)` of a logarithm.
  let logarithm = |t: &Expr| -> Option<(Expr, Expr, Expr)> {
    let mut factors = collect_multiplicative_factors(t);
    let i = factors.iter().position(|f| {
      matches!(f, Expr::FunctionCall { name, args }
        if name == "Log" && args.len() == 1)
    })?;
    let Expr::FunctionCall { args, .. } = &factors[i] else {
      return None;
    };
    let (slope, start) = linear(&args[0], u)?;
    factors.remove(i);
    let coefficient = eval(&times(factors))?;
    is_constant_wrt(&coefficient, u).then_some((coefficient, start, slope))
  };
  for i in 0..terms.len() {
    for j in 0..i {
      let (Some((ci, pi, qi)), Some((cj, pj, qj))) =
        (logarithm(&terms[i]), logarithm(&terms[j]))
      else {
        continue;
      };
      let opposite = |a: &Expr, b: &Expr| {
        matches!(eval(&plus2(a.clone(), b.clone())), Some(Expr::Integer(0)))
      };
      if !opposite(&ci, &cj)
        || matches!(pi, Expr::Integer(0))
        || !((same(&pi, &pj) && opposite(&qi, &qj))
          || (opposite(&pi, &pj) && same(&qi, &qj)))
      {
        continue;
      }
      let ratio = div2(times2(qi, id_expr(u)), pi);
      let Some(pair) =
        eval(&times(vec![Expr::Integer(2), ci, call1("ArcTanh", ratio)]))
      else {
        continue;
      };
      terms.remove(i);
      terms.remove(j);
      terms.push(pair);
      return eval(&plus(terms)).unwrap_or_else(|| e.clone());
    }
  }
  e.clone()
}

fn distributed(e: Expr) -> Expr {
  let factors = collect_multiplicative_factors(&e);
  if let [c, sum] = factors.as_slice()
    && crate::functions::predicate_ast::is_numeric_q(c)
    && collect_additive_terms(sum).len() > 1
    && let Some(expanded) = eval(&plus(
      collect_additive_terms(sum)
        .into_iter()
        .map(|t| distributed(times2(c.clone(), t)))
        .collect(),
    ))
  {
    return expanded;
  }
  e
}

fn mentions(e: &Expr, head: &str) -> bool {
  matches!(e, Expr::FunctionCall { name, .. } if name == head)
    || expr_children(e).into_iter().any(|c| mentions(c, head))
}

/// `a x + b` as `(a, b)`.
fn linear(e: &Expr, var: &str) -> Option<(Expr, Expr)> {
  if is_constant_wrt(e, var) {
    return None;
  }
  let slope = eval(&call("D", vec![e.clone(), id_expr(var)]))?;
  if !is_constant_wrt(&slope, var) {
    return None;
  }
  let start = eval(&substitute_variable(e, var, &Expr::Integer(0)))?;
  Some((slope, start))
}

/// When a change of variable is tried.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Stage {
  /// The integrand is all there is, not a term of a sum: forms collected over
  /// one denominator.
  Whole,
  /// Ahead of all other rules: families with a form of their own.
  First,
  /// Ahead of integration by parts, which would not end well.
  BeforeParts,
  /// After every other rule.
  Last,
}

/// Which integrals `by_parts` takes on, by the form they are written in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
  /// Over one denominator, functions collected: `(-x + (1 + x^2)*ArcTan[x])/2`.
  Collected,
  /// As a plain sum of terms.
  Expanded,
  /// Those that nothing else finds.
  Other,
}

/// Whether `f` is an ordinary formula of moderate degree. A series is
/// integrated elsewhere, and `x^(10^20)` has no use for coefficient lists.
fn suits(f: &Expr, var: &str) -> bool {
  match f {
    Expr::FunctionCall { name, .. } if name == "SeriesData" => return false,
    Expr::List(_) => return false,
    _ => {}
  }
  if let Some((base, exponent)) = power(f)
    && !is_constant_wrt(&base, var)
  {
    let moderate = match &exponent {
      Expr::Integer(n) => n.unsigned_abs() <= 64,
      Expr::BigInteger(_) => false,
      _ => true,
    };
    if !moderate {
      return false;
    }
  }
  crate::syntax::expr_children(f)
    .into_iter()
    .all(|c| suits(c, var))
}

/// `Sin[x] (Cos[x] + Sin[x])` term by term.
fn by_distribution(f: &Expr, var: &str) -> Option<Expr> {
  let factors = collect_multiplicative_factors(f);
  let wave = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if args.len() == 1
        && matches!(name.as_str(), "Sin" | "Cos" | "Tan" | "Cot" | "Sec" | "Csc"))
  };
  let sum_of_waves = |e: &Expr| {
    let terms = collect_additive_terms(e);
    terms.len() > 1
      && terms.iter().all(|t| {
        collect_multiplicative_factors(t)
          .iter()
          .all(|p| wave(p) || is_constant_wrt(p, var))
      })
  };
  if factors.len() < 2
    || !factors.iter().any(sum_of_waves)
    || !factors
      .iter()
      .all(|p| wave(p) || sum_of_waves(p) || is_constant_wrt(p, var))
  {
    return None;
  }
  collect_additive_terms(&apply("Expand", f.clone())?)
    .iter()
    .map(|t| primitive(t, var))
    .collect::<Option<Vec<_>>>()
    .map(plus)
}

/// Whether a sum with trigonometric functions stands in the denominator.
fn divides_by_sum_of_waves(f: &Expr) -> bool {
  if let Some((base, exponent)) = power(f)
    && matches!(exponent, Expr::Integer(n) if n < 0)
    && collect_additive_terms(&base).len() > 1
    && [
      "Sin", "Cos", "Tan", "Cot", "Sec", "Csc", "Sinh", "Cosh", "Tanh", "Coth",
      "Sech", "Csch",
    ]
    .iter()
    .any(|h| mentions(&base, h))
  {
    return true;
  }
  matches!(f, Expr::BinaryOp {
      op: crate::syntax::BinaryOperator::Divide,
      right,
      ..
    } if divides_by_sum_of_waves(&pow(right.as_ref().clone(), Expr::Integer(-1))))
    || crate::syntax::expr_children(f)
      .into_iter()
      .any(divides_by_sum_of_waves)
}

/// `Integrate[f, var]` by a change of variable. `None` when none helps.
pub fn integrate_by_substitution(
  f: &Expr,
  var: &str,
  stage: Stage,
) -> Option<Expr> {
  let depth = DEPTH.with(Cell::get);
  if depth >= MAX_DEPTH || is_constant_wrt(f, var) {
    return None;
  }
  DEPTH.with(|d| d.set(depth + 1));
  let snapshot = crate::snapshot_warnings();
  crate::push_quiet();
  let result = match stage {
    // (Leaving early would keep the depth and the silence.)
    _ if !suits(f, var) => None,
    Stage::Whole => by_parts(f, var, Form::Collected),
    Stage::First => by_distribution(f, var)
      .or_else(|| logarithm_powers(f, var))
      .or_else(|| wave_and_hyperbolic(f, var))
      .or_else(|| by_parts(f, var, Form::Expanded))
      .or_else(|| quadratic_radical(f, var))
      .or_else(|| quartic_binomial(f, var))
      .or_else(|| by_multiple_angles(f, var)),
    Stage::BeforeParts => known_primitive(f, var)
      .or_else(|| by_root(f, var))
      .or_else(|| by_inner_function(f, var))
      .or_else(|| {
        divides_by_sum_of_waves(f)
          .then(|| by_tangent(f, var).or_else(|| by_half_angle(f, var)))
          .flatten()
      }),
    Stage::Last => known_primitive(f, var)
      .or_else(|| by_root(f, var))
      .or_else(|| by_inner_function(f, var))
      .or_else(|| by_logarithm(f, var))
      .or_else(|| by_inverse_sine(f, var))
      .or_else(|| by_parts(f, var, Form::Other))
      .or_else(|| exponential_wave(f, var))
      .or_else(|| by_tangent(f, var))
      .or_else(|| by_half_angle(f, var)),
  };
  crate::pop_quiet();
  crate::restore_warnings(snapshot);
  DEPTH.with(|d| d.set(depth));
  result.and_then(|r| eval(&r))
}

/// Primitives of special functions of a linear argument, and those that are
/// dilogarithms.
fn known_primitive(f: &Expr, var: &str) -> Option<Expr> {
  if let Some(primitive) =
    crate::functions::bessel_primitives::bessel_primitive(f, var)
  {
    return Some(primitive);
  }
  let (constant, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|factor| is_constant_wrt(factor, var));
  let scaled = |e: Expr| {
    let mut factors = constant.clone();
    factors.push(e);
    times(factors)
  };
  let x = id_expr(var);
  match dependent.as_slice() {
    [Expr::FunctionCall { name, args }] => {
      let argument = args.last()?;
      let (slope, _) = linear(argument, var)?;
      let u = argument.clone();
      let order = match args.as_slice() {
        [Expr::Integer(n), _] => Some(*n),
        _ => None,
      };
      let value = match (name.as_str(), order) {
        ("BesselJ", Some(1)) => neg(call("BesselJ", vec![Expr::Integer(0), u])),
        ("BesselY", Some(1)) => neg(call("BesselY", vec![Expr::Integer(0), u])),
        ("BesselK", Some(1)) => neg(call("BesselK", vec![Expr::Integer(0), u])),
        ("BesselI", Some(1)) => call("BesselI", vec![Expr::Integer(0), u]),
        ("BesselJ" | "BesselI", Some(0)) => {
          let quarter = call(
            "Rational",
            vec![
              Expr::Integer(if name == "BesselJ" { -1 } else { 1 }),
              Expr::Integer(4),
            ],
          );
          times2(
            u.clone(),
            call(
              "HypergeometricPFQ",
              vec![
                Expr::List(vec![make_half()].into()),
                Expr::List(
                  vec![
                    Expr::Integer(1),
                    call("Rational", vec![Expr::Integer(3), Expr::Integer(2)]),
                  ]
                  .into(),
                ),
                times2(quarter, pow(u, Expr::Integer(2))),
              ],
            ),
          )
        }
        ("PolyGamma", Some(0)) => call1("LogGamma", u),
        ("PolyGamma", Some(n)) if n > 0 => {
          call("PolyGamma", vec![Expr::Integer(n - 1), u])
        }
        _ => return None,
      };
      Some(scaled(div2(value, slope)))
    }
    [a, b] => {
      let logarithm = |e: &Expr| match e {
        Expr::FunctionCall { name, args }
          if name == "Log" && args.len() == 1 =>
        {
          Some(args[0].clone())
        }
        _ => None,
      };
      let (argument, other) = match (logarithm(a), logarithm(b)) {
        (Some(p), None) => (p, b),
        (None, Some(p)) => (p, a),
        _ => return None,
      };
      let (base, exponent) = power(other)?;
      if !matches!(exponent, Expr::Integer(-1)) {
        return None;
      }
      if same(&base, &x) {
        // Log[1 + c x^n]/x
        let inner = eval(&minus2(argument, Expr::Integer(1)))?;
        let n = eval(&call("Exponent", vec![inner.clone(), x.clone()]))?;
        let Expr::Integer(degree) = n else {
          return None;
        };
        let c = eval(&div2(inner.clone(), pow(x, n.clone())))?;
        if degree < 1 || !is_constant_wrt(&c, var) {
          return None;
        }
        return Some(scaled(neg(div2(
          call("PolyLog", vec![Expr::Integer(2), neg(inner)]),
          n,
        ))));
      }
      // Log[x]/(a + b x)
      if !same(&argument, &x) {
        return None;
      }
      let (slope, start) = linear(&base, var)?;
      if matches!(start, Expr::Integer(0)) {
        return None;
      }
      let ratio = eval(&div2(times2(slope.clone(), x.clone()), start))?;
      Some(scaled(div2(
        plus2(
          times2(
            call1("Log", x),
            call1("Log", plus2(Expr::Integer(1), ratio.clone())),
          ),
          call("PolyLog", vec![Expr::Integer(2), neg(ratio)]),
        ),
        slope,
      )))
    }
    _ => None,
  }
}

/// `x` stands under roots `(a x + b)^(p/q)`: `u = (a x + b)^(1/q)`.
fn by_root(f: &Expr, var: &str) -> Option<Expr> {
  fn collect(
    e: &Expr,
    var: &str,
    base: &mut Option<Expr>,
    q: &mut i128,
  ) -> Option<()> {
    if let Some((b, exponent)) = power(e)
      && let Some((_, d)) = expr_to_rational(&exponent)
      && d > 1
      && !is_constant_wrt(&b, var)
    {
      linear(&b, var)?;
      if base.as_ref().is_some_and(|seen| !same(seen, &b)) {
        return None;
      }
      *base = Some(b);
      *q = *q / gcd(*q, d) * d;
      return Some(());
    }
    expr_children(e)
      .into_iter()
      .try_for_each(|c| collect(c, var, base, q))
  }
  let mut base = None;
  let mut q = 1;
  collect(f, var, &mut base, &mut q)?;
  let base = base?;
  if q > MAX_DEGREE {
    return None;
  }
  let (slope, start) = linear(&base, var)?;
  let u_name = format!("{var}$root");
  let u = id_expr(&u_name);
  let replaced = rewrite(f, &|e| {
    let (b, exponent) = power(e)?;
    let (p, d) = expr_to_rational(&exponent)?;
    (d > 1 && same(&b, &base))
      .then(|| pow(u.clone(), Expr::Integer(p * (q / d))))
  });
  let x = div2(
    minus2(pow(u.clone(), Expr::Integer(q)), start),
    slope.clone(),
  );
  let inner = eval(&times(vec![
    substitute_variable(&replaced, var, &x),
    div2(Expr::Integer(q), slope),
    pow(u.clone(), Expr::Integer(q - 1)),
  ]))?;
  let rational = apply("Cancel", inner.clone()).unwrap_or(inner);
  if !matches!(&base, Expr::Identifier(_))
    && let Some(product) =
      radical_times_polynomial(&rational, &u_name, &base, q, var)
  {
    return Some(product);
  }
  let found = with_area_tangents(&primitive(&rational, &u_name)?, &u_name);
  let root = pow(
    base.clone(),
    call("Rational", vec![Expr::Integer(1), Expr::Integer(q)]),
  );
  // A whole power of `u` is one of `x`.
  let back = rewrite(&found, &|e| {
    let (b, exponent) = power(e)?;
    let Expr::Integer(n) = exponent else {
      return None;
    };
    (matches!(&b, Expr::Identifier(name) if *name == u_name))
      .then(|| pow(base.clone(), rational_expr(n, q)))
  });
  Some(substitute_variable(&back, &u_name, &root))
}

/// The integral of a Laurent polynomial in `u = (a x + b)^(1/q)` as one power
/// of `a x + b` times a polynomial: in `x`, or in `1 + x` itself when that has
/// two terms (`(2*(1 + x)^(3/2)*(-5 + 3*(1 + x)))/15`).
fn radical_times_polynomial(
  integrand: &Expr,
  u: &str,
  base: &Expr,
  q: i128,
  var: &str,
) -> Option<Expr> {
  let expanded = apply("Expand", integrand.clone())?;
  let mut terms: Vec<(i128, Expr)> = Vec::new();
  for term in collect_additive_terms(&expanded) {
    let Expr::Integer(n) =
      eval(&call("Exponent", vec![term.clone(), id_expr(u)]))?
    else {
      return None;
    };
    let c = eval(&div2(term, pow(id_expr(u), Expr::Integer(n))))?;
    if !is_constant_wrt(&c, u) || n == -1 {
      return None;
    }
    terms.push((n + 1, eval(&div2(c, Expr::Integer(n + 1)))?));
  }
  let lowest = terms.iter().map(|(n, _)| *n).min()?;
  if terms.iter().any(|(n, _)| (n - lowest) % q != 0) {
    return None;
  }
  let polynomial = |x: &Expr| {
    plus(
      terms
        .iter()
        .map(|(n, c)| {
          times2(c.clone(), pow(x.clone(), Expr::Integer((n - lowest) / q)))
        })
        .collect(),
    )
  };
  let power = pow(base.clone(), rational_expr(lowest, q));
  let (slope, _) = linear(base, var)?;
  let (content, rest) = if terms.len() == 2 && matches!(slope, Expr::Integer(1))
  {
    let placeholder = id_expr(u);
    let (c, rest) = content_and_rest(&polynomial(&placeholder))?;
    (c, substitute_variable(&rest, u, base))
  } else {
    content_and_rest(&apply("Expand", polynomial(base))?)?
  };
  Some(times(vec![content, power, rest]))
}

/// `6 - 4 x` as `(-2, -3 + 2 x)`: the content signed so that the highest term
/// is positive.
fn content_and_rest(polynomial: &Expr) -> Option<(Expr, Expr)> {
  let polynomial = eval(polynomial)?;
  if let Expr::List(parts) =
    &eval(&call1("FactorTermsList", polynomial.clone()))?
    && let [content, rest] = parts.as_slice()
  {
    return Some((content.clone(), rest.clone()));
  }
  Some((Expr::Integer(1), polynomial))
}

fn rational_expr(n: i128, d: i128) -> Expr {
  div2(Expr::Integer(n), Expr::Integer(d))
}

fn gcd(a: i128, b: i128) -> i128 {
  if b == 0 { a } else { gcd(b, a % b) }
}

/// The parts of `e` that could be the new variable.
fn kernels(e: &Expr, var: &str, out: &mut Vec<Expr>) {
  if is_constant_wrt(e, var) || matches!(e, Expr::Identifier(_)) {
    return;
  }
  let arithmetic = matches!(
    e,
    Expr::FunctionCall { name, .. } if name == "Plus" || name == "Times"
  ) || matches!(
    e,
    Expr::BinaryOp { op, .. } if *op != BinaryOperator::Power
  ) || matches!(e, Expr::UnaryOp { .. });
  if !arithmetic && !out.iter().any(|o| same(o, e)) {
    match power(e) {
      // `x^4` is a power of `x^2` as well.
      Some((base, Expr::Integer(n))) if matches!(base, Expr::Identifier(_)) => {
        for k in 2..=n.unsigned_abs() as i128 {
          if n % k == 0 {
            let g = pow(base.clone(), Expr::Integer(k));
            if !out.iter().any(|o| same(o, &g)) {
              out.push(g);
            }
          }
        }
      }
      Some((_, Expr::Integer(_))) => {}
      _ => out.push(e.clone()),
    }
  }
  for child in expr_children(e) {
    kernels(child, var, out);
  }
}

/// `f = h[g[x]] g'[x]` for a function `g` in it.
fn by_inner_function(f: &Expr, var: &str) -> Option<Expr> {
  let mut candidates = Vec::new();
  kernels(f, var, &mut candidates);
  let u_name = format!("{var}$inner");
  let u = id_expr(&u_name);
  for g in candidates.into_iter().take(MAX_KERNELS) {
    if linear(&g, var).is_some() {
      continue;
    }
    let slope = eval(&call("D", vec![g.clone(), id_expr(var)]))?;
    if mentions(&slope, "Derivative") {
      continue;
    }
    let Some(rest) = eval(&div2(f.clone(), slope))
      .and_then(|quotient| apply("Cancel", quotient))
    else {
      continue;
    };
    let in_u = rewrite(&rest, &|e| in_terms_of(e, &g, &u));
    if !is_constant_wrt(&in_u, var) {
      continue;
    }
    let Some(in_u) = eval(&in_u) else {
      continue;
    };
    if let Some(found) = primitive(&in_u, &u_name) {
      // `u Log[u] - u`, not `u (-1 + Log[u])`.
      let found = if mentions(&found, "Log") {
        apply("Expand", found)?
      } else {
        found
      };
      let back = eval(&substitute_variable(&found, &u_name, &g))?;
      return without_constants(&back, var);
    }
  }
  None
}

/// `e` as an expression in `u` where it is a function of `u = g`.
fn in_terms_of(e: &Expr, g: &Expr, u: &Expr) -> Option<Expr> {
  if same(e, g) {
    return Some(u.clone());
  }
  let (base, exponent) = power(e)?;
  // `x^4` is `u^2` for `u = x^2`.
  if let Some((g_base, Expr::Integer(k))) = power(g)
    && same(&base, &g_base)
    && let Expr::Integer(n) = exponent
    && n % k == 0
  {
    return Some(pow(u.clone(), Expr::Integer(n / k)));
  }
  // `Cos[x]^2` is `1 - u^2` for `u = Sin[x]`, and the other way around.
  let circular = |e: &Expr| match e {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh")
        .then(|| (name.clone(), args[0].clone()))
    }
    _ => None,
  };
  let Expr::Integer(n) = exponent else {
    return None;
  };
  let ((outer, a), (inner, b)) = (circular(&base)?, circular(g)?);
  if n % 2 != 0 || !same(&a, &b) {
    return None;
  }
  let square = pow(u.clone(), Expr::Integer(2));
  let one = Expr::Integer(1);
  let other = match (outer.as_str(), inner.as_str()) {
    ("Cos", "Sin") | ("Sin", "Cos") => minus2(one, square),
    ("Cosh", "Sinh") => plus2(one, square),
    ("Sinh", "Cosh") => minus2(square, one),
    _ => return None,
  };
  Some(pow(other, Expr::Integer(n / 2)))
}

/// `x` and `Log[x]`: `x = E^u`.
fn by_logarithm(f: &Expr, var: &str) -> Option<Expr> {
  let x = id_expr(var);
  let logarithm = call1("Log", x.clone());
  if !mentions(f, "Log") {
    return None;
  }
  let u_name = format!("{var}$log");
  let u = id_expr(&u_name);
  let replaced = rewrite(f, &|e| same(e, &logarithm).then(|| u.clone()));
  if mentions(&replaced, "Log") {
    return None;
  }
  let exponential = pow(const_expr("E"), u.clone());
  let inner = eval(&times2(
    substitute_variable(&replaced, var, &exponential),
    exponential,
  ))?;
  let found = primitive(&inner, &u_name)?;
  // `E^(n u)` is `x^n`.
  let back = rewrite(&found, &|e| {
    let (base, exponent) = power(e)?;
    if !matches!(&base, Expr::Constant(c) if c == "E") {
      return None;
    }
    let (slope, start) = linear(&exponent, &u_name)?;
    matches!(start, Expr::Integer(0)).then(|| pow(x.clone(), slope))
  });
  apply("Expand", substitute_variable(&back, &u_name, &logarithm))
}

/// Powers of `ArcSin[x]` or `ArcCos[x]` with polynomials in `x`:
/// `x = Sin[u]`.
fn by_inverse_sine(f: &Expr, var: &str) -> Option<Expr> {
  let x = id_expr(var);
  for (inverse, direct, slope) in [
    ("ArcSin", "Sin", call1("Cos", id_expr("u"))),
    ("ArcCos", "Cos", neg(call1("Sin", id_expr("u")))),
  ] {
    if !mentions(f, inverse) {
      continue;
    }
    let g = call1(inverse, x.clone());
    let u_name = format!("{var}$arc");
    let u = id_expr(&u_name);
    let replaced = rewrite(f, &|e| same(e, &g).then(|| u.clone()));
    if mentions(&replaced, inverse) || !is_polynomial(&replaced, var) {
      return None;
    }
    let inner = eval(&times2(
      substitute_variable(&replaced, var, &call1(direct, u.clone())),
      substitute_variable(&slope, "u", &u),
    ))?;
    let found = primitive(&inner, &u_name)?;
    return apply("Expand", substitute_variable(&found, &u_name, &g));
  }
  None
}

/// `x^n Log[p[x]]` and `x^n ArcTan[p[x]]`, whose derivative is algebraic, and
/// `E^(a x)/x^n`, `Sin[a x]/x^n`, … down to `n = 1`. With `collected`, only
/// those that wolframscript collects over one denominator, in that form.
fn by_parts(f: &Expr, var: &str, form: Form) -> Option<Expr> {
  let x = id_expr(var);
  let (constant, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|factor| is_constant_wrt(factor, var));
  let is_monomial = |e: &Expr| {
    if same(e, &x) {
      return Some(1);
    }
    match power(e) {
      Some((base, Expr::Integer(n))) if same(&base, &x) => Some(n),
      _ => None,
    }
  };
  let (n, function) = match dependent.as_slice() {
    [g] => (0, g),
    [a, b] => match (is_monomial(a), is_monomial(b)) {
      (Some(n), None) => (n, b),
      (None, Some(n)) => (n, a),
      _ => return None,
    },
    _ => return None,
  };
  let suitable = match function {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      let inverse = matches!(
        name.as_str(),
        "Log" | "ArcTan" | "ArcCot" | "ArcTanh" | "ArcCoth"
      );
      let wave = matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh");
      (n >= 0 && inverse && is_polynomial(&args[0], var))
        || (n < -1 && wave && linear(&args[0], var).is_some())
    }
    e => power(e).is_some_and(|(base, exponent)| {
      n < -1 && is_constant_wrt(&base, var) && linear(&exponent, var).is_some()
    }),
  };
  let expanded_form = matches!(function, Expr::FunctionCall { name, args }
  if match (name.as_str(), args.as_slice()) {
    ("ArcTanh" | "ArcCoth", [a]) => same(a, &x),
    ("Log", [a]) => {
      let at_zero = eval(&substitute_variable(a, var, &Expr::Integer(0)));
      linear(a, var).is_some()
        && matches!(at_zero, Some(Expr::Integer(b)) if b != 0 && b != 1)
    }
    _ => false,
  });
  let inverse_sine = matches!(function, Expr::FunctionCall { name, args }
    if matches!(name.as_str(), "ArcSin" | "ArcCos" | "ArcSinh")
      && matches!(args.as_slice(), [a] if same(a, &x)));
  let has_own_form = n >= 1
    && (inverse_sine
      || expanded_form
      || matches!(function, Expr::FunctionCall { name, args }
      if match (name.as_str(), args.as_slice()) {
        ("ArcTan" | "ArcCot", [a]) => same(a, &x),
        ("Log", [a]) => {
          let at_zero = eval(&substitute_variable(a, var, &Expr::Integer(0)));
          matches!(at_zero, Some(Expr::Integer(1)))
        }
        _ => false,
      }));
  if n.abs() > MAX_DEGREE
    || match form {
      Form::Collected => !has_own_form,
      Form::Expanded => !(n >= 1 && expanded_form),
      Form::Other => !suitable,
    }
  {
    return None;
  }
  let raised = div2(pow(x.clone(), Expr::Integer(n + 1)), Expr::Integer(n + 1));
  let slope = eval(&call("D", vec![function.clone(), id_expr(var)]))?;
  let rest = eval(&times2(raised.clone(), slope))?;
  let rest = if n >= 0 {
    apply("Together", rest)?
  } else {
    rest
  };
  let remaining = primitive(&rest, var)?;
  // `Log[-1 + x]` is `Log[1 - x]` but for a constant.
  let remaining = if let Expr::FunctionCall { name, args } = function
    && name == "Log"
  {
    let opposite = apply("Expand", neg(args[0].clone()))?;
    rewrite(&remaining, &|e| match e {
      Expr::FunctionCall { name, args }
        if name == "Log" && args.len() == 1 && same(&args[0], &opposite) =>
      {
        Some(function.clone())
      }
      _ => None,
    })
  } else if inverse_sine {
    // The arcsine is `ArcTan[x/Sqrt[1 - x^2]]`.
    let square = pow(x.clone(), Expr::Integer(2));
    let tangent = eval(&call1(
      "ArcTan",
      div2(
        x.clone(),
        pow(minus2(Expr::Integer(1), square), make_half()),
      ),
    ))?;
    rewrite(&remaining, &|e| {
      same(e, &tangent).then(|| call1("ArcSin", x.clone()))
    })
  } else {
    remaining
  };
  let whole = minus2(times2(raised, function.clone()), remaining);
  let mut factors = constant;
  factors.push(if form != Form::Other && expanded_form {
    without_constants(&apply("Expand", whole)?, var)?
  } else if form == Form::Collected {
    over_one_denominator(&whole, var, true)?
  } else if n == 0 {
    collected_by_function(&with_area_tangents(&whole, var), var)?
  } else {
    whole
  });
  Some(times(factors))
}

/// A sum with the coefficients of each function added up:
/// `-x + (1/2 + x)*Log[1 + 2*x]`.
fn collected_by_function(e: &Expr, var: &str) -> Option<Expr> {
  let mut groups: Vec<(Vec<Expr>, Vec<Expr>)> = Vec::new();
  for term in collect_additive_terms(&apply("Expand", e.clone())?) {
    let (coefficient, functions): (Vec<Expr>, Vec<Expr>) =
      collect_multiplicative_factors(&term)
        .into_iter()
        .partition(|p| is_polynomial(p, var));
    let coefficient = times(coefficient);
    if functions.is_empty() && is_constant_wrt(&coefficient, var) {
      continue;
    }
    match groups.iter_mut().find(|(seen, _)| {
      seen.len() == functions.len()
        && seen.iter().zip(&functions).all(|(a, b)| same(a, b))
    }) {
      Some((_, coefficients)) => coefficients.push(coefficient),
      None => groups.push((functions, vec![coefficient])),
    }
  }
  Some(plus(
    groups
      .into_iter()
      .map(|(mut functions, coefficients)| {
        functions.insert(0, plus(coefficients));
        times(functions)
      })
      .collect(),
  ))
}

/// `Log[a x + b]^k`, and `x^m Log[x]^k` for whole `m < -1`.
fn logarithm_powers(f: &Expr, var: &str) -> Option<Expr> {
  let x = id_expr(var);
  let (constant, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|factor| is_constant_wrt(factor, var));
  let of_logarithm = |e: &Expr| -> Option<(Expr, i128)> {
    let (base, k) = match power(e) {
      Some((base, Expr::Integer(k))) => (base, k),
      Some(_) => return None,
      None => (e.clone(), 1),
    };
    match &base {
      Expr::FunctionCall { name, args } if name == "Log" && args.len() == 1 => {
        Some((args[0].clone(), k))
      }
      _ => None,
    }
  };
  let result = match dependent.as_slice() {
    [g] => {
      let (argument, k) = of_logarithm(g)?;
      if same(&argument, &x) || !(1..=MAX_DEGREE).contains(&k) {
        return None;
      }
      let (slope, _) = linear(&argument, var)?;
      expr_to_rational(&slope)?;
      let scaled = apply("Expand", div2(argument.clone(), slope))?;
      // u Sum[(-1)^(k - j) k!/j! Log[u]^j]
      let mut c = Expr::Integer(1);
      let mut terms = Vec::new();
      for j in (0..=k).rev() {
        terms.push(if j == 0 {
          times2(c.clone(), x.clone())
        } else {
          times(vec![
            c.clone(),
            scaled.clone(),
            pow(call1("Log", argument.clone()), Expr::Integer(j)),
          ])
        });
        c = eval(&times2(c, Expr::Integer(-j)))?;
      }
      plus(terms)
    }
    [a, b] => {
      let (monomial, (argument, k)) = match (of_logarithm(a), of_logarithm(b)) {
        (Some(l), None) => (b, l),
        (None, Some(l)) => (a, l),
        _ => return None,
      };
      let (base, Expr::Integer(m)) = power(monomial)? else {
        return None;
      };
      if !same(&argument, &x)
        || !same(&base, &x)
        || !(-MAX_DEGREE..-1).contains(&m)
        || !(1..=MAX_DEGREE).contains(&k)
      {
        return None;
      }
      // -(k!/n^(k + 1)) x^(-n) Sum[(n Log[x])^j/j!] for n = -1 - m.
      let n = -1 - m;
      let mut series = Vec::new();
      let mut c = Expr::Integer(1);
      for j in 0..=k {
        if j > 0 {
          c = eval(&times2(c, rational_expr(n, j)))?;
        }
        series.push(times2(
          c.clone(),
          pow(call1("Log", x.clone()), Expr::Integer(j)),
        ));
      }
      let factorial = eval(&call1("Factorial", Expr::Integer(k)))?;
      let scale = eval(&div2(
        factorial.clone(),
        pow(Expr::Integer(n), Expr::Integer(k + 1)),
      ))?;
      let top = eval(&call1("Numerator", scale.clone()))?;
      let bottom = times2(
        eval(&call1("Denominator", scale.clone()))?,
        pow(x, Expr::Integer(n)),
      );
      let series = eval(&plus(series))?;
      if matches!(top, Expr::Integer(1)) {
        div2(apply("Expand", neg(series))?, bottom)
      } else if n == 1 || n == k {
        let cleared = apply("Expand", times2(scale, series))?;
        let whole = apply("Together", cleared)?;
        neg(div2(whole, pow(id_expr(var), Expr::Integer(n))))
      } else {
        neg(div2(times2(top, series), bottom))
      }
    }
    _ => return None,
  };
  let mut factors = constant;
  factors.push(result);
  Some(times(factors))
}

/// `Sin[a x] Sinh[b x]` and its kin.
fn wave_and_hyperbolic(f: &Expr, var: &str) -> Option<Expr> {
  let (constant, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|factor| is_constant_wrt(factor, var));
  let [first, second] = dependent.as_slice() else {
    return None;
  };
  let of = |heads: [&str; 2]| {
    [first, second].into_iter().find_map(|e| match e {
      Expr::FunctionCall { name, args }
        if args.len() == 1 && heads.contains(&name.as_str()) =>
      {
        Some((name == heads[0], args[0].clone()))
      }
      _ => None,
    })
  };
  let (is_sine, u) = of(["Sin", "Cos"])?;
  let (is_sinh, v) = of(["Sinh", "Cosh"])?;
  let ((a, _), (b, _)) = (linear(&u, var)?, linear(&v, var)?);
  // The derivative of `wave hyperbolic` pairs: with W' = s a W~ and H' = b H~,
  // Integrate[W H] = (b W H~ - s a W~ H)/(a^2 + b^2).
  let wave = |sine: bool| call1(if sine { "Sin" } else { "Cos" }, u.clone());
  let hyperbolic =
    |sinh: bool| call1(if sinh { "Sinh" } else { "Cosh" }, v.clone());
  let sign = Expr::Integer(if is_sine { -1 } else { 1 });
  let square = plus2(
    pow(a.clone(), Expr::Integer(2)),
    pow(b.clone(), Expr::Integer(2)),
  );
  let mut factors = constant;
  factors.push(plus2(
    div2(
      times(vec![b, wave(is_sine), hyperbolic(!is_sinh)]),
      square.clone(),
    ),
    div2(
      times(vec![sign, a, wave(!is_sine), hyperbolic(is_sinh)]),
      square,
    ),
  ));
  Some(times(factors))
}

/// A sum of polynomials times functions over the common denominator of its
/// coefficients, terms with the same function collected, constants dropped:
/// `(-x + (1 + x^2)*ArcTan[x])/2`.
fn over_one_denominator(e: &Expr, var: &str, factor: bool) -> Option<Expr> {
  let mut groups: Vec<(Vec<Expr>, Vec<Expr>)> = Vec::new();
  for term in collect_additive_terms(&apply("Expand", e.clone())?) {
    let (coefficient, functions): (Vec<Expr>, Vec<Expr>) =
      collect_multiplicative_factors(&term)
        .into_iter()
        .partition(|p| is_polynomial(p, var));
    let coefficient = times(coefficient);
    if functions.is_empty() && is_constant_wrt(&coefficient, var) {
      continue;
    }
    match groups.iter_mut().find(|(seen, _)| {
      seen.len() == functions.len()
        && seen.iter().zip(&functions).all(|(a, b)| same(a, b))
    }) {
      Some((_, coefficients)) => coefficients.push(coefficient),
      None => groups.push((functions, vec![coefficient])),
    }
  }
  let mut denominator = 1;
  let mut parts = Vec::new();
  for (functions, coefficients) in groups {
    let coefficient = eval(&plus(coefficients))?;
    let whole = apply("Together", coefficient.clone())?;
    let Expr::Integer(d) = apply("Denominator", whole)? else {
      return None;
    };
    denominator = denominator / gcd(denominator, d) * d;
    parts.push((functions, coefficient));
  }
  let x = id_expr(var);
  let terms = parts
    .into_iter()
    .map(|(mut functions, coefficient)| {
      let whole =
        apply("Expand", times2(Expr::Integer(denominator), coefficient))?;
      let shown = if !factor {
        whole
      } else if !functions.is_empty() {
        apply("FactorTerms", whole)?
      } else if collect_additive_terms(&whole).len() <= 2 {
        apply("Factor", whole)?
      } else {
        let inner = apply("Expand", div2(whole, x.clone()))?;
        let opposite = eval(&neg(inner.clone()))?;
        if expr_to_string(&opposite).contains('-') {
          times2(x.clone(), inner)
        } else {
          neg(times2(x.clone(), opposite))
        }
      };
      functions.insert(0, shown);
      Some(times(functions))
    })
    .collect::<Option<Vec<_>>>()?;
  Some(div2(plus(terms), Expr::Integer(denominator)))
}

/// `P(x) R^(k/2)` for a quadratic `R` and odd `k >= -1`:
/// `Q(x) Sqrt[R]` and a multiple of the integral of `1/Sqrt[R]`.
fn quadratic_radical(f: &Expr, var: &str) -> Option<Expr> {
  let x = id_expr(var);
  let zero = |e: &Expr| matches!(e, Expr::Integer(0));
  let coefficients = |p: &Expr| -> Option<Vec<Expr>> {
    match eval(&call("CoefficientList", vec![p.clone(), x.clone()]))? {
      Expr::List(ref cs) => Some(cs.to_vec()),
      _ => None,
    }
  };
  let mut radical = None;
  let mut constant = Vec::new();
  let mut rest = Vec::new();
  for factor in collect_multiplicative_factors(&eval(f)?) {
    if is_constant_wrt(&factor, var) {
      constant.push(factor);
      continue;
    }
    if let Some((base, exponent)) = power(&factor)
      && let Some((k, 2)) = expr_to_rational(&exponent)
    {
      if radical.is_some() || k < -1 || !is_polynomial(&base, var) {
        return None;
      }
      radical = Some((base, k));
      continue;
    }
    // A parameter in the polynomial is integrated term by term.
    let number = |c: &Expr| expr_to_rational(c).is_some();
    if !is_polynomial(&factor, var)
      || !coefficients(&factor)?.iter().all(number)
    {
      return None;
    }
    rest.push(factor);
  }
  let (base, k) = radical?;
  let quadratic = coefficients(&base)?;
  let [c, b, a] = quadratic.as_slice() else {
    return None;
  };
  if quadratic
    .iter()
    .any(crate::functions::math_ast::contains_inexact_real)
  {
    return None;
  }
  let plain = rest.is_empty();
  let mut numerator = rest;
  numerator.push(pow(base.clone(), Expr::Integer((k + 1) / 2)));
  let mut n = coefficients(&apply("Expand", times(numerator))?)?;
  if n.len() as i128 > MAX_DEGREE {
    return None;
  }
  // `x/Sqrt[1 + x^2]` is better off with `u = x^2`.
  if zero(b) && n.iter().step_by(2).all(zero) {
    return None;
  }
  // `(Q Sqrt[R])' = (Q' R + Q R'/2)/Sqrt[R]`, from the highest power down.
  let mut q = vec![Expr::Integer(0); n.len().saturating_sub(1).max(1)];
  for j in (0..n.len() - 1).rev() {
    let i = j as i128;
    let value = apply(
      "Together",
      div2(n[j + 1].clone(), times2(Expr::Integer(i + 1), a.clone())),
    )?;
    let less = |n: &Expr, factor: Expr| {
      apply("Together", minus2(n.clone(), times2(value.clone(), factor)))
    };
    n[j] = less(&n[j], times2(rational_expr(2 * i + 1, 2), b.clone()))?;
    if j > 0 {
      n[j - 1] = less(&n[j - 1], times2(Expr::Integer(i), c.clone()))?;
    }
    q[j] = value;
  }
  let remaining = n[0].clone();
  let root = pow(base.clone(), make_half());
  // Odd polynomials show their factor `x`, but for `x^2 Sqrt[1 + x^2]`.
  let odd = zero(b) && q.iter().step_by(2).all(zero);
  let kept = !plain
    && k == 1
    && matches!((a, c), (Expr::Integer(1), Expr::Integer(1)))
    && q.len() == 4;
  let algebraic = if q.iter().all(zero) {
    Expr::Integer(0)
  } else {
    let polynomial = plus(
      q.iter()
        .enumerate()
        .map(|(j, c)| {
          times2(c.clone(), pow(x.clone(), Expr::Integer(j as i128)))
        })
        .collect(),
    );
    let polynomial = apply("Together", polynomial)?;
    if odd && !kept {
      let inner = apply("Together", div2(polynomial, x.clone()))?;
      let (content, rest) = content_and_rest(&inner)?;
      times(vec![content, x.clone(), root.clone(), rest])
    } else {
      times2(polynomial, root.clone())
    }
  };
  let kernel = if zero(&remaining) {
    Expr::Integer(0)
  } else {
    inverse_radical([a, b, c], &root, var, plain && k == 1, plain && k == -1)?
  };
  let same_coefficient = |e: &Expr| {
    expr_to_rational(&eval(&call1("Numerator", e.clone()))?)?;
    expr_to_rational(e)
  };
  // Both parts over one denominator when they carry the same number.
  let kernel_part = eval(&times2(remaining.clone(), kernel))?;
  let algebraic = eval(&algebraic)?;
  let number_of = |e: &Expr| {
    collect_multiplicative_factors(e)
      .iter()
      .filter_map(expr_to_rational)
      .fold((1, 1), |(n, d), (p, q)| (n * p, d * q))
  };
  let shared = number_of(&algebraic);
  let whole = if zero(b)
    && shared.1 > 1
    && shared == number_of(&kernel_part)
    && same_coefficient(&remaining).is_some()
  {
    let number = rational_expr(shared.0, shared.1);
    times2(
      number.clone(),
      eval(&plus2(
        eval(&div2(algebraic, number.clone()))?,
        eval(&div2(kernel_part, number))?,
      ))?,
    )
  } else {
    plus2(algebraic, kernel_part)
  };
  constant.push(whole);
  Some(if constant.len() == 1 {
    constant.pop()?
  } else {
    distributed(times(constant))
  })
}

/// The integral of `1/root` for `root = Sqrt[a x^2 + b x + c]`, in the form
/// that goes with it alone, or with `Sqrt[R]` or a polynomial in front.
fn inverse_radical(
  [a, b, c]: [&Expr; 3],
  root: &Expr,
  var: &str,
  is_root: bool,
  alone: bool,
) -> Option<Expr> {
  let x = id_expr(var);
  let one = |e: &Expr| matches!(e, Expr::Integer(1));
  let zero = matches!(b, Expr::Integer(0));
  let value = crate::functions::math_ast::try_eval_to_f64;
  let sqrt = |e: Expr| eval(&pow(e, make_half()));
  let negative = value(a).is_some_and(|v| v < 0.0);
  let size = if negative {
    eval(&neg(a.clone()))?
  } else {
    a.clone()
  };
  let scale = sqrt(size.clone())?;
  let scaled_x = eval(&times2(scale.clone(), x.clone()))?;
  let over_scale = |e: Expr| div2(e, scale.clone());
  if zero {
    if one(c) && (is_root || alone) && (negative || one(a) || alone) {
      let head = if negative { "ArcSin" } else { "ArcSinh" };
      return Some(over_scale(call1(head, scaled_x)));
    }
    if alone && one(&size) {
      return Some(if negative {
        neg(call1(
          "ArcTan",
          div2(
            times2(x.clone(), root.clone()),
            minus2(pow(x, Expr::Integer(2)), c.clone()),
          ),
        ))
      } else {
        call1("Log", plus2(x, root.clone()))
      });
    }
    if alone
      && expr_to_rational(c).is_some_and(|(n, d)| (n > 0) == (d > 0))
      && expr_to_rational(&size).is_some()
    {
      let head = if negative { "ArcSin" } else { "ArcSinh" };
      let ratio = sqrt(eval(&div2(size.clone(), c.clone()))?)?;
      return Some(over_scale(call1(head, times2(ratio, x))));
    }
    let head = if negative { "ArcTan" } else { "ArcTanh" };
    return Some(over_scale(call1(head, div2(scaled_x, root.clone()))));
  }
  let numeric = [a, b, c].iter().all(|e| expr_to_rational(e).is_some());
  if !numeric {
    if negative {
      return None;
    }
    let argument = plus(vec![
      b.clone(),
      times(vec![Expr::Integer(2), a.clone(), x]),
      times(vec![Expr::Integer(-2), scale.clone(), root.clone()]),
    ]);
    return Some(neg(over_scale(call1("Log", argument))));
  }
  let discriminant = eval(&minus2(
    pow(b.clone(), Expr::Integer(2)),
    times(vec![Expr::Integer(4), a.clone(), c.clone()]),
  ))?;
  let spread = sqrt(discriminant)?;
  if expr_to_rational(&spread).is_some() && !matches!(spread, Expr::Integer(0))
  {
    // Rational roots: `x + 3` for `3 - 2 x - x^2`, `1 + 2 x` for
    // `1 + 3 x + 2 x^2`.
    let start = eval(&div2(
      minus2(spread, b.clone()),
      times2(Expr::Integer(2), a.clone()),
    ))?;
    let factor = apply("Together", minus2(x.clone(), start))?;
    let head = if negative { "ArcTan" } else { "ArcTanh" };
    let sign = Expr::Integer(if negative { -2 } else { 2 });
    // `Sqrt[2] Sqrt[R]` is one root.
    let inside = plus(vec![
      c.clone(),
      times2(b.clone(), x.clone()),
      times2(a.clone(), pow(x, Expr::Integer(2))),
    ]);
    let inside = apply("Expand", times2(size.clone(), inside))?;
    let argument = div2(pow(inside, make_half()), times2(size.clone(), factor));
    return Some(times2(sign, over_scale(call1(head, eval(&argument)?))));
  }
  if negative {
    let start = sqrt(c.clone())?;
    if value(c)? <= 0.0 {
      return None;
    }
    return Some(times2(
      Expr::Integer(2),
      over_scale(call1("ArcTan", div2(scaled_x, minus2(root.clone(), start)))),
    ));
  }
  let even =
    matches!(eval(&div2(b.clone(), Expr::Integer(2)))?, Expr::Integer(_))
      && one(a);
  let (constant, slope, factor) = if even {
    (eval(&div2(b.clone(), Expr::Integer(-2)))?, -1, 1)
  } else {
    (eval(&neg(b.clone()))?, -2, 2)
  };
  let argument = plus(vec![
    constant,
    times(vec![Expr::Integer(slope), a.clone(), x]),
    times(vec![Expr::Integer(factor), scale.clone(), root.clone()]),
  ]);
  Some(neg(over_scale(call1("Log", argument))))
}

/// `(c0 + c2 x^2)/(k (x^4 + a))` for a positive number or a symbol `a`, in
/// arctangents and logarithms.
fn quartic_binomial(f: &Expr, var: &str) -> Option<Expr> {
  let x = id_expr(var);
  let numerator = apply("Numerator", f.clone())?;
  let denominator = apply("Denominator", f.clone())?;
  if is_constant_wrt(&denominator, var) || !is_polynomial(&denominator, var) {
    return None;
  }
  let coefficients = |p: &Expr| -> Option<Vec<Expr>> {
    if !is_polynomial(p, var) {
      return None;
    }
    match eval(&call("CoefficientList", vec![p.clone(), x.clone()]))? {
      Expr::List(ref cs) => Some(cs.to_vec()),
      _ => None,
    }
  };
  let zero = |e: &Expr| matches!(e, Expr::Integer(0));
  let bottom = coefficients(&denominator)?;
  let [a0, a1, a2, a3, a4] = bottom.as_slice() else {
    return None;
  };
  if zero(a0) || !zero(a1) || !zero(a2) || !zero(a3) {
    return None;
  }
  let top = coefficients(&numerator)?;
  if top.len() > 4 {
    return None;
  }
  let at = |i: usize| top.get(i).cloned().unwrap_or(Expr::Integer(0));
  let odd = plus2(
    times2(at(1), x.clone()),
    times2(at(3), pow(x.clone(), Expr::Integer(3))),
  );
  let odd = eval(&odd)?;
  if zero(&at(0)) && zero(&at(2)) {
    if !zero(&at(3)) || zero(&at(1)) {
      return None;
    }
    // `x/(a4 x^4 + a0)` in `u = x^2`.
    let u_name = format!("{var}$square");
    let square = pow(id_expr(&u_name), Expr::Integer(2));
    let inner = eval(&div2(
      at(1),
      times2(
        Expr::Integer(2),
        plus2(times2(a4.clone(), square), a0.clone()),
      ),
    ))?;
    let found = primitive(&inner, &u_name)?;
    return Some(substitute_variable(
      &found,
      &u_name,
      &pow(x, Expr::Integer(2)),
    ));
  }
  if !zero(&odd) {
    let even = eval(&plus2(
      at(0),
      times2(at(2), pow(x.clone(), Expr::Integer(2))),
    ))?;
    return Some(plus2(
      primitive(&div2(odd, denominator.clone()), var)?,
      quartic_binomial(&eval(&div2(even, denominator))?, var)?,
    ));
  }
  let a = eval(&div2(a0.clone(), a4.clone()))?;
  let (c0, c2) = (at(0), at(2));
  let number = crate::functions::math_ast::try_eval_to_f64(&a);
  if number.is_some_and(|v| v <= 0.0)
    || (number.is_none() && !matches!(&a, Expr::Identifier(_)))
  {
    return None;
  }
  let half = make_half();
  let root = eval(&pow(a.clone(), half.clone()))?;
  let fourth = eval(&pow(a.clone(), rational_expr(1, 4)))?;
  let sqrt2 = pow(Expr::Integer(2), half);
  let ratio = eval(&div2(times2(sqrt2.clone(), x.clone()), fourth.clone()))?;
  let arctangent = |sign: i128| {
    call1(
      "ArcTan",
      plus2(Expr::Integer(1), times2(Expr::Integer(sign), ratio.clone())),
    )
  };
  // An irrational root of `a` is cleared from the constant term.
  let scale = match (&root, number) {
    (_, None) => Expr::Integer(1),
    (r, _) if expr_to_rational(r).is_some() => {
      let Expr::Integer(d) = apply("Denominator", r.clone())? else {
        return None;
      };
      Expr::Integer(d)
    }
    (r, _) => r.clone(),
  };
  let logarithm = |sign: i128| {
    let argument = plus(vec![
      root.clone(),
      times(vec![
        Expr::Integer(sign),
        sqrt2.clone(),
        fourth.clone(),
        x.clone(),
      ]),
      pow(x.clone(), Expr::Integer(2)),
    ]);
    apply("Expand", times2(scale.clone(), argument))
      .map(|argument| call1("Log", argument))
  };
  // With `s = Sqrt[a]`: the arctangents carry `c0 + c2 s`, the logarithms
  // `c0 - c2 s`.
  let scaled = eval(&times2(c2, root.clone()))?;
  let arc = apply("Simplify", plus2(c0.clone(), scaled.clone()))?;
  let log = apply("Simplify", minus2(c0, scaled))?;
  let mut terms = Vec::new();
  let (arc, log, common) = if zero(&log) {
    (Expr::Integer(1), log, eval(&times2(Expr::Integer(2), arc))?)
  } else if zero(&arc) {
    (arc, Expr::Integer(1), log)
  } else if same(&arc, &log) {
    (Expr::Integer(2), Expr::Integer(1), log)
  } else if same(&eval(&neg(arc.clone()))?, &log) {
    (Expr::Integer(2), Expr::Integer(-1), arc)
  } else {
    (eval(&times2(Expr::Integer(2), arc))?, log, Expr::Integer(1))
  };
  if !zero(&arc) {
    terms.push(times(vec![Expr::Integer(-1), arc.clone(), arctangent(-1)]));
    terms.push(times2(arc, arctangent(1)));
  }
  if !zero(&log) {
    terms.push(times(vec![Expr::Integer(-1), log.clone(), logarithm(-1)?]));
    terms.push(times2(log, logarithm(1)?));
  }
  let factor = eval(&div2(
    common,
    times(vec![
      Expr::Integer(4),
      sqrt2,
      pow(a, rational_expr(3, 4)),
      a4.clone(),
    ]),
  ))?;
  let sum = eval(&plus(terms))?;
  Some(if expr_to_rational(&factor).is_some() {
    distributed(times2(factor, sum))
  } else {
    times2(factor, sum)
  })
}

/// Products of powers of `Sin` and `Cos` (or `Sinh`, `Cosh`) with a
/// polynomial or an exponential, as sums of multiple angles:
/// `x Sin[x]^2`, `Sin[x]^2 Cos[x]^3`, `E^x Cos[x]^2`.
fn by_multiple_angles(f: &Expr, var: &str) -> Option<Expr> {
  let mut waves = Vec::new();
  let mut rest = Vec::new();
  for factor in collect_multiplicative_factors(f) {
    let (base, n) = match power(&factor) {
      Some((base, Expr::Integer(n))) if n > 1 => (base, n),
      _ => (factor.clone(), 1),
    };
    match &base {
      Expr::FunctionCall { name, args }
        if args.len() == 1
          && matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh")
          && linear(&args[0], var).is_some() =>
      {
        waves.push((name.clone(), args[0].clone(), n));
      }
      _ => rest.push(factor),
    }
  }
  let degree: i128 = waves.iter().map(|w| w.2).sum();
  if !(2..=MAX_DEGREE).contains(&degree) {
    return None;
  }
  let hyperbolic =
    |w: &(String, Expr, i128)| matches!(w.0.as_str(), "Sinh" | "Cosh");
  if waves.iter().any(hyperbolic) != waves.iter().all(hyperbolic) {
    return None;
  }
  let dependent: Vec<Expr> = rest
    .iter()
    .filter(|e| !is_constant_wrt(e, var))
    .cloned()
    .collect();
  let exponential = |e: &Expr| {
    power(e).is_some_and(|(base, exponent)| {
      is_constant_wrt(&base, var) && linear(&exponent, var).is_some()
    })
  };
  let plain = dependent.is_empty();
  if plain {
    // `Sin[x]^m Cos[x]` is a power of the sine; the squares of a single
    // function have rules of their own.
    let two_powers = waves.len() == 2 && waves.iter().all(|w| w.2 >= 2);
    let odd_hyperbolic =
      waves.len() == 1 && hyperbolic(&waves[0]) && degree % 2 == 1;
    if !two_powers && !odd_hyperbolic {
      return None;
    }
  } else if !dependent
    .iter()
    .all(|e| is_polynomial(e, var) || exponential(e))
  {
    return None;
  }
  let product = times(
    waves
      .iter()
      .map(|(name, a, n)| pow(call1(name, a.clone()), Expr::Integer(*n)))
      .collect(),
  );
  let reduced = apply("TrigReduce", eval(&product)?)?;
  if same(&reduced, &eval(&product)?) {
    return None;
  }
  let expanded = apply("Expand", times2(times(rest), reduced))?;
  let mut parts = Vec::new();
  for term in collect_additive_terms(&expanded) {
    parts.push(primitive(&term, var)?);
  }
  let whole = apply("Expand", plus(parts))?;
  if plain || dependent.iter().any(&exponential) {
    return if plain {
      Some(whole)
    } else {
      apply("Factor", whole)
    };
  }
  if polynomial_degree(&dependent, var)? >= 2 {
    return over_one_denominator(&whole, var, false);
  }
  Some(whole)
}

fn polynomial_degree(factors: &[Expr], var: &str) -> Option<i128> {
  match eval(&call(
    "Exponent",
    vec![times(factors.to_vec()), id_expr(var)],
  ))? {
    Expr::Integer(n) => Some(n),
    _ => None,
  }
}

/// `p(x) E^(a x) Sin[b x]` and with the cosine:
/// `E^(a x) (P(x) Cos[b x] + Q(x) Sin[b x])`, from the highest power down.
fn exponential_wave(f: &Expr, var: &str) -> Option<Expr> {
  let x = id_expr(var);
  let mut exponential = None;
  let mut wave = None;
  let mut rest = Vec::new();
  for factor in collect_multiplicative_factors(f) {
    match (&factor, power(&factor)) {
      (_, Some((base, exponent)))
        if matches!(&base, Expr::Constant(c) if c == "E")
          && exponential.is_none() =>
      {
        exponential = Some((factor.clone(), linear(&exponent, var)?.0));
      }
      (Expr::FunctionCall { name, args }, _)
        if (name == "Sin" || name == "Cos")
          && args.len() == 1
          && wave.is_none() =>
      {
        wave = Some((name == "Cos", args[0].clone(), linear(&args[0], var)?.0));
      }
      _ if is_polynomial(&factor, var) => rest.push(factor),
      _ => return None,
    }
  }
  let ((exponential, a), (cosine, angle, b)) = (exponential?, wave?);
  let list = eval(&call(
    "CoefficientList",
    vec![apply("Expand", times(rest))?, x.clone()],
  ))?;
  let Expr::List(coefficients) = &list else {
    return None;
  };
  if coefficients.len() as i128 > MAX_DEGREE {
    return None;
  }
  // `(P' + a P + b Q) Cos + (Q' + a Q - b P) Sin` is the integrand.
  let square = eval(&plus2(
    pow(a.clone(), Expr::Integer(2)),
    pow(b.clone(), Expr::Integer(2)),
  ))?;
  let mut p = vec![Expr::Integer(0); coefficients.len() + 1];
  let mut q = p.clone();
  for k in (0..coefficients.len()).rev() {
    let next = Expr::Integer(k as i128 + 1);
    let (mut c, mut s) = (Expr::Integer(0), Expr::Integer(0));
    *(if cosine { &mut c } else { &mut s }) = coefficients[k].clone();
    let c = minus2(c, times2(next.clone(), p[k + 1].clone()));
    let s = minus2(s, times2(next, q[k + 1].clone()));
    p[k] = apply(
      "Together",
      div2(
        minus2(times2(a.clone(), c.clone()), times2(b.clone(), s.clone())),
        square.clone(),
      ),
    )?;
    q[k] = apply(
      "Together",
      div2(
        plus2(times2(b.clone(), c), times2(a.clone(), s)),
        square.clone(),
      ),
    )?;
  }
  let polynomial = |cs: &[Expr]| {
    plus(
      cs.iter()
        .enumerate()
        .map(|(k, c)| {
          times2(c.clone(), pow(x.clone(), Expr::Integer(k as i128)))
        })
        .collect(),
    )
  };
  // The denominator of all coefficients stands under the whole.
  let denominator = apply(
    "Denominator",
    apply(
      "Together",
      plus2(
        polynomial(&p),
        times2(id_expr("System`Private`w"), polynomial(&q)),
      ),
    )?,
  )?;
  let shown =
    |cs: &[Expr]| apply("Factor", times2(denominator.clone(), polynomial(cs)));
  Some(div2(
    times2(
      exponential,
      plus2(
        times2(shown(&p)?, call1("Cos", angle.clone())),
        times2(shown(&q)?, call1("Sin", angle)),
      ),
    ),
    denominator,
  ))
}

/// A rational function of sine and cosine with period `Pi`: `u = Tan[t]`.
fn by_tangent(f: &Expr, var: &str) -> Option<Expr> {
  let angle = common_angle(f, var)?;
  let (slope, _) = linear(&angle, var)?;
  let u_name = format!("{var}$tangent");
  let c_name = format!("{var}$cosine");
  let (u, c) = (id_expr(&u_name), id_expr(&c_name));
  let sine = times2(u.clone(), c.clone());
  let one = Expr::Integer(1);
  let replaced = rewrite(f, &|e| {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    if args.len() != 1 || !same(&args[0], &angle) {
      return None;
    }
    Some(match name.as_str() {
      "Sin" => sine.clone(),
      "Cos" => c.clone(),
      "Tan" => u.clone(),
      "Cot" => div2(one.clone(), u.clone()),
      "Sec" => div2(one.clone(), c.clone()),
      "Csc" => div2(one.clone(), sine.clone()),
      _ => return None,
    })
  });
  let together = apply("Together", replaced)?;
  let mut top = apply("Expand", apply("Numerator", together.clone())?)?;
  let mut bottom = apply("Expand", apply("Denominator", together)?)?;
  let parity = |p: &Expr| -> Option<i128> {
    let flipped = substitute_variable(p, &c_name, &neg(c.clone()));
    let flipped = apply("Expand", flipped)?;
    if same(&flipped, p) {
      Some(0)
    } else if matches!(
      apply("Expand", plus2(flipped, p.clone()))?,
      Expr::Integer(0)
    ) {
      Some(1)
    } else {
      None
    }
  };
  match (parity(&top)?, parity(&bottom)?) {
    (0, 0) => {}
    (1, 1) => {
      top = apply("Expand", times2(top, c.clone()))?;
      bottom = apply("Expand", times2(bottom, c.clone()))?;
    }
    _ => return None,
  }
  let sum = plus2(one, pow(u.clone(), Expr::Integer(2)));
  let in_u = |p: &Expr| {
    rewrite(p, &|e| match power(e) {
      Some((base, Expr::Integer(n))) if same(&base, &c) && n % 2 == 0 => {
        Some(pow(sum.clone(), Expr::Integer(-n / 2)))
      }
      _ => None,
    })
  };
  let (top, bottom) = (in_u(&top), in_u(&bottom));
  if !is_constant_wrt(&top, &c_name) || !is_constant_wrt(&bottom, &c_name) {
    return None;
  }
  let inner = apply(
    "Together",
    div2(top, times(vec![bottom, slope, sum.clone()])),
  )?;
  if !is_constant_wrt(&inner, var) {
    return None;
  }
  let found = primitive(&inner, &u_name)?;
  let found = angle_of_tangent(&found, &u_name, &angle);
  Some(substitute_variable(&found, &u_name, &call1("Tan", angle)))
}

/// A rational function of `Sin[t]` and `Cos[t]`: `u = Tan[t/2]`.
fn by_half_angle(f: &Expr, var: &str) -> Option<Expr> {
  let angle = common_angle(f, var)?;
  let (slope, _) = linear(&angle, var)?;
  let u_name = format!("{var}$half");
  let u = id_expr(&u_name);
  let hyperbolic = ["Sinh", "Cosh", "Tanh", "Coth", "Sech", "Csch"]
    .iter()
    .any(|h| mentions(f, h));
  let square = times2(
    Expr::Integer(if hyperbolic { -1 } else { 1 }),
    pow(u.clone(), Expr::Integer(2)),
  );
  let sum = plus2(Expr::Integer(1), square.clone());
  let difference = minus2(Expr::Integer(1), square);
  let twice = times2(Expr::Integer(2), u.clone());
  let replaced = rewrite(f, &|e| {
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    if args.len() != 1 || !same(&args[0], &angle) {
      return None;
    }
    Some(match name.as_str() {
      "Sin" | "Sinh" => div2(twice.clone(), sum.clone()),
      "Cos" | "Cosh" => div2(difference.clone(), sum.clone()),
      "Tan" | "Tanh" => div2(twice.clone(), difference.clone()),
      "Cot" | "Coth" => div2(difference.clone(), twice.clone()),
      "Sec" | "Sech" => div2(sum.clone(), difference.clone()),
      "Csc" | "Csch" => div2(sum.clone(), twice.clone()),
      _ => return None,
    })
  });
  if !is_constant_wrt(&replaced, var) {
    return None;
  }
  let inner = apply(
    "Together",
    div2(
      times2(Expr::Integer(2), replaced),
      times2(slope, sum.clone()),
    ),
  )?;
  let numerator = apply("Numerator", inner.clone())?;
  let denominator = apply("Denominator", inner.clone())?;
  if !is_polynomial(&numerator, &u_name)
    || !is_polynomial(&denominator, &u_name)
  {
    return None;
  }
  let found = primitive(&inner, &u_name)
    .or_else(|| symbolic_area_tangent(&numerator, &denominator, &u_name))?;
  let half = eval(&div2(angle, Expr::Integer(2)))?;
  if !hyperbolic
    && let Some(quotient) = as_half_angle_quotient(&found, &u_name, &half)
  {
    return Some(quotient);
  }
  let found = with_area_tangents(&found, &u_name);
  let found = if hyperbolic {
    found
  } else {
    // Quotients among the terms are written each on their own.
    let terms = collect_additive_terms(&found)
      .into_iter()
      .map(|t| as_half_angle_quotient(&t, &u_name, &half).unwrap_or(t))
      .collect();
    angle_of_tangent(&eval(&plus(terms))?, &u_name, &half)
  };
  let tangent = call1(if hyperbolic { "Tanh" } else { "Tan" }, half);
  Some(substitute_variable(&found, &u_name, &tangent))
}

/// `ArcTan[u]` for `u = Tan[angle]` is the angle, `Log[1 + u^2]` is
/// `-2 Log[Cos[angle]]`.
fn angle_of_tangent(e: &Expr, u: &str, angle: &Expr) -> Expr {
  let u = id_expr(u);
  let square = plus2(Expr::Integer(1), pow(u.clone(), Expr::Integer(2)));
  let square = eval(&square).unwrap_or(square);
  rewrite(e, &|part| match part {
    Expr::FunctionCall { name, args } if args.len() == 1 => {
      if name == "ArcTan" && same(&args[0], &u) {
        Some(angle.clone())
      } else if name == "Log" && same(&args[0], &square) {
        Some(times2(
          Expr::Integer(-2),
          call1("Log", call1("Cos", angle.clone())),
        ))
      } else {
        None
      }
    }
    _ => None,
  })
}

/// `c/(p + q Tan[h])` up to a constant as wolframscript writes it:
/// `-(c q/p) Sin[h]/(p Cos[h] + q Sin[h])`.
fn as_half_angle_quotient(e: &Expr, u: &str, half: &Expr) -> Option<Expr> {
  let inverse = apply("Together", div2(Expr::Integer(1), e.clone()))?;
  if !is_polynomial(&inverse, u) {
    return None;
  }
  let (q, p) = linear(&inverse, u)?;
  if matches!(p, Expr::Integer(0)) {
    return None;
  }
  let (sine, cosine) = (call1("Sin", half.clone()), call1("Cos", half.clone()));
  let c = eval(&neg(div2(q.clone(), p.clone())))?;
  apply(
    "Together",
    div2(
      times2(c, sine.clone()),
      plus2(times2(p, cosine), times2(q, sine)),
    ),
  )
}

/// `c/(p + q u^2)` for symbolic `p` and `q`:
/// `-c ArcTanh[q u/Sqrt[-p q]]/Sqrt[-p q]`.
fn symbolic_area_tangent(
  c: &Expr,
  denominator: &Expr,
  u: &str,
) -> Option<Expr> {
  let list = eval(&call(
    "CoefficientList",
    vec![denominator.clone(), id_expr(u)],
  ))?;
  let Expr::List(coefficients) = &list else {
    return None;
  };
  let [p, middle, q] = coefficients.as_slice() else {
    return None;
  };
  if !matches!(middle, Expr::Integer(0)) || !is_constant_wrt(c, u) {
    return None;
  }
  let root = pow(
    apply("Expand", neg(times2(p.clone(), q.clone())))?,
    make_half(),
  );
  Some(neg(div2(
    times2(
      c.clone(),
      call1("ArcTanh", div2(times2(q.clone(), id_expr(u)), root.clone())),
    ),
    root,
  )))
}

/// The one argument, up to the head, of the circular functions through which
/// alone `var` enters `e`.
fn common_angle(e: &Expr, var: &str) -> Option<Expr> {
  fn collect(e: &Expr, var: &str, found: &mut Option<Expr>) -> Option<()> {
    if is_constant_wrt(e, var) {
      return Some(());
    }
    match e {
      Expr::Identifier(_) => return None,
      Expr::FunctionCall { name, args } if args.len() == 1 => {
        if !matches!(
          name.as_str(),
          "Sin"
            | "Cos"
            | "Tan"
            | "Cot"
            | "Sec"
            | "Csc"
            | "Sinh"
            | "Cosh"
            | "Tanh"
            | "Coth"
            | "Sech"
            | "Csch"
        ) {
          return None;
        }
        if found.as_ref().is_some_and(|a| !same(a, &args[0])) {
          return None;
        }
        *found = Some(args[0].clone());
        return Some(());
      }
      Expr::FunctionCall { name, .. }
        if !matches!(name.as_str(), "Plus" | "Times" | "Power") =>
      {
        return None;
      }
      Expr::UnaryOp {
        op: UnaryOperator::Not,
        ..
      } => return None,
      _ => {}
    }
    expr_children(e)
      .into_iter()
      .try_for_each(|c| collect(c, var, found))
  }
  let mut found = None;
  collect(e, var, &mut found)?;
  found.filter(|a| !expr_to_string(a).is_empty())
}

#[cfg(test)]
mod failed_search_tests {
  use super::*;

  /// Search for a primitive of `x` that fails, and report whether it ran.
  fn runs(parts_depth: u32) -> bool {
    let mut ran = false;
    unless_failed("test", &id_expr("x"), "x", parts_depth, || {
      ran = true;
      None
    });
    ran
  }

  #[test]
  fn a_failed_search_is_not_repeated_within_the_outermost_one() {
    unless_failed("outer", &id_expr("x"), "x", 0, || {
      assert!(runs(2));
      assert!(!runs(2));
      assert!(!runs(3), "less depth left cannot help");
      assert!(runs(1), "more depth left may help");
      None
    });
    // Another integral starts over: assumptions may have changed.
    assert!(runs(2));
    assert!(runs(2));
  }
}
