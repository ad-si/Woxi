//! Definite integrals with a gamma or beta function kernel.
//!
//! An integrand that is a sum of terms `c x^p E^(b x + a x^q)` — products of
//! powers, exponentials, sines and hyperbolic sines are — integrates over a
//! half line or the whole line to gamma functions, factorials for integer
//! `p`. `x^p (A + B x^k)^q` between zeros of its factors is a beta function.
//! A Bessel function as a further factor is for [`integrate_bessel`].
//! The exponents and rates may be symbolic; the integral then converges under
//! conditions on their real parts, which the assumptions settle or the result
//! states, as in `ConditionalExpression[1/s, Re[s] > 0]`.
//!
//! [`integrate_bessel`]: crate::functions::integrate_bessel

use std::collections::BTreeSet;

use crate::functions::assumed_sign::{
  AssumedSigns, mentions_imaginary_unit, parameters,
};
use crate::functions::calculus_ast::{
  is_constant_wrt, is_infinity, is_negative_infinity,
};
use crate::functions::math_ast::{
  expr_to_rational, make_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
};
use crate::helpers::*;
use crate::syntax::{
  BinaryOperator, ComparisonOp, Expr, UnaryOperator, expr_to_string,
};

pub(crate) type Rat = (i128, i128);

/// Terms an integrand may expand into.
const MAX_TERMS: usize = 120;
/// The largest power a sum is multiplied out to.
const MAX_POWER: i128 = 40;

/// `coefficient x^power E^(sum of c x^q)`.
#[derive(Clone, Debug)]
pub(crate) struct Term {
  pub(crate) coefficient: Expr,
  pub(crate) power: Expr,
  pub(crate) rates: Vec<(Rat, Expr)>,
}

/// What a kernel formula gives for an integral.
pub enum KernelIntegral {
  /// The value, and the conditions it needs beyond the assumptions.
  Value(Expr, Vec<Expr>),
  Divergent,
}

pub(crate) fn evaluate(e: &Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone())
}

pub(crate) fn add(a: &Expr, b: &Expr) -> Expr {
  match (a, b) {
    (Expr::Integer(0), x) | (x, Expr::Integer(0)) => x.clone(),
    _ => evaluate(&plus2(a.clone(), b.clone())),
  }
}

pub(crate) fn multiply(a: &Expr, b: &Expr) -> Expr {
  match (a, b) {
    (Expr::Integer(1), x) | (x, Expr::Integer(1)) => x.clone(),
    _ => evaluate(&times2(a.clone(), b.clone())),
  }
}

pub(crate) fn negated(e: &Expr) -> Expr {
  evaluate(&call1("Expand", neg(e.clone())))
}

pub(crate) fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0))
}

pub(crate) fn is_e(e: &Expr) -> bool {
  matches!(e, Expr::Constant(c) | Expr::Identifier(c) if c == "E")
}

/// `(base, exponent)` of a power in any of its spellings.
pub(crate) fn as_power(e: &Expr) -> Option<(&Expr, Expr)> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some((left, (**right).clone())),
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      ("Power", [b, p]) => Some((b, p.clone())),
      ("Sqrt", [b]) => Some((b, make_rational(1, 2))),
      _ => None,
    },
    _ => None,
  }
}

impl Term {
  fn constant(coefficient: Expr) -> Term {
    Term {
      coefficient,
      power: Expr::Integer(0),
      rates: Vec::new(),
    }
  }

  fn times(&self, other: &Term) -> Term {
    let mut rates = self.rates.clone();
    for (q, c) in &other.rates {
      match rates.iter_mut().find(|(r, _)| r == q) {
        Some((_, d)) => {
          *d = evaluate(&call1("Expand", plus2(d.clone(), c.clone())));
        }
        None => rates.push((*q, c.clone())),
      }
    }
    rates.retain(|(_, c)| !is_zero(c));
    rates.sort_by(|a, b| (a.0.0 * b.0.1).cmp(&(b.0.0 * a.0.1)));
    Term {
      coefficient: multiply(&self.coefficient, &other.coefficient),
      power: add(&self.power, &other.power),
      rates,
    }
  }

  fn same_kernel(&self, other: &Term) -> bool {
    let text = |t: &Term| {
      let rates: Vec<_> = t
        .rates
        .iter()
        .map(|(q, c)| (*q, expr_to_string(c)))
        .collect();
      (expr_to_string(&t.power), rates)
    };
    text(self) == text(other)
  }

  /// The rate of a term with none other than a linear exponent.
  fn linear_rate(&self) -> Option<Expr> {
    match &self.rates[..] {
      [] => Some(Expr::Integer(0)),
      [((1, 1), c)] => Some(c.clone()),
      _ => None,
    }
  }

  fn integer_power(&self) -> Option<i128> {
    match self.power {
      Expr::Integer(n) => Some(n),
      _ => None,
    }
  }
}

fn product(a: &[Term], b: &[Term]) -> Option<Vec<Term>> {
  if a.len() * b.len() > MAX_TERMS {
    return None;
  }
  let mut out = Vec::with_capacity(a.len() * b.len());
  for x in a {
    for y in b {
      out.push(x.times(y));
    }
  }
  Some(merged(out))
}

fn merged(terms: Vec<Term>) -> Vec<Term> {
  let mut out: Vec<Term> = Vec::with_capacity(terms.len());
  for t in terms {
    match out.iter_mut().find(|o| o.same_kernel(&t)) {
      Some(o) => o.coefficient = add(&o.coefficient, &t.coefficient),
      None => out.push(t),
    }
  }
  out.retain(|t| !is_zero(&t.coefficient));
  out
}

/// `E^(factor exponent)` for an exponent that is a sum of `c x^q`.
fn exponential(exponent: &Expr, factor: &Expr, var: &str) -> Option<Term> {
  let mut out = Term::constant(Expr::Integer(1));
  let expanded =
    evaluate(&call1("Expand", times2(factor.clone(), exponent.clone())));
  for t in collect_additive_terms(&expanded) {
    if is_constant_wrt(&t, var) {
      let c = evaluate(&pow2(const_expr("E"), t));
      out.coefficient = multiply(&out.coefficient, &c);
      continue;
    }
    let [m] = &terms_of(&t, var)?[..] else {
      return None;
    };
    let q = expr_to_rational(&m.power)?;
    if !m.rates.is_empty() || q.0 <= 0 {
      return None;
    }
    out = out.times(&Term {
      rates: vec![(q, m.coefficient.clone())],
      ..Term::constant(Expr::Integer(1))
    });
  }
  Some(out)
}

/// `a x + b` as `(a, b)`.
pub(crate) fn linear(e: &Expr, var: &str) -> Option<(Expr, Expr)> {
  let (mut slope, mut offset) = (Expr::Integer(0), Expr::Integer(0));
  for t in terms_of(e, var)? {
    if !t.rates.is_empty() {
      return None;
    }
    match t.power {
      Expr::Integer(0) => offset = add(&offset, &t.coefficient),
      Expr::Integer(1) => slope = add(&slope, &t.coefficient),
      _ => return None,
    }
  }
  Some((slope, offset))
}

/// `e` as a sum of [`Term`]s, for a positive `var`.
pub(crate) fn terms_of(e: &Expr, var: &str) -> Option<Vec<Term>> {
  if is_constant_wrt(e, var) {
    return Some(vec![Term::constant(evaluate(e))]);
  }
  if matches!(e, Expr::Identifier(_)) {
    return Some(vec![Term {
      power: Expr::Integer(1),
      ..Term::constant(Expr::Integer(1))
    }]);
  }
  if let Some((base, exponent)) = as_power(e) {
    if is_e(base) {
      return Some(vec![exponential(&exponent, &Expr::Integer(1), var)?]);
    }
    if is_constant_wrt(base, var) {
      let log = evaluate(&call1("Log", base.clone()));
      let positive = AssumedSigns::active().sign(base) == Some(1);
      return positive
        .then(|| exponential(&exponent, &log, var))
        .flatten()
        .map(|t| vec![t]);
    }
    if !is_constant_wrt(&exponent, var) {
      return None;
    }
    let base = terms_of(base, var)?;
    if let Expr::Integer(n) = exponent
      && (0..=MAX_POWER).contains(&n)
    {
      let mut out = vec![Term::constant(Expr::Integer(1))];
      for _ in 0..n {
        out = product(&out, &base)?;
      }
      return Some(out);
    }
    // `(c x^p E^g)^n` for any integer `n`, `(x^p)^y` for a real `p`.
    let [t] = &base[..] else {
      return None;
    };
    let integer = matches!(exponent, Expr::Integer(_));
    let plain = matches!(t.coefficient, Expr::Integer(1))
      && t.rates.is_empty()
      && expr_to_rational(&t.power).is_some();
    if !integer && !plain {
      return None;
    }
    return Some(vec![Term {
      coefficient: evaluate(&pow2(t.coefficient.clone(), exponent.clone())),
      power: multiply(&t.power, &exponent),
      rates: t
        .rates
        .iter()
        .map(|(q, c)| (*q, multiply(c, &exponent)))
        .collect(),
    }]);
  }
  match e {
    Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } => product(
      &terms_of(operand, var)?,
      &[Term::constant(Expr::Integer(-1))],
    ),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => {
      let inverse = pow2((**right).clone(), Expr::Integer(-1));
      product(&terms_of(left, var)?, &terms_of(&inverse, var)?)
    }
    Expr::BinaryOp {
      op: BinaryOperator::Plus | BinaryOperator::Minus,
      ..
    } => sum_of(e, var),
    Expr::BinaryOp {
      op: BinaryOperator::Times,
      ..
    } => product_of(e, var),
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      ("Plus", _) => sum_of(e, var),
      ("Times", _) => product_of(e, var),
      ("Exp", [g]) => Some(vec![exponential(g, &Expr::Integer(1), var)?]),
      ("Sin" | "Cos" | "Sinh" | "Cosh", [g]) => {
        let (slope, offset) = linear(g, var)?;
        Some(wave(name, &slope, &offset))
      }
      _ => None,
    },
    _ => None,
  }
}

fn sum_of(e: &Expr, var: &str) -> Option<Vec<Term>> {
  let mut out = Vec::new();
  for t in collect_additive_terms(e) {
    out.extend(terms_of(&t, var)?);
    if out.len() > MAX_TERMS {
      return None;
    }
  }
  Some(merged(out))
}

fn product_of(e: &Expr, var: &str) -> Option<Vec<Term>> {
  let mut out = vec![Term::constant(Expr::Integer(1))];
  for f in collect_multiplicative_factors(e) {
    out = product(&out, &terms_of(&f, var)?)?;
  }
  Some(out)
}

/// `Sin[a x + b]`, … as two exponentials, the phase kept as `Sin[b]` and
/// `Cos[b]` in the coefficients.
fn wave(name: &str, slope: &Expr, offset: &Expr) -> Vec<Term> {
  let hyperbolic = name.ends_with('h');
  let i = id_expr("I");
  let rate = if hyperbolic {
    slope.clone()
  } else {
    multiply(&i, slope)
  };
  let half = make_rational(1, 2);
  let minus_half = make_rational(-1, 2);
  let (cos, sin) = if hyperbolic {
    ("Cosh", "Sinh")
  } else {
    ("Cos", "Sin")
  };
  // The coefficients of `E^(rate x)` and `E^(-rate x)` in the cosine and in
  // the sine.
  let even = [half.clone(), half.clone()];
  let odd = if hyperbolic {
    [half, minus_half]
  } else {
    [multiply(&minus_half, &i), multiply(&half, &i)]
  };
  let c = evaluate(&call1(cos, offset.clone()));
  let s = evaluate(&call1(sin, offset.clone()));
  let coefficient = |k: usize| {
    let (x, y) = match name {
      "Sin" | "Sinh" => (
        times2(odd[k].clone(), c.clone()),
        times2(even[k].clone(), s.clone()),
      ),
      "Cosh" => (
        times2(even[k].clone(), c.clone()),
        times2(odd[k].clone(), s.clone()),
      ),
      _ => (
        times2(even[k].clone(), c.clone()),
        neg(times2(odd[k].clone(), s.clone())),
      ),
    };
    evaluate(&plus2(x, y))
  };
  let exponential = |k: usize, rate: Expr| Term {
    coefficient: coefficient(k),
    power: Expr::Integer(0),
    rates: vec![((1, 1), rate)],
  };
  let back = negated(&rate);
  merged(vec![exponential(0, rate), exponential(1, back)])
}

/// A requirement `Re[form] > 0` an integral converges under, `form` being
/// `real + I imaginary` with the parameters taken as real.
#[derive(Clone)]
struct Positive {
  real: Expr,
  imaginary: Expr,
}

pub(crate) struct Conditions {
  facts: AssumedSigns,
  open: Vec<Positive>,
}

impl Conditions {
  pub(crate) fn new() -> Conditions {
    Conditions {
      facts: AssumedSigns::active(),
      open: Vec::new(),
    }
  }

  fn is_real(&self, e: &Expr) -> bool {
    let mut names = BTreeSet::new();
    parameters(e, &mut names);
    names.iter().all(|n| self.facts.is_real_symbol(n))
  }

  /// The sign of `e` as far as the assumptions tell.
  pub(crate) fn known_sign(&self, e: &Expr) -> Option<i8> {
    self.facts.sign(e)
  }

  /// Requires `Re[form] > 0`. `None` when that is known to be false.
  pub(crate) fn require(&mut self, form: &Expr) -> Option<()> {
    let expanded = evaluate(&call1("Expand", form.clone()));
    let (real, imaginary) = if mentions_imaginary_unit(&expanded) {
      let part = |head: &str| {
        evaluate(&call1(
          "Expand",
          call1("ComplexExpand", call1(head, expanded.clone())),
        ))
      };
      let parts = (part("Re"), part("Im"));
      if mentions_imaginary_unit(&parts.0) || mentions_imaginary_unit(&parts.1)
      {
        return None;
      }
      parts
    } else {
      (expanded, Expr::Integer(0))
    };
    let imaginary = if self.is_real(&imaginary) {
      Expr::Integer(0)
    } else {
      imaginary
    };
    match self.facts.sign(&real) {
      Some(1) if is_zero(&imaginary) => return Some(()),
      Some(0 | -1) if is_zero(&imaginary) => return None,
      _ => {}
    }
    // Assumptions on real parts (`Re[a] > 0`) settle it as well.
    if is_zero(&imaginary)
      && let Some(assumptions) =
        crate::functions::polynomial_ast::current_assumptions()
    {
      let claim = Expr::Comparison {
        operands: vec![call1("Re", real.clone()), Expr::Integer(0)],
        operators: vec![ComparisonOp::Greater],
      };
      if matches!(
        evaluate(&call("Refine", vec![claim, assumptions])),
        Expr::Identifier(ref t) if t == "True"
      ) {
        return Some(());
      }
    }
    self.open.push(Positive { real, imaginary });
    Some(())
  }

  /// The open requirements as Wolfram writes them.
  fn written(&self) -> Vec<Expr> {
    let mut out: Vec<Expr> = Vec::new();
    let mut bounds: Vec<(Expr, f64, bool, Expr)> = Vec::new();
    for (i, p) in self.open.iter().enumerate() {
      if is_zero(&p.imaginary) {
        let (form, bound, greater) = isolated(&p.real);
        let limit = try_eval_to_f64(&bound).unwrap_or(0.0);
        let text = expr_to_string(&form);
        match bounds
          .iter_mut()
          .find(|b| expr_to_string(&b.0) == text && b.2 == greater)
        {
          Some(b) if (limit > b.1) == greater => {
            (b.1, b.3) = (limit, bound);
          }
          Some(_) => {}
          None => bounds.push((form, limit, greater, bound)),
        }
        continue;
      }
      let real = if self.is_real(&p.real) {
        p.real.clone()
      } else {
        call1("Re", p.real.clone())
      };
      let paired = self.open.iter().enumerate().find(|(j, q)| {
        *j != i
          && expr_to_string(&q.real) == expr_to_string(&p.real)
          && expr_to_string(&q.imaginary)
            == expr_to_string(&negated(&p.imaginary))
      });
      match paired {
        Some((j, _)) if j < i => {}
        Some(_) => {
          let width = positive_form(&p.imaginary);
          let width = call1("Abs", call1("Im", width));
          // The known side of the comparison comes first or last, as
          // Wolfram has it.
          out.push(if self.is_real(&p.real) && has_parameters(&p.real) {
            comparison(real, ComparisonOp::Greater, width)
          } else {
            comparison(width, ComparisonOp::Less, real)
          });
        }
        // `Re[a + I b] = Re[a] - Im[b]`.
        None => out.push(comparison(
          real,
          ComparisonOp::Greater,
          evaluate(&call1("Im", p.imaginary.clone())),
        )),
      }
    }
    let mut plain: Vec<Expr> = bounds
      .into_iter()
      .map(|(form, _, greater, bound)| {
        let op = if greater {
          ComparisonOp::Greater
        } else {
          ComparisonOp::Less
        };
        comparison(call1("Re", form), op, bound)
      })
      .collect();
    plain.sort_by_key(expr_to_string);
    out.extend(plain);
    let mut seen = BTreeSet::new();
    out.retain(|c| seen.insert(expr_to_string(c)));
    out
  }
}

fn has_parameters(e: &Expr) -> bool {
  let mut names = BTreeSet::new();
  parameters(e, &mut names);
  !names.is_empty()
}

fn comparison(left: Expr, op: ComparisonOp, right: Expr) -> Expr {
  Expr::Comparison {
    operands: vec![left, right],
    operators: vec![op],
  }
}

/// `e` or `-e`, the one that starts without a minus sign.
fn positive_form(e: &Expr) -> Expr {
  if expr_to_string(e).starts_with('-') {
    negated(e)
  } else {
    e.clone()
  }
}

/// `form > 0` solved for its symbolic part: `(part, bound, greater)`, so that
/// `3 - 2 s > 0` is `s < 3/2`.
fn isolated(form: &Expr) -> (Expr, Expr, bool) {
  let expanded = evaluate(&call1("Expand", form.clone()));
  let (symbolic, numeric): (Vec<Expr>, Vec<Expr>) =
    collect_additive_terms(&expanded)
      .into_iter()
      .partition(has_parameters);
  let mut part = evaluate(&plus(symbolic.clone()));
  let mut bound = evaluate(&neg(plus(numeric)));
  let scale = match &symbolic[..] {
    [t] => evaluate(&times(
      collect_multiplicative_factors(t)
        .into_iter()
        .filter(|f| !has_parameters(f))
        .collect(),
    )),
    _ if symbolic.iter().all(|t| expr_to_string(t).starts_with('-')) => {
      Expr::Integer(-1)
    }
    _ => Expr::Integer(1),
  };
  let greater = try_eval_to_f64(&scale).is_none_or(|s| s > 0.0);
  if !matches!(scale, Expr::Integer(1)) {
    part = evaluate(&call1("Expand", div2(part, scale.clone())));
    bound = evaluate(&div2(bound, scale));
  }
  // `1/a` is positive where `a` is.
  if is_zero(&bound)
    && let Some((base, Expr::Integer(n))) = as_power(&part)
    && n < 0
  {
    part = evaluate(&pow2(base.clone(), Expr::Integer(-n)));
  }
  (part, bound, greater)
}

/// `value` under `conditions`, or plain without any.
pub fn conditional(value: Expr, mut conditions: Vec<Expr>) -> Expr {
  let condition = match conditions.len() {
    0 => return value,
    1 => conditions.remove(0),
    _ => call("And", conditions),
  };
  call("ConditionalExpression", vec![value, condition])
}

/// The condition `form > 0`, `form < 0` or (sign 0) `form` real as an
/// integral states it.
pub fn convergence_condition(form: &Expr, sign: i8) -> Expr {
  if sign == 0 {
    return call("Element", vec![form.clone(), id_expr("Reals")]);
  }
  let form = if sign < 0 {
    negated(form)
  } else {
    form.clone()
  };
  let (part, bound, greater) = isolated(&form);
  let op = if greater {
    ComparisonOp::Greater
  } else {
    ComparisonOp::Less
  };
  comparison(call1("Re", part), op, bound)
}

/// The simplest form of a value: for a rational function the quotient with
/// the denominator factored or multiplied out, whichever is shorter.
pub fn tidy(value: &Expr) -> Expr {
  let simplified = || evaluate(&call1("Simplify", value.clone()));
  let mut names = BTreeSet::new();
  parameters(value, &mut names);
  if names.is_empty() && !mentions_imaginary_unit(value) {
    return simplified();
  }
  let together = evaluate(&call1("Together", value.clone()));
  let list = Expr::List(names.iter().map(|n| id_expr(n)).collect());
  let polynomial = |e: &Expr| {
    matches!(
      evaluate(&call("PolynomialQ", vec![e.clone(), list.clone()])),
      Expr::Identifier(ref t) if t == "True"
    )
  };
  let part = |head: &str| evaluate(&call1(head, together.clone()));
  let (n, d) = (part("Numerator"), part("Denominator"));
  if !polynomial(&n) || !polynomial(&d) {
    return simplified();
  }
  let expand = |e: Expr| evaluate(&call1("Expand", e));
  // Conjugate factors `(s - I) (s + I)` multiply out to a real polynomial.
  let quotient = if mentions_imaginary_unit(&together) {
    evaluate(&div2(expand(n), expand(d)))
  } else {
    together
  };
  let quotient = evaluate(&call1("Cancel", quotient));
  let n = evaluate(&call1("Numerator", quotient.clone()));
  let d = evaluate(&call1("Denominator", quotient));
  if mentions_imaginary_unit(&n) || mentions_imaginary_unit(&d) {
    return simplified();
  }
  let negative = collect_additive_terms(&expand(d.clone()))
    .iter()
    .all(|t| expr_to_string(t).starts_with('-'));
  let (n, d) = if negative {
    (negated(&n), negated(&d))
  } else {
    (n, d)
  };
  let n = evaluate(&call1("Simplify", n));
  [evaluate(&call1("Factor", d.clone())), expand(d)]
    .into_iter()
    .map(|d| evaluate(&div2(n.clone(), d)))
    .min_by_key(leaf_count)
    .unwrap_or_else(simplified)
}

fn leaf_count(e: &Expr) -> i128 {
  match evaluate(&call1("LeafCount", e.clone())) {
    Expr::Integer(k) => k,
    _ => i128::MAX,
  }
}

/// The simplified form of `value` where that is shorter.
pub fn shortest(value: Expr) -> Expr {
  let simplified = evaluate(&call1("Simplify", value.clone()));
  if leaf_count(&simplified) < leaf_count(&value) {
    simplified
  } else {
    value
  }
}

/// [`tidy`], unless `value` is shorter as it is.
pub fn shorter(value: Expr) -> Expr {
  let tidied = tidy(&value);
  if leaf_count(&value) < leaf_count(&tidied) {
    value
  } else {
    tidied
  }
}

fn factorial(n: i128) -> Expr {
  evaluate(&call1("Factorial", Expr::Integer(n)))
}

/// `∫_0^∞` of one term.
fn over_half_line(t: &Term, conditions: &mut Conditions) -> Option<Expr> {
  let [(q, c)] = &t.rates[..] else {
    return None;
  };
  let decay = negated(c);
  let one_more = add(&t.power, &Expr::Integer(1));
  conditions.require(&one_more)?;
  conditions.require(&decay)?;
  let gamma = match (t.integer_power(), *q) {
    (Some(n), (1, 1)) => factorial(n),
    // `Gamma[1/q]/q`.
    (Some(0), (q, 1)) if q > 2 => {
      evaluate(&call1("Gamma", make_rational(q + 1, q)))
    }
    (_, q) => evaluate(&times2(
      make_rational(q.1, q.0),
      call1(
        "Gamma",
        call1(
          "Together",
          times2(one_more.clone(), make_rational(q.1, q.0)),
        ),
      ),
    )),
  };
  let exponent =
    evaluate(&call1("Expand", times2(one_more, make_rational(-q.1, q.0))));
  Some(evaluate(&times(vec![
    t.coefficient.clone(),
    pow2(decay, exponent),
    gamma,
  ])))
}

/// `∫_-∞^∞` of `c x^n E^(b x - a x^2)`.
fn gaussian(t: &Term, conditions: &mut Conditions) -> Option<Expr> {
  let n = t.integer_power().filter(|n| (0..=MAX_POWER).contains(n))?;
  let (b, c) = match &t.rates[..] {
    [((2, 1), c)] => (Expr::Integer(0), c),
    [((1, 1), b), ((2, 1), c)] => (b.clone(), c),
    _ => return None,
  };
  let a = negated(c);
  conditions.require(&a)?;
  // The moments about the center `b/(2 a)`.
  let center = evaluate(&div2(b.clone(), times2(Expr::Integer(2), a.clone())));
  let mut moments = Vec::new();
  for k in 0..=n / 2 {
    let rest = n - 2 * k;
    if is_zero(&center) && rest > 0 {
      continue;
    }
    moments.push(times(vec![
      call("Binomial", vec![Expr::Integer(n), Expr::Integer(2 * k)]),
      if rest == 0 {
        Expr::Integer(1)
      } else {
        pow2(center.clone(), Expr::Integer(rest))
      },
      call1("Factorial2", Expr::Integer(2 * k - 1)),
      pow2(times2(Expr::Integer(2), a.clone()), Expr::Integer(-k)),
    ]));
  }
  if moments.is_empty() {
    return Some(Expr::Integer(0));
  }
  Some(evaluate(&times(vec![
    t.coefficient.clone(),
    plus(moments),
    call1("Sqrt", const_expr("Pi")),
    pow2(a.clone(), make_rational(-1, 2)),
    pow2(
      const_expr("E"),
      div2(pow2(b, Expr::Integer(2)), times2(Expr::Integer(4), a)),
    ),
  ])))
}

/// `c x^n E^(r x)` integrated, for an integer `n >= 0`.
fn primitive_of(t: &Term, var: &str) -> Option<Expr> {
  let n = t.integer_power().filter(|n| (0..=MAX_POWER).contains(n))?;
  let rate = t.linear_rate()?;
  let x = id_expr(var);
  if is_zero(&rate) {
    return Some(evaluate(&times(vec![
      t.coefficient.clone(),
      make_rational(1, n + 1),
      pow2(x, Expr::Integer(n + 1)),
    ])));
  }
  // `E^(r x) sum over j of (-1)^j n!/(n - j)! x^(n - j)/r^(j + 1)`.
  let mut parts = Vec::with_capacity(n as usize + 1);
  let mut falling = t.coefficient.clone();
  for j in 0..=n {
    parts.push(times(vec![
      falling.clone(),
      pow2(x.clone(), Expr::Integer(n - j)),
      pow2(rate.clone(), Expr::Integer(-j - 1)),
    ]));
    falling = multiply(&falling, &Expr::Integer(j - n));
  }
  Some(evaluate(&times2(
    plus(parts),
    pow2(const_expr("E"), times2(rate, x)),
  )))
}

/// Whether `f` is a product of an exponential and a sine or hyperbolic sine
/// of which an exponential may cancel the other: `Sin[x] E^(-I x)`,
/// `Sinh[x] E^-x`.
pub fn is_exponential_times_wave(f: &Expr, var: &str) -> bool {
  let (mut exponential, mut complex, mut wave, mut hyperbolic) =
    (false, false, false, false);
  let mut factors = collect_multiplicative_factors(f);
  if let Expr::BinaryOp {
    op: BinaryOperator::Divide,
    left,
    right,
  } = f
  {
    factors = collect_multiplicative_factors(left);
    factors.extend(collect_multiplicative_factors(right));
  }
  for factor in &factors {
    if is_constant_wrt(factor, var) {
      continue;
    }
    let (base, exponent) =
      as_power(factor).unwrap_or((factor, Expr::Integer(1)));
    if is_constant_wrt(base, var) {
      exponential = true;
      complex |= mentions_imaginary_unit(&exponent);
    } else if let Expr::FunctionCall { name, .. } = base {
      wave |= matches!(name.as_str(), "Sin" | "Cos" | "Sinh" | "Cosh");
      hyperbolic |= matches!(name.as_str(), "Sinh" | "Cosh");
    }
  }
  exponential && wave && (complex || hyperbolic)
}

/// The antiderivative of a sum of `c x^n E^(r x)`, sines and hyperbolic
/// sines multiplied out. The rates may cancel, as in `Sin[x] E^(-I x)`.
pub fn exponential_primitive(f: &Expr, var: &str) -> Option<Expr> {
  let terms = terms_of(f, var)?;
  if terms.iter().all(|t| t.rates.is_empty()) {
    return None;
  }
  let mut parts = Vec::with_capacity(terms.len());
  for t in &terms {
    parts.push(primitive_of(t, var)?);
  }
  let primitive = evaluate(&plus(parts));
  // A power of `x` next to the exponentials stays a term of its own.
  let resonant = terms.iter().any(|t| t.rates.is_empty());
  Some(if resonant || terms.len() == 1 {
    primitive
  } else {
    shortest(primitive)
  })
}

/// `f` with `var` replaced by `replacement`.
fn substituted(f: &Expr, var: &str, replacement: &Expr) -> Expr {
  evaluate(&crate::syntax::substitute_variable(f, var, replacement))
}

/// The integral of `f` over a half line or the whole line, of the kinds in
/// the module's description.
fn improper(
  f: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<KernelIntegral> {
  let x = id_expr(var);
  if is_negative_infinity(lo) && !is_infinity(hi) {
    let mirrored = substituted(f, var, &neg(x));
    let end = evaluate(&neg(hi.clone()));
    return improper(&mirrored, var, &end, &id_expr("Infinity"));
  }
  if !is_infinity(hi) {
    return None;
  }
  let mut conditions = Conditions::new();
  let mut more = Vec::new();
  if let Some(value) = crate::functions::bessel_k_kernels::bessel_k_integral(
    f,
    var,
    lo,
    hi,
    &mut conditions,
    &mut more,
  ) {
    more.extend(conditions.written());
    return Some(KernelIntegral::Value(value, more));
  }
  let mut conditions = Conditions::new();
  let mut values: Vec<Expr> = Vec::new();
  let whole = is_negative_infinity(lo);
  for part in collect_additive_terms(f) {
    use crate::functions::integrate_bessel::{
      BesselIntegral, bessel_over_half_line,
    };
    if !whole
      && let Some(result) = bessel_over_half_line(&part, var, &mut conditions)
    {
      let BesselIntegral::Value(mut value) = result else {
        return Some(KernelIntegral::Divergent);
      };
      if !is_zero(lo) {
        // What a finite start leaves out.
        conditions.require(lo)?;
        let range =
          Expr::List(vec![x.clone(), Expr::Integer(0), lo.clone()].into());
        let before = evaluate(&call("Integrate", vec![part, range]));
        if crate::functions::calculus_ast::contains_call(&before, "Integrate") {
          return None;
        }
        value = evaluate(&minus2(value, before));
      }
      values.push(value);
      continue;
    }
    let terms = terms_of(&part, var)?;
    // A term without a decaying factor is for the general method.
    if terms.iter().any(|t| t.rates.is_empty()) {
      return None;
    }
    let alone = terms.len() == 1;
    let mut value: Vec<Expr> = Vec::with_capacity(terms.len());
    for t in &terms {
      let v = if whole {
        over_whole_line(t, &mut conditions)
      } else if is_zero(lo) {
        over_half_line(t, &mut conditions).or_else(|| {
          // An even integrand: half of the whole line.
          let mirrored = substituted(&part, var, &neg(x.clone()));
          (expr_to_string(&mirrored) == expr_to_string(&evaluate(&part)))
            .then(|| {
              Some(evaluate(&times2(
                make_rational(1, 2),
                gaussian(t, &mut conditions)?,
              )))
            })
            .flatten()
        })
      } else {
        beyond(t, lo, &mut conditions)
      };
      let Some(v) = v else {
        // Known not to decay, and nothing to cancel it.
        let grows = alone
          && t.integer_power().is_some_and(|n| n >= 0)
          && t.linear_rate().is_some_and(|r| {
            let mut c = Conditions::new();
            c.require(&negated(&r)).is_none() && c.open.is_empty()
          });
        return (grows && !mentions_unknown_parts(&t.rates, &conditions))
          .then_some(KernelIntegral::Divergent);
      };
      value.push(v);
    }
    values.push(match &value[..] {
      // `b^(-1/2 - a/2) Gamma[(1 + a)/2]` stays as the formula gives it.
      [v] if terms.iter().any(|t| has_parameters(&t.power)) => v.clone(),
      [v] if !whole => tidy(v),
      _ => tidy(&evaluate(&plus(value))),
    });
  }
  let value = evaluate(&plus(values));
  Some(KernelIntegral::Value(value, conditions.written()))
}

/// Whether a rate has a complex part whose parameters may not be real.
fn mentions_unknown_parts(
  rates: &[(Rat, Expr)],
  conditions: &Conditions,
) -> bool {
  rates.iter().any(|(_, c)| !conditions.is_real(c))
}

fn over_whole_line(t: &Term, conditions: &mut Conditions) -> Option<Expr> {
  if let [((q, 1), _)] = &t.rates[..]
    && *q > 2
    && q % 2 == 0
    && let Some(n) = t.integer_power()
    && n >= 0
  {
    let half = over_half_line(t, conditions)?;
    return Some(if n % 2 == 0 {
      multiply(&Expr::Integer(2), &half)
    } else {
      Expr::Integer(0)
    });
  }
  gaussian(t, conditions)
}

/// `∫_start^∞` of `c x^p E^(r x)`.
fn beyond(t: &Term, start: &Expr, conditions: &mut Conditions) -> Option<Expr> {
  let decay = negated(&t.linear_rate()?);
  if t.integer_power().is_some_and(|n| n >= 0) {
    conditions.require(&decay)?;
    let x = "Integrate`x";
    let primitive = primitive_of(t, x)?;
    return Some(evaluate(&neg(substituted(&primitive, x, start))));
  }
  // The incomplete gamma function, from a positive start.
  if conditions.facts.sign(start) != Some(1) || !has_parameters(&t.power) {
    return None;
  }
  conditions.require(&decay)?;
  let p = add(&t.power, &Expr::Integer(1));
  Some(evaluate(&times(vec![
    t.coefficient.clone(),
    pow2(decay.clone(), negated(&p)),
    call("Gamma", vec![p, times2(decay, start.clone())]),
  ])))
}

/// `c x^p g^q` with `g = a + b x^k`, `g^q Log[x]^n`, ….
struct BetaKernel {
  coefficient: Expr,
  power: Expr,
  /// `(a, b, k, q)`.
  base: Option<(Expr, Expr, Rat, Expr)>,
  logs: i128,
  /// `c` of a further factor `E^(c x)`.
  rate: Expr,
}

fn beta_kernel(f: &Expr, var: &str) -> Option<BetaKernel> {
  let mut out = BetaKernel {
    coefficient: Expr::Integer(1),
    power: Expr::Integer(0),
    base: None,
    logs: 0,
    rate: Expr::Integer(0),
  };
  let mut factors: Vec<Expr> = Vec::new();
  let mut queue = vec![f.clone()];
  while let Some(e) = queue.pop() {
    match &e {
      Expr::BinaryOp {
        op: BinaryOperator::Divide,
        left,
        right,
      } => {
        queue.push((**left).clone());
        for d in collect_multiplicative_factors(right) {
          queue.push(evaluate(&pow2(d, Expr::Integer(-1))));
        }
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => {
        queue.push(Expr::Integer(-1));
        queue.push((**operand).clone());
      }
      _ => {
        let parts = collect_multiplicative_factors(&e);
        if parts.len() > 1 {
          queue.extend(parts);
        } else {
          factors.push(e);
        }
      }
    }
  }
  for factor in factors {
    if let Some(terms) = terms_of(&factor, var)
      && let [t] = &terms[..]
      && let Some(rate) = t.linear_rate()
    {
      out.coefficient = multiply(&out.coefficient, &t.coefficient);
      out.power = add(&out.power, &t.power);
      out.rate = add(&out.rate, &rate);
      continue;
    }
    let (base, exponent) =
      as_power(&factor).unwrap_or((&factor, Expr::Integer(1)));
    if !is_constant_wrt(&exponent, var) {
      return None;
    }
    if matches!(base, Expr::FunctionCall { name, args }
      if name == "Log" && matches!(&args[..], [Expr::Identifier(v)] if v == var))
    {
      let Expr::Integer(n) = exponent else {
        return None;
      };
      out.logs += n;
      continue;
    }
    let terms = terms_of(base, var)?;
    let [x, y] = &terms[..] else {
      return None;
    };
    let (constant, rest) = if is_zero(&x.power) { (x, y) } else { (y, x) };
    let k = expr_to_rational(&rest.power)?;
    if !is_zero(&constant.power)
      || !constant.rates.is_empty()
      || !rest.rates.is_empty()
      || k.0 <= 0
      || out.base.is_some()
    {
      return None;
    }
    out.base = Some((
      constant.coefficient.clone(),
      rest.coefficient.clone(),
      k,
      exponent,
    ));
  }
  Some(out)
}

/// `Gamma[a] Gamma[b]/Gamma[a + b]`, a rational function of `a` when `b` is a
/// positive integer.
fn beta(a: &Expr, b: &Expr) -> Expr {
  if let Expr::Integer(n) = b
    && (1..=MAX_POWER).contains(n)
  {
    let product = times(
      (0..*n)
        .map(|j| plus2(a.clone(), Expr::Integer(j)))
        .collect(),
    );
    return evaluate(&div2(factorial(n - 1), call1("Expand", product)));
  }
  if matches!(a, Expr::Integer(1)) {
    return evaluate(&pow2(b.clone(), Expr::Integer(-1)));
  }
  let sum = evaluate(&call1("Expand", plus2(a.clone(), b.clone())));
  if matches!(sum, Expr::Integer(1)) {
    return evaluate(&times2(
      const_expr("Pi"),
      call1("Csc", call1("Expand", times2(const_expr("Pi"), a.clone()))),
    ));
  }
  let gamma = |e: &Expr| call1("Gamma", e.clone());
  evaluate(&div2(times2(gamma(a), gamma(b)), gamma(&sum)))
}

fn beta_integral(f: &Expr, var: &str, hi: &Expr) -> Option<KernelIntegral> {
  let kernel = beta_kernel(f, var)?;
  // An exponential factor is only taken over a finite range with a linear
  // `a + b x` (see below).
  if !is_zero(&kernel.rate)
    && (kernel.logs != 0
      || is_infinity(hi)
      || !matches!(kernel.base, Some((_, _, (1, 1), _))))
  {
    return None;
  }
  let mut conditions = Conditions::new();
  let p = add(&kernel.power, &Expr::Integer(1));
  conditions.require(&p)?;
  let Some((a, b, k, q)) = kernel.base else {
    // `x^p Log[x]^n` over `(0, 1)`.
    if is_infinity(hi)
      || !has_parameters(&kernel.power)
      || kernel.logs < 0
      || (kernel.logs > 0 && !matches!(hi, Expr::Integer(1)))
    {
      return None;
    }
    let sign = if kernel.logs % 2 == 0 { 1 } else { -1 };
    let value = evaluate(&times(vec![
      kernel.coefficient,
      Expr::Integer(sign),
      factorial(kernel.logs),
      pow2(hi.clone(), p.clone()),
      pow2(p, Expr::Integer(-kernel.logs - 1)),
    ]));
    return Some(KernelIntegral::Value(value, conditions.written()));
  };
  if kernel.logs != 0 {
    return None;
  }
  let scaled = |e: &Expr| {
    evaluate(&call1("Expand", times2(e.clone(), make_rational(k.1, k.0))))
  };
  let joined = |e: &Expr| evaluate(&call1("Together", e.clone()));
  let u = scaled(&p);
  if is_infinity(hi) {
    // `a^q (a/b)^u/k Beta[u, -q - u]`, for `a/b > 0`.
    let ratio = evaluate(&div2(a.clone(), b));
    if conditions.facts.sign(&ratio) != Some(1)
      || conditions.facts.sign(&a) != Some(1)
    {
      return None;
    }
    let v = evaluate(&call1("Expand", minus2(negated(&q), u.clone())));
    conditions.require(&v)?;
    let value = times(vec![
      kernel.coefficient,
      make_rational(k.1, k.0),
      pow2(a, q),
      pow2(ratio, u.clone()),
      beta(&joined(&u), &joined(&v)),
    ]);
    return Some(KernelIntegral::Value(tidy(&value), conditions.written()));
  }
  // The factor has to vanish at the upper end.
  let end = evaluate(&call1(
    "Simplify",
    plus2(
      a.clone(),
      times2(b, pow2(hi.clone(), make_rational(k.0, k.1))),
    ),
  ));
  if !is_zero(&end)
    || conditions.facts.sign(hi) != Some(1)
    || conditions.facts.sign(&a) != Some(1)
  {
    return None;
  }
  let r = add(&q, &Expr::Integer(1));
  conditions.require(&r)?;
  let scale = evaluate(&call1(
    "PowerExpand",
    times2(pow2(a, q), pow2(hi.clone(), p.clone())),
  ));
  // (Whole exponents give elementary functions, by expansion.)
  let whole = |e: &Expr| matches!(e, Expr::Integer(_));
  if !is_zero(&kernel.rate) && whole(&p) && whole(&r) {
    return None;
  }
  if !is_zero(&kernel.rate) {
    // Kummer's integral: `E^(c x)` over `x = h s` adds the factor
    // `Hypergeometric1F1[p, p + r, c h]` to the beta function, which with
    // its `Gamma[p + r]` is the regularized one.
    let (p, r) = (joined(&p), joined(&r));
    let sum = evaluate(&call1("Expand", plus2(p.clone(), r.clone())));
    let value = evaluate(&times(vec![
      kernel.coefficient,
      scale,
      call1("Gamma", p.clone()),
      call1("Gamma", r),
      call(
        "Hypergeometric1F1Regularized",
        vec![p, sum, multiply(&kernel.rate, hi)],
      ),
    ]));
    return Some(KernelIntegral::Value(value, conditions.written()));
  }
  let value = evaluate(&times(vec![
    kernel.coefficient,
    make_rational(k.1, k.0),
    scale,
    beta(&joined(&u), &r),
  ]));
  Some(KernelIntegral::Value(value, conditions.written()))
}

/// `Sin[x]^p Cos[x]^q` over `(0, Pi/2)` for a symbolic exponent.
fn quarter_period(f: &Expr, var: &str) -> Option<KernelIntegral> {
  let mut exponents = [Expr::Integer(0), Expr::Integer(0)];
  let mut constant = Expr::Integer(1);
  for factor in collect_multiplicative_factors(f) {
    if is_constant_wrt(&factor, var) {
      constant = multiply(&constant, &factor);
      continue;
    }
    let (base, exponent) =
      as_power(&factor).unwrap_or((&factor, Expr::Integer(1)));
    let Expr::FunctionCall { name, args } = base else {
      return None;
    };
    let slot = match name.as_str() {
      "Sin" | "Tan" => 0,
      "Cos" | "Cot" => 1,
      _ => return None,
    };
    if !matches!(&args[..], [Expr::Identifier(v)] if v == var)
      || !is_constant_wrt(&exponent, var)
    {
      return None;
    }
    exponents[slot] = add(&exponents[slot], &exponent);
    if matches!(name.as_str(), "Tan" | "Cot") {
      exponents[1 - slot] = add(&exponents[1 - slot], &negated(&exponent));
    }
  }
  if !exponents.iter().any(has_parameters) {
    let rational = |e: &Expr| crate::functions::math_ast::expr_to_rational(e);
    let ((p, d), (q, e)) = (rational(&exponents[0])?, rational(&exponents[1])?);
    if d.max(e) < 2 || p <= -d || q <= -e {
      return None;
    }
    let lone = match (p, q) {
      (_, 0) => Some((p, d)),
      (0, _) => Some((q, e)),
      _ => None,
    };
    if let Some((p, d)) = lone {
      let value = evaluate(&times2(constant, lone_wave_power(p, d)));
      return Some(KernelIntegral::Value(value, vec![]));
    }
  }
  let mut conditions = Conditions::new();
  let half = |e: &Expr| {
    evaluate(&times2(
      make_rational(1, 2),
      plus2(Expr::Integer(1), e.clone()),
    ))
  };
  for e in &exponents {
    conditions.require(&add(e, &Expr::Integer(1)))?;
  }
  let [p, q] = exponents;
  let sum = evaluate(&call1(
    "Expand",
    plus(vec![
      Expr::Integer(1),
      times2(make_rational(1, 2), plus2(p.clone(), q.clone())),
    ]),
  ));
  let gamma = |e: Expr| call1("Gamma", e);
  if let Some((a, b)) = crate::functions::math_ast::expr_to_rational(&half(&p))
    && let Expr::Integer(n) = sum
  {
    // `Gamma[r] Gamma[1 - r]` for the fractional part, and the steps.
    let r = a.rem_euclid(b);
    let steps = |from: i128, to: i128| -> Vec<Expr> {
      (0..(to - from) / b)
        .map(|j| make_rational(from + j * b, b))
        .collect()
    };
    let mut factors = steps(r, a);
    factors.extend(steps(b - r, n * b - a));
    factors.push(constant);
    factors.push(const_expr("Pi"));
    factors.push(call1("Csc", times2(const_expr("Pi"), make_rational(r, b))));
    let value = evaluate(&div2(
      times(factors),
      times2(Expr::Integer(2), factorial(n - 1)),
    ));
    return Some(KernelIntegral::Value(value, conditions.written()));
  }
  let value = evaluate(&div2(
    times(vec![constant, gamma(half(&p)), gamma(half(&q))]),
    times2(Expr::Integer(2), gamma(sum)),
  ));
  Some(KernelIntegral::Value(value, conditions.written()))
}

/// `x^p E^(r x)` over `(0, end)` for a symbolic `p`: the difference of the
/// complete and the incomplete gamma function.
fn truncated_gamma(f: &Expr, var: &str, hi: &Expr) -> Option<KernelIntegral> {
  let terms = terms_of(f, var)?;
  let [t] = &terms[..] else {
    return None;
  };
  if t.rates.is_empty() || !has_parameters(&t.power) {
    return None;
  }
  let mut conditions = Conditions::new();
  let decay = negated(&t.linear_rate()?);
  if conditions.facts.sign(&decay) != Some(1) {
    return None;
  }
  conditions.require(&add(&t.power, &Expr::Integer(1)))?;
  let whole = over_half_line(t, &mut conditions)?;
  let rest = beyond(t, hi, &mut conditions)?;
  Some(KernelIntegral::Value(
    evaluate(&minus2(whole, rest)),
    conditions.written(),
  ))
}

/// The integral of `Sin[x]^(p/d)` over a quarter period, `p/d > -1` no
/// integer. The half-integer powers step down to the lemniscate constants.
fn lone_wave_power(p: i128, d: i128) -> Expr {
  let half = |n: i128| pow2(Expr::Integer(n), make_rational(1, 2));
  if d == 2 {
    let start = if (p + 1).rem_euclid(4) == 0 { -1 } else { 1 };
    let base = if start == -1 {
      times2(half(2), call1("EllipticK", make_rational(1, 2)))
    } else {
      times2(
        pow2(
          div2(Expr::Integer(2), const_expr("Pi")),
          make_rational(1, 2),
        ),
        pow2(call1("Gamma", make_rational(3, 4)), Expr::Integer(2)),
      )
    };
    // `I[p] = (p - 1)/p I[p - 2]`
    let mut factors: Vec<Expr> = (start + 4..=p)
      .step_by(4)
      .map(|p| make_rational(p - 2, p))
      .collect();
    factors.push(base);
    return times(factors);
  }
  div2(
    times(vec![
      make_rational(d, p + d),
      pow2(const_expr("Pi"), make_rational(1, 2)),
      call1("Gamma", make_rational(p + 3 * d, 2 * d)),
    ]),
    call1("Gamma", make_rational(p + 2 * d, 2 * d)),
  )
}

/// Whether `f` has a sine or cosine under a fractional power.
pub fn has_fractional_wave(f: &Expr, var: &str) -> bool {
  collect_multiplicative_factors(f).iter().any(|factor| {
    as_power(factor).is_some_and(|(base, exponent)| {
      matches!(base, Expr::FunctionCall { name, args }
        if matches!(name.as_str(), "Sin" | "Cos")
          && matches!(&args[..], [Expr::Identifier(v)] if v == var))
        && crate::functions::math_ast::expr_to_rational(&exponent)
          .is_some_and(|(_, d)| d > 1)
    })
  })
}

/// The integral of `f` over `(lo, hi)` by a gamma or beta function formula,
/// `None` for an integrand or range of another kind.
pub fn kernel_integral(
  f: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<KernelIntegral> {
  if is_constant_wrt(f, var) || contains_var(lo, var) || contains_var(hi, var) {
    return None;
  }
  let infinite = is_infinity(hi) || is_negative_infinity(lo);
  crate::quietly(|| {
    if infinite && let Some(result) = improper(f, var, lo, hi) {
      return Some(result);
    }
    if !is_zero(lo) {
      return None;
    }
    if !infinite {
      if let Some(result) = truncated_gamma(f, var, hi) {
        return Some(result);
      }
      if expr_to_string(hi) == "Pi/2" {
        return quarter_period(f, var);
      }
      // The sine is even about the quarter period.
      if expr_to_string(hi) == "Pi"
        && has_fractional_wave(f, var)
        && !crate::functions::dsolve_tools::mentions_head(f, "Cos")
      {
        return match quarter_period(f, var)? {
          KernelIntegral::Value(value, conditions) => {
            Some(KernelIntegral::Value(
              evaluate(&times2(Expr::Integer(2), value)),
              conditions,
            ))
          }
          KernelIntegral::Divergent => Some(KernelIntegral::Divergent),
        };
      }
    }
    beta_integral(f, var, hi)
  })
}

/// `-x^p (r x)^(-p) Gamma[p + 1, r x]/r` for the antiderivative of
/// `x^p E^(-r x)` with a symbolic `p`.
pub fn incomplete_gamma_primitive(f: &Expr, var: &str) -> Option<Expr> {
  let terms = terms_of(f, var)?;
  let [t] = &terms[..] else {
    return None;
  };
  if t.rates.is_empty() || !has_parameters(&t.power) {
    return None;
  }
  let decay = negated(&t.linear_rate()?);
  let p = add(&t.power, &Expr::Integer(1));
  let x = id_expr(var);
  let argument = evaluate(&times2(decay.clone(), x.clone()));
  let scale = if matches!(decay, Expr::Integer(1)) {
    Expr::Integer(1)
  } else if crate::functions::polynomial_ast::collect_additive_terms(&p)
    .iter()
    .any(|t| crate::functions::math_ast::expr_to_rational(t).is_some())
  {
    // One power of `x` cancels: `x^m/(r (r x)^m)` for `x^(m + 1)/(r x)^(m +
    // 1)`; the size of a negative number `r` leaves the power.
    let m = &t.power;
    match crate::functions::math_ast::try_eval_to_f64(&decay) {
      Some(r) if r < 0.0 => neg(times(vec![
        pow2(negated(&decay), negated(&p)),
        pow2(x.clone(), m.clone()),
        pow2(negated(&x), negated(m)),
      ])),
      Some(_) => {
        times2(pow2(x, p.clone()), pow2(argument.clone(), negated(&p)))
      }
      None => div2(
        times2(pow2(x, m.clone()), pow2(argument.clone(), negated(m))),
        decay.clone(),
      ),
    }
  } else {
    times2(pow2(x, p.clone()), pow2(argument.clone(), negated(&p)))
  };
  Some(evaluate(&neg(times(vec![
    t.coefficient.clone(),
    scale,
    call("Gamma", vec![p, argument]),
  ]))))
}
