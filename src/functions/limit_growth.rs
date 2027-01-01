//! Limits at infinity from the growth of the parts of an expression.
//!
//! As `t -> Infinity` an expression built from powers, logarithms,
//! exponentials and oscillating functions is expanded into a [`Germ`]: a sum
//! of terms `c w(t) E^(g(t)) t^p Log[t]^q` in falling order, with `w` a
//! product of bounded oscillations and `g` a sum of `t^k Log[t]^l`, plus a
//! remainder that is small next to a given growth. The leading term is the
//! limit. Coefficients, rates and exponents may be symbolic: which of two
//! terms wins, and where the leading one goes, then depends on signs, which
//! [`AssumedSigns`] derives from the assumptions. Where they do not settle a
//! sign, the limit holds under a condition on it, like Wolfram's
//! `ConditionalExpression[0, s > 0]` for `Limit[E^(-s t), t -> Infinity]`.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::functions::assumed_sign::{
  AssumedSigns, mentions_imaginary_unit, parameters,
};
use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::math_ast::{
  expr_to_rational, make_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::{
  BinaryOperator, ComparisonOp, Expr, UnaryOperator, expr_to_string,
};

type Rat = (i128, i128);

/// Terms of the expansions of `(1 + r)^p`, `E^r`, `Log[1 + r]`, … kept.
const SERIES_ORDER: usize = 4;
/// Terms a germ may have, and arithmetic steps one limit may take.
const MAX_TERMS: usize = 60;
const MAX_STEPS: usize = 4000;

/// `c t^k Log[t]^l` in the exponent of a growth, with `t^k Log[t]^l`
/// growing faster than `Log[t]`.
#[derive(Clone, Debug)]
struct Rate {
  k: Rat,
  l: i128,
  c: Expr,
}

/// `E^(sum of rates) t^pow Log[t]^lg Log[Log[t]]^llg`.
#[derive(Clone, Debug)]
struct Growth {
  rates: Vec<Rate>,
  pow: Expr,
  lg: Expr,
  llg: Expr,
}

#[derive(Clone, Debug)]
struct Term {
  coefficient: Expr,
  /// Bounded oscillating factors, sorted by their printed form.
  oscillation: Vec<Expr>,
  growth: Growth,
}

/// A sum of terms in falling order, up to `o(error)`.
#[derive(Clone, Debug)]
struct Germ {
  terms: Vec<Term>,
  error: Option<Growth>,
}

/// Where a limit goes.
#[derive(Debug)]
pub enum GrowthLimit {
  Value(Expr),
  /// The expression depends on a sign that nothing is known about.
  UnknownSign,
  /// Not an expression this analysis covers.
  Unsupported,
}

struct Analysis {
  var: String,
  facts: AssumedSigns,
  /// Conditions taken for signs the facts leave open; `None` when the caller
  /// needs an unconditional limit.
  conditions: Option<Vec<(Expr, i8)>>,
  /// Parameters whose reality the argument relies on.
  needs_real: BTreeSet<String>,
  /// The rates of the waves met (`w` in `Cos[w t]`).
  frequencies: Vec<Expr>,
  unknown_sign: bool,
  /// Whether an open sign is taken so that the growth it belongs to decays,
  /// the case in which an improper integral converges.
  prefer_decay: bool,
  steps: usize,
}

fn evaluate(e: &Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone())
}

fn rat_cmp(a: Rat, b: Rat) -> Ordering {
  (a.0 * b.1).cmp(&(b.0 * a.1))
}

impl Growth {
  fn one() -> Growth {
    Growth {
      rates: Vec::new(),
      pow: Expr::Integer(0),
      lg: Expr::Integer(0),
      llg: Expr::Integer(0),
    }
  }

  fn is_one(&self) -> bool {
    self.rates.is_empty()
      && matches!(self.pow, Expr::Integer(0))
      && matches!(self.lg, Expr::Integer(0))
      && matches!(self.llg, Expr::Integer(0))
  }

  fn times(&self, other: &Growth) -> Growth {
    let mut rates = self.rates.clone();
    for r in &other.rates {
      match rates
        .iter_mut()
        .find(|q| rat_cmp(q.k, r.k).is_eq() && q.l == r.l)
      {
        Some(q) => q.c = add(&q.c, &r.c),
        None => rates.push(r.clone()),
      }
    }
    rates.retain(|r| !is_zero(&r.c));
    rates.sort_by(|a, b| rat_cmp(b.k, a.k).then(b.l.cmp(&a.l)));
    Growth {
      rates,
      pow: add(&self.pow, &other.pow),
      lg: add(&self.lg, &other.lg),
      llg: add(&self.llg, &other.llg),
    }
  }

  fn power(&self, p: &Expr) -> Growth {
    Growth {
      rates: self
        .rates
        .iter()
        .map(|r| Rate {
          c: multiply(&r.c, p),
          ..r.clone()
        })
        .collect(),
      pow: multiply(&self.pow, p),
      lg: multiply(&self.lg, p),
      llg: multiply(&self.llg, p),
    }
  }

  fn inverse(&self) -> Growth {
    self.power(&Expr::Integer(-1))
  }
}

fn add(a: &Expr, b: &Expr) -> Expr {
  match (a, b) {
    (Expr::Integer(0), x) | (x, Expr::Integer(0)) => x.clone(),
    _ => evaluate(&plus2(a.clone(), b.clone())),
  }
}

fn multiply(a: &Expr, b: &Expr) -> Expr {
  match (a, b) {
    (Expr::Integer(1), x) | (x, Expr::Integer(1)) => x.clone(),
    (Expr::Integer(0), _) | (_, Expr::Integer(0)) => Expr::Integer(0),
    _ => evaluate(&times2(a.clone(), b.clone())),
  }
}

fn is_zero(e: &Expr) -> bool {
  match e {
    Expr::Integer(n) => return *n == 0,
    Expr::Real(x) => return *x == 0.0,
    Expr::Identifier(_) | Expr::Constant(_) => return false,
    Expr::FunctionCall { name, .. } if name == "Rational" => return false,
    _ => {}
  }
  if collect_additive_terms(e).len() < 2 {
    return false;
  }
  // `0. + 0.*I`, what a cancelled inexact complex coefficient leaves.
  if let Some((re, im)) =
    crate::functions::math_ast::numeric_utils::machine_complex_parts(e)
  {
    return re == 0.0 && im == 0.0;
  }
  if let Some(v) = try_eval_to_f64(e) {
    // `2 Log[2] - Log[4]` has no algebraic cancellation.
    return v.abs() <= 1e-9
      && matches!(evaluate(&call1("PossibleZeroQ", e.clone())),
        Expr::Identifier(ref t) if t == "True");
  }
  matches!(
    evaluate(&call1(
      "Expand",
      call1("Numerator", call1("Together", e.clone()))
    )),
    Expr::Integer(0)
  )
}

impl Germ {
  fn constant(e: Expr) -> Germ {
    Germ::single(e, Growth::one())
  }

  fn single(coefficient: Expr, growth: Growth) -> Germ {
    let terms = if is_zero(&coefficient) {
      Vec::new()
    } else {
      vec![Term {
        coefficient,
        oscillation: Vec::new(),
        growth,
      }]
    };
    Germ { terms, error: None }
  }

  fn lead(&self) -> Option<&Term> {
    self.terms.first()
  }

  /// The growth of the whole germ: that of its first term, or its error.
  fn size(&self) -> Option<&Growth> {
    self
      .terms
      .first()
      .map(|t| &t.growth)
      .or(self.error.as_ref())
  }

  fn scaled(&self, c: &Expr) -> Germ {
    Germ {
      terms: self
        .terms
        .iter()
        .map(|t| Term {
          coefficient: multiply(&t.coefficient, c),
          ..t.clone()
        })
        .collect(),
      error: self.error.clone(),
    }
  }
}

impl Analysis {
  fn step(&mut self) -> Option<()> {
    self.steps += 1;
    (self.steps <= MAX_STEPS).then_some(())
  }

  /// Declares the parameters of `e` real for the rest of the argument.
  fn require_real(&mut self, e: &Expr) {
    let mut names = BTreeSet::new();
    parameters(e, &mut names);
    names.remove(&self.var);
    for n in names {
      if !self.facts.is_real_symbol(&n) {
        self.needs_real.insert(n);
      }
    }
  }

  /// The sign of the real coefficient `e`, from the facts or, when the
  /// caller accepts conditions, from a condition taken on it.
  fn sign(&mut self, e: &Expr) -> Option<i8> {
    self.sign_preferring(e, None)
  }

  /// [`Self::sign`], with the sign a condition is to give `e` if it comes to
  /// that.
  fn sign_preferring(&mut self, e: &Expr, wanted: Option<i8>) -> Option<i8> {
    if is_zero(e) {
      return Some(0);
    }
    if let Some(s) = self.facts.sign(e) {
      return Some(s);
    }
    if let Some(re) = self.facts.real_part_by_facts(e)
      && let Some(s) = self.facts.sign(&re)
    {
      return Some(s);
    }
    if mentions_imaginary_unit(e) {
      return None;
    }
    // The sign may follow from the parameters being real (`-s^2`).
    let mut real = self.facts.clone();
    let mut names = BTreeSet::new();
    parameters(e, &mut names);
    if names.is_empty() {
      return None;
    }
    let unknown: Vec<String> = names
      .iter()
      .filter(|n| !self.facts.is_real_symbol(n))
      .cloned()
      .collect();
    for n in &names {
      real.declare_real(n);
    }
    if self.conditions.is_some()
      && let Some(s) = real.sign(e)
    {
      self.needs_real.extend(unknown);
      return Some(s);
    }
    let Some(conditions) = self.conditions.as_mut() else {
      self.unknown_sign = true;
      return None;
    };
    let (form, flip) = primitive_form(e);
    let s = wanted.map_or_else(|| probable_sign(&form), |w| w * flip);
    conditions.push((form.clone(), s));
    self.facts.assume(&comparison(&form, s));
    self.needs_real.extend(unknown);
    Some(s * flip)
  }

  fn compare(&mut self, a: &Growth, b: &Growth) -> Option<Ordering> {
    self.step()?;
    let ratio = a.times(&b.inverse());
    Some(self.sign_of_growth_preferring(&ratio, None)?.cmp(&0))
  }

  /// `1` for a growth that tends to infinity, `-1` for one that tends to 0.
  fn sign_of_growth(&mut self, g: &Growth) -> Option<i8> {
    self.sign_of_growth_preferring(g, self.prefer_decay.then_some(-1))
  }

  fn sign_of_growth_preferring(
    &mut self,
    g: &Growth,
    wanted: Option<i8>,
  ) -> Option<i8> {
    for r in &g.rates {
      let s = self.sign_preferring(&r.c, wanted)?;
      if s != 0 {
        return Some(s);
      }
    }
    for e in [&g.pow, &g.lg, &g.llg] {
      let s = self.sign_preferring(e, wanted)?;
      if s != 0 {
        return Some(s);
      }
    }
    Some(0)
  }

  /// Sorts and merges `terms`, dropping what the error swallows.
  fn collect(
    &mut self,
    terms: Vec<Term>,
    error: Option<Growth>,
  ) -> Option<Germ> {
    let mut out: Vec<Term> = Vec::new();
    for term in terms {
      if is_zero(&term.coefficient) {
        continue;
      }
      if let Some(e) = &error
        && self.compare(&term.growth, e)?.is_lt()
      {
        continue;
      }
      let mut position = out.len();
      let mut merged = false;
      for i in 0..out.len() {
        match self.compare(&term.growth, &out[i].growth)? {
          Ordering::Greater => {
            position = i;
            break;
          }
          Ordering::Equal
            if same_oscillation(&term.oscillation, &out[i].oscillation) =>
          {
            out[i].coefficient = add(&out[i].coefficient, &term.coefficient);
            merged = true;
            break;
          }
          _ => {}
        }
      }
      if !merged {
        out.insert(position, term);
      }
      if out.len() > MAX_TERMS {
        return None;
      }
    }
    out.retain(|t| !is_zero(&t.coefficient));
    Some(Germ { terms: out, error })
  }

  fn larger(
    &mut self,
    a: Option<Growth>,
    b: Option<Growth>,
  ) -> Option<Option<Growth>> {
    Some(match (a, b) {
      (Some(a), Some(b)) => {
        if self.compare(&a, &b)?.is_lt() {
          Some(b)
        } else {
          Some(a)
        }
      }
      (a, b) => a.or(b),
    })
  }

  fn sum(&mut self, parts: Vec<Germ>) -> Option<Germ> {
    let mut error = None;
    let mut terms = Vec::new();
    for p in parts {
      error = self.larger(error, p.error)?;
      terms.extend(p.terms);
    }
    self.collect(terms, error)
  }

  fn product(&mut self, a: &Germ, b: &Germ) -> Option<Germ> {
    self.step()?;
    let mut error = None;
    for (x, y) in [(a, b), (b, a)] {
      if let (Some(size), Some(e)) = (x.size(), &y.error) {
        error = self.larger(error, Some(size.times(e)))?;
      }
    }
    if a.terms.len() * b.terms.len() > 4 * MAX_TERMS {
      return None;
    }
    let mut terms = Vec::with_capacity(a.terms.len() * b.terms.len());
    for x in &a.terms {
      for y in &b.terms {
        let mut oscillation = x.oscillation.clone();
        oscillation.extend(y.oscillation.iter().cloned());
        oscillation.sort_by_key(expr_to_string);
        terms.push(Term {
          coefficient: multiply(&x.coefficient, &y.coefficient),
          oscillation,
          growth: x.growth.times(&y.growth),
        });
      }
    }
    self.collect(terms, error)
  }

  /// `sum c_k r^k` for `k` up to the order kept, with `r -> 0`.
  fn series(
    &mut self,
    r: &Germ,
    coefficient: &dyn Fn(usize) -> Expr,
  ) -> Option<Germ> {
    let mut parts = vec![Germ::constant(coefficient(0))];
    let Some(size) = r.size().cloned() else {
      return parts.pop();
    };
    let cut = size.power(&Expr::Integer(SERIES_ORDER as i128));
    let mut power = Germ::constant(Expr::Integer(1));
    for k in 1..=SERIES_ORDER {
      power = self.product(&power, r)?;
      // Everything beyond the last power kept is the remainder's anyway.
      let error = self.larger(power.error.clone(), Some(cut.clone()))?;
      power = self.collect(power.terms, error)?;
      parts.push(power.scaled(&coefficient(k)));
    }
    if let Some(last) = parts.last_mut() {
      last.error = self.larger(last.error.clone(), Some(cut))?;
    }
    self.sum(parts)
  }

  /// `(lead, (germ - lead)/lead)`.
  fn relative(&mut self, g: &Germ) -> Option<(Term, Germ)> {
    let lead = g.lead()?.clone();
    if !lead.oscillation.is_empty() {
      return None;
    }
    let inverse = lead.growth.inverse();
    let reciprocal =
      evaluate(&pow2(lead.coefficient.clone(), Expr::Integer(-1)));
    let rest = Germ {
      terms: g.terms[1..]
        .iter()
        .map(|t| Term {
          coefficient: multiply(&t.coefficient, &reciprocal),
          oscillation: t.oscillation.clone(),
          growth: t.growth.times(&inverse),
        })
        .collect(),
      error: g.error.as_ref().map(|e| e.times(&inverse)),
    };
    // A remainder of the lead's own order (an oscillation, or a lead known
    // only up to itself) does not vanish next to it.
    for t in &rest.terms {
      if !self.sign_of_growth(&t.growth)?.is_negative() {
        return None;
      }
    }
    Some((lead, rest))
  }

  fn power(&mut self, g: &Germ, p: &Expr) -> Option<Germ> {
    if let Expr::Integer(n) = p
      && (1..=8).contains(n)
      && (g.terms.len() > 1
        || g.lead().is_some_and(|l| !l.oscillation.is_empty()))
    {
      let mut out = g.clone();
      for _ in 1..*n {
        out = self.product(&out, g)?;
      }
      return Some(out);
    }
    let (lead, rest) = self.relative(g)?;
    let head = Germ::single(
      evaluate(&pow2(lead.coefficient.clone(), p.clone())),
      lead.growth.power(p),
    );
    let tail = self.series(&rest, &|k| {
      evaluate(&call("Binomial", vec![p.clone(), Expr::Integer(k as i128)]))
    })?;
    self.product(&head, &tail)
  }

  fn inverse(&mut self, g: &Germ) -> Option<Germ> {
    self.power(g, &Expr::Integer(-1))
  }

  /// The parts of `g` that grow, that stay constant, and that vanish.
  fn split(&mut self, g: &Germ) -> Option<(Vec<Term>, Expr, Germ)> {
    let mut growing = Vec::new();
    let mut constant = Expr::Integer(0);
    let mut small = Germ {
      terms: Vec::new(),
      error: g.error.clone(),
    };
    for t in &g.terms {
      match self.sign_of_growth(&t.growth)? {
        1 => growing.push(t.clone()),
        0 if t.oscillation.is_empty() => {
          constant = add(&constant, &t.coefficient);
        }
        0 => return None,
        _ => small.terms.push(t.clone()),
      }
    }
    if let Some(e) = &g.error
      && self.sign_of_growth(e)? > 0
    {
      return None;
    }
    Some((growing, constant, small))
  }

  fn exponential(&mut self, g: &Germ) -> Option<Germ> {
    let (growing, constant, small) = self.split(g)?;
    let mut growth = Growth::one();
    let mut oscillation = Vec::new();
    for t in growing {
      if !t.oscillation.is_empty() || !t.growth.rates.is_empty() {
        return None;
      }
      let k = expr_to_rational(&t.growth.pow)?;
      let (Expr::Integer(l), Expr::Integer(ll)) = (&t.growth.lg, &t.growth.llg)
      else {
        return None;
      };
      let (l, ll) = (*l, *ll);
      if ll != 0 && (k.0, l, ll) != (0, 0, 1) {
        return None;
      }
      let (re, im) = real_and_imaginary(&t.coefficient)?;
      if !is_zero(&im) {
        self.require_real(&im);
        let phase = Term {
          coefficient: im,
          ..t.clone()
        };
        oscillation.push(evaluate(&pow2(
          const_expr("E"),
          times2(id_expr("I"), self.written(&phase)),
        )));
      }
      if is_zero(&re) {
        continue;
      }
      if ll == 1 {
        growth.lg = add(&growth.lg, &re);
      } else if k.0 == 0 && l == 1 {
        growth.pow = add(&growth.pow, &re);
      } else {
        growth = growth.times(&Growth {
          rates: vec![Rate { k, l, c: re }],
          ..Growth::one()
        });
      }
    }
    let tail = self.series(&small, &|k| {
      make_rational(1, (1..=k as i128).product::<i128>())
    })?;
    oscillation.sort_by_key(expr_to_string);
    let head = Germ {
      terms: vec![Term {
        coefficient: evaluate(&pow2(const_expr("E"), constant)),
        oscillation,
        growth,
      }],
      error: None,
    };
    self.product(&head, &tail)
  }

  fn logarithm(&mut self, g: &Germ) -> Option<Germ> {
    let (lead, rest) = self.relative(g)?;
    if !matches!(lead.growth.llg, Expr::Integer(0)) {
      return None;
    }
    let mut parts = vec![self.series(&rest, &|k| {
      if k == 0 {
        Expr::Integer(0)
      } else {
        make_rational(if k % 2 == 1 { 1 } else { -1 }, k as i128)
      }
    })?];
    parts.push(Germ::constant(evaluate(&call1("Log", lead.coefficient))));
    for r in lead.growth.rates {
      parts.push(Germ::single(
        r.c,
        Growth {
          pow: make_rational(r.k.0, r.k.1),
          lg: Expr::Integer(r.l),
          ..Growth::one()
        },
      ));
    }
    parts.push(Germ::single(
      lead.growth.pow,
      Growth {
        lg: Expr::Integer(1),
        ..Growth::one()
      },
    ));
    parts.push(Germ::single(
      lead.growth.lg,
      Growth {
        llg: Expr::Integer(1),
        ..Growth::one()
      },
    ));
    self.sum(parts)
  }

  /// `(Sin[g], Cos[g])` for a real `g`.
  fn sine_and_cosine(&mut self, g: &Germ) -> Option<(Germ, Germ)> {
    let (growing, constant, small) = self.split(g)?;
    let mut phase = vec![constant];
    for t in &growing {
      if !t.oscillation.is_empty() || mentions_imaginary_unit(&t.coefficient) {
        return None;
      }
      self.frequencies.push(t.coefficient.clone());
      phase.push(self.written(t));
    }
    let phase = evaluate(&plus(phase));
    if !growing.is_empty() {
      self.require_real(&phase);
    }
    let wave = |name: &str| {
      let value = evaluate(&call1(name, phase.clone()));
      if growing.is_empty() {
        return Germ::constant(value);
      }
      let mut germ = Germ::constant(Expr::Integer(1));
      // `Sin[-t]` evaluates to `-Sin[t]`.
      for f in collect_multiplicative_factors(&value) {
        if matches!(f, Expr::Integer(_)) {
          germ.terms[0].coefficient = f;
        } else {
          germ.terms[0].oscillation.push(f);
        }
      }
      germ
    };
    let (sine, cosine) = (wave("Sin"), wave("Cos"));
    if small.size().is_none() {
      return Some((sine, cosine));
    }
    let factorial = |k: usize| (1..=k as i128).product::<i128>();
    let small_sine = self.series(&small, &|k| match k % 4 {
      1 => make_rational(1, factorial(k)),
      3 => make_rational(-1, factorial(k)),
      _ => Expr::Integer(0),
    })?;
    let small_cosine = self.series(&small, &|k| match k % 4 {
      0 => make_rational(1, factorial(k)),
      2 => make_rational(-1, factorial(k)),
      _ => Expr::Integer(0),
    })?;
    let a = self.product(&sine, &small_cosine)?;
    let b = self.product(&cosine, &small_sine)?;
    let c = self.product(&cosine, &small_cosine)?;
    let d = self.product(&sine, &small_sine)?;
    Some((
      self.sum(vec![a, b])?,
      self.sum(vec![c, d.scaled(&Expr::Integer(-1))])?,
    ))
  }

  /// `t`'s term as an expression in the variable.
  fn written(&self, t: &Term) -> Expr {
    let x = id_expr(&self.var);
    let exponent = t
      .growth
      .rates
      .iter()
      .map(|r| {
        times(vec![
          r.c.clone(),
          pow2(x.clone(), make_rational(r.k.0, r.k.1)),
          pow2(call1("Log", x.clone()), Expr::Integer(r.l)),
        ])
      })
      .collect::<Vec<_>>();
    let mut factors = vec![
      t.coefficient.clone(),
      pow2(x.clone(), t.growth.pow.clone()),
      pow2(call1("Log", x.clone()), t.growth.lg.clone()),
      pow2(call1("Log", call1("Log", x)), t.growth.llg.clone()),
    ];
    if !exponent.is_empty() {
      factors.push(pow2(const_expr("E"), plus(exponent)));
    }
    factors.extend(t.oscillation.iter().cloned());
    evaluate(&times(factors))
  }

  /// Where `g` goes: `1`/`-1` for a growing germ of that sign, `0` for a
  /// bounded one. `None` when it has no direction.
  fn direction(&mut self, g: &Germ) -> Option<i8> {
    let lead = g.lead()?.clone();
    if self.sign_of_growth(&lead.growth)? <= 0 {
      return Some(0);
    }
    if !lead.oscillation.is_empty() {
      return None;
    }
    match self.sign(&lead.coefficient)? {
      0 => None,
      s => Some(s),
    }
  }

  fn arc_tangent(&mut self, g: &Germ) -> Option<Germ> {
    let lead = g.lead()?.clone();
    if self.sign_of_growth(&lead.growth)? <= 0 {
      return self.analytic("ArcTan", g);
    }
    if !lead.oscillation.is_empty() {
      return None;
    }
    let c = &lead.coefficient;
    let quarter = match self.facts.sign(c) {
      Some(0) => return None,
      Some(s) => times2(make_rational(i128::from(s), 2), const_expr("Pi")),
      // `Sqrt[c^2]/c` is the sign of a real `c`, the form Wolfram gives.
      None => times(vec![
        make_rational(1, 2),
        const_expr("Pi"),
        pow2(pow2(c.clone(), Expr::Integer(2)), make_rational(1, 2)),
        pow2(c.clone(), Expr::Integer(-1)),
      ]),
    };
    let r = self.inverse(g)?;
    let tail = self.series(&r, &|k| match k {
      1 => Expr::Integer(-1),
      3 => make_rational(1, 3),
      _ => Expr::Integer(0),
    })?;
    self.sum(vec![Germ::constant(evaluate(&quarter)), tail])
  }

  /// `Erfc[g]` for `g -> Infinity`: `E^(-g^2)/(Sqrt[Pi] g)` at first order.
  fn complementary_error(&mut self, g: &Germ) -> Option<Germ> {
    let square = self.product(g, g)?;
    let decay = self.exponential(&square.scaled(&Expr::Integer(-1)))?;
    let r = self.inverse(g)?;
    let mut out = self.product(&decay, &r)?;
    out = out.scaled(&evaluate(&pow2(const_expr("Pi"), make_rational(-1, 2))));
    let lead = out.lead()?.growth.clone();
    out.error = self.larger(out.error.clone(), Some(lead))?;
    self.collect(out.terms, out.error)
  }

  /// `ExpIntegralEi[g]` for `g -> ±Infinity`: `E^g/g` at first order.
  fn exponential_integral(&mut self, g: &Germ) -> Option<Germ> {
    let size = self.exponential(g)?;
    let r = self.inverse(g)?;
    let mut out = self.product(&size, &r)?;
    let next = self.product(&out, &r)?.lead()?.growth.clone();
    out.error = self.larger(out.error.clone(), Some(next))?;
    self.collect(out.terms, out.error)
  }

  /// `LogGamma[x]` for `x -> Infinity` by Stirling's series.
  fn log_gamma(&mut self, x: &Germ) -> Option<Germ> {
    if self.direction(x)? != 1 {
      return None;
    }
    let log = self.logarithm(x)?;
    let shifted =
      self.sum(vec![x.clone(), Germ::constant(make_rational(-1, 2))])?;
    let main = self.product(&shifted, &log)?;
    let r = self.inverse(x)?;
    let tail = self.series(&r, &|k| match k {
      1 => make_rational(1, 12),
      3 => make_rational(-1, 360),
      _ => Expr::Integer(0),
    })?;
    let constant = evaluate(&times2(
      make_rational(1, 2),
      call1("Log", times2(Expr::Integer(2), const_expr("Pi"))),
    ));
    self.sum(vec![
      main,
      x.scaled(&Expr::Integer(-1)),
      Germ::constant(constant),
      tail,
    ])
  }

  /// `Gamma[x]`, by Stirling's series where `x` grows.
  fn gamma(&mut self, x: &Germ) -> Option<Germ> {
    if self.direction(x)? == 0 {
      return self.analytic("Gamma", x);
    }
    let log = self.log_gamma(x)?;
    self.exponential(&log)
  }

  /// `PolyGamma[0, x]` for `x -> Infinity`.
  fn digamma(&mut self, x: &Germ) -> Option<Germ> {
    if self.direction(x)? != 1 {
      return None;
    }
    let log = self.logarithm(x)?;
    let r = self.inverse(x)?;
    let tail = self.series(&r, &|k| match k {
      1 => make_rational(-1, 2),
      2 => make_rational(-1, 12),
      4 => make_rational(1, 120),
      _ => Expr::Integer(0),
    })?;
    self.sum(vec![log, tail])
  }

  /// `f[g]` by the Taylor polynomial at the finite limit of `g`.
  fn analytic(&mut self, name: &str, g: &Germ) -> Option<Germ> {
    let (growing, at, small) = self.split(g)?;
    if !growing.is_empty() {
      return None;
    }
    let x = format!("{}$at", self.var);
    let mut derivative = call1(name, id_expr(&x));
    let mut values = Vec::with_capacity(SERIES_ORDER + 1);
    let mut factorial = 1i128;
    for k in 0..=SERIES_ORDER {
      if k > 0 {
        factorial *= k as i128;
        derivative = evaluate(&call("D", vec![derivative, id_expr(&x)]));
      }
      let value =
        evaluate(&crate::syntax::substitute_variable(&derivative, &x, &at));
      if !is_plain_value(&value) {
        return None;
      }
      values.push(evaluate(&times2(value, make_rational(1, factorial))));
      if small.size().is_none() {
        break;
      }
    }
    if small.size().is_none() {
      return Some(Germ::constant(values.swap_remove(0)));
    }
    self.series(&small, &|k| values[k].clone())
  }

  fn germ(&mut self, e: &Expr) -> Option<Germ> {
    self.step()?;
    if is_constant_wrt(e, &self.var) {
      return is_plain_value(e).then(|| Germ::constant(evaluate(e)));
    }
    match e {
      Expr::Identifier(_) => Some(Germ::single(
        Expr::Integer(1),
        Growth {
          pow: Expr::Integer(1),
          ..Growth::one()
        },
      )),
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => Some(self.germ(operand)?.scaled(&Expr::Integer(-1))),
      Expr::BinaryOp { op, left, right } => match op {
        BinaryOperator::Plus => {
          let parts = vec![self.germ(left)?, self.germ(right)?];
          self.sum(parts)
        }
        BinaryOperator::Minus => {
          let l = self.germ(left)?;
          let r = self.germ(right)?.scaled(&Expr::Integer(-1));
          self.sum(vec![l, r])
        }
        BinaryOperator::Times => {
          let (l, r) = (self.germ(left)?, self.germ(right)?);
          self.product(&l, &r)
        }
        BinaryOperator::Divide => {
          let l = self.germ(left)?;
          let r = self.germ(right)?;
          let r = self.inverse(&r)?;
          self.product(&l, &r)
        }
        BinaryOperator::Power => self.general_power(left, right),
        _ => None,
      },
      Expr::FunctionCall { name, args } => self.function(name, args),
      _ => None,
    }
  }

  fn general_power(&mut self, base: &Expr, exponent: &Expr) -> Option<Germ> {
    if is_constant_wrt(exponent, &self.var) {
      let b = self.germ(base)?;
      return self.power(&b, &evaluate(exponent));
    }
    let g = self.germ(exponent)?;
    if matches!(base, Expr::Constant(c) | Expr::Identifier(c) if c == "E") {
      return self.exponential(&g);
    }
    let b = self.germ(base)?;
    let log = self.logarithm(&b)?;
    let product = self.product(&g, &log)?;
    self.exponential(&product)
  }

  fn function(&mut self, name: &str, args: &[Expr]) -> Option<Germ> {
    match (name, args) {
      ("Plus", _) => {
        let mut parts = Vec::with_capacity(args.len());
        for a in args {
          parts.push(self.germ(a)?);
        }
        self.sum(parts)
      }
      ("Times", _) => {
        let mut out = Germ::constant(Expr::Integer(1));
        for a in args {
          let g = self.germ(a)?;
          out = self.product(&out, &g)?;
        }
        Some(out)
      }
      ("Divide", [a, b]) => {
        let (a, b) = (self.germ(a)?, self.germ(b)?);
        let b = self.inverse(&b)?;
        self.product(&a, &b)
      }
      ("Power", [a, b]) => self.general_power(a, b),
      ("Sqrt", [a]) => self.general_power(a, &make_rational(1, 2)),
      ("Exp", [a]) => {
        let g = self.germ(a)?;
        self.exponential(&g)
      }
      // The upper incomplete gamma function is `x^(a - 1) E^-x` at first
      // order for a large positive `x`.
      ("Gamma", [a, x]) if is_constant_wrt(a, &self.var) => {
        let g = self.germ(x)?;
        if self.direction(&g)? != 1 {
          return None;
        }
        let decay = self.exponential(&g.scaled(&Expr::Integer(-1)))?;
        let p = evaluate(&minus2(a.clone(), Expr::Integer(1)));
        let power = self.power(&g, &p)?;
        let mut out = self.product(&decay, &power)?;
        let lead = out.lead()?.growth.clone();
        out.error = self.larger(out.error.clone(), Some(lead))?;
        self.collect(out.terms, out.error)
      }
      ("HypergeometricPFQ", [Expr::List(a), Expr::List(b), x])
        if b.len() == a.len() + 1 =>
      {
        let rational = |list: &[Expr]| {
          list
            .iter()
            .map(expr_to_rational)
            .collect::<Option<Vec<_>>>()
        };
        let (a, b) = (rational(a)?, rational(b)?);
        let g = self.germ(x)?;
        self.hypergeometric_wave(&a, &b, &g)
      }
      ("PolyGamma", [Expr::Integer(0), x]) => {
        let g = self.germ(x)?;
        self.digamma(&g)
      }
      // `n!/(k! (n - k)!)`.
      ("Binomial", [n, k]) => {
        let one = Expr::Integer(1);
        let upper = self.germ(&plus2(n.clone(), one.clone()))?;
        let lower = self.germ(&plus2(k.clone(), one.clone()))?;
        let rest = self.germ(&plus2(minus2(n.clone(), k.clone()), one))?;
        let mut out = self.gamma(&upper)?;
        for g in [lower, rest] {
          let g = self.gamma(&g)?;
          let g = self.inverse(&g)?;
          out = self.product(&out, &g)?;
        }
        Some(out)
      }
      (_, [a]) => {
        let g = self.germ(a)?;
        self.univariate(name, &g)
      }
      _ => None,
    }
  }

  /// `HypergeometricPFQ[a, b, g]` with one more parameter in `b` than in
  /// `a`, for `g -> -Infinity`: a term
  /// `z^-a_j Product[Gamma[b_k]/Gamma[b_k - a_j]] *
  /// Product[Gamma[a_i - a_j]/Gamma[a_i], i != j]` in `z = -g` for each
  /// `a_j`, and a wave of the amplitude `z^((Total[a] - Total[b] + 1/2)/2)`.
  fn hypergeometric_wave(
    &mut self,
    a: &[Rat],
    b: &[Rat],
    g: &Germ,
  ) -> Option<Germ> {
    let ratio = |r: &Rat| make_rational(r.0, r.1);
    let is_pole = |r: &Rat| r.1 == 1 && r.0 <= 0;
    let minus = |x: &Rat, y: &Rat| {
      expr_to_rational(&evaluate(&minus2(ratio(x), ratio(y))))
    };
    if self.direction(g)? != -1 || a.iter().chain(b).any(is_pole) {
      return None;
    }
    let z = g.scaled(&Expr::Integer(-1));
    let amplitude = evaluate(&times2(
      make_rational(1, 2),
      plus(
        a.iter()
          .map(ratio)
          .chain(b.iter().map(|r| neg(ratio(r))))
          .chain([make_rational(1, 2)])
          .collect(),
      ),
    ));
    let mut error = Some(self.power(&z, &amplitude)?.lead()?.growth.clone());
    let mut parts = Vec::with_capacity(a.len());
    for (j, aj) in a.iter().enumerate() {
      let gamma = |r: &Rat| call1("Gamma", ratio(r));
      let mut factors = Vec::new();
      for bk in b {
        let rest = minus(bk, aj)?;
        factors.push(if is_pole(&rest) {
          Expr::Integer(0)
        } else {
          div2(gamma(bk), gamma(&rest))
        });
      }
      for (_, ai) in a.iter().enumerate().filter(|(i, _)| *i != j) {
        let rest = minus(ai, aj)?;
        // Parameters an integer apart give logarithms.
        if rest.1 == 1 {
          return None;
        }
        factors.push(div2(gamma(&rest), gamma(ai)));
      }
      let next = evaluate(&minus2(Expr::Integer(-1), ratio(aj)));
      let next = self.power(&z, &next)?.lead()?.growth.clone();
      error = self.larger(error, Some(next))?;
      let power = self.power(&z, &evaluate(&neg(ratio(aj))))?;
      parts.push(power.scaled(&evaluate(&times(factors))));
    }
    let mut out = self.sum(parts)?;
    error = self.larger(out.error.take(), error)?;
    self.collect(out.terms, error)
  }

  fn univariate(&mut self, name: &str, g: &Germ) -> Option<Germ> {
    let minus = Expr::Integer(-1);
    let half = make_rational(1, 2);
    match name {
      "Log" => self.logarithm(g),
      "Sin" => Some(self.sine_and_cosine(g)?.0),
      "Cos" => Some(self.sine_and_cosine(g)?.1),
      "Tan" | "Cot" | "Sec" | "Csc" => {
        let (s, c) = self.sine_and_cosine(g)?;
        match name {
          "Tan" => {
            let d = self.inverse(&c)?;
            self.product(&s, &d)
          }
          "Cot" => {
            let d = self.inverse(&s)?;
            self.product(&c, &d)
          }
          "Sec" => self.inverse(&c),
          _ => self.inverse(&s),
        }
      }
      "Sinh" | "Cosh" | "Tanh" | "Coth" | "Sech" | "Csch" => {
        let up = self.exponential(g)?;
        let down = self.exponential(&g.scaled(&minus))?;
        let s = self.sum(vec![
          up.scaled(&half),
          down.scaled(&evaluate(&neg(half.clone()))),
        ])?;
        let c = self.sum(vec![up.scaled(&half), down.scaled(&half)])?;
        match name {
          "Sinh" => Some(s),
          "Cosh" => Some(c),
          "Tanh" => {
            let d = self.inverse(&c)?;
            self.product(&s, &d)
          }
          "Coth" => {
            let d = self.inverse(&s)?;
            self.product(&c, &d)
          }
          "Sech" => self.inverse(&c),
          _ => self.inverse(&s),
        }
      }
      "Gamma" => self.gamma(g),
      "LogGamma" => self.log_gamma(g),
      "Factorial" | "HarmonicNumber" => {
        let next =
          self.sum(vec![g.clone(), Germ::constant(Expr::Integer(1))])?;
        if name == "Factorial" {
          return self.gamma(&next);
        }
        let digamma = self.digamma(&next)?;
        self.sum(vec![digamma, Germ::constant(const_expr("EulerGamma"))])
      }
      "ArcTan" => self.arc_tangent(g),
      "ArcCot" => {
        let r = self.inverse(g)?;
        self.arc_tangent(&r)
      }
      "ExpIntegralEi" if self.direction(g)? != 0 => {
        self.exponential_integral(g)
      }
      "Erf" | "Erfc" => match self.direction(g)? {
        0 => self.analytic(name, g),
        s => {
          let tail = self
            .complementary_error(&g.scaled(&Expr::Integer(i128::from(s))))?;
          // `Erfc[-x] = 2 - Erfc[x]`, `Erf = 1 - Erfc`.
          let (constant, scale) = match (name, s) {
            ("Erf", _) => (i128::from(s), -i128::from(s)),
            (_, 1) => (0, 1),
            _ => (2, -1),
          };
          let tail = tail.scaled(&Expr::Integer(scale));
          self.sum(vec![Germ::constant(Expr::Integer(constant)), tail])
        }
      },
      "Abs" | "Sign" => {
        let lead = g.lead()?.clone();
        if !lead.oscillation.is_empty() {
          return None;
        }
        let c = &lead.coefficient;
        match (self.facts.sign(c), name) {
          (Some(0), _) => None,
          (Some(s), "Sign") => {
            Some(Germ::constant(Expr::Integer(i128::from(s))))
          }
          (Some(s), _) => Some(g.scaled(&Expr::Integer(i128::from(s)))),
          (None, "Sign") => {
            Some(Germ::constant(evaluate(&call1("Sign", c.clone()))))
          }
          (None, _) => {
            Some(g.scaled(&evaluate(&div2(call1("Abs", c.clone()), c.clone()))))
          }
        }
      }
      "ArcSin" | "ArcCos" | "ArcSinh" | "ArcCosh" | "ArcTanh" | "BesselJ"
      | "AiryAi" | "AiryBi" | "SinIntegral" | "PolyLog" => {
        self.analytic(name, g)
      }
      _ => None,
    }
  }

  /// The limit read off the leading term.
  fn limit_of(&mut self, g: &Germ) -> Option<Expr> {
    let Some(lead) = g.lead().cloned() else {
      return match &g.error {
        None => Some(Expr::Integer(0)),
        Some(e) => (self.sign_of_growth(e)? <= 0).then_some(Expr::Integer(0)),
      };
    };
    match self.sign_of_growth(&lead.growth)? {
      -1 => Some(Expr::Integer(0)),
      0 => {
        // A lone wave of constant amplitude has no limit.
        if let [w] = lead.oscillation.as_slice()
          && is_real_wave(w)
          && lead.growth.is_one()
          && g.terms.iter().filter(|t| t.growth.is_one()).count() == 1
        {
          return Some(id_expr("Indeterminate"));
        }
        if !lead.growth.is_one()
          || g
            .terms
            .iter()
            .take_while(|t| t.growth.is_one())
            .any(|t| !t.oscillation.is_empty())
        {
          return None;
        }
        // `Sqrt[a^2]` is `a` where `a > 0` is assumed.
        Some(if self.facts.is_empty() {
          lead.coefficient
        } else {
          evaluate(&crate::functions::polynomial_ast::apply_active_assumptions(
            &lead.coefficient,
          ))
        })
      }
      _ => {
        if !lead.oscillation.is_empty() {
          // A wave that keeps its full amplitude has no limit, whatever else
          // of the same order there is.
          return matches!(lead.oscillation.as_slice(), [w] if is_real_wave(w))
            .then(|| id_expr("Indeterminate"));
        }
        let known = self.facts.sign(&lead.coefficient).is_some()
          || self.conditions.as_ref().is_some_and(|c| !c.is_empty())
            && !mentions_imaginary_unit(&lead.coefficient);
        let mut names = BTreeSet::new();
        parameters(&lead.coefficient, &mut names);
        if names.is_empty() && try_eval_to_f64(&lead.coefficient).is_none() {
          return Some(evaluate(&call1("DirectedInfinity", lead.coefficient)));
        }
        let direction = if known {
          Expr::Integer(i128::from(self.sign(&lead.coefficient)?))
        } else {
          lead.coefficient
        };
        Some(evaluate(&times2(direction, id_expr("Infinity"))))
      }
    }
  }
}

fn is_real_wave(w: &Expr) -> bool {
  matches!(w, Expr::FunctionCall { name, .. }
    if matches!(name.as_str(), "Sin" | "Cos"))
}

fn same_oscillation(a: &[Expr], b: &[Expr]) -> bool {
  a.len() == b.len()
    && a
      .iter()
      .zip(b)
      .all(|(x, y)| expr_to_string(x) == expr_to_string(y))
}

/// A value that can serve as a coefficient: nothing infinite or undefined in
/// it, no unevaluated operation, no function nothing is known about.
fn is_plain_value(e: &Expr) -> bool {
  match e {
    Expr::Identifier(s) | Expr::Constant(s) => !matches!(
      s.as_str(),
      "Infinity" | "ComplexInfinity" | "Indeterminate" | "Undefined"
    ),
    Expr::Integer(_)
    | Expr::BigInteger(_)
    | Expr::Real(_)
    | Expr::BigFloat(..) => true,
    Expr::FunctionCall { name, args } => {
      !matches!(
        name.as_str(),
        "DirectedInfinity" | "ConditionalExpression" | "Interval" | "Piecewise"
      ) && args.iter().all(is_plain_value)
    }
    Expr::CurriedCall { args, .. } => args.iter().all(is_plain_value),
    Expr::BinaryOp { left, right, .. } => {
      is_plain_value(left) && is_plain_value(right)
    }
    Expr::UnaryOp { operand, .. } => is_plain_value(operand),
    _ => false,
  }
}

/// The real and imaginary parts of `c`, its parameters being real.
fn real_and_imaginary(c: &Expr) -> Option<(Expr, Expr)> {
  if !mentions_imaginary_unit(c) {
    return Some((c.clone(), Expr::Integer(0)));
  }
  let part =
    |head: &str| evaluate(&call1("ComplexExpand", call1(head, c.clone())));
  let (re, im) = (part("Re"), part("Im"));
  (!mentions_imaginary_unit(&re) && !mentions_imaginary_unit(&im))
    .then_some((re, im))
}

/// `e` without a common numeric factor and, when all its terms are negative,
/// with the opposite sign: `(form, sign)` with `sign form` of `e`'s sign.
fn primitive_form(e: &Expr) -> (Expr, i8) {
  let expanded = evaluate(&call1("Expand", e.clone()));
  let terms = collect_additive_terms(&expanded);
  let numeric = |t: &Expr| -> f64 {
    collect_multiplicative_factors(t)
      .iter()
      .filter(|f| {
        let mut p = BTreeSet::new();
        parameters(f, &mut p);
        p.is_empty()
      })
      .filter_map(try_eval_to_f64)
      .product()
  };
  let flip = if terms.iter().all(|t| numeric(t) < 0.0) {
    -1
  } else {
    1
  };
  if terms.len() > 1 {
    let form = if flip < 0 {
      evaluate(&call1("Expand", neg(expanded)))
    } else {
      expanded
    };
    return (form, flip);
  }
  // A single term: its symbolic factors, a lone denominator turned over
  // (`1/a` has the sign of `a`).
  let mut factors: Vec<Expr> = Vec::new();
  for f in collect_multiplicative_factors(&expanded) {
    let mut names = BTreeSet::new();
    parameters(&f, &mut names);
    if names.is_empty() {
      continue;
    }
    factors.push(match &f {
      Expr::BinaryOp {
        op: BinaryOperator::Power,
        left,
        right,
      } if matches!(right.as_ref(), Expr::Integer(n) if n % 2 != 0) => {
        (**left).clone()
      }
      Expr::FunctionCall { name, args }
        if name == "Power"
          && matches!(args.get(1), Some(Expr::Integer(n)) if n % 2 != 0) =>
      {
        args[0].clone()
      }
      _ => f.clone(),
    });
  }
  (evaluate(&times(factors)), flip)
}

/// The sign a generic parameter set gives `form`: every parameter a little
/// above 1, and a difference that vanishes there taken as negative.
fn probable_sign(form: &Expr) -> i8 {
  if matches!(form, Expr::FunctionCall { name, .. } if name == "Log") {
    return 1;
  }
  let mut names = BTreeSet::new();
  parameters(form, &mut names);
  let mut at = form.clone();
  for n in &names {
    at = crate::syntax::substitute_variable(&at, n, &Expr::Real(1.1));
  }
  match try_eval_to_f64(&evaluate(&call1("N", at))) {
    Some(v) if v > 1e-9 => 1,
    Some(_) => -1,
    None => 1,
  }
}

fn comparison(form: &Expr, sign: i8) -> Expr {
  Expr::Comparison {
    operands: vec![form.clone(), Expr::Integer(0)],
    operators: vec![if sign > 0 {
      ComparisonOp::Greater
    } else {
      ComparisonOp::Less
    }],
  }
}

/// The condition `form > 0` or `form < 0` as Wolfram writes it: solved for a
/// lone parameter (`s > 1`), a difference compared (`a > b`).
pub fn written_condition(form: &Expr, sign: i8) -> Expr {
  let plain = comparison(form, sign);
  let mut names = BTreeSet::new();
  parameters(form, &mut names);
  let terms = collect_additive_terms(form);
  if terms.len() < 2 {
    return plain;
  }
  if names.len() == 1
    && let Some(name) = names.first()
    && matches!(
      evaluate(&call(
        "PolynomialQ",
        vec![form.clone(), id_expr(name)]
      )),
      Expr::Identifier(ref t) if t == "True"
    )
  {
    let solved = evaluate(&call(
      "Reduce",
      vec![plain.clone(), id_expr(name), id_expr("Reals")],
    ));
    return if expr_to_string(&solved).contains("Reduce") {
      plain
    } else {
      solved
    };
  }
  let is_symbol = |e: &Expr| {
    !collect_multiplicative_factors(e)
      .iter()
      .any(|f| try_eval_to_f64(f).is_some_and(|v| v.abs() != 1.0))
  };
  if let [a, b] = terms.as_slice()
    && is_symbol(a)
    && is_symbol(b)
  {
    let negated = |e: &Expr| evaluate(&neg(e.clone()));
    let greater = |x: &Expr, y: &Expr| Expr::Comparison {
      operands: vec![x.clone(), y.clone()],
      operators: vec![ComparisonOp::Greater],
    };
    let leading_minus = |e: &Expr| expr_to_string(e).starts_with('-');
    if sign > 0 && leading_minus(b) && !leading_minus(a) {
      return greater(a, &negated(b));
    }
    if sign < 0 && leading_minus(a) && !leading_minus(b) {
      return greater(&negated(a), b);
    }
  }
  plain
}

/// `value` under the conditions the analysis took, or plain.
fn with_conditions(value: Expr, analysis: &Analysis, f: &Expr) -> Expr {
  let Some(taken) = analysis.conditions.as_deref() else {
    return value;
  };
  if taken.is_empty() && analysis.needs_real.is_empty() {
    return value;
  }
  // Next to a sign condition Wolfram takes an unknown frequency positive
  // too, rather than just real.
  let frequencies = analysis
    .frequencies
    .iter()
    .filter(|w| !taken.is_empty() && analysis.facts.sign(w).is_none())
    .filter(|w| matches!(w, Expr::Identifier(_)))
    .map(|w| (w.clone(), 1));
  let mut decided = BTreeSet::new();
  let mut signs: Vec<Expr> = taken
    .iter()
    .cloned()
    .chain(frequencies)
    .map(|(form, s)| {
      parameters(&form, &mut decided);
      written_condition(&form, s)
    })
    .collect();
  signs.sort_by_key(expr_to_string);
  signs.dedup_by_key(|e| expr_to_string(e));
  // The other parameters of the expression have to be real.
  let mut order: Vec<String> = Vec::new();
  let mut stack = vec![f];
  while let Some(e) = stack.pop() {
    if let Expr::Identifier(n) = e {
      let mut one = BTreeSet::new();
      parameters(e, &mut one);
      if !one.is_empty()
        && *n != analysis.var
        && !decided.contains(n)
        && !analysis.facts.is_real_symbol(n)
        && !order.contains(n)
      {
        order.push(n.clone());
      }
    }
    stack.extend(crate::syntax::expr_children(e).into_iter().rev());
  }
  let mut parts = Vec::new();
  match order.len() {
    0 => {}
    1 => {
      parts.push(call("Element", vec![id_expr(&order[0]), id_expr("Reals")]));
    }
    _ => parts.push(call(
      "Element",
      vec![
        call("Alternatives", order.iter().map(|n| id_expr(n)).collect()),
        id_expr("Reals"),
      ],
    )),
  }
  parts.extend(signs);
  let condition = if parts.len() == 1 {
    parts.swap_remove(0)
  } else {
    call("And", parts)
  };
  call("ConditionalExpression", vec![value, condition])
}

/// `f` written in `far`, where `var -> point` (from the side `1` above or
/// `-1` below when `point` is finite) is `far -> Infinity`.
fn moved_to_infinity(
  f: &Expr,
  var: &str,
  point: &Expr,
  side: i128,
  far: &str,
) -> Expr {
  let t = id_expr(far);
  let replacement = if crate::functions::calculus_ast::is_infinity(point) {
    t
  } else if crate::functions::calculus_ast::is_negative_infinity(point) {
    neg(t)
  } else {
    plus2(
      point.clone(),
      times2(Expr::Integer(side), pow2(t, Expr::Integer(-1))),
    )
  };
  let moved = crate::syntax::substitute_variable(f, var, &replacement);
  crate::quietly(|| evaluate(&moved))
}

/// The limit of an antiderivative at an end of an improper integral, and the
/// conditions `(form, sign)` under which it has that value: where the facts
/// leave it open, every term is taken to decay.
pub fn limit_at_integration_end(
  antiderivative: &Expr,
  var: &str,
  point: &Expr,
  side: i128,
) -> Option<(Expr, Vec<(Expr, i8)>)> {
  let far = format!("{var}$far");
  let moved = moved_to_infinity(antiderivative, var, point, side, &far);
  crate::quietly(|| {
    let terms = collect_additive_terms(&moved);
    let mut facts = AssumedSigns::active();
    let mut conditions: Vec<(Expr, i8)> = Vec::new();
    let mut values = Vec::with_capacity(terms.len());
    for term in terms {
      let mut analysis = Analysis {
        var: far.clone(),
        facts: facts.clone(),
        conditions: Some(Vec::new()),
        needs_real: BTreeSet::new(),
        frequencies: Vec::new(),
        unknown_sign: false,
        prefer_decay: true,
        steps: 0,
      };
      let germ = analysis.germ(&term)?;
      let value = analysis.limit_of(&germ)?;
      if !is_plain_value(&value) {
        return None;
      }
      values.push(value);
      conditions.extend(analysis.conditions.unwrap_or_default());
      // An oscillation is bounded for a real frequency only.
      for w in &analysis.frequencies {
        let mut names = BTreeSet::new();
        parameters(w, &mut names);
        if !names.iter().all(|n| facts.is_real_symbol(n)) {
          conditions.push((w.clone(), 0));
        }
      }
      facts = analysis.facts;
    }
    Some((evaluate(&plus(values)), conditions))
  })
}

/// The limit of `f` as `var -> Infinity`. With `conditional`, a sign that the
/// assumptions leave open is settled by a condition on the result.
pub fn limit_by_growth(f: &Expr, var: &str, conditional: bool) -> GrowthLimit {
  let saved = crate::snapshot_warnings();
  crate::push_quiet();
  let mut analysis = Analysis {
    var: var.to_string(),
    facts: AssumedSigns::active(),
    conditions: conditional.then(Vec::new),
    needs_real: BTreeSet::new(),
    frequencies: Vec::new(),
    unknown_sign: false,
    prefer_decay: false,
    steps: 0,
  };
  let value = analysis
    .germ(f)
    .and_then(|g| analysis.limit_of(&g))
    .map(|v| with_conditions(v, &analysis, f));
  crate::pop_quiet();
  crate::restore_warnings(saved);
  match value {
    Some(v) => GrowthLimit::Value(v),
    None if analysis.unknown_sign => GrowthLimit::UnknownSign,
    None => GrowthLimit::Unsupported,
  }
}

/// The limit of `f` as `var -> point` from the growth of the parts of `f`:
/// `point` is `±Infinity`, or finite and approached from the sides given
/// (`1` above, `-1` below), which have to agree.
pub fn limit_by_growth_at(
  f: &Expr,
  var: &str,
  point: &Expr,
  sides: &[i128],
  conditional: bool,
) -> GrowthLimit {
  if crate::functions::calculus_ast::is_infinity(point) {
    return limit_by_growth(f, var, conditional);
  }
  let far = format!("{var}$far");
  if crate::functions::calculus_ast::is_negative_infinity(point) {
    let moved = moved_to_infinity(f, var, point, 1, &far);
    return limit_by_growth(&moved, &far, conditional);
  }
  let mut result: Option<Expr> = None;
  for side in sides {
    let near = moved_to_infinity(f, var, point, *side, &far);
    match limit_by_growth(&near, &far, conditional) {
      GrowthLimit::Value(v) => match &result {
        Some(r) if expr_to_string(r) != expr_to_string(&v) => {
          return GrowthLimit::Value(id_expr("Indeterminate"));
        }
        _ => result = Some(v),
      },
      other => return other,
    }
  }
  result.map_or(GrowthLimit::Unsupported, GrowthLimit::Value)
}
