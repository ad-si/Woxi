//! Series at points where a function has no Taylor expansion.
//!
//! The expansion follows the expression: sums, products, powers, logarithms
//! and known functions are carried out on truncated series in `h` (`x - x0`,
//! or `1/x` at infinity) with fractional exponents. A logarithm of `h` goes
//! into the coefficients, as wolframscript has it: `x^x` is
//! `1 + Log[x] x + Log[x]^2 x^2/2 + …`.

use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::math_ast::{
  contains_inexact_real, expr_to_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::{BinaryOperator, Expr, UnaryOperator, expr_children};

/// The end of a series that is known completely.
const EXACT: i128 = i128::MAX / 8;
const MAX_ORDER: i128 = 60;

/// `Σ coefficients[i] h^((min + i)/den)`, known below `h^(end/den)`.
#[derive(Clone)]
struct Puiseux {
  den: i128,
  min: i128,
  coefficients: Vec<Expr>,
  end: i128,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
  Positive,
  Negative,
}

#[derive(Clone, Copy)]
enum Center<'a> {
  Finite(&'a Expr),
  Infinite(Direction),
}

struct Point<'a> {
  var: &'a str,
  center: Center<'a>,
  /// Series are cut above this power of `h`.
  order: i128,
}

fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

pub fn is_zero(e: &Expr) -> bool {
  matches!(e, Expr::Integer(0)) || matches!(e, Expr::Real(r) if *r == 0.0)
}

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn ratio(n: i128, d: i128) -> Expr {
  eval(&div2(int(n), int(d))).unwrap_or_else(|| div2(int(n), int(d)))
}

/// Whether a value shows that a function is singular.
pub fn is_singular(e: &Expr) -> bool {
  if crate::functions::calculus_ast::is_infinity(e)
    || crate::functions::calculus_ast::is_negative_infinity(e)
  {
    return true;
  }
  match e {
    // (The expansion point may well be infinity.)
    Expr::FunctionCall { name, args }
      if name == "SeriesData" && args.len() == 6 =>
    {
      is_singular(&args[2])
    }
    Expr::Identifier(s) | Expr::Constant(s) => {
      matches!(
        s.as_str(),
        "Infinity" | "-Infinity" | "ComplexInfinity" | "Indeterminate"
      )
    }
    Expr::FunctionCall { name, .. } if name == "DirectedInfinity" => true,
    _ => zero_to_symbol(e) || expr_children(e).into_iter().any(is_singular),
  }
}

/// `0^a`, which a Taylor coefficient of `x^a` holds.
fn zero_to_symbol(e: &Expr) -> bool {
  matches!(power(e), Some((base, _)) if is_zero(&base))
}

/// Whether a computed `SeriesData` is no expansion at all.
pub fn is_no_expansion(e: &Expr) -> bool {
  match e {
    Expr::FunctionCall { name, args }
      if name == "SeriesData" && args.len() == 6 =>
    {
      is_singular(&args[2])
    }
    Expr::FunctionCall { name, .. } if name == "Series" => true,
    _ => is_singular(e),
  }
}

/// Whether `e` holds a fractional power of something with `var`.
pub fn has_fractional_power(e: &Expr, var: &str) -> bool {
  if let Some((base, exponent)) = power(e)
    && !is_constant_wrt(&base, var)
    && expr_to_rational(&exponent).is_some_and(|(_, d)| d > 1)
  {
    return true;
  }
  expr_children(e)
    .into_iter()
    .any(|c| has_fractional_power(c, var))
}

/// Whether `e` holds a `BesselY` or `BesselK` of integer order whose argument
/// vanishes at `center`: a logarithmic singularity, where the derivatives of
/// the Taylor formula diverge.
pub fn has_bessel_logarithm(e: &Expr, var: &str, center: &Expr) -> bool {
  if let Expr::FunctionCall { name, args } = e
    && matches!(name.as_str(), "BesselY" | "BesselK")
    && let [Expr::Integer(_), argument] = args.as_slice()
    && !is_constant_wrt(argument, var)
    && eval(&crate::syntax::substitute_variable(argument, var, center))
      .is_some_and(|value| is_zero(&value))
  {
    return true;
  }
  expr_children(e)
    .into_iter()
    .any(|c| has_bessel_logarithm(c, var, center))
}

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
      Some((args[0].clone(), ratio(1, 2)))
    }
    _ => None,
  }
}

/// A coefficient in lowest terms, so that zeros show.
pub fn tidy(e: &Expr) -> Option<Expr> {
  let value = eval(e)?;
  if matches!(value, Expr::Integer(_) | Expr::Real(_))
    || expr_to_rational(&value).is_some()
    || contains_inexact_real(&value)
  {
    return Some(value);
  }
  let value = eval(&call1("Together", call1("Expand", value)))?;
  (!is_singular(&value)).then_some(value)
}

/// Series coefficients with the products of sums in one symbol multiplied
/// out, as wolframscript has them: `(n*(2 - 3*n + n^2))/6` for
/// `Binomial[n, 3]`.
pub fn with_presentable_coefficients(series: Expr) -> Expr {
  let Expr::FunctionCall { name, args } = &series else {
    return series;
  };
  let (true, Some(Expr::List(coefficients))) =
    (name == "SeriesData" && args.len() == 6, args.get(2))
  else {
    return series;
  };
  let shown: Vec<Option<Expr>> =
    coefficients.iter().map(multiplied_out).collect();
  if shown.iter().all(Option::is_none) {
    return series;
  }
  let coefficients: Vec<Expr> = shown
    .into_iter()
    .zip(coefficients.iter())
    .map(|(new, old)| new.unwrap_or_else(|| old.clone()))
    .collect();
  let mut args = args.to_vec();
  args[2] = Expr::List(coefficients.into());
  call("SeriesData", args)
}

fn multiplied_out(coefficient: &Expr) -> Option<Expr> {
  if contains_inexact_real(coefficient) {
    return None;
  }
  let is_sum = |e: &Expr| collect_additive_terms(e).len() > 1;
  // A sum linear in a single symbol, and that symbol.
  let symbol = |e: &Expr| -> Option<String> {
    let mut symbols = Vec::new();
    crate::functions::polynomial_ast::constraint_variables(e, &mut symbols);
    match symbols.as_slice() {
      [one] => Some(one.clone()),
      _ => None,
    }
  };
  let linear_sums = |e: &Expr| {
    let (sums, others): (Vec<Expr>, Vec<Expr>) =
      collect_multiplicative_factors(e)
        .into_iter()
        .partition(is_sum);
    (sums, others)
  };
  let (sums, _) = linear_sums(coefficient);
  let first = symbol(sums.first()?)?;
  if !sums.iter().all(|s| symbol(s).as_deref() == Some(&first)) {
    return None;
  }
  let whole = eval(&call1("Together", coefficient.clone()))?;
  let (sums, mut others) = linear_sums(&whole);
  if sums.len() < 2 {
    // One fraction where that is no longer than the nested ones:
    // `(6*EulerGamma^2 + Pi^2)/12`, but `EulerGamma^2 + Pi^2/6`.
    let size = |e: &Expr| match eval(&call1("LeafCount", e.clone())) {
      Some(Expr::Integer(n)) => n,
      _ => i128::MAX,
    };
    return (!crate::evaluator::expr_equal(&whole, coefficient)
      && size(&whole) <= size(coefficient))
    .then_some(whole);
  }
  others.push(eval(&call1("Expand", times(sums)))?);
  eval(&times(others))
}

fn gcd(a: i128, b: i128) -> i128 {
  if b == 0 { a.abs() } else { gcd(b, a % b) }
}

impl Puiseux {
  fn constant(e: Expr) -> Self {
    Puiseux {
      den: 1,
      min: 0,
      coefficients: vec![e],
      end: EXACT,
    }
    .stripped()
  }

  fn monomial(power: i128) -> Self {
    Puiseux {
      den: 1,
      min: power,
      coefficients: vec![int(1)],
      end: EXACT,
    }
  }

  /// Without zeros at either end.
  fn stripped(mut self) -> Self {
    let leading = self.coefficients.iter().take_while(|c| is_zero(c)).count();
    self.coefficients.drain(..leading);
    self.min += leading as i128;
    while self.coefficients.last().is_some_and(is_zero) {
      self.coefficients.pop();
    }
    if self.coefficients.is_empty() {
      self.min = if self.end == EXACT { 0 } else { self.end };
    }
    self
  }

  fn is_exact_zero(&self) -> bool {
    self.coefficients.is_empty() && self.end == EXACT
  }

  fn rescaled(&self, den: i128) -> Self {
    let k = den / self.den;
    if k == 1 {
      return self.clone();
    }
    let mut coefficients = Vec::new();
    for (i, c) in self.coefficients.iter().enumerate() {
      if i > 0 {
        coefficients.extend((1..k).map(|_| int(0)));
      }
      coefficients.push(c.clone());
    }
    Puiseux {
      den,
      min: self.min * k,
      coefficients,
      end: if self.end == EXACT {
        EXACT
      } else {
        self.end * k
      },
    }
  }

  fn cut(mut self, end: i128) -> Self {
    let keep = (end - self.min).max(0) as usize;
    if self.coefficients.len() > keep {
      self.coefficients.truncate(keep);
      self.end = self.end.min(end);
    } else if self.end != EXACT {
      self.end = self.end.min(end);
    }
    self.stripped()
  }

  /// Cut just above `h^order`.
  fn cut_above(self, order: i128) -> Self {
    let end = order * self.den + 1;
    self.cut(end)
  }

  fn aligned(&self, other: &Self) -> (Self, Self) {
    let den = self.den / gcd(self.den, other.den) * other.den;
    (self.rescaled(den), other.rescaled(den))
  }

  fn plus(&self, other: &Self) -> Option<Self> {
    if self.is_exact_zero() {
      return Some(other.clone());
    }
    if other.is_exact_zero() {
      return Some(self.clone());
    }
    let (a, b) = self.aligned(other);
    let end = a.end.min(b.end);
    let min = a.min.min(b.min);
    let last = (a.min + a.coefficients.len() as i128)
      .max(b.min + b.coefficients.len() as i128)
      .min(end);
    let at = |s: &Self, k: i128| {
      usize::try_from(k - s.min)
        .ok()
        .and_then(|i| s.coefficients.get(i))
        .cloned()
        .unwrap_or(int(0))
    };
    let coefficients = (min..last)
      .map(|k| match (at(&a, k), at(&b, k)) {
        (p, q) if is_zero(&p) => Some(q),
        (p, q) if is_zero(&q) => Some(p),
        (p, q) => tidy(&plus2(p, q)),
      })
      .collect::<Option<Vec<_>>>()?;
    Some(
      Puiseux {
        den: a.den,
        min,
        coefficients,
        end,
      }
      .stripped(),
    )
  }

  fn times(&self, other: &Self, order: i128) -> Option<Self> {
    if self.is_exact_zero() || other.is_exact_zero() {
      return Some(Puiseux::constant(int(0)));
    }
    let (a, b) = self.aligned(other);
    let min = a.min + b.min;
    let bound = |low: i128, end: i128| {
      if end == EXACT { EXACT } else { low + end }
    };
    let end = bound(a.min, b.end).min(bound(b.min, a.end));
    let full = min + (a.coefficients.len() + b.coefficients.len()) as i128 - 1;
    let top = (order * a.den + 1).max(min + 1);
    let last = full.min(end).min(top);
    let end = if full > last { end.min(last) } else { end };
    let mut coefficients = Vec::new();
    for k in 0..(last - min).max(0) as usize {
      let mut terms = Vec::new();
      for (i, p) in a.coefficients.iter().enumerate().take(k + 1) {
        if let Some(q) = b.coefficients.get(k - i)
          && !is_zero(p)
          && !is_zero(q)
        {
          terms.push(times2(p.clone(), q.clone()));
        }
      }
      coefficients.push(if terms.is_empty() {
        int(0)
      } else {
        tidy(&plus(terms))?
      });
    }
    Some(
      Puiseux {
        den: a.den,
        min,
        coefficients,
        end,
      }
      .stripped(),
    )
  }

  fn scaled(&self, factor: &Expr) -> Option<Self> {
    let coefficients = self
      .coefficients
      .iter()
      .map(|c| tidy(&times2(factor.clone(), c.clone())))
      .collect::<Option<Vec<_>>>()?;
    Some(
      Puiseux {
        coefficients,
        ..self.clone()
      }
      .stripped(),
    )
  }

  /// `(c, m, u)` with the series `c h^(m/den) u` and `u = 1 + …`, known to
  /// `order` whole powers above its leading term.
  fn normalized(&self, order: i128) -> Option<(Expr, i128, Vec<Expr>, i128)> {
    let lead = self.coefficients.first()?.clone();
    let room = order * self.den + 1;
    let end = if self.end == EXACT {
      if self.coefficients.len() == 1 {
        EXACT
      } else {
        room
      }
    } else {
      (self.end - self.min).min(room)
    };
    let mut unit = Vec::new();
    for c in self.coefficients.iter().take(end.min(room) as usize) {
      unit.push(if is_zero(c) {
        int(0)
      } else {
        tidy(&div2(c.clone(), lead.clone()))?
      });
    }
    Some((lead, self.min, unit, end))
  }
}

/// `u^a` for `u = 1 + …`, by Miller's recurrence.
fn unit_power(
  unit: &[Expr],
  end: i128,
  exponent: &Expr,
) -> Option<(Vec<Expr>, i128)> {
  if unit.len() == 1 {
    return Some((vec![int(1)], end));
  }
  let mut v = vec![int(1)];
  for k in 1..end {
    let mut terms = Vec::new();
    for (i, u) in unit.iter().enumerate().skip(1) {
      let i = i as i128;
      if i > k {
        break;
      }
      let w = &v[(k - i) as usize];
      if is_zero(u) || is_zero(w) {
        continue;
      }
      let factor = minus2(times2(exponent.clone(), int(i)), int(k - i));
      terms.push(times(vec![factor, u.clone(), w.clone()]));
    }
    v.push(if terms.is_empty() {
      int(0)
    } else {
      tidy(&div2(plus(terms), int(k)))?
    });
  }
  Some((v, end))
}

/// `log u` for `u = 1 + …`.
fn unit_logarithm(unit: &[Expr], end: i128) -> Option<(Vec<Expr>, i128)> {
  if unit.len() == 1 {
    return Some((vec![], end));
  }
  let at = |k: i128| unit.get(k as usize).cloned().unwrap_or(int(0));
  let mut l = vec![int(0)];
  for k in 1..end {
    let mut terms = vec![at(k)];
    for i in 1..k {
      let (a, b) = (&l[i as usize], at(k - i));
      if !is_zero(a) && !is_zero(&b) {
        terms.push(times(vec![ratio(-i, k), a.clone(), b]));
      }
    }
    l.push(tidy(&plus(terms))?);
  }
  Some((l, end))
}

impl Point<'_> {
  fn at_infinity(&self) -> bool {
    matches!(self.center, Center::Infinite(_))
  }

  /// `h` written in the variable.
  fn step(&self) -> Expr {
    let x = id_expr(self.var);
    match self.center {
      Center::Finite(center) => {
        let step = minus2(x, center.clone());
        eval(&step).unwrap_or(step)
      }
      Center::Infinite(_) => pow(x, int(-1)),
    }
  }

  /// `h^(m/den)`, at infinity as a power of the variable.
  fn step_power(&self, m: i128, den: i128) -> Expr {
    match self.center {
      Center::Finite(_) => pow(self.step(), ratio(m, den)),
      Center::Infinite(_) => pow(id_expr(self.var), ratio(-m, den)),
    }
  }

  fn expand(&self, e: &Expr) -> Option<Puiseux> {
    if is_constant_wrt(e, self.var) {
      return Some(Puiseux::constant(e.clone()));
    }
    match e {
      Expr::Identifier(name) if name == self.var => {
        return Some(match self.center {
          Center::Infinite(_) => Puiseux::monomial(-1),
          Center::Finite(center) => Puiseux {
            den: 1,
            min: 0,
            coefficients: vec![center.clone(), int(1)],
            end: EXACT,
          }
          .stripped(),
        });
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => return self.expand(operand)?.scaled(&int(-1)),
      Expr::BinaryOp { op, left, right } => match op {
        BinaryOperator::Plus => {
          return self.expand(left)?.plus(&self.expand(right)?);
        }
        BinaryOperator::Minus => {
          return self
            .expand(left)?
            .plus(&self.expand(right)?.scaled(&int(-1))?);
        }
        BinaryOperator::Times => {
          return self.expand(left)?.times(&self.expand(right)?, self.order);
        }
        BinaryOperator::Divide => {
          let below = self.raised(&self.expand(right)?, &int(-1))?;
          return self.expand(left)?.times(&below, self.order);
        }
        _ => {}
      },
      _ => {}
    }
    if let Some((base, exponent)) = power(e) {
      if is_constant_wrt(&exponent, self.var) {
        return self.raised(&self.expand(&base)?, &exponent);
      }
      let exponent = self.expand(&exponent)?;
      if matches!(&base, Expr::Constant(c) if c == "E") {
        return self.exponential(&exponent);
      }
      let logarithm = self.logarithm(&self.expand(&base)?)?;
      return self.exponential(&exponent.times(&logarithm, self.order)?);
    }
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    match name.as_str() {
      "Plus" => {
        let mut sum = Puiseux::constant(int(0));
        for a in args {
          sum = sum.plus(&self.expand(a)?)?;
          if sum.den == 1 {
            sum = sum.cut_above(self.order);
          }
        }
        return Some(sum);
      }
      "Times" => {
        let mut product = Puiseux::constant(int(1));
        for a in args {
          product = product.times(&self.expand(a)?, self.order)?;
        }
        return Some(product);
      }
      "Log" if args.len() == 1 => {
        return self.logarithm(&self.expand(&args[0])?);
      }
      _ => {}
    }
    let mut dependent = args
      .iter()
      .enumerate()
      .filter(|(_, a)| !is_constant_wrt(a, self.var));
    let (position, argument) = dependent.next()?;
    if dependent.next().is_some() {
      return None;
    }
    let inner = self.expand(argument)?;
    let apply = |a: Expr| {
      let mut args = args.to_vec();
      args[position] = a;
      call(name, args)
    };
    self.composed(name, args, &apply, &inner)
  }

  /// `s^a` for a constant `a`.
  fn raised(&self, s: &Puiseux, exponent: &Expr) -> Option<Puiseux> {
    let (lead, m, unit, end) = s.normalized(self.order)?;
    let (n, d) = expr_to_rational(exponent)?;
    let (unit, end) = unit_power(&unit, end, exponent)?;
    let negative = matches!(self.center, Center::Infinite(Direction::Negative));
    if negative && d > 1 && m != 0 {
      return None;
    }
    let den = s.den * d;
    let shape = Puiseux {
      den: s.den,
      min: 0,
      coefficients: unit,
      end,
    };
    let coefficient = if d == 1
      || m == 0
      || self.at_infinity()
      || m == s.den && try_eval_to_f64(&lead).is_some_and(|c| c > 0.0)
    {
      pow(lead, exponent.clone())
    } else {
      // `Sqrt[x^2]` is no multiple of `x`: the quotient of the two stays.
      let whole =
        eval(&call1("Expand", times2(lead, self.step_power(m, s.den))))?;
      div2(pow(whole, exponent.clone()), self.step_power(m * n, den))
    };
    let shape = shape.scaled(&coefficient)?;
    if (m * n) % d == 0 {
      return Some(
        Puiseux {
          min: shape.min + m * n / d,
          end: if shape.end == EXACT {
            EXACT
          } else {
            shape.end + m * n / d
          },
          ..shape
        }
        .stripped(),
      );
    }
    // A fractional power is cut one of its own steps above the order.
    let shape = shape.rescaled(den);
    let end = if shape.end == EXACT {
      EXACT
    } else {
      shape.end + m * n
    };
    let end = end.min((self.order * den + 1).max(m * n + 1));
    let mut raised = Puiseux {
      min: shape.min + m * n,
      end,
      ..shape
    };
    let known = (end - raised.min).max(0) as usize;
    raised.coefficients.truncate(known);
    Some(raised.stripped())
  }

  fn logarithm(&self, s: &Puiseux) -> Option<Puiseux> {
    let (lead, m, unit, end) = s.normalized(self.order)?;
    let (coefficients, end) = unit_logarithm(&unit, end)?;
    let constant = if m == 0 {
      call1("Log", lead)
    } else if matches!(self.center, Center::Infinite(Direction::Negative)) {
      return None;
    } else if self.at_infinity() {
      plus2(
        call1("Log", lead),
        times2(ratio(-m, s.den), call1("Log", id_expr(self.var))),
      )
    } else if m == s.den && try_eval_to_f64(&lead).is_some_and(|c| c > 0.0) {
      plus2(call1("Log", lead), call1("Log", self.step()))
    } else {
      call1("Log", times2(lead, self.step_power(m, s.den)))
    };
    let constant = eval(&constant)?;
    if is_singular(&constant) {
      return None;
    }
    Puiseux::constant(constant).plus(
      &Puiseux {
        den: s.den,
        min: 0,
        coefficients,
        end,
      }
      .stripped(),
    )
  }

  fn exponential(&self, s: &Puiseux) -> Option<Puiseux> {
    if s.min < 0 || s.end <= 0 {
      return None;
    }
    let (constant, small) = split_constant(s);
    let factor = eval(&pow(const_expr("E"), constant))?;
    let terms = self.terms_needed(&small);
    let mut coefficients = vec![int(1)];
    for k in 1..=terms {
      coefficients
        .push(eval(&div2(coefficients[k as usize - 1].clone(), int(k)))?);
    }
    self.substituted(&coefficients, &small)?.scaled(&factor)
  }

  /// How many powers of `small` matter.
  fn terms_needed(&self, small: &Puiseux) -> i128 {
    if small.is_exact_zero() {
      return 0;
    }
    (self.order * small.den) / small.min.max(1) + 1
  }

  /// `Σ c_k small^k`, where the sum goes on past the given coefficients.
  fn substituted(
    &self,
    coefficients: &[Expr],
    small: &Puiseux,
  ) -> Option<Puiseux> {
    if small.is_exact_zero() {
      return Some(Puiseux::constant(coefficients.first()?.clone()));
    }
    if small.min <= 0 {
      return None;
    }
    let mut sum = Puiseux::constant(int(0));
    for c in coefficients.iter().rev() {
      sum = sum
        .times(small, self.order + 1)?
        .plus(&Puiseux::constant(c.clone()))?;
    }
    let known = small.min * coefficients.len() as i128;
    sum.end = sum.end.min(known);
    let end = sum.end;
    Some(sum.cut(end))
  }

  /// A function of one series.
  fn composed(
    &self,
    name: &str,
    args: &[Expr],
    apply: &dyn Fn(Expr) -> Expr,
    inner: &Puiseux,
  ) -> Option<Puiseux> {
    let one = || Puiseux::constant(int(1));
    let of = |head: &str, s: &Puiseux| {
      let head = head.to_string();
      self.composed(&head.clone(), &[int(0)], &move |a| call1(&head, a), s)
    };
    if inner.min < 0 {
      // `ArcTan[u] = Pi/2 - ArcTan[1/u]` for a large positive `u`.
      let size = inner.coefficients.first().and_then(try_eval_to_f64);
      let side = match self.center {
        Center::Finite(_) => None,
        Center::Infinite(Direction::Positive) => size.map(f64::signum),
        // (An odd power of a negative number is negative.)
        Center::Infinite(Direction::Negative) => size.map(|c| {
          if inner.min % 2 == 0 {
            c.signum()
          } else {
            -c.signum()
          }
        }),
      };
      let small = self.raised(inner, &int(-1))?;
      return match name {
        "ArcTan" if args.len() == 1 && side.is_some() => {
          let side = if side? < 0.0 { -1 } else { 1 };
          let half_turn = times2(const_expr("Pi"), ratio(side, 2));
          Puiseux::constant(eval(&half_turn)?)
            .plus(&of("ArcTan", &small)?.scaled(&int(-1))?)
        }
        "ArcCot" if args.len() == 1 => of("ArcTan", &small),
        "ArcCsc" if args.len() == 1 => of("ArcSin", &small),
        "ArcSec" if args.len() == 1 => of("ArcCos", &small),
        "ArcCoth" if args.len() == 1 => of("ArcTanh", &small),
        "ArcCsch" if args.len() == 1 => of("ArcSinh", &small),
        _ => None,
      };
    }
    if inner.end <= 0 {
      return None;
    }
    let (center, small) = split_constant(inner);
    let terms = self.terms_needed(&small);
    if matches!(name, "BesselY" | "BesselK")
      && let [Expr::Integer(order), _] = args
      && is_zero(&center)
    {
      return self.bessel_second_kind(name, *order, &small);
    }
    if let Some((min, coefficients)) = taylor(apply, &center, terms) {
      let sum = self.substituted(&coefficients, &small)?;
      return if min == 0 {
        Some(sum)
      } else {
        sum.times(&self.raised(&small, &int(min))?, self.order)
      };
    }
    if args.len() == 1 {
      let quotient = |above: Option<&str>, below: &str| {
        let above = match above {
          Some(head) => of(head, inner)?,
          None => one(),
        };
        above.times(&self.raised(&of(below, inner)?, &int(-1))?, self.order)
      };
      let minus_one = Puiseux::constant(int(-1));
      match name {
        "Tan" => return quotient(Some("Sin"), "Cos"),
        "Cot" => return quotient(Some("Cos"), "Sin"),
        "Sec" => return quotient(None, "Cos"),
        "Csc" => return quotient(None, "Sin"),
        "Tanh" => return quotient(Some("Sinh"), "Cosh"),
        "Coth" => return quotient(Some("Cosh"), "Sinh"),
        "Sech" => return quotient(None, "Cosh"),
        "Csch" => return quotient(None, "Sinh"),
        // `ArcSin[1 - 2 t^2] = Pi/2 - 2 ArcSin[t]`.
        "ArcSin" | "ArcCos" if matches!(center, Expr::Integer(1)) => {
          let half =
            one().plus(&inner.scaled(&int(-1))?)?.scaled(&ratio(1, 2))?;
          let t = self.raised(&half, &ratio(1, 2))?;
          let angle = of("ArcSin", &t)?.scaled(&int(2))?;
          return if name == "ArcCos" {
            Some(angle)
          } else {
            Puiseux::constant(eval(&div2(const_expr("Pi"), int(2)))?)
              .plus(&angle.scaled(&int(-1))?)
          };
        }
        // `ArcCosh[1 + 2 t^2] = 2 ArcSinh[t]`.
        "ArcCosh" if matches!(center, Expr::Integer(1)) => {
          let half = inner.plus(&minus_one)?.scaled(&ratio(1, 2))?;
          let t = self.raised(&half, &ratio(1, 2))?;
          return of("ArcSinh", &t)?.scaled(&int(2));
        }
        // `Gamma[u] = Gamma[u + n + 1]/(u (u + 1) … (u + n))`.
        "Gamma" => {
          let Expr::Integer(n) = center else {
            return None;
          };
          if !(-20..=0).contains(&n) {
            return None;
          }
          let shift = |k: i128| inner.plus(&Puiseux::constant(int(k)));
          let mut value = of("Gamma", &shift(1 - n)?)?;
          for k in 0..=-n {
            value =
              value.times(&self.raised(&shift(k)?, &int(-1))?, self.order)?;
          }
          return Some(value);
        }
        _ => {}
      }
    }
    // `PolyGamma[m, u] = PolyGamma[m, u + n + 1] - (-1)^m m! Σ (u + k)^(-m-1)`.
    if name == "PolyGamma"
      && let [Expr::Integer(m), _] = args
      && let Expr::Integer(n) = center
      && (0..=20).contains(m)
      && (-20..=0).contains(&n)
    {
      let shift = |k: i128| inner.plus(&Puiseux::constant(int(k)));
      let far = shift(1 - n)?;
      let mut value = self.composed(name, args, apply, &far)?;
      let factor: i128 =
        (1..=*m).product::<i128>() * if m % 2 == 0 { -1 } else { 1 };
      for k in 0..=-n {
        value = value.plus(
          &self
            .raised(&shift(k)?, &int(-m - 1))?
            .scaled(&int(factor))?,
        )?;
      }
      return Some(value);
    }
    None
  }

  /// `BesselY[n, u]` or `BesselK[n, u]` of an integer order for a small `u`.
  /// With `t = u/2`, `L = Log[t] + EulerGamma` and the harmonic numbers `H`,
  ///
  /// ```text
  /// Pi BesselY[n, u] = Σ (-1)^k t^(n + 2k)/(k! (n + k)!) (2 L - H_k - H_(n+k))
  ///                    - Σ_(k < n) (n - k - 1)!/k! t^(2k - n)
  /// 2 BesselK[n, u]  = -(-1)^n Σ t^(n + 2k)/(k! (n + k)!) (2 L - H_k - H_(n+k))
  ///                    + Σ_(k < n) (-1)^k (n - k - 1)!/k! t^(2k - n)
  /// ```
  fn bessel_second_kind(
    &self,
    name: &str,
    order: i128,
    u: &Puiseux,
  ) -> Option<Puiseux> {
    let n = order.abs();
    if n > MAX_ORDER || u.is_exact_zero() {
      return None;
    }
    let first_solution_alternates = name == "BesselY";
    let sign = |negative: bool| int(if negative { -1 } else { 1 });
    let factorial = |k: i128| call1("Factorial", int(k));
    let half = u.scaled(&ratio(1, 2))?;
    let length = (self.terms_needed(&half) + 1).max(n + 1);
    let mut regular = vec![int(0); length as usize];
    let mut harmonic = regular.clone();
    for k in 0..=(length - 1 - n) / 2 {
      let below = times2(factorial(k), factorial(n + k));
      let coefficient =
        eval(&div2(sign(first_solution_alternates && k % 2 == 1), below))?;
      let numbers = plus2(
        call1("HarmonicNumber", int(k)),
        call1("HarmonicNumber", int(n + k)),
      );
      let at = (n + 2 * k) as usize;
      harmonic[at] = eval(&times(vec![int(-1), coefficient.clone(), numbers]))?;
      regular[at] = coefficient;
    }
    let logarithm = self
      .logarithm(&half)?
      .plus(&Puiseux::constant(id_expr("EulerGamma")))?
      .scaled(&int(2))?;
    let mut sum = self
      .substituted(&regular, &half)?
      .times(&logarithm, self.order)?
      .plus(&self.substituted(&harmonic, &half)?)?;
    if !first_solution_alternates && n % 2 == 0 {
      sum = sum.scaled(&int(-1))?;
    }
    for k in 0..n {
      let negative = first_solution_alternates || k % 2 == 1;
      let coefficient =
        div2(times2(sign(negative), factorial(n - k - 1)), factorial(k));
      let pole = if 2 * k == n {
        Puiseux::constant(int(1))
      } else {
        self.raised(&half, &int(2 * k - n))?
      };
      sum = sum.plus(&pole.scaled(&coefficient)?)?;
    }
    // `BesselY[-n, u] = (-1)^n BesselY[n, u]`, `BesselK[-n, u] = BesselK[n, u]`.
    let mut value = if first_solution_alternates {
      let odd = order < 0 && n % 2 == 1;
      sum.scaled(&div2(sign(odd), const_expr("Pi")))?
    } else {
      sum.scaled(&ratio(1, 2))?
    };
    for coefficient in &mut value.coefficients {
      // A factor common to the terms of a coefficient stands in front.
      let content = eval(&call(
        "FactorTermsList",
        vec![call1("Numerator", coefficient.clone())],
      ));
      if let Some(Expr::List(parts)) = &content
        && matches!(parts.first(), Some(Expr::Integer(k)) if k.abs() > 1)
        && parts.len() > 1
      {
        let over = pow2(call1("Denominator", coefficient.clone()), int(-1));
        let mut factors = parts.to_vec();
        factors.push(over);
        *coefficient = eval(&times(factors))?;
      }
    }
    Some(value)
  }

  fn series_data(&self, s: &Puiseux, order: i128) -> Expr {
    let s = if s.den == 1 || s.end == EXACT || self.order > order.max(0) {
      s.clone().cut((order * s.den + 1).max(if s.den > 1 {
        s.min + 1
      } else {
        i128::MIN
      }))
    } else {
      s.clone()
    };
    let end = if s.end == EXACT {
      order * s.den + 1
    } else {
      s.end
    };
    let min = if s.coefficients.is_empty() {
      end
    } else {
      s.min
    };
    let center = match self.center {
      Center::Finite(c) => c.clone(),
      Center::Infinite(Direction::Positive) => id_expr("Infinity"),
      Center::Infinite(Direction::Negative) => {
        times2(int(-1), id_expr("Infinity"))
      }
    };
    call(
      "SeriesData",
      vec![
        id_expr(self.var),
        center,
        Expr::List(s.coefficients.into()),
        int(min),
        int(end),
        int(s.den),
      ],
    )
  }
}

/// The constant term of a series and the rest of it.
fn split_constant(s: &Puiseux) -> (Expr, Puiseux) {
  if s.min != 0 || s.coefficients.is_empty() {
    return (int(0), s.clone());
  }
  let mut rest = s.clone();
  let constant = std::mem::replace(&mut rest.coefficients[0], int(0));
  (constant, rest.stripped())
}

/// The Taylor coefficients of a function at `center`, or those of its Laurent
/// series and the exponent they start at; `None` for other singularities.
fn taylor(
  apply: &dyn Fn(Expr) -> Expr,
  center: &Expr,
  terms: i128,
) -> Option<(i128, Vec<Expr>)> {
  const T: &str = "System`Private`t";
  let value = eval(&apply(center.clone()));
  // (Only a few functions have a Laurent series that is found elsewhere.)
  let singular = value.as_ref().is_none_or(is_singular);
  let expansion = crate::functions::calculus_ast::taylor_series_ast(&[
    apply(id_expr(T)),
    Expr::List(vec![id_expr(T), center.clone(), int(terms)].into()),
  ])
  .ok()?;
  let Expr::FunctionCall { name, args } = &expansion else {
    return is_constant_wrt(&expansion, T)
      .then(|| (0, vec![expansion.clone()]));
  };
  if name != "SeriesData" {
    return is_constant_wrt(&expansion, T)
      .then(|| (0, vec![expansion.clone()]));
  }
  let [
    _,
    _,
    Expr::List(found),
    Expr::Integer(min),
    _,
    Expr::Integer(1),
  ] = args.as_slice()
  else {
    return None;
  };
  if is_singular(&args[2]) || (singular && *min >= 0) {
    return None;
  }
  let start = (*min).min(0);
  let mut coefficients = vec![int(0); (min - start) as usize];
  coefficients.extend(found.iter().cloned());
  coefficients.resize((terms - start) as usize + 1, int(0));
  Some((start, coefficients))
}

/// `Series[f, {var, center, order}]` where the Taylor formula fails.
pub fn structural_series(
  f: &Expr,
  var: &str,
  center: &Expr,
  order: i128,
) -> Option<Expr> {
  if order.abs() > MAX_ORDER {
    return None;
  }
  let center = if crate::functions::calculus_ast::is_infinity(center) {
    Center::Infinite(Direction::Positive)
  } else if crate::functions::calculus_ast::is_negative_infinity(center) {
    Center::Infinite(Direction::Negative)
  } else if is_constant_wrt(center, var) && !is_singular(center) {
    Center::Finite(center)
  } else {
    return None;
  };
  let result = crate::quietly(|| product_series(f, var, center, order))?;
  (!is_singular(&result)).then_some(result)
}

/// The expansion with enough terms, or `None`.
fn expanded(
  f: &Expr,
  var: &str,
  center: Center,
  order: i128,
) -> Option<(Puiseux, Expr)> {
  for extra in [0, 2, 5, 12] {
    let point = Point {
      var,
      center,
      order: order.max(0) + extra,
    };
    let Some(s) = point.expand(f) else {
      continue;
    };
    if s.end > order * s.den {
      let data = point.series_data(&s, order);
      return Some((s, data));
    }
  }
  None
}

/// Factors without an expansion stand in front of that of the others:
/// `x^a*SeriesData[…]`, `E^SeriesData[x, 0, {1}, -1, 3, 1]`.
fn product_series(
  f: &Expr,
  var: &str,
  center: Center,
  order: i128,
) -> Option<Expr> {
  if let Some((_, data)) = expanded(f, var, center, order) {
    return Some(data);
  }
  // Each term of a sum has its own essential factor (`Sin[x] + Cos[x]`);
  // those that have none make up one series.
  let terms = collect_additive_terms(f);
  if terms.len() > 1 {
    let (plain, essential): (Vec<Expr>, Vec<Expr>) = terms
      .into_iter()
      .partition(|t| expanded(t, var, center, 0).is_some());
    if essential.is_empty() {
      return None;
    }
    let mut parts = Vec::with_capacity(essential.len() + 1);
    if !plain.is_empty() {
      let point = Point { var, center, order };
      let s = with_leading_term(&eval(&plus(plain))?, &point)?;
      parts.push(point.series_data(&s, leading_order(&s, order)));
    }
    for term in essential {
      parts.push(product_series(&term, var, center, order)?);
    }
    return eval(&plus(parts));
  }
  // A factor that is such a sum is multiplied out.
  let factors = collect_multiplicative_factors(f);
  if let Some(i) = factors.iter().position(|factor| {
    collect_additive_terms(factor).len() > 1
      && expanded(factor, var, center, 0).is_none()
  }) {
    let products: Option<Vec<Expr>> = collect_additive_terms(&factors[i])
      .into_iter()
      .map(|term| {
        let mut product = factors.clone();
        product[i] = term;
        eval(&times(product))
      })
      .collect();
    return product_series(&eval(&plus(products?))?, var, center, order);
  }
  let mut ordinary = Vec::new();
  let mut front = Vec::new();
  for factor in factors {
    if expanded(&factor, var, center, 0).is_some() {
      ordinary.push(factor);
      continue;
    }
    if let Some((base, exponent)) = power(&factor)
      && is_constant_wrt(&exponent, var)
      && expr_to_rational(&exponent).is_none()
    {
      // `Sin[x]^a = x^a (Sin[x]/x)^a`.
      let (s, _) = expanded(&base, var, center, order.max(1))?;
      let point = Point { var, center, order };
      let (lead, m, unit, end) = s.normalized(order)?;
      let (coefficients, end) = unit_power(&unit, end, &exponent)?;
      let whole = eval(&times2(lead, point.step_power(m, s.den)))?;
      front.push((
        pow(whole, exponent),
        Some(Puiseux {
          den: s.den,
          min: 0,
          coefficients,
          end,
        }),
      ));
      continue;
    }
    // A function of a series with a pole keeps that series inside.
    let entire = |name: &str| {
      matches!(name, "Sin" | "Cos" | "Sinh" | "Cosh" | "Tan" | "Tanh")
    };
    let inner = match (&factor, power(&factor)) {
      (_, Some((base, exponent))) if matches!(&base, Expr::Constant(c) if c == "E") => {
        exponent
      }
      (Expr::FunctionCall { name, args }, _)
        if args.len() == 1 && entire(name) =>
      {
        args[0].clone()
      }
      _ => return None,
    };
    let (s, data) = expanded(&inner, var, center, order.max(1))?;
    if s.min >= 0 {
      return None;
    }
    let value = match &factor {
      Expr::FunctionCall { name, .. } if entire(name) => call1(name, data),
      _ => pow(const_expr("E"), data),
    };
    front.push((value, None));
  }
  if front.is_empty() {
    return None;
  }
  let point = Point { var, center, order };
  // Next to an essential factor the leading term is always given.
  let essential = front.iter().all(|(_, series)| series.is_none());
  let mut product = Puiseux::constant(int(1));
  if !ordinary.is_empty() {
    let ordinary = times(ordinary);
    product = if essential {
      with_leading_term(&ordinary, &point)?
    } else {
      expanded(&ordinary, var, center, order)?.0
    };
  }
  let mut factors = Vec::new();
  for (factor, series) in front {
    factors.push(factor);
    if let Some(series) = series {
      product = product.times(&series, order)?;
    }
  }
  if product.end == EXACT
    && product.min == 0
    && let [constant] = product.coefficients.as_slice()
  {
    // A constant factor is no series.
    factors.push(constant.clone());
  } else {
    let order = if essential {
      leading_order(&product, order)
    } else {
      order
    };
    factors.push(point.series_data(&product, order));
  }
  eval(&times(factors))
}

/// The expansion of `f` to the order of `point`, or as far as its leading
/// term when that lies beyond.
fn with_leading_term(f: &Expr, point: &Point) -> Option<Puiseux> {
  for further in [0, 1, 3, 10, 40] {
    let (s, _) = expanded(f, point.var, point.center, point.order + further)?;
    if !s.coefficients.is_empty() || s.end == EXACT {
      return Some(s);
    }
  }
  None
}

/// `order`, or that of the leading term of `s` when that lies beyond.
fn leading_order(s: &Puiseux, order: i128) -> i128 {
  if s.den == 1 && !s.coefficients.is_empty() {
    order.max(s.min)
  } else {
    order
  }
}
