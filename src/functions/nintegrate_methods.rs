//! Ways of `NIntegrate` besides machine quadrature: splitting an integrand
//! with conditions into parts over regions, Monte Carlo sampling, and
//! quadrature with a `WorkingPrecision` beyond the machine's.

use crate::functions::math_ast::bigfloat_fast::FastTranscendental;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use astro_float::{BigFloat, RoundingMode};

use crate::functions::calculus_ast::{
  gk11_panel, is_constant_wrt, is_infinity, is_negative_infinity,
};
use crate::functions::math_ast::numerical::{
  bigfloat_from_f64, bigfloat_to_string, expr_to_bigfloat, with_astro_consts,
};
use crate::functions::math_ast::{make_rational, try_eval_to_f64};
use crate::functions::ode_ast::CompiledReal;
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
};
use crate::helpers::*;
use crate::syntax::{
  BinaryOperator, ComparisonOp, Expr, UnaryOperator, expr_children,
  expr_to_string, substitute_variable,
};

const RM: RoundingMode = RoundingMode::ToEven;

fn evaluate(e: &Expr) -> Expr {
  crate::evaluator::evaluate_expr_to_expr(e).unwrap_or_else(|_| e.clone())
}

/// `integrand` as a sum of parts `g Boole[region]` where it has an `If`, a
/// `Piecewise` or a step whose condition involves the integration variables,
/// `None` when it has no such factor. The parts integrate over their regions
/// instead of across the jumps at the boundary.
pub fn region_parts(integrand: &Expr, vars: &[String]) -> Option<Vec<Expr>> {
  let mentions = |e: &Expr| vars.iter().any(|v| contains_var(e, v));
  let mut parts = Vec::new();
  let mut plain = Vec::new();
  let mut changed = false;
  for term in collect_additive_terms(integrand) {
    let factors = collect_multiplicative_factors(&term);
    let split = factors.iter().enumerate().find_map(|(i, f)| {
      conditional_values(f)
        .filter(|cases| cases.iter().any(|(_, c)| mentions(c)))
        .map(|cases| (i, cases))
    });
    let Some((i, cases)) = split else {
      plain.push(term);
      continue;
    };
    changed = true;
    for (value, condition) in cases {
      if matches!(value, Expr::Integer(0)) {
        continue;
      }
      let mut product = factors.clone();
      product[i] = value;
      product.push(call1("Boole", condition));
      let part = evaluate(&times(product));
      // A value may hold another condition.
      match region_parts(&part, vars) {
        Some(inner) => parts.extend(inner),
        None => parts.push(part),
      }
    }
  }
  if !changed {
    return None;
  }
  if !plain.is_empty() {
    parts.push(evaluate(&plus(plain)));
  }
  Some(parts)
}

/// The values of a factor that switches, with the conditions they hold
/// under; the conditions exclude each other.
fn conditional_values(e: &Expr) -> Option<Vec<(Expr, Expr)>> {
  let Expr::FunctionCall { name, args } = e else {
    return None;
  };
  let not = |c: &Expr| evaluate(&call1("Not", c.clone()));
  match (name.as_str(), &args[..]) {
    ("If", [c, a, b]) => {
      Some(vec![(a.clone(), c.clone()), (b.clone(), not(c))])
    }
    // A step is 1 where all its arguments are positive. The two differ only
    // at 0, on the boundary of the region.
    ("UnitStep" | "HeavisideTheta", [_, ..]) => {
      let inside = args
        .iter()
        .map(|x| Expr::Comparison {
          operands: vec![x.clone(), Expr::Integer(0)],
          operators: vec![ComparisonOp::GreaterEqual],
        })
        .collect();
      Some(vec![(Expr::Integer(1), evaluate(&call("And", inside)))])
    }
    ("Piecewise", [Expr::List(cases), rest @ ..]) if rest.len() < 2 => {
      let default = rest.first().cloned().unwrap_or(Expr::Integer(0));
      let mut out = Vec::with_capacity(cases.len() + 1);
      let mut before: Vec<Expr> = Vec::new();
      for case in cases {
        let Expr::List(pair) = case else {
          return None;
        };
        let [value, condition] = &pair[..] else {
          return None;
        };
        let mut all = before.clone();
        all.push(condition.clone());
        out.push((value.clone(), evaluate(&call("And", all))));
        before.push(not(condition));
      }
      out.push((default, evaluate(&call("And", before))));
      Some(out)
    }
    _ => None,
  }
}

/// What sampling ended with.
pub struct MonteCarlo {
  pub value: f64,
  pub error: f64,
  pub points: u32,
  pub converged: bool,
}

/// The mean of `integrand` over uniformly distributed points of the
/// (iterated) region `ranges` times its volume. The points are drawn in
/// batches until the standard error is below `goal` relative to the value or
/// `max_points` are used.
pub fn monte_carlo(
  integrand: &Expr,
  ranges: &[(String, Expr, Expr)],
  goal: f64,
  max_points: u32,
) -> Option<MonteCarlo> {
  use rand::{RngExt, SeedableRng};
  const BATCH: u32 = 1000;
  const SEED: u64 = 0x0057_6F78_6921;
  let names: Vec<String> = ranges.iter().map(|r| r.0.clone()).collect();
  let compile = |e: &Expr, known: usize| {
    CompiledReal::new(&evaluate(&call1("N", e.clone())), &names[..known])
  };
  let mut bounds = Vec::with_capacity(ranges.len());
  for (k, (_, lo, hi)) in ranges.iter().enumerate() {
    bounds.push((compile(lo, k)?, compile(hi, k)?));
  }
  let compiled = CompiledReal::new(integrand, &names);
  let value_at = |x: &[f64]| -> Option<f64> {
    if let Some(v) = compiled.as_ref().map(|c| c.eval(x))
      && v.is_finite()
    {
      return Some(v);
    }
    let mut e = integrand.clone();
    for (name, v) in names.iter().zip(x) {
      e = substitute_variable(&e, name, &Expr::Real(*v));
    }
    try_eval_to_f64(&crate::quietly(|| evaluate(&call1("N", e))))
      .filter(|v| v.is_finite())
  };
  let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(SEED);
  let (mut sum, mut squares, mut points) = (0.0, 0.0, 0u32);
  let mut x = Vec::with_capacity(names.len());
  loop {
    for _ in 0..BATCH.min(max_points - points) {
      x.clear();
      let mut volume = 1.0;
      for (lo, hi) in &bounds {
        let (a, b) = (lo.eval(&x), hi.eval(&x));
        if !a.is_finite() || !b.is_finite() {
          return None;
        }
        x.push(a + (b - a) * rng.random::<f64>());
        volume *= b - a;
      }
      let v = volume * value_at(&x)?;
      sum += v;
      squares += v * v;
      points += 1;
    }
    let n = f64::from(points);
    let value = sum / n;
    let error = ((squares / n - value * value).max(0.0) / n).sqrt();
    let converged = error <= goal * value.abs();
    if converged || points >= max_points {
      return Some(MonteCarlo {
        value,
        error,
        points,
        converged,
      });
    }
  }
}

/// Integrand evaluations a precise quadrature may take.
const PRECISE_POINTS: u32 = 100_000;
/// Digits carried beyond the `WorkingPrecision`.
const GUARD: usize = 12;
/// Halvings of the step of the double exponential rule.
const PRECISE_LEVELS: u32 = 7;

/// Arithmetic with `digits` digits.
struct Precise {
  digits: usize,
  bits: usize,
  points: Cell<u32>,
  rules: RefCell<HashMap<usize, Rc<Vec<(BigFloat, BigFloat)>>>>,
  /// Set when a node of the double-exponential rule rounds to a singular
  /// end before the terms have become negligible.
  cut_off: Cell<bool>,
}

/// Whether `x` is less than `10^-digits` of `next_to`.
fn small(x: &BigFloat, next_to: &BigFloat, digits: f64) -> bool {
  if x.is_zero() {
    return true;
  }
  let (Some(a), Some(b)) = (x.exponent(), next_to.exponent()) else {
    return false;
  };
  !next_to.is_zero()
    && f64::from(a) < f64::from(b) - digits * std::f64::consts::LOG2_10
}

#[derive(Clone)]
enum End {
  Finite(BigFloat),
  Below,
  Above,
}

impl Precise {
  fn add(&self, a: &BigFloat, b: &BigFloat) -> BigFloat {
    a.add(b, self.bits, RM)
  }

  fn sub(&self, a: &BigFloat, b: &BigFloat) -> BigFloat {
    a.sub(b, self.bits, RM)
  }

  fn mul(&self, a: &BigFloat, b: &BigFloat) -> BigFloat {
    a.mul(b, self.bits, RM)
  }

  fn div(&self, a: &BigFloat, b: &BigFloat) -> BigFloat {
    a.div(b, self.bits, RM)
  }

  fn real(&self, x: f64) -> BigFloat {
    bigfloat_from_f64(x, self.bits)
  }

  fn exp(&self, x: &BigFloat) -> Option<BigFloat> {
    with_astro_consts(|cc| x.exp_fast(self.bits, RM, cc)).ok()
  }

  fn expr(&self, x: &BigFloat) -> Option<Expr> {
    let digits = with_astro_consts(|cc| bigfloat_to_string(x, None, RM, cc))
      .ok()?
      .ok()?;
    Some(Expr::BigFloat(digits, self.digits as f64 + 5.0))
  }

  /// The numeric `e` with all digits.
  fn number(&self, e: &Expr) -> Option<BigFloat> {
    let direct =
      with_astro_consts(|cc| expr_to_bigfloat(e, self.bits, RM, cc)).ok()?;
    if let Ok(v) = direct
      && !v.is_nan()
    {
      return (!v.is_inf()).then_some(v);
    }
    let value = crate::quietly(|| {
      evaluate(&call(
        "N",
        vec![e.clone(), Expr::Integer(self.digits as i128 + 5)],
      ))
    });
    if !matches!(value, Expr::BigFloat(..) | Expr::Integer(_) | Expr::Real(_)) {
      return None;
    }
    with_astro_consts(|cc| expr_to_bigfloat(&value, self.bits, RM, cc))
      .ok()?
      .ok()
  }

  fn at(&self, e: &Expr, var: &str, x: &BigFloat) -> Option<BigFloat> {
    self
      .arithmetic(e, var, x)
      .or_else(|| self.number(&substitute_variable(e, var, &self.expr(x)?)))
  }

  /// `e` at `var = x` when it consists of operations the numbers have
  /// themselves; a substitution and an evaluation take many times longer.
  fn arithmetic(&self, e: &Expr, var: &str, x: &BigFloat) -> Option<BigFloat> {
    let at = |e: &Expr| self.arithmetic(e, var, x);
    let power = |base: &Expr, exponent: &Expr| -> Option<BigFloat> {
      if let Expr::Integer(n) = exponent {
        let v = at(base)?;
        let size = usize::try_from(n.unsigned_abs()).ok()?;
        if *n < 0 && v.is_zero() {
          return None;
        }
        let p = v.powi(size, self.bits, RM);
        return Some(if *n < 0 {
          self.div(&self.real(1.0), &p)
        } else {
          p
        });
      }
      if matches!(base, Expr::Constant(c) | Expr::Identifier(c) if c == "E") {
        return self.exp(&at(exponent)?);
      }
      let v = at(base)?;
      let half = matches!(exponent, Expr::FunctionCall { name, args }
        if name == "Rational"
          && matches!(args[..], [Expr::Integer(1), Expr::Integer(2)]));
      (half && v.is_positive()).then(|| v.sqrt(self.bits, RM))
    };
    let value = match e {
      Expr::Identifier(v) if v == var => Some(x.clone()),
      Expr::Integer(_)
      | Expr::BigInteger(_)
      | Expr::BigFloat(..)
      | Expr::Constant(_) => {
        with_astro_consts(|cc| expr_to_bigfloat(e, self.bits, RM, cc))
          .ok()?
          .ok()
      }
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => Some(at(operand)?.neg()),
      Expr::BinaryOp { op, left, right } => match op {
        BinaryOperator::Plus => Some(self.add(&at(left)?, &at(right)?)),
        BinaryOperator::Minus => Some(self.sub(&at(left)?, &at(right)?)),
        BinaryOperator::Times => Some(self.mul(&at(left)?, &at(right)?)),
        BinaryOperator::Divide => {
          let d = at(right)?;
          if d.is_zero() {
            return None;
          }
          Some(self.div(&at(left)?, &d))
        }
        BinaryOperator::Power => power(left, right),
        _ => None,
      },
      Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
        ("Plus", _) => args
          .iter()
          .try_fold(self.real(0.0), |sum, a| Some(self.add(&sum, &at(a)?))),
        ("Times", _) => args
          .iter()
          .try_fold(self.real(1.0), |p, a| Some(self.mul(&p, &at(a)?))),
        ("Rational", [n, d]) => Some(self.div(&at(n)?, &at(d)?)),
        ("Power", [b, n]) => power(b, n),
        ("Boole", [c]) => {
          Some(self.real(f64::from(u8::from(self.holds(c, var, x)?))))
        }
        _ => None,
      },
      _ => None,
    }?;
    (!value.is_nan() && !value.is_inf()).then_some(value)
  }

  /// Whether the condition `c` holds at `var = x`.
  fn holds(&self, c: &Expr, var: &str, x: &BigFloat) -> Option<bool> {
    match c {
      Expr::Identifier(s) if s == "True" || s == "False" => Some(s == "True"),
      Expr::Comparison {
        operands,
        operators,
      } => {
        let values = operands
          .iter()
          .map(|o| self.arithmetic(o, var, x))
          .collect::<Option<Vec<_>>>()?;
        for (pair, op) in values.windows(2).zip(operators) {
          let order = pair[0].cmp(&pair[1])?;
          let holds = match op {
            ComparisonOp::Less => order < 0,
            ComparisonOp::LessEqual => order <= 0,
            ComparisonOp::Greater => order > 0,
            ComparisonOp::GreaterEqual => order >= 0,
            _ => return None,
          };
          if !holds {
            return Some(false);
          }
        }
        Some(true)
      }
      Expr::BinaryOp {
        op: BinaryOperator::And,
        left,
        right,
      } => Some(self.holds(left, var, x)? && self.holds(right, var, x)?),
      Expr::BinaryOp {
        op: BinaryOperator::Or,
        left,
        right,
      } => Some(self.holds(left, var, x)? || self.holds(right, var, x)?),
      Expr::FunctionCall { name, args } if name == "And" || name == "Or" => {
        let all = name == "And";
        for a in args {
          if self.holds(a, var, x)? != all {
            return Some(!all);
          }
        }
        Some(all)
      }
      _ => None,
    }
  }

  fn end(&self, e: &Expr) -> Option<End> {
    if is_infinity(e) {
      return Some(End::Above);
    }
    if is_negative_infinity(e) {
      return Some(End::Below);
    }
    self.number(e).map(End::Finite)
  }

  /// The Gauss–Legendre rule with `n` points on `(0, 1)`.
  fn rule(&self, n: usize) -> Rc<Vec<(BigFloat, BigFloat)>> {
    if let Some(rule) = self.rules.borrow().get(&n) {
      return rule.clone();
    }
    let one = self.real(1.0);
    let two = self.real(2.0);
    let rule: Vec<(BigFloat, BigFloat)> =
      crate::functions::mesh_region::gauss_legendre_unit(n)
        .into_iter()
        .map(|(x, _)| {
          // Newton's method for the zero of `P_n` from its machine value.
          let mut t = self.real(2.0 * x - 1.0);
          let mut slope = one.clone();
          for _ in 0..4 {
            let (mut p, mut q) = (one.clone(), self.real(0.0));
            for k in 0..n {
              let k = k as f64;
              let a = self.mul(&self.mul(&self.real(2.0 * k + 1.0), &t), &p);
              let b = self.mul(&self.real(k), &q);
              q = p;
              p = self.div(&self.sub(&a, &b), &self.real(k + 1.0));
            }
            let square = self.mul(&t, &t);
            slope = self.div(
              &self.mul(&self.real(n as f64), &self.sub(&self.mul(&t, &p), &q)),
              &self.sub(&square, &one),
            );
            t = self.sub(&t, &self.div(&p, &slope));
          }
          let square = self.mul(&t, &t);
          let weight = self.div(
            &one,
            &self.mul(&self.sub(&one, &square), &self.mul(&slope, &slope)),
          );
          (self.div(&self.add(&t, &one), &two), weight)
        })
        .collect();
    let rule = Rc::new(rule);
    self.rules.borrow_mut().insert(n, rule.clone());
    rule
  }

  fn gauss(
    &self,
    f: &dyn Fn(&BigFloat) -> Option<BigFloat>,
    a: &BigFloat,
    b: &BigFloat,
    n: usize,
  ) -> Option<BigFloat> {
    let width = self.sub(b, a);
    let mut sum = self.real(0.0);
    for (x, w) in self.rule(n).iter() {
      let v = f(&self.add(a, &self.mul(&width, x)))?;
      sum = self.add(&sum, &self.mul(w, &v));
    }
    Some(self.mul(&sum, &width))
  }

  /// The integral of `f` between two ends between which it is smooth; at
  /// the ends it may be singular.
  fn between(
    &self,
    f: &dyn Fn(&BigFloat) -> Option<BigFloat>,
    a: &End,
    b: &End,
  ) -> Option<BigFloat> {
    if let (End::Finite(a), End::Finite(b)) = (a, b) {
      let n = self.digits / 2 + 4;
      let mut previous: Option<BigFloat> = None;
      for points in [4, n / 2, n, n + 7] {
        let value = self.gauss(f, a, b, points)?;
        if let Some(old) = &previous
          && small(&self.sub(old, &value), &value, self.digits as f64 - 8.0)
        {
          return Some(value);
        }
        previous = Some(value);
      }
    }
    self.double_exponential(f, a, b)
  }

  /// `x(t)` and `x'(t)` of the substitution for the range.
  fn substitution(
    &self,
    a: &End,
    b: &End,
    t: f64,
  ) -> Option<(BigFloat, BigFloat)> {
    let one = self.real(1.0);
    let two = self.real(2.0);
    let half_pi = with_astro_consts(|cc| cc.pi(self.bits, RM))
      .ok()?
      .div(&two, self.bits, RM);
    let up = self.exp(&self.real(t))?;
    let down = self.div(&one, &up);
    let sinh = self.div(&self.sub(&up, &down), &two);
    let cosh = self.div(&self.add(&up, &down), &two);
    let u = self.mul(&half_pi, &sinh);
    let du = self.mul(&half_pi, &cosh);
    Some(match (a, b) {
      (End::Finite(a), End::Finite(b)) => {
        // The distance from the nearer end keeps its digits.
        let width = self.sub(b, a);
        let e =
          self.exp(&self.mul(&two, &if t > 0.0 { u.neg() } else { u }))?;
        let sum = self.add(&one, &e);
        let distance = self.div(&self.mul(&width, &e), &sum);
        let x = if t > 0.0 {
          self.sub(b, &distance)
        } else {
          self.add(a, &distance)
        };
        let slope = self.div(&self.mul(&two, &distance), &sum);
        (x, self.mul(&slope, &du))
      }
      (End::Finite(a), _) => {
        let e = self.exp(&u)?;
        (self.add(a, &e), self.mul(&e, &du))
      }
      (_, End::Finite(b)) => {
        let e = self.exp(&u)?;
        (self.sub(b, &e), self.mul(&e, &du))
      }
      _ => {
        let e = self.exp(&u)?;
        let inverse = self.div(&one, &e);
        (
          self.div(&self.sub(&e, &inverse), &two),
          self.mul(&self.div(&self.add(&e, &inverse), &two), &du),
        )
      }
    })
  }

  fn double_exponential(
    &self,
    f: &dyn Fn(&BigFloat) -> Option<BigFloat>,
    a: &End,
    b: &End,
  ) -> Option<BigFloat> {
    const FAR: f64 = 7.0;
    let term = |t: f64| -> Option<BigFloat> {
      let (x, slope) = self.substitution(a, b, t)?;
      // A node that rounds to an end, where the integrand may be singular.
      let is_at =
        |end: &End| matches!(end, End::Finite(v) if x.cmp(v) == Some(0));
      if is_at(a) || is_at(b) {
        return Some(self.real(0.0));
      }
      Some(self.mul(&f(&x)?, &slope))
    };
    let mut sum = term(0.0)?;
    let mut previous: Option<BigFloat> = None;
    let mut h = 0.5;
    for level in 0..PRECISE_LEVELS {
      for side in [1.0, -1.0] {
        let (mut k, mut negligible) = (1u32, 0);
        let mut last = self.real(0.0);
        loop {
          let t = f64::from(k) * h;
          if t > FAR || negligible >= 3 {
            break;
          }
          let v = term(side * t)?;
          if v.is_zero()
            && !last.is_zero()
            && !small(&last, &sum, (self.digits - GUARD) as f64 + 3.0)
          {
            self.cut_off.set(true);
          }
          last = v.clone();
          negligible = if small(&v, &sum, self.digits as f64 + 3.0) {
            negligible + 1
          } else {
            0
          };
          // A leading stretch of zeros is not the tail.
          if sum.is_zero() && v.is_zero() && t < 3.0 {
            negligible = 0;
          }
          sum = self.add(&sum, &v);
          k += if level == 0 { 1 } else { 2 };
        }
      }
      let value = self.mul(&sum, &self.real(h));
      // Halving the step squares the error.
      if let Some(old) = &previous
        && small(
          &self.sub(&value, old),
          &value,
          (self.digits - GUARD) as f64 / 2.0 + 2.0,
        )
      {
        return Some(value);
      }
      previous = Some(value);
      h /= 2.0;
    }
    None
  }

  /// The integral of `f` over the iterated `ranges`.
  fn iterated(
    &self,
    f: &Expr,
    ranges: &[(String, Expr, Expr)],
  ) -> Option<BigFloat> {
    let ((var, lo, hi), inner) = ranges.split_first()?;
    let (a, b) = (self.end(lo)?, self.end(hi)?);
    if let (End::Finite(x), End::Finite(y)) = (&a, &b) {
      match x.cmp(y) {
        Some(0) => return Some(self.real(0.0)),
        Some(c) if c > 0 => {
          let mut back = ranges.to_vec();
          back[0] = (var.clone(), hi.clone(), lo.clone());
          return Some(self.iterated(f, &back)?.neg());
        }
        _ => {}
      }
    }
    let value = |x: &BigFloat| -> Option<BigFloat> {
      if inner.is_empty() {
        let used = self.points.get() + 1;
        self.points.set(used);
        if used > PRECISE_POINTS {
          return None;
        }
        return self.at(f, var, x);
      }
      let x = self.expr(x)?;
      let at = |e: &Expr| substitute_variable(e, var, &x);
      let rest: Vec<(String, Expr, Expr)> = inner
        .iter()
        .map(|(v, lo, hi)| (v.clone(), at(lo), at(hi)))
        .collect();
      self.iterated(&at(f), &rest)
    };
    let mut ends = vec![a.clone()];
    ends.extend(self.breaks(f, ranges, &a, &b)?.into_iter().map(End::Finite));
    ends.push(b);
    let mut sum = self.real(0.0);
    for pair in ends.windows(2) {
      sum = self.add(&sum, &self.between(&value, &pair[0], &pair[1])?);
    }
    Some(sum)
  }

  /// The points of the outer range where the integrand, or the inner
  /// integral, stops being smooth.
  fn breaks(
    &self,
    f: &Expr,
    ranges: &[(String, Expr, Expr)],
    a: &End,
    b: &End,
  ) -> Option<Vec<BigFloat>> {
    let ((var, ..), inner) = ranges.split_first()?;
    let mut switches = Vec::new();
    switching_functions(f, &mut switches);
    if switches.is_empty() {
      return Some(Vec::new());
    }
    // A region reaches the end of an inner range where its boundary
    // function vanishes there.
    let mut at_ends = switches.clone();
    for (v, lo, hi) in inner.iter().rev() {
      at_ends = at_ends
        .iter()
        .flat_map(|s| {
          if contains_var(s, v) {
            vec![substitute_variable(s, v, lo), substitute_variable(s, v, hi)]
          } else {
            vec![s.clone()]
          }
        })
        .collect();
    }
    let (End::Finite(a), End::Finite(b)) = (a, b) else {
      return at_ends
        .iter()
        .all(|s| is_constant_wrt(s, var))
        .then(Vec::new);
    };
    let (low, high) = (to_f64(a)?, to_f64(b)?);
    let mut out: Vec<BigFloat> = Vec::new();
    for s in &at_ends {
      if is_constant_wrt(s, var) {
        continue;
      }
      if let Some(roots) = self.quadratic_zeros(s, var, a, b) {
        out.extend(roots);
        continue;
      }
      for x in zeros(s, var, low, high)? {
        out.push(self.refined(s, var, x, low, high)?);
      }
    }
    // Where two crossings of the next range meet, a slice of the region
    // appears.
    if let Some((v, lo, hi)) = inner.first() {
      let count = |x: f64| -> Option<usize> {
        let at = |e: &Expr| substitute_variable(e, var, &Expr::Real(x));
        let (lo, hi) = (
          try_eval_to_f64(&evaluate(&at(lo)))?,
          try_eval_to_f64(&evaluate(&at(hi)))?,
        );
        let mut n = 0;
        for s in &switches {
          if contains_var(s, v)
            && inner[1..].iter().all(|r| !contains_var(s, &r.0))
          {
            n += zeros(&at(s), v, lo, hi)?.len();
          }
        }
        Some(n)
      };
      const SAMPLES: u32 = 40;
      let point =
        |i: u32| low + (high - low) * f64::from(i) / f64::from(SAMPLES);
      let counts = (0..=SAMPLES)
        .map(|i| count(point(i)))
        .collect::<Option<Vec<_>>>()?;
      for i in 0..SAMPLES {
        let (before, after) = (counts[i as usize], counts[i as usize + 1]);
        if before == after {
          continue;
        }
        let (mut x, mut y) = (point(i), point(i + 1));
        for _ in 0..60 {
          let middle = f64::midpoint(x, y);
          if count(middle)? == before {
            x = middle;
          } else {
            y = middle;
          }
        }
        let x = f64::midpoint(x, y);
        // The zeros above are the more exact ones.
        let known = |y: f64| (x - y).abs() <= 1e-9 * (high - low);
        if !known(low)
          && !known(high)
          && !out.iter().filter_map(to_f64).any(known)
        {
          out.push(self.real(x));
        }
      }
    }
    out.sort_by(|x, y| x.cmp(y).unwrap_or(0).cmp(&0));
    let close = self.mul(
      &self.real(high - low),
      &self.exp(
        &self.real((5.0 - self.digits as f64) * std::f64::consts::LN_10),
      )?,
    );
    let mut kept: Vec<BigFloat> = Vec::new();
    for x in out {
      let near = |y: &BigFloat| {
        self.sub(&x, y).abs().cmp(&close).is_some_and(|c| c <= 0)
      };
      if !near(a) && !near(b) && !kept.iter().any(near) {
        kept.push(x);
      }
    }
    Some(kept)
  }

  /// The zeros of `s` between `a` and `b` when it is a polynomial of degree
  /// at most 2. The boundary of a region often leaves the range like a
  /// square root, where machine arithmetic has no digits left.
  fn quadratic_zeros(
    &self,
    s: &Expr,
    var: &str,
    a: &BigFloat,
    b: &BigFloat,
  ) -> Option<Vec<BigFloat>> {
    let width = self.sub(b, a);
    let point = |u: f64| self.add(a, &self.mul(&width, &self.real(u)));
    let value = |u: f64| self.at(s, var, &point(u));
    let two = self.real(2.0);
    let (c, middle, end) = (value(0.0)?, value(0.5)?, value(1.0)?);
    let p = self.sub(
      &self.mul(&two, &self.add(&c, &end)),
      &self.mul(&self.real(4.0), &middle),
    );
    let q = self.sub(&self.sub(&end, &c), &p);
    let size = [&c, &middle, &end]
      .into_iter()
      .filter(|v| !v.is_zero())
      .max_by_key(|v| v.exponent())?
      .clone();
    let digits = self.digits as f64 - 3.0;
    for u in [0.25, 0.8125] {
      let u_big = self.real(u);
      let fit =
        self.add(&self.mul(&self.add(&self.mul(&p, &u_big), &q), &u_big), &c);
      if !small(&self.sub(&fit, &value(u)?), &size, digits) {
        return None;
      }
    }
    let mut roots = Vec::new();
    if small(&p, &size, digits) {
      if !small(&q, &size, digits) {
        roots.push(self.div(&c, &q).neg());
      }
    } else {
      let d = self.sub(
        &self.mul(&q, &q),
        &self.mul(&self.real(4.0), &self.mul(&p, &c)),
      );
      if !d.is_negative() {
        let root = d.sqrt(self.bits, RM);
        let sum = if q.is_negative() {
          self.sub(&q, &root)
        } else {
          self.add(&q, &root)
        };
        let t = self.div(&sum, &two).neg();
        if !t.is_zero() {
          roots.push(self.div(&t, &p));
          roots.push(self.div(&c, &t));
        }
      }
    }
    let (zero, one) = (self.real(0.0), self.real(1.0));
    Some(
      roots
        .into_iter()
        .filter(|u| {
          u.cmp(&zero).is_some_and(|c| c > 0)
            && u.cmp(&one).is_some_and(|c| c < 0)
        })
        .map(|u| self.add(a, &self.mul(&width, &u)))
        .collect(),
    )
  }

  /// The zero of `s` near `x` with all digits, by the secant method.
  fn refined(
    &self,
    s: &Expr,
    var: &str,
    x: f64,
    low: f64,
    high: f64,
  ) -> Option<BigFloat> {
    let value = |x: &BigFloat| self.at(s, var, x);
    let mut x0 = self.real(x);
    let mut x1 = self.real(x + (high - low) * 1e-9);
    let (mut f0, mut f1) = (value(&x0)?, value(&x1)?);
    for _ in 0..12 {
      if f0.is_zero() {
        return Some(x0);
      }
      let slope = self.sub(&f1, &f0);
      if slope.is_zero() {
        break;
      }
      let step = self.div(&self.mul(&f0, &self.sub(&x1, &x0)), &slope);
      let next = self.sub(&x0, &step);
      (x1, f1) = (x0, f0);
      f0 = value(&next)?;
      x0 = next;
      if small(&step, &self.real(high - low), self.digits as f64) {
        break;
      }
    }
    // It stays the zero it started from.
    let moved = to_f64(&x0)? - x;
    Some(if moved.abs() <= 1e-6 * (high - low) {
      x0
    } else {
      self.real(x)
    })
  }
}

fn to_f64(x: &BigFloat) -> Option<f64> {
  with_astro_consts(|cc| bigfloat_to_string(x, None, RM, cc))
    .ok()?
    .ok()?
    .replace("*^", "e")
    .parse()
    .ok()
}

/// The functions at whose zeros a part of `e` switches: the differences of
/// compared sides and the arguments of `Abs`, `Sign` and steps.
pub(crate) fn switching_functions(e: &Expr, out: &mut Vec<Expr>) {
  let mut difference = |a: &Expr, b: &Expr| {
    let d = evaluate(&minus2(a.clone(), b.clone()));
    if !matches!(d, Expr::Integer(_))
      && !out.iter().any(|o| expr_to_string(o) == expr_to_string(&d))
    {
      out.push(d);
    }
  };
  let zero = Expr::Integer(0);
  let half = make_rational(1, 2);
  let one = Expr::Integer(1);
  match e {
    Expr::Comparison { operands, .. } => {
      for pair in operands.windows(2) {
        difference(&pair[0], &pair[1]);
      }
    }
    Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
      (
        "Abs" | "RealAbs" | "Sign" | "UnitStep" | "HeavisideTheta" | "Ramp",
        xs,
      ) => {
        for x in xs {
          difference(x, &zero);
        }
      }
      ("UnitBox", xs) => {
        for x in xs {
          difference(x, &half);
          difference(x, &evaluate(&neg(half.clone())));
        }
      }
      ("UnitTriangle", xs) => {
        for x in xs {
          for bend in [&zero, &one, &Expr::Integer(-1)] {
            difference(x, bend);
          }
        }
      }
      ("Clip", [x]) => {
        difference(x, &one);
        difference(x, &Expr::Integer(-1));
      }
      ("Clip", [x, Expr::List(ends), ..]) => {
        for end in ends {
          difference(x, end);
        }
      }
      ("Min" | "Max", xs) => {
        for (i, a) in xs.iter().enumerate() {
          for b in &xs[i + 1..] {
            difference(a, b);
          }
        }
      }
      ("Less" | "LessEqual" | "Greater" | "GreaterEqual", xs) => {
        for pair in xs.windows(2) {
          difference(&pair[0], &pair[1]);
        }
      }
      ("Inequality", xs) => {
        for (a, b) in xs.iter().step_by(2).zip(xs.iter().skip(2).step_by(2)) {
          difference(a, b);
        }
      }
      _ => {}
    },
    _ => {}
  }
  for child in expr_children(e) {
    switching_functions(child, out);
  }
}

/// The zeros of `s` in `(low, high)` in machine precision: those of a
/// polynomial of degree 2 by formula, others from the changes of sign
/// between samples.
fn zeros(s: &Expr, var: &str, low: f64, high: f64) -> Option<Vec<f64>> {
  if high <= low {
    return Some(Vec::new());
  }
  let compiled = CompiledReal::new(s, &[var.to_string()]);
  let f = |x: f64| -> Option<f64> {
    match &compiled {
      Some(c) => Some(c.eval(&[x])),
      None => try_eval_to_f64(&evaluate(&call1(
        "N",
        substitute_variable(s, var, &Expr::Real(x)),
      ))),
    }
    .filter(|v| v.is_finite())
  };
  let inside = |x: &f64| *x > low && *x < high;
  // Newton's form through three points, tested at two more.
  let width = high - low;
  let at = |u: f64| f(low + width * u);
  if let (Some(f0), Some(f1), Some(f2), Some(f3), Some(f4)) =
    (at(0.0), at(0.5), at(1.0), at(0.3), at(0.8))
  {
    let c = f0;
    let a = 2.0 * (f0 + f2) - 4.0 * f1;
    let b = f2 - f0 - a;
    let size = f0.abs().max(f1.abs()).max(f2.abs());
    let fits = |u: f64, v: f64| ((a * u + b) * u + c - v).abs() <= 1e-12 * size;
    if fits(0.3, f3) && fits(0.8, f4) {
      let roots: Vec<f64> = if a.abs() <= 1e-13 * size {
        if b == 0.0 { vec![] } else { vec![-c / b] }
      } else {
        let d = b * b - 4.0 * a * c;
        if d < 0.0 {
          vec![]
        } else {
          let q = -0.5 * (b + d.sqrt().copysign(b));
          if q == 0.0 {
            vec![0.0]
          } else {
            vec![q / a, c / q]
          }
        }
      };
      return Some(
        roots
          .into_iter()
          .map(|u| low + width * u)
          .filter(inside)
          .collect(),
      );
    }
  }
  const SAMPLES: u32 = 100;
  let mut out = Vec::new();
  let mut last: Option<(f64, f64)> = None;
  for i in 0..=SAMPLES {
    let x = low + width * f64::from(i) / f64::from(SAMPLES);
    let Some(y) = f(x) else {
      last = None;
      continue;
    };
    if y == 0.0 {
      out.push(x);
    } else if let Some((mut p, fp)) = last
      && fp * y < 0.0
    {
      let mut q = x;
      for _ in 0..60 {
        let m = f64::midpoint(p, q);
        if f(m)? * fp > 0.0 {
          p = m;
        } else {
          q = m;
        }
      }
      out.push(f64::midpoint(p, q));
    }
    last = Some((x, y));
  }
  out.retain(inside);
  Some(out)
}

/// An iterated integral with its integrand and inner limits compiled, taken
/// by nested globally adaptive Gauss–Kronrod rules.
pub(crate) struct NestedQuadrature {
  integrand: CompiledReal,
  /// The limits and waypoints of each inner range, functions of the
  /// variables before it.
  limits: Vec<Vec<CompiledReal>>,
  evaluations: Cell<u64>,
}

impl NestedQuadrature {
  /// Evaluations after which another method is to be tried.
  const BUDGET: u64 = 4_000_000;

  /// `None` when a part does not compile.
  pub(crate) fn new(
    integrand: &Expr,
    outer: &str,
    inner: &[Expr],
  ) -> Option<Self> {
    let mut vars = vec![outer.to_string()];
    for range in inner {
      let Expr::List(items) = range else {
        return None;
      };
      let Expr::Identifier(v) = &items[0] else {
        return None;
      };
      vars.push(v.clone());
    }
    let limits = inner
      .iter()
      .map(|range| {
        let Expr::List(items) = range else {
          return None;
        };
        items[1..]
          .iter()
          .map(|e| CompiledReal::new(e, &vars))
          .collect()
      })
      .collect::<Option<_>>()?;
    Some(Self {
      integrand: CompiledReal::new(integrand, &vars)?,
      limits,
      evaluations: Cell::new(0),
    })
  }

  /// The integral with the outer variable between successive `points`, to
  /// the relative tolerance `goal`; `None` when it is not reached.
  pub(crate) fn integrate(&self, points: &[f64], goal: f64) -> Option<f64> {
    let position = vec![0.0; self.limits.len() + 1];
    self.level(0, &RefCell::new(position), points, goal.max(1e-12))
  }

  /// The integral over the variable `depth` and those after it.
  fn level(
    &self,
    depth: usize,
    position: &RefCell<Vec<f64>>,
    points: &[f64],
    goal: f64,
  ) -> Option<f64> {
    let f = |x: f64| -> Option<f64> {
      position.borrow_mut()[depth] = x;
      let Some(limits) = self.limits.get(depth) else {
        self.evaluations.set(self.evaluations.get() + 1);
        let v = self.integrand.eval(&position.borrow());
        return v.is_finite().then_some(v);
      };
      let points = {
        // The later variables do not occur in the limits.
        let at = position.borrow();
        limits
          .iter()
          .map(|l| Some(l.eval(&at)).filter(|v| v.is_finite()))
          .collect::<Option<Vec<f64>>>()?
      };
      // Tighter than the level around it, which would see the error of its
      // samples as roughness.
      self.level(depth + 1, position, &points, (goal * 1e-2).max(1e-13))
    };
    globally_adaptive(&f, points, goal, &|| {
      self.evaluations.get() > Self::BUDGET
    })
  }
}

/// The integral of `f` between successive `points` to the relative tolerance
/// `goal`: the Gauss–Kronrod panel with the largest error is halved until the
/// summed error meets it. `None` when `f` has no value at a node, when the
/// panels cannot be halved any further, or once `exhausted`.
pub(crate) fn globally_adaptive(
  f: &impl Fn(f64) -> Option<f64>,
  points: &[f64],
  goal: f64,
  exhausted: &dyn Fn() -> bool,
) -> Option<f64> {
  const START_PANELS: usize = 4;
  let mut panels = Vec::new();
  for ends in points.windows(2).filter(|w| w[0] != w[1]) {
    let width = (ends[1] - ends[0]) / START_PANELS as f64;
    for k in 0..START_PANELS {
      let a = ends[0] + width * k as f64;
      let b = if k + 1 == START_PANELS {
        ends[1]
      } else {
        a + width
      };
      panels.push(gk11_panel(f, a, b, 0)?);
    }
  }
  loop {
    let size: f64 = panels.iter().map(|p| p.value.abs()).sum();
    let error: f64 = panels.iter().map(|p| p.error).sum();
    if error <= goal * size {
      return Some(panels.iter().map(|p| p.value).sum());
    }
    let (worst, _) = panels
      .iter()
      .enumerate()
      .max_by(|(_, a), (_, b)| a.error.total_cmp(&b.error))?;
    let p = panels.swap_remove(worst);
    let middle = f64::midpoint(p.a, p.b);
    if exhausted()
      || (p.b - p.a).abs() <= 1e-14 * middle.abs().max(f64::MIN_POSITIVE)
    {
      return None;
    }
    panels.push(gk11_panel(f, p.a, middle, 0)?);
    panels.push(gk11_panel(f, middle, p.b, 0)?);
  }
}

/// The zeros of `s` in a range that may be infinite. Towards an infinite end
/// they are looked for on stretches of growing length.
pub(crate) fn zeros_on_range(
  s: &Expr,
  var: &str,
  low: f64,
  high: f64,
) -> Vec<f64> {
  // Not round, so that a zero at a round number is inside a stretch.
  const STRETCHES: [f64; 3] = [10.37, 1003.1, 100_003.7];
  let ranges: Vec<(f64, f64)> = match (low.is_finite(), high.is_finite()) {
    (true, true) => vec![(low, high)],
    (true, false) => {
      let ends = STRETCHES.map(|d| low + d);
      vec![(low, ends[0]), (ends[0], ends[1]), (ends[1], ends[2])]
    }
    (false, true) => {
      let ends = STRETCHES.map(|d| high - d);
      vec![(ends[0], high), (ends[1], ends[0]), (ends[2], ends[1])]
    }
    (false, false) => {
      let [a, b, c] = STRETCHES;
      vec![(-a, a), (a, b), (-b, -a), (b, c), (-c, -b)]
    }
  };
  ranges
    .into_iter()
    .filter_map(|(a, b)| zeros(s, var, a, b))
    .flatten()
    .collect()
}

/// The integral over the iterated `ranges` to `precision` digits; `None` when
/// it does not converge to that.
pub fn precise_integral(
  integrand: &Expr,
  ranges: &[(String, Expr, Expr)],
  precision: i128,
) -> Option<Expr> {
  let digits = usize::try_from(precision).ok().filter(|p| *p <= 200)? + GUARD;
  let bits =
    ((digits as f64 * std::f64::consts::LOG2_10) as usize / 64 + 2) * 64;
  let exact = |e: &Expr| match e {
    // A machine real stands for its shortest decimal form here.
    Expr::Real(x) if x.fract() == 0.0 && x.abs() < 1e15 => {
      make_rational(*x as i128, 1)
    }
    _ => e.clone(),
  };
  let ranges: Vec<(String, Expr, Expr)> = ranges
    .iter()
    .map(|(v, lo, hi)| (v.clone(), exact(lo), exact(hi)))
    .collect();
  let integrand = evaluate(integrand);
  // Next to a strong singularity at an end like `1/3`, the nodes need more
  // digits than the result to stay apart from it.
  let (mut value, mut precise) = (None, None);
  for factor in [1, 2, 4, 8] {
    let attempt = Precise {
      digits,
      bits: factor * bits,
      points: Cell::new(0),
      rules: RefCell::default(),
      cut_off: Cell::new(false),
    };
    value = attempt.iterated(&integrand, &ranges).or(value);
    let settled = value.is_none() || !attempt.cut_off.get();
    precise = Some(attempt);
    if settled {
      break;
    }
  }
  let (value, precise) = (value?, precise?);
  let value = precise.expr(&value)?;
  Some(evaluate(&call("N", vec![value, Expr::Integer(precision)])))
}
