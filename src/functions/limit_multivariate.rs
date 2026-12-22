//! Joint limits in several variables, `Limit[f, {x, y} -> {a, b}]`.
//!
//! The point is moved to the origin first; a variable that tends to
//! infinity becomes the reciprocal of one that tends to 0 from above. What
//! has a limit piece by piece gets it. A product of indeterminate form has
//! its analytic factors replaced by their leading Taylor terms, is shown to
//! vanish by bounding it with powers of a positive denominator, and has no
//! limit when two paths into the origin disagree.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::functions::calculus_ast::{
  is_infinity, is_negative_infinity, is_nonfinite_result, limit_ast,
};
use crate::functions::dsolve_tools::{ev, is_zero};
use crate::functions::math_ast::{
  expr_to_rational, make_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
  extract_num_den,
};
use crate::helpers::*;
use crate::syntax::{
  BinaryOperator, Expr, UnaryOperator, expr_to_string, substitute_variable,
};

/// The variables, all tending to 0, and which of them stay positive.
struct Origin {
  vars: Vec<String>,
  positive: Vec<bool>,
  /// What the search found for an expression, by its printed form.
  known: RefCell<HashMap<String, Option<Expr>>>,
}

/// `coefficient * Product[|x_i|^exponents_i]`; `even` when the variables'
/// part cannot be negative.
struct Monomial {
  coefficient: Expr,
  exponents: Vec<f64>,
  even: bool,
}

/// How often an expression is rewritten before the search gives up.
const MAX_DEPTH: usize = 6;

/// The share of a power a logarithm uses up.
const LOGARITHM_WEIGHT: f64 = 1e-6;

/// The joint limit of `f` as `vars` tend to `points`, from the side
/// `direction` (1 above, -1 below, 0 both). `None` when it was not found.
pub fn multivariate_limit(
  f: &Expr,
  vars: &[String],
  points: &[Expr],
  direction: i8,
) -> Option<Expr> {
  crate::quietly(|| {
    let mut shifted = f.clone();
    let mut positive = Vec::with_capacity(vars.len());
    for (var, point) in vars.iter().zip(points) {
      let x = id_expr(var);
      let (moved, one_sided) = if is_infinity(point) {
        (pow(x, Expr::Integer(-1)), true)
      } else if is_negative_infinity(point) {
        (neg(pow(x, Expr::Integer(-1))), true)
      } else if vars.iter().any(|v| contains_var(point, v)) {
        return None;
      } else if direction < 0 {
        (minus2(point.clone(), x), true)
      } else {
        (plus2(point.clone(), x), direction > 0)
      };
      shifted = substitute_variable(&shifted, var, &moved);
      positive.push(one_sided);
    }
    let origin = Origin {
      vars: vars.to_vec(),
      positive,
      known: RefCell::new(HashMap::new()),
    };
    origin.limit(&ev("Plus", vec![shifted]), 0)
  })
}

fn indeterminate() -> Expr {
  id_expr("Indeterminate")
}

fn is_indeterminate(e: &Expr) -> bool {
  matches!(e, Expr::Identifier(s) | Expr::Constant(s) if s == "Indeterminate")
}

fn is_infinite(e: &Expr) -> bool {
  is_infinity(e) || is_negative_infinity(e)
}

fn is_finite(e: &Expr) -> bool {
  !is_nonfinite_result(e) && !is_infinite(e) && !is_indeterminate(e)
}

/// `(base, exponent)` of a factor.
fn power_parts(e: &Expr) -> (Expr, Expr) {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => (left.as_ref().clone(), right.as_ref().clone()),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      (args[0].clone(), args[1].clone())
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      (args[0].clone(), make_rational(1, 2))
    }
    _ => (e.clone(), Expr::Integer(1)),
  }
}

fn rational_value(e: &Expr) -> Option<f64> {
  let (n, d) = expr_to_rational(e)?;
  Some(n as f64 / d as f64)
}

/// The factors `(base, exponent)` of `Together[e]`, a denominator's with
/// negative exponents.
fn quotient_factors(e: &Expr) -> Vec<(Expr, Expr)> {
  let (num, den) = extract_num_den(e);
  let mut out: Vec<(Expr, Expr)> = collect_multiplicative_factors(&num)
    .iter()
    .map(power_parts)
    .collect();
  for factor in collect_multiplicative_factors(&den) {
    let (base, exponent) = power_parts(&factor);
    out.push((base, ev("Times", vec![Expr::Integer(-1), exponent])));
  }
  out.retain(|(base, _)| !matches!(base, Expr::Integer(1)));
  out
}

impl Origin {
  fn free(&self, e: &Expr) -> bool {
    !self.vars.iter().any(|v| contains_var(e, v))
  }

  fn at_origin(&self, e: &Expr) -> Expr {
    let mut value = e.clone();
    for v in &self.vars {
      value = substitute_variable(&value, v, &Expr::Integer(0));
    }
    ev("Plus", vec![value])
  }

  /// `e` as a polynomial in the variables and their absolute values.
  fn monomials(&self, e: &Expr) -> Option<Vec<Monomial>> {
    let expanded = ev("Expand", vec![e.clone()]);
    collect_additive_terms(&expanded)
      .iter()
      .map(|t| self.monomial(t))
      .collect()
  }

  fn monomial(&self, term: &Expr) -> Option<Monomial> {
    if let Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } = term
    {
      let mut m = self.monomial(operand)?;
      m.coefficient = ev("Times", vec![Expr::Integer(-1), m.coefficient]);
      return Some(m);
    }
    let mut out = Monomial {
      coefficient: Expr::Integer(1),
      exponents: vec![0.0; self.vars.len()],
      even: true,
    };
    for factor in collect_multiplicative_factors(term) {
      if self.free(&factor) {
        out.coefficient = ev("Times", vec![out.coefficient, factor]);
        continue;
      }
      let (base, exponent) = power_parts(&factor);
      let k = rational_value(&exponent).filter(|k| *k > 0.0)?;
      let (inner, absolute) = match &base {
        Expr::FunctionCall { name, args }
          if name == "Abs" && args.len() == 1 =>
        {
          (args[0].clone(), true)
        }
        _ => (base.clone(), false),
      };
      for part in collect_multiplicative_factors(&inner) {
        if self.free(&part) {
          let part = if absolute {
            ev("Abs", vec![part])
          } else {
            part
          };
          out.coefficient =
            ev("Times", vec![out.coefficient, pow(part, exponent.clone())]);
          continue;
        }
        let (variable, inner_exponent) = power_parts(&part);
        let i = self
          .vars
          .iter()
          .position(|v| matches!(&variable, Expr::Identifier(s) if s == v))?;
        let j = rational_value(&inner_exponent).filter(|j| *j > 0.0)?;
        out.exponents[i] += j * k;
        if !(absolute || self.positive[i] || (j * k) % 2.0 == 0.0) {
          out.even = false;
        }
      }
    }
    Some(out)
  }

  /// 1 (-1) for a polynomial without negative (positive) values next to the
  /// origin, as its monomials show.
  fn definite_sign(&self, e: &Expr) -> Option<i8> {
    if matches!(e, Expr::FunctionCall { name, .. } if name == "Abs") {
      return Some(1);
    }
    let monomials = self.monomials(e)?;
    let sign = |m: &Monomial| {
      let c = try_eval_to_f64(&m.coefficient)?;
      (m.even && c != 0.0).then_some(if c > 0.0 { 1 } else { -1 })
    };
    let first = sign(monomials.first()?)?;
    if monomials.iter().all(|m| sign(m) == Some(first)) {
      return Some(first);
    }
    if self.definite_quadratic(&monomials, 1.0) {
      return Some(1);
    }
    self.definite_quadratic(&monomials, -1.0).then_some(-1)
  }

  /// Whether `sign` times a quadratic form in all variables is positive
  /// definite.
  fn definite_quadratic(&self, monomials: &[Monomial], sign: f64) -> bool {
    let n = self.vars.len();
    let mut form = vec![vec![Expr::Integer(0); n]; n];
    for m in monomials {
      if m.exponents.iter().sum::<f64>() != 2.0 {
        return false;
      }
      let Some(c) = try_eval_to_f64(&m.coefficient) else {
        return false;
      };
      let at: Vec<usize> = (0..n).filter(|i| m.exponents[*i] > 0.0).collect();
      match at[..] {
        [i] if m.exponents[i] == 2.0 => form[i][i] = Expr::Real(sign * c),
        [i, j] if m.exponents[i] == 1.0 => {
          form[i][j] = Expr::Real(sign * c / 2.0);
          form[j][i] = Expr::Real(sign * c / 2.0);
        }
        _ => return false,
      }
    }
    let matrix = Expr::List(
      form
        .into_iter()
        .map(|row| Expr::List(row.into()))
        .collect::<Vec<_>>()
        .into(),
    );
    matches!(
      ev("PositiveDefiniteMatrixQ", vec![matrix]),
      Expr::Identifier(ref s) if s == "True"
    )
  }

  /// Exponents `d_i` with `|e| >= c Sum[|x_i|^d_i]` for some positive `c`;
  /// infinite for a variable without such a bound.
  fn lower_bound(&self, e: &Expr) -> Option<Vec<f64>> {
    let sign = self.definite_sign(e)?;
    let monomials = self.monomials(e)?;
    if self.definite_quadratic(&monomials, f64::from(sign)) {
      return Some(vec![2.0; self.vars.len()]);
    }
    let mut bound = vec![f64::INFINITY; self.vars.len()];
    for m in &monomials {
      let at: Vec<usize> = (0..self.vars.len())
        .filter(|i| m.exponents[*i] > 0.0)
        .collect();
      match at[..] {
        [] => return Some(vec![f64::INFINITY; self.vars.len()]),
        [i] => bound[i] = bound[i].min(m.exponents[i]),
        _ => {}
      }
    }
    Some(bound)
  }

  /// Whether `e` takes both signs next to the origin: a sum with a linear
  /// term in a two-sided variable.
  fn changes_sign(&self, e: &Expr) -> bool {
    self.monomials(e).is_some_and(|monomials| {
      monomials
        .iter()
        .all(|m| m.exponents.iter().any(|k| *k > 0.0))
        && monomials.iter().any(|m| {
          m.exponents.iter().sum::<f64>() == 1.0
            && (0..self.vars.len())
              .any(|i| m.exponents[i] == 1.0 && !self.positive[i])
            && !m.even
        })
    })
  }

  fn limit(&self, e: &Expr, depth: usize) -> Option<Expr> {
    if depth > MAX_DEPTH {
      return None;
    }
    let key = expr_to_string(e);
    if let Some(known) = self.known.borrow().get(&key) {
      return known.clone();
    }
    // An expression met again while it is being looked at stays open.
    self.known.borrow_mut().insert(key.clone(), None);
    let found = self
      .limit_by_structure(e, depth)
      .or_else(|| self.limit_in_one_variable(e))
      .or_else(|| self.limit_through_kernel(e))
      .or_else(|| self.limit_of_quotient(e, depth))
      .or_else(|| self.limit_of_expanded_numerator(e, depth));
    self.known.borrow_mut().insert(key, found.clone());
    found
  }

  /// `e` in only one of the variables.
  fn limit_in_one_variable(&self, e: &Expr) -> Option<Expr> {
    let mut present =
      (0..self.vars.len()).filter(|i| contains_var(e, &self.vars[*i]));
    let i = present.next()?;
    if present.next().is_some() {
      return None;
    }
    let sides: &[&str] = if self.positive[i] {
      &["FromAbove"]
    } else {
      &["FromAbove", "FromBelow"]
    };
    self.one_sided_limits(e, &self.vars[i], &Expr::Integer(0), sides, true)
  }

  /// The common value of the limits of `e` as `var` tends to `at` from
  /// `sides`. Two that differ, or an oscillation, are `Indeterminate` when
  /// `both_met` says that every side is really approached.
  fn one_sided_limits(
    &self,
    e: &Expr,
    var: &str,
    at: &Expr,
    sides: &[&str],
    both_met: bool,
  ) -> Option<Expr> {
    let mut found: Vec<Expr> = Vec::new();
    for side in sides {
      let mut args = vec![e.clone(), rule_expr(id_expr(var), at.clone())];
      if !side.is_empty() {
        args.push(rule_expr(
          id_expr("Direction"),
          Expr::String((*side).to_string()),
        ));
      }
      let value = limit_ast(&args).ok()?;
      let oscillates = is_indeterminate(&value)
        || matches!(&value, Expr::FunctionCall { name, .. } if name == "Interval");
      if oscillates && (both_met || sides.len() == 1) {
        return Some(indeterminate());
      }
      if !self.is_value(&value) || contains_var(&value, var) {
        return None;
      }
      found.push(value);
    }
    if let [a, b] = &found[..]
      && !same_value(a, b)
    {
      return both_met.then(indeterminate);
    }
    found.pop()
  }

  /// `e` as a function of one polynomial `g` in the variables, such as
  /// `E^(-1/g)/g` with `g = x^2 + y^2`: the limit of that function.
  fn limit_through_kernel(&self, e: &Expr) -> Option<Expr> {
    let u = "System`Private`u";
    let mut kernels: Vec<Expr> = Vec::new();
    self.collect_kernels(e, &mut kernels);
    kernels.iter().find_map(|g| {
      let in_u = self.with_kernel(e, g, u)?;
      let sides: &[&str] = match self.definite_sign(g) {
        Some(1) => &["FromAbove"],
        Some(_) => &["FromBelow"],
        None => &["FromAbove", "FromBelow"],
      };
      self.one_sided_limits(
        &in_u,
        u,
        &Expr::Integer(0),
        sides,
        sides.len() == 1 || self.changes_sign(g),
      )
    })
  }

  /// The polynomials in `e`, less their values at the origin.
  fn collect_kernels(&self, e: &Expr, out: &mut Vec<Expr>) {
    if self.free(e) {
      return;
    }
    if self.monomials(e).is_some() {
      let g = ev("Expand", vec![minus2(e.clone(), self.at_origin(e))]);
      if !out.iter().any(|k| crate::evaluator::expr_equal(k, &g)) {
        out.push(g);
      }
      return;
    }
    for child in crate::syntax::expr_children(e) {
      self.collect_kernels(child, out);
    }
  }

  /// `e` with every polynomial in it written as `c + k*u^m`, where `u`
  /// stands for `g`.
  fn with_kernel(&self, e: &Expr, g: &Expr, u: &str) -> Option<Expr> {
    if self.free(e) {
      return Some(e.clone());
    }
    if self.monomials(e).is_some() {
      let start = self.at_origin(e);
      let offset = ev("Expand", vec![minus2(e.clone(), start.clone())]);
      return (1..=4_i128).find_map(|m| {
        let factor = ev(
          "Cancel",
          vec![div2(offset.clone(), pow(g.clone(), Expr::Integer(m)))],
        );
        self.free(&factor).then(|| {
          plus2(
            start.clone(),
            times2(factor, pow(id_expr(u), Expr::Integer(m))),
          )
        })
      });
    }
    // `1/(x*y)`, a product of reciprocals.
    let inverse = ev("Power", vec![e.clone(), Expr::Integer(-1)]);
    if self.monomials(&inverse).is_some() {
      let inverse = self.with_kernel(&inverse, g, u)?;
      return Some(pow(inverse, Expr::Integer(-1)));
    }
    let failed = std::cell::Cell::new(false);
    let replaced = crate::syntax::map_children(e, &|child: &Expr| {
      self.with_kernel(child, g, u).unwrap_or_else(|| {
        failed.set(true);
        child.clone()
      })
    });
    (!failed.get()
      && self.free(&replaced)
      && !crate::evaluator::expr_equal(&replaced, e))
    .then_some(replaced)
  }

  /// `N/D` for an analytic `N` and a polynomial `D` of definite sign: `N`
  /// may be cut off after the degree of `D`.
  fn limit_of_expanded_numerator(
    &self,
    e: &Expr,
    depth: usize,
  ) -> Option<Expr> {
    let together = ev("Together", vec![e.clone()]);
    let (num, den) = extract_num_den(&together);
    if self.monomials(&num).is_some() || !analytic(&num) {
      return None;
    }
    let degree = self
      .lower_bound(&den)?
      .iter()
      .fold(0.0_f64, |most, d| most.max(*d));
    if !(0.0..=8.0).contains(&degree) {
      return None;
    }
    let t = "System`Private`t";
    let mut scaled = num;
    for v in &self.vars {
      scaled = substitute_variable(&scaled, v, &times2(id_expr(t), id_expr(v)));
    }
    let mut polynomial: Vec<Expr> = Vec::new();
    let mut derivative = scaled;
    let mut factorial: i128 = 1;
    for k in 0..=(degree.ceil() as i128) {
      if k > 0 {
        factorial *= k;
        derivative = ev("D", vec![derivative, id_expr(t)]);
      }
      let value = ev(
        "Plus",
        vec![substitute_variable(&derivative, t, &Expr::Integer(0))],
      );
      if !is_finite(&value) {
        return None;
      }
      polynomial.push(times2(make_rational(1, factorial), value));
    }
    let cut = ev("Expand", vec![plus(polynomial)]);
    self.monomials(&cut)?;
    self.limit(&ev("Cancel", vec![div2(cut, den)]), depth + 1)
  }

  fn limit_by_structure(&self, e: &Expr, depth: usize) -> Option<Expr> {
    if self.free(e) {
      return Some(e.clone());
    }
    if matches!(e, Expr::Identifier(_)) {
      return Some(Expr::Integer(0));
    }
    if let Expr::List(items) = e {
      let limits: Option<Vec<Expr>> =
        items.iter().map(|i| self.limit(i, depth + 1)).collect();
      return Some(Expr::List(limits?.into()));
    }
    let terms = collect_additive_terms(e);
    if terms.len() > 1 {
      return self.limit_of_sum(&terms, depth);
    }
    if let Expr::UnaryOp {
      op: UnaryOperator::Minus,
      operand,
    } = e
    {
      return self
        .limit_by_structure(operand, depth)
        .map(|v| ev("Times", vec![Expr::Integer(-1), v]));
    }
    let factors = quotient_factors(e);
    if factors.len() > 1 {
      return self.limit_of_product(&factors, depth);
    }
    if let Some((base, exponent)) = factors.first()
      && !matches!(exponent, Expr::Integer(1))
    {
      return self.limit_of_power(base, exponent, depth);
    }
    let Expr::FunctionCall { name, args } = e else {
      return None;
    };
    if !crate::functions::predicate_ast::is_numeric_function(name) {
      return None;
    }
    let [argument] = args.as_ref() else {
      if !matches!(name.as_str(), "Max" | "Min") {
        return None;
      }
      let limits: Option<Vec<Expr>> = args
        .iter()
        .map(|a| self.limit(a, depth + 1).filter(is_finite))
        .collect();
      return Some(ev(name, limits?));
    };
    self.limit_through(argument, depth, |u| call1(name, u))
  }

  fn limit_of_sum(&self, terms: &[Expr], depth: usize) -> Option<Expr> {
    let limits: Option<Vec<Expr>> =
      terms.iter().map(|t| self.limit(t, depth + 1)).collect();
    let limits = limits?;
    let undefined = limits.iter().filter(|l| is_indeterminate(l)).count();
    let up = limits.iter().any(is_infinity);
    let down = limits.iter().any(is_negative_infinity);
    match undefined {
      0 if up && down => None,
      0 if up => Some(id_expr("Infinity")),
      0 if down => Some(neg_infinity()),
      0 => Some(ev("Plus", limits)).filter(is_finite),
      // One oscillating term next to convergent ones.
      1 if !up && !down => Some(indeterminate()),
      _ => None,
    }
  }

  fn limit_of_product(
    &self,
    factors: &[(Expr, Expr)],
    depth: usize,
  ) -> Option<Expr> {
    let mut limits = Vec::with_capacity(factors.len());
    let mut unbounded = false;
    let mut unknown = false;
    for (base, exponent) in factors {
      let factor = ev("Power", vec![base.clone(), exponent.clone()]);
      match self.limit_by_structure(&factor, depth + 1) {
        Some(l) if !is_indeterminate(&l) => {
          unbounded |= is_infinite(&l);
          limits.push(l);
        }
        _ if self.is_bounded(&factor) => unknown = true,
        _ => return None,
      }
    }
    let product = ev("Times", limits);
    if unknown {
      return (!unbounded && is_zero(&product)).then_some(product);
    }
    (is_finite(&product) || is_infinite(&product)).then_some(product)
  }

  /// `Sin[…]`, `ArcTan[…]` and the like of real arguments.
  fn is_bounded(&self, e: &Expr) -> bool {
    let (base, exponent) = power_parts(e);
    let real = !crate::functions::polynomial_ast::contains_var(e, "I")
      && !crate::functions::math_ast::expr_contains_head(e, "Complex");
    real
      && rational_value(&exponent).is_some_and(|k| k > 0.0)
      && matches!(&base, Expr::FunctionCall { name, args } if args.len() == 1
      && matches!(
        name.as_str(),
        "Sin" | "Cos" | "ArcTan" | "ArcCot" | "Tanh" | "Sech" | "Sign"
          | "UnitStep" | "Erf" | "FractionalPart"
      ))
  }

  fn limit_of_power(
    &self,
    base: &Expr,
    exponent: &Expr,
    depth: usize,
  ) -> Option<Expr> {
    if self.free(exponent) {
      return self.limit_through(base, depth, |u| pow(u, exponent.clone()));
    }
    if self.free(base) {
      return self.limit_through(exponent, depth, |u| pow(base.clone(), u));
    }
    let b = self.limit(base, depth + 1)?;
    let c = self.limit(exponent, depth + 1)?;
    if is_zero(&b) && is_zero(&c) {
      let logarithm = times2(exponent.clone(), call1("Log", base.clone()));
      if self.vanishes(&logarithm) {
        return Some(Expr::Integer(1));
      }
      // `0^0`: independent base and exponent reach every value.
      let shared = self
        .vars
        .iter()
        .any(|v| contains_var(base, v) && contains_var(exponent, v));
      return (!shared).then(indeterminate);
    }
    let positive = try_eval_to_f64(&b).is_some_and(|b| b > 0.0)
      || (is_finite(&b) && !is_zero(&b));
    (positive && is_finite(&c)).then(|| ev("Power", vec![b, c]))
  }

  /// The limit of `outer[inner]`: that of `outer` at the limit of `inner`,
  /// from the side it is approached from.
  fn limit_through(
    &self,
    inner: &Expr,
    depth: usize,
    outer: impl Fn(Expr) -> Expr,
  ) -> Option<Expr> {
    let at = self.limit(inner, depth + 1)?;
    if is_indeterminate(&at) {
      return None;
    }
    let u = "System`Private`u";
    let sides: &[&str] = if is_infinite(&at) {
      &[""]
    } else {
      let offset = ev("Plus", vec![inner.clone(), neg(at.clone())]);
      match self.definite_sign(&offset) {
        Some(1) => &["FromAbove"],
        Some(_) => &["FromBelow"],
        None => &["FromAbove", "FromBelow"],
      }
    };
    let both_met = sides.len() == 1 || {
      let offset = ev("Plus", vec![inner.clone(), neg(at.clone())]);
      self.changes_sign(&offset)
    };
    self.one_sided_limits(&outer(id_expr(u)), u, &at, sides, both_met)
  }

  /// A finite or infinite value without the variables.
  fn is_value(&self, e: &Expr) -> bool {
    self.free(e)
      && (is_finite(e) || is_infinite(e))
      && !["Limit", "ConditionalExpression", "Interval"]
        .iter()
        .any(|h| crate::functions::math_ast::expr_contains_head(e, h))
  }

  fn limit_of_quotient(&self, e: &Expr, depth: usize) -> Option<Expr> {
    let together = ev("Together", vec![e.clone()]);
    let mut constant = Expr::Integer(1);
    let mut rest: Vec<Expr> = Vec::new();
    let mut rewritten = false;
    for (base, exponent) in quotient_factors(&together) {
      let factor = ev("Power", vec![base.clone(), exponent.clone()]);
      if self.monomials(&base).is_some() && !self.free(&base) {
        rest.push(factor);
        continue;
      }
      if let Some(l) = self.limit_by_structure(&factor, depth + 1)
        && is_finite(&l)
        && !is_zero(&l)
      {
        constant = ev("Times", vec![constant, l]);
        rewritten |= !self.free(&factor);
        continue;
      }
      if let Some(leading) = self.leading_term(&base) {
        rest.push(ev("Power", vec![leading, exponent]));
        rewritten = true;
        continue;
      }
      rest.push(factor);
    }
    let product = ev("Cancel", vec![ev("Times", rest)]);
    if rewritten || !crate::evaluator::expr_equal(&product, e) {
      let limit = if rewritten {
        self.limit(&product, depth + 1)
      } else {
        self.limit_by_structure(&product, depth + 1)
      };
      if let Some(limit) = limit {
        let value = ev("Times", vec![constant.clone(), limit]);
        return (is_finite(&value)
          || is_infinite(&value)
          || is_indeterminate(&value))
        .then_some(value);
      }
      if rewritten {
        return None;
      }
    }
    if self.vanishes(&product) {
      return Some(Expr::Integer(0));
    }
    if self.unbounded_with_both_signs(&product) {
      return Some(indeterminate());
    }
    let candidate = self.limit_along_paths(&product)?;
    if is_indeterminate(&candidate) {
      return Some(candidate);
    }
    let value = ev("Times", vec![constant, candidate.clone()]);
    if is_infinite(&candidate) {
      let inverse = ev("Power", vec![product.clone(), Expr::Integer(-1)]);
      let (num, den) = extract_num_den(&product);
      let definite = self.definite_sign(&num).is_some()
        && self.definite_sign(&den).is_some();
      return (definite && self.vanishes(&inverse)).then_some(value);
    }
    self
      .vanishes(&ev("Plus", vec![product, neg(candidate)]))
      .then_some(value)
  }

  /// A reduced quotient of polynomials whose denominator has a factor that
  /// changes sign next to the origin, `x^2/(x + y)`.
  fn unbounded_with_both_signs(&self, e: &Expr) -> bool {
    let factors = quotient_factors(e);
    factors.iter().all(|(base, exponent)| {
      self.monomials(base).is_some() && matches!(exponent, Expr::Integer(_))
    }) && factors.iter().any(|(base, exponent)| {
      matches!(exponent, Expr::Integer(k) if *k < 0 && k % 2 != 0)
        && self.changes_sign(base)
    })
  }

  /// The leading Taylor term `c*g^k` of an analytic function of one
  /// polynomial `g` that vanishes at the origin: `Sin[x*y]` gives `x*y`,
  /// `1 - Cos[g]` gives `g^2/2`, `-1 + Sqrt[1 + g]` gives `g/2`.
  fn leading_term(&self, e: &Expr) -> Option<Expr> {
    let u = "System`Private`u";
    let mut offset: Option<Expr> = None;
    let in_u = self.in_terms_of(e, u, &mut offset)?;
    let offset = offset?;
    if !self.free(&in_u) {
      return None;
    }
    let mut derivative = in_u;
    let mut factorial: i128 = 1;
    for k in 0..=6_i128 {
      if k > 0 {
        factorial *= k;
        derivative = ev("D", vec![derivative, id_expr(u)]);
      }
      let value = ev(
        "Simplify",
        vec![substitute_variable(&derivative, u, &Expr::Integer(0))],
      );
      if !is_finite(&value)
        || crate::functions::math_ast::expr_contains_head(&value, "Derivative")
      {
        return None;
      }
      if !is_zero(&value) {
        return Some(ev(
          "Times",
          vec![
            value,
            make_rational(1, factorial),
            pow(offset, Expr::Integer(k)),
          ],
        ));
      }
    }
    None
  }

  /// `e` with the arguments of its transcendental parts written with `u`,
  /// the one offset from their value at the origin.
  fn in_terms_of(
    &self,
    e: &Expr,
    u: &str,
    offset: &mut Option<Expr>,
  ) -> Option<Expr> {
    if self.free(e) {
      return Some(e.clone());
    }
    let mut argument = |g: &Expr| -> Option<Expr> {
      self.monomials(g)?;
      let start = self.at_origin(g);
      let own = ev("Expand", vec![minus2(g.clone(), start.clone())]);
      match offset {
        Some(known) if !crate::evaluator::expr_equal(known, &own) => None,
        _ => {
          *offset = Some(own);
          Some(plus2(start, id_expr(u)))
        }
      }
    };
    let (base, exponent) = power_parts(e);
    if !matches!(&exponent, Expr::Integer(1)) {
      if self.free(&base) {
        return Some(pow(base, argument(&exponent)?));
      }
      if !self.free(&exponent) {
        return None;
      }
      if self.monomials(&base).is_some() {
        return Some(pow(argument(&base)?, exponent));
      }
      return Some(pow(self.in_terms_of(&base, u, offset)?, exponent));
    }
    if let Expr::FunctionCall { name, args } = e
      && args.len() == 1
      && crate::functions::predicate_ast::is_numeric_function(name)
    {
      return Some(call1(name, argument(&args[0])?));
    }
    let terms = collect_additive_terms(e);
    if terms.len() > 1 {
      let parts: Option<Vec<Expr>> = terms
        .iter()
        .map(|t| self.in_terms_of(t, u, offset))
        .collect();
      return Some(plus(parts?));
    }
    let factors = collect_multiplicative_factors(e);
    if factors.len() > 1 {
      let parts: Option<Vec<Expr>> = factors
        .iter()
        .map(|t| self.in_terms_of(t, u, offset))
        .collect();
      return Some(times(parts?));
    }
    None
  }

  /// Whether `e` tends to 0 because every term of its numerator is small
  /// against the powers its denominator is bounded by.
  fn vanishes(&self, e: &Expr) -> bool {
    let together = ev("Together", vec![e.clone()]);
    if is_zero(&together) {
      return true;
    }
    let mut numerator: Vec<Expr> = Vec::new();
    // Lower bounds of what is divided by, with their exponents.
    let mut divisors: Vec<(Vec<f64>, f64)> = Vec::new();
    for (base, exponent) in quotient_factors(&together) {
      if self.free(&base) && self.free(&exponent) {
        continue;
      }
      let factor = ev("Power", vec![base.clone(), exponent.clone()]);
      let Some(k) = rational_value(&exponent) else {
        return false;
      };
      if k > 0.0 && self.is_bounded(&factor) {
        continue;
      }
      if self.monomials(&base).is_some() {
        if k < 0.0 {
          let Some(bound) = self.lower_bound(&base) else {
            return false;
          };
          divisors.push((bound, -k));
        } else if k.fract() == 0.0 {
          numerator.push(factor);
        }
        continue;
      }
      if let Expr::FunctionCall { name, args } = &base
        && name == "Log"
        && args.len() == 1
        && k > 0.0
        && let Some(bound) = self.lower_bound(&args[0])
      {
        divisors.push((bound, LOGARITHM_WEIGHT * k));
        continue;
      }
      match self.limit_by_structure(&factor, MAX_DEPTH - 1) {
        Some(l) if is_finite(&l) => {}
        _ => return false,
      }
    }
    let Some(monomials) = self.monomials(&ev("Times", numerator)) else {
      return false;
    };
    monomials.iter().all(|m| {
      let mut left = m.exponents.clone();
      for (bound, exponent) in &divisors {
        let mut needed = *exponent;
        for (k, d) in left.iter_mut().zip(bound) {
          if d.is_finite() {
            let used = (needed * d).min(*k);
            *k -= used;
            needed -= used / d;
          }
        }
        if needed > 1e-12 {
          return false;
        }
      }
      left.iter().sum::<f64>() > 1e-9
    })
  }

  /// The common limit of `e` along several curves into the origin,
  /// `Indeterminate` when two of them disagree.
  fn limit_along_paths(&self, e: &Expr) -> Option<Expr> {
    let t = "System`Private`t";
    let mut ratios: Vec<(i128, i128)> = vec![(1, 1), (1, 2), (2, 1)];
    for (base, _) in quotient_factors(&ev("Together", vec![e.clone()])) {
      if let Some(bound) = self.lower_bound(&base) {
        for (i, a) in bound.iter().enumerate() {
          for b in &bound[i + 1..] {
            if a.is_finite() && b.is_finite() && a.fract() == 0.0 {
              let g = crate::functions::math_ast::numeric_utils::gcd_i128(
                *a as i128, *b as i128,
              )
              .max(1);
              let ratio = (*b as i128 / g, *a as i128 / g);
              if !ratios.contains(&ratio) {
                ratios.push(ratio);
              }
            }
          }
        }
      }
    }
    let mut found: Option<Expr> = None;
    for curve in self.curves(&ratios, t, self.has_exponential(e)) {
      let mut on_curve = e.clone();
      for (v, x) in self.vars.iter().zip(&curve) {
        on_curve = substitute_variable(&on_curve, v, x);
      }
      let on_curve = ev("Plus", vec![on_curve]);
      if !is_finite(&on_curve) {
        continue;
      }
      let Ok(value) = limit_ast(&[
        on_curve,
        rule_expr(id_expr(t), Expr::Integer(0)),
        rule_expr(id_expr("Direction"), Expr::String("FromAbove".to_string())),
      ]) else {
        continue;
      };
      if !self.is_value(&value) || contains_var(&value, t) {
        continue;
      }
      match &found {
        Some(first) if !same_value(first, &value) => {
          return Some(indeterminate());
        }
        Some(_) => {}
        None => found = Some(value),
      }
    }
    found
  }

  fn has_exponential(&self, e: &Expr) -> bool {
    let (base, exponent) = power_parts(e);
    (self.free(&base) && !self.free(&exponent))
      || crate::syntax::expr_children(e)
        .into_iter()
        .any(|c| self.has_exponential(c))
  }

  /// Points `(c_1 t^p_1, …)` of curves into the origin.
  fn curves(
    &self,
    ratios: &[(i128, i128)],
    t: &str,
    exponential: bool,
  ) -> Vec<Vec<Expr>> {
    let n = self.vars.len();
    let mut out = Vec::new();
    let coordinate = |c: i128, p: i128| {
      if c == 0 {
        Expr::Integer(0)
      } else {
        times2(Expr::Integer(c), pow(id_expr(t), Expr::Integer(p)))
      }
    };
    // Next to an exponential one variable may be exponentially small.
    let small = pow(id_expr("E"), neg(pow(id_expr(t), Expr::Integer(-1))));
    if exponential {
      for i in 0..n {
        let mut curve = vec![id_expr(t); n];
        curve[i] = small.clone();
        out.push(curve);
      }
    }
    let mut push = |coefficients: Vec<i128>, powers: Vec<i128>| {
      let allowed = coefficients
        .iter()
        .zip(&self.positive)
        .all(|(c, positive)| !positive || *c > 0);
      if allowed {
        out.push(
          coefficients
            .iter()
            .zip(&powers)
            .map(|(c, p)| coordinate(*c, *p))
            .collect(),
        );
      }
    };
    for i in 0..n {
      for c in [1, -1] {
        let mut axis = vec![0; n];
        axis[i] = c;
        push(axis, vec![1; n]);
      }
    }
    for i in 0..n {
      for j in i + 1..n {
        for (p, q) in ratios {
          for (c, d) in [(1, 1), (1, -1), (-1, 1), (1, 2), (3, 1)] {
            for others in if n > 2 { &[0, 1][..] } else { &[0][..] } {
              let mut coefficients = vec![*others; n];
              let mut powers = vec![1; n];
              coefficients[i] = c;
              coefficients[j] = d;
              powers[i] = *p;
              powers[j] = *q;
              push(coefficients, powers);
            }
          }
        }
      }
    }
    out
  }
}

/// Built from sums, products, whole powers, exponentials and the entire
/// circular and hyperbolic functions.
fn analytic(e: &Expr) -> bool {
  let (base, exponent) = power_parts(e);
  let own = match &exponent {
    Expr::Integer(k) if *k > 0 => true,
    _ => matches!(&base, Expr::Identifier(s) | Expr::Constant(s) if s == "E"),
  };
  let head = match e {
    Expr::FunctionCall { name, .. } => matches!(
      name.as_str(),
      "Plus"
        | "Times"
        | "Power"
        | "Sin"
        | "Cos"
        | "Sinh"
        | "Cosh"
        | "Rational"
        | "Exp"
    ),
    _ => true,
  };
  let numeric = crate::functions::predicate_ast::is_numeric_q(e);
  numeric
    || (own
      && head
      && crate::syntax::expr_children(e).into_iter().all(analytic))
}

fn neg_infinity() -> Expr {
  ev("Times", vec![Expr::Integer(-1), id_expr("Infinity")])
}

fn same_value(a: &Expr, b: &Expr) -> bool {
  if is_infinite(a) || is_infinite(b) {
    return crate::evaluator::expr_equal(a, b);
  }
  is_zero(&ev("Simplify", vec![minus2(a.clone(), b.clone())]))
}
