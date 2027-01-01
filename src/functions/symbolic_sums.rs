//! Closed forms of sums and products with a symbolic upper limit.
//!
//! A summand is taken apart into polynomials times exponentials, sines and
//! cosines of linear arguments, partial fractions, differences `f[k+1] - f[k]`
//! and factorials; each class has its own antidifference, and its own shape
//! in which wolframscript prints the result.

use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::math_ast::{
  contains_inexact_real, expr_to_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::{BinaryOperator, Expr, substitute_index_variable};

const MAX_POLES: usize = 24;
const MAX_SPACING: i128 = 64;

/// Summation of `var` from `min` to `max`.
struct Range<'a> {
  var: &'a str,
  min: &'a Expr,
  max: &'a Expr,
}

pub(super) fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

pub(super) fn ratio(p: i128, q: i128) -> Expr {
  crate::functions::math_ast::make_rational(p, q)
}

pub(super) fn eval(e: &Expr) -> Option<Expr> {
  crate::evaluator::evaluate_expr_to_expr(e).ok()
}

pub(super) fn by(head: &str, e: Expr) -> Option<Expr> {
  if head == "Factor" {
    return crate::functions::polynomial_ast::factored(&e).ok();
  }
  eval(&call1(head, e))
}

pub(super) fn is_int(e: &Expr, n: i128) -> bool {
  matches!(e, Expr::Integer(m) if *m == n)
}

pub(super) fn as_int(e: &Expr) -> Option<i128> {
  match e {
    Expr::Integer(n) => Some(*n),
    _ => None,
  }
}

fn same(a: &Expr, b: &Expr) -> bool {
  crate::evaluator::expr_equal(a, b)
}

fn is_infinite(e: &Expr) -> bool {
  crate::functions::calculus_ast::is_infinity(e)
    || crate::functions::calculus_ast::is_negative_infinity(e)
}

/// The base and exponent of a power, a quotient `1/b` included.
pub(crate) fn as_power(e: &Expr) -> Option<(Expr, Expr)> {
  match e {
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => Some(((**left).clone(), (**right).clone())),
    Expr::FunctionCall { name, args } if name == "Power" && args.len() == 2 => {
      Some((args[0].clone(), args[1].clone()))
    }
    Expr::FunctionCall { name, args } if name == "Sqrt" && args.len() == 1 => {
      Some((args[0].clone(), ratio(1, 2)))
    }
    _ => None,
  }
}

/// `(a, b)` for `e == a var + b`.
pub(crate) fn linear(e: &Expr, var: &str) -> Option<(Expr, Expr)> {
  let coefficients = polynomial(e, var)?;
  match coefficients.as_slice() {
    [b, a] => Some((a.clone(), b.clone())),
    _ => None,
  }
}

/// The coefficients of a polynomial in `var`, the constant one first.
pub(super) fn polynomial(e: &Expr, var: &str) -> Option<Vec<Expr>> {
  if !crate::functions::polynomial_ast::is_polynomial(e, var) {
    return None;
  }
  match crate::functions::polynomial_ast::coefficient_list_quiet(&[
    e.clone(),
    id_expr(var),
  ]) {
    Ok(Expr::List(ref items)) => Some(items.to_vec()),
    _ => None,
  }
}

fn gcd(a: i128, b: i128) -> i128 {
  if b == 0 { a.abs() } else { gcd(b, a % b) }
}

/// The positive greatest common divisor of two rational numbers.
fn rational_gcd(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
  let den = (a.1 / gcd(a.1, b.1)).checked_mul(b.1)?;
  let num = gcd(a.0.checked_mul(den / a.1)?, b.0.checked_mul(den / b.1)?);
  let shared = gcd(num, den);
  Some((num / shared, den / shared))
}

impl Range<'_> {
  fn min_int(&self) -> Option<i128> {
    as_int(self.min)
  }

  /// The upper limit is a bare symbol.
  fn plain(&self) -> bool {
    matches!(self.max, Expr::Identifier(_))
  }

  /// `max + 1`
  fn above(&self) -> Expr {
    plus2(int(1), self.max.clone())
  }

  /// `max - min + 1`
  fn count(&self) -> Option<Expr> {
    eval(&minus2(self.above(), self.min.clone()))
  }

  fn constant(&self, e: &Expr) -> bool {
    is_constant_wrt(e, self.var)
  }

  fn at(&self, f: &Expr, k: &Expr) -> Option<Expr> {
    eval(&substitute_index_variable(f, self.var, k))
  }

  /// `F(max + 1) - F(min)`
  fn between(&self, antidifference: &Expr) -> Option<Expr> {
    let above = eval(&self.above())?;
    eval(&minus2(
      self.at(antidifference, &above)?,
      self.at(antidifference, self.min)?,
    ))
  }

  fn factors(&self, f: &Expr) -> (Vec<Expr>, Vec<Expr>) {
    collect_multiplicative_factors(f)
      .into_iter()
      .partition(|e| self.constant(e))
  }

  fn whole(&self, f: &Expr) -> Option<Expr> {
    self
      .difference(f)
      .or_else(|| self.exponential(f))
      .or_else(|| self.sinusoidal(f))
      .or_else(|| self.power(f))
      .or_else(|| self.rational(f))
      .or_else(|| self.factorial(f))
      .or_else(|| self.named(f))
  }

  /// `Sum[f[k + 1] - f[k]]`
  fn difference(&self, f: &Expr) -> Option<Expr> {
    let [a, b] = &collect_additive_terms(f)[..] else {
      return None;
    };
    if crate::functions::polynomial_ast::is_polynomial(f, self.var) {
      return None;
    }
    let next = plus2(id_expr(self.var), int(1));
    for (upper, lower) in [(a, b), (b, a)] {
      let lower = eval(&neg(lower.clone()))?;
      if same(&self.at(&lower, &next)?, &eval(upper)?) {
        return self.between(&lower);
      }
    }
    None
  }

  /// A power `k^s` with a fractional exponent, or `(-1)^k k^s`.
  fn power(&self, f: &Expr) -> Option<Expr> {
    if self.min_int()? != 1 {
      return None;
    }
    let (constants, factors) = self.factors(f);
    let mut exponent = int(0);
    let mut alternating = false;
    for factor in &factors {
      if matches!(factor, Expr::Identifier(v) if v == self.var) {
        exponent = plus2(exponent, int(1));
        continue;
      }
      let (base, e) = as_power(factor)?;
      if matches!(&base, Expr::Identifier(v) if v == self.var)
        && self.constant(&e)
      {
        exponent = plus2(exponent, e);
      } else if is_int(&base, -1)
        && matches!(&e, Expr::Identifier(v) if v == self.var)
      {
        alternating = true;
      } else {
        return None;
      }
    }
    let order = eval(&neg(exponent))?;
    let (p, q) = expr_to_rational(&order)?;
    if !alternating && q == 1 {
      return None;
    }
    let mut args = vec![self.max.clone()];
    if (p, q) != (1, 1) {
      args.push(order);
    }
    let value = if alternating {
      neg(call("AlternatingHarmonicNumber", args))
    } else {
      call("HarmonicNumber", args)
    };
    eval(&times2(times(constants), value))
  }

  // ---- exponentials ------------------------------------------------------

  /// `C r^k` and `(a k + b) r^k`.
  fn exponential(&self, f: &Expr) -> Option<Expr> {
    // `x^(2 k)` from 0 is written in powers of x elsewhere.
    if self.min_int() == Some(0)
      && let Some((_, e)) = as_power(f)
      && let Some((slope, offset)) = linear(&e, self.var)
      && !is_int(&slope, 1)
      && !is_int(&slope, -1)
      && is_int(&offset, 0)
    {
      return None;
    }
    let Exponential {
      constant,
      ratio,
      slope,
      offset,
    } = self.exponential_parts(f)?;
    if is_int(&slope, 0) {
      let constant = eval(&times2(constant, offset))?;
      return self.geometric(&constant, &ratio);
    }
    let slope = eval(&times2(constant.clone(), slope))?;
    let offset = eval(&times2(constant, offset))?;
    self.arithmetic_geometric(&slope, &offset, &ratio)
  }

  fn exponential_parts(&self, f: &Expr) -> Option<Exponential> {
    let (mut constants, factors) = self.factors(f);
    let mut ratios = Vec::new();
    let mut rest = Vec::new();
    for factor in factors {
      match as_power(&factor) {
        Some((base, e)) if self.constant(&base) => {
          let (slope, offset) = linear(&e, self.var)?;
          ratios.push(pow(base.clone(), slope));
          constants.push(pow(base, offset));
        }
        _ => rest.push(factor),
      }
    }
    if ratios.is_empty() || contains_inexact_real(f) {
      return None;
    }
    let ratio = eval(&times(ratios))?;
    if is_int(&ratio, 1) {
      return None;
    }
    let (slope, offset) = if rest.is_empty() {
      (int(0), int(1))
    } else {
      linear(&times(rest), self.var)?
    };
    Some(Exponential {
      constant: eval(&times(constants))?,
      ratio,
      slope,
      offset,
    })
  }

  fn geometric(&self, c: &Expr, r: &Expr) -> Option<Expr> {
    let n = self.max;
    let m = self.min;
    let scaled = |e: Expr| eval(&times2(c.clone(), e));
    match expr_to_rational(r) {
      Some((-1, 1)) => {
        let start = match self.min_int() {
          Some(m) => int(if m % 2 == 0 { 1 } else { -1 }),
          None => pow(int(-1), m.clone()),
        };
        if is_int(c, -1) && self.min_int().is_some() {
          let start = eval(&neg(start))?;
          return eval(&div2(plus2(start, pow(int(-1), self.above())), int(2)));
        }
        return scaled(div2(plus2(start, pow(int(-1), n.clone())), int(2)));
      }
      Some((1, s)) if s > 1 => {
        let top = eval(&minus2(self.above(), m.clone()))?;
        // A constant that shares a factor with the base stands apart from
        // the powers: `4/2^k` from 1 on adds up to `4*(1 - 2^(-n))`.
        let factors =
          crate::functions::polynomial_ast::collect_multiplicative_factors(c);
        if let Some(start) = self.min_int().filter(|m| *m >= 0)
          && let Some(number) = factors.iter().find_map(|f| match f {
            Expr::Integer(k) if *k > 1 => Some(*k),
            _ => None,
          })
          && crate::functions::gcd_i128(number, s) > 1
          && !crate::functions::polynomial_ast::collect_additive_terms(n)
            .iter()
            .any(|t| matches!(t, Expr::Integer(_)))
        {
          if start < 2 {
            let first = if start == 0 { s } else { 1 };
            return scaled(times2(
              plus2(int(first), neg(pow(int(s), neg(n.clone())))),
              ratio(1, s - 1),
            ));
          }
          if let Some(shift) =
            u32::try_from(start - 1).ok().and_then(|k| s.checked_pow(k))
          {
            return eval(&times(vec![
              eval(&times2(c.clone(), ratio(1, shift)))?,
              ratio(1, s - 1),
              pow(int(s), neg(n.clone())),
              plus2(int(-shift), pow(int(s), n.clone())),
            ]));
          }
        }
        return scaled(times(vec![
          plus2(int(-1), pow(int(s), top)),
          ratio(1, s - 1),
          pow(int(s), neg(n.clone())),
        ]));
      }
      Some((-1, s)) if s > 1 && self.min_int() == Some(0) => {
        return scaled(times2(
          plus2(int(s), pow(r.clone(), n.clone())),
          ratio(1, s + 1),
        ));
      }
      Some((p, 1)) if p < -1 && self.min_int() == Some(0) => {
        return scaled(times2(
          plus2(
            int(1),
            times2(pow(int(-1), n.clone()), pow(int(-p), self.above())),
          ),
          ratio(1, 1 - p),
        ));
      }
      // Any other fraction keeps the form of `r^(n + 1)`.
      Some((_, q)) if q > 1 => return None,
      _ => {}
    }
    // `1/b^k`
    if let Some((base, e)) = as_power(r)
      && is_int(&e, -1)
    {
      let top = eval(&minus2(self.above(), m.clone()))?;
      return scaled(times(vec![
        plus2(int(-1), pow(base.clone(), top)),
        pow(plus2(int(-1), base.clone()), int(-1)),
        pow(base, neg(n.clone())),
      ]));
    }
    // `(x^a)^(n + 1)` is `x^(a + a n)`.
    let raise = |e: Expr| match as_power(r) {
      Some((base, a)) => {
        let e = times2(a, e);
        pow(base, by("Expand", e.clone()).unwrap_or(e))
      }
      None => pow(r.clone(), e),
    };
    let below = pow(plus2(int(-1), r.clone()), int(-1));
    let lead = eval(&times2(c.clone(), r.clone()))?;
    if self.min_int().is_some_and(|m| m >= 1)
      && self.plain()
      && !is_int(&lead, 1)
    {
      let before = eval(&minus2(m.clone(), int(1)))?;
      let bracket = eval(&plus2(neg(raise(before)), raise(n.clone())))?;
      return eval(&times(vec![lead, bracket, below]));
    }
    // From a negative start, the powers alone go over the lowest of them and
    // the others split off what comes before zero.
    if let Some(first) = self.min_int().filter(|m| (-8..0).contains(m)) {
      if is_int(c, 1) {
        let top = eval(&plus2(self.above(), int(-first)))?;
        return eval(&times(vec![
          plus2(int(-1), raise(top)),
          below,
          raise(int(first)),
        ]));
      }
      if expr_to_rational(c).is_none() {
        let before = (first..0)
          .map(|j| eval(&times2(c.clone(), raise(int(j)))))
          .collect::<Option<Vec<_>>>()?;
        let rest = eval(&times(vec![
          c.clone(),
          plus2(int(-1), raise(eval(&self.above())?)),
          below,
        ]))?;
        return eval(&plus2(plus(before), rest));
      }
    }
    let bracket =
      eval(&plus2(neg(raise(m.clone())), raise(eval(&self.above())?)))?;
    let whole = eval(&times(vec![c.clone(), bracket.clone(), below]))?;
    // An integer coefficient over the bracket alone is multiplied in where
    // it is a power of the ratio: `-2 + 2^(2 + n)`.
    if is_int(&lead, 1) && expr_to_rational(c).is_some() {
      return by("Expand", whole);
    }
    if let (Some(c), Some(base)) = (as_int(c), as_int(r))
      && base == 2
      && c > 1
      && c & (c - 1) == 0
    {
      return by("Expand", whole);
    }
    Some(whole)
  }

  fn arithmetic_geometric(
    &self,
    slope: &Expr,
    offset: &Expr,
    r: &Expr,
  ) -> Option<Expr> {
    let n = self.max;
    let gap = plus2(r.clone(), int(-1));
    let Some(ratio_value) = expr_to_rational(r) else {
      // `Sum[k r^k, {k, 0, n}]`
      if is_int(slope, 1)
        && is_int(offset, 0)
        && self.min_int().is_some_and(|m| m == 0 || m == 1)
      {
        return Some(div2(
          plus2(
            r.clone(),
            times2(
              plus2(int(-1), times2(n.clone(), gap.clone())),
              pow(r.clone(), self.above()),
            ),
          ),
          pow(gap, int(2)),
        ));
      }
      return None;
    };
    let (slope, offset) = (expr_to_rational(slope)?, expr_to_rational(offset)?);
    // F(k) = r^k (u k + v) with u = slope/(r - 1), v = (offset - r u)/(r - 1).
    let slope = ratio(slope.0, slope.1);
    let offset = ratio(offset.0, offset.1);
    let u = eval(&div2(slope, gap.clone()))?;
    let v = eval(&div2(minus2(offset, times2(r.clone(), u.clone())), gap))?;
    let low = eval(&neg(times2(
      pow(r.clone(), self.min.clone()),
      plus2(times2(u.clone(), self.min.clone()), v.clone()),
    )))?;
    // F(n + 1) = r^n (r u n + r (u + v))
    let top = expr_to_rational(&eval(&times2(r.clone(), u.clone()))?)?;
    let rest = expr_to_rational(&eval(&times2(r.clone(), plus2(u, v)))?)?;
    let content = rational_gcd(top, rest)?;
    let negative = if rest.0 != 0 {
      top.0 < 0 && rest.0 < 0
    } else {
      top.0 < 0
    };
    let content = if negative {
      (-content.0, content.1)
    } else {
      content
    };
    let over = |a: (i128, i128)| {
      eval(&div2(ratio(a.0, a.1), ratio(content.0, content.1)))
    };
    let bracket = eval(&plus2(times2(over(top)?, n.clone()), over(rest)?))?;
    let power = eval(&pow(r.clone(), n.clone()))?;
    if let Some(low) = expr_to_rational(&low)
      && low.0 != 0
      && ratio_value.1 == 1
    {
      let common = rational_gcd(low, content)?;
      if common.1 > 1 {
        let part = |a: (i128, i128)| {
          eval(&div2(ratio(a.0, a.1), ratio(common.0, common.1)))
        };
        return Some(times2(
          ratio(common.0, common.1),
          eval(&plus2(
            part(low)?,
            times(vec![part(content)?, power, bracket]),
          ))?,
        ));
      }
    }
    Some(plus2(
      low,
      times(vec![ratio(content.0, content.1), power, bracket]),
    ))
  }

  // ---- sines and cosines -------------------------------------------------

  fn sinusoidal(&self, f: &Expr) -> Option<Expr> {
    let (constants, factors) = self.factors(f);
    let constant = times(constants);
    let [factor] = factors.as_slice() else {
      return None;
    };
    let scaled = |e: Expr| eval(&times2(constant.clone(), e));
    if let Some((base, e)) = as_power(factor)
      && is_int(&e, 2)
      && let Expr::FunctionCall { name, args } = &base
      && matches!(name.as_str(), "Sin" | "Cos")
      && args.len() == 1
      && let Some((a, b)) = linear(&args[0], self.var)
      && is_int(&b, 0)
      && let Some(m @ (0 | 1)) = self.min_int()
    {
      // Through the double angle; `Σ Cos[2 a k]` is
      // `(±1 + Csc[a] Sin[a + 2 a n])/2`.
      let sign = if name == "Cos" { 1 } else { -1 };
      let edge = 1 - 2 * m;
      let angle = by(
        "Expand",
        times2(a.clone(), plus2(int(1), times2(int(2), self.max.clone()))),
      )?;
      return scaled(div2(
        eval(&plus(vec![
          by(
            "Expand",
            plus2(times2(int(2), self.count()?), int(sign * edge)),
          )?,
          times(vec![int(sign), call1("Csc", a), call1("Sin", angle)]),
        ]))?,
        int(4),
      ));
    }
    let Expr::FunctionCall { name, args } = factor else {
      return None;
    };
    let [argument] = args.as_slice() else {
      return None;
    };
    let (sine, cosecant) = match name.as_str() {
      "Sin" | "Cos" => ("Sin", "Csc"),
      "Sinh" | "Cosh" => ("Sinh", "Csch"),
      _ => return None,
    };
    let (a, b) = linear(argument, self.var)?;
    let half = eval(&div2(a.clone(), int(2)))?;
    if is_int(&half, 0) {
      return None;
    }
    // `Sum[Sin[k]]`: an odd integer frequency has no half angle.
    if let Some((p, q)) = expr_to_rational(&half)
      && q > 1
      && is_int(&b, 0)
      && sine == "Sin"
      && let Some(m @ (0 | 1)) = self.min_int()
    {
      let _ = p;
      let top = eval(&times2(a, self.max.clone()))?;
      let cot = call1("Cot", half);
      let parts = if name == "Sin" {
        vec![
          cot.clone(),
          neg(times2(call1("Cos", top.clone()), cot)),
          call1("Sin", top),
        ]
      } else {
        vec![
          int(1 - 2 * m),
          call1("Cos", top.clone()),
          times2(cot, call1("Sin", top)),
        ]
      };
      return scaled(div2(eval(&plus(parts))?, int(2)));
    }
    let shown = |e: Expr| -> Option<Expr> {
      let expanded = by("Expand", e)?;
      // Whole or half turns come out of the function.
      let turns = collect_additive_terms(&expanded).iter().any(|t| {
        try_eval_to_f64(t).is_some_and(|x| x != 0.0)
          && crate::functions::math_ast::expr_contains_head(t, "Pi")
          || matches!(eval(&div2(t.clone(), const_expr("Pi"))),
            Some(ref q) if expr_to_rational(q).is_some())
      });
      let whole = by("Together", expanded.clone())?;
      if turns || is_int(&by("Denominator", whole.clone())?, 1) {
        Some(expanded)
      } else {
        by("Factor", whole)
      }
    };
    let steps = shown(times2(half.clone(), self.count()?))?;
    let middle = shown(plus2(
      b,
      times2(half.clone(), plus2(self.min.clone(), self.max.clone())),
    ))?;
    scaled(times(vec![
      call1(name, middle),
      call1(cosecant, half),
      call1(sine, steps),
    ]))
  }

  // ---- rational functions ------------------------------------------------

  fn rational(&self, f: &Expr) -> Option<Expr> {
    if contains_inexact_real(f) {
      return None;
    }
    if crate::functions::polynomial_ast::is_polynomial(f, self.var) {
      return self.polynomial_sum(f);
    }
    let fraction = PartialFractions::of(f, self.var)?;
    // (Every pole has to lie outside the range.)
    let min = self.min_int();
    for pole in &fraction.poles {
      if let (Some(m), Some((p, 1))) = (min, expr_to_rational(&pole.shift))
        && m + p <= 0
      {
        return None;
      }
    }
    let mut harmonic = Vec::new();
    let mut low = Vec::new();
    let mut high = Vec::new();
    for class in PartialFractions::classes(fraction.poles)? {
      let total =
        eval(&plus(class.iter().map(|p| p.residue.clone()).collect()))?;
      let vanishes = is_int(&by("Together", total.clone())?, 0);
      // The pole the others are compared with.
      let at_zero = class.iter().find(|p| is_int(&p.shift, 0));
      let reference = if vanishes {
        class.first()?
      } else {
        at_zero.or(class.last())?
      };
      for pole in &class {
        let distance =
          as_int(&eval(&minus2(pole.shift.clone(), reference.shift.clone()))?)?;
        let power = |at: Expr| pow(at, int(-pole.order));
        for t in 1..=distance.abs() {
          // 1/(k + ρ + d) summed against 1/(k + ρ).
          let (from, sign) = if distance > 0 {
            (&reference.shift, 1)
          } else {
            (&pole.shift, -1)
          };
          high.push(times(vec![
            int(sign),
            pole.residue.clone(),
            power(plus(vec![self.max.clone(), from.clone(), int(t)])),
          ]));
          low.push(times(vec![
            int(-sign),
            pole.residue.clone(),
            power(plus(vec![self.min.clone(), from.clone(), int(t - 1)])),
          ]));
        }
      }
      if vanishes {
        continue;
      }
      let whole = as_int(&reference.shift);
      if let (Some(shift), Some(m)) = (whole, min) {
        let mut args = vec![plus2(self.max.clone(), int(shift))];
        let mut before = vec![int(m + shift - 1)];
        if reference.order > 1 {
          args.push(int(reference.order));
          before.push(int(reference.order));
        }
        harmonic.push(times2(total.clone(), call("HarmonicNumber", args)));
        low.push(neg(times2(total, call("HarmonicNumber", before))));
      } else if reference.order == 1
        && let Some((p, 2)) = expr_to_rational(&reference.shift)
        && let Some(m) = min
      {
        // PolyGamma[0, 1/2 + j] = -EulerGamma - 2 Log[2] + 2 + 2/3 + …
        harmonic.push(times2(
          total.clone(),
          plus2(
            const_expr("EulerGamma"),
            call(
              "PolyGamma",
              vec![int(0), plus2(self.above(), reference.shift.clone())],
            ),
          ),
        ));
        low.push(neg(times2(
          total,
          plus2(digamma_at(2 * m + p, 2)?, const_expr("EulerGamma")),
        )));
      } else if reference.order == 1 {
        let psi = |at: Expr| call("PolyGamma", vec![int(0), at]);
        harmonic.push(times2(
          total,
          minus2(
            psi(plus2(self.above(), reference.shift.clone())),
            psi(plus2(self.min.clone(), reference.shift.clone())),
          ),
        ));
      } else {
        return None;
      }
    }
    let polynomial = if is_int(&fraction.polynomial, 0) {
      int(0)
    } else {
      self.polynomial_sum(&fraction.polynomial)?
    };
    let low = eval(&plus(low))?;
    let high = eval(&plus(high))?;
    if !harmonic.is_empty() {
      let algebraic = eval(&plus(vec![polynomial, low, high]))?;
      let algebraic = if !is_int(&fraction.polynomial, 0)
        && !crate::functions::math_ast::expr_contains_head(&algebraic, "Log")
      {
        by("Factor", algebraic)?
      } else {
        algebraic
      };
      harmonic.push(algebraic);
      return eval(&plus(harmonic));
    }
    let raw = eval(&plus(vec![polynomial, low.clone(), high.clone()]))?;
    let bare = self.factors(f).0.is_empty()
      && collect_multiplicative_factors(f).iter().any(|factor| {
        let base = as_power(factor).map_or(factor.clone(), |(b, _)| b);
        matches!(base, Expr::Identifier(ref v) if v == self.var)
      });
    let numeric = expr_to_rational(&low).is_some();
    if !numeric {
      return Some(raw);
    }
    if bare && self.plain() {
      let terms = collect_additive_terms(&high).len();
      if terms == 2 {
        let part = by("Together", eval(&neg(high))?)?;
        return eval(&minus2(low, part));
      }
      let Some((_, den)) = fraction_content(&high).filter(|_| terms > 2) else {
        return Some(raw);
      };
      let part = by("Expand", times2(int(den), high))?;
      return eval(&plus2(low, times2(ratio(1, den), part)));
    }
    let whole = by("Factor", by("Together", raw)?)?;
    // A number in front of a single sum below goes into it: `n/(4 + 2 n)`.
    let numerator = by("Numerator", whole.clone())?;
    let denominator = by("Denominator", whole.clone())?;
    if collect_multiplicative_factors(&denominator).len() == 2 {
      return eval(&div2(numerator, by("Expand", denominator)?));
    }
    Some(whole)
  }

  /// Any polynomial, its coefficients symbolic or not: factored where the
  /// summand vanishes at 0 or the sum starts there, multiplied out over a
  /// common denominator otherwise.
  fn polynomial_sum(&self, f: &Expr) -> Option<Expr> {
    let coefficients = polynomial(f, self.var)?;
    if self.min_int().is_some_and(|m| m < 0) || coefficients.len() > 40 {
      return None;
    }
    let upto = |n: &Expr| -> Option<Expr> {
      // Σ_{k=0}^{n} k^s = (B_{s+1}(n + 1) - B_{s+1})/(s + 1)
      let terms = coefficients.iter().enumerate().map(|(s, c)| {
        let s = s as i128;
        let bernoulli = |at: Expr| call("BernoulliB", vec![int(s + 1), at]);
        times(vec![
          c.clone(),
          ratio(1, s + 1),
          minus2(bernoulli(plus2(n.clone(), int(1))), bernoulli(int(0))),
        ])
      });
      eval(&plus(terms.collect()))
    };
    let before = eval(&minus2(self.min.clone(), int(1)))?;
    let below = upto(&before)?;
    let total = eval(&minus2(upto(self.max)?, below.clone()))?;
    if self.min_int().is_none() || is_int(&by("Expand", below)?, 0) {
      return by("Factor", total);
    }
    by("Together", by("Expand", total)?)
  }

  // ---- factorials --------------------------------------------------------

  /// `p(k) (k + c)!` and `p(k)/(k + c)!` whose antidifference is of the same
  /// kind.
  fn factorial(&self, f: &Expr) -> Option<Expr> {
    let (constants, antidifference) = self.factorial_parts(f)?;
    eval(&times2(constants, self.between(&antidifference)?))
  }

  fn factorial_parts(&self, f: &Expr) -> Option<(Expr, Expr)> {
    let (constants, factors) = self.factors(f);
    let mut p = Vec::new();
    let mut found = None;
    for factor in factors {
      let (base, power) = match as_power(&factor) {
        Some((base, e)) if is_int(&e, -1) => (base, -1),
        _ => (factor.clone(), 1),
      };
      match &base {
        Expr::FunctionCall { name, args }
          if name == "Factorial" && args.len() == 1 && found.is_none() =>
        {
          let (a, c) = linear(&args[0], self.var)?;
          if !is_int(&a, 1) {
            return None;
          }
          found = Some((base.clone(), c, power));
        }
        _ => p.push(factor),
      }
    }
    let (whole, c, power) = found?;
    let weights = polynomial(&times(p), self.var)?;
    let degree = weights.len().checked_sub(2)?;
    if degree > 12 {
      return None;
    }
    // F(k) = q(k) (k + c)!          with (k + c + 1) q(k + 1) - q(k) = p(k),
    // F(k) = q(k)/(k + c - 1)!      with q(k + 1) - (k + c) q(k) = p(k):
    // the leading coefficients of q follow one by one.
    let k = id_expr(self.var);
    let mut q = int(0);
    let mut rest = eval(&plus(
      weights
        .iter()
        .enumerate()
        .map(|(i, w)| times2(w.clone(), pow(k.clone(), int(i as i128))))
        .collect(),
    ))?;
    for i in (0..=degree).rev() {
      let current = polynomial(&rest, self.var)?;
      let lead = current.get(i + 1).cloned().unwrap_or(int(0));
      let lead = if power < 0 { eval(&neg(lead))? } else { lead };
      let term = times2(lead, pow(k.clone(), int(i as i128)));
      let shifted =
        substitute_index_variable(&term, self.var, &plus2(k.clone(), int(1)));
      let image = if power > 0 {
        minus2(
          times2(plus(vec![k.clone(), c.clone(), int(1)]), shifted),
          term.clone(),
        )
      } else {
        minus2(shifted, times2(plus2(k.clone(), c.clone()), term.clone()))
      };
      q = plus2(q, term);
      rest = by("Expand", minus2(rest, image))?;
    }
    if !is_int(&rest, 0) {
      return None;
    }
    let tail = if power > 0 {
      whole
    } else {
      pow(call1("Factorial", plus(vec![k, c, int(-1)])), int(-1))
    };
    Some((times(constants), times2(by("Factor", q)?, tail)))
  }

  /// Sums with a name of their own.
  fn named(&self, f: &Expr) -> Option<Expr> {
    let index = |e: &Expr| matches!(e, Expr::Identifier(v) if v == self.var);
    let n = || self.max.clone();
    if let Expr::FunctionCall { name, args } = f {
      match (name.as_str(), args.as_slice()) {
        ("Log", [k]) if index(k) && self.min_int() == Some(1) => {
          return Some(call1("Log", call("Pochhammer", vec![int(1), n()])));
        }
        ("Binomial", [k, m]) if index(k) && same(m, self.min) => {
          let next = |e: &Expr| plus2(int(1), e.clone());
          return Some(call("Binomial", vec![next(self.max), next(m)]));
        }
        _ => {}
      }
    }
    // `x^k/k!`: the exponential series cut off.
    let mut base = None;
    let mut factorial = false;
    for factor in collect_multiplicative_factors(f) {
      let (b, e) = as_power(&factor)?;
      if self.constant(&b) && index(&e) && base.is_none() {
        base = Some(b);
      } else if is_int(&e, -1)
        && matches!(&b, Expr::FunctionCall { name, args }
          if name == "Factorial" && args.len() == 1 && index(&args[0]))
      {
        factorial = true;
      } else {
        return None;
      }
    }
    let x = base.filter(|_| factorial && self.min_int() == Some(0))?;
    eval(&div2(
      times2(
        pow(const_expr("E"), x.clone()),
        call("Gamma", vec![self.above(), x]),
      ),
      call1("Factorial", n()),
    ))
  }

  // ---- sums of terms -----------------------------------------------------

  fn termwise(&self, f: &Expr) -> Option<Expr> {
    let split = |e: &Expr| -> Option<Vec<Expr>> {
      let terms = collect_additive_terms(e);
      if terms.len() < 2 || terms.len() > 24 {
        return None;
      }
      // Polynomial terms are one summand.
      let (powers, others): (Vec<Expr>, Vec<Expr>) =
        terms.into_iter().partition(|t| {
          crate::functions::polynomial_ast::is_polynomial(t, self.var)
        });
      if others.is_empty() {
        return None;
      }
      let mut parts = others;
      if !powers.is_empty() {
        parts.push(plus(powers));
      }
      Some(parts)
    };
    let parts = split(f).or_else(|| split(&by("Expand", f.clone())?))?;
    let sums = parts
      .iter()
      .map(|t| {
        if self.constant(t) {
          return eval(&times2(t.clone(), self.count()?));
        }
        self
          .whole(t)
          .and_then(|e| eval(&e))
          .or_else(|| self.elsewhere(t))
      })
      .collect::<Option<Vec<Expr>>>()?;
    let total = eval(&plus(sums))?;
    let elementary = ["HarmonicNumber", "PolyGamma", "Csc", "Cot", "Factorial"]
      .iter()
      .all(|h| !crate::functions::math_ast::expr_contains_head(&total, h));
    let whole = by("Together", total.clone())?;
    if elementary
      && expr_to_rational(&by("Denominator", whole.clone())?)
        .is_some_and(|(p, _)| p != 1)
    {
      return by("Together", by("Expand", whole)?);
    }
    Some(total)
  }

  /// A term that the other rules for sums have a closed form of.
  fn elsewhere(&self, t: &Expr) -> Option<Expr> {
    let sum = eval(&call(
      "Sum",
      vec![
        t.clone(),
        Expr::List(
          vec![id_expr(self.var), self.min.clone(), self.max.clone()].into(),
        ),
      ],
    ))?;
    (!crate::functions::math_ast::expr_contains_head(&sum, "Sum"))
      .then_some(sum)
  }
}

pub(super) struct Pole {
  /// `1/(k + shift)^order`
  pub(super) shift: Expr,
  pub(super) order: i128,
  pub(super) residue: Expr,
}

pub(super) struct PartialFractions {
  pub(super) polynomial: Expr,
  pub(super) poles: Vec<Pole>,
}

impl PartialFractions {
  pub(super) fn of(f: &Expr, var: &str) -> Option<Self> {
    let apart = eval(&call("Apart", vec![f.clone(), id_expr(var)]))?;
    let mut polynomial_terms = Vec::new();
    let mut poles = Vec::new();
    for term in collect_additive_terms(&apart) {
      if crate::functions::polynomial_ast::is_polynomial(&term, var) {
        polynomial_terms.push(term);
        continue;
      }
      let mut residue = Vec::new();
      let mut place = None;
      for factor in collect_multiplicative_factors(&term) {
        if is_constant_wrt(&factor, var) {
          residue.push(factor);
          continue;
        }
        let (base, e) = as_power(&factor)?;
        let order = -as_int(&e)?;
        if order < 1 || place.is_some() {
          return None;
        }
        let (a, b) = linear(&base, var)?;
        residue.push(pow(a.clone(), int(-order)));
        place = Some((eval(&div2(b, a))?, order));
      }
      let (shift, order) = place?;
      poles.push(Pole {
        shift,
        order,
        residue: eval(&times(residue))?,
      });
    }
    (!poles.is_empty() && poles.len() <= MAX_POLES).then_some(Self {
      polynomial: eval(&plus(polynomial_terms))?,
      poles,
    })
  }

  /// The poles of one order an integer apart, the smallest shift first.
  fn classes(poles: Vec<Pole>) -> Option<Vec<Vec<Pole>>> {
    let mut classes: Vec<Vec<Pole>> = Vec::new();
    for pole in poles {
      let mut place = None;
      for (i, class) in classes.iter().enumerate() {
        let gap = by(
          "Together",
          minus2(pole.shift.clone(), class[0].shift.clone()),
        )?;
        if class[0].order == pole.order
          && as_int(&gap).is_some_and(|d| d.abs() <= MAX_SPACING)
        {
          place = Some(i);
        }
      }
      match place {
        Some(i) => classes[i].push(pole),
        None => classes.push(vec![pole]),
      }
    }
    for class in &mut classes {
      let first = class[0].shift.clone();
      class.sort_by_key(|p| {
        by("Together", minus2(p.shift.clone(), first.clone()))
          .and_then(|d| as_int(&d))
          .unwrap_or(0)
      });
    }
    Some(classes)
  }
}

/// The common rational factor of the terms of a sum.
fn fraction_content(e: &Expr) -> Option<(i128, i128)> {
  let mut content = (0, 1);
  for term in collect_additive_terms(e) {
    let mut number = (1, 1);
    for factor in collect_multiplicative_factors(&term) {
      if let Some((p, q)) = expr_to_rational(&factor) {
        number = (number.0 * p, number.1 * q);
      }
    }
    content = rational_gcd(content, number)?;
  }
  Some(content)
}

/// `Sum[f, {var, min, max}]` with a symbolic upper limit.
pub fn finite_sum(f: &Expr, var: &str, min: &Expr, max: &Expr) -> Option<Expr> {
  if is_infinite(min) || is_infinite(max) || is_constant_wrt(f, var) {
    return None;
  }
  localized(f, var, |f, var| eval(&Range { var, min, max }.whole(f)?))
    .or_else(|| quadratic_reciprocal_sum(f, var, min, max))
}

/// `Σ c/(a k^2 + b k + d)` and `Σ c k/(a k^2 + d)` over two real irrational
/// places: the difference or sum of their digamma functions.
fn quadratic_reciprocal_sum(
  f: &Expr,
  var: &str,
  min: &Expr,
  max: &Expr,
) -> Option<Expr> {
  let QuadraticPlaces { scale, at, sign } = QuadraticPlaces::of(f, var)?;
  let (c, d) = scale;
  let direction = if c == 1 { 1 } else { -1 };
  let above = plus2(max.clone(), int(1));
  let sum = plus(vec![
    times2(int(-direction), at(min, 1)),
    times2(int(-direction * sign), at(min, -1)),
    times2(int(direction), at(&above, 1)),
    times2(int(direction * sign), at(&above, -1)),
  ]);
  eval(&times2(ratio(direction * c, d), sum))
}

/// `f = scale (1/(k - r₊) + sign/(k - r₋))`, each fraction with the weight
/// that `at` gives its digamma function.
struct QuadraticPlaces {
  scale: (i128, i128),
  at: Box<dyn Fn(&Expr, i128) -> Expr>,
  sign: i128,
}

impl QuadraticPlaces {
  fn of(f: &Expr, var: &str) -> Option<Self> {
    let whole = by("Together", f.clone())?;
    let numerator = polynomial(&by("Numerator", whole.clone())?, var)?;
    let coefficients = polynomial(&by("Denominator", whole)?, var)?;
    let [d, b, a] = coefficients.as_slice() else {
      return None;
    };
    let (a, b, d) = (as_int(a)?, as_int(b)?, as_int(d)?);
    let discriminant = b
      .checked_mul(b)?
      .checked_sub(4_i128.checked_mul(a)?.checked_mul(d)?)?;
    if discriminant <= 0 || a <= 0 {
      return None;
    }
    let (outside, inside) =
      crate::functions::math_ast::extract_square_factor_i128(discriminant);
    if inside == 1 {
      return None;
    }
    let root = move || call1("Sqrt", int(inside));
    let (c, linear) = match numerator.as_slice() {
      [c] => (as_int(c)?, false),
      [zero, c] if is_int(zero, 0) && b == 0 => (as_int(c)?, true),
      _ => return None,
    };
    // `r± = (-b ± √D)/(2a)`
    let at = move |from: &Expr, side: i128| {
      let place = plus(vec![
        from.clone(),
        ratio(b, 2 * a),
        times2(ratio(-side * outside, 2 * a), root()),
      ]);
      let psi = call("PolyGamma", vec![int(0), place]);
      if linear { psi } else { times2(root(), psi) }
    };
    let over = if linear {
      2 * a
    } else {
      outside.checked_mul(inside)?
    };
    Some(Self {
      scale: (c, over),
      at: Box::new(at),
      sign: if linear { 1 } else { -1 },
    })
  }
}

/// [`finite_sum`] term by term.
pub fn termwise_sum(
  f: &Expr,
  var: &str,
  min: &Expr,
  max: &Expr,
) -> Option<Expr> {
  if is_infinite(min) || is_infinite(max) || is_constant_wrt(f, var) {
    return None;
  }
  localized(f, var, |f, var| eval(&Range { var, min, max }.termwise(f)?))
}

/// `Sum[f, var]`: an `F` with `F(var + 1) - F(var) = f`, without a constant.
pub fn indefinite_sum(f: &Expr, var: &str) -> Option<Expr> {
  if is_constant_wrt(f, var) {
    return None;
  }
  let k = id_expr(var);
  crate::quietly(|| {
    let f = eval(f)?;
    // (Only the index matters here.)
    let range = Range {
      var,
      min: &k,
      max: &k,
    };
    let whole = |f: &Expr| {
      range
        .polynomial_antidifference(f)
        .or_else(|| range.exponential_antidifference(f))
        .or_else(|| range.sinusoidal_antidifference(f))
        .or_else(|| range.rational_antidifference(f))
        .or_else(|| range.factorial_antidifference(f))
        .or_else(|| range.polygamma_antidifference(f))
        .or_else(|| {
          let QuadraticPlaces { scale, at, sign } =
            QuadraticPlaces::of(f, var)?;
          let sum = plus2(at(&k, 1), times2(int(sign), at(&k, -1)));
          eval(&times2(ratio(scale.0, scale.1), sum))
        })
    };
    let sum = whole(&f).or_else(|| {
      let expanded = by("Expand", f.clone())?;
      let terms = collect_additive_terms(&expanded);
      if terms.len() < 2 {
        return None;
      }
      let (powers, others): (Vec<Expr>, Vec<Expr>) = terms
        .into_iter()
        .partition(|t| crate::functions::polynomial_ast::is_polynomial(t, var));
      let mut parts =
        others.iter().map(whole).collect::<Option<Vec<Expr>>>()?;
      if !powers.is_empty() {
        parts.push(range.polynomial_antidifference(&plus(powers))?);
      }
      Some(plus(parts))
    })?;
    let sum = eval(&sum)?;
    (!crate::functions::calculus_ast::is_nonfinite_result(&sum)).then_some(sum)
  })
}

impl Range<'_> {
  fn polynomial_antidifference(&self, f: &Expr) -> Option<Expr> {
    let coefficients = polynomial(f, self.var)?;
    if contains_inexact_real(f) || coefficients.len() > 40 {
      return None;
    }
    let terms = coefficients.iter().enumerate().map(|(s, c)| {
      let order = int(s as i128 + 1);
      let bernoulli = |at: Expr| call("BernoulliB", vec![order.clone(), at]);
      div2(
        times2(
          c.clone(),
          minus2(bernoulli(id_expr(self.var)), bernoulli(int(0))),
        ),
        order.clone(),
      )
    });
    by("Factor", eval(&plus(terms.collect()))?)
  }

  fn exponential_antidifference(&self, f: &Expr) -> Option<Expr> {
    let Exponential {
      constant,
      ratio: r,
      slope,
      offset,
    } = self.exponential_parts(f)?;
    let gap = plus2(r.clone(), int(-1));
    let power = match as_power(&r) {
      Some((base, a)) => pow(base, times2(a, id_expr(self.var))),
      None => pow(r.clone(), id_expr(self.var)),
    };
    if is_int(&slope, 0) {
      return eval(&times(vec![constant, offset, power, pow(gap, int(-1))]));
    }
    // r^k (u k + v)
    let u = div2(slope, gap.clone());
    let v = div2(minus2(offset, times2(r, u.clone())), gap);
    let weight = by(
      "Factor",
      by("Together", plus2(times2(u, id_expr(self.var)), v))?,
    )?;
    eval(&times(vec![constant, power, weight]))
  }

  /// `Σ Sin[a k + b]` is `Csc[a/2] Sin[a k + b - a/2 - Pi/2]/2`.
  fn sinusoidal_antidifference(&self, f: &Expr) -> Option<Expr> {
    let (constants, factors) = self.factors(f);
    let [Expr::FunctionCall { name, args }] = factors.as_slice() else {
      return None;
    };
    if !matches!(name.as_str(), "Sin" | "Cos") || args.len() != 1 {
      return None;
    }
    let (a, b) = linear(&args[0], self.var)?;
    let half = eval(&div2(a.clone(), int(2)))?;
    let angle = by(
      "Together",
      plus(vec![
        times2(a, id_expr(self.var)),
        b,
        neg(half.clone()),
        neg(div2(const_expr("Pi"), int(2))),
      ]),
    )?;
    eval(&times(vec![
      times(constants),
      ratio(1, 2),
      call1("Csc", half),
      call1(name, angle),
    ]))
  }

  fn rational_antidifference(&self, f: &Expr) -> Option<Expr> {
    if contains_inexact_real(f) {
      return None;
    }
    let fraction = PartialFractions::of(f, self.var)?;
    let k = || id_expr(self.var);
    let mut terms = Vec::new();
    if !is_int(&fraction.polynomial, 0) {
      terms.push(self.polynomial_antidifference(&fraction.polynomial)?);
    }
    let mut psi = Vec::new();
    for class in PartialFractions::classes(fraction.poles)? {
      let total =
        eval(&plus(class.iter().map(|p| p.residue.clone()).collect()))?;
      let first = class.first()?.shift.clone();
      for pole in &class {
        let distance =
          as_int(&eval(&minus2(pole.shift.clone(), first.clone()))?)?;
        for t in 0..distance {
          terms.push(times2(
            pole.residue.clone(),
            pow(plus(vec![k(), first.clone(), int(t)]), int(-pole.order)),
          ));
        }
      }
      if is_int(&by("Together", total.clone())?, 0) {
        continue;
      }
      if class[0].order != 1 {
        return None;
      }
      psi.push(times2(
        total,
        call("PolyGamma", vec![int(0), plus2(k(), first)]),
      ));
    }
    let algebraic = eval(&plus(terms))?;
    psi.push(algebraic);
    eval(&plus(psi))
  }

  /// `Σ p(k) ψ^(m)(k)` for a polynomial `p`, by parts: with
  /// `S(k) = p(1) + ... + p(k-1)` it is
  /// `S(k) ψ^(m)(k) - (-1)^m m! Σ S(k+1)/k^(m+1)`. `HarmonicNumber[k]` goes
  /// the same way.
  fn polygamma_antidifference(&self, f: &Expr) -> Option<Expr> {
    let var = self.var;
    let k = || id_expr(var);
    let is_index = |e: &Expr| matches!(e, Expr::Identifier(v) if v == var);
    let mut order = None;
    let mut weight = Vec::new();
    for factor in collect_multiplicative_factors(f) {
      match &factor {
        Expr::FunctionCall { name, args }
          if name == "PolyGamma" && order.is_none() =>
        {
          order = match &args[..] {
            [Expr::Integer(m @ 0..=20), at] if is_index(at) => Some(*m),
            _ => return None,
          };
        }
        Expr::FunctionCall { name, args }
          if name == "HarmonicNumber"
            && order.is_none()
            && args.len() == 1
            && is_index(&args[0]) =>
        {
          order = Some(-1);
        }
        _ => weight.push(factor),
      }
    }
    let order = order?;
    let weight = eval(&times(weight))?;
    if contains_inexact_real(&weight) {
      return None;
    }
    if order < 0 {
      // Σ H(k) = k H(k) - k
      return is_constant_wrt(&weight, var).then(|| {
        let value = times2(k(), call1("HarmonicNumber", k()));
        eval(&plus2(
          neg(times2(weight.clone(), k())),
          times2(weight.clone(), value),
        ))
      })?;
    }
    let antidifference = self.polynomial_antidifference(&weight)?;
    // S has S(1) = 0.
    let start =
      eval(&substitute_index_variable(&antidifference, var, &int(1)))?;
    let shifted =
      substitute_index_variable(&antidifference, var, &plus2(k(), int(1)));
    let next = polynomial(&by("Expand", minus2(shifted, start.clone()))?, var)?;
    let factorial: i128 = (1..=order).product();
    let scale = if order % 2 == 0 {
      -factorial
    } else {
      factorial
    };
    let psi = |m: i128| call("PolyGamma", vec![int(m), k()]);
    let mut powers = Vec::new();
    let mut terms = Vec::new();
    for (i, c) in next.iter().enumerate() {
      if is_int(c, 0) {
        continue;
      }
      let exponent = i as i128 - order - 1;
      if exponent >= 0 {
        powers.push(times2(c.clone(), pow(k(), int(exponent))));
      } else {
        // Σ 1/k^r = (-1)^(r-1)/(r-1)! ψ^(r-1)(k)
        let r = -exponent;
        let denominator: i128 = (1..r).product();
        let sign = if r % 2 == 1 { 1 } else { -1 };
        terms.push(times(vec![
          ratio(scale * sign, denominator),
          c.clone(),
          psi(r - 1),
        ]));
      }
    }
    if !powers.is_empty() {
      let sum = self.polynomial_antidifference(&eval(&plus(powers))?)?;
      terms.push(by("Factor", eval(&times2(int(scale), sum))?)?);
    }
    // The constant of S stands on its own.
    terms.push(times2(neg(start), psi(order)));
    terms.push(times2(antidifference, psi(order)));
    eval(&plus(terms))
  }

  fn factorial_antidifference(&self, f: &Expr) -> Option<Expr> {
    let (constants, antidifference) = self.factorial_parts(f)?;
    eval(&times2(constants, antidifference))
  }
}

/// `constant (slope k + offset) ratio^k`
struct Exponential {
  constant: Expr,
  ratio: Expr,
  slope: Expr,
  offset: Expr,
}

/// Work on `f` with an index of its own, which has no value whatever the
/// caller's has.
fn localized(
  f: &Expr,
  var: &str,
  closed_form: impl Fn(&Expr, &str) -> Option<Expr>,
) -> Option<Expr> {
  let index = format!("System`Private`{var}");
  crate::quietly(|| {
    let f = eval(&substitute_index_variable(f, var, &id_expr(&index)))?;
    let result = closed_form(&f, &index)?;
    settled(&result, &index).then_some(result)
  })
}

/// The index and infinite boundary values are gone from a result.
fn settled(e: &Expr, var: &str) -> bool {
  is_constant_wrt(e, var)
    && !crate::functions::calculus_ast::is_nonfinite_result(e)
}

/// `Sum[f, {var, min, Infinity}]` for `c/(a k^2 + b)`, `(-1)^k` times it, and
/// rational functions with linear factors.
pub fn infinite_sum(f: &Expr, var: &str, min: &Expr) -> Option<Expr> {
  if contains_inexact_real(f) || is_constant_wrt(f, var) {
    return None;
  }
  localized(f, var, |f, var| {
    square_pole_sum(f, var, min)
      .or_else(|| {
        crate::functions::calculus_ast::is_negative_infinity(min)
          .then(|| super::infinite_sums::bilateral_sum(f, var))
          .flatten()
      })
      .or_else(|| digamma_sum(f, var, as_int(min)?))
      .or_else(|| super::infinite_sums::infinite_sum(f, var, as_int(min)?))
      .or_else(|| {
        super::generating_sums::generating_sum(
          f,
          var,
          as_int(min)?,
          super::generating_sums::Waves::Exponential,
        )
      })
  })
}

/// `Sum[f, {var, 0, Infinity}]` as the generating functions write it.
pub(crate) fn power_series_sum(f: &Expr, var: &str) -> Option<Expr> {
  if contains_inexact_real(f) {
    return None;
  }
  localized(f, var, |f, var| {
    super::generating_sums::generating_sum(
      f,
      var,
      0,
      super::generating_sums::Waves::Real,
    )
  })
}

/// `DirichletTransform[f, var, s]`
pub(crate) fn dirichlet_transform(
  f: &Expr,
  var: &str,
  s: &Expr,
) -> Option<Expr> {
  localized(f, var, |f, var| {
    super::generating_sums::dirichlet_transform(f, var, s)
  })
}

/// With `q^2 = b/a`: `Σ_{k≥1} 1/(k^2 + q^2) = (-1 + q Pi Coth[q Pi])/(2 q^2)`.
fn square_pole_sum(f: &Expr, var: &str, min: &Expr) -> Option<Expr> {
  let both = crate::functions::calculus_ast::is_negative_infinity(min);
  let start = if both { 0 } else { as_int(min)? };
  if !(-50..=50).contains(&start) {
    return None;
  }
  let mut constants = Vec::new();
  let mut alternating = false;
  let mut place = None;
  for factor in collect_multiplicative_factors(f) {
    if is_constant_wrt(&factor, var) {
      constants.push(factor);
      continue;
    }
    let (base, e) = as_power(&factor)?;
    if is_int(&base, -1) && matches!(&e, Expr::Identifier(v) if v == var) {
      alternating = true;
      continue;
    }
    let coefficients = polynomial(&base, var)?;
    match coefficients.as_slice() {
      [b, zero, a] if is_int(&e, -1) && is_int(zero, 0) && place.is_none() => {
        place = Some((a.clone(), b.clone()));
      }
      _ => return None,
    }
  }
  let (a, b) = place?;
  if is_int(&b, 0) {
    return None;
  }
  let square = eval(&div2(b, a.clone()))?;
  let negative = if let Some(x) = try_eval_to_f64(&square) {
    x < 0.0
  } else {
    let opposite = eval(&neg(square.clone()))?;
    crate::syntax::expr_to_string(&opposite).len()
      < crate::syntax::expr_to_string(&square).len()
  };
  let size = if negative {
    eval(&neg(square.clone()))?
  } else {
    square.clone()
  };
  let q = by(
    "PowerExpand$Inner",
    crate::functions::math_ast::make_sqrt(size),
  )?;
  // A pole at an integer.
  if negative && expr_to_rational(&q).is_some_and(|(_, d)| d == 1) {
    return None;
  }
  let head = match (negative, alternating) {
    (false, false) => "Coth",
    (false, true) => "Csch",
    (true, false) => "Cot",
    (true, true) => "Csc",
  };
  let turn = eval(&times2(q, const_expr("Pi")))?;
  // Σ over all integers, times q^2.
  let all = eval(&times2(turn.clone(), call1(head, turn)))?;
  constants.push(pow(a, int(-1)));
  let scale = times(constants);
  if both {
    return eval(&times(vec![scale, all, pow(square, int(-1))]));
  }
  // The terms with an index before `start` are taken off.
  let term = |k: i128| {
    let sign = if alternating && k % 2 != 0 { -1 } else { 1 };
    div2(int(sign), plus2(int(k * k), square.clone()))
  };
  let edge = if start <= 0 { 1 } else { -1 };
  let mut sum = vec![times(vec![
    plus2(int(edge), all),
    pow(times2(int(2), square.clone()), int(-1)),
  ])];
  if start < 0 {
    sum.extend((start..0).map(term));
  } else {
    sum.extend((1..start).map(|k| neg(term(k))));
  }
  by("Together", eval(&times2(scale, plus(sum)))?)
}

/// A rational function with simple rational poles, as `-Σ c_i ψ(m + ρ_i)`.
fn digamma_sum(f: &Expr, var: &str, min: i128) -> Option<Expr> {
  let fraction = PartialFractions::of(f, var)?;
  if !is_int(&fraction.polynomial, 0) {
    return None;
  }
  let mut total = Vec::new();
  let mut terms = Vec::new();
  for pole in &fraction.poles {
    let (p, q) = expr_to_rational(&pole.shift)?;
    if pole.order != 1 || q > 12 || (q == 1 && min + p <= 0) {
      return None;
    }
    total.push(pole.residue.clone());
    let value = digamma_at(min * q + p, q)?;
    terms.push(neg(times2(pole.residue.clone(), value)));
  }
  if !is_int(&eval(&plus(total))?, 0) {
    return None;
  }
  let sum = by("Expand", plus(terms))?;
  let whole = by("Together", sum.clone())?;
  let sum = if is_int(&by("Denominator", whole.clone())?, 1) {
    sum
  } else {
    whole
  };
  // (EulerGamma has to cancel.)
  crate::functions::calculus_ast::is_constant_wrt(&sum, "EulerGamma")
    .then_some(sum)
}

/// `PolyGamma[0, p/q]` for `p/q > 0`, by Gauss' digamma theorem where the
/// sines and cosines are square roots.
pub(crate) fn digamma_at(p: i128, q: i128) -> Option<Expr> {
  if p <= 0 {
    return None;
  }
  let (whole, r) = ((p - 1).div_euclid(q), (p - 1).rem_euclid(q) + 1);
  let mut terms = vec![neg(const_expr("EulerGamma"))];
  for j in 0..whole {
    terms.push(ratio(q, r + j * q));
  }
  let log = |n: i128| call1("Log", int(n));
  let pi = || const_expr("Pi");
  match (r, q) {
    _ if r == q => {}
    (1, 2) => terms.push(times2(int(-2), log(2))),
    (1 | 2, 3) => {
      let sign = if r == 1 { -1 } else { 1 };
      terms.push(times(vec![
        ratio(sign, 2),
        pi(),
        pow(crate::functions::math_ast::make_sqrt(int(3)), int(-1)),
      ]));
      terms.push(times2(ratio(-3, 2), log(3)));
    }
    (1 | 3, 4) => {
      let sign = if r == 1 { -1 } else { 1 };
      terms.push(times2(ratio(sign, 2), pi()));
      terms.push(times2(int(-3), log(2)));
    }
    (1 | 5, 6) => {
      let sign = if r == 1 { -1 } else { 1 };
      terms.push(times(vec![
        ratio(sign, 2),
        crate::functions::math_ast::make_sqrt(int(3)),
        pi(),
      ]));
      terms.push(times2(int(-2), log(2)));
      terms.push(times2(ratio(-3, 2), log(3)));
    }
    _ => return None,
  }
  eval(&plus(terms))
}

// ---- products ------------------------------------------------------------

/// `Product[f, {var, min, max}]` with a symbolic or infinite upper limit.
pub fn symbolic_product(
  f: &Expr,
  var: &str,
  min: &Expr,
  max: &Expr,
) -> Option<Expr> {
  if is_constant_wrt(f, var) || contains_inexact_real(f) {
    return None;
  }
  localized(f, var, |f, var| {
    if let Some(product) = power_product(f, var, min, max) {
      return Some(product);
    }
    // Exponentials and rational functions side by side.
    let (powers, rest): (Vec<Expr>, Vec<Expr>) =
      collect_multiplicative_factors(f)
        .into_iter()
        .partition(|e| {
          as_power(e).is_some_and(|(base, _)| is_constant_wrt(&base, var))
            && !is_constant_wrt(e, var)
        });
    if powers.is_empty() || is_infinite(max) {
      return gamma_product(f, var, min, max);
    }
    let mut parts = powers
      .iter()
      .map(|p| power_product(p, var, min, max))
      .collect::<Option<Vec<Expr>>>()?;
    let rest = eval(&times(rest))?;
    parts.push(if is_constant_wrt(&rest, var) {
      pow(rest, minus2(plus2(int(1), max.clone()), min.clone()))
    } else {
      gamma_product(&rest, var, min, max)?
    });
    eval(&times(parts))
  })
}

/// `c^g(k)` through the sum of the exponents, and `k^k`.
fn power_product(f: &Expr, var: &str, min: &Expr, max: &Expr) -> Option<Expr> {
  let (base, e) = as_power(f)?;
  let index = |e: &Expr| matches!(e, Expr::Identifier(v) if v == var);
  if index(&base) && index(&e) && is_int(min, 1) && !is_infinite(max) {
    return Some(call1("Hyperfactorial", max.clone()));
  }
  if !is_constant_wrt(&base, var) {
    return None;
  }
  let sum = eval(&call(
    "Sum",
    vec![
      e,
      Expr::List(vec![id_expr(var), min.clone(), max.clone()].into()),
    ],
  ))?;
  if crate::functions::math_ast::expr_contains_head(&sum, "Sum") {
    return None;
  }
  let sum = if try_eval_to_f64(min).is_some() {
    sum
  } else {
    by("Together", by("Expand", sum)?)?
  };
  eval(&pow(base, sum))
}

/// `Product[c (a k + b)^p, {k, m, n}]` from a symbolic `m`.
fn monomial_product(
  f: &Expr,
  var: &str,
  min: &Expr,
  max: &Expr,
) -> Option<Expr> {
  if try_eval_to_f64(min).is_some() {
    return None;
  }
  let count = eval(&minus2(plus2(int(1), max.clone()), min.clone()))?;
  let mut scale = Vec::new();
  let mut parts = Vec::new();
  for factor in collect_multiplicative_factors(f) {
    if is_constant_wrt(&factor, var) {
      scale.push(factor);
      continue;
    }
    let (base, e) = as_power(&factor).unwrap_or((factor.clone(), int(1)));
    let e = int(as_int(&e)?);
    let (a, b) = linear(&base, var)?;
    let first = eval(&plus2(min.clone(), eval(&div2(b, a.clone()))?))?;
    scale.push(pow(a, e.clone()));
    parts.push(pow(call("Pochhammer", vec![first, count.clone()]), e));
  }
  if parts.is_empty() {
    return None;
  }
  let scale = eval(&times(scale))?;
  if is_int(&scale, -1) {
    let exponent = eval(&minus2(count, int(1)))?;
    parts.push(pow(scale, exponent));
    return eval(&neg(eval(&times(parts))?));
  }
  parts.push(pow(scale, count));
  eval(&times(parts))
}

/// A rational function with linear factors, as a quotient of `Gamma`s.
fn gamma_product(f: &Expr, var: &str, min: &Expr, max: &Expr) -> Option<Expr> {
  let infinite = crate::functions::calculus_ast::is_infinity(max);
  if !infinite && as_int(min).is_none() {
    return monomial_product(f, var, min, max);
  }
  let mut min = as_int(min)?;
  let factored = by("Factor", by("Together", f.clone())?)?;
  let mut scale = Vec::new();
  let mut roots: Vec<(Expr, i128)> = Vec::new();
  for factor in collect_multiplicative_factors(&factored) {
    if is_constant_wrt(&factor, var) {
      scale.push(factor);
      continue;
    }
    let (base, e) = as_power(&factor).unwrap_or((factor.clone(), int(1)));
    let e = as_int(&e)?;
    if let Some((a, b)) = linear(&base, var) {
      scale.push(pow(a.clone(), int(e)));
      roots.push((eval(&div2(b, a))?, e));
      continue;
    }
    // k^2 + c^2
    let coefficients = polynomial(&base, var)?;
    let [b, zero, a] = coefficients.as_slice() else {
      return None;
    };
    if !infinite || !is_int(zero, 0) {
      return None;
    }
    let square = eval(&div2(b.clone(), a.clone()))?;
    let q = by(
      "PowerExpand$Inner",
      crate::functions::math_ast::make_sqrt(square),
    )?;
    let q = eval(&times2(q, id_expr("I")))?;
    scale.push(pow(a.clone(), int(e)));
    roots.push((eval(&neg(q.clone()))?, e));
    roots.push((q, e));
  }
  let scale = eval(&times(scale))?;
  if roots.is_empty() || roots.len() > MAX_POLES {
    return None;
  }
  for (shift, _) in &roots {
    if let Some((p, 1)) = expr_to_rational(shift)
      && min + p <= 0
    {
      return None;
    }
  }
  if infinite {
    return infinite_gamma_product(&scale, &roots, min);
  }
  // The product starts at 1; a term for 0 stands in front.
  let mut lead = int(1);
  if min == 0 {
    lead = eval(&substitute_index_variable(f, var, &int(0)))?;
    min = 1;
  }
  let count = eval(&minus2(plus2(int(1), max.clone()), int(min)))?;
  let symbolic = |e: &Expr| try_eval_to_f64(e).is_none();
  let any_symbolic = roots.iter().any(|(shift, _)| symbolic(shift));
  let parts = roots.iter().map(|(shift, e)| {
    let first = eval(&plus2(int(min), shift.clone()))?;
    let part = if symbolic(&first) {
      call("Pochhammer", vec![first, count.clone()])
    } else if any_symbolic && is_int(&first, 1) {
      call1("Factorial", count.clone())
    } else {
      // The index alone below the fraction line leaves a factorial.
      let top = if *e < 0 && roots.len() == 1 && is_int(shift, 0) {
        call1("Factorial", max.clone())
      } else {
        call1("Gamma", plus2(first.clone(), count.clone()))
      };
      div2(top, call1("Gamma", first))
    };
    eval(&pow(part, int(*e)))
  });
  let mut parts = parts.collect::<Option<Vec<Expr>>>()?;
  parts.push(lead);
  parts.push(pow(scale, count));
  eval(&times(parts))
}

fn infinite_gamma_product(
  scale: &Expr,
  roots: &[(Expr, i128)],
  min: i128,
) -> Option<Expr> {
  let degree: i128 = roots.iter().map(|(_, e)| e).sum();
  let shifts = by(
    "Together",
    plus(
      roots
        .iter()
        .map(|(shift, e)| times2(int(*e), shift.clone()))
        .collect(),
    ),
  )?;
  if !is_int(scale, 1) || degree != 0 || !is_int(&shifts, 0) {
    return None;
  }
  let mut parts = Vec::new();
  let mut rest: Vec<(Expr, i128)> = roots.to_vec();
  while let Some((shift, e)) = rest.pop() {
    let opposite = eval(&neg(shift.clone()))?;
    let paired = rest
      .iter()
      .any(|(other, o)| *o == e && same(other, &opposite))
      && expr_to_rational(&shift).is_none_or(|(_, d)| d > 1);
    if paired || try_eval_to_f64(&shift).is_none() {
      // Γ(1 + x) Γ(1 - x) = Pi x/Sin[Pi x]
      let partner = rest
        .iter()
        .position(|(other, o)| *o == e && same(other, &opposite))?;
      let (other, _) = rest.remove(partner);
      let positive = crate::syntax::expr_to_string(&shift).len()
        <= crate::syntax::expr_to_string(&other).len();
      let x = if positive { shift } else { other };
      let x = match expr_to_rational(&x) {
        Some((p, q)) => ratio(p.abs(), q),
        None => x,
      };
      let turn = eval(&times2(const_expr("Pi"), x.clone()))?;
      parts.push(pow(div2(call1("Sin", turn.clone()), turn), int(e)));
      for k in 1..min {
        let factor = minus2(int(1), div2(pow(x.clone(), int(2)), int(k * k)));
        parts.push(pow(factor, int(-e)));
        parts.push(pow(int(k * k), int(-e)));
      }
      continue;
    }
    let at = eval(&plus2(int(min), shift))?;
    parts.push(pow(call1("Gamma", at), int(-e)));
  }
  eval(&times(parts))
}
