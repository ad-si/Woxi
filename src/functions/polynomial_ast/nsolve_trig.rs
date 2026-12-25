//! `NSolve` for sums of sines and cosines with different phases or
//! frequencies, such as `2 Cos[2 (t + 0.3)] + Sin[t - 1] == 0.5`.
//!
//! With `z = E^(I w t)` such an equation is a polynomial in `z`, whose roots
//! give all solutions of one period.

use super::solve::{
  complex_number_expr, dense_numeric_coefficients, durand_kerner_complex_roots,
  try_extract_complex_f64,
};
use super::*;
use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::complex64::Complex64;
use crate::functions::math_ast::contains_inexact_real;

/// The highest degree of the polynomial in `z` that is solved.
const MAX_DEGREE: i64 = 64;
/// The largest power of a sum that is multiplied out.
const MAX_POWER: i128 = 16;
/// The most exponential terms an equation may expand to.
const MAX_TERMS: usize = 256;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// A sum of `c E^(I f t)`, as its pairs `(f, c)` with distinct `f`.
#[derive(Clone)]
struct ExponentialSum(Vec<(f64, Complex64)>);

fn same_frequency(a: f64, b: f64) -> bool {
  (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs()))
}

impl ExponentialSum {
  fn constant(c: Complex64) -> Self {
    Self(vec![(0.0, c)])
  }

  fn add_term(&mut self, frequency: f64, c: Complex64) {
    match self
      .0
      .iter_mut()
      .find(|(f, _)| same_frequency(*f, frequency))
    {
      Some((_, sum)) => *sum += c,
      None => self.0.push((frequency, c)),
    }
  }

  fn plus(mut self, other: &Self) -> Self {
    for &(f, c) in &other.0 {
      self.add_term(f, c);
    }
    self
  }

  fn times(&self, other: &Self) -> Option<Self> {
    let mut product = Self(Vec::new());
    for &(f, a) in &self.0 {
      for &(g, b) in &other.0 {
        product.add_term(f + g, a * b);
      }
    }
    (product.0.len() <= MAX_TERMS).then_some(product)
  }

  /// `expr` as a sum of exponentials in `var`. `None` when it depends on
  /// `var` other than by sines and cosines of real multiples of it.
  fn of(expr: &Expr, var: &str) -> Option<Self> {
    if is_constant_wrt(expr, var) {
      let (re, im) = try_extract_complex_f64(expr)?;
      return Some(Self::constant(Complex64::new(re, im)));
    }
    let negated = |e: &Expr| {
      Self::of(e, var)?.times(&Self::constant(Complex64::new(-1.0, 0.0)))
    };
    match expr {
      Expr::UnaryOp {
        op: UnaryOperator::Minus,
        operand,
      } => negated(operand),
      Expr::BinaryOp { op, left, right } => match op {
        BinaryOperator::Plus => {
          Some(Self::of(left, var)?.plus(&Self::of(right, var)?))
        }
        BinaryOperator::Minus => {
          Some(Self::of(left, var)?.plus(&negated(right)?))
        }
        BinaryOperator::Times => {
          Self::of(left, var)?.times(&Self::of(right, var)?)
        }
        BinaryOperator::Divide => {
          let (re, im) = is_constant_wrt(right, var)
            .then(|| try_extract_complex_f64(right))
            .flatten()?;
          let inverse = Complex64::new(1.0, 0.0) / Complex64::new(re, im);
          Self::of(left, var)?.times(&Self::constant(inverse))
        }
        BinaryOperator::Power => Self::power(left, right, var),
        _ => None,
      },
      Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
        ("Plus", terms) => terms.iter().try_fold(Self(Vec::new()), |sum, t| {
          Some(sum.plus(&Self::of(t, var)?))
        }),
        ("Times", factors) => factors
          .iter()
          .try_fold(Self::constant(Complex64::new(1.0, 0.0)), |product, f| {
            product.times(&Self::of(f, var)?)
          }),
        ("Power", [base, exponent]) => Self::power(base, exponent, var),
        ("Cos" | "Sin", [argument]) => Self::wave(name == "Sin", argument, var),
        _ => None,
      },
      _ => None,
    }
  }

  fn power(base: &Expr, exponent: &Expr, var: &str) -> Option<Self> {
    let n = match exponent {
      Expr::Integer(n) => *n,
      Expr::Real(r) if r.fract() == 0.0 && r.abs() <= MAX_POWER as f64 => {
        *r as i128
      }
      _ => return None,
    };
    if !(1..=MAX_POWER).contains(&n) {
      return None;
    }
    let base = Self::of(base, var)?;
    (1..n).try_fold(base.clone(), |power, _| power.times(&base))
  }

  /// `Cos[f t + phase]` or `Sin[f t + phase]` by Euler's formula.
  fn wave(sine: bool, argument: &Expr, var: &str) -> Option<Self> {
    let linear =
      dense_numeric_coefficients(&expand_and_combine(argument), var)?;
    let &[(re, im), (frequency, 0.0)] = linear.as_slice() else {
      return None;
    };
    // E^(I phase) and E^(-I phase) for a phase that may be complex.
    let exponential = |sign: f64| {
      let modulus = (-sign * im).exp();
      let angle = sign * re;
      Complex64::new(modulus * angle.cos(), modulus * angle.sin())
    };
    let (forward, backward) = if sine {
      (Complex64::new(0.0, -0.5), Complex64::new(0.0, 0.5))
    } else {
      (Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0))
    };
    let mut sum = Self(Vec::new());
    sum.add_term(frequency, forward * exponential(1.0));
    sum.add_term(-frequency, backward * exponential(-1.0));
    Some(sum)
  }

  /// The largest frequency that all others are whole multiples of, out of
  /// `1`, its simple fractions and the smallest one that occurs.
  fn base_frequency(&self) -> Option<f64> {
    let divides = |base: f64| {
      self.0.iter().all(|(f, _)| {
        let n = f / base;
        n.abs() <= MAX_DEGREE as f64 && same_frequency(n, n.round())
      })
    };
    let smallest = self
      .0
      .iter()
      .map(|(f, _)| f.abs())
      .filter(|f| *f > 0.0)
      .fold(f64::INFINITY, f64::min);
    (1..=12)
      .map(|d| 1.0 / f64::from(d))
      .chain([smallest])
      .find(|&base| base.is_finite() && divides(base))
  }

  /// The value and the derivative at `t`, and the size of the terms.
  fn at(&self, t: Complex64) -> (Complex64, Complex64, f64) {
    let (mut value, mut slope, mut size) = (ZERO, ZERO, 0.0);
    for &(f, c) in &self.0 {
      let modulus = (-f * t.im).exp();
      let angle = f * t.re;
      let term =
        c * Complex64::new(modulus * angle.cos(), modulus * angle.sin());
      value += term;
      slope += term * Complex64::new(0.0, f);
      size += term.abs();
    }
    (value, slope, size)
  }

  /// The solutions of `sum == 0` whose real part lies in the period
  /// `(-Pi/w, Pi/w]` around 0, `w` being the base frequency.
  fn roots(mut self) -> Option<Vec<Complex64>> {
    // Terms that only survived by rounding (`Cos[t]^2 + Sin[t]^2`) go.
    let largest = self.0.iter().map(|(_, c)| c.abs()).fold(0.0, f64::max);
    if !largest.is_finite() {
      return None;
    }
    self.0.retain(|(_, c)| c.abs() > 1e-14 * largest);
    let base = self.base_frequency()?;
    let degree = |f: f64| (f / base).round() as i64;
    let lowest = self.0.iter().map(|&(f, _)| degree(f)).min()?;
    let highest = self.0.iter().map(|&(f, _)| degree(f)).max()?;
    if !(1..=MAX_DEGREE).contains(&(highest - lowest)) {
      return None;
    }
    let mut coefficients = vec![(0.0, 0.0); (highest - lowest) as usize + 1];
    for &(f, c) in &self.0 {
      coefficients[(degree(f) - lowest) as usize] = (c.re, c.im);
    }
    let half_period = std::f64::consts::PI / base;
    let mut roots: Vec<Complex64> = Vec::new();
    for (re, im) in durand_kerner_complex_roots(&coefficients) {
      // t = -I Log[z] / w
      let mut t =
        Complex64::new(im.atan2(re) / base, -re.hypot(im).ln() / base);
      for _ in 0..4 {
        let (value, slope, size) = self.at(t);
        let step = value / slope;
        // At a multiple root the slope vanishes too.
        if slope.abs() <= 1e-6 * size || !step.is_finite() {
          break;
        }
        t -= step;
      }
      if !t.is_finite() {
        return None;
      }
      // Rounding leaves a real solution (a double one more so) slightly off
      // the real axis.
      if t.im.abs() <= 1e-6 * half_period {
        let real = Complex64::new(t.re, 0.0);
        let (value, _, size) = self.at(real);
        if value.abs() <= 1e-12 * size {
          t = real;
        }
      }
      if t.re.abs() <= 1e-16 * half_period {
        t.re = 0.0;
      }
      if t.re <= -half_period * (1.0 - 1e-12) {
        t.re += 2.0 * half_period;
      }
      if !roots.iter().any(|r| (*r - t).abs() <= 1e-6 * half_period) {
        roots.push(t);
      }
    }
    Some(roots)
  }
}

/// The solutions of `NSolve[lhs == rhs, t]` (optionally over the `Reals`)
/// in the period around 0 when, with machine numbers in it, the equation is
/// polynomial in sines and cosines of commensurable linear arguments.
pub(super) fn nsolve_trig_sum(args: &[Expr]) -> Option<Expr> {
  let reals = match args.get(2) {
    None => false,
    Some(Expr::Identifier(d) | Expr::Constant(d)) if d == "Reals" => true,
    Some(_) => return None,
  };
  let single = |e: &Expr| match e {
    Expr::List(items) if items.len() == 1 => items[0].clone(),
    other => other.clone(),
  };
  let var = single(args.get(1)?);
  let Expr::Identifier(name) = &var else {
    return None;
  };
  let equation = single(&args[0]);
  if !contains_inexact_real(&equation) {
    return None;
  }
  let (lhs, rhs, super::reduce::CompOp::Equal) =
    super::reduce::extract_comparison(&equation)?
  else {
    return None;
  };
  let roots = ExponentialSum::of(&minus2(lhs, rhs), name)?.roots()?;
  Some(Expr::List(
    roots
      .into_iter()
      .filter(|t| !reals || t.im == 0.0)
      .map(|t| {
        let value = complex_number_expr(t.re, t.im);
        Expr::List(vec![rule_expr(var.clone(), value)].into())
      })
      .collect(),
  ))
}
