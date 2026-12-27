//! Initial value problems at a numeric `WorkingPrecision`.
//!
//! The system is integrated with Taylor steps in arbitrary-precision
//! arithmetic: its right-hand side is compiled into a tape of operations
//! whose Taylor coefficients follow from each other by recurrence, so one
//! pass over the tape gives the solution's own coefficients to any order.
//! A step is as long as the last coefficients say the truncated series
//! stays within the working precision, and the solution keeps enough
//! derivatives at every step for its interpolation to be as accurate.
//!
//! A system whose right-hand side is not made of analytic elementary
//! functions (a `Piecewise`, an `Abs`, a black box) is left to the machine
//! integrators.

use super::*;
use crate::functions::math_ast::bigfloat_fast::FastTranscendental;
use crate::functions::math_ast::numerical::{
  bigfloat_from_f64, expr_to_bigfloat, nominal_bits, with_astro_consts,
};
use crate::functions::math_ast::{
  bigfloat_to_f64_approx, bigfloat_to_string, wl_fraction_digits,
};
use astro_float::{BigFloat, Consts, RoundingMode};
use std::collections::HashMap;

const RM: RoundingMode = RoundingMode::ToEven;

/// Steps a solution may take before it is given up (it then runs into a
/// singularity, or is stiff).
const MAX_TAYLOR_STEPS: usize = 20_000;

/// Working precisions beyond this are left to the machine integrators.
const MAX_WORKING_PRECISION: f64 = 5_000.0;

/// The largest coupled system whose highest derivatives are solved for
/// symbolically.
const MAX_COUPLED_UNKNOWNS: usize = 6;

/// An initial value problem over placeholder variables.
pub(super) struct Problem<'a> {
  /// `lhs - rhs` of every equation, in the placeholders.
  pub(super) residuals: &'a [Expr],
  /// The name of the independent variable.
  pub(super) x_name: &'a str,
  /// The placeholders of the state, function by function, `f, f', …`.
  pub(super) state: &'a [String],
  /// The placeholders of each function's highest derivative.
  pub(super) highest: &'a [String],
  /// The order of each function.
  pub(super) orders: &'a [usize],
  /// The initial value of each state placeholder.
  pub(super) initial: Vec<Expr>,
  /// The initial point and the ends of the domain, `lo <= x0 <= hi`.
  pub(super) x0: Expr,
  pub(super) lo: Expr,
  pub(super) hi: Expr,
}

/// The solution: the ends of its domain and, for each function, its
/// `{{x}, f, f', …}` rows.
pub(super) struct Solution {
  pub(super) lo: Expr,
  pub(super) hi: Expr,
  pub(super) rows: Vec<Expr>,
}

/// The value a [`Op::Chain`] starts from.
#[derive(Clone, Copy)]
enum Start {
  Exp,
  Log,
  Sin,
  Cos,
  Sinh,
  Cosh,
  ArcTan,
  ArcSin,
  ArcSinh,
}

/// One operation on Taylor series; operands are indices into the tape.
enum Op {
  Const(BigFloat),
  Time,
  State(usize),
  Add(usize, usize),
  Mul(usize, usize),
  Div(usize, usize),
  /// `a^r` for a constant `r` that is not an integer.
  Pow(usize, BigFloat),
  /// `F(a)` with `F'(a)` the series `slope` (negated if `negate`). The
  /// recurrence only reads lower coefficients of `slope`, which may be the
  /// operation itself (`Exp`) or one that reads this one back (`Sin` and
  /// `Cos`).
  Chain {
    arg: usize,
    slope: usize,
    negate: bool,
    start: Start,
  },
}

/// Compiles expressions in the placeholders into a tape.
struct Tape<'a> {
  ops: Vec<Op>,
  known: HashMap<String, usize>,
  x_name: &'a str,
  state: &'a [String],
  bits: usize,
}

impl Tape<'_> {
  fn push(&mut self, op: Op) -> usize {
    self.ops.push(op);
    self.ops.len() - 1
  }

  fn int(&mut self, n: i32) -> usize {
    let value = BigFloat::from_i32(n, self.bits);
    self.push(Op::Const(value))
  }

  fn compile(&mut self, e: &Expr, cc: &mut Consts) -> Option<usize> {
    let key = expr_to_string(e);
    if let Some(&known) = self.known.get(&key) {
      return Some(known);
    }
    let index = self.compile_new(e, cc)?;
    self.known.insert(key, index);
    Some(index)
  }

  fn compile_new(&mut self, e: &Expr, cc: &mut Consts) -> Option<usize> {
    let varies = mentions_symbol(e, self.x_name)
      || self.state.iter().any(|s| mentions_symbol(e, s));
    if !varies {
      let value = expr_to_bigfloat(e, self.bits, RM, cc).ok()?;
      if value.is_nan() || value.is_inf() {
        return None;
      }
      return Some(self.push(Op::Const(value)));
    }
    match e {
      Expr::Identifier(name) if name == self.x_name => {
        Some(self.push(Op::Time))
      }
      Expr::Identifier(name) => {
        let i = self.state.iter().position(|s| s == name)?;
        Some(self.push(Op::State(i)))
      }
      Expr::UnaryOp {
        op: crate::syntax::UnaryOperator::Minus,
        operand,
      } => {
        let a = self.compile(operand, cc)?;
        let minus_one = self.int(-1);
        Some(self.push(Op::Mul(minus_one, a)))
      }
      Expr::BinaryOp { op, left, right } => {
        use crate::syntax::BinaryOperator as B;
        if matches!(op, B::Power) {
          return self.power(left, right, cc);
        }
        let (a, b) = (self.compile(left, cc)?, self.compile(right, cc)?);
        match op {
          B::Plus => Some(self.push(Op::Add(a, b))),
          B::Minus => {
            let minus_one = self.int(-1);
            let b = self.push(Op::Mul(minus_one, b));
            Some(self.push(Op::Add(a, b)))
          }
          B::Times => Some(self.push(Op::Mul(a, b))),
          B::Divide => Some(self.push(Op::Div(a, b))),
          _ => None,
        }
      }
      Expr::FunctionCall { name, args } => match (name.as_str(), &args[..]) {
        ("Plus" | "Times", [first, rest @ ..]) => {
          let mut acc = self.compile(first, cc)?;
          for a in rest {
            let b = self.compile(a, cc)?;
            acc = self.push(if name == "Plus" {
              Op::Add(acc, b)
            } else {
              Op::Mul(acc, b)
            });
          }
          Some(acc)
        }
        ("Power", [base, exponent]) => self.power(base, exponent, cc),
        ("Sqrt", [a]) => self.power(a, &make_rational(1, 2), cc),
        (_, [a]) => {
          let a = self.compile(a, cc)?;
          self.elementary(name, a)
        }
        _ => None,
      },
      _ => None,
    }
  }

  fn power(
    &mut self,
    base: &Expr,
    exponent: &Expr,
    cc: &mut Consts,
  ) -> Option<usize> {
    if let Expr::Integer(n) = exponent {
      let n = i64::try_from(*n).ok().filter(|n| n.abs() <= 1000)?;
      let a = self.compile(base, cc)?;
      // Repeated squaring.
      let mut result: Option<usize> = None;
      let mut square = a;
      let mut k = n.unsigned_abs();
      while k > 0 {
        if k & 1 == 1 {
          result = Some(match result {
            Some(r) => self.push(Op::Mul(r, square)),
            None => square,
          });
        }
        k >>= 1;
        if k > 0 {
          square = self.push(Op::Mul(square, square));
        }
      }
      let result = match result {
        Some(r) => r,
        None => self.int(1),
      };
      if n < 0 {
        let one = self.int(1);
        return Some(self.push(Op::Div(one, result)));
      }
      return Some(result);
    }
    if matches!(base, Expr::Constant(c) | Expr::Identifier(c) if c == "E") {
      let a = self.compile(exponent, cc)?;
      return self.elementary("Exp", a);
    }
    let a = self.compile(base, cc)?;
    let r = self.compile(exponent, cc)?;
    if let Op::Const(r) = &self.ops[r] {
      let r = r.clone();
      return Some(self.push(Op::Pow(a, r)));
    }
    let log = self.elementary("Log", a)?;
    let product = self.push(Op::Mul(r, log));
    self.elementary("Exp", product)
  }

  /// `1 + sign a^2`.
  fn one_plus_square(&mut self, a: usize, sign: i32) -> usize {
    let one = self.int(1);
    let sign = self.int(sign);
    let square = self.push(Op::Mul(a, a));
    let square = self.push(Op::Mul(sign, square));
    self.push(Op::Add(one, square))
  }

  fn elementary(&mut self, name: &str, a: usize) -> Option<usize> {
    let next = self.ops.len();
    let chain = |slope, negate, start| Op::Chain {
      arg: a,
      slope,
      negate,
      start,
    };
    // A function and the one its derivative is, each the other's slope.
    let mut pair = |first: Start, second: Start, negate: bool| {
      self.push(chain(next + 1, false, first));
      self.push(chain(next, negate, second));
      (next, next + 1)
    };
    Some(match name {
      "Exp" => self.push(chain(next, false, Start::Exp)),
      "Sin" => pair(Start::Sin, Start::Cos, true).0,
      "Cos" => pair(Start::Sin, Start::Cos, true).1,
      "Sinh" => pair(Start::Sinh, Start::Cosh, false).0,
      "Cosh" => pair(Start::Sinh, Start::Cosh, false).1,
      "Tan" | "Cot" | "Sec" | "Csc" => {
        let (sin, cos) = pair(Start::Sin, Start::Cos, true);
        self.trig_ratio(name, sin, cos)
      }
      "Tanh" | "Coth" | "Sech" | "Csch" => {
        let (sinh, cosh) = pair(Start::Sinh, Start::Cosh, false);
        let circular = match name {
          "Tanh" => "Tan",
          "Coth" => "Cot",
          "Sech" => "Sec",
          _ => "Csc",
        };
        self.trig_ratio(circular, sinh, cosh)
      }
      "Log" => {
        let one = self.int(1);
        let slope = self.push(Op::Div(one, a));
        self.push(chain(slope, false, Start::Log))
      }
      "ArcTan" => {
        let one = self.int(1);
        let square = self.one_plus_square(a, 1);
        let slope = self.push(Op::Div(one, square));
        self.push(chain(slope, false, Start::ArcTan))
      }
      "ArcSin" | "ArcSinh" => {
        let hyperbolic = name == "ArcSinh";
        let square = self.one_plus_square(a, if hyperbolic { 1 } else { -1 });
        let slope =
          self.push(Op::Pow(square, BigFloat::from_f64(-0.5, self.bits)));
        let start = if hyperbolic {
          Start::ArcSinh
        } else {
          Start::ArcSin
        };
        self.push(chain(slope, false, start))
      }
      _ => return None,
    })
  }

  fn trig_ratio(&mut self, name: &str, sin: usize, cos: usize) -> usize {
    match name {
      "Tan" => self.push(Op::Div(sin, cos)),
      "Cot" => self.push(Op::Div(cos, sin)),
      _ => {
        let one = self.int(1);
        self.push(Op::Div(one, if name == "Sec" { cos } else { sin }))
      }
    }
  }
}

/// Where a state component's derivative comes from.
enum Derivative {
  State(usize),
  Tape(usize),
}

struct System {
  ops: Vec<Op>,
  derivatives: Vec<Derivative>,
  bits: usize,
}

impl System {
  /// The Taylor coefficients `y^(k)(x)/k!`, `k <= order`, of every state
  /// component of the solution through `y` at `x`; `None` where the
  /// right-hand side is singular or not real.
  fn taylor(
    &self,
    x: &BigFloat,
    y: &[BigFloat],
    order: usize,
    cc: &mut Consts,
  ) -> Option<Vec<Vec<BigFloat>>> {
    let w = self.bits;
    let zero = BigFloat::from_i32(0, w);
    let int = |k: usize| BigFloat::from_u64(k as u64, w);
    let mut states: Vec<Vec<BigFloat>> =
      y.iter().map(|v| vec![v.clone()]).collect();
    let mut tape: Vec<Vec<BigFloat>> =
      vec![Vec::with_capacity(order); self.ops.len()];
    for k in 0..order {
      for i in 0..self.ops.len() {
        let value = match &self.ops[i] {
          Op::Const(c) if k == 0 => c.clone(),
          Op::Const(_) => zero.clone(),
          Op::Time => match k {
            0 => x.clone(),
            1 => int(1),
            _ => zero.clone(),
          },
          Op::State(s) => states[*s][k].clone(),
          Op::Add(a, b) => tape[*a][k].add(&tape[*b][k], w, RM),
          Op::Mul(a, b) => {
            // A constant factor leaves one product.
            if let Op::Const(c) = &self.ops[*a] {
              c.mul(&tape[*b][k], w, RM)
            } else if let Op::Const(c) = &self.ops[*b] {
              c.mul(&tape[*a][k], w, RM)
            } else {
              let (a, b) = (&tape[*a], &tape[*b]);
              (0..=k).fold(zero.clone(), |sum, j| {
                sum.add(&a[j].mul(&b[k - j], w, RM), w, RM)
              })
            }
          }
          Op::Div(a, b) => {
            if tape[*b][0].is_zero() {
              return None;
            }
            let (b, q) = (&tape[*b], &tape[i]);
            (1..=k)
              .fold(tape[*a][k].clone(), |rest, j| {
                rest.sub(&b[j].mul(&q[k - j], w, RM), w, RM)
              })
              .div(&b[0], w, RM)
          }
          Op::Pow(a, r) => {
            let a = &tape[*a];
            if !a[0].is_positive() || a[0].is_zero() {
              return None;
            }
            if k == 0 {
              a[0].ln_fast(w, RM, cc).mul(r, w, RM).exp_fast(w, RM, cc)
            } else {
              let p = &tape[i];
              (0..k)
                .fold(zero.clone(), |sum, j| {
                  let weight = r.mul(&int(k - j), w, RM).sub(&int(j), w, RM);
                  let term = weight.mul(&a[k - j], w, RM).mul(&p[j], w, RM);
                  sum.add(&term, w, RM)
                })
                .div(&int(k).mul(&a[0], w, RM), w, RM)
            }
          }
          Op::Chain {
            arg,
            slope,
            negate,
            start,
          } => {
            let a = &tape[*arg];
            if k == 0 {
              start_value(*start, &a[0], w, cc)
            } else {
              let g = &tape[*slope];
              let sum = (1..=k).fold(zero.clone(), |sum, j| {
                let term = int(j).mul(&a[j], w, RM).mul(&g[k - j], w, RM);
                sum.add(&term, w, RM)
              });
              let value = sum.div(&int(k), w, RM);
              if *negate { value.neg() } else { value }
            }
          }
        };
        if value.is_nan() || value.is_inf() {
          return None;
        }
        tape[i].push(value);
      }
      let next: Vec<BigFloat> = self
        .derivatives
        .iter()
        .map(|d| {
          let rate = match d {
            Derivative::State(s) => &states[*s][k],
            Derivative::Tape(i) => &tape[*i][k],
          };
          rate.div(&int(k + 1), w, RM)
        })
        .collect();
      for (s, value) in states.iter_mut().zip(next) {
        s.push(value);
      }
    }
    Some(states)
  }
}

fn start_value(
  start: Start,
  a: &BigFloat,
  w: usize,
  cc: &mut Consts,
) -> BigFloat {
  match start {
    Start::Exp => a.exp_fast(w, RM, cc),
    Start::Log if a.is_zero() || a.is_negative() => BigFloat::nan(None),
    Start::Log => a.ln_fast(w, RM, cc),
    Start::Sin => a.sin(w, RM, cc),
    Start::Cos => a.cos(w, RM, cc),
    Start::Sinh => a.sinh(w, RM, cc),
    Start::Cosh => a.cosh(w, RM, cc),
    Start::ArcTan => a.atan(w, RM, cc),
    Start::ArcSin => a.asin(w, RM, cc),
    Start::ArcSinh => a.asinh(w, RM, cc),
  }
}

/// `log2 |v|`, or `None` for zero.
fn log2(v: &BigFloat) -> Option<f64> {
  if v.is_zero() {
    return None;
  }
  let exponent = v.exponent()?;
  let mut mantissa = v.abs();
  mantissa.set_exponent(0);
  Some(f64::from(exponent) + bigfloat_to_f64_approx(&mantissa)?.log2())
}

/// `log2` of the step after which the last terms of every component's
/// series fall below `2^-digits_bits` of the component's size over that
/// step; `None` when they are all zero (the series ends).
fn log2_step(coeffs: &[Vec<BigFloat>], accuracy_bits: f64) -> Option<f64> {
  let logs: Vec<Vec<Option<f64>>> = coeffs
    .iter()
    .map(|c| c.iter().map(log2).collect())
    .collect();
  let order = coeffs[0].len() - 1;
  // The last terms: more than two, since a series may have only every
  // third or fourth coefficient.
  let tail = order.saturating_sub(9).max(1)..=order;
  let step_for = |sizes: &[f64]| {
    logs
      .iter()
      .zip(sizes)
      .flat_map(|(c, size)| {
        tail.clone().filter_map(move |j| {
          c[j].map(|cj| (size - accuracy_bits - cj) / j as f64)
        })
      })
      .fold(f64::INFINITY, f64::min)
  };
  // The size of a component over a step depends on the step: a component
  // starting at zero grows to what its first terms make of it.
  let size_over = |h: f64| -> Vec<f64> {
    logs
      .iter()
      .map(|c| {
        c.iter()
          .take(order / 2)
          .enumerate()
          .filter_map(|(k, v)| v.map(|v| v + k as f64 * h))
          .fold(f64::NEG_INFINITY, f64::max)
      })
      .map(|size| if size.is_finite() { size } else { 0.0 })
      .collect()
  };
  // From the components' values alone, where those are not zero.
  let first: Vec<f64> = logs
    .iter()
    .map(|c| c.iter().flatten().next().copied().unwrap_or(0.0))
    .collect();
  let mut h = step_for(&first);
  if !h.is_finite() {
    return None;
  }
  for _ in 0..4 {
    // Never past the first guess's scale by more than the sizes grow; the
    // smaller of two iterates keeps the estimate on the safe side.
    h = step_for(&size_over(h)).min(h + 1.0);
  }
  Some(h)
}

/// The series with coefficients `c` at `h`.
fn horner(c: &[BigFloat], h: &BigFloat, w: usize) -> BigFloat {
  c.iter().rev().fold(BigFloat::from_i32(0, w), |acc, v| {
    acc.mul(h, w, RM).add(v, w, RM)
  })
}

/// A number of the solution at the working precision; an exact zero stays
/// exact, as in wolframscript.
fn number(v: &BigFloat, precision: f64, cc: &mut Consts) -> Option<Expr> {
  if v.is_zero() {
    return Some(Expr::Integer(0));
  }
  let digits = wl_fraction_digits(v, precision);
  bigfloat_to_string(v, Some(digits), RM, cc)
    .ok()
    .map(|s| Expr::BigFloat(s, precision))
}

/// The right-hand side of each function's highest derivative.
fn explicit_right_hand_sides(problem: &Problem) -> Option<Vec<Expr>> {
  let n = problem.highest.len();
  let ev = |e: Expr| crate::evaluator::evaluate_expr_to_expr(&e).ok();
  let mentions_highest =
    |e: &Expr| problem.highest.iter().any(|h| mentions_symbol(e, h));
  // Each residual is Σ_j m[i][j] h_j + rest[i].
  let mut matrix: Vec<Vec<Expr>> = Vec::with_capacity(n);
  let mut rest: Vec<Expr> = Vec::with_capacity(n);
  for residual in problem.residuals {
    let mut row = Vec::with_capacity(n);
    for h in problem.highest {
      let slope = if mentions_symbol(residual, h) {
        ev(differentiate_expr(residual, h).ok()?)?
      } else {
        Expr::Integer(0)
      };
      if mentions_highest(&slope) {
        return None;
      }
      row.push(slope);
    }
    let constant = problem.highest.iter().fold(residual.clone(), |e, h| {
      crate::syntax::substitute_variable(&e, h, &Expr::Integer(0))
    });
    matrix.push(row);
    rest.push(ev(neg(constant))?);
  }
  let is_zero = |e: &Expr| matches!(e, Expr::Integer(0));
  // Usually each equation holds a single highest derivative.
  let mut solved: Vec<Option<Expr>> = vec![None; n];
  for (row, value) in matrix.iter().zip(&rest) {
    let mut entries = row.iter().enumerate().filter(|(_, e)| !is_zero(e));
    if let (Some((j, slope)), None) = (entries.next(), entries.next())
      && solved[j].is_none()
    {
      solved[j] = Some(ev(div2(value.clone(), slope.clone()))?);
    }
  }
  if let Some(all) = solved.into_iter().collect::<Option<Vec<_>>>() {
    return Some(all);
  }
  if n > MAX_COUPLED_UNKNOWNS {
    return None;
  }
  let solution = crate::evaluator::evaluate_function_call_ast(
    "LinearSolve",
    &[
      Expr::List(matrix.into_iter().map(|r| Expr::List(r.into())).collect()),
      Expr::List(rest.into()),
    ],
  )
  .ok()?;
  match &solution {
    Expr::List(items) if items.len() == n => Some(items.to_vec()),
    _ => None,
  }
}

/// Solve `problem` to `precision` digits; `None` when it is not of a kind
/// this integrator takes, or runs into a singularity.
pub(super) fn solve(problem: &Problem, precision: f64) -> Option<Solution> {
  if !(1.0..=MAX_WORKING_PRECISION).contains(&precision) {
    return None;
  }
  let right_hand_sides = explicit_right_hand_sides(problem)?;
  with_astro_consts(|cc| {
    solve_explicit(problem, &right_hand_sides, precision, cc)
  })
  .ok()
  .flatten()
}

fn solve_explicit(
  problem: &Problem,
  right_hand_sides: &[Expr],
  precision: f64,
  cc: &mut Consts,
) -> Option<Solution> {
  let accuracy_bits = (precision + 3.0) * std::f64::consts::LOG2_10;
  // The cost of a step grows with the square of the order, its length
  // with the accuracy asked of each term: about 1.15 digits a term is best.
  let order = 2 * ((1.15 * precision / 2.0).ceil() as usize + 4);
  let bits = nominal_bits(precision.ceil() as usize) + 64 + order;

  let mut tape = Tape {
    ops: Vec::new(),
    known: HashMap::new(),
    x_name: problem.x_name,
    state: problem.state,
    bits,
  };
  let mut derivatives = Vec::with_capacity(problem.state.len());
  for (rhs, &function_order) in right_hand_sides.iter().zip(problem.orders) {
    for _ in 1..function_order {
      derivatives.push(Derivative::State(derivatives.len() + 1));
    }
    derivatives.push(Derivative::Tape(tape.compile(rhs, cc)?));
  }
  let system = System {
    ops: tape.ops,
    derivatives,
    bits,
  };

  let mut value = |e: &Expr| {
    expr_to_bigfloat(e, bits, RM, cc)
      .ok()
      .filter(|v| !v.is_nan() && !v.is_inf())
  };
  let y0: Vec<BigFloat> = problem
    .initial
    .iter()
    .map(&mut value)
    .collect::<Option<_>>()?;
  let (x0, lo, hi) = (
    value(&problem.x0)?,
    value(&problem.lo)?,
    value(&problem.hi)?,
  );
  if x0 < lo || x0 > hi || lo >= hi {
    return None;
  }

  // The accepted points, each with the Taylor coefficients there.
  type Points = Vec<(BigFloat, Vec<Vec<BigFloat>>)>;
  let mut leg = |end: &BigFloat| -> Option<Points> {
    let mut x = x0.clone();
    let mut y = y0.clone();
    let mut points: Points = Vec::new();
    let span = end.sub(&x0, bits, RM);
    let smallest = log2(&span).map_or(0.0, |s| s - 100.0);
    for _ in 0..MAX_TAYLOR_STEPS {
      if crate::evaluator::limit_reached() {
        return None;
      }
      let coeffs = system.taylor(&x, &y, order, cc)?;
      let remaining = end.sub(&x, bits, RM);
      let step = log2_step(&coeffs, accuracy_bits);
      points.push((x.clone(), coeffs));
      if remaining.is_zero() {
        return Some(points);
      }
      let left = log2(&remaining)?;
      let (h, next) = match step {
        Some(step) if step < smallest => return None,
        Some(step) if step < left => {
          // A step that leaves less than half of its length to go would be
          // followed by a tiny one: the two are split evenly instead.
          let h = if left - step < 1.0 {
            remaining.div(&BigFloat::from_i32(2, bits), bits, RM)
          } else {
            let size = power_of_two(step, bits);
            if remaining.is_negative() {
              size.neg()
            } else {
              size
            }
          };
          let next = x.add(&h, bits, RM);
          (h, next)
        }
        _ => (remaining, end.clone()),
      };
      let coeffs = &points.last()?.1;
      y = coeffs.iter().map(|c| horner(c, &h, bits)).collect();
      x = next;
    }
    None
  };
  let mut points = if x0 > lo { leg(&lo)? } else { Vec::new() };
  points.reverse();
  if x0 < hi {
    // The initial point is in both legs.
    points.pop();
    points.extend(leg(&hi)?);
  }

  // Both ends of an interval together give as many conditions as the
  // series has terms.
  let kept = order / 2;
  let mut rows: Vec<Vec<Expr>> =
    vec![Vec::with_capacity(points.len()); problem.orders.len()];
  for (x, coeffs) in &points {
    let mut component = 0;
    for (f, function_order) in problem.orders.iter().enumerate() {
      let mut row = Vec::with_capacity(kept + 1);
      row.push(Expr::List(vec![number(x, precision, cc)?].into()));
      let mut factorial = BigFloat::from_i32(1, bits);
      for (k, c) in coeffs[component].iter().take(kept).enumerate() {
        if k > 0 {
          let k = BigFloat::from_u64(k as u64, bits);
          factorial = factorial.mul(&k, bits, RM);
        }
        row.push(number(&c.mul(&factorial, bits, RM), precision, cc)?);
      }
      rows[f].push(Expr::List(row.into()));
      component += function_order;
    }
  }
  Some(Solution {
    lo: number(&lo, precision, cc)?,
    hi: number(&hi, precision, cc)?,
    rows: rows.into_iter().map(|r| Expr::List(r.into())).collect(),
  })
}

/// `2^e` to machine accuracy, for an `e` that may lie outside the machine
/// range.
fn power_of_two(e: f64, bits: usize) -> BigFloat {
  let whole = e.floor();
  let mut value = bigfloat_from_f64((e - whole).exp2(), bits);
  if let Some(exponent) = value.exponent() {
    value.set_exponent(exponent + whole as i32);
  }
  value
}
