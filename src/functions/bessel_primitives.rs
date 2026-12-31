//! Antiderivatives of powers times a Bessel function, `x^m B[n, k x]`, of
//! `x B[n, k x]^2`, and the integrals over finite intervals they give.
//!
//! The recurrences
//! `D[x^n B[n, k x], x] == ± k x^n B[n - 1, k x]` and
//! `D[x^-n B[n, k x], x] == ± k x^-n B[n + 1, k x]` close the integral when
//! `m - n` is odd and `m > n` or `m >= 1 - n`; the others are hypergeometric
//! functions, which `BesselJ` and `BesselI` have from their series.

use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::dsolve_tools::{ev, eval, is_zero};
use crate::functions::integrate_kernels::{Conditions, linear};
use crate::functions::math_ast::{
  extract_base_exponent, make_rational, try_eval_to_f64,
};
use crate::functions::polynomial_ast::collect_multiplicative_factors;
use crate::helpers::*;
use crate::syntax::{Expr, substitute_variable};

/// The most steps a recurrence is followed.
const MAX_STEPS: i128 = 40;

/// `constant x^power B[order, slope x]^exponent`.
struct Integrand {
  constant: Expr,
  power: Expr,
  head: String,
  order: Expr,
  slope: Expr,
  exponent: i128,
  x: Expr,
}

fn int(n: i128) -> Expr {
  Expr::Integer(n)
}

fn add(a: &Expr, b: &Expr) -> Expr {
  ev("Plus", vec![a.clone(), b.clone()])
}

fn as_integer(e: &Expr) -> Option<i128> {
  match e {
    Expr::Integer(n) => Some(*n),
    _ => None,
  }
}

impl Integrand {
  fn of(f: &Expr, var: &str) -> Option<Self> {
    let mut constant = Vec::new();
    let mut power = int(0);
    let mut bessel: Option<(String, Expr, Expr, i128)> = None;
    for factor in collect_multiplicative_factors(f) {
      if is_constant_wrt(&factor, var) {
        constant.push(factor);
        continue;
      }
      let (base, exponent) = extract_base_exponent(&factor);
      match &base {
        Expr::Identifier(x) if x == var && is_constant_wrt(&exponent, var) => {
          power = add(&power, &exponent);
        }
        Expr::FunctionCall { name, args }
          if matches!(
            name.as_str(),
            "BesselJ" | "BesselY" | "BesselI" | "BesselK"
          ) && args.len() == 2
            && bessel.is_none() =>
        {
          let Expr::Integer(exponent @ (1 | 2)) = exponent else {
            return None;
          };
          let (slope, offset) = linear(&args[1], var)?;
          if !is_zero(&offset) || !is_constant_wrt(&args[0], var) {
            return None;
          }
          bessel = Some((name.clone(), args[0].clone(), slope, exponent));
        }
        _ => return None,
      }
    }
    let (head, order, slope, exponent) = bessel?;
    Some(Self {
      constant: eval(&times(constant)),
      power,
      head,
      order,
      slope,
      exponent,
      x: id_expr(var),
    })
  }

  /// `B[order, slope x]`.
  fn bessel(&self, order: Expr) -> Expr {
    call(
      &self.head,
      vec![order, times2(self.slope.clone(), self.x.clone())],
    )
  }

  /// `BesselJ` and `BesselI` are entire functions times `x^n`.
  fn is_regular(&self) -> bool {
    matches!(self.head.as_str(), "BesselJ" | "BesselI")
  }

  /// `c x^m B[n, k x]/k^j`.
  fn term(&self, c: i128, m: Expr, n: Expr, j: i128) -> Expr {
    eval(&times(vec![
      int(c),
      pow2(self.x.clone(), m),
      self.bessel(n),
      pow2(self.slope.clone(), int(-j)),
    ]))
  }

  /// `m = 1 - n + 2 j`: down in the order to `x^(1-n) B[n, k x]`. The value
  /// at 0 of the function found is taken off for the regular ones.
  fn downward(&self) -> Option<Expr> {
    let steps = as_integer(&eval(&div2(
      plus2(add(&self.power, &self.order), int(-1)),
      int(2),
    )))
    .filter(|j| (0..=MAX_STEPS).contains(j))?;
    if steps > 0 && as_integer(&self.order).is_none_or(|n| n - steps < 1) {
      return None;
    }
    let sign = if self.head == "BesselI" { 1 } else { -1 };
    let mut c = sign;
    let mut parts = Vec::new();
    for j in 0..=steps {
      let m = add(&self.power, &int(-j));
      let n = add(&self.order, &int(-j - 1));
      parts.push(self.term(c, m, n, j + 1));
      // The next integral has the factor (m + n - 1)/k, less 2 each time.
      if j < steps {
        c = c.checked_mul(-sign * 2 * (steps - j))?;
      }
    }
    if !self.is_regular() {
      return Some(eval(&plus(parts)));
    }
    // x^(1-n) B[n - 1, k x] is (k/2)^(n-1)/Gamma[n] at 0.
    let last = add(&self.order, &int(-steps));
    let start = eval(&div2(
      times2(
        int(-c),
        pow2(div2(self.slope.clone(), int(2)), add(&last, &int(-1))),
      ),
      times2(
        call1("Gamma", last.clone()),
        pow2(self.slope.clone(), int(steps + 1)),
      ),
    ));
    if steps > 0 {
      parts.push(start);
      return Some(eval(&plus(parts)));
    }
    let unit = matches!(self.slope, Expr::Integer(1));
    match (as_integer(&self.order), sign) {
      (Some(1), _) if unit => Some(parts.remove(0)),
      (Some(1), _) => Some(eval(&div2(
        plus2(int(-sign), times2(int(sign), self.bessel(int(0)))),
        self.slope.clone(),
      ))),
      (Some(2), -1) => {
        parts.push(start);
        Some(ev("Together", vec![plus(parts)]))
      }
      (None, -1) if unit && try_eval_to_f64(&self.order).is_none() => {
        let n = &self.order;
        let down = eval(&minus2(int(1), n.clone()));
        Some(eval(&div2(
          times2(
            n.clone(),
            minus2(
              pow2(int(2), down.clone()),
              times(vec![
                pow2(self.x.clone(), down),
                self.bessel(add(n, &int(-1))),
                call1("Gamma", n.clone()),
              ]),
            ),
          ),
          call1("Gamma", add(n, &int(1))),
        )))
      }
      _ => {
        parts.push(start);
        Some(eval(&plus(parts)))
      }
    }
  }

  /// `m = n + 1 + 2 j`: up in the order to `x^(n+1) B[n, k x]`.
  fn upward(&self) -> Option<Expr> {
    let steps = as_integer(&eval(&div2(
      minus2(add(&self.power, &int(-1)), self.order.clone()),
      int(2),
    )))
    .filter(|j| (0..=MAX_STEPS).contains(j))?;
    if self.head == "BesselJ" && steps == 1 {
      let n = &self.order;
      return Some(eval(&neg(div2(
        times2(
          pow2(self.x.clone(), add(n, &int(2))),
          plus2(
            times(vec![int(-2), add(n, &int(1)), self.bessel(add(n, &int(2)))]),
            times(vec![
              self.slope.clone(),
              self.x.clone(),
              self.bessel(add(n, &int(3))),
            ]),
          ),
        ),
        pow2(self.slope.clone(), int(2)),
      ))));
    }
    let sign = if self.head == "BesselK" { -1 } else { 1 };
    let mut c = sign;
    let mut parts = Vec::new();
    for j in 0..=steps {
      let m = add(&self.power, &int(-j));
      let n = add(&self.order, &int(j + 1));
      parts.push(self.term(c, m, n, j + 1));
      if j < steps {
        c = c.checked_mul(-sign * 2 * (steps - j))?;
      }
    }
    Some(eval(&plus(parts)))
  }

  /// The argument `∓(k x)^2/4` of the hypergeometric functions.
  fn quarter_square(&self) -> Expr {
    let quarter = make_rational(if self.head == "BesselJ" { -1 } else { 1 }, 4);
    eval(&times(vec![
      quarter,
      pow2(self.slope.clone(), int(2)),
      pow2(self.x.clone(), int(2)),
    ]))
  }

  /// `x^(n+1) B[n, k x]` for `BesselJ` and `BesselI`, as Wolfram writes it.
  fn regularized(&self) -> Expr {
    let n = &self.order;
    eval(&times(vec![
      pow2(int(2), eval(&minus2(int(-1), n.clone()))),
      pow2(self.slope.clone(), n.clone()),
      pow2(
        self.x.clone(),
        ev("Expand", vec![times2(int(2), add(n, &int(1)))]),
      ),
      call(
        "Hypergeometric0F1Regularized",
        vec![add(n, &int(2)), self.quarter_square()],
      ),
    ]))
  }

  /// From the series: `x^(m+n+1) (k/2)^n/((m+n+1) Gamma[n+1])` times
  /// `HypergeometricPFQ[{(m+n+1)/2}, {n+1, (m+n+3)/2}, ∓(k x)^2/4]`.
  fn hypergeometric(&self) -> Option<Expr> {
    let degree = add(&add(&self.power, &self.order), &int(1));
    let n = try_eval_to_f64(&self.order)?;
    if try_eval_to_f64(&degree)? <= 0.0
      || (n < 0.0 && n.fract() == 0.0)
      || (n.fract() != 0.0 && try_eval_to_f64(&self.slope)? <= 0.0)
    {
      return None;
    }
    let half = |k: i128| eval(&div2(add(&degree, &int(k)), int(2)));
    let mut lower = vec![add(&self.order, &int(1)), half(2)];
    if try_eval_to_f64(&lower[0]) > try_eval_to_f64(&lower[1]) {
      lower.swap(0, 1);
    }
    Some(eval(&div2(
      times(vec![
        pow2(self.x.clone(), degree.clone()),
        pow2(div2(self.slope.clone(), int(2)), self.order.clone()),
        call(
          "HypergeometricPFQ",
          vec![
            Expr::List(vec![half(0)].into()),
            Expr::List(lower.into()),
            self.quarter_square(),
          ],
        ),
      ]),
      times2(degree, call1("Gamma", add(&self.order, &int(1)))),
    )))
  }

  /// The same for an order that is no number, with the regularized function.
  fn of_symbolic_order(&self) -> Option<Expr> {
    if try_eval_to_f64(&self.order).is_some()
      || as_integer(&self.power).is_none_or(|m| m < 0)
      || !crate::functions::predicate_ast::is_numeric_q(&self.slope)
    {
      return None;
    }
    let degree = add(&add(&self.power, &self.order), &int(1));
    let n = &self.order;
    // `(1 + n)/2`, but `1 + n/2`.
    let half = |k: i128| {
      let whole = eval(&div2(add(&degree, &int(k)), int(2)));
      let split = ev("Expand", vec![whole.clone()]);
      let halves =
        crate::functions::polynomial_ast::collect_additive_terms(&split)
          .iter()
          .filter(|t| {
            let (_, d) =
              crate::functions::polynomial_ast::together::extract_num_den(t);
            !matches!(d, Expr::Integer(1))
          })
          .count();
      if halves < 2 { split } else { whole }
    };
    Some(eval(&times(vec![
      pow2(int(2), eval(&minus2(int(-1), n.clone()))),
      pow2(self.slope.clone(), n.clone()),
      pow2(self.x.clone(), degree.clone()),
      call1("Gamma", half(0)),
      call(
        "HypergeometricPFQRegularized",
        vec![
          Expr::List(vec![half(0)].into()),
          Expr::List(vec![add(n, &int(1)), half(2)].into()),
          self.quarter_square(),
        ],
      ),
    ])))
  }

  /// `x B[n, k x]^2`, and `BesselJ[1, k x]^2/x`.
  fn squared(&self) -> Option<Expr> {
    match self.power {
      Expr::Integer(1) => {
        let n = &self.order;
        let product = eval(&times2(
          self.bessel(add(n, &int(-1))),
          self.bessel(add(n, &int(1))),
        ));
        Some(eval(&times(vec![
          make_rational(1, 2),
          pow2(self.x.clone(), int(2)),
          minus2(pow2(self.bessel(n.clone()), int(2)), product),
        ])))
      }
      Expr::Integer(-1)
        if self.head == "BesselJ" && matches!(self.order, Expr::Integer(1)) =>
      {
        Some(eval(&div2(
          minus2(
            int(1),
            call(
              "HypergeometricPFQ",
              vec![
                Expr::List(vec![make_rational(1, 2)].into()),
                Expr::List(vec![int(1), int(2)].into()),
                neg(pow2(times2(self.slope.clone(), self.x.clone()), int(2))),
              ],
            ),
          ),
          int(2),
        )))
      }
      _ => None,
    }
  }

  fn scaled(&self, e: Expr) -> Expr {
    if matches!(self.constant, Expr::Integer(1)) {
      return e;
    }
    ev("Times", vec![self.constant.clone(), e])
  }
}

/// The antiderivative of `f` when it is a power times a Bessel function or
/// its square.
pub(crate) fn bessel_primitive(f: &Expr, var: &str) -> Option<Expr> {
  let g = Integrand::of(f, var)?;
  if g.exponent == 2 {
    return g.squared().map(|e| g.scaled(e));
  }
  let first = is_zero(&eval(&minus2(add(&g.power, &int(-1)), g.order.clone())));
  let value = if first && g.is_regular() {
    Some(g.regularized())
  } else {
    g.upward().or_else(|| g.downward())
  };
  let value = match value {
    Some(value) => value,
    None if g.is_regular() => {
      g.hypergeometric().or_else(|| g.of_symbolic_order())?
    }
    None => return None,
  };
  Some(g.scaled(value))
}

/// The integral of a power times a Bessel function over a finite interval
/// from the recurrences: `x^(n+1) BesselJ[n, k x]` has the value
/// `b^(n+1) BesselJ[n+1, k b]/k` over `(0, b)`.
pub(crate) fn bessel_between(
  f: &Expr,
  var: &str,
  lo: &Expr,
  hi: &Expr,
) -> Option<Expr> {
  let g = Integrand::of(f, var)?;
  let conditions = Conditions::new();
  let from_zero = is_zero(lo);
  if !g.is_regular() {
    // On the positive axis only, off the branch cut.
    let positive = |e: &Expr| conditions.known_sign(e) == Some(1);
    if !positive(&g.slope) || !positive(hi) || !(from_zero || positive(lo)) {
      return None;
    }
  }
  let primitive = if g.exponent == 2 {
    if !matches!(g.power, Expr::Integer(1)) || !g.is_regular() {
      return None;
    }
    g.squared()?
  } else {
    match g.upward() {
      Some(up) => up,
      None => g.downward()?,
    }
  };
  let at = |x: &Expr| eval(&substitute_variable(&primitive, var, x));
  let start = if !from_zero {
    at(lo)
  } else if g.is_regular() {
    // Regular functions are integrated from 0, but for the constant that
    // `D[BesselJ[0, x], x]` is written without.
    let one = matches!(g.order, Expr::Integer(1))
      && matches!(g.slope, Expr::Integer(1))
      && is_zero(&g.power);
    if one {
      at(&int(0))
    } else if g.exponent == 1 && try_eval_to_f64(&g.order).is_none() {
      return None;
    } else {
      int(0)
    }
  } else {
    // x^n BesselK[n, k x] -> Gamma[n]/2 (2/k)^n and
    // x^n BesselY[n, k x] -> -Gamma[n]/Pi (2/k)^n.
    let n = as_integer(&g.order).filter(|n| *n >= 0)? + 1;
    if as_integer(&g.power) != Some(n) {
      return None;
    }
    let size = if g.head == "BesselK" {
      make_rational(-1, 2)
    } else {
      eval(&div2(int(-1), const_expr("Pi")))
    };
    eval(&times(vec![
      size,
      call1("Gamma", int(n)),
      pow2(div2(int(2), g.slope.clone()), int(n)),
      pow2(g.slope.clone(), int(-1)),
    ]))
  };
  Some(g.scaled(ev("Subtract", vec![at(hi), start])))
}
