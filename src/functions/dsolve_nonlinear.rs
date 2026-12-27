//! Closed forms for nonlinear equations in `DSolve`: first-order ones that
//! separate or are Bernoulli equations, and the pendulum.

use crate::functions::calculus_ast::{differentiate_expr, is_constant_wrt};
use crate::functions::dsolve_tools::*;
use crate::functions::math_ast::{make_rational, try_eval_to_f64};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors, contains_var,
};
use crate::helpers::*;
use crate::syntax::{BinaryOperator, Expr, substitute_variable};

/// The solutions of a first-order equation.
pub struct FirstOrder {
  pub solutions: Vec<Expr>,
  /// An inverse function with several branches was used.
  pub inverse_functions: bool,
}

impl FirstOrder {
  fn of(solutions: Vec<Expr>) -> Self {
    Self {
      solutions,
      inverse_functions: false,
    }
  }
}

/// Solves `y' == rhs`, nonlinear in `y`, which stands in `rhs` as the symbol
/// `u`: through separation of the variables or as a Bernoulli equation. With
/// a `start` `(x0, y0)` the constant is determined by it.
pub fn solve_first_order(
  rhs: &Expr,
  u: &str,
  x: &str,
  start: Option<&(Expr, Expr)>,
) -> Option<FirstOrder> {
  if let Some(solved) = solve_exponential(rhs, u, x, start) {
    return Some(solved);
  }
  let rhs = ev("Factor", vec![together(rhs.clone())]);
  if let Some((g, h)) = separated(&rhs, u, x)
    && let Some(solved) = solve_separable(&g, &h, u, x, start)
  {
    return Some(solved);
  }
  solve_bernoulli(&rhs, u, x, start)
}

/// `y' == g(x) E^(c y)`, also with the exponents in one power:
/// `y == -Log[c (-G(x) - C[1])]/c` for a primitive `G` of `g`.
fn solve_exponential(
  rhs: &Expr,
  u: &str,
  x: &str,
  start: Option<&(Expr, Expr)>,
) -> Option<FirstOrder> {
  let mut g = Vec::new();
  let mut rate = None;
  for factor in collect_multiplicative_factors(&together(rhs.clone())) {
    if is_constant_wrt(&factor, u) {
      g.push(factor);
      continue;
    }
    let (base, exponent) = crate::functions::symbolic_sums::as_power(&factor)?;
    if rate.is_some() || !matches!(&base, Expr::Constant(e) if e == "E") {
      return None;
    }
    let c = coefficients(&exponent, u)?;
    let [rest, c] = &c[..] else {
      return None;
    };
    if !is_constant_wrt(c, x) {
      return None;
    }
    g.push(pow2(base.clone(), rest.clone()));
    rate = Some(c.clone());
  }
  let rate = rate?;
  let integral = closed_primitive(&eval(&times(g)), x)?;
  let c = match start {
    None => constant(1),
    Some((x0, y0)) => eval(&minus2(
      neg(div2(
        pow2(
          Expr::Constant("E".into()),
          neg(times2(rate.clone(), y0.clone())),
        ),
        rate.clone(),
      )),
      substitute_variable(&integral, x, x0),
    )),
  };
  let inside = eval(&times2(rate.clone(), eval(&minus2(neg(integral), c))));
  let solution = eval(&neg(div2(call1("Log", inside), rate)));
  Some(FirstOrder {
    solutions: through_start(vec![solution], x, start)?,
    inverse_functions: true,
  })
}

/// `rhs == g(x) h(u)`, the constant factors in `g`.
fn separated(rhs: &Expr, u: &str, x: &str) -> Option<(Expr, Expr)> {
  let (mut g, mut h) = (Vec::new(), Vec::new());
  for factor in collect_multiplicative_factors(rhs) {
    if is_constant_wrt(&factor, u) {
      g.push(factor);
    } else if is_constant_wrt(&factor, x) {
      h.push(factor);
    } else {
      return None;
    }
  }
  Some((eval(&times(g)), eval(&times(h))))
}

fn solve_separable(
  g: &Expr,
  h: &Expr,
  u: &str,
  x: &str,
  start: Option<&(Expr, Expr)>,
) -> Option<FirstOrder> {
  let integral = closed_primitive(g, x)?;
  if let Some(mut c) = coefficients(h, u) {
    // A sign belongs to the polynomial: it decides the form.
    let falling = collect_multiplicative_factors(g)
      .iter()
      .filter_map(try_eval_to_f64)
      .product::<f64>()
      < 0.0;
    let mut other = integral.clone();
    if falling {
      other = eval(&neg(other));
      c = c.into_iter().map(|c| eval(&neg(c))).collect();
    }
    if let Some(solved) = solve_polynomial(&other, &c, x, start) {
      return Some(solved);
    }
  }
  let inverse = reciprocal_primitive(h, u)?;
  let c = match start {
    None => constant(1),
    Some((x0, y0)) => eval(&minus2(
      substitute_variable(&inverse, u, y0),
      substitute_variable(&integral, x, x0),
    )),
  };
  let mut ifun = false;
  let solutions = inverted(&inverse, u, eval(&plus2(integral, c)), &mut ifun)?;
  Some(FirstOrder {
    solutions: through_start(solutions, x, start)?,
    inverse_functions: ifun,
  })
}

/// An antiderivative of `1/h`, for a sine and cosine one that `inverted` can
/// solve for `u`.
fn reciprocal_primitive(h: &Expr, u: &str) -> Option<Expr> {
  if let Expr::FunctionCall { name, args } = h
    && matches!(name.as_str(), "Sin" | "Cos")
    && let [angle] = &args[..]
  {
    let rate = differentiate_expr(angle, u).ok()?;
    if is_constant_wrt(&rate, u) {
      let half = call1("Tan", div2(angle.clone(), Expr::Integer(2)));
      let primitive = if name == "Sin" {
        call1("Log", half)
      } else {
        times2(Expr::Integer(2), call1("ArcTanh", half))
      };
      return Some(eval(&div2(primitive, rate)));
    }
  }
  closed_primitive(&eval(&pow2(h.clone(), neg1_int())), u)
}

/// Those of `solutions` that pass through the start.
fn through_start(
  solutions: Vec<Expr>,
  x: &str,
  start: Option<&(Expr, Expr)>,
) -> Option<Vec<Expr>> {
  let Some((x0, y0)) = start else {
    return Some(solutions);
  };
  let kept: Vec<Expr> = solutions
    .into_iter()
    .filter(|s| {
      let difference = eval(&without_empty_integrals(&minus2(
        substitute_variable(s, x, x0),
        y0.clone(),
      )));
      match try_eval_to_f64(&difference) {
        Some(d) => d.abs() < 1e-9,
        None => is_zero(&simplify(difference)),
      }
    })
    .collect();
  (!kept.is_empty()).then_some(kept)
}

/// `h(u)` with `F(u) == 1/h(u)` integrated in a form whose inverse is a
/// rational function of an exponential, or a tangent: `h` is
/// `a u + b u^(m+1)` or a quadratic polynomial with the `coefficients`.
/// `integral` is the integral of the other side.
fn solve_polynomial(
  integral: &Expr,
  coefficients: &[Expr],
  x: &str,
  start: Option<&(Expr, Expr)>,
) -> Option<FirstOrder> {
  let numeric: Option<Vec<f64>> =
    coefficients.iter().map(try_eval_to_f64).collect();
  let degree = coefficients.len() - 1;
  let quotient = |a: &Expr, b: &Expr| eval(&div2(a.clone(), b.clone()));
  let only_ends = degree >= 2
    && is_zero(&coefficients[0])
    && !is_zero(&coefficients[1])
    && coefficients[2..degree].iter().all(is_zero);
  if only_ends {
    let (a, b) = (&coefficients[1], &coefficients[degree]);
    let m = degree as i128 - 1;
    // u^m == limit is where h vanishes.
    let limit = eval(&neg(quotient(a, b)));
    let rate = eval(&times(vec![Expr::Integer(m), a.clone()]));
    let Some(c) = numeric else {
      return (m == 1)
        .then(|| solve_symbolic_logistic(integral, a, b, x, start));
    };
    let leading = eval(&call1("Abs", b.clone()));
    let scale = eval(&times2(Expr::Integer(m), call1("Abs", a.clone())));
    let (a, limit_value) = (c[1], -c[1] / c[degree]);
    let exponent = eval(&times2(rate, integral.clone()));
    // (limit - u^m)/u^m == E^(-exponent) K.
    let power = if limit_value > 0.0 {
      if a > 0.0 {
        let grown = exponential(exponent);
        let k = match start {
          None => div2(exponential(times2(scale, constant(1))), leading),
          Some((x0, y0)) => {
            let um = pow2(y0.clone(), Expr::Integer(m));
            simplify(times2(
              substitute_variable(&grown, x, x0),
              div2(minus2(limit.clone(), um.clone()), um),
            ))
          }
        };
        div2(times2(limit, grown.clone()), plus2(grown, k))
      } else {
        let falling = eval(&neg(exponent));
        let grown = match start {
          None => div2(
            exponential(plus2(falling, times2(scale, constant(1)))),
            leading,
          ),
          Some((x0, y0)) => {
            let um = pow2(y0.clone(), Expr::Integer(m));
            times2(
              exponential(minus2(
                falling.clone(),
                substitute_variable(&falling, x, x0),
              )),
              div2(minus2(limit.clone(), um.clone()), um),
            )
          }
        };
        div2(limit, plus2(Expr::Integer(1), grown))
      }
    } else {
      let size = eval(&neg(limit));
      let grown = match start {
        None => times2(
          leading,
          exponential(plus2(exponent, times2(scale, constant(1)))),
        ),
        Some((x0, y0)) => {
          let um = pow2(y0.clone(), Expr::Integer(m));
          times2(
            exponential(minus2(
              exponent.clone(),
              substitute_variable(&exponent, x, x0),
            )),
            div2(um.clone(), plus2(um, size.clone())),
          )
        }
      };
      div2(times2(size, grown.clone()), minus2(Expr::Integer(1), grown))
    };
    let power = if m == 1 {
      vec![together(eval(&power))]
    } else {
      roots(&together(eval(&power)), &make_rational(1, m))
    };
    return Some(FirstOrder::of(through_start(power, x, start)?));
  }
  if degree != 2 {
    return None;
  }
  let values = numeric?;
  let (c, b, a) = (&coefficients[0], &coefficients[1], &coefficients[2]);
  let discriminant = values[1] * values[1] - 4.0 * values[0] * values[2];
  let exact = minus2(
    pow2(b.clone(), Expr::Integer(2)),
    times(vec![Expr::Integer(4), a.clone(), c.clone()]),
  );
  let size = ev(
    "Sqrt",
    vec![if discriminant > 0.0 {
      exact
    } else {
      neg(exact)
    }],
  );
  let rational = discriminant.abs() > 1e-12
    && (matches!(size, Expr::Integer(_))
      || matches!(&size, Expr::FunctionCall { name, .. } if name == "Rational"));
  if values[2] < 0.0 && !(discriminant > 0.0 && rational) {
    let flipped: Vec<Expr> =
      coefficients.iter().map(|c| eval(&neg(c.clone()))).collect();
    return solve_polynomial(&eval(&neg(integral.clone())), &flipped, x, start);
  }
  if discriminant.abs() < 1e-12 {
    // c (u - r)^2
    let r = eval(&div2(neg(b.clone()), times2(Expr::Integer(2), a.clone())));
    let c = match start {
      None => constant(1),
      Some((x0, y0)) => eval(&minus2(
        div2(neg1_int(), times2(a.clone(), minus2(y0.clone(), r.clone()))),
        substitute_variable(integral, x, x0),
      )),
    };
    let solution = together(minus2(
      r,
      pow2(times2(a.clone(), plus2(integral.clone(), c)), neg1_int()),
    ));
    return Some(FirstOrder::of(through_start(vec![solution], x, start)?));
  }
  let two_a = times2(Expr::Integer(2), a.clone());
  if discriminant > 0.0 && rational {
    let root = |sign: i128| {
      eval(&div2(
        plus2(neg(b.clone()), times2(Expr::Integer(sign), size.clone())),
        two_a.clone(),
      ))
    };
    let (mut low, mut high) = (root(-1), root(1));
    if values[2] < 0.0 {
      std::mem::swap(&mut low, &mut high);
    }
    // Log[high - u] - Log[±(u - low)] over the width, the sign such that
    // both logarithms are real below `high` or, with both roots positive,
    // below `low`.
    let inside = try_eval_to_f64(&low)? <= 0.0;
    let rising = values[2] > 0.0;
    let rate = eval(&times(vec![a.clone(), minus2(high.clone(), low.clone())]));
    let exponent = ev("Expand", vec![times2(rate.clone(), integral.clone())]);
    let ratio = |y: &Expr| {
      let below = minus2(y.clone(), low.clone());
      div2(
        minus2(high.clone(), y.clone()),
        if inside { below } else { neg(below) },
      )
    };
    let sign = Expr::Integer(if inside { 1 } else { -1 });
    // y == (high p + sign low q)/(p + sign q) with the ratio q/p.
    let solution = |p: Expr, q: Expr| {
      let q = times2(sign.clone(), q);
      ev(
        "Factor",
        vec![together(div2(
          plus2(
            times2(high.clone(), p.clone()),
            times2(low.clone(), q.clone()),
          ),
          plus2(p, q),
        ))],
      )
    };
    let solved = match (start, rising) {
      (None, true) => {
        let content = eval(&div2(rate, a.clone()));
        solution(
          Expr::Integer(1),
          exponential(plus2(exponent, times2(content, constant(1)))),
        )
      }
      (None, false) if is_zero(&eval(&plus2(low.clone(), high.clone()))) => {
        let content = eval(&minus2(high.clone(), low.clone()));
        let p = exponential(eval(&neg(exponent)));
        let q = exponential(times2(content, constant(1)));
        eval(&div2(
          times2(high.clone(), minus2(p.clone(), q.clone())),
          plus2(p, q),
        ))
      }
      (None, false) => {
        let content = eval(&minus2(high.clone(), low.clone()));
        solution(
          exponential(eval(&neg(exponent))),
          exponential(times2(content, constant(1))),
        )
      }
      (Some((x0, y0)), _) => {
        let q = times2(
          simplify(ratio(y0)),
          exponential(minus2(
            exponent.clone(),
            substitute_variable(&exponent, x, x0),
          )),
        );
        solution(Expr::Integer(1), eval(&q))
      }
    };
    return Some(FirstOrder::of(through_start(vec![solved], x, start)?));
  }

  // An (inverse) tangent: 2 ArcTan[(b + 2 a u)/size]/size.
  let (outer, inner, sign) = if discriminant > 0.0 {
    ("Tanh", "ArcTanh", -1)
  } else {
    ("Tan", "ArcTan", 1)
  };
  let c = match start {
    None => constant(1),
    Some((x0, y0)) => simplify(minus2(
      times(vec![
        Expr::Integer(2 * sign),
        call1(
          inner,
          div2(
            plus2(b.clone(), times2(two_a.clone(), y0.clone())),
            size.clone(),
          ),
        ),
        pow2(size.clone(), neg1_int()),
      ]),
      substitute_variable(integral, x, x0),
    )),
  };
  let half = eval(&div2(size.clone(), Expr::Integer(2)));
  let mut argument = eval(&times2(half.clone(), plus2(integral.clone(), c)));
  if !matches!(half, Expr::Integer(_)) {
    argument = together(ev("Expand", vec![argument]));
  }
  let solution = together(div2(
    plus2(
      neg(b.clone()),
      times(vec![Expr::Integer(sign), size, call1(outer, argument)]),
    ),
    two_a,
  ));
  Some(FirstOrder::of(through_start(vec![solution], x, start)?))
}

/// `y' == g (a y + b y^2)` with symbolic `a` or `b`.
fn solve_symbolic_logistic(
  integral: &Expr,
  a: &Expr,
  b: &Expr,
  x: &str,
  start: Option<&(Expr, Expr)>,
) -> FirstOrder {
  let exponent = ev("Expand", vec![times2(a.clone(), integral.clone())]);
  // u/(a + b u) == E^(a (G + C)) (or with the zero of the quadratic where
  // that has no denominator).
  let zero = eval(&neg(div2(a.clone(), b.clone())));
  let whole = matches!(ev("Denominator", vec![zero.clone()]), Expr::Integer(1));
  let solution = match start {
    Some((x0, y0)) => {
      let grown = exponential(minus2(
        exponent.clone(),
        substitute_variable(&exponent, x, x0),
      ));
      let k = plus2(a.clone(), times2(b.clone(), y0.clone()));
      div2(
        times(vec![a.clone(), y0.clone(), grown.clone()]),
        minus2(k, times(vec![b.clone(), y0.clone(), grown])),
      )
    }
    None if whole => {
      let grown =
        exponential(plus2(exponent, times2(zero.clone(), constant(1))));
      div2(times2(zero, grown.clone()), plus2(neg1_int(), grown))
    }
    None => {
      let grown = exponential(plus2(exponent, times2(a.clone(), constant(1))));
      div2(
        times2(a.clone(), grown.clone()),
        minus2(Expr::Integer(1), times2(b.clone(), grown)),
      )
    }
  };
  FirstOrder {
    solutions: vec![together(eval(&solution))],
    inverse_functions: start.is_some(),
  }
}

/// The real powers `e^exponent`, with both signs for an even root. Numeric
/// content leaves the radical.
fn roots(e: &Expr, exponent: &Expr) -> Vec<Expr> {
  let mut numerator = ev("Numerator", vec![e.clone()]);
  let mut denominator = ev("Denominator", vec![e.clone()]);
  // -a/(b - c) == a/(c - b)
  let content: f64 = collect_multiplicative_factors(&numerator)
    .iter()
    .filter_map(try_eval_to_f64)
    .product();
  if !matches!(denominator, Expr::Integer(_)) && content < 0.0 {
    numerator = ev("Expand", vec![neg(numerator)]);
    denominator = ev("Expand", vec![neg(denominator)]);
  }
  let power = |e: &Expr| -> Expr {
    let parts = match ev("FactorTermsList", vec![e.clone()]) {
      Expr::List(ref parts) => parts.to_vec(),
      _ => vec![e.clone()],
    };
    let mut negative = false;
    let mut factors: Vec<Expr> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
      let mut part = part.clone();
      if i == 0 && try_eval_to_f64(&part).is_some_and(|v| v < 0.0) {
        negative = true;
        part = eval(&neg(part));
      }
      if i > 0 && negative {
        part = ev("Expand", vec![neg(part)]);
        negative = false;
      }
      // E^(2 x) == (E^x)^2
      factors.push(match &part {
        Expr::BinaryOp {
          op: BinaryOperator::Power,
          left,
          right,
        } if matches!(left.as_ref(), Expr::Constant(c) if c == "E") => {
          exponential(times2(exponent.clone(), right.as_ref().clone()))
        }
        Expr::FunctionCall { name, args }
          if name == "Power"
            && matches!(&args[0], Expr::Constant(c) if c == "E") =>
        {
          exponential(times2(exponent.clone(), args[1].clone()))
        }
        _ => pow2(part, exponent.clone()),
      });
    }
    eval(&times(factors))
  };
  let root = eval(&div2(power(&numerator), power(&denominator)));
  let even = matches!(exponent, Expr::FunctionCall { name, args }
    if name == "Rational"
      && matches!(&args[1], Expr::Integer(d) if d % 2 == 0)
      && matches!(args[0], Expr::Integer(1 | -1)));
  if even {
    vec![eval(&neg(root.clone())), root]
  } else {
    vec![root]
  }
}

/// The solutions `u` of `f(u) == value`, one operation after the other. The
/// flag tells that an inverse function with several branches was used.
fn inverted(
  f: &Expr,
  u: &str,
  value: Expr,
  ifun: &mut bool,
) -> Option<Vec<Expr>> {
  if matches!(f, Expr::Identifier(n) if n == u) {
    return Some(vec![value]);
  }
  let terms = collect_additive_terms(f);
  if terms.len() > 1 {
    let (with, without): (Vec<_>, Vec<_>) =
      terms.into_iter().partition(|t| contains_var(t, u));
    let [term] = &with[..] else {
      return None;
    };
    return inverted(term, u, eval(&minus2(value, plus(without))), ifun);
  }
  let factors = collect_multiplicative_factors(f);
  if factors.len() > 1 {
    let (with, without): (Vec<_>, Vec<_>) =
      factors.into_iter().partition(|t| contains_var(t, u));
    let [factor] = &with[..] else {
      return None;
    };
    let value = ev("Expand", vec![div2(value, times(without))]);
    return inverted(factor, u, value, ifun);
  }
  let (head, args) = match f {
    Expr::FunctionCall { name, args } => (name.as_str(), args.to_vec()),
    Expr::BinaryOp {
      op: BinaryOperator::Power,
      left,
      right,
    } => ("Power", vec![*left.clone(), *right.clone()]),
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } if is_constant_wrt(left, u) => {
      return inverted(
        right,
        u,
        eval(&div2(left.as_ref().clone(), value)),
        ifun,
      );
    }
    _ => return None,
  };
  match (head, &args[..]) {
    ("Power", [base, n]) if is_constant_wrt(n, u) => {
      try_eval_to_f64(n)?;
      let inverse = eval(&div2(Expr::Integer(1), n.clone()));
      let values = match &inverse {
        Expr::Integer(_) => {
          let root = eval(&pow2(value, inverse.clone()));
          vec![if matches!(inverse, Expr::Integer(-1)) {
            together(root)
          } else {
            together(ev("Expand", vec![root]))
          }]
        }
        _ => roots(&together(value), &inverse),
      };
      let mut out = Vec::new();
      for v in values {
        out.extend(inverted(base, u, v, ifun)?);
      }
      Some(out)
    }
    ("Power", [Expr::Constant(c) | Expr::Identifier(c), n]) if c == "E" => {
      *ifun = true;
      inverted(n, u, eval(&call1("Log", value)), ifun)
    }
    ("Exp", [n]) => {
      *ifun = true;
      inverted(n, u, eval(&call1("Log", value)), ifun)
    }
    (h, [g]) => {
      let (inverse, branches) = match h {
        "Log" => ("Exp", false),
        "ArcTan" => ("Tan", false),
        "ArcTanh" => ("Tanh", false),
        "ArcSin" => ("Sin", false),
        "ArcSinh" => ("Sinh", false),
        "Sin" => ("ArcSin", true),
        "Cos" => ("ArcCos", true),
        "Tan" => ("ArcTan", true),
        "Sinh" => ("ArcSinh", true),
        "Tanh" => ("ArcTanh", true),
        _ => return None,
      };
      *ifun |= branches;
      inverted(g, u, eval(&call1(inverse, together(value))), ifun)
    }
    _ => None,
  }
}

/// `y' == p(x) y + q(x) y^n`: `y^(1 - n)` satisfies a linear equation.
fn solve_bernoulli(
  rhs: &Expr,
  u: &str,
  x: &str,
  start: Option<&(Expr, Expr)>,
) -> Option<FirstOrder> {
  let c = coefficients(&ev("Expand", vec![rhs.clone()]), u)?;
  let n = c.len() - 1;
  if n < 2 || !is_zero(&c[0]) || !c[2..n].iter().all(is_zero) {
    return None;
  }
  let m = Expr::Integer(n as i128 - 1);
  let growth = closed_primitive(&simplify(c[1].clone()), x)?;
  let factor = eval(&exponential(times2(m.clone(), growth)));
  // y^-m == (C[1] - m Integral)/factor
  let integrand = simplify(times2(c[n].clone(), factor.clone()));
  let from = match start {
    Some((x0, _)) if try_eval_to_f64(x0).is_some() => x0.clone(),
    _ => Expr::Integer(1),
  };
  let integral = times2(m.clone(), primitive(&integrand, x, 1, &from));
  let c = match start {
    None => constant(1),
    Some((x0, y0)) => eval(&without_empty_integrals(&substitute_variable(
      &plus2(div2(factor.clone(), pow2(y0.clone(), m)), integral.clone()),
      x,
      x0,
    ))),
  };
  if n == 2 {
    let solution = eval(&div2(factor, minus2(c, integral)));
    let solution = if has_inert_integral(&solution) {
      solution
    } else {
      together(solution)
    };
    return Some(FirstOrder::of(through_start(vec![solution], x, start)?));
  }
  let inverse = together(ev("Expand", vec![div2(minus2(c, integral), factor)]));
  if has_inert_integral(&inverse) {
    return None;
  }
  Some(FirstOrder::of(through_start(
    roots(&inverse, &make_rational(-1, n as i128 - 1)),
    x,
    start,
  )?))
}

/// Solves `y'' == acceleration`, where that is `-a Sin[b u]` in the symbol
/// `u` for `y`. `start` is `(t0, y0, v0)`.
pub fn solve_pendulum(
  acceleration: &Expr,
  u: &str,
  t: &str,
  start: Option<&(Expr, Expr, Expr)>,
) -> Option<FirstOrder> {
  let acceleration = eval(acceleration);
  let (with, without): (Vec<_>, Vec<_>) =
    collect_multiplicative_factors(&acceleration)
      .into_iter()
      .partition(|f| contains_var(f, u));
  let [Expr::FunctionCall { name, args }] = &with[..] else {
    return None;
  };
  if name != "Sin" || args.len() != 1 {
    return None;
  }
  let b = eval(&div2(args[0].clone(), id_expr(u)));
  let a = eval(&neg(times(without)));
  if [&a, &b]
    .iter()
    .any(|e| contains_var(e, u) || !is_constant_wrt(e, t))
  {
    return None;
  }
  let t_expr = id_expr(t);
  let two = || Expr::Integer(2);
  let b_half = eval(&div2(b.clone(), two()));
  // (y')^2 == speed (1 - parameter Sin[b y/2]^2)
  let lift = eval(&div2(times2(two(), a.clone()), b.clone()));
  let amplitude = |argument: Expr, speed: &Expr, sign: i128| {
    let parameter = together(div2(times2(two(), lift.clone()), speed.clone()));
    eval(&times(vec![
      Expr::Integer(sign),
      pow2(b_half.clone(), neg1_int()),
      call("JacobiAmplitude", vec![argument, parameter]),
    ]))
  };
  let Some((t0, y0, v0)) = start else {
    let speed = eval(&plus2(lift.clone(), constant(1)));
    let argument = times2(
      b_half.clone(),
      call1(
        "Sqrt",
        times2(speed.clone(), pow2(plus2(t_expr, constant(2)), two())),
      ),
    );
    return Some(FirstOrder {
      solutions: vec![
        amplitude(argument.clone(), &speed, -1),
        amplitude(argument, &speed, 1),
      ],
      inverse_functions: true,
    });
  };
  let time = eval(&minus2(t_expr, t0.clone()));
  if is_zero(y0) {
    if is_zero(v0) {
      return Some(FirstOrder::of(vec![Expr::Integer(0)]));
    }
    let backward = try_eval_to_f64(v0).is_some_and(|v| v < 0.0);
    let v = if backward {
      eval(&neg(v0.clone()))
    } else {
      v0.clone()
    };
    let speed = eval(&pow2(v.clone(), two()));
    return Some(FirstOrder::of(vec![amplitude(
      times(vec![b_half.clone(), v, time]),
      &speed,
      if backward { -1 } else { 1 },
    )]));
  }
  // From another angle, only with numbers: the sign of the velocity
  // decides the branch.
  let velocity = try_eval_to_f64(v0)?;
  let angle = eval(&times2(b_half.clone(), y0.clone()));
  if try_eval_to_f64(&angle)?.abs() > std::f64::consts::FRAC_PI_2 {
    return None;
  }
  let speed = simplify(plus2(
    pow2(v0.clone(), two()),
    times2(
      lift.clone(),
      minus2(
        Expr::Integer(1),
        call1("Cos", times2(b.clone(), y0.clone())),
      ),
    ),
  ));
  if try_eval_to_f64(&speed)? <= 0.0 {
    return None;
  }
  let parameter = together(div2(times2(two(), lift.clone()), speed.clone()));
  let argument = plus2(
    times(vec![
      Expr::Integer(if velocity > 0.0 { 1 } else { -1 }),
      b_half.clone(),
      call1("Sqrt", speed.clone()),
      time,
    ]),
    call("EllipticF", vec![angle, parameter]),
  );
  Some(FirstOrder::of(vec![amplitude(
    together(argument),
    &speed,
    1,
  )]))
}
