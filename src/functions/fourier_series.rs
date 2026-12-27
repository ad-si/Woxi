//! `FourierSeries`, `FourierTrigSeries`, `FourierSinSeries` and
//! `FourierCosSeries`: truncated Fourier expansions over `(-Pi, Pi)`.
//!
//! Each coefficient is an exact definite integral. `FourierParameters ->
//! {a, b}` rescales the period to `2 Pi/b`; `a` does not change the series.

use crate::InterpreterError;
use crate::functions::calculus_ast::is_constant_wrt;
use crate::functions::integrate_kernels::{evaluate, is_zero};
use crate::functions::math_ast::{
  contains_infinity, expr_contains_head, make_rational, try_eval_to_f64,
};
use crate::helpers::*;
use crate::syntax::{Expr, substitute_variable};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
  Exponential,
  Trigonometric,
  Sine,
  Cosine,
}

fn pi() -> Expr {
  const_expr("Pi")
}

fn simplified(e: Expr) -> Expr {
  evaluate(&call1("Simplify", e))
}

struct Series<'a> {
  kind: Kind,
  /// The function of `var`, scaled to the period `2 Pi`.
  function: &'a Expr,
  var: &'a str,
}

impl Series<'_> {
  /// `1/Pi` times the integral of `function weight` over the range the
  /// coefficients are taken from, doubled over half the period.
  fn projection(&self, weight: Expr) -> Option<Expr> {
    let half = matches!(self.kind, Kind::Sine | Kind::Cosine);
    let lower = if half { Expr::Integer(0) } else { neg(pi()) };
    let integral = evaluate(&call(
      "Integrate",
      vec![
        times2(weight, self.function.clone()),
        Expr::List(vec![id_expr(self.var), lower, pi()].into()),
      ],
    ));
    if ["Integrate", "ConditionalExpression"]
      .iter()
      .any(|head| expr_contains_head(&integral, head))
      || !is_constant_wrt(&integral, self.var)
      || contains_infinity(&integral)
      || matches!(&integral, Expr::Identifier(s) if s == "Indeterminate")
    {
      return None;
    }
    let factor = if half { 2 } else { 1 };
    Some(div2(times2(Expr::Integer(factor), integral), pi()))
  }

  fn cosine(&self, k: i128) -> Option<Expr> {
    self.projection(call1("Cos", times2(Expr::Integer(k), id_expr(self.var))))
  }

  fn sine(&self, k: i128) -> Option<Expr> {
    self.projection(call1("Sin", times2(Expr::Integer(k), id_expr(self.var))))
  }

  fn mean(&self) -> Option<Expr> {
    let doubled = self.projection(Expr::Integer(1))?;
    Some(if self.kind == Kind::Cosine {
      evaluate(&div2(simplified(doubled), Expr::Integer(2)))
    } else {
      simplified(div2(doubled, Expr::Integer(2)))
    })
  }

  /// The terms up to `order`, in the basis functions of `argument`.
  fn terms(&self, order: i128, argument: &Expr) -> Option<Vec<Expr>> {
    let angle = |k: i128| evaluate(&times2(Expr::Integer(k), argument.clone()));
    let mut terms = Vec::new();
    if self.kind != Kind::Sine {
      terms.push(self.mean()?);
    }
    for k in 1..=order {
      match self.kind {
        Kind::Exponential => {
          let (cosine, sine) =
            (evaluate(&self.cosine(k)?), evaluate(&self.sine(k)?));
          for sign in [-1, 1] {
            let i_sine =
              times(vec![Expr::Integer(-sign), id_expr("I"), sine.clone()]);
            let coefficient =
              simplified(div2(plus2(cosine.clone(), i_sine), Expr::Integer(2)));
            let wave =
              pow2(const_expr("E"), times2(id_expr("I"), angle(sign * k)));
            terms.push(times2(coefficient, wave));
          }
        }
        Kind::Trigonometric | Kind::Cosine | Kind::Sine => {
          if self.kind != Kind::Sine {
            terms.push(times2(
              simplified(self.cosine(k)?),
              call1("Cos", angle(k)),
            ));
          }
          if self.kind != Kind::Cosine {
            terms
              .push(times2(simplified(self.sine(k)?), call1("Sin", angle(k))));
          }
        }
      }
    }
    Some(terms)
  }

  /// The series of a multiple of `x` or `x^2`, or of a quadratic polynomial
  /// for `FourierTrigSeries`: the constant factor of all coefficients stays
  /// outside, as in `4*(-Cos[x] + Cos[2*x]/4)`.
  fn factored(&self, order: i128) -> Option<Expr> {
    let x = id_expr(self.var);
    let polynomial =
      evaluate(&call("PolynomialQ", vec![self.function.clone(), x.clone()]));
    if !matches!(&polynomial, Expr::Identifier(s) if s == "True") {
      return None;
    }
    let list = evaluate(&call(
      "CoefficientList",
      vec![self.function.clone(), x.clone()],
    ));
    let Expr::List(coefficients) = &list else {
      return None;
    };
    let alternating = |head: &str, power: i128| {
      plus(
        (1..=order)
          .map(|k| {
            times2(
              make_rational(
                if k % 2 == 0 { 1 } else { -1 },
                k.pow(power as u32),
              ),
              call1(head, times2(Expr::Integer(k), x.clone())),
            )
          })
          .collect(),
      )
    };
    let cosines = || times2(Expr::Integer(4), evaluate(&alternating("Cos", 2)));
    let sines = || times2(Expr::Integer(-2), evaluate(&alternating("Sin", 1)));
    let square_mean = || div2(pow2(pi(), Expr::Integer(2)), Expr::Integer(3));
    let result = match (self.kind, &coefficients[..]) {
      (Kind::Sine, [c0, c1]) if is_zero(c0) => times2(c1.clone(), sines()),
      (Kind::Cosine, [c0, c1, c2]) if is_zero(c0) && is_zero(c1) => {
        times2(c2.clone(), evaluate(&plus2(square_mean(), cosines())))
      }
      (Kind::Trigonometric, [c0, c1, c2]) => plus(vec![
        c0.clone(),
        times2(c2.clone(), square_mean()),
        times2(c2.clone(), cosines()),
        times2(c1.clone(), sines()),
      ]),
      _ => return None,
    };
    Some(evaluate(&result))
  }
}

/// The `b` of `FourierParameters -> {a, b}`, or `None` for any other option.
fn frequency(option: &Expr) -> Option<Expr> {
  let Expr::Rule {
    pattern,
    replacement,
  } = option
  else {
    return None;
  };
  if !matches!(&**pattern, Expr::Identifier(n) if n == "FourierParameters") {
    return None;
  }
  match &**replacement {
    Expr::List(parameters) if parameters.len() == 2 => {
      let b = parameters[1].clone();
      try_eval_to_f64(&b).is_some_and(|v| v > 0.0).then_some(b)
    }
    _ => None,
  }
}

fn series(kind: Kind, args: &[Expr]) -> Option<Expr> {
  let (function, var, order, options) = match args {
    [f, Expr::Identifier(x), Expr::Integer(n), rest @ ..] => (f, x, *n, rest),
    _ => return None,
  };
  let least = i128::from(kind == Kind::Sine);
  if order < least {
    return None;
  }
  let b = match options {
    [] => Expr::Integer(1),
    [option] => frequency(option)?,
    _ => return None,
  };
  let x = id_expr(var);
  if is_constant_wrt(function, var) && kind != Kind::Sine {
    return Some(function.clone());
  }
  let unit = matches!(b, Expr::Integer(1));
  let scaled = if unit {
    function.clone()
  } else {
    evaluate(&substitute_variable(
      function,
      var,
      &div2(x.clone(), b.clone()),
    ))
  };
  let expansion = Series {
    kind,
    function: &scaled,
    var,
  };
  if unit && let Some(result) = expansion.factored(order) {
    return Some(result);
  }
  let argument = evaluate(&times2(b, x));
  Some(evaluate(&plus(expansion.terms(order, &argument)?)))
}

pub fn fourier_series_ast(
  name: &str,
  args: &[Expr],
) -> Result<Expr, InterpreterError> {
  let kind = match name {
    "FourierSeries" => Kind::Exponential,
    "FourierTrigSeries" => Kind::Trigonometric,
    "FourierSinSeries" => Kind::Sine,
    _ => Kind::Cosine,
  };
  Ok(
    crate::quietly(|| series(kind, args))
      .unwrap_or_else(|| unevaluated(name, args)),
  )
}
