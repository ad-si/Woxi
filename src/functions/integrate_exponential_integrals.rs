//! Antiderivatives of a rational function times `E^u`, `Sin[u]`, `Cos[u]`,
//! `Sinh[u]` or `Cosh[u]` with a linear `u`, in terms of the exponential
//! integrals: `Integrate[Sin[a x + b]/x, x]` is
//! `CosIntegral[a*x]*Sin[b] + Cos[b]*SinIntegral[a*x]`.
//!
//! Around the pole `p` the argument is `u = t + s` with `t = a (x - p)`, so
//! the function splits by the angle-sum identities into functions of `t`
//! over `t`. A higher order of the pole is lowered by integration by parts.

use crate::functions::calculus_ast::{integrate_ast, is_constant_wrt};
use crate::functions::integrate_kernels::{
  as_power, evaluate, is_e, is_zero, linear,
};
use crate::functions::math_ast::{expr_contains_head, try_eval_to_f64};
use crate::functions::polynomial_ast::{
  collect_additive_terms, collect_multiplicative_factors,
};
use crate::helpers::*;
use crate::syntax::{BinaryOperator, Expr};

/// `E^u` or a circular or hyperbolic function of `u = slope x + offset`.
#[derive(Clone)]
struct Kernel {
  head: &'static str,
  slope: Expr,
  offset: Expr,
}

fn expanded(e: Expr) -> Expr {
  evaluate(&call1("Expand", e))
}

fn kernel(e: &Expr, var: &str) -> Option<Kernel> {
  let (head, argument) = match e {
    Expr::FunctionCall { name, args } if args.len() == 1 => (
      match name.as_str() {
        "Sin" => "Sin",
        "Cos" => "Cos",
        "Sinh" => "Sinh",
        "Cosh" => "Cosh",
        _ => return None,
      },
      args[0].clone(),
    ),
    _ => {
      let (base, exponent) = as_power(e)?;
      if !is_constant_wrt(base, var) {
        return None;
      }
      let exponent = if is_e(base) {
        exponent
      } else {
        times2(exponent, call1("Log", base.clone()))
      };
      ("Exp", exponent)
    }
  };
  let (slope, offset) = linear(&argument, var)?;
  if is_zero(&slope) {
    return None;
  }
  Some(Kernel {
    head,
    slope: expanded(slope),
    offset: expanded(offset),
  })
}

impl Kernel {
  fn at(&self, var: &str) -> Expr {
    self.of(plus2(
      times2(self.slope.clone(), id_expr(var)),
      self.offset.clone(),
    ))
  }

  fn of(&self, argument: Expr) -> Expr {
    if self.head == "Exp" {
      pow2(const_expr("E"), argument)
    } else {
      call1(self.head, argument)
    }
  }

  /// The derivative with respect to `u`: a kernel and its sign.
  fn derivative(&self) -> (Kernel, i128) {
    let (head, sign) = match self.head {
      "Sin" => ("Cos", 1),
      "Cos" => ("Sin", -1),
      "Sinh" => ("Cosh", 1),
      "Cosh" => ("Sinh", 1),
      other => (other, 1),
    };
    (
      Kernel {
        head,
        ..self.clone()
      },
      sign,
    )
  }

  /// The integral of the kernel over `(x - pole)^order`.
  fn over_pole(&self, pole: &Expr, order: i128, var: &str) -> Expr {
    if order > 1 {
      let (derivative, sign) = self.derivative();
      let rest = derivative.over_pole(pole, order - 1, var);
      let distance = minus2(id_expr(var), pole.clone());
      let boundary =
        neg(div2(self.at(var), pow2(distance, Expr::Integer(order - 1))));
      return evaluate(&plus2(
        div2(boundary, Expr::Integer(order - 1)),
        div2(
          expanded(times(vec![Expr::Integer(sign), self.slope.clone(), rest])),
          Expr::Integer(order - 1),
        ),
      ));
    }
    let t = expanded(times2(
      self.slope.clone(),
      minus2(id_expr(var), pole.clone()),
    ));
    let s = expanded(plus2(
      self.offset.clone(),
      times2(self.slope.clone(), pole.clone()),
    ));
    // `CosIntegral[1 - x]` rather than `CosIntegral[-1 + x]`: the two differ
    // by a constant.
    let numeric_and_negative =
      |e: &Expr| try_eval_to_f64(e).is_some_and(|v| v < 0.0);
    let even = if collect_additive_terms(&t).iter().any(numeric_and_negative) {
      expanded(neg(t.clone()))
    } else {
      t.clone()
    };
    let product = |sign: i128, of_shift: &str, integral: &str| {
      let t = if integral == "CosIntegral" { &even } else { &t };
      times(vec![
        Expr::Integer(sign),
        call1(of_shift, s.clone()),
        call1(integral, t.clone()),
      ])
    };
    evaluate(&match self.head {
      "Sin" => plus2(
        product(1, "Sin", "CosIntegral"),
        product(1, "Cos", "SinIntegral"),
      ),
      "Cos" => plus2(
        product(1, "Cos", "CosIntegral"),
        product(-1, "Sin", "SinIntegral"),
      ),
      "Sinh" => plus2(
        product(1, "Sinh", "CoshIntegral"),
        product(1, "Cosh", "SinhIntegral"),
      ),
      "Cosh" => plus2(
        product(1, "Cosh", "CoshIntegral"),
        product(1, "Sinh", "SinhIntegral"),
      ),
      _ => times2(
        pow2(const_expr("E"), s.clone()),
        call1("ExpIntegralEi", t.clone()),
      ),
    })
  }
}

/// `numerator/(lead (x - pole)^order)`.
struct Fraction {
  numerator: Expr,
  lead: Expr,
  pole: Expr,
  order: i128,
}

fn fraction(e: &Expr, var: &str) -> Option<Fraction> {
  let numerator = evaluate(&call1("Numerator", e.clone()));
  let denominator = evaluate(&call1("Denominator", e.clone()));
  if !is_constant_wrt(&numerator, var) {
    return None;
  }
  let (constant, dependent): (Vec<Expr>, Vec<Expr>) =
    collect_multiplicative_factors(&denominator)
      .into_iter()
      .partition(|f| is_constant_wrt(f, var));
  let [factor] = &dependent[..] else {
    return None;
  };
  let (base, order) = match as_power(factor) {
    Some((base, Expr::Integer(order))) if (1..=20).contains(&order) => {
      (base, order)
    }
    None => (factor, 1),
    _ => return None,
  };
  let (slope, offset) = linear(base, var)?;
  if is_zero(&slope) {
    return None;
  }
  let lead = pow2(slope.clone(), Expr::Integer(order));
  Some(Fraction {
    numerator,
    lead: evaluate(&times(constant.into_iter().chain([lead]).collect())),
    pole: evaluate(&neg(div2(offset, slope))),
    order,
  })
}

/// `integrand` as a rational function of `var` times one kernel.
fn split(integrand: &Expr, var: &str) -> Option<(Expr, Kernel)> {
  let mut kernels = Vec::new();
  let mut rational = Vec::new();
  let mut collect = |e: &Expr, inverted: bool| {
    for factor in collect_multiplicative_factors(e) {
      let power = if inverted { -1 } else { 1 };
      match kernel(&factor, var) {
        Some(mut k) => {
          if inverted {
            if k.head != "Exp" {
              return false;
            }
            k.slope = evaluate(&neg(k.slope));
            k.offset = evaluate(&neg(k.offset));
          }
          kernels.push(k);
        }
        None => rational.push(pow2(factor, Expr::Integer(power))),
      }
    }
    true
  };
  let ok = match integrand {
    Expr::BinaryOp {
      op: BinaryOperator::Divide,
      left,
      right,
    } => collect(left, false) && collect(right, true),
    _ => collect(integrand, false),
  };
  if !ok || kernels.len() != 1 {
    return None;
  }
  Some((evaluate(&times(rational)), kernels.pop()?))
}

fn is_polynomial(e: &Expr, var: &str) -> bool {
  let answer = evaluate(&call("PolynomialQ", vec![e.clone(), id_expr(var)]));
  matches!(&answer, Expr::Identifier(s) if s == "True")
}

/// The antiderivative for a single pole that the plain rules do not know:
/// `Sin[x + 1]/x`, `E^x/(2 x + 1)`, `E^(a x)/x^2`.
pub(crate) fn integrate_kernel_over_pole(
  integrand: &Expr,
  var: &str,
) -> Option<Expr> {
  let (rational, kernel) = split(integrand, var)?;
  let part = fraction(&rational, var)?;
  // `Sin[x]/x^n` and the like have rules, and forms, of their own.
  if is_zero(&kernel.offset)
    && is_zero(&part.pole)
    && matches!(kernel.slope, Expr::Integer(1))
  {
    return None;
  }
  Some(evaluate(&times2(
    evaluate(&div2(part.numerator, part.lead)),
    kernel.over_pole(&part.pole, part.order, var),
  )))
}

/// The antiderivative for a rational function with several linear factors,
/// or a polynomial part, by partial fractions.
pub(crate) fn integrate_kernel_times_rational(
  integrand: &Expr,
  var: &str,
) -> Option<Expr> {
  let (rational, kernel) = split(integrand, var)?;
  if fraction(&rational, var).is_some() {
    return None;
  }
  let x = id_expr(var);
  let denominator = evaluate(&call1("Denominator", rational.clone()));
  if is_constant_wrt(&denominator, var)
    || !is_polynomial(&denominator, var)
    || !is_polynomial(&evaluate(&call1("Numerator", rational.clone())), var)
  {
    return None;
  }
  let apart = evaluate(&call("Apart", vec![rational, x.clone()]));
  let mut polynomial = Vec::new();
  let mut parts = Vec::new();
  for term in collect_additive_terms(&apart) {
    if is_polynomial(&term, var) {
      polynomial.push(term);
      continue;
    }
    let part = fraction(&term, var)?;
    parts.push(expanded(times2(
      evaluate(&div2(part.numerator, part.lead)),
      kernel.over_pole(&part.pole, part.order, var),
    )));
  }
  if !polynomial.is_empty() {
    let product = evaluate(&times2(plus(polynomial), kernel.at(var)));
    let integral = integrate_ast(&[product, x]).ok()?;
    if expr_contains_head(&integral, "Integrate") {
      return None;
    }
    parts.push(integral);
  }
  Some(evaluate(&plus(parts)))
}

/// A product of circular functions over a rational function is reduced to
/// functions of multiple angles first: `Sin[x]^2/x`.
pub(crate) fn integrate_trig_product_over_pole(
  integrand: &Expr,
  var: &str,
) -> Option<Expr> {
  let circular = |e: &Expr| {
    matches!(e, Expr::FunctionCall { name, args }
      if matches!(name.as_str(), "Sin" | "Cos")
        && args.len() == 1
        && linear(&args[0], var).is_some())
  };
  let numerator = evaluate(&call1("Numerator", integrand.clone()));
  let denominator = evaluate(&call1("Denominator", integrand.clone()));
  if is_constant_wrt(&denominator, var) || !is_polynomial(&denominator, var) {
    return None;
  }
  let mut count = 0;
  for factor in collect_multiplicative_factors(&numerator) {
    if is_constant_wrt(&factor, var) || linear(&factor, var).is_some() {
      continue;
    }
    count += match as_power(&factor) {
      Some((base, Expr::Integer(n))) if circular(base) && n > 1 => n,
      None if circular(&factor) => 1,
      _ => return None,
    };
  }
  if !(2..=12).contains(&count) {
    return None;
  }
  let reduced = expanded(call1("TrigReduce", numerator));
  let mut parts = Vec::new();
  for term in collect_additive_terms(&reduced) {
    let term = evaluate(&div2(term, denominator.clone()));
    let integral = integrate_ast(&[term, id_expr(var)]).ok()?;
    if expr_contains_head(&integral, "Integrate") {
      return None;
    }
    parts.push(integral);
  }
  Some(evaluate(&plus(parts)))
}
